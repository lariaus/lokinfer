import AppKit
@preconcurrency import AVFoundation
import KeyboardShortcuts
import VoiceDictationCore

/// The recording flow:
///
///     idle ─⌃⌥T─▶ starting ─▶ recording ─⌃⌥T─▶ finishing ─▶ (paste, save) ─▶ playing ─▶ idle
///                    │            │
///                    └──esc/⌃⌥T───┴──esc──▶ cancelled (take discarded) ─▶ idle
///
/// ⌃⌥T while playing stops playback and starts a new take.
///
/// Every take gets a new `generation`; async work captures it and drops its
/// result if a newer take has started since (e.g. esc then ⌃⌥T quickly).
final class SessionController {
	enum State {
		case idle
		case starting
		case recording
		case finishing
		case playing
	}

	private(set) var state: State = .idle {
		didSet { onStateChange?() }
	}

	/// Menu-bar status line ("Speech model ready", "Downloading… 40%"...).
	private(set) var modelStatus = "Loading speech model…" {
		didSet { onStateChange?() }
	}

	var onStateChange: (() -> Void)?

	let store: TakeStore
	private let recorder = AudioRecorder()
	private let transcriber = Transcriber()
	private let player = Player()
	private let model = PanelModel()
	private lazy var panel = FloatingPanel(model: model, actions: PanelActions(
		replay: { [weak self] in self?.replayCurrent(slow: false) },
		replaySlow: { [weak self] in self?.replayCurrent(slow: true) },
		toggleStar: { [weak self] in self?.toggleStarCurrent() },
		close: { [weak self] in self?.closePanel() }
	))

	private var generation = 0
	/// Take being recorded, or the one shown in the panel afterwards.
	private var currentTakeId: UUID?
	private var recordingStartedAt: Date?
	/// Output sample rate before the mic was opened (see OutputRoute).
	private var outputRateBeforeRecording: Double?
	/// Whether this take used a Bluetooth headset mic (then playback waits
	/// for the headset to switch back to its high-quality profile).
	private var usedBluetoothInput = false
	private var transcription: Transcription?
	private var modelSettled = false

	init(store: TakeStore) {
		self.store = store

		player.onFinish = { [weak self] in
			self?.playbackFinished()
		}

		KeyboardShortcuts.onKeyDown(for: .toggleRecording) { [weak self] in
			self?.toggle()
		}
		KeyboardShortcuts.onKeyDown(for: .cancelRecording) { [weak self] in
			self?.cancel()
		}
		// After onKeyDown: registering a handler registers the hotkey, so Esc
		// must be disabled afterwards to stay free outside recordings.
		KeyboardShortcuts.disable(.cancelRecording)
	}

	/// Downloads/loads the on-device model at launch so the first take starts fast.
	func preloadModel() {
		Task {
			await prepareModel()
		}
	}

	/// Returns the analyzer format; `modelStatus` reflects the outcome.
	@discardableResult
	private func prepareModel(onDownload: (() -> Void)? = nil) async -> Result<AVAudioFormat, Error> {
		do {
			let format = try await transcriber.prepare { progress in
				onDownload?()
				self.trackDownload(progress)
			}
			modelSettled = true
			modelStatus = "Speech model ready"
			return .success(format)
		} catch {
			modelSettled = true
			modelStatus = "Speech model unavailable: \(error.localizedDescription)"
			return .failure(error)
		}
	}

	private func trackDownload(_ progress: Progress) {
		modelSettled = false
		Task {
			while !modelSettled, !progress.isFinished, !progress.isCancelled {
				modelStatus = "Downloading speech model \(Int(progress.fractionCompleted * 100))%"
				try? await Task.sleep(for: .milliseconds(500))
			}
		}
	}

	/// Brief "it's running" panel at launch / reopen (only when idle).
	func showRunningHint() {
		guard state == .idle else {
			return
		}
		let shortcut = KeyboardShortcuts.getShortcut(for: .toggleRecording)?.description ?? "the shortcut"
		currentTakeId = nil
		model.text = ""
		model.notice = "Menu-bar icon: waveform + mic, top right (red while recording)."
		model.hasTake = false
		model.phase = .info("LokiDictation is running — \(shortcut) to talk")
		panel.show()
		panel.scheduleFade()
	}

	// MARK: Hotkey actions

	func toggle() {
		switch state {
		case .idle, .playing:
			start()
		case .starting:
			cancel()
		case .recording:
			stop()
		case .finishing:
			break
		}
	}

	private func start() {
		player.stop()
		generation += 1
		let generation = generation
		state = .starting
		KeyboardShortcuts.enable(.cancelRecording)

		currentTakeId = nil
		transcription = nil
		model.text = ""
		model.notice = nil
		model.hasTake = false
		model.starred = false
		model.slow = false
		model.stopHint = KeyboardShortcuts.getShortcut(for: .toggleRecording)?.description ?? ""
		model.phase = .preparing("Starting…")
		panel.show()

		Task {
			guard await Permissions.requestMicrophone() else {
				if isCurrent(generation, .starting) {
					fail("Microphone access denied. Allow it in System Settings › Privacy & Security › Microphone.")
				}
				return
			}
			guard isCurrent(generation, .starting) else {
				return
			}

			let prepared = await prepareModel {
				if self.isCurrent(generation, .starting) {
					self.model.phase = .preparing("Downloading speech model…")
				}
			}
			guard isCurrent(generation, .starting) else {
				return
			}

			do {
				let format = try prepared.get()
				let transcription = try transcriber.makeTranscription()
				let id = UUID()
				let url = try store.prepareAudioURL(for: id)
				currentTakeId = id
				// Per take, so a late notification from a previous take
				// can't stop this one.
				recorder.onInterrupted = {
					Task { @MainActor in
						guard self.isCurrent(generation, .recording) else {
							return
						}
						self.inputDeviceChanged()
					}
				}
				let stream: AsyncStream<AVAudioPCMBuffer>
				do {
					let output = OutputRoute.current()
					outputRateBeforeRecording = output?.sampleRate
					let mic = OutputRoute.chooseInput(outputIsBluetooth: output?.isBluetooth == true)
					usedBluetoothInput = mic?.isBluetooth == true
					Log.write("record: mic=\(mic?.name ?? "default") bluetoothMic=\(usedBluetoothInput) bluetoothOutput=\(output?.isBluetooth == true)")
					stream = try await recorder.startWithTimeout(fileURL: url, analyzerFormat: format, inputDevice: mic?.deviceID)
				} catch {
					store.delete(id)
					currentTakeId = nil
					throw error
				}

				// Strong self is fine: the session lives as long as the app, and
				// `transcription` is replaced every take.
				transcription.onUpdate = { text in
					guard self.isCurrent(generation, .recording) || self.isCurrent(generation, .finishing) else {
						return
					}
					self.model.text = text
				}
				transcription.onFailure = { error in
					self.transcriptionFailed(error, generation: generation)
				}
				self.transcription = transcription
				transcription.begin(input: stream)

				let startedAt = Date()
				recordingStartedAt = startedAt
				state = .recording
				model.phase = .recording(since: startedAt)
			} catch {
				fail(error.localizedDescription)
			}
		}
	}

	private func stop() {
		guard state == .recording, let id = currentTakeId, let startedAt = recordingStartedAt, let transcription else {
			return
		}
		let generation = generation
		state = .finishing
		KeyboardShortcuts.disable(.cancelRecording)
		model.phase = .finishing
		// Where the text will be pasted: whatever is frontmost right now.
		let frontApp = NSWorkspace.shared.frontmostApplication

		Task {
			let recording = recorder.stop()
			// Bluetooth headsets switch profile back ~1 s after the mic closes;
			// wait for that (in parallel with finalize + paste) before playing.
			// Only when a headset mic was used: the built-in mic (chosen whenever
			// output is Bluetooth) never makes the headset switch profile.
			let rateBefore = outputRateBeforeRecording
			let mustWait = usedBluetoothInput
			let routeSettled = Task {
				if mustWait {
					await OutputRoute.waitUntilSettled(rateBeforeRecording: rateBefore)
				}
			}
			let text = await transcription.finish()
			guard isCurrent(generation, .finishing) else {
				return
			}
			model.text = text

			if !text.isEmpty {
				switch await Paster.paste(text) {
				case .pasted:
					break
				case .copiedOnly:
					addNotice("Copied to clipboard. Enable LokiDictation in System Settings › Privacy & Security › Accessibility to auto-paste.")
					Permissions.requestPostEvents()
				}
			} else {
				addNotice("Nothing recognized, nothing pasted.")
			}
			if let writeError = recording.writeError {
				addNotice("Audio recording failed: \(writeError.localizedDescription)")
			}

			let take = Take(
				id: id,
				createdAt: startedAt,
				duration: recording.duration,
				transcript: text,
				appName: frontApp?.localizedName,
				appBundleId: frontApp?.bundleIdentifier
			)
			do {
				try store.save(take)
				model.hasTake = true
			} catch {
				addNotice("Couldn't save the recording: \(error.localizedDescription)")
			}
			// Takes over 60 s also go to english-practice's AI review entries (~/i/english-practice/ai-reviews/entries/
			// record<N>/), then its server is asked to dispatch the review (ignored if it is down). Off the main actor,
			// after the paste; a failure is only logged, dictation is unaffected.
			if ReviewExporter.shouldExport(duration: recording.duration) && recording.writeError == nil {
				let audio = store.audioURL(for: id)
				let duration = recording.duration
				Task.detached(priority: .utility) {
					do {
						let folder = try ReviewExporter(entriesDirectory: ReviewExporter.defaultEntriesDirectory())
							.export(audio: audio, createdAt: startedAt, duration: duration)
						Log.write("review export: \(folder.path) (\(Int(duration)) s)")
						ReviewExporter.requestReviews()
					} catch {
						Log.write("review export failed: \(error)")
					}
				}
			}

			guard isCurrent(generation, .finishing) else {
				return
			}
			await routeSettled.value
			guard isCurrent(generation, .finishing) else {
				return
			}
			if recording.duration > 0 {
				play(take: id, slow: false)
			} else {
				state = .idle
				model.phase = .done
				panel.scheduleFade()
			}
		}
	}

	func cancel() {
		guard state == .starting || state == .recording else {
			return
		}
		generation += 1
		KeyboardShortcuts.disable(.cancelRecording)
		state = .idle
		recorder.stop()
		transcription?.cancel()
		transcription = nil
		if let id = currentTakeId {
			store.delete(id)
		}
		currentTakeId = nil
		panel.hide()
	}

	/// The mic changed mid-take (e.g. AirPods connected): the engine stopped,
	/// so end the take normally with what was captured.
	private func inputDeviceChanged() {
		guard state == .recording else {
			return
		}
		addNotice("Microphone changed, recording stopped.")
		stop()
	}

	/// Notices accumulate (one per line) instead of replacing each other.
	private func addNotice(_ notice: String) {
		model.notice = [model.notice, notice].compactMap { $0 }.joined(separator: "\n")
	}

	private func transcriptionFailed(_ error: Error, generation: Int) {
		guard isCurrent(generation, .recording) else {
			return
		}
		recorder.stop()
		transcription?.cancel()
		transcription = nil
		if let id = currentTakeId {
			store.delete(id)
		}
		currentTakeId = nil
		fail("Speech recognition failed: \(error.localizedDescription)")
	}

	private func isCurrent(_ generation: Int, _ state: State) -> Bool {
		generation == self.generation && self.state == state
	}

	private func fail(_ message: String) {
		KeyboardShortcuts.disable(.cancelRecording)
		state = .idle
		model.phase = .message(message)
		panel.show()
		panel.scheduleFade()
	}

	// MARK: Playback

	private func play(take id: UUID, slow: Bool) {
		do {
			try player.play(store.audioURL(for: id), rate: slow ? Player.slowRate : 1)
			state = .playing
			model.slow = slow
			model.phase = .playing
			panel.show()
		} catch {
			state = .idle
			model.phase = .message("Couldn't play the recording: \(error.localizedDescription)")
			panel.show()
			panel.scheduleFade()
		}
	}

	private func playbackFinished() {
		guard state == .playing else {
			return
		}
		state = .idle
		model.phase = .done
		panel.scheduleFade()
	}

	/// Plays a take from the menu-bar Recent list, showing it in the panel.
	func playFromHistory(_ take: Take, slow: Bool) {
		guard state == .idle || state == .playing else {
			NSSound.beep()
			return
		}
		currentTakeId = take.id
		model.text = take.transcript
		model.notice = nil
		model.hasTake = true
		model.starred = take.starred
		play(take: take.id, slow: slow)
	}

	private func replayCurrent(slow: Bool) {
		guard let id = currentTakeId, model.hasTake, state == .idle || state == .playing else {
			return
		}
		play(take: id, slow: slow)
	}

	private func toggleStarCurrent() {
		guard let id = currentTakeId, model.hasTake else {
			return
		}
		setStarred(id, !model.starred)
	}

	func setStarred(_ id: UUID, _ starred: Bool) {
		do {
			try store.setStarred(id, starred)
			if id == currentTakeId {
				model.starred = starred
			}
		} catch {
			Log.write("star failed: \(error)")
			NSSound.beep()
		}
	}

	private func closePanel() {
		switch state {
		case .starting, .recording:
			cancel()
		case .finishing:
			// Ends within the finalization timeout (3 s), then paste + play.
			break
		case .playing:
			player.stop()
			state = .idle
			panel.hide()
		case .idle:
			panel.hide()
		}
	}
}
