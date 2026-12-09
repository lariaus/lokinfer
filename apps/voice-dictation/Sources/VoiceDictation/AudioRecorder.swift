import AudioToolbox
@preconcurrency import AVFoundation  // AVAudioPCMBuffer is not Sendable: each buffer has one owner (tap -> stream -> transcriber)

/// Captures the default microphone once and feeds two consumers:
/// - a 48 kHz mono AAC .m4a file (for playback),
/// - a stream of buffers converted to the analyzer's format (for recognition).
///
/// The tap callback runs on the audio thread, hence nonisolated + a lock.
nonisolated final class AudioRecorder: @unchecked Sendable {
	enum RecorderError: LocalizedError {
		case noInputDevice
		case converterUnavailable
		case timedOut

		var errorDescription: String? {
			switch self {
			case .noInputDevice: "No microphone input available."
			case .converterUnavailable: "Couldn't convert microphone audio for recognition."
			case .timedOut: "Starting the microphone timed out. Try again - if it keeps happening, quit and reopen LokiDictation."
			}
		}
	}

	/// Result of a finished recording.
	struct Recording {
		var duration: TimeInterval
		/// First file write error, if any (the file may be truncated/empty).
		var writeError: Error?
	}

	/// Fixed file format. AAC encoding fails for some native mic rates (e.g.
	/// 16/24 kHz AirPods, 88.2/96 kHz interfaces), so always resample to this.
	private static let fileFormat = AVAudioFormat(
		commonFormat: .pcmFormatFloat32,
		sampleRate: 48_000,
		channels: 1,
		interleaved: false
	)!

	/// Called (on an arbitrary thread) when the input device changes mid-take,
	/// which stops the engine; the take should be ended. Lock-protected: set
	/// on the main thread, read on the notification thread.
	var onInterrupted: (@Sendable () -> Void)? {
		get { lock.withLock { _onInterrupted } }
		set { lock.withLock { _onInterrupted = newValue } }
	}
	private var _onInterrupted: (@Sendable () -> Void)?

	private let engine = AVAudioEngine()
	private var configObserver: NSObjectProtocol?
	private var writeError: Error?
	private let lock = NSLock()
	private var file: AVAudioFile?
	private var fileConverter: AVAudioConverter?
	private var analyzerConverter: AVAudioConverter?
	private var analyzerFormat: AVAudioFormat?
	private var continuation: AsyncStream<AVAudioPCMBuffer>.Continuation?
	private var framesWritten: AVAudioFramePosition = 0
	private var fileSampleRate: Double = 0

	/// Same work as start(), but off the calling thread and raced against a
	/// timeout - a real, confirmed-on-device bug: `start()`'s own
	/// `input.outputFormat(forBus:)` call hung forever inside AVAudioEngine's
	/// internal dispatch_sync once, and since SessionController calls
	/// start() synchronously from the main actor, that froze the entire
	/// app's main thread - including the global hotkey, which Carbon
	/// dispatches on that same run loop - for over a week before anyone
	/// noticed. This can't un-wedge AVAudioEngine itself (there's no API to
	/// cancel a stuck call; the background thread doing the real work stays
	/// blocked forever), but it keeps the app responsive and fails visibly
	/// instead of hanging silently.
	func startWithTimeout(
		fileURL: URL,
		analyzerFormat: AVAudioFormat,
		inputDevice: AudioDeviceID?,
		timeout: TimeInterval = 5
	) async throws -> AsyncStream<AVAudioPCMBuffer> {
		try await withThrowingTaskGroup(of: AsyncStream<AVAudioPCMBuffer>.self) { group in
			group.addTask {
				try await withCheckedThrowingContinuation { continuation in
					DispatchQueue.global(qos: .userInitiated).async {
						do {
							let stream = try self.start(fileURL: fileURL, analyzerFormat: analyzerFormat, inputDevice: inputDevice)
							continuation.resume(returning: stream)
						} catch {
							continuation.resume(throwing: error)
						}
					}
				}
			}
			group.addTask {
				try await Task.sleep(nanoseconds: UInt64(timeout * 1_000_000_000))
				Log.write("record: start() did not return within \(timeout)s - treating it as stuck rather than waiting further")
				throw RecorderError.timedOut
			}
			defer { group.cancelAll() }
			guard let result = try await group.next() else {
				throw RecorderError.timedOut
			}
			return result
		}
	}

	/// Starts capturing. Buffers are queued in the returned stream until the
	/// analyzer consumes them, so nothing said right after the hotkey is lost.
	func start(fileURL: URL, analyzerFormat: AVAudioFormat, inputDevice: AudioDeviceID?) throws -> AsyncStream<AVAudioPCMBuffer> {
		let input = engine.inputNode
		// AVAudioEngine has no device API on macOS; the input node's HAL unit
		// takes the device directly (must be set while the engine is stopped).
		if let inputDevice {
			// withAudioUnit (macOS 27) lends the unit for the call only.
			let status: OSStatus? = input.withAudioUnit { unit in
				guard let unit else {
					return nil
				}
				var id = inputDevice
				return AudioUnitSetProperty(
					unit,
					kAudioOutputUnitProperty_CurrentDevice,
					kAudioUnitScope_Global,
					0,
					&id,
					UInt32(MemoryLayout<AudioDeviceID>.size)
				)
			}
			if let status, status != noErr {
				Log.write("record: couldn't select input device \(inputDevice) (status \(status)), using default")
			}
		}
		let inputFormat = input.outputFormat(forBus: 0)
		Log.write("record: input format \(Int(inputFormat.sampleRate)) Hz, \(inputFormat.channelCount) ch")
		guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
			throw RecorderError.noInputDevice
		}

		// No explicit bit rate: a fixed one is rejected for some sample rates.
		let settings: [String: Any] = [
			AVFormatIDKey: kAudioFormatMPEG4AAC,
			AVSampleRateKey: Self.fileFormat.sampleRate,
			AVNumberOfChannelsKey: 1
		]
		let file = try AVAudioFile(
			forWriting: fileURL,
			settings: settings,
			commonFormat: .pcmFormatFloat32,
			interleaved: false
		)
		var fileConverter: AVAudioConverter?
		if inputFormat != file.processingFormat {
			guard let converter = AVAudioConverter(from: inputFormat, to: file.processingFormat) else {
				throw RecorderError.converterUnavailable
			}
			converter.downmix = true
			fileConverter = converter
		}

		guard let analyzerConverter = AVAudioConverter(from: inputFormat, to: analyzerFormat) else {
			throw RecorderError.converterUnavailable
		}
		analyzerConverter.downmix = true

		let (stream, continuation) = AsyncStream<AVAudioPCMBuffer>.makeStream()

		lock.withLock {
			self.file = file
			self.fileConverter = fileConverter
			self.analyzerConverter = analyzerConverter
			self.analyzerFormat = analyzerFormat
			self.continuation = continuation
			self.framesWritten = 0
			self.fileSampleRate = file.processingFormat.sampleRate
			self.writeError = nil
		}

		configObserver = NotificationCenter.default.addObserver(
			forName: .AVAudioEngineConfigurationChange,
			object: engine,
			queue: nil
		) { [weak self] _ in
			// Also posted for changes that don't stop capture (e.g. output
			// device); only a stopped engine means the take was cut.
			guard let self, !self.engine.isRunning else {
				return
			}
			self.onInterrupted?()
		}

		engine.prepare()
		do {
			// The macOS 27 error variant reaches Swift only as an unfinished
			// __installTap (NS_REFINED_FOR_SWIFT, error imported as `()` in
			// SDK 27.2): keep the block-only call (one deprecation warning).
			input.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { [weak self] buffer, _ in
				self?.handle(buffer)
			}
			try engine.start()
		} catch {
			input.removeTap(onBus: 0)
			removeConfigObserver()
			lock.withLock { reset() }
			throw error
		}
		return stream
	}

	/// Stops capturing, closes the file and ends the analyzer stream.
	/// Safe to call when not recording.
	@discardableResult
	func stop() -> Recording {
		removeConfigObserver()
		engine.inputNode.removeTap(onBus: 0)
		engine.stop()
		return lock.withLock {
			let duration = fileSampleRate > 0 ? Double(framesWritten) / fileSampleRate : 0
			let recording = Recording(duration: duration, writeError: writeError)
			reset()
			return recording
		}
	}

	private func removeConfigObserver() {
		if let configObserver {
			NotificationCenter.default.removeObserver(configObserver)
		}
		configObserver = nil
	}

	// Called with the lock held.
	private func reset() {
		continuation?.finish()
		continuation = nil
		file?.close()
		file = nil
		fileConverter = nil
		analyzerConverter = nil
		analyzerFormat = nil
	}

	private func handle(_ buffer: AVAudioPCMBuffer) {
		lock.withLock {
			guard let file else {
				return
			}

			// nil = resampler produced no output yet for this buffer (normal).
			let fileBuffer: AVAudioPCMBuffer? = if let fileConverter {
				Self.convert(buffer, with: fileConverter, to: file.processingFormat)
			} else {
				buffer
			}
			if let fileBuffer {
				do {
					try file.write(from: fileBuffer)
					framesWritten += AVAudioFramePosition(fileBuffer.frameLength)
				} catch {
					if writeError == nil {
						writeError = error
						Log.write("audio file write failed: \(error)")
					}
				}
			}

			if let analyzerConverter, let analyzerFormat,
			   let converted = Self.convert(buffer, with: analyzerConverter, to: analyzerFormat) {
				continuation?.yield(converted)
			}
		}
	}

	/// Converts one tap buffer (sample rate / channel count / sample format).
	private static func convert(
		_ buffer: AVAudioPCMBuffer,
		with converter: AVAudioConverter,
		to format: AVAudioFormat
	) -> AVAudioPCMBuffer? {
		let ratio = format.sampleRate / buffer.format.sampleRate
		let capacity = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up)) + 64
		guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
			return nil
		}
		var consumed = false
		var error: NSError?
		let status = converter.convert(to: output, error: &error) { _, inputStatus in
			if consumed {
				inputStatus.pointee = .noDataNow
				return nil
			}
			consumed = true
			inputStatus.pointee = .haveData
			return buffer
		}
		guard status != .error, output.frameLength > 0 else {
			return nil
		}
		return output
	}
}
