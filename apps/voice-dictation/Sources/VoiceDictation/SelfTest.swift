import AVFoundation

/// `VoiceDictation --self-test-recorder`: records 2 s through the same mic
/// selection as a real take (no UI, no paste, file deleted), logs the result
/// to ~/Library/Logs/LokiDictation.log, then quits. Lets the recording path
/// be verified without anyone pressing the hotkey. Launch it with
/// `open -n ~/Applications/LokiDictation.app --args --self-test-recorder`
/// so macOS uses the app's own Microphone permission.
enum SelfTest {
	static let flag = "--self-test-recorder"

	static func runRecorder() async -> Int32 {
		let output = OutputRoute.current()
		let mic = OutputRoute.chooseInput(outputIsBluetooth: output?.isBluetooth == true)
		Log.write("selftest: output bluetooth=\(output?.isBluetooth == true) rate=\(output?.sampleRate.map { Int($0) } ?? 0); chosen mic=\(mic?.name ?? "default") bluetoothMic=\(mic?.isBluetooth == true)")

		let forced = OutputRoute.chooseInput(outputIsBluetooth: true)
		Log.write("selftest: if output were Bluetooth, mic would be \(forced?.name ?? "none") (bluetoothMic=\(forced?.isBluetooth == true)) \(forced?.isBluetooth == false ? "PASS" : "FAIL")")

		guard await Permissions.requestMicrophone() else {
			Log.write("selftest: FAIL no microphone permission")
			return 1
		}
		let format = Transcriber.audioFormat
		let url = FileManager.default.temporaryDirectory.appendingPathComponent("lokidictation-selftest.m4a")
		let recorder = AudioRecorder()
		do {
			let stream = try recorder.start(fileURL: url, analyzerFormat: format, inputDevice: mic?.deviceID)
			let counter = Task {
				var buffers = 0
				var frames = 0
				for await input in stream {
					buffers += 1
					frames += Int(input.frameLength)
				}
				return (buffers, frames)
			}
			try? await Task.sleep(for: .seconds(2))
			let recording = recorder.stop()
			let (buffers, frames) = await counter.value
			let after = OutputRoute.current()
			try? FileManager.default.removeItem(at: url)
			let ok = recording.duration > 1.5 && recording.writeError == nil && frames > 16_000
			Log.write("selftest: \(ok ? "PASS" : "FAIL") file duration=\(recording.duration)s writeError=\(recording.writeError.map { "\($0)" } ?? "none") analyzer buffers=\(buffers) frames=\(frames); output rate after=\(after?.sampleRate.map { Int($0) } ?? 0)")
			return ok ? 0 : 1
		} catch {
			Log.write("selftest: FAIL \(error)")
			return 1
		}
	}

	/// `VoiceDictation --self-test-file <audio>`: the take path without the microphone or the UI (S9 stop -> paste
	/// latency): the file is converted to the recorder's format and fed to a Transcription in 100 ms buffers at 1x,
	/// then the "stop" is timed: end of the audio -> final text (what the paste waits for). One JSON line on stdout.
	static let fileFlag = "--self-test-file"

	static func runFile(_ path: String) async -> Int32 {
		let transcriber = Transcriber()
		let t0 = Date()
		do {
			_ = try await transcriber.prepare()
		} catch {
			print("{\"error\": \"\(error.localizedDescription)\"}")
			return 1
		}
		let loadMs = Date().timeIntervalSince(t0) * 1000
		guard let pcm = readMono16k(path) else {
			print("{\"error\": \"cannot read \(path)\"}")
			return 1
		}
		guard let transcription = try? transcriber.makeTranscription() else {
			return 1
		}
		var updates = 0
		transcription.onUpdate = { _ in updates += 1 }
		let (stream, continuation) = AsyncStream<AVAudioPCMBuffer>.makeStream()
		transcription.begin(input: stream)
		let block = 1600  // 100 ms at 16 kHz
		let start = Date()
		var at = 0
		while at < pcm.count {
			let n = min(block, pcm.count - at)
			let due = Double(at + n) / 16000
			let wait = due - Date().timeIntervalSince(start)
			if wait > 0 {
				try? await Task.sleep(for: .milliseconds(Int(wait * 1000)))
			}
			let buf = AVAudioPCMBuffer(pcmFormat: Transcriber.audioFormat, frameCapacity: AVAudioFrameCount(n))!
			buf.frameLength = AVAudioFrameCount(n)
			pcm.withUnsafeBufferPointer { src in
				buf.floatChannelData![0].update(from: src.baseAddress! + at, count: n)
			}
			continuation.yield(buf)
			at += n
		}
		let stop = Date()  // the user lets go of the hotkey here
		continuation.finish()
		let text = await transcription.finish()
		let stopMs = Date().timeIntervalSince(stop) * 1000
		let esc = text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
		print("{\"audio_s\": \(Double(pcm.count) / 16000), \"load_ms\": \(Int(loadMs)), \"updates\": \(updates), \"stop_to_text_ms\": \(Int(stopMs)), \"text\": \"\(esc)\"}")
		Log.write("selftest-file: \(path) stop->text \(Int(stopMs)) ms, \(updates) updates")
		return text.isEmpty ? 1 : 0
	}

	/// Any file AVAudioFile reads, as 16 kHz mono float32 (AVAudioConverter, the recorder's own conversion).
	private static func readMono16k(_ path: String) -> [Float]? {
		guard let file = try? AVAudioFile(forReading: URL(fileURLWithPath: path)),
			  let inBuf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)),
			  (try? file.read(into: inBuf)) != nil,
			  let conv = AVAudioConverter(from: file.processingFormat, to: Transcriber.audioFormat) else {
			return nil
		}
		let cap = AVAudioFrameCount(Double(inBuf.frameLength) * 16000 / file.processingFormat.sampleRate) + 1024
		guard let out = AVAudioPCMBuffer(pcmFormat: Transcriber.audioFormat, frameCapacity: cap) else {
			return nil
		}
		var fed = false
		var err: NSError?
		conv.convert(to: out, error: &err) { _, status in
			if fed {
				status.pointee = .endOfStream
				return nil
			}
			fed = true
			status.pointee = .haveData
			return inBuf
		}
		guard err == nil, let data = out.floatChannelData else {
			return nil
		}
		return Array(UnsafeBufferPointer(start: data[0], count: Int(out.frameLength)))
	}
}
