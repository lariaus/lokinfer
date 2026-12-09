@preconcurrency import AVFoundation
import CLokinfer

/// Speech to text with lokinfer (Qwen3-ASR-1.7B on the GPU, real time through the C API's StreamingTranscriber,
/// include/lokinfer/c/stt.h). The model loads once (launch preload or first take); each take gets its own
/// `Transcription`, so a late update or a slow cancel from a previous take can never touch the current one.
/// Every lokinfer call runs on one serial queue: the C objects are not thread-safe, and one model serves all takes.
final class Transcriber {
	enum TranscriberError: LocalizedError {
		case loadFailed(String)

		var errorDescription: String? {
			switch self {
			case .loadFailed(let message): "The speech model couldn't load: \(message)"
			}
		}
	}

	/// What the recorder converts to: the model's input (16 kHz mono float32).
	nonisolated static let audioFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
	/// The model name (built on first use from the pinned Hugging Face checkpoint in ~/.cache/lokinfer) or a folder.
	nonisolated static let model = ProcessInfo.processInfo.environment["LOKI_DICTATION_MODEL"] ?? "qwen3-asr-1.7b"

	nonisolated static let queue = DispatchQueue(label: "lokinfer", qos: .userInitiated)

	/// Owned by `queue` (the class is main-actor isolated by default; the statics the queue touches are not).
	nonisolated(unsafe) private static var handle: OpaquePointer?
	private var prepareTask: Task<AVAudioFormat, Error>?
	private var loaded = false

	/// Loads the model (once; cheap after the first success, retried after a failure) and returns the audio format
	/// the recorder must convert to. `onDownloadProgress` is kept for the caller's interface: lokinfer reports no
	/// download progress through the C API.
	func prepare(onDownloadProgress: ((Progress) -> Void)? = nil) async throws -> AVAudioFormat {
		if loaded {
			return Self.audioFormat
		}
		if let prepareTask {
			return try await prepareTask.value
		}
		let task = Task { () throws -> AVAudioFormat in
			try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
				Self.queue.async {
					if Self.handle == nil {
						if let lib = Bundle.main.url(forResource: "lokinfer", withExtension: "metallib") {
							lk_stt_set_metallib(lib.path)
						}
						let started = Date()
						Self.handle = lk_stt_load(Self.model, nil, 0, 1)
						if Self.handle == nil {
							continuation.resume(throwing: TranscriberError.loadFailed(String(cString: lk_stt_last_error())))
							return
						}
						Log.write("lokinfer: \(Self.model) loaded in \(Int(Date().timeIntervalSince(started) * 1000)) ms")
					}
					continuation.resume()
				}
			}
			self.loaded = true
			return Self.audioFormat
		}
		prepareTask = task
		defer {
			prepareTask = nil
		}
		return try await task.value
	}

	/// A new stream for one take. `prepare()` must have succeeded.
	func makeTranscription() throws -> Transcription {
		guard loaded else {
			throw TranscriberError.loadFailed("not loaded")
		}
		return Transcription()
	}

	nonisolated fileprivate static func newStream() -> OpaquePointer? {
		dispatchPrecondition(condition: .onQueue(queue))
		guard let handle else {
			return nil
		}
		var options = lk_stt_stream_options(chunk_seconds: 2.0, unfixed_chunks: 2, unfixed_tokens: 5, language: nil, context: nil)
		return lk_stt_stream_new(handle, &options)
	}
}

/// The real-time transcription of a single take.
final class Transcription {
	/// Full live text after every update.
	var onUpdate: ((String) -> Void)?
	/// The stream failed (not called after cancel/finish).
	var onFailure: ((Error) -> Void)?

	private(set) var text = ""
	private var consumer: Task<Void, Never>?
	private var ended = false
	/// Owned by `Transcriber.queue`; cancel() may flag it from the main actor (lk_stt_stream_cancel is any-thread).
	nonisolated(unsafe) private var stream: OpaquePointer?
	nonisolated(unsafe) private var cancelled = false

	struct StreamError: LocalizedError {
		let message: String
		var errorDescription: String? { "Transcription failed: \(message)" }
	}

	fileprivate init() {}

	/// Starts consuming the recorder's 16 kHz buffers (returns immediately). Each buffer is pushed on the lokinfer
	/// queue; an update runs whenever 2 s of new audio is in, and its text is published on the main actor.
	func begin(input: AsyncStream<AVAudioPCMBuffer>) {
		consumer = Task { [weak self] in
			guard let self else {
				return
			}
			await self.onQueue { self.stream = Transcriber.newStream() }
			guard stream != nil else {
				self.fail(String(cString: lk_stt_last_error()))
				return
			}
			for await buffer in input {
				guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else {
					continue
				}
				// Copied: the recorder may reuse the buffer while the push waits for the queue.
				let pcm = Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength)))
				let update: String?? = await self.onQueue {
					guard let stream = self.stream, !self.cancelled else {
						return nil
					}
					let ran = pcm.withUnsafeBufferPointer { lk_stt_stream_push(stream, $0.baseAddress, $0.count, 16000, 1) }
					if ran < 0 {
						return .some(nil)
					}
					return ran > 0 ? .some(String(cString: lk_stt_stream_latest(stream).text)) : nil
				}
				switch update {
				case .some(.some(let text)):
					self.publish(text)
				case .some(.none):
					self.fail(String(cString: lk_stt_last_error()))
					return
				case .none:
					break
				}
			}
		}
	}

	/// Call once the recorder's stream has finished: flushes the tail (the final update) and returns the final text.
	/// Always returns within `timeout`, with whatever text it has by then.
	func finish(timeout: Duration = .seconds(5)) async -> String {
		ended = true
		let consumer = consumer
		// Main-actor box (both tasks below inherit the main actor): whichever task ends first resumes, once.
		final class Race {
			var resumed = false
			var timedOut = false
		}
		let race = Race()
		await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
			Task {
				await consumer?.value  // every buffer pushed
				let final: String? = await self.onQueue {
					guard let stream = self.stream, !self.cancelled else {
						return nil
					}
					return lk_stt_stream_finish(stream) >= 0 ? String(cString: lk_stt_stream_latest(stream).text) : nil
				}
				if let final {
					self.text = final
				}
				if !race.resumed {
					race.resumed = true
					continuation.resume()
				}
			}
			Task {
				try? await Task.sleep(for: timeout)
				if !race.resumed {
					race.resumed = true
					race.timedOut = true
					continuation.resume()
				}
			}
		}
		if race.timedOut {
			Log.write("finalization timed out, using partial text")
			cancel()
		}
		release()
		return text
	}

	/// Abandons the take (Esc). Returns immediately; the running update stops at its next token.
	func cancel() {
		ended = true
		onUpdate = nil
		onFailure = nil
		cancelled = true
		if let stream {
			lk_stt_stream_cancel(stream)
		}
		consumer?.cancel()
		release()
	}

	private func release() {
		Transcriber.queue.async {
			if let stream = self.stream {
				lk_stt_stream_free(stream)
				self.stream = nil
			}
		}
	}

	private func publish(_ text: String) {
		guard !cancelled else {
			return
		}
		self.text = text
		onUpdate?(text)
	}

	private func fail(_ message: String) {
		guard !ended else {
			return
		}
		Log.write("lokinfer stream error: \(message)")
		onFailure?(StreamError(message: message))
	}

	/// Runs `work` on the lokinfer queue and returns its result to the caller's actor.
	private func onQueue<T: Sendable>(_ work: @escaping @Sendable () -> T) async -> T {
		await withCheckedContinuation { continuation in
			Transcriber.queue.async {
				continuation.resume(returning: work())
			}
		}
	}
}
