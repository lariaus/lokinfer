import Foundation

/// Copies long takes into english-practice's AI review entries (`~/i/english-practice/ai-reviews/entries/`), reviewed
/// as structured-speaking by its automatic review orchestrator (english-practice docs/ai-reviews-agent-orchestration.md):
///
///     <entries>/record<N>/audio.m4a
///     <entries>/record<N>/entry.json
///
/// N is the next number after the highest existing `record<N>` folder. Nothing else is written there (no transcript:
/// the review process regenerates it). Callers run this after the text was pasted and ignore its errors, so a failed
/// export never affects dictation.
public struct ReviewExporter: Sendable {
	/// Only takes strictly longer than this are exported.
	public static let minDuration: TimeInterval = 60

	public static let howToReview = "I'm a SWE, working on Graph Compilers and GPU Kernels. This may be a prompt or review or something else about my work. Review it the default way. If I do something very wrong I'm happy to be corrected, but don't focus on correcting me. Focus more on structural speaking skills like always. Also, the transcript might be off because the jargon might not be known by the model, take that into account. Context: LLVM, MLIR, Cuda, MegaKernels, Kernel fusion, LLMs, Serving, Inference"

	public let entriesDirectory: URL

	public init(entriesDirectory: URL) {
		self.entriesDirectory = entriesDirectory
	}

	/// ~/i/english-practice/ai-reviews/entries
	public static func defaultEntriesDirectory() -> URL {
		FileManager.default.homeDirectoryForCurrentUser
			.appendingPathComponent("i/english-practice/ai-reviews/entries", isDirectory: true)
	}

	/// english-practice's native server (the Mac CLI) on its usual port.
	public static let doReviewsURL = URL(string: "http://127.0.0.1:8000/ai-reviews/do-reviews")!

	/// Tells the english-practice server to dispatch the pending reviews (the new entry included). Fire and forget: a
	/// server that is down or slow is ignored (its own 2-minute scan picks the entry up once it runs).
	public static func requestReviews() {
		var request = URLRequest(url: doReviewsURL, timeoutInterval: 1)
		request.httpMethod = "POST"
		URLSession.shared.dataTask(with: request) { _, _, _ in }.resume()
	}

	public static func shouldExport(duration: TimeInterval) -> Bool {
		duration > minDuration
	}

	/// Highest N among `record<N>` folders + 1 (1 when there are none).
	public func nextIndex() -> Int {
		let names = (try? FileManager.default.contentsOfDirectory(atPath: entriesDirectory.path)) ?? []
		let used = names.compactMap { name -> Int? in
			guard name.hasPrefix("record") else {
				return nil
			}
			return Int(name.dropFirst("record".count))
		}
		return (used.max() ?? 0) + 1
	}

	public struct Entry: Codable, Equatable, Sendable {
		public struct Source: Codable, Equatable, Sendable {
			public var id: Int
			public var createdAt: Int64
			public var path: String
			public var origin: String
		}
		public struct RecordDB: Codable, Equatable, Sendable {
			public var id: Int
			public var name: String
			public var createdAt: Int64
			public var favorite: Bool
			public var mimeType: String
			public var ext: String
			public var durationSeconds: Double
			public var label: String
			public var howToReview: String
			public var reviews: String
		}
		public var source: Source
		public var recorddb: RecordDB
	}

	public static func makeEntry(index: Int, createdAt: Date, duration: TimeInterval, sourcePath: String) -> Entry {
		let ms = Int64((createdAt.timeIntervalSince1970 * 1000).rounded())
		return Entry(
			source: .init(id: index, createdAt: ms, path: sourcePath, origin: "LokiDictation"),
			recorddb: .init(
				id: index,
				name: "LokiDictation \(index)",
				createdAt: ms,
				favorite: false,
				mimeType: "audio/mp4",  // AudioRecorder writes AAC in an MPEG-4 (.m4a) container
				ext: ".m4a",
				durationSeconds: (duration * 1000).rounded() / 1000,
				label: "",
				howToReview: howToReview,
				reviews: "structured-speaking"  // only takes of 60 s or more are exported, all queued for review
			)
		)
	}

	/// Creates `record<N>/` with a copy of `audio` and its entry.json; returns the folder. Takes the next free N even if
	/// another writer created a folder meanwhile (createDirectory without intermediates fails on an existing folder).
	@discardableResult
	public func export(audio: URL, createdAt: Date, duration: TimeInterval) throws -> URL {
		let fm = FileManager.default
		try fm.createDirectory(at: entriesDirectory, withIntermediateDirectories: true)
		var index = nextIndex()
		var folder = entriesDirectory.appendingPathComponent("record\(index)", isDirectory: true)
		for _ in 0..<100 {
			do {
				try fm.createDirectory(at: folder, withIntermediateDirectories: false)
				break
			} catch let e as CocoaError where e.code == .fileWriteFileExists {
				index += 1
				folder = entriesDirectory.appendingPathComponent("record\(index)", isDirectory: true)
			}
		}
		do {
			try fm.copyItem(at: audio, to: folder.appendingPathComponent("audio.m4a"))
			let entry = Self.makeEntry(index: index, createdAt: createdAt, duration: duration, sourcePath: audio.path)
			let encoder = JSONEncoder()
			encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
			try encoder.encode(entry).write(to: folder.appendingPathComponent("entry.json"), options: .atomic)
		} catch {
			try? fm.removeItem(at: folder)  // no half-written entry for the review process to trip on
			throw error
		}
		return folder
	}
}
