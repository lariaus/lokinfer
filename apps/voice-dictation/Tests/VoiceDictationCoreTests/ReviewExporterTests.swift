import Foundation
import Testing
@testable import VoiceDictationCore

struct ReviewExporterTests {
	let root: URL
	let exporter: ReviewExporter
	let audio: URL

	init() throws {
		root = FileManager.default.temporaryDirectory
			.appendingPathComponent("ReviewExporterTests-\(UUID().uuidString)", isDirectory: true)
		exporter = ReviewExporter(entriesDirectory: root.appendingPathComponent("entries", isDirectory: true))
		try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
		audio = root.appendingPathComponent("take.m4a")
		try Data("fake aac".utf8).write(to: audio)
	}

	@Test func onlyOverSixtySeconds() {
		#expect(!ReviewExporter.shouldExport(duration: 59.9))
		#expect(!ReviewExporter.shouldExport(duration: 60))
		#expect(ReviewExporter.shouldExport(duration: 60.1))
	}

	@Test func firstIndexIsOneInAnEmptyOrMissingFolder() {
		#expect(exporter.nextIndex() == 1)
	}

	@Test func nextIndexFollowsTheHighestRecordFolder() throws {
		for name in ["record3", "record55", "record9", "notes", "recordX"] {
			try FileManager.default.createDirectory(
				at: exporter.entriesDirectory.appendingPathComponent(name), withIntermediateDirectories: true)
		}
		#expect(exporter.nextIndex() == 56)
	}

	@Test func exportWritesExactlyAudioAndEntry() throws {
		try FileManager.default.createDirectory(
			at: exporter.entriesDirectory.appendingPathComponent("record55"), withIntermediateDirectories: true)
		let created = Date(timeIntervalSince1970: 1_796_986_714.372)
		let folder = try exporter.export(audio: audio, createdAt: created, duration: 92.4764)
		#expect(folder.lastPathComponent == "record56")
		let files = try FileManager.default.contentsOfDirectory(atPath: folder.path).sorted()
		#expect(files == ["audio.m4a", "entry.json"])
		#expect(try Data(contentsOf: folder.appendingPathComponent("audio.m4a")) == Data("fake aac".utf8))

		let entry = try JSONDecoder().decode(
			ReviewExporter.Entry.self, from: Data(contentsOf: folder.appendingPathComponent("entry.json")))
		#expect(entry.source.id == 56)
		#expect(entry.source.createdAt == 1_796_986_714_372)
		#expect(entry.source.path == audio.path)
		#expect(entry.source.origin == "LokiDictation")
		#expect(entry.recorddb.id == 56)
		#expect(entry.recorddb.name == "LokiDictation 56")
		#expect(entry.recorddb.createdAt == 1_796_986_714_372)
		#expect(entry.recorddb.favorite == false)
		#expect(entry.recorddb.mimeType == "audio/mp4")
		#expect(entry.recorddb.ext == ".m4a")
		#expect(entry.recorddb.durationSeconds == 92.476)
		#expect(entry.recorddb.label == "")
		#expect(entry.recorddb.howToReview == ReviewExporter.howToReview)
		#expect(entry.recorddb.reviews == "structured-speaking")
	}

	@Test func failedCopyLeavesNoFolder() throws {
		let missing = root.appendingPathComponent("missing.m4a")
		#expect(throws: (any Error).self) {
			try exporter.export(audio: missing, createdAt: Date(), duration: 61)
		}
		let names = (try? FileManager.default.contentsOfDirectory(atPath: exporter.entriesDirectory.path)) ?? []
		#expect(names.isEmpty)
	}
}
