import Foundation
import Testing
@testable import VoiceDictationCore

struct TakeStoreTests {
	let root: URL
	let store: TakeStore

	init() throws {
		root = FileManager.default.temporaryDirectory
			.appendingPathComponent("VoiceDictationTests-\(UUID().uuidString)", isDirectory: true)
		store = TakeStore(root: root)
	}

	private func makeTake(ageHours: Double, now: Date, starred: Bool = false) throws -> Take {
		let take = Take(
			id: UUID(),
			createdAt: now.addingTimeInterval(-ageHours * 3600),
			duration: 2,
			transcript: "hello",
			starred: starred
		)
		_ = try store.prepareAudioURL(for: take.id)
		try store.save(take)
		return take
	}

	@Test func saveAndLoadRoundTrip() throws {
		let now = Date()
		let take = try makeTake(ageHours: 0, now: now)
		let loaded = try #require(store.load(take.id))
		#expect(loaded.id == take.id)
		#expect(loaded.transcript == "hello")
		#expect(abs(loaded.createdAt.timeIntervalSince(take.createdAt)) < 1)
	}

	@Test func listIsNewestFirst() throws {
		let now = Date()
		let old = try makeTake(ageHours: 5, now: now)
		let new = try makeTake(ageHours: 1, now: now)
		#expect(store.list().map(\.id) == [new.id, old.id])
	}

	@Test func listSkipsIncompleteFolders() throws {
		let now = Date()
		let take = try makeTake(ageHours: 1, now: now)
		_ = try store.prepareAudioURL(for: UUID()) // recording in progress, no take.json
		#expect(store.list().map(\.id) == [take.id])
	}

	@Test func purgeDeletesOnlyOldUnstarred() throws {
		let now = Date()
		let fresh = try makeTake(ageHours: 71, now: now)
		let old = try makeTake(ageHours: 73, now: now)
		let oldStarred = try makeTake(ageHours: 200, now: now, starred: true)

		let deleted = store.purge(now: now)

		#expect(deleted == [old.id])
		#expect(Set(store.list().map(\.id)) == [fresh.id, oldStarred.id])
		#expect(!FileManager.default.fileExists(atPath: store.directory(for: old.id).path))
	}

	@Test func purgeKeepsRecentIncompleteFolders() throws {
		let id = UUID()
		_ = try store.prepareAudioURL(for: id)
		store.purge(now: Date())
		#expect(FileManager.default.fileExists(atPath: store.directory(for: id).path))
	}

	@Test func starringProtectsFromPurge() throws {
		let now = Date()
		let take = try makeTake(ageHours: 100, now: now)
		try store.setStarred(take.id, true)
		#expect(store.load(take.id)?.starred == true)
		#expect(store.purge(now: now).isEmpty)

		try store.setStarred(take.id, false)
		#expect(store.purge(now: now) == [take.id])
	}
}

struct TakeStoreMissingTakeTests {
	@Test func starringMissingTakeThrows() {
		let root = FileManager.default.temporaryDirectory
			.appendingPathComponent("VoiceDictationTests-\(UUID().uuidString)", isDirectory: true)
		let store = TakeStore(root: root)
		#expect(throws: TakeStore.StoreError.takeNotFound) {
			try store.setStarred(UUID(), true)
		}
	}
}
