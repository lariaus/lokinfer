import Foundation

/// File-based take storage:
///
///     <root>/takes/<uuid>/audio.m4a
///     <root>/takes/<uuid>/take.json
///
/// The folder is created when recording starts (the recorder writes audio.m4a
/// into it live); take.json is only written once the take is complete, so a
/// folder without take.json is an aborted/in-progress take.
public final class TakeStore: @unchecked Sendable {
	/// Non-starred takes older than this are deleted by `purge(now:)`.
	public static let retention: TimeInterval = 3 * 24 * 3600

	public let takesDirectory: URL
	private let fileManager = FileManager.default

	public init(root: URL) {
		takesDirectory = root.appendingPathComponent("takes", isDirectory: true)
	}

	/// ~/Library/Application Support/LokiDictation
	public static func defaultRoot() -> URL {
		let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
		return support.appendingPathComponent("LokiDictation", isDirectory: true)
	}

	public func directory(for id: UUID) -> URL {
		takesDirectory.appendingPathComponent(id.uuidString, isDirectory: true)
	}

	public func audioURL(for id: UUID) -> URL {
		directory(for: id).appendingPathComponent("audio.m4a")
	}

	private func metadataURL(for id: UUID) -> URL {
		directory(for: id).appendingPathComponent("take.json")
	}

	/// Creates the take's folder and returns where its audio should be written.
	public func prepareAudioURL(for id: UUID) throws -> URL {
		try fileManager.createDirectory(at: directory(for: id), withIntermediateDirectories: true)
		return audioURL(for: id)
	}

	public func save(_ take: Take) throws {
		try fileManager.createDirectory(at: directory(for: take.id), withIntermediateDirectories: true)
		let encoder = JSONEncoder()
		encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
		encoder.dateEncodingStrategy = .iso8601
		try encoder.encode(take).write(to: metadataURL(for: take.id), options: .atomic)
	}

	public func load(_ id: UUID) -> Take? {
		guard let data = try? Data(contentsOf: metadataURL(for: id)) else {
			return nil
		}
		let decoder = JSONDecoder()
		decoder.dateDecodingStrategy = .iso8601
		return try? decoder.decode(Take.self, from: data)
	}

	/// All complete takes, newest first.
	public func list() -> [Take] {
		takeFolderIds()
			.compactMap { load($0) }
			.sorted { $0.createdAt > $1.createdAt }
	}

	public enum StoreError: Error {
		case takeNotFound
	}

	public func setStarred(_ id: UUID, _ starred: Bool) throws {
		guard var take = load(id) else {
			throw StoreError.takeNotFound
		}
		take.starred = starred
		try save(take)
	}

	public func delete(_ id: UUID) {
		try? fileManager.removeItem(at: directory(for: id))
	}

	/// Deletes non-starred takes older than `retention`, plus incomplete take
	/// folders (no take.json, e.g. app quit mid-recording) older than that.
	/// Returns the deleted ids.
	@discardableResult
	public func purge(now: Date) -> [UUID] {
		let cutoff = now.addingTimeInterval(-Self.retention)
		var deleted: [UUID] = []
		for id in takeFolderIds() {
			if let take = load(id) {
				if !take.starred && take.createdAt < cutoff {
					delete(id)
					deleted.append(id)
				}
			} else if let created = folderCreationDate(id), created < cutoff {
				delete(id)
				deleted.append(id)
			}
		}
		return deleted
	}

	private func takeFolderIds() -> [UUID] {
		let names = (try? fileManager.contentsOfDirectory(atPath: takesDirectory.path)) ?? []
		return names.compactMap { UUID(uuidString: $0) }
	}

	private func folderCreationDate(_ id: UUID) -> Date? {
		let attributes = try? fileManager.attributesOfItem(atPath: directory(for: id).path)
		return attributes?[.creationDate] as? Date
	}
}
