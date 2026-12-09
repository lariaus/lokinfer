import Foundation

/// One recording: the audio file plus what was recognized and pasted.
/// Persisted as take.json next to audio.m4a in the take's own folder.
public struct Take: Codable, Identifiable, Sendable, Equatable {
	public var id: UUID
	public var createdAt: Date
	public var duration: TimeInterval
	/// Final recognized text (what was pasted). Empty if nothing was recognized.
	public var transcript: String
	/// Starred takes are never purged.
	public var starred: Bool
	/// Frontmost app when recording stopped (where the text was pasted).
	public var appName: String?
	public var appBundleId: String?

	public init(
		id: UUID,
		createdAt: Date,
		duration: TimeInterval,
		transcript: String,
		starred: Bool = false,
		appName: String? = nil,
		appBundleId: String? = nil
	) {
		self.id = id
		self.createdAt = createdAt
		self.duration = duration
		self.transcript = transcript
		self.starred = starred
		self.appName = appName
		self.appBundleId = appBundleId
	}
}
