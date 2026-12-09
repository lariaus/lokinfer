/// Builds the live transcript from the recognizer's result stream.
///
/// With volatile results enabled, the recognizer keeps sending a tentative
/// ("volatile") guess for the not-yet-finalized audio, then a final result for
/// that same range. So: a final result is appended and clears the volatile
/// tail; a volatile result replaces the volatile tail.
public struct TranscriptAssembler: Sendable {
	public private(set) var finalized = ""
	public private(set) var volatile = ""

	public init() {}

	public mutating func apply(_ text: String, isFinal: Bool) {
		if isFinal {
			finalized = Self.join(finalized, text)
			volatile = ""
		} else {
			volatile = text
		}
	}

	/// Finalized text followed by the current volatile guess.
	public var text: String {
		Self.join(finalized, volatile)
	}

	/// Joins two segments with a single space, without a space before leading
	/// punctuation, and with whitespace collapsed.
	static func join(_ a: String, _ b: String) -> String {
		let left = normalize(a)
		let right = normalize(b)
		if left.isEmpty {
			return right
		}
		if right.isEmpty {
			return left
		}
		if let first = right.first, ".,!?;:".contains(first) {
			return left + right
		}
		return left + " " + right
	}

	private static func normalize(_ s: String) -> String {
		s.split(whereSeparator: \.isWhitespace).joined(separator: " ")
	}
}
