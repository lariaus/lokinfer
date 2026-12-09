import Foundation

/// Appends timestamped lines to ~/Library/Logs/LokiDictation.log (and
/// stderr). The unified log doesn't reliably surface NSLog from the app when
/// it's launched from Finder, so this file is the place to read when
/// debugging a real session.
nonisolated enum Log {
	static let fileURL = FileManager.default.homeDirectoryForCurrentUser
		.appendingPathComponent("Library/Logs/LokiDictation.log")

	private static let lock = NSLock()

	static func write(_ message: String) {
		let line = "\(Date().formatted(.iso8601)) \(message)\n"
		FileHandle.standardError.write(Data(line.utf8))
		lock.withLock {
			guard let data = line.data(using: .utf8) else {
				return
			}
			if let handle = try? FileHandle(forWritingTo: fileURL) {
				handle.seekToEndOfFile()
				handle.write(data)
				try? handle.close()
			} else {
				try? data.write(to: fileURL)
			}
		}
	}
}
