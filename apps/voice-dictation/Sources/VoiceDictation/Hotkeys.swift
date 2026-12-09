import KeyboardShortcuts

extension KeyboardShortcuts.Name {
	/// Start / stop recording. User-configurable from "Change Shortcut…".
	static let toggleRecording = Self("toggleRecording", default: .init(.t, modifiers: [.control, .option]))
	/// Cancel the current recording. Only registered while recording, so Esc
	/// isn't taken away from other apps the rest of the time.
	static let cancelRecording = Self("cancelRecording", default: .init(.escape))
}
