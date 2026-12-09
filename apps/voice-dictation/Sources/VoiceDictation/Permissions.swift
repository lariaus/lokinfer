import AVFoundation
import CoreGraphics

/// Microphone and event-posting (Accessibility) checks (speech runs in lokinfer: no Speech Recognition permission).
enum Permissions {
	static func requestMicrophone() async -> Bool {
		switch AVCaptureDevice.authorizationStatus(for: .audio) {
		case .authorized:
			return true
		case .notDetermined:
			return await AVCaptureDevice.requestAccess(for: .audio)
		default:
			return false
		}
	}

	/// Whether we may post the synthetic ⌘V (System Settings › Privacy &
	/// Security › Accessibility).
	static var canPostEvents: Bool {
		CGPreflightPostEventAccess()
	}

	/// Shows the system prompt pointing to the Accessibility settings.
	static func requestPostEvents() {
		_ = CGRequestPostEventAccess()
	}
}
