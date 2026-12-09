import AppKit
import KeyboardShortcuts
import SwiftUI

private struct ShortcutSettingsView: View {
	var body: some View {
		Form {
			KeyboardShortcuts.Recorder("Start / stop recording:", name: .toggleRecording)
			Text("Esc cancels a recording in progress.")
				.font(.callout)
				.foregroundStyle(.secondary)
		}
		.padding(20)
		.frame(width: 380)
	}
}

/// "Change Shortcut…" window: the only time the app comes to the front, since
/// the recorder field needs keyboard focus. Closing it hands focus back.
final class ShortcutWindow: NSObject, NSWindowDelegate {
	private var window: NSWindow?
	/// The app that was frontmost before we activated, to hand focus back.
	private var previousApp: NSRunningApplication?

	func show() {
		if window == nil {
			let window = NSWindow(contentViewController: NSHostingController(rootView: ShortcutSettingsView()))
			window.title = "LokiDictation Shortcut"
			window.styleMask = [.titled, .closable]
			window.isReleasedWhenClosed = false
			window.delegate = self
			window.center()
			self.window = window
		}
		if !NSApp.isActive {
			previousApp = NSWorkspace.shared.frontmostApplication
		}
		NSApp.activate()
		window?.makeKeyAndOrderFront(nil)
	}

	func windowWillClose(_ notification: Notification) {
		// Give focus back to the app the user came from.
		if let previousApp {
			// Cooperative activation (macOS 14+): yield, then let it activate.
			NSApp.yieldActivation(to: previousApp)
			previousApp.activate()
		} else {
			NSApp.hide(nil)
		}
		previousApp = nil
	}
}
