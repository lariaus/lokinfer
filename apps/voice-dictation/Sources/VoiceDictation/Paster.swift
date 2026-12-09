import AppKit
import CoreGraphics

/// Pastes text into whatever has keyboard focus: puts it on the clipboard,
/// posts a synthetic ⌘V, then restores the previous clipboard.
enum Paster {
	enum Outcome {
		case pasted
		/// No permission to post ⌘V: the text is left on the clipboard.
		case copiedOnly
	}

	private typealias Snapshot = [[NSPasteboard.PasteboardType: Data]]

	static func paste(_ text: String) async -> Outcome {
		let pasteboard = NSPasteboard.general
		let saved = snapshot(pasteboard)
		pasteboard.clearContents()
		pasteboard.setString(text, forType: .string)
		// Ask clipboard managers not to record this temporary entry
		// (nspasteboard.org convention).
		pasteboard.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.TransientType"))

		guard Permissions.canPostEvents else {
			Log.write("paste: no event-posting (Accessibility) permission, text left on clipboard")
			return .copiedOnly
		}

		await waitForModifierRelease()
		let ourChangeCount = pasteboard.changeCount
		postCommandV()
		Log.write("paste: posted ⌘V to \(NSWorkspace.shared.frontmostApplication?.localizedName ?? "?") (\(text.count) chars)")

		// Give the target app time to read the clipboard before restoring it.
		// Skip the restore if something else changed the clipboard meanwhile.
		try? await Task.sleep(for: .milliseconds(500))
		if pasteboard.changeCount == ourChangeCount {
			restore(saved, to: pasteboard)
		}
		return .pasted
	}

	/// The stop hotkey (⌃⌥T) may still be physically held; a ⌘V posted while
	/// ⌃/⌥ are down could reach the app as ⌃⌥⌘V. Wait (≤ 1 s) for release.
	private static func waitForModifierRelease() async {
		let held: CGEventFlags = [.maskControl, .maskAlternate, .maskShift, .maskCommand]
		for _ in 0..<50 {
			if CGEventSource.flagsState(.combinedSessionState).intersection(held).isEmpty {
				return
			}
			try? await Task.sleep(for: .milliseconds(20))
		}
	}

	private static func postCommandV() {
		let source = CGEventSource(stateID: .hidSystemState)
		let keyV: CGKeyCode = 9 // kVK_ANSI_V
		let down = CGEvent(keyboardEventSource: source, virtualKey: keyV, keyDown: true)
		let up = CGEvent(keyboardEventSource: source, virtualKey: keyV, keyDown: false)
		down?.flags = .maskCommand
		up?.flags = .maskCommand
		down?.post(tap: .cghidEventTap)
		up?.post(tap: .cghidEventTap)
	}

	private static func snapshot(_ pasteboard: NSPasteboard) -> Snapshot {
		(pasteboard.pasteboardItems ?? []).map { item in
			var entry: [NSPasteboard.PasteboardType: Data] = [:]
			for type in item.types {
				if let data = item.data(forType: type) {
					entry[type] = data
				}
			}
			return entry
		}
	}

	private static func restore(_ saved: Snapshot, to pasteboard: NSPasteboard) {
		pasteboard.clearContents()
		guard !saved.isEmpty else {
			return
		}
		let items = saved.map { entry in
			let item = NSPasteboardItem()
			for (type, data) in entry {
				item.setData(data, forType: type)
			}
			return item
		}
		pasteboard.writeObjects(items)
	}
}
