import AppKit
import KeyboardShortcuts
import ServiceManagement
import VoiceDictationCore

/// Menu items that run a closure (avoids a target/selector per item). The
/// closure rides along in `representedObject`; one shared target runs it.
private final class MenuAction: NSObject {
	static let target = MenuAction(nil)

	let handler: (() -> Void)?

	init(_ handler: (() -> Void)?) {
		self.handler = handler
	}

	@objc func run(_ sender: NSMenuItem) {
		(sender.representedObject as? MenuAction)?.handler?()
	}
}

private func actionItem(_ title: String, keyEquivalent: String = "", handler: @escaping () -> Void) -> NSMenuItem {
	let item = NSMenuItem(title: title, action: #selector(MenuAction.run(_:)), keyEquivalent: keyEquivalent)
	item.target = MenuAction.target
	item.representedObject = MenuAction(handler)
	return item
}

/// Menu-bar icon + menu. The menu is rebuilt each time it opens so the
/// Recent list and status are always current. Opening it doesn't activate
/// the app.
final class MenuBarController: NSObject, NSMenuDelegate {
	static let recentCount = 15

	private let statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
	private let session: SessionController
	private let shortcutWindow = ShortcutWindow()

	private static let timeFormatter: DateFormatter = {
		let formatter = DateFormatter()
		formatter.dateFormat = "EEE HH:mm"
		return formatter
	}()

	init(session: SessionController) {
		self.session = session
		super.init()

		let menu = NSMenu()
		menu.delegate = self
		statusItem.menu = menu
		updateIcon()
		session.onStateChange = { [weak self] in
			self?.updateIcon()
		}
		logPlacement()
	}

	/// Diagnostics: where the status item ended up and whether macOS shows it
	/// (a crowded menu bar hides items behind the notch).
	private func logPlacement() {
		Task {
			try? await Task.sleep(for: .seconds(2))
			let window = statusItem.button?.window
			let frame = window.map { NSStringFromRect($0.frame) } ?? "no window"
			let occlusion = window?.occlusionState.contains(.visible) == true ? "visible" : "not visible"
			let screens = NSScreen.screens.map { "\(NSStringFromRect($0.frame)) safeArea=\($0.safeAreaInsets.top)" }
			Log.write("status item isVisible=\(statusItem.isVisible) image=\(statusItem.button?.image != nil) frame=\(frame) occlusion=\(occlusion) screens=\(screens)")
			Log.write("toggle hotkey=\(KeyboardShortcuts.getShortcut(for: .toggleRecording)?.description ?? "none")")
		}
	}

	private func updateIcon() {
		let recording = session.state == .recording || session.state == .starting
		// Same symbol as the app icon: a plain mic is easily mistaken for
		// macOS's own microphone indicators. Red while recording.
		let image = NSImage(systemSymbolName: "waveform.and.mic", accessibilityDescription: "LokiDictation")
		image?.isTemplate = true
		statusItem.button?.image = image
		statusItem.button?.contentTintColor = recording ? .systemRed : nil
	}

	func menuNeedsUpdate(_ menu: NSMenu) {
		menu.removeAllItems()

		let status = NSMenuItem(title: session.modelStatus, action: nil, keyEquivalent: "")
		status.isEnabled = false
		menu.addItem(status)
		if !Permissions.canPostEvents {
			menu.addItem(actionItem("Enable Auto-Paste (Accessibility)…") {
				Permissions.requestPostEvents()
			})
		}

		menu.addItem(.separator())
		let takes = Array(session.store.list().prefix(Self.recentCount))
		let header = NSMenuItem(title: takes.isEmpty ? "No recordings yet" : "Recent", action: nil, keyEquivalent: "")
		header.isEnabled = false
		menu.addItem(header)
		for take in takes {
			menu.addItem(recentItem(for: take))
		}

		menu.addItem(.separator())
		menu.addItem(actionItem("Change Shortcut…") { [weak self] in
			self?.shortcutWindow.show()
		})
		let login = actionItem("Launch at Login") {
			Self.toggleLaunchAtLogin()
		}
		login.state = SMAppService.mainApp.status == .enabled ? .on : .off
		menu.addItem(login)
		menu.addItem(actionItem("Open Recordings Folder") { [weak self] in
			guard let self else {
				return
			}
			try? FileManager.default.createDirectory(at: session.store.takesDirectory, withIntermediateDirectories: true)
			NSWorkspace.shared.open(session.store.takesDirectory)
		})
		menu.addItem(.separator())
		menu.addItem(actionItem("Quit LokiDictation", keyEquivalent: "q") {
			NSApp.terminate(nil)
		})
	}

	private func recentItem(for take: Take) -> NSMenuItem {
		let text = take.transcript.isEmpty ? "(nothing recognized)" : take.transcript
		let snippet = text.count > 48 ? String(text.prefix(48)) + "…" : text
		let star = take.starred ? "★ " : ""
		let item = NSMenuItem(title: "\(star)\(Self.timeFormatter.string(from: take.createdAt)) — \(snippet)", action: nil, keyEquivalent: "")
		item.toolTip = text

		let submenu = NSMenu()
		submenu.addItem(actionItem("Play") { [weak self] in
			self?.session.playFromHistory(take, slow: false)
		})
		submenu.addItem(actionItem("Play at 0.75×") { [weak self] in
			self?.session.playFromHistory(take, slow: true)
		})
		submenu.addItem(actionItem(take.starred ? "Unstar" : "Star (keep forever)") { [weak self] in
			self?.session.setStarred(take.id, !take.starred)
		})
		submenu.addItem(actionItem("Copy Text") {
			NSPasteboard.general.clearContents()
			NSPasteboard.general.setString(take.transcript, forType: .string)
		})
		submenu.addItem(actionItem("Show in Finder") { [weak self] in
			guard let self else {
				return
			}
			NSWorkspace.shared.activateFileViewerSelecting([session.store.audioURL(for: take.id)])
		})
		item.submenu = submenu
		return item
	}

	private static func toggleLaunchAtLogin() {
		let service = SMAppService.mainApp
		do {
			if service.status == .enabled {
				try service.unregister()
			} else {
				try service.register()
				if service.status == .requiresApproval {
					SMAppService.openSystemSettingsLoginItems()
				}
			}
		} catch {
			Log.write("launch at login toggle failed: \(error)")
		}
	}
}
