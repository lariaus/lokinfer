import AppKit
import VoiceDictationCore

final class AppDelegate: NSObject, NSApplicationDelegate {
	private var session: SessionController?
	private var menuBar: MenuBarController?
	private var purgeTimer: Timer?

	func applicationDidFinishLaunching(_ notification: Notification) {
		let store = TakeStore(root: TakeStore.defaultRoot())
		store.purge(now: Date())
		purgeTimer = Timer.scheduledTimer(withTimeInterval: 3600, repeats: true) { _ in
			MainActor.assumeIsolated {
				_ = store.purge(now: Date())
			}
		}

		let session = SessionController(store: store)
		self.session = session
		menuBar = MenuBarController(session: session)
		session.preloadModel()
		session.showRunningHint()
		Log.write("launched, menu-bar item created")
	}

	/// Opening the app again while it runs (Finder, Spotlight) shows the hint,
	/// since a menu-bar-only app otherwise gives no visible reaction.
	func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
		session?.showRunningHint()
		return false
	}
}

@main
enum VoiceDictationMain {
	static func main() {
		if let i = CommandLine.arguments.firstIndex(of: SelfTest.fileFlag), i + 1 < CommandLine.arguments.count {
			let path = CommandLine.arguments[i + 1]
			Task {
				exit(await SelfTest.runFile(path))
			}
			RunLoop.main.run()
		}
		if CommandLine.arguments.contains(SelfTest.flag) {
			Task {
				exit(await SelfTest.runRecorder())
			}
			RunLoop.main.run()
		}

		let app = NSApplication.shared
		let delegate = AppDelegate()
		app.delegate = delegate
		// Menu-bar only: no Dock icon, never activated by the hotkey.
		// (Info.plist's LSUIElement does the same for the bundled app.)
		app.setActivationPolicy(.accessory)
		// NSApplication.delegate is weak: without this, an optimized build may
		// free the delegate right after the assignment, and the app then runs
		// with no menu-bar item and no hotkeys.
		withExtendedLifetime(delegate) {
			app.run()
		}
	}
}
