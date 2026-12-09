import AppKit
import SwiftUI

/// A panel that never takes keyboard focus or activates the app, so the
/// focused field in VS Code (or anywhere) keeps receiving keystrokes and the
/// paste. Shown above full-screen apps and on every Space.
private final class NonFocusingPanel: NSPanel {
	override var canBecomeKey: Bool { false }
	override var canBecomeMain: Bool { false }
}

/// Lets the first click on a button work even though the panel is never key.
private final class FirstMouseHostingView<Content: View>: NSHostingView<Content> {
	override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

final class FloatingPanel: NSObject, NSWindowDelegate {
	/// How long the panel stays after playback ends (plan default).
	static let fadeDelay: Duration = .seconds(4)

	private static let originDefaultsKey = "panelOrigin"

	private let panel: NonFocusingPanel
	private let hostingView: FirstMouseHostingView<PanelView>
	private var fadeTask: Task<Void, Never>?
	private var resizeTask: Task<Void, Never>?
	/// Set while we move the panel ourselves, so it isn't saved as the user's spot.
	private var isProgrammaticMove = false

	init(model: PanelModel, actions: PanelActions) {
		hostingView = FirstMouseHostingView(rootView: PanelView(model: model, actions: actions))
		panel = NonFocusingPanel(
			contentRect: NSRect(x: 0, y: 0, width: PanelView.width, height: 60),
			styleMask: [.nonactivatingPanel, .borderless],
			backing: .buffered,
			defer: true
		)
		super.init()

		panel.isFloatingPanel = true
		panel.level = .statusBar
		panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
		panel.hidesOnDeactivate = false
		// Survive NSApp.hide (used when the shortcut window closes).
		panel.canHide = false
		panel.isMovableByWindowBackground = true
		panel.backgroundColor = .clear
		panel.isOpaque = false
		panel.hasShadow = true
		panel.animationBehavior = .none
		// The hosting view sits in a plain container (autoresizing, no
		// constraints to the window), so SwiftUI's size never resizes the
		// panel by itself; fit() does it, keeping the top edge fixed.
		let container = NSView(frame: panel.contentRect(forFrameRect: panel.frame))
		hostingView.frame = container.bounds
		hostingView.autoresizingMask = [.width, .height]
		container.addSubview(hostingView)
		panel.contentView = container
		panel.delegate = self

		// Follow content size changes (live text growing, buttons appearing).
		observe(model)
	}

	/// Re-fits the panel whenever the model changes.
	private func observe(_ model: PanelModel) {
		withObservationTracking {
			_ = model.text
			_ = model.phase
			_ = model.notice
			_ = model.hasTake
		} onChange: { [weak self] in
			Task { @MainActor in
				self?.scheduleFit()
				self?.observe(model)
			}
		}
	}

	var isVisible: Bool {
		panel.isVisible
	}

	/// Shows the panel (without activating the app) and cancels any pending fade.
	func show() {
		cancelFade()
		if !panel.isVisible {
			fit()
			placeInitially()
			panel.orderFrontRegardless()
		}
	}

	func hide() {
		cancelFade()
		panel.orderOut(nil)
	}

	/// Fades out after `fadeDelay`, but waits while the mouse is over the panel.
	func scheduleFade() {
		cancelFade()
		fadeTask = Task { [weak self] in
			try? await Task.sleep(for: Self.fadeDelay)
			while let self, !Task.isCancelled, self.panel.frame.contains(NSEvent.mouseLocation) {
				try? await Task.sleep(for: .seconds(1))
			}
			guard let self, !Task.isCancelled else {
				return
			}
			await NSAnimationContext.runAnimationGroup { context in
				context.duration = 0.4
				self.panel.animator().alphaValue = 0
			}
			guard !Task.isCancelled else {
				return
			}
			self.panel.orderOut(nil)
			self.panel.alphaValue = 1
		}
	}

	func cancelFade() {
		fadeTask?.cancel()
		fadeTask = nil
		// A plain `alphaValue = 1` doesn't reliably override an in-flight
		// animator() fade, which could finish at 0 and leave an invisible panel.
		NSAnimationContext.runAnimationGroup { context in
			context.duration = 0
			panel.animator().alphaValue = 1
		}
	}

	// MARK: Sizing / placement

	private func scheduleFit() {
		// Coalesce bursts of model updates into one layout pass.
		resizeTask?.cancel()
		resizeTask = Task { [weak self] in
			await Task.yield()
			self?.fit()
		}
	}

	/// Resizes to the SwiftUI content, keeping the top edge in place.
	private func fit() {
		let size = hostingView.fittingSize
		guard size.width > 0, size.height > 0 else {
			return
		}
		var frame = panel.frame
		guard abs(frame.height - size.height) > 0.5 || abs(frame.width - size.width) > 0.5 else {
			return
		}
		let top = frame.maxY
		frame.size = size
		frame.origin.y = top - size.height
		isProgrammaticMove = true
		panel.setFrame(frame, display: true)
		isProgrammaticMove = false
	}

	/// Saved top-left if it's still on a screen, else top-center of the screen
	/// with the focused window (the user's active screen).
	private func placeInitially() {
		let size = panel.frame.size
		var topLeft: NSPoint?
		if let saved = UserDefaults.standard.array(forKey: Self.originDefaultsKey) as? [Double], saved.count == 2 {
			let point = NSPoint(x: saved[0], y: saved[1])
			if NSScreen.screens.contains(where: { $0.visibleFrame.contains(NSPoint(x: point.x + 20, y: point.y - 20)) }) {
				topLeft = point
			}
		}
		if topLeft == nil, let screen = NSScreen.main ?? NSScreen.screens.first {
			let visible = screen.visibleFrame
			topLeft = NSPoint(x: visible.midX - size.width / 2, y: visible.maxY - 12)
		}
		guard let topLeft else {
			return
		}
		isProgrammaticMove = true
		panel.setFrameTopLeftPoint(topLeft)
		isProgrammaticMove = false
	}

	func windowDidMove(_ notification: Notification) {
		guard !isProgrammaticMove else {
			return
		}
		let frame = panel.frame
		UserDefaults.standard.set([Double(frame.minX), Double(frame.maxY)], forKey: Self.originDefaultsKey)
	}
}
