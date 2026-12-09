import Observation
import SwiftUI

/// What the floating panel shows.
@Observable
final class PanelModel {
	enum Phase: Equatable {
		/// Before the mic is live (permissions, model download).
		case preparing(String)
		case recording(since: Date)
		/// Recording stopped, waiting for the final transcript.
		case finishing
		case playing
		/// Playback over; buttons still available until the panel fades.
		case done
		/// Error / instruction, no take attached.
		case message(String)
		/// Neutral information (e.g. "running" hint at launch).
		case info(String)
	}

	var phase: Phase = .done
	var text = ""
	/// Extra line under the text, e.g. "Copied — enable Accessibility to auto-paste".
	var notice: String?
	/// Set once a take is saved: enables the replay / star buttons.
	var hasTake = false
	var starred = false
	var slow = false
	/// The current toggle shortcut as text (it's user-configurable).
	var stopHint = ""
}

struct PanelActions {
	var replay: () -> Void
	var replaySlow: () -> Void
	var toggleStar: () -> Void
	var close: () -> Void
}

struct PanelView: View {
	static let width: CGFloat = 440

	let model: PanelModel
	let actions: PanelActions

	var body: some View {
		VStack(alignment: .leading, spacing: 8) {
			HStack(spacing: 10) {
				status
				Spacer(minLength: 8)
				if model.hasTake {
					buttons
				}
				iconButton("xmark", help: "Close", action: actions.close)
			}

			if !model.text.isEmpty {
				ScrollViewReader { proxy in
					ScrollView {
						Text(model.text)
							.font(.system(size: 14))
							.frame(maxWidth: .infinity, alignment: .leading)
							.id("text")
					}
					.frame(maxHeight: 150)
					.fixedSize(horizontal: false, vertical: true)
					.onChange(of: model.text) {
						proxy.scrollTo("text", anchor: .bottom)
					}
				}
			}

			if let notice = model.notice {
				Text(notice)
					.font(.system(size: 11))
					.foregroundStyle(.secondary)
			}
		}
		.padding(12)
		.frame(width: Self.width)
		.background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
		.overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.separator))
	}

	@ViewBuilder
	private var status: some View {
		switch model.phase {
		case .preparing(let label):
			Label(label, systemImage: "hourglass")
				.foregroundStyle(.secondary)
		case .recording(let since):
			HStack(spacing: 6) {
				Circle().fill(.red).frame(width: 9, height: 9)
				TimelineView(.periodic(from: since, by: 1)) { context in
					Text("Recording \(Self.elapsed(from: since, to: context.date))")
						.monospacedDigit()
				}
				Text(model.stopHint.isEmpty ? "esc cancel" : "\(model.stopHint) stop · esc cancel")
					.font(.system(size: 11))
					.foregroundStyle(.secondary)
			}
		case .finishing:
			Label("Finishing…", systemImage: "waveform")
				.foregroundStyle(.secondary)
		case .playing:
			Label(model.slow ? "Playing 0.75×" : "Playing", systemImage: "speaker.wave.2.fill")
		case .done:
			Label("Done", systemImage: "checkmark")
				.foregroundStyle(.secondary)
		case .info(let message):
			Label(message, systemImage: "mic")
		case .message(let message):
			Label(message, systemImage: "exclamationmark.triangle")
				.foregroundStyle(.orange)
				.fixedSize(horizontal: false, vertical: true)
		}
	}

	private var buttons: some View {
		HStack(spacing: 4) {
			iconButton("play.fill", help: "Replay", action: actions.replay)
			Button(action: actions.replaySlow) {
				Text("0.75×").font(.system(size: 11, weight: .semibold))
			}
			.buttonStyle(.borderless)
			.help("Replay at 0.75×")
			iconButton(model.starred ? "star.fill" : "star", help: model.starred ? "Unstar" : "Star (keep forever)", action: actions.toggleStar)
				.foregroundStyle(model.starred ? .yellow : .primary)
		}
	}

	private func iconButton(_ systemImage: String, help: String, action: @escaping () -> Void) -> some View {
		Button(action: action) {
			Image(systemName: systemImage)
				.frame(width: 18, height: 18)
		}
		.buttonStyle(.borderless)
		.help(help)
	}

	static func elapsed(from start: Date, to now: Date) -> String {
		let seconds = max(0, Int(now.timeIntervalSince(start)))
		return String(format: "%d:%02d", seconds / 60, seconds % 60)
	}
}
