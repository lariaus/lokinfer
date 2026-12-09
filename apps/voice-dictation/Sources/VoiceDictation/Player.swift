import AVFoundation

/// Plays a take's audio at 1× or 0.75× (pitch preserved).
final class Player: NSObject, AVAudioPlayerDelegate {
	static let slowRate: Float = 0.75

	var onFinish: (() -> Void)?

	private var player: AVAudioPlayer?

	var isPlaying: Bool {
		player?.isPlaying ?? false
	}

	func play(_ url: URL, rate: Float = 1) throws {
		stop()
		let player = try AVAudioPlayer(contentsOf: url)
		// Must be set before prepareToPlay for `rate` to take effect.
		player.enableRate = true
		player.rate = rate
		player.delegate = self
		player.prepareToPlay()
		player.play()
		self.player = player
	}

	func stop() {
		player?.delegate = nil
		player?.stop()
		player = nil
	}

	nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
		// Holding the finished player strongly until the check means a newer
		// player can't share its address; a replaced player's callback is ignored.
		nonisolated(unsafe) let finished = player
		Task { @MainActor in
			guard let current = self.player, current === finished else {
				return
			}
			self.player = nil
			self.onFinish?()
		}
	}
}
