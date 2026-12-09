import CoreAudio
import Foundation

/// Audio devices through Core Audio: which mic to record from, and the
/// output's state.
///
/// With Bluetooth headsets (AirPods), using their mic switches them to the
/// headset profile; switching back to the high-quality profile takes ~2-3 s
/// after the mic closes. Playing during that switch glitches. Primary fix:
/// `chooseInput` avoids the headset mic when output is Bluetooth. Fallback
/// (no built-in mic): `waitUntilSettled` before auto-play.
nonisolated enum OutputRoute {
	struct Snapshot: Sendable {
		var deviceID: AudioDeviceID
		var sampleRate: Double?
		var isBluetooth: Bool
	}

	static func current() -> Snapshot? {
		guard let id = defaultOutputDevice() else {
			return nil
		}
		return Snapshot(deviceID: id, sampleRate: nominalSampleRate(id), isBluetooth: isBluetooth(id))
	}

	/// Waits until the Bluetooth output has switched back after recording:
	/// its sample rate changed (or returned to `rateBeforeRecording`) and then
	/// stayed stable for 200 ms. Returns at once for non-Bluetooth output, and
	/// after `timeout` at the latest.
	static func waitUntilSettled(rateBeforeRecording: Double?, timeout: Duration = .milliseconds(1500)) async {
		guard let start = current(), start.isBluetooth else {
			return
		}
		let clock = ContinuousClock()
		let began = clock.now
		var lastRate = start.sampleRate
		var lastChange = began
		var changed = false
		Log.write("route: waiting, bluetooth output rate=\(describe(lastRate)) (before recording: \(describe(rateBeforeRecording)))")

		while clock.now - began < timeout {
			try? await Task.sleep(for: .milliseconds(50))
			let rate = current()?.sampleRate
			if rate != lastRate {
				Log.write("route: output rate \(describe(lastRate)) → \(describe(rate)) after \(clock.now - began)")
				lastRate = rate
				lastChange = clock.now
				changed = true
			}
			let backToBefore = rateBeforeRecording != nil && rate == rateBeforeRecording && start.sampleRate != rateBeforeRecording
			if (changed || backToBefore), clock.now - lastChange >= .milliseconds(200) {
				Log.write("route: settled after \(clock.now - began)")
				return
			}
		}
		Log.write("route: no settle within \(timeout), playing anyway")
	}

	/// The mic to record from. With Bluetooth output (AirPods), opening the
	/// headset's own mic switches it to the low-quality headset profile, and
	/// switching back takes 2-3 s (inherent to the Bluetooth stack), which
	/// delays/glitches playback. So with Bluetooth output we record from the
	/// built-in mic instead: the headset never switches profile. Without a
	/// built-in mic (e.g. Mac mini), the system default input is used.
	struct InputChoice: Sendable {
		var deviceID: AudioDeviceID
		var name: String
		var isBluetooth: Bool
	}

	static func chooseInput(outputIsBluetooth: Bool) -> InputChoice? {
		if outputIsBluetooth, let builtIn = builtInMicrophone() {
			return InputChoice(deviceID: builtIn, name: deviceName(builtIn), isBluetooth: false)
		}
		guard let id = defaultDevice(kAudioHardwarePropertyDefaultInputDevice) else {
			return nil
		}
		return InputChoice(deviceID: id, name: deviceName(id), isBluetooth: isBluetooth(id))
	}

	private static func builtInMicrophone() -> AudioDeviceID? {
		allDevices().first { id in
			transportType(id) == kAudioDeviceTransportTypeBuiltIn && hasInputStreams(id)
		}
	}

	private static func allDevices() -> [AudioDeviceID] {
		var address = AudioObjectPropertyAddress(
			mSelector: kAudioHardwarePropertyDevices,
			mScope: kAudioObjectPropertyScopeGlobal,
			mElement: kAudioObjectPropertyElementMain
		)
		var size = UInt32(0)
		let system = AudioObjectID(kAudioObjectSystemObject)
		guard AudioObjectGetPropertyDataSize(system, &address, 0, nil, &size) == noErr else {
			return []
		}
		var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
		guard AudioObjectGetPropertyData(system, &address, 0, nil, &size, &ids) == noErr else {
			return []
		}
		return ids
	}

	private static func hasInputStreams(_ id: AudioDeviceID) -> Bool {
		var address = AudioObjectPropertyAddress(
			mSelector: kAudioDevicePropertyStreams,
			mScope: kAudioObjectPropertyScopeInput,
			mElement: kAudioObjectPropertyElementMain
		)
		var size = UInt32(0)
		return AudioObjectGetPropertyDataSize(id, &address, 0, nil, &size) == noErr && size > 0
	}

	static func deviceName(_ id: AudioDeviceID) -> String {
		var name: Unmanaged<CFString>?
		var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
		var address = AudioObjectPropertyAddress(
			mSelector: kAudioObjectPropertyName,
			mScope: kAudioObjectPropertyScopeGlobal,
			mElement: kAudioObjectPropertyElementMain
		)
		guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, &name) == noErr, let name else {
			return "device \(id)"
		}
		return name.takeRetainedValue() as String
	}

	private static func describe(_ rate: Double?) -> String {
		rate.map { "\(Int($0))" } ?? "?"
	}

	private static func defaultOutputDevice() -> AudioDeviceID? {
		defaultDevice(kAudioHardwarePropertyDefaultOutputDevice)
	}

	private static func defaultDevice(_ selector: AudioObjectPropertySelector) -> AudioDeviceID? {
		var id = AudioDeviceID(kAudioObjectUnknown)
		var size = UInt32(MemoryLayout<AudioDeviceID>.size)
		var address = AudioObjectPropertyAddress(
			mSelector: selector,
			mScope: kAudioObjectPropertyScopeGlobal,
			mElement: kAudioObjectPropertyElementMain
		)
		let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &id)
		return status == noErr && id != kAudioObjectUnknown ? id : nil
	}

	private static func nominalSampleRate(_ id: AudioDeviceID) -> Double? {
		var rate = Float64(0)
		var size = UInt32(MemoryLayout<Float64>.size)
		var address = AudioObjectPropertyAddress(
			mSelector: kAudioDevicePropertyNominalSampleRate,
			mScope: kAudioObjectPropertyScopeGlobal,
			mElement: kAudioObjectPropertyElementMain
		)
		let status = AudioObjectGetPropertyData(id, &address, 0, nil, &size, &rate)
		return status == noErr ? rate : nil
	}

	private static func isBluetooth(_ id: AudioDeviceID) -> Bool {
		let transport = transportType(id)
		return transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE
	}

	private static func transportType(_ id: AudioDeviceID) -> UInt32? {
		var transport = UInt32(0)
		var size = UInt32(MemoryLayout<UInt32>.size)
		var address = AudioObjectPropertyAddress(
			mSelector: kAudioDevicePropertyTransportType,
			mScope: kAudioObjectPropertyScopeGlobal,
			mElement: kAudioObjectPropertyElementMain
		)
		guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, &transport) == noErr else {
			return nil
		}
		return transport
	}
}
