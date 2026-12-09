// swift-tools-version:6.2
import Foundation
import PackageDescription

// lokinfer's static libraries, merged by scripts/build.sh (cmake target lokinfer_capi + libtool) into
// build/lokinfer/liblokinfer_all.a next to this file.
let lokinferLibDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("build/lokinfer").path

let package = Package(
	name: "VoiceDictation",
	platforms: [
		.macOS("27.0")  // = lokinfer's CMAKE_OSX_DEPLOYMENT_TARGET (the static libraries)
	],
	dependencies: [
		.package(url: "https://github.com/sindresorhus/KeyboardShortcuts", from: "1.10.0")
	],
	targets: [
		// Pure logic (take storage, retention, transcript assembly), no AppKit,
		// so it can be unit tested with `swift test`.
		.target(
			name: "VoiceDictationCore"
		),
		// lokinfer's C API (include/lokinfer/c/stt.h) and its static libraries.
		.target(
			name: "CLokinfer",
			linkerSettings: [
				.unsafeFlags(["-L\(lokinferLibDir)", "-llokinfer_all"]),
				.linkedLibrary("c++"),
				.linkedFramework("Metal"),
				.linkedFramework("MetalPerformanceShaders"),
				.linkedFramework("Accelerate"),
				.linkedFramework("AudioToolbox"),
				.linkedFramework("CoreFoundation"),
				.linkedFramework("Foundation")
			]
		),
		.executableTarget(
			name: "VoiceDictation",
			dependencies: [
				"VoiceDictationCore",
				"CLokinfer",
				"KeyboardShortcuts"
			],
			swiftSettings: [
				.defaultIsolation(MainActor.self)
			]
		),
		.testTarget(
			name: "VoiceDictationCoreTests",
			dependencies: [
				"VoiceDictationCore"
			]
		)
	]
)
