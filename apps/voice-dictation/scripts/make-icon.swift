// Renders Resources/AppIcon.icns: a white SF Symbol on a rounded gradient
// tile. Run from voice-dictation-app/: `swift scripts/make-icon.swift`
import AppKit

let symbolName = "waveform.and.mic"
let outDir = URL(fileURLWithPath: "Resources")
let iconset = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("AppIcon.iconset")

func render(size: CGFloat) -> Data {
	let rep = NSBitmapImageRep(
		bitmapDataPlanes: nil, pixelsWide: Int(size), pixelsHigh: Int(size),
		bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
		colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
	)!
	NSGraphicsContext.saveGraphicsState()
	NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

	// macOS icon grid: ~80% tile with continuous-ish rounded corners.
	let inset = size * 0.1
	let tile = NSRect(x: inset, y: inset, width: size - 2 * inset, height: size - 2 * inset)
	let path = NSBezierPath(roundedRect: tile, xRadius: tile.width * 0.225, yRadius: tile.width * 0.225)
	NSGradient(
		starting: NSColor(calibratedRed: 0.20, green: 0.48, blue: 0.98, alpha: 1),
		ending: NSColor(calibratedRed: 0.55, green: 0.27, blue: 0.93, alpha: 1)
	)!.draw(in: path, angle: -60)

	let config = NSImage.SymbolConfiguration(pointSize: tile.width * 0.5, weight: .semibold)
		.applying(.init(paletteColors: [.white]))
	if let symbol = NSImage(systemSymbolName: symbolName, accessibilityDescription: nil)?
		.withSymbolConfiguration(config) {
		let s = symbol.size
		symbol.draw(in: NSRect(x: tile.midX - s.width / 2, y: tile.midY - s.height / 2, width: s.width, height: s.height))
	}

	NSGraphicsContext.restoreGraphicsState()
	return rep.representation(using: .png, properties: [:])!
}

try? FileManager.default.removeItem(at: iconset)
try! FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)
for base in [16, 32, 128, 256, 512] {
	for scale in [1, 2] {
		let name = scale == 1 ? "icon_\(base)x\(base).png" : "icon_\(base)x\(base)@2x.png"
		try! render(size: CGFloat(base * scale)).write(to: iconset.appendingPathComponent(name))
	}
}
// Preview for eyeballing the result (build/ is gitignored).
try! FileManager.default.createDirectory(at: URL(fileURLWithPath: "build"), withIntermediateDirectories: true)
try! render(size: 1024).write(to: URL(fileURLWithPath: "build/AppIcon-preview.png"))

let task = Process()
task.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
task.arguments = ["-c", "icns", iconset.path, "-o", outDir.appendingPathComponent("AppIcon.icns").path]
try! task.run()
task.waitUntilExit()
print(task.terminationStatus == 0 ? "wrote Resources/AppIcon.icns" : "iconutil failed")
