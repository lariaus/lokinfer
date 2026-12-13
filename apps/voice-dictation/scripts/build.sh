#!/bin/bash
# Builds LokiDictation.app (release): lokinfer's static libraries (cmake target lokinfer_capi, merged into one archive),
# the Swift app, and the bundle (with lokinfer.metallib in Resources); signs it and installs it to ~/Applications.
#
# Signing with the same certificate every time keeps the Microphone and Accessibility permissions valid across rebuilds
# (ad-hoc signing makes macOS treat every build as a new app).
#
# This script never launches the app.
#
# Usage: scripts/build.sh [--no-install]
#   SIGN_IDENTITY=<sha1 or name>  signing certificate (default: the first Apple Development certificate, else "-" = ad-hoc,
#                                 which loses the Accessibility grant on every rebuild)
#   LOKINFER_BUILD_DIR=<dir>      lokinfer's CMake build directory (default <repo>/build)
set -euo pipefail

cd "$(dirname "$0")/.."
APPDIR="$(pwd)"
REPO="$(cd ../.. && pwd)"

# Default: the first Apple Development certificate in the keychain (a stable signature keeps the Accessibility /
# Microphone grants across rebuilds; an ad-hoc signature changes on every build and macOS drops the grants), else ad-hoc.
if [ -z "${SIGN_IDENTITY:-}" ]; then
	SIGN_IDENTITY=$(security find-identity -v -p codesigning 2>/dev/null | awk '/"Apple Development/ {print $2; exit}')
	SIGN_IDENTITY="${SIGN_IDENTITY:--}"
fi
BUNDLE_ID="org.lokinfer.LokiDictation"
NAME="LokiDictation"
INSTALL_DIR="$HOME/Applications"
INSTALL=1
if [[ "${1:-}" == "--no-install" ]]; then
	INSTALL=0
fi
BUILD="${LOKINFER_BUILD_DIR:-$REPO/build}"

echo "==> lokinfer (cmake --build $BUILD --target lokinfer_capi lokinfer_metallib)"
if [[ ! -f "$BUILD/CMakeCache.txt" ]]; then
	cmake -S "$REPO" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release
fi
cmake --build "$BUILD" --target lokinfer_capi
METALLIB="$(find "$BUILD" -maxdepth 2 -name lokinfer.metallib | head -1)"
if [[ -z "$METALLIB" ]]; then
	echo "lokinfer.metallib not found under $BUILD" >&2
	exit 1
fi
mkdir -p build/lokinfer
# one archive for SwiftPM (-llokinfer_all): the C API and everything it depends on
LIBS=()
for l in lokinfer_capi lokinfer_speech lokinfer_text lokinfer_runtime lokinfer_compiler lokinfer_ir; do
	# the Mac build's own archive: never the iOS (ios-xcode/*-iphoneos) or Python wheel (py-*) build trees under it
	f="$BUILD/lib$l.a"
	[[ -f "$f" ]] || f="$(find "$BUILD" -name "lib$l.a" -not -path "*iphoneos*" -not -path "*/py-*" | head -1)"
	[[ -n "$f" ]] || { echo "lib$l.a not found under $BUILD" >&2; exit 1; }
	LIBS+=("$f")
done
libtool -static -o build/lokinfer/liblokinfer_all.a "${LIBS[@]}" 2>/dev/null

echo "==> swift build (release)"
swift build -c release
BIN="$(swift build -c release --show-bin-path)"

APP="build/$NAME.app"
echo "==> assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/VoiceDictation" "$APP/Contents/MacOS/VoiceDictation"
cp Resources/Info.plist "$APP/Contents/Info.plist"
cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
cp "$METALLIB" "$APP/Contents/Resources/lokinfer.metallib"
# KeyboardShortcuts loads its strings from this SwiftPM resource bundle via
# Bundle.main.resourceURL, and fatalErrors if it's missing.
cp -R "$BIN/KeyboardShortcuts_KeyboardShortcuts.bundle" "$APP/Contents/Resources/"

echo "==> signing ($SIGN_IDENTITY)"
codesign --force --sign "$SIGN_IDENTITY" --identifier "$BUNDLE_ID" --timestamp=none "$APP"
codesign --verify --strict "$APP"

if [[ "$INSTALL" == 1 ]]; then
	mkdir -p "$INSTALL_DIR"
	echo "==> installing to $INSTALL_DIR/$NAME.app"
	rm -rf "$INSTALL_DIR/$NAME.app"
	ditto "$APP" "$INSTALL_DIR/$NAME.app"
	if pgrep -f "$NAME.app/Contents/MacOS" > /dev/null; then
		echo "NOTE: $NAME is running the previous build. Quit it from the menu bar and reopen it."
	fi
fi

echo "==> done ($APPDIR/$APP)"
