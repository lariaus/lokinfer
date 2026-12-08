#!/bin/sh
# Builds the iOS test host, installs it on the connected iPhone and runs the
# Catch2 suite on device, streaming the console. Extra args go to Catch2.
# Usage: scripts/ios_test.sh [catch2 args...]
set -e
cd "$(dirname "$0")/.."
UDID=$(scripts/lk-config iphone_udid 2>/dev/null)  # the configured test phone first (another paired iPhone shares its name)
[ -n "$UDID" ] || UDID=$(xcrun devicectl list devices 2>/dev/null | grep physical | grep -v unavailable \
  | grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1)
[ -n "$UDID" ] || { echo "no connected physical iPhone" >&2; exit 2; }
BUILD=build/ios-xcode
BUNDLE=$(scripts/lk-config ios_bundle_id)
cmake -S . -B $BUILD -G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0 >/dev/null
xcodebuild -project $BUILD/lokinfer.xcodeproj -scheme LokiHost -configuration Release \
  -destination "id=$UDID" -allowProvisioningUpdates -quiet build
APP=$(find $BUILD -path "*Release-iphoneos/LokiHost.app" -maxdepth 4 | head -1)
xcrun devicectl device install app --device "$UDID" "$APP" >/dev/null
START=$(date -u +%s)
xcrun devicectl device process launch --device "$UDID" --console --terminate-existing \
  "$BUNDLE" -- --run-tests "$@"
# The verdict comes from the JUnit report the host writes, not the console: the console stream can stop early
# (2026-12-08: it ended at a failing test's header and the script exited 0 with 2 failures on the phone).
JUNIT=$(mktemp -t lokinfer_junit).xml
xcrun devicectl device copy from --device "$UDID" --domain-type appDataContainer --domain-identifier "$BUNDLE" \
  --source Documents/lokinfer_tests.junit.xml --destination "$JUNIT" >/dev/null
python3 - "$JUNIT" "$START" <<'PY'
import sys, xml.etree.ElementTree as ET
from datetime import datetime, timezone
s = ET.parse(sys.argv[1]).getroot().find("testsuite")
ts = datetime.strptime(s.get("timestamp"), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
if ts < int(sys.argv[2]) - 120:  # device and Mac clocks agree to well under that
    sys.exit(f"JUnit report on the device is from {s.get('timestamp')}, before this launch: the run crashed or never started")
bad = [(c.get("name"), (f.text or "").strip()) for c in s.iter("testcase") for f in list(c.iter("failure")) + list(c.iter("error"))]
print(f"JUnit (device): {s.get('tests')} assertions / tests, {s.get('failures')} failures, {s.get('errors')} errors")
for name, text in bad:
    print(f"FAILED: {name}\n{text}\n")
sys.exit(1 if bad or s.get("failures") not in ("0", None) or s.get("errors") not in ("0", None) else 0)
PY
