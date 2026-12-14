#!/bin/sh
# Builds + installs the iOS test host, launches it ONCE: it runs the Catch2
# suite, then stays up as the remote executor (keeps the phone awake).
# Console goes to build/ios-console.log; this script waits for the test
# result line and prints the summary. Needs the phone unlocked for the launch.
# A watchdog relaunches the app in server mode if it dies (stop it with
# `scripts/ios_stop_host.sh`: the watchdog AND its devicectl console child).
# Usage: scripts/ios_deploy.sh [catch2 args...]
set -e
cd "$(dirname "$0")/.."
# While this flag exists the phone is unavailable: nothing may touch it.
if [ -e /tmp/lokinfer-phone-disabled ]; then echo "iPhone disabled ($(cat /tmp/lokinfer-phone-disabled)); not deploying" >&2; exit 3; fi
# A deploy relaunches LokiHost (--terminate-existing kills whatever app is running on the phone): the install /
# launch / test part holds the phone lock like every other iPhone session (unless the caller already holds it:
# LOKINFER_PHONE_LOCK_HELD=1). The build does NOT hold it (2026-11-30: a deploy took the phone lock, then waited ~10 min
# for the macbench lock behind a Mac test run, keeping the phone locked while nobody used it): build first (under the
# macbench lock), then re-exec under the phone lock with LOKINFER_DEPLOY_BUILT=1 (no rebuild).
# The test phone from the local config first: another paired iPhone (same name) must never be picked.
UDID=$(scripts/lk-config iphone_udid 2>/dev/null)
[ -n "$UDID" ] || UDID=$(xcrun devicectl list devices 2>/dev/null | grep physical | grep -v unavailable \
  | grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1)
[ -n "$UDID" ] || { echo "no connected physical iPhone" >&2; exit 2; }
# 2026-12-03: the phone came back on Wi-Fi only (CoreDevice "Transport Type: localNetwork"): the console stream dropped,
# the tunnel re-addressed and the remote executor's clients stalled for an hour while every probe looked like a server
# bug. The benches and the remote executor need the USB cable: say so up front.
TRANSPORT=$(xcrun devicectl device info details --device "$UDID" 2>/dev/null | sed -n 's/.*Transport Type: //p' | head -1)
if [ "$TRANSPORT" = "localNetwork" ]; then
  echo "ios_deploy: the iPhone is connected over '$TRANSPORT', not USB: plug in the USB cable (remote executor / benches need it)" >&2
  [ -n "$LOKINFER_ALLOW_WIRELESS" ] || exit 4
fi
BUILD=build/ios-xcode
BUNDLE=$(scripts/lk-config ios_bundle_id)
# The build loads every Mac core: hold the Mac bench lock so it never lands inside a Mac timing run (2026-11-02:
# deploys during a Kokoro GPU bench made s6f read 70-195 ms). Lock order is always phone -> macbench.
# LOKINFER_MACBENCH_LOCK_HELD=1: the caller already holds it (2026-11-19: a bench chain under the macbench lock that
# ran this deadlocked on it for 2 h).
MB="scripts/lk-lock /tmp/lokinfer-macbench.lock"; [ "$LOKINFER_MACBENCH_LOCK_HELD" = 1 ] && MB=
# LOKINFER_DEPLOY_FAST=1 (2026-11-28): reinstall the already-built app and start the server only: no cmake / xcodebuild,
# no on-device Catch2 suite (benchmark chains that swap the shared bundle id with a baseline app every round: the full
# deploy cost ~1.5-2 min per round). Waits for the server's "listening" line instead of the test exit code.
FAST=0; [ "$LOKINFER_DEPLOY_FAST" = 1 ] && FAST=1 && MB="true"
[ "$LOKINFER_DEPLOY_BUILT" = 1 ] && MB="true"
# LOKINFER_BUILD_MEGAKERNELS=ON|OFF (docs/megakernels/): sets the option in the iOS build cache (it stays until changed).
# 2026-12-01: a failed configure / build must abort the deploy (a killed Catch2 FetchContent sub-build left the OLD app
# to be installed and tested silently: phone A/Bs then measured a runtime without the change under test)
$MB sh -c "
set -e
built=0
cmake -S . -B $BUILD -G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0 ${LOKINFER_BUILD_MEGAKERNELS:+-DLOKINFER_BUILD_MEGAKERNELS=$LOKINFER_BUILD_MEGAKERNELS} >/dev/null || { echo 'ios_deploy: cmake configure FAILED' >&2; exit 1; }
# 2026-11-14: with the phone's CoreDevice tunnel idle ('disconnected'), xcodebuild doesn't list it as a destination
# ('Unable to find a destination'; the 'device was still locked' DDI errors next to it are another paired iPhone).
# 'devicectl device info details' wakes the tunnel: do it before the build and retry while the destination is missing.
for try in 1 2 3; do
  xcrun devicectl device info details --device $UDID >/dev/null 2>&1 || true
  rc=0
  out=\$(xcodebuild -project $BUILD/lokinfer.xcodeproj -scheme LokiHost -configuration Release \
    -destination 'id=$UDID' -allowProvisioningUpdates -quiet build 2>&1) || rc=\$?
  if echo \"\$out\" | grep -q 'Unable to find a destination'; then
    echo \"ios_deploy: the phone is not an xcodebuild destination yet (idle tunnel?), retry \$try\" >&2; sleep 5; continue
  fi
  echo \"\$out\" | grep -E ' error' || true
  if [ \$rc -ne 0 ]; then echo \"ios_deploy: xcodebuild FAILED (exit \$rc)\" >&2; exit 1; fi
  built=1
  break
done
[ \$built = 1 ] || { echo 'ios_deploy: the phone never became an xcodebuild destination: nothing built' >&2; exit 1; }"
if [ -z "$LOKINFER_PHONE_LOCK_HELD" ]; then
  LOKINFER_PHONE_LOCK_HELD=1 LOKINFER_DEPLOY_BUILT=1 exec scripts/lk-lock /tmp/lokinfer-phone.lock "$0" "$@"
fi
xcrun devicectl device install app --device "$UDID" $BUILD/Release-iphoneos/LokiHost.app >/dev/null
LOG=build/ios-console.log
pkill -f "lokinfer-ios-watchdog" 2>/dev/null || true
[ -s $LOG ] && cp $LOG build/ios-console.prev.log  # the previous host session (diagnose a host that refused)
: > $LOG
pkill -f "devicectl device process launch.*lokinfer.testhost" 2>/dev/null || true
# Watchdog: if the app dies (crash in a kernel under test), relaunch it in
# server mode right away, while the phone is still unlocked from before.
# The first launch also runs the Catch2 suite.
nohup sh -c '
  # lokinfer-ios-watchdog
  first=1
  while true; do
    # The phone was taken back (the flag): stop relaunching the app (2026-11-10: it reopened every few seconds on the
    # user'"'"'s phone after they closed it)
    if [ -e /tmp/lokinfer-phone-disabled ]; then echo "WATCHDOG: phone disabled, stopping" >> '"$LOG"'; exit 0; fi
    if [ $first = 1 ] && [ '"$FAST"' = 0 ]; then args="--run-tests --serve"; first=0; else args="--serve"; first=0; fi
    xcrun devicectl device process launch --device "'"$UDID"'" --console --terminate-existing \
      '"$BUNDLE"' -- $args '"$*"' >> '"$LOG"' 2>&1
    if grep -q "could not be, unlocked" '"$LOG"'; then echo "WATCHDOG: phone locked, stopping" >> '"$LOG"'; exit 0; fi
    # 2026-11-28: an untrusted profile ("explicitly trusted", the ~weekly provisioning-trust reset) made every relaunch
    # pop the "Untrusted Developer" alert in a loop and the phone unusable: stop until the user trusts it.
    if grep -q "explicitly trusted" '"$LOG"'; then echo "WATCHDOG: profile not trusted (Settings > General > VPN & Device Management), stopping" >> '"$LOG"'; exit 0; fi
    # The console connection can drop while the app keeps running (CoreDevice "The connection was invalidated",
    # 2026-11-06): relaunching with --terminate-existing then killed a healthy server mid-test. Relaunch only once
    # the app is really gone.
    while xcrun devicectl device info processes --device "'"$UDID"'" 2>/dev/null | grep -q "LokiHost.app/LokiHost"; do
      sleep 5
    done
    if [ -e /tmp/lokinfer-phone-disabled ]; then echo "WATCHDOG: phone disabled, stopping" >> '"$LOG"'; exit 0; fi
    echo "WATCHDOG: app exited, relaunching" >> '"$LOG"'
    sleep 1
  done' lokinfer-ios-watchdog > /dev/null 2>&1 &
for i in $(seq 1 600); do
  if grep -q "LOKINFER_TESTS_EXIT_CODE" $LOG 2>/dev/null; then break; fi
  if [ $FAST = 1 ] && grep -q "listening on" $LOG 2>/dev/null; then echo "LOKINFER_FAST_DEPLOY_SERVING"; exit 0; fi
  if grep -q "ERROR" $LOG 2>/dev/null; then cat $LOG; exit 1; fi
  sleep 1
done
grep -E "All tests passed|test cases:|assertions:|LOKINFER_TESTS_EXIT_CODE" $LOG
# Keep the console of a failing run (the next deploy truncates $LOG): the failing assertions are in it.
if grep -q "LOKINFER_TESTS_EXIT_CODE=[1-9]" $LOG; then
  keep=build/ios-console-fail-$(date +%Y%m%d-%H%M%S).log
  cp $LOG $keep
  grep -E "FAILED|failed|REQUIRE|CHECK" $LOG | head -20
  echo "failing run's console kept in $keep"
fi
echo "remote executor: LOKINFER_IPHONE=$UDID (host $UDID.coredevice.local:47800)"
