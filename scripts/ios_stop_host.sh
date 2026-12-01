#!/bin/sh
# Stop LokiHost's relaunch watchdog and the app before running another app with the shared bundle id (the baseline
# apps), or before relaunching the host. Terminates the app ON THE DEVICE so the local
# `devicectl device process launch --console` sessions exit by themselves: signalling those sessions was followed by a
# CoreDevice tunnel reset ~1-2 min later (2026-11-28: 14:30 -> 14:31, 15:54 -> 15:56; the next run lost its connection).
cd "$(dirname "$0")/.." || exit 1
U=$(scripts/lk-config iphone_udid)
pkill -f lokinfer-ios-watchdog  # the relaunch loop only (a shell), not its devicectl child
# and its console session (2026-12-01: a leftover `devicectl ... launch --console` session of the shared bundle id made
# the next console launch fail with CoreDeviceError 10002 "Invalid argument" for minutes; ios_deploy.sh kills it the same way)
pkill -f "devicectl device process launch.*lokinfer.testhost" 2>/dev/null || true
for pid in $(xcrun devicectl device info processes --device "$U" 2>/dev/null | grep -E "LokiHost.app|LlamaAsr.app|LlamaE2E.app|MlxE2E.app|MlxLlama3.app|CoreAILlama3.app|CoreAIE2E.app" | awk '{print $1}'); do
  xcrun devicectl device process terminate --device "$U" --pid "$pid" >/dev/null 2>&1
done
n=0; while pgrep -f "devicectl device process launch" >/dev/null && [ $n -lt 20 ]; do sleep 1; n=$((n+1)); done
exit 0
