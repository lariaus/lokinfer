# iPhone remote executor: the 15-minute stall (plan, 2026-11-14)

Status (2026-11-14 21:42): **closed: the app was backgrounded.** The user was using
the phone at 18:17 (user, 2026-11-14: "i used the iphone thats what caused the bug"). User decision: LokiHost is assumed always in the foreground on a bench phone,
so the background handling (C8) and the instrumentation (A) are not built. Checks run: the full Kokoro GPU sweep re-run
on the phone (21:34, 16 / 16 cases, rand510 840 ms at "serious", no stall), then an open-ended soak of the same sweep in
one session (21:38-21:42, user stopped it: 39 calls, 2 cycles, 0 SLOW, 0 STALL; rand510 24-26 s wall per call at
"serious"). Kept from this investigation: LokiHost ignores SIGPIPE (runServer, test_server_survives_a_dead_stdout).
If a stall ever happens with the phone untouched, start from section A below.

## What happened (facts only)

- 2026-11-14 18:15-18:32, `bench_remote_models.py` (one client session: MNIST, then the Kokoro GPU sweep). Every
  Kokoro GPU case through s28f returned normally (each ~20-30 s of work); the next call, **rand510 GPU (~20 s of work),
  never answered**: the client's `recv` hit its 900 s socket timeout at 18:32:23 (`TimeoutError`). The phone was at
  thermal "fair" (not throttled hard).
- Afterwards LokiHost was alive (process listed, no crash log), printed "client disconnected (13 ...)" and served the
  next client normally (18:34); rand510 alone then ran in 20 s (455 ms / call). The stall did not reproduce in ~2.5 h of
  further phone benches.
- Same evening: a probe client's `connect(..., timeout=20)` to the phone did not return for > 60 s while another client
  was connected (the server serves one client at a time; the listen backlog holds the rest).
- 19:33: the console showed "App terminated due to signal 13" (SIGPIPE) right after a "client disconnected (0 ...)":
  the watchdog relaunched LokiHost. Which write raised it is **not established**: the client sockets set
  `SO_NOSIGPIPE`, and the console pipe was still delivering lines just before. (The process-wide `SIG_IGN` added at
  20:30 makes any such write return EPIPE instead; it stays, but it is a guard, not an explanation.)
- 20:27: "connection reset by peer", then "connection refused": the user had the phone at that time (user, 20:31).
- What we cannot see: the phone's system log (`log collect --device-udid` needs root), and LokiHost's console has no
  timestamps and is overwritten by the next deploy (only failing test runs are kept).

## Hypotheses (to be decided by data, not by more guessing)

1. **The tunnel stalled mid-reply.** The server was blocked in `send()` of the RUN reply (or the client's request was
   stuck in flight) while CoreDevice's tunnel dropped packets; TCP retransmits with backoff for ~10-15 min before giving
   up, which matches the ~15 min. Fits: no crash, server fine afterwards, the slow `connect` later.
2. **The GPU work itself stalled** (a command buffer that took ~15 min, or a GPU recovery). The runtime reports GPU
   errors / timeouts per command buffer, but nothing was printed; less likely.
3. **The app was suspended** (backgrounded / interrupted). **Prime suspect** (user, 2026-11-14: may have used the
   phone around then). iOS freezes a backgrounded app: the server stops mid-request and the client sits in `recv` until
   its 900 s timeout; once LokiHost is in front again it finishes and serves the next client, exactly as observed.

## Plan

### A. Make the next occurrence diagnosable (instrumentation, kept on: it is cheap)

1. `src/remote/server.cpp`: a small logger used by every server message:
   - each line prefixed with wall-clock time (`HH:MM:SS.mmm`) and the client number;
   - written to stdout (console) **and** appended to `<blobDir>/../server.log` (Application Support on the phone; a
     file survives console drops and redeploys); rotated at ~5 MB (keep one `.1`);
   - per request (behind `verbose`, the default): request type, payload bytes, then on completion: execution ms and
     **reply send ms** separately (a slow send = hypothesis 1; a slow execution = hypothesis 2); plus any GPU error
     string already collected (`gpuError_`).
   - a watchdog thread in the session: if one request runs > 60 s, log "request N still running after 60 s (phase =
     execute | send)", then every 60 s. This tells the phase of a stall even if the process never returns.
2. `ios/TestHost/main.mm`: log app lifecycle (will resign active / did enter background / will enter foreground /
   memory warning / thermal state change) through the same logger (a C++ hook `lk::remote::serverLog(...)`).
3. `python/lokinfer/remote.py`: on a socket timeout / reset, the error message names the request type, how long it
   waited and the local time, so the bench log can be matched against the server log.
4. `scripts/pull_lokihost_log.sh`: `devicectl device copy from` the phone's `server.log` into `build/` (used after any
   phone failure; ios_deploy.sh prints where it is).

### B. Reproduce

5. A repro driver `bench/remote_soak.py` (open-ended loop, runs until stopped, per the test-loop rule): one client
   session alternating the Kokoro GPU sweep (the stalled sequence: s20f, s28f, rand510, ...) and idle gaps, printing
   per-call wall times and flagging any call > 5x its median. Runs on the phone under the phone lock; I watch it and
   pull `server.log` when a call is slow.

### C. Fix (depends on what A / B show)

6. If the send / tunnel phase stalls (hypothesis 1): fail fast instead of 15 min: `TCP_RXT_CONNDROPTIME` (Darwin's
   retransmit give-up time) on the server socket (e.g. 30 s), and in the client a per-request timeout well above the
   request's own expected time plus automatic reconnect + one retry for requests that are safe to repeat (RUN, RUN2
   without device-tensor writes; not MUTATE-style calls). The bench then loses seconds, not 15 min.
7. If execution stalls (hypothesis 2): the logged command-buffer status / GPU error decides the next step (e.g. the
   per-command-buffer work budget, docs/runtime.md).
8. Hypothesis 3 (built in any case: the phone is shared with the user, so this will happen again): **fail fast and
   recover when LokiHost leaves the foreground.**
   - `ios/TestHost/main.mm`, on `applicationWillResignActive` / `didEnterBackground`: tell the server
     (`lk::remote::notifyAppBackground()`); the server logs it and `shutdown()`s the current client socket and stops
     accepting, inside the few seconds iOS still grants (`beginBackgroundTask` around it). The running request may
     finish later; its reply is dropped.
   - The client sees EOF at once and raises `RemoteError("LokiHost left the foreground (phone in use?)")` instead of
     waiting 15 min.
   - `RemoteDevice.reconnect()` (exists) then waits for the app to come back (its retries already cover "app
     starting"); the benches (`bench_remote_models.py`, `bench_qwen3asr_iphone.py`) catch that error, reconnect, and
     redo the case once, so a phone grab costs the case, not the run.
   - on `willEnterForeground` the server accepts again (the listening socket stays open while suspended).

### D. Tests and docs

No app-switching test on the phone (user, 2026-11-14: "just test if it works now"): the background path is tested on
the Mac (`lokinfer-serve` given the same notification by a test hook); on the phone, the normal path is re-checked.


9. Tests: `tests/python/test_remote.py`: the server log file exists, lines are timestamped, a request's exec / send
   times are logged; the client timeout message names the request. If C.6 is built: a test with a client that stops
   reading (the server must give up within the configured time and serve the next client).
10. Docs: docs/correctness-testing.md "On the iPhone" (server.log, the pull script), docs/benchmarking.md (what a
    phone stall looks like and what to collect), this file updated with the outcome; worklog / time-accounting.

## Todo (checked off during implementation)

- [ ] A1 server logger: timestamps, file log, per-request exec / send times, long-request watchdog
- [ ] A2 LokiHost lifecycle + thermal logging
- [ ] A3 client timeout / reset messages
- [ ] A4 pull script
- [ ] B5 soak driver; run it on the phone until a stall (or until the user stops it)
- [ ] C8 background: drop the client at once, clear client error, benches reconnect + redo the case
- [ ] C6 / C7 only if the soak shows a tunnel / GPU stall
- [ ] D9 tests, D10 docs
