#!/bin/sh
# Links the profiling CLIs into ~/.local/bin (or $1): prof-lokinfer (Rust), prof-lokinfer-legacy (Python), prof-minfer
# (alias of prof-lokinfer), mlogs-viewer, kbench, and prof-torch unless a different prof-torch already exists there
# (then use `prof-lokinfer torch ...` or tools/prof-torch). Removes a stale prof-lokinfer-v2 link (the Rust tool's old
# name).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$HOME/.local/bin}
mkdir -p "$DEST"
if [ -L "$DEST/prof-lokinfer-v2" ] && [ "$(readlink "$DEST/prof-lokinfer-v2")" = "$ROOT/tools/prof-lokinfer-v2" ]; then
  rm "$DEST/prof-lokinfer-v2"
  echo "removed $DEST/prof-lokinfer-v2 (now prof-lokinfer)"
fi
for t in prof-lokinfer prof-lokinfer-legacy prof-minfer mlogs-viewer prof-torch kbench; do
  if [ -e "$DEST/$t" ] && [ "$(readlink "$DEST/$t")" != "$ROOT/tools/$t" ]; then
    echo "skip $t: $DEST/$t exists and is not ours"
    continue
  fi
  ln -sf "$ROOT/tools/$t" "$DEST/$t"
  echo "linked $DEST/$t"
done
