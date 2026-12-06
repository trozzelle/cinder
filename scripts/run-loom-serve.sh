#!/usr/bin/env bash
#
# scripts/run-loom-serve.sh — wait for cinderd's Unix socket, then exec loom-serve.
# Used by com.cinder.loom-serve LaunchAgent so boot/login startup never races cinderd.

set -euo pipefail
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SOCK="${CINDER_SOCKET:-/tmp/cinderd.sock}"
WAIT_SECS="${CINDER_WAIT_SECS:-60}"
if [[ -x "$SCRIPT_DIR/cinder-stat" ]]; then
  DEFAULT_STAT="$SCRIPT_DIR/cinder-stat"
else
  DEFAULT_STAT="$ROOT/build/cinder-stat"
fi
if [[ -x "$SCRIPT_DIR/loom-serve" ]]; then
  DEFAULT_LOOM="$SCRIPT_DIR/loom-serve"
else
  DEFAULT_LOOM="$ROOT/third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve/loom-serve"
fi
STAT_BIN="${CINDER_STAT_BIN:-$DEFAULT_STAT}"
BIN="${LOOM_SERVE_BIN:-$DEFAULT_LOOM}"

cinderd_ready() {
  if [[ -x "$STAT_BIN" ]]; then
    "$STAT_BIN" --socket "$SOCK" >/dev/null 2>&1
  else
    [[ -S "$SOCK" ]]
  fi
}

export CINDER_SOCKET="$SOCK"

SECONDS=0
while true; do
  if cinderd_ready; then
    exec "$BIN" "$@"
  fi
  (( SECONDS < WAIT_SECS )) || break
  sleep 0.5
done

echo "run-loom-serve: timed out waiting for live cinderd on socket: $SOCK" >&2
exit 1
