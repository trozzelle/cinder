#!/usr/bin/env bash
#
# scripts/run-loom-serve.sh — wait for cinderd's Unix socket, then exec loom-serve.
# Used by com.cinder.loom-serve LaunchAgent so boot/login startup never races cinderd.

set -euo pipefail
export PATH="/opt/homebrew/bin:$PATH"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOCK="${CINDER_SOCKET:-/tmp/cinderd.sock}"
WAIT_SECS="${CINDER_WAIT_SECS:-60}"
STAT_BIN="${CINDER_STAT_BIN:-$ROOT/build/cinder-stat}"
BIN="${LOOM_SERVE_BIN:-$ROOT/third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve/loom-serve}"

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
