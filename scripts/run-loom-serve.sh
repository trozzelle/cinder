#!/usr/bin/env bash
#
# scripts/run-loom-serve.sh — wait for cinderd's Unix socket, then exec loom-serve.
# Used by com.cinder.loom-serve LaunchAgent so boot/login startup never races cinderd.

set -euo pipefail
export PATH="/opt/homebrew/bin:$PATH"

SOCK="${CINDER_SOCKET:-/tmp/cinderd.sock}"
WAIT_SECS="${CINDER_WAIT_SECS:-60}"
BIN="${LOOM_SERVE_BIN:-$(cd "$(dirname "$0")/.." && pwd)/third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve/loom-serve}"

for ((i = 0; i < WAIT_SECS * 2; i++)); do
  if [[ -S "$SOCK" ]]; then
    break
  fi
  sleep 0.5
done

if [[ ! -S "$SOCK" ]]; then
  echo "run-loom-serve: timed out waiting for cinderd socket: $SOCK" >&2
  exit 1
fi

export CINDER_SOCKET="$SOCK"
exec "$BIN" "$@"
