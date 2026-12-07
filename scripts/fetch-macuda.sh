#!/usr/bin/env bash
#
# scripts/fetch-macuda.sh — fetch pinned unmodified upstream Davinchy/macuda
# (MIT-licensed libtinynv userspace NVIDIA driver) into third_party/macuda
# and stage SHA-256 verified NVIDIA GSP 570.144 firmware.
#
# Safe to re-run; leaves third_party/macuda unmodified.

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

MACUDA_URL="${MACUDA_URL:-https://github.com/Davinchy/macuda.git}"
MACUDA_COMMIT="${MACUDA_COMMIT:-e797e313654ad1c7dd86d60667751ab3872c3a12}"
MACUDA_DIR="${MACUDA_DIR:-$ROOT/third_party/macuda}"
MACUDA_SKIP_FIRMWARE="${MACUDA_SKIP_FIRMWARE:-0}"

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'fetch-macuda: error: %s\n' "$*" >&2; exit 1; }

RESOLVED_REV="$MACUDA_COMMIT"

if [[ -e "$MACUDA_DIR/.git" ]]; then
  cur="$(git -C "$MACUDA_DIR" rev-parse HEAD)"
  if [[ "$cur" != "$MACUDA_COMMIT" && "${MACUDA_ALLOW_ANY_COMMIT:-0}" != "1" ]]; then
    die "$MACUDA_DIR is at $cur (expected $MACUDA_COMMIT; set MACUDA_ALLOW_ANY_COMMIT=1 to override)"
  fi
  RESOLVED_REV="$cur"
  echo "fetch-macuda: already present at $MACUDA_DIR ($cur)"
elif [[ -f "$MACUDA_DIR/cuda-shim/libtinynv/Makefile" ]]; then
  RESOLVED_REV="untracked"
  echo "fetch-macuda: using existing tree at $MACUDA_DIR"
else
  if [[ -e "$MACUDA_DIR" ]] && [[ -n "$(ls -A "$MACUDA_DIR" 2>/dev/null || true)" ]]; then
    die "$MACUDA_DIR exists and is non-empty without a macuda checkout"
  fi
  command -v git >/dev/null 2>&1 || die "git not found (install Xcode Command Line Tools)"

  mkdir -p "$(dirname "$MACUDA_DIR")"
  TMP_CLONE="${MACUDA_DIR}.tmp.$$"
  cleanup() { rm -rf "$TMP_CLONE"; }
  trap cleanup EXIT

  step "Cloning upstream macuda @ ${MACUDA_COMMIT}"
  git clone --no-checkout "$MACUDA_URL" "$TMP_CLONE"
  git -C "$TMP_CLONE" checkout --quiet "$MACUDA_COMMIT"

  rm -rf "$MACUDA_DIR"
  mv "$TMP_CLONE" "$MACUDA_DIR"
  trap - EXIT
fi

if [[ "$MACUDA_SKIP_FIRMWARE" != "1" ]]; then
  FW_SCRIPT="$MACUDA_DIR/cuda-shim/libtinynv/tools/fetch_firmware.sh"
  [[ -f "$FW_SCRIPT" ]] || die "missing firmware fetch script: $FW_SCRIPT"
  step "Staging SHA-256 verified NVIDIA GSP firmware"
  (cd "$MACUDA_DIR/cuda-shim/libtinynv" && bash tools/fetch_firmware.sh)
fi

echo "fetch-macuda: ready at $MACUDA_DIR ($RESOLVED_REV)"
