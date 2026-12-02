#!/usr/bin/env bash
#
# scripts/fetch-mac-linuxgpu.sh — fetch pinned unmodified upstream
# lemonade-sdk/mac_linuxgpu into third_party/mac_linuxgpu.
#
# Safe to re-run; leaves third_party/mac_linuxgpu unmodified. Upstream Linux
# headers/sources and firmware blobs are bootstrapped automatically on first
# build by mac_linuxgpu's own Makefile (scripts/bootstrap.sh).

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

MLG_URL="${MLG_URL:-https://github.com/lemonade-sdk/mac_linuxgpu.git}"
MLG_COMMIT="${MLG_COMMIT:-e31d50c09f2b44797f67c76f5d7aaa90f6b90246}"
MLG_DIR="${MLG_DIR:-$ROOT/third_party/mac_linuxgpu}"

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'fetch-mac-linuxgpu: error: %s\n' "$*" >&2; exit 1; }

if [[ -e "$MLG_DIR/.git" ]]; then
  cur="$(git -C "$MLG_DIR" rev-parse HEAD)"
  if [[ "$cur" != "$MLG_COMMIT" && "${MLG_ALLOW_ANY_COMMIT:-0}" != "1" ]]; then
    die "$MLG_DIR is at $cur (expected $MLG_COMMIT; set MLG_ALLOW_ANY_COMMIT=1 to override)"
  fi
  echo "fetch-mac-linuxgpu: already present at $MLG_DIR ($cur)"
  exit 0
fi

if [[ -f "$MLG_DIR/Makefile" ]]; then
  echo "fetch-mac-linuxgpu: using existing tree at $MLG_DIR"
  exit 0
fi

if [[ -e "$MLG_DIR" ]] && [[ -n "$(ls -A "$MLG_DIR" 2>/dev/null || true)" ]]; then
  die "$MLG_DIR exists and is non-empty without a mac_linuxgpu checkout"
fi

command -v git >/dev/null 2>&1 || die "git not found (install Xcode Command Line Tools)"

mkdir -p "$(dirname "$MLG_DIR")"
TMP_CLONE="${MLG_DIR}.tmp.$$"
cleanup() {
  rm -rf "$TMP_CLONE"
}
trap cleanup EXIT

step "Cloning upstream mac_linuxgpu @ ${MLG_COMMIT}"
git clone --no-checkout "$MLG_URL" "$TMP_CLONE"
git -C "$TMP_CLONE" checkout --quiet "$MLG_COMMIT"

rm -rf "$MLG_DIR"
mv "$TMP_CLONE" "$MLG_DIR"
trap - EXIT

echo "fetch-mac-linuxgpu: ready at $MLG_DIR ($MLG_COMMIT)"
