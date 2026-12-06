#!/usr/bin/env bash
#
# scripts/render-homebrew-formula.sh — render packaging/homebrew/cinder.rb.in
# into a verified Homebrew formula for a tagged macOS arm64 release archive.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VERSION=""
SHA256=""
TEMPLATE="$ROOT/packaging/homebrew/cinder.rb.in"
OUTPUT=""
REPO="trozzelle/cinder"

usage() {
  cat <<EOF
Usage: $0 --version <X.Y.Z> --sha256 <64-hex> [--template <path>] [--output <path>] [--repo <owner/repo>]

Options:
  --version VER     Strict SemVer version string (e.g. 0.1.0 or 0.2.0-rc.1)
  --sha256 HASH     64-character hexadecimal SHA-256 digest of the release tarball
  --template PATH   Formula template path (default: packaging/homebrew/cinder.rb.in)
  --output PATH     Output formula path (default: stdout)
  --repo OWNER/REPO GitHub repository hosting the release (default: trozzelle/cinder)
  -h, --help        Show this help
EOF
}

die() {
  printf 'render-homebrew-formula: error: %s\n' "$*" >&2
  exit 1
}

require_arg() {
  [[ "$2" -ge 2 ]] || die "$1 requires a value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)  require_arg "$1" $#; VERSION="$2"; shift 2 ;;
    --sha256)   require_arg "$1" $#; SHA256="$2"; shift 2 ;;
    --template) require_arg "$1" $#; TEMPLATE="$2"; shift 2 ;;
    --output)   require_arg "$1" $#; OUTPUT="$2"; shift 2 ;;
    --repo)     require_arg "$1" $#; REPO="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *)          die "unknown argument: $1" ;;
  esac
done

[[ -n "$VERSION" ]] || die "--version is required"
[[ -n "$SHA256" ]] || die "--sha256 is required"

SEMVER_RE='^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$'
if [[ ! "$VERSION" =~ $SEMVER_RE ]]; then
  die "invalid --version '$VERSION' (expected SemVer X.Y.Z without leading 'v')"
fi

SHA256_RE='^[0-9A-Fa-f]{64}$'
if [[ ! "$SHA256" =~ $SHA256_RE ]]; then
  die "invalid --sha256 '$SHA256' (expected 64 hexadecimal characters)"
fi
REPO_RE='^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$'
if [[ ! "$REPO" =~ $REPO_RE || "$REPO" == *..* ]]; then
  die "invalid --repo '$REPO' (expected OWNER/REPO)"
fi

SHA256="$(printf '%s' "$SHA256" | tr '[:upper:]' '[:lower:]')"

[[ -f "$TEMPLATE" && -r "$TEMPLATE" ]] || die "template not readable: $TEMPLATE"

TMP_OUT="$(mktemp "${TMPDIR:-/tmp}/cinder-formula.XXXXXX")"
TMP_STAGE=""
cleanup() {
  rm -f "$TMP_OUT"
  [[ -z "$TMP_STAGE" ]] || rm -f "$TMP_STAGE"
}
trap cleanup EXIT

sed \
  -e "s|@VERSION@|${VERSION}|g" \
  -e "s|@MACOS_ARM64_SHA256@|${SHA256}|g" \
  -e "s|@GITHUB_REPO@|${REPO}|g" \
  "$TEMPLATE" > "$TMP_OUT"

if [[ ! -s "$TMP_OUT" ]]; then
  die "rendered formula is empty"
fi

unreplaced="$(grep -nE '@[A-Z0-9_]+@' "$TMP_OUT" || true)"
if [[ -n "$unreplaced" ]]; then
  printf 'render-homebrew-formula: error: unreplaced template placeholder(s):\n%s\n' "$unreplaced" >&2
  exit 1
fi

if command -v ruby >/dev/null 2>&1; then
  ruby -c "$TMP_OUT" >/dev/null
fi

if [[ -n "$OUTPUT" ]]; then
  out_dir="$(dirname "$OUTPUT")"
  mkdir -p "$out_dir"
  TMP_STAGE="$(mktemp "${out_dir}/.cinder-formula.XXXXXX")"
  cp "$TMP_OUT" "$TMP_STAGE"
  chmod 644 "$TMP_STAGE"
  mv -f "$TMP_STAGE" "$OUTPUT"
  TMP_STAGE=""
else
  cat "$TMP_OUT"
fi
