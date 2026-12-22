#!/usr/bin/env bash
# scripts/build-pkg.sh — build, optionally Developer-ID sign, notarize, and
# staple a macOS arm64 .pkg installer for Cinder (/opt/cinder + /etc/paths.d/cinder).
#
# Usage:
#   scripts/build-pkg.sh --archive dist/cinder-0.1.0-macos-arm64.tar.gz \
#     --version 0.1.0 \
#     --output dist/cinder-0.1.0-macos-arm64.pkg \
#     [--sign-identity "Developer ID Installer: Name (TEAMID)"] \
#     [--keychain /path/to/signing.keychain-db] \
#     [--notarize --notary-key /path/to/AuthKey.p8 --notary-key-id ID [--notary-issuer UUID]]
#
#   scripts/build-pkg.sh --dir /path/to/cinder-0.1.0-macos-arm64 \
#     --version 0.1.0 --output dist/cinder-0.1.0-macos-arm64.pkg [...]
#
# Environment overrides (for offline unit tests):
#   CINDER_PKGBUILD_BIN      Path to pkgbuild (default: /usr/bin/pkgbuild)
#   CINDER_PRODUCTBUILD_BIN  Path to productbuild (default: /usr/bin/productbuild)
#   CINDER_PKGUTIL_BIN       Path to pkgutil (default: /usr/sbin/pkgutil)
#   CINDER_XCRUN_BIN         Path to xcrun (default: /usr/bin/xcrun)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PKGBUILD_BIN="${CINDER_PKGBUILD_BIN:-/usr/bin/pkgbuild}"
PRODUCTBUILD_BIN="${CINDER_PRODUCTBUILD_BIN:-/usr/bin/productbuild}"
PKGUTIL_BIN="${CINDER_PKGUTIL_BIN:-/usr/sbin/pkgutil}"
XCRUN_BIN="${CINDER_XCRUN_BIN:-/usr/bin/xcrun}"

ARCHIVE=""
SOURCE_DIR=""
VERSION=""
OUTPUT=""
SIGN_IDENTITY=""
KEYCHAIN=""
NOTARIZE=0
NOTARY_KEY=""
NOTARY_KEY_ID=""
NOTARY_ISSUER=""
NOTARY_PROFILE=""
NOTARY_TIMEOUT="30m"
PKG_TEMPLATES_DIR="$ROOT_DIR/packaging/macos/pkg"

usage() {
  cat <<'EOF'
Usage:
  scripts/build-pkg.sh --archive <tar.gz> --version <semver> --output <out.pkg> [options]
  scripts/build-pkg.sh --dir <staged-dir> --version <semver> --output <out.pkg> [options]

Options:
  --archive <path>         Staged/signed release .tar.gz containing one top-level directory
  --dir <path>             Staged/signed release directory containing bin/cinder
  --version <semver>       Release version (e.g. 0.1.0 or 0.1.0-rc.1; leading v stripped)
  --output <path>          Destination .pkg file path (also writes <output>.sha256)
  --sign-identity <id>     Developer ID Installer signing identity (omit for unsigned .pkg)
  --keychain <path>        Keychain containing the Developer ID Installer identity
  --notarize               Submit signed .pkg to Apple notarytool (--wait) and staple ticket
  --notary-key <path>      App Store Connect API key (.p8) for notarytool
  --notary-key-id <id>     App Store Connect API Key ID
  --notary-issuer <uuid>   App Store Connect API Issuer UUID (for Team API keys)
  --notary-profile <name>  notarytool keychain profile (alternative to API key flags)
  --notary-timeout <dur>   notarytool wait timeout (default: 30m)
  -h, --help               Show this help
EOF
}

die() {
  printf 'build-pkg: error: %s\n' "$*" >&2
  exit 1
}

step() {
  printf '==> %s\n' "$*"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --archive)
      [[ $# -ge 2 ]] || die "--archive requires a path"
      ARCHIVE="$2"
      shift 2
      ;;
    --dir)
      [[ $# -ge 2 ]] || die "--dir requires a path"
      SOURCE_DIR="$2"
      shift 2
      ;;
    --version)
      [[ $# -ge 2 ]] || die "--version requires a value"
      VERSION="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || die "--output requires a path"
      OUTPUT="$2"
      shift 2
      ;;
    --sign-identity)
      [[ $# -ge 2 ]] || die "--sign-identity requires a value"
      SIGN_IDENTITY="$2"
      shift 2
      ;;
    --keychain)
      [[ $# -ge 2 ]] || die "--keychain requires a path"
      KEYCHAIN="$2"
      shift 2
      ;;
    --notarize)
      NOTARIZE=1
      shift
      ;;
    --notary-key)
      [[ $# -ge 2 ]] || die "--notary-key requires a path"
      NOTARY_KEY="$2"
      shift 2
      ;;
    --notary-key-id)
      [[ $# -ge 2 ]] || die "--notary-key-id requires a value"
      NOTARY_KEY_ID="$2"
      shift 2
      ;;
    --notary-issuer)
      [[ $# -ge 2 ]] || die "--notary-issuer requires a value"
      NOTARY_ISSUER="$2"
      shift 2
      ;;
    --notary-profile)
      [[ $# -ge 2 ]] || die "--notary-profile requires a value"
      NOTARY_PROFILE="$2"
      shift 2
      ;;
    --notary-timeout)
      [[ $# -ge 2 ]] || die "--notary-timeout requires a duration"
      NOTARY_TIMEOUT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

if [[ -n "$ARCHIVE" && -n "$SOURCE_DIR" ]]; then
  die "specify only one of --archive or --dir"
fi
if [[ -z "$ARCHIVE" && -z "$SOURCE_DIR" ]]; then
  die "one of --archive or --dir is required"
fi
[[ -n "$VERSION" ]] || die "--version is required"
[[ -n "$OUTPUT" ]] || die "--output is required"

VERSION="${VERSION#v}"
if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$ ]]; then
  die "invalid --version '$VERSION' (expected SemVer X.Y.Z or X.Y.Z-prerelease)"
fi

if [[ "$SIGN_IDENTITY" == "-" ]]; then
  die "ad-hoc signing ('-') is not permitted for installer packages; omit --sign-identity for unsigned builds"
fi
if [[ -n "$KEYCHAIN" && ! -f "$KEYCHAIN" ]]; then
  die "keychain not found: $KEYCHAIN"
fi

if (( NOTARIZE )); then
  [[ -n "$SIGN_IDENTITY" ]] || die "--notarize requires --sign-identity"
  if [[ -n "$NOTARY_PROFILE" ]]; then
    if [[ -n "$NOTARY_KEY" || -n "$NOTARY_KEY_ID" || -n "$NOTARY_ISSUER" ]]; then
      die "do not combine --notary-profile with --notary-key/--notary-key-id/--notary-issuer"
    fi
  else
    [[ -n "$NOTARY_KEY" && -n "$NOTARY_KEY_ID" ]] ||
      die "--notarize requires either --notary-profile or --notary-key + --notary-key-id"
    [[ -f "$NOTARY_KEY" ]] || die "notary API key not found: $NOTARY_KEY"
  fi
fi

for tmpl in distribution.xml.in welcome.html.in conclusion.html.in; do
  [[ -f "$PKG_TEMPLATES_DIR/$tmpl" ]] || die "missing template: $PKG_TEMPLATES_DIR/$tmpl"
done
[[ -f "$ROOT_DIR/LICENSE" ]] || die "missing LICENSE file in $ROOT_DIR"

OUT_DIR="$(dirname "$OUTPUT")"
OUT_NAME="$(basename "$OUTPUT")"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
OUTPUT="$OUT_DIR/$OUT_NAME"

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/cinder-build-pkg.XXXXXX")"
chmod 700 "$WORK_TMP"
TMP_OUT_PKG=""
TMP_OUT_SHA=""
cleanup() {
  rm -f "${TMP_OUT_PKG:-}" "${TMP_OUT_SHA:-}"
  rm -rf "$WORK_TMP"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

STAGE_SRC=""
if [[ -n "$ARCHIVE" ]]; then
  [[ -f "$ARCHIVE" ]] || die "archive not found: $ARCHIVE"
  EXTRACT_DIR="$WORK_TMP/extract"
  mkdir -p "$EXTRACT_DIR"
  tar -xzf "$ARCHIVE" -C "$EXTRACT_DIR"
  entries=()
  while IFS= read -r -d '' e; do
    entries+=("$e")
  done < <(find "$EXTRACT_DIR" -mindepth 1 -maxdepth 1 -print0)
  if (( ${#entries[@]} != 1 )) || [[ ! -d "${entries[0]}" ]]; then
    die "expected exactly one top-level directory in $ARCHIVE"
  fi
  STAGE_SRC="${entries[0]}"
else
  [[ -d "$SOURCE_DIR" ]] || die "directory not found: $SOURCE_DIR"
  STAGE_SRC="$(cd "$SOURCE_DIR" && pwd)"
fi

[[ -x "$STAGE_SRC/bin/cinder" ]] || die "staged input is missing executable bin/cinder: $STAGE_SRC"
[[ -x "$STAGE_SRC/libexec/cinder/cinder-infer" ]] || die "staged input is missing executable libexec/cinder/cinder-infer: $STAGE_SRC"
[[ -x "$STAGE_SRC/libexec/cinder/cinder-serve" ]] || die "staged input is missing executable libexec/cinder/cinder-serve: $STAGE_SRC"
[[ -x "$STAGE_SRC/libexec/cinder/cinder-tui" ]] || die "staged input is missing executable libexec/cinder/cinder-tui: $STAGE_SRC"
[[ -f "$STAGE_SRC/share/cinder/ui/index.html" ]] || die "staged input is missing share/cinder/ui/index.html: $STAGE_SRC"
[[ -f "$STAGE_SRC/share/cinder/ui/index.html.gz" ]] || die "staged input is missing share/cinder/ui/index.html.gz: $STAGE_SRC"

step "Staging /opt/cinder and /etc/paths.d/cinder payload"
PAYLOAD_ROOT="$WORK_TMP/payload"
mkdir -p "$PAYLOAD_ROOT/opt/cinder" "$PAYLOAD_ROOT/etc/paths.d"
/usr/bin/ditto -- "$STAGE_SRC" "$PAYLOAD_ROOT/opt/cinder"
printf '/opt/cinder/bin\n' > "$PAYLOAD_ROOT/etc/paths.d/cinder"
chmod 0644 "$PAYLOAD_ROOT/etc/paths.d/cinder"

RESOURCES_DIR="$WORK_TMP/resources"
mkdir -p "$RESOURCES_DIR"
COMPONENT_NAME="cinder-core-${VERSION}.pkg"
COMPONENT_PKG="$WORK_TMP/$COMPONENT_NAME"
DIST_XML="$WORK_TMP/distribution.xml"

render_template() {
  local src="$1"
  local dst="$2"
  sed \
    -e "s|@VERSION@|${VERSION}|g" \
    -e "s|@COMPONENT_PKG@|${COMPONENT_NAME}|g" \
    "$src" > "$dst"
  if grep -qE '@[A-Z0-9_]+@' "$dst"; then
    die "unreplaced placeholder left in rendered template $dst"
  fi
}

render_template "$PKG_TEMPLATES_DIR/distribution.xml.in" "$DIST_XML"
render_template "$PKG_TEMPLATES_DIR/welcome.html.in" "$RESOURCES_DIR/welcome.html"
render_template "$PKG_TEMPLATES_DIR/conclusion.html.in" "$RESOURCES_DIR/conclusion.html"
{
  cat "$ROOT_DIR/LICENSE"
  printf '\n\nFull third-party license notices are installed at /opt/cinder/share/cinder/licenses/.\n'
} > "$RESOURCES_DIR/license.txt"

step "Building component package ($COMPONENT_NAME)"
"$PKGBUILD_BIN" \
  --root "$PAYLOAD_ROOT" \
  --identifier com.cinder.pkg.core \
  --version "$VERSION" \
  --install-location / \
  --ownership recommended \
  "$COMPONENT_PKG"

TMP_OUT_PKG="$WORK_TMP/$OUT_NAME"
pb_args=(
  --distribution "$DIST_XML"
  --package-path "$WORK_TMP"
  --resources "$RESOURCES_DIR"
)
if [[ -n "$SIGN_IDENTITY" ]]; then
  step "Building signed product installer ($OUT_NAME)"
  pb_args+=(--sign "$SIGN_IDENTITY" --timestamp)
  if [[ -n "$KEYCHAIN" ]]; then
    pb_args+=(--keychain "$KEYCHAIN")
  fi
else
  step "Building unsigned product installer ($OUT_NAME)"
fi
"$PRODUCTBUILD_BIN" "${pb_args[@]}" "$TMP_OUT_PKG"

if [[ -n "$SIGN_IDENTITY" ]]; then
  step "Verifying installer package signature"
  "$PKGUTIL_BIN" --check-signature "$TMP_OUT_PKG"
fi

if (( NOTARIZE )); then
  NOTARY_JSON="$WORK_TMP/notary-pkg-result.json"
  step "Submitting $OUT_NAME for Apple notarization"
  notary_auth=()
  if [[ -n "$NOTARY_PROFILE" ]]; then
    notary_auth=(--keychain-profile "$NOTARY_PROFILE")
    if [[ -n "$KEYCHAIN" ]]; then
      notary_auth+=(--keychain "$KEYCHAIN")
    fi
  else
    notary_auth=(--key "$NOTARY_KEY" --key-id "$NOTARY_KEY_ID")
    if [[ -n "$NOTARY_ISSUER" ]]; then
      notary_auth+=(--issuer "$NOTARY_ISSUER")
    fi
  fi

  submit_rc=0
  "$XCRUN_BIN" notarytool submit "$TMP_OUT_PKG" \
    "${notary_auth[@]}" \
    --wait \
    --timeout "$NOTARY_TIMEOUT" \
    --output-format json > "$NOTARY_JSON" || submit_rc=$?

  notary_parsed="$(python3 - "$NOTARY_JSON" <<'PYEOF'
import json, sys

def clean(val):
    return " ".join(str(val or "").split())

try:
    with open(sys.argv[1], "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
except OSError as exc:
    print(f"io_error\n\n{clean(exc)}")
    sys.exit(0)

if not raw.strip():
    print("empty_output\n\nnotarytool produced no output")
    sys.exit(0)

try:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
except Exception:
    print(f"parse_error\n\n{clean(raw[:400])}")
    sys.exit(0)

print(f"{clean(data.get('status', ''))}\n{clean(data.get('id', ''))}\n{clean(data.get('message', ''))}")
PYEOF
)"
  notary_status=""
  notary_id=""
  notary_msg=""
  {
    IFS= read -r notary_status || true
    IFS= read -r notary_id || true
    IFS= read -r notary_msg || true
  } <<<"$notary_parsed"
  if (( submit_rc != 0 )) || [[ "$notary_status" != "Accepted" ]]; then
    printf 'build-pkg: notarization failed (rc=%s, status=%s, id=%s): %s\n' \
      "$submit_rc" "${notary_status:-unknown}" "${notary_id:-unknown}" "${notary_msg:-no message}" >&2
    if [[ -n "$notary_id" ]]; then
      "$XCRUN_BIN" notarytool log "$notary_id" "${notary_auth[@]}" >&2 || true
    fi
    exit 1
  fi
  step "Apple notarization Accepted (submission id: ${notary_id:-unknown}); stapling ticket"
  "$XCRUN_BIN" stapler staple -v "$TMP_OUT_PKG"
  "$XCRUN_BIN" stapler validate -v "$TMP_OUT_PKG"
fi

chmod 0644 "$TMP_OUT_PKG"
mv -f "$TMP_OUT_PKG" "$OUTPUT"
TMP_OUT_PKG=""

TMP_OUT_SHA="$(mktemp "$OUT_DIR/.${OUT_NAME}.sha256.tmp.XXXXXX")"
(cd "$OUT_DIR" && shasum -a 256 "$OUT_NAME") > "$TMP_OUT_SHA"
chmod 0644 "$TMP_OUT_SHA"
mv -f "$TMP_OUT_SHA" "${OUTPUT}.sha256"
TMP_OUT_SHA=""

step "Created $OUTPUT"
cat "${OUTPUT}.sha256"
