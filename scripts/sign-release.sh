#!/usr/bin/env bash
# scripts/sign-release.sh — Developer ID codesigning, Apple notarization, and
# signature verification for Cinder macOS release archives and staged prefixes.
#
# Usage:
#   Sign (and optionally notarize) a release tarball in place:
#     scripts/sign-release.sh --archive dist/cinder-0.1.0-macos-arm64.tar.gz \
#       --identity "Developer ID Application: Name (TEAMID)" [--team-id TEAMID] \
#       [--entitlements packaging/macos/entitlements.plist] \
#       [--keychain /path/to/signing.keychain-db] \
#       [--notarize --notary-key /path/to/AuthKey.p8 --notary-key-id ID [--notary-issuer UUID]]
#
#   Sign a staged directory in place:
#     scripts/sign-release.sh --dir /path/to/cinder-0.1.0-macos-arm64 \
#       --identity "Developer ID Application: Name (TEAMID)" [...]
#
#   Verify every Mach-O in a staged directory:
#     scripts/sign-release.sh --verify-dir /path/to/cinder-0.1.0-macos-arm64 \
#       [--require-developer-id [--team-id TEAMID]]
#
# Environment overrides (for offline unit tests):
#   CINDER_CODESIGN_BIN   Path to codesign executable (default: /usr/bin/codesign)
#   CINDER_XCRUN_BIN      Path to xcrun executable (default: /usr/bin/xcrun)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

CODESIGN_BIN="${CINDER_CODESIGN_BIN:-/usr/bin/codesign}"
XCRUN_BIN="${CINDER_XCRUN_BIN:-/usr/bin/xcrun}"

ARCHIVE=""
TARGET_DIR=""
VERIFY_DIR=""
IDENTITY=""
KEYCHAIN=""
ENTITLEMENTS="$ROOT_DIR/packaging/macos/entitlements.plist"
TEAM_ID=""
NOTARIZE=0
NOTARY_KEY=""
NOTARY_KEY_ID=""
NOTARY_ISSUER=""
NOTARY_PROFILE=""
NOTARY_TIMEOUT="30m"
REQUIRE_DEV_ID=0

usage() {
  cat <<'EOF'
Usage:
  scripts/sign-release.sh --archive <tar.gz> --identity <id> [options]
  scripts/sign-release.sh --dir <staged-dir> --identity <id> [options]
  scripts/sign-release.sh --verify-dir <staged-dir> [--require-developer-id [--team-id <id>]]

Options:
  --archive <path>         Release .tar.gz to extract, sign, optionally notarize, and repack in place
  --dir <path>             Staged release directory to sign in place
  --verify-dir <path>      Verify Mach-O signatures under <path> without modifying files
  --identity <string>      Developer ID Application signing identity
  --keychain <path>        Keychain containing the signing identity
  --entitlements <plist>   Entitlements plist for Mach-O executables (default: packaging/macos/entitlements.plist)
  --team-id <id>           Require TeamIdentifier=<id> (10 characters) on every Developer ID signature
  --notarize               Submit signed payload to Apple notarytool (--wait)
  --notary-key <path>      App Store Connect API key (.p8) for notarytool
  --notary-key-id <id>     App Store Connect API Key ID
  --notary-issuer <uuid>   App Store Connect API Issuer UUID (required for Team API keys; omit for Individual keys)
  --notary-profile <name>  notarytool keychain profile (alternative to API key flags)
  --notary-timeout <dur>   notarytool wait timeout (default: 30m)
  --require-developer-id   With --verify-dir, require Developer ID authority, Hardened Runtime, and timestamp
  -h, --help               Show this help
EOF
}

die() {
  printf 'sign-release: error: %s\n' "$*" >&2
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
      TARGET_DIR="$2"
      shift 2
      ;;
    --verify-dir)
      [[ $# -ge 2 ]] || die "--verify-dir requires a path"
      VERIFY_DIR="$2"
      shift 2
      ;;
    --identity)
      [[ $# -ge 2 ]] || die "--identity requires a value"
      IDENTITY="$2"
      shift 2
      ;;
    --keychain)
      [[ $# -ge 2 ]] || die "--keychain requires a path"
      KEYCHAIN="$2"
      shift 2
      ;;
    --entitlements)
      [[ $# -ge 2 ]] || die "--entitlements requires a path"
      ENTITLEMENTS="$2"
      shift 2
      ;;
    --team-id)
      [[ $# -ge 2 ]] || die "--team-id requires a value"
      TEAM_ID="$2"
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
    --require-developer-id)
      REQUIRE_DEV_ID=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

mode_count=0
[[ -n "$ARCHIVE" ]] && mode_count=$((mode_count + 1))
[[ -n "$TARGET_DIR" ]] && mode_count=$((mode_count + 1))
[[ -n "$VERIFY_DIR" ]] && mode_count=$((mode_count + 1))
(( mode_count == 1 )) || die "specify exactly one of --archive, --dir, or --verify-dir"
if [[ -n "$TEAM_ID" ]]; then
  [[ "$TEAM_ID" =~ ^[A-Z0-9]{10}$ ]] || die "invalid --team-id '$TEAM_ID' (expected 10 uppercase letters or digits)"
  if [[ -n "$VERIFY_DIR" ]] && (( ! REQUIRE_DEV_ID )); then
    die "--team-id requires --require-developer-id with --verify-dir"
  fi
fi

is_macho() {
  local f="$1"
  file -b -- "$f" | grep -q 'Mach-O'
}

is_macho_library() {
  local f="$1"
  file -b -- "$f" | grep -qE 'Mach-O.*(shared library|bundle)'
}

collect_macho_files() {
  local root="$1"
  DYLIBS=()
  EXECUTABLES=()
  local f
  while IFS= read -r -d '' f; do
    is_macho "$f" || continue
    if is_macho_library "$f"; then
      DYLIBS+=("$f")
    else
      EXECUTABLES+=("$f")
    fi
  done < <(find "$root" -type f ! -name '*.metallib' -print0 | LC_ALL=C sort -z)
}

verify_one_macho() {
  local f="$1"
  local require_dev_id="$2"
  local is_library="$3"
  local info ents bad_cs
  "$CODESIGN_BIN" --verify --strict --verbose=2 -- "$f" 2>/dev/null ||
    die "codesign --verify failed for $f"
  ents="$("$CODESIGN_BIN" -d --entitlements - --xml -- "$f" 2>/dev/null)" ||
    die "codesign could not read the entitlements of $f"
  if grep -qE 'com\.apple\.security\.get-task-allow' <<<"$ents"; then
    die "$f carries forbidden get-task-allow entitlement"
  fi
  if (( is_library )); then
    if grep -qE 'com\.apple\.security\.cs\.' <<<"$ents"; then
      die "library $f carries a Hardened Runtime exception entitlement"
    fi
  else
    bad_cs="$(grep -oE 'com\.apple\.security\.cs\.[A-Za-z0-9._-]+' <<<"$ents" | grep -vx 'com\.apple\.security\.cs\.disable-library-validation' || true)"
    if [[ -n "$bad_cs" ]]; then
      die "$f carries unexpected Hardened Runtime exception entitlement(s): $bad_cs"
    fi
  fi
  if (( require_dev_id )); then
    info="$("$CODESIGN_BIN" -dvv -- "$f" 2>&1)" ||
      die "codesign -dvv failed for $f"
    grep -q '^Authority=Developer ID Application:' <<<"$info" ||
      die "$f is not signed with a Developer ID Application certificate"
    if [[ -n "$TEAM_ID" ]]; then
      grep -qx "TeamIdentifier=${TEAM_ID}" <<<"$info" ||
        die "$f is not signed by TeamIdentifier=${TEAM_ID}"
    fi
    grep -qE '^CodeDirectory .*flags=.*\(runtime\)' <<<"$info" ||
      die "$f is missing Hardened Runtime flag"
    grep -q '^Timestamp=' <<<"$info" ||
      die "$f is missing a secure signing timestamp"
  fi
}

verify_macho_tree() {
  local root="$1"
  local require_dev_id="$2"
  [[ -d "$root" ]] || die "directory not found: $root"

  collect_macho_files "$root"
  local total=$(( ${#DYLIBS[@]} + ${#EXECUTABLES[@]} ))
  (( total > 0 )) || die "no Mach-O binaries found under $root"

  local f
  if (( ${#DYLIBS[@]} > 0 )); then
    for f in "${DYLIBS[@]}"; do
      verify_one_macho "$f" "$require_dev_id" 1
    done
  fi
  if (( ${#EXECUTABLES[@]} > 0 )); then
    for f in "${EXECUTABLES[@]}"; do
      verify_one_macho "$f" "$require_dev_id" 0
    done
  fi

  if (( require_dev_id )); then
    step "Verified $total Mach-O files (Developer ID Application${TEAM_ID:+ $TEAM_ID}, Hardened Runtime, Timestamp)"
  else
    step "Verified $total Mach-O files (strict codesign)"
  fi
}

if [[ -n "$VERIFY_DIR" ]]; then
  verify_macho_tree "$VERIFY_DIR" "$REQUIRE_DEV_ID"
  exit 0
fi

[[ -n "$IDENTITY" ]] || die "--identity is required for signing"
[[ "$IDENTITY" != "-" ]] || die "ad-hoc signing ('-') is not permitted for release signing; pass a Developer ID Application identity"
[[ -f "$ENTITLEMENTS" ]] || die "entitlements plist not found: $ENTITLEMENTS"
if [[ -n "$KEYCHAIN" && ! -f "$KEYCHAIN" ]]; then
  die "keychain not found: $KEYCHAIN"
fi

if (( NOTARIZE )); then
  if [[ -n "$NOTARY_PROFILE" ]]; then
    if [[ -n "$NOTARY_KEY" || -n "$NOTARY_KEY_ID" || -n "$NOTARY_ISSUER" ]]; then
      die "--notary-profile cannot be combined with --notary-key/--notary-key-id/--notary-issuer"
    fi
  else
    [[ -n "$NOTARY_KEY" && -n "$NOTARY_KEY_ID" ]] ||
      die "--notarize requires either --notary-profile or --notary-key + --notary-key-id (plus --notary-issuer for Team API keys)"
    [[ -f "$NOTARY_KEY" ]] || die "notary API key not found: $NOTARY_KEY"
  fi
fi

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/cinder-sign-release.XXXXXX")"
chmod 700 "$WORK_TMP"
TMP_ARCHIVE=""
TMP_SHA=""
TMP_SUMS=""
cleanup() {
  rm -f "${TMP_ARCHIVE:-}" "${TMP_SHA:-}" "${TMP_SUMS:-}"
  rm -rf "$WORK_TMP"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

STAGE_ROOT=""
ARCHIVE_DIR=""
ARCHIVE_NAME=""
TOP_DIR=""

if [[ -n "$ARCHIVE" ]]; then
  [[ -f "$ARCHIVE" ]] || die "archive not found: $ARCHIVE"
  ARCHIVE_DIR="$(cd "$(dirname "$ARCHIVE")" && pwd)"
  ARCHIVE_NAME="$(basename "$ARCHIVE")"
  ARCHIVE="$ARCHIVE_DIR/$ARCHIVE_NAME"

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
  STAGE_ROOT="${entries[0]}"
  TOP_DIR="$(basename "$STAGE_ROOT")"
else
  [[ -d "$TARGET_DIR" ]] || die "directory not found: $TARGET_DIR"
  STAGE_ROOT="$(cd "$TARGET_DIR" && pwd)"
fi

sign_file() {
  local f="$1"
  local with_entitlements="$2"
  local args=(--force --options runtime --timestamp --sign "$IDENTITY")
  if [[ -n "$KEYCHAIN" ]]; then
    args+=(--keychain "$KEYCHAIN")
  fi
  if (( with_entitlements )); then
    args+=(--entitlements "$ENTITLEMENTS")
  fi
  "$CODESIGN_BIN" "${args[@]}" -- "$f"
}

collect_macho_files "$STAGE_ROOT"
total_machos=$(( ${#DYLIBS[@]} + ${#EXECUTABLES[@]} ))
(( total_machos > 0 )) || die "no Mach-O binaries found under $STAGE_ROOT"

step "Signing ${#DYLIBS[@]} Mach-O libraries and ${#EXECUTABLES[@]} executables"
if (( ${#DYLIBS[@]} > 0 )); then
  for f in "${DYLIBS[@]}"; do
    sign_file "$f" 0
  done
fi
if (( ${#EXECUTABLES[@]} > 0 )); then
  for f in "${EXECUTABLES[@]}"; do
    sign_file "$f" 1
  done
fi
verify_macho_tree "$STAGE_ROOT" 1

if (( NOTARIZE )); then
  NOTARY_ZIP="$WORK_TMP/notary-payload.zip"
  NOTARY_JSON="$WORK_TMP/notary-result.json"
  step "Submitting signed binaries for Apple notarization"
  /usr/bin/ditto -c -k --keepParent -- "$STAGE_ROOT" "$NOTARY_ZIP"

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
  "$XCRUN_BIN" notarytool submit "$NOTARY_ZIP" \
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
    printf 'sign-release: notarization failed (rc=%s, status=%s, id=%s): %s\n' \
      "$submit_rc" "${notary_status:-unknown}" "${notary_id:-unknown}" "${notary_msg:-no message}" >&2
    if [[ -n "$notary_id" ]]; then
      "$XCRUN_BIN" notarytool log "$notary_id" "${notary_auth[@]}" >&2 || true
    fi
    exit 1
  fi
  step "Apple notarization Accepted (submission id: ${notary_id:-unknown})"
  rm -f "$NOTARY_ZIP" "$NOTARY_JSON"
fi

if [[ -n "$ARCHIVE" ]]; then
  step "Repacking signed release archive and refreshing checksums"
  TMP_ARCHIVE="$(mktemp "$ARCHIVE_DIR/.${ARCHIVE_NAME}.tmp.XXXXXX")"
  COPYFILE_DISABLE=1 tar -czf "$TMP_ARCHIVE" -C "$WORK_TMP/extract" "$TOP_DIR"
  chmod 0644 "$TMP_ARCHIVE"
  mv -f "$TMP_ARCHIVE" "$ARCHIVE"
  TMP_ARCHIVE=""

  TMP_SHA="$(mktemp "$ARCHIVE_DIR/.${ARCHIVE_NAME}.sha256.tmp.XXXXXX")"
  TMP_SUMS="$(mktemp "$ARCHIVE_DIR/.SHA256SUMS.tmp.XXXXXX")"
  (
    cd "$ARCHIVE_DIR"
    shasum -a 256 "$ARCHIVE_NAME" > "$TMP_SHA"
    chmod 0644 "$TMP_SHA"
    mv -f "$TMP_SHA" "${ARCHIVE_NAME}.sha256"
    new_line="$(cat "${ARCHIVE_NAME}.sha256")"
    if [[ -f "SHA256SUMS" ]]; then
      awk -v name="$ARCHIVE_NAME" '$2 != name && $2 != "*" name' SHA256SUMS > "$TMP_SUMS"
      printf '%s\n' "$new_line" >> "$TMP_SUMS"
    else
      printf '%s\n' "$new_line" > "$TMP_SUMS"
    fi
    chmod 0644 "$TMP_SUMS"
    mv -f "$TMP_SUMS" "SHA256SUMS"
    shasum -a 256 -c "${ARCHIVE_NAME}.sha256" >/dev/null
    shasum -a 256 -c "SHA256SUMS" >/dev/null
  )
  TMP_SHA=""
  TMP_SUMS=""
fi

step "Release signing complete ($total_machos Mach-O files)"
