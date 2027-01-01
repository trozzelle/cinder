#!/usr/bin/env bash
#
# tests/cli/test_cinder_install.sh — offline verification of ./install.sh --dry-run,
# scripts/install-prefix.sh relocatable prefix staging, otool -L/-l rpath checks,
# symlink invocation from /tmp, --dist-dir release archive, Homebrew formula
# rendering, scripts/install-release.sh, and scripts/sign-release.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cinder_install_test.XXXXXX")"
METAL_PLACEHOLDER=""
METAL4_PLACEHOLDER=""
cleanup() {
  rm -rf "$TMP_ROOT"
  [[ -z "$METAL_PLACEHOLDER" ]] || rm -f "$METAL_PLACEHOLDER"
  [[ -z "$METAL4_PLACEHOLDER" ]] || rm -f "$METAL4_PLACEHOLDER"
}
trap cleanup EXIT

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

echo "=== test_cinder_install.sh ==="

# 1. ./install.sh --dry-run (default)
echo "  [1/9] testing ./install.sh --dry-run (default)"
dry_default="$(bash "$ROOT/install.sh" --dry-run)"
grep -q "Build tools:" <<<"$dry_default" || fail "default dry-run missing Build tools status"
grep -q "macrdna SDK:" <<<"$dry_default" || fail "default dry-run missing macrdna SDK status"
grep -q "install-prefix.sh" <<<"$dry_default" || fail "default dry-run missing install-prefix.sh"

# 2. ./install.sh --dry-run --no-hip
echo "  [2/9] testing ./install.sh --dry-run --no-hip"
dry_no_hip="$(bash "$ROOT/install.sh" --dry-run --no-hip)"
grep -q "R9700 HSACO:   skipped" <<<"$dry_no_hip" || fail "--no-hip dry-run did not mark HSACO skipped"

# 3. Build core artifacts needed for staging check
echo "  [3/9] building cli, cinder-infer, cinder-serve, cinder-tui, and embedded Web UI"
if ! command -v cargo >/dev/null 2>&1 && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
make -C "$ROOT" -s -j"$(sysctl -n hw.ncpu)" cli engine serve
make -C "$ROOT" -s tui
make -C "$ROOT" -s webui

METAL_LIB="$ROOT/build/engine/metal_ops.metallib"
if [[ ! -f "$METAL_LIB" ]]; then
  mkdir -p "$(dirname "$METAL_LIB")"
  : > "$METAL_LIB"
  METAL_PLACEHOLDER="$METAL_LIB"
fi
METAL4_LIB="$ROOT/build/engine/metal4_ops.metallib"
if [[ ! -f "$METAL4_LIB" ]]; then
  mkdir -p "$(dirname "$METAL4_LIB")"
  : > "$METAL4_LIB"
  METAL4_PLACEHOLDER="$METAL4_LIB"
fi

# 4. Stage into temp prefix + temp bin-dir using --stage-existing --no-hip
TMP_PREFIX="$TMP_ROOT/prefix"
TMP_BIN="$TMP_ROOT/bin"
mkdir -p "$TMP_PREFIX/share/cinder/ui/assets"
printf '/* stale bundle */\n' > "$TMP_PREFIX/share/cinder/ui/assets/stale-old-bundle.js"
echo "  [4/9] staging into temp prefix via scripts/install-prefix.sh --stage-existing"
bash "$ROOT/scripts/install-prefix.sh" \
  --prefix "$TMP_PREFIX" \
  --bin-dir "$TMP_BIN" \
  --stage-existing \
  --no-hip \
  --version "0.1.0-test"

[[ -x "$TMP_PREFIX/bin/cinder" ]] || fail "missing staged bin/cinder"
[[ -x "$TMP_PREFIX/libexec/cinder/cinder-infer" ]] || fail "missing staged libexec/cinder/cinder-infer"
[[ -x "$TMP_PREFIX/libexec/cinder/cinder-serve" ]] || fail "missing staged libexec/cinder/cinder-serve"
[[ -x "$TMP_PREFIX/libexec/cinder/cinder-tui" ]] || fail "missing staged libexec/cinder/cinder-tui"
[[ -x "$TMP_PREFIX/libexec/cinder/cinder_dock_agent.py" ]] || fail "missing staged libexec/cinder/cinder_dock_agent.py"
[[ ! -e "$TMP_PREFIX/libexec/cinder/cinderd" ]] || fail "unexpected cinderd in staged prefix"
[[ ! -e "$TMP_PREFIX/libexec/cinder/cinder-stat" ]] || fail "unexpected cinder-stat in staged prefix"
[[ ! -e "$TMP_PREFIX/lib/libcinder_metal.dylib" ]] || fail "unexpected libcinder_metal.dylib in staged prefix"
[[ -f "$TMP_PREFIX/share/cinder/VERSION" ]] || fail "missing staged share/cinder/VERSION"
[[ -f "$TMP_PREFIX/share/cinder/install.json" ]] || fail "missing staged share/cinder/install.json"
[[ -f "$TMP_PREFIX/share/cinder/metal_ops.metallib" ]] || fail "missing staged share/cinder/metal_ops.metallib"
[[ -f "$TMP_PREFIX/share/cinder/metal4_ops.metallib" ]] || fail "missing staged share/cinder/metal4_ops.metallib"
[[ -s "$TMP_PREFIX/share/cinder/ui/index.html" ]] || fail "missing staged share/cinder/ui/index.html"
[[ -s "$TMP_PREFIX/share/cinder/ui/index.html.gz" ]] || fail "missing staged share/cinder/ui/index.html.gz"
[[ ! -e "$TMP_PREFIX/share/cinder/ui/assets/stale-old-bundle.js" ]] || fail "install-prefix.sh failed to prune stale Web UI asset"
find "$TMP_PREFIX/share/cinder/ui/assets" -maxdepth 1 -name '*.js.gz' -size +0c | grep -q . || fail "missing staged pre-gzipped JS asset under share/cinder/ui/assets"
for lic in LICENSE THIRD_PARTY_LICENSES.md NCSA-ROCm-Device-Libs.txt Apache-2.0.txt NOTICE-FITQ.txt; do
  [[ -s "$TMP_PREFIX/share/cinder/licenses/$lic" ]] || fail "missing staged license: $lic"
done
[[ ! -e "$TMP_PREFIX/share/cinder/licenses/GPL-2.0-only.txt" ]] || fail "unexpected GPL-2.0-only.txt in staged prefix"
[[ -L "$TMP_BIN/cinder" ]] || fail "missing bin-dir symlink: $TMP_BIN/cinder"

# Check Mach-O otool -L and LC_RPATH entries on staged binaries
for bin in \
  "$TMP_PREFIX/bin/cinder" \
  "$TMP_PREFIX/libexec/cinder/cinder-infer" \
  "$TMP_PREFIX/libexec/cinder/cinder-serve" \
  "$TMP_PREFIX/libexec/cinder/cinder-tui"; do
  bad="$(otool -L "$bin" | awk 'NR > 1 { print $1 }' | grep -v -E '^(/usr/lib/|/System/|@rpath/|@loader_path/|@executable_path/)' || true)"
  [[ -z "$bad" ]] || fail "non-relocatable otool -L in $bin: $bad"
done
for engine_bin in "$TMP_PREFIX/libexec/cinder/cinder-infer" "$TMP_PREFIX/libexec/cinder/cinder-serve"; do
  otool -L "$engine_bin" | grep -q '@rpath/libmacrdna_metal.dylib' || fail "$engine_bin missing @rpath/libmacrdna_metal.dylib"
  rpaths="$(otool -l "$engine_bin" | awk '/cmd LC_RPATH/{f=1} f && $1=="path"{print $2; f=0}')"
  grep -qxF '@loader_path/../../lib' <<<"$rpaths" || fail "$engine_bin missing @loader_path/../../lib rpath"
  grep -qxF '/opt/homebrew/opt/macrdna/libexec/lib' <<<"$rpaths" || fail "$engine_bin missing Homebrew macrdna rpath"
  grep -qxF '/opt/macrdna/lib' <<<"$rpaths" || fail "$engine_bin missing /opt/macrdna/lib rpath"
done

# 5. Invoke staged binaries directly and via symlink from /tmp
echo "  [5/9] invoking staged cinder, cinder-infer, and cinder-serve from /tmp"
ver_out="$(cd /tmp && "$TMP_PREFIX/bin/cinder" --version)"
grep -q "0.1.0-test" <<<"$ver_out" || fail "cinder --version output unexpected: $ver_out"

ver_json="$(cd /tmp && "$TMP_BIN/cinder" version --json)"
python3 - "$ver_json" "$TMP_PREFIX" <<'PYEOF'
import json, os, sys
doc = json.loads(sys.argv[1])
expected_root = os.path.realpath(sys.argv[2])
assert doc["version"] == "0.1.0-test", doc
assert doc["layout"] == "installed", doc
assert os.path.realpath(doc["root"]) == expected_root, doc
PYEOF

(cd /tmp && "$TMP_PREFIX/libexec/cinder/cinder-infer" --help >/dev/null) || fail "staged cinder-infer --help failed from /tmp"
(cd /tmp && "$TMP_PREFIX/libexec/cinder/cinder-serve" --help >/dev/null) || fail "staged cinder-serve --help failed from /tmp"
top_help_out="$(cd /tmp && "$TMP_PREFIX/bin/cinder" top --help)"
grep -qF "USAGE:" <<<"$top_help_out" || fail "staged cinder top --help missing USAGE: header"
grep -qF "cinder top [OPTIONS]" <<<"$top_help_out" || fail "staged cinder top --help missing usage line"
(cd /tmp && "$TMP_PREFIX/bin/cinder" top --once --hardware-only >/dev/null) || fail "staged cinder top --once --hardware-only failed from /tmp"

# 6. Verify release archive generation (--dist-dir --stage-existing)
TMP_DIST="$TMP_ROOT/dist"
TMP_EXTRACT="$TMP_ROOT/extract"
echo "  [6/9] verifying --dist-dir release archive + SHA256SUMS + Homebrew formula"
bash "$ROOT/scripts/install-prefix.sh" \
  --dist-dir "$TMP_DIST" \
  --version "0.1.0-test" \
  --stage-existing \
  --no-hip

ARCHIVE="$TMP_DIST/cinder-0.1.0-test-macos-arm64.tar.gz"
[[ -f "$ARCHIVE" ]] || fail "missing dist archive: $ARCHIVE"
[[ -f "${ARCHIVE}.sha256" ]] || fail "missing dist .sha256"
[[ -f "$TMP_DIST/SHA256SUMS" ]] || fail "missing dist SHA256SUMS"

(cd "$TMP_DIST" && shasum -a 256 -c SHA256SUMS >/dev/null) || fail "SHA256SUMS check failed"
(cd "$TMP_DIST" && shasum -a 256 -c "$(basename "${ARCHIVE}.sha256")" >/dev/null) || fail ".sha256 check failed"

mkdir -p "$TMP_EXTRACT"
tar -xzf "$ARCHIVE" -C "$TMP_EXTRACT"
EXTRACTED_ROOT="$TMP_EXTRACT/cinder-0.1.0-test-macos-arm64"
[[ -x "$EXTRACTED_ROOT/bin/cinder" ]] || fail "extracted archive missing bin/cinder"
[[ ! -e "$EXTRACTED_ROOT/lib/libmacrdna_metal.dylib" ]] || fail "dist archive must not bundle libmacrdna_metal.dylib symlink"
[[ -s "$EXTRACTED_ROOT/share/cinder/ui/index.html" ]] || fail "extracted archive missing share/cinder/ui/index.html"
[[ -s "$EXTRACTED_ROOT/share/cinder/ui/index.html.gz" ]] || fail "extracted archive missing share/cinder/ui/index.html.gz"
find "$EXTRACTED_ROOT/share/cinder/ui/assets" -maxdepth 1 -name '*.js.gz' -size +0c | grep -q . || fail "extracted archive missing pre-gzipped JS asset under share/cinder/ui/assets"
for lic in LICENSE THIRD_PARTY_LICENSES.md NCSA-ROCm-Device-Libs.txt Apache-2.0.txt NOTICE-FITQ.txt; do
  [[ -s "$EXTRACTED_ROOT/share/cinder/licenses/$lic" ]] || fail "extracted archive missing license: $lic"
done
python3 - "$EXTRACTED_ROOT/share/cinder/install.json" <<'PYEOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    doc = json.load(fh)
assert "source_root" not in doc, f"dist install.json must omit source_root: {doc}"
assert doc["version"] == "0.1.0-test", doc
assert "core" in doc.get("runtimes", {}), doc
core_files = doc["runtimes"]["core"].get("files", [])
assert "share/cinder/ui/index.html" in core_files, f"install.json missing Web UI index.html: {core_files}"
assert "share/cinder/ui/index.html.gz" in core_files, f"install.json missing Web UI index.html.gz: {core_files}"
PYEOF

dist_ver_json="$(cd /tmp && "$EXTRACTED_ROOT/bin/cinder" version --json)"
grep -q '"layout":"installed"' <<<"$dist_ver_json" || fail "extracted archive cinder version --json failed: $dist_ver_json"

DIST_SHA256="$(awk '{print $1}' "${ARCHIVE}.sha256")"
DIST_SHA256_UPPER="$(printf '%s' "$DIST_SHA256" | tr '[:lower:]' '[:upper:]')"
RENDERED_FORMULA="$TMP_ROOT/Formula/cinder.rb"

bash "$ROOT/scripts/render-homebrew-formula.sh" \
  --version "0.1.0-test" \
  --sha256 "$DIST_SHA256_UPPER" \
  --template "$ROOT/packaging/homebrew/cinder.rb.in" \
  --output "$RENDERED_FORMULA"

[[ -f "$RENDERED_FORMULA" ]] || fail "rendered Homebrew formula missing"
if grep -qE '@[A-Z0-9_]+@' "$RENDERED_FORMULA"; then
  fail "rendered Homebrew formula still contains @...@ placeholders"
fi
grep -q 'version "0.1.0-test"' "$RENDERED_FORMULA" || fail "rendered formula missing version"
grep -q 'releases/download/v0.1.0-test/cinder-0.1.0-test-macos-arm64.tar.gz' "$RENDERED_FORMULA" || fail "rendered formula missing expected release url"
grep -q "sha256 \"${DIST_SHA256}\"" "$RENDERED_FORMULA" || fail "rendered formula missing lowercase sha256"
grep -q 'depends_on macos: :sequoia' "$RENDERED_FORMULA" || fail "rendered formula missing depends_on macos: :sequoia"
grep -q 'depends_on "trozzelle/tap/macrdna"' "$RENDERED_FORMULA" || fail "rendered formula missing macrdna dependency"
grep -q 'preserve_rpath' "$RENDERED_FORMULA" || fail "rendered formula missing preserve_rpath"
grep -q 'license "MIT"' "$RENDERED_FORMULA" || fail "rendered formula missing MIT license"
grep -q 'cinder doctor --help' "$RENDERED_FORMULA" || fail "rendered formula missing cinder doctor --help smoke test"
grep -q 'cinder-infer --help' "$RENDERED_FORMULA" || fail "rendered formula missing cinder-infer --help smoke test"
grep -q 'cinder-serve --help' "$RENDERED_FORMULA" || fail "rendered formula missing cinder-serve --help smoke test"
grep -qF 'assert_match "USAGE:", shell_output("#{bin}/cinder top --help")' "$RENDERED_FORMULA" || fail "rendered formula missing cinder top --help smoke test"

if command -v ruby >/dev/null 2>&1; then
  ruby -c "$RENDERED_FORMULA" >/dev/null || fail "rendered formula failed ruby -c"
fi

# 7. Release binary installer (scripts/install-release.sh) offline tests
echo "  [7/9] testing scripts/install-release.sh (rendered, relative prefix, protected dirs, zsh, tamper)"
sh -n "$ROOT/scripts/install-release.sh" || fail "POSIX sh syntax error in scripts/install-release.sh"
RENDERED_INSTALL="$TMP_ROOT/install-rendered.sh"
sed -e "s|@VERSION@|0.1.0-test|g" -e "s|@GITHUB_REPO@|trozzelle/cinder|g" \
  "$ROOT/scripts/install-release.sh" > "$RENDERED_INSTALL"

rel_dry="$(CINDER_RELEASE_BASE_URL="file://$TMP_DIST" sh "$RENDERED_INSTALL" --dry-run)"
grep -q "cinder-0.1.0-test-macos-arm64.tar.gz" <<<"$rel_dry" || fail "install-release.sh --dry-run missing archive name"

mkdir -p "$TMP_ROOT/rel_cwd" "$TMP_ROOT/dummy_dir"
REL_BIN="$TMP_ROOT/rel_bin"
mkdir -p "$REL_BIN"
ln -s "$TMP_ROOT/dummy_dir" "$REL_BIN/cinder"
(cd "$TMP_ROOT/rel_cwd" && \
  CINDER_RELEASE_BASE_URL="file://$TMP_DIST" \
  sh "$RENDERED_INSTALL" --no-deps --prefix "./rel_prefix" --bin-dir "$REL_BIN" >/dev/null)
REL_PREFIX="$TMP_ROOT/rel_cwd/rel_prefix"
[[ -L "$REL_BIN/cinder" ]] || fail "install-release.sh did not create symlink"
[[ "$(readlink "$REL_BIN/cinder")" == /* ]] || fail "relative --prefix produced non-absolute symlink target"
[[ ! -e "$TMP_ROOT/dummy_dir/cinder" ]] || fail "ln -sfn followed existing directory symlink"
rel_ver="$(cd /tmp && "$REL_BIN/cinder" --version)"
grep -q "0.1.0-test" <<<"$rel_ver" || fail "installed release binary --version mismatch: $rel_ver"
rel_json="$(cd /tmp && "$REL_BIN/cinder" version --json)"
grep -q '"build_id"' <<<"$rel_json" || fail "installed release binary version --json missing build_id: $rel_json"
(cd /tmp && "$REL_PREFIX/libexec/cinder/cinder-infer" --help >/dev/null) || fail "release-installed cinder-infer --help failed"
(cd /tmp && "$REL_PREFIX/libexec/cinder/cinder-serve" --help >/dev/null) || fail "release-installed cinder-serve --help failed"
rel_top_help="$(cd /tmp && "$REL_BIN/cinder" top --help)"
grep -qF "USAGE:" <<<"$rel_top_help" || fail "release-installed cinder top --help missing USAGE: header"
grep -qF "cinder top [OPTIONS]" <<<"$rel_top_help" || fail "release-installed cinder top --help missing usage line"
CINDER_RELEASE_BASE_URL="file://$TMP_DIST" \
  sh "$RENDERED_INSTALL" --no-deps --prefix "$REL_PREFIX" --bin-dir "$REL_BIN" >/dev/null
[[ -x "$REL_PREFIX/bin/cinder" ]] || fail "in-place upgrade lost bin/cinder"

DANGLING_PREFIX="$TMP_ROOT/dangling_prefix"
ln -s "$TMP_ROOT/does_not_exist" "$DANGLING_PREFIX"
CINDER_RELEASE_BASE_URL="file://$TMP_DIST" \
  sh "$RENDERED_INSTALL" --no-deps --prefix "$DANGLING_PREFIX" --no-symlink >/dev/null
[[ -d "$DANGLING_PREFIX" && ! -L "$DANGLING_PREFIX" && -x "$DANGLING_PREFIX/bin/cinder" ]] ||
  fail "install-release.sh did not replace dangling symlink prefix"

TAMPER_DIST="$TMP_ROOT/tamper_dist"
mkdir -p "$TAMPER_DIST"
cp "$TMP_DIST/SHA256SUMS" "$TAMPER_DIST/SHA256SUMS"
printf 'tampered release archive\n' > "$TAMPER_DIST/cinder-0.1.0-test-macos-arm64.tar.gz"
TAMPER_REL_PREFIX="$TMP_ROOT/tamper_rel_prefix"
REL_TMP_SANDBOX="$TMP_ROOT/rel_tmp_sandbox"
mkdir -p "$REL_TMP_SANDBOX"
if rel_bad_out="$(TMPDIR="$REL_TMP_SANDBOX" CINDER_RELEASE_BASE_URL="file://$TAMPER_DIST" \
    sh "$RENDERED_INSTALL" --no-deps --prefix "$TAMPER_REL_PREFIX" --no-symlink 2>&1)"; then
  fail "install-release.sh should reject tampered archive"
fi
grep -q "SHA-256 mismatch" <<<"$rel_bad_out" || fail "expected SHA-256 mismatch from install-release.sh, got: $rel_bad_out"
[[ ! -e "$TAMPER_REL_PREFIX" ]] || fail "install-release.sh must not create prefix on SHA-256 mismatch"
[[ -z "$(ls -A "$REL_TMP_SANDBOX")" ]] || fail "install-release.sh leaked temp dir on SHA-256 mismatch"

if sh "$ROOT/scripts/install-release.sh" --version "../bad" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh should reject invalid version"
fi
if CINDER_REPO="../evil" sh "$ROOT/scripts/install-release.sh" --version "0.1.0" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh should reject invalid CINDER_REPO"
fi

# Protected system / HOME / symlink / case-insensitive / source-checkout / non-Cinder refusal
for bad_pfx in "/tmp" "/TMP" "/opt" "$HOME" "$HOME/.local"; do
  if CINDER_RELEASE_BASE_URL="file://$TMP_DIST" sh "$RENDERED_INSTALL" --no-deps --prefix "$bad_pfx" --dry-run >/dev/null 2>&1; then
    fail "install-release.sh must refuse protected prefix: $bad_pfx"
  fi
done

SYMLINK_TO_TMP="$TMP_ROOT/link_to_tmp"
ln -s /tmp "$SYMLINK_TO_TMP"
if CINDER_RELEASE_BASE_URL="file://$TMP_DIST" sh "$RENDERED_INSTALL" --no-deps --prefix "$SYMLINK_TO_TMP" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh must refuse symlink pointing to protected directory"
fi

FAKE_SRC_CHECKOUT="$TMP_ROOT/fake_checkout"
mkdir -p "$FAKE_SRC_CHECKOUT/src/server"
: > "$FAKE_SRC_CHECKOUT/CMakeLists.txt"
: > "$FAKE_SRC_CHECKOUT/src/server/server.cpp"
if CINDER_RELEASE_BASE_URL="file://$TMP_DIST" sh "$RENDERED_INSTALL" --no-deps --prefix "$FAKE_SRC_CHECKOUT" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh must refuse source checkout prefix"
fi

NON_CINDER_DIR="$TMP_ROOT/non_cinder_dir"
mkdir -p "$NON_CINDER_DIR"
printf 'keep me\n' > "$NON_CINDER_DIR/user.txt"
if CINDER_RELEASE_BASE_URL="file://$TMP_DIST" sh "$RENDERED_INSTALL" --no-deps --prefix "$NON_CINDER_DIR" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh must refuse non-empty non-Cinder directory"
fi

if command -v zsh >/dev/null 2>&1; then
  ZSH_PREFIX="$TMP_ROOT/zsh_prefix"
  CINDER_RELEASE_BASE_URL="file://$TMP_DIST" \
    zsh "$RENDERED_INSTALL" --no-deps --prefix "$ZSH_PREFIX" --no-symlink >/dev/null
  [[ -x "$ZSH_PREFIX/bin/cinder" ]] || fail "zsh install-release.sh failed to install bin/cinder"
fi

# 8. Release signing & notarization helper (scripts/sign-release.sh) offline tests
echo "  [8/9] testing scripts/sign-release.sh (team-id, entitlements, notarytool JSON, checksums)"
bash -n "$ROOT/scripts/sign-release.sh" || fail "bash syntax error in scripts/sign-release.sh"
plutil -lint "$ROOT/packaging/macos/entitlements.plist" >/dev/null ||
  fail "packaging/macos/entitlements.plist failed plutil -lint"
SIGN_VERIFY_DIR="$TMP_ROOT/sign_verify"
mkdir -p "$SIGN_VERIFY_DIR"
tar -xzf "$TMP_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" -C "$SIGN_VERIFY_DIR"
bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_VERIFY_DIR/cinder-0.1.0-test-macos-arm64" >/dev/null
if bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_VERIFY_DIR/cinder-0.1.0-test-macos-arm64" --require-developer-id >/dev/null 2>&1; then
  fail "sign-release.sh --require-developer-id must reject ad-hoc signed Mach-Os"
fi
if bash "$ROOT/scripts/sign-release.sh" --dir "$SIGN_VERIFY_DIR/cinder-0.1.0-test-macos-arm64" --identity "-" >/dev/null 2>&1; then
  fail "sign-release.sh must reject ad-hoc '-' signing identity"
fi

SIGN_STUB_DIR="$TMP_ROOT/sign_stubs"
mkdir -p "$SIGN_STUB_DIR"
CODESIGN_LOG="$SIGN_STUB_DIR/codesign.log"
XCRUN_LOG="$SIGN_STUB_DIR/xcrun.log"

cat > "$SIGN_STUB_DIR/fake-codesign" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_CODESIGN_LOG"
want_entitlements=0
for a in "$@"; do
  if [[ "$a" == "--entitlements" ]]; then
    want_entitlements=1
  fi
done
for a in "$@"; do
  if [[ "$a" == "-d" && "$want_entitlements" -eq 1 ]]; then
    if [[ -n "${FAKE_ENTITLEMENTS_XML:-}" ]]; then
      printf '%s\n' "$FAKE_ENTITLEMENTS_XML"
    else
      cat <<'ENTEOF'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict><key>com.apple.security.cs.disable-library-validation</key><true/></dict></plist>
ENTEOF
    fi
    exit 0
  fi
  if [[ "$a" == "-dvv" ]]; then
    cat >&2 <<'DVEOF'
Executable=/tmp/fake
CodeDirectory v=20500 size=100 flags=0x10000(runtime) hashes=1+2 location=embedded
Authority=Developer ID Application: Test Signer (TEAM123456)
TeamIdentifier=TEAM123456
Timestamp=Dec 6, 2026 at 12:00:00 PM
DVEOF
  fi
done
exit 0
STUBEOF
chmod +x "$SIGN_STUB_DIR/fake-codesign"

cat > "$SIGN_STUB_DIR/fake-xcrun" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_XCRUN_LOG"
if [[ "$1" == "notarytool" && "$2" == "submit" ]]; then
  if [[ -n "${FAKE_NOTARY_RAW_OUTPUT:-}" ]]; then
    printf '%s\n' "$FAKE_NOTARY_RAW_OUTPUT"
    exit "${FAKE_NOTARY_EXIT:-1}"
  fi
  status="${FAKE_NOTARY_STATUS:-Accepted}"
  printf '{"id":"sub-test-123","status":"%s","message":"mock result"}\n' "$status"
  [[ "$status" == "Accepted" ]] && exit 0
  exit "${FAKE_NOTARY_EXIT:-1}"
fi
if [[ "$1" == "notarytool" && "$2" == "log" ]]; then
  printf '{"issues":[{"severity":"Error","message":"mock rejection"}]}\n'
  exit 0
fi
exit 1
STUBEOF
chmod +x "$SIGN_STUB_DIR/fake-xcrun"

SIGN_DIST="$TMP_ROOT/sign_dist"
mkdir -p "$SIGN_DIST"
cp "$TMP_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" "$SIGN_DIST/"
cp "$TMP_DIST/cinder-0.1.0-test-macos-arm64.tar.gz.sha256" "$SIGN_DIST/"
cp "$TMP_DIST/SHA256SUMS" "$SIGN_DIST/"
FAKE_KEY="$SIGN_STUB_DIR/AuthKey.p8"
printf 'fake-key\n' > "$FAKE_KEY"
SIGN_TMP_SANDBOX="$TMP_ROOT/sign_tmp_sandbox"
mkdir -p "$SIGN_TMP_SANDBOX"

TMPDIR="$SIGN_TMP_SANDBOX" \
  CINDER_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
  CINDER_XCRUN_BIN="$SIGN_STUB_DIR/fake-xcrun" \
  FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
  FAKE_XCRUN_LOG="$XCRUN_LOG" \
  bash "$ROOT/scripts/sign-release.sh" \
    --archive "$SIGN_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" \
    --identity "Developer ID Application: Test Signer (TEAM123456)" \
    --team-id "TEAM123456" \
    --notarize \
    --notary-key "$FAKE_KEY" \
    --notary-key-id "TESTKEY123" >/dev/null
[[ -z "$(ls -A "$SIGN_TMP_SANDBOX")" ]] || fail "sign-release.sh leaked temp dir after success"
(cd "$SIGN_DIST" && shasum -a 256 -c SHA256SUMS >/dev/null && shasum -a 256 -c cinder-0.1.0-test-macos-arm64.tar.gz.sha256 >/dev/null)

python3 - "$CODESIGN_LOG" "$XCRUN_LOG" <<'PYEOF'
import sys
cs_lines = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
sign_lines = [l for l in cs_lines if "--force --options runtime --timestamp --sign" in l]
assert len(sign_lines) == 4, f"expected 4 executable sign calls (cinder, cinder-infer, cinder-serve, cinder-tui), got: {sign_lines}"
for l in sign_lines:
    assert "--entitlements" in l, f"executable missing --entitlements: {l}"
    assert ".metallib" not in l, f"metallib must not be codesigned: {l}"
    assert "/share/cinder/ui/" not in l, f"Web UI assets must not be codesigned: {l}"
xc_lines = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
assert len(xc_lines) == 1 and "notarytool submit" in xc_lines[0], f"unexpected xcrun calls: {xc_lines}"
assert "--key-id TESTKEY123" in xc_lines[0] and "--issuer" not in xc_lines[0], f"unexpected notary args: {xc_lines[0]}"
PYEOF

: > "$XCRUN_LOG"
if TMPDIR="$SIGN_TMP_SANDBOX" \
    CINDER_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
    CINDER_XCRUN_BIN="$SIGN_STUB_DIR/fake-xcrun" \
    FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
    FAKE_XCRUN_LOG="$XCRUN_LOG" \
    FAKE_NOTARY_STATUS="Invalid" \
    bash "$ROOT/scripts/sign-release.sh" \
      --archive "$SIGN_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" \
      --identity "Developer ID Application: Test Signer (TEAM123456)" \
      --notarize \
      --notary-key "$FAKE_KEY" \
      --notary-key-id "TESTKEY123" \
      --notary-issuer "00000000-0000-0000-0000-000000000000" >/dev/null 2>&1; then
  fail "sign-release.sh must fail when notarytool reports status=Invalid"
fi
grep -q "notarytool log sub-test-123" "$XCRUN_LOG" || fail "sign-release.sh did not fetch notarytool log on Invalid status"
grep -q -- "--issuer 00000000-0000-0000-0000-000000000000" "$XCRUN_LOG" || fail "sign-release.sh did not forward --notary-issuer"
[[ -z "$(ls -A "$SIGN_TMP_SANDBOX")" ]] || fail "sign-release.sh leaked temp dir after Invalid notarization"

: > "$XCRUN_LOG"
FAKE_KEYCHAIN="$SIGN_STUB_DIR/fake.keychain-db"
: > "$FAKE_KEYCHAIN"
raw_err_out="$TMP_ROOT/notary_raw_err.log"
if TMPDIR="$SIGN_TMP_SANDBOX" \
    CINDER_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
    CINDER_XCRUN_BIN="$SIGN_STUB_DIR/fake-xcrun" \
    FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
    FAKE_XCRUN_LOG="$XCRUN_LOG" \
    FAKE_NOTARY_RAW_OUTPUT="Error: HTTP 401 unauthorized" \
    bash "$ROOT/scripts/sign-release.sh" \
      --archive "$SIGN_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" \
      --identity "Developer ID Application: Test Signer (TEAM123456)" \
      --notarize \
      --notary-profile "cinder-notary" \
      --keychain "$FAKE_KEYCHAIN" >"$raw_err_out" 2>&1; then
  fail "sign-release.sh must fail when notarytool returns non-JSON error"
fi
grep -q "status=parse_error, id=unknown): Error: HTTP 401 unauthorized" "$raw_err_out" || \
  fail "sign-release.sh did not report parse_error cleanly on non-JSON notarytool output"
! grep -q "Traceback" "$raw_err_out" || fail "sign-release.sh leaked a Python traceback on non-JSON notarytool output"
! grep -q "notarytool log" "$XCRUN_LOG" || fail "sign-release.sh unexpectedly called notarytool log without submission id"
grep -q -- "--keychain-profile cinder-notary --keychain $FAKE_KEYCHAIN" "$XCRUN_LOG" || \
  fail "sign-release.sh did not forward --keychain with --notary-profile"
[[ -z "$(ls -A "$SIGN_TMP_SANDBOX")" ]] || fail "sign-release.sh leaked temp dir after non-JSON notarization failure"

# Verify --team-id mismatch and forbidden entitlement rejections
if CINDER_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
    FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
    bash "$ROOT/scripts/sign-release.sh" \
      --verify-dir "$SIGN_VERIFY_DIR/cinder-0.1.0-test-macos-arm64" \
      --require-developer-id \
      --team-id "WRONG12345" >/dev/null 2>&1; then
  fail "sign-release.sh must reject mismatched --team-id"
fi
if CINDER_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
    FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
    FAKE_ENTITLEMENTS_XML="<plist><dict><key>com.apple.security.get-task-allow</key><true/></dict></plist>" \
    bash "$ROOT/scripts/sign-release.sh" \
      --verify-dir "$SIGN_VERIFY_DIR/cinder-0.1.0-test-macos-arm64" >/dev/null 2>&1; then
  fail "sign-release.sh must reject get-task-allow entitlement"
fi
if CINDER_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
    FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
    FAKE_ENTITLEMENTS_XML="<plist><dict><key>com.apple.security.cs.allow-jit</key><true/></dict></plist>" \
    bash "$ROOT/scripts/sign-release.sh" \
      --verify-dir "$SIGN_VERIFY_DIR/cinder-0.1.0-test-macos-arm64" >/dev/null 2>&1; then
  fail "sign-release.sh must reject unexpected com.apple.security.cs.* entitlement"
fi

# 9. macOS .pkg installer builder (scripts/build-pkg.sh) offline tests
echo "  [9/9] testing scripts/build-pkg.sh (unsigned .pkg payload + mock signed/notarized)"
bash -n "$ROOT/scripts/build-pkg.sh" || fail "bash syntax error in scripts/build-pkg.sh"

if bash "$ROOT/scripts/build-pkg.sh" \
    --archive "$TMP_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" \
    --version "0.1.0-test" \
    --output "$TMP_ROOT/bad.pkg" \
    --sign-identity "-" >/dev/null 2>&1; then
  fail "build-pkg.sh must reject ad-hoc '-' signing identity"
fi

PKG_OUT="$TMP_ROOT/pkg_out/cinder-0.1.0-test-macos-arm64.pkg"
bash "$ROOT/scripts/build-pkg.sh" \
  --archive "$TMP_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" \
  --version "0.1.0-test" \
  --output "$PKG_OUT" >/dev/null
[[ -f "$PKG_OUT" && -f "${PKG_OUT}.sha256" ]] || fail "build-pkg.sh did not produce .pkg and .sha256"
(cd "$(dirname "$PKG_OUT")" && shasum -a 256 -c "$(basename "${PKG_OUT}.sha256")" >/dev/null)

PKG_EXPAND="$TMP_ROOT/pkg_expand"
pkgutil --expand-full "$PKG_OUT" "$PKG_EXPAND"
grep -q 'hostArchitectures="arm64"' "$PKG_EXPAND/Distribution" || fail ".pkg Distribution missing arm64"
grep -q 'min="15.0"' "$PKG_EXPAND/Distribution" || fail ".pkg Distribution missing min=15.0"
PKG_PAYLOAD="$PKG_EXPAND/cinder-core-0.1.0-test.pkg/Payload"
[[ -x "$PKG_PAYLOAD/opt/cinder/bin/cinder" ]] || fail ".pkg payload missing /opt/cinder/bin/cinder"
[[ -x "$PKG_PAYLOAD/opt/cinder/libexec/cinder/cinder-infer" ]] || fail ".pkg payload missing cinder-infer"
[[ -x "$PKG_PAYLOAD/opt/cinder/libexec/cinder/cinder-serve" ]] || fail ".pkg payload missing cinder-serve"
[[ -s "$PKG_PAYLOAD/opt/cinder/share/cinder/ui/index.html" ]] || fail ".pkg payload missing share/cinder/ui/index.html"
[[ -s "$PKG_PAYLOAD/opt/cinder/share/cinder/ui/index.html.gz" ]] || fail ".pkg payload missing share/cinder/ui/index.html.gz"
[[ -x "$PKG_PAYLOAD/opt/cinder/libexec/cinder/cinder-tui" ]] || fail ".pkg payload missing cinder-tui"
[[ "$(cat "$PKG_PAYLOAD/etc/paths.d/cinder")" == "/opt/cinder/bin" ]] || fail ".pkg payload /etc/paths.d/cinder mismatch"

# Mock signed + notarized + stapled .pkg flow
PKG_STUB_DIR="$TMP_ROOT/pkg_stubs"
mkdir -p "$PKG_STUB_DIR"
PKG_MOCK_LOG="$PKG_STUB_DIR/pkg.log"
: > "$PKG_MOCK_LOG"
cat > "$PKG_STUB_DIR/fake-pkgbuild" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'pkgbuild %s\n' "$*" >> "$FAKE_PKG_LOG"
out="${@: -1}"
printf 'mock-component-pkg\n' > "$out"
STUBEOF
cat > "$PKG_STUB_DIR/fake-productbuild" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'productbuild %s\n' "$*" >> "$FAKE_PKG_LOG"
out="${@: -1}"
printf 'mock-product-pkg\n' > "$out"
STUBEOF
cat > "$PKG_STUB_DIR/fake-pkgutil" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'pkgutil %s\n' "$*" >> "$FAKE_PKG_LOG"
STUBEOF
cat > "$PKG_STUB_DIR/fake-xcrun" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'xcrun %s\n' "$*" >> "$FAKE_PKG_LOG"
if [[ "$1" == "notarytool" && "$2" == "submit" ]]; then
  printf '{"id":"pkg-sub-123","status":"Accepted","message":"ok"}\n'
  exit 0
fi
if [[ "$1" == "stapler" && ( "$2" == "staple" || "$2" == "validate" ) ]]; then
  exit 0
fi
exit 1
STUBEOF
chmod +x "$PKG_STUB_DIR"/fake-*

MOCK_PKG_OUT="$TMP_ROOT/pkg_mock_out/cinder-0.1.0-test-macos-arm64.pkg"
CINDER_PKGBUILD_BIN="$PKG_STUB_DIR/fake-pkgbuild" \
  CINDER_PRODUCTBUILD_BIN="$PKG_STUB_DIR/fake-productbuild" \
  CINDER_PKGUTIL_BIN="$PKG_STUB_DIR/fake-pkgutil" \
  CINDER_XCRUN_BIN="$PKG_STUB_DIR/fake-xcrun" \
  FAKE_PKG_LOG="$PKG_MOCK_LOG" \
  bash "$ROOT/scripts/build-pkg.sh" \
    --archive "$TMP_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" \
    --version "0.1.0-test" \
    --output "$MOCK_PKG_OUT" \
    --sign-identity "Developer ID Installer: Test Signer (TEAM123456)" \
    --keychain "$FAKE_KEYCHAIN" \
    --notarize \
    --notary-key "$FAKE_KEY" \
    --notary-key-id "TESTKEY123" >/dev/null

grep -q 'productbuild .*--sign Developer ID Installer: Test Signer (TEAM123456) --timestamp --keychain' "$PKG_MOCK_LOG" ||
  fail "build-pkg.sh did not pass signing/keychain flags to productbuild"
grep -q 'pkgutil --check-signature' "$PKG_MOCK_LOG" || fail "build-pkg.sh did not verify package signature"
grep -q 'xcrun notarytool submit' "$PKG_MOCK_LOG" || fail "build-pkg.sh did not submit .pkg to notarytool"
grep -q 'xcrun stapler staple' "$PKG_MOCK_LOG" || fail "build-pkg.sh did not staple notarization ticket"
grep -q 'xcrun stapler validate' "$PKG_MOCK_LOG" || fail "build-pkg.sh did not validate stapled ticket"

echo "=== ALL test_cinder_install.sh PASSED ==="
