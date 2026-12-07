#!/usr/bin/env bash
#
# tests/test_cinder_install.sh — offline verification of ./install.sh --dry-run,
# scripts/install-prefix.sh relocatable prefix staging, otool -L verification,
# symlink invocation from /tmp, and clean release archive (--dist-dir) output.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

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
echo "  [1/11] testing ./install.sh --dry-run (default)"
dry_default="$(bash "$ROOT/install.sh" --dry-run)"
grep -q "TinyGPU.app" <<<"$dry_default" || fail "default dry-run missing TinyGPU.app"
grep -q "llvm@22" <<<"$dry_default" || fail "default dry-run missing llvm@22"
grep -q "install-prefix.sh" <<<"$dry_default" || fail "default dry-run missing install-prefix.sh"
grep -q "Pinned SHA-256: 0c47285e2232643210555cf30ce08289b9e55da261c300e0c82e8448a359a21f" <<<"$dry_default" ||
  fail "default dry-run missing pinned TinyGPU.zip SHA-256"

# 2. ./install.sh --dry-run --extra radv,llama-vulkan
echo "  [2/11] testing ./install.sh --dry-run --extra radv,llama-vulkan"
dry_extra="$(bash "$ROOT/install.sh" --dry-run --extra radv,llama-vulkan)"
grep -q "radv" <<<"$dry_extra" || fail "extra dry-run missing radv"
grep -q "llama-vulkan" <<<"$dry_extra" || fail "extra dry-run missing llama-vulkan"
grep -q "meson" <<<"$dry_extra" || fail "extra dry-run missing meson"
grep -q "shaderc" <<<"$dry_extra" || fail "extra dry-run missing shaderc"

# 3. Build fast offline core artifacts needed for staging check
echo "  [3/11] building cli, cinder-stat, and libcinder_metal.dylib"
make -C "$ROOT" -s cli cinder-stat metal

# The metallibs are optional (built only when the toolchain supports them); make sure
# each exists so staging of share/cinder/{metal_ops,metal4_ops}.metallib is always exercised.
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
echo "  [4/11] staging into temp prefix via scripts/install-prefix.sh --stage-existing"
bash "$ROOT/scripts/install-prefix.sh" \
  --prefix "$TMP_PREFIX" \
  --bin-dir "$TMP_BIN" \
  --stage-existing \
  --no-hip \
  --version "0.1.0-test"

[[ -x "$TMP_PREFIX/bin/cinder" ]] || fail "missing staged bin/cinder"
[[ -x "$TMP_PREFIX/libexec/cinder/cinder-stat" ]] || fail "missing staged libexec/cinder/cinder-stat"
[[ -f "$TMP_PREFIX/lib/libcinder_metal.dylib" ]] || fail "missing staged lib/libcinder_metal.dylib"
[[ -f "$TMP_PREFIX/share/cinder/VERSION" ]] || fail "missing staged share/cinder/VERSION"
[[ -f "$TMP_PREFIX/share/cinder/install.json" ]] || fail "missing staged share/cinder/install.json"
[[ -f "$TMP_PREFIX/share/cinder/metal_ops.metallib" ]] || fail "missing staged share/cinder/metal_ops.metallib"
[[ -f "$TMP_PREFIX/share/cinder/metal4_ops.metallib" ]] || fail "missing staged share/cinder/metal4_ops.metallib"
for lic in LICENSE THIRD_PARTY_LICENSES.md GPL-2.0-only.txt Apache-2.0-WITH-LLVM-exception.txt NCSA-ROCm-Device-Libs.txt mac_linuxgpu-LICENSE.txt LICENSE.amdgpu.txt; do
  [[ -s "$TMP_PREFIX/share/cinder/licenses/$lic" ]] || fail "missing staged license: $lic"
done
if [[ -d "$ROOT/third_party/mac_linuxgpu/build/firmware/amdgpu" ]]; then
  [[ -s "$TMP_PREFIX/share/cinder/firmware/amdgpu/LICENSE.amdgpu" ]] || fail "missing staged firmware LICENSE.amdgpu"
  [[ -s "$TMP_PREFIX/share/cinder/firmware/amdgpu/WHENCE" ]] || fail "missing staged firmware WHENCE"
  find "$TMP_PREFIX/share/cinder/firmware/amdgpu" -type f -name '*.bin' | grep -q '.' || fail "missing staged firmware .bin files"
fi
python3 - "$TMP_PREFIX/share/cinder/install.json" <<'PYEOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    doc = json.load(fh)
files = doc["runtimes"]["core"]["files"]
assert "share/cinder/metal_ops.metallib" in files, files
assert "share/cinder/metal4_ops.metallib" in files, files
assert "share/cinder/licenses/LICENSE" in files, files
assert "share/cinder/licenses/THIRD_PARTY_LICENSES.md" in files, files
PYEOF
[[ -L "$TMP_BIN/cinder" ]] || fail "missing symlink $TMP_BIN/cinder"

# Verify otool -L relocatability on staged binaries & dylib
for artifact in \
  "$TMP_PREFIX/bin/cinder" \
  "$TMP_PREFIX/libexec/cinder/cinder-stat" \
  "$TMP_PREFIX/lib/libcinder_metal.dylib"; do
  bad="$(otool -L "$artifact" | awk 'NR > 1 { print $1 }' | grep -v -E '^(/usr/lib/|/System/|@rpath/|@loader_path/|@executable_path/)' || true)"
  [[ -z "$bad" ]] || fail "non-relocatable otool -L in $artifact: $bad"
done

# Deployment target must be the explicit floor, not the build host's SDK.
EXPECT_MINOS="${MACOS_MIN_VERSION:-15.0}"
for artifact in "$TMP_PREFIX/bin/cinder" "$TMP_PREFIX/lib/libcinder_metal.dylib"; do
  minos="$(otool -l "$artifact" | awk '/LC_BUILD_VERSION/{f=1} f && $1 == "minos" {print $2; exit}')"
  [[ "$minos" == "$EXPECT_MINOS" ]] || fail "expected minos $EXPECT_MINOS in $artifact, got '${minos:-unset}'"
done

# The staged hipcc shim must find its prefix when invoked through a symlink.
SHIM_PREFIX="$TMP_ROOT/shim_prefix"
SHIM_PATH="$SHIM_PREFIX/share/cinder/rocm-sysroot/opt/rocm-7.0.0/bin/hipcc"
mkdir -p "$(dirname "$SHIM_PATH")" "$SHIM_PREFIX/bin" "$TMP_ROOT/shim_links"
sed -n "/<<'SHIM'/,/^SHIM\$/p" "$ROOT/scripts/install-prefix.sh" | sed '1d;$d' > "$SHIM_PATH"
[[ -s "$SHIM_PATH" ]] || fail "could not extract hipcc shim from install-prefix.sh"
chmod 755 "$SHIM_PATH"
printf '#!/usr/bin/env bash\necho "stub-cinder $*"\n' > "$SHIM_PREFIX/bin/cinder"
chmod 755 "$SHIM_PREFIX/bin/cinder"
ln -s "$SHIM_PATH" "$TMP_ROOT/shim_links/hipcc"
ln -s "$TMP_ROOT/shim_links/hipcc" "$TMP_ROOT/shim_links/hipcc-chain"
for invoke in "$SHIM_PATH" "$TMP_ROOT/shim_links/hipcc" "$TMP_ROOT/shim_links/hipcc-chain"; do
  shim_out="$(cd /tmp && "$invoke" --version)"
  [[ "$shim_out" == "stub-cinder hipcc --version" ]] || fail "hipcc shim via $invoke produced: $shim_out"
done

# 5. Invoke staged binary directly and via symlink from /tmp
echo "  [5/11] invoking staged cinder and symlink from /tmp"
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
assert "core" in doc.get("runtimes", []), doc
PYEOF

# 6. Verify release archive generation (--dist-dir --stage-existing)
TMP_DIST="$TMP_ROOT/dist"
TMP_EXTRACT="$TMP_ROOT/extract"
echo "  [6/11] verifying --dist-dir release archive + SHA256SUMS"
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
for lic in LICENSE THIRD_PARTY_LICENSES.md GPL-2.0-only.txt Apache-2.0-WITH-LLVM-exception.txt NCSA-ROCm-Device-Libs.txt mac_linuxgpu-LICENSE.txt LICENSE.amdgpu.txt; do
  [[ -s "$EXTRACTED_ROOT/share/cinder/licenses/$lic" ]] || fail "extracted archive missing license: $lic"
done
python3 - "$EXTRACTED_ROOT/share/cinder/install.json" <<'PYEOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    doc = json.load(fh)
assert "source_root" not in doc, f"dist install.json must omit source_root: {doc}"
assert doc["version"] == "0.1.0-test", doc
assert "core" in doc.get("runtimes", {}), doc
PYEOF

dist_ver_json="$(cd /tmp && "$EXTRACTED_ROOT/bin/cinder" version --json)"
grep -q '"layout":"installed"' <<<"$dist_ver_json" || fail "extracted archive cinder version --json failed: $dist_ver_json"

# 7. Verify scripts/fetch-mac-linuxgpu.sh against a temporary local git repo
echo "  [7/11] testing scripts/fetch-mac-linuxgpu.sh (fresh clone, idempotent re-run, pin mismatch)"
MOCK_UPSTREAM="$TMP_ROOT/mock_mlg_upstream"
MOCK_MLG_DEST="$TMP_ROOT/mock_mlg_dest"
mkdir -p "$MOCK_UPSTREAM"
git -C "$MOCK_UPSTREAM" init -q
git -C "$MOCK_UPSTREAM" config user.email "test@example.com"
git -C "$MOCK_UPSTREAM" config user.name "Test"
printf 'all:
	@true
' > "$MOCK_UPSTREAM/Makefile"
git -C "$MOCK_UPSTREAM" add Makefile
git -C "$MOCK_UPSTREAM" -c commit.gpgsign=false commit -q -m "c1"
PIN_SHA="$(git -C "$MOCK_UPSTREAM" rev-parse HEAD)"
printf '# second
' >> "$MOCK_UPSTREAM/Makefile"
git -C "$MOCK_UPSTREAM" add Makefile
git -C "$MOCK_UPSTREAM" -c commit.gpgsign=false commit -q -m "c2"
OTHER_SHA="$(git -C "$MOCK_UPSTREAM" rev-parse HEAD)"

MLG_URL="file://$MOCK_UPSTREAM" MLG_COMMIT="$PIN_SHA" MLG_DIR="$MOCK_MLG_DEST"   bash "$ROOT/scripts/fetch-mac-linuxgpu.sh" >/dev/null
[[ "$(git -C "$MOCK_MLG_DEST" rev-parse HEAD)" == "$PIN_SHA" ]] || fail "fetch-mac-linuxgpu wrong commit"
[[ -f "$MOCK_MLG_DEST/Makefile" ]] || fail "fetch-mac-linuxgpu missing Makefile"

# Idempotent re-run
MLG_URL="file://$MOCK_UPSTREAM" MLG_COMMIT="$PIN_SHA" MLG_DIR="$MOCK_MLG_DEST"   bash "$ROOT/scripts/fetch-mac-linuxgpu.sh" >/dev/null

# Mismatched pin must fail cleanly
if MLG_URL="file://$MOCK_UPSTREAM" MLG_COMMIT="$OTHER_SHA" MLG_DIR="$MOCK_MLG_DEST"   bash "$ROOT/scripts/fetch-mac-linuxgpu.sh" >/dev/null 2>&1; then
  fail "fetch-mac-linuxgpu should reject mismatched commit pin"
fi

# 8. Verify scripts/render-homebrew-formula.sh (valid render, placeholder check, ruby -c, negative inputs)
echo "  [8/11] testing scripts/render-homebrew-formula.sh"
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
grep -q 'license :cannot_represent' "$RENDERED_FORMULA" || fail "rendered formula missing license :cannot_represent"
grep -q 'cinder gpu --help' "$RENDERED_FORMULA" || fail "rendered formula missing cinder gpu --help smoke test"

if command -v ruby >/dev/null 2>&1; then
  ruby -c "$RENDERED_FORMULA" >/dev/null || fail "rendered formula failed ruby -c"
fi

# Stdout mode must match file output byte-for-byte
RENDERED_STDOUT="$TMP_ROOT/cinder_stdout.rb"
bash "$ROOT/scripts/render-homebrew-formula.sh" \
  --version "0.1.0-test" \
  --sha256 "$DIST_SHA256" > "$RENDERED_STDOUT"
cmp -s "$RENDERED_FORMULA" "$RENDERED_STDOUT" || fail "stdout render differs from --output file"

# --repo substitutes the GitHub owner/repo in homepage and url
REPO_FORMULA="$TMP_ROOT/cinder_repo.rb"
bash "$ROOT/scripts/render-homebrew-formula.sh" \
  --version "0.1.0-test" --sha256 "$DIST_SHA256" --repo "example-org/cinder" > "$REPO_FORMULA"
grep -q 'homepage "https://github.com/example-org/cinder"' "$REPO_FORMULA" || fail "--repo missing from homepage"
grep -q 'url "https://github.com/example-org/cinder/releases/download/v0.1.0-test/' "$REPO_FORMULA" || fail "--repo missing from url"
if grep -q 'trozzelle' "$REPO_FORMULA"; then
  fail "--repo render still references the default repository"
fi
grep -q 'homepage "https://github.com/trozzelle/cinder"' "$RENDERED_FORMULA" || fail "default render missing default repository"

# Invalid --repo inputs must fail
for bad_repo in "cinder" "a/b/c" "../foo" "owner/.." "/cinder" "owner/" "ow ner/cinder" 'owner/ci|nder' 'owner/ci&nder' 'own"er/cinder' ""; do
  if bash "$ROOT/scripts/render-homebrew-formula.sh" \
      --version "0.1.0" --sha256 "$DIST_SHA256" --repo "$bad_repo" >/dev/null 2>&1; then
    fail "render-homebrew-formula should reject invalid repo '$bad_repo'"
  fi
done

# Invalid version inputs must fail
for bad_ver in "v0.1.0" "0.1" "not-a-version" "1.2.3+build" "1.2.3-." "1.2.3-.." "1.2.3-" ""; do
  if bash "$ROOT/scripts/render-homebrew-formula.sh" \
      --version "$bad_ver" --sha256 "$DIST_SHA256" >/dev/null 2>&1; then
    fail "render-homebrew-formula should reject invalid version '$bad_ver'"
  fi
done

# Invalid sha256 inputs must fail
for bad_sha in "deadbeef" "$(printf 'z%.0s' {1..64})" "${DIST_SHA256}0" ""; do
  if bash "$ROOT/scripts/render-homebrew-formula.sh" \
      --version "0.1.0" --sha256 "$bad_sha" >/dev/null 2>&1; then
    fail "render-homebrew-formula should reject invalid sha256 '$bad_sha'"
  fi
done

# Template with unreplaced placeholder must fail
BAD_TEMPLATE="$TMP_ROOT/bad.rb.in"
printf 'class Bad < Formula\n  url "@UNREPLACED_TOKEN@"\nend\n' > "$BAD_TEMPLATE"
if bash "$ROOT/scripts/render-homebrew-formula.sh" \
    --version "0.1.0" --sha256 "$DIST_SHA256" --template "$BAD_TEMPLATE" >/dev/null 2>&1; then
  fail "render-homebrew-formula should reject template with unreplaced placeholders"
fi

# 9. Supply-chain pinning and SHA-256 tamper rejection (offline)
echo "  [9/11] testing supply-chain pins and SHA-256 tamper rejection"
for script in \
  "$ROOT/install.sh" \
  "$ROOT/scripts/fetch-rocm-sysroot.sh" \
  "$ROOT/scripts/build-loom-serve.sh" \
  "$ROOT/scripts/build-radv.sh"; do
  bash -n "$script" || fail "syntax error in $script"
done

FAKE_ROCM_APT="$TMP_ROOT/fake-rocm-apt"
mkdir -p "$FAKE_ROCM_APT/h/hip-dev" "$FAKE_ROCM_APT/r/rocm-device-libs"
printf 'tampered hip-dev payload\n' > "$FAKE_ROCM_APT/h/hip-dev/hip-dev_7.0.51831.70000-38~24.04_amd64.deb"
printf 'tampered rocm-device-libs payload\n' > "$FAKE_ROCM_APT/r/rocm-device-libs/rocm-device-libs_1.0.0.70000-38~24.04_amd64.deb"
TAMPER_SYSROOT="$TMP_ROOT/tamper-rocm-sysroot"
if tamper_out="$(CINDER_ROCM_SYSROOT="$TAMPER_SYSROOT" ROCM_APT_BASE="file://$FAKE_ROCM_APT" \
    bash "$ROOT/scripts/fetch-rocm-sysroot.sh" 2>&1)"; then
  fail "fetch-rocm-sysroot.sh should reject tampered .deb payload"
fi
grep -q "SHA-256 mismatch" <<<"$tamper_out" || fail "expected SHA-256 mismatch message, got: $tamper_out"
[[ ! -e "$TAMPER_SYSROOT" ]] || fail "fetch-rocm-sysroot.sh must not create sysroot on SHA-256 mismatch"

FAKE_TINYGPU_ZIP="$TMP_ROOT/fake-TinyGPU.zip"
printf 'tampered TinyGPU.zip payload\n' > "$FAKE_TINYGPU_ZIP"
TINYGPU_TMP_SANDBOX="$TMP_ROOT/tinygpu-tmp"
mkdir -p "$TINYGPU_TMP_SANDBOX"
TAMPER_TINYGPU_APP="$TMP_ROOT/TamperTinyGPU.app"
if tiny_out="$(TMPDIR="$TINYGPU_TMP_SANDBOX" \
    CINDER_TINYGPU_APP="$TAMPER_TINYGPU_APP" \
    CINDER_TINYGPU_ZIP_URL="file://$FAKE_TINYGPU_ZIP" \
    bash "$ROOT/install.sh" --no-hip --no-symlink --prefix "$TMP_ROOT/tiny-prefix" 2>&1)"; then
  fail "install.sh should reject tampered TinyGPU.zip payload"
fi
grep -q "TinyGPU.zip SHA-256 mismatch" <<<"$tiny_out" || fail "expected TinyGPU.zip SHA-256 mismatch, got: $tiny_out"
[[ ! -e "$TAMPER_TINYGPU_APP" ]] || fail "install.sh must not install TinyGPU.app on SHA-256 mismatch"
[[ -z "$(ls -A "$TINYGPU_TMP_SANDBOX")" ]] || fail "install.sh leaked temp dir on TinyGPU.zip SHA-256 mismatch"

grep -q 'PNPM_VERSION="10\.30\.3"' "$ROOT/scripts/build-loom-serve.sh" ||
  fail "build-loom-serve.sh must pin exact pnpm version"
grep -q '"Mako==\$MAKO_VERSION"' "$ROOT/scripts/build-radv.sh" ||
  fail "build-radv.sh must pin exact Mako version"
grep -q -- '--no-deps' "$ROOT/scripts/build-radv.sh" ||
  fail "build-radv.sh must pass --no-deps for pinned Python closure"
grep -q 'find_python310' "$ROOT/scripts/build-radv.sh" ||
  fail "build-radv.sh must select Python >= 3.10 for pinned generators"
grep -q 'venv_matches_pins' "$ROOT/scripts/build-radv.sh" ||
  fail "build-radv.sh must verify cached venv package versions"

# 10. Binary release installer (scripts/install-release.sh) offline tests
echo "  [10/11] testing scripts/install-release.sh (rendered, relative prefix, dangling symlink, tamper)"
sh -n "$ROOT/scripts/install-release.sh" || fail "POSIX sh syntax error in scripts/install-release.sh"

RENDERED_INSTALL="$TMP_ROOT/install.sh"
sed \
  -e 's|@VERSION@|0.1.0-test|g' \
  -e 's|@GITHUB_REPO@|trozzelle/cinder|g' \
  "$ROOT/scripts/install-release.sh" > "$RENDERED_INSTALL"
sh -n "$RENDERED_INSTALL" || fail "rendered install.sh failed sh -n"
if grep -qE '@[A-Z0-9_]+@' "$RENDERED_INSTALL"; then
  fail "rendered install.sh still contains unreplaced placeholder"
fi

REL_DRY="$(sh "$RENDERED_INSTALL" --dry-run)"
grep -q "cinder-0.1.0-test-macos-arm64.tar.gz" <<<"$REL_DRY" || fail "rendered install.sh dry-run missing archive name"

# Rendered install.sh installs default pinned version without --version and resolves relative --prefix
REL_BIN="$TMP_ROOT/rel_bin"
mkdir -p "$TMP_ROOT/rel_cwd" "$REL_BIN" "$TMP_ROOT/dummy_dir"
# Pre-create a symlink-to-directory at $REL_BIN/cinder to verify ln -sfn replaces it safely
ln -s "$TMP_ROOT/dummy_dir" "$REL_BIN/cinder"
(cd "$TMP_ROOT/rel_cwd" && \
  CINDER_RELEASE_BASE_URL="file://$TMP_DIST" \
  sh "$RENDERED_INSTALL" --prefix "./rel_prefix" --bin-dir "$REL_BIN" >/dev/null)
REL_PREFIX="$TMP_ROOT/rel_cwd/rel_prefix"
[[ -L "$REL_BIN/cinder" ]] || fail "install-release.sh did not create symlink"
[[ "$(readlink "$REL_BIN/cinder")" == /* ]] || fail "relative --prefix produced non-absolute symlink target"
[[ ! -e "$TMP_ROOT/dummy_dir/cinder" ]] || fail "ln -sfn followed existing directory symlink"
rel_ver="$(cd /tmp && "$REL_BIN/cinder" --version)"
grep -q "0.1.0-test" <<<"$rel_ver" || fail "installed release binary --version mismatch: $rel_ver"

# Re-running install-release.sh upgrades cleanly in place and replaces dangling symlink prefixes
CINDER_RELEASE_BASE_URL="file://$TMP_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$REL_PREFIX" --bin-dir "$REL_BIN" >/dev/null
[[ -x "$REL_PREFIX/bin/cinder" ]] || fail "in-place upgrade lost bin/cinder"

DANGLING_PREFIX="$TMP_ROOT/dangling_prefix"
ln -s "$TMP_ROOT/does_not_exist" "$DANGLING_PREFIX"
CINDER_RELEASE_BASE_URL="file://$TMP_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$DANGLING_PREFIX" --no-symlink >/dev/null
[[ -d "$DANGLING_PREFIX" && ! -L "$DANGLING_PREFIX" && -x "$DANGLING_PREFIX/bin/cinder" ]] ||
  fail "install-release.sh did not replace dangling symlink prefix"

# Tampered tarball must fail SHA-256 check, leave prefix untouched, and leak zero temp dirs
TAMPER_DIST="$TMP_ROOT/tamper_dist"
mkdir -p "$TAMPER_DIST"
cp "$TMP_DIST/SHA256SUMS" "$TAMPER_DIST/SHA256SUMS"
printf 'tampered release archive\n' > "$TAMPER_DIST/cinder-0.1.0-test-macos-arm64.tar.gz"
TAMPER_REL_PREFIX="$TMP_ROOT/tamper_rel_prefix"
REL_TMP_SANDBOX="$TMP_ROOT/rel_tmp_sandbox"
mkdir -p "$REL_TMP_SANDBOX"
if rel_bad_out="$(TMPDIR="$REL_TMP_SANDBOX" CINDER_RELEASE_BASE_URL="file://$TAMPER_DIST" \
    sh "$RENDERED_INSTALL" --prefix "$TAMPER_REL_PREFIX" --no-symlink 2>&1)"; then
  fail "install-release.sh should reject tampered archive"
fi
grep -q "SHA-256 mismatch" <<<"$rel_bad_out" || fail "expected SHA-256 mismatch from install-release.sh, got: $rel_bad_out"
[[ ! -e "$TAMPER_REL_PREFIX" ]] || fail "install-release.sh must not create prefix on SHA-256 mismatch"
[[ -z "$(ls -A "$REL_TMP_SANDBOX")" ]] || fail "install-release.sh leaked temp dir on SHA-256 mismatch"

# Invalid version / repo inputs must fail
if sh "$ROOT/scripts/install-release.sh" --version "../bad" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh should reject invalid version"
fi
if CINDER_REPO="../evil" sh "$ROOT/scripts/install-release.sh" --version "0.1.0" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh should reject invalid CINDER_REPO"
fi

# 11. Release signing & notarization helper (scripts/sign-release.sh) offline tests
echo "  [11/11] testing scripts/sign-release.sh (dylib-first order, entitlements, notarytool JSON, checksums)"
bash -n "$ROOT/scripts/sign-release.sh" || fail "bash syntax error in scripts/sign-release.sh"
plutil -lint "$ROOT/packaging/macos/entitlements.plist" >/dev/null ||
  fail "packaging/macos/entitlements.plist failed plutil -lint"

# Ad-hoc staged archive passes --verify-dir, but fails --verify-dir --require-developer-id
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

# Stub codesign & xcrun to verify exact ordering, flags, entitlements scoping, and notarization handling
SIGN_STUB_DIR="$TMP_ROOT/sign_stubs"
mkdir -p "$SIGN_STUB_DIR"
CODESIGN_LOG="$SIGN_STUB_DIR/codesign.log"
XCRUN_LOG="$SIGN_STUB_DIR/xcrun.log"

cat > "$SIGN_STUB_DIR/fake-codesign" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_CODESIGN_LOG"
for a in "$@"; do
  if [[ "$a" == "-dvv" ]]; then
    cat >&2 <<'DVEOF'
Executable=/tmp/fake
CodeDirectory v=20500 size=100 flags=0x10000(runtime) hashes=1+2 location=embedded
Authority=Developer ID Application: Test Signer (TEAM123456)
Timestamp=Dec 6, 2026 at 12:00:00 PM
DVEOF
    exit 0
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

# Individual API key (no --notary-issuer): signs dylibs before executables, entitlements only on executables
TMPDIR="$SIGN_TMP_SANDBOX" \
  CINDER_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
  CINDER_XCRUN_BIN="$SIGN_STUB_DIR/fake-xcrun" \
  FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
  FAKE_XCRUN_LOG="$XCRUN_LOG" \
  bash "$ROOT/scripts/sign-release.sh" \
    --archive "$SIGN_DIST/cinder-0.1.0-test-macos-arm64.tar.gz" \
    --identity "Developer ID Application: Test Signer (TEAM123456)" \
    --notarize \
    --notary-key "$FAKE_KEY" \
    --notary-key-id "TESTKEY123" >/dev/null

[[ -z "$(ls -A "$SIGN_TMP_SANDBOX")" ]] || fail "sign-release.sh leaked temp dir after success"
(cd "$SIGN_DIST" && shasum -a 256 -c SHA256SUMS >/dev/null && shasum -a 256 -c cinder-0.1.0-test-macos-arm64.tar.gz.sha256 >/dev/null)

python3 - "$CODESIGN_LOG" "$XCRUN_LOG" <<'PYEOF'
import sys
cs_lines = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
sign_lines = [l for l in cs_lines if "--force --options runtime --timestamp --sign" in l]
assert len(sign_lines) >= 2, f"expected dylib + executable sign calls, got: {sign_lines}"
dylib_idxs = [i for i, l in enumerate(sign_lines) if ".dylib" in l]
exec_idxs = [i for i, l in enumerate(sign_lines) if ".dylib" not in l]
assert dylib_idxs and exec_idxs, f"expected both dylib and executable calls: {sign_lines}"
assert max(dylib_idxs) < min(exec_idxs), f"dylibs must be signed before executables: {sign_lines}"
for i in dylib_idxs:
    assert "--entitlements" not in sign_lines[i], f"dylib must not get --entitlements: {sign_lines[i]}"
for i in exec_idxs:
    assert "--entitlements" in sign_lines[i], f"executable missing --entitlements: {sign_lines[i]}"
for l in sign_lines:
    assert ".metallib" not in l, f"metallib must not be codesigned: {l}"
xc_lines = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
assert len(xc_lines) == 1 and "notarytool submit" in xc_lines[0], f"unexpected xcrun calls: {xc_lines}"
assert "--key-id TESTKEY123" in xc_lines[0] and "--issuer" not in xc_lines[0], f"unexpected notary args: {xc_lines[0]}"
PYEOF

# Invalid notarization status (non-zero notarytool exit) must fail, invoke notarytool log, and leak zero temp dirs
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

# Non-JSON notarytool transport/auth error must fail cleanly (no Python traceback) and leak zero temp dirs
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

echo "=== ALL test_cinder_install.sh PASSED ==="
