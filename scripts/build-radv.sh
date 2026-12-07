#!/usr/bin/env bash
#
# scripts/build-radv.sh — build Mesa 26.2.4 RADV Vulkan ICD for macOS (arm64)
# backed by Cinder's zero-SIP libmlg_drm / libdrm_mlg over cinderd.
#
# Reuses third_party/mac_linuxgpu's pinned sparse Mesa checkout and 4 Apple
# Silicon patches without modifying mac_linuxgpu, and installs a relocatable
# Vulkan ICD into build/radv/install.

set -euo pipefail
# Homebrew tools are found for non-interactive shells, but append them so a
# user's virtualenv or custom toolchain earlier on PATH still wins.
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

MACOS_MIN_VERSION="${MACOS_MIN_VERSION:-${MACOSX_DEPLOYMENT_TARGET:-15.0}}"
export MACOS_MIN_VERSION
export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
MLG="$ROOT/third_party/mac_linuxgpu"

buildtype=release
reconfigure=0
for arg in "$@"; do
  case "$arg" in
    --debug) buildtype=debug ;;
    --reconfigure) reconfigure=1 ;;
    -h|--help)
      echo "Usage: $0 [--debug] [--reconfigure]"
      exit 0
      ;;
    *)
      echo "build-radv: unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
die() { printf '\nbuild-radv: error: %s\n' "$*" >&2; exit 1; }

# Mach-O load-command helpers. Paths may contain spaces, so only the trailing
# " (offset N)" / " (compatibility version ...)" annotations are stripped.
macho_rpaths() {
  otool -l "$1" | awk '
    /cmd LC_RPATH/ { f = 1; next }
    f && /^[[:space:]]*path / {
      sub(/^[[:space:]]*path /, "")
      sub(/ \(offset [0-9]+\)$/, "")
      print
      f = 0
    }'
}

# Print each linked library of a Mach-O, one per line (the first otool -L line
# is the file name; for dylibs the second is its own install name).
macho_deps() {
  otool -L "$1" | sed -n '2,$p' | sed -E 's/^[[:space:]]+//; s/ \(compatibility version .*$//'
}

OUT="$ROOT/build/radv"
BUILD="$OUT/build"
PREFIX="$OUT/install"
LIBDRM="$ROOT/build/libdrm-mlg"

for tool in meson ninja pkg-config glslangValidator; do
  command -v "$tool" >/dev/null || die "$tool not found (brew install meson ninja pkg-config glslang)"
done

bash "$ROOT/scripts/fetch-mac-linuxgpu.sh"

step "Mesa 26.2.4 sparse checkout + Apple Silicon patches"
bash "$MLG/scripts/bootstrap.sh" --mesa-only

MAKO_VERSION="1.4.3"
MARKUPSAFE_VERSION="3.0.4"
PYYAML_VERSION="6.0.4"
PACKAGING_VERSION="26.4"

find_python310() {
  local cand
  for cand in \
    python3.16 python3.15 python3.14 python3.13 python3.12 python3.11 python3.10 \
    /opt/homebrew/opt/python@3/bin/python3 \
    /usr/local/opt/python@3/bin/python3 \
    python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        command -v "$cand"
        return 0
      fi
    fi
  done
  return 1
}

venv_matches_pins() {
  local py="$1"
  [[ -x "$py" ]] || return 1
  "$py" - "$MAKO_VERSION" "$MARKUPSAFE_VERSION" "$PYYAML_VERSION" "$PACKAGING_VERSION" <<'PYEOF' 2>/dev/null
import importlib.metadata as md
import sys

if sys.version_info < (3, 10):
    sys.exit(1)

import mako, markupsafe, yaml, packaging

want = {
    "Mako": sys.argv[1],
    "MarkupSafe": sys.argv[2],
    "PyYAML": sys.argv[3],
    "packaging": sys.argv[4],
}
for pkg, ver in want.items():
    if md.version(pkg) != ver:
        sys.exit(1)
PYEOF
}

step "Python generators environment (mako, PyYAML, packaging)"
base_python="$(find_python310)" || die "Python >= 3.10 not found (brew install python)"
python="$base_python"
if ! "$base_python" -c 'import mako, markupsafe, yaml, packaging' 2>/dev/null; then
  if ! venv_matches_pins "$OUT/venv/bin/python"; then
    echo "    creating $OUT/venv with Mako==$MAKO_VERSION, MarkupSafe==$MARKUPSAFE_VERSION, PyYAML==$PYYAML_VERSION, packaging==$PACKAGING_VERSION"
    mkdir -p "$OUT"
    rm -rf "$OUT/venv"
    trap 'rm -rf "$OUT/venv"' EXIT
    "$base_python" -m venv "$OUT/venv"
    "$OUT/venv/bin/pip" install --quiet --no-deps \
      "Mako==$MAKO_VERSION" \
      "MarkupSafe==$MARKUPSAFE_VERSION" \
      "PyYAML==$PYYAML_VERSION" \
      "packaging==$PACKAGING_VERSION"
    venv_matches_pins "$OUT/venv/bin/python" || die "pinned Python generators check failed in $OUT/venv"
    trap - EXIT
  fi
  python="$OUT/venv/bin/python"
  export PATH="$OUT/venv/bin:$PATH"
fi
echo "    $("$python" -c 'import sys, mako, yaml; print("python", sys.version.split()[0], "mako", mako.__version__, "PyYAML", yaml.__version__)')"

step "Cinder libdrm-mlg (zero-SIP cinderd transport)"
make -s libdrm-mlg
export PKG_CONFIG_PATH="$LIBDRM/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
echo "    libdrm $(pkg-config --modversion libdrm) from $(pkg-config --variable=prefix libdrm)"

step "Configuring Mesa RADV ($buildtype)"
min_flag="-mmacosx-version-min=$MACOS_MIN_VERSION"
options=(
  --buildtype="$buildtype" --prefix="$PREFIX" --libdir=lib
  -Dc_args="$min_flag" -Dcpp_args="$min_flag" -Dobjc_args="$min_flag"
  -Dc_link_args="$min_flag" -Dcpp_link_args="$min_flag" -Dobjc_link_args="$min_flag"
  -Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms=macos -Dllvm=disabled
  -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dglx=disabled -Degl=disabled
  -Dgbm=disabled -Dvulkan-layers= -Dtools= -Dvideo-codecs= -Dbuild-tests=false
  -Dvalgrind=disabled -Dlibunwind=disabled -Dzstd=disabled -Dspirv-tools=disabled
)
if [[ -f "$BUILD/build.ninja" ]] && (( ! reconfigure )); then
  if ! grep -qF -- "$min_flag" "$BUILD/meson-private/cmd_line.txt" 2>/dev/null; then
    reconfigure=1
  fi
fi
if [[ ! -f "$BUILD/build.ninja" ]]; then
  meson setup "$BUILD" "$MLG/third_party/mesa" "${options[@]}"
elif (( reconfigure )); then
  meson setup --reconfigure "$BUILD" "$MLG/third_party/mesa" "${options[@]}"
fi

step "Building libvulkan_radeon.dylib"
ninja -C "$BUILD" src/amd/vulkan/libvulkan_radeon.dylib

step "Installing relocatable Vulkan ICD into build/radv/install"
mkdir -p "$PREFIX/lib" "$PREFIX/share/vulkan/icd.d"
install -m 755 "$BUILD/src/amd/vulkan/libvulkan_radeon.dylib" "$PREFIX/lib/"
install -m 755 "$LIBDRM/lib/libdrm_mlg.dylib" "$LIBDRM/lib/libmlg_drm.dylib" "$PREFIX/lib/"

lib="$PREFIX/lib/libvulkan_radeon.dylib"
while IFS= read -r rpath; do
  [[ -n "$rpath" ]] || continue
  install_name_tool -delete_rpath "$rpath" "$lib" 2>/dev/null || true
done < <(macho_rpaths "$lib")
install_name_tool -add_rpath @loader_path "$lib" 2>/dev/null
for dylib in "$lib" "$PREFIX/lib/libdrm_mlg.dylib" "$PREFIX/lib/libmlg_drm.dylib"; do
  codesign --force --sign - "$dylib" 2>/dev/null
done

api_version=$("$python" - "$BUILD/src/amd/vulkan" <<'PY'
import glob, json, sys
for path in glob.glob(sys.argv[1] + "/radeon_*icd*.json"):
    print(json.load(open(path))["ICD"]["api_version"]); break
else:
    print("1.4.335")
PY
)
cat > "$PREFIX/share/vulkan/icd.d/radeon_icd.json" <<EOF
{
    "ICD": {
        "api_version": "$api_version",
        "library_path": "../../../lib/libvulkan_radeon.dylib"
    },
    "file_format_version": "1.0.1"
}
EOF

step "Verifying symbols and dylib links"
unresolved=$(nm -mu "$lib" | grep 'dynamically looked up' | grep -v ' weak ' || true)
[[ -z "$unresolved" ]] || { echo "$unresolved" >&2; die "libvulkan_radeon.dylib has unresolved symbols"; }
foreign=$(macho_deps "$lib" | grep -v -e '^/usr/lib/' -e '^/System/' \
  -e '^@rpath/libvulkan_radeon' -e '^@rpath/libdrm_mlg.dylib' || true)
[[ -z "$foreign" ]] || { echo "$foreign" >&2; die "libvulkan_radeon.dylib links foreign libraries"; }
echo "    every symbol resolves; links only Apple system frameworks and Cinder libdrm_mlg"

step "Cinder RADV ICD ready"
echo "    $PREFIX/lib/libvulkan_radeon.dylib"
echo "    ICD: $PREFIX/share/vulkan/icd.d/radeon_icd.json (api $api_version)"
echo "    run: scripts/cinder-radv.sh vulkaninfo --summary"
