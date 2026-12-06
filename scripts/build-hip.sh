#!/usr/bin/env bash
#
# scripts/build-hip.sh — build native macOS arm64 libamdhip64.dylib and
# hrx-info from pinned ROCm/hrx-system (libhrx over libamdf + Cinder
# libmlg_drm + cinderd), stage symlinks under build/hip/, and prepare
# the ROCm 7.0.51831 header/bitcode sysroot for scripts/cinder-hipcc.sh.

set -euo pipefail
# Homebrew tools are found for non-interactive shells, but append them so a
# user's virtualenv or custom toolchain earlier on PATH still wins.
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

MACOS_MIN_VERSION="${MACOS_MIN_VERSION:-${MACOSX_DEPLOYMENT_TARGET:-15.0}}"
export MACOS_MIN_VERSION
export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

HRX_URL="${HRX_URL:-https://github.com/ROCm/hrx-system.git}"
HRX_COMMIT="5fbb30ba847ffadf872e3f2fe527ad4f36f69180"
SRC="$ROOT/third_party/hrx-system"
BUILD="$SRC/build-cinder"
PATCH="$ROOT/patches/hrx-system/cinder-macos-arm64.patch"
LIBDRM_MLG="$ROOT/build/libdrm-mlg"
HIP_OUT="$ROOT/build/hip"

reconfigure=0
fetch_sysroot=1
for arg in "$@"; do
  case "$arg" in
    --reconfigure) reconfigure=1 ;;
    --no-sysroot) fetch_sysroot=0 ;;
    -h|--help)
      echo "Usage: $0 [--reconfigure] [--no-sysroot]"
      exit 0
      ;;
    *)
      echo "build-hip: unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
die() { printf '\nbuild-hip: error: %s\n' "$*" >&2; exit 1; }

# True when an existing CMake cache was configured for a different deployment
# target than the one requested now.
cache_target_mismatch() {
  local cache="$1" cached
  [[ -f "$cache" ]] || return 1
  cached="$(sed -n 's/^CMAKE_OSX_DEPLOYMENT_TARGET:STRING=//p' "$cache" | head -n 1)"
  [[ "$cached" != "$MACOS_MIN_VERSION" ]]
}

command -v git >/dev/null || die "git not found"
command -v cmake >/dev/null || die "cmake not found (brew install cmake)"
command -v ninja >/dev/null || die "ninja not found (brew install ninja)"
command -v python3 >/dev/null || die "python3 not found"
[[ -f "$PATCH" ]] || die "patch not found: $PATCH"

bash "$ROOT/scripts/fetch-mac-linuxgpu.sh"

if [[ ! -f "$LIBDRM_MLG/lib/libdrm_mlg.dylib" ]] ||
   [[ ! -f "$LIBDRM_MLG/include/cinder-uapi/linux/kfd_ioctl.h" ]]; then
  step "Building Cinder libdrm-mlg + sanitized UAPI headers"
  make -C "$ROOT" libdrm-mlg
fi

if [[ ! -d "$SRC/.git" ]]; then
  step "Cloning ROCm/hrx-system @ $HRX_COMMIT"
  mkdir -p "$(dirname "$SRC")"
  git clone --filter=blob:none "$HRX_URL" "$SRC"
  git -C "$SRC" checkout "$HRX_COMMIT"
  git -C "$SRC" submodule update --init --recursive --depth 1
else
  cur="$(git -C "$SRC" rev-parse HEAD)"
  if [[ "$cur" != "$HRX_COMMIT" ]]; then
    die "third_party/hrx-system is at $cur (expected $HRX_COMMIT)"
  fi
fi

step "Applying Cinder macOS arm64 patch"
if git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "    patch already applied"
else
  git -C "$SRC" apply "$PATCH"
  echo "    applied $(basename "$PATCH")"
fi

need_configure=0
if [[ ! -f "$BUILD/CMakeCache.txt" ]] || (( reconfigure )); then
  need_configure=1
elif ! grep -q '^LIBHRX_BUILD:BOOL=ON$' "$BUILD/CMakeCache.txt" 2>/dev/null ||
     ! grep -q '^LIBHRX_BUILD_HIP_BINDING:BOOL=ON$' "$BUILD/CMakeCache.txt" 2>/dev/null ||
     cache_target_mismatch "$BUILD/CMakeCache.txt"; then
  need_configure=1
fi

if (( need_configure )); then
  step "Configuring hrx-system (libamdf + libhrx HIP 7 binding)"
  cmake_args=(
    -G Ninja -S "$SRC" -B "$BUILD"
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"
    -DIREE_HAL_DRIVER_DEFAULTS=OFF
    -DIREE_HAL_DRIVER_AMD=ON
    -DIREE_HAL_DRIVER_AMD_GPU=ON
    -DIREE_HAL_DRIVER_AMD_XDNA=OFF
    -DIREE_HAL_DRIVER_TASK=ON
    -DAMDF_BUILD=ON
    -DAMDF_FAMILY_RDNA=ON
    -DAMDF_FAMILY_CDNA=ON
    -DAMDF_FAMILY_XDNA=OFF
    -DLIBHRX_BUILD=ON
    -DLIBHRX_BUILD_HIP_BINDING=ON
    -DLIBHRX_BUILD_PASSTHROUGH=OFF
    -DLIBHRX_BUILD_CTS=OFF
    -DIREE_BUILD_TESTS=OFF
    -DIREE_BUILD_SAMPLES=OFF
    -DIREE_BUILD_DOCS=OFF
    -DIREE_BUILD_PYTHON_BINDINGS=OFF
    -DCINDER_LIBDRM_MLG_DIR="$LIBDRM_MLG"
  )
  # Preserve existing LOOM_BUILD setting if already configured for loom-serve.
  if [[ -f "$BUILD/CMakeCache.txt" ]] && grep -q '^LOOM_BUILD:BOOL=ON$' "$BUILD/CMakeCache.txt"; then
    cmake_args+=(-DLOOM_BUILD=ON)
  fi
  cmake "${cmake_args[@]}"
fi

step "Building libamdhip64.dylib and hrx-info"
ninja -C "$BUILD" -j "$(sysctl -n hw.ncpu)" libhrx_src_binding_hip_amdhip64 hrx-info

HIP_DYLIB="$BUILD/libhrx/src/binding/hip/libamdhip64.dylib"
HRX_INFO="$BUILD/libhrx/tools/hrx-info"
[[ -e "$HIP_DYLIB" ]] || die "libamdhip64.dylib was not built"
[[ -x "$HRX_INFO" ]] || die "hrx-info was not built"

mkdir -p "$HIP_OUT"
ln -sf "$HIP_DYLIB" "$HIP_OUT/libamdhip64.dylib"
ln -sf "libamdhip64.dylib" "$HIP_OUT/libamdhip64.7.dylib"
ln -sf "$HRX_INFO" "$HIP_OUT/hrx-info"

if (( fetch_sysroot )); then
  step "Preparing ROCm 7.0.51831 header & device-bitcode sysroot"
  bash "$ROOT/scripts/fetch-rocm-sysroot.sh"
fi

step "Cinder macOS HIP 7 runtime ready"
echo "    $HIP_OUT/libamdhip64.dylib (+ libamdhip64.7.dylib)"
echo "    $HIP_OUT/hrx-info"
echo "    run: CINDER_SOCKET=/tmp/cinderd.sock $HIP_OUT/hrx-info"
echo "    run: CINDER_SOCKET=/tmp/cinderd.sock ./build/test_cinder_hip"
