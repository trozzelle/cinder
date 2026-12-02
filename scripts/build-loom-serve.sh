#!/usr/bin/env bash
#
# scripts/build-loom-serve.sh — build pinned ROCm/hrx-system (libamdf +
# IREE AMD GPU HAL + Loom JIT + loom-serve) natively on macOS arm64 over
# Cinder's zero-SIP libmlg_drm + cinderd transport.

set -euo pipefail
export PATH="/opt/homebrew/bin:$PATH"

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

HRX_URL="${HRX_URL:-https://github.com/ROCm/hrx-system.git}"
HRX_COMMIT="5fbb30ba847ffadf872e3f2fe527ad4f36f69180"
SRC="$ROOT/third_party/hrx-system"
BUILD="$SRC/build-cinder"
PATCH="$ROOT/patches/hrx-system/cinder-macos-arm64.patch"
LIBDRM_MLG="$ROOT/build/libdrm-mlg"
TOOLS_DIR="$ROOT/build/hrx-tools"

reconfigure=0
for arg in "$@"; do
  case "$arg" in
    --reconfigure) reconfigure=1 ;;
    -h|--help)
      echo "Usage: $0 [--reconfigure]"
      exit 0
      ;;
    *)
      echo "build-loom-serve: unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
die() { printf '\nbuild-loom-serve: error: %s\n' "$*" >&2; exit 1; }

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

PNPM_BIN="$(command -v pnpm || true)"
if [[ -z "$PNPM_BIN" ]]; then
  PNPM_BIN="$TOOLS_DIR/pnpm/node_modules/.bin/pnpm"
  if [[ ! -x "$PNPM_BIN" ]]; then
    command -v npm >/dev/null || die "neither pnpm nor npm found (brew install node)"
    step "Installing local pnpm for loom-serve web dashboard"
    mkdir -p "$TOOLS_DIR/pnpm"
    npm --prefix "$TOOLS_DIR/pnpm" install --no-audit --no-fund pnpm
  fi
fi

step "Configuring hrx-system (libamdf + IREE AMD GPU HAL + loom-serve)"
if [[ ! -f "$BUILD/CMakeCache.txt" ]] || (( reconfigure )); then
  cmake -G Ninja -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DIREE_HAL_DRIVER_DEFAULTS=OFF \
    -DIREE_HAL_DRIVER_AMD=ON \
    -DIREE_HAL_DRIVER_AMD_GPU=ON \
    -DIREE_HAL_DRIVER_AMD_XDNA=OFF \
    -DIREE_HAL_DRIVER_TASK=ON \
    -DAMDF_BUILD=ON \
    -DAMDF_FAMILY_RDNA=ON \
    -DAMDF_FAMILY_CDNA=ON \
    -DAMDF_FAMILY_XDNA=OFF \
    -DLIBHRX_BUILD=ON \
    -DLIBHRX_BUILD_HIP_BINDING=ON \
    -DLIBHRX_BUILD_PASSTHROUGH=OFF \
    -DLIBHRX_BUILD_CTS=OFF \
    -DLOOM_BUILD=ON \
    -DIREE_BUILD_TESTS=OFF \
    -DIREE_BUILD_SAMPLES=OFF \
    -DIREE_BUILD_DOCS=OFF \
    -DIREE_BUILD_PYTHON_BINDINGS=OFF \
    -DCINDER_LIBDRM_MLG_DIR="$LIBDRM_MLG" \
    -D_loom_pnpm="$PNPM_BIN"
fi

step "Building amdf, amdf-info, and loom-serve"
ninja -C "$BUILD" -j "$(sysctl -n hw.ncpu)" amdf amdf-info loom-serve

AMDF_INFO="$BUILD/libamdf/tool/amdf-info/amdf-info"
LOOM_SERVE="$BUILD/loom/src/loom/tools/loom-serve/loom-serve"
[[ -x "$AMDF_INFO" ]] || die "amdf-info was not built"
[[ -x "$LOOM_SERVE" ]] || die "loom-serve was not built"

step "hrx-system binaries ready"
echo "    $AMDF_INFO"
echo "    $LOOM_SERVE"
echo "    run: CINDER_SOCKET=/tmp/cinderd.sock $AMDF_INFO --activate --details"
echo "    run: CINDER_SOCKET=/tmp/cinderd.sock $LOOM_SERVE --model=<card-dir> --preset=chat-r9700 --device='amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --listen=127.0.0.1:18080"
