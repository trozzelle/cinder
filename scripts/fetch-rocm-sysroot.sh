#!/usr/bin/env bash
#
# scripts/fetch-rocm-sysroot.sh — fetch & extract ROCm 7.0.51831 HIP
# headers (hip-dev) and AMDGPU device bitcode (rocm-device-libs) into
# build/rocm-sysroot for native macOS arm64 HSACO compilation via
# scripts/cinder-hipcc.sh.

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
SYSROOT="${CINDER_ROCM_SYSROOT:-$ROOT/build/rocm-sysroot}"
ROCM_DIR="$SYSROOT/opt/rocm-7.0.0"

ROCM_APT_BASE="${ROCM_APT_BASE:-https://repo.radeon.com/rocm/apt/7.0/pool/main}"
HIP_DEV_DEB="hip-dev_7.0.51831.70000-38~24.04_amd64.deb"
DEV_LIBS_DEB="rocm-device-libs_1.0.0.70000-38~24.04_amd64.deb"

if [[ -f "$ROCM_DIR/include/hip/hip_runtime.h" ]] &&
   [[ -f "$ROCM_DIR/amdgcn/bitcode/ocml.bc" ]] &&
   [[ "${1:-}" != "--force" ]]; then
  echo "fetch-rocm-sysroot: already present at $ROCM_DIR"
else
  mkdir -p "$SYSROOT"
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cinder-rocm.XXXXXX")"
  trap 'rm -rf "$WORK_DIR"' EXIT

  for spec in "h/hip-dev/$HIP_DEV_DEB" "r/rocm-device-libs/$DEV_LIBS_DEB"; do
    deb_name="$(basename "$spec")"
    echo "==> Downloading $deb_name"
    curl -fSL "$ROCM_APT_BASE/$spec" -o "$WORK_DIR/$deb_name"
    extract_dir="$WORK_DIR/extract-${deb_name%.deb}"
    mkdir -p "$extract_dir"
    (
      cd "$extract_dir"
      ar x "$WORK_DIR/$deb_name"
      shopt -s nullglob
      for archive in data.tar.*; do
        tar -xf "$archive" -C "$SYSROOT"
      done
    )
  done
fi

# Ensure both <rocm>/amdgcn/bitcode and <rocm>/lib/llvm/amdgcn/bitcode resolve.
if [[ -d "$ROCM_DIR/amdgcn/bitcode" ]] && [[ ! -e "$ROCM_DIR/lib/llvm/amdgcn" ]]; then
  mkdir -p "$ROCM_DIR/lib/llvm"
  ln -s ../../amdgcn "$ROCM_DIR/lib/llvm/amdgcn"
fi

# Provide <rocm>/bin/hipcc pointing at scripts/cinder-hipcc.sh so tools that
# derive ROCM_PATH from dirname(dirname(hipcc)) find headers and bitcode.
mkdir -p "$ROCM_DIR/bin"
if [[ "$SYSROOT" == "$ROOT/build" || "$SYSROOT" == "$ROOT/build/"* ]]; then
  # Relative link keeps an in-tree sysroot valid if the checkout is moved.
  rel_dir="${ROCM_DIR#"$ROOT/"}/bin"
  up=""
  while [[ "$rel_dir" == */* ]]; do rel_dir="${rel_dir%/*}"; up="../$up"; done
  ln -sf "../${up}scripts/cinder-hipcc.sh" "$ROCM_DIR/bin/hipcc"
else
  ln -sf "$ROOT/scripts/cinder-hipcc.sh" "$ROCM_DIR/bin/hipcc"
fi

[[ -f "$ROCM_DIR/include/hip/hip_runtime.h" ]] || { echo "fetch-rocm-sysroot: missing hip_runtime.h" >&2; exit 1; }
[[ -f "$ROCM_DIR/amdgcn/bitcode/ocml.bc" ]] || { echo "fetch-rocm-sysroot: missing ocml.bc" >&2; exit 1; }

echo "==> ROCm 7.0.51831 sysroot ready:"
echo "    ROCM_PATH=$ROCM_DIR"
echo "    HIPCC=$ROCM_DIR/bin/hipcc"
