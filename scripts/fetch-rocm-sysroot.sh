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
while [[ "$SYSROOT" == */ && "$SYSROOT" != "/" ]]; do SYSROOT="${SYSROOT%/}"; done
ROCM_DIR="$SYSROOT/opt/rocm-7.0.0"
ROCM_APT_BASE="${ROCM_APT_BASE:-https://repo.radeon.com/rocm/apt/7.0/pool/main}"
HIP_DEV_DEB="hip-dev_7.0.51831.70000-38~24.04_amd64.deb"
HIP_DEV_SHA256="6b4695f295c94efd1e19d0507d4a1523e4589dfda903977bca6a058dd3f21288"
DEV_LIBS_DEB="rocm-device-libs_1.0.0.70000-38~24.04_amd64.deb"
DEV_LIBS_SHA256="723f3d69ce57e7f865d2643d5cec9df88abe30b24d0412393b8b084b3752e126"

verify_sha256() {
  local file="$1" expected="$2" actual
  if command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  elif command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  else
    echo "fetch-rocm-sysroot: error: neither shasum nor sha256sum found" >&2
    exit 1
  fi
  actual="$(printf '%s' "$actual" | tr '[:upper:]' '[:lower:]')"
  if [[ "$actual" != "$expected" ]]; then
    echo "fetch-rocm-sysroot: error: SHA-256 mismatch for $(basename "$file")" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    exit 1
  fi
}

if [[ -f "$ROCM_DIR/include/hip/hip_runtime.h" ]] &&
   [[ -f "$ROCM_DIR/amdgcn/bitcode/ocml.bc" ]] &&
   [[ "${1:-}" != "--force" ]]; then
  echo "fetch-rocm-sysroot: already present at $ROCM_DIR"
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cinder-rocm.XXXXXX")"
  STAGE_SYSROOT=""
  cleanup_rocm_work() {
    rm -rf "$WORK_DIR"
    [[ -z "$STAGE_SYSROOT" ]] || rm -rf "$STAGE_SYSROOT"
  }
  trap cleanup_rocm_work EXIT

  # Download and verify every package before creating or mutating $SYSROOT.
  for entry in \
    "h/hip-dev/$HIP_DEV_DEB|$HIP_DEV_SHA256" \
    "r/rocm-device-libs/$DEV_LIBS_DEB|$DEV_LIBS_SHA256"; do
    spec="${entry%%|*}"
    expected_sha256="${entry##*|}"
    deb_name="$(basename "$spec")"
    echo "==> Downloading $deb_name"
    curl -fSL "$ROCM_APT_BASE/$spec" -o "$WORK_DIR/$deb_name"
    echo "==> Verifying SHA-256 for $deb_name"
    verify_sha256 "$WORK_DIR/$deb_name" "$expected_sha256"
  done

  mkdir -p "$(dirname "$SYSROOT")"
  STAGE_SYSROOT="${SYSROOT}.tmp.$$"
  rm -rf "$STAGE_SYSROOT"
  mkdir -p "$STAGE_SYSROOT"
  for deb_name in "$HIP_DEV_DEB" "$DEV_LIBS_DEB"; do
    extract_dir="$WORK_DIR/extract-${deb_name%.deb}"
    mkdir -p "$extract_dir"
    (
      cd "$extract_dir"
      ar x "$WORK_DIR/$deb_name"
      shopt -s nullglob
      for archive in data.tar.*; do
        tar -xf "$archive" -C "$STAGE_SYSROOT"
      done
    )
  done

  rm -rf "$SYSROOT"
  mv "$STAGE_SYSROOT" "$SYSROOT"
  STAGE_SYSROOT=""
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
