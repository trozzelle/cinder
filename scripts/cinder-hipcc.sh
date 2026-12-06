#!/usr/bin/env bash
#
# scripts/cinder-hipcc.sh — macOS arm64 hipcc-compatible driver for
# compiling AMDGPU HSACO device code objects (--genco) via Homebrew
# LLVM/LLD and Cinder's extracted ROCm 7.0 headers + device bitcode.
#
# Environment overrides:
#   CINDER_CLANG          path to AMDGPU-capable clang++ (default: llvm@22 / llvm)
#   CINDER_LLD_BIN        directory containing ld.lld (default: lld@22 / lld)
#   CINDER_ROCM_PATH      ROCm sysroot prefix (default: <repo>/build/rocm-sysroot/opt/rocm-7.0.0)
#   CINDER_DEVICE_LIB     ROCm device bitcode dir (default: <ROCM_PATH>/amdgcn/bitcode)

set -euo pipefail

# Resolve repo root even when invoked through a symlink (e.g. <sysroot>/bin/hipcc).
SELF="$0"
while [[ -L "$SELF" ]]; do
  TARGET="$(readlink "$SELF")"
  if [[ "$TARGET" == /* ]]; then
    SELF="$TARGET"
  else
    SELF="$(dirname "$SELF")/$TARGET"
  fi
done
SCRIPT_DIR="$(cd "$(dirname "$SELF")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

is_apple_clang() {
  case "$1" in
    /usr/bin/clang++|/Library/Developer/CommandLineTools/*|*.app/Contents/Developer/*) return 0 ;;
  esac
  return 1
}

homebrew_prefix() {
  local p="${HOMEBREW_PREFIX:-}"
  while [[ "$p" == */ && "$p" != "/" ]]; do p="${p%/}"; done
  [[ -n "$p" ]] && echo "$p"
  return 0
}

find_clang() {
  if [[ -n "${CINDER_CLANG:-}" ]]; then
    echo "$CINDER_CLANG"
    return
  fi
  local prefixes=() hp prefix candidate c dir
  hp="$(homebrew_prefix)"
  [[ -n "$hp" ]] && prefixes+=("$hp")
  prefixes+=(/opt/homebrew /usr/local)
  for prefix in "${prefixes[@]}"; do
    for candidate in "$prefix/opt/llvm@22/bin/clang++" "$prefix/opt/llvm/bin/clang++"; do
      if [[ -x "$candidate" ]]; then
        echo "$candidate"
        return 0
      fi
    done
  done
  while IFS= read -r c; do
    dir="$(dirname "$c")"
    while [[ "$dir" == */ && "$dir" != "/" ]]; do dir="${dir%/}"; done
    c="$dir/clang++"
    if ! is_apple_clang "$c" && [[ -x "$c" ]]; then
      echo "$c"
      return 0
    fi
  done < <(type -aP clang++ 2>/dev/null)
  return 1
}

find_lld_bin() {
  if [[ -n "${CINDER_LLD_BIN:-}" ]]; then
    echo "$CINDER_LLD_BIN"
    return
  fi
  if [[ -n "${CINDER_CLANG:-}" && -x "$CLANG_BIN/ld.lld" ]]; then
    echo "$CLANG_BIN"
    return 0
  fi
  local prefixes=() hp prefix candidate
  hp="$(homebrew_prefix)"
  [[ -n "$hp" ]] && prefixes+=("$hp")
  prefixes+=(/opt/homebrew /usr/local)
  for prefix in "${prefixes[@]}"; do
    for candidate in "$prefix/opt/lld@22/bin" "$prefix/opt/lld/bin"; do
      if [[ -x "$candidate/ld.lld" ]]; then
        echo "$candidate"
        return 0
      fi
    done
  done
  if command -v ld.lld >/dev/null 2>&1; then
    dirname "$(command -v ld.lld)"
  fi
}

CLANG="$(find_clang || true)"
[[ -n "$CLANG" && -x "$CLANG" ]] || { echo "cinder-hipcc: clang++ not found (brew install llvm@22 lld@22)" >&2; exit 1; }

CLANG_BIN="$(dirname "$CLANG")"
LLD_BIN="$(find_lld_bin || true)"
if [[ -n "$LLD_BIN" ]]; then
  export PATH="$LLD_BIN:$CLANG_BIN:$PATH"
else
  export PATH="$CLANG_BIN:$PATH"
fi

ROCM_PATH="${CINDER_ROCM_PATH:-$REPO_ROOT/build/rocm-sysroot/opt/rocm-7.0.0}"
if [[ -n "${CINDER_DEVICE_LIB:-}" ]]; then
  DEVICE_LIB="$CINDER_DEVICE_LIB"
elif [[ -f "$ROCM_PATH/amdgcn/bitcode/ocml.bc" ]]; then
  DEVICE_LIB="$ROCM_PATH/amdgcn/bitcode"
elif [[ -f "$ROCM_PATH/lib/llvm/amdgcn/bitcode/ocml.bc" ]]; then
  DEVICE_LIB="$ROCM_PATH/lib/llvm/amdgcn/bitcode"
else
  DEVICE_LIB="$ROCM_PATH/amdgcn/bitcode"
fi

args=()
saw_rocm_path=0
saw_device_lib=0
saw_opt=0
device_compile=0
want_rocm_arg=0
want_devlib_arg=0

for arg in "$@"; do
  if (( want_rocm_arg )); then
    want_rocm_arg=0
    if [[ -f "$arg/include/hip/hip_runtime.h" ]]; then
      args+=("--rocm-path=$arg")
    else
      args+=("--rocm-path=$ROCM_PATH")
    fi
    saw_rocm_path=1
    continue
  fi
  if (( want_devlib_arg )); then
    want_devlib_arg=0
    if [[ -f "$arg/ocml.bc" ]]; then
      args+=("--rocm-device-lib-path=$arg")
    else
      args+=("--rocm-device-lib-path=$DEVICE_LIB")
    fi
    saw_device_lib=1
    continue
  fi

  case "$arg" in
    --genco)
      device_compile=1
      args+=(-x hip --cuda-device-only)
      ;;
    -O|-O0|-O1|-O2|-O3|-Os|-Oz|-Ofast|-Og)
      saw_opt=1
      args+=("$arg")
      ;;
    --rocm-path=*)
      val="${arg#--rocm-path=}"
      if [[ -f "$val/include/hip/hip_runtime.h" ]]; then
        args+=("$arg")
      else
        args+=("--rocm-path=$ROCM_PATH")
      fi
      saw_rocm_path=1
      ;;
    --rocm-path)
      want_rocm_arg=1
      ;;
    --rocm-device-lib-path=*)
      val="${arg#--rocm-device-lib-path=}"
      if [[ -f "$val/ocml.bc" ]]; then
        args+=("$arg")
      else
        args+=("--rocm-device-lib-path=$DEVICE_LIB")
      fi
      saw_device_lib=1
      ;;
    --rocm-device-lib-path)
      want_devlib_arg=1
      ;;
    *)
      args+=("$arg")
      ;;
  esac
done

if (( device_compile )); then
  [[ -n "$LLD_BIN" && -x "$LLD_BIN/ld.lld" ]] || [[ -x "$CLANG_BIN/ld.lld" ]] ||
    command -v ld.lld >/dev/null 2>&1 ||
    { echo "cinder-hipcc: ld.lld not found (brew install lld@22, or set CINDER_LLD_BIN)" >&2; exit 1; }
fi

# Match ROCm hipcc's default optimization level (-O3) when caller omits -O*.
if (( ! saw_opt )); then
  args=(-O3 "${args[@]}")
fi

if (( ! saw_rocm_path )); then
  if [[ -f "$ROCM_PATH/include/hip/hip_runtime.h" ]]; then
    args+=("--rocm-path=$ROCM_PATH")
  elif (( device_compile )); then
    echo "cinder-hipcc: $ROCM_PATH/include/hip/hip_runtime.h not found (run: make rocm-sysroot, or set CINDER_ROCM_PATH / pass --rocm-path)" >&2
    exit 1
  fi
fi
if (( ! saw_device_lib )) && [[ -f "$DEVICE_LIB/ocml.bc" ]]; then
  args+=("--rocm-device-lib-path=$DEVICE_LIB")
fi

exec "$CLANG" "${args[@]}"
