#!/usr/bin/env bash
#
# scripts/cinder-nvcc.sh — macOS arm64 driver for compiling Cinder's dual-target
# CUDA device code objects (build/engine/cuda_sm<XY>_ops.cubin) from
# engine/kernels/r9700_ops.hip.
#
# Runner priority:
#   1. CINDER_NVCC_SSH=user@host  syncs engine/kernels/, runs nvcc remotely,
#                                 and streams the .cubin back atomically.
#   2. Local container runtime    (`container` or `docker`) running
#                                 CINDER_CUDA_IMAGE (default:
#                                 nvidia/cuda:12.8.1-devel-ubuntu24.04).
#
# Environment overrides:
#   CINDER_NVCC_SSH          optional SSH target (user@host) with nvcc
#   CINDER_NVCC_REMOTE_BIN   nvcc executable name/path on SSH host (default: nvcc)
#   CINDER_CUDA_IMAGE        container image (default: nvidia/cuda:12.8.1-devel-ubuntu24.04)
#   CINDER_CONTAINER_BIN     explicit container CLI path (overrides container/docker probe)
#   CINDER_CUDA_PLATFORM     optional --platform=<arch> flag passed to container runtime

set -euo pipefail

SELF="$0"
while [[ -L "$SELF" ]]; do
  TARGET="$(readlink "$SELF")"
  if [[ "$TARGET" = /* ]]; then
    SELF="$TARGET"
  else
    SELF="$(dirname "$SELF")/$TARGET"
  fi
done
SCRIPT_DIR="$(cd "$(dirname "$SELF")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

detect_cuda_arch() {
  local ioreg_out=""
  if [[ -x /usr/sbin/ioreg ]]; then
    ioreg_out="$(/usr/sbin/ioreg -r -c IOPCIDevice -l 2>/dev/null || true)"
  elif command -v ioreg >/dev/null 2>&1; then
    ioreg_out="$(ioreg -r -c IOPCIDevice -l 2>/dev/null || true)"
  fi

  python3 - "$ioreg_out" <<'PYEOF'
import re
import sys

text = sys.argv[1]
ARCH_MAP = {
    "2204": "sm_86",  # RTX 3090
    "2206": "sm_86",  # RTX 3080
    "2208": "sm_86",  # RTX 3080 Ti
    "220a": "sm_86",  # RTX 3080 12GB
    "2684": "sm_89",  # RTX 4090
    "2b85": "sm_120", # RTX 5090
}

fallback = ""
for line in text.splitlines():
    if '"compatible"' not in line:
        continue
    cls = re.search(r"pciclass,([0-9a-fA-F]+)", line)
    if cls and not cls.group(1).startswith("03"):
        continue
    tokens = re.findall(r'"pci10de,([0-9a-fA-F]{1,4})"', line, flags=re.IGNORECASE)
    if not tokens:
        continue
    dev_id = tokens[-1].lower().zfill(4)
    if dev_id in ARCH_MAP:
        print(ARCH_MAP[dev_id])
        sys.exit(0)
    if not fallback:
        fallback = "sm_86"

print(fallback or "sm_86")
PYEOF
}

normalize_arch() {
  local raw="$1"
  if [[ "$raw" == "auto" ]]; then
    detect_cuda_arch
    return
  fi
  if [[ "$raw" =~ ^sm([0-9]+)$ ]]; then
    echo "sm_${BASH_REMATCH[1]}"
    return
  fi
  echo "$raw"
}

abspath() {
  local p="$1"
  if [[ "$p" = /* ]]; then
    echo "$p"
  else
    echo "$PWD/$p"
  fi
}

to_repo_rel_if_inside() {
  local p
  p="$(abspath "$1")"
  if [[ "$p" == "$REPO_ROOT/"* ]]; then
    echo "${p#"$REPO_ROOT"/}"
  else
    echo "$1"
  fi
}

if [[ $# -eq 0 ]]; then
  echo "usage: $0 [--detect-arch] [nvcc flags...] <input.hip> -o <out.cubin>" >&2
  exit 1
fi

for arg in "$@"; do
  if [[ "$arg" == "--detect-arch" ]]; then
    detect_cuda_arch
    exit 0
  fi
done

args=()
out_path=""
saw_x=0
saw_cubin=0
saw_arch=0
saw_std=0
saw_opt=0
saw_fmad=0
saw_inc=0
saw_input=0
expect_arg=""

for arg in "$@"; do
  if [[ -n "$expect_arg" ]]; then
    case "$expect_arg" in
      out)
        out_path="$arg"
        ;;
      arch)
        args+=("-arch=$(normalize_arch "$arg")")
        saw_arch=1
        ;;
      x)
        args+=("-x" "$arg")
        saw_x=1
        ;;
      inc)
        args+=("-I$(to_repo_rel_if_inside "$arg")")
        saw_inc=1
        ;;
    esac
    expect_arg=""
    continue
  fi

  case "$arg" in
    -o)
      expect_arg="out"
      ;;
    -o*)
      out_path="${arg#-o}"
      ;;
    --arch=*)
      args+=("-arch=$(normalize_arch "${arg#--arch=}")")
      saw_arch=1
      ;;
    -arch=*)
      args+=("-arch=$(normalize_arch "${arg#-arch=}")")
      saw_arch=1
      ;;
    --arch|-arch)
      expect_arg="arch"
      ;;
    -x)
      expect_arg="x"
      ;;
    -cubin|--cubin)
      args+=("-cubin")
      saw_cubin=1
      ;;
    -std=*|--std=*)
      args+=("$arg")
      saw_std=1
      ;;
    -O*)
      args+=("$arg")
      saw_opt=1
      ;;
    --fmad=*|-fmad=*)
      args+=("$arg")
      saw_fmad=1
      ;;
    -I)
      expect_arg="inc"
      ;;
    -I*)
      args+=("-I$(to_repo_rel_if_inside "${arg#-I}")")
      saw_inc=1
      ;;
    *.hip|*.cu|*.c|*.cc|*.cpp)
      args+=("$(to_repo_rel_if_inside "$arg")")
      saw_input=1
      ;;
    *)
      args+=("$arg")
      ;;
  esac
done

if [[ -n "$expect_arg" ]]; then
  echo "cinder-nvcc: missing argument after flag" >&2
  exit 1
fi
if [[ -z "$out_path" ]]; then
  echo "cinder-nvcc: missing required -o <output.cubin>" >&2
  exit 1
fi

prefix_args=()
if (( ! saw_x )); then
  prefix_args+=("-x" "cu")
fi
if (( ! saw_cubin )); then
  prefix_args+=("-cubin")
fi
if (( ! saw_std )); then
  prefix_args+=("-std=c++17")
fi
if (( ! saw_arch )); then
  prefix_args+=("-arch=$(detect_cuda_arch)")
fi
if (( ! saw_opt )); then
  prefix_args+=("-O3")
fi
if (( ! saw_fmad )); then
  prefix_args+=("--fmad=true")
fi
if (( ! saw_inc )); then
  prefix_args+=("-Iengine/kernels")
fi

cmd_args=("${prefix_args[@]}" "${args[@]}")
if (( ! saw_input )); then
  cmd_args+=("engine/kernels/r9700_ops.hip")
fi

out_abs="$(abspath "$out_path")"
out_dir="$(dirname "$out_abs")"
out_base="$(basename "$out_abs")"
mkdir -p "$out_dir"

local_tmp=""
remote_dir=""
cleanup() {
  if [[ -n "$local_tmp" && -f "$local_tmp" ]]; then
    rm -f "$local_tmp"
  fi
  if [[ -n "$remote_dir" && -n "${CINDER_NVCC_SSH:-}" ]]; then
    ssh "$CINDER_NVCC_SSH" "rm -rf '$remote_dir'" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

local_tmp="$(mktemp "$out_dir/.${out_base}.tmp.XXXXXX")"

if [[ -n "${CINDER_NVCC_SSH:-}" ]]; then
  nvcc_remote="${CINDER_NVCC_REMOTE_BIN:-nvcc}"
  remote_dir="$(ssh "$CINDER_NVCC_SSH" "mktemp -d /tmp/cinder-nvcc.XXXXXX")"
  tar -C "$REPO_ROOT" -cf - engine/kernels | ssh "$CINDER_NVCC_SSH" "tar -xf - -C '$remote_dir'"

  quoted_args=""
  for a in "${cmd_args[@]}"; do
    quoted_args+=" $(printf '%q' "$a")"
  done
  ssh "$CINDER_NVCC_SSH" \
    "cd '$remote_dir' && $nvcc_remote$quoted_args -o '$remote_dir/out.cubin'"
  ssh "$CINDER_NVCC_SSH" "cat '$remote_dir/out.cubin'" > "$local_tmp"
  chmod 0644 "$local_tmp"
  mv -f "$local_tmp" "$out_abs"
  local_tmp=""
  exit 0
fi

container_bin=""
if [[ -n "${CINDER_CONTAINER_BIN:-}" ]]; then
  container_bin="$CINDER_CONTAINER_BIN"
elif command -v container >/dev/null 2>&1; then
  container_bin="$(command -v container)"
elif command -v docker >/dev/null 2>&1; then
  container_bin="$(command -v docker)"
else
  echo "cinder-nvcc: neither CINDER_NVCC_SSH nor container/docker runtime found" >&2
  exit 1
fi

cuda_image="${CINDER_CUDA_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu24.04}"
tmp_name="$(basename "$local_tmp")"

run_args=(run --rm)
if [[ -n "${CINDER_CUDA_PLATFORM:-}" ]]; then
  run_args+=("--platform=${CINDER_CUDA_PLATFORM}")
fi
run_args+=(
  -v "$REPO_ROOT/engine/kernels:/work/engine/kernels:ro"
  -v "$out_dir:/out:rw"
  -w /work
  "$cuda_image"
  nvcc "${cmd_args[@]}" -o "/out/$tmp_name"
)

"$container_bin" "${run_args[@]}"
chmod 0644 "$local_tmp"
mv -f "$local_tmp" "$out_abs"
local_tmp=""
