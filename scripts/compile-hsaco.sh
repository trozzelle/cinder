#!/usr/bin/env bash
# Compile R9700 gfx1201 HIP kernels into an HSACO with atomic scratch validation.
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: $0 <macrdna-hipcc> <include-dir> <input.hip> <output.hsaco> [stage-copy]" >&2
  exit 2
fi

HIPCC="$1"
INC_DIR="$2"
INPUT="$3"
OUTPUT="$4"
STAGE_COPY="${5:-}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$(dirname "$OUTPUT")"

tmp="${OUTPUT}.tmp"
stage_tmp=""
cleanup() {
  rm -f "$tmp" ${stage_tmp:+"$stage_tmp"}
}
trap cleanup EXIT

"$HIPCC" --genco --offload-arch=gfx1201 -O3 -Wall -Wextra -Werror "-I$INC_DIR" "$INPUT" -o "$tmp"
bash "$SCRIPT_DIR/check-hsaco-scratch.sh" "$tmp"
mv -f "$tmp" "$OUTPUT"

if [[ -n "$STAGE_COPY" ]]; then
  mkdir -p "$(dirname "$STAGE_COPY")"
  stage_tmp="${STAGE_COPY}.tmp.$$"
  cp "$OUTPUT" "$stage_tmp"
  mv -f "$stage_tmp" "$STAGE_COPY"
  stage_tmp=""
fi
trap - EXIT
echo "Built $OUTPUT (R9700 gfx1201 HIP kernels)"
