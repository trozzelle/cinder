#!/usr/bin/env bash
# Compile a Metal kernel umbrella into a .metallib with graceful toolchain probe,
# atomic output/staging, and a Ninja stamp file so skipped toolchains stay no-op.
set -euo pipefail

if [[ $# -lt 6 || $# -gt 7 ]]; then
  echo "usage: $0 <metal-std> <macos-min-ver> <include-dir> <input.metal> <output.metallib> <stamp-file> [stage-copy]" >&2
  exit 2
fi

METAL_STD="$1"
MACOS_MIN="$2"
INC_DIR="$3"
INPUT="$4"
OUTPUT="$5"
STAMP="$6"
STAGE_COPY="${7:-}"

mkdir -p "$(dirname "$OUTPUT")" "$(dirname "$STAMP")"

probe_flags=(-std="$METAL_STD" -x metal -c - -o /dev/null)
compile_flags=(-std="$METAL_STD" -O2 -Wall -Wextra -Werror "-I$INC_DIR" -c "$INPUT")
if [[ "$METAL_STD" != "metal4.0" ]]; then
  probe_flags=(-std="$METAL_STD" "-mmacosx-version-min=$MACOS_MIN" -x metal -c - -o /dev/null)
  compile_flags=(-std="$METAL_STD" "-mmacosx-version-min=$MACOS_MIN" -O2 -Wall -Wextra -Werror "-I$INC_DIR" -c "$INPUT")
fi

air="${OUTPUT%.metallib}.air"
tmp="${OUTPUT}.tmp"
stage_tmp=""
cleanup() {
  rm -f "$air" "$tmp" ${stage_tmp:+"$stage_tmp"}
}
trap cleanup EXIT

if xcrun -f metal >/dev/null 2>&1 && xcrun -f metallib >/dev/null 2>&1 \
   && printf '' | xcrun metal "${probe_flags[@]}" >/dev/null 2>&1; then
  rm -f "$air" "$tmp"
  xcrun metal "${compile_flags[@]}" -o "$air"
  xcrun metallib "$air" -o "$tmp"
  rm -f "$air"
  mv -f "$tmp" "$OUTPUT"
  if [[ -n "$STAGE_COPY" ]]; then
    mkdir -p "$(dirname "$STAGE_COPY")"
    stage_tmp="${STAGE_COPY}.tmp.$$"
    cp "$OUTPUT" "$stage_tmp"
    mv -f "$stage_tmp" "$STAGE_COPY"
    stage_tmp=""
  fi
  echo "Built $OUTPUT ($METAL_STD)"
else
  rm -f "$OUTPUT"
  if [[ -n "$STAGE_COPY" ]]; then
    rm -f "$STAGE_COPY"
  fi
  echo "Note: xcrun metal ($METAL_STD) unavailable; skipping $OUTPUT"
fi

touch "$STAMP"
trap - EXIT
