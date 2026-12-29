#!/usr/bin/env bash
# Compile a Metal kernel umbrella into a .metallib with graceful toolchain probe.
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: $0 <metal-std> <macos-min-ver> <include-dir> <input.metal> <output.metallib> [stage-copy]" >&2
  exit 2
fi

METAL_STD="$1"
MACOS_MIN="$2"
INC_DIR="$3"
INPUT="$4"
OUTPUT="$5"
STAGE_COPY="${6:-}"

mkdir -p "$(dirname "$OUTPUT")"

probe_flags=(-std="$METAL_STD" -x metal -c - -o /dev/null)
compile_flags=(-std="$METAL_STD" -O2 -Wall -Wextra -Werror "-I$INC_DIR" -c "$INPUT")
if [[ "$METAL_STD" != "metal4.0" ]]; then
  probe_flags=(-std="$METAL_STD" "-mmacosx-version-min=$MACOS_MIN" -x metal -c - -o /dev/null)
  compile_flags=(-std="$METAL_STD" "-mmacosx-version-min=$MACOS_MIN" -O2 -Wall -Wextra -Werror "-I$INC_DIR" -c "$INPUT")
fi

if xcrun -f metal >/dev/null 2>&1 && xcrun -f metallib >/dev/null 2>&1 \
   && printf '' | xcrun metal "${probe_flags[@]}" >/dev/null 2>&1; then
  air="${OUTPUT%.metallib}.air"
  tmp="${OUTPUT}.tmp"
  rm -f "$air" "$tmp"
  xcrun metal "${compile_flags[@]}" -o "$air"
  xcrun metallib "$air" -o "$tmp"
  rm -f "$air"
  mv -f "$tmp" "$OUTPUT"
  if [[ -n "$STAGE_COPY" ]]; then
    mkdir -p "$(dirname "$STAGE_COPY")"
    cp "$OUTPUT" "$STAGE_COPY"
  fi
  echo "Built $OUTPUT ($METAL_STD)"
else
  echo "Note: xcrun metal ($METAL_STD) unavailable; skipping $OUTPUT"
fi
