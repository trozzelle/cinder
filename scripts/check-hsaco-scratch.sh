#!/usr/bin/env bash
#
# scripts/check-hsaco-scratch.sh <file.hsaco>
#
# Fails if any kernel in the gfx1201 code object uses scratch (private segment, i.e. stack
# spills or indexed locals), which is a large per-wave penalty on the R9700. Kernels whose name
# ends in `_a8` are allowed and only reported as warnings. Skips (exit 0) when the LLVM tools
# are missing.
#
# Environment: MACRDNA_CLANG selects the clang++ whose directory holds the LLVM tools
# (same variable as macrdna-hipcc).

set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
	echo "usage: $0 <file.hsaco>" >&2
	exit 2
fi
HSACO="$1"
TARGET="${CINDER_HSACO_BUNDLE_TARGET:-hipv4-amdgcn-amd-amdhsa--gfx1201}"

find_llvm_bin() {
	local d prefix
	if [[ -n "${MACRDNA_CLANG:-}" ]]; then
		d="$(dirname "$MACRDNA_CLANG")"
		[[ -x "$d/clang-offload-bundler" && -x "$d/llvm-readelf" ]] && { echo "$d"; return 0; }
	fi
	prefix="$(brew --prefix 2>/dev/null || true)"
	for d in "$prefix/opt/llvm@22/bin" "$prefix/opt/llvm/bin"; do
		[[ -x "$d/clang-offload-bundler" && -x "$d/llvm-readelf" ]] && { echo "$d"; return 0; }
	done
	return 1
}

if ! LLVM_BIN="$(find_llvm_bin)"; then
	echo "check-hsaco-scratch: SKIPPED (clang-offload-bundler/llvm-readelf not found; brew install llvm@22)" >&2
	exit 0
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/hsaco-scratch.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

"$LLVM_BIN/clang-offload-bundler" --unbundle --type=o --targets="$TARGET" \
	--input="$HSACO" --output="$TMP/code.co"
"$LLVM_BIN/llvm-readelf" --notes "$TMP/code.co" > "$TMP/notes.txt"

# Kernel records are YAML list items under amdhsa.kernels; keys of interest sit at 4-space indent.
awk '
	function flush() {
		if (n != "") { print (priv + 0) "\t" n; seen++ }
		n = ""; priv = 0
	}
	/^  - / { flush() }
	/^    \.name:/ { n = $2 }
	/^    \.symbol:/ { if (n == "") { n = $2; sub(/\.kd$/, "", n) } }
	/^    \.private_segment_fixed_size:/ { priv = $2 }
	/^amdhsa\.target:|^amdhsa\.version:/ { flush() }
	END { flush(); if (seen == 0) exit 3 }
' "$TMP/notes.txt" > "$TMP/kernels.tsv" || {
	echo "check-hsaco-scratch: no kernel metadata found in $HSACO" >&2
	exit 1
}

total="$(wc -l < "$TMP/kernels.tsv" | tr -d ' ')"
fail=0
while IFS=$'\t' read -r priv name; do
	[[ "$priv" -gt 0 ]] || continue
	if [[ "$name" == *_a8 ]]; then
		echo "check-hsaco-scratch: warning: $name uses $priv B scratch (allowed: _a8)" >&2
	else
		echo "check-hsaco-scratch: error: $name uses $priv B scratch (.private_segment_fixed_size)" >&2
		fail=$((fail + 1))
	fi
done < "$TMP/kernels.tsv"

if [[ $fail -ne 0 ]]; then
	echo "check-hsaco-scratch: FAILED: $fail of $total kernels use scratch in $HSACO" >&2
	exit 1
fi
echo "check-hsaco-scratch: ok ($total kernels, no scratch outside _a8) $HSACO"
