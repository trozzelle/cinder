#!/usr/bin/env bash
#
# scripts/check-hsaco-scratch.sh [--require-tools] <file.hsaco>
#
# Fails if any kernel in the gfx1201 code object uses scratch (private segment, i.e. stack
# spills or indexed locals), which is a large per-wave penalty on the R9700. Every kernel must
# be scratch-free. When the LLVM tools (clang-offload-bundler, llvm-readelf) cannot be found the
# check is skipped with a message (exit 0), unless --require-tools (or CINDER_HSACO_REQUIRE_TOOLS=1)
# is given, in which case it fails.
#
# The LLVM tools are searched in the same order macrdna-hipcc searches for clang++:
# $MACRDNA_CLANG's directory, then <prefix>/opt/llvm@22/bin and <prefix>/opt/llvm/bin for
# $HOMEBREW_PREFIX, /opt/homebrew and /usr/local, then the directories of non-Apple clang++
# on PATH.
#
# Environment: MACRDNA_CLANG selects the clang++ whose directory holds the LLVM tools
# (same variable as macrdna-hipcc).

set -euo pipefail

REQUIRE_TOOLS="${CINDER_HSACO_REQUIRE_TOOLS:-0}"
if [[ "${1:-}" == "--require-tools" ]]; then
	REQUIRE_TOOLS=1
	shift
fi
if [[ $# -ne 1 || ! -f "$1" ]]; then
	echo "usage: $0 [--require-tools] <file.hsaco>" >&2
	exit 2
fi
HSACO="$1"
TARGET="${CINDER_HSACO_BUNDLE_TARGET:-hipv4-amdgcn-amd-amdhsa--gfx1201}"

has_llvm_tools() {
	[[ -x "$1/clang-offload-bundler" && -x "$1/llvm-readelf" ]]
}

is_apple_clang() {
	case "$1" in
	/usr/bin/clang++ | /Library/Developer/CommandLineTools/* | *.app/Contents/Developer/*) return 0 ;;
	esac
	return 1
}

find_llvm_bin() {
	local d prefix c hp
	if [[ -n "${MACRDNA_CLANG:-}" ]]; then
		d="$(dirname "$MACRDNA_CLANG")"
		has_llvm_tools "$d" && { echo "$d"; return 0; }
	fi
	hp="${HOMEBREW_PREFIX:-}"
	while [[ "$hp" == */ && "$hp" != "/" ]]; do hp="${hp%/}"; done
	for prefix in ${hp:+"$hp"} /opt/homebrew /usr/local; do
		for d in "$prefix/opt/llvm@22/bin" "$prefix/opt/llvm/bin"; do
			has_llvm_tools "$d" && { echo "$d"; return 0; }
		done
	done
	while IFS= read -r c; do
		d="$(dirname "$c")"
		is_apple_clang "$d/clang++" && continue
		has_llvm_tools "$d" && { echo "$d"; return 0; }
	done < <(type -aP clang++ 2>/dev/null)
	return 1
}

if ! LLVM_BIN="$(find_llvm_bin)"; then
	if [[ "$REQUIRE_TOOLS" == "1" ]]; then
		echo "check-hsaco-scratch: FAILED: clang-offload-bundler/llvm-readelf not found (brew install llvm@22)" >&2
		exit 1
	fi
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
	echo "check-hsaco-scratch: error: $name uses $priv B scratch (.private_segment_fixed_size)" >&2
	fail=$((fail + 1))
done < "$TMP/kernels.tsv"

if [[ $fail -ne 0 ]]; then
	echo "check-hsaco-scratch: FAILED: $fail of $total kernels use scratch in $HSACO" >&2
	exit 1
fi
echo "check-hsaco-scratch: ok ($total kernels, no scratch) $HSACO"
