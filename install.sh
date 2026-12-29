#!/usr/bin/env bash
#
# install.sh — one-command source installer for Cinder on Apple Silicon macOS.
#
# Checks prerequisites (Xcode CLT, CMake + Ninja, external macrdna SDK, and
# optional LLVM/LLD when compiling R9700 HIP kernels), builds Cinder, and
# stages a relocatable installation prefix.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

PREFIX="${CINDER_HOME:-$HOME/.local/cinder}"
BIN_DIR="$HOME/.local/bin"
NO_SYMLINK=0
NO_HIP=0
NO_DEPS=0
DRY_RUN=0
STAGE_EXISTING=0

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --prefix PATH     Installation prefix (default: \$CINDER_HOME or ~/.local/cinder)
  --bin-dir PATH    Directory for 'cinder' symlink (default: ~/.local/bin)
  --no-symlink      Do not create <bin-dir>/cinder symlink
  --no-hip          Skip compiling r9700_ops.hsaco (Metal/CPU-only build)
  --no-deps         Skip automatic prerequisite installation (cmake, ninja, macrdna, LLVM/LLD)
  --dry-run         Print planned installation actions without modifying the system
  --stage-existing  Stage already-built artifacts from build/ without rebuilding
  -h, --help        Show this help
EOF
}

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'install.sh: error: %s\n' "$*" >&2; exit 1; }

require_arg() {
  [[ "$2" -ge 2 ]] || die "$1 requires a value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)         require_arg "$1" $#; PREFIX="$2"; shift 2 ;;
    --bin-dir)        require_arg "$1" $#; BIN_DIR="$2"; shift 2 ;;
    --no-symlink)     NO_SYMLINK=1; shift ;;
    --no-hip)         NO_HIP=1; shift ;;
    --no-deps)        NO_DEPS=1; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --stage-existing) STAGE_EXISTING=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                die "unknown option: $1" ;;
  esac
done

if [[ -x "/opt/homebrew/bin/brew" ]]; then
  export PATH="/opt/homebrew/bin:/opt/homebrew/sbin:$PATH"
elif [[ -x "/usr/local/bin/brew" ]]; then
  export PATH="/usr/local/bin:/usr/local/sbin:$PATH"
fi

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [[ "$HOST_OS" != "Darwin" || "$HOST_ARCH" != "arm64" ]]; then
  if (( DRY_RUN == 0 )); then
    die "Cinder requires Apple Silicon macOS (Darwin arm64); detected ${HOST_OS} ${HOST_ARCH}"
  fi
fi

detect_macrdna_prefix() {
  local cand p
  if [[ -n "${MACRDNA_HOME:-}" && -f "$MACRDNA_HOME/lib/libmacrdna_metal.dylib" ]]; then
    printf '%s' "${MACRDNA_HOME%/}"
    return 0
  fi
  if command -v pkg-config >/dev/null 2>&1; then
    p="$(pkg-config --variable=prefix macrdna-metal 2>/dev/null || true)"
    if [[ -n "$p" && -f "$p/lib/libmacrdna_metal.dylib" ]]; then
      printf '%s' "${p%/}"
      return 0
    fi
  fi
  if command -v macrdna >/dev/null 2>&1; then
    p="$(macrdna sdk prefix 2>/dev/null || true)"
    if [[ -n "$p" && -f "$p/lib/libmacrdna_metal.dylib" ]]; then
      printf '%s' "${p%/}"
      return 0
    fi
  fi
  for cand in \
    "$HOME/.local/macrdna" \
    "/opt/macrdna" \
    "/opt/homebrew/opt/macrdna/libexec" \
    "/usr/local/opt/macrdna/libexec"; do
    if [[ -f "$cand/lib/libmacrdna_metal.dylib" ]]; then
      printf '%s' "$cand"
      return 0
    fi
  done
  return 1
}

STAGE_ARGS=(--prefix "$PREFIX" --bin-dir "$BIN_DIR")
(( NO_SYMLINK )) && STAGE_ARGS+=(--no-symlink)
(( NO_HIP )) && STAGE_ARGS+=(--no-hip)
(( NO_DEPS )) && STAGE_ARGS+=(--no-deps)
(( STAGE_EXISTING )) && STAGE_ARGS+=(--stage-existing)

FOUND_MACRDNA="$(detect_macrdna_prefix || true)"
missing_build_tools=()
if (( ! STAGE_EXISTING )); then
  command -v cmake >/dev/null 2>&1 || missing_build_tools+=(cmake)
  command -v ninja >/dev/null 2>&1 || missing_build_tools+=(ninja)
fi

if (( DRY_RUN )); then
  step "Cinder source installer dry-run plan"
  printf '  Host:          %s %s\n' "$HOST_OS" "$HOST_ARCH"
  printf '  Prefix:        %s\n' "$PREFIX"
  printf '  Bin dir:       %s (symlink=%s)\n' "$BIN_DIR" "$( (( NO_SYMLINK )) && echo no || echo yes )"
  printf '  R9700 HSACO:   %s\n' "$( (( NO_HIP )) && echo skipped || echo enabled )"
  if (( STAGE_EXISTING )); then
    printf '  Build tools:   skipped (--stage-existing)\n'
  elif (( ${#missing_build_tools[@]} == 0 )); then
    printf '  Build tools:   cmake and ninja found\n'
  elif (( NO_DEPS )); then
    printf '  Build tools:   missing %s (--no-deps set; install cmake and ninja first)\n' "${missing_build_tools[*]}"
  else
    printf '  Build tools:   will install missing %s via Homebrew\n' "${missing_build_tools[*]}"
  fi
  if [[ -n "$FOUND_MACRDNA" ]]; then
    printf '  macrdna SDK:   found at %s\n' "$FOUND_MACRDNA"
  elif (( NO_DEPS )); then
    printf '  macrdna SDK:   not found (--no-deps set; install trozzelle/tap/macrdna first)\n'
  else
    printf '  macrdna SDK:   will install latest trozzelle/tap/macrdna (or macrdna latest release)\n'
  fi
  printf '  Staging step:  bash %s/scripts/install-prefix.sh' "$SCRIPT_DIR"
  printf ' %q' "${STAGE_ARGS[@]}"
  printf '\n'
  exit 0
fi

# 1. Verify Xcode Command Line Tools
if ! xcode-select -p >/dev/null 2>&1; then
  die "Xcode Command Line Tools are required. Run: xcode-select --install"
fi

# 2. Ensure CMake and Ninja are installed when building from source
if (( ! STAGE_EXISTING && ${#missing_build_tools[@]} > 0 )); then
  if (( NO_DEPS )); then
    die "missing build tools (${missing_build_tools[*]}) with --no-deps set. Install with: brew install ${missing_build_tools[*]}"
  fi
  if ! command -v brew >/dev/null 2>&1; then
    die "missing build tools (${missing_build_tools[*]}) and Homebrew is not installed. Install CMake (>= 3.25) and Ninja first."
  fi
  step "Installing build tools: ${missing_build_tools[*]}"
  brew install "${missing_build_tools[@]}"
  for tool in "${missing_build_tools[@]}"; do
    command -v "$tool" >/dev/null 2>&1 || die "installed '$tool' via Homebrew but it was not found on PATH"
  done
fi

# 3. Ensure macrdna SDK is installed (latest release, unpinned)
if [[ -z "$FOUND_MACRDNA" ]]; then
  if (( NO_DEPS )); then
    die "macrdna SDK not found (--no-deps set). Install with: brew install trozzelle/tap/macrdna"
  fi
  step "Installing external dependency: macrdna (latest release)"
  if command -v brew >/dev/null 2>&1; then
    brew install trozzelle/tap/macrdna
  else
    curl -fsSL https://github.com/trozzelle/macrdna/releases/latest/download/install.sh | sh
  fi
  FOUND_MACRDNA="$(detect_macrdna_prefix || true)"
  [[ -n "$FOUND_MACRDNA" ]] || die "macrdna installation succeeded but SDK prefix was not detected; set MACRDNA_HOME"
fi

# 4. Ensure LLVM/LLD for macrdna-hipcc when building r9700_ops.hsaco
if (( ! NO_HIP && ! STAGE_EXISTING && ! NO_DEPS )); then
  if command -v brew >/dev/null 2>&1; then
    missing_llvm=()
    for pkg in llvm@22 lld@22; do
      brew list --formula "$pkg" >/dev/null 2>&1 || missing_llvm+=("$pkg")
    done
    if (( ${#missing_llvm[@]} > 0 )); then
      step "Installing HIP kernel compiler toolchain: ${missing_llvm[*]}"
      brew install "${missing_llvm[@]}"
    fi
  fi
fi

# 5. Build and stage Cinder
bash "$SCRIPT_DIR/scripts/install-prefix.sh" "${STAGE_ARGS[@]}"

cat <<'EOF'

Cinder is installed!

Quick start (Apple Silicon Metal, no eGPU required):
  cinder chat mlx-community/Qwen3-8B-4bit
  cinder serve mlx-community/Qwen3-8B-4bit

For Thunderbolt 5 AMD RDNA eGPU modes (SIP stays enabled):
  macrdna setup
  cinder doctor
EOF
