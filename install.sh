#!/usr/bin/env bash
#
# install.sh — one-command source installer for Cinder on Apple Silicon macOS.
#
# Automatically checks and installs missing prerequisites (Xcode CLT, Homebrew,
# required Homebrew formulas, and unmodified Apple-signed TinyGPU.app), builds
# Cinder, and stages a relocatable installation prefix.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ORIG_ARGS=("$@")

PREFIX="${CINDER_HOME:-$HOME/.local/cinder}"
BIN_DIR="$HOME/.local/bin"
NO_SYMLINK=0
EXTRA_CSV=""
NO_HIP=0
NO_DEPS=0
DRY_RUN=0
STAGE_EXISTING=0

TINYGPU_PINNED_COMMIT="c0d024f9ff0e1dc8fdf217f255da7101d91e8323"
TINYGPU_ZIP_SHA256="0c47285e2232643210555cf30ce08289b9e55da261c300e0c82e8448a359a21f"
TINYGPU_ZIP_URL="${CINDER_TINYGPU_ZIP_URL:-https://github.com/tinygrad/tinygpu_releases/raw/${TINYGPU_PINNED_COMMIT}/TinyGPU.zip}"
TINYGPU_TEAM_ID="9YG3G8543N"
TINYGPU_APP="/Applications/TinyGPU.app"
if [[ -n "${CINDER_TINYGPU_APP:-}" ]]; then
  # Accept the bundle or its Contents/MacOS/TinyGPU executable (matches `cinder doctor`).
  TINYGPU_APP="$CINDER_TINYGPU_APP"
  while [[ "$TINYGPU_APP" == */ && "$TINYGPU_APP" != "/" ]]; do TINYGPU_APP="${TINYGPU_APP%/}"; done
  TINYGPU_APP="${TINYGPU_APP%/Contents/MacOS/TinyGPU}"
  case "$TINYGPU_APP" in
    /|"") printf 'install.sh: error: CINDER_TINYGPU_APP does not name a TinyGPU.app\n' >&2; exit 1 ;;
  esac
fi

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --prefix PATH     Installation prefix (default: \$CINDER_HOME or ~/.local/cinder)
  --bin-dir PATH    Directory for 'cinder' symlink (default: ~/.local/bin)
  --no-symlink      Do not create <bin-dir>/cinder symlink
  --extra CSV       Comma-separated optional runtimes to install alongside core:
                    radv,llama-vulkan,loom-serve,hsa,dock-agent,hip
  --no-hip          Skip ROCm HIP 7 runtime (install core + Metal 4 engine only)
  --no-deps         Skip automatic prerequisite installation (CLT, Homebrew, TinyGPU.app)
  --dry-run         Print planned installation actions without modifying the system
  -h, --help        Show this help
EOF
}

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'install.sh: error: %s\n' "$*" >&2; exit 1; }

require_arg() {
  [[ "$2" -ge 2 ]] || die "$1 requires a value"
}

is_known_extra() {
  case "$1" in
    hip|hsa|radv|llama-vulkan|loom-serve|dock-agent) return 0 ;;
    *) return 1 ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)         require_arg "$1" $#; PREFIX="$2"; shift 2 ;;
    --bin-dir)        require_arg "$1" $#; BIN_DIR="$2"; shift 2 ;;
    --no-symlink)     NO_SYMLINK=1; shift ;;
    --extra)          require_arg "$1" $#; EXTRA_CSV="$2"; shift 2 ;;
    --no-hip)         NO_HIP=1; shift ;;
    --no-deps)        NO_DEPS=1; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --stage-existing) STAGE_EXISTING=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                die "unknown option: $1" ;;
  esac
done

# Ensure Homebrew is on PATH if already installed.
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

EXTRAS=()
add_extra_unique() {
  local item="$1"
  [[ -n "$item" ]] || return 0
  is_known_extra "$item" || die "unknown optional runtime: '$item' (expected hip,hsa,radv,llama-vulkan,loom-serve,dock-agent)"
  local cur
  for cur in "${EXTRAS[@]+"${EXTRAS[@]}"}"; do
    [[ "$cur" == "$item" ]] && return 0
  done
  EXTRAS+=("$item")
}

if (( NO_HIP == 0 )); then
  add_extra_unique "hip"
fi
if [[ -n "$EXTRA_CSV" ]]; then
  IFS=',' read -r -a _raw_extras <<< "$EXTRA_CSV"
  for _raw in "${_raw_extras[@]}"; do
    _trimmed="${_raw#"${_raw%%[![:space:]]*}"}"
    _trimmed="${_trimmed%"${_trimmed##*[![:space:]]}"}"
    [[ -n "$_trimmed" ]] && add_extra_unique "$_trimmed"
  done
fi

has_extra() {
  local target="$1"
  local cur
  for cur in "${EXTRAS[@]+"${EXTRAS[@]}"}"; do
    [[ "$cur" == "$target" ]] && return 0
  done
  return 1
}

if has_extra "llama-vulkan"; then
  add_extra_unique "radv"
fi

# Compute required Homebrew formulas for selected stacks.
BREW_FORMULAS=()
add_formula_unique() {
  local pkg="$1"
  local cur
  for cur in "${BREW_FORMULAS[@]+"${BREW_FORMULAS[@]}"}"; do
    [[ "$cur" == "$pkg" ]] && return 0
  done
  BREW_FORMULAS+=("$pkg")
}

if has_extra "hip"; then
  for p in cmake ninja llvm@22 lld@22; do add_formula_unique "$p"; done
fi
if has_extra "radv"; then
  for p in meson ninja pkg-config glslang; do add_formula_unique "$p"; done
fi
if has_extra "llama-vulkan"; then
  for p in cmake shaderc vulkan-headers vulkan-loader; do add_formula_unique "$p"; done
fi
if has_extra "loom-serve"; then
  for p in cmake ninja; do add_formula_unique "$p"; done
  if ! command -v pnpm >/dev/null 2>&1 && ! command -v npm >/dev/null 2>&1; then
    add_formula_unique "node"
  fi
fi

# Build install-prefix.sh arguments.
INSTALL_PREFIX_ARGS=(--prefix "$PREFIX" --bin-dir "$BIN_DIR")
if (( NO_SYMLINK )); then
  INSTALL_PREFIX_ARGS+=(--no-symlink)
fi
if (( NO_HIP )); then
  INSTALL_PREFIX_ARGS+=(--no-hip)
fi
if (( NO_DEPS )); then
  INSTALL_PREFIX_ARGS+=(--no-deps)
fi
if (( STAGE_EXISTING )); then
  INSTALL_PREFIX_ARGS+=(--stage-existing)
fi
if [[ -n "$EXTRA_CSV" ]]; then
  INSTALL_PREFIX_ARGS+=(--extra "$EXTRA_CSV")
fi

# ---------------------------------------------------------------------------
# Dry-run summary
# ---------------------------------------------------------------------------
if (( DRY_RUN )); then
  step "Cinder installer dry-run plan"
  echo "  Host:       ${HOST_OS} ${HOST_ARCH}"
  echo "  Source:     ${SCRIPT_DIR}"
  echo "  Prefix:     ${PREFIX}"
  if (( NO_SYMLINK )); then
    echo "  Symlink:    disabled (--no-symlink)"
  else
    echo "  Symlink:    ${BIN_DIR}/cinder -> ${PREFIX}/bin/cinder"
  fi
  echo "  Core stack: cinder CLI, cinderd, cinder-stat, cinder-infer, cinder-serve, libcinder_metal.dylib"
  if [[ ${#EXTRAS[@]} -gt 0 ]]; then
    echo "  Extras:     ${EXTRAS[*]}"
  else
    echo "  Extras:     none"
  fi
  if (( NO_DEPS )); then
    echo "  Prereqs:    skipped (--no-deps)"
  else
    echo "  Prereqs:"
    echo "    1. Xcode Command Line Tools (clang, make)"
    echo "    2. Homebrew (official non-interactive installer if missing)"
    if [[ ${#BREW_FORMULAS[@]} -gt 0 ]]; then
      echo "    3. Homebrew formulas: ${BREW_FORMULAS[*]}"
    else
      echo "    3. Homebrew formulas: none required"
    fi
    echo "    4. Stock Apple-signed TinyGPU.app (TeamIdentifier=${TINYGPU_TEAM_ID})"
    echo "       Pinned URL: ${TINYGPU_ZIP_URL}"
    echo "       Pinned SHA-256: ${TINYGPU_ZIP_SHA256}"
    echo "       Verify SHA-256 + codesign --verify --deep --strict + ditto into ${TINYGPU_APP}"
  fi
  echo "  Upstream:   third_party/mac_linuxgpu (auto-fetched at pinned commit if missing)"
  echo "  Stage cmd:  bash scripts/install-prefix.sh ${INSTALL_PREFIX_ARGS[*]}"
  exit 0
fi

# ---------------------------------------------------------------------------
# Prerequisite installation (unless --no-deps)
# ---------------------------------------------------------------------------
_TINYGPU_TMP_DIR=""
cleanup_tinygpu_tmp() {
  if [[ -n "$_TINYGPU_TMP_DIR" ]]; then
    rm -rf "$_TINYGPU_TMP_DIR"
    _TINYGPU_TMP_DIR=""
  fi
}

install_tinygpu_app() {
  if [[ -d "$TINYGPU_APP" ]]; then
    echo "    TinyGPU.app already present at $TINYGPU_APP"
    return 0
  fi

  step "Installing unmodified Apple-signed TinyGPU.app"
  _TINYGPU_TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cinder-tinygpu.XXXXXX")"
  trap cleanup_tinygpu_tmp EXIT
  local zip_path="$_TINYGPU_TMP_DIR/TinyGPU.zip"
  local stage_dir="$_TINYGPU_TMP_DIR/stage"
  mkdir -p "$stage_dir"

  echo "    Downloading pinned TinyGPU.zip (${TINYGPU_PINNED_COMMIT})..."
  /usr/bin/curl -fsSL "$TINYGPU_ZIP_URL" -o "$zip_path"
  echo "    Verifying TinyGPU.zip SHA-256..."
  local actual_sha256
  actual_sha256="$(/usr/bin/shasum -a 256 "$zip_path" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
  if [[ "$actual_sha256" != "$TINYGPU_ZIP_SHA256" ]]; then
    die "TinyGPU.zip SHA-256 mismatch (expected ${TINYGPU_ZIP_SHA256}, got ${actual_sha256}); refusing to extract"
  fi
  /usr/bin/ditto -xk "$zip_path" "$stage_dir"
  local staged_app="$stage_dir/TinyGPU.app"
  [[ -d "$staged_app" ]] || die "TinyGPU.zip did not contain TinyGPU.app"

  echo "    Verifying Apple code signature and TeamIdentifier=${TINYGPU_TEAM_ID}..."
  /usr/bin/codesign --verify --deep --strict "$staged_app" ||
    die "TinyGPU.app failed codesign --verify --deep --strict"
  if ! /usr/bin/codesign -dv --verbose=2 "$staged_app" 2>&1 | grep -q "TeamIdentifier=${TINYGPU_TEAM_ID}"; then
    die "TinyGPU.app TeamIdentifier mismatch (expected ${TINYGPU_TEAM_ID}); refusing to install"
  fi

  local app_parent
  app_parent="$(dirname "$TINYGPU_APP")"
  if [[ -w "$app_parent" ]]; then
    /usr/bin/ditto "$staged_app" "$TINYGPU_APP"
  else
    echo "    Copying TinyGPU.app into $app_parent (sudo required)..."
    sudo /usr/bin/ditto "$staged_app" "$TINYGPU_APP"
  fi

  echo "    Activating TinyGPU DriverKit extension..."
  local rc=0
  "$TINYGPU_APP/Contents/MacOS/TinyGPU" install || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    echo "    TinyGPU DriverKit extension installed and activated"
  elif [[ "$rc" -eq 4 ]]; then
    echo "    TinyGPU DriverKit extension requires user approval (exit code 4: needsApproval)."
    echo "    Enable it in:"
    echo "      System Settings > General > Login Items & Extensions > Driver Extensions > TinyGPU"
    echo "    (Continuing installation; run 'cinder doctor' once approved.)"
  else
    echo "    Warning: TinyGPU install returned exit code $rc (continuing; check with 'cinder doctor')." >&2
  fi
  cleanup_tinygpu_tmp
}

if (( NO_DEPS == 0 )); then
  # 1. Xcode Command Line Tools
  # `clang --version` rejects the /usr/bin stub shim and unaccepted Xcode licenses.
  if ! command -v make >/dev/null 2>&1 || ! xcode-select -p >/dev/null 2>&1 || ! clang --version >/dev/null 2>&1; then
    step "Xcode Command Line Tools not detected"
    xcode-select --install || true
    rerun="$0"
    for _arg in "${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}"; do
      rerun+=" $(printf '%q' "$_arg")"
    done
    cat <<EOF >&2

Xcode Command Line Tools installation has been triggered.
Wait for the macOS installer dialog to finish (or accept the Xcode license with
'sudo xcodebuild -license'), then re-run:
  $rerun
EOF
    exit 1
  fi

  # A full Xcode toolchain needs the separate MetalToolchain component before
  # 'xcrun metal' can compile; without it Cinder uses its runtime MSL fallback.
  case "$(xcode-select -p 2>/dev/null)" in
    *.app/Contents/Developer)
      if ! printf '' | xcrun metal -std=metal3.1 -x metal -c - -o /dev/null >/dev/null 2>&1; then
        cat <<'EOF' >&2

Note: the selected Xcode cannot compile Metal shaders (MetalToolchain component missing).
Cinder falls back to compiling Metal kernels at runtime. To build the precompiled
.metallib kernels, run:
  xcodebuild -downloadComponent MetalToolchain
EOF
      fi
      ;;
  esac

  # 2. Homebrew
  if ! command -v brew >/dev/null 2>&1; then
    step "Installing Homebrew (official non-interactive installer)"
    NONINTERACTIVE=1 /bin/bash -c "$(/usr/bin/curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    if [[ -x "/opt/homebrew/bin/brew" ]]; then
      eval "$(/opt/homebrew/bin/brew shellenv)"
    elif [[ -x "/usr/local/bin/brew" ]]; then
      eval "$(/usr/local/bin/brew shellenv)"
    fi
    command -v brew >/dev/null 2>&1 || die "Homebrew installation completed but 'brew' is not on PATH"
  fi

  # 3. Required Homebrew formulas
  if [[ ${#BREW_FORMULAS[@]} -gt 0 ]]; then
    MISSING_FORMULAS=()
    for pkg in "${BREW_FORMULAS[@]}"; do
      if ! brew list --formula "$pkg" >/dev/null 2>&1; then
        MISSING_FORMULAS+=("$pkg")
      fi
    done
    if [[ ${#MISSING_FORMULAS[@]} -gt 0 ]]; then
      step "Installing missing Homebrew formulas: ${MISSING_FORMULAS[*]}"
      brew install "${MISSING_FORMULAS[@]}"
    fi
  fi

  # 4. Unmodified Apple-signed TinyGPU.app
  install_tinygpu_app
fi

# ---------------------------------------------------------------------------
# Build and stage into relocatable prefix
# ---------------------------------------------------------------------------
step "Building and staging Cinder into ${PREFIX}"
bash "$SCRIPT_DIR/scripts/install-prefix.sh" "${INSTALL_PREFIX_ARGS[@]}"

step "Cinder installation complete"
if (( NO_SYMLINK )); then
  echo "  CLI binary: ${PREFIX}/bin/cinder"
else
  echo "  CLI symlink: ${BIN_DIR}/cinder -> ${PREFIX}/bin/cinder"
  case ":$PATH:" in
    *":${BIN_DIR}:"*) ;;
    *)
      echo ""
      echo "  Add ${BIN_DIR} to your PATH:"
      echo "    export PATH=\"${BIN_DIR}:\$PATH\""
      ;;
  esac
fi
echo ""
echo "Next steps:"
echo "  cinder doctor            # Verify SIP, TinyGPU.app, R9700, cinderd, and prefix"
echo "  cinder daemon            # Start cinderd in the foreground"
echo "  cinder service install   # Install launchd LaunchAgents for login startup"
