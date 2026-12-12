#!/bin/sh
#
# Cinder binary release installer for Apple Silicon macOS (macOS 15.0+, SIP enabled).
#
# Usage:
#   curl -fsSL https://github.com/trozzelle/cinder/releases/latest/download/install.sh | sh
#   curl -fsSL https://github.com/trozzelle/cinder/releases/latest/download/install.sh | sh -s -- --prefix /opt/cinder
#
# Environment overrides:
#   CINDER_HOME              Installation prefix (default: ~/.local/cinder)
#   CINDER_VERSION           Release version to install (default: latest release)
#   CINDER_REPO              GitHub owner/repo (default: trozzelle/cinder)
#   CINDER_RELEASE_BASE_URL  Override download base URL (for mirrors or offline tests)
#   MACRDNA_HOME             External macrdna SDK prefix (auto-detected if unset)

set -eu

if [ -n "${HOMEBREW_PREFIX:-}" ] && [ -d "${HOMEBREW_PREFIX}/bin" ]; then
  PATH="${HOMEBREW_PREFIX}/bin:${PATH}"
fi
for _p in /opt/homebrew/bin /usr/local/bin "${HOME}/.local/bin"; do
  if [ -d "$_p" ]; then
    case ":$PATH:" in
      *":$_p:"*) ;;
      *) PATH="${_p}:${PATH}" ;;
    esac
  fi
done
export PATH

DEFAULT_REPO="@GITHUB_REPO@"
DEFAULT_VERSION="@VERSION@"

case "$DEFAULT_REPO" in
  ""|*@*) DEFAULT_REPO="trozzelle/cinder" ;;
esac
case "$DEFAULT_VERSION" in
  *@*) DEFAULT_VERSION="" ;;
esac

CINDER_REPO="${CINDER_REPO:-$DEFAULT_REPO}"
VERSION="${CINDER_VERSION:-$DEFAULT_VERSION}"
PREFIX="${CINDER_HOME:-$HOME/.local/cinder}"
BIN_DIR="${HOME}/.local/bin"
NO_SYMLINK=0
NO_DEPS=0
DRY_RUN=0

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'cinder-install: error: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Usage: install.sh [options]

Install prebuilt Cinder release binaries for Apple Silicon macOS (macOS 15.0+).

Options:
  --version VER     Release version to install (e.g. 0.2.0; default: latest)
  --prefix PATH     Installation prefix (default: \$CINDER_HOME or ~/.local/cinder)
  --bin-dir PATH    Directory for 'cinder' symlink (default: ~/.local/bin)
  --no-symlink      Do not create <bin-dir>/cinder symlink
  --no-deps         Do not auto-install missing external macrdna dependency
  --dry-run         Print planned installation actions without modifying the system
  -h, --help        Show this help
EOF
}

require_arg() {
  if [ "$2" -lt 2 ]; then
    die "$1 requires a value"
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)    require_arg "$1" "$#"; VERSION="$2"; shift 2 ;;
    --prefix)     require_arg "$1" "$#"; PREFIX="$2"; shift 2 ;;
    --bin-dir)    require_arg "$1" "$#"; BIN_DIR="$2"; shift 2 ;;
    --no-symlink) NO_SYMLINK=1; shift ;;
    --no-deps)    NO_DEPS=1; shift ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            die "unknown option: $1" ;;
  esac
done

detect_macrdna_prefix() {
  if [ -n "${MACRDNA_HOME:-}" ] && [ -f "${MACRDNA_HOME%/}/lib/libmacrdna_metal.dylib" ]; then
    printf '%s' "${MACRDNA_HOME%/}"
    return 0
  fi
  if command -v pkg-config >/dev/null 2>&1; then
    _p="$(pkg-config --variable=prefix macrdna-metal 2>/dev/null || true)"
    _p="${_p%/}"
    if [ -n "$_p" ] && [ -f "${_p}/lib/libmacrdna_metal.dylib" ]; then
      printf '%s' "$_p"
      return 0
    fi
  fi
  if command -v macrdna >/dev/null 2>&1; then
    _p="$(macrdna sdk prefix 2>/dev/null || true)"
    _p="${_p%/}"
    if [ -n "$_p" ] && [ -f "${_p}/lib/libmacrdna_metal.dylib" ]; then
      printf '%s' "$_p"
      return 0
    fi
  fi
  for _cand in \
    "${HOME}/.local/macrdna" \
    "/opt/macrdna" \
    "/opt/homebrew/opt/macrdna/libexec" \
    "/usr/local/opt/macrdna/libexec"; do
    if [ -f "${_cand}/lib/libmacrdna_metal.dylib" ]; then
      printf '%s' "$_cand"
      return 0
    fi
  done
  return 1
}

# Normalize and validate PREFIX and BIN_DIR (resolve relative paths to absolute).
while [ "$PREFIX" != "/" ] && [ "${PREFIX%/}" != "$PREFIX" ]; do
  PREFIX="${PREFIX%/}"
done
case "$PREFIX" in
  ""|"/"|"."|"..") die "invalid --prefix: '$PREFIX'" ;;
  /*) ;;
  *)  PREFIX="$(pwd)/${PREFIX}" ;;
esac
case "$(basename "$PREFIX")" in
  ""|"."|"..") die "invalid --prefix: '$PREFIX'" ;;
esac

while [ "$BIN_DIR" != "/" ] && [ "${BIN_DIR%/}" != "$BIN_DIR" ]; do
  BIN_DIR="${BIN_DIR%/}"
done
case "$BIN_DIR" in
  "") die "invalid --bin-dir" ;;
  /*) ;;
  *)  BIN_DIR="$(pwd)/${BIN_DIR}" ;;
esac

if ! printf '%s\n' "$CINDER_REPO" | grep -Eq '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$'; then
  die "invalid CINDER_REPO '$CINDER_REPO' (expected owner/repo)"
fi
_repo_owner="${CINDER_REPO%%/*}"
_repo_name="${CINDER_REPO#*/}"
case "$_repo_owner" in "."|"..") die "invalid CINDER_REPO '$CINDER_REPO'" ;; esac
case "$_repo_name"  in "."|"..") die "invalid CINDER_REPO '$CINDER_REPO'" ;; esac

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [ "$DRY_RUN" -eq 0 ]; then
  if [ "$HOST_OS" != "Darwin" ] || [ "$HOST_ARCH" != "arm64" ]; then
    die "Cinder requires Apple Silicon macOS (Darwin arm64); detected ${HOST_OS} ${HOST_ARCH}"
  fi
  MACOS_VER="$(/usr/bin/sw_vers -productVersion 2>/dev/null || echo "")"
  MACOS_MAJOR="${MACOS_VER%%.*}"
  case "$MACOS_MAJOR" in
    ""|*[!0-9]*) die "could not determine macOS version (got '${MACOS_VER}')" ;;
  esac
  if [ "$MACOS_MAJOR" -lt 15 ]; then
    die "Cinder requires macOS 15.0 or newer; detected macOS ${MACOS_VER}"
  fi
fi

if [ -z "$VERSION" ]; then
  if [ -n "${CINDER_RELEASE_BASE_URL:-}" ]; then
    die "specify --version when using CINDER_RELEASE_BASE_URL without a pinned version"
  fi
  if [ "$DRY_RUN" -eq 1 ]; then
    VERSION="latest"
  else
    _latest_url="$(/usr/bin/curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${CINDER_REPO}/releases/latest")" ||
      die "failed to resolve latest release for ${CINDER_REPO}"
    _latest_tag="${_latest_url##*/}"
    case "$_latest_url" in
      */releases/tag/*) VERSION="${_latest_tag#v}" ;;
      *) die "could not parse latest release tag from '${_latest_url}'" ;;
    esac
  fi
fi

VERSION="${VERSION#v}"
if [ "$VERSION" != "latest" ]; then
  if ! printf '%s\n' "$VERSION" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$'; then
    die "invalid version '${VERSION}' (expected SemVer X.Y.Z)"
  fi
fi

ARCHIVE_NAME="cinder-${VERSION}-macos-arm64.tar.gz"
if [ -n "${CINDER_RELEASE_BASE_URL:-}" ]; then
  BASE_URL="${CINDER_RELEASE_BASE_URL%/}"
else
  BASE_URL="https://github.com/${CINDER_REPO}/releases/download/v${VERSION}"
fi
ARCHIVE_URL="${BASE_URL}/${ARCHIVE_NAME}"
SUMS_URL="${BASE_URL}/SHA256SUMS"
MACRDNA_PREFIX="$(detect_macrdna_prefix || true)"

if [ "$DRY_RUN" -eq 1 ]; then
  step "Cinder release installer dry-run plan"
  printf '  Host:       %s %s\n' "$HOST_OS" "$HOST_ARCH"
  printf '  Repository: %s\n' "$CINDER_REPO"
  printf '  Version:    %s\n' "$VERSION"
  printf '  Archive:    %s\n' "$ARCHIVE_URL"
  printf '  Checksums:  %s\n' "$SUMS_URL"
  printf '  Prefix:     %s\n' "$PREFIX"
  if [ -n "$MACRDNA_PREFIX" ]; then
    printf '  macrdna:    found at %s\n' "$MACRDNA_PREFIX"
  elif [ "$NO_DEPS" -eq 1 ]; then
    printf '  macrdna:    not found (--no-deps)\n'
  else
    printf '  macrdna:    will install latest trozzelle/macrdna release\n'
  fi
  if [ "$NO_SYMLINK" -eq 1 ]; then
    printf '  Symlink:    disabled (--no-symlink)\n'
  else
    printf '  Symlink:    %s/cinder -> %s/bin/cinder\n' "$BIN_DIR" "$PREFIX"
  fi
  exit 0
fi

# Ensure external macrdna dependency is present (unpinned latest release).
if [ -z "$MACRDNA_PREFIX" ] && [ "$NO_DEPS" -eq 0 ]; then
  step "Installing external dependency: macrdna (latest release)"
  if command -v brew >/dev/null 2>&1; then
    brew install trozzelle/tap/macrdna
  else
    /usr/bin/curl -fsSL https://github.com/trozzelle/macrdna/releases/latest/download/install.sh | sh
  fi
  MACRDNA_PREFIX="$(detect_macrdna_prefix || true)"
  if [ -z "$MACRDNA_PREFIX" ]; then
    die "macrdna installation finished, but libmacrdna_metal.dylib was not found; set MACRDNA_HOME and re-run"
  fi
elif [ -z "$MACRDNA_PREFIX" ] && [ "$NO_DEPS" -eq 1 ]; then
  printf 'cinder-install: warning: macrdna was not detected (--no-deps). cinder-infer/cinder-serve require libmacrdna_metal.dylib from macrdna; re-run this installer after installing macrdna if it is placed outside /opt/homebrew/opt/macrdna/libexec or /opt/macrdna.\n' >&2
fi
WORK_DIR=""
STAGE_DIR=""
BACKUP_DIR=""
cleanup() {
  if [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi
  if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
    rm -rf "$STAGE_DIR"
  fi
  if [ -n "$BACKUP_DIR" ] && { [ -e "$BACKUP_DIR" ] || [ -L "$BACKUP_DIR" ]; }; then
    if [ ! -e "$PREFIX" ] && [ ! -L "$PREFIX" ]; then
      mv "$BACKUP_DIR" "$PREFIX" 2>/dev/null || true
    else
      rm -rf "$BACKUP_DIR" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT INT TERM

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cinder-install.XXXXXX")"
ARCHIVE_PATH="${WORK_DIR}/${ARCHIVE_NAME}"
SUMS_PATH="${WORK_DIR}/SHA256SUMS"

step "Downloading Cinder ${VERSION} (macOS arm64)"
/usr/bin/curl -fsSL "$ARCHIVE_URL" -o "$ARCHIVE_PATH" || die "failed to download ${ARCHIVE_URL}"
/usr/bin/curl -fsSL "$SUMS_URL" -o "$SUMS_PATH" || die "failed to download ${SUMS_URL}"

step "Verifying SHA-256 checksum"
EXPECTED_SHA="$(awk -v f="$ARCHIVE_NAME" '$2 == f || $2 == "*" f { print tolower($1); exit }' "$SUMS_PATH")"
if ! printf '%s\n' "$EXPECTED_SHA" | grep -Eq '^[0-9a-f]{64}$'; then
  die "SHA256SUMS did not contain a valid SHA-256 entry for ${ARCHIVE_NAME}"
fi
ACTUAL_SHA="$(/usr/bin/shasum -a 256 "$ARCHIVE_PATH" | awk '{ print tolower($1) }')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  printf 'cinder-install: error: SHA-256 mismatch for %s\n' "$ARCHIVE_NAME" >&2
  printf '  expected: %s\n' "$EXPECTED_SHA" >&2
  printf '  actual:   %s\n' "$ACTUAL_SHA" >&2
  exit 1
fi
printf '  verified: %s\n' "$ACTUAL_SHA"

step "Installing into ${PREFIX}"
PREFIX_PARENT="$(dirname "$PREFIX")"
mkdir -p "$PREFIX_PARENT"
PREFIX_PARENT="$(cd "$PREFIX_PARENT" && pwd)"
PREFIX="${PREFIX_PARENT}/$(basename "$PREFIX")"
STAGE_DIR="${PREFIX}.tmp.$$"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

/usr/bin/tar -xzf "$ARCHIVE_PATH" --strip-components=1 -C "$STAGE_DIR" ||
  die "failed to extract ${ARCHIVE_NAME}"
if [ ! -x "${STAGE_DIR}/bin/cinder" ]; then
  die "extracted archive is missing executable bin/cinder"
fi

# Link libmacrdna_metal.dylib when macrdna is installed outside baked system rpaths.
if [ -n "$MACRDNA_PREFIX" ] &&
   [ "$MACRDNA_PREFIX" != "/opt/homebrew/opt/macrdna/libexec" ] &&
   [ "$MACRDNA_PREFIX" != "/opt/macrdna" ] &&
   [ -f "${MACRDNA_PREFIX}/lib/libmacrdna_metal.dylib" ]; then
  mkdir -p "${STAGE_DIR}/lib"
  ln -sfn "${MACRDNA_PREFIX}/lib/libmacrdna_metal.dylib" "${STAGE_DIR}/lib/libmacrdna_metal.dylib"
fi

if [ -e "$PREFIX" ] || [ -L "$PREFIX" ]; then
  BACKUP_DIR="${PREFIX}.bak.$$"
  rm -rf "$BACKUP_DIR"
  mv "$PREFIX" "$BACKUP_DIR"
fi
mv "$STAGE_DIR" "$PREFIX"
STAGE_DIR=""
if [ -n "$BACKUP_DIR" ] && { [ -e "$BACKUP_DIR" ] || [ -L "$BACKUP_DIR" ]; }; then
  rm -rf "$BACKUP_DIR"
  BACKUP_DIR=""
fi

if [ "$NO_SYMLINK" -eq 0 ]; then
  mkdir -p "$BIN_DIR"
  BIN_DIR="$(cd "$BIN_DIR" && pwd)"
  ln -sfn "${PREFIX}/bin/cinder" "${BIN_DIR}/cinder"
fi
INSTALLED_VER="$("${PREFIX}/bin/cinder" --version 2>/dev/null || echo "cinder ${VERSION}")"

step "Cinder installed"
printf '  Version: %s\n' "$INSTALLED_VER"
if [ "$NO_SYMLINK" -eq 0 ]; then
  printf '  Command: %s/cinder\n' "$BIN_DIR"
  case ":${PATH:-}:" in
    *":${BIN_DIR}:"*) ;;
    *)
      printf '\nAdd %s to your PATH (for zsh, add to ~/.zshrc):\n' "$BIN_DIR"
      printf '  export PATH="%s:$%s"\n' "$BIN_DIR" "PATH"
      ;;
  esac
else
  printf '  Binary:  %s/bin/cinder\n' "$PREFIX"
fi

cat <<'EOF'

Quick start (Apple Silicon Metal, no eGPU required):
  cinder chat mlx-community/Qwen3-8B-4bit
  cinder serve mlx-community/Qwen3-8B-4bit

For Thunderbolt 5 AMD RDNA eGPU modes (SIP stays enabled):
  macrdna setup
  cinder doctor
EOF
