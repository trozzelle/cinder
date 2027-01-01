#!/usr/bin/env bash
#
# scripts/install-prefix.sh — single source of truth for building and staging
# Cinder into a relocatable installation prefix or release archive.
#
# Layout under <prefix>:
#   bin/cinder
#   libexec/cinder/{cinder-infer,cinder-serve,cinder-tui,cinder_dock_agent.py}
#   lib/libmacrdna_metal.dylib  (local symlink only when macrdna lives outside
#                                /opt/homebrew/opt/macrdna/libexec and /opt/macrdna)
#   share/cinder/{VERSION,install.json,licenses/,ui/,metal_ops.metallib,metal4_ops.metallib,r9700_ops.hsaco}

set -euo pipefail
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

MACOS_MIN_VERSION="${MACOS_MIN_VERSION:-${MACOSX_DEPLOYMENT_TARGET:-15.0}}"
export MACOS_MIN_VERSION
export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PREFIX="${CINDER_HOME:-$HOME/.local/cinder}"
BIN_DIR="$HOME/.local/bin"
CREATE_SYMLINK=1
WITH_HIP=1
STAGE_EXISTING=0
DIST_DIR=""
VERSION=""

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --prefix PATH       Installation prefix (default: \$CINDER_HOME or ~/.local/cinder)
  --bin-dir PATH      Directory for 'cinder' symlink (default: ~/.local/bin)
  --no-symlink        Do not create <bin-dir>/cinder symlink
  --no-hip            Skip compiling/staging r9700_ops.hsaco (Metal/CPU-only build)
  --no-deps           Do not auto-install missing dependencies
  --stage-existing    Stage already-built artifacts from build/ without rebuilding
  --dist-dir DIR      Produce clean release archive in DIR (omits source_root and local symlinks)
  --version VER       Override version string (default: git describe or 0.1.0-dev)
  -h, --help          Show this help
EOF
}

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'install-prefix: error: %s\n' "$*" >&2; exit 1; }

require_arg() {
  [[ "$2" -ge 2 ]] || die "$1 requires a value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)         require_arg "$1" $#; PREFIX="$2"; shift 2 ;;
    --bin-dir)        require_arg "$1" $#; BIN_DIR="$2"; shift 2 ;;
    --no-symlink)     CREATE_SYMLINK=0; shift ;;
    --no-hip)         WITH_HIP=0; shift ;;
    --no-deps)        shift ;; # accepted for CLI compatibility with install.sh / Makefile
    --stage-existing) STAGE_EXISTING=1; shift ;;
    --dist-dir)       require_arg "$1" $#; DIST_DIR="$2"; shift 2 ;;
    --version)        require_arg "$1" $#; VERSION="$2"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                die "unknown option: $1" ;;
  esac
done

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

if [[ -z "$VERSION" ]]; then
  VERSION="$(git -C "$ROOT" describe --tags --always 2>/dev/null | sed 's/^v//' || true)"
  [[ -n "$VERSION" ]] || VERSION="0.1.0-dev"
fi

if [[ ! "$VERSION" =~ ^[0-9A-Za-z._+-]+$ ]]; then
  die "invalid --version '$VERSION'"
fi

IS_DIST=0
DIST_TMP=""
if [[ -n "$DIST_DIR" ]]; then
  IS_DIST=1
  CREATE_SYMLINK=0
  DIST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/cinder-dist.XXXXXX")"
  PREFIX="$DIST_TMP/cinder-${VERSION}-macos-arm64"
fi

TRACK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cinder-stage-track.XXXXXX")"
cleanup() {
  rm -rf "$TRACK_DIR"
  [[ -z "$DIST_TMP" ]] || rm -rf "$DIST_TMP"
}
trap cleanup EXIT

MACRDNA_PREFIX="$(detect_macrdna_prefix || true)"
if (( ! STAGE_EXISTING )) && [[ -z "$MACRDNA_PREFIX" ]]; then
  die "macrdna SDK not found; install with 'brew install trozzelle/tap/macrdna' or set MACRDNA_HOME"
fi

# ---------------------------------------------------------------------------
# Phase 1: Build (unless --stage-existing)
# ---------------------------------------------------------------------------
if (( ! STAGE_EXISTING )); then
  NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  step "Building Cinder CLI and inference engine (version=$VERSION, jobs=$NCPU)"
  make -C "$ROOT" -j"$NCPU" cli engine serve \
    CINDER_VERSION="$VERSION" \
    MACOS_MIN_VERSION="$MACOS_MIN_VERSION" \
    MACRDNA_PREFIX="$MACRDNA_PREFIX"
  if ! command -v cargo >/dev/null 2>&1 && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  command -v cargo >/dev/null 2>&1 || die "Rust cargo toolchain not found; install Rust (rustup) to build cinder-tui"
  step "Building cinder-tui (cinder top)"
  MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION" make -C "$ROOT" tui \
    CINDER_VERSION="$VERSION" \
    MACOS_MIN_VERSION="$MACOS_MIN_VERSION" \
    MACRDNA_PREFIX="$MACRDNA_PREFIX"
  command -v npm >/dev/null 2>&1 || die "Node.js npm toolchain not found; install Node.js >= 20 to build the embedded Web UI"
  step "Building embedded Web UI (share/cinder/ui)"
  make -C "$ROOT" webui
  if (( WITH_HIP )); then
    step "Compiling R9700 gfx1201 HIP kernels via macrdna-hipcc"
    make -C "$ROOT" engine-hsaco \
      CINDER_VERSION="$VERSION" \
      MACOS_MIN_VERSION="$MACOS_MIN_VERSION" \
      MACRDNA_PREFIX="$MACRDNA_PREFIX"
  fi
fi

# ---------------------------------------------------------------------------
# Phase 2: Stage relocatable prefix
# ---------------------------------------------------------------------------
step "Staging Cinder into $PREFIX"
mkdir -p \
  "$PREFIX/bin" \
  "$PREFIX/libexec/cinder" \
  "$PREFIX/share/cinder/licenses"

track_file() {
  local rt="$1" rel="$2"
  printf '%s\n' "$rel" >> "$TRACK_DIR/${rt}.files"
}

stage_exec() {
  local rt="$1" src="$2" rel="$3"
  [[ -f "$src" ]] || die "missing expected executable: $src"
  mkdir -p "$PREFIX/$(dirname "$rel")"
  install -m 0755 "$src" "$PREFIX/$rel"
  track_file "$rt" "$rel"
}

stage_file() {
  local rt="$1" src="$2" rel="$3"
  [[ -f "$src" ]] || die "missing expected file: $src"
  mkdir -p "$PREFIX/$(dirname "$rel")"
  install -m 0644 "$src" "$PREFIX/$rel"
  track_file "$rt" "$rel"
}

stage_dir_tree() {
  local rt="$1" src_dir="$2" rel_root="$3"
  [[ -d "$src_dir" ]] || die "missing expected directory: $src_dir"
  local f rel
  while IFS= read -r -d '' f; do
    rel="${f#"$src_dir/"}"
    stage_file "$rt" "$f" "$rel_root/$rel"
  done < <(find "$src_dir" -type f -print0 | LC_ALL=C sort -z)
}

rewrite_engine_rpaths() {
  local bin="$1"
  local existing
  while IFS= read -r existing; do
    [[ -n "$existing" ]] || continue
    install_name_tool -delete_rpath "$existing" "$bin"
  done < <(otool -l "$bin" | awk '/cmd LC_RPATH/{f=1} f && $1=="path"{print $2; f=0}')

  local rp
  for rp in \
    "@loader_path/../../lib" \
    "/opt/homebrew/opt/macrdna/libexec/lib" \
    "/opt/macrdna/lib"; do
    install_name_tool -add_rpath "$rp" "$bin"
  done
  codesign --force --sign - "$bin" 2>/dev/null || true
}

stage_exec core "$ROOT/build/cinder" "bin/cinder"

if [[ -x "$ROOT/build/cinder-infer" ]]; then
  stage_exec core "$ROOT/build/cinder-infer" "libexec/cinder/cinder-infer"
  rewrite_engine_rpaths "$PREFIX/libexec/cinder/cinder-infer"
fi
if [[ -x "$ROOT/build/cinder-serve" ]]; then
  stage_exec core "$ROOT/build/cinder-serve" "libexec/cinder/cinder-serve"
  rewrite_engine_rpaths "$PREFIX/libexec/cinder/cinder-serve"
fi
stage_exec core "$ROOT/build/cinder-tui" "libexec/cinder/cinder-tui"
if [[ -f "$ROOT/tools/cinder_dock_agent.py" ]]; then
  stage_exec core "$ROOT/tools/cinder_dock_agent.py" "libexec/cinder/cinder_dock_agent.py"
fi
[[ -f "$ROOT/build/share/cinder/ui/index.html" ]] || die "missing expected Web UI bundle: $ROOT/build/share/cinder/ui/index.html (run 'make webui')"
[[ -f "$ROOT/build/share/cinder/ui/index.html.gz" ]] || die "missing expected pre-gzipped Web UI index: $ROOT/build/share/cinder/ui/index.html.gz (run 'make webui')"
if [[ -e "$PREFIX/share/cinder/ui" ]] && [[ ! "$PREFIX/share/cinder/ui" -ef "$ROOT/build/share/cinder/ui" ]]; then
  rm -rf "$PREFIX/share/cinder/ui"
fi
stage_dir_tree core "$ROOT/build/share/cinder/ui" "share/cinder/ui"

if [[ -f "$ROOT/build/engine/metal_ops.metallib" ]]; then
  stage_file core "$ROOT/build/engine/metal_ops.metallib" "share/cinder/metal_ops.metallib"
fi
if [[ -f "$ROOT/build/engine/metal4_ops.metallib" ]]; then
  stage_file core "$ROOT/build/engine/metal4_ops.metallib" "share/cinder/metal4_ops.metallib"
fi
if (( WITH_HIP )) && [[ -f "$ROOT/build/engine/r9700_ops.hsaco" ]]; then
  stage_file hip "$ROOT/build/engine/r9700_ops.hsaco" "share/cinder/r9700_ops.hsaco"
fi
for cubin in "$ROOT"/build/engine/cuda_sm*_ops.cubin; do
  [[ -f "$cubin" ]] || continue
  stage_file cuda "$cubin" "share/cinder/$(basename "$cubin")"
done

# Licenses
stage_file core "$ROOT/LICENSE" "share/cinder/licenses/LICENSE"
stage_file core "$ROOT/THIRD_PARTY_LICENSES.md" "share/cinder/licenses/THIRD_PARTY_LICENSES.md"
for lic in NCSA-ROCm-Device-Libs.txt Apache-2.0.txt NOTICE-FITQ.txt; do
  if [[ -f "$ROOT/LICENSES/$lic" ]]; then
    stage_file core "$ROOT/LICENSES/$lic" "share/cinder/licenses/$lic"
  fi
done

printf '%s\n' "$VERSION" > "$PREFIX/share/cinder/VERSION"
track_file core "share/cinder/VERSION"

# For local (non-dist) installs where macrdna lives outside the baked system
# LC_RPATHs (/opt/homebrew/opt/macrdna/libexec/lib and /opt/macrdna/lib),
# link <prefix>/lib/libmacrdna_metal.dylib so @loader_path/../../lib resolves it.
if (( ! IS_DIST )) && [[ -n "$MACRDNA_PREFIX" ]] &&
   [[ "$MACRDNA_PREFIX" != "/opt/homebrew/opt/macrdna/libexec" ]] &&
   [[ "$MACRDNA_PREFIX" != "/opt/macrdna" ]] &&
   [[ -f "$MACRDNA_PREFIX/lib/libmacrdna_metal.dylib" ]]; then
  mkdir -p "$PREFIX/lib"
  ln -sfn "$MACRDNA_PREFIX/lib/libmacrdna_metal.dylib" "$PREFIX/lib/libmacrdna_metal.dylib"
  track_file core "lib/libmacrdna_metal.dylib"
fi

# ---------------------------------------------------------------------------
# Phase 3: Verify Mach-O relocatability, unique LC_RPATHs, and deployment target
# ---------------------------------------------------------------------------
version_le() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    split(a, x, "."); split(b, y, ".")
    if (x[1] + 0 != y[1] + 0) exit !(x[1] + 0 < y[1] + 0)
    exit !(x[2] + 0 <= y[2] + 0)
  }'
}

step "Verifying Mach-O relocatability and deployment target (macOS ${MACOS_MIN_VERSION})"
for bin in \
  "$PREFIX/bin/cinder" \
  "$PREFIX/libexec/cinder/cinder-infer" \
  "$PREFIX/libexec/cinder/cinder-serve" \
  "$PREFIX/libexec/cinder/cinder-tui"; do
  [[ -f "$bin" ]] || continue
  bad_deps="$(otool -L "$bin" | awk 'NR > 1 { print $1 }' | grep -v -E '^(/usr/lib/|/System/|@rpath/|@loader_path/|@executable_path/)' || true)"
  if [[ -n "$bad_deps" ]]; then
    die "non-relocatable otool -L dependency in $bin: $bad_deps"
  fi
  if file -b -- "$bin" | grep -q 'dynamically linked shared library'; then
    dylib_id="$(otool -D "$bin" | sed -n '2p')"
    [[ "$dylib_id" == @rpath/* ]] || die "non-@rpath install name in $bin: ${dylib_id:-unset}"
  fi
  rpaths="$(otool -l "$bin" | awk '/cmd LC_RPATH/{f=1} f && $1=="path"{print $2; f=0}')"
  if [[ -n "$rpaths" ]]; then
    bad_rpaths="$(grep -v -E '^(@loader_path/\.\./\.\./lib|/opt/homebrew/opt/macrdna/libexec/lib|/opt/macrdna/lib)$' <<<"$rpaths" || true)"
    if [[ -n "$bad_rpaths" ]]; then
      die "unexpected LC_RPATH in $bin: $bad_rpaths"
    fi
    bin_dir="$(dirname "$bin")"
    is_exec=0
    if file -b -- "$bin" | grep -q 'executable'; then
      is_exec=1
    fi
    dup_rpaths="$(awk -v dir="$bin_dir" -v is_exec="$is_exec" '
      function norm(p,    n, i, out, seg, stack, sp) {
        out = (substr(p, 1, 1) == "/" ? "/" : "")
        n = split(p, seg, "/")
        sp = 0
        for (i = 1; i <= n; i++) {
          if (seg[i] == "" || seg[i] == ".") continue
          if (seg[i] == "..") {
            if (sp > 0 && stack[sp] != "..") sp--
            else if (out == "") stack[++sp] = ".."
          } else {
            stack[++sp] = seg[i]
          }
        }
        for (i = 1; i <= sp; i++) {
          out = (i == 1 ? out stack[i] : out "/" stack[i])
        }
        return (out == "" ? "." : out)
      }
      {
        p = $0
        if (p == "@loader_path" || index(p, "@loader_path/") == 1) {
          p = norm(dir substr(p, length("@loader_path") + 1))
        } else if (is_exec && (p == "@executable_path" || index(p, "@executable_path/") == 1)) {
          p = norm(dir substr(p, length("@executable_path") + 1))
        } else if (substr(p, 1, 1) == "/") {
          p = norm(p)
        }
        if (seen[p]++) print p
      }
    ' <<<"$rpaths")"
    if [[ -n "$dup_rpaths" ]]; then
      die "duplicate resolved LC_RPATH in $bin: $dup_rpaths"
    fi
  fi
  minos="$(otool -l "$bin" | awk '/LC_BUILD_VERSION/{f=1} f && $1=="minos"{print $2; exit}')"
  if [[ -z "$minos" ]] || ! version_le "$minos" "$MACOS_MIN_VERSION"; then
    die "$bin minos is '${minos:-unset}', above macOS $MACOS_MIN_VERSION"
  fi
done
# ---------------------------------------------------------------------------
# Phase 4: Write install.json manifest
# ---------------------------------------------------------------------------
MANIFEST="$PREFIX/share/cinder/install.json"
SOURCE_ROOT_ARG=""
if (( ! IS_DIST )); then
  SOURCE_ROOT_ARG="$ROOT"
fi

python3 - "$MANIFEST" "$VERSION" "$SOURCE_ROOT_ARG" "$TRACK_DIR" <<'PYEOF'
import datetime
import glob
import json
import os
import sys

manifest_path, version, source_root, track_dir = sys.argv[1:5]

runtimes = {}
for fpath in sorted(glob.glob(os.path.join(track_dir, "*.files"))):
    rt_name = os.path.basename(fpath)[:-len(".files")]
    with open(fpath, "r", encoding="utf-8") as fh:
        files = sorted({line.strip() for line in fh if line.strip()})
    runtimes[rt_name] = {
        "version": version,
        "files": files,
    }

out = {
    "version": version,
    "installed_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "runtimes": runtimes,
}
if source_root:
    out["source_root"] = source_root

tmp_path = f"{manifest_path}.tmp.{os.getpid()}"
with open(tmp_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, sort_keys=True)
    fh.write("\n")
os.replace(tmp_path, manifest_path)
PYEOF

# ---------------------------------------------------------------------------
# Phase 5: Symlink or Release Archive
# ---------------------------------------------------------------------------
if (( IS_DIST )); then
  step "Creating release archive in $DIST_DIR"
  mkdir -p "$DIST_DIR"
  ARCHIVE_NAME="cinder-${VERSION}-macos-arm64.tar.gz"
  ARCHIVE_PATH="$DIST_DIR/$ARCHIVE_NAME"
  COPYFILE_DISABLE=1 tar -czf "$ARCHIVE_PATH" -C "$DIST_TMP" "cinder-${VERSION}-macos-arm64"
  (
    cd "$DIST_DIR"
    shasum -a 256 "$ARCHIVE_NAME" > "${ARCHIVE_NAME}.sha256"
    shasum -a 256 "$ARCHIVE_NAME" > "SHA256SUMS"
  )
  echo "    Archive:   $ARCHIVE_PATH"
  echo "    SHA256:    $ARCHIVE_PATH.sha256"
  echo "    Checksums: $DIST_DIR/SHA256SUMS"
else
  if (( CREATE_SYMLINK )) && [[ -x "$PREFIX/bin/cinder" ]]; then
    mkdir -p "$BIN_DIR"
    ln -sf "$PREFIX/bin/cinder" "$BIN_DIR/cinder"
    step "Installed symlink: $BIN_DIR/cinder -> $PREFIX/bin/cinder"
  fi
  step "Cinder staged into $PREFIX"
fi
