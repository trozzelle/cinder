#!/usr/bin/env bash
#
# scripts/install-prefix.sh — single source of truth for building and staging
# Cinder into a relocatable installation prefix or release archive.
#
# Layout under <prefix>:
#   bin/cinder
#   libexec/cinder/{cinderd,cinder-stat,cinder-infer,cinder-serve,...}
#   lib/{libcinder_metal.dylib,libmlg_drm.dylib,libdrm_mlg.dylib,libamdhip64.dylib,...}
#   share/cinder/{VERSION,install.json,licenses/,firmware/amdgpu/,metal_ops.metallib,metal4_ops.metallib,r9700_ops.hsaco,rocm-sysroot/}
#   share/vulkan/icd.d/radeon_icd.json

set -euo pipefail
# Homebrew tools are found for non-interactive shells, but append them so a
# user's virtualenv or custom toolchain earlier on PATH still wins.
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

# Deployment-target floor: every staged Mach-O must run on this macOS or newer.
MACOS_MIN_VERSION="${MACOS_MIN_VERSION:-${MACOSX_DEPLOYMENT_TARGET:-15.0}}"
export MACOS_MIN_VERSION
export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PREFIX="${CINDER_HOME:-$HOME/.local/cinder}"
BIN_DIR="$HOME/.local/bin"
CREATE_SYMLINK=1
EXTRA_CSV=""
ONLY_EXTRA_CSV=""
WITH_HIP=1
NO_DEPS=0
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
  --extra CSV         Extra optional runtimes to build & stage alongside core
                      (hip,hsa,radv,llama-vulkan,loom-serve,dock-agent)
  --only-extra CSV    Build & stage only the specified optional runtimes into prefix
  --no-hip            Skip building/staging the ROCm HIP 7 runtime during full install
  --no-deps           Do not auto-install missing Homebrew dependencies
  --stage-existing    Stage already-built artifacts from build/ without rebuilding
  --dist-dir DIR      Produce clean release archive in DIR (omits source_root)
  --version VER       Override version string (default: git describe or 0.1.0-dev)
  -h, --help          Show this help
EOF
}

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'install-prefix: error: %s\n' "$*" >&2; exit 1; }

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
    --no-symlink)     CREATE_SYMLINK=0; shift ;;
    --extra)          require_arg "$1" $#; EXTRA_CSV="$2"; shift 2 ;;
    --only-extra)     require_arg "$1" $#; ONLY_EXTRA_CSV="$2"; shift 2 ;;
    --no-hip)         WITH_HIP=0; shift ;;
    --no-deps)        NO_DEPS=1; shift ;;
    --stage-existing) STAGE_EXISTING=1; shift ;;
    --dist-dir)       require_arg "$1" $#; DIST_DIR="$2"; shift 2 ;;
    --version)        require_arg "$1" $#; VERSION="$2"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                die "unknown option: $1" ;;
  esac
done

if [[ -n "$EXTRA_CSV" && -n "$ONLY_EXTRA_CSV" ]]; then
  die "--extra and --only-extra cannot be combined"
fi

if [[ -z "$VERSION" ]]; then
  VERSION="$(git -C "$ROOT" describe --tags --always 2>/dev/null || echo "0.1.0-dev")"
fi

SELECTED_EXTRAS=()
add_extra_unique() {
  local item="$1"
  [[ -n "$item" ]] || return 0
  is_known_extra "$item" || die "unknown optional runtime: '$item' (expected hip,hsa,radv,llama-vulkan,loom-serve,dock-agent)"
  local cur
  for cur in "${SELECTED_EXTRAS[@]+"${SELECTED_EXTRAS[@]}"}"; do
    [[ "$cur" == "$item" ]] && return 0
  done
  SELECTED_EXTRAS+=("$item")
}

parse_csv_extras() {
  local csv="$1"
  local IFS=','
  local raw trimmed
  for raw in $csv; do
    trimmed="${raw#"${raw%%[![:space:]]*}"}"
    trimmed="${trimmed%"${trimmed##*[![:space:]]}"}"
    [[ -n "$trimmed" ]] && add_extra_unique "$trimmed"
  done
}

STAGE_CORE=1
if [[ -n "$ONLY_EXTRA_CSV" ]]; then
  STAGE_CORE=0
  WITH_HIP=0
  CREATE_SYMLINK=0
  parse_csv_extras "$ONLY_EXTRA_CSV"
  [[ ${#SELECTED_EXTRAS[@]} -gt 0 ]] || die "--only-extra requires at least one runtime name"
else
  if (( WITH_HIP )); then
    add_extra_unique "hip"
  fi
  if [[ -n "$EXTRA_CSV" ]]; then
    parse_csv_extras "$EXTRA_CSV"
  fi
fi

# llama-vulkan requires radv ICD as well.
for _e in "${SELECTED_EXTRAS[@]+"${SELECTED_EXTRAS[@]}"}"; do
  if [[ "$_e" == "llama-vulkan" ]]; then
    add_extra_unique "radv"
  fi
done

has_extra() {
  local target="$1"
  local cur
  for cur in "${SELECTED_EXTRAS[@]+"${SELECTED_EXTRAS[@]}"}"; do
    [[ "$cur" == "$target" ]] && return 0
  done
  return 1
}

DIST_TMP=""
cleanup() {
  if [[ -n "$DIST_TMP" && -d "$DIST_TMP" ]]; then
    rm -rf "$DIST_TMP"
  fi
}
trap cleanup EXIT

IS_DIST=0
if [[ -n "$DIST_DIR" ]]; then
  IS_DIST=1
  CREATE_SYMLINK=0
  DIST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/cinder-dist.XXXXXX")"
  PREFIX="$DIST_TMP/cinder-${VERSION}-macos-arm64"
fi

# Ensure Homebrew packages needed by the selected extras before building them.
ensure_brew_formulas() {
  command -v brew >/dev/null 2>&1 || return 0
  local wanted=()
  if has_extra "hip"; then
    wanted+=(cmake ninja llvm@22 lld@22)
  fi
  if has_extra "radv"; then
    wanted+=(meson ninja pkg-config glslang)
  fi
  if has_extra "llama-vulkan"; then
    wanted+=(cmake shaderc vulkan-headers vulkan-loader)
  fi
  if has_extra "loom-serve"; then
    wanted+=(cmake ninja)
    if ! command -v pnpm >/dev/null 2>&1 && ! command -v npm >/dev/null 2>&1; then
      wanted+=(node)
    fi
  fi
  [[ ${#wanted[@]} -gt 0 ]] || return 0

  local missing=()
  local pkg seen
  for pkg in "${wanted[@]}"; do
    seen=0
    for cur in "${missing[@]+"${missing[@]}"}"; do
      [[ "$cur" == "$pkg" ]] && seen=1
    done
    (( seen == 0 )) || continue
    if ! brew list --formula "$pkg" >/dev/null 2>&1; then
      missing+=("$pkg")
    fi
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    step "Installing missing Homebrew dependencies: ${missing[*]}"
    brew install "${missing[@]}"
  fi
}

if (( NO_DEPS == 0 && STAGE_EXISTING == 0 )); then
  ensure_brew_formulas
fi

# ---------------------------------------------------------------------------
# Phase 1: Build requested components (unless --stage-existing)
# ---------------------------------------------------------------------------
if (( STAGE_EXISTING == 0 )); then
  bash "$ROOT/scripts/fetch-mac-linuxgpu.sh"
  # --only-extra skips the core build, which is what normally bootstraps the
  # mac_linuxgpu DRM UAPI headers the extras compile against.
  if (( STAGE_CORE == 0 )) &&
     { has_extra "hip" || has_extra "radv" || has_extra "llama-vulkan" || has_extra "loom-serve"; } &&
     [[ ! -f "$ROOT/third_party/mac_linuxgpu/third_party/linux/include/uapi/drm/drm.h" ]]; then
    step "Bootstrapping mac_linuxgpu DRM UAPI headers"
    bash "$ROOT/third_party/mac_linuxgpu/scripts/bootstrap.sh" --skip-firmware --from-make
  fi
  NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
  if (( STAGE_CORE )); then
    step "Building core Cinder binaries and libraries"
    make -C "$ROOT" -j "$NCPU" lib-cinder
    make -C "$ROOT" -j "$NCPU" cli cinderd cinder-stat metal engine serve
  fi
  if has_extra "hip"; then
    step "Building ROCm HIP 7 runtime, ROCm sysroot, and R9700 HSACO kernels"
    make -C "$ROOT" hip
    make -C "$ROOT" engine-hsaco
  fi
  if has_extra "hsa"; then
    step "Building zero-SIP HSA runtime"
    make -C "$ROOT" -j "$NCPU" hsa
  fi
  if has_extra "radv"; then
    step "Building Mesa RADV Vulkan ICD"
    make -C "$ROOT" radv
  fi
  if has_extra "llama-vulkan"; then
    step "Building llama.cpp Vulkan binaries"
    make -C "$ROOT" llama-vulkan
  fi
  if has_extra "loom-serve"; then
    step "Building ROCm/hrx-system loom-serve"
    make -C "$ROOT" loom-serve
  fi
fi

# ---------------------------------------------------------------------------
# Phase 2: Stage files into <prefix>
# ---------------------------------------------------------------------------
mkdir -p "$PREFIX/bin" "$PREFIX/libexec/cinder" "$PREFIX/lib" "$PREFIX/share/cinder"

# Track staged relative paths per runtime in temp list files for manifest update.
TRACK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cinder-track.XXXXXX")"
orig_cleanup() {
  rm -rf "$TRACK_DIR"
  if [[ -n "$DIST_TMP" && -d "$DIST_TMP" ]]; then
    rm -rf "$DIST_TMP"
  fi
}
trap orig_cleanup EXIT

record_file() {
  local rt="$1"
  local rel="$2"
  printf '%s\n' "$rel" >> "$TRACK_DIR/${rt}.files"
}

stage_exec() {
  local rt="$1"
  local src="$2"
  local rel="$3"
  local dst="$PREFIX/$rel"
  mkdir -p "$(dirname "$dst")"
  install -m 755 "$src" "$dst"
  record_file "$rt" "$rel"
}

stage_file() {
  local rt="$1"
  local src="$2"
  local rel="$3"
  local dst="$PREFIX/$rel"
  mkdir -p "$(dirname "$dst")"
  install -m 644 "$src" "$dst"
  record_file "$rt" "$rel"
}

stage_libdrm_mlg_for() {
  local rt="$1"
  local libdir="$ROOT/build/libdrm-mlg/lib"
  if [[ -f "$libdir/libmlg_drm.dylib" ]]; then
    stage_exec "$rt" "$libdir/libmlg_drm.dylib" "lib/libmlg_drm.dylib"
  fi
  if [[ -f "$libdir/libdrm_mlg.dylib" ]]; then
    stage_exec "$rt" "$libdir/libdrm_mlg.dylib" "lib/libdrm_mlg.dylib"
  fi
}

# Print each LC_RPATH of a Mach-O, one per line. Paths may contain spaces, so
# only the trailing " (offset N)" is stripped.
macho_rpaths() {
  otool -l "$1" | awk '
    /cmd LC_RPATH/ { f = 1; next }
    f && /^[[:space:]]*path / {
      sub(/^[[:space:]]*path /, "")
      sub(/ \(offset [0-9]+\)$/, "")
      print
      f = 0
    }'
}

# Print each library a Mach-O links, one per line, starting at otool -L line
# $2 (default 2: the first line is the file name; for dylibs line 2 is the
# dylib's own install name). Paths may contain spaces, so only the trailing
# " (compatibility version ...)" is stripped.
macho_deps() {
  otool -L "$1" | sed -n "${2:-2},\$p" | sed -E 's/^[[:space:]]+//; s/ \(compatibility version .*$//'
}

# Print the minimum macOS version a Mach-O declares (LC_BUILD_VERSION minos or
# legacy LC_VERSION_MIN_MACOSX version); empty when it declares none.
macho_minos() {
  otool -l "$1" | awk '
    /cmd LC_BUILD_VERSION/ { b = 1; v = 0; next }
    /cmd LC_VERSION_MIN_MACOSX/ { v = 1; b = 0; next }
    b && !found && $1 == "minos" { found = $2 }
    v && !found && $1 == "version" { found = $2 }
    END { if (found) print found }'
}

# True when dotted version $1 <= $2, comparing major.minor numerically.
version_le() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    split(a, x, "."); split(b, y, ".")
    if (x[1] + 0 != y[1] + 0) exit !(x[1] + 0 < y[1] + 0)
    exit !(x[2] + 0 <= y[2] + 0)
  }'
}

relocate_macho() {
  local target="$1"
  local kind="$2"               # bin | libexec | dylib
  local is_external="${3:-0}"   # 1 for prebuilt third-party loaders (Homebrew/VULKAN_SDK)
  [[ -f "$target" && ! -L "$target" ]] || return 0
  if ! file -b "$target" | grep -q "Mach-O"; then
    return 0
  fi

  local base
  base="$(basename "$target")"

  local desired_rpath=""
  case "$kind" in
    dylib)   desired_rpath="@loader_path" ;;
    bin)     desired_rpath="@executable_path/../lib" ;;
    libexec) desired_rpath="@executable_path/../../lib" ;;
    *)       die "relocate_macho: unknown kind '$kind'" ;;
  esac

  local modified=0
  local has_desired_rpath=0

  # Strip non-desired LC_RPATH entries (build-tree or Homebrew rpaths).
  local rpath
  while IFS= read -r rpath; do
    [[ -n "$rpath" ]] || continue
    if [[ "$rpath" == "$desired_rpath" ]]; then
      has_desired_rpath=1
      continue
    fi
    install_name_tool -delete_rpath "$rpath" "$target" 2>/dev/null || true
    modified=1
  done < <(macho_rpaths "$target")

  # Rewrite any non-system, non-@ library load paths that match a dylib in $PREFIX/lib.
  local dep dep_base
  local uses_rpath=0
  local start_dep_line=2
  if [[ "$kind" == "dylib" ]]; then
    start_dep_line=3
  fi
  while IFS= read -r dep; do
    [[ -n "$dep" ]] || continue
    case "$dep" in
      @rpath/*)
        uses_rpath=1
        continue
        ;;
      /usr/lib/*|/System/*|@loader_path/*|@executable_path/*)
        continue
        ;;
    esac
    dep_base="$(basename "$dep")"
    if [[ -e "$PREFIX/lib/$dep_base" ]]; then
      install_name_tool -change "$dep" "@rpath/$dep_base" "$target"
      uses_rpath=1
      modified=1
    fi
  done < <(macho_deps "$target" "$start_dep_line")

  if [[ "$kind" == "dylib" ]]; then
    local desired_id="@rpath/$base"
    if [[ "$base" == "libhsa-runtime64.0.1.0.dylib" ]]; then
      desired_id="@rpath/libhsa-runtime64.1.dylib"
    fi
    local current_id
    current_id="$(otool -D "$target" | sed -n '2p')"
    if [[ "$current_id" != "$desired_id" ]]; then
      install_name_tool -id "$desired_id" "$target"
      modified=1
    fi
    if (( has_desired_rpath == 0 )); then
      install_name_tool -add_rpath "$desired_rpath" "$target"
      modified=1
    fi
  elif (( uses_rpath && has_desired_rpath == 0 )); then
    install_name_tool -add_rpath "$desired_rpath" "$target"
    modified=1
  fi

  if (( modified )); then
    codesign --force --sign - "$target" >/dev/null 2>&1
  fi

  # Verify otool -L has no foreign or build-tree library paths.
  local start_line=2
  if [[ "$kind" == "dylib" ]]; then
    start_line=3
  fi
  local bad=""
  while IFS= read -r dep; do
    [[ -n "$dep" ]] || continue
    case "$dep" in
      /usr/lib/*|/System/*|@rpath/*|@loader_path/*|@executable_path/*)
        continue
        ;;
    esac
    bad+="${dep}"$'\n'
  done < <(macho_deps "$target" "$start_line")

  if [[ -n "$bad" ]]; then
    printf 'install-prefix: foreign/build-tree library paths in %s:\n%s' "$target" "$bad" >&2
    exit 1
  fi

  # Verify no LC_RPATH points outside @executable_path / @loader_path.
  local bad_rpath=""
  while IFS= read -r rpath; do
    [[ -n "$rpath" ]] || continue
    case "$rpath" in
      @executable_path/*|@loader_path|@loader_path/*)
        continue
        ;;
      *)
        bad_rpath+="${rpath}"$'\n'
        ;;
    esac
  done < <(macho_rpaths "$target")

  if [[ -n "$bad_rpath" ]]; then
    printf 'install-prefix: non-relocatable LC_RPATH in %s:\n%s' "$target" "$bad_rpath" >&2
    exit 1
  fi

  # Verify the binary still loads on the deployment-target floor: a build
  # against a newer SDK without an explicit target records that SDK as minos.
  if [[ "${CINDER_SKIP_MINOS_CHECK:-0}" != "1" ]] && (( is_external == 0 || IS_DIST == 1 )); then
    local minos
    minos="$(macho_minos "$target")"
    [[ -n "$minos" ]] ||
      die "$target declares no minimum macOS version (expected <= $MACOS_MIN_VERSION)"
    if ! version_le "$minos" "$MACOS_MIN_VERSION"; then
      if (( is_external )); then
        die "$target (prebuilt external library) requires macOS $minos, above release target $MACOS_MIN_VERSION (set CINDER_SKIP_MINOS_CHECK=1 to bypass)"
      fi
      die "$target requires macOS $minos, above the deployment target $MACOS_MIN_VERSION (stale build? rebuild it with MACOS_MIN_VERSION=$MACOS_MIN_VERSION, or set CINDER_SKIP_MINOS_CHECK=1 to bypass)"
    fi
  fi
}

# Vulkan loader basenames already staged during this run (reinstalling into an
# existing prefix must restage, record, and relocate them again).
STAGED_VK_LOADERS=()

vk_loader_staged() {
  local want="$1" have
  for have in "${STAGED_VK_LOADERS[@]+"${STAGED_VK_LOADERS[@]}"}"; do
    [[ "$have" == "$want" ]] && return 0
  done
  return 1
}

# Bundle the Vulkan loader a staged llama-vulkan binary links against (any
# Homebrew prefix, /usr/local, or $VULKAN_SDK) into $PREFIX/lib so the prefix stays relocatable.
# relocate_macho later rewrites the load command to @rpath/<basename>.
# $2 is the directory of the original (pre-staging) binary, against which
# @executable_path / @loader_path rpaths are expanded.
stage_vulkan_loader_for() {
  local target="$1"
  local src_dir="$2"
  local sdk="${VULKAN_SDK:-}"
  sdk="${sdk%/}"
  local dep base resolved rp candidate
  local hb="${HOMEBREW_PREFIX:-}"
  hb="${hb%/}"
  if [[ -z "$hb" ]] && command -v brew >/dev/null 2>&1; then
    hb="$(brew --prefix 2>/dev/null || true)"
  fi
  local -a rpaths=()
  while IFS= read -r rp; do
    [[ -n "$rp" ]] || continue
    case "$rp" in
      @executable_path|@loader_path) rp="$src_dir" ;;
      @executable_path/*) rp="$src_dir/${rp#@executable_path/}" ;;
      @loader_path/*) rp="$src_dir/${rp#@loader_path/}" ;;
    esac
    rpaths+=("$rp")
  done < <(macho_rpaths "$target")

  while IFS= read -r dep; do
    [[ -n "$dep" ]] || continue
    resolved=""
    case "$dep" in
      @rpath/libvulkan*.dylib)
        base="$(basename "$dep")"
        for rp in "${rpaths[@]+"${rpaths[@]}"}"; do
          candidate="$rp/$base"
          if [[ -f "$candidate" ]]; then resolved="$candidate"; break; fi
        done
        ;;
      /opt/homebrew/*/libvulkan*.dylib|/usr/local/*/libvulkan*.dylib)
        resolved="$dep"
        ;;
      *)
        if [[ -n "$hb" && "$dep" == "$hb"/*/libvulkan*.dylib ]]; then
          resolved="$dep"
        elif [[ -n "$sdk" && "$dep" == "$sdk"/*/libvulkan*.dylib ]]; then
          resolved="$dep"
        fi
        ;;
    esac
    [[ -n "$resolved" ]] || continue
    base="$(basename "$dep")"
    vk_loader_staged "$base" && continue
    [[ -f "$resolved" ]] || die "Vulkan loader $dep (needed by $(basename "$target")) not found"
    stage_exec "llama-vulkan" "$resolved" "lib/$base"
    RELOC_EXTERNAL_DYLIBS+=("$PREFIX/lib/$base")
    STAGED_VK_LOADERS+=("$base")
  done < <(macho_deps "$target")
}

RELOC_BINS=()
RELOC_LIBEXEC=()
RELOC_DYLIBS=()
RELOC_EXTERNAL_DYLIBS=()

if (( STAGE_CORE )); then
  step "Staging core Cinder into $PREFIX"
  [[ -x "$ROOT/build/cinder" ]] || die "$ROOT/build/cinder not found (build with: make cli)"
  stage_exec "core" "$ROOT/build/cinder" "bin/cinder"
  RELOC_BINS+=("$PREFIX/bin/cinder")

  for bin in cinderd cinder-stat cinder-infer cinder-serve; do
    if [[ -x "$ROOT/build/$bin" ]]; then
      stage_exec "core" "$ROOT/build/$bin" "libexec/cinder/$bin"
      RELOC_LIBEXEC+=("$PREFIX/libexec/cinder/$bin")
    elif (( STAGE_EXISTING == 0 )); then
      die "expected built binary missing: $ROOT/build/$bin"
    fi
  done

  if [[ -f "$ROOT/build/metal/libcinder_metal.dylib" ]]; then
    stage_exec "core" "$ROOT/build/metal/libcinder_metal.dylib" "lib/libcinder_metal.dylib"
    RELOC_DYLIBS+=("$PREFIX/lib/libcinder_metal.dylib")
  elif (( STAGE_EXISTING == 0 )); then
    die "expected built library missing: $ROOT/build/metal/libcinder_metal.dylib"
  fi

  if [[ -f "$ROOT/build/engine/metal_ops.metallib" ]]; then
    stage_file "core" "$ROOT/build/engine/metal_ops.metallib" "share/cinder/metal_ops.metallib"
  fi
  if [[ -f "$ROOT/build/engine/metal4_ops.metallib" ]]; then
    stage_file "core" "$ROOT/build/engine/metal4_ops.metallib" "share/cinder/metal4_ops.metallib"
  fi

  rm -rf "$PREFIX/share/cinder/licenses"
  mkdir -p "$PREFIX/share/cinder/licenses"
  if [[ -f "$ROOT/LICENSE" ]]; then
    stage_file "core" "$ROOT/LICENSE" "share/cinder/licenses/LICENSE"
  else
    die "missing repository LICENSE file: $ROOT/LICENSE"
  fi
  if [[ -f "$ROOT/THIRD_PARTY_LICENSES.md" ]]; then
    stage_file "core" "$ROOT/THIRD_PARTY_LICENSES.md" "share/cinder/licenses/THIRD_PARTY_LICENSES.md"
  else
    die "missing THIRD_PARTY_LICENSES.md: $ROOT/THIRD_PARTY_LICENSES.md"
  fi
  if [[ -d "$ROOT/LICENSES" ]]; then
    for lf in "$ROOT/LICENSES"/*; do
      [[ -f "$lf" ]] || continue
      stage_file "core" "$lf" "share/cinder/licenses/$(basename "$lf")"
    done
  fi

  fw_src="$ROOT/third_party/mac_linuxgpu/build/firmware/amdgpu"
  if [[ -d "$fw_src" ]]; then
    fw_staged=0
    rm -rf "$PREFIX/share/cinder/firmware/amdgpu"
    mkdir -p "$PREFIX/share/cinder/firmware/amdgpu"
    while IFS= read -r -d '' f; do
      rel="${f#"$fw_src/"}"
      stage_file "core" "$f" "share/cinder/firmware/amdgpu/$rel"
      fw_staged=$((fw_staged + 1))
    done < <(find "$fw_src" -type f -name '*.bin' -print0)
    for meta_f in LICENSE.amdgpu WHENCE; do
      if [[ -f "$fw_src/$meta_f" ]]; then
        stage_file "core" "$fw_src/$meta_f" "share/cinder/firmware/amdgpu/$meta_f"
      fi
    done
    if (( fw_staged == 0 )) && { (( STAGE_EXISTING == 0 )) || [[ -x "$ROOT/build/cinderd" ]]; }; then
      die "no AMD firmware .bin files found in $fw_src (run 'make lib-cinder')"
    fi
  elif (( STAGE_EXISTING == 0 )) || [[ -x "$ROOT/build/cinderd" ]]; then
    die "AMD firmware directory missing: $fw_src (run 'make lib-cinder')"
  fi

  printf '%s\n' "$VERSION" > "$PREFIX/share/cinder/VERSION"
  record_file "core" "share/cinder/VERSION"
fi

if has_extra "hip"; then
  step "Staging HIP 7 runtime into $PREFIX"
  stage_libdrm_mlg_for "hip"
  [[ -f "$PREFIX/lib/libmlg_drm.dylib" ]] && RELOC_DYLIBS+=("$PREFIX/lib/libmlg_drm.dylib")
  [[ -f "$PREFIX/lib/libdrm_mlg.dylib" ]] && RELOC_DYLIBS+=("$PREFIX/lib/libdrm_mlg.dylib")

  hip_lib="$ROOT/build/hip/libamdhip64.dylib"
  [[ -e "$hip_lib" ]] || hip_lib="$ROOT/third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib"
  if [[ -e "$hip_lib" ]]; then
    stage_exec "hip" "$hip_lib" "lib/libamdhip64.dylib"
    ln -sf "libamdhip64.dylib" "$PREFIX/lib/libamdhip64.7.dylib"
    record_file "hip" "lib/libamdhip64.7.dylib"
    RELOC_DYLIBS+=("$PREFIX/lib/libamdhip64.dylib")
  elif (( STAGE_EXISTING == 0 )); then
    die "libamdhip64.dylib not found"
  fi

  hrx_info="$ROOT/build/hip/hrx-info"
  [[ -x "$hrx_info" ]] || hrx_info="$ROOT/third_party/hrx-system/build-cinder/libhrx/tools/hrx-info"
  if [[ -x "$hrx_info" ]]; then
    stage_exec "hip" "$hrx_info" "libexec/cinder/hrx-info"
    RELOC_LIBEXEC+=("$PREFIX/libexec/cinder/hrx-info")
  fi

  if [[ -f "$ROOT/build/engine/r9700_ops.hsaco" ]]; then
    stage_file "hip" "$ROOT/build/engine/r9700_ops.hsaco" "share/cinder/r9700_ops.hsaco"
  elif (( STAGE_EXISTING == 0 )); then
    die "r9700_ops.hsaco not found"
  fi

  if [[ -d "$ROOT/build/rocm-sysroot" ]]; then
    rm -rf "$PREFIX/share/cinder/rocm-sysroot"
    cp -R "$ROOT/build/rocm-sysroot" "$PREFIX/share/cinder/rocm-sysroot"
    hipcc_shim="$PREFIX/share/cinder/rocm-sysroot/opt/rocm-7.0.0/bin/hipcc"
    mkdir -p "$(dirname "$hipcc_shim")"
    rm -f "$hipcc_shim"
    cat > "$hipcc_shim" <<'SHIM'
#!/usr/bin/env bash
# Resolve the prefix even when invoked through chained relative symlinks.
SELF="$0"
while [[ -L "$SELF" ]]; do
  DIR="$(cd -P "$(dirname "$SELF")" && pwd)"
  TARGET="$(readlink "$SELF")"
  if [[ "$TARGET" == /* ]]; then
    SELF="$TARGET"
  else
    SELF="$DIR/$TARGET"
  fi
done
PREFIX_DIR="$(cd -P "$(dirname "$SELF")/../../../../../.." && pwd)"
exec "$PREFIX_DIR/bin/cinder" hipcc "$@"
SHIM
    chmod 755 "$hipcc_shim"
    record_file "hip" "share/cinder/rocm-sysroot"
  fi
fi

if has_extra "hsa"; then
  step "Staging HSA runtime into $PREFIX"
  hsa_lib="$ROOT/build/hsa/libhsa-runtime64.0.1.0.dylib"
  if [[ -f "$hsa_lib" ]]; then
    stage_exec "hsa" "$hsa_lib" "lib/libhsa-runtime64.0.1.0.dylib"
    ln -sf "libhsa-runtime64.0.1.0.dylib" "$PREFIX/lib/libhsa-runtime64.1.dylib"
    ln -sf "libhsa-runtime64.1.dylib" "$PREFIX/lib/libhsa-runtime64.dylib"
    record_file "hsa" "lib/libhsa-runtime64.1.dylib"
    record_file "hsa" "lib/libhsa-runtime64.dylib"
    RELOC_DYLIBS+=("$PREFIX/lib/libhsa-runtime64.0.1.0.dylib")
  elif (( STAGE_EXISTING == 0 )); then
    die "libhsa-runtime64.0.1.0.dylib not found"
  fi
fi

if has_extra "radv"; then
  step "Staging Mesa RADV Vulkan ICD into $PREFIX"
  radv_prefix="$ROOT/build/radv/install"
  if [[ -f "$radv_prefix/lib/libvulkan_radeon.dylib" ]]; then
    stage_exec "radv" "$radv_prefix/lib/libvulkan_radeon.dylib" "lib/libvulkan_radeon.dylib"
    RELOC_DYLIBS+=("$PREFIX/lib/libvulkan_radeon.dylib")
  elif (( STAGE_EXISTING == 0 )); then
    die "libvulkan_radeon.dylib not found"
  fi
  if [[ -f "$radv_prefix/lib/libmlg_drm.dylib" ]]; then
    stage_exec "radv" "$radv_prefix/lib/libmlg_drm.dylib" "lib/libmlg_drm.dylib"
    RELOC_DYLIBS+=("$PREFIX/lib/libmlg_drm.dylib")
  fi
  if [[ -f "$radv_prefix/lib/libdrm_mlg.dylib" ]]; then
    stage_exec "radv" "$radv_prefix/lib/libdrm_mlg.dylib" "lib/libdrm_mlg.dylib"
    RELOC_DYLIBS+=("$PREFIX/lib/libdrm_mlg.dylib")
  fi
  if [[ -f "$radv_prefix/share/vulkan/icd.d/radeon_icd.json" ]]; then
    stage_file "radv" "$radv_prefix/share/vulkan/icd.d/radeon_icd.json" "share/vulkan/icd.d/radeon_icd.json"
    python3 - "$PREFIX/share/vulkan/icd.d/radeon_icd.json" <<'PYICD'
import json, os, sys
p = sys.argv[1]
with open(p, "r", encoding="utf-8") as fh:
    doc = json.load(fh)
if isinstance(doc, dict) and isinstance(doc.get("ICD"), dict):
    doc["ICD"]["library_path"] = "../../../lib/libvulkan_radeon.dylib"
tmp = f"{p}.tmp.{os.getpid()}"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=4)
    fh.write("\n")
os.replace(tmp, p)
PYICD
  elif (( STAGE_EXISTING == 0 )); then
    die "radeon_icd.json not found"
  fi
fi

if has_extra "llama-vulkan"; then
  step "Staging llama.cpp Vulkan binaries into $PREFIX"
  lv_bin="$ROOT/build/llama-vulkan/bin"
  for b in llama-bench llama-completion test-backend-ops test-backend-sched-inputs; do
    if [[ -x "$lv_bin/$b" ]]; then
      stage_exec "llama-vulkan" "$lv_bin/$b" "libexec/cinder/$b"
      RELOC_LIBEXEC+=("$PREFIX/libexec/cinder/$b")
      stage_vulkan_loader_for "$PREFIX/libexec/cinder/$b" "$lv_bin"
    elif (( STAGE_EXISTING == 0 )); then
      die "llama-vulkan binary missing: $lv_bin/$b"
    fi
  done
fi

if has_extra "loom-serve"; then
  step "Staging loom-serve and amdf-info into $PREFIX"
  stage_libdrm_mlg_for "loom-serve"
  [[ -f "$PREFIX/lib/libmlg_drm.dylib" ]] && RELOC_DYLIBS+=("$PREFIX/lib/libmlg_drm.dylib")
  [[ -f "$PREFIX/lib/libdrm_mlg.dylib" ]] && RELOC_DYLIBS+=("$PREFIX/lib/libdrm_mlg.dylib")

  hrx_build="$ROOT/third_party/hrx-system/build-cinder"
  for spec in \
    "loom-serve:$hrx_build/loom/src/loom/tools/loom-serve/loom-serve" \
    "amdf-info:$hrx_build/libamdf/tool/amdf-info/amdf-info"; do
    name="${spec%%:*}"
    path="${spec#*:}"
    if [[ -x "$path" ]]; then
      stage_exec "loom-serve" "$path" "libexec/cinder/$name"
      RELOC_LIBEXEC+=("$PREFIX/libexec/cinder/$name")
    elif (( STAGE_EXISTING == 0 )); then
      die "$name not found at $path"
    fi
  done
fi

if has_extra "dock-agent"; then
  step "Staging dock-agent into $PREFIX"
  if [[ -f "$ROOT/tools/cinder_dock_agent.py" ]]; then
    stage_exec "dock-agent" "$ROOT/tools/cinder_dock_agent.py" "libexec/cinder/cinder_dock_agent.py"
  else
    die "missing $ROOT/tools/cinder_dock_agent.py"
  fi
fi

# ---------------------------------------------------------------------------
# Phase 3: Relocate Mach-O rpaths/install names, ad-hoc sign, and verify
# ---------------------------------------------------------------------------
step "Relocating Mach-O rpaths, ad-hoc signing, and verifying otool -L"
for dylib in "${RELOC_DYLIBS[@]+"${RELOC_DYLIBS[@]}"}"; do
  relocate_macho "$dylib" "dylib" 0
done
for dylib in "${RELOC_EXTERNAL_DYLIBS[@]+"${RELOC_EXTERNAL_DYLIBS[@]}"}"; do
  relocate_macho "$dylib" "dylib" 1
done
for bin in "${RELOC_BINS[@]+"${RELOC_BINS[@]}"}"; do
  relocate_macho "$bin" "bin"
done
for bin in "${RELOC_LIBEXEC[@]+"${RELOC_LIBEXEC[@]}"}"; do
  relocate_macho "$bin" "libexec"
done
echo "    all staged Mach-O artifacts verified relocatable"

# ---------------------------------------------------------------------------
# Phase 4: Write/merge <prefix>/share/cinder/install.json
# ---------------------------------------------------------------------------
MANIFEST="$PREFIX/share/cinder/install.json"
SOURCE_ROOT_ARG=""
if (( IS_DIST == 0 )); then
  SOURCE_ROOT_ARG="$ROOT"
fi

python3 - "$MANIFEST" "$VERSION" "$SOURCE_ROOT_ARG" "$TRACK_DIR" <<'PYEOF'
import datetime
import glob
import json
import os
import sys

manifest_path, version, source_root, track_dir = sys.argv[1:5]

data = {}
if os.path.isfile(manifest_path):
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            if isinstance(loaded, dict):
                data = loaded
    except (OSError, ValueError):
        data = {}

runtimes = data.get("runtimes")
if not isinstance(runtimes, dict):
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
