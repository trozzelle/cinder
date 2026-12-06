#!/usr/bin/env bash
#
# scripts/build-llama-vulkan.sh — build pinned llama.cpp (b11379 +
# sched-staged-inputs.patch) with GGML_VULKAN=ON (Metal/BLAS off) to run
# on Cinder's zero-SIP RADV Vulkan ICD over cinderd.

set -euo pipefail
# Homebrew tools are found for non-interactive shells, but append them so a
# user's virtualenv or custom toolchain earlier on PATH still wins.
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

MACOS_MIN_VERSION="${MACOS_MIN_VERSION:-${MACOSX_DEPLOYMENT_TARGET:-15.0}}"
export MACOS_MIN_VERSION
export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
MLG="$ROOT/third_party/mac_linuxgpu"
# Portable by default; set GGML_NATIVE=ON for a host-tuned local build.
GGML_NATIVE="${GGML_NATIVE:-OFF}"

reconfigure=0
for arg in "$@"; do
  case "$arg" in
    --reconfigure) reconfigure=1 ;;
    -h|--help)
      echo "Usage: $0 [--reconfigure]"
      exit 0
      ;;
    *)
      echo "build-llama-vulkan: unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
die() { printf '\nbuild-llama-vulkan: error: %s\n' "$*" >&2; exit 1; }

# True when an existing CMake cache was configured for a different deployment
# target than the one requested now.
cache_target_mismatch() {
  local cache="$1" cached
  [[ -f "$cache" ]] || return 1
  cached="$(sed -n 's/^CMAKE_OSX_DEPLOYMENT_TARGET:STRING=//p' "$cache" | head -n 1)"
  [[ "$cached" != "$MACOS_MIN_VERSION" ]]
}

SRC="$MLG/third_party/llama.cpp"
BUILD="$ROOT/build/llama-vulkan"
ICD="$ROOT/build/radv/install/share/vulkan/icd.d/radeon_icd.json"

command -v cmake >/dev/null || die "cmake not found (brew install cmake)"
command -v glslc >/dev/null || [[ -x "${VULKAN_SDK:-/nonexistent}/bin/glslc" ]] ||
  die "glslc not found (brew install shaderc)"

vk_args=()
if [[ -n "${VULKAN_SDK:-}" ]]; then
  vk_args+=(-DVulkan_INCLUDE_DIR="$VULKAN_SDK/include" -DVulkan_LIBRARY="$VULKAN_SDK/lib/libvulkan.dylib")
  [[ -x "$VULKAN_SDK/bin/glslc" ]] && vk_args+=(-DVulkan_GLSLC_EXECUTABLE="$VULKAN_SDK/bin/glslc")
elif brew_prefix="$(brew --prefix 2>/dev/null)" && [[ -f "$brew_prefix/lib/libvulkan.dylib" ]]; then
  [[ -f "$brew_prefix/include/vulkan/vulkan.h" ]] ||
    die "Vulkan headers not found (brew install vulkan-headers)"
  vk_args+=(-DVulkan_INCLUDE_DIR="$brew_prefix/include" -DVulkan_LIBRARY="$brew_prefix/lib/libvulkan.dylib")
else
  die "Vulkan loader not found (brew install vulkan-loader vulkan-headers)"
fi

bash "$ROOT/scripts/fetch-mac-linuxgpu.sh"

step "llama.cpp checkout + sched-staged-inputs.patch"
bash "$MLG/scripts/bootstrap.sh" --llama-only

if [[ ! -f "$ICD" ]]; then
  step "Building Cinder RADV ICD first"
  bash "$ROOT/scripts/build-radv.sh"
fi

step "Configuring llama.cpp (GGML_VULKAN=ON, GGML_METAL=OFF)"
need_configure=0
if [[ ! -f "$BUILD/CMakeCache.txt" ]] || (( reconfigure )) ||
   cache_target_mismatch "$BUILD/CMakeCache.txt"; then
  need_configure=1
fi
if (( need_configure )); then
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_VULKAN=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_NATIVE="$GGML_NATIVE" \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION" \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$BUILD/bin" \
    "${vk_args[@]}"
fi

step "Building llama-bench, llama-completion, test-backend-ops, test-backend-sched-inputs"
cmake --build "$BUILD" --config Release -j "$(sysctl -n hw.ncpu)" \
  --target llama-bench llama-completion test-backend-ops test-backend-sched-inputs

step "llama.cpp Vulkan binaries ready"
for bin in llama-bench llama-completion test-backend-ops test-backend-sched-inputs; do
  [[ -x "$BUILD/bin/$bin" ]] || die "$bin was not built"
  echo "    $BUILD/bin/$bin"
done
echo "    run: scripts/cinder-radv.sh $BUILD/bin/test-backend-ops test -o ADD"
