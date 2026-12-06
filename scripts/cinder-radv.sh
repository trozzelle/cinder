#!/usr/bin/env bash
#
# scripts/cinder-radv.sh — run a Vulkan application against Cinder's zero-SIP
# RADV ICD (excluding MoltenVK) connected to cinderd.

set -euo pipefail
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ICD="${CINDER_VULKAN_ICD:-$ROOT/build/radv/install/share/vulkan/icd.d/radeon_icd.json}"

if [[ ! -f "$ICD" ]]; then
  echo "cinder-radv: RADV ICD not found at $ICD (run: make radv, or set CINDER_VULKAN_ICD)" >&2
  exit 1
fi

export VK_DRIVER_FILES="$ICD"
export VK_ICD_FILENAMES="$ICD"
export CINDER_SOCKET="${CINDER_SOCKET:-/tmp/cinderd.sock}"

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

exec "$@"
