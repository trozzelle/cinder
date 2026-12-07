# Changelog

All notable changes to Cinder will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-06

Initial public release of Cinder — zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and heterogeneous Apple Silicon Metal 4 + AMD R9700 (`gfx1201`) LLM inference stack for macOS over Thunderbolt 5.

### Added
- **Zero-SIP `cinderd` Userspace GPU Daemon & Transport:**
  - Persistent host daemon speaking stock, unmodified Apple-signed `TinyGPU.app` (`TeamIdentifier=9YG3G8543N`) over a private Unix socket while keeping macOS SIP enabled.
  - Persistent growable DART Slab Pool (`8 × 64 MiB` up to `16 × 64 MiB = 1 GiB`), ARM64 BAR fault trap, userspace IH-ring poller, Cinder Wire v2 uniform Slab Bundle framing, `cinder-stat` telemetry, and `cinder power` SMU power cap / OverDrive fan & acoustic management.
  - External runtime AMD GPU firmware loading (`share/cinder/firmware/amdgpu/` with `LICENSE.amdgpu` and `WHENCE`) preserving clean GPL-2.0-only vs. proprietary firmware licensing boundaries.
  - `cinderd` listen socket hardening (`umask(0077)` `0600` creation, same-UID `getpeereid()` enforcement, stale-socket UID verification, and `CINDERD_MAX_CONNS = 128` cap).
- **Zero-Copy Metal ↔ R9700 Fabric (`libcinder_metal.dylib`):**
  - Wraps `16 KiB`-aligned Cinder DART `MAP_SHARED` slabs as `MTLBuffer`s (`newBufferWithBytesNoCopy:`) with an N-slot cross-GPU FIFO handoff ring (`cinder_metal_ring`).
- **Heterogeneous Dual-GPU Inference Engine (`cinder-infer` & `cinder-serve`):**
  - Symmetric CPU, Apple Silicon Metal 4 MSL, and AMD `gfx1201` HIP 7 backends supporting `single-metal`, `single-hip`, `single-cpu`, `layer-split`, `expert-split`, `prefill-decode`, and zero-replay `speculative` (external drafter or native MTP, including grammar-constrained speculation).
  - Model architectures: `llama`, `qwen2`, `qwen3`, `qwen35`, `qwen35moe`, `qwen4exp`, `inkling2_loop`, `deepseek2` (DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2), and `glm5_next` (GLM-5.3-Flash).
  - Weight formats: 17-type multi-shard GGUF (plus Inkling 2 `NVFP4`), MLX Affine safetensors, HF FP8 E4M3FN safetensors, `compressed-tensors` FP8 & NVFP4, native NVFP4 safetensors, and ExLlamaV3 (`EXL3`) safetensors — governed by ADR 0002 format encapsulation seams (`make check-format-seams`).
  - OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`, `/v1/status`, `/metrics`, `/health`) and Anthropic Messages (`/v1/messages`) HTTP/SSE server with continuous batching, paged KV pool (`f16` / `q8_0` / `q4_0`), prefix caching, grammar-constrained tool calling & structured outputs, `--api-key` / `$CINDER_API_KEY` authentication, and browser-origin / DNS-rebinding hardening (`--cors-origin`, loopback-only defaults).
- **Cinder Scope Mechanistic Interpretability & Steering:**
  - Built-in `/scope/api/*` loopback-only HTTP/SSE server, SQLite3 WAL trace & expert store (`~/.cache/cinder/scope`, UID-scoped `/tmp/cinder-scope-<uid>` fallback with symlink/ownership hardening), `X-Scope-Trace` / `X-Scope-Steer` / `X-Scope-Edit`, native Accelerate FP64 J-lens & concept learning jobs, and `cinder scope` CLI.
- **Unified `cinder` CLI, Compatibility Runtimes & Packaging:**
  - Native C++20 `cinder` CLI (`serve`, `chat`, `infer`, `scope`, `pull`, `models`, `daemon`, `gpu`, `status`, `power`, `doctor`, `service`, `logs`, `runtime`, `exec`, `hipcc`, `version`), with automatic Hugging Face model pulling (`owner/repo[@rev][:quant]`, opt-out via `--no-pull` or `CINDER_NO_AUTO_PULL=1`) on `chat`, `serve`, and `infer`.
  - Multi-device FIFO GPU scheduler (`cinder gpu`) with automatic managed R9700 service yield/restore.
  - Optional runtimes via `cinder runtime`: pinned Apple-signed `TinyGPU.app` installer (`cinder runtime install tinygpu`, SHA-256 + `TeamIdentifier=9YG3G8543N`), native macOS HIP 7 (`libamdhip64.dylib` + `cinder hipcc`), `ROCm/hrx-system` (`libamdf` + `loom-serve`), Mesa RADV Vulkan (`libvulkan_radeon.dylib` + `llama.cpp` Vulkan), and native HSA (`libhsa-runtime64.dylib`).
  - One-line binary release installer (`scripts/install-release.sh` / release `install.sh` asset with `SHA256SUMS` verification), Developer ID codesigning and Apple notarization (`scripts/sign-release.sh`), relocatable source installer (`./install.sh`), `make dist` release archives with `SHA256SUMS`, Homebrew formula generation, pinned SHA-256 checksums / tool versions, and top-level `LICENSE` + `THIRD_PARTY_LICENSES.md` + `LICENSES/`.
