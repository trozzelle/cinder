# Cinder

Zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and heterogeneous Apple Silicon + AMD LLM inference stack for macOS over Thunderbolt 5.

## Overview

Apple Silicon Macs support Thunderbolt 5 (`80 Gb/s`) but do not include a native AMD GPU driver. Cinder keeps the unmodified, Apple-signed, notarized **`TinyGPU.app`** PCIDriverKit extension as a minimal PCIe/BAR/DMA transport — so **System Integrity Protection (SIP) stays enabled** — and runs upstream Linux `amdgpu`, `amdkfd`, and DRM/TTM inside a persistent macOS userspace daemon (`cinderd`).

On top of `cinderd`, Cinder provides:

- **Persistent GPU Daemon & Telemetry (`cinderd`, `cinder-stat`):** Single-GPU ownership with per-client crash isolation, zero-copy `MAP_SHARED` DART slab transport, zero-leak client teardown, live GPU sensors/memory/DART telemetry, `launchd` background services, and optional Negent Dockr telemetry integration.
- **Zero-Copy Metal ↔ R9700 Fabric (`libcinder_metal.dylib`):** Wraps `16 KiB`-aligned Cinder DART `MAP_SHARED` slabs as `MTLBuffer`s (`newBufferWithBytesNoCopy:`) alongside an N-slot cross-GPU FIFO handoff ring (`cinder_metal_ring`) with ARM64 coherence barriers for low-latency Apple Silicon Metal 4 ↔ AMD R9700 data exchange.
- **Heterogeneous Dual-GPU Inference Engine (`cinder-infer` & `cinder-serve`):** Self-contained C++20/ObjC++ LLM runtime with symmetric CPU, Metal 4 MSL, and AMD `gfx1201` HIP 7 backends:
  - **Architectures:** `llama`, `qwen2`, `qwen3`, `qwen35` (hybrid Gated DeltaNet + Full Attention), `qwen35moe` (MoE + embedded MTP), and `qwen4exp` (mHC + QSA + PLE + MoE + standalone/embedded MTP).
  - **Weight formats:** Multi-shard GGUF (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`) and native zero-copy 3-plane MLX 4-bit/8-bit Affine safetensors (`MLX_Q4_G{32,64,128}`, `MLX_Q8_G{32,64,128}`).
  - **Execution modes:** `single-metal`, `single-hip`, `single-cpu`, VRAM-aware `layer-split`, heterogeneous `expert-split`, `prefill-decode`, and zero-replay `speculative` (external drafter or native MTP).
  - **Serving features (`cinder-serve`):** OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions` with `<think>` reasoning extraction and `stream_options.include_usage`, `/v1/completions`, `/v1/status`, Prometheus `/metrics`), `1..16`-slot iteration-level continuous batching with chunked prefill, hybrid speculative auto-switch, paged KV cache (`block_size = 16`) with independent `F16`/`Q8_0`/`Q4_0` K/V quantization, adaptive 2-pass Split-K FlashDecoding, in-VRAM Copy-on-Write (CoW) prefix sharing, host-RAM hybrid `PrefixCache`, graceful preemption under memory pressure, and clean `SIGTERM` drain for `llama-swap`.
- **Compatibility GPU Runtimes over `cinderd`:**
  - **Native macOS HIP 7 (`libamdhip64.dylib` + `cinder-hipcc.sh`):** Built from `ROCm/hrx-system` `libhrx` over `libamdf`, capable of compiling `gfx1201` HSACO kernels and running unmodified HIP 7 applications (including TensorFold).
  - **`ROCm/hrx-system` (`libamdf` + `loom-serve`):** Native macOS arm64 build for Loom JIT serving (e.g. Inkling 2 Mini).
  - **Mesa RADV Vulkan (`libvulkan_radeon.dylib`):** Runs `vulkaninfo` and `llama.cpp` Vulkan over `cinderd`.
  - **Native HSA (`libhsa-runtime64.dylib`):** Runs ROCm/HSA compute clients over `cinderd`.

## Requirements

- **Host:** Apple Silicon Mac with Thunderbolt 5, macOS with **SIP enabled**, Xcode Command Line Tools, and Homebrew (`/opt/homebrew/bin`).
- **eGPU:** AMD Radeon AI PRO R9700 (`1002:7551` / `gfx1201`, 32 GB GDDR6) in a Thunderbolt 5 eGPU enclosure.
- **PCIe Transport:** Unmodified Apple-signed `TinyGPU.app` (`org.tinygrad.tinygpu.driver2`) installed in `/Applications/TinyGPU.app` and approved in System Settings.
- **Optional toolchains:** Homebrew `llvm@22`, `lld@22`, `cmake`, and `ninja` (for HIP 7 / `loom-serve` builds); `meson`, `pkg-config`, `glslang`, `shaderc`, `vulkan-headers`, and `vulkan-loader` (for Mesa RADV / `llama.cpp` Vulkan builds).

See [docs/HARDWARE.md](docs/HARDWARE.md) for Thunderbolt 5 constraints, dock notes, and troubleshooting.

## Building

```sh
# 1. One-time: build the upstream host-mode amdgpu/amdkfd archive
make lib-cinder

# 2. Build cinderd, cinder-stat, client transports, libcinder_metal,
#    cinder-infer, cinder-serve, and offline test suites
make all

# 3. Build native macOS HIP 7 runtime (libamdhip64.dylib) + ROCm device headers/bitcode
make hip

# 4. Compile R9700 gfx1201 inference kernels (build/engine/r9700_ops.hsaco)
make engine-hsaco
```

Additional build targets:

```sh
make engine         # build/cinder-infer, build/cinder-serve, and Metal shader library
make serve          # build/cinder-serve and Metal shader library
make metal          # build/metal/libcinder_metal.dylib
make radv           # Mesa RADV Vulkan ICD against Cinder libdrm-mlg
make llama-vulkan   # llama.cpp with Vulkan backend (Metal/BLAS off)
make loom-serve     # ROCm/hrx-system (libamdf, amdf-info, loom-serve) for macOS arm64
make test-asan      # Format seam checks + full ASan/UBSan offline test suite
```

## Quick Start

### 1. Start `cinderd` and Verify the GPU

```sh
./build/cinderd &
./build/cinder-stat             # live temp, power, clocks, VRAM/GTT, DART pool, active clients
./build/cinder-stat --watch     # continuous refresh (--json for machine-readable output)
```

> **Safety note:** Never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` panic risk). Restarting `cinderd` is safe; `TinyGPU.app` cleans up client DMA handles automatically on disconnect.

### 2. Run Inference (`cinder-infer`)

```sh
# Single-GPU inference (Metal 4 or AMD R9700 HIP 7)
./build/cinder-infer --mode single-hip --model /path/to/model.gguf \
  --prompt "Explain Thunderbolt 5." --max-tokens 128

# Native zero-copy 3-plane MLX Affine safetensors directory
./build/cinder-infer --mode single-hip --model /path/to/mlx-model-dir \
  --prompt "Hello" --max-tokens 64

# Heterogeneous MoE expert-split (Apple Silicon trunk + R9700 routed experts)
./build/cinder-infer --mode expert-split --first-gpu metal --second-gpu hip \
  --model /path/to/moe-model.gguf --prompt "Explain Thunderbolt 5." --max-tokens 128

# Cross-GPU speculative decoding with embedded native MTP drafter
./build/cinder-infer --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal \
  --model /path/to/model-with-mtp.gguf --draft-tokens 2 \
  --prompt "Explain Thunderbolt 5." --max-tokens 128

# Cross-GPU speculative decoding with standalone MTP drafter and multi-shard GGUF
./build/cinder-infer --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal \
  --model /path/to/model-00001-of-00004.gguf --mtp-model /path/to/mtp-model.gguf \
  --draft-tokens 3 --prompt "Explain Thunderbolt 5." --max-tokens 128
```

Both `cinder-infer` and `cinder-serve` support paged KV cache configuration via `--kv-type <f16|q8_0|q4_0>`, `--kv-type-k <type>`, `--kv-type-v <type>`, and `--kv-pool-tokens <N>` (`0` = automatic sizing).

### 3. Serve OpenAI-Compatible Requests (`cinder-serve`)

```sh
./build/cinder-serve \
  --model /path/to/model.gguf \
  --model-alias my-model \
  --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal --draft-tokens 2 \
  --max-batch-size 4 --context-len 8192 \
  --kv-type q8_0 --kv-pool-tokens 16384 \
  --prefix-cache-slots 4 --prefix-cache-mb 4096 \
  --host 127.0.0.1 --port 18080
```

Endpoints exposed by `cinder-serve`:
- `GET /health` — returns `503` while loading and `200` once ready
- `GET /v1/models` — OpenAI model listing
- `POST /v1/chat/completions` — streaming SSE & non-streaming chat completions (`<think>` → `reasoning_content`, `stream_options.include_usage`)
- `POST /v1/completions` — text completions
- `GET /v1/status` — runtime status including `cinder.batch` and `cinder.kv_pool`
- `GET /metrics` — Prometheus metrics (`cinder_serve_batch_size`, `cinder_serve_kv_blocks_*`, `cinder_serve_kv_shared_hits_total`, `cinder_serve_kv_preemptions_total`, etc.)

#### Example `llama-swap` Configuration

```yaml
models:
  "qwen3.6-35b-a3b":
    cmd: >
      /path/to/cinder/build/cinder-serve
      --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
      --model-alias qwen3.6-35b-a3b
      --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal --draft-tokens 2
      --context-len 8192 --prefix-cache-slots 4 --prefix-cache-mb 4096
      --host 127.0.0.1 --port ${PORT}
    checkEndpoint: /health
```

### 4. Background Services (`launchd`) & Dock Telemetry

Install persistent user LaunchAgents (`com.cinder.cinderd`, optional `com.cinder.loom-serve`, and optional `com.cinder.dock-agent` for Negent Console v1):

```sh
./scripts/cinder-service.sh install \
  --model /path/to/loom-model \
  --preset chat-r9700 \
  --listen 127.0.0.1:18080 \
  --dock-host http://negent-dockr.local \
  --dock-fallback-host http://<dock-ip>

./scripts/cinder-service.sh status
./scripts/cinder-service.sh logs
./scripts/cinder-service.sh restart
./scripts/cinder-service.sh uninstall
```

Pass `--no-loom` to run `cinderd` and telemetry without `loom-serve` (for example, when using `cinder-serve` or `llama-swap`). Keep models used by `launchd` agents on internal storage rather than `/Volumes/*` to avoid headless macOS TCC prompts.

### 5. Optional Compatibility Runtimes

```sh
# Mesa RADV Vulkan & llama.cpp Vulkan
./scripts/cinder-radv.sh vulkaninfo --summary
./scripts/cinder-radv.sh ./build/llama-vulkan/bin/llama-bench -m /path/to/model.gguf -ngl 99 -fa 0

# Native macOS HIP 7 & HSA diagnostics
CINDER_SOCKET=/tmp/cinderd.sock ./build/hip/hrx-info
./build/test_cinder_hip
./build/test_cinder_hsa
./build/test_cinder_metal_dual --hip

# ROCm/hrx-system loom-serve
CINDER_SOCKET=/tmp/cinderd.sock ./third_party/hrx-system/build-cinder/libamdf/tool/amdf-info/amdf-info --activate --details
CINDER_SOCKET=/tmp/cinderd.sock ./third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve/loom-serve \
  --model=/path/to/loom-model --preset=chat-r9700 \
  --device='amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --listen=127.0.0.1:18080
```

#### Running External HIP 7 Applications (e.g., TensorFold)

With `make hip` complete (and Homebrew `llvm@22`, `lld@22`, and `zig` installed), unmodified HIP 7 projects can build and run against Cinder's `libamdhip64.dylib`:

```sh
ROCM_ROOT="$PWD/build/rocm-sysroot/opt/rocm-7.0.0"
export TENSORFOLD_HIP="$PWD/build/hip/libamdhip64.dylib"
export CINDER_SOCKET=/tmp/cinderd.sock

zig build native-hip -Dhip=true -Dhip-arch=gfx1201 -Doptimize=ReleaseFast \
  -Dhipcc="$ROCM_ROOT/bin/hipcc" -Dhip-include="$ROCM_ROOT/include" -Dhip-device-lib="$ROCM_ROOT/amdgcn/bitcode"

./zig-out/native-hip/bin/tensorfold-native serve /path/to/model-dir --host 127.0.0.1 --port 18099 --context 4096
```

> **Note:** Pause any active resident VRAM consumer (such as `com.cinder.loom-serve`) before launching another large HIP/Vulkan/engine client so VRAM and KFD queue scheduling are not contended.

## Documentation & Contributor Guides

- [docs/HARDWARE.md](docs/HARDWARE.md) — Apple Silicon Thunderbolt 5 constraints, R9700 profile, dock troubleshooting, and `TinyGPU.app` transport ABI.
- [docs/DESIGN.md](docs/DESIGN.md) — System architecture (`cinderd`, Cinder Wire v2, Metal ↔ R9700 fabric, and the dual-GPU inference engine).
- [docs/DESIGN_AMDF.md](docs/DESIGN_AMDF.md) — Native macOS `libamdf`, `loom-serve`, and `libhrx` HIP 7 integration reference.
- [docs/adr/0001-uniform-slab-bundle-wire-v2.md](docs/adr/0001-uniform-slab-bundle-wire-v2.md) — Cinder Wire v2 uniform Slab Bundle framing contract.
- [docs/adr/0002-weight-format-encapsulation-contract.md](docs/adr/0002-weight-format-encapsulation-contract.md) — Binding weight-format encapsulation contract and contributor checklist (`make check-format-seams`).
- [CONTEXT.md](CONTEXT.md) — Canonical project terminology, component boundaries, and non-negotiable invariants.
- [AGENTS.md](AGENTS.md) — Contributor engineering standards, verification discipline, and PR review workflow.

## Repository Layout

- `src/` — `tinygpu_bridge`, `cinderd`, `cinder-stat`, `cinder_probe`, `cinder_compute_smoke`, `libmlg_drm` Cinder transport, `libhsa-runtime64` transport, `libcinder_metal`, `cinder_metal_ring`, and hardware verification binaries.
- `engine/` — Dual-GPU inference engine (`model_store`, `safetensors_hf`, `gguf`, `ggml_dequant`, `quant_format`, `mlx_safetensors`, `model_weight_manifest`, `kv_block_pool`, `backend_state_coordinator`, `prefix_cache`, `backend_cpu`, `backend_metal` + `metal_quant_ops`, `backend_hip` + `hip_quant_ops`, `kernels/`, `scheduler` + `scheduler_exec`, `server`, `cinder-infer`, `cinder-serve`).
- `scripts/` — Build helpers (`build-radv.sh`, `build-llama-vulkan.sh`, `build-loom-serve.sh`, `build-hip.sh`, `fetch-rocm-sysroot.sh`), macOS HIP compiler driver (`cinder-hipcc.sh`), `launchd` service manager (`cinder-service.sh`), and format-seam validator (`check-format-seams.sh`).
- `patches/` — Pinned macOS arm64 patchset for `ROCm/hrx-system`.
- `tools/` — `cinder_dock_agent.py` telemetry publisher for Negent Console v1.
- `tests/` — Offline C/C++/ObjC++ unit, parity, KV-pool, batching, server, mock-HIP, and Python tests.
