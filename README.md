# Cinder

Zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and LLM inference stack for Apple Silicon Macs over Thunderbolt 5.

## Thesis

Apple Silicon Macs have Thunderbolt 5 (`80 Gb/s`) but no native AMD GPU driver. Existing full-driver bring-ups (`mac_linuxgpu`) require either an Apple-gated `com.apple.developer.driverkit.transport.pci` entitlement or disabling System Integrity Protection (SIP), and suffer from `IOPCIFamily` kernel panics if the `.dext` crashes while owning a PCIe device.

**Cinder** keeps **stock, Apple-signed, notarized `TinyGPU.app`** unmodified as a thin PCIe/BAR/DART transport (so **SIP stays enabled**) and runs upstream Linux `amdgpu` + `amdkfd` + DRM/TTM (`mac_linuxgpu`'s host-built `linuxu`) in a normal macOS userspace process (`cinderd`), targeting:

1. **Stage 0 (PASSED 2026-11-28):** Verified unmodified upstream `amdgpu 3.64.0` + `amdkfd` full hardware bring-up (IP discovery, ATOM VBIOS, 32,624 MiB VRAM / 512 MiB GART, PSP v14.0.3, SMU v14.0.3, MES v12, KFD node `1002:7551`, 64 active CUs, GFX/Compute/SDMA0/SDMA1/VCN/JPEG rings, peak `9.65 MiB` DART usage, `2,200+` polled IH interrupts) on a live **AMD Radeon AI PRO R9700 (`1002:7551` / `gfx1201`)** over stock `TinyGPU.app` on an **M5 Ultra Mac Studio** with SIP enabled.
2. **Stage 1a (PASSED 2026-11-28):** Verified live compute execution (`build/cinder_compute_smoke`) with SIP enabled — `62.7 GB/s` VRAM→VRAM SDMA, `1.51–1.65 GB/s` TB5 GTT↔VRAM KFD SDMA, MES AQL user queue (`1.1 µs` kick / `37.3 µs` round-trip), and real `gfx1201` CU shader dispatch (`atomic_exchange` + `atomic_fetch_add` in `39.6–42.1 µs`).
3. **Stage 1b.1 (PASSED 2026-11-28):** Persistent `cinderd` daemon + zero-SIP `libmlg_drm` / `libdrm_mlg` transport over Unix socket + lazy `SCM_RIGHTS` DART slabs — passed `build/test_cinder_drm` live on R9700 (`303 µs` compute PM4 CS round-trip, 4-thread multiplexed RPC, `SIGKILL` crash isolation with 0-byte DART leak, `/dev/kfd` open).
4. **Stage 1b.2 (PASSED 2026-11-28):** Mesa 26.2.4 RADV Vulkan (`Vulkan 1.4.354`, `AMD Radeon AI Pro R9700 (RADV GFX1201)`) + `llama.cpp` Vulkan (`GGML_VULKAN=ON`, Metal/BLAS off) with SIP enabled — `vulkaninfo --summary` PASS, `test-backend-ops` **`103/103` `ADD`** & **`1132/1132` `MUL_MAT`** (`KHR_coopmat` + `bf16`) PASS, `test-backend-sched-inputs` `4/4` PASS, and live `Qwen2.5-3B-Instruct Q4_K_M` (`ngl=99`, `-fa 0`): **`7,709 tok/s` prefill (`pp512`) / `115.2 tok/s` decode (`tg64`)**.
5. **Stage 1b.3 Track 3b (PASSED 2026-11-28):** Zero-SIP `libhsa-runtime64.0.1.0.dylib` (`src/transport_cinder.cpp` + `src/cinderd_hsa.cpp` over KFD sessions, zero-copy `CPU VA == GPU VA` DART slabs, `16 MiB` SDMA copies, MES AQL queues + scratch, KFD interrupt signal events, and HDP/BAR0 kernarg write support) — passed `build/test_cinder_hsa` (`1.27 GB/s` SDMA, `38.8 µs/pkt` AQL barrier, `HSA_WAIT_STATE_BLOCKED`) AND ran **prebuilt unmodified `Geramy/LSE v0.6.2`** (`libhrx.0.dylib` + `libloomc.0.dylib`, `113` Loom `gfx1201` JIT compiles, `82,828` kernel launches, `65.43 tok/s` on `Qwen3.5-0.8B-4bit`, 0-byte DART leak) live on R9700 with SIP enabled.
6. **Stage 1b.3 Track 3a (PASSED 2026-11-29):** Native macOS arm64 **`ROCm/hrx-system`** (`libamdf` + IREE AMD GPU HAL + Loom JIT + `loom-serve`, pinned `5fbb30ba` + `patches/hrx-system/cinder-macos-arm64.patch`, zero LLVM/ROCm) over `cinderd` + `libmlg_drm` with SIP enabled — `test_cinder_kfd_lx` `6/6` PASS (`58.0 µs` AQL barrier), `amdf-info --activate --details` PASS (PM4/AQL/SDMA user queues), and live **`thinkingmachines/Inkling-2-Mini` (`UD-Q4_K_XL`, `chat-r9700` preset, `294K` context, 2,118 Loom `gfx1201` entries compiled in `1.39 s`)**: **`111.3 tok/s`** short decode (`+6.2%` vs `104.8 tok/s` Linux R9700 baseline), **`3,346 / 3,746 / 4,781 tok/s`** prefill (`~1k / ~2k / ~8k` docs), **`237.1–243.1 tok/s`** 4-stream aggregate decode (`60.8 tok/s × 4`), `10.76 s` `16.4 GiB` TB5 weight load (`224 MiB` peak DART, `0`-byte leak).
7. **Stage 1b.3 Track 3c (PASSED 2026-11-29):** Native macOS arm64 **HIP 7 runtime (`libamdhip64.dylib` + `hrx-info`)** from `ROCm/hrx-system` `libhrx` over `libamdf` + `cinderd`, paired with `scripts/cinder-hipcc.sh` (Homebrew LLVM 22 / LLD 22 + extracted ROCm 7.0.51831 headers and device bitcode) — `build/test_cinder_hip` PASS (`hipInit`, `4 MiB` HtoD/DtoH, `gfx1201` HSACO kernel launch), **unmodified TensorFold HIP 7** `hip-gpu-test` **`38/38` PASS** (`166 ms`), `hip-affine-test` **`28/30` PASS** (`0` math/golden mismatches across all 30 tests; the 2 non-blocking stream observer checks reflect `libhrx` synchronous `hipMemcpy` draining the context), and live **`Qwen3.5-0.8B-4bit`** served via `tensorfold-native` (`TENSORFOLD_HIP=build/hip/libamdhip64.dylib`, SIP ON): **`558.6–593.8 tok/s`** decode (`17–37 ms` TTFT, `1.2 s` cold load, `0`-byte DART leak on exit).
8. **Stage 2a (PASSED 2026-11-29):** Zero-copy **Apple Silicon Metal 4 ↔ AMD R9700 (`gfx1201`)** shared-memory & cross-GPU handoff fabric (`build/metal/libcinder_metal.dylib` + `cinder_metal_ring` + header-only `cinder_metal_hip.h`/`cinder_metal_hsa.h`, linking only `Metal` + `Foundation`, SIP ON, zero changes to `TinyGPU.app`) — wraps `16 KiB`-aligned Cinder DART `MAP_SHARED` slabs via `newBufferWithBytesNoCopy:` (`zero_copy=1` verified on both HIP 7 `hipHostMallocMapped` and HSA fine-grained host pools, including multi-VMA stitched mappings on macOS 27.2.1). Live M5 Ultra + R9700 verification (`build/test_cinder_metal_dual`): **`16 KiB`–`16 MiB` bit-exact `Metal 4 → R9700 gfx1201 → Metal 4` zero-copy sweep** (`4,194,304/4,194,304` exact in `13.84 ms`, **1.17×–1.49× faster** than staged copy at `256 KiB–16 MiB`), **`371 µs` min / `494–500 µs` median** full dual-GPU ping-pong (`16–64 KiB`), **`2.60 GB/s` sustained bidirectional** overlapped 4-slot ring streaming (`1.06×–1.19×` overlap speedup), **`1,048,576/1,048,576` exact HSA 4 MiB `Metal → R9700 VRAM → Metal` SDMA**, and **`0`-byte DART leak**.
9. **Stage 2b.1 (PASSED 2026-11-30):** Self-contained C++20/ObjC++ heterogeneous dual-GPU GGUF inference engine (`engine/` → `build/cinder-infer` + `build/engine/r9700_ops.hsaco`, zero external ML dependencies) over Stage 2a `libcinder_metal` + `cinder_metal_ring` + Metal 4 + Cinder HIP 7 (`libamdhip64.dylib`), supporting **Qwen3.5/3.6 hybrid Gated DeltaNet + gated Full Attention (`qwen35`)** and classic **`llama` / `qwen2` / `qwen3`** across **`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`** in all 5 modes (`single-metal`, `single-hip`, `layer-split`, `prefill-decode`, `speculative` with DeltaNet snapshot/rollback). Live M5 Ultra + R9700 verification (SIP ON, `0`-byte DART leak):
   - **`Qwen3.5-0.8B-Q8_0`**: 100% identical greedy output across all modes (`single-metal` `187.6 tok/s`, `single-hip` `163.1 tok/s`, `Δ=1.7e-5` top-1 logit; `layer-split` R9700→M5 `170.9 tok/s` / `370 µs` zero-copy handoff; `prefill-decode` `178.5 tok/s` / `24.2 ms` 24-layer hybrid KV+DeltaNet transfer; `speculative` `100%` accept / `0.8 µs` handoff).
   - **`Qwen3.5-9B-Q4_K_M` + `0.8B-Q8_0` drafter** (`Q4_K` + `Q5_K` + `Q6_K` + `Q8_0` + `F32`, 32 layers): 100% identical 160-token output across all modes (`single-metal` `220.9 tok/s` prefill / `58.0 tok/s` decode; `single-hip` `120.0 tok/s` prefill / `58.2 tok/s` decode, `Δ=1.7e-5` top-1 logit; `layer-split` R9700 `[0..16)`→M5 `[16..32)` `145.6 tok/s` prefill / `54.7 tok/s` decode, `zero_copy=true`; `prefill-decode` R9700→M5 `57.2 tok/s` decode / `64.5 ms` 32-layer KV+DeltaNet transfer; `speculative` R9700 `0.8B`→M5 `9B` `K=4`: `222.5 tok/s` prefill / `51.0 tok/s` decode, `67.4%` accept rate, `0.3 µs` draft handoff, `Δ=1.1e-5` logit parity across live DeltaNet rollbacks).
10. **Stage 2b.2 (PASSED 2026-11-30):** Multi-shard GGUF (`-00001-of-0000N.gguf` / `split.count`), 11 GGML quant types (`+Q4_0`, `Q5_0`, `Q5_1`, `IQ4_NL`), **`qwen35moe`** (routed top-K + sigmoid-gated shared expert + embedded `nextn` MTP), **`qwen4exp`** (`mHC` 4-stream low-rank hyper-connections + `QSA` sparse indexer attention + lazy host-mmap `PLE` `IQ4_NL` n-gram hash & dilated conv1d + `sigmoid(z)` GDN + `Q5_1` MoE + standalone/embedded MTP), heterogeneous **`expert-split`** (`--mode expert-split`), VRAM-aware asymmetric `layer-split` (`--hip-vram-budget-gb`), **zero-replay per-token recurrent state ring** (`K+1` DeltaNet + PLE slots), **native `--draft-mode mtp`** (with MTP prompt KV prefill), and vectorized Metal 4 + R9700 `gfx1201` kernels. Live M5 Ultra + R9700 verification (SIP ON, `0`-byte DART leak across all runs):
    - **`Qwen3.5-9B-Q4_K_M` + `0.8B-Q8_0`** (`qwen35`): `single-metal` **`90.7 tok/s`** decode (**+56.3%** vs 2b.1); `single-hip` **`67.8 tok/s`** (**+16.5%**, `Δ=3.3e-4`); `layer-split` **`76.2 tok/s`** (**+39.4%**, `zero_copy=true`); zero-replay `speculative` (`R9700 0.8B`→`M5 9B`, `K=4`) **`82.4 tok/s`** (**+61.5%** vs 2b.1, `71.2%` accept, `spec_zero_replay=true`, `0.3 µs` handoff, `Δ=1.1e-4`).
    - **`Qwen3.6-35B-A3B-UD-Q4_K_M`** (`qwen35moe`, `22.66 GB`, embedded `blk.40.nextn` MTP): 100% identical 60-token output across all 6 modes — `single-metal` `133.9` prefill / `111.4 tok/s` decode; `single-hip` **`198.6 tok/s` prefill (+48.3% vs M5 Ultra)** / `79.9 tok/s` decode (`Δ=4.4e-5`); `layer-split` `141.6` / `92.6 tok/s`; `expert-split` (M5 trunk + R9700 experts) **`176.2 tok/s` prefill (+31.6% vs M5 Ultra)** / `66.9 tok/s` decode (`2,314` active / `86` skipped, `111.7 µs` handoff, `Δ=4.2e-4`); `prefill-decode` `147.2` / `89.4 tok/s` (`71.0 ms` state transfer); **native MTP (`R9700`→`M5 Ultra`, `K=2`)** **`131.0 tok/s` decode (+17.6% vs M5 Ultra solo, `68.0%` accept, `spec_zero_replay=true`, `Δ=6.3e-5`)**.
    - **`Qwen3.8-Flash-Next-UD-Q4_K_XL`** (`qwen4exp`, **177B 4-shard**, `111.33 GB` + `2.79 GB` standalone MTP): 100% identical 48-token output across all 4 modes — `single-metal` `41.5` prefill / `46.7 tok/s` decode; VRAM-aware `layer-split` (R9700 prefix→M5 Ultra, 4× `mHC` handoff) **`47.3 tok/s` prefill (+14.0%)** / `40.7 tok/s` decode (`zero_copy=true`, `Δ=5.3e-5`); `expert-split` (M5 trunk + R9700 experts) **`61.0 tok/s` prefill (+47.1% vs M5 Ultra)** / `34.4 tok/s` decode (`2,272` active / `32` skipped, `134.0 µs` handoff, `Δ=6.0e-4`); **native standalone MTP (`R9700 MTP`→`M5 Ultra 177B`, `K=3`)** **`60.3 tok/s` decode (+29.1% vs M5 Ultra solo, `63.3%` accept, `spec_zero_replay=true`, `171.9 µs` handoff, `Δ=3.4e-5`)**.
11. **Stage 2b.3a (PASSED 2026-11-30):** Unified `ModelStore` + **native MLX 4-bit/8-bit Affine safetensors loader** (`MLX_Q4_G{32,64,128}` / `MLX_Q8_G{32,64,128}`, single-file & multi-shard `model.safetensors.index.json`, per-tensor mixed-bit overrides, VLM prefix stripping, HF `tokenizer.json`, vectorized Metal 4 + R9700 `gfx1201` kernels), bounded LRU host-RAM **hybrid `PrefixCache`** (system-prompt & multi-turn KV + DeltaNet + PLE + QSA + MTP state snapshots across all execution modes, `0`-byte DART pressure), and zero-dependency OpenAI HTTP/SSE server (**`build/cinder-serve`**: `/health` `503→200`, `/v1/models`, `/v1/chat/completions` streaming SSE with `<think>` → `reasoning_content` & `stream_options.include_usage`, `/v1/completions`, `/v1/status`, Prometheus `/metrics`, disconnect cancellation, clean `SIGTERM` drain for `llama-swap`, and Negent Dockr `tools/cinder_dock_agent.py` integration). Live M5 Ultra + R9700 verification (SIP ON, `0`-byte DART leak across all runs):
    - **`mlx-community/Qwen3.5-0.8B-4bit`** (real 4-bit MLX Affine safetensors VLM checkpoint): 100% identical greedy output across all 4 modes — `single-metal` `605.6` prefill / `299.4 tok/s` decode; `single-hip` (R9700) **`666.6 tok/s` prefill** / `217.7 tok/s` decode (**`Δ=1.14e-4`** top-1 logit vs Metal 4); `layer-split` (R9700→M5 Ultra) `247.6 tok/s` (`zero_copy=true`, `Δ=2.46e-4`); `prefill-decode` `228.3 tok/s` (`Δ=1.37e-4`); plus **cross-format speculative** (MLX `0.8B-4bit` on R9700 → GGUF `Qwen3.5-9B-Q4_K_M` on M5 Ultra): **`94.0 tok/s` decode** (`81.8%` accept, `spec_zero_replay=true`, `0.4 µs` handoff).
    - **`cinder-serve` on `Qwen3.6-35B-A3B` Native MTP (`R9700 → M5 Ultra`, `K=2`)**: `/health` `503→200` in `5 s`, streaming SSE + reasoning + `include_usage`, system-prompt **prefix cache hit (`246/267` cached tokens)** cuts TTFT **`10.6×`** (`867.8 ms` → **`81.8 ms`**) at `~120 tok/s` decode (`77.9%` MTP accept), mid-stream client disconnect cancels cleanly, `LoomMetricsTracker` parses `/v1/status` + `/metrics`, `SIGTERM` exits `0` with `0` leaked DART allocations.
    - **`cinder-serve` on `Qwen3.8-Flash-Next` 177B 4-shard + Standalone MTP (`R9700 → M5 Ultra`, `K=3`)**: ready in `13 s`, streaming `<think>` → `reasoning_content` + `content`, system-prompt **prefix cache hit (`262/285` cached tokens)** cuts TTFT **`10.9×`** (`1,929.8 ms` → **`176.7 ms`**) at **`84.1 tok/s` decode** (`36/36 = 100%` MTP accept), `SIGTERM` exits `0` with `0` leaked DART allocations.
12. **Stage 2b.3b (PASSED 2026-11-30):** Iteration-level **multi-request continuous batching** (`--max-batch-size 1..16`, default `4` in `cinder-serve`) over contiguous multi-slot `[max_slots, ...]` `ComputeBackend` state (`engine/batch_scheduler.h/.cpp` + 5 batched stateful MSL & R9700 `gfx1201` HIP kernels reusing all 17 GGML/MLX tiled matmul kernels), with chunked prefill interleaving, per-slot `PrefixCache` capture/restore, independent RNG/stop filtering, mid-stream disconnect cancellation, Prometheus batch/spec gauges (`cinder_serve_batch_size`, `cinder_serve_max_batch_size`, `cinder_serve_spec_mode_active`), and **Option 2 Hybrid Speculative Auto-Switch** (solo requests in `--mode speculative` run full zero-replay external/MTP speculative decoding, cleanly transition at a round boundary to batched target decode when concurrency `≥ 2`, and automatically resume speculative decoding on the next solo request once idle). Live M5 Ultra + R9700 4-stream SSE verification (SIP ON, `0` leaked DART allocations):
    - **`Qwen3.5-9B-Q4_K_M`** (`256` generated tokens across 4 concurrent SSE streams, `100%` exact 4/4 greedy match vs `B=1`): `single-metal` `82.6 →` **`198.9 tok/s` (`2.41×`)**; `single-hip` (R9700) `55.3 →` **`68.6 tok/s` (`1.24×`)**; `layer-split` (R9700 → M5 Ultra, `zero_copy=true`) `66.7 →` **`117.8 tok/s` (`1.77×`)** + 1-of-4 mid-stream disconnect verified clean.
    - **`Qwen3.6-35B-A3B-UD-Q4_K_M` Option 2 Hybrid MTP (`R9700 MTP → M5 Ultra`, `K=2`, `zero_copy=true`)**: solo MTP **`111.0 tok/s`** (`spec_mode_active=1`, `36/54` accept) → 4 concurrent SSE streams **`226.0 tok/s`** (`2.04×`, `peak_batch=4`, `spec_mode_active=0`) → resumed solo MTP **`110.4 tok/s`** (`spec_mode_active=1`, `54` drafted), `100%` greedy parity across all transitions.
    - **`mlx-community/Qwen3.5-0.8B-4bit` (`single-hip` R9700 MLX Affine)**: `182.1 →` **`295.0 tok/s` (`1.62×`)**, `100%` exact 4/4 greedy match.
13. **Stage 2b.4 (PagedAttention, KV Quantization, CoW Prefix Sharing & Split-K FlashDecoding):** Unified block-paged (`block_size = 16`, head-major) `KvBlockPool` (`engine/kv_block_pool.h/.cpp`) across `CpuRefBackend`, `MetalBackend`, and `HipBackend` with independent **`F16` / `Q8_0` / `Q4_0` K/V quantization** (`--kv-type`, `--kv-type-k`, `--kv-type-v`, `--kv-pool-tokens`, VRAM-aware auto sizing), **adaptive 2-pass Split-K FlashDecoding** (`gqa_attention_paged_splitk` + `gqa_splitk_reduce` for `seq_len >= 512`), immutable full-block SplitMix64 **in-VRAM CoW prefix sharing** integrated with hybrid host-RAM `PrefixCache` (`skip_kv_blocks`), immediate block reclamation on slot completion, watermark-gated admission + atomic dual-backend graceful preemption in `ContinuousBatcher`, and live `/v1/status` (`cinder.kv_pool`) + Prometheus `/metrics` (`cinder_serve_kv_*`) telemetry.
14. **Format Encapsulation Seam (PASSED 2026-12-01):** Decoupled weight container loading, multi-plane layouts (`WeightBundle` + `PlaneLayout` `{RowMajor, Tiled2D, InputVec, OutputVec, OpaqueBlob}` + `TensorView::total_nbytes()`), shared safetensors/HF archive plumbing (`SafetensorsHfArchive` + `open_model_store()`), runtime-extensible per-backend quant registries (`QuantCpuOps`, `MetalQuantOps`, `HipQuantOps` + `HipQuantDeviceOps`), modular per-format GPU kernels (`quant_ggml.*`, `quant_mlx.*`), and **zero-copy native 3-plane MLX Affine** execution (`U32` weights + native `F16`/`BF16`/`F32` scales & biases, legacy 1D repack removed) — verified live on M5 Ultra + R9700 with exact greedy parity (`< 1e-4` logit delta on MLX `Qwen3.5-0.8B-4bit` and GGUF `Qwen3.5-9B`, `< 1e-3` on MoE `Qwen3.6-35B-A3B` `expert-split`) and `0` leaked DART allocations.

## Quick Run

```sh
make lib-cinder     # one-time: builds third_party/mac_linuxgpu/build-cinder/libmacamgdu-cinder.a
make all            # builds probe, smoke, cinderd, cinder-stat, libdrm-mlg, libhsa-runtime64, libcinder_metal, cinder-infer, and C/C++ tests
make radv           # builds Mesa 26.2.4 RADV Vulkan ICD against Cinder libdrm-mlg
make llama-vulkan   # builds llama.cpp (GGML_VULKAN=ON, Metal/BLAS off)
make loom-serve     # builds pinned ROCm/hrx-system (libamdf, amdf-info, loom-serve) for macOS arm64
make hip            # builds libamdhip64.dylib + hrx-info (build/hip/) and fetches ROCm 7.0.51831 sysroot
make metal          # builds build/metal/libcinder_metal.dylib (zero-copy Metal <-> R9700 fabric)
make engine         # builds build/cinder-infer (Stage 2b dual-GPU GGUF + MLX safetensors CLI)
make serve          # builds build/cinder-serve (Stage 2b.3a/b continuous-batching OpenAI HTTP/SSE server)
make engine-hsaco   # compiles engine/kernels/r9700_ops.hip -> build/engine/r9700_ops.hsaco (gfx1201)

./build/cinderd &
./build/cinder-stat             # live GPU temp, power, clocks, VRAM, DART, and clients (--json / --watch)
./scripts/cinder-radv.sh vulkaninfo --summary
./scripts/cinder-radv.sh ./build/llama-vulkan/bin/llama-bench -m model.gguf -ngl 99 -fa 0
./build/test_cinder_hsa
./build/test_cinder_kfd_lx
./build/test_cinder_hip
./build/test_cinder_metal_dual --hip    # live M5 Ultra Metal 4 <-> R9700 zero-copy HIP 7 sweep & ring benchmarks
./build/test_cinder_metal_dual --hsa    # live M5 Ultra Metal 4 <-> R9700 zero-copy HSA VRAM round-trip
./build/cinder-infer --mode expert-split --first-gpu metal --second-gpu hip \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --prompt "Explain Thunderbolt 5." --max-tokens 128
./build/cinder-infer --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --draft-tokens 2 --prompt "Explain Thunderbolt 5." --max-tokens 128
./build/cinder-infer --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal \
  --model /path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --mtp-model /path/to/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf \
  --draft-tokens 3 --prompt "Explain Thunderbolt 5." --max-tokens 128
./build/cinder-infer --mode single-hip --model /path/to/mlx-Qwen3.5-0.8B-4bit --prompt "Hello" --max-tokens 64
./build/cinder-serve --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --model-alias qwen3.6-35b-a3b \
  --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal --draft-tokens 2 \
  --max-batch-size 4 --context-len 8192 --kv-type q8_0 --kv-pool-tokens 16384 \
  --prefix-cache-slots 4 --prefix-cache-mb 4096 --host 127.0.0.1 --port 18080
CINDER_SOCKET=/tmp/cinderd.sock ./build/hip/hrx-info
CINDER_SOCKET=/tmp/cinderd.sock ./third_party/hrx-system/build-cinder/libamdf/tool/amdf-info/amdf-info --activate --details
CINDER_SOCKET=/tmp/cinderd.sock ./third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve/loom-serve \
  --model=/path/to/Inkling-2-Mini-loom-serve --preset=chat-r9700 \
  --device='amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --listen=127.0.0.1:18080
```

### Running TensorFold HIP 7 on macOS via Cinder

With `make hip` complete (and Homebrew `llvm@22`, `lld@22`, and `zig` installed), unmodified TensorFold builds and runs against Cinder's `libamdhip64.dylib`:

```sh
ROCM_ROOT="$PWD/build/rocm-sysroot/opt/rocm-7.0.0"
export TENSORFOLD_HIP="$PWD/build/hip/libamdhip64.dylib"
export CINDER_SOCKET=/tmp/cinderd.sock

# In a TensorFold checkout:
zig build hip-gpu-test -Dhip=true -Dhip-arch=gfx1201 \
  -Dhipcc="$ROCM_ROOT/bin/hipcc" -Dhip-include="$ROCM_ROOT/include" -Dhip-device-lib="$ROCM_ROOT/amdgcn/bitcode"

zig build native-hip -Dhip=true -Dhip-arch=gfx1201 -Doptimize=ReleaseFast \
  -Dhipcc="$ROCM_ROOT/bin/hipcc" -Dhip-include="$ROCM_ROOT/include" -Dhip-device-lib="$ROCM_ROOT/amdgcn/bitcode"

./zig-out/native-hip/bin/tensorfold-native serve /path/to/Qwen3.5-0.8B-4bit --host 127.0.0.1 --port 18099 --context 4096
```

> **Note:** If `com.cinder.loom-serve` is active (holding ~96% of R9700 VRAM and active KFD queues), pause it before running a second `libamdf`/`libhrx` client (`./build/test_cinder_hip` or `tensorfold-native`) so VRAM and KFD queue scheduling are not contended.

## Daily-Driver Services (`launchd`) & Negent Dockr Telemetry

Install persistent user LaunchAgents (`com.cinder.cinderd`, optional `com.cinder.loom-serve`, and optional `com.cinder.dock-agent` for Negent Console v1):

```sh
./scripts/cinder-service.sh install \
  --model ~/Development/ml/models/Inkling-2-Mini-loom-serve \
  --preset chat-r9700 \
  --listen 127.0.0.1:18080 \
  --dock-host http://negent-dockr.local \
  --dock-fallback-host http://<dock-ip>

./scripts/cinder-service.sh status
./scripts/cinder-service.sh logs
./scripts/cinder-service.sh restart
./scripts/cinder-service.sh uninstall
```

Pass `--no-loom` to run `cinderd` + telemetry only (e.g., when delegating model serving to `llama-swap` or another router). Keep models used by `launchd` agents on internal storage rather than `/Volumes/*` to avoid headless macOS TCC external-volume prompts.

### Using `cinder-serve` Behind `llama-swap`

`build/cinder-serve` exposes `/health` (`503` while loading → `200` when ready), `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/status` (including `cinder.batch` and `cinder.kv_pool.{block_size,total_blocks,used_blocks,warm_blocks,free_blocks,shared_block_hits,block_evictions,preemptions,kv_type_k,kv_type_v}`), and Prometheus `/metrics` (including `cinder_serve_kv_blocks_{total,used,warm}`, `cinder_serve_kv_shared_hits_total`, and `cinder_serve_kv_preemptions_total`), and drains cleanly on `SIGTERM` with `0` leaked DART allocations. Both `cinder-infer` and `cinder-serve` accept `--kv-type <f16|q8_0|q4_0>`, `--kv-type-k <type>`, `--kv-type-v <type>`, and `--kv-pool-tokens <N>` (`0` = auto):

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

## Layout

- `AGENTS.md` — concise hardware, host, and engineering invariants.
- `CONTEXT.md` — canonical project terminology and architectural boundaries.
- `docs/DESIGN.md` — Stage 1b `cinderd` daemon, zero-copy DART slab transport, wire protocol, and phased verification gates.
- `docs/DESIGN_AMDF.md` — Stage 1b.3 Track 3a `libamdf` + `loom-serve` macOS arm64 design and invariants.
- `docs/HARDWARE.md` — verified Negent Dockr TB5, R9700 (`gfx1201`), Mac Studio (`M5 Ultra`), and stock `TinyGPU.app` ABI facts.
- `docs/research/2026-11-radeon-r9700-macos-landscape-and-directions.md` — November 2026 ecosystem survey and research roadmap.
- `patches/hrx-system/` — pinned `ROCm/hrx-system` macOS arm64 + Cinder KFD/DRM patch (`cinder-macos-arm64.patch`).
- `src/` — `tinygpu_bridge`, Stage 0 probe, Stage 1a compute smoke, `cinderd`, `cinder-stat`, `libmlg_drm` Cinder transport, `libhsa-runtime64` transport, Stage 2a `libcinder_metal` + `cinder_metal_ring` + HIP/HSA adapters, and live hardware tests (`test_cinder_drm`, `test_cinder_kfd_lx`, `test_cinder_hsa`, `test_cinder_hip`, `test_cinder_metal_dual`).
- `engine/` — Stage 2b dual-GPU inference engine (`model_store`, `safetensors_hf`, `gguf`, `ggml_dequant`, `quant_format`, `mlx_safetensors`, `json`, `model_config`, `tokenizer`, `prefix_cache`, `kv_block_pool`, `backend_state_coordinator`, `model_weight_manifest`, `reasoning_parser`, `backend_cpu`, `metal_quant_ops` + `backend_metal` + `kernels/{metal_ops,metal_common,quant_ggml,quant_mlx}.metal` + `kernels/metal_params.h`, `hip_quant_ops` + `backend_hip` + `kernels/{r9700_ops,hip_common,quant_ggml,quant_mlx}.hip`, `scheduler`/`scheduler_exec`, `cli_options`, `main` → `cinder-infer`, `server`/`serve_main` → `cinder-serve`).
- `scripts/` — build helpers (`build-radv.sh`, `build-llama-vulkan.sh`, `build-loom-serve.sh`, `build-hip.sh`, `fetch-rocm-sysroot.sh`), macOS HIP compiler driver (`cinder-hipcc.sh`), `launchd` service management (`cinder-service.sh`), and live hardware validation helpers.
- `tools/` — `cinder_dock_agent.py` (macOS + Cinder GPU + `loom-serve`/`cinder-serve` telemetry publisher for Negent Dockr).
- `tests/` — C/C++ unit, parity, MLX, KV-pool, batch, server, and mock-HIP tests (`test_cinder_*`, `test_engine_gguf`, `test_engine_mlx`, `test_engine_kv_pool`, `test_engine_batch`, `test_engine_parity`, `test_engine_hip_mock`, `test_engine_serve`) plus CPython unit tests for host/telemetry tooling.
