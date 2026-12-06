# Cinder

Zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and heterogeneous Apple Silicon + AMD LLM inference stack for macOS over Thunderbolt 5, running unmodified upstream Linux GPU drivers in a normal macOS process on top of stock Apple-signed `TinyGPU.app`.

## Language

### Hardware & Bring-Up

**TinyGPU Transport**:
The unmodified, Apple-signed, notarized `PCIDriverKit` extension (`TinyGPU.app`, `org.tinygrad.tinygpu.driver2`) that owns PCIe attachment with SIP enabled and serves BAR mapping, PCI config R/W, FLR/HotReset, and DART DMA allocation over a local Unix socket.
_Avoid_: Custom dext, patched TinyGPU, kext

**`tinygpu_bridge`**:
The host module implementing `mac_linuxgpu`'s `linuxu` hardware seams (`dext_pci`, `dext_dma`, `fw_mailbox`, BAR0 traps) against the TinyGPU Transport.
_Avoid_: PCI shim, DriverKit wrapper

**DART Slab Pool**:
The stateful C11 best-fit suballocator (`src/cinder_slab_pool.h/.c`, zero `mac_linuxgpu`/`TinyGPU` dependencies) managing persistent, `16 KiB`-aligned POSIX `MAP_SHARED` `shm_fd` slabs (`8 × 64 MiB` initial, growable to `16 × 64 MiB = 1 GiB`) through an injected slab-backing adapter (`TinyGPU` `CMD_MAP_SYSMEM_FD` in production, `shm_open` in offline tests) so `amdgpu` GTT, ring, MQD, and staging buffers recycle without leaking Apple's `~2,047 MiB` DART IOVA window.
_Avoid_: DMA heap, GTT cache

**GPU Host**:
The shared C11 bring-up and teardown module (`src/cinder_gpu_host.h/.c`) used by `cinderd`, `cinder_probe`, and `cinder_compute_smoke` to own the 9-step `TinyGPU` + `linuxu` `amdgpu`/`amdkfd` initialization, TB5 `PP_PCIE_DPM_MASK` invariant, BAR0-trapping fatal signal handler, `klog` draining, and exact reverse 5-step shutdown.
_Avoid_: Driver bootstrap helper, init wrapper

**IH-Ring Poller**:
The userspace thread in `tinygpu_bridge` polling `amdgpu`'s GTT Interrupt Handler ring (`50 µs` default in `cinderd`) and invoking `amdgpu`'s IRQ handler in place of hardware MSI-X interrupts.
_Avoid_: IRQ thread, MSI-X emulator

**BAR Fault Trap**:
The unified C11 ARM64 load/store instruction decoder, `ucontext_t` emulator, and seqlock region registry (`src/cinder_bar_trap.h/.c`) shared by `tinygpu_bridge`, Path 1 (`libmlg_drm`), and Path 2 (`libhsa-runtime64`), translating scalar, signed, atomic (`LDAR`/`STLR`/`LDAPR`), and NEON accesses on `PROT_NONE` BAR0/BAR2/BAR5 mappings into `TinyGPU` MMIO or `Cinder Wire` `LX_BAR_RW` transactions (pipelined `NOREPLY` for writes, zero-`malloc` synchronous for reads).
_Avoid_: MMIO emulator, page-fault shim

### Daemon & Wire Protocol

**`cinderd`**:
The persistent macOS userspace daemon that holds an exclusive single-GPU hardware-reset lockfile (`$CINDER_LOCK_PATH`, else `~/.cache/cinder/cinderd.lock` in a private `0700` directory, else `/tmp/cinderd-<uid>.lock`; independent of `--socket`), owns the single live `amdgpu` + `amdkfd` instance, and serves client processes over a `0600` Unix domain socket (`/tmp/cinderd.sock`) that checks each accepted peer with `getpeereid()`, with crash isolation and zero-byte DART leak teardown. Its internal `TinyGPU` bridge socket lives in a private `0700` `mkdtemp()` directory.
_Avoid_: GPU server, driver service

**Cinder Wire**:
The deep C11 protocol and transport module (`src/cinder_wire.h/.c`) shared by `cinderd` and its clients, owning `SOCK_STREAM` `SCM_RIGHTS` framing, lazy Slab Bundle delivery, contiguous extent coalescing/stitching, multiplexed `req_id` RPC, and Linux↔Darwin wire errno normalization.
_Avoid_: RPC layer, socket helpers, wire glue

**Slab Bundle**:
The uniform Wire v2 payload prefix (`nslab_fds` + `cinder_slab_desc[]`, `docs/adr/0001-uniform-slab-bundle-wire-v2.md`) prepended whenever `CINDER_FLAG_HAS_SLAB_FDS` is set, pairing `SCM_RIGHTS` slab `shm_fd`s with `slab_id`s identically across every slab-returning opcode (`LX_MMAP`, `HSA_BO_ALLOC`, and future `IMPORT_IOSURF`).
_Avoid_: fd trailer, mmap header

**KFD Sysfs Codec**:
The shared zero-dependency C11 module (`src/cinder_kfd_sysfs.h/.c`) owning the normalized `cinder_kfd_device_facts` model plus both halves of `CINDER_OP_LX_KFD_TOPOLOGY` (daemon TLV encode and client path-validated materialization/cleanup), paired with `cinderd_device` (`src/cinderd_device.h/.c`) so Path 1 (`cinderd.c` / `libmlg_drm`) and Path 2 (`cinderd_hsa.cpp`) share one device-facts snapshot without cross-path coupling.
_Avoid_: sysfs helper, topology serializer

**Daemon Power Control**:
The `cinderd_power` module (`src/cinderd_power.h/.c`, hardware access in `src/cinderd_power_hw.c`) applying and reading the R9700 power cap and OverDrive fan/acoustic settings inside `cinderd`, with startup precedence `--power-limit` > persisted config > VBIOS defaults.
_Avoid_: power daemon, fan script

**Power Config**:
The `cinder_power_config` module (`src/cinder_power_config.h/.c`) persisting power and acoustic settings to `~/.config/cinder/power.json` (or `$CINDER_POWER_CONFIG`) for `cinder power` and `cinderd` startup.
_Avoid_: power profile file

### Client Paths & Operations

**Path 1 (LX DRM/KFD)**:
The Linux-file DRM/KFD client surface (`CINDER_OP_LX_*`, `libmlg_drm.dylib`, `cinder_mlg_ext.h`) backed by `linuxu` `rt/lx_files.h`, serving Mesa RADV Vulkan (`llama.cpp` Vulkan) and `ROCm/hrx-system` (`libamdf`, `loom-serve`, and the native macOS `libhrx` `libamdhip64.dylib` HIP 7 runtime).
_Avoid_: Vulkan path, DRM bridge

**Cinder HIP (`libamdhip64.dylib` + `cinder-hipcc.sh`)**:
The native macOS `arm64` HIP 7 runtime (`ROCm/hrx-system` `libhrx` over `libamdf` + `libmlg_drm` + `cinderd`, staged under `build/hip/`) paired with `scripts/cinder-hipcc.sh` (Homebrew LLVM/LLD + extracted ROCm 7.0.51831 headers and device bitcode) for compiling and executing `gfx1201` HSACO kernels and HIP 7 applications with SIP enabled.
_Avoid_: ROCm port, HIP emulator

**Path 2 (HSA Compute)**:
The native compute session surface (`CINDER_OP_HSA_*`, `libhsa-runtime64.dylib`, `transport_cinder.cpp`) backed by `rt/kfd_session.h` and `rt/compute.h`, serving ROCm/HSA runtimes.
_Avoid_: ROCm shim, KFD path

**Cinder Metal Fabric (`libcinder_metal`)**:
The C11/ObjC++ shared library (`src/cinder_metal.h/.mm` → `build/metal/libcinder_metal.dylib`, linking only `Metal` and `Foundation`) plus header-only HIP/HSA adapters (`src/cinder_metal_hip.h`, `src/cinder_metal_hsa.h`) that wrap `16 KiB`-aligned Cinder DART `MAP_SHARED` GTT slabs into zero-copy `MTLBuffer`s (`newBufferWithBytesNoCopy:MTLResourceStorageModeShared`) with strict `@autoreleasepool` release-before-free teardown and staged A/B benchmarking mode.
_Avoid_: IOSurface shim, Metal bridge hack

**Cross-GPU Handoff Ring (`cinder_metal_ring`)**:
The dependency-free C11 N-slot (`1..16`) FIFO transfer ring (`src/cinder_metal_ring.h/.c`) providing explicit slot ownership states, ARM64 outer-shareable coherence barriers (`dmb oshst` / `dmb oshld`), and injected `cinder_metal_ring_ops` for both low-latency ping-pong (drafter/target) and overlapped streaming (layer/MoE split).
_Avoid_: Transfer queue, lockless buffer

### Inference Engine & Serving

**Dual-GPU Inference Engine (`cinder-infer` & `cinder-serve`)**:
The self-contained C++20/ObjC++ heterogeneous inference stack (`engine/` → `build/cinder-infer`, `build/cinder-serve`, `build/engine/metal_ops.metallib`, `build/engine/metal4_ops.metallib`, and `build/engine/r9700_ops.hsaco`) built on `libcinder_metal`, `cinder_metal_ring`, modular Metal 3.1 / Metal 4 MSL (`engine/kernels/{metal_ops,metal_common,metal_mma,metal_flash_attn,metal_deltanet_chunk,inkling2_ops,mla_ops,glm5_ops,quant_ggml,quant_mlx,quant_fp8,quant_fp4,quant_exl3}.metal` + `metal4_{ops,mpp,quant_ggml,quant_mlx,quant_fp8,quant_fp4,quant_exl3}.metal`), and R9700 `gfx1201` HIP 7 (`engine/kernels/{r9700_ops,hip_common,hip_wmma,hip_flash_attn,hip_deltanet_chunk,inkling2_ops,mla_ops,glm5_ops,quant_ggml,quant_mlx,quant_fp8,quant_fp4,quant_exl3}.hip`, with `HipGraphDecodeCache` single-token decode graph capture in `engine/hip_graph_cache.{h,cpp}`). Executes `llama`, `qwen2`, `qwen3`, `qwen35`, `qwen35moe`, `qwen4exp`, `inkling2_loop`, `deepseek2` (DeepSeek-family Multi-head Latent Attention), and `glm5_next` (GLM-5.3-Flash KDA + DSA + generalized mHC) across GGUF (17 types including `Q2_K`, `Q3_K`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, and `NVFP4` on `inkling2_loop`), native zero-copy 3-plane MLX Affine safetensors, native zero-copy 2-plane Hugging Face FP8 E4M3FN safetensors (`WeightFormat::Fp8Block2D`), native zero-copy `compressed-tensors` FP8/NVFP4 safetensors, native zero-copy 3-plane ExLlamaV3 safetensors (`WeightFormat::Exl3`: `3inst`/`mcg`/`mul1` codebooks, integer `1..8` bpw + half-bit `1.5`/`2.5`/`3.5` bpw `mul1`, coalesced `dq8`/Split-K decode, fused 128-point Hadamard), and native zero-copy 2–4-plane FP4 E2M1 safetensors (`WeightFormat::Fp4`: ModelOpt/Hugging Face NVFP4 block-16 `F8E4M3` + `weight_scale_2`, OCP MXFP4 block-32 `E8M0`) with shape-aware hardware matrix-core GEMM (`--matmul-path auto|scalar|wmma|mpp`), zero-sync token-grouped MoE prefill (`engine/moe_grouping.h`), tiled paged FlashAttention prefill, and 2-stage on-chip-state Chunked WY Gated DeltaNet / KDA prefill (shared dispatch/scratch contracts in `engine/prefill_kernels.h`) in all 7 execution modes (`single-*`, `layer-split`, `expert-split`, `prefill-decode`, and `speculative` with external or native MTP drafters; `inkling2_loop` runs `single-*`, `layer-split`, and `expert-split`, while `speculative` and `prefill-decode` return `-ENOTSUP`), and serves OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`) and Anthropic (`/v1/messages`) HTTP/SSE clients with per-request sampling/logprobs (`engine/sampling.{h,cpp}`), grammar-constrained speculative and batched tool calling, and structured outputs via `cinder-serve` (`engine/server.{h,cpp}`, `engine/server_anthropic.cpp`, `engine/server_responses.cpp`).
_Avoid_: llama.cpp wrapper, runtime fork

**ModelStore**:
The format-agnostic checkpoint seam (`engine/model_store.h/.cpp`, `open_model_store()` factory) implemented by `GgufFile` (multi-shard GGUF), `MlxSafetensorsStore` (single/multi-shard zero-copy 3-plane MLX Affine safetensors), `Fp8SafetensorsStore` (`engine/fp8_safetensors.h/.cpp`, single/multi-shard zero-copy 2-plane Hugging Face FP8 E4M3FN safetensors with 2D block-scaled `weight_scale_inv` or per-channel/per-tensor `weight_scale`), `Fp4SafetensorsStore` (`engine/fp4_safetensors.h/.cpp`, single/multi-shard zero-copy 2–4-plane ModelOpt/Hugging Face NVFP4 or OCP MXFP4 safetensors selected by `quant_method` / `quantization_config.json`), `CompressedTensorsSafetensorsStore` (`engine/compressed_tensors_safetensors.h/.cpp`, single/multi-shard zero-copy `quant_method: "compressed-tensors"` FP8 block/channel/tensor and NVFP4 safetensors reusing `WeightFormat::Fp8Block2D` / `WeightFormat::Fp4`), and `Exl3SafetensorsStore` (`engine/exl3_safetensors.h/.cpp`, single/multi-shard zero-copy 3-plane ExLlamaV3 safetensors with circular `I16` trellis bitstreams, `suh`/`svh` or legacy bit-packed `su`/`sv` vectors, `.mcg`/`.mul1` codebook markers, and native/stacked MoE experts) over `SafetensorsHfArchive`, providing canonical GGML-named `TensorView`s and zero-copy multi-plane `materialize_bundle()` descriptors directly to CPU, Metal 4, and R9700 HIP 7 backends.
_Avoid_: Weight loader helper, format wrapper

**SafetensorsHfArchive**:
The shared zero-GPU safetensors shard `mmap` loader, HuggingFace `config.json` / `tokenizer.json` parser, and canonical tensor-name mapper (`engine/safetensors_hf.h/.cpp`) reused by `MlxSafetensorsStore`, `Fp8SafetensorsStore`, `Fp4SafetensorsStore`, `CompressedTensorsSafetensorsStore`, `Exl3SafetensorsStore`, and future safetensors-backed formats.
_Avoid_: Safetensors helper, HF utils

**WeightBundle & Quant Registries**:
The multi-plane weight contract (`WeightBundle` + up to 4 typed `WeightPlane`s with `PlaneLayout` `{RowMajor, Tiled2D, InputVec, OutputVec, OpaqueBlob}`, tile geometry `tile_r`/`tile_k`/`tile_row_phase`, format scalar metadata `format_flags`/`format_meta[2]`, and `TensorView::total_nbytes()` in `engine/model_config.h`) carried by `WeightFormat` `{GgmlBlock, MlxAffine, Fp8Block2D, Exl3, Fp4}` (native `Fp4` bundles hold packed `E2M1` nibbles, block scales, and optional `F32` `weight_scale_2` / `input_scale` planes; upstream GGML `NVFP4` stays a pure `GgmlType` on `inkling2_loop`) and paired with layout-aware span/slice helpers and runtime-extensible per-backend quant registries (`QuantCpuOps` in `engine/quant_format.{h,cpp}`, `MetalQuantOps` in `engine/metal_quant_ops.{h,mm}`, `HipQuantOps` + `HipQuantDeviceOps` in `engine/hip_quant_ops.{h,cpp}`), with per-format handlers such as `engine/quant_fp4.{h,cpp}`, `engine/metal_quant_fp4.{h,mm}`, and `engine/hip_quant_fp4.{h,cpp}`.
_Avoid_: GgmlType extension, inline repack, monolithic kernel switch

**ModelWeightManifest**:
The zero-GPU semantic weight-mapping module (`engine/model_weight_manifest.h/.cpp`) between `ModelStore` and `ComputeBackend` adapters (`CpuRefBackend`, `MetalBackend`, `HipBackend`). Resolves tensor alias fallbacks, fused-vs-split tensor layouts (mHC `down_inject`, Gated DeltaNet `attn_qkvz`/`ssm_ba`, MoE `ffn_gate_up_exps`/`ffn_gate_up_shexp`), shape/type invariants, and derived layer/MTP metadata into a zero-copy `ModelWeightManifest` descriptor tree without materializing weight buffers.
_Avoid_: Weight parser helper, loader glue

**KvBlockPool**:
The zero-GPU-dependency paged KV allocator (`engine/kv_block_pool.h/.cpp`, `block_size = 16`) owned by `BackendStateCoordinator` across `CpuRefBackend`, `MetalBackend`, and `HipBackend`. Allocates head-major `[num_blocks, n_kv_heads, 16, row_bytes]` KV pools supporting independent `F16`/`Q8_0`/`Q4_0` K/V quantization (`--kv-type`, `--kv-type-k`, `--kv-type-v`, `--kv-pool-tokens`), content-addressed SplitMix64 full-block Copy-on-Write (CoW) prefix sharing with exact 16-token verification, O(1) intrusive warm-block LRU eviction, atomic multi-slot `reserve_batch_kv_blocks()` (`-ENOSPC` with zero partial mutation), and per-slot dirty ranges for minimal GPU block-table sync. `ArchKind::DeepSeekMla` and `ArchKind::Glm5Next` (DSA layers) allocate a K-only latent pool instead (`n_kv_heads = 1`, one `[c_kv | k_pe]` row of `kv_lora_rank + qk_rope_head_dim` elements per token and no V plane; `--kv-type-k` is validated against that row width and `--kv-type-v` is ignored).
_Avoid_: Paged buffer hack, KV arena

**BackendStateCoordinator**:
The deep zero-GPU-dependency state module (`engine/backend_state_coordinator.h/.cpp`) owning `KvBlockPool` lifecycle, CoW write-guards, `StateSnapshot` v2 framing, and `PrefillDecode` layer-state export/import above the `DeviceStateAdapter` seam (`CpuRefBackend`, `MetalBackend`, `HipBackend`, and offline test fakes), executing device transfers via one atomic `transfer_batch()` call.
_Avoid_: State helper, snapshot wrapper, KV manager

**PrefixCache**:
The bounded LRU host-RAM snapshot cache (`engine/prefix_cache.h/.cpp`) storing serialized v2 `StateSnapshot`s (native-quant KV + Gated DeltaNet / KDA + PLE + QSA / DSA indexer + MTP state) across all execution modes (`0`-byte DART pressure), supporting exact-boundary reuse for hybrid recurrent and per-slot indexer models (with `skip_kv_blocks` CoW pinning to avoid redundant H2D KV copies) and cold fallback for pure-attention models.
_Avoid_: KV cache pool, prompt cache hack

**DualGpuEngine**:
The unified execution module (`engine/scheduler.h/.cpp`, `engine/scheduler_exec.cpp`) orchestrating 1-device (`SingleCpu`, `SingleMetal`, `SingleHip`) and 2-device (`LayerSplit`, `ExpertSplit`, `Speculative` [external & native MTP], `PrefillDecode`) topologies over `ComputeBackend` and `cinder_metal_ring`. Drives both synchronous `generate()` and iteration-level `1..16`-slot continuous batching through one execution loop with chunked prefill interleaving, solo overlapped dual-GPU prefill pipelines, immediate block reclamation on slot completion, immutable full-block in-VRAM CoW prefix sharing + hybrid `PrefixCache` capture/restore, watermark-gated admission (`kDecodeHeadroomBlocks = 2`), atomic dual-backend pre-step reservation with graceful host-RAM preemption (`preempted_` prioritized ahead of `pending_`), mid-stream & preempted disconnect cancellation, hybrid speculative auto-switch (solo zero-replay speculative decoding that transitions cleanly to batched target decode at concurrency `≥ 2`, seals full KV blocks only after acceptance, and resumes automatically on the next solo request once idle), visit-aware `layer-split` / `expert-split` execution of `inkling2_loop` (`speculative` and `prefill-decode` are rejected for it with `-ENOTSUP`), and MLA/hybrid-aware placement for `deepseek2` and `glm5_next` (`--split-layer`, `--expert-ratio`, and `--kv-pool-tokens` auto resolution charge K-only compressed latent KV rows, per-slot DSA indexer keys, KDA conv+delta state, dense absorbed `kv_b`, and backend scratch; every mode, including zero-replay native MTP, runs both).
_Avoid_: Request queue loop, static batcher, separate `ContinuousBatcher` module

**Inkling 2 Looped-Transformer Backends (`inkling2_loop`)**:
The dedicated format-agnostic model module (`engine/inkling2_model.{h,cpp}`) and symmetric backends (`engine/inkling2_cpu.cpp`, `engine/inkling2_metal.mm`, `engine/inkling2_hip.cpp`, `engine/kernels/inkling2_ops.{metal,hip}`) executing `ArchKind::Inkling2Loop` GGUF checkpoints (`o200k` pre-tokenizer + Inkling 2 chat format, `prelude` + `3 × shared-weight core` + `coda` 48-visit schedule, depth attention residuals, cross-pass message controllers, short convolutions, relative-bias + sink attention over per-visit paged KV (`F16` / `Q8_0` / `Q4_0`, K and V independent; on CPU, Metal and HIP sliding layers ring over private blocks while full layers share a copy-on-write block pool with prefix caching), sigmoid-routed softcapped SiTU MoE, upstream `GGML_TYPE_NVFP4` blocks, chunked prefill, and multi-slot batched decode) across `--mode single-cpu`, `single-metal`, `single-hip`, heterogeneous `expert-split` (routing and attention on the primary device, routed experts on an experts-only secondary), and visit-aware `layer-split` over `Inkling2VisitSegment`s with validated `Inkling2BoundaryState` transfers (automatic split prefers the `loop_start` / `loop_end` boundaries and also supports arbitrary mid-core cuts); `speculative` and `prefill-decode` return `-ENOTSUP`. Prefill runs token-grouped SiTU gate+up and down MoE matrix-core kernels (Metal 3.1 MMA, Metal 4 MPP, R9700 WMMA) for chunks of `>= 8` tokens, decode fuses the depth-mix RMSNorm, loop-bank copy, and single-token Q/K/R/V + KV commit, and the HIP backend streams weights to the R9700 in synchronized `<= 128 MiB` chunked H2D transfers within Apple's DART staging window (with isolated `HipQuantDeviceOps` device-table lifecycle). CPU and Metal 4 splits are parity-verified against single-device CPU; R9700 HIP splits are mock-HIP verified pending live hardware verification.
_Avoid_: Looped layer hack, Inkling fork

**DeepSeek MLA Backends (`deepseek2`)**:
The format-agnostic model module (`engine/mla_model.{h,cpp}`) and the MLA paths of the symmetric backends (`CpuRefBackend`; `MetalBackend` + `engine/kernels/mla_ops.metal`; `HipBackend` + `engine/kernels/mla_ops.hip`) executing `ArchKind::DeepSeekMla` checkpoints: GGUF `deepseek2` and Hugging Face / MLX `deepseek_v2`, `deepseek_v3`, `kimi_k2`, `glm4_moe_lite` (and `glm4_moe` when its config carries `kv_lora_rank`) in every ADR 0002 weight format (including mlx-lm pre-split `embed_q` / `unembed_out`), with LoRA or full Q projections, YaRN RoPE (interleaved or NeoX) or NoPE, `noaux_tc` sigmoid and V2 softmax group-limited MoE with shared experts and leading dense layers, clamped SwiGLU, and an embedded or standalone native MTP block. The attention cache is the compressed latent row `[c_kv | k_pe]` (`kv_lora_rank + qk_rope_head_dim` K-only elements per token and layer; `F16` / `Q8_0` / `Q4_0` through `--kv-type-k`, `--kv-type-v` ignored) in the shared `KvBlockPool`, so CoW prefix sharing, `StateSnapshot`s, batched slots, and `prefill-decode` layer-state transfer all carry latent rows. Calls of fewer than `kMlaDecompressMinTokens` (`8`) tokens (decode, batched decode, the Scalar path, MTP) run absorbed attention over the latent rows, and larger single-sequence calls on a matrix-core path decompress the prefix through `kv_b` and run asymmetric `qk_dim != v_dim` FlashAttention. `DualGpuEngine` sizes placement from this geometry: `estimate_layer_bytes()` charges the dense FP32 absorbed `kv_b` the HIP backend uploads in place of the stored `kv_b` (or split `k_b` / `v_b`) bytes, `kv_pool_token_bytes()` charges one K-only latent row, and `estimate_mla_attention_scratch_bytes()` mirrors the HIP MLA scratch (query and latent rows, Split-K partials, and the 192 MiB decompressed-prefill buffer on matrix-core paths); `layer-split`, `expert-split` (experts-only workers skip the leading dense layers), `prefill-decode`, and zero-replay native-MTP `speculative` reuse the architecture-agnostic execution paths. CPU, Metal 4, and live R9700 HIP + Metal 4 dual-GPU topologies are parity-verified against single-device CPU and a double-precision textbook oracle (`make test-engine-mla`, `make test-engine-mla-metal`, `make test-engine-hip-mock`).
_Avoid_: MLA fork, DeepSeek special case

**GLM-5.3-Flash Hybrid Backends (`glm5_next`)**:
The format-agnostic model module (`engine/glm5_model.{h,cpp}`) and the `ArchKind::Glm5Next` paths of the symmetric backends (`CpuRefBackend`; `MetalBackend` + `engine/kernels/glm5_ops.metal`; `HipBackend` + `engine/kernels/glm5_ops.hip`) executing Hugging Face / MLX `glm5_next` and `glm5_next_text` checkpoints in every ADR 0002 weight format (including mlx-lm pre-split `embed_q` / `unembed_out`). Layers combine generalized `hc_mult`-stream mHC residual mixing (Sinkhorn-Knopp doubly stochastic matrix projection) with `3:1` Kimi Delta Attention (causal depthwise conv + per-key-channel log-decay delta rule with exact `C = 32` chunked WY prefill and `K+1` zero-replay history ring) and DeepSeek Sparse Attention (compressed block-pooled key indexer + top-k block selection with tail retention over absorbed NoPE/RoPE MLA), `noaux_tc` MoE with clamped SwiGLU, and an embedded or standalone DSA-MLA native MTP block (`d_model`-wide head-normed trunk hidden handoff via `ModelConfig::mtp_hidden_dim()`). `DualGpuEngine` runs every topology (`single-*`, `layer-split` with `hc_mult × d_model` mHC stream handoffs, `expert-split` over 288 routed experts, `prefill-decode` streaming KDA recurrent state + DSA latent/indexer rows, and zero-replay native-MTP `speculative`), with host-RAM `PrefixCache` snapshots covering KDA, DSA indexer, and `d_model` MTP boundary hidden state while preventing KV-only CoW skips over per-slot indexer rows. CPU, Metal 4, and live R9700 HIP + Metal 4 synthetic topologies are parity-verified against single-device CPU and a double-precision textbook oracle (`make test-engine-glm5`, `make test-engine-glm5-metal`, `make test-engine-hip-mock`); real `GLM-5.3-Flash` weight-shard verification remains pending mounted weights.
_Avoid_: GLM-5 fork, KDA/DSA special case

**Grammar Engine & Tool-Call Contracts (`TokenConstraint`)**:
The zero-dependency byte-level CFG recognizer and JSON Schema subset compiler (`engine/grammar.{h,cpp}`), OpenAI `tools`/`tool_choice`/`response_format` contracts and incremental parser (`engine/tool_call.{h,cpp}`), and per-request decode-loop mask adapter (`engine/token_constraint.h`) shared by `cinder-serve` and `DualGpuEngine`. Walks a shared per-tokenizer byte trie with persistent graph-structured stacks (zero steady-state per-token allocation), supports zero-allocation `save_checkpoint()` / `restore_checkpoint()` rollback for grammar-constrained speculative decoding, optional `<think>…</think>` reasoning blocks, a JSON Schema subset covering bounded regex `pattern`, exact fractional `number` bounds with `exclusive*`, bounded rational/decimal `multipleOf`, `propertyNames`, `patternProperties`, `minProperties` / `maxProperties`, `dependentRequired`, `contains` / `minContains` / `maxContains`, and discriminated `if` / `then` / `else` (also raw `pattern` string parameters in Qwen XML tool calls), native Hermes / Qwen XML / Llama 3.x / Inkling 2 (`<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`) tool-call templates, exact well-formed parsing under grammar constraints vs. malformed-output recovery in unconstrained `auto` mode, and preemption-safe batched decode.
_Avoid_: Regex sampler, post-hoc JSON fixer

### Telemetry & Operations

**`cinder-stat`**:
The zero-dependency C11 telemetry CLI querying `CINDER_OP_TELEMETRY` over Cinder Wire for live SMU sensors (temperature, power, load, clocks, `VDDGFX`), VRAM/GTT heaps, DART pool stats, and active GPU clients.
_Avoid_: GPU monitor, metrics tool

**Dock Telemetry Agent**:
The zero-dependency Python collector (`tools/cinder_dock_agent.py`) that aggregates macOS host stats, `cinderd` GPU telemetry, and `loom-serve` or `cinder-serve` `/v1/status` + `/metrics` into Negent Console v1 metrics with bounded mDNS failover.
_Avoid_: Dashboard service, metrics daemon

### Unified CLI & Packaging

**`cinder` CLI**:
The zero-dependency native C++20 orchestrator (`src/cli/`, built as `bin/cinder`) that resolves its installation prefix relative to `_NSGetExecutablePath()` + `realpath()`, provides `serve`, `chat`, `infer`, `pull`, `models`, `daemon`, `gpu`, `status`/`stat`, `doctor`, `service`, `logs`, `runtime`, `exec`, `hipcc`, `scope`, `power`, and `version`, and enforces mode-aware fail-fast `cinderd` checks (allowing `single-metal`/`single-cpu` without `cinderd`).
_Avoid_: Wrapper script, shell launcher

**GPU Scheduler (`cinder gpu`)**:
The zero-daemon multi-device GPU coordinator (`src/cli/cinder_gpu_state.{h,cpp}`, `src/cli/cinder_gpu.{h,cpp}`) scheduling exclusive Apple Silicon Metal and AMD R9700 leases across concurrent processes via `flock(2)` on `~/.cache/cinder/gpu/coord.lock` (or `$CINDER_GPU_STATE_DIR`) and atomic `state.json` persistence, supporting parallel single-GPU execution, strict FIFO dual-GPU (`both`/`all`) head-of-line reservation, per-device pause isolation, process-group/TTY signal cleanup, double-fork detached async workers (`submit`/`wait`/`logs`/`cancel`), process-group-aware dead-PID reaping, live `cinderd` telemetry, and lock-free `transition_pid` LaunchAgent auto-yield/drain-restore for `com.cinder.loom-serve` and `com.cinder.serve`.
_Avoid_: GPU daemon, job server, lock script

**Relocatable Install Prefix**:
The self-contained directory tree (`~/.local/cinder` by default, staged by `scripts/install-prefix.sh` via `./install.sh`, `make install`, or `make dist`) containing `bin/cinder`, `libexec/cinder/`, `lib/` (with `@rpath`/`@loader_path`/`@executable_path` Mach-O relocation verified by `otool -L`), `share/cinder/` (`VERSION`, `install.json`, `metal_ops.metallib`, `metal4_ops.metallib`, `r9700_ops.hsaco`, `rocm-sysroot/`), and `share/vulkan/icd.d/radeon_icd.json`.
_Avoid_: Hardcoded build dir, global `/usr/local` install

## Invariants

- Never modify, re-sign, or fork `TinyGPU.app`; keep SIP enabled on host Macs.
- Keep `third_party/mac_linuxgpu` unmodified; link `libmacamgdu-cinder.a` via `mk/cinder_lib.mk`.
- Never kill a DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting `cinderd` is safe.
- Keep `PP_PCIE_DPM_MASK` (`0x4`) cleared on `amdgpu_pp_feature_mask` over `JHL9480` Thunderbolt 5 tunnels.
- Preserve the Weight Format Encapsulation Contract (`docs/adr/0002-weight-format-encapsulation-contract.md`, enforced by `make check-format-seams`): keep `GgmlType` pure GGUF, restrict `WeightFormat::` to allowlisted format-owning modules, budget multi-plane weights via `TensorView::total_nbytes()` / `weight_plane_*_span()`, isolate format loaders behind `open_model_store()` + `SafetensorsHfArchive`, keep quantized GPU kernels in wired per-format `engine/kernels/quant_<fmt>.{metal,hip}` files, and never duplicate helpers owned by `metal_common.metal`/`hip_common.hip`.
