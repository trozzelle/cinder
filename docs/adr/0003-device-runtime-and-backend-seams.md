# ADR 0003: Shared Device Runtimes & Backend Decomposition Seams

Status: proposed

## Context

Cinder executes language, vision, audio-VLM, speech-to-text, and text-to-speech checkpoints across Apple Silicon Metal 4 and AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201`) HIP 7 / CUDA backends over Thunderbolt 5.

As multimodal and speech stacks (`vision`, `audio_vlm`, `whisper`, `parakeet`, `tts`, `kokoro`, `snac_decoder`), looped architectures (`inkling2`), and calibration probes grew rapidly, ten Metal modules and ten HIP modules each implemented independent GPU bring-up: `macrdna_metal_ctx_create`, `metallib` discovery, command-buffer batching (`Cmd`), `dlopen("libamdhip64.dylib")`, 18-symbol resolution, and `hipModuleLoadData("r9700_ops.hsaco")`. That duplication wastes scarce Thunderbolt 5 DART IOVA (`~2,047 MiB`) and BAR0 (`256 MiB`) resources when encoders co-reside with `DualGpuEngine`, leaves modality stacks without `MetalResidencySet`, BAR0 H2D chunking, `CINDER_METAL_KERNELS_PATH` include inlining, or mock-HIP test seams, and omits uniform `memory_bytes()` / `unload()` and `GpuWatchdog` heartbeat hooks.

In parallel, `ComputeBackend` (`engine/backend.h`) grew to 95 methods (69 optional virtual stubs returning `-ENOTSUP` / no-op) while sidecar speculative drafters (`DFlash2`, `EAGLE-3`, native `MTP`), Scope capture math, host weight materialization, divergent GGML variant tables, and untyped HIP `void *params[]` launches accumulated inside `engine/backend_metal.mm` and `engine/backend_hip.cpp`.

This ADR defines the binding contract for shared GPU runtime plumbing and for shrinking backend monoliths without compromising Metal 4 or Thunderbolt 5 R9700 execution performance.

---

## Contract Invariants (Non-Negotiable)

### 1. One Shared `MetalRuntime` and One Shared `HipRuntime` (Zero Private GPU Bring-Up)
- **Metal 4 (`engine/metal_runtime.{h,mm}`):** Owns shared/borrowed `macrdna_metal_ctx_t` lifecycle, `recommended_max_working_set_bytes` queries, `MTLLibrary` discovery and compilation (including `CINDER_METAL_KERNELS_PATH` local `#include` inlining and embedded-source fallback), `MetalResidencyTracker` integration, and reusable command-buffer batching (`MetalCmdBatch`).
- **HIP 7 / CUDA (`engine/hip_runtime.{h,cpp}`):** Owns process-shared `dlopen` (`RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE`) of `libamdhip64.dylib` / CUDA runtime, symbol resolution, cached `r9700_ops.hsaco` module loading with ELF / offload-bundle validation, stream/event lifecycle, BAR0-safe chunked H2D staging (`<= 128 MiB` chunks aligned to `16 KiB` pages), and the injectable `HipMockHooks` test seam (`tests/mock_hip.c`).
- Every GPU module (`MetalBackend`, `HipBackend`, `Inkling2`, `CalibrateProbe`, `Vision`, `AudioVlm`, `Whisper`, `Parakeet`, `Tts`, `Kokoro`, `SnacDecoder`) MUST obtain device handles, compiled libraries/modules, residency tracking, and H2D transfers through `MetalRuntime` or `HipRuntime`. No other file in `engine/` may call `macrdna_metal_ctx_create`, `dlopen` for HIP/CUDA, or `hipModuleLoadData` directly.

### 2. Uniform Modality Backend Lifecycle & Watchdog Heartbeats
- Every non-LLM modality backend interface (`VisionBackend`, `AudioVlmBackend`, `WhisperBackend`, `ParakeetBackend`, `TtsBackend`, `KokoroBackend`, `SnacDecoderBackend`) MUST expose `memory_bytes()` and `unload()`, accept a borrowed `MetalRuntime` or `HipRuntime` handle so waking from `Phase::Dormant` does not reload `metallib` / `hsaco` per modality, and accept an optional heartbeat callback invoked during long synchronous encodes (multi-frame video, long audio) to prevent false `GpuWatchdog` trips.

### 3. Keep Transformer Trunk Forward Loops Backend-Native (Explicit Anti-Pattern Guardrail)
- **Do NOT unify `engine/backend_metal.mm` and `engine/backend_hip.cpp` behind a per-operator virtual kernel-launch seam** (e.g., per-op virtual `rmsnorm`, `rope`, `attn`, `mlp` dispatch).
- `MetalBackend` relies on encoding entire transformer layer ranges into a single `MTLComputeCommandEncoder` to amortize Metal command-encoding overhead; `HipBackend` over Thunderbolt 5 relies on whole-trunk `HipGraphDecodeCache` indirect capture and cross-layer `next_layer_fused_norm_w` fusion to eliminate host dispatch bubbles. A per-op virtual seam fights both hardware execution models and fails the deletion test.
- Within `engine/backend_hip.cpp`, consolidate remaining split single-slot vs. batched forward loops onto a unified batch descriptor (`SlotBatchSpec`) matching `MetalBackend`, without merging Metal and HIP trunk loops.

### 4. Extract Non-Trunk Capabilities Behind Focused Seams
- **Speculative Drafters (`engine/spec_drafter.h`):** Isolate `External`, `Mtp`, `DFlash2`, `Eagle3`, `Ngram`, and `PredictionCursor` behind a unified `SpecDrafter` seam. The only trunk interface required on `ComputeBackend` is capturing selected layer hidden states (`[n_tokens, n_taps * d_model]`). Remove sidecar drafter model state and slot-0-only drafter virtuals from `ComputeBackend` and `backend_{cpu,metal,hip}`.
- **Shared Host Materializer & Scope Capture:** Extract ADR-0002-compliant host tensor dequantization/upload helpers (`materialize_rows`, `load_1d`, `load_2d`) into `engine/weight_materializer.{h,cpp}` and Scope step-capture host math into `engine/scope_capture.{h,cpp}`.
- **Single GGML Kernel Index & Typed HIP Launches:** Define one canonical `ggml_type_index(GgmlType)` mapping in `engine/quant_format.h` shared by `metal_quant_ops.mm` and `hip_quant_ops.cpp` (eliminating divergent per-backend index tables). Replace untyped `void *params[]` arrays in core HIP launches with typed parameter structs or type-checked launch helpers so ABI mismatches fail at compile time.
- **Explicit Capability Queries Over Optional Stubs:** Optional backend capabilities (Scope instrumentation, runtime LoRA, MoE expert cache, paged KV pool) MUST be exposed via explicit capability interfaces (returning `nullptr` when unsupported) rather than accumulating `-ENOTSUP` virtual stubs on `ComputeBackend`.

### 5. Preserve Device-Specific `MoeExpertCache` Synchronization
- Concentrate wave upload completion, torn-upload invalidation, and slot remapping ownership rules in `engine/moe_expert_cache.{h,cpp}` so Metal and HIP adapters cannot diverge on failure/reuse semantics, while preserving each device's intentional synchronization model (Metal wave waits vs. HIP asynchronous stream copies).

---

## Considered Options & Rejected Alternatives

1. **Per-operator virtual GPU abstraction (`GpuOps::rmsnorm()`, `GpuOps::attn()`, …):** Rejected. Destroys whole-range Metal command encoding and Thunderbolt 5 `HipGraphDecodeCache` indirect capture, while still requiring device-specific fused kernels.
2. **Leaving modality stacks self-contained:** Rejected. Verified to duplicate ~3,000+ LOC across 20 GPU files, create extra `MTLCommandQueue` / `hipModule_t` instances against Apple DART limits, omit BAR0 H2D chunking on 7 HIP stacks, and prevent offline `mock_hip.c` testing of modality code.
3. **Merging Metal and HIP `MoeExpertCache` synchronization:** Rejected. Metal's unified-memory wave synchronization and HIP's discrete-VRAM async H2D stream synchronization exist for hardware reasons; only ownership and invalidation rules belong in the shared planner.

---

## Owning-Module Seam Map

| Responsibility | Owning Module(s) | Non-Owning Modules (Must Delegate) |
|---|---|---|
| Metal context, `metallib`, residency, `Cmd` batching | `engine/metal_runtime.{h,mm}`, `engine/metal_residency.{h,mm}` | `backend_metal.mm`, `inkling2_metal.mm`, `calibrate_probe_metal.mm`, all 7 modality `*_metal.mm` |
| HIP/CUDA `dlopen`, `hsaco`, streams, BAR0 chunked H2D, mock seam | `engine/hip_runtime.{h,cpp}` | `backend_hip.cpp`, `inkling2_hip.cpp`, `calibrate_probe_hip.cpp`, all 7 modality `*_hip.cpp` |
| ADR-0002 host weight materialization helpers | `engine/weight_materializer.{h,cpp}` | All modality and backend weight loaders |
| Scope step-capture host math | `engine/scope_capture.{h,cpp}` | `backend_{cpu,metal,hip}`, `inkling2_{cpu,metal,hip}` |
| Speculative drafter orchestration & sidecar execution | `engine/spec_drafter.{h,cpp}`, `engine/{dflash2,eagle3,draft_hybrid,prediction_cursor,spec_adaptive}_*` | `ComputeBackend`, `backend_{cpu,metal,hip}`, `scheduler_exec.cpp` |
| Canonical GGML variant index | `engine/quant_format.h` | `engine/metal_quant_ops.mm`, `engine/hip_quant_ops.cpp` |
| Whole-trunk transformer forward execution | `engine/backend_metal.mm`, `engine/backend_hip.cpp`, `engine/backend_cpu.cpp` | Never abstracted into per-op virtual dispatch |

---

## Automated Enforcement

`scripts/check-runtime-seams.sh` (`make check-runtime-seams`, invoked automatically by `make test-asan`) mechanically verifies:
1. **Single Metal bring-up owner:** Zero calls to `macrdna_metal_ctx_create` or `MTLCreateSystemDefaultDevice` anywhere in `engine/` outside `engine/metal_runtime.mm` (plus `engine/scheduler.cpp` if owning the top-level shared `MetalRuntime` bootstrap).
2. **Single HIP/CUDA bring-up owner:** Zero `dlopen(` for HIP/CUDA libraries and zero `hipModuleLoadData` / `hipModuleLoad` calls anywhere in `engine/` outside `engine/hip_runtime.cpp`.
3. **No divergent GGML variant index tables:** Single `ggml_type_index` definition in `engine/quant_format.h`; zero duplicate `ggml_variant(` / `ggml_type_index(` switches in `engine/metal_quant_ops.mm` or `engine/hip_quant_ops.cpp`.
4. **No new drafter virtuals on `ComputeBackend`:** Zero `dflash2` or `eagle3` method declarations in `engine/backend.h` once `SpecDrafter` extraction completes.

During incremental migration, `scripts/check-runtime-seams.sh` may carry an explicit, shrinking transitional allowlist (for example allowing `backend_metal.mm` and `backend_hip.cpp` while modality migration lands first), which MUST be emptied before this ADR transitions from `proposed` to `accepted`. Any intentional change to these seams MUST update this ADR and `scripts/check-runtime-seams.sh` in the same PR.
