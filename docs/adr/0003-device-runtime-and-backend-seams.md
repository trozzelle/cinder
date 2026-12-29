# ADR 0003: Shared Device Runtimes & Backend Decomposition Seams

Status: accepted

## Context

Cinder executes language, vision, audio-VLM, speech-to-text, and text-to-speech checkpoints across Apple Silicon Metal 4 and AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201`) HIP 7 / CUDA backends over Thunderbolt 5.

As multimodal and speech stacks (`vision`, `audio_vlm`, `whisper`, `parakeet`, `tts`, `kokoro`, `snac_decoder`), looped architectures (`inkling2`), and calibration probes grew rapidly, ten Metal modules and ten HIP modules each implemented independent GPU bring-up: `macrdna_metal_ctx_create`, `metallib` discovery, command-buffer batching (`Cmd`), `dlopen("libamdhip64.dylib")`, 18-symbol resolution, and `hipModuleLoadData("r9700_ops.hsaco")` (plus `cuModuleLoad` / `cuModuleLoadData` on CUDA paths). That duplication wastes scarce Thunderbolt 5 DART IOVA (`~2,047 MiB`) and BAR0 (`256 MiB`) resources when encoders co-reside with `DualGpuEngine`, leaves modality stacks without `MetalResidencySet`, BAR0 H2D chunking, `CINDER_METAL_KERNELS_PATH` include inlining, shared CUDA runtime support, or explicit runtime/path injection (forcing tests to mutate process-global `CINDER_HIP_LIB` / `CINDER_HSACO` env vars), and omits uniform `memory_bytes()` / `unload()` and `GpuWatchdog` heartbeat hooks.

In parallel, `ComputeBackend` (`src/backend/common/backend.h`) grew to 95 methods (69 optional virtual stubs returning `-ENOTSUP` / no-op) while sidecar speculative drafters (`DFlash2`, `EAGLE-3`, native `MTP`), Scope capture math, host weight materialization, divergent GGML variant tables, and untyped HIP `void *params[]` launches accumulated inside `src/backend/metal/backend_metal.mm` and `src/backend/hip/backend_hip.cpp`.

This ADR defines the binding contract for shared GPU runtime plumbing and for shrinking backend monoliths without compromising Metal 4 or Thunderbolt 5 R9700 execution performance.

---

## Contract Invariants (Non-Negotiable)

### 1. One Shared `MetalRuntime` and One Shared `HipRuntime` (Zero Private GPU Bring-Up)
- **Metal 4 (`src/backend/metal/metal_runtime.{h,mm}`):** Exposes a pure-C++ header surface (`#ifdef __OBJC__`-guarding Objective-C `<Metal/Metal.h>` types so `.cpp` callers such as `src/runtime/scheduler/scheduler.cpp` and `src/runtime/calibrate/calibrate_probe_hip.cpp` can obtain a shared `macrdna_metal_ctx_t` without compiling as Objective-C++). Owns shared/borrowed `macrdna_metal_ctx_t` lifecycle, `recommended_max_working_set_bytes` queries, `MTLLibrary` discovery and compilation (including `CINDER_METAL_KERNELS_PATH` local `#include` inlining and embedded-source fallback), `MetalResidencyTracker` integration, and reusable command-buffer batching (`MetalCmdBatch`).
- **HIP 7 / CUDA (`src/backend/hip/hip_runtime.{h,cpp}`):** Owns process-shared `dlopen` (`RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE`) of `libamdhip64.dylib` / `libcuda.dylib` (and `test_mock_hip.dylib` / `test_mock_cuda.dylib` via explicit runtime/path injection without mutating process-global env vars), symbol resolution, cached `r9700_ops.hsaco` / `.cubin` module loading with ELF / offload-bundle validation, stream/event lifecycle, and BAR0-safe chunked H2D staging (`<= 128 MiB` chunks aligned to `16 KiB` pages).
- Every GPU module (`MetalBackend`, `HipBackend`, `Inkling2`, `CalibrateProbe`, `Vision`, `AudioVlm`, `Whisper`, `Parakeet`, `Tts`, `Kokoro`, `SnacDecoder`) MUST obtain device handles, compiled libraries/modules, residency tracking, and H2D transfers through `MetalRuntime` or `HipRuntime`. No other file in `src/` or `apps/` may call `macrdna_metal_ctx_create`, `dlopen` for HIP/CUDA, `hipModuleLoadData` / `hipModuleLoad`, or `cuModuleLoadData` / `cuModuleLoad` directly.

### 2. Uniform Modality Backend Lifecycle & Watchdog Heartbeats
- Every non-LLM modality backend interface (`VisionBackend`, `AudioVlmBackend`, `WhisperBackend`, `ParakeetBackend`, `TtsBackend`, `KokoroBackend`, `SnacDecoderBackend`) MUST expose `memory_bytes()` and `unload()`, accept a borrowed `MetalRuntime` or `HipRuntime` handle so waking from `Phase::Dormant` does not reload `metallib` / `hsaco` per modality, and accept an optional heartbeat callback invoked during long synchronous encodes (multi-frame video, long audio) to prevent false `GpuWatchdog` trips.

### 3. Keep Transformer Trunk Forward Loops Backend-Native (Explicit Anti-Pattern Guardrail)
- **Do NOT unify `src/backend/metal/backend_metal.mm` and `src/backend/hip/backend_hip.cpp` behind a per-operator virtual kernel-launch seam** (e.g., per-op virtual `rmsnorm`, `rope`, `attn`, `mlp` dispatch).
- `MetalBackend` relies on encoding entire transformer layer ranges into a single `MTLComputeCommandEncoder` to amortize Metal command-encoding overhead; `HipBackend` over Thunderbolt 5 relies on whole-trunk `HipGraphDecodeCache` indirect capture and cross-layer `next_layer_fused_norm_w` fusion to eliminate host dispatch bubbles. A per-op virtual seam fights both hardware execution models and fails the deletion test.
- Within `src/backend/hip/backend_hip.cpp`, consolidate remaining split single-slot vs. batched forward loops onto a unified batch descriptor (`HipSlotBatchSpec`, matching `MetalBackend`'s `SlotBatchSpec`), without merging Metal and HIP trunk loops.

### 4. Extract Non-Trunk Capabilities Behind Focused Seams
- **Speculative Drafters, Topology Routing & Slot State (`src/runtime/spec/spec_drafter.{h,cpp}`, `src/runtime/scheduler/scheduler_topology.{h,cpp}`):** Unify speculative scheduling (`External`, `Mtp`, `DFlash2`, `Eagle3`, `Ngram`, `PredictionCursor`) behind `SpecDrafter`'s single `propose_slot0_round()` / `commit_slot0_round()` contract so `DualGpuEngine::ExecState` does not branch across six drafter protocols inline. Remove all `dflash2` and `eagle3` virtuals from `ComputeBackend`, exposing sidecar capability through `SidecarDrafterHost *sidecar_drafter_host()` plus trunk `set_hidden_tap_layers()` and unified target hidden-tap staging. Standalone `SidecarMetalHost` (`src/backend/metal/sidecar_metal.{h,mm}`) and `SidecarHipHost` (`src/backend/hip/sidecar_hip.{h,cpp}`) adapters own DFlash2/EAGLE-3 drafter execution and weights via `SidecarTargetBridge` (`src/runtime/spec/spec_drafter.h`), while `CpuRefBackend` implements `SidecarDrafterHost` in-process and trunk backends retain target tap staging and native embedded `MTP` (`ExpertSlice::load_mtp` `nextn` draft blocks with zero-copy `macrdna_metal_buf_t` export, driven through `MtpSpecDrafter`) rather than forcing native `MTP` through `DFlash2`/`EAGLE-3` hidden taps. Route topology execution, KV-holder selection, and slot-0 evaluation targeting (`resolve_slot0_eval_target()`) through polymorphic `TopologyRunner` strategies, and isolate preemption-portable per-slot state in `ResumableSlotState` (`src/runtime/scheduler/scheduler_exec.cpp`) separately from slot-0-only hybrid speculative state.
- **Shared Host Materializer, Pre-Upload Speech Loaders, Scope Capture & UTF-8 Grammar Emitter:** Centralize ADR-0002-compliant host tensor dequantization/upload helpers (`materialize_rows`, `load_1d`, `load_2d`) in `src/formats/weight_materializer.{h,cpp}`, shared pre-upload speech weight loaders in `KokoroHostWeights` / `kokoro_load_host_weights()` (`src/modalities/tts/kokoro/kokoro_backend.h`, `src/modalities/tts/kokoro/kokoro_cpu.cpp`) and `SnacHostWeights` / `snac_load_host_weights()` (`src/modalities/tts/snac/snac_decoder_backend.h`, `src/modalities/tts/snac/snac_decoder_cpu.cpp`), Scope step-capture host math in `src/backend/common/scope_capture.{h,cpp}`, and Unicode scalar-set / UTF-8 CFG range lowering in `src/text/grammar_utf8.h` (`src/text/grammar.cpp`, `src/text/grammar_gbnf.cpp`).
- **Single GGML Kernel Index & Typed HIP Launches:** Define one canonical `ggml_type_index(GgmlType)` mapping in `src/quant/quant_format.h` shared by `metal_quant_ops.mm` and `hip_quant_ops.cpp` (eliminating divergent per-backend index tables). Replace untyped `void *params[]` arrays in core HIP launches with compile-time type-checked `launch()` / `launch3d()` helpers (`HipRuntime`, `HipQuantLaunchCtx`, `HipBackend`) so ABI mismatches fail at compile time.
- **Explicit Capability Queries Over Optional Stubs (`src/backend/common/backend_capabilities.h`):** Optional backend capabilities (`ScopeCapability`, `LoraCapability`, `MoeCacheCapability`) MUST be exposed via explicit capability interfaces (`scope_capability()`, `lora_capability()`, `moe_cache_capability()` returning `nullptr` when unsupported) rather than accumulating `-ENOTSUP` virtual stubs on `ComputeBackend`.

### 5. Preserve Device-Specific `MoeExpertCache` Synchronization
- Concentrate wave upload completion, torn-upload invalidation, and slot remapping ownership rules in `src/backend/common/moe_expert_cache.{h,cpp}` so Metal and HIP adapters cannot diverge on failure/reuse semantics, while preserving each device's intentional synchronization model (Metal wave waits vs. HIP asynchronous stream copies).

---

## Considered Options & Rejected Alternatives

1. **Per-operator virtual GPU abstraction (`GpuOps::rmsnorm()`, `GpuOps::attn()`, …):** Rejected. Destroys whole-range Metal command encoding and Thunderbolt 5 `HipGraphDecodeCache` indirect capture, while still requiring device-specific fused kernels.
2. **Leaving modality stacks self-contained:** Rejected. Verified to duplicate ~3,000+ LOC across 20 GPU files, create extra `MTLCommandQueue` / `hipModule_t` instances against Apple DART limits, omit BAR0 H2D chunking and shared CUDA runtime support on 7 HIP stacks, and force offline `mock_hip.c` modality tests to mutate process-global `CINDER_HIP_LIB` / `CINDER_HSACO` env vars instead of injecting runtime paths.
3. **Merging Metal and HIP `MoeExpertCache` synchronization:** Rejected. Metal's unified-memory wave synchronization and HIP's discrete-VRAM async H2D stream synchronization exist for hardware reasons; only ownership and invalidation rules belong in the shared planner.

---

## Owning-Module Seam Map

| Responsibility | Owning Module(s) | Non-Owning Modules (Must Delegate) |
|---|---|---|
| Metal context, `metallib`, residency, `Cmd` batching | `src/backend/metal/metal_runtime.{h,mm}`, `src/backend/metal/metal_residency.{h,mm}` | `backend_metal.mm`, `inkling2_metal.mm`, `calibrate_probe_metal.mm`, `calibrate_probe_hip.cpp`, `scheduler.cpp`, all 7 modality `*_metal.mm` |
| HIP/CUDA `dlopen`, `hsaco`, streams, BAR0 chunked H2D, mock seam | `src/backend/hip/hip_runtime.{h,cpp}` | `backend_hip.cpp`, `inkling2_hip.cpp`, `calibrate_probe_hip.cpp`, all 7 modality `*_hip.cpp` |
| ADR-0002 host weight materialization & pre-upload speech loaders | `src/formats/weight_materializer.{h,cpp}`, `src/modalities/tts/kokoro/kokoro_{backend.h,cpu.cpp}` (`KokoroHostWeights`, `kokoro_load_host_weights()`), `src/modalities/tts/snac/snac_decoder_{backend.h,cpu.cpp}` (`SnacHostWeights`, `snac_load_host_weights()`) | `Kokoro{Cpu,Metal,Hip}Backend::init()`, `SnacDecoder{Cpu,Metal,Hip}Backend::init()`, and other modality and backend weight loaders |
| Scope step-capture host math | `src/backend/common/scope_capture.{h,cpp}` | `backend_{cpu,metal,hip}`, `inkling2_{cpu,metal,hip}` |
| Unicode scalar-set & UTF-8 CFG range emitter | `src/text/grammar_utf8.h` | `src/text/grammar.cpp`, `src/text/grammar_gbnf.cpp` |
| Optional backend capabilities (Scope, LoRA, MoE cache) | `src/backend/common/backend_capabilities.h` | `ComputeBackend` (no `-ENOTSUP` stubs), `scheduler*.cpp`, `scope_lens.{h,cpp}` |
| Topology orchestration, KV ownership & slot-0 eval routing | `src/runtime/scheduler/scheduler_topology.{h,cpp}` (`TopologyRunner`, `resolve_slot0_eval_target()`) | `src/runtime/scheduler/scheduler_exec.cpp` (`ResumableSlotState` only) |
| Speculative drafter orchestration & sidecar execution | `src/runtime/spec/spec_drafter.{h,cpp}`, `src/backend/{metal,hip}/sidecar_{metal,hip}.*`, `src/formats/{dflash2,eagle3}_model.*`, `src/runtime/spec/{draft_hybrid,spec_adaptive}.*`, `src/text/prediction_cursor.*` | `ComputeBackend` (`sidecar_drafter_host()` & `SidecarTargetBridge`), `backend_{cpu,metal,hip}` (retain trunk tap staging & native `MTP`), `scheduler_exec.cpp` |
| Canonical GGML variant index | `src/quant/quant_format.h` | `src/backend/metal/quant/metal_quant_ops.mm`, `src/backend/hip/quant/hip_quant_ops.cpp` |
| Whole-trunk transformer forward execution | `src/backend/metal/backend_metal.mm`, `src/backend/hip/backend_hip.cpp`, `src/backend/cpu/backend_cpu.cpp` | Never abstracted into per-op virtual dispatch |

---

## Automated Enforcement

`scripts/check-runtime-seams.sh` (`make check-runtime-seams`, invoked automatically by `make test-asan`) mechanically verifies:
1. **Single Metal bring-up owner:** Zero calls to `macrdna_metal_ctx_create` or `MTLCreateSystemDefaultDevice` anywhere in `src/` or `apps/` outside `src/backend/metal/metal_runtime.{h,mm}` (`METAL_TRANSITIONAL_ALLOWLIST` is empty).
2. **Single HIP/CUDA bring-up owner:** Zero `dlopen(` for GPU libraries (only non-GPU `libespeak-ng` in `src/modalities/tts/kokoro/kokoro_g2p.cpp` is allowlisted) and zero `hipModuleLoadData` / `hipModuleLoad` / `cuModuleLoadData` / `cuModuleLoad` calls anywhere in `src/` or `apps/` outside `src/backend/hip/hip_runtime.{h,cpp}` (`HIP_TRANSITIONAL_ALLOWLIST` is empty).
3. **No divergent GGML variant index tables:** Single `kGgmlTypeCount` / `ggml_type_index` definition in `src/quant/quant_format.h`; zero duplicate `ggml_type_index(` definitions or legacy `ggml_variant(` references elsewhere in `src/` or `apps/`.
4. **Zero-GPU transitive include isolation:** `src/fit/model_fit.{h,cpp}`, `src/core/engine_{options,config}.h`, `src/fit/cli_options.h`, `src/fit/model_memory_geometry.{h,cpp}`, `src/backend/common/scope_capture.{h,cpp}`, and `src/core/snapshot_disk_codec.{h,cpp}` never transitively include GPU runtime, backend, or scheduler headers.
5. **No drafter-specific virtuals on `ComputeBackend`:** Zero `dflash2` or `eagle3` method declarations in `src/backend/common/backend.h`.
6. **Single-entry `SpecDrafter` contract:** Zero legacy `propose_slot0(` or `commit_slot0(` entry points in `src/runtime/spec/spec_drafter.h`; `propose_slot0_round()` and `commit_slot0_round()` remain the sole round entry points.

Any intentional change to these seams MUST update this ADR and `scripts/check-runtime-seams.sh` in the same PR.
