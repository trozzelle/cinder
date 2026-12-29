# ADR 0004: Single-Source State, Scratch & Partition Memory Geometry

Status: accepted

## Context

Cinder operates under hard physical memory limits on Apple Silicon unified memory (`recommendedMaxWorkingSetSize`) and AMD Radeon AI PRO R9700 over Thunderbolt 5 (`32 GB` GDDR6, `~2,047 MiB` Apple DART IOVA window, `256 MiB` BAR0 aperture). Accurate pre-load VRAM and RAM sizing governs auto-placement (`--mode auto`), `Multi-Model Router` pool reservations (`DevicePoolManager`), `layer-split` / `expert-split` / `prefill-accel` partition cuts, and `KvBlockPool` capacity.

Historically, five separate modules independently derived per-layer KV, sliding-window attention (SWA) ring, QSA/DSA indexer, recurrent state, activation scratch, speculative drafter, and modality placement budgets from `ModelConfig` — and duplicate split-layer / expert-ratio / auto-ISQ solvers lived across `src/fit/model_fit.cpp`, `src/runtime/scheduler/scheduler.cpp`, and `src/cli/cinder_device_pool.cpp`.

This ADR establishes a single zero-GPU authority for state geometry, scratch sizing, physical KV-pool accounting, and partition placement.

---

## Contract Invariants (Non-Negotiable)

### 1. One Zero-GPU Geometry & Sizing Authority (`src/fit/model_memory_geometry.{h,cpp}`)
- `src/fit/model_memory_geometry.{h,cpp}` MUST remain strictly zero-GPU (no Metal, HIP, CUDA, or `macrdna` runtime headers) so both inference/server libraries (`src/`) and `src/cli/` link it directly.
- It is the sole owner of:
  1. **Backend state geometry:** `build_backend_state_geometry(const ModelConfig &, uint32_t layer_start, uint32_t layer_end, ...)` consumed by `BackendStateCoordinator`, `CpuRefBackend`, `MetalBackend`, and `HipBackend`.
  2. **Per-layer state & weight byte accounting:** Exact KV, SWA ring, QSA/DSA indexer, PLE, and recurrent-state byte calculations for any layer range `[layer_start, layer_end)` using actual `context_len`, `prefill_chunk`, `n_slots`, `kv_type_k`/`kv_type_v`, and `RecurrentStateFormat`.
  3. **Shared activation/scratch constants & estimator:** Named scratch-dimension constants (`kGeomKdaSubBatch`, `kGeomGlm5SparseItems`, `kGeomGroupedMoeMaxExperts`, `kGeomGroupedMoeTileRows`, `kGeomMaxGqaSplitK`, `kGeomMlaPrefillScratchBytes`, `kGeomMlaSplitKTargetWg`, `kGeomMlaMaxSplitK`) and `estimate_partition_scratch_bytes()` shared directly between fit planning (`model_fit.cpp`), `DualGpuEngine` (`scheduler.cpp`), and backend `ensure_scratch()` allocations.
  4. **Drafter footprint sizing:** Single DFlash2, EAGLE-3, and external-drafter memory estimator consumed by both `model_fit.cpp` and `src/cli/cinder_device_pool.cpp`.
  5. **Modality placement resolution:** Single `resolve_vision_gpu()` and `resolve_audio_vlm_gpu()` policy shared by `model_fit.cpp` and `DualGpuEngine::init()`.

### 2. Sole Placement Authority & Physical Per-Layer Ownership Pricing
- **`FitPlan` (`plan_model_fit()` and `plan_live_explicit_fit()` in `src/fit/model_fit.{h,cpp}`)** is the sole placement and split-resolution authority for both zero-GPU diagnostics and live engine startup (including physical `kv_pool_tokens` + `kv_pool_grow` pricing via `fit_physical_kv_token_rows()` and geometry-backed partition scratch via `estimate_partition_scratch_bytes()`). Duplicate placement solvers (`resolve_split_layer`, `resolve_hip_experts`, `resolve_prefill_accel_split_layer`) in `src/runtime/scheduler/scheduler.{h,cpp}` and duplicate `FitGpuChoice` / `FitExecMode` types are forbidden.
- **Per-layer ownership pricing:** Split placement planners (`try_layer_split`, `try_layer_split_cached`, `try_prefill_accel`) MUST price each partition by summing the actual per-layer state (fixed SWA rings, full-attention variable KV, indexer rows, recurrent state) and weight bytes owned by layers `[layer_start, layer_end)` via `estimate_partition_state_bytes()`. Dividing aggregate model KV or recurrent state proportionally by `split / n_layers` is forbidden, and hardcoding a `512`-token `prefill_chunk` inside SWA ring sizing is forbidden.
- **Single auto-ISQ ladder:** `resolve_auto_isq_scheme()` (`src/fit/quant_isq.{h,cpp}`) owns the sole descending-precision auto-ISQ ladder (`[None, Q8_0, Mlx4, Q4_0]`); callers MUST delegate rather than maintaining duplicate `IsqScheme` ladders.

### 3. One Modality Placement Truth
- Whatever target (`Metal`, `Hip`, `Cpu`, `Disabled` — matching `VisionGpuChoice`, extensible if CUDA modality backends are added later) `resolve_vision_gpu()` or `resolve_audio_vlm_gpu()` selects for a given `(ExecMode, VisionGpuChoice)` MUST be both the device charged in `FitPlan` (`plan_model_fit`) and the device initialized in `DualGpuEngine::init()`.
- Silent fallback from GPU to CPU on modality `init()` failure does not justify charging a different GPU during placement planning.

### 4. Zero Mirrored Sizing Logic in CLI / Router
- `src/cli/cinder_device_pool.cpp` MUST NOT maintain local copies of drafter, state, or scratch byte formulas. All router VRAM pool reservations derive directly from `model_memory_geometry` and `plan_model_fit`.

### 5. ADR 0002 Lockstep & Allocation-vs-Fit Verification
- All weight byte accounting inside `src/fit/model_memory_geometry.cpp` and `src/fit/model_fit.cpp` MUST use `TensorView::total_nbytes()` or `weight_plane_*_span()` (never raw `.nbytes`), preserving ADR 0002 Invariant 4.
- Memory-accounting tests MUST assert fit/geometry estimates against actual backend `BackendStateCoordinator` / `alloc_state_paged` / `ensure_scratch` allocations (not against hand-copied copies of the estimator formula).

---

## Considered Options & Rejected Alternatives

1. **Keep coarse heuristics in `model_fit.cpp` and pad safety margins:** Rejected. Large static margins falsely reject models that fit on the 32 GB R9700, while still underestimating high-`max_batch_size`, large-`prefill_chunk`, MLA, mHC, and asymmetric SWA/Full splits.
2. **Make `model_fit` depend on backend classes (`MetalBackend` / `HipBackend`):** Rejected. `cinder info`, `cinder models --fit`, `cinder serve --estimate-only`, and `Multi-Model Router` must run zero-GPU without initializing Metal or `macrdnad`.
3. **Keep `cinder_device_pool.cpp` mirrored helpers to avoid header coupling:** Rejected. Already caused maintenance drift; keeping `model_memory_geometry.{h,cpp}` strictly zero-GPU solves header coupling cleanly.

---

## Owning-Module Seam Map

| Responsibility | Owning Module | Non-Owning Modules (Must Delegate) |
|---|---|---|
| `BackendStateGeometry` construction | `src/fit/model_memory_geometry.{h,cpp}` | `backend_cpu.cpp`, `backend_metal.mm`, `backend_hip.cpp`, `backend_state_coordinator.cpp` |
| Per-layer KV / SWA / QSA / DSA / recurrent byte sizing | `src/fit/model_memory_geometry.{h,cpp}` | `model_fit.cpp`, `scheduler.cpp`, `backend_state_coordinator.cpp` |
| Shared scratch sizing constants & workspace estimates | `src/fit/model_memory_geometry.{h,cpp}` | `model_fit.cpp`, `scheduler.cpp`, `backend_metal.mm`, `backend_hip.cpp` |
| Drafter & modality placement sizing | `src/fit/model_memory_geometry.{h,cpp}` | `model_fit.cpp`, `scheduler.cpp`, `src/cli/cinder_device_pool.cpp` |
| Fit decision, physical KV pool sizing & multi-GPU placement search | `src/fit/model_fit.{h,cpp}` (`plan_model_fit()`, `plan_live_explicit_fit()`) | `scheduler.cpp`, `server.cpp`, `src/cli/cinder_device_pool.cpp`, `src/cli/cinder_models.cpp` |
| Auto-ISQ precision ladder | `src/fit/quant_isq.{h,cpp}` (`resolve_auto_isq_scheme()`) | `scheduler.cpp`, `model_session_bootstrap.cpp`, `src/cli/cinder_{device_pool,models}.cpp` |

---

## Automated Enforcement

1. **ADR 0002 multi-plane VRAM guard (`scripts/check-format-seams.sh` rule 3):** Enforces zero raw `.nbytes` / `->nbytes` accesses in `src/fit/model_memory_geometry.cpp` and `src/fit/model_fit.cpp` (must use `TensorView::total_nbytes()` or `weight_plane_*_span()`).
2. **Transitive zero-GPU header isolation (`scripts/check-runtime-seams.sh`):** Walks transitive local `"..."` includes from `src/fit/model_memory_geometry.{h,cpp}` and `src/fit/model_fit.{h,cpp}` to verify zero direct or transitive Metal, HIP, CUDA, `<macrdna/...>`, `scheduler.h`, or `backend.h` includes.
3. **Single placement solver, single auto-ISQ ladder & zero mirrored router sizing (`scripts/check-serving-seams.sh`):**
   - Forbids `FitGpuChoice`, `enum FitExecMode`, and `static_cast<ExecMode>` / `static_cast<GpuChoice>` bridges across `src/`, `apps/`, and `tests/`.
   - Forbids duplicate scheduler placement solvers (`resolve_split_layer`, `resolve_prefill_accel_split_layer`, `resolve_hip_experts`) in `src/runtime/scheduler/scheduler.{h,cpp}`.
   - Forbids duplicate `IsqScheme` auto-ISQ ladders (e.g., duplicate `kLadder` arrays/lists) outside `src/fit/quant_isq.cpp`.
   - Forbids `estimate_router_dflash2_bytes` / `estimate_router_eagle3_bytes` duplicates in `src/cli/cinder_device_pool.cpp`.
4. **Offline parity tests (`make test-asan`):** Include heterogeneous SWA/Full asymmetric split tests (verifying per-partition ownership pricing and physical `kv_pool_tokens` + `kv_pool_grow`), `SingleHip` Audio-VLM placement parity tests, and `BackendStateCoordinator` allocation-vs-estimate checks across `Mamba2`, `ShortConv`, `Mla`, `Glm5Next`, and `Gemma3n`.

Any change that intentionally alters these seams MUST update this ADR and the corresponding check script in the same PR.
