# ADR 0004: Single-Source State, Scratch & Partition Memory Geometry

Status: accepted

## Context

Cinder operates under hard physical memory limits on Apple Silicon unified memory (`recommendedMaxWorkingSetSize`) and AMD Radeon AI PRO R9700 over Thunderbolt 5 (`32 GB` GDDR6, `~2,047 MiB` Apple DART IOVA window, `256 MiB` BAR0 aperture). Accurate pre-load VRAM and RAM sizing governs auto-placement (`--mode auto`), `Multi-Model Router` pool reservations (`DevicePoolManager`), `layer-split` / `expert-split` / `prefill-accel` partition cuts, and `KvBlockPool` capacity.

Currently, five separate modules independently derive per-layer KV, sliding-window attention (SWA) ring, QSA/DSA indexer, recurrent state, activation scratch, speculative drafter, and modality placement budgets from `ModelConfig`:
- `engine/model_fit.cpp` apportions aggregate KV and recurrent state linearly by layer count (`split / n_layers`) across heterogeneous SWA/Full splits, hardcodes a `512`-token chunk for SWA rings, uses a coarse heuristic for LLM activation scratch, and charges `audio_vlm_bytes` to Metal under `VisionGpuChoice::Auto`.
- `engine/scheduler.cpp` computes a separate 172-line scratch formula duplicating internal `HipBackend` constants (`192 MiB` MLA buffer, `kGlm5SparseItems`, `kKdaSubBatch`), a second per-layer state estimator, and loads `audio_vlm_backend_` on HIP under `ExecMode::SingleHip`.
- `engine/backend_state_coordinator.cpp` implements a third per-layer state sizing switch.
- `engine/backend_cpu.cpp`, `engine/backend_metal.mm`, and `engine/backend_hip.cpp` each hand-build `BackendStateGeometry` with slightly different `ModelConfig` guards (`n_kv_heads`, `sliding_window`, `has_ple`, `mtp_dsa_idx_dim`).
- `src/cli/cinder_device_pool.cpp` copy-pastes DFlash2 and EAGLE-3 drafter byte estimators from `engine/model_fit.cpp` to avoid pulling GPU headers into the CLI.

This ADR establishes a single zero-GPU authority for state geometry, scratch sizing, and partition memory accounting.

---

## Contract Invariants (Non-Negotiable)

### 1. One Zero-GPU Geometry & Sizing Authority (`engine/model_memory_geometry.{h,cpp}`)
- `engine/model_memory_geometry.{h,cpp}` MUST remain strictly zero-GPU (no Metal, HIP, CUDA, or `macrdna` runtime headers) so both `engine/` and `src/cli/` link it directly.
- It is the sole owner of:
  1. **Backend state geometry:** `build_backend_state_geometry(const ModelConfig &, uint32_t layer_start, uint32_t layer_end, ...)` consumed by `BackendStateCoordinator`, `CpuRefBackend`, `MetalBackend`, and `HipBackend`.
  2. **Per-layer state & weight byte accounting:** Exact KV, SWA ring, QSA/DSA indexer, PLE, and recurrent-state byte calculations for any layer range `[layer_start, layer_end)` using actual `context_len`, `prefill_chunk`, `n_slots`, `kv_type_k`/`kv_type_v`, and `RecurrentStateFormat`.
  3. **Shared activation/scratch constants & estimator:** Named scratch-dimension constants (`kKdaSubBatch`, `kGlm5SparseItems`, `kGroupedMoeMaxExperts`, `kMaxGqaSplitK`, MLA workspace bounds) shared directly between fit planning (`model_fit.cpp`), `DualGpuEngine` (`scheduler.cpp`), and backend `ensure_scratch()` allocations.
  4. **Drafter footprint sizing:** Single DFlash2, EAGLE-3, and external-drafter memory estimator consumed by both `model_fit.cpp` and `src/cli/cinder_device_pool.cpp`.
  5. **Modality placement resolution:** Single `resolve_vision_gpu()` and `resolve_audio_vlm_gpu()` policy shared by `model_fit.cpp` and `DualGpuEngine::init()`.

### 2. Per-Layer Ownership Pricing (No Linear Depth Apportionment)
- Split placement planners (`try_layer_split`, `try_layer_split_cached`, `try_prefill_accel`, `resolve_split_layer`) MUST price each partition by summing the actual per-layer state (fixed SWA rings, full-attention variable KV, indexer rows, recurrent state) and weight bytes owned by layers `[layer_start, layer_end)`.
- Dividing aggregate model KV or recurrent state proportionally by `split / n_layers` is forbidden, and hardcoding a `512`-token `prefill_chunk` inside SWA ring sizing is forbidden.

### 3. One Modality Placement Truth
- Whatever target (`Metal`, `Hip`, `Cpu`, `Disabled` — matching `VisionGpuChoice`, extensible if CUDA modality backends are added later) `resolve_vision_gpu()` or `resolve_audio_vlm_gpu()` selects for a given `(ExecMode, VisionGpuChoice)` MUST be both the device charged in `FitPlan` (`plan_model_fit`) and the device initialized in `DualGpuEngine::init()`.
- Silent fallback from GPU to CPU on modality `init()` failure does not justify charging a different GPU during placement planning.

### 4. Zero Mirrored Sizing Logic in CLI / Router
- `src/cli/cinder_device_pool.cpp` MUST NOT maintain local copies of drafter, state, or scratch byte formulas. All router VRAM pool reservations derive directly from `model_memory_geometry` and `plan_model_fit`.

### 5. ADR 0002 Lockstep & Allocation-vs-Fit Verification
- All weight byte accounting inside `engine/model_memory_geometry.cpp` and `engine/model_fit.cpp` MUST use `TensorView::total_nbytes()` or `weight_plane_*_span()` (never raw `.nbytes`), preserving ADR 0002 Invariant 4.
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
| `BackendStateGeometry` construction | `engine/model_memory_geometry.{h,cpp}` | `backend_cpu.cpp`, `backend_metal.mm`, `backend_hip.cpp`, `backend_state_coordinator.cpp` |
| Per-layer KV / SWA / QSA / DSA / recurrent byte sizing | `engine/model_memory_geometry.{h,cpp}` | `model_fit.cpp`, `scheduler.cpp`, `backend_state_coordinator.cpp` |
| Shared scratch sizing constants & workspace estimates | `engine/model_memory_geometry.{h,cpp}` | `model_fit.cpp`, `scheduler.cpp`, `backend_metal.mm`, `backend_hip.cpp` |
| Drafter & modality placement sizing | `engine/model_memory_geometry.{h,cpp}` | `model_fit.cpp`, `scheduler.cpp`, `src/cli/cinder_device_pool.cpp` |
| Fit decision & multi-GPU placement search | `engine/model_fit.{h,cpp}` | `scheduler.cpp`, `server.cpp`, `src/cli/cinder_device_pool.cpp`, `src/cli/cinder_models.cpp` |

---

## Automated Enforcement

1. **ADR 0002 multi-plane VRAM guard (`scripts/check-format-seams.sh` rule 3):** Add `engine/model_memory_geometry.cpp` alongside the already-enrolled `engine/model_fit.cpp` in the raw-`.nbytes` guard (and sync the prose list in `docs/adr/0002-weight-format-encapsulation-contract.md`) in the same PR that creates `engine/model_memory_geometry.cpp`.
2. **Transitive zero-GPU header isolation (`scripts/check-runtime-seams.sh`):** Walk transitive local `"..."` includes from `engine/model_memory_geometry.{h,cpp}` and `engine/model_fit.{h,cpp}` to verify zero direct or transitive Metal, HIP, CUDA, `<macrdna/...>`, `scheduler.h`, or `backend.h` includes (`engine/model_fit.cpp` drops `#include "scheduler.h"` once ADR 0005's `engine/engine_options.h` lands).
3. **No mirrored router drafter sizing (`scripts/check-serving-seams.sh`):** Verify zero `estimate_router_dflash2_bytes` / `estimate_router_eagle3_bytes` duplicates in `src/cli/cinder_device_pool.cpp`.
4. **Offline parity tests (`make test-asan`):** Include heterogeneous SWA/Full asymmetric split tests (verifying per-partition ownership pricing), `SingleHip` Audio-VLM placement parity tests, and `BackendStateCoordinator` allocation-vs-estimate checks across `Mamba2`, `ShortConv`, `Mla`, `Glm5Next`, and `Gemma3n`.

Any change that intentionally alters these seams MUST update this ADR and the corresponding check script in the same PR.
