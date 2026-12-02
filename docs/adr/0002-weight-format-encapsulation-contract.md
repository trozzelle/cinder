# ADR 0002: Weight Format Encapsulation Contract

Status: accepted

## Context

Cinder's inference engine (`engine/`) executes quantized and unquantized checkpoints symmetrically across three native backends: `CpuRefBackend`, `MetalBackend` (Apple Silicon Metal 4 MSL), and `HipBackend` (AMD Radeon AI PRO R9700 `gfx1201` HIP 7).

Early MLX Affine support coupled new weight formats to four places simultaneously:
1. Private numeric IDs (`>= 100`) appended to `GgmlType`.
2. Hardcoded 1D row-strided `rows * row_bytes` upload/slicing assumptions inside `MetalBackend`, `HipBackend`, and `ModelWeightManifest`.
3. Per-boot CPU repacking of multi-tensor safetensors weights into interleaved 1D blocks.
4. Format-specific GPU kernels embedded directly inside monolithic `metal_ops.metal` and `r9700_ops.hip`.

PRs #20–#24 eliminated those couplings by introducing `WeightBundle` + `PlaneLayout`, shared `SafetensorsHfArchive` + `open_model_store()`, runtime-extensible per-backend quant registries (`QuantCpuOps`, `MetalQuantOps`, `HipQuantOps` + `HipQuantDeviceOps`), modular per-format kernel files (`quant_ggml.*`, `quant_mlx.*`), and zero-copy native 3-plane MLX execution.

This ADR defines the **binding architectural contract** for adding new weight formats (e.g., EXL3, FP8 2D block-scaled, AWQ, GPTQ, ParoQuant) and for modifying existing ones (GGUF, MLX Affine) without re-introducing coupling.

---

## Contract Invariants (Non-Negotiable)

### 1. Keep `GgmlType` Strictly Pure GGUF
- `enum class GgmlType` (`engine/model_config.h`) MUST contain **only** upstream GGUF v2/v3 numeric IDs (`F32`, `F16`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `BF16`, `Unknown`).
- Non-GGUF formats MUST NOT add private `GgmlType` IDs (no `>= 100` entries). They identify themselves with a distinct `WeightFormat` enumerator and set `TensorView::type = GgmlType::Unknown` and `WeightBundle::ggml_type = GgmlType::Unknown`.
- Format-specific parameters travel in `WeightBundle` (`bits`, `group_size`, `format_flags`, `format_meta[2]`) and `WeightPlane` (`dtype`, `layout`, `row_bytes`, `expert_stride`, `tile_r`, `tile_k`).

### 2. Core Engine Files Must Remain 100% Format-Agnostic (Allowlist Rule)
- **Only** format-owning modules in `engine/` may reference concrete `WeightFormat::*` values:
  - Data contract: `engine/model_config.h`
  - Format loaders & dequantizers: `engine/gguf.{h,cpp}`, `engine/ggml_dequant.{h,cpp}`, `engine/*_safetensors.{h,cpp}`
  - Backend quant registries & handlers: `engine/quant_format.{h,cpp}`, `engine/quant_*.{h,cpp}`, `engine/metal_quant_ops.{h,mm}`, `engine/metal_quant_*.{h,mm}`, `engine/hip_quant_ops.{h,cpp}`, `engine/hip_quant_*.{h,cpp}`
- **Every other file in `engine/`** — including `backend_cpu.cpp`, `backend_metal.mm`, `backend_hip.cpp`, `model_weight_manifest.cpp`, `scheduler.cpp`, `scheduler_exec.cpp`, `backend_state_coordinator.cpp`, `kv_block_pool.cpp`, `prefix_cache.cpp`, `server.cpp`, and any newly added core engine file — MUST NOT branch on `WeightFormat::*` or hardcode per-format byte layouts, element alignments, or plane counts.
- All format-specific validation, slicing, dequantization, and kernel launch logic MUST dispatch through:
  - **CPU:** `QuantCpuOps` (`engine/quant_format.{h,cpp}`)
  - **Metal 4:** `MetalQuantOps` / `MetalQuantRegistry` (`engine/metal_quant_ops.{h,mm}`)
  - **HIP 7:** `HipQuantOps` / `HipQuantRegistry` (`engine/hip_quant_ops.{h,cpp}`)
- All per-plane byte sizing, split-row slicing, and 3D expert slicing in backends MUST route through the shared layout-aware helpers in `engine/quant_format.{h,cpp}`:
  - `weight_plane_byte_span()`
  - `weight_plane_row_slice_span()`
  - `weight_plane_expert_slice_span()`

### 3. Represent Multi-Tensor & 2D Formats Natively via `WeightPlane` + `PlaneLayout`
- Every weight tensor exposes up to `kMaxWeightPlanes` (`4`) typed planes via `ModelStore::materialize_bundle()`, tagging each plane with one of the five `PlaneLayout` values:
  - `RowMajor`: 1D row-strided `[R, row_bytes]` (GGML blocks, MLX weights/scales/biases).
  - `Tiled2D`: 2D tile-packed `[ceil(R / tile_r), K / tile_k]` with `tile_r >= 1`, `tile_k >= 1`, and `row_bytes = bytes per tile_r strip` (e.g., EXL3 `16x16` trellis, FP8 `128x128` scale grids).
  - `InputVec`: 1D per-input-feature auxiliary vector `[K]` (`row_bytes = 0`), shared verbatim across row splits (and across experts when `expert_stride == 0`, or per-expert when `expert_stride > 0`, e.g., EXL3 `suh`).
  - `OutputVec`: 1D per-output-row auxiliary vector `[R]` (`row_bytes = elem_bytes`), sliced per row on row splits (e.g., EXL3 `svh`).
  - `OpaqueBlob`: Format-owned blob of `nbytes` (or `expert_stride` per expert); generic row-split returns `-ENOTSUP`.
- Built-in format validators and launchers MUST enforce their expected `PlaneLayout` (e.g., `RowMajor` on `GgmlBlock` and `MlxAffine`) so malformed planes fail fast before GPU upload or kernel launch.
- Multi-plane formats MUST NOT repack into 1D host buffers on boot inside `ModelStore::materialize_tensor()`. Calling `materialize_tensor()` on a multi-plane format MUST fail fast with `-ENOTSUP` **before** reserving host scratch (including for `StackedExperts`).

### 4. Account for All Planes in VRAM & Placement Estimation
- Any VRAM, memory, upload-budget, or split-placement code — specifically across `engine/scheduler.cpp`, `engine/scheduler_exec.cpp`, `engine/backend_metal.mm`, and `engine/backend_hip.cpp` — MUST use `TensorView::total_nbytes()` (overflow-safe sum of `bundle.planes[0..n_planes)` when present) or `weight_plane_*_span()`, and NEVER raw `tv.nbytes` (which covers only plane 0 for multi-plane formats).

### 5. Share Container Plumbing; Isolate Format Loaders Behind `open_model_store()`
- New safetensors-backed formats MUST compose `SafetensorsHfArchive` (`engine/safetensors_hf.{h,cpp}`) for shard `mmap`, `config.json` / `tokenizer.json` parsing, and canonical HF→GGML key mapping rather than duplicating container code or modifying `MlxSafetensorsStore` / `GgufFile`.
- `engine/gguf.{h,cpp}` MUST NOT include `safetensors_hf.h` or `*_safetensors.h`; `engine/safetensors_hf.{h,cpp}` MUST NOT include `gguf.h` or `*_safetensors.h`; each `engine/*_safetensors.{h,cpp}` MUST NOT include `gguf.h` or another format's `*_safetensors.h`.
- Checkpoint format detection lives strictly in `open_model_store()` (`engine/model_store.cpp`). Unsupported `quant_method` directories MUST return `-ENOTSUP` with a descriptive error rather than silently misinterpreting weights.
- If a future format uses a non-safetensors container (e.g., a custom binary archive), it MUST implement `ModelStore` in its own isolated `engine/<fmt>_store.{h,cpp}` wired strictly in `open_model_store()` and add itself to `scripts/check-format-seams.sh` in the same PR.

### 6. Modular Per-Format GPU Kernels & Shared Primitives
- Format-specific GPU kernels MUST reside in dedicated files:
  - `engine/kernels/quant_<fmt>.metal` — included via one `#include` in `engine/kernels/metal_ops.metal` **and** listed in `ENGINE_METAL_KERNEL_SRCS` in `Makefile`.
  - `engine/kernels/quant_<fmt>.hip` — included via one `#include` in `engine/kernels/r9700_ops.hip`.
- Shared math/type/plane-read/activation/wave-reduction helpers live **only** in `engine/kernels/metal_common.metal` and `engine/kernels/hip_common.hip`; shared host/device parameter structs live in `engine/kernels/metal_params.h`.
- Format kernel files (`quant_<fmt>.{metal,hip}`), `metal_ops.metal`, and `r9700_ops.hip` MUST NOT:
  - place format-specific quantized kernels inside `metal_ops.metal`, `r9700_ops.hip`, or another format's `quant_<other>.*` file,
  - `#include` another format's `quant_<other>.{metal,hip}` file, or
  - re-define shared helpers owned by `metal_common.metal` / `hip_common.hip`, or inline raw `__shfl_down` / `__shfl_xor` wave reductions inside `quant_<fmt>.hip` files (use `wave32_*` / `warp_sum_32` from `hip_common.hip`).
- Both the offline `.metallib` build (`xcrun metal`), the runtime MSL `#include` inliner (`CINDER_METAL_KERNELS_PATH`), and the `gfx1201` `.hsaco` build (`scripts/cinder-hipcc.sh`) MUST compile cleanly with `-Wall -Wextra -Werror`.

### 7. Format-Owned Shared Device Tables & Safe Teardown
- Shared read-only tables (codebooks, Hadamard LUTs, permutation tables) MUST be owned inside the format handler's opaque `state`, never as ad-hoc fields on `MetalBackend` or `HipBackend`:
  - **Metal:** allocate in `MetalQuantOps::init_pipelines(state, device, library)` and release in `release_pipelines(state)` (under `-fno-objc-arc`, explicit balanced retain/release).
  - **HIP:** allocate via `HipQuantDeviceOps::alloc_upload` in `HipQuantOps::load_functions(state, loader_ctx, get_fn, dev_ops)` and free via `HipQuantDeviceOps::free_dev` in `reset(state, dev_ops)` (both callbacks required symmetrically; `~HipQuantRegistry()` and partial-load rollback MUST leak zero allocations).

---

## Owning-Module Seam Map

| Concern | Owning File(s) / Seam to Extend | Never Put This In |
|---|---|---|
| Format enum, `PlaneLayout`, `WeightPlane`, `WeightBundle` | `engine/model_config.h` | `GgmlType` (GGUF-only) |
| Shared plane sizing & row/expert span math | `engine/quant_format.{h,cpp}` (`weight_plane_*_span`) | `backend_*.{cpp,mm}`, `model_weight_manifest.cpp` |
| Safetensors container (`mmap`, `config.json`, key map) | `engine/safetensors_hf.{h,cpp}` (`SafetensorsHfArchive`) | Per-format loader copies |
| Checkpoint format detection & dispatch | `engine/model_store.cpp` (`open_model_store`) | `gguf.cpp`, `safetensors_hf.cpp`, `*_safetensors.cpp` |
| Format-specific checkpoint loader | `engine/<fmt>_safetensors.{h,cpp}` (or `<fmt>_store.{h,cpp}`) | `gguf.*`, `mlx_safetensors.*` |
| CPU format validation, slicing, dequant, dot | `QuantCpuOps` (`engine/quant_format.cpp` or `engine/quant_<fmt>.cpp`) | `backend_cpu.cpp`, `model_weight_manifest.cpp` |
| Metal 4 kernels & shared MSL helpers | `engine/kernels/quant_<fmt>.metal`, `metal_common.metal` | `metal_ops.metal`, other `quant_*.metal` |
| Metal 4 pipeline/table/dispatch handler | `MetalQuantOps` (`engine/metal_quant_ops.mm` or `engine/metal_quant_<fmt>.mm`) | `backend_metal.mm` |
| R9700 HIP 7 kernels & shared HIP helpers | `engine/kernels/quant_<fmt>.hip`, `hip_common.hip` | `r9700_ops.hip`, other `quant_*.hip` |
| R9700 HIP 7 function/table/dispatch handler | `HipQuantOps` (`engine/hip_quant_ops.cpp` or `engine/hip_quant_<fmt>.cpp`) | `backend_hip.cpp` |
| Multi-plane VRAM & placement budgeting | `TensorView::total_nbytes()` / `weight_plane_*_span()` (`scheduler.cpp`, `scheduler_exec.cpp`, `backend_metal.mm`, `backend_hip.cpp`) | Raw `tv.nbytes` |

---

## Checklist for Adding a New Format (`<fmt>`)

Follow the shallow 2-level fan-out PR split (`AGENTS.md`). To keep registry files modular as formats grow, new format handlers may live in dedicated `engine/quant_<fmt>.cpp`, `engine/metal_quant_<fmt>.mm`, and `engine/hip_quant_<fmt>.cpp` files registered via `register_quant_cpu_ops()` (CPU) and `register_ops()` (Metal/HIP) rather than appending indefinitely to the base registry files.

1. **PR 1 — Contracts, Loader & CPU Oracle (disjoint from Metal/HIP backends):**
   - Add `WeightFormat::<Fmt>` in `engine/model_config.h` (do **not** touch `GgmlType`).
   - Add `engine/<fmt>_safetensors.{h,cpp}` (composing `SafetensorsHfArchive`) and wire detection in `open_model_store()` (`engine/model_store.cpp`).
   - Add CPU `QuantCpuOps` handler (`validate_matrix`, `validate_expert`, `slice_rows`, `slice_expert`, `dequant_row`, `dot_row`) registered via `QuantCpuOps` in `engine/quant_format.cpp` (or `engine/quant_<fmt>.cpp`).
   - Add standalone zero-GPU unit tests (bundle validation, zero-copy `materialize_bundle`, row/expert slicing, `total_nbytes()`, `materialize_tensor() == -ENOTSUP`, CPU reference math).
2. **PR 2a (Metal 4) & PR 2b (R9700 HIP 7) — Parallel Worktrees on Disjoint Files:**
   - **2a:** Add `engine/kernels/quant_<fmt>.metal` (+ `#include` in `metal_ops.metal` and add to `ENGINE_METAL_KERNEL_SRCS` in `Makefile`) and register `MetalQuantOps` (`engine/metal_quant_ops.mm` or `engine/metal_quant_<fmt>.mm`). Add CPU↔Metal parity tests and `test_engine_metal_quant` validation coverage.
   - **2b:** Add `engine/kernels/quant_<fmt>.hip` (+ `#include` in `r9700_ops.hip`) and register `HipQuantOps` (`engine/hip_quant_ops.cpp` or `engine/hip_quant_<fmt>.cpp`). Add mock-HIP dispatch, rollback, and shared-table leak tests in `tests/test_engine_hip_mock.cpp`.
   - Neither PR 2a nor PR 2b should need edits to `backend_metal.mm`, `backend_hip.cpp`, `model_weight_manifest.cpp`, or `scheduler.cpp`.
3. **PR 3 — Integration, Docs & Live Hardware Verification:**
   - Compile `build/engine/r9700_ops.hsaco` fresh (`-O3 -Wall -Wextra -Werror`) and verify live M5 Ultra + R9700 exact greedy parity (`single-metal`, `single-hip`, `layer-split` / `expert-split`) with `0` leaked DART allocations.
   - Report every backend explicitly as `verified` or `unrun` in PR verification notes (unrun is never implied passed).
   - Update `CONTEXT.md`, `README.md`, and `docs/DESIGN.md`.

---

## Automated Enforcement

`scripts/check-format-seams.sh` (`make check-format-seams`, automatically invoked by `make test-asan`) mechanically verifies:
1. **Allowlisted `WeightFormat::` usage:** zero `WeightFormat::` references anywhere in `engine/` outside the explicit format-owning modules (`model_config.h`, `gguf.*`, `ggml_dequant.*`, `*_safetensors.*`, `quant_format.*`, `quant_*.*`, `metal_quant_*.*`, `hip_quant_*.*`).
2. **Pure `GgmlType`:** no private non-GGUF (`>= 100`, non-literal, or `MLX_`/`EXL*`/`FP8`/`AWQ`/`GPTQ`/`PARO*`) IDs inside `enum class GgmlType` in `engine/model_config.h`, and zero `GgmlType::MLX_*` references anywhere in `engine/`.
3. **Multi-plane VRAM accounting:** no raw `.nbytes` / `->nbytes` accesses in `engine/scheduler.cpp`, `engine/scheduler_exec.cpp`, `engine/backend_metal.mm`, or `engine/backend_hip.cpp` (must use `total_nbytes()` or `weight_plane_*_span()`).
4. **Loader header isolation:** no cross-format `#include` coupling across `gguf.{h,cpp}`, `safetensors_hf.{h,cpp}`, and `*_safetensors.{h,cpp}`.
5. **Modular GPU kernels & build wiring:** no format-specific quantized kernels leaked into `metal_ops.metal`, `r9700_ops.hip`, or across `quant_ggml.*`/`quant_mlx.*`; no cross-format `quant_<a>.{metal,hip}` → `quant_<b>.{metal,hip}` `#include`s; every `engine/kernels/quant_*.metal` is wired via local quoted `#include` into `metal_ops.metal` and listed in `Makefile`'s `ENGINE_METAL_KERNEL_SRCS`, and every `engine/kernels/quant_*.hip` is wired into `r9700_ops.hip`.
6. **Shared kernel primitive anti-duplication:** no re-definition of helper functions owned by `metal_common.metal` / `hip_common.hip` across any other kernel file, and no raw `__shfl_down`/`__shfl_xor` wave reductions inside `engine/kernels/quant_*.hip`.

Any change that intentionally alters these seams MUST update this ADR and `scripts/check-format-seams.sh` in the same PR with explicit rationale.
