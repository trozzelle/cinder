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

### 2. Core Backends, Manifest, and Scheduler Must Remain 100% Format-Agnostic
- The following files MUST NOT branch on concrete `WeightFormat::*` values or hardcode per-format byte layouts, element alignments, or plane counts:
  - `engine/backend_cpu.cpp`
  - `engine/backend_metal.mm`
  - `engine/backend_hip.cpp`
  - `engine/model_weight_manifest.cpp`
  - `engine/scheduler.cpp`
  - `engine/scheduler_exec.cpp`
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
- Any VRAM, memory, or split-placement estimator (especially `engine/scheduler.cpp`) MUST use `TensorView::total_nbytes()` (overflow-safe sum of `bundle.planes[0..n_planes)` when present) and NEVER raw `tv.nbytes` (which covers only plane 0 for multi-plane formats).

### 5. Share Container Plumbing; Isolate Format Loaders Behind `open_model_store()`
- New safetensors-backed formats MUST compose `SafetensorsHfArchive` (`engine/safetensors_hf.{h,cpp}`) for shard `mmap`, `config.json` / `tokenizer.json` parsing, and canonical HF→GGML key mapping rather than duplicating container code or modifying `MlxSafetensorsStore` / `GgufFile`.
- `engine/gguf.cpp` MUST NOT include `safetensors_hf.h` or `mlx_safetensors.h`; `engine/safetensors_hf.cpp` MUST NOT include `gguf.h` or format-specific store headers (`mlx_safetensors.h`, etc.).
- Checkpoint format detection lives strictly in `open_model_store()` (`engine/model_store.cpp`). Unsupported `quant_method` directories MUST return `-ENOTSUP` with a descriptive error rather than silently misinterpreting weights.

### 6. Modular Per-Format GPU Kernels
- Format-specific GPU kernels MUST reside in dedicated files:
  - `engine/kernels/quant_<fmt>.metal` (included via one `#include` in `engine/kernels/metal_ops.metal`)
  - `engine/kernels/quant_<fmt>.hip` (included via one `#include` in `engine/kernels/r9700_ops.hip`)
- Shared math/type/reduction helpers live in `engine/kernels/metal_common.metal` and `engine/kernels/hip_common.hip`; shared host/device parameter structs live in `engine/kernels/metal_params.h`.
- Never place format-specific quantized kernels inside `metal_ops.metal`, `r9700_ops.hip`, `quant_ggml.*`, or `quant_mlx.*`.
- Both the offline `.metallib` build (`xcrun metal`), the runtime MSL `#include` inliner (`CINDER_METAL_KERNELS_PATH`), and the `gfx1201` `.hsaco` build (`scripts/cinder-hipcc.sh`) MUST compile cleanly with `-Wall -Wextra -Werror`.

### 7. Format-Owned Shared Device Tables & Safe Teardown
- Shared read-only tables (codebooks, Hadamard LUTs, permutation tables) MUST be owned inside the format handler's opaque `state`, never as ad-hoc fields on `MetalBackend` or `HipBackend`:
  - **Metal:** allocate in `MetalQuantOps::init_pipelines(state, device, library)` and release in `release_pipelines(state)` (under `-fno-objc-arc`, explicit balanced retain/release).
  - **HIP:** allocate via `HipQuantDeviceOps::alloc_upload` in `HipQuantOps::load_functions(state, loader_ctx, get_fn, dev_ops)` and free via `HipQuantDeviceOps::free_dev` in `reset(state, dev_ops)` (both callbacks required symmetrically; `~HipQuantRegistry()` and partial-load rollback MUST leak zero allocations).

---

## Checklist for Adding a New Format (`<fmt>`)

Follow the shallow 2-level fan-out PR split (`AGENTS.md`):

1. **PR 1 — Contracts, Loader & CPU Oracle (disjoint from Metal/HIP backends):**
   - Add `WeightFormat::<Fmt>` in `engine/model_config.h` (do **not** touch `GgmlType`).
   - Add `engine/<fmt>_safetensors.{h,cpp}` (composing `SafetensorsHfArchive`) and wire detection in `open_model_store()` (`engine/model_store.cpp`).
   - Add CPU `QuantCpuOps` handler (`validate_matrix`, `validate_expert`, `slice_rows`, `slice_expert`, `dequant_row`, `dot_row`) registered in `engine/quant_format.cpp`.
   - Add standalone zero-GPU unit tests (bundle validation, zero-copy `materialize_bundle`, row/expert slicing, `total_nbytes()`, `materialize_tensor() == -ENOTSUP`, CPU reference math).
2. **PR 2a (Metal 4) & PR 2b (R9700 HIP 7) — Parallel Worktrees on Disjoint Files:**
   - **2a:** Add `engine/kernels/quant_<fmt>.metal` (+ `#include` in `metal_ops.metal` and add the file to `ENGINE_METAL_KERNEL_SRCS` in `Makefile` for incremental `.metallib` / embedded MSL builds) and register `MetalQuantOps` in `engine/metal_quant_ops.mm`. Add CPU↔Metal parity tests and `test_engine_metal_quant` validation coverage.
   - **2b:** Add `engine/kernels/quant_<fmt>.hip` (+ `#include` in `r9700_ops.hip`) and register `HipQuantOps` in `engine/hip_quant_ops.cpp`. Add mock-HIP dispatch, rollback, and shared-table leak tests in `tests/test_engine_hip_mock.cpp`.
   - Neither PR 2a nor PR 2b should need edits to `backend_metal.mm`, `backend_hip.cpp`, `model_weight_manifest.cpp`, or `scheduler.cpp`.
3. **PR 3 — Integration, Docs & Live Hardware Verification:**
   - Compile `build/engine/r9700_ops.hsaco` fresh (`-O3 -Wall -Wextra -Werror`) and verify live M5 Ultra + R9700 exact greedy parity (`single-metal`, `single-hip`, `layer-split` / `expert-split`) with `0` leaked DART allocations.
   - Update `CONTEXT.md`, `README.md`, and `docs/DESIGN.md`.

---

## Automated Enforcement

`scripts/check-format-seams.sh` (`make check-format-seams`, automatically invoked by `make test-asan`) mechanically verifies:
1. Zero `WeightFormat::` references in `backend_cpu.cpp`, `backend_metal.mm`, `backend_hip.cpp`, `model_weight_manifest.cpp`, `scheduler.cpp`, and `scheduler_exec.cpp`.
2. No private non-GGUF (`>= 100` or `MLX_`) IDs inside `enum class GgmlType` in `engine/model_config.h`.
3. No raw `.nbytes` / `->nbytes` weight-size accounting in `engine/scheduler.cpp` (must use `total_nbytes()`).
4. No cross-format loader header coupling (`gguf.cpp` ↔ `safetensors_hf.h`/`mlx_safetensors.h`, `safetensors_hf.cpp` ↔ `gguf.h`/`mlx_safetensors.h`).
5. No format-specific MLX/GGML quantized kernel definitions leaked into `metal_ops.metal`, `r9700_ops.hip`, or across `quant_ggml.*` / `quant_mlx.*`.

Any change that intentionally alters these seams MUST update this ADR and `scripts/check-format-seams.sh` in the same PR with explicit rationale.
