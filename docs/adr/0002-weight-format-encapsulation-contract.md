# ADR 0002: Weight Format Encapsulation Contract

Status: accepted

## Context

Cinder's inference engine (`src/`, `apps/`, `kernels/`) executes quantized and unquantized checkpoints symmetrically across three native backends: `CpuRefBackend`, `MetalBackend` (Apple Silicon Metal 4 MSL), and `HipBackend` (AMD Radeon AI PRO R9700 `gfx1201` HIP 7).

To keep weight formats cleanly isolated from core execution, placement, and backend plumbing, Cinder models all weights through `WeightBundle` + `PlaneLayout`, shared `SafetensorsHfArchive` + `open_model_store()`, runtime-extensible per-backend quant registries (`QuantCpuOps`, `MetalQuantOps`, `HipQuantOps` + `HipQuantDeviceOps`), and modular per-format GPU kernel files (`quant_ggml.*`, `quant_mlx.*`).

This ADR defines the **binding architectural contract** for adding new weight formats (e.g., EXL3, FP8 2D block-scaled, AWQ, GPTQ, ParoQuant) and for modifying existing ones (GGUF, MLX Affine) without introducing cross-module coupling.

---

## Contract Invariants (Non-Negotiable)

### 1. Keep `GgmlType` Strictly Pure GGUF
- `enum class GgmlType` (`src/core/model_config.h`) MUST contain **only** upstream GGUF v2/v3 numeric IDs (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ1_M`, `BF16`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Unknown`). Upstream block types paired with companion `<stem>.scale` tensors expose the global scale natively as optional plane 1 (`kGgmlFlagHasGlobalScale`, `PlaneLayout::InputVec`, `PlaneDtype::F32`, scalar `[1]` or per-expert `[E]`) inside `WeightFormat::GgmlBlock`, while `<stem>.input_scale` calibration tensors are validated on load and orphan companions are rejected.
- Non-GGUF formats MUST NOT add private `GgmlType` IDs (no `>= 100` entries). They identify themselves with a distinct `WeightFormat` enumerator and set `TensorView::type = GgmlType::Unknown` and `WeightBundle::ggml_type = GgmlType::Unknown`.
- Format-specific parameters travel in `WeightBundle` (`bits`, `group_size`, `format_flags`, `format_meta[2]`) and `WeightPlane` (`dtype`, `layout`, `row_bytes`, `expert_stride`, `tile_r`, `tile_k`).

### 2. Core Engine Files Must Remain 100% Format-Agnostic (Allowlist Rule)
- **Only** format-owning modules in `src/` may reference concrete `WeightFormat::*` values:
  - Data contract: `src/core/model_config.h`
  - Format loaders & dequantizers: `src/formats/gguf.h`, `src/formats/gguf/**`, `src/quant/ggml_dequant.{h,cpp}`, `src/formats/fitq_store.{h,cpp}`, `src/formats/*_safetensors.{h,cpp}`
  - Backend quant registries & handlers: `src/quant/quant_format.{h,cpp}`, `src/quant/quant_*.{h,cpp}`, `src/fit/quant_isq.{h,cpp}`, `src/backend/metal/quant/metal_quant_ops.{h,mm}`, `src/backend/metal/quant/metal_quant_*.{h,mm}`, `src/backend/hip/quant/hip_quant_ops.{h,cpp}`, `src/backend/hip/quant/hip_quant_*.{h,cpp}`
- **Every other file in `src/` and `apps/`** — including `backend_cpu.cpp`, `backend_metal.mm`, `backend_hip.cpp`, `model_weight_manifest.cpp`, `scheduler.cpp`, `scheduler_exec.cpp`, `backend_state_coordinator.cpp`, `kv_block_pool.cpp`, `prefix_cache.cpp`, `server.cpp`, and any newly added core engine file — MUST NOT branch on `WeightFormat::*` or hardcode per-format byte layouts, element alignments, or plane counts.
- All format-specific validation, slicing, dequantization, and kernel launch logic MUST dispatch through:
  - **CPU:** `QuantCpuOps` (`src/quant/quant_format.{h,cpp}`)
  - **Metal 4:** `MetalQuantOps` / `MetalQuantRegistry` (`src/backend/metal/quant/metal_quant_ops.{h,mm}`)
  - **HIP 7:** `HipQuantOps` / `HipQuantRegistry` (`src/backend/hip/quant/hip_quant_ops.{h,cpp}`)
- All per-plane byte sizing, split-row slicing, and 3D expert slicing in backends MUST route through the shared layout-aware helpers in `src/quant/quant_format.{h,cpp}`:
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
- Built-in format validators and launchers MUST enforce their expected `PlaneLayout` (e.g., `RowMajor` on plane 0 of `GgmlBlock` — plus optional `InputVec` `F32` global scale on plane 1 when `kGgmlFlagHasGlobalScale` is set — and `RowMajor` on `MlxAffine`) so malformed planes fail fast before GPU upload or kernel launch.
- Multi-plane formats MUST NOT repack into 1D host buffers on boot inside `ModelStore::materialize_tensor()`. Calling `materialize_tensor()` on a multi-plane format MUST fail fast with `-ENOTSUP` **before** reserving host scratch (including for `StackedExperts`).

### 4. Account for All Planes in VRAM & Placement Estimation
- Any VRAM, memory, upload-budget, or split-placement code — specifically across `src/runtime/scheduler/scheduler.cpp`, `src/runtime/scheduler/scheduler_exec.cpp`, `src/backend/metal/backend_metal.mm`, `src/backend/hip/backend_hip.cpp`, `src/fit/model_fit.cpp`, and `src/fit/model_memory_geometry.cpp` — MUST use `TensorView::total_nbytes()` (overflow-safe sum of `bundle.planes[0..n_planes)` when present) or `weight_plane_*_span()`, and NEVER raw `tv.nbytes` (which covers only plane 0 for multi-plane formats).

### 5. Share Container Plumbing; Isolate Format Loaders Behind `open_model_store()`
- New safetensors-backed formats MUST compose `SafetensorsHfArchive` (`src/formats/safetensors_hf.{h,cpp}`) for shard `mmap`, `config.json` / `tokenizer.json` parsing, and canonical HF→GGML key mapping rather than duplicating container code or modifying `MlxSafetensorsStore` / `GgufFile`. Container-agnostic HF `config.json` / tokenizer / canonical-name helpers live in `src/formats/hf_config.h` and `src/formats/hf_config/**` (format-agnostic, outside the `WeightFormat::` allowlist) so both `SafetensorsHfArchive` and non-safetensors stores (e.g., `FitqStore`) share them without cross-including each other.
- `src/formats/gguf.h` and `src/formats/gguf/**` MUST NOT include `safetensors_hf.h`, `*_safetensors.h`, or `fitq_store.h`; `src/formats/safetensors_hf.{h,cpp}` MUST NOT include `gguf.h`, `*_safetensors.h`, or `fitq_store.h`; `src/formats/fitq_store.{h,cpp}` MUST NOT include `gguf.h`, `safetensors_hf.h`, or `*_safetensors.h`; `src/formats/hf_config.h` and `src/formats/hf_config/**` MUST NOT include `gguf.h`, `safetensors_hf.h`, `fitq_store.h`, or any `*_safetensors.h`; each `src/formats/*_safetensors.{h,cpp}` MUST NOT include `gguf.h`, `fitq_store.h`, or another format's `*_safetensors.h`.
- Checkpoint format detection lives strictly in `open_model_store()` (`src/formats/model_store.cpp`). Unsupported `quant_method` directories MUST return `-ENOTSUP` with a descriptive error rather than silently misinterpreting weights.
- If a future format uses a non-safetensors container (e.g., a custom binary archive), it MUST implement `ModelStore` in its own isolated `src/formats/<fmt>_store.{h,cpp}` wired strictly in `open_model_store()` and add itself explicitly to `scripts/check-format-seams.sh` (without allowlisting `model_store.{h,cpp}`) in the same change.

### 6. Modular Per-Format GPU Kernels & Shared Primitives
- Format-specific GPU kernels MUST reside in dedicated files:
  - `kernels/metal/quant/quant_<fmt>.metal` — included via one `#include` in `kernels/metal/metal_ops.metal` **and** listed in `CINDER_METAL_KERNEL_SRCS` in `cmake/CinderKernels.cmake`.
  - `kernels/metal4/quant/metal4_quant_<fmt>.metal` (companion `-std=metal4.0` `metal4_ops.metallib`, `mpp::tensor_ops::matmul2d` kernels) — included via one local quoted `#include` in `kernels/metal4/metal4_ops.metal` **and** listed in `CINDER_METAL4_KERNEL_SRCS` in `cmake/CinderKernels.cmake`. `metal4_ops.metal` (root TU) and `metal4_mpp.metal` (shared MPP cooperative-tensor GEMM / grouped-MoE scaffold) MUST also be listed in `CINDER_METAL4_KERNEL_SRCS`; `metal4_ops.metal` MUST exist whenever any `metal4_quant_*.metal` exists. These rules apply as soon as `metal4_ops.metal` or any `metal4_quant_*.metal` exists (and pass vacuously before then).
  - `kernels/hip/quant/quant_<fmt>.hip` — included via one `#include` in `kernels/hip/r9700_ops.hip` **and** listed in `CINDER_HIP_KERNEL_SRCS` in `cmake/CinderKernels.cmake`.
- Shared math/type/plane-read/activation/wave-reduction helpers live **only** in `kernels/metal/core/metal_common.metal` and `kernels/hip/core/hip_common.hip`; shared host/device parameter structs live in `kernels/shared/metal_params.h`.
- Shared, format-agnostic matrix-core primitives (fragment load/store, tiled MMA accumulate, activation staging) live **only** in `kernels/metal/core/metal_mma.metal` (Metal 3.1 `simdgroup_matrix`), `kernels/metal4/core/metal4_mpp.metal` (Metal 4 `mpp::tensor_ops`), and `kernels/hip/core/hip_wmma.hip` (RDNA4 `gfx1201` WMMA; paired with `kernels/hip/core/cuda_wmma.cuh` for Ampere `sm_86` Tensor Core PTX, `#include`d solely by `hip_wmma.hip`). Format files consume them; they never copy or redefine them, and never `#include "cuda_wmma.cuh"` directly.
- Format kernel files (`quant_<fmt>.{metal,hip}`, `metal4_quant_<fmt>.metal`), `metal_ops.metal`, `metal4_ops.metal`, `metal4_mpp.metal`, and `r9700_ops.hip` MUST NOT:
  - place format-specific quantized kernels inside `metal_ops.metal`, `metal4_ops.metal`, `metal4_mpp.metal`, `r9700_ops.hip`, or another format's `quant_<other>.*` / `metal4_quant_<other>.metal` file,
  - `#include` another format's `quant_<other>.{metal,hip}` or `metal4_quant_<other>.metal` file (`metal4_quant_<fmt>.metal` may include its own `quant_<fmt>.metal`, `metal_common.metal`, `metal_params.h`, and `metal4_mpp.metal`; Metal 3.1 `quant_*.metal` MUST NOT include any `metal4_quant_*.metal`), or
  - re-define shared helpers owned by `metal_common.metal` / `metal_mma.metal` / `hip_common.hip` / `hip_wmma.hip` / `cuda_wmma.cuh` (and, for `metal4_quant_<fmt>.metal`, `metal4_mpp.metal`), or inline raw `__shfl*` / `__shfl*_sync` wave reductions inside `quant_<fmt>.hip` files (use `wave32_*` / `warp_sum_32` from `hip_common.hip`).
- Both the offline `.metallib` builds (`xcrun metal` for `-std=metal3.1` and `-std=metal4.0`), the runtime MSL `#include` inliner (`CINDER_METAL_KERNELS_PATH`), the `gfx1201` `.hsaco` build (`macrdna-hipcc`), and the NVIDIA `.cubin` build (`macnv-nvcc`) MUST compile cleanly with `-Wall -Wextra -Werror` (`-Xcompiler -Wall` for `nvcc`).

### 7. Format-Owned Shared Device Tables & Safe Teardown
- Shared read-only tables (codebooks, Hadamard LUTs, permutation tables) MUST be owned inside the format handler's opaque `state`, never as ad-hoc fields on `MetalBackend` or `HipBackend`:
  - **Metal:** allocate in `MetalQuantOps::init_pipelines(state, device, library, metal4_library)` and release in `release_pipelines(state)` (under `-fno-objc-arc`, explicit balanced retain/release).
  - **HIP:** allocate read-only tables via `HipQuantDeviceOps::alloc_upload` in `HipQuantOps::load_functions(state, loader_ctx, get_fn, dev_ops)` (or allocate device-only scratch lazily via `HipQuantDeviceOps::alloc_dev` in `HipQuantOps::prepare_format(state, dev_ops)` when a model uses that format) and free via `HipQuantDeviceOps::free_dev` in `reset(state, dev_ops)`.
  - Partial init failure MUST roll back cleanly with zero leaked GPU/DART allocations.

---

## Owning-Module Seam Map

| Concern | Owning Module(s) | Never Put In |
|---|---|---|
| Format IDs & `WeightBundle`/`PlaneLayout` descriptors | `src/core/model_config.h` | `GgmlType` (non-GGUF IDs) |
| Format detection & `ModelStore` factory | `open_model_store()` (`src/formats/model_store.cpp`) | `src/formats/gguf/**`, `mlx_safetensors.cpp`, backends |
| Shared HF `config.json`, `tokenizer.json`, key map & config reconciliation | `src/formats/hf_config.h`, `src/formats/hf_config/**` | Format loaders, backends |
| Shared safetensors shard mmap & container helpers | `SafetensorsHfArchive` (`src/formats/safetensors_hf.{h,cpp}`) | Per-format loaders |
| Format-specific checkpoint loader | `src/formats/<fmt>_safetensors.{h,cpp}` (or `src/formats/<fmt>_store.{h,cpp}`) | `gguf.h`, `src/formats/gguf/**`, `safetensors_hf.*`, other loaders |
| Plane span/slice math & CPU quant oracle | `src/quant/quant_format.{h,cpp}` (or `src/quant/quant_<fmt>.cpp`) | `backend_cpu.cpp`, `model_weight_manifest.cpp` |
| Metal 3.1 kernels & shared MSL helpers | `kernels/metal/quant/quant_<fmt>.metal`, `metal_common.metal`, `metal_mma.metal` | `metal_ops.metal`, other `quant_*.metal` |
| Metal 4 `mpp::tensor_ops` kernels & shared MPP scaffold | `kernels/metal4/quant/metal4_quant_<fmt>.metal`, `metal4_mpp.metal` (root TU `metal4_ops.metal`; wired via `CINDER_METAL4_KERNEL_SRCS`) | `metal4_ops.metal`, `metal4_mpp.metal`, other `metal4_quant_*.metal` |
| Metal 4 pipeline/table/dispatch handler | `MetalQuantOps` (`src/backend/metal/quant/metal_quant_ops.mm` or `src/backend/metal/quant/metal_quant_<fmt>.mm`) | `backend_metal.mm` |
| Discrete GPU kernels & shared HIP/CUDA helpers | `kernels/hip/quant/quant_<fmt>.hip`, `hip_common.hip`, `hip_wmma.hip`, `cuda_wmma.cuh` (`hip_wmma.hip`-only) | `r9700_ops.hip`, other `quant_*.hip` |
| R9700 HIP 7 function/table/dispatch handler | `HipQuantOps` (`src/backend/hip/quant/hip_quant_ops.cpp` or `src/backend/hip/quant/hip_quant_<fmt>.cpp`) | `backend_hip.cpp` |
| Multi-plane VRAM & placement budgeting | `TensorView::total_nbytes()` / `weight_plane_*_span()` (`scheduler.cpp`, `scheduler_exec.cpp`, `backend_metal.mm`, `backend_hip.cpp`, `model_fit.cpp`, `model_memory_geometry.cpp`) | Raw `tv.nbytes` |

---

## Checklist for Adding a New Format (`<fmt>`)

Follow the shallow 2-level fan-out PR split (`AGENTS.md`). To keep registry files modular as formats grow, new format handlers may live in dedicated `src/quant/quant_<fmt>.cpp`, `src/backend/metal/quant/metal_quant_<fmt>.mm`, and `src/backend/hip/quant/hip_quant_<fmt>.cpp` files registered via `register_quant_cpu_ops()` (CPU) and `register_ops()` (Metal/HIP) rather than appending indefinitely to the base registry files.

1. **Contracts, Loader & CPU Oracle (disjoint from Metal/HIP backends):**
   - Add `WeightFormat::<Fmt>` in `src/core/model_config.h` (do **not** touch `GgmlType`).
   - Add `src/formats/<fmt>_safetensors.{h,cpp}` (composing `SafetensorsHfArchive`) and wire detection in `open_model_store()` (`src/formats/model_store.cpp`).
   - Add CPU `QuantCpuOps` handler (`validate_matrix`, `validate_expert`, `slice_rows`, `slice_expert`, `dequant_row`, `dot_row`) registered via `QuantCpuOps` in `src/quant/quant_format.cpp` (or `src/quant/quant_<fmt>.cpp`).
   - Add standalone zero-GPU unit tests (bundle validation, zero-copy `materialize_bundle`, row/expert slicing, `total_nbytes()`, `materialize_tensor() == -ENOTSUP`, CPU reference math).
2. **Metal 4 & R9700 HIP 7 Backends (parallel worktrees on disjoint files):**
   - **Metal 4:** Add `kernels/metal/quant/quant_<fmt>.metal` (+ `#include` in `metal_ops.metal` and add to `CINDER_METAL_KERNEL_SRCS` in `cmake/CinderKernels.cmake`), and when the format has matrix-core / Metal 4 MPP kernels also `kernels/metal4/quant/metal4_quant_<fmt>.metal` (+ `#include` in `metal4_ops.metal` and add to `CINDER_METAL4_KERNEL_SRCS` in `cmake/CinderKernels.cmake`), then register `MetalQuantOps` (`src/backend/metal/quant/metal_quant_ops.mm` or `src/backend/metal/quant/metal_quant_<fmt>.mm`). Add CPU↔Metal parity tests and `test_engine_metal_quant` validation coverage.
   - **R9700 HIP 7:** Add `kernels/hip/quant/quant_<fmt>.hip` (+ `#include` in `r9700_ops.hip` and add to `CINDER_HIP_KERNEL_SRCS` in `cmake/CinderKernels.cmake`; WMMA GEMM bodies call `hip_wmma.hip` primitives) and register `HipQuantOps` (`src/backend/hip/quant/hip_quant_ops.cpp` or `src/backend/hip/quant/hip_quant_<fmt>.cpp`). Add mock-HIP dispatch, rollback, and shared-table leak tests in `tests/test_engine_hip_mock.cpp`.
   - Neither backend slice should need edits to `backend_metal.mm`, `backend_hip.cpp`, `model_weight_manifest.cpp`, or `scheduler.cpp`.
3. **Integration, Docs & Live Hardware Verification:**
   - Compile `build/engine/r9700_ops.hsaco` fresh (`-O3 -Wall -Wextra -Werror`) and verify live Apple Silicon Metal 4 + R9700 exact greedy parity (`single-metal`, `single-hip`, `layer-split` / `expert-split`) with `0` leaked DART allocations.
   - Report every backend explicitly as `verified` or `unrun` in PR verification notes (unrun is never implied passed).
   - Update `CONTEXT.md`, `README.md`, and `docs/DESIGN.md`.

---

## Automated Enforcement

`scripts/check-format-seams.sh` (`make check-format-seams`, automatically invoked by `make test-asan`) mechanically verifies:
1. **Allowlisted `WeightFormat::` usage:** zero `WeightFormat::` references anywhere in `src/` or `apps/` outside the explicit format-owning modules (`src/core/model_config.h`, `src/formats/gguf.h`, `src/formats/gguf/**`, `src/quant/ggml_dequant.*`, `src/formats/fitq_store.*`, `src/formats/*_safetensors.*`, `src/quant/quant_format.*`, `src/quant/quant_*.*`, `src/fit/quant_isq.*`, `src/backend/metal/quant/metal_quant_*.*`, `src/backend/hip/quant/hip_quant_*.*`).
2. **Pure `GgmlType`:** no private non-GGUF (`>= 100`, non-literal, or `MLX_`/`EXL*`/`FP8`/`FP4`/`FITQ`/`AWQ`/`GPTQ`/`PARO*`) IDs inside `enum class GgmlType` in `src/core/model_config.h`, and zero `GgmlType::MLX_*` references anywhere in `src/` or `apps/`.
3. **Multi-plane VRAM accounting:** no raw `.nbytes` / `->nbytes` accesses in `src/runtime/scheduler/scheduler.cpp`, `src/runtime/scheduler/scheduler_exec.cpp`, `src/backend/metal/backend_metal.mm`, `src/backend/hip/backend_hip.cpp`, `src/fit/model_fit.cpp`, or `src/fit/model_memory_geometry.cpp` (must use `total_nbytes()` or `weight_plane_*_span()`).
4. **Loader header isolation:** no cross-format `#include` coupling across `gguf.h`, `src/formats/gguf/**`, `fitq_store.{h,cpp}`, `hf_config.h`, `src/formats/hf_config/**`, `safetensors_hf.{h,cpp}`, and `*_safetensors.{h,cpp}` (and `hf_config.h` + `src/formats/hf_config/**` stay container-agnostic with zero format-loader includes).
5. **Modular GPU kernels & build wiring:** no format-specific quantized kernels leaked into `metal_ops.metal`, `metal4_ops.metal`, `metal4_mpp.metal`, `r9700_ops.hip`, or across `quant_ggml.*`/`quant_mlx.*`/`metal4_quant_ggml.metal`/`metal4_quant_mlx.metal`; no cross-format `quant_<a>.{metal,hip}` → `quant_<b>.{metal,hip}` or `metal4_quant_<a>.metal` → `metal4_quant_<b>.metal` / other-format `quant_<b>.metal` `#include`s (and no Metal 3.1 `quant_*.metal` → `metal4_quant_*.metal`); every `kernels/metal/quant/quant_*.metal` is wired via local quoted `#include` into `metal_ops.metal` and listed in `cmake/CinderKernels.cmake`'s `CINDER_METAL_KERNEL_SRCS`, and every `kernels/hip/quant/quant_*.hip` is wired into `r9700_ops.hip` and listed in `cmake/CinderKernels.cmake`'s `CINDER_HIP_KERNEL_SRCS`.
6. **Companion Metal 4 kernel wiring (vacuous until `metal4_ops.metal` or any `metal4_quant_*.metal` exists):** every `kernels/metal4/quant/metal4_quant_*.metal` is `#include`d via a local quoted include in `metal4_ops.metal` and listed in `cmake/CinderKernels.cmake`'s `CINDER_METAL4_KERNEL_SRCS`; `metal4_ops.metal` and `metal4_mpp.metal` exist and are themselves listed in `CINDER_METAL4_KERNEL_SRCS`.
7. **Shared kernel primitive anti-duplication:** no re-definition of helper functions owned by `metal_common.metal` / `metal_mma.metal` / `hip_common.hip` / `hip_wmma.hip` / `cuda_wmma.cuh` across any other kernel file (allowing paired `hip_wmma.hip` ↔ `cuda_wmma.cuh` definitions, and forbidding `#include "cuda_wmma.cuh"` anywhere outside `hip_wmma.hip`, plus protecting `metal4_mpp.metal` helpers inside `metal4_quant_*.metal`), and no raw `__shfl*` / `__shfl*_sync` wave reductions inside `kernels/hip/quant/quant_*.hip`.

Any change that intentionally alters these seams MUST update this ADR and `scripts/check-format-seams.sh` in the same PR with explicit rationale.
