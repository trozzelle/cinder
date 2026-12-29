# AGENTS.md — Compute Backends (`src/backend/`)

`src/backend/` houses the L4 compute backend libraries (`cinder_backend_{common,cpu,metal,hip}`) governed by ADR 0003 and ADR 0006.

## Non-Negotiable Invariants

1. **Strict Subpackage Isolation (ADR 0006):**
   - `src/backend/common/` (`cinder_backend_common`) may include L0–L3 only; NEVER `cpu/`, `metal/`, `hip/`, or `cuda/`.
   - `src/backend/{cpu,metal,hip}/` may include `backend/common/` and L0–L3; NEVER sibling backends (`metal` ⊥ `hip` ⊥ `cpu`) and NEVER `src/{modalities,runtime,scope,server}/`.
2. **Whole-Trunk Execution — No Per-Op Virtual Dispatch (ADR 0003):**
   - Keep `ComputeBackend` coarse-grained (model load, layer-range forward, KV/cache management, sidecar host).
   - Never introduce per-operator virtual dispatch (`rmsnorm`, `rope`, `attn`, `mlp`) across CPU, Metal, and HIP backends.
   - Split large backend translation units via private `internal/*_impl.h` class headers and out-of-line compilation units rather than virtual indirection.
3. **Single Runtime Bring-Up Owners (ADR 0003):**
   - Metal bring-up (`MTLCreateSystemDefaultDevice`, `macrdna_metal_ctx_create`) belongs exclusively to `src/backend/metal/metal_runtime.{h,mm}`.
   - Dynamic HIP/CUDA loading (`dlopen`, `hipModuleLoad*`, `cuModuleLoad*`) belongs exclusively to `src/backend/hip/hip_runtime.{h,cpp}`.
4. **Format-Agnostic Trunk & Multi-Plane VRAM Accounting (ADR 0002):**
   - Core trunks (`backend_cpu.cpp`, `backend_metal.mm`, `backend_hip.cpp`) MUST NOT reference `WeightFormat::*`; route quantized ops through `QuantCpuOps`, `MetalQuantRegistry` (`src/backend/metal/quant/`), and `HipQuantRegistry` (`src/backend/hip/quant/`).
   - Always account VRAM and upload sizes with `TensorView::total_nbytes()` or `weight_plane_*_span()`, never raw `.nbytes`.
5. **Verification:**
   - Run `make check-format-seams check-runtime-seams check-architecture` plus `ctest --preset asan-cpu` (and `macrdna gpu run --device metal -- ctest --preset asan-metal` for Metal changes).
