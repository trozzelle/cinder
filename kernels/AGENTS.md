# AGENTS.md — GPU Kernels (`kernels/`)

`kernels/` contains all Metal 3.1, Metal 4.0, AMD R9700 (`gfx1201`) HIP 7, and NVIDIA CUDA shader sources compiled into single-TU `.metallib`, `.hsaco`, and `.cubin` artifacts (`cmake/CinderKernels.cmake`).

## Directory Structure & Include Rules

- `kernels/shared/metal_params.h` — Host↔Device ABI parameter structs (included via `#include "shared/metal_params.h"` with `-Ikernels`).
- `kernels/metal/metal_ops.metal` — Thin Metal 3.1 umbrella TU (`core/`, `attn/`, `quant/`, `models/`, `modalities/`).
- `kernels/metal4/metal4_ops.metal` — Thin Metal 4.0 companion umbrella TU (`core/metal4_mpp.metal`, `attn/`, `quant/`).
- `kernels/hip/r9700_ops.hip` — Thin HIP 7 / CUDA umbrella TU (`core/`, `attn/`, `quant/`, `models/`, `modalities/`).
- All shader `#include` directives MUST use `kernels/`-relative quoted paths (e.g., `"metal/core/metal_common.metal"`, `"hip/core/hip_common.hip"`).

## Non-Negotiable Hardware & Seam Invariants

1. **Thunderbolt 5 & R9700 Scratch Constraints:**
   - Never emit PCIe atomics across Thunderbolt 5.
   - Every compiled `gfx1201` kernel in `r9700_ops.hsaco` MUST have **zero private scratch** (enforced automatically by `scripts/check-hsaco-scratch.sh` during `make engine-hsaco` / `cinder_hsaco`).
2. **Per-Format Kernel Modularity (ADR 0002):**
   - Place format kernels in `kernels/metal/quant/quant_<fmt>.metal`, `kernels/metal4/quant/metal4_quant_<fmt>.metal`, and `kernels/hip/quant/quant_<fmt>.hip`.
   - `#include` each file in its umbrella TU AND register it in `CINDER_{METAL,METAL4,HIP}_KERNEL_SRCS` inside `cmake/CinderKernels.cmake`.
   - Never cross-include sibling `quant_*` kernel files.
3. **Shared Primitive Anti-Duplication:**
   - Do not redefine helpers owned by `metal_common.metal`, `metal_mma.metal`, `metal4_mpp.metal`, `hip_common.hip`, `hip_wmma.hip`, or `cuda_wmma.cuh`.
   - Never inline raw `__shfl*` intrinsics in `kernels/hip/quant/quant_*.hip`; use `wave32_*` / `warp_sum_32` from `kernels/hip/core/hip_common.hip`.
   - `kernels/hip/core/cuda_wmma.cuh` may only be included by `kernels/hip/core/hip_wmma.hip`.
4. **Verification:**
   - Run `make check-format-seams engine-metallib engine-hsaco` and live Metal gates via `macrdna gpu run --device metal -- make exact-gate`.
