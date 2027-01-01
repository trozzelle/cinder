/*
 * Cinder: backend/metal/quant/metal_quant_helpers.h
 *
 * Shared PSO lifecycle and matrix-core dispatch helpers for Metal quant
 * format handlers (-fno-objc-arc, explicit manual retain/release).
 */
#ifndef CINDER_BACKEND_METAL_QUANT_METAL_QUANT_HELPERS_H
#define CINDER_BACKEND_METAL_QUANT_METAL_QUANT_HELPERS_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "core/engine_options.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace cinder::metal_quant_internal
{

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> device, id<MTLLibrary> library,
                                     const char *fn_name);

/* Kernel family used for one dispatch. */
enum class KernelClass {
	Scalar, /* existing GEMV / MATMUL_TILE_T kernels */
	Mma,    /* Metal 3.1 simdgroup_matrix kernels, 32-token tiles */
	Mpp,    /* Metal 4 MetalPerformancePrimitives matmul2d kernels, 64-token tiles */
};

/*
 * Maps the requested MatmulPath onto a kernel family for a dispatch over n_tokens rows:
 *   Scalar, or fewer than kWmmaMinTokens rows  -> Scalar (decode keeps its GEMV kernels)
 *   Mpp                                         -> Mpp, or -ENOTSUP without a Metal 4 library
 *   Auto                                        -> Mpp when the Metal 4 library is loaded, else Mma
 *   Wmma                                        -> Mma
 */
inline int select_kernel_class(MatmulPath path, uint32_t n_tokens, bool have_mpp, KernelClass &out)
{
	if (path == MatmulPath::Mpp && !have_mpp)
		return -ENOTSUP;
	if (path == MatmulPath::Scalar || n_tokens < kWmmaMinTokens) {
		out = KernelClass::Scalar;
		return 0;
	}
	out = (path == MatmulPath::Mpp || (path == MatmulPath::Auto && have_mpp))
	              ? KernelClass::Mpp
	              : KernelClass::Mma;
	return 0;
}

/*
 * Shape-aware dense matrix-core selector for MatmulPath::Auto (Stage 1A.5):
 *   - Explicit Scalar / Wmma / Mpp retain the exact kWmmaMinTokens (8) contract so
 *     Layer 2 exactness and A/B gates exercise every matrix-core path at M >= 8.
 *   - Auto avoids under-occupied 64-column matrix-core grids at small (M, R) where
 *     the 4-row-per-TG scalar GEMM saturates the GPU, and chooses 32-row MMA over
 *     64-row MPP until MPP launches enough threadgroups (>= 256) with M > 64.
 */
inline int select_dense_kernel_class(MatmulPath path, uint32_t n_tokens, uint32_t R,
                                     uint32_t min_mc_small_r, uint32_t min_mc_large_r,
                                     bool have_mpp, KernelClass &out)
{
	if (path != MatmulPath::Auto)
		return select_kernel_class(path, n_tokens, have_mpp, out);
	const uint32_t col_tiles = (R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
	const uint32_t min_mc_m = (col_tiles >= 128u) ? min_mc_large_r : min_mc_small_r;
	if (n_tokens < min_mc_m) {
		out = KernelClass::Scalar;
		return 0;
	}
	if (!have_mpp) {
		out = KernelClass::Mma;
		return 0;
	}
	const uint32_t mpp_tgs =
		col_tiles * ((n_tokens + METAL_MATMUL_BM_MPP - 1u) / METAL_MATMUL_BM_MPP);
	out = (n_tokens > METAL_MATMUL_BM_MPP && mpp_tgs >= 256u) ? KernelClass::Mpp
	                                                          : KernelClass::Mma;
	return 0;
}

/* Matrix-core pipelines of one weight variant: dense matmul + grouped MoE gate/up + grouped MoE down. */
struct MatrixCorePsoSet {
	id<MTLComputePipelineState> matmul = nil;
	id<MTLComputePipelineState> gate_up = nil;
	id<MTLComputePipelineState> down = nil;

	void release()
	{
		release_pso(matmul);
		release_pso(gate_up);
		release_pso(down);
	}
};

/*
 * Builds matmul_<variant>_<kind>, moe_grouped_gate_up_swiglu_<variant>_<kind> and
 * moe_grouped_down_<variant>_<kind> from `library` (kind: "mma" or "mpp").
 * Releases whatever was created and returns false when any function is missing.
 */
bool make_matrix_core_set(id<MTLDevice> device, id<MTLLibrary> library, const char *variant,
                          const char *kind, MatrixCorePsoSet &out);

/* Dense matrix-core launch: one [BM x 64] output tile per 128-thread threadgroup. */
inline void dispatch_matrix_core(id<MTLComputeCommandEncoder> enc, KernelClass cls, uint32_t R,
                                 uint32_t n_tokens)
{
	const uint32_t bm = (cls == KernelClass::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
	[enc dispatchThreadgroups:MTLSizeMake((R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN,
	                                      (n_tokens + bm - 1u) / bm, 1u)
		threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

/* Grouped-MoE launch driven by the GPU-written dispatch record at `offset`. */
inline void dispatch_grouped(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> indirect_args,
                             size_t offset)
{
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
			       indirectBufferOffset:static_cast<NSUInteger>(offset)
			      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

} /* namespace cinder::metal_quant_internal */

#endif /* CINDER_BACKEND_METAL_QUANT_METAL_QUANT_HELPERS_H */
