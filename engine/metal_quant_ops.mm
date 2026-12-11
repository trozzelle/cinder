/*
 * Cinder: engine/metal_quant_ops.mm
 *
 * Built-in Metal 4 quantization handlers for WeightFormat::GgmlBlock (1-plane, 17 types),
 * WeightFormat::MlxAffine (zero-copy 3-plane), and WeightFormat::Fp8Block2D
 * (zero-copy 2-plane), owned by MetalQuantRegistry, which also registers the
 * WeightFormat::Exl3 handler of metal_quant_exl3.mm
 * (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_quant_ops.h"
#include "metal_quant_exl3.h"
#include "metal_quant_fp4.h"
#include "metal_quant_fitq.h"
#include "kernels/metal_params.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>

namespace cinder {
namespace {

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> device,
				     id<MTLLibrary> library,
				     const char *fn_name)
{
	NSString *name = [NSString stringWithUTF8String:fn_name];
	id<MTLFunction> fn = [library newFunctionWithName:name];
	if (fn == nil) {
		std::fprintf(stderr, "MetalQuantRegistry: kernel function '%s' not found\n", fn_name);
		return nil;
	}
	NSError *err = nil;
	id<MTLComputePipelineState> pso =
		[device newComputePipelineStateWithFunction:fn error:&err];
	[fn release];
	if (pso == nil) {
		const char *desc = err != nil ? [[err localizedDescription] UTF8String]
					      : "unknown error";
		std::fprintf(stderr, "MetalQuantRegistry: PSO '%s' failed: %s\n", fn_name, desc);
	}
	return pso;
}

/* -------------------------------------------------------------------------- */
/* Matrix-core path selection and dispatch shared by every format handler     */
/* -------------------------------------------------------------------------- */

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
int select_kernel_class(MatmulPath path, uint32_t n_tokens, bool have_mpp, KernelClass &out)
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
int select_dense_kernel_class(MatmulPath path,
			      uint32_t n_tokens,
			      uint32_t R,
			      uint32_t min_mc_small_r,
			      uint32_t min_mc_large_r,
			      bool have_mpp,
			      KernelClass &out)
{
	if (path != MatmulPath::Auto)
		return select_kernel_class(path, n_tokens, have_mpp, out);
	const uint32_t col_tiles = (R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
	const uint32_t min_mc_m  = (col_tiles >= 128u) ? min_mc_large_r : min_mc_small_r;
	if (n_tokens < min_mc_m) {
		out = KernelClass::Scalar;
		return 0;
	}
	if (!have_mpp) {
		out = KernelClass::Mma;
		return 0;
	}
	const uint32_t mpp_tgs = col_tiles * ((n_tokens + METAL_MATMUL_BM_MPP - 1u) / METAL_MATMUL_BM_MPP);
	out = (n_tokens > METAL_MATMUL_BM_MPP && mpp_tgs >= 256u)
		      ? KernelClass::Mpp
		      : KernelClass::Mma;
	return 0;
}

/* Matrix-core pipelines of one weight variant: dense matmul + grouped MoE gate/up + grouped MoE down. */
struct MatrixCorePsoSet {
	id<MTLComputePipelineState> matmul  = nil;
	id<MTLComputePipelineState> gate_up = nil;
	id<MTLComputePipelineState> down    = nil;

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
bool make_matrix_core_set(id<MTLDevice> device,
			  id<MTLLibrary> library,
			  const char *variant,
			  const char *kind,
			  MatrixCorePsoSet &out)
{
	char name[128];
	std::snprintf(name, sizeof(name), "matmul_%s_%s", variant, kind);
	out.matmul = make_pso(device, library, name);
	std::snprintf(name, sizeof(name), "moe_grouped_gate_up_swiglu_%s_%s", variant, kind);
	out.gate_up = make_pso(device, library, name);
	std::snprintf(name, sizeof(name), "moe_grouped_down_%s_%s", variant, kind);
	out.down = make_pso(device, library, name);
	if (out.matmul == nil || out.gate_up == nil || out.down == nil) {
		out.release();
		return false;
	}
	return true;
}

/* Dense matrix-core launch: one [BM x 64] output tile per 128-thread threadgroup. */
void dispatch_matrix_core(id<MTLComputeCommandEncoder> enc,
			  KernelClass cls,
			  uint32_t R,
			  uint32_t n_tokens)
{
	const uint32_t bm = (cls == KernelClass::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
	[enc dispatchThreadgroups:MTLSizeMake((R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN,
					      (n_tokens + bm - 1u) / bm, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

/* Grouped-MoE launch driven by the GPU-written dispatch record at `offset`. */
void dispatch_grouped(id<MTLComputeCommandEncoder> enc,
		      id<MTLBuffer> indirect_args,
		      size_t offset)
{
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
				indirectBufferOffset:static_cast<NSUInteger>(offset)
			       threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 1: WeightFormat::GgmlBlock (17 pure GGML block types)     */
/* -------------------------------------------------------------------------- */

constexpr size_t kGgmlVariants = 17u;

/* Kernel-name suffix of every GGML type, in ggml_variant() order. */
const char *const kGgmlVariantNames[kGgmlVariants] = {
	"f32", "f16", "bf16", "q4_0", "q5_0", "q5_1", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "nvfp4",
	"q2_k", "q3_k", "iq3_xxs", "iq3_s", "iq4_xs",
};

/* Index into kGgmlVariantNames for a GGML type, or -1 when unsupported. */
int ggml_variant(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return 0;
	case GgmlType::F16:    return 1;
	case GgmlType::BF16:   return 2;
	case GgmlType::Q4_0:   return 3;
	case GgmlType::Q5_0:   return 4;
	case GgmlType::Q5_1:   return 5;
	case GgmlType::Q8_0:   return 6;
	case GgmlType::Q4_K:   return 7;
	case GgmlType::Q5_K:   return 8;
	case GgmlType::Q6_K:   return 9;
	case GgmlType::IQ4_NL: return 10;
	case GgmlType::NVFP4:  return 11;
	case GgmlType::Q2_K:    return 12;
	case GgmlType::Q3_K:    return 13;
	case GgmlType::IQ3_XXS: return 14;
	case GgmlType::IQ3_S:   return 15;
	case GgmlType::IQ4_XS:  return 16;
	default:               return -1;
	}
}

struct GgmlMetalState {
	id<MTLComputePipelineState> pso_embed         = nil;

	id<MTLComputePipelineState> pso_matmul_f32    = nil;
	id<MTLComputePipelineState> pso_matmul_f16    = nil;
	id<MTLComputePipelineState> pso_matmul_bf16   = nil;
	id<MTLComputePipelineState> pso_matmul_q4_0   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_0   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_1   = nil;
	id<MTLComputePipelineState> pso_matmul_q8_0   = nil;
	id<MTLComputePipelineState> pso_matmul_q4_k   = nil;
	id<MTLComputePipelineState> pso_matmul_q5_k   = nil;
	id<MTLComputePipelineState> pso_matmul_q6_k   = nil;
	id<MTLComputePipelineState> pso_matmul_iq4_nl = nil;
	id<MTLComputePipelineState> pso_matmul_nvfp4  = nil;
	id<MTLComputePipelineState> pso_matmul_q2_k    = nil;
	id<MTLComputePipelineState> pso_matmul_q3_k    = nil;
	id<MTLComputePipelineState> pso_matmul_iq3_xxs = nil;
	id<MTLComputePipelineState> pso_matmul_iq3_s   = nil;
	id<MTLComputePipelineState> pso_matmul_iq4_xs  = nil;

	id<MTLComputePipelineState> pso_moe_gu_f32     = nil;
	id<MTLComputePipelineState> pso_moe_gu_f16     = nil;
	id<MTLComputePipelineState> pso_moe_gu_bf16    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_0    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_0    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_1    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_0    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q5_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q6_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_iq4_nl  = nil;
	id<MTLComputePipelineState> pso_moe_gu_generic = nil;
	id<MTLComputePipelineState> pso_moe_gu_nvfp4   = nil;
	id<MTLComputePipelineState> pso_moe_gu_q2_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_q3_k    = nil;
	id<MTLComputePipelineState> pso_moe_gu_iq3_xxs = nil;
	id<MTLComputePipelineState> pso_moe_gu_iq3_s   = nil;
	id<MTLComputePipelineState> pso_moe_gu_iq4_xs  = nil;

	/* Inkling 2 fused gate/up experts with the SiTU activation, in ggml_variant() order */
	id<MTLComputePipelineState> pso_moe_gu_situ[kGgmlVariants]             = {};
	id<MTLComputePipelineState> pso_moe_grouped_gu_situ_mma[kGgmlVariants] = {};
	id<MTLComputePipelineState> pso_moe_grouped_gu_situ_mpp[kGgmlVariants] = {};

	id<MTLComputePipelineState> pso_moe_down_f32    = nil;
	id<MTLComputePipelineState> pso_moe_down_f16    = nil;
	id<MTLComputePipelineState> pso_moe_down_bf16   = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_0   = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_0   = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_1   = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_0   = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_k   = nil;
	id<MTLComputePipelineState> pso_moe_down_q5_k   = nil;
	id<MTLComputePipelineState> pso_moe_down_q6_k   = nil;
	id<MTLComputePipelineState> pso_moe_down_iq4_nl = nil;
	id<MTLComputePipelineState> pso_moe_down_nvfp4  = nil;
	id<MTLComputePipelineState> pso_moe_down_q2_k    = nil;
	id<MTLComputePipelineState> pso_moe_down_q3_k    = nil;
	id<MTLComputePipelineState> pso_moe_down_iq3_xxs = nil;
	id<MTLComputePipelineState> pso_moe_down_iq3_s   = nil;
	id<MTLComputePipelineState> pso_moe_down_iq4_xs  = nil;

	/* Matrix-core kernels: Metal 3.1 simdgroup_matrix and (optional) Metal 4 MPP */
	MatrixCorePsoSet mma[kGgmlVariants];
	MatrixCorePsoSet mpp[kGgmlVariants];
	bool             have_mpp = false;
};

struct GgmlPsoSpec {
	const char *name;
	id<MTLComputePipelineState> GgmlMetalState::*slot;
};

const GgmlPsoSpec kGgmlPsoSpecs[] = {
	{"embed_lookup",                     &GgmlMetalState::pso_embed},
	{"matmul_f32",                       &GgmlMetalState::pso_matmul_f32},
	{"matmul_f16",                       &GgmlMetalState::pso_matmul_f16},
	{"matmul_bf16",                      &GgmlMetalState::pso_matmul_bf16},
	{"matmul_q4_0",                      &GgmlMetalState::pso_matmul_q4_0},
	{"matmul_q5_0",                      &GgmlMetalState::pso_matmul_q5_0},
	{"matmul_q5_1",                      &GgmlMetalState::pso_matmul_q5_1},
	{"matmul_q8_0",                      &GgmlMetalState::pso_matmul_q8_0},
	{"matmul_q4_k",                      &GgmlMetalState::pso_matmul_q4_k},
	{"matmul_q5_k",                      &GgmlMetalState::pso_matmul_q5_k},
	{"matmul_q6_k",                      &GgmlMetalState::pso_matmul_q6_k},
	{"matmul_iq4_nl",                    &GgmlMetalState::pso_matmul_iq4_nl},
	{"matmul_nvfp4",                     &GgmlMetalState::pso_matmul_nvfp4},
	{"matmul_q2_k",                      &GgmlMetalState::pso_matmul_q2_k},
	{"matmul_q3_k",                      &GgmlMetalState::pso_matmul_q3_k},
	{"matmul_iq3_xxs",                   &GgmlMetalState::pso_matmul_iq3_xxs},
	{"matmul_iq3_s",                     &GgmlMetalState::pso_matmul_iq3_s},
	{"matmul_iq4_xs",                    &GgmlMetalState::pso_matmul_iq4_xs},
	{"moe_gate_up_swiglu_f32",           &GgmlMetalState::pso_moe_gu_f32},
	{"moe_gate_up_swiglu_f16",           &GgmlMetalState::pso_moe_gu_f16},
	{"moe_gate_up_swiglu_bf16",          &GgmlMetalState::pso_moe_gu_bf16},
	{"moe_gate_up_swiglu_q4_0",          &GgmlMetalState::pso_moe_gu_q4_0},
	{"moe_gate_up_swiglu_q5_0",          &GgmlMetalState::pso_moe_gu_q5_0},
	{"moe_gate_up_swiglu_q5_1",          &GgmlMetalState::pso_moe_gu_q5_1},
	{"moe_gate_up_swiglu_q8_0",          &GgmlMetalState::pso_moe_gu_q8_0},
	{"moe_gate_up_swiglu_q4_k",          &GgmlMetalState::pso_moe_gu_q4_k},
	{"moe_gate_up_swiglu_q5_k",          &GgmlMetalState::pso_moe_gu_q5_k},
	{"moe_gate_up_swiglu_q6_k",          &GgmlMetalState::pso_moe_gu_q6_k},
	{"moe_gate_up_swiglu_iq4_nl",        &GgmlMetalState::pso_moe_gu_iq4_nl},
	{"moe_gate_up_swiglu_nvfp4",         &GgmlMetalState::pso_moe_gu_nvfp4},
	{"moe_gate_up_swiglu_q2_k",          &GgmlMetalState::pso_moe_gu_q2_k},
	{"moe_gate_up_swiglu_q3_k",          &GgmlMetalState::pso_moe_gu_q3_k},
	{"moe_gate_up_swiglu_iq3_xxs",       &GgmlMetalState::pso_moe_gu_iq3_xxs},
	{"moe_gate_up_swiglu_iq3_s",         &GgmlMetalState::pso_moe_gu_iq3_s},
	{"moe_gate_up_swiglu_iq4_xs",        &GgmlMetalState::pso_moe_gu_iq4_xs},
	{"moe_gate_up_swiglu_generic",       &GgmlMetalState::pso_moe_gu_generic},
	{"moe_down_weighted_reduce_f32",     &GgmlMetalState::pso_moe_down_f32},
	{"moe_down_weighted_reduce_f16",     &GgmlMetalState::pso_moe_down_f16},
	{"moe_down_weighted_reduce_bf16",    &GgmlMetalState::pso_moe_down_bf16},
	{"moe_down_weighted_reduce_q4_0",    &GgmlMetalState::pso_moe_down_q4_0},
	{"moe_down_weighted_reduce_q5_0",    &GgmlMetalState::pso_moe_down_q5_0},
	{"moe_down_weighted_reduce_q5_1",    &GgmlMetalState::pso_moe_down_q5_1},
	{"moe_down_weighted_reduce_q8_0",    &GgmlMetalState::pso_moe_down_q8_0},
	{"moe_down_weighted_reduce_q4_k",    &GgmlMetalState::pso_moe_down_q4_k},
	{"moe_down_weighted_reduce_q5_k",    &GgmlMetalState::pso_moe_down_q5_k},
	{"moe_down_weighted_reduce_q6_k",    &GgmlMetalState::pso_moe_down_q6_k},
	{"moe_down_weighted_reduce_iq4_nl",  &GgmlMetalState::pso_moe_down_iq4_nl},
	{"moe_down_weighted_reduce_nvfp4",   &GgmlMetalState::pso_moe_down_nvfp4},
	{"moe_down_weighted_reduce_q2_k",    &GgmlMetalState::pso_moe_down_q2_k},
	{"moe_down_weighted_reduce_q3_k",    &GgmlMetalState::pso_moe_down_q3_k},
	{"moe_down_weighted_reduce_iq3_xxs", &GgmlMetalState::pso_moe_down_iq3_xxs},
	{"moe_down_weighted_reduce_iq3_s",   &GgmlMetalState::pso_moe_down_iq3_s},
	{"moe_down_weighted_reduce_iq4_xs",  &GgmlMetalState::pso_moe_down_iq4_xs},
};

void ggml_release_pipelines(void *raw)
{
	auto *st = static_cast<GgmlMetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kGgmlPsoSpecs)
		release_pso(st->*(spec.slot));
	for (size_t v = 0u; v < kGgmlVariants; v++) {
		release_pso(st->pso_moe_gu_situ[v]);
		release_pso(st->pso_moe_grouped_gu_situ_mma[v]);
		release_pso(st->pso_moe_grouped_gu_situ_mpp[v]);
		st->mma[v].release();
		st->mpp[v].release();
	}
	st->have_mpp = false;
}

int ggml_init_pipelines(void *raw,
			id<MTLDevice> device,
			id<MTLLibrary> library,
			id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<GgmlMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	ggml_release_pipelines(st);
	for (const auto &spec : kGgmlPsoSpecs) {
		st->*(spec.slot) = make_pso(device, library, spec.name);
		if (st->*(spec.slot) == nil) {
			ggml_release_pipelines(st);
			return -EINVAL;
		}
	}
	for (size_t v = 0u; v < kGgmlVariants; v++) {
		char situ_name[96];
		std::snprintf(situ_name, sizeof(situ_name), "moe_gate_up_situ_%s", kGgmlVariantNames[v]);
		st->pso_moe_gu_situ[v] = make_pso(device, library, situ_name);
		std::snprintf(situ_name, sizeof(situ_name), "moe_grouped_gate_up_situ_%s_mma", kGgmlVariantNames[v]);
		st->pso_moe_grouped_gu_situ_mma[v] = make_pso(device, library, situ_name);
		if (metal4_library != nil) {
			std::snprintf(situ_name, sizeof(situ_name), "moe_grouped_gate_up_situ_%s_mpp",
				      kGgmlVariantNames[v]);
			st->pso_moe_grouped_gu_situ_mpp[v] = make_pso(device, metal4_library, situ_name);
		}
		if (st->pso_moe_gu_situ[v] == nil ||
		    st->pso_moe_grouped_gu_situ_mma[v] == nil ||
		    !make_matrix_core_set(device, library, kGgmlVariantNames[v], "mma", st->mma[v]) ||
		    (metal4_library != nil &&
		     (st->pso_moe_grouped_gu_situ_mpp[v] == nil ||
		      !make_matrix_core_set(device, metal4_library, kGgmlVariantNames[v], "mpp", st->mpp[v])))) {
			ggml_release_pipelines(st);
			return -EINVAL;
		}
	}
	st->have_mpp = (metal4_library != nil);
	return 0;
}

id<MTLComputePipelineState> ggml_matmul_pso(const GgmlMetalState *st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st->pso_matmul_f32;
	case GgmlType::F16:    return st->pso_matmul_f16;
	case GgmlType::BF16:   return st->pso_matmul_bf16;
	case GgmlType::Q4_0:   return st->pso_matmul_q4_0;
	case GgmlType::Q5_0:   return st->pso_matmul_q5_0;
	case GgmlType::Q5_1:   return st->pso_matmul_q5_1;
	case GgmlType::Q8_0:   return st->pso_matmul_q8_0;
	case GgmlType::Q4_K:   return st->pso_matmul_q4_k;
	case GgmlType::Q5_K:   return st->pso_matmul_q5_k;
	case GgmlType::Q6_K:   return st->pso_matmul_q6_k;
	case GgmlType::IQ4_NL: return st->pso_matmul_iq4_nl;
	case GgmlType::NVFP4:  return st->pso_matmul_nvfp4;
	case GgmlType::Q2_K:    return st->pso_matmul_q2_k;
	case GgmlType::Q3_K:    return st->pso_matmul_q3_k;
	case GgmlType::IQ3_XXS: return st->pso_matmul_iq3_xxs;
	case GgmlType::IQ3_S:   return st->pso_matmul_iq3_s;
	case GgmlType::IQ4_XS:  return st->pso_matmul_iq4_xs;
	default:               return nil;
	}
}

id<MTLComputePipelineState> ggml_moe_gu_pso(const GgmlMetalState *st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st->pso_moe_gu_f32;
	case GgmlType::F16:    return st->pso_moe_gu_f16;
	case GgmlType::BF16:   return st->pso_moe_gu_bf16;
	case GgmlType::Q4_0:   return st->pso_moe_gu_q4_0;
	case GgmlType::Q5_0:   return st->pso_moe_gu_q5_0;
	case GgmlType::Q5_1:   return st->pso_moe_gu_q5_1;
	case GgmlType::Q8_0:   return st->pso_moe_gu_q8_0;
	case GgmlType::Q4_K:   return st->pso_moe_gu_q4_k;
	case GgmlType::Q5_K:   return st->pso_moe_gu_q5_k;
	case GgmlType::Q6_K:   return st->pso_moe_gu_q6_k;
	case GgmlType::IQ4_NL: return st->pso_moe_gu_iq4_nl;
	case GgmlType::NVFP4:  return st->pso_moe_gu_nvfp4;
	case GgmlType::Q2_K:    return st->pso_moe_gu_q2_k;
	case GgmlType::Q3_K:    return st->pso_moe_gu_q3_k;
	case GgmlType::IQ3_XXS: return st->pso_moe_gu_iq3_xxs;
	case GgmlType::IQ3_S:   return st->pso_moe_gu_iq3_s;
	case GgmlType::IQ4_XS:  return st->pso_moe_gu_iq4_xs;
	default:               return nil;
	}
}

id<MTLComputePipelineState> ggml_moe_down_pso(const GgmlMetalState *st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st->pso_moe_down_f32;
	case GgmlType::F16:    return st->pso_moe_down_f16;
	case GgmlType::BF16:   return st->pso_moe_down_bf16;
	case GgmlType::Q4_0:   return st->pso_moe_down_q4_0;
	case GgmlType::Q5_0:   return st->pso_moe_down_q5_0;
	case GgmlType::Q5_1:   return st->pso_moe_down_q5_1;
	case GgmlType::Q8_0:   return st->pso_moe_down_q8_0;
	case GgmlType::Q4_K:   return st->pso_moe_down_q4_k;
	case GgmlType::Q5_K:   return st->pso_moe_down_q5_k;
	case GgmlType::Q6_K:   return st->pso_moe_down_q6_k;
	case GgmlType::IQ4_NL: return st->pso_moe_down_iq4_nl;
	case GgmlType::NVFP4:  return st->pso_moe_down_nvfp4;
	case GgmlType::Q2_K:    return st->pso_moe_down_q2_k;
	case GgmlType::Q3_K:    return st->pso_moe_down_q3_k;
	case GgmlType::IQ3_XXS: return st->pso_moe_down_iq3_xxs;
	case GgmlType::IQ3_S:   return st->pso_moe_down_iq3_s;
	case GgmlType::IQ4_XS:  return st->pso_moe_down_iq4_xs;
	default:               return nil;
	}
}

int ggml_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.n_planes != 1u || K == 0u || R == 0u ||
	    wb.planes[0].layout != PlaneLayout::RowMajor ||
	    wb.planes[0].tile_row_phase != 0u)
		return -EINVAL;
	if (!ggml_type_supported(wb.ggml_type))
		return -ENOTSUP;
	const size_t min_rb = ggml_row_nbytes(wb.ggml_type, K);
	if (min_rb == 0u || static_cast<size_t>(wb.planes[0].row_bytes) < min_rb)
		return -EINVAL;
	if (is_expert) {
		uint64_t min_str = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
					   static_cast<uint64_t>(wb.planes[0].row_bytes),
					   &min_str))
			return -EINVAL;
		if (wb.planes[0].expert_stride != 0u && wb.planes[0].expert_stride < min_str)
			return -EINVAL;
	}
	return 0;
}

bool ggml_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || w.format != WeightFormat::GgmlBlock || w.n_planes != 1u ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.tile_row_phase[0] != 0u ||
	    w.bufs[0] == nil || w.K == 0u || ggml_matmul_pso(st, w.type) == nil)
		return false;
	const size_t min_rb = ggml_row_nbytes(w.type, w.K);
	return min_rb > 0u && static_cast<size_t>(w.row_bytes[0]) >= min_rb;
}

bool ggml_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || w.format != WeightFormat::GgmlBlock)
		return false;
	if (ggml_moe_down_pso(st, w.type) == nil)
		return false;
	const size_t min_rb = ggml_row_nbytes(w.type, w.K);
	uint64_t min_stride = 0u;
	if (w.n_planes != 1u || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.K == 0u || w.R == 0u ||
	    min_rb == 0u || static_cast<size_t>(w.row_bytes[0]) < min_rb ||
	    __builtin_mul_overflow(static_cast<uint64_t>(w.R),
				   static_cast<uint64_t>(w.row_bytes[0]), &min_stride) ||
	    w.expert_stride[0] < min_stride)
		return false;
	return (w.n_experts == 0u) || (w.bufs[0] != nil);
}

int ggml_encode_embed(const void *raw,
		      id<MTLComputeCommandEncoder> enc,
		      const MetalWeight &emb,
		      const int32_t *token_ids_inline,
		      id<MTLBuffer> token_ids_buf,
		      id<MTLBuffer> out_buf,
		      uint32_t n_tokens,
		      uint32_t d_model)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil ||
	    n_tokens == 0u || d_model == 0u || d_model != emb.K ||
	    !ggml_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline &&
	    static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	EmbedParams p{};
	p.n_tokens  = n_tokens;
	p.d_model   = d_model;
	p.row_bytes = emb.row_bytes[0];
	p.ggml_type = static_cast<uint32_t>(emb.type);

	[enc setComputePipelineState:st->pso_embed];
	[enc setBuffer:emb.bufs[0] offset:0 atIndex:0];
	if (token_ids_inline) {
		[enc setBytes:token_ids_inline
		       length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
		      atIndex:1];
	} else {
		[enc setBuffer:token_ids_buf offset:0 atIndex:1];
	}
	[enc setBuffer:out_buf offset:0 atIndex:2];
	[enc setBytes:&p length:sizeof(p) atIndex:3];

	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
	    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return 0;
}

int ggml_encode_matmul(const void *raw,
		       id<MTLComputeCommandEncoder> enc,
		       id<MTLBuffer> x,
		       size_t x_byte_offset,
		       uint32_t n_tokens,
		       const MetalWeight &w,
		       id<MTLBuffer> bias,
		       id<MTLBuffer> dummy_buf,
		       id<MTLBuffer> y,
		       MatmulPath matmul_path)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !ggml_supports_weight(raw, w))
		return -EINVAL;
	KernelClass cls = KernelClass::Scalar;
	/* F32 weights (e.g. MoE routers) stay on the exact FP32 kernel: the matrix-core
	 * kernels round weights and activations through half. */
	if (w.type == GgmlType::F32) {
		if (matmul_path == MatmulPath::Mpp && !st->have_mpp)
			return -ENOTSUP;
	} else {
		const int src = select_dense_kernel_class(matmul_path, n_tokens, w.R,
							  /*min_mc_small_r=*/65u,
							  /*min_mc_large_r=*/32u,
							  st->have_mpp, cls);
		if (src != 0)
			return src;
	}

	id<MTLComputePipelineState> pso = nil;
	if (cls == KernelClass::Scalar) {
		pso = ggml_matmul_pso(st, w.type);
	} else {
		const int v = ggml_variant(w.type);
		if (v < 0)
			return -ENOTSUP;
		pso = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v].matmul;
	}
	if (pso == nil)
		return -ENOTSUP;

	MatmulParams p{};
	p.n_tokens  = n_tokens;
	p.K         = w.K;
	p.R         = w.R;
	p.row_bytes = w.row_bytes[0];
	p.has_bias  = (bias != nil) ? 1u : 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:2];
	[enc setBuffer:y offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];

	if (cls != KernelClass::Scalar) {
		dispatch_matrix_core(enc, cls, w.R, n_tokens);
		return 0;
	}
	const uint32_t row_tgs = (w.R + 3u) / 4u;
	const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_gate_up(const void *raw,
			    id<MTLComputeCommandEncoder> enc,
			    id<MTLBuffer> x,
			    const MetalExpertWeight &gate_w,
			    const MetalExpertWeight &up_w,
			    bool fused_gate_up,
			    id<MTLBuffer> expert_ids,
			    id<MTLBuffer> moe_act,
			    uint32_t n_tokens,
			    uint32_t top_k,
			    uint32_t d_model,
			    uint32_t d_ff_exp,
			    uint32_t exp_start,
			    uint32_t exp_end)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || x == nil || expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!ggml_supports_expert_weight(raw, gate_w) || !ggml_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || u_ref.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end ||
	    (exp_end - exp_start) > gate_w.n_experts ||
	    (exp_end - exp_start) > u_ref.n_experts)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;

	MoeGateUpParams gp{};
	gp.gate_exp_stride = gate_w.expert_stride[0];
	gp.up_exp_stride   = u_ref.expert_stride[0];
	gp.up_base_offset  = fused_gate_up
			     ? (static_cast<uint64_t>(d_ff_exp) * gate_w.row_bytes[0])
			     : 0u;
	gp.n_tokens        = n_tokens;
	gp.top_k           = top_k;
	gp.d_model         = d_model;
	gp.d_ff_exp        = d_ff_exp;
	gp.gate_row_bytes  = gate_w.row_bytes[0];
	gp.up_row_bytes    = u_ref.row_bytes[0];
	gp.exp_start       = exp_start;
	gp.exp_end         = exp_end;
	gp.gate_type       = static_cast<uint32_t>(gate_w.type);
	gp.up_type         = static_cast<uint32_t>(u_ref.type);

	id<MTLComputePipelineState> pso = (gate_w.type == u_ref.type)
					  ? ggml_moe_gu_pso(st, gate_w.type)
					  : st->pso_moe_gu_generic;
	if (pso == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:2];
	[enc setBuffer:expert_ids offset:0 atIndex:3];
	[enc setBuffer:moe_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_down(const void *raw,
			 id<MTLComputeCommandEncoder> enc,
			 id<MTLBuffer> moe_act,
			 const MetalExpertWeight &down_w,
			 id<MTLBuffer> expert_ids,
			 id<MTLBuffer> expert_weights,
			 id<MTLBuffer> out_buf,
			 uint32_t n_tokens,
			 uint32_t top_k,
			 uint32_t d_ff_exp,
			 uint32_t d_model,
			 uint32_t exp_start,
			 uint32_t exp_end)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || moe_act == nil || expert_ids == nil ||
	    expert_weights == nil || out_buf == nil ||
	    n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	id<MTLComputePipelineState> pso = ggml_moe_down_pso(st, down_w.type);
	if (pso == nil)
		return -ENOTSUP;

	MoeDownParams dp{};
	dp.down_exp_stride = down_w.expert_stride[0];
	dp.n_tokens        = n_tokens;
	dp.top_k           = top_k;
	dp.d_ff_exp        = d_ff_exp;
	dp.d_model         = d_model;
	dp.down_row_bytes  = down_w.row_bytes[0];
	dp.exp_start       = exp_start;
	dp.exp_end         = exp_end;
	dp.pad             = 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:expert_ids offset:0 atIndex:2];
	[enc setBuffer:expert_weights offset:0 atIndex:3];
	[enc setBuffer:out_buf offset:0 atIndex:4];
	[enc setBytes:&dp length:sizeof(dp) atIndex:5];

	const uint32_t row_tgs = (d_model + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

/*
 * Fused gate/up experts with the Inkling 2 SiTU activation: one dot product against the
 * gate rows and one against the up rows of each routed expert, both scaled by that
 * expert's gate_up_scale, then act = beta * tanh(g / beta) * sigmoid(g) *
 * (linear_beta * tanh(u / linear_beta)).
 */
int ggml_encode_moe_gate_up_situ(const void *raw,
				 id<MTLComputeCommandEncoder> enc,
				 id<MTLBuffer> x,
				 const MetalExpertWeight &gate_up_w,
				 id<MTLBuffer> gate_up_scale,
				 id<MTLBuffer> expert_ids,
				 id<MTLBuffer> moe_act,
				 uint32_t n_tokens,
				 uint32_t top_k,
				 uint32_t d_model,
				 uint32_t d_ff_exp,
				 uint32_t exp_start,
				 uint32_t exp_end,
				 float beta,
				 float linear_beta)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || x == nil || gate_up_scale == nil || expert_ids == nil ||
	    moe_act == nil || n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u ||
	    !std::isfinite(beta) || beta == 0.0f ||
	    !std::isfinite(linear_beta) || linear_beta == 0.0f)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, gate_up_w) || gate_up_w.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > gate_up_w.n_experts)
		return -EINVAL;
	if (gate_up_w.K != d_model || static_cast<uint64_t>(gate_up_w.R) < 2ULL * d_ff_exp)
		return -EINVAL;
	if ([gate_up_scale length] < static_cast<NSUInteger>(exp_end) * sizeof(float))
		return -EINVAL;

	const int variant = ggml_variant(gate_up_w.type);
	id<MTLComputePipelineState> pso = (variant >= 0) ? st->pso_moe_gu_situ[variant] : nil;
	if (pso == nil)
		return -ENOTSUP;

	MoeGateUpSituParams gp{};
	gp.exp_stride     = gate_up_w.expert_stride[0];
	gp.up_base_offset = static_cast<uint64_t>(d_ff_exp) * gate_up_w.row_bytes[0];
	gp.n_tokens       = n_tokens;
	gp.top_k          = top_k;
	gp.d_model        = d_model;
	gp.d_ff_exp       = d_ff_exp;
	gp.row_bytes      = gate_up_w.row_bytes[0];
	gp.exp_start      = exp_start;
	gp.exp_end        = exp_end;
	gp.beta           = beta;
	gp.linear_beta    = linear_beta;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_up_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_up_scale offset:0 atIndex:2];
	[enc setBuffer:expert_ids offset:0 atIndex:3];
	[enc setBuffer:moe_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_grouped_gate_up_situ(const void *raw,
					 id<MTLComputeCommandEncoder> enc,
					 id<MTLBuffer> sorted_x,
					 const MetalExpertWeight &gate_up_w,
					 id<MTLBuffer> gate_up_scale,
					 id<MTLBuffer> tile_map,
					 id<MTLBuffer> indirect_args,
					 id<MTLBuffer> sorted_act,
					 uint32_t d_model,
					 uint32_t d_ff_exp,
					 uint32_t exp_start,
					 float beta,
					 float linear_beta,
					 MatmulPath matmul_path)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || gate_up_scale == nil ||
	    tile_map == nil || indirect_args == nil || sorted_act == nil ||
	    d_model == 0u || d_ff_exp == 0u ||
	    !std::isfinite(beta) || beta == 0.0f ||
	    !std::isfinite(linear_beta) || linear_beta == 0.0f)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, gate_up_w) || gate_up_w.bufs[0] == nil ||
	    gate_up_w.n_experts == 0u)
		return -EINVAL;
	if (gate_up_w.K != d_model || static_cast<uint64_t>(gate_up_w.R) < 2ULL * d_ff_exp)
		return -EINVAL;
	const uint64_t scale_end = static_cast<uint64_t>(exp_start) + static_cast<uint64_t>(gate_up_w.n_experts);
	if (scale_end > static_cast<uint64_t>([gate_up_scale length]) / sizeof(float))
		return -EINVAL;

	const int v = ggml_variant(gate_up_w.type);
	if (v < 0)
		return -ENOTSUP;

	KernelClass cls = KernelClass::Scalar;
	const int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	if (cls == KernelClass::Scalar)
		return -ENOTSUP;
	id<MTLComputePipelineState> pso = ((cls == KernelClass::Mpp)
						   ? st->pso_moe_grouped_gu_situ_mpp
						   : st->pso_moe_grouped_gu_situ_mma)[v];
	if (pso == nil)
		return -ENOTSUP;

	MetalMoeGroupedGgmlSituParams gp{};
	gp.exp_stride     = gate_up_w.expert_stride[0];
	gp.up_base_offset = static_cast<uint64_t>(d_ff_exp) * gate_up_w.row_bytes[0];
	gp.K              = d_model;
	gp.R              = d_ff_exp;
	gp.row_bytes      = gate_up_w.row_bytes[0];
	gp.exp_start      = exp_start;
	gp.beta           = beta;
	gp.linear_beta    = linear_beta;

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_up_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_up_scale offset:0 atIndex:2];
	[enc setBuffer:tile_map offset:0 atIndex:3];
	[enc setBuffer:sorted_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 2: WeightFormat::MlxAffine (zero-copy 3-plane)            */
/* -------------------------------------------------------------------------- */

constexpr size_t kMlxVariants = 6u;

/* Kernel-name suffix of every (bits, group_size) variant, in mlx_variant() order. */
const char *const kMlxVariantNames[kMlxVariants] = {
	"mlx_q4_g32", "mlx_q4_g64", "mlx_q4_g128",
	"mlx_q8_g32", "mlx_q8_g64", "mlx_q8_g128",
};

/* Index into kMlxVariantNames for a (bits, group_size) pair, or -1 when unsupported. */
int mlx_variant(uint32_t bits, uint32_t gs)
{
	const int b = (bits == 4u) ? 0 : ((bits == 8u) ? 3 : -1);
	const int g = (gs == 32u) ? 0 : ((gs == 64u) ? 1 : ((gs == 128u) ? 2 : -1));
	return (b < 0 || g < 0) ? -1 : (b + g);
}

struct MlxMetalState {
	id<MTLComputePipelineState> pso_embed = nil;

	id<MTLComputePipelineState> pso_matmul_q4_g32  = nil;
	id<MTLComputePipelineState> pso_matmul_q4_g64  = nil;
	id<MTLComputePipelineState> pso_matmul_q4_g128 = nil;
	id<MTLComputePipelineState> pso_matmul_q8_g32  = nil;
	id<MTLComputePipelineState> pso_matmul_q8_g64  = nil;
	id<MTLComputePipelineState> pso_matmul_q8_g128 = nil;

	id<MTLComputePipelineState> pso_moe_gu_q4_g32  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_g64  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q4_g128 = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_g32  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_g64  = nil;
	id<MTLComputePipelineState> pso_moe_gu_q8_g128 = nil;
	id<MTLComputePipelineState> pso_moe_gu_generic = nil;

	id<MTLComputePipelineState> pso_moe_down_q4_g32  = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_g64  = nil;
	id<MTLComputePipelineState> pso_moe_down_q4_g128 = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_g32  = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_g64  = nil;
	id<MTLComputePipelineState> pso_moe_down_q8_g128 = nil;

	/* Matrix-core kernels: Metal 3.1 simdgroup_matrix and (optional) Metal 4 MPP */
	MatrixCorePsoSet mma[kMlxVariants];
	MatrixCorePsoSet mpp[kMlxVariants];
	bool             have_mpp = false;
};

struct MlxPsoSpec {
	const char *name;
	id<MTLComputePipelineState> MlxMetalState::*slot;
};

const MlxPsoSpec kMlxPsoSpecs[] = {
	{"embed_lookup_mlx",                     &MlxMetalState::pso_embed},
	{"matmul_mlx_q4_g32",                    &MlxMetalState::pso_matmul_q4_g32},
	{"matmul_mlx_q4_g64",                    &MlxMetalState::pso_matmul_q4_g64},
	{"matmul_mlx_q4_g128",                   &MlxMetalState::pso_matmul_q4_g128},
	{"matmul_mlx_q8_g32",                    &MlxMetalState::pso_matmul_q8_g32},
	{"matmul_mlx_q8_g64",                    &MlxMetalState::pso_matmul_q8_g64},
	{"matmul_mlx_q8_g128",                   &MlxMetalState::pso_matmul_q8_g128},
	{"moe_gate_up_swiglu_mlx_q4_g32",        &MlxMetalState::pso_moe_gu_q4_g32},
	{"moe_gate_up_swiglu_mlx_q4_g64",        &MlxMetalState::pso_moe_gu_q4_g64},
	{"moe_gate_up_swiglu_mlx_q4_g128",       &MlxMetalState::pso_moe_gu_q4_g128},
	{"moe_gate_up_swiglu_mlx_q8_g32",        &MlxMetalState::pso_moe_gu_q8_g32},
	{"moe_gate_up_swiglu_mlx_q8_g64",        &MlxMetalState::pso_moe_gu_q8_g64},
	{"moe_gate_up_swiglu_mlx_q8_g128",       &MlxMetalState::pso_moe_gu_q8_g128},
	{"moe_gate_up_swiglu_mlx_generic",       &MlxMetalState::pso_moe_gu_generic},
	{"moe_down_weighted_reduce_mlx_q4_g32",  &MlxMetalState::pso_moe_down_q4_g32},
	{"moe_down_weighted_reduce_mlx_q4_g64",  &MlxMetalState::pso_moe_down_q4_g64},
	{"moe_down_weighted_reduce_mlx_q4_g128", &MlxMetalState::pso_moe_down_q4_g128},
	{"moe_down_weighted_reduce_mlx_q8_g32",  &MlxMetalState::pso_moe_down_q8_g32},
	{"moe_down_weighted_reduce_mlx_q8_g64",  &MlxMetalState::pso_moe_down_q8_g64},
	{"moe_down_weighted_reduce_mlx_q8_g128", &MlxMetalState::pso_moe_down_q8_g128},
};

void mlx_release_pipelines(void *raw)
{
	auto *st = static_cast<MlxMetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kMlxPsoSpecs)
		release_pso(st->*(spec.slot));
	for (size_t v = 0u; v < kMlxVariants; v++) {
		st->mma[v].release();
		st->mpp[v].release();
	}
	st->have_mpp = false;
}

int mlx_init_pipelines(void *raw,
		       id<MTLDevice> device,
		       id<MTLLibrary> library,
		       id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<MlxMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	mlx_release_pipelines(st);
	for (const auto &spec : kMlxPsoSpecs) {
		st->*(spec.slot) = make_pso(device, library, spec.name);
		if (st->*(spec.slot) == nil) {
			mlx_release_pipelines(st);
			return -EINVAL;
		}
	}
	for (size_t v = 0u; v < kMlxVariants; v++) {
		if (!make_matrix_core_set(device, library, kMlxVariantNames[v], "mma", st->mma[v]) ||
		    (metal4_library != nil &&
		     !make_matrix_core_set(device, metal4_library, kMlxVariantNames[v], "mpp", st->mpp[v]))) {
			mlx_release_pipelines(st);
			return -EINVAL;
		}
	}
	st->have_mpp = (metal4_library != nil);
	return 0;
}

id<MTLComputePipelineState> mlx_matmul_pso(const MlxMetalState *st, uint32_t bits, uint32_t gs)
{
	if (bits == 4u) {
		if (gs == 32u)  return st->pso_matmul_q4_g32;
		if (gs == 64u)  return st->pso_matmul_q4_g64;
		if (gs == 128u) return st->pso_matmul_q4_g128;
	} else if (bits == 8u) {
		if (gs == 32u)  return st->pso_matmul_q8_g32;
		if (gs == 64u)  return st->pso_matmul_q8_g64;
		if (gs == 128u) return st->pso_matmul_q8_g128;
	}
	return nil;
}

id<MTLComputePipelineState> mlx_moe_gu_pso(const MlxMetalState *st, uint32_t bits, uint32_t gs)
{
	if (bits == 4u) {
		if (gs == 32u)  return st->pso_moe_gu_q4_g32;
		if (gs == 64u)  return st->pso_moe_gu_q4_g64;
		if (gs == 128u) return st->pso_moe_gu_q4_g128;
	} else if (bits == 8u) {
		if (gs == 32u)  return st->pso_moe_gu_q8_g32;
		if (gs == 64u)  return st->pso_moe_gu_q8_g64;
		if (gs == 128u) return st->pso_moe_gu_q8_g128;
	}
	return nil;
}

id<MTLComputePipelineState> mlx_moe_down_pso(const MlxMetalState *st, uint32_t bits, uint32_t gs)
{
	if (bits == 4u) {
		if (gs == 32u)  return st->pso_moe_down_q4_g32;
		if (gs == 64u)  return st->pso_moe_down_q4_g64;
		if (gs == 128u) return st->pso_moe_down_q4_g128;
	} else if (bits == 8u) {
		if (gs == 32u)  return st->pso_moe_down_q8_g32;
		if (gs == 64u)  return st->pso_moe_down_q8_g64;
		if (gs == 128u) return st->pso_moe_down_q8_g128;
	}
	return nil;
}

bool mlx_quant_params_valid(uint32_t bits, uint32_t gs, uint32_t K)
{
	return (bits == 4u || bits == 8u) &&
	       (gs == 32u || gs == 64u || gs == 128u) &&
	       K > 0u && (K % gs) == 0u;
}

bool mlx_planes_geometry_valid(uint32_t bits,
			       uint32_t gs,
			       uint32_t K,
			       const PlaneDtype (&dtypes)[kMaxWeightPlanes],
			       const uint32_t (&row_bytes)[kMaxWeightPlanes])
{
	if (!mlx_quant_params_valid(bits, gs, K))
		return false;
	if (dtypes[0] != PlaneDtype::U32 ||
	    !plane_dtype_is_float(dtypes[1]) ||
	    !plane_dtype_is_float(dtypes[2]))
		return false;
	const uint64_t eb0 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[0]));
	const uint64_t eb1 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
	const uint64_t eb2 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[2]));
	if (eb0 == 0u || eb1 == 0u || eb2 == 0u)
		return false;
	const uint64_t expected_w_rb = static_cast<uint64_t>(K / (32u / bits)) * eb0;
	const uint64_t n_groups      = static_cast<uint64_t>(K / gs);
	const uint64_t expected_s_rb = n_groups * eb1;
	const uint64_t expected_b_rb = n_groups * eb2;
	return row_bytes[0] >= expected_w_rb && (row_bytes[0] % eb0) == 0u &&
	       row_bytes[1] >= expected_s_rb && (row_bytes[1] % eb1) == 0u &&
	       row_bytes[2] >= expected_b_rb && (row_bytes[2] % eb2) == 0u;
}

int mlx_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.n_planes != 3u || K == 0u || R == 0u)
		return -EINVAL;
	if (!((wb.bits == 4u || wb.bits == 8u) &&
	      (wb.group_size == 32u || wb.group_size == 64u || wb.group_size == 128u)))
		return -ENOTSUP;

	PlaneDtype dtypes[kMaxWeightPlanes]{};
	uint32_t   row_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < 3u; p++) {
		if (wb.planes[p].layout != PlaneLayout::RowMajor ||
		    wb.planes[p].tile_row_phase != 0u)
			return -EINVAL;
		dtypes[p]    = wb.planes[p].dtype;
		row_bytes[p] = wb.planes[p].row_bytes;
	}
	if (!mlx_planes_geometry_valid(wb.bits, wb.group_size, K, dtypes, row_bytes))
		return -EINVAL;

	if (is_expert) {
		for (uint32_t p = 0u; p < 3u; p++) {
			const uint64_t eb = static_cast<uint64_t>(plane_dtype_bytes(dtypes[p]));
			uint64_t min_stride = 0u;
			if (eb == 0u ||
			    __builtin_mul_overflow(static_cast<uint64_t>(R),
						   static_cast<uint64_t>(row_bytes[p]),
						   &min_stride))
				return -EINVAL;
			const uint64_t stride = (wb.planes[p].expert_stride > 0u)
							? wb.planes[p].expert_stride
							: min_stride;
			if (stride < min_stride || (stride % eb) != 0u)
				return -EINVAL;
		}
	}
	return 0;
}

bool mlx_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	return st && w.format == WeightFormat::MlxAffine && w.n_planes == 3u &&
	       w.plane_layouts[0] == PlaneLayout::RowMajor &&
	       w.plane_layouts[1] == PlaneLayout::RowMajor &&
	       w.plane_layouts[2] == PlaneLayout::RowMajor &&
	       w.tile_row_phase[0] == 0u &&
	       w.tile_row_phase[1] == 0u &&
	       w.tile_row_phase[2] == 0u &&
	       w.bufs[0] != nil && w.bufs[1] != nil && w.bufs[2] != nil &&
	       mlx_planes_geometry_valid(w.bits, w.group_size, w.K, w.plane_dtypes, w.row_bytes) &&
	       mlx_matmul_pso(st, w.bits, w.group_size) != nil;
}

bool mlx_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || w.format != WeightFormat::MlxAffine)
		return false;
	if (mlx_moe_down_pso(st, w.bits, w.group_size) == nil ||
	    mlx_moe_gu_pso(st, w.bits, w.group_size) == nil)
		return false;
	if (w.n_planes != 3u || w.R == 0u ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.plane_layouts[1] != PlaneLayout::RowMajor ||
	    w.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_geometry_valid(w.bits, w.group_size, w.K, w.plane_dtypes, w.row_bytes))
		return false;
	for (uint32_t p = 0u; p < 3u; p++) {
		if (w.n_experts > 0u && w.bufs[p] == nil)
			return false;
		const uint64_t eb = static_cast<uint64_t>(plane_dtype_bytes(w.plane_dtypes[p]));
		uint64_t min_stride = 0u;
		if (eb == 0u ||
		    __builtin_mul_overflow(static_cast<uint64_t>(w.R),
					   static_cast<uint64_t>(w.row_bytes[p]), &min_stride) ||
		    w.expert_stride[p] < min_stride ||
		    (w.expert_stride[p] % eb) != 0u)
			return false;
	}
	return true;
}

int mlx_encode_embed(const void *raw,
		     id<MTLComputeCommandEncoder> enc,
		     const MetalWeight &emb,
		     const int32_t *token_ids_inline,
		     id<MTLBuffer> token_ids_buf,
		     id<MTLBuffer> out_buf,
		     uint32_t n_tokens,
		     uint32_t d_model)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil ||
	    n_tokens == 0u || d_model == 0u || d_model != emb.K ||
	    !mlx_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline &&
	    static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	MlxEmbedParams p{};
	p.n_tokens    = n_tokens;
	p.d_model     = d_model;
	p.bits        = emb.bits;
	p.group_size  = emb.group_size;
	p.w_row_words = emb.row_bytes[0] >> 2;
	p.s_row_bytes = emb.row_bytes[1];
	p.b_row_bytes = emb.row_bytes[2];
	p.scale_dtype = static_cast<uint32_t>(emb.plane_dtypes[1]);
	p.bias_dtype  = static_cast<uint32_t>(emb.plane_dtypes[2]);
	p.pad         = 0u;

	[enc setComputePipelineState:st->pso_embed];
	[enc setBuffer:emb.bufs[0] offset:0 atIndex:0];
	[enc setBuffer:emb.bufs[1] offset:0 atIndex:1];
	[enc setBuffer:emb.bufs[2] offset:0 atIndex:2];
	if (token_ids_inline) {
		[enc setBytes:token_ids_inline
		       length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
		      atIndex:3];
	} else {
		[enc setBuffer:token_ids_buf offset:0 atIndex:3];
	}
	[enc setBuffer:out_buf offset:0 atIndex:4];
	[enc setBytes:&p length:sizeof(p) atIndex:5];

	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
	    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return 0;
}

int mlx_encode_matmul(const void *raw,
		      id<MTLComputeCommandEncoder> enc,
		      id<MTLBuffer> x,
		      size_t x_byte_offset,
		      uint32_t n_tokens,
		      const MetalWeight &w,
		      id<MTLBuffer> bias,
		      id<MTLBuffer> dummy_buf,
		      id<MTLBuffer> y,
		      MatmulPath matmul_path)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !mlx_supports_weight(raw, w))
		return -EINVAL;
	KernelClass cls = KernelClass::Scalar;
	const int src = select_dense_kernel_class(matmul_path, n_tokens, w.R,
						  /*min_mc_small_r=*/48u,
						  /*min_mc_large_r=*/16u,
						  st->have_mpp, cls);
	if (src != 0)
		return src;

	id<MTLComputePipelineState> pso = nil;
	if (cls == KernelClass::Scalar) {
		pso = mlx_matmul_pso(st, w.bits, w.group_size);
	} else {
		const int v = mlx_variant(w.bits, w.group_size);
		if (v < 0)
			return -ENOTSUP;
		pso = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v].matmul;
	}
	if (pso == nil)
		return -ENOTSUP;

	MlxMatmulParams p{};
	p.n_tokens    = n_tokens;
	p.K           = w.K;
	p.R           = w.R;
	p.w_row_words = w.row_bytes[0] >> 2;
	p.s_row_bytes = w.row_bytes[1];
	p.b_row_bytes = w.row_bytes[2];
	p.scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	p.bias_dtype  = static_cast<uint32_t>(w.plane_dtypes[2]);
	p.has_bias    = (bias != nil) ? 1u : 0u;
	p.pad         = 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:4];
	[enc setBuffer:y offset:0 atIndex:5];
	[enc setBytes:&p length:sizeof(p) atIndex:6];

	if (cls != KernelClass::Scalar) {
		dispatch_matrix_core(enc, cls, w.R, n_tokens);
		return 0;
	}
	const uint32_t row_tgs = (w.R + 3u) / 4u;
	const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int mlx_encode_moe_gate_up(const void *raw,
			   id<MTLComputeCommandEncoder> enc,
			   id<MTLBuffer> x,
			   const MetalExpertWeight &gate_w,
			   const MetalExpertWeight &up_w,
			   bool fused_gate_up,
			   id<MTLBuffer> expert_ids,
			   id<MTLBuffer> moe_act,
			   uint32_t n_tokens,
			   uint32_t top_k,
			   uint32_t d_model,
			   uint32_t d_ff_exp,
			   uint32_t exp_start,
			   uint32_t exp_end)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || x == nil || expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!mlx_supports_expert_weight(raw, gate_w) || !mlx_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || u_ref.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end ||
	    (exp_end - exp_start) > gate_w.n_experts ||
	    (exp_end - exp_start) > u_ref.n_experts)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;

	MlxMoeGateUpParams gp{};
	gp.gate_w_exp_words = gate_w.expert_stride[0] >> 2;
	gp.gate_s_exp_bytes = gate_w.expert_stride[1];
	gp.gate_b_exp_bytes = gate_w.expert_stride[2];
	gp.up_w_exp_words   = u_ref.expert_stride[0] >> 2;
	gp.up_s_exp_bytes   = u_ref.expert_stride[1];
	gp.up_b_exp_bytes   = u_ref.expert_stride[2];
	gp.n_tokens         = n_tokens;
	gp.top_k            = top_k;
	gp.d_model          = d_model;
	gp.d_ff_exp         = d_ff_exp;
	gp.up_row_offset    = fused_gate_up ? d_ff_exp : 0u;
	gp.exp_start        = exp_start;
	gp.exp_end          = exp_end;
	gp.gate_w_row_words = gate_w.row_bytes[0] >> 2;
	gp.gate_s_row_bytes = gate_w.row_bytes[1];
	gp.gate_b_row_bytes = gate_w.row_bytes[2];
	gp.gate_scale_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.gate_bias_dtype  = static_cast<uint32_t>(gate_w.plane_dtypes[2]);
	gp.gate_bits        = gate_w.bits;
	gp.gate_group_size  = gate_w.group_size;
	gp.up_w_row_words   = u_ref.row_bytes[0] >> 2;
	gp.up_s_row_bytes   = u_ref.row_bytes[1];
	gp.up_b_row_bytes   = u_ref.row_bytes[2];
	gp.up_scale_dtype   = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.up_bias_dtype    = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	gp.up_bits          = u_ref.bits;
	gp.up_group_size    = u_ref.group_size;
	gp.pad              = 0u;

	const bool same_quant = (gate_w.bits == u_ref.bits && gate_w.group_size == u_ref.group_size);
	id<MTLComputePipelineState> pso = same_quant
					  ? mlx_moe_gu_pso(st, gate_w.bits, gate_w.group_size)
					  : st->pso_moe_gu_generic;
	if (pso == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gate_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
	[enc setBuffer:u_ref.bufs[2] offset:0 atIndex:6];
	[enc setBuffer:expert_ids offset:0 atIndex:7];
	[enc setBuffer:moe_act offset:0 atIndex:8];
	[enc setBytes:&gp length:sizeof(gp) atIndex:9];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int mlx_encode_moe_down(const void *raw,
			id<MTLComputeCommandEncoder> enc,
			id<MTLBuffer> moe_act,
			const MetalExpertWeight &down_w,
			id<MTLBuffer> expert_ids,
			id<MTLBuffer> expert_weights,
			id<MTLBuffer> out_buf,
			uint32_t n_tokens,
			uint32_t top_k,
			uint32_t d_ff_exp,
			uint32_t d_model,
			uint32_t exp_start,
			uint32_t exp_end)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || moe_act == nil || expert_ids == nil ||
	    expert_weights == nil || out_buf == nil ||
	    n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!mlx_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	id<MTLComputePipelineState> pso = mlx_moe_down_pso(st, down_w.bits, down_w.group_size);
	if (pso == nil)
		return -ENOTSUP;

	MlxMoeDownParams dp{};
	dp.down_w_exp_words = down_w.expert_stride[0] >> 2;
	dp.down_s_exp_bytes = down_w.expert_stride[1];
	dp.down_b_exp_bytes = down_w.expert_stride[2];
	dp.n_tokens         = n_tokens;
	dp.top_k            = top_k;
	dp.d_ff_exp         = d_ff_exp;
	dp.d_model          = d_model;
	dp.exp_start        = exp_start;
	dp.exp_end          = exp_end;
	dp.down_w_row_words = down_w.row_bytes[0] >> 2;
	dp.down_s_row_bytes = down_w.row_bytes[1];
	dp.down_b_row_bytes = down_w.row_bytes[2];
	dp.scale_dtype      = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	dp.bias_dtype       = static_cast<uint32_t>(down_w.plane_dtypes[2]);
	dp.pad              = 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:down_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:expert_ids offset:0 atIndex:4];
	[enc setBuffer:expert_weights offset:0 atIndex:5];
	[enc setBuffer:out_buf offset:0 atIndex:6];
	[enc setBytes:&dp length:sizeof(dp) atIndex:7];

	const uint32_t row_tgs = (d_model + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_grouped_gate_up(const void *raw,
				    id<MTLComputeCommandEncoder> enc,
				    id<MTLBuffer> sorted_x,
				    const MetalExpertWeight &gate_w,
				    const MetalExpertWeight &up_w,
				    bool fused_gate_up,
				    id<MTLBuffer> tile_map,
				    id<MTLBuffer> indirect_args,
				    id<MTLBuffer> sorted_act,
				    uint32_t d_model,
				    uint32_t d_ff_exp,
				    MatmulPath matmul_path,
				    uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!ggml_supports_expert_weight(raw, gate_w) || !ggml_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || u_ref.bufs[0] == nil)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;
	/* One tile loader decodes both gate and up: mixed types stay on the per-token path. */
	if (gate_w.type != u_ref.type)
		return -ENOTSUP;
	const int v = ggml_variant(gate_w.type);
	if (v < 0)
		return -ENOTSUP;

	KernelClass cls = KernelClass::Scalar;
	int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	const MatrixCorePsoSet &set = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v];
	if (cls == KernelClass::Scalar || set.gate_up == nil)
		return -ENOTSUP;

	MetalMoeGroupedGgmlParams gp{};
	gp.gate_exp_stride = gate_w.expert_stride[0];
	gp.up_exp_stride   = u_ref.expert_stride[0];
	gp.up_base_offset  = fused_gate_up
			     ? (static_cast<uint64_t>(d_ff_exp) * gate_w.row_bytes[0])
			     : 0u;
	gp.K               = d_model;
	gp.R               = d_ff_exp;
	gp.gate_row_bytes  = gate_w.row_bytes[0];
	gp.up_row_bytes    = u_ref.row_bytes[0];

	[enc setComputePipelineState:set.gate_up];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:2];
	[enc setBuffer:tile_map offset:0 atIndex:3];
	[enc setBuffer:sorted_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int ggml_encode_moe_grouped_down(const void *raw,
				 id<MTLComputeCommandEncoder> enc,
				 id<MTLBuffer> sorted_act,
				 const MetalExpertWeight &down_w,
				 id<MTLBuffer> tile_map,
				 id<MTLBuffer> indirect_args,
				 id<MTLBuffer> sorted_out,
				 uint32_t d_ff_exp,
				 uint32_t d_model,
				 MatmulPath matmul_path,
				 uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;
	const int v = ggml_variant(down_w.type);
	if (v < 0)
		return -ENOTSUP;

	KernelClass cls = KernelClass::Scalar;
	int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	const MatrixCorePsoSet &set = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v];
	if (cls == KernelClass::Scalar || set.down == nil)
		return -ENOTSUP;

	MetalMoeGroupedGgmlParams gp{};
	gp.gate_exp_stride = down_w.expert_stride[0];
	gp.K               = d_ff_exp;
	gp.R               = d_model;
	gp.gate_row_bytes  = down_w.row_bytes[0];

	[enc setComputePipelineState:set.down];
	[enc setBuffer:sorted_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:tile_map offset:0 atIndex:2];
	[enc setBuffer:sorted_out offset:0 atIndex:3];
	[enc setBytes:&gp length:sizeof(gp) atIndex:4];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, down));
	return 0;
}

int mlx_encode_moe_grouped_gate_up(const void *raw,
				   id<MTLComputeCommandEncoder> enc,
				   id<MTLBuffer> sorted_x,
				   const MetalExpertWeight &gate_w,
				   const MetalExpertWeight &up_w,
				   bool fused_gate_up,
				   id<MTLBuffer> tile_map,
				   id<MTLBuffer> indirect_args,
				   id<MTLBuffer> sorted_act,
				   uint32_t d_model,
				   uint32_t d_ff_exp,
				   MatmulPath matmul_path,
				   uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!mlx_supports_expert_weight(raw, gate_w) || !mlx_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	for (uint32_t p = 0u; p < 3u; p++) {
		if (gate_w.bufs[p] == nil || u_ref.bufs[p] == nil)
			return -EINVAL;
	}
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;
	/* One tile loader decodes both gate and up: mixed quantization stays on the per-token path. */
	if (gate_w.bits != u_ref.bits || gate_w.group_size != u_ref.group_size)
		return -ENOTSUP;
	const int v = mlx_variant(gate_w.bits, gate_w.group_size);
	if (v < 0)
		return -ENOTSUP;

	KernelClass cls = KernelClass::Scalar;
	int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	const MatrixCorePsoSet &set = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v];
	if (cls == KernelClass::Scalar || set.gate_up == nil)
		return -ENOTSUP;

	MetalMoeGroupedMlxParams gp{};
	gp.gate_w_exp_words = gate_w.expert_stride[0] >> 2;
	gp.gate_s_exp_bytes = gate_w.expert_stride[1];
	gp.gate_b_exp_bytes = gate_w.expert_stride[2];
	gp.up_w_exp_words   = u_ref.expert_stride[0] >> 2;
	gp.up_s_exp_bytes   = u_ref.expert_stride[1];
	gp.up_b_exp_bytes   = u_ref.expert_stride[2];
	gp.K                = d_model;
	gp.R                = d_ff_exp;
	gp.up_row_offset    = fused_gate_up ? d_ff_exp : 0u;
	gp.gate_w_row_words = gate_w.row_bytes[0] >> 2;
	gp.gate_s_row_bytes = gate_w.row_bytes[1];
	gp.gate_b_row_bytes = gate_w.row_bytes[2];
	gp.gate_scale_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.gate_bias_dtype  = static_cast<uint32_t>(gate_w.plane_dtypes[2]);
	gp.up_w_row_words   = u_ref.row_bytes[0] >> 2;
	gp.up_s_row_bytes   = u_ref.row_bytes[1];
	gp.up_b_row_bytes   = u_ref.row_bytes[2];
	gp.up_scale_dtype   = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.up_bias_dtype    = static_cast<uint32_t>(u_ref.plane_dtypes[2]);

	[enc setComputePipelineState:set.gate_up];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gate_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
	[enc setBuffer:u_ref.bufs[2] offset:0 atIndex:6];
	[enc setBuffer:tile_map offset:0 atIndex:7];
	[enc setBuffer:sorted_act offset:0 atIndex:8];
	[enc setBytes:&gp length:sizeof(gp) atIndex:9];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int mlx_encode_moe_grouped_down(const void *raw,
				id<MTLComputeCommandEncoder> enc,
				id<MTLBuffer> sorted_act,
				const MetalExpertWeight &down_w,
				id<MTLBuffer> tile_map,
				id<MTLBuffer> indirect_args,
				id<MTLBuffer> sorted_out,
				uint32_t d_ff_exp,
				uint32_t d_model,
				MatmulPath matmul_path,
				uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!mlx_supports_expert_weight(raw, down_w) ||
	    down_w.bufs[0] == nil || down_w.bufs[1] == nil || down_w.bufs[2] == nil)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;
	const int v = mlx_variant(down_w.bits, down_w.group_size);
	if (v < 0)
		return -ENOTSUP;

	KernelClass cls = KernelClass::Scalar;
	int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	const MatrixCorePsoSet &set = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v];
	if (cls == KernelClass::Scalar || set.down == nil)
		return -ENOTSUP;

	MetalMoeGroupedMlxParams gp{};
	gp.gate_w_exp_words = down_w.expert_stride[0] >> 2;
	gp.gate_s_exp_bytes = down_w.expert_stride[1];
	gp.gate_b_exp_bytes = down_w.expert_stride[2];
	gp.K                = d_ff_exp;
	gp.R                = d_model;
	gp.gate_w_row_words = down_w.row_bytes[0] >> 2;
	gp.gate_s_row_bytes = down_w.row_bytes[1];
	gp.gate_b_row_bytes = down_w.row_bytes[2];
	gp.gate_scale_dtype = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	gp.gate_bias_dtype  = static_cast<uint32_t>(down_w.plane_dtypes[2]);

	[enc setComputePipelineState:set.down];
	[enc setBuffer:sorted_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:down_w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:tile_map offset:0 atIndex:4];
	[enc setBuffer:sorted_out offset:0 atIndex:5];
	[enc setBytes:&gp length:sizeof(gp) atIndex:6];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, down));
	return 0;
}

const MetalQuantOps kGgmlMetalOps = {
	WeightFormat::GgmlBlock,
	"ggml_block",
	&ggml_init_pipelines,
	&ggml_release_pipelines,
	&ggml_validate_bundle,
	&ggml_supports_weight,
	&ggml_supports_expert_weight,
	&ggml_encode_embed,
	&ggml_encode_matmul,
	&ggml_encode_moe_gate_up,
	&ggml_encode_moe_down,
	&ggml_encode_moe_grouped_gate_up,
	&ggml_encode_moe_grouped_down,
	&ggml_encode_moe_gate_up_situ,
	&ggml_encode_moe_grouped_gate_up_situ,
};

const MetalQuantOps kMlxMetalOps = {
	WeightFormat::MlxAffine,
	"mlx_affine",
	&mlx_init_pipelines,
	&mlx_release_pipelines,
	&mlx_validate_bundle,
	&mlx_supports_weight,
	&mlx_supports_expert_weight,
	&mlx_encode_embed,
	&mlx_encode_matmul,
	&mlx_encode_moe_gate_up,
	&mlx_encode_moe_down,
	&mlx_encode_moe_grouped_gate_up,
	&mlx_encode_moe_grouped_down,
};

/* -------------------------------------------------------------------------- */
/* Built-in handler 3: WeightFormat::Fp8Block2D (zero-copy 2-plane FP8)       */
/* -------------------------------------------------------------------------- */

struct Fp8MetalState {
	id<MTLComputePipelineState> pso_embed    = nil;
	id<MTLComputePipelineState> pso_gemv     = nil;
	id<MTLComputePipelineState> pso_gemm     = nil;
	id<MTLComputePipelineState> pso_moe_gu   = nil;
	id<MTLComputePipelineState> pso_moe_down = nil;

	/* Matrix-core kernels: Metal 3.1 simdgroup_matrix and (optional) Metal 4 MPP */
	MatrixCorePsoSet mma;
	MatrixCorePsoSet mpp;
	bool             have_mpp = false;
};

struct Fp8PsoSpec {
	const char *name;
	id<MTLComputePipelineState> Fp8MetalState::*slot;
};

const Fp8PsoSpec kFp8PsoSpecs[] = {
	{"embed_lookup_fp8",             &Fp8MetalState::pso_embed},
	{"matmul_fp8_gemv",              &Fp8MetalState::pso_gemv},
	{"matmul_fp8_gemm",              &Fp8MetalState::pso_gemm},
	{"moe_gate_up_swiglu_fp8",       &Fp8MetalState::pso_moe_gu},
	{"moe_down_weighted_reduce_fp8", &Fp8MetalState::pso_moe_down},
};

void fp8_release_pipelines(void *raw)
{
	auto *st = static_cast<Fp8MetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kFp8PsoSpecs)
		release_pso(st->*(spec.slot));
	st->mma.release();
	st->mpp.release();
	st->have_mpp = false;
}

int fp8_init_pipelines(void *raw,
		       id<MTLDevice> device,
		       id<MTLLibrary> library,
		       id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<Fp8MetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	fp8_release_pipelines(st);
	for (const auto &spec : kFp8PsoSpecs) {
		st->*(spec.slot) = make_pso(device, library, spec.name);
		if (st->*(spec.slot) == nil) {
			fp8_release_pipelines(st);
			return -EINVAL;
		}
	}
	if (!make_matrix_core_set(device, library, "fp8", "mma", st->mma) ||
	    (metal4_library != nil &&
	     !make_matrix_core_set(device, metal4_library, "fp8", "mpp", st->mpp))) {
		fp8_release_pipelines(st);
		return -EINVAL;
	}
	st->have_mpp = (metal4_library != nil);
	return 0;
}

bool fp8_scale_plane_metrics(PlaneDtype dt,
			     PlaneLayout layout,
			     uint32_t row_bytes,
			     uint16_t tile_r,
			     uint16_t tile_k,
			     uint16_t tile_row_phase,
			     uint32_t K,
			     uint32_t R,
			     bool is_expert,
			     uint32_t &out_layout_code,
			     uint32_t &out_scale_row_elems,
			     uint64_t &out_min_bytes)
{
	out_layout_code     = 0u;
	out_scale_row_elems = 1u;
	out_min_bytes       = 0u;
	if (!plane_dtype_is_float(dt) || K == 0u || R == 0u)
		return false;
	const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(dt));
	if (elem == 0u)
		return false;

	switch (layout) {
	case PlaneLayout::InputVec:
		if (tile_row_phase != 0u)
			return false;
		out_layout_code     = 0u;
		out_scale_row_elems = 1u;
		out_min_bytes       = elem;
		return true;

	case PlaneLayout::OutputVec: {
		if (tile_row_phase != 0u || static_cast<uint64_t>(row_bytes) != elem)
			return false;
		uint64_t need = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R), elem, &need) || need == 0u)
			return false;
		out_layout_code     = 1u;
		out_scale_row_elems = 1u;
		out_min_bytes       = need;
		return true;
	}

	case PlaneLayout::Tiled2D: {
		if (tile_r == 0u || tile_k == 0u)
			return false;
		if (is_expert && tile_row_phase != 0u)
			return false;
		if (tile_row_phase >= tile_r)
			return false;
		const uint64_t tr = static_cast<uint64_t>(tile_r);
		const uint64_t tk = static_cast<uint64_t>(tile_k);
		const uint64_t sk = (static_cast<uint64_t>(K) / tk) +
				    ((static_cast<uint64_t>(K) % tk) != 0u ? 1u : 0u);
		uint64_t expected_rb = 0u;
		if (sk == 0u ||
		    __builtin_mul_overflow(sk, elem, &expected_rb) ||
		    expected_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
		    static_cast<uint64_t>(row_bytes) != expected_rb)
			return false;
		const uint64_t eff_rows = static_cast<uint64_t>(R) +
					  static_cast<uint64_t>(tile_row_phase);
		const uint64_t sr = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
		uint64_t need = 0u;
		if (sr == 0u || __builtin_mul_overflow(sr, expected_rb, &need) || need == 0u)
			return false;
		out_layout_code     = 2u;
		out_scale_row_elems = static_cast<uint32_t>(sk);
		out_min_bytes       = need;
		return true;
	}

	default:
		return false;
	}
}

int fp8_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.ggml_type != GgmlType::Unknown || wb.n_planes != 2u || wb.bits != 8u ||
	    K == 0u || R == 0u)
		return -EINVAL;

	const WeightPlane &p0 = wb.planes[0];
	if (p0.dtype != PlaneDtype::F8E4M3 || p0.layout != PlaneLayout::RowMajor ||
	    p0.tile_row_phase != 0u || p0.row_bytes != K)
		return -EINVAL;
	uint64_t min_w = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(R), static_cast<uint64_t>(K), &min_w) ||
	    min_w == 0u)
		return -EINVAL;
	if (p0.nbytes != 0u && static_cast<uint64_t>(p0.nbytes) < min_w)
		return -EINVAL;

	const WeightPlane &p1 = wb.planes[1];
	uint32_t layout_code = 0u, scale_row_elems = 0u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(p1.dtype, p1.layout, p1.row_bytes,
				     p1.tile_r, p1.tile_k, p1.tile_row_phase,
				     K, R, is_expert,
				     layout_code, scale_row_elems, min_s))
		return -EINVAL;
	if (p1.nbytes != 0u && static_cast<uint64_t>(p1.nbytes) < min_s)
		return -EINVAL;

	if (is_expert) {
		if (p0.expert_stride != 0u && p0.expert_stride < min_w)
			return -EINVAL;
		const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(p1.dtype));
		if (elem == 0u)
			return -EINVAL;
		/* expert_stride == 0 is valid for shared InputVec scales and un-derived metadata. */
		if (p1.expert_stride != 0u &&
		    (p1.expert_stride < min_s || (p1.expert_stride % elem) != 0u))
			return -EINVAL;
	}
	return 0;
}

bool fp8_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_embed == nil || st->pso_gemv == nil || st->pso_gemm == nil)
		return false;
	if (w.format != WeightFormat::Fp8Block2D || w.type != GgmlType::Unknown ||
	    w.n_planes != 2u || w.bits != 8u || w.K == 0u || w.R == 0u ||
	    w.bufs[0] == nil || w.bufs[1] == nil)
		return false;
	if (w.plane_dtypes[0] != PlaneDtype::F8E4M3 ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.tile_row_phase[0] != 0u ||
	    w.row_bytes[0] != w.K)
		return false;
	uint64_t min_w = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(w.R), static_cast<uint64_t>(w.K), &min_w) ||
	    min_w == 0u || static_cast<uint64_t>([w.bufs[0] length]) < min_w)
		return false;

	uint32_t layout_code = 0u, scale_row_elems = 0u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(w.plane_dtypes[1], w.plane_layouts[1], w.row_bytes[1],
				     w.tile_r[1], w.tile_k[1], w.tile_row_phase[1],
				     w.K, w.R, /*is_expert=*/false,
				     layout_code, scale_row_elems, min_s))
		return false;
	return static_cast<uint64_t>([w.bufs[1] length]) >= min_s;
}

bool fp8_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || st->pso_moe_down == nil)
		return false;
	if (w.format != WeightFormat::Fp8Block2D || w.type != GgmlType::Unknown ||
	    w.n_planes != 2u || w.bits != 8u || w.K == 0u || w.R == 0u)
		return false;
	if (w.plane_dtypes[0] != PlaneDtype::F8E4M3 ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.row_bytes[0] != w.K)
		return false;
	uint64_t min_w = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(w.R), static_cast<uint64_t>(w.K), &min_w) ||
	    min_w == 0u || w.expert_stride[0] < min_w)
		return false;

	uint32_t layout_code = 0u, scale_row_elems = 0u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(w.plane_dtypes[1], w.plane_layouts[1], w.row_bytes[1],
				     w.tile_r[1], w.tile_k[1], /*tile_row_phase=*/0u,
				     w.K, w.R, /*is_expert=*/true,
				     layout_code, scale_row_elems, min_s))
		return false;
	const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(w.plane_dtypes[1]));
	if (elem == 0u)
		return false;
	if (w.plane_layouts[1] == PlaneLayout::InputVec) {
		if (w.expert_stride[1] != 0u &&
		    (w.expert_stride[1] < min_s || (w.expert_stride[1] % elem) != 0u))
			return false;
	} else {
		if (w.expert_stride[1] < min_s || (w.expert_stride[1] % elem) != 0u)
			return false;
	}

	if (w.n_experts > 0u) {
		if (w.bufs[0] == nil || w.bufs[1] == nil)
			return false;
		uint64_t off_w = 0u, need_w = 0u, off_s = 0u, need_s = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(w.n_experts - 1u),
					   w.expert_stride[0], &off_w) ||
		    __builtin_add_overflow(off_w, min_w, &need_w) ||
		    static_cast<uint64_t>([w.bufs[0] length]) < need_w)
			return false;
		if (__builtin_mul_overflow(static_cast<uint64_t>(w.n_experts - 1u),
					   w.expert_stride[1], &off_s) ||
		    __builtin_add_overflow(off_s, min_s, &need_s) ||
		    static_cast<uint64_t>([w.bufs[1] length]) < need_s)
			return false;
	}
	return true;
}

int fp8_encode_embed(const void *raw,
		     id<MTLComputeCommandEncoder> enc,
		     const MetalWeight &emb,
		     const int32_t *token_ids_inline,
		     id<MTLBuffer> token_ids_buf,
		     id<MTLBuffer> out_buf,
		     uint32_t n_tokens,
		     uint32_t d_model)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil ||
	    n_tokens == 0u || d_model == 0u || d_model != emb.K ||
	    !fp8_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline &&
	    static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	uint32_t layout_code = 0u, scale_row_elems = 1u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(emb.plane_dtypes[1], emb.plane_layouts[1], emb.row_bytes[1],
				     emb.tile_r[1], emb.tile_k[1], emb.tile_row_phase[1],
				     emb.K, emb.R, /*is_expert=*/false,
				     layout_code, scale_row_elems, min_s))
		return -EINVAL;

	const bool is_tiled = (emb.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalFp8EmbedParams p{};
	p.d_model         = d_model;
	p.n_tokens        = n_tokens;
	p.vocab_size      = emb.R;
	p.scale_dtype     = static_cast<uint32_t>(emb.plane_dtypes[1]);
	p.scale_layout    = layout_code;
	p.tile_r          = is_tiled ? emb.tile_r[1] : 1u;
	p.tile_k          = is_tiled ? emb.tile_k[1] : 1u;
	p.scale_row_elems = scale_row_elems;
	p.tile_row_phase  = is_tiled ? emb.tile_row_phase[1] : 0u;

	[enc setComputePipelineState:st->pso_embed];
	[enc setBuffer:emb.bufs[0] offset:0 atIndex:0];
	[enc setBuffer:emb.bufs[1] offset:0 atIndex:1];
	if (token_ids_inline) {
		[enc setBytes:token_ids_inline
		       length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
		      atIndex:2];
	} else {
		[enc setBuffer:token_ids_buf offset:0 atIndex:2];
	}
	[enc setBuffer:out_buf offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];

	const uint32_t col_tgs = (d_model + 255u) / 256u;
	[enc dispatchThreadgroups:MTLSizeMake(col_tgs, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return 0;
}

int fp8_encode_matmul(const void *raw,
		      id<MTLComputeCommandEncoder> enc,
		      id<MTLBuffer> x,
		      size_t x_byte_offset,
		      uint32_t n_tokens,
		      const MetalWeight &w,
		      id<MTLBuffer> bias,
		      id<MTLBuffer> dummy_buf,
		      id<MTLBuffer> y,
		      MatmulPath matmul_path)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !fp8_supports_weight(raw, w))
		return -EINVAL;
	KernelClass cls = KernelClass::Scalar;
	const int src = select_dense_kernel_class(matmul_path, n_tokens, w.R,
						  /*min_mc_small_r=*/48u,
						  /*min_mc_large_r=*/16u,
						  st->have_mpp, cls);
	if (src != 0)
		return src;

	uint32_t layout_code = 0u, scale_row_elems = 1u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(w.plane_dtypes[1], w.plane_layouts[1], w.row_bytes[1],
				     w.tile_r[1], w.tile_k[1], w.tile_row_phase[1],
				     w.K, w.R, /*is_expert=*/false,
				     layout_code, scale_row_elems, min_s))
		return -EINVAL;

	const bool is_tiled = (w.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalFp8MatmulParams p{};
	p.K               = w.K;
	p.R               = w.R;
	p.n_tokens        = n_tokens;
	p.has_bias        = (bias != nil) ? 1u : 0u;
	p.scale_dtype     = static_cast<uint32_t>(w.plane_dtypes[1]);
	p.scale_layout    = layout_code;
	p.tile_r          = is_tiled ? w.tile_r[1] : 1u;
	p.tile_k          = is_tiled ? w.tile_k[1] : 1u;
	p.scale_row_elems = scale_row_elems;
	p.tile_row_phase  = is_tiled ? w.tile_row_phase[1] : 0u;

	const bool is_gemv = (n_tokens == 1u);
	id<MTLComputePipelineState> pso = nil;
	if (cls == KernelClass::Scalar)
		pso = is_gemv ? st->pso_gemv : st->pso_gemm;
	else
		pso = ((cls == KernelClass::Mpp) ? st->mpp : st->mma).matmul;
	if (pso == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:3];
	[enc setBuffer:y offset:0 atIndex:4];
	[enc setBytes:&p length:sizeof(p) atIndex:5];

	if (cls != KernelClass::Scalar) {
		dispatch_matrix_core(enc, cls, w.R, n_tokens);
		return 0;
	}
	const uint32_t row_tgs = (w.R + 3u) / 4u;
	const uint32_t tok_tgs = is_gemv ? 1u : ((n_tokens + 3u) / 4u);
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int fp8_encode_moe_gate_up(const void *raw,
			   id<MTLComputeCommandEncoder> enc,
			   id<MTLBuffer> x,
			   const MetalExpertWeight &gate_w,
			   const MetalExpertWeight &up_w,
			   bool fused_gate_up,
			   id<MTLBuffer> expert_ids,
			   id<MTLBuffer> moe_act,
			   uint32_t n_tokens,
			   uint32_t top_k,
			   uint32_t d_model,
			   uint32_t d_ff_exp,
			   uint32_t exp_start,
			   uint32_t exp_end)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || enc == nil || x == nil ||
	    expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!fp8_supports_expert_weight(raw, gate_w) || !fp8_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || gate_w.bufs[1] == nil ||
	    u_ref.bufs[0] == nil || u_ref.bufs[1] == nil)
		return -EINVAL;
	if (exp_start >= exp_end ||
	    (exp_end - exp_start) > gate_w.n_experts ||
	    (exp_end - exp_start) > u_ref.n_experts)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;

	uint32_t g_lcode = 0u, g_sre = 1u, u_lcode = 0u, u_sre = 1u;
	uint64_t g_mins = 0u, u_mins = 0u;
	if (!fp8_scale_plane_metrics(gate_w.plane_dtypes[1], gate_w.plane_layouts[1],
				     gate_w.row_bytes[1], gate_w.tile_r[1], gate_w.tile_k[1], 0u,
				     gate_w.K, gate_w.R, /*is_expert=*/true,
				     g_lcode, g_sre, g_mins) ||
	    !fp8_scale_plane_metrics(u_ref.plane_dtypes[1], u_ref.plane_layouts[1],
				     u_ref.row_bytes[1], u_ref.tile_r[1], u_ref.tile_k[1], 0u,
				     u_ref.K, u_ref.R, /*is_expert=*/true,
				     u_lcode, u_sre, u_mins))
		return -EINVAL;

	const bool g_tiled = (gate_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	const bool u_tiled = (u_ref.plane_layouts[1] == PlaneLayout::Tiled2D);

	MetalFp8MoeParams gp{};
	gp.K                 = d_model;
	gp.R                 = d_ff_exp;
	gp.n_tokens          = n_tokens;
	gp.top_k             = top_k;
	gp.exp_start         = exp_start;
	gp.exp_end           = exp_end;
	gp.fused_gate_up     = fused_gate_up ? 1u : 0u;
	gp.pad0              = 0u;
	gp.g_scale_dtype     = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.g_scale_layout    = g_lcode;
	gp.g_tile_r          = g_tiled ? gate_w.tile_r[1] : 1u;
	gp.g_tile_k          = g_tiled ? gate_w.tile_k[1] : 1u;
	gp.g_scale_row_elems = g_sre;
	gp.u_scale_dtype     = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.u_scale_layout    = u_lcode;
	gp.u_tile_r          = u_tiled ? u_ref.tile_r[1] : 1u;
	gp.u_tile_k          = u_tiled ? u_ref.tile_k[1] : 1u;
	gp.u_scale_row_elems = u_sre;
	gp.g_w_stride        = gate_w.expert_stride[0];
	gp.g_s_stride        = gate_w.expert_stride[1];
	gp.u_w_stride        = u_ref.expert_stride[0];
	gp.u_s_stride        = u_ref.expert_stride[1];

	[enc setComputePipelineState:st->pso_moe_gu];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:4];
	[enc setBuffer:expert_ids offset:0 atIndex:5];
	[enc setBuffer:moe_act offset:0 atIndex:6];
	[enc setBytes:&gp length:sizeof(gp) atIndex:7];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int fp8_encode_moe_down(const void *raw,
			id<MTLComputeCommandEncoder> enc,
			id<MTLBuffer> moe_act,
			const MetalExpertWeight &down_w,
			id<MTLBuffer> expert_ids,
			id<MTLBuffer> expert_weights,
			id<MTLBuffer> out_buf,
			uint32_t n_tokens,
			uint32_t top_k,
			uint32_t d_ff_exp,
			uint32_t d_model,
			uint32_t exp_start,
			uint32_t exp_end)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_moe_down == nil || enc == nil || moe_act == nil ||
	    expert_ids == nil || expert_weights == nil || out_buf == nil ||
	    n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	if (!fp8_supports_expert_weight(raw, down_w) ||
	    down_w.bufs[0] == nil || down_w.bufs[1] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	uint32_t lcode = 0u, sre = 1u;
	uint64_t mins = 0u;
	if (!fp8_scale_plane_metrics(down_w.plane_dtypes[1], down_w.plane_layouts[1],
				     down_w.row_bytes[1], down_w.tile_r[1], down_w.tile_k[1], 0u,
				     down_w.K, down_w.R, /*is_expert=*/true,
				     lcode, sre, mins))
		return -EINVAL;

	const bool is_tiled = (down_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalFp8MoeParams dp{};
	dp.K                 = d_ff_exp;
	dp.R                 = d_model;
	dp.n_tokens          = n_tokens;
	dp.top_k             = top_k;
	dp.exp_start         = exp_start;
	dp.exp_end           = exp_end;
	dp.fused_gate_up     = 0u;
	dp.pad0              = 0u;
	dp.g_scale_dtype     = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	dp.g_scale_layout    = lcode;
	dp.g_tile_r          = is_tiled ? down_w.tile_r[1] : 1u;
	dp.g_tile_k          = is_tiled ? down_w.tile_k[1] : 1u;
	dp.g_scale_row_elems = sre;
	dp.g_w_stride        = down_w.expert_stride[0];
	dp.g_s_stride        = down_w.expert_stride[1];

	[enc setComputePipelineState:st->pso_moe_down];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:expert_ids offset:0 atIndex:3];
	[enc setBuffer:expert_weights offset:0 atIndex:4];
	[enc setBuffer:out_buf offset:0 atIndex:5];
	[enc setBytes:&dp length:sizeof(dp) atIndex:6];

	const uint32_t row_tgs = (d_model + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int fp8_encode_moe_grouped_gate_up(const void *raw,
				   id<MTLComputeCommandEncoder> enc,
				   id<MTLBuffer> sorted_x,
				   const MetalExpertWeight &gate_w,
				   const MetalExpertWeight &up_w,
				   bool fused_gate_up,
				   id<MTLBuffer> tile_map,
				   id<MTLBuffer> indirect_args,
				   id<MTLBuffer> sorted_act,
				   uint32_t d_model,
				   uint32_t d_ff_exp,
				   MatmulPath matmul_path,
				   uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!fp8_supports_expert_weight(raw, gate_w) || !fp8_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || gate_w.bufs[1] == nil ||
	    u_ref.bufs[0] == nil || u_ref.bufs[1] == nil)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
		? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
		: (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	const MatrixCorePsoSet &set = (cls == KernelClass::Mpp) ? st->mpp : st->mma;
	if (cls == KernelClass::Scalar || set.gate_up == nil)
		return -ENOTSUP;

	uint32_t g_lcode = 0u, g_sre = 1u, u_lcode = 0u, u_sre = 1u;
	uint64_t g_mins = 0u, u_mins = 0u;
	if (!fp8_scale_plane_metrics(gate_w.plane_dtypes[1], gate_w.plane_layouts[1],
				     gate_w.row_bytes[1], gate_w.tile_r[1], gate_w.tile_k[1], 0u,
				     gate_w.K, gate_w.R, /*is_expert=*/true,
				     g_lcode, g_sre, g_mins) ||
	    !fp8_scale_plane_metrics(u_ref.plane_dtypes[1], u_ref.plane_layouts[1],
				     u_ref.row_bytes[1], u_ref.tile_r[1], u_ref.tile_k[1], 0u,
				     u_ref.K, u_ref.R, /*is_expert=*/true,
				     u_lcode, u_sre, u_mins))
		return -EINVAL;

	const bool g_tiled = (gate_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	const bool u_tiled = (u_ref.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalMoeGroupedFp8Params gp{};
	gp.K                 = d_model;
	gp.R                 = d_ff_exp;
	gp.fused_gate_up     = fused_gate_up ? 1u : 0u;
	gp.g_scale_dtype     = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.g_scale_layout    = g_lcode;
	gp.g_tile_r          = g_tiled ? gate_w.tile_r[1] : 1u;
	gp.g_tile_k          = g_tiled ? gate_w.tile_k[1] : 1u;
	gp.g_scale_row_elems = g_sre;
	gp.u_scale_dtype     = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.u_scale_layout    = u_lcode;
	gp.u_tile_r          = u_tiled ? u_ref.tile_r[1] : 1u;
	gp.u_tile_k          = u_tiled ? u_ref.tile_k[1] : 1u;
	gp.u_scale_row_elems = u_sre;
	gp.g_w_stride        = gate_w.expert_stride[0];
	gp.g_s_stride        = gate_w.expert_stride[1];
	gp.u_w_stride        = u_ref.expert_stride[0];
	gp.u_s_stride        = u_ref.expert_stride[1];

	[enc setComputePipelineState:set.gate_up];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:4];
	[enc setBuffer:tile_map offset:0 atIndex:5];
	[enc setBuffer:sorted_act offset:0 atIndex:6];
	[enc setBytes:&gp length:sizeof(gp) atIndex:7];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int fp8_encode_moe_grouped_down(const void *raw,
				id<MTLComputeCommandEncoder> enc,
				id<MTLBuffer> sorted_act,
				const MetalExpertWeight &down_w,
				id<MTLBuffer> tile_map,
				id<MTLBuffer> indirect_args,
				id<MTLBuffer> sorted_out,
				uint32_t d_ff_exp,
				uint32_t d_model,
				MatmulPath matmul_path,
				uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!fp8_supports_expert_weight(raw, down_w) ||
	    down_w.bufs[0] == nil || down_w.bufs[1] == nil)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	const MatrixCorePsoSet &set = (cls == KernelClass::Mpp) ? st->mpp : st->mma;
	if (cls == KernelClass::Scalar || set.down == nil)
		return -ENOTSUP;

	uint32_t lcode = 0u, sre = 1u;
	uint64_t mins = 0u;
	if (!fp8_scale_plane_metrics(down_w.plane_dtypes[1], down_w.plane_layouts[1],
				     down_w.row_bytes[1], down_w.tile_r[1], down_w.tile_k[1], 0u,
				     down_w.K, down_w.R, /*is_expert=*/true,
				     lcode, sre, mins))
		return -EINVAL;

	const bool is_tiled = (down_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalMoeGroupedFp8Params gp{};
	gp.K                 = d_ff_exp;
	gp.R                 = d_model;
	gp.fused_gate_up     = 0u;
	gp.g_scale_dtype     = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	gp.g_scale_layout    = lcode;
	gp.g_tile_r          = is_tiled ? down_w.tile_r[1] : 1u;
	gp.g_tile_k          = is_tiled ? down_w.tile_k[1] : 1u;
	gp.g_scale_row_elems = sre;
	gp.g_w_stride        = down_w.expert_stride[0];
	gp.g_s_stride        = down_w.expert_stride[1];

	[enc setComputePipelineState:set.down];
	[enc setBuffer:sorted_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:tile_map offset:0 atIndex:3];
	[enc setBuffer:sorted_out offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, down));
	return 0;
}

const MetalQuantOps kFp8MetalOps = {
	WeightFormat::Fp8Block2D,
	"fp8_block2d",
	&fp8_init_pipelines,
	&fp8_release_pipelines,
	&fp8_validate_bundle,
	&fp8_supports_weight,
	&fp8_supports_expert_weight,
	&fp8_encode_embed,
	&fp8_encode_matmul,
	&fp8_encode_moe_gate_up,
	&fp8_encode_moe_down,
	&fp8_encode_moe_grouped_gate_up,
	&fp8_encode_moe_grouped_down,
};

} /* namespace */

MetalQuantRegistry::MetalQuantRegistry()
{
	auto gs = std::make_unique<GgmlMetalState>();
	auto ms = std::make_unique<MlxMetalState>();
	auto fs = std::make_unique<Fp8MetalState>();
	std::unique_ptr<void, void (*)(void *)> es(exl3_metal_state_create(), &exl3_metal_state_destroy);
	std::unique_ptr<void, void (*)(void *)> f4(metal_fp4_state_create(), &metal_fp4_state_destroy);
	std::unique_ptr<void, void (*)(void *)> fq(metal_fitq_state_create(), &metal_fitq_state_destroy);
	ggml_state_ = gs.release();
	mlx_state_  = ms.release();
	fp8_state_  = fs.release();
	exl3_state_ = es.release();
	fp4_state_  = f4.release();
	fitq_state_ = fq.release();
	entries_[count_++] = Entry{kGgmlMetalOps, ggml_state_};
	entries_[count_++] = Entry{kMlxMetalOps,  mlx_state_};
	entries_[count_++] = Entry{kFp8MetalOps,  fp8_state_};
	entries_[count_++] = Entry{exl3_metal_ops(), exl3_state_};
	entries_[count_++] = Entry{metal_fp4_quant_ops(), fp4_state_};
	entries_[count_++] = Entry{metal_fitq_quant_ops(), fitq_state_};
}

MetalQuantRegistry::~MetalQuantRegistry()
{
	@autoreleasepool {
		release_pipelines();
	}
	delete static_cast<GgmlMetalState *>(ggml_state_);
	delete static_cast<MlxMetalState *>(mlx_state_);
	delete static_cast<Fp8MetalState *>(fp8_state_);
	exl3_metal_state_destroy(exl3_state_);
	metal_fp4_state_destroy(fp4_state_);
	metal_fitq_state_destroy(fitq_state_);
	ggml_state_ = nullptr;
	mlx_state_  = nullptr;
	fp8_state_  = nullptr;
	exl3_state_ = nullptr;
	fp4_state_  = nullptr;
	fitq_state_ = nullptr;
}

int MetalQuantRegistry::register_ops(const MetalQuantOps &ops, void *state)
{
	if (ops.format == WeightFormat::Unknown || !ops.name ||
	    !ops.init_pipelines || !ops.release_pipelines || !ops.validate_bundle ||
	    !ops.supports_weight || !ops.supports_expert_weight ||
	    !ops.encode_embed || !ops.encode_matmul ||
	    !ops.encode_moe_gate_up || !ops.encode_moe_down)
		return -EINVAL;
	if (find_entry(ops.format) != nullptr)
		return -EEXIST;
	if (count_ >= kMaxEntries)
		return -ENOSPC;
	entries_[count_++] = Entry{ops, state};
	return 0;
}

int MetalQuantRegistry::init_pipelines(id<MTLDevice> device,
				       id<MTLLibrary> library,
				       id<MTLLibrary> metal4_library)
{
	int rc = 0;
	@autoreleasepool {
		release_pipelines();
		for (uint32_t i = 0u; i < count_; i++) {
			rc = entries_[i].ops.init_pipelines(entries_[i].state, device, library,
							    metal4_library);
			if (rc != 0) {
				release_pipelines();
				break;
			}
		}
		metal4_mpp_ = (rc == 0 && metal4_library != nil);
	}
	return rc;
}

void MetalQuantRegistry::release_pipelines()
{
	metal4_mpp_ = false;
	for (uint32_t i = 0u; i < count_; i++) {
		if (entries_[i].ops.release_pipelines)
			entries_[i].ops.release_pipelines(entries_[i].state);
	}
}

const MetalQuantRegistry::Entry *MetalQuantRegistry::find_entry(WeightFormat fmt) const
{
	for (uint32_t i = 0u; i < count_; i++) {
		if (entries_[i].ops.format == fmt)
			return &entries_[i];
	}
	return nullptr;
}

const MetalQuantOps *MetalQuantRegistry::find_ops(WeightFormat fmt) const
{
	const Entry *e = find_entry(fmt);
	return e ? &e->ops : nullptr;
}

int MetalQuantRegistry::validate_bundle(const WeightBundle &wb,
					uint32_t K,
					uint32_t R,
					bool is_expert) const
{
	const Entry *e = find_entry(wb.format);
	if (!e || !e->ops.validate_bundle)
		return -ENOTSUP;
	return e->ops.validate_bundle(wb, K, R, is_expert);
}

bool MetalQuantRegistry::supports_weight(const MetalWeight &w) const
{
	const Entry *e = find_entry(w.format);
	return e && e->ops.supports_weight && e->ops.supports_weight(e->state, w);
}

bool MetalQuantRegistry::supports_expert_weight(const MetalExpertWeight &w) const
{
	const Entry *e = find_entry(w.format);
	return e && e->ops.supports_expert_weight && e->ops.supports_expert_weight(e->state, w);
}

bool MetalQuantRegistry::supports_grouped_moe(WeightFormat fmt) const
{
	const Entry *e = find_entry(fmt);
	return e && e->ops.encode_moe_grouped_gate_up && e->ops.encode_moe_grouped_down;
}

bool MetalQuantRegistry::supports_grouped_moe_layer(const MetalExpertWeight &gate_w,
						    const MetalExpertWeight &up_w,
						    bool fused_gate_up,
						    const MetalExpertWeight &down_w,
						    uint32_t max_sorted_rows) const
{
	if (gate_w.format != down_w.format || (!fused_gate_up && gate_w.format != up_w.format))
		return false;
	const Entry *e = find_entry(gate_w.format);
	if (!e || !e->ops.encode_moe_grouped_gate_up || !e->ops.encode_moe_grouped_down)
		return false;
	if (!e->ops.supports_grouped_moe_layer)
		return true;
	return e->ops.supports_grouped_moe_layer(e->state, gate_w, up_w, fused_gate_up,
						 down_w, max_sorted_rows);
}

uint32_t MetalQuantRegistry::max_grouped_moe_rows(const MetalExpertWeight &gate_w,
						  const MetalExpertWeight &up_w,
						  bool fused_gate_up,
						  const MetalExpertWeight &down_w,
						  uint32_t d_model,
						  uint32_t d_ff_exp) const
{
	if (!supports_grouped_moe_layer(gate_w, up_w, fused_gate_up, down_w))
		return 0u;
	const Entry *e = find_entry(gate_w.format);
	if (!e->ops.max_grouped_moe_rows)
		return 0u;
	return e->ops.max_grouped_moe_rows(e->state, gate_w, up_w, fused_gate_up, down_w, d_model, d_ff_exp);
}

bool MetalQuantRegistry::supports_grouped_moe_situ(WeightFormat fmt) const
{
	const Entry *e = find_entry(fmt);
	return e && e->ops.encode_moe_grouped_gate_up_situ && e->ops.encode_moe_grouped_down;
}

int MetalQuantRegistry::encode_embed(id<MTLComputeCommandEncoder> enc,
				     const MetalWeight &emb,
				     const int32_t *token_ids_inline,
				     id<MTLBuffer> token_ids_buf,
				     id<MTLBuffer> out_buf,
				     uint32_t n_tokens,
				     uint32_t d_model) const
{
	const Entry *e = find_entry(emb.format);
	if (!e || !e->ops.encode_embed)
		return -ENOTSUP;
	return e->ops.encode_embed(e->state, enc, emb, token_ids_inline, token_ids_buf,
				   out_buf, n_tokens, d_model);
}

int MetalQuantRegistry::encode_matmul(id<MTLComputeCommandEncoder> enc,
				      id<MTLBuffer> x,
				      size_t x_byte_offset,
				      uint32_t n_tokens,
				      const MetalWeight &w,
				      id<MTLBuffer> bias,
				      id<MTLBuffer> dummy_buf,
				      id<MTLBuffer> y,
				      MatmulPath matmul_path) const
{
	const Entry *e = find_entry(w.format);
	if (!e || !e->ops.encode_matmul)
		return -ENOTSUP;
	return e->ops.encode_matmul(e->state, enc, x, x_byte_offset, n_tokens, w,
				    bias, dummy_buf, y, matmul_path);
}

int MetalQuantRegistry::encode_moe_gate_up(id<MTLComputeCommandEncoder> enc,
					   id<MTLBuffer> x,
					   const MetalExpertWeight &gate_w,
					   const MetalExpertWeight &up_w,
					   bool fused_gate_up,
					   id<MTLBuffer> expert_ids,
					   id<MTLBuffer> moe_act,
					   uint32_t n_tokens,
					   uint32_t top_k,
					   uint32_t d_model,
					   uint32_t d_ff_exp,
					   uint32_t exp_start,
					   uint32_t exp_end) const
{
	if (!fused_gate_up && gate_w.format != up_w.format)
		return -ENOTSUP;
	const Entry *e = find_entry(gate_w.format);
	if (!e || !e->ops.encode_moe_gate_up)
		return -ENOTSUP;
	return e->ops.encode_moe_gate_up(e->state, enc, x, gate_w, up_w, fused_gate_up,
					 expert_ids, moe_act, n_tokens, top_k,
					 d_model, d_ff_exp, exp_start, exp_end);
}

int MetalQuantRegistry::encode_moe_down(id<MTLComputeCommandEncoder> enc,
					id<MTLBuffer> moe_act,
					const MetalExpertWeight &down_w,
					id<MTLBuffer> expert_ids,
					id<MTLBuffer> expert_weights,
					id<MTLBuffer> out_buf,
					uint32_t n_tokens,
					uint32_t top_k,
					uint32_t d_ff_exp,
					uint32_t d_model,
					uint32_t exp_start,
					uint32_t exp_end) const
{
	const Entry *e = find_entry(down_w.format);
	if (!e || !e->ops.encode_moe_down)
		return -ENOTSUP;
	return e->ops.encode_moe_down(e->state, enc, moe_act, down_w, expert_ids,
				      expert_weights, out_buf, n_tokens, top_k,
				      d_ff_exp, d_model, exp_start, exp_end);
}

int MetalQuantRegistry::encode_moe_gate_up_situ(id<MTLComputeCommandEncoder> enc,
						id<MTLBuffer> x,
						const MetalExpertWeight &gate_up_w,
						id<MTLBuffer> gate_up_scale,
						id<MTLBuffer> expert_ids,
						id<MTLBuffer> moe_act,
						uint32_t n_tokens,
						uint32_t top_k,
						uint32_t d_model,
						uint32_t d_ff_exp,
						uint32_t exp_start,
						uint32_t exp_end,
						float beta,
						float linear_beta) const
{
	const Entry *e = find_entry(gate_up_w.format);
	if (!e || !e->ops.encode_moe_gate_up_situ)
		return -ENOTSUP;
	return e->ops.encode_moe_gate_up_situ(e->state, enc, x, gate_up_w, gate_up_scale,
					      expert_ids, moe_act, n_tokens, top_k, d_model,
					      d_ff_exp, exp_start, exp_end, beta, linear_beta);
}

int MetalQuantRegistry::encode_moe_grouped_gate_up(id<MTLComputeCommandEncoder> enc,
						   id<MTLBuffer> sorted_x,
						   const MetalExpertWeight &gate_w,
						   const MetalExpertWeight &up_w,
						   bool fused_gate_up,
						   id<MTLBuffer> tile_map,
						   id<MTLBuffer> indirect_args,
						   id<MTLBuffer> sorted_act,
						   uint32_t d_model,
						   uint32_t d_ff_exp,
						   MatmulPath matmul_path,
						   uint32_t max_sorted_rows) const
{
	if (!fused_gate_up && gate_w.format != up_w.format)
		return -ENOTSUP;
	const Entry *e = find_entry(gate_w.format);
	if (!e || !e->ops.encode_moe_grouped_gate_up)
		return -ENOTSUP;
	return e->ops.encode_moe_grouped_gate_up(e->state, enc, sorted_x, gate_w, up_w,
						 fused_gate_up, tile_map, indirect_args,
						 sorted_act, d_model, d_ff_exp, matmul_path,
						 max_sorted_rows);
}

int MetalQuantRegistry::encode_moe_grouped_gate_up_situ(id<MTLComputeCommandEncoder> enc,
							id<MTLBuffer> sorted_x,
							const MetalExpertWeight &gate_up_w,
							id<MTLBuffer> gate_up_scale,
							id<MTLBuffer> tile_map,
							id<MTLBuffer> indirect_args,
							id<MTLBuffer> sorted_act,
							uint32_t d_model,
							uint32_t d_ff_exp,
							uint32_t exp_start,
							float beta,
							float linear_beta,
							MatmulPath matmul_path) const
{
	const Entry *e = find_entry(gate_up_w.format);
	if (!e || !e->ops.encode_moe_grouped_gate_up_situ)
		return -ENOTSUP;
	return e->ops.encode_moe_grouped_gate_up_situ(e->state, enc, sorted_x, gate_up_w,
						      gate_up_scale, tile_map, indirect_args,
						      sorted_act, d_model, d_ff_exp, exp_start,
						      beta, linear_beta, matmul_path);
}

int MetalQuantRegistry::encode_moe_grouped_down(id<MTLComputeCommandEncoder> enc,
						id<MTLBuffer> sorted_act,
						const MetalExpertWeight &down_w,
						id<MTLBuffer> tile_map,
						id<MTLBuffer> indirect_args,
						id<MTLBuffer> sorted_out,
						uint32_t d_ff_exp,
						uint32_t d_model,
						MatmulPath matmul_path,
						uint32_t max_sorted_rows) const
{
	const Entry *e = find_entry(down_w.format);
	if (!e || !e->ops.encode_moe_grouped_down)
		return -ENOTSUP;
	return e->ops.encode_moe_grouped_down(e->state, enc, sorted_act, down_w, tile_map,
					      indirect_args, sorted_out, d_ff_exp, d_model,
					      matmul_path, max_sorted_rows);
}

} /* namespace cinder */
