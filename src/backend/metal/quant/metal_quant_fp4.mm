/*
 * Cinder: engine/metal_quant_fp4.mm
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::Fp4 (zero-copy 2-4 plane
 * ModelOpt/HF NVFP4 block-16 and OCP MXFP4 block-32), registered by
 * MetalQuantRegistry (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_fp4.h"
#include "shared/metal_params.h"
#include "base/log.h"
#include "quant/quant_fp4.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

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
		CINDER_LOG_ERROR("metal", "kernel function '%s' not found", fn_name);
		return nil;
	}
	NSError *err = nil;
	id<MTLComputePipelineState> pso =
		[device newComputePipelineStateWithFunction:fn error:&err];
	[fn release];
	if (pso == nil) {
		const char *desc = err != nil ? [[err localizedDescription] UTF8String]
					      : "unknown error";
		CINDER_LOG_ERROR("metal", "PSO '%s' failed: %s", fn_name, desc);
	}
	return pso;
}

enum class KernelClass {
	Scalar, /* GEMV / 4-token tiled scalar GEMM */
	Mma,    /* Metal 3.1 simdgroup_matrix kernels, 32-token tiles */
	Mpp,    /* Metal 4 MetalPerformancePrimitives matmul2d kernels, 64-token tiles */
};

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

int select_dense_kernel_class(MatmulPath path,
			      uint32_t n_tokens,
			      uint32_t R,
			      bool have_mpp,
			      KernelClass &out)
{
	if (path != MatmulPath::Auto)
		return select_kernel_class(path, n_tokens, have_mpp, out);
	const uint32_t col_tiles = (R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
	const uint32_t min_mc_m  = (col_tiles >= 128u) ? 16u : 48u;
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
	out = (n_tokens > METAL_MATMUL_BM_MPP && mpp_tgs >= 256u)
		      ? KernelClass::Mpp
		      : KernelClass::Mma;
	return 0;
}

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

void dispatch_grouped(id<MTLComputeCommandEncoder> enc,
		      id<MTLBuffer> indirect_args,
		      size_t offset)
{
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
				indirectBufferOffset:static_cast<NSUInteger>(offset)
			       threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

struct Fp4MetalState {
	id<MTLComputePipelineState> pso_embed = nil;
	id<MTLComputePipelineState> pso_gemv                 = nil;
	id<MTLComputePipelineState> pso_gemm                 = nil;
	id<MTLComputePipelineState> pso_matmul_blocks        = nil;
	id<MTLComputePipelineState> pso_moe_gu               = nil;
	id<MTLComputePipelineState> pso_moe_down             = nil;
	id<MTLComputePipelineState> pso_mma                  = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mma   = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mma = nil;
	id<MTLComputePipelineState> pso_mpp                  = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mpp   = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mpp = nil;
	id<MTLBuffer>               dummy_one_buf            = nil;
	bool                        have_mpp                 = false;
};

struct Fp4PsoSpec {
	const char *name;
	bool        metal4;
	uint32_t min_threads;
	id<MTLComputePipelineState> Fp4MetalState::*slot;
};

const Fp4PsoSpec kFp4PsoSpecs[] = {
	{"embed_lookup_fp4", false, 256u, &Fp4MetalState::pso_embed},
	{"matmul_fp4_gemv", false, METAL_MATMUL_THREADS, &Fp4MetalState::pso_gemv},
	{"matmul_fp4_gemm", false, METAL_MATMUL_THREADS, &Fp4MetalState::pso_gemm},
	{"matmul_fp4_blocks", false, METAL_MATMUL_THREADS, &Fp4MetalState::pso_matmul_blocks},
	{"moe_gate_up_swiglu_fp4", false, METAL_MATMUL_THREADS, &Fp4MetalState::pso_moe_gu},
	{"moe_down_weighted_reduce_fp4", false, METAL_MATMUL_THREADS, &Fp4MetalState::pso_moe_down},
	{"matmul_fp4_mma", false, METAL_MATMUL_THREADS, &Fp4MetalState::pso_mma},
	{"moe_grouped_gate_up_swiglu_fp4_mma", false, METAL_MATMUL_THREADS,
         &Fp4MetalState::pso_moe_grouped_gu_mma},
	{"moe_grouped_down_fp4_mma", false, METAL_MATMUL_THREADS,
         &Fp4MetalState::pso_moe_grouped_down_mma},
	{"matmul_fp4_mpp", true, METAL_MATMUL_THREADS, &Fp4MetalState::pso_mpp},
	{"moe_grouped_gate_up_swiglu_fp4_mpp", true, METAL_MATMUL_THREADS,
         &Fp4MetalState::pso_moe_grouped_gu_mpp},
	{"moe_grouped_down_fp4_mpp", true, METAL_MATMUL_THREADS,
         &Fp4MetalState::pso_moe_grouped_down_mpp},
};

void fp4_mtl_release_pipelines(void *raw)
{
	auto *st = static_cast<Fp4MetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kFp4PsoSpecs)
		release_pso(st->*(spec.slot));
	if (st->dummy_one_buf != nil) {
		[st->dummy_one_buf release];
		st->dummy_one_buf = nil;
	}
	st->have_mpp = false;
}

int fp4_mtl_init_pipelines(void *raw,
			   id<MTLDevice> device,
			   id<MTLLibrary> library,
			   id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<Fp4MetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	fp4_mtl_release_pipelines(st);

	for (const auto &spec : kFp4PsoSpecs) {
		if (spec.metal4 && metal4_library == nil)
			continue;
		id<MTLComputePipelineState> pso =
			make_pso(device, spec.metal4 ? metal4_library : library, spec.name);
		if (pso == nil) {
			fp4_mtl_release_pipelines(st);
			return -EIO;
		}
		if ([pso maxTotalThreadsPerThreadgroup] < spec.min_threads) {
			std::fprintf(
				stderr,
				"MetalQuantRegistry: PSO '%s' supports only %lu threads per "
				"threadgroup (need %u)\n",
				spec.name,
				static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup]),
				static_cast<unsigned>(spec.min_threads));
			release_pso(pso);
			fp4_mtl_release_pipelines(st);
			return -EIO;
		}
		st->*(spec.slot) = pso;
	}

	const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
	st->dummy_one_buf = [device newBufferWithBytes:ones
						length:sizeof(ones)
					       options:MTLResourceStorageModeShared];
	if (st->dummy_one_buf == nil) {
		fp4_mtl_release_pipelines(st);
		return -ENOMEM;
	}
	st->have_mpp = (metal4_library != nil);
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Geometry & weight checks                                                   */
/* -------------------------------------------------------------------------- */

struct Fp4Geom {
	uint32_t K            = 0u;
	uint32_t R            = 0u;
	uint32_t gs           = 0u;
	uint32_t w_rb         = 0u;
	uint32_t s_rb         = 0u;
	uint32_t global_plane = kMaxWeightPlanes;
	uint32_t input_plane  = kMaxWeightPlanes;
	bool     is_mxfp4     = false;
	bool     has_global   = false;
	bool     has_input    = false;
	uint64_t w_bytes      = 0u; /* per matrix / expert */
	uint64_t s_bytes      = 0u;
};

template <typename W>
bool fp4_mtl_geom(const W &w, Fp4Geom &g)
{
	if (w.format != WeightFormat::Fp4 || w.type != GgmlType::Unknown ||
	    w.bits != 4u || w.K == 0u || w.R == 0u)
		return false;
	if ((w.format_flags & ~kFp4KnownFlagsMask) != 0u)
		return false;

	const bool is_mxfp4   = fp4_is_mxfp4(w.format_flags);
	const bool has_global = fp4_has_global_scale(w.format_flags);
	const bool has_input  = fp4_has_input_scale(w.format_flags);
	if (is_mxfp4 && (has_global || has_input))
		return false;

	const uint32_t gs = fp4_expected_group_size(w.format_flags);
	if (w.group_size != gs || w.n_planes != fp4_expected_n_planes(w.format_flags) ||
	    (w.K % gs) != 0u)
		return false;

	const uint32_t w_rb = w.K / 2u;
	const uint32_t s_rb = w.K / gs;
	uint64_t w_bytes = 0u, s_bytes = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(w.R), static_cast<uint64_t>(w_rb), &w_bytes) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(w.R), static_cast<uint64_t>(s_rb), &s_bytes) ||
	    w_bytes == 0u || s_bytes == 0u)
		return false;

	if (w.plane_dtypes[0] != PlaneDtype::U8 || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.row_bytes[0] != w_rb)
		return false;

	const PlaneDtype expected_s_dt = is_mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3;
	if (w.plane_dtypes[1] != expected_s_dt || w.plane_layouts[1] != PlaneLayout::Tiled2D ||
	    w.tile_r[1] != 1u || w.tile_k[1] != static_cast<uint16_t>(gs) ||
	    w.row_bytes[1] != s_rb)
		return false;

	const uint32_t gp = fp4_global_scale_plane(w.format_flags);
	const uint32_t ip = fp4_input_scale_plane(w.format_flags);
	auto scalar_plane_ok = [&](uint32_t p) -> bool {
		if (p >= w.n_planes)
			return false;
		if (w.plane_dtypes[p] != PlaneDtype::F32)
			return false;
		return w.plane_layouts[p] == PlaneLayout::InputVec ||
		       w.plane_layouts[p] == PlaneLayout::OpaqueBlob;
	};
	if (has_global && !scalar_plane_ok(gp))
		return false;
	if (has_input && !scalar_plane_ok(ip))
		return false;

	if constexpr (std::is_same_v<W, MetalWeight>) {
		for (uint32_t p = 0u; p < w.n_planes; p++) {
			if (w.tile_row_phase[p] != 0u)
				return false;
		}
	}

	g.K            = w.K;
	g.R            = w.R;
	g.gs           = gs;
	g.w_rb         = w_rb;
	g.s_rb         = s_rb;
	g.global_plane = gp;
	g.input_plane  = ip;
	g.is_mxfp4     = is_mxfp4;
	g.has_global   = has_global;
	g.has_input    = has_input;
	g.w_bytes      = w_bytes;
	g.s_bytes      = s_bytes;
	return true;
}

int fp4_mtl_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	return fp4_validate_bundle(wb, K, R, is_expert, /*expected_experts=*/0u);
}

bool fp4_mtl_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || st->pso_embed == nil || st->pso_gemv == nil || st->pso_gemm == nil ||
	    st->pso_mma == nil || st->dummy_one_buf == nil)
		return false;
	Fp4Geom g;
	if (!fp4_mtl_geom(w, g))
		return false;
	for (uint32_t p = 0u; p < w.n_planes; p++) {
		if (w.bufs[p] == nil)
			return false;
	}
	if (static_cast<uint64_t>([w.bufs[0] length]) < g.w_bytes ||
	    static_cast<uint64_t>([w.bufs[1] length]) < g.s_bytes)
		return false;
	if (g.has_global && static_cast<uint64_t>([w.bufs[g.global_plane] length]) < sizeof(float))
		return false;
	if (g.has_input && static_cast<uint64_t>([w.bufs[g.input_plane] length]) < sizeof(float))
		return false;
	return true;
}

bool fp4_mtl_expert_span_ok(uint32_t n_experts, uint64_t stride, uint64_t per, uint64_t length)
{
	uint64_t off = 0u, need = 0u;
	return !__builtin_mul_overflow(static_cast<uint64_t>(n_experts - 1u), stride, &off) &&
	       !__builtin_add_overflow(off, per, &need) && need <= length;
}

bool fp4_mtl_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || st->pso_moe_down == nil ||
	    st->pso_moe_grouped_gu_mma == nil || st->pso_moe_grouped_down_mma == nil ||
	    st->dummy_one_buf == nil)
		return false;
	Fp4Geom g;
	if (!fp4_mtl_geom(w, g))
		return false;

	if (w.expert_stride[0] < g.w_bytes || w.expert_stride[1] < g.s_bytes)
		return false;
	if (g.has_global &&
	    w.expert_stride[g.global_plane] != 0u &&
	    w.expert_stride[g.global_plane] != sizeof(float))
		return false;
	if (g.has_input &&
	    w.expert_stride[g.input_plane] != 0u &&
	    w.expert_stride[g.input_plane] != sizeof(float))
		return false;

	if (w.n_experts > 0u) {
		for (uint32_t p = 0u; p < w.n_planes; p++) {
			if (w.bufs[p] == nil)
				return false;
		}
		if (!fp4_mtl_expert_span_ok(w.n_experts, w.expert_stride[0], g.w_bytes,
					    static_cast<uint64_t>([w.bufs[0] length])) ||
		    !fp4_mtl_expert_span_ok(w.n_experts, w.expert_stride[1], g.s_bytes,
					    static_cast<uint64_t>([w.bufs[1] length])))
			return false;
		if (g.has_global &&
		    !fp4_mtl_expert_span_ok(w.n_experts, w.expert_stride[g.global_plane],
					    sizeof(float),
					    static_cast<uint64_t>([w.bufs[g.global_plane] length])))
			return false;
		if (g.has_input &&
		    !fp4_mtl_expert_span_ok(w.n_experts, w.expert_stride[g.input_plane],
					    sizeof(float),
					    static_cast<uint64_t>([w.bufs[g.input_plane] length])))
			return false;
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* Encoders                                                                   */
/* -------------------------------------------------------------------------- */

/* Zero-copy 2-4 plane FP4 (NVFP4 / MXFP4) embedding lookup. */
int fp4_mtl_encode_embed(const void *raw, id<MTLComputeCommandEncoder> enc, const MetalWeight &emb,
                         const int32_t *token_ids_inline, id<MTLBuffer> token_ids_buf,
                         id<MTLBuffer> out_buf, uint32_t n_tokens, uint32_t d_model)
{
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil || n_tokens == 0u ||
	    d_model == 0u || d_model != emb.K || !fp4_mtl_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline && static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	Fp4Geom g;
	if (!fp4_mtl_geom(emb, g))
		return -EINVAL;

	uint64_t out_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
	                           static_cast<uint64_t>(d_model) * sizeof(float), &out_need) ||
	    out_need > static_cast<uint64_t>([out_buf length]))
		return -EINVAL;
	if (!token_ids_inline && static_cast<uint64_t>([token_ids_buf length]) <
	                                 static_cast<uint64_t>(n_tokens) * sizeof(int32_t))
		return -EINVAL;

	MetalFp4EmbedParams p{};
	p.d_model = d_model;
	p.n_tokens = n_tokens;
	p.vocab_size = g.R;
	p.is_mxfp4 = g.is_mxfp4 ? 1u : 0u;
	p.has_global_scale = g.has_global ? 1u : 0u;
	p.w_row_bytes = g.w_rb;
	p.s_row_bytes = g.s_rb;
	p.pad0 = 0u;

	id<MTLBuffer> gscale_buf = g.has_global ? emb.bufs[g.global_plane] : st->dummy_one_buf;

	[enc setComputePipelineState:st->pso_embed];
	[enc setBuffer:emb.bufs[0] offset:0 atIndex:0];
	[enc setBuffer:emb.bufs[1] offset:0 atIndex:1];
	[enc setBuffer:gscale_buf offset:0 atIndex:2];
	if (token_ids_inline) {
		[enc setBytes:token_ids_inline
			 length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
			atIndex:3];
	} else {
		[enc setBuffer:token_ids_buf offset:0 atIndex:3];
	}
	[enc setBuffer:out_buf offset:0 atIndex:4];
	[enc setBytes:&p length:sizeof(p) atIndex:5];

	const uint32_t col_tgs = (d_model + 255u) / 256u;
	[enc dispatchThreadgroups:MTLSizeMake(col_tgs, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return 0;
}

int fp4_mtl_encode_matmul(const void *raw,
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
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !fp4_mtl_supports_weight(raw, w))
		return -EINVAL;
	Fp4Geom g;
	if (!fp4_mtl_geom(w, g))
		return -EINVAL;

	uint64_t x_span = 0u, x_need = 0u, y_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(g.K) * sizeof(float), &x_span) ||
	    __builtin_add_overflow(static_cast<uint64_t>(x_byte_offset), x_span, &x_need) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
				   static_cast<uint64_t>(g.R) * sizeof(float), &y_need) ||
	    x_need > static_cast<uint64_t>([x length]) ||
	    y_need > static_cast<uint64_t>([y length]) ||
	    (bias != nil &&
	     static_cast<uint64_t>([bias length]) < static_cast<uint64_t>(g.R) * sizeof(float)))
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	const int src = select_dense_kernel_class(matmul_path, n_tokens, g.R, st->have_mpp, cls);
	if (src != 0)
		return src;

	const bool is_gemv = (n_tokens == 1u);
	id<MTLComputePipelineState> pso = nil;
	if (cls == KernelClass::Scalar)
		pso = is_gemv ? st->pso_gemv : st->pso_gemm;
	else
		pso = (cls == KernelClass::Mpp) ? st->pso_mpp : st->pso_mma;
	if (pso == nil)
		return -ENOTSUP;

	MetalFp4MatmulParams p{};
	p.K                = g.K;
	p.R                = g.R;
	p.n_tokens         = n_tokens;
	p.has_bias         = (bias != nil) ? 1u : 0u;
	p.is_mxfp4         = g.is_mxfp4 ? 1u : 0u;
	p.has_global_scale = g.has_global ? 1u : 0u;
	p.w_row_bytes      = g.w_rb;
	p.s_row_bytes      = g.s_rb;

	id<MTLBuffer> gscale_buf = g.has_global ? w.bufs[g.global_plane] : st->dummy_one_buf;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gscale_buf offset:0 atIndex:3];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:4];
	[enc setBuffer:y offset:0 atIndex:5];
	[enc setBytes:&p length:sizeof(p) atIndex:6];

	if (cls != KernelClass::Scalar) {
		dispatch_matrix_core(enc, cls, g.R, n_tokens);
		return 0;
	}
	const uint32_t row_tgs = (g.R + 3u) / 4u;
	const uint32_t tok_tgs = is_gemv ? 1u : ((n_tokens + 3u) / 4u);
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

int fp4_mtl_encode_matmul_blocks(const void *raw,
				 id<MTLComputeCommandEncoder> enc,
				 id<MTLBuffer> x,
				 uint32_t n_tokens,
				 const MetalWeight &w,
				 id<MTLBuffer> dummy_buf,
				 id<MTLBuffer> y,
				 uint32_t y_stride_floats,
				 uint32_t n_blocks,
				 id<MTLBuffer> block_flags,
				 id<MTLBuffer> block_ids,
				 id<MTLBuffer> block_counts,
				 uint32_t max_hot_blocks,
				 bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil)
		return -EINVAL;
	if (use_ids && (block_ids == nil || block_counts == nil || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (block_flags == nil || n_blocks == 0u))
		return -EINVAL;
	if (st->pso_matmul_blocks == nil || st->dummy_one_buf == nil)
		return -ENOTSUP;
	if (!fp4_mtl_supports_weight(raw, w))
		return -EINVAL;
	Fp4Geom g;
	if (!fp4_mtl_geom(w, g))
		return -EINVAL;

	MatmulBlocksParams p{};
	p.n_tokens        = n_tokens;
	p.K               = g.K;
	p.R               = g.R;
	p.y_stride_floats = y_stride_floats;
	p.n_blocks        = n_blocks;
	p.max_hot_blocks  = max_hot_blocks;
	p.use_ids         = use_ids ? 1u : 0u;
	p.w_row_bytes     = g.w_rb;
	p.s_row_bytes     = g.s_rb;
	p.flags           = (g.is_mxfp4 ? kFp4FlagMxfp4 : 0u) |
			    (g.has_global ? kFp4FlagHasGlobalScale : 0u);

	id<MTLBuffer> gscale_buf = g.has_global ? w.bufs[g.global_plane] : st->dummy_one_buf;
	id<MTLBuffer> flags_buf  = (block_flags != nil) ? block_flags : dummy_buf;
	id<MTLBuffer> ids_buf    = (block_ids != nil) ? block_ids : dummy_buf;
	id<MTLBuffer> counts_buf = (block_counts != nil) ? block_counts : dummy_buf;

	[enc setComputePipelineState:st->pso_matmul_blocks];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gscale_buf offset:0 atIndex:3];
	[enc setBuffer:y offset:0 atIndex:4];
	[enc setBuffer:flags_buf offset:0 atIndex:5];
	[enc setBuffer:ids_buf offset:0 atIndex:6];
	[enc setBuffer:counts_buf offset:0 atIndex:7];
	[enc setBytes:&p length:sizeof(p) atIndex:8];

	const uint32_t grid_blocks = use_ids ? max_hot_blocks : n_blocks;
	[enc dispatchThreadgroups:MTLSizeMake(grid_blocks * 32u, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

int fp4_mtl_encode_moe_gate_up(const void *raw,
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
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || enc == nil || x == nil ||
	    expert_ids == nil || moe_act == nil ||
	    n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!fp4_mtl_supports_expert_weight(raw, gate_w) ||
	    !fp4_mtl_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	Fp4Geom gg, ug;
	if (!fp4_mtl_geom(gate_w, gg) || !fp4_mtl_geom(u_ref, ug))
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

	id<MTLBuffer> gate_gs_buf = gg.has_global ? gate_w.bufs[gg.global_plane] : st->dummy_one_buf;
	id<MTLBuffer> up_gs_buf   = ug.has_global ? u_ref.bufs[ug.global_plane]  : st->dummy_one_buf;
	const uint32_t g_gs_stride_elems =
		(gg.has_global && gate_w.expert_stride[gg.global_plane] == sizeof(float)) ? 1u : 0u;
	const uint32_t u_gs_stride_elems =
		(ug.has_global && u_ref.expert_stride[ug.global_plane] == sizeof(float)) ? 1u : 0u;

	MetalFp4MoeParams gp{};
	gp.g_w_stride            = gate_w.expert_stride[0];
	gp.g_s_stride            = gate_w.expert_stride[1];
	gp.u_w_stride            = u_ref.expert_stride[0];
	gp.u_s_stride            = u_ref.expert_stride[1];
	gp.K                     = d_model;
	gp.R                     = d_ff_exp;
	gp.n_tokens              = n_tokens;
	gp.top_k                 = top_k;
	gp.exp_start             = exp_start;
	gp.exp_end               = exp_end;
	gp.fused_gate_up         = fused_gate_up ? 1u : 0u;
	gp.g_is_mxfp4            = gg.is_mxfp4 ? 1u : 0u;
	gp.g_has_global_scale    = gg.has_global ? 1u : 0u;
	gp.g_gscale_stride_elems = g_gs_stride_elems;
	gp.g_w_row_bytes         = gg.w_rb;
	gp.g_s_row_bytes         = gg.s_rb;
	gp.u_is_mxfp4            = ug.is_mxfp4 ? 1u : 0u;
	gp.u_has_global_scale    = ug.has_global ? 1u : 0u;
	gp.u_gscale_stride_elems = u_gs_stride_elems;
	gp.u_w_row_bytes         = ug.w_rb;
	gp.u_s_row_bytes         = ug.s_rb;

	[enc setComputePipelineState:st->pso_moe_gu];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gate_gs_buf offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
	[enc setBuffer:up_gs_buf offset:0 atIndex:6];
	[enc setBuffer:expert_ids offset:0 atIndex:7];
	[enc setBuffer:moe_act offset:0 atIndex:8];
	[enc setBytes:&gp length:sizeof(gp) atIndex:9];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

int fp4_mtl_encode_moe_down(const void *raw,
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
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || st->pso_moe_down == nil || enc == nil || moe_act == nil ||
	    expert_ids == nil || expert_weights == nil || out_buf == nil ||
	    n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	if (!fp4_mtl_supports_expert_weight(raw, down_w) ||
	    down_w.bufs[0] == nil || down_w.bufs[1] == nil)
		return -EINVAL;
	Fp4Geom dg;
	if (!fp4_mtl_geom(down_w, dg))
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	id<MTLBuffer> down_gs_buf = dg.has_global ? down_w.bufs[dg.global_plane] : st->dummy_one_buf;
	const uint32_t d_gs_stride_elems =
		(dg.has_global && down_w.expert_stride[dg.global_plane] == sizeof(float)) ? 1u : 0u;

	MetalFp4MoeParams dp{};
	dp.g_w_stride            = down_w.expert_stride[0];
	dp.g_s_stride            = down_w.expert_stride[1];
	dp.K                     = d_ff_exp;
	dp.R                     = d_model;
	dp.n_tokens              = n_tokens;
	dp.top_k                 = top_k;
	dp.exp_start             = exp_start;
	dp.exp_end               = exp_end;
	dp.fused_gate_up         = 0u;
	dp.g_is_mxfp4            = dg.is_mxfp4 ? 1u : 0u;
	dp.g_has_global_scale    = dg.has_global ? 1u : 0u;
	dp.g_gscale_stride_elems = d_gs_stride_elems;
	dp.g_w_row_bytes         = dg.w_rb;
	dp.g_s_row_bytes         = dg.s_rb;

	[enc setComputePipelineState:st->pso_moe_down];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:down_gs_buf offset:0 atIndex:3];
	[enc setBuffer:expert_ids offset:0 atIndex:4];
	[enc setBuffer:expert_weights offset:0 atIndex:5];
	[enc setBuffer:out_buf offset:0 atIndex:6];
	[enc setBytes:&dp length:sizeof(dp) atIndex:7];

	const uint32_t row_tgs = (d_model + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
	    threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

int fp4_mtl_encode_moe_grouped_gate_up(const void *raw,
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
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil ||
	    indirect_args == nil || sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (gate_w.n_experts == 0u || u_ref.n_experts == 0u ||
	    !fp4_mtl_supports_expert_weight(raw, gate_w) ||
	    !fp4_mtl_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	Fp4Geom gg, ug;
	if (!fp4_mtl_geom(gate_w, gg) || !fp4_mtl_geom(u_ref, ug))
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
	const int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	id<MTLComputePipelineState> pso =
		(cls == KernelClass::Mpp) ? st->pso_moe_grouped_gu_mpp : st->pso_moe_grouped_gu_mma;
	if (cls == KernelClass::Scalar || pso == nil)
		return -ENOTSUP;

	id<MTLBuffer> gate_gs_buf = gg.has_global ? gate_w.bufs[gg.global_plane] : st->dummy_one_buf;
	id<MTLBuffer> up_gs_buf   = ug.has_global ? u_ref.bufs[ug.global_plane]  : st->dummy_one_buf;
	const uint32_t g_gs_stride_elems =
		(gg.has_global && gate_w.expert_stride[gg.global_plane] == sizeof(float)) ? 1u : 0u;
	const uint32_t u_gs_stride_elems =
		(ug.has_global && u_ref.expert_stride[ug.global_plane] == sizeof(float)) ? 1u : 0u;

	MetalMoeGroupedFp4Params gp{};
	gp.g_w_stride            = gate_w.expert_stride[0];
	gp.g_s_stride            = gate_w.expert_stride[1];
	gp.u_w_stride            = u_ref.expert_stride[0];
	gp.u_s_stride            = u_ref.expert_stride[1];
	gp.K                     = d_model;
	gp.R                     = d_ff_exp;
	gp.fused_gate_up         = fused_gate_up ? 1u : 0u;
	gp.g_is_mxfp4            = gg.is_mxfp4 ? 1u : 0u;
	gp.g_has_global_scale    = gg.has_global ? 1u : 0u;
	gp.g_gscale_stride_elems = g_gs_stride_elems;
	gp.g_w_row_bytes         = gg.w_rb;
	gp.g_s_row_bytes         = gg.s_rb;
	gp.u_is_mxfp4            = ug.is_mxfp4 ? 1u : 0u;
	gp.u_has_global_scale    = ug.has_global ? 1u : 0u;
	gp.u_gscale_stride_elems = u_gs_stride_elems;
	gp.u_w_row_bytes         = ug.w_rb;
	gp.u_s_row_bytes         = ug.s_rb;

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:gate_gs_buf offset:0 atIndex:3];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:5];
	[enc setBuffer:up_gs_buf offset:0 atIndex:6];
	[enc setBuffer:tile_map offset:0 atIndex:7];
	[enc setBuffer:sorted_act offset:0 atIndex:8];
	[enc setBytes:&gp length:sizeof(gp) atIndex:9];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int fp4_mtl_encode_moe_grouped_down(const void *raw,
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
	const auto *st = static_cast<const Fp4MetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil ||
	    indirect_args == nil || sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (down_w.n_experts == 0u ||
	    !fp4_mtl_supports_expert_weight(raw, down_w) ||
	    down_w.bufs[0] == nil || down_w.bufs[1] == nil)
		return -EINVAL;
	Fp4Geom dg;
	if (!fp4_mtl_geom(down_w, dg))
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	const int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	id<MTLComputePipelineState> pso =
		(cls == KernelClass::Mpp) ? st->pso_moe_grouped_down_mpp : st->pso_moe_grouped_down_mma;
	if (cls == KernelClass::Scalar || pso == nil)
		return -ENOTSUP;

	id<MTLBuffer> down_gs_buf = dg.has_global ? down_w.bufs[dg.global_plane] : st->dummy_one_buf;
	const uint32_t d_gs_stride_elems =
		(dg.has_global && down_w.expert_stride[dg.global_plane] == sizeof(float)) ? 1u : 0u;

	MetalMoeGroupedFp4Params gp{};
	gp.g_w_stride            = down_w.expert_stride[0];
	gp.g_s_stride            = down_w.expert_stride[1];
	gp.K                     = d_ff_exp;
	gp.R                     = d_model;
	gp.fused_gate_up         = 0u;
	gp.g_is_mxfp4            = dg.is_mxfp4 ? 1u : 0u;
	gp.g_has_global_scale    = dg.has_global ? 1u : 0u;
	gp.g_gscale_stride_elems = d_gs_stride_elems;
	gp.g_w_row_bytes         = dg.w_rb;
	gp.g_s_row_bytes         = dg.s_rb;

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:down_gs_buf offset:0 atIndex:3];
	[enc setBuffer:tile_map offset:0 atIndex:4];
	[enc setBuffer:sorted_out offset:0 atIndex:5];
	[enc setBytes:&gp length:sizeof(gp) atIndex:6];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, down));
	return 0;
}

const MetalQuantOps kFp4MetalOps = {
	WeightFormat::Fp4,
	"fp4",
	&fp4_mtl_init_pipelines,
	&fp4_mtl_release_pipelines,
	&fp4_mtl_validate_bundle,
	&fp4_mtl_supports_weight,
	&fp4_mtl_supports_expert_weight,
	&fp4_mtl_encode_embed,
	&fp4_mtl_encode_matmul,
	&fp4_mtl_encode_moe_gate_up,
	&fp4_mtl_encode_moe_down,
	&fp4_mtl_encode_moe_grouped_gate_up,
	&fp4_mtl_encode_moe_grouped_down,
	nullptr, /* encode_moe_gate_up_situ */
	nullptr, /* encode_moe_grouped_gate_up_situ */
	nullptr, /* supports_grouped_moe_layer */
	nullptr, /* max_grouped_moe_rows */
	&fp4_mtl_encode_matmul_blocks,
};

} /* namespace */

const MetalQuantOps &metal_fp4_quant_ops()
{
	return kFp4MetalOps;
}

void *metal_fp4_state_create()
{
	return new Fp4MetalState();
}

void metal_fp4_state_destroy(void *state)
{
	delete static_cast<Fp4MetalState *>(state);
}

} /* namespace cinder */
