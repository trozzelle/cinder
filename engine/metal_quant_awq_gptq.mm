/*
 * Cinder: engine/metal_quant_awq_gptq.mm
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::AwqGptq (zero-copy 2-4 plane
 * AutoAWQ gemm/gemv and AutoGPTQ/GPTQModel 4-bit & 8-bit), registered by
 * MetalQuantRegistry (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_quant_awq_gptq.h"
#include "kernels/metal_params.h"
#include "quant_awq_gptq.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

namespace cinder
{
namespace
{

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> device, id<MTLLibrary> library,
                                     const char *fn_name)
{
	NSString *name = [NSString stringWithUTF8String:fn_name];
	id<MTLFunction> fn = [library newFunctionWithName:name];
	if (fn == nil) {
		std::fprintf(stderr, "MetalQuantRegistry: kernel function '%s' not found\n",
		             fn_name);
		return nil;
	}
	NSError *err = nil;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn
										error:&err];
	[fn release];
	if (pso == nil) {
		const char *desc =
			err != nil ? [[err localizedDescription] UTF8String] : "unknown error";
		std::fprintf(stderr, "MetalQuantRegistry: PSO '%s' failed: %s\n", fn_name, desc);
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

int select_dense_kernel_class(MatmulPath path, uint32_t n_tokens, uint32_t R, bool have_mpp,
                              KernelClass &out)
{
	if (path != MatmulPath::Auto)
		return select_kernel_class(path, n_tokens, have_mpp, out);
	const uint32_t col_tiles = (R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
	const uint32_t min_mc_m = (col_tiles >= 128u) ? 16u : 48u;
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

void dispatch_matrix_core(id<MTLComputeCommandEncoder> enc, KernelClass cls, uint32_t R,
                          uint32_t n_tokens)
{
	const uint32_t bm = (cls == KernelClass::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
	[enc dispatchThreadgroups:MTLSizeMake((R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN,
	                                      (n_tokens + bm - 1u) / bm, 1u)
		threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

void dispatch_grouped(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> indirect_args, size_t offset)
{
	[enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
			       indirectBufferOffset:static_cast<NSUInteger>(offset)
			      threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
}

struct AwqGptqMetalState {
	id<MTLComputePipelineState> pso_gemv = nil;
	id<MTLComputePipelineState> pso_gemm = nil;
	id<MTLComputePipelineState> pso_moe_gu = nil;
	id<MTLComputePipelineState> pso_moe_down = nil;
	id<MTLComputePipelineState> pso_mma = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mma = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mma = nil;
	id<MTLComputePipelineState> pso_mpp = nil;
	id<MTLComputePipelineState> pso_moe_grouped_gu_mpp = nil;
	id<MTLComputePipelineState> pso_moe_grouped_down_mpp = nil;
	bool have_mpp = false;
};

struct AwqGptqPsoSpec {
	const char *name;
	bool metal4;
	uint32_t min_threads;
	id<MTLComputePipelineState> AwqGptqMetalState::*slot;
};

const AwqGptqPsoSpec kAwqGptqPsoSpecs[] = {
	{"matmul_awq_gptq_gemv", false, METAL_MATMUL_THREADS, &AwqGptqMetalState::pso_gemv},
	{"matmul_awq_gptq_gemm", false, METAL_MATMUL_THREADS, &AwqGptqMetalState::pso_gemm},
	{"moe_gate_up_swiglu_awq_gptq", false, METAL_MATMUL_THREADS,
         &AwqGptqMetalState::pso_moe_gu},
	{"moe_down_weighted_reduce_awq_gptq", false, METAL_MATMUL_THREADS,
         &AwqGptqMetalState::pso_moe_down},
	{"matmul_awq_gptq_mma", false, METAL_MATMUL_THREADS, &AwqGptqMetalState::pso_mma},
	{"moe_grouped_gate_up_swiglu_awq_gptq_mma", false, METAL_MATMUL_THREADS,
         &AwqGptqMetalState::pso_moe_grouped_gu_mma},
	{"moe_grouped_down_awq_gptq_mma", false, METAL_MATMUL_THREADS,
         &AwqGptqMetalState::pso_moe_grouped_down_mma},
	{"matmul_awq_gptq_mpp", true, METAL_MATMUL_THREADS, &AwqGptqMetalState::pso_mpp},
	{"moe_grouped_gate_up_swiglu_awq_gptq_mpp", true, METAL_MATMUL_THREADS,
         &AwqGptqMetalState::pso_moe_grouped_gu_mpp},
	{"moe_grouped_down_awq_gptq_mpp", true, METAL_MATMUL_THREADS,
         &AwqGptqMetalState::pso_moe_grouped_down_mpp},
};

void awq_gptq_mtl_release_pipelines(void *raw)
{
	auto *st = static_cast<AwqGptqMetalState *>(raw);
	if (!st)
		return;
	for (const auto &spec : kAwqGptqPsoSpecs)
		release_pso(st->*(spec.slot));
	st->have_mpp = false;
}

int awq_gptq_mtl_init_pipelines(void *raw, id<MTLDevice> device, id<MTLLibrary> library,
                                id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<AwqGptqMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	awq_gptq_mtl_release_pipelines(st);

	for (const auto &spec : kAwqGptqPsoSpecs) {
		if (spec.metal4 && metal4_library == nil)
			continue;
		id<MTLComputePipelineState> pso =
			make_pso(device, spec.metal4 ? metal4_library : library, spec.name);
		if (pso == nil) {
			awq_gptq_mtl_release_pipelines(st);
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
			awq_gptq_mtl_release_pipelines(st);
			return -EIO;
		}
		st->*(spec.slot) = pso;
	}

	st->have_mpp = (metal4_library != nil);
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Geometry & weight checks                                                   */
/* -------------------------------------------------------------------------- */

struct AwqGptqGeom {
	uint32_t kind = 0u;
	uint32_t bits = 0u;
	uint32_t gs = 0u;
	uint32_t ng = 0u;
	uint32_t K = 0u;
	uint32_t R = 0u;
	uint32_t scale_dtype = 0u;
	uint32_t gidx_plane = kMaxWeightPlanes;
	bool has_qzeros = false;
	bool zero_plus_one = false;
	bool has_g_idx = false;
	uint64_t p0_bytes = 0u;
	uint64_t p1_bytes = 0u;
	uint64_t p2_bytes = 0u;
	uint64_t gi_bytes = 0u;
};

template <typename W> bool awq_gptq_mtl_geom(const W &w, AwqGptqGeom &g)
{
	g = AwqGptqGeom{};
	if (w.format != WeightFormat::AwqGptq || w.type != GgmlType::Unknown || w.K == 0u ||
	    w.R == 0u)
		return false;
	if ((w.format_flags & ~kAwqGptqKnownFlagsMask) != 0u)
		return false;

	const uint32_t kind = awq_gptq_kind(w.format_flags);
	const uint64_t expected_meta0 =
		(kind == kAwqGptqKindAwqGemv) ? 0u : static_cast<uint64_t>(w.R);
	if (w.format_meta[0] != expected_meta0 || w.format_meta[1] != 0u)
		return false;
	const bool has_qz = awq_gptq_has_qzeros(w.format_flags);
	const bool z_plus_1 = awq_gptq_zero_plus_one(w.format_flags);
	const bool has_gidx = awq_gptq_has_g_idx(w.format_flags);

	if (kind > kAwqGptqKindGptq)
		return false;
	if (kind != kAwqGptqKindGptq && (has_gidx || z_plus_1))
		return false;
	if (!has_qz && z_plus_1)
		return false;

	if (kind == kAwqGptqKindGptq) {
		if (w.bits != 4u && w.bits != 8u)
			return false;
	} else {
		if (w.bits != 4u)
			return false;
	}

	const uint32_t gs = w.group_size;
	if (gs == 0u || (w.K % gs) != 0u)
		return false;
	const uint32_t ng = w.K / gs;
	const uint32_t pack = 32u / w.bits;

	if (w.n_planes != awq_gptq_expected_n_planes(w.format_flags))
		return false;
	if (w.plane_dtypes[0] != PlaneDtype::I32 || !plane_dtype_is_float(w.plane_dtypes[1]))
		return false;
	const uint64_t s_elem = static_cast<uint64_t>(plane_dtype_bytes(w.plane_dtypes[1]));
	if (s_elem == 0u)
		return false;

	uint64_t p0_bytes = 0u, p1_bytes = 0u, p2_bytes = 0u;
	uint64_t p0_rb = 0u, p1_rb = 0u, p2_rb = 0u;
	PlaneLayout main_layout = PlaneLayout::OpaqueBlob;
	const uint64_t u32_max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

	if (kind == kAwqGptqKindAwqGemm) {
		if ((w.R % 8u) != 0u)
			return false;
		const uint64_t r_pack = static_cast<uint64_t>(w.R / 8u);
		if (__builtin_mul_overflow(static_cast<uint64_t>(w.K), r_pack, &p0_bytes) ||
		    __builtin_mul_overflow(p0_bytes, 4ULL, &p0_bytes) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(ng), static_cast<uint64_t>(w.R),
		                           &p1_bytes) ||
		    __builtin_mul_overflow(p1_bytes, s_elem, &p1_bytes))
			return false;
		if (has_qz) {
			if (__builtin_mul_overflow(static_cast<uint64_t>(ng), r_pack, &p2_bytes) ||
			    __builtin_mul_overflow(p2_bytes, 4ULL, &p2_bytes))
				return false;
		}
		main_layout = PlaneLayout::OpaqueBlob;
	} else if (kind == kAwqGptqKindAwqGemv) {
		if ((w.K % 8u) != 0u)
			return false;
		if (has_qz && (ng % 8u) != 0u)
			return false;
		p0_rb = static_cast<uint64_t>(w.K / 8u) * 4ULL;
		if (__builtin_mul_overflow(static_cast<uint64_t>(ng), s_elem, &p1_rb) ||
		    p0_rb > u32_max || p1_rb > u32_max ||
		    __builtin_mul_overflow(static_cast<uint64_t>(w.R), p0_rb, &p0_bytes) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(w.R), p1_rb, &p1_bytes))
			return false;
		if (has_qz) {
			p2_rb = static_cast<uint64_t>(ng / 8u) * 4ULL;
			if (p2_rb == 0u || p2_rb > u32_max ||
			    __builtin_mul_overflow(static_cast<uint64_t>(w.R), p2_rb, &p2_bytes))
				return false;
		}
		main_layout = PlaneLayout::RowMajor;
	} else {
		if ((w.K % pack) != 0u)
			return false;
		if (has_qz && (w.R % pack) != 0u)
			return false;
		const uint64_t k_pack = static_cast<uint64_t>(w.K / pack);
		if (__builtin_mul_overflow(k_pack, static_cast<uint64_t>(w.R), &p0_bytes) ||
		    __builtin_mul_overflow(p0_bytes, 4ULL, &p0_bytes) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(ng), static_cast<uint64_t>(w.R),
		                           &p1_bytes) ||
		    __builtin_mul_overflow(p1_bytes, s_elem, &p1_bytes))
			return false;
		if (has_qz) {
			const uint64_t r_pack = static_cast<uint64_t>(w.R / pack);
			if (__builtin_mul_overflow(static_cast<uint64_t>(ng), r_pack, &p2_bytes) ||
			    __builtin_mul_overflow(p2_bytes, 4ULL, &p2_bytes))
				return false;
		}
		main_layout = PlaneLayout::OpaqueBlob;
	}

	auto check_main_plane = [&](uint32_t p, uint64_t exp_rb, uint64_t exp_bytes) -> bool {
		return w.plane_layouts[p] == main_layout && w.tile_r[p] == 1u &&
		       w.tile_k[p] == 1u && static_cast<uint64_t>(w.row_bytes[p]) == exp_rb &&
		       exp_bytes > 0u;
	};
	if (!check_main_plane(0u, p0_rb, p0_bytes) || !check_main_plane(1u, p1_rb, p1_bytes))
		return false;
	if (has_qz &&
	    (w.plane_dtypes[2] != PlaneDtype::I32 || !check_main_plane(2u, p2_rb, p2_bytes)))
		return false;

	const uint32_t gp = awq_gptq_g_idx_plane(w.format_flags);
	const uint64_t gi_bytes = static_cast<uint64_t>(w.K) * 4ULL;
	if (has_gidx) {
		if (gp >= w.n_planes || w.plane_dtypes[gp] != PlaneDtype::I32 ||
		    w.plane_layouts[gp] != PlaneLayout::InputVec || w.row_bytes[gp] != 0u ||
		    w.tile_r[gp] != 1u || w.tile_k[gp] != 1u)
			return false;
	}

	if constexpr (std::is_same_v<W, MetalWeight>) {
		for (uint32_t p = 0u; p < w.n_planes; p++) {
			if (w.tile_row_phase[p] != 0u)
				return false;
		}
	}

	g.kind = kind;
	g.bits = w.bits;
	g.gs = gs;
	g.ng = ng;
	g.K = w.K;
	g.R = w.R;
	g.scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	g.gidx_plane = gp;
	g.has_qzeros = has_qz;
	g.zero_plus_one = z_plus_1;
	g.has_g_idx = has_gidx;
	g.p0_bytes = p0_bytes;
	g.p1_bytes = p1_bytes;
	g.p2_bytes = p2_bytes;
	g.gi_bytes = gi_bytes;
	return true;
}

int awq_gptq_mtl_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	return awq_gptq_validate_bundle(wb, K, R, is_expert);
}

bool awq_gptq_mtl_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const AwqGptqMetalState *>(raw);
	if (!st || st->pso_gemv == nil || st->pso_gemm == nil || st->pso_mma == nil)
		return false;
	AwqGptqGeom g;
	if (!awq_gptq_mtl_geom(w, g))
		return false;
	for (uint32_t p = 0u; p < w.n_planes; p++) {
		if (w.bufs[p] == nil)
			return false;
	}
	if (static_cast<uint64_t>([w.bufs[0] length]) < g.p0_bytes ||
	    static_cast<uint64_t>([w.bufs[1] length]) < g.p1_bytes)
		return false;
	if (g.has_qzeros && static_cast<uint64_t>([w.bufs[2] length]) < g.p2_bytes)
		return false;
	if (g.has_g_idx && static_cast<uint64_t>([w.bufs[g.gidx_plane] length]) < g.gi_bytes)
		return false;
	return true;
}

bool awq_gptq_mtl_expert_span_ok(uint32_t n_experts, uint64_t stride, uint64_t per, uint64_t length)
{
	uint64_t off = 0u, need = 0u;
	return !__builtin_mul_overflow(static_cast<uint64_t>(n_experts - 1u), stride, &off) &&
	       !__builtin_add_overflow(off, per, &need) && need <= length;
}

bool awq_gptq_mtl_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const AwqGptqMetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || st->pso_moe_down == nil ||
	    st->pso_moe_grouped_gu_mma == nil || st->pso_moe_grouped_down_mma == nil)
		return false;
	AwqGptqGeom g;
	if (!awq_gptq_mtl_geom(w, g))
		return false;

	if (w.expert_stride[0] != g.p0_bytes || w.expert_stride[1] != g.p1_bytes)
		return false;
	if (g.has_qzeros && w.expert_stride[2] != g.p2_bytes)
		return false;
	if (g.has_g_idx && w.expert_stride[g.gidx_plane] != 0u &&
	    w.expert_stride[g.gidx_plane] != g.gi_bytes)
		return false;

	if (w.n_experts > 0u) {
		for (uint32_t p = 0u; p < w.n_planes; p++) {
			if (w.bufs[p] == nil)
				return false;
		}
		if (!awq_gptq_mtl_expert_span_ok(w.n_experts, w.expert_stride[0], g.p0_bytes,
		                                 static_cast<uint64_t>([w.bufs[0] length])) ||
		    !awq_gptq_mtl_expert_span_ok(w.n_experts, w.expert_stride[1], g.p1_bytes,
		                                 static_cast<uint64_t>([w.bufs[1] length])))
			return false;
		if (g.has_qzeros &&
		    !awq_gptq_mtl_expert_span_ok(w.n_experts, w.expert_stride[2], g.p2_bytes,
		                                 static_cast<uint64_t>([w.bufs[2] length])))
			return false;
		if (g.has_g_idx && !awq_gptq_mtl_expert_span_ok(
					   w.n_experts, w.expert_stride[g.gidx_plane], g.gi_bytes,
					   static_cast<uint64_t>([w.bufs[g.gidx_plane] length])))
			return false;
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* Encoders                                                                   */
/* -------------------------------------------------------------------------- */

int awq_gptq_mtl_encode_embed(const void *, id<MTLComputeCommandEncoder>, const MetalWeight &,
                              const int32_t *, id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t)
{
	return -ENOTSUP;
}

int awq_gptq_mtl_encode_matmul(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                               size_t x_byte_offset, uint32_t n_tokens, const MetalWeight &w,
                               id<MTLBuffer> bias, id<MTLBuffer> dummy_buf, id<MTLBuffer> y,
                               MatmulPath matmul_path)
{
	const auto *st = static_cast<const AwqGptqMetalState *>(raw);
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil ||
	    !awq_gptq_mtl_supports_weight(raw, w))
		return -EINVAL;
	AwqGptqGeom g;
	if (!awq_gptq_mtl_geom(w, g))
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

	MetalAwqGptqMatmulParams p{};
	p.K = g.K;
	p.R = g.R;
	p.n_tokens = n_tokens;
	p.has_bias = (bias != nil) ? 1u : 0u;
	p.kind = g.kind;
	p.bits = g.bits;
	p.group_size = g.gs;
	p.n_groups = g.ng;
	p.scale_dtype = g.scale_dtype;
	p.has_qzeros = g.has_qzeros ? 1u : 0u;
	p.zero_plus_one = g.zero_plus_one ? 1u : 0u;
	p.has_g_idx = g.has_g_idx ? 1u : 0u;

	id<MTLBuffer> qz_buf = g.has_qzeros ? w.bufs[2] : w.bufs[0];
	id<MTLBuffer> gi_buf = g.has_g_idx ? w.bufs[g.gidx_plane] : w.bufs[0];

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:qz_buf offset:0 atIndex:3];
	[enc setBuffer:gi_buf offset:0 atIndex:4];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:5];
	[enc setBuffer:y offset:0 atIndex:6];
	[enc setBytes:&p length:sizeof(p) atIndex:7];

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

int awq_gptq_mtl_encode_moe_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> x, const MetalExpertWeight &gate_w,
                                    const MetalExpertWeight &up_w, bool fused_gate_up,
                                    id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
                                    uint32_t n_tokens, uint32_t top_k, uint32_t d_model,
                                    uint32_t d_ff_exp, uint32_t exp_start, uint32_t exp_end)
{
	const auto *st = static_cast<const AwqGptqMetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || enc == nil || x == nil || expert_ids == nil ||
	    moe_act == nil || n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!awq_gptq_mtl_supports_expert_weight(raw, gate_w) ||
	    !awq_gptq_mtl_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	AwqGptqGeom gg, ug;
	if (!awq_gptq_mtl_geom(gate_w, gg) || !awq_gptq_mtl_geom(u_ref, ug))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || gate_w.bufs[1] == nil || u_ref.bufs[0] == nil ||
	    u_ref.bufs[1] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > gate_w.n_experts ||
	    (exp_end - exp_start) > u_ref.n_experts)
		return -EINVAL;
	if (gate_w.K != d_model || u_ref.K != d_model)
		return -EINVAL;
	if (fused_gate_up
	            ? (static_cast<uint64_t>(gate_w.R) < 2ULL * static_cast<uint64_t>(d_ff_exp))
	            : (gate_w.R < d_ff_exp || u_ref.R < d_ff_exp))
		return -EINVAL;

	const uint64_t n_tk = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k);
	uint64_t x_need = 0u, eid_need = 0u, act_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
	                           static_cast<uint64_t>(d_model) * sizeof(float), &x_need) ||
	    __builtin_mul_overflow(n_tk, static_cast<uint64_t>(sizeof(int32_t)), &eid_need) ||
	    __builtin_mul_overflow(n_tk, static_cast<uint64_t>(d_ff_exp) * sizeof(float),
	                           &act_need) ||
	    x_need > static_cast<uint64_t>([x length]) ||
	    eid_need > static_cast<uint64_t>([expert_ids length]) ||
	    act_need > static_cast<uint64_t>([moe_act length]))
		return -EINVAL;

	id<MTLBuffer> g_qz_buf = gg.has_qzeros ? gate_w.bufs[2] : gate_w.bufs[0];
	id<MTLBuffer> g_gi_buf = gg.has_g_idx ? gate_w.bufs[gg.gidx_plane] : gate_w.bufs[0];
	id<MTLBuffer> u_qz_buf = ug.has_qzeros ? u_ref.bufs[2] : u_ref.bufs[0];
	id<MTLBuffer> u_gi_buf = ug.has_g_idx ? u_ref.bufs[ug.gidx_plane] : u_ref.bufs[0];

	MetalAwqGptqMoeParams gp{};
	gp.g_w_stride = gate_w.expert_stride[0];
	gp.g_s_stride = gate_w.expert_stride[1];
	gp.g_qz_stride = gg.has_qzeros ? gate_w.expert_stride[2] : 0u;
	gp.g_gi_stride = gg.has_g_idx ? gate_w.expert_stride[gg.gidx_plane] : 0u;
	gp.u_w_stride = u_ref.expert_stride[0];
	gp.u_s_stride = u_ref.expert_stride[1];
	gp.u_qz_stride = ug.has_qzeros ? u_ref.expert_stride[2] : 0u;
	gp.u_gi_stride = ug.has_g_idx ? u_ref.expert_stride[ug.gidx_plane] : 0u;
	gp.K = d_model;
	gp.R = d_ff_exp;
	gp.n_tokens = n_tokens;
	gp.top_k = top_k;
	gp.exp_start = exp_start;
	gp.exp_end = exp_end;
	gp.fused_gate_up = fused_gate_up ? 1u : 0u;
	gp.g_R = gate_w.R;
	gp.g_kind = gg.kind;
	gp.g_bits = gg.bits;
	gp.g_group_size = gg.gs;
	gp.g_n_groups = gg.ng;
	gp.g_scale_dtype = gg.scale_dtype;
	gp.g_has_qzeros = gg.has_qzeros ? 1u : 0u;
	gp.g_zero_plus_one = gg.zero_plus_one ? 1u : 0u;
	gp.g_has_g_idx = gg.has_g_idx ? 1u : 0u;
	gp.u_R = u_ref.R;
	gp.u_kind = ug.kind;
	gp.u_bits = ug.bits;
	gp.u_group_size = ug.gs;
	gp.u_n_groups = ug.ng;
	gp.u_scale_dtype = ug.scale_dtype;
	gp.u_has_qzeros = ug.has_qzeros ? 1u : 0u;
	gp.u_zero_plus_one = ug.zero_plus_one ? 1u : 0u;
	gp.u_has_g_idx = ug.has_g_idx ? 1u : 0u;

	[enc setComputePipelineState:st->pso_moe_gu];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:g_qz_buf offset:0 atIndex:3];
	[enc setBuffer:g_gi_buf offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:5];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:6];
	[enc setBuffer:u_qz_buf offset:0 atIndex:7];
	[enc setBuffer:u_gi_buf offset:0 atIndex:8];
	[enc setBuffer:expert_ids offset:0 atIndex:9];
	[enc setBuffer:moe_act offset:0 atIndex:10];
	[enc setBytes:&gp length:sizeof(gp) atIndex:11];

	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
		threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

int awq_gptq_mtl_encode_moe_down(const void *raw, id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> moe_act, const MetalExpertWeight &down_w,
                                 id<MTLBuffer> expert_ids, id<MTLBuffer> expert_weights,
                                 id<MTLBuffer> out_buf, uint32_t n_tokens, uint32_t top_k,
                                 uint32_t d_ff_exp, uint32_t d_model, uint32_t exp_start,
                                 uint32_t exp_end)
{
	const auto *st = static_cast<const AwqGptqMetalState *>(raw);
	if (!st || st->pso_moe_down == nil || enc == nil || moe_act == nil || expert_ids == nil ||
	    expert_weights == nil || out_buf == nil || n_tokens == 0u || top_k == 0u ||
	    d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	if (!awq_gptq_mtl_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil ||
	    down_w.bufs[1] == nil)
		return -EINVAL;
	AwqGptqGeom dg;
	if (!awq_gptq_mtl_geom(down_w, dg))
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	const uint64_t n_tk = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k);
	uint64_t act_need = 0u, eid_need = 0u, ew_need = 0u, out_need = 0u;
	if (__builtin_mul_overflow(n_tk, static_cast<uint64_t>(d_ff_exp) * sizeof(float),
	                           &act_need) ||
	    __builtin_mul_overflow(n_tk, static_cast<uint64_t>(sizeof(int32_t)), &eid_need) ||
	    __builtin_mul_overflow(n_tk, static_cast<uint64_t>(sizeof(float)), &ew_need) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(n_tokens),
	                           static_cast<uint64_t>(d_model) * sizeof(float), &out_need) ||
	    act_need > static_cast<uint64_t>([moe_act length]) ||
	    eid_need > static_cast<uint64_t>([expert_ids length]) ||
	    ew_need > static_cast<uint64_t>([expert_weights length]) ||
	    out_need > static_cast<uint64_t>([out_buf length]))
		return -EINVAL;

	id<MTLBuffer> d_qz_buf = dg.has_qzeros ? down_w.bufs[2] : down_w.bufs[0];
	id<MTLBuffer> d_gi_buf = dg.has_g_idx ? down_w.bufs[dg.gidx_plane] : down_w.bufs[0];

	MetalAwqGptqMoeParams dp{};
	dp.g_w_stride = down_w.expert_stride[0];
	dp.g_s_stride = down_w.expert_stride[1];
	dp.g_qz_stride = dg.has_qzeros ? down_w.expert_stride[2] : 0u;
	dp.g_gi_stride = dg.has_g_idx ? down_w.expert_stride[dg.gidx_plane] : 0u;
	dp.K = d_ff_exp;
	dp.R = d_model;
	dp.n_tokens = n_tokens;
	dp.top_k = top_k;
	dp.exp_start = exp_start;
	dp.exp_end = exp_end;
	dp.fused_gate_up = 0u;
	dp.g_R = down_w.R;
	dp.g_kind = dg.kind;
	dp.g_bits = dg.bits;
	dp.g_group_size = dg.gs;
	dp.g_n_groups = dg.ng;
	dp.g_scale_dtype = dg.scale_dtype;
	dp.g_has_qzeros = dg.has_qzeros ? 1u : 0u;
	dp.g_zero_plus_one = dg.zero_plus_one ? 1u : 0u;
	dp.g_has_g_idx = dg.has_g_idx ? 1u : 0u;

	[enc setComputePipelineState:st->pso_moe_down];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:d_qz_buf offset:0 atIndex:3];
	[enc setBuffer:d_gi_buf offset:0 atIndex:4];
	[enc setBuffer:expert_ids offset:0 atIndex:5];
	[enc setBuffer:expert_weights offset:0 atIndex:6];
	[enc setBuffer:out_buf offset:0 atIndex:7];
	[enc setBytes:&dp length:sizeof(dp) atIndex:8];

	const uint32_t row_tgs = (d_model + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(METAL_MATMUL_THREADS, 1u, 1u)];
	return 0;
}

int awq_gptq_mtl_encode_moe_grouped_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc,
                                            id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_w,
                                            const MetalExpertWeight &up_w, bool fused_gate_up,
                                            id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                            id<MTLBuffer> sorted_act, uint32_t d_model,
                                            uint32_t d_ff_exp, MatmulPath matmul_path,
                                            uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const AwqGptqMetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>([indirect_args length]) < sizeof(MetalMoeIndirectArgs))
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (gate_w.n_experts == 0u || u_ref.n_experts == 0u ||
	    !awq_gptq_mtl_supports_expert_weight(raw, gate_w) ||
	    !awq_gptq_mtl_supports_expert_weight(raw, u_ref) || gate_w.bufs[0] == nil ||
	    gate_w.bufs[1] == nil || u_ref.bufs[0] == nil || u_ref.bufs[1] == nil)
		return -EINVAL;
	AwqGptqGeom gg, ug;
	if (!awq_gptq_mtl_geom(gate_w, gg) || !awq_gptq_mtl_geom(u_ref, ug))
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

	id<MTLBuffer> g_qz_buf = gg.has_qzeros ? gate_w.bufs[2] : gate_w.bufs[0];
	id<MTLBuffer> g_gi_buf = gg.has_g_idx ? gate_w.bufs[gg.gidx_plane] : gate_w.bufs[0];
	id<MTLBuffer> u_qz_buf = ug.has_qzeros ? u_ref.bufs[2] : u_ref.bufs[0];
	id<MTLBuffer> u_gi_buf = ug.has_g_idx ? u_ref.bufs[ug.gidx_plane] : u_ref.bufs[0];

	MetalMoeGroupedAwqGptqParams gp{};
	gp.g_w_stride = gate_w.expert_stride[0];
	gp.g_s_stride = gate_w.expert_stride[1];
	gp.g_qz_stride = gg.has_qzeros ? gate_w.expert_stride[2] : 0u;
	gp.g_gi_stride = gg.has_g_idx ? gate_w.expert_stride[gg.gidx_plane] : 0u;
	gp.u_w_stride = u_ref.expert_stride[0];
	gp.u_s_stride = u_ref.expert_stride[1];
	gp.u_qz_stride = ug.has_qzeros ? u_ref.expert_stride[2] : 0u;
	gp.u_gi_stride = ug.has_g_idx ? u_ref.expert_stride[ug.gidx_plane] : 0u;
	gp.K = d_model;
	gp.R = d_ff_exp;
	gp.fused_gate_up = fused_gate_up ? 1u : 0u;
	gp.g_R = gate_w.R;
	gp.g_kind = gg.kind;
	gp.g_bits = gg.bits;
	gp.g_group_size = gg.gs;
	gp.g_n_groups = gg.ng;
	gp.g_scale_dtype = gg.scale_dtype;
	gp.g_has_qzeros = gg.has_qzeros ? 1u : 0u;
	gp.g_zero_plus_one = gg.zero_plus_one ? 1u : 0u;
	gp.g_has_g_idx = gg.has_g_idx ? 1u : 0u;
	gp.u_R = u_ref.R;
	gp.u_kind = ug.kind;
	gp.u_bits = ug.bits;
	gp.u_group_size = ug.gs;
	gp.u_n_groups = ug.ng;
	gp.u_scale_dtype = ug.scale_dtype;
	gp.u_has_qzeros = ug.has_qzeros ? 1u : 0u;
	gp.u_zero_plus_one = ug.zero_plus_one ? 1u : 0u;
	gp.u_has_g_idx = ug.has_g_idx ? 1u : 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:g_qz_buf offset:0 atIndex:3];
	[enc setBuffer:g_gi_buf offset:0 atIndex:4];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:5];
	[enc setBuffer:u_ref.bufs[1] offset:0 atIndex:6];
	[enc setBuffer:u_qz_buf offset:0 atIndex:7];
	[enc setBuffer:u_gi_buf offset:0 atIndex:8];
	[enc setBuffer:tile_map offset:0 atIndex:9];
	[enc setBuffer:sorted_act offset:0 atIndex:10];
	[enc setBytes:&gp length:sizeof(gp) atIndex:11];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int awq_gptq_mtl_encode_moe_grouped_down(const void *raw, id<MTLComputeCommandEncoder> enc,
                                         id<MTLBuffer> sorted_act, const MetalExpertWeight &down_w,
                                         id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                         id<MTLBuffer> sorted_out, uint32_t d_ff_exp,
                                         uint32_t d_model, MatmulPath matmul_path,
                                         uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const AwqGptqMetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>([indirect_args length]) < sizeof(MetalMoeIndirectArgs))
		return -EINVAL;
	if (down_w.n_experts == 0u || !awq_gptq_mtl_supports_expert_weight(raw, down_w) ||
	    down_w.bufs[0] == nil || down_w.bufs[1] == nil)
		return -EINVAL;
	AwqGptqGeom dg;
	if (!awq_gptq_mtl_geom(down_w, dg))
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	KernelClass cls = KernelClass::Scalar;
	const int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	id<MTLComputePipelineState> pso = (cls == KernelClass::Mpp) ? st->pso_moe_grouped_down_mpp
	                                                            : st->pso_moe_grouped_down_mma;
	if (cls == KernelClass::Scalar || pso == nil)
		return -ENOTSUP;

	id<MTLBuffer> d_qz_buf = dg.has_qzeros ? down_w.bufs[2] : down_w.bufs[0];
	id<MTLBuffer> d_gi_buf = dg.has_g_idx ? down_w.bufs[dg.gidx_plane] : down_w.bufs[0];

	MetalMoeGroupedAwqGptqParams gp{};
	gp.g_w_stride = down_w.expert_stride[0];
	gp.g_s_stride = down_w.expert_stride[1];
	gp.g_qz_stride = dg.has_qzeros ? down_w.expert_stride[2] : 0u;
	gp.g_gi_stride = dg.has_g_idx ? down_w.expert_stride[dg.gidx_plane] : 0u;
	gp.K = d_ff_exp;
	gp.R = d_model;
	gp.fused_gate_up = 0u;
	gp.g_R = down_w.R;
	gp.g_kind = dg.kind;
	gp.g_bits = dg.bits;
	gp.g_group_size = dg.gs;
	gp.g_n_groups = dg.ng;
	gp.g_scale_dtype = dg.scale_dtype;
	gp.g_has_qzeros = dg.has_qzeros ? 1u : 0u;
	gp.g_zero_plus_one = dg.zero_plus_one ? 1u : 0u;
	gp.g_has_g_idx = dg.has_g_idx ? 1u : 0u;

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:down_w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:d_qz_buf offset:0 atIndex:3];
	[enc setBuffer:d_gi_buf offset:0 atIndex:4];
	[enc setBuffer:tile_map offset:0 atIndex:5];
	[enc setBuffer:sorted_out offset:0 atIndex:6];
	[enc setBytes:&gp length:sizeof(gp) atIndex:7];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, down));
	return 0;
}

const MetalQuantOps kAwqGptqMetalOps = {
	WeightFormat::AwqGptq,
	"awq_gptq",
	&awq_gptq_mtl_init_pipelines,
	&awq_gptq_mtl_release_pipelines,
	&awq_gptq_mtl_validate_bundle,
	&awq_gptq_mtl_supports_weight,
	&awq_gptq_mtl_supports_expert_weight,
	&awq_gptq_mtl_encode_embed,
	&awq_gptq_mtl_encode_matmul,
	&awq_gptq_mtl_encode_moe_gate_up,
	&awq_gptq_mtl_encode_moe_down,
	&awq_gptq_mtl_encode_moe_grouped_gate_up,
	&awq_gptq_mtl_encode_moe_grouped_down,
};

} /* namespace */

const MetalQuantOps &metal_awq_gptq_quant_ops()
{
	return kAwqGptqMetalOps;
}

void *metal_awq_gptq_state_create()
{
	return new AwqGptqMetalState();
}

void metal_awq_gptq_state_destroy(void *state)
{
	delete static_cast<AwqGptqMetalState *>(state);
}

} /* namespace cinder */
