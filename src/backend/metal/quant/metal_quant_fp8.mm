/*
 * Cinder: backend/metal/quant/metal_quant_fp8.mm
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::Fp8Block2D (zero-copy
 * 2-plane FP8): pipeline lifecycle, scale-plane metrics, bundle/weight
 * validation, embedding lookup, dense matmul, and block-sparse matmul
 * (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_fp8.h"
#include "backend/metal/quant/metal_quant_fp8_internal.h"
#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cinder
{
namespace metal_quant_internal
{
namespace
{

struct Fp8PsoSpec {
	const char *name;
	id<MTLComputePipelineState> Fp8MetalState::*slot;
};

const Fp8PsoSpec kFp8PsoSpecs[] = {
	{"embed_lookup_fp8", &Fp8MetalState::pso_embed},
	{"matmul_fp8_gemv", &Fp8MetalState::pso_gemv},
	{"matmul_fp8_gemm", &Fp8MetalState::pso_gemm},
	{"matmul_fp8_blocks", &Fp8MetalState::pso_matmul_blocks},
	{"moe_gate_up_swiglu_fp8", &Fp8MetalState::pso_moe_gu},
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

int fp8_init_pipelines(void *raw, id<MTLDevice> device, id<MTLLibrary> library,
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

int fp8_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.ggml_type != GgmlType::Unknown || wb.n_planes != 2u || wb.bits != 8u || K == 0u ||
	    R == 0u)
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
	if (!fp8_scale_plane_metrics(p1.dtype, p1.layout, p1.row_bytes, p1.tile_r, p1.tile_k,
	                             p1.tile_row_phase, K, R, is_expert, layout_code,
	                             scale_row_elems, min_s))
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
	    w.n_planes != 2u || w.bits != 8u || w.K == 0u || w.R == 0u || w.bufs[0] == nil ||
	    w.bufs[1] == nil)
		return false;
	if (w.plane_dtypes[0] != PlaneDtype::F8E4M3 ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor || w.tile_row_phase[0] != 0u ||
	    w.row_bytes[0] != w.K)
		return false;
	uint64_t min_w = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(w.R), static_cast<uint64_t>(w.K),
	                           &min_w) ||
	    min_w == 0u || static_cast<uint64_t>([w.bufs[0] length]) < min_w)
		return false;

	uint32_t layout_code = 0u, scale_row_elems = 0u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(w.plane_dtypes[1], w.plane_layouts[1], w.row_bytes[1],
	                             w.tile_r[1], w.tile_k[1], w.tile_row_phase[1], w.K, w.R,
	                             /*is_expert=*/false, layout_code, scale_row_elems, min_s))
		return false;
	return static_cast<uint64_t>([w.bufs[1] length]) >= min_s;
}

int fp8_encode_embed(const void *raw, id<MTLComputeCommandEncoder> enc, const MetalWeight &emb,
                     const int32_t *token_ids_inline, id<MTLBuffer> token_ids_buf,
                     id<MTLBuffer> out_buf, uint32_t n_tokens, uint32_t d_model)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil || n_tokens == 0u ||
	    d_model == 0u || d_model != emb.K || !fp8_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline && static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	uint32_t layout_code = 0u, scale_row_elems = 1u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(emb.plane_dtypes[1], emb.plane_layouts[1], emb.row_bytes[1],
	                             emb.tile_r[1], emb.tile_k[1], emb.tile_row_phase[1], emb.K,
	                             emb.R, /*is_expert=*/false, layout_code, scale_row_elems,
	                             min_s))
		return -EINVAL;

	const bool is_tiled = (emb.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalFp8EmbedParams p{};
	p.d_model = d_model;
	p.n_tokens = n_tokens;
	p.vocab_size = emb.R;
	p.scale_dtype = static_cast<uint32_t>(emb.plane_dtypes[1]);
	p.scale_layout = layout_code;
	p.tile_r = is_tiled ? emb.tile_r[1] : 1u;
	p.tile_k = is_tiled ? emb.tile_k[1] : 1u;
	p.scale_row_elems = scale_row_elems;
	p.tile_row_phase = is_tiled ? emb.tile_row_phase[1] : 0u;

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

int fp8_encode_matmul(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                      size_t x_byte_offset, uint32_t n_tokens, const MetalWeight &w,
                      id<MTLBuffer> bias, id<MTLBuffer> dummy_buf, id<MTLBuffer> y,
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
	                                          /*min_mc_large_r=*/16u, st->have_mpp, cls);
	if (src != 0)
		return src;

	uint32_t layout_code = 0u, scale_row_elems = 1u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(w.plane_dtypes[1], w.plane_layouts[1], w.row_bytes[1],
	                             w.tile_r[1], w.tile_k[1], w.tile_row_phase[1], w.K, w.R,
	                             /*is_expert=*/false, layout_code, scale_row_elems, min_s))
		return -EINVAL;

	const bool is_tiled = (w.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalFp8MatmulParams p{};
	p.K = w.K;
	p.R = w.R;
	p.n_tokens = n_tokens;
	p.has_bias = (bias != nil) ? 1u : 0u;
	p.scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	p.scale_layout = layout_code;
	p.tile_r = is_tiled ? w.tile_r[1] : 1u;
	p.tile_k = is_tiled ? w.tile_k[1] : 1u;
	p.scale_row_elems = scale_row_elems;
	p.tile_row_phase = is_tiled ? w.tile_row_phase[1] : 0u;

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

int fp8_encode_matmul_blocks(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                             uint32_t n_tokens, const MetalWeight &w, id<MTLBuffer> dummy_buf,
                             id<MTLBuffer> y, uint32_t y_stride_floats, uint32_t n_blocks,
                             id<MTLBuffer> block_flags, id<MTLBuffer> block_ids,
                             id<MTLBuffer> block_counts, uint32_t max_hot_blocks, bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil)
		return -EINVAL;
	if (use_ids && (block_ids == nil || block_counts == nil || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (block_flags == nil || n_blocks == 0u))
		return -EINVAL;
	if (st->pso_matmul_blocks == nil)
		return -ENOTSUP;
	if (!fp8_supports_weight(raw, w))
		return -EINVAL;

	uint32_t layout_code = 0u, scale_row_elems = 1u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(w.plane_dtypes[1], w.plane_layouts[1], w.row_bytes[1],
	                             w.tile_r[1], w.tile_k[1], w.tile_row_phase[1], w.K, w.R,
	                             /*is_expert=*/false, layout_code, scale_row_elems, min_s))
		return -EINVAL;

	const bool is_tiled = (w.plane_layouts[1] == PlaneLayout::Tiled2D);
	MatmulBlocksParams p{};
	p.n_tokens = n_tokens;
	p.K = w.K;
	p.R = w.R;
	p.y_stride_floats = y_stride_floats;
	p.n_blocks = n_blocks;
	p.max_hot_blocks = max_hot_blocks;
	p.use_ids = use_ids ? 1u : 0u;
	p.w_row_bytes = w.row_bytes[0];
	p.scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	p.scale_layout = layout_code;
	p.tile_r = is_tiled ? w.tile_r[1] : 1u;
	p.tile_k = is_tiled ? w.tile_k[1] : 1u;
	p.scale_row_elems = scale_row_elems;
	p.tile_row_phase = is_tiled ? w.tile_row_phase[1] : 0u;

	id<MTLBuffer> flags_buf = (block_flags != nil) ? block_flags : dummy_buf;
	id<MTLBuffer> ids_buf = (block_ids != nil) ? block_ids : dummy_buf;
	id<MTLBuffer> counts_buf = (block_counts != nil) ? block_counts : dummy_buf;

	[enc setComputePipelineState:st->pso_matmul_blocks];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:y offset:0 atIndex:3];
	[enc setBuffer:flags_buf offset:0 atIndex:4];
	[enc setBuffer:ids_buf offset:0 atIndex:5];
	[enc setBuffer:counts_buf offset:0 atIndex:6];
	[enc setBytes:&p length:sizeof(p) atIndex:7];

	const uint32_t grid_blocks = use_ids ? max_hot_blocks : n_blocks;
	[enc dispatchThreadgroups:MTLSizeMake(grid_blocks * 32u, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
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
	nullptr, /* encode_moe_gate_up_situ */
	nullptr, /* encode_moe_grouped_gate_up_situ */
	nullptr, /* supports_grouped_moe_layer */
	nullptr, /* max_grouped_moe_rows */
	&fp8_encode_matmul_blocks,
};

} /* namespace */

bool fp8_scale_plane_metrics(PlaneDtype dt, PlaneLayout layout, uint32_t row_bytes, uint16_t tile_r,
                             uint16_t tile_k, uint16_t tile_row_phase, uint32_t K, uint32_t R,
                             bool is_expert, uint32_t &out_layout_code,
                             uint32_t &out_scale_row_elems, uint64_t &out_min_bytes)
{
	out_layout_code = 0u;
	out_scale_row_elems = 1u;
	out_min_bytes = 0u;
	if (!plane_dtype_is_fp8_scale(dt) || K == 0u || R == 0u)
		return false;
	const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(dt));
	if (elem == 0u)
		return false;

	switch (layout) {
	case PlaneLayout::InputVec:
		if (tile_row_phase != 0u)
			return false;
		out_layout_code = 0u;
		out_scale_row_elems = 1u;
		out_min_bytes = elem;
		return true;

	case PlaneLayout::OutputVec: {
		if (tile_row_phase != 0u || static_cast<uint64_t>(row_bytes) != elem)
			return false;
		uint64_t need = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R), elem, &need) || need == 0u)
			return false;
		out_layout_code = 1u;
		out_scale_row_elems = 1u;
		out_min_bytes = need;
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
		if (sk == 0u || __builtin_mul_overflow(sk, elem, &expected_rb) ||
		    expected_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
		    static_cast<uint64_t>(row_bytes) != expected_rb)
			return false;
		const uint64_t eff_rows =
			static_cast<uint64_t>(R) + static_cast<uint64_t>(tile_row_phase);
		const uint64_t sr = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
		uint64_t need = 0u;
		if (sr == 0u || __builtin_mul_overflow(sr, expected_rb, &need) || need == 0u)
			return false;
		out_layout_code = 2u;
		out_scale_row_elems = static_cast<uint32_t>(sk);
		out_min_bytes = need;
		return true;
	}

	default:
		return false;
	}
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
	    w.plane_layouts[0] != PlaneLayout::RowMajor || w.row_bytes[0] != w.K)
		return false;
	uint64_t min_w = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(w.R), static_cast<uint64_t>(w.K),
	                           &min_w) ||
	    min_w == 0u || w.expert_stride[0] < min_w)
		return false;

	uint32_t layout_code = 0u, scale_row_elems = 0u;
	uint64_t min_s = 0u;
	if (!fp8_scale_plane_metrics(w.plane_dtypes[1], w.plane_layouts[1], w.row_bytes[1],
	                             w.tile_r[1], w.tile_k[1], /*tile_row_phase=*/0u, w.K, w.R,
	                             /*is_expert=*/true, layout_code, scale_row_elems, min_s))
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

} /* namespace metal_quant_internal */

const MetalQuantOps &fp8_metal_ops()
{
	return metal_quant_internal::kFp8MetalOps;
}

void *fp8_metal_state_create()
{
	return new metal_quant_internal::Fp8MetalState();
}

void fp8_metal_state_destroy(void *state)
{
	delete static_cast<metal_quant_internal::Fp8MetalState *>(state);
}

} /* namespace cinder */
