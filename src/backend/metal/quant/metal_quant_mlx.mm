/*
 * Cinder: backend/metal/quant/metal_quant_mlx.mm
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::MlxAffine (zero-copy 3-plane):
 * pipeline lifecycle, bundle/weight validation, embedding lookup, dense
 * matmul, and block-sparse matmul (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_mlx.h"
#include "backend/metal/quant/metal_quant_mlx_internal.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "quant/quant_format.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace cinder
{
namespace metal_quant_internal
{
namespace
{

/* Kernel-name suffix of every bit-width variant, in mlx_affine_bits_variant() order. */
const char *const kMlxVariantNames[kMlxVariants] = {
	"mlx_q2", "mlx_q3", "mlx_q4", "mlx_q5", "mlx_q6", "mlx_q8",
};

void mlx_release_pipelines(void *raw)
{
	auto *st = static_cast<MlxMetalState *>(raw);
	if (!st)
		return;
	release_pso(st->pso_embed);
	release_pso(st->pso_moe_gu_generic);
	release_pso(st->pso_matmul_blocks);
	for (size_t v = 0u; v < kMlxVariants; v++) {
		release_pso(st->pso_matmul[v]);
		release_pso(st->pso_moe_gu[v]);
		release_pso(st->pso_moe_down[v]);
		st->mma[v].release();
		st->mpp[v].release();
	}
	st->have_mpp = false;
}

int mlx_init_pipelines(void *raw, id<MTLDevice> device, id<MTLLibrary> library,
                       id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<MlxMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	mlx_release_pipelines(st);
	st->pso_embed = make_pso(device, library, "embed_lookup_mlx");
	st->pso_moe_gu_generic = make_pso(device, library, "moe_gate_up_swiglu_mlx_generic");
	st->pso_matmul_blocks = make_pso(device, library, "matmul_mlx_blocks");
	if (st->pso_embed == nil || st->pso_moe_gu_generic == nil || st->pso_matmul_blocks == nil) {
		mlx_release_pipelines(st);
		return -EINVAL;
	}
	for (size_t v = 0u; v < kMlxVariants; v++) {
		char name[128];
		std::snprintf(name, sizeof(name), "matmul_%s", kMlxVariantNames[v]);
		st->pso_matmul[v] = make_pso(device, library, name);
		std::snprintf(name, sizeof(name), "moe_gate_up_swiglu_%s", kMlxVariantNames[v]);
		st->pso_moe_gu[v] = make_pso(device, library, name);
		std::snprintf(name, sizeof(name), "moe_down_weighted_reduce_%s",
		              kMlxVariantNames[v]);
		st->pso_moe_down[v] = make_pso(device, library, name);
		if (st->pso_matmul[v] == nil || st->pso_moe_gu[v] == nil ||
		    st->pso_moe_down[v] == nil ||
		    !make_matrix_core_set(device, library, kMlxVariantNames[v], "mma",
		                          st->mma[v]) ||
		    (metal4_library != nil &&
		     !make_matrix_core_set(device, metal4_library, kMlxVariantNames[v], "mpp",
		                           st->mpp[v]))) {
			mlx_release_pipelines(st);
			return -EINVAL;
		}
	}
	st->have_mpp = (metal4_library != nil);
	return 0;
}

bool mlx_quant_params_valid(uint32_t bits, uint32_t gs, uint32_t K)
{
	return mlx_affine_bits_supported(bits) && mlx_affine_group_size_supported(gs) && K > 0u &&
	       (K % gs) == 0u;
}

bool mlx_planes_geometry_valid(uint32_t bits, uint32_t gs, uint32_t K,
                               const PlaneDtype (&dtypes)[kMaxWeightPlanes],
                               const uint32_t (&row_bytes)[kMaxWeightPlanes])
{
	if (!mlx_quant_params_valid(bits, gs, K))
		return false;
	if (dtypes[0] != PlaneDtype::U32 || !plane_dtype_is_float(dtypes[1]) ||
	    !plane_dtype_is_float(dtypes[2]))
		return false;
	const uint64_t eb0 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[0]));
	const uint64_t eb1 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
	const uint64_t eb2 = static_cast<uint64_t>(plane_dtype_bytes(dtypes[2]));
	if (eb0 == 0u || eb1 == 0u || eb2 == 0u)
		return false;
	uint64_t w_words = 0u;
	if (!mlx_affine_row_words(K, bits, w_words))
		return false;
	const uint64_t expected_w_rb = w_words * eb0;
	const uint64_t n_groups = static_cast<uint64_t>(K / gs);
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
	if (!mlx_affine_bits_supported(wb.bits) || !mlx_affine_group_size_supported(wb.group_size))
		return -ENOTSUP;

	PlaneDtype dtypes[kMaxWeightPlanes]{};
	uint32_t row_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < 3u; p++) {
		if (wb.planes[p].layout != PlaneLayout::RowMajor ||
		    wb.planes[p].tile_row_phase != 0u)
			return -EINVAL;
		dtypes[p] = wb.planes[p].dtype;
		row_bytes[p] = wb.planes[p].row_bytes;
	}
	if (!mlx_planes_geometry_valid(wb.bits, wb.group_size, K, dtypes, row_bytes))
		return -EINVAL;
	if (is_expert) {
		for (uint32_t p = 0u; p < 3u; p++) {
			const uint64_t eb = static_cast<uint64_t>(plane_dtype_bytes(dtypes[p]));
			uint64_t min_stride = 0u;
			if (eb == 0u || __builtin_mul_overflow(static_cast<uint64_t>(R),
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
	const int v = mlx_affine_bits_variant(w.bits);
	return st && v >= 0 && st->pso_matmul[v] != nil && w.format == WeightFormat::MlxAffine &&
	       w.n_planes == 3u && w.plane_layouts[0] == PlaneLayout::RowMajor &&
	       w.plane_layouts[1] == PlaneLayout::RowMajor &&
	       w.plane_layouts[2] == PlaneLayout::RowMajor && w.tile_row_phase[0] == 0u &&
	       w.tile_row_phase[1] == 0u && w.tile_row_phase[2] == 0u && w.bufs[0] != nil &&
	       w.bufs[1] != nil && w.bufs[2] != nil &&
	       mlx_planes_geometry_valid(w.bits, w.group_size, w.K, w.plane_dtypes, w.row_bytes);
}

int mlx_encode_embed(const void *raw, id<MTLComputeCommandEncoder> enc, const MetalWeight &emb,
                     const int32_t *token_ids_inline, id<MTLBuffer> token_ids_buf,
                     id<MTLBuffer> out_buf, uint32_t n_tokens, uint32_t d_model)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil || n_tokens == 0u ||
	    d_model == 0u || d_model != emb.K || !mlx_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline && static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	MlxEmbedParams p{};
	p.n_tokens = n_tokens;
	p.d_model = d_model;
	p.bits = emb.bits;
	p.group_size = emb.group_size;
	p.w_row_words = emb.row_bytes[0] >> 2;
	p.s_row_bytes = emb.row_bytes[1];
	p.b_row_bytes = emb.row_bytes[2];
	p.scale_dtype = static_cast<uint32_t>(emb.plane_dtypes[1]);
	p.bias_dtype = static_cast<uint32_t>(emb.plane_dtypes[2]);
	p.pad = 0u;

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

int mlx_encode_matmul(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                      size_t x_byte_offset, uint32_t n_tokens, const MetalWeight &w,
                      id<MTLBuffer> bias, id<MTLBuffer> dummy_buf, id<MTLBuffer> y,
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
	                                          /*min_mc_large_r=*/16u, st->have_mpp, cls);
	if (src != 0)
		return src;

	const int v = mlx_affine_bits_variant(w.bits);
	if (v < 0)
		return -ENOTSUP;
	id<MTLComputePipelineState> pso = nil;
	if (cls == KernelClass::Scalar)
		pso = st->pso_matmul[v];
	else
		pso = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v].matmul;
	if (pso == nil)
		return -ENOTSUP;

	MlxMatmulParams p{};
	p.n_tokens = n_tokens;
	p.K = w.K;
	p.R = w.R;
	p.w_row_words = w.row_bytes[0] >> 2;
	p.s_row_bytes = w.row_bytes[1];
	p.b_row_bytes = w.row_bytes[2];
	p.scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	p.bias_dtype = static_cast<uint32_t>(w.plane_dtypes[2]);
	p.has_bias = (bias != nil) ? 1u : 0u;
	p.group_size = w.group_size;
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

int mlx_encode_matmul_blocks(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                             uint32_t n_tokens, const MetalWeight &w, id<MTLBuffer> dummy_buf,
                             id<MTLBuffer> y, uint32_t y_stride_floats, uint32_t n_blocks,
                             id<MTLBuffer> block_flags, id<MTLBuffer> block_ids,
                             id<MTLBuffer> block_counts, uint32_t max_hot_blocks, bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil)
		return -EINVAL;
	if (use_ids && (block_ids == nil || block_counts == nil || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (block_flags == nil || n_blocks == 0u))
		return -EINVAL;
	if (st->pso_matmul_blocks == nil)
		return -ENOTSUP;
	if (!mlx_supports_weight(raw, w))
		return -EINVAL;

	MatmulBlocksParams p{};
	p.n_tokens = n_tokens;
	p.K = w.K;
	p.R = w.R;
	p.y_stride_floats = y_stride_floats;
	p.n_blocks = n_blocks;
	p.max_hot_blocks = max_hot_blocks;
	p.use_ids = use_ids ? 1u : 0u;
	p.w_row_bytes = w.row_bytes[0];
	p.s_row_bytes = w.row_bytes[1];
	p.b_row_bytes = w.row_bytes[2];
	p.bits = w.bits;
	p.group_size = w.group_size;
	p.scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	p.bias_dtype = static_cast<uint32_t>(w.plane_dtypes[2]);

	id<MTLBuffer> flags_buf = (block_flags != nil) ? block_flags : dummy_buf;
	id<MTLBuffer> ids_buf = (block_ids != nil) ? block_ids : dummy_buf;
	id<MTLBuffer> counts_buf = (block_counts != nil) ? block_counts : dummy_buf;

	[enc setComputePipelineState:st->pso_matmul_blocks];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:w.bufs[1] offset:0 atIndex:2];
	[enc setBuffer:w.bufs[2] offset:0 atIndex:3];
	[enc setBuffer:y offset:0 atIndex:4];
	[enc setBuffer:flags_buf offset:0 atIndex:5];
	[enc setBuffer:ids_buf offset:0 atIndex:6];
	[enc setBuffer:counts_buf offset:0 atIndex:7];
	[enc setBytes:&p length:sizeof(p) atIndex:8];

	const uint32_t grid_blocks = use_ids ? max_hot_blocks : n_blocks;
	[enc dispatchThreadgroups:MTLSizeMake(grid_blocks * 32u, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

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
	nullptr, /* encode_moe_gate_up_situ */
	nullptr, /* encode_moe_grouped_gate_up_situ */
	&mlx_supports_grouped_moe_layer,
	nullptr, /* max_grouped_moe_rows */
	&mlx_encode_matmul_blocks,
};

} /* namespace */

bool mlx_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || w.format != WeightFormat::MlxAffine)
		return false;
	const int v = mlx_affine_bits_variant(w.bits);
	if (v < 0 || st->pso_moe_down[v] == nil || st->pso_moe_gu[v] == nil)
		return false;
	if (w.n_planes != 3u || w.R == 0u || w.plane_layouts[0] != PlaneLayout::RowMajor ||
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
		    w.expert_stride[p] < min_stride || (w.expert_stride[p] % eb) != 0u)
			return false;
	}
	return true;
}

} /* namespace metal_quant_internal */

const MetalQuantOps &mlx_metal_ops()
{
	return metal_quant_internal::kMlxMetalOps;
}

void *mlx_metal_state_create()
{
	return new metal_quant_internal::MlxMetalState();
}

void mlx_metal_state_destroy(void *state)
{
	delete static_cast<metal_quant_internal::MlxMetalState *>(state);
}

} /* namespace cinder */
