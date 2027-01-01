/*
 * Cinder: backend/metal/quant/metal_quant_gguf.mm
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::GgmlBlock (1-2 planes, 26 GGML
 * block types): pipeline lifecycle, bundle/weight validation, embedding lookup,
 * dense matmul, and block-sparse matmul (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_gguf.h"
#include "backend/metal/quant/metal_quant_gguf_internal.h"
#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "quant/quant_format.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace cinder
{
namespace metal_quant_internal
{
namespace
{

/* Kernel-name suffix of every GGML type, in canonical ggml_type_index() order. */
const char *const kGgmlVariantNames[kGgmlVariants] = {
	"f32",     "f16",   "bf16",   "q4_0",  "q4_1",   "q5_0",  "q5_1",  "q8_0",    "q4_k",
	"q5_k",    "q6_k",  "iq4_nl", "mxfp4", "nvfp4",  "q2_k",  "q3_k",  "iq2_xxs", "iq2_xs",
	"iq3_xxs", "iq1_s", "iq3_s",  "iq2_s", "iq4_xs", "iq1_m", "tq1_0", "tq2_0",
};

void ggml_release_pipelines(void *raw)
{
	auto *st = static_cast<GgmlMetalState *>(raw);
	if (!st)
		return;
	release_pso(st->pso_embed);
	release_pso(st->pso_moe_gu_generic);
	release_pso(st->pso_matmul_blocks);
	for (size_t v = 0u; v < kGgmlVariants; v++) {
		release_pso(st->pso_matmul[v]);
		release_pso(st->pso_moe_gu[v]);
		release_pso(st->pso_moe_down[v]);
		release_pso(st->pso_moe_gu_situ[v]);
		release_pso(st->pso_moe_grouped_gu_situ_mma[v]);
		release_pso(st->pso_moe_grouped_gu_situ_mpp[v]);
		st->mma[v].release();
		st->mpp[v].release();
	}
	if (st->dummy_one_buf != nil) {
		[st->dummy_one_buf release];
		st->dummy_one_buf = nil;
	}
	st->have_mpp = false;
}

int ggml_init_pipelines(void *raw, id<MTLDevice> device, id<MTLLibrary> library,
                        id<MTLLibrary> metal4_library)
{
	auto *st = static_cast<GgmlMetalState *>(raw);
	if (!st || device == nil || library == nil)
		return -EINVAL;
	ggml_release_pipelines(st);
	st->pso_embed = make_pso(device, library, "embed_lookup");
	st->pso_moe_gu_generic = make_pso(device, library, "moe_gate_up_swiglu_generic");
	st->pso_matmul_blocks = make_pso(device, library, "matmul_ggml_blocks");
	if (st->pso_embed == nil || st->pso_moe_gu_generic == nil || st->pso_matmul_blocks == nil) {
		ggml_release_pipelines(st);
		return -EINVAL;
	}
	for (size_t v = 0u; v < kGgmlVariants; v++) {
		char name[96];
		std::snprintf(name, sizeof(name), "matmul_%s", kGgmlVariantNames[v]);
		st->pso_matmul[v] = make_pso(device, library, name);
		std::snprintf(name, sizeof(name), "moe_gate_up_swiglu_%s", kGgmlVariantNames[v]);
		st->pso_moe_gu[v] = make_pso(device, library, name);
		std::snprintf(name, sizeof(name), "moe_down_weighted_reduce_%s",
		              kGgmlVariantNames[v]);
		st->pso_moe_down[v] = make_pso(device, library, name);
		std::snprintf(name, sizeof(name), "moe_gate_up_situ_%s", kGgmlVariantNames[v]);
		st->pso_moe_gu_situ[v] = make_pso(device, library, name);
		std::snprintf(name, sizeof(name), "moe_grouped_gate_up_situ_%s_mma",
		              kGgmlVariantNames[v]);
		st->pso_moe_grouped_gu_situ_mma[v] = make_pso(device, library, name);
		if (metal4_library != nil) {
			std::snprintf(name, sizeof(name), "moe_grouped_gate_up_situ_%s_mpp",
			              kGgmlVariantNames[v]);
			st->pso_moe_grouped_gu_situ_mpp[v] = make_pso(device, metal4_library, name);
		}
		if (st->pso_matmul[v] == nil || st->pso_moe_gu[v] == nil ||
		    st->pso_moe_down[v] == nil || st->pso_moe_gu_situ[v] == nil ||
		    st->pso_moe_grouped_gu_situ_mma[v] == nil ||
		    !make_matrix_core_set(device, library, kGgmlVariantNames[v], "mma",
		                          st->mma[v]) ||
		    (metal4_library != nil &&
		     (st->pso_moe_grouped_gu_situ_mpp[v] == nil ||
		      !make_matrix_core_set(device, metal4_library, kGgmlVariantNames[v], "mpp",
		                            st->mpp[v])))) {
			ggml_release_pipelines(st);
			return -EINVAL;
		}
	}
	const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
	st->dummy_one_buf = [device newBufferWithBytes:ones
						length:sizeof(ones)
					       options:MTLResourceStorageModeShared];
	if (st->dummy_one_buf == nil) {
		ggml_release_pipelines(st);
		return -ENOMEM;
	}
	st->have_mpp = (metal4_library != nil);
	return 0;
}

id<MTLComputePipelineState> ggml_matmul_pso(const GgmlMetalState *st, GgmlType t)
{
	const int v = ggml_type_index(t);
	return (v >= 0) ? st->pso_matmul[v] : nil;
}

int ggml_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if ((wb.format_flags & ~kGgmlKnownFlagsMask) != 0u)
		return -EINVAL;
	const bool has_s = ggml_has_global_scale(wb.format_flags);
	const uint32_t expected_planes = has_s ? 2u : 1u;
	if (wb.n_planes != expected_planes || K == 0u || R == 0u ||
	    wb.planes[0].layout != PlaneLayout::RowMajor || wb.planes[0].tile_row_phase != 0u)
		return -EINVAL;
	if (!ggml_type_supported(wb.ggml_type))
		return -ENOTSUP;
	const size_t min_rb = ggml_row_nbytes(wb.ggml_type, K);
	if (min_rb == 0u || static_cast<size_t>(wb.planes[0].row_bytes) < min_rb)
		return -EINVAL;
	if (is_expert) {
		uint64_t min_str = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
		                           static_cast<uint64_t>(wb.planes[0].row_bytes), &min_str))
			return -EINVAL;
		if (wb.planes[0].expert_stride != 0u && wb.planes[0].expert_stride < min_str)
			return -EINVAL;
	}
	if (has_s) {
		const WeightPlane &sp = wb.planes[1];
		if (sp.dtype != PlaneDtype::F32 || sp.layout != PlaneLayout::InputVec ||
		    sp.row_bytes != 0u || sp.tile_row_phase != 0u)
			return -EINVAL;
		if (!is_expert) {
			if (sp.nbytes != 4u || sp.expert_stride != 0u)
				return -EINVAL;
		} else {
			if (sp.expert_stride == 0u) {
				if (sp.nbytes != 4u)
					return -EINVAL;
			} else if (sp.expert_stride == 4u) {
				if (sp.nbytes < 4u || (sp.nbytes % 4u) != 0u)
					return -EINVAL;
			} else {
				return -EINVAL;
			}
		}
		if (wb.materialized) {
			if (!sp.data)
				return -EINVAL;
			const size_t count = sp.nbytes / sizeof(float);
			for (size_t i = 0u; i < count; i++) {
				float v = 0.0f;
				std::memcpy(&v, sp.data + i * sizeof(float), sizeof(float));
				if (!std::isfinite(v))
					return -EINVAL;
			}
		}
	}
	return 0;
}

bool ggml_supports_weight(const void *raw, const MetalWeight &w)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || w.format != WeightFormat::GgmlBlock ||
	    (w.format_flags & ~kGgmlKnownFlagsMask) != 0u)
		return false;
	const bool has_s = ggml_has_global_scale(w.format_flags);
	const uint32_t expected_planes = has_s ? 2u : 1u;
	if (w.n_planes != expected_planes || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.tile_row_phase[0] != 0u || w.bufs[0] == nil || w.K == 0u ||
	    ggml_matmul_pso(st, w.type) == nil)
		return false;
	const size_t min_rb = ggml_row_nbytes(w.type, w.K);
	if (min_rb == 0u || static_cast<size_t>(w.row_bytes[0]) < min_rb)
		return false;
	if (has_s) {
		if (w.plane_dtypes[1] != PlaneDtype::F32 ||
		    w.plane_layouts[1] != PlaneLayout::InputVec || w.row_bytes[1] != 0u ||
		    w.tile_row_phase[1] != 0u || w.bufs[1] == nil ||
		    static_cast<size_t>([w.bufs[1] length]) < 4u ||
		    (w.plane_bytes[1] != 0u && w.plane_bytes[1] != 4u))
			return false;
	}
	return true;
}

int ggml_encode_embed(const void *raw, id<MTLComputeCommandEncoder> enc, const MetalWeight &emb,
                      const int32_t *token_ids_inline, id<MTLBuffer> token_ids_buf,
                      id<MTLBuffer> out_buf, uint32_t n_tokens, uint32_t d_model)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || st->pso_embed == nil || enc == nil || out_buf == nil || n_tokens == 0u ||
	    d_model == 0u || d_model != emb.K || !ggml_supports_weight(raw, emb))
		return -EINVAL;
	if (!token_ids_inline && token_ids_buf == nil)
		return -EINVAL;
	if (token_ids_inline && static_cast<uint64_t>(n_tokens) * sizeof(int32_t) > 4096u)
		return -EINVAL;

	EmbedParams p{};
	p.n_tokens = n_tokens;
	p.d_model = d_model;
	p.row_bytes = emb.row_bytes[0];
	p.ggml_type = static_cast<uint32_t>(emb.type);
	p.has_scale = ggml_has_global_scale(emb.format_flags) ? 1u : 0u;
	id<MTLBuffer> sbuf = (p.has_scale != 0u) ? emb.bufs[1] : st->dummy_one_buf;
	if (sbuf == nil)
		return -ENOTSUP;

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
	[enc setBuffer:sbuf offset:0 atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return 0;
}

int ggml_encode_matmul(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                       size_t x_byte_offset, uint32_t n_tokens, const MetalWeight &w,
                       id<MTLBuffer> bias, id<MTLBuffer> dummy_buf, id<MTLBuffer> y,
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
		const int src =
			select_dense_kernel_class(matmul_path, n_tokens, w.R,
		                                  /*min_mc_small_r=*/65u,
		                                  /*min_mc_large_r=*/32u, st->have_mpp, cls);
		if (src != 0)
			return src;
	}

	id<MTLComputePipelineState> pso = nil;
	if (cls == KernelClass::Scalar) {
		pso = ggml_matmul_pso(st, w.type);
	} else {
		const int v = ggml_type_index(w.type);
		if (v < 0)
			return -ENOTSUP;
		pso = ((cls == KernelClass::Mpp) ? st->mpp : st->mma)[v].matmul;
	}
	if (pso == nil)
		return -ENOTSUP;

	MatmulParams p{};
	p.n_tokens = n_tokens;
	p.K = w.K;
	p.R = w.R;
	p.row_bytes = w.row_bytes[0];
	p.has_bias = (bias != nil) ? 1u : 0u;
	p.has_scale = ggml_has_global_scale(w.format_flags) ? 1u : 0u;
	id<MTLBuffer> sbuf = (p.has_scale != 0u)
	                             ? w.bufs[1]
	                             : (st->dummy_one_buf != nil ? st->dummy_one_buf : dummy_buf);

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:(bias != nil ? bias : dummy_buf) offset:0 atIndex:2];
	[enc setBuffer:y offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];
	[enc setBuffer:sbuf offset:0 atIndex:5];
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

int ggml_encode_matmul_blocks(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                              uint32_t n_tokens, const MetalWeight &w, id<MTLBuffer> dummy_buf,
                              id<MTLBuffer> y, uint32_t y_stride_floats, uint32_t n_blocks,
                              id<MTLBuffer> block_flags, id<MTLBuffer> block_ids,
                              id<MTLBuffer> block_counts, uint32_t max_hot_blocks, bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || x == nil || y == nil || dummy_buf == nil)
		return -EINVAL;
	if (use_ids && (block_ids == nil || block_counts == nil || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (block_flags == nil || n_blocks == 0u))
		return -EINVAL;
	if (st->pso_matmul_blocks == nil)
		return -ENOTSUP;
	if (!ggml_supports_weight(raw, w))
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
	p.qtype = static_cast<uint32_t>(w.type);
	p.flags = ggml_has_global_scale(w.format_flags) ? 1u : 0u;

	id<MTLBuffer> flags_buf = (block_flags != nil) ? block_flags : dummy_buf;
	id<MTLBuffer> ids_buf = (block_ids != nil) ? block_ids : dummy_buf;
	id<MTLBuffer> counts_buf = (block_counts != nil) ? block_counts : dummy_buf;
	id<MTLBuffer> gs_buf = (p.flags != 0u)
	                               ? w.bufs[1]
	                               : (st->dummy_one_buf != nil ? st->dummy_one_buf : dummy_buf);

	[enc setComputePipelineState:st->pso_matmul_blocks];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:y offset:0 atIndex:2];
	[enc setBuffer:flags_buf offset:0 atIndex:3];
	[enc setBuffer:ids_buf offset:0 atIndex:4];
	[enc setBuffer:counts_buf offset:0 atIndex:5];
	[enc setBuffer:gs_buf offset:0 atIndex:6];
	[enc setBytes:&p length:sizeof(p) atIndex:7];

	const uint32_t grid_blocks = use_ids ? max_hot_blocks : n_blocks;
	[enc dispatchThreadgroups:MTLSizeMake(grid_blocks * 32u, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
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
	nullptr, /* supports_grouped_moe_layer */
	nullptr, /* max_grouped_moe_rows */
	&ggml_encode_matmul_blocks,
};

} /* namespace */

id<MTLComputePipelineState> ggml_moe_gu_pso(const GgmlMetalState *st, GgmlType t)
{
	const int v = ggml_type_index(t);
	return (v >= 0) ? st->pso_moe_gu[v] : nil;
}

id<MTLComputePipelineState> ggml_moe_down_pso(const GgmlMetalState *st, GgmlType t)
{
	const int v = ggml_type_index(t);
	return (v >= 0) ? st->pso_moe_down[v] : nil;
}

bool ggml_supports_expert_weight(const void *raw, const MetalExpertWeight &w)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || w.format != WeightFormat::GgmlBlock ||
	    (w.format_flags & ~kGgmlKnownFlagsMask) != 0u)
		return false;
	if (ggml_moe_down_pso(st, w.type) == nil)
		return false;
	const bool has_s = ggml_has_global_scale(w.format_flags);
	const uint32_t expected_planes = has_s ? 2u : 1u;
	const size_t min_rb = ggml_row_nbytes(w.type, w.K);
	uint64_t min_stride = 0u;
	if (w.n_planes != expected_planes || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.K == 0u || w.R == 0u || min_rb == 0u ||
	    static_cast<size_t>(w.row_bytes[0]) < min_rb ||
	    __builtin_mul_overflow(static_cast<uint64_t>(w.R),
	                           static_cast<uint64_t>(w.row_bytes[0]), &min_stride) ||
	    w.expert_stride[0] < min_stride)
		return false;
	if (has_s) {
		if (w.plane_dtypes[1] != PlaneDtype::F32 ||
		    w.plane_layouts[1] != PlaneLayout::InputVec || w.row_bytes[1] != 0u ||
		    (w.expert_stride[1] != 0u && w.expert_stride[1] != 4u))
			return false;
		if (w.n_experts > 0u) {
			const size_t need = (w.expert_stride[1] == 4u)
			                            ? static_cast<size_t>(w.n_experts) * 4u
			                            : 4u;
			if (w.bufs[1] == nil || [w.bufs[1] length] < need)
				return false;
		}
	}
	return (w.n_experts == 0u) || (w.bufs[0] != nil);
}

} /* namespace metal_quant_internal */

const MetalQuantOps &ggml_metal_ops()
{
	return metal_quant_internal::kGgmlMetalOps;
}

void *ggml_metal_state_create()
{
	return new metal_quant_internal::GgmlMetalState();
}

void ggml_metal_state_destroy(void *state)
{
	delete static_cast<metal_quant_internal::GgmlMetalState *>(state);
}

} /* namespace cinder */
