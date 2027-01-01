/*
 * Cinder: backend/metal/quant/metal_quant_gguf_moe.mm
 *
 * Metal 3.1 / Metal 4 MoE dispatch encoders for WeightFormat::GgmlBlock
 * (per-token and grouped SwiGLU / Inkling 2 SiTU MoE)
 * (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/quant/metal_quant_gguf_internal.h"
#include "core/engine_options.h"
#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "quant/quant_format.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cinder::metal_quant_internal
{

int ggml_encode_moe_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                            const MetalExpertWeight &gate_w, const MetalExpertWeight &up_w,
                            bool fused_gate_up, id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
                            uint32_t n_tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp,
                            uint32_t exp_start, uint32_t exp_end)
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
	if (exp_start >= exp_end || (exp_end - exp_start) > gate_w.n_experts ||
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
	gp.up_exp_stride = u_ref.expert_stride[0];
	gp.up_base_offset =
		fused_gate_up ? (static_cast<uint64_t>(d_ff_exp) * gate_w.row_bytes[0]) : 0u;
	gp.n_tokens = n_tokens;
	gp.top_k = top_k;
	gp.d_model = d_model;
	gp.d_ff_exp = d_ff_exp;
	gp.gate_row_bytes = gate_w.row_bytes[0];
	gp.up_row_bytes = u_ref.row_bytes[0];
	gp.exp_start = exp_start;
	gp.exp_end = exp_end;
	gp.gate_type = static_cast<uint32_t>(gate_w.type);
	gp.up_type = static_cast<uint32_t>(u_ref.type);
	gp.g_has_scale = ggml_has_global_scale(gate_w.format_flags) ? 1u : 0u;
	gp.g_scale_stride_elems = (gp.g_has_scale != 0u && gate_w.expert_stride[1] >= 4u) ? 1u : 0u;
	gp.u_has_scale = ggml_has_global_scale(u_ref.format_flags) ? 1u : 0u;
	gp.u_scale_stride_elems = (gp.u_has_scale != 0u && u_ref.expert_stride[1] >= 4u) ? 1u : 0u;

	id<MTLComputePipelineState> pso = (gate_w.type == u_ref.type)
	                                          ? ggml_moe_gu_pso(st, gate_w.type)
	                                          : st->pso_moe_gu_generic;
	if (pso == nil || st->dummy_one_buf == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:2];
	[enc setBuffer:expert_ids offset:0 atIndex:3];
	[enc setBuffer:moe_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];
	[enc setBuffer:(gp.g_has_scale != 0u ? gate_w.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:6];
	[enc setBuffer:(gp.u_has_scale != 0u ? u_ref.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:7];
	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_down(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> moe_act,
                         const MetalExpertWeight &down_w, id<MTLBuffer> expert_ids,
                         id<MTLBuffer> expert_weights, id<MTLBuffer> out_buf, uint32_t n_tokens,
                         uint32_t top_k, uint32_t d_ff_exp, uint32_t d_model, uint32_t exp_start,
                         uint32_t exp_end)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || moe_act == nil || expert_ids == nil || expert_weights == nil ||
	    out_buf == nil || n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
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
	dp.n_tokens = n_tokens;
	dp.top_k = top_k;
	dp.d_ff_exp = d_ff_exp;
	dp.d_model = d_model;
	dp.down_row_bytes = down_w.row_bytes[0];
	dp.exp_start = exp_start;
	dp.exp_end = exp_end;
	dp.has_scale = ggml_has_global_scale(down_w.format_flags) ? 1u : 0u;
	dp.scale_stride_elems = (dp.has_scale != 0u && down_w.expert_stride[1] >= 4u) ? 1u : 0u;
	dp.pad = 0u;
	if (st->dummy_one_buf == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:moe_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:expert_ids offset:0 atIndex:2];
	[enc setBuffer:expert_weights offset:0 atIndex:3];
	[enc setBuffer:out_buf offset:0 atIndex:4];
	[enc setBytes:&dp length:sizeof(dp) atIndex:5];
	[enc setBuffer:(dp.has_scale != 0u ? down_w.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:6];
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
int ggml_encode_moe_gate_up_situ(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                 const MetalExpertWeight &gate_up_w, id<MTLBuffer> gate_up_scale,
                                 id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act, uint32_t n_tokens,
                                 uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp,
                                 uint32_t exp_start, uint32_t exp_end, float beta,
                                 float linear_beta)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || x == nil || gate_up_scale == nil || expert_ids == nil ||
	    moe_act == nil || n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u ||
	    !std::isfinite(beta) || beta == 0.0f || !std::isfinite(linear_beta) ||
	    linear_beta == 0.0f)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, gate_up_w) || gate_up_w.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > gate_up_w.n_experts)
		return -EINVAL;
	if (gate_up_w.K != d_model || static_cast<uint64_t>(gate_up_w.R) < 2ULL * d_ff_exp)
		return -EINVAL;
	if ([gate_up_scale length] < static_cast<NSUInteger>(exp_end) * sizeof(float))
		return -EINVAL;

	const int variant = ggml_type_index(gate_up_w.type);
	id<MTLComputePipelineState> pso = (variant >= 0) ? st->pso_moe_gu_situ[variant] : nil;
	if (pso == nil)
		return -ENOTSUP;

	MoeGateUpSituParams gp{};
	gp.exp_stride = gate_up_w.expert_stride[0];
	gp.up_base_offset = static_cast<uint64_t>(d_ff_exp) * gate_up_w.row_bytes[0];
	gp.n_tokens = n_tokens;
	gp.top_k = top_k;
	gp.d_model = d_model;
	gp.d_ff_exp = d_ff_exp;
	gp.row_bytes = gate_up_w.row_bytes[0];
	gp.exp_start = exp_start;
	gp.exp_end = exp_end;
	gp.beta = beta;
	gp.linear_beta = linear_beta;
	gp.has_w_scale = ggml_has_global_scale(gate_up_w.format_flags) ? 1u : 0u;
	gp.w_scale_stride_elems =
		(gp.has_w_scale != 0u && gate_up_w.expert_stride[1] >= 4u) ? 1u : 0u;
	if (st->dummy_one_buf == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:gate_up_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_up_scale offset:0 atIndex:2];
	[enc setBuffer:expert_ids offset:0 atIndex:3];
	[enc setBuffer:moe_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];
	[enc setBuffer:(gp.has_w_scale != 0u ? gate_up_w.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:6];
	const uint32_t row_tgs = (d_ff_exp + 3u) / 4u;
	[enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_tokens * top_k, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	return 0;
}

int ggml_encode_moe_grouped_gate_up_situ(const void *raw, id<MTLComputeCommandEncoder> enc,
                                         id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_up_w,
                                         id<MTLBuffer> gate_up_scale, id<MTLBuffer> tile_map,
                                         id<MTLBuffer> indirect_args, id<MTLBuffer> sorted_act,
                                         uint32_t d_model, uint32_t d_ff_exp, uint32_t exp_start,
                                         float beta, float linear_beta, MatmulPath matmul_path)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || gate_up_scale == nil || tile_map == nil ||
	    indirect_args == nil || sorted_act == nil || d_model == 0u || d_ff_exp == 0u ||
	    !std::isfinite(beta) || beta == 0.0f || !std::isfinite(linear_beta) ||
	    linear_beta == 0.0f)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, gate_up_w) || gate_up_w.bufs[0] == nil ||
	    gate_up_w.n_experts == 0u)
		return -EINVAL;
	if (gate_up_w.K != d_model || static_cast<uint64_t>(gate_up_w.R) < 2ULL * d_ff_exp)
		return -EINVAL;
	const uint64_t scale_end =
		static_cast<uint64_t>(exp_start) + static_cast<uint64_t>(gate_up_w.n_experts);
	if (scale_end > static_cast<uint64_t>([gate_up_scale length]) / sizeof(float))
		return -EINVAL;

	const int v = ggml_type_index(gate_up_w.type);
	if (v < 0)
		return -ENOTSUP;

	KernelClass cls = KernelClass::Scalar;
	const int rc = select_kernel_class(matmul_path, kWmmaMinTokens, st->have_mpp, cls);
	if (rc != 0)
		return rc;
	if (cls == KernelClass::Scalar)
		return -ENOTSUP;
	id<MTLComputePipelineState> pso =
		((cls == KernelClass::Mpp) ? st->pso_moe_grouped_gu_situ_mpp
	                                   : st->pso_moe_grouped_gu_situ_mma)[v];
	if (pso == nil)
		return -ENOTSUP;

	MetalMoeGroupedGgmlSituParams gp{};
	gp.exp_stride = gate_up_w.expert_stride[0];
	gp.up_base_offset = static_cast<uint64_t>(d_ff_exp) * gate_up_w.row_bytes[0];
	gp.K = d_model;
	gp.R = d_ff_exp;
	gp.row_bytes = gate_up_w.row_bytes[0];
	gp.exp_start = exp_start;
	gp.beta = beta;
	gp.linear_beta = linear_beta;
	gp.has_w_scale = ggml_has_global_scale(gate_up_w.format_flags) ? 1u : 0u;
	gp.w_scale_stride_elems =
		(gp.has_w_scale != 0u && gate_up_w.expert_stride[1] >= 4u) ? 1u : 0u;
	if (st->dummy_one_buf == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:pso];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_up_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:gate_up_scale offset:0 atIndex:2];
	[enc setBuffer:tile_map offset:0 atIndex:3];
	[enc setBuffer:sorted_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];
	[enc setBuffer:(gp.has_w_scale != 0u ? gate_up_w.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:6];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int ggml_encode_moe_grouped_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_w,
                                    const MetalExpertWeight &up_w, bool fused_gate_up,
                                    id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                    id<MTLBuffer> sorted_act, uint32_t d_model, uint32_t d_ff_exp,
                                    MatmulPath matmul_path, uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!ggml_supports_expert_weight(raw, gate_w) || !ggml_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || u_ref.bufs[0] == nil || gate_w.n_experts == 0u ||
	    u_ref.n_experts == 0u)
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
	const int v = ggml_type_index(gate_w.type);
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
	gp.up_exp_stride = u_ref.expert_stride[0];
	gp.up_base_offset =
		fused_gate_up ? (static_cast<uint64_t>(d_ff_exp) * gate_w.row_bytes[0]) : 0u;
	gp.K = d_model;
	gp.R = d_ff_exp;
	gp.gate_row_bytes = gate_w.row_bytes[0];
	gp.up_row_bytes = u_ref.row_bytes[0];
	gp.g_has_scale = ggml_has_global_scale(gate_w.format_flags) ? 1u : 0u;
	gp.g_scale_stride_elems = (gp.g_has_scale != 0u && gate_w.expert_stride[1] >= 4u) ? 1u : 0u;
	gp.u_has_scale = ggml_has_global_scale(u_ref.format_flags) ? 1u : 0u;
	gp.u_scale_stride_elems = (gp.u_has_scale != 0u && u_ref.expert_stride[1] >= 4u) ? 1u : 0u;
	if (st->dummy_one_buf == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:set.gate_up];
	[enc setBuffer:sorted_x offset:0 atIndex:0];
	[enc setBuffer:gate_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:u_ref.bufs[0] offset:0 atIndex:2];
	[enc setBuffer:tile_map offset:0 atIndex:3];
	[enc setBuffer:sorted_act offset:0 atIndex:4];
	[enc setBytes:&gp length:sizeof(gp) atIndex:5];
	[enc setBuffer:(gp.g_has_scale != 0u ? gate_w.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:6];
	[enc setBuffer:(gp.u_has_scale != 0u ? u_ref.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:7];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, gate_up));
	return 0;
}

int ggml_encode_moe_grouped_down(const void *raw, id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> sorted_act, const MetalExpertWeight &down_w,
                                 id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                 id<MTLBuffer> sorted_out, uint32_t d_ff_exp, uint32_t d_model,
                                 MatmulPath matmul_path, uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const GgmlMetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!ggml_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil ||
	    down_w.n_experts == 0u)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;
	const int v = ggml_type_index(down_w.type);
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
	gp.K = d_ff_exp;
	gp.R = d_model;
	gp.gate_row_bytes = down_w.row_bytes[0];
	gp.g_has_scale = ggml_has_global_scale(down_w.format_flags) ? 1u : 0u;
	gp.g_scale_stride_elems = (gp.g_has_scale != 0u && down_w.expert_stride[1] >= 4u) ? 1u : 0u;
	if (st->dummy_one_buf == nil)
		return -ENOTSUP;

	[enc setComputePipelineState:set.down];
	[enc setBuffer:sorted_act offset:0 atIndex:0];
	[enc setBuffer:down_w.bufs[0] offset:0 atIndex:1];
	[enc setBuffer:tile_map offset:0 atIndex:2];
	[enc setBuffer:sorted_out offset:0 atIndex:3];
	[enc setBytes:&gp length:sizeof(gp) atIndex:4];
	[enc setBuffer:(gp.g_has_scale != 0u ? down_w.bufs[1] : st->dummy_one_buf)
		 offset:0
		atIndex:5];
	dispatch_grouped(enc, indirect_args, offsetof(MetalMoeIndirectArgs, down));
	return 0;
}

} /* namespace cinder::metal_quant_internal */
