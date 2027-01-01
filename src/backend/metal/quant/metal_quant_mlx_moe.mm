/*
 * Cinder: backend/metal/quant/metal_quant_mlx_moe.mm
 *
 * Metal 3.1 / Metal 4 MoE dispatch encoders and grouped-MoE layer capability
 * check for WeightFormat::MlxAffine (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/common/backend.h"
#include "backend/metal/quant/metal_quant_mlx_internal.h"
#include "core/engine_options.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "quant/quant_format.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace cinder::metal_quant_internal
{

int mlx_encode_moe_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                           const MetalExpertWeight &gate_w, const MetalExpertWeight &up_w,
                           bool fused_gate_up, id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
                           uint32_t n_tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp,
                           uint32_t exp_start, uint32_t exp_end)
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
	if (exp_start >= exp_end || (exp_end - exp_start) > gate_w.n_experts ||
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
	gp.up_w_exp_words = u_ref.expert_stride[0] >> 2;
	gp.up_s_exp_bytes = u_ref.expert_stride[1];
	gp.up_b_exp_bytes = u_ref.expert_stride[2];
	gp.n_tokens = n_tokens;
	gp.top_k = top_k;
	gp.d_model = d_model;
	gp.d_ff_exp = d_ff_exp;
	gp.up_row_offset = fused_gate_up ? d_ff_exp : 0u;
	gp.exp_start = exp_start;
	gp.exp_end = exp_end;
	gp.gate_w_row_words = gate_w.row_bytes[0] >> 2;
	gp.gate_s_row_bytes = gate_w.row_bytes[1];
	gp.gate_b_row_bytes = gate_w.row_bytes[2];
	gp.gate_scale_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.gate_bias_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[2]);
	gp.gate_bits = gate_w.bits;
	gp.gate_group_size = gate_w.group_size;
	gp.up_w_row_words = u_ref.row_bytes[0] >> 2;
	gp.up_s_row_bytes = u_ref.row_bytes[1];
	gp.up_b_row_bytes = u_ref.row_bytes[2];
	gp.up_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.up_bias_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	gp.up_bits = u_ref.bits;
	gp.up_group_size = u_ref.group_size;
	gp.pad = 0u;

	const int v = mlx_affine_bits_variant(gate_w.bits);
	if (v < 0)
		return -ENOTSUP;
	id<MTLComputePipelineState> pso =
		(gate_w.bits == u_ref.bits) ? st->pso_moe_gu[v] : st->pso_moe_gu_generic;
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

int mlx_encode_moe_down(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> moe_act,
                        const MetalExpertWeight &down_w, id<MTLBuffer> expert_ids,
                        id<MTLBuffer> expert_weights, id<MTLBuffer> out_buf, uint32_t n_tokens,
                        uint32_t top_k, uint32_t d_ff_exp, uint32_t d_model, uint32_t exp_start,
                        uint32_t exp_end)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || moe_act == nil || expert_ids == nil || expert_weights == nil ||
	    out_buf == nil || n_tokens == 0u || top_k == 0u || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!mlx_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	const int v = mlx_affine_bits_variant(down_w.bits);
	if (v < 0)
		return -ENOTSUP;
	id<MTLComputePipelineState> pso = st->pso_moe_down[v];
	if (pso == nil)
		return -ENOTSUP;

	MlxMoeDownParams dp{};
	dp.down_w_exp_words = down_w.expert_stride[0] >> 2;
	dp.down_s_exp_bytes = down_w.expert_stride[1];
	dp.down_b_exp_bytes = down_w.expert_stride[2];
	dp.n_tokens = n_tokens;
	dp.top_k = top_k;
	dp.d_ff_exp = d_ff_exp;
	dp.d_model = d_model;
	dp.exp_start = exp_start;
	dp.exp_end = exp_end;
	dp.down_w_row_words = down_w.row_bytes[0] >> 2;
	dp.down_s_row_bytes = down_w.row_bytes[1];
	dp.down_b_row_bytes = down_w.row_bytes[2];
	dp.scale_dtype = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	dp.bias_dtype = static_cast<uint32_t>(down_w.plane_dtypes[2]);
	dp.group_size = down_w.group_size;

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

int mlx_encode_moe_grouped_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_w,
                                   const MetalExpertWeight &up_w, bool fused_gate_up,
                                   id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                   id<MTLBuffer> sorted_act, uint32_t d_model, uint32_t d_ff_exp,
                                   MatmulPath matmul_path, uint32_t /*max_sorted_rows*/)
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
	/* One kernel family decodes gate and up at matching bit width (group_size may differ);
	 * mixed bit widths stay on the per-token path. */
	if (gate_w.bits != u_ref.bits)
		return -ENOTSUP;
	const int v = mlx_affine_bits_variant(gate_w.bits);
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
	gp.up_w_exp_words = u_ref.expert_stride[0] >> 2;
	gp.up_s_exp_bytes = u_ref.expert_stride[1];
	gp.up_b_exp_bytes = u_ref.expert_stride[2];
	gp.K = d_model;
	gp.R = d_ff_exp;
	gp.up_row_offset = fused_gate_up ? d_ff_exp : 0u;
	gp.gate_w_row_words = gate_w.row_bytes[0] >> 2;
	gp.gate_s_row_bytes = gate_w.row_bytes[1];
	gp.gate_b_row_bytes = gate_w.row_bytes[2];
	gp.gate_scale_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.gate_bias_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[2]);
	gp.up_w_row_words = u_ref.row_bytes[0] >> 2;
	gp.up_s_row_bytes = u_ref.row_bytes[1];
	gp.up_b_row_bytes = u_ref.row_bytes[2];
	gp.up_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.up_bias_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	gp.gate_group_size = gate_w.group_size;
	gp.up_group_size = u_ref.group_size;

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

int mlx_encode_moe_grouped_down(const void *raw, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> sorted_act, const MetalExpertWeight &down_w,
                                id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                id<MTLBuffer> sorted_out, uint32_t d_ff_exp, uint32_t d_model,
                                MatmulPath matmul_path, uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!mlx_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil ||
	    down_w.bufs[1] == nil || down_w.bufs[2] == nil)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;
	const int v = mlx_affine_bits_variant(down_w.bits);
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
	gp.K = d_ff_exp;
	gp.R = d_model;
	gp.gate_w_row_words = down_w.row_bytes[0] >> 2;
	gp.gate_s_row_bytes = down_w.row_bytes[1];
	gp.gate_b_row_bytes = down_w.row_bytes[2];
	gp.gate_scale_dtype = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	gp.gate_bias_dtype = static_cast<uint32_t>(down_w.plane_dtypes[2]);
	gp.gate_group_size = down_w.group_size;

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

bool mlx_supports_grouped_moe_layer(const void *raw, const MetalExpertWeight &gate_w,
                                    const MetalExpertWeight &up_w, bool fused_gate_up,
                                    const MetalExpertWeight &down_w, uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const MlxMetalState *>(raw);
	if (!st)
		return false;
	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!mlx_supports_expert_weight(raw, gate_w) ||
	    (!fused_gate_up && !mlx_supports_expert_weight(raw, u_ref)) ||
	    !mlx_supports_expert_weight(raw, down_w))
		return false;
	if (gate_w.n_experts == 0u || down_w.n_experts == 0u ||
	    u_ref.n_experts != gate_w.n_experts || down_w.n_experts != gate_w.n_experts)
		return false;
	if (!fused_gate_up && (u_ref.K != gate_w.K || u_ref.R != gate_w.R))
		return false;
	const uint32_t d_ff_exp = fused_gate_up ? (gate_w.R / 2u) : gate_w.R;
	if (d_ff_exp == 0u || (fused_gate_up && (gate_w.R & 1u) != 0u) || down_w.K != d_ff_exp ||
	    down_w.R < gate_w.K)
		return false;
	if (gate_w.bits != u_ref.bits)
		return false;
	const int gv = mlx_affine_bits_variant(gate_w.bits);
	const int dv = mlx_affine_bits_variant(down_w.bits);
	return gv >= 0 && dv >= 0 && st->mma[gv].gate_up != nil && st->mma[dv].down != nil &&
	       (!st->have_mpp || (st->mpp[gv].gate_up != nil && st->mpp[dv].down != nil));
}

} /* namespace cinder::metal_quant_internal */
