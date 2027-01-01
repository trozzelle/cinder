/*
 * Cinder: backend/metal/quant/metal_quant_fp8_moe.mm
 *
 * Metal 3.1 / Metal 4 MoE dispatch encoders for WeightFormat::Fp8Block2D
 * (per-token and grouped MoE) (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/quant/metal_quant_fp8_internal.h"
#include "core/engine_options.h"
#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cinder::metal_quant_internal
{

int fp8_encode_moe_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                           const MetalExpertWeight &gate_w, const MetalExpertWeight &up_w,
                           bool fused_gate_up, id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
                           uint32_t n_tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp,
                           uint32_t exp_start, uint32_t exp_end)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_moe_gu == nil || enc == nil || x == nil || expert_ids == nil ||
	    moe_act == nil || n_tokens == 0u || top_k == 0u || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!fp8_supports_expert_weight(raw, gate_w) || !fp8_supports_expert_weight(raw, u_ref))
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

	uint32_t g_lcode = 0u, g_sre = 1u, u_lcode = 0u, u_sre = 1u;
	uint64_t g_mins = 0u, u_mins = 0u;
	if (!fp8_scale_plane_metrics(gate_w.plane_dtypes[1], gate_w.plane_layouts[1],
	                             gate_w.row_bytes[1], gate_w.tile_r[1], gate_w.tile_k[1], 0u,
	                             gate_w.K, gate_w.R, /*is_expert=*/true, g_lcode, g_sre,
	                             g_mins) ||
	    !fp8_scale_plane_metrics(u_ref.plane_dtypes[1], u_ref.plane_layouts[1],
	                             u_ref.row_bytes[1], u_ref.tile_r[1], u_ref.tile_k[1], 0u,
	                             u_ref.K, u_ref.R, /*is_expert=*/true, u_lcode, u_sre, u_mins))
		return -EINVAL;

	const bool g_tiled = (gate_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	const bool u_tiled = (u_ref.plane_layouts[1] == PlaneLayout::Tiled2D);

	MetalFp8MoeParams gp{};
	gp.K = d_model;
	gp.R = d_ff_exp;
	gp.n_tokens = n_tokens;
	gp.top_k = top_k;
	gp.exp_start = exp_start;
	gp.exp_end = exp_end;
	gp.fused_gate_up = fused_gate_up ? 1u : 0u;
	gp.pad0 = 0u;
	gp.g_scale_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.g_scale_layout = g_lcode;
	gp.g_tile_r = g_tiled ? gate_w.tile_r[1] : 1u;
	gp.g_tile_k = g_tiled ? gate_w.tile_k[1] : 1u;
	gp.g_scale_row_elems = g_sre;
	gp.u_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.u_scale_layout = u_lcode;
	gp.u_tile_r = u_tiled ? u_ref.tile_r[1] : 1u;
	gp.u_tile_k = u_tiled ? u_ref.tile_k[1] : 1u;
	gp.u_scale_row_elems = u_sre;
	gp.g_w_stride = gate_w.expert_stride[0];
	gp.g_s_stride = gate_w.expert_stride[1];
	gp.u_w_stride = u_ref.expert_stride[0];
	gp.u_s_stride = u_ref.expert_stride[1];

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

int fp8_encode_moe_down(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> moe_act,
                        const MetalExpertWeight &down_w, id<MTLBuffer> expert_ids,
                        id<MTLBuffer> expert_weights, id<MTLBuffer> out_buf, uint32_t n_tokens,
                        uint32_t top_k, uint32_t d_ff_exp, uint32_t d_model, uint32_t exp_start,
                        uint32_t exp_end)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || st->pso_moe_down == nil || enc == nil || moe_act == nil || expert_ids == nil ||
	    expert_weights == nil || out_buf == nil || n_tokens == 0u || top_k == 0u ||
	    d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	if (!fp8_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil ||
	    down_w.bufs[1] == nil)
		return -EINVAL;
	if (exp_start >= exp_end || (exp_end - exp_start) > down_w.n_experts)
		return -EINVAL;
	if (down_w.K != d_ff_exp || down_w.R < d_model)
		return -EINVAL;

	uint32_t lcode = 0u, sre = 1u;
	uint64_t mins = 0u;
	if (!fp8_scale_plane_metrics(down_w.plane_dtypes[1], down_w.plane_layouts[1],
	                             down_w.row_bytes[1], down_w.tile_r[1], down_w.tile_k[1], 0u,
	                             down_w.K, down_w.R, /*is_expert=*/true, lcode, sre, mins))
		return -EINVAL;

	const bool is_tiled = (down_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalFp8MoeParams dp{};
	dp.K = d_ff_exp;
	dp.R = d_model;
	dp.n_tokens = n_tokens;
	dp.top_k = top_k;
	dp.exp_start = exp_start;
	dp.exp_end = exp_end;
	dp.fused_gate_up = 0u;
	dp.pad0 = 0u;
	dp.g_scale_dtype = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	dp.g_scale_layout = lcode;
	dp.g_tile_r = is_tiled ? down_w.tile_r[1] : 1u;
	dp.g_tile_k = is_tiled ? down_w.tile_k[1] : 1u;
	dp.g_scale_row_elems = sre;
	dp.g_w_stride = down_w.expert_stride[0];
	dp.g_s_stride = down_w.expert_stride[1];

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

int fp8_encode_moe_grouped_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_w,
                                   const MetalExpertWeight &up_w, bool fused_gate_up,
                                   id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                   id<MTLBuffer> sorted_act, uint32_t d_model, uint32_t d_ff_exp,
                                   MatmulPath matmul_path, uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || enc == nil || sorted_x == nil || tile_map == nil || indirect_args == nil ||
	    sorted_act == nil || d_model == 0u || d_ff_exp == 0u)
		return -EINVAL;

	const MetalExpertWeight &u_ref = fused_gate_up ? gate_w : up_w;
	if (!fp8_supports_expert_weight(raw, gate_w) || !fp8_supports_expert_weight(raw, u_ref))
		return -EINVAL;
	if (gate_w.bufs[0] == nil || gate_w.bufs[1] == nil || u_ref.bufs[0] == nil ||
	    u_ref.bufs[1] == nil)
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
	                             gate_w.K, gate_w.R, /*is_expert=*/true, g_lcode, g_sre,
	                             g_mins) ||
	    !fp8_scale_plane_metrics(u_ref.plane_dtypes[1], u_ref.plane_layouts[1],
	                             u_ref.row_bytes[1], u_ref.tile_r[1], u_ref.tile_k[1], 0u,
	                             u_ref.K, u_ref.R, /*is_expert=*/true, u_lcode, u_sre, u_mins))
		return -EINVAL;

	const bool g_tiled = (gate_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	const bool u_tiled = (u_ref.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalMoeGroupedFp8Params gp{};
	gp.K = d_model;
	gp.R = d_ff_exp;
	gp.fused_gate_up = fused_gate_up ? 1u : 0u;
	gp.g_scale_dtype = static_cast<uint32_t>(gate_w.plane_dtypes[1]);
	gp.g_scale_layout = g_lcode;
	gp.g_tile_r = g_tiled ? gate_w.tile_r[1] : 1u;
	gp.g_tile_k = g_tiled ? gate_w.tile_k[1] : 1u;
	gp.g_scale_row_elems = g_sre;
	gp.u_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	gp.u_scale_layout = u_lcode;
	gp.u_tile_r = u_tiled ? u_ref.tile_r[1] : 1u;
	gp.u_tile_k = u_tiled ? u_ref.tile_k[1] : 1u;
	gp.u_scale_row_elems = u_sre;
	gp.g_w_stride = gate_w.expert_stride[0];
	gp.g_s_stride = gate_w.expert_stride[1];
	gp.u_w_stride = u_ref.expert_stride[0];
	gp.u_s_stride = u_ref.expert_stride[1];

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

int fp8_encode_moe_grouped_down(const void *raw, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> sorted_act, const MetalExpertWeight &down_w,
                                id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                id<MTLBuffer> sorted_out, uint32_t d_ff_exp, uint32_t d_model,
                                MatmulPath matmul_path, uint32_t /*max_sorted_rows*/)
{
	const auto *st = static_cast<const Fp8MetalState *>(raw);
	if (!st || enc == nil || sorted_act == nil || tile_map == nil || indirect_args == nil ||
	    sorted_out == nil || d_ff_exp == 0u || d_model == 0u)
		return -EINVAL;
	if (!fp8_supports_expert_weight(raw, down_w) || down_w.bufs[0] == nil ||
	    down_w.bufs[1] == nil)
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
	                             down_w.K, down_w.R, /*is_expert=*/true, lcode, sre, mins))
		return -EINVAL;

	const bool is_tiled = (down_w.plane_layouts[1] == PlaneLayout::Tiled2D);
	MetalMoeGroupedFp8Params gp{};
	gp.K = d_ff_exp;
	gp.R = d_model;
	gp.fused_gate_up = 0u;
	gp.g_scale_dtype = static_cast<uint32_t>(down_w.plane_dtypes[1]);
	gp.g_scale_layout = lcode;
	gp.g_tile_r = is_tiled ? down_w.tile_r[1] : 1u;
	gp.g_tile_k = is_tiled ? down_w.tile_k[1] : 1u;
	gp.g_scale_row_elems = sre;
	gp.g_w_stride = down_w.expert_stride[0];
	gp.g_s_stride = down_w.expert_stride[1];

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

} /* namespace cinder::metal_quant_internal */
