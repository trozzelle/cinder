/*
 * Cinder: backend/hip/quant/hip_quant_fp8_moe.cpp
 *
 * MoE expert kernel launchers and grouped-MoE eligibility checks
 * for WeightFormat::Fp8Block2D on HIP.
 */

#include "backend/hip/quant/hip_quant_fp8.h"

#include "backend/hip/quant/hip_quant_common.h"

#include <cerrno>
#include <cstdint>
#include <limits>

namespace cinder
{
namespace hip_quant_detail
{
namespace
{

/* Grouped gate/up kernel for a gate / up scale pair (native only when loaded and both operands are eligible). */
hipFunction_t fp8_grouped_gate_up_fn(const Fp8HipState &st, uint32_t g_scale_layout,
                                     uint32_t g_tile_k, uint32_t u_scale_layout, uint32_t u_tile_k)
{
	return (st.fn_moe_gu_wmma_fp8 != nullptr && fp8_wmma_native_ok(g_scale_layout, g_tile_k) &&
	        fp8_wmma_native_ok(u_scale_layout, u_tile_k))
	               ? st.fn_moe_gu_wmma_fp8
	               : st.fn_moe_gu_wmma_f16;
}

hipFunction_t fp8_grouped_down_fn(const Fp8HipState &st, uint32_t scale_layout, uint32_t tile_k)
{
	return (st.fn_moe_dn_wmma_fp8 != nullptr && fp8_wmma_native_ok(scale_layout, tile_k))
	               ? st.fn_moe_dn_wmma_fp8
	               : st.fn_moe_dn_wmma_f16;
}

} /* namespace */

int fp8_hip_launch_moe_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *x,
                               const HipExpertWeight &gate, const HipExpertWeight &up,
                               bool fused_gate_up, void *expert_ids, void *moe_act,
                               uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                               uint32_t top_k, uint32_t exp_start, uint32_t exp_end)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !moe_act)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const Fp8HipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!st.fn_moe_gu || !gate.valid() || !u_ref.valid())
		return -EINVAL;

	uint32_t g_scale_layout = 0u, g_tile_r = 0u, g_tile_k = 0u, g_scale_row_elems = 0u;
	uint32_t u_scale_layout = 0u, u_tile_r = 0u, u_tile_k = 0u, u_scale_row_elems = 0u;
	if (!fp8_planes_valid(gate.type, gate.n_planes, gate.bits, d_model, req_rows,
	                      gate.plane_dtypes, gate.plane_layouts, gate.row_bytes, gate.tile_r,
	                      gate.tile_k, nullptr, gate.expert_stride, g_scale_layout, g_tile_r,
	                      g_tile_k, g_scale_row_elems) ||
	    !fp8_planes_valid(u_ref.type, u_ref.n_planes, u_ref.bits, d_model, req_rows,
	                      u_ref.plane_dtypes, u_ref.plane_layouts, u_ref.row_bytes,
	                      u_ref.tile_r, u_ref.tile_k, nullptr, u_ref.expert_stride,
	                      u_scale_layout, u_tile_r, u_tile_k, u_scale_row_elems))
		return -EINVAL;

	void *gw = gate.bufs[0];
	void *gs = gate.bufs[1];
	void *uw = u_ref.bufs[0];
	void *us = u_ref.bufs[1];
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;
	uint32_t g_scale_dtype = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gw_rb = gate.row_bytes[0];
	uint32_t u_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t uw_rb = u_ref.row_bytes[0];
	uint64_t gw_str = gate.expert_stride[0];
	uint64_t gs_str = gate.expert_stride[1];
	uint64_t uw_str = u_ref.expert_stride[0];
	uint64_t us_str = u_ref.expert_stride[1];
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;

	return lc.launch(st.fn_moe_gu, row_blocks, n_tokens * top_k, 128u, 0u, x, gw, gs, uw, us,
	                 expert_ids, moe_act, n_tokens, d_model, d_ff_exp, top_k, exp_start,
	                 exp_end, fused_u32, g_scale_dtype, g_scale_layout, gw_rb, g_tile_r,
	                 g_tile_k, g_scale_row_elems, u_scale_dtype, u_scale_layout, uw_rb,
	                 u_tile_r, u_tile_k, u_scale_row_elems, gw_str, gs_str, uw_str, us_str);
}

int fp8_hip_launch_moe_down(const void *state, const HipQuantLaunchCtx &lc, void *moe_act,
                            const HipExpertWeight &down, void *expert_ids, void *expert_weights,
                            void *out, uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                            uint32_t top_k, uint32_t exp_start, uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!st.fn_moe_dn || !down.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(down.type, down.n_planes, down.bits, d_ff_exp, d_model,
	                      down.plane_dtypes, down.plane_layouts, down.row_bytes, down.tile_r,
	                      down.tile_k, nullptr, down.expert_stride, scale_layout, tile_r,
	                      tile_k, scale_row_elems))
		return -EINVAL;

	void *dw = down.bufs[0];
	void *ds = down.bufs[1];
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t dw_rb = down.row_bytes[0];
	uint64_t dw_str = down.expert_stride[0];
	uint64_t ds_str = down.expert_stride[1];
	const unsigned int row_blocks = (d_model + 3u) / 4u;

	return lc.launch(st.fn_moe_dn, row_blocks, n_tokens, 128u, 0u, moe_act, dw, ds, expert_ids,
	                 expert_weights, out, n_tokens, d_model, d_ff_exp, top_k, exp_start,
	                 exp_end, scale_dtype, scale_layout, dw_rb, tile_r, tile_k, scale_row_elems,
	                 dw_str, ds_str);
}

int fp8_hip_launch_moe_grouped_gate_up(const void *state, const HipQuantLaunchCtx &lc,
                                       void *sorted_x, const HipExpertWeight &gate,
                                       const HipExpertWeight &up, bool fused_gate_up,
                                       void *tile_map, void *tile_count_buf, void *sorted_act,
                                       uint32_t max_tiles, uint32_t d_model, uint32_t d_ff_exp,
                                       uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const Fp8HipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid())
		return -EINVAL;

	uint32_t g_scale_layout = 0u, g_tile_r = 0u, g_tile_k = 0u, g_scale_row_elems = 0u;
	uint32_t u_scale_layout = 0u, u_tile_r = 0u, u_tile_k = 0u, u_scale_row_elems = 0u;
	if (!fp8_planes_valid(gate.type, gate.n_planes, gate.bits, d_model, req_rows,
	                      gate.plane_dtypes, gate.plane_layouts, gate.row_bytes, gate.tile_r,
	                      gate.tile_k, nullptr, gate.expert_stride, g_scale_layout, g_tile_r,
	                      g_tile_k, g_scale_row_elems) ||
	    !fp8_planes_valid(u_ref.type, u_ref.n_planes, u_ref.bits, d_model, req_rows,
	                      u_ref.plane_dtypes, u_ref.plane_layouts, u_ref.row_bytes,
	                      u_ref.tile_r, u_ref.tile_k, nullptr, u_ref.expert_stride,
	                      u_scale_layout, u_tile_r, u_tile_k, u_scale_row_elems))
		return -EINVAL;

	hipFunction_t fn =
		fp8_grouped_gate_up_fn(st, g_scale_layout, g_tile_k, u_scale_layout, u_tile_k);
	if (!fn)
		return -EINVAL;

	void *gw = gate.bufs[0];
	void *gs = gate.bufs[1];
	void *uw = u_ref.bufs[0];
	void *us = u_ref.bufs[1];
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;
	uint32_t g_scale_dtype = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gw_rb = gate.row_bytes[0];
	uint32_t u_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t uw_rb = u_ref.row_bytes[0];
	uint64_t gw_str = gate.expert_stride[0];
	uint64_t gs_str = gate.expert_stride[1];
	uint64_t uw_str = u_ref.expert_stride[0];
	uint64_t us_str = u_ref.expert_stride[1];

	return lc.launch(fn, wmma_tiles(d_ff_exp), max_tiles, 128u, 0u, sorted_x, gw, gs, uw, us,
	                 tile_map, tile_count_buf, sorted_act, d_model, d_ff_exp, fused_u32,
	                 g_scale_dtype, g_scale_layout, gw_rb, g_tile_r, g_tile_k,
	                 g_scale_row_elems, u_scale_dtype, u_scale_layout, uw_rb, u_tile_r,
	                 u_tile_k, u_scale_row_elems, gw_str, gs_str, uw_str, us_str);
}

int fp8_hip_launch_moe_grouped_down(const void *state, const HipQuantLaunchCtx &lc,
                                    void *sorted_act, const HipExpertWeight &down, void *tile_map,
                                    void *tile_count_buf, void *sorted_out, uint32_t max_tiles,
                                    uint32_t d_ff_exp, uint32_t d_model,
                                    uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!down.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(down.type, down.n_planes, down.bits, d_ff_exp, d_model,
	                      down.plane_dtypes, down.plane_layouts, down.row_bytes, down.tile_r,
	                      down.tile_k, nullptr, down.expert_stride, scale_layout, tile_r,
	                      tile_k, scale_row_elems))
		return -EINVAL;

	hipFunction_t fn = fp8_grouped_down_fn(st, scale_layout, tile_k);
	if (!fn)
		return -EINVAL;

	void *dw = down.bufs[0];
	void *ds = down.bufs[1];
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t dw_rb = down.row_bytes[0];
	uint64_t dw_str = down.expert_stride[0];
	uint64_t ds_str = down.expert_stride[1];

	return lc.launch(fn, wmma_tiles(d_model), max_tiles, 128u, 0u, sorted_act, dw, ds, tile_map,
	                 tile_count_buf, sorted_out, d_ff_exp, d_model, scale_dtype, scale_layout,
	                 dw_rb, tile_r, tile_k, scale_row_elems, dw_str, ds_str);
}

/*
 * Per-layer grouped-MoE gate for FP8 experts: gate / up / down are valid 2-plane bundles for their
 * own shape and the kernel the launch would pick is loaded. Mirrors fp8_hip_launch_moe_grouped_*.
 */
bool fp8_hip_supports_grouped_moe_layer(const void *state, const HipExpertWeight &gate,
                                        const HipExpertWeight &up, bool fused_gate_up,
                                        const HipExpertWeight &down, uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const Fp8HipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || !down.valid() || u_ref.K != gate.K ||
	    u_ref.R != gate.R)
		return false;

	uint32_t g_scale_layout = 0u, g_tile_r = 0u, g_tile_k = 0u, g_scale_row_elems = 0u;
	uint32_t u_scale_layout = 0u, u_tile_r = 0u, u_tile_k = 0u, u_scale_row_elems = 0u;
	uint32_t d_scale_layout = 0u, d_tile_r = 0u, d_tile_k = 0u, d_scale_row_elems = 0u;
	if (!fp8_planes_valid(gate.type, gate.n_planes, gate.bits, gate.K, gate.R,
	                      gate.plane_dtypes, gate.plane_layouts, gate.row_bytes, gate.tile_r,
	                      gate.tile_k, nullptr, gate.expert_stride, g_scale_layout, g_tile_r,
	                      g_tile_k, g_scale_row_elems) ||
	    !fp8_planes_valid(u_ref.type, u_ref.n_planes, u_ref.bits, u_ref.K, u_ref.R,
	                      u_ref.plane_dtypes, u_ref.plane_layouts, u_ref.row_bytes,
	                      u_ref.tile_r, u_ref.tile_k, nullptr, u_ref.expert_stride,
	                      u_scale_layout, u_tile_r, u_tile_k, u_scale_row_elems) ||
	    !fp8_planes_valid(down.type, down.n_planes, down.bits, down.K, down.R,
	                      down.plane_dtypes, down.plane_layouts, down.row_bytes, down.tile_r,
	                      down.tile_k, nullptr, down.expert_stride, d_scale_layout, d_tile_r,
	                      d_tile_k, d_scale_row_elems))
		return false;
	return fp8_grouped_gate_up_fn(st, g_scale_layout, g_tile_k, u_scale_layout, u_tile_k) &&
	       fp8_grouped_down_fn(st, d_scale_layout, d_tile_k);
}

} /* namespace hip_quant_detail */
} /* namespace cinder */
