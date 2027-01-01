/*
 * Cinder: backend/hip/quant/hip_quant_mlx_moe.cpp
 *
 * MoE expert kernel launchers and grouped-MoE eligibility checks
 * for WeightFormat::MlxAffine on HIP.
 */

#include "backend/hip/quant/hip_quant_mlx.h"

#include "backend/hip/quant/hip_quant_common.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace cinder
{
namespace hip_quant_detail
{

int mlx_launch_moe_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *x,
                           const HipExpertWeight &gate, const HipExpertWeight &up,
                           bool fused_gate_up, void *expert_ids, void *moe_act, uint32_t n_tokens,
                           uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k, uint32_t exp_start,
                           uint32_t exp_end)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !moe_act)
		return -EINVAL;
	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const MlxHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[1] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[2] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[0] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[1] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(gate.n_planes, gate.bits, gate.group_size, d_model, req_rows,
	                      gate.plane_dtypes, gate.row_bytes, gate.expert_stride) ||
	    !mlx_planes_valid(u_ref.n_planes, u_ref.bits, u_ref.group_size, d_model, req_rows,
	                      u_ref.plane_dtypes, u_ref.row_bytes, u_ref.expert_stride))
		return -EINVAL;

	void *gw = gate.bufs[0];
	void *gs = gate.bufs[1];
	void *gb = gate.bufs[2];
	void *uw = u_ref.bufs[0];
	void *us = u_ref.bufs[1];
	void *ub = u_ref.bufs[2];
	uint32_t gs_dt = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gb_dt = static_cast<uint32_t>(gate.plane_dtypes[2]);
	uint32_t us_dt = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t ub_dt = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	uint32_t gw_rb = gate.row_bytes[0];
	uint32_t gs_rb = gate.row_bytes[1];
	uint32_t gb_rb = gate.row_bytes[2];
	uint32_t uw_rb = u_ref.row_bytes[0];
	uint32_t us_rb = u_ref.row_bytes[1];
	uint32_t ub_rb = u_ref.row_bytes[2];
	uint64_t gw_str = gate.expert_stride[0];
	uint64_t gs_str = gate.expert_stride[1];
	uint64_t gb_str = gate.expert_stride[2];
	uint64_t uw_str = u_ref.expert_stride[0];
	uint64_t us_str = u_ref.expert_stride[1];
	uint64_t ub_str = u_ref.expert_stride[2];
	uint32_t up_off = fused_gate_up ? d_ff_exp : 0u;
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;

	uint32_t g_gs = gate.group_size;
	uint32_t u_gs = u_ref.group_size;
	if (gate.bits == u_ref.bits) {
		const int v = mlx_affine_bits_variant(gate.bits);
		if (v < 0 || !st.fn_moe_gu[v])
			return -ENOTSUP;
		return lc.launch(st.fn_moe_gu[v], row_blocks, n_tokens * top_k, 128u, 0u, x, gw, gs,
		                 gb, uw, us, ub, expert_ids, moe_act, n_tokens, d_model, d_ff_exp,
		                 top_k, exp_start, exp_end, g_gs, u_gs, gs_dt, gb_dt, us_dt, ub_dt,
		                 gw_rb, gs_rb, gb_rb, uw_rb, us_rb, ub_rb, gw_str, gs_str, gb_str,
		                 uw_str, us_str, ub_str, up_off);
	}

	if (!st.fn_moe_gu_generic)
		return -ENOTSUP;
	uint32_t g_bits = gate.bits;
	uint32_t u_bits = u_ref.bits;
	return lc.launch(st.fn_moe_gu_generic, row_blocks, n_tokens * top_k, 128u, 0u, x, gw, gs,
	                 gb, uw, us, ub, expert_ids, moe_act, n_tokens, d_model, d_ff_exp, top_k,
	                 exp_start, exp_end, g_bits, g_gs, u_bits, u_gs, gs_dt, gb_dt, us_dt, ub_dt,
	                 gw_rb, gs_rb, gb_rb, uw_rb, us_rb, ub_rb, gw_str, gs_str, gb_str, uw_str,
	                 us_str, ub_str, up_off);
}

int mlx_launch_moe_down(const void *state, const HipQuantLaunchCtx &lc, void *moe_act,
                        const HipExpertWeight &down, void *expert_ids, void *expert_weights,
                        void *out, uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                        uint32_t top_k, uint32_t exp_start, uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!down.valid() || down.plane_layouts[0] != PlaneLayout::RowMajor ||
	    down.plane_layouts[1] != PlaneLayout::RowMajor ||
	    down.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(down.n_planes, down.bits, down.group_size, d_ff_exp, d_model,
	                      down.plane_dtypes, down.row_bytes, down.expert_stride))
		return -EINVAL;
	const int v = mlx_affine_bits_variant(down.bits);
	if (v < 0 || !st.fn_moe_dn[v])
		return -ENOTSUP;

	void *dw = down.bufs[0];
	void *ds = down.bufs[1];
	void *db = down.bufs[2];
	uint32_t group_size = down.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t bias_dtype = static_cast<uint32_t>(down.plane_dtypes[2]);
	uint32_t w_rb = down.row_bytes[0];
	uint32_t s_rb = down.row_bytes[1];
	uint32_t b_rb = down.row_bytes[2];
	uint64_t w_str = down.expert_stride[0];
	uint64_t s_str = down.expert_stride[1];
	uint64_t b_str = down.expert_stride[2];
	const unsigned int row_blocks = (d_model + 3u) / 4u;

	return lc.launch(st.fn_moe_dn[v], row_blocks, n_tokens, 128u, 0u, moe_act, dw, ds, db,
	                 expert_ids, expert_weights, out, n_tokens, d_model, d_ff_exp, top_k,
	                 exp_start, exp_end, group_size, scale_dtype, bias_dtype, w_rb, s_rb, b_rb,
	                 w_str, s_str, b_str);
}

int mlx_launch_moe_grouped_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *sorted_x,
                                   const HipExpertWeight &gate, const HipExpertWeight &up,
                                   bool fused_gate_up, void *tile_map, void *tile_count_buf,
                                   void *sorted_act, uint32_t max_tiles, uint32_t d_model,
                                   uint32_t d_ff_exp, uint32_t /*max_sorted_rows*/)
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
	const auto &st = *static_cast<const MlxHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[1] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[2] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[0] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[1] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(gate.n_planes, gate.bits, gate.group_size, d_model, req_rows,
	                      gate.plane_dtypes, gate.row_bytes, gate.expert_stride) ||
	    !mlx_planes_valid(u_ref.n_planes, u_ref.bits, u_ref.group_size, d_model, req_rows,
	                      u_ref.plane_dtypes, u_ref.row_bytes, u_ref.expert_stride))
		return -EINVAL;
	/* Mixed bit-width gate / up pairs have no grouped kernel; mlx_supports_grouped_moe_layer vetoes such layers first. */
	if (gate.bits != u_ref.bits)
		return -ENOTSUP;
	const int v = mlx_affine_bits_variant(gate.bits);
	hipFunction_t fn = (v >= 0) ? st.fn_moe_gu_wmma[v] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void *gw = gate.bufs[0];
	void *gs = gate.bufs[1];
	void *gb = gate.bufs[2];
	void *uw = u_ref.bufs[0];
	void *us = u_ref.bufs[1];
	void *ub = u_ref.bufs[2];
	uint32_t g_gs = gate.group_size;
	uint32_t u_gs = u_ref.group_size;
	uint32_t gs_dt = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gb_dt = static_cast<uint32_t>(gate.plane_dtypes[2]);
	uint32_t us_dt = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t ub_dt = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	uint32_t gw_rb = gate.row_bytes[0];
	uint32_t gs_rb = gate.row_bytes[1];
	uint32_t gb_rb = gate.row_bytes[2];
	uint32_t uw_rb = u_ref.row_bytes[0];
	uint32_t us_rb = u_ref.row_bytes[1];
	uint32_t ub_rb = u_ref.row_bytes[2];
	uint64_t gw_str = gate.expert_stride[0];
	uint64_t gs_str = gate.expert_stride[1];
	uint64_t gb_str = gate.expert_stride[2];
	uint64_t uw_str = u_ref.expert_stride[0];
	uint64_t us_str = u_ref.expert_stride[1];
	uint64_t ub_str = u_ref.expert_stride[2];
	uint32_t up_off = fused_gate_up ? d_ff_exp : 0u;

	return lc.launch(fn, wmma_tiles(d_ff_exp), max_tiles, 128u, 0u, sorted_x, gw, gs, gb, uw,
	                 us, ub, tile_map, tile_count_buf, sorted_act, d_model, d_ff_exp, g_gs,
	                 u_gs, gs_dt, gb_dt, us_dt, ub_dt, gw_rb, gs_rb, gb_rb, uw_rb, us_rb, ub_rb,
	                 gw_str, gs_str, gb_str, uw_str, us_str, ub_str, up_off);
}

int mlx_launch_moe_grouped_down(const void *state, const HipQuantLaunchCtx &lc, void *sorted_act,
                                const HipExpertWeight &down, void *tile_map, void *tile_count_buf,
                                void *sorted_out, uint32_t max_tiles, uint32_t d_ff_exp,
                                uint32_t d_model, uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!down.valid() || down.plane_layouts[0] != PlaneLayout::RowMajor ||
	    down.plane_layouts[1] != PlaneLayout::RowMajor ||
	    down.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(down.n_planes, down.bits, down.group_size, d_ff_exp, d_model,
	                      down.plane_dtypes, down.row_bytes, down.expert_stride))
		return -EINVAL;
	const int v = mlx_affine_bits_variant(down.bits);
	hipFunction_t fn = (v >= 0) ? st.fn_moe_dn_wmma[v] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void *dw = down.bufs[0];
	void *ds = down.bufs[1];
	void *db = down.bufs[2];
	uint32_t group_size = down.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t bias_dtype = static_cast<uint32_t>(down.plane_dtypes[2]);
	uint32_t w_rb = down.row_bytes[0];
	uint32_t s_rb = down.row_bytes[1];
	uint32_t b_rb = down.row_bytes[2];
	uint64_t w_str = down.expert_stride[0];
	uint64_t s_str = down.expert_stride[1];
	uint64_t b_str = down.expert_stride[2];

	return lc.launch(fn, wmma_tiles(d_model), max_tiles, 128u, 0u, sorted_act, dw, ds, db,
	                 tile_map, tile_count_buf, sorted_out, d_ff_exp, d_model, group_size,
	                 scale_dtype, bias_dtype, w_rb, s_rb, b_rb, w_str, s_str, b_str);
}

/*
 * Per-layer grouped-MoE gate for MLX experts: gate / up share one bit width (possibly with different
 * group_size values), every projection is a valid 3-plane RowMajor bundle for its own shape, and the
 * matching grouped kernels are loaded. Mirrors mlx_launch_moe_grouped_gate_up / _down.
 */
bool mlx_supports_grouped_moe_layer(const void *state, const HipExpertWeight &gate,
                                    const HipExpertWeight &up, bool fused_gate_up,
                                    const HipExpertWeight &down, uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const MlxHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (u_ref.K != gate.K || u_ref.R != gate.R)
		return false;
	for (const HipExpertWeight *w : {&gate, &u_ref, &down}) {
		if (!w->valid() || w->plane_layouts[0] != PlaneLayout::RowMajor ||
		    w->plane_layouts[1] != PlaneLayout::RowMajor ||
		    w->plane_layouts[2] != PlaneLayout::RowMajor ||
		    !mlx_planes_valid(w->n_planes, w->bits, w->group_size, w->K, w->R,
		                      w->plane_dtypes, w->row_bytes, w->expert_stride))
			return false;
	}
	if (gate.bits != u_ref.bits)
		return false;
	const int gv = mlx_affine_bits_variant(gate.bits);
	const int dv = mlx_affine_bits_variant(down.bits);
	return gv >= 0 && dv >= 0 && st.fn_moe_gu_wmma[gv] && st.fn_moe_dn_wmma[dv];
}

} /* namespace hip_quant_detail */
} /* namespace cinder */
