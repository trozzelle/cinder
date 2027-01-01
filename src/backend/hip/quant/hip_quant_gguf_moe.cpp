/*
 * Cinder: backend/hip/quant/hip_quant_gguf_moe.cpp
 *
 * MoE and SiTU expert kernel launchers and grouped-MoE eligibility checks
 * for WeightFormat::GgmlBlock on HIP.
 */

#include "backend/hip/quant/hip_quant_gguf.h"

#include "backend/hip/quant/hip_quant_common.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstdint>
#include <initializer_list>

namespace cinder
{
namespace hip_quant_detail
{

bool ggml_expert_planes_valid(const HipExpertWeight &w)
{
	if (w.format != WeightFormat::GgmlBlock || (w.format_flags & ~kGgmlKnownFlagsMask) != 0u ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor || w.K == 0u || w.R == 0u ||
	    w.row_bytes[0] == 0u)
		return false;
	const bool has_gs = ggml_has_global_scale(w.format_flags);
	if (w.n_planes != (has_gs ? 2u : 1u))
		return false;
	if (w.n_local > 0u && !w.bufs[0])
		return false;
	if (has_gs) {
		if ((w.n_local > 0u && !w.bufs[1]) || w.plane_dtypes[1] != PlaneDtype::F32 ||
		    w.plane_layouts[1] != PlaneLayout::InputVec || w.row_bytes[1] != 0u ||
		    (w.expert_stride[1] != 0u && w.expert_stride[1] != 4u))
			return false;
	}
	return true;
}

int ggml_launch_moe_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *x,
                            const HipExpertWeight &gate, const HipExpertWeight &up,
                            bool fused_gate_up, void *expert_ids, void *moe_act, uint32_t n_tokens,
                            uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k, uint32_t exp_start,
                            uint32_t exp_end)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !moe_act)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!ggml_expert_planes_valid(gate) || !ggml_expert_planes_valid(u_ref))
		return -EINVAL;
	if (!ggml_type_is_pure(gate.type) || !ggml_type_is_pure(u_ref.type))
		return -ENOTSUP;
	if (exp_start >= exp_end)
		return 0;
	if (gate.n_local < (exp_end - exp_start) || u_ref.n_local < (exp_end - exp_start))
		return -EINVAL;

	void *g_buf = gate.bufs[0];
	void *u_buf = u_ref.bufs[0];
	uint32_t grb = gate.row_bytes[0];
	uint32_t urb = u_ref.row_bytes[0];
	uint64_t gstr = gate.expert_stride[0];
	uint64_t ustr = u_ref.expert_stride[0];
	uint64_t uoff = fused_gate_up
	                        ? (static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(grb))
	                        : 0ull;
	void *g_gs = ggml_gscale_ptr(gate, lc.dummy_buf);
	uint32_t g_hgs = ggml_has_global_scale(gate.format_flags) ? 1u : 0u;
	uint64_t g_gstr = ggml_gscale_stride(gate);
	void *u_gs = ggml_gscale_ptr(u_ref, lc.dummy_buf);
	uint32_t u_hgs = ggml_has_global_scale(u_ref.format_flags) ? 1u : 0u;
	uint64_t u_gstr = ggml_gscale_stride(u_ref);
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;

	if (gate.type == u_ref.type) {
		hipFunction_t fn = ggml_moe_gu_fn(st, gate.type);
		if (!fn)
			return -ENOTSUP;
		return lc.launch(fn, row_blocks, n_tokens * top_k, 128u, 0u, x, g_buf, u_buf,
		                 expert_ids, moe_act, n_tokens, d_model, d_ff_exp, top_k, exp_start,
		                 exp_end, grb, urb, gstr, ustr, uoff, g_gs, g_hgs, g_gstr, u_gs,
		                 u_hgs, u_gstr);
	}

	if (!st.fn_moe_gu_generic)
		return -ENOTSUP;
	uint32_t gt = static_cast<uint32_t>(gate.type);
	uint32_t ut = static_cast<uint32_t>(u_ref.type);
	return lc.launch(st.fn_moe_gu_generic, row_blocks, n_tokens * top_k, 128u, 0u, x, g_buf,
	                 u_buf, expert_ids, moe_act, n_tokens, d_model, d_ff_exp, top_k, exp_start,
	                 exp_end, gt, ut, grb, urb, gstr, ustr, uoff, g_gs, g_hgs, g_gstr, u_gs,
	                 u_hgs, u_gstr);
}

int ggml_launch_moe_gate_up_situ(const void *state, const HipQuantLaunchCtx &lc, void *x,
                                 const HipExpertWeight &gate_up, void *expert_ids,
                                 void *expert_scale, void *moe_act, uint32_t n_tokens,
                                 uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k,
                                 uint32_t exp_start, uint32_t exp_end, float beta,
                                 float linear_beta)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !expert_scale || !moe_act)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!ggml_expert_planes_valid(gate_up) || gate_up.K != d_model ||
	    gate_up.R != 2u * d_ff_exp || !(beta > 0.0f) || !(linear_beta > 0.0f))
		return -EINVAL;
	if (!ggml_type_is_pure(gate_up.type))
		return -ENOTSUP;
	if (exp_start >= exp_end)
		return 0;
	if (gate_up.n_local < (exp_end - exp_start))
		return -EINVAL;
	const int ti = ggml_type_index(gate_up.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_gu_situ[ti] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void *w_buf = gate_up.bufs[0];
	uint32_t rb = gate_up.row_bytes[0];
	uint64_t str = gate_up.expert_stride[0];
	uint64_t uoff = static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(rb);
	void *w_gs = ggml_gscale_ptr(gate_up, lc.dummy_buf);
	uint32_t w_hgs = ggml_has_global_scale(gate_up.format_flags) ? 1u : 0u;
	uint64_t w_gstr = ggml_gscale_stride(gate_up);
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;
	return lc.launch(fn, row_blocks, n_tokens * top_k, 128u, 0u, x, w_buf, expert_ids,
	                 expert_scale, moe_act, n_tokens, d_model, d_ff_exp, top_k, exp_start,
	                 exp_end, rb, str, uoff, beta, linear_beta, w_gs, w_hgs, w_gstr);
}

int ggml_launch_moe_down(const void *state, const HipQuantLaunchCtx &lc, void *moe_act,
                         const HipExpertWeight &down, void *expert_ids, void *expert_weights,
                         void *out, uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                         uint32_t top_k, uint32_t exp_start, uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!ggml_expert_planes_valid(down))
		return -EINVAL;
	if (exp_start < exp_end && down.n_local < (exp_end - exp_start))
		return -EINVAL;
	hipFunction_t fn = ggml_moe_dn_fn(st, down.type);
	if (!fn)
		return -EINVAL;

	void *dw = down.bufs[0] ? down.bufs[0] : lc.dummy_buf;
	uint32_t drb = down.row_bytes[0];
	uint64_t dstr = down.expert_stride[0];
	void *d_gs = ggml_gscale_ptr(down, lc.dummy_buf);
	uint32_t d_hgs = ggml_has_global_scale(down.format_flags) ? 1u : 0u;
	uint64_t d_gstr = ggml_gscale_stride(down);
	const unsigned int row_blocks = (d_model + 3u) / 4u;
	return lc.launch(fn, row_blocks, n_tokens, 128u, 0u, moe_act, dw, expert_ids,
	                 expert_weights, out, n_tokens, d_model, d_ff_exp, top_k, exp_start,
	                 exp_end, drb, dstr, d_gs, d_hgs, d_gstr);
}

int ggml_launch_moe_grouped_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *sorted_x,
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
	const auto &st = *static_cast<const GgmlHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!ggml_expert_planes_valid(gate) || !ggml_expert_planes_valid(u_ref) ||
	    gate.n_local == 0u || u_ref.n_local == 0u)
		return -EINVAL;
	if (!ggml_type_is_pure(gate.type) || !ggml_type_is_pure(u_ref.type))
		return -ENOTSUP;
	/* Mixed gate / up types have no grouped kernel; ggml_supports_grouped_moe_layer vetoes such layers first. */
	if (gate.type != u_ref.type)
		return -ENOTSUP;
	const int ti = ggml_type_index(gate.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_gu_wmma[ti] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void *g_buf = gate.bufs[0];
	void *u_buf = u_ref.bufs[0];
	uint32_t grb = gate.row_bytes[0];
	uint32_t urb = u_ref.row_bytes[0];
	uint64_t gstr = gate.expert_stride[0];
	uint64_t ustr = u_ref.expert_stride[0];
	uint64_t uoff = fused_gate_up
	                        ? (static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(grb))
	                        : 0ull;
	void *g_gs = ggml_gscale_ptr(gate, lc.dummy_buf);
	uint32_t g_hgs = ggml_has_global_scale(gate.format_flags) ? 1u : 0u;
	uint64_t g_gstr = ggml_gscale_stride(gate);
	void *u_gs = ggml_gscale_ptr(u_ref, lc.dummy_buf);
	uint32_t u_hgs = ggml_has_global_scale(u_ref.format_flags) ? 1u : 0u;
	uint64_t u_gstr = ggml_gscale_stride(u_ref);
	return lc.launch(fn, wmma_tiles(d_ff_exp), max_tiles, 128u, 0u, sorted_x, g_buf, u_buf,
	                 tile_map, tile_count_buf, sorted_act, d_model, d_ff_exp, grb, urb, gstr,
	                 ustr, uoff, g_gs, g_hgs, g_gstr, u_gs, u_hgs, u_gstr);
}

int ggml_launch_moe_grouped_gate_up_situ(const void *state, const HipQuantLaunchCtx &lc,
                                         void *sorted_x, const HipExpertWeight &gate_up,
                                         void *expert_scale, void *tile_map, void *tile_count_buf,
                                         void *sorted_act, uint32_t max_tiles, uint32_t d_model,
                                         uint32_t d_ff_exp, uint32_t exp_start, float beta,
                                         float linear_beta)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !expert_scale || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!ggml_expert_planes_valid(gate_up) || gate_up.n_local == 0u || gate_up.K != d_model ||
	    gate_up.R != 2u * d_ff_exp || !(beta > 0.0f) || !(linear_beta > 0.0f))
		return -EINVAL;
	if (!ggml_type_is_pure(gate_up.type))
		return -ENOTSUP;
	const int ti = ggml_type_index(gate_up.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_gu_situ_wmma[ti] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void *w_buf = gate_up.bufs[0];
	uint32_t rb = gate_up.row_bytes[0];
	uint64_t str = gate_up.expert_stride[0];
	uint64_t uoff = static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(rb);
	void *w_gs = ggml_gscale_ptr(gate_up, lc.dummy_buf);
	uint32_t w_hgs = ggml_has_global_scale(gate_up.format_flags) ? 1u : 0u;
	uint64_t w_gstr = ggml_gscale_stride(gate_up);
	return lc.launch(fn, wmma_tiles(d_ff_exp), max_tiles, 128u, 0u, sorted_x, w_buf,
	                 expert_scale, tile_map, tile_count_buf, sorted_act, d_model, d_ff_exp,
	                 exp_start, rb, str, uoff, beta, linear_beta, w_gs, w_hgs, w_gstr);
}

int ggml_launch_moe_grouped_down(const void *state, const HipQuantLaunchCtx &lc, void *sorted_act,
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
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!ggml_expert_planes_valid(down) || down.n_local == 0u)
		return -EINVAL;
	const int ti = ggml_type_index(down.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_dn_wmma[ti] : nullptr;
	if (!fn)
		return -EINVAL;

	void *dw = down.bufs[0];
	uint32_t drb = down.row_bytes[0];
	uint64_t dstr = down.expert_stride[0];
	void *d_gs = ggml_gscale_ptr(down, lc.dummy_buf);
	uint32_t d_hgs = ggml_has_global_scale(down.format_flags) ? 1u : 0u;
	uint64_t d_gstr = ggml_gscale_stride(down);
	return lc.launch(fn, wmma_tiles(d_model), max_tiles, 128u, 0u, sorted_act, dw, tile_map,
	                 tile_count_buf, sorted_out, d_ff_exp, d_model, drb, dstr, d_gs, d_hgs,
	                 d_gstr);
}

bool ggml_supports_grouped_moe_layer(const void *state, const HipExpertWeight &gate,
                                     const HipExpertWeight &up, bool fused_gate_up,
                                     const HipExpertWeight &down, uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const GgmlHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	for (const HipExpertWeight *w : {&gate, &u_ref, &down}) {
		if (!ggml_expert_planes_valid(*w) || !ggml_type_is_pure(w->type))
			return false;
	}
	if (gate.type != u_ref.type)
		return false;
	const int gi = ggml_type_index(gate.type);
	const int di = ggml_type_index(down.type);
	return gi >= 0 && di >= 0 && st.fn_moe_gu_wmma[gi] && st.fn_moe_dn_wmma[di];
}

bool ggml_supports_grouped_moe_situ_layer(const void *state, const HipExpertWeight &gate_up,
                                          const HipExpertWeight &down)
{
	const auto &st = *static_cast<const GgmlHipState *>(state);
	for (const HipExpertWeight *w : {&gate_up, &down}) {
		if (!ggml_expert_planes_valid(*w) || !ggml_type_is_pure(w->type))
			return false;
	}
	const int gi = ggml_type_index(gate_up.type);
	const int di = ggml_type_index(down.type);
	return gi >= 0 && di >= 0 && st.fn_moe_gu_situ_wmma[gi] && st.fn_moe_dn_wmma[di];
}

} /* namespace hip_quant_detail */
} /* namespace cinder */
