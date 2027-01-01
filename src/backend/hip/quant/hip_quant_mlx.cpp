/*
 * Cinder: backend/hip/quant/hip_quant_mlx.cpp
 *
 * HIP quantization handler for WeightFormat::MlxAffine (native zero-copy
 * 3-plane weights, scales, and biases): plane/bundle validation, kernel
 * resolution, dense launches, and vtable export. MoE dispatch lives in
 * hip_quant_mlx_moe.cpp.
 */

#include "backend/hip/quant/hip_quant_mlx.h"

#include "backend/hip/quant/hip_quant_common.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstdint>

namespace cinder
{
namespace hip_quant_detail
{

bool mlx_planes_valid(uint32_t n_planes, uint32_t bits, uint32_t group_size, uint32_t K, uint32_t R,
                      const PlaneDtype *dtypes, const uint32_t *row_bytes,
                      const uint64_t *exp_strides)
{
	if (n_planes != 3u)
		return false;
	if (!mlx_affine_bits_supported(bits) || !mlx_affine_group_size_supported(group_size))
		return false;
	if (K == 0u || (K % group_size) != 0u)
		return false;
	if (dtypes[0] != PlaneDtype::U32 || !plane_dtype_is_float(dtypes[1]) ||
	    !plane_dtype_is_float(dtypes[2]))
		return false;

	uint64_t w_words = 0u;
	uint64_t min_rb0 = 0u;
	if (!mlx_affine_row_words(K, bits, w_words) ||
	    __builtin_mul_overflow(w_words, 4ull, &min_rb0))
		return false;
	const uint64_t s_bytes = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
	const uint64_t b_bytes = static_cast<uint64_t>(plane_dtype_bytes(dtypes[2]));
	const uint64_t n_groups = static_cast<uint64_t>(K / group_size);
	const uint64_t min_rb1 = n_groups * s_bytes;
	const uint64_t min_rb2 = n_groups * b_bytes;
	if (s_bytes == 0u || b_bytes == 0u)
		return false;
	if (static_cast<uint64_t>(row_bytes[0]) < min_rb0 || (row_bytes[0] & 3u) != 0u ||
	    static_cast<uint64_t>(row_bytes[1]) < min_rb1 ||
	    (static_cast<uint64_t>(row_bytes[1]) % s_bytes) != 0u ||
	    static_cast<uint64_t>(row_bytes[2]) < min_rb2 ||
	    (static_cast<uint64_t>(row_bytes[2]) % b_bytes) != 0u)
		return false;

	if (exp_strides) {
		if (R == 0u)
			return false;
		const uint64_t elem_align[3] = {4ull, s_bytes, b_bytes};
		for (uint32_t p = 0u; p < 3u; p++) {
			uint64_t min_str = 0u;
			if ((exp_strides[p] % elem_align[p]) != 0u ||
			    __builtin_mul_overflow(static_cast<uint64_t>(R),
			                           static_cast<uint64_t>(row_bytes[p]), &min_str) ||
			    exp_strides[p] < min_str)
				return false;
		}
	}
	return true;
}

} /* namespace hip_quant_detail */

namespace
{

using hip_quant_detail::MatmulRoute;
using hip_quant_detail::mlx_planes_valid;
using hip_quant_detail::route_matmul;
using hip_quant_detail::wmma_tiles;

int mlx_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.n_planes != 3u || K == 0u || R == 0u)
		return -EINVAL;
	if (!mlx_affine_bits_supported(wb.bits) || !mlx_affine_group_size_supported(wb.group_size))
		return -ENOTSUP;

	PlaneDtype dtypes[3];
	uint32_t row_bytes[3];
	uint64_t exp_strides[3] = {};
	for (uint32_t p = 0u; p < 3u; p++) {
		if (wb.planes[p].layout != PlaneLayout::RowMajor ||
		    wb.planes[p].tile_row_phase != 0u)
			return -EINVAL;
		dtypes[p] = wb.planes[p].dtype;
		row_bytes[p] = wb.planes[p].row_bytes;
		if (is_expert) {
			if (wb.planes[p].expert_stride != 0u) {
				exp_strides[p] = wb.planes[p].expert_stride;
			} else if (__builtin_mul_overflow(static_cast<uint64_t>(R),
			                                  static_cast<uint64_t>(row_bytes[p]),
			                                  &exp_strides[p])) {
				return -EINVAL;
			}
		}
	}
	if (!mlx_planes_valid(wb.n_planes, wb.bits, wb.group_size, K, R, dtypes, row_bytes,
	                      is_expert ? exp_strides : nullptr))
		return -EINVAL;
	return 0;
}

int mlx_load_functions(void *state, void *loader_ctx, HipQuantGetFn get_fn,
                       const HipQuantDeviceOps * /*dev_ops*/)
{
	auto &st = *static_cast<MlxHipState *>(state);
	static const char *const kMatmulNames[kMlxAffineBitVariants] = {
		"matmul_mlx_q2", "matmul_mlx_q3", "matmul_mlx_q4",
		"matmul_mlx_q5", "matmul_mlx_q6", "matmul_mlx_q8",
	};
	static const char *const kMoeGuNames[kMlxAffineBitVariants] = {
		"moe_gate_up_swiglu_mlx_q2", "moe_gate_up_swiglu_mlx_q3",
		"moe_gate_up_swiglu_mlx_q4", "moe_gate_up_swiglu_mlx_q5",
		"moe_gate_up_swiglu_mlx_q6", "moe_gate_up_swiglu_mlx_q8",
	};
	static const char *const kMoeDnNames[kMlxAffineBitVariants] = {
		"moe_down_weighted_reduce_mlx_q2", "moe_down_weighted_reduce_mlx_q3",
		"moe_down_weighted_reduce_mlx_q4", "moe_down_weighted_reduce_mlx_q5",
		"moe_down_weighted_reduce_mlx_q6", "moe_down_weighted_reduce_mlx_q8",
	};
	static const char *const kMatmulWmmaNames[kMlxWmmaVariants] = {
		"matmul_mlx_q2_wmma", "matmul_mlx_q3_wmma", "matmul_mlx_q4_wmma",
		"matmul_mlx_q5_wmma", "matmul_mlx_q6_wmma", "matmul_mlx_q8_wmma",
	};
	static const char *const kMoeGuWmmaNames[kMlxWmmaVariants] = {
		"moe_grouped_gate_up_swiglu_mlx_q2_wmma", "moe_grouped_gate_up_swiglu_mlx_q3_wmma",
		"moe_grouped_gate_up_swiglu_mlx_q4_wmma", "moe_grouped_gate_up_swiglu_mlx_q5_wmma",
		"moe_grouped_gate_up_swiglu_mlx_q6_wmma", "moe_grouped_gate_up_swiglu_mlx_q8_wmma",
	};
	static const char *const kMoeDnWmmaNames[kMlxWmmaVariants] = {
		"moe_grouped_down_mlx_q2_wmma", "moe_grouped_down_mlx_q3_wmma",
		"moe_grouped_down_mlx_q4_wmma", "moe_grouped_down_mlx_q5_wmma",
		"moe_grouped_down_mlx_q6_wmma", "moe_grouped_down_mlx_q8_wmma",
	};
	int rc = get_fn(loader_ctx, "embed_lookup_mlx", st.fn_embed);
	if (rc != 0)
		return rc;
	for (int i = 0; i < 6; i++) {
		if ((rc = get_fn(loader_ctx, kMatmulNames[i], st.fn_matmul[i])) != 0)
			return rc;
	}
	for (int i = 0; i < 6; i++) {
		if ((rc = get_fn(loader_ctx, kMoeGuNames[i], st.fn_moe_gu[i])) != 0)
			return rc;
	}
	if ((rc = get_fn(loader_ctx, "moe_gate_up_swiglu_mlx_generic", st.fn_moe_gu_generic)) != 0)
		return rc;
	for (int i = 0; i < 6; i++) {
		if ((rc = get_fn(loader_ctx, kMoeDnNames[i], st.fn_moe_dn[i])) != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kMlxWmmaVariants; i++) {
		if ((rc = get_fn(loader_ctx, kMatmulWmmaNames[i], st.fn_matmul_wmma[i])) != 0)
			return rc;
		if ((rc = get_fn(loader_ctx, kMoeGuWmmaNames[i], st.fn_moe_gu_wmma[i])) != 0)
			return rc;
		if ((rc = get_fn(loader_ctx, kMoeDnWmmaNames[i], st.fn_moe_dn_wmma[i])) != 0)
			return rc;
	}
	static const char *const kGateUpNames[kMlxAffineBitVariants] = {
		"matmul_mlx_gate_up_swiglu_q2", "matmul_mlx_gate_up_swiglu_q3",
		"matmul_mlx_gate_up_swiglu_q4", "matmul_mlx_gate_up_swiglu_q5",
		"matmul_mlx_gate_up_swiglu_q6", "matmul_mlx_gate_up_swiglu_q8",
	};
	for (uint32_t i = 0u; i < kMlxAffineBitVariants; i++) {
		if ((rc = get_fn(loader_ctx, kGateUpNames[i], st.fn_gate_up_swiglu[i])) != 0)
			return rc;
	}
	if ((rc = get_fn(loader_ctx, "matmul_mlx_blocks", st.fn_matmul_blocks)) != 0)
		return rc;
	return 0;
}

void mlx_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<MlxHipState *>(state) = MlxHipState{};
}

int mlx_launch_embed(const void *state, const HipQuantLaunchCtx &lc, const HipWeight &emb,
                     void *token_ids_buf, void *out_ptr, uint32_t n_tokens, uint32_t d_model,
                     int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!st.fn_embed || !emb.valid() || emb.plane_layouts[0] != PlaneLayout::RowMajor ||
	    emb.plane_layouts[1] != PlaneLayout::RowMajor ||
	    emb.plane_layouts[2] != PlaneLayout::RowMajor || emb.tile_row_phase[0] != 0u ||
	    emb.tile_row_phase[1] != 0u || emb.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(emb.n_planes, emb.bits, emb.group_size, d_model, emb.R,
	                      emb.plane_dtypes, emb.row_bytes, nullptr))
		return -EINVAL;

	void *w_buf = emb.bufs[0];
	void *s_buf = emb.bufs[1];
	void *b_buf = emb.bufs[2];
	void *tok_ptr = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	uint32_t bits = emb.bits;
	uint32_t group_size = emb.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(emb.plane_dtypes[1]);
	uint32_t bias_dtype = static_cast<uint32_t>(emb.plane_dtypes[2]);
	uint32_t w_rb = emb.row_bytes[0];
	uint32_t s_rb = emb.row_bytes[1];
	uint32_t b_rb = emb.row_bytes[2];

	return lc.launch(st.fn_embed, n_tokens, 1u, 256u, 0u, w_buf, s_buf, b_buf, tok_ptr, out_ptr,
	                 n_tokens, d_model, bits, group_size, scale_dtype, bias_dtype, w_rb, s_rb,
	                 b_rb, single_tok_id);
}

int mlx_launch_matmul(const void *state, const HipQuantLaunchCtx &lc, void *x, uint32_t n_tokens,
                      const HipWeight &w, void *bias, void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!w.valid() || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.plane_layouts[1] != PlaneLayout::RowMajor ||
	    w.plane_layouts[2] != PlaneLayout::RowMajor || w.tile_row_phase[0] != 0u ||
	    w.tile_row_phase[1] != 0u || w.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(w.n_planes, w.bits, w.group_size, w.K, w.R, w.plane_dtypes,
	                      w.row_bytes, nullptr))
		return -EINVAL;
	const int v = mlx_affine_bits_variant(w.bits);
	const MatmulRoute route = route_matmul(lc, n_tokens);
	if (route == MatmulRoute::Unsupported)
		return -ENOTSUP;
	const bool use_wmma = (route == MatmulRoute::Wmma);
	hipFunction_t fn = (v >= 0) ? (use_wmma ? st.fn_matmul_wmma[v] : st.fn_matmul[v]) : nullptr;
	if (!fn)
		return -ENOTSUP;

	void *w_buf = w.bufs[0];
	void *s_buf = w.bufs[1];
	void *b_buf = w.bufs[2];
	void *bias_p = bias ? bias : lc.dummy_buf;
	uint32_t K = w.K;
	uint32_t R = w.R;
	uint32_t group_size = w.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t bias_dtype = static_cast<uint32_t>(w.plane_dtypes[2]);
	uint32_t w_rb = w.row_bytes[0];
	uint32_t s_rb = w.row_bytes[1];
	uint32_t b_rb = w.row_bytes[2];
	uint32_t has_bias = bias ? 1u : 0u;

	if (use_wmma)
		return lc.launch(fn, wmma_tiles(w.R), wmma_tiles(n_tokens), 128u, 0u, x, w_buf,
		                 s_buf, b_buf, bias_p, y, n_tokens, K, R, group_size, scale_dtype,
		                 bias_dtype, w_rb, s_rb, b_rb, has_bias);
	const unsigned int row_blocks = (w.R + 3u) / 4u;
	const unsigned int tok_blocks = (n_tokens + 7u) / 8u;
	return lc.launch(fn, row_blocks, tok_blocks, 128u, 0u, x, w_buf, s_buf, b_buf, bias_p, y,
	                 n_tokens, K, R, group_size, scale_dtype, bias_dtype, w_rb, s_rb, b_rb,
	                 has_bias);
}

int mlx_launch_gate_up_swiglu(const void *state, const HipQuantLaunchCtx &lc, void *x,
                              uint32_t n_tokens, const HipWeight &gate, const HipWeight &up,
                              void *out)
{
	if (n_tokens == 0u || gate.R == 0u || gate.K == 0u)
		return 0;
	if (!x || !out)
		return -EINVAL;
	if (gate.K != up.K || gate.R != up.R)
		return -EINVAL;
	if (!gate.valid() || !up.valid() || gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[1] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[2] != PlaneLayout::RowMajor ||
	    up.plane_layouts[0] != PlaneLayout::RowMajor ||
	    up.plane_layouts[1] != PlaneLayout::RowMajor ||
	    up.plane_layouts[2] != PlaneLayout::RowMajor || gate.tile_row_phase[0] != 0u ||
	    gate.tile_row_phase[1] != 0u || gate.tile_row_phase[2] != 0u ||
	    up.tile_row_phase[0] != 0u || up.tile_row_phase[1] != 0u ||
	    up.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(gate.n_planes, gate.bits, gate.group_size, gate.K, gate.R,
	                      gate.plane_dtypes, gate.row_bytes, nullptr) ||
	    !mlx_planes_valid(up.n_planes, up.bits, up.group_size, up.K, up.R, up.plane_dtypes,
	                      up.row_bytes, nullptr))
		return -EINVAL;
	if (route_matmul(lc, n_tokens) != MatmulRoute::Scalar)
		return -ENOTSUP;
	if (gate.bits != up.bits || gate.group_size != up.group_size)
		return -ENOTSUP;
	const auto &st = *static_cast<const MlxHipState *>(state);
	const int v = mlx_affine_bits_variant(gate.bits);
	hipFunction_t fn = (v >= 0) ? st.fn_gate_up_swiglu[v] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void *gw = gate.bufs[0];
	void *gs = gate.bufs[1];
	void *gb = gate.bufs[2];
	void *uw = up.bufs[0];
	void *us = up.bufs[1];
	void *ub = up.bufs[2];
	uint32_t K = gate.K;
	uint32_t R = gate.R;
	uint32_t group_size = gate.group_size;
	uint32_t gs_dt = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gb_dt = static_cast<uint32_t>(gate.plane_dtypes[2]);
	uint32_t us_dt = static_cast<uint32_t>(up.plane_dtypes[1]);
	uint32_t ub_dt = static_cast<uint32_t>(up.plane_dtypes[2]);
	uint32_t gw_rb = gate.row_bytes[0];
	uint32_t gs_rb = gate.row_bytes[1];
	uint32_t gb_rb = gate.row_bytes[2];
	uint32_t uw_rb = up.row_bytes[0];
	uint32_t us_rb = up.row_bytes[1];
	uint32_t ub_rb = up.row_bytes[2];

	const unsigned int row_blocks = (gate.R + 3u) / 4u;
	return lc.launch(fn, row_blocks, n_tokens, 128u, 0u, x, gw, gs, gb, uw, us, ub, out,
	                 n_tokens, K, R, group_size, gs_dt, gb_dt, us_dt, ub_dt, gw_rb, gs_rb,
	                 gb_rb, uw_rb, us_rb, ub_rb);
}

int mlx_launch_matmul_blocks(const void *state, const HipQuantLaunchCtx &lc, void *x,
                             uint32_t n_tokens, const HipWeight &w, void *y,
                             uint32_t y_stride_floats, uint32_t n_blocks, const void *block_flags,
                             const void *block_ids, const void *block_counts,
                             uint32_t max_hot_blocks, bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	if (use_ids && (!block_ids || !block_counts || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (!block_flags || n_blocks == 0u))
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!st.fn_matmul_blocks)
		return -ENOTSUP;
	if (!w.valid() || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.plane_layouts[1] != PlaneLayout::RowMajor ||
	    w.plane_layouts[2] != PlaneLayout::RowMajor || w.tile_row_phase[0] != 0u ||
	    w.tile_row_phase[1] != 0u || w.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(w.n_planes, w.bits, w.group_size, w.K, w.R, w.plane_dtypes,
	                      w.row_bytes, nullptr))
		return -EINVAL;

	void *w_buf = w.bufs[0];
	void *s_buf = w.bufs[1];
	void *b_buf = w.bufs[2];
	uint32_t K = w.K;
	uint32_t R = w.R;
	uint32_t bits = w.bits;
	uint32_t group_size = w.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t bias_dtype = static_cast<uint32_t>(w.plane_dtypes[2]);
	uint32_t w_rb = w.row_bytes[0];
	uint32_t s_rb = w.row_bytes[1];
	uint32_t b_rb = w.row_bytes[2];
	void *flags_p = block_flags ? const_cast<void *>(block_flags) : lc.dummy_buf;
	void *ids_p = block_ids ? const_cast<void *>(block_ids) : lc.dummy_buf;
	void *counts_p = block_counts ? const_cast<void *>(block_counts) : lc.dummy_buf;
	uint32_t use_ids_u32 = use_ids ? 1u : 0u;
	const unsigned int grid_blocks = use_ids ? max_hot_blocks : n_blocks;

	return lc.launch(st.fn_matmul_blocks, grid_blocks * 32u, n_tokens, 128u, 0u, x, w_buf,
	                 s_buf, b_buf, y, n_tokens, K, R, bits, group_size, scale_dtype, bias_dtype,
	                 w_rb, s_rb, b_rb, y_stride_floats, n_blocks, flags_p, ids_p, counts_p,
	                 max_hot_blocks, use_ids_u32);
}

const HipQuantOps kMlxHipOps = {
	WeightFormat::MlxAffine,
	"mlx_affine",
	&mlx_load_functions,
	&mlx_reset,
	&mlx_validate_bundle,
	&mlx_launch_embed,
	&mlx_launch_matmul,
	&hip_quant_detail::mlx_launch_moe_gate_up,
	&hip_quant_detail::mlx_launch_moe_down,
	&hip_quant_detail::mlx_launch_moe_grouped_gate_up,
	&hip_quant_detail::mlx_launch_moe_grouped_down,
	&hip_quant_detail::mlx_supports_grouped_moe_layer,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	&mlx_launch_matmul_blocks,
	&mlx_launch_gate_up_swiglu,
};

} /* namespace */

const HipQuantOps &mlx_hip_ops()
{
	return kMlxHipOps;
}

} /* namespace cinder */
