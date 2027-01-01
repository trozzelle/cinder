/*
 * Cinder: backend/hip/quant/hip_quant_fp8.cpp
 *
 * HIP quantization handler for WeightFormat::Fp8Block2D (native zero-copy
 * 2-plane FP8 E4M3FN): kernel resolution, plane/bundle validation, dense
 * launches, and vtable export. MoE dispatch lives in hip_quant_fp8_moe.cpp.
 */

#include "backend/hip/quant/hip_quant_fp8.h"

#include "backend/hip/quant/hip_quant_common.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstdint>
#include <limits>

namespace cinder
{
namespace hip_quant_detail
{

bool fp8_planes_valid(GgmlType ggml_type, uint32_t n_planes, uint32_t bits, uint32_t K, uint32_t R,
                      const PlaneDtype *dtypes, const PlaneLayout *layouts,
                      const uint32_t *row_bytes, const uint16_t *tile_r, const uint16_t *tile_k,
                      const uint16_t *tile_row_phase, const uint64_t *exp_strides,
                      uint32_t &out_scale_layout, uint32_t &out_tile_r, uint32_t &out_tile_k,
                      uint32_t &out_scale_row_elems)
{
	if (ggml_type != GgmlType::Unknown || n_planes != 2u || bits != 8u || K == 0u || R == 0u)
		return false;
	if (dtypes[0] != PlaneDtype::F8E4M3 || layouts[0] != PlaneLayout::RowMajor)
		return false;
	if (tile_row_phase && tile_row_phase[0] != 0u)
		return false;
	if (row_bytes[0] != K)
		return false;
	if (!plane_dtype_is_fp8_scale(dtypes[1]))
		return false;

	const uint64_t s_elem = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
	if (s_elem == 0u)
		return false;
	const uint16_t s_phase = tile_row_phase ? tile_row_phase[1] : 0u;

	uint64_t min_s_per_exp = 0u;
	switch (layouts[1]) {
	case PlaneLayout::InputVec:
		if (s_phase != 0u)
			return false;
		out_scale_layout = 0u;
		out_tile_r = 1u;
		out_tile_k = 1u;
		out_scale_row_elems = 1u;
		min_s_per_exp = s_elem;
		break;

	case PlaneLayout::OutputVec:
		if (s_phase != 0u || static_cast<uint64_t>(row_bytes[1]) != s_elem)
			return false;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R), s_elem, &min_s_per_exp) ||
		    min_s_per_exp == 0u)
			return false;
		out_scale_layout = 1u;
		out_tile_r = 1u;
		out_tile_k = 1u;
		out_scale_row_elems = 1u;
		break;

	case PlaneLayout::Tiled2D: {
		if (tile_r[1] == 0u || tile_k[1] == 0u)
			return false;
		if (exp_strides && s_phase != 0u)
			return false;
		if (s_phase >= tile_r[1])
			return false;
		const uint64_t tr = static_cast<uint64_t>(tile_r[1]);
		const uint64_t tk = static_cast<uint64_t>(tile_k[1]);
		const uint64_t sk = (static_cast<uint64_t>(K) / tk) +
		                    ((static_cast<uint64_t>(K) % tk) != 0u ? 1u : 0u);
		uint64_t exp_rb = 0u;
		if (sk == 0u || __builtin_mul_overflow(sk, s_elem, &exp_rb) ||
		    exp_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
		    static_cast<uint64_t>(row_bytes[1]) != exp_rb)
			return false;
		uint64_t eff_rows = 0u;
		if (__builtin_add_overflow(static_cast<uint64_t>(s_phase), static_cast<uint64_t>(R),
		                           &eff_rows))
			return false;
		const uint64_t sr = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
		if (sr == 0u || __builtin_mul_overflow(sr, exp_rb, &min_s_per_exp) ||
		    min_s_per_exp == 0u)
			return false;
		out_scale_layout = 2u;
		out_tile_r = static_cast<uint32_t>(tile_r[1]);
		out_tile_k = static_cast<uint32_t>(tile_k[1]);
		out_scale_row_elems = static_cast<uint32_t>(sk);
		break;
	}

	default:
		return false;
	}

	if (exp_strides) {
		uint64_t min_w_str = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
		                           static_cast<uint64_t>(row_bytes[0]), &min_w_str) ||
		    exp_strides[0] < min_w_str)
			return false;
		if (layouts[1] == PlaneLayout::InputVec) {
			if (exp_strides[1] != 0u &&
			    ((exp_strides[1] % s_elem) != 0u || exp_strides[1] < s_elem))
				return false;
		} else {
			if ((exp_strides[1] % s_elem) != 0u || exp_strides[1] < min_s_per_exp)
				return false;
		}
	}
	return true;
}

} /* namespace hip_quant_detail */

namespace
{

using hip_quant_detail::fp8_planes_valid;
using hip_quant_detail::fp8_wmma_native_ok;
using hip_quant_detail::MatmulRoute;
using hip_quant_detail::route_matmul;
using hip_quant_detail::wmma_tiles;

int fp8_hip_load_functions(void *state, void *loader_ctx, HipQuantGetFn get_fn,
                           const HipQuantDeviceOps *dev_ops)
{
	auto &st = *static_cast<Fp8HipState *>(state);
	struct Spec {
		const char *name;
		hipFunction_t Fp8HipState::*slot;
		bool optional;
	};
	static const Spec kSpecs[] = {
		{"embed_lookup_fp8", &Fp8HipState::fn_embed, false},
		{"matmul_fp8_gemv", &Fp8HipState::fn_gemv, false},
		{"matmul_fp8_gemm", &Fp8HipState::fn_gemm, false},
		{"moe_gate_up_swiglu_fp8", &Fp8HipState::fn_moe_gu, false},
		{"moe_down_weighted_reduce_fp8", &Fp8HipState::fn_moe_dn, false},
		{"matmul_fp8_wmma_fp8", &Fp8HipState::fn_gemm_wmma_fp8, true},
		{"matmul_fp8_wmma_f16", &Fp8HipState::fn_gemm_wmma_f16, false},
		{"moe_grouped_gate_up_swiglu_fp8_wmma_fp8", &Fp8HipState::fn_moe_gu_wmma_fp8, true},
		{"moe_grouped_gate_up_swiglu_fp8_wmma_f16", &Fp8HipState::fn_moe_gu_wmma_f16,
	         false},
		{"moe_grouped_down_fp8_wmma_fp8", &Fp8HipState::fn_moe_dn_wmma_fp8, true},
		{"moe_grouped_down_fp8_wmma_f16", &Fp8HipState::fn_moe_dn_wmma_f16, false},
		{"matmul_fp8_blocks", &Fp8HipState::fn_matmul_blocks, false},
	};
	for (const auto &sp : kSpecs) {
		const HipQuantGetFn lookup = (sp.optional && dev_ops && dev_ops->get_optional_fn)
		                                     ? dev_ops->get_optional_fn
		                                     : get_fn;
		void *ctx = (sp.optional && dev_ops && dev_ops->get_optional_fn) ? dev_ops->ctx
		                                                                 : loader_ctx;
		int rc = lookup(ctx, sp.name, st.*(sp.slot));
		if (rc != 0) {
			if (sp.optional && rc == -ENOTSUP) {
				st.*(sp.slot) = nullptr;
				continue;
			}
			return rc;
		}
	}
	return 0;
}

void fp8_hip_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<Fp8HipState *>(state) = Fp8HipState{};
}

int fp8_hip_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.ggml_type != GgmlType::Unknown || wb.n_planes != 2u || wb.bits != 8u || K == 0u ||
	    R == 0u)
		return -EINVAL;

	PlaneDtype dtypes[2]{};
	PlaneLayout layouts[2]{};
	uint32_t row_bytes[2]{};
	uint16_t tile_r[2]{};
	uint16_t tile_k[2]{};
	uint16_t tile_row_phase[2]{};
	uint64_t exp_strides[2]{};

	for (uint32_t p = 0u; p < 2u; p++) {
		dtypes[p] = wb.planes[p].dtype;
		layouts[p] = wb.planes[p].layout;
		row_bytes[p] = wb.planes[p].row_bytes;
		tile_r[p] = wb.planes[p].tile_r;
		tile_k[p] = wb.planes[p].tile_k;
		tile_row_phase[p] = wb.planes[p].tile_row_phase;
	}

	if (is_expert) {
		if (wb.planes[0].expert_stride != 0u) {
			exp_strides[0] = wb.planes[0].expert_stride;
		} else if (__builtin_mul_overflow(static_cast<uint64_t>(R),
		                                  static_cast<uint64_t>(row_bytes[0]),
		                                  &exp_strides[0])) {
			return -EINVAL;
		}

		if (layouts[1] == PlaneLayout::InputVec) {
			/* 0 means shared scalar scale across all experts; >0 is per-expert stride */
			exp_strides[1] = wb.planes[1].expert_stride;
		} else if (wb.planes[1].expert_stride != 0u) {
			exp_strides[1] = wb.planes[1].expert_stride;
		} else if (layouts[1] == PlaneLayout::OutputVec) {
			if (__builtin_mul_overflow(static_cast<uint64_t>(R),
			                           static_cast<uint64_t>(row_bytes[1]),
			                           &exp_strides[1]))
				return -EINVAL;
		} else if (layouts[1] == PlaneLayout::Tiled2D) {
			if (tile_r[1] == 0u)
				return -EINVAL;
			const uint64_t tr = static_cast<uint64_t>(tile_r[1]);
			const uint64_t sr = (static_cast<uint64_t>(R) / tr) +
			                    ((static_cast<uint64_t>(R) % tr) != 0u ? 1u : 0u);
			if (__builtin_mul_overflow(sr, static_cast<uint64_t>(row_bytes[1]),
			                           &exp_strides[1]))
				return -EINVAL;
		}
	}

	uint32_t scale_layout = 0u, tr_u32 = 0u, tk_u32 = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(wb.ggml_type, wb.n_planes, wb.bits, K, R, dtypes, layouts, row_bytes,
	                      tile_r, tile_k, tile_row_phase, is_expert ? exp_strides : nullptr,
	                      scale_layout, tr_u32, tk_u32, scale_row_elems))
		return -EINVAL;

	/* When caller populated plane nbytes, also verify they cover the required span */
	if (wb.planes[0].nbytes != 0u) {
		uint64_t w_need = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
		                           static_cast<uint64_t>(row_bytes[0]), &w_need) ||
		    wb.planes[0].nbytes < w_need)
			return -EINVAL;
	}
	if (wb.planes[1].nbytes != 0u) {
		const uint64_t s_elem = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
		uint64_t s_need = s_elem;
		if (layouts[1] == PlaneLayout::OutputVec) {
			if (__builtin_mul_overflow(static_cast<uint64_t>(R), s_elem, &s_need))
				return -EINVAL;
		} else if (layouts[1] == PlaneLayout::Tiled2D) {
			uint64_t eff_rows = 0u;
			if (__builtin_add_overflow(static_cast<uint64_t>(tile_row_phase[1]),
			                           static_cast<uint64_t>(R), &eff_rows))
				return -EINVAL;
			const uint64_t tr = static_cast<uint64_t>(tile_r[1]);
			const uint64_t sr = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
			if (__builtin_mul_overflow(sr, static_cast<uint64_t>(row_bytes[1]),
			                           &s_need))
				return -EINVAL;
		}
		if (wb.planes[1].nbytes < s_need)
			return -EINVAL;
	}
	return 0;
}

int fp8_hip_launch_embed(const void *state, const HipQuantLaunchCtx &lc, const HipWeight &emb,
                         void *token_ids_buf, void *out_ptr, uint32_t n_tokens, uint32_t d_model,
                         int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!st.fn_embed || !emb.valid() || (emb.K != 0u && emb.K != d_model))
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(emb.type, emb.n_planes, emb.bits, d_model, emb.R, emb.plane_dtypes,
	                      emb.plane_layouts, emb.row_bytes, emb.tile_r, emb.tile_k,
	                      emb.tile_row_phase, nullptr, scale_layout, tile_r, tile_k,
	                      scale_row_elems))
		return -EINVAL;

	void *w_buf = emb.bufs[0];
	void *s_buf = emb.bufs[1];
	void *tok_ptr = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	uint32_t scale_dtype = static_cast<uint32_t>(emb.plane_dtypes[1]);
	uint32_t w_rb = emb.row_bytes[0];
	uint32_t tile_row_phase = static_cast<uint32_t>(emb.tile_row_phase[1]);

	return lc.launch(st.fn_embed, n_tokens, 1u, 256u, 0u, w_buf, s_buf, tok_ptr, out_ptr,
	                 n_tokens, d_model, scale_dtype, scale_layout, w_rb, tile_r, tile_k,
	                 scale_row_elems, tile_row_phase, single_tok_id);
}

int fp8_hip_launch_matmul(const void *state, const HipQuantLaunchCtx &lc, void *x,
                          uint32_t n_tokens, const HipWeight &w, void *bias, void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!w.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(w.type, w.n_planes, w.bits, w.K, w.R, w.plane_dtypes, w.plane_layouts,
	                      w.row_bytes, w.tile_r, w.tile_k, w.tile_row_phase, nullptr,
	                      scale_layout, tile_r, tile_k, scale_row_elems))
		return -EINVAL;

	const MatmulRoute route = route_matmul(lc, n_tokens);
	if (route == MatmulRoute::Unsupported)
		return -ENOTSUP;
	const bool use_wmma = (route == MatmulRoute::Wmma);
	const bool use_gemv = !use_wmma && (n_tokens == 1u);
	hipFunction_t fn = use_wmma ? ((st.fn_gemm_wmma_fp8 != nullptr &&
	                                fp8_wmma_native_ok(scale_layout, tile_k))
	                                       ? st.fn_gemm_wmma_fp8
	                                       : st.fn_gemm_wmma_f16)
	                            : (use_gemv ? st.fn_gemv : st.fn_gemm);
	if (!fn)
		return -EINVAL;

	void *w_buf = w.bufs[0];
	void *s_buf = w.bufs[1];
	void *bias_p = bias ? bias : lc.dummy_buf;
	uint32_t K = w.K;
	uint32_t R = w.R;
	uint32_t scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t w_rb = w.row_bytes[0];
	uint32_t tile_row_phase = static_cast<uint32_t>(w.tile_row_phase[1]);
	uint32_t has_bias = bias ? 1u : 0u;

	if (use_wmma)
		return lc.launch(fn, wmma_tiles(w.R), wmma_tiles(n_tokens), 128u, 0u, x, w_buf,
		                 s_buf, bias_p, y, n_tokens, K, R, scale_dtype, scale_layout, w_rb,
		                 tile_r, tile_k, scale_row_elems, tile_row_phase, has_bias);
	const unsigned int row_blocks = (w.R + 3u) / 4u;
	const unsigned int tok_blocks = use_gemv ? 1u : ((n_tokens + 3u) / 4u);
	return lc.launch(fn, row_blocks, tok_blocks, 128u, 0u, x, w_buf, s_buf, bias_p, y, n_tokens,
	                 K, R, scale_dtype, scale_layout, w_rb, tile_r, tile_k, scale_row_elems,
	                 tile_row_phase, has_bias);
}

int fp8_hip_launch_matmul_blocks(const void *state, const HipQuantLaunchCtx &lc, void *x,
                                 uint32_t n_tokens, const HipWeight &w, void *y,
                                 uint32_t y_stride_floats, uint32_t n_blocks,
                                 const void *block_flags, const void *block_ids,
                                 const void *block_counts, uint32_t max_hot_blocks, bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	if (use_ids && (!block_ids || !block_counts || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (!block_flags || n_blocks == 0u))
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!st.fn_matmul_blocks)
		return -ENOTSUP;
	if (!w.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(w.type, w.n_planes, w.bits, w.K, w.R, w.plane_dtypes, w.plane_layouts,
	                      w.row_bytes, w.tile_r, w.tile_k, w.tile_row_phase, nullptr,
	                      scale_layout, tile_r, tile_k, scale_row_elems))
		return -EINVAL;

	void *w_buf = w.bufs[0];
	void *s_buf = w.bufs[1];
	uint32_t K = w.K;
	uint32_t R = w.R;
	uint32_t scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t w_rb = w.row_bytes[0];
	uint32_t tile_row_phase = static_cast<uint32_t>(w.tile_row_phase[1]);
	void *flags_p = block_flags ? const_cast<void *>(block_flags) : lc.dummy_buf;
	void *ids_p = block_ids ? const_cast<void *>(block_ids) : lc.dummy_buf;
	void *counts_p = block_counts ? const_cast<void *>(block_counts) : lc.dummy_buf;
	uint32_t use_ids_u32 = use_ids ? 1u : 0u;
	const unsigned int grid_blocks = use_ids ? max_hot_blocks : n_blocks;

	return lc.launch(st.fn_matmul_blocks, grid_blocks * 32u, n_tokens, 128u, 0u, x, w_buf,
	                 s_buf, y, n_tokens, K, R, scale_dtype, scale_layout, w_rb, tile_r, tile_k,
	                 scale_row_elems, tile_row_phase, y_stride_floats, n_blocks, flags_p, ids_p,
	                 counts_p, max_hot_blocks, use_ids_u32);
}

const HipQuantOps kFp8HipOps = {
	WeightFormat::Fp8Block2D,
	"fp8_block2d",
	&fp8_hip_load_functions,
	&fp8_hip_reset,
	&fp8_hip_validate_bundle,
	&fp8_hip_launch_embed,
	&fp8_hip_launch_matmul,
	&hip_quant_detail::fp8_hip_launch_moe_gate_up,
	&hip_quant_detail::fp8_hip_launch_moe_down,
	&hip_quant_detail::fp8_hip_launch_moe_grouped_gate_up,
	&hip_quant_detail::fp8_hip_launch_moe_grouped_down,
	&hip_quant_detail::fp8_hip_supports_grouped_moe_layer,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	&fp8_hip_launch_matmul_blocks,
};

} /* namespace */

const HipQuantOps &fp8_hip_ops()
{
	return kFp8HipOps;
}

} /* namespace cinder */
