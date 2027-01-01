/*
 * Cinder: backend/hip/quant/hip_quant_gguf.cpp
 *
 * HIP quantization handler for WeightFormat::GgmlBlock (1-2 plane GGML
 * blocks): kernel resolution, bundle validation, dense matmul / embed /
 * fused gate+up / sparse-block matmul launches, and vtable export.
 * MoE dispatch lives in hip_quant_gguf_moe.cpp.
 */

#include "backend/hip/quant/hip_quant_gguf.h"

#include "backend/hip/quant/hip_quant_common.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cinder
{
namespace
{

using hip_quant_detail::ggml_gscale_ptr;
using hip_quant_detail::ggml_type_is_pure;
using hip_quant_detail::MatmulRoute;
using hip_quant_detail::route_matmul;
using hip_quant_detail::wmma_tiles;

hipFunction_t ggml_matmul_fn(const GgmlHipState &st, GgmlType t)
{
	const int ti = ggml_type_index(t);
	return (ti >= 0) ? st.fn_matmul[ti] : nullptr;
}

hipFunction_t ggml_gate_up_fn(const GgmlHipState &st, GgmlType t)
{
	const int ti = ggml_type_index(t);
	return (ti >= 0) ? st.fn_gate_up[ti] : nullptr;
}

struct GgmlKernelNames {
	const char *matmul;
	const char *moe_gu;
	const char *moe_dn;
	const char *matmul_wmma;
	const char *moe_gu_wmma;
	const char *moe_dn_wmma;
	const char *situ;
	const char *situ_wmma;
};

#define GGML_HIP_KENTRY(s)                                                                         \
	{"matmul_" #s,                                                                             \
	 "moe_gate_up_swiglu_" #s,                                                                 \
	 "moe_down_weighted_reduce_" #s,                                                           \
	 "matmul_" #s "_wmma",                                                                     \
	 "moe_grouped_gate_up_swiglu_" #s "_wmma",                                                 \
	 "moe_grouped_down_" #s "_wmma",                                                           \
	 "moe_gate_up_situ_" #s,                                                                   \
	 "moe_grouped_gate_up_situ_" #s "_wmma"}

const GgmlKernelNames kGgmlKernelNames[kGgmlWmmaTypes] = {
	GGML_HIP_KENTRY(f32),     GGML_HIP_KENTRY(f16),     GGML_HIP_KENTRY(bf16),
	GGML_HIP_KENTRY(q4_0),    GGML_HIP_KENTRY(q4_1),    GGML_HIP_KENTRY(q5_0),
	GGML_HIP_KENTRY(q5_1),    GGML_HIP_KENTRY(q8_0),    GGML_HIP_KENTRY(q4_k),
	GGML_HIP_KENTRY(q5_k),    GGML_HIP_KENTRY(q6_k),    GGML_HIP_KENTRY(iq4_nl),
	GGML_HIP_KENTRY(mxfp4),   GGML_HIP_KENTRY(nvfp4),   GGML_HIP_KENTRY(q2_k),
	GGML_HIP_KENTRY(q3_k),    GGML_HIP_KENTRY(iq2_xxs), GGML_HIP_KENTRY(iq2_xs),
	GGML_HIP_KENTRY(iq3_xxs), GGML_HIP_KENTRY(iq1_s),   GGML_HIP_KENTRY(iq3_s),
	GGML_HIP_KENTRY(iq2_s),   GGML_HIP_KENTRY(iq4_xs),  GGML_HIP_KENTRY(iq1_m),
	GGML_HIP_KENTRY(tq1_0),   GGML_HIP_KENTRY(tq2_0),
};

#undef GGML_HIP_KENTRY

bool ggml_weight_planes_valid(const HipWeight &w)
{
	if (!w.valid() || (w.format_flags & ~kGgmlKnownFlagsMask) != 0u ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor || w.tile_row_phase[0] != 0u)
		return false;
	const bool has_gs = ggml_has_global_scale(w.format_flags);
	if (w.n_planes != (has_gs ? 2u : 1u))
		return false;
	if (has_gs) {
		if (!w.bufs[1] || w.plane_dtypes[1] != PlaneDtype::F32 ||
		    w.plane_layouts[1] != PlaneLayout::InputVec || w.row_bytes[1] != 0u ||
		    w.tile_row_phase[1] != 0u)
			return false;
	}
	return true;
}

int ggml_load_functions(void *state, void *loader_ctx, HipQuantGetFn get_fn,
                        const HipQuantDeviceOps * /*dev_ops*/)
{
	auto &st = *static_cast<GgmlHipState *>(state);
	int rc = get_fn(loader_ctx, "embed_lookup", st.fn_embed);
	if (rc != 0)
		return rc;
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		rc = get_fn(loader_ctx, kGgmlKernelNames[i].matmul, st.fn_matmul[i]);
		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		rc = get_fn(loader_ctx, kGgmlKernelNames[i].moe_gu, st.fn_moe_gu[i]);
		if (rc != 0)
			return rc;
	}
	rc = get_fn(loader_ctx, "moe_gate_up_swiglu_generic", st.fn_moe_gu_generic);
	if (rc != 0)
		return rc;
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		rc = get_fn(loader_ctx, kGgmlKernelNames[i].moe_dn, st.fn_moe_dn[i]);
		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		const GgmlKernelNames &kn = kGgmlKernelNames[i];
		rc = get_fn(loader_ctx, kn.matmul_wmma, st.fn_matmul_wmma[i]);
		if (rc == 0)
			rc = get_fn(loader_ctx, kn.moe_gu_wmma, st.fn_moe_gu_wmma[i]);
		if (rc == 0)
			rc = get_fn(loader_ctx, kn.moe_dn_wmma, st.fn_moe_dn_wmma[i]);
		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		rc = get_fn(loader_ctx, kGgmlKernelNames[i].situ, st.fn_moe_gu_situ[i]);
		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		rc = get_fn(loader_ctx, kGgmlKernelNames[i].situ_wmma, st.fn_moe_gu_situ_wmma[i]);
		if (rc != 0)
			return rc;
	}
	rc = get_fn(loader_ctx, "matmul_f16_narrow", st.fn_matmul_f16_narrow);
	if (rc == 0)
		rc = get_fn(loader_ctx, "matmul_bf16_narrow", st.fn_matmul_bf16_narrow);
	if (rc != 0)
		return rc;
	struct GateUpSpec {
		GgmlType type;
		const char *name;
	};
	static constexpr GateUpSpec kGateUpSpecs[] = {
		{GgmlType::F32, "matmul_gate_up_swiglu_f32"},
		{GgmlType::F16, "matmul_gate_up_swiglu_f16"},
		{GgmlType::BF16, "matmul_gate_up_swiglu_bf16"},
		{GgmlType::Q4_0, "matmul_gate_up_swiglu_q4_0"},
		{GgmlType::Q8_0, "matmul_gate_up_swiglu_q8_0"},
		{GgmlType::Q4_K, "matmul_gate_up_swiglu_q4_k"},
		{GgmlType::Q6_K, "matmul_gate_up_swiglu_q6_k"},
	};
	for (const auto &sp : kGateUpSpecs) {
		const int ti = ggml_type_index(sp.type);
		if (ti < 0 || static_cast<uint32_t>(ti) >= kGgmlWmmaTypes)
			return -EINVAL;
		rc = get_fn(loader_ctx, sp.name, st.fn_gate_up[ti]);
		if (rc != 0)
			return rc;
	}
	return get_fn(loader_ctx, "matmul_ggml_blocks", st.fn_matmul_blocks);
}

void ggml_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<GgmlHipState *>(state) = GgmlHipState{};
}

int ggml_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if ((wb.format_flags & ~kGgmlKnownFlagsMask) != 0u || K == 0u || R == 0u ||
	    wb.planes[0].layout != PlaneLayout::RowMajor || wb.planes[0].tile_row_phase != 0u)
		return -EINVAL;
	const bool has_gs = ggml_has_global_scale(wb.format_flags);
	if (wb.n_planes != (has_gs ? 2u : 1u))
		return -EINVAL;
	if (!ggml_type_is_pure(wb.ggml_type))
		return -ENOTSUP;
	const size_t min_rb = ggml_row_nbytes(wb.ggml_type, K);
	if (min_rb == 0u || wb.planes[0].row_bytes < min_rb)
		return -EINVAL;
	uint64_t exp0_stride = 0u;
	if (is_expert) {
		uint64_t min_str = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
		                           static_cast<uint64_t>(wb.planes[0].row_bytes), &min_str))
			return -EINVAL;
		if (wb.planes[0].expert_stride != 0u && wb.planes[0].expert_stride < min_str)
			return -EINVAL;
		exp0_stride =
			(wb.planes[0].expert_stride != 0u) ? wb.planes[0].expert_stride : min_str;
	}
	if (has_gs) {
		const WeightPlane &sp = wb.planes[1];
		if (sp.dtype != PlaneDtype::F32 || sp.layout != PlaneLayout::InputVec ||
		    sp.row_bytes != 0u || sp.tile_row_phase != 0u || sp.nbytes < 4u)
			return -EINVAL;
		if (!is_expert) {
			if (sp.nbytes != 4u || sp.expert_stride != 0u)
				return -EINVAL;
		} else {
			if (sp.expert_stride == 0u) {
				if (sp.nbytes != 4u)
					return -EINVAL;
			} else if (sp.expert_stride == 4u) {
				if ((sp.nbytes % 4u) != 0u)
					return -EINVAL;
				if (wb.planes[0].nbytes > 0u) {
					if (wb.planes[0].nbytes < exp0_stride ||
					    (wb.planes[0].nbytes % exp0_stride) != 0u)
						return -EINVAL;
					const uint64_t n_exp = wb.planes[0].nbytes / exp0_stride;
					uint64_t need_s = 0u;
					if (__builtin_mul_overflow(n_exp, 4ull, &need_s) ||
					    static_cast<uint64_t>(sp.nbytes) != need_s)
						return -EINVAL;
				}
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

int ggml_launch_embed(const void *state, const HipQuantLaunchCtx &lc, const HipWeight &emb,
                      void *token_ids_buf, void *out_ptr, uint32_t n_tokens, uint32_t d_model,
                      int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!st.fn_embed || !ggml_weight_planes_valid(emb) || !ggml_type_is_pure(emb.type))
		return -EINVAL;

	void *emb_w = emb.bufs[0];
	void *tok_ptr = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	uint32_t row_bytes = emb.row_bytes[0];
	uint32_t gtype = static_cast<uint32_t>(emb.type);
	void *gs_ptr = ggml_gscale_ptr(emb, lc.dummy_buf);
	uint32_t has_gs = ggml_has_global_scale(emb.format_flags) ? 1u : 0u;
	return lc.launch(st.fn_embed, n_tokens, 1u, 256u, 0u, emb_w, tok_ptr, out_ptr, n_tokens,
	                 d_model, row_bytes, gtype, single_tok_id, gs_ptr, has_gs);
}

int ggml_launch_matmul(const void *state, const HipQuantLaunchCtx &lc, void *x, uint32_t n_tokens,
                       const HipWeight &w, void *bias, void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!ggml_weight_planes_valid(w))
		return -EINVAL;
	const MatmulRoute route = route_matmul(lc, n_tokens);
	if (route == MatmulRoute::Unsupported)
		return -ENOTSUP;
	/* F32 weights keep the exact FP32 scalar kernel (e.g. the MoE router): the matrix cores run f16. */
	const bool use_wmma = (route == MatmulRoute::Wmma) && (w.type != GgmlType::F32);
	const int ti = ggml_type_index(w.type);
	hipFunction_t fn = use_wmma ? ((ti >= 0) ? st.fn_matmul_wmma[ti] : nullptr)
	                            : ggml_matmul_fn(st, w.type);
	if (!fn)
		return -EINVAL;

	void *w_buf = w.bufs[0];
	void *bias_p = bias ? bias : lc.dummy_buf;
	uint32_t K = w.K;
	uint32_t R = w.R;
	uint32_t row_bytes = w.row_bytes[0];
	uint32_t has_bias = bias ? 1u : 0u;
	void *gs_ptr = ggml_gscale_ptr(w, lc.dummy_buf);
	uint32_t has_gs = ggml_has_global_scale(w.format_flags) ? 1u : 0u;
	if (use_wmma)
		return lc.launch(fn, wmma_tiles(w.R), wmma_tiles(n_tokens), 128u, 0u, x, w_buf,
		                 bias_p, y, n_tokens, K, R, row_bytes, has_bias, gs_ptr, has_gs);
	if (n_tokens == 1u && has_gs == 0u && w.R <= 512u && w.K >= 512u && (w.K & 7u) == 0u) {
		hipFunction_t fn_narrow = (w.type == GgmlType::BF16)  ? st.fn_matmul_bf16_narrow
		                          : (w.type == GgmlType::F16) ? st.fn_matmul_f16_narrow
		                                                      : nullptr;
		if (fn_narrow)
			return lc.launch(fn_narrow, w.R, 1u, 128u, 0u, x, w_buf, bias_p, y,
			                 n_tokens, K, R, row_bytes, has_bias, gs_ptr, has_gs);
	}
	const unsigned int row_blocks = (w.R + 3u) / 4u;
	const unsigned int tok_blocks = (n_tokens + 7u) / 8u;
	return lc.launch(fn, row_blocks, tok_blocks, 128u, 0u, x, w_buf, bias_p, y, n_tokens, K, R,
	                 row_bytes, has_bias, gs_ptr, has_gs);
}

int ggml_launch_gate_up_swiglu(const void *state, const HipQuantLaunchCtx &lc, void *x,
                               uint32_t n_tokens, const HipWeight &gate, const HipWeight &up,
                               void *out)
{
	if (n_tokens == 0u || gate.R == 0u || gate.K == 0u)
		return 0;
	if (!x || !out)
		return -EINVAL;
	if (gate.K != up.K || gate.R != up.R)
		return -EINVAL;
	if (!ggml_weight_planes_valid(gate) || !ggml_weight_planes_valid(up))
		return -EINVAL;
	if (ggml_has_global_scale(gate.format_flags) || ggml_has_global_scale(up.format_flags))
		return -ENOTSUP;
	if (route_matmul(lc, n_tokens) != MatmulRoute::Scalar)
		return -ENOTSUP;
	if (gate.type != up.type)
		return -ENOTSUP;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	hipFunction_t fn = ggml_gate_up_fn(st, gate.type);
	if (!fn)
		return -ENOTSUP;

	void *g_buf = gate.bufs[0];
	void *u_buf = up.bufs[0];
	uint32_t K = gate.K;
	uint32_t R = gate.R;
	uint32_t g_rb = gate.row_bytes[0];
	uint32_t u_rb = up.row_bytes[0];
	const unsigned int row_blocks = (gate.R + 3u) / 4u;
	return lc.launch(fn, row_blocks, n_tokens, 128u, 0u, x, g_buf, u_buf, out, n_tokens, K, R,
	                 g_rb, u_rb);
}

int ggml_launch_matmul_blocks(const void *state, const HipQuantLaunchCtx &lc, void *x,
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
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!st.fn_matmul_blocks)
		return -ENOTSUP;
	if (!ggml_weight_planes_valid(w))
		return -EINVAL;
	if (!ggml_type_is_pure(w.type))
		return -ENOTSUP;

	void *w_buf = w.bufs[0];
	uint32_t K = w.K;
	uint32_t R = w.R;
	uint32_t qtype = static_cast<uint32_t>(w.type);
	uint32_t row_bytes = w.row_bytes[0];
	void *flags_p = block_flags ? const_cast<void *>(block_flags) : lc.dummy_buf;
	void *ids_p = block_ids ? const_cast<void *>(block_ids) : lc.dummy_buf;
	void *counts_p = block_counts ? const_cast<void *>(block_counts) : lc.dummy_buf;
	uint32_t use_ids_u32 = use_ids ? 1u : 0u;
	void *gs_ptr = ggml_gscale_ptr(w, lc.dummy_buf);
	uint32_t has_gs = ggml_has_global_scale(w.format_flags) ? 1u : 0u;
	const unsigned int grid_blocks = use_ids ? max_hot_blocks : n_blocks;

	return lc.launch(st.fn_matmul_blocks, grid_blocks * 32u, n_tokens, 128u, 0u, x, w_buf, y,
	                 n_tokens, K, R, qtype, row_bytes, y_stride_floats, n_blocks, flags_p,
	                 ids_p, counts_p, max_hot_blocks, use_ids_u32, gs_ptr, has_gs);
}

const HipQuantOps kGgmlHipOps = {
	WeightFormat::GgmlBlock,
	"ggml_block",
	&ggml_load_functions,
	&ggml_reset,
	&ggml_validate_bundle,
	&ggml_launch_embed,
	&ggml_launch_matmul,
	&hip_quant_detail::ggml_launch_moe_gate_up,
	&hip_quant_detail::ggml_launch_moe_down,
	&hip_quant_detail::ggml_launch_moe_grouped_gate_up,
	&hip_quant_detail::ggml_launch_moe_grouped_down,
	&hip_quant_detail::ggml_supports_grouped_moe_layer,
	&hip_quant_detail::ggml_launch_moe_gate_up_situ,
	&hip_quant_detail::ggml_launch_moe_grouped_gate_up_situ,
	&hip_quant_detail::ggml_supports_grouped_moe_situ_layer,
	nullptr,
	nullptr,
	&ggml_launch_matmul_blocks,
	&ggml_launch_gate_up_swiglu,
};

} /* namespace */

const HipQuantOps &ggml_hip_ops()
{
	return kGgmlHipOps;
}

} /* namespace cinder */
