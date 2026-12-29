/*
 * Cinder: engine/hip_quant_awq_gptq.cpp
 *
 * HIP quantization handler for WeightFormat::AwqGptq (native zero-copy 2-4 plane
 * AutoAWQ gemm/gemv and AutoGPTQ/GPTQModel 4-bit & 8-bit, symmetric & asymmetric,
 * gptq & gptq_v2, desc_act false & true):
 *   - plane 0: qweight (I32)
 *   - plane 1: scales  (F16 | BF16 | F32)
 *   - plane 2 (optional, kAwqGptqFlagHasQzeros): qzeros (I32)
 *   - plane 2 or 3 (optional, kAwqGptqFlagHasGIdx, Gptq only): g_idx (I32) InputVec [K]
 *
 * Decode shapes (n_tokens < kWmmaMinTokens) and MatmulPath::Scalar route to Wave32
 * GEMV (`matmul_awq_gptq_gemv`); Auto and Wmma for n_tokens >= kWmmaMinTokens route
 * to RDNA 4 `v_wmma_f32_16x16x16_f16` (`matmul_awq_gptq_wmma`). Token-grouped MoE
 * prefill routes to `moe_grouped_gate_up_swiglu_awq_gptq_wmma` and
 * `moe_grouped_down_awq_gptq_wmma`. Embeddings and sparse-block matmul return
 * -ENOTSUP.
 */

#include "backend/hip/quant/hip_quant_awq_gptq.h"

#include "quant/quant_awq_gptq.h"

#include <cerrno>
#include <cstdint>
#include <limits>

namespace cinder
{
namespace
{

constexpr uint32_t kAwqGptqWmmaTile = 64u;
constexpr uint32_t kAwqGptqThreads = 128u;

enum class AwqGptqRoute { Gemv, Wmma, Unsupported };

AwqGptqRoute awq_gptq_route_matmul(const HipQuantLaunchCtx &lc, uint32_t n_tokens)
{
	if (n_tokens < kWmmaMinTokens || lc.matmul_path == MatmulPath::Scalar)
		return AwqGptqRoute::Gemv;
	if (lc.matmul_path == MatmulPath::Mpp)
		return AwqGptqRoute::Unsupported;
	return AwqGptqRoute::Wmma;
}

bool awq_gptq_grouped_path_ok(const HipQuantLaunchCtx &lc)
{
	return lc.matmul_path == MatmulPath::Auto || lc.matmul_path == MatmulPath::Wmma;
}

unsigned int awq_gptq_wmma_tiles(uint32_t n)
{
	return (n + kAwqGptqWmmaTile - 1u) / kAwqGptqWmmaTile;
}

unsigned int awq_gptq_row_blocks(uint32_t r)
{
	return (r + 3u) / 4u;
}

/* -------------------------------------------------------------------------- */
/* Kernel table lifecycle                                                     */
/* -------------------------------------------------------------------------- */

void awq_gptq_hip_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<AwqGptqHipState *>(state) = AwqGptqHipState{};
}

int awq_gptq_hip_load_functions(void *state, void *loader_ctx, HipQuantGetFn get_fn,
                                const HipQuantDeviceOps *dev_ops)
{
	struct Spec {
		const char *name;
		hipFunction_t AwqGptqHipState::*slot;
	};
	static const Spec kSpecs[] = {
		{"matmul_awq_gptq_gemv", &AwqGptqHipState::fn_gemv},
		{"matmul_awq_gptq_wmma", &AwqGptqHipState::fn_wmma},
		{"moe_gate_up_swiglu_awq_gptq", &AwqGptqHipState::fn_moe_gu},
		{"moe_down_weighted_reduce_awq_gptq", &AwqGptqHipState::fn_moe_down},
		{"moe_grouped_gate_up_swiglu_awq_gptq_wmma",
	         &AwqGptqHipState::fn_moe_grouped_gu_wmma},
		{"moe_grouped_down_awq_gptq_wmma", &AwqGptqHipState::fn_moe_grouped_down_wmma},
	};

	AwqGptqHipState loaded{};
	for (const auto &sp : kSpecs) {
		const int rc = get_fn(loader_ctx, sp.name, loaded.*(sp.slot));
		if (rc != 0) {
			awq_gptq_hip_reset(state, dev_ops);
			return rc;
		}
	}
	*static_cast<AwqGptqHipState *>(state) = loaded;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Bundle reconstruction & validation                                         */
/* -------------------------------------------------------------------------- */

int awq_gptq_hip_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	return awq_gptq_validate_bundle(wb, K, R, is_expert, 0u);
}

template <typename W> WeightBundle awq_gptq_bundle_common(const W &w)
{
	WeightBundle wb{};
	wb.format = w.format;
	wb.ggml_type = w.type;
	wb.n_planes = w.n_planes;
	wb.bits = w.bits;
	wb.group_size = w.group_size;
	wb.format_flags = w.format_flags;
	wb.format_meta[0] = w.format_meta[0];
	wb.format_meta[1] = w.format_meta[1];
	/* Device pointers are not host-dereferenceable; validate metadata/spans only. */
	wb.materialized = false;
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++) {
		WeightPlane &pl = wb.planes[p];
		pl.data = nullptr;
		pl.nbytes = w.plane_bytes[p];
		pl.row_bytes = w.row_bytes[p];
		pl.dtype = w.plane_dtypes[p];
		pl.layout = w.plane_layouts[p];
		pl.tile_r = w.tile_r[p];
		pl.tile_k = w.tile_k[p];
	}
	return wb;
}

WeightBundle awq_gptq_bundle_of_matrix(const HipWeight &w)
{
	WeightBundle wb = awq_gptq_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].tile_row_phase = w.tile_row_phase[p];
	return wb;
}

WeightBundle awq_gptq_bundle_of_experts(const HipExpertWeight &w)
{
	WeightBundle wb = awq_gptq_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].expert_stride = w.expert_stride[p];
	return wb;
}

int awq_gptq_check_matrix(const HipWeight &w)
{
	if (!w.valid() || w.K == 0u || w.R == 0u)
		return -EINVAL;
	const WeightBundle wb = awq_gptq_bundle_of_matrix(w);
	return awq_gptq_validate_bundle(wb, w.K, w.R, /*is_expert=*/false, /*expected_experts=*/1u);
}

int awq_gptq_check_expert(const HipExpertWeight &w, uint32_t K, uint32_t R)
{
	if (!w.valid() || K == 0u || R == 0u || w.K != K || w.R != R || w.n_local == 0u)
		return -EINVAL;
	const WeightBundle wb = awq_gptq_bundle_of_experts(w);
	return awq_gptq_validate_bundle(wb, K, R, /*is_expert=*/true, w.n_local);
}

bool awq_gptq_local_range_ok(const HipExpertWeight &w, uint32_t exp_start, uint32_t exp_end)
{
	return exp_start <= exp_end && (exp_end - exp_start) <= w.n_local;
}

template <typename W> void *awq_gptq_qzeros_ptr(const W &w, void *dummy_buf)
{
	if (!awq_gptq_has_qzeros(w.format_flags))
		return dummy_buf;
	return (w.n_planes >= 3u && w.bufs[2]) ? w.bufs[2] : dummy_buf;
}

template <typename W> uint32_t awq_gptq_qzeros_rb(const W &w)
{
	if (!awq_gptq_has_qzeros(w.format_flags) || w.n_planes < 3u)
		return 0u;
	return w.row_bytes[2];
}

uint64_t awq_gptq_qzeros_stride(const HipExpertWeight &w)
{
	if (!awq_gptq_has_qzeros(w.format_flags) || w.n_planes < 3u)
		return 0ull;
	return w.expert_stride[2];
}

template <typename W> void *awq_gptq_gidx_ptr(const W &w, void *dummy_buf)
{
	if (!awq_gptq_has_g_idx(w.format_flags))
		return dummy_buf;
	const uint32_t gp = awq_gptq_g_idx_plane(w.format_flags);
	return (gp < w.n_planes && w.bufs[gp]) ? w.bufs[gp] : dummy_buf;
}

uint64_t awq_gptq_gidx_stride(const HipExpertWeight &w)
{
	if (!awq_gptq_has_g_idx(w.format_flags))
		return 0ull;
	const uint32_t gp = awq_gptq_g_idx_plane(w.format_flags);
	return (gp < w.n_planes) ? w.expert_stride[gp] : 0ull;
}

/* -------------------------------------------------------------------------- */
/* Launchers                                                                  */
/* -------------------------------------------------------------------------- */

int awq_gptq_hip_launch_embed(const void *, const HipQuantLaunchCtx &, const HipWeight &, void *,
                              void *, uint32_t, uint32_t, int32_t)
{
	return -ENOTSUP;
}

int awq_gptq_hip_launch_matmul(const void *state, const HipQuantLaunchCtx &lc, void *x,
                               uint32_t n_tokens, const HipWeight &w, void *bias, void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const AwqGptqHipState *>(state);

	const int rc = awq_gptq_check_matrix(w);
	if (rc != 0)
		return rc;

	const AwqGptqRoute route = awq_gptq_route_matmul(lc, n_tokens);
	if (route == AwqGptqRoute::Unsupported)
		return -ENOTSUP;

	const bool use_wmma = (route == AwqGptqRoute::Wmma);
	hipFunction_t fn = use_wmma ? st.fn_wmma : st.fn_gemv;
	if (!fn)
		return -EINVAL;

	void *qw_buf = w.bufs[0];
	void *sc_buf = w.bufs[1];
	void *qz_buf = awq_gptq_qzeros_ptr(w, lc.dummy_buf);
	void *gidx_buf = awq_gptq_gidx_ptr(w, lc.dummy_buf);
	void *bias_p = bias ? bias : lc.dummy_buf;
	uint32_t K = w.K;
	uint32_t R = w.R;
	uint32_t bits = w.bits;
	uint32_t group_size = w.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t flags = w.format_flags & kAwqGptqKnownFlagsMask;
	uint32_t w_rb = w.row_bytes[0];
	uint32_t s_rb = w.row_bytes[1];
	uint32_t z_rb = awq_gptq_qzeros_rb(w);
	uint32_t has_bias = bias ? 1u : 0u;

	void *params[] = {&x,           &qw_buf,   &sc_buf, &qz_buf, &gidx_buf, &bias_p,
	                  &y,           &n_tokens, &K,      &R,      &bits,     &group_size,
	                  &scale_dtype, &flags,    &w_rb,   &s_rb,   &z_rb,     &has_bias};
	if (use_wmma)
		return lc.launch_kernel(lc.ctx, fn, awq_gptq_wmma_tiles(w.R),
		                        awq_gptq_wmma_tiles(n_tokens), 1u, kAwqGptqThreads, 1u, 1u,
		                        0u, params);
	return lc.launch_kernel(lc.ctx, fn, awq_gptq_row_blocks(w.R), n_tokens, 1u, kAwqGptqThreads,
	                        1u, 1u, 0u, params);
}

int awq_gptq_hip_launch_moe_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *x,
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
	const auto &st = *static_cast<const AwqGptqHipState *>(state);
	if (!st.fn_moe_gu)
		return -EINVAL;

	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	int rc = awq_gptq_check_expert(gate, d_model, req_rows);
	if (rc == 0)
		rc = awq_gptq_check_expert(u_ref, d_model, req_rows);
	if (rc != 0)
		return rc;
	if (!awq_gptq_local_range_ok(gate, exp_start, exp_end) ||
	    !awq_gptq_local_range_ok(u_ref, exp_start, exp_end))
		return -EINVAL;

	void *g_qw = gate.bufs[0];
	void *g_sc = gate.bufs[1];
	void *g_qz = awq_gptq_qzeros_ptr(gate, lc.dummy_buf);
	void *g_gi = awq_gptq_gidx_ptr(gate, lc.dummy_buf);
	void *u_qw = u_ref.bufs[0];
	void *u_sc = u_ref.bufs[1];
	void *u_qz = awq_gptq_qzeros_ptr(u_ref, lc.dummy_buf);
	void *u_gi = awq_gptq_gidx_ptr(u_ref, lc.dummy_buf);
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;
	uint32_t g_bits = gate.bits;
	uint32_t g_gs = gate.group_size;
	uint32_t g_sc_dt = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t g_flags = gate.format_flags & kAwqGptqKnownFlagsMask;
	uint32_t g_w_rb = gate.row_bytes[0];
	uint32_t g_s_rb = gate.row_bytes[1];
	uint32_t g_z_rb = awq_gptq_qzeros_rb(gate);
	uint32_t u_bits = u_ref.bits;
	uint32_t u_gs = u_ref.group_size;
	uint32_t u_sc_dt = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t u_flags = u_ref.format_flags & kAwqGptqKnownFlagsMask;
	uint32_t u_w_rb = u_ref.row_bytes[0];
	uint32_t u_s_rb = u_ref.row_bytes[1];
	uint32_t u_z_rb = awq_gptq_qzeros_rb(u_ref);
	uint64_t g_w_str = gate.expert_stride[0];
	uint64_t g_s_str = gate.expert_stride[1];
	uint64_t g_z_str = awq_gptq_qzeros_stride(gate);
	uint64_t g_gi_str = awq_gptq_gidx_stride(gate);
	uint64_t u_w_str = u_ref.expert_stride[0];
	uint64_t u_s_str = u_ref.expert_stride[1];
	uint64_t u_z_str = awq_gptq_qzeros_stride(u_ref);
	uint64_t u_gi_str = awq_gptq_gidx_stride(u_ref);

	void *params[] = {&x,       &g_qw,     &g_sc,    &g_qz,       &g_gi,    &u_qw,
	                  &u_sc,    &u_qz,     &u_gi,    &expert_ids, &moe_act, &n_tokens,
	                  &d_model, &d_ff_exp, &top_k,   &exp_start,  &exp_end, &fused_u32,
	                  &g_bits,  &g_gs,     &g_sc_dt, &g_flags,    &g_w_rb,  &g_s_rb,
	                  &g_z_rb,  &u_bits,   &u_gs,    &u_sc_dt,    &u_flags, &u_w_rb,
	                  &u_s_rb,  &u_z_rb,   &g_w_str, &g_s_str,    &g_z_str, &g_gi_str,
	                  &u_w_str, &u_s_str,  &u_z_str, &u_gi_str};
	return lc.launch_kernel(lc.ctx, st.fn_moe_gu, awq_gptq_row_blocks(d_ff_exp),
	                        n_tokens * top_k, 1u, kAwqGptqThreads, 1u, 1u, 0u, params);
}

int awq_gptq_hip_launch_moe_down(const void *state, const HipQuantLaunchCtx &lc, void *moe_act,
                                 const HipExpertWeight &down, void *expert_ids,
                                 void *expert_weights, void *out, uint32_t n_tokens,
                                 uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k,
                                 uint32_t exp_start, uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	const auto &st = *static_cast<const AwqGptqHipState *>(state);
	if (!st.fn_moe_down)
		return -EINVAL;

	const int rc = awq_gptq_check_expert(down, d_ff_exp, d_model);
	if (rc != 0)
		return rc;
	if (!awq_gptq_local_range_ok(down, exp_start, exp_end))
		return -EINVAL;

	void *d_qw = down.bufs[0];
	void *d_sc = down.bufs[1];
	void *d_qz = awq_gptq_qzeros_ptr(down, lc.dummy_buf);
	void *d_gi = awq_gptq_gidx_ptr(down, lc.dummy_buf);
	uint32_t bits = down.bits;
	uint32_t gs = down.group_size;
	uint32_t sc_dt = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t flags = down.format_flags & kAwqGptqKnownFlagsMask;
	uint32_t w_rb = down.row_bytes[0];
	uint32_t s_rb = down.row_bytes[1];
	uint32_t z_rb = awq_gptq_qzeros_rb(down);
	uint64_t w_str = down.expert_stride[0];
	uint64_t s_str = down.expert_stride[1];
	uint64_t z_str = awq_gptq_qzeros_stride(down);
	uint64_t gi_str = awq_gptq_gidx_stride(down);

	void *params[] = {&moe_act,    &d_qw,           &d_sc,      &d_qz,     &d_gi,
	                  &expert_ids, &expert_weights, &out,       &n_tokens, &d_model,
	                  &d_ff_exp,   &top_k,          &exp_start, &exp_end,  &bits,
	                  &gs,         &sc_dt,          &flags,     &w_rb,     &s_rb,
	                  &z_rb,       &w_str,          &s_str,     &z_str,    &gi_str};
	return lc.launch_kernel(lc.ctx, st.fn_moe_down, awq_gptq_row_blocks(d_model), n_tokens, 1u,
	                        kAwqGptqThreads, 1u, 1u, 0u, params);
}

int awq_gptq_hip_launch_moe_grouped_gate_up(const void *state, const HipQuantLaunchCtx &lc,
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
	if (!awq_gptq_grouped_path_ok(lc))
		return -ENOTSUP;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const AwqGptqHipState *>(state);
	if (!st.fn_moe_grouped_gu_wmma)
		return -EINVAL;

	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	int rc = awq_gptq_check_expert(gate, d_model, req_rows);
	if (rc == 0)
		rc = awq_gptq_check_expert(u_ref, d_model, req_rows);
	if (rc != 0)
		return rc;

	void *g_qw = gate.bufs[0];
	void *g_sc = gate.bufs[1];
	void *g_qz = awq_gptq_qzeros_ptr(gate, lc.dummy_buf);
	void *g_gi = awq_gptq_gidx_ptr(gate, lc.dummy_buf);
	void *u_qw = u_ref.bufs[0];
	void *u_sc = u_ref.bufs[1];
	void *u_qz = awq_gptq_qzeros_ptr(u_ref, lc.dummy_buf);
	void *u_gi = awq_gptq_gidx_ptr(u_ref, lc.dummy_buf);
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;
	uint32_t g_bits = gate.bits;
	uint32_t g_gs = gate.group_size;
	uint32_t g_sc_dt = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t g_flags = gate.format_flags & kAwqGptqKnownFlagsMask;
	uint32_t g_w_rb = gate.row_bytes[0];
	uint32_t g_s_rb = gate.row_bytes[1];
	uint32_t g_z_rb = awq_gptq_qzeros_rb(gate);
	uint32_t u_bits = u_ref.bits;
	uint32_t u_gs = u_ref.group_size;
	uint32_t u_sc_dt = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t u_flags = u_ref.format_flags & kAwqGptqKnownFlagsMask;
	uint32_t u_w_rb = u_ref.row_bytes[0];
	uint32_t u_s_rb = u_ref.row_bytes[1];
	uint32_t u_z_rb = awq_gptq_qzeros_rb(u_ref);
	uint64_t g_w_str = gate.expert_stride[0];
	uint64_t g_s_str = gate.expert_stride[1];
	uint64_t g_z_str = awq_gptq_qzeros_stride(gate);
	uint64_t g_gi_str = awq_gptq_gidx_stride(gate);
	uint64_t u_w_str = u_ref.expert_stride[0];
	uint64_t u_s_str = u_ref.expert_stride[1];
	uint64_t u_z_str = awq_gptq_qzeros_stride(u_ref);
	uint64_t u_gi_str = awq_gptq_gidx_stride(u_ref);

	void *params[] = {&sorted_x, &g_qw,     &g_sc,      &g_qz,     &g_gi,           &u_qw,
	                  &u_sc,     &u_qz,     &u_gi,      &tile_map, &tile_count_buf, &sorted_act,
	                  &d_model,  &d_ff_exp, &fused_u32, &g_bits,   &g_gs,           &g_sc_dt,
	                  &g_flags,  &g_w_rb,   &g_s_rb,    &g_z_rb,   &u_bits,         &u_gs,
	                  &u_sc_dt,  &u_flags,  &u_w_rb,    &u_s_rb,   &u_z_rb,         &g_w_str,
	                  &g_s_str,  &g_z_str,  &g_gi_str,  &u_w_str,  &u_s_str,        &u_z_str,
	                  &u_gi_str};
	return lc.launch_kernel(lc.ctx, st.fn_moe_grouped_gu_wmma, awq_gptq_wmma_tiles(d_ff_exp),
	                        max_tiles, 1u, kAwqGptqThreads, 1u, 1u, 0u, params);
}

int awq_gptq_hip_launch_moe_grouped_down(const void *state, const HipQuantLaunchCtx &lc,
                                         void *sorted_act, const HipExpertWeight &down,
                                         void *tile_map, void *tile_count_buf, void *sorted_out,
                                         uint32_t max_tiles, uint32_t d_ff_exp, uint32_t d_model,
                                         uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!awq_gptq_grouped_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const AwqGptqHipState *>(state);
	if (!st.fn_moe_grouped_down_wmma)
		return -EINVAL;

	const int rc = awq_gptq_check_expert(down, d_ff_exp, d_model);
	if (rc != 0)
		return rc;

	void *d_qw = down.bufs[0];
	void *d_sc = down.bufs[1];
	void *d_qz = awq_gptq_qzeros_ptr(down, lc.dummy_buf);
	void *d_gi = awq_gptq_gidx_ptr(down, lc.dummy_buf);
	uint32_t bits = down.bits;
	uint32_t gs = down.group_size;
	uint32_t sc_dt = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t flags = down.format_flags & kAwqGptqKnownFlagsMask;
	uint32_t w_rb = down.row_bytes[0];
	uint32_t s_rb = down.row_bytes[1];
	uint32_t z_rb = awq_gptq_qzeros_rb(down);
	uint64_t w_str = down.expert_stride[0];
	uint64_t s_str = down.expert_stride[1];
	uint64_t z_str = awq_gptq_qzeros_stride(down);
	uint64_t gi_str = awq_gptq_gidx_stride(down);

	void *params[] = {&sorted_act,     &d_qw,       &d_sc,     &d_qz,    &d_gi, &tile_map,
	                  &tile_count_buf, &sorted_out, &d_ff_exp, &d_model, &bits, &gs,
	                  &sc_dt,          &flags,      &w_rb,     &s_rb,    &z_rb, &w_str,
	                  &s_str,          &z_str,      &gi_str};
	return lc.launch_kernel(lc.ctx, st.fn_moe_grouped_down_wmma, awq_gptq_wmma_tiles(d_model),
	                        max_tiles, 1u, kAwqGptqThreads, 1u, 1u, 0u, params);
}

bool awq_gptq_hip_supports_grouped_moe_layer(const void *state, const HipExpertWeight &gate,
                                             const HipExpertWeight &up, bool fused_gate_up,
                                             const HipExpertWeight &down,
                                             uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const AwqGptqHipState *>(state);
	if (!st.fn_moe_grouped_gu_wmma || !st.fn_moe_grouped_down_wmma)
		return false;
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || !down.valid() || u_ref.K != gate.K ||
	    u_ref.R != gate.R)
		return false;

	uint32_t d_ff = gate.R;
	if (fused_gate_up) {
		if ((gate.R % 2u) != 0u)
			return false;
		d_ff = gate.R / 2u;
	}
	if (down.K != d_ff || down.R != gate.K)
		return false;

	return awq_gptq_check_expert(gate, gate.K, gate.R) == 0 &&
	       awq_gptq_check_expert(u_ref, u_ref.K, u_ref.R) == 0 &&
	       awq_gptq_check_expert(down, down.K, down.R) == 0;
}

const HipQuantOps kAwqGptqHipOps = {
	WeightFormat::AwqGptq,
	"awq_gptq",
	&awq_gptq_hip_load_functions,
	&awq_gptq_hip_reset,
	&awq_gptq_hip_validate_bundle,
	&awq_gptq_hip_launch_embed,
	&awq_gptq_hip_launch_matmul,
	&awq_gptq_hip_launch_moe_gate_up,
	&awq_gptq_hip_launch_moe_down,
	&awq_gptq_hip_launch_moe_grouped_gate_up,
	&awq_gptq_hip_launch_moe_grouped_down,
	&awq_gptq_hip_supports_grouped_moe_layer,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
};

} /* namespace */

const HipQuantOps &hip_awq_gptq_quant_ops()
{
	return kAwqGptqHipOps;
}

} /* namespace cinder */
