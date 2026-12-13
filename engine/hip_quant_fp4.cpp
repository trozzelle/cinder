/*
 * Cinder: engine/hip_quant_fp4.cpp
 *
 * HIP quantization handler for WeightFormat::Fp4 (native zero-copy 2-4 plane
 * ModelOpt/HF NVFP4 block-16 and OCP MXFP4 block-32):
 *   - plane 0: RowMajor U8 packed E2M1 nibbles [R, K/2]
 *   - plane 1: Tiled2D(tile_r=1, tile_k=16|32) F8E4M3 or U8 E8M0 block scales
 *   - plane 2 (optional, kFp4FlagHasGlobalScale): F32 weight_scale_2 [1] or [E]
 *   - plane 3 (optional, kFp4FlagHasInputScale): validated F32 input_scale (unused by FP32/FP16 activations)
 *
 * Embeddings decode via `embed_lookup_fp4`. Decode shapes
 * (n_tokens < kWmmaMinTokens) and MatmulPath::Scalar route to Wave32 GEMV
 * (`matmul_fp4_gemv`); Auto and Wmma for n_tokens >= kWmmaMinTokens route to
 * RDNA 4 `v_wmma_f32_16x16x16_f16` (`matmul_fp4_wmma`). Token-grouped MoE
 * prefill routes to `moe_grouped_gate_up_swiglu_fp4_wmma` and
 * `moe_grouped_down_fp4_wmma`.
 */

#include "hip_quant_fp4.h"

#include "quant_fp4.h"

#include <cerrno>
#include <cstdint>
#include <limits>

namespace cinder {
namespace {

constexpr uint32_t kFp4WmmaTile   = 64u;
constexpr uint32_t kFp4Threads    = 128u;
constexpr uint32_t kFp4KernelMask = kFp4FlagMxfp4 | kFp4FlagHasGlobalScale;

enum class Fp4Route { Gemv, Wmma, Unsupported };

Fp4Route fp4_route_matmul(const HipQuantLaunchCtx &lc, uint32_t n_tokens)
{
	if (n_tokens < kWmmaMinTokens || lc.matmul_path == MatmulPath::Scalar)
		return Fp4Route::Gemv;
	if (lc.matmul_path == MatmulPath::Mpp)
		return Fp4Route::Unsupported;
	return Fp4Route::Wmma;
}

bool fp4_grouped_path_ok(const HipQuantLaunchCtx &lc)
{
	return lc.matmul_path == MatmulPath::Auto || lc.matmul_path == MatmulPath::Wmma;
}

unsigned int fp4_wmma_tiles(uint32_t n)
{
	return (n + kFp4WmmaTile - 1u) / kFp4WmmaTile;
}

unsigned int fp4_row_blocks(uint32_t r)
{
	return (r + 3u) / 4u;
}

/* -------------------------------------------------------------------------- */
/* Kernel table lifecycle                                                     */
/* -------------------------------------------------------------------------- */

void fp4_hip_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<Fp4HipState *>(state) = Fp4HipState{};
}

int fp4_hip_load_functions(void *state,
			   void *loader_ctx,
			   HipQuantGetFn get_fn,
			   const HipQuantDeviceOps *dev_ops)
{
	struct Spec {
		const char *name;
		hipFunction_t Fp4HipState::*slot;
	};
	static const Spec kSpecs[] = {
		{"embed_lookup_fp4",                    &Fp4HipState::fn_embed},
		{"matmul_fp4_gemv",                     &Fp4HipState::fn_gemv},
		{"matmul_fp4_wmma",                     &Fp4HipState::fn_wmma},
		{"moe_gate_up_swiglu_fp4",              &Fp4HipState::fn_moe_gu},
		{"moe_down_weighted_reduce_fp4",        &Fp4HipState::fn_moe_down},
		{"moe_grouped_gate_up_swiglu_fp4_wmma", &Fp4HipState::fn_moe_grouped_gu_wmma},
		{"moe_grouped_down_fp4_wmma",           &Fp4HipState::fn_moe_grouped_down_wmma},
		{"matmul_fp4_blocks",                   &Fp4HipState::fn_matmul_blocks},
	};

	Fp4HipState loaded{};
	for (const auto &sp : kSpecs) {
		const int rc = get_fn(loader_ctx, sp.name, loaded.*(sp.slot));
		if (rc != 0) {
			fp4_hip_reset(state, dev_ops);
			return rc;
		}
	}
	*static_cast<Fp4HipState *>(state) = loaded;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Bundle reconstruction & validation                                         */
/* -------------------------------------------------------------------------- */

int fp4_hip_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	return fp4_validate_bundle(wb, K, R, is_expert, 0u);
}

template <typename W>
WeightBundle fp4_bundle_common(const W &w)
{
	WeightBundle wb{};
	wb.format         = w.format;
	wb.ggml_type      = w.type;
	wb.n_planes       = w.n_planes;
	wb.bits           = w.bits;
	wb.group_size     = w.group_size;
	wb.format_flags   = w.format_flags;
	wb.format_meta[0] = w.format_meta[0];
	wb.format_meta[1] = w.format_meta[1];
	/* Device pointers are not host-dereferenceable; validate metadata/spans only. */
	wb.materialized   = false;
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++) {
		WeightPlane &pl = wb.planes[p];
		pl.data         = nullptr;
		pl.nbytes       = w.plane_bytes[p];
		pl.row_bytes    = w.row_bytes[p];
		pl.dtype        = w.plane_dtypes[p];
		pl.layout       = w.plane_layouts[p];
		pl.tile_r       = w.tile_r[p];
		pl.tile_k       = w.tile_k[p];
	}
	return wb;
}

WeightBundle fp4_bundle_of_matrix(const HipWeight &w)
{
	WeightBundle wb = fp4_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].tile_row_phase = w.tile_row_phase[p];
	return wb;
}

WeightBundle fp4_bundle_of_experts(const HipExpertWeight &w)
{
	WeightBundle wb = fp4_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].expert_stride = w.expert_stride[p];
	return wb;
}

int fp4_check_matrix(const HipWeight &w)
{
	if (!w.valid() || w.K == 0u || w.R == 0u)
		return -EINVAL;
	const WeightBundle wb = fp4_bundle_of_matrix(w);
	return fp4_validate_bundle(wb, w.K, w.R, /*is_expert=*/false, /*expected_experts=*/1u);
}

int fp4_check_expert(const HipExpertWeight &w, uint32_t K, uint32_t R)
{
	if (!w.valid() || K == 0u || R == 0u || w.K != K || w.R != R || w.n_local == 0u)
		return -EINVAL;
	const WeightBundle wb = fp4_bundle_of_experts(w);
	return fp4_validate_bundle(wb, K, R, /*is_expert=*/true, w.n_local);
}

bool fp4_local_range_ok(const HipExpertWeight &w, uint32_t exp_start, uint32_t exp_end)
{
	return exp_start <= exp_end && (exp_end - exp_start) <= w.n_local;
}

template <typename W>
void *fp4_global_scale_ptr(const W &w, void *dummy_buf)
{
	if (!fp4_has_global_scale(w.format_flags))
		return dummy_buf;
	const uint32_t gp = fp4_global_scale_plane(w.format_flags);
	return (gp < w.n_planes && w.bufs[gp]) ? w.bufs[gp] : dummy_buf;
}

uint64_t fp4_global_scale_stride(const HipExpertWeight &w)
{
	if (!fp4_has_global_scale(w.format_flags))
		return 0ull;
	const uint32_t gp = fp4_global_scale_plane(w.format_flags);
	return (gp < w.n_planes) ? w.expert_stride[gp] : 0ull;
}

/* -------------------------------------------------------------------------- */
/* Launchers                                                                  */
/* -------------------------------------------------------------------------- */

int fp4_hip_launch_embed(const void *state,
			 const HipQuantLaunchCtx &lc,
			 const HipWeight &emb,
			 void *token_ids_buf,
			 void *out_ptr,
			 uint32_t n_tokens,
			 uint32_t d_model,
			 int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const Fp4HipState *>(state);
	if (!st.fn_embed || emb.K != d_model)
		return -EINVAL;
	const int rc = fp4_check_matrix(emb);
	if (rc != 0)
		return rc;

	void    *w_buf      = emb.bufs[0];
	void    *s_buf      = emb.bufs[1];
	void    *gs_buf     = fp4_global_scale_ptr(emb, lc.dummy_buf);
	void    *tok_ptr    = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	uint32_t vocab_size = emb.R;
	uint32_t w_rb       = emb.row_bytes[0];
	uint32_t s_rb       = emb.row_bytes[1];
	uint32_t flags      = emb.format_flags & kFp4KernelMask;

	void *params[] = {
		&w_buf, &s_buf, &gs_buf, &tok_ptr, &out_ptr,
		&n_tokens, &d_model, &vocab_size, &w_rb, &s_rb, &flags, &single_tok_id
	};
	return lc.launch_kernel(lc.ctx, st.fn_embed, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
}

int fp4_hip_launch_matmul(const void *state,
			  const HipQuantLaunchCtx &lc,
			  void *x,
			  uint32_t n_tokens,
			  const HipWeight &w,
			  void *bias,
			  void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const Fp4HipState *>(state);

	const int rc = fp4_check_matrix(w);
	if (rc != 0)
		return rc;

	const Fp4Route route = fp4_route_matmul(lc, n_tokens);
	if (route == Fp4Route::Unsupported)
		return -ENOTSUP;

	const bool    use_wmma = (route == Fp4Route::Wmma);
	hipFunction_t fn       = use_wmma ? st.fn_wmma : st.fn_gemv;
	if (!fn)
		return -EINVAL;

	void    *w_buf    = w.bufs[0];
	void    *s_buf    = w.bufs[1];
	void    *gs_buf   = fp4_global_scale_ptr(w, lc.dummy_buf);
	void    *bias_p   = bias ? bias : lc.dummy_buf;
	uint32_t K        = w.K;
	uint32_t R        = w.R;
	uint32_t w_rb     = w.row_bytes[0];
	uint32_t s_rb     = w.row_bytes[1];
	uint32_t flags    = w.format_flags & kFp4KernelMask;
	uint32_t has_bias = bias ? 1u : 0u;

	void *params[] = {
		&x, &w_buf, &s_buf, &gs_buf, &bias_p, &y,
		&n_tokens, &K, &R, &w_rb, &s_rb, &flags, &has_bias
	};
	if (use_wmma)
		return lc.launch_kernel(lc.ctx, fn, fp4_wmma_tiles(w.R), fp4_wmma_tiles(n_tokens), 1u,
					kFp4Threads, 1u, 1u, 0u, params);
	return lc.launch_kernel(lc.ctx, fn, fp4_row_blocks(w.R), n_tokens, 1u,
				kFp4Threads, 1u, 1u, 0u, params);
}

int fp4_hip_launch_matmul_blocks(const void *state,
				 const HipQuantLaunchCtx &lc,
				 void *x,
				 uint32_t n_tokens,
				 const HipWeight &w,
				 void *y,
				 uint32_t y_stride_floats,
				 uint32_t n_blocks,
				 const void *block_flags,
				 const void *block_ids,
				 const void *block_counts,
				 uint32_t max_hot_blocks,
				 bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	if (use_ids && (!block_ids || !block_counts || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (!block_flags || n_blocks == 0u))
		return -EINVAL;
	const auto &st = *static_cast<const Fp4HipState *>(state);
	if (!st.fn_matmul_blocks)
		return -ENOTSUP;
	const int rc = fp4_check_matrix(w);
	if (rc != 0)
		return rc;

	void    *w_buf       = w.bufs[0];
	void    *s_buf       = w.bufs[1];
	void    *gs_buf      = fp4_global_scale_ptr(w, lc.dummy_buf);
	uint32_t K           = w.K;
	uint32_t R           = w.R;
	uint32_t w_rb        = w.row_bytes[0];
	uint32_t s_rb        = w.row_bytes[1];
	uint32_t flags       = w.format_flags & kFp4KernelMask;
	void    *flags_p     = block_flags ? const_cast<void *>(block_flags) : lc.dummy_buf;
	void    *ids_p       = block_ids ? const_cast<void *>(block_ids) : lc.dummy_buf;
	void    *counts_p    = block_counts ? const_cast<void *>(block_counts) : lc.dummy_buf;
	uint32_t use_ids_u32 = use_ids ? 1u : 0u;
	const unsigned int grid_blocks = use_ids ? max_hot_blocks : n_blocks;

	void *params[] = {
		&x, &w_buf, &s_buf, &gs_buf, &y,
		&n_tokens, &K, &R, &w_rb, &s_rb, &flags,
		&y_stride_floats, &n_blocks, &flags_p, &ids_p, &counts_p,
		&max_hot_blocks, &use_ids_u32
	};
	return lc.launch_kernel(lc.ctx, st.fn_matmul_blocks,
				grid_blocks * 32u, n_tokens, 1u,
				kFp4Threads, 1u, 1u, 0u, params);
}

int fp4_hip_launch_moe_gate_up(const void *state,
			       const HipQuantLaunchCtx &lc,
			       void *x,
			       const HipExpertWeight &gate,
			       const HipExpertWeight &up,
			       bool fused_gate_up,
			       void *expert_ids,
			       void *moe_act,
			       uint32_t n_tokens,
			       uint32_t d_model,
			       uint32_t d_ff_exp,
			       uint32_t top_k,
			       uint32_t exp_start,
			       uint32_t exp_end)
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
	const auto &st = *static_cast<const Fp4HipState *>(state);
	if (!st.fn_moe_gu)
		return -EINVAL;

	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	int                    rc    = fp4_check_expert(gate, d_model, req_rows);
	if (rc == 0)
		rc = fp4_check_expert(u_ref, d_model, req_rows);
	if (rc != 0)
		return rc;
	if (!fp4_local_range_ok(gate, exp_start, exp_end) || !fp4_local_range_ok(u_ref, exp_start, exp_end))
		return -EINVAL;

	void    *gw        = gate.bufs[0];
	void    *gs        = gate.bufs[1];
	void    *ggs       = fp4_global_scale_ptr(gate, lc.dummy_buf);
	void    *uw        = u_ref.bufs[0];
	void    *us        = u_ref.bufs[1];
	void    *ugs       = fp4_global_scale_ptr(u_ref, lc.dummy_buf);
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;
	uint32_t gw_rb     = gate.row_bytes[0];
	uint32_t gs_rb     = gate.row_bytes[1];
	uint32_t g_flags   = gate.format_flags & kFp4KernelMask;
	uint32_t uw_rb     = u_ref.row_bytes[0];
	uint32_t us_rb     = u_ref.row_bytes[1];
	uint32_t u_flags   = u_ref.format_flags & kFp4KernelMask;
	uint64_t gw_str    = gate.expert_stride[0];
	uint64_t gs_str    = gate.expert_stride[1];
	uint64_t ggs_str   = fp4_global_scale_stride(gate);
	uint64_t uw_str    = u_ref.expert_stride[0];
	uint64_t us_str    = u_ref.expert_stride[1];
	uint64_t ugs_str   = fp4_global_scale_stride(u_ref);

	void *params[] = {
		&x, &gw, &gs, &ggs, &uw, &us, &ugs, &expert_ids, &moe_act,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end, &fused_u32,
		&gw_rb, &gs_rb, &g_flags,
		&uw_rb, &us_rb, &u_flags,
		&gw_str, &gs_str, &ggs_str,
		&uw_str, &us_str, &ugs_str
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_gu, fp4_row_blocks(d_ff_exp), n_tokens * top_k, 1u,
				kFp4Threads, 1u, 1u, 0u, params);
}

int fp4_hip_launch_moe_down(const void *state,
			    const HipQuantLaunchCtx &lc,
			    void *moe_act,
			    const HipExpertWeight &down,
			    void *expert_ids,
			    void *expert_weights,
			    void *out,
			    uint32_t n_tokens,
			    uint32_t d_model,
			    uint32_t d_ff_exp,
			    uint32_t top_k,
			    uint32_t exp_start,
			    uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	const auto &st = *static_cast<const Fp4HipState *>(state);
	if (!st.fn_moe_down)
		return -EINVAL;

	const int rc = fp4_check_expert(down, d_ff_exp, d_model);
	if (rc != 0)
		return rc;
	if (!fp4_local_range_ok(down, exp_start, exp_end))
		return -EINVAL;

	void    *dw     = down.bufs[0];
	void    *ds     = down.bufs[1];
	void    *dgs    = fp4_global_scale_ptr(down, lc.dummy_buf);
	uint32_t dw_rb  = down.row_bytes[0];
	uint32_t ds_rb  = down.row_bytes[1];
	uint32_t flags  = down.format_flags & kFp4KernelMask;
	uint64_t dw_str = down.expert_stride[0];
	uint64_t ds_str = down.expert_stride[1];
	uint64_t gs_str = fp4_global_scale_stride(down);

	void *params[] = {
		&moe_act, &dw, &ds, &dgs, &expert_ids, &expert_weights, &out,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&dw_rb, &ds_rb, &flags,
		&dw_str, &ds_str, &gs_str
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_down, fp4_row_blocks(d_model), n_tokens, 1u,
				kFp4Threads, 1u, 1u, 0u, params);
}

int fp4_hip_launch_moe_grouped_gate_up(const void *state,
				       const HipQuantLaunchCtx &lc,
				       void *sorted_x,
				       const HipExpertWeight &gate,
				       const HipExpertWeight &up,
				       bool fused_gate_up,
				       void *tile_map,
				       void *tile_count_buf,
				       void *sorted_act,
				       uint32_t max_tiles,
				       uint32_t d_model,
				       uint32_t d_ff_exp,
				       uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!fp4_grouped_path_ok(lc))
		return -ENOTSUP;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const Fp4HipState *>(state);
	if (!st.fn_moe_grouped_gu_wmma)
		return -EINVAL;

	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	int                    rc    = fp4_check_expert(gate, d_model, req_rows);
	if (rc == 0)
		rc = fp4_check_expert(u_ref, d_model, req_rows);
	if (rc != 0)
		return rc;

	void    *gw        = gate.bufs[0];
	void    *gs        = gate.bufs[1];
	void    *ggs       = fp4_global_scale_ptr(gate, lc.dummy_buf);
	void    *uw        = u_ref.bufs[0];
	void    *us        = u_ref.bufs[1];
	void    *ugs       = fp4_global_scale_ptr(u_ref, lc.dummy_buf);
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;
	uint32_t gw_rb     = gate.row_bytes[0];
	uint32_t gs_rb     = gate.row_bytes[1];
	uint32_t g_flags   = gate.format_flags & kFp4KernelMask;
	uint32_t uw_rb     = u_ref.row_bytes[0];
	uint32_t us_rb     = u_ref.row_bytes[1];
	uint32_t u_flags   = u_ref.format_flags & kFp4KernelMask;
	uint64_t gw_str    = gate.expert_stride[0];
	uint64_t gs_str    = gate.expert_stride[1];
	uint64_t ggs_str   = fp4_global_scale_stride(gate);
	uint64_t uw_str    = u_ref.expert_stride[0];
	uint64_t us_str    = u_ref.expert_stride[1];
	uint64_t ugs_str   = fp4_global_scale_stride(u_ref);

	void *params[] = {
		&sorted_x, &gw, &gs, &ggs, &uw, &us, &ugs,
		&tile_map, &tile_count_buf, &sorted_act,
		&d_model, &d_ff_exp, &fused_u32,
		&gw_rb, &gs_rb, &g_flags,
		&uw_rb, &us_rb, &u_flags,
		&gw_str, &gs_str, &ggs_str,
		&uw_str, &us_str, &ugs_str
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_grouped_gu_wmma, fp4_wmma_tiles(d_ff_exp), max_tiles, 1u,
				kFp4Threads, 1u, 1u, 0u, params);
}

int fp4_hip_launch_moe_grouped_down(const void *state,
				    const HipQuantLaunchCtx &lc,
				    void *sorted_act,
				    const HipExpertWeight &down,
				    void *tile_map,
				    void *tile_count_buf,
				    void *sorted_out,
				    uint32_t max_tiles,
				    uint32_t d_ff_exp,
				    uint32_t d_model,
				    uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!fp4_grouped_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const Fp4HipState *>(state);
	if (!st.fn_moe_grouped_down_wmma)
		return -EINVAL;

	const int rc = fp4_check_expert(down, d_ff_exp, d_model);
	if (rc != 0)
		return rc;

	void    *dw     = down.bufs[0];
	void    *ds     = down.bufs[1];
	void    *dgs    = fp4_global_scale_ptr(down, lc.dummy_buf);
	uint32_t dw_rb  = down.row_bytes[0];
	uint32_t ds_rb  = down.row_bytes[1];
	uint32_t flags  = down.format_flags & kFp4KernelMask;
	uint64_t dw_str = down.expert_stride[0];
	uint64_t ds_str = down.expert_stride[1];
	uint64_t gs_str = fp4_global_scale_stride(down);

	void *params[] = {
		&sorted_act, &dw, &ds, &dgs, &tile_map, &tile_count_buf, &sorted_out,
		&d_ff_exp, &d_model,
		&dw_rb, &ds_rb, &flags,
		&dw_str, &ds_str, &gs_str
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_grouped_down_wmma, fp4_wmma_tiles(d_model), max_tiles, 1u,
				kFp4Threads, 1u, 1u, 0u, params);
}

bool fp4_hip_supports_grouped_moe_layer(const void *state,
					const HipExpertWeight &gate,
					const HipExpertWeight &up,
					bool fused_gate_up,
					const HipExpertWeight &down,
					uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const Fp4HipState *>(state);
	if (!st.fn_moe_grouped_gu_wmma || !st.fn_moe_grouped_down_wmma)
		return false;
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || !down.valid() ||
	    u_ref.K != gate.K || u_ref.R != gate.R)
		return false;

	uint32_t d_ff = gate.R;
	if (fused_gate_up) {
		if ((gate.R % 2u) != 0u)
			return false;
		d_ff = gate.R / 2u;
	}
	if (down.K != d_ff || down.R != gate.K)
		return false;

	return fp4_check_expert(gate, gate.K, gate.R) == 0 &&
	       fp4_check_expert(u_ref, u_ref.K, u_ref.R) == 0 &&
	       fp4_check_expert(down, down.K, down.R) == 0;
}

const HipQuantOps kFp4HipOps = {
	WeightFormat::Fp4,
	"fp4",
	&fp4_hip_load_functions,
	&fp4_hip_reset,
	&fp4_hip_validate_bundle,
	&fp4_hip_launch_embed,
	&fp4_hip_launch_matmul,
	&fp4_hip_launch_moe_gate_up,
	&fp4_hip_launch_moe_down,
	&fp4_hip_launch_moe_grouped_gate_up,
	&fp4_hip_launch_moe_grouped_down,
	&fp4_hip_supports_grouped_moe_layer,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	&fp4_hip_launch_matmul_blocks,
};

} /* namespace */

const HipQuantOps &hip_fp4_quant_ops()
{
	return kFp4HipOps;
}

} /* namespace cinder */
