/*
 * Cinder: backend/hip/hip_moe_grouped_limited.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "core/moe_grouping.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder::hip_internal
{

/*
 * Routed experts with the clamped SwiGLU (silu(min(gate, L)) * clamp(up, -L, L); the fused registry kernels cannot clamp).
 * The router's picks come back to the host once, the (token, slot) pairs of this partition group by local expert, and each
 * active expert runs gather -> gate / up matmuls -> clamped activation -> down matmul -> weighted scatter-add through the
 * registry's matmul on per-expert weight views: any weight format, no extra VRAM, one stream drain per MoE layer.
 */
int HipBackend::run_moe_limited_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
                                        void *x_in) const
{
	void *moe_in = x_in ? x_in : x_norm_buf_;
	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d = (lw.moe_latent_dim > 0u) ? lw.moe_latent_dim : cfg_.d_model;
	const uint32_t d_ff = (lw.moe_d_ff_expert > 0u) ? lw.moe_d_ff_expert : cfg_.d_ff_expert;
	const uint32_t n_local = lw.exp_end - lw.exp_start;
	const size_t total = static_cast<size_t>(n_tokens) * top_k;
	if (!moe_lim_x_buf_ || !moe_lim_g_buf_ || !moe_lim_u_buf_ || !moe_lim_rows_buf_ ||
	    !moe_lim_w_buf_ || top_k == 0u || d_ff == 0u || d_ff > scratch_d_ff_expert_)
		return -EINVAL;

	host_lim_ids_.resize(total);
	host_lim_wts_.resize(total);
	int rc = memcpy_async(host_lim_ids_.data(), moe_exp_ids_buf_, total * sizeof(int32_t),
	                      kHipMemcpyDeviceToHost);
	if (rc == 0)
		rc = memcpy_async(host_lim_wts_.data(), moe_exp_weights_buf_, total * sizeof(float),
		                  kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync_impl();
		return rc;
	}
	rc = sync_impl();
	if (rc != 0)
		return rc;

	/* CSR of the pairs routed to this partition: expert offsets, token rows and routing weights, expert after expert */
	const auto local_of = [&](int32_t e) -> int64_t {
		return (e >= 0 && static_cast<uint32_t>(e) >= lw.exp_start &&
		        static_cast<uint32_t>(e) < lw.exp_end)
		               ? static_cast<int64_t>(static_cast<uint32_t>(e) - lw.exp_start)
		               : -1;
	};
	host_lim_offsets_.assign(static_cast<size_t>(n_local) + 1u, 0u);
	for (size_t i = 0u; i < total; i++) {
		const int64_t le = local_of(host_lim_ids_[i]);
		if (le >= 0)
			host_lim_offsets_[static_cast<size_t>(le) + 1u]++;
	}
	for (uint32_t e = 0u; e < n_local; e++)
		host_lim_offsets_[e + 1u] += host_lim_offsets_[e];
	const uint32_t n_pairs = host_lim_offsets_[n_local];
	host_lim_rows_.assign(std::max<size_t>(1u, n_pairs), 0u);
	host_lim_row_wts_.assign(std::max<size_t>(1u, n_pairs), 0.0f);
	{
		std::vector<uint32_t> fill(host_lim_offsets_.begin(), host_lim_offsets_.end() - 1);
		for (size_t i = 0u; i < total; i++) {
			const int64_t le = local_of(host_lim_ids_[i]);
			if (le < 0)
				continue;
			const uint32_t o = fill[static_cast<size_t>(le)]++;
			host_lim_rows_[o] = static_cast<uint32_t>(i / top_k);
			host_lim_row_wts_[o] = host_lim_wts_[i];
		}
	}

	rc = launch_zero_f32(out_buf, n_tokens * d);
	if (rc != 0 || n_pairs == 0u)
		return rc;
	rc = memcpy_async(moe_lim_rows_buf_, host_lim_rows_.data(), n_pairs * sizeof(uint32_t),
	                  kHipMemcpyHostToDevice);
	if (rc == 0)
		rc = memcpy_async(moe_lim_w_buf_, host_lim_row_wts_.data(), n_pairs * sizeof(float),
		                  kHipMemcpyHostToDevice);
	if (rc != 0) {
		(void)sync_impl();
		return rc;
	}

	const bool fused = lw.moe_fused_gate_up;
	const bool non_gated = lw.moe_non_gated;
	const bool use_gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu);
	const bool use_geglu_tanh = (cfg_.moe_ffn_act == FfnActivation::GeGluTanh);
	const float act_alpha = use_gptoss_act ? cfg_.swiglu_alpha : 1.0f;
	const float act_up_bias = use_gptoss_act ? cfg_.swiglu_up_bias : 0.0f;
	const uint32_t interleaved_u32 = cfg_.moe_gate_up_interleaved ? 1u : 0u;
	const HipExpertWeight &gate_w =
		non_gated ? lw.ffn_up_exps : (fused ? lw.ffn_gate_up_exps : lw.ffn_gate_exps);
	for (uint32_t e = 0u; e < n_local; e++) {
		const uint32_t o = host_lim_offsets_[e];
		const uint32_t c = host_lim_offsets_[e + 1u] - o;
		if (c == 0u)
			continue;
		HipWeight wg, wu, wd;
		rc = expert_weight_view(gate_w, e, wg);
		if (rc == 0 && !fused && !non_gated)
			rc = expert_weight_view(lw.ffn_up_exps, e, wu);
		if (rc == 0)
			rc = expert_weight_view(lw.ffn_down_exps, e, wd);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
		void *bgu =
			(fused && lw.moe_gate_up_exps_bias)
				? ptr_add_bytes(lw.moe_gate_up_exps_bias,
		                                static_cast<size_t>(e) * 2u * d_ff * sizeof(float))
				: nullptr;
		void *bg = (!fused && lw.moe_gate_exps_bias)
		                   ? ptr_add_bytes(lw.moe_gate_exps_bias,
		                                   static_cast<size_t>(e) * d_ff * sizeof(float))
		                   : nullptr;
		void *bu = ((!fused || non_gated) && lw.moe_up_exps_bias)
		                   ? ptr_add_bytes(lw.moe_up_exps_bias,
		                                   static_cast<size_t>(e) * d_ff * sizeof(float))
		                   : nullptr;
		void *bd = lw.moe_down_exps_bias
		                   ? ptr_add_bytes(lw.moe_down_exps_bias,
		                                   static_cast<size_t>(e) * d * sizeof(float))
		                   : nullptr;
		/* A real router picks an expert once per token, so c <= n_tokens; the chunks bound scratch and gridDim.y <= 65535. */
		const uint32_t chunk =
			std::min<uint32_t>(65535u, std::max<uint32_t>(1u, scratch_tokens_));
		for (uint32_t r0 = 0u; r0 < c; r0 += chunk) {
			const uint32_t cc = std::min(chunk, c - r0);
			const uint32_t n_act = cc * d_ff;
			void *rows = ptr_add_bytes(moe_lim_rows_buf_, (static_cast<size_t>(o) +
			                                               r0) * sizeof(uint32_t));
			void *wts = ptr_add_bytes(moe_lim_w_buf_,
			                          (static_cast<size_t>(o) + r0) * sizeof(float));
			rc = launch(fn_glm5_moe_gather_, (d + 255u) / 256u, cc, 256u, 0u, moe_in,
			            rows, moe_lim_x_buf_, cc, d);
			if (rc == 0 && cfg_.moe_scale_input) {
				const uint64_t sc_tot =
					static_cast<uint64_t>(cc) * static_cast<uint64_t>(d);
				rc = launch(fn_moe_scale_rows_,
				            static_cast<unsigned int>((sc_tot + 255ull) / 256ull),
				            1u, 256u, 0u, moe_lim_x_buf_, wts,
				            static_cast<void *>(nullptr), 0u, cc, d);
			}
			if (non_gated) {
				/* 2-matrix ReLU^2 expert: down(relu2(up(x) + bias)) */
				if (rc == 0)
					rc = launch_matmul(moe_lim_x_buf_, cc, wg, bu,
					                   moe_lim_g_buf_);
				if (rc == 0)
					rc = launch_relu2(moe_lim_g_buf_, n_act);
				if (rc == 0)
					rc = launch_matmul(moe_lim_g_buf_, cc, wd, bd,
					                   moe_lim_x_buf_);
			} else if (fused) {
				if (rc == 0)
					rc = launch_matmul(moe_lim_x_buf_, cc, wg, bgu,
					                   moe_lim_g_buf_);
				if (rc == 0) {
					if (use_geglu_tanh && !use_gptoss_act) {
						const uint64_t total_act =
							static_cast<uint64_t>(cc) * d_ff;
						rc = launch(fn_enc_geglu_,
						            static_cast<unsigned int>(
								    (total_act + 255ull) / 256ull),
						            1u, 256u, 0u, moe_lim_g_buf_,
						            moe_lim_g_buf_, moe_lim_u_buf_, cc,
						            d_ff, /*fused=*/1u,
						            /*mode=*/1u);
					} else if (!use_gptoss_act && interleaved_u32 == 0u &&
					           cfg_.swiglu_limit > 0.0f) {
						rc = launch(fn_glm5_swiglu_fused_,
						            (d_ff + 255u) / 256u, cc, 256u, 0u,
						            moe_lim_g_buf_, moe_lim_u_buf_, cc,
						            d_ff, cfg_.swiglu_limit);
					} else {
						rc = launch(fn_gpt_oss_swiglu_fused_,
						            (d_ff + 255u) / 256u, cc, 256u, 0u,
						            moe_lim_g_buf_, moe_lim_u_buf_, cc,
						            d_ff, cfg_.swiglu_limit, act_alpha,
						            act_up_bias, interleaved_u32);
					}
				}
				if (rc == 0)
					rc = launch_matmul(moe_lim_u_buf_, cc, wd, bd,
					                   moe_lim_x_buf_);
			} else {
				if (rc == 0)
					rc = launch_matmul(moe_lim_x_buf_, cc, wg, bg,
					                   moe_lim_g_buf_);
				if (rc == 0)
					rc = launch_matmul(moe_lim_x_buf_, cc, wu, bu,
					                   moe_lim_u_buf_);
				if (rc == 0) {
					if (use_gptoss_act) {
						rc = launch(fn_gpt_oss_swiglu_,
						            (n_act + 255u) / 256u, 1u, 256u, 0u,
						            moe_lim_g_buf_, moe_lim_u_buf_,
						            moe_lim_g_buf_, n_act,
						            cfg_.swiglu_limit, cfg_.swiglu_alpha,
						            cfg_.swiglu_up_bias);
					} else if (use_geglu_tanh) {
						rc = launch(fn_geglu_, (n_act + 255u) / 256u, 1u,
						            256u, 0u, moe_lim_g_buf_,
						            moe_lim_u_buf_, moe_lim_g_buf_, n_act);
					} else if (cfg_.swiglu_limit > 0.0f) {
						rc = launch(fn_mla_swiglu_limit_,
						            (n_act + 255u) / 256u, 1u, 256u, 0u,
						            moe_lim_g_buf_, moe_lim_u_buf_,
						            moe_lim_g_buf_, n_act,
						            cfg_.swiglu_limit);
					} else {
						rc = launch(fn_swiglu_, (n_act + 255u) / 256u, 1u,
						            256u, 0u, moe_lim_g_buf_,
						            moe_lim_u_buf_, moe_lim_g_buf_, n_act);
					}
				}
				if (rc == 0)
					rc = launch_matmul(moe_lim_g_buf_, cc, wd, bd,
					                   moe_lim_x_buf_);
			}
			if (rc == 0) {
				void *scatter_wts =
					cfg_.moe_scale_input ? moe_ones_weights_buf_ : wts;
				rc = launch(fn_glm5_moe_scatter_, (d + 255u) / 256u, cc, 256u, 0u,
				            moe_lim_x_buf_, rows, scatter_wts, out_buf, cc, d);
			}
			if (rc != 0)
				return rc;
		}
	}
	return 0;
}
/*
 * Token-grouped MoE prefill, one stream, no host readback and no global atomics:
 *   moe_group_tokens -> moe_gather_sorted_x -> grouped gate/up SwiGLU -> grouped down ->
 *   moe_ungroup_weighted_reduce
 * The grouped GEMM grids are bounded by moe_max_group_tiles(); kernels past the device-side
 * tile_count exit immediately. Callers gate on use_grouped_moe(), which includes the per-layer
 * veto, so no launch happens for a layer the grouped kernels cannot serve.
 */
int HipBackend::run_moe_grouped_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
                                        const HipExpertWeight &gate_w, const HipExpertWeight &up_w,
                                        void *x_in) const
{
	void *moe_in = x_in ? x_in : x_norm_buf_;
	HipQuantLaunchCtx lc = quant_launch_ctx();
	lc.forward_tokens =
		n_tokens; /* the grouped launchers see routed rows; --fast-prefill gates on token rows */
	uint32_t top_k = cfg_.n_experts_used;
	uint32_t d_model = cfg_.d_model;
	uint32_t n_local = lw.exp_end - lw.exp_start;
	uint32_t exp_start = lw.exp_start;
	uint32_t exp_end = lw.exp_end;
	const uint32_t n_slots = n_tokens * top_k;
	const uint32_t max_tiles = moe_max_group_tiles(n_tokens, top_k, n_local, kMoeGroupTileM);

	/* 1. Counting sort of (token, slot) pairs by local expert: one workgroup, LDS atomics only */
	{
		void *ids = moe_exp_ids_buf_;
		void *offsets = moe_expert_offsets_buf_;
		void *sorted = moe_sorted_tok_idx_buf_;
		void *slot = moe_tok_slot_map_buf_;
		void *tiles = moe_tile_map_buf_;
		void *count = moe_tile_count_buf_;
		int rc = launch(fn_moe_group_, 1u, 1u, 256u, 0u, ids, offsets, sorted, slot, tiles,
		                count, n_tokens, top_k, exp_start, exp_end);
		if (rc != 0)
			return rc;
	}

	/* 2. Gather activations into expert order (row count read on device) */
	{
		void *x = moe_in;
		void *sorted = moe_sorted_tok_idx_buf_;
		void *offsets = moe_expert_offsets_buf_;
		void *sorted_x = moe_sorted_x_buf_;
		int rc = launch(fn_moe_gather_, n_slots, 1u, 256u, 0u, x, sorted, offsets, sorted_x,
		                n_local, d_model);
		if (rc != 0)
			return rc;
	}

	if (cfg_.moe_scale_input) {
		if (!moe_sorted_weights_buf_ || !moe_ones_weights_buf_)
			return -EINVAL;
		void *slot_map = moe_tok_slot_map_buf_;
		void *weights = moe_exp_weights_buf_;
		void *sw = moe_sorted_weights_buf_;
		uint32_t ns = n_slots;
		int rc = launch(fn_moe_scatter_weights_, (n_slots + 255u) / 256u, 1u, 256u, 0u,
		                slot_map, weights, sw, ns);
		if (rc != 0)
			return rc;
		const uint64_t sc_tot =
			static_cast<uint64_t>(n_slots) * static_cast<uint64_t>(d_model);
		rc = launch(fn_moe_scale_rows_,
		            static_cast<unsigned int>((sc_tot + 255ull) / 256ull), 1u, 256u, 0u,
		            moe_sorted_x_buf_, moe_sorted_weights_buf_, moe_expert_offsets_buf_,
		            n_local, n_slots, d_model);
		if (rc != 0)
			return rc;
	}

	/* 3. Grouped gate + up + SwiGLU -> sorted_act (moe_act_buf_) */
	int rc = quant_registry_.launch_moe_grouped_gate_up(
		lc, moe_sorted_x_buf_, gate_w, up_w, lw.moe_fused_gate_up, moe_tile_map_buf_,
		moe_tile_count_buf_, moe_act_buf_, max_tiles, d_model, cfg_.d_ff_expert, n_slots);
	if (rc != 0)
		return rc;

	/*
	 * 4. Grouped down projection: for M <= 32 on device-local VRAM slabs (d_model >= 512),
	 *    offer the L3-pinned deterministic fixed-point int32/int64 atomic accumulator
	 *    (__HIP_MEMORY_SCOPE_AGENT, strictly device-local hipMalloc VRAM). Handlers that
	 *    consume it write directly into acc_vram and we finish with moe_combine_i32_to_f32
	 *    + moe_reset_ovf_count; otherwise fall back to sorted_out + moe_ungroup_weighted_reduce.
	 */
	constexpr uint32_t kL3MaxTok = 32u;
	const bool l3_ready =
		(n_tokens <= kL3MaxTok && cfg_.d_model >= 512u &&
	         moe_sorted_weights_buf_ != nullptr && moe_acc_i32_slab_.is_device_local_vram &&
	         moe_acc_i32_slab_.ptr != nullptr && moe_ovf_log_slab_.is_device_local_vram &&
	         moe_ovf_log_slab_.ptr != nullptr && moe_ovf_count_slab_.is_device_local_vram &&
	         moe_ovf_count_slab_.ptr != nullptr && fn_moe_scatter_weights_ != nullptr &&
	         fn_moe_combine_i32_ != nullptr && fn_moe_reset_ovf_ != nullptr);
	HipMoeL3AccCtx l3_ctx{};
	bool l3_consumed = false;
	if (l3_ready) {
		if (moe_l3_acc_dirty_) {
			/* A previous combine / reset launch failed after the down kernel accumulated: drop its stale sums. */
			rc = memset_async(moe_acc_i32_slab_.ptr, 0, moe_acc_i32_slab_.bytes);
			if (rc == 0)
				rc = memset_async(moe_ovf_count_slab_.ptr, 0,
				                  moe_ovf_count_slab_.bytes);
			if (rc != 0)
				return rc;
			moe_l3_acc_dirty_ = false;
		}
		void *slot_map = moe_tok_slot_map_buf_;
		void *weights = cfg_.moe_scale_input ? moe_ones_weights_buf_ : moe_exp_weights_buf_;
		void *sw = moe_sorted_weights_buf_;
		uint32_t ns = n_slots;
		rc = launch(fn_moe_scatter_weights_, (n_slots + 255u) / 256u, 1u, 256u, 0u,
		            slot_map, weights, sw, ns);
		if (rc != 0)
			return rc;
		l3_ctx.acc_i32 = moe_acc_i32_slab_.ptr;
		l3_ctx.ovf_log = moe_ovf_log_slab_.ptr;
		l3_ctx.ovf_count = moe_ovf_count_slab_.ptr;
		l3_ctx.sorted_tok_idx = moe_sorted_tok_idx_buf_;
		l3_ctx.sorted_weights = moe_sorted_weights_buf_;
		l3_ctx.n_tokens = n_tokens;
		l3_ctx.top_k = top_k;
		l3_ctx.is_device_local_vram = true;
		lc.moe_l3_acc = &l3_ctx;
		lc.moe_l3_acc_consumed = &l3_consumed;
	}

	rc = quant_registry_.launch_moe_grouped_down(
		lc, moe_act_buf_, lw.ffn_down_exps, moe_tile_map_buf_, moe_tile_count_buf_,
		moe_sorted_x_buf_, max_tiles, cfg_.d_ff_expert, d_model, n_slots);
	/* A handler that consumed the accumulator has written into the slabs, whatever else it returned. */
	if (l3_consumed)
		moe_l3_acc_dirty_ = true;
	if (rc != 0)
		return rc;

	if (l3_consumed) {
		void *acc = moe_acc_i32_slab_.ptr;
		void *ovf = moe_ovf_log_slab_.ptr;
		void *cnt = moe_ovf_count_slab_.ptr;
		void *out = out_buf;
		rc = launch(fn_moe_combine_i32_, (d_model + 255u) / 256u, n_tokens, 256u, 0u, acc,
		            ovf, cnt, out, n_tokens, d_model);
		if (rc != 0)
			return rc;
		rc = launch(fn_moe_reset_ovf_, 1u, 1u, 32u, 0u, cnt);
		if (rc != 0)
			return rc;
		/* Clean again only now: combine zeroed acc_i32 and the reset zeroed ovf_count. */
		moe_l3_acc_dirty_ = false;
		return 0;
	}

	/* 5. Deterministic weighted un-group: out[t] = sum_k w[t, k] * sorted_out[row(t, k)] */
	void *sorted_out = moe_sorted_x_buf_;
	void *slot = moe_tok_slot_map_buf_;
	void *weights = cfg_.moe_scale_input ? moe_ones_weights_buf_ : moe_exp_weights_buf_;
	void *out = out_buf;
	return launch(fn_moe_ungroup_, (d_model + 255u) / 256u, n_tokens, 256u, 0u, sorted_out,
	              slot, weights, out, n_tokens, d_model, top_k);
}

} /* namespace cinder::hip_internal */
