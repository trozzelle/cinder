/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_kernels_moe.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"
#include "core/moe_grouping.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cinder
{
namespace inkling2_hip_detail
{

int Inkling2HipBackend::embed_tokens(const int32_t *token_ids, uint32_t n_tokens)
{
	if (!model_loaded_ || !has_embed_ || experts_only_ || !token_ids || n_tokens == 0u)
		return -EINVAL;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
	}
	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	int32_t single_tok_id = -1;
	if (n_tokens == 1u) {
		single_tok_id = token_ids[0];
	} else {
		if (token_ids_pending_) {
			rc = sync();
			if (rc != 0)
				return rc;
		}
		host_token_ids_.assign(token_ids, token_ids + n_tokens);
		rc = memcpy_async(s_.token_ids, host_token_ids_.data(),
		                  static_cast<size_t>(n_tokens) * sizeof(int32_t),
		                  kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		token_ids_pending_ = true;
	}

	rc = quant_registry_.launch_embed(quant_launch_ctx(), token_embd_,
	                                  n_tokens == 1u ? nullptr : s_.token_ids, s_.emb, n_tokens,
	                                  cfg_.d_model, single_tok_id);
	if (rc != 0)
		return rc;
	rc = k_rmsnorm(s_.emb, token_embd_norm_, s_.x, n_tokens, cfg_.d_model, cfg_.rms_eps);
	if (rc != 0)
		return rc;
	n_hidden_ = n_tokens;
	depth_visit_idx_ = 0u;
	depth_n_tokens_ = n_tokens;
	depth_cur_ = HipDepthCursor{};
	final_blocks_ = 0u;
	clear_split_state();
	return 0;
}

int Inkling2HipBackend::copy_logits_d2h(uint32_t n_rows, uint32_t vocab, uint32_t stride,
                                        float *logits_out, std::vector<float> &staged)
{
	const size_t logits_bytes = static_cast<size_t>(n_rows) * stride * sizeof(float);
	if (stride == vocab) {
		const int rc =
			memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return sync();
	}
	staged.resize(static_cast<size_t>(n_rows) * stride);
	int rc = memcpy_async(staged.data(), logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	rc = sync();
	if (rc != 0)
		return rc;
	const size_t row_bytes = static_cast<size_t>(vocab) * sizeof(float);
	for (uint32_t row = 0u; row < n_rows; row++) {
		std::memcpy(logits_out + static_cast<size_t>(row) * vocab,
		            staged.data() + static_cast<size_t>(row) * stride, row_bytes);
	}
	return 0;
}

int Inkling2HipBackend::final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
                                               float *logits_out)
{
	if (!model_loaded_)
		return -EINVAL;
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!logits_out || n_tokens == 0u || n_tokens > n_hidden_ || n_tokens > depth_n_tokens_ ||
	    final_blocks_ == 0u || !lm_head_.valid())
		return -EINVAL;
	const uint32_t first = last_token_only ? n_tokens - 1u : 0u;
	const uint32_t n_out = last_token_only ? 1u : n_tokens;
	const uint32_t vocab = cfg_.vocab_size;
	const uint32_t stride = lm_head_.R;
	if (vocab == 0u || stride < vocab ||
	    static_cast<size_t>(n_out) >
	            std::numeric_limits<size_t>::max() / stride / sizeof(float))
		return -EINVAL;

	int rc = run_depth_head(first, n_out);
	if (rc != 0)
		return rc;

	const size_t logits_bytes = static_cast<size_t>(n_out) * stride * sizeof(float);
	rc = ensure_logits(logits_bytes);
	if (rc != 0)
		return rc;
	rc = quant_registry_.launch_matmul(quant_launch_ctx(), s_.f, n_out, lm_head_, nullptr,
	                                   logits_buf_);
	if (rc != 0)
		return rc;
	const float cap = cfg_.inkling2.final_logit_softcap;
	if (cap > 0.0f) {
		rc = k_softcap(logits_buf_, static_cast<uint64_t>(n_out) * stride, cap);
		if (rc != 0)
			return rc;
	}
	std::vector<float> staged;
	return copy_logits_d2h(n_out, vocab, stride, logits_out, staged);
}

/* Embedding rows: depth head and output norm of every token, before lm_head and the logit softcap. */
int Inkling2HipBackend::extract_last_hidden(uint32_t n_tokens, float *out_hidden)
{
	if (!model_loaded_)
		return -EINVAL;
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!out_hidden || n_tokens == 0u || n_tokens > n_hidden_ || n_tokens > depth_n_tokens_ ||
	    final_blocks_ == 0u)
		return -EINVAL;

	int rc = run_depth_head(0u, n_tokens);
	if (rc != 0)
		return rc;
	rc = memcpy_async(out_hidden, s_.f,
	                  static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float),
	                  kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	return sync();
}

int Inkling2HipBackend::collapse_hc_hidden(const float *res_rows, uint32_t n_rows,
                                           float *d_model_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!model_loaded_ || !res_rows || !d_model_out || n_rows == 0u)
		return -EINVAL;
	std::memcpy(d_model_out, res_rows,
	            static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
	return 0;
}

int Inkling2HipBackend::project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
                                                 float *logits_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!model_loaded_ || !d_model_rows || !logits_out || n_rows == 0u || !output_norm_ ||
	    !lm_head_.valid())
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t vocab = cfg_.vocab_size;
	const uint32_t stride = lm_head_.R;
	if (d == 0u || vocab == 0u || stride < vocab)
		return -EINVAL;
	if (s_.cap == 0u || !s_.o || !s_.f) {
		const int rc = ensure_scratch(1u);
		if (rc != 0)
			return rc;
	}
	const uint32_t max_chunk = std::max<uint32_t>(1u, s_.cap);
	const float cap = cfg_.inkling2.final_logit_softcap;
	std::vector<float> staged;
	for (uint32_t row0 = 0u; row0 < n_rows; row0 += max_chunk) {
		const uint32_t chunk = std::min(max_chunk, n_rows - row0);
		if (static_cast<size_t>(chunk) >
		    std::numeric_limits<size_t>::max() / stride / sizeof(float))
			return -EINVAL;
		const size_t in_bytes = static_cast<size_t>(chunk) * d * sizeof(float);
		const size_t logits_bytes = static_cast<size_t>(chunk) * stride * sizeof(float);
		int rc = ensure_logits(logits_bytes);
		if (rc != 0)
			return rc;
		rc = memcpy_async(s_.o, d_model_rows + static_cast<size_t>(row0) * d, in_bytes,
		                  kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = k_rmsnorm(s_.o, output_norm_, s_.f, chunk, d, cfg_.rms_eps);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = quant_registry_.launch_matmul(quant_launch_ctx(), s_.f, chunk, lm_head_,
		                                   nullptr, logits_buf_);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		if (cap > 0.0f) {
			rc = k_softcap(logits_buf_, static_cast<uint64_t>(chunk) * stride, cap);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}
		rc = copy_logits_d2h(chunk, vocab, stride,
		                     logits_out + static_cast<size_t>(row0) * vocab, staged);
		if (rc != 0)
			return rc;
	}
	return 0;
}

/* Depth mix of the final residual stream with every block state, with fused output RMSNorm, into s_.f. */
int Inkling2HipBackend::run_depth_head(uint32_t first, uint32_t n_out)
{
	const uint32_t d = cfg_.d_model;
	return k_mix(s_.blocks + static_cast<size_t>(first) * d, blk_stride(), final_blocks_,
	             s_.x + static_cast<size_t>(first) * d, output_res_query_, output_norm_, s_.f,
	             0u, n_out, 1u, d, kMixNormEps, cfg_.rms_eps);
}

/* ------------------------------------------------------------------ */
/* Kernel wrappers (argument order and types mirror inkling2_ops.hip) */
/* ------------------------------------------------------------------ */

uint64_t Inkling2HipBackend::blk_stride() const
{
	return static_cast<uint64_t>(s_.cap) * cfg_.d_model;
}

int Inkling2HipBackend::k_rmsnorm(const float *x, const float *w, float *out, uint32_t rows,
                                  uint32_t dim, float eps) const
{
	if (rows == 0u)
		return 0;
	return launch(fn_rmsnorm_, rows, 1u, kNormBlock, x, w, out, rows, dim, eps);
}

/* out[qi * out_qstride + t * d + i] = depth mix of block slots 0..nb-1 and rms(cur[t]), with optional fused RMSNorm. */
int Inkling2HipBackend::k_mix(const float *blocks, uint64_t stride, uint32_t nb, const float *cur,
                              const float *queries, const float *norm_w, float *out,
                              uint64_t out_qstride, uint32_t n, uint32_t nq, uint32_t d, float eps,
                              float norm_eps) const
{
	if (n == 0u || nq == 0u)
		return 0;
	return launch(fn_mix_, n, nq, kNormBlock, blocks, stride, nb, cur, queries, norm_w, out,
	              out_qstride, n, nq, d, eps, norm_eps);
}

int Inkling2HipBackend::k_copy_bank(const float *src, float *dst, uint64_t stride,
                                    uint32_t span_elems, uint32_t n_bank) const
{
	if (n_bank == 0u || span_elems == 0u)
		return 0;
	return launch(fn_copy_bank_, grid_for(span_elems, kEltBlock), n_bank, kEltBlock, src, dst,
	              stride, span_elems, n_bank);
}

int Inkling2HipBackend::k_ctrl_concat(const float *cur, const float *msg, float *g, uint32_t n,
                                      uint32_t d) const
{
	return launch(fn_ctrl_concat_, n, 1u, kNormBlock, cur, msg, g, n, d, kMixNormEps);
}

int Inkling2HipBackend::k_ctrl_apply(const float *cur, const float *msg, const float *gain,
                                     const float *forget, float *out, uint32_t count) const
{
	return launch(fn_ctrl_apply_, grid_for(count, kEltBlock), 1u, kEltBlock, cur, msg, gain,
	              forget, out, count);
}

int Inkling2HipBackend::k_conv(const float *in, const float *w, const float *dyn, float *hist,
                               float *out, uint32_t n, uint32_t channels, uint32_t kernel,
                               uint32_t dyn_heads) const
{
	return launch(fn_conv_, grid_for(channels, kEltBlock), 1u, kEltBlock, in, w, dyn, hist, out,
	              n, channels, kernel, dyn_heads);
}

int Inkling2HipBackend::k_residual_merge(float *x, const float *o, uint32_t count,
                                         uint32_t replace) const
{
	return launch(fn_residual_merge_, grid_for(count, kEltBlock), 1u, kEltBlock, x, o, count,
	              replace);
}

int Inkling2HipBackend::k_softcap(float *z, uint64_t count, float cap) const
{
	return launch(fn_softcap_, grid_for(count, kEltBlock), 1u, kEltBlock, z, count, cap);
}

/* Y[t][r] = W[r] . X[t] through the format-dispatched matmul. */
int Inkling2HipBackend::mm(const float *x, uint32_t n, const HipWeight &w, float *y) const
{
	return quant_registry_.launch_matmul(quant_launch_ctx(), const_cast<float *>(x), n, w,
	                                     nullptr, y);
}

bool Inkling2HipBackend::use_grouped_moe(const HipInkLayer &lw, uint32_t n_tokens) const
{
	const uint32_t n_local = exp_end_ - exp_start_;
	return n_tokens >= kMoeGroupMinTokens && n_local > 0u &&
	       n_local <= kMoeGroupMaxLocalExperts && active_matmul_path() != MatmulPath::Scalar &&
	       s_.moe_tile_map != nullptr && n_local <= s_.moe_group_n_local &&
	       static_cast<uint64_t>(n_tokens) * cfg_.n_experts_used <=
	               std::numeric_limits<uint32_t>::max() &&
	       quant_registry_.supports_grouped_moe_situ_layer(lw.gate_up, lw.down);
}

int Inkling2HipBackend::run_moe_local_experts(const HipInkLayer &lw, uint32_t n_tokens, float *f_in,
                                              int32_t *ids, float *wts, float *act,
                                              float *moe_out) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t topk = cfg_.n_experts_used;
	const uint32_t ff = cfg_.d_ff_expert;
	const uint32_t e0 = exp_start_;
	const uint32_t e1 = exp_end_;
	if (e0 >= e1)
		return memset_async(moe_out, 0, static_cast<size_t>(n_tokens) * d * sizeof(float));

	const Inkling2Params &ik = cfg_.inkling2;
	if (use_grouped_moe(lw, n_tokens)) {
		const uint32_t n_local = e1 - e0;
		const uint32_t n_slots = n_tokens * topk;
		const uint32_t max_tiles =
			moe_max_group_tiles(n_tokens, topk, n_local, kMoeGroupTileM);
		const HipQuantLaunchCtx lc = quant_launch_ctx();

		/* 1. Counting sort of (token, slot) pairs by local expert */
		int rc = launch(fn_moe_group_, 1u, 1u, kEltBlock, static_cast<const int32_t *>(ids),
		                s_.moe_expert_offsets, s_.moe_sorted_tok_idx, s_.moe_tok_slot_map,
		                s_.moe_tile_map, s_.moe_tile_count, n_tokens, topk, e0, e1);
		if (rc != 0)
			return rc;

		/* 2. Gather activations into expert order */
		rc = launch(fn_moe_gather_, n_slots, 1u, kEltBlock,
		            static_cast<const float *>(f_in),
		            static_cast<const uint32_t *>(s_.moe_sorted_tok_idx),
		            static_cast<const uint32_t *>(s_.moe_expert_offsets), s_.moe_sorted_x,
		            n_local, d);
		if (rc != 0)
			return rc;

		/* 3. Grouped SiTU WMMA gate + up -> act (sorted_act) */
		rc = quant_registry_.launch_moe_grouped_gate_up_situ(
			lc, s_.moe_sorted_x, lw.gate_up, lw.gate_up_scale, s_.moe_tile_map,
			s_.moe_tile_count, act, max_tiles, d, ff, e0, ik.situ_beta,
			ik.situ_linear_beta);
		if (rc != 0)
			return rc;

		/* 4. Grouped down WMMA -> sorted_out (aliases s_.moe_sorted_x) */
		rc = quant_registry_.launch_moe_grouped_down(lc, act, lw.down, s_.moe_tile_map,
		                                             s_.moe_tile_count, s_.moe_sorted_x,
		                                             max_tiles, ff, d, n_slots);
		if (rc != 0)
			return rc;

		/* 5. Deterministic weighted un-group (down_scale already folded into wts) */
		return launch(fn_moe_ungroup_, grid_for(d, kEltBlock), n_tokens, kEltBlock,
		              static_cast<const float *>(s_.moe_sorted_x),
		              static_cast<const uint32_t *>(s_.moe_tok_slot_map),
		              static_cast<const float *>(wts), moe_out, n_tokens, d, topk);
	}

	/* Scalar path (decode n_tokens < 8 or explicit MatmulPath::Scalar) */
	int rc = quant_registry_.launch_moe_gate_up_situ(
		quant_launch_ctx(), f_in, lw.gate_up, ids, lw.gate_up_scale, act, n_tokens, d, ff,
		topk, e0, e1, ik.situ_beta, ik.situ_linear_beta);
	if (rc == 0)
		rc = quant_registry_.launch_moe_down(quant_launch_ctx(), act, lw.down, ids, wts,
		                                     moe_out, n_tokens, d, ff, topk, e0, e1);
	return rc;
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
