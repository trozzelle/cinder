/*
 * Cinder: backend/hip/hip_mtp.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "core/model_config.h"

#include <macrdna/metal.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Stage 2b.2 Native MTP (nextn) draft block primitives               */
/* ------------------------------------------------------------------ */

int HipBackend::export_mtp_hidden(macrdna_metal_buf_t *shared, size_t byte_offset,
                                  uint32_t n_tokens, bool wire_f32)
{
	if (!shared || experts_only_ || n_tokens == 0u || !hidden_buf_)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens)
		return -EINVAL;

	const size_t h_dim = cfg_.is_glm5() ? static_cast<size_t>(cfg_.d_model)
	                                    : static_cast<size_t>(cfg_.residual_dim());
	const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;
	void *src_buf = hidden_buf_;
	size_t src_elem_off = 0u;

	if (h_nextn_buf_ && h_nextn_tokens_ >= n_tokens) {
		src_buf = h_nextn_buf_;
		src_elem_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
	} else {
		const uint32_t row_off =
			(last_hidden_tokens_ >= n_tokens) ? (last_hidden_tokens_ - n_tokens) : 0u;
		if (cfg_.is_glm5()) {
			/* GLM-5.3 hands the MTP block the head-normed d_model hidden, not its hc streams */
			if (!output_norm_w_)
				return -EINVAL;
			void *rows = ptr_add_bytes(hidden_buf_, static_cast<size_t>(row_off) *
			                                                cfg_.residual_dim() *
			                                                sizeof(float));
			int rc = launch_mhc_mean_collapse(rows, x_norm_buf_, n_tokens);
			if (rc == 0)
				rc = launch_rmsnorm(x_norm_buf_, 0u, output_norm_w_, x_norm_buf_,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			src_buf = x_norm_buf_;
			src_elem_off = 0u;
		} else if (!cfg_.has_mhc()) {
			if (!output_norm_w_)
				return -EINVAL;
			int rc = launch_output_norm(hidden_buf_, row_off * cfg_.d_model,
			                            x_norm_buf_, n_tokens);
			if (rc != 0)
				return rc;
			src_buf = x_norm_buf_;
			src_elem_off = 0u;
		} else {
			src_buf = hidden_buf_;
			src_elem_off = static_cast<size_t>(row_off) * h_dim;
		}
	}

	return export_f32_buf_to_shared(ptr_add_bytes(src_buf, src_elem_off * sizeof(float)),
	                                n_elems, shared, byte_offset, wire_f32);
}
int HipBackend::run_mtp_step(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
                             macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
                             float *logits_out)
{
	if (!mtp_.loaded || !token_ids || n_tokens == 0u || !token_embd_.valid())
		return -EINVAL;
	if (!quant_registry_.supports_embed(token_embd_))
		return -ENOTSUP;
	if (logits_out != nullptr && !lm_head_.valid())
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (cfg_.is_glm5())
		return run_mtp_step_glm5(token_ids, pos, n_tokens, h_shared, h_offset, wire_f32,
		                         logits_out);

	const bool mtp_uses_mhc = mtp_.layer.hc_attn.valid;
	void *fallback_hn_buf = nullptr;
	if (!mtp_.hc_head.valid && !(mtp_uses_mhc && hc_head_.valid)) {
		fallback_hn_buf = mtp_.head_norm_w ? mtp_.head_norm_w : output_norm_w_;
		if (!fallback_hn_buf)
			return -EINVAL;
	}

	for (uint32_t t = 0; t < n_tokens; t++) {
		const int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
	}

	const size_t res_d = cfg_.residual_dim();
	const size_t res_elems = static_cast<size_t>(n_tokens) * res_d;
	if (h_shared == nullptr) {
		if (mtp_h_tokens_ < n_tokens || !mtp_h_buf_)
			return -EINVAL;
	}

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	const size_t logits_bytes = static_cast<size_t>(n_tokens) * cfg_.vocab_size * sizeof(float);
	if (logits_out != nullptr) {
		rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
	}

	size_t h_read_elem_off = 0u;
	if (h_shared != nullptr) {
		rc = ensure_mtp_h_buf(n_tokens, false);
		if (rc != 0)
			return rc;
		rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, res_elems,
		                                wire_f32);
		if (rc != 0)
			return rc;
		mtp_h_tokens_ = n_tokens;
		h_read_elem_off = 0u;
	} else {
		h_read_elem_off = static_cast<size_t>(mtp_h_tokens_ - n_tokens) * res_d;
	}
	void *mtp_h_read_ptr = ptr_add_bytes(mtp_h_buf_, h_read_elem_off * sizeof(float));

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
		rc = memcpy_async(token_ids_buf_, host_token_ids_.data(),
		                  static_cast<size_t>(n_tokens) * sizeof(int32_t),
		                  kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		token_ids_pending_ = true;
	}

	/* 1. Embed token_ids -> mtp_e_buf_ [n_tokens, d_model] */
	rc = launch_embed(mtp_e_buf_, n_tokens, single_tok_id);
	if (rc != 0)
		return rc;

	/* 2. enorm(e) and hnorm(h_prev) */
	const uint32_t e_dim = mtp_.enorm_dim;
	const uint32_t h_dim = mtp_.hnorm_dim;
	const uint32_t eh_in_dim = mtp_.eh_proj.K;
	void *e_src = mtp_e_buf_;
	if (mtp_.enorm_w) {
		if (e_dim == cfg_.residual_dim() && cfg_.has_mhc()) {
			rc = launch_mhc_broadcast(mtp_e_buf_, mtp_hidden_buf_, n_tokens);
			if (rc != 0)
				return rc;
			rc = launch_mhc_rmsnorm(mtp_hidden_buf_, 0u, mtp_.enorm_w, mtp_e_buf_,
			                        n_tokens);
			if (rc != 0)
				return rc;
		} else {
			rc = launch_rmsnorm(mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	}

	uint32_t e_cat_dim = e_dim;
	const bool per_stream_eh =
		(cfg_.has_mhc() && mtp_uses_mhc && e_dim == cfg_.d_model &&
	         h_dim == cfg_.residual_dim() && eh_in_dim == 2u * cfg_.d_model &&
	         mtp_.eh_proj.R == cfg_.d_model);
	if (cfg_.has_mhc() && e_dim == cfg_.d_model && h_dim == cfg_.residual_dim() &&
	    (eh_in_dim == 2u * cfg_.residual_dim() || per_stream_eh)) {
		rc = launch_mhc_broadcast(mtp_e_buf_, mtp_hidden_buf_, n_tokens);
		if (rc != 0)
			return rc;
		e_src = mtp_hidden_buf_;
		e_cat_dim = cfg_.residual_dim();
	}

	if (mtp_.hnorm_w) {
		if (cfg_.has_mhc() && h_dim == cfg_.residual_dim()) {
			rc = launch_mhc_rmsnorm(mtp_h_read_ptr, 0u, mtp_.hnorm_w, mtp_h_norm_buf_,
			                        n_tokens);
			if (rc != 0)
				return rc;
		} else if (cfg_.has_mhc() && h_dim == cfg_.d_model) {
			rc = launch_mhc_mean_collapse(mtp_h_read_ptr, x_norm_buf_, n_tokens);
			if (rc != 0)
				return rc;
			rc = launch_rmsnorm(x_norm_buf_, 0u, mtp_.hnorm_w, mtp_h_norm_buf_,
			                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		} else {
			rc = launch_rmsnorm(mtp_h_read_ptr, 0u, mtp_.hnorm_w, mtp_h_norm_buf_,
			                    n_tokens, h_dim, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	}

	/* 3. Concat [e_norm, h_norm] -> mtp_eh_buf_ and project via eh_proj */
	void *h_src = mtp_.hnorm_w ? mtp_h_norm_buf_ : mtp_h_read_ptr;
	if (per_stream_eh) {
		/* Real qwen4exp MTP: per hc stream concat [enorm(e), hnorm(h)_s] -> eh_proj */
		const uint32_t n_rows = n_tokens * cfg_.hc_mult;
		rc = launch_concat_2d(e_src, h_src, mtp_eh_buf_, n_rows, cfg_.d_model,
		                      cfg_.d_model);
		if (rc != 0)
			return rc;
		rc = launch_matmul(mtp_eh_buf_, n_rows, mtp_.eh_proj, nullptr, mtp_hidden_buf_);
		if (rc != 0)
			return rc;
	} else {
		rc = launch_concat_2d(e_src, h_src, mtp_eh_buf_, n_tokens, e_cat_dim, h_dim);
		if (rc != 0)
			return rc;
		void *proj_dst = (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model) ? x_norm_buf_
		                                                                  : mtp_hidden_buf_;
		rc = launch_matmul(mtp_eh_buf_, n_tokens, mtp_.eh_proj, nullptr, proj_dst);
		if (rc != 0)
			return rc;
		if (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model) {
			rc = launch_mhc_broadcast(proj_dst, mtp_hidden_buf_, n_tokens);
			if (rc != 0)
				return rc;
		}
	}

	/* 4. Run 1-layer MTP decoder block using mtp_hidden_buf_ without touching trunk hidden_buf_ */
	void *saved_hidden = hidden_buf_;
	hidden_buf_ = mtp_hidden_buf_;
	rc = run_full_layer(mtp_.layer, mtp_state_, pos, n_tokens, 0u, /*is_mtp=*/true);
	hidden_buf_ = saved_hidden;
	if (rc != 0)
		return rc;

	/* 5. Norm + optional LM head -> logits_buf_ + save next MTP hidden state into mtp_h_buf_ */
	void *next_h_src = mtp_hidden_buf_;
	bool next_h_needs_broadcast = false;
	if (mtp_.hc_head.valid) {
		if (logits_out != nullptr) {
			rc = run_mhc_pre_mix(mtp_hidden_buf_, 0u, mtp_.hc_head, n_tokens,
			                     x_norm_buf_, nullptr);
			if (rc != 0)
				return rc;
		}
		next_h_src = mtp_hidden_buf_;
	} else if (mtp_uses_mhc && hc_head_.valid) {
		if (logits_out != nullptr) {
			rc = run_mhc_pre_mix(mtp_hidden_buf_, 0u, hc_head_, n_tokens, x_norm_buf_,
			                     nullptr);
			if (rc != 0)
				return rc;
		}
		next_h_src = mtp_hidden_buf_;
	} else {
		rc = launch_rmsnorm(mtp_hidden_buf_, 0u, fallback_hn_buf, x_norm_buf_, n_tokens,
		                    cfg_.d_model, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		next_h_src = x_norm_buf_;
		next_h_needs_broadcast = cfg_.has_mhc();
	}

	if (logits_out != nullptr) {
		rc = launch_matmul(x_norm_buf_, n_tokens, lm_head_, nullptr, logits_buf_);
		if (rc != 0)
			return rc;
	}

	if (next_h_needs_broadcast) {
		rc = launch_mhc_broadcast(next_h_src, mtp_h_buf_, n_tokens);
		if (rc != 0)
			return rc;
	} else {
		rc = memcpy_async(mtp_h_buf_, next_h_src, res_elems * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
		if (rc != 0)
			return rc;
	}

	if (logits_out != nullptr) {
		rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0)
			return rc;
	}
	rc = sync();
	if (rc == 0) {
		h_nextn_tokens_ = 0u;
		mtp_h_tokens_ = n_tokens;
	}
	return rc;
}
/*
 * GLM-5.3 MTP block (embedded after the trunk or standalone on a [0, 0) slice): [RMSNorm(embed; enorm) | RMSNorm(h; hnorm)]
 * -> eh_proj, then one plain-residual DSA + MoE block with its own latent and indexer caches (no hyper-connections) and
 * shared_head.norm -> lm_head. The first draft's h is the trunk's head-normed [n_tokens][d_model] hidden (shared buffer);
 * chained drafts feed the block output from before shared_head.norm.
 */
int HipBackend::run_mtp_step_glm5(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
                                  macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
                                  float *logits_out)
{
	const uint32_t d = cfg_.d_model;
	if (mtp_.layer.kind != LayerKind::DsaMla || !mtp_.enorm_w || !mtp_.hnorm_w ||
	    mtp_.enorm_dim != d || mtp_.hnorm_dim != d || mtp_.eh_proj.K != 2u * d ||
	    mtp_.eh_proj.R != d)
		return -EINVAL;
	void *head_norm = mtp_.head_norm_w ? mtp_.head_norm_w : output_norm_w_;
	if (logits_out != nullptr && !head_norm)
		return -EINVAL;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
	}
	const size_t h_elems = static_cast<size_t>(n_tokens) * d;
	if (h_shared == nullptr && (mtp_h_tokens_ < n_tokens || !mtp_h_buf_))
		return -EINVAL;

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;
	const size_t logits_bytes = static_cast<size_t>(n_tokens) * cfg_.vocab_size * sizeof(float);
	if (logits_out != nullptr) {
		rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
	}

	size_t h_read_off = 0u;
	if (h_shared != nullptr) {
		rc = ensure_mtp_h_buf(n_tokens, false);
		if (rc != 0)
			return rc;
		rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, h_elems, wire_f32);
		if (rc != 0)
			return rc;
		mtp_h_tokens_ = n_tokens;
	} else {
		h_read_off = static_cast<size_t>(mtp_h_tokens_ - n_tokens) * d;
	}
	void *h_read = ptr_add_bytes(mtp_h_buf_, h_read_off * sizeof(float));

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
		rc = memcpy_async(token_ids_buf_, host_token_ids_.data(),
		                  static_cast<size_t>(n_tokens) * sizeof(int32_t),
		                  kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		token_ids_pending_ = true;
	}

	rc = launch_embed(mtp_e_buf_, n_tokens, single_tok_id);
	if (rc == 0)
		rc = launch_rmsnorm(mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_, n_tokens, d,
		                    cfg_.rms_eps);
	if (rc == 0)
		rc = launch_rmsnorm(h_read, 0u, mtp_.hnorm_w, mtp_h_norm_buf_, n_tokens, d,
		                    cfg_.rms_eps);
	if (rc == 0)
		rc = launch_concat_2d(mtp_e_buf_, mtp_h_norm_buf_, mtp_eh_buf_, n_tokens, d, d);
	if (rc == 0)
		rc = launch_matmul(mtp_eh_buf_, n_tokens, mtp_.eh_proj, nullptr, mtp_hidden_buf_);
	if (rc != 0)
		return rc;

	/* the block runs on mtp_hidden_buf_ without touching the trunk's hidden_buf_ */
	void *saved_hidden = hidden_buf_;
	hidden_buf_ = mtp_hidden_buf_;
	rc = run_full_layer(mtp_.layer, mtp_state_, pos, n_tokens, 0u, /*is_mtp=*/true);
	hidden_buf_ = saved_hidden;
	if (rc != 0)
		return rc;

	if (logits_out != nullptr) {
		rc = launch_rmsnorm(mtp_hidden_buf_, 0u, head_norm, x_norm_buf_, n_tokens, d,
		                    cfg_.rms_eps);
		if (rc == 0)
			rc = launch_matmul(x_norm_buf_, n_tokens, lm_head_, nullptr, logits_buf_);
		if (rc != 0)
			return rc;
	}
	rc = memcpy_async(mtp_h_buf_, mtp_hidden_buf_, h_elems * sizeof(float),
	                  kHipMemcpyDeviceToDevice);
	if (rc == 0 && logits_out != nullptr)
		rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc == 0) {
		h_nextn_tokens_ = 0u;
		mtp_h_tokens_ = n_tokens;
	}
	return rc;
}

} /* namespace cinder::hip_internal */
