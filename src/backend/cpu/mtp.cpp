/*
 * Cinder: backend/cpu/mtp.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <macrdna/metal.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::export_mtp_hidden(macrdna_metal_buf_t *shared, size_t byte_offset,
                                     uint32_t n_tokens, bool wire_f32)
{
	if (!shared || experts_only_ || n_tokens == 0u)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	/* GLM-5.3 hands the MTP block the head-normed d_model hidden, not its hc streams. */
	const size_t h_dim = cfg_.is_glm5() ? cfg_.d_model : cfg_.residual_dim();
	const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;
	const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	if (byte_offset > info.size || n_bytes > info.size - byte_offset)
		return -EINVAL;

	const float *src_ptr = nullptr;
	std::vector<float> fallback_normed;

	if (h_nextn_tokens_ >= n_tokens && h_nextn_.size() >= n_elems) {
		const size_t row_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
		src_ptr = h_nextn_.data() + row_off;
	} else if (cfg_.is_glm5()) {
		const size_t res = cfg_.residual_dim();
		if (output_norm_w_.size() != cfg_.d_model ||
		    hidden_.size() < static_cast<size_t>(n_tokens) * res ||
		    (hidden_.size() % res) != 0u)
			return -EINVAL;
		const size_t hidden_rows = hidden_.size() / res;
		fallback_normed.resize(n_elems);
		glm5_head_norm(hidden_.data() + (hidden_rows - n_tokens) * res, n_tokens,
		               output_norm_w_, fallback_normed.data());
		src_ptr = fallback_normed.data();
	} else if (hidden_.size() >= n_elems && (hidden_.size() % h_dim) == 0u) {
		const size_t hidden_rows = hidden_.size() / h_dim;
		const size_t row_off = (hidden_rows - n_tokens) * h_dim;
		if (cfg_.has_mhc()) {
			src_ptr = hidden_.data() + row_off;
		} else if (output_norm_w_.size() == cfg_.d_model) {
			fallback_normed.resize(n_elems);
			rmsnorm_rows(hidden_.data() + row_off, output_norm_w_.data(),
			             fallback_normed.data(), n_tokens, cfg_.d_model, cfg_.rms_eps);
			src_ptr = fallback_normed.data();
		} else {
			return -EINVAL;
		}
	} else {
		return -EINVAL;
	}

	write_floats_wire(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset, src_ptr, n_elems,
	                  wire_f32);
	return 0;
}

int CpuRefBackend::run_mtp_step(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
                                macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
                                float *logits_out)
{
	if (!has_mtp_ || !has_embed_ || !token_ids || n_tokens == 0u)
		return -EINVAL;
	if (logits_out && (!has_head_ || !lm_head_.data))
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (cfg_.is_glm5())
		return run_mtp_step_glm5(token_ids, pos, n_tokens, h_shared, h_offset, wire_f32,
		                         logits_out);

	const uint32_t d = cfg_.d_model;
	const uint32_t hc = cfg_.hc_mult;
	const uint32_t res_dim = cfg_.residual_dim();
	const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);

	/* 1. Embed token_ids into [n_tokens, d] */
	std::vector<float> e_raw(static_cast<size_t>(n_tokens) * d);
	for (uint32_t t = 0; t < n_tokens; t++) {
		const int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
		dequant_weight_row(emb_b, static_cast<uint64_t>(id), d,
		                   e_raw.data() + static_cast<size_t>(t) * d);
	}

	/* 2. Load h from shared buffer or previous MTP hidden state */
	const size_t h_dim = res_dim;
	std::vector<float> h_in(static_cast<size_t>(n_tokens) * h_dim);
	if (h_shared) {
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(h_shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;
		const size_t h_bytes = h_in.size() * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (h_offset > info.size || h_bytes > info.size - h_offset)
			return -EINVAL;
		read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + h_offset, h_in.data(),
		                 h_in.size(), wire_f32);
	} else {
		if (mtp_h_nextn_.size() < h_in.size())
			return -EINVAL;
		const size_t start = mtp_h_nextn_.size() - h_in.size();
		std::memcpy(h_in.data(), mtp_h_nextn_.data() + start, h_in.size() * sizeof(float));
	}

	/* 3. Compute enorm(e), hnorm(h), concat -> eh_proj */
	const uint32_t enorm_dim = static_cast<uint32_t>(mtp_enorm_w_.size());
	const uint32_t hnorm_dim = static_cast<uint32_t>(mtp_hnorm_w_.size());

	std::vector<float> e_norm(static_cast<size_t>(n_tokens) * enorm_dim);
	if (enorm_dim == d) {
		rmsnorm_rows(e_raw.data(), mtp_enorm_w_.data(), e_norm.data(), n_tokens, d,
		             cfg_.rms_eps);
	} else {
		/* Per-stream enorm over broadcast embedding */
		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t c = 0; c < hc; c++) {
				rmsnorm_vec(e_raw.data() + static_cast<size_t>(t) * d,
				            mtp_enorm_w_.data() + static_cast<size_t>(c) * d,
				            e_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
				            d, cfg_.rms_eps);
			}
		}
	}

	std::vector<float> h_norm(static_cast<size_t>(n_tokens) * hnorm_dim);
	if (hnorm_dim == res_dim && hc > 1u) {
		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t c = 0; c < hc; c++) {
				rmsnorm_vec(h_in.data() + (static_cast<size_t>(t) * hc + c) * d,
				            mtp_hnorm_w_.data() + static_cast<size_t>(c) * d,
				            h_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
				            d, cfg_.rms_eps);
			}
		}
	} else if (hnorm_dim == d && h_dim == d) {
		rmsnorm_rows(h_in.data(), mtp_hnorm_w_.data(), h_norm.data(), n_tokens, d,
		             cfg_.rms_eps);
	} else {
		/* Collapse hc streams by mean then RMSNorm */
		std::vector<float> h_avg(static_cast<size_t>(n_tokens) * d, 0.0f);
		const float inv_hc = 1.0f / static_cast<float>(hc);
		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t c = 0; c < hc; c++) {
				const float *hs =
					h_in.data() + (static_cast<size_t>(t) * hc + c) * d;
				float *hd = h_avg.data() + static_cast<size_t>(t) * d;
				for (uint32_t i = 0; i < d; i++)
					hd[i] += hs[i] * inv_hc;
			}
		}
		rmsnorm_rows(h_avg.data(), mtp_hnorm_w_.data(), h_norm.data(), n_tokens, d,
		             cfg_.rms_eps);
	}

	const uint32_t eh_in_dim = static_cast<uint32_t>(mtp_eh_proj_.dims[0]);
	const uint32_t eh_out_dim = static_cast<uint32_t>(mtp_eh_proj_.dims[1]);
	const bool per_stream_eh = (cfg_.has_mhc() && mtp_layer_.uses_mhc && enorm_dim == d &&
	                            hnorm_dim == res_dim && eh_in_dim == 2u * d && eh_out_dim == d);
	const uint32_t mtp_res_dim = mtp_layer_.uses_mhc ? res_dim : d;
	std::vector<float> mtp_hidden(static_cast<size_t>(n_tokens) * mtp_res_dim);

	if (per_stream_eh) {
		/* Real qwen4exp MTP: for each token & hc stream, concat [enorm(e), hnorm(h)_s] -> eh_proj */
		const uint32_t n_rows = n_tokens * hc;
		std::vector<float> eh_in(static_cast<size_t>(n_rows) * eh_in_dim);
		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t c = 0; c < hc; c++) {
				float *dst = eh_in.data() +
				             (static_cast<size_t>(t) * hc + c) * eh_in_dim;
				std::memcpy(dst, e_norm.data() + static_cast<size_t>(t) * d,
				            d * sizeof(float));
				std::memcpy(dst + d,
				            h_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
				            d * sizeof(float));
			}
		}
		matmul(eh_in.data(), n_rows, mtp_eh_proj_, nullptr, mtp_hidden.data());
	} else {
		std::vector<float> eh_in(static_cast<size_t>(n_tokens) * eh_in_dim);
		for (uint32_t t = 0; t < n_tokens; t++) {
			float *dst = eh_in.data() + static_cast<size_t>(t) * eh_in_dim;
			if (enorm_dim + hnorm_dim == eh_in_dim) {
				std::memcpy(dst, e_norm.data() + static_cast<size_t>(t) * enorm_dim,
				            enorm_dim * sizeof(float));
				std::memcpy(dst + enorm_dim,
				            h_norm.data() + static_cast<size_t>(t) * hnorm_dim,
				            hnorm_dim * sizeof(float));
			} else if (enorm_dim == d && hnorm_dim == res_dim &&
			           eh_in_dim == 2u * res_dim) {
				for (uint32_t c = 0; c < hc; c++) {
					std::memcpy(dst + static_cast<size_t>(c) * d,
					            e_norm.data() + static_cast<size_t>(t) * d,
					            d * sizeof(float));
				}
				std::memcpy(dst + res_dim,
				            h_norm.data() + static_cast<size_t>(t) * res_dim,
				            res_dim * sizeof(float));
			} else {
				return -EINVAL;
			}
		}

		std::vector<float> eh_out(static_cast<size_t>(n_tokens) * eh_out_dim);
		matmul(eh_in.data(), n_tokens, mtp_eh_proj_, nullptr, eh_out.data());

		/* 4. Prepare MTP hidden buffer */
		if (eh_out_dim == mtp_res_dim) {
			mtp_hidden = std::move(eh_out);
		} else if (eh_out_dim == d && mtp_layer_.uses_mhc) {
			for (uint32_t t = 0; t < n_tokens; t++) {
				const float *src = eh_out.data() + static_cast<size_t>(t) * d;
				float *dst = mtp_hidden.data() + static_cast<size_t>(t) * res_dim;
				for (uint32_t c = 0; c < hc; c++)
					std::memcpy(dst + static_cast<size_t>(c) * d, src,
					            d * sizeof(float));
			}
		} else {
			return -EINVAL;
		}
	}

	/* 5. Run 1 FullAttention + FFN/MoE block */
	std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
	std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
	std::vector<float> inject;

	if (mtp_layer_.uses_mhc) {
		inject.resize(static_cast<size_t>(n_tokens) * hc);
		run_hc_mix(mtp_hidden.data(), mtp_layer_.hc_attn, n_tokens, x_norm.data(),
		           inject.data());
	} else {
		rmsnorm_rows(mtp_hidden.data(), mtp_layer_.attn_norm_w.data(), x_norm.data(),
		             n_tokens, d, cfg_.rms_eps);
	}

	int rc = mtp_layer_.is_mla
	                 ? run_mla_attention_contiguous(mtp_layer_, mtp_state_, x_norm.data(), pos,
	                                                n_tokens, block_out.data())
	                 : run_full_attention(mtp_layer_, mtp_state_, x_norm.data(), pos, n_tokens,
	                                      block_out.data());
	if (rc != 0)
		return rc;

	if (mtp_layer_.uses_mhc) {
		run_hc_combine(mtp_hidden.data(), block_out.data(), inject.data(), n_tokens);
	} else {
		for (size_t i = 0; i < block_out.size(); i++)
			mtp_hidden[i] += block_out[i];
	}

	if (mtp_layer_.uses_mhc) {
		inject.resize(static_cast<size_t>(n_tokens) * hc);
		run_hc_mix(mtp_hidden.data(), mtp_layer_.hc_ffn, n_tokens, x_norm.data(),
		           inject.data());
	} else {
		rmsnorm_rows(mtp_hidden.data(), mtp_layer_.ffn_norm_w.data(), x_norm.data(),
		             n_tokens, d, cfg_.rms_eps);
	}

	if (mtp_layer_.is_moe) {
		const int mrc = run_moe_ffn(mtp_layer_, x_norm.data(), n_tokens, 0u, cfg_.n_experts,
		                            block_out.data());
		if (mrc != 0)
			return mrc;
	} else {
		run_swiglu_ffn(mtp_layer_, x_norm.data(), n_tokens, block_out.data());
	}

	if (mtp_layer_.uses_mhc) {
		run_hc_combine(mtp_hidden.data(), block_out.data(), inject.data(), n_tokens);
	} else {
		for (size_t i = 0; i < block_out.size(); i++)
			mtp_hidden[i] += block_out[i];
	}

	/* 6. Update MTP h_nextn_ and compute head norm + lm_head */
	std::vector<float> head_in(static_cast<size_t>(n_tokens) * d);
	if (mtp_has_hc_head_) {
		mtp_h_nextn_ = mtp_hidden;
		run_hc_mix(mtp_hidden.data(), mtp_hc_head_, n_tokens, head_in.data(), nullptr);
	} else if (mtp_layer_.uses_mhc && !output_hc_head_.norm_w.empty()) {
		mtp_h_nextn_ = mtp_hidden;
		run_hc_mix(mtp_hidden.data(), output_hc_head_, n_tokens, head_in.data(), nullptr);
	} else {
		const std::vector<float> &hn =
			!mtp_shared_head_norm_w_.empty() ? mtp_shared_head_norm_w_ : output_norm_w_;
		if (hn.size() != d)
			return -EINVAL;
		rmsnorm_rows(mtp_hidden.data(), hn.data(), head_in.data(), n_tokens, d,
		             cfg_.rms_eps);
		if (h_dim == d) {
			mtp_h_nextn_ = head_in;
		} else {
			/* Broadcast d -> hc_dim if trunk expects hc_dim */
			mtp_h_nextn_.resize(static_cast<size_t>(n_tokens) * h_dim);
			for (uint32_t t = 0; t < n_tokens; t++) {
				const float *src = head_in.data() + static_cast<size_t>(t) * d;
				float *dst = mtp_h_nextn_.data() + static_cast<size_t>(t) * h_dim;
				for (uint32_t c = 0; c < hc; c++)
					std::memcpy(dst + static_cast<size_t>(c) * d, src,
					            d * sizeof(float));
			}
		}
	}

	if (logits_out)
		matmul(head_in.data(), n_tokens, lm_head_, nullptr, logits_out);
	return 0;
}

int CpuRefBackend::run_mtp_step_glm5(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
                                     macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
                                     float *logits_out)
{
	const uint32_t d = cfg_.d_model;
	if (mtp_layer_.kind != LayerKind::DsaMla || mtp_enorm_w_.size() != d ||
	    mtp_hnorm_w_.size() != d || mtp_eh_proj_.dims[0] != 2u * d || mtp_eh_proj_.dims[1] != d)
		return -EINVAL;
	const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);

	std::vector<float> e_raw(static_cast<size_t>(n_tokens) * d);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
		dequant_weight_row(emb_b, static_cast<uint64_t>(id), d,
		                   e_raw.data() + static_cast<size_t>(t) * d);
	}

	std::vector<float> h_in(static_cast<size_t>(n_tokens) * d);
	if (h_shared) {
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(h_shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;
		const size_t h_bytes = h_in.size() * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (h_offset > info.size || h_bytes > info.size - h_offset)
			return -EINVAL;
		read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + h_offset, h_in.data(),
		                 h_in.size(), wire_f32);
	} else {
		if (mtp_h_nextn_.size() < h_in.size())
			return -EINVAL;
		std::memcpy(h_in.data(), mtp_h_nextn_.data() + (mtp_h_nextn_.size() - h_in.size()),
		            h_in.size() * sizeof(float));
	}

	std::vector<float> eh_in(static_cast<size_t>(n_tokens) * 2u * d);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		float *row = eh_in.data() + static_cast<size_t>(t) * 2u * d;
		rmsnorm_vec(e_raw.data() + static_cast<size_t>(t) * d, mtp_enorm_w_.data(), row, d,
		            cfg_.rms_eps);
		rmsnorm_vec(h_in.data() + static_cast<size_t>(t) * d, mtp_hnorm_w_.data(), row + d,
		            d, cfg_.rms_eps);
	}
	std::vector<float> hidden(static_cast<size_t>(n_tokens) * d);
	matmul(eh_in.data(), n_tokens, mtp_eh_proj_, nullptr, hidden.data());

	std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
	std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
	rmsnorm_rows(hidden.data(), mtp_layer_.attn_norm_w.data(), x_norm.data(), n_tokens, d,
	             cfg_.rms_eps);
	int rc = run_dsa_attention_contiguous(mtp_layer_, mtp_state_, x_norm.data(), pos, n_tokens,
	                                      block_out.data());
	if (rc != 0)
		return rc;
	for (size_t i = 0u; i < hidden.size(); i++)
		hidden[i] += block_out[i];

	rmsnorm_rows(hidden.data(), mtp_layer_.ffn_norm_w.data(), x_norm.data(), n_tokens, d,
	             cfg_.rms_eps);
	if (mtp_layer_.is_moe) {
		const int mrc = run_moe_ffn(mtp_layer_, x_norm.data(), n_tokens, 0u, cfg_.n_experts,
		                            block_out.data());
		if (mrc != 0)
			return mrc;
	} else {
		run_swiglu_ffn(mtp_layer_, x_norm.data(), n_tokens, block_out.data());
	}
	for (size_t i = 0u; i < hidden.size(); i++)
		hidden[i] += block_out[i];

	mtp_h_nextn_ = hidden;
	if (logits_out) {
		const std::vector<float> &hn =
			!mtp_shared_head_norm_w_.empty() ? mtp_shared_head_norm_w_ : output_norm_w_;
		if (hn.size() != d)
			return -EINVAL;
		std::vector<float> head_in(static_cast<size_t>(n_tokens) * d);
		rmsnorm_rows(hidden.data(), hn.data(), head_in.data(), n_tokens, d, cfg_.rms_eps);
		matmul(head_in.data(), n_tokens, lm_head_, nullptr, logits_out);
	}
	return 0;
}

} /* namespace cinder::cpu_internal */
