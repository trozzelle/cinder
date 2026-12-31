/*
 * Cinder: backend/cpu/attention.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "quant/ggml_dequant.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::run_full_attention(const CpuLayerWeights &lw, CpuLayerState &st,
                                      const float *x_norm, uint32_t pos, uint32_t n_tokens,
                                      float *out_proj) const
{
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = cfg_.n_kv_heads;
	const uint32_t hd = cfg_.head_dim;
	const uint32_t q_out_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
	const uint32_t kv_dim = nkvh * hd;

	std::vector<float> q_raw(static_cast<size_t>(n_tokens) * q_out_dim);
	std::vector<float> k_buf(static_cast<size_t>(n_tokens) * kv_dim);
	std::vector<float> v_buf(static_cast<size_t>(n_tokens) * kv_dim);

	if (lw.has_fused_qkv) {
		const uint32_t qkv_dim = q_out_dim + 2u * kv_dim;
		std::vector<float> qkv(static_cast<size_t>(n_tokens) * qkv_dim);
		matmul(x_norm, n_tokens, lw.attn_qkv_full, &lw.attn_qkv_bias, qkv.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *src = qkv.data() + static_cast<size_t>(t) * qkv_dim;
			std::memcpy(q_raw.data() + static_cast<size_t>(t) * q_out_dim, src,
			            q_out_dim * sizeof(float));
			std::memcpy(k_buf.data() + static_cast<size_t>(t) * kv_dim, src + q_out_dim,
			            kv_dim * sizeof(float));
			std::memcpy(v_buf.data() + static_cast<size_t>(t) * kv_dim,
			            src + q_out_dim + kv_dim, kv_dim * sizeof(float));
		}
	} else {
		matmul(x_norm, n_tokens, lw.attn_q, &lw.attn_q_bias, q_raw.data());
		matmul(x_norm, n_tokens, lw.attn_k, &lw.attn_k_bias, k_buf.data());
		matmul(x_norm, n_tokens, lw.attn_v, &lw.attn_v_bias, v_buf.data());
	}

	std::vector<float> q_buf(static_cast<size_t>(n_tokens) * nh * hd);
	std::vector<float> gate_buf;
	if (lw.has_output_gate)
		gate_buf.resize(static_cast<size_t>(n_tokens) * nh * hd);

	for (uint32_t t = 0; t < n_tokens; t++) {
		const uint32_t cur_pos = pos + t;
		const uint32_t rope_pos = rope_position(0u, cur_pos);

		for (uint32_t h = 0; h < nh; h++) {
			float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
			if (lw.has_output_gate) {
				const float *src = q_raw.data() +
				                   (static_cast<size_t>(t) * nh + h) * (2u * hd);
				std::memcpy(qh, src, hd * sizeof(float));
				float *gh =
					gate_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				std::memcpy(gh, src + hd, hd * sizeof(float));
			} else {
				const float *src =
					q_raw.data() + (static_cast<size_t>(t) * nh + h) * hd;
				std::memcpy(qh, src, hd * sizeof(float));
			}

			if (!lw.attn_q_norm_w.empty())
				rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, hd, cfg_.rms_eps);
			apply_rope(qh, rope_pos);
		}

		for (uint32_t kvh = 0; kvh < nkvh; kvh++) {
			float *kh = k_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;
			const float *vh = v_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;

			if (!lw.attn_k_norm_w.empty())
				rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, hd, cfg_.rms_eps);
			apply_rope(kh, rope_pos);

			const size_t dst_off = (static_cast<size_t>(cur_pos) * nkvh + kvh) * hd;
			for (uint32_t i = 0; i < hd; i++) {
				st.k_cache[dst_off + i] = f32_to_f16(kh[i]);
				st.v_cache[dst_off + i] = f32_to_f16(vh[i]);
			}
		}
	}

	/* Optional QSA indexer key pooling & query projection */
	std::vector<float> q_idx;
	if (lw.has_qsa) {
		const uint32_t idx_nh = cfg_.indexer_n_heads;
		const uint32_t idx_hd = cfg_.indexer_head_dim;
		const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
		                                  ? cfg_.rotary_dim
		                                  : idx_hd;

		std::vector<float> k_idx_raw(static_cast<size_t>(n_tokens) * idx_hd);
		q_idx.resize(static_cast<size_t>(n_tokens) * idx_nh * idx_hd);
		if (lw.has_fused_idx_qk) {
			matmul_split_pair(x_norm, n_tokens, lw.indexer_qk_proj, idx_nh * idx_hd,
			                  idx_hd, q_idx.data(), k_idx_raw.data());
		} else {
			matmul(x_norm, n_tokens, lw.indexer_k_proj, nullptr, k_idx_raw.data());
			matmul(x_norm, n_tokens, lw.indexer_q_proj, nullptr, q_idx.data());
		}
		std::memcpy(st.idx_k_raw.data() + static_cast<size_t>(pos) * idx_hd,
		            k_idx_raw.data(), k_idx_raw.size() * sizeof(float));
		update_qsa_kpool(lw, st, pos, n_tokens);
		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t ih = 0; ih < idx_nh; ih++) {
				float *qi = q_idx.data() +
				            (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
				rmsnorm_vec(qi, lw.indexer_q_norm.data(), qi, idx_hd, cfg_.rms_eps);
				apply_rope_vec(qi, idx_rdim, pos + t, cfg_.rope_theta, true);
			}
		}
	}

	/* Causal GQA attention (dense or QSA top-K sparse) */
	std::vector<float> attn_out(static_cast<size_t>(n_tokens) * nh * hd, 0.0f);
	std::vector<float> scores;
	std::vector<uint32_t> selected_pos;
	std::vector<std::pair<float, uint32_t>> blk_scores;
	const float scale = cfg_.effective_attn_scale();
	const uint32_t gqa_ratio = (nkvh > 0u) ? (nh / nkvh) : 1u;

	for (uint32_t t = 0; t < n_tokens; t++) {
		const uint32_t seq_len = pos + t + 1u;
		const bool use_sparse =
			(lw.has_qsa && cfg_.indexer_top_k > 0u && lw.qsa_kpool > 0u &&
		         cfg_.indexer_top_k >= lw.qsa_kpool && seq_len > cfg_.indexer_top_k);

		if (use_sparse) {
			const uint32_t kpool = lw.qsa_kpool;
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			const float idx_scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));
			const uint32_t n_complete = seq_len / kpool;
			const uint32_t n_select = std::min(n_complete, cfg_.indexer_top_k / kpool);

			blk_scores.resize(n_complete);
			for (uint32_t b = 0; b < n_complete; b++) {
				const float *kp =
					st.idx_k_pool.data() + static_cast<size_t>(b) * idx_hd;
				float bscore = 0.0f;
				for (uint32_t ih = 0; ih < idx_nh; ih++) {
					const float *qi =
						q_idx.data() +
						(static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
					float dot = 0.0f;
					for (uint32_t i = 0; i < idx_hd; i++)
						dot += qi[i] * kp[i];
					if (dot > 0.0f)
						bscore += dot;
				}
				blk_scores[b] = {bscore * idx_scale, b};
			}

			if (n_select < n_complete) {
				std::partial_sort(
					blk_scores.begin(),
					blk_scores.begin() + static_cast<ptrdiff_t>(n_select),
					blk_scores.end(), [](const auto &a, const auto &b) {
						if (a.first != b.first)
							return a.first > b.first;
						return a.second < b.second;
					});
			}

			std::vector<uint32_t> chosen_blocks;
			chosen_blocks.reserve(n_select);
			for (uint32_t i = 0; i < n_select; i++)
				chosen_blocks.push_back(blk_scores[i].second);
			std::sort(chosen_blocks.begin(), chosen_blocks.end());

			selected_pos.clear();
			selected_pos.reserve(static_cast<size_t>(n_select) * kpool +
			                     (seq_len - n_complete * kpool));
			for (uint32_t b : chosen_blocks) {
				for (uint32_t m = 0; m < kpool; m++)
					selected_pos.push_back(b * kpool + m);
			}
			for (uint32_t s = n_complete * kpool; s < seq_len; s++)
				selected_pos.push_back(s);
		}

		const uint32_t n_attend =
			use_sparse ? static_cast<uint32_t>(selected_pos.size()) : seq_len;
		scores.resize(n_attend);

		for (uint32_t h = 0; h < nh; h++) {
			const uint32_t kvh = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
			const float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;

			float max_s = -std::numeric_limits<float>::infinity();
			for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
				const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
				const uint16_t *ks = st.k_cache.data() +
				                     (static_cast<size_t>(s) * nkvh + kvh) * hd;
				float dot = 0.0f;
				for (uint32_t i = 0; i < hd; i++)
					dot += qh[i] * f16_to_f32(ks[i]);
				float sc = dot * scale;
				if (cfg_.attn_logit_softcap > 0.0f)
					sc = cfg_.attn_logit_softcap *
					     std::tanh(sc / cfg_.attn_logit_softcap);
				scores[idx_s] = sc;
				if (sc > max_s)
					max_s = sc;
			}
			const bool has_sink = (lw.attn_sinks.size() == nh);
			const float sink_val = has_sink ? lw.attn_sinks[h] : 0.0f;
			if (has_sink && sink_val > max_s)
				max_s = sink_val;

			float sum_e = has_sink ? std::expf(sink_val - max_s) : 0.0f;
			for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
				const float e = std::expf(scores[idx_s] - max_s);
				scores[idx_s] = e;
				sum_e += e;
			}
			const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

			float *oh = attn_out.data() + (static_cast<size_t>(t) * nh + h) * hd;
			std::memset(oh, 0, hd * sizeof(float));
			for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
				const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
				const float p = scores[idx_s] * inv_sum;
				const uint16_t *vs = st.v_cache.data() +
				                     (static_cast<size_t>(s) * nkvh + kvh) * hd;
				for (uint32_t i = 0; i < hd; i++)
					oh[i] += p * f16_to_f32(vs[i]);
			}

			if (lw.has_output_gate) {
				const float *gh =
					gate_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				for (uint32_t i = 0; i < hd; i++)
					oh[i] *= sigmoid_f32(gh[i]);
			}
		}
	}

	matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
	return 0;
}

} /* namespace cinder::cpu_internal */
