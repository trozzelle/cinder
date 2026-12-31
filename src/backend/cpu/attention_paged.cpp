/*
 * Cinder: backend/cpu/attention_paged.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/kv_block_pool.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/kv_types.h"
#include "core/model_config.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

void CpuRefBackend::update_qsa_kpool(const CpuLayerWeights &lw, CpuLayerState &st, uint32_t pos,
                                     uint32_t n_tokens) const
{
	if (!lw.has_qsa || lw.qsa_kpool == 0u || cfg_.indexer_head_dim == 0u)
		return;
	const uint32_t kpool = lw.qsa_kpool;
	const uint32_t idx_hd = cfg_.indexer_head_dim;
	const uint32_t idx_rdim =
		(cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd) ? cfg_.rotary_dim : idx_hd;
	const float inv_kpool = 1.0f / static_cast<float>(kpool);

	const uint32_t b_start = pos / kpool;
	const uint32_t b_end = (pos + n_tokens) / kpool;
	std::vector<float> mean_k(idx_hd);

	for (uint32_t b = b_start; b < b_end; b++) {
		std::fill(mean_k.begin(), mean_k.end(), 0.0f);
		for (uint32_t m = 0u; m < kpool; m++) {
			const float *rk =
				st.idx_k_raw.data() + static_cast<size_t>(b * kpool + m) * idx_hd;
			for (uint32_t i = 0u; i < idx_hd; i++)
				mean_k[i] += rk[i];
		}
		for (uint32_t i = 0u; i < idx_hd; i++)
			mean_k[i] *= inv_kpool;

		float *dst = st.idx_k_pool.data() + static_cast<size_t>(b) * idx_hd;
		rmsnorm_vec(mean_k.data(), lw.indexer_k_norm.data(), dst, idx_hd, cfg_.rms_eps);
		apply_rope_vec(dst, idx_rdim, b * kpool, cfg_.rope_theta, true);
	}
}

int CpuRefBackend::run_full_attention_paged(size_t layer_idx, uint32_t slot_id, const float *x_norm,
                                            uint32_t pos, uint32_t n_tokens, float *out_proj)
{
	if (layer_idx >= paged_kv_layers_.size())
		return -EINVAL;
	const auto &lw = layers_[layer_idx];
	auto &st = slot_states_[slot_id][layer_idx];
	const uint32_t global_layer = layer_start_ + static_cast<uint32_t>(layer_idx);
	const int32_t kv_src = cfg_.kv_source_layer(global_layer);
	const bool owns_kv = (kv_src < 0);
	const bool k_eq_v = cfg_.layer_k_eq_v(global_layer);
	size_t kv_layer_idx = layer_idx;
	if (!owns_kv) {
		const uint32_t src_gl = static_cast<uint32_t>(kv_src);
		if (src_gl < layer_start_ || src_gl >= layer_end_)
			return -EINVAL;
		kv_layer_idx = src_gl - layer_start_;
	}
	auto &pk = paged_kv_layers_[kv_layer_idx];
	const bool is_ring = (pk.ring_blocks > 0u && pk.sliding_window > 0u);
	if (!is_ring && !state_coord_.has_paged_kv())
		return -EINVAL;
	const auto &kv_pool = state_coord_.kv_pool();
	const auto kv_tk = state_coord_.kv_type_k();
	const auto kv_tv = state_coord_.kv_type_v();

	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = cfg_.n_kv_heads_for_layer(global_layer);
	const uint32_t hd = cfg_.head_dim_for_layer(global_layer);
	const size_t k_rb = kv_row_bytes(kv_tk, hd);
	const size_t v_rb = kv_row_bytes(kv_tv, hd);
	const uint32_t q_out_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
	const uint32_t kv_dim = nkvh * hd;

	std::vector<float> q_raw(static_cast<size_t>(n_tokens) * q_out_dim);
	std::vector<float> k_buf;
	std::vector<float> v_buf;
	if (owns_kv) {
		k_buf.resize(static_cast<size_t>(n_tokens) * kv_dim);
		v_buf.resize(static_cast<size_t>(n_tokens) * kv_dim);
	}

	if (lw.has_fused_qkv) {
		const uint32_t qkv_dim = q_out_dim + 2u * kv_dim;
		std::vector<float> qkv(static_cast<size_t>(n_tokens) * qkv_dim);
		matmul(x_norm, n_tokens, lw.attn_qkv_full, &lw.attn_qkv_bias, qkv.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *src = qkv.data() + static_cast<size_t>(t) * qkv_dim;
			std::memcpy(q_raw.data() + static_cast<size_t>(t) * q_out_dim, src,
			            q_out_dim * sizeof(float));
			if (owns_kv) {
				std::memcpy(k_buf.data() + static_cast<size_t>(t) * kv_dim,
				            src + q_out_dim, kv_dim * sizeof(float));
				std::memcpy(v_buf.data() + static_cast<size_t>(t) * kv_dim,
				            src + q_out_dim + kv_dim, kv_dim * sizeof(float));
			}
		}
	} else {
		matmul(x_norm, n_tokens, lw.attn_q, &lw.attn_q_bias, q_raw.data());
		if (owns_kv) {
			matmul(x_norm, n_tokens, lw.attn_k, &lw.attn_k_bias, k_buf.data());
			if (k_eq_v) {
				v_buf = k_buf;
			} else {
				matmul(x_norm, n_tokens, lw.attn_v, &lw.attn_v_bias, v_buf.data());
			}
		}
	}

	const bool use_rope = cfg_.layer_uses_rope(global_layer);
	const bool use_weightless_qk = cfg_.layer_uses_weightless_qk_norm(global_layer);
	const bool use_attn_temp = cfg_.layer_uses_attn_temp(global_layer);

	std::vector<float> q_buf(static_cast<size_t>(n_tokens) * nh * hd);
	std::vector<float> gate_buf;
	if (lw.has_output_gate)
		gate_buf.resize(static_cast<size_t>(n_tokens) * nh * hd);

	for (uint32_t t = 0; t < n_tokens; t++) {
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
		}
	}

	if (cfg_.qk_norm_full_dim) {
		if (!lw.attn_q_norm_w.empty())
			rmsnorm_rows(q_buf.data(), lw.attn_q_norm_w.data(), q_buf.data(), n_tokens,
			             nh * hd, cfg_.rms_eps);
		if (owns_kv && !lw.attn_k_norm_w.empty())
			rmsnorm_rows(k_buf.data(), lw.attn_k_norm_w.data(), k_buf.data(), n_tokens,
			             kv_dim, cfg_.rms_eps);
	} else if (cfg_.qk_norm_per_head_layernorm) {
		if (!lw.attn_q_norm_w.empty())
			layernorm_heads_2d(q_buf.data(), lw.attn_q_norm_w.data(), n_tokens, nh, hd,
			                   cfg_.rms_eps);
		if (owns_kv && !lw.attn_k_norm_w.empty())
			layernorm_heads_2d(k_buf.data(), lw.attn_k_norm_w.data(), n_tokens, nkvh,
			                   hd, cfg_.rms_eps);
	}

	for (uint32_t t = 0; t < n_tokens; t++) {
		const uint32_t cur_pos = pos + t;
		const uint32_t rope_pos = rope_position(slot_id, cur_pos);
		const float temp_mult =
			use_attn_temp ? attn_temp_multiplier_f32(cur_pos, cfg_.attn_temp_scale,
		                                                 cfg_.attn_temp_floor_scale,
		                                                 cfg_.attn_temp_pos_offset)
				      : 1.0f;

		for (uint32_t h = 0; h < nh; h++) {
			float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
			if (!cfg_.qk_norm_full_dim && !cfg_.qk_norm_per_head_layernorm &&
			    !lw.attn_q_norm_w.empty())
				rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, hd, cfg_.rms_eps);
			if (use_rope)
				apply_rope_chunk_token(qh, t, rope_pos, global_layer);
			if (use_weightless_qk)
				rmsnorm_vec_unit(qh, hd, cfg_.rms_eps);
			if (use_attn_temp) {
				for (uint32_t i = 0u; i < hd; i++)
					qh[i] *= temp_mult;
			}
		}

		if (owns_kv) {
			const uint32_t blk = cur_pos >> kKvBlockShift;
			uint32_t phys_blk = kInvalidKvBlock;
			if (is_ring) {
				phys_blk = slot_id * pk.ring_blocks + (blk % pk.ring_blocks);
			} else {
				if (!kv_pool.is_block_writable(slot_id, blk))
					return -EINVAL;
				phys_blk = kv_pool.lookup_block(slot_id, blk);
				if (phys_blk == kInvalidKvBlock)
					return -EINVAL;
			}
			const uint32_t off_in_blk = cur_pos & (kKvBlockSize - 1u);

			for (uint32_t kvh = 0; kvh < nkvh; kvh++) {
				float *kh =
					k_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;
				float *vh =
					v_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;

				if (!cfg_.qk_norm_full_dim && !cfg_.qk_norm_per_head_layernorm &&
				    !lw.attn_k_norm_w.empty())
					rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, hd,
					            cfg_.rms_eps);
				if (use_rope)
					apply_rope_chunk_token(kh, t, rope_pos, global_layer);
				if (use_weightless_qk)
					rmsnorm_vec_unit(kh, hd, cfg_.rms_eps);
				if (cfg_.has_v_norm_weightless)
					rmsnorm_vec_unit(vh, hd, cfg_.rms_eps);

				const uint64_t k_off =
					kv_pool_row_offset(phys_blk, kvh, off_in_blk, nkvh, k_rb);
				const uint64_t v_off =
					kv_pool_row_offset(phys_blk, kvh, off_in_blk, nkvh, v_rb);
				quantize_kv_row(kv_tk, kh, pk.k_pool.data() + k_off, hd);
				quantize_kv_row(kv_tv, vh, pk.v_pool.data() + v_off, hd);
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

	/* Causal GQA attention (dense or QSA top-K sparse) over paged KV pools */
	std::vector<float> attn_out(static_cast<size_t>(n_tokens) * nh * hd, 0.0f);
	std::vector<float> scores;
	std::vector<uint32_t> selected_pos;
	std::vector<std::pair<float, uint32_t>> blk_scores;
	const float scale = cfg_.effective_attn_scale();
	const uint32_t gqa_ratio = (nkvh > 0u) ? (nh / nkvh) : 1u;

	for (uint32_t t = 0; t < n_tokens; t++) {
		const uint32_t max_k_pos =
			(pk.sliding_window > 0u && !pending_bidir_max_k_.empty() &&
		         t < pending_bidir_max_k_.size())
				? std::min(std::max(pending_bidir_max_k_[t], pos + t),
		                           pos + n_tokens - 1u)
				: (pos + t);
		const uint32_t seq_len = max_k_pos + 1u;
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

		const uint32_t min_pos =
			(!use_sparse && pk.sliding_window > 0u)
				? swa_min_key_pos(pos + t, pk.sliding_window, cfg_.swa_is_chunked)
				: 0u;
		const uint32_t n_attend = use_sparse ? static_cast<uint32_t>(selected_pos.size())
		                                     : (seq_len - min_pos);
		scores.resize(n_attend);
		const bool k_rot = kv_type_is_rotated(kv_tk);
		const bool v_rot = kv_type_is_rotated(kv_tv);
		std::vector<float> q_rot_buf;
		if (k_rot)
			q_rot_buf.resize(hd);

		for (uint32_t h = 0; h < nh; h++) {
			const uint32_t kvh = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
			const float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
			const float *qh_use = qh;
			if (k_rot) {
				std::memcpy(q_rot_buf.data(), qh,
				            static_cast<size_t>(hd) * sizeof(float));
				kv_rht32_forward(q_rot_buf.data(), hd);
				qh_use = q_rot_buf.data();
			}

			float max_s = -std::numeric_limits<float>::infinity();
			for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
				const uint32_t s =
					use_sparse ? selected_pos[idx_s] : (min_pos + idx_s);
				const uint32_t blk_s = s >> kKvBlockShift;
				const uint32_t phys_blk =
					is_ring ? (slot_id * pk.ring_blocks +
				                   (blk_s % pk.ring_blocks))
						: kv_pool.lookup_block(slot_id, blk_s);
				if (phys_blk == kInvalidKvBlock)
					return -EINVAL;
				const uint32_t off_in_blk = s & (kKvBlockSize - 1u);
				const uint64_t k_off =
					kv_pool_row_offset(phys_blk, kvh, off_in_blk, nkvh, k_rb);
				float sc = dot_kv_row_rotated(kv_tk, pk.k_pool.data() + k_off,
				                              qh_use, hd) *
				           scale;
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
				const uint32_t s =
					use_sparse ? selected_pos[idx_s] : (min_pos + idx_s);
				const float p = scores[idx_s] * inv_sum;
				const uint32_t blk_s = s >> kKvBlockShift;
				const uint32_t phys_blk =
					is_ring ? (slot_id * pk.ring_blocks +
				                   (blk_s % pk.ring_blocks))
						: kv_pool.lookup_block(slot_id, blk_s);
				const uint32_t off_in_blk = s & (kKvBlockSize - 1u);
				const uint64_t v_off =
					kv_pool_row_offset(phys_blk, kvh, off_in_blk, nkvh, v_rb);
				axpy_kv_row_rotated(kv_tv, pk.v_pool.data() + v_off, p, oh, hd);
			}
			if (v_rot)
				kv_rht32_inverse(oh, hd);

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
