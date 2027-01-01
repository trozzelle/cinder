/*
 * Cinder: backend/cpu/mhc_ple.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/glm5_model.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::set_ple_tokens_slot(uint32_t slot_id, const int32_t *token_ids, uint32_t pos,
                                       uint32_t n_tokens)
{
	if (n_tokens == 0u)
		return 0;
	if (!token_ids)
		return -EINVAL;
	if (!cfg_.needs_ple_tokens() || experts_only_)
		return 0;
	if (cfg_.has_gemma4_ple()) {
		if (slot_id >= slot_states_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		return compute_gemma4_ple_tokens(token_ids, n_tokens, false);
	}
	if (slot_id >= slot_ple_tok_hist_.size())
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	auto &hist = slot_ple_tok_hist_[slot_id];
	if (hist.size() < max_seq_len_)
		hist.resize(max_seq_len_, ple_fill_token());
	std::memcpy(hist.data() + pos, token_ids, static_cast<size_t>(n_tokens) * sizeof(int32_t));
	return 0;
}

int CpuRefBackend::set_ple_tokens_batched(const BatchItem *items, const int32_t *token_ids,
                                          uint32_t n_items)
{
	if (n_items == 0u)
		return 0;
	if (!items || !token_ids)
		return -EINVAL;
	if (!cfg_.needs_ple_tokens() || experts_only_)
		return 0;
	if (cfg_.has_gemma4_ple()) {
		if (slot_states_.empty())
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, false);
		if (vrc != 0)
			return vrc;
		return compute_gemma4_ple_tokens(token_ids, n_items, true);
	}
	if (slot_ple_tok_hist_.empty())
		return -EINVAL;
	int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, false);
	if (vrc != 0)
		return vrc;
	for (uint32_t i = 0u; i < n_items; i++) {
		if (scope_disable_lookup_item(i))
			continue;
		int rc = set_ple_tokens_slot(items[i].slot_id, &token_ids[i], items[i].pos, 1u);
		if (rc != 0)
			return rc;
	}
	return 0;
}

uint32_t CpuRefBackend::hc_inject_width() const
{
	return cfg_.mhc_variant == MhcVariant::Glm5Next ? glm5_mhc_inject_width(cfg_.hc_mult)
	                                                : cfg_.hc_mult;
}

void CpuRefBackend::layer_pre(const CpuLayerWeights &lw, bool ffn_site, const float *hidden,
                              uint32_t n_tokens, float *x_norm, float *inject,
                              float *read_shares_out) const
{
	if (cfg_.mhc_variant != MhcVariant::Glm5Next) {
		run_hc_mix(hidden, ffn_site ? lw.hc_ffn : lw.hc_attn, n_tokens, x_norm, inject,
		           read_shares_out);
		return;
	}
	/* GLM-5.3: Sinkhorn mix of the flat streams, collapse by the pre gates, then the layer's RMSNorm. */
	const CpuGlm5Hc &hc = lw.glm5_hc[ffn_site ? 1 : 0];
	const std::vector<float> &norm_w = ffn_site ? lw.ffn_norm_w : lw.attn_norm_w;
	const uint32_t H = cfg_.hc_mult, D = cfg_.d_model, W = glm5_mhc_inject_width(H);
	Glm5MhcParams p;
	p.hc = H;
	p.dim = D;
	p.sinkhorn_iters = cfg_.glm5.sinkhorn_iters;
	p.eps = cfg_.glm5.hc_eps;
	p.rms_eps = cfg_.rms_eps;
	std::vector<float> pre(H), collapsed(D);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *x = hidden + static_cast<size_t>(t) * H * D;
		float *rec = inject + static_cast<size_t>(t) * W;
		glm5_mhc_mix_cpu(x, hc.fn.data(), hc.base.data(), hc.scale, p, pre.data(), rec,
		                 rec + H);
		if (read_shares_out) {
			float sum = 0.0f;
			for (uint32_t c = 0u; c < H; c++)
				sum += std::max(0.0f, pre[c]);
			float *rd = read_shares_out + static_cast<size_t>(t) * H;
			if (sum > 0.0f) {
				for (uint32_t c = 0u; c < H; c++)
					rd[c] = std::max(0.0f, pre[c]) / sum;
			} else {
				for (uint32_t c = 0u; c < H; c++)
					rd[c] = 1.0f / static_cast<float>(H);
			}
		}
		glm5_mhc_collapse_cpu(x, pre.data(), H, D, collapsed.data());
		rmsnorm_vec(collapsed.data(), norm_w.data(), x_norm + static_cast<size_t>(t) * D, D,
		            cfg_.rms_eps);
	}
}

void CpuRefBackend::layer_post(float *hidden, const float *branch, const float *inject,
                               uint32_t n_tokens) const
{
	if (cfg_.mhc_variant != MhcVariant::Glm5Next) {
		run_hc_combine(hidden, branch, inject, n_tokens);
		return;
	}
	const uint32_t H = cfg_.hc_mult, D = cfg_.d_model, W = glm5_mhc_inject_width(H);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		float *x = hidden + static_cast<size_t>(t) * H * D;
		const float *rec = inject + static_cast<size_t>(t) * W;
		glm5_mhc_expand_cpu(x, branch + static_cast<size_t>(t) * D, rec, rec + H, H, D, x);
	}
}

int CpuRefBackend::glm5_head_norm(const float *h, uint32_t n_tokens,
                                  const std::vector<float> &norm_w, float *out) const
{
	const uint32_t d = cfg_.d_model, hc = cfg_.hc_mult;
	if (norm_w.size() != d)
		return -EINVAL;
	std::vector<float> mean(d);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *src = h + static_cast<size_t>(t) * hc * d;
		for (uint32_t i = 0u; i < d; i++) {
			float s = 0.0f;
			for (uint32_t c = 0u; c < hc; c++)
				s += src[static_cast<size_t>(c) * d + i];
			mean[i] = s / static_cast<float>(hc);
		}
		rmsnorm_vec(mean.data(), norm_w.data(), out + static_cast<size_t>(t) * d, d,
		            cfg_.rms_eps);
	}
	return 0;
}

void CpuRefBackend::run_hc_mix(const float *hidden, const CpuHcBlock &hc, uint32_t n_tokens,
                               float *mixed_out, float *inject_out, float *read_shares_out) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = cfg_.hc_mult;
	const uint32_t hc_dim = cfg_.residual_dim();
	const uint32_t rank = (hc.low_rank > 0u) ? hc.low_rank : cfg_.hc_low_rank;
	const float inv_hc = 1.0f / static_cast<float>(mult);

	/* Per-stream RMSNorm */
	std::vector<float> xn(static_cast<size_t>(n_tokens) * hc_dim);
	for (uint32_t t = 0; t < n_tokens; t++) {
		for (uint32_t c = 0; c < mult; c++) {
			const size_t off = (static_cast<size_t>(t) * mult + c) * d;
			rmsnorm_vec(hidden + off, hc.norm_w.data() + static_cast<size_t>(c) * d,
			            xn.data() + off, d, cfg_.rms_eps);
		}
	}

	/* lo = silu((w_down @ xn) / hc), plus fused inject = (w_inject @ xn) / hc */
	std::vector<float> lo(static_cast<size_t>(n_tokens) * rank);
	if (hc.is_fused) {
		const uint32_t di_dim = rank + mult;
		std::vector<float> di(static_cast<size_t>(n_tokens) * di_dim);
		matmul(xn.data(), n_tokens, hc.down_inject, nullptr, di.data());
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *src = di.data() + static_cast<size_t>(t) * di_dim;
			float *lo_t = lo.data() + static_cast<size_t>(t) * rank;
			for (uint32_t r = 0; r < rank; r++)
				lo_t[r] = silu_f32(src[r] * inv_hc);
			if (inject_out && hc.has_inject) {
				float *inj_t = inject_out + static_cast<size_t>(t) * mult;
				for (uint32_t c = 0; c < mult; c++)
					inj_t[c] = src[rank + c] * inv_hc;
			}
		}
	} else {
		matmul(xn.data(), n_tokens, hc.down, nullptr, lo.data());
		for (float &v : lo)
			v = silu_f32(v * inv_hc);
	}

	/* gate = w_up @ lo */
	std::vector<float> gate(static_cast<size_t>(n_tokens) * hc_dim);
	matmul(lo.data(), n_tokens, hc.up, nullptr, gate.data());

	/* mixed[t, d] = (1 / hc) * sum_c(xn[t, c, d] * sigmoid(gate[t, c, d])) */
	for (uint32_t t = 0; t < n_tokens; t++) {
		float *dst = mixed_out + static_cast<size_t>(t) * d;
		std::memset(dst, 0, d * sizeof(float));
		float read_sum = 0.0f;
		for (uint32_t c = 0; c < mult; c++) {
			const size_t off = (static_cast<size_t>(t) * mult + c) * d;
			const float *xc = xn.data() + off;
			const float *gc = gate.data() + off;
			float g_sum = 0.0f;
			for (uint32_t i = 0; i < d; i++) {
				const float s = sigmoid_f32(gc[i]);
				dst[i] += xc[i] * s;
				g_sum += s;
			}
			if (read_shares_out) {
				const float gm = g_sum / static_cast<float>(d);
				read_shares_out[static_cast<size_t>(t) * mult + c] = gm;
				read_sum += gm;
			}
		}
		if (read_shares_out) {
			float *rd = read_shares_out + static_cast<size_t>(t) * mult;
			if (read_sum > 0.0f) {
				for (uint32_t c = 0; c < mult; c++)
					rd[c] /= read_sum;
			} else {
				for (uint32_t c = 0; c < mult; c++)
					rd[c] = inv_hc;
			}
		}
		for (uint32_t i = 0; i < d; i++)
			dst[i] *= inv_hc;
	}
	/* inject = (w_inject @ xn) / hc (fused path already populated inject_out above) */
	if (inject_out && hc.has_inject && !hc.is_fused) {
		matmul(xn.data(), n_tokens, hc.inject, nullptr, inject_out);
		const size_t n_inj = static_cast<size_t>(n_tokens) * mult;
		for (size_t i = 0; i < n_inj; i++)
			inject_out[i] *= inv_hc;
	}
}

void CpuRefBackend::run_hc_combine(float *hidden, const float *block_out, const float *inject,
                                   uint32_t n_tokens) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = cfg_.hc_mult;
	for (uint32_t t = 0; t < n_tokens; t++) {
		const float *bo = block_out + static_cast<size_t>(t) * d;
		for (uint32_t c = 0; c < mult; c++) {
			const float g =
				2.0f * sigmoid_f32(inject[static_cast<size_t>(t) * mult + c]);
			float *dst = hidden + (static_cast<size_t>(t) * mult + c) * d;
			for (uint32_t i = 0; i < d; i++)
				dst[i] += g * bo[i];
		}
	}
}

int CpuRefBackend::run_ple(const CpuLayerWeights &lw, CpuLayerState &st,
                           const std::vector<int32_t> &tok_hist, float *hidden, uint32_t pos,
                           uint32_t n_tokens, bool record_history) const
{
	if (!has_ple_embd_ || pos > tok_hist.size() || n_tokens > tok_hist.size() - pos)
		return -EINVAL;

	const uint32_t d = cfg_.d_model;
	const uint32_t mult = cfg_.hc_mult;
	const uint32_t hc_dim = cfg_.residual_dim();
	const uint32_t ngram = cfg_.ple_ngram_size;
	const uint32_t n_heads = cfg_.ple_n_heads;
	const uint32_t hdim = cfg_.ple_head_dim;
	const uint32_t ple_in = n_heads * hdim;
	const uint32_t kern = cfg_.ple_conv_kernel;
	const uint32_t dil = std::max<uint32_t>(1u, ngram);
	const uint32_t hist_len = (kern > 1u) ? ((kern - 1u) * dil) : 0u;

	std::vector<float> ple_emb(static_cast<size_t>(n_tokens) * ple_in, 0.0f);
	int rc = gather_ple_ngram_embeddings_table(cfg_, tok_hist, pos, n_tokens, lw.ple_idx,
	                                           ple_table_, ple_scale_, ple_emb.data());
	if (rc != 0)
		return rc;

	std::vector<float> key(static_cast<size_t>(n_tokens) * hc_dim);
	std::vector<float> val(static_cast<size_t>(n_tokens) * d);
	matmul(ple_emb.data(), n_tokens, lw.ple_key, nullptr, key.data());
	matmul(ple_emb.data(), n_tokens, lw.ple_value, nullptr, val.data());

	std::vector<float> key_n(static_cast<size_t>(n_tokens) * hc_dim);
	std::vector<float> qry_n(static_cast<size_t>(n_tokens) * hc_dim);
	std::vector<float> gated(static_cast<size_t>(n_tokens) * hc_dim);
	std::vector<float> normed(static_cast<size_t>(n_tokens) * hc_dim);
	const float inv_sqrt_d = 1.0f / std::sqrtf(static_cast<float>(d));

	for (uint32_t t = 0; t < n_tokens; t++) {
		const float *vt = val.data() + static_cast<size_t>(t) * d;
		for (uint32_t c = 0; c < mult; c++) {
			const size_t off = (static_cast<size_t>(t) * mult + c) * d;
			const float *wnk = lw.ple_norm_key.data() + static_cast<size_t>(c) * d;
			const float *wnq = lw.ple_norm_query.data() + static_cast<size_t>(c) * d;
			const float *wnc = lw.ple_norm_conv.data() + static_cast<size_t>(c) * d;

			rmsnorm_vec(key.data() + off, wnk, key_n.data() + off, d, cfg_.rms_eps);
			rmsnorm_vec(hidden + off, wnq, qry_n.data() + off, d, cfg_.rms_eps);

			float dot = 0.0f;
			for (uint32_t i = 0u; i < d; i++)
				dot += key_n[off + i] * qry_n[off + i];
			const float s = dot * inv_sqrt_d;
			const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
			const float g =
				sigmoid_f32(sgn * std::sqrtf(std::max(std::fabs(s), 1e-6f)));

			for (uint32_t i = 0u; i < d; i++)
				gated[off + i] = vt[i] * g;

			rmsnorm_vec(gated.data() + off, wnc, normed.data() + off, d, cfg_.rms_eps);
		}
	}

	/* Dilated causal depthwise conv1d + rolling state update + SiLU */
	std::vector<float> conv_out(static_cast<size_t>(n_tokens) * hc_dim);
	for (uint32_t t = 0; t < n_tokens; t++) {
		const float *nt = normed.data() + static_cast<size_t>(t) * hc_dim;
		float *ct = conv_out.data() + static_cast<size_t>(t) * hc_dim;

		for (uint32_t ch = 0; ch < hc_dim; ch++) {
			const float *wc = lw.ple_conv1d_w.data() + static_cast<size_t>(ch) * kern;
			float acc = 0.0f;
			if (hist_len > 0u) {
				float *cs = st.ple_conv_state.data() +
				            static_cast<size_t>(ch) * hist_len;
				for (uint32_t k = 0u; k + 1u < kern; k++) {
					const uint32_t tap = hist_len - (kern - 1u - k) * dil;
					acc += cs[tap] * wc[k];
				}
				acc += nt[ch] * wc[kern - 1u];
				for (uint32_t m = 0u; m + 1u < hist_len; m++)
					cs[m] = cs[m + 1u];
				cs[hist_len - 1u] = nt[ch];
			} else {
				acc = nt[ch] * wc[0];
			}
			ct[ch] = silu_f32(acc);
		}

		if (record_history) {
			const uint32_t slot = st.hist_ple_cursor;
			if (slot < st.hist_ple_conv.size())
				st.hist_ple_conv[slot] = st.ple_conv_state;
			st.hist_ple_cursor = slot + 1u;
		}
	}

	const size_t total = static_cast<size_t>(n_tokens) * hc_dim;
	for (size_t i = 0; i < total; i++)
		hidden[i] += gated[i] + conv_out[i];
	return 0;
}

} /* namespace cinder::cpu_internal */
