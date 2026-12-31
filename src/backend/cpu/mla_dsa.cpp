/*
 * Cinder: backend/cpu/mla_dsa.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "core/glm5_model.h"
#include "core/kv_types.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::load_dsa_from_manifest(const ModelStore &store,
                                          const DsaIndexerWeightManifest &d,
                                          CpuLayerWeights &lw) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	struct Slot {
		const TensorView *src;
		TensorView *dst;
	};
	/* The key-pool gate and position bias are absent from an uncompressed (one key per block) indexer. */
	const Slot views[] = {
		{d.wq_b, &lw.dsa_wq_b},
		{d.wk, &lw.dsa_wk},
		{d.weights_proj, &lw.dsa_wproj},
		{d.pool_gate, &lw.dsa_gate},
	};
	for (const Slot &s : views) {
		if (!s.src)
			continue;
		const TensorView *mv = materialize_view(store, s.src);
		if (!mv)
			return -EIO;
		*s.dst = *mv;
	}
	if (!d.wq_b || !d.wk || !d.weights_proj || (dp.kpool > 1u && (!d.pool_gate || !d.pool_ape)))
		return -EINVAL; /* blocks of several keys are pooled by the gate and the position bias */
	int rc = 0;
	if ((rc = load_f32_vec(store, d.k_norm, lw.dsa_k_norm_w)) != 0)
		return rc;
	lw.dsa_ape.clear();
	if (d.pool_ape && (rc = load_f32_vec(store, d.pool_ape, lw.dsa_ape)) != 0)
		return rc;
	lw.dsa_k_norm_b.clear();
	if (d.k_norm_bias && (rc = load_f32_vec(store, d.k_norm_bias, lw.dsa_k_norm_b)) != 0)
		return rc;
	if (lw.dsa_k_norm_w.size() != dp.head_dim ||
	    (!lw.dsa_ape.empty() &&
	     lw.dsa_ape.size() != static_cast<size_t>(dp.kpool) * dp.head_dim) ||
	    (!lw.dsa_k_norm_b.empty() && lw.dsa_k_norm_b.size() != dp.head_dim))
		return -EINVAL;
	return 0;
}

int CpuRefBackend::load_mla_from_manifest(const ModelStore &store, const MlaAttnWeightManifest &a,
                                          CpuLayerWeights &lw) const
{
	const MlaParams &p = cfg_.mla;
	const size_t heads = cfg_.n_heads;
	const size_t nope = p.qk_nope_head_dim;
	const size_t dv = p.v_head_dim;
	const size_t kvl = p.kv_lora_rank;
	int rc = 0;

	lw.is_mla = true;
	lw.mla_q_lora = a.has_q_lora;
	if (a.has_q_lora) {
		const TensorView *qa = materialize_view(store, a.q_a);
		const TensorView *qb = materialize_view(store, a.q_b);
		if (!qa || !qb)
			return -EIO;
		lw.mla_q_a = *qa;
		lw.mla_q_b = *qb;
		if ((rc = load_f32_vec(store, a.q_a_norm, lw.mla_q_a_norm_w)) != 0)
			return rc;
		if (a.q_a_bias && (rc = load_f32_vec(store, a.q_a_bias, lw.mla_q_a_bias)) != 0)
			return rc;
	} else {
		const TensorView *wq = materialize_view(store, a.q);
		if (!wq)
			return -EIO;
		lw.mla_q = *wq;
		if (a.q_bias && (rc = load_f32_vec(store, a.q_bias, lw.mla_q_bias)) != 0)
			return rc;
	}

	const TensorView *kva = materialize_view(store, a.kv_a);
	const TensorView *wo = materialize_view(store, a.output);
	if (!kva || !wo)
		return -EIO;
	lw.mla_kv_a = *kva;
	lw.attn_output = *wo;
	if ((rc = load_f32_vec(store, a.kv_a_norm, lw.mla_kv_a_norm_w)) != 0)
		return rc;
	if (a.kv_a_bias && (rc = load_f32_vec(store, a.kv_a_bias, lw.mla_kv_a_bias)) != 0)
		return rc;
	if (a.output_bias && (rc = load_f32_vec(store, a.output_bias, lw.attn_output_bias)) != 0)
		return rc;

	/*
	 * W_UK / W_UV are dequantized once through the format-agnostic loader, so attention
	 * runs on FP32 whatever quantization the checkpoint used for kv_b.
	 */
	lw.mla_w_uk.assign(heads * nope * kvl, 0.0f);
	lw.mla_w_uv.assign(heads * dv * kvl, 0.0f);
	std::vector<float> raw;
	if (!a.split_kv_b) {
		if ((rc = load_f32_vec(store, a.kv_b, raw)) != 0)
			return rc;
		if (raw.size() != heads * (nope + dv) * kvl)
			return -EINVAL;
		for (size_t h = 0u; h < heads; h++) {
			const float *src = raw.data() + h * (nope + dv) * kvl;
			std::memcpy(lw.mla_w_uk.data() + h * nope * kvl, src,
			            nope * kvl * sizeof(float));
			std::memcpy(lw.mla_w_uv.data() + h * dv * kvl, src + nope * kvl,
			            dv * kvl * sizeof(float));
		}
	} else {
		/* attn_k_b is [H][kv_lora][nope] (the transpose of W_UK); attn_v_b is [H][v][kv_lora] (W_UV). */
		if ((rc = load_f32_vec(store, a.k_b, raw)) != 0)
			return rc;
		if (raw.size() != heads * kvl * nope)
			return -EINVAL;
		for (size_t h = 0u; h < heads; h++)
			for (size_t j = 0u; j < kvl; j++)
				for (size_t i = 0u; i < nope; i++)
					lw.mla_w_uk[(h * nope + i) * kvl + j] =
						raw[(h * kvl + j) * nope + i];
		if ((rc = load_f32_vec(store, a.v_b, lw.mla_w_uv)) != 0)
			return rc;
		if (lw.mla_w_uv.size() != heads * dv * kvl)
			return -EINVAL;
	}
	return 0;
}

void CpuRefBackend::mla_project(const CpuLayerWeights &lw, const float *x_norm, uint32_t pos,
                                uint32_t n_tokens, std::vector<float> &q, std::vector<float> &rows,
                                std::vector<float> *q_latent) const
{
	const MlaParams &p = cfg_.mla;
	const uint32_t H = cfg_.n_heads;
	const uint32_t dq = p.qk_head_dim();
	const uint32_t row = p.kv_row_elems();

	q.resize(static_cast<size_t>(n_tokens) * H * dq);
	if (lw.mla_q_lora) {
		const uint32_t r = p.q_lora_rank;
		std::vector<float> ca(static_cast<size_t>(n_tokens) * r);
		std::vector<float> can(static_cast<size_t>(n_tokens) * r);
		matmul(x_norm, n_tokens, lw.mla_q_a, &lw.mla_q_a_bias, ca.data());
		for (uint32_t t = 0u; t < n_tokens; t++)
			mla_rmsnorm(ca.data() + static_cast<size_t>(t) * r,
			            lw.mla_q_a_norm_w.data(),
			            can.data() + static_cast<size_t>(t) * r, r, cfg_.rms_eps);
		matmul(can.data(), n_tokens, lw.mla_q_b, nullptr, q.data());
		if (q_latent)
			*q_latent = std::move(can);
	} else {
		matmul(x_norm, n_tokens, lw.mla_q, &lw.mla_q_bias, q.data());
	}

	std::vector<float> kv_raw(static_cast<size_t>(n_tokens) * row);
	matmul(x_norm, n_tokens, lw.mla_kv_a, &lw.mla_kv_a_bias, kv_raw.data());

	rows.resize(static_cast<size_t>(n_tokens) * row);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		mla_rope_q(p, H, pos + t, mla_inv_freq_.data(),
		           q.data() + static_cast<size_t>(t) * H * dq);
		mla_make_latent_row(p, kv_raw.data() + static_cast<size_t>(t) * row,
		                    lw.mla_kv_a_norm_w.data(), cfg_.rms_eps, pos + t,
		                    mla_inv_freq_.data(),
		                    rows.data() + static_cast<size_t>(t) * row);
	}
}

void CpuRefBackend::mla_attend(const CpuLayerWeights &lw, const std::vector<float> &q,
                               const std::vector<float> &latent, uint32_t pos, uint32_t n_tokens,
                               std::vector<float> &attn_out) const
{
	attn_out.assign(static_cast<size_t>(n_tokens) * cfg_.n_heads * cfg_.mla.v_head_dim, 0.0f);
	if (n_tokens >= kMlaDecompressMinTokens) {
		mla_attention_decompressed_ref(cfg_.mla, cfg_.n_heads, q.data(), latent.data(),
		                               lw.mla_w_uk.data(), lw.mla_w_uv.data(), pos,
		                               n_tokens, attn_out.data());
	} else {
		mla_attention_absorbed_ref(cfg_.mla, cfg_.n_heads, q.data(), latent.data(),
		                           lw.mla_w_uk.data(), lw.mla_w_uv.data(), pos, n_tokens,
		                           attn_out.data());
	}
}

int CpuRefBackend::mla_paged_store_gather(size_t layer_idx, uint32_t slot_id,
                                          const std::vector<float> &rows, uint32_t pos,
                                          uint32_t n_tokens, std::vector<float> &latent)
{
	if (!state_coord_.has_paged_kv() || layer_idx >= paged_kv_layers_.size())
		return -EINVAL;
	auto &pk = paged_kv_layers_[layer_idx];
	const auto &kv_pool = state_coord_.kv_pool();
	const auto kv_tk = state_coord_.kv_type_k();
	const size_t k_rb = state_coord_.k_row_bytes();
	const uint32_t row = cfg_.mla.kv_row_elems();

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t cur_pos = pos + t;
		const uint32_t blk = cur_pos >> kKvBlockShift;
		if (!kv_pool.is_block_writable(slot_id, blk))
			return -EINVAL;
		const uint32_t phys_blk = kv_pool.lookup_block(slot_id, blk);
		if (phys_blk == kInvalidKvBlock)
			return -EINVAL;
		const uint64_t k_off =
			kv_pool_row_offset(phys_blk, 0u, cur_pos & (kKvBlockSize - 1u), 1u, k_rb);
		quantize_kv_row(kv_tk, rows.data() + static_cast<size_t>(t) * row,
		                pk.k_pool.data() + k_off, row);
	}

	const uint32_t total = pos + n_tokens;
	latent.assign(static_cast<size_t>(total) * row, 0.0f);
	for (uint32_t s = 0u; s < total; s++) {
		const uint32_t phys_blk = kv_pool.lookup_block(slot_id, s >> kKvBlockShift);
		if (phys_blk == kInvalidKvBlock)
			return -EINVAL;
		const uint64_t k_off =
			kv_pool_row_offset(phys_blk, 0u, s & (kKvBlockSize - 1u), 1u, k_rb);
		dequantize_kv_row(kv_tk, pk.k_pool.data() + k_off,
		                  latent.data() + static_cast<size_t>(s) * row, row);
	}
	return 0;
}

int CpuRefBackend::mla_contiguous_store_gather(CpuLayerState &st, const std::vector<float> &rows,
                                               uint32_t pos, uint32_t n_tokens,
                                               std::vector<float> &latent) const
{
	const uint32_t row = cfg_.mla.kv_row_elems();
	const size_t total = static_cast<size_t>(pos) + n_tokens;
	if (st.k_cache.size() < total * row)
		return -EINVAL;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		uint16_t *dst = st.k_cache.data() + (static_cast<size_t>(pos) + t) * row;
		for (uint32_t i = 0u; i < row; i++)
			dst[i] = f32_to_f16(rows[static_cast<size_t>(t) * row + i]);
	}
	latent.resize(total * row);
	for (size_t i = 0u; i < latent.size(); i++)
		latent[i] = f16_to_f32(st.k_cache[i]);
	return 0;
}

int CpuRefBackend::run_mla_attention_paged(size_t layer_idx, uint32_t slot_id, const float *x_norm,
                                           uint32_t pos, uint32_t n_tokens, float *out_proj)
{
	if (!state_coord_.has_paged_kv() || layer_idx >= paged_kv_layers_.size())
		return -EINVAL;
	const auto &lw = layers_[layer_idx];

	std::vector<float> q, rows, latent;
	mla_project(lw, x_norm, pos, n_tokens, q, rows);
	int rc = mla_paged_store_gather(layer_idx, slot_id, rows, pos, n_tokens, latent);
	if (rc != 0)
		return rc;

	std::vector<float> attn_out;
	mla_attend(lw, q, latent, pos, n_tokens, attn_out);
	matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
	return 0;
}

int CpuRefBackend::run_mla_attention_contiguous(const CpuLayerWeights &lw, CpuLayerState &st,
                                                const float *x_norm, uint32_t pos,
                                                uint32_t n_tokens, float *out_proj) const
{
	std::vector<float> q, rows, latent;
	mla_project(lw, x_norm, pos, n_tokens, q, rows);
	int rc = mla_contiguous_store_gather(st, rows, pos, n_tokens, latent);
	if (rc != 0)
		return rc;

	std::vector<float> attn_out;
	mla_attend(lw, q, latent, pos, n_tokens, attn_out);
	matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
	return 0;
}

void CpuRefBackend::dsa_rope(float *vec, uint32_t pos) const
{
	const uint32_t rope = cfg_.mla.rope_dim();
	if (rope > 0u)
		mla_apply_rope(vec, rope, pos, mla_inv_freq_.data(), 1.0f,
		               cfg_.glm5.dsa.rope_interleave);
}

int CpuRefBackend::dsa_attend(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
                              const std::vector<float> &qr, const std::vector<float> &q,
                              const std::vector<float> &latent, uint32_t pos, uint32_t n_tokens,
                              std::vector<float> &attn_out) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	const uint32_t ih = dp.n_heads, id = dp.head_dim, kpool = dp.kpool;
	const uint32_t H = cfg_.n_heads;
	const uint32_t dq = cfg_.mla.qk_head_dim();
	const uint32_t dv = cfg_.mla.v_head_dim;
	const size_t idx_row = static_cast<size_t>(2u) * id;
	const size_t total = static_cast<size_t>(pos) + n_tokens;
	if (st.dsa_idx.size() < total * idx_row || st.dsa_pool.size() < (total / kpool) * id)
		return -EINVAL;

	/* A one-key block is its own pooled key (softmax over one element is 1): no pool gate, no position bias. */
	const bool identity_pool = kpool == 1u;
	std::vector<float> iq(static_cast<size_t>(n_tokens) * ih * id);
	std::vector<float> iw(static_cast<size_t>(n_tokens) * ih);
	std::vector<float> ik(static_cast<size_t>(n_tokens) * id);
	std::vector<float> ig(identity_pool ? 0u : static_cast<size_t>(n_tokens) * id);
	matmul(qr.data(), n_tokens, lw.dsa_wq_b, nullptr, iq.data());
	matmul(x_norm, n_tokens, lw.dsa_wk, nullptr, ik.data());
	matmul(x_norm, n_tokens, lw.dsa_wproj, nullptr, iw.data());
	if (!identity_pool)
		matmul(x_norm, n_tokens, lw.dsa_gate, nullptr, ig.data());

	const float w_scale = 1.0f / std::sqrt(static_cast<float>(ih) * static_cast<float>(id));
	const float *k_bias = lw.dsa_k_norm_b.empty() ? nullptr : lw.dsa_k_norm_b.data();
	std::vector<float> ln(id);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		float *ikt = ik.data() + static_cast<size_t>(t) * id;
		dsa_layernorm_cpu(ikt, lw.dsa_k_norm_w.data(), k_bias, ln.data(), id, 1e-6f);
		std::memcpy(ikt, ln.data(), static_cast<size_t>(id) * sizeof(float));
		dsa_rope(ikt, pos + t);
		for (uint32_t h = 0u; h < ih; h++)
			dsa_rope(iq.data() + (static_cast<size_t>(t) * ih + h) * id, pos + t);
		for (uint32_t h = 0u; h < ih; h++)
			iw[static_cast<size_t>(t) * ih + h] *= w_scale;
		float *dst = st.dsa_idx.data() + (static_cast<size_t>(pos) + t) * idx_row;
		std::memcpy(dst, ikt, static_cast<size_t>(id) * sizeof(float));
		if (identity_pool)
			std::memset(
				dst + id, 0,
				static_cast<size_t>(id) *
					sizeof(float)); /* the row keeps its [key | gate] layout */
		else
			std::memcpy(dst + id, ig.data() + static_cast<size_t>(t) * id,
			            static_cast<size_t>(id) * sizeof(float));
	}

	std::vector<float> kb(static_cast<size_t>(kpool) * id), gb(static_cast<size_t>(kpool) * id);
	auto pool_block = [&](uint32_t b) {
		if (identity_pool) {
			std::memcpy(st.dsa_pool.data() + static_cast<size_t>(b) * id,
			            st.dsa_idx.data() + static_cast<size_t>(b) * idx_row,
			            static_cast<size_t>(id) * sizeof(float));
			return;
		}
		for (uint32_t j = 0u; j < kpool; j++) {
			const float *r =
				st.dsa_idx.data() + (static_cast<size_t>(b) * kpool + j) * idx_row;
			std::memcpy(kb.data() + static_cast<size_t>(j) * id, r,
			            static_cast<size_t>(id) * sizeof(float));
			std::memcpy(gb.data() + static_cast<size_t>(j) * id, r + id,
			            static_cast<size_t>(id) * sizeof(float));
		}
		dsa_pool_block_cpu(kb.data(), gb.data(), lw.dsa_ape.data(), kpool, id,
		                   st.dsa_pool.data() + static_cast<size_t>(b) * id);
	};

	attn_out.assign(static_cast<size_t>(n_tokens) * H * dv, 0.0f);
	std::vector<int32_t> ids(static_cast<size_t>(dp.topk) + kpool);
	st.dsa_pooled = std::min(st.dsa_pooled, pos / kpool);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t seq = pos + t + 1u;
		for (const uint32_t need = seq / kpool; st.dsa_pooled < need; st.dsa_pooled++)
			pool_block(st.dsa_pooled);
		uint32_t cnt = 0u;
		dsa_select_topk_cpu(iq.data() + static_cast<size_t>(t) * ih * id,
		                    iw.data() + static_cast<size_t>(t) * ih, st.dsa_pool.data(),
		                    seq, dp, ids.data(), &cnt);
		dsa_mla_attention_ref(cfg_.mla, H, q.data() + static_cast<size_t>(t) * H * dq,
		                      latent.data(), lw.mla_w_uk.data(), lw.mla_w_uv.data(),
		                      ids.data(), cnt,
		                      attn_out.data() + static_cast<size_t>(t) * H * dv);
	}
	return 0;
}

int CpuRefBackend::run_dsa_attention_paged(size_t layer_idx, uint32_t slot_id, const float *x_norm,
                                           uint32_t pos, uint32_t n_tokens, float *out_proj)
{
	if (slot_id >= slot_states_.size() || layer_idx >= slot_states_[slot_id].size())
		return -EINVAL;
	const auto &lw = layers_[layer_idx];
	auto &st = slot_states_[slot_id][layer_idx];

	std::vector<float> q, rows, qr, latent, attn_out;
	mla_project(lw, x_norm, pos, n_tokens, q, rows, &qr);
	int rc = mla_paged_store_gather(layer_idx, slot_id, rows, pos, n_tokens, latent);
	if (rc == 0)
		rc = dsa_attend(lw, st, x_norm, qr, q, latent, pos, n_tokens, attn_out);
	if (rc != 0)
		return rc;
	matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
	return 0;
}

int CpuRefBackend::run_dsa_attention_contiguous(const CpuLayerWeights &lw, CpuLayerState &st,
                                                const float *x_norm, uint32_t pos,
                                                uint32_t n_tokens, float *out_proj) const
{
	std::vector<float> q, rows, qr, latent, attn_out;
	mla_project(lw, x_norm, pos, n_tokens, q, rows, &qr);
	int rc = mla_contiguous_store_gather(st, rows, pos, n_tokens, latent);
	if (rc == 0)
		rc = dsa_attend(lw, st, x_norm, qr, q, latent, pos, n_tokens, attn_out);
	if (rc != 0)
		return rc;
	matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
	return 0;
}

} /* namespace cinder::cpu_internal */
