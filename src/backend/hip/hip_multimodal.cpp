/*
 * Cinder: backend/hip/hip_multimodal.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder::hip_internal
{

int HipBackend::embed_tokens(const int32_t *token_ids, uint32_t n_tokens)
{
	if (enc_embed_extras_)
		return embed_tokens_with_types(token_ids, nullptr, n_tokens);
	return embed_tokens_base(token_ids, n_tokens);
}
int HipBackend::embed_tokens_base(const int32_t *token_ids, uint32_t n_tokens)
{
	if (!has_embed_ || !token_ids || n_tokens == 0u || !token_embd_.valid())
		return -EINVAL;

	for (uint32_t t = 0; t < n_tokens; t++) {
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
		const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
		rc = memcpy_async(token_ids_buf_, host_token_ids_.data(), ids_bytes,
		                  kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		token_ids_pending_ = true;
	}

	void *emb_dst = (cfg_.has_mhc() || cfg_.has_altup()) ? x_norm_buf_ : hidden_buf_;
	rc = launch_embed(emb_dst, n_tokens, single_tok_id);
	if (rc != 0)
		return rc;
	if (cfg_.embed_scale != 1.0f) {
		rc = launch_vec_scale(emb_dst, static_cast<uint64_t>(n_tokens) * cfg_.d_model,
		                      cfg_.embed_scale);
		if (rc != 0)
			return rc;
	}

	if (cfg_.has_mhc())
		rc = launch_mhc_broadcast(x_norm_buf_, hidden_buf_, n_tokens);
	else if (cfg_.has_altup())
		rc = g3n_expand_streams(x_norm_buf_, n_tokens, hidden_buf_, nullptr);
	if (rc == 0) {
		h_nextn_tokens_ = 0u;
		last_hidden_tokens_ = n_tokens;
	}
	return rc;
}
/* ------------------------------------------------------------------ */
/* Multimodal hooks: embedding injection, DeepStack residuals, 3D MRoPE  */
/* ------------------------------------------------------------------ */

int HipBackend::inject_token_embeddings(uint32_t n_tokens, const uint32_t *row_indices,
                                        const float *embeddings, uint32_t n_rows)
{
	if (n_rows == 0u)
		return 0;
	if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u || !hidden_buf_ ||
	    scratch_tokens_ < n_tokens)
		return -EINVAL;
	int rc = validate_hidden_rows(n_tokens, row_indices, n_rows);
	if (rc != 0)
		return rc;
	rc = resolve_multimodal_kernels();
	if (rc != 0)
		return rc;
	const size_t rows_bytes = static_cast<size_t>(n_rows) * sizeof(uint32_t);
	const size_t emb_bytes = static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float);
	rc = ensure_mm_buf(mm_rows_buf_, mm_rows_cap_, rows_bytes);
	if (rc == 0)
		rc = ensure_mm_buf(mm_emb_buf_, mm_emb_cap_, emb_bytes);
	if (rc != 0)
		return rc;
	rc = upload_mm_sync(mm_rows_buf_, row_indices, rows_bytes);
	if (rc == 0)
		rc = upload_mm_sync(mm_emb_buf_, embeddings, emb_bytes);
	if (rc != 0)
		return rc;
	if (cfg_.has_altup())
		return g3n_expand_streams(mm_emb_buf_, n_rows, hidden_buf_, mm_rows_buf_);
	return launch_hidden_rows(fn_inject_rows_, hidden_buf_, mm_rows_buf_, mm_emb_buf_, n_rows);
}
int HipBackend::set_deepstack_embeddings(uint32_t layer, uint32_t n_tokens,
                                         const uint32_t *row_indices, const float *embeddings,
                                         uint32_t n_rows)
{
	release_pending_deepstack(layer);
	if (n_rows == 0u)
		return 0;
	if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u)
		return -EINVAL;
	int rc = validate_hidden_rows(n_tokens, row_indices, n_rows);
	if (rc != 0)
		return rc;
	rc = resolve_multimodal_kernels();
	if (rc != 0)
		return rc;
	DeepStackDev e{};
	e.n_rows = n_rows;
	e.n_tokens = n_tokens;
	const size_t rows_bytes = static_cast<size_t>(n_rows) * sizeof(uint32_t);
	const size_t emb_bytes = static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float);
	e.rows = alloc_dev(rows_bytes);
	e.emb = e.rows ? alloc_dev(emb_bytes) : nullptr;
	rc = (e.rows && e.emb) ? 0 : -ENOMEM;
	if (rc == 0)
		rc = upload_mm_sync(e.rows, row_indices, rows_bytes);
	if (rc == 0)
		rc = upload_mm_sync(e.emb, embeddings, emb_bytes);
	if (rc != 0) {
		free_dev(e.rows);
		free_dev(e.emb);
		return rc;
	}
	pending_deepstack_[layer] = e;
	return 0;
}
int HipBackend::set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens)
{
	pending_mrope_tokens_ = 0u;
	if (n_tokens == 0u)
		return 0;
	if (!pos_3d || !cfg_.has_mrope() || !mrope_axis_lut_buf_)
		return -EINVAL;
	int rc = resolve_multimodal_kernels();
	if (rc != 0)
		return rc;
	const size_t bytes = static_cast<size_t>(n_tokens) * 3u * sizeof(int32_t);
	rc = ensure_mm_buf(mrope_pos_buf_, mrope_pos_cap_, bytes);
	if (rc == 0)
		rc = upload_mm_sync(mrope_pos_buf_, pos_3d, bytes);
	if (rc != 0)
		return rc;
	pending_mrope_tokens_ = n_tokens;
	return 0;
}
int HipBackend::set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens)
{
	pending_bidir_tokens_ = 0u;
	if (!max_k_pos || n_tokens == 0u)
		return 0;
	if (!hip_)
		return -ENODEV;
	const size_t bytes = static_cast<size_t>(n_tokens) * sizeof(uint32_t);
	int rc = ensure_mm_buf(bidir_max_k_buf_, bidir_max_k_cap_, bytes);
	if (rc == 0)
		rc = upload_mm_sync(bidir_max_k_buf_, max_k_pos, bytes);
	if (rc != 0)
		return rc;
	pending_bidir_tokens_ = n_tokens;
	return 0;
}
void HipBackend::set_slot_mrope_delta(uint32_t slot_id, int32_t delta)
{
	if (slot_id < slot_mrope_delta_.size())
		slot_mrope_delta_[slot_id] = delta;
}
int32_t HipBackend::slot_mrope_delta(uint32_t slot_id) const
{
	return slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
}
/* Rows must be unique (the kernels write them concurrently) and inside the chunk. */
int HipBackend::validate_hidden_rows(uint32_t n_tokens, const uint32_t *rows, uint32_t n_rows)
{
	if (n_rows > n_tokens)
		return -EINVAL;
	std::vector<uint8_t> seen(n_tokens, 0u);
	for (uint32_t i = 0u; i < n_rows; i++) {
		if (rows[i] >= n_tokens || seen[rows[i]] != 0u)
			return -EINVAL;
		seen[rows[i]] = 1u;
	}
	return 0;
}
/* Grows a persistent multimodal staging buffer; the old one is freed only once the stream is idle. */
int HipBackend::ensure_mm_buf(void *&buf, size_t &cap, size_t bytes)
{
	if (buf && cap >= bytes)
		return 0;
	if (buf) {
		int rc = sync();
		if (rc != 0)
			return rc;
		free_dev(buf);
		cap = 0u;
	}
	buf = alloc_dev(bytes);
	if (!buf)
		return -ENOMEM;
	cap = bytes;
	return 0;
}
/* hidden[rows[r]] (all hc_mult streams) = / += emb[r] for r < n_rows, in stream order. */
int HipBackend::launch_hidden_rows(hipFunction_t fn, void *hidden, const void *rows,
                                   const void *emb, uint32_t n_rows) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t hc = std::max<uint32_t>(1u, cfg_.hc_mult);
	const uint64_t total = static_cast<uint64_t>(n_rows) * hc * d;
	if (total == 0u)
		return 0;
	return launch(fn, static_cast<unsigned int>((total + 255u) / 256u), 1u, 256u, 0u, hidden,
	              rows, emb, n_rows, d, hc);
}
int HipBackend::apply_deepstack(uint32_t layer, uint32_t n_tokens) const
{
	const auto it = pending_deepstack_.find(layer);
	if (it == pending_deepstack_.end())
		return 0;
	if (it->second.n_tokens > n_tokens)
		return -EINVAL;
	return launch_hidden_rows(fn_add_rows_, hidden_buf_, it->second.rows, it->second.emb,
	                          it->second.n_rows);
}
/* 3D MRoPE rotation of n_tokens x n_heads vectors from the pending (t, h, w) coordinates. */
int HipBackend::launch_rope_mrope(void *vec, uint32_t n_tokens, uint32_t n_heads, uint32_t hd,
                                  uint32_t rdim, uint32_t neox, const void *inv_freq,
                                  float mscale) const
{
	const uint32_t total = n_tokens * n_heads * (rdim >> 1);
	if (total == 0u)
		return 0;
	return launch(fn_rope_mrope_, (total + 255u) / 256u, 1u, 256u, 0u, vec, mrope_pos_buf_,
	              mrope_axis_lut_buf_, n_tokens, n_heads, hd, rdim, inv_freq, mscale, neox);
}
void HipBackend::release_pending_deepstack(uint32_t layer)
{
	auto it = pending_deepstack_.find(layer);
	if (it == pending_deepstack_.end())
		return;
	(void)sync(); /* a layer of the previous chunk may still read these buffers */
	free_dev(it->second.rows);
	free_dev(it->second.emb);
	pending_deepstack_.erase(it);
}
/* Drops the transient per-chunk multimodal inputs (3D MRoPE coordinates, SWA bidir spans, DeepStack residuals). */
void HipBackend::clear_pending_multimodal()
{
	pending_mrope_tokens_ = 0u;
	pending_bidir_tokens_ = 0u;
	if (pending_deepstack_.empty())
		return;
	(void)sync();
	for (auto &kv : pending_deepstack_) {
		free_dev(kv.second.rows);
		free_dev(kv.second.emb);
	}
	pending_deepstack_.clear();
}
void HipBackend::free_multimodal_buffers()
{
	clear_pending_multimodal();
	free_dev(mrope_pos_buf_);
	free_dev(bidir_max_k_buf_);
	free_dev(mm_rows_buf_);
	free_dev(mm_emb_buf_);
	free_dev(batch_rope_positions_buf_);
	mrope_pos_cap_ = bidir_max_k_cap_ = mm_rows_cap_ = mm_emb_cap_ = 0u;
}

} /* namespace cinder::hip_internal */
