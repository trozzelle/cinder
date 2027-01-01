/*
 * Cinder: backend/hip/hip_gemma_ple.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include "core/engine_options.h"

namespace cinder::hip_internal
{

int HipBackend::set_ple_tokens_slot(uint32_t slot_id, const int32_t *token_ids, uint32_t pos,
                                    uint32_t n_tokens)
{
	if (n_tokens == 0u)
		return 0;
	if (!token_ids)
		return -EINVAL;
	if (!cfg_.needs_ple_tokens() || experts_only_)
		return 0;
	if (cfg_.has_gemma4_ple()) {
		if (max_slots_ == 0u || slot_id >= max_slots() || pos > max_seq_len_ ||
		    n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scope_disable_lookup_slot()) {
			gemma4_ple_tokens_ = 0u;
			return 0;
		}
		return compute_and_upload_gemma4_ple(token_ids, n_tokens, false);
	}
	if (!has_any_ple_)
		return 0;
	if (max_slots_ == 0u || slot_id >= max_slots() || pos > max_seq_len_ ||
	    n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (scope_disable_lookup_slot())
		return 0;
	if (n_tokens <= kMaxBatchSlots) {
		BatchItem items[kMaxBatchSlots];
		for (uint32_t t = 0u; t < n_tokens; t++)
			items[t] = BatchItem{slot_id, pos + t};
		return set_ple_tokens_batched(items, token_ids, n_tokens);
	}
	std::vector<BatchItem> items(n_tokens);
	for (uint32_t t = 0u; t < n_tokens; t++)
		items[t] = BatchItem{slot_id, pos + t};
	return set_ple_tokens_batched(items.data(), token_ids, n_tokens);
}
int HipBackend::set_ple_tokens_batched(const BatchItem *items, const int32_t *token_ids,
                                       uint32_t n_items)
{
	if (n_items == 0u)
		return 0;
	if (!items || !token_ids)
		return -EINVAL;
	if (!cfg_.needs_ple_tokens() || experts_only_)
		return 0;
	if (max_slots_ == 0u || max_seq_len_ == 0u)
		return -EINVAL;
	int vrc = validate_batch_items(items, n_items, max_slots_, max_seq_len_, false);
	if (vrc != 0)
		return vrc;
	if (cfg_.has_gemma4_ple()) {
		if (scope_gemma4_ple_all_disabled(n_items, true)) {
			gemma4_ple_tokens_ = 0u;
			return 0;
		}
		return compute_and_upload_gemma4_ple(token_ids, n_items, true);
	}
	if (!has_any_ple_)
		return 0;
	if (scope_disable_lookup_slot())
		return 0;
	bool any_lookup = false;
	for (uint32_t t = 0u; t < n_items; t++) {
		if (!scope_disable_lookup_item(t)) {
			any_lookup = true;
			break;
		}
	}
	if (!any_lookup)
		return 0;

	int rc = ensure_scratch(n_items);
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc != 0)
		return rc;

	const bool has_eos = (cfg_.ple_eos_token_id >= 0);
	const int32_t eos = has_eos ? cfg_.ple_eos_token_id : 0;
	if (ple_token_history_slots_.size() < max_slots_)
		ple_token_history_slots_.resize(max_slots_,
		                                std::vector<int32_t>(max_seq_len_, eos));

	for (uint32_t t = 0u; t < n_items; t++) {
		if (scope_disable_lookup_item(t))
			continue;
		const uint32_t sid = items[t].slot_id;
		const uint32_t p = items[t].pos;
		if (ple_token_history_slots_[sid].size() <= p)
			ple_token_history_slots_[sid].resize(static_cast<size_t>(p) + 1u, eos);
		ple_token_history_slots_[sid][p] = token_ids[t];
	}

	const size_t n_ple_layers = std::max<size_t>(1u, cfg_.ple_layers.size());
	const uint32_t n_heads = cfg_.ple_n_heads;
	const uint32_t hdim = cfg_.ple_head_dim;
	const uint32_t emb_dim = n_heads * hdim;
	const uint32_t ngram = cfg_.ple_ngram_size;
	if (!ple_emb_buf_ || emb_dim == 0u || ngram < 2u)
		return 0;

	const size_t total_floats = n_ple_layers * static_cast<size_t>(scratch_tokens_) * emb_dim;
	host_ple_emb_.assign(total_floats, 0.0f);

	if (ple_table_.valid()) {
		for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
			float *layer_dst = host_ple_emb_.data() +
			                   pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
			for (uint32_t t = 0u; t < n_items; t++) {
				if (scope_disable_lookup_item(t))
					continue;
				rc = gather_ple_ngram_embeddings_table(
					cfg_, ple_token_history_slots_[items[t].slot_id],
					items[t].pos, 1u, pl_idx, ple_table_, ple_table_scale_,
					layer_dst + static_cast<size_t>(t) * emb_dim);
				if (rc != 0)
					return rc;
			}
		}
	}

	/* Upload only active rows per PLE layer (usually 1 layer * n_items * 10 KB) */
	for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
		const size_t off_floats = pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
		const size_t copy_bytes = static_cast<size_t>(n_items) * emb_dim * sizeof(float);
		rc = memcpy_async(ptr_add_bytes(ple_emb_buf_, off_floats * sizeof(float)),
		                  host_ple_emb_.data() + off_floats, copy_bytes,
		                  kHipMemcpyHostToDevice);
		if (rc != 0) {
			if (pl_idx > 0u)
				(void)sync();
			return rc;
		}
	}
	return sync();
}
const TensorView *HipBackend::materialize_view_host(const ModelStore &store,
                                                    const TensorView *tv) const
{
	if (!tv)
		return nullptr;
	auto it = gemma4_ple_view_cache_.find(tv);
	if (it != gemma4_ple_view_cache_.end())
		return it->second;

	std::vector<std::vector<uint8_t>> plane_scratch;
	WeightBundle wb{};
	if (store.materialize_bundle(*tv, plane_scratch, wb, nullptr) != 0)
		return nullptr;

	TensorView mv = *tv;
	mv.bundle = wb;
	for (auto &buf : plane_scratch) {
		if (buf.empty())
			continue;
		const uint8_t *old_base = buf.data();
		const size_t old_size = buf.size();
		gemma4_ple_owned_blobs_.push_back(std::move(buf));
		const uint8_t *new_base = gemma4_ple_owned_blobs_.back().data();
		for (uint32_t p = 0u; p < mv.bundle.n_planes; p++) {
			const uint8_t *pd = mv.bundle.planes[p].data;
			if (pd >= old_base && pd <= old_base + old_size) {
				const size_t off = static_cast<size_t>(pd - old_base);
				mv.bundle.planes[p].data = new_base + off;
			}
		}
	}
	if (mv.bundle.n_planes > 0u)
		mv.data = mv.bundle.planes[0].data;
	gemma4_ple_owned_views_.push_back(std::move(mv));
	const TensorView *res = &gemma4_ple_owned_views_.back();
	gemma4_ple_view_cache_[tv] = res;
	return res;
}
int HipBackend::compute_and_upload_gemma4_ple(const int32_t *token_ids, uint32_t n_tokens,
                                              bool batched)
{
	if (!has_gemma4_ple_ || experts_only_)
		return -EINVAL;
	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;
	if (!gemma4_ple_buf_)
		return -EINVAL;
	if (gemma4_ple_pending_) {
		rc = sync();
		if (rc != 0)
			return rc;
	}

	const uint32_t d = cfg_.d_model;
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const uint32_t n_local = static_cast<uint32_t>(layers_.size());
	const uint64_t ple_vocab =
		(cfg_.gemma4_ple_vocab_size > 0u) ? cfg_.gemma4_ple_vocab_size : cfg_.vocab_size;
	const uint64_t total_ple_cols = static_cast<uint64_t>(cfg_.n_layers) * ple_d;
	const float emb_scale = cfg_.embed_scale;
	const float tok_ple_scale = std::sqrt(static_cast<float>(ple_d));
	const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
	const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

	const bool is_3d_tok = (gemma4_ple_tok_embd_.ndims == 3u);
	WeightBundle emb_b = weight_bundle_from_tensor_view(gemma4_ple_host_embed_);
	WeightBundle pt_b =
		is_3d_tok ? WeightBundle{} : weight_bundle_from_tensor_view(gemma4_ple_tok_embd_);

	std::vector<float> inp_emb(static_cast<size_t>(n_tokens) * d, 0.0f);
	std::vector<float> tok_row(is_3d_tok ? 0u : static_cast<size_t>(total_ple_cols), 0.0f);
	host_gemma4_ple_.assign(static_cast<size_t>(n_tokens) * n_local * ple_d, 0.0f);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (batched ? scope_disable_lookup_item(t) : scope_disable_lookup_slot())
			continue;
		const int32_t tid = token_ids[t];
		if (tid < 0 || static_cast<uint64_t>(tid) >= cfg_.vocab_size)
			return -EINVAL;
		float *erow = inp_emb.data() + static_cast<size_t>(t) * d;
		dequant_weight_row(emb_b, static_cast<uint64_t>(tid), d, erow);
		for (uint32_t j = 0u; j < d; j++)
			erow[j] *= emb_scale;

		if (static_cast<uint64_t>(tid) < ple_vocab) {
			if (is_3d_tok) {
				TensorView tok_2d{};
				if (slice_weight_expert_2d(gemma4_ple_tok_embd_,
				                           static_cast<uint32_t>(tid), 0u, 0u,
				                           tok_2d) != 0)
					return -EINVAL;
				const WeightBundle tok_b = weight_bundle_from_tensor_view(tok_2d);
				for (uint32_t i = 0u; i < n_local; i++) {
					const uint32_t gl = layer_start_ + i;
					float *dst = host_gemma4_ple_.data() +
					             (static_cast<size_t>(t) * n_local + i) * ple_d;
					dequant_weight_row(tok_b, gl, ple_d, dst);
					for (uint32_t j = 0u; j < ple_d; j++)
						dst[j] *= tok_ple_scale;
				}
			} else {
				dequant_weight_row(pt_b, static_cast<uint64_t>(tid), total_ple_cols,
				                   tok_row.data());
				for (uint32_t i = 0u; i < n_local; i++) {
					const uint32_t gl = layer_start_ + i;
					const float *src =
						tok_row.data() + static_cast<size_t>(gl) * ple_d;
					float *dst = host_gemma4_ple_.data() +
					             (static_cast<size_t>(t) * n_local + i) * ple_d;
					for (uint32_t j = 0u; j < ple_d; j++)
						dst[j] = src[j] * tok_ple_scale;
				}
			}
		}
	}

	if (!gemma4_ple_model_proj_is_fused_ && gemma4_ple_model_proj_layers_.size() != n_local)
		return -EINVAL;
	const bool has_norm_w = (gemma4_ple_proj_norm_w_.size() == ple_d);
	std::vector<float> pr(ple_d);
	const WeightBundle fused_proj_b =
		gemma4_ple_model_proj_is_fused_
			? weight_bundle_from_tensor_view(gemma4_ple_model_proj_fused_)
			: WeightBundle{};
	for (uint32_t i = 0u; i < n_local; i++) {
		const WeightBundle proj_b =
			gemma4_ple_model_proj_is_fused_
				? fused_proj_b
				: weight_bundle_from_tensor_view(gemma4_ple_model_proj_layers_[i]);
		const uint64_t row_base = gemma4_ple_model_proj_is_fused_
		                                  ? static_cast<uint64_t>(layer_start_ + i) * ple_d
		                                  : 0ull;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (batched ? scope_disable_lookup_item(t) : scope_disable_lookup_slot())
				continue;
			const float *erow = inp_emb.data() + static_cast<size_t>(t) * d;
			float ss = 0.0f;
			for (uint32_t r = 0u; r < ple_d; r++) {
				const float v =
					dot_weight_row(proj_b, row_base + static_cast<uint64_t>(r),
				                       erow, d) *
					inv_sqrt_d;
				pr[r] = v;
				ss += v * v;
			}
			const float inv =
				1.0f / std::sqrt(ss / static_cast<float>(ple_d) + cfg_.rms_eps);
			float *dst = host_gemma4_ple_.data() +
			             (static_cast<size_t>(t) * n_local + i) * ple_d;
			for (uint32_t j = 0u; j < ple_d; j++) {
				const float w = has_norm_w ? gemma4_ple_proj_norm_w_[j] : 1.0f;
				dst[j] = (dst[j] + pr[j] * inv * w) * inv_sqrt_2;
			}
		}
	}

	const size_t copy_bytes = host_gemma4_ple_.size() * sizeof(float);
	if (copy_bytes > 0u) {
		rc = memcpy_async(gemma4_ple_buf_, host_gemma4_ple_.data(), copy_bytes,
		                  kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		gemma4_ple_pending_ = true;
	}
	gemma4_ple_tokens_ = n_tokens;
	return 0;
}
bool HipBackend::scope_gemma4_ple_all_disabled(uint32_t n_tokens, bool batched) const
{
	if (!batched)
		return scope_disable_lookup_slot();
	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (!scope_disable_lookup_item(t))
			return false;
	}
	return true;
}
int HipBackend::run_gemma4_ple_layer(uint32_t local_idx, const HipLayerWeights &lw,
                                     uint32_t n_tokens, bool batched) const
{
	if (!lw.has_gemma4_ple || n_tokens == 0u ||
	    scope_gemma4_ple_all_disabled(n_tokens, batched))
		return 0;
	if (!gemma4_ple_buf_ || !gemma4_ple_gate_buf_ || gemma4_ple_tokens_ != n_tokens)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const uint32_t n_local = static_cast<uint32_t>(layers_.size());
	bool has_disabled_item = false;
	if (batched) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (scope_disable_lookup_item(t)) {
				has_disabled_item = true;
				break;
			}
		}
	}
	if (!has_disabled_item) {
		int rc = launch_matmul(hidden_buf_, n_tokens, lw.gemma4_ple_inp_gate, nullptr,
		                       gemma4_ple_gate_buf_);
		if (rc != 0)
			return rc;
		const uint64_t total = static_cast<uint64_t>(n_tokens) * ple_d;
		rc = launch(fn_gelu_tanh_mul_, static_cast<uint32_t>((total + 255ull) / 256ull), 1u,
		            256u, 0u, gemma4_ple_gate_buf_, gemma4_ple_buf_, n_tokens, ple_d,
		            n_local, local_idx);
		if (rc != 0)
			return rc;
		rc = launch_matmul(gemma4_ple_gate_buf_, n_tokens, lw.gemma4_ple_proj, nullptr,
		                   proj_buf_);
		if (rc != 0)
			return rc;
		rc = launch_rmsnorm(proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, n_tokens,
		                    d, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		return launch_add_residual(hidden_buf_, proj_buf_, n_tokens * d);
	}
	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (scope_disable_lookup_item(t))
			continue;
		void *h_row =
			ptr_add_bytes(hidden_buf_, static_cast<size_t>(t) * d * sizeof(float));
		void *ple_row = ptr_add_bytes(gemma4_ple_buf_, static_cast<size_t>(t) * n_local *
		                                                       ple_d * sizeof(float));
		int rc = launch_matmul(h_row, 1u, lw.gemma4_ple_inp_gate, nullptr,
		                       gemma4_ple_gate_buf_);
		if (rc != 0)
			return rc;
		rc = launch(fn_gelu_tanh_mul_, static_cast<uint32_t>((ple_d + 255u) / 256u), 1u,
		            256u, 0u, gemma4_ple_gate_buf_, ple_row, 1u, ple_d, n_local, local_idx);
		if (rc != 0)
			return rc;
		rc = launch_matmul(gemma4_ple_gate_buf_, 1u, lw.gemma4_ple_proj, nullptr,
		                   proj_buf_);
		if (rc != 0)
			return rc;
		rc = launch_rmsnorm(proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, 1u, d,
		                    cfg_.rms_eps);
		if (rc != 0)
			return rc;
		rc = launch_add_residual(h_row, proj_buf_, d);
		if (rc != 0)
			return rc;
	}
	return 0;
}
int HipBackend::run_ple_block_range(const HipLayerWeights &lw, HipLayerState &st, void *ple_in,
                                    void *hidden_ptr, uint32_t n_tokens, uint32_t slot_id,
                                    const uint32_t *batch_slot_ids) const
{
	int rc = launch_matmul(ple_in, n_tokens, lw.ple_key, nullptr, ple_key_buf_);
	if (rc != 0)
		return rc;
	rc = launch_matmul(ple_in, n_tokens, lw.ple_value, nullptr, ple_val_buf_);
	if (rc != 0)
		return rc;

	/* Grouped RMSNorm + signed-sqrt sigmoid gate */
	{
		const uint32_t ng = 1u;
		const uint32_t gdim = cfg_.d_model / ng;
		const unsigned int block = (gdim <= 128u) ? 128u : 256u;
		rc = launch(fn_ple_gate_value_, cfg_.hc_mult * ng, n_tokens, block, 0u,
		            ple_key_buf_, ple_val_buf_, hidden_ptr,
		            lw.ple_key_norm_w ? lw.ple_key_norm_w : dummy_buf_,
		            lw.ple_hidden_norm_w ? lw.ple_hidden_norm_w : dummy_buf_,
		            ple_gated_buf_, n_tokens, cfg_.hc_mult, cfg_.d_model, ng,
		            lw.ple_key_streams, lw.ple_key_norm_w ? 1u : 0u,
		            lw.ple_hidden_norm_w ? 1u : 0u, lw.ple_k_norm_per_stream ? 1u : 0u,
		            lw.ple_h_norm_per_stream ? 1u : 0u, cfg_.rms_eps);
		if (rc != 0)
			return rc;
	}

	if (lw.ple_conv1d_w && cfg_.ple_conv_kernel > 0u) {
		void *conv_in = ple_gated_buf_;
		const uint32_t conv_ch = lw.ple_conv_streams * cfg_.d_model;
		if (lw.ple_conv_streams == 1u && cfg_.hc_mult > 1u) {
			rc = launch_mhc_mean_collapse(ple_gated_buf_, ple_val_buf_, n_tokens);
			if (rc != 0)
				return rc;
			conv_in = ple_val_buf_;
		}
		if (lw.ple_conv_norm_w) {
			if (lw.ple_c_norm_per_stream && lw.ple_conv_streams > 1u &&
			    cfg_.has_mhc()) {
				rc = launch_mhc_rmsnorm(conv_in, 0u, lw.ple_conv_norm_w,
				                        ple_key_buf_, n_tokens);
			} else {
				rc = launch_rmsnorm(conv_in, 0u, lw.ple_conv_norm_w, ple_key_buf_,
				                    n_tokens * lw.ple_conv_streams, cfg_.d_model,
				                    cfg_.rms_eps);
			}
			if (rc != 0)
				return rc;
			conv_in = ple_key_buf_;
		}

		const uint32_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
		if (batch_slot_ids) {
			for (uint32_t i = 0u; i < n_tokens; i++) {
				const size_t tok_bytes =
					static_cast<size_t>(i) * conv_ch * sizeof(float);
				void *cs = slot_ptr(st.ple_conv_state, batch_slot_ids[i],
				                    st.ple_conv_bytes);
				rc = launch(fn_ple_conv1d_, (conv_ch + 255u) / 256u, 1u, 256u, 0u,
				            ptr_add_bytes(conv_in, tok_bytes), lw.ple_conv1d_w,
				            cs ? cs : dummy_buf_,
				            ptr_add_bytes(ple_conv_out_buf_, tok_bytes), dummy_buf_,
				            1u, conv_ch, cfg_.ple_conv_kernel, dil, 0u, 0u, 0u);
				if (rc != 0)
					return rc;
			}
		} else {
			void *cs = slot_ptr(st.ple_conv_state, slot_id, st.ple_conv_bytes);
			const uint32_t rec_h =
				(slot_id == 0u && rec_history_enabled_ && st.hist_ple_conv) ? 1u
											    : 0u;
			rc = launch(fn_ple_conv1d_, (conv_ch + 255u) / 256u, 1u, 256u, 0u, conv_in,
			            lw.ple_conv1d_w, cs ? cs : dummy_buf_, ple_conv_out_buf_,
			            st.hist_ple_conv ? st.hist_ple_conv : dummy_buf_, n_tokens,
			            conv_ch, cfg_.ple_conv_kernel, dil, rec_h,
			            rec_history_max_slots_, st.hist_ple_cursor);
			if (rc != 0)
				return rc;
			if (rec_h != 0u)
				st.hist_ple_cursor += n_tokens;
		}

		const uint32_t total = n_tokens * cfg_.hc_mult * cfg_.d_model;
		return launch(fn_ple_add_res_, (total + 255u) / 256u, 1u, 256u, 0u, hidden_ptr,
		              ple_gated_buf_, ple_conv_out_buf_, n_tokens, cfg_.hc_mult,
		              cfg_.d_model, lw.ple_conv_streams);
	}

	return launch_add_residual(hidden_ptr, ple_gated_buf_, n_tokens * cfg_.residual_dim());
}
int HipBackend::run_ple_block_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
                                   uint32_t slot_id, const uint32_t *batch_slot_ids) const
{
	if (!lw.has_ple || !ple_emb_buf_)
		return 0;
	if (scope_disable_lookup_slot())
		return 0;

	const size_t emb_dim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
	void *ple_in = ptr_add_bytes(ple_emb_buf_, static_cast<size_t>(lw.ple_layer_idx) *
	                                                   static_cast<size_t>(scratch_tokens_) *
	                                                   emb_dim * sizeof(float));

	if (batch_slot_ids) {
		uint32_t n_enabled = 0u;
		for (uint32_t i = 0u; i < n_tokens; i++) {
			if (!scope_disable_lookup_item(i))
				n_enabled++;
		}
		if (n_enabled == 0u)
			return 0;
		if (n_enabled < n_tokens) {
			const size_t res_dim = cfg_.residual_dim();
			for (uint32_t i = 0u; i < n_tokens; i++) {
				if (scope_disable_lookup_item(i))
					continue;
				void *ple_i = ptr_add_bytes(
					ple_in, static_cast<size_t>(i) * emb_dim * sizeof(float));
				void *hid_i =
					ptr_add_bytes(hidden_buf_, static_cast<size_t>(i) *
				                                           res_dim * sizeof(float));
				int rc = run_ple_block_range(lw, st, ple_i, hid_i, 1u,
				                             batch_slot_ids[i], &batch_slot_ids[i]);
				if (rc != 0)
					return rc;
			}
			return 0;
		}
	}

	return run_ple_block_range(lw, st, ple_in, hidden_buf_, n_tokens, slot_id, batch_slot_ids);
}
void HipBackend::capture_ple_history(uint32_t slot_id, uint32_t seq_len,
                                     std::vector<int32_t> &out) const
{
	if (slot_id < ple_token_history_slots_.size() &&
	    seq_len <= ple_token_history_slots_[slot_id].size()) {
		const auto &hist = ple_token_history_slots_[slot_id];
		out.assign(hist.begin(), hist.begin() + seq_len);
	}
}
void HipBackend::restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
                                     const std::vector<int32_t> &tokens)
{
	if (slot_id >= ple_token_history_slots_.size())
		return;
	auto &hist = ple_token_history_slots_[slot_id];
	size_t n = std::min<size_t>(copy_seq, tokens.size());
	if (n <= hist.size())
		std::memcpy(hist.data(), tokens.data(), n * sizeof(int32_t));
}

} /* namespace cinder::hip_internal */
