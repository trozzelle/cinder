/*
 * Cinder: backend/metal/metal_multimodal_embed.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "backend/common/backend.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

/* Row indices must be in range and unique (a duplicate would race in the scatter kernels). */
bool MetalBackend::rows_valid_unique(const uint32_t *rows, uint32_t n_rows, uint32_t n_tokens)
{
	std::vector<uint8_t> seen(n_tokens, 0u);
	for (uint32_t i = 0u; i < n_rows; i++) {
		if (rows[i] >= n_tokens || seen[rows[i]])
			return false;
		seen[rows[i]] = 1u;
	}
	return true;
}

int MetalBackend::inject_token_embeddings(uint32_t n_tokens, const uint32_t *row_indices,
                                          const float *embeddings, uint32_t n_rows)
{
	if (n_rows == 0u)
		return 0;
	if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u ||
	    scratch_tokens_ < n_tokens || hidden_buf_ == nil || pso_inject_rows_ == nil)
		return -EINVAL;
	if (!rows_valid_unique(row_indices, n_rows, n_tokens))
		return -EINVAL;
	int rc = 0;
	@autoreleasepool {
		id<MTLBuffer> rb = upload_transient_buf(row_indices, static_cast<size_t>(n_rows) *
		                                                             sizeof(uint32_t));
		id<MTLBuffer> eb = upload_transient_buf(
			embeddings, static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
		if (rb == nil || eb == nil) {
			rc = -ENOMEM;
		} else {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc =
				(cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil) {
				rc = -ENOMEM;
			} else {
				if (cfg_.has_altup())
					encode_altup_expand(enc, eb, n_rows, rb);
				else
					encode_rows_kernel(enc, pso_inject_rows_, n_tokens, rb, eb,
					                   n_rows);
				[enc endEncoding];
				commit_cb(cb);
			}
		}
		metal_internal::release_buf(rb);
		metal_internal::release_buf(eb);
	}
	return rc;
}

int MetalBackend::set_deepstack_embeddings(uint32_t layer, uint32_t n_tokens,
                                           const uint32_t *row_indices, const float *embeddings,
                                           uint32_t n_rows)
{
	auto it = pending_deepstack_.find(layer);
	if (it != pending_deepstack_.end()) {
		metal_internal::release_buf(it->second.rows);
		metal_internal::release_buf(it->second.emb);
		pending_deepstack_.erase(it);
	}
	if (n_rows == 0u)
		return 0;
	if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u || pso_add_rows_ == nil)
		return -EINVAL;
	if (!rows_valid_unique(row_indices, n_rows, n_tokens))
		return -EINVAL;
	PendingDeepStack e;
	e.rows = upload_transient_buf(row_indices, static_cast<size_t>(n_rows) * sizeof(uint32_t));
	e.emb = upload_transient_buf(embeddings,
	                             static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
	if (e.rows == nil || e.emb == nil) {
		metal_internal::release_buf(e.rows);
		metal_internal::release_buf(e.emb);
		return -ENOMEM;
	}
	e.n_rows = n_rows;
	pending_deepstack_[layer] = e;
	return 0;
}

int MetalBackend::set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens)
{
	metal_internal::release_buf(pending_mrope_buf_);
	pending_mrope_tokens_ = 0u;
	if (n_tokens == 0u)
		return 0;
	if (!pos_3d || !cfg_.has_mrope() || mrope_axis_lut_buf_ == nil || pso_rope_mrope_ == nil)
		return -EINVAL;
	pending_mrope_buf_ =
		upload_transient_buf(pos_3d, static_cast<size_t>(n_tokens) * 3u * sizeof(int32_t));
	if (pending_mrope_buf_ == nil)
		return -ENOMEM;
	pending_mrope_tokens_ = n_tokens;
	return 0;
}

int MetalBackend::set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens)
{
	metal_internal::release_buf(pending_bidir_buf_);
	pending_bidir_tokens_ = 0u;
	if (!max_k_pos || n_tokens == 0u)
		return 0;
	pending_bidir_buf_ =
		upload_transient_buf(max_k_pos, static_cast<size_t>(n_tokens) * sizeof(uint32_t));
	if (pending_bidir_buf_ == nil)
		return -ENOMEM;
	pending_bidir_tokens_ = n_tokens;
	return 0;
}

void MetalBackend::set_slot_mrope_delta(uint32_t slot_id, int32_t delta)
{
	if (slot_id < slot_mrope_delta_.size())
		slot_mrope_delta_[slot_id] = delta;
}

int32_t MetalBackend::slot_mrope_delta(uint32_t slot_id) const
{
	return slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
}

/* RoPE position of the token stored at KV index kv_pos: max(0, kv_pos + mrope_delta). KV storage stays linear. */
uint32_t MetalBackend::rope_position(uint32_t slot_id, uint32_t kv_pos) const
{
	const int64_t delta = slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
	return static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(kv_pos) + delta));
}

/* Transient per-chunk multimodal inputs never outlive the run_layer_range_slot() call that consumes them. */
void MetalBackend::clear_pending_multimodal()
{
	for (auto &kv : pending_deepstack_) {
		metal_internal::release_buf(kv.second.rows);
		metal_internal::release_buf(kv.second.emb);
	}
	pending_deepstack_.clear();
	metal_internal::release_buf(pending_mrope_buf_);
	pending_mrope_tokens_ = 0u;
	metal_internal::release_buf(pending_bidir_buf_);
	pending_bidir_tokens_ = 0u;
}

void MetalBackend::encode_rows_kernel(id<MTLComputeCommandEncoder> enc,
                                      id<MTLComputePipelineState> pso, uint32_t n_tokens,
                                      id<MTLBuffer> rows, id<MTLBuffer> emb, uint32_t n_rows) const
{
	InjectRowsParams ip{n_rows, cfg_.hc_mult, cfg_.d_model, n_tokens};
	[enc setComputePipelineState:pso];
	[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
	[enc setBuffer:rows offset:0 atIndex:1];
	[enc setBuffer:emb offset:0 atIndex:2];
	[enc setBytes:&ip length:sizeof(ip) atIndex:3];
	dispatch_1d(enc, pso, n_rows * cfg_.hc_mult * cfg_.d_model);
}

/* DeepStack residual of `layer`, added to the matching visual rows after the layer completes. */
void MetalBackend::encode_deepstack_for_layer(id<MTLComputeCommandEncoder> enc, uint32_t layer,
                                              uint32_t n_tokens) const
{
	if (pending_deepstack_.empty())
		return;
	auto it = pending_deepstack_.find(layer);
	if (it == pending_deepstack_.end())
		return;
	encode_rows_kernel(enc, pso_add_rows_, n_tokens, it->second.rows, it->second.emb,
	                   it->second.n_rows);
}

int MetalBackend::embed_tokens(const int32_t *token_ids, uint32_t n_tokens)
{
	return embed_tokens_impl(token_ids, nullptr, n_tokens);
}

int MetalBackend::embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
                                          uint32_t n_tokens)
{
	if (token_type_ids && !cfg_.is_bidirectional())
		return -ENOTSUP;
	return embed_tokens_impl(token_ids, token_type_ids, n_tokens);
}

/* Embedding lookup; a bidirectional encoder then adds position / token-type rows, scales, and applies the embedding LayerNorm. */
int MetalBackend::embed_tokens_impl(const int32_t *token_ids, const int32_t *token_type_ids,
                                    uint32_t n_tokens)
{
	if (!has_embed_ || !token_ids || n_tokens == 0u || !token_embd_.valid())
		return -EINVAL;

	for (uint32_t t = 0; t < n_tokens; t++) {
		int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
	}

	std::vector<int32_t> type_ids;
	if (cfg_.is_bidirectional()) {
		if (cfg_.has_mhc())
			return -EINVAL;
		if (position_embd_buf_ != nil &&
		    static_cast<uint64_t>(cfg_.encoder.pos_embd_offset) + n_tokens >
		            position_embd_rows_)
			return -EINVAL;
		if (token_type_embd_buf_ != nil) {
			type_ids.assign(n_tokens, 0);
			for (uint32_t t = 0; token_type_ids && t < n_tokens; t++) {
				if (token_type_ids[t] < 0 ||
				    static_cast<uint64_t>(token_type_ids[t]) >= token_type_rows_)
					return -EINVAL;
				type_ids[t] = token_type_ids[t];
			}
		}
	}

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
	const bool use_inline_bytes = (ids_bytes <= 4096u);
	if (!use_inline_bytes) {
		rc = sync();
		if (rc != 0)
			return rc;
	}

	@autoreleasepool {
		const bool has_pos = cfg_.is_bidirectional() && (position_embd_buf_ != nil);
		const bool has_type = cfg_.is_bidirectional() && (token_type_embd_buf_ != nil);
		if (!use_inline_bytes) {
			std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);
			if (has_type) {
				if (token_type_ids_buf_ == nil)
					return -ENOMEM;
				std::memcpy([token_type_ids_buf_ contents], type_ids.data(),
				            ids_bytes);
			}
		}

		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		id<MTLBuffer> embed_dst =
			(cfg_.has_mhc() || cfg_.has_altup()) ? x_norm_buf_ : hidden_buf_;

		rc = quant_reg_.encode_embed(
			enc, token_embd_, use_inline_bytes ? token_ids : nullptr,
			use_inline_bytes ? nil : token_ids_buf_, embed_dst, n_tokens, cfg_.d_model);
		if (rc != 0) {
			[enc endEncoding];
			return rc;
		}

		if (cfg_.is_bidirectional()) {
			if (has_pos || has_type || cfg_.encoder.embed_scale != 1.0f) {
				MetalPosTypeEmbedParams ep{};
				ep.n_tokens = n_tokens;
				ep.d_model = cfg_.d_model;
				ep.embed_scale = cfg_.encoder.embed_scale;
				ep.pos_offset = cfg_.encoder.pos_embd_offset;
				ep.has_pos = has_pos ? 1u : 0u;
				ep.has_type = has_type ? 1u : 0u;
				[enc setComputePipelineState:pso_pos_type_embed_];
				[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
				[enc setBuffer:(has_pos ? position_embd_buf_ : dummy_buf_)
					 offset:0
					atIndex:1];
				[enc setBuffer:(has_type ? token_type_embd_buf_ : dummy_buf_)
					 offset:0
					atIndex:2];
				if (!has_type) {
					[enc setBuffer:dummy_buf_ offset:0 atIndex:3];
				} else if (use_inline_bytes) {
					[enc setBytes:type_ids.data() length:ids_bytes atIndex:3];
				} else {
					[enc setBuffer:token_type_ids_buf_ offset:0 atIndex:3];
				}
				[enc setBytes:&ep length:sizeof(ep) atIndex:4];
				dispatch_1d(enc, pso_pos_type_embed_, n_tokens * cfg_.d_model);
			}
			if (token_embd_norm_w_ != nil) {
				encode_layernorm(enc, hidden_buf_, token_embd_norm_w_,
				                 token_embd_norm_b_, hidden_buf_, n_tokens,
				                 cfg_.d_model);
			}
		} else if (cfg_.embed_scale != 1.0f) {
			encode_vec_scale(enc, embed_dst, n_tokens * cfg_.d_model, cfg_.embed_scale);
		}

		if (cfg_.has_altup())
			encode_altup_expand(enc, x_norm_buf_, n_tokens, nil);

		if (cfg_.has_mhc()) {
			MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
			[enc setComputePipelineState:pso_mhc_broadcast_];
			[enc setBuffer:embed_dst offset:0 atIndex:0];
			[enc setBuffer:hidden_buf_ offset:0 atIndex:1];
			[enc setBytes:&bp length:sizeof(bp) atIndex:2];
			dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
		}

		[enc endEncoding];
		commit_cb(cb);
	}
	last_hidden_tokens_ = n_tokens;
	h_nextn_tokens_ = 0u;
	return 0;
}

int MetalBackend::final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only, float *logits_out)
{
	if (!has_head_ || !logits_out || n_tokens == 0u)
		return -EINVAL;
	if (!lm_head_.valid())
		return -ENOTSUP;
	if (!hc_head_.valid && output_norm_w_ == nil)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
		return -EINVAL;

	const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
	const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
	const uint64_t x_off64 = static_cast<uint64_t>(first_t) * cfg_.residual_dim();
	if (x_off64 > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	if (static_cast<uint64_t>(out_tokens) * cfg_.vocab_size >
	    std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const size_t logits_bytes =
		static_cast<size_t>(out_tokens) * cfg_.vocab_size * sizeof(float);

	int rc = ensure_logits_buf(logits_bytes);
	if (rc != 0)
		return rc;
	if (!active_lora_by_key_.empty()) {
		rc = ensure_lora_tmp_buf(out_tokens);
		if (rc != 0)
			return rc;
	}

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (hc_head_.valid) {
			encode_mhc_pre_mix(enc, hidden_buf_, static_cast<uint32_t>(x_off64),
			                   hc_head_, out_tokens, x_norm_buf_, nil);
		} else if (cfg_.is_glm5()) {
			encode_glm5_head_norm(enc, first_t, out_tokens, x_norm_buf_);
		} else if (cfg_.has_altup()) {
			encode_altup_unembed_norm(enc, first_t, out_tokens);
		} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
			encode_layernorm(enc, hidden_buf_, output_norm_w_, output_norm_b_,
			                 x_norm_buf_, out_tokens, cfg_.d_model,
			                 static_cast<size_t>(x_off64) * sizeof(float));
		} else {
			encode_rmsnorm(enc, hidden_buf_, static_cast<uint32_t>(x_off64),
			               output_norm_w_, x_norm_buf_, out_tokens, cfg_.d_model,
			               cfg_.rms_eps);
		}

		encode_matmul(enc, x_norm_buf_, out_tokens, lm_head_, nil, logits_buf_);
		if (cfg_.has_logit_scale())
			encode_vec_scale(enc, logits_buf_, out_tokens * cfg_.vocab_size,
			                 cfg_.logit_scale);
		if (cfg_.final_logit_softcap > 0.0f)
			encode_logit_softcap(enc, logits_buf_, out_tokens * cfg_.vocab_size,
			                     cfg_.final_logit_softcap);

		[enc endEncoding];
		rc = commit_and_wait(cb);
		if (rc == 0) {
			std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
			h_nextn_first_t_ = first_t;
			h_nextn_tokens_ = out_tokens;
		}
	}
	return rc;
}

int MetalBackend::final_norm_and_lm_head_topk(uint32_t n_tokens, bool last_token_only,
                                              uint32_t top_k, CompactLogitRow *out_rows)
{
	const int rc = head_screen_topk(n_tokens, last_token_only, top_k, out_rows);
	if (rc == 0 || rc == -ENOTSUP || rc == -EINVAL)
		return rc;
	CINDER_LOG_WARN("metal",
	                "HeadScreen top-k failed (%d); using the dense LM head from now on", rc);
	(void)sync();
	clear_head_screen_weights();
	clear_head_screen_scratch();
	return -ENOTSUP;
}

int MetalBackend::extract_last_hidden(uint32_t n_tokens, float *out_hidden)
{
	if (!has_head_ || !out_hidden || n_tokens == 0u)
		return -EINVAL;
	if (!hc_head_.valid && output_norm_w_ == nil && !cfg_.is_bidirectional())
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || hidden_buf_ == nil || x_norm_buf_ == nil)
		return -EINVAL;

	if (!hc_head_.valid && output_norm_w_ == nil) {
		/* BERT / XLM-R: the post-LayerNorm hidden state is the output. */
		int src = sync();
		if (src != 0)
			return src;
		std::memcpy(out_hidden, [hidden_buf_ contents],
		            static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float));
		h_nextn_tokens_ = 0u;
		return 0;
	}

	int rc = 0;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (hc_head_.valid) {
			encode_mhc_pre_mix(enc, hidden_buf_, 0u, hc_head_, n_tokens, x_norm_buf_,
			                   nil);
		} else if (cfg_.is_glm5()) {
			encode_glm5_head_norm(enc, 0u, n_tokens, x_norm_buf_);
		} else if (cfg_.has_altup()) {
			encode_altup_unembed_norm(enc, 0u, n_tokens);
		} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
			encode_layernorm(enc, hidden_buf_, output_norm_w_, output_norm_b_,
			                 x_norm_buf_, n_tokens, cfg_.d_model);
		} else {
			encode_rmsnorm(enc, hidden_buf_, 0u, output_norm_w_, x_norm_buf_, n_tokens,
			               cfg_.d_model, cfg_.rms_eps);
		}

		[enc endEncoding];
		rc = commit_and_wait(cb);
		if (rc == 0) {
			std::memcpy(out_hidden, [x_norm_buf_ contents],
			            static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float));
			/* x_norm_buf_ now holds this head output, so any recorded MTP boundary state is stale. */
			h_nextn_tokens_ = 0u;
		}
	}
	return rc;
}

} /* namespace cinder::metal_internal */
