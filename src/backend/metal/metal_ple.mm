/*
 * Cinder: backend/metal/metal_ple.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include "core/engine_options.h"

namespace cinder::metal_internal
{

int MetalBackend::compute_gemma4_ple_tokens_metal(const int32_t *token_ids, uint32_t n_tokens,
                                                  bool batched)
{
	if (!has_gemma4_ple_)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const uint32_t n_local = static_cast<uint32_t>(layers_.size());
	const uint64_t ple_vocab =
		(cfg_.gemma4_ple_vocab_size > 0u) ? cfg_.gemma4_ple_vocab_size : cfg_.vocab_size;
	const uint64_t total_ple_cols = static_cast<uint64_t>(cfg_.n_layers) * ple_d;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (batched && scope_disable_lookup_item(t))
			continue;
		const int32_t tid = token_ids[t];
		if (tid < 0 || static_cast<uint64_t>(tid) >= cfg_.vocab_size)
			return -EINVAL;
	}

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc != 0)
		return rc;
	if (gemma4_ple_inp_buf_ == nil || gemma4_ple_cur_buf_ == nil || gemma4_ple_gate_buf_ == nil)
		return -ENOMEM;
	if (gemma4_ple_model_proj_is_fused_ && n_local > 0u) {
		size_t needed_bytes = 0u;
		if (__builtin_mul_overflow(static_cast<size_t>(n_tokens),
		                           static_cast<size_t>(total_ple_cols), &needed_bytes) ||
		    __builtin_mul_overflow(needed_bytes, sizeof(float), &needed_bytes))
			return -EINVAL;
		if (needed_bytes > gemma4_ple_fused_out_cap_bytes_ ||
		    gemma4_ple_fused_out_buf_ == nil) {
			free_buf(gemma4_ple_fused_out_buf_);
			gemma4_ple_fused_out_cap_bytes_ = 0u;
			gemma4_ple_fused_out_buf_ = alloc_shared_buf(needed_bytes);
			if (gemma4_ple_fused_out_buf_ == nil)
				return -ENOMEM;
			gemma4_ple_fused_out_cap_bytes_ = needed_bytes;
		}
	}

	const float emb_scale = cfg_.embed_scale;
	const float tok_ple_scale = std::sqrt(static_cast<float>(ple_d));
	const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
	const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

	auto *inp_ptr = static_cast<float *>([gemma4_ple_inp_buf_ contents]);
	auto *cur_ptr = static_cast<float *>([gemma4_ple_cur_buf_ contents]);
	std::vector<float> tok_row;
	if (gemma4_ple_tok_ndims_ != 3u)
		tok_row.resize(static_cast<size_t>(total_ple_cols), 0.0f);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		float *erow = inp_ptr + static_cast<size_t>(t) * d;
		if (batched && scope_disable_lookup_item(t)) {
			std::memset(erow, 0, static_cast<size_t>(d) * sizeof(float));
			for (uint32_t i = 0u; i < n_local; i++) {
				float *dst = cur_ptr +
				             (static_cast<size_t>(i) * scratch_tokens_ + t) * ple_d;
				std::memset(dst, 0, static_cast<size_t>(ple_d) * sizeof(float));
			}
			continue;
		}
		const uint64_t tid = static_cast<uint64_t>(token_ids[t]);
		dequant_weight_row(gemma4_ple_emb_bundle_, tid, d, erow);
		for (uint32_t j = 0u; j < d; j++)
			erow[j] *= emb_scale;

		if (tid < ple_vocab) {
			if (gemma4_ple_tok_ndims_ == 3u) {
				TensorView tok_2d{};
				if (slice_weight_expert_2d(gemma4_ple_tok_view_,
				                           static_cast<uint32_t>(tid), 0u, 0u,
				                           tok_2d) != 0)
					return -EINVAL;
				const WeightBundle tok_b = weight_bundle_from_tensor_view(tok_2d);
				for (uint32_t i = 0u; i < n_local; i++) {
					const uint32_t gl = layer_start_ + i;
					float *dst = cur_ptr +
					             (static_cast<size_t>(i) * scratch_tokens_ +
					              t) * ple_d;
					dequant_weight_row(tok_b, gl, ple_d, dst);
					for (uint32_t j = 0u; j < ple_d; j++)
						dst[j] *= tok_ple_scale;
				}
			} else {
				dequant_weight_row(gemma4_ple_tok_bundle_, tid, total_ple_cols,
				                   tok_row.data());
				for (uint32_t i = 0u; i < n_local; i++) {
					const uint32_t gl = layer_start_ + i;
					const float *src =
						tok_row.data() + static_cast<size_t>(gl) * ple_d;
					float *dst = cur_ptr +
					             (static_cast<size_t>(i) * scratch_tokens_ +
					              t) * ple_d;
					for (uint32_t j = 0u; j < ple_d; j++)
						dst[j] = src[j] * tok_ple_scale;
				}
			}
		} else {
			for (uint32_t i = 0u; i < n_local; i++) {
				float *dst = cur_ptr +
				             (static_cast<size_t>(i) * scratch_tokens_ + t) * ple_d;
				std::memset(dst, 0, static_cast<size_t>(ple_d) * sizeof(float));
			}
		}
	}

	if (n_local > 0u) {
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (gemma4_ple_model_proj_is_fused_) {
				encode_matmul(enc, gemma4_ple_inp_buf_, n_tokens,
				              gemma4_ple_model_proj_fused_, nil,
				              gemma4_ple_fused_out_buf_);
			}
			for (uint32_t i = 0u; i < n_local; i++) {
				const NSUInteger layer_byte_off = static_cast<NSUInteger>(i) *
				                                  scratch_tokens_ * ple_d *
				                                  sizeof(float);
				if (gemma4_ple_model_proj_is_fused_) {
					const uint32_t gl = layer_start_ + i;
					for (uint32_t t = 0u; t < n_tokens; t++) {
						const NSUInteger src_off = static_cast<NSUInteger>(
							(static_cast<size_t>(t) * total_ple_cols +
						         static_cast<size_t>(gl) * ple_d) *
							sizeof(float));
						const NSUInteger dst_off = static_cast<NSUInteger>(
							static_cast<size_t>(t) * ple_d *
							sizeof(float));
						encode_copy_f32(enc, gemma4_ple_fused_out_buf_,
						                gemma4_ple_gate_buf_, ple_d,
						                src_off, dst_off);
					}
				} else {
					encode_matmul(enc, gemma4_ple_inp_buf_, n_tokens,
					              gemma4_ple_model_proj_layers_[i], nil,
					              gemma4_ple_gate_buf_);
				}
				encode_vec_scale(enc, gemma4_ple_gate_buf_, n_tokens * ple_d,
				                 inv_sqrt_d);
				encode_rmsnorm(enc, gemma4_ple_gate_buf_, 0u,
				               gemma4_ple_proj_norm_w_, gemma4_ple_gate_buf_,
				               n_tokens, ple_d, cfg_.rms_eps);
				encode_add_residual(enc, gemma4_ple_cur_buf_, gemma4_ple_gate_buf_,
				                    n_tokens * ple_d, layer_byte_off);
				encode_vec_scale(enc, gemma4_ple_cur_buf_, n_tokens * ple_d,
				                 inv_sqrt_2, layer_byte_off);
			}

			[enc endEncoding];
			commit_cb(cb);
		}
	}
	gemma4_ple_cur_tokens_ = n_tokens;
	return 0;
}

int MetalBackend::set_ple_tokens_slot(uint32_t slot_id, const int32_t *token_ids, uint32_t pos,
                                      uint32_t n_tokens)
{
	if (n_tokens == 0u)
		return 0;
	if (!token_ids)
		return -EINVAL;
	if (!cfg_.needs_ple_tokens() || experts_only_)
		return 0;
	if (cfg_.has_gemma4_ple()) {
		if (slot_id >= max_slots_ || max_seq_len_ == 0u || pos > max_seq_len_ ||
		    n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scope_disable_lookup_slot()) {
			gemma4_ple_cur_tokens_ = 0u;
			return 0;
		}
		return compute_gemma4_ple_tokens_metal(token_ids, n_tokens, false);
	}
	if (!has_any_ple_)
		return 0;
	if (slot_id >= max_slots_ || max_seq_len_ == 0u || pos > max_seq_len_ ||
	    n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (scope_disable_lookup_slot())
		return 0;
	if (n_tokens <= kMaxBatchSlots) {
		BatchItem stack_items[kMaxBatchSlots];
		for (uint32_t t = 0u; t < n_tokens; t++)
			stack_items[t] = BatchItem{slot_id, pos + t};
		return set_ple_tokens_batched(stack_items, token_ids, n_tokens);
	}
	std::vector<BatchItem> items(n_tokens);
	for (uint32_t t = 0u; t < n_tokens; t++)
		items[t] = BatchItem{slot_id, pos + t};
	return set_ple_tokens_batched(items.data(), token_ids, n_tokens);
}

int MetalBackend::set_ple_tokens_batched(const BatchItem *items, const int32_t *token_ids,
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
	int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
	                               /*require_unique_slots=*/false);
	if (vrc != 0)
		return vrc;
	if (cfg_.has_gemma4_ple()) {
		bool any_enabled = false;
		for (uint32_t t = 0u; t < n_items; t++) {
			if (!scope_disable_lookup_item(t)) {
				any_enabled = true;
				break;
			}
		}
		if (!any_enabled) {
			gemma4_ple_cur_tokens_ = 0u;
			return 0;
		}
		return compute_gemma4_ple_tokens_metal(token_ids, n_items, true);
	}
	if (!has_any_ple_)
		return 0;

	bool any_enabled = false;
	for (uint32_t t = 0u; t < n_items; t++) {
		if (!scope_disable_lookup_item(t)) {
			any_enabled = true;
			break;
		}
	}
	if (!any_enabled)
		return 0;

	const bool has_eos = (cfg_.ple_eos_token_id >= 0);
	const int32_t eos = has_eos ? cfg_.ple_eos_token_id : 0;
	if (ple_token_history_slots_.size() < max_slots_)
		ple_token_history_slots_.resize(max_slots_);

	int rc = ensure_scratch(n_items);
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc != 0)
		return rc;

	for (uint32_t t = 0u; t < n_items; t++) {
		if (scope_disable_lookup_item(t))
			continue;
		auto &hist = ple_token_history_slots_[items[t].slot_id];
		if (hist.size() <= items[t].pos)
			hist.resize(static_cast<size_t>(items[t].pos) + 1u, eos);
		hist[items[t].pos] = token_ids[t];
	}

	const size_t n_ple_layers = std::max<size_t>(1u, cfg_.ple_layers.size());
	const uint32_t n_heads = cfg_.ple_n_heads;
	const uint32_t hdim = cfg_.ple_head_dim;
	const uint32_t emb_dim = n_heads * hdim;
	const uint32_t ngram = cfg_.ple_ngram_size;
	const size_t total_floats = n_ple_layers * static_cast<size_t>(scratch_tokens_) * emb_dim;
	if (ple_emb_buf_ == nil || emb_dim == 0u || ngram < 2u)
		return 0;

	float *dst_all = static_cast<float *>([ple_emb_buf_ contents]);
	if (!ple_table_.valid()) {
		std::memset(dst_all, 0, total_floats * sizeof(float));
		return 0;
	}

	for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
		float *layer_dst =
			dst_all + pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
		for (uint32_t t = 0; t < n_items; t++) {
			if (scope_disable_lookup_item(t))
				continue;
			const auto &hist = ple_token_history_slots_[items[t].slot_id];
			const uint32_t p = items[t].pos;
			float *tok_dst = layer_dst + static_cast<size_t>(t) * emb_dim;
			rc = gather_ple_ngram_embeddings_table(
				cfg_, hist, p, 1u, pl_idx, ple_table_, ple_table_scale_, tok_dst);
			if (rc != 0)
				return rc;
		}
	}

	return 0;
}

int MetalBackend::load_gemma4_ple_weights(const ModelStore &store,
                                          const Gemma4PleWeightManifest &gp)
{
	const uint64_t ple_vocab =
		(cfg_.gemma4_ple_vocab_size > 0u) ? cfg_.gemma4_ple_vocab_size : cfg_.vocab_size;
	const uint64_t total_ple_cols = static_cast<uint64_t>(cfg_.n_layers) * cfg_.gemma4_ple_dim;
	int rc = store.materialize_bundle(*gp.host_embed, gemma4_ple_emb_scratch_,
	                                  gemma4_ple_emb_bundle_, nullptr);
	if (rc != 0)
		return rc;
	rc = validate_materialized_weight_bundle(gemma4_ple_emb_bundle_, cfg_.d_model,
	                                         cfg_.vocab_size);
	if (rc != 0)
		return rc;

	rc = store.materialize_bundle(*gp.token_embd, gemma4_ple_tok_scratch_,
	                              gemma4_ple_tok_bundle_, nullptr);
	if (rc != 0)
		return rc;
	gemma4_ple_tok_view_ = *gp.token_embd;
	gemma4_ple_tok_view_.bundle = gemma4_ple_tok_bundle_;
	gemma4_ple_tok_ndims_ = gp.token_embd->ndims;
	if (gemma4_ple_tok_ndims_ == 2u) {
		rc = validate_materialized_weight_bundle(gemma4_ple_tok_bundle_, total_ple_cols,
		                                         ple_vocab);
		if (rc != 0)
			return rc;
	} else if (!gemma4_ple_tok_bundle_.materialized || gemma4_ple_tok_bundle_.n_planes == 0u) {
		return -EINVAL;
	}

	rc = upload_f32_tensor(gp.proj_norm, cfg_.gemma4_ple_dim, gemma4_ple_proj_norm_w_);
	if (rc != 0)
		return rc;

	free_weight(gemma4_ple_model_proj_fused_);
	gemma4_ple_model_proj_is_fused_ = false;
	const uint32_t n_local = layer_end_ - layer_start_;
	gemma4_ple_model_proj_layers_.resize(n_local);
	if (n_local > 0u) {
		const TensorView &mp = *gp.model_proj;
		if (mp.ndims == 2u) {
			std::vector<uint32_t> slice_rows(n_local, cfg_.gemma4_ple_dim);
			std::vector<MetalWeight *> slice_outs(n_local);
			for (uint32_t i = 0u; i < n_local; i++)
				slice_outs[i] = &gemma4_ple_model_proj_layers_[i];
			SlicePlanStatus split_status = SlicePlanStatus::HardError;
			rc = upload_matrix_row_ranges(
				mp, slice_rows.data(), n_local, slice_outs.data(),
				static_cast<uint64_t>(layer_start_) * cfg_.gemma4_ple_dim,
				&split_status);
			if (rc == -ENOTSUP && split_status == SlicePlanStatus::Unsliceable) {
				if (mp.dims[0] != cfg_.d_model || mp.dims[1] != total_ple_cols)
					return -EINVAL;
				rc = upload_matrix_weight(mp, gemma4_ple_model_proj_fused_);
				if (rc != 0)
					return rc;
				gemma4_ple_model_proj_is_fused_ = true;
			} else if (rc != 0) {
				return rc;
			}
		} else if (mp.ndims == 3u) {
			if (mp.dims[0] == 0u || mp.dims[1] == 0u ||
			    mp.dims[0] > std::numeric_limits<uint32_t>::max() ||
			    mp.dims[1] > std::numeric_limits<uint32_t>::max() ||
			    mp.dims[2] < layer_end_)
				return -EINVAL;
			const uint32_t K = static_cast<uint32_t>(mp.dims[0]);
			const uint32_t R = static_cast<uint32_t>(mp.dims[1]);
			for (uint32_t i = 0u; i < n_local; i++) {
				const uint32_t gl = layer_start_ + i;
				WeightBundle raw_1exp{}, wb_2d{};
				rc = store.materialize_expert_slice(mp, gl, plane_scratch_,
				                                    raw_1exp, nullptr);
				if (rc == 0)
					rc = unwrap_expert_compute_bundle(raw_1exp, K, R, wb_2d);
				if (rc == 0)
					rc = upload_matrix_bundle(wb_2d, mp.type, K, R,
					                          gemma4_ple_model_proj_layers_[i]);
				if (rc != 0)
					return rc;
			}
		} else {
			return -EINVAL;
		}
	}

	has_gemma4_ple_ = true;
	return 0;
}

void MetalBackend::encode_ple_block_slice(id<MTLComputeCommandEncoder> enc,
                                          const MetalLayerWeights &lw, MetalLayerState &st,
                                          const SlotBatchSpec &spec, uint32_t n_tokens,
                                          uint32_t emb_tok_off, uint32_t hidden_tok_off,
                                          uint32_t batch_item_idx) const
{
	const size_t emb_dim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
	const size_t layer_byte_off =
		(static_cast<size_t>(lw.ple_layer_idx) * static_cast<size_t>(scratch_tokens_) +
	         static_cast<size_t>(emb_tok_off)) *
		emb_dim * sizeof(float);
	const NSUInteger hid_byte_off =
		static_cast<NSUInteger>(hidden_tok_off) * cfg_.residual_dim() * sizeof(float);

	encode_matmul(enc, ple_emb_buf_, n_tokens, lw.ple_key, nil, ple_key_buf_, layer_byte_off);
	encode_matmul(enc, ple_emb_buf_, n_tokens, lw.ple_value, nil, ple_val_buf_, layer_byte_off);

	/* Grouped RMSNorm + signed-sqrt sigmoid gate * ple_value -> ple_gated_buf_ */
	{
		PleGateValueParams gp{};
		gp.n_tokens = n_tokens;
		gp.hc_mult = cfg_.hc_mult;
		gp.d_model = cfg_.d_model;
		gp.n_groups = lw.ple_n_groups;
		gp.key_streams = lw.ple_key_streams;
		gp.has_k_norm = (lw.ple_key_norm_w != nil) ? 1u : 0u;
		gp.has_h_norm = (lw.ple_hidden_norm_w != nil) ? 1u : 0u;
		gp.k_norm_per_stream = lw.ple_k_norm_per_stream ? 1u : 0u;
		gp.h_norm_per_stream = lw.ple_h_norm_per_stream ? 1u : 0u;
		gp.eps = cfg_.rms_eps;

		[enc setComputePipelineState:pso_ple_gate_value_];
		[enc setBuffer:ple_key_buf_ offset:0 atIndex:0];
		[enc setBuffer:ple_val_buf_ offset:0 atIndex:1];
		[enc setBuffer:hidden_buf_ offset:hid_byte_off atIndex:2];
		[enc setBuffer:(lw.ple_key_norm_w != nil ? lw.ple_key_norm_w : dummy_buf_)
			 offset:0
			atIndex:3];
		[enc setBuffer:(lw.ple_hidden_norm_w != nil ? lw.ple_hidden_norm_w : dummy_buf_)
			 offset:0
			atIndex:4];
		[enc setBuffer:ple_gated_buf_ offset:0 atIndex:5];
		[enc setBytes:&gp length:sizeof(gp) atIndex:6];

		const uint32_t gdim = cfg_.d_model / lw.ple_n_groups;
		const NSUInteger tg = (gdim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(cfg_.hc_mult * lw.ple_n_groups, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	if (lw.ple_conv1d_w != nil && cfg_.ple_conv_kernel > 0u) {
		const uint32_t conv_ch = lw.ple_conv_streams * cfg_.d_model;
		id<MTLBuffer> conv_in = ple_gated_buf_;
		if (lw.ple_conv_streams == 1u && cfg_.hc_mult > 1u) {
			MhcBroadcastParams mp{n_tokens, cfg_.hc_mult, cfg_.d_model};
			[enc setComputePipelineState:pso_mhc_mean_collapse_];
			[enc setBuffer:ple_gated_buf_ offset:0 atIndex:0];
			[enc setBuffer:ple_val_buf_ offset:0 atIndex:1];
			[enc setBytes:&mp length:sizeof(mp) atIndex:2];
			dispatch_1d(enc, pso_mhc_mean_collapse_, n_tokens * cfg_.d_model);
			conv_in = ple_val_buf_;
		}
		if (lw.ple_conv_norm_w != nil) {
			if (lw.ple_c_norm_per_stream && lw.ple_conv_streams > 1u) {
				MhcRmsNormParams np{};
				np.n_tokens = n_tokens;
				np.hc_mult = cfg_.hc_mult;
				np.d_model = cfg_.d_model;
				np.eps = cfg_.rms_eps;
				np.x_elem_offset = 0u;
				[enc setComputePipelineState:pso_mhc_rmsnorm_];
				[enc setBuffer:conv_in offset:0 atIndex:0];
				[enc setBuffer:lw.ple_conv_norm_w offset:0 atIndex:1];
				[enc setBuffer:ple_key_buf_ offset:0 atIndex:2];
				[enc setBytes:&np length:sizeof(np) atIndex:3];
				const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
				[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u,
				                                      1u)
					threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
			} else {
				encode_rmsnorm(enc, conv_in, 0u, lw.ple_conv_norm_w, ple_key_buf_,
				               n_tokens * lw.ple_conv_streams, cfg_.d_model,
				               cfg_.rms_eps);
			}
			conv_in = ple_key_buf_;
		}

		auto dispatch_ple_conv = [&](NSUInteger io_off, uint32_t sid, uint32_t nt,
		                             bool rec_hist) {
			const NSUInteger st_off = static_cast<NSUInteger>(sid) * st.ple_conv_bytes;
			PleConvParams cp{};
			cp.n_tokens = nt;
			cp.channels = conv_ch;
			cp.conv_k = cfg_.ple_conv_kernel;
			cp.dilation = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
			cp.record_history = rec_hist ? 1u : 0u;
			cp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
			cp.hist_slot_offset = rec_hist ? st.hist_ple_cursor : 0u;

			[enc setComputePipelineState:pso_ple_conv1d_];
			[enc setBuffer:conv_in offset:io_off atIndex:0];
			[enc setBuffer:lw.ple_conv1d_w offset:0 atIndex:1];
			[enc setBuffer:(st.ple_conv_state != nil ? st.ple_conv_state : dummy_buf_)
				 offset:(st.ple_conv_state != nil ? st_off : 0u)
				atIndex:2];
			[enc setBuffer:ple_conv_out_buf_ offset:io_off atIndex:3];
			[enc setBytes:&cp length:sizeof(cp) atIndex:4];
			[enc setBuffer:(rec_hist ? st.hist_ple_conv : dummy_buf_)
				 offset:0
				atIndex:5];
			dispatch_1d(enc, pso_ple_conv1d_, conv_ch);
		};

		if (spec.is_batched()) {
			if (n_tokens == 1u) {
				dispatch_ple_conv(0u, spec.batch_slot_ids[batch_item_idx], 1u,
				                  false);
			} else {
				for (uint32_t i = 0u; i < n_tokens; i++) {
					const NSUInteger io_off = static_cast<NSUInteger>(i) *
					                          conv_ch * sizeof(float);
					dispatch_ple_conv(io_off, spec.batch_slot_ids[i], 1u,
					                  false);
				}
			}
		} else {
			const bool rec_hist = (spec.slot_id == 0u && rec_history_enabled_ &&
			                       st.hist_ple_conv != nil);
			dispatch_ple_conv(0u, spec.slot_id, n_tokens, rec_hist);
			if (rec_hist)
				st.hist_ple_cursor += n_tokens;
		}

		PleAddParams ap{n_tokens, cfg_.hc_mult, cfg_.d_model, lw.ple_conv_streams};
		[enc setComputePipelineState:pso_ple_add_res_];
		[enc setBuffer:hidden_buf_ offset:hid_byte_off atIndex:0];
		[enc setBuffer:ple_gated_buf_ offset:0 atIndex:1];
		[enc setBuffer:ple_conv_out_buf_ offset:0 atIndex:2];
		[enc setBytes:&ap length:sizeof(ap) atIndex:3];
		dispatch_1d(enc, pso_ple_add_res_, n_tokens * cfg_.residual_dim());
	} else {
		const uint32_t count = n_tokens * cfg_.residual_dim();
		ElemParams ep{count};
		[enc setComputePipelineState:pso_add_res_];
		[enc setBuffer:hidden_buf_ offset:hid_byte_off atIndex:0];
		[enc setBuffer:ple_gated_buf_ offset:0 atIndex:1];
		[enc setBytes:&ep length:sizeof(ep) atIndex:2];
		dispatch_1d(enc, pso_add_res_, count);
	}
}

void MetalBackend::encode_ple_block_impl(id<MTLComputeCommandEncoder> enc,
                                         const MetalLayerWeights &lw, MetalLayerState &st,
                                         const SlotBatchSpec &spec) const
{
	if (!spec.is_batched()) {
		if (scope_disable_lookup_slot())
			return;
		encode_ple_block_slice(enc, lw, st, spec, spec.n_tokens, 0u, 0u, 0u);
		return;
	}
	bool any_disabled = false;
	bool any_enabled = false;
	for (uint32_t i = 0u; i < spec.n_tokens; i++) {
		if (scope_disable_lookup_item(i))
			any_disabled = true;
		else
			any_enabled = true;
	}
	if (!any_enabled)
		return;
	if (!any_disabled) {
		encode_ple_block_slice(enc, lw, st, spec, spec.n_tokens, 0u, 0u, 0u);
		return;
	}
	for (uint32_t i = 0u; i < spec.n_tokens; i++) {
		if (!scope_disable_lookup_item(i))
			encode_ple_block_slice(enc, lw, st, spec, 1u, i, i, i);
	}
}

void MetalBackend::capture_ple_history(uint32_t slot_id, uint32_t seq_len,
                                       std::vector<int32_t> &out) const
{
	if (slot_id < ple_token_history_slots_.size() &&
	    seq_len <= ple_token_history_slots_[slot_id].size()) {
		const auto &hist = ple_token_history_slots_[slot_id];
		out.assign(hist.begin(), hist.begin() + seq_len);
	}
}

void MetalBackend::restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
                                       const std::vector<int32_t> &tokens)
{
	if (slot_id >= ple_token_history_slots_.size())
		return;
	auto &hist = ple_token_history_slots_[slot_id];
	size_t n = std::min<size_t>(copy_seq, tokens.size());
	if (n <= hist.size())
		std::memcpy(hist.data(), tokens.data(), n * sizeof(int32_t));
}

} /* namespace cinder::metal_internal */
