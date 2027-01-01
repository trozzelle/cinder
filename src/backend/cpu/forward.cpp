/*
 * Cinder: backend/cpu/forward.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/model_config.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::run_layer_range_slot(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
                                        uint32_t pos, uint32_t n_tokens)
{
	/* Transient multimodal inputs only apply to this chunk. */
	struct PendingGuard {
		CpuRefBackend *self;
		~PendingGuard()
		{
			self->pending_mrope_pos_.clear();
			self->pending_bidir_max_k_.clear();
			self->pending_deepstack_.clear();
		}
	} pending_guard{this};
	if (!pending_mrope_pos_.empty() &&
	    pending_mrope_pos_.size() != static_cast<size_t>(n_tokens) * 3u)
		return -EINVAL;
	if (!pending_bidir_max_k_.empty() && pending_bidir_max_k_.size() != n_tokens)
		return -EINVAL;
	if (experts_only_ || slot_id >= slot_states_.size())
		return -EINVAL;
	if (layer_start < layer_start_ || layer_end > layer_end_ || layer_start > layer_end ||
	    n_tokens == 0u)
		return -EINVAL;
	if (slot_states_[slot_id].size() != layers_.size())
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
		return -EINVAL;

	if (cfg_.is_bidirectional()) {
		if (pos != 0u)
			return -EINVAL;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			int rc = run_bidir_layer_cpu(l, n_tokens);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end, n_tokens); swa_rc != 0)
		return swa_rc;

	if (has_gemma4_ple_ && !scope_disable_lookup_slot() &&
	    gemma4_ple_cur_.size() !=
	            static_cast<size_t>(n_tokens) * layers_.size() * cfg_.gemma4_ple_dim)
		return -EINVAL;

	if (range_has_full_attn(layer_start, layer_end)) {
		int erc = state_coord_.ensure_writable_slot_blocks(slot_id, pos, n_tokens);
		if (erc != 0)
			return erc;
	}

	std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
	std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
	std::vector<float> inject;
	const bool want_scope = scope_active_for_step(n_tokens, /*batched=*/false);
	std::vector<float> h_before;
	std::vector<float> attn_reads;
	if (want_scope)
		scope_prepare_step(n_tokens, /*batched=*/false);
	if (layer_start < layer_end)
		h_nextn_tokens_ = 0u;
	const bool tap_capture = tap_stage_begin(layer_start, layer_end, slot_id, pos, n_tokens);

	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (want_scope && scope_wants_writes(n_tokens, /*batched=*/false)) {
			h_before.assign(hidden_.begin(),
			                hidden_.begin() +
			                        static_cast<ptrdiff_t>(
							static_cast<size_t>(n_tokens) * res_dim));
		}
		float *reads_ptr = nullptr;
		if (want_scope && layers_[idx].uses_mhc &&
		    scope_wants_writes(n_tokens, /*batched=*/false)) {
			attn_reads.assign(static_cast<size_t>(n_tokens) * cfg_.hc_mult, 0.0f);
			reads_ptr = attn_reads.data();
		}
		if (layers_[idx].has_altup) {
			int rc = run_gemma3n_layer(idx, slot_id, pos, nullptr, n_tokens,
			                           /*batched=*/false, x_norm, block_out);
			if (rc != 0)
				return rc;
		} else {
			int rc = run_layer_attn_slot(idx, slot_id, pos, n_tokens, x_norm, block_out,
			                             inject, reads_ptr, tap_capture);
			if (rc != 0)
				return rc;
			rc = run_layer_post_attn_and_ffn(l, layers_[idx], n_tokens,
			                                 /*batched=*/false, x_norm, block_out,
			                                 inject);
			if (rc != 0)
				return rc;
		}
		if (!pending_deepstack_.empty()) {
			auto ds = pending_deepstack_.find(l);
			if (ds != pending_deepstack_.end()) {
				const DeepStackEntry &e = ds->second;
				for (size_t r = 0u; r < e.rows.size(); r++) {
					if (e.rows[r] >= n_tokens)
						continue;
					float *dst = hidden_.data() +
					             static_cast<size_t>(e.rows[r]) * res_dim;
					const float *src = e.emb.data() + r * d;
					for (uint32_t c = 0u; c < cfg_.hc_mult; c++)
						for (uint32_t i = 0u; i < d; i++)
							dst[static_cast<size_t>(c) * d + i] +=
								src[i];
				}
			}
		}
		scope_apply_steering(l, pos, nullptr, n_tokens, /*batched=*/false);
		if (tap_capture && !cfg_.has_mhc())
			tap_stage_capture(l, n_tokens);
		if (want_scope) {
			if (reads_ptr)
				scope_record_reads(l, reads_ptr, n_tokens, /*batched=*/false);
			scope_record_writes_and_lens(l, h_before, n_tokens, /*batched=*/false);
		}
	}
	if (tap_capture)
		tap_stage_rows_ = n_tokens;

	return 0;
}

int CpuRefBackend::run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
                                           const BatchItem *items, uint32_t n_items)
{
	return run_layer_range_batched_impl(layer_start, layer_end, items, n_items,
	                                    /*allow_verify_runs=*/false);
}

int CpuRefBackend::run_layer_range_verify_batched(uint32_t layer_start, uint32_t layer_end,
                                                  const BatchItem *items, uint32_t n_items)
{
	return run_layer_range_batched_impl(layer_start, layer_end, items, n_items,
	                                    /*allow_verify_runs=*/true);
}

int CpuRefBackend::run_layer_range_batched_impl(uint32_t layer_start, uint32_t layer_end,
                                                const BatchItem *items, uint32_t n_items,
                                                bool allow_verify_runs)
{
	pending_mrope_pos_.clear();
	pending_bidir_max_k_.clear();
	pending_deepstack_.clear();
	if (n_items == 0u)
		return 0;
	if (experts_only_ || slot_states_.empty())
		return -EINVAL;
	if (layer_start < layer_start_ || layer_end > layer_end_ || layer_start > layer_end)
		return -EINVAL;
	bool has_repeated = false;
	int vrc = allow_verify_runs
	                  ? validate_verify_batch_items(items, n_items, max_slots(), max_seq_len_,
	                                                &has_repeated)
	                  : validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
	if (vrc != 0)
		return vrc;
	if (has_repeated && !model_supports_verify_batched(cfg_))
		return -ENOTSUP;
	for (uint32_t i = 0u; i < n_items; i++) {
		if (slot_states_[items[i].slot_id].size() != layers_.size())
			return -EINVAL;
	}
	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_items) * res_dim)
		return -EINVAL;

	if (has_gemma4_ple_) {
		bool any_ple = false;
		for (uint32_t i = 0u; i < n_items; i++) {
			if (!scope_disable_lookup_item(i)) {
				any_ple = true;
				break;
			}
		}
		if (any_ple && gemma4_ple_cur_.size() != static_cast<size_t>(n_items) *
		                                                 layers_.size() *
		                                                 cfg_.gemma4_ple_dim)
			return -EINVAL;
	}

	const uint32_t max_slot_run = verify_batch_max_slot_run(items, n_items);
	if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end, max_slot_run); swa_rc != 0)
		return swa_rc;

	if (range_has_full_attn(layer_start, layer_end)) {
		int erc = state_coord_.ensure_writable_batch_blocks(items, n_items);
		if (erc != 0)
			return erc;
	}

	std::vector<float> x_norm(static_cast<size_t>(n_items) * d);
	std::vector<float> block_out(static_cast<size_t>(n_items) * d);
	std::vector<float> inject;
	const bool want_scope = scope_active_for_step(n_items, /*batched=*/true);
	std::vector<float> h_before;
	std::vector<float> attn_reads;
	if (want_scope)
		scope_prepare_step(n_items, /*batched=*/true);
	if (layer_start < layer_end)
		h_nextn_tokens_ = 0u;

	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (want_scope && scope_wants_writes(n_items, /*batched=*/true)) {
			h_before.assign(hidden_.begin(),
			                hidden_.begin() +
			                        static_cast<ptrdiff_t>(
							static_cast<size_t>(n_items) * res_dim));
		}
		float *reads_ptr = nullptr;
		if (want_scope && layers_[idx].uses_mhc &&
		    scope_wants_writes(n_items, /*batched=*/true)) {
			attn_reads.assign(static_cast<size_t>(n_items) * cfg_.hc_mult, 0.0f);
			reads_ptr = attn_reads.data();
		}
		if (layers_[idx].has_altup) {
			int rc = run_gemma3n_layer(idx, 0u, 0u, items, n_items,
			                           /*batched=*/true, x_norm, block_out);
			if (rc != 0)
				return rc;
		} else {
			int rc = run_layer_attn_batched(idx, items, n_items, x_norm, block_out,
			                                inject, reads_ptr);
			if (rc != 0)
				return rc;
			rc = run_layer_post_attn_and_ffn(l, layers_[idx], n_items,
			                                 /*batched=*/true, x_norm, block_out,
			                                 inject);
			if (rc != 0)
				return rc;
		}
		scope_apply_steering(l, 0u, items, n_items, /*batched=*/true);
		if (want_scope) {
			if (reads_ptr)
				scope_record_reads(l, reads_ptr, n_items, /*batched=*/true);
			scope_record_writes_and_lens(l, h_before, n_items, /*batched=*/true);
		}
	}

	return 0;
}

int CpuRefBackend::run_layer_attn_slot(size_t idx, uint32_t slot_id, uint32_t pos,
                                       uint32_t n_tokens, std::vector<float> &x_norm,
                                       std::vector<float> &block_out,
                                       std::vector<float> &attn_inject, float *read_shares_out,
                                       bool tap_capture)
{
	const auto &lw = layers_[idx];
	auto &st = slot_states_[slot_id][idx];
	const uint32_t d = cfg_.d_model;
	const bool record_history = recurrent_history_enabled_ && (slot_id == 0u);

	if (lw.has_ple && !scope_disable_lookup_slot()) {
		int rc = run_ple(lw, st, slot_ple_tok_hist_[slot_id], hidden_.data(), pos, n_tokens,
		                 record_history);
		if (rc != 0)
			return rc;
	}

	if (lw.uses_mhc) {
		attn_inject.resize(static_cast<size_t>(n_tokens) * hc_inject_width());
		layer_pre(lw, false, hidden_.data(), n_tokens, x_norm.data(), attn_inject.data(),
		          read_shares_out);
		if (tap_capture)
			tap_stage_capture_mixed(static_cast<uint32_t>(layer_start_ + idx),
			                        x_norm.data(), n_tokens);
	} else if (cfg_.use_layer_norm) {
		layernorm_rows(hidden_.data(), lw.attn_norm_w.data(),
		               lw.attn_norm_b.empty() ? nullptr : lw.attn_norm_b.data(),
		               x_norm.data(), n_tokens, d, cfg_.rms_eps);
	} else {
		rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(), n_tokens, d,
		             cfg_.rms_eps);
	}

	switch (lw.kind) {
	case LayerKind::FullAttention:
		if (lw.is_mla)
			return run_mla_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens,
			                               block_out.data());
		return run_full_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens,
		                                block_out.data());
	case LayerKind::DsaMla:
		return run_dsa_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens,
		                               block_out.data());
	case LayerKind::KdaLinearAttention:
		return run_kda_attention(lw, st, x_norm.data(), n_tokens, block_out.data(),
		                         record_history);
	case LayerKind::LinearAttention:
		return run_linear_attention(lw, st, x_norm.data(), n_tokens, block_out.data(),
		                            record_history);
	case LayerKind::Mamba2:
		return run_mamba2_layer(lw, st, x_norm.data(), n_tokens, block_out.data(),
		                        record_history);
	case LayerKind::ShortConv:
		return run_shortconv_layer(lw, st, x_norm.data(), n_tokens, block_out.data(),
		                           record_history);
	case LayerKind::MlpOnly:
	case LayerKind::MoeOnly:
		return 0;
	}
	return -EINVAL;
}

int CpuRefBackend::run_layer_attn_batched(size_t idx, const BatchItem *items, uint32_t n_items,
                                          std::vector<float> &x_norm, std::vector<float> &block_out,
                                          std::vector<float> &attn_inject, float *read_shares_out)
{
	const auto &lw = layers_[idx];
	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();

	if (lw.has_ple) {
		for (uint32_t i = 0u; i < n_items; i++) {
			if (scope_disable_lookup_item(i))
				continue;
			const uint32_t sid = items[i].slot_id;
			int rc = run_ple(lw, slot_states_[sid][idx], slot_ple_tok_hist_[sid],
			                 hidden_.data() + static_cast<size_t>(i) * res_dim,
			                 items[i].pos, 1u, false);
			if (rc != 0)
				return rc;
		}
	}

	if (lw.uses_mhc) {
		attn_inject.resize(static_cast<size_t>(n_items) * hc_inject_width());
		layer_pre(lw, false, hidden_.data(), n_items, x_norm.data(), attn_inject.data(),
		          read_shares_out);
	} else if (cfg_.use_layer_norm) {
		layernorm_rows(hidden_.data(), lw.attn_norm_w.data(),
		               lw.attn_norm_b.empty() ? nullptr : lw.attn_norm_b.data(),
		               x_norm.data(), n_items, d, cfg_.rms_eps);
	} else {
		rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(), n_items, d,
		             cfg_.rms_eps);
	}

	for (uint32_t i = 0u; i < n_items; i++) {
		const uint32_t sid = items[i].slot_id;
		auto &st = slot_states_[sid][idx];
		const float *xi = x_norm.data() + static_cast<size_t>(i) * d;
		float *oi = block_out.data() + static_cast<size_t>(i) * d;
		int rc = -EINVAL;
		switch (lw.kind) {
		case LayerKind::FullAttention:
			rc = lw.is_mla
			             ? run_mla_attention_paged(idx, sid, xi, items[i].pos, 1u, oi)
			             : run_full_attention_paged(idx, sid, xi, items[i].pos, 1u, oi);
			break;
		case LayerKind::DsaMla:
			rc = run_dsa_attention_paged(idx, sid, xi, items[i].pos, 1u, oi);
			break;
		case LayerKind::KdaLinearAttention:
			rc = run_kda_attention(lw, st, xi, 1u, oi, false);
			break;
		case LayerKind::LinearAttention:
			rc = run_linear_attention(lw, st, xi, 1u, oi, false);
			break;
		case LayerKind::Mamba2:
			rc = run_mamba2_layer(lw, st, xi, 1u, oi, false);
			break;
		case LayerKind::ShortConv:
			rc = run_shortconv_layer(lw, st, xi, 1u, oi, false);
			break;
		case LayerKind::MlpOnly:
		case LayerKind::MoeOnly:
			rc = 0;
			break;
		}
		if (rc != 0)
			return rc;
	}
	return 0;
}

int CpuRefBackend::run_layer_post_attn_and_ffn(uint32_t layer, const CpuLayerWeights &lw,
                                               uint32_t n_tokens, bool batched,
                                               std::vector<float> &x_norm,
                                               std::vector<float> &block_out,
                                               std::vector<float> &inject)
{
	const uint32_t d = cfg_.d_model;
	const float res_scale = cfg_.residual_scale;
	if (!layer_kind_is_ffn_only(lw.kind)) {
		if (lw.uses_mhc) {
			layer_post(hidden_.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			if (cfg_.has_post_norms && !lw.attn_post_norm_w.empty()) {
				rmsnorm_rows(block_out.data(), lw.attn_post_norm_w.data(),
				             block_out.data(), n_tokens, d, cfg_.rms_eps);
			}
			for (size_t i = 0; i < block_out.size(); i++)
				hidden_[i] += res_scale * block_out[i];
		}
	}

	if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind)) {
		if (lw.has_gemma4_ple)
			apply_gemma4_ple_layer(layer - layer_start_, lw, n_tokens, batched);
		if (lw.layer_output_scale != 1.0f) {
			const size_t total = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
			for (size_t i = 0u; i < total; i++)
				hidden_[i] *= lw.layer_output_scale;
		}
		return 0;
	}

	if (cfg_.moe_parallel_dense && lw.is_moe) {
		/* Gemma 4 26B-A4B: parallel dense GeGLU MLP + routed GeGLU MoE from residual r. */
		rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), x_norm.data(), n_tokens, d,
		             cfg_.rms_eps);
		std::vector<float> dense_out(static_cast<size_t>(n_tokens) * d);
		run_swiglu_ffn(lw, x_norm.data(), n_tokens, dense_out.data());
		rmsnorm_rows(dense_out.data(), lw.ffn_post_norm_1_w.data(), dense_out.data(),
		             n_tokens, d, cfg_.rms_eps);

		std::vector<int32_t> exp_ids;
		std::vector<float> exp_weights;
		run_moe_router(lw, hidden_.data(), n_tokens, exp_ids, exp_weights);
		if (scope_wants_routing(n_tokens, batched))
			scope_record_routing(layer, exp_ids, exp_weights, n_tokens, batched);

		rmsnorm_rows(hidden_.data(), lw.ffn_pre_norm_2_w.data(), x_norm.data(), n_tokens, d,
		             cfg_.rms_eps);
		std::memset(block_out.data(), 0, block_out.size() * sizeof(float));
		const int moe_rc = run_moe_routed_subset(lw, x_norm.data(), n_tokens,
		                                         exp_ids.data(), exp_weights.data(),
		                                         exp_start_, exp_end_, block_out.data());
		if (moe_rc != 0)
			return moe_rc;
		rmsnorm_rows(block_out.data(), lw.ffn_post_norm_2_w.data(), block_out.data(),
		             n_tokens, d, cfg_.rms_eps);

		for (size_t i = 0u; i < block_out.size(); i++)
			block_out[i] += dense_out[i];
		if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
			rmsnorm_rows(block_out.data(), lw.ffn_post_norm_w.data(), block_out.data(),
			             n_tokens, d, cfg_.rms_eps);
		}
		for (size_t i = 0u; i < block_out.size(); i++)
			hidden_[i] += block_out[i];
	} else {
		if (!cfg_.parallel_attn_ffn && !layer_kind_is_ffn_only(lw.kind)) {
			if (lw.uses_mhc) {
				inject.resize(static_cast<size_t>(n_tokens) * hc_inject_width());
				layer_pre(lw, true, hidden_.data(), n_tokens, x_norm.data(),
				          inject.data());
			} else if (cfg_.use_layer_norm) {
				layernorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
				               lw.ffn_norm_b.empty() ? nullptr
				                                     : lw.ffn_norm_b.data(),
				               x_norm.data(), n_tokens, d, cfg_.rms_eps);
			} else {
				rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), x_norm.data(),
				             n_tokens, d, cfg_.rms_eps);
			}
		}

		if (lw.is_moe) {
			std::vector<int32_t> exp_ids;
			std::vector<float> exp_weights;
			const bool cap_route = scope_wants_routing(n_tokens, batched);
			const int moe_rc = run_moe_ffn(
				lw, x_norm.data(), n_tokens, exp_start_, exp_end_, block_out.data(),
				cap_route ? &exp_ids : nullptr, cap_route ? &exp_weights : nullptr);
			if (moe_rc != 0)
				return moe_rc;
			if (cap_route)
				scope_record_routing(layer, exp_ids, exp_weights, n_tokens,
				                     batched);
		} else {
			run_swiglu_ffn(lw, x_norm.data(), n_tokens, block_out.data());
		}

		if (lw.uses_mhc) {
			layer_post(hidden_.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
				rmsnorm_rows(block_out.data(), lw.ffn_post_norm_w.data(),
				             block_out.data(), n_tokens, d, cfg_.rms_eps);
			}
			for (size_t i = 0; i < block_out.size(); i++)
				hidden_[i] += res_scale * block_out[i];
		}
	}

	if (lw.has_gemma4_ple)
		apply_gemma4_ple_layer(layer - layer_start_, lw, n_tokens, batched);
	if (lw.layer_output_scale != 1.0f) {
		const size_t total = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		for (size_t i = 0u; i < total; i++)
			hidden_[i] *= lw.layer_output_scale;
	}
	return 0;
}

} /* namespace cinder::cpu_internal */
