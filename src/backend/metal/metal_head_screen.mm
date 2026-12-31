/*
 * Cinder: backend/metal/metal_head_screen.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "core/model_config.h"
#include "fit/head_screen.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include "core/engine_options.h"
#include "formats/lora.h"

namespace cinder::metal_internal
{

int MetalBackend::head_screen_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
                                   CompactLogitRow *out_rows)
{
	static_assert(sizeof(CompactLogitRow) == (1u + 256u + 256u) * sizeof(uint32_t));
	static_assert(offsetof(CompactLogitRow, count) == 0u);
	static_assert(offsetof(CompactLogitRow, ids) == sizeof(uint32_t));
	static_assert(offsetof(CompactLogitRow, logits) ==
	              sizeof(uint32_t) + 256u * sizeof(int32_t));

	if (head_screen_mode_ == HeadScreenMode::Off || !head_screen_ready_ ||
	    has_active_lora_for_key(LoraSlotKey{-1, LoraTarget::LmHead}) ||
	    !quant_reg_.supports_matmul_blocks(lm_head_.format) || top_k == 0u ||
	    top_k > kCompactLogitMaxK)
		return -ENOTSUP;
	if (!has_head_ || !out_rows || n_tokens == 0u || !lm_head_.valid())
		return -EINVAL;
	if (!hc_head_.valid && output_norm_w_ == nil)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || hidden_buf_ == nil || x_norm_buf_ == nil)
		return -EINVAL;
	if (pso_head_screen_4b_ == nil || pso_head_screen_mark_topk_ == nil ||
	    pso_head_screen_refine_2b_ == nil || pso_head_screen_gather_topk_ == nil)
		return -ENOTSUP;

	const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
	const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
	const uint64_t x_off64 = static_cast<uint64_t>(first_t) * cfg_.residual_dim();
	if (x_off64 > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	if (static_cast<uint64_t>(out_tokens) * cfg_.vocab_size >
	    std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	const uint32_t V = cfg_.vocab_size;
	const uint32_t K = cfg_.d_model;
	if (V == 0u || K == 0u || (K % kHeadScreenGroupSize) != 0u)
		return -ENOTSUP;
	const uint32_t B = (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows;
	const uint32_t H = std::min<uint32_t>(kHeadScreenHotBlocks, B);

	const size_t logits_bytes =
		static_cast<size_t>(out_tokens) * static_cast<size_t>(V) * sizeof(float);
	int rc = ensure_logits_buf(logits_bytes);
	if (rc != 0)
		return rc;
	rc = ensure_head_screen_scratch(out_tokens, B, H);
	if (rc != 0)
		return rc;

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

		{
			HeadScreen4bParams p4{V, K, 0u, 0u};
			[enc setComputePipelineState:pso_head_screen_4b_];
			[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
			[enc setBuffer:hs_codes4_buf_ offset:0 atIndex:1];
			[enc setBuffer:hs_scales4_buf_ offset:0 atIndex:2];
			[enc setBuffer:hs_enorm4_buf_ offset:0 atIndex:3];
			[enc setBuffer:hs_bmax_buf_ offset:0 atIndex:4];
			[enc setBuffer:hs_bub4_buf_ offset:0 atIndex:5];
			[enc setBytes:&p4 length:sizeof(p4) atIndex:6];
			[enc dispatchThreadgroups:MTLSizeMake(B, out_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		{
			HeadScreenMarkParams pm{B, H, 0u, 0u};
			[enc setComputePipelineState:pso_head_screen_mark_topk_];
			[enc setBuffer:hs_bmax_buf_ offset:0 atIndex:0];
			[enc setBuffer:hs_hot_flags_buf_ offset:0 atIndex:1];
			[enc setBuffer:hs_hot_ids_buf_ offset:0 atIndex:2];
			[enc setBuffer:hs_hot_cnt_buf_ offset:0 atIndex:3];
			[enc setBytes:&pm length:sizeof(pm) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake(out_tokens, 1u, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}

		rc = quant_reg_.encode_matmul_blocks(
			enc, x_norm_buf_, out_tokens, lm_head_, dummy_buf_, hs_hot_logits_buf_,
			H * 128u, B, hs_hot_flags_buf_, hs_hot_ids_buf_, hs_hot_cnt_buf_, H, true);
		if (rc != 0) {
			[enc endEncoding];
			return rc;
		}

		{
			HeadScreenRefineParams pr{V, K, B, H, top_k, 0u, 0u, 0u};
			[enc setComputePipelineState:pso_head_screen_refine_2b_];
			[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
			[enc setBuffer:hs_codes4_buf_ offset:0 atIndex:1];
			[enc setBuffer:hs_scales4_buf_ offset:0 atIndex:2];
			[enc setBuffer:hs_codes2_buf_ offset:0 atIndex:3];
			[enc setBuffer:hs_scales2_buf_ offset:0 atIndex:4];
			[enc setBuffer:hs_enorm6_buf_ offset:0 atIndex:5];
			[enc setBuffer:hs_bub4_buf_ offset:0 atIndex:6];
			[enc setBuffer:hs_hot_flags_buf_ offset:0 atIndex:7];
			[enc setBuffer:hs_hot_logits_buf_ offset:0 atIndex:8];
			[enc setBuffer:hs_hot_cnt_buf_ offset:0 atIndex:9];
			[enc setBuffer:hs_surv_flags_buf_ offset:0 atIndex:10];
			[enc setBytes:&pr length:sizeof(pr) atIndex:11];
			[enc dispatchThreadgroups:MTLSizeMake(B, out_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		rc = quant_reg_.encode_matmul_blocks(
			enc, x_norm_buf_, out_tokens, lm_head_, dummy_buf_, logits_buf_, V, B,
			hs_surv_flags_buf_, hs_hot_ids_buf_, hs_hot_cnt_buf_, H, false);
		if (rc != 0) {
			[enc endEncoding];
			return rc;
		}

		{
			HeadScreenGatherParams pg{V, B, H, top_k};
			[enc setComputePipelineState:pso_head_screen_gather_topk_];
			[enc setBuffer:logits_buf_ offset:0 atIndex:0];
			[enc setBuffer:hs_hot_logits_buf_ offset:0 atIndex:1];
			[enc setBuffer:hs_hot_ids_buf_ offset:0 atIndex:2];
			[enc setBuffer:hs_hot_cnt_buf_ offset:0 atIndex:3];
			[enc setBuffer:hs_surv_flags_buf_ offset:0 atIndex:4];
			[enc setBuffer:hs_compact_out_buf_ offset:0 atIndex:5];
			[enc setBytes:&pg length:sizeof(pg) atIndex:6];
			[enc dispatchThreadgroups:MTLSizeMake(out_tokens, 1u, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}

		[enc endEncoding];
		rc = commit_and_wait(cb);
		if (rc != 0)
			return rc;

		const size_t compact_bytes =
			static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow);
		std::memcpy(out_rows, [hs_compact_out_buf_ contents], compact_bytes);
		h_nextn_first_t_ = first_t;
		h_nextn_tokens_ = out_tokens;
	}

	/* Positive logit_scale and tanh are monotonic, so the screen's top-k order is unchanged. */
	if (cfg_.has_logit_scale()) {
		const float sc = cfg_.logit_scale;
		for (uint32_t row = 0u; row < out_tokens; row++) {
			CompactLogitRow &r = out_rows[row];
			for (uint32_t i = 0u; i < r.count && i < kCompactLogitMaxK; i++)
				r.logits[i] *= sc;
		}
	}
	if (cfg_.final_logit_softcap > 0.0f) {
		const float cap = cfg_.final_logit_softcap;
		for (uint32_t row = 0u; row < out_tokens; row++) {
			CompactLogitRow &r = out_rows[row];
			for (uint32_t i = 0u; i < r.count && i < kCompactLogitMaxK; i++)
				r.logits[i] = cap * std::tanh(r.logits[i] / cap);
		}
	}
	return 0;
}

void MetalBackend::clear_head_screen_weights()
{
	head_screen_ready_ = false;
	hs_staged_ = false;
	staged_hs_ = {};
	free_buf(hs_codes4_buf_);
	free_buf(hs_scales4_buf_);
	free_buf(hs_enorm4_buf_);
	free_buf(hs_codes2_buf_);
	free_buf(hs_scales2_buf_);
	free_buf(hs_enorm6_buf_);
}

void MetalBackend::clear_head_screen_scratch()
{
	free_buf(hs_bmax_buf_);
	free_buf(hs_bub4_buf_);
	free_buf(hs_hot_flags_buf_);
	free_buf(hs_surv_flags_buf_);
	free_buf(hs_hot_ids_buf_);
	free_buf(hs_hot_cnt_buf_);
	free_buf(hs_hot_logits_buf_);
	free_buf(hs_compact_out_buf_);
	hs_scratch_tokens_ = 0u;
	hs_scratch_blocks_ = 0u;
	hs_scratch_hot_ = 0u;
}

int MetalBackend::ensure_head_screen_scratch(uint32_t out_tokens, uint32_t B, uint32_t H)
{
	if (hs_bmax_buf_ != nil && out_tokens <= hs_scratch_tokens_ && B == hs_scratch_blocks_ &&
	    H == hs_scratch_hot_)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;
	clear_head_screen_scratch();

	const size_t mb = static_cast<size_t>(out_tokens) * static_cast<size_t>(B);
	const size_t mh = static_cast<size_t>(out_tokens) * static_cast<size_t>(H);
	hs_bmax_buf_ = alloc_shared_buf(mb * sizeof(float));
	hs_bub4_buf_ = alloc_shared_buf(mb * sizeof(float));
	hs_hot_flags_buf_ = alloc_shared_buf(mb * sizeof(uint8_t));
	hs_surv_flags_buf_ = alloc_shared_buf(mb * sizeof(uint8_t));
	hs_hot_ids_buf_ = alloc_shared_buf(mh * sizeof(uint32_t));
	hs_hot_cnt_buf_ = alloc_shared_buf(static_cast<size_t>(out_tokens) * sizeof(uint32_t));
	hs_hot_logits_buf_ = alloc_shared_buf(mh * 128u * sizeof(float));
	hs_compact_out_buf_ =
		alloc_shared_buf(static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow));
	if (hs_bmax_buf_ == nil || hs_bub4_buf_ == nil || hs_hot_flags_buf_ == nil ||
	    hs_surv_flags_buf_ == nil || hs_hot_ids_buf_ == nil || hs_hot_cnt_buf_ == nil ||
	    hs_hot_logits_buf_ == nil || hs_compact_out_buf_ == nil) {
		clear_head_screen_scratch();
		return -ENOMEM;
	}
	hs_scratch_tokens_ = out_tokens;
	hs_scratch_blocks_ = B;
	hs_scratch_hot_ = H;
	return 0;
}

/*
 * Build host HeadScreenData during load_model() while ModelStore is alive (no dangling
 * store pointer); prepare_head_screen() uploads it after weights & KV pool if working-set
 * headroom permits, and always drops the host staging vectors.
 */
void MetalBackend::stage_head_screen(const ModelWeightManifest &manifest, const ModelStore &store)
{
	clear_head_screen_weights();
	if (head_screen_mode_ == HeadScreenMode::Off || experts_only_ || !has_head_ ||
	    !lm_head_.valid())
		return;
	if (layers_.empty() && mtp_.loaded)
		return;
	if (cfg_.vocab_size == 0u || (cfg_.d_model % kHeadScreenGroupSize) != 0u)
		return;
	if (head_screen_mode_ == HeadScreenMode::Auto && cfg_.vocab_size < kHeadScreenMinVocab)
		return;
	if (!quant_reg_.supports_matmul_blocks(lm_head_.format))
		return;

	const TensorView *head_tv = (manifest.tied_lm_head && manifest.token_embd)
	                                    ? manifest.token_embd
	                                    : manifest.lm_head;
	if (!head_tv)
		return;

	WeightBundle head_wb{};
	int rc = store.materialize_bundle(*head_tv, plane_scratch_, head_wb, nullptr);
	if (rc != 0) {
		plane_scratch_.clear();
		return;
	}

	HeadScreenData hs;
	rc = build_head_screen(head_wb, cfg_.vocab_size, cfg_.d_model, hs);
	plane_scratch_.clear();
	plane_scratch_.shrink_to_fit();
	if (rc != 0) {
		CINDER_LOG_WARN("metal", "HeadScreen build failed (rc=%d); using dense lm_head",
		                rc);
		return;
	}
	staged_hs_ = std::move(hs);
	hs_staged_ = true;
}

void MetalBackend::prepare_head_screen(uint64_t reserve_bytes)
{
	HeadScreenData hs = std::move(staged_hs_);
	staged_hs_ = {};
	const bool was_staged = hs_staged_;
	hs_staged_ = false;
	if (!was_staged || head_screen_ready_ || head_screen_mode_ == HeadScreenMode::Off)
		return;

	const uint64_t est_bytes = static_cast<uint64_t>(hs.total_device_bytes());
	const uint64_t total_b = recommended_working_set_bytes();
	const bool have_info = (total_b > 0u);
	if (!have_info && head_screen_mode_ != HeadScreenMode::On)
		return;
	if (have_info) {
		const uint64_t used_b = static_cast<uint64_t>([device_ currentAllocatedSize]);
		const uint64_t free_b = (total_b > used_b) ? (total_b - used_b) : 0u;
		const uint64_t slack = std::min<uint64_t>(total_b / 4u, 2048ull << 20);
		if (reserve_bytes > free_b || est_bytes + slack > free_b - reserve_bytes) {
			CINDER_LOG_WARN("metal",
			                "skipping HeadScreen index (%llu MiB) due to "
			                "working-set headroom (%llu MiB free)",
			                static_cast<unsigned long long>(est_bytes >> 20),
			                static_cast<unsigned long long>(free_b >> 20));
			return;
		}
	}

	@autoreleasepool {
		auto upload_hs = [&](const auto &vec, id<MTLBuffer> &dst) -> bool {
			const size_t nb = vec.size() * sizeof(vec[0]);
			dst = upload_raw_buf(vec.data(), nb);
			return dst != nil;
		};
		if (!upload_hs(hs.codes4, hs_codes4_buf_) ||
		    !upload_hs(hs.scales4, hs_scales4_buf_) ||
		    !upload_hs(hs.enorm4, hs_enorm4_buf_) ||
		    !upload_hs(hs.codes2, hs_codes2_buf_) ||
		    !upload_hs(hs.scales2, hs_scales2_buf_) ||
		    !upload_hs(hs.enorm6, hs_enorm6_buf_)) {
			clear_head_screen_weights();
			CINDER_LOG_WARN("metal",
			                "HeadScreen buffer upload failed; using dense lm_head");
			return;
		}
		head_screen_ready_ = true;
		rt_.residency().commit_if_dirty();
	}
}

} /* namespace cinder::metal_internal */
