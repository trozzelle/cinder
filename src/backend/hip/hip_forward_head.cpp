/*
 * Cinder: backend/hip/hip_forward_head.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/log.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "fit/head_screen.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "backend/common/backend.h"
#include "backend/hip/hip_runtime.h"
#include "formats/lora.h"

namespace cinder::hip_internal
{

int HipBackend::prepare_lm_head_input(uint32_t n_tokens, bool last_token_only, uint32_t &out_tokens,
                                      void *&out_lm_in)
{
	if (!has_head_ || n_tokens == 0u || !lm_head_.valid())
		return -EINVAL;
	const bool glm5_head = cfg_.is_glm5();
	if ((!cfg_.has_mhc() || glm5_head) && !output_norm_w_)
		return -EINVAL;
	if (cfg_.has_mhc() && !glm5_head && !hc_head_.valid)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || !hidden_buf_)
		return -EINVAL;

	const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
	out_tokens = last_token_only ? 1u : n_tokens;
	out_lm_in = x_norm_buf_;
	int rc = 0;

	if (cfg_.has_altup()) {
		/* AltUp head: magnitude-matched mean of the streams, then the output RMSNorm. */
		void *rows =
			ptr_add_bytes(hidden_buf_, static_cast<size_t>(first_t) *
		                                           cfg_.residual_dim() * sizeof(float));
		rc = g3n_unembed(rows, out_tokens, g3n_attn_buf_);
		if (rc == 0)
			rc = launch_output_norm(g3n_attn_buf_, 0u, x_norm_buf_, out_tokens);
		return rc;
	}
	if (glm5_head) {
		/*
		 * GLM-5.3 head: the mean of the hc streams, RMS-normalized. With an MTP block the normalized rows of every token
		 * stay in h_nextn_buf_ ([n_tokens][d_model]): the first draft's h is the trunk's head-normed hidden.
		 */
		const uint32_t rows = h_nextn_buf_ ? n_tokens : out_tokens;
		const uint32_t row0 = h_nextn_buf_ ? 0u : first_t;
		void *src = ptr_add_bytes(hidden_buf_, static_cast<size_t>(row0) *
		                                               cfg_.residual_dim() * sizeof(float));
		rc = launch_mhc_mean_collapse(src, x_norm_buf_, rows);
		if (rc != 0)
			return rc;
		rc = launch_rmsnorm(x_norm_buf_, 0u, output_norm_w_,
		                    h_nextn_buf_ ? h_nextn_buf_ : x_norm_buf_, rows, cfg_.d_model,
		                    cfg_.rms_eps);
		if (rc != 0)
			return rc;
		if (h_nextn_buf_) {
			h_nextn_tokens_ = n_tokens;
			out_lm_in =
				ptr_add_bytes(h_nextn_buf_, static_cast<size_t>(first_t) *
			                                            cfg_.d_model * sizeof(float));
		}
	} else if (cfg_.has_mhc()) {
		/* Save pre-output_hc 4-stream residual for MTP */
		if (h_nextn_buf_) {
			const size_t h_bytes =
				static_cast<size_t>(n_tokens) * cfg_.residual_dim() * sizeof(float);
			rc = memcpy_async(h_nextn_buf_, hidden_buf_, h_bytes,
			                  kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
			h_nextn_tokens_ = n_tokens;
		}
		rc = run_mhc_pre_mix(hidden_buf_, first_t * cfg_.residual_dim(), hc_head_,
		                     out_tokens, x_norm_buf_, nullptr);
		if (rc != 0)
			return rc;
	} else if (h_nextn_buf_) {
		rc = launch_output_norm(hidden_buf_, 0u, h_nextn_buf_, n_tokens);
		if (rc != 0)
			return rc;
		h_nextn_tokens_ = n_tokens;
		out_lm_in = ptr_add_bytes(h_nextn_buf_, static_cast<size_t>(first_t) *
		                                                cfg_.d_model * sizeof(float));
	} else {
		rc = launch_output_norm(hidden_buf_, first_t * cfg_.d_model, x_norm_buf_,
		                        out_tokens);
		if (rc != 0)
			return rc;
	}
	return 0;
}
int HipBackend::final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only, float *logits_out)
{
	if (!has_head_ || !logits_out)
		return -EINVAL;
	if (!lm_head_.valid())
		return -ENOTSUP;
	uint32_t out_tokens = 0u;
	void *lm_in = nullptr;
	int rc = prepare_lm_head_input(n_tokens, last_token_only, out_tokens, lm_in);
	if (rc != 0)
		return rc;

	const size_t logits_bytes =
		static_cast<size_t>(out_tokens) * cfg_.vocab_size * sizeof(float);
	rc = ensure_logits_buf(logits_bytes);
	if (rc != 0)
		return rc;

	rc = launch_matmul(lm_in, out_tokens, lm_head_, nullptr, logits_buf_);
	if (rc != 0)
		return rc;
	if (cfg_.has_logit_scale()) {
		rc = launch_vec_scale(logits_buf_,
		                      static_cast<uint64_t>(out_tokens) * cfg_.vocab_size,
		                      cfg_.logit_scale);
		if (rc != 0)
			return rc;
	}
	rc = launch_final_logit_softcap(logits_buf_,
	                                static_cast<uint64_t>(out_tokens) * cfg_.vocab_size);
	if (rc != 0)
		return rc;

	rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
	if (rc != 0)
		return rc;

	return sync();
}
/*
 * Compact top-k through the HeadScreen. The screen is an optional accelerator: any failure other than an invalid
 * request disables it for this backend (freeing its VRAM) and reports -ENOTSUP, so the caller re-runs the dense
 * LM head from the same hidden rows (prepare_lm_head_input only reads hidden_buf_).
 */
int HipBackend::final_norm_and_lm_head_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
                                            CompactLogitRow *out_rows)
{
	const int rc = head_screen_topk(n_tokens, last_token_only, top_k, out_rows);
	if (rc == 0 || rc == -ENOTSUP || rc == -EINVAL)
		return rc;
	CINDER_LOG_WARN(log_component(),
	                "HeadScreen top-k failed (%d); using the dense LM head from now on", rc);
	(void)sync(); /* launches queued before the failure still read the index: drain before freeing it */
	clear_head_screen_weights();
	clear_head_screen_scratch();
	return -ENOTSUP;
}
int HipBackend::head_screen_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
                                 CompactLogitRow *out_rows)
{
	static_assert(sizeof(CompactLogitRow) == (1u + 256u + 256u) * sizeof(uint32_t));
	static_assert(offsetof(CompactLogitRow, count) == 0u);
	static_assert(offsetof(CompactLogitRow, ids) == sizeof(uint32_t));
	static_assert(offsetof(CompactLogitRow, logits) ==
	              sizeof(uint32_t) + 256u * sizeof(int32_t));

	if (head_screen_mode_ == HeadScreenMode::Off || !head_screen_ready_ ||
	    has_active_lora_for_key(LoraSlotKey{-1, LoraTarget::LmHead}) ||
	    !quant_registry_.supports_matmul_blocks(lm_head_.format) || top_k == 0u ||
	    top_k > kCompactLogitMaxK)
		return -ENOTSUP;
	if (!out_rows)
		return -EINVAL;

	uint32_t out_tokens = 0u;
	void *lm_in = nullptr;
	int rc = prepare_lm_head_input(n_tokens, last_token_only, out_tokens, lm_in);
	if (rc != 0)
		return rc;

	const uint32_t V = cfg_.vocab_size;
	const uint32_t K = cfg_.d_model;
	const uint32_t B = (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows;
	const uint32_t H = std::min<uint32_t>(kHeadScreenHotBlocks, B);

	const size_t logits_bytes =
		static_cast<size_t>(out_tokens) * static_cast<size_t>(V) * sizeof(float);
	rc = ensure_logits_buf(logits_bytes);
	if (rc != 0)
		return rc;
	rc = ensure_head_screen_scratch(out_tokens, B, H);
	if (rc != 0)
		return rc;

	rc = launch(fn_head_screen_4b_, B, out_tokens, 128u, 0u, lm_in, hs_codes4_buf_,
	            hs_scales4_buf_, hs_enorm4_buf_, hs_bmax_buf_, hs_bub4_buf_, V, K);
	if (rc != 0)
		return rc;

	rc = launch(fn_head_screen_mark_topk_, out_tokens, 1u, 256u, 0u, hs_bmax_buf_,
	            hs_hot_flags_buf_, hs_hot_ids_buf_, hs_hot_cnt_buf_, B, H);
	if (rc != 0)
		return rc;

	const HipQuantLaunchCtx lc = quant_launch_ctx();
	rc = quant_registry_.launch_matmul_blocks(
		lc, lm_in, out_tokens, lm_head_, hs_hot_logits_buf_, H * 128u, B, hs_hot_flags_buf_,
		hs_hot_ids_buf_, hs_hot_cnt_buf_, H, true);
	if (rc != 0)
		return rc;

	rc = launch(fn_head_screen_refine_2b_, B, out_tokens, 128u, 0u, lm_in, hs_codes4_buf_,
	            hs_scales4_buf_, hs_codes2_buf_, hs_scales2_buf_, hs_enorm6_buf_, hs_bub4_buf_,
	            hs_hot_flags_buf_, hs_hot_logits_buf_, hs_hot_cnt_buf_, hs_surv_flags_buf_, V,
	            K, B, H, top_k);
	if (rc != 0)
		return rc;

	rc = quant_registry_.launch_matmul_blocks(lc, lm_in, out_tokens, lm_head_, logits_buf_, V,
	                                          B, hs_surv_flags_buf_, hs_hot_ids_buf_,
	                                          hs_hot_cnt_buf_, H, false);
	if (rc != 0)
		return rc;

	rc = launch(fn_head_screen_gather_topk_, out_tokens, 1u, 256u, 0u, logits_buf_,
	            hs_hot_logits_buf_, hs_hot_ids_buf_, hs_hot_cnt_buf_, hs_surv_flags_buf_,
	            hs_compact_out_buf_, V, B, H, top_k);
	if (rc != 0)
		return rc;

	const size_t compact_bytes = static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow);
	rc = memcpy_async(out_rows, hs_compact_out_buf_, compact_bytes, kHipMemcpyDeviceToHost);
	if (rc != 0)
		return rc;

	rc = sync();
	if (rc != 0)
		return rc;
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
int HipBackend::extract_last_hidden(uint32_t n_tokens, float *out_hidden)
{
	if (!has_head_ || !out_hidden || n_tokens == 0u)
		return -EINVAL;
	const bool glm5_head = cfg_.is_glm5();
	if ((!cfg_.has_mhc() || glm5_head) && !output_norm_w_ && !cfg_.is_bidirectional())
		return -EINVAL;
	if (cfg_.has_mhc() && !glm5_head && !hc_head_.valid)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || !hidden_buf_ || !x_norm_buf_)
		return -EINVAL;

	int rc = 0;
	if (cfg_.has_altup()) {
		rc = g3n_unembed(hidden_buf_, n_tokens, g3n_attn_buf_);
		if (rc == 0)
			rc = launch_output_norm(g3n_attn_buf_, 0u, x_norm_buf_, n_tokens);
	} else if (glm5_head) {
		rc = launch_mhc_mean_collapse(hidden_buf_, x_norm_buf_, n_tokens);
		if (rc == 0)
			rc = launch_rmsnorm(x_norm_buf_, 0u, output_norm_w_, x_norm_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
	} else if (cfg_.has_mhc()) {
		rc = run_mhc_pre_mix(hidden_buf_, 0u, hc_head_, n_tokens, x_norm_buf_, nullptr);
	} else {
		rc = cfg_.is_bidirectional()
		             ? run_enc_final_norm(n_tokens)
		             : launch_output_norm(hidden_buf_, 0u, x_norm_buf_, n_tokens);
	}
	if (rc != 0)
		return rc;

	rc = memcpy_async(out_hidden, x_norm_buf_,
	                  static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float),
	                  kHipMemcpyDeviceToHost);
	if (rc != 0)
		return rc;
	return sync();
}
int HipBackend::collapse_hc_hidden(const float *res_rows, uint32_t n_rows, float *d_model_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!res_rows || !d_model_out || n_rows == 0u)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();
	if (d == 0u || res_dim == 0u)
		return -EINVAL;
	if (!cfg_.has_mhc() && !cfg_.has_altup()) {
		std::memcpy(d_model_out, res_rows, static_cast<size_t>(n_rows) * d * sizeof(float));
		return 0;
	}
	if (!cfg_.has_altup() && !cfg_.is_glm5() && !hc_head_.valid)
		return -EINVAL;
	if (scratch_tokens_ == 0u || !x_norm_buf_ || (cfg_.has_altup() && !g3n_pred_buf_)) {
		const int rc = ensure_scratch(1u);
		if (rc != 0)
			return rc;
	}
	const uint32_t max_chunk = std::max<uint32_t>(1u, scratch_tokens_);
	for (uint32_t row0 = 0u; row0 < n_rows; row0 += max_chunk) {
		const uint32_t chunk = std::min(max_chunk, n_rows - row0);
		const size_t in_bytes = static_cast<size_t>(chunk) * res_dim * sizeof(float);
		const size_t out_bytes = static_cast<size_t>(chunk) * d * sizeof(float);
		int rc = ensure_scope_res_buf(in_bytes);
		if (rc != 0)
			return rc;
		rc = memcpy_async(scope_res_buf_, res_rows + static_cast<size_t>(row0) * res_dim,
		                  in_bytes, kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		if (cfg_.has_altup())
			rc = g3n_unembed(scope_res_buf_, chunk, g3n_attn_buf_);
		else if (cfg_.is_glm5())
			rc = launch_mhc_mean_collapse(scope_res_buf_, x_norm_buf_, chunk);
		else
			rc = run_mhc_pre_mix(scope_res_buf_, 0u, hc_head_, chunk, x_norm_buf_,
			                     nullptr);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = memcpy_async(d_model_out + static_cast<size_t>(row0) * d,
		                  cfg_.has_altup() ? g3n_attn_buf_ : x_norm_buf_, out_bytes,
		                  kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;
	}
	return 0;
}
int HipBackend::project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
                                         float *logits_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!d_model_rows || !logits_out || n_rows == 0u || !lm_head_.valid())
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t vocab = cfg_.vocab_size;
	const bool direct_hc = cfg_.has_mhc() && !cfg_.is_glm5();
	if (d == 0u || vocab == 0u)
		return -EINVAL;
	if (!direct_hc && !output_norm_w_)
		return -EINVAL;
	if (scratch_tokens_ == 0u || !x_norm_buf_ || !proj_buf_) {
		const int rc = ensure_scratch(1u);
		if (rc != 0)
			return rc;
	}
	const uint32_t max_chunk = std::max<uint32_t>(1u, scratch_tokens_);
	for (uint32_t row0 = 0u; row0 < n_rows; row0 += max_chunk) {
		const uint32_t chunk = std::min(max_chunk, n_rows - row0);
		const size_t in_bytes = static_cast<size_t>(chunk) * d * sizeof(float);
		const size_t logits_bytes = static_cast<size_t>(chunk) * vocab * sizeof(float);
		int rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
		rc = memcpy_async(proj_buf_, d_model_rows + static_cast<size_t>(row0) * d, in_bytes,
		                  kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		void *lm_in = proj_buf_;
		if (!direct_hc) {
			rc = launch_output_norm(proj_buf_, 0u, x_norm_buf_, chunk);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			lm_in = x_norm_buf_;
		}
		rc = launch_matmul(lm_in, chunk, lm_head_, nullptr, logits_buf_);
		if (rc == 0 && cfg_.has_logit_scale()) {
			rc = launch_vec_scale(logits_buf_, static_cast<uint64_t>(chunk) * vocab,
			                      cfg_.logit_scale);
		}
		if (rc == 0)
			rc = launch_final_logit_softcap(logits_buf_,
			                                static_cast<uint64_t>(chunk) * vocab);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = memcpy_async(logits_out + static_cast<size_t>(row0) * vocab, logits_buf_,
		                  logits_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;
	}
	return 0;
}
void HipBackend::clear_head_screen_weights()
{
	head_screen_ready_ = false;
	free_dev(hs_codes4_buf_);
	free_dev(hs_scales4_buf_);
	free_dev(hs_enorm4_buf_);
	free_dev(hs_codes2_buf_);
	free_dev(hs_scales2_buf_);
	free_dev(hs_enorm6_buf_);
}
void HipBackend::clear_head_screen_scratch()
{
	free_dev(hs_bmax_buf_);
	free_dev(hs_bub4_buf_);
	free_dev(hs_hot_flags_buf_);
	free_dev(hs_surv_flags_buf_);
	free_dev(hs_hot_ids_buf_);
	free_dev(hs_hot_cnt_buf_);
	free_dev(hs_hot_logits_buf_);
	free_dev(hs_compact_out_buf_);
	hs_scratch_tokens_ = 0u;
	hs_scratch_blocks_ = 0u;
	hs_scratch_hot_ = 0u;
}
int HipBackend::ensure_head_screen_scratch(uint32_t out_tokens, uint32_t B, uint32_t H)
{
	if (hs_bmax_buf_ != nullptr && out_tokens <= hs_scratch_tokens_ &&
	    B == hs_scratch_blocks_ && H == hs_scratch_hot_)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;
	clear_head_screen_scratch();

	const size_t mb = static_cast<size_t>(out_tokens) * static_cast<size_t>(B);
	const size_t mh = static_cast<size_t>(out_tokens) * static_cast<size_t>(H);
	hs_bmax_buf_ = alloc_dev(mb * sizeof(float));
	hs_bub4_buf_ = alloc_dev(mb * sizeof(float));
	hs_hot_flags_buf_ = alloc_dev(mb * sizeof(uint8_t));
	hs_surv_flags_buf_ = alloc_dev(mb * sizeof(uint8_t));
	hs_hot_ids_buf_ = alloc_dev(mh * sizeof(uint32_t));
	hs_hot_cnt_buf_ = alloc_dev(static_cast<size_t>(out_tokens) * sizeof(uint32_t));
	hs_hot_logits_buf_ = alloc_dev(mh * 128u * sizeof(float));
	hs_compact_out_buf_ = alloc_dev(static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow));
	if (!hs_bmax_buf_ || !hs_bub4_buf_ || !hs_hot_flags_buf_ || !hs_surv_flags_buf_ ||
	    !hs_hot_ids_buf_ || !hs_hot_cnt_buf_ || !hs_hot_logits_buf_ || !hs_compact_out_buf_) {
		clear_head_screen_scratch();
		return -ENOMEM;
	}
	hs_scratch_tokens_ = out_tokens;
	hs_scratch_blocks_ = B;
	hs_scratch_hot_ = H;
	return 0;
}
/*
 * load_model only records whether this backend should carry a HeadScreen index and where its LM head lives;
 * prepare_head_screen() builds it after the engine has placed every required allocation, so the optional index
 * only takes VRAM that is left over.
 */
void HipBackend::stage_head_screen(const ModelWeightManifest &manifest, const ModelStore &store)
{
	clear_head_screen_weights();
	hs_store_ = nullptr;
	if (head_screen_mode_ == HeadScreenMode::Off || experts_only_ || !has_head_ ||
	    !lm_head_.valid())
		return;
	/* MTP-only drafter backend: it never runs the full-vocab final_norm_and_lm_head_topk. */
	if (layers_.empty() && mtp_.loaded)
		return;
	if (cfg_.vocab_size == 0u || (cfg_.d_model % kHeadScreenGroupSize) != 0u)
		return;
	if (head_screen_mode_ == HeadScreenMode::Auto && cfg_.vocab_size < kHeadScreenMinVocab)
		return;
	if (!quant_registry_.supports_matmul_blocks(lm_head_.format))
		return;

	const TensorView *head_tv = (manifest.tied_lm_head && manifest.token_embd)
	                                    ? manifest.token_embd
	                                    : manifest.lm_head;
	if (!head_tv)
		return;
	hs_head_tv_ = *head_tv;
	hs_store_ = &store;
}
void HipBackend::prepare_head_screen(uint64_t reserve_bytes)
{
	const ModelStore *store = hs_store_;
	hs_store_ = nullptr;
	if (!store || head_screen_ready_ || head_screen_mode_ == HeadScreenMode::Off)
		return;

	const size_t V = static_cast<size_t>(cfg_.vocab_size);
	const size_t K = static_cast<size_t>(cfg_.d_model);
	const size_t est_bytes = (K / 8u) * V * sizeof(uint32_t) +
	                         (K / 128u) * V * sizeof(uint16_t) + V * sizeof(float) +
	                         (K / 16u) * V * sizeof(uint32_t) +
	                         (K / 128u) * V * sizeof(uint16_t) + V * sizeof(float);

	/* Leave the engine's lazily allocated scratch (reserve_bytes) plus slack free; without a free-memory query
	 * only an explicit --head-screen on builds it. */
	size_t free_b = 0u, total_b = 0u;
	const bool have_info = hip_ && hip_->hipMemGetInfo &&
	                       hip_->hipMemGetInfo(&free_b, &total_b) == kHipSuccess &&
	                       total_b > 0u;
	if (!have_info && head_screen_mode_ != HeadScreenMode::On)
		return;
	if (have_info) {
		const size_t slack = std::min<size_t>(total_b / 4u, 2048ull << 20);
		if (free_b < est_bytes + reserve_bytes + slack) {
			CINDER_LOG_WARN(log_component(),
			                "skipping HeadScreen index (%zu MiB) due to VRAM "
			                "headroom (%zu MiB free)",
			                est_bytes >> 20, free_b >> 20);
			return;
		}
	}

	active_store_ = store;
	WeightBundle head_wb{};
	int rc = materialize_weight_bundle(hs_head_tv_, head_wb);
	active_store_ = nullptr;
	if (rc != 0) {
		plane_scratch_.clear();
		return;
	}

	HeadScreenData hs;
	rc = build_head_screen(head_wb, cfg_.vocab_size, cfg_.d_model, hs);
	plane_scratch_.clear();
	plane_scratch_.shrink_to_fit();
	if (rc != 0) {
		CINDER_LOG_WARN(log_component(),
		                "HeadScreen build failed (rc=%d); using dense lm_head", rc);
		return;
	}

	auto upload_hs = [&](const auto &vec, void *&dst) -> bool {
		const size_t nb = vec.size() * sizeof(vec[0]);
		return upload_raw_dev_rc(vec.data(), nb, dst) == 0;
	};
	if (!upload_hs(hs.codes4, hs_codes4_buf_) || !upload_hs(hs.scales4, hs_scales4_buf_) ||
	    !upload_hs(hs.enorm4, hs_enorm4_buf_) || !upload_hs(hs.codes2, hs_codes2_buf_) ||
	    !upload_hs(hs.scales2, hs_scales2_buf_) || !upload_hs(hs.enorm6, hs_enorm6_buf_)) {
		clear_head_screen_weights();
		CINDER_LOG_WARN(log_component(),
		                "HeadScreen VRAM upload failed; using dense lm_head");
		return;
	}
	head_screen_ready_ = true;
}

} /* namespace cinder::hip_internal */
