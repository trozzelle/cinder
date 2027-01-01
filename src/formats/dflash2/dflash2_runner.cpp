/*
 * Cinder: formats/dflash2/dflash2_runner.cpp
 *
 * Single-pass parallel block-diffusion CPU reference runner for DFlash2.
 */

#include "formats/dflash2/internal/dflash2_internal.h"
#include "formats/dflash2_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace cinder
{
using namespace cinder::dflash2_detail;

int DFlash2CpuRunner::init(const DFlash2ModelStore &store, std::string *err,
                           uint32_t target_vocab_size)
{
	if (!store.is_open()) {
		set_err(err, "DFlash2ModelStore is not open");
		return -EINVAL;
	}
	return init(store.config(), store.weights(), err, target_vocab_size);
}

int DFlash2CpuRunner::init(const DFlash2Config &cfg, const DFlash2Weights &weights,
                           std::string *err, uint32_t target_vocab_size)
{
	initialized_ = false;
	kv_cache_.clear();
	kv_len_ = 0u;
	kv_cap_ = 0u;
	min_valid_kv_pos_ = 0u;

	if (cfg.hidden_size == 0u || cfg.intermediate_size == 0u || cfg.num_hidden_layers == 0u ||
	    cfg.num_attn_heads == 0u || cfg.num_kv_heads == 0u ||
	    (cfg.num_attn_heads % cfg.num_kv_heads) != 0u || cfg.head_dim == 0u ||
	    (cfg.head_dim % 2u) != 0u || cfg.sliding_window == 0u || cfg.block_size < 2u ||
	    cfg.conv_kernel_size == 0u || cfg.conv_group_size == 0u ||
	    cfg.conv_kernel_size > cfg.block_size || cfg.target_layer_ids.empty() ||
	    weights.target_hidden_size == 0u) {
		set_err(err, "invalid DFlash2Config or target_hidden_size for DFlash2CpuRunner");
		return -EINVAL;
	}
	if (!std::isfinite(cfg.rms_eps) || cfg.rms_eps <= 0.0f || !std::isfinite(cfg.rope_theta) ||
	    cfg.rope_theta <= 0.0f) {
		set_err(err, "DFlash2Config rms_eps and rope_theta must be positive and finite");
		return -EINVAL;
	}
	if (cfg.mask_token_id < 0) {
		set_err(err, "DFlash2Config mask_token_id must be non-negative");
		return -EINVAL;
	}

	/* All per-row dimensions are consumed as uint32_t by the compute kernels. */
	constexpr size_t kMaxDim = std::numeric_limits<uint32_t>::max();
	const size_t H = cfg.hidden_size;
	const size_t I = cfg.intermediate_size;
	const size_t n_taps = cfg.target_layer_ids.size();
	const size_t n_groups = cfg.conv_groups();
	const size_t conv_taps = cfg.conv_kernel_size;
	size_t q_dim = 0u, kv_dim = 0u, fc_in = 0u, conv_rows = 0u, conv_base_elems = 0u;
	size_t fc_elems = 0u, q_elems = 0u, kv_elems = 0u, mlp_elems = 0u, conv_proj_elems = 0u;
	const bool dims_ok = checked_mul(cfg.num_attn_heads, cfg.head_dim, q_dim) &&
	                     checked_mul(cfg.num_kv_heads, cfg.head_dim, kv_dim) &&
	                     checked_mul(n_taps, weights.target_hidden_size, fc_in) &&
	                     checked_mul(2u * conv_taps, n_groups, conv_rows) &&
	                     checked_mul(2u * conv_taps, H, conv_base_elems) && q_dim <= kMaxDim &&
	                     kv_dim <= kMaxDim && fc_in <= kMaxDim && conv_rows <= kMaxDim &&
	                     checked_mul(H, fc_in, fc_elems) && checked_mul(q_dim, H, q_elems) &&
	                     checked_mul(kv_dim, H, kv_elems) && checked_mul(I, H, mlp_elems) &&
	                     checked_mul(conv_rows, H, conv_proj_elems);
	if (!dims_ok) {
		set_err(err, "DFlash2Config dimensions overflow 32-bit kernel indexing");
		return -EINVAL;
	}

	auto bad_opt = [](const std::vector<float> &v, size_t n) {
		return !v.empty() && v.size() != n;
	};
	/* A DFlashGroupedConv is a pair: both tensors, exactly sized, or neither. */
	auto bad_conv = [&](const std::vector<float> &base, const std::vector<float> &proj) {
		if (base.empty() && proj.empty())
			return false;
		return base.size() != conv_base_elems || proj.size() != conv_proj_elems;
	};

	if (weights.fc_w.size() != fc_elems || bad_opt(weights.fc_b, H) ||
	    weights.hidden_norm_w.size() != H || weights.norm_w.size() != H ||
	    weights.layers.size() != cfg.num_hidden_layers) {
		set_err(err, "DFlash2Weights dimension mismatch");
		return -EINVAL;
	}

	for (uint32_t l = 0u; l < cfg.num_hidden_layers; l++) {
		const DFlash2LayerWeights &lw = weights.layers[l];
		if (lw.input_layernorm_w.size() != H || lw.post_attention_layernorm_w.size() != H ||
		    lw.q_proj_w.size() != q_elems || lw.k_proj_w.size() != kv_elems ||
		    lw.v_proj_w.size() != kv_elems || lw.o_proj_w.size() != q_elems ||
		    lw.gate_proj_w.size() != mlp_elems || lw.up_proj_w.size() != mlp_elems ||
		    lw.down_proj_w.size() != mlp_elems) {
			set_err(err, "DFlash2LayerWeights dimension mismatch at layer " +
			                     std::to_string(l));
			return -EINVAL;
		}
		if (bad_opt(lw.q_norm_w, cfg.head_dim) || bad_opt(lw.k_norm_w, cfg.head_dim) ||
		    bad_opt(lw.q_bias, q_dim) || bad_opt(lw.k_bias, kv_dim) ||
		    bad_opt(lw.v_bias, kv_dim) || bad_opt(lw.o_bias, H) ||
		    bad_conv(lw.attn_conv_base_kernel, lw.attn_conv_kernel_proj_w) ||
		    bad_conv(lw.mlp_conv_base_kernel, lw.mlp_conv_kernel_proj_w)) {
			set_err(err, "DFlash2LayerWeights optional tensor size mismatch at layer " +
			                     std::to_string(l));
			return -EINVAL;
		}
	}

	if (weights.has_selector) {
		if (cfg.selector_rank == 0u || cfg.selector_top_k == 0u ||
		    weights.selector.hidden_projection_w.size() !=
		            static_cast<size_t>(cfg.selector_rank) * H ||
		    weights.selector.predecessor_codebook.empty() ||
		    weights.selector.predecessor_codebook.size() !=
		            weights.selector.successor_codebook.size() ||
		    (weights.selector.predecessor_codebook.size() % cfg.selector_rank) != 0u) {
			set_err(err, "invalid DFlash2SelectorWeights dimensions");
			return -EINVAL;
		}
	}

	/* Vocabulary: config, then embed_tokens, lm_head, selector, then the caller fallback. */
	uint64_t vocab = cfg.vocab_size;
	if (vocab == 0u && !weights.embed_tokens_w.empty())
		vocab = weights.embed_tokens_w.size() / H;
	if (vocab == 0u && !weights.lm_head_w.empty())
		vocab = weights.lm_head_w.size() / H;
	if (vocab == 0u && weights.has_selector)
		vocab = weights.selector.predecessor_codebook.size() / cfg.selector_rank;
	if (vocab == 0u)
		vocab = target_vocab_size;
	if (vocab == 0u) {
		set_err(err, "DFlash2 vocab_size is unknown: config, weights and target_vocab_size "
		             "all lack it");
		return -EINVAL;
	}
	if (vocab > kMaxDFlash2Vocab) {
		set_err(err, "DFlash2 vocab_size exceeds INT32_MAX");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(cfg.mask_token_id) >= vocab) {
		set_err(err, "DFlash2Config mask_token_id must be < vocab_size");
		return -EINVAL;
	}
	if ((!weights.embed_tokens_w.empty() && weights.embed_tokens_w.size() != vocab * H) ||
	    (!weights.lm_head_w.empty() && weights.lm_head_w.size() != vocab * H)) {
		set_err(err,
		        "DFlash2 embed_tokens/lm_head size mismatches vocab_size * hidden_size");
		return -EINVAL;
	}

	/* Keep rollback margin beyond sliding_window so rollback_kv() never reads overwritten slots. */
	const size_t rollback_margin = std::max<size_t>(cfg.block_size, 32u);
	const size_t kv_cap = static_cast<size_t>(cfg.sliding_window) + rollback_margin;
	size_t cache_elems = 0u;
	if (!checked_mul(kv_cap, kv_dim, cache_elems)) {
		set_err(err, "DFlash2 KV cache size overflow");
		return -EINVAL;
	}

	cfg_ = cfg;
	weights_ = weights;
	if (cfg_.target_hidden_size == 0u)
		cfg_.target_hidden_size = weights_.target_hidden_size;
	cfg_.vocab_size = static_cast<uint32_t>(vocab);

	kv_cap_ = kv_cap;
	kv_cache_.resize(cfg_.num_hidden_layers);
	for (LayerKvCache &lc : kv_cache_) {
		lc.k.assign(cache_elems, 0.0f);
		lc.v.assign(cache_elems, 0.0f);
	}

	initialized_ = true;
	return 0;
}

void DFlash2CpuRunner::reset()
{
	kv_len_ = 0u;
	min_valid_kv_pos_ = 0u;
	for (LayerKvCache &lc : kv_cache_) {
		std::fill(lc.k.begin(), lc.k.end(), 0.0f);
		std::fill(lc.v.begin(), lc.v.end(), 0.0f);
	}
}

int DFlash2CpuRunner::rollback_kv(size_t new_kv_len, std::string *err)
{
	if (!initialized_) {
		set_err(err, "DFlash2CpuRunner is not initialized");
		return -EINVAL;
	}
	if (new_kv_len == 0u) {
		/* An empty cache needs no retained context: the ring is logically fresh. */
		kv_len_ = 0u;
		min_valid_kv_pos_ = 0u;
		return 0;
	}
	if (new_kv_len > kv_len_) {
		set_err(err, "cannot rollback KV cache forward past current length");
		return -ERANGE;
	}
	const size_t oldest_needed =
		(new_kv_len > cfg_.sliding_window) ? (new_kv_len - cfg_.sliding_window) : 0u;
	if (oldest_needed < min_valid_kv_pos_) {
		set_err(err, "rollback_kv exceeded ring-buffer rollback margin");
		return -ERANGE;
	}
	kv_len_ = new_kv_len;
	return 0;
}

int DFlash2CpuRunner::draft_block(int32_t anchor_token, const float *target_taps,
                                  size_t n_tap_tokens, uint32_t pos, const EmbedFn &embed_fn,
                                  const HeadFn &head_fn, std::vector<int32_t> &out_tokens,
                                  std::vector<float> *out_logits, std::string *err)
{
	if (!initialized_) {
		set_err(err, "DFlash2CpuRunner is not initialized");
		return -EINVAL;
	}
	if (n_tap_tokens > 0u && !target_taps) {
		set_err(err, "target_taps is null with n_tap_tokens > 0");
		return -EINVAL;
	}

	const uint32_t B = cfg_.block_size;
	const uint32_t H = cfg_.hidden_size;
	const uint32_t I = cfg_.intermediate_size;
	const uint32_t n_head = cfg_.num_attn_heads;
	const uint32_t n_kv = cfg_.num_kv_heads;
	const uint32_t hd = cfg_.head_dim;
	const uint32_t q_dim = n_head * hd;
	const uint32_t kv_dim = n_kv * hd;
	const uint32_t gqa_g = n_head / n_kv;
	const uint32_t V = cfg_.vocab_size;

	/*
	 * Validate every call-dependent precondition up front. No state (kv_cache_,
	 * kv_len_, min_valid_kv_pos_) is mutated until all layers, the head and the
	 * finite-logit check have succeeded, so a failed call leaves the runner intact.
	 */
	constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
	if (anchor_token < 0 || static_cast<uint64_t>(anchor_token) >= V) {
		set_err(err, "anchor_token out of range for DFlash2 vocab_size");
		return -EINVAL;
	}
	if (!embed_fn && weights_.embed_tokens_w.empty()) {
		set_err(err, "no embed_fn or internal embed_tokens_w available");
		return -EINVAL;
	}
	if (!head_fn && weights_.lm_head_w.empty()) {
		set_err(err, "no head_fn or internal lm_head_w available");
		return -EINVAL;
	}
	if (weights_.has_selector &&
	    V > weights_.selector.predecessor_codebook.size() / cfg_.selector_rank) {
		set_err(err, "DFlash2 selector codebook smaller than vocab_size");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(n_tap_tokens) > kMaxU32 ||
	    static_cast<uint64_t>(pos) + B > kMaxU32 ||
	    static_cast<uint64_t>(kv_len_) + n_tap_tokens > kMaxU32) {
		set_err(err, "DFlash2 draft_block position or tap count exceeds 32-bit range");
		return -EINVAL;
	}

	/* 1. Embed [anchor_token, mask_token_id, ..., mask_token_id] */
	std::vector<int32_t> blk_tokens(B, cfg_.mask_token_id);
	blk_tokens[0] = anchor_token;
	std::vector<float> x(static_cast<size_t>(B) * H, 0.0f);
	if (embed_fn) {
		embed_fn(blk_tokens.data(), B, x.data());
	} else {
		for (uint32_t b = 0u; b < B; b++) {
			std::memcpy(x.data() + static_cast<size_t>(b) * H,
			            weights_.embed_tokens_w.data() +
			                    static_cast<size_t>(blk_tokens[b]) * H,
			            static_cast<size_t>(H) * sizeof(float));
		}
	}

	const size_t base_kv_len = kv_len_;
	const size_t new_kv_len = base_kv_len + n_tap_tokens;
	/* Only the newest kv_cap_ taps can survive in the ring; older ones are never read. */
	const size_t skip_taps = (n_tap_tokens > kv_cap_) ? (n_tap_tokens - kv_cap_) : 0u;
	const size_t n_stage = n_tap_tokens - skip_taps;
	const size_t stage_first = base_kv_len + skip_taps; /* absolute position of staged row 0 */

	/* 2. Project and normalize target taps -> ctx_proj [n_stage, H] */
	std::vector<float> ctx_proj;
	if (n_stage > 0u) {
		const size_t fc_in = cfg_.target_layer_ids.size() * weights_.target_hidden_size;
		std::vector<float> ctx_raw(n_stage * H, 0.0f);
		linear_rows(target_taps + skip_taps * fc_in, weights_.fc_w,
		            weights_.fc_b.empty() ? nullptr : &weights_.fc_b,
		            static_cast<uint32_t>(n_stage), H, static_cast<uint32_t>(fc_in),
		            ctx_raw.data());
		ctx_proj.resize(n_stage * H, 0.0f);
		rmsnorm_rows(ctx_raw.data(), weights_.hidden_norm_w.data(), ctx_proj.data(),
		             static_cast<uint32_t>(n_stage), H, cfg_.rms_eps);
	}

	const size_t win_start =
		(new_kv_len > cfg_.sliding_window) ? (new_kv_len - cfg_.sliding_window) : 0u;
	const size_t win_len = new_kv_len - win_start;
	const size_t total_kv = win_len + B;
	const float attn_scale = 1.0f / std::sqrtf(static_cast<float>(hd));

	std::vector<float> x_norm(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> q_blk(static_cast<size_t>(B) * q_dim, 0.0f);
	std::vector<float> k_blk(static_cast<size_t>(B) * kv_dim, 0.0f);
	std::vector<float> v_blk(static_cast<size_t>(B) * kv_dim, 0.0f);
	/* Staged tap K/V rows per layer: committed to kv_cache_ only after full success. */
	const size_t stage_layer_elems = n_stage * kv_dim;
	std::vector<float> stage_k(static_cast<size_t>(cfg_.num_hidden_layers) * stage_layer_elems,
	                           0.0f);
	std::vector<float> stage_v(stage_k.size(), 0.0f);
	std::vector<float> attn_out(static_cast<size_t>(B) * q_dim, 0.0f);
	std::vector<float> attn_proj(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> h_norm(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> gate_buf(static_cast<size_t>(B) * I, 0.0f);
	std::vector<float> up_buf(static_cast<size_t>(B) * I, 0.0f);
	std::vector<float> mlp_out(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> scores(total_kv, 0.0f);

	/* DFlashGroupedConv scratch: the per-position kernel deltas of both sides and the two filtered blocks. */
	const uint32_t conv_taps = cfg_.conv_kernel_size;
	const uint32_t conv_groups = cfg_.conv_groups();
	std::vector<float> conv_coeffs(static_cast<size_t>(B) * 2u * conv_taps * conv_groups, 0.0f);
	std::vector<float> x_conv(static_cast<size_t>(B) * H, 0.0f);
	std::vector<float> conv_out(static_cast<size_t>(B) * H, 0.0f);

	/* 3. N sliding-window GQA transformer layers */
	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		const DFlash2LayerWeights &lw = weights_.layers[l];
		const LayerKvCache &lc = kv_cache_[l];
		float *sk = stage_k.data() + static_cast<size_t>(l) * stage_layer_elems;
		float *sv = stage_v.data() + static_cast<size_t>(l) * stage_layer_elems;

		/* Project target tap context KV into this layer's staging rows (RoPE'd K). */
		if (n_stage > 0u) {
			linear_rows(ctx_proj.data(), lw.k_proj_w,
			            lw.k_bias.empty() ? nullptr : &lw.k_bias,
			            static_cast<uint32_t>(n_stage), kv_dim, H, sk);
			linear_rows(ctx_proj.data(), lw.v_proj_w,
			            lw.v_bias.empty() ? nullptr : &lw.v_bias,
			            static_cast<uint32_t>(n_stage), kv_dim, H, sv);
			for (size_t s = 0u; s < n_stage; s++) {
				const uint32_t kv_pos = static_cast<uint32_t>(stage_first + s);
				float *kt = sk + s * kv_dim;
				for (uint32_t kh = 0u; kh < n_kv; kh++) {
					float *kh_p = kt + static_cast<size_t>(kh) * hd;
					if (!lw.k_norm_w.empty())
						rmsnorm_vec(kh_p, lw.k_norm_w.data(), kh_p, hd,
						            cfg_.rms_eps);
					apply_rope_neox(kh_p, hd, kv_pos, cfg_.rope_theta);
				}
			}
		}

		/* Context K/V row for absolute position p: staged if new this call, else ring slot. */
		auto ctx_k_row = [&](size_t p) -> const float * {
			return (p >= stage_first) ? sk + (p - stage_first) * kv_dim
			                          : lc.k.data() + (p % kv_cap_) * kv_dim;
		};
		auto ctx_v_row = [&](size_t p) -> const float * {
			return (p >= stage_first) ? sv + (p - stage_first) * kv_dim
			                          : lc.v.data() + (p % kv_cap_) * kv_dim;
		};

		const bool attn_conv = !lw.attn_conv_kernel_proj_w.empty();
		const bool mlp_conv = !lw.mlp_conv_kernel_proj_w.empty();

		/* Block Q, K, V of the input filtered by the attention conv (DFlashGroupedConv.prepare, side 0) */
		rmsnorm_rows(x.data(), lw.input_layernorm_w.data(), x_norm.data(), B, H,
		             cfg_.rms_eps);
		const float *attn_in = x_norm.data();
		if (attn_conv) {
			dflash2_conv_coefficients(x_norm.data(), B, H, conv_taps, conv_groups,
			                          lw.attn_conv_kernel_proj_w.data(),
			                          conv_coeffs.data());
			dflash2_conv_apply(x_norm.data(), B, H, cfg_.conv_group_size, conv_taps,
			                   lw.attn_conv_base_kernel.data(), conv_coeffs.data(), 0u,
			                   x_conv.data());
			attn_in = x_conv.data();
		}
		linear_rows(attn_in, lw.q_proj_w, lw.q_bias.empty() ? nullptr : &lw.q_bias, B,
		            q_dim, H, q_blk.data());
		linear_rows(attn_in, lw.k_proj_w, lw.k_bias.empty() ? nullptr : &lw.k_bias, B,
		            kv_dim, H, k_blk.data());
		linear_rows(attn_in, lw.v_proj_w, lw.v_bias.empty() ? nullptr : &lw.v_bias, B,
		            kv_dim, H, v_blk.data());

		for (uint32_t b = 0u; b < B; b++) {
			const uint32_t b_pos = pos + b;
			float *qb = q_blk.data() + static_cast<size_t>(b) * q_dim;
			for (uint32_t qh = 0u; qh < n_head; qh++) {
				float *qh_p = qb + static_cast<size_t>(qh) * hd;
				if (!lw.q_norm_w.empty())
					rmsnorm_vec(qh_p, lw.q_norm_w.data(), qh_p, hd,
					            cfg_.rms_eps);
				apply_rope_neox(qh_p, hd, b_pos, cfg_.rope_theta);
			}
			float *kb = k_blk.data() + static_cast<size_t>(b) * kv_dim;
			for (uint32_t kh = 0u; kh < n_kv; kh++) {
				float *kh_p = kb + static_cast<size_t>(kh) * hd;
				if (!lw.k_norm_w.empty())
					rmsnorm_vec(kh_p, lw.k_norm_w.data(), kh_p, hd,
					            cfg_.rms_eps);
				apply_rope_neox(kh_p, hd, b_pos, cfg_.rope_theta);
			}
		}

		/*
		 * Sliding-window GQA over the cached context KV plus the block KV: the whole block (bidirectional) or,
		 * with is_causal, only the block rows [0, b].
		 */
		for (uint32_t b = 0u; b < B; b++) {
			const size_t ctx_end = win_len + static_cast<size_t>(b) + 1u;
			const size_t ctx_skip =
				(cfg_.sliding_window > 0u && ctx_end > cfg_.sliding_window)
					? std::min(win_len, ctx_end - cfg_.sliding_window)
					: 0u;
			const size_t row_win_start = win_start + ctx_skip;
			const size_t row_win_len = win_len - ctx_skip;
			const size_t total_b =
				row_win_len + (cfg_.is_causal ? static_cast<size_t>(b) + 1u
			                                      : static_cast<size_t>(B));
			const float *qb = q_blk.data() + static_cast<size_t>(b) * q_dim;
			float *ob = attn_out.data() + static_cast<size_t>(b) * q_dim;
			for (uint32_t qh = 0u; qh < n_head; qh++) {
				const uint32_t kh = qh / gqa_g;
				const float *qh_p = qb + static_cast<size_t>(qh) * hd;

				float max_s = -std::numeric_limits<float>::infinity();
				for (size_t idx = 0u; idx < total_b; idx++) {
					const float *k_ptr =
						(idx < row_win_len)
							? ctx_k_row(row_win_start + idx)
							: k_blk.data() +
								  (idx - row_win_len) * kv_dim;
					k_ptr += static_cast<size_t>(kh) * hd;
					double dot = 0.0;
					for (uint32_t d = 0u; d < hd; d++)
						dot += static_cast<double>(qh_p[d]) *
						       static_cast<double>(k_ptr[d]);
					const float s = static_cast<float>(dot) * attn_scale;
					scores[idx] = s;
					if (s > max_s)
						max_s = s;
				}

				double sum_exp = 0.0;
				for (size_t idx = 0u; idx < total_b; idx++) {
					const float e = std::expf(scores[idx] - max_s);
					scores[idx] = e;
					sum_exp += static_cast<double>(e);
				}
				const float inv_sum =
					(sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;

				float *oh_p = ob + static_cast<size_t>(qh) * hd;
				std::fill(oh_p, oh_p + hd, 0.0f);
				for (size_t idx = 0u; idx < total_b; idx++) {
					const float p = scores[idx] * inv_sum;
					const float *v_ptr =
						(idx < row_win_len)
							? ctx_v_row(row_win_start + idx)
							: v_blk.data() +
								  (idx - row_win_len) * kv_dim;
					v_ptr += static_cast<size_t>(kh) * hd;
					for (uint32_t d = 0u; d < hd; d++)
						oh_p[d] += p * v_ptr[d];
				}
			}
		}

		linear_rows(attn_out.data(), lw.o_proj_w, lw.o_bias.empty() ? nullptr : &lw.o_bias,
		            B, H, q_dim, attn_proj.data());
		/* The same conv filters the sublayer output with the side-1 deltas of its projection (finish) */
		const float *attn_delta = attn_proj.data();
		if (attn_conv) {
			dflash2_conv_apply(attn_proj.data(), B, H, cfg_.conv_group_size, conv_taps,
			                   lw.attn_conv_base_kernel.data(), conv_coeffs.data(), 1u,
			                   conv_out.data());
			attn_delta = conv_out.data();
		}
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += attn_delta[i];

		/* SwiGLU MLP between the two sides of its own conv, then the residual */
		rmsnorm_rows(x.data(), lw.post_attention_layernorm_w.data(), h_norm.data(), B, H,
		             cfg_.rms_eps);
		const float *mlp_in = h_norm.data();
		if (mlp_conv) {
			dflash2_conv_coefficients(h_norm.data(), B, H, conv_taps, conv_groups,
			                          lw.mlp_conv_kernel_proj_w.data(),
			                          conv_coeffs.data());
			dflash2_conv_apply(h_norm.data(), B, H, cfg_.conv_group_size, conv_taps,
			                   lw.mlp_conv_base_kernel.data(), conv_coeffs.data(), 0u,
			                   x_conv.data());
			mlp_in = x_conv.data();
		}
		linear_rows(mlp_in, lw.gate_proj_w, nullptr, B, I, H, gate_buf.data());
		linear_rows(mlp_in, lw.up_proj_w, nullptr, B, I, H, up_buf.data());
		for (size_t i = 0u; i < gate_buf.size(); i++)
			gate_buf[i] = silu_f32(gate_buf[i]) * up_buf[i];
		linear_rows(gate_buf.data(), lw.down_proj_w, nullptr, B, H, I, mlp_out.data());
		const float *mlp_delta = mlp_out.data();
		if (mlp_conv) {
			dflash2_conv_apply(mlp_out.data(), B, H, cfg_.conv_group_size, conv_taps,
			                   lw.mlp_conv_base_kernel.data(), conv_coeffs.data(), 1u,
			                   conv_out.data());
			mlp_delta = conv_out.data();
		}
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += mlp_delta[i];
	}

	/* 4. Final RMSNorm */
	std::vector<float> out_hidden(static_cast<size_t>(B) * H, 0.0f);
	rmsnorm_rows(x.data(), weights_.norm_w.data(), out_hidden.data(), B, H, cfg_.rms_eps);

	/* 5. Project logits for positions 1 .. B - 1 */
	const uint32_t n_draft = B - 1u;
	std::vector<float> logits(static_cast<size_t>(n_draft) * V, 0.0f);
	const float *draft_hidden = out_hidden.data() + H; /* skip anchor row 0 */
	if (head_fn)
		head_fn(draft_hidden, n_draft, logits.data());
	else
		linear_rows(draft_hidden, weights_.lm_head_w, nullptr, n_draft, V, H,
		            logits.data());

	for (float v : logits) {
		if (!std::isfinite(v)) {
			set_err(err, "non-finite logit produced by DFlash2CpuRunner");
			return -ERANGE;
		}
	}

	/* Every fallible step succeeded: commit staged tap K/V rows, kv_len_ and the watermark. */
	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; l++) {
		LayerKvCache &lc = kv_cache_[l];
		const size_t layer_off = static_cast<size_t>(l) * stage_layer_elems;
		for (size_t s = 0u; s < n_stage; s++) {
			const size_t slot = (stage_first + s) % kv_cap_;
			std::memcpy(lc.k.data() + slot * kv_dim,
			            stage_k.data() + layer_off + s * kv_dim,
			            kv_dim * sizeof(float));
			std::memcpy(lc.v.data() + slot * kv_dim,
			            stage_v.data() + layer_off + s * kv_dim,
			            kv_dim * sizeof(float));
		}
	}
	kv_len_ = new_kv_len;
	if (new_kv_len > kv_cap_)
		min_valid_kv_pos_ = std::max(min_valid_kv_pos_, new_kv_len - kv_cap_);

	if (out_logits)
		*out_logits = logits;

	/*
	 * 6. CandidateSelector.greedy_path: walk the draft positions in order, seeded by the anchor token. Each position
	 * keeps its K highest raw backbone logits (descending, lower token id first on ties) and picks the candidate c
	 * maximising logit[c] + sum_r predecessor_codebook[pred][r] * hidden_projection(h_p)[r] * successor_codebook[c][r]
	 * (the lowest-ranked one on ties); the pick is the predecessor of the next position.
	 */
	out_tokens.resize(n_draft);
	if (!weights_.has_selector || cfg_.selector_rank == 0u) {
		for (uint32_t p = 0u; p < n_draft; p++) {
			const float *row = logits.data() + static_cast<size_t>(p) * V;
			uint32_t best = 0u;
			for (uint32_t v = 1u; v < V; v++) {
				if (row[v] > row[best])
					best = v;
			}
			out_tokens[p] = static_cast<int32_t>(best);
		}
		return 0;
	}

	const uint32_t R = cfg_.selector_rank;
	const uint32_t K = std::min(cfg_.selector_top_k, V);

	std::vector<float> proj_h(static_cast<size_t>(n_draft) * R, 0.0f);
	linear_rows(draft_hidden, weights_.selector.hidden_projection_w, nullptr, n_draft, R, H,
	            proj_h.data());

	std::vector<uint32_t> order(V);
	/* anchor_token < V <= sel_vocab was validated up front; never clamped. */
	uint32_t pred = static_cast<uint32_t>(anchor_token);
	for (uint32_t p = 0u; p < n_draft; p++) {
		const float *row = logits.data() + static_cast<size_t>(p) * V;
		const float *hp = proj_h.data() + static_cast<size_t>(p) * R;
		std::iota(order.begin(), order.end(), 0u);
		std::partial_sort(order.begin(), order.begin() + K, order.end(),
		                  [row](uint32_t a, uint32_t b) {
					  if (row[a] != row[b])
						  return row[a] > row[b];
					  return a < b;
				  });

		const float *pr = weights_.selector.predecessor_codebook.data() +
		                  static_cast<size_t>(pred) * R;
		uint32_t best_tok = order[0];
		float best_score = -std::numeric_limits<float>::infinity();
		for (uint32_t j = 0u; j < K; j++) {
			const uint32_t tok = order[j];
			const float *su = weights_.selector.successor_codebook.data() +
			                  static_cast<size_t>(tok) * R;
			double transition = 0.0;
			for (uint32_t r = 0u; r < R; r++)
				transition += static_cast<double>(pr[r]) *
				              static_cast<double>(hp[r]) *
				              static_cast<double>(su[r]);
			const float score = row[tok] + static_cast<float>(transition);
			if (score > best_score) {
				best_score = score;
				best_tok = tok;
			}
		}
		out_tokens[p] = static_cast<int32_t>(best_tok);
		pred = best_tok;
	}

	return 0;
}

} /* namespace cinder */
