/*
 * Cinder: engine/dflash2_model.h
 *
 * Native parallel block-diffusion DFlash2 drafter contracts, config.json parser,
 * SafetensorsHfArchive-backed model store (ADR 0002 compliant, zero WeightFormat::*
 * references), and CPU reference runner. The architecture follows the published
 * DFlash2 reference (modeling_dflash2.py of NVIDIA/Model-Optimizer, checkpoint
 * RadixArk/Qwen4-35B-A3B-Dflash2): target tap projection, sliding-window GQA
 * layers with KV rollback, a linear two-sided DFlashGroupedConv around every
 * attention and MLP sublayer, and a CandidateSelector whose greedy walk is
 * seeded by the anchor token.
 */
#ifndef CINDER_ENGINE_DFLASH2_MODEL_H
#define CINDER_ENGINE_DFLASH2_MODEL_H

#include "base/json.h"
#include "formats/safetensors_hf.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cinder {

struct DFlash2Config {
	uint32_t              hidden_size        = 0u;
	uint32_t              intermediate_size  = 0u;
	uint32_t              num_hidden_layers  = 0u;
	uint32_t              num_attn_heads     = 0u;
	uint32_t              num_kv_heads       = 0u;
	uint32_t              head_dim           = 0u;
	uint32_t              sliding_window     = 2048u;
	uint32_t              block_size         = 8u;
	int32_t               mask_token_id      = -1;
	uint32_t              conv_kernel_size   = 2u;
	uint32_t              conv_group_size    = 16u;
	uint32_t              selector_rank      = 256u;
	uint32_t              selector_top_k     = 16u;
	float                 rms_eps            = 1e-6f;
	float                 rope_theta         = 10000000.0f;
	uint32_t              vocab_size         = 0u;
	uint32_t              target_hidden_size = 0u;
	std::vector<uint32_t> target_layer_ids;

	/*
	 * Block attention mask. false (default) = bidirectional: every draft row attends to the whole block; true = row b
	 * attends to the block rows [0, b] only. The sliding-window context is always fully visible. Read from the first
	 * non-null of dflash_config.causal, text_config.is_causal, then the top-level is_causal of config.json.
	 */
	bool                  is_causal          = false;

	uint32_t kv_group_size() const
	{
		return (num_kv_heads > 0u) ? (num_attn_heads / num_kv_heads) : 0u;
	}

	uint32_t conv_groups() const
	{
		if (conv_group_size == 0u || hidden_size == 0u)
			return 0u;
		const uint64_t n = (static_cast<uint64_t>(hidden_size) + conv_group_size - 1u) /
				   conv_group_size;
		return static_cast<uint32_t>(n);
	}
};

/* Parse DFlash2DraftModel config.json from an already-parsed JsonValue object. */
int parse_dflash2_config_json(const JsonValue &root,
			      DFlash2Config &out,
			      std::string *err = nullptr);

/* Parse DFlash2DraftModel config.json from a checkpoint directory or JSON file path. */
int parse_dflash2_config(const std::string &dir,
			 DFlash2Config &out,
			 std::string *err = nullptr);

/* Probe safetensors headers in `dir` to report whether the checkpoint ships its own embed_tokens / lm_head. */
void dflash2_probe_own_tables(const std::string &dir, bool &has_embed, bool &has_head);

struct DFlash2LayerWeights {
	std::vector<float> input_layernorm_w;          /* [hidden_size] */
	std::vector<float> post_attention_layernorm_w; /* [hidden_size] */
	std::vector<float> q_proj_w;                   /* [num_attn_heads * head_dim, hidden_size] */
	std::vector<float> k_proj_w;                   /* [num_kv_heads * head_dim, hidden_size] */
	std::vector<float> v_proj_w;                   /* [num_kv_heads * head_dim, hidden_size] */
	std::vector<float> o_proj_w;                   /* [hidden_size, num_attn_heads * head_dim] */
	std::vector<float> q_bias;                     /* optional [num_attn_heads * head_dim] */
	std::vector<float> k_bias;                     /* optional [num_kv_heads * head_dim] */
	std::vector<float> v_bias;                     /* optional [num_kv_heads * head_dim] */
	std::vector<float> o_bias;                     /* optional [hidden_size] */
	std::vector<float> q_norm_w;                   /* optional [head_dim] */
	std::vector<float> k_norm_w;                   /* optional [head_dim] */
	/*
	 * DFlashGroupedConv around the attention (attention_conv) and the MLP (mlp_conv), each present as a pair or not at
	 * all (empty = no convolution):
	 *   *_conv_base_kernel:   [2, conv_kernel_size, hidden_size]; side 0 filters the sublayer input, side 1 its output
	 *   *_conv_kernel_proj_w: [2 * conv_kernel_size * conv_groups, hidden_size]; no bias
	 */
	std::vector<float> attn_conv_base_kernel;
	std::vector<float> attn_conv_kernel_proj_w;
	std::vector<float> mlp_conv_base_kernel;
	std::vector<float> mlp_conv_kernel_proj_w;
	std::vector<float> gate_proj_w;                /* [intermediate_size, hidden_size] */
	std::vector<float> up_proj_w;                  /* [intermediate_size, hidden_size] */
	std::vector<float> down_proj_w;                /* [hidden_size, intermediate_size] */
};

struct DFlash2SelectorWeights {
	std::vector<float> hidden_projection_w;        /* [selector_rank, hidden_size] */
	std::vector<float> predecessor_codebook;       /* [vocab_size, selector_rank] */
	std::vector<float> successor_codebook;         /* [vocab_size, selector_rank] */
};

/*
 * DFlashGroupedConv of one draft block of `rows` consecutive positions (hidden channels in groups of group_size, the
 * last group possibly ragged; taps never cross the block start). `dflash2_conv_coefficients` projects the sublayer input
 * into the per-position kernel deltas of both sides, `dflash2_conv_apply` filters one side of a sublayer input (side 0)
 * or output (side 1):
 *
 *   coeffs[r][s][k][g] = sum_h kernel_proj_w[(s * taps + k) * groups + g][h] * x_in[r][h]
 *   out[t][c]          = sum_{k = 0 .. min(taps - 1, t)} (base[side][k][c] + coeffs[t][side][k][c / group_size])
 *                                                         * x[t - k][c]
 *
 * Linear (no softmax). With the identity initialisation (base[side][0][c] = 1, every other tap and the projection 0)
 * both sides return their input unchanged. groups = ceil(hidden / group_size); out must not alias x.
 */
void dflash2_conv_coefficients(const float *x_in,
			       uint32_t rows,
			       uint32_t hidden,
			       uint32_t taps,
			       uint32_t groups,
			       const float *kernel_proj_w,
			       float *coeffs);
void dflash2_conv_apply(const float *x,
			uint32_t rows,
			uint32_t hidden,
			uint32_t group_size,
			uint32_t taps,
			const float *base_kernel,
			const float *coeffs,
			uint32_t side,
			float *out);

struct DFlash2Weights {
	uint32_t                         target_hidden_size = 0u;
	std::vector<float>               fc_w;           /* [hidden_size, n_taps * target_hidden_size] */
	std::vector<float>               fc_b;           /* optional [hidden_size] */
	std::vector<float>               hidden_norm_w;  /* [hidden_size] */
	std::vector<float>               norm_w;         /* [hidden_size] */
	std::vector<float>               embed_tokens_w; /* optional [vocab_size, hidden_size] */
	std::vector<float>               lm_head_w;      /* optional [vocab_size, hidden_size] */
	std::vector<DFlash2LayerWeights> layers;
	DFlash2SelectorWeights           selector;
	bool                             has_selector = false;
};

/*
 * Safetensors model store for DFlash2DraftModel checkpoints composing
 * SafetensorsHfArchive without touching WeightFormat::* (ADR 0002 compliant).
 */
class DFlash2ModelStore {
public:
	DFlash2ModelStore() = default;

	int  open(const std::string &path, std::string *err = nullptr);
	void close();

	bool                        is_open() const { return loaded_; }
	const DFlash2Config        &config() const { return cfg_; }
	const DFlash2Weights       &weights() const { return weights_; }
	const SafetensorsHfArchive &archive() const { return archive_; }

private:
	SafetensorsHfArchive archive_;
	DFlash2Config        cfg_;
	DFlash2Weights       weights_;
	bool                 loaded_ = false;
};

/*
 * Single-pass parallel block-diffusion CPU reference runner for DFlash2.
 * Maintains a sliding-window ring KV cache with rollback margin so speculative
 * draft steps can rewind deterministically after partial verification.
 */
class DFlash2CpuRunner {
public:
	using EmbedFn = std::function<void(const int32_t *tokens, size_t count, float *out_hidden)>;
	using HeadFn  = std::function<void(const float *hidden_rows, size_t n_rows, float *out_logits)>;

	DFlash2CpuRunner() = default;

	/*
	 * target_vocab_size is an optional fallback used only when the vocabulary
	 * size cannot be inferred from the config, embed_tokens, lm_head or the
	 * selector codebooks (pure sidecar checkpoints that rely on the target's
	 * embed/head callbacks). init() fails with -EINVAL if no vocab_size can be
	 * determined.
	 */
	int init(const DFlash2Config &cfg,
		 const DFlash2Weights &weights,
		 std::string *err = nullptr,
		 uint32_t target_vocab_size = 0u);
	int init(const DFlash2ModelStore &store,
		 std::string *err = nullptr,
		 uint32_t target_vocab_size = 0u);

	void reset();
	int  rollback_kv(size_t new_kv_len, std::string *err = nullptr);

	bool                 is_initialized() const { return initialized_; }
	size_t               kv_len() const { return kv_len_; }
	size_t               kv_capacity() const { return kv_cap_; }
	const DFlash2Config &config() const { return cfg_; }

	/*
	 * Execute one parallel block-diffusion draft pass over [anchor_token, MASK x (B-1)].
	 *   target_taps: [n_tap_tokens, target_layer_ids.size() * target_hidden_size]
	 *   pos:         sequence position of anchor_token
	 *   embed_fn:    optional target embedding callback (falls back to weights_.embed_tokens_w)
	 *   head_fn:     optional target lm_head callback (falls back to weights_.lm_head_w)
	 *   out_tokens:  filled with B - 1 drafted token IDs
	 *   out_logits:  optional [B - 1, vocab_size] logits output
	 *
	 * Strongly error safe: every validation and compute stage completes before
	 * the KV cache, kv_len() and the ring watermark are mutated, so a failed
	 * call leaves the runner unchanged.
	 */
	int draft_block(int32_t anchor_token,
			const float *target_taps,
			size_t n_tap_tokens,
			uint32_t pos,
			const EmbedFn &embed_fn,
			const HeadFn &head_fn,
			std::vector<int32_t> &out_tokens,
			std::vector<float> *out_logits = nullptr,
			std::string *err = nullptr);

private:
	struct LayerKvCache {
		std::vector<float> k; /* [kv_cap_, num_kv_heads * head_dim] */
		std::vector<float> v; /* [kv_cap_, num_kv_heads * head_dim] */
	};

	DFlash2Config             cfg_;
	DFlash2Weights            weights_;
	bool                      initialized_      = false;
	size_t                    kv_len_           = 0u;
	size_t                    kv_cap_           = 0u;
	/* Oldest absolute KV position whose ring slot has not been overwritten. */
	size_t                    min_valid_kv_pos_ = 0u;
	std::vector<LayerKvCache> kv_cache_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_DFLASH2_MODEL_H */
