/*
 * Cinder: engine/eagle3_model.h
 *
 * Native EAGLE-3 speculative drafter contracts, config.json parser,
 * SafetensorsHfArchive-backed model store (ADR 0002 compliant, zero
 * WeightFormat::* references), and CPU reference runner.
 *
 * Architecture follows upstream SafeAILab/EAGLE (modeling_eagle3.py):
 *   - Multi-layer target hidden feature fusion `fc`: [n_taps * target_H] -> [H]
 *   - Single-layer (or multi-layer) EAGLE-3 decoder where layer 0 takes
 *     concatenated [RMSNorm(embed(tok)) ; RMSNorm(hidden)] (width 2 * H)
 *     into self_attn.{q,k,v}_proj, followed by residual add with hidden,
 *     post-attention RMSNorm + SwiGLU MLP + residual add
 *   - Final RMSNorm + lm_head over compressed draft_vocab_size (or full vocab)
 *   - Optional d2t mapping (`target_id = draft_id + d2t[draft_id]` when
 *     d2t_is_delta is true, else direct target_id) and t2d mask
 */
#ifndef CINDER_ENGINE_EAGLE3_MODEL_H
#define CINDER_ENGINE_EAGLE3_MODEL_H

#include "base/json.h"
#include "formats/safetensors_hf.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cinder {

struct Eagle3Config {
	uint32_t              hidden_size             = 0u;
	uint32_t              intermediate_size       = 0u;
	uint32_t              num_hidden_layers       = 1u;
	uint32_t              num_attn_heads          = 0u;
	uint32_t              num_kv_heads            = 0u;
	uint32_t              head_dim                = 0u;
	uint32_t              vocab_size                = 0u;
	uint32_t              draft_vocab_size          = 0u; /* == vocab_size when uncompressed */
	bool                  draft_vocab_size_explicit = false;
	uint32_t              target_hidden_size        = 0u; /* inferred from fc if omitted */
	uint32_t              max_position_embeddings = 32768u;
	float                 rms_eps                 = 1e-6f;
	float                 rope_theta              = 10000.0f;
	bool                  rope_neox               = true;
	bool                  d2t_is_delta            = true; /* target_id = draft_id + d2t[draft_id] */
	std::vector<uint32_t> target_layer_ids;             /* empty -> default post-layer [1, L/2 - 1, L - 4] */

	uint32_t kv_group_size() const
	{
		return (num_kv_heads > 0u) ? (num_attn_heads / num_kv_heads) : 0u;
	}

	uint32_t effective_draft_vocab() const
	{
		return (draft_vocab_size > 0u) ? draft_vocab_size : vocab_size;
	}
};

/*
 * Resolve EAGLE-3 target tap layer IDs against a target trunk of `target_n_layers` layers.
 * Uses cfg.target_layer_ids if non-empty; otherwise computes the 0-based post-layer triplet
 * [1, L/2 - 1, L - 4] matching upstream SafeAILab/vLLM/SGLang entry taps [2, L/2, L-3]
 * (with safe small-model fallback for L < 7).
 */
std::vector<uint32_t> resolve_eagle3_tap_layers(const Eagle3Config &cfg, uint32_t target_n_layers);

int  parse_eagle3_config_json(const JsonValue &root, Eagle3Config &out, std::string *err = nullptr);
int  parse_eagle3_config(const std::string &dir, Eagle3Config &out, std::string *err = nullptr);
void eagle3_probe_own_tables(const std::string &dir, bool &has_embed, bool &has_head);

struct Eagle3LayerWeights {
	std::vector<float> input_layernorm_w;          /* [hidden_size] (applied to embed on layer 0) */
	std::vector<float> hidden_norm_w;              /* optional [hidden_size] (applied to fused hidden on layer 0) */
	std::vector<float> post_attention_layernorm_w; /* [hidden_size] */
	std::vector<float> q_proj_w;                   /* [n_heads * head_dim, in_dim] (in_dim = 2*H on layer 0, H on >0) */
	std::vector<float> k_proj_w;                   /* [n_kv_heads * head_dim, in_dim] */
	std::vector<float> v_proj_w;                   /* [n_kv_heads * head_dim, in_dim] */
	std::vector<float> o_proj_w;                   /* [hidden_size, n_heads * head_dim] */
	std::vector<float> q_bias;                     /* optional */
	std::vector<float> k_bias;                     /* optional */
	std::vector<float> v_bias;                     /* optional */
	std::vector<float> o_bias;                     /* optional */
	std::vector<float> q_norm_w;                   /* optional [head_dim] */
	std::vector<float> k_norm_w;                   /* optional [head_dim] */
	std::vector<float> gate_proj_w;                /* [intermediate_size, hidden_size] */
	std::vector<float> up_proj_w;                  /* [intermediate_size, hidden_size] */
	std::vector<float> down_proj_w;                /* [hidden_size, intermediate_size] */
	uint32_t           attn_in_dim = 0u;           /* 2 * hidden_size (standard EAGLE-3) or hidden_size */
};

struct Eagle3Weights {
	uint32_t                        target_hidden_size = 0u;
	uint32_t                        n_taps             = 0u;
	std::vector<float>              fc_w;           /* [hidden_size, n_taps * target_hidden_size] */
	std::vector<float>              fc_b;           /* optional [hidden_size] */
	std::vector<float>              norm_w;         /* [hidden_size] */
	std::vector<float>              embed_tokens_w; /* optional [vocab_size, hidden_size] */
	std::vector<float>              lm_head_w;      /* optional [draft_vocab_size, hidden_size] */
	std::vector<int32_t>            d2t_target_ids; /* optional [draft_vocab_size] decoded target token IDs */
	std::vector<uint8_t>            t2d_mask;       /* optional [vocab_size] 0/1 mask */
	std::vector<Eagle3LayerWeights> layers;
};

/*
 * Safetensors model store for EAGLE-3 checkpoints composing SafetensorsHfArchive
 * without referencing WeightFormat::* (ADR 0002 compliant).
 */
class Eagle3ModelStore {
public:
	Eagle3ModelStore() = default;

	int  open(const std::string &path, uint32_t target_n_layers = 0u, std::string *err = nullptr);
	void close();

	bool                        is_open() const { return loaded_; }
	const Eagle3Config         &config() const { return cfg_; }
	const Eagle3Weights        &weights() const { return weights_; }
	const SafetensorsHfArchive &archive() const { return archive_; }

private:
	SafetensorsHfArchive archive_;
	Eagle3Config         cfg_;
	Eagle3Weights        weights_;
	bool                 loaded_ = false;
};

/*
 * CPU reference runner for EAGLE-3 autoregressive chain drafting with KV rollback.
 */
class Eagle3CpuRunner {
public:
	using EmbedFn = std::function<void(const int32_t *tokens, size_t count, float *out_hidden)>;
	using HeadFn  = std::function<void(const float *hidden_rows, size_t n_rows, float *out_logits)>;

	Eagle3CpuRunner() = default;

	int  init(const Eagle3Config &cfg,
		  const Eagle3Weights &weights,
		  std::string *err = nullptr,
		  uint32_t target_vocab_size = 0u);
	int  init(const Eagle3ModelStore &store,
		  std::string *err = nullptr,
		  uint32_t target_vocab_size = 0u);

	void reset();

	/*
	 * Ingest `n_tokens` accepted tokens and their corresponding target tap rows
	 * `[n_tokens, n_taps * target_hidden_size]` at sequence positions `[pos_base, pos_base + n_tokens)`.
	 * Projects taps through `fc`, advances the EAGLE-3 KV cache for positions `[pos_base, pos_base + n_tokens - 1)`,
	 * and saves the fused hidden state of the newest accepted token (`pos_base + n_tokens - 1`) to seed
	 * the next `draft_chain(anchor_token, pos_base + n_tokens, ...)` call.
	 */
	int commit_target_taps(const int32_t *tokens,
			       const float *taps,
			       uint32_t n_tokens,
			       uint32_t pos_base,
			       const EmbedFn &embed_fn,
			       std::string *err = nullptr);

	/* Rewind EAGLE-3 KV cache to `new_kv_len` (fails with -ERANGE if new_kv_len > kv_len()). */
	int rollback_kv(size_t new_kv_len, std::string *err = nullptr);

	/*
	 * Autoregressively draft `n_steps` tokens starting from `anchor_token` at position `pos`.
	 * Temporary KV entries written during the draft chain are rolled back cleanly before returning,
	 * leaving `kv_len()` unchanged (strong error safety on failure as well).
	 * Optional `out_logits` receives `[n_steps, vocab_size]` full-vocab logits (unmapped target IDs
	 * set to -INFINITY when draft_vocab_size < vocab_size).
	 */
	int draft_chain(int32_t anchor_token,
			uint32_t pos,
			uint32_t n_steps,
			const EmbedFn &embed_fn,
			const HeadFn &head_fn,
			std::vector<int32_t> &out_tokens,
			std::vector<float> *out_logits = nullptr,
			std::string *err = nullptr);

	bool                is_initialized() const { return initialized_; }
	size_t              kv_len() const { return kv_len_; }
	const Eagle3Config &config() const { return cfg_; }
	bool                has_seed_hidden() const { return has_seed_hidden_; }

private:
	struct LayerKv {
		std::vector<float> k; /* [cap, n_kv_heads * head_dim] */
		std::vector<float> v; /* [cap, n_kv_heads * head_dim] */
	};

	void ensure_kv_capacity(size_t need_len);
	int  forward_steps(const float *emb_rows,
			   const float *hid_rows,
			   uint32_t n_rows,
			   uint32_t pos_base,
			   size_t kv_start,
			   float *out_hidden);

	Eagle3Config         cfg_;
	Eagle3Weights        weights_;
	bool                 initialized_     = false;
	size_t               kv_len_          = 0u;
	size_t               kv_cap_          = 0u;
	bool                 has_seed_hidden_ = false;
	std::vector<float>   seed_hidden_; /* [hidden_size] fused target hidden seeding step 0 */
	std::vector<LayerKv> kv_cache_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_EAGLE3_MODEL_H */
