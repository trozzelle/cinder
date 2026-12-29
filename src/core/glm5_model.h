/*
 * Cinder engine: engine/glm5_model.h
 *
 * Backend-agnostic GLM-5.3-Flash (ArchKind::Glm5Next) contracts shared by the
 * CPU reference, Metal and HIP backends:
 *   - HF / MLX (`glm5_next`, `glm5_next_text`) config parsing: layer kinds,
 *     KDA / DSA / generalized-mHC hyperparameters on top of the MLA fields,
 *   - generalized mHC: RMS-normalized flat projection (fn / base / scale),
 *     Sinkhorn-Knopp residual mixing, stream collapse and expansion,
 *   - Kimi Delta Attention: causal depthwise convolution, per-key-channel
 *     decay gate, the single-token delta-rule recurrence and its exact
 *     chunked (C = 32) WY-form equivalent for prefill, and
 *   - DeepSeek Sparse Attention: key pooling, block scoring, top-k block
 *     selection with tail retention, and absorbed MLA over a selected key set.
 *
 * Pure FP32 host math on plain arrays (internal sums in double): this module
 * never inspects weight formats (ADR 0002). Backends dequantize / project
 * weights through their own quant registries and feed the results in.
 */
#ifndef CINDER_ENGINE_GLM5_MODEL_H
#define CINDER_ENGINE_GLM5_MODEL_H

#include "base/json.h"
#include "core/mla_model.h"
#include "core/model_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder {

/* Prefill processes the KDA recurrence in chunks of this many tokens (WY form). */
inline constexpr uint32_t kKdaChunkSize = 32u;

/* ------------------------------------------------------------------------- */
/* Config parsing                                                            */
/* ------------------------------------------------------------------------- */

/* True for the HF model types served as ArchKind::Glm5Next (`glm5_next`, `glm5_next_text`). */
bool glm5_hf_model_type_supported(const std::string &model_type);

/*
 * Fill cfg.glm5, cfg.layer_kinds, the hyper-connection fields, and (through
 * mla_apply_hf_config) cfg.mla, the MoE routing fields and the attention geometry of an
 * ArchKind::Glm5Next ModelConfig from an HF / MLX config.json (text_cfg is the text
 * sub-config or the root, root_cfg the root). The caller has already read the generic fields
 * (n_layers, d_model, n_heads, n_experts_used, d_ff_expert, ...) into cfg.
 *
 * Layer kinds come from `layer_types` ("linear_attention" = KDA, "deepseek_sparse_attention" =
 * DSA), else from `linear_attn_config.full_attn_layers` (the zero-based DSA layers), else every
 * fourth layer starting at index 3. An embedded MTP layer (`num_nextn_predict_layers`) is one
 * DSA layer at index n_layers.
 *
 * Returns 0, -EINVAL for missing / inconsistent hyperparameters, or -ENOTSUP for a feature the
 * backends do not implement (an indexer without key compression or tail retention, a RoPE
 * scaling, scoring_func or topk_method the MLA path rejects).
 */
int glm5_apply_hf_config(const JsonValue *text_cfg,
			 const JsonValue *root_cfg,
			 ModelConfig &cfg,
			 std::string *err);

/* ------------------------------------------------------------------------- */
/* Generalized mHC (hc_mult residual streams)                                */
/* ------------------------------------------------------------------------- */

/* Floats of one injection record a layer hands the residual update: post[hc] | comb[hc * hc]. */
inline constexpr uint32_t glm5_mhc_inject_width(uint32_t hc)
{
	return hc + hc * hc;
}

struct Glm5MhcParams {
	uint32_t hc             = 4u;
	uint32_t dim            = 0u;    /* d_model: width of one stream */
	uint32_t sinkhorn_iters = 20u;
	float    eps            = 1e-6f; /* Sinkhorn / pre-gate epsilon */
	float    rms_eps        = 1e-6f; /* RMS epsilon of the flat-stream normalization */
};

/*
 * Sinkhorn-Knopp projection of the hc x hc logits (row = source stream, column = destination)
 * onto a doubly stochastic matrix: row softmax, +eps, column normalization, then iters - 1
 * further row / column normalization rounds (each divides by its sum + eps). iters == 0 only
 * applies the row softmax.
 */
void glm5_sinkhorn_cpu(const float *logits, uint32_t hc, uint32_t iters, float eps, float *comb);

/*
 * One token of mHC mixing. x is the flat stream state [hc][dim]; fn is [(2 + hc) * hc][hc * dim]
 * (row-major), base [(2 + hc) * hc], scale [3].
 *   mix  = (fn . x) * rsqrt(mean(x^2) + rms_eps)
 *   pre  [s] = sigmoid(mix[s] * scale[0] + base[s]) + eps
 *   post [s] = 2 * sigmoid(mix[hc + s] * scale[1] + base[hc + s])
 *   comb     = sinkhorn(mix[2 * hc + i * hc + j] * scale[2] + base[2 * hc + i * hc + j])
 */
void glm5_mhc_mix_cpu(const float *x,
		      const float *fn,
		      const float *base,
		      const float *scale,
		      const Glm5MhcParams &p,
		      float *pre,
		      float *post,
		      float *comb);

/* out[d] = sum_s pre[s] * x[s][d]. */
void glm5_mhc_collapse_cpu(const float *x, const float *pre, uint32_t hc, uint32_t dim, float *out);

/* x_new[s][d] = post[s] * branch[d] + sum_j comb[j][s] * x_old[j][d]. x_new may alias x_old. */
void glm5_mhc_expand_cpu(const float *x_old,
			 const float *branch,
			 const float *post,
			 const float *comb,
			 uint32_t hc,
			 uint32_t dim,
			 float *x_new);

/* ------------------------------------------------------------------------- */
/* Kimi Delta Attention                                                      */
/* ------------------------------------------------------------------------- */

/* Log-decay of one key channel: lower_bound * sigmoid(exp(a_log) * (f_raw + dt_bias)) (<= 0). */
float kda_log_decay(float f_raw, float dt_bias, float a_log, float lower_bound);

/*
 * Causal depthwise convolution + SiLU over one projection stream of `width` channels.
 *   w      [width][kernel]   taps; tap kernel - 1 multiplies the current token
 *   x      [n_tokens][width] raw inputs
 *   state  [width][kernel-1] the previous kernel - 1 raw inputs, oldest first; updated in place
 *   out    [n_tokens][width] silu(conv(x))
 * out may not alias x.
 */
void kda_conv_silu_cpu(const float *w,
		       uint32_t kernel,
		       uint32_t width,
		       uint32_t n_tokens,
		       const float *x,
		       float *state,
		       float *out);

/* x[h] *= rsqrt(sum(x[h]^2) + eps) * scale for every head of one [n_heads][head_dim] row. */
void kda_l2norm_heads_cpu(float *x, uint32_t n_heads, uint32_t head_dim, float eps, float scale);

/*
 * One token of the delta-rule recurrence (per head h, S = state[h] is [value][key]):
 *   S[:, d] *= exp(g_log[h][d]);  kv = S k;  delta = (v - kv) * beta[h];  S += delta (x) k;  y = S q.
 * q, k, v, g_log, y are [n_heads][head_dim]; beta [n_heads]; state [n_heads][head_dim][head_dim].
 * q is already scaled and L2-normalized; k is L2-normalized.
 */
void kda_step_ref_cpu(const float *q,
		      const float *k,
		      const float *v,
		      const float *g_log,
		      const float *beta,
		      float *state,
		      float *y,
		      uint32_t n_heads,
		      uint32_t head_dim);

/*
 * The same recurrence over n_tokens tokens, evaluated chunk by chunk in the WY form: per chunk the
 * intra-chunk delta-rule corrections are solved by a unit lower-triangular forward substitution
 * and the chunk's output and state update become dense products with the carried state. Inputs are
 * [n_tokens][n_heads][head_dim] (beta [n_tokens][n_heads]); state is carried in and out. chunk is
 * kKdaChunkSize in production; the last chunk may be shorter. Results equal n_tokens
 * kda_step_ref_cpu calls up to rounding.
 */
void kda_chunk_wy_ref_cpu(uint32_t chunk,
			  const float *q,
			  const float *k,
			  const float *v,
			  const float *g_log,
			  const float *beta,
			  float *state,
			  float *y,
			  uint32_t n_tokens,
			  uint32_t n_heads,
			  uint32_t head_dim);

/*
 * KDA output stage for one token: out[h] = rmsnorm(y[h]; norm_w) * sigmoid(g_raw[h]) per head.
 * y, g_raw, out are [n_heads][head_dim]; norm_w [head_dim] is shared by every head.
 */
void kda_output_gate_cpu(const float *y,
			 const float *g_raw,
			 const float *norm_w,
			 float rms_eps,
			 uint32_t n_heads,
			 uint32_t head_dim,
			 float *out);

/* ------------------------------------------------------------------------- */
/* DeepSeek Sparse Attention indexer                                         */
/* ------------------------------------------------------------------------- */

/* Mean-subtracting LayerNorm: (x - mean) * rsqrt(var + eps) * w + b (b may be null). */
void dsa_layernorm_cpu(const float *x, const float *w, const float *b, float *out, uint32_t n, float eps);

/*
 * Pool one completed block of `kpool` index keys into one: per channel c,
 * out[c] = sum_j softmax_j(gate[j][c] + ape[j][c]) * key[j][c].
 * key, gate, ape are [kpool][head_dim].
 */
void dsa_pool_block_cpu(const float *key,
			const float *gate,
			const float *ape,
			uint32_t kpool,
			uint32_t head_dim,
			float *out);

/*
 * Block scores of one query: scores[b] = sum_h w[h] * relu(q[h] . pool[b]).
 * q [n_heads][head_dim], w [n_heads], pool [n_blocks][head_dim].
 */
void dsa_index_scores_cpu(const float *q_idx,
			  const float *w_idx,
			  const float *pool,
			  uint32_t n_blocks,
			  uint32_t n_heads,
			  uint32_t head_dim,
			  float *scores);

/*
 * Key positions a query at absolute position seq_len - 1 attends, ascending, into out_indices
 * (capacity topk + kpool - 1, or seq_len when smaller). Only complete blocks are pooled: with
 * np = seq_len / kpool blocks and tail = seq_len % kpool tokens, the query attends every key when
 * np <= topk / kpool, else the topk / kpool best-scoring blocks (ties: lower block) plus the tail.
 * pool holds the np pooled keys [np][head_dim]; q_idx / w_idx are the query's indexer queries
 * and head weights.
 */
void dsa_select_topk_cpu(const float *q_idx,
			 const float *w_idx,
			 const float *pool,
			 uint32_t seq_len,
			 const DsaIndexerParams &p,
			 int32_t *out_indices,
			 uint32_t *out_count);

/*
 * Absorbed MLA attention of ONE query token over the latent rows named by `ids` (ascending
 * absolute positions): scores use scale p.attn_scale; q [n_heads][qk_head_dim]; latent
 * [positions][kv_row_elems]; w_uk [n_heads][qk_nope][kv_lora]; w_uv [n_heads][v_head][kv_lora];
 * out [n_heads][v_head]. Choosing every key reproduces mla_attention_absorbed_ref.
 */
void dsa_mla_attention_ref(const MlaParams &p,
			   uint32_t n_heads,
			   const float *q,
			   const float *latent,
			   const float *w_uk,
			   const float *w_uv,
			   const int32_t *ids,
			   uint32_t n_ids,
			   float *out);

} /* namespace cinder */

#endif /* CINDER_ENGINE_GLM5_MODEL_H */
