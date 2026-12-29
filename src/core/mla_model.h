/*
 * Cinder engine: engine/mla_model.h
 *
 * Backend-agnostic DeepSeek-family Multi-head Latent Attention
 * (ArchKind::DeepSeekMla) contracts shared by the CPU reference, Metal and
 * HIP backends:
 *   - GGUF (`deepseek2`) and HF / MLX (`deepseek_v2`, `deepseek_v3`,
 *     `kimi_k2`, `glm4_moe`, `glm4_moe_lite`) config parsing, including the
 *     YaRN RoPE extension and attention scale,
 *   - compressed KV row sizing ([c_kv | k_pe]),
 *   - `noaux_tc` sigmoid / softmax group-limited expert routing,
 *   - SwiGLU with an activation limit, and
 *   - exact FP32 decompressed (prefill) and absorbed (decode) attention
 *     references.
 *
 * Pure FP32 host math on plain arrays: this module never inspects weight
 * formats (ADR 0002). Backends dequantize / project weights through their own
 * quant registries and feed the results in.
 */
#ifndef CINDER_ENGINE_MLA_MODEL_H
#define CINDER_ENGINE_MLA_MODEL_H

#include "base/json.h"
#include "core/model_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder {

/*
 * Attention switches from the absorbed (decode) formulation to the decompressed
 * (prefill) one once a call carries at least this many tokens. Both compute the
 * same function; the absorbed form reads only the compressed rows.
 */
inline constexpr uint32_t kMlaDecompressMinTokens = 8u;

/* ------------------------------------------------------------------------- */
/* Sizing and YaRN                                                           */
/* ------------------------------------------------------------------------- */

/* kv_lora_rank + (mla_use_nope ? 0 : qk_rope_head_dim): elements of one cached [c_kv | k_pe] row. */
size_t mla_compressed_kv_row_elems(const MlaParams &p);

/* YaRN magnitude 0.1 * mscale * ln(factor) + 1 (1 when factor <= 1). */
float mla_yarn_get_mscale(float factor, float mscale);

/*
 * Final softmax scale: mscale_all_dim magnitude squared over sqrt(qk_head_dim),
 * i.e. yarn_get_mscale(factor, mscale_all_dim)^2 / sqrt(qk_head_dim).
 */
float mla_attn_scale(uint32_t qk_head_dim, float yarn_factor, float mscale_all_dim);

/*
 * Per-pair inverse frequencies of the RoPE branch: rope_dim / 2 entries,
 * theta^(-2i / rope_dim), blended with its 1/factor interpolation by the YaRN
 * correction ramp when p.rope_yarn_factor > 1.
 */
void mla_rope_inv_freq(const MlaParams &p, float rope_theta, std::vector<float> &inv_freq);

/* ------------------------------------------------------------------------- */
/* Config parsing                                                            */
/* ------------------------------------------------------------------------- */

/* True for HF model types served as ArchKind::DeepSeekMla (glm4_moe only when its config carries kv_lora_rank). */
bool mla_hf_model_type_supported(const std::string &model_type,
				 const JsonValue *text_cfg,
				 const JsonValue *root_cfg);

/*
 * Fill cfg.mla, the MoE routing fields and the attention geometry of an
 * ArchKind::DeepSeekMla ModelConfig from an HF / MLX config.json (text_cfg is
 * the text sub-config or the root, root_cfg the root). Returns 0, -EINVAL for
 * missing / inconsistent MLA hyperparameters (including noaux_tc with a softmax
 * scoring_func), or -ENOTSUP for a RoPE scaling, scoring_func or topk_method the
 * MLA path does not implement.
 */
int mla_apply_hf_config(const JsonValue *text_cfg,
			const JsonValue *root_cfg,
			ModelConfig &cfg,
			std::string *err);

/* Raw `deepseek2` GGUF metadata, extracted by the GGUF loader (zero / false = key absent). */
struct MlaGgufMeta {
	uint32_t q_lora_rank           = 0u;     /* attention.q_lora_rank (absent: direct Q) */
	uint32_t kv_lora_rank          = 0u;     /* attention.kv_lora_rank */
	uint32_t key_length            = 0u;     /* attention.key_length */
	uint32_t value_length          = 0u;     /* attention.value_length */
	uint32_t key_length_mla        = 0u;     /* attention.key_length_mla (absent: legacy layout) */
	uint32_t value_length_mla      = 0u;     /* attention.value_length_mla */
	uint32_t rope_dim              = 0u;     /* rope.dimension_count */

	bool     rope_scaling_yarn     = false;  /* rope.scaling.type == "yarn" */
	float    rope_scaling_factor   = 1.0f;   /* rope.scaling.factor */
	uint32_t rope_orig_ctx         = 0u;     /* rope.scaling.original_context_length */
	float    yarn_log_mul          = 0.0f;   /* rope.scaling.yarn_log_multiplier (= 0.1 * mscale_all_dim) */
	float    yarn_beta_fast        = 32.0f;  /* rope.scaling.yarn_beta_fast */
	float    yarn_beta_slow        = 1.0f;   /* rope.scaling.yarn_beta_slow */

	uint32_t leading_dense_blocks  = 0u;     /* leading_dense_block_count */
	uint32_t expert_shared_count   = 0u;     /* expert_shared_count */
	uint32_t expert_group_count    = 0u;     /* expert_group_count */
	uint32_t expert_group_used     = 0u;     /* expert_group_used_count */
	uint32_t expert_gating_func    = 0u;     /* 0: unset (sigmoid with a correction bias, else softmax), 1: softmax, 2: sigmoid */
	float    expert_weights_scale  = 1.0f;   /* expert_weights_scale */
	bool     expert_weights_norm   = false;  /* expert_weights_norm */
	bool     has_router_bias       = false;  /* the first MoE layer carries exp_probs_b.bias */
};

/*
 * Fill cfg.mla, the MoE routing fields and the attention geometry from GGUF
 * metadata, accepting both the legacy layout (attention.key_length =
 * qk_nope + qk_rope, value_length = v_head_dim) and the current one
 * (key_length = kv_lora + qk_rope with key_length_mla / value_length_mla
 * carrying the per-head sizes). The caller has already read n_heads, n_experts
 * and the expert FFN widths into cfg. Returns 0, -EINVAL for malformed or inconsistent
 * metadata (e.g. a softmax expert_gating_func next to a correction bias), or -ENOTSUP
 * for an unknown expert_gating_func.
 */
int mla_apply_gguf_meta(const MlaGgufMeta &meta, ModelConfig &cfg, std::string *err);

/* ------------------------------------------------------------------------- */
/* RoPE, norms and latent rows                                               */
/* ------------------------------------------------------------------------- */

/*
 * Rotate `vec` (rope_dim elements) for absolute position `pos`: pair i uses
 * angle pos * inv_freq[i] and, scaled by `mscale`, rotates (2i, 2i+1) when
 * `interleave` else the NeoX pair (i, i + rope_dim / 2).
 */
void mla_apply_rope(float *vec,
		    uint32_t rope_dim,
		    uint32_t pos,
		    const float *inv_freq,
		    float mscale,
		    bool interleave);

/* out = x * rsqrt(mean(x^2) + eps) * w (the DeepSeek RMSNorm: no +1 on the weight). */
void mla_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps);

/*
 * Rotate the q_pe slice of every head of one query row [n_heads][qk_head_dim]
 * in place (a no-op for NoPE).
 */
void mla_rope_q(const MlaParams &p,
		uint32_t n_heads,
		uint32_t pos,
		const float *inv_freq,
		float *q);

/*
 * Finish one compressed KV row from the raw kv_a projection output
 * [kv_lora + rope]: out_row = [rmsnorm(kv_a_raw[0, kv_lora), kv_a_norm_w),
 * rope(kv_a_raw[kv_lora, ...), pos)].
 */
void mla_make_latent_row(const MlaParams &p,
			 const float *kv_a_raw,
			 const float *kv_a_norm_w,
			 float rms_eps,
			 uint32_t pos,
			 const float *inv_freq,
			 float *out_row);

/* ------------------------------------------------------------------------- */
/* MoE routing and activation                                                */
/* ------------------------------------------------------------------------- */

/*
 * One token of `noaux_tc` routing: s = sigmoid(logits); selection scores
 * s + bias (bias may be null); with n_group > 1 the topk_group groups with the
 * largest sum of their two best selection scores are kept and every other
 * expert is excluded; the top_k best selection scores win (ties: lower index);
 * the output weights are the UNBIASED s of the winners, divided by their sum
 * (+1e-20) when norm_topk, then multiplied by scale. Slots that cannot be
 * filled get id -1 / weight 0. Winners are ordered by descending selection score.
 */
void mla_route_noaux_tc_cpu(const float *logits,
			    const float *bias,
			    uint32_t n_experts,
			    uint32_t top_k,
			    uint32_t n_group,
			    uint32_t topk_group,
			    bool norm_topk,
			    float scale,
			    int32_t *out_ids,
			    float *out_wts);

/*
 * One token of DeepSeek-V2 softmax routing: p = softmax(logits); with
 * n_group > 1 the topk_group groups with the largest best expert probability are
 * kept; the top_k best p win; weights are p, divided by their sum (+1e-20) when
 * norm_topk, then multiplied by scale.
 */
void mla_route_softmax_cpu(const float *logits,
			   uint32_t n_experts,
			   uint32_t top_k,
			   uint32_t n_group,
			   uint32_t topk_group,
			   bool norm_topk,
			   float scale,
			   int32_t *out_ids,
			   float *out_wts);

/* silu(min(gate, limit)) * clamp(up, -limit, limit); plain silu(gate) * up when limit <= 0. */
float mla_swiglu(float gate, float up, float limit);

/* ------------------------------------------------------------------------- */
/* Exact FP32 attention references                                           */
/* ------------------------------------------------------------------------- */

/*
 * Causal MLA attention for the n_tokens queries at absolute positions
 * [pos0, pos0 + n_tokens) over the compressed rows latent[0, pos0 + n_tokens).
 *   q      [n_tokens][n_heads][qk_head_dim]  q_nope | RoPE-rotated q_pe
 *   latent [pos0 + n_tokens][kv_row_elems]   c_kv | RoPE-rotated k_pe
 *   w_uk   [n_heads][qk_nope][kv_lora]       k_nope[h] = w_uk[h] c_kv
 *   w_uv   [n_heads][v_head][kv_lora]        v[h]      = w_uv[h] c_kv
 *   out    [n_tokens][n_heads][v_head]       per-head outputs (o_proj not applied)
 * Dots and sums accumulate in double; only the stored results are FP32.
 *
 * Decompressed: materialize k_nope / v per head and run plain attention (the
 * prefill formulation). Absorbed: fold w_uk into the query and w_uv into the
 * output so only the compressed rows are read (the decode formulation).
 */
void mla_attention_decompressed_ref(const MlaParams &p,
				    uint32_t n_heads,
				    const float *q,
				    const float *latent,
				    const float *w_uk,
				    const float *w_uv,
				    uint32_t pos0,
				    uint32_t n_tokens,
				    float *out);

void mla_attention_absorbed_ref(const MlaParams &p,
				uint32_t n_heads,
				const float *q,
				const float *latent,
				const float *w_uk,
				const float *w_uv,
				uint32_t pos0,
				uint32_t n_tokens,
				float *out);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MLA_MODEL_H */
