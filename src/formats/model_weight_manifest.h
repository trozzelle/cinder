/*
 * Cinder: engine/model_weight_manifest.h
 *
 * Zero-GPU-dependency weight resolution and validation module between
 * ModelStore (GGUF / MLX safetensors) and ComputeBackend adapters
 * (CpuRefBackend, MetalBackend, HipBackend).
 *
 * Resolves all tensor alias fallbacks, fused-vs-split tensor layouts
 * (mHC down_inject, GDN attn_qkvz / ssm_ba, MoE gate_up_exps / gate_up_shexp,
 * MLA q_a / q_b / kv_a / kv_b), shape/type invariants, and derived layer/MTP
 * metadata in one place without copying or materializing multi-GB weight
 * buffers.
 */
#ifndef CINDER_ENGINE_MODEL_WEIGHT_MANIFEST_H
#define CINDER_ENGINE_MODEL_WEIGHT_MANIFEST_H

#include "core/model_config.h"
#include "formats/model_store.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder {

class PleShardedTable;

struct WeightLoadPlan {
	uint32_t    layer_start = 0u;
	uint32_t    layer_end   = 0u;
	bool        load_embed  = false;
	bool        load_head   = false;
	ExpertSlice slice{};
};

struct MhcWeightManifest {
	bool              valid       = false;
	bool              is_fused    = false;
	bool              has_inject  = false;
	uint32_t          low_rank    = 0u;
	const TensorView *norm        = nullptr;
	const TensorView *down_inject = nullptr; /* when is_fused */
	const TensorView *down        = nullptr; /* when !is_fused */
	const TensorView *inject      = nullptr; /* when !is_fused && has_inject */
	const TensorView *up          = nullptr;
};

struct PleLayerWeightManifest {
	bool              present                = false;
	uint32_t          ple_layer_idx          = 0u;
	uint32_t          key_streams            = 1u;
	uint32_t          conv_streams           = 1u;
	bool              key_norm_per_stream    = false;
	bool              hidden_norm_per_stream = false;
	bool              conv_norm_per_stream   = false;
	const TensorView *key                    = nullptr;
	const TensorView *value                  = nullptr;
	const TensorView *key_norm               = nullptr;
	const TensorView *hidden_norm            = nullptr;
	const TensorView *conv_norm              = nullptr;
	const TensorView *conv1d                 = nullptr;
};

struct QsaWeightManifest {
	bool              present    = false;
	uint32_t          kpool      = 0u;
	bool              fused_qk   = false;
	const TensorView *idx_qk     = nullptr;
	const TensorView *idx_q      = nullptr;
	const TensorView *idx_k      = nullptr;
	const TensorView *idx_q_norm = nullptr;
	const TensorView *idx_k_norm = nullptr;
};

struct FullAttnWeightManifest {
	bool              has_output_gate = false;
	const TensorView *q               = nullptr;
	const TensorView *k               = nullptr;
	const TensorView *v               = nullptr;
	const TensorView *output          = nullptr;
	const TensorView *qkv =
		nullptr; /* fused QKV [d_model, q_dim + 2 * kv_dim] (ModernBERT / BERT) */
	const TensorView *qkv_bias = nullptr;
	const TensorView *q_bias          = nullptr;
	const TensorView *k_bias          = nullptr;
	const TensorView *v_bias          = nullptr;
	const TensorView *output_bias     = nullptr;
	const TensorView *q_norm          = nullptr;
	const TensorView *k_norm          = nullptr;
	const TensorView *sinks = nullptr; /* per-head attention sink logits [n_heads] (gpt-oss) */
	QsaWeightManifest qsa;
};

struct LinearAttnWeightManifest {
	bool              fused_qkvz = false;
	bool              fused_ba   = false;
	const TensorView *qkvz       = nullptr;
	const TensorView *qkv        = nullptr;
	const TensorView *gate       = nullptr;
	const TensorView *ba         = nullptr;
	const TensorView *alpha      = nullptr;
	const TensorView *beta       = nullptr;
	const TensorView *dt_bias    = nullptr;
	const TensorView *ssm_a      = nullptr;
	const TensorView *conv1d     = nullptr;
	const TensorView *norm       = nullptr;
	const TensorView *out        = nullptr;
};

/* Mamba-2 selective state-space layer weights (Nemotron-H, Granite 4.0 Hybrid, Bamba). */
struct Mamba2WeightManifest {
	bool present = false;
	const TensorView *in_proj = nullptr;      /* [d_model, 2*d_inner + 2*ng*ds + n_heads] */
	const TensorView *in_proj_bias = nullptr; /* optional [in_proj_dim] */
	const TensorView *conv1d = nullptr;       /* [d_conv, conv_dim] or [conv_dim, d_conv] */
	const TensorView *conv1d_bias = nullptr;  /* optional [conv_dim] */
	const TensorView *dt_bias = nullptr;      /* [n_heads] */
	const TensorView *ssm_a = nullptr;    /* [n_heads] or [1, n_heads], stored as -exp(A_log) */
	const TensorView *ssm_d = nullptr;    /* [n_heads] or [1, n_heads] */
	const TensorView *norm = nullptr;     /* [d_inner] or [d_inner/g, g] */
	const TensorView *out = nullptr;      /* [d_inner, d_model] */
	const TensorView *out_bias = nullptr; /* optional [d_model] */
};

/* LFM2 / LFM2.5 gated causal depthwise short-convolution layer weights. */
struct ShortConvWeightManifest {
	bool present = false;
	const TensorView *in_proj = nullptr;      /* [d_model, 3 * d_model] ([B | C | x]) */
	const TensorView *in_proj_bias = nullptr; /* optional [3 * d_model] */
	const TensorView *conv = nullptr;         /* [L_cache, d_model] or [d_model, L_cache] */
	const TensorView *conv_bias = nullptr;    /* optional [d_model] */
	const TensorView *out = nullptr;          /* [d_model, d_model] */
	const TensorView *out_bias = nullptr;     /* optional [d_model] */
};

struct MoeWeightManifest {
	bool              present              = false;
	bool              fused_gate_up        = false;
	bool non_gated = false; /* 2-matrix ReLU2 experts (up + down only) */
	uint32_t          exp_start            = 0u;
	uint32_t          exp_end              = 0u;
	uint32_t          d_ff_expert          = 0u;
	uint32_t latent_dim = 0u; /* 0 = d_model; > 0 = Nemotron-H latent MoE */
	const TensorView *router               = nullptr; /* null when experts_only */
	const TensorView *latent_down = nullptr;          /* optional [d_model, latent_dim] */
	const TensorView *latent_down_bias = nullptr;     /* optional [latent_dim] */
	const TensorView *latent_up = nullptr;            /* optional [latent_dim, d_model] */
	const TensorView *latent_up_bias = nullptr;       /* optional [d_model] */
	const TensorView *gate_up_exps         = nullptr;
	const TensorView *gate_exps            = nullptr;
	const TensorView *up_exps              = nullptr;
	const TensorView *down_exps            = nullptr;
	bool              has_shared_expert    = false;
	bool              shared_fused_gate_up = false;
	bool shared_non_gated = false; /* 2-matrix ReLU2 shared expert (up + down) */
	uint32_t          d_ff_shared          = 0u;
	const TensorView *shared_gate_up       = nullptr;
	const TensorView *shared_gate          = nullptr;
	const TensorView *shared_up            = nullptr;
	const TensorView *shared_down          = nullptr;
	const TensorView *shared_gate_inp      = nullptr;
	const TensorView *router_bias =
		nullptr; /* [n_experts]: DeepSeek noaux_tc or gpt-oss pre-gate bias */
	const TensorView *gate_up_exps_bias =
		nullptr; /* [2 * d_ff_expert, n_experts] (optional, gpt-oss) */
	const TensorView *gate_exps_bias = nullptr; /* [d_ff_expert, n_experts] (optional) */
	const TensorView *up_exps_bias = nullptr;   /* [d_ff_expert, n_experts] (optional) */
	const TensorView *down_exps_bias = nullptr; /* [d_model, n_experts] (optional, gpt-oss) */
	const TensorView *router_scale = nullptr;   /* [d_model] (Gemma 4 router.scale) */
	const TensorView *per_expert_scale =
		nullptr; /* [n_experts] (Gemma 4 router.per_expert_scale) */
	const TensorView *ffn_pre_norm_2 =
		nullptr; /* [d_model] (Gemma 4 pre_feedforward_layernorm_2) */
	const TensorView *ffn_post_norm_1 =
		nullptr; /* [d_model] (Gemma 4 post_feedforward_layernorm_1) */
	const TensorView *ffn_post_norm_2 =
		nullptr; /* [d_model] (Gemma 4 post_feedforward_layernorm_2) */
};

struct Gemma4PleLayerWeightManifest {
	bool present = false;
	const TensorView *inp_gate = nullptr;  /* [d_model, gemma4_ple_dim] */
	const TensorView *proj = nullptr;      /* [gemma4_ple_dim, d_model] */
	const TensorView *post_norm = nullptr; /* [d_model] */
};

struct Gemma4PleWeightManifest {
	bool present = false;
	const TensorView *token_embd = nullptr; /* host mmap [n_layers * ple_dim, vocab_ple] */
	const TensorView *model_proj = nullptr; /* [d_model, n_layers * ple_dim] */
	const TensorView *proj_norm = nullptr;  /* [ple_dim] */
	const TensorView *host_embed = nullptr; /* host mmap token_embd for LayerSplit secondary */
};

struct AltUpWeightManifest {
	bool present = false;
	/* GGUF stores stacked 3D [d_model, d_model, altup_num_inputs - 1]; HF stores (p - 1) 2D [d_model, d_model]. */
	const TensorView *proj_3d = nullptr;
	std::vector<const TensorView *> proj_list;
	const TensorView *unembd_proj_3d = nullptr;
	std::vector<const TensorView *> unembd_proj_list;
};

struct AltUpLayerWeightManifest {
	bool present = false;
	const TensorView *correct_coef = nullptr;  /* [altup_num_inputs, altup_num_inputs] */
	const TensorView *correct_scale = nullptr; /* [d_model] (when cfg.altup_correct_scale) */
	const TensorView *predict_coef = nullptr;  /* [altup_num_inputs, altup_num_inputs^2] */
	const TensorView *router = nullptr;        /* [d_model, altup_num_inputs] */
	const TensorView *router_norm = nullptr;   /* [d_model] */
};

struct LaurelLayerWeightManifest {
	bool present = false;
	const TensorView *linear_left = nullptr;  /* [d_model, laurel_rank] */
	const TensorView *linear_right = nullptr; /* [laurel_rank, d_model] */
	const TensorView *post_norm = nullptr;    /* [d_model] */
};

struct DenseFfnWeightManifest {
	uint32_t d_ff = 0u;
	const TensorView *gate = nullptr;    /* null for 2-matrix GELU FFN or fused gate_up */
	const TensorView *up = nullptr;      /* null when gate_up is fused */
	const TensorView *gate_up = nullptr; /* fused [d_model, 2 * d_ff] (ModernBERT / Phi-3/4) */
	const TensorView *gate_up_bias = nullptr;
	const TensorView *gate_bias = nullptr;
	const TensorView *up_bias = nullptr;
	const TensorView *down = nullptr;
	const TensorView *down_bias = nullptr;
};

/*
 * DeepSeek-family Multi-head Latent Attention projections (cfg.arch ==
 * ArchKind::DeepSeekMla). Queries are either LoRA-factored (q_a -> q_a_norm ->
 * q_b) or direct (q); keys and values come from the compressed kv_a projection
 * ([kv_lora_rank | rope] rows) whose first kv_lora_rank outputs are normalised
 * by kv_a_norm and expanded per head by kv_b ([n_heads * (nope + v)] rows).
 * Current GGUF checkpoints may ship kv_b already split per head as k_b / v_b
 * (3D tensors with one slice per head), and mlx-lm checkpoints as embed_q /
 * unembed_out (the same two layouts under HF names), instead.
 */
struct MlaAttnWeightManifest {
	bool              present      = false;
	bool              has_q_lora   = false;
	bool              split_kv_b   = false;   /* k_b + v_b instead of kv_b */
	const TensorView *q            = nullptr; /* direct Q: [d_model, n_heads * qk_head_dim] */
	const TensorView *q_a          = nullptr; /* [d_model, q_lora_rank] */
	const TensorView *q_a_norm     = nullptr; /* [q_lora_rank] */
	const TensorView *q_b          = nullptr; /* [q_lora_rank, n_heads * qk_head_dim] */
	const TensorView *kv_a         = nullptr; /* [d_model, kv_lora_rank + rope] */
	const TensorView *kv_a_norm    = nullptr; /* [kv_lora_rank] */
	const TensorView *kv_b         = nullptr; /* [kv_lora_rank, n_heads * (nope + v)] */
	const TensorView *k_b          = nullptr; /* split form: [nope, kv_lora_rank, n_heads] */
	const TensorView *v_b          = nullptr; /* split form: [kv_lora_rank, v, n_heads] */
	const TensorView *output       = nullptr; /* [n_heads * v_head_dim, d_model] */
	const TensorView *q_bias       = nullptr; /* attention_bias checkpoints only: direct q, q_a, kv_a, output */
	const TensorView *q_a_bias     = nullptr;
	const TensorView *kv_a_bias    = nullptr;
	const TensorView *output_bias  = nullptr;
};

/*
 * GLM-5.3 generalized mHC parameters of one sub-layer (cfg.mhc_variant == Glm5Next):
 * fn [(2 + hc) * hc rows, hc * d_model] projects the RMS-normalized flat stream state onto the
 * pre / post / residual-mix logits, base [(2 + hc) * hc] and scale [3] shift and scale them.
 */
struct Glm5HcWeightManifest {
	bool              valid = false;
	const TensorView *fn    = nullptr; /* [hc * d_model, (2 + hc) * hc] */
	const TensorView *base  = nullptr; /* [(2 + hc) * hc] */
	const TensorView *scale = nullptr; /* [3] */
};

/*
 * Kimi Delta Attention projections of one GLM-5.3 linear-attention layer (width = num_heads *
 * head_dim). The causal q / k / v convolutions ship either as three separate tensors or fused
 * (q | k | v channels) in one; the decay gate is the low-rank f_a -> f_b projection.
 */
struct KdaAttnWeightManifest {
	bool              present    = false;
	bool              fused_conv = false;
	const TensorView *q          = nullptr; /* [d_model, width] */
	const TensorView *k          = nullptr;
	const TensorView *v          = nullptr;
	const TensorView *f_a        = nullptr; /* [d_model, head_dim] */
	const TensorView *f_b        = nullptr; /* [head_dim, width] */
	const TensorView *g_a        = nullptr; /* [d_model, head_dim] */
	const TensorView *g_b        = nullptr; /* [head_dim, width] */
	const TensorView *b          = nullptr; /* [d_model, num_heads] */
	const TensorView *q_conv     = nullptr; /* separate: width channels x conv_kernel taps */
	const TensorView *k_conv     = nullptr;
	const TensorView *v_conv     = nullptr;
	const TensorView *conv       = nullptr; /* fused: 3 * width channels x conv_kernel taps */
	const TensorView *a_log      = nullptr; /* num_heads elements */
	const TensorView *dt_bias    = nullptr; /* width elements */
	const TensorView *o_norm     = nullptr; /* [head_dim] */
	const TensorView *output     = nullptr; /* [width, d_model] */
};

/* GLM-5.3 DeepSeek Sparse Attention indexer of one MLA layer. */
struct DsaIndexerWeightManifest {
	bool              present       = false;
	const TensorView *wq_b          = nullptr; /* [q_lora_rank, n_heads * head_dim] */
	const TensorView *wk            = nullptr; /* [d_model, head_dim] */
	const TensorView *weights_proj  = nullptr; /* [d_model, n_heads] */
	const TensorView *k_norm        = nullptr; /* LayerNorm weight [head_dim] */
	const TensorView *k_norm_bias   = nullptr; /* LayerNorm bias [head_dim] (null: none) */
	const TensorView *pool_ape      = nullptr; /* key-pool position bias [kpool * head_dim] */
	const TensorView *pool_gate     = nullptr; /* key-pool gate projection [d_model, head_dim] */
};

struct LayerWeightManifest {
	uint32_t                 layer_index  = 0u;
	LayerKind                kind         = LayerKind::FullAttention;
	bool                     experts_only = false;
	MhcWeightManifest        hc_attn;
	MhcWeightManifest        hc_ffn;
	Glm5HcWeightManifest     glm5_hc_attn;
	Glm5HcWeightManifest     glm5_hc_ffn;
	const TensorView *attn_norm = nullptr;
	const TensorView *attn_norm_bias = nullptr;
	const TensorView *attn_post_norm =
		nullptr; /* required when cfg.has_post_norms or encoder post-norm */
	const TensorView *attn_post_norm_bias = nullptr;
	const TensorView *ffn_norm = nullptr;
	const TensorView *ffn_norm_bias = nullptr;
	const TensorView *ffn_post_norm =
		nullptr; /* required when cfg.has_post_norms or encoder post-norm */
	const TensorView *ffn_post_norm_bias = nullptr;
	PleLayerWeightManifest   ple;
	FullAttnWeightManifest   full_attn;
	LinearAttnWeightManifest linear_attn;
	Mamba2WeightManifest mamba2;
	ShortConvWeightManifest shortconv;
	MlaAttnWeightManifest    mla_attn;
	KdaAttnWeightManifest    kda_attn;
	DsaIndexerWeightManifest dsa_indexer;
	MoeWeightManifest moe;
	DenseFfnWeightManifest dense_ffn;
	Gemma4PleLayerWeightManifest gemma4_ple;
	AltUpLayerWeightManifest altup;
	LaurelLayerWeightManifest laurel;
	const TensorView *layer_output_scale = nullptr; /* [1] (Gemma 4 layer_scalar) */
};

struct MtpWeightManifest {
	bool                present          = false;
	uint32_t            enorm_dim        = 0u;
	uint32_t            hnorm_dim        = 0u;
	const TensorView   *eh_proj          = nullptr;
	const TensorView   *enorm            = nullptr;
	const TensorView   *hnorm            = nullptr;
	const TensorView   *shared_head_norm = nullptr;
	MhcWeightManifest   hc_head;
	LayerWeightManifest layer;
};

struct ModelWeightManifest {
	bool              experts_only        = false;
	bool              has_embed           = false;
	bool has_head = false;
	bool has_lm_head = false;
	bool tied_lm_head = false;
	uint32_t exp_start = 0u;
	uint32_t exp_end = 0u;
	const TensorView *token_embd = nullptr;
	const TensorView *position_embd = nullptr;
	const TensorView *token_type_embd = nullptr;
	const TensorView *token_embd_norm = nullptr;
	const TensorView *token_embd_norm_bias = nullptr;
	const TensorView *output_norm = nullptr;
	const TensorView *output_norm_bias = nullptr;
	MhcWeightManifest hc_head;
	const TensorView *lm_head = nullptr;

	/* Optional cross-encoder classification & SentenceTransformers Dense head tensors */
	const TensorView *cls_pooler = nullptr;
	const TensorView *cls_pooler_bias = nullptr;
	const TensorView *cls_norm = nullptr;
	const TensorView *cls_norm_bias = nullptr;
	const TensorView *cls_output = nullptr;
	const TensorView *cls_output_bias = nullptr;
	std::vector<const TensorView *> st_dense_weights;
	std::vector<const TensorView *> st_dense_biases;
	/* Host mmap-backed lazy PLE embedding table (single or sharded along rows) */
	bool                            has_ple_table   = false;
	const TensorView               *ple_table       = nullptr;
	std::vector<const TensorView *> ple_table_shards;
	float                           ple_table_scale = 1.0f;
	Gemma4PleWeightManifest gemma4_ple;
	AltUpWeightManifest altup;

	std::vector<LayerWeightManifest> layers;
	MtpWeightManifest                mtp;

	/* Aggregate summary metadata across loaded layers & MTP */
	bool has_any_full = false;
	bool has_any_linear = false;
	bool has_any_mamba2 = false;
	bool has_any_shortconv = false;
	bool has_any_gate = false;
	bool     has_any_moe     = false;
	bool     has_any_shexp   = false;
	bool     has_any_qsa     = false;
	bool     has_any_mla     = false;
	bool     has_any_kda     = false;
	bool     has_any_dsa     = false;
	bool     has_any_ple     = false;
	uint32_t max_hc_low_rank = 0u;
	uint32_t min_qsa_kpool   = 0u;
	uint32_t max_d_ff        = 0u;
	uint32_t max_d_ff_shared = 0u;
};

/*
 * Resolve and validate every weight TensorView required by `plan` from `store`
 * and `cfg`. Never materializes multi-GB matrix/expert buffers (only reads tiny
 * 1-element scalar `per_layer_token_embd.scale` if present).
 *
 * Returns 0 on success, -ENOENT for missing required tensors, or -EINVAL for
 * invalid shapes/types/slices.
 */
int resolve_model_weights(const ModelStore &store,
			  const ModelConfig &cfg,
			  const WeightLoadPlan &plan,
			  ModelWeightManifest &out);

/* Shared zero-copy matrix row slice helper for already-materialized TensorViews. */
TensorView slice_matrix_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows);

/* Shared ModelStore host F32 / Conv1D readers. */
int load_tensor_f32_from_store(const ModelStore *store,
			       const TensorView *tv,
			       std::vector<uint8_t> &scratch,
			       std::vector<float> &out);

int load_conv1d_f32_from_store(const ModelStore *store,
			       const TensorView *conv,
			       uint32_t conv_k,
			       uint32_t channels,
			       std::vector<uint8_t> &scratch,
			       std::vector<float> &out);

/* Materialize and validate a single or multi-shard PLE embedding table for host gathers. */
int load_ple_sharded_table_from_store(const ModelStore &store,
				      const ModelWeightManifest &manifest,
				      uint64_t expected_head_dim,
				      PleShardedTable &out_table,
				      std::vector<std::vector<std::vector<uint8_t>>> &out_scratch);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_WEIGHT_MANIFEST_H */
