/*
 * Cinder Stage 2b.1 / 2b.2: engine/backend_cpu.cpp
 *
 * Exact FP32 reference implementation of ComputeBackend serving as the
 * offline numerical oracle for MetalBackend and HipBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 dense & MoE (hybrid Gated DeltaNet + gated FullAttn + MoE)
 *   - Qwen3.8-Flash-Next / qwen4exp (mHC + QSA + PLE + MoE + GDN sigmoid + MTP)
 *   - GGML quantization formats:
 *     F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL
 *   - Heterogeneous MoE expert-split, zero-replay recurrent history ring,
 *     and native 1-layer MTP (nextn) drafting.
 */

#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "base/cpu_parallel.h"
#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"
#include "formats/encoder_model.h"
#include "quant/ggml_dequant.h"
#include "core/glm5_model.h"
#include "core/mla_model.h"
#include "fit/model_memory_geometry.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"
#include "core/rope_math.h"
#include "backend/common/scope_capture.h"
#include "core/scope_types.h"
#include "backend/common/sidecar_host.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder {
namespace {

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + std::expf(-x));
}

inline float gelu_tanh_f32(float x)
{
	constexpr float kSqrt2OverPi = 0.7978845608028654f;
	constexpr float kCoeff = 0.044715f;
	return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

inline float relu2_f32(float x)
{
	return (x > 0.0f) ? (x * x) : 0.0f;
}

inline void apply_logit_scale(float *data, size_t count, float scale)
{
	if (!(scale > 0.0f) || scale == 1.0f)
		return;
	for (size_t i = 0; i < count; i++)
		data[i] *= scale;
}

inline void apply_logit_softcap(float *data, size_t count, float cap)
{
	if (cap <= 0.0f)
		return;
	for (size_t i = 0; i < count; i++)
		data[i] = cap * std::tanh(data[i] / cap);
}

inline TensorView expert_slice_2d(const TensorView &t3d,
				  uint32_t expert_idx,
				  uint64_t row_off = 0u,
				  uint64_t n_rows = 0u)
{
	TensorView v{};
	if (slice_weight_expert_2d(t3d, expert_idx, row_off, n_rows, v) == 0)
		return v;
	return v;
}

/* -------------------------------------------------------------------------- */
/* Layer weight and state structures                                          */
/* -------------------------------------------------------------------------- */

struct CpuHcBlock {
	std::vector<float> norm_w;  /* [hc_mult * d_model] */
	TensorView         down;    /* [hc_mult * d_model, hc_low_rank] */
	TensorView         up;      /* [hc_low_rank, hc_mult * d_model] */
	TensorView         inject;  /* [hc_mult * d_model, hc_mult] (unused on head) */
	bool               has_inject = false;
};

/* GLM-5.3 generalized mHC parameters of one sub-layer. */
struct CpuGlm5Hc {
	std::vector<float> fn;   /* [(2 + hc) * hc][hc * d_model] */
	std::vector<float> base; /* [(2 + hc) * hc] */
	float              scale[3] = {1.0f, 1.0f, 1.0f};
};

struct CpuLayerWeights {
	LayerKind kind       = LayerKind::FullAttention;
	bool      uses_mhc   = false;
	bool      is_moe     = false;
	bool      has_ple    = false;
	uint32_t  ple_idx    = 0u; /* index into cfg.ple_layers */
	bool      has_qsa    = false;
	uint32_t  qsa_kpool  = 0u;

	/* Standard RMSNorm / LayerNorm weights (when !uses_mhc) */
	std::vector<float> attn_norm_w;
	std::vector<float> attn_norm_b;
	std::vector<float> attn_post_norm_w;
	std::vector<float> attn_post_norm_b;
	std::vector<float> ffn_norm_w;
	std::vector<float> ffn_norm_b;
	std::vector<float> ffn_post_norm_w;
	std::vector<float> ffn_post_norm_b;

	/* mHC weights (when uses_mhc) */
	CpuHcBlock hc_attn;
	CpuHcBlock hc_ffn;

	/* GLM-5.3 generalized mHC (cfg.mhc_variant == Glm5Next): [0] attention site, [1] FFN site */
	CpuGlm5Hc glm5_hc[2];

	/* PLE weights (when has_ple) */
	TensorView         ple_key;       /* [ple_n_heads * ple_head_dim, hc_mult * d_model] */
	TensorView         ple_value;     /* [ple_n_heads * ple_head_dim, d_model] */
	std::vector<float> ple_norm_key;  /* [hc_mult * d_model] */
	std::vector<float> ple_norm_query;/* [hc_mult * d_model] */
	std::vector<float> ple_norm_conv; /* [hc_mult * d_model] */
	std::vector<float> ple_conv1d_w;  /* [hc_mult * d_model, ple_conv_kernel] */

	/* FullAttention weights */
	TensorView         attn_q;
	TensorView         attn_k;
	TensorView         attn_v;
	TensorView         attn_output;
	std::vector<float> attn_q_bias;
	std::vector<float> attn_k_bias;
	std::vector<float> attn_v_bias;
	std::vector<float> attn_output_bias;
	std::vector<float> attn_q_norm_w;
	std::vector<float> attn_k_norm_w;
	bool has_fused_qkv = false;
	TensorView attn_qkv_full; /* fused QKV for FullAttention (ModernBERT / Phi-3/4) */
	std::vector<float> attn_qkv_bias;
	std::vector<float> attn_sinks; /* [n_heads] per-head attention sink logits (gpt-oss) */
	bool               has_output_gate = false;

	/* MLA attention (cfg.arch == DeepSeekMla): replaces the FullAttention projections above */
	bool               is_mla     = false;
	bool               mla_q_lora = false;
	TensorView         mla_q;           /* direct Q: [d_model, n_heads * qk_head_dim] */
	TensorView         mla_q_a;         /* [d_model, q_lora_rank] */
	TensorView         mla_q_b;         /* [q_lora_rank, n_heads * qk_head_dim] */
	TensorView         mla_kv_a;        /* [d_model, kv_lora_rank + rope] */
	std::vector<float> mla_q_a_norm_w;  /* [q_lora_rank] */
	std::vector<float> mla_kv_a_norm_w; /* [kv_lora_rank] */
	std::vector<float> mla_q_bias;
	std::vector<float> mla_q_a_bias;
	std::vector<float> mla_kv_a_bias;
	std::vector<float> mla_w_uk;        /* [n_heads][qk_nope][kv_lora], dequantized at load */
	std::vector<float> mla_w_uv;        /* [n_heads][v_head][kv_lora], dequantized at load */

	/* QSA indexer weights (when has_qsa) */
	TensorView indexer_q_proj;  /* [d_model, indexer_n_heads * indexer_head_dim] */
	TensorView indexer_k_proj;  /* [d_model, indexer_head_dim] */
	TensorView indexer_qk_proj; /* fused fallback for non-row-sliceable formats */
	bool has_fused_idx_qk = false;
	std::vector<float> indexer_q_norm; /* [indexer_head_dim] */
	std::vector<float> indexer_k_norm; /* [indexer_head_dim] */

	/* LinearAttention (Qwen3.5/3.6/3.8 Gated DeltaNet) & Mamba-2 (kind == Mamba2) weights */
	TensorView         attn_qkv;
	TensorView         attn_gate;
	TensorView attn_qkvz; /* fused fallback for non-row-sliceable formats */
	bool has_fused_qkvz = false;
	TensorView         ssm_alpha;
	TensorView         ssm_beta;
	TensorView ssm_ba; /* fused [beta | alpha] fallback for non-row-sliceable formats */
	bool has_fused_ba = false;
	TensorView         ssm_out;
	std::vector<float> ssm_dt_bias;
	std::vector<float> ssm_a;
	std::vector<float> ssm_conv1d_w; /* [ssm_qkv_dim, ssm_conv_kernel] */
	std::vector<float> ssm_norm_w;   /* [ssm_val_dim] (DeltaNet) or [ssm_inner_dim] (Mamba-2) */
	TensorView ssm_in;               /* Mamba-2: [d_model, d_inner + d_conv_in + n_heads] */
	std::vector<float> ssm_in_bias;  /* Mamba-2 optional */
	std::vector<float> ssm_conv1d_bias; /* Mamba-2 optional [d_conv_in] */
	std::vector<float> ssm_d;           /* Mamba-2 [n_heads] */
	std::vector<float> ssm_out_bias;    /* Mamba-2 optional [d_model] */

	/* ShortConv (LFM2/LFM2.5, kind == ShortConv) weights */
	TensorView shortconv_in;                /* [d_model, 3 * d_model] */
	std::vector<float> shortconv_in_bias;   /* optional [3 * d_model] */
	std::vector<float> shortconv_conv_w;    /* [d_model, shortconv_l_cache] */
	std::vector<float> shortconv_conv_bias; /* optional [d_model] */
	TensorView shortconv_out;               /* [d_model, d_model] */
	std::vector<float> shortconv_out_bias;  /* optional [d_model] */

	/* KDA linear attention (kind == KdaLinearAttention): q / k / v / output reuse attn_q / attn_k / attn_v / attn_output */
	TensorView         kda_f_a;      /* decay gate: [d_model, head_dim] */
	TensorView         kda_f_b;      /* [head_dim, width] */
	TensorView         kda_g_a;      /* output gate: [d_model, head_dim] */
	TensorView         kda_g_b;      /* [head_dim, width] */
	TensorView         kda_b;        /* [d_model, num_heads] */
	std::vector<float> kda_conv;     /* [3 * width][conv_kernel]: q, k, v channels */
	std::vector<float> kda_a_log;    /* [num_heads] */
	std::vector<float> kda_dt_bias;  /* [width] */
	std::vector<float> kda_o_norm;   /* [head_dim] */

	/* DSA indexer (kind == DsaMla) */
	TensorView         dsa_wq_b;     /* [q_lora_rank, n_heads * head_dim] */
	TensorView         dsa_wk;       /* [d_model, head_dim] */
	TensorView         dsa_wproj;    /* [d_model, n_heads] */
	TensorView         dsa_gate;     /* key-pool gate: [d_model, head_dim] */
	std::vector<float> dsa_k_norm_w; /* [head_dim] */
	std::vector<float> dsa_k_norm_b; /* [head_dim], empty when the checkpoint has no bias */
	std::vector<float> dsa_ape;      /* [kpool][head_dim] */

	/* Dense FFN (SwiGLU, 2-matrix GELU/ReLU^2, or fused GeGLU/SwiGLU) */
	bool has_fused_gate_up = false;
	bool has_gate = true;
	TensorView ffn_gate;
	TensorView ffn_up;
	TensorView ffn_gate_up;
	TensorView ffn_down;
	std::vector<float> ffn_gate_up_bias;
	std::vector<float> ffn_gate_bias;
	std::vector<float> ffn_up_bias;
	std::vector<float> ffn_down_bias;
	/* MoE FFN (when is_moe) */
	TensorView ffn_gate_inp;      /* [d_model, n_experts] */
	std::vector<float> router_bias; /* [n_experts] noaux_tc score correction; empty when absent */
	TensorView ffn_gate_exps;       /* [d_in, d_ff_expert, n_experts] */
	TensorView ffn_up_exps;         /* [d_in, d_ff_expert, n_experts] */
	TensorView ffn_gate_up_exps;    /* [d_in, 2 * d_ff_expert, n_experts] */
	bool       fused_gate_up_exps = false;
	bool moe_non_gated = false; /* true: 2-matrix up + down (ReLU^2) */
	TensorView ffn_down_exps;   /* [d_ff_expert, d_in, n_experts] */
	uint32_t   d_ff_expert        = 0u;
	uint32_t moe_latent_dim = 0u; /* > 0: Nemotron-H latent MoE bottleneck */
	TensorView ffn_latent_down;   /* [d_model, moe_latent_dim] */
	std::vector<float> ffn_latent_down_bias;
	TensorView ffn_latent_up; /* [moe_latent_dim, d_model] */
	std::vector<float> ffn_latent_up_bias;
	std::vector<float> ffn_gate_up_exps_bias; /* [n_experts * 2 * d_ff_expert] (optional) */
	std::vector<float> ffn_gate_exps_bias;    /* [n_experts * d_ff_expert] (optional) */
	std::vector<float> ffn_up_exps_bias;      /* [n_experts * d_ff_expert] (optional) */
	std::vector<float> ffn_down_exps_bias;    /* [n_experts * d_in] (optional) */

	/* MoE Shared Expert */
	bool               has_shared_expert = false;
	bool shared_non_gated = false;
	std::vector<float> ffn_gate_inp_shexp; /* [d_model] */
	TensorView         ffn_gate_shexp;     /* [d_model, d_ff_shared] */
	TensorView         ffn_up_shexp;       /* [d_model, d_ff_shared] */
	TensorView ffn_gate_up_shexp;          /* fused fallback for non-row-sliceable formats */
	bool has_fused_shexp_gu = false;
	TensorView         ffn_down_shexp;     /* [d_ff_shared, d_model] */
	uint32_t           d_ff_shared         = 0u;

	/* Gemma 4 parallel dense+MoE router scales, split post-norms, token PLE, and layer_scalar */
	std::vector<float> router_scale;      /* [d_model] */
	std::vector<float> per_expert_scale;  /* [n_experts] */
	std::vector<float> ffn_pre_norm_2_w;  /* [d_model] */
	std::vector<float> ffn_post_norm_1_w; /* [d_model] */
	std::vector<float> ffn_post_norm_2_w; /* [d_model] */
	bool has_gemma4_ple = false;
	TensorView gemma4_ple_inp_gate;            /* [d_model, gemma4_ple_dim] */
	TensorView gemma4_ple_proj;                /* [gemma4_ple_dim, d_model] */
	std::vector<float> gemma4_ple_post_norm_w; /* [d_model] */
	float layer_output_scale = 1.0f;

	/* Gemma 3n AltUp, Laurel, and Gaussian Top-K activation sparsity */
	bool has_altup = false;
	std::vector<float> altup_correct_coef;  /* [p * p] */
	std::vector<float> altup_predict_coef;  /* [p * p * p] */
	std::vector<float> altup_correct_scale; /* [d_model] (empty if !altup_correct_scale) */
	TensorView altup_router;                /* [d_model, p] */
	std::vector<float> altup_router_norm_w; /* [d_model] */
	bool has_laurel = false;
	TensorView laurel_l;                   /* [d_model, laurel_rank] */
	TensorView laurel_r;                   /* [laurel_rank, d_model] */
	std::vector<float> laurel_post_norm_w; /* [d_model] */
	float ffn_sparsity_std_mul = -std::numeric_limits<float>::infinity();
};

struct CpuPagedKvLayer {
	/* Head-major paged KV pools: [num_blocks, n_kv_heads, kKvBlockSize, row_bytes] */
	std::vector<uint8_t> k_pool;
	std::vector<uint8_t> v_pool;
	uint32_t sliding_window = 0u;
	uint32_t ring_blocks = 0u;
	uint32_t kv_cap_blocks = 0u;
};

struct CpuLayerState {
	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	std::vector<uint16_t> k_cache;
	std::vector<uint16_t> v_cache;

	/* QSA indexer caches */
	std::vector<float> idx_k_raw;  /* [max_seq_len, indexer_head_dim] */
	std::vector<float> idx_k_pool; /* [max_seq_len / kpool, indexer_head_dim] */

	/* DSA indexer: per-token [key | pool gate] rows and the pooled keys derived from them */
	std::vector<float> dsa_idx;         /* [max_seq_len][2 * head_dim] */
	std::vector<float> dsa_pool;        /* [max_seq_len / kpool + 1][head_dim] */
	uint32_t           dsa_pooled = 0u; /* leading complete blocks of dsa_pool that are current */

	/* LinearAttention / KDA rolling conv1d (FP32) + DeltaNet/KDA S state (FP32 or BF16 bytes) */
	std::vector<float>   conv_state;      /* [ssm_qkv_dim, ssm_conv_kernel - 1] */
	std::vector<uint8_t> delta_s;         /* recurrent_state_bytes(live_fmt, s_elems) */
	std::vector<float>   snap_conv_state;
	std::vector<uint8_t> snap_delta_s;

	/* PLE dilated causal conv1d rolling state */
	std::vector<float> ple_conv_state;      /* [hc_dim, (ple_conv_kernel - 1) * ple_ngram_size] */
	std::vector<float> snap_ple_conv_state;

	/* Zero-replay per-token recurrent state ring (K + 1 slots) */
	std::vector<std::vector<float>>   hist_conv_state;
	std::vector<std::vector<uint8_t>> hist_delta_s;
	std::vector<std::vector<float>>   hist_ple_conv;
	uint32_t hist_ssm_cursor = 0u;
	uint32_t hist_ple_cursor = 0u;
};

/* -------------------------------------------------------------------------- */
/* CpuRefBackend implementation                                               */
/* -------------------------------------------------------------------------- */

class CpuRefBackend final : public ComputeBackend,
			    private DeviceStateAdapter,
			    private ScopeCapability,
			    private LoraCapability
{
public:
	CpuRefBackend()
	{
		uint32_t hw = std::thread::hardware_concurrency();
		if (hw == 0u)
			hw = 1u;
		if (hw > 8u)
			hw = 8u;
		pool_ = std::make_unique<SimplePool>(hw);
	}

	~CpuRefBackend() override = default;

	BackendKind kind() const override { return BackendKind::Cpu; }
	std::string device_name() const override { return "CPU FP32 Reference"; }

	ScopeCapability *scope_capability() override
	{
		return this;
	}
	LoraCapability *lora_capability() override
	{
		return this;
	}

	int load_model(const ModelStore &store,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice = {}) override
	{
		if (!slice.experts_only) {
			for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
				const int32_t kv_src = cfg.kv_source_layer(l);
				if (kv_src >= 0 && (static_cast<uint32_t>(kv_src) < layer_start ||
				                    static_cast<uint32_t>(kv_src) >= layer_end))
					return -EINVAL;
			}
		}

		ModelWeightManifest manifest;
		WeightLoadPlan plan{layer_start, layer_end, load_embed, load_head, slice};
		int rc = resolve_model_weights(store, cfg, plan, manifest);
		if (rc != 0)
			return rc;

		clear_weights();

		cfg_          = cfg;
		layer_start_  = layer_start;
		layer_end_    = layer_end;
		experts_only_ = manifest.experts_only;
		exp_start_    = manifest.exp_start;
		exp_end_      = manifest.exp_end;
		has_embed_    = manifest.has_embed;
		has_head_     = manifest.has_head;

		/* Host mmap-backed lazy PLE embedding table (single or sharded format-agnostic WeightBundle) */
		if (manifest.has_ple_table) {
			rc = load_ple_sharded_table_from_store(store, manifest, cfg_.ple_head_dim,
							       ple_table_, ple_table_shard_scratch_);
			if (rc != 0)
				goto fail;
			ple_scale_    = manifest.ple_table_scale;
			has_ple_embd_ = true;
		}

		if (manifest.gemma4_ple.present) {
			const TensorView *pt =
				materialize_view(store, manifest.gemma4_ple.token_embd);
			const TensorView *mp =
				materialize_view(store, manifest.gemma4_ple.model_proj);
			const TensorView *he =
				materialize_view(store, manifest.gemma4_ple.host_embed);
			if (!pt || !mp || !he) {
				rc = -EIO;
				goto fail;
			}
			rc = load_f32_vec(store, manifest.gemma4_ple.proj_norm,
			                  gemma4_ple_proj_norm_w_);
			if (rc != 0)
				goto fail;
			gemma4_ple_tok_embd_ = *pt;
			gemma4_ple_host_embed_ = *he;
			const uint32_t n_local = layer_end_ - layer_start_;
			gemma4_ple_model_proj_layers_.resize(n_local);
			for (uint32_t i = 0u; i < n_local; i++) {
				const uint32_t gl = layer_start_ + i;
				if (mp->ndims == 2u) {
					gemma4_ple_model_proj_layers_[i] = slice_matrix_rows(
						*mp,
						static_cast<uint64_t>(gl) * cfg_.gemma4_ple_dim,
						cfg_.gemma4_ple_dim);
				} else {
					gemma4_ple_model_proj_layers_[i] = expert_slice_2d(*mp, gl);
				}
				if (gemma4_ple_model_proj_layers_[i].ndims == 0u) {
					rc = -EINVAL;
					goto fail;
				}
			}
			has_gemma4_ple_ = true;
		}

		if (manifest.altup.present) {
			const uint32_t n_extra = cfg_.altup_num_inputs - 1u;
			if (manifest.altup.proj_3d || !manifest.altup.proj_list.empty()) {
				altup_proj_.resize(n_extra);
				if (manifest.altup.proj_3d) {
					const TensorView *p3 =
						materialize_view(store, manifest.altup.proj_3d);
					if (!p3) {
						rc = -EIO;
						goto fail;
					}
					for (uint32_t k = 0u; k < n_extra; k++) {
						altup_proj_[k] = expert_slice_2d(*p3, k);
						if (altup_proj_[k].ndims == 0u) {
							rc = -EINVAL;
							goto fail;
						}
					}
				} else {
					for (uint32_t k = 0u; k < n_extra; k++) {
						const TensorView *pk = materialize_view(
							store, manifest.altup.proj_list[k]);
						if (!pk) {
							rc = -EIO;
							goto fail;
						}
						altup_proj_[k] = *pk;
					}
				}
			}
			if (manifest.altup.unembd_proj_3d ||
			    !manifest.altup.unembd_proj_list.empty()) {
				altup_unembd_proj_.resize(n_extra);
				if (manifest.altup.unembd_proj_3d) {
					const TensorView *u3 = materialize_view(
						store, manifest.altup.unembd_proj_3d);
					if (!u3) {
						rc = -EIO;
						goto fail;
					}
					for (uint32_t k = 0u; k < n_extra; k++) {
						altup_unembd_proj_[k] = expert_slice_2d(*u3, k);
						if (altup_unembd_proj_[k].ndims == 0u) {
							rc = -EINVAL;
							goto fail;
						}
					}
				} else {
					for (uint32_t k = 0u; k < n_extra; k++) {
						const TensorView *uk = materialize_view(
							store, manifest.altup.unembd_proj_list[k]);
						if (!uk) {
							rc = -EIO;
							goto fail;
						}
						altup_unembd_proj_[k] = *uk;
					}
				}
			}
			has_altup_ = true;
		}

		if (manifest.has_embed) {
			const TensorView *emb = materialize_view(store, manifest.token_embd);
			if (!emb) {
				rc = -EIO;
				goto fail;
			}
			token_embd_ = *emb;
			if (manifest.position_embd) {
				const TensorView *pe =
					materialize_view(store, manifest.position_embd);
				if (!pe) {
					rc = -EIO;
					goto fail;
				}
				position_embd_ = *pe;
				has_position_embd_ = true;
			}
			if (manifest.token_type_embd) {
				const TensorView *te =
					materialize_view(store, manifest.token_type_embd);
				if (!te) {
					rc = -EIO;
					goto fail;
				}
				token_type_embd_ = *te;
				has_token_type_embd_ = true;
			}
			if (manifest.token_embd_norm) {
				rc = load_f32_vec(store, manifest.token_embd_norm,
				                  token_embd_norm_w_);
				if (rc != 0)
					goto fail;
			}
			if (manifest.token_embd_norm_bias) {
				rc = load_f32_vec(store, manifest.token_embd_norm_bias,
				                  token_embd_norm_b_);
				if (rc != 0)
					goto fail;
			}
		}

		has_lm_head_ = false;
		if (manifest.has_head) {
			if (manifest.hc_head.valid) {
				rc = load_hc_from_manifest(store, manifest.hc_head, output_hc_head_);
				if (rc != 0)
					goto fail;
			} else if (manifest.output_norm) {
				rc = load_f32_vec(store, manifest.output_norm, output_norm_w_);
				if (rc != 0)
					goto fail;
				if (manifest.output_norm_bias) {
					rc = load_f32_vec(store, manifest.output_norm_bias,
					                  output_norm_b_);
					if (rc != 0)
						goto fail;
				}
			}

			if (manifest.has_lm_head && manifest.lm_head) {
				const TensorView *head = materialize_view(store, manifest.lm_head);
				if (!head) {
					rc = -EIO;
					goto fail;
				}
				lm_head_ = *head;
				has_lm_head_ = true;
			}
		}
		layers_.resize(manifest.layers.size());
		for (size_t i = 0u; i < manifest.layers.size(); i++) {
			rc = load_layer_from_manifest(store, manifest.layers[i], layers_[i]);
			if (rc != 0)
				goto fail;
			layers_[i].ffn_sparsity_std_mul = cfg_.layer_activation_sparsity_mul(
				layer_start_ + static_cast<uint32_t>(i));
		}

		if (manifest.mtp.present) {
			rc = load_mtp_from_manifest(store, manifest.mtp);
			if (rc != 0)
				goto fail;
			has_mtp_ = true;
		}

		if (cfg_.uses_mla())
			mla_rope_inv_freq(cfg_.mla, cfg_.rope_theta, mla_inv_freq_);
		else if (!cfg_.is_inkling2() && cfg_.encoder.use_rope) {
			const uint32_t rdim =
				(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			if (rdim >= 2u) {
				rc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling,
				                           rope_inv_freq_, rope_mscale_);
				if (rc != 0)
					goto fail;
				if (cfg_.rope_theta_local > 0.0f) {
					float local_ms = 1.0f;
					uint32_t local_rdim = rdim;
					if (!cfg_.layer_head_dims.empty()) {
						for (uint32_t l = 0u; l < cfg_.n_layers; l++) {
							if (cfg_.is_swa_layer(l)) {
								local_rdim =
									cfg_.head_dim_for_layer(l);
								break;
							}
						}
					}
					rc = compute_rope_inv_freq(local_rdim,
					                           cfg_.rope_theta_local,
					                           RopeScalingParams{},
					                           rope_inv_freq_local_, local_ms);
					if (rc != 0)
						goto fail;
				}
			}
		}

		mrope_axis_lut_.clear();
		if (cfg_.has_mrope()) {
			const uint32_t mrdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			vision_build_mrope_axis_lut(cfg_.mrope, mrdim, mrope_axis_lut_);
		}

		{
			BackendStateGeometryOptions opts{};
			opts.magic = kSnapMagicCpu;
			opts.experts_only = experts_only_;
			opts.has_mtp = has_mtp_;
			opts.mtp_has_dsa = has_mtp_ && cfg_.is_glm5();
			opts.has_any_ple = has_ple_embd_;
			opts.latent_kv = cfg_.uses_mla();
			opts.supports_swa_ring = true;
			opts.bidirectional = cfg_.is_bidirectional();
			BackendStateGeometry geom =
				build_backend_state_geometry(cfg_, layer_start_, layer_end_, opts);
			for (size_t i = 0u; i < geom.layers.size() && i < layers_.size(); ++i) {
				if (!layers_[i].has_qsa || layers_[i].qsa_kpool == 0u) {
					geom.layers[i].has_qsa = false;
					geom.layers[i].qsa_kpool = 0u;
				}
				if (!layers_[i].has_ple)
					geom.layers[i].ple_conv_bytes = 0u;
			}
			state_coord_.configure(std::move(geom));
		}

		return 0;

	fail:
		clear_weights();
		return rc;
	}

	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		std::vector<float> new_inv_freq;
		float new_mscale = rope_mscale_;
		bool refresh_longrope = false;
		if (cfg.max_seq_len > 0u && cfg_.rope_scaling.type == RopeScalingType::LongRope &&
		    !cfg_.uses_mla() && !cfg_.is_inkling2() &&
		    (!cfg_.is_bidirectional() || cfg_.encoder.use_rope)) {
			const uint32_t rdim =
				(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			if (rdim >= 2u) {
				int rrc = compute_rope_inv_freq(rdim, cfg_.rope_theta,
				                                cfg_.rope_scaling, new_inv_freq,
				                                new_mscale, cfg.max_seq_len);
				if (rrc != 0)
					return rrc;
				refresh_longrope = true;
			}
		}
		const int rc = state_coord_.alloc_state_paged(cfg, *this);
		if (rc == 0 && refresh_longrope) {
			rope_inv_freq_ = std::move(new_inv_freq);
			rope_mscale_ = new_mscale;
		}
		return rc;
	}

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		return state_coord_.can_reserve_batch_kv_blocks(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		return state_coord_.reserve_batch_kv_blocks(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		return state_coord_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		return state_coord_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens,
								matched_tokens_out);
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		return state_coord_.commit_full_kv_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		state_coord_.truncate_slot_kv_blocks(slot_id, keep_blocks);
	}

	int grow_kv_pool(uint32_t new_num_blocks) override
	{
		return state_coord_.grow_kv_pool(new_num_blocks, *this);
	}

	KvPoolStats kv_pool_stats() const override
	{
		return state_coord_.kv_pool_stats();
	}

	bool is_portable_pure_kv() const override
	{
		return state_coord_.is_portable_pure_kv();
	}

	uint32_t max_slots() const override
	{
		return state_coord_.max_slots();
	}

	void reset_slot(uint32_t slot_id) override
	{
		state_coord_.reset_slot(slot_id, *this);
	}

	void reset_state() override
	{
		state_coord_.reset_state(*this);
	}

	int snapshot_recurrent_state() override
	{
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;
		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layer_kind_is_recurrent(layers_[idx].kind)) {
				st0[idx].snap_conv_state = st0[idx].conv_state;
				st0[idx].snap_delta_s    = st0[idx].delta_s;
			}
			if (layers_[idx].has_ple)
				st0[idx].snap_ple_conv_state = st0[idx].ple_conv_state;
		}
		return 0;
	}

	int rollback_recurrent_state() override
	{
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;
		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layer_kind_is_recurrent(layers_[idx].kind)) {
				st0[idx].conv_state = st0[idx].snap_conv_state;
				st0[idx].delta_s    = st0[idx].snap_delta_s;
			}
			if (layers_[idx].has_ple)
				st0[idx].ple_conv_state = st0[idx].snap_ple_conv_state;
			st0[idx].hist_ssm_cursor = 0u;
			st0[idx].hist_ple_cursor = 0u;
		}
		return 0;
	}

	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override
	{
		if (enabled && max_slots == 0u)
			return -EINVAL;
		recurrent_history_enabled_ = enabled;
		recurrent_history_slots_   = enabled ? max_slots : 0u;
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return 0;

		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = st0[idx];
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
			if (!enabled) {
				st.hist_conv_state.clear();
				st.hist_delta_s.clear();
				st.hist_ple_conv.clear();
				continue;
			}
			if (layer_kind_is_recurrent(layers_[idx].kind)) {
				st.hist_conv_state.assign(max_slots, std::vector<float>(st.conv_state.size(), 0.0f));
				st.hist_delta_s.assign(max_slots, std::vector<uint8_t>(st.delta_s.size(), 0u));
			}
			if (layers_[idx].has_ple) {
				st.hist_ple_conv.assign(max_slots, std::vector<float>(st.ple_conv_state.size(), 0.0f));
			}
		}
		return 0;
	}

	int commit_recurrent_slot(uint32_t slot_idx) override
	{
		if (!recurrent_history_enabled_ || slot_idx >= recurrent_history_slots_ ||
		    slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;

		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = st0[idx];
			if (layer_kind_is_recurrent(layers_[idx].kind)) {
				if (slot_idx < st.hist_conv_state.size() && slot_idx < st.hist_ssm_cursor) {
					st.conv_state = st.hist_conv_state[slot_idx];
					st.delta_s    = st.hist_delta_s[slot_idx];
				}
				st.hist_ssm_cursor = 0u;
			}
			if (layers_[idx].has_ple) {
				if (slot_idx < st.hist_ple_conv.size() && slot_idx < st.hist_ple_cursor)
					st.ple_conv_state = st.hist_ple_conv[slot_idx];
				st.hist_ple_cursor = 0u;
			}
		}
		return 0;
	}

	int set_ple_tokens_slot(uint32_t slot_id,
				const int32_t *token_ids,
				uint32_t pos,
				uint32_t n_tokens) override
	{
		if (n_tokens == 0u)
			return 0;
		if (!token_ids)
			return -EINVAL;
		if (!cfg_.needs_ple_tokens() || experts_only_)
			return 0;
		if (cfg_.has_gemma4_ple()) {
			if (slot_id >= slot_states_.size())
				return -EINVAL;
			if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
				return -EINVAL;
			return compute_gemma4_ple_tokens(token_ids, n_tokens, false);
		}
		if (slot_id >= slot_ple_tok_hist_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		auto &hist = slot_ple_tok_hist_[slot_id];
		if (hist.size() < max_seq_len_)
			hist.resize(max_seq_len_, ple_fill_token());
		std::memcpy(hist.data() + pos, token_ids, static_cast<size_t>(n_tokens) * sizeof(int32_t));
		return 0;
	}

	int set_ple_tokens_batched(const BatchItem *items,
				   const int32_t *token_ids,
				   uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (!items || !token_ids)
			return -EINVAL;
		if (!cfg_.needs_ple_tokens() || experts_only_)
			return 0;
		if (cfg_.has_gemma4_ple()) {
			if (slot_states_.empty())
				return -EINVAL;
			int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
			                               false);
			if (vrc != 0)
				return vrc;
			return compute_gemma4_ple_tokens(token_ids, n_items, true);
		}
		if (slot_ple_tok_hist_.empty())
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, false);
		if (vrc != 0)
			return vrc;
		for (uint32_t i = 0u; i < n_items; i++) {
			if (scope_disable_lookup_item(i))
				continue;
			int rc = set_ple_tokens_slot(items[i].slot_id, &token_ids[i], items[i].pos, 1u);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		return embed_tokens_with_types(token_ids, nullptr, n_tokens);
	}

	int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                            uint32_t n_tokens) override
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u)
			return -EINVAL;

		const size_t d = cfg_.d_model;
		const size_t hc = cfg_.hc_mult;
		const size_t res_dim = cfg_.residual_dim();
		const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);
		const WeightBundle pos_b = has_position_embd_
		                                   ? weight_bundle_from_tensor_view(position_embd_)
		                                   : WeightBundle{};
		const WeightBundle typ_b =
			has_token_type_embd_ ? weight_bundle_from_tensor_view(token_type_embd_)
					     : WeightBundle{};
		const float emb_scale =
			cfg_.is_bidirectional() ? cfg_.encoder.embed_scale : cfg_.embed_scale;
		std::vector<float> row_tmp;
		if (has_position_embd_ || has_token_type_embd_)
			row_tmp.resize(d);

		hidden_.resize(static_cast<size_t>(n_tokens) * res_dim);
		h_nextn_tokens_ = 0u;

		for (uint32_t t = 0; t < n_tokens; t++) {
			int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			float *dst0 = hidden_.data() + static_cast<size_t>(t) * res_dim;
			dequant_weight_row(emb_b, static_cast<uint64_t>(id), d, dst0);
			if (emb_scale != 1.0f) {
				for (size_t i = 0; i < d; i++)
					dst0[i] *= emb_scale;
			}
			if (has_position_embd_) {
				const uint64_t pos_idx =
					static_cast<uint64_t>(cfg_.encoder.pos_embd_offset) + t;
				if (pos_idx >= position_embd_.dims[1])
					return -EINVAL;
				dequant_weight_row(pos_b, pos_idx, d, row_tmp.data());
				for (size_t i = 0; i < d; i++)
					dst0[i] += row_tmp[i];
			}
			if (has_token_type_embd_) {
				const int32_t tid = token_type_ids ? token_type_ids[t] : 0;
				if (tid < 0 ||
				    static_cast<uint64_t>(tid) >= token_type_embd_.dims[1])
					return -EINVAL;
				dequant_weight_row(typ_b, static_cast<uint64_t>(tid), d,
				                   row_tmp.data());
				for (size_t i = 0; i < d; i++)
					dst0[i] += row_tmp[i];
			}
			if (!token_embd_norm_w_.empty()) {
				layernorm_vec(dst0, token_embd_norm_w_.data(),
				              token_embd_norm_b_.empty()
				                      ? nullptr
				                      : token_embd_norm_b_.data(),
				              dst0, static_cast<uint32_t>(d), cfg_.rms_eps);
			}
			if (!cfg_.has_altup()) {
				for (size_t c = 1; c < hc; c++)
					std::memcpy(dst0 + c * d, dst0, d * sizeof(float));
			}
		}
		if (cfg_.has_altup())
			altup_expand_rows(hidden_.data(), n_tokens);
		return 0;
	}

	int inject_token_embeddings(uint32_t n_tokens,
				    const uint32_t *row_indices,
				    const float *embeddings,
				    uint32_t n_rows) override
	{
		if (n_rows == 0u)
			return 0;
		if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u)
			return -EINVAL;
		const size_t d       = cfg_.d_model;
		const size_t hc      = cfg_.hc_mult;
		const size_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return -EINVAL;
		for (uint32_t i = 0u; i < n_rows; i++) {
			if (row_indices[i] >= n_tokens)
				return -EINVAL;
		}
		if (cfg_.has_altup()) {
			for (uint32_t i = 0u; i < n_rows; i++) {
				float *dst = hidden_.data() +
				             static_cast<size_t>(row_indices[i]) * res_dim;
				std::memcpy(dst, embeddings + static_cast<size_t>(i) * d,
				            d * sizeof(float));
				altup_expand_rows(dst, 1u);
			}
			return 0;
		}
		for (uint32_t i = 0u; i < n_rows; i++) {
			float *dst = hidden_.data() + static_cast<size_t>(row_indices[i]) * res_dim;
			const float *src = embeddings + static_cast<size_t>(i) * d;
			for (size_t c = 0u; c < hc; c++)
				std::memcpy(dst + c * d, src, d * sizeof(float));
		}
		return 0;
	}

	int set_deepstack_embeddings(uint32_t layer,
				     uint32_t n_tokens,
				     const uint32_t *row_indices,
				     const float *embeddings,
				     uint32_t n_rows) override
	{
		if (n_rows == 0u) {
			pending_deepstack_.erase(layer);
			return 0;
		}
		if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u)
			return -EINVAL;
		for (uint32_t i = 0u; i < n_rows; i++) {
			if (row_indices[i] >= n_tokens)
				return -EINVAL;
		}
		DeepStackEntry &e = pending_deepstack_[layer];
		e.rows.assign(row_indices, row_indices + n_rows);
		e.emb.assign(embeddings, embeddings + static_cast<size_t>(n_rows) * cfg_.d_model);
		return 0;
	}

	int set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens) override
	{
		pending_mrope_pos_.clear();
		if (n_tokens == 0u)
			return 0;
		if (!pos_3d || !cfg_.has_mrope() || mrope_axis_lut_.empty())
			return -EINVAL;
		pending_mrope_pos_.assign(pos_3d, pos_3d + static_cast<size_t>(n_tokens) * 3u);
		return 0;
	}

	int set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens) override
	{
		pending_bidir_max_k_.clear();
		if (!max_k_pos || n_tokens == 0u)
			return 0;
		pending_bidir_max_k_.assign(max_k_pos, max_k_pos + n_tokens);
		return 0;
	}

	void set_slot_mrope_delta(uint32_t slot_id, int32_t delta) override
	{
		if (slot_id < slot_mrope_delta_.size())
			slot_mrope_delta_[slot_id] = delta;
	}

	int32_t slot_mrope_delta(uint32_t slot_id) const override
	{
		return slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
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
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u)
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

		if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end, n_tokens);
		    swa_rc != 0)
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
						hidden_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(n_tokens) * res_dim));
			}
			float *reads_ptr = nullptr;
			if (want_scope && layers_[idx].uses_mhc && scope_wants_writes(n_tokens, /*batched=*/false)) {
				attn_reads.assign(static_cast<size_t>(n_tokens) * cfg_.hc_mult, 0.0f);
				reads_ptr = attn_reads.data();
			}
			if (layers_[idx].has_altup) {
				int rc = run_gemma3n_layer(idx, slot_id, pos, nullptr, n_tokens,
				                           /*batched=*/false, x_norm, block_out);
				if (rc != 0)
					return rc;
			} else {
				int rc = run_layer_attn_slot(idx, slot_id, pos, n_tokens, x_norm,
				                             block_out, inject, reads_ptr,
				                             tap_capture);
				if (rc != 0)
					return rc;
				run_layer_post_attn_and_ffn(l, layers_[idx], n_tokens,
				                            /*batched=*/false, x_norm, block_out,
				                            inject);
			}
			if (!pending_deepstack_.empty()) {
				auto ds = pending_deepstack_.find(l);
				if (ds != pending_deepstack_.end()) {
					const DeepStackEntry &e = ds->second;
					for (size_t r = 0u; r < e.rows.size(); r++) {
						if (e.rows[r] >= n_tokens)
							continue;
						float *dst = hidden_.data() + static_cast<size_t>(e.rows[r]) * res_dim;
						const float *src = e.emb.data() + r * d;
						for (uint32_t c = 0u; c < cfg_.hc_mult; c++)
							for (uint32_t i = 0u; i < d; i++)
								dst[static_cast<size_t>(c) * d + i] += src[i];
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

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		return run_layer_range_batched_impl(layer_start, layer_end, items, n_items,
						    /*allow_verify_runs=*/false);
	}

	int run_layer_range_verify_batched(uint32_t layer_start,
					   uint32_t layer_end,
					   const BatchItem *items,
					   uint32_t n_items) override
	{
		return run_layer_range_batched_impl(layer_start, layer_end, items, n_items,
						    /*allow_verify_runs=*/true);
	}

	int run_layer_range_batched_impl(uint32_t layer_start,
					 uint32_t layer_end,
					 const BatchItem *items,
					 uint32_t n_items,
					 bool allow_verify_runs)
	{
		pending_mrope_pos_.clear();
		pending_bidir_max_k_.clear();
		pending_deepstack_.clear();
		if (n_items == 0u)
			return 0;
		if (experts_only_ || slot_states_.empty())
			return -EINVAL;
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end)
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
		if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end, max_slot_run);
		    swa_rc != 0)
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
						hidden_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(n_items) * res_dim));
			}
			float *reads_ptr = nullptr;
			if (want_scope && layers_[idx].uses_mhc && scope_wants_writes(n_items, /*batched=*/true)) {
				attn_reads.assign(static_cast<size_t>(n_items) * cfg_.hc_mult, 0.0f);
				reads_ptr = attn_reads.data();
			}
			if (layers_[idx].has_altup) {
				int rc = run_gemma3n_layer(idx, 0u, 0u, items, n_items,
				                           /*batched=*/true, x_norm, block_out);
				if (rc != 0)
					return rc;
			} else {
				int rc = run_layer_attn_batched(idx, items, n_items, x_norm,
				                                block_out, inject, reads_ptr);
				if (rc != 0)
					return rc;
				run_layer_post_attn_and_ffn(l, layers_[idx], n_items,
				                            /*batched=*/true, x_norm, block_out,
				                            inject);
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

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out || n_tokens == 0u)
			return -EINVAL;
		if (!has_lm_head_)
			return -ENOTSUP;
		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return -EINVAL;

		const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const float *h_src = hidden_.data() + static_cast<size_t>(first_t) * res_dim;

		std::vector<float> normed(static_cast<size_t>(out_tokens) * d);
		if (cfg_.is_glm5()) {
			if (glm5_head_norm(h_src, out_tokens, output_norm_w_, normed.data()) != 0)
				return -EINVAL;
			/* Save the head-normed [out_tokens, d_model] hidden for MTP */
			h_nextn_ = normed;
			h_nextn_tokens_ = out_tokens;
		} else if (cfg_.has_altup()) {
			std::vector<float> collapsed(static_cast<size_t>(out_tokens) * d);
			altup_unembed_rows(h_src, out_tokens, collapsed.data());
			rmsnorm_rows(collapsed.data(), output_norm_w_.data(), normed.data(),
			             out_tokens, d, cfg_.rms_eps);
			h_nextn_ = normed;
			h_nextn_tokens_ = out_tokens;
		} else if (cfg_.has_mhc()) {
			/* Save pre-head [out_tokens, hc_mult * d_model] for MTP */
			h_nextn_.assign(h_src, h_src + static_cast<size_t>(out_tokens) * res_dim);
			h_nextn_tokens_ = out_tokens;
			run_hc_mix(h_src, output_hc_head_, out_tokens, normed.data(), nullptr);
		} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
			layernorm_rows(h_src, output_norm_w_.data(),
			               output_norm_b_.empty() ? nullptr : output_norm_b_.data(),
			               normed.data(), out_tokens, d, cfg_.rms_eps);
			/* Save post-output_norm [out_tokens, d_model] for MTP */
			h_nextn_ = normed;
			h_nextn_tokens_ = out_tokens;
		} else {
			rmsnorm_rows(h_src, output_norm_w_.data(), normed.data(),
				     out_tokens, d, cfg_.rms_eps);
			/* Save post-output_norm [out_tokens, d_model] for MTP */
			h_nextn_ = normed;
			h_nextn_tokens_ = out_tokens;
		}

		matmul(normed.data(), out_tokens, lm_head_, nullptr, logits_out);
		apply_logit_scale(logits_out, static_cast<size_t>(out_tokens) * cfg_.vocab_size,
		                  cfg_.logit_scale);
		apply_logit_softcap(logits_out, static_cast<size_t>(out_tokens) * cfg_.vocab_size,
		                    cfg_.final_logit_softcap);
		return 0;
	}

	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override
	{
		if (!has_head_ || !out_hidden || n_tokens == 0u)
			return -EINVAL;
		const uint32_t d       = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return -EINVAL;

		if (cfg_.is_glm5()) {
			if (glm5_head_norm(hidden_.data(), n_tokens, output_norm_w_, out_hidden) != 0)
				return -EINVAL;
		} else if (cfg_.has_altup()) {
			std::vector<float> collapsed(static_cast<size_t>(n_tokens) * d);
			altup_unembed_rows(hidden_.data(), n_tokens, collapsed.data());
			if (output_norm_w_.empty()) {
				std::memcpy(out_hidden, collapsed.data(),
				            static_cast<size_t>(n_tokens) * d * sizeof(float));
			} else {
				rmsnorm_rows(collapsed.data(), output_norm_w_.data(), out_hidden,
				             n_tokens, d, cfg_.rms_eps);
			}
		} else if (cfg_.has_mhc()) {
			run_hc_mix(hidden_.data(), output_hc_head_, n_tokens, out_hidden, nullptr);
		} else if (output_norm_w_.empty()) {
			std::memcpy(out_hidden, hidden_.data(),
			            static_cast<size_t>(n_tokens) * d * sizeof(float));
		} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
			layernorm_rows(hidden_.data(), output_norm_w_.data(),
			               output_norm_b_.empty() ? nullptr : output_norm_b_.data(),
			               out_hidden, n_tokens, d, cfg_.rms_eps);
		} else {
			rmsnorm_rows(hidden_.data(), output_norm_w_.data(), out_hidden, n_tokens, d, cfg_.rms_eps);
		}
		return 0;
	}

	void set_scope_context(const scope::ScopePlan *plan,
			       scope::ScopeStepCapture *capture) override
	{
		scope_plan_    = plan;
		scope_capture_ = capture;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
	}

	void set_scope_context_batched(const scope::ScopePlan *const *plans,
				       scope::ScopeStepCapture *const *captures,
				       uint32_t n_items) override
	{
		scope_plan_    = nullptr;
		scope_capture_ = nullptr;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
		if (plans && n_items > 0u) {
			scope_batch_plans_.assign(plans, plans + n_items);
			if (captures)
				scope_batch_captures_.assign(captures, captures + n_items);
			else
				scope_batch_captures_.assign(n_items, nullptr);
		}
	}

	int collapse_hc_hidden(const float *res_rows,
			       uint32_t n_rows,
			       float *d_model_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!res_rows || !d_model_out || n_rows == 0u)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		if (cfg_.is_glm5()) {
			const uint32_t hc = cfg_.hc_mult;
			for (uint32_t t = 0u; t < n_rows; t++) {
				const float *src = res_rows + static_cast<size_t>(t) * hc * d;
				float *dst       = d_model_out + static_cast<size_t>(t) * d;
				for (uint32_t i = 0u; i < d; i++) {
					float s = 0.0f;
					for (uint32_t c = 0u; c < hc; c++)
						s += src[static_cast<size_t>(c) * d + i];
					dst[i] = s / static_cast<float>(hc);
				}
			}
			return 0;
		}
		if (cfg_.has_altup()) {
			altup_unembed_rows(res_rows, n_rows, d_model_out);
			return 0;
		}
		if (cfg_.has_mhc()) {
			run_hc_mix(res_rows, output_hc_head_, n_rows, d_model_out, nullptr);
			return 0;
		}
		std::memcpy(d_model_out, res_rows, static_cast<size_t>(n_rows) * d * sizeof(float));
		return 0;
	}

	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!d_model_rows || !logits_out || n_rows == 0u)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		if (cfg_.has_mhc() && !cfg_.is_glm5()) {
			matmul(d_model_rows, n_rows, lm_head_, nullptr, logits_out);
			return 0;
		}
		if (output_norm_w_.size() != d)
			return -EINVAL;
		std::vector<float> normed(static_cast<size_t>(n_rows) * d);
		if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
			layernorm_rows(d_model_rows, output_norm_w_.data(),
			               output_norm_b_.empty() ? nullptr : output_norm_b_.data(),
			               normed.data(), n_rows, d, cfg_.rms_eps);
		} else {
			rmsnorm_rows(d_model_rows, output_norm_w_.data(), normed.data(), n_rows, d,
			             cfg_.rms_eps);
		}
		matmul(normed.data(), n_rows, lm_head_, nullptr, logits_out);
		apply_logit_scale(logits_out, static_cast<size_t>(n_rows) * cfg_.vocab_size,
		                  cfg_.logit_scale);
		apply_logit_softcap(logits_out, static_cast<size_t>(n_rows) * cfg_.vocab_size,
		                    cfg_.final_logit_softcap);
		return 0;
	}

	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override
	{
		tap_stage_rows_ = 0u;
		if (layer_ids.empty()) {
			tap_layer_ids_.clear();
			return 0;
		}
		if (experts_only_ || layers_.empty())
			return -ENOTSUP;
		for (size_t i = 0u; i < layer_ids.size(); i++) {
			if (layer_ids[i] < layer_start_ || layer_ids[i] >= layer_end_)
				return -EINVAL;
			for (size_t j = 0u; j < i; j++) {
				if (layer_ids[j] == layer_ids[i])
					return -EINVAL;
			}
		}
		if (int src = tap_layers_supported(layer_ids); src != 0)
			return src;
		if (dflash2_runner_.is_initialized() &&
		    layer_ids != dflash2_runner_.config().target_layer_ids)
			return -EINVAL;
		if (eagle3_runner_.is_initialized() &&
		    layer_ids != eagle3_runner_.config().target_layer_ids)
			return -EINVAL;
		tap_layer_ids_ = layer_ids;
		return 0;
	}

	SidecarDrafterHost *sidecar_drafter_host() override
	{
		return &sidecar_host_;
	}

	/* ------------------------------------------------------------------ */
	/* DFlash2 & EAGLE-3 sidecar drafter helpers (exposed via SidecarHost) */
	/* ------------------------------------------------------------------ */

	int load_dflash2_drafter(const std::string &dir, std::string *err)
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (experts_only_ || layers_.empty())
			return fail(-EINVAL, "DFlash2 needs a backend that owns the target trunk layers");
		if (eagle3_runner_.is_initialized())
			return fail(-EBUSY, "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

		DFlash2ModelStore store;
		std::string       sub_err;
		int rc = store.open(dir, &sub_err);
		if (rc != 0)
			return fail(rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);
		const DFlash2Config  &dc = store.config();
		const DFlash2Weights &dw = store.weights();
		if (dw.target_hidden_size != cfg_.d_model) {
			return fail(-EINVAL, "DFlash2 target_hidden_size " + std::to_string(dw.target_hidden_size) +
						     " != target d_model " + std::to_string(cfg_.d_model));
		}
		for (uint32_t id : dc.target_layer_ids) {
			if (id < layer_start_ || id >= layer_end_) {
				return fail(-EINVAL, "DFlash2 target layer " + std::to_string(id) +
							     " is not an owned trunk layer [" + std::to_string(layer_start_) + ", " +
							     std::to_string(layer_end_) + ")");
			}
		}
		if (std::string why; tap_layers_supported(dc.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "DFlash2 target_layer_ids: " + why);

		/* A sidecar checkpoint without its own tables drafts through the target's embedding and lm_head. */
		const bool same_width       = (dc.hidden_size == cfg_.d_model);
		const bool use_target_embed = dw.embed_tokens_w.empty();
		const bool use_target_head  = dw.lm_head_w.empty();
		if (use_target_embed && !(has_embed_ && same_width))
			return fail(-EINVAL, "DFlash2 checkpoint has no embed_tokens and no target embedding of its width");
		if (use_target_head && !(has_head_ && same_width && lm_head_.dims[0] == dc.hidden_size))
			return fail(-EINVAL, "DFlash2 checkpoint has no lm_head and no target lm_head of its width");

		DFlash2CpuRunner runner;
		rc = runner.init(store, &sub_err, cfg_.vocab_size);
		if (rc != 0)
			return fail(rc, "DFlash2 init: " + sub_err);
		if (runner.config().vocab_size != cfg_.vocab_size) {
			return fail(-EINVAL, "DFlash2 vocab_size " + std::to_string(runner.config().vocab_size) +
						     " != target vocab_size " + std::to_string(cfg_.vocab_size));
		}

		dflash2_runner_       = std::move(runner);
		dflash2_target_embed_ = use_target_embed;
		dflash2_target_head_  = use_target_head;
		tap_layer_ids_        = dflash2_runner_.config().target_layer_ids;
		tap_stage_rows_       = 0u;
		dflash2_restart(0u);
		return 0;
	}

	int commit_dflash2_taps(uint32_t n_accepted_tokens)
	{
		if (n_accepted_tokens > tap_stage_rows_)
			return -EINVAL;
		const uint32_t n = n_accepted_tokens;
		if (n == 0u) {
			tap_stage_rows_ = 0u;
			return 0;
		}
		if (!dflash2_runner_.is_initialized())
			return -ENOTSUP;

		const size_t   row_dim   = tap_layer_ids_.size() * static_cast<size_t>(cfg_.d_model);
		const uint64_t first_pos = tap_stage_pos_;
		/* Rows that do not continue the committed context (first commit of a slot, restored prefix, gap) restart it. */
		if (first_pos != dflash2_next_pos_)
			dflash2_restart(first_pos);
		tap_pending_.insert(tap_pending_.end(), tap_stage_.begin(),
				    tap_stage_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(n) * row_dim));
		tap_pending_rows_ += n;
		dflash2_next_pos_ = first_pos + n;
		tap_stage_rows_   = 0u;

		/* Only the newest kv_capacity() rows can ever be attended: bound the backlog of a long prefill. */
		const size_t cap = dflash2_runner_.kv_capacity();
		if (tap_pending_rows_ > cap) {
			const size_t drop = tap_pending_rows_ - cap;
			tap_pending_.erase(tap_pending_.begin(),
					   tap_pending_.begin() + static_cast<ptrdiff_t>(drop * row_dim));
			tap_pending_rows_ = cap;
			(void)dflash2_runner_.rollback_kv(0u);
			dflash2_origin_ = dflash2_next_pos_ - cap;
		}
		return 0;
	}

	int run_dflash2_draft_block(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	                            std::vector<int32_t> &out_tokens,
	                            std::vector<float> *out_logits, std::string *err)
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		if (!dflash2_runner_.is_initialized()) {
			if (err)
				*err = "no DFlash2 drafter is loaded";
			return -ENOTSUP;
		}
		if (max_drafts == 0u)
			return 0;
		/* A draft that does not follow the committed context (restored prefix, rewind) starts from an empty one. */
		if (pos != dflash2_next_pos_)
			dflash2_restart(pos);

		/*
		 * The drafter runs at the width of a plain residual stream whatever the target's: an embedding row is
		 * d_model wide (stream 0 of the hc_mult replicas embed_tokens() writes) and the lm_head, mHC targets
		 * included, takes a d_model-wide row, here the drafter's own final-norm output.
		 */
		DFlash2CpuRunner::EmbedFn embed_fn;
		if (dflash2_target_embed_) {
			embed_fn = [this](const int32_t *toks, size_t count, float *out_h) {
				const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);
				for (size_t i = 0u; i < count; i++) {
					dequant_weight_row(emb_b, static_cast<uint64_t>(toks[i]), cfg_.d_model,
							   out_h + i * cfg_.d_model);
				}
			};
		}
		DFlash2CpuRunner::HeadFn head_fn;
		if (dflash2_target_head_) {
			head_fn = [this](const float *rows, size_t n_rows, float *logits) {
				matmul(rows, static_cast<uint32_t>(n_rows), lm_head_, nullptr, logits);
			};
		}

		std::vector<int32_t> tokens;
		std::vector<float>   logits;
		const uint32_t vpos = static_cast<uint32_t>(pos - dflash2_origin_);
		int rc = dflash2_runner_.draft_block(anchor_token, tap_pending_.data(), tap_pending_rows_, vpos,
						     embed_fn, head_fn, tokens, out_logits ? &logits : nullptr, err);
		if (rc != 0)
			return rc;
		tap_pending_.clear();
		tap_pending_rows_ = 0u;
		if (tokens.size() > max_drafts)
			tokens.resize(max_drafts);
		if (out_logits) {
			logits.resize(tokens.size() * static_cast<size_t>(cfg_.vocab_size));
			*out_logits = std::move(logits);
		}
		out_tokens = std::move(tokens);
		return 0;
	}

	int rollback_dflash2_kv(size_t new_kv_len, std::string *err)
	{
		if (!dflash2_runner_.is_initialized())
			return 0;
		if (new_kv_len > dflash2_next_pos_) {
			if (err)
				*err = "cannot roll the DFlash2 context forward past its committed end";
			return -ERANGE;
		}
		if (new_kv_len <= dflash2_origin_) {
			dflash2_restart(new_kv_len);
			tap_stage_rows_ = 0u;
			return 0;
		}
		const size_t virt     = static_cast<size_t>(new_kv_len - dflash2_origin_);
		const size_t ingested = dflash2_runner_.kv_len();
		const size_t row_dim  = dflash2_runner_.config().target_layer_ids.size() *
					static_cast<size_t>(dflash2_runner_.config().target_hidden_size);
		if (virt < ingested) {
			int rc = dflash2_runner_.rollback_kv(virt, err);
			if (rc != 0)
				return rc;
			tap_pending_.clear();
			tap_pending_rows_ = 0u;
		} else {
			tap_pending_rows_ = virt - ingested;
			tap_pending_.resize(tap_pending_rows_ * row_dim);
		}
		dflash2_next_pos_ = new_kv_len;
		tap_stage_rows_   = 0u;
		return 0;
	}

	int reset_dflash2_state()
	{
		dflash2_restart(0u);
		tap_stage_rows_ = 0u;
		return 0;
	}

	uint32_t dflash2_block_size() const
	{
		return dflash2_runner_.is_initialized() ? dflash2_runner_.config().block_size : 0u;
	}

	/* ------------------------------------------------------------------ */
	/* EAGLE-3 multi-layer feature-fusion drafter (slot 0)                */
	/* ------------------------------------------------------------------ */

	int load_eagle3_drafter(const std::string &dir, std::string *err)
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (experts_only_ || layers_.empty())
			return fail(-EINVAL, "EAGLE-3 needs a backend that owns the target trunk layers");
		if (dflash2_runner_.is_initialized())
			return fail(-EBUSY, "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

		Eagle3ModelStore store;
		std::string      sub_err;
		int rc = store.open(dir, cfg_.n_layers, &sub_err);
		if (rc != 0)
			return fail(rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);
		const Eagle3Config  &ec = store.config();
		const Eagle3Weights &ew = store.weights();
		if (ew.target_hidden_size != cfg_.d_model) {
			return fail(-EINVAL, "EAGLE-3 target_hidden_size " + std::to_string(ew.target_hidden_size) +
						     " != target d_model " + std::to_string(cfg_.d_model));
		}
		if (ec.target_layer_ids.size() != ew.n_taps) {
			return fail(-EINVAL, "EAGLE-3 target_layer_ids count does not match fc.weight tap count");
		}
		for (uint32_t id : ec.target_layer_ids) {
			if (id < layer_start_ || id >= layer_end_) {
				return fail(-EINVAL, "EAGLE-3 target layer " + std::to_string(id) +
							     " is not an owned trunk layer");
			}
		}
		if (std::string why; tap_layers_supported(ec.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "EAGLE-3 target_layer_ids: " + why);

		const bool same_width       = (ec.hidden_size == cfg_.d_model);
		const bool use_target_embed = ew.embed_tokens_w.empty();
		const bool use_target_head  = ew.lm_head_w.empty();
		if (use_target_embed && !(has_embed_ && same_width))
			return fail(-EINVAL, "EAGLE-3 checkpoint has no embed_tokens and no target embedding of its width");
		if (use_target_head && !(has_head_ && same_width && lm_head_.dims[0] == ec.hidden_size))
			return fail(-EINVAL, "EAGLE-3 checkpoint has no lm_head and no target lm_head of its width");

		Eagle3CpuRunner runner;
		rc = runner.init(store, &sub_err, cfg_.vocab_size);
		if (rc != 0)
			return fail(rc, "EAGLE-3 init: " + sub_err);
		if (runner.config().vocab_size != cfg_.vocab_size) {
			return fail(-EINVAL, "EAGLE-3 vocab_size " + std::to_string(runner.config().vocab_size) +
						     " != target vocab_size " + std::to_string(cfg_.vocab_size));
		}
		if (use_target_head &&
		    (runner.config().effective_draft_vocab() != cfg_.vocab_size ||
		     lm_head_.dims[1] != cfg_.vocab_size)) {
			return fail(-EINVAL, "EAGLE-3 checkpoint omits lm_head.weight but draft_vocab_size (" +
						     std::to_string(runner.config().effective_draft_vocab()) +
						     ") != target vocab_size (" + std::to_string(cfg_.vocab_size) + ")");
		}

		eagle3_runner_       = std::move(runner);
		eagle3_target_embed_ = use_target_embed;
		eagle3_target_head_  = use_target_head;
		eagle3_origin_       = 0u;
		eagle3_next_pos_     = 0u;
		tap_layer_ids_       = eagle3_runner_.config().target_layer_ids;
		tap_stage_rows_      = 0u;
		eagle3_runner_.reset();
		return 0;
	}

	int commit_eagle3_taps(const int32_t *accepted_tokens, uint32_t n_accepted_tokens)
	{
		if (n_accepted_tokens > tap_stage_rows_)
			return -EINVAL;
		if (n_accepted_tokens == 0u) {
			tap_stage_rows_ = 0u;
			return 0;
		}
		if (!eagle3_runner_.is_initialized())
			return -ENOTSUP;
		if (!accepted_tokens)
			return -EINVAL;
		for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
			if (accepted_tokens[i] < 0 ||
			    static_cast<uint32_t>(accepted_tokens[i]) >= cfg_.vocab_size) {
				return -EINVAL;
			}
		}

		const uint64_t first_pos = tap_stage_pos_;
		if (first_pos != eagle3_next_pos_) {
			eagle3_runner_.reset();
			eagle3_origin_   = first_pos;
			eagle3_next_pos_ = first_pos;
		}

		Eagle3CpuRunner::EmbedFn emb_fn;
		if (eagle3_target_embed_) {
			emb_fn = [this](const int32_t *toks, size_t count, float *out_h) {
				const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);
				const uint32_t     d     = cfg_.d_model;
				for (size_t i = 0u; i < count; i++) {
					const int32_t t = toks[i];
					if (t >= 0 && static_cast<uint32_t>(t) < cfg_.vocab_size) {
						dequant_weight_row(emb_b, static_cast<uint64_t>(t), d,
								   out_h + i * d);
					} else {
						std::memset(out_h + i * d, 0, d * sizeof(float));
					}
				}
			};
		}
		int rc = eagle3_runner_.commit_target_taps(accepted_tokens, tap_stage_.data(),
							   n_accepted_tokens, tap_stage_pos_, emb_fn);
		tap_stage_rows_ = 0u;
		if (rc == 0)
			eagle3_next_pos_ = first_pos + n_accepted_tokens;
		return rc;
	}

	int run_eagle3_draft_chain(int32_t anchor_token, uint32_t pos, uint32_t n_steps,
	                           std::vector<int32_t> &out_tokens, std::vector<float> *out_logits,
	                           std::string *err)
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		if (!eagle3_runner_.is_initialized()) {
			if (err)
				*err = "no EAGLE-3 drafter is loaded";
			return -ENOTSUP;
		}
		if (n_steps == 0u)
			return 0;
		if (pos != eagle3_next_pos_) {
			eagle3_runner_.reset();
			eagle3_origin_   = pos;
			eagle3_next_pos_ = pos;
			if (err)
				*err = "EAGLE-3 draft position does not match committed tap context";
			return -EINVAL;
		}

		Eagle3CpuRunner::EmbedFn emb_fn;
		if (eagle3_target_embed_) {
			emb_fn = [this](const int32_t *toks, size_t count, float *out_h) {
				const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);
				const uint32_t     d     = cfg_.d_model;
				for (size_t i = 0u; i < count; i++) {
					const int32_t t = toks[i];
					if (t >= 0 && static_cast<uint32_t>(t) < cfg_.vocab_size) {
						dequant_weight_row(emb_b, static_cast<uint64_t>(t), d,
								   out_h + i * d);
					} else {
						std::memset(out_h + i * d, 0, d * sizeof(float));
					}
				}
			};
		}
		Eagle3CpuRunner::HeadFn head_fn;
		if (eagle3_target_head_) {
			head_fn = [this](const float *hid_rows, size_t n_rows, float *out_l) {
				matmul(hid_rows, static_cast<uint32_t>(n_rows), lm_head_, nullptr, out_l);
			};
		}
		return eagle3_runner_.draft_chain(anchor_token, pos, n_steps, emb_fn, head_fn,
						  out_tokens, out_logits, err);
	}

	int rollback_eagle3_kv(size_t new_kv_len, std::string *err)
	{
		tap_stage_rows_ = 0u;
		if (!eagle3_runner_.is_initialized())
			return 0;
		const size_t old_kv_len = eagle3_runner_.kv_len();
		const int    rc         = eagle3_runner_.rollback_kv(new_kv_len, err);
		if (rc == 0) {
			if (new_kv_len == 0u) {
				eagle3_origin_   = 0u;
				eagle3_next_pos_ = 0u;
			} else if (new_kv_len < old_kv_len) {
				eagle3_next_pos_ = eagle3_origin_ + new_kv_len;
			}
		}
		return rc;
	}

	int reset_eagle3_state()
	{
		tap_stage_rows_ = 0u;
		eagle3_origin_   = 0u;
		eagle3_next_pos_ = 0u;
		eagle3_runner_.reset();
		return 0;
	}

	bool has_eagle3_drafter() const
	{
		return eagle3_runner_.is_initialized();
	}

	/* Stage the tap rows of a slot-0 forward; only a call that spans every tap layer can produce a complete row. */
	bool tap_stage_begin(uint32_t layer_start,
			     uint32_t layer_end,
			     uint32_t slot_id,
			     uint32_t pos,
			     uint32_t n_tokens)
	{
		tap_stage_rows_ = 0u;
		if (tap_layer_ids_.empty() || slot_id != 0u)
			return false;
		/* An mHC tap is read at the entry of the next layer, which therefore has to run in this call too. */
		const uint32_t tap_reach = cfg_.has_mhc() ? 1u : 0u;
		for (uint32_t id : tap_layer_ids_) {
			if (id < layer_start || id + tap_reach >= layer_end)
				return false;
		}
		tap_stage_.resize(static_cast<size_t>(n_tokens) * tap_layer_ids_.size() * cfg_.d_model);
		tap_stage_pos_ = pos;
		return true;
	}

	/* Whether every layer of `ids` (all inside [layer_start_, layer_end_)) can be tapped on this target. */
	int tap_layers_supported(const std::vector<uint32_t> &ids, std::string *why = nullptr) const
	{
		if (cfg_.is_glm5() || cfg_.has_altup() ||
		    (cfg_.has_mhc() && cfg_.mhc_variant != MhcVariant::Qwen4Exp)) {
			if (why)
				*why = "DFlash2/EAGLE-3 taps are not defined for GLM-5, AltUp, or "
				       "non-Qwen4Exp mHC trunks";
			return -ENOTSUP;
		}
		if (!cfg_.has_mhc())
			return 0;
		for (uint32_t id : ids) {
			if (id + 1u >= layer_end_ || !layers_[id + 1u - layer_start_].uses_mhc) {
				if (why)
					*why = "an mHC DFlash2 tap L reads the hc_attn readout at the entry of layer L + 1, which this "
					       "backend does not own for L = " + std::to_string(id);
				return -ENOTSUP;
			}
		}
		return 0;
	}

	/* Store `n_tokens` d_model-wide rows (row stride d_model) into the column block of tap k. */
	void tap_stage_store(size_t k, const float *rows, uint32_t n_tokens)
	{
		const size_t d      = cfg_.d_model;
		const size_t n_taps = tap_layer_ids_.size();
		for (uint32_t t = 0u; t < n_tokens; t++)
			std::memcpy(tap_stage_.data() + static_cast<size_t>(t) * n_taps * d + k * d,
				    rows + static_cast<size_t>(t) * d, d * sizeof(float));
	}

	/* Copy the residual after `layer` (a plain d_model-wide trunk) into every tap column block that listens to it. */
	void tap_stage_capture(uint32_t layer, uint32_t n_tokens)
	{
		for (size_t k = 0u; k < tap_layer_ids_.size(); k++) {
			if (tap_layer_ids_[k] == layer)
				tap_stage_store(k, hidden_.data(), n_tokens);
		}
	}

	/*
	 * mHC trunk: tap L is the hc_attn readout (`mixed_out`, [n_tokens, d_model]) at the entry of layer L + 1, so the
	 * attention-stage mix `x_norm` of layer `layer` feeds the taps listening to layer - 1.
	 */
	void tap_stage_capture_mixed(uint32_t layer, const float *x_norm, uint32_t n_tokens)
	{
		if (layer == 0u)
			return;
		for (size_t k = 0u; k < tap_layer_ids_.size(); k++) {
			if (tap_layer_ids_[k] == layer - 1u)
				tap_stage_store(k, x_norm, n_tokens);
		}
	}

	/* Forget the drafter context and restart it at absolute position `at`. */
	void dflash2_restart(uint64_t at)
	{
		if (dflash2_runner_.is_initialized())
			(void)dflash2_runner_.rollback_kv(0u);
		tap_pending_.clear();
		tap_pending_rows_ = 0u;
		dflash2_origin_   = at;
		dflash2_next_pos_ = at;
	}

	void clear_dflash2()
	{
		dflash2_runner_       = DFlash2CpuRunner{};
		dflash2_target_embed_ = false;
		dflash2_target_head_  = false;
		tap_layer_ids_.clear();
		std::vector<float>().swap(tap_stage_);
		std::vector<float>().swap(tap_pending_);
		tap_stage_rows_   = 0u;
		tap_stage_pos_    = 0u;
		tap_pending_rows_ = 0u;
		dflash2_origin_   = 0u;
		dflash2_next_pos_ = 0u;
	}

	void clear_eagle3()
	{
		eagle3_runner_       = Eagle3CpuRunner{};
		eagle3_target_embed_ = false;
		eagle3_target_head_  = false;
		eagle3_origin_       = 0u;
		eagle3_next_pos_     = 0u;
		tap_layer_ids_.clear();
		std::vector<float>().swap(tap_stage_);
		tap_stage_rows_ = 0u;
		tap_stage_pos_  = 0u;
	}

	int write_hidden_to_shared(macrdna_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!shared || n_tokens == 0u)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (hidden_.size() < n_elems)
			return -EINVAL;
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		write_floats_wire(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset,
				  hidden_.data(), n_elems, wire_f32);
		return 0;
	}

	int read_hidden_from_shared(macrdna_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		hidden_.resize(n_elems);
		read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset,
				 hidden_.data(), n_elems, wire_f32);
		h_nextn_tokens_ = 0u;
		return 0;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		return state_coord_.layer_state_bytes(cfg_, layer, n_tokens);
	}

	int export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens,
		                                         shared, byte_offset, true, *this);
	}

	int import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens,
		                                         shared, byte_offset, false, *this);
	}

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t mtp_seq_len,
					StateSnapshot &out) override
	{
		const int rc = state_coord_.capture_state_snapshot_slot(slot_id, seq_len, mtp_seq_len, out, *this);
		if (rc == 0)
			out.mrope_delta = slot_mrope_delta(slot_id);
		return rc;
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len = 0u,
					uint32_t skip_kv_blocks = 0u) override
	{
		const int rc = state_coord_.restore_state_snapshot_slot(
			slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
		if (rc == 0)
			set_slot_mrope_delta(slot_id, snap.mrope_delta);
		return rc;
	}

	int restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                       uint32_t restore_seq_len = 0u,
	                                       uint32_t skip_kv_blocks = 0u) override
	{
		const int rc = state_coord_.restore_state_snapshot_prefix_slot(
			slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
		if (rc == 0)
			set_slot_mrope_delta(slot_id, snap.mrope_delta);
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Heterogeneous MoE expert-split primitives               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin_slot(uint32_t layer,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_local_out_.clear();
		struct SplitPendingErrorGuard {
			CpuRefBackend *self;
			bool armed = true;
			~SplitPendingErrorGuard()
			{
				if (armed) {
					self->pending_mrope_pos_.clear();
					self->pending_bidir_max_k_.clear();
					self->pending_deepstack_.clear();
				}
			}
		} split_err_guard{this};
		if (!pending_mrope_pos_.empty() &&
		    pending_mrope_pos_.size() != static_cast<size_t>(n_tokens) * 3u)
			return -EINVAL;
		if (!pending_bidir_max_k_.empty() && pending_bidir_max_k_.size() != n_tokens)
			return -EINVAL;
		if (experts_only_ || !shared || !out_remote_active || n_tokens == 0u ||
		    slot_id >= slot_states_.size())
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_ ||
		    slot_states_[slot_id].size() != layers_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];

		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int vrc = validate_split_moe_shared(shared, n_tokens, in_offset, route_offset, wire_f32, info);
		if (vrc != 0)
			return vrc;

		if (int swa_rc = validate_swa_ring_chunk(layer, layer + 1u, n_tokens); swa_rc != 0)
			return swa_rc;
		if (layer_kind_has_kv(lw.kind) && state_coord_.has_paged_kv() &&
		    state_coord_.layer_swa_ring_blocks(idx) == 0u) {
			int erc = state_coord_.ensure_writable_slot_blocks(slot_id, pos, n_tokens);
			if (erc != 0)
				return erc;
		}

		const bool want_scope = scope_active_for_step(n_tokens, /*batched=*/false);
		split_batched_ = false;
		split_pos_ = pos;
		split_batch_items_.clear();
		split_pre_hidden_.clear();
		std::vector<float> attn_reads;
		float *reads_ptr = nullptr;
		if (want_scope) {
			scope_prepare_step(n_tokens, /*batched=*/false);
			if (scope_wants_writes(n_tokens, /*batched=*/false)) {
				split_pre_hidden_.assign(
					hidden_.begin(),
					hidden_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(n_tokens) * res_dim));
				if (lw.uses_mhc) {
					attn_reads.assign(static_cast<size_t>(n_tokens) * cfg_.hc_mult, 0.0f);
					reads_ptr = attn_reads.data();
				}
			}
		}

		std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
		std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
		std::vector<float> attn_inject;

		int rc = run_layer_attn_slot(idx, slot_id, pos, n_tokens, x_norm, block_out, attn_inject, reads_ptr);
		if (rc != 0)
			return rc;
		if (reads_ptr)
			scope_record_reads(layer, reads_ptr, n_tokens, /*batched=*/false);

		split_err_guard.armed = false;
		return finish_split_moe_route(layer, lw, x_norm, block_out, attn_inject, n_tokens,
		                              /*batched=*/false, remote_exp_start, remote_exp_end,
		                              info, in_offset, route_offset, wire_f32,
		                              out_remote_active);
	}

	int run_layer_split_moe_begin_batched(uint32_t layer,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      macrdna_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		/* Multimodal inputs are single-slot only; never leak them into a batched step. */
		pending_mrope_pos_.clear();
		pending_bidir_max_k_.clear();
		pending_deepstack_.clear();
		if (n_items == 0u)
			return 0;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_local_out_.clear();
		if (experts_only_ || !shared || !out_remote_active || slot_states_.empty())
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		for (uint32_t i = 0u; i < n_items; i++) {
			if (slot_states_[items[i].slot_id].size() != layers_.size())
				return -EINVAL;
		}

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];

		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_items) * res_dim)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		vrc = validate_split_moe_shared(shared, n_items, in_offset, route_offset, wire_f32, info);
		if (vrc != 0)
			return vrc;

		if (layer_kind_has_kv(lw.kind) && state_coord_.has_paged_kv()) {
			int erc = state_coord_.ensure_writable_batch_blocks(items, n_items);
			if (erc != 0)
				return erc;
		}

		const bool want_scope = scope_active_for_step(n_items, /*batched=*/true);
		split_batched_ = true;
		split_pos_ = 0u;
		split_batch_items_.assign(items, items + n_items);
		split_pre_hidden_.clear();
		std::vector<float> attn_reads;
		float *reads_ptr = nullptr;
		if (want_scope) {
			scope_prepare_step(n_items, /*batched=*/true);
			if (scope_wants_writes(n_items, /*batched=*/true)) {
				split_pre_hidden_.assign(
					hidden_.begin(),
					hidden_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(n_items) * res_dim));
				if (lw.uses_mhc) {
					attn_reads.assign(static_cast<size_t>(n_items) * cfg_.hc_mult, 0.0f);
					reads_ptr = attn_reads.data();
				}
			}
		}

		std::vector<float> x_norm(static_cast<size_t>(n_items) * d);
		std::vector<float> block_out(static_cast<size_t>(n_items) * d);
		std::vector<float> attn_inject;

		int rc = run_layer_attn_batched(idx, items, n_items, x_norm, block_out, attn_inject, reads_ptr);
		if (rc != 0)
			return rc;
		if (reads_ptr)
			scope_record_reads(layer, reads_ptr, n_items, /*batched=*/true);

		return finish_split_moe_route(layer, lw, x_norm, block_out, attn_inject, n_items,
		                              /*batched=*/true, remote_exp_start, remote_exp_end,
		                              info, in_offset, route_offset, wire_f32,
		                              out_remote_active);
	}

	int run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens) override
	{
		if (experts_only_ || layer != split_layer_ || n_tokens != split_n_tokens_)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		const uint32_t d = cfg_.d_model;
		split_local_out_.assign(static_cast<size_t>(n_tokens) * d, 0.0f);

		if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind)) {
			/* Mixer-only single-sublayer block already added its residual in begin. */
			return 0;
		}
		if (lw.is_moe) {
			run_moe_routed_subset(lw, split_x_norm_.data(), n_tokens,
					      split_exp_ids_.data(), split_exp_weights_.data(),
					      exp_start_, exp_end_, split_local_out_.data());

			if (lw.has_shared_expert)
				accumulate_shared_expert(lw, split_x_norm_.data(), n_tokens, split_local_out_.data());
		} else {
			run_swiglu_ffn(lw, split_x_norm_.data(), n_tokens, split_local_out_.data());
		}

		return 0;
	}

	int run_layer_split_moe_finish(uint32_t layer,
				       uint32_t n_tokens,
				       macrdna_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
		if (experts_only_ || layer != split_layer_ || n_tokens != split_n_tokens_)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		const uint32_t d = cfg_.d_model;
		const size_t n_elems = static_cast<size_t>(n_tokens) * d;
		if (split_local_out_.size() != n_elems ||
		    hidden_.size() < static_cast<size_t>(n_tokens) * cfg_.residual_dim())
			return -EINVAL;

		if (has_remote) {
			if (!shared)
				return -EINVAL;
			struct macrdna_metal_buf_info info;
			int rc = macrdna_metal_buf_get_info(shared, &info);
			if (rc != 0 || !info.cpu_ptr)
				return rc != 0 ? rc : -EIO;

			const size_t out_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (out_offset > info.size || out_bytes > info.size - out_offset)
				return -EINVAL;
			if (wire_f32 && (out_offset & 3u) != 0u)
				return -EINVAL;
			if (!wire_f32 && (out_offset & 1u) != 0u)
				return -EINVAL;

			std::vector<float> remote_out(n_elems);
			read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
					 remote_out.data(), n_elems, wire_f32);
			for (size_t i = 0; i < n_elems; i++)
				split_local_out_[i] += remote_out[i];
		}

		if (lw.uses_mhc) {
			layer_post(hidden_.data(), split_local_out_.data(), split_ffn_inject_.data(), n_tokens);
		} else if (cfg_.moe_parallel_dense && lw.is_moe) {
			rmsnorm_rows(split_local_out_.data(), lw.ffn_post_norm_2_w.data(),
			             split_local_out_.data(), n_tokens, d, cfg_.rms_eps);
			std::vector<float> dense_in(n_elems);
			std::vector<float> dense_out(n_elems);
			rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), dense_in.data(),
			             n_tokens, d, cfg_.rms_eps);
			run_swiglu_ffn(lw, dense_in.data(), n_tokens, dense_out.data());
			rmsnorm_rows(dense_out.data(), lw.ffn_post_norm_1_w.data(),
			             dense_out.data(), n_tokens, d, cfg_.rms_eps);
			for (size_t i = 0; i < n_elems; i++)
				split_local_out_[i] += dense_out[i];
			if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
				rmsnorm_rows(split_local_out_.data(), lw.ffn_post_norm_w.data(),
				             split_local_out_.data(), n_tokens, d, cfg_.rms_eps);
			}
			for (size_t i = 0; i < n_elems; i++)
				hidden_[i] += split_local_out_[i];
		} else if (!cfg_.single_sublayer_blocks || layer_kind_is_ffn_only(lw.kind)) {
			if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
				rmsnorm_rows(split_local_out_.data(), lw.ffn_post_norm_w.data(),
				             split_local_out_.data(), n_tokens, d, cfg_.rms_eps);
			}
			const float res_scale = cfg_.residual_scale;
			for (size_t i = 0; i < n_elems; i++)
				hidden_[i] += res_scale * split_local_out_[i];
		}
		if (lw.has_gemma4_ple)
			apply_gemma4_ple_layer(layer - layer_start_, lw, n_tokens, split_batched_);
		if (lw.layer_output_scale != 1.0f) {
			const size_t total = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
			for (size_t i = 0u; i < total; i++)
				hidden_[i] *= lw.layer_output_scale;
		}
		if (!pending_deepstack_.empty()) {
			auto ds = pending_deepstack_.find(layer);
			if (ds != pending_deepstack_.end()) {
				const uint32_t res_dim = cfg_.residual_dim();
				const DeepStackEntry &e = ds->second;
				for (size_t r = 0u; r < e.rows.size(); r++) {
					if (e.rows[r] >= n_tokens)
						continue;
					float *dst = hidden_.data() + static_cast<size_t>(e.rows[r]) * res_dim;
					const float *src = e.emb.data() + r * d;
					for (uint32_t c = 0u; c < cfg_.hc_mult; c++)
						for (uint32_t i = 0u; i < d; i++)
							dst[static_cast<size_t>(c) * d + i] += src[i];
				}
			}
		}
		if (layer + 1u >= layer_end_) {
			pending_mrope_pos_.clear();
			pending_bidir_max_k_.clear();
			pending_deepstack_.clear();
		}
		scope_apply_steering(layer, split_pos_,
				     split_batched_ ? split_batch_items_.data() : nullptr,
				     n_tokens, split_batched_);
		if (scope_active_for_step(n_tokens, split_batched_))
			scope_record_writes_and_lens(layer, split_pre_hidden_, n_tokens, split_batched_);
		h_nextn_tokens_ = 0u;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_local_out_.clear();
		split_pre_hidden_.clear();
		split_batch_items_.clear();
		return 0;
	}

	int run_moe_experts_from_shared(uint32_t layer,
					uint32_t n_tokens,
					macrdna_metal_buf_t *shared,
					size_t in_offset,
					size_t route_offset,
					size_t out_offset,
					bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		if (!lw.is_moe)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const uint32_t d = cfg_.d_model;
		const uint32_t top_k = cfg_.n_experts_used;
		const size_t n_elems = static_cast<size_t>(n_tokens) * d;
		const size_t io_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));

		if (in_offset > info.size || io_bytes > info.size - in_offset ||
		    out_offset > info.size || io_bytes > info.size - out_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;

		auto *base = static_cast<uint8_t *>(info.cpu_ptr);
		MoeRouteHeader hdr{};
		std::memcpy(&hdr, base + route_offset, sizeof(hdr));
		if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
			return -EINVAL;

		std::vector<int32_t> exp_ids(route_entries);
		std::vector<float> exp_weights(route_entries);
		const uint8_t *rp = base + route_offset + sizeof(hdr);
		std::memcpy(exp_ids.data(), rp, route_entries * sizeof(int32_t));
		rp += route_entries * sizeof(int32_t);
		std::memcpy(exp_weights.data(), rp, route_entries * sizeof(float));

		std::vector<float> x_in(n_elems);
		read_floats_wire(base + in_offset, x_in.data(), n_elems, wire_f32);

		std::vector<float> partial_out(n_elems, 0.0f);
		run_moe_routed_subset(lw, x_in.data(), n_tokens,
				      exp_ids.data(), exp_weights.data(),
				      exp_start_, exp_end_, partial_out.data());

		write_floats_wire(base + out_offset, partial_out.data(), n_elems, wire_f32);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Native MTP (nextn) draft block primitives               */
	/* ------------------------------------------------------------------ */

	int export_mtp_hidden(macrdna_metal_buf_t *shared,
			      size_t byte_offset,
			      uint32_t n_tokens,
			      bool wire_f32) override
	{
		if (!shared || experts_only_ || n_tokens == 0u)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		/* GLM-5.3 hands the MTP block the head-normed d_model hidden, not its hc streams. */
		const size_t h_dim = cfg_.is_glm5() ? cfg_.d_model : cfg_.residual_dim();
		const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		const float *src_ptr = nullptr;
		std::vector<float> fallback_normed;

		if (h_nextn_tokens_ >= n_tokens && h_nextn_.size() >= n_elems) {
			const size_t row_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
			src_ptr = h_nextn_.data() + row_off;
		} else if (cfg_.is_glm5()) {
			const size_t res = cfg_.residual_dim();
			if (output_norm_w_.size() != cfg_.d_model || hidden_.size() < static_cast<size_t>(n_tokens) * res ||
			    (hidden_.size() % res) != 0u)
				return -EINVAL;
			const size_t hidden_rows = hidden_.size() / res;
			fallback_normed.resize(n_elems);
			glm5_head_norm(hidden_.data() + (hidden_rows - n_tokens) * res, n_tokens, output_norm_w_,
				       fallback_normed.data());
			src_ptr = fallback_normed.data();
		} else if (hidden_.size() >= n_elems && (hidden_.size() % h_dim) == 0u) {
			const size_t hidden_rows = hidden_.size() / h_dim;
			const size_t row_off = (hidden_rows - n_tokens) * h_dim;
			if (cfg_.has_mhc()) {
				src_ptr = hidden_.data() + row_off;
			} else if (output_norm_w_.size() == cfg_.d_model) {
				fallback_normed.resize(n_elems);
				rmsnorm_rows(hidden_.data() + row_off, output_norm_w_.data(),
					     fallback_normed.data(), n_tokens, cfg_.d_model, cfg_.rms_eps);
				src_ptr = fallback_normed.data();
			} else {
				return -EINVAL;
			}
		} else {
			return -EINVAL;
		}

		write_floats_wire(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset,
				  src_ptr, n_elems, wire_f32);
		return 0;
	}

	int run_mtp_step(const int32_t *token_ids,
			 uint32_t pos,
			 uint32_t n_tokens,
			 macrdna_metal_buf_t *h_shared,
			 size_t h_offset,
			 bool wire_f32,
			 float *logits_out) override
	{
		if (!has_mtp_ || !has_embed_ || !token_ids || n_tokens == 0u)
			return -EINVAL;
		if (logits_out && (!has_head_ || !lm_head_.data))
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (cfg_.is_glm5())
			return run_mtp_step_glm5(token_ids, pos, n_tokens, h_shared, h_offset, wire_f32, logits_out);

		const uint32_t d = cfg_.d_model;
		const uint32_t hc = cfg_.hc_mult;
		const uint32_t res_dim = cfg_.residual_dim();
		const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);

		/* 1. Embed token_ids into [n_tokens, d] */
		std::vector<float> e_raw(static_cast<size_t>(n_tokens) * d);
		for (uint32_t t = 0; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			dequant_weight_row(emb_b, static_cast<uint64_t>(id),
					   d, e_raw.data() + static_cast<size_t>(t) * d);
		}

		/* 2. Load h from shared buffer or previous MTP hidden state */
		const size_t h_dim = res_dim;
		std::vector<float> h_in(static_cast<size_t>(n_tokens) * h_dim);
		if (h_shared) {
			struct macrdna_metal_buf_info info;
			int rc = macrdna_metal_buf_get_info(h_shared, &info);
			if (rc != 0 || !info.cpu_ptr)
				return rc != 0 ? rc : -EIO;
			const size_t h_bytes = h_in.size() * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (h_offset > info.size || h_bytes > info.size - h_offset)
				return -EINVAL;
			read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + h_offset,
					 h_in.data(), h_in.size(), wire_f32);
		} else {
			if (mtp_h_nextn_.size() < h_in.size())
				return -EINVAL;
			const size_t start = mtp_h_nextn_.size() - h_in.size();
			std::memcpy(h_in.data(), mtp_h_nextn_.data() + start, h_in.size() * sizeof(float));
		}

		/* 3. Compute enorm(e), hnorm(h), concat -> eh_proj */
		const uint32_t enorm_dim = static_cast<uint32_t>(mtp_enorm_w_.size());
		const uint32_t hnorm_dim = static_cast<uint32_t>(mtp_hnorm_w_.size());

		std::vector<float> e_norm(static_cast<size_t>(n_tokens) * enorm_dim);
		if (enorm_dim == d) {
			rmsnorm_rows(e_raw.data(), mtp_enorm_w_.data(), e_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		} else {
			/* Per-stream enorm over broadcast embedding */
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					rmsnorm_vec(e_raw.data() + static_cast<size_t>(t) * d,
						    mtp_enorm_w_.data() + static_cast<size_t>(c) * d,
						    e_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
						    d, cfg_.rms_eps);
				}
			}
		}

		std::vector<float> h_norm(static_cast<size_t>(n_tokens) * hnorm_dim);
		if (hnorm_dim == res_dim && hc > 1u) {
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					rmsnorm_vec(h_in.data() + (static_cast<size_t>(t) * hc + c) * d,
						    mtp_hnorm_w_.data() + static_cast<size_t>(c) * d,
						    h_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
						    d, cfg_.rms_eps);
				}
			}
		} else if (hnorm_dim == d && h_dim == d) {
			rmsnorm_rows(h_in.data(), mtp_hnorm_w_.data(), h_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		} else {
			/* Collapse hc streams by mean then RMSNorm */
			std::vector<float> h_avg(static_cast<size_t>(n_tokens) * d, 0.0f);
			const float inv_hc = 1.0f / static_cast<float>(hc);
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					const float *hs = h_in.data() + (static_cast<size_t>(t) * hc + c) * d;
					float *hd = h_avg.data() + static_cast<size_t>(t) * d;
					for (uint32_t i = 0; i < d; i++)
						hd[i] += hs[i] * inv_hc;
				}
			}
			rmsnorm_rows(h_avg.data(), mtp_hnorm_w_.data(), h_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		const uint32_t eh_in_dim  = static_cast<uint32_t>(mtp_eh_proj_.dims[0]);
		const uint32_t eh_out_dim = static_cast<uint32_t>(mtp_eh_proj_.dims[1]);
		const bool per_stream_eh = (cfg_.has_mhc() && mtp_layer_.uses_mhc &&
					    enorm_dim == d &&
					    hnorm_dim == res_dim &&
					    eh_in_dim == 2u * d && eh_out_dim == d);
		const uint32_t mtp_res_dim = mtp_layer_.uses_mhc ? res_dim : d;
		std::vector<float> mtp_hidden(static_cast<size_t>(n_tokens) * mtp_res_dim);

		if (per_stream_eh) {
			/* Real qwen4exp MTP: for each token & hc stream, concat [enorm(e), hnorm(h)_s] -> eh_proj */
			const uint32_t n_rows = n_tokens * hc;
			std::vector<float> eh_in(static_cast<size_t>(n_rows) * eh_in_dim);
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					float *dst = eh_in.data() + (static_cast<size_t>(t) * hc + c) * eh_in_dim;
					std::memcpy(dst, e_norm.data() + static_cast<size_t>(t) * d,
						    d * sizeof(float));
					std::memcpy(dst + d, h_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
						    d * sizeof(float));
				}
			}
			matmul(eh_in.data(), n_rows, mtp_eh_proj_, nullptr, mtp_hidden.data());
		} else {
			std::vector<float> eh_in(static_cast<size_t>(n_tokens) * eh_in_dim);
			for (uint32_t t = 0; t < n_tokens; t++) {
				float *dst = eh_in.data() + static_cast<size_t>(t) * eh_in_dim;
				if (enorm_dim + hnorm_dim == eh_in_dim) {
					std::memcpy(dst, e_norm.data() + static_cast<size_t>(t) * enorm_dim,
						    enorm_dim * sizeof(float));
					std::memcpy(dst + enorm_dim, h_norm.data() + static_cast<size_t>(t) * hnorm_dim,
						    hnorm_dim * sizeof(float));
				} else if (enorm_dim == d && hnorm_dim == res_dim && eh_in_dim == 2u * res_dim) {
					for (uint32_t c = 0; c < hc; c++) {
						std::memcpy(dst + static_cast<size_t>(c) * d,
							    e_norm.data() + static_cast<size_t>(t) * d,
							    d * sizeof(float));
					}
					std::memcpy(dst + res_dim, h_norm.data() + static_cast<size_t>(t) * res_dim,
						    res_dim * sizeof(float));
				} else {
					return -EINVAL;
				}
			}

			std::vector<float> eh_out(static_cast<size_t>(n_tokens) * eh_out_dim);
			matmul(eh_in.data(), n_tokens, mtp_eh_proj_, nullptr, eh_out.data());

			/* 4. Prepare MTP hidden buffer */
			if (eh_out_dim == mtp_res_dim) {
				mtp_hidden = std::move(eh_out);
			} else if (eh_out_dim == d && mtp_layer_.uses_mhc) {
				for (uint32_t t = 0; t < n_tokens; t++) {
					const float *src = eh_out.data() + static_cast<size_t>(t) * d;
					float *dst = mtp_hidden.data() + static_cast<size_t>(t) * res_dim;
					for (uint32_t c = 0; c < hc; c++)
						std::memcpy(dst + static_cast<size_t>(c) * d, src, d * sizeof(float));
				}
			} else {
				return -EINVAL;
			}
		}

		/* 5. Run 1 FullAttention + FFN/MoE block */
		std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
		std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
		std::vector<float> inject;

		if (mtp_layer_.uses_mhc) {
			inject.resize(static_cast<size_t>(n_tokens) * hc);
			run_hc_mix(mtp_hidden.data(), mtp_layer_.hc_attn, n_tokens,
				   x_norm.data(), inject.data());
		} else {
			rmsnorm_rows(mtp_hidden.data(), mtp_layer_.attn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		int rc = mtp_layer_.is_mla
				 ? run_mla_attention_contiguous(mtp_layer_, mtp_state_, x_norm.data(), pos, n_tokens,
								block_out.data())
				 : run_full_attention(mtp_layer_, mtp_state_, x_norm.data(), pos, n_tokens,
						      block_out.data());
		if (rc != 0)
			return rc;

		if (mtp_layer_.uses_mhc) {
			run_hc_combine(mtp_hidden.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			for (size_t i = 0; i < block_out.size(); i++)
				mtp_hidden[i] += block_out[i];
		}

		if (mtp_layer_.uses_mhc) {
			inject.resize(static_cast<size_t>(n_tokens) * hc);
			run_hc_mix(mtp_hidden.data(), mtp_layer_.hc_ffn, n_tokens,
				   x_norm.data(), inject.data());
		} else {
			rmsnorm_rows(mtp_hidden.data(), mtp_layer_.ffn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		if (mtp_layer_.is_moe)
			run_moe_ffn(mtp_layer_, x_norm.data(), n_tokens, 0u, cfg_.n_experts, block_out.data());
		else
			run_swiglu_ffn(mtp_layer_, x_norm.data(), n_tokens, block_out.data());

		if (mtp_layer_.uses_mhc) {
			run_hc_combine(mtp_hidden.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			for (size_t i = 0; i < block_out.size(); i++)
				mtp_hidden[i] += block_out[i];
		}

		/* 6. Update MTP h_nextn_ and compute head norm + lm_head */
		std::vector<float> head_in(static_cast<size_t>(n_tokens) * d);
		if (mtp_has_hc_head_) {
			mtp_h_nextn_ = mtp_hidden;
			run_hc_mix(mtp_hidden.data(), mtp_hc_head_, n_tokens, head_in.data(), nullptr);
		} else if (mtp_layer_.uses_mhc && !output_hc_head_.norm_w.empty()) {
			mtp_h_nextn_ = mtp_hidden;
			run_hc_mix(mtp_hidden.data(), output_hc_head_, n_tokens, head_in.data(), nullptr);
		} else {
			const std::vector<float> &hn = !mtp_shared_head_norm_w_.empty()
							       ? mtp_shared_head_norm_w_
							       : output_norm_w_;
			if (hn.size() != d)
				return -EINVAL;
			rmsnorm_rows(mtp_hidden.data(), hn.data(), head_in.data(),
				     n_tokens, d, cfg_.rms_eps);
			if (h_dim == d) {
				mtp_h_nextn_ = head_in;
			} else {
				/* Broadcast d -> hc_dim if trunk expects hc_dim */
				mtp_h_nextn_.resize(static_cast<size_t>(n_tokens) * h_dim);
				for (uint32_t t = 0; t < n_tokens; t++) {
					const float *src = head_in.data() + static_cast<size_t>(t) * d;
					float *dst = mtp_h_nextn_.data() + static_cast<size_t>(t) * h_dim;
					for (uint32_t c = 0; c < hc; c++)
						std::memcpy(dst + static_cast<size_t>(c) * d,
							    src, d * sizeof(float));
				}
			}
		}

		if (logits_out)
			matmul(head_in.data(), n_tokens, lm_head_, nullptr, logits_out);
		return 0;
	}

	/*
	 * GLM-5.3 embedded MTP block: [RMSNorm(embed; enorm) | RMSNorm(h; hnorm)] -> eh_proj, then one plain-residual
	 * DSA + MoE block (its own latent and indexer caches) and shared_head.norm -> lm_head. The first draft's
	 * h is the trunk's head-normed hidden; chained drafts feed the block output from before shared_head.norm.
	 */
	int run_mtp_step_glm5(const int32_t *token_ids,
			      uint32_t pos,
			      uint32_t n_tokens,
			      macrdna_metal_buf_t *h_shared,
			      size_t h_offset,
			      bool wire_f32,
			      float *logits_out)
	{
		const uint32_t d = cfg_.d_model;
		if (mtp_layer_.kind != LayerKind::DsaMla || mtp_enorm_w_.size() != d || mtp_hnorm_w_.size() != d ||
		    mtp_eh_proj_.dims[0] != 2u * d || mtp_eh_proj_.dims[1] != d)
			return -EINVAL;
		const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);

		std::vector<float> e_raw(static_cast<size_t>(n_tokens) * d);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			dequant_weight_row(emb_b, static_cast<uint64_t>(id), d, e_raw.data() + static_cast<size_t>(t) * d);
		}

		std::vector<float> h_in(static_cast<size_t>(n_tokens) * d);
		if (h_shared) {
			struct macrdna_metal_buf_info info;
			int rc = macrdna_metal_buf_get_info(h_shared, &info);
			if (rc != 0 || !info.cpu_ptr)
				return rc != 0 ? rc : -EIO;
			const size_t h_bytes = h_in.size() * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (h_offset > info.size || h_bytes > info.size - h_offset)
				return -EINVAL;
			read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + h_offset, h_in.data(), h_in.size(),
					 wire_f32);
		} else {
			if (mtp_h_nextn_.size() < h_in.size())
				return -EINVAL;
			std::memcpy(h_in.data(), mtp_h_nextn_.data() + (mtp_h_nextn_.size() - h_in.size()),
				    h_in.size() * sizeof(float));
		}

		std::vector<float> eh_in(static_cast<size_t>(n_tokens) * 2u * d);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			float *row = eh_in.data() + static_cast<size_t>(t) * 2u * d;
			rmsnorm_vec(e_raw.data() + static_cast<size_t>(t) * d, mtp_enorm_w_.data(), row, d, cfg_.rms_eps);
			rmsnorm_vec(h_in.data() + static_cast<size_t>(t) * d, mtp_hnorm_w_.data(), row + d, d, cfg_.rms_eps);
		}
		std::vector<float> hidden(static_cast<size_t>(n_tokens) * d);
		matmul(eh_in.data(), n_tokens, mtp_eh_proj_, nullptr, hidden.data());

		std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
		std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
		rmsnorm_rows(hidden.data(), mtp_layer_.attn_norm_w.data(), x_norm.data(), n_tokens, d, cfg_.rms_eps);
		int rc = run_dsa_attention_contiguous(mtp_layer_, mtp_state_, x_norm.data(), pos, n_tokens, block_out.data());
		if (rc != 0)
			return rc;
		for (size_t i = 0u; i < hidden.size(); i++)
			hidden[i] += block_out[i];

		rmsnorm_rows(hidden.data(), mtp_layer_.ffn_norm_w.data(), x_norm.data(), n_tokens, d, cfg_.rms_eps);
		if (mtp_layer_.is_moe)
			run_moe_ffn(mtp_layer_, x_norm.data(), n_tokens, 0u, cfg_.n_experts, block_out.data());
		else
			run_swiglu_ffn(mtp_layer_, x_norm.data(), n_tokens, block_out.data());
		for (size_t i = 0u; i < hidden.size(); i++)
			hidden[i] += block_out[i];

		mtp_h_nextn_ = hidden;
		if (logits_out) {
			const std::vector<float> &hn = !mtp_shared_head_norm_w_.empty() ? mtp_shared_head_norm_w_
											: output_norm_w_;
			if (hn.size() != d)
				return -EINVAL;
			std::vector<float> head_in(static_cast<size_t>(n_tokens) * d);
			rmsnorm_rows(hidden.data(), hn.data(), head_in.data(), n_tokens, d, cfg_.rms_eps);
			matmul(head_in.data(), n_tokens, lm_head_, nullptr, logits_out);
		}
		return 0;
	}

	int sync() override { return 0; }

private:
	int32_t ple_fill_token() const
	{
		return (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
	}

	/* DeviceStateAdapter overrides */
	int alloc_device_state(const DeviceStateAllocPlan &plan,
			       const KvBlockPool & /*initial_pool*/) override
	{
		max_seq_len_ = plan.max_seq_len;
		paged_kv_layers_.clear();
		if (plan.has_paged_kv || plan.has_swa_ring) {
			paged_kv_layers_.resize(layers_.size());
			for (size_t idx = 0; idx < layers_.size(); idx++) {
				if (!layer_kind_has_kv(layers_[idx].kind))
					continue;
				const uint32_t gl = layer_start_ + static_cast<uint32_t>(idx);
				if (!cfg_.layer_owns_kv(gl)) {
					paged_kv_layers_[idx].ring_blocks = 0u;
					paged_kv_layers_[idx].sliding_window =
						cfg_.layer_sliding_window(gl);
					continue;
				}
				const uint32_t rblks = (idx < plan.layer_swa_ring_blocks.size())
				                               ? plan.layer_swa_ring_blocks[idx]
				                               : 0u;
				if (rblks > 0u) {
					paged_kv_layers_[idx].k_pool.assign(
						plan.layer_swa_k_bytes[idx], 0u);
					paged_kv_layers_[idx].v_pool.assign(
						plan.layer_swa_v_bytes[idx], 0u);
					paged_kv_layers_[idx].ring_blocks = rblks;
					paged_kv_layers_[idx].sliding_window =
						cfg_.layer_sliding_window(gl);
				} else if (plan.has_paged_kv) {
					paged_kv_layers_[idx].k_pool.assign(plan.k_pool_bytes, 0u);
					paged_kv_layers_[idx].v_pool.assign(plan.v_pool_bytes, 0u);
					paged_kv_layers_[idx].ring_blocks = 0u;
					paged_kv_layers_[idx].sliding_window = 0u;
					paged_kv_layers_[idx].kv_cap_blocks = plan.num_blocks;
				}
			}
		}

		slot_states_.clear();
		slot_states_.resize(plan.max_slots);
		slot_ple_tok_hist_.clear();
		slot_ple_tok_hist_.resize(plan.max_slots);
		slot_mrope_delta_.assign(plan.max_slots, 0);

		const int32_t fill_tok = ple_fill_token();
		for (uint32_t s = 0u; s < plan.max_slots; s++) {
			slot_states_[s].resize(layers_.size());
			if (!experts_only_ && cfg_.has_ple())
				slot_ple_tok_hist_[s].assign(max_seq_len_, fill_tok);
			if (!experts_only_) {
				for (size_t idx = 0; idx < layers_.size(); idx++)
					alloc_layer_state(layers_[idx], slot_states_[s][idx],
							  max_seq_len_, s == 0u, false,
							  plan.live_state_format);
			}
		}

		if (has_mtp_)
			alloc_layer_state(mtp_layer_, mtp_state_, max_seq_len_, false, true,
					  plan.live_state_format);
		if (recurrent_history_enabled_ && recurrent_history_slots_ > 0u)
			(void)set_recurrent_history_mode(true, recurrent_history_slots_);

		return 0;
	}

	int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
	                 size_t new_v_pool_bytes) override
	{
		if (experts_only_)
			return 0;
		struct PriorLayer {
			size_t idx;
			size_t old_k;
			size_t old_v;
			uint32_t old_cap;
		};
		std::vector<PriorLayer> modified;
		modified.reserve(paged_kv_layers_.size());
		for (size_t idx = 0u; idx < paged_kv_layers_.size(); idx++) {
			auto &pl = paged_kv_layers_[idx];
			if (pl.ring_blocks > 0u || pl.k_pool.empty())
				continue;
			if (pl.kv_cap_blocks >= new_num_blocks)
				continue;
			if (new_k_pool_bytes < pl.k_pool.size() ||
			    new_v_pool_bytes < pl.v_pool.size())
				return -EINVAL;
			modified.push_back(PriorLayer{idx, pl.k_pool.size(), pl.v_pool.size(),
			                              pl.kv_cap_blocks});
			try {
				pl.k_pool.resize(new_k_pool_bytes, 0u);
				if (new_v_pool_bytes > 0u)
					pl.v_pool.resize(new_v_pool_bytes, 0u);
			} catch (const std::bad_alloc &) {
				for (const auto &pr : modified) {
					auto &rb = paged_kv_layers_[pr.idx];
					rb.k_pool.resize(pr.old_k);
					rb.v_pool.resize(pr.old_v);
					rb.kv_cap_blocks = pr.old_cap;
					try {
						rb.k_pool.shrink_to_fit();
						rb.v_pool.shrink_to_fit();
					} catch (...) {
					}
				}
				return -ENOMEM;
			}
			pl.kv_cap_blocks = new_num_blocks;
		}
		return 0;
	}

	void reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/) override
	{
		if (slot_id >= slot_states_.size())
			return;
		slot_mrope_delta_[slot_id] = 0;
		if (!slot_ple_tok_hist_[slot_id].empty()) {
			std::fill(slot_ple_tok_hist_[slot_id].begin(),
				  slot_ple_tok_hist_[slot_id].end(), ple_fill_token());
		}
		for (auto &st : slot_states_[slot_id])
			reset_layer_state(st);
		if (slot_id == 0u)
			reset_mtp_state();
	}

	void reset_all_non_kv() override
	{
		for (uint32_t s = 0u; s < slot_states_.size(); s++)
			reset_slot_non_kv(s, false);
		if (slot_states_.empty())
			reset_mtp_state();
	}

	int transfer_batch(const StateTransferBatch &batch) override
	{
		for (const auto &op : batch.ops) {
			if (op.kind == StateTransferKind::KvRange) {
				if (op.layer_idx >= paged_kv_layers_.size())
					return -EINVAL;
				auto &pk = paged_kv_layers_[op.layer_idx];
				transfer_kv_range_direct(batch, op, pk.k_pool.data(), pk.v_pool.data());
			} else if (op.kind == StateTransferKind::AuxSlice) {
				if (op.bytes == 0u)
					continue;
				if (!op.host_ptr)
					return -EIO;
				uint8_t *dev_ptr = nullptr;
				size_t   dev_cap = 0u;
				CpuLayerState *pool_owner = nullptr; /* a DSA indexer-row write invalidates its pooled keys */
				if (op.aux_kind == StateAuxKind::MtpK) {
					dev_ptr = reinterpret_cast<uint8_t *>(mtp_state_.k_cache.data());
					dev_cap = mtp_state_.k_cache.size() * sizeof(uint16_t);
				} else if (op.aux_kind == StateAuxKind::MtpV) {
					dev_ptr = reinterpret_cast<uint8_t *>(mtp_state_.v_cache.data());
					dev_cap = mtp_state_.v_cache.size() * sizeof(uint16_t);
				} else if (op.aux_kind == StateAuxKind::MtpDsaIdx) {
					dev_ptr    = reinterpret_cast<uint8_t *>(mtp_state_.dsa_idx.data());
					dev_cap    = mtp_state_.dsa_idx.size() * sizeof(float);
					pool_owner = &mtp_state_;
				} else {
					if (op.slot_id >= slot_states_.size() ||
					    op.layer_idx >= slot_states_[op.slot_id].size())
						return -EINVAL;
					auto &st = slot_states_[op.slot_id][op.layer_idx];
					switch (op.aux_kind) {
					case StateAuxKind::QsaIdxK:
						dev_ptr = reinterpret_cast<uint8_t *>(st.idx_k_raw.data());
						dev_cap = st.idx_k_raw.size() * sizeof(float);
						break;
					case StateAuxKind::ConvState:
						dev_ptr = reinterpret_cast<uint8_t *>(st.conv_state.data());
						dev_cap = st.conv_state.size() * sizeof(float);
						break;
					case StateAuxKind::DeltaS:
						dev_ptr = st.delta_s.data();
						dev_cap = st.delta_s.size();
						break;
					case StateAuxKind::PleConv:
						dev_ptr = reinterpret_cast<uint8_t *>(st.ple_conv_state.data());
						dev_cap = st.ple_conv_state.size() * sizeof(float);
						break;
					case StateAuxKind::DsaIdx:
						dev_ptr    = reinterpret_cast<uint8_t *>(st.dsa_idx.data());
						dev_cap    = st.dsa_idx.size() * sizeof(float);
						pool_owner = &st;
						break;
					default:
						return -EINVAL;
					}
				}
				if (op.bytes == 0u)
					continue;
				if (!dev_ptr || op.dev_byte_offset > dev_cap ||
				    op.bytes > dev_cap - op.dev_byte_offset)
					return -EINVAL;
				if (batch.is_read) {
					std::memcpy(op.host_ptr, dev_ptr + op.dev_byte_offset, op.bytes);
				} else {
					std::memcpy(dev_ptr + op.dev_byte_offset, op.host_ptr, op.bytes);
					if (pool_owner)
						pool_owner->dsa_pooled = 0u;
				}
			} else if (op.kind == StateTransferKind::QsaRepool) {
				if (op.slot_id >= slot_states_.size() ||
				    op.layer_idx >= layers_.size() ||
				    op.layer_idx >= slot_states_[op.slot_id].size())
					return -EINVAL;
				const auto &lw = layers_[op.layer_idx];
				auto       &st = slot_states_[op.slot_id][op.layer_idx];
				if (lw.qsa_kpool > 0u && op.pool_end > op.pool_start) {
					update_qsa_kpool(lw, st,
							 op.pool_start * lw.qsa_kpool,
							 (op.pool_end - op.pool_start) * lw.qsa_kpool);
				}
			}
		}
		return 0;
	}

	void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
				 std::vector<int32_t> &out) const override
	{
		if (slot_id < slot_ple_tok_hist_.size() && seq_len <= slot_ple_tok_hist_[slot_id].size()) {
			const auto &hist = slot_ple_tok_hist_[slot_id];
			out.assign(hist.begin(), hist.begin() + seq_len);
		}
	}

	void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
				 const std::vector<int32_t> &tokens) override
	{
		if (slot_id >= slot_ple_tok_hist_.size())
			return;
		auto &hist = slot_ple_tok_hist_[slot_id];
		size_t n = std::min<size_t>(copy_seq, tokens.size());
		if (n <= hist.size())
			std::memcpy(hist.data(), tokens.data(), n * sizeof(int32_t));
	}

	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
	{
		if (!state_coord_.has_paged_kv())
			return false;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			if (layer_kind_has_kv(layers_[idx].kind) && cfg_.layer_owns_kv(l) &&
			    state_coord_.layer_swa_ring_blocks(idx) == 0u)
				return true;
		}
		return false;
	}

	int validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
	                            uint32_t n_tokens) const
	{
		if (!state_coord_.has_swa_ring() || n_tokens == 0u || max_seq_len_ == 0u)
			return 0;
		const uint32_t max_blocks = KvBlockPool::blocks_for_tokens(max_seq_len_);
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			if (idx >= paged_kv_layers_.size())
				continue;
			const auto &pk = paged_kv_layers_[idx];
			if (pk.ring_blocks == 0u || pk.sliding_window == 0u ||
			    pk.ring_blocks >= max_blocks)
				continue;
			if (KvBlockPool::swa_ring_blocks_for(pk.sliding_window, max_seq_len_,
			                                     n_tokens) > pk.ring_blocks)
				return -EINVAL;
		}
		return 0;
	}

	void reset_mtp_state()
	{
		if (has_mtp_)
			reset_layer_state(mtp_state_);
		h_nextn_.clear();
		h_nextn_tokens_ = 0u;
		mtp_h_nextn_.clear();
	}

	int run_layer_attn_slot(size_t idx,
				uint32_t slot_id,
				uint32_t pos,
				uint32_t n_tokens,
				std::vector<float> &x_norm,
				std::vector<float> &block_out,
				std::vector<float> &attn_inject,
				float *read_shares_out = nullptr,
				bool tap_capture = false)
	{
		const auto &lw = layers_[idx];
		auto &st = slot_states_[slot_id][idx];
		const uint32_t d = cfg_.d_model;
		const bool record_history = recurrent_history_enabled_ && (slot_id == 0u);

		if (lw.has_ple && !scope_disable_lookup_slot()) {
			int rc = run_ple(lw, st, slot_ple_tok_hist_[slot_id],
					 hidden_.data(), pos, n_tokens, record_history);
			if (rc != 0)
				return rc;
		}

		if (lw.uses_mhc) {
			attn_inject.resize(static_cast<size_t>(n_tokens) * hc_inject_width());
			layer_pre(lw, false, hidden_.data(), n_tokens, x_norm.data(), attn_inject.data(),
				  read_shares_out);
			if (tap_capture)
				tap_stage_capture_mixed(static_cast<uint32_t>(layer_start_ + idx), x_norm.data(), n_tokens);
		} else if (cfg_.use_layer_norm) {
			layernorm_rows(hidden_.data(), lw.attn_norm_w.data(),
			               lw.attn_norm_b.empty() ? nullptr : lw.attn_norm_b.data(),
			               x_norm.data(), n_tokens, d, cfg_.rms_eps);
		} else {
			rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		switch (lw.kind) {
		case LayerKind::FullAttention:
			if (lw.is_mla)
				return run_mla_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens, block_out.data());
			return run_full_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens, block_out.data());
		case LayerKind::DsaMla:
			return run_dsa_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens, block_out.data());
		case LayerKind::KdaLinearAttention:
			return run_kda_attention(lw, st, x_norm.data(), n_tokens, block_out.data(), record_history);
		case LayerKind::LinearAttention:
			return run_linear_attention(lw, st, x_norm.data(), n_tokens,
			                            block_out.data(), record_history);
		case LayerKind::Mamba2:
			return run_mamba2_layer(lw, st, x_norm.data(), n_tokens, block_out.data(),
			                        record_history);
		case LayerKind::ShortConv:
			return run_shortconv_layer(lw, st, x_norm.data(), n_tokens,
			                           block_out.data(), record_history);
		case LayerKind::MlpOnly:
		case LayerKind::MoeOnly:
			return 0;
		}
		return -EINVAL;
	}

	int run_layer_attn_batched(size_t idx,
				   const BatchItem *items,
				   uint32_t n_items,
				   std::vector<float> &x_norm,
				   std::vector<float> &block_out,
				   std::vector<float> &attn_inject,
				   float *read_shares_out = nullptr)
	{
		const auto &lw = layers_[idx];
		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();

		if (lw.has_ple) {
			for (uint32_t i = 0u; i < n_items; i++) {
				if (scope_disable_lookup_item(i))
					continue;
				const uint32_t sid = items[i].slot_id;
				int rc = run_ple(lw, slot_states_[sid][idx],
						 slot_ple_tok_hist_[sid],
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
			rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(),
				     n_items, d, cfg_.rms_eps);
		}

		for (uint32_t i = 0u; i < n_items; i++) {
			const uint32_t sid = items[i].slot_id;
			auto &st = slot_states_[sid][idx];
			const float *xi = x_norm.data() + static_cast<size_t>(i) * d;
			float *oi = block_out.data() + static_cast<size_t>(i) * d;
			int rc = -EINVAL;
			switch (lw.kind) {
			case LayerKind::FullAttention:
				rc = lw.is_mla ? run_mla_attention_paged(idx, sid, xi, items[i].pos, 1u, oi)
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

	void run_layer_post_attn_and_ffn(uint32_t layer,
					 const CpuLayerWeights &lw,
					 uint32_t n_tokens,
					 bool batched,
					 std::vector<float> &x_norm,
					 std::vector<float> &block_out,
					 std::vector<float> &inject)
	{
		const uint32_t d = cfg_.d_model;
		const float res_scale = cfg_.residual_scale;
		if (!layer_kind_is_ffn_only(lw.kind)) {
			if (lw.uses_mhc) {
				layer_post(hidden_.data(), block_out.data(), inject.data(),
				           n_tokens);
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
				const size_t total =
					static_cast<size_t>(n_tokens) * cfg_.residual_dim();
				for (size_t i = 0u; i < total; i++)
					hidden_[i] *= lw.layer_output_scale;
			}
			return;
		}

		if (cfg_.moe_parallel_dense && lw.is_moe) {
			/* Gemma 4 26B-A4B: parallel dense GeGLU MLP + routed GeGLU MoE from residual r. */
			rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), x_norm.data(), n_tokens,
			             d, cfg_.rms_eps);
			std::vector<float> dense_out(static_cast<size_t>(n_tokens) * d);
			run_swiglu_ffn(lw, x_norm.data(), n_tokens, dense_out.data());
			rmsnorm_rows(dense_out.data(), lw.ffn_post_norm_1_w.data(),
			             dense_out.data(), n_tokens, d, cfg_.rms_eps);

			std::vector<int32_t> exp_ids;
			std::vector<float> exp_weights;
			run_moe_router(lw, hidden_.data(), n_tokens, exp_ids, exp_weights);
			if (scope_wants_routing(n_tokens, batched))
				scope_record_routing(layer, exp_ids, exp_weights, n_tokens,
				                     batched);

			rmsnorm_rows(hidden_.data(), lw.ffn_pre_norm_2_w.data(), x_norm.data(),
			             n_tokens, d, cfg_.rms_eps);
			std::memset(block_out.data(), 0, block_out.size() * sizeof(float));
			run_moe_routed_subset(lw, x_norm.data(), n_tokens, exp_ids.data(),
			                      exp_weights.data(), exp_start_, exp_end_,
			                      block_out.data());
			rmsnorm_rows(block_out.data(), lw.ffn_post_norm_2_w.data(),
			             block_out.data(), n_tokens, d, cfg_.rms_eps);

			for (size_t i = 0u; i < block_out.size(); i++)
				block_out[i] += dense_out[i];
			if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
				rmsnorm_rows(block_out.data(), lw.ffn_post_norm_w.data(),
				             block_out.data(), n_tokens, d, cfg_.rms_eps);
			}
			for (size_t i = 0u; i < block_out.size(); i++)
				hidden_[i] += block_out[i];
		} else {
			if (!cfg_.parallel_attn_ffn && !layer_kind_is_ffn_only(lw.kind)) {
				if (lw.uses_mhc) {
					inject.resize(static_cast<size_t>(n_tokens) *
					              hc_inject_width());
					layer_pre(lw, true, hidden_.data(), n_tokens, x_norm.data(),
					          inject.data());
				} else if (cfg_.use_layer_norm) {
					layernorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
					               lw.ffn_norm_b.empty() ? nullptr
					                                     : lw.ffn_norm_b.data(),
					               x_norm.data(), n_tokens, d, cfg_.rms_eps);
				} else {
					rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
					             x_norm.data(), n_tokens, d, cfg_.rms_eps);
				}
			}

			if (lw.is_moe) {
				std::vector<int32_t> exp_ids;
				std::vector<float> exp_weights;
				const bool cap_route = scope_wants_routing(n_tokens, batched);
				run_moe_ffn(lw, x_norm.data(), n_tokens, exp_start_, exp_end_,
				            block_out.data(), cap_route ? &exp_ids : nullptr,
				            cap_route ? &exp_weights : nullptr);
				if (cap_route)
					scope_record_routing(layer, exp_ids, exp_weights, n_tokens,
					                     batched);
			} else {
				run_swiglu_ffn(lw, x_norm.data(), n_tokens, block_out.data());
			}

			if (lw.uses_mhc) {
				layer_post(hidden_.data(), block_out.data(), inject.data(),
				           n_tokens);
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
	}

	int compute_gemma4_ple_tokens(const int32_t *token_ids, uint32_t n_tokens, bool batched)
	{
		if (!has_gemma4_ple_)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const uint32_t n_local = static_cast<uint32_t>(layers_.size());
		const uint64_t ple_vocab = (cfg_.gemma4_ple_vocab_size > 0u)
		                                   ? cfg_.gemma4_ple_vocab_size
		                                   : cfg_.vocab_size;
		const uint64_t total_ple_cols = static_cast<uint64_t>(cfg_.n_layers) * ple_d;
		const float emb_scale = cfg_.embed_scale;
		const float tok_ple_scale = std::sqrt(static_cast<float>(ple_d));
		const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
		const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

		const bool is_3d_tok = (gemma4_ple_tok_embd_.ndims == 3u);
		const WeightBundle emb_b = weight_bundle_from_tensor_view(gemma4_ple_host_embed_);
		const WeightBundle pt_b =
			is_3d_tok ? WeightBundle{}
				  : weight_bundle_from_tensor_view(gemma4_ple_tok_embd_);

		std::vector<float> inp_emb(static_cast<size_t>(n_tokens) * d, 0.0f);
		std::vector<float> tok_row(is_3d_tok ? 0u : static_cast<size_t>(total_ple_cols),
		                           0.0f);
		gemma4_ple_cur_.assign(static_cast<size_t>(n_tokens) * n_local * ple_d, 0.0f);

		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (batched ? scope_disable_lookup_item(t) : scope_disable_lookup_slot())
				continue;
			const int32_t tid = token_ids[t];
			if (tid < 0 || static_cast<uint64_t>(tid) >= cfg_.vocab_size)
				return -EINVAL;
			float *erow = inp_emb.data() + static_cast<size_t>(t) * d;
			dequant_weight_row(emb_b, static_cast<uint64_t>(tid), d, erow);
			for (uint32_t j = 0u; j < d; j++)
				erow[j] *= emb_scale;

			if (static_cast<uint64_t>(tid) < ple_vocab) {
				if (is_3d_tok) {
					TensorView tok_2d = expert_slice_2d(
						gemma4_ple_tok_embd_, static_cast<uint32_t>(tid));
					if (tok_2d.ndims == 0u)
						return -EINVAL;
					const WeightBundle tok_b =
						weight_bundle_from_tensor_view(tok_2d);
					for (uint32_t i = 0u; i < n_local; i++) {
						const uint32_t gl = layer_start_ + i;
						float *dst = gemma4_ple_cur_.data() +
						             (static_cast<size_t>(t) * n_local +
						              i) * ple_d;
						dequant_weight_row(tok_b, gl, ple_d, dst);
						for (uint32_t j = 0u; j < ple_d; j++)
							dst[j] *= tok_ple_scale;
					}
				} else {
					dequant_weight_row(pt_b, static_cast<uint64_t>(tid),
					                   total_ple_cols, tok_row.data());
					for (uint32_t i = 0u; i < n_local; i++) {
						const uint32_t gl = layer_start_ + i;
						const float *src = tok_row.data() +
						                   static_cast<size_t>(gl) * ple_d;
						float *dst = gemma4_ple_cur_.data() +
						             (static_cast<size_t>(t) * n_local +
						              i) * ple_d;
						for (uint32_t j = 0u; j < ple_d; j++)
							dst[j] = src[j] * tok_ple_scale;
					}
				}
			}
		}

		std::vector<float> proj_out(static_cast<size_t>(n_tokens) * ple_d);
		for (uint32_t i = 0u; i < n_local; i++) {
			matmul(inp_emb.data(), n_tokens, gemma4_ple_model_proj_layers_[i], nullptr,
			       proj_out.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (batched ? scope_disable_lookup_item(t)
				            : scope_disable_lookup_slot())
					continue;
				float *pr = proj_out.data() + static_cast<size_t>(t) * ple_d;
				for (uint32_t j = 0u; j < ple_d; j++)
					pr[j] *= inv_sqrt_d;
				rmsnorm_vec(pr, gemma4_ple_proj_norm_w_.data(), pr, ple_d,
				            cfg_.rms_eps);
				float *dst = gemma4_ple_cur_.data() +
				             (static_cast<size_t>(t) * n_local + i) * ple_d;
				for (uint32_t j = 0u; j < ple_d; j++)
					dst[j] = (dst[j] + pr[j]) * inv_sqrt_2;
			}
		}
		return 0;
	}

	void altup_expand_rows(float *res_buf, uint32_t n_tokens) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const size_t res_dim = static_cast<size_t>(p) * d;
		const double inv_d = 1.0 / static_cast<double>(d);

		std::vector<float> h0(static_cast<size_t>(n_tokens) * d);
		std::vector<float> target_mag(n_tokens, 0.0f);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *src = res_buf + static_cast<size_t>(t) * res_dim;
			float *dst = h0.data() + static_cast<size_t>(t) * d;
			std::memcpy(dst, src, static_cast<size_t>(d) * sizeof(float));
			double ms = 0.0;
			for (uint32_t i = 0u; i < d; i++) {
				const double v = static_cast<double>(src[i]);
				ms += v * v;
			}
			target_mag[t] = static_cast<float>(std::sqrt(ms * inv_d));
		}

		std::vector<float> proj(static_cast<size_t>(n_tokens) * d);
		for (uint32_t s = 1u; s < p; s++) {
			matmul(h0.data(), n_tokens, altup_proj_[s - 1u], nullptr, proj.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *pr = proj.data() + static_cast<size_t>(t) * d;
				float *dst = res_buf + static_cast<size_t>(t) * res_dim +
				             static_cast<size_t>(s) * d;
				double ms = 0.0;
				for (uint32_t i = 0u; i < d; i++) {
					const double v = static_cast<double>(pr[i]);
					ms += v * v;
				}
				const float new_mag =
					static_cast<float>(std::sqrt(std::max(ms * inv_d, 1e-5)));
				const float scale = target_mag[t] / new_mag;
				for (uint32_t i = 0u; i < d; i++)
					dst[i] = pr[i] * scale;
			}
		}
	}

	void altup_unembed_rows(const float *res_buf, uint32_t n_tokens, float *out_rows) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const size_t res_dim = static_cast<size_t>(p) * d;
		const double inv_d = 1.0 / static_cast<double>(d);

		std::vector<float> target_mag(n_tokens, 0.0f);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *s0 = res_buf + static_cast<size_t>(t) * res_dim;
			float *acc = out_rows + static_cast<size_t>(t) * d;
			std::memcpy(acc, s0, static_cast<size_t>(d) * sizeof(float));
			double ms = 0.0;
			for (uint32_t i = 0u; i < d; i++) {
				const double v = static_cast<double>(s0[i]);
				ms += v * v;
			}
			target_mag[t] = static_cast<float>(std::sqrt(ms * inv_d));
		}

		std::vector<float> stream_in(static_cast<size_t>(n_tokens) * d);
		std::vector<float> proj(static_cast<size_t>(n_tokens) * d);
		for (uint32_t s = 1u; s < p; s++) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				std::memcpy(stream_in.data() + static_cast<size_t>(t) * d,
				            res_buf + static_cast<size_t>(t) * res_dim +
				                    static_cast<size_t>(s) * d,
				            static_cast<size_t>(d) * sizeof(float));
			}
			matmul(stream_in.data(), n_tokens, altup_unembd_proj_[s - 1u], nullptr,
			       proj.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *pr = proj.data() + static_cast<size_t>(t) * d;
				float *acc = out_rows + static_cast<size_t>(t) * d;
				double ms = 0.0;
				for (uint32_t i = 0u; i < d; i++) {
					const double v = static_cast<double>(pr[i]);
					ms += v * v;
				}
				const float new_mag =
					static_cast<float>(std::sqrt(std::max(ms * inv_d, 1e-5)));
				const float scale = target_mag[t] / new_mag;
				for (uint32_t i = 0u; i < d; i++)
					acc[i] += pr[i] * scale;
			}
		}

		const float inv_p = 1.0f / static_cast<float>(p);
		const size_t total = static_cast<size_t>(n_tokens) * d;
		for (size_t i = 0u; i < total; i++)
			out_rows[i] *= inv_p;
	}

	void altup_compute_modalities(const CpuLayerWeights &lw, const float *x, uint32_t n_tokens,
	                              std::vector<float> &modalities_out) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const float inv_d = 1.0f / static_cast<float>(d);
		std::vector<float> rn(static_cast<size_t>(n_tokens) * d);
		rmsnorm_rows(x, lw.altup_router_norm_w.data(), rn.data(), n_tokens, d,
		             cfg_.rms_eps);
		for (float &v : rn)
			v *= inv_d;
		modalities_out.resize(static_cast<size_t>(n_tokens) * p);
		matmul(rn.data(), n_tokens, lw.altup_router, nullptr, modalities_out.data());
		for (float &v : modalities_out)
			v = std::tanh(v);
	}

	int run_gemma3n_layer(size_t idx, uint32_t slot_id, uint32_t pos, const BatchItem *items,
	                      uint32_t n_tokens, bool batched, std::vector<float> &x_norm,
	                      std::vector<float> &block_out)
	{
		const auto &lw = layers_[idx];
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const uint32_t active_idx = cfg_.altup_active_idx;
		const size_t res_dim = static_cast<size_t>(p) * d;
		const size_t td = static_cast<size_t>(n_tokens) * d;

		/* 1. AltUp predict: predictions[c] = h[c] + sum_r coef[c, r] * h[r] */
		std::vector<float> active_in(td);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			std::memcpy(active_in.data() + static_cast<size_t>(t) * d,
			            hidden_.data() + static_cast<size_t>(t) * res_dim +
			                    static_cast<size_t>(active_idx) * d,
			            static_cast<size_t>(d) * sizeof(float));
		}
		std::vector<float> modalities;
		altup_compute_modalities(lw, active_in.data(), n_tokens, modalities);

		std::vector<float> predictions(static_cast<size_t>(n_tokens) * res_dim);
		std::vector<float> active_pred(td);
		std::vector<float> coefs_pp(static_cast<size_t>(p) * p);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *mod = modalities.data() + static_cast<size_t>(t) * p;
			for (uint32_t cr = 0u; cr < p * p; cr++) {
				const float *wrow =
					lw.altup_predict_coef.data() + static_cast<size_t>(cr) * p;
				float acc = 0.0f;
				for (uint32_t k = 0u; k < p; k++)
					acc += wrow[k] * mod[k];
				coefs_pp[cr] = acc;
			}
			const float *h_tok = hidden_.data() + static_cast<size_t>(t) * res_dim;
			float *p_tok = predictions.data() + static_cast<size_t>(t) * res_dim;
			for (uint32_t c = 0u; c < p; c++) {
				float *pc = p_tok + static_cast<size_t>(c) * d;
				const float *hc = h_tok + static_cast<size_t>(c) * d;
				std::memcpy(pc, hc, static_cast<size_t>(d) * sizeof(float));
				for (uint32_t r = 0u; r < p; r++) {
					const float w = coefs_pp[static_cast<size_t>(c) * p + r];
					const float *hr = h_tok + static_cast<size_t>(r) * d;
					for (uint32_t i = 0u; i < d; i++)
						pc[i] += w * hr[i];
				}
			}
			std::memcpy(active_pred.data() + static_cast<size_t>(t) * d,
			            p_tok + static_cast<size_t>(active_idx) * d,
			            static_cast<size_t>(d) * sizeof(float));
		}

		/* 2. Input RMSNorm on active_prediction */
		rmsnorm_rows(active_pred.data(), lw.attn_norm_w.data(), x_norm.data(), n_tokens, d,
		             cfg_.rms_eps);

		/* 3. Laurel low-rank residual branch on active_prediction_normed */
		std::vector<float> laurel_out;
		if (lw.has_laurel) {
			std::vector<float> lmid(static_cast<size_t>(n_tokens) * cfg_.laurel_rank);
			laurel_out.resize(td);
			matmul(x_norm.data(), n_tokens, lw.laurel_l, nullptr, lmid.data());
			matmul(lmid.data(), n_tokens, lw.laurel_r, nullptr, laurel_out.data());
			rmsnorm_rows(laurel_out.data(), lw.laurel_post_norm_w.data(),
			             laurel_out.data(), n_tokens, d, cfg_.rms_eps);
			for (size_t i = 0u; i < td; i++)
				laurel_out[i] += x_norm[i];
		}

		/* 4. Self-attention on active_prediction_normed */
		if (batched) {
			for (uint32_t i = 0u; i < n_tokens; i++) {
				const float *xi = x_norm.data() + static_cast<size_t>(i) * d;
				float *oi = block_out.data() + static_cast<size_t>(i) * d;
				int rc = run_full_attention_paged(idx, items[i].slot_id, xi,
				                                  items[i].pos, 1u, oi);
				if (rc != 0)
					return rc;
			}
		} else {
			int rc = run_full_attention_paged(idx, slot_id, x_norm.data(), pos,
			                                  n_tokens, block_out.data());
			if (rc != 0)
				return rc;
		}

		/* 5. Post-attention norm + residual + Laurel combine (/ sqrt(2)) */
		if (cfg_.has_post_norms && !lw.attn_post_norm_w.empty()) {
			rmsnorm_rows(block_out.data(), lw.attn_post_norm_w.data(), block_out.data(),
			             n_tokens, d, cfg_.rms_eps);
		}
		std::vector<float> attn_laurel(td);
		if (lw.has_laurel) {
			const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
			for (size_t i = 0u; i < td; i++)
				attn_laurel[i] = ((active_pred[i] + block_out[i]) + laurel_out[i]) *
				                 inv_sqrt_2;
		} else {
			for (size_t i = 0u; i < td; i++)
				attn_laurel[i] = active_pred[i] + block_out[i];
		}

		/* 6. Pre-FFN norm + MLP (with Gaussian Top-K on sparse layers) + post-FFN norm */
		rmsnorm_rows(attn_laurel.data(), lw.ffn_norm_w.data(), x_norm.data(), n_tokens, d,
		             cfg_.rms_eps);
		run_swiglu_ffn(lw, x_norm.data(), n_tokens, block_out.data());
		if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
			rmsnorm_rows(block_out.data(), lw.ffn_post_norm_w.data(), block_out.data(),
			             n_tokens, d, cfg_.rms_eps);
		}
		std::vector<float> activated(td);
		for (size_t i = 0u; i < td; i++)
			activated[i] = attn_laurel[i] + block_out[i];

		/* 7. AltUp correct: corrected[s] = predictions[s] + (coefs[s] + 1) * (activated - predictions[active_idx]) */
		altup_compute_modalities(lw, activated.data(), n_tokens, modalities);
		std::vector<float> coefs_p(p);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *mod = modalities.data() + static_cast<size_t>(t) * p;
			for (uint32_t s = 0u; s < p; s++) {
				const float *wrow =
					lw.altup_correct_coef.data() + static_cast<size_t>(s) * p;
				float acc = 1.0f;
				for (uint32_t k = 0u; k < p; k++)
					acc += wrow[k] * mod[k];
				coefs_p[s] = acc;
			}
			const float *act_t = activated.data() + static_cast<size_t>(t) * d;
			const float *p_tok = predictions.data() + static_cast<size_t>(t) * res_dim;
			const float *p_act = p_tok + static_cast<size_t>(active_idx) * d;
			float *h_tok = hidden_.data() + static_cast<size_t>(t) * res_dim;
			for (uint32_t s = 0u; s < p; s++) {
				const float c = coefs_p[s];
				const float *ps = p_tok + static_cast<size_t>(s) * d;
				float *hs = h_tok + static_cast<size_t>(s) * d;
				for (uint32_t i = 0u; i < d; i++)
					hs[i] = ps[i] + c * (act_t[i] - p_act[i]);
			}
		}

		/* 8. Optional scale_corrected_output + stateless token PLE injected into inactive streams 1..p-1 */
		if (lw.has_gemma4_ple) {
			bool any_enabled = !batched ? !scope_disable_lookup_slot() : false;
			if (batched) {
				for (uint32_t t = 0u; t < n_tokens; t++) {
					if (!scope_disable_lookup_item(t)) {
						any_enabled = true;
						break;
					}
				}
			}
			if (any_enabled) {
				std::vector<float> first_pred(td);
				for (uint32_t t = 0u; t < n_tokens; t++) {
					const float *src = hidden_.data() +
					                   static_cast<size_t>(t) * res_dim +
					                   static_cast<size_t>(active_idx) * d;
					float *dst = first_pred.data() + static_cast<size_t>(t) * d;
					if (!lw.altup_correct_scale.empty()) {
						for (uint32_t i = 0u; i < d; i++)
							dst[i] = src[i] * lw.altup_correct_scale[i];
					} else {
						std::memcpy(dst, src,
						            static_cast<size_t>(d) * sizeof(float));
					}
				}
				const uint32_t ple_d = cfg_.gemma4_ple_dim;
				const size_t n_local = layers_.size();
				std::vector<float> gate(static_cast<size_t>(n_tokens) * ple_d);
				matmul(first_pred.data(), n_tokens, lw.gemma4_ple_inp_gate, nullptr,
				       gate.data());
				for (uint32_t t = 0u; t < n_tokens; t++) {
					float *gt = gate.data() + static_cast<size_t>(t) * ple_d;
					if (batched && scope_disable_lookup_item(t)) {
						std::memset(gt, 0,
						            static_cast<size_t>(ple_d) *
						                    sizeof(float));
						continue;
					}
					const float *pt =
						gemma4_ple_cur_.data() +
						(static_cast<size_t>(t) * n_local + idx) * ple_d;
					for (uint32_t j = 0u; j < ple_d; j++)
						gt[j] = gelu_tanh_f32(gt[j]) * pt[j];
				}
				std::vector<float> ple_out(td);
				matmul(gate.data(), n_tokens, lw.gemma4_ple_proj, nullptr,
				       ple_out.data());
				rmsnorm_rows(ple_out.data(), lw.gemma4_ple_post_norm_w.data(),
				             ple_out.data(), n_tokens, d, cfg_.rms_eps);
				for (uint32_t t = 0u; t < n_tokens; t++) {
					if (batched && scope_disable_lookup_item(t))
						continue;
					const float *psrc =
						ple_out.data() + static_cast<size_t>(t) * d;
					float *h_tok =
						hidden_.data() + static_cast<size_t>(t) * res_dim;
					for (uint32_t s = 1u; s < p; s++) {
						float *hs = h_tok + static_cast<size_t>(s) * d;
						for (uint32_t i = 0u; i < d; i++)
							hs[i] += psrc[i];
					}
				}
			}
		}

		return 0;
	}

	void apply_gemma4_ple_layer(size_t local_idx, const CpuLayerWeights &lw, uint32_t n_tokens,
	                            bool batched)
	{
		if (!batched && scope_disable_lookup_slot())
			return;
		bool any_enabled = !batched;
		if (batched) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (!scope_disable_lookup_item(t)) {
					any_enabled = true;
					break;
				}
			}
		}
		if (!any_enabled)
			return;

		const uint32_t d = cfg_.d_model;
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const size_t n_local = layers_.size();
		std::vector<float> gate(static_cast<size_t>(n_tokens) * ple_d);
		matmul(hidden_.data(), n_tokens, lw.gemma4_ple_inp_gate, nullptr, gate.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			float *gt = gate.data() + static_cast<size_t>(t) * ple_d;
			if (batched && scope_disable_lookup_item(t)) {
				std::memset(gt, 0, static_cast<size_t>(ple_d) * sizeof(float));
				continue;
			}
			const float *pt = gemma4_ple_cur_.data() +
			                  (static_cast<size_t>(t) * n_local + local_idx) * ple_d;
			for (uint32_t j = 0u; j < ple_d; j++)
				gt[j] = gelu_tanh_f32(gt[j]) * pt[j];
		}
		std::vector<float> proj(static_cast<size_t>(n_tokens) * d);
		matmul(gate.data(), n_tokens, lw.gemma4_ple_proj, nullptr, proj.data());
		rmsnorm_rows(proj.data(), lw.gemma4_ple_post_norm_w.data(), proj.data(), n_tokens,
		             d, cfg_.rms_eps);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (batched && scope_disable_lookup_item(t))
				continue;
			float *hdst = hidden_.data() + static_cast<size_t>(t) * d;
			const float *psrc = proj.data() + static_cast<size_t>(t) * d;
			for (uint32_t j = 0u; j < d; j++)
				hdst[j] += psrc[j];
		}
	}

	int validate_split_moe_shared(macrdna_metal_buf_t *shared,
				      uint32_t n_tokens,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      struct macrdna_metal_buf_info &info) const
	{
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t in_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t in_bytes = in_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * cfg_.n_experts_used;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));
		if (in_offset > info.size || in_bytes > info.size - in_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if (wire_f32 && (in_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (in_offset & 1u) != 0u)
			return -EINVAL;
		return 0;
	}

	int finish_split_moe_route(uint32_t layer, const CpuLayerWeights &lw,
	                           const std::vector<float> &attn_x_norm,
	                           const std::vector<float> &block_out,
	                           const std::vector<float> &attn_inject, uint32_t n_tokens,
	                           bool batched, uint32_t remote_exp_start, uint32_t remote_exp_end,
	                           const struct macrdna_metal_buf_info &info, size_t in_offset,
	                           size_t route_offset, bool wire_f32, uint32_t *out_remote_active)
	{
		const uint32_t d = cfg_.d_model;
		const float res_scale = cfg_.residual_scale;

		if (!layer_kind_is_ffn_only(lw.kind)) {
			if (lw.uses_mhc) {
				layer_post(hidden_.data(), block_out.data(), attn_inject.data(),
				           n_tokens);
			} else {
				if (cfg_.has_post_norms && !lw.attn_post_norm_w.empty()) {
					std::vector<float> attn_normed(block_out.size());
					rmsnorm_rows(block_out.data(), lw.attn_post_norm_w.data(),
					             attn_normed.data(), n_tokens, d, cfg_.rms_eps);
					for (size_t i = 0; i < attn_normed.size(); i++)
						hidden_[i] += res_scale * attn_normed[i];
				} else {
					for (size_t i = 0; i < block_out.size(); i++)
						hidden_[i] += res_scale * block_out[i];
				}
			}
		}
		h_nextn_tokens_ = 0u;

		if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind)) {
			split_ffn_inject_.clear();
			split_x_norm_.clear();
			*out_remote_active = 0u;
			split_layer_ = layer;
			split_n_tokens_ = n_tokens;
			return 0;
		}

		/* Pre-FFN norm / mHC mix saved for local + remote experts */
		if (cfg_.parallel_attn_ffn || layer_kind_is_ffn_only(lw.kind)) {
			split_ffn_inject_.clear();
			split_x_norm_ = attn_x_norm;
		} else {
			split_x_norm_.resize(static_cast<size_t>(n_tokens) * d);
			if (lw.uses_mhc) {
				split_ffn_inject_.resize(static_cast<size_t>(n_tokens) *
				                         hc_inject_width());
				layer_pre(lw, true, hidden_.data(), n_tokens, split_x_norm_.data(),
				          split_ffn_inject_.data());
			} else if (cfg_.moe_parallel_dense && lw.is_moe) {
				split_ffn_inject_.clear();
				rmsnorm_rows(hidden_.data(), lw.ffn_pre_norm_2_w.data(),
				             split_x_norm_.data(), n_tokens, d, cfg_.rms_eps);
			} else if (cfg_.use_layer_norm) {
				split_ffn_inject_.clear();
				layernorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
				               lw.ffn_norm_b.empty() ? nullptr
				                                     : lw.ffn_norm_b.data(),
				               split_x_norm_.data(), n_tokens, d, cfg_.rms_eps);
			} else {
				split_ffn_inject_.clear();
				rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
				             split_x_norm_.data(), n_tokens, d, cfg_.rms_eps);
			}
		}

		if (!lw.is_moe) {
			*out_remote_active = 0u;
			split_layer_ = layer;
			split_n_tokens_ = n_tokens;
			return 0;
		}

		/* Router top-K */
		const uint32_t top_k = cfg_.n_experts_used;
		const float *router_in =
			cfg_.moe_router_rms_scale ? hidden_.data() : split_x_norm_.data();
		run_moe_router(lw, router_in, n_tokens, split_exp_ids_, split_exp_weights_);
		if (scope_wants_routing(n_tokens, batched))
			scope_record_routing(layer, split_exp_ids_, split_exp_weights_, n_tokens, batched);
		uint32_t remote_active = 0u;
		for (int32_t eid : split_exp_ids_) {
			if (eid >= 0 &&
			    static_cast<uint32_t>(eid) >= remote_exp_start &&
			    static_cast<uint32_t>(eid) < remote_exp_end) {
				remote_active++;
			}
		}

		if (remote_active > 0u) {
			const size_t in_elems = static_cast<size_t>(n_tokens) * d;
			const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
			auto *base = static_cast<uint8_t *>(info.cpu_ptr);
			write_floats_wire(base + in_offset, split_x_norm_.data(), in_elems, wire_f32);

			MoeRouteHeader hdr{};
			hdr.n_tokens        = n_tokens;
			hdr.top_k           = top_k;
			hdr.n_active_remote = remote_active;
			hdr.reserved        = 0u;

			uint8_t *rp = base + route_offset;
			std::memcpy(rp, &hdr, sizeof(hdr));
			rp += sizeof(hdr);
			std::memcpy(rp, split_exp_ids_.data(), route_entries * sizeof(int32_t));
			rp += route_entries * sizeof(int32_t);
			std::memcpy(rp, split_exp_weights_.data(), route_entries * sizeof(float));
		}

		*out_remote_active = remote_active;
		split_layer_ = layer;
		split_n_tokens_ = n_tokens;
		return 0;
	}

	void clear_weights()
	{
		clear_dflash2();
		clear_eagle3();
		lora_adapters_.clear();
		active_lora_bindings_.clear();
		active_lora_by_weight_.clear();
		token_embd_ = TensorView{};
		position_embd_ = TensorView{};
		token_type_embd_ = TensorView{};
		has_position_embd_ = false;
		has_token_type_embd_ = false;
		token_embd_norm_w_.clear();
		token_embd_norm_b_.clear();
		lm_head_ = TensorView{};
		has_lm_head_ = false;
		ple_table_.clear();
		ple_table_shard_scratch_.clear();
		has_gemma4_ple_ = false;
		gemma4_ple_tok_embd_ = TensorView{};
		gemma4_ple_host_embed_ = TensorView{};
		gemma4_ple_model_proj_layers_.clear();
		gemma4_ple_proj_norm_w_.clear();
		gemma4_ple_cur_.clear();
		has_altup_ = false;
		altup_proj_.clear();
		altup_unembd_proj_.clear();
		output_norm_w_.clear();
		output_norm_b_.clear();
		mla_inv_freq_.clear();
		rope_inv_freq_.clear();
		rope_inv_freq_local_.clear();
		mrope_axis_lut_.clear();
		slot_mrope_delta_.clear();
		pending_mrope_pos_.clear();
		pending_bidir_max_k_.clear();
		pending_deepstack_.clear();
		rope_mscale_ = 1.0f;
		output_hc_head_ = CpuHcBlock{};
		layers_.clear();
		paged_kv_layers_.clear();
		state_coord_.reset_all_metadata();
		slot_states_.clear();
		slot_ple_tok_hist_.clear();
		owned_blobs_.clear();
		materialized_views_.clear();
		resolved_cache_.clear();
		max_seq_len_  = 0u;
		layer_start_  = 0u;
		layer_end_    = 0u;
		experts_only_ = false;
		exp_start_    = 0u;
		exp_end_      = 0u;
		has_embed_    = false;
		has_head_     = false;
		has_ple_embd_ = false;
		ple_scale_    = 1.0f;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		has_mtp_      = false;
		mtp_has_hc_head_ = false;
		mtp_enorm_w_.clear();
		mtp_hnorm_w_.clear();
		mtp_shared_head_norm_w_.clear();
		mtp_hc_head_ = CpuHcBlock{};
		mtp_layer_   = CpuLayerWeights{};
		mtp_state_   = CpuLayerState{};
		mtp_h_nextn_.clear();
		h_nextn_.clear();
		h_nextn_tokens_ = 0u;
		recurrent_history_enabled_ = false;
		recurrent_history_slots_   = 0u;
	}

	static void write_floats_wire(uint8_t *dst, const float *src, size_t n_elems, bool wire_f32)
	{
		if (wire_f32) {
			std::memcpy(dst, src, n_elems * sizeof(float));
		} else {
			for (size_t i = 0; i < n_elems; i++)
				write_u16_le(dst + i * 2u, f32_to_f16(src[i]));
		}
	}

	static void read_floats_wire(const uint8_t *src, float *dst, size_t n_elems, bool wire_f32)
	{
		if (wire_f32) {
			std::memcpy(dst, src, n_elems * sizeof(float));
		} else {
			for (size_t i = 0; i < n_elems; i++)
				dst[i] = f16_to_f32(read_u16_le(src + i * 2u));
		}
	}

	static void rmsnorm_vec(const float *x, const float *w, float *out, uint32_t n, float eps)
	{
		float ss = 0.0f;
		for (uint32_t i = 0; i < n; i++)
			ss += x[i] * x[i];
		const float inv = 1.0f / std::sqrtf(ss / static_cast<float>(n) + eps);
		for (uint32_t i = 0; i < n; i++)
			out[i] = x[i] * inv * w[i];
	}

	static void rmsnorm_vec_unit(float *x, uint32_t n, float eps)
	{
		float ss = 0.0f;
		for (uint32_t i = 0; i < n; i++)
			ss += x[i] * x[i];
		const float inv = 1.0f / std::sqrtf(ss / static_cast<float>(n) + eps);
		for (uint32_t i = 0; i < n; i++)
			x[i] *= inv;
	}

	static void rmsnorm_rows(const float *x,
				 const float *w,
				 float *out,
				 uint32_t n_tokens,
				 uint32_t d,
				 float eps)
	{
		for (uint32_t t = 0; t < n_tokens; t++) {
			rmsnorm_vec(x + static_cast<size_t>(t) * d, w,
				    out + static_cast<size_t>(t) * d, d, eps);
		}
	}

	static void layernorm_vec(const float *x, const float *w, const float *b, float *out,
	                          uint32_t n, float eps)
	{
		double mean = 0.0;
		for (uint32_t i = 0; i < n; i++)
			mean += static_cast<double>(x[i]);
		mean /= static_cast<double>(n);
		double var = 0.0;
		for (uint32_t i = 0; i < n; i++) {
			const double diff = static_cast<double>(x[i]) - mean;
			var += diff * diff;
		}
		var /= static_cast<double>(n);
		const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
		for (uint32_t i = 0; i < n; i++) {
			double y = (static_cast<double>(x[i]) - mean) * inv;
			if (w)
				y *= static_cast<double>(w[i]);
			if (b)
				y += static_cast<double>(b[i]);
			out[i] = static_cast<float>(y);
		}
	}

	static void layernorm_rows(const float *x, const float *w, const float *b, float *out,
	                           uint32_t n_tokens, uint32_t d, float eps)
	{
		for (uint32_t t = 0; t < n_tokens; t++) {
			layernorm_vec(x + static_cast<size_t>(t) * d, w, b,
			              out + static_cast<size_t>(t) * d, d, eps);
		}
	}

	static void layernorm_heads_2d(float *buf, const float *w, uint32_t n_tokens,
	                               uint32_t n_heads, uint32_t head_dim, float eps)
	{
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t h = 0u; h < n_heads; h++) {
				float *row =
					buf + (static_cast<size_t>(t) * n_heads + h) * head_dim;
				const float *wh = w + static_cast<size_t>(h) * head_dim;
				layernorm_vec(row, wh, nullptr, row, head_dim, eps);
			}
		}
	}

	static float apply_encoder_ffn_act(FfnActivation act, float x)
	{
		switch (act) {
		case FfnActivation::SwiGlu:
		case FfnActivation::GptOssSwiGlu:
			return x / (1.0f + std::expf(-x));
		case FfnActivation::GeluExact:
		case FfnActivation::GeGluExact:
			return encoder_gelu_exact(x);
		case FfnActivation::GeluTanh:
		case FfnActivation::GeGluTanh:
			return encoder_gelu_tanh(x);
		case FfnActivation::ReLU2:
			return relu2_f32(x);
		}
		return x;
	}

	int run_bidir_layer_cpu(uint32_t layer_idx, uint32_t n_tokens)
	{
		const auto &lw = layers_[layer_idx - layer_start_];
		const uint32_t d = cfg_.d_model;
		const uint32_t H = cfg_.n_heads;
		const uint32_t KV = cfg_.n_kv_heads;
		const uint32_t HD = cfg_.head_dim;
		const uint32_t qdim = H * HD;
		const uint32_t kvdim = KV * HD;
		const uint32_t gqa = H / KV;
		const size_t n_d = static_cast<size_t>(n_tokens) * d;

		std::vector<float> x_norm(n_d);
		const float *attn_in = hidden_.data();
		if (!cfg_.encoder.post_norm && !lw.attn_norm_w.empty()) {
			if (cfg_.encoder.use_layer_norm) {
				layernorm_rows(hidden_.data(), lw.attn_norm_w.data(),
				               lw.attn_norm_b.empty() ? nullptr
				                                      : lw.attn_norm_b.data(),
				               x_norm.data(), n_tokens, d, cfg_.rms_eps);
			} else {
				rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(),
				             n_tokens, d, cfg_.rms_eps);
			}
			attn_in = x_norm.data();
		}

		std::vector<float> q(static_cast<size_t>(n_tokens) * qdim);
		std::vector<float> k(static_cast<size_t>(n_tokens) * kvdim);
		std::vector<float> v(static_cast<size_t>(n_tokens) * kvdim);
		if (lw.has_fused_qkv) {
			const uint32_t qkv_dim = qdim + 2u * kvdim;
			std::vector<float> qkv(static_cast<size_t>(n_tokens) * qkv_dim);
			matmul(attn_in, n_tokens, lw.attn_qkv_full, &lw.attn_qkv_bias, qkv.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *src = qkv.data() + static_cast<size_t>(t) * qkv_dim;
				std::memcpy(q.data() + static_cast<size_t>(t) * qdim, src,
				            qdim * sizeof(float));
				std::memcpy(k.data() + static_cast<size_t>(t) * kvdim, src + qdim,
				            kvdim * sizeof(float));
				std::memcpy(v.data() + static_cast<size_t>(t) * kvdim,
				            src + qdim + kvdim, kvdim * sizeof(float));
			}
		} else {
			matmul(attn_in, n_tokens, lw.attn_q, &lw.attn_q_bias, q.data());
			matmul(attn_in, n_tokens, lw.attn_k, &lw.attn_k_bias, k.data());
			matmul(attn_in, n_tokens, lw.attn_v, &lw.attn_v_bias, v.data());
		}

		if (!lw.attn_q_norm_w.empty()) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				for (uint32_t h = 0u; h < H; h++) {
					float *qh =
						q.data() + (static_cast<size_t>(t) * H + h) * HD;
					rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, HD,
					            cfg_.rms_eps);
				}
			}
		}
		if (!lw.attn_k_norm_w.empty()) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				for (uint32_t h = 0u; h < KV; h++) {
					float *kh =
						k.data() + (static_cast<size_t>(t) * KV + h) * HD;
					rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, HD,
					            cfg_.rms_eps);
				}
			}
		}
		if (cfg_.encoder.use_rope) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				for (uint32_t h = 0u; h < H; h++)
					apply_rope(q.data() + (static_cast<size_t>(t) * H + h) * HD,
					           t, layer_idx);
				for (uint32_t h = 0u; h < KV; h++)
					apply_rope(k.data() +
					                   (static_cast<size_t>(t) * KV + h) * HD,
					           t, layer_idx);
			}
		}

		const float scale = (cfg_.encoder.attn_scale_override > 0.0f)
		                            ? cfg_.encoder.attn_scale_override
		                            : (1.0f / std::sqrtf(static_cast<float>(HD)));
		const uint32_t swa_r = encoder_swa_radius(cfg_, layer_idx);

		std::vector<float> attn_out(static_cast<size_t>(n_tokens) * qdim, 0.0f);
		std::vector<float> scores(n_tokens);
		for (uint32_t qt = 0u; qt < n_tokens; qt++) {
			const uint32_t k_start = (swa_r > 0u && qt > swa_r) ? (qt - swa_r) : 0u;
			const uint32_t k_end =
				(swa_r > 0u) ? std::min<uint32_t>(n_tokens - 1u, qt + swa_r)
					     : (n_tokens - 1u);
			for (uint32_t h = 0u; h < H; h++) {
				const uint32_t kvh = h / gqa;
				const float *qh = q.data() + (static_cast<size_t>(qt) * H + h) * HD;
				float max_s = -std::numeric_limits<float>::infinity();
				for (uint32_t kt = k_start; kt <= k_end; kt++) {
					const float *kh = k.data() +
					                  (static_cast<size_t>(kt) * KV + kvh) * HD;
					float dot = 0.0f;
					for (uint32_t i = 0u; i < HD; i++)
						dot += qh[i] * kh[i];
					const float s = dot * scale;
					scores[kt] = s;
					if (s > max_s)
						max_s = s;
				}
				float sum_e = 0.0f;
				for (uint32_t kt = k_start; kt <= k_end; kt++) {
					scores[kt] = std::expf(scores[kt] - max_s);
					sum_e += scores[kt];
				}
				const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
				float *oh =
					attn_out.data() + (static_cast<size_t>(qt) * H + h) * HD;
				std::fill(oh, oh + HD, 0.0f);
				for (uint32_t kt = k_start; kt <= k_end; kt++) {
					const float w = scores[kt] * inv_s;
					const float *vh = v.data() +
					                  (static_cast<size_t>(kt) * KV + kvh) * HD;
					for (uint32_t i = 0u; i < HD; i++)
						oh[i] += w * vh[i];
				}
			}
		}

		std::vector<float> proj_out(n_d);
		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias,
		       proj_out.data());
		if (cfg_.encoder.post_norm) {
			for (size_t i = 0u; i < n_d; i++)
				hidden_[i] += proj_out[i];
			layernorm_rows(hidden_.data(), lw.attn_post_norm_w.data(),
			               lw.attn_post_norm_b.empty() ? nullptr
			                                           : lw.attn_post_norm_b.data(),
			               hidden_.data(), n_tokens, d, cfg_.rms_eps);
		} else if (cfg_.encoder.has_post_sublayer_norm) {
			rmsnorm_rows(proj_out.data(), lw.attn_post_norm_w.data(), proj_out.data(),
			             n_tokens, d, cfg_.rms_eps);
			for (size_t i = 0u; i < n_d; i++)
				hidden_[i] += proj_out[i];
		} else {
			for (size_t i = 0u; i < n_d; i++)
				hidden_[i] += proj_out[i];
		}

		/* FFN sublayer */
		const float *ffn_in = hidden_.data();
		if (!cfg_.encoder.post_norm && !lw.ffn_norm_w.empty()) {
			if (cfg_.encoder.use_layer_norm) {
				layernorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
				               lw.ffn_norm_b.empty() ? nullptr
				                                     : lw.ffn_norm_b.data(),
				               x_norm.data(), n_tokens, d, cfg_.rms_eps);
			} else {
				rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), x_norm.data(),
				             n_tokens, d, cfg_.rms_eps);
			}
			ffn_in = x_norm.data();
		}

		const uint32_t d_ff = static_cast<uint32_t>(lw.ffn_down.dims[0]);
		std::vector<float> act(static_cast<size_t>(n_tokens) * d_ff);
		if (lw.has_fused_gate_up) {
			std::vector<float> gu(static_cast<size_t>(n_tokens) * 2u * d_ff);
			matmul(ffn_in, n_tokens, lw.ffn_gate_up, &lw.ffn_gate_up_bias, gu.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *g = gu.data() + static_cast<size_t>(t) * 2u * d_ff;
				const float *u = g + d_ff;
				float *dst = act.data() + static_cast<size_t>(t) * d_ff;
				for (uint32_t j = 0u; j < d_ff; j++)
					dst[j] = apply_encoder_ffn_act(cfg_.encoder.ffn_act, g[j]) *
					         u[j];
			}
		} else if (lw.ffn_gate.ndims == 0u) {
			matmul(ffn_in, n_tokens, lw.ffn_up, &lw.ffn_up_bias, act.data());
			for (size_t i = 0u; i < act.size(); i++)
				act[i] = apply_encoder_ffn_act(cfg_.encoder.ffn_act, act[i]);
		} else {
			std::vector<float> gate(static_cast<size_t>(n_tokens) * d_ff);
			std::vector<float> up(static_cast<size_t>(n_tokens) * d_ff);
			matmul(ffn_in, n_tokens, lw.ffn_gate, nullptr, gate.data());
			matmul(ffn_in, n_tokens, lw.ffn_up, &lw.ffn_up_bias, up.data());
			for (size_t i = 0u; i < act.size(); i++)
				act[i] = apply_encoder_ffn_act(cfg_.encoder.ffn_act, gate[i]) *
				         up[i];
		}

		matmul(act.data(), n_tokens, lw.ffn_down, &lw.ffn_down_bias, proj_out.data());
		if (cfg_.encoder.post_norm) {
			for (size_t i = 0u; i < n_d; i++)
				hidden_[i] += proj_out[i];
			layernorm_rows(hidden_.data(), lw.ffn_post_norm_w.data(),
			               lw.ffn_post_norm_b.empty() ? nullptr
			                                          : lw.ffn_post_norm_b.data(),
			               hidden_.data(), n_tokens, d, cfg_.rms_eps);
		} else if (cfg_.encoder.has_post_sublayer_norm) {
			rmsnorm_rows(proj_out.data(), lw.ffn_post_norm_w.data(), proj_out.data(),
			             n_tokens, d, cfg_.rms_eps);
			for (size_t i = 0u; i < n_d; i++)
				hidden_[i] += proj_out[i];
		} else {
			for (size_t i = 0u; i < n_d; i++)
				hidden_[i] += proj_out[i];
		}
		return 0;
	}

	int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                      std::string *err = nullptr) override
	{
		if (layers_.empty() && !has_lm_head_ && !has_embed_) {
			if (err)
				*err = "cannot load LoRA adapter before loading a base model";
			return -EINVAL;
		}
		CpuLoraAdapter loaded;
		loaded.targets.reserve(adapter.tensors.size());
		for (const LoraTensor &t : adapter.tensors) {
			if (experts_only_)
				continue;
			if (t.key.target == LoraTarget::LmHead) {
				if (!has_head_ || !has_lm_head_)
					continue;
			} else {
				if (t.key.layer_idx < 0 ||
				    static_cast<uint32_t>(t.key.layer_idx) < layer_start_ ||
				    static_cast<uint32_t>(t.key.layer_idx) >= layer_end_) {
					continue;
				}
			}

			bool fused_qkv = false;
			bool fused_gu = false;
			bool fused_qkvz = false;
			if (t.key.layer_idx >= 0) {
				const CpuLayerWeights &lw =
					layers_[static_cast<size_t>(t.key.layer_idx) -
				                layer_start_];
				fused_qkv = lw.attn_qkv_full.ndims >= 2u;
				fused_gu = lw.ffn_gate_up.ndims >= 2u;
				fused_qkvz = lw.has_fused_qkvz && lw.attn_qkvz.ndims >= 2u;
			}
			ResolvedLoraTarget resolved{};
			if (!resolve_lora_target_for_model(t, cfg_, fused_qkv, fused_gu, resolved,
			                                   err, fused_qkvz))
				return -EINVAL;

			const TensorView *base = find_loaded_base_weight(resolved.base_key);
			if (!base || base->ndims < 2u) {
				if (err) {
					*err = "LoRA target '" + t.canonical_name +
					       "' does not match a loaded projection on CPU "
					       "backend";
				}
				return -EINVAL;
			}
			if (base->dims[0] != t.in_dim ||
			    static_cast<uint64_t>(resolved.out_offset) + resolved.out_dim >
			            base->dims[1]) {
				if (err) {
					*err = "LoRA shape mismatch for '" + t.canonical_name +
					       "' (adapter in=" + std::to_string(t.in_dim) +
					       " out=" + std::to_string(t.out_dim) +
					       " off=" + std::to_string(resolved.out_offset) +
					       ", base in=" + std::to_string(base->dims[0]) +
					       " out=" + std::to_string(base->dims[1]) + ")";
				}
				return -EINVAL;
			}

			CpuLoraTarget ct;
			ct.base_weight = base;
			ct.base_key = resolved.base_key;
			ct.in_dim = t.in_dim;
			ct.out_dim = resolved.out_dim;
			ct.out_offset = resolved.out_offset;
			ct.rank = t.rank;
			ct.base_scale = t.base_scale;
			ct.a_f32.resize(t.a_f16.size());
			for (size_t i = 0u; i < t.a_f16.size(); i++)
				ct.a_f32[i] = f16_to_f32(t.a_f16[i]);
			ct.b_f32.resize(t.b_f16.size());
			for (size_t i = 0u; i < t.b_f16.size(); i++)
				ct.b_f32[i] = f16_to_f32(t.b_f16[i]);
			loaded.targets.push_back(std::move(ct));
		}

		lora_adapters_[adapter_id] = std::move(loaded);
		rebuild_active_lora_map();
		return 0;
	}

	void unload_lora_adapter(uint32_t adapter_id) override
	{
		lora_adapters_.erase(adapter_id);
		active_lora_bindings_.erase(
			std::remove_if(active_lora_bindings_.begin(), active_lora_bindings_.end(),
		                       [adapter_id](const ActiveLoraBinding &b) {
					       return b.adapter_id == adapter_id;
				       }),
			active_lora_bindings_.end());
		rebuild_active_lora_map();
	}

	int set_active_loras(const ActiveLoraBinding *bindings, size_t count) override
	{
		if (count > 0u && !bindings)
			return -EINVAL;
		std::vector<ActiveLoraBinding> next;
		next.reserve(count);
		for (size_t i = 0u; i < count; i++) {
			if (!std::isfinite(bindings[i].scale))
				return -EINVAL;
			if (lora_adapters_.find(bindings[i].adapter_id) == lora_adapters_.end())
				return -ENOENT;
			next.push_back(bindings[i]);
		}
		active_lora_bindings_ = std::move(next);
		rebuild_active_lora_map();
		return 0;
	}

	const TensorView *find_loaded_base_weight(LoraSlotKey key) const
	{
		if (key.target == LoraTarget::LmHead)
			return has_lm_head_ ? &lm_head_ : nullptr;
		if (key.layer_idx < 0 || static_cast<uint32_t>(key.layer_idx) < layer_start_ ||
		    static_cast<uint32_t>(key.layer_idx) >= layer_end_) {
			return nullptr;
		}
		const CpuLayerWeights &lw =
			layers_[static_cast<size_t>(key.layer_idx) - layer_start_];
		switch (key.target) {
		case LoraTarget::AttnQ:
			if (lw.attn_q.ndims >= 2u)
				return &lw.attn_q;
			return lw.mla_q.ndims >= 2u ? &lw.mla_q : nullptr;
		case LoraTarget::AttnK:
			return lw.attn_k.ndims >= 2u ? &lw.attn_k : nullptr;
		case LoraTarget::AttnV:
			return lw.attn_v.ndims >= 2u ? &lw.attn_v : nullptr;
		case LoraTarget::AttnO:
			return lw.attn_output.ndims >= 2u ? &lw.attn_output : nullptr;
		case LoraTarget::AttnQkv:
			if (lw.attn_qkv_full.ndims >= 2u)
				return &lw.attn_qkv_full;
			if (lw.has_fused_qkvz && lw.attn_qkvz.ndims >= 2u)
				return &lw.attn_qkvz;
			return lw.attn_qkv.ndims >= 2u ? &lw.attn_qkv : nullptr;

		case LoraTarget::AttnGate:
			return lw.attn_gate.ndims >= 2u ? &lw.attn_gate : nullptr;
		case LoraTarget::AttnQA:
			return lw.mla_q_a.ndims >= 2u ? &lw.mla_q_a : nullptr;
		case LoraTarget::AttnQB:
			return lw.mla_q_b.ndims >= 2u ? &lw.mla_q_b : nullptr;
		case LoraTarget::AttnKvAMqa:
			return lw.mla_kv_a.ndims >= 2u ? &lw.mla_kv_a : nullptr;
		case LoraTarget::FfnGate:
			return lw.ffn_gate.ndims >= 2u ? &lw.ffn_gate : nullptr;
		case LoraTarget::FfnUp:
			return lw.ffn_up.ndims >= 2u ? &lw.ffn_up : nullptr;
		case LoraTarget::FfnDown:
			return lw.ffn_down.ndims >= 2u ? &lw.ffn_down : nullptr;
		case LoraTarget::FfnGateUp:
			return lw.ffn_gate_up.ndims >= 2u ? &lw.ffn_gate_up : nullptr;
		case LoraTarget::SsmOut:
			return lw.ssm_out.ndims >= 2u ? &lw.ssm_out : nullptr;
		case LoraTarget::AttnKvB:
		case LoraTarget::LmHead:
		case LoraTarget::Unknown:
			break;
		}
		return nullptr;
	}

	void rebuild_active_lora_map()
	{
		active_lora_by_weight_.clear();
		for (const ActiveLoraBinding &b : active_lora_bindings_) {
			if (b.scale == 0.0f)
				continue;
			auto it = lora_adapters_.find(b.adapter_id);
			if (it == lora_adapters_.end())
				continue;
			for (const CpuLoraTarget &ct : it->second.targets) {
				const float eff = ct.base_scale * b.scale;
				if (eff == 0.0f || !ct.base_weight)
					continue;
				active_lora_by_weight_[ct.base_weight].push_back({&ct, eff});
			}
		}
	}

	void matmul_split_pair(const float *x, uint32_t n_tokens, const TensorView &w,
	                       uint32_t a_dim, uint32_t b_dim, float *out_a, float *out_b) const
	{
		const size_t row_dim = static_cast<size_t>(a_dim) + static_cast<size_t>(b_dim);
		std::vector<float> tmp(static_cast<size_t>(n_tokens) * row_dim);
		matmul(x, n_tokens, w, nullptr, tmp.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *src = tmp.data() + static_cast<size_t>(t) * row_dim;
			if (a_dim > 0u) {
				std::memcpy(out_a + static_cast<size_t>(t) * a_dim, src,
				            static_cast<size_t>(a_dim) * sizeof(float));
			}
			if (b_dim > 0u) {
				std::memcpy(out_b + static_cast<size_t>(t) * b_dim, src + a_dim,
				            static_cast<size_t>(b_dim) * sizeof(float));
			}
		}
	}

	void matmul(const float *x,
		    uint32_t n_tokens,
		    const TensorView &w,
		    const std::vector<float> *bias,
		    float *y) const
	{
		const uint64_t K = w.dims[0];
		const uint32_t R = static_cast<uint32_t>(w.dims[1]);
		const WeightBundle wb = weight_bundle_from_tensor_view(w);
		const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
		const float *bias_ptr = (bias && bias->size() == R) ? bias->data() : nullptr;

		pool_->parallel_rows(R, [&](uint32_t r0, uint32_t r1) {
			for (uint32_t r = r0; r < r1; r++) {
				const float b = bias_ptr ? bias_ptr[r] : 0.0f;
				for (uint32_t t = 0; t < n_tokens; t++) {
					const float *xt = x + static_cast<size_t>(t) * K;
					y[static_cast<size_t>(t) * R + r] =
						(ops ? ops->dot_row(wb, r, xt, K) : 0.0f) + b;
				}
			}
		});

		if (!active_lora_by_weight_.empty()) {
			auto it = active_lora_by_weight_.find(&w);
			if (it != active_lora_by_weight_.end()) {
				for (const ActiveCpuLoraEntry &e : it->second) {
					lora_add_residual_cpu(x, n_tokens, static_cast<uint32_t>(K),
					                      e.target->a_f32.data(),
					                      e.target->b_f32.data(),
					                      e.target->rank, e.target->out_dim, R,
					                      e.target->out_offset, e.eff_scale, y);
				}
			}
		}
	}

	static void apply_rope_vec(float *vec,
				   uint32_t rdim,
				   uint32_t pos,
				   float theta,
				   bool neox)
	{
		const uint32_t half = rdim / 2u;
		const float fpos = static_cast<float>(pos);
		const float inv_rdim = 1.0f / static_cast<float>(rdim);

		if (neox) {
			for (uint32_t i = 0; i < half; i++) {
				const float freq = 1.0f / std::powf(theta, 2.0f * static_cast<float>(i) * inv_rdim);
				const float ang  = fpos * freq;
				const float c    = std::cosf(ang);
				const float s    = std::sinf(ang);
				const float x0   = vec[i];
				const float x1   = vec[i + half];
				vec[i]        = x0 * c - x1 * s;
				vec[i + half] = x0 * s + x1 * c;
			}
		} else {
			for (uint32_t i = 0; i < half; i++) {
				const float freq = 1.0f / std::powf(theta, 2.0f * static_cast<float>(i) * inv_rdim);
				const float ang  = fpos * freq;
				const float c    = std::cosf(ang);
				const float s    = std::sinf(ang);
				const float x0   = vec[2u * i];
				const float x1   = vec[2u * i + 1u];
				vec[2u * i]      = x0 * c - x1 * s;
				vec[2u * i + 1u] = x0 * s + x1 * c;
			}
		}
	}

	const TensorView *materialize_view(const ModelStore &store, const TensorView *tv) const
	{
		if (!tv)
			return nullptr;
		auto it = resolved_cache_.find(tv);
		if (it != resolved_cache_.end())
			return it->second;
		std::vector<std::vector<uint8_t>> plane_scratch;
		WeightBundle wb{};
		if (store.materialize_bundle(*tv, plane_scratch, wb, nullptr) != 0)
			return nullptr;

		auto bundle_matches_view = [&](const WeightBundle &b) -> bool {
			if (!b.materialized || !tv->bundle.materialized)
				return false;
			if (b.format != tv->bundle.format ||
			    b.ggml_type != tv->bundle.ggml_type ||
			    b.n_planes != tv->bundle.n_planes ||
			    b.bits != tv->bundle.bits ||
			    b.group_size != tv->bundle.group_size ||
			    b.n_planes == 0u)
				return false;
			for (uint32_t p = 0u; p < b.n_planes; p++) {
				const WeightPlane &a = b.planes[p];
				const WeightPlane &c = tv->bundle.planes[p];
				if (a.data != c.data || a.nbytes != c.nbytes ||
				    a.row_bytes != c.row_bytes ||
				    a.expert_stride != c.expert_stride ||
				    a.dtype != c.dtype)
					return false;
			}
			return b.planes[0].data == tv->data && b.planes[0].nbytes == tv->nbytes;
		};

		if (plane_scratch.empty() && bundle_matches_view(wb)) {
			resolved_cache_[tv] = tv;
			return tv;
		}

		TensorView mv = *tv;
		mv.bundle = wb;
		for (auto &buf : plane_scratch) {
			if (buf.empty())
				continue;
			const uint8_t *old_base = buf.data();
			const size_t   old_size = buf.size();
			owned_blobs_.push_back(std::move(buf));
			const uint8_t *new_base = owned_blobs_.back().data();
			for (uint32_t p = 0u; p < mv.bundle.n_planes; p++) {
				const uint8_t *pd = mv.bundle.planes[p].data;
				if (pd >= old_base && pd <= old_base + old_size) {
					const size_t off = static_cast<size_t>(pd - old_base);
					mv.bundle.planes[p].data = new_base + off;
				}
			}
		}
		if (mv.bundle.n_planes > 0u) {
			mv.data   = mv.bundle.planes[0].data;
			mv.nbytes = mv.bundle.planes[0].nbytes;
		}
		materialized_views_.push_back(std::move(mv));
		const TensorView *res = &materialized_views_.back();
		resolved_cache_[tv] = res;
		return res;
	}

	int load_f32_vec(const ModelStore &store, const TensorView *tv, std::vector<float> &out) const
	{
		const TensorView *mv = materialize_view(store, tv);
		if (!mv)
			return -EIO;
		return load_weight_f32(mv, out);
	}

	int load_ple_norm_tiled(const ModelStore &store, const TensorView *tv,
				size_t hc_dim, std::vector<float> &out) const
	{
		if (!tv) {
			out.assign(hc_dim, 1.0f);
			return 0;
		}
		std::vector<float> raw;
		int rc = load_f32_vec(store, tv, raw);
		if (rc != 0)
			return rc;
		if (raw.size() == hc_dim) {
			out = std::move(raw);
			return 0;
		}
		if (raw.size() == cfg_.d_model && cfg_.hc_mult > 1u) {
			out.resize(hc_dim);
			for (uint32_t c = 0u; c < cfg_.hc_mult; c++)
				std::memcpy(out.data() + static_cast<size_t>(c) * cfg_.d_model,
					    raw.data(), cfg_.d_model * sizeof(float));
			return 0;
		}
		return -EINVAL;
	}

	void apply_rope(float *vec, uint32_t pos, uint32_t global_layer = 0xFFFFFFFFu) const
	{
		const uint32_t layer_hd = (global_layer != 0xFFFFFFFFu)
		                                  ? cfg_.head_dim_for_layer(global_layer)
		                                  : cfg_.head_dim;
		const uint32_t rdim = !cfg_.layer_head_dims.empty()
		                              ? layer_hd
		                              : (cfg_.rotary_dim > 0u ? cfg_.rotary_dim : layer_hd);
		const uint32_t half = rdim / 2u;
		if (half == 0u)
			return;
		const bool use_local = (global_layer != 0xFFFFFFFFu) &&
		                       rope_uses_local_table(cfg_, global_layer) &&
		                       rope_inv_freq_local_.size() == half;
		const std::vector<float> &tbl = use_local ? rope_inv_freq_local_ : rope_inv_freq_;
		if (tbl.size() == half) {
			const float mscale = use_local ? 1.0f : rope_mscale_;
			for (uint32_t i = 0u; i < half; i++) {
				const float ang = static_cast<float>(pos) * tbl[i];
				const float c = std::cosf(ang) * mscale;
				const float s = std::sinf(ang) * mscale;
				const uint32_t idx0 = cfg_.rope_neox ? i : (2u * i);
				const uint32_t idx1 = cfg_.rope_neox ? (i + half) : (2u * i + 1u);
				const float x0 = vec[idx0];
				const float x1 = vec[idx1];
				vec[idx0] = x0 * c - x1 * s;
				vec[idx1] = x0 * s + x1 * c;
			}
			return;
		}
		apply_rope_vec(vec, rdim, pos, cfg_.rope_theta, cfg_.rope_neox);
	}

	/* RoPE position for a token at KV index kv_pos; KV storage stays linear. */
	uint32_t rope_position(uint32_t slot_id, uint32_t kv_pos) const
	{
		const int64_t delta = slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
		return static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(kv_pos) + delta));
	}

	/* Rotate pair i by pos3[axis_lut[i]] (3D MRoPE). */
	void apply_rope_mrope(float *vec, const int32_t *pos3, uint32_t global_layer) const
	{
		const uint32_t rdim = cfg_.rotary_dim > 0u ? cfg_.rotary_dim : cfg_.head_dim;
		const uint32_t half = rdim / 2u;
		if (half == 0u || mrope_axis_lut_.size() != half) {
			apply_rope(vec, static_cast<uint32_t>(std::max<int32_t>(0, pos3[0])), global_layer);
			return;
		}
		const bool use_local = (global_layer != 0xFFFFFFFFu) &&
				       rope_uses_local_table(cfg_, global_layer) &&
				       rope_inv_freq_local_.size() == half;
		const std::vector<float> &tbl = use_local ? rope_inv_freq_local_ : rope_inv_freq_;
		const float mscale = (use_local || tbl.size() != half) ? 1.0f : rope_mscale_;
		const float inv_rdim = 1.0f / static_cast<float>(rdim);
		for (uint32_t i = 0u; i < half; i++) {
			const float freq = (tbl.size() == half)
						   ? tbl[i]
						   : 1.0f / std::powf(cfg_.rope_theta, 2.0f * static_cast<float>(i) * inv_rdim);
			const float ang = static_cast<float>(std::max<int32_t>(0, pos3[mrope_axis_lut_[i]])) * freq;
			const float c   = std::cosf(ang) * mscale;
			const float s   = std::sinf(ang) * mscale;
			const uint32_t idx0 = cfg_.rope_neox ? i : (2u * i);
			const uint32_t idx1 = cfg_.rope_neox ? (i + half) : (2u * i + 1u);
			const float x0 = vec[idx0];
			const float x1 = vec[idx1];
			vec[idx0] = x0 * c - x1 * s;
			vec[idx1] = x0 * s + x1 * c;
		}
	}

	/* Full-attention RoPE for chunk token t: explicit 3D coordinates when pending, else scalar. */
	void apply_rope_chunk_token(float *vec, uint32_t t, uint32_t rope_pos, uint32_t global_layer) const
	{
		if (!pending_mrope_pos_.empty())
			apply_rope_mrope(vec, pending_mrope_pos_.data() + static_cast<size_t>(t) * 3u, global_layer);
		else
			apply_rope(vec, rope_pos, global_layer);
	}

	int load_hc_from_manifest(const ModelStore &store,
				  const MhcWeightManifest &m,
				  CpuHcBlock &out) const
	{
		CpuHcBlock tmp{};
		int rc = load_f32_vec(store, m.norm, tmp.norm_w);
		if (rc != 0)
			return rc;
		const TensorView *wu = materialize_view(store, m.up);
		if (!wu)
			return -EIO;
		tmp.up = *wu;

		if (m.is_fused) {
			const TensorView *wdi = materialize_view(store, m.down_inject);
			if (!wdi)
				return -EIO;
			tmp.down       = slice_matrix_rows(*wdi, 0u, m.low_rank);
			tmp.inject     = slice_matrix_rows(*wdi, m.low_rank, cfg_.hc_mult);
			tmp.has_inject = true;
		} else {
			const TensorView *wd = materialize_view(store, m.down);
			if (!wd)
				return -EIO;
			tmp.down = *wd;
			if (m.has_inject) {
				const TensorView *wi = materialize_view(store, m.inject);
				if (!wi)
					return -EIO;
				tmp.inject     = *wi;
				tmp.has_inject = true;
			}
		}
		out = std::move(tmp);
		return 0;
	}

	int load_glm5_hc_from_manifest(const ModelStore &store, const Glm5HcWeightManifest &m, CpuGlm5Hc &out) const
	{
		std::vector<float> scale;
		int rc = load_f32_vec(store, m.fn, out.fn);
		if (rc == 0)
			rc = load_f32_vec(store, m.base, out.base);
		if (rc == 0)
			rc = load_f32_vec(store, m.scale, scale);
		if (rc != 0)
			return rc;
		const size_t hc = cfg_.hc_mult;
		if (out.fn.size() != (2u + hc) * hc * hc * cfg_.d_model || out.base.size() != (2u + hc) * hc ||
		    scale.size() != 3u)
			return -EINVAL;
		for (size_t i = 0u; i < 3u; i++)
			out.scale[i] = scale[i];
		return 0;
	}

	int load_kda_from_manifest(const ModelStore &store, const KdaAttnWeightManifest &a, CpuLayerWeights &lw) const
	{
		const KdaParams &kp = cfg_.glm5.kda;
		const uint32_t   W = kp.width(), K = kp.conv_kernel;
		struct Slot {
			const TensorView *src;
			TensorView       *dst;
		};
		const Slot views[] = {
			{a.q, &lw.attn_q},       {a.k, &lw.attn_k},       {a.v, &lw.attn_v},
			{a.f_a, &lw.kda_f_a},    {a.f_b, &lw.kda_f_b},    {a.g_a, &lw.kda_g_a},
			{a.g_b, &lw.kda_g_b},    {a.b, &lw.kda_b},        {a.output, &lw.attn_output},
		};
		for (const Slot &s : views) {
			const TensorView *mv = materialize_view(store, s.src);
			if (!mv)
				return -EIO;
			*s.dst = *mv;
		}
		int rc = 0;
		if ((rc = load_f32_vec(store, a.a_log, lw.kda_a_log)) != 0 ||
		    (rc = load_f32_vec(store, a.dt_bias, lw.kda_dt_bias)) != 0 ||
		    (rc = load_f32_vec(store, a.o_norm, lw.kda_o_norm)) != 0)
			return rc;
		if (lw.kda_a_log.size() != kp.num_heads || lw.kda_dt_bias.size() != W ||
		    lw.kda_o_norm.size() != kp.head_dim)
			return -EINVAL;

		std::vector<uint8_t> scratch;
		lw.kda_conv.clear();
		if (a.fused_conv) {
			if ((rc = load_conv1d_f32_from_store(&store, a.conv, K, 3u * W, scratch, lw.kda_conv)) != 0)
				return rc;
		} else {
			const TensorView *convs[3] = {a.q_conv, a.k_conv, a.v_conv};
			for (const TensorView *cv : convs) {
				std::vector<float> part;
				if ((rc = load_conv1d_f32_from_store(&store, cv, K, W, scratch, part)) != 0)
					return rc;
				lw.kda_conv.insert(lw.kda_conv.end(), part.begin(), part.end());
			}
		}
		return lw.kda_conv.size() == static_cast<size_t>(3u) * W * K ? 0 : -EINVAL;
	}

	int load_dsa_from_manifest(const ModelStore &store, const DsaIndexerWeightManifest &d, CpuLayerWeights &lw) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		struct Slot {
			const TensorView *src;
			TensorView       *dst;
		};
		/* The key-pool gate and position bias are absent from an uncompressed (one key per block) indexer. */
		const Slot views[] = {
			{d.wq_b, &lw.dsa_wq_b},
			{d.wk, &lw.dsa_wk},
			{d.weights_proj, &lw.dsa_wproj},
			{d.pool_gate, &lw.dsa_gate},
		};
		for (const Slot &s : views) {
			if (!s.src)
				continue;
			const TensorView *mv = materialize_view(store, s.src);
			if (!mv)
				return -EIO;
			*s.dst = *mv;
		}
		if (!d.wq_b || !d.wk || !d.weights_proj || (dp.kpool > 1u && (!d.pool_gate || !d.pool_ape)))
			return -EINVAL; /* blocks of several keys are pooled by the gate and the position bias */
		int rc = 0;
		if ((rc = load_f32_vec(store, d.k_norm, lw.dsa_k_norm_w)) != 0)
			return rc;
		lw.dsa_ape.clear();
		if (d.pool_ape && (rc = load_f32_vec(store, d.pool_ape, lw.dsa_ape)) != 0)
			return rc;
		lw.dsa_k_norm_b.clear();
		if (d.k_norm_bias && (rc = load_f32_vec(store, d.k_norm_bias, lw.dsa_k_norm_b)) != 0)
			return rc;
		if (lw.dsa_k_norm_w.size() != dp.head_dim ||
		    (!lw.dsa_ape.empty() && lw.dsa_ape.size() != static_cast<size_t>(dp.kpool) * dp.head_dim) ||
		    (!lw.dsa_k_norm_b.empty() && lw.dsa_k_norm_b.size() != dp.head_dim))
			return -EINVAL;
		return 0;
	}

	int load_moe_from_manifest(const ModelStore &store,
				   const MoeWeightManifest &m,
				   CpuLayerWeights &lw) const
	{
		const TensorView *de = materialize_view(store, m.down_exps);
		if (!de)
			return -EIO;
		lw.moe_non_gated = m.non_gated;
		if (m.non_gated) {
			const TensorView *ue = materialize_view(store, m.up_exps);
			if (!ue)
				return -EIO;
			lw.ffn_up_exps = *ue;
			lw.fused_gate_up_exps = false;
		} else if (m.fused_gate_up) {
			const TensorView *gup = materialize_view(store, m.gate_up_exps);
			if (!gup)
				return -EIO;
			lw.ffn_gate_up_exps   = *gup;
			lw.fused_gate_up_exps = true;
		} else {
			const TensorView *ge = materialize_view(store, m.gate_exps);
			const TensorView *ue = materialize_view(store, m.up_exps);
			if (!ge || !ue)
				return -EIO;
			lw.ffn_gate_exps      = *ge;
			lw.ffn_up_exps        = *ue;
			lw.fused_gate_up_exps = false;
		}
		lw.ffn_down_exps = *de;
		lw.d_ff_expert   = m.d_ff_expert;
		lw.moe_latent_dim = m.latent_dim;
		if (m.latent_dim > 0u) {
			const TensorView *ld = materialize_view(store, m.latent_down);
			const TensorView *lu = materialize_view(store, m.latent_up);
			if (!ld || !lu)
				return -EIO;
			lw.ffn_latent_down = *ld;
			lw.ffn_latent_up = *lu;
			if (m.latent_down_bias) {
				int rc = load_f32_vec(store, m.latent_down_bias,
				                      lw.ffn_latent_down_bias);
				if (rc != 0)
					return rc;
			}
			if (m.latent_up_bias) {
				int rc = load_f32_vec(store, m.latent_up_bias,
				                      lw.ffn_latent_up_bias);
				if (rc != 0)
					return rc;
			}
		}
		lw.is_moe        = true;

		if (m.gate_up_exps_bias) {
			int rc = load_f32_vec(store, m.gate_up_exps_bias, lw.ffn_gate_up_exps_bias);
			if (rc != 0)
				return rc;
		}
		if (m.gate_exps_bias) {
			int rc = load_f32_vec(store, m.gate_exps_bias, lw.ffn_gate_exps_bias);
			if (rc != 0)
				return rc;
		}
		if (m.up_exps_bias) {
			int rc = load_f32_vec(store, m.up_exps_bias, lw.ffn_up_exps_bias);
			if (rc != 0)
				return rc;
		}
		if (m.down_exps_bias) {
			int rc = load_f32_vec(store, m.down_exps_bias, lw.ffn_down_exps_bias);
			if (rc != 0)
				return rc;
		}

		if (!m.router)
			return 0; /* experts_only */

		const TensorView *router = materialize_view(store, m.router);
		if (!router)
			return -EIO;
		lw.ffn_gate_inp = *router;

		if (m.router_bias) {
			int rc = load_f32_vec(store, m.router_bias, lw.router_bias);
			if (rc != 0)
				return rc;
		}
		if (m.router_scale) {
			int rc = load_f32_vec(store, m.router_scale, lw.router_scale);
			if (rc != 0)
				return rc;
		}
		if (m.per_expert_scale) {
			int rc = load_f32_vec(store, m.per_expert_scale, lw.per_expert_scale);
			if (rc != 0)
				return rc;
		}
		if (m.ffn_pre_norm_2) {
			int rc = load_f32_vec(store, m.ffn_pre_norm_2, lw.ffn_pre_norm_2_w);
			if (rc != 0)
				return rc;
		}
		if (m.ffn_post_norm_1) {
			int rc = load_f32_vec(store, m.ffn_post_norm_1, lw.ffn_post_norm_1_w);
			if (rc != 0)
				return rc;
		}
		if (m.ffn_post_norm_2) {
			int rc = load_f32_vec(store, m.ffn_post_norm_2, lw.ffn_post_norm_2_w);
			if (rc != 0)
				return rc;
		}

		if (m.has_shared_expert) {
			lw.shared_non_gated = m.shared_non_gated;
			if (m.shared_non_gated) {
				const TensorView *su = materialize_view(store, m.shared_up);
				if (!su)
					return -EIO;
				lw.ffn_up_shexp = *su;
			} else if (m.shared_fused_gate_up) {
				const TensorView *sgu = materialize_view(store, m.shared_gate_up);
				if (!sgu)
					return -EIO;
				lw.ffn_gate_shexp = slice_matrix_rows(*sgu, 0u, m.d_ff_shared);
				lw.ffn_up_shexp   = slice_matrix_rows(*sgu, m.d_ff_shared, m.d_ff_shared);
				if (lw.ffn_gate_shexp.ndims == 0u || lw.ffn_up_shexp.ndims == 0u) {
					if (sgu->ndims < 2u ||
					    sgu->dims[1] !=
					            2ull * static_cast<uint64_t>(m.d_ff_shared))
						return -EINVAL;
					lw.ffn_gate_shexp = TensorView{};
					lw.ffn_up_shexp = TensorView{};
					lw.ffn_gate_up_shexp = *sgu;
					lw.has_fused_shexp_gu = true;
				}
			} else {
				const TensorView *sg = materialize_view(store, m.shared_gate);
				const TensorView *su = materialize_view(store, m.shared_up);
				if (!sg || !su)
					return -EIO;
				lw.ffn_gate_shexp = *sg;
				lw.ffn_up_shexp   = *su;
			}
			const TensorView *sd = materialize_view(store, m.shared_down);
			if (!sd)
				return -EIO;
			lw.ffn_down_shexp = *sd;
			lw.d_ff_shared    = m.d_ff_shared;
			if (m.shared_gate_inp) {
				int rc = load_f32_vec(store, m.shared_gate_inp, lw.ffn_gate_inp_shexp);
				if (rc != 0)
					return rc;
			} else {
				lw.ffn_gate_inp_shexp.clear();
			}
			lw.has_shared_expert = true;
		}
		return 0;
	}

	int load_layer_from_manifest(const ModelStore &store,
				     const LayerWeightManifest &m,
				     CpuLayerWeights &lw) const
	{
		if (m.experts_only) {
			if (!m.moe.present)
				return 0; /* a leading dense layer owns no routed experts */
			return load_moe_from_manifest(store, m.moe, lw);
		}

		lw.kind     = m.kind;
		lw.uses_mhc = m.hc_attn.valid || m.glm5_hc_attn.valid;

		int rc = 0;
		if (m.glm5_hc_attn.valid) {
			/* The norms stay: the generalized mHC collapses the streams, then the usual RMSNorm runs. */
			if ((rc = load_glm5_hc_from_manifest(store, m.glm5_hc_attn, lw.glm5_hc[0])) != 0 ||
			    (rc = load_glm5_hc_from_manifest(store, m.glm5_hc_ffn, lw.glm5_hc[1])) != 0 ||
			    (rc = load_f32_vec(store, m.attn_norm, lw.attn_norm_w)) != 0 ||
			    (rc = load_f32_vec(store, m.ffn_norm, lw.ffn_norm_w)) != 0)
				return rc;
		} else if (m.hc_attn.valid) {
			if ((rc = load_hc_from_manifest(store, m.hc_attn, lw.hc_attn)) != 0 ||
			    (rc = load_hc_from_manifest(store, m.hc_ffn, lw.hc_ffn)) != 0)
				return rc;
		} else {
			if (m.attn_norm &&
			    (rc = load_f32_vec(store, m.attn_norm, lw.attn_norm_w)) != 0)
				return rc;
			if (m.attn_norm_bias &&
			    (rc = load_f32_vec(store, m.attn_norm_bias, lw.attn_norm_b)) != 0)
				return rc;
			if (m.attn_post_norm &&
			    (rc = load_f32_vec(store, m.attn_post_norm, lw.attn_post_norm_w)) != 0)
				return rc;
			if (m.attn_post_norm_bias &&
			    (rc = load_f32_vec(store, m.attn_post_norm_bias,
			                       lw.attn_post_norm_b)) != 0)
				return rc;
			if (m.ffn_norm &&
			    (rc = load_f32_vec(store, m.ffn_norm, lw.ffn_norm_w)) != 0)
				return rc;
			if (m.ffn_norm_bias &&
			    (rc = load_f32_vec(store, m.ffn_norm_bias, lw.ffn_norm_b)) != 0)
				return rc;
			if (m.ffn_post_norm &&
			    (rc = load_f32_vec(store, m.ffn_post_norm, lw.ffn_post_norm_w)) != 0)
				return rc;
			if (m.ffn_post_norm_bias && (rc = load_f32_vec(store, m.ffn_post_norm_bias,
			                                               lw.ffn_post_norm_b)) != 0)
				return rc;
			if (m.attn_post_norm &&
			    (rc = load_f32_vec(store, m.attn_post_norm, lw.attn_post_norm_w)) != 0)
				return rc;
			if (m.ffn_post_norm &&
			    (rc = load_f32_vec(store, m.ffn_post_norm, lw.ffn_post_norm_w)) != 0)
				return rc;
		}

		if (m.ple.present) {
			const TensorView *pk = materialize_view(store, m.ple.key);
			const TensorView *pv = materialize_view(store, m.ple.value);
			if (!pk || !pv)
				return -EIO;
			lw.ple_key   = *pk;
			lw.ple_value = *pv;
			const size_t hc_dim = cfg_.residual_dim();
			if ((rc = load_ple_norm_tiled(store, m.ple.key_norm, hc_dim, lw.ple_norm_key)) != 0 ||
			    (rc = load_ple_norm_tiled(store, m.ple.hidden_norm, hc_dim, lw.ple_norm_query)) != 0 ||
			    (rc = load_ple_norm_tiled(store, m.ple.conv_norm, hc_dim, lw.ple_norm_conv)) != 0)
				return rc;
			if (m.ple.conv1d) {
				const TensorView *pcv = materialize_view(store, m.ple.conv1d);
				if (!pcv || load_conv1d_weight_f32(pcv, cfg_.ple_conv_kernel,
								   m.ple.conv_streams * cfg_.d_model,
								   lw.ple_conv1d_w) != 0)
					return -EINVAL;
			}
			lw.has_ple = true;
			lw.ple_idx = m.ple.ple_layer_idx;
		}

		if (m.kda_attn.present) {
			if ((rc = load_kda_from_manifest(store, m.kda_attn, lw)) != 0)
				return rc;
		} else if (m.mla_attn.present) {
			if ((rc = load_mla_from_manifest(store, m.mla_attn, lw)) != 0)
				return rc;
			if (m.dsa_indexer.present) {
				if (!lw.mla_q_lora)
					return -EINVAL; /* the indexer reads the normalized q_a latent */
				if ((rc = load_dsa_from_manifest(store, m.dsa_indexer, lw)) != 0)
					return rc;
			}
		} else if (m.kind == LayerKind::FullAttention) {
			const TensorView *wo = materialize_view(store, m.full_attn.output);
			if (!wo)
				return -EIO;
			lw.attn_output = *wo;
			if (m.full_attn.qkv) {
				const TensorView *wqkv = materialize_view(store, m.full_attn.qkv);
				if (!wqkv)
					return -EIO;
				lw.has_fused_qkv = true;
				lw.attn_qkv_full = *wqkv;
				if (m.full_attn.qkv_bias &&
				    (rc = load_f32_vec(store, m.full_attn.qkv_bias,
				                       lw.attn_qkv_bias)) != 0)
					return rc;
			} else {
				const TensorView *wq = materialize_view(store, m.full_attn.q);
				if (!wq)
					return -EIO;
				lw.has_output_gate = m.full_attn.has_output_gate;
				lw.attn_q = *wq;
				if (m.full_attn.k) {
					const TensorView *wk =
						materialize_view(store, m.full_attn.k);
					if (!wk)
						return -EIO;
					lw.attn_k = *wk;
				}
				if (m.full_attn.v) {
					const TensorView *wv =
						materialize_view(store, m.full_attn.v);
					if (!wv)
						return -EIO;
					lw.attn_v = *wv;
				}
				if (m.full_attn.q_bias &&
				    (rc = load_f32_vec(store, m.full_attn.q_bias,
				                       lw.attn_q_bias)) != 0)
					return rc;
				if (m.full_attn.k_bias &&
				    (rc = load_f32_vec(store, m.full_attn.k_bias,
				                       lw.attn_k_bias)) != 0)
					return rc;
				if (m.full_attn.v_bias &&
				    (rc = load_f32_vec(store, m.full_attn.v_bias,
				                       lw.attn_v_bias)) != 0)
					return rc;
			}
			if (m.full_attn.output_bias && (rc = load_f32_vec(store, m.full_attn.output_bias, lw.attn_output_bias)) != 0)
				return rc;
			if (m.full_attn.q_norm && (rc = load_f32_vec(store, m.full_attn.q_norm, lw.attn_q_norm_w)) != 0)
				return rc;
			if (m.full_attn.k_norm && (rc = load_f32_vec(store, m.full_attn.k_norm, lw.attn_k_norm_w)) != 0)
				return rc;
			if (m.full_attn.sinks &&
			    (rc = load_f32_vec(store, m.full_attn.sinks, lw.attn_sinks)) != 0)
				return rc;

			if (m.full_attn.qsa.present) {
				if (m.full_attn.qsa.fused_qk) {
					const TensorView *iqk = materialize_view(store, m.full_attn.qsa.idx_qk);
					if (!iqk)
						return -EIO;
					const uint64_t idx_q_out = static_cast<uint64_t>(cfg_.indexer_n_heads) *
								   cfg_.indexer_head_dim;
					lw.indexer_q_proj = slice_matrix_rows(*iqk, 0u, idx_q_out);
					lw.indexer_k_proj = slice_matrix_rows(*iqk, idx_q_out, cfg_.indexer_head_dim);
					if (lw.indexer_q_proj.ndims == 0u ||
					    lw.indexer_k_proj.ndims == 0u) {
						if (iqk->ndims < 2u ||
						    iqk->dims[1] !=
						            idx_q_out + cfg_.indexer_head_dim)
							return -EINVAL;
						lw.indexer_q_proj = TensorView{};
						lw.indexer_k_proj = TensorView{};
						lw.indexer_qk_proj = *iqk;
						lw.has_fused_idx_qk = true;
					}
				} else {
					const TensorView *iq = materialize_view(store, m.full_attn.qsa.idx_q);
					const TensorView *ik = materialize_view(store, m.full_attn.qsa.idx_k);
					if (!iq || !ik)
						return -EIO;
					lw.indexer_q_proj = *iq;
					lw.indexer_k_proj = *ik;
				}
				if (m.full_attn.qsa.idx_q_norm) {
					if ((rc = load_f32_vec(store, m.full_attn.qsa.idx_q_norm, lw.indexer_q_norm)) != 0)
						return rc;
				} else {
					lw.indexer_q_norm.assign(cfg_.indexer_head_dim, 1.0f);
				}
				if (m.full_attn.qsa.idx_k_norm) {
					if ((rc = load_f32_vec(store, m.full_attn.qsa.idx_k_norm, lw.indexer_k_norm)) != 0)
						return rc;
				} else {
					lw.indexer_k_norm.assign(cfg_.indexer_head_dim, 1.0f);
				}
				lw.has_qsa   = true;
				lw.qsa_kpool = m.full_attn.qsa.kpool;
			}
		} else if (m.mamba2.present) {
			const TensorView *sin = materialize_view(store, m.mamba2.in_proj);
			const TensorView *sout = materialize_view(store, m.mamba2.out);
			const TensorView *conv = materialize_view(store, m.mamba2.conv1d);
			if (!sin || !sout || !conv)
				return -EIO;
			lw.ssm_in = *sin;
			lw.ssm_out = *sout;
			if ((rc = load_f32_vec(store, m.mamba2.dt_bias, lw.ssm_dt_bias)) != 0 ||
			    (rc = load_f32_vec(store, m.mamba2.ssm_a, lw.ssm_a)) != 0 ||
			    (rc = load_f32_vec(store, m.mamba2.ssm_d, lw.ssm_d)) != 0 ||
			    (rc = load_f32_vec(store, m.mamba2.norm, lw.ssm_norm_w)) != 0 ||
			    load_conv1d_weight_f32(conv, cfg_.ssm_conv_kernel, cfg_.ssm_qkv_dim,
			                           lw.ssm_conv1d_w) != 0)
				return -EINVAL;
			if (m.mamba2.in_proj_bias &&
			    (rc = load_f32_vec(store, m.mamba2.in_proj_bias, lw.ssm_in_bias)) != 0)
				return rc;
			if (m.mamba2.conv1d_bias && (rc = load_f32_vec(store, m.mamba2.conv1d_bias,
			                                               lw.ssm_conv1d_bias)) != 0)
				return rc;
			if (m.mamba2.out_bias &&
			    (rc = load_f32_vec(store, m.mamba2.out_bias, lw.ssm_out_bias)) != 0)
				return rc;
		} else if (m.shortconv.present) {
			const TensorView *scin = materialize_view(store, m.shortconv.in_proj);
			const TensorView *scout = materialize_view(store, m.shortconv.out);
			const TensorView *conv = materialize_view(store, m.shortconv.conv);
			if (!scin || !scout || !conv)
				return -EIO;
			lw.shortconv_in = *scin;
			lw.shortconv_out = *scout;
			if (load_conv1d_weight_f32(conv, cfg_.shortconv_l_cache, cfg_.d_model,
			                           lw.shortconv_conv_w) != 0)
				return -EINVAL;
			if (m.shortconv.in_proj_bias &&
			    (rc = load_f32_vec(store, m.shortconv.in_proj_bias,
			                       lw.shortconv_in_bias)) != 0)
				return rc;
			if (m.shortconv.conv_bias &&
			    (rc = load_f32_vec(store, m.shortconv.conv_bias,
			                       lw.shortconv_conv_bias)) != 0)
				return rc;
			if (m.shortconv.out_bias && (rc = load_f32_vec(store, m.shortconv.out_bias,
			                                               lw.shortconv_out_bias)) != 0)
				return rc;
		} else if (m.kind == LayerKind::LinearAttention) {
			if (m.linear_attn.fused_qkvz) {
				const TensorView *qkvz = materialize_view(store, m.linear_attn.qkvz);
				if (!qkvz)
					return -EIO;
				lw.attn_qkv  = slice_matrix_rows(*qkvz, 0u, cfg_.ssm_qkv_dim);
				lw.attn_gate = slice_matrix_rows(*qkvz, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim);
				if (lw.attn_qkv.ndims == 0u || lw.attn_gate.ndims == 0u) {
					if (qkvz->ndims < 2u ||
					    qkvz->dims[1] !=
					            static_cast<uint64_t>(cfg_.ssm_qkv_dim) +
					                    cfg_.ssm_inner_dim)
						return -EINVAL;
					lw.attn_qkv = TensorView{};
					lw.attn_gate = TensorView{};
					lw.attn_qkvz = *qkvz;
					lw.has_fused_qkvz = true;
				}
			} else {
				const TensorView *qkv  = materialize_view(store, m.linear_attn.qkv);
				const TensorView *gate = materialize_view(store, m.linear_attn.gate);
				if (!qkv || !gate)
					return -EIO;
				lw.attn_qkv  = *qkv;
				lw.attn_gate = *gate;
			}

			if (m.linear_attn.fused_ba) {
				const TensorView *ba = materialize_view(store, m.linear_attn.ba);
				if (!ba)
					return -EIO;
				lw.ssm_beta  = slice_matrix_rows(*ba, 0u, cfg_.ssm_val_heads);
				lw.ssm_alpha = slice_matrix_rows(*ba, cfg_.ssm_val_heads, cfg_.ssm_val_heads);
				if (lw.ssm_beta.ndims == 0u || lw.ssm_alpha.ndims == 0u) {
					if (ba->ndims < 2u ||
					    ba->dims[1] != 2ull * static_cast<uint64_t>(
									  cfg_.ssm_val_heads))
						return -EINVAL;
					lw.ssm_beta = TensorView{};
					lw.ssm_alpha = TensorView{};
					lw.ssm_ba = *ba;
					lw.has_fused_ba = true;
				}
			} else {
				const TensorView *alpha = materialize_view(store, m.linear_attn.alpha);
				const TensorView *beta  = materialize_view(store, m.linear_attn.beta);
				if (!alpha || !beta)
					return -EIO;
				lw.ssm_alpha = *alpha;
				lw.ssm_beta  = *beta;
			}

			const TensorView *sout = materialize_view(store, m.linear_attn.out);
			const TensorView *conv = materialize_view(store, m.linear_attn.conv1d);
			if (!sout || !conv)
				return -EIO;
			lw.ssm_out = *sout;

			if ((rc = load_f32_vec(store, m.linear_attn.dt_bias, lw.ssm_dt_bias)) != 0 ||
			    (rc = load_f32_vec(store, m.linear_attn.ssm_a, lw.ssm_a)) != 0 ||
			    (rc = load_f32_vec(store, m.linear_attn.norm, lw.ssm_norm_w)) != 0 ||
			    load_conv1d_weight_f32(conv, cfg_.ssm_conv_kernel, cfg_.ssm_qkv_dim,
						   lw.ssm_conv1d_w) != 0)
				return -EINVAL;
		} else if (!layer_kind_is_ffn_only(m.kind)) {
			return -EINVAL;
		}

		lw.is_moe = false;
		if (m.moe.present) {
			if ((rc = load_moe_from_manifest(store, m.moe, lw)) != 0)
				return rc;
		}

		if (m.dense_ffn.down != nullptr) {
			const TensorView *fd = materialize_view(store, m.dense_ffn.down);
			if (!fd)
				return -EIO;
			lw.ffn_down = *fd;
			if (m.dense_ffn.gate_up) {
				const TensorView *fgu =
					materialize_view(store, m.dense_ffn.gate_up);
				if (!fgu)
					return -EIO;
				lw.has_fused_gate_up = true;
				lw.has_gate = true;
				lw.ffn_gate_up = *fgu;
				if (m.dense_ffn.gate_up_bias &&
				    (rc = load_f32_vec(store, m.dense_ffn.gate_up_bias,
				                       lw.ffn_gate_up_bias)) != 0)
					return rc;
			} else {
				const TensorView *fu = materialize_view(store, m.dense_ffn.up);
				if (!fu)
					return -EIO;
				lw.ffn_up = *fu;
				lw.has_gate = (m.dense_ffn.gate != nullptr);
				if (m.dense_ffn.gate) {
					const TensorView *fg =
						materialize_view(store, m.dense_ffn.gate);
					if (!fg)
						return -EIO;
					lw.ffn_gate = *fg;
				}
				if (m.dense_ffn.gate_bias &&
				    (rc = load_f32_vec(store, m.dense_ffn.gate_bias,
				                       lw.ffn_gate_bias)) != 0)
					return rc;
				if (m.dense_ffn.up_bias &&
				    (rc = load_f32_vec(store, m.dense_ffn.up_bias,
				                       lw.ffn_up_bias)) != 0)
					return rc;
			}
			if (m.dense_ffn.down_bias &&
			    (rc = load_f32_vec(store, m.dense_ffn.down_bias, lw.ffn_down_bias)) !=
			            0)
				return rc;
		}

		if (m.gemma4_ple.present) {
			const TensorView *ig = materialize_view(store, m.gemma4_ple.inp_gate);
			const TensorView *pr = materialize_view(store, m.gemma4_ple.proj);
			if (!ig || !pr)
				return -EIO;
			if ((rc = load_f32_vec(store, m.gemma4_ple.post_norm,
			                       lw.gemma4_ple_post_norm_w)) != 0)
				return rc;
			lw.gemma4_ple_inp_gate = *ig;
			lw.gemma4_ple_proj = *pr;
			lw.has_gemma4_ple = true;
		}
		if (m.altup.present) {
			const TensorView *rt = materialize_view(store, m.altup.router);
			if (!rt)
				return -EIO;
			if ((rc = load_f32_vec(store, m.altup.correct_coef,
			                       lw.altup_correct_coef)) != 0 ||
			    (rc = load_f32_vec(store, m.altup.predict_coef,
			                       lw.altup_predict_coef)) != 0 ||
			    (rc = load_f32_vec(store, m.altup.router_norm,
			                       lw.altup_router_norm_w)) != 0)
				return rc;
			if (m.altup.correct_scale &&
			    (rc = load_f32_vec(store, m.altup.correct_scale,
			                       lw.altup_correct_scale)) != 0)
				return rc;
			lw.altup_router = *rt;
			lw.has_altup = true;
		}
		if (m.laurel.present) {
			const TensorView *ll = materialize_view(store, m.laurel.linear_left);
			const TensorView *lr = materialize_view(store, m.laurel.linear_right);
			if (!ll || !lr)
				return -EIO;
			if ((rc = load_f32_vec(store, m.laurel.post_norm, lw.laurel_post_norm_w)) !=
			    0)
				return rc;
			lw.laurel_l = *ll;
			lw.laurel_r = *lr;
			lw.has_laurel = true;
		}
		if (m.layer_output_scale) {
			std::vector<float> sc;
			if ((rc = load_f32_vec(store, m.layer_output_scale, sc)) != 0 || sc.empty())
				return rc != 0 ? rc : -EINVAL;
			lw.layer_output_scale = sc[0];
		}
		return 0;
	}

	int load_mtp_from_manifest(const ModelStore &store, const MtpWeightManifest &m)
	{
		int rc = 0;
		if (m.enorm) {
			if ((rc = load_f32_vec(store, m.enorm, mtp_enorm_w_)) != 0)
				return rc;
		} else {
			mtp_enorm_w_.assign(m.enorm_dim, 1.0f);
		}
		if (m.hnorm) {
			if ((rc = load_f32_vec(store, m.hnorm, mtp_hnorm_w_)) != 0)
				return rc;
		} else {
			mtp_hnorm_w_.assign(m.hnorm_dim, 1.0f);
		}
		if (m.shared_head_norm) {
			if ((rc = load_f32_vec(store, m.shared_head_norm, mtp_shared_head_norm_w_)) != 0)
				return rc;
		}
		if (m.hc_head.valid) {
			if ((rc = load_hc_from_manifest(store, m.hc_head, mtp_hc_head_)) != 0)
				return rc;
			mtp_has_hc_head_ = true;
		}
		if ((rc = load_layer_from_manifest(store, m.layer, mtp_layer_)) != 0)
			return rc;
		const TensorView *eh = materialize_view(store, m.eh_proj);
		if (!eh)
			return -EIO;
		mtp_eh_proj_ = *eh;
		return 0;
	}

	void alloc_layer_state(const CpuLayerWeights &lw,
			       CpuLayerState &st,
			       uint32_t max_seq,
			       bool alloc_snapshots,
			       bool alloc_contiguous_kv,
			       RecurrentStateFormat live_state_fmt = RecurrentStateFormat::Fp32) const
	{
		if (layer_kind_has_kv(lw.kind)) {
			if (alloc_contiguous_kv) {
				const size_t row_stride = lw.is_mla
								  ? static_cast<size_t>(cfg_.mla.kv_row_elems())
								  : static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
				const size_t kv_elems = static_cast<size_t>(max_seq) * row_stride;
				st.k_cache.assign(kv_elems, 0u);
				if (lw.is_mla)
					st.v_cache.clear(); /* latent cache: no V */
				else
					st.v_cache.assign(kv_elems, 0u);
			} else {
				st.k_cache.clear();
				st.v_cache.clear();
			}
			if (lw.has_qsa && lw.qsa_kpool > 0u) {
				st.idx_k_raw.assign(static_cast<size_t>(max_seq) * cfg_.indexer_head_dim, 0.0f);
				const size_t max_blocks = static_cast<size_t>(max_seq / lw.qsa_kpool) + 1u;
				st.idx_k_pool.assign(max_blocks * cfg_.indexer_head_dim, 0.0f);
			}
			if (lw.kind == LayerKind::DsaMla) {
				const DsaIndexerParams &dp = cfg_.glm5.dsa;
				st.dsa_idx.assign(static_cast<size_t>(max_seq) * 2u * dp.head_dim, 0.0f);
				st.dsa_pool.assign((static_cast<size_t>(max_seq / dp.kpool) + 1u) * dp.head_dim, 0.0f);
				st.dsa_pooled = 0u;
			}
		} else if (layer_kind_is_recurrent(lw.kind)) {
			size_t conv_elems = 0u;
			size_t s_elems = 0u;
			if (lw.kind == LayerKind::KdaLinearAttention) {
				conv_elems = cfg_.glm5.kda.conv_state_elems();
				s_elems = cfg_.glm5.kda.delta_state_elems();
			} else if (lw.kind == LayerKind::ShortConv) {
				const size_t sc_hist =
					(cfg_.shortconv_l_cache > 1u)
						? static_cast<size_t>(cfg_.shortconv_l_cache - 1u)
						: 0u;
				conv_elems = static_cast<size_t>(cfg_.d_model) * sc_hist;
				s_elems = 0u;
			} else {
				/* LinearAttention & Mamba2 */
				const size_t conv_hist =
					(cfg_.ssm_conv_kernel > 1u)
						? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
						: 0u;
				conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
				s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
				          cfg_.ssm_key_dim * cfg_.ssm_val_dim;
			}
			const size_t s_bytes = recurrent_state_bytes(live_state_fmt, s_elems);
			st.conv_state.assign(conv_elems, 0.0f);
			st.delta_s.assign(s_bytes, 0u);
			if (alloc_snapshots) {
				st.snap_conv_state.assign(conv_elems, 0.0f);
				st.snap_delta_s.assign(s_bytes, 0u);
			} else {
				st.snap_conv_state.clear();
				st.snap_delta_s.clear();
			}
		} else {
			/* MlpOnly / MoeOnly: stateless */
			st.conv_state.clear();
			st.delta_s.clear();
			st.snap_conv_state.clear();
			st.snap_delta_s.clear();
		}

		if (lw.has_ple) {
			const size_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
			const size_t ple_hist = (cfg_.ple_conv_kernel > 1u)
						? static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil
						: 0u;
			const size_t ple_elems = static_cast<size_t>(cfg_.residual_dim()) * ple_hist;
			st.ple_conv_state.assign(ple_elems, 0.0f);
			if (alloc_snapshots)
				st.snap_ple_conv_state.assign(ple_elems, 0.0f);
			else
				st.snap_ple_conv_state.clear();
		}
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}

	static void reset_layer_state(CpuLayerState &st)
	{
		std::fill(st.k_cache.begin(), st.k_cache.end(), uint16_t{0});
		std::fill(st.v_cache.begin(), st.v_cache.end(), uint16_t{0});
		std::fill(st.idx_k_raw.begin(), st.idx_k_raw.end(), 0.0f);
		std::fill(st.idx_k_pool.begin(), st.idx_k_pool.end(), 0.0f);
		std::fill(st.dsa_idx.begin(), st.dsa_idx.end(), 0.0f);
		std::fill(st.dsa_pool.begin(), st.dsa_pool.end(), 0.0f);
		st.dsa_pooled = 0u;
		std::fill(st.conv_state.begin(), st.conv_state.end(), 0.0f);
		std::fill(st.delta_s.begin(), st.delta_s.end(), uint8_t{0});
		std::fill(st.snap_conv_state.begin(), st.snap_conv_state.end(), 0.0f);
		std::fill(st.snap_delta_s.begin(), st.snap_delta_s.end(), uint8_t{0});
		std::fill(st.ple_conv_state.begin(), st.ple_conv_state.end(), 0.0f);
		std::fill(st.snap_ple_conv_state.begin(), st.snap_ple_conv_state.end(), 0.0f);
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}

	/* ------------------------------------------------------------------ */
	/* mHC forward math                                                   */
	/* ------------------------------------------------------------------ */

	/* Floats of the per-token record a layer's pre-mix hands its residual update. */
	uint32_t hc_inject_width() const
	{
		return cfg_.mhc_variant == MhcVariant::Glm5Next ? glm5_mhc_inject_width(cfg_.hc_mult) : cfg_.hc_mult;
	}

	/*
	 * Mix the hc streams of n_tokens tokens down to the branch input x_norm [n][d_model] and the injection
	 * records the matching layer_post needs. ffn_site picks the layer's FFN-side parameters.
	 */
	void layer_pre(const CpuLayerWeights &lw,
		       bool ffn_site,
		       const float *hidden,
		       uint32_t n_tokens,
		       float *x_norm,
		       float *inject,
		       float *read_shares_out = nullptr) const
	{
		if (cfg_.mhc_variant != MhcVariant::Glm5Next) {
			run_hc_mix(hidden, ffn_site ? lw.hc_ffn : lw.hc_attn, n_tokens, x_norm, inject,
				   read_shares_out);
			return;
		}
		/* GLM-5.3: Sinkhorn mix of the flat streams, collapse by the pre gates, then the layer's RMSNorm. */
		const CpuGlm5Hc          &hc     = lw.glm5_hc[ffn_site ? 1 : 0];
		const std::vector<float> &norm_w = ffn_site ? lw.ffn_norm_w : lw.attn_norm_w;
		const uint32_t H = cfg_.hc_mult, D = cfg_.d_model, W = glm5_mhc_inject_width(H);
		Glm5MhcParams p;
		p.hc             = H;
		p.dim            = D;
		p.sinkhorn_iters = cfg_.glm5.sinkhorn_iters;
		p.eps            = cfg_.glm5.hc_eps;
		p.rms_eps        = cfg_.rms_eps;
		std::vector<float> pre(H), collapsed(D);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *x   = hidden + static_cast<size_t>(t) * H * D;
			float       *rec = inject + static_cast<size_t>(t) * W;
			glm5_mhc_mix_cpu(x, hc.fn.data(), hc.base.data(), hc.scale, p, pre.data(), rec, rec + H);
			if (read_shares_out) {
				float sum = 0.0f;
				for (uint32_t c = 0u; c < H; c++)
					sum += std::max(0.0f, pre[c]);
				float *rd = read_shares_out + static_cast<size_t>(t) * H;
				if (sum > 0.0f) {
					for (uint32_t c = 0u; c < H; c++)
						rd[c] = std::max(0.0f, pre[c]) / sum;
				} else {
					for (uint32_t c = 0u; c < H; c++)
						rd[c] = 1.0f / static_cast<float>(H);
				}
			}
			glm5_mhc_collapse_cpu(x, pre.data(), H, D, collapsed.data());
			rmsnorm_vec(collapsed.data(), norm_w.data(), x_norm + static_cast<size_t>(t) * D, D, cfg_.rms_eps);
		}
	}

	/* Fold the branch output back into the hc streams of n_tokens tokens (in place). */
	void layer_post(float *hidden, const float *branch, const float *inject, uint32_t n_tokens) const
	{
		if (cfg_.mhc_variant != MhcVariant::Glm5Next) {
			run_hc_combine(hidden, branch, inject, n_tokens);
			return;
		}
		const uint32_t H = cfg_.hc_mult, D = cfg_.d_model, W = glm5_mhc_inject_width(H);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			float       *x   = hidden + static_cast<size_t>(t) * H * D;
			const float *rec = inject + static_cast<size_t>(t) * W;
			glm5_mhc_expand_cpu(x, branch + static_cast<size_t>(t) * D, rec, rec + H, H, D, x);
		}
	}

	/* GLM-5.3 output head: the mean of the hc streams, RMS-normalized (h is [n_tokens][hc * d_model]). */
	int glm5_head_norm(const float *h, uint32_t n_tokens, const std::vector<float> &norm_w, float *out) const
	{
		const uint32_t d = cfg_.d_model, hc = cfg_.hc_mult;
		if (norm_w.size() != d)
			return -EINVAL;
		std::vector<float> mean(d);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *src = h + static_cast<size_t>(t) * hc * d;
			for (uint32_t i = 0u; i < d; i++) {
				float s = 0.0f;
				for (uint32_t c = 0u; c < hc; c++)
					s += src[static_cast<size_t>(c) * d + i];
				mean[i] = s / static_cast<float>(hc);
			}
			rmsnorm_vec(mean.data(), norm_w.data(), out + static_cast<size_t>(t) * d, d, cfg_.rms_eps);
		}
		return 0;
	}

	void run_hc_mix(const float *hidden,
			const CpuHcBlock &hc,
			uint32_t n_tokens,
			float *mixed_out,
			float *inject_out,
			float *read_shares_out = nullptr) const
	{
		const uint32_t d      = cfg_.d_model;
		const uint32_t mult   = cfg_.hc_mult;
		const uint32_t hc_dim = cfg_.residual_dim();
		const uint32_t rank   = cfg_.hc_low_rank;
		const float inv_hc    = 1.0f / static_cast<float>(mult);

		/* Per-stream RMSNorm */
		std::vector<float> xn(static_cast<size_t>(n_tokens) * hc_dim);
		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t c = 0; c < mult; c++) {
				const size_t off = (static_cast<size_t>(t) * mult + c) * d;
				rmsnorm_vec(hidden + off, hc.norm_w.data() + static_cast<size_t>(c) * d,
					    xn.data() + off, d, cfg_.rms_eps);
			}
		}

		/* lo = silu((w_down @ xn) / hc) */
		std::vector<float> lo(static_cast<size_t>(n_tokens) * rank);
		matmul(xn.data(), n_tokens, hc.down, nullptr, lo.data());
		for (float &v : lo)
			v = silu_f32(v * inv_hc);

		/* gate = w_up @ lo */
		std::vector<float> gate(static_cast<size_t>(n_tokens) * hc_dim);
		matmul(lo.data(), n_tokens, hc.up, nullptr, gate.data());

		/* mixed[t, d] = (1 / hc) * sum_c(xn[t, c, d] * sigmoid(gate[t, c, d])) */
		for (uint32_t t = 0; t < n_tokens; t++) {
			float *dst = mixed_out + static_cast<size_t>(t) * d;
			std::memset(dst, 0, d * sizeof(float));
			float read_sum = 0.0f;
			for (uint32_t c = 0; c < mult; c++) {
				const size_t off = (static_cast<size_t>(t) * mult + c) * d;
				const float *xc = xn.data() + off;
				const float *gc = gate.data() + off;
				float g_sum = 0.0f;
				for (uint32_t i = 0; i < d; i++) {
					const float s = sigmoid_f32(gc[i]);
					dst[i] += xc[i] * s;
					g_sum += s;
				}
				if (read_shares_out) {
					const float gm = g_sum / static_cast<float>(d);
					read_shares_out[static_cast<size_t>(t) * mult + c] = gm;
					read_sum += gm;
				}
			}
			if (read_shares_out) {
				float *rd = read_shares_out + static_cast<size_t>(t) * mult;
				if (read_sum > 0.0f) {
					for (uint32_t c = 0; c < mult; c++)
						rd[c] /= read_sum;
				} else {
					for (uint32_t c = 0; c < mult; c++)
						rd[c] = inv_hc;
				}
			}
			for (uint32_t i = 0; i < d; i++)
				dst[i] *= inv_hc;
		}
		/* inject = (w_inject @ xn) / hc */
		if (inject_out && hc.has_inject) {
			matmul(xn.data(), n_tokens, hc.inject, nullptr, inject_out);
			const size_t n_inj = static_cast<size_t>(n_tokens) * mult;
			for (size_t i = 0; i < n_inj; i++)
				inject_out[i] *= inv_hc;
		}
	}

	void run_hc_combine(float *hidden,
			    const float *block_out,
			    const float *inject,
			    uint32_t n_tokens) const
	{
		const uint32_t d    = cfg_.d_model;
		const uint32_t mult = cfg_.hc_mult;
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *bo = block_out + static_cast<size_t>(t) * d;
			for (uint32_t c = 0; c < mult; c++) {
				const float g = 2.0f * sigmoid_f32(inject[static_cast<size_t>(t) * mult + c]);
				float *dst = hidden + (static_cast<size_t>(t) * mult + c) * d;
				for (uint32_t i = 0; i < d; i++)
					dst[i] += g * bo[i];
			}
		}
	}

	/* ------------------------------------------------------------------ */
	/* PLE (Per-Layer N-Gram Hash Embeddings) forward math                */
	/* ------------------------------------------------------------------ */

	int run_ple(const CpuLayerWeights &lw,
		    CpuLayerState &st,
		    const std::vector<int32_t> &tok_hist,
		    float *hidden,
		    uint32_t pos,
		    uint32_t n_tokens,
		    bool record_history) const
	{
		if (!has_ple_embd_ || pos > tok_hist.size() ||
		    n_tokens > tok_hist.size() - pos)
			return -EINVAL;

		const uint32_t d       = cfg_.d_model;
		const uint32_t mult    = cfg_.hc_mult;
		const uint32_t hc_dim  = cfg_.residual_dim();
		const uint32_t ngram   = cfg_.ple_ngram_size;
		const uint32_t n_heads = cfg_.ple_n_heads;
		const uint32_t hdim    = cfg_.ple_head_dim;
		const uint32_t ple_in  = n_heads * hdim;
		const uint32_t kern    = cfg_.ple_conv_kernel;
		const uint32_t dil     = std::max<uint32_t>(1u, ngram);
		const uint32_t hist_len = (kern > 1u) ? ((kern - 1u) * dil) : 0u;

		std::vector<float> ple_emb(static_cast<size_t>(n_tokens) * ple_in, 0.0f);
		int rc = gather_ple_ngram_embeddings_table(cfg_, tok_hist, pos, n_tokens,
							   lw.ple_idx,
							   ple_table_,
							   ple_scale_,
							   ple_emb.data());
		if (rc != 0)
			return rc;

		std::vector<float> key(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> val(static_cast<size_t>(n_tokens) * d);
		matmul(ple_emb.data(), n_tokens, lw.ple_key, nullptr, key.data());
		matmul(ple_emb.data(), n_tokens, lw.ple_value, nullptr, val.data());

		std::vector<float> key_n(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> qry_n(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> gated(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> normed(static_cast<size_t>(n_tokens) * hc_dim);
		const float inv_sqrt_d = 1.0f / std::sqrtf(static_cast<float>(d));

		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *vt = val.data() + static_cast<size_t>(t) * d;
			for (uint32_t c = 0; c < mult; c++) {
				const size_t off = (static_cast<size_t>(t) * mult + c) * d;
				const float *wnk = lw.ple_norm_key.data() + static_cast<size_t>(c) * d;
				const float *wnq = lw.ple_norm_query.data() + static_cast<size_t>(c) * d;
				const float *wnc = lw.ple_norm_conv.data() + static_cast<size_t>(c) * d;

				rmsnorm_vec(key.data() + off, wnk, key_n.data() + off, d, cfg_.rms_eps);
				rmsnorm_vec(hidden + off, wnq, qry_n.data() + off, d, cfg_.rms_eps);

				float dot = 0.0f;
				for (uint32_t i = 0u; i < d; i++)
					dot += key_n[off + i] * qry_n[off + i];
				const float s = dot * inv_sqrt_d;
				const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
				const float g = sigmoid_f32(sgn * std::sqrtf(std::max(std::fabs(s), 1e-6f)));

				for (uint32_t i = 0u; i < d; i++)
					gated[off + i] = vt[i] * g;

				rmsnorm_vec(gated.data() + off, wnc, normed.data() + off, d, cfg_.rms_eps);
			}
		}

		/* Dilated causal depthwise conv1d + rolling state update + SiLU */
		std::vector<float> conv_out(static_cast<size_t>(n_tokens) * hc_dim);
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *nt = normed.data() + static_cast<size_t>(t) * hc_dim;
			float *ct = conv_out.data() + static_cast<size_t>(t) * hc_dim;

			for (uint32_t ch = 0; ch < hc_dim; ch++) {
				const float *wc = lw.ple_conv1d_w.data() + static_cast<size_t>(ch) * kern;
				float acc = 0.0f;
				if (hist_len > 0u) {
					float *cs = st.ple_conv_state.data() + static_cast<size_t>(ch) * hist_len;
					for (uint32_t k = 0u; k + 1u < kern; k++) {
						const uint32_t tap = hist_len - (kern - 1u - k) * dil;
						acc += cs[tap] * wc[k];
					}
					acc += nt[ch] * wc[kern - 1u];
					for (uint32_t m = 0u; m + 1u < hist_len; m++)
						cs[m] = cs[m + 1u];
					cs[hist_len - 1u] = nt[ch];
				} else {
					acc = nt[ch] * wc[0];
				}
				ct[ch] = silu_f32(acc);
			}

			if (record_history) {
				const uint32_t slot = st.hist_ple_cursor;
				if (slot < st.hist_ple_conv.size())
					st.hist_ple_conv[slot] = st.ple_conv_state;
				st.hist_ple_cursor = slot + 1u;
			}
		}

		const size_t total = static_cast<size_t>(n_tokens) * hc_dim;
		for (size_t i = 0; i < total; i++)
			hidden[i] += gated[i] + conv_out[i];
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* QSA indexer block pooling helper                                   */
	/* ------------------------------------------------------------------ */

	void update_qsa_kpool(const CpuLayerWeights &lw,
			      CpuLayerState &st,
			      uint32_t pos,
			      uint32_t n_tokens) const
	{
		if (!lw.has_qsa || lw.qsa_kpool == 0u || cfg_.indexer_head_dim == 0u)
			return;
		const uint32_t kpool = lw.qsa_kpool;
		const uint32_t idx_hd = cfg_.indexer_head_dim;
		const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
						  ? cfg_.rotary_dim
						  : idx_hd;
		const float inv_kpool = 1.0f / static_cast<float>(kpool);

		const uint32_t b_start = pos / kpool;
		const uint32_t b_end   = (pos + n_tokens) / kpool;
		std::vector<float> mean_k(idx_hd);

		for (uint32_t b = b_start; b < b_end; b++) {
			std::fill(mean_k.begin(), mean_k.end(), 0.0f);
			for (uint32_t m = 0u; m < kpool; m++) {
				const float *rk = st.idx_k_raw.data() +
						  static_cast<size_t>(b * kpool + m) * idx_hd;
				for (uint32_t i = 0u; i < idx_hd; i++)
					mean_k[i] += rk[i];
			}
			for (uint32_t i = 0u; i < idx_hd; i++)
				mean_k[i] *= inv_kpool;

			float *dst = st.idx_k_pool.data() + static_cast<size_t>(b) * idx_hd;
			rmsnorm_vec(mean_k.data(), lw.indexer_k_norm.data(), dst, idx_hd, cfg_.rms_eps);
			apply_rope_vec(dst, idx_rdim, b * kpool, cfg_.rope_theta, true);
		}
	}

	/* ------------------------------------------------------------------ */
	/* MLA: DeepSeek-family latent attention over a compressed KV cache    */
	/* ------------------------------------------------------------------ */

	int load_mla_from_manifest(const ModelStore &store,
				   const MlaAttnWeightManifest &a,
				   CpuLayerWeights &lw) const
	{
		const MlaParams &p = cfg_.mla;
		const size_t heads = cfg_.n_heads;
		const size_t nope  = p.qk_nope_head_dim;
		const size_t dv    = p.v_head_dim;
		const size_t kvl   = p.kv_lora_rank;
		int rc = 0;

		lw.is_mla     = true;
		lw.mla_q_lora = a.has_q_lora;
		if (a.has_q_lora) {
			const TensorView *qa = materialize_view(store, a.q_a);
			const TensorView *qb = materialize_view(store, a.q_b);
			if (!qa || !qb)
				return -EIO;
			lw.mla_q_a = *qa;
			lw.mla_q_b = *qb;
			if ((rc = load_f32_vec(store, a.q_a_norm, lw.mla_q_a_norm_w)) != 0)
				return rc;
			if (a.q_a_bias && (rc = load_f32_vec(store, a.q_a_bias, lw.mla_q_a_bias)) != 0)
				return rc;
		} else {
			const TensorView *wq = materialize_view(store, a.q);
			if (!wq)
				return -EIO;
			lw.mla_q = *wq;
			if (a.q_bias && (rc = load_f32_vec(store, a.q_bias, lw.mla_q_bias)) != 0)
				return rc;
		}

		const TensorView *kva = materialize_view(store, a.kv_a);
		const TensorView *wo  = materialize_view(store, a.output);
		if (!kva || !wo)
			return -EIO;
		lw.mla_kv_a    = *kva;
		lw.attn_output = *wo;
		if ((rc = load_f32_vec(store, a.kv_a_norm, lw.mla_kv_a_norm_w)) != 0)
			return rc;
		if (a.kv_a_bias && (rc = load_f32_vec(store, a.kv_a_bias, lw.mla_kv_a_bias)) != 0)
			return rc;
		if (a.output_bias && (rc = load_f32_vec(store, a.output_bias, lw.attn_output_bias)) != 0)
			return rc;

		/*
		 * W_UK / W_UV are dequantized once through the format-agnostic loader, so attention
		 * runs on FP32 whatever quantization the checkpoint used for kv_b.
		 */
		lw.mla_w_uk.assign(heads * nope * kvl, 0.0f);
		lw.mla_w_uv.assign(heads * dv * kvl, 0.0f);
		std::vector<float> raw;
		if (!a.split_kv_b) {
			if ((rc = load_f32_vec(store, a.kv_b, raw)) != 0)
				return rc;
			if (raw.size() != heads * (nope + dv) * kvl)
				return -EINVAL;
			for (size_t h = 0u; h < heads; h++) {
				const float *src = raw.data() + h * (nope + dv) * kvl;
				std::memcpy(lw.mla_w_uk.data() + h * nope * kvl, src, nope * kvl * sizeof(float));
				std::memcpy(lw.mla_w_uv.data() + h * dv * kvl, src + nope * kvl, dv * kvl * sizeof(float));
			}
		} else {
			/* attn_k_b is [H][kv_lora][nope] (the transpose of W_UK); attn_v_b is [H][v][kv_lora] (W_UV). */
			if ((rc = load_f32_vec(store, a.k_b, raw)) != 0)
				return rc;
			if (raw.size() != heads * kvl * nope)
				return -EINVAL;
			for (size_t h = 0u; h < heads; h++)
				for (size_t j = 0u; j < kvl; j++)
					for (size_t i = 0u; i < nope; i++)
						lw.mla_w_uk[(h * nope + i) * kvl + j] = raw[(h * kvl + j) * nope + i];
			if ((rc = load_f32_vec(store, a.v_b, lw.mla_w_uv)) != 0)
				return rc;
			if (lw.mla_w_uv.size() != heads * dv * kvl)
				return -EINVAL;
		}
		return 0;
	}

	/*
	 * Per-token MLA projections: the RoPE-rotated queries [n][n_heads * qk_head_dim] and the
	 * finished compressed cache rows [n][kv_row_elems] = [c_kv | RoPE(k_pe)].
	 */
	void mla_project(const CpuLayerWeights &lw,
			 const float *x_norm,
			 uint32_t pos,
			 uint32_t n_tokens,
			 std::vector<float> &q,
			 std::vector<float> &rows,
			 std::vector<float> *q_latent = nullptr) const
	{
		const MlaParams &p = cfg_.mla;
		const uint32_t   H   = cfg_.n_heads;
		const uint32_t   dq  = p.qk_head_dim();
		const uint32_t   row = p.kv_row_elems();

		q.resize(static_cast<size_t>(n_tokens) * H * dq);
		if (lw.mla_q_lora) {
			const uint32_t r = p.q_lora_rank;
			std::vector<float> ca(static_cast<size_t>(n_tokens) * r);
			std::vector<float> can(static_cast<size_t>(n_tokens) * r);
			matmul(x_norm, n_tokens, lw.mla_q_a, &lw.mla_q_a_bias, ca.data());
			for (uint32_t t = 0u; t < n_tokens; t++)
				mla_rmsnorm(ca.data() + static_cast<size_t>(t) * r, lw.mla_q_a_norm_w.data(),
					    can.data() + static_cast<size_t>(t) * r, r, cfg_.rms_eps);
			matmul(can.data(), n_tokens, lw.mla_q_b, nullptr, q.data());
			if (q_latent)
				*q_latent = std::move(can);
		} else {
			matmul(x_norm, n_tokens, lw.mla_q, &lw.mla_q_bias, q.data());
		}

		std::vector<float> kv_raw(static_cast<size_t>(n_tokens) * row);
		matmul(x_norm, n_tokens, lw.mla_kv_a, &lw.mla_kv_a_bias, kv_raw.data());

		rows.resize(static_cast<size_t>(n_tokens) * row);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			mla_rope_q(p, H, pos + t, mla_inv_freq_.data(), q.data() + static_cast<size_t>(t) * H * dq);
			mla_make_latent_row(p, kv_raw.data() + static_cast<size_t>(t) * row, lw.mla_kv_a_norm_w.data(),
					    cfg_.rms_eps, pos + t, mla_inv_freq_.data(),
					    rows.data() + static_cast<size_t>(t) * row);
		}
	}

	/*
	 * Causal attention of n_tokens queries over latent rows [0, pos + n_tokens): the decompressed
	 * formulation for prefill-sized calls, the absorbed one for decode. Both are the same function.
	 */
	void mla_attend(const CpuLayerWeights &lw,
			const std::vector<float> &q,
			const std::vector<float> &latent,
			uint32_t pos,
			uint32_t n_tokens,
			std::vector<float> &attn_out) const
	{
		attn_out.assign(static_cast<size_t>(n_tokens) * cfg_.n_heads * cfg_.mla.v_head_dim, 0.0f);
		if (n_tokens >= kMlaDecompressMinTokens) {
			mla_attention_decompressed_ref(cfg_.mla, cfg_.n_heads, q.data(), latent.data(),
						       lw.mla_w_uk.data(), lw.mla_w_uv.data(), pos, n_tokens,
						       attn_out.data());
		} else {
			mla_attention_absorbed_ref(cfg_.mla, cfg_.n_heads, q.data(), latent.data(),
						   lw.mla_w_uk.data(), lw.mla_w_uv.data(), pos, n_tokens,
						   attn_out.data());
		}
	}

	/*
	 * Quantize the new latent rows into the slot's paged pool (one K row per token, in the configured KV
	 * cache type) and gather the rows [0, pos + n_tokens) back as FP32.
	 */
	int mla_paged_store_gather(size_t layer_idx,
				   uint32_t slot_id,
				   const std::vector<float> &rows,
				   uint32_t pos,
				   uint32_t n_tokens,
				   std::vector<float> &latent)
	{
		if (!state_coord_.has_paged_kv() || layer_idx >= paged_kv_layers_.size())
			return -EINVAL;
		auto       &pk      = paged_kv_layers_[layer_idx];
		const auto &kv_pool = state_coord_.kv_pool();
		const auto  kv_tk   = state_coord_.kv_type_k();
		const size_t k_rb   = state_coord_.k_row_bytes();
		const uint32_t row  = cfg_.mla.kv_row_elems();

		for (uint32_t t = 0u; t < n_tokens; t++) {
			const uint32_t cur_pos = pos + t;
			const uint32_t blk     = cur_pos >> kKvBlockShift;
			if (!kv_pool.is_block_writable(slot_id, blk))
				return -EINVAL;
			const uint32_t phys_blk = kv_pool.lookup_block(slot_id, blk);
			if (phys_blk == kInvalidKvBlock)
				return -EINVAL;
			const uint64_t k_off = kv_pool_row_offset(phys_blk, 0u, cur_pos & (kKvBlockSize - 1u), 1u, k_rb);
			quantize_kv_row(kv_tk, rows.data() + static_cast<size_t>(t) * row,
					pk.k_pool.data() + k_off, row);
		}

		const uint32_t total = pos + n_tokens;
		latent.assign(static_cast<size_t>(total) * row, 0.0f);
		for (uint32_t s = 0u; s < total; s++) {
			const uint32_t phys_blk = kv_pool.lookup_block(slot_id, s >> kKvBlockShift);
			if (phys_blk == kInvalidKvBlock)
				return -EINVAL;
			const uint64_t k_off = kv_pool_row_offset(phys_blk, 0u, s & (kKvBlockSize - 1u), 1u, k_rb);
			dequantize_kv_row(kv_tk, pk.k_pool.data() + k_off, latent.data() + static_cast<size_t>(s) * row, row);
		}
		return 0;
	}

	/* The same for the contiguous FP16 latent cache of the slot-0-only MTP block. */
	int mla_contiguous_store_gather(CpuLayerState &st,
					const std::vector<float> &rows,
					uint32_t pos,
					uint32_t n_tokens,
					std::vector<float> &latent) const
	{
		const uint32_t row   = cfg_.mla.kv_row_elems();
		const size_t   total = static_cast<size_t>(pos) + n_tokens;
		if (st.k_cache.size() < total * row)
			return -EINVAL;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			uint16_t *dst = st.k_cache.data() + (static_cast<size_t>(pos) + t) * row;
			for (uint32_t i = 0u; i < row; i++)
				dst[i] = f32_to_f16(rows[static_cast<size_t>(t) * row + i]);
		}
		latent.resize(total * row);
		for (size_t i = 0u; i < latent.size(); i++)
			latent[i] = f16_to_f32(st.k_cache[i]);
		return 0;
	}

	/* MLA over the paged latent pool. */
	int run_mla_attention_paged(size_t layer_idx,
				    uint32_t slot_id,
				    const float *x_norm,
				    uint32_t pos,
				    uint32_t n_tokens,
				    float *out_proj)
	{
		if (!state_coord_.has_paged_kv() || layer_idx >= paged_kv_layers_.size())
			return -EINVAL;
		const auto &lw = layers_[layer_idx];

		std::vector<float> q, rows, latent;
		mla_project(lw, x_norm, pos, n_tokens, q, rows);
		int rc = mla_paged_store_gather(layer_idx, slot_id, rows, pos, n_tokens, latent);
		if (rc != 0)
			return rc;

		std::vector<float> attn_out;
		mla_attend(lw, q, latent, pos, n_tokens, attn_out);
		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* MLA over the contiguous FP16 latent cache of the slot-0-only MTP block. */
	int run_mla_attention_contiguous(const CpuLayerWeights &lw,
					 CpuLayerState &st,
					 const float *x_norm,
					 uint32_t pos,
					 uint32_t n_tokens,
					 float *out_proj) const
	{
		std::vector<float> q, rows, latent;
		mla_project(lw, x_norm, pos, n_tokens, q, rows);
		int rc = mla_contiguous_store_gather(st, rows, pos, n_tokens, latent);
		if (rc != 0)
			return rc;

		std::vector<float> attn_out;
		mla_attend(lw, q, latent, pos, n_tokens, attn_out);
		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* GLM-5.3 DeepSeek Sparse Attention (MLA over indexer-selected keys)  */
	/* ------------------------------------------------------------------ */

	/* Rotate the positional head of one indexer query / key row (a no-op for NoPE). */
	void dsa_rope(float *vec, uint32_t pos) const
	{
		const uint32_t rope = cfg_.mla.rope_dim();
		if (rope > 0u)
			mla_apply_rope(vec, rope, pos, mla_inv_freq_.data(), 1.0f, cfg_.glm5.dsa.rope_interleave);
	}

	/*
	 * Indexer + attention of n_tokens queries at positions [pos, pos + n_tokens). q is the RoPE-rotated
	 * MLA query rows, qr the normalized q_a latent the indexer queries read, latent the FP32 latent rows
	 * [0, pos + n_tokens). The indexer's per-token [key | pool gate] rows are written to st.dsa_idx; pooled
	 * keys are rebuilt lazily from them (blocks at or past pos are always re-pooled, so rewritten rows and
	 * restored state never leave a stale pool).
	 */
	int dsa_attend(const CpuLayerWeights &lw,
		       CpuLayerState &st,
		       const float *x_norm,
		       const std::vector<float> &qr,
		       const std::vector<float> &q,
		       const std::vector<float> &latent,
		       uint32_t pos,
		       uint32_t n_tokens,
		       std::vector<float> &attn_out) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		const uint32_t ih = dp.n_heads, id = dp.head_dim, kpool = dp.kpool;
		const uint32_t H  = cfg_.n_heads;
		const uint32_t dq = cfg_.mla.qk_head_dim();
		const uint32_t dv = cfg_.mla.v_head_dim;
		const size_t   idx_row = static_cast<size_t>(2u) * id;
		const size_t   total   = static_cast<size_t>(pos) + n_tokens;
		if (st.dsa_idx.size() < total * idx_row || st.dsa_pool.size() < (total / kpool) * id)
			return -EINVAL;

		/* A one-key block is its own pooled key (softmax over one element is 1): no pool gate, no position bias. */
		const bool identity_pool = kpool == 1u;
		std::vector<float> iq(static_cast<size_t>(n_tokens) * ih * id);
		std::vector<float> iw(static_cast<size_t>(n_tokens) * ih);
		std::vector<float> ik(static_cast<size_t>(n_tokens) * id);
		std::vector<float> ig(identity_pool ? 0u : static_cast<size_t>(n_tokens) * id);
		matmul(qr.data(), n_tokens, lw.dsa_wq_b, nullptr, iq.data());
		matmul(x_norm, n_tokens, lw.dsa_wk, nullptr, ik.data());
		matmul(x_norm, n_tokens, lw.dsa_wproj, nullptr, iw.data());
		if (!identity_pool)
			matmul(x_norm, n_tokens, lw.dsa_gate, nullptr, ig.data());

		const float  w_scale = 1.0f / std::sqrt(static_cast<float>(ih) * static_cast<float>(id));
		const float *k_bias  = lw.dsa_k_norm_b.empty() ? nullptr : lw.dsa_k_norm_b.data();
		std::vector<float> ln(id);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			float *ikt = ik.data() + static_cast<size_t>(t) * id;
			dsa_layernorm_cpu(ikt, lw.dsa_k_norm_w.data(), k_bias, ln.data(), id, 1e-6f);
			std::memcpy(ikt, ln.data(), static_cast<size_t>(id) * sizeof(float));
			dsa_rope(ikt, pos + t);
			for (uint32_t h = 0u; h < ih; h++)
				dsa_rope(iq.data() + (static_cast<size_t>(t) * ih + h) * id, pos + t);
			for (uint32_t h = 0u; h < ih; h++)
				iw[static_cast<size_t>(t) * ih + h] *= w_scale;
			float *dst = st.dsa_idx.data() + (static_cast<size_t>(pos) + t) * idx_row;
			std::memcpy(dst, ikt, static_cast<size_t>(id) * sizeof(float));
			if (identity_pool)
				std::memset(dst + id, 0, static_cast<size_t>(id) * sizeof(float)); /* the row keeps its [key | gate] layout */
			else
				std::memcpy(dst + id, ig.data() + static_cast<size_t>(t) * id, static_cast<size_t>(id) * sizeof(float));
		}

		std::vector<float> kb(static_cast<size_t>(kpool) * id), gb(static_cast<size_t>(kpool) * id);
		auto pool_block = [&](uint32_t b) {
			if (identity_pool) {
				std::memcpy(st.dsa_pool.data() + static_cast<size_t>(b) * id, st.dsa_idx.data() + static_cast<size_t>(b) * idx_row,
					    static_cast<size_t>(id) * sizeof(float));
				return;
			}
			for (uint32_t j = 0u; j < kpool; j++) {
				const float *r = st.dsa_idx.data() + (static_cast<size_t>(b) * kpool + j) * idx_row;
				std::memcpy(kb.data() + static_cast<size_t>(j) * id, r, static_cast<size_t>(id) * sizeof(float));
				std::memcpy(gb.data() + static_cast<size_t>(j) * id, r + id, static_cast<size_t>(id) * sizeof(float));
			}
			dsa_pool_block_cpu(kb.data(), gb.data(), lw.dsa_ape.data(), kpool, id,
					   st.dsa_pool.data() + static_cast<size_t>(b) * id);
		};

		attn_out.assign(static_cast<size_t>(n_tokens) * H * dv, 0.0f);
		std::vector<int32_t> ids(static_cast<size_t>(dp.topk) + kpool);
		st.dsa_pooled = std::min(st.dsa_pooled, pos / kpool);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const uint32_t seq = pos + t + 1u;
			for (const uint32_t need = seq / kpool; st.dsa_pooled < need; st.dsa_pooled++)
				pool_block(st.dsa_pooled);
			uint32_t cnt = 0u;
			dsa_select_topk_cpu(iq.data() + static_cast<size_t>(t) * ih * id,
					    iw.data() + static_cast<size_t>(t) * ih, st.dsa_pool.data(), seq, dp,
					    ids.data(), &cnt);
			dsa_mla_attention_ref(cfg_.mla, H, q.data() + static_cast<size_t>(t) * H * dq, latent.data(),
					      lw.mla_w_uk.data(), lw.mla_w_uv.data(), ids.data(), cnt,
					      attn_out.data() + static_cast<size_t>(t) * H * dv);
		}
		return 0;
	}

	/* DSA over the slot's paged latent pool. */
	int run_dsa_attention_paged(size_t layer_idx,
				    uint32_t slot_id,
				    const float *x_norm,
				    uint32_t pos,
				    uint32_t n_tokens,
				    float *out_proj)
	{
		if (slot_id >= slot_states_.size() || layer_idx >= slot_states_[slot_id].size())
			return -EINVAL;
		const auto &lw = layers_[layer_idx];
		auto       &st = slot_states_[slot_id][layer_idx];

		std::vector<float> q, rows, qr, latent, attn_out;
		mla_project(lw, x_norm, pos, n_tokens, q, rows, &qr);
		int rc = mla_paged_store_gather(layer_idx, slot_id, rows, pos, n_tokens, latent);
		if (rc == 0)
			rc = dsa_attend(lw, st, x_norm, qr, q, latent, pos, n_tokens, attn_out);
		if (rc != 0)
			return rc;
		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* DSA over the contiguous FP16 latent cache of the slot-0-only MTP block. */
	int run_dsa_attention_contiguous(const CpuLayerWeights &lw,
					 CpuLayerState &st,
					 const float *x_norm,
					 uint32_t pos,
					 uint32_t n_tokens,
					 float *out_proj) const
	{
		std::vector<float> q, rows, qr, latent, attn_out;
		mla_project(lw, x_norm, pos, n_tokens, q, rows, &qr);
		int rc = mla_contiguous_store_gather(st, rows, pos, n_tokens, latent);
		if (rc == 0)
			rc = dsa_attend(lw, st, x_norm, qr, q, latent, pos, n_tokens, attn_out);
		if (rc != 0)
			return rc;
		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* GLM-5.3 Kimi Delta Attention                                        */
	/* ------------------------------------------------------------------ */

	/*
	 * Prefill-sized calls run the exact chunked (WY) form over the carried state; decode-sized calls, and
	 * any call recording the zero-replay history, step token by token. Both are the same recurrence.
	 */
	int run_kda_attention(const CpuLayerWeights &lw,
			      CpuLayerState &st,
			      const float *x_norm,
			      uint32_t n_tokens,
			      float *out_proj,
			      bool record_history) const
	{
		const KdaParams &kp = cfg_.glm5.kda;
		const uint32_t W = kp.width(), H = kp.num_heads, hd = kp.head_dim, K = kp.conv_kernel;
		const size_t   hist = kp.conv_hist();
		const RecurrentStateFormat s_fmt = state_coord_.live_state_format();
		const size_t   s_elems = kp.delta_state_elems();
		if (st.conv_state.size() != kp.conv_state_elems() ||
		    st.delta_s.size() != recurrent_state_bytes(s_fmt, s_elems))
			return -EINVAL;

		std::vector<float> raw[3];
		const TensorView  *proj[3] = {&lw.attn_q, &lw.attn_k, &lw.attn_v};
		for (int s = 0; s < 3; s++) {
			raw[s].resize(static_cast<size_t>(n_tokens) * W);
			matmul(x_norm, n_tokens, *proj[s], nullptr, raw[s].data());
		}
		std::vector<float> f_low(static_cast<size_t>(n_tokens) * hd), g_low(static_cast<size_t>(n_tokens) * hd);
		std::vector<float> f_raw(static_cast<size_t>(n_tokens) * W), g_raw(static_cast<size_t>(n_tokens) * W);
		std::vector<float> b_raw(static_cast<size_t>(n_tokens) * H);
		matmul(x_norm, n_tokens, lw.kda_f_a, nullptr, f_low.data());
		matmul(f_low.data(), n_tokens, lw.kda_f_b, nullptr, f_raw.data());
		matmul(x_norm, n_tokens, lw.kda_g_a, nullptr, g_low.data());
		matmul(g_low.data(), n_tokens, lw.kda_g_b, nullptr, g_raw.data());
		matmul(x_norm, n_tokens, lw.kda_b, nullptr, b_raw.data());

		std::vector<float> g_log(static_cast<size_t>(n_tokens) * W), beta(static_cast<size_t>(n_tokens) * H);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t h = 0u; h < H; h++) {
				for (uint32_t d = 0u; d < hd; d++) {
					const size_t i = static_cast<size_t>(t) * W + static_cast<size_t>(h) * hd + d;
					g_log[i] = kda_log_decay(f_raw[i], lw.kda_dt_bias[static_cast<size_t>(h) * hd + d],
								 lw.kda_a_log[h], kp.gate_lower_bound);
				}
				beta[static_cast<size_t>(t) * H + h] = sigmoid_f32(b_raw[static_cast<size_t>(t) * H + h]);
			}
		}

		auto conv_stream = [&](uint32_t s, uint32_t n, const float *x, float *out) {
			kda_conv_silu_cpu(lw.kda_conv.data() + static_cast<size_t>(s) * W * K, K, W, n, x,
					  st.conv_state.data() + static_cast<size_t>(s) * W * hist, out);
		};
		const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
		std::vector<float> y(static_cast<size_t>(n_tokens) * W);

		const bool s_is_bf16 = (s_fmt == RecurrentStateFormat::Bf16);
		std::vector<float> s_f32_buf;
		float *s_ptr = nullptr;
		if (s_is_bf16) {
			s_f32_buf.resize(s_elems);
			convert_recurrent_state(RecurrentStateFormat::Bf16, st.delta_s.data(),
						RecurrentStateFormat::Fp32,
						reinterpret_cast<uint8_t *>(s_f32_buf.data()), s_elems);
			s_ptr = s_f32_buf.data();
		} else {
			s_ptr = reinterpret_cast<float *>(st.delta_s.data());
		}

		if (n_tokens >= kMlaDecompressMinTokens && !record_history) {
			std::vector<float> q(static_cast<size_t>(n_tokens) * W), k(q.size()), v(q.size());
			conv_stream(0u, n_tokens, raw[0].data(), q.data());
			conv_stream(1u, n_tokens, raw[1].data(), k.data());
			conv_stream(2u, n_tokens, raw[2].data(), v.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				kda_l2norm_heads_cpu(q.data() + static_cast<size_t>(t) * W, H, hd, 1e-6f, q_scale);
				kda_l2norm_heads_cpu(k.data() + static_cast<size_t>(t) * W, H, hd, 1e-6f, 1.0f);
			}
			kda_chunk_wy_ref_cpu(kKdaChunkSize, q.data(), k.data(), v.data(), g_log.data(), beta.data(),
					     s_ptr, y.data(), n_tokens, H, hd);
			if (s_is_bf16) {
				convert_recurrent_state(RecurrentStateFormat::Fp32,
							reinterpret_cast<const uint8_t *>(s_f32_buf.data()),
							RecurrentStateFormat::Bf16, st.delta_s.data(), s_elems);
			}
		} else {
			std::vector<float> q(W), k(W), v(W);
			for (uint32_t t = 0u; t < n_tokens; t++) {
				conv_stream(0u, 1u, raw[0].data() + static_cast<size_t>(t) * W, q.data());
				conv_stream(1u, 1u, raw[1].data() + static_cast<size_t>(t) * W, k.data());
				conv_stream(2u, 1u, raw[2].data() + static_cast<size_t>(t) * W, v.data());
				kda_l2norm_heads_cpu(q.data(), H, hd, 1e-6f, q_scale);
				kda_l2norm_heads_cpu(k.data(), H, hd, 1e-6f, 1.0f);
				kda_step_ref_cpu(q.data(), k.data(), v.data(), g_log.data() + static_cast<size_t>(t) * W,
						 beta.data() + static_cast<size_t>(t) * H, s_ptr,
						 y.data() + static_cast<size_t>(t) * W, H, hd);
				if (s_is_bf16) {
					convert_recurrent_state(RecurrentStateFormat::Fp32,
								reinterpret_cast<const uint8_t *>(s_f32_buf.data()),
								RecurrentStateFormat::Bf16, st.delta_s.data(), s_elems);
					if (t + 1u < n_tokens) {
						convert_recurrent_state(RecurrentStateFormat::Bf16, st.delta_s.data(),
									RecurrentStateFormat::Fp32,
									reinterpret_cast<uint8_t *>(s_f32_buf.data()),
									s_elems);
					}
				}
				if (record_history) {
					const uint32_t slot = st.hist_ssm_cursor;
					if (slot < st.hist_conv_state.size()) {
						st.hist_conv_state[slot] = st.conv_state;
						st.hist_delta_s[slot]    = st.delta_s;
					}
					st.hist_ssm_cursor = slot + 1u;
				}
			}
		}
		std::vector<float> gated(static_cast<size_t>(n_tokens) * W);
		for (uint32_t t = 0u; t < n_tokens; t++)
			kda_output_gate_cpu(y.data() + static_cast<size_t>(t) * W, g_raw.data() + static_cast<size_t>(t) * W,
					    lw.kda_o_norm.data(), cfg_.rms_eps, H, hd,
					    gated.data() + static_cast<size_t>(t) * W);
		matmul(gated.data(), n_tokens, lw.attn_output, nullptr, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* FullAttention (paged quantized dense GQA + QSA sparse indexer)     */
	/* ------------------------------------------------------------------ */

	int run_full_attention_paged(size_t layer_idx,
				     uint32_t slot_id,
				     const float *x_norm,
				     uint32_t pos,
				     uint32_t n_tokens,
				     float *out_proj)
	{
		if (layer_idx >= paged_kv_layers_.size())
			return -EINVAL;
		const auto &lw       = layers_[layer_idx];
		auto &st             = slot_states_[slot_id][layer_idx];
		const uint32_t global_layer = layer_start_ + static_cast<uint32_t>(layer_idx);
		const int32_t kv_src = cfg_.kv_source_layer(global_layer);
		const bool owns_kv = (kv_src < 0);
		const bool k_eq_v = cfg_.layer_k_eq_v(global_layer);
		size_t kv_layer_idx = layer_idx;
		if (!owns_kv) {
			const uint32_t src_gl = static_cast<uint32_t>(kv_src);
			if (src_gl < layer_start_ || src_gl >= layer_end_)
				return -EINVAL;
			kv_layer_idx = src_gl - layer_start_;
		}
		auto &pk = paged_kv_layers_[kv_layer_idx];
		const bool is_ring = (pk.ring_blocks > 0u && pk.sliding_window > 0u);
		if (!is_ring && !state_coord_.has_paged_kv())
			return -EINVAL;
		const auto &kv_pool  = state_coord_.kv_pool();
		const auto  kv_tk    = state_coord_.kv_type_k();
		const auto kv_tv = state_coord_.kv_type_v();

		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads_for_layer(global_layer);
		const uint32_t hd = cfg_.head_dim_for_layer(global_layer);
		const size_t k_rb = kv_row_bytes(kv_tk, hd);
		const size_t v_rb = kv_row_bytes(kv_tv, hd);
		const uint32_t q_out_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
		const uint32_t kv_dim    = nkvh * hd;

		std::vector<float> q_raw(static_cast<size_t>(n_tokens) * q_out_dim);
		std::vector<float> k_buf;
		std::vector<float> v_buf;
		if (owns_kv) {
			k_buf.resize(static_cast<size_t>(n_tokens) * kv_dim);
			v_buf.resize(static_cast<size_t>(n_tokens) * kv_dim);
		}

		if (lw.has_fused_qkv) {
			const uint32_t qkv_dim = q_out_dim + 2u * kv_dim;
			std::vector<float> qkv(static_cast<size_t>(n_tokens) * qkv_dim);
			matmul(x_norm, n_tokens, lw.attn_qkv_full, &lw.attn_qkv_bias, qkv.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *src = qkv.data() + static_cast<size_t>(t) * qkv_dim;
				std::memcpy(q_raw.data() + static_cast<size_t>(t) * q_out_dim, src,
				            q_out_dim * sizeof(float));
				if (owns_kv) {
					std::memcpy(k_buf.data() + static_cast<size_t>(t) * kv_dim,
					            src + q_out_dim, kv_dim * sizeof(float));
					std::memcpy(v_buf.data() + static_cast<size_t>(t) * kv_dim,
					            src + q_out_dim + kv_dim,
					            kv_dim * sizeof(float));
				}
			}
		} else {
			matmul(x_norm, n_tokens, lw.attn_q, &lw.attn_q_bias, q_raw.data());
			if (owns_kv) {
				matmul(x_norm, n_tokens, lw.attn_k, &lw.attn_k_bias, k_buf.data());
				if (k_eq_v) {
					v_buf = k_buf;
				} else {
					matmul(x_norm, n_tokens, lw.attn_v, &lw.attn_v_bias,
					       v_buf.data());
				}
			}
		}

		const bool use_rope = cfg_.layer_uses_rope(global_layer);
		const bool use_weightless_qk = cfg_.layer_uses_weightless_qk_norm(global_layer);
		const bool use_attn_temp = cfg_.layer_uses_attn_temp(global_layer);

		std::vector<float> q_buf(static_cast<size_t>(n_tokens) * nh * hd);
		std::vector<float> gate_buf;
		if (lw.has_output_gate)
			gate_buf.resize(static_cast<size_t>(n_tokens) * nh * hd);

		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t h = 0; h < nh; h++) {
				float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				if (lw.has_output_gate) {
					const float *src = q_raw.data() +
							   (static_cast<size_t>(t) * nh + h) * (2u * hd);
					std::memcpy(qh, src, hd * sizeof(float));
					float *gh = gate_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(gh, src + hd, hd * sizeof(float));
				} else {
					const float *src = q_raw.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(qh, src, hd * sizeof(float));
				}
			}
		}

		if (cfg_.qk_norm_full_dim) {
			if (!lw.attn_q_norm_w.empty())
				rmsnorm_rows(q_buf.data(), lw.attn_q_norm_w.data(), q_buf.data(),
				             n_tokens, nh * hd, cfg_.rms_eps);
			if (owns_kv && !lw.attn_k_norm_w.empty())
				rmsnorm_rows(k_buf.data(), lw.attn_k_norm_w.data(), k_buf.data(),
				             n_tokens, kv_dim, cfg_.rms_eps);
		} else if (cfg_.qk_norm_per_head_layernorm) {
			if (!lw.attn_q_norm_w.empty())
				layernorm_heads_2d(q_buf.data(), lw.attn_q_norm_w.data(), n_tokens,
				                   nh, hd, cfg_.rms_eps);
			if (owns_kv && !lw.attn_k_norm_w.empty())
				layernorm_heads_2d(k_buf.data(), lw.attn_k_norm_w.data(), n_tokens,
				                   nkvh, hd, cfg_.rms_eps);
		}

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t cur_pos = pos + t;
			const uint32_t rope_pos = rope_position(slot_id, cur_pos);
			const float temp_mult =
				use_attn_temp
					? attn_temp_multiplier_f32(cur_pos, cfg_.attn_temp_scale,
			                                           cfg_.attn_temp_floor_scale,
			                                           cfg_.attn_temp_pos_offset)
					: 1.0f;

			for (uint32_t h = 0; h < nh; h++) {
				float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				if (!cfg_.qk_norm_full_dim && !cfg_.qk_norm_per_head_layernorm &&
				    !lw.attn_q_norm_w.empty())
					rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, hd, cfg_.rms_eps);
				if (use_rope)
					apply_rope_chunk_token(qh, t, rope_pos, global_layer);
				if (use_weightless_qk)
					rmsnorm_vec_unit(qh, hd, cfg_.rms_eps);
				if (use_attn_temp) {
					for (uint32_t i = 0u; i < hd; i++)
						qh[i] *= temp_mult;
				}
			}

			if (owns_kv) {
				const uint32_t blk = cur_pos >> kKvBlockShift;
				uint32_t phys_blk = kInvalidKvBlock;
				if (is_ring) {
					phys_blk =
						slot_id * pk.ring_blocks + (blk % pk.ring_blocks);
				} else {
					if (!kv_pool.is_block_writable(slot_id, blk))
						return -EINVAL;
					phys_blk = kv_pool.lookup_block(slot_id, blk);
					if (phys_blk == kInvalidKvBlock)
						return -EINVAL;
				}
				const uint32_t off_in_blk = cur_pos & (kKvBlockSize - 1u);

				for (uint32_t kvh = 0; kvh < nkvh; kvh++) {
					float *kh = k_buf.data() +
					            (static_cast<size_t>(t) * nkvh + kvh) * hd;
					float *vh = v_buf.data() +
					            (static_cast<size_t>(t) * nkvh + kvh) * hd;

					if (!cfg_.qk_norm_full_dim &&
					    !cfg_.qk_norm_per_head_layernorm &&
					    !lw.attn_k_norm_w.empty())
						rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, hd,
						            cfg_.rms_eps);
					if (use_rope)
						apply_rope_chunk_token(kh, t, rope_pos,
						                       global_layer);
					if (use_weightless_qk)
						rmsnorm_vec_unit(kh, hd, cfg_.rms_eps);
					if (cfg_.has_v_norm_weightless)
						rmsnorm_vec_unit(vh, hd, cfg_.rms_eps);

					const uint64_t k_off = kv_pool_row_offset(
						phys_blk, kvh, off_in_blk, nkvh, k_rb);
					const uint64_t v_off = kv_pool_row_offset(
						phys_blk, kvh, off_in_blk, nkvh, v_rb);
					quantize_kv_row(kv_tk, kh, pk.k_pool.data() + k_off, hd);
					quantize_kv_row(kv_tv, vh, pk.v_pool.data() + v_off, hd);
				}
			}
		}

		/* Optional QSA indexer key pooling & query projection */
		std::vector<float> q_idx;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim
							  : idx_hd;

			std::vector<float> k_idx_raw(static_cast<size_t>(n_tokens) * idx_hd);
			q_idx.resize(static_cast<size_t>(n_tokens) * idx_nh * idx_hd);
			if (lw.has_fused_idx_qk) {
				matmul_split_pair(x_norm, n_tokens, lw.indexer_qk_proj,
				                  idx_nh * idx_hd, idx_hd, q_idx.data(),
				                  k_idx_raw.data());
			} else {
				matmul(x_norm, n_tokens, lw.indexer_k_proj, nullptr,
				       k_idx_raw.data());
				matmul(x_norm, n_tokens, lw.indexer_q_proj, nullptr, q_idx.data());
			}
			std::memcpy(st.idx_k_raw.data() + static_cast<size_t>(pos) * idx_hd,
				    k_idx_raw.data(), k_idx_raw.size() * sizeof(float));
			update_qsa_kpool(lw, st, pos, n_tokens);
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t ih = 0; ih < idx_nh; ih++) {
					float *qi = q_idx.data() +
						    (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
					rmsnorm_vec(qi, lw.indexer_q_norm.data(), qi, idx_hd, cfg_.rms_eps);
					apply_rope_vec(qi, idx_rdim, pos + t, cfg_.rope_theta, true);
				}
			}
		}

		/* Causal GQA attention (dense or QSA top-K sparse) over paged KV pools */
		std::vector<float> attn_out(static_cast<size_t>(n_tokens) * nh * hd, 0.0f);
		std::vector<float> scores;
		std::vector<uint32_t> selected_pos;
		std::vector<std::pair<float, uint32_t>> blk_scores;
		const float scale = cfg_.effective_attn_scale();
		const uint32_t gqa_ratio = (nkvh > 0u) ? (nh / nkvh) : 1u;

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t max_k_pos =
				(pk.sliding_window > 0u && !pending_bidir_max_k_.empty() &&
			         t < pending_bidir_max_k_.size())
					? std::min(std::max(pending_bidir_max_k_[t], pos + t),
			                           pos + n_tokens - 1u)
					: (pos + t);
			const uint32_t seq_len = max_k_pos + 1u;
			const bool use_sparse = (lw.has_qsa && cfg_.indexer_top_k > 0u &&
						 lw.qsa_kpool > 0u &&
						 cfg_.indexer_top_k >= lw.qsa_kpool &&
						 seq_len > cfg_.indexer_top_k);

			if (use_sparse) {
				const uint32_t kpool = lw.qsa_kpool;
				const uint32_t idx_nh = cfg_.indexer_n_heads;
				const uint32_t idx_hd = cfg_.indexer_head_dim;
				const float idx_scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));
				const uint32_t n_complete = seq_len / kpool;
				const uint32_t n_select = std::min(n_complete, cfg_.indexer_top_k / kpool);

				blk_scores.resize(n_complete);
				for (uint32_t b = 0; b < n_complete; b++) {
					const float *kp = st.idx_k_pool.data() +
							  static_cast<size_t>(b) * idx_hd;
					float bscore = 0.0f;
					for (uint32_t ih = 0; ih < idx_nh; ih++) {
						const float *qi = q_idx.data() +
								  (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
						float dot = 0.0f;
						for (uint32_t i = 0; i < idx_hd; i++)
							dot += qi[i] * kp[i];
						if (dot > 0.0f)
							bscore += dot;
					}
					blk_scores[b] = {bscore * idx_scale, b};
				}

				if (n_select < n_complete) {
					std::partial_sort(
						blk_scores.begin(),
						blk_scores.begin() + static_cast<ptrdiff_t>(n_select),
						blk_scores.end(),
						[](const auto &a, const auto &b) {
							if (a.first != b.first)
								return a.first > b.first;
							return a.second < b.second;
						});
				}

				std::vector<uint32_t> chosen_blocks;
				chosen_blocks.reserve(n_select);
				for (uint32_t i = 0; i < n_select; i++)
					chosen_blocks.push_back(blk_scores[i].second);
				std::sort(chosen_blocks.begin(), chosen_blocks.end());

				selected_pos.clear();
				selected_pos.reserve(static_cast<size_t>(n_select) * kpool + (seq_len - n_complete * kpool));
				for (uint32_t b : chosen_blocks) {
					for (uint32_t m = 0; m < kpool; m++)
						selected_pos.push_back(b * kpool + m);
				}
				for (uint32_t s = n_complete * kpool; s < seq_len; s++)
					selected_pos.push_back(s);
			}

			const uint32_t min_pos =
				(!use_sparse && pk.sliding_window > 0u)
					? swa_min_key_pos(pos + t, pk.sliding_window,
			                                  cfg_.swa_is_chunked)
					: 0u;
			const uint32_t n_attend =
				use_sparse ? static_cast<uint32_t>(selected_pos.size())
					   : (seq_len - min_pos);
			scores.resize(n_attend);
			const bool k_rot = kv_type_is_rotated(kv_tk);
			const bool v_rot = kv_type_is_rotated(kv_tv);
			std::vector<float> q_rot_buf;
			if (k_rot)
				q_rot_buf.resize(hd);

			for (uint32_t h = 0; h < nh; h++) {
				const uint32_t kvh = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
				const float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				const float *qh_use = qh;
				if (k_rot) {
					std::memcpy(q_rot_buf.data(), qh, static_cast<size_t>(hd) * sizeof(float));
					kv_rht32_forward(q_rot_buf.data(), hd);
					qh_use = q_rot_buf.data();
				}

				float max_s = -std::numeric_limits<float>::infinity();
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s]
					                              : (min_pos + idx_s);
					const uint32_t blk_s = s >> kKvBlockShift;
					const uint32_t phys_blk =
						is_ring ? (slot_id * pk.ring_blocks +
					                   (blk_s % pk.ring_blocks))
							: kv_pool.lookup_block(slot_id, blk_s);
					if (phys_blk == kInvalidKvBlock)
						return -EINVAL;
					const uint32_t off_in_blk = s & (kKvBlockSize - 1u);
					const uint64_t k_off = kv_pool_row_offset(
						phys_blk, kvh, off_in_blk, nkvh, k_rb);
					float sc =
						dot_kv_row_rotated(kv_tk, pk.k_pool.data() + k_off,
					                           qh_use, hd) *
						scale;
					if (cfg_.attn_logit_softcap > 0.0f)
						sc = cfg_.attn_logit_softcap *
						     std::tanh(sc / cfg_.attn_logit_softcap);
					scores[idx_s] = sc;
					if (sc > max_s)
						max_s = sc;
				}
				const bool has_sink = (lw.attn_sinks.size() == nh);
				const float sink_val = has_sink ? lw.attn_sinks[h] : 0.0f;
				if (has_sink && sink_val > max_s)
					max_s = sink_val;

				float sum_e = has_sink ? std::expf(sink_val - max_s) : 0.0f;
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const float e = std::expf(scores[idx_s] - max_s);
					scores[idx_s] = e;
					sum_e += e;
				}
				const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

				float *oh = attn_out.data() + (static_cast<size_t>(t) * nh + h) * hd;
				std::memset(oh, 0, hd * sizeof(float));
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s]
					                              : (min_pos + idx_s);
					const float p = scores[idx_s] * inv_sum;
					const uint32_t blk_s = s >> kKvBlockShift;
					const uint32_t phys_blk =
						is_ring ? (slot_id * pk.ring_blocks +
					                   (blk_s % pk.ring_blocks))
							: kv_pool.lookup_block(slot_id, blk_s);
					const uint32_t off_in_blk = s & (kKvBlockSize - 1u);
					const uint64_t v_off = kv_pool_row_offset(
						phys_blk, kvh, off_in_blk, nkvh, v_rb);
					axpy_kv_row_rotated(kv_tv, pk.v_pool.data() + v_off, p, oh, hd);
				}
				if (v_rot)
					kv_rht32_inverse(oh, hd);

				if (lw.has_output_gate) {
					const float *gh = gate_buf.data() +
							  (static_cast<size_t>(t) * nh + h) * hd;
					for (uint32_t i = 0; i < hd; i++)
						oh[i] *= sigmoid_f32(gh[i]);
				}
			}
		}

		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* FullAttention (contiguous FP16 for slot-0-only MTP state)          */
	/* ------------------------------------------------------------------ */

	int run_full_attention(const CpuLayerWeights &lw,
			       CpuLayerState &st,
			       const float *x_norm,
			       uint32_t pos,
			       uint32_t n_tokens,
			       float *out_proj) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t q_out_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
		const uint32_t kv_dim    = nkvh * hd;

		std::vector<float> q_raw(static_cast<size_t>(n_tokens) * q_out_dim);
		std::vector<float> k_buf(static_cast<size_t>(n_tokens) * kv_dim);
		std::vector<float> v_buf(static_cast<size_t>(n_tokens) * kv_dim);

		if (lw.has_fused_qkv) {
			const uint32_t qkv_dim = q_out_dim + 2u * kv_dim;
			std::vector<float> qkv(static_cast<size_t>(n_tokens) * qkv_dim);
			matmul(x_norm, n_tokens, lw.attn_qkv_full, &lw.attn_qkv_bias, qkv.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *src = qkv.data() + static_cast<size_t>(t) * qkv_dim;
				std::memcpy(q_raw.data() + static_cast<size_t>(t) * q_out_dim, src,
				            q_out_dim * sizeof(float));
				std::memcpy(k_buf.data() + static_cast<size_t>(t) * kv_dim,
				            src + q_out_dim, kv_dim * sizeof(float));
				std::memcpy(v_buf.data() + static_cast<size_t>(t) * kv_dim,
				            src + q_out_dim + kv_dim, kv_dim * sizeof(float));
			}
		} else {
			matmul(x_norm, n_tokens, lw.attn_q, &lw.attn_q_bias, q_raw.data());
			matmul(x_norm, n_tokens, lw.attn_k, &lw.attn_k_bias, k_buf.data());
			matmul(x_norm, n_tokens, lw.attn_v, &lw.attn_v_bias, v_buf.data());
		}

		std::vector<float> q_buf(static_cast<size_t>(n_tokens) * nh * hd);
		std::vector<float> gate_buf;
		if (lw.has_output_gate)
			gate_buf.resize(static_cast<size_t>(n_tokens) * nh * hd);

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t cur_pos = pos + t;
			const uint32_t rope_pos = rope_position(0u, cur_pos);

			for (uint32_t h = 0; h < nh; h++) {
				float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				if (lw.has_output_gate) {
					const float *src = q_raw.data() +
							   (static_cast<size_t>(t) * nh + h) * (2u * hd);
					std::memcpy(qh, src, hd * sizeof(float));
					float *gh = gate_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(gh, src + hd, hd * sizeof(float));
				} else {
					const float *src = q_raw.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(qh, src, hd * sizeof(float));
				}

				if (!lw.attn_q_norm_w.empty())
					rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, hd, cfg_.rms_eps);
				apply_rope(qh, rope_pos);
			}

			for (uint32_t kvh = 0; kvh < nkvh; kvh++) {
				float *kh = k_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;
				const float *vh = v_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;

				if (!lw.attn_k_norm_w.empty())
					rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, hd, cfg_.rms_eps);
				apply_rope(kh, rope_pos);

				const size_t dst_off = (static_cast<size_t>(cur_pos) * nkvh + kvh) * hd;
				for (uint32_t i = 0; i < hd; i++) {
					st.k_cache[dst_off + i] = f32_to_f16(kh[i]);
					st.v_cache[dst_off + i] = f32_to_f16(vh[i]);
				}
			}
		}

		/* Optional QSA indexer key pooling & query projection */
		std::vector<float> q_idx;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim
							  : idx_hd;

			std::vector<float> k_idx_raw(static_cast<size_t>(n_tokens) * idx_hd);
			q_idx.resize(static_cast<size_t>(n_tokens) * idx_nh * idx_hd);
			if (lw.has_fused_idx_qk) {
				matmul_split_pair(x_norm, n_tokens, lw.indexer_qk_proj,
				                  idx_nh * idx_hd, idx_hd, q_idx.data(),
				                  k_idx_raw.data());
			} else {
				matmul(x_norm, n_tokens, lw.indexer_k_proj, nullptr,
				       k_idx_raw.data());
				matmul(x_norm, n_tokens, lw.indexer_q_proj, nullptr, q_idx.data());
			}
			std::memcpy(st.idx_k_raw.data() + static_cast<size_t>(pos) * idx_hd,
				    k_idx_raw.data(), k_idx_raw.size() * sizeof(float));
			update_qsa_kpool(lw, st, pos, n_tokens);
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t ih = 0; ih < idx_nh; ih++) {
					float *qi = q_idx.data() +
						    (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
					rmsnorm_vec(qi, lw.indexer_q_norm.data(), qi, idx_hd, cfg_.rms_eps);
					apply_rope_vec(qi, idx_rdim, pos + t, cfg_.rope_theta, true);
				}
			}
		}

		/* Causal GQA attention (dense or QSA top-K sparse) */
		std::vector<float> attn_out(static_cast<size_t>(n_tokens) * nh * hd, 0.0f);
		std::vector<float> scores;
		std::vector<uint32_t> selected_pos;
		std::vector<std::pair<float, uint32_t>> blk_scores;
		const float scale = cfg_.effective_attn_scale();
		const uint32_t gqa_ratio = (nkvh > 0u) ? (nh / nkvh) : 1u;

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t seq_len = pos + t + 1u;
			const bool use_sparse = (lw.has_qsa && cfg_.indexer_top_k > 0u &&
						 lw.qsa_kpool > 0u &&
						 cfg_.indexer_top_k >= lw.qsa_kpool &&
						 seq_len > cfg_.indexer_top_k);

			if (use_sparse) {
				const uint32_t kpool = lw.qsa_kpool;
				const uint32_t idx_nh = cfg_.indexer_n_heads;
				const uint32_t idx_hd = cfg_.indexer_head_dim;
				const float idx_scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));
				const uint32_t n_complete = seq_len / kpool;
				const uint32_t n_select = std::min(n_complete, cfg_.indexer_top_k / kpool);

				blk_scores.resize(n_complete);
				for (uint32_t b = 0; b < n_complete; b++) {
					const float *kp = st.idx_k_pool.data() +
							  static_cast<size_t>(b) * idx_hd;
					float bscore = 0.0f;
					for (uint32_t ih = 0; ih < idx_nh; ih++) {
						const float *qi = q_idx.data() +
								  (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
						float dot = 0.0f;
						for (uint32_t i = 0; i < idx_hd; i++)
							dot += qi[i] * kp[i];
						if (dot > 0.0f)
							bscore += dot;
					}
					blk_scores[b] = {bscore * idx_scale, b};
				}

				if (n_select < n_complete) {
					std::partial_sort(
						blk_scores.begin(),
						blk_scores.begin() + static_cast<ptrdiff_t>(n_select),
						blk_scores.end(),
						[](const auto &a, const auto &b) {
							if (a.first != b.first)
								return a.first > b.first;
							return a.second < b.second;
						});
				}

				std::vector<uint32_t> chosen_blocks;
				chosen_blocks.reserve(n_select);
				for (uint32_t i = 0; i < n_select; i++)
					chosen_blocks.push_back(blk_scores[i].second);
				std::sort(chosen_blocks.begin(), chosen_blocks.end());

				selected_pos.clear();
				selected_pos.reserve(static_cast<size_t>(n_select) * kpool + (seq_len - n_complete * kpool));
				for (uint32_t b : chosen_blocks) {
					for (uint32_t m = 0; m < kpool; m++)
						selected_pos.push_back(b * kpool + m);
				}
				for (uint32_t s = n_complete * kpool; s < seq_len; s++)
					selected_pos.push_back(s);
			}

			const uint32_t n_attend = use_sparse ? static_cast<uint32_t>(selected_pos.size()) : seq_len;
			scores.resize(n_attend);

			for (uint32_t h = 0; h < nh; h++) {
				const uint32_t kvh = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
				const float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;

				float max_s = -std::numeric_limits<float>::infinity();
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
					const uint16_t *ks = st.k_cache.data() +
							     (static_cast<size_t>(s) * nkvh + kvh) * hd;
					float dot = 0.0f;
					for (uint32_t i = 0; i < hd; i++)
						dot += qh[i] * f16_to_f32(ks[i]);
					float sc = dot * scale;
					if (cfg_.attn_logit_softcap > 0.0f)
						sc = cfg_.attn_logit_softcap *
						     std::tanh(sc / cfg_.attn_logit_softcap);
					scores[idx_s] = sc;
					if (sc > max_s)
						max_s = sc;
				}
				const bool has_sink = (lw.attn_sinks.size() == nh);
				const float sink_val = has_sink ? lw.attn_sinks[h] : 0.0f;
				if (has_sink && sink_val > max_s)
					max_s = sink_val;

				float sum_e = has_sink ? std::expf(sink_val - max_s) : 0.0f;
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const float e = std::expf(scores[idx_s] - max_s);
					scores[idx_s] = e;
					sum_e += e;
				}
				const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

				float *oh = attn_out.data() + (static_cast<size_t>(t) * nh + h) * hd;
				std::memset(oh, 0, hd * sizeof(float));
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
					const float p = scores[idx_s] * inv_sum;
					const uint16_t *vs = st.v_cache.data() +
							     (static_cast<size_t>(s) * nkvh + kvh) * hd;
					for (uint32_t i = 0; i < hd; i++)
						oh[i] += p * f16_to_f32(vs[i]);
				}

				if (lw.has_output_gate) {
					const float *gh = gate_buf.data() +
							  (static_cast<size_t>(t) * nh + h) * hd;
					for (uint32_t i = 0; i < hd; i++)
						oh[i] *= sigmoid_f32(gh[i]);
				}
			}
		}

		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* LinearAttention (Gated DeltaNet + per-token history ring)          */
	/* ------------------------------------------------------------------ */

	int run_linear_attention(const CpuLayerWeights &lw,
				 CpuLayerState &st,
				 const float *x_norm,
				 uint32_t n_tokens,
				 float *out_proj,
				 bool record_history) const
	{
		const uint32_t qkv_dim   = cfg_.ssm_qkv_dim;
		const uint32_t inner_dim = cfg_.ssm_inner_dim;
		const uint32_t k_heads   = cfg_.ssm_key_heads;
		const uint32_t v_heads   = cfg_.ssm_val_heads;
		const uint32_t k_dim     = cfg_.ssm_key_dim;
		const uint32_t v_dim     = cfg_.ssm_val_dim;
		const uint32_t conv_k    = cfg_.ssm_conv_kernel;
		const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
		const uint32_t qk_total  = k_heads * k_dim;
		const float    q_scale   = 1.0f / std::sqrtf(static_cast<float>(k_dim));

		std::vector<float> qkv_all(static_cast<size_t>(n_tokens) * qkv_dim);
		std::vector<float> z_all(static_cast<size_t>(n_tokens) * inner_dim);
		std::vector<float> a_all(static_cast<size_t>(n_tokens) * v_heads);
		std::vector<float> b_all(static_cast<size_t>(n_tokens) * v_heads);

		if (lw.has_fused_qkvz) {
			matmul_split_pair(x_norm, n_tokens, lw.attn_qkvz, qkv_dim, inner_dim,
			                  qkv_all.data(), z_all.data());
		} else {
			matmul(x_norm, n_tokens, lw.attn_qkv, nullptr, qkv_all.data());
			matmul(x_norm, n_tokens, lw.attn_gate, nullptr, z_all.data());
		}
		if (lw.has_fused_ba) {
			matmul_split_pair(x_norm, n_tokens, lw.ssm_ba, v_heads, v_heads,
			                  b_all.data(), a_all.data());
		} else {
			matmul(x_norm, n_tokens, lw.ssm_alpha, nullptr, a_all.data());
			matmul(x_norm, n_tokens, lw.ssm_beta, nullptr, b_all.data());
		}

		std::vector<float> qkv_conv(qkv_dim);
		std::vector<float> delta(v_dim);
		std::vector<float> y_head(v_dim);
		std::vector<float> y_out(static_cast<size_t>(n_tokens) * inner_dim);

		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *qkv_t = qkv_all.data() + static_cast<size_t>(t) * qkv_dim;
			const float *z_t   = z_all.data() + static_cast<size_t>(t) * inner_dim;
			const float *a_t   = a_all.data() + static_cast<size_t>(t) * v_heads;
			const float *b_t   = b_all.data() + static_cast<size_t>(t) * v_heads;

			/* 1. Depthwise causal conv1d + rolling state update + SiLU */
			for (uint32_t c = 0; c < qkv_dim; c++) {
				const float *wc = lw.ssm_conv1d_w.data() + static_cast<size_t>(c) * conv_k;
				float acc = 0.0f;
				if (conv_hist > 0u) {
					float *cs = st.conv_state.data() + static_cast<size_t>(c) * conv_hist;
					for (uint32_t m = 0; m < conv_hist; m++)
						acc += cs[m] * wc[m];
					acc += qkv_t[c] * wc[conv_hist];
					for (uint32_t m = 0; m + 1u < conv_hist; m++)
						cs[m] = cs[m + 1u];
					cs[conv_hist - 1u] = qkv_t[c];
				} else {
					acc = qkv_t[c] * wc[0];
				}
				qkv_conv[c] = silu_f32(acc);
			}

			/* 2 & 3. Split Q, K, V and L2-normalize Q, K (scale Q by 1/sqrt(k_dim)) */
			float *q_ptr = qkv_conv.data();
			float *k_ptr = qkv_conv.data() + qk_total;
			const float *v_ptr = qkv_conv.data() + 2u * qk_total;

			for (uint32_t kh = 0; kh < k_heads; kh++) {
				float *qh = q_ptr + static_cast<size_t>(kh) * k_dim;
				float *kh_p = k_ptr + static_cast<size_t>(kh) * k_dim;

				float q_ss = 0.0f;
				float k_ss = 0.0f;
				for (uint32_t i = 0; i < k_dim; i++) {
					q_ss += qh[i] * qh[i];
					k_ss += kh_p[i] * kh_p[i];
				}
				const float q_inv = q_scale / std::sqrtf(q_ss + 1e-6f);
				const float k_inv = 1.0f / std::sqrtf(k_ss + 1e-6f);
				for (uint32_t i = 0; i < k_dim; i++) {
					qh[i]   *= q_inv;
					kh_p[i] *= k_inv;
				}
			}

			/* 4. Per-head Gated DeltaNet recurrent update + gated RMSNorm */
			const RecurrentStateFormat s_fmt = state_coord_.live_state_format();
			const bool s_is_bf16 = (s_fmt == RecurrentStateFormat::Bf16);
			const size_t s_head_elems = static_cast<size_t>(k_dim) * v_dim;
			std::vector<float> s_head_f32;
			if (s_is_bf16)
				s_head_f32.resize(s_head_elems);

			for (uint32_t vh = 0; vh < v_heads; vh++) {
				const uint32_t kh_rep = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
				const uint32_t kh     = (k_heads > 0u)
					? (cfg_.ssm_v_head_interleaved ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
					: 0u;
				const float *qh   = q_ptr + static_cast<size_t>(kh) * k_dim;
				const float *kh_p = k_ptr + static_cast<size_t>(kh) * k_dim;
				const float *vh_p = v_ptr + static_cast<size_t>(vh) * v_dim;

				const float a_in = a_t[vh] + lw.ssm_dt_bias[vh];
				const float sp   = (a_in > 20.0f) ? a_in : std::log1pf(std::expf(a_in));
				const float decay = std::expf(lw.ssm_a[vh] * sp);
				const float beta  = sigmoid_f32(b_t[vh]);

				float *S = nullptr;
				uint8_t *s_raw_head = st.delta_s.data() +
						      recurrent_state_bytes(s_fmt, static_cast<size_t>(vh) * s_head_elems);
				if (s_is_bf16) {
					convert_recurrent_state(RecurrentStateFormat::Bf16, s_raw_head,
								RecurrentStateFormat::Fp32,
								reinterpret_cast<uint8_t *>(s_head_f32.data()),
								s_head_elems);
					S = s_head_f32.data();
				} else {
					S = reinterpret_cast<float *>(s_raw_head);
				}

				for (size_t idx = 0; idx < s_head_elems; idx++)
					S[idx] *= decay;

				for (uint32_t j = 0; j < v_dim; j++) {
					float s = 0.0f;
					for (uint32_t i = 0; i < k_dim; i++)
						s += S[static_cast<size_t>(i) * v_dim + j] * kh_p[i];
					delta[j] = beta * (vh_p[j] - s);
				}

				for (uint32_t i = 0; i < k_dim; i++) {
					const float ki = kh_p[i];
					float *Si = S + static_cast<size_t>(i) * v_dim;
					for (uint32_t j = 0; j < v_dim; j++)
						Si[j] += ki * delta[j];
				}

				for (uint32_t j = 0; j < v_dim; j++) {
					float s = 0.0f;
					for (uint32_t i = 0; i < k_dim; i++)
						s += S[static_cast<size_t>(i) * v_dim + j] * qh[i];
					y_head[j] = s;
				}

				if (s_is_bf16) {
					convert_recurrent_state(RecurrentStateFormat::Fp32,
								reinterpret_cast<const uint8_t *>(s_head_f32.data()),
								RecurrentStateFormat::Bf16, s_raw_head,
								s_head_elems);
				}

				float *yo = y_out.data() + static_cast<size_t>(t) * inner_dim +
					    static_cast<size_t>(vh) * v_dim;
				rmsnorm_vec(y_head.data(), lw.ssm_norm_w.data(), yo, v_dim, cfg_.rms_eps);
				const float *zh = z_t + static_cast<size_t>(vh) * v_dim;
				if (cfg_.ssm_gate_sigmoid) {
					for (uint32_t j = 0; j < v_dim; j++)
						yo[j] *= sigmoid_f32(zh[j]);
				} else {
					for (uint32_t j = 0; j < v_dim; j++)
						yo[j] *= silu_f32(zh[j]);
				}
			}

			/* Save post-token recurrent snapshot into history ring */
			if (record_history) {
				const uint32_t slot = st.hist_ssm_cursor;
				if (slot < st.hist_conv_state.size()) {
					st.hist_conv_state[slot] = st.conv_state;
					st.hist_delta_s[slot]    = st.delta_s;
				}
				st.hist_ssm_cursor = slot + 1u;
			}
		}
		matmul(y_out.data(), n_tokens, lw.ssm_out, nullptr, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Mamba-2 (Nemotron-H, Granite 4.0 Hybrid, Bamba)                    */
	/* ------------------------------------------------------------------ */

	int run_mamba2_layer(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	                     uint32_t n_tokens, float *out_proj, bool record_history) const
	{
		const uint32_t d_inner = cfg_.ssm_inner_dim;
		const uint32_t n_heads = cfg_.ssm_val_heads;
		const uint32_t head_dim = cfg_.ssm_val_dim;
		const uint32_t n_groups = cfg_.ssm_key_heads;
		const uint32_t d_state = cfg_.ssm_key_dim;
		const uint32_t d_conv_in = cfg_.ssm_qkv_dim;
		const uint32_t conv_k = cfg_.ssm_conv_kernel;
		const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
		const uint32_t in_proj_dim = d_inner + d_conv_in + n_heads;
		const uint32_t h_per_g = (n_groups > 0u) ? (n_heads / n_groups) : 1u;
		const uint32_t norm_groups = cfg_.effective_ssm_norm_groups();
		const uint32_t group_size = (norm_groups > 0u) ? (d_inner / norm_groups) : d_inner;
		const float norm_eps = cfg_.effective_ssm_norm_eps();
		const float dt_min = cfg_.ssm_dt_min;
		const float dt_max = cfg_.ssm_dt_max;
		const bool has_cbias = (lw.ssm_conv1d_bias.size() == d_conv_in);

		std::vector<float> proj(static_cast<size_t>(n_tokens) * in_proj_dim);
		matmul(x_norm, n_tokens, lw.ssm_in,
		       lw.ssm_in_bias.empty() ? nullptr : &lw.ssm_in_bias, proj.data());

		std::vector<float> xbc_conv(d_conv_in);
		std::vector<float> y_step(d_inner);
		std::vector<float> y_out(static_cast<size_t>(n_tokens) * d_inner);

		const RecurrentStateFormat s_fmt = state_coord_.live_state_format();
		const bool s_is_bf16 = (s_fmt == RecurrentStateFormat::Bf16);
		const size_t s_h_elems = static_cast<size_t>(head_dim) * d_state;
		std::vector<float> s_head_f32;
		if (s_is_bf16)
			s_head_f32.resize(s_h_elems);

		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *pt = proj.data() + static_cast<size_t>(t) * in_proj_dim;
			const float *z_t = pt;
			const float *xbc_t = pt + d_inner;
			const float *dt_raw = xbc_t + d_conv_in;

			/* 1. Depthwise causal conv1d + rolling state update + SiLU */
			for (uint32_t c = 0u; c < d_conv_in; c++) {
				const float *wc =
					lw.ssm_conv1d_w.data() + static_cast<size_t>(c) * conv_k;
				float acc = has_cbias ? lw.ssm_conv1d_bias[c] : 0.0f;
				if (conv_hist > 0u) {
					float *cs = st.conv_state.data() +
					            static_cast<size_t>(c) * conv_hist;
					for (uint32_t m = 0u; m < conv_hist; m++)
						acc += cs[m] * wc[m];
					acc += xbc_t[c] * wc[conv_hist];
					for (uint32_t m = 0u; m + 1u < conv_hist; m++)
						cs[m] = cs[m + 1u];
					cs[conv_hist - 1u] = xbc_t[c];
				} else {
					acc += xbc_t[c] * wc[0];
				}
				xbc_conv[c] = silu_f32(acc);
			}

			const float *x_all = xbc_conv.data();
			const float *B_all = xbc_conv.data() + d_inner;
			const float *C_all = B_all + static_cast<size_t>(n_groups) * d_state;

			/* 2. Per-head scalar-decay state-space recurrence */
			for (uint32_t h = 0u; h < n_heads; h++) {
				const uint32_t g = (h_per_g > 0u) ? (h / h_per_g) : 0u;
				const float *x_h = x_all + static_cast<size_t>(h) * head_dim;
				const float *B_g = B_all + static_cast<size_t>(g) * d_state;
				const float *C_g = C_all + static_cast<size_t>(g) * d_state;
				float *y_h = y_step.data() + static_cast<size_t>(h) * head_dim;

				const float dt_in = dt_raw[h] + lw.ssm_dt_bias[h];
				float dt = (dt_in > 20.0f) ? dt_in : std::log1pf(std::expf(dt_in));
				if (dt < dt_min)
					dt = dt_min;
				if (dt_max > 0.0f && dt > dt_max)
					dt = dt_max;
				const float dA = std::expf(dt * lw.ssm_a[h]);
				const float D_h = lw.ssm_d[h];

				float *S = nullptr;
				uint8_t *s_raw_head =
					st.delta_s.data() +
					recurrent_state_bytes(s_fmt,
				                              static_cast<size_t>(h) * s_h_elems);
				if (s_is_bf16) {
					convert_recurrent_state(
						RecurrentStateFormat::Bf16, s_raw_head,
						RecurrentStateFormat::Fp32,
						reinterpret_cast<uint8_t *>(s_head_f32.data()),
						s_h_elems);
					S = s_head_f32.data();
				} else {
					S = reinterpret_cast<float *>(s_raw_head);
				}

				for (uint32_t di = 0u; di < head_dim; di++) {
					const float x_d = x_h[di];
					const float dt_x = dt * x_d;
					float *Srow = S + static_cast<size_t>(di) * d_state;
					float acc = 0.0f;
					for (uint32_t n = 0u; n < d_state; n++) {
						const float sn = dA * Srow[n] + dt_x * B_g[n];
						Srow[n] = sn;
						acc += sn * C_g[n];
					}
					y_h[di] = acc + D_h * x_d;
				}

				if (s_is_bf16) {
					convert_recurrent_state(RecurrentStateFormat::Fp32,
					                        reinterpret_cast<const uint8_t *>(
									s_head_f32.data()),
					                        RecurrentStateFormat::Bf16,
					                        s_raw_head, s_h_elems);
				}
			}

			/* 3. Post-gate grouped RMSNorm: rmsnorm_grouped(y * silu(z)) * ssm_norm_w */
			float *yo_t = y_out.data() + static_cast<size_t>(t) * d_inner;
			for (uint32_t i = 0u; i < d_inner; i++)
				yo_t[i] = y_step[i] * silu_f32(z_t[i]);
			for (uint32_t grp = 0u; grp < norm_groups; grp++) {
				const size_t base = static_cast<size_t>(grp) * group_size;
				float ss = 0.0f;
				for (uint32_t j = 0u; j < group_size; j++)
					ss += yo_t[base + j] * yo_t[base + j];
				const float inv =
					1.0f /
					std::sqrtf(ss / static_cast<float>(group_size) + norm_eps);
				for (uint32_t j = 0u; j < group_size; j++)
					yo_t[base + j] =
						yo_t[base + j] * inv * lw.ssm_norm_w[base + j];
			}

			/* Save post-token recurrent snapshot into history ring */
			if (record_history) {
				const uint32_t slot = st.hist_ssm_cursor;
				if (slot < st.hist_conv_state.size()) {
					st.hist_conv_state[slot] = st.conv_state;
					st.hist_delta_s[slot] = st.delta_s;
				}
				st.hist_ssm_cursor = slot + 1u;
			}
		}

		matmul(y_out.data(), n_tokens, lw.ssm_out,
		       lw.ssm_out_bias.empty() ? nullptr : &lw.ssm_out_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* ShortConv (Liquid LFM2 / LFM2.5 / LFM2-MoE)                        */
	/* ------------------------------------------------------------------ */

	int run_shortconv_layer(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	                        uint32_t n_tokens, float *out_proj, bool record_history) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t conv_k = cfg_.shortconv_l_cache;
		const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
		const bool has_cbias = (lw.shortconv_conv_bias.size() == d);

		std::vector<float> bcx(static_cast<size_t>(n_tokens) * 3u * d);
		matmul(x_norm, n_tokens, lw.shortconv_in,
		       lw.shortconv_in_bias.empty() ? nullptr : &lw.shortconv_in_bias, bcx.data());

		std::vector<float> y_out(static_cast<size_t>(n_tokens) * d);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *row = bcx.data() + static_cast<size_t>(t) * 3u * d;
			const float *B_t = row;
			const float *C_t = row + d;
			const float *x_t = row + 2u * d;
			float *yo_t = y_out.data() + static_cast<size_t>(t) * d;

			for (uint32_t c = 0u; c < d; c++) {
				const float bx = B_t[c] * x_t[c];
				const float *wc = lw.shortconv_conv_w.data() +
				                  static_cast<size_t>(c) * conv_k;
				float acc = has_cbias ? lw.shortconv_conv_bias[c] : 0.0f;
				if (conv_hist > 0u) {
					float *cs = st.conv_state.data() +
					            static_cast<size_t>(c) * conv_hist;
					for (uint32_t m = 0u; m < conv_hist; m++)
						acc += cs[m] * wc[m];
					acc += bx * wc[conv_hist];
					for (uint32_t m = 0u; m + 1u < conv_hist; m++)
						cs[m] = cs[m + 1u];
					cs[conv_hist - 1u] = bx;
				} else {
					acc += bx * wc[0];
				}
				yo_t[c] = C_t[c] * acc;
			}

			if (record_history) {
				const uint32_t slot = st.hist_ssm_cursor;
				if (slot < st.hist_conv_state.size()) {
					st.hist_conv_state[slot] = st.conv_state;
					st.hist_delta_s[slot] = st.delta_s;
				}
				st.hist_ssm_cursor = slot + 1u;
			}
		}

		matmul(y_out.data(), n_tokens, lw.shortconv_out,
		       lw.shortconv_out_bias.empty() ? nullptr : &lw.shortconv_out_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Dense SwiGLU / Non-Gated ReLU^2 & MoE FFN                          */
	/* ------------------------------------------------------------------ */

	void run_swiglu_ffn(const CpuLayerWeights &lw,
			    const float *x_norm,
			    uint32_t n_tokens,
			    float *out_ffn) const
	{
		if (!lw.has_fused_gate_up && !lw.has_gate) {
			/* 2-matrix non-gated FFN (e.g. Nemotron-H ReLU^2, GELU) */
			const uint32_t d_ff = static_cast<uint32_t>(lw.ffn_up.dims[1]);
			const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff;
			std::vector<float> h(n_ff);
			matmul(x_norm, n_tokens, lw.ffn_up, &lw.ffn_up_bias, h.data());
			if (cfg_.ffn_act == FfnActivation::ReLU2) {
				for (size_t i = 0u; i < n_ff; i++)
					h[i] = relu2_f32(h[i]);
			} else if (cfg_.ffn_act == FfnActivation::GeluExact) {
				for (size_t i = 0u; i < n_ff; i++)
					h[i] = encoder_gelu_exact(h[i]);
			} else {
				for (size_t i = 0u; i < n_ff; i++)
					h[i] = gelu_tanh_f32(h[i]);
			}
			matmul(h.data(), n_tokens, lw.ffn_down, &lw.ffn_down_bias, out_ffn);
			return;
		}

		const uint32_t d_ff = lw.has_fused_gate_up
		                              ? static_cast<uint32_t>(lw.ffn_gate_up.dims[1] / 2u)
		                              : static_cast<uint32_t>(lw.ffn_gate.dims[1]);
		const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff;
		std::vector<float> gate(n_ff);

		/* GLM-5.3 clamps its dense SwiGLU like the experts' (swiglu_limit); Gemma uses GeGLU tanh. */
		const bool clamp = cfg_.is_glm5() && cfg_.swiglu_limit > 0.0f;
		if (lw.has_fused_gate_up) {
			std::vector<float> gu(static_cast<size_t>(n_tokens) * 2u * d_ff);
			matmul(x_norm, n_tokens, lw.ffn_gate_up, &lw.ffn_gate_up_bias, gu.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *row = gu.data() + static_cast<size_t>(t) * 2u * d_ff;
				float *dst = gate.data() + static_cast<size_t>(t) * d_ff;
				if (cfg_.ffn_act == FfnActivation::GeGluTanh) {
					for (uint32_t j = 0u; j < d_ff; j++)
						dst[j] = gelu_tanh_f32(row[j]) * row[d_ff + j];
				} else {
					for (uint32_t j = 0u; j < d_ff; j++)
						dst[j] = clamp ? mla_swiglu(row[j], row[d_ff + j],
						                            cfg_.swiglu_limit)
						               : silu_f32(row[j]) * row[d_ff + j];
				}
			}
		} else {
			std::vector<float> up(n_ff);
			matmul(x_norm, n_tokens, lw.ffn_gate, &lw.ffn_gate_bias, gate.data());
			if (std::isfinite(lw.ffn_sparsity_std_mul)) {
				const float std_mul = lw.ffn_sparsity_std_mul;
				const double inv_dff = 1.0 / static_cast<double>(d_ff);
				for (uint32_t t = 0u; t < n_tokens; t++) {
					float *row = gate.data() + static_cast<size_t>(t) * d_ff;
					double sum = 0.0;
					for (uint32_t j = 0u; j < d_ff; j++)
						sum += static_cast<double>(row[j]);
					const double mean = sum * inv_dff;
					double var = 0.0;
					for (uint32_t j = 0u; j < d_ff; j++) {
						const double diff =
							static_cast<double>(row[j]) - mean;
						var += diff * diff;
					}
					const float cutoff = static_cast<float>(
						mean + std::sqrt(var * inv_dff) *
							       static_cast<double>(std_mul));
					for (uint32_t j = 0u; j < d_ff; j++) {
						const float v = row[j] - cutoff;
						row[j] = (v > 0.0f) ? v : 0.0f;
					}
				}
			}
			matmul(x_norm, n_tokens, lw.ffn_up, &lw.ffn_up_bias, up.data());
			if (cfg_.ffn_act == FfnActivation::GeGluTanh) {
				for (size_t i = 0; i < n_ff; i++)
					gate[i] = gelu_tanh_f32(gate[i]) * up[i];
			} else {
				for (size_t i = 0; i < n_ff; i++)
					gate[i] = clamp ? mla_swiglu(gate[i], up[i],
					                             cfg_.swiglu_limit)
					                : silu_f32(gate[i]) * up[i];
			}
		}
		matmul(gate.data(), n_tokens, lw.ffn_down, &lw.ffn_down_bias, out_ffn);
	}

	void run_moe_router(const CpuLayerWeights &lw,
			    const float *x_norm,
			    uint32_t n_tokens,
			    std::vector<int32_t> &exp_ids,
			    std::vector<float> &exp_weights) const
	{
		const uint32_t n_exp = cfg_.n_experts;
		const uint32_t top_k = cfg_.n_experts_used;

		const float *router_in = x_norm;
		std::vector<float> router_scaled;
		if (cfg_.moe_router_rms_scale) {
			const uint32_t d = cfg_.d_model;
			const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
			router_scaled.resize(static_cast<size_t>(n_tokens) * d);
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *src = x_norm + static_cast<size_t>(t) * d;
				float *dst = router_scaled.data() + static_cast<size_t>(t) * d;
				std::memcpy(dst, src, static_cast<size_t>(d) * sizeof(float));
				rmsnorm_vec_unit(dst, d, cfg_.rms_eps);
				for (uint32_t i = 0u; i < d; i++)
					dst[i] *= inv_sqrt_d * lw.router_scale[i];
			}
			router_in = router_scaled.data();
		}

		std::vector<float> logits(static_cast<size_t>(n_tokens) * n_exp);
		const std::vector<float> *pre_gate_bias =
			(cfg_.moe_router_bias_pre_gate && lw.router_bias.size() == n_exp)
				? &lw.router_bias
				: nullptr;
		matmul(router_in, n_tokens, lw.ffn_gate_inp, pre_gate_bias, logits.data());

		if (cfg_.uses_noaux_tc_router()) {
			/* DeepSeek / MiniMax-M2 routing: sigmoid + score-correction bias + group limit (noaux_tc) or V2 softmax. */
			exp_ids.resize(static_cast<size_t>(n_tokens) * top_k);
			exp_weights.resize(static_cast<size_t>(n_tokens) * top_k);
			const float *bias = (lw.router_bias.size() == n_exp) ? lw.router_bias.data() : nullptr;
			for (uint32_t t = 0; t < n_tokens; t++) {
				const float *lt = logits.data() + static_cast<size_t>(t) * n_exp;
				int32_t *ids = exp_ids.data() + static_cast<size_t>(t) * top_k;
				float *wts = exp_weights.data() + static_cast<size_t>(t) * top_k;
				if (cfg_.moe_router_sigmoid)
					mla_route_noaux_tc_cpu(lt, bias, n_exp, top_k, cfg_.n_group, cfg_.topk_group,
							       cfg_.norm_topk_prob, cfg_.routed_scaling_factor, ids, wts);
				else
					mla_route_softmax_cpu(lt, n_exp, top_k, cfg_.n_group, cfg_.topk_group,
							      cfg_.norm_topk_prob, cfg_.routed_scaling_factor, ids, wts);
			}
			return;
		}

		exp_ids.resize(static_cast<size_t>(n_tokens) * top_k);
		exp_weights.resize(static_cast<size_t>(n_tokens) * top_k);

		std::vector<std::pair<float, uint32_t>> probs(n_exp);
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *lt = logits.data() + static_cast<size_t>(t) * n_exp;
			if (cfg_.moe_router_sigmoid) {
				for (uint32_t e = 0; e < n_exp; e++)
					probs[e] = {lt[e], e};
				std::partial_sort(probs.begin(),
				                  probs.begin() + static_cast<ptrdiff_t>(top_k),
				                  probs.end(), [](const auto &a, const auto &b) {
							  if (a.first != b.first)
								  return a.first > b.first;
							  return a.second < b.second;
						  });
				float top_sum = 0.0f;
				for (uint32_t k = 0; k < top_k; k++) {
					probs[k].first = sigmoid_f32(probs[k].first);
					top_sum += probs[k].first;
				}
				const float norm_scale =
					(cfg_.norm_topk_prob && top_sum > 0.0f)
						? (cfg_.expert_weights_scale / top_sum)
						: cfg_.expert_weights_scale;
				for (uint32_t k = 0; k < top_k; k++) {
					exp_ids[static_cast<size_t>(t) * top_k + k] =
						static_cast<int32_t>(probs[k].second);
					exp_weights[static_cast<size_t>(t) * top_k + k] =
						probs[k].first * norm_scale;
				}
				continue;
			}
			if (cfg_.moe_softmax_after_topk) {
				for (uint32_t e = 0; e < n_exp; e++)
					probs[e] = {lt[e], e};
				std::partial_sort(probs.begin(),
				                  probs.begin() + static_cast<ptrdiff_t>(top_k),
				                  probs.end(), [](const auto &a, const auto &b) {
							  if (a.first != b.first)
								  return a.first > b.first;
							  return a.second < b.second;
						  });
				float max_k = -std::numeric_limits<float>::infinity();
				for (uint32_t k = 0; k < top_k; k++) {
					if (probs[k].first > max_k)
						max_k = probs[k].first;
				}
				float sum_k = 0.0f;
				for (uint32_t k = 0; k < top_k; k++) {
					probs[k].first = std::expf(probs[k].first - max_k);
					sum_k += probs[k].first;
				}
				const float inv_k =
					(sum_k > 0.0f) ? (cfg_.expert_weights_scale / sum_k) : 0.0f;
				for (uint32_t k = 0; k < top_k; k++) {
					exp_ids[static_cast<size_t>(t) * top_k + k] =
						static_cast<int32_t>(probs[k].second);
					exp_weights[static_cast<size_t>(t) * top_k + k] =
						probs[k].first * inv_k;
				}
				continue;
			}

			float max_l = -std::numeric_limits<float>::infinity();
			for (uint32_t e = 0; e < n_exp; e++) {
				if (lt[e] > max_l)
					max_l = lt[e];
			}
			float sum_p = 0.0f;
			for (uint32_t e = 0; e < n_exp; e++) {
				const float p = std::expf(lt[e] - max_l);
				probs[e] = {p, e};
				sum_p += p;
			}
			const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
			for (uint32_t e = 0; e < n_exp; e++)
				probs[e].first *= inv_sum;

			std::partial_sort(probs.begin(),
					  probs.begin() + static_cast<ptrdiff_t>(top_k),
					  probs.end(),
					  [](const auto &a, const auto &b) {
						  if (a.first != b.first)
							  return a.first > b.first;
						  return a.second < b.second;
					  });

			float top_sum = 0.0f;
			for (uint32_t k = 0; k < top_k; k++)
				top_sum += probs[k].first;
			const float norm_scale = (cfg_.expert_weights_norm && top_sum > 0.0f)
							 ? (cfg_.expert_weights_scale / top_sum)
							 : cfg_.expert_weights_scale;

			for (uint32_t k = 0; k < top_k; k++) {
				const uint32_t eid = probs[k].second;
				exp_ids[static_cast<size_t>(t) * top_k + k] =
					static_cast<int32_t>(eid);
				float wt = probs[k].first * norm_scale;
				if (eid < lw.per_expert_scale.size())
					wt *= lw.per_expert_scale[eid];
				exp_weights[static_cast<size_t>(t) * top_k + k] = wt;
			}
		}
	}

	void run_moe_routed_subset(const CpuLayerWeights &lw,
				   const float *x_norm,
				   uint32_t n_tokens,
				   const int32_t *exp_ids,
				   const float *exp_weights,
				   uint32_t own_start,
				   uint32_t own_end,
				   float *out_acc) const
	{
		const uint32_t d        = cfg_.d_model;
		const uint32_t d_in = (lw.moe_latent_dim > 0u) ? lw.moe_latent_dim : d;
		const uint32_t top_k    = cfg_.n_experts_used;
		const uint32_t d_ff_exp = lw.d_ff_expert;

		std::vector<float> x_lat;
		std::vector<float> lat_acc;
		const float *exp_in = x_norm;
		float *exp_acc = out_acc;
		if (lw.moe_latent_dim > 0u) {
			x_lat.resize(static_cast<size_t>(n_tokens) * d_in);
			matmul(x_norm, n_tokens, lw.ffn_latent_down,
			       lw.ffn_latent_down_bias.empty() ? nullptr : &lw.ffn_latent_down_bias,
			       x_lat.data());
			lat_acc.assign(static_cast<size_t>(n_tokens) * d_in, 0.0f);
			exp_in = x_lat.data();
			exp_acc = lat_acc.data();
		}

		std::vector<float> gate(d_ff_exp);
		std::vector<float> up(d_ff_exp);
		std::vector<float> gate_up;
		if (!lw.moe_non_gated && lw.fused_gate_up_exps && cfg_.moe_gate_up_interleaved)
			gate_up.resize(static_cast<size_t>(2u) * d_ff_exp);
		std::vector<float> down(d_in);
		const bool use_gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu);
		const bool use_geglu_tanh = (cfg_.moe_ffn_act == FfnActivation::GeGluTanh);
		const bool has_gu_bias = (lw.ffn_gate_up_exps_bias.size() ==
		                          static_cast<size_t>(cfg_.n_experts) * 2u * d_ff_exp);
		const bool has_g_bias = (lw.ffn_gate_exps_bias.size() ==
		                         static_cast<size_t>(cfg_.n_experts) * d_ff_exp);
		const bool has_u_bias = (lw.ffn_up_exps_bias.size() ==
		                         static_cast<size_t>(cfg_.n_experts) * d_ff_exp);
		const bool has_d_bias = (lw.ffn_down_exps_bias.size() ==
		                         static_cast<size_t>(cfg_.n_experts) * d_in);

		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *xt = exp_in + static_cast<size_t>(t) * d_in;
			float *yt = exp_acc + static_cast<size_t>(t) * d_in;

			for (uint32_t k = 0; k < top_k; k++) {
				const int32_t eid_i = exp_ids[static_cast<size_t>(t) * top_k + k];
				if (eid_i < 0)
					continue;
				const uint32_t eid = static_cast<uint32_t>(eid_i);
				if (eid < own_start || eid >= own_end)
					continue;
				const float w = exp_weights[static_cast<size_t>(t) * top_k + k];

				if (lw.moe_non_gated) {
					TensorView wu = expert_slice_2d(lw.ffn_up_exps, eid);
					matmul(xt, 1u, wu, nullptr, gate.data());
					if (cfg_.moe_scale_input) {
						for (uint32_t i = 0u; i < d_ff_exp; i++)
							gate[i] *= w;
					}
					if (has_u_bias) {
						const float *bu =
							lw.ffn_up_exps_bias.data() +
							static_cast<size_t>(eid) * d_ff_exp;
						for (uint32_t i = 0u; i < d_ff_exp; i++)
							gate[i] += bu[i];
					}
					if (cfg_.moe_ffn_act == FfnActivation::ReLU2) {
						for (uint32_t i = 0u; i < d_ff_exp; i++)
							gate[i] = relu2_f32(gate[i]);
					} else if (cfg_.moe_ffn_act == FfnActivation::GeluExact) {
						for (uint32_t i = 0u; i < d_ff_exp; i++)
							gate[i] = encoder_gelu_exact(gate[i]);
					} else {
						for (uint32_t i = 0u; i < d_ff_exp; i++)
							gate[i] = gelu_tanh_f32(gate[i]);
					}
				} else if (lw.fused_gate_up_exps && cfg_.moe_gate_up_interleaved) {
					TensorView wgu = expert_slice_2d(lw.ffn_gate_up_exps, eid,
					                                 0u, 2u * d_ff_exp);
					matmul(xt, 1u, wgu, nullptr, gate_up.data());
					if (cfg_.moe_scale_input) {
						for (uint32_t r = 0u; r < 2u * d_ff_exp; r++)
							gate_up[r] *= w;
					}
					if (has_gu_bias) {
						const float *bgu =
							lw.ffn_gate_up_exps_bias.data() +
							static_cast<size_t>(eid) * 2u * d_ff_exp;
						for (uint32_t r = 0u; r < 2u * d_ff_exp; r++)
							gate_up[r] += bgu[r];
					}
					for (uint32_t i = 0u; i < d_ff_exp; i++) {
						const float g = gate_up[2u * i];
						const float u = gate_up[2u * i + 1u];
						gate[i] =
							use_gptoss_act
								? gpt_oss_swiglu_f32(
									  g, u, cfg_.swiglu_limit,
									  cfg_.swiglu_alpha,
									  cfg_.swiglu_up_bias)
								: (use_geglu_tanh
						                           ? (gelu_tanh_f32(g) * u)
						                           : ((cfg_.swiglu_limit >
						                               0.0f)
						                                      ? mla_swiglu(
												g,
												u,
												cfg_.swiglu_limit)
						                                      : silu_f32(
												g) *
						                                                u));
					}
				} else {
					TensorView wg, wu;
					if (lw.fused_gate_up_exps) {
						wg = expert_slice_2d(lw.ffn_gate_up_exps, eid, 0u,
						                     d_ff_exp);
						wu = expert_slice_2d(lw.ffn_gate_up_exps, eid,
						                     d_ff_exp, d_ff_exp);
					} else {
						wg = expert_slice_2d(lw.ffn_gate_exps, eid);
						wu = expert_slice_2d(lw.ffn_up_exps, eid);
					}
					matmul(xt, 1u, wg, nullptr, gate.data());
					matmul(xt, 1u, wu, nullptr, up.data());
					if (cfg_.moe_scale_input) {
						for (uint32_t i = 0u; i < d_ff_exp; i++) {
							gate[i] *= w;
							up[i] *= w;
						}
					}
					if (lw.fused_gate_up_exps && has_gu_bias) {
						const float *bgu =
							lw.ffn_gate_up_exps_bias.data() +
							static_cast<size_t>(eid) * 2u * d_ff_exp;
						for (uint32_t i = 0u; i < d_ff_exp; i++) {
							gate[i] += bgu[i];
							up[i] += bgu[d_ff_exp + i];
						}
					} else {
						if (has_g_bias) {
							const float *bg =
								lw.ffn_gate_exps_bias.data() +
								static_cast<size_t>(eid) * d_ff_exp;
							for (uint32_t i = 0u; i < d_ff_exp; i++)
								gate[i] += bg[i];
						}
						if (has_u_bias) {
							const float *bu =
								lw.ffn_up_exps_bias.data() +
								static_cast<size_t>(eid) * d_ff_exp;
							for (uint32_t i = 0u; i < d_ff_exp; i++)
								up[i] += bu[i];
						}
					}
					for (uint32_t i = 0u; i < d_ff_exp; i++) {
						const float g = gate[i];
						const float u = up[i];
						gate[i] =
							use_gptoss_act
								? gpt_oss_swiglu_f32(
									  g, u, cfg_.swiglu_limit,
									  cfg_.swiglu_alpha,
									  cfg_.swiglu_up_bias)
								: (use_geglu_tanh
						                           ? (gelu_tanh_f32(g) * u)
						                           : ((cfg_.swiglu_limit >
						                               0.0f)
						                                      ? mla_swiglu(
												g,
												u,
												cfg_.swiglu_limit)
						                                      : silu_f32(
												g) *
						                                                u));
					}
				}
				TensorView wd = expert_slice_2d(lw.ffn_down_exps, eid);
				matmul(gate.data(), 1u, wd, nullptr, down.data());
				if (has_d_bias) {
					const float *bd = lw.ffn_down_exps_bias.data() +
					                  static_cast<size_t>(eid) * d_in;
					for (uint32_t i = 0u; i < d_in; i++)
						down[i] += bd[i];
				}

				const float out_w = cfg_.moe_scale_input ? 1.0f : w;
				for (uint32_t i = 0u; i < d_in; i++)
					yt[i] += out_w * down[i];
			}
		}

		if (lw.moe_latent_dim > 0u) {
			std::vector<float> proj_out(static_cast<size_t>(n_tokens) * d);
			const std::vector<float> *up_bias =
				(!experts_only_ && !lw.ffn_latent_up_bias.empty())
					? &lw.ffn_latent_up_bias
					: nullptr;
			matmul(lat_acc.data(), n_tokens, lw.ffn_latent_up, up_bias,
			       proj_out.data());
			const size_t total = static_cast<size_t>(n_tokens) * d;
			for (size_t i = 0u; i < total; i++)
				out_acc[i] += proj_out[i];
		}
	}

	void accumulate_shared_expert(const CpuLayerWeights &lw,
				      const float *x_norm,
				      uint32_t n_tokens,
				      float *out_acc) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t d_ff_sh = lw.d_ff_shared;
		const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff_sh;

		std::vector<float> sg(n_ff);
		std::vector<float> sd(static_cast<size_t>(n_tokens) * d);

		if (lw.shared_non_gated) {
			matmul(x_norm, n_tokens, lw.ffn_up_shexp, nullptr, sg.data());
			if (cfg_.ffn_act == FfnActivation::ReLU2) {
				for (size_t i = 0u; i < n_ff; i++)
					sg[i] = relu2_f32(sg[i]);
			} else if (cfg_.ffn_act == FfnActivation::GeluExact) {
				for (size_t i = 0u; i < n_ff; i++)
					sg[i] = encoder_gelu_exact(sg[i]);
			} else {
				for (size_t i = 0u; i < n_ff; i++)
					sg[i] = gelu_tanh_f32(sg[i]);
			}
		} else {
			std::vector<float> su(n_ff);
			if (lw.has_fused_shexp_gu) {
				matmul_split_pair(x_norm, n_tokens, lw.ffn_gate_up_shexp, d_ff_sh,
				                  d_ff_sh, sg.data(), su.data());
			} else {
				matmul(x_norm, n_tokens, lw.ffn_gate_shexp, nullptr, sg.data());
				matmul(x_norm, n_tokens, lw.ffn_up_shexp, nullptr, su.data());
			}
			for (size_t i = 0; i < n_ff; i++)
				sg[i] = (cfg_.swiglu_limit > 0.0f)
				                ? mla_swiglu(sg[i], su[i], cfg_.swiglu_limit)
				                : silu_f32(sg[i]) * su[i];
		}
		matmul(sg.data(), n_tokens, lw.ffn_down_shexp, nullptr, sd.data());

		for (uint32_t t = 0; t < n_tokens; t++) {
			float scale = 1.0f;
			if (lw.ffn_gate_inp_shexp.size() == d) {
				const float *xt = x_norm + static_cast<size_t>(t) * d;
				float dot = 0.0f;
				for (uint32_t i = 0; i < d; i++)
					dot += xt[i] * lw.ffn_gate_inp_shexp[i];
				scale = sigmoid_f32(dot);
			}
			float *yt = out_acc + static_cast<size_t>(t) * d;
			const float *sdt = sd.data() + static_cast<size_t>(t) * d;
			for (uint32_t i = 0; i < d; i++)
				yt[i] += scale * sdt[i];
		}
	}

	void run_moe_ffn(const CpuLayerWeights &lw,
			 const float *x_norm,
			 uint32_t n_tokens,
			 uint32_t exp_start,
			 uint32_t exp_end,
			 float *out_ffn,
			 std::vector<int32_t> *exp_ids_out = nullptr,
			 std::vector<float> *exp_weights_out = nullptr) const
	{
		const uint32_t d = cfg_.d_model;
		std::memset(out_ffn, 0, static_cast<size_t>(n_tokens) * d * sizeof(float));

		std::vector<int32_t> exp_ids;
		std::vector<float> exp_weights;
		run_moe_router(lw, x_norm, n_tokens, exp_ids, exp_weights);

		run_moe_routed_subset(lw, x_norm, n_tokens,
				      exp_ids.data(), exp_weights.data(),
				      exp_start, exp_end, out_ffn);

		if (lw.has_shared_expert)
			accumulate_shared_expert(lw, x_norm, n_tokens, out_ffn);

		if (exp_ids_out)
			*exp_ids_out = std::move(exp_ids);
		if (exp_weights_out)
			*exp_weights_out = std::move(exp_weights);
	}

	/* ------------------------------------------------------------------ */
	/* Cinder Scope capture helpers                                       */
	/* ------------------------------------------------------------------ */

	static constexpr uint32_t kCpuScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	bool scope_active_for_step(uint32_t n_tokens, bool batched) const
	{
		if (!batched)
			return scope_plan_ != nullptr && scope_capture_ != nullptr &&
			       (scope_plan_->flags & kCpuScopeCaptureMask) != 0u && n_tokens > 0u;
		const size_t n = std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & kCpuScopeCaptureMask) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_writes(uint32_t n_tokens, bool batched) const
	{
		if (!batched)
			return scope_plan_ && scope_capture_ && (scope_plan_->flags & scope::kScopeCaptureWrites) != 0u;
		const size_t n = std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & scope::kScopeCaptureWrites) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_routing(uint32_t n_tokens, bool batched) const
	{
		if (!cfg_.is_moe() || cfg_.n_experts_used == 0u)
			return false;
		if (!batched)
			return scope_plan_ && scope_capture_ && (scope_plan_->flags & scope::kScopeCaptureRouting) != 0u;
		const size_t n = std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & scope::kScopeCaptureRouting) != 0u)
				return true;
		}
		return false;
	}

	bool scope_disable_lookup_slot() const
	{
		return scope_plan_ != nullptr && scope_plan_->disable_lookup;
	}

	bool scope_disable_lookup_item(uint32_t item_idx) const
	{
		return item_idx < scope_batch_plans_.size() &&
		       scope_batch_plans_[item_idx] != nullptr &&
		       scope_batch_plans_[item_idx]->disable_lookup;
	}

	void scope_apply_steering(uint32_t layer,
				  uint32_t pos_base,
				  const BatchItem *items,
				  uint32_t n_tokens,
				  bool batched)
	{
		if (n_tokens == 0u || layer >= cfg_.n_layers)
			return;
		const uint32_t d       = cfg_.d_model;
		const uint32_t mult    = std::max<uint32_t>(1u, cfg_.hc_mult);
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return;
		if (!batched) {
			if (!scope_plan_ || scope_plan_->steer_ops.empty())
				return;
			for (uint32_t t = 0u; t < n_tokens; t++) {
				scope::apply_steer_ops_cpu(scope_plan_->steer_ops, layer,
							   static_cast<int64_t>(pos_base) + static_cast<int64_t>(t),
							   d, mult,
							   hidden_.data() + static_cast<size_t>(t) * res_dim);
			}
			return;
		}
		if (!items)
			return;
		const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
		for (size_t i = 0u; i < n; i++) {
			const scope::ScopePlan *plan = scope_batch_plans_[i];
			if (!plan || plan->steer_ops.empty())
				continue;
			scope::apply_steer_ops_cpu(plan->steer_ops, layer,
						   static_cast<int64_t>(items[i].pos),
						   d, mult,
						   hidden_.data() + i * res_dim);
		}
	}

	void scope_prepare_capture(const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const
	{
		scope::prepare_capture(scope::transformer_capture_geometry(cfg_), plan, cap);
	}

	void scope_prepare_step(uint32_t n_tokens, bool batched) const
	{
		if (!batched) {
			if (scope_plan_ && scope_capture_)
				scope_prepare_capture(*scope_plan_, *scope_capture_);
			return;
		}
		const size_t n = std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i])
				scope_prepare_capture(*scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	template <typename Fn>
	void for_each_scope_token(uint32_t n_tokens, bool batched, Fn &&fn) const
	{
		if (n_tokens == 0u)
			return;
		if (!batched) {
			if (scope_plan_ && scope_capture_)
				fn(n_tokens - 1u, *scope_plan_, *scope_capture_);
			return;
		}
		const size_t n = std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i])
				fn(static_cast<uint32_t>(i), *scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	void scope_record_reads(uint32_t layer, const float *read_shares, uint32_t n_tokens, bool batched) const
	{
		if (!read_shares || !cfg_.has_mhc() || layer >= cfg_.n_layers)
			return;
		const uint32_t mult = cfg_.hc_mult;
		for_each_scope_token(n_tokens, batched, [&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != mult)
				return;
			const size_t dst_off = static_cast<size_t>(layer) * mult;
			if (dst_off + mult > cap.reads.size())
				return;
			std::memcpy(cap.reads.data() + dst_off,
				    read_shares + static_cast<size_t>(t) * mult,
				    static_cast<size_t>(mult) * sizeof(float));
		});
	}

	void scope_record_routing(uint32_t layer,
				  const std::vector<int32_t> &exp_ids,
				  const std::vector<float> &exp_weights,
				  uint32_t n_tokens,
				  bool batched) const
	{
		const uint32_t moe_idx = cfg_.moe_layer_index(layer);
		if (moe_idx == 0xFFFFFFFFu)
			return;

		const uint32_t top_k = cfg_.n_experts_used;
		for_each_scope_token(n_tokens, batched,
		                     [&](uint32_t t, const scope::ScopePlan &plan,
		                         scope::ScopeStepCapture &cap) {
					     if ((plan.flags & scope::kScopeCaptureRouting) == 0u)
						     return;
					     const size_t src_off = static_cast<size_t>(t) * top_k;
					     if (src_off + top_k > exp_ids.size() ||
			                         src_off + top_k > exp_weights.size())
						     return;
					     scope::record_routing(
						     moe_idx, top_k, exp_ids.data() + src_off,
						     exp_weights.data() + src_off, cap);
				     });
	}

	void scope_record_writes_and_lens(uint32_t layer,
					  const std::vector<float> &h_before,
					  uint32_t n_tokens,
					  bool batched) const
	{
		if (layer >= cfg_.n_layers)
			return;
		const uint32_t d       = cfg_.d_model;
		const uint32_t mult    = std::max<uint32_t>(1u, cfg_.hc_mult);
		const uint32_t res_dim = cfg_.residual_dim();
		for_each_scope_token(
			n_tokens, batched,
			[&](uint32_t t, const scope::ScopePlan &plan,
		            scope::ScopeStepCapture &cap) {
				const float *after =
					hidden_.data() + static_cast<size_t>(t) * res_dim;
				const float *before =
					(h_before.size() >= static_cast<size_t>(t + 1u) * res_dim)
						? (h_before.data() +
			                           static_cast<size_t>(t) * res_dim)
						: nullptr;
				scope::record_writes_and_lens_row(layer, d, mult,
			                                          /*reset_delta_from_zero=*/false,
			                                          before, after, plan, cap);
			});
	}

	ModelConfig cfg_;
	uint32_t    layer_start_  = 0u;
	uint32_t    layer_end_    = 0u;
	uint32_t    exp_start_    = 0u;
	uint32_t    exp_end_      = 0u;
	bool        experts_only_ = false;
	uint32_t    max_seq_len_  = 0u;
	bool        has_embed_    = false;

	/* Multimodal vision: 3D MRoPE axis LUT, per-slot decode offsets and transient chunk inputs. */
	struct DeepStackEntry {
		std::vector<uint32_t> rows;
		std::vector<float>    emb; /* [rows.size(), d_model] */
	};
	std::vector<uint8_t>                          mrope_axis_lut_;
	std::vector<int32_t>                          slot_mrope_delta_;
	std::vector<int32_t>                          pending_mrope_pos_;
	std::vector<uint32_t> pending_bidir_max_k_;
	std::unordered_map<uint32_t, DeepStackEntry>  pending_deepstack_;
	bool        has_head_     = false;

	/* Zero-replay recurrent history ring config */
	bool        recurrent_history_enabled_ = false;
	uint32_t    recurrent_history_slots_   = 0u;

	/* Core weights */
	TensorView                               token_embd_;
	TensorView position_embd_;
	TensorView token_type_embd_;
	bool has_position_embd_ = false;
	bool has_token_type_embd_ = false;
	std::vector<float> token_embd_norm_w_;
	std::vector<float> token_embd_norm_b_;
	TensorView                               lm_head_;
	bool has_lm_head_ = false;
	std::vector<float>                       output_norm_w_;
	std::vector<float> output_norm_b_;
	CpuHcBlock                               output_hc_head_;
	std::vector<CpuLayerWeights>             layers_;
	std::vector<CpuPagedKvLayer>             paged_kv_layers_;
	BackendStateCoordinator                  state_coord_;
	std::vector<std::vector<CpuLayerState>>  slot_states_;
	std::vector<float>                       hidden_;
	std::vector<float>                       mla_inv_freq_; /* RoPE pair frequencies of the MLA rotary branch */
	std::vector<float> rope_inv_freq_;       /* Generalized RoPE inv_freq [rotary_dim / 2] */
	std::vector<float> rope_inv_freq_local_; /* Optional SWA-local RoPE inv_freq */
	float rope_mscale_ = 1.0f;               /* YaRN cos/sin magnitude scale */

	/* PLE shared table (single or sharded, pre-validated) & per-slot token history */
	PleShardedTable                                ple_table_;
	std::vector<std::vector<std::vector<uint8_t>>> ple_table_shard_scratch_;
	bool                              has_ple_embd_ = false;
	float                             ple_scale_    = 1.0f;
	std::vector<std::vector<int32_t>> slot_ple_tok_hist_;

	/* Gemma 4 / 3n stateless token PLE (host-resident table + per-layer projection) */
	bool has_gemma4_ple_ = false;
	TensorView gemma4_ple_tok_embd_;
	TensorView gemma4_ple_host_embed_;
	std::vector<TensorView> gemma4_ple_model_proj_layers_;
	std::vector<float> gemma4_ple_proj_norm_w_;
	std::vector<float> gemma4_ple_cur_; /* [n_tokens, layers_.size(), gemma4_ple_dim] */

	/* Gemma 3n AltUp global projections ([altup_num_inputs - 1] views of [d_model, d_model]) */
	bool has_altup_ = false;
	std::vector<TensorView> altup_proj_;
	std::vector<TensorView> altup_unembd_proj_;

	/* Expert-split staged scratch */
	uint32_t             split_layer_    = 0xFFFFFFFFu;
	uint32_t             split_n_tokens_ = 0u;
	std::vector<float>   split_x_norm_;
	std::vector<float>   split_ffn_inject_;
	std::vector<int32_t> split_exp_ids_;
	std::vector<float>   split_exp_weights_;
	std::vector<float>   split_local_out_;
	bool                 split_batched_ = false;
	uint32_t               split_pos_ = 0u;
	std::vector<BatchItem> split_batch_items_;
	std::vector<float>   split_pre_hidden_;

	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan                 *scope_plan_    = nullptr;
	scope::ScopeStepCapture                *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *>   scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *>  scope_batch_captures_;

	/* Native MTP (nextn) weights & state */
	bool                 has_mtp_         = false;
	bool                 mtp_has_hc_head_ = false;
	TensorView           mtp_eh_proj_;
	std::vector<float>   mtp_enorm_w_;
	std::vector<float>   mtp_hnorm_w_;
	std::vector<float>   mtp_shared_head_norm_w_;
	CpuHcBlock           mtp_hc_head_;
	CpuLayerWeights      mtp_layer_;
	CpuLayerState        mtp_state_;
	std::vector<float>   h_nextn_;
	uint32_t             h_nextn_tokens_ = 0u;
	std::vector<float>   mtp_h_nextn_;

	/* DFlash2 drafter: CPU reference runner, tap staging of the last slot-0 forward and the committed context */
	DFlash2CpuRunner      dflash2_runner_;
	bool                  dflash2_target_embed_ = false; /* no embed_tokens in the checkpoint: embed with token_embd_ */
	bool                  dflash2_target_head_  = false; /* no lm_head in the checkpoint: project with the target's */
	std::vector<uint32_t> tap_layer_ids_;                /* active tap layers (empty = capture off) */
	std::vector<float>    tap_stage_;                    /* [tap_stage_rows_, n_taps * d_model] of the last captured call */
	uint32_t              tap_stage_rows_ = 0u;
	uint32_t              tap_stage_pos_  = 0u;          /* absolute position of staged row 0 */
	std::vector<float>    tap_pending_;                  /* committed rows the runner has not consumed yet */
	size_t                tap_pending_rows_ = 0u;

	/* Runtime LoRA adapters (format-agnostic over base weights) */
	struct CpuLoraTarget {
		const TensorView *base_weight = nullptr;
		LoraSlotKey base_key{};
		uint32_t in_dim = 0u;
		uint32_t out_dim = 0u;
		uint32_t out_offset = 0u;
		uint32_t rank = 0u;
		float base_scale = 1.0f;
		std::vector<float> a_f32;
		std::vector<float> b_f32;
	};
	struct CpuLoraAdapter {
		std::vector<CpuLoraTarget> targets;
	};
	struct ActiveCpuLoraEntry {
		const CpuLoraTarget *target = nullptr;
		float eff_scale = 1.0f;
	};
	std::unordered_map<uint32_t, CpuLoraAdapter> lora_adapters_;
	std::vector<ActiveLoraBinding> active_lora_bindings_;
	std::unordered_map<const TensorView *, std::vector<ActiveCpuLoraEntry>>
		active_lora_by_weight_;
	uint64_t              dflash2_origin_   = 0u;        /* absolute position of the runner's context row 0 */
	uint64_t              dflash2_next_pos_ = 0u;        /* absolute position of the next row to commit */

	/* EAGLE-3 multi-layer feature-fusion drafter */
	Eagle3CpuRunner       eagle3_runner_;
	bool                  eagle3_target_embed_ = false;
	bool                  eagle3_target_head_  = false;
	uint64_t              eagle3_origin_       = 0u;
	uint64_t              eagle3_next_pos_     = 0u;

	class SidecarHost final : public SidecarDrafterHost
	{
	public:
		explicit SidecarHost(CpuRefBackend &owner) : owner_(owner) {}

		int load(SidecarDrafterKind kind, const std::string &dir,
		         std::string *err = nullptr) override
		{
			return (kind == SidecarDrafterKind::DFlash2)
			               ? owner_.load_dflash2_drafter(dir, err)
			               : owner_.load_eagle3_drafter(dir, err);
		}

		bool has_loaded(SidecarDrafterKind kind) const override
		{
			return (kind == SidecarDrafterKind::DFlash2)
			               ? owner_.dflash2_runner_.is_initialized()
			               : owner_.eagle3_runner_.is_initialized();
		}

		uint32_t max_draft_tokens() const override
		{
			const uint32_t b = owner_.dflash2_block_size();
			return (b > 1u) ? (b - 1u) : 0u;
		}

		uint32_t block_size() const override
		{
			return owner_.dflash2_block_size();
		}

		int propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
		            SidecarDraftResult &out, bool want_logits = false,
		            std::string *err = nullptr) override
		{
			out.tokens.clear();
			out.logits.clear();
			if (owner_.dflash2_runner_.is_initialized()) {
				return owner_.run_dflash2_draft_block(
					anchor_token, pos, max_drafts, out.tokens,
					want_logits ? &out.logits : nullptr, err);
			}
			if (owner_.eagle3_runner_.is_initialized()) {
				return owner_.run_eagle3_draft_chain(
					anchor_token, pos, max_drafts, out.tokens,
					want_logits ? &out.logits : nullptr, err);
			}
			if (err)
				*err = "no sidecar drafter is loaded";
			return -ENOTSUP;
		}

		int commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted) override
		{
			if (n_accepted > owner_.tap_stage_rows_)
				return -EINVAL;
			if (n_accepted == 0u) {
				owner_.tap_stage_rows_ = 0u;
				return 0;
			}
			if (owner_.dflash2_runner_.is_initialized())
				return owner_.commit_dflash2_taps(n_accepted);
			if (owner_.eagle3_runner_.is_initialized())
				return owner_.commit_eagle3_taps(accepted_tokens, n_accepted);
			return -ENOTSUP;
		}

		int rollback_kv(size_t new_kv_len, std::string *err = nullptr) override
		{
			if (owner_.dflash2_runner_.is_initialized())
				return owner_.rollback_dflash2_kv(new_kv_len, err);
			if (owner_.eagle3_runner_.is_initialized())
				return owner_.rollback_eagle3_kv(new_kv_len, err);
			owner_.tap_stage_rows_ = 0u;
			return 0;
		}

		int reset_state() override
		{
			if (owner_.dflash2_runner_.is_initialized())
				return owner_.reset_dflash2_state();
			if (owner_.eagle3_runner_.is_initialized())
				return owner_.reset_eagle3_state();
			owner_.tap_stage_rows_ = 0u;
			return 0;
		}

	private:
		CpuRefBackend &owner_;
	};
	SidecarHost sidecar_host_{*this};

	std::unique_ptr<SimplePool> pool_;

	/* Owned buffers for materialized MLX safetensors weights */
	mutable std::deque<std::vector<uint8_t>>                      owned_blobs_;
	mutable std::deque<TensorView>                                materialized_views_;
	mutable std::unordered_map<const TensorView *, const TensorView *> resolved_cache_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_cpu_backend()
{
	return std::make_unique<CpuRefBackend>();
}

} /* namespace cinder */
