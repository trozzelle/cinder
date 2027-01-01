/*
 * Cinder: backend/cpu/internal/cpu_backend_impl.h
 *
 * Private shared declarations for the CPU reference backend.
 * Never include outside src/backend/cpu/.
 */
#ifndef CINDER_BACKEND_CPU_INTERNAL_CPU_BACKEND_IMPL_H
#define CINDER_BACKEND_CPU_INTERNAL_CPU_BACKEND_IMPL_H

#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "backend/common/sidecar_host.h"
#include "base/cpu_parallel.h"
#include "core/engine_options.h"
#include "core/kv_types.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "formats/lora.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"

#include <macrdna/metal.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::cpu_internal
{

class CpuSidecarHost;

struct CpuHcBlock {
	std::vector<float> norm_w; /* [hc_mult * d_model] */
	TensorView down;           /* [hc_mult * d_model, low_rank] */
	TensorView up;             /* [low_rank, hc_mult * d_model] */
	TensorView inject;         /* [hc_mult * d_model, hc_mult] (unused on head) */
	TensorView down_inject;    /* fused [hc_mult * d_model, low_rank + hc_mult] */
	uint32_t low_rank = 0u;
	bool is_fused = false;
	bool has_inject = false;
};

/* GLM-5.3 generalized mHC parameters of one sub-layer. */
struct CpuGlm5Hc {
	std::vector<float> fn;   /* [(2 + hc) * hc][hc * d_model] */
	std::vector<float> base; /* [(2 + hc) * hc] */
	float scale[3] = {1.0f, 1.0f, 1.0f};
};

struct CpuLayerWeights {
	LayerKind kind = LayerKind::FullAttention;
	bool uses_mhc = false;
	bool is_moe = false;
	bool has_ple = false;
	uint32_t ple_idx = 0u; /* index into cfg.ple_layers */
	bool has_qsa = false;
	uint32_t qsa_kpool = 0u;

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
	TensorView ple_key;                /* [ple_n_heads * ple_head_dim, hc_mult * d_model] */
	TensorView ple_value;              /* [ple_n_heads * ple_head_dim, d_model] */
	std::vector<float> ple_norm_key;   /* [hc_mult * d_model] */
	std::vector<float> ple_norm_query; /* [hc_mult * d_model] */
	std::vector<float> ple_norm_conv;  /* [hc_mult * d_model] */
	std::vector<float> ple_conv1d_w;   /* [hc_mult * d_model, ple_conv_kernel] */

	/* FullAttention weights */
	TensorView attn_q;
	TensorView attn_k;
	TensorView attn_v;
	TensorView attn_output;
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
	bool has_output_gate = false;

	/* MLA attention (cfg.arch == DeepSeekMla): replaces the FullAttention projections above */
	bool is_mla = false;
	bool mla_q_lora = false;
	TensorView mla_q;                   /* direct Q: [d_model, n_heads * qk_head_dim] */
	TensorView mla_q_a;                 /* [d_model, q_lora_rank] */
	TensorView mla_q_b;                 /* [q_lora_rank, n_heads * qk_head_dim] */
	TensorView mla_kv_a;                /* [d_model, kv_lora_rank + rope] */
	std::vector<float> mla_q_a_norm_w;  /* [q_lora_rank] */
	std::vector<float> mla_kv_a_norm_w; /* [kv_lora_rank] */
	std::vector<float> mla_q_bias;
	std::vector<float> mla_q_a_bias;
	std::vector<float> mla_kv_a_bias;
	std::vector<float> mla_w_uk; /* [n_heads][qk_nope][kv_lora], dequantized at load */
	std::vector<float> mla_w_uv; /* [n_heads][v_head][kv_lora], dequantized at load */

	/* QSA indexer weights (when has_qsa) */
	TensorView indexer_q_proj;  /* [d_model, indexer_n_heads * indexer_head_dim] */
	TensorView indexer_k_proj;  /* [d_model, indexer_head_dim] */
	TensorView indexer_qk_proj; /* fused fallback for non-row-sliceable formats */
	bool has_fused_idx_qk = false;
	std::vector<float> indexer_q_norm; /* [indexer_head_dim] */
	std::vector<float> indexer_k_norm; /* [indexer_head_dim] */

	/* LinearAttention (Qwen3.5/3.6/3.8 Gated DeltaNet) & Mamba-2 (kind == Mamba2) weights */
	TensorView attn_qkv;
	TensorView attn_gate;
	TensorView attn_qkvz; /* fused fallback for non-row-sliceable formats */
	bool has_fused_qkvz = false;
	TensorView ssm_alpha;
	TensorView ssm_beta;
	TensorView ssm_ba; /* fused [beta | alpha] fallback for non-row-sliceable formats */
	bool has_fused_ba = false;
	TensorView ssm_out;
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
	TensorView kda_f_a;             /* decay gate: [d_model, head_dim] */
	TensorView kda_f_b;             /* [head_dim, width] */
	TensorView kda_g_a;             /* output gate: [d_model, head_dim] */
	TensorView kda_g_b;             /* [head_dim, width] */
	TensorView kda_b;               /* [d_model, num_heads] */
	std::vector<float> kda_conv;    /* [3 * width][conv_kernel]: q, k, v channels */
	std::vector<float> kda_a_log;   /* [num_heads] */
	std::vector<float> kda_dt_bias; /* [width] */
	std::vector<float> kda_o_norm;  /* [head_dim] */

	/* DSA indexer (kind == DsaMla) */
	TensorView dsa_wq_b;             /* [q_lora_rank, n_heads * head_dim] */
	TensorView dsa_wk;               /* [d_model, head_dim] */
	TensorView dsa_wproj;            /* [d_model, n_heads] */
	TensorView dsa_gate;             /* key-pool gate: [d_model, head_dim] */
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
	TensorView ffn_gate_inp; /* [d_model, n_experts] */
	std::vector<float>
		router_bias;         /* [n_experts] noaux_tc score correction; empty when absent */
	TensorView ffn_gate_exps;    /* [d_in, d_ff_expert, n_experts] */
	TensorView ffn_up_exps;      /* [d_in, d_ff_expert, n_experts] */
	TensorView ffn_gate_up_exps; /* [d_in, 2 * d_ff_expert, n_experts] */
	bool fused_gate_up_exps = false;
	bool moe_non_gated = false; /* true: 2-matrix up + down (ReLU^2) */
	TensorView ffn_down_exps;   /* [d_ff_expert, d_in, n_experts] */
	uint32_t d_ff_expert = 0u;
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
	bool has_shared_expert = false;
	bool shared_non_gated = false;
	std::vector<float> ffn_gate_inp_shexp; /* [d_model] */
	TensorView ffn_gate_shexp;             /* [d_model, d_ff_shared] */
	TensorView ffn_up_shexp;               /* [d_model, d_ff_shared] */
	TensorView ffn_gate_up_shexp;          /* fused fallback for non-row-sliceable formats */
	bool has_fused_shexp_gu = false;
	TensorView ffn_down_shexp; /* [d_ff_shared, d_model] */
	uint32_t d_ff_shared = 0u;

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
	std::vector<float> dsa_idx;  /* [max_seq_len][2 * head_dim] */
	std::vector<float> dsa_pool; /* [max_seq_len / kpool + 1][head_dim] */
	uint32_t dsa_pooled = 0u;    /* leading complete blocks of dsa_pool that are current */

	/* LinearAttention / KDA rolling conv1d (FP32) + DeltaNet/KDA S state (FP32 or BF16 bytes) */
	std::vector<float> conv_state; /* [ssm_qkv_dim, ssm_conv_kernel - 1] */
	std::vector<uint8_t> delta_s;  /* recurrent_state_bytes(live_fmt, s_elems) */
	std::vector<float> snap_conv_state;
	std::vector<uint8_t> snap_delta_s;

	/* PLE dilated causal conv1d rolling state */
	std::vector<float> ple_conv_state; /* [hc_dim, (ple_conv_kernel - 1) * ple_ngram_size] */
	std::vector<float> snap_ple_conv_state;

	/* Zero-replay per-token recurrent state ring (K + 1 slots) */
	std::vector<std::vector<float>> hist_conv_state;
	std::vector<std::vector<uint8_t>> hist_delta_s;
	std::vector<std::vector<float>> hist_ple_conv;
	uint32_t hist_ssm_cursor = 0u;
	uint32_t hist_ple_cursor = 0u;
};

class CpuRefBackend final : public ComputeBackend,
			    private DeviceStateAdapter,
			    private ScopeCapability,
			    private LoraCapability
{
	friend class CpuSidecarHost;

public:
	CpuRefBackend();
	~CpuRefBackend() override;
	BackendKind kind() const override;
	std::string device_name() const override;
	ScopeCapability *scope_capability() override;
	LoraCapability *lora_capability() override;
	int load_model(const ModelStore &store, const ModelConfig &cfg, uint32_t layer_start,
	               uint32_t layer_end, bool load_embed, bool load_head,
	               const ExpertSlice &slice = {}) override;
	int alloc_state_paged(const KvPoolConfig &cfg) override;
	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override;
	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override;
	uint32_t count_matching_prefix_blocks(const int32_t *token_ids,
	                                      uint32_t n_tokens) const override;
	int match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
	                                uint32_t n_tokens, uint32_t &matched_tokens_out) override;
	int commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
	                          uint32_t pos_start, uint32_t n_tokens) override;
	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override;
	int grow_kv_pool(uint32_t new_num_blocks) override;
	KvPoolStats kv_pool_stats() const override;
	bool is_portable_pure_kv() const override;
	uint32_t max_slots() const override;
	void reset_slot(uint32_t slot_id) override;
	void reset_state() override;
	int snapshot_recurrent_state() override;
	int rollback_recurrent_state() override;
	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override;
	int commit_recurrent_slot(uint32_t slot_idx) override;
	int set_ple_tokens_slot(uint32_t slot_id, const int32_t *token_ids, uint32_t pos,
	                        uint32_t n_tokens) override;
	int set_ple_tokens_batched(const BatchItem *items, const int32_t *token_ids,
	                           uint32_t n_items) override;
	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override;
	int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                            uint32_t n_tokens) override;
	int inject_token_embeddings(uint32_t n_tokens, const uint32_t *row_indices,
	                            const float *embeddings, uint32_t n_rows) override;
	int set_deepstack_embeddings(uint32_t layer, uint32_t n_tokens, const uint32_t *row_indices,
	                             const float *embeddings, uint32_t n_rows) override;
	int set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens) override;
	int set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens) override;
	void set_slot_mrope_delta(uint32_t slot_id, int32_t delta) override;
	int32_t slot_mrope_delta(uint32_t slot_id) const override;
	int run_layer_range_slot(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
	                         uint32_t pos, uint32_t n_tokens) override;
	int run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
	                            const BatchItem *items, uint32_t n_items) override;
	int run_layer_range_verify_batched(uint32_t layer_start, uint32_t layer_end,
	                                   const BatchItem *items, uint32_t n_items) override;
	int run_layer_range_batched_impl(uint32_t layer_start, uint32_t layer_end,
	                                 const BatchItem *items, uint32_t n_items,
	                                 bool allow_verify_runs);
	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
	                           float *logits_out) override;
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override;
	void set_scope_context(const scope::ScopePlan *plan,
	                       scope::ScopeStepCapture *capture) override;
	void set_scope_context_batched(const scope::ScopePlan *const *plans,
	                               scope::ScopeStepCapture *const *captures,
	                               uint32_t n_items) override;
	int collapse_hc_hidden(const float *res_rows, uint32_t n_rows, float *d_model_out) override;
	int project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
	                             float *logits_out) override;
	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override;
	SidecarDrafterHost *sidecar_drafter_host() override;
	bool tap_stage_begin(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
	                     uint32_t pos, uint32_t n_tokens);
	int tap_layers_supported(const std::vector<uint32_t> &ids,
	                         std::string *why = nullptr) const;
	void tap_stage_store(size_t k, const float *rows, uint32_t n_tokens);
	void tap_stage_capture(uint32_t layer, uint32_t n_tokens);
	void tap_stage_capture_mixed(uint32_t layer, const float *x_norm, uint32_t n_tokens);
	int write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                           uint32_t n_tokens, bool wire_f32) override;
	int read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                            uint32_t n_tokens, bool wire_f32) override;
	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override;
	int export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override;
	int import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override;
	int capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len, uint32_t mtp_seq_len,
	                                StateSnapshot &out) override;
	int restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                uint32_t restore_seq_len = 0u,
	                                uint32_t skip_kv_blocks = 0u) override;
	int restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                       uint32_t restore_seq_len = 0u,
	                                       uint32_t skip_kv_blocks = 0u) override;
	int run_layer_split_moe_begin_slot(uint32_t layer, uint32_t slot_id, uint32_t pos,
	                                   uint32_t n_tokens, uint32_t remote_exp_start,
	                                   uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	                                   size_t in_offset, size_t route_offset, bool wire_f32,
	                                   uint32_t *out_remote_active) override;
	int run_layer_split_moe_begin_batched(uint32_t layer, const BatchItem *items,
	                                      uint32_t n_items, uint32_t remote_exp_start,
	                                      uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	                                      size_t in_offset, size_t route_offset, bool wire_f32,
	                                      uint32_t *out_remote_active) override;
	int run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens) override;
	int run_layer_split_moe_finish(uint32_t layer, uint32_t n_tokens,
	                               macrdna_metal_buf_t *shared, size_t out_offset,
	                               bool has_remote, bool wire_f32) override;
	int run_moe_experts_from_shared(uint32_t layer, uint32_t n_tokens,
	                                macrdna_metal_buf_t *shared, size_t in_offset,
	                                size_t route_offset, size_t out_offset,
	                                bool wire_f32) override;
	int export_mtp_hidden(macrdna_metal_buf_t *shared, size_t byte_offset, uint32_t n_tokens,
	                      bool wire_f32) override;
	int run_mtp_step(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
	                 macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
	                 float *logits_out) override;
	int run_mtp_step_glm5(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
	                      macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
	                      float *logits_out);
	int sync() override;

private:
	static constexpr uint32_t kCpuScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	int32_t ple_fill_token() const;
	int alloc_device_state(const DeviceStateAllocPlan &plan,
	                       const KvBlockPool & /*initial_pool*/) override;
	int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
	                 size_t new_v_pool_bytes) override;
	void reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/) override;
	void reset_all_non_kv() override;
	int transfer_batch(const StateTransferBatch &batch) override;
	void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
	                         std::vector<int32_t> &out) const override;
	void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
	                         const std::vector<int32_t> &tokens) override;
	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const;
	int validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
	                            uint32_t n_tokens) const;
	void reset_mtp_state();
	int run_layer_attn_slot(size_t idx, uint32_t slot_id, uint32_t pos, uint32_t n_tokens,
	                        std::vector<float> &x_norm, std::vector<float> &block_out,
	                        std::vector<float> &attn_inject, float *read_shares_out = nullptr,
	                        bool tap_capture = false);
	int run_layer_attn_batched(size_t idx, const BatchItem *items, uint32_t n_items,
	                           std::vector<float> &x_norm, std::vector<float> &block_out,
	                           std::vector<float> &attn_inject,
	                           float *read_shares_out = nullptr);
	[[nodiscard]] int run_layer_post_attn_and_ffn(uint32_t layer, const CpuLayerWeights &lw,
	                                              uint32_t n_tokens, bool batched,
	                                              std::vector<float> &x_norm,
	                                              std::vector<float> &block_out,
	                                              std::vector<float> &inject);
	int compute_gemma4_ple_tokens(const int32_t *token_ids, uint32_t n_tokens, bool batched);
	void altup_expand_rows(float *res_buf, uint32_t n_tokens) const;
	void altup_unembed_rows(const float *res_buf, uint32_t n_tokens, float *out_rows) const;
	void altup_compute_modalities(const CpuLayerWeights &lw, const float *x, uint32_t n_tokens,
	                              std::vector<float> &modalities_out) const;
	int run_gemma3n_layer(size_t idx, uint32_t slot_id, uint32_t pos, const BatchItem *items,
	                      uint32_t n_tokens, bool batched, std::vector<float> &x_norm,
	                      std::vector<float> &block_out);
	void apply_gemma4_ple_layer(size_t local_idx, const CpuLayerWeights &lw, uint32_t n_tokens,
	                            bool batched);
	int validate_split_moe_shared(macrdna_metal_buf_t *shared, uint32_t n_tokens,
	                              size_t in_offset, size_t route_offset, bool wire_f32,
	                              struct macrdna_metal_buf_info &info) const;
	int finish_split_moe_route(uint32_t layer, const CpuLayerWeights &lw,
	                           const std::vector<float> &attn_x_norm,
	                           const std::vector<float> &block_out,
	                           const std::vector<float> &attn_inject, uint32_t n_tokens,
	                           bool batched, uint32_t remote_exp_start, uint32_t remote_exp_end,
	                           const struct macrdna_metal_buf_info &info, size_t in_offset,
	                           size_t route_offset, bool wire_f32, uint32_t *out_remote_active);
	void clear_weights();
	int run_bidir_layer_cpu(uint32_t layer_idx, uint32_t n_tokens);
	int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                      std::string *err = nullptr) override;
	void unload_lora_adapter(uint32_t adapter_id) override;
	int set_active_loras(const ActiveLoraBinding *bindings, size_t count) override;
	const TensorView *find_loaded_base_weight(LoraSlotKey key) const;
	void rebuild_active_lora_map();
	void matmul_split_pair(const float *x, uint32_t n_tokens, const TensorView &w,
	                       uint32_t a_dim, uint32_t b_dim, float *out_a, float *out_b) const;
	void matmul(const float *x, uint32_t n_tokens, const TensorView &w,
	            const std::vector<float> *bias, float *y) const;
	const TensorView *materialize_view(const ModelStore &store, const TensorView *tv) const;
	int load_f32_vec(const ModelStore &store, const TensorView *tv,
	                 std::vector<float> &out) const;
	int load_ple_norm_tiled(const ModelStore &store, const TensorView *tv, size_t hc_dim,
	                        std::vector<float> &out) const;
	void apply_rope(float *vec, uint32_t pos, uint32_t global_layer = 0xFFFFFFFFu) const;
	uint32_t rope_position(uint32_t slot_id, uint32_t kv_pos) const;
	void apply_rope_mrope(float *vec, const int32_t *pos3, uint32_t global_layer) const;
	void apply_rope_chunk_token(float *vec, uint32_t t, uint32_t rope_pos,
	                            uint32_t global_layer) const;
	int load_hc_from_manifest(const ModelStore &store, const MhcWeightManifest &m,
	                          CpuHcBlock &out) const;
	int load_glm5_hc_from_manifest(const ModelStore &store, const Glm5HcWeightManifest &m,
	                               CpuGlm5Hc &out) const;
	int load_kda_from_manifest(const ModelStore &store, const KdaAttnWeightManifest &a,
	                           CpuLayerWeights &lw) const;
	int load_dsa_from_manifest(const ModelStore &store, const DsaIndexerWeightManifest &d,
	                           CpuLayerWeights &lw) const;
	int load_moe_from_manifest(const ModelStore &store, const MoeWeightManifest &m,
	                           CpuLayerWeights &lw) const;
	int load_layer_from_manifest(const ModelStore &store, const LayerWeightManifest &m,
	                             CpuLayerWeights &lw) const;
	int load_mtp_from_manifest(const ModelStore &store, const MtpWeightManifest &m);
	void
	alloc_layer_state(const CpuLayerWeights &lw, CpuLayerState &st, uint32_t max_seq,
	                  bool alloc_snapshots, bool alloc_contiguous_kv,
	                  RecurrentStateFormat live_state_fmt = RecurrentStateFormat::Fp32) const;
	uint32_t hc_inject_width() const;
	void layer_pre(const CpuLayerWeights &lw, bool ffn_site, const float *hidden,
	               uint32_t n_tokens, float *x_norm, float *inject,
	               float *read_shares_out = nullptr) const;
	void layer_post(float *hidden, const float *branch, const float *inject,
	                uint32_t n_tokens) const;
	int glm5_head_norm(const float *h, uint32_t n_tokens, const std::vector<float> &norm_w,
	                   float *out) const;
	void run_hc_mix(const float *hidden, const CpuHcBlock &hc, uint32_t n_tokens,
	                float *mixed_out, float *inject_out,
	                float *read_shares_out = nullptr) const;
	void run_hc_combine(float *hidden, const float *block_out, const float *inject,
	                    uint32_t n_tokens) const;
	int run_ple(const CpuLayerWeights &lw, CpuLayerState &st,
	            const std::vector<int32_t> &tok_hist, float *hidden, uint32_t pos,
	            uint32_t n_tokens, bool record_history) const;
	void update_qsa_kpool(const CpuLayerWeights &lw, CpuLayerState &st, uint32_t pos,
	                      uint32_t n_tokens) const;
	int load_mla_from_manifest(const ModelStore &store, const MlaAttnWeightManifest &a,
	                           CpuLayerWeights &lw) const;
	void mla_project(const CpuLayerWeights &lw, const float *x_norm, uint32_t pos,
	                 uint32_t n_tokens, std::vector<float> &q, std::vector<float> &rows,
	                 std::vector<float> *q_latent = nullptr) const;
	void mla_attend(const CpuLayerWeights &lw, const std::vector<float> &q,
	                const std::vector<float> &latent, uint32_t pos, uint32_t n_tokens,
	                std::vector<float> &attn_out) const;
	int mla_paged_store_gather(size_t layer_idx, uint32_t slot_id,
	                           const std::vector<float> &rows, uint32_t pos, uint32_t n_tokens,
	                           std::vector<float> &latent);
	int mla_contiguous_store_gather(CpuLayerState &st, const std::vector<float> &rows,
	                                uint32_t pos, uint32_t n_tokens,
	                                std::vector<float> &latent) const;
	int run_mla_attention_paged(size_t layer_idx, uint32_t slot_id, const float *x_norm,
	                            uint32_t pos, uint32_t n_tokens, float *out_proj);
	int run_mla_attention_contiguous(const CpuLayerWeights &lw, CpuLayerState &st,
	                                 const float *x_norm, uint32_t pos, uint32_t n_tokens,
	                                 float *out_proj) const;
	void dsa_rope(float *vec, uint32_t pos) const;
	int dsa_attend(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	               const std::vector<float> &qr, const std::vector<float> &q,
	               const std::vector<float> &latent, uint32_t pos, uint32_t n_tokens,
	               std::vector<float> &attn_out) const;
	int run_dsa_attention_paged(size_t layer_idx, uint32_t slot_id, const float *x_norm,
	                            uint32_t pos, uint32_t n_tokens, float *out_proj);
	int run_dsa_attention_contiguous(const CpuLayerWeights &lw, CpuLayerState &st,
	                                 const float *x_norm, uint32_t pos, uint32_t n_tokens,
	                                 float *out_proj) const;
	int run_kda_attention(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	                      uint32_t n_tokens, float *out_proj, bool record_history) const;
	int run_full_attention_paged(size_t layer_idx, uint32_t slot_id, const float *x_norm,
	                             uint32_t pos, uint32_t n_tokens, float *out_proj);
	int run_full_attention(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	                       uint32_t pos, uint32_t n_tokens, float *out_proj) const;
	int run_linear_attention(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	                         uint32_t n_tokens, float *out_proj, bool record_history) const;
	int run_mamba2_layer(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	                     uint32_t n_tokens, float *out_proj, bool record_history) const;
	int run_shortconv_layer(const CpuLayerWeights &lw, CpuLayerState &st, const float *x_norm,
	                        uint32_t n_tokens, float *out_proj, bool record_history) const;
	void run_swiglu_ffn(const CpuLayerWeights &lw, const float *x_norm, uint32_t n_tokens,
	                    float *out_ffn) const;
	void run_moe_router(const CpuLayerWeights &lw, const float *x_norm, uint32_t n_tokens,
	                    std::vector<int32_t> &exp_ids, std::vector<float> &exp_weights) const;
	[[nodiscard]] int run_moe_routed_subset(const CpuLayerWeights &lw, const float *x_norm,
	                                        uint32_t n_tokens, const int32_t *exp_ids,
	                                        const float *exp_weights, uint32_t own_start,
	                                        uint32_t own_end, float *out_acc) const;
	void accumulate_shared_expert(const CpuLayerWeights &lw, const float *x_norm,
	                              uint32_t n_tokens, float *out_acc) const;
	[[nodiscard]] int run_moe_ffn(const CpuLayerWeights &lw, const float *x_norm,
	                              uint32_t n_tokens, uint32_t exp_start, uint32_t exp_end,
	                              float *out_ffn, std::vector<int32_t> *exp_ids_out = nullptr,
	                              std::vector<float> *exp_weights_out = nullptr) const;
	bool scope_active_for_step(uint32_t n_tokens, bool batched) const;
	bool scope_wants_writes(uint32_t n_tokens, bool batched) const;
	bool scope_wants_routing(uint32_t n_tokens, bool batched) const;
	bool scope_disable_lookup_slot() const;
	bool scope_disable_lookup_item(uint32_t item_idx) const;
	void scope_apply_steering(uint32_t layer, uint32_t pos_base, const BatchItem *items,
	                          uint32_t n_tokens, bool batched);
	void scope_prepare_capture(const scope::ScopePlan &plan,
	                           scope::ScopeStepCapture &cap) const;
	void scope_prepare_step(uint32_t n_tokens, bool batched) const;
	void scope_record_reads(uint32_t layer, const float *read_shares, uint32_t n_tokens,
	                        bool batched) const;
	void scope_record_routing(uint32_t layer, const std::vector<int32_t> &exp_ids,
	                          const std::vector<float> &exp_weights, uint32_t n_tokens,
	                          bool batched) const;
	void scope_record_writes_and_lens(uint32_t layer, const std::vector<float> &h_before,
	                                  uint32_t n_tokens, bool batched) const;
	void clear_sidecars();

	ModelConfig cfg_;
	uint32_t layer_start_ = 0u;
	uint32_t layer_end_ = 0u;
	uint32_t exp_start_ = 0u;
	uint32_t exp_end_ = 0u;
	bool experts_only_ = false;
	uint32_t max_seq_len_ = 0u;
	bool has_embed_ = false;

	/* Multimodal vision: 3D MRoPE axis LUT, per-slot decode offsets and transient chunk inputs. */
	struct DeepStackEntry {
		std::vector<uint32_t> rows;
		std::vector<float> emb; /* [rows.size(), d_model] */
	};
	std::vector<uint8_t> mrope_axis_lut_;
	std::vector<int32_t> slot_mrope_delta_;
	std::vector<int32_t> pending_mrope_pos_;
	std::vector<uint32_t> pending_bidir_max_k_;
	std::unordered_map<uint32_t, DeepStackEntry> pending_deepstack_;
	bool has_head_ = false;

	/* Zero-replay recurrent history ring config */
	bool recurrent_history_enabled_ = false;
	uint32_t recurrent_history_slots_ = 0u;

	/* Core weights */
	TensorView token_embd_;
	TensorView position_embd_;
	TensorView token_type_embd_;
	bool has_position_embd_ = false;
	bool has_token_type_embd_ = false;
	std::vector<float> token_embd_norm_w_;
	std::vector<float> token_embd_norm_b_;
	TensorView lm_head_;
	bool has_lm_head_ = false;
	std::vector<float> output_norm_w_;
	std::vector<float> output_norm_b_;
	CpuHcBlock output_hc_head_;
	std::vector<CpuLayerWeights> layers_;
	std::vector<CpuPagedKvLayer> paged_kv_layers_;
	BackendStateCoordinator state_coord_;
	std::vector<std::vector<CpuLayerState>> slot_states_;
	std::vector<float> hidden_;
	std::vector<float> mla_inv_freq_;  /* RoPE pair frequencies of the MLA rotary branch */
	std::vector<float> rope_inv_freq_; /* Generalized RoPE inv_freq [rotary_dim / 2] */
	std::vector<float> rope_inv_freq_local_; /* Optional SWA-local RoPE inv_freq */
	float rope_mscale_ = 1.0f;               /* YaRN cos/sin magnitude scale */

	/* PLE shared table (single or sharded, pre-validated) & per-slot token history */
	PleShardedTable ple_table_;
	std::vector<std::vector<std::vector<uint8_t>>> ple_table_shard_scratch_;
	bool has_ple_embd_ = false;
	float ple_scale_ = 1.0f;
	std::vector<std::vector<int32_t>> slot_ple_tok_hist_;

	/* Gemma 4 / 3n stateless token PLE (host-resident table + per-layer projection) */
	bool has_gemma4_ple_ = false;
	TensorView gemma4_ple_tok_embd_;
	TensorView gemma4_ple_host_embed_;
	std::vector<TensorView> gemma4_ple_model_proj_layers_;
	TensorView gemma4_ple_model_proj_fused_;
	bool gemma4_ple_model_proj_is_fused_ = false;
	std::vector<float> gemma4_ple_proj_norm_w_;
	std::vector<float> gemma4_ple_cur_; /* [n_tokens, layers_.size(), gemma4_ple_dim] */

	/* Gemma 3n AltUp global projections ([altup_num_inputs - 1] views of [d_model, d_model]) */
	bool has_altup_ = false;
	std::vector<TensorView> altup_proj_;
	std::vector<TensorView> altup_unembd_proj_;

	/* Expert-split staged scratch */
	uint32_t split_layer_ = 0xFFFFFFFFu;
	uint32_t split_n_tokens_ = 0u;
	std::vector<float> split_x_norm_;
	std::vector<float> split_ffn_inject_;
	std::vector<int32_t> split_exp_ids_;
	std::vector<float> split_exp_weights_;
	std::vector<float> split_local_out_;
	bool split_batched_ = false;
	uint32_t split_pos_ = 0u;
	std::vector<BatchItem> split_batch_items_;
	std::vector<float> split_pre_hidden_;

	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan *scope_plan_ = nullptr;
	scope::ScopeStepCapture *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *> scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;

	/* Native MTP (nextn) weights & state */
	bool has_mtp_ = false;
	bool mtp_has_hc_head_ = false;
	TensorView mtp_eh_proj_;
	std::vector<float> mtp_enorm_w_;
	std::vector<float> mtp_hnorm_w_;
	std::vector<float> mtp_shared_head_norm_w_;
	CpuHcBlock mtp_hc_head_;
	CpuLayerWeights mtp_layer_;
	CpuLayerState mtp_state_;
	std::vector<float> h_nextn_;
	uint32_t h_nextn_tokens_ = 0u;
	std::vector<float> mtp_h_nextn_;

	std::vector<uint32_t> tap_layer_ids_; /* active tap layers (empty = capture off) */
	std::vector<float>
		tap_stage_; /* [tap_stage_rows_, n_taps * d_model] of the last captured call */
	uint32_t tap_stage_rows_ = 0u;
	uint32_t tap_stage_pos_ = 0u;    /* absolute position of staged row 0 */
	std::vector<float> tap_pending_; /* committed rows the runner has not consumed yet */
	size_t tap_pending_rows_ = 0u;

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

	std::unique_ptr<SidecarDrafterHost> sidecar_host_;

	std::unique_ptr<SimplePool> pool_;

	/* Owned buffers for materialized MLX safetensors weights */
	mutable std::deque<std::vector<uint8_t>> owned_blobs_;
	mutable std::deque<TensorView> materialized_views_;
	mutable std::unordered_map<const TensorView *, const TensorView *> resolved_cache_;
};

std::unique_ptr<SidecarDrafterHost> create_cpu_sidecar_host(CpuRefBackend &owner);

} /* namespace cinder::cpu_internal */

#endif /* CINDER_BACKEND_CPU_INTERNAL_CPU_BACKEND_IMPL_H */
