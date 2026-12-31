/*
 * Cinder: backend/hip/internal/hip_backend_data.h
 *
 * Private state storage for HipBackend. Never include outside src/backend/hip/.
 */
#ifndef CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_DATA_H
#define CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_DATA_H

#include "backend/hip/internal/hip_backend_types.h"
#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/common/sidecar_host.h"
#include "backend/hip/hip_graph_cache.h"
#include "backend/hip/hip_runtime.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/engine_options.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "formats/model_store.h"

#include <macrdna/metal.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>
#include "formats/lora.h"
#include "quant/quant_format.h"

namespace cinder::hip_internal
{

struct HipBackendData {
	explicit HipBackendData(const GpuRuntimeSpec &spec) : spec_(spec) {}

	static constexpr uint32_t kHeadScreenHotBlocks = 16u;
	static constexpr uint32_t kHeadScreenMinVocab = 65536u;

	/* ------------------------------------------------------------------ */
	/* Cinder Scope capture helpers                                       */
	/* ------------------------------------------------------------------ */

	static constexpr uint32_t kHipScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	/* ------------------------------------------------------------------ */
	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	GpuRuntimeSpec spec_;
	HipRuntime rt_;
	const HipRuntimeApi *hip_ = nullptr;
	struct macrdna_metal_hip_fns hip_alloc_fns_{};

	void *dummy_buf_ = nullptr;
	mutable bool stream_dirty_ = false;

	/* HIP Graph decode capture (hip_graph_cache.h) */
	HipGraphDecodeCache graph_cache_;
	bool graph_ready_ =
		false; /* runtime API, indirect kernels and step buffer present, no env veto */
	bool qsa_graph_ready_ = false; /* indirect QSA decode kernels present in HSACO */
	bool graph_requested_ = true;  /* set_hip_graph_enabled (EngineOptions::enable_hip_graph) */
	HeadScreenMode head_screen_mode_ = HeadScreenMode::Auto;
	uint32_t fast_prefill_min_tokens_ =
		0u; /* EngineOptions::fast_prefill: INT8 WMMA prefill from this many rows; 0 = off */
	bool head_screen_ready_ = false;
	const ModelStore *hs_store_ =
		nullptr; /* staged by load_model, consumed by prepare_head_screen */
	TensorView hs_head_tv_{};
	uint32_t graph_gen_ =
		0u; /* bumped whenever a recorded graph's frozen pointers may change */
	void *d_step_args_ =
		nullptr; /* kDecodeStepArgsBufferBytes of device memory for DecodeStepArgs */
	DecodeStepArgs h_step_args_{};
	mutable bool step_args_pending_ =
		false; /* the async upload of h_step_args_ is still in flight */

	/* Resolved HSACO kernel functions (format-specific quant kernels live in quant_registry_) */
	HipQuantRegistry quant_registry_;
	const HipQuantOps *extra_ops_ =
		nullptr; /* optional additional handler, registered before the kernels load */
	void *extra_state_ = nullptr;
	hipFunction_t fn_rmsnorm_ = nullptr;
	hipFunction_t fn_rmsnorm_unit_scale_ = nullptr;
	hipFunction_t fn_gelu_tanh_mul_ = nullptr;
	hipFunction_t fn_enc_layernorm_ = nullptr;
	hipFunction_t fn_enc_layernorm_heads_2d_ = nullptr;
	hipFunction_t fn_enc_gelu_ = nullptr;
	hipFunction_t fn_enc_geglu_ = nullptr;
	hipFunction_t fn_enc_pos_type_ = nullptr;
	hipFunction_t fn_enc_attn_ = nullptr;
	bool enc_embed_extras_ =
		false; /* position / token-type / embedding-norm / embed_scale stage present */
	bool any_fused_gate_up_ = false;
	bool any_fused_qkv_ = false;
	uint32_t fused_pair_max_dim_ = 0u;
	hipFunction_t fn_split_q_ = nullptr;
	hipFunction_t fn_split_qkv_ = nullptr;
	hipFunction_t fn_split_pair_ = nullptr;
	hipFunction_t fn_rope_ = nullptr;
	hipFunction_t fn_kv_write_ = nullptr;
	hipFunction_t fn_gqa_attn_ = nullptr;
	hipFunction_t fn_swiglu_ = nullptr;
	hipFunction_t fn_gpt_oss_swiglu_ = nullptr;
	hipFunction_t fn_gpt_oss_swiglu_fused_ = nullptr;
	hipFunction_t fn_geglu_ = nullptr;
	hipFunction_t fn_vec_scale_ = nullptr;
	hipFunction_t fn_logit_softcap_ = nullptr;
	hipFunction_t fn_add_res_ = nullptr;
	hipFunction_t fn_zero_f32_ = nullptr;
	hipFunction_t fn_concat_2d_ = nullptr;
	hipFunction_t fn_conv1d_ = nullptr;
	hipFunction_t fn_deltanet_ = nullptr;
	hipFunction_t fn_pack_f16_ = nullptr;
	hipFunction_t fn_unpack_f16_ = nullptr;
	hipFunction_t fn_add_f16_ = nullptr;
	hipFunction_t fn_moe_router_ = nullptr;
	hipFunction_t fn_shexp_gate_add_ = nullptr;
	hipFunction_t fn_mhc_broadcast_ = nullptr;
	hipFunction_t fn_mhc_rmsnorm_ = nullptr;
	hipFunction_t fn_mhc_scale_silu_ = nullptr;
	hipFunction_t fn_mhc_mix_gated_ = nullptr;
	hipFunction_t fn_mhc_post_combine_ = nullptr;
	hipFunction_t fn_mhc_mean_collapse_ = nullptr;
	hipFunction_t fn_qsa_write_raw_ = nullptr;
	hipFunction_t fn_qsa_pool_ = nullptr;
	hipFunction_t fn_qsa_select_ = nullptr;
	hipFunction_t fn_gqa_attn_sparse_ = nullptr;
	hipFunction_t fn_gqa_attn_sparse_splitk_ = nullptr;
	hipFunction_t fn_ple_gate_value_ = nullptr;
	hipFunction_t fn_ple_conv1d_ = nullptr;
	hipFunction_t fn_ple_add_res_ = nullptr;
	hipFunction_t fn_scope_steer_ = nullptr;
	hipFunction_t fn_head_screen_4b_ = nullptr;
	hipFunction_t fn_head_screen_mark_topk_ = nullptr;
	hipFunction_t fn_head_screen_refine_2b_ = nullptr;
	hipFunction_t fn_head_screen_gather_topk_ = nullptr;
	hipFunction_t fn_head_screen_draft_2b_ = nullptr;
	hipFunction_t fn_rope_batched_ = nullptr;
	hipFunction_t fn_q_temp_scale_ = nullptr;
	hipFunction_t fn_kv_write_paged_ = nullptr;
	hipFunction_t fn_gqa_paged_ = nullptr;
	hipFunction_t fn_gqa_paged_splitk_ = nullptr;
	hipFunction_t fn_gqa_paged_splitk_gqa_ = nullptr;
	hipFunction_t fn_gqa_splitk_reduce_ = nullptr;
	hipFunction_t fn_conv1d_batched_ = nullptr;
	/* Mamba-2 / ShortConv / ReLU^2 / scaled-residual kernels (mamba2_ops.hip) */
	hipFunction_t fn_m2_conv_ = nullptr;
	hipFunction_t fn_m2_ssm_f32_ = nullptr;
	hipFunction_t fn_m2_ssm_bf16_ = nullptr;
	hipFunction_t fn_m2_ssd_f32_ = nullptr;
	hipFunction_t fn_m2_ssd_bf16_ = nullptr;
	hipFunction_t fn_m2_gated_norm_ = nullptr;
	hipFunction_t fn_sc_fused_ = nullptr;
	hipFunction_t fn_relu2_ = nullptr;
	hipFunction_t fn_add_scaled_ = nullptr;
	/* Gemma 3n AltUp / Laurel / Gaussian Top-K kernels (gemma3n_ops.hip), resolved when a Gemma 3n model loads */
	hipFunction_t fn_g3n_extract_ = nullptr;
	hipFunction_t fn_g3n_mag_norm_ = nullptr;
	hipFunction_t fn_g3n_predict_ = nullptr;
	hipFunction_t fn_g3n_correct_ = nullptr;
	hipFunction_t fn_g3n_ple_add_ = nullptr;
	hipFunction_t fn_g3n_laurel_ = nullptr;
	hipFunction_t fn_g3n_topk_geglu_ = nullptr;
	hipFunction_t fn_deltanet_batched_ = nullptr;
	hipFunction_t fn_moe_group_ = nullptr;
	hipFunction_t fn_moe_gather_ = nullptr;
	hipFunction_t fn_moe_ungroup_ = nullptr;
	hipFunction_t fn_moe_scatter_weights_ = nullptr;
	hipFunction_t fn_moe_scale_x_slots_ = nullptr;
	hipFunction_t fn_moe_sum_slots_ = nullptr;
	hipFunction_t fn_moe_scale_rows_ = nullptr;
	hipFunction_t fn_moe_combine_i32_ = nullptr;
	hipFunction_t fn_moe_reset_ovf_ = nullptr;
	hipFunction_t fn_gqa_paged_flash_d64_ = nullptr;
	hipFunction_t fn_gqa_paged_flash_d128_ = nullptr;
	hipFunction_t fn_gqa_paged_flash_d256_ = nullptr;
	hipFunction_t fn_deltanet_chunk_wy_prep_ = nullptr;
	hipFunction_t fn_deltanet_chunk_state_k64_ = nullptr;
	hipFunction_t fn_deltanet_chunk_state_k128_ = nullptr;
	hipFunction_t fn_deltanet_rms_norm_gate_ = nullptr;
	hipFunction_t fn_rope_ind_ = nullptr;
	hipFunction_t fn_q_temp_scale_ind_ = nullptr;
	hipFunction_t fn_rope_mrope_ = nullptr; /* multimodal kernels, resolved on first use */
	hipFunction_t fn_inject_rows_ = nullptr;
	hipFunction_t fn_add_rows_ = nullptr;
	hipFunction_t fn_kv_write_paged_ind_ = nullptr;
	hipFunction_t fn_gqa_paged_ind_ = nullptr;
	hipFunction_t fn_gqa_paged_splitk_ind_ = nullptr;
	hipFunction_t fn_gqa_paged_splitk_gqa_ind_ = nullptr;
	hipFunction_t fn_add_res_rmsnorm_ = nullptr;
	hipFunction_t fn_shexp_gate_add_res_ = nullptr;
	hipFunction_t fn_shexp_gate_add_res_rmsnorm_ = nullptr;
	hipFunction_t fn_qsa_write_raw_ind_ = nullptr;
	hipFunction_t fn_qsa_pool_ind_ = nullptr;
	hipFunction_t fn_qsa_select_ind_ = nullptr;
	hipFunction_t fn_gqa_attn_sparse_ind_ = nullptr;
	hipFunction_t fn_gqa_attn_sparse_splitk_ind_ = nullptr;

	/* Trunk tap capture kernel (optional, see resolve_dflash2_kernels) */
	hipFunction_t fn_d2_capture_tap_ = nullptr;
	hipFunction_t fn_lora_project_a_ = nullptr;
	hipFunction_t fn_lora_project_b_add_ = nullptr;
	std::unordered_map<const HipWeight *, LoraSlotKey> weight_lora_keys_;
	std::unordered_map<uint32_t, HipLoraAdapter> lora_adapters_;
	std::vector<ActiveLoraBinding> active_lora_bindings_;
	std::unordered_map<LoraSlotKey, std::vector<ActiveHipLoraEntry>, LoraSlotKeyHash>
		active_lora_by_key_;
	uint32_t max_active_lora_rank_ = 0u;
	mutable void *lora_tmp_dev_ = nullptr;
	mutable size_t lora_tmp_bytes_ = 0u;
	/* DeepSeek-family MLA (mla_ops.hip): rope, compressed-KV commit / gather, absorbed Split-K decode, flash prefill, routing */
	hipFunction_t fn_mla_rope_ = nullptr;
	hipFunction_t fn_mla_kv_commit_ = nullptr;
	hipFunction_t fn_mla_gather_ = nullptr;
	hipFunction_t fn_mla_absorb_q_ = nullptr;
	hipFunction_t fn_mla_absorb_o_ = nullptr;
	hipFunction_t fn_mla_p1_ = nullptr;
	hipFunction_t fn_mla_p2_ = nullptr;
	hipFunction_t fn_mla_flash_ = nullptr;
	hipFunction_t fn_moe_router_noaux_ = nullptr;
	hipFunction_t fn_mla_swiglu_limit_ = nullptr;

	/* Model metadata & layer / expert slice */
	const ModelStore *active_store_ = nullptr;
	std::vector<uint8_t> upload_scratch_;
	std::vector<std::vector<uint8_t>> plane_scratch_;
	ModelConfig cfg_;
	uint32_t layer_start_ = 0u;
	uint32_t layer_end_ = 0u;
	uint32_t exp_start_ = 0u;
	uint32_t exp_end_ = 0u;
	uint32_t max_seq_len_ = 0u;
	uint32_t max_slots_ = 0u;
	uint32_t max_hc_low_rank_ = 0u;
	uint32_t min_qsa_kpool_ = 0u;
	uint32_t max_d_ff_ = 0u;
	uint32_t max_d_ff_shared_ = 0u;
	uint32_t h_nextn_tokens_ = 0u;
	uint32_t last_hidden_tokens_ = 0u;
	uint32_t mtp_h_tokens_ = 0u;
	size_t mtp_h_cap_ = 0u;
	size_t qsa_scores_max_blk_ = 0u;
	size_t qsa_sel_max_blk_ = 0u;
	bool experts_only_ = false;
	bool has_embed_ = false;
	bool has_head_ = false;
	bool has_any_full_ = false;
	bool has_any_linear_ = false;
	bool has_any_mamba2_ = false;
	bool has_any_shortconv_ = false;
	bool has_any_gate_ = false;
	bool has_any_moe_ = false;
	bool has_any_shexp_ = false;
	bool has_any_qsa_ = false;
	bool has_any_ple_ = false;
	bool has_any_mla_ = false;
	bool lm_head_aliased_ = false;
	bool rec_history_enabled_ = false;
	uint32_t rec_history_max_slots_ = 0u;

	/* Lazy host-mmap PLE table view (single or sharded, pre-validated, NEVER uploaded to VRAM) */
	PleShardedTable ple_table_;
	std::vector<std::vector<std::vector<uint8_t>>> ple_table_shard_scratch_;
	float ple_table_scale_ = 1.0f;
	std::vector<std::vector<int32_t>> ple_token_history_slots_;

	/* Gemma 4 stateless host-mmap token PLE (zero per_layer_token_embd / secondary token_embd VRAM) */
	bool has_gemma4_ple_ = false;
	TensorView gemma4_ple_tok_embd_;
	TensorView gemma4_ple_host_embed_;
	std::vector<TensorView> gemma4_ple_model_proj_layers_;
	std::vector<float> gemma4_ple_proj_norm_w_;
	mutable std::unordered_map<const TensorView *, const TensorView *> gemma4_ple_view_cache_;
	mutable std::deque<std::vector<uint8_t>> gemma4_ple_owned_blobs_;
	mutable std::deque<TensorView> gemma4_ple_owned_views_;
	uint32_t gemma4_ple_tokens_ = 0u;
	mutable bool gemma4_ple_pending_ = false;

	/* VRAM weights & states */
	HipWeight token_embd_;
	HipWeight lm_head_;
	std::vector<HipWeight> altup_proj_; /* p - 1 projections [d_model -> d_model] */
	std::vector<HipWeight> altup_unembd_proj_;
	void *output_norm_w_ = nullptr;
	void *output_norm_b_ = nullptr;
	void *position_embd_ = nullptr;   /* F32 [position_rows_][d_model] */
	void *token_type_embd_ = nullptr; /* F32 [type_rows_][d_model] */
	void *token_embd_norm_w_ = nullptr;
	void *token_embd_norm_b_ = nullptr;
	uint64_t position_rows_ = 0u;
	uint64_t type_rows_ = 0u;
	void *enc_gu_buf_ = nullptr;       /* fused gate_up activations [cap][2 * d_ff] */
	void *enc_type_ids_buf_ = nullptr; /* int32 token types [cap] */
	std::vector<int32_t> host_type_ids_;
	HipMhcWeights hc_head_;
	std::vector<HipLayerWeights> layers_;
	std::vector<HipLayerState> states_;
	HipMtpWeights mtp_;
	HipLayerState mtp_state_;

	/* Stage 2b.4 Paged KV pool, block tables, & Split-K FlashDecoding scratch */
	BackendStateCoordinator state_coord_;
	void *block_table_buf_ = nullptr;
	std::vector<uint32_t> host_block_table_;
	mutable bool block_table_pending_ = false;
	void *splitk_o_buf_ = nullptr;
	void *splitk_ml_buf_ = nullptr;
	uint32_t splitk_max_items_ = 0u;
	uint32_t mla_splitk_cap_ = 1u; /* largest Split-K count the MLA decode scratch holds */

	/* Dynamic VRAM scratch buffers */
	uint32_t scratch_tokens_ = 0u;
	uint32_t scratch_d_ff_expert_ = 0u;

	size_t logits_cap_ = 0u;
	size_t wire_f16_cap_ = 0u;
	size_t scope_res_cap_ = 0u;
	mutable bool token_ids_pending_ = false;
	mutable bool type_ids_pending_ = false;
	mutable bool batch_meta_pending_ = false;
	uint32_t batch_meta_cached_n_ = 0u;
	uint32_t host_batch_slots_[kMaxVerifyBatchItems]{};
	uint32_t host_batch_positions_[kMaxVerifyBatchItems]{};
	uint32_t host_batch_rope_positions_[kMaxVerifyBatchItems]{};
	void *batch_slots_buf_ = nullptr;
	void *batch_positions_buf_ = nullptr;
	void *batch_rope_positions_buf_ =
		nullptr; /* MRoPE models: max(0, pos + mrope_delta) per item */
	std::vector<int32_t> host_token_ids_;
	std::vector<float> host_ple_emb_;
	std::vector<float> host_gemma4_ple_;
	std::vector<int32_t> host_moe_ids_;
	std::vector<float> host_moe_weights_;

	void *token_ids_buf_ = nullptr;
	void *hidden_buf_ = nullptr;
	void *x_norm_buf_ = nullptr;
	void *proj_buf_ = nullptr;
	void *h_nextn_buf_ = nullptr;
	void *fused_qkv_buf_ = nullptr;
	void *fused_pair_buf_ = nullptr;
	void *q_raw_buf_ = nullptr;
	void *q_buf_ = nullptr;
	void *gate_buf_ = nullptr;
	void *k_buf_ = nullptr;
	void *v_buf_ = nullptr;
	void *attn_out_buf_ = nullptr;
	/* Mamba-2 / ShortConv token scratch: in_proj rows, convolved rows, mixer output rows */
	void *hy_proj_buf_ = nullptr;
	void *hy_conv_buf_ = nullptr;
	void *hy_y_buf_ = nullptr;
	/* Latent MoE: x_latent [cap, L] and the expert accumulation [cap, L] */
	void *moe_lat_in_buf_ = nullptr;
	void *moe_lat_acc_buf_ = nullptr;
	void *lin_qkv_buf_ = nullptr;
	void *lin_qkv_conv_buf_ = nullptr;
	void *lin_z_buf_ = nullptr;
	void *lin_a_buf_ = nullptr;
	void *lin_b_buf_ = nullptr;
	void *lin_y_buf_ = nullptr;
	/* Stage 1B Chunked WY DeltaNet FP32 scratch, head-major [v_heads, cap, ...] (see prefill_kernels.h). */
	void *dn_q_norm_buf_ = nullptr;
	void *dn_k_norm_buf_ = nullptr;
	void *dn_w_buf_ = nullptr;
	void *dn_u_buf_ = nullptr;
	void *dn_g_cum_buf_ = nullptr;
	void *dn_y_raw_buf_ = nullptr;
	void *ffn_gate_buf_ = nullptr;
	void *ffn_up_buf_ = nullptr;
	void *moe_logits_buf_ = nullptr;
	void *moe_exp_ids_buf_ = nullptr;
	void *moe_exp_weights_buf_ = nullptr;
	void *moe_ones_weights_buf_ = nullptr;
	void *moe_scaled_x_buf_ = nullptr;
	void *moe_slot_out_buf_ = nullptr;
	void *moe_act_buf_ = nullptr;
	void *moe_expert_offsets_buf_ = nullptr; /* uint32 [n_local + 1] */
	void *moe_sorted_tok_idx_buf_ = nullptr; /* uint32 [cap * top_k] */
	void *moe_tok_slot_map_buf_ = nullptr;   /* uint32 [cap * top_k] */
	void *moe_tile_map_buf_ = nullptr;   /* MoeGroupTileDesc [moe_max_group_tiles(cap, ...)] */
	void *moe_tile_count_buf_ = nullptr; /* uint32 [1] */
	void *moe_sorted_x_buf_ = nullptr;   /* float [cap * top_k, d_model]; also sorted_out */
	void *moe_sorted_weights_buf_ = nullptr; /* float [cap * top_k] */
	HipDeviceOnlySlab moe_acc_i32_slab_{};   /* int32 [32, d_model] in device-local VRAM */
	HipDeviceOnlySlab moe_ovf_log_slab_{};   /* HipMoeOvfEntry [262144] in device-local VRAM */
	HipDeviceOnlySlab moe_ovf_count_slab_{}; /* uint32 [1] in device-local VRAM */
	/* A down kernel accumulated into the slabs above and the combine + reset pair has not both launched since: the
	 * slabs may hold stale sums, so the next L3 use zeroes the accumulator and the count first. */
	mutable bool moe_l3_acc_dirty_ = false;
	uint32_t moe_group_n_local_ = 0u; /* n_local the grouped scratch was sized for */
	MatmulPath matmul_path_ = MatmulPath::Auto;
	void *shexp_gate_buf_ = nullptr;
	void *shexp_up_buf_ = nullptr;
	void *shexp_out_buf_ = nullptr;
	void *mhc_xn_buf_ = nullptr;
	void *mhc_lo_buf_ = nullptr;
	void *mhc_fused_buf_ = nullptr;
	void *mhc_inject_buf_ = nullptr;
	void *mhc_gate_buf_ = nullptr;
	void *qsa_q_buf_ = nullptr;
	void *qsa_k_buf_ = nullptr;
	void *qsa_scores_buf_ = nullptr;
	void *qsa_sel_blocks_buf_ = nullptr;
	void *qsa_sel_counts_buf_ = nullptr;
	void *ple_emb_buf_ = nullptr;
	void *ple_key_buf_ = nullptr;
	void *ple_val_buf_ = nullptr;
	void *ple_gated_buf_ = nullptr;
	void *ple_conv_out_buf_ = nullptr;
	void *gemma4_ple_buf_ = nullptr;
	void *gemma4_ple_gate_buf_ = nullptr;
	/* Gemma 3n token scratch: router logits [n][p], AltUp prediction [n][p * d], and four [n][d] rows */
	void *g3n_logits_buf_ = nullptr;
	void *g3n_pred_buf_ = nullptr;
	void *g3n_active_buf_ = nullptr;
	void *g3n_attn_buf_ = nullptr;
	void *g3n_tmp_buf_ = nullptr;
	void *g3n_laurel_mid_buf_ = nullptr; /* [n][laurel_rank] */
	void *g3n_laurel_buf_ = nullptr;
	void *parallel_dense_buf_ = nullptr;
	void *par_norm_buf_ = nullptr;
	void *mtp_e_buf_ = nullptr;
	void *mtp_h_buf_ = nullptr;
	void *mtp_h_norm_buf_ = nullptr;
	void *mtp_eh_buf_ = nullptr;
	void *mtp_hidden_buf_ = nullptr;
	void *logits_buf_ = nullptr;
	void *wire_f16_buf_ = nullptr;
	void *scope_res_buf_ = nullptr;
	void *hs_codes4_buf_ = nullptr;
	void *hs_scales4_buf_ = nullptr;
	void *hs_enorm4_buf_ = nullptr;
	void *hs_codes2_buf_ = nullptr;
	void *hs_scales2_buf_ = nullptr;
	void *hs_enorm6_buf_ = nullptr;
	void *hs_bmax_buf_ = nullptr;
	void *hs_bub4_buf_ = nullptr;
	void *hs_hot_flags_buf_ = nullptr;
	void *hs_surv_flags_buf_ = nullptr;
	void *hs_hot_ids_buf_ = nullptr;
	void *hs_hot_cnt_buf_ = nullptr;
	void *hs_hot_logits_buf_ = nullptr;
	void *hs_compact_out_buf_ = nullptr;
	uint32_t hs_scratch_tokens_ = 0u;
	uint32_t hs_scratch_blocks_ = 0u;
	uint32_t hs_scratch_hot_ = 0u;

	/*
	 * Trunk tap staging (slot 0, solo speculative decoding) and standalone sidecar drafter host.
	 */
	std::vector<uint32_t> tap_layers_; /* empty = capture off */
	bool tap_mixed_live_ = false;      /* run_layer_loop is executing a tapped mHC layer */
	uint32_t tap_run_layer_ = 0u;      /* the layer it is executing */
	void *tap_stage_buf_ = nullptr;    /* float [rows, n_taps * d_model] */
	size_t tap_stage_cap_bytes_ = 0u;
	uint32_t tap_stage_rows_ = 0u; /* rows of the last tapped call a commit may still promote */
	uint32_t tap_stage_pos_ = 0u;  /* absolute position of staged row 0 */
	std::unique_ptr<SidecarDrafterHost> sidecar_host_;

	void *scope_steer_buf_ = nullptr;
	size_t scope_steer_cap_ = 0u;
	mutable std::vector<float> host_steer_buf_;
	mutable bool steer_pending_ = false;

	/* DeepSeek-family MLA scratch (see ensure_scratch): projections, absorbed decode, decompressed prefill chunk */
	/* Generalized RoPE inverse-frequency tables (float [rotary_dim / 2]); the local table serves SWA layers, the QSA
	 * table is the plain-theta table of the indexer rotary slice. */
	void *d_rope_inv_freq_ = nullptr;
	void *d_rope_inv_freq_local_ = nullptr;
	void *d_qsa_rope_inv_freq_ = nullptr;
	std::vector<int32_t> slot_mrope_delta_;
	void *mrope_axis_lut_buf_ = nullptr; /* uint8 [rotary_dim / 2] */
	void *mrope_pos_buf_ = nullptr;      /* int32 [n_tokens, 3] */
	size_t mrope_pos_cap_ = 0u;
	void *bidir_max_k_buf_ = nullptr; /* uint32 [n_tokens] */
	size_t bidir_max_k_cap_ = 0u;
	void *mm_rows_buf_ = nullptr;
	size_t mm_rows_cap_ = 0u;
	void *mm_emb_buf_ = nullptr;
	size_t mm_emb_cap_ = 0u;
	uint32_t pending_mrope_tokens_ = 0u;
	uint32_t pending_bidir_tokens_ = 0u;
	std::unordered_map<uint32_t, DeepStackDev> pending_deepstack_;
	float rope_mscale_ = 1.0f;
	void *mla_inv_freq_buf_ =
		nullptr; /* float [rope_dim / 2]: YaRN-aware RoPE pair frequencies (weights-level) */
	void *mla_q_buf_ = nullptr;      /* float [cap, n_heads * qk_head_dim] */
	void *mla_qa_buf_ = nullptr;     /* float [cap, q_lora_rank]: q_a output */
	void *mla_qan_buf_ = nullptr;    /* float [cap, q_lora_rank]: q_a_norm output */
	void *mla_kv_raw_buf_ = nullptr; /* float [cap, kv_lora_rank + rope]: kv_a output */
	void *mla_attn_buf_ =
		nullptr; /* float [cap, n_heads * v_head_dim]: attention output / flash O accumulator */
	void *mla_qabs_buf_ =
		nullptr; /* float [mla_abs_items(), n_heads, kv_lora_rank]: absorbed queries */
	void *mla_olat_buf_ =
		nullptr; /* float [mla_abs_items(), n_heads, kv_lora_rank]: latent attention outputs */
	void *mla_ckv_buf_ =
		nullptr; /* float [mla_chunk_keys_, kv_lora_rank]: gathered c_kv of one key chunk */
	void *mla_kpe_buf_ = nullptr; /* float [mla_chunk_keys_, max(rope, 1)]: gathered k_pe */
	void *mla_kvb_buf_ =
		nullptr; /* float [mla_chunk_keys_, n_heads * (nope + v)]: decompressed k_nope | v */
	void *mla_ml_buf_ = nullptr;   /* float [cap, n_heads, 2]: flash running (m, l) */
	uint32_t mla_chunk_keys_ = 0u; /* keys per decompressed prefill chunk the scratch holds */

	/* GLM-5.3-Flash (ArchKind::Glm5Next) scratch (see ensure_scratch): generalized mHC, KDA, DSA indexer, clamped-SwiGLU experts */
	void *glm5_hc_dots_buf_ =
		nullptr; /* float [cap, (2 + hc) * hc]: fn . x of every mix projection row */
	void *glm5_hc_sumsq_buf_ =
		nullptr;               /* float [cap]: sum of squares of the flat stream state */
	void *kda_raw_buf_ = nullptr;  /* float [3, kda_rows_, width]: raw q | k | v projections */
	void *kda_conv_buf_ = nullptr; /* float [3, kda_rows_, width]: convolved q | k | v */
	void *kda_f_buf_ =
		nullptr; /* float [kda_rows_, width]: f projection, then the per-channel log-decay */
	void *kda_g_buf_ = nullptr; /* float [kda_rows_, width]: output gate projection */
	void *kda_b_buf_ =
		nullptr; /* float [kda_rows_, num_heads]: beta projection, then sigmoid */
	void *kda_low_buf_ =
		nullptr;            /* float [kda_rows_, head_dim]: rank of the f / g projections */
	void *kda_y_buf_ = nullptr; /* float [kda_rows_, width]: recurrence output */
	void *kda_w_buf_ = nullptr; /* float [num_heads, kda_rows_, head_dim]: chunked WY scratch */
	void *kda_u_buf_ = nullptr;
	void *kda_qd_buf_ = nullptr;
	void *kda_kd_buf_ = nullptr;
	void *kda_aq_buf_ = nullptr; /* float [num_heads, kda_rows_, 32] */
	void *kda_gl_buf_ = nullptr; /* float [num_heads, ceil(kda_rows_ / 32), head_dim] */
	uint32_t kda_rows_ = 0u;     /* tokens one KDA scratch pass holds */
	void *dsa_ik_buf_ = nullptr; /* float [cap, indexer head_dim]: raw indexer keys */
	void *dsa_ig_buf_ = nullptr; /* float [cap, indexer head_dim]: key-pool gates */
	void *dsa_iw_buf_ = nullptr; /* float [cap, indexer heads]: per-head score weights */
	void *dsa_iq_buf_ =
		nullptr; /* float [kGlm5SparseItems, indexer heads * head_dim]: indexer queries */
	void *dsa_scores_buf_ =
		nullptr; /* float [kGlm5SparseItems, dsa_scores_max_blk_]: block scores */
	void *dsa_sel_buf_ = nullptr; /* uint32 [kGlm5SparseItems, topk / kpool]: selected blocks */
	void *dsa_cnt_buf_ = nullptr; /* uint32 [kGlm5SparseItems]: selected block counts */
	size_t dsa_scores_max_blk_ = 0u;
	void *moe_lim_x_buf_ =
		nullptr; /* float [cap, d_model]: rows routed to one expert, then its down projection */
	void *moe_lim_g_buf_ =
		nullptr; /* float [cap, d_ff_expert]: gate (then the clamped activation) */
	void *moe_lim_u_buf_ = nullptr; /* float [cap, d_ff_expert]: up */
	void *moe_lim_rows_buf_ =
		nullptr; /* uint32 [cap * top_k]: tokens of each active expert, expert after expert */
	void *moe_lim_w_buf_ = nullptr; /* float [cap * top_k]: their routing weights */
	mutable std::vector<int32_t> host_lim_ids_;
	mutable std::vector<float> host_lim_wts_;
	mutable std::vector<uint32_t> host_lim_rows_;
	mutable std::vector<float> host_lim_row_wts_;
	mutable std::vector<uint32_t> host_lim_offsets_;

	/* Slot-cached routed experts (ExpertSlice::cache_slots, see HipLayerWeights::moe_cached) */
	ExpertSlice moe_slice_{};
	bool uploading_mtp_layer_ = false; /* the MTP layer is never slot-cached */
	const ModelStore *cached_store_ =
		nullptr; /* streams experts and serves CPU-cold picks; outlives the backend's weights */
	mutable MoeExpertCache moe_cache_;
	mutable MoeWavePlan moe_wave_plan_;
	void *moe_wave_tmp_buf_ =
		nullptr; /* float [scratch cap, d_model]: later waves and the CPU-cold result */
	uint64_t moe_cache_vram_bytes_ = 0u;
	mutable std::vector<int32_t> moe_host_ids_;
	mutable std::vector<float> moe_host_weights_;
	mutable std::vector<float> moe_cpu_x_;
	mutable std::vector<float> moe_cpu_out_;
	mutable std::vector<float> moe_cpu_act_scratch_;
	mutable std::vector<float> moe_bias_f32_;
	mutable std::vector<uint8_t> moe_bias_scratch_;
	mutable std::vector<std::vector<uint8_t>>
		moe_slice_scratch_; /* source of in-flight slot uploads */
	mutable std::vector<std::vector<uint8_t>>
		moe_cold_plane_scratch_; /* host-only: CPU-cold evaluation */

	/* GLM-5.3-Flash kernels (glm5_ops.hip) */
	hipFunction_t fn_glm5_hc_mix_dot_ = nullptr;
	hipFunction_t fn_glm5_hc_pre_ = nullptr;
	hipFunction_t fn_glm5_hc_post_ = nullptr;
	hipFunction_t fn_kda_decay_gate_ = nullptr;
	hipFunction_t fn_kda_conv_silu_ = nullptr;
	hipFunction_t fn_kda_decode_step_ = nullptr;
	hipFunction_t fn_kda_wy_prep_ = nullptr;
	hipFunction_t fn_kda_wy_state_ = nullptr;
	hipFunction_t fn_kda_o_norm_gate_ = nullptr;
	hipFunction_t fn_dsa_k_commit_ = nullptr;
	hipFunction_t fn_dsa_kpool_ = nullptr;
	hipFunction_t fn_dsa_score_ = nullptr;
	hipFunction_t fn_dsa_topk_ = nullptr;
	hipFunction_t fn_mla_sparse_p1_ = nullptr;
	hipFunction_t fn_mla_sparse_p2_ = nullptr;
	hipFunction_t fn_glm5_moe_gather_ = nullptr;
	hipFunction_t fn_glm5_moe_scatter_ = nullptr;
	hipFunction_t fn_glm5_swiglu_fused_ = nullptr;
	bool has_any_kda_ = false;
	bool has_any_dsa_ = false;

	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan *scope_plan_ = nullptr;
	scope::ScopeStepCapture *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *> scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
	bool split_batched_ = false;
	uint32_t split_pos_ = 0u;
	std::vector<float> split_pre_hidden_;
	std::vector<BatchItem> split_batch_items_;
};

} /* namespace cinder::hip_internal */

#endif /* CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_DATA_H */
