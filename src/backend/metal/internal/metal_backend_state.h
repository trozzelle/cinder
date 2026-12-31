/*
 * Cinder: backend/metal/internal/metal_backend_state.h
 *
 * Private shared state storage for MetalBackend.
 * Never include outside src/backend/metal/.
 */
#ifndef CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_STATE_H
#define CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_STATE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/common/scope_capture.h"
#include "backend/metal/internal/metal_backend_types.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "core/glm5_model.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "core/moe_grouping.h"
#include "core/prefill_kernels.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/head_screen.h"
#include "fit/model_memory_geometry.h"
#include "formats/model_store.h"
#include "quant/quant_format.h"
#include "shared/metal_params.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::metal_internal
{

struct MetalBackendState {
	static constexpr uint32_t kMetalScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	MetalRuntime rt_;
	const ModelStore *active_store_ = nullptr;
	std::vector<uint8_t> upload_scratch_;
	std::vector<std::vector<uint8_t>> plane_scratch_;

	/* Non-owning cached Metal handles owned by rt_. */
	id<MTLDevice> device_ = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary> library_ = nil;
	id<MTLLibrary> metal4_library_ = nil;
	std::string metal4_status_;
	std::vector<id<MTLCommandBuffer>> pending_cbs_;
	mutable bool pending_error_ = false;
	id<MTLBuffer> dummy_buf_ = nil;

	/* Quantization operator registry (GGML 1-plane + MLX Affine 3-plane) */
	MetalQuantRegistry quant_reg_;
	std::unique_ptr<SidecarMetalHost> sidecar_host_;

	/*
	 * Requested matmul path (Auto resolves through active_matmul_path()). A freshly created
	 * backend stays on the scalar kernels so direct users and unit tests keep their legacy
	 * numerics; DualGpuEngine and the kernel gate opt in through set_matmul_path().
	 */
	MatmulPath matmul_path_ = MatmulPath::Scalar;

	/* Format-agnostic core compute pipelines */
	id<MTLComputePipelineState> pso_rmsnorm_ = nil;
	id<MTLComputePipelineState> pso_rmsnorm_unit_ = nil;
	id<MTLComputePipelineState> pso_split_q_ = nil;
	id<MTLComputePipelineState> pso_split_qkv_ = nil;
	id<MTLComputePipelineState> pso_split_pair_ = nil;
	id<MTLComputePipelineState> pso_rope_ = nil;
	id<MTLComputePipelineState> pso_rope_mrope_ = nil;
	id<MTLComputePipelineState> pso_q_attn_temp_ = nil;
	id<MTLComputePipelineState> pso_inject_rows_ = nil;
	id<MTLComputePipelineState> pso_add_rows_ = nil;
	id<MTLComputePipelineState> pso_kv_write_ = nil;
	id<MTLComputePipelineState> pso_gqa_attn_ = nil;
	id<MTLComputePipelineState> pso_swiglu_ = nil;
	id<MTLComputePipelineState> pso_geglu_mul_ = nil;
	id<MTLComputePipelineState> pso_altup_extract_ = nil;
	id<MTLComputePipelineState> pso_altup_mag_norm_ = nil;
	id<MTLComputePipelineState> pso_altup_predict_ = nil;
	id<MTLComputePipelineState> pso_altup_correct_ = nil;
	id<MTLComputePipelineState> pso_altup_ple_add_ = nil;
	id<MTLComputePipelineState> pso_laurel_combine_ = nil;
	id<MTLComputePipelineState> pso_gaussian_geglu_ = nil;
	id<MTLComputePipelineState> pso_vec_scale_ = nil;
	id<MTLComputePipelineState> pso_logit_softcap_ = nil;
	id<MTLComputePipelineState> pso_add_res_ = nil;
	id<MTLComputePipelineState> pso_zero_f32_ = nil;
	id<MTLComputePipelineState> pso_copy_f32_ = nil;
	id<MTLComputePipelineState> pso_concat_2d_ = nil;
	id<MTLComputePipelineState> pso_conv1d_ = nil;
	id<MTLComputePipelineState> pso_deltanet_ = nil;
	id<MTLComputePipelineState> pso_pack_f16_ = nil;
	id<MTLComputePipelineState> pso_unpack_f16_ = nil;
	id<MTLComputePipelineState> pso_add_f16_ = nil;
	id<MTLComputePipelineState> pso_moe_router_ = nil;
	id<MTLComputePipelineState> pso_shexp_gate_add_ = nil;
	id<MTLComputePipelineState> pso_moe_group_ = nil;
	id<MTLComputePipelineState> pso_moe_gather_ = nil;
	id<MTLComputePipelineState> pso_moe_ungroup_ = nil;
	id<MTLComputePipelineState> pso_moe_ungroup_bias_ = nil;
	id<MTLComputePipelineState> pso_moe_repeat_x_ = nil;
	id<MTLComputePipelineState> pso_moe_scatter_weights_ = nil;
	id<MTLComputePipelineState> pso_moe_set_gu_indirect_ = nil;
	id<MTLComputePipelineState> pso_moe_gptoss_swiglu_dec_ = nil;
	id<MTLComputePipelineState> pso_moe_gptoss_swiglu_grp_ = nil;
	id<MTLComputePipelineState> pso_moe_add_down_bias_ = nil;

	id<MTLComputePipelineState> pso_mhc_broadcast_ = nil;
	id<MTLComputePipelineState> pso_mhc_rmsnorm_ = nil;
	id<MTLComputePipelineState> pso_mhc_split_silu_ = nil;
	id<MTLComputePipelineState> pso_mhc_mix_gated_ = nil;
	id<MTLComputePipelineState> pso_mhc_combine_ = nil;
	id<MTLComputePipelineState> pso_mhc_mean_collapse_ = nil;

	id<MTLComputePipelineState> pso_qsa_write_raw_ = nil;
	id<MTLComputePipelineState> pso_qsa_pool_ = nil;
	id<MTLComputePipelineState> pso_qsa_select_ = nil;
	id<MTLComputePipelineState> pso_gqa_attn_sparse_ = nil;
	id<MTLComputePipelineState> pso_gqa_attn_sparse_splitk_ = nil;

	id<MTLComputePipelineState> pso_ple_gate_value_ = nil;
	id<MTLComputePipelineState> pso_ple_conv1d_ = nil;
	id<MTLComputePipelineState> pso_ple_add_res_ = nil;

	id<MTLComputePipelineState> pso_scope_steer_ = nil;
	id<MTLComputePipelineState> pso_layernorm_ = nil;
	id<MTLComputePipelineState> pso_layernorm_heads_2d_ = nil;
	id<MTLComputePipelineState> pso_gelu_ = nil;
	id<MTLComputePipelineState> pso_geglu_ = nil;
	id<MTLComputePipelineState> pso_pos_type_embed_ = nil;
	id<MTLComputePipelineState> pso_bidir_attn_ = nil;
	id<MTLComputePipelineState> pso_rope_batched_ = nil;
	id<MTLComputePipelineState> pso_conv1d_batched_ = nil;
	id<MTLComputePipelineState> pso_deltanet_batched_ = nil;

	id<MTLComputePipelineState> pso_kv_write_paged_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_splitk_ = nil;
	id<MTLComputePipelineState> pso_gqa_splitk_reduce_ = nil;

	/* Stage 1B tiled paged FlashAttention + Chunked WY DeltaNet prefill pipelines */
	id<MTLComputePipelineState> pso_gqa_paged_flash_d64_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_d256_ = nil;
	/* Metal 4 MPP companion FlashAttention pipelines (single-pass + 2-pass Split-K) */
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_d64_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_d256_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_br64_d64_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_br64_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_splitk_d64_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_splitk_d128_ = nil;
	id<MTLComputePipelineState> pso_gqa_paged_flash_mpp_splitk_d256_ = nil;
	bool has_metal4_flash_attn_ = false;
	id<MTLComputePipelineState> pso_dn_chunk_wy_prep_ = nil;
	id<MTLComputePipelineState> pso_dn_chunk_state_out_k64_ = nil;
	id<MTLComputePipelineState> pso_dn_chunk_state_out_k128_ = nil;
	id<MTLComputePipelineState> pso_dn_rms_norm_gate_ = nil;
	/* Mamba-2 / ShortConv hybrids, ReLU^2 and scaled residual (mamba2_ops.metal) */
	id<MTLComputePipelineState> pso_mamba2_conv_ = nil;
	id<MTLComputePipelineState> pso_mamba2_decode_f32_ = nil;
	id<MTLComputePipelineState> pso_mamba2_decode_bf16_ = nil;
	id<MTLComputePipelineState> pso_mamba2_ssd_f32_ = nil;
	id<MTLComputePipelineState> pso_mamba2_ssd_bf16_ = nil;
	id<MTLComputePipelineState> pso_mamba2_norm_ = nil;
	id<MTLComputePipelineState> pso_shortconv_ = nil;
	id<MTLComputePipelineState> pso_relu2_ = nil;
	id<MTLComputePipelineState> pso_moe_relu2_ = nil;
	id<MTLComputePipelineState> pso_add_res_scaled_ = nil;

	/* DeepSeek-family MLA pipelines (compiled by the first MLA load_model) */
	id<MTLComputePipelineState> pso_mla_rope_ = nil;
	id<MTLComputePipelineState> pso_mla_commit_ = nil;
	id<MTLComputePipelineState> pso_mla_absorb_q_ = nil;
	id<MTLComputePipelineState> pso_mla_absorb_o_ = nil;
	id<MTLComputePipelineState> pso_mla_decode_p1_ = nil;
	id<MTLComputePipelineState> pso_mla_decode_p2_ = nil;
	id<MTLComputePipelineState> pso_mla_decompress_ = nil;
	id<MTLComputePipelineState> pso_mla_flash_ = nil;
	id<MTLComputePipelineState> pso_mla_router_ = nil;
	id<MTLComputePipelineState> pso_swiglu_limit_ = nil;
	id<MTLComputePipelineState> pso_mla_moe_limit_ = nil;

	/* GLM-5.3 pipelines (compiled by the first Glm5Next load_model) */
	id<MTLComputePipelineState> pso_glm5_mhc_pre_ = nil;
	id<MTLComputePipelineState> pso_glm5_mhc_post_ = nil;
	id<MTLComputePipelineState> pso_kda_gate_ = nil;
	id<MTLComputePipelineState> pso_kda_conv_ = nil;
	id<MTLComputePipelineState> pso_kda_conv_batched_ = nil;
	id<MTLComputePipelineState> pso_kda_l2norm_ = nil;
	id<MTLComputePipelineState> pso_kda_out_gate_ = nil;
	id<MTLComputePipelineState> pso_kda_step_ = nil;
	id<MTLComputePipelineState> pso_kda_chunk_prep_ = nil;
	id<MTLComputePipelineState> pso_kda_chunk_out_ = nil;
	id<MTLComputePipelineState> pso_dsa_idx_prep_ = nil;
	id<MTLComputePipelineState> pso_dsa_pool_ = nil;
	id<MTLComputePipelineState> pso_dsa_select_ = nil;
	id<MTLComputePipelineState> pso_dsa_sparse_p1_ = nil;
	id<MTLComputePipelineState> pso_lora_proj_a_ = nil;
	id<MTLComputePipelineState> pso_lora_proj_b_ = nil;
	id<MTLComputePipelineState> pso_head_screen_4b_ = nil;
	id<MTLComputePipelineState> pso_head_screen_mark_topk_ = nil;
	id<MTLComputePipelineState> pso_head_screen_refine_2b_ = nil;
	id<MTLComputePipelineState> pso_head_screen_gather_topk_ = nil;
	id<MTLComputePipelineState> pso_tap_capture_ = nil;

	std::vector<uint32_t> tap_layers_;
	id<MTLBuffer> tap_stage_buf_ = nil;
	size_t tap_stage_cap_bytes_ = 0u;
	uint32_t tap_stage_rows_ = 0u;
	uint32_t tap_stage_pos_ = 0u;

	/* Stage 2b.4 paged KV pool & Split-K FlashDecoding state */
	static constexpr uint32_t kMaxSplitK = static_cast<uint32_t>(kGeomMlaMaxSplitK);
	static constexpr uint32_t kSplitKMinSeq = 512u;
	static constexpr uint32_t kMetalTargetWg = 160u;

	/* DeepSeek MLA: absorbed-attention items per chunk, decompressed K / V scratch ceiling */
	static constexpr uint32_t kMlaAbsorbChunk = 32u;
	static constexpr size_t kMlaKvbBudgetBytes = size_t{1} << 30;

	/* GLM-5.3 KDA: single-sequence calls of >= kKdaChunkMinTokens tokens take the chunked WY form, in windows of kKdaChunkWindow */
	static constexpr uint32_t kKdaChunkMinTokens = 8u;
	static constexpr uint32_t kKdaChunkWindow = static_cast<uint32_t>(kGeomKdaSubBatch);
	static_assert(kKdaChunkWindow % kKdaChunkSize == 0u,
	              "a chunk window holds whole WY chunks");
	static_assert(
		kKdaChunkSize == 32u,
		"the kda_chunk_wy kernels process 32-token chunks (one token per simdgroup lane)");

	BackendStateCoordinator state_coord_;
	id<MTLBuffer> block_table_buf_ = nil;

	/* Generalized RoPE inv_freq tables [rotary_dim / 2] (global, optional SWA-local, QSA indexer) */
	id<MTLBuffer> rope_inv_freq_buf_ = nil;
	id<MTLBuffer> rope_inv_freq_local_buf_ = nil;
	id<MTLBuffer> qsa_rope_inv_freq_buf_ = nil;
	float rope_mscale_ = 1.0f;

	/* Multimodal text-decoder state: 3D MRoPE axis LUT, per-slot decode offsets, per-chunk transients */
	struct PendingDeepStack {
		id<MTLBuffer> rows = nil;
		id<MTLBuffer> emb = nil;
		uint32_t n_rows = 0u;
	};
	id<MTLBuffer> mrope_axis_lut_buf_ = nil;
	std::vector<int32_t> slot_mrope_delta_;
	id<MTLBuffer> pending_mrope_buf_ = nil;
	uint32_t pending_mrope_tokens_ = 0u;
	id<MTLBuffer> pending_bidir_buf_ = nil;
	uint32_t pending_bidir_tokens_ = 0u;
	std::unordered_map<uint32_t, PendingDeepStack> pending_deepstack_;
	id<MTLBuffer> splitk_o_buf_ = nil;
	id<MTLBuffer> splitk_ml_buf_ = nil;
	uint32_t splitk_cap_items_ = 0u;
	id<MTLBuffer> flash_splitk_o_buf_ = nil;
	id<MTLBuffer> flash_splitk_ml_buf_ = nil;
	uint32_t flash_splitk_cap_item_splits_ = 0u;
	uint32_t flash_splitk_head_dim_ = 0u;

	/* Model metadata, slice & feature flags */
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
	bool experts_only_ = false;
	bool has_embed_ = false;
	bool has_head_ = false;
	bool has_any_full_ = false;
	bool has_any_linear_ = false;
	bool has_any_mamba2_ = false;
	bool has_any_shortconv_ = false;
	bool has_any_gate_ = false;
	bool has_any_moe_ = false;
	bool has_any_moe_gu_bias_ = false;
	bool has_any_moe_non_gated_ = false;
	bool has_any_shexp_ = false;
	bool has_any_qsa_ = false;
	bool has_any_ple_ = false;
	bool has_any_mla_ = false;
	bool has_any_kda_ = false;
	bool has_any_dsa_ = false;
	bool rec_history_enabled_ = false;
	uint32_t rec_history_max_slots_ = 0u;
	uint32_t hist_alloc_slots_ = 0u;
	uint32_t h_nextn_first_t_ = 0u;
	uint32_t h_nextn_tokens_ = 0u;
	uint32_t last_hidden_tokens_ = 0u;
	uint32_t mtp_h_tokens_ = 0u;
	size_t mtp_h_cap_ = 0u;

	/* Lazy host-mmap PLE table view (single or sharded, pre-validated, NEVER uploaded to Metal) */
	PleShardedTable ple_table_;
	std::vector<std::vector<std::vector<uint8_t>>> ple_table_shard_scratch_;
	float ple_table_scale_ = 1.0f;
	std::vector<std::vector<int32_t>> ple_token_history_slots_;

	/* Gemma 4 stateless host-mmap token PLE state & projections */
	bool has_gemma4_ple_ = false;
	TensorView gemma4_ple_tok_view_{};
	WeightBundle gemma4_ple_tok_bundle_{};
	WeightBundle gemma4_ple_emb_bundle_{};
	std::vector<std::vector<uint8_t>> gemma4_ple_tok_scratch_;
	std::vector<std::vector<uint8_t>> gemma4_ple_emb_scratch_;
	uint32_t gemma4_ple_tok_ndims_ = 0u;
	std::vector<MetalWeight> gemma4_ple_model_proj_layers_;
	id<MTLBuffer> gemma4_ple_proj_norm_w_ = nil;

	/* Gemma 3n AltUp global projections: [p - 1] matrices of [d_model, d_model] each */
	std::vector<MetalWeight> altup_proj_;
	std::vector<MetalWeight> altup_unembd_proj_;
	uint32_t gemma4_ple_cur_tokens_ = 0u;

	/* Weights & state */
	MetalWeight token_embd_;
	MetalWeight lm_head_;
	id<MTLBuffer> output_norm_w_ = nil;
	id<MTLBuffer> output_norm_b_ = nil;
	id<MTLBuffer> position_embd_buf_ = nil;
	id<MTLBuffer> token_type_embd_buf_ = nil;
	id<MTLBuffer> token_embd_norm_w_ = nil;
	id<MTLBuffer> token_embd_norm_b_ = nil;
	uint64_t position_embd_rows_ = 0u;
	uint64_t token_type_rows_ = 0u;
	bool any_fused_qkv_ = false;
	uint32_t fused_pair_max_dim_ = 0u;
	bool any_fused_gate_up_ = false;
	MetalMhcWeights hc_head_;
	std::vector<MetalLayerWeights> layers_;
	std::vector<MetalLayerState> states_;
	MetalMtpWeights mtp_;
	MetalLayerState mtp_state_;

	/* Dynamic scratch buffers */
	uint32_t scratch_tokens_ = 0u;
	size_t logits_cap_ = 0u;
	size_t qsa_scores_max_blk_ = 0u;
	size_t qsa_sel_max_blk_ = 0u;
	id<MTLBuffer> token_ids_buf_ = nil;
	id<MTLBuffer> token_type_ids_buf_ = nil;
	id<MTLBuffer> hidden_buf_ = nil;
	id<MTLBuffer> x_norm_buf_ = nil;
	id<MTLBuffer> proj_buf_ = nil;
	id<MTLBuffer> fused_qkv_buf_ = nil;
	id<MTLBuffer> fused_pair_buf_ = nil;
	id<MTLBuffer> q_raw_buf_ = nil;
	id<MTLBuffer> q_buf_ = nil;
	id<MTLBuffer> gate_buf_ = nil;
	id<MTLBuffer> k_buf_ = nil;
	id<MTLBuffer> v_buf_ = nil;
	id<MTLBuffer> attn_out_buf_ = nil;
	id<MTLBuffer> lin_qkv_buf_ = nil;
	id<MTLBuffer> lin_qkv_conv_buf_ = nil;
	id<MTLBuffer> lin_z_buf_ = nil;
	id<MTLBuffer> lin_a_buf_ = nil;
	id<MTLBuffer> lin_b_buf_ = nil;
	id<MTLBuffer> lin_y_buf_ = nil;
	/* Mamba-2 / ShortConv scratch: fused projection rows, convolved [x | B | C] rows, mixer output rows */
	id<MTLBuffer> mamba_proj_buf_ = nil;
	id<MTLBuffer> mamba_xbc_buf_ = nil;
	id<MTLBuffer> mamba_y_buf_ = nil;
	/* Nemotron-H latent MoE: [n_tokens, latent] expert input and accumulated expert output */
	id<MTLBuffer> moe_lat_in_buf_ = nil;
	id<MTLBuffer> moe_lat_out_buf_ = nil;
	/* Chunked WY DeltaNet prefill scratch, head-major [v_heads, cap, ...] (prefill_kernels.h) */
	id<MTLBuffer> dn_q_norm_buf_ = nil;
	id<MTLBuffer> dn_k_norm_buf_ = nil;
	id<MTLBuffer> dn_w_buf_ = nil;
	id<MTLBuffer> dn_u_buf_ = nil;
	id<MTLBuffer> dn_g_cum_buf_ = nil;
	id<MTLBuffer> dn_y_raw_buf_ = nil;
	id<MTLBuffer> ffn_gate_buf_ = nil;
	id<MTLBuffer> ffn_up_buf_ = nil;
	id<MTLBuffer> fused_gate_up_buf_ = nil;
	id<MTLBuffer> moe_logits_buf_ = nil;
	id<MTLBuffer> moe_exp_ids_buf_ = nil;
	id<MTLBuffer> moe_exp_weights_buf_ = nil;

	/* MoE expert slot cache (ExpertSlice::cache_slots): per-layer LRU state and host-side scratch. */
	MoeExpertCache moe_cache_;
	const ModelStore *cached_store_ = nullptr;
	uint32_t moe_cache_slots_req_ = 0u;
	uint64_t moe_cache_vram_bytes_ = 0u;
	MoeWavePlan moe_wave_plan_;
	std::vector<int32_t> moe_host_ids_;
	std::vector<float> moe_host_weights_;
	std::vector<std::vector<uint8_t>> moe_slice_scratch_;
	std::vector<uint8_t> moe_bias_scratch_;
	std::vector<float> moe_cpu_act_scratch_;
	id<MTLBuffer> moe_wave_tmp_buf_ = nil;
	uint32_t moe_wave_tmp_cap_ = 0u;
	id<MTLBuffer> moe_act_buf_ = nil;

	/* Token-grouped MoE prefill scratch (moe_group_tokens -> grouped GEMMs -> ungroup) */
	uint32_t moe_group_experts_cap_ = 0u;        /* max local experts the buffers below cover */
	id<MTLBuffer> moe_expert_offsets_buf_ = nil; /* uint32 [n_local + 1] */
	id<MTLBuffer> moe_tile_offsets_buf_ = nil;   /* uint32 [n_local + 1] */
	id<MTLBuffer> moe_sorted_idx_buf_ = nil;     /* uint32 [n_tokens * top_k] */
	id<MTLBuffer> moe_tok_slot_buf_ = nil;       /* uint32 [n_tokens * top_k] */
	id<MTLBuffer> moe_tile_map_buf_ = nil;       /* MetalMoeTileDesc [max tiles at BM = 32] */
	id<MTLBuffer> moe_indirect_buf_ = nil; /* MetalMoeIndirectArgs (gate_up + down records) */
	id<MTLBuffer> moe_indirect_gu_buf_ =
		nil; /* MetalMoeIndirectArgs (custom gate/up linear dispatch) */
	id<MTLBuffer> moe_sorted_x_buf_ =
		nil; /* float [n_tokens * top_k, d_model]; reused as sorted_out */
	id<MTLBuffer> moe_sorted_weights_buf_ = nil; /* float [n_tokens * top_k] */
	id<MTLBuffer> moe_raw_gu_buf_ = nil;         /* float [n_tokens * top_k, 2 * d_ff_exp] */
	id<MTLBuffer> moe_ones_buf_ = nil;           /* float [n_tokens * top_k] of 1.0f */
	id<MTLBuffer> shexp_gate_buf_ = nil;
	id<MTLBuffer> shexp_up_buf_ = nil;
	id<MTLBuffer> shexp_out_buf_ = nil;
	id<MTLBuffer> mhc_xn_buf_ = nil;
	id<MTLBuffer> mhc_di_buf_ = nil;
	id<MTLBuffer> mhc_lo_buf_ = nil;
	id<MTLBuffer> mhc_inject_buf_ = nil;
	id<MTLBuffer> mhc_gate_buf_ = nil;
	id<MTLBuffer> qsa_q_buf_ = nil;
	id<MTLBuffer> qsa_k_buf_ = nil;
	id<MTLBuffer> qsa_scores_buf_ = nil;
	id<MTLBuffer> qsa_sel_blocks_buf_ = nil;
	id<MTLBuffer> qsa_sel_counts_buf_ = nil;
	id<MTLBuffer> ple_emb_buf_ = nil;
	id<MTLBuffer> ple_key_buf_ = nil;
	id<MTLBuffer> ple_val_buf_ = nil;
	id<MTLBuffer> ple_gated_buf_ = nil;
	id<MTLBuffer> ple_conv_out_buf_ = nil;
	id<MTLBuffer> gemma4_ple_inp_buf_ = nil;
	id<MTLBuffer> gemma4_ple_cur_buf_ = nil;
	id<MTLBuffer> gemma4_ple_gate_buf_ = nil;
	id<MTLBuffer> altup_pred_buf_ = nil; /* [T, p * d] AltUp predictions */
	id<MTLBuffer> altup_active_buf_ =
		nil; /* [T, d] active prediction / router input / first_pred / collapse accumulator */
	id<MTLBuffer> altup_routed_buf_ = nil; /* [T, p] pre-tanh router logits */
	id<MTLBuffer> laurel_mid_buf_ = nil;   /* [T, laurel_rank] */
	id<MTLBuffer> laurel_out_buf_ =
		nil; /* [T, d] Laurel branch, then attn_laurel, then activated */
	id<MTLBuffer> ffn_parallel_buf_ = nil;
	id<MTLBuffer> par_norm_buf_ = nil;
	id<MTLBuffer> mtp_h_buf_ = nil;
	id<MTLBuffer> mtp_e_buf_ = nil;
	id<MTLBuffer> mtp_h_norm_buf_ = nil;
	id<MTLBuffer> mtp_eh_buf_ = nil;
	id<MTLBuffer> mtp_hidden_buf_ = nil;

	/* DeepSeek MLA scratch: q_a, kv_a output, commit staging, absorbed q / o_lat chunks, decompressed K / V */
	id<MTLBuffer> mla_q_a_buf_ = nil;
	id<MTLBuffer> mla_kv_raw_buf_ = nil;
	id<MTLBuffer> mla_stage_buf_ = nil;
	id<MTLBuffer> mla_qabs_buf_ = nil;
	id<MTLBuffer> mla_olat_buf_ = nil;
	id<MTLBuffer> mla_kvb_buf_ = nil;
	size_t mla_kvb_cap_bytes_ = 0u;
	uint32_t mla_absorb_cap_ = 0u;
	uint32_t mla_splitk_cap_hs_ = 0u;
	id<MTLBuffer> mla_inv_freq_buf_ = nil;

	/* GLM-5.3 scratch: mHC record, KDA projections / gates / chunk factors, DSA indexer projections / block selection */
	id<MTLBuffer> glm5_inject_buf_ = nil;
	id<MTLBuffer> kda_q_buf_ = nil;
	id<MTLBuffer> kda_k_buf_ = nil;
	id<MTLBuffer> kda_v_buf_ = nil;
	id<MTLBuffer> kda_f_buf_ = nil;
	id<MTLBuffer> kda_g_buf_ = nil;
	id<MTLBuffer> kda_y_buf_ = nil;
	id<MTLBuffer> kda_low_buf_ = nil;
	id<MTLBuffer> kda_b_buf_ = nil;
	id<MTLBuffer> kda_gc_buf_ = nil;
	id<MTLBuffer> kda_w_buf_ = nil;
	id<MTLBuffer> kda_u_buf_ = nil;
	id<MTLBuffer> kda_qt_buf_ = nil;
	id<MTLBuffer> kda_kh_buf_ = nil;
	id<MTLBuffer> kda_aq_buf_ = nil;
	id<MTLBuffer> kda_dend_buf_ = nil;
	id<MTLBuffer> dsa_k_buf_ = nil;
	id<MTLBuffer> dsa_g_buf_ = nil;
	id<MTLBuffer> dsa_q_buf_ = nil;
	id<MTLBuffer> dsa_w_buf_ = nil;
	id<MTLBuffer> dsa_scores_buf_ = nil;
	id<MTLBuffer> dsa_sel_buf_ = nil;
	id<MTLBuffer> dsa_cnt_buf_ = nil;
	size_t dsa_scores_max_blk_ = 0u;
	bool mla_flash_ok_ = false;
	id<MTLBuffer> logits_buf_ = nil;
	id<MTLBuffer> steer_staging_buf_ = nil;
	size_t steer_staging_cap_ = 0u;

	/* Runtime LoRA adapters, active slot map, and reusable FP32 intermediate buffer */
	std::unordered_map<uint32_t, MetalLoraAdapter> lora_adapters_;
	std::vector<ActiveLoraBinding> active_lora_bindings_;
	std::unordered_map<LoraSlotKey, std::vector<ActiveMetalLoraEntry>, LoraSlotKeyHash>
		active_lora_by_key_;
	std::unordered_map<const MetalWeight *, LoraSlotKey> weight_slot_keys_;
	uint32_t max_active_lora_rank_ = 0u;
	id<MTLBuffer> lora_tmp_buf_ = nil;
	size_t lora_tmp_cap_bytes_ = 0u;

	/* Exact HeadScreen state & scratch */
	static constexpr uint32_t kHeadScreenHotBlocks = 16u;
	static constexpr uint32_t kHeadScreenMinVocab = 65536u;
	HeadScreenMode head_screen_mode_ = HeadScreenMode::Auto;
	bool head_screen_ready_ = false;
	bool hs_staged_ = false;
	HeadScreenData staged_hs_;
	id<MTLBuffer> hs_codes4_buf_ = nil;
	id<MTLBuffer> hs_scales4_buf_ = nil;
	id<MTLBuffer> hs_enorm4_buf_ = nil;
	id<MTLBuffer> hs_codes2_buf_ = nil;
	id<MTLBuffer> hs_scales2_buf_ = nil;
	id<MTLBuffer> hs_enorm6_buf_ = nil;
	id<MTLBuffer> hs_bmax_buf_ = nil;
	id<MTLBuffer> hs_bub4_buf_ = nil;
	id<MTLBuffer> hs_hot_flags_buf_ = nil;
	id<MTLBuffer> hs_surv_flags_buf_ = nil;
	id<MTLBuffer> hs_hot_ids_buf_ = nil;
	id<MTLBuffer> hs_hot_cnt_buf_ = nil;
	id<MTLBuffer> hs_hot_logits_buf_ = nil;
	id<MTLBuffer> hs_compact_out_buf_ = nil;
	uint32_t hs_scratch_tokens_ = 0u;
	uint32_t hs_scratch_blocks_ = 0u;
	uint32_t hs_scratch_hot_ = 0u;

	/* Cinder Scope capture context & transient split-MoE pre-hidden state */
	/* Cinder Scope capture context & transient split-MoE pre-hidden state */
	const scope::ScopePlan *scope_plan_ = nullptr;
	scope::ScopeStepCapture *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *> scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
	bool split_batched_ = false;
	uint32_t split_pos_ = 0u;
	std::vector<BatchItem> split_batch_items_;
	std::vector<float> split_pre_hidden_;
};

} /* namespace cinder::metal_internal */

#endif /* CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_STATE_H */
