/*
 * Cinder: backend/metal/internal/metal_backend_impl.h
 *
 * Private class declaration for MetalBackend across split translation units.
 * Never include outside src/backend/metal/.
 */
#ifndef CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_IMPL_H
#define CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_IMPL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/moe_cold_cpu.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/common/sidecar_host.h"
#include "backend/metal/internal/metal_backend_state.h"
#include "backend/metal/internal/metal_backend_types.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_slice_plan.h"
#include "shared/metal_params.h"

#include <macrdna/metal.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "backend/common/kv_block_pool.h"
#include "core/engine_options.h"
#include "core/kv_types.h"
#include "core/lora_types.h"
#include "formats/lora.h"

namespace cinder::metal_internal
{

class MetalBackend final : public ComputeBackend,
			   private DeviceStateAdapter,
			   private ScopeCapability,
			   private LoraCapability,
			   private MoeCacheCapability,
			   protected MetalBackendState
{
public:
	MetalBackend();
	~MetalBackend() override;
	int init(macrdna_metal_ctx_t *mctx);
	void set_head_screen_mode(HeadScreenMode mode) override;
	BackendKind kind() const override;
	std::string device_name() const override;
	ScopeCapability *scope_capability() override;
	LoraCapability *lora_capability() override;
	MoeCacheCapability *moe_cache_capability() override;
	const MoeCacheCapability *moe_cache_capability() const override;
	uint64_t recommended_working_set_bytes() const override;
	uint64_t max_buffer_length() const override;
	MoeCacheStats moe_cache_stats() const override;
	uint32_t max_grouped_moe_prefill_tokens() const override;
	int set_matmul_path(MatmulPath path) override;
	MatmulPath active_matmul_path() const override;
	int load_model(const ModelStore &gguf, const ModelConfig &cfg, uint32_t layer_start,
	               uint32_t layer_end, bool load_embed, bool load_head,
	               const ExpertSlice &slice = {}) override;
	int alloc_state_paged(const KvPoolConfig &cfg) override;
	int grow_kv_pool(uint32_t new_num_blocks) override;
	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override;
	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override;
	uint32_t count_matching_prefix_blocks(const int32_t *token_ids,
	                                      uint32_t n_tokens) const override;
	int match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
	                                uint32_t n_tokens, uint32_t &matched_tokens_out) override;
	int commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
	                          uint32_t pos_start, uint32_t n_tokens) override;
	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override;
	KvPoolStats kv_pool_stats() const override;
	bool is_portable_pure_kv() const override;
	uint32_t max_slots() const override;
	void reset_slot(uint32_t slot_id) override;
	void reset_state() override;
	int snapshot_recurrent_state() override;
	int rollback_recurrent_state() override;
	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override;
	int commit_recurrent_slot(uint32_t slot_idx) override;
	int compute_gemma4_ple_tokens_metal(const int32_t *token_ids, uint32_t n_tokens,
	                                    bool batched);
	int set_ple_tokens_slot(uint32_t slot_id, const int32_t *token_ids, uint32_t pos,
	                        uint32_t n_tokens) override;
	int set_ple_tokens_batched(const BatchItem *items, const int32_t *token_ids,
	                           uint32_t n_items) override;
	static bool rows_valid_unique(const uint32_t *rows, uint32_t n_rows, uint32_t n_tokens);
	int inject_token_embeddings(uint32_t n_tokens, const uint32_t *row_indices,
	                            const float *embeddings, uint32_t n_rows) override;
	int set_deepstack_embeddings(uint32_t layer, uint32_t n_tokens, const uint32_t *row_indices,
	                             const float *embeddings, uint32_t n_rows) override;
	int set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens) override;
	int set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens) override;
	void set_slot_mrope_delta(uint32_t slot_id, int32_t delta) override;
	int32_t slot_mrope_delta(uint32_t slot_id) const override;
	uint32_t rope_position(uint32_t slot_id, uint32_t kv_pos) const;
	void clear_pending_multimodal();
	void encode_rows_kernel(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
	                        uint32_t n_tokens, id<MTLBuffer> rows, id<MTLBuffer> emb,
	                        uint32_t n_rows) const;
	void encode_deepstack_for_layer(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                                uint32_t n_tokens) const;
	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override;
	int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                            uint32_t n_tokens) override;
	int embed_tokens_impl(const int32_t *token_ids, const int32_t *token_type_ids,
	                      uint32_t n_tokens);
	int run_layer_range_slot(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
	                         uint32_t pos, uint32_t n_tokens) override;
	int run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
	                            const BatchItem *items, uint32_t n_items) override;
	int run_layer_range_verify_batched(uint32_t layer_start, uint32_t layer_end,
	                                   const BatchItem *items, uint32_t n_items) override;
	int run_layer_range_impl(uint32_t layer_start, uint32_t layer_end,
	                         const SlotBatchSpec &spec);
	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
	                           float *logits_out) override;
	int final_norm_and_lm_head_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
	                                CompactLogitRow *out_rows) override;
	int head_screen_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
	                     CompactLogitRow *out_rows);
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override;
	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override;
	SidecarDrafterHost *sidecar_drafter_host() override;
	void set_scope_context(const scope::ScopePlan *plan,
	                       scope::ScopeStepCapture *capture) override;
	int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                      std::string *err = nullptr) override;
	void unload_lora_adapter(uint32_t adapter_id) override;
	int set_active_loras(const ActiveLoraBinding *bindings, size_t count) override;
	void set_scope_context_batched(const scope::ScopePlan *const *plans,
	                               scope::ScopeStepCapture *const *captures,
	                               uint32_t n_items) override;
	int collapse_hc_hidden(const float *res_rows, uint32_t n_rows, float *d_model_out) override;
	int project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
	                             float *logits_out) override;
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
	int run_layer_split_moe_begin_impl(uint32_t layer, const SlotBatchSpec &spec,
	                                   uint32_t remote_exp_start, uint32_t remote_exp_end,
	                                   macrdna_metal_buf_t *shared, size_t in_offset,
	                                   size_t route_offset, bool wire_f32,
	                                   uint32_t *out_remote_active);
	int run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens) override;
	int run_layer_split_moe_finish(uint32_t layer, uint32_t n_tokens,
	                               macrdna_metal_buf_t *shared, size_t out_offset,
	                               bool has_remote, bool wire_f32) override;
	int run_layer_split_moe_finish_impl(uint32_t layer, uint32_t n_tokens,
	                                    macrdna_metal_buf_t *shared, size_t out_offset,
	                                    bool has_remote, bool wire_f32);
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
	int sync_own_cbs();
	int sync() override;
	struct PsoSpec;
	static const std::vector<PsoSpec> &pso_table();
	id<MTLComputePipelineState> make_pso_from(id<MTLLibrary> lib, const char *fn_name,
	                                          bool quiet = false);
	id<MTLComputePipelineState> make_pso(const char *fn_name);
	static const std::vector<PsoSpec> &metal4_flash_pso_table();
	void release_metal4_flash_pipelines();
	bool load_metal4_flash_pipelines();
	int compile_pipelines();
	void release_pipelines();
	id<MTLBuffer> alloc_shared_buf(size_t bytes);
	id<MTLBuffer> alloc_zero_buf(size_t bytes);
	id<MTLBuffer> upload_transient_buf(const void *data, size_t bytes);
	id<MTLBuffer> upload_raw_buf(const void *data, size_t bytes);
	int upload_matrix_bundle(const WeightBundle &wb, GgmlType fallback_type, uint32_t K,
	                         uint32_t R, MetalWeight &out);
	int upload_matrix_weight(const TensorView &tv, MetalWeight &out);
	int upload_planned_row_slices(const WeightBundle &wb, GgmlType fallback_type, uint32_t K,
	                              const uint32_t *rows, uint32_t n_slices,
	                              const std::vector<WeightSlicePlan> &plans,
	                              MetalWeight *const *outs);
	int upload_matrix_row_ranges(const TensorView &tv, const uint32_t *rows, uint32_t n_slices,
	                             MetalWeight *const *outs, uint64_t start_row = 0u,
	                             SlicePlanStatus *out_plan_status = nullptr);
	int upload_matrix_split_rows(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
	                             MetalWeight &out_a, MetalWeight &out_b);
	int upload_matrix_split_or_fused(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
	                                 MetalWeight &out_a, MetalWeight &out_b,
	                                 MetalWeight &out_fused, bool &has_fused);
	int upload_fused_qkv(const FullAttnWeightManifest &a, MetalLayerWeights &lw,
	                     SlicePlanStatus *out_plan_status = nullptr);
	int upload_encoder_norms(const LayerWeightManifest &m, MetalLayerWeights &lw);
	int upload_expert_slice(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
	                        MetalExpertWeight &out);
	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, id<MTLBuffer> &out_buf);
	int upload_expert_bias_slice(const TensorView *tv, uint32_t exp_start, uint32_t exp_end,
	                             uint32_t rows_per_exp, id<MTLBuffer> &out_buf);
	void free_buf(id<MTLBuffer> &buf);
	void free_weight(MetalWeight &w);
	void free_expert_weight(MetalExpertWeight &w);
	void release_buf(id<MTLBuffer> &buf);
	void release_weight(MetalWeight &w);
	void release_expert_weight(MetalExpertWeight &w);
	void release_mhc_weights(MetalMhcWeights &m);
	void release_glm5_hc(MetalGlm5Hc &h);
	void release_layer_weights(MetalLayerWeights &lw);
	void release_layer_state(MetalLayerState &st);
	void zero_layer_state_slot(MetalLayerState &st, uint32_t slot_id);
	void reset_slot_locked(uint32_t slot_id);
	int upload_rope_table(const std::vector<float> &tbl, id<MTLBuffer> &out);
	void clear_weights();
	void clear_state();
	void clear_token_scratch();
	void clear_scratch();
	int ensure_mtp_h_buf(uint32_t n_tokens, bool preserve);
	int alloc_layer_state(const MetalLayerWeights &lw, MetalLayerState &st,
	                      uint32_t max_seq_len, uint32_t n_slots = 1u, bool is_paged = true,
	                      size_t k_pool_bytes = 0u, size_t v_pool_bytes = 0u,
	                      RecurrentStateFormat live_state_format = RecurrentStateFormat::Fp32);
	bool moe_group_scratch_wanted() const;
	bool custom_moe_scratch_wanted() const;
	bool mamba_scratch_wanted() const;
	bool moe_latent_scratch_wanted() const;
	size_t moe_expert_in_max() const;
	bool dn_chunk_scratch_wanted() const;
	static const std::vector<PsoSpec> &mla_pso_table();
	int ensure_mla_pipelines();
	void release_mla_pipelines();
	int ensure_noaux_router_pipeline();
	static const std::vector<PsoSpec> &glm5_pso_table();
	int ensure_glm5_pipelines();
	void release_glm5_pipelines();
	int prepare_glm5_backend();
	int prepare_mla_backend();
	bool mla_wants_decompress(const SlotBatchSpec &spec) const;
	size_t mla_kvb_bytes(const SlotBatchSpec &spec) const;
	bool mla_use_decompress(const SlotBatchSpec &spec) const;
	int ensure_mla_kvb(const SlotBatchSpec &spec);
	uint32_t flash_splitk_head_dim() const;
	uint32_t flash_splitk_wanted_item_splits(uint32_t cap) const;
	int ensure_scratch(uint32_t n_tokens);
	int ensure_lora_tmp_buf(uint32_t n_tokens);
	const MetalWeight *find_loaded_base_weight(LoraSlotKey key) const;
	void rebuild_weight_slot_keys();
	void rebuild_active_lora_map();
	bool has_active_lora_for_key(const LoraSlotKey &key) const;
	void free_lora_adapter(MetalLoraAdapter &ad);
	void clear_lora_adapters();
	int ensure_logits_buf(size_t needed_bytes);
	int upload_mhc_block(const MhcWeightManifest &m, MetalMhcWeights &out);
	int upload_conv1d_transposed(const TensorView *conv, uint32_t channels, uint32_t conv_k,
	                             id<MTLBuffer> &out_buf);
	int upload_mla_attention(const MlaAttnWeightManifest &a, MetalLayerWeights &lw);
	int upload_glm5_hc(const Glm5HcWeightManifest &m, MetalGlm5Hc &out);
	int upload_kda_attention(const KdaAttnWeightManifest &a, MetalLayerWeights &lw);
	int upload_dsa_indexer(const DsaIndexerWeightManifest &d, MetalLayerWeights &lw);
	int upload_moe_limit_experts(const MoeWeightManifest &m, MetalLayerWeights &lw);
	int upload_altup_stack(const TensorView *t3d, const std::vector<const TensorView *> &list,
	                       std::vector<MetalWeight> &out);
	int load_gemma4_ple_weights(const ModelStore &store, const Gemma4PleWeightManifest &gp);
	int alloc_expert_cache_slots(const TensorView &tv, uint32_t n_slots,
	                             MetalExpertWeight &out);
	int alloc_expert_bias_cache(const TensorView &tv, uint32_t rows_per_exp, uint32_t n_slots,
	                            id<MTLBuffer> &out_buf);
	int stream_expert_projection(const TensorView &tv, const MetalExpertWeight &ew,
	                             uint32_t global_expert, uint32_t slot, uint64_t &copied);
	int stream_expert_bias_row(const TensorView &tv, uint32_t global_expert, uint32_t rows,
	                           id<MTLBuffer> dst, uint32_t slot, uint64_t &copied);
	int stream_moe_cached_slot(const MetalLayerWeights &lw, const MoeSlotUpload &up,
	                           uint64_t &copied);
	MoeColdLayerViews make_moe_cold_views(const MetalLayerWeights &lw) const;
	int ensure_moe_wave_tmp(uint32_t n_tokens);
	int run_moe_cached_experts(const MetalLayerWeights &lw, uint32_t layer, uint32_t n_tokens,
	                           id<MTLBuffer> out_buf);
	int upload_moe_cached_experts(const MoeWeightManifest &m, MetalLayerWeights &lw,
	                              uint32_t layer_index);
	bool moe_layer_wants_cache(const MoeWeightManifest &m, bool is_mtp) const;
	bool moe_cache_layer_supported() const;
	int upload_moe_weights(const MoeWeightManifest &m, MetalLayerWeights &lw,
	                       uint32_t layer_index, bool is_mtp);
	int upload_moe_shared_expert(const MoeWeightManifest &m, MetalLayerWeights &lw);
	int upload_layer(const LayerWeightManifest &m, MetalLayerWeights &lw, bool is_mtp = false);
	int upload_mamba2_layer(const Mamba2WeightManifest &a, MetalLayerWeights &lw);
	int upload_shortconv_layer(const ShortConvWeightManifest &a, MetalLayerWeights &lw);
	int upload_mtp_block(const MtpWeightManifest &m);
	void prune_completed_cbs();
	void track_cb(id<MTLCommandBuffer> cb);
	void commit_cb(id<MTLCommandBuffer> cb);
	int commit_and_wait(id<MTLCommandBuffer> cb);
	static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
	                        uint32_t count);
	void encode_vec_scale(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t count,
	                      float scale, NSUInteger byte_offset = 0u) const;
	void encode_logit_softcap(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t count,
	                          float cap) const;
	void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                    uint32_t x_elem_offset, id<MTLBuffer> w, id<MTLBuffer> out,
	                    uint32_t n_rows, uint32_t dim, float eps) const;
	void encode_rmsnorm_unit(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf,
	                         uint32_t n_rows, uint32_t dim, float eps) const;
	void encode_q_attn_temp_scale(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q_buf,
	                              uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
	                              uint32_t pos_base, const uint32_t *batch_positions) const;
	void encode_lora_for_weight(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                            size_t x_byte_offset, uint32_t n_tokens, const MetalWeight &w,
	                            id<MTLBuffer> y, size_t y_byte_offset = 0u) const;
	void encode_matmul(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t n_tokens,
	                   const MetalWeight &w, id<MTLBuffer> bias, id<MTLBuffer> y,
	                   size_t x_byte_offset = 0u) const;
	void encode_add_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
	                         id<MTLBuffer> delta, uint32_t count,
	                         NSUInteger h_byte_offset = 0u) const;
	void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst,
	                     uint32_t count, NSUInteger src_byte_offset = 0u,
	                     NSUInteger dst_byte_offset = 0u) const;
	void encode_zero_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> dst,
	                     uint32_t count) const;
	void encode_mhc_pre_mix(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> res_hc,
	                        uint32_t x_elem_offset, const MetalMhcWeights &hc,
	                        uint32_t n_tokens, id<MTLBuffer> mixed_out,
	                        id<MTLBuffer> inject_out) const;
	void encode_mhc_post_combine(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> res_hc,
	                             id<MTLBuffer> block_out, id<MTLBuffer> inject,
	                             uint32_t n_tokens) const;
	void encode_glm5_mhc_pre(id<MTLComputeCommandEncoder> enc, const MetalGlm5Hc &hc,
	                         id<MTLBuffer> norm_w, uint32_t n_tokens) const;
	void encode_glm5_mhc_post(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> branch,
	                          uint32_t n_tokens) const;
	void encode_glm5_head_norm(id<MTLComputeCommandEncoder> enc, uint32_t x_row,
	                           uint32_t n_rows, id<MTLBuffer> out) const;
	void encode_ple_block_slice(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                            MetalLayerState &st, const SlotBatchSpec &spec,
	                            uint32_t n_tokens, uint32_t emb_tok_off,
	                            uint32_t hidden_tok_off, uint32_t batch_item_idx) const;
	void encode_ple_block_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           MetalLayerState &st, const SlotBatchSpec &spec) const;
	void encode_qsa_pool_range(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           MetalLayerState &st, uint32_t b_start, uint32_t b_end,
	                           uint32_t slot_id = 0u) const;
	bool should_run_qsa_sparse(const MetalLayerWeights &lw, uint32_t end_pos) const;
	void encode_rope_mrope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vec,
	                       uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
	                       uint32_t rotary_dim, id<MTLBuffer> inv_freq, float mscale) const;
	void encode_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vec, uint32_t n_tokens,
	                 uint32_t n_heads, uint32_t head_dim, uint32_t rotary_dim, uint32_t pos,
	                 const uint32_t *batch_positions, bool rope_neox, id<MTLBuffer> inv_freq,
	                 float mscale) const;
	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const;
	static uint32_t batched_n_tokens_for_guard(const SlotBatchSpec &spec);
	id<MTLBuffer> bt_buf() const;
	int validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
	                            uint32_t n_tokens) const;
	int ensure_writable_spec_kv_blocks(const SlotBatchSpec &spec);
	int sync_block_tables();
	uint32_t choose_split_k(uint32_t max_seq, uint32_t n_heads, uint32_t n_items) const;
	void encode_gqa_dense_attn(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           const MetalLayerState &st, id<MTLBuffer> q_active,
	                           NSUInteger q_off, uint32_t n_tokens, uint32_t pos,
	                           uint32_t slot_id) const;
	void encode_gqa_paged_attn(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           const MetalLayerState &st, id<MTLBuffer> q_active,
	                           NSUInteger q_off, const SlotBatchSpec &spec) const;
	void encode_qsa_sparse_attn(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                            const MetalLayerState &st, id<MTLBuffer> q_active,
	                            NSUInteger q_off, NSUInteger qsa_q_off, uint32_t n_tokens,
	                            uint32_t pos, uint32_t slot_id) const;
	void encode_full_attention_impl(id<MTLComputeCommandEncoder> enc,
	                                const MetalLayerWeights &lw, MetalLayerState &st,
	                                const SlotBatchSpec &spec,
	                                id<MTLBuffer> attn_in = nil) const;
	void encode_linear_attention_impl(id<MTLComputeCommandEncoder> enc,
	                                  const MetalLayerWeights &lw, MetalLayerState &st,
	                                  const SlotBatchSpec &spec) const;
	void encode_mamba2_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                        MetalLayerState &st, const SlotBatchSpec &spec) const;
	void encode_shortconv_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           MetalLayerState &st, const SlotBatchSpec &spec) const;
	void encode_block_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
	                           id<MTLBuffer> delta, uint32_t count) const;
	bool layer_runs_ffn(const MetalLayerWeights &lw) const;
	void encode_kda_attention_impl(id<MTLComputeCommandEncoder> enc,
	                               const MetalLayerWeights &lw, MetalLayerState &st,
	                               const SlotBatchSpec &spec) const;
	void encode_attention_sublayer_impl(id<MTLComputeCommandEncoder> enc,
	                                    const MetalLayerWeights &lw, MetalLayerState &st,
	                                    const SlotBatchSpec &spec, uint32_t global_layer = 0u,
	                                    bool tap_capture = false) const;
	void encode_pre_ffn_norm(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                         uint32_t n_tokens) const;
	void encode_post_ffn_residual(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t n_tokens, id<MTLBuffer> ffn_out) const;
	void encode_dense_swiglu_body(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t n_tokens, id<MTLBuffer> out_buf,
	                              id<MTLBuffer> ffn_in = nil) const;
	void encode_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
	                      id<MTLBuffer> b, id<MTLBuffer> out, uint32_t n_rows, uint32_t dim,
	                      size_t x_byte_offset = 0u) const;
	void encode_layernorm_heads_2d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                               id<MTLBuffer> w, uint32_t n_tokens, uint32_t n_heads,
	                               uint32_t head_dim) const;
	void encode_encoder_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
	                         id<MTLBuffer> b, id<MTLBuffer> out, uint32_t n_rows) const;
	void encode_encoder_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> post_w,
	                             id<MTLBuffer> post_b, uint32_t n_tokens) const;
	void encode_bidir_layer(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                        uint32_t layer, uint32_t n_tokens) const;
	int run_bidir_layers_metal(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens);
	void encode_moe_router_topk(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                            uint32_t n_tokens) const;
	void encode_moe_route(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                      uint32_t n_tokens) const;
	static uint32_t moe_window_start(const MetalLayerWeights &lw);
	static uint32_t moe_window_end(const MetalLayerWeights &lw);
	bool layer_uses_custom_moe_gu(const MetalLayerWeights &lw) const;
	MoeGptOssSwiGluParams make_moe_swiglu_params(const MetalLayerWeights &lw,
	                                             uint32_t n_rows) const;
	bool encode_moe_grouped_experts(id<MTLComputeCommandEncoder> enc,
	                                const MetalLayerWeights &lw, uint32_t n_tokens,
	                                id<MTLBuffer> out_buf) const;
	void encode_moe_local_experts(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t n_tokens, id<MTLBuffer> out_buf) const;
	void encode_moe_nongated_experts(id<MTLComputeCommandEncoder> enc,
	                                 const MetalLayerWeights &lw, uint32_t n_tokens,
	                                 id<MTLBuffer> x_in, uint32_t d_in,
	                                 id<MTLBuffer> out_buf) const;
	void encode_moe_experts_in(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                           uint32_t n_tokens, id<MTLBuffer> x_in, uint32_t d_in,
	                           id<MTLBuffer> out_buf) const;
	void encode_matmul_split_pair(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                              uint32_t n_tokens, const MetalWeight &w, uint32_t a_dim,
	                              uint32_t b_dim, id<MTLBuffer> out_a,
	                              id<MTLBuffer> out_b) const;
	void encode_shared_expert_add(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t n_tokens, id<MTLBuffer> moe_out_buf) const;
	void encode_gemma4_ple_layer(id<MTLComputeCommandEncoder> enc, uint32_t local_idx,
	                             const MetalLayerWeights &lw, const SlotBatchSpec &spec) const;
	void encode_full_layer(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                       MetalLayerState &st, uint32_t pos, uint32_t n_tokens,
	                       uint32_t slot_id = 0u) const;
	void encode_ffn_sublayer_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t local_idx, const SlotBatchSpec &spec,
	                              bool skip_gemma4_ple = false,
	                              MoeStage stage = MoeStage::Full) const;
	void encode_full_layer_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                            MetalLayerState &st, uint32_t local_idx,
	                            const SlotBatchSpec &spec, bool skip_gemma4_ple = false,
	                            uint32_t global_layer = 0u, bool tap_capture = false,
	                            MoeStage stage = MoeStage::Full) const;
	void encode_altup_copy(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                       NSUInteger src_byte_off, id<MTLBuffer> dst, NSUInteger dst_byte_off,
	                       uint32_t n_tokens, uint32_t src_stride, uint32_t src_off,
	                       uint32_t dst_stride, uint32_t dst_off,
	                       id<MTLBuffer> rows = nil) const;
	void encode_altup_mag_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> ref,
	                           NSUInteger ref_byte_off, uint32_t ref_stride, id<MTLBuffer> proj,
	                           id<MTLBuffer> dst, NSUInteger dst_byte_off, uint32_t dst_stride,
	                           uint32_t dst_off, bool accumulate, uint32_t n_tokens,
	                           id<MTLBuffer> rows = nil) const;
	void encode_altup_expand(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h0, uint32_t n,
	                         id<MTLBuffer> rows) const;
	void encode_altup_collapse(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                           NSUInteger src_byte_off, uint32_t n, id<MTLBuffer> out) const;
	void encode_altup_unembed_norm(id<MTLComputeCommandEncoder> enc, uint32_t first_t,
	                               uint32_t out_tokens) const;
	void encode_altup_route(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                        id<MTLBuffer> x, uint32_t n) const;
	void encode_gemma3n_layer(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                          MetalLayerState &st, uint32_t local_idx,
	                          const SlotBatchSpec &spec, bool skip_ple) const;
	MlaCacheView mla_cache_view(const MetalLayerState &st, const SlotBatchSpec &spec) const;
	void encode_mla_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vec, uint32_t n_rows,
	                     uint32_t row_stride, uint32_t col_off, const SlotBatchSpec &spec,
	                     bool interleave, float mscale) const;
	uint32_t choose_mla_split_k(uint32_t max_seq, uint32_t n_items) const;
	void encode_mla_absorbed_attn(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              const MetalLayerState &st, const SlotBatchSpec &spec,
	                              bool dsa_sparse = false) const;
	void encode_mla_decompressed_attn(id<MTLComputeCommandEncoder> enc,
	                                  const MetalLayerWeights &lw, const MetalLayerState &st,
	                                  const SlotBatchSpec &spec) const;
	void encode_mla_front(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                      MetalLayerState &st, const SlotBatchSpec &spec) const;
	void encode_mla_attention_impl(id<MTLComputeCommandEncoder> enc,
	                               const MetalLayerWeights &lw, MetalLayerState &st,
	                               const SlotBatchSpec &spec) const;
	static uint32_t spec_max_seq(const SlotBatchSpec &spec);
	bool dsa_call_dense(const SlotBatchSpec &spec) const;
	void encode_dsa_pool(id<MTLComputeCommandEncoder> enc, const MetalDsaWeights &ix,
	                     const MetalLayerState &st, const SlotBatchSpec &spec) const;
	void encode_dsa_index_update(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                             MetalLayerState &st, const SlotBatchSpec &spec) const;
	void encode_dsa_queries(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                        const SlotBatchSpec &spec) const;
	void encode_dsa_select(id<MTLComputeCommandEncoder> enc, const MetalLayerState &st,
	                       const SlotBatchSpec &spec, uint32_t c0, uint32_t m) const;
	void encode_dsa_attention_impl(id<MTLComputeCommandEncoder> enc,
	                               const MetalLayerWeights &lw, MetalLayerState &st,
	                               const SlotBatchSpec &spec) const;
	void encode_mla_limit_experts(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
	                              uint32_t n_tokens, id<MTLBuffer> out_buf) const;
	int export_f32_buf_to_shared(id<MTLBuffer> src_buf, size_t n_elems,
	                             macrdna_metal_buf_t *shared, size_t byte_offset, bool wire_f32,
	                             size_t src_elem_offset = 0u);
	int import_f32_buf_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                               id<MTLBuffer> dst_buf, size_t n_elems, bool wire_f32);
	bool has_any_recurrent_state() const;
	int copy_recurrent_states(bool to_snapshot);
	int alloc_device_state(const DeviceStateAllocPlan &plan,
	                       const KvBlockPool &initial_pool) override;
	int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
	                 size_t new_v_pool_bytes) override;
	void reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/) override;
	void reset_all_non_kv() override;
	int transfer_batch(const StateTransferBatch &batch) override;
	void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
	                         std::vector<int32_t> &out) const override;
	void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
	                         const std::vector<int32_t> &tokens) override;
	bool scope_active_for_step(uint32_t n_tokens, bool batched) const;
	bool scope_wants_flag(uint32_t n_tokens, bool batched, uint32_t flag) const;
	bool scope_wants_writes(uint32_t n_tokens, bool batched) const;
	bool scope_wants_lens(uint32_t n_tokens, bool batched) const;
	bool scope_wants_routing(uint32_t n_tokens, bool batched) const;
	bool scope_disable_lookup_slot() const;
	bool scope_disable_lookup_item(uint32_t item_idx) const;
	bool scope_ple_all_disabled(const SlotBatchSpec &spec) const;
	int ensure_steer_staging_buf(size_t needed_bytes);
	int prepare_steer_staging(uint32_t layer_start, uint32_t layer_end,
	                          const SlotBatchSpec &spec, PackedSteerMap &out_map);
	void encode_scope_steering(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                           const SlotBatchSpec &spec,
	                           const PackedSteerMap &packed_ops) const;
	void scope_prepare_capture(const scope::ScopePlan &plan,
	                           scope::ScopeStepCapture &cap) const;
	void scope_prepare_step(uint32_t n_tokens, bool batched) const;
	template <typename Fn>
	void for_each_scope_token(uint32_t n_tokens, bool batched, Fn &&fn) const;
	void scope_capture_mhc_reads(uint32_t layer, uint32_t n_tokens, bool batched) const;
	void scope_capture_glm5_reads(uint32_t layer, const MetalGlm5Hc &hc,
	                              const float *hidden_ptr, uint32_t n_tokens,
	                              bool batched) const;
	void scope_record_routing(uint32_t layer, const int32_t *exp_ids, const float *exp_weights,
	                          uint32_t n_tokens, bool batched) const;
	void scope_record_writes_and_lens(uint32_t layer, const std::vector<float> &h_before,
	                                  const float *h_after_all, uint32_t n_tokens,
	                                  bool batched) const;
	void clear_tap_stage();
	id<MTLComputePipelineState> tap_capture_pso() const;
	int ensure_tap_stage(uint32_t rows);
	int tap_layers_supported(const std::vector<uint32_t> &ids,
	                         std::string *why = nullptr) const;
	int tap_begin(uint32_t layer_start, uint32_t layer_end, const SlotBatchSpec &spec,
	              bool &capture);
	void encode_capture_rows(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                         uint32_t n_tokens, uint32_t tap_layer) const;
	void encode_capture_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                         uint32_t n_tokens) const;
	void encode_capture_mhc_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
	                             uint32_t n_tokens) const;
	void clear_head_screen_weights();
	void clear_head_screen_scratch();
	int ensure_head_screen_scratch(uint32_t out_tokens, uint32_t B, uint32_t H);
	void stage_head_screen(const ModelWeightManifest &manifest, const ModelStore &store);
	void prepare_head_screen(uint64_t reserve_bytes) override;

	MetalWeight gemma4_ple_model_proj_fused_;
	bool gemma4_ple_model_proj_is_fused_ = false;
	id<MTLBuffer> gemma4_ple_fused_out_buf_ = nil;
	size_t gemma4_ple_fused_out_cap_bytes_ = 0u;
	std::vector<std::vector<uint8_t>> moe_bias_plane_scratch_;
	std::vector<float> moe_bias_f32_scratch_;
};

} /* namespace cinder::metal_internal */

#endif /* CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_IMPL_H */
