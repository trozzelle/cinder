/*
 * Cinder: backend/hip/internal/hip_backend_impl.h
 *
 * Private class declaration for HipBackend. Never include outside src/backend/hip/.
 */
#ifndef CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_IMPL_H
#define CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_IMPL_H

#include "backend/hip/internal/hip_backend_data.h"
#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/common/sidecar_host.h"
#include "backend/hip/internal/hip_backend_types.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "backend/hip/sidecar_hip.h"
#include "core/engine_options.h"
#include "core/kv_types.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"

#include <macrdna/metal.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "backend/hip/hip_runtime.h"
#include "formats/lora.h"
#include "quant/quant_slice_plan.h"

namespace cinder::hip_internal
{

class HipBackend final : public ComputeBackend,
			 private DeviceStateAdapter,
			 private ScopeCapability,
			 private LoraCapability,
			 private MoeCacheCapability,
			 protected HipBackendData
{
public:
	explicit HipBackend(const GpuRuntimeSpec &spec = hip_runtime_spec());
	~HipBackend() override;
	int init(const std::string &lib_path, const std::string &code_path,
	         const HipQuantOps *extra_ops, void *extra_state);
	BackendKind kind() const override;
	std::string device_name() const override;
	ScopeCapability *scope_capability() override;
	LoraCapability *lora_capability() override;
	MoeCacheCapability *moe_cache_capability() override;
	const MoeCacheCapability *moe_cache_capability() const override;
	uint64_t total_vram_bytes() const override;
	uint32_t max_grouped_moe_prefill_tokens() const override;
	int set_matmul_path(MatmulPath path) override;
	MatmulPath active_matmul_path() const override;
	void set_hip_graph_enabled(bool enabled) override;
	void set_head_screen_mode(HeadScreenMode mode) override;
	void set_fast_prefill(uint32_t min_tokens) override;
	const struct macrdna_metal_hip_fns *hip_alloc_fns() const override;
	int bind_thread() override;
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
	MoeCacheStats moe_cache_stats() const override;
	bool is_portable_pure_kv() const override;
	uint32_t max_slots() const override;
	void reset_state() override;
	void reset_slot(uint32_t slot_id) override;
	int snapshot_recurrent_state() override;
	int rollback_recurrent_state() override;
	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override;
	int commit_recurrent_slot(uint32_t slot_idx) override;
	int set_ple_tokens_slot(uint32_t slot_id, const int32_t *token_ids, uint32_t pos,
	                        uint32_t n_tokens) override;
	int set_ple_tokens_batched(const BatchItem *items, const int32_t *token_ids,
	                           uint32_t n_items) override;
	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override;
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
	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
	                           float *logits_out) override;
	int final_norm_and_lm_head_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
	                                CompactLogitRow *out_rows) override;
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override;
	int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                            uint32_t n_tokens) override;
	void set_scope_context(const scope::ScopePlan *plan,
	                       scope::ScopeStepCapture *capture) override;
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
	int sync() override;
	SidecarDrafterHost *sidecar_drafter_host() override;
	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override;
	int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                      std::string *err = nullptr) override;
	void unload_lora_adapter(uint32_t adapter_id) override;
	int set_active_loras(const ActiveLoraBinding *bindings, size_t count) override;
	int alloc_device_state(const DeviceStateAllocPlan &plan,
	                       const KvBlockPool &initial_pool) override;
	int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
	                 size_t new_v_pool_bytes) override;
	void reset_slot_non_kv(uint32_t slot_id, bool do_sync) override;
	void reset_all_non_kv() override;
	int transfer_batch(const StateTransferBatch &batch) override;
	void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
	                         std::vector<int32_t> &out) const override;
	void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
	                         const std::vector<int32_t> &tokens) override;
	void prepare_head_screen(uint64_t reserve_bytes) override;

private:
	/* ------------------------------------------------------------------ */
	/* Kernel symbol lookup                                               */
	/* ------------------------------------------------------------------ */

	struct KernelSpec {
		const char *name;
		hipFunction_t HipBackendData::*slot;
	};

	const TensorView *materialize_view_host(const ModelStore &store,
	                                        const TensorView *tv) const;
	int compute_and_upload_gemma4_ple(const int32_t *token_ids, uint32_t n_tokens,
	                                  bool batched);
	bool scope_gemma4_ple_all_disabled(uint32_t n_tokens, bool batched) const;
	int run_gemma4_ple_layer(uint32_t local_idx, const HipLayerWeights &lw, uint32_t n_tokens,
	                         bool batched) const;
	int g3n_extract(const void *src, void *dst, const void *dst_rows, const void *col_scale,
	                uint32_t n, uint32_t src_stride, uint32_t src_off, uint32_t dst_stride,
	                uint32_t dst_off) const;
	int g3n_router_logits(void *x, const HipLayerWeights &lw, uint32_t n) const;
	int g3n_expand_streams(void *h0, uint32_t n, void *hidden, const void *rows) const;
	int g3n_unembed(void *hidden, uint32_t n, void *out) const;
	int g3n_ffn(const HipLayerWeights &lw, uint32_t n) const;
	int g3n_ple(const HipLayerWeights &lw, uint32_t n, bool batched) const;
	int run_gemma3n_layer_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                           uint32_t n, uint32_t slot_id, const uint32_t *batch_slots,
	                           const uint32_t *batch_positions,
	                           const GraphDecodeStep *ind) const;
	int embed_tokens_base(const int32_t *token_ids, uint32_t n_tokens);
	static uint32_t batched_n_tokens_for_guard(const HipSlotBatchSpec &spec);
	int ensure_writable_spec_kv_blocks(const HipSlotBatchSpec &spec);
	int run_layer_range_batched_entry(uint32_t layer_start, uint32_t layer_end,
	                                  const BatchItem *items, uint32_t n_items,
	                                  bool allow_verify_runs);
	int run_layer_range_impl(uint32_t layer_start, uint32_t layer_end,
	                         const HipSlotBatchSpec &spec);
	int prepare_lm_head_input(uint32_t n_tokens, bool last_token_only, uint32_t &out_tokens,
	                          void *&out_lm_in);
	int head_screen_topk(uint32_t n_tokens, bool last_token_only, uint32_t top_k,
	                     CompactLogitRow *out_rows);
	bool needs_fused_gate_up_buf() const;
	bool needs_fused_qkv_buf() const;
	bool needs_fused_pair_buf() const;
	bool enc_type_ids_wanted() const;
	static uint32_t enc_act_mode(FfnActivation a);
	int launch_layernorm(void *x, void *w, void *bias, void *out, uint32_t n_rows,
	                     uint32_t dim) const;
	int launch_layernorm_heads_2d(void *x, void *w, uint32_t n_tokens, uint32_t n_heads,
	                              uint32_t head_dim) const;
	int launch_output_norm(void *x, uint32_t x_elem_offset, void *out, uint32_t n_rows) const;
	int launch_enc_norm(void *x, void *w, void *bias, void *out, uint32_t n_rows,
	                    uint32_t dim) const;
	int run_enc_final_norm(uint32_t n_tokens);
	int run_bidir_layers_hip(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens);
	int run_layer_split_moe_begin_impl(uint32_t layer, uint32_t slot_id, uint32_t pos,
	                                   uint32_t n_tokens, const BatchItem *items,
	                                   uint32_t remote_exp_start, uint32_t remote_exp_end,
	                                   macrdna_metal_buf_t *shared, size_t in_offset,
	                                   size_t route_offset, bool wire_f32,
	                                   uint32_t *out_remote_active);
	void clear_stream_pending_flags() const;
	int sync_impl() const;
	void clear_tap_stage();
	int ensure_tap_stage(uint32_t rows);
	int tap_layers_supported(const std::vector<uint32_t> &ids,
	                         std::string *why = nullptr) const;
	int tap_begin(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id, uint32_t pos,
	              uint32_t n_tokens, bool &capture);
	int capture_tap_rows(const void *src, uint32_t n_tokens, uint32_t tap_layer) const;
	int capture_taps(uint32_t layer, uint32_t n_tokens) const;
	int capture_mixed_taps(uint32_t layer, uint32_t n_tokens) const;
	int resolve_encoder_kernels();
	int resolve_hybrid_kernels();
	void resolve_dflash2_kernels();
	int run_mtp_step_glm5(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
	                      macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
	                      float *logits_out);
	static bool is_cuda_symbol_missing(hipError_t hrc, hipFunction_t fn);
	int get_kernel(const char *name, hipFunction_t &out, bool optional = false);
	static int get_kernel_thunk(void *ctx, const char *name, hipFunction_t &out);
	static int get_optional_kernel_thunk(void *ctx, const char *name, hipFunction_t &out);
	static int launch_kernel_thunk(void *ctx, hipFunction_t fn, unsigned int gx,
	                               unsigned int gy, unsigned int gz, unsigned int bx,
	                               unsigned int by, unsigned int bz, unsigned int shared_bytes,
	                               void **params);
	HipQuantLaunchCtx quant_launch_ctx() const;
	static int alloc_upload_thunk(void *ctx, const void *src, size_t nbytes, void *&out_dev);
	static int alloc_dev_thunk(void *ctx, size_t nbytes, void *&out_dev);
	static void free_dev_thunk(void *ctx, void *dev_ptr);
	int resolve_kernels();
	bool resolve_graph_kernels();
	void *alloc_dev(size_t bytes);
	void free_dev(void *&ptr);
	int memcpy_async(void *dst, const void *src, size_t bytes, int kind) const;
	int memset_async(void *dst, int value, size_t bytes) const;
	void *alloc_zero_dev(size_t bytes);
	int upload_raw_dev_rc(const void *data, size_t bytes, void *&out_ptr);
	int launch_kernel(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int gz,
	                  unsigned int bx, unsigned int by, unsigned int bz,
	                  unsigned int shared_bytes, void **params) const;
	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           unsigned int shared_bytes, Args... args) const
	{
		return launch3d(fn, gx, gy, 1u, bx, shared_bytes, args...);
	}
	template <typename... Args>
	int launch3d(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int gz,
	             unsigned int bx, unsigned int shared_bytes, Args... args) const
	{
		if constexpr (sizeof...(Args) == 0) {
			return launch_kernel(fn, gx, gy, gz, bx, 1u, 1u, shared_bytes, nullptr);
		} else {
			static_assert((is_hip_kernel_arg_v<Args> && ...),
			              "HIP kernel arguments must be trivially copyable");
			void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
			return launch_kernel(fn, gx, gy, gz, bx, 1u, 1u, shared_bytes, params);
		}
	}
	bool graph_enabled() const;
	bool graph_decode_eligible(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens,
	                           bool batched = false) const;
	uint32_t gqa_splitk_group_size(uint32_t nkvh = 0u, uint32_t hd = 0u) const;
	uint32_t attention_split_count(uint32_t n_items, uint32_t max_seq, uint32_t nkvh = 0u,
	                               uint32_t hd = 0u) const;
	int upload_step_args(uint32_t pos, uint32_t slot_id);
	void *next_layer_fused_norm_w(uint32_t l, uint32_t layer_end,
	                              const HipLayerWeights &lw) const;
	int run_layer_loop(uint32_t layer_start, uint32_t layer_end, uint32_t pos,
	                   uint32_t n_tokens, uint32_t slot_id, const GraphDecodeStep *ind,
	                   bool capture_scope = false, bool capture_taps = false,
	                   const uint32_t *batch_slots = nullptr,
	                   const uint32_t *batch_positions = nullptr, bool batched = false);
	int run_layers_graphed(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
	                       uint32_t pos);
	void invalidate_graphs();
	int materialize_weight_bundle(const TensorView &tv, WeightBundle &wb);
	int upload_validated_bundle(const WeightBundle &wb, uint32_t K, uint32_t R,
	                            const size_t *plane_bytes, HipWeight &out);
	int upload_matrix_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, HipWeight &out);
	int upload_matrix_weight(const TensorView &tv, HipWeight &out);
	int upload_matrix_row_ranges_impl(const TensorView &tv, const uint32_t *rows,
	                                  uint32_t n_slices, HipWeight *const *outs,
	                                  WeightBundle *out_wb, SlicePlanStatus *out_status);
	int upload_matrix_row_ranges(const TensorView &tv, const uint32_t *rows, uint32_t n_slices,
	                             HipWeight *const *outs);
	int upload_matrix_split_rows(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
	                             HipWeight &out_a, HipWeight &out_b);
	int upload_matrix_split_or_fused(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
	                                 HipWeight &out_a, HipWeight &out_b, HipWeight &out_fused,
	                                 bool &has_fused);
	int upload_f32_split_ranges(const TensorView *tv, const size_t *counts, uint32_t n_slices,
	                            void **const *outs);
	int upload_expert_slice(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
	                        HipExpertWeight &out);
	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, void *&out_buf);
	int upload_expert_bias_slice(const TensorView *tv, uint32_t d_out, uint32_t exp_start,
	                             uint32_t exp_end, void *&out_buf);
	int alloc_expert_cache_slots(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
	                             uint32_t slots, HipExpertWeight &out, uint64_t &vram_bytes);
	int alloc_expert_bias_slots(const TensorView *tv, uint32_t d_out, uint32_t exp_end,
	                            uint32_t slots, void *&out_buf, uint64_t &vram_bytes);
	int upload_conv1d_transposed(const TensorView *conv, uint32_t channels, uint32_t conv_k,
	                             void *&out_buf);
	void release_weight(HipWeight &w);
	void release_expert_weight(HipExpertWeight &w);
	void release_mhc(HipMhcWeights &hc);
	void release_glm5_hc(HipGlm5Hc &hc);
	void release_layer_weights(HipLayerWeights &lw);
	void clear_weights();
	void release_layer_state(HipLayerState &st);
	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const;
	int validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
	                            uint32_t n_tokens) const;
	int sync_block_tables();
	int upload_batch_meta(const uint32_t *slot_ids, const uint32_t *positions,
	                      uint32_t n_items);
	void clear_state();
	uint32_t rope_position(uint32_t slot_id, uint32_t kv_pos) const;
	int resolve_multimodal_kernels();
	static int validate_hidden_rows(uint32_t n_tokens, const uint32_t *rows, uint32_t n_rows);
	int ensure_mm_buf(void *&buf, size_t &cap, size_t bytes);
	int upload_mm_sync(void *dst, const void *src, size_t bytes);
	int launch_hidden_rows(hipFunction_t fn, void *hidden, const void *rows, const void *emb,
	                       uint32_t n_rows) const;
	int apply_deepstack(uint32_t layer, uint32_t n_tokens) const;
	int launch_rope_mrope(void *vec, uint32_t n_tokens, uint32_t n_heads, uint32_t hd,
	                      uint32_t rdim, uint32_t neox, const void *inv_freq,
	                      float mscale) const;
	void release_pending_deepstack(uint32_t layer);
	void clear_pending_multimodal();
	void free_multimodal_buffers();
	void free_history_buffers();
	int alloc_history_buffers(uint32_t max_slots);
	int alloc_layer_state(const HipLayerWeights &lw, HipLayerState &st, uint32_t max_seq,
	                      uint32_t max_slots = 1u, bool is_mtp = false,
	                      size_t k_pool_bytes = 0u, size_t v_pool_bytes = 0u,
	                      RecurrentStateFormat live_state_fmt = RecurrentStateFormat::Fp32);
	void reset_layer_state_range(HipLayerState &st, uint32_t slot_start, uint32_t slot_count);
	void reset_layer_state(HipLayerState &st, uint32_t n_slots = 1u);
	void reset_layer_state_slot(HipLayerState &st, uint32_t slot_id);
	void clear_token_scratch();
	void clear_scratch();
	int ensure_mtp_h_buf(uint32_t n_tokens, bool preserve);
	int ensure_scratch(uint32_t n_tokens);
	int ensure_logits_buf(size_t needed_bytes);
	int ensure_wire_f16_buf(size_t needed_bytes);
	int ensure_scope_res_buf(size_t needed_bytes);
	int ensure_scope_steer_buf(size_t needed_bytes);
	int upload_mhc_block(const MhcWeightManifest &m, HipMhcWeights &out);
	int upload_moe_weights(const MoeWeightManifest &m, HipLayerWeights &lw);
	int upload_mla_kv_b_dense(const MlaAttnWeightManifest &m, HipWeight &out);
	int upload_mla_attention(const MlaAttnWeightManifest &m, HipLayerWeights &lw);
	int upload_glm5_hc(const Glm5HcWeightManifest &m, HipGlm5Hc &out);
	int upload_kda_attention(const KdaAttnWeightManifest &a, HipLayerWeights &lw);
	int upload_dsa_indexer(const DsaIndexerWeightManifest &d, HipLayerWeights &lw);
	int upload_mamba2(const Mamba2WeightManifest &a, HipLayerWeights &lw);
	int upload_shortconv(const ShortConvWeightManifest &a, HipLayerWeights &lw);
	int upload_layer(const LayerWeightManifest &m, HipLayerWeights &lw);
	int resolve_gemma3n_kernels(const ModelConfig &cfg, uint32_t layer_start,
	                            uint32_t layer_end);
	int upload_altup_set(const TensorView *stacked, const std::vector<const TensorView *> &list,
	                     std::vector<HipWeight> &out);
	int upload_altup_projections(const AltUpWeightManifest &m);
	int upload_mtp_block(const MtpWeightManifest &m);
	int launch_embed(void *out_ptr, uint32_t n_tokens, int32_t single_tok_id) const;
	int launch_vec_scale(void *x, uint64_t count, float scale) const;
	int launch_final_logit_softcap(void *logits, uint64_t count) const;
	int launch_rmsnorm(void *x, uint32_t x_elem_offset, void *w, void *out, uint32_t n_rows,
	                   uint32_t dim, float eps) const;
	int launch_matmul(void *x, uint32_t n_tokens, const HipWeight &w, void *bias,
	                  void *y) const;
	int launch_matmul_fp32(void *x, uint32_t n_tokens, const HipWeight &w, void *bias,
	                       void *y) const;
	int launch_add_residual(void *h, void *delta, uint32_t count) const;
	int launch_add_residual_rmsnorm(void *h, void *delta, void *w, void *out, uint32_t n_rows,
	                                uint32_t dim, float eps) const;
	int launch_zero_f32(void *dst, uint32_t count) const;
	int launch_concat_2d(void *a, void *b, void *out, uint32_t n_rows, uint32_t dim_a,
	                     uint32_t dim_b) const;
	int launch_pack_f16(void *src_f32, void *dst_f16_base, uint64_t half_offset,
	                    uint32_t count) const;
	int launch_unpack_f16(void *src_f16_base, void *dst_f32, uint64_t half_offset,
	                      uint32_t count) const;
	int launch_add_f16(void *src_f16_base, void *dst_f32, uint64_t half_offset,
	                   uint32_t count) const;
	int launch_mhc_broadcast(void *emb, void *res_hc, uint32_t n_tokens) const;
	int launch_mhc_rmsnorm(void *res_hc, uint32_t x_elem_offset, void *w_norm, void *xn,
	                       uint32_t n_tokens) const;
	int launch_mhc_mean_collapse(void *res_hc, void *out, uint32_t n_tokens) const;
	int run_mhc_pre_mix(void *res_hc, uint32_t x_elem_offset, const HipMhcWeights &hc,
	                    uint32_t n_tokens, void *mixed_out, void *inject_out) const;
	int run_mhc_post_combine(void *res_hc, void *block_out, void *inject,
	                         uint32_t n_tokens) const;
	int run_ple_block_range(const HipLayerWeights &lw, HipLayerState &st, void *ple_in,
	                        void *hidden_ptr, uint32_t n_tokens, uint32_t slot_id,
	                        const uint32_t *batch_slot_ids) const;
	int run_ple_block_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                       uint32_t slot_id, const uint32_t *batch_slot_ids) const;
	bool should_run_qsa_sparse(const HipLayerWeights &lw, uint32_t end_pos) const;
	int run_qsa_pool_range(const HipLayerWeights &lw, HipLayerState &st, uint32_t b_start,
	                       uint32_t b_end, uint32_t slot_id = 0u) const;
	int run_full_attention_qkv_prep(const HipLayerWeights &lw, uint32_t n_tokens,
	                                void **out_q_active, void *norm_in = nullptr) const;
	const void *rope_table_for(const HipLayerState &st) const;
	float rope_mscale_for(const HipLayerState &st) const;
	int launch_rope(void *vec, uint32_t n_tokens, uint32_t n_heads, uint32_t hd, uint32_t rdim,
	                uint32_t pos, uint32_t neox, bool use_step_args, const void *inv_freq,
	                float mscale) const;
	int launch_q_temp_scale(void *q, uint32_t n_tokens, uint32_t n_heads, uint32_t hd,
	                        uint32_t pos_base, bool is_batched, bool use_step_args) const;
	int launch_kv_write_paged(void *k_in, void *v_in, void *k_pool, void *v_pool,
	                          uint32_t n_tokens, uint32_t slot_id, uint32_t pos_base,
	                          bool is_batched, uint32_t ring_blocks,
	                          const GraphDecodeStep *ind = nullptr, uint32_t nkvh_in = 0u,
	                          uint32_t hd_in = 0u) const;
	int launch_gqa_paged_or_splitk(void *q_in, void *k_pool, void *v_pool, void *gate_in,
	                               void *out_buf, uint32_t n_items, uint32_t slot_id,
	                               uint32_t pos_base, uint32_t max_seq, bool has_output_gate,
	                               bool is_batched, uint32_t sliding_window,
	                               uint32_t ring_blocks, void *sinks = nullptr,
	                               const GraphDecodeStep *ind = nullptr, uint32_t nkvh_in = 0u,
	                               uint32_t hd_in = 0u, void *bidir_max_k = nullptr) const;
	int launch_qsa_sparse_attn(void *q_in, void *k_pool, void *v_pool, void *gate_in,
	                           void *out_buf, uint32_t n_tokens, uint32_t slot_id, uint32_t pos,
	                           uint32_t qsa_kpool, uint32_t n_sel_blk, bool has_output_gate,
	                           const GraphDecodeStep *ind = nullptr) const;
	int run_full_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                       uint32_t n_tokens, uint32_t slot_id = 0u, bool is_mtp = false,
	                       const GraphDecodeStep *ind = nullptr, void *norm_in = nullptr) const;
	int run_full_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
	                               const uint32_t *slot_ids, const uint32_t *positions,
	                               uint32_t n_items, void *norm_in = nullptr) const;
	bool deltanet_chunk_dispatch_ok(uint32_t n_tokens, bool record_history) const;
	int launch_matmul_split_pair(void *x, uint32_t n_tokens, const HipWeight &w, uint32_t a_dim,
	                             uint32_t b_dim, void *out_a, void *out_b) const;
	int run_linear_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                         uint32_t slot_id = 0u) const;
	int run_linear_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
	                                 uint32_t n_items) const;
	int launch_relu2(void *x, uint64_t count) const;
	int launch_block_residual(void *h, void *delta, uint32_t count) const;
	int run_mamba2_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                     uint32_t slot_id, bool batched) const;
	int run_shortconv_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                        uint32_t slot_id, bool batched) const;
	bool mla_flash_dims_ok() const;
	bool mla_decompress_prefill_ok(uint32_t n_tokens) const;
	bool mla_scratch_wanted() const;
	bool mla_prefill_scratch_wanted() const;
	uint32_t mla_prefill_chunk_keys() const;
	uint32_t mla_split_capacity() const;
	uint32_t mla_abs_items() const;
	bool kda_scratch_wanted() const;
	bool dsa_scratch_wanted() const;
	bool moe_layer_uses_limited_path(const HipLayerWeights &lw) const;
	bool moe_limit_scratch_wanted() const;
	uint32_t mla_split_count(uint32_t n_items, uint32_t max_seq) const;
	MlaCacheView mla_cache_view(bool contiguous) const;
	int launch_mla_rope(void *vec, uint32_t n_tokens, uint32_t n_heads, uint32_t row_stride,
	                    uint32_t head_stride, uint32_t rope_offset, uint32_t pos_base,
	                    bool batched) const;
	int launch_mla_kv_commit(const HipLayerWeights &lw, void *k_cache, uint32_t n_tokens,
	                         uint32_t slot_id, uint32_t pos_base, bool batched,
	                         bool contiguous) const;
	int mla_project_and_commit(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                           uint32_t slot_id, uint32_t pos, bool batched, bool is_mtp) const;
	int mla_attend_absorbed(const HipLayerWeights &lw, void *k_cache, uint32_t n_items,
	                        uint32_t slot_id, uint32_t pos_base, bool batched,
	                        uint32_t batched_max_seq, bool contiguous) const;
	int mla_attend_decompressed(const HipLayerWeights &lw, void *k_cache, uint32_t n_tokens,
	                            uint32_t slot_id, uint32_t pos, bool contiguous) const;
	int run_mla_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                      uint32_t n_tokens, uint32_t slot_id, bool is_mtp) const;
	int run_mla_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
	                              const uint32_t *positions, uint32_t n_items) const;
	int run_glm5_hc_pre(const HipGlm5Hc &hc, void *norm_w, uint32_t n_tokens) const;
	int run_glm5_hc_post(void *branch, uint32_t n_tokens) const;
	int run_kda_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                      uint32_t slot_id, bool batched) const;
	uint32_t dsa_dense_prefix(uint32_t pos, uint32_t n) const;
	uint32_t dsa_idx_rows(const HipLayerState &st) const;
	int dsa_index_commit(const HipLayerWeights &lw, const HipLayerState &st, uint32_t n_tokens,
	                     uint32_t slot_id, uint32_t pos, bool batched) const;
	int dsa_pool_range(const HipLayerWeights &lw, HipLayerState &st, uint32_t slot,
	                   uint32_t pos, uint32_t n) const;
	int dsa_attend_sparse(const HipLayerWeights &lw, const HipLayerState &st, void *k_cache,
	                      uint32_t first, uint32_t n_items, uint32_t slot_id, uint32_t pos,
	                      bool batched, uint32_t batched_max_pos, bool contiguous) const;
	int run_dsa_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                      uint32_t n_tokens, uint32_t slot_id, bool is_mtp) const;
	int run_dsa_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
	                              const uint32_t *slots, const uint32_t *positions,
	                              uint32_t n_items) const;
	int run_attention_sublayer_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                                uint32_t n_tokens, uint32_t slot_id,
	                                const uint32_t *batch_slots,
	                                const uint32_t *batch_positions, bool is_mtp = false,
	                                const GraphDecodeStep *ind = nullptr,
	                                HipScopeLayerCtx *scope_ctx = nullptr,
	                                bool pre_attn_norm_done = false,
	                                bool defer_post_residual = false) const;
	int run_pre_ffn_norm(const HipLayerWeights &lw, uint32_t n_tokens) const;
	int run_post_ffn_residual(const HipLayerWeights &lw, uint32_t n_tokens,
	                          void *ffn_out) const;
	int run_dense_swiglu_body(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                          void *x_in = nullptr) const;
	int launch_moe_router_topk(const HipLayerWeights &lw, uint32_t n_tokens) const;
	int run_moe_router_logits_and_topk(const HipLayerWeights &lw, void *router_in,
	                                   uint32_t n_tokens, void *scaled_scratch) const;
	int stream_moe_expert_planes(const TensorView &tv, const HipExpertWeight &ew,
	                             uint32_t global_expert, uint32_t slot, uint64_t &copied) const;
	int stream_moe_expert_bias(const TensorView &tv, uint32_t d_out, void *dev_base,
	                           uint32_t global_expert, uint32_t slot, uint64_t &copied) const;
	int stream_moe_expert_to_slot(const HipLayerWeights &lw, const MoeSlotUpload &up,
	                              uint64_t &copied) const;
	int run_moe_cached_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                           void *x_in) const;
	int run_moe_local_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                          void *x_in = nullptr) const;
	int run_moe_local_experts_core(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                               void *x_in = nullptr) const;
	int expert_weight_view(const HipExpertWeight &ew, uint32_t local, HipWeight &out) const;
	int run_moe_limited_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                            void *x_in = nullptr) const;
	bool moe_layer_supports_grouped(const HipLayerWeights &lw,
	                                uint32_t max_sorted_rows = 0u) const;
	bool moe_group_scratch_wanted() const;
	bool hybrid_scratch_wanted() const;
	uint32_t moe_latent_max_dim() const;
	bool dn_chunk_scratch_wanted() const;
	bool use_grouped_moe(const HipLayerWeights &lw, uint32_t n_tokens) const;
	int run_moe_grouped_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                            const HipExpertWeight &gate_w, const HipExpertWeight &up_w,
	                            void *x_in = nullptr) const;
	int run_shared_expert_add(const HipLayerWeights &lw, uint32_t n_tokens, void *moe_out,
	                          bool fuse_hidden_residual = false, void *next_norm_w = nullptr,
	                          void *x_in = nullptr) const;
	int run_full_layer_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                        uint32_t n_tokens, uint32_t slot_id, const uint32_t *batch_slots,
	                        const uint32_t *batch_positions, bool is_mtp = false,
	                        const GraphDecodeStep *ind = nullptr,
	                        HipScopeLayerCtx *scope_ctx = nullptr,
	                        bool pre_attn_norm_done = false, void *next_norm_w = nullptr) const;
	int run_layer_epilogue(const HipLayerWeights &lw, uint32_t n_tokens, bool batched) const;
	int run_full_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                   uint32_t n_tokens, uint32_t slot_id = 0u, bool is_mtp = false,
	                   const GraphDecodeStep *ind = nullptr) const;
	int run_instrumented_layer(uint32_t layer, const HipLayerWeights &lw, HipLayerState &st,
	                           uint32_t pos, uint32_t n_tokens, uint32_t slot_id,
	                           const uint32_t *batch_slots, const uint32_t *batch_positions,
	                           const GraphDecodeStep *ind, bool capture_scope, bool batched);
	int enqueue_export_f32_to_shared(void *src_f32, size_t n_elems,
	                                 const struct macrdna_metal_buf_info &info,
	                                 size_t byte_offset, bool wire_f32);
	int enqueue_import_f32_from_shared(const struct macrdna_metal_buf_info &info,
	                                   size_t byte_offset, void *dst_f32, size_t n_elems,
	                                   bool wire_f32);
	int export_f32_buf_to_shared(void *src_f32, size_t n_elems, macrdna_metal_buf_t *shared,
	                             size_t byte_offset, bool wire_f32);
	int import_f32_buf_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                               void *dst_f32, size_t n_elems, bool wire_f32);
	int copy_recurrent_states(bool to_snapshot);
	int copy_vram_and_shared(void *vram_ptr, const struct macrdna_metal_buf_info &info,
	                         size_t shared_offset, size_t bytes, bool is_export);
	int resolve_lora_kernels(std::string *err);
	void release_lora_adapter(HipLoraAdapter &a);
	void clear_lora_adapters();
	void tag_weight_lora_key(const HipWeight &w, LoraSlotKey key);
	void tag_model_lora_keys();
	const HipWeight *find_loaded_base_weight(LoraSlotKey key) const;
	void rebuild_active_lora_map();
	bool has_active_lora_for_key(LoraSlotKey key) const;
	bool has_active_lora_for_weight(const HipWeight *w) const;
	static size_t lora_tmp_bytes_for_rank(uint32_t rank, uint32_t n_tokens);
	int ensure_lora_tmp_buf(size_t need_bytes) const;
	int ensure_lora_tmp_for_scratch() const;
	int apply_active_loras_for_weight(const void *x, uint32_t n_tokens, const HipWeight &w,
	                                  void *y) const;
	SidecarHipHost *sidecar_hip_host();
	const SidecarHipHost *sidecar_hip_host() const;
	void snapshot_sidecar_bridge(SidecarTargetBridge &out_bridge,
	                             HipSidecarCoreKernels &out_kernels, void *&out_dummy_buf,
	                             MatmulPath &out_matmul_path,
	                             uint32_t &out_fast_prefill_min_tokens,
	                             HeadScreenMode &out_head_screen_mode,
	                             bool &out_tap_capture_ready) const;
	static void sidecar_snapshot_thunk(void *ctx, SidecarTargetBridge &out_bridge,
	                                   HipSidecarCoreKernels &out_kernels, void *&out_dummy_buf,
	                                   MatmulPath &out_matmul_path,
	                                   uint32_t &out_fast_prefill_min_tokens,
	                                   HeadScreenMode &out_head_screen_mode,
	                                   bool &out_tap_capture_ready);
	static int sidecar_validate_taps_thunk(void *ctx, const std::vector<uint32_t> &ids,
	                                       std::string *why);
	static void sidecar_on_loaded_thunk(void *ctx, const std::vector<uint32_t> &tap_layers);
	static void sidecar_on_tap_resolved_thunk(void *ctx, hipFunction_t tap_fn);
	static void sidecar_clear_stage_rows_thunk(void *ctx);
	static void sidecar_mark_dirty_thunk(void *ctx);
	static int sidecar_sync_thunk(void *ctx);
	static int sidecar_apply_lm_head_lora_thunk(void *ctx, const void *x, uint32_t n_tokens,
	                                            void *y);
	HipSidecarTargetBridge make_sidecar_bridge();
	void clear_head_screen_weights();
	void clear_head_screen_scratch();
	int ensure_head_screen_scratch(uint32_t out_tokens, uint32_t B, uint32_t H);
	void stage_head_screen(const ModelWeightManifest &manifest, const ModelStore &store);
	const char *log_component() const;
	static bool layer_uses_mhc(const HipLayerWeights &lw);
	static bool plan_wants_lens_for_layer(const scope::ScopePlan &plan, uint32_t layer);
	bool scope_capture_for_step(uint32_t n_tokens, bool batched) const;
	bool scope_has_intervention_for_step(uint32_t n_tokens, bool batched) const;
	bool scope_active_for_step(uint32_t n_tokens, bool batched) const;
	bool scope_disable_lookup_slot() const;
	bool scope_disable_lookup_item(uint32_t item_idx) const;
	int scope_apply_steering_positions(uint32_t layer, uint32_t pos_base,
	                                   const uint32_t *batch_positions, uint32_t n_tokens,
	                                   bool batched);
	int scope_apply_steering(uint32_t layer, uint32_t pos_base, const BatchItem *items,
	                         uint32_t n_tokens, bool batched);
	bool scope_wants_writes(uint32_t n_tokens, bool batched) const;
	bool scope_wants_routing(uint32_t n_tokens, bool batched) const;
	bool scope_wants_lens_for_layer(uint32_t layer, uint32_t n_tokens, bool batched) const;
	void scope_prepare_capture(const scope::ScopePlan &plan,
	                           scope::ScopeStepCapture &cap) const;
	void scope_prepare_step(uint32_t n_tokens, bool batched) const;
	int read_back_scope_hidden(uint32_t n_tokens, bool batched, std::vector<float> &out) const;
	int read_back_mhc_reads(const HipLayerWeights &lw, uint32_t n_tokens, bool batched,
	                        std::vector<float> &out_reads) const;
	int read_back_moe_routing(uint32_t n_tokens, bool batched, std::vector<int32_t> &ids_out,
	                          std::vector<float> &wts_out) const;
	void scope_record_reads(uint32_t layer, const float *read_shares, uint32_t n_tokens,
	                        bool batched) const;
	void scope_record_routing(uint32_t layer, const int32_t *exp_ids, const float *exp_weights,
	                          uint32_t n_tokens, bool batched, bool has_all_rows) const;
	void scope_record_writes_and_lens_row(uint32_t layer, const float *before,
	                                      const float *after, const scope::ScopePlan &plan,
	                                      scope::ScopeStepCapture &cap) const;
	void scope_record_writes_and_lens(uint32_t layer, const std::vector<float> &h_before,
	                                  const std::vector<float> &h_after, uint32_t n_tokens,
	                                  bool batched) const;

	TensorView gemma4_ple_model_proj_fused_{};
	bool gemma4_ple_model_proj_is_fused_ = false;
	mutable std::vector<std::vector<uint8_t>> moe_bias_plane_scratch_;
};

} /* namespace cinder::hip_internal */

#endif /* CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_IMPL_H */
