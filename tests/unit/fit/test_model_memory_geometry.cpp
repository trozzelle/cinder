/*
 * Cinder Unit Tests: tests/test_model_memory_geometry.cpp
 *
 * Zero-GPU tests for engine/model_memory_geometry.{h,cpp}:
 *  - Asymmetric SWA/Full partition ownership pricing (no linear depth apportionment)
 *  - Actual prefill_chunk SWA ring sizing (no hardcoded 512 fallback)
 *  - Modality placement truth (SingleHip Audio-VLM, Vision vs Audio-VLM across ExecModes)
 *  - BackendStateGeometry parity against BackendStateCoordinator allocations across
 *    Mamba2, ShortConv, Mla, Glm5Next (KDA + DSA + MTP), Gemma3n (PLE + shared KV),
 *    and Qwen35 (GatedDeltaNet + SWA)
 *  - Drafter sizing monotonicity and MLA/partition scratch estimators
 */
#include "backend/common/backend_state_coordinator.h"
#include "fit/model_fit.h"
#include "fit/model_memory_geometry.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

using namespace cinder;

class CapturingStateAdapter final : public DeviceStateAdapter
{
public:
	DeviceStateAllocPlan last_plan{};
	bool allocated = false;

	int alloc_device_state(const DeviceStateAllocPlan &plan,
	                       const KvBlockPool & /*initial_pool*/) override
	{
		last_plan = plan;
		allocated = true;
		return 0;
	}

	void reset_slot_non_kv(uint32_t /*slot_id*/, bool /*do_sync*/) override {}
	void reset_all_non_kv() override {}
	int transfer_batch(const StateTransferBatch & /*batch*/) override
	{
		return 0;
	}
};

ModelConfig make_asymmetric_swa_full_cfg()
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma3;
	cfg.n_layers = 12u;
	cfg.d_model = 2048u;
	cfg.n_heads = 16u;
	cfg.n_kv_heads = 4u;
	cfg.head_dim = 128u;
	cfg.max_seq_len = 32768u;
	cfg.sliding_window = 1024u;
	cfg.layer_kinds.assign(12u, LayerKind::FullAttention);
	cfg.layer_sliding_windows.assign(12u, 1024u);
	cfg.layer_sliding_windows[5] = 0u;
	cfg.layer_sliding_windows[11] = 0u;
	return cfg;
}

void test_asymmetric_swa_full_partition_pricing()
{
	const ModelConfig cfg = make_asymmetric_swa_full_cfg();
	const uint32_t ctx_len = 32768u;
	const uint32_t chunk = 128u;
	const uint32_t n_slots = 2u;

	const LayerStateBreakdown swa_layer =
		estimate_layer_state_breakdown(cfg, 0u, ctx_len, chunk, KvCacheType::F16,
	                                       KvCacheType::F16, RecurrentStateFormat::Fp32);
	const LayerStateBreakdown full_layer =
		estimate_layer_state_breakdown(cfg, 5u, ctx_len, chunk, KvCacheType::F16,
	                                       KvCacheType::F16, RecurrentStateFormat::Fp32);

	assert(swa_layer.kv_bytes_per_token == 0u);
	assert(swa_layer.swa_ring_bytes_per_slot > 0u);
	assert(full_layer.kv_bytes_per_token == 4ull * 2ull * 128ull * sizeof(uint16_t));
	assert(full_layer.swa_ring_bytes_per_slot == 0u);

	/* Partition [0, 5) owns 5 SWA layers and 0 full-attention layers. */
	const PartitionStateEstimate first_part = estimate_partition_state_bytes(
		cfg, 0u, 5u, ctx_len, chunk, n_slots, n_slots, 0u, KvCacheType::F16,
		KvCacheType::F16, RecurrentStateFormat::Fp32);
	assert(first_part.kv_bytes_per_token == 0u);
	assert(first_part.fixed_swa_ring_bytes ==
	       5ull * n_slots * swa_layer.swa_ring_bytes_per_slot);
	assert(first_part.total_bytes(ctx_len, n_slots) == first_part.fixed_swa_ring_bytes);

	/* Partition [5, 12) owns BOTH full-attention layers (5, 11) + 5 SWA layers. */
	const PartitionStateEstimate second_part = estimate_partition_state_bytes(
		cfg, 5u, 12u, ctx_len, chunk, n_slots, n_slots, 0u, KvCacheType::F16,
		KvCacheType::F16, RecurrentStateFormat::Fp32);
	assert(second_part.kv_bytes_per_token == 2ull * full_layer.kv_bytes_per_token);
	assert(second_part.fixed_swa_ring_bytes ==
	       5ull * n_slots * swa_layer.swa_ring_bytes_per_slot);

	/* Single full-attention slice [5, 6) has zero SWA ring bytes. */
	const PartitionStateEstimate single_full = estimate_partition_state_bytes(
		cfg, 5u, 6u, ctx_len, chunk, n_slots, n_slots, 0u, KvCacheType::F16,
		KvCacheType::F16, RecurrentStateFormat::Fp32);
	assert(single_full.kv_bytes_per_token == full_layer.kv_bytes_per_token);
	assert(single_full.fixed_swa_ring_bytes == 0u);

	/* Partition [0, 5) + [5, 12) equals full [0, 12) exactly. */
	const PartitionStateEstimate whole = estimate_partition_state_bytes(
		cfg, 0u, 12u, ctx_len, chunk, n_slots, n_slots, 0u, KvCacheType::F16,
		KvCacheType::F16, RecurrentStateFormat::Fp32);
	assert(first_part.total_bytes(ctx_len, n_slots) +
	               second_part.total_bytes(ctx_len, n_slots) ==
	       whole.total_bytes(ctx_len, n_slots));

	std::printf("[PASS] test_asymmetric_swa_full_partition_pricing\n");
}

void test_swa_ring_uses_actual_prefill_chunk()
{
	const ModelConfig cfg = make_asymmetric_swa_full_cfg();

	const LayerStateBreakdown b128 =
		estimate_layer_state_breakdown(cfg, 0u, 32768u, 128u, KvCacheType::F16,
	                                       KvCacheType::F16, RecurrentStateFormat::Fp32);
	const LayerStateBreakdown b512 =
		estimate_layer_state_breakdown(cfg, 0u, 32768u, 512u, KvCacheType::F16,
	                                       KvCacheType::F16, RecurrentStateFormat::Fp32);
	const LayerStateBreakdown b2048 =
		estimate_layer_state_breakdown(cfg, 0u, 32768u, 2048u, KvCacheType::F16,
	                                       KvCacheType::F16, RecurrentStateFormat::Fp32);
	const LayerStateBreakdown b0 =
		estimate_layer_state_breakdown(cfg, 0u, 32768u, 0u, KvCacheType::F16,
	                                       KvCacheType::F16, RecurrentStateFormat::Fp32);

	assert(b128.swa_ring_bytes_per_slot > 0u);
	assert(b0.swa_ring_bytes_per_slot == b128.swa_ring_bytes_per_slot);
	assert(b512.swa_ring_bytes_per_slot > b128.swa_ring_bytes_per_slot);
	assert(b2048.swa_ring_bytes_per_slot > b512.swa_ring_bytes_per_slot);

	std::printf("[PASS] test_swa_ring_uses_actual_prefill_chunk\n");
}

void test_modality_placement_truth()
{
	assert(resolve_audio_vlm_gpu(ExecMode::SingleHip, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Hip);
	assert(resolve_audio_vlm_gpu(ExecMode::SingleCpu, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Cpu);
	assert(resolve_audio_vlm_gpu(ExecMode::LayerSplit, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Metal);
	assert(resolve_audio_vlm_gpu(ExecMode::SingleMetal, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Metal);

	assert(resolve_vision_gpu(ExecMode::SingleCpu, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Cpu);
	assert(resolve_vision_gpu(ExecMode::SingleHip, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Metal);
	assert(resolve_vision_gpu(ExecMode::LayerSplit, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Metal);
	assert(resolve_vision_gpu(ExecMode::SingleMetal, VisionGpuChoice::Auto) ==
	       VisionGpuChoice::Metal);

	/* Explicit device requests override Auto mode logic. */
	assert(resolve_vision_gpu(ExecMode::SingleMetal, VisionGpuChoice::Hip) ==
	       VisionGpuChoice::Hip);
	assert(resolve_vision_gpu(ExecMode::SingleHip, VisionGpuChoice::Disabled) ==
	       VisionGpuChoice::Disabled);
	assert(resolve_audio_vlm_gpu(ExecMode::SingleHip, VisionGpuChoice::Metal) ==
	       VisionGpuChoice::Metal);
	assert(resolve_audio_vlm_gpu(ExecMode::SingleMetal, VisionGpuChoice::Disabled) ==
	       VisionGpuChoice::Disabled);

	std::printf("[PASS] test_modality_placement_truth\n");
}

void verify_coordinator_parity(const ModelConfig &cfg, const BackendStateGeometryOptions &opts,
                               uint32_t ctx_len, uint32_t chunk, uint32_t n_slots, KvCacheType kv_k,
                               KvCacheType kv_v, RecurrentStateFormat live_fmt,
                               uint32_t kv_pool_tokens = 0u)
{
	const BackendStateGeometry geom = build_backend_state_geometry(cfg, 0u, cfg.n_layers, opts);
	assert(geom.layers.size() == cfg.n_layers);

	BackendStateCoordinator coord;
	coord.configure(geom);

	KvPoolConfig pool_cfg{};
	pool_cfg.max_seq_len = ctx_len;
	pool_cfg.max_slots = n_slots;
	pool_cfg.kv_pool_tokens = kv_pool_tokens;
	pool_cfg.kv_type_k = kv_k;
	pool_cfg.kv_type_v = kv_v;
	pool_cfg.live_state_format = live_fmt;
	pool_cfg.cached_state_format = live_fmt;
	pool_cfg.prefill_chunk = chunk;

	CapturingStateAdapter adapter;
	const int rc = coord.alloc_state_paged(pool_cfg, adapter);
	assert(rc == 0);
	assert(adapter.allocated);

	uint64_t full_kv_layers_owned = 0u;
	uint64_t est_full_kv_tok = 0u;
	uint64_t est_swa_total = 0u;
	uint64_t est_rec_per_slot = 0u;
	uint64_t coord_swa_total = 0u;
	uint64_t coord_rec_per_slot = 0u;

	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		const LayerStateBreakdown bd = estimate_layer_state_breakdown(
			cfg, l, ctx_len, chunk, kv_k, kv_v, live_fmt, /*include_paged_kv=*/true);
		const StateLayerDesc &ld = geom.layers[l];

		if (bd.kv_bytes_per_token > 0u) {
			full_kv_layers_owned++;
			est_full_kv_tok = bd.kv_bytes_per_token;
		}
		est_swa_total += static_cast<uint64_t>(n_slots) * bd.swa_ring_bytes_per_slot;
		coord_swa_total += static_cast<uint64_t>(adapter.last_plan.layer_swa_k_bytes[l]) +
		                   static_cast<uint64_t>(adapter.last_plan.layer_swa_v_bytes[l]);
		assert(static_cast<uint64_t>(n_slots) * bd.swa_ring_bytes_per_slot ==
		       static_cast<uint64_t>(adapter.last_plan.layer_swa_k_bytes[l]) +
		               static_cast<uint64_t>(adapter.last_plan.layer_swa_v_bytes[l]));

		est_rec_per_slot += bd.recurrent_bytes_per_slot;
		const uint64_t expected_ple =
			opts.has_any_ple ? static_cast<uint64_t>(ld.ple_conv_bytes) : 0u;
		coord_rec_per_slot += static_cast<uint64_t>(ld.conv_bytes) +
		                      static_cast<uint64_t>(coord.layer_live_s_bytes(l)) +
		                      expected_ple;
		assert(bd.recurrent_bytes_per_slot ==
		       static_cast<uint64_t>(ld.conv_bytes) +
		               static_cast<uint64_t>(coord.layer_live_s_bytes(l)) + expected_ple);
	}

	assert(est_swa_total == coord_swa_total);
	assert(est_rec_per_slot == coord_rec_per_slot);

	const PartitionStateEstimate part = estimate_partition_state_bytes(
		cfg, 0u, cfg.n_layers, ctx_len, chunk, n_slots, n_slots, 0u, kv_k, kv_v, live_fmt,
		/*include_paged_kv=*/true);
	assert(part.fixed_swa_ring_bytes == coord_swa_total);
	assert(part.recurrent_bytes == static_cast<uint64_t>(n_slots) * coord_rec_per_slot);

	const uint64_t num_blocks =
		KvBlockPool::default_pool_blocks(n_slots, ctx_len, kv_pool_tokens);
	const uint64_t paged_kv_bytes =
		num_blocks * static_cast<uint64_t>(kKvBlockSize) * part.kv_bytes_per_token;

	if (full_kv_layers_owned > 0u) {
		assert(adapter.last_plan.has_paged_kv);
		assert(adapter.last_plan.num_blocks == num_blocks);
		const uint64_t single_pool_bytes =
			static_cast<uint64_t>(adapter.last_plan.k_pool_bytes) +
			static_cast<uint64_t>(adapter.last_plan.v_pool_bytes);
		assert(paged_kv_bytes == full_kv_layers_owned * single_pool_bytes);
		assert(num_blocks * static_cast<uint64_t>(kKvBlockSize) * est_full_kv_tok ==
		       single_pool_bytes);
	} else {
		assert(!adapter.last_plan.has_paged_kv);
		assert(part.kv_bytes_per_token == 0u);
		assert(paged_kv_bytes == 0u);
	}
	assert(part.total_bytes(ctx_len, n_slots, kv_pool_tokens) ==
	       paged_kv_bytes + coord_swa_total + part.indexer_bytes +
	               static_cast<uint64_t>(n_slots) * coord_rec_per_slot);
}

void test_build_backend_state_geometry_all_families()
{
	const uint32_t ctx_len = 1024u;
	const uint32_t chunk = 128u;
	const uint32_t n_slots = 2u;

	BackendStateGeometryOptions hip_opts{};
	hip_opts.magic = 0x48534E50u;
	hip_opts.supports_swa_ring = true;
	hip_opts.guard_swa_by_kv = true;

	BackendStateGeometryOptions metal_opts{};
	metal_opts.magic = 0x4D534E50u;
	metal_opts.require_4b_align = true;
	metal_opts.require_mtl_buffer = true;
	metal_opts.supports_swa_ring = true;
	metal_opts.mla_single_kv_head = true;

	/* 1. Mamba2 + FullAttention hybrid */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::NemotronH;
		cfg.n_layers = 4u;
		cfg.d_model = 1024u;
		cfg.n_heads = 8u;
		cfg.n_kv_heads = 2u;
		cfg.head_dim = 128u;
		cfg.ssm_conv_kernel = 4u;
		cfg.ssm_qkv_dim = 1280u;
		cfg.ssm_val_heads = 16u;
		cfg.ssm_key_dim = 64u;
		cfg.ssm_val_dim = 64u;
		cfg.layer_kinds = {LayerKind::Mamba2, LayerKind::Mamba2, LayerKind::FullAttention,
		                   LayerKind::MoeOnly};
		verify_coordinator_parity(cfg, hip_opts, ctx_len, chunk, n_slots, KvCacheType::F16,
		                          KvCacheType::F16, RecurrentStateFormat::Fp32);
	}

	/* 2. ShortConv + FullAttention (LFM2) */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Lfm2;
		cfg.n_layers = 3u;
		cfg.d_model = 1024u;
		cfg.n_heads = 16u;
		cfg.n_kv_heads = 4u;
		cfg.head_dim = 64u;
		cfg.shortconv_l_cache = 4u;
		cfg.layer_kinds = {LayerKind::ShortConv, LayerKind::ShortConv,
		                   LayerKind::FullAttention};
		verify_coordinator_parity(cfg, hip_opts, ctx_len, chunk, n_slots, KvCacheType::F16,
		                          KvCacheType::F16, RecurrentStateFormat::Fp32);
	}

	/* 3. DeepSeek MLA */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::DeepSeekMla;
		cfg.n_layers = 2u;
		cfg.d_model = 2048u;
		cfg.n_heads = 16u;
		cfg.n_kv_heads = 1u;
		cfg.head_dim = 128u;
		cfg.mla.q_lora_rank = 512u;
		cfg.mla.kv_lora_rank = 512u;
		cfg.mla.qk_nope_head_dim = 128u;
		cfg.mla.qk_rope_head_dim = 64u;
		cfg.mla.v_head_dim = 128u;
		cfg.layer_kinds = {LayerKind::FullAttention, LayerKind::FullAttention};

		const BackendStateGeometry mg =
			build_backend_state_geometry(cfg, 0u, cfg.n_layers, metal_opts);
		assert(mg.latent_kv);
		assert(mg.n_kv_heads == 1u);
		assert(mg.head_dim == cfg.mla.kv_row_elems());
		assert(mg.require_4b_align && mg.require_mtl_buffer);

		verify_coordinator_parity(cfg, metal_opts, ctx_len, chunk, n_slots,
		                          KvCacheType::F16, KvCacheType::F16,
		                          RecurrentStateFormat::Fp32);
	}

	/* 4. Glm5Next (KdaLinearAttention + DsaMla + MTP) */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Glm5Next;
		cfg.n_layers = 2u;
		cfg.n_mtp_layers = 1u;
		cfg.d_model = 2048u;
		cfg.n_heads = 16u;
		cfg.n_kv_heads = 1u;
		cfg.head_dim = 128u;
		cfg.mla.q_lora_rank = 512u;
		cfg.mla.kv_lora_rank = 512u;
		cfg.mla.qk_nope_head_dim = 128u;
		cfg.mla.qk_rope_head_dim = 64u;
		cfg.mla.v_head_dim = 128u;
		cfg.glm5.kda.num_heads = 16u;
		cfg.glm5.kda.head_dim = 64u;
		cfg.glm5.kda.conv_kernel = 4u;
		cfg.glm5.dsa.n_heads = 16u;
		cfg.glm5.dsa.head_dim = 64u;
		cfg.glm5.dsa.kpool = 8u;
		cfg.glm5.dsa.topk = 64u;
		cfg.layer_kinds = {LayerKind::KdaLinearAttention, LayerKind::DsaMla};

		BackendStateGeometryOptions glm_opts = hip_opts;
		glm_opts.has_mtp = true;
		glm_opts.mtp_has_dsa = true;
		const BackendStateGeometry gg =
			build_backend_state_geometry(cfg, 0u, cfg.n_layers, glm_opts);
		assert(gg.has_mtp);
		assert(gg.mtp_dsa_idx_dim == 64u);
		assert(gg.layers[1].dsa_idx_dim == 64u);

		verify_coordinator_parity(cfg, glm_opts, ctx_len, chunk, n_slots, KvCacheType::F16,
		                          KvCacheType::F16, RecurrentStateFormat::Bf16);
	}

	/* 5. Gemma3n (PLE + SWA + KV-sharing consumer) */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Gemma3;
		cfg.n_layers = 4u;
		cfg.d_model = 1536u;
		cfg.n_heads = 8u;
		cfg.n_kv_heads = 2u;
		cfg.head_dim = 256u;
		cfg.sliding_window = 512u;
		cfg.ple_n_heads = 4u;
		cfg.ple_head_dim = 64u;
		cfg.ple_conv_kernel = 4u;
		cfg.ple_ngram_size = 2u;
		cfg.ple_layers = {0u, 2u};
		cfg.layer_kinds = {LayerKind::FullAttention, LayerKind::FullAttention,
		                   LayerKind::FullAttention, LayerKind::FullAttention};
		cfg.layer_sliding_windows = {512u, 0u, 512u, 0u};
		cfg.layer_kv_source = {-1, -1, -1, 1}; /* layer 3 shares KV from layer 1 */

		BackendStateGeometryOptions g3_opts = hip_opts;
		g3_opts.has_any_ple = true;
		const BackendStateGeometry g3g =
			build_backend_state_geometry(cfg, 0u, cfg.n_layers, g3_opts);
		assert(g3g.has_ple);
		assert(g3g.layers[0].ple_conv_bytes > 0u);
		assert(g3g.layers[1].ple_conv_bytes == 0u);
		assert(g3g.layers[3].kv_source_layer >= 0);

		verify_coordinator_parity(cfg, g3_opts, ctx_len, chunk, n_slots, KvCacheType::F16,
		                          KvCacheType::F16, RecurrentStateFormat::Fp32);
	}

	/* 6. Qwen35 (GatedDeltaNet LinearAttention + SWA + FullAttention) */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen35;
		cfg.n_layers = 4u;
		cfg.d_model = 2048u;
		cfg.n_heads = 16u;
		cfg.n_kv_heads = 4u;
		cfg.head_dim = 128u;
		cfg.ssm_conv_kernel = 4u;
		cfg.ssm_qkv_dim = 2048u;
		cfg.ssm_val_heads = 16u;
		cfg.ssm_key_dim = 128u;
		cfg.ssm_val_dim = 128u;
		cfg.sliding_window = 512u;
		cfg.layer_kinds = {LayerKind::LinearAttention, LayerKind::LinearAttention,
		                   LayerKind::FullAttention, LayerKind::FullAttention};
		cfg.layer_sliding_windows = {0u, 0u, 512u, 0u};

		verify_coordinator_parity(cfg, hip_opts, ctx_len, chunk, n_slots, KvCacheType::F16,
		                          KvCacheType::F16, RecurrentStateFormat::Bf16);

		/* Non-multiple-of-16 ctx_len (1000 -> 63 blocks/slot) & explicit kv_pool_tokens (500 -> 32 blocks). */
		verify_coordinator_parity(cfg, hip_opts, 1000u, chunk, n_slots, KvCacheType::F16,
		                          KvCacheType::F16, RecurrentStateFormat::Bf16);
		verify_coordinator_parity(cfg, hip_opts, 1000u, chunk, n_slots, KvCacheType::F16,
		                          KvCacheType::F16, RecurrentStateFormat::Bf16,
		                          /*kv_pool_tokens=*/500u);
	}

	/* 7. Gemma3n with opts.has_any_ple = false & MLA with compress_ratios (QSA gated off) */
	{
		ModelConfig ple_cfg{};
		ple_cfg.arch = ArchKind::Gemma3;
		ple_cfg.n_layers = 2u;
		ple_cfg.d_model = 1536u;
		ple_cfg.n_heads = 8u;
		ple_cfg.n_kv_heads = 2u;
		ple_cfg.head_dim = 256u;
		ple_cfg.ple_n_heads = 4u;
		ple_cfg.ple_head_dim = 64u;
		ple_cfg.ple_conv_kernel = 4u;
		ple_cfg.ple_ngram_size = 2u;
		ple_cfg.ple_layers = {0u};
		ple_cfg.layer_kinds = {LayerKind::FullAttention, LayerKind::FullAttention};

		BackendStateGeometryOptions no_ple_opts = hip_opts;
		no_ple_opts.has_any_ple = false;
		const BackendStateGeometry no_ple_geom =
			build_backend_state_geometry(ple_cfg, 0u, ple_cfg.n_layers, no_ple_opts);
		assert(!no_ple_geom.has_ple);
		assert(no_ple_geom.layers[0].ple_conv_bytes == 0u);
		assert(no_ple_geom.layers[1].ple_conv_bytes == 0u);

		ModelConfig mla_qsa_cfg{};
		mla_qsa_cfg.arch = ArchKind::DeepSeekMla;
		mla_qsa_cfg.n_layers = 2u;
		mla_qsa_cfg.d_model = 2048u;
		mla_qsa_cfg.n_heads = 16u;
		mla_qsa_cfg.n_kv_heads = 1u;
		mla_qsa_cfg.head_dim = 128u;
		mla_qsa_cfg.mla.q_lora_rank = 512u;
		mla_qsa_cfg.mla.kv_lora_rank = 512u;
		mla_qsa_cfg.mla.qk_nope_head_dim = 128u;
		mla_qsa_cfg.mla.qk_rope_head_dim = 64u;
		mla_qsa_cfg.mla.v_head_dim = 128u;
		mla_qsa_cfg.indexer_n_heads = 4u;
		mla_qsa_cfg.indexer_head_dim = 64u;
		mla_qsa_cfg.compress_ratios = {8u, 0u};
		mla_qsa_cfg.layer_kinds = {LayerKind::FullAttention, LayerKind::FullAttention};

		const BackendStateGeometry mla_qsa_geom = build_backend_state_geometry(
			mla_qsa_cfg, 0u, mla_qsa_cfg.n_layers, metal_opts);
		assert(!mla_qsa_geom.layers[0].has_qsa);
		assert(mla_qsa_geom.layers[0].qsa_kpool == 0u);
		const LayerStateBreakdown mla_bd = estimate_layer_state_breakdown(
			mla_qsa_cfg, 0u, 1000u, chunk, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		assert(mla_bd.indexer_bytes_per_slot == 0u);

		/* Non-MLA FullAttention with kpool > 0 but indexer_n_heads == 0 also disables QSA. */
		ModelConfig no_heads_qsa_cfg{};
		no_heads_qsa_cfg.arch = ArchKind::Qwen3;
		no_heads_qsa_cfg.n_layers = 1u;
		no_heads_qsa_cfg.d_model = 1024u;
		no_heads_qsa_cfg.n_heads = 8u;
		no_heads_qsa_cfg.n_kv_heads = 2u;
		no_heads_qsa_cfg.head_dim = 128u;
		no_heads_qsa_cfg.indexer_n_heads = 0u;
		no_heads_qsa_cfg.indexer_head_dim = 64u;
		no_heads_qsa_cfg.compress_ratios = {8u};
		no_heads_qsa_cfg.layer_kinds = {LayerKind::FullAttention};
		const BackendStateGeometry no_heads_geom =
			build_backend_state_geometry(no_heads_qsa_cfg, 0u, 1u, hip_opts);
		assert(!no_heads_geom.layers[0].has_qsa);
		assert(no_heads_geom.layers[0].qsa_kpool == 0u);
	}

	std::printf("[PASS] test_build_backend_state_geometry_all_families\n");
}

void test_qsa_dsa_exact_and_hist_slots_scoping()
{
	/* Exact per-slot QSA raw + pooled bytes (ctx_len = 1000, kpool = 16 -> 1000 + 62 + 1 = 1063 rows). */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen3;
		cfg.n_layers = 1u;
		cfg.d_model = 1024u;
		cfg.n_heads = 8u;
		cfg.n_kv_heads = 2u;
		cfg.head_dim = 128u;
		cfg.indexer_n_heads = 4u;
		cfg.indexer_head_dim = 64u;
		cfg.compress_ratios = {16u};
		cfg.layer_kinds = {LayerKind::FullAttention};

		const uint32_t ctx_len = 1000u;
		const uint32_t n_slots = 3u;
		const LayerStateBreakdown bd = estimate_layer_state_breakdown(
			cfg, 0u, ctx_len, 128u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint64_t idx_row = 64ull * sizeof(float);
		const uint64_t expected_per_slot =
			static_cast<uint64_t>(ctx_len) * idx_row +
			((static_cast<uint64_t>(ctx_len) / 16ull) + 1ull) * idx_row;
		assert(bd.indexer_bytes_per_slot == expected_per_slot);

		const PartitionStateEstimate part = estimate_partition_state_bytes(
			cfg, 0u, 1u, ctx_len, 128u, n_slots, n_slots, 0u, KvCacheType::F16,
			KvCacheType::F16, RecurrentStateFormat::Fp32);
		assert(part.indexer_bytes == static_cast<uint64_t>(n_slots) * expected_per_slot);
	}

	/* Exact per-slot DSA raw + pooled bytes (ctx_len = 1000, kpool = 8 -> 2000 + 125 + 2 rows). */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Glm5Next;
		cfg.n_layers = 1u;
		cfg.d_model = 2048u;
		cfg.n_heads = 16u;
		cfg.n_kv_heads = 1u;
		cfg.head_dim = 128u;
		cfg.mla.q_lora_rank = 512u;
		cfg.mla.kv_lora_rank = 512u;
		cfg.mla.qk_nope_head_dim = 128u;
		cfg.mla.qk_rope_head_dim = 64u;
		cfg.mla.v_head_dim = 128u;
		cfg.glm5.dsa.n_heads = 16u;
		cfg.glm5.dsa.head_dim = 64u;
		cfg.glm5.dsa.kpool = 8u;
		cfg.glm5.dsa.topk = 64u;
		cfg.layer_kinds = {LayerKind::DsaMla};

		const uint32_t ctx_len = 1000u;
		const uint32_t n_slots = 2u;
		const LayerStateBreakdown bd = estimate_layer_state_breakdown(
			cfg, 0u, ctx_len, 128u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Bf16);
		const uint64_t idx_row = 64ull * sizeof(float);
		const uint64_t expected_per_slot =
			static_cast<uint64_t>(ctx_len) * 2ull * idx_row +
			((static_cast<uint64_t>(ctx_len) / 8ull) + 2ull) * idx_row;
		assert(bd.indexer_bytes_per_slot == expected_per_slot);

		const PartitionStateEstimate part = estimate_partition_state_bytes(
			cfg, 0u, 1u, ctx_len, 128u, n_slots, n_slots, 0u, KvCacheType::F16,
			KvCacheType::F16, RecurrentStateFormat::Bf16);
		assert(part.indexer_bytes == static_cast<uint64_t>(n_slots) * expected_per_slot);
	}

	/* Slot-0-only hist_slots scoping across LinearAttention and Inkling2. */
	{
		ModelConfig rec_cfg{};
		rec_cfg.arch = ArchKind::Qwen35;
		rec_cfg.n_layers = 1u;
		rec_cfg.d_model = 1024u;
		rec_cfg.ssm_conv_kernel = 4u;
		rec_cfg.ssm_qkv_dim = 1024u;
		rec_cfg.ssm_val_heads = 8u;
		rec_cfg.ssm_key_dim = 64u;
		rec_cfg.ssm_val_dim = 64u;
		rec_cfg.layer_kinds = {LayerKind::LinearAttention};

		const LayerStateBreakdown rec_unit = estimate_layer_state_breakdown(
			rec_cfg, 0u, 1024u, 128u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint32_t rec_slots = 3u;
		const uint32_t hist_slots = 5u;
		const PartitionStateEstimate rec_part = estimate_partition_state_bytes(
			rec_cfg, 0u, 1u, 1024u, 128u, 2u, rec_slots, hist_slots, KvCacheType::F16,
			KvCacheType::F16, RecurrentStateFormat::Fp32);
		assert(rec_part.recurrent_bytes == static_cast<uint64_t>(rec_slots + hist_slots) *
		                                           rec_unit.recurrent_bytes_per_slot);

		ModelConfig ik_cfg{};
		ik_cfg.arch = ArchKind::Inkling2Loop;
		ik_cfg.n_layers = 4u;
		ik_cfg.d_model = 512u;
		ik_cfg.n_heads = 8u;
		ik_cfg.n_kv_heads = 2u;
		ik_cfg.head_dim = 64u;
		ik_cfg.inkling2.loop_start = 1u;
		ik_cfg.inkling2.loop_end = 3u;
		ik_cfg.inkling2.loop_passes = 2u;
		ik_cfg.inkling2.shortconv_kernel = 4u;
		ik_cfg.inkling2.sliding_window = 128u;
		ik_cfg.inkling2.swa_layers = {1u, 0u, 1u, 0u};

		uint64_t ik_unit_sum = 0u;
		for (uint32_t l = 0u; l < ik_cfg.n_layers; ++l) {
			const LayerStateBreakdown bd = estimate_layer_state_breakdown(
				ik_cfg, l, 1000u, 128u, KvCacheType::F16, KvCacheType::F16,
				RecurrentStateFormat::Fp32);
			ik_unit_sum += bd.recurrent_bytes_per_slot;
		}
		assert(ik_unit_sum > 0u);
		const PartitionStateEstimate ik_part = estimate_partition_state_bytes(
			ik_cfg, 0u, ik_cfg.n_layers, 1000u, 128u, 2u, rec_slots, hist_slots,
			KvCacheType::F16, KvCacheType::F16, RecurrentStateFormat::Fp32);
		assert(ik_part.recurrent_bytes ==
		       static_cast<uint64_t>(rec_slots + hist_slots) * ik_unit_sum);
	}

	std::printf("[PASS] test_qsa_dsa_exact_and_hist_slots_scoping\n");
}

struct TempSafetensorsDir {
	std::string path;
	std::vector<std::string> files;

	explicit TempSafetensorsDir(const char *prefix)
	{
		char tmpl[256];
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/%s_XXXXXX", prefix);
		char *d = ::mkdtemp(tmpl);
		assert(d != nullptr);
		path = d;
	}

	~TempSafetensorsDir()
	{
		for (const auto &f : files)
			::unlink(f.c_str());
		if (!path.empty())
			::rmdir(path.c_str());
	}

	void write_text_file(const char *filename, const char *text)
	{
		const std::string full = path + "/" + filename;
		files.push_back(full);
		std::ofstream ofs(full, std::ios::out | std::ios::binary | std::ios::trunc);
		assert(static_cast<bool>(ofs));
		ofs << text;
	}

	void write_dummy_safetensors(const char *filename, const std::vector<std::string> &names)
	{
		write_text_file("config.json", "{}");
		std::string hdr = "{";
		uint64_t off = 0u;
		for (size_t i = 0u; i < names.size(); ++i) {
			if (i > 0u)
				hdr += ",";
			hdr += "\"" + names[i] +
			       "\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[" +
			       std::to_string(off) + "," + std::to_string(off + 2u) + "]}";
			off += 2u;
		}
		hdr += "}";
		const std::string full = path + "/" + filename;
		files.push_back(full);
		std::ofstream ofs(full, std::ios::out | std::ios::binary | std::ios::trunc);
		assert(static_cast<bool>(ofs));
		const uint64_t hdr_len = hdr.size();
		ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
		ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
		std::vector<uint8_t> zeros(off, 0u);
		if (!zeros.empty())
			ofs.write(reinterpret_cast<const char *>(zeros.data()),
			          static_cast<std::streamsize>(zeros.size()));
	}
};

void test_drafter_sizing_parity_and_monotonic()
{
	/* 1. Exact byte-for-byte DFlash2 parity with model_fit::estimate_dflash2_drafter_bytes. */
	{
		ModelConfig target_cfg{};
		target_cfg.d_model = 2048u;
		target_cfg.n_layers = 36u;
		target_cfg.vocab_size = 151936u;

		DFlash2Config d2_cfg{};
		d2_cfg.hidden_size = 1024u;
		d2_cfg.intermediate_size = 2816u;
		d2_cfg.num_hidden_layers = 5u;
		d2_cfg.num_attn_heads = 8u;
		d2_cfg.num_kv_heads = 2u;
		d2_cfg.head_dim = 128u;
		d2_cfg.sliding_window = 2048u;
		d2_cfg.block_size = 8u;
		d2_cfg.conv_kernel_size = 2u;
		d2_cfg.conv_group_size = 16u;
		d2_cfg.selector_rank = 256u;
		d2_cfg.vocab_size = 151936u;
		d2_cfg.target_hidden_size = 2048u;
		d2_cfg.target_layer_ids = {19u, 23u, 27u, 31u, 35u};

		EngineOptions opts{};
		opts.draft_mode = DraftMode::DFlash2;
		opts.prefill_chunk = 128u;
		opts.draft_tokens = 7u;
		opts.hybrid_draft.enable_prompt_copy = true;
		opts.hybrid_draft.max_verify_window = 16u;

		/* Without own embed_tokens/lm_head */
		TempSafetensorsDir empty_dir("cinder_d2_no_tbl");
		const uint64_t fit_no_tbl =
			estimate_dflash2_drafter_bytes(d2_cfg, target_cfg, opts, empty_dir.path);
		const uint64_t geom_no_tbl = estimate_dflash2_drafter_memory_bytes(
			d2_cfg, target_cfg, empty_dir.path, opts.prefill_chunk,
			spec_max_verify_rows(opts));
		assert(geom_no_tbl == fit_no_tbl);

		/* With own embed_tokens + lm_head in safetensors */
		TempSafetensorsDir own_dir("cinder_d2_own_tbl");
		own_dir.write_dummy_safetensors("model.safetensors",
		                                {"embed_tokens.weight", "lm_head.weight"});
		const uint64_t fit_own_tbl =
			estimate_dflash2_drafter_bytes(d2_cfg, target_cfg, opts, own_dir.path);
		const uint64_t geom_own_tbl = estimate_dflash2_drafter_memory_bytes(
			d2_cfg, target_cfg, own_dir.path, opts.prefill_chunk,
			spec_max_verify_rows(opts));
		assert(geom_own_tbl == fit_own_tbl);
		assert(geom_own_tbl > geom_no_tbl);

		EngineOptions bigger_chunk = opts;
		bigger_chunk.prefill_chunk = 512u;
		const uint64_t geom_chunk = estimate_dflash2_drafter_memory_bytes(
			d2_cfg, target_cfg, empty_dir.path, bigger_chunk.prefill_chunk,
			spec_max_verify_rows(bigger_chunk));
		assert(geom_chunk > geom_no_tbl);
	}

	/* 2. Exact byte-for-byte EAGLE-3 parity with model_fit::estimate_eagle3_* functions. */
	{
		ModelConfig target_cfg{};
		target_cfg.d_model = 2048u;
		target_cfg.n_layers = 32u;
		target_cfg.vocab_size = 128256u;

		Eagle3Config e3_cfg{};
		e3_cfg.hidden_size = 1024u;
		e3_cfg.intermediate_size = 2816u;
		e3_cfg.num_hidden_layers = 2u;
		e3_cfg.num_attn_heads = 8u;
		e3_cfg.num_kv_heads = 2u;
		e3_cfg.head_dim = 128u;
		e3_cfg.vocab_size = 128256u;
		e3_cfg.draft_vocab_size = 32000u;
		e3_cfg.target_hidden_size = 2048u;
		e3_cfg.max_position_embeddings = 8192u;

		const uint64_t kv_tok_fit = estimate_eagle3_kv_bytes_per_token(e3_cfg);
		const uint64_t kv_tok_geom = estimate_eagle3_kv_bytes_per_token_geom(e3_cfg);
		assert(kv_tok_geom == kv_tok_fit);
		assert(kv_tok_geom == 2ull * 2ull * (2ull * 128ull) * 4ull);

		TempSafetensorsDir empty_dir("cinder_e3_no_tbl");
		TempSafetensorsDir own_dir("cinder_e3_own_tbl");
		own_dir.write_dummy_safetensors("model.safetensors",
		                                {"embed_tokens.weight", "lm_head.weight"});

		EngineOptions opts{};
		opts.draft_mode = DraftMode::Eagle3;
		opts.context_len = 2048u;
		opts.prefill_chunk = 128u;
		opts.draft_tokens = 4u;
		opts.hybrid_draft.enable_prompt_copy = true;
		opts.hybrid_draft.max_verify_window = 16u;

		const uint64_t fit_no_tbl =
			estimate_eagle3_drafter_bytes(e3_cfg, target_cfg, opts, empty_dir.path);
		const uint64_t geom_no_tbl = estimate_eagle3_drafter_memory_bytes(
			e3_cfg, target_cfg, empty_dir.path, opts.context_len, opts.prefill_chunk,
			opts.draft_tokens, spec_max_verify_rows(opts));
		assert(geom_no_tbl == fit_no_tbl);

		const uint64_t fit_ctx =
			estimate_eagle3_drafter_bytes(e3_cfg, target_cfg, opts, own_dir.path);
		const uint64_t geom_ctx = estimate_eagle3_drafter_memory_bytes(
			e3_cfg, target_cfg, own_dir.path, opts.context_len, opts.prefill_chunk,
			opts.draft_tokens, spec_max_verify_rows(opts));
		assert(geom_ctx == fit_ctx);
		assert(geom_ctx > geom_no_tbl);

		/* Auto-context (context_len == 0) reserves only draft tail KV in fixed bytes. */
		EngineOptions auto_opts = opts;
		auto_opts.context_len = 0u;
		const uint64_t fit_auto =
			estimate_eagle3_drafter_bytes(e3_cfg, target_cfg, auto_opts, own_dir.path);
		const uint64_t geom_auto = estimate_eagle3_drafter_memory_bytes(
			e3_cfg, target_cfg, own_dir.path, auto_opts.context_len,
			auto_opts.prefill_chunk, auto_opts.draft_tokens,
			spec_max_verify_rows(auto_opts));
		assert(geom_auto == fit_auto);
		assert(geom_ctx == geom_auto + 2048ull * kv_tok_geom);

		/* Clamping against max_position_embeddings */
		EngineOptions over_opts = opts;
		over_opts.context_len = 16384u;
		const uint64_t fit_over =
			estimate_eagle3_drafter_bytes(e3_cfg, target_cfg, over_opts, own_dir.path);
		const uint64_t geom_over = estimate_eagle3_drafter_memory_bytes(
			e3_cfg, target_cfg, own_dir.path, over_opts.context_len,
			over_opts.prefill_chunk, over_opts.draft_tokens,
			spec_max_verify_rows(over_opts));
		assert(geom_over == fit_over);
	}

	/* Scratch helpers sanity: MLA matrix-core includes 192 MiB prefill workspace, scalar does not. */
	ModelConfig mla_cfg{};
	mla_cfg.arch = ArchKind::DeepSeekMla;
	mla_cfg.n_layers = 2u;
	mla_cfg.d_model = 2048u;
	mla_cfg.n_heads = 16u;
	mla_cfg.n_kv_heads = 16u;
	mla_cfg.head_dim = 128u;
	mla_cfg.vocab_size = 32000u;
	mla_cfg.mla.q_lora_rank = 512u;
	mla_cfg.mla.kv_lora_rank = 512u;
	mla_cfg.mla.qk_nope_head_dim = 128u;
	mla_cfg.mla.qk_rope_head_dim = 64u;
	mla_cfg.mla.v_head_dim = 128u;
	mla_cfg.layer_kinds = {LayerKind::FullAttention, LayerKind::FullAttention};

	const uint64_t mla_auto =
		estimate_mla_attention_scratch_bytes(mla_cfg, 128u, 1u, 1u, 128u, MatmulPath::Auto);
	const uint64_t mla_scalar = estimate_mla_attention_scratch_bytes(mla_cfg, 128u, 1u, 1u,
	                                                                 128u, MatmulPath::Scalar);
	assert(mla_auto >= mla_scalar + kGeomMlaPrefillScratchBytes);

	EngineOptions opts{};
	opts.prefill_chunk = 256u;
	opts.matmul_path = MatmulPath::Auto;
	const uint64_t scratch_with_head = estimate_partition_scratch_bytes(
		mla_cfg, opts, /*experts_only=*/false, /*has_head=*/true, 4096u);
	const uint64_t scratch_no_head = estimate_partition_scratch_bytes(
		mla_cfg, opts, /*experts_only=*/false, /*has_head=*/false, 4096u);
	assert(scratch_with_head > scratch_no_head);

	std::printf("[PASS] test_drafter_sizing_parity_and_monotonic\n");
}

void test_ffn_only_ple_conv_state_bytes()
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Qwen4Exp;
	cfg.n_layers = 4u;
	cfg.d_model = 512u;
	cfg.hc_mult = 2u;
	cfg.n_heads = 8u;
	cfg.n_kv_heads = 2u;
	cfg.head_dim = 64u;
	cfg.ple_n_heads = 4u;
	cfg.ple_head_dim = 16u;
	cfg.ple_ngram_size = 2u;
	cfg.ple_conv_kernel = 3u;
	cfg.ple_layers = {0u, 1u, 2u};
	cfg.layer_kinds = {
		LayerKind::FullAttention,
		LayerKind::MlpOnly,
		LayerKind::MoeOnly,
		LayerKind::MlpOnly,
	};

	BackendStateGeometryOptions opts{};
	opts.magic = kSnapMagicCpu;
	opts.has_any_ple = true;
	opts.supports_swa_ring = true;

	const BackendStateGeometry geom = build_backend_state_geometry(cfg, 0u, cfg.n_layers, opts);
	const size_t expected_ple_bytes = static_cast<size_t>(cfg.residual_dim()) *
	                                  static_cast<size_t>(cfg.ple_conv_kernel - 1u) *
	                                  static_cast<size_t>(cfg.ple_ngram_size) * sizeof(float);
	assert(expected_ple_bytes > 0u);
	assert(geom.layers[1].ple_conv_bytes == expected_ple_bytes);
	assert(geom.layers[2].ple_conv_bytes == expected_ple_bytes);
	assert(geom.layers[3].ple_conv_bytes == 0u);

	BackendStateCoordinator coord;
	coord.configure(geom);
	KvPoolConfig pool_cfg{};
	pool_cfg.max_seq_len = 256u;
	pool_cfg.max_slots = 1u;
	pool_cfg.kv_type_k = KvCacheType::F16;
	pool_cfg.kv_type_v = KvCacheType::F16;
	pool_cfg.live_state_format = RecurrentStateFormat::Fp32;
	pool_cfg.cached_state_format = RecurrentStateFormat::Fp32;
	CapturingStateAdapter adapter;
	assert(coord.alloc_state_paged(pool_cfg, adapter) == 0);

	assert(coord.layer_state_bytes(cfg, 1u, /*n_tokens=*/16u) == expected_ple_bytes);
	assert(coord.layer_state_bytes(cfg, 2u, /*n_tokens=*/16u) == expected_ple_bytes);
	assert(coord.layer_state_bytes(cfg, 3u, /*n_tokens=*/16u) == 0u);

	std::printf("[PASS] test_ffn_only_ple_conv_state_bytes\n");
}

void test_fit_physical_kv_token_rows()
{
	assert(fit_physical_kv_token_rows(0u, 2u, 0u) == 0ull);
	assert(fit_physical_kv_token_rows(1024u, 2u, 0u) == 2048ull);
	assert(fit_physical_kv_token_rows(1000u, 2u, 0u) ==
	       static_cast<uint64_t>(KvBlockPool::default_pool_blocks(2u, 1000u, 0u)) *
	               kKvBlockSize);
	assert(fit_physical_kv_token_rows(1000u, 0u, 0u) ==
	       static_cast<uint64_t>(KvBlockPool::default_pool_blocks(1u, 1000u, 0u)) *
	               kKvBlockSize);
	assert(fit_physical_kv_token_rows(1000u, 2u, 500u) == 512ull);
	assert(fit_physical_kv_token_rows(1000u, 4u, 512u) == 512ull);
	assert(fit_physical_kv_token_rows(1000u, 4u, 1u) == static_cast<uint64_t>(kKvBlockSize));
	std::printf("[PASS] test_fit_physical_kv_token_rows\n");
}

} /* namespace */

int main()
{
	test_asymmetric_swa_full_partition_pricing();
	test_swa_ring_uses_actual_prefill_chunk();
	test_modality_placement_truth();
	test_build_backend_state_geometry_all_families();
	test_qsa_dsa_exact_and_hist_slots_scoping();
	test_drafter_sizing_parity_and_monotonic();
	test_ffn_only_ple_conv_state_bytes();
	test_fit_physical_kv_token_rows();
	return 0;
}
