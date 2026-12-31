#include "runtime/scheduler/internal/scheduler_impl.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::init_mode_prefill_decode(DualGpuEngine &eng, bool auto_chunk,
                                                       std::string *err)
{
	int rc = 0;
	eng.primary_ = eng.make_backend(eng.opts_.prefill_gpu, err);
	eng.secondary_ = eng.make_backend(eng.opts_.decode_gpu, err);
	if (!eng.primary_ || !eng.secondary_) {
		eng.shutdown();
		return -EIO;
	}
	/* The prefill-only producer never runs final_norm_and_lm_head_topk: skip its HeadScreen upload. */
	eng.primary_->set_head_screen_mode(HeadScreenMode::Off);

	resolve_auto_hip_budget(
		eng.opts_,
		std::max(hip_total_vram_bytes(eng.opts_.prefill_gpu, eng.primary_.get()),
	                 hip_total_vram_bytes(eng.opts_.decode_gpu, eng.secondary_.get())));
	const bool pri_discrete = (eng.opts_.prefill_gpu == GpuChoice::Hip ||
	                           eng.opts_.prefill_gpu == GpuChoice::Cuda);
	const bool sec_discrete =
		(eng.opts_.decode_gpu == GpuChoice::Hip || eng.opts_.decode_gpu == GpuChoice::Cuda);
	const uint32_t pri_pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		(eng.opts_.kv_pool_tokens > 0u)
			? eng.opts_.kv_pool_tokens
			: resolve_auto_kv_pool_tokens(
				  *eng.store_, eng.cfg_, eng.opts_, eng.opts_.context_len,
				  /*n_slots=*/1u, pri_discrete, 0u, eng.cfg_.n_layers, true, true),
		eng.opts_.prefill_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length() : 0u);
	const uint32_t sec_pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		(eng.opts_.kv_pool_tokens > 0u)
			? eng.opts_.kv_pool_tokens
			: resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_,
	                                              eng.opts_.context_len, eng.effective_slots_,
	                                              sec_discrete, 0u, eng.cfg_.n_layers, true,
	                                              true),
		eng.opts_.decode_gpu == GpuChoice::Metal ? eng.secondary_->max_buffer_length()
							 : 0u);

	const MetalSideSpec pri_side =
		full_model_side(*eng.store_, eng.cfg_, /*n_slots=*/1u, 0u, pri_pool_tokens);
	const MetalSideSpec dec_side =
		full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_, 0u, sec_pool_tokens);
	/*
		 * The decode backend runs batched decode and short-prompt local prefill (<= pd_min_prompt_tokens):
		 * size its scratch for max(effective_slots_, min(prefill_chunk, kDefaultPrefillChunk)).
		 */
	const uint32_t dec_scratch_chunk = std::max<uint32_t>(
		eng.effective_slots_,
		(eng.opts_.pd_min_prompt_tokens > 0u)
			? std::min<uint32_t>(eng.opts_.prefill_chunk, kDefaultPrefillChunk)
			: eng.effective_slots_);
	const uint64_t decode_side_bytes = estimate_metal_side_bytes(
		with_prefill_chunk(eng.opts_, dec_scratch_chunk), dec_side);
	if (auto_chunk) {
		const uint64_t pd_same_dev_dec = (eng.opts_.prefill_gpu == GpuChoice::Metal &&
		                                  eng.opts_.decode_gpu == GpuChoice::Metal)
		                                         ? decode_side_bytes
		                                         : 0u;
		eng.opts_.prefill_chunk = resolve_auto_prefill_chunk(
			auto_prefill_chunk_device(eng.opts_), *eng.store_, eng.cfg_, eng.opts_,
			/*effective_slots=*/1u, pri_pool_tokens,
			metal_budget_bytes_for(eng.opts_, eng.opts_.prefill_gpu,
		                               eng.primary_.get()),
			pd_same_dev_dec);
	}
	uint64_t metal_estimate = 0u;
	uint64_t metal_budget = 0u;
	if (eng.opts_.prefill_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(eng.opts_, pri_side);
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.prefill_gpu,
		                                               eng.primary_.get()));
	}
	if (eng.opts_.decode_gpu == GpuChoice::Metal) {
		metal_estimate += decode_side_bytes;
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.decode_gpu,
		                                               eng.secondary_.get()));
	}
	rc = check_metal_working_set_preflight(metal_estimate, metal_budget, eng.opts_.mode,
	                                       eng.opts_.split_layer, eng.opts_.expert_ratio, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}

	rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, true, true);
	if (rc != 0) {
		set_err(err,
		        "prefill-decode primary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}
	if (auto_chunk) {
		const auto *mc = eng.primary_->moe_cache_capability();
		eng.opts_.prefill_chunk = clamp_auto_prefill_chunk(
			eng.opts_.prefill_chunk, mc ? mc->max_grouped_moe_prefill_tokens() : 0u);
	}
	rc = eng.secondary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, true, true);
	if (rc != 0) {
		set_err(err,
		        "prefill-decode secondary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	const uint32_t pchunk =
		(eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk : kDefaultPrefillChunk;
	const KvPoolConfig pri_kv_cfg{eng.opts_.context_len,
	                              /*max_slots=*/1u,
	                              pri_pool_tokens,
	                              eng.opts_.kv_type_k,
	                              eng.opts_.kv_type_v,
	                              eng.opts_.state_format,
	                              eng.opts_.resolved_cached_state_format(),
	                              pchunk};
	const KvPoolConfig sec_kv_cfg =
		build_paged_kv_config(eng.opts_, eng.cfg_, eng.opts_.context_len,
	                              eng.effective_slots_, sec_pool_tokens, pchunk,
	                              /*allow_grow=*/true);
	rc = eng.primary_->alloc_state_paged(pri_kv_cfg);
	if (rc == 0)
		rc = eng.secondary_->alloc_state_paged(sec_kv_cfg);
	if (rc != 0) {
		set_err(err,
		        "prefill-decode alloc_state_paged failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	const size_t slot_stride = compute_prefill_decode_slot_stride(
		eng.cfg_, eng.primary_.get(), eng.cfg_.n_layers, eng.opts_.context_len);
	const uint32_t slot_count = 4u;
	rc = eng.alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	eng.prefill_decode_slot_stride_ = slot_stride;
	return 0;
}

int DualGpuEngine::ExecState::init_mode_prefill_accel(DualGpuEngine &eng, bool auto_chunk,
                                                      std::string *err)
{
	int rc = 0;
	if (eng.cfg_.n_layers < 2u) {
		set_err(err, "prefill-accel requires a model with at least 2 layers");
		eng.shutdown();
		return -EINVAL;
	}
	if (eng.opts_.split_layer >= eng.cfg_.n_layers) {
		set_err(err, "prefill-accel requires --split-layer < n_layers; use --mode "
		             "prefill-decode "
		             "when all layers fit on the prefill GPU");
		eng.shutdown();
		return -EINVAL;
	}
	eng.primary_ = eng.make_backend(eng.opts_.prefill_gpu, err);
	eng.secondary_ = eng.make_backend(eng.opts_.decode_gpu, err);
	if (!eng.primary_ || !eng.secondary_) {
		eng.shutdown();
		return -EIO;
	}
	/* Partial-layer prefill producer loads [0, K) without lm_head: skip HeadScreen upload. */
	eng.primary_->set_head_screen_mode(HeadScreenMode::Off);

	resolve_auto_hip_budget(
		eng.opts_,
		std::max(hip_total_vram_bytes(eng.opts_.prefill_gpu, eng.primary_.get()),
	                 hip_total_vram_bytes(eng.opts_.decode_gpu, eng.secondary_.get())));
	const bool pri_discrete = (eng.opts_.prefill_gpu == GpuChoice::Hip ||
	                           eng.opts_.prefill_gpu == GpuChoice::Cuda);
	const bool sec_discrete =
		(eng.opts_.decode_gpu == GpuChoice::Hip || eng.opts_.decode_gpu == GpuChoice::Cuda);
	uint32_t sec_pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		(eng.opts_.kv_pool_tokens > 0u)
			? eng.opts_.kv_pool_tokens
			: resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_,
	                                              eng.opts_.context_len, eng.effective_slots_,
	                                              sec_discrete, 0u, eng.cfg_.n_layers, true,
	                                              true),
		eng.opts_.decode_gpu == GpuChoice::Metal ? eng.secondary_->max_buffer_length()
							 : 0u);
	FitPlan pa_plan;
	uint32_t pa_pool_tokens = 0u;
	rc = resolve_live_fit_plan(*eng.store_, eng.cfg_, eng.opts_, eng.primary_.get(),
	                           eng.secondary_.get(), eng.opts_.prefill_gpu,
	                           eng.opts_.decode_gpu, pa_plan, err, &pa_pool_tokens);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	if (pa_pool_tokens > 0u)
		sec_pool_tokens = std::min(sec_pool_tokens, pa_pool_tokens);
	if (!pa_plan.fits) {
		set_err(err, pa_plan.reason);
		eng.shutdown();
		return -ENOMEM;
	}
	eng.fit_reason_ = pa_plan.reason;
	eng.resolved_split_layer_ = pa_plan.split_layer;
	if (eng.opts_.split_layer == 0u && eng.resolved_split_layer_ > 0u)
		eng.opts_.split_layer = eng.resolved_split_layer_;
	if (eng.resolved_split_layer_ == 0u || eng.resolved_split_layer_ >= eng.cfg_.n_layers) {
		set_err(err, "prefill-accel: layer 0 does not fit within the prefill GPU "
		             "VRAM budget");
		eng.shutdown();
		return -ENOMEM;
	}

	const MetalSideSpec dec_side =
		full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_, 0u, sec_pool_tokens);
	const EngineOptions dec_opts = with_prefill_chunk(
		eng.opts_, std::max(eng.effective_slots_, eng.opts_.prefill_chunk));
	const uint64_t initial_dec_bytes = estimate_metal_side_bytes(dec_opts, dec_side);
	uint64_t same_device_dec_bytes = 0u;
	if (eng.opts_.prefill_gpu == eng.opts_.decode_gpu) {
		if (eng.opts_.prefill_gpu == GpuChoice::Hip) {
			same_device_dec_bytes =
				estimate_hip_resident_bytes(
					*eng.store_, eng.cfg_, dec_opts, eng.opts_.context_len,
					eng.effective_slots_, /*hist_slots=*/0u, 0u,
					eng.cfg_.n_layers, /*has_embed=*/true,
					/*has_head=*/true, /*offloaded_experts=*/0u) +
				static_cast<uint64_t>(sec_pool_tokens) *
					count_paged_kv_layers(eng.cfg_, 0u, eng.cfg_.n_layers) *
					kv_pool_token_bytes(eng.cfg_, dec_opts) +
				estimate_scratch_vram_bytes(
					eng.cfg_, dec_opts, /*experts_only=*/false,
					/*has_head=*/true, eng.opts_.context_len);
		} else if (eng.opts_.prefill_gpu == GpuChoice::Metal) {
			same_device_dec_bytes = initial_dec_bytes;
		}
	}

	const uint32_t pri_pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		(eng.opts_.kv_pool_tokens > 0u)
			? eng.opts_.kv_pool_tokens
			: resolve_auto_kv_pool_tokens(
				  *eng.store_, eng.cfg_, eng.opts_, eng.opts_.context_len,
				  /*n_slots=*/1u, pri_discrete, 0u, eng.resolved_split_layer_,
				  /*has_embed=*/true, /*has_head=*/false,
				  /*hip_offloaded_experts=*/0u, same_device_dec_bytes),
		eng.opts_.prefill_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length() : 0u);

	if (auto_chunk) {
		eng.opts_.prefill_chunk = resolve_auto_prefill_chunk(
			auto_prefill_chunk_device(eng.opts_), *eng.store_, eng.cfg_, eng.opts_,
			/*effective_slots=*/1u, pri_pool_tokens,
			metal_budget_bytes_for(eng.opts_, eng.opts_.prefill_gpu,
		                               eng.primary_.get()),
			same_device_dec_bytes,
			/*layer_end=*/eng.resolved_split_layer_, /*has_head=*/false);
	}
	/* Keep BoundaryHidden ring payloads within 16 MiB per slot (64 MiB 4-slot DART arena). */
	constexpr size_t kMaxPrefillAccelSlot = 16u * 1024u * 1024u;
	const size_t h_elem_bytes = eng.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_tok_bytes = static_cast<size_t>(eng.cfg_.residual_dim()) * h_elem_bytes;
	auto clamp_boundary_hidden_chunk = [&]() {
		if (h_tok_bytes > 0u) {
			const uint32_t max_chunk = std::max<uint32_t>(
				1u, static_cast<uint32_t>(kMaxPrefillAccelSlot / h_tok_bytes));
			if (eng.opts_.prefill_chunk > max_chunk)
				eng.opts_.prefill_chunk = max_chunk;
		}
	};
	clamp_boundary_hidden_chunk();

	MetalSideSpec pri_side =
		full_model_side(*eng.store_, eng.cfg_, /*n_slots=*/1u, 0u, pri_pool_tokens);
	pri_side.layer_end = eng.resolved_split_layer_;
	pri_side.has_head = false;
	const uint64_t decode_side_bytes = estimate_metal_side_bytes(
		with_prefill_chunk(eng.opts_,
	                           std::max(eng.effective_slots_, eng.opts_.prefill_chunk)),
		dec_side);

	uint64_t metal_estimate = 0u;
	uint64_t metal_budget = 0u;
	if (eng.opts_.prefill_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(eng.opts_, pri_side);
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.prefill_gpu,
		                                               eng.primary_.get()));
	}
	if (eng.opts_.decode_gpu == GpuChoice::Metal) {
		metal_estimate += decode_side_bytes;
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.decode_gpu,
		                                               eng.secondary_.get()));
	}
	rc = check_metal_working_set_preflight(metal_estimate, metal_budget, eng.opts_.mode,
	                                       eng.resolved_split_layer_, eng.opts_.expert_ratio,
	                                       err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}

	rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.resolved_split_layer_,
	                              /*load_embed=*/true, /*load_head=*/false);
	if (rc != 0) {
		set_err(err,
		        "prefill-accel primary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}
	if (auto_chunk) {
		const auto *mc = eng.primary_->moe_cache_capability();
		eng.opts_.prefill_chunk = clamp_auto_prefill_chunk(
			eng.opts_.prefill_chunk, mc ? mc->max_grouped_moe_prefill_tokens() : 0u);
		clamp_boundary_hidden_chunk();
	}
	rc = eng.secondary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers,
	                                /*load_embed=*/true, /*load_head=*/true);
	if (rc != 0) {
		set_err(err,
		        "prefill-accel secondary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	const uint32_t pchunk =
		(eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk : kDefaultPrefillChunk;
	const KvPoolConfig pri_kv_cfg{eng.opts_.context_len,
	                              /*max_slots=*/1u,
	                              pri_pool_tokens,
	                              eng.opts_.kv_type_k,
	                              eng.opts_.kv_type_v,
	                              eng.opts_.state_format,
	                              eng.opts_.resolved_cached_state_format(),
	                              pchunk};
	const KvPoolConfig sec_kv_cfg =
		build_paged_kv_config(eng.opts_, eng.cfg_, eng.opts_.context_len,
	                              eng.effective_slots_, sec_pool_tokens, pchunk,
	                              /*allow_grow=*/true);
	rc = eng.primary_->alloc_state_paged(pri_kv_cfg);
	if (rc == 0)
		rc = eng.secondary_->alloc_state_paged(sec_kv_cfg);
	if (rc != 0) {
		set_err(err, "prefill-accel alloc_state_paged failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	const size_t state_stride = compute_prefill_decode_slot_stride(
		eng.cfg_, eng.primary_.get(), eng.resolved_split_layer_, eng.opts_.context_len);
	const size_t hidden_stride = static_cast<size_t>(eng.opts_.prefill_chunk) * h_tok_bytes;
	const size_t slot_stride =
		align_up(std::max({state_stride, hidden_stride,
	                           static_cast<size_t>(MACRDNA_METAL_PAGE_SIZE)}),
	                 MACRDNA_METAL_PAGE_SIZE);
	const uint32_t slot_count = 4u;
	rc = eng.alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	eng.prefill_decode_slot_stride_ = slot_stride;
	return 0;
}

} /* namespace cinder */
