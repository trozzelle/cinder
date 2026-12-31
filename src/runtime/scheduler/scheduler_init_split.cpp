#include "runtime/scheduler/internal/scheduler_impl.h"
#include "core/moe_grouping.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::init_mode_single(DualGpuEngine &eng, bool auto_chunk,
                                               std::string *err)
{
	int rc = 0;
	GpuChoice choice = GpuChoice::Cpu;
	if (eng.opts_.mode == ExecMode::SingleMetal)
		choice = GpuChoice::Metal;
	else if (eng.opts_.mode == ExecMode::SingleHip)
		choice = GpuChoice::Hip;
	else if (eng.opts_.mode == ExecMode::SingleCuda)
		choice = GpuChoice::Cuda;

	eng.primary_ = eng.make_backend(choice, err);
	if (!eng.primary_) {
		eng.shutdown();
		return -EIO;
	}
	if (choice == GpuChoice::Cuda) {
		eng.opts_.cuda_vram_budget_gb = resolve_auto_cuda_budget_gb(
			eng.opts_.cuda_vram_budget_gb,
			discrete_total_vram_bytes(choice, eng.primary_.get()));
	} else {
		resolve_auto_hip_budget(eng.opts_,
		                        hip_total_vram_bytes(choice, eng.primary_.get()));
	}
	const bool discrete_owns = (choice == GpuChoice::Hip || choice == GpuChoice::Cuda);
	const uint32_t cache_slots =
		(choice == GpuChoice::Cpu)
			? 0u
			: resolve_moe_cache_slots_for_slice(*eng.store_, eng.cfg_, eng.opts_, 0u,
	                                                    eng.cfg_.n_layers, eng.cfg_.n_experts);
	const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_, eng.opts_.context_len,
	                                    eng.effective_slots_, discrete_owns, 0u,
	                                    eng.cfg_.n_layers, true, true, 0u, 0u, cache_slots),
		choice == GpuChoice::Metal ? eng.primary_->max_buffer_length() : 0u);
	if (auto_chunk) {
		eng.opts_.prefill_chunk = resolve_auto_prefill_chunk(
			auto_prefill_chunk_device(eng.opts_), *eng.store_, eng.cfg_, eng.opts_,
			eng.effective_slots_, pool_tokens,
			metal_budget_bytes_for(eng.opts_, choice, eng.primary_.get()),
			/*other_resident_bytes=*/0u, 0u, true, cache_slots);
	}
	rc = check_metal_working_set_preflight(
		choice == GpuChoice::Metal
			? estimate_metal_side_bytes(eng.opts_,
	                                            full_model_side(*eng.store_, eng.cfg_,
	                                                            eng.effective_slots_, 0u,
	                                                            pool_tokens, cache_slots))
			: 0u,
		metal_budget_bytes_for(eng.opts_, choice, eng.primary_.get()), eng.opts_.mode,
		eng.opts_.split_layer, eng.opts_.expert_ratio, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	const ExpertSlice single_slice = make_moe_cache_slice(0u, 0xFFFFFFFFu, false, false,
	                                                      cache_slots, eng.opts_.moe_cold_tier);
	rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, true, true,
	                              single_slice);
	if (rc != 0) {
		set_err(err, "primary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}
	if (auto_chunk) {
		const auto *mc = eng.primary_->moe_cache_capability();
		eng.opts_.prefill_chunk = clamp_auto_prefill_chunk(
			eng.opts_.prefill_chunk, mc ? mc->max_grouped_moe_prefill_tokens() : 0u);
	}
	const uint32_t pchunk =
		(eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk : kDefaultPrefillChunk;
	const KvPoolConfig kv_cfg =
		build_paged_kv_config(eng.opts_, eng.cfg_, eng.opts_.context_len,
	                              eng.effective_slots_, pool_tokens, pchunk,
	                              /*allow_grow=*/true);
	rc = eng.primary_->alloc_state_paged(kv_cfg);
	if (rc != 0) {
		set_err(err, "primary alloc_state_paged failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}
	return 0;
}

int DualGpuEngine::ExecState::init_mode_layer_split(DualGpuEngine &eng, bool auto_chunk,
                                                    std::string *err)
{
	(void)auto_chunk;
	int rc = 0;
	if (eng.cfg_.n_layers < 2u) {
		set_err(err, "layer-split requires at least 2 layers");
		eng.shutdown();
		return -EINVAL;
	}
	if (eng.opts_.split_layer >= eng.cfg_.n_layers) {
		set_err(err, "split_layer must be < n_layers");
		eng.shutdown();
		return -EINVAL;
	}
	if (eng.cfg_.has_kv_sharing() && eng.opts_.split_layer > 0u &&
	    eng.opts_.split_layer > eng.cfg_.first_kv_producer_layer()) {
		set_err(err, "layer-split split_layer (" + std::to_string(eng.opts_.split_layer) +
		                     ") crosses KV-sharing producer boundary (must be <= " +
		                     std::to_string(eng.cfg_.first_kv_producer_layer()) + ")");
		eng.shutdown();
		return -EINVAL;
	}
	/* The HIP backend is created first: the auto VRAM budget behind the split comes from its reported VRAM. */
	if (!(eng.primary_ = eng.make_backend(eng.opts_.first_gpu, err)) ||
	    !(eng.secondary_ = eng.make_backend(eng.opts_.second_gpu, err))) {
		eng.shutdown();
		return -EIO;
	}
	resolve_auto_hip_budget(
		eng.opts_,
		std::max(hip_total_vram_bytes(eng.opts_.first_gpu, eng.primary_.get()),
	                 hip_total_vram_bytes(eng.opts_.second_gpu, eng.secondary_.get())));

	FitPlan ls_plan;
	uint32_t ls_pool_tokens = 0u;
	rc = resolve_live_fit_plan(*eng.store_, eng.cfg_, eng.opts_, eng.primary_.get(),
	                           eng.secondary_.get(), eng.opts_.first_gpu, eng.opts_.second_gpu,
	                           ls_plan, err, &ls_pool_tokens);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	if (!ls_plan.fits) {
		uint32_t max_legal_split = (eng.cfg_.n_layers > 1u) ? (eng.cfg_.n_layers - 1u) : 0u;
		if (eng.cfg_.has_kv_sharing())
			max_legal_split =
				std::min(max_legal_split, eng.cfg_.first_kv_producer_layer());
		if (max_legal_split > 0u && (eng.opts_.first_gpu == GpuChoice::Metal ||
		                             eng.opts_.second_gpu == GpuChoice::Metal)) {
			const uint32_t ref_split =
				(eng.opts_.split_layer > 0u &&
			         eng.opts_.split_layer <= max_legal_split)
					? eng.opts_.split_layer
					: ((eng.opts_.first_gpu == GpuChoice::Metal &&
			                    eng.opts_.second_gpu != GpuChoice::Metal)
			                           ? 1u
			                           : max_legal_split);
			const uint32_t pri_ref_cache =
				(eng.opts_.first_gpu == GpuChoice::Cpu)
					? 0u
					: resolve_moe_cache_slots_for_slice(
						  *eng.store_, eng.cfg_, eng.opts_, 0u, ref_split,
						  eng.cfg_.n_experts);
			const uint32_t sec_ref_cache =
				(eng.opts_.second_gpu == GpuChoice::Cpu)
					? 0u
					: resolve_moe_cache_slots_for_slice(
						  *eng.store_, eng.cfg_, eng.opts_, ref_split,
						  eng.cfg_.n_layers, eng.cfg_.n_experts);
			MetalSideSpec pri_ref =
				full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_, 0u,
			                        eng.opts_.kv_pool_tokens, pri_ref_cache);
			pri_ref.layer_end = ref_split;
			pri_ref.has_head = false;
			MetalSideSpec sec_ref = pri_ref;
			sec_ref.layer_start = ref_split;
			sec_ref.layer_end = eng.cfg_.n_layers;
			sec_ref.has_embed = false;
			sec_ref.has_head = true;
			sec_ref.moe_cache_slots = sec_ref_cache;
			uint64_t min_metal_est = 0u;
			uint64_t metal_budget = 0u;
			if (eng.opts_.first_gpu == GpuChoice::Metal) {
				min_metal_est += estimate_metal_side_bytes(eng.opts_, pri_ref);
				metal_budget = std::max(metal_budget,
				                        metal_budget_bytes_for(eng.opts_,
				                                               eng.opts_.first_gpu,
				                                               eng.primary_.get()));
			}
			if (eng.opts_.second_gpu == GpuChoice::Metal) {
				min_metal_est += estimate_metal_side_bytes(eng.opts_, sec_ref);
				metal_budget = std::max(
					metal_budget,
					metal_budget_bytes_for(eng.opts_, eng.opts_.second_gpu,
				                               eng.secondary_.get()));
			}
			if (check_metal_working_set_preflight(min_metal_est, metal_budget,
			                                      eng.opts_.mode, ref_split,
			                                      eng.opts_.expert_ratio, err) != 0) {
				eng.shutdown();
				return -ENOMEM;
			}
		}
		set_err(err, ls_plan.reason);
		eng.shutdown();
		return -ENOMEM;
	}
	eng.fit_reason_ = ls_plan.reason;
	eng.resolved_split_layer_ = ls_plan.split_layer;
	if (eng.opts_.split_layer == 0u && eng.resolved_split_layer_ > 0u)
		eng.opts_.split_layer = eng.resolved_split_layer_;
	if (ls_plan.moe_cache_enabled && eng.opts_.moe_cache_slots == 0u &&
	    ls_plan.moe_cache_slots > 0u)
		eng.opts_.moe_cache_slots = ls_plan.moe_cache_slots;
	if (eng.cfg_.has_kv_sharing()) {
		const uint32_t first_prod = eng.cfg_.first_kv_producer_layer();
		if (eng.resolved_split_layer_ == 0u || eng.resolved_split_layer_ > first_prod) {
			set_err(err, "layer-split split_layer (" +
			                     std::to_string(eng.resolved_split_layer_) +
			                     ") crosses KV-sharing producer boundary (must "
			                     "be <= " +
			                     std::to_string(first_prod) + ")");
			eng.shutdown();
			return -EINVAL;
		}
	}
	eng.inkling2_segments_.clear();
	if (eng.cfg_.is_inkling2()) {
		rc = inkling2_plan_layer_split_segments(eng.cfg_, eng.resolved_split_layer_,
		                                        eng.inkling2_segments_);
		if (rc != 0 || eng.inkling2_segments_.empty()) {
			set_err(err, "inkling2_plan_layer_split_segments failed (" +
			                     std::to_string(rc) + ")");
			eng.shutdown();
			return rc != 0 ? rc : -EINVAL;
		}
	}
	const bool head_on_primary = eng.cfg_.is_inkling2() && !eng.inkling2_segments_.empty() &&
	                             eng.inkling2_segments_.back().owner_gpu == 0u;

	const bool hip_first = (eng.opts_.first_gpu == GpuChoice::Hip);
	const bool hip_second = (eng.opts_.second_gpu == GpuChoice::Hip);
	const bool hip_owns = hip_first || hip_second;
	const uint32_t hip_l0 = hip_first ? 0u : eng.resolved_split_layer_;
	const uint32_t hip_l1 = hip_second ? eng.cfg_.n_layers : eng.resolved_split_layer_;
	const uint64_t metal_buffer_limit = tighter_limit(
		eng.opts_.first_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length() : 0u,
		eng.opts_.second_gpu == GpuChoice::Metal ? eng.secondary_->max_buffer_length()
							 : 0u);
	const uint32_t pri_cache_slots =
		(eng.opts_.first_gpu == GpuChoice::Cpu)
			? 0u
			: resolve_moe_cache_slots_for_slice(*eng.store_, eng.cfg_, eng.opts_, 0u,
	                                                    eng.resolved_split_layer_,
	                                                    eng.cfg_.n_experts);
	const uint32_t sec_cache_slots =
		(eng.opts_.second_gpu == GpuChoice::Cpu)
			? 0u
			: resolve_moe_cache_slots_for_slice(*eng.store_, eng.cfg_, eng.opts_,
	                                                    eng.resolved_split_layer_,
	                                                    eng.cfg_.n_layers, eng.cfg_.n_experts);
	const uint32_t hip_cache_slots =
		hip_first ? pri_cache_slots : (hip_second ? sec_cache_slots : 0u);
	uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_, eng.opts_.context_len,
	                                    eng.effective_slots_, hip_owns, hip_l0, hip_l1,
	                                    hip_first, hip_second, 0u, 0u, hip_cache_slots),
		metal_buffer_limit);
	if (ls_pool_tokens > 0u)
		pool_tokens = std::min(pool_tokens, ls_pool_tokens);

	MetalSideSpec primary_side = full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_,
	                                             0u, pool_tokens, pri_cache_slots);
	primary_side.layer_end = eng.resolved_split_layer_;
	primary_side.has_head = head_on_primary;
	MetalSideSpec secondary_side = primary_side;
	secondary_side.layer_start = eng.resolved_split_layer_;
	secondary_side.layer_end = eng.cfg_.n_layers;
	secondary_side.has_embed = false;
	secondary_side.has_head = !head_on_primary;
	secondary_side.moe_cache_slots = sec_cache_slots;
	uint64_t metal_estimate = 0u;
	uint64_t metal_budget = 0u;
	if (eng.opts_.first_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(eng.opts_, primary_side);
		metal_budget = std::max(
			metal_budget,
			metal_budget_bytes_for(eng.opts_, eng.opts_.first_gpu, eng.primary_.get()));
	}
	if (eng.opts_.second_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(eng.opts_, secondary_side);
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.second_gpu,
		                                               eng.secondary_.get()));
	}
	rc = check_metal_working_set_preflight(metal_estimate, metal_budget, eng.opts_.mode,
	                                       eng.resolved_split_layer_, eng.opts_.expert_ratio,
	                                       err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}

	const ExpertSlice ls_pri_slice = make_moe_cache_slice(
		0u, 0xFFFFFFFFu, false, false, pri_cache_slots, eng.opts_.moe_cold_tier);
	const ExpertSlice ls_sec_slice = make_moe_cache_slice(
		0u, 0xFFFFFFFFu, false, false, sec_cache_slots, eng.opts_.moe_cold_tier);
	rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.resolved_split_layer_, true,
	                              head_on_primary, ls_pri_slice);
	if (rc != 0) {
		set_err(err, "layer-split primary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}
	rc = eng.secondary_->load_model(*eng.store_, eng.cfg_, eng.resolved_split_layer_,
	                                eng.cfg_.n_layers, false, !head_on_primary, ls_sec_slice);
	if (rc != 0) {
		set_err(err,
		        "layer-split secondary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	const uint32_t pchunk =
		(eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk : kDefaultPrefillChunk;
	const KvPoolConfig kv_cfg =
		build_paged_kv_config(eng.opts_, eng.cfg_, eng.opts_.context_len,
	                              eng.effective_slots_, pool_tokens, pchunk,
	                              /*allow_grow=*/true);
	rc = eng.primary_->alloc_state_paged(kv_cfg);
	if (rc == 0)
		rc = eng.secondary_->alloc_state_paged(kv_cfg);
	if (rc != 0) {
		set_err(err, "layer-split alloc_state_paged failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	/* Keep LayerSplit 4-slot arena inside a single 64 MiB Cinder DART slab. */
	constexpr size_t kMaxLayerSplitSlot = 16u * 1024u * 1024u;
	size_t raw_slot = 0u;
	if (eng.cfg_.is_inkling2()) {
		const size_t one_tok =
			inkling2_boundary_state_bytes(eng.cfg_, 1u, eng.opts_.wire_f32);
		if (one_tok <= sizeof(Inkling2BoundaryHeader)) {
			set_err(err, "invalid inkling2 boundary state sizing");
			eng.shutdown();
			return -EINVAL;
		}
		const size_t per_tok_payload = one_tok - sizeof(Inkling2BoundaryHeader);
		if (per_tok_payload > 0u && kMaxLayerSplitSlot > sizeof(Inkling2BoundaryHeader)) {
			const uint32_t max_chunk = std::max<uint32_t>(
				1u, static_cast<uint32_t>(
					    (kMaxLayerSplitSlot - sizeof(Inkling2BoundaryHeader)) /
					    per_tok_payload));
			if (eng.opts_.prefill_chunk > max_chunk)
				eng.opts_.prefill_chunk = max_chunk;
		}
		const uint32_t max_toks = static_cast<uint32_t>(
			std::max<size_t>(eng.opts_.prefill_chunk, eng.effective_slots_));
		raw_slot = inkling2_boundary_state_bytes(eng.cfg_, max_toks, eng.opts_.wire_f32);
		if (raw_slot == 0u) {
			set_err(err, "inkling2 boundary state size overflow");
			eng.shutdown();
			return -EINVAL;
		}
	} else {
		const size_t elem_bytes = eng.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t per_tok_bytes =
			static_cast<size_t>(eng.cfg_.residual_dim()) * elem_bytes;
		if (per_tok_bytes > 0u) {
			const uint32_t max_chunk = std::max<uint32_t>(
				1u, static_cast<uint32_t>(kMaxLayerSplitSlot / per_tok_bytes));
			if (eng.opts_.prefill_chunk > max_chunk)
				eng.opts_.prefill_chunk = max_chunk;
		}
		const size_t max_toks =
			std::max<size_t>(eng.opts_.prefill_chunk, eng.effective_slots_);
		raw_slot = max_toks * per_tok_bytes;
	}
	const size_t slot_stride = align_up(std::max<size_t>(raw_slot, MACRDNA_METAL_PAGE_SIZE),
	                                    MACRDNA_METAL_PAGE_SIZE);
	const uint32_t slot_count = 4u;
	rc = eng.alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	return 0;
}

int DualGpuEngine::ExecState::init_mode_expert_split(DualGpuEngine &eng, bool auto_chunk,
                                                     std::string *err)
{
	(void)auto_chunk;
	int rc = 0;
	if (!eng.cfg_.is_moe() || eng.cfg_.n_experts < 2u) {
		set_err(err, "expert-split requires a MoE model with at least 2 experts");
		eng.shutdown();
		return -EINVAL;
	}

	/* The HIP backend is created first: the auto VRAM budget behind the expert ratio comes from its reported VRAM. */
	if (!(eng.primary_ = eng.make_backend(eng.opts_.first_gpu, err)) ||
	    !(eng.secondary_ = eng.make_backend(eng.opts_.second_gpu, err))) {
		eng.shutdown();
		return -EIO;
	}
	resolve_auto_hip_budget(
		eng.opts_,
		std::max(hip_total_vram_bytes(eng.opts_.first_gpu, eng.primary_.get()),
	                 hip_total_vram_bytes(eng.opts_.second_gpu, eng.secondary_.get())));
	FitPlan es_plan;
	uint32_t es_pool_tokens = 0u;
	rc = resolve_live_fit_plan(*eng.store_, eng.cfg_, eng.opts_, eng.primary_.get(),
	                           eng.secondary_.get(), eng.opts_.first_gpu, eng.opts_.second_gpu,
	                           es_plan, err, &es_pool_tokens);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	if (!es_plan.fits) {
		set_err(err, es_plan.reason);
		eng.shutdown();
		return -ENOMEM;
	}
	eng.fit_reason_ = es_plan.reason;
	if (eng.opts_.expert_ratio == 0.0f && es_plan.expert_ratio > 0.0f)
		eng.opts_.expert_ratio = es_plan.expert_ratio;
	if (es_plan.moe_cache_enabled && eng.opts_.moe_cache_slots == 0u &&
	    es_plan.moe_cache_slots > 0u)
		eng.opts_.moe_cache_slots = es_plan.moe_cache_slots;
	const uint32_t es_max_exp = (eng.cfg_.n_experts > 1u) ? (eng.cfg_.n_experts - 1u) : 1u;
	const long es_n = std::lround(static_cast<double>(es_plan.expert_ratio) *
	                              static_cast<double>(eng.cfg_.n_experts));
	eng.resolved_hip_experts_ =
		(es_n <= 1) ? 1u : std::min<uint32_t>(static_cast<uint32_t>(es_n), es_max_exp);

	const uint32_t pri_local_exps = (eng.cfg_.n_experts > eng.resolved_hip_experts_)
	                                        ? (eng.cfg_.n_experts - eng.resolved_hip_experts_)
	                                        : 0u;
	const uint32_t pri_cache_slots =
		(eng.opts_.first_gpu == GpuChoice::Cpu)
			? 0u
			: resolve_moe_cache_slots_for_slice(*eng.store_, eng.cfg_, eng.opts_, 0u,
	                                                    eng.cfg_.n_layers, pri_local_exps);
	const uint32_t sec_cache_slots =
		(eng.opts_.second_gpu == GpuChoice::Cpu)
			? 0u
			: resolve_moe_cache_slots_for_slice(*eng.store_, eng.cfg_, eng.opts_, 0u,
	                                                    eng.cfg_.n_layers,
	                                                    eng.resolved_hip_experts_);
	uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_, eng.opts_.context_len,
	                                    eng.effective_slots_,
	                                    eng.opts_.first_gpu == GpuChoice::Hip, 0u,
	                                    eng.cfg_.n_layers, true, true,
	                                    eng.resolved_hip_experts_, 0u, pri_cache_slots),
		eng.opts_.first_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length() : 0u);
	if (es_pool_tokens > 0u)
		pool_tokens = std::min(pool_tokens, es_pool_tokens);

	MetalSideSpec trunk_side = full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_, 0u,
	                                           pool_tokens, pri_cache_slots);
	trunk_side.exp_start = eng.resolved_hip_experts_;
	trunk_side.exp_end = eng.cfg_.n_experts;
	MetalSideSpec worker_side =
		full_model_side(*eng.store_, eng.cfg_, 1u, 0u, 0u, sec_cache_slots);
	worker_side.has_embed = false;
	worker_side.has_head = false;
	worker_side.experts_only = true;
	worker_side.exp_end = eng.resolved_hip_experts_;
	uint64_t metal_estimate = 0u;
	uint64_t metal_budget = 0u;
	if (eng.opts_.first_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(eng.opts_, trunk_side);
		metal_budget = std::max(
			metal_budget,
			metal_budget_bytes_for(eng.opts_, eng.opts_.first_gpu, eng.primary_.get()));
	}
	if (eng.opts_.second_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(eng.opts_, worker_side);
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.second_gpu,
		                                               eng.secondary_.get()));
	}
	rc = check_metal_working_set_preflight(metal_estimate, metal_budget, eng.opts_.mode,
	                                       eng.opts_.split_layer,
	                                       static_cast<float>(eng.resolved_hip_experts_) /
	                                               static_cast<float>(eng.cfg_.n_experts),
	                                       err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}

	ExpertSlice primary_slice =
		make_moe_cache_slice(eng.resolved_hip_experts_, eng.cfg_.n_experts, false, false,
	                             pri_cache_slots, eng.opts_.moe_cold_tier);
	ExpertSlice worker_slice = make_moe_cache_slice(0u, eng.resolved_hip_experts_, true, false,
	                                                sec_cache_slots, eng.opts_.moe_cold_tier);

	rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, true, true,
	                              primary_slice);
	if (rc != 0) {
		set_err(err, "expert-split primary load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}
	rc = eng.secondary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, false, false,
	                                worker_slice);
	if (rc != 0) {
		set_err(err, "expert-split worker load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	const uint32_t pchunk =
		(eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk : kDefaultPrefillChunk;
	const KvPoolConfig kv_cfg =
		build_paged_kv_config(eng.opts_, eng.cfg_, eng.opts_.context_len,
	                              eng.effective_slots_, pool_tokens, pchunk,
	                              /*allow_grow=*/true);
	rc = eng.primary_->alloc_state_paged(kv_cfg);
	if (rc == 0)
		rc = eng.secondary_->alloc_state(eng.opts_.context_len);
	if (rc != 0) {
		set_err(err, "expert-split alloc_state_paged failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	/* Keep ExpertSplit shared slab inside a single 64 MiB Cinder DART slab. */
	constexpr size_t kMaxDartSlab = 64u * 1024u * 1024u;
	const size_t elem_bytes = eng.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t per_tok_bytes =
		2u * static_cast<size_t>(eng.cfg_.d_model) * elem_bytes +
		static_cast<size_t>(eng.cfg_.n_experts_used) * (sizeof(int32_t) + sizeof(float));
	const size_t slab_overhead = sizeof(MoeRouteHeader) + 2u * 64u + MACRDNA_METAL_PAGE_SIZE;
	if (per_tok_bytes > 0u && kMaxDartSlab > slab_overhead) {
		const uint32_t max_chunk = std::max<uint32_t>(
			1u, static_cast<uint32_t>((kMaxDartSlab - slab_overhead) / per_tok_bytes));
		if (eng.opts_.prefill_chunk > max_chunk)
			eng.opts_.prefill_chunk = max_chunk;
	}
	const size_t max_n = std::max<size_t>({1u, eng.opts_.prefill_chunk, eng.effective_slots_});
	const size_t in_bytes = max_n * eng.cfg_.d_model * elem_bytes;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) +
		max_n * eng.cfg_.n_experts_used * (sizeof(int32_t) + sizeof(float));
	const size_t out_bytes = in_bytes;

	eng.expert_in_offset_ = 0u;
	eng.expert_route_offset_ = align_up(in_bytes, 64u);
	eng.expert_out_offset_ = align_up(eng.expert_route_offset_ + route_bytes, 64u);
	const size_t slab_bytes =
		align_up(eng.expert_out_offset_ + out_bytes, MACRDNA_METAL_PAGE_SIZE);

	rc = eng.alloc_shared_arena(slab_bytes, 1u, slab_bytes, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	return 0;
}

} /* namespace cinder */
