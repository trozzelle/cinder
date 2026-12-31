#include "runtime/scheduler/internal/scheduler_impl.h"
#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::init_mode_speculative(DualGpuEngine &eng, bool auto_chunk,
                                                    std::string *err)
{
	(void)auto_chunk;
	int rc = 0;
	if (eng.opts_.draft_mode == DraftMode::Ngram) {
		/* Standalone zero-weight prompt-copy n-gram drafter on the target device. */
		eng.same_gpu_spec_ = true;
		eng.opts_.draft_gpu = eng.opts_.target_gpu;
		if (!eng.opts_.draft_tokens_explicit)
			eng.opts_.draft_tokens = 8u;

		eng.primary_ = eng.make_backend(eng.opts_.target_gpu, err);
		if (!eng.primary_) {
			eng.shutdown();
			return -EIO;
		}
		if (eng.opts_.target_gpu == GpuChoice::Cuda) {
			eng.opts_.cuda_vram_budget_gb = resolve_auto_cuda_budget_gb(
				eng.opts_.cuda_vram_budget_gb,
				discrete_total_vram_bytes(eng.opts_.target_gpu,
			                                  eng.primary_.get()));
		} else {
			resolve_auto_hip_budget(
				eng.opts_,
				hip_total_vram_bytes(eng.opts_.target_gpu, eng.primary_.get()));
		}
		const bool target_discrete = (eng.opts_.target_gpu == GpuChoice::Hip ||
		                              eng.opts_.target_gpu == GpuChoice::Cuda);
		const uint32_t target_cache_slots =
			(eng.opts_.target_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(
					  *eng.store_, eng.cfg_, eng.opts_, 0u, eng.cfg_.n_layers,
					  eng.cfg_.n_experts);
		const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
			eng.cfg_, eng.opts_,
			resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_,
		                                    eng.opts_.context_len, eng.effective_slots_,
		                                    target_discrete, 0u, eng.cfg_.n_layers, true,
		                                    true, 0u, 0u, target_cache_slots),
			eng.opts_.target_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length()
								 : 0u);
		if (eng.opts_.target_gpu == GpuChoice::Metal) {
			const uint64_t metal_estimate = estimate_metal_side_bytes(
				eng.opts_,
				full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_,
			                        spec_max_verify_rows(eng.opts_), pool_tokens,
			                        target_cache_slots));
			const uint64_t metal_budget = metal_budget_bytes_for(
				eng.opts_, eng.opts_.target_gpu, eng.primary_.get());
			rc = check_metal_working_set_preflight(
				metal_estimate, metal_budget, eng.opts_.mode, eng.opts_.split_layer,
				eng.opts_.expert_ratio, err);
			if (rc != 0) {
				eng.shutdown();
				return rc;
			}
		}

		const ExpertSlice ng_slice = make_moe_cache_slice(
			0u, 0xFFFFFFFFu, false, false, target_cache_slots, eng.opts_.moe_cold_tier);
		rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, true,
		                              true, ng_slice);
		if (rc != 0) {
			set_err(err, "speculative ngram target load_model failed (" +
			                     std::to_string(rc) + ")");
			eng.shutdown();
			return rc;
		}
		const uint32_t pchunk = (eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk
		                                                       : kDefaultPrefillChunk;
		const KvPoolConfig ng_kv_cfg = build_paged_kv_config(
			eng.opts_, eng.cfg_, eng.opts_.context_len, eng.effective_slots_,
			pool_tokens, std::max(pchunk, spec_max_verify_rows(eng.opts_)),
			/*allow_grow=*/true);
		rc = eng.primary_->alloc_state_paged(ng_kv_cfg);
		if (rc != 0) {
			set_err(err, "speculative ngram alloc_state_paged failed (" +
			                     std::to_string(rc) + ")");
			eng.shutdown();
			return rc;
		}
		return 0;
	}
	if (eng.opts_.draft_mode == DraftMode::DFlash2 ||
	    eng.opts_.draft_mode == DraftMode::Eagle3) {
		const bool is_d2 = (eng.opts_.draft_mode == DraftMode::DFlash2);
		const char *label = is_d2 ? "DFlash2" : "EAGLE-3";
		const std::string &model_path =
			is_d2 ? eng.opts_.dflash2_model_path : eng.opts_.eagle3_model_path;
		if (model_path.empty()) {
			set_err(err, std::string(is_d2 ? "--draft-mode dflash2 requires "
			                                 "--dflash2-model"
			                               : "--draft-mode eagle3 requires "
			                                 "--eagle3-model") +
			                     " <checkpoint dir>");
			eng.shutdown();
			return -EINVAL;
		}
		/* The drafter taps the target's own layers and drafts on the same device. */
		if (eng.opts_.draft_gpu != eng.opts_.target_gpu) {
			set_err(err, std::string("--draft-mode ") + (is_d2 ? "dflash2" : "eagle3") +
			                     " runs the drafter on the target GPU: "
			                     "--draft-gpu must "
			                     "equal --target-gpu");
			eng.shutdown();
			return -ENOTSUP;
		}

		DFlash2Config d2_cfg{};
		Eagle3Config e3_cfg{};
		std::string sc_err;
		if (is_d2) {
			rc = parse_dflash2_config(model_path, d2_cfg, &sc_err);
			if (rc != 0) {
				set_err(err, "DFlash2 checkpoint '" + model_path + "': " + sc_err);
				eng.shutdown();
				return rc;
			}
			eng.sidecar_tap_layers_ = d2_cfg.target_layer_ids;
			/* Without an explicit --draft-tokens a round drafts the whole block (block_size - 1 rows). */
			if (!eng.opts_.draft_tokens_explicit && d2_cfg.block_size > 1u)
				eng.opts_.draft_tokens = d2_cfg.block_size - 1u;
		} else {
			rc = parse_eagle3_config(model_path, e3_cfg, &sc_err);
			if (rc != 0) {
				set_err(err, "EAGLE-3 checkpoint '" + model_path + "': " + sc_err);
				eng.shutdown();
				return rc;
			}
			eng.sidecar_tap_layers_ =
				resolve_eagle3_tap_layers(e3_cfg, eng.cfg_.n_layers);
		}
		eng.same_gpu_spec_ = true;

		eng.primary_ = eng.make_backend(eng.opts_.target_gpu, err);
		if (!eng.primary_) {
			eng.shutdown();
			return -EIO;
		}
		if (!is_d2 && eng.opts_.target_gpu == GpuChoice::Cuda) {
			eng.opts_.cuda_vram_budget_gb = resolve_auto_cuda_budget_gb(
				eng.opts_.cuda_vram_budget_gb,
				discrete_total_vram_bytes(eng.opts_.target_gpu,
			                                  eng.primary_.get()));
		} else {
			resolve_auto_hip_budget(
				eng.opts_,
				hip_total_vram_bytes(eng.opts_.target_gpu, eng.primary_.get()));
		}
		const bool target_discrete = (eng.opts_.target_gpu == GpuChoice::Hip ||
		                              (!is_d2 && eng.opts_.target_gpu == GpuChoice::Cuda));
		const uint64_t sc_bytes =
			(target_discrete || eng.opts_.target_gpu == GpuChoice::Metal)
				? (is_d2 ? estimate_dflash2_drafter_bytes(d2_cfg, eng.cfg_,
		                                                          eng.opts_, model_path)
		                         : estimate_eagle3_drafter_bytes(e3_cfg, eng.cfg_,
		                                                         eng.opts_, model_path))
				: 0u;
		const uint64_t sc_discrete_bytes = target_discrete ? sc_bytes : 0u;
		const uint32_t sc_cache_slots =
			(eng.opts_.target_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(
					  *eng.store_, eng.cfg_, eng.opts_, 0u, eng.cfg_.n_layers,
					  eng.cfg_.n_experts);
		const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
			eng.cfg_, eng.opts_,
			resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_,
		                                    eng.opts_.context_len, eng.effective_slots_,
		                                    target_discrete, 0u, eng.cfg_.n_layers, true,
		                                    true, 0u, sc_discrete_bytes, sc_cache_slots),
			eng.opts_.target_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length()
								 : 0u);
		if (eng.opts_.target_gpu == GpuChoice::Metal) {
			const uint64_t metal_estimate =
				estimate_metal_side_bytes(
					eng.opts_,
					full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_,
			                                spec_max_verify_rows(eng.opts_),
			                                pool_tokens, sc_cache_slots)) +
				sc_bytes;
			const uint64_t metal_budget = metal_budget_bytes_for(
				eng.opts_, eng.opts_.target_gpu, eng.primary_.get());
			rc = check_metal_working_set_preflight(
				metal_estimate, metal_budget, eng.opts_.mode, eng.opts_.split_layer,
				eng.opts_.expert_ratio, err);
			if (rc != 0) {
				eng.shutdown();
				return rc;
			}
		}

		const ExpertSlice sc_slice = make_moe_cache_slice(
			0u, 0xFFFFFFFFu, false, false, sc_cache_slots, eng.opts_.moe_cold_tier);
		rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, true,
		                              true, sc_slice);
		if (rc != 0) {
			set_err(err, std::string("speculative ") + label +
			                     " target load_model failed (" + std::to_string(rc) +
			                     ")");
			eng.shutdown();
			return rc;
		}
		const uint32_t pchunk = (eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk
		                                                       : kDefaultPrefillChunk;
		const KvPoolConfig sc_kv_cfg = build_paged_kv_config(
			eng.opts_, eng.cfg_, eng.opts_.context_len, eng.effective_slots_,
			pool_tokens, std::max(pchunk, spec_max_verify_rows(eng.opts_)),
			/*allow_grow=*/true);
		rc = eng.primary_->alloc_state_paged(sc_kv_cfg);
		if (rc != 0) {
			set_err(err, std::string("speculative ") + label +
			                     " alloc_state_paged failed (" + std::to_string(rc) +
			                     ")");
			eng.shutdown();
			return rc;
		}
		SidecarDrafterHost *host = eng.primary_->sidecar_drafter_host();
		if (!host) {
			set_err(err, std::string("this backend has no ") + label + " drafter path");
			eng.shutdown();
			return -ENOTSUP;
		}
		rc = host->load(is_d2 ? SidecarDrafterKind::DFlash2 : SidecarDrafterKind::Eagle3,
		                model_path, &sc_err);
		if (rc != 0) {
			set_err(err, !sc_err.empty()
			                     ? sc_err
			                     : std::string(label) + " drafter load failed (" +
			                               std::to_string(rc) + ")");
			eng.shutdown();
			return rc;
		}
		/* Tap capture stays off until a solo request arms it: batched decode never pays for taps. */
		rc = eng.primary_->set_hidden_tap_layers({});
		if (rc != 0) {
			set_err(err, std::string(label) + " tap capture reset failed (" +
			                     std::to_string(rc) + ")");
			eng.shutdown();
			return rc;
		}
		return 0;
	}
	if (eng.opts_.draft_mode == DraftMode::Mtp) {
		const ModelStore *mtp_store = eng.store_.get();
		if (!eng.opts_.mtp_model_path.empty()) {
			rc = open_model_store(eng.opts_.mtp_model_path, eng.draft_store_, err);
			if (rc != 0 || !eng.draft_store_) {
				eng.shutdown();
				return rc != 0 ? rc : -EIO;
			}
			rc = eng.draft_store_->parse_model_config(eng.draft_cfg_, err);
			if (rc != 0) {
				eng.shutdown();
				return rc;
			}
			if (eng.draft_cfg_.vocab_size != 0u &&
			    eng.draft_cfg_.vocab_size != eng.cfg_.vocab_size) {
				set_err(err,
				        "MTP and target models must share the same vocab_size");
				eng.shutdown();
				return -EINVAL;
			}
			if (eng.draft_cfg_.d_model != eng.cfg_.d_model ||
			    eng.draft_cfg_.mtp_hidden_dim() != eng.cfg_.mtp_hidden_dim()) {
				set_err(err, "MTP and target models must share the same d_model "
				             "and MTP hidden width");
				eng.shutdown();
				return -EINVAL;
			}
			mtp_store = eng.draft_store_.get();
		} else {
			eng.draft_cfg_ = eng.cfg_;
		}

		if (!store_has_mtp_block(*mtp_store, eng.draft_cfg_)) {
			set_err(err, "speculative --draft-mode mtp requires a checkpoint with "
			             "nextn MTP tensors");
			eng.shutdown();
			return -EINVAL;
		}

		/*
			 * draft_gpu == target_gpu with the MTP block embedded in the target checkpoint: one backend runs the
			 * trunk and the MTP block and shares the target's embedding, head and scratch; secondary_ stays null.
			 */
		eng.same_gpu_spec_ = eng.opts_.mtp_model_path.empty() &&
		                     eng.opts_.draft_gpu == eng.opts_.target_gpu;
		eng.primary_ = eng.make_backend(eng.opts_.target_gpu, err);
		if (eng.primary_ && !eng.same_gpu_spec_)
			eng.secondary_ = eng.make_backend(eng.opts_.draft_gpu, err);
		if (!eng.primary_ || (!eng.same_gpu_spec_ && !eng.secondary_)) {
			eng.shutdown();
			return -EIO;
		}
		resolve_auto_hip_budget(
			eng.opts_,
			std::max(hip_total_vram_bytes(eng.opts_.target_gpu, eng.primary_.get()),
		                 hip_total_vram_bytes(eng.opts_.draft_gpu, eng.draft_backend())));

		const uint32_t mtp_cache_slots =
			(eng.opts_.target_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(
					  *eng.store_, eng.cfg_, eng.opts_, 0u, eng.cfg_.n_layers,
					  eng.cfg_.n_experts);
		const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
			eng.cfg_, eng.opts_,
			resolve_auto_kv_pool_tokens(
				*eng.store_, eng.cfg_, eng.opts_, eng.opts_.context_len,
				eng.effective_slots_, eng.opts_.target_gpu == GpuChoice::Hip, 0u,
				eng.cfg_.n_layers, true, true, 0u, 0u, mtp_cache_slots),
			eng.opts_.target_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length()
								 : 0u);
		uint64_t metal_estimate = 0u;
		uint64_t metal_budget = 0u;
		if (eng.opts_.target_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(
				eng.opts_,
				full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_,
			                        spec_max_verify_rows(eng.opts_), pool_tokens,
			                        mtp_cache_slots));
			metal_budget =
				std::max(metal_budget,
			                 metal_budget_bytes_for(eng.opts_, eng.opts_.target_gpu,
			                                        eng.primary_.get()));
		}
		if (eng.opts_.draft_gpu == GpuChoice::Metal) {
			metal_estimate +=
				estimate_mtp_metal_side_bytes(*mtp_store, eng.draft_cfg_, eng.opts_,
			                                      /*standalone=*/!eng.same_gpu_spec_);
			metal_budget = std::max(
				metal_budget, metal_budget_bytes_for(eng.opts_, eng.opts_.draft_gpu,
			                                             eng.draft_backend()));
		}
		rc = check_metal_working_set_preflight(metal_estimate, metal_budget, eng.opts_.mode,
		                                       eng.opts_.split_layer,
		                                       eng.opts_.expert_ratio, err);
		if (rc != 0) {
			eng.shutdown();
			return rc;
		}

		ExpertSlice mtp_slice{};
		mtp_slice.load_mtp = true;
		if (eng.same_gpu_spec_) {
			ExpertSlice target_mtp_slice =
				make_moe_cache_slice(0u, 0xFFFFFFFFu, false, true, mtp_cache_slots,
			                             eng.opts_.moe_cold_tier);
			rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers,
			                              true, true, target_mtp_slice);
			if (rc != 0) {
				set_err(err, "speculative MTP target load_model failed (" +
				                     std::to_string(rc) + ")");
				eng.shutdown();
				return rc;
			}
		} else {
			const ExpertSlice target_slice =
				make_moe_cache_slice(0u, 0xFFFFFFFFu, false, false, mtp_cache_slots,
			                             eng.opts_.moe_cold_tier);
			rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers,
			                              true, true, target_slice);
			if (rc != 0) {
				set_err(err, "speculative MTP target load_model failed (" +
				                     std::to_string(rc) + ")");
				eng.shutdown();
				return rc;
			}
			rc = eng.secondary_->load_model(*mtp_store, eng.draft_cfg_, 0u, 0u, true,
			                                true, mtp_slice);
			if (rc != 0) {
				set_err(err, "speculative MTP draft load_model failed (" +
				                     std::to_string(rc) + ")");
				eng.shutdown();
				return rc;
			}
		}

		const uint32_t pchunk = (eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk
		                                                       : kDefaultPrefillChunk;
		const KvPoolConfig kv_cfg = build_paged_kv_config(
			eng.opts_, eng.cfg_, eng.opts_.context_len, eng.effective_slots_,
			pool_tokens, std::max(pchunk, spec_max_verify_rows(eng.opts_)),
			/*allow_grow=*/true);
		rc = eng.primary_->alloc_state_paged(kv_cfg);
		if (rc == 0 && eng.secondary_)
			rc = eng.secondary_->alloc_state(eng.opts_.context_len);
		if (rc != 0) {
			set_err(err, "speculative MTP alloc_state_paged failed (" +
			                     std::to_string(rc) + ")");
			eng.shutdown();
			return rc;
		}

		/* Keep MTP shared hidden-state slab inside a single 64 MiB Cinder DART slab. */
		constexpr size_t kMaxDartSlab = 64u * 1024u * 1024u;
		const size_t elem_bytes = eng.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t per_row_bytes =
			static_cast<size_t>(eng.cfg_.mtp_hidden_dim()) * elem_bytes;
		if (per_row_bytes > 0u && kMaxDartSlab > MACRDNA_METAL_PAGE_SIZE) {
			const size_t max_rows =
				(kMaxDartSlab - MACRDNA_METAL_PAGE_SIZE) / per_row_bytes;
			const uint32_t max_chunk =
				(max_rows > 1u) ? static_cast<uint32_t>(max_rows - 1u) : 1u;
			if (eng.opts_.prefill_chunk > max_chunk)
				eng.opts_.prefill_chunk = max_chunk;
		}
		const size_t max_h_rows = std::max<size_t>(
			static_cast<size_t>(spec_max_verify_rows(eng.opts_)),
			static_cast<size_t>(std::max<uint32_t>(1u, eng.opts_.prefill_chunk)) + 1u);
		const size_t h_bytes = max_h_rows * per_row_bytes;
		const size_t slot_stride =
			align_up(std::max<size_t>(h_bytes, MACRDNA_METAL_PAGE_SIZE),
		                 MACRDNA_METAL_PAGE_SIZE);
		rc = eng.alloc_shared_arena(slot_stride, 1u, slot_stride, err);
		if (rc != 0) {
			eng.shutdown();
			return rc;
		}
		return 0;
	}

	/* DraftMode::External */
	if (eng.opts_.draft_model_path.empty()) {
		set_err(err, "speculative mode requires draft_model_path (or --draft-mode mtp)");
		eng.shutdown();
		return -EINVAL;
	}
	rc = open_model_store(eng.opts_.draft_model_path, eng.draft_store_, err);
	if (rc != 0 || !eng.draft_store_) {
		eng.shutdown();
		return rc != 0 ? rc : -EIO;
	}
	rc = eng.draft_store_->parse_model_config(eng.draft_cfg_, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	if (eng.draft_cfg_.vocab_size != eng.cfg_.vocab_size) {
		set_err(err, "draft and target models must share the same vocab_size");
		eng.shutdown();
		return -EINVAL;
	}
	if (eng.draft_cfg_.max_seq_len > 0u && eng.opts_.context_len > eng.draft_cfg_.max_seq_len)
		eng.opts_.context_len = eng.draft_cfg_.max_seq_len;

	eng.primary_ = eng.make_backend(eng.opts_.target_gpu, err);
	eng.secondary_ = eng.make_backend(eng.opts_.draft_gpu, err);
	if (!eng.primary_ || !eng.secondary_) {
		eng.shutdown();
		return -EIO;
	}
	resolve_auto_hip_budget(
		eng.opts_,
		std::max(hip_total_vram_bytes(eng.opts_.target_gpu, eng.primary_.get()),
	                 hip_total_vram_bytes(eng.opts_.draft_gpu, eng.secondary_.get())));

	const uint32_t ext_cache_slots =
		(eng.opts_.target_gpu == GpuChoice::Cpu)
			? 0u
			: resolve_moe_cache_slots_for_slice(*eng.store_, eng.cfg_, eng.opts_, 0u,
	                                                    eng.cfg_.n_layers, eng.cfg_.n_experts);
	const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.cfg_, eng.opts_,
		resolve_auto_kv_pool_tokens(*eng.store_, eng.cfg_, eng.opts_, eng.opts_.context_len,
	                                    eng.effective_slots_,
	                                    eng.opts_.target_gpu == GpuChoice::Hip, 0u,
	                                    eng.cfg_.n_layers, true, true, 0u, 0u, ext_cache_slots),
		eng.opts_.target_gpu == GpuChoice::Metal ? eng.primary_->max_buffer_length() : 0u);
	const bool draft_quant_ok = kv_types_fit_model(eng.draft_cfg_, eng.opts_);
	EngineOptions draft_opts = eng.opts_;
	if (!draft_quant_ok) {
		draft_opts.kv_type_k = KvCacheType::F16;
		draft_opts.kv_type_v = KvCacheType::F16;
	}
	if (!state_formats_fit_model(eng.draft_cfg_, draft_opts)) {
		draft_opts.cached_state_format_auto = false;
		draft_opts.cached_state_format = draft_opts.state_format;
	}
	const uint32_t draft_pool_tokens = clamp_kv_pool_to_buffer_limit(
		eng.draft_cfg_, draft_opts, eng.opts_.context_len,
		eng.opts_.draft_gpu == GpuChoice::Metal ? eng.secondary_->max_buffer_length() : 0u);
	uint64_t metal_estimate = 0u;
	uint64_t metal_budget = 0u;
	if (eng.opts_.target_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(
			eng.opts_, full_model_side(*eng.store_, eng.cfg_, eng.effective_slots_,
		                                   spec_max_verify_rows(eng.opts_), pool_tokens,
		                                   ext_cache_slots));
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.target_gpu,
		                                               eng.primary_.get()));
	}
	if (eng.opts_.draft_gpu == GpuChoice::Metal) {
		metal_estimate += estimate_metal_side_bytes(
			draft_opts, full_model_side(*eng.draft_store_, eng.draft_cfg_, 1u, 0u,
		                                    draft_pool_tokens));
		metal_budget = std::max(metal_budget,
		                        metal_budget_bytes_for(eng.opts_, eng.opts_.draft_gpu,
		                                               eng.secondary_.get()));
	}
	rc = check_metal_working_set_preflight(metal_estimate, metal_budget, eng.opts_.mode,
	                                       eng.opts_.split_layer, eng.opts_.expert_ratio, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}

	const ExpertSlice ext_target_slice = make_moe_cache_slice(
		0u, 0xFFFFFFFFu, false, false, ext_cache_slots, eng.opts_.moe_cold_tier);
	rc = eng.primary_->load_model(*eng.store_, eng.cfg_, 0u, eng.cfg_.n_layers, true, true,
	                              ext_target_slice);
	if (rc != 0) {
		set_err(err, "speculative target load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}
	rc = eng.secondary_->load_model(*eng.draft_store_, eng.draft_cfg_, 0u,
	                                eng.draft_cfg_.n_layers, true, true);
	if (rc != 0) {
		set_err(err, "speculative draft load_model failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	const uint32_t pchunk =
		(eng.opts_.prefill_chunk > 0u) ? eng.opts_.prefill_chunk : kDefaultPrefillChunk;
	const KvPoolConfig target_kv_cfg = build_paged_kv_config(
		eng.opts_, eng.cfg_, eng.opts_.context_len, eng.effective_slots_, pool_tokens,
		std::max<uint32_t>(pchunk, eng.opts_.draft_tokens + 1u), /*allow_grow=*/true);
	const KvPoolConfig draft_kv_cfg{eng.opts_.context_len,
	                                1u,
	                                draft_pool_tokens,
	                                draft_opts.kv_type_k,
	                                draft_opts.kv_type_v,
	                                draft_opts.state_format,
	                                draft_opts.resolved_cached_state_format(),
	                                std::max<uint32_t>(pchunk, eng.opts_.draft_tokens + 1u)};
	rc = eng.primary_->alloc_state_paged(target_kv_cfg);
	if (rc == 0)
		rc = eng.secondary_->alloc_state_paged(draft_kv_cfg);
	if (rc != 0) {
		set_err(err, "speculative alloc_state_paged failed (" + std::to_string(rc) + ")");
		eng.shutdown();
		return rc;
	}

	rc = eng.alloc_shared_arena(MACRDNA_METAL_PAGE_SIZE, 1u, MACRDNA_METAL_PAGE_SIZE, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	return 0;
}

} /* namespace cinder */
