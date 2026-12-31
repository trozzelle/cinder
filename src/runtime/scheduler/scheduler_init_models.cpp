#include "runtime/scheduler/internal/scheduler_impl.h"
#include "backend/hip/hip_runtime.h"
#include "backend/metal/metal_runtime.h"
#include "base/log.h"
#include "fit/model_memory_geometry.h"
#include "fit/quant_isq.h"
#include "runtime/cache/kv_swap_store.h"
#include "runtime/cache/prefix_cache.h"
#include "runtime/cache/prefix_disk_store.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::init_validate_and_load(DualGpuEngine &eng, std::string *err)
{

	if (eng.opts_.model_path.empty()) {
		set_err(err, "model_path is empty");
		return -EINVAL;
	}
	if (!std::isfinite(eng.opts_.hip_vram_budget_gb) || eng.opts_.hip_vram_budget_gb < 0.0f) {
		set_err(err, "hip_vram_budget_gb must be finite and >= 0 (0 = auto)");
		return -EINVAL;
	}
	if (!std::isfinite(eng.opts_.cuda_vram_budget_gb) || eng.opts_.cuda_vram_budget_gb < 0.0f) {
		set_err(err, "cuda_vram_budget_gb must be finite and >= 0 (0 = auto)");
		return -EINVAL;
	}
	if (!std::isfinite(eng.opts_.metal_vram_budget_gb) ||
	    eng.opts_.metal_vram_budget_gb < 0.0f) {
		set_err(err, "metal_vram_budget_gb must be finite and >= 0 (0 = auto)");
		return -EINVAL;
	}
	if (!std::isfinite(eng.opts_.expert_ratio) || eng.opts_.expert_ratio < 0.0f ||
	    eng.opts_.expert_ratio > 1.0f) {
		set_err(err, "expert_ratio must be finite and in [0, 1]");
		return -EINVAL;
	}
	if (!kv_type_is_valid(eng.opts_.kv_type_k) || !kv_type_is_valid(eng.opts_.kv_type_v)) {
		set_err(err, "invalid KV cache type");
		return -EINVAL;
	}
	if (!recurrent_state_format_is_valid_live(eng.opts_.state_format)) {
		set_err(err, "invalid live recurrent state_format (expected fp32 or bf16)");
		return -EINVAL;
	}
	if (!recurrent_state_format_is_valid_cached(eng.opts_.resolved_cached_state_format())) {
		set_err(err, "invalid cached_state_format (expected fp32, bf16 or q8_0)");
		return -EINVAL;
	}
	if (eng.opts_.prefill_chunk == 0u)
		eng.opts_.prefill_chunk = kDefaultPrefillChunk;
	if (eng.opts_.draft_tokens == 0u)
		eng.opts_.draft_tokens = 4u;

	if (eng.opts_.mode == ExecMode::Speculative && eng.opts_.draft_mode == DraftMode::Ngram)
		eng.opts_.draft_gpu = eng.opts_.target_gpu;
	const bool cuda_in_dual_mode = (eng.opts_.mode == ExecMode::LayerSplit &&
	                                (eng.opts_.first_gpu == GpuChoice::Cuda ||
	                                 eng.opts_.second_gpu == GpuChoice::Cuda)) ||
	                               (eng.opts_.mode == ExecMode::ExpertSplit &&
	                                (eng.opts_.first_gpu == GpuChoice::Cuda ||
	                                 eng.opts_.second_gpu == GpuChoice::Cuda)) ||
	                               ((eng.opts_.mode == ExecMode::PrefillDecode ||
	                                 eng.opts_.mode == ExecMode::PrefillAccel) &&
	                                (eng.opts_.prefill_gpu == GpuChoice::Cuda ||
	                                 eng.opts_.decode_gpu == GpuChoice::Cuda)) ||
	                               (eng.opts_.mode == ExecMode::Speculative &&
	                                eng.opts_.draft_mode != DraftMode::Ngram &&
	                                !(eng.opts_.draft_mode == DraftMode::Eagle3 &&
	                                  eng.opts_.draft_gpu == GpuChoice::Cuda &&
	                                  eng.opts_.target_gpu == GpuChoice::Cuda) &&
	                                (eng.opts_.draft_gpu == GpuChoice::Cuda ||
	                                 eng.opts_.target_gpu == GpuChoice::Cuda));
	if (cuda_in_dual_mode) {
		set_err(err, std::string("CUDA backend supports single-cuda mode only; ") +
		                     exec_mode_name(eng.opts_.mode) + " is unsupported");
		return -ENOTSUP;
	}

	int rc = open_model_store(eng.opts_.model_path, eng.store_, err);
	if (rc != 0 || !eng.store_) {
		eng.shutdown();
		return rc != 0 ? rc : -EIO;
	}

	rc = eng.store_->parse_model_config(eng.cfg_, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}

	rc = eng.tok_.load_from_store(*eng.store_, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}
	if (!eng.opts_.chat_template_file.empty()) {
		rc = eng.tok_.load_chat_template_file(eng.opts_.chat_template_file, err);
		if (rc != 0) {
			eng.shutdown();
			return rc;
		}
	}

	rc = encoder_load_head_weights(*eng.store_, eng.cfg_, eng.encoder_heads_, err);
	if (rc != 0) {
		eng.shutdown();
		return rc;
	}

	if (!eng.cfg_.is_bidirectional() && !kv_types_fit_model(eng.cfg_, eng.opts_)) {
		set_err(err, eng.cfg_.uses_mla() ? "quantized KV cache (q8_0/q4_0/tq4/tq3) "
		                                   "requires the compressed MLA row "
		                                   "(kv_lora_rank + qk_rope_head_dim) to be a "
		                                   "multiple of 32 elements"
		                                 : "quantized KV cache (q8_0/q4_0/tq4/tq3) "
		                                   "requires head_dim % 32 == 0");
		eng.shutdown();
		return -EINVAL;
	}
	if (!state_formats_fit_model(eng.cfg_, eng.opts_)) {
		set_err(err, "cached recurrent state format (q8_0) requires recurrent state "
		             "element count % 32 == 0");
		eng.shutdown();
		return -EINVAL;
	}
	return 0;
}

int DualGpuEngine::ExecState::init_vision_and_audio(DualGpuEngine &eng, std::string *err)
{
	int rc = 0;
	if (eng.opts_.vision_gpu != VisionGpuChoice::Disabled) {
		std::unique_ptr<ModelStore> mmproj_store;
		const ModelStore *vstore = nullptr;
		std::string verr;
		if (!eng.opts_.mmproj_path.empty()) {
			rc = open_model_store(eng.opts_.mmproj_path, mmproj_store, &verr);
			if (rc != 0 || !mmproj_store) {
				set_err(err, "failed to open mmproj '" + eng.opts_.mmproj_path +
				                     "': " + verr);
				eng.shutdown();
				return rc != 0 ? rc : -EIO;
			}
			if (!mmproj_store->has_vision_weights()) {
				set_err(err, "mmproj '" + eng.opts_.mmproj_path +
				                     "' contains no vision weights");
				eng.shutdown();
				return -EINVAL;
			}
			vstore = mmproj_store.get();
		} else if (eng.store_->has_vision_weights()) {
			vstore = eng.store_.get();
		}

		if (vstore) {
			eng.vision_cfg_ = VisionConfig{};
			rc = vstore->parse_vision_config(eng.vision_cfg_, &verr);
			if (rc != 0) {
				set_err(err, "failed to parse vision config: " + verr);
				eng.shutdown();
				return rc;
			}
			if (!eng.vision_cfg_.valid()) {
				set_err(err, "invalid vision config (arch/dimensions)");
				eng.shutdown();
				return -EINVAL;
			}
			if (eng.vision_cfg_.out_hidden_size != eng.cfg_.d_model) {
				set_err(err,
				        "vision out_hidden_size (" +
				                std::to_string(eng.vision_cfg_.out_hidden_size) +
				                ") != text d_model (" +
				                std::to_string(eng.cfg_.d_model) + ")");
				eng.shutdown();
				return -EINVAL;
			}

			VisionGpuChoice vchoice =
				resolve_vision_gpu(eng.opts_.mode, eng.opts_.vision_gpu);
			if (vchoice == VisionGpuChoice::Metal &&
			    eng.opts_.vision_gpu == VisionGpuChoice::Auto) {
				if (MetalRuntime *mrt = eng.ensure_vision_metal_rt())
					eng.vision_backend_ = create_metal_vision_backend(mrt);
				if (!eng.vision_backend_) {
					eng.vision_metal_rt_.reset();
					vchoice = VisionGpuChoice::Cpu;
				}
			}
			if (!eng.vision_backend_) {
				switch (vchoice) {
				case VisionGpuChoice::Metal:
					if (MetalRuntime *mrt = eng.ensure_vision_metal_rt(&verr))
						eng.vision_backend_ =
							create_metal_vision_backend(mrt);
					break;
				case VisionGpuChoice::Hip:
					if (HipRuntime *hrt = eng.ensure_vision_hip_rt(&verr))
						eng.vision_backend_ =
							create_hip_vision_backend(hrt);
					break;
				case VisionGpuChoice::Cpu:
					eng.vision_backend_ = create_cpu_vision_backend();
					break;
				default:
					break;
				}
			}
			if (!eng.vision_backend_) {
				set_err(err, std::string("vision backend '") +
				                     vision_gpu_name(vchoice) + "' is unavailable");
				eng.shutdown();
				return -ENODEV;
			}
			rc = eng.vision_backend_->load(*vstore, eng.vision_cfg_, &verr);
			if (rc != 0) {
				set_err(err, "vision backend load failed: " + verr);
				eng.shutdown();
				return rc;
			}

			/* Deterministic model fingerprint: vision weights content + every shape-affecting config field. */
			const Digest32 vfp = compute_store_fingerprint(*vstore, nullptr, nullptr);
			std::vector<uint8_t> fb;
			append_str(fb, "cinder:vision-fp:v2");
			fb.insert(fb.end(), vfp.begin(), vfp.end());
			uint32_t rope_theta_bits = 0u;
			std::memcpy(&rope_theta_bits, &eng.vision_cfg_.rope_theta,
			            sizeof(rope_theta_bits));
			const uint32_t fields[] = {
				static_cast<uint32_t>(eng.vision_cfg_.arch),
				eng.vision_cfg_.depth,
				eng.vision_cfg_.hidden_size,
				eng.vision_cfg_.intermediate_size,
				eng.vision_cfg_.out_hidden_size,
				eng.vision_cfg_.num_heads,
				eng.vision_cfg_.patch_size,
				eng.vision_cfg_.temporal_patch_size,
				eng.vision_cfg_.spatial_merge_size,
				eng.vision_cfg_.num_position_embeddings,
				eng.vision_cfg_.image_size,
				eng.vision_cfg_.mm_tokens_per_image,
				eng.vision_cfg_.pooling_kernel_size,
				eng.vision_cfg_.default_output_length,
				eng.vision_cfg_.max_tiles,
				static_cast<uint32_t>(eng.vision_cfg_.projector_kind),
				static_cast<uint32_t>(eng.vision_cfg_.act_kind),
				static_cast<uint32_t>(eng.vision_cfg_.standardize ? 1u : 0u),
				static_cast<uint32_t>(eng.vision_cfg_.use_clipped_linears ? 1u
			                                                                  : 0u),
				rope_theta_bits,
				static_cast<uint32_t>(
					eng.vision_cfg_.deepstack_visual_indexes.size()),
			};
			const auto *fbytes = reinterpret_cast<const uint8_t *>(fields);
			fb.insert(fb.end(), fbytes, fbytes + sizeof(fields));
			for (uint32_t di : eng.vision_cfg_.deepstack_visual_indexes) {
				const auto *d = reinterpret_cast<const uint8_t *>(&di);
				fb.insert(fb.end(), d, d + sizeof(di));
			}
			const uint64_t px[2] = {eng.vision_cfg_.min_pixels,
			                        eng.vision_cfg_.max_pixels};
			const auto *pxb = reinterpret_cast<const uint8_t *>(px);
			fb.insert(fb.end(), pxb, pxb + sizeof(px));
			const Digest16 mfp = sha256_prefix16(fb.data(), fb.size());
			std::copy(mfp.begin(), mfp.end(), eng.vision_model_fp_.begin());

			eng.vision_embed_cache_ = std::make_unique<VisionEmbedCache>(
				eng.opts_.vision_cache_mb * 1024u * 1024u);
		}
		/* mmproj_store (if any) is released here; the backend owns its materialized weights. */
	}

	/* Embedded Audio-in-VLM tower (Gemma 4 USM Conformer / Qwen2.5-Omni). */
	if (eng.cfg_.has_audio_vlm() && eng.opts_.vision_gpu != VisionGpuChoice::Disabled) {
		if (eng.cfg_.audio_vlm.out_hidden_size != eng.cfg_.d_model) {
			set_err(err, "audio_vlm out_hidden_size (" +
			                     std::to_string(eng.cfg_.audio_vlm.out_hidden_size) +
			                     ") != text d_model (" +
			                     std::to_string(eng.cfg_.d_model) + ")");
			eng.shutdown();
			return -EINVAL;
		}
		const VisionGpuChoice achoice =
			resolve_audio_vlm_gpu(eng.opts_.mode, eng.opts_.vision_gpu);
		std::string aerr;
		auto try_audio_choice = [&](VisionGpuChoice ch) -> int {
			std::unique_ptr<AudioVlmBackend> cand;
			switch (ch) {
			case VisionGpuChoice::Metal:
				if (MetalRuntime *mrt = eng.ensure_audio_vlm_metal_rt(&aerr))
					cand = create_metal_audio_vlm_backend(mrt);
				break;
			case VisionGpuChoice::Hip:
				if (HipRuntime *hrt = eng.ensure_audio_vlm_hip_rt(&aerr))
					cand = create_hip_audio_vlm_backend(hrt);
				break;
			case VisionGpuChoice::Cpu:
				cand = create_cpu_audio_vlm_backend();
				break;
			default:
				return -ENODEV;
			}
			if (!cand)
				return -ENODEV;
			const int arc = cand->init(*eng.store_, eng.cfg_.audio_vlm, &aerr);
			if (arc != 0)
				return arc;
			eng.audio_vlm_backend_ = std::move(cand);
			return 0;
		};
		int arc = try_audio_choice(achoice);
		if (arc != 0 && eng.opts_.vision_gpu == VisionGpuChoice::Auto &&
		    achoice != VisionGpuChoice::Cpu) {
			eng.audio_vlm_metal_rt_.reset();
			eng.audio_vlm_hip_rt_.reset();
			aerr.clear();
			arc = try_audio_choice(VisionGpuChoice::Cpu);
		}
		if (arc != 0) {
			set_err(err, "audio_vlm backend init failed: " + aerr);
			eng.shutdown();
			return arc;
		}
		eng.audio_embed_cache_ = std::make_unique<AudioEmbedCache>(
			eng.opts_.audio_vlm_cache_mb * 1024u * 1024u);
	}
	return 0;
}

int DualGpuEngine::ExecState::init_isq_and_fit(DualGpuEngine &eng, std::string *err)
{
	int rc = 0;
	/* Load-time in-situ quantization (--weights auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4). */
	if (eng.opts_.isq.active()) {
		if (eng.opts_.isq.is_auto) {
			if (!eng.opts_.auto_mode && eng.opts_.mode == ExecMode::SingleCuda) {
				set_err(err, "--weights auto is not supported for single-cuda; "
				             "specify an explicit scheme (e.g. --weights q8_0 or "
				             "--weights mlx4)");
				eng.shutdown();
				return -ENOTSUP;
			}
			FitRequest freq;
			rc = build_engine_fit_request(eng.opts_, *eng.store_, eng.cfg_, freq, err);
			if (rc != 0) {
				eng.shutdown();
				return rc;
			}
			uint64_t extra_vision_bytes = 0u;
			if (!eng.opts_.mmproj_path.empty() &&
			    eng.opts_.vision_gpu != VisionGpuChoice::Disabled) {
				std::string merr;
				rc = inspect_mmproj_vision_bytes(eng.opts_.mmproj_path,
				                                 extra_vision_bytes, &merr);
				if (rc != 0) {
					set_err(err, "failed to size mmproj '" +
					                     eng.opts_.mmproj_path + "': " + merr);
					eng.shutdown();
					return rc;
				}
			}
			bool hip_avail = false;
			uint64_t hip_total = 0u;
			uint64_t hip_free = 0u;
			if (fit_request_needs_hip(freq))
				hip_avail = probe_hip_device_vram(eng.opts_.hip_lib_path, hip_total,
				                                  hip_free);
			const HardwareProfile hw =
				detect_host_hardware_profile(hip_avail, hip_total, hip_free, 0u);
			IsqScheme resolved = IsqScheme::None;
			rc = resolve_auto_isq_scheme(*eng.store_, eng.cfg_, hw, freq, eng.opts_.isq,
			                             resolved, nullptr, eng.opts_.state_format,
			                             extra_vision_bytes);
			if (rc != 0) {
				set_err(err, "auto ISQ resolution failed");
				eng.shutdown();
				return rc;
			}
			eng.opts_.isq.is_auto = false;
			eng.opts_.isq.scheme = resolved;
			if (resolved == IsqScheme::None) {
				CINDER_LOG_INFO("loader",
				                "ISQ (auto): keeping native checkpoint weights");
			} else {
				CINDER_LOG_INFO("loader", "ISQ (auto): selected scheme '%s'",
				                isq_scheme_name(resolved));
			}
		}
		if (eng.opts_.isq.scheme != IsqScheme::None) {
			eng.store_ = wrap_model_store_isq(std::move(eng.store_), eng.opts_.isq);
			if (const auto *isq_store =
			            dynamic_cast<const IsqModelStore *>(eng.store_.get())) {
				if (isq_store->quantized_tensor_count() > 0u) {
					constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
					CINDER_LOG_INFO(
						"loader",
						"ISQ (%s): %zu tensors (%.2f GiB -> %.2f GiB, "
						"saved %.2f GiB)",
						isq_scheme_name(isq_store->scheme()),
						isq_store->quantized_tensor_count(),
						static_cast<double>(
							isq_store->original_weight_bytes()) /
							kGiB,
						static_cast<double>(
							isq_store->quantized_weight_bytes()) /
							kGiB,
						static_cast<double>(isq_store->saved_bytes()) /
							kGiB);
				} else {
					CINDER_LOG_INFO("loader",
					                "ISQ (%s): no eligible unquantized tensors "
					                "(keeping checkpoint weights as-is)",
					                isq_scheme_name(isq_store->scheme()));
				}
			}
		}
	}

	/* Auto-load host/model calibration profile before auto-fit and backend sizing. */
	maybe_load_engine_calibration(*eng.store_, eng.cfg_, eng.opts_);

	eng.fit_reason_.clear();
	if (eng.opts_.auto_mode || eng.opts_.context_len == 0u) {
		ModelFootprint fp;
		inspect_model_footprint_store(*eng.store_, eng.cfg_, eng.opts_.kv_type_k,
		                              eng.opts_.kv_type_v, fp, eng.opts_.state_format);
		if (!eng.opts_.mmproj_path.empty() &&
		    eng.opts_.vision_gpu != VisionGpuChoice::Disabled) {
			std::string merr;
			rc = apply_mmproj_footprint(eng.opts_.mmproj_path, fp, &merr);
			if (rc != 0) {
				set_err(err, "failed to size mmproj '" + eng.opts_.mmproj_path +
				                     "': " + merr);
				eng.shutdown();
				return rc;
			}
		}
		FitRequest freq;
		rc = build_engine_fit_request(eng.opts_, *eng.store_, eng.cfg_, freq, err);
		if (rc != 0) {
			eng.shutdown();
			return rc;
		}
		bool hip_avail = false;
		uint64_t hip_total = 0u;
		uint64_t hip_free = 0u;
		if (fit_request_needs_hip(freq))
			hip_avail =
				probe_hip_device_vram(eng.opts_.hip_lib_path, hip_total, hip_free);
		const HardwareProfile hw =
			detect_host_hardware_profile(hip_avail, hip_total, hip_free, 0u);
		const FitPlan plan = eng.opts_.auto_mode ? plan_model_fit(fp, hw, freq)
		                                         : plan_live_explicit_fit(fp, hw, freq);
		if (eng.opts_.auto_mode || plan.fits)
			eng.fit_reason_ = plan.reason;
		if (eng.opts_.auto_mode) {
			if (!plan.fits) {
				set_err(err, "auto-fit failed: " + plan.reason);
				eng.shutdown();
				return -ENOMEM;
			}
			eng.opts_.mode = plan.chosen_mode;
			eng.opts_.first_gpu = plan.first_gpu;
			eng.opts_.second_gpu = plan.second_gpu;
			if (eng.opts_.mode == ExecMode::PrefillDecode ||
			    eng.opts_.mode == ExecMode::PrefillAccel) {
				eng.opts_.prefill_gpu = plan.first_gpu;
				eng.opts_.decode_gpu = plan.second_gpu;
				if (plan.resolved_pd_min_prompt_tokens > 0u &&
				    eng.opts_.explicit_flags.cli_parsed &&
				    !eng.opts_.explicit_flags.pd_min_prompt_tokens_set) {
					eng.opts_.pd_min_prompt_tokens =
						plan.resolved_pd_min_prompt_tokens;
				}
			}
			if (eng.opts_.split_layer == 0u && plan.split_layer > 0u)
				eng.opts_.split_layer = plan.split_layer;
			if (eng.opts_.expert_ratio == 0.0f && plan.expert_ratio > 0.0f)
				eng.opts_.expert_ratio = plan.expert_ratio;
			if (plan.moe_cache_enabled && eng.opts_.moe_cache_slots == 0u &&
			    plan.moe_cache_slots > 0u)
				eng.opts_.moe_cache_slots = plan.moe_cache_slots;
			if (eng.opts_.context_len == 0u)
				eng.opts_.context_len = plan.resolved_context_len;
			CINDER_LOG_INFO("scheduler", "auto-fit: %s", plan.reason.c_str());
		} else if (eng.opts_.context_len == 0u) {
			/* --context-len auto: never fall back to the checkpoint's full context when sizing fails. */
			if (!plan.fits || plan.resolved_context_len == 0u) {
				set_err(err, "auto context sizing failed (pass an explicit "
				             "--context-len): " +
				                     plan.reason);
				eng.shutdown();
				return -ENOMEM;
			}
			if (plan.moe_cache_enabled && eng.opts_.moe_cache_slots == 0u &&
			    plan.moe_cache_slots > 0u)
				eng.opts_.moe_cache_slots = plan.moe_cache_slots;
			eng.opts_.context_len = plan.resolved_context_len;
		}
	}

	if (eng.opts_.context_len == 0u)
		eng.opts_.context_len = eng.cfg_.max_seq_len > 0u ? eng.cfg_.max_seq_len : 2048u;
	else if (eng.cfg_.max_seq_len > 0u && eng.opts_.context_len > eng.cfg_.max_seq_len)
		eng.opts_.context_len = eng.cfg_.max_seq_len;

	eng.effective_slots_ = effective_batch_slots(eng.opts_);
	eng.opts_.max_batch_size = eng.effective_slots_;

	/*
	 * Inkling 2 supports single-backend modes plus visit-aware LayerSplit and
	 * ExpertSplit; Speculative and PrefillDecode remain unsupported.
	 */
	const bool inkling2_topology_ok =
		eng.opts_.mode == ExecMode::SingleCpu || eng.opts_.mode == ExecMode::SingleMetal ||
		eng.opts_.mode == ExecMode::SingleHip || eng.opts_.mode == ExecMode::SingleCuda ||
		eng.opts_.mode == ExecMode::LayerSplit || eng.opts_.mode == ExecMode::ExpertSplit;
	if (eng.cfg_.is_inkling2() && !inkling2_topology_ok) {
		set_err(err,
		        std::string(
				"inkling2_loop supports only single-cpu, single-metal, single-hip, "
				"single-cuda, layer-split and expert-split (requested ") +
		                exec_mode_name(eng.opts_.mode) + ")");
		eng.shutdown();
		return -ENOTSUP;
	}
	const bool bidir_topology_ok =
		eng.opts_.mode == ExecMode::SingleCpu || eng.opts_.mode == ExecMode::SingleMetal ||
		eng.opts_.mode == ExecMode::SingleHip || eng.opts_.mode == ExecMode::SingleCuda;
	if (eng.cfg_.is_bidirectional() && !bidir_topology_ok) {
		set_err(err, std::string("bidirectional encoder models support only single-cpu, "
		                         "single-metal, "
		                         "single-hip and single-cuda (requested ") +
		                     exec_mode_name(eng.opts_.mode) + ")");
		eng.shutdown();
		return -ENOTSUP;
	}

	return 0;
}

int DualGpuEngine::ExecState::init_post_load(DualGpuEngine &eng, std::string *err)
{
	if (eng.opts_.mode == ExecMode::Speculative) {
		if (!eng.opts_.adaptive_draft_explicit && !eng.opts_.draft_tokens_explicit &&
		    eng.opts_.target_gpu != GpuChoice::Cpu) {
			eng.opts_.adaptive_draft.enabled = true;
		}
		eng.spec_hold_cost_curve_.reset();
		eng.spec_hold_cost_curve_.default_draft_ratio =
			(eng.opts_.draft_mode == DraftMode::Ngram)
				? 0.0
				: ((eng.opts_.draft_mode == DraftMode::DFlash2 ||
		                    eng.opts_.draft_mode == DraftMode::Eagle3)
		                           ? 0.08
		                           : 0.12);
		eng.spec_hold_cost_curve_.draft_cost_parallel =
			(eng.opts_.draft_mode == DraftMode::DFlash2 ||
		         eng.opts_.draft_mode == DraftMode::Ngram);
		eng.rebuild_spec_drafter();
	}

	if (!eng.cfg_.is_bidirectional()) {
		bool portable = false;
		const bool has_rec_delta_s = model_has_recurrent_delta_s(eng.cfg_) ||
		                             (eng.opts_.mode == ExecMode::Speculative &&
		                              eng.opts_.draft_mode == DraftMode::External &&
		                              eng.draft_store_ != nullptr &&
		                              model_has_recurrent_delta_s(eng.draft_cfg_));
		const ModelConfig *dcfg =
			(eng.opts_.mode == ExecMode::Speculative &&
		         eng.opts_.draft_mode == DraftMode::External && eng.draft_store_ != nullptr)
				? &eng.draft_cfg_
				: nullptr;
		eng.prefix_ns_hash_ = compute_prefix_namespace(
			eng.opts_, eng.cfg_, *eng.store_, eng.draft_store_.get(), dcfg, eng.tok_,
			eng.primary_.get(), eng.secondary_.get(), eng.resolved_split_layer_,
			eng.resolved_hip_experts_, has_rec_delta_s, portable);
		eng.prefix_portable_pure_kv_ = portable;
	}

	if (!eng.cfg_.is_bidirectional() && eng.opts_.prefix_cache_slots > 0u &&
	    eng.opts_.prefix_cache_mb > 0u) {
		PrefixCacheConfig pcfg;
		pcfg.max_slots = eng.opts_.prefix_cache_slots;
		pcfg.max_bytes = eng.opts_.prefix_cache_mb * 1024ull * 1024ull;
		pcfg.history_spacing = eng.opts_.cache_history_spacing;
		/* Hybrid/recurrent, PLE, QSA/DSA, Inkling 2, and speculative topologies
		 * require exact checkpoint boundaries — preserve anchor checkpoints.
		 * In expert-split mode secondary_ holds only routed experts (no KV state),
		 * so pure-KV classification follows primary_. */
		const bool all_pure_kv =
			eng.primary_ && eng.primary_->is_portable_pure_kv() &&
			(!eng.secondary_ || eng.opts_.mode == ExecMode::ExpertSplit ||
		         eng.secondary_->is_portable_pure_kv()) &&
			eng.opts_.mode != ExecMode::Speculative;
		pcfg.is_hybrid = !all_pure_kv;
		if (eng.opts_.prefix_cache_disk_mb > 0u) {
			pcfg.disk.namespace_hash = eng.prefix_ns_hash_;
			pcfg.disk.portable_pure_kv = eng.prefix_portable_pure_kv_;
			pcfg.disk.dir = eng.opts_.prefix_cache_dir.empty()
			                        ? default_prefix_cache_dir()
			                        : expand_tilde_path(eng.opts_.prefix_cache_dir);
			pcfg.disk.max_disk_bytes =
				static_cast<uint64_t>(eng.opts_.prefix_cache_disk_mb) * 1024ull *
				1024ull;
			pcfg.disk.max_daily_write_bytes =
				static_cast<uint64_t>(eng.opts_.prefix_cache_disk_writes_gb) *
				1024ull * 1024ull * 1024ull;
		}
		eng.prefix_cache_ = std::make_unique<PrefixCache>(pcfg);
	}

	if (!eng.cfg_.is_bidirectional()) {
		KvSwapConfig scfg{};
		scfg.max_ram_bytes =
			static_cast<uint64_t>(eng.opts_.kv_swap_ram_mb) * 1024ull * 1024ull;
		scfg.max_disk_bytes =
			static_cast<uint64_t>(eng.opts_.kv_swap_disk_mb) * 1024ull * 1024ull;
		scfg.max_daily_write_bytes =
			static_cast<uint64_t>(eng.opts_.kv_swap_disk_writes_gb) * 1024ull *
			1024ull * 1024ull;
		scfg.dir = eng.opts_.kv_swap_dir.empty() ? default_kv_swap_dir()
		                                         : expand_tilde_path(eng.opts_.kv_swap_dir);
		eng.kv_swap_store_ = std::make_unique<KvSwapStore>();
		std::string sw_err;
		int sw_rc = eng.kv_swap_store_->open(scfg, &sw_err);
		if (sw_rc != 0) {
			set_err(err, "kv swap store init failed: " + sw_err);
			eng.shutdown();
			return sw_rc;
		}
	}

	/* Load startup runtime LoRA adapters (--lora [<name>=]<path>[:<scale>]) before HeadScreen claims residual VRAM. */
	size_t unnamed_idx = 0u;
	for (const LoraSpec &spec : eng.opts_.loras) {
		const std::string reg_name =
			spec.name.empty() ? ("__default_" + std::to_string(unnamed_idx++))
					  : spec.name;
		int lrc = eng.load_lora(reg_name, spec.path, spec.scale, spec.default_active, err);
		if (lrc != 0) {
			eng.shutdown();
			return lrc;
		}
	}

	/*
	 * The optional HeadScreen index goes last so it only uses VRAM left after weights, KV, and startup LoRAs, and
	 * leaves room for the prefill scratch allocated on first use. An external draft model only ever runs its dense head.
	 */
	if (!eng.cfg_.is_encoder_only()) {
		const uint64_t base_hs_reserve =
			estimate_scratch_vram_bytes(eng.cfg_, eng.opts_, /*experts_only=*/false,
		                                    /*has_head=*/true, eng.opts_.context_len);
		const uint64_t kv_tok_bytes = kv_pool_token_bytes(eng.cfg_, eng.opts_);
		auto deferred_kv_reserve = [&](ComputeBackend *be, uint32_t l0,
		                               uint32_t l1) -> uint64_t {
			if (!be || kv_tok_bytes == 0u)
				return 0u;
			const KvPoolStats st = be->kv_pool_stats();
			if (st.total_blocks == 0u || st.max_blocks <= st.total_blocks)
				return 0u;
			const uint64_t growth_tokens =
				static_cast<uint64_t>(st.max_blocks - st.total_blocks) *
				kKvBlockSize;
			return growth_tokens * count_paged_kv_layers(eng.cfg_, l0, l1) *
			       kv_tok_bytes;
		};
		const uint32_t pri_l1 = (eng.opts_.mode == ExecMode::LayerSplit)
		                                ? eng.resolved_split_layer_
		                                : eng.cfg_.n_layers;
		const uint32_t sec_l0 =
			(eng.opts_.mode == ExecMode::LayerSplit) ? eng.resolved_split_layer_ : 0u;
		if (eng.primary_) {
			eng.primary_->prepare_head_screen(
				base_hs_reserve +
				deferred_kv_reserve(eng.primary_.get(), 0u, pri_l1));
		}
		if (eng.secondary_ && eng.opts_.mode != ExecMode::Speculative) {
			eng.secondary_->prepare_head_screen(
				base_hs_reserve + deferred_kv_reserve(eng.secondary_.get(), sec_l0,
			                                              eng.cfg_.n_layers));
		}
	}

	if (eng.opts_.mode == ExecMode::Speculative && eng.opts_.spec_calibrate_hold_costs &&
	    eng.primary_ && !eng.cfg_.is_bidirectional() && eng.primary_->bind_thread() == 0) {
		static constexpr uint32_t kProbeWidths[] = {1u, 2u, 4u, 8u, 16u};
		const uint32_t max_w = std::min<uint32_t>(
			{SpecHoldCostCurve::kMaxWidth, spec_max_verify_rows(eng.opts_),
		         std::max<uint32_t>(1u, eng.opts_.context_len / 2u)});
		const bool try_head_screen =
			(eng.opts_.head_screen != HeadScreenMode::Off) && !eng.opts_.dump_logits;
		const uint32_t hs_top_k = std::clamp<uint32_t>(
			eng.opts_.top_k > 0u ? eng.opts_.top_k : 1u, 1u, kCompactLogitMaxK);
		std::vector<int32_t> probe_toks(max_w, 0);
		std::vector<CompactLogitRow> probe_compact(max_w);
		std::vector<float> probe_logits;
		for (uint32_t m : kProbeWidths) {
			if (m > max_w)
				continue;
			eng.primary_->reset_slot(0u);
			const auto t0 = std::chrono::steady_clock::now();
			int prc = 0;
			if (eng.cfg_.needs_ple_tokens())
				prc = eng.primary_->set_ple_tokens(probe_toks.data(), 0u, m);
			if (prc == 0)
				prc = eng.primary_->embed_tokens(probe_toks.data(), m);
			if (prc == 0)
				prc = eng.primary_->run_layer_range(0u, eng.cfg_.n_layers, 0u, m);
			if (prc == 0) {
				if (try_head_screen) {
					prc = eng.primary_->final_norm_and_lm_head_topk(
						m, false, hs_top_k, probe_compact.data());
					if (prc == -ENOTSUP) {
						if (probe_logits.size() <
						    static_cast<size_t>(max_w) *
						            eng.cfg_.vocab_size)
							probe_logits.resize(
								static_cast<size_t>(max_w) *
								eng.cfg_.vocab_size);
						prc = eng.primary_->final_norm_and_lm_head(
							m, false, probe_logits.data());
					}
				} else {
					if (probe_logits.size() <
					    static_cast<size_t>(max_w) * eng.cfg_.vocab_size)
						probe_logits.resize(static_cast<size_t>(max_w) *
						                    eng.cfg_.vocab_size);
					prc = eng.primary_->final_norm_and_lm_head(
						m, false, probe_logits.data());
				}
			}
			if (prc == 0)
				prc = eng.primary_->sync();
			const auto t1 = std::chrono::steady_clock::now();
			eng.primary_->reset_slot(0u);
			if (prc == 0) {
				const double ms =
					std::chrono::duration<double, std::milli>(t1 - t0).count();
				eng.spec_hold_cost_curve_.record_verify_ms(m, ms);
			}
		}
	}

	return 0;
}

} /* namespace cinder */
