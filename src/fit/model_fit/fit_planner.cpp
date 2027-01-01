/*
 * Cinder: fit/model_fit/fit_planner.cpp
 *
 * Top-level placement orchestration (plan_model_fit / plan_live_explicit_fit).
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "core/engine_config.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "fit/model_memory_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>

namespace cinder
{
namespace
{

FitPlan plan_model_fit_text(const ModelFootprint &fp, const HardwareProfile &hw,
                            const FitRequest &req, uint64_t audio_vlm_auto_bytes = 0u,
                            bool auto_reduced_kv_pool = false)
{
	const uint64_t metal_budget =
		fit_resolve_metal_budget_bytes(req.metal_vram_budget_gb, hw.metal_working_set_bytes);
	const uint64_t hip_budget =
		hw.hip_available ? fit_resolve_hip_usable_bytes(req.hip_vram_budget_gb,
	                                                        hw.hip_vram_total_bytes)
	                         : 0u;
	const uint64_t avail_metal = fit_detail::sat_sub(metal_budget, req.metal_locked_bytes);
	const uint64_t avail_hip = fit_detail::sat_sub(hip_budget, req.hip_locked_bytes);
	const uint64_t avail_hip_single = fit_detail::sat_sub(avail_hip, audio_vlm_auto_bytes);
	const uint64_t avail_metal_other = fit_detail::sat_sub(avail_metal, audio_vlm_auto_bytes);

	FitPlan plan;
	plan.metal_budget_bytes = metal_budget;
	plan.hip_budget_bytes = hip_budget;

	auto fail = [&](const std::string &msg) {
		plan.fits = false;
		plan.reason = msg;
		return plan;
	};

	const bool cache_ok = fit_detail::moe_cache_eligible(fp);
	const bool want_cached_first = cache_ok && fit_detail::moe_cache_explicit_request(req);

	if (req.mode_explicit) {
		if (req.explicit_mode == FitExecMode::SingleCpu) {
			plan.fits = true;
			plan.chosen_mode = FitExecMode::SingleCpu;
			plan.first_gpu = GpuChoice::Cpu;
			plan.resolved_context_len = req.requested_context_len > 0u
			                                    ? req.requested_context_len
			                                    : fit_detail::effective_auto_cap(fp);
			plan.reason = "explicit: single-cpu";
			return plan;
		}
		if (req.explicit_mode == FitExecMode::SingleMetal) {
			if (!want_cached_first &&
			    fit_detail::try_single_device(fp, hw, req, FitExecMode::SingleMetal,
			                                  avail_metal, metal_budget, hip_budget,
			                                  plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			if (cache_ok &&
			    fit_detail::try_single_device_cached(fp, hw, req,
			                                         FitExecMode::SingleMetal,
			                                         avail_metal, metal_budget,
			                                         hip_budget, plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			if (cache_ok) {
				return fail("explicit single-metal: " +
				            fit_detail::build_moe_cache_floor_diagnostic(
						    fp, req, avail_metal, 0u, false));
			}
			return fail("explicit single-metal: model (" +
			            fit_detail::fmt_gib(fp.total_weight_bytes) +
			            " weights + state) exceeds available Metal budget (" +
			            fit_detail::fmt_gib(avail_metal) + ")");
		}
		if (req.explicit_mode == FitExecMode::SingleHip) {
			if (!hw.hip_available)
				return fail("explicit single-hip: R9700 / macrdnad unavailable");
			if (!want_cached_first &&
			    fit_detail::try_single_device(fp, hw, req, FitExecMode::SingleHip,
			                                  avail_hip, metal_budget, hip_budget,
			                                  plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			if (cache_ok &&
			    fit_detail::try_single_device_cached(fp, hw, req,
			                                         FitExecMode::SingleHip,
			                                         avail_hip, metal_budget,
			                                         hip_budget, plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			if (cache_ok) {
				return fail("explicit single-hip: " +
				            fit_detail::build_moe_cache_floor_diagnostic(
						    fp, req, 0u, avail_hip, true));
			}
			return fail("explicit single-hip: model (" +
			            fit_detail::fmt_gib(fp.total_weight_bytes) +
			            " weights + state) exceeds available R9700 budget (" +
			            fit_detail::fmt_gib(avail_hip) + ")");
		}
		if (req.explicit_mode == FitExecMode::SingleCuda) {
			return fail(
				"explicit single-cuda: CUDA fit planning is unsupported on macOS");
		}
		if (fp.bidirectional || !arch_descriptor(fp.arch).supports_dual_gpu) {
			const char *kind = "bidirectional encoder models";
			if (fp.arch == ArchKind::Whisper)
				kind = "Whisper speech-to-text models";
			else if (fp.arch == ArchKind::Parakeet)
				kind = "Parakeet speech-to-text models";
			else if (fp.arch == ArchKind::Qwen3Tts)
				kind = "Qwen3-TTS text-to-speech models";
			else if (fp.arch == ArchKind::Kokoro)
				kind = "Kokoro-82M text-to-speech models";
			return fail(std::string("explicit ") +
			            fit_exec_mode_name(req.explicit_mode) + ": " + kind +
			            " support only single-cpu, single-metal, and single-hip");
		}
		auto dev_avail = [&](GpuChoice g) -> uint64_t {
			if (g == GpuChoice::Metal)
				return avail_metal;
			if (g == GpuChoice::Hip)
				return hw.hip_available ? avail_hip : 0u;
			if (g == GpuChoice::Cuda)
				return 0u;
			return hw.host_ram_bytes > 0u ? hw.host_ram_bytes
			                              : (256ull * fit_detail::kGiB);
		};
		auto same_device_fits = [&](const FitPlan &p) -> bool {
			if (p.metal_bytes > 0u && p.metal_bytes > avail_metal)
				return false;
			if (p.hip_bytes > 0u && p.hip_bytes > avail_hip)
				return false;
			return true;
		};
		if (req.explicit_mode == FitExecMode::ExpertSplit) {
			const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Metal;
			const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Hip;
			if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
				return fail("explicit expert-split: R9700 / macrdnad unavailable");
			if (!fp.is_moe || fp.routed_expert_bytes == 0u)
				return fail("explicit expert-split: model is not MoE");
			if (!want_cached_first &&
			    fit_detail::try_expert_split(fp, hw, req, dev_avail(fg), dev_avail(sg),
			                                 fg, sg, metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			if (cache_ok &&
			    fit_detail::try_expert_split_cached(fp, hw, req, dev_avail(fg),
			                                        dev_avail(sg), fg, sg,
			                                        metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			return fail(std::string("explicit expert-split: model does not fit ") +
			            fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		if (req.explicit_mode == FitExecMode::LayerSplit) {
			const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Hip;
			const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Metal;
			if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
				return fail("explicit layer-split: R9700 / macrdnad unavailable");
			if (!want_cached_first &&
			    fit_detail::try_layer_split(fp, hw, req, dev_avail(fg), dev_avail(sg),
			                                fg, sg, metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			if (cache_ok &&
			    fit_detail::try_layer_split_cached(fp, hw, req, dev_avail(fg),
			                                       dev_avail(sg), fg, sg,
			                                       metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			return fail(std::string("explicit layer-split: model does not fit ") +
			            fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		if (req.explicit_mode == FitExecMode::PrefillAccel) {
			const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Hip;
			const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Metal;
			if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
				return fail("explicit prefill-accel: R9700 / macrdnad unavailable");
			if (req.split_layer >= fp.n_layers)
				return fail(
					"explicit prefill-accel: split_layer must be < n_layers");
			bool decode_failed = false;
			if (fit_detail::try_prefill_accel(fp, hw, req, dev_avail(fg), dev_avail(sg),
			                                  fg, sg, metal_budget, hip_budget, plan,
			                                  &decode_failed, auto_reduced_kv_pool) &&
			    same_device_fits(plan)) {
				plan.reason = fit_detail::build_success_reason(req.policy, true, fp,
				                                               plan);
				return plan;
			}
			if (fg == sg && decode_failed) {
				const char *budget_lbl =
					(fg == GpuChoice::Hip)
						? "HIP VRAM"
						: ((fg == GpuChoice::Metal) ? "Metal working-set"
				                                            : "host RAM");
				return fail(std::string("prefill-accel: full decode model already "
				                        "exhausts the shared ") +
				            budget_lbl + " budget");
			}
			return fail(std::string("explicit prefill-accel: full model must fit ") +
			            fit_gpu_choice_name(sg) + " and >= 1 prefill layer must fit " +
			            fit_gpu_choice_name(fg));
		}
		/*
		 * PrefillDecode, and Speculative across two GPUs with an unsized drafter: require the full model on both
		 * GPUs (conservative upper bound).
		 */
		const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Hip;
		const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Metal;
		if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
			return fail(std::string("explicit ") +
			            fit_exec_mode_name(req.explicit_mode) +
			            ": R9700 / macrdnad unavailable");
		const auto mode_for = [](GpuChoice g) {
			return (g == GpuChoice::Hip)
			               ? FitExecMode::SingleHip
			               : (g == GpuChoice::Metal ? FitExecMode::SingleMetal
			                                        : FitExecMode::SingleCpu);
		};
		/* Same-GPU speculative: one target copy plus the drafter (nothing extra for an embedded MTP block). */
		if (req.explicit_mode == FitExecMode::Speculative && fg == sg) {
			FitPlan p;
			const bool ok_spec =
				(!want_cached_first &&
			         fit_detail::try_single_device(fp, hw, req, mode_for(fg),
			                                       dev_avail(fg), metal_budget,
			                                       hip_budget, p,
			                                       req.spec_draft_fixed_bytes,
			                                       req.spec_draft_kv_bytes_per_token)) ||
				(cache_ok &&
			         fit_detail::try_single_device_cached(
					 fp, hw, req, mode_for(fg), dev_avail(fg), metal_budget,
					 hip_budget, p, req.spec_draft_fixed_bytes,
					 req.spec_draft_kv_bytes_per_token));
			if (!ok_spec)
				return fail(std::string("explicit speculative: target + drafter do "
				                        "not fit ") +
				            fit_gpu_choice_name(fg));
			plan = p;
			plan.chosen_mode = req.explicit_mode;
			plan.first_gpu = fg;
			plan.second_gpu = sg;
			plan.reason = fit_detail::build_success_reason(req.policy, true, fp, plan);
			return plan;
		}
		/* Cross-GPU speculative: the target GPU holds the target alone, the draft GPU only the drafter. */
		if (req.explicit_mode == FitExecMode::Speculative && req.spec_draft_sized) {
			FitPlan p;
			const bool ok_target =
				(!want_cached_first &&
			         fit_detail::try_single_device(fp, hw, req, mode_for(fg),
			                                       dev_avail(fg), metal_budget,
			                                       hip_budget, p)) ||
				(cache_ok &&
			         fit_detail::try_single_device_cached(fp, hw, req, mode_for(fg),
			                                              dev_avail(fg), metal_budget,
			                                              hip_budget, p));
			if (!ok_target)
				return fail(
					std::string("explicit speculative: target does not fit ") +
					fit_gpu_choice_name(fg));
			uint32_t draft_ctx = 0u;
			uint64_t draft_bytes = 0u;
			if (!fit_detail::size_context_for_headroom(
				    fp, req.requested_context_len, 1u, dev_avail(sg),
				    req.spec_draft_fixed_bytes, fit_detail::PartitionStateTerms{},
				    draft_ctx, draft_bytes, req.spec_draft_kv_bytes_per_token, 0u,
				    req.spec_draft_kv_paged))
				return fail(
					std::string("explicit speculative: drafter does not fit ") +
					fit_gpu_choice_name(sg));
			if (draft_ctx < p.resolved_context_len) {
				/* Auto context bounded by the draft GPU: size the target at the shared length. */
				FitRequest shared = req;
				shared.requested_context_len = draft_ctx;
				const bool ok_shared =
					p.moe_cache_enabled
						? fit_detail::try_single_device_cached(
							  fp, hw, shared, mode_for(fg),
							  dev_avail(fg), metal_budget, hip_budget,
							  p)
						: fit_detail::try_single_device(
							  fp, hw, shared, mode_for(fg),
							  dev_avail(fg), metal_budget, hip_budget,
							  p);
				if (!ok_shared)
					return fail(std::string("explicit speculative: target does "
					                        "not fit ") +
					            fit_gpu_choice_name(fg));
			} else if (p.resolved_context_len < draft_ctx) {
				const uint64_t draft_rows =
					req.spec_draft_kv_paged
						? fit_physical_kv_token_rows(p.resolved_context_len,
				                                             1u, 0u)
						: static_cast<uint64_t>(p.resolved_context_len);
				draft_bytes = req.spec_draft_fixed_bytes +
				              draft_rows * req.spec_draft_kv_bytes_per_token;
			}
			plan = p;
			plan.chosen_mode = req.explicit_mode;
			plan.first_gpu = fg;
			plan.second_gpu = sg;
			if (sg == GpuChoice::Hip)
				plan.hip_bytes += draft_bytes;
			else if (sg == GpuChoice::Metal)
				plan.metal_bytes += draft_bytes;
			plan.reason = fit_detail::build_success_reason(req.policy, true, fp, plan);
			return plan;
		}
		FitPlan p1, p2;
		const FitExecMode m1 = mode_for(fg);
		const FitExecMode m2 = mode_for(sg);
		FitRequest req_first = req;
		if (req.explicit_mode == FitExecMode::PrefillDecode)
			req_first.max_batch_size = 1u;
		if (fit_detail::try_single_device(fp, hw, req_first, m1, dev_avail(fg),
		                                  metal_budget, hip_budget, p1) &&
		    fit_detail::try_single_device(fp, hw, req, m2, dev_avail(sg), metal_budget,
		                                  hip_budget, p2)) {
			plan = FitPlan{};
			plan.fits = true;
			plan.chosen_mode = req.explicit_mode;
			plan.first_gpu = fg;
			plan.second_gpu = sg;
			plan.resolved_context_len =
				std::min(p1.resolved_context_len, p2.resolved_context_len);
			plan.hip_bytes = p1.hip_bytes + p2.hip_bytes;
			plan.metal_bytes = p1.metal_bytes + p2.metal_bytes;
			plan.metal_budget_bytes = metal_budget;
			if (!same_device_fits(plan)) {
				return fail(std::string("explicit ") +
				            fit_exec_mode_name(req.explicit_mode) +
				            ": combined footprint exceeds available " +
				            fit_gpu_choice_name(fg) + " budget");
			}
			plan.hip_budget_bytes = hip_budget;
			plan.reason = fit_detail::build_success_reason(req.policy, true, fp, plan);
			return plan;
		}
		return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
		            ": full model does not fit both " + fit_gpu_choice_name(fg) + " and " +
		            fit_gpu_choice_name(sg));
	}

	auto try_dual = [&]() -> bool {
		if (!hw.hip_available || fp.bidirectional ||
		    !arch_descriptor(fp.arch).supports_dual_gpu)
			return false;

		if (fp.is_moe && fp.routed_expert_bytes > 0u &&
		    fit_detail::try_expert_split(fp, hw, req, avail_metal_other, avail_hip,
		                                 GpuChoice::Metal, GpuChoice::Hip, metal_budget,
		                                 hip_budget, plan))
			return true;
		return fit_detail::try_layer_split(fp, hw, req, avail_hip, avail_metal_other,
		                                   GpuChoice::Hip, GpuChoice::Metal, metal_budget,
		                                   hip_budget, plan);
	};
	bool ok = false;
	if (!want_cached_first) {
		if (req.policy == AutoPolicy::PrefillFirst ||
		    (req.allow_auto_disagg && req.policy != AutoPolicy::MetalOnly)) {
			ok = fit_detail::try_auto_disagg(fp, hw, req, avail_metal_other, avail_hip,
			                                 avail_hip_single, metal_budget, hip_budget,
			                                 plan);
		}
		if (!ok) {
			switch (req.policy) {
			case AutoPolicy::MetalOnly:
				ok = fit_detail::try_single_device(fp, hw, req,
				                                   FitExecMode::SingleMetal,
				                                   avail_metal_other, metal_budget,
				                                   hip_budget, plan);
				break;
			case AutoPolicy::PrefillFirst:
			case AutoPolicy::HipFirst:
				if (hw.hip_available)
					ok = fit_detail::try_single_device(
						fp, hw, req, FitExecMode::SingleHip,
						avail_hip_single, metal_budget, hip_budget, plan);
				/*
				 * When another pinned model already occupies R9700 (hip_locked_bytes > 0), prefer a clean
				 * SingleMetal placement if the model fits Metal wholly rather than splitting a few layers
				 * onto the leftover R9700 sliver over TB5.
				 */
				if (!ok && req.hip_locked_bytes > 0u)
					ok = fit_detail::try_single_device(
						fp, hw, req, FitExecMode::SingleMetal,
						avail_metal_other, metal_budget, hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_dual();
				if (!ok)
					ok = fit_detail::try_single_device(
						fp, hw, req, FitExecMode::SingleMetal,
						avail_metal_other, metal_budget, hip_budget, plan);
				break;
			case AutoPolicy::MetalFirst:
				ok = fit_detail::try_single_device(fp, hw, req,
				                                   FitExecMode::SingleMetal,
				                                   avail_metal_other, metal_budget,
				                                   hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = fit_detail::try_single_device(
						fp, hw, req, FitExecMode::SingleHip,
						avail_hip_single, metal_budget, hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_dual();
				break;
			case AutoPolicy::UnifiedFirst:
				if (hw.hip_available &&
				    fp.total_weight_bytes >= fit_detail::kUnifiedFirstMinWeights)
					ok = try_dual();
				if (!ok && hw.hip_available)
					ok = fit_detail::try_single_device(
						fp, hw, req, FitExecMode::SingleHip,
						avail_hip_single, metal_budget, hip_budget, plan);
				if (!ok)
					ok = fit_detail::try_single_device(
						fp, hw, req, FitExecMode::SingleMetal,
						avail_metal_other, metal_budget, hip_budget, plan);
				break;
			}
		}
	}

	if (!ok && cache_ok) {
		auto try_dual_cached = [&]() -> bool {
			if (!hw.hip_available)
				return false;
			if (fit_detail::try_expert_split_cached(
				    fp, hw, req, avail_metal_other, avail_hip, GpuChoice::Metal,
				    GpuChoice::Hip, metal_budget, hip_budget, plan))
				return true;
			return fit_detail::try_layer_split_cached(
				fp, hw, req, avail_hip, avail_metal_other, GpuChoice::Hip,
				GpuChoice::Metal, metal_budget, hip_budget, plan);
		};
		switch (req.policy) {
		case AutoPolicy::MetalOnly:
			ok = fit_detail::try_single_device_cached(fp, hw, req,
			                                          FitExecMode::SingleMetal,
			                                          avail_metal_other, metal_budget,
			                                          hip_budget, plan);
			break;
		case AutoPolicy::PrefillFirst:
		case AutoPolicy::HipFirst:
			if (hw.hip_available)
				ok = fit_detail::try_single_device_cached(
					fp, hw, req, FitExecMode::SingleHip, avail_hip_single,
					metal_budget, hip_budget, plan);
			if (!ok && req.hip_locked_bytes > 0u)
				ok = fit_detail::try_single_device_cached(
					fp, hw, req, FitExecMode::SingleMetal, avail_metal_other,
					metal_budget, hip_budget, plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			if (!ok)
				ok = fit_detail::try_single_device_cached(
					fp, hw, req, FitExecMode::SingleMetal, avail_metal_other,
					metal_budget, hip_budget, plan);
			break;
		case AutoPolicy::MetalFirst:
			ok = fit_detail::try_single_device_cached(fp, hw, req,
			                                          FitExecMode::SingleMetal,
			                                          avail_metal_other, metal_budget,
			                                          hip_budget, plan);
			if (!ok && hw.hip_available)
				ok = fit_detail::try_single_device_cached(
					fp, hw, req, FitExecMode::SingleHip, avail_hip_single,
					metal_budget, hip_budget, plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			break;
		case AutoPolicy::UnifiedFirst:
			if (hw.hip_available &&
			    fp.total_weight_bytes >= fit_detail::kUnifiedFirstMinWeights)
				ok = try_dual_cached();
			if (!ok && hw.hip_available)
				ok = fit_detail::try_single_device_cached(
					fp, hw, req, FitExecMode::SingleHip, avail_hip_single,
					metal_budget, hip_budget, plan);
			if (!ok)
				ok = fit_detail::try_single_device_cached(
					fp, hw, req, FitExecMode::SingleMetal, avail_metal_other,
					metal_budget, hip_budget, plan);
			break;
		}
	}

	if (ok) {
		plan.reason = fit_detail::build_success_reason(req.policy, false, fp, plan);
		if (!hw.hip_available && req.policy != AutoPolicy::MetalOnly &&
		    plan.chosen_mode == FitExecMode::SingleMetal) {
			plan.reason += " [macrdnad offline]";
		}
		return plan;
	}

	if (cache_ok) {
		return fail(std::string(auto_policy_name(req.policy)) + ": " +
		            fit_detail::build_moe_cache_floor_diagnostic(fp, req, avail_metal,
		                                                         avail_hip,
		                                                         hw.hip_available));
	}

	const uint32_t req_ctx =
		req.requested_context_len > 0u ? req.requested_context_len : fit_detail::kMinAutoContext;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t est_need =
		fit_detail::compute_exact_partition_bytes(
			fp, req, 0u, fp.n_layers, req_ctx, slots, fp.total_weight_bytes,
			/*experts_only=*/false, /*has_head=*/true) +
		audio_vlm_auto_bytes;
	std::ostringstream msg;
	msg << auto_policy_name(req.policy) << ": model needs ~" << fit_detail::fmt_gib(est_need)
	    << " (" << fit_detail::fmt_gib(fp.total_weight_bytes) << " weights";
	if (audio_vlm_auto_bytes > 0u)
		msg << " + " << fit_detail::fmt_gib(audio_vlm_auto_bytes) << " audio-VLM";
	msg << "), exceeding available Metal (" << fit_detail::fmt_gib(avail_metal) << ")";
	if (hw.hip_available && req.policy != AutoPolicy::MetalOnly)
		msg << " and R9700 (" << fit_detail::fmt_gib(avail_hip) << ")";
	return fail(msg.str());
}

FitPlan plan_model_fit_with_pool_mode(const ModelFootprint &fp, const HardwareProfile &hw,
                                      const FitRequest &req, bool auto_reduced_kv_pool)
{
	if (!fp.has_vision && !fp.has_audio_vlm)
		return plan_model_fit_text(fp, hw, req, 0u, auto_reduced_kv_pool);

	FitRequest r = req;
	uint64_t audio_vlm_auto_bytes = 0u;
	const ExecMode ref_mode = req.mode_explicit ? req.explicit_mode : FitExecMode::SingleMetal;

	if (fp.has_vision) {
		const VisionGpuChoice vt = resolve_vision_gpu(ref_mode, req.vision_gpu);
		if (vt == VisionGpuChoice::Hip)
			r.hip_locked_bytes += fp.vision_bytes;
		else if (vt == VisionGpuChoice::Metal)
			r.metal_locked_bytes += fp.vision_bytes;
	}
	if (fp.has_audio_vlm) {
		if (!req.mode_explicit && req.vision_gpu == VisionGpuChoice::Auto) {
			/* Auto audio-VLM routes to Hip only if SingleHip is chosen, else Metal. */
			audio_vlm_auto_bytes = fp.audio_vlm_bytes;
		} else {
			const VisionGpuChoice at = resolve_audio_vlm_gpu(ref_mode, req.vision_gpu);
			if (at == VisionGpuChoice::Hip)
				r.hip_locked_bytes += fp.audio_vlm_bytes;
			else if (at == VisionGpuChoice::Metal)
				r.metal_locked_bytes += fp.audio_vlm_bytes;
		}
	}

	FitPlan plan = plan_model_fit_text(fp, hw, r, audio_vlm_auto_bytes, auto_reduced_kv_pool);
	if (plan.fits) {
		if (fp.has_vision) {
			const VisionGpuChoice vt =
				resolve_vision_gpu(plan.chosen_mode, req.vision_gpu);
			if (vt == VisionGpuChoice::Hip)
				plan.hip_bytes += fp.vision_bytes;
			else if (vt == VisionGpuChoice::Metal)
				plan.metal_bytes += fp.vision_bytes;
		}
		if (fp.has_audio_vlm) {
			const VisionGpuChoice at =
				resolve_audio_vlm_gpu(plan.chosen_mode, req.vision_gpu);
			if (at == VisionGpuChoice::Hip)
				plan.hip_bytes += fp.audio_vlm_bytes;
			else if (at == VisionGpuChoice::Metal)
				plan.metal_bytes += fp.audio_vlm_bytes;
		}
	}
	return plan;
}

} /* namespace */

FitPlan plan_model_fit(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req)
{
	return plan_model_fit_with_pool_mode(fp, hw, req, /*auto_reduced_kv_pool=*/false);
}

FitPlan plan_live_explicit_fit(const ModelFootprint &fp, const HardwareProfile &hw,
                               const FitRequest &req, uint32_t *out_kv_pool_tokens)
{
	if (out_kv_pool_tokens)
		*out_kv_pool_tokens = req.kv_pool_tokens;
	FitPlan plan = plan_model_fit(fp, hw, req);
	if (plan.fits || !req.mode_explicit || req.kv_pool_tokens > 0u || req.max_batch_size <= 1u)
		return plan;
	if (req.explicit_mode != FitExecMode::LayerSplit &&
	    req.explicit_mode != FitExecMode::ExpertSplit &&
	    req.explicit_mode != FitExecMode::PrefillAccel)
		return plan;

	const uint32_t cap_ctx = fit_detail::effective_auto_cap(fp);
	const uint32_t eff_ctx = (req.requested_context_len > 0u)
	                                 ? ((fp.max_model_context > 0u &&
	                                     req.requested_context_len > fp.max_model_context)
	                                            ? fp.max_model_context
	                                            : req.requested_context_len)
	                                 : std::min(fit_detail::kMinAutoContext, cap_ctx);
	const uint64_t full_tokens =
		static_cast<uint64_t>(req.max_batch_size) * static_cast<uint64_t>(eff_ctx);
	const uint64_t floor_tokens =
		std::max<uint64_t>(eff_ctx, static_cast<uint64_t>(req.max_batch_size) * 256ull);
	const uint64_t aligned_floor =
		((floor_tokens + kKvBlockSize - 1ull) / kKvBlockSize) * kKvBlockSize;
	if (aligned_floor >= full_tokens || aligned_floor > UINT32_MAX)
		return plan;

	FitRequest reduced = req;
	reduced.kv_pool_tokens = static_cast<uint32_t>(aligned_floor);
	if (req.requested_context_len == 0u)
		reduced.requested_context_len = eff_ctx;
	FitPlan best_plan =
		plan_model_fit_with_pool_mode(fp, hw, reduced, /*auto_reduced_kv_pool=*/true);
	if (!best_plan.fits)
		return plan;

	if (req.explicit_mode == FitExecMode::LayerSplit ||
	    req.explicit_mode == FitExecMode::PrefillAccel) {
		if (reduced.split_layer == 0u && best_plan.split_layer > 0u)
			reduced.split_layer = best_plan.split_layer;
	} else if (req.explicit_mode == FitExecMode::ExpertSplit) {
		if (!(std::isfinite(reduced.expert_ratio) && reduced.expert_ratio > 0.0f) &&
		    best_plan.expert_ratio > 0.0f)
			reduced.expert_ratio = best_plan.expert_ratio;
	}

	uint32_t best_tokens = static_cast<uint32_t>(aligned_floor);
	uint64_t lo_blk = aligned_floor / kKvBlockSize;
	uint64_t hi_blk = (full_tokens - 1ull) / kKvBlockSize;
	while (lo_blk < hi_blk) {
		const uint64_t mid_blk = lo_blk + (hi_blk - lo_blk + 1ull) / 2ull;
		const uint64_t mid_toks = mid_blk * kKvBlockSize;
		if (mid_toks > UINT32_MAX) {
			hi_blk = mid_blk - 1ull;
			continue;
		}
		FitRequest probe = reduced;
		probe.kv_pool_tokens = static_cast<uint32_t>(mid_toks);
		const FitPlan p =
			plan_model_fit_with_pool_mode(fp, hw, probe, /*auto_reduced_kv_pool=*/true);
		if (p.fits) {
			best_plan = p;
			best_tokens = static_cast<uint32_t>(mid_toks);
			lo_blk = mid_blk;
		} else {
			hi_blk = mid_blk - 1ull;
		}
	}
	if (out_kv_pool_tokens)
		*out_kv_pool_tokens = best_tokens;
	return best_plan;
}

} /* namespace cinder */
