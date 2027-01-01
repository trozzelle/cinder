/*
 * Cinder: fit/model_fit/fit_hardware_and_format.cpp
 *
 * Host hardware profile detection, budget helpers, partition queries, and
 * human/JSON plan formatters.
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "base/json.h"
#include "core/engine_config.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/encoder_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
#include <utility>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_host.h>
#endif
#include "core/calibration_types.h"
#include "core/engine_options.h"
#include <cstddef>

namespace cinder
{
namespace
{

const char *fit_gpu_display_name(GpuChoice g)
{
	switch (g) {
	case GpuChoice::Hip:
		return "R9700";
	case GpuChoice::Metal:
		return "Metal";
	case GpuChoice::Cuda:
		return "CUDA";
	case GpuChoice::Cpu:
		return "CPU";
	}
	return "Metal";
}

} /* namespace */

namespace fit_detail
{

std::string build_success_reason(AutoPolicy policy, bool explicit_mode, const ModelFootprint &fp,
                                 const FitPlan &p)
{
	std::ostringstream os;
	if (explicit_mode)
		os << "explicit";
	else
		os << auto_policy_name(policy);
	os << ": " << fmt_gib(fp.total_weight_bytes) << " weights, ctx " << p.resolved_context_len
	   << " -> " << fit_exec_mode_name(p.chosen_mode);
	auto dev_bytes_str = [&](GpuChoice g) -> std::string {
		if (g == GpuChoice::Hip)
			return fmt_gib(p.hip_bytes);
		if (g == GpuChoice::Metal)
			return fmt_gib(p.metal_bytes);
		return "host RAM";
	};
	if (p.chosen_mode == FitExecMode::SingleHip) {
		os << " (R9700 " << fmt_gib(p.hip_bytes) << " / " << fmt_gib(p.hip_budget_bytes)
		   << ")";
	} else if (p.chosen_mode == FitExecMode::SingleMetal) {
		os << " (Metal " << fmt_gib(p.metal_bytes) << " / " << fmt_gib(p.metal_budget_bytes)
		   << ")";
	} else if (p.chosen_mode == FitExecMode::ExpertSplit) {
		char pct[16];
		std::snprintf(pct, sizeof(pct), "%.0f%%", p.expert_ratio * 100.0f);
		os << " (" << fit_gpu_display_name(p.first_gpu) << " trunk "
		   << dev_bytes_str(p.first_gpu);
		if (p.first_gpu == GpuChoice::Metal)
			os << " / " << fmt_gib(p.metal_budget_bytes);
		else if (p.first_gpu == GpuChoice::Hip)
			os << " / " << fmt_gib(p.hip_budget_bytes);
		os << ", " << fit_gpu_display_name(p.second_gpu) << " " << pct << " experts "
		   << dev_bytes_str(p.second_gpu);
		if (p.second_gpu == GpuChoice::Metal)
			os << " / " << fmt_gib(p.metal_budget_bytes);
		else if (p.second_gpu == GpuChoice::Hip)
			os << " / " << fmt_gib(p.hip_budget_bytes);
		os << ")";
	} else if (p.chosen_mode == FitExecMode::LayerSplit) {
		os << " (" << fit_gpu_display_name(p.first_gpu) << " layers 0.."
		   << (p.split_layer > 0u ? p.split_layer - 1u : 0u) << " "
		   << dev_bytes_str(p.first_gpu) << ", " << fit_gpu_display_name(p.second_gpu)
		   << " layers " << p.split_layer << ".."
		   << (fp.n_layers > 0u ? fp.n_layers - 1u : 0u) << " "
		   << dev_bytes_str(p.second_gpu) << ")";
	} else if (p.chosen_mode == FitExecMode::PrefillDecode) {
		os << " (" << fit_gpu_display_name(p.first_gpu) << " prefill "
		   << dev_bytes_str(p.first_gpu) << ", " << fit_gpu_display_name(p.second_gpu)
		   << " decode " << dev_bytes_str(p.second_gpu);
		if (p.resolved_pd_min_prompt_tokens > 0u)
			os << ", pd_min=" << p.resolved_pd_min_prompt_tokens;
		os << ")";
	} else if (p.chosen_mode == FitExecMode::PrefillAccel) {
		os << " (" << fit_gpu_display_name(p.first_gpu) << " prefill 0.."
		   << (p.split_layer > 0u ? p.split_layer - 1u : 0u) << " "
		   << dev_bytes_str(p.first_gpu) << ", " << fit_gpu_display_name(p.second_gpu)
		   << " full " << dev_bytes_str(p.second_gpu);
		if (p.resolved_pd_min_prompt_tokens > 0u)
			os << ", pd_min=" << p.resolved_pd_min_prompt_tokens;
		os << ")";
	}
	if (p.moe_cache_enabled) {
		os << " [moe-cache=" << p.moe_cache_slots << "/" << fp.n_experts << " slots, "
		   << fmt_gib(p.moe_cache_vram_bytes)
		   << ", cold=" << moe_cold_tier_name(p.moe_cold_tier) << "]";
	}
	return os.str();
}

} /* namespace fit_detail */

bool parse_auto_policy(std::string_view s, AutoPolicy &out)
{
	return parse_auto_policy_name(s, out);
}

const char *auto_policy_name(AutoPolicy p)
{
	return auto_policy_name_str(p);
}

const char *fit_exec_mode_name(FitExecMode m)
{
	return exec_mode_name(m);
}

const char *fit_gpu_choice_name(GpuChoice g)
{
	switch (g) {
	case GpuChoice::Cpu:
		return "cpu";
	case GpuChoice::Metal:
		return "metal";
	case GpuChoice::Hip:
		return "hip";
	case GpuChoice::Cuda:
		return "cuda";
	}
	return "metal";
}

const char *fit_arch_name(ArchKind a)
{
	return arch_descriptor(a).canonical_name.data();
}

float fit_resolve_auto_hip_budget_gb(float requested_gb, uint64_t hip_total_vram_bytes)
{
	if (std::isfinite(requested_gb) && requested_gb > 0.0f)
		return requested_gb;
	if (hip_total_vram_bytes > 0u) {
		const double gib = static_cast<double>(hip_total_vram_bytes) /
		                   static_cast<double>(fit_detail::kGiB);
		return static_cast<float>(std::max(1.0, gib * fit_detail::kHipAutoBudgetShare));
	}
	return fit_detail::kHipFallbackBudgetGb;
}

uint64_t fit_resolve_metal_budget_bytes(float requested_gb, uint64_t recommended_ws_bytes)
{
	if (std::isfinite(requested_gb) && requested_gb > 0.0f) {
		const double raw = static_cast<double>(requested_gb) * 1e9;
		if (raw >= 0x1p64)
			return UINT64_MAX;
		return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
	}
	if (recommended_ws_bytes > 0u) {
		const double raw = static_cast<double>(recommended_ws_bytes) * 0.90;
		return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
	}
	return 0u;
}

uint64_t fit_resolve_hip_usable_bytes(float requested_gb, uint64_t hip_total_vram_bytes)
{
	const float bgb = fit_resolve_auto_hip_budget_gb(requested_gb, hip_total_vram_bytes);
	const double raw = static_cast<double>(std::max(1.0f, bgb)) * 1e9 * 0.90;
	if (raw >= 0x1p64)
		return UINT64_MAX;
	return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
}

GpuChoice fit_auto_prefill_chunk_device(FitExecMode mode, GpuChoice prefill_gpu)
{
	switch (mode) {
	case FitExecMode::SingleHip:
		return GpuChoice::Hip;
	case FitExecMode::SingleMetal:
		return GpuChoice::Metal;
	case FitExecMode::PrefillDecode:
	case FitExecMode::PrefillAccel:
		if (prefill_gpu == GpuChoice::Hip || prefill_gpu == GpuChoice::Metal)
			return prefill_gpu;
		return GpuChoice::Cpu;
	default:
		return GpuChoice::Cpu;
	}
}

uint32_t fit_auto_prefill_chunk_ceiling(GpuChoice prefill_dev, uint32_t n_experts,
                                        const CalibratedEngineOverrides &cal)
{
	const bool many_experts = n_experts >= 64u;
	switch (prefill_dev) {
	case GpuChoice::Hip:
		if (cal.hip_active) {
			const uint32_t c = many_experts ? cal.hip_prefill_chunk_moe
			                                : cal.hip_prefill_chunk_dense;
			if (c >= kDefaultPrefillChunk)
				return c;
		}
		return many_experts ? 2048u : 512u;
	case GpuChoice::Metal:
		if (cal.metal_active) {
			const uint32_t c = many_experts ? cal.metal_prefill_chunk_moe
			                                : cal.metal_prefill_chunk_dense;
			if (c >= kDefaultPrefillChunk)
				return c;
		}
		return many_experts ? 512u : kDefaultPrefillChunk;
	case GpuChoice::Cpu:
	case GpuChoice::Cuda:
		break;
	}
	return kDefaultPrefillChunk;
}

HardwareProfile detect_host_hardware_profile(bool hip_available, uint64_t hip_total_bytes,
                                             uint64_t hip_free_bytes, uint64_t hip_dart_bytes,
                                             uint64_t metal_ws_override)
{
	HardwareProfile hw;
	uint64_t memsize = 0u;
	size_t len = sizeof(memsize);
	if (::sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0)
		hw.host_ram_bytes = memsize;

	if (metal_ws_override > 0u) {
		hw.metal_working_set_bytes = metal_ws_override;
	} else {
		uint64_t wired_mb = 0u;
		size_t wlen = sizeof(wired_mb);
		if (::sysctlbyname("iogpu.wired_limit_mb", &wired_mb, &wlen, nullptr, 0) == 0 &&
		    wired_mb > 0u) {
			hw.metal_working_set_bytes = wired_mb * fit_detail::kMiB;
		} else if (hw.host_ram_bytes > 0u) {
			/* Matches macOS Apple Silicon default recommendedMaxWorkingSetSize heuristic. */
			const double frac =
				(hw.host_ram_bytes >= 36ull * fit_detail::kGiB) ? 0.75 : 0.66;
			hw.metal_working_set_bytes = static_cast<uint64_t>(
				static_cast<double>(hw.host_ram_bytes) * frac);
		}
	}

	hw.hip_available = hip_available;
	hw.hip_vram_total_bytes = hip_total_bytes;
	hw.hip_vram_free_bytes = hip_free_bytes;
	hw.hip_dart_pool_bytes = hip_dart_bytes;
	return hw;
}

bool probe_host_uma_stats(HostUmaStats &out)
{
	out = HostUmaStats{};
#if defined(__APPLE__)
	uint64_t memsize = 0u;
	size_t sz = sizeof(memsize);
	if (::sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0u) != 0 || memsize == 0u)
		return false;
	out.total_bytes = memsize;

	uint64_t wired_limit_mb = 0u;
	sz = sizeof(wired_limit_mb);
	if (::sysctlbyname("iogpu.wired_limit_mb", &wired_limit_mb, &sz, nullptr, 0u) == 0 &&
	    wired_limit_mb > 0u) {
		out.metal_wired_limit_bytes = wired_limit_mb * 1024ull * 1024ull;
	} else {
		out.metal_wired_limit_bytes = (memsize / 4u) * 3u;
	}
	if (out.metal_wired_limit_bytes > memsize)
		out.metal_wired_limit_bytes = memsize;

	vm_size_t page_size = 0u;
	mach_port_t host = ::mach_host_self();
	bool ok = false;
	if (host != MACH_PORT_NULL) {
		if (::host_page_size(host, &page_size) == KERN_SUCCESS && page_size > 0u) {
			vm_statistics64_data_t vm{};
			mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
			if (::host_statistics64(host, HOST_VM_INFO64,
			                        reinterpret_cast<host_info64_t>(&vm),
			                        &count) == KERN_SUCCESS) {
				const uint64_t ps = static_cast<uint64_t>(page_size);
				out.wired_bytes = static_cast<uint64_t>(vm.wire_count) * ps;
				out.active_bytes = static_cast<uint64_t>(vm.active_count) * ps;
				out.inactive_bytes = static_cast<uint64_t>(vm.inactive_count) * ps;
				out.compressed_bytes =
					static_cast<uint64_t>(vm.compressor_page_count) * ps;
				out.free_bytes = static_cast<uint64_t>(vm.free_count) * ps;
				out.used_bytes =
					out.wired_bytes + out.active_bytes + out.compressed_bytes;
				if (out.used_bytes > out.total_bytes)
					out.used_bytes = out.total_bytes;
				ok = true;
			}
		}
		::mach_port_deallocate(::mach_task_self(), host);
	}
	return ok;
#else
	(void)out;
	return false;
#endif
}

uint64_t fit_routed_expert_bytes_in_layers(const ModelFootprint &fp, uint32_t layer_start,
                                           uint32_t layer_end)
{
	return fit_detail::layer_routed_expert_bytes_range(fp, layer_start, layer_end);
}

uint64_t fit_replicated_latent_bytes_in_layers(const ModelFootprint &fp, uint32_t layer_start,
                                               uint32_t layer_end)
{
	if (fp.replicated_latent_bytes == 0u || layer_end <= layer_start || fp.n_layers == 0u)
		return 0u;
	if (layer_start == 0u && layer_end >= fp.n_layers)
		return fp.replicated_latent_bytes;
	if (fp.per_layer_replicated_latent_bytes.size() == fp.n_layers) {
		uint64_t sum = 0u;
		const uint32_t end = std::min(layer_end, fp.n_layers);
		for (uint32_t l = layer_start; l < end; ++l)
			sum += fp.per_layer_replicated_latent_bytes[l];
		return sum;
	}
	const uint32_t span = std::min(layer_end, fp.n_layers) - layer_start;
	return (fp.replicated_latent_bytes * static_cast<uint64_t>(span) + fp.n_layers - 1ull) /
	       fp.n_layers;
}

uint64_t fit_head_weight_bytes(const ModelFootprint &fp, bool has_embed)
{
	uint64_t bytes = fp.head_weight_bytes;
	if (!fp.has_output_weight && fp.has_state_cfg && fp.state_cfg.tied_embeddings && !has_embed)
		bytes += fp.token_embd_bytes;
	return bytes;
}

uint64_t fit_layer_weight_bytes(const ModelFootprint &fp, uint32_t layer_idx, GpuChoice gpu)
{
	if (layer_idx >= fp.per_layer_bytes.size())
		return 0u;
	return fit_detail::apply_signed_delta(
		fp.per_layer_bytes[layer_idx],
		fit_detail::mla_kvb_resident_delta(fp, layer_idx, layer_idx + 1u, gpu));
}

bool fit_request_needs_hip(const FitRequest &req)
{
	if (!req.mode_explicit)
		return req.policy != AutoPolicy::MetalOnly;
	switch (req.explicit_mode) {
	case FitExecMode::SingleCpu:
	case FitExecMode::SingleMetal:
	case FitExecMode::SingleCuda:
		return false;
	case FitExecMode::SingleHip:
		return true;
	default:
		/* Dual-GPU modes: every planner default pairs a GPU with the R9700. */
		return !req.has_first_gpu || req.first_gpu == GpuChoice::Hip ||
		       !req.has_second_gpu || req.second_gpu == GpuChoice::Hip;
	}
}

std::string format_fit_plan_json(const ModelFootprint &fp, const HardwareProfile &hw,
                                 const FitPlan &plan)
{
	JsonValue root = JsonValue::make_object();
	root["fits"] = plan.fits;
	root["mode"] = fit_exec_mode_name(plan.chosen_mode);
	root["first_gpu"] = fit_gpu_choice_name(plan.first_gpu);
	root["second_gpu"] = fit_gpu_choice_name(plan.second_gpu);
	root["split_layer"] = static_cast<int64_t>(plan.split_layer);
	root["expert_ratio"] = static_cast<double>(plan.expert_ratio);
	root["resolved_context_len"] = static_cast<int64_t>(plan.resolved_context_len);
	root["metal_bytes"] = static_cast<int64_t>(plan.metal_bytes);
	root["hip_bytes"] = static_cast<int64_t>(plan.hip_bytes);
	root["metal_budget_bytes"] = static_cast<int64_t>(plan.metal_budget_bytes);
	root["hip_budget_bytes"] = static_cast<int64_t>(plan.hip_budget_bytes);
	root["moe_cache_enabled"] = plan.moe_cache_enabled;
	root["moe_cache_slots"] = static_cast<int64_t>(plan.moe_cache_slots);
	root["moe_cache_vram_bytes"] = static_cast<int64_t>(plan.moe_cache_vram_bytes);
	root["moe_cold_tier"] = moe_cold_tier_name(plan.moe_cold_tier);
	root["resolved_pd_min_prompt_tokens"] =
		static_cast<int64_t>(plan.resolved_pd_min_prompt_tokens);
	root["reason"] = plan.reason;

	JsonValue model = JsonValue::make_object();
	model["arch"] = fit_arch_name(fp.arch);
	model["task"] = model_task_name(fp.task);
	model["bidirectional"] = fp.bidirectional;
	model["weight_format"] = fp.weight_format_label;
	model["is_moe"] = fp.is_moe;
	model["n_layers"] = static_cast<int64_t>(fp.n_layers);
	model["n_experts"] = static_cast<int64_t>(fp.n_experts);
	model["n_experts_used"] = static_cast<int64_t>(fp.n_experts_used);
	model["moe_layer_count"] = static_cast<int64_t>(fp.moe_layer_count);
	model["max_model_context"] = static_cast<int64_t>(fp.max_model_context);
	model["total_weight_bytes"] = static_cast<int64_t>(fp.total_weight_bytes);
	model["shared_trunk_bytes"] = static_cast<int64_t>(fp.shared_trunk_bytes);
	model["routed_expert_bytes"] = static_cast<int64_t>(fp.routed_expert_bytes);
	model["kv_bytes_per_token"] = static_cast<int64_t>(fp.kv_bytes_per_token);
	model["recurrent_state_per_slot"] = static_cast<int64_t>(fp.recurrent_state_per_slot);
	root["model"] = std::move(model);

	JsonValue hwo = JsonValue::make_object();
	hwo["host_ram_bytes"] = static_cast<int64_t>(hw.host_ram_bytes);
	hwo["metal_working_set_bytes"] = static_cast<int64_t>(hw.metal_working_set_bytes);
	hwo["hip_available"] = hw.hip_available;
	hwo["hip_vram_total_bytes"] = static_cast<int64_t>(hw.hip_vram_total_bytes);
	hwo["hip_vram_free_bytes"] = static_cast<int64_t>(hw.hip_vram_free_bytes);
	root["hardware"] = std::move(hwo);

	return json_stringify(root);
}

std::string format_fit_plan_text(const std::string &label, const ModelFootprint &fp,
                                 const HardwareProfile &hw, const FitPlan &plan)
{
	std::ostringstream os;
	os << "Model:     " << label << "\n"
	   << "Arch:      " << fit_arch_name(fp.arch) << " (" << fp.n_layers << " layers"
	   << (fp.is_moe ? (", MoE " + std::to_string(fp.n_experts) + " experts") : ", dense")
	   << ", max_ctx=" << fp.max_model_context << ")\n"
	   << "Format:    " << fp.weight_format_label << "\n"
	   << "Weights:   " << fit_detail::fmt_gib(fp.total_weight_bytes);
	if (fp.is_moe && fp.routed_expert_bytes > 0u) {
		os << " (trunk " << fit_detail::fmt_gib(fp.shared_trunk_bytes)
		   << ", routed experts " << fit_detail::fmt_gib(fp.routed_expert_bytes) << ")";
	}
	os << "\n"
	   << "Hardware:  Metal budget " << fit_detail::fmt_gib(plan.metal_budget_bytes)
	   << " | R9700 "
	   << (hw.hip_available ? ("online, budget " + fit_detail::fmt_gib(plan.hip_budget_bytes))
	                        : "offline")
	   << "\n"
	   << "Placement: " << (plan.fits ? "FITS" : "DOES NOT FIT");
	if (plan.fits) {
		os << " -> " << fit_exec_mode_name(plan.chosen_mode)
		   << " (ctx=" << plan.resolved_context_len
		   << ", Metal=" << fit_detail::fmt_gib(plan.metal_bytes)
		   << ", R9700=" << fit_detail::fmt_gib(plan.hip_bytes);
		if (plan.moe_cache_enabled) {
			os << ", moe_cache=" << plan.moe_cache_slots << "/" << fp.n_experts
			   << " slots [" << fit_detail::fmt_gib(plan.moe_cache_vram_bytes) << ", "
			   << moe_cold_tier_name(plan.moe_cold_tier) << "]";
		}
		os << ")";
	}
	os << "\n"
	   << "Reason:    " << plan.reason << "\n";
	return os.str();
}

} /* namespace cinder */
