/*
 * Cinder Unit Tests: tests/test_model_fit.cpp
 *
 * Offline zero-GPU tests for engine/model_fit.{h,cpp}:
 *  - AutoPolicy parsing & selection order (hip-first, metal-first, unified-first, metal-only)
 *  - Dense vs MoE placement (single-hip, expert-split, layer-split, single-metal)
 *  - Pinned-memory spillover and explicit shortfall diagnostics
 *  - Auto context sizing and block alignment
 *  - JSON/text formatting
 */
#include "json.h"
#include "cli/cinder_daemon_check.h"
#include "cli_options.h"
#include "model_fit.h"

#include <cassert>
#include <cstdio>
#include <string>

namespace {

using namespace cinder;

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kMiB = 1024ull * 1024ull;

HardwareProfile make_mac64_r9700(bool hip_online = true)
{
	HardwareProfile hw;
	hw.host_ram_bytes          = 64ull * kGiB;
	hw.metal_working_set_bytes = 48ull * kGiB; /* 90% budget = ~43.2 GiB */
	hw.hip_available           = hip_online;
	hw.hip_vram_total_bytes    = hip_online ? (32ull * kGiB) : 0u; /* usable ~25.2 GB */
	hw.hip_vram_free_bytes     = hip_online ? (31ull * kGiB) : 0u;
	hw.hip_dart_pool_bytes     = hip_online ? (2047ull * kMiB) : 0u;
	return hw;
}

ModelFootprint make_dense(uint64_t weight_gib, uint32_t layers = 32u, uint32_t max_ctx = 65536u)
{
	ModelFootprint fp;
	fp.arch                     = ArchKind::Qwen3;
	fp.weight_format_label      = "mlx_affine";
	fp.is_moe                   = false;
	fp.n_layers                 = layers;
	fp.max_model_context        = max_ctx;
	fp.total_weight_bytes       = weight_gib * kGiB;
	fp.shared_trunk_bytes       = fp.total_weight_bytes;
	fp.routed_expert_bytes      = 0u;
	fp.per_layer_bytes.assign(layers, (weight_gib * kGiB * 9u / 10u) / layers);
	fp.kv_bytes_per_token       = 128ull * 1024ull; /* 128 KiB/token across layers */
	fp.recurrent_state_per_slot = 0u;
	fp.runtime_overhead_bytes   = 512ull * kMiB;
	return fp;
}

ModelFootprint make_moe(uint64_t trunk_gib, uint64_t exp_gib, uint32_t layers = 48u, uint32_t experts = 128u)
{
	ModelFootprint fp;
	fp.arch                     = ArchKind::Qwen35Moe;
	fp.weight_format_label      = "ggml";
	fp.is_moe                   = true;
	fp.n_layers                 = layers;
	fp.n_experts                = experts;
	fp.max_model_context        = 131072u;
	fp.shared_trunk_bytes       = trunk_gib * kGiB;
	fp.routed_expert_bytes      = exp_gib * kGiB;
	fp.total_weight_bytes       = fp.shared_trunk_bytes + fp.routed_expert_bytes;
	fp.per_layer_bytes.assign(layers, (fp.total_weight_bytes * 95u / 100u) / layers);
	fp.kv_bytes_per_token       = 48ull * 1024ull;
	fp.recurrent_state_per_slot = 64ull * kMiB;
	fp.runtime_overhead_bytes   = 512ull * kMiB;
	return fp;
}

void test_policy_parse()
{
	AutoPolicy p = AutoPolicy::MetalOnly;
	assert(parse_auto_policy("hip-first", p) && p == AutoPolicy::HipFirst);
	assert(parse_auto_policy("egpu-first", p) && p == AutoPolicy::HipFirst);
	assert(parse_auto_policy("metal-first", p) && p == AutoPolicy::MetalFirst);
	assert(parse_auto_policy("unified-first", p) && p == AutoPolicy::UnifiedFirst);
	assert(parse_auto_policy("metal-only", p) && p == AutoPolicy::MetalOnly);
	assert(!parse_auto_policy("invalid", p));
	assert(std::string(auto_policy_name(AutoPolicy::HipFirst)) == "hip-first");
	assert(std::string(auto_policy_name(AutoPolicy::MetalFirst)) == "metal-first");
	assert(std::string(auto_policy_name(AutoPolicy::UnifiedFirst)) == "unified-first");
	assert(std::string(auto_policy_name(AutoPolicy::MetalOnly)) == "metal-only");
}

void test_hip_first_selection()
{
	const HardwareProfile hw = make_mac64_r9700(true);

	/* 16 GiB dense fits inside 32 GiB R9700 -> SingleHip */
	FitRequest req;
	req.policy = AutoPolicy::HipFirst;
	req.max_batch_size = 4u;
	const FitPlan p1 = plan_model_fit(make_dense(16u), hw, req);
	assert(p1.fits);
	assert(p1.chosen_mode == FitExecMode::SingleHip);
	assert(p1.metal_bytes == 0u);
	assert(p1.hip_bytes > 16ull * kGiB);
	assert(p1.resolved_context_len >= 2048u && p1.resolved_context_len <= 32768u);
	assert((p1.resolved_context_len % kKvBlockSize) == 0u);

	/* 40 GiB MoE (6 GiB trunk + 34 GiB experts) -> ExpertSplit */
	const FitPlan p2 = plan_model_fit(make_moe(6u, 34u), hw, req);
	assert(p2.fits);
	assert(p2.chosen_mode == FitExecMode::ExpertSplit);
	assert(p2.first_gpu == FitGpuChoice::Metal);
	assert(p2.second_gpu == FitGpuChoice::Hip);
	assert(p2.expert_ratio > 0.5f && p2.expert_ratio <= 1.0f);
	assert(p2.metal_bytes > 0u && p2.hip_bytes > 0u);

	/* 40 GiB dense -> LayerSplit */
	const FitPlan p3 = plan_model_fit(make_dense(40u, 48u), hw, req);
	assert(p3.fits);
	assert(p3.chosen_mode == FitExecMode::LayerSplit);
	assert(p3.split_layer > 0u && p3.split_layer < 48u);
	assert(p3.hip_bytes > 0u && p3.metal_bytes > 0u);

	/* macrdnad offline -> SingleMetal with transparent note */
	const FitPlan p4 = plan_model_fit(make_dense(16u), make_mac64_r9700(false), req);
	assert(p4.fits);
	assert(p4.chosen_mode == FitExecMode::SingleMetal);
	assert(p4.hip_bytes == 0u);
	assert(p4.reason.find("macrdnad offline") != std::string::npos);
}

void test_metal_first_and_unified_first_and_metal_only()
{
	const HardwareProfile hw = make_mac64_r9700(true);

	/* MetalFirst keeps 16 GiB model on Metal */
	FitRequest mf;
	mf.policy = AutoPolicy::MetalFirst;
	const FitPlan pm1 = plan_model_fit(make_dense(16u), hw, mf);
	assert(pm1.fits && pm1.chosen_mode == FitExecMode::SingleMetal);

	/* MetalFirst spills to R9700 when pinned Metal models leave too little room */
	mf.metal_locked_bytes = 35ull * kGiB;
	const FitPlan pm2 = plan_model_fit(make_dense(16u), hw, mf);
	assert(pm2.fits && pm2.chosen_mode == FitExecMode::SingleHip);

	/* UnifiedFirst splits a 20 GiB MoE even though it would fit R9700 alone */
	FitRequest uf;
	uf.policy = AutoPolicy::UnifiedFirst;
	const FitPlan pu1 = plan_model_fit(make_moe(4u, 16u), hw, uf);
	assert(pu1.fits && pu1.chosen_mode == FitExecMode::ExpertSplit);

	/* UnifiedFirst keeps tiny 4 GiB model on SingleHip (< 8 GiB threshold) */
	const FitPlan pu2 = plan_model_fit(make_dense(4u), hw, uf);
	assert(pu2.fits && pu2.chosen_mode == FitExecMode::SingleHip);

	/* MetalOnly ignores R9700 and refuses a 50 GiB model on a 64 GiB Mac */
	FitRequest mo;
	mo.policy = AutoPolicy::MetalOnly;
	const FitPlan po1 = plan_model_fit(make_dense(50u), hw, mo);
	assert(!po1.fits);
	assert(!po1.reason.empty());
}

void test_pinned_spillover_and_explicit_shortfall()
{
	const HardwareProfile hw = make_mac64_r9700(true);

	/* Pinned 20 GiB model on HIP forces a second 12 GiB HipFirst model onto Metal */
	FitRequest req;
	req.policy           = AutoPolicy::HipFirst;
	req.hip_locked_bytes = 20ull * kGiB;
	const FitPlan p = plan_model_fit(make_dense(12u), hw, req);
	assert(p.fits);
	assert(p.chosen_mode == FitExecMode::SingleMetal);

	/* Explicit SingleHip with 20 GiB locked refuses 12 GiB cleanly */
	req.mode_explicit = true;
	req.explicit_mode = FitExecMode::SingleHip;
	const FitPlan p_fail = plan_model_fit(make_dense(12u), hw, req);
	assert(!p_fail.fits);
	assert(p_fail.reason.find("exceeds available R9700 budget") != std::string::npos);

	/* Explicit context too large for single GPU fails fast */
	FitRequest ctx_req;
	ctx_req.mode_explicit         = true;
	ctx_req.explicit_mode         = FitExecMode::SingleHip;
	ctx_req.requested_context_len = 65536u;
	ctx_req.max_batch_size        = 4u;
	const FitPlan p_ctx = plan_model_fit(make_dense(20u), hw, ctx_req);
	assert(!p_ctx.fits);
}

void test_json_and_text_formatting()
{
	const HardwareProfile hw = make_mac64_r9700(true);
	const ModelFootprint  fp = make_moe(5u, 15u);
	FitRequest req;
	req.policy = AutoPolicy::HipFirst;
	const FitPlan plan = plan_model_fit(fp, hw, req);
	assert(plan.fits);

	const std::string jtxt = format_fit_plan_json(fp, hw, plan);
	JsonValue j;
	std::string perr;
	assert(json_parse(jtxt, j, &perr) == 0 && j.is_object());
	assert(j.find("fits") && j.find("fits")->as_bool(false));
	assert(j.find("mode") && j.find("mode")->is_string());
	assert(j.find("reason") && j.find("reason")->is_string());
	assert(j.find("model") && j.find("model")->is_object());
	assert(j.find("hardware") && j.find("hardware")->is_object());

	const std::string ttxt = format_fit_plan_text("test/model", fp, hw, plan);
	assert(ttxt.find("Model:") != std::string::npos);
	assert(ttxt.find("FITS") != std::string::npos);
}

void test_cli_auto_mode_and_daemon_check()
{
	EngineOptions opts;
	cli::EngineCliState st;
	char a0[] = "cinder-serve";
	char a1[] = "--mode";
	char a2[] = "auto";
	char a3[] = "--auto-policy";
	char a4[] = "metal-first";
	char a5[] = "--context-len";
	char a6[] = "auto";
	char *argv[] = {a0, a1, a2, a3, a4, a5, a6};
	for (int i = 1; i < 7; ++i) {
		int r = cli::try_parse_engine_flag(7, argv, i, opts, st);
		assert(r == 1);
	}
	assert(opts.auto_mode);
	assert(opts.auto_policy == AutoPolicy::MetalFirst);
	assert(opts.context_len == 0u);

	/* --mode auto must not require macrdnad to be online */
	assert(!cli::engine_args_require_hip({"--model", "x.gguf", "--mode", "auto"}));
	assert(cli::engine_args_require_hip({"--model", "x.gguf", "--mode", "single-hip"}));
	assert(!cli::engine_args_require_hip({"--model", "x.gguf", "--mode", "single-metal"}));
}

void test_round1_regressions()
{
	/* 1. --mode prefill-decode --mode auto must reset stale mode. */
	{
		EngineOptions opts;
		cli::EngineCliState st;
		char a0[] = "cinder-serve", a1[] = "--mode", a2[] = "prefill-decode", a3[] = "--mode", a4[] = "auto";
		char *argv[] = {a0, a1, a2, a3, a4};
		for (int i = 1; i < 5; ++i)
			assert(cli::try_parse_engine_flag(5, argv, i, opts, st) == 1);
		assert(opts.auto_mode && opts.mode != ExecMode::PrefillDecode);
	}

	/* 2. Huge hip_vram_budget_gb must saturate cleanly without float->u64 UB. */
	assert(fit_resolve_hip_usable_bytes(1e20f, 32ull * kGiB) == UINT64_MAX);

	/* 3. Expert-split: n_experts < 2 refused; n_experts >= 2 capped at n_experts - 1; 0-expert refused. */
	{
		const HardwareProfile hw = make_mac64_r9700(true);
		ModelFootprint fp1 = make_moe(10u, 30u);
		fp1.n_experts = 1u;
		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::ExpertSplit;
		assert(!plan_model_fit(fp1, hw, req).fits);

		ModelFootprint fp4 = make_moe(4u, 20u);
		fp4.n_experts = 4u;
		FitPlan p4 = plan_model_fit(fp4, hw, req);
		assert(p4.fits && p4.chosen_mode == FitExecMode::ExpertSplit);
		assert(p4.expert_ratio <= 0.7501f);

		/* Small HIP room (< 1 expert of 4): must NOT clamp up to 1 expert and exceed HIP budget. */
		ModelFootprint fp4_big = make_moe(4u, 80u);
		fp4_big.n_experts = 4u;
		FitRequest req_tight = req;
		req_tight.hip_vram_budget_gb = 10.0f; /* usable ~9 GB < 20 GiB/expert */
		assert(!plan_model_fit(fp4_big, hw, req_tight).fits);
	}

	/* 4. Explicit LayerSplit Metal+Cpu succeeds with HIP offline and honors split_layer. */
	{
		const HardwareProfile hw = make_mac64_r9700(false);
		const ModelFootprint fp = make_dense(32u);
		FitRequest req;
		req.mode_explicit  = true;
		req.explicit_mode  = FitExecMode::LayerSplit;
		req.has_first_gpu  = true;
		req.first_gpu      = FitGpuChoice::Metal;
		req.has_second_gpu = true;
		req.second_gpu     = FitGpuChoice::Cpu;
		req.split_layer    = 12u;
		const FitPlan plan = plan_model_fit(fp, hw, req);
		assert(plan.fits);
		assert(plan.chosen_mode == FitExecMode::LayerSplit);
		assert(plan.first_gpu == FitGpuChoice::Metal && plan.second_gpu == FitGpuChoice::Cpu);
		assert(plan.split_layer == 12u);
		assert(plan.hip_bytes == 0u && plan.metal_bytes > 0u);
		assert(plan.reason.find("Metal layers 0..11") != std::string::npos);
		assert(plan.reason.find("CPU layers 12..31") != std::string::npos);
	}

	/* 4b. Explicit PrefillDecode Metal+Metal exceeding summed Metal budget must not fit. */
	{
		const HardwareProfile hw = make_mac64_r9700(false);
		const ModelFootprint fp = make_dense(30u); /* 30 GiB * 2 = 60 GiB > ~43.2 GiB Metal budget */
		FitRequest req;
		req.mode_explicit  = true;
		req.explicit_mode  = FitExecMode::PrefillDecode;
		req.has_first_gpu  = true;
		req.first_gpu      = FitGpuChoice::Metal;
		req.has_second_gpu = true;
		req.second_gpu     = FitGpuChoice::Metal;
		assert(!plan_model_fit(fp, hw, req).fits);
	}

	/* 4d. Same-GPU speculative (DFlash2 / embedded MTP) plans one target copy plus drafter extras. */
	{
		const HardwareProfile hw = make_mac64_r9700(true);
		const ModelFootprint fp = make_dense(16u); /* 2 x 16 GiB exceeds the ~25 GB HIP budget; 1 x fits */
		FitRequest req;
		req.mode_explicit  = true;
		req.explicit_mode  = FitExecMode::Speculative;
		req.has_first_gpu  = true;
		req.first_gpu      = FitGpuChoice::Hip;
		req.has_second_gpu = true;
		req.second_gpu     = FitGpuChoice::Hip;
		const FitPlan base = plan_model_fit(fp, hw, req);
		assert(base.fits);
		assert(base.chosen_mode == FitExecMode::Speculative);
		assert(base.first_gpu == FitGpuChoice::Hip && base.second_gpu == FitGpuChoice::Hip);
		assert(base.hip_bytes < 2u * fp.total_weight_bytes);

		req.spec_draft_extra_bytes = 2u * kGiB;
		const FitPlan d2 = plan_model_fit(fp, hw, req);
		assert(d2.fits);
		assert(d2.resolved_context_len <= base.resolved_context_len);
		assert(d2.hip_bytes >= fp.total_weight_bytes + req.spec_draft_extra_bytes);

		req.spec_draft_extra_bytes = 12u * kGiB; /* drafter extras push past the budget */
		assert(!plan_model_fit(fp, hw, req).fits);
	}

	/* 4c. Explicit expert_ratio uses lround matching DualGpuEngine::resolve_hip_experts. */
	{
		const HardwareProfile hw = make_mac64_r9700(true);
		ModelFootprint fp = make_moe(4u, 16u);
		fp.n_experts = 16u;
		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::ExpertSplit;
		req.expert_ratio  = 0.05f; /* 0.05 * 16 = 0.8 -> lround = 1 expert */
		const FitPlan plan = plan_model_fit(fp, hw, req);
		assert(plan.fits);
		assert(plan.expert_ratio > 0.06f && plan.expert_ratio < 0.07f);
	}

	/* 5. Non-fitting text output omits misleading default mode arrow. */
	{
		const HardwareProfile hw = make_mac64_r9700(false);
		const ModelFootprint fp = make_dense(100u);
		FitRequest req;
		req.policy = AutoPolicy::MetalOnly;
		const FitPlan plan = plan_model_fit(fp, hw, req);
		assert(!plan.fits);
		const std::string ttxt = format_fit_plan_text("huge", fp, hw, plan);
		assert(ttxt.find("DOES NOT FIT\n") != std::string::npos);
		assert(ttxt.find("-> single-metal") == std::string::npos);
	}
}

} /* namespace */

int main()
{
	test_policy_parse();
	test_hip_first_selection();
	test_metal_first_and_unified_first_and_metal_only();
	test_pinned_spillover_and_explicit_shortfall();
	test_json_and_text_formatting();
	test_cli_auto_mode_and_daemon_check();
	test_round1_regressions();
	std::printf("[PASS] test_model_fit: all auto-fit and placement policy checks passed\n");
	return 0;
}
