/*
 * Cinder Unit Tests: tests/test_model_fit.cpp
 *
 * Offline zero-GPU tests for engine/model_fit.{h,cpp}:
 *  - AutoPolicy parsing & selection order (hip-first, metal-first, unified-first, metal-only)
 *  - Dense vs MoE placement (single-hip, expert-split, layer-split, single-metal)
 *  - Pinned-memory spillover and explicit shortfall diagnostics
 *  - Auto context sizing and block alignment
 *  - Speculative drafter sizing per device and the shared engine FitRequest builder
 *  - JSON/text formatting
 */
#include "json.h"
#include "cli/cinder_daemon_check.h"
#include "cli_options.h"
#include "dflash2_model.h"
#include "gguf.h"
#include "mock_cuda.h"
#include "model_fit.h"
#include "model_store.h"

#include <cassert>
#include <cerrno>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <unistd.h>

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

/* Metadata-only target checkpoint: tensor sizes without payloads. */
class FakeStore final : public ModelStore {
public:
	void add(const std::string &name, uint64_t nbytes)
	{
		TensorView tv;
		tv.name   = name;
		tv.nbytes = static_cast<size_t>(nbytes);
		tensors_[name] = tv;
	}
	bool              is_open() const override { return true; }
	size_t            file_size() const override { return 0u; }
	size_t            shard_count() const override { return 1u; }
	const TensorView *find_tensor(const std::string &name) const override
	{
		const auto it = tensors_.find(name);
		return it != tensors_.end() ? &it->second : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		for (const auto &kv : tensors_)
			fn(kv.first, kv.second);
	}
	int parse_model_config(ModelConfig &, std::string *) const override { return -ENOTSUP; }
	int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
	int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **, size_t *,
			       std::string *) const override
	{
		return -ENOTSUP;
	}

private:
	std::map<std::string, TensorView> tensors_;
};

/* A 32-layer 4096-wide target (16 GiB trunk, 1 GiB embedding, 1 GiB head) with a 832 MiB nextn MTP block. */
constexpr uint64_t kTargetMtpBlockBytes = 832ull * kMiB;

ModelConfig make_target_cfg()
{
	ModelConfig c;
	c.arch         = ArchKind::Qwen3;
	c.n_layers     = 32u;
	c.n_mtp_layers = 1u;
	c.d_model      = 4096u;
	c.n_heads      = 32u;
	c.n_kv_heads   = 8u;
	c.head_dim     = 128u;
	c.vocab_size   = 151936u;
	c.max_seq_len  = 65536u;
	return c;
}

FakeStore make_target_store()
{
	FakeStore s;
	s.add("token_embd.weight", 1ull * kGiB);
	s.add("output.weight", 1ull * kGiB);
	s.add("output_norm.weight", 16ull * 1024ull);
	for (uint32_t l = 0u; l < 32u; ++l)
		s.add("blk." + std::to_string(l) + ".attn_q.weight", 512ull * kMiB);
	s.add("blk.32.nextn.eh_proj.weight", 64ull * kMiB);
	s.add("blk.32.attn_q.weight", 256ull * kMiB);
	s.add("blk.32.ffn_down.weight", 512ull * kMiB);
	return s;
}

struct TempDir {
	std::string path;
	TempDir()
	{
		char tmpl[] = "/tmp/cinder_model_fit_XXXXXX";
		if (const char *p = ::mkdtemp(tmpl))
			path = p;
	}
	~TempDir()
	{
		std::error_code ec;
		if (!path.empty())
			std::filesystem::remove_all(path, ec);
	}
};

void write_text(const std::string &path, const std::string &text)
{
	std::ofstream f(path, std::ios::binary);
	f << text;
	assert(f.good());
}

/* Minimal valid 2-layer F32 Qwen3 GGUF (d = 64, head_dim 16, 2 KV heads) used as an external draft model. */
void write_draft_gguf(const std::string &path)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};
	const uint64_t d = 64u, d_ff = 128u, hd = 16u, nh = 4u, nkv = 2u, vocab = 32u;
	std::vector<std::pair<std::string, std::vector<uint64_t>>> tensors = {
		{"token_embd.weight", {d, vocab}},
		{"output_norm.weight", {d}},
	};
	for (uint32_t l = 0u; l < 2u; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		tensors.push_back({p + "attn_norm.weight", {d}});
		tensors.push_back({p + "ffn_norm.weight", {d}});
		tensors.push_back({p + "attn_q.weight", {d, nh * hd}});
		tensors.push_back({p + "attn_k.weight", {d, nkv * hd}});
		tensors.push_back({p + "attn_v.weight", {d, nkv * hd}});
		tensors.push_back({p + "attn_output.weight", {nh * hd, d}});
		tensors.push_back({p + "ffn_gate.weight", {d, d_ff}});
		tensors.push_back({p + "ffn_up.weight", {d, d_ff}});
		tensors.push_back({p + "ffn_down.weight", {d_ff, d}});
	}
	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(7u));
	add_kv_str("general.architecture", "qwen3");
	add_kv_u32("qwen3.block_count", 2u);
	add_kv_u32("qwen3.embedding_length", static_cast<uint32_t>(d));
	add_kv_u32("qwen3.feed_forward_length", static_cast<uint32_t>(d_ff));
	add_kv_u32("qwen3.attention.head_count", static_cast<uint32_t>(nh));
	add_kv_u32("qwen3.attention.head_count_kv", static_cast<uint32_t>(nkv));
	add_kv_u32("qwen3.attention.key_length", static_cast<uint32_t>(hd));
	size_t rel = 0u;
	for (const auto &t : tensors) {
		uint64_t n = 1u;
		for (uint64_t v : t.second)
			n *= v;
		push_str(t.first);
		push_pod(static_cast<uint32_t>(t.second.size()));
		for (uint64_t v : t.second)
			push_pod(v);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + static_cast<size_t>(n) * sizeof(float) + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0u);
	out.resize(out.size() + rel, 0u);
	std::ofstream f(path, std::ios::binary);
	f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
	assert(f.good());
}

EngineOptions make_spec_opts(DraftMode mode, GpuChoice target, GpuChoice draft)
{
	EngineOptions o;
	o.mode        = ExecMode::Speculative;
	o.draft_mode  = mode;
	o.target_gpu  = target;
	o.draft_gpu   = draft;
	o.context_len = 0u; /* --context-len auto */
	return o;
}

FitPlan plan_for(const FitRequest &req, const ModelFootprint &fp)
{
	return plan_model_fit(fp, make_mac64_r9700(true), req);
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

	/* 4c. Explicit PrefillDecode sizes primary_ (prefill GPU) for 1 slot and secondary_ for max_batch_size. */
	{
		const HardwareProfile hw = make_mac64_r9700(true);
		const ModelFootprint fp = make_dense(12u);
		FitRequest req1;
		req1.mode_explicit = true;
		req1.explicit_mode = FitExecMode::PrefillDecode;
		req1.has_first_gpu = true;
		req1.first_gpu = FitGpuChoice::Hip;
		req1.has_second_gpu = true;
		req1.second_gpu = FitGpuChoice::Metal;
		req1.requested_context_len = 8192u;
		req1.max_batch_size = 1u;
		const FitPlan p1 = plan_model_fit(fp, hw, req1);
		FitRequest req4 = req1;
		req4.max_batch_size = 4u;
		const FitPlan p4 = plan_model_fit(fp, hw, req4);
		assert(p1.fits && p4.fits);
		assert(p4.hip_bytes == p1.hip_bytes);    /* prefill GPU stays single-slot */
		assert(p4.metal_bytes > p1.metal_bytes); /* decode GPU scales with max_batch_size */
	}

	/* 4c2. Explicit PrefillAccel: fits full model on decode GPU (Metal) + partial [0, K) on prefill GPU (HIP),
	 *      rejects split_layer >= n_layers and models exceeding Metal UMA, and never alters --mode auto. */
	{
		const HardwareProfile hw = make_mac64_r9700(true);
		const ModelFootprint fp36 =
			make_dense(36u); /* fits 43.2 GiB Metal budget, exceeds ~25.2 GB R9700 */
		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::PrefillAccel;
		req.has_first_gpu = true;
		req.first_gpu = FitGpuChoice::Hip;
		req.has_second_gpu = true;
		req.second_gpu = FitGpuChoice::Metal;
		req.requested_context_len = 4096u;
		req.max_batch_size = 4u;
		const FitPlan pa = plan_model_fit(fp36, hw, req);
		assert(pa.fits);
		assert(pa.chosen_mode == FitExecMode::PrefillAccel);
		assert(pa.split_layer > 0u && pa.split_layer < fp36.n_layers);
		assert(pa.metal_bytes > fp36.total_weight_bytes);
		assert(pa.hip_bytes > 0u && pa.hip_bytes <= pa.hip_budget_bytes);
		assert(std::string(fit_exec_mode_name(pa.chosen_mode)) == "prefill-accel");

		/* split_layer >= n_layers is rejected */
		FitRequest bad_k = req;
		bad_k.split_layer = fp36.n_layers;
		assert(!plan_model_fit(fp36, hw, bad_k).fits);

		/* Model exceeding Metal UMA cannot use PrefillAccel */
		const ModelFootprint fp60 = make_dense(60u);
		assert(!plan_model_fit(fp60, hw, req).fits);

		/* --mode auto never auto-selects PrefillAccel */
		FitRequest auto_req;
		auto_req.mode_explicit = false;
		for (AutoPolicy pol : {AutoPolicy::HipFirst, AutoPolicy::MetalFirst,
		                       AutoPolicy::UnifiedFirst, AutoPolicy::MetalOnly}) {
			auto_req.policy = pol;
			const FitPlan ap = plan_model_fit(fp36, hw, auto_req);
			assert(ap.chosen_mode != FitExecMode::PrefillAccel);
		}
	}

	/* 4d. Same-GPU speculative plans one target copy plus the drafter bytes. */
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

		req.spec_draft_sized       = true;
		req.spec_draft_fixed_bytes = 2u * kGiB;
		const FitPlan d2 = plan_model_fit(fp, hw, req);
		assert(d2.fits);
		assert(d2.resolved_context_len <= base.resolved_context_len);
		assert(d2.hip_bytes >= fp.total_weight_bytes + req.spec_draft_fixed_bytes);

		req.spec_draft_fixed_bytes = 12u * kGiB; /* drafter extras push past the budget */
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

void test_speculative_drafter_sizing()
{
	const FakeStore   store = make_target_store();
	const ModelConfig cfg   = make_target_cfg();
	ModelFootprint    fp;
	assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16, fp) == 0);
	assert(fp.total_weight_bytes > 18ull * kGiB);

	/* Cross-GPU MTP: the draft GPU holds only the MTP block (+ its embedding, head and KV), not the target. */
	{
		EngineOptions o        = make_spec_opts(DraftMode::Mtp, GpuChoice::Hip, GpuChoice::Metal);
		o.metal_vram_budget_gb = 6.0f; /* far below the target, above the MTP drafter */
		FitRequest  req;
		std::string err;
		assert(build_engine_fit_request(o, store, cfg, req, &err) == 0);
		assert(fit_request_needs_hip(req));
		assert(req.spec_draft_sized);
		assert(req.spec_draft_fixed_bytes >= 2ull * kGiB + kTargetMtpBlockBytes);
		assert(req.spec_draft_fixed_bytes < 2ull * kGiB + kTargetMtpBlockBytes + kGiB);
		assert(req.spec_draft_kv_bytes_per_token == 2ull * 8u * 128u * sizeof(uint16_t));

		const FitPlan plan = plan_for(req, fp);
		assert(plan.fits);
		assert(plan.chosen_mode == FitExecMode::Speculative);
		assert(plan.first_gpu == FitGpuChoice::Hip && plan.second_gpu == FitGpuChoice::Metal);
		assert(plan.hip_bytes >= fp.total_weight_bytes);
		assert(plan.metal_bytes >= req.spec_draft_fixed_bytes && plan.metal_bytes < fp.total_weight_bytes);
		assert(plan.resolved_context_len >= 2048u);

		/* Requiring the full target on the draft GPU (an unsized drafter) cannot fit there. */
		FitRequest unsized       = req;
		unsized.spec_draft_sized = false;
		assert(!plan_for(unsized, fp).fits);

		/* An embedded MTP block on the target GPU adds nothing beyond the target. */
		FitRequest same;
		assert(build_engine_fit_request(make_spec_opts(DraftMode::Mtp, GpuChoice::Hip, GpuChoice::Hip), store,
						cfg, same, &err) == 0);
		assert(same.spec_draft_sized && same.spec_draft_fixed_bytes == 0u &&
		       same.spec_draft_kv_bytes_per_token == 0u);
	}

	/* Same-GPU external draft model: the draft checkpoint's footprint and KV add to the target GPU. */
	{
		TempDir td;
		assert(!td.path.empty());
		const std::string draft_path = td.path + "/draft.gguf";
		write_draft_gguf(draft_path);
		ModelFootprint dfp;
		std::string    err;
		assert(inspect_model_footprint(draft_path, KvCacheType::F16, KvCacheType::F16, dfp, &err) == 0);

		EngineOptions o    = make_spec_opts(DraftMode::External, GpuChoice::Hip, GpuChoice::Hip);
		o.draft_model_path = draft_path;
		o.context_len      = 8192u; /* one context on both sides: compare bytes only */
		FitRequest req;
		assert(build_engine_fit_request(o, store, cfg, req, &err) == 0);
		assert(req.spec_draft_sized);
		assert(req.spec_draft_fixed_bytes >= dfp.total_weight_bytes + dfp.runtime_overhead_bytes);
		assert(req.spec_draft_kv_bytes_per_token == dfp.kv_bytes_per_token && dfp.kv_bytes_per_token > 0u);

		FitRequest no_draft                    = req;
		no_draft.spec_draft_fixed_bytes        = 0u;
		no_draft.spec_draft_kv_bytes_per_token = 0u;
		const FitPlan with    = plan_for(req, fp);
		const FitPlan without = plan_for(no_draft, fp);
		assert(with.fits && without.fits);
		assert(with.hip_bytes == without.hip_bytes + req.spec_draft_fixed_bytes +
						       8192ull * req.spec_draft_kv_bytes_per_token);

		/* A missing draft checkpoint is an error, not a silently unsized drafter. */
		o.draft_model_path = td.path + "/missing.gguf";
		assert(build_engine_fit_request(o, store, cfg, req, &err) != 0);
		assert(err.find("draft model") != std::string::npos);
	}

	/* DFlash2: the --estimate-only options (raw CLI defaults) and init's (defaults applied) plan identically. */
	{
		TempDir td;
		assert(!td.path.empty());
		write_text(td.path + "/config.json", R"({
  "architectures": ["DFlash2DraftModel"],
  "hidden_size": 2048,
  "intermediate_size": 6144,
  "num_hidden_layers": 5,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "sliding_window": 2048,
  "block_size": 8,
  "dflash_config": {
    "target_layer_ids": [19, 23, 27, 31, 35],
    "mask_token_id": 248077,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16
  }
})");
		EngineOptions est      = make_spec_opts(DraftMode::DFlash2, GpuChoice::Hip, GpuChoice::Hip);
		est.dflash2_model_path = td.path;
		est.prefill_chunk      = 0u;
		est.draft_tokens       = 0u;
		est.max_batch_size     = 0u;
		EngineOptions init     = est;
		init.prefill_chunk     = kDefaultPrefillChunk;
		init.draft_tokens      = 4u;
		init.max_batch_size    = 1u;

		FitRequest  r_est, r_init;
		std::string err;
		assert(build_engine_fit_request(est, store, cfg, r_est, &err) == 0);
		assert(build_engine_fit_request(init, store, cfg, r_init, &err) == 0);
		assert(r_est.spec_draft_sized && r_est.spec_draft_fixed_bytes > 0u);
		assert(r_est.spec_draft_fixed_bytes == r_init.spec_draft_fixed_bytes);
		assert(r_est.max_batch_size == r_init.max_batch_size);

		/* The drafter drafts its whole block without --draft-tokens, as init configures it. */
		DFlash2Config d2;
		assert(parse_dflash2_config(td.path, d2, &err) == 0);
		EngineOptions sized = init;
		sized.draft_tokens  = d2.block_size - 1u;
		assert(r_est.spec_draft_fixed_bytes == estimate_dflash2_drafter_bytes(d2, cfg, sized, td.path));

		const FitPlan p_est  = plan_for(r_est, fp);
		const FitPlan p_init = plan_for(r_init, fp);
		assert(p_est.fits && p_init.fits);
		assert(p_est.resolved_context_len == p_init.resolved_context_len);
		assert(p_est.hip_bytes == p_init.hip_bytes);
		assert(p_est.hip_bytes >= fp.total_weight_bytes + r_est.spec_draft_fixed_bytes);

		/* A broken sidecar config fails the estimate instead of dropping the drafter bytes. */
		write_text(td.path + "/config.json", "{}");
		assert(build_engine_fit_request(est, store, cfg, r_est, &err) != 0);
	}

	std::printf("  [PASS] speculative fit: drafter sized per device; estimate and init share the FitRequest\n");
}

void test_kv_and_recurrent_state_compression_cli_and_fit()
{
	/* 1. CLI parsing for extended KV formats and live/cached recurrent state formats */
	{
		EngineOptions opts;
		cli::EngineCliState st;
		char a0[] = "cinder-serve";
		char a1[] = "--kv-type";
		char a2[] = "fp8";
		char a3[] = "--state-format";
		char a4[] = "bf16";
		char *argv[] = {a0, a1, a2, a3, a4};
		for (int i = 1; i < 5; ++i)
			assert(cli::try_parse_engine_flag(5, argv, i, opts, st) == 1);
		assert(opts.kv_type_k == KvCacheType::F8_E4M3);
		assert(opts.kv_type_v == KvCacheType::F8_E4M3);
		assert(opts.state_format == RecurrentStateFormat::Bf16);
		assert(opts.cached_state_format_auto);
		assert(opts.resolved_cached_state_format() == RecurrentStateFormat::Bf16);
	}
	{
		EngineOptions opts;
		cli::EngineCliState st;
		char a0[] = "cinder-serve";
		char a1[] = "--kv-type-k";
		char a2[] = "q8_0";
		char a3[] = "--kv-type-v";
		char a4[] = "tq4";
		char a5[] = "--state-format";
		char a6[] = "bf16";
		char a7[] = "--cached-state-format";
		char a8[] = "q8_0";
		char *argv[] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
		for (int i = 1; i < 9; ++i)
			assert(cli::try_parse_engine_flag(9, argv, i, opts, st) == 1);
		assert(opts.kv_type_k == KvCacheType::Q8_0);
		assert(opts.kv_type_v == KvCacheType::TQ4);
		assert(opts.state_format == RecurrentStateFormat::Bf16);
		assert(!opts.cached_state_format_auto);
		assert(opts.resolved_cached_state_format() == RecurrentStateFormat::Q8_0);

		/* Switching back to --cached-state-format auto tracks --state-format */
		char b0[] = "cinder-serve", b1[] = "--cached-state-format", b2[] = "auto";
		char *bargv[] = {b0, b1, b2};
		int bi = 1;
		assert(cli::try_parse_engine_flag(3, bargv, bi, opts, st) == 1);
		assert(opts.cached_state_format_auto);
		assert(opts.resolved_cached_state_format() == RecurrentStateFormat::Bf16);
	}
	{
		/* Reject --state-format q8_0 (cached-only) and unknown --kv-type */
		EngineOptions opts;
		cli::EngineCliState st;
		char a0[] = "cinder-serve", a1[] = "--state-format", a2[] = "q8_0";
		char *argv1[] = {a0, a1, a2};
		int i = 1;
		assert(cli::try_parse_engine_flag(3, argv1, i, opts, st) == -1);
		char b1[] = "--kv-type", b2[] = "tq2";
		char *argv2[] = {a0, b1, b2};
		i = 1;
		assert(cli::try_parse_engine_flag(3, argv2, i, opts, st) == -1);
	}

	/* 2. inspect_model_footprint_store KV bytes/token + BF16 recurrent state sizing */
	FakeStore   store = make_target_store();
	ModelConfig hcfg;
	hcfg.arch                 = ArchKind::Qwen35;
	hcfg.n_layers             = 4u; /* 3 LinearAttention + 1 FullAttention */
	hcfg.d_model              = 256u;
	hcfg.n_heads              = 4u;
	hcfg.n_kv_heads           = 2u;
	hcfg.head_dim             = 128u;
	hcfg.max_seq_len          = 4096u;
	hcfg.full_attention_interval = 4u;
	hcfg.layer_kinds = {
		LayerKind::LinearAttention, LayerKind::LinearAttention,
		LayerKind::LinearAttention, LayerKind::FullAttention,
	};
	hcfg.ssm_conv_kernel      = 4u;
	hcfg.ssm_qkv_dim          = 384u;
	hcfg.ssm_key_heads        = 2u;
	hcfg.ssm_val_heads        = 4u;
	hcfg.ssm_key_dim          = 64u;
	hcfg.ssm_val_dim          = 64u;

	const KvCacheType kvs[7] = {
		KvCacheType::F16, KvCacheType::BF16, KvCacheType::F8_E4M3,
		KvCacheType::Q8_0, KvCacheType::Q4_0, KvCacheType::TQ4, KvCacheType::TQ3,
	};
	const uint64_t expected_kv[7] = {
		2ull * (256u + 256u), /* F16 */
		2ull * (256u + 256u), /* BF16 */
		2ull * (128u + 128u), /* F8_E4M3 */
		2ull * (136u + 136u), /* Q8_0 */
		2ull * (72u + 72u),   /* Q4_0 */
		2ull * (72u + 72u),   /* TQ4 */
		2ull * (56u + 56u),   /* TQ3 */
	};
	for (size_t k = 0u; k < 7u; k++) {
		ModelFootprint fp;
		assert(inspect_model_footprint_store(store, hcfg, kvs[k], kvs[k], fp) == 0);
		assert(fp.kv_bytes_per_token == expected_kv[k]);
	}

	/* BF16 live state halves delta_s bytes per slot while keeping conv_state FP32 */
	ModelFootprint fp_f32, fp_bf16;
	assert(inspect_model_footprint_store(store, hcfg, KvCacheType::TQ4, KvCacheType::TQ3, fp_f32,
					     RecurrentStateFormat::Fp32) == 0);
	assert(inspect_model_footprint_store(store, hcfg, KvCacheType::TQ4, KvCacheType::TQ3, fp_bf16,
					     RecurrentStateFormat::Bf16) == 0);
	const uint64_t conv_per_layer = static_cast<uint64_t>(hcfg.ssm_qkv_dim) * 3ull * sizeof(float);
	const uint64_t s_elems        = static_cast<uint64_t>(hcfg.ssm_val_heads) * hcfg.ssm_key_dim * hcfg.ssm_val_dim;
	assert(fp_f32.recurrent_state_per_slot == 3ull * (conv_per_layer + s_elems * 4ull));
	assert(fp_bf16.recurrent_state_per_slot == 3ull * (conv_per_layer + s_elems * 2ull));
	assert(fp_f32.kv_bytes_per_token == 2ull * (72u + 56u));
	assert(fp_bf16.kv_bytes_per_token == fp_f32.kv_bytes_per_token);
	/* Invalid live state formats are rejected with -EINVAL */
	assert(inspect_model_footprint_store(store, hcfg, KvCacheType::F16, KvCacheType::F16, fp_f32,
					     RecurrentStateFormat::Q8_0) == -EINVAL);
	assert(inspect_model_footprint_store(store, hcfg, KvCacheType::F16, KvCacheType::F16, fp_f32,
					     static_cast<RecurrentStateFormat>(99u)) == -EINVAL);
	std::printf("  [PASS] KV & recurrent state compression CLI parsing and model_fit accounting\n");
}

void test_moe_expert_cache_fit_and_cli()
{
	const HardwareProfile hw_metal_only = make_mac64_r9700(false);
	const HardwareProfile hw_dual = make_mac64_r9700(true);

	/* 1. Full-resident MoE stays unchanged (moe_cache_enabled == false). */
	{
		ModelFootprint fp = make_moe(4u, 20u, 48u, 128u);
		fp.n_experts_used = 8u;
		fp.moe_layer_count = 48u;
		fp.per_layer_routed_expert_bytes.assign(48u, (20ull * kGiB) / 48u);
		FitRequest req;
		req.policy = AutoPolicy::MetalOnly;
		const FitPlan plan = plan_model_fit(fp, hw_metal_only, req);
		assert(plan.fits);
		assert(plan.chosen_mode == FitExecMode::SingleMetal);
		assert(!plan.moe_cache_enabled);
		assert(plan.moe_cache_slots == 0u);
		assert(plan.moe_cache_vram_bytes == 0u);
	}

	/* 2. Oversized 235B-class MoE (10 GiB trunk + 128 GiB routed experts across 128 experts = 1 GiB/slot)
	 *    falls back to moe_cache_enabled == true on a 64 GiB Mac (43.2 GiB Metal budget). */
	{
		ModelFootprint fp235 = make_moe(10u, 128u, 64u, 128u);
		fp235.n_experts_used = 8u;
		fp235.moe_layer_count = 64u;
		fp235.per_layer_routed_expert_bytes.assign(64u, 2ull * kGiB);
		FitRequest req;
		req.policy = AutoPolicy::MetalOnly;
		req.max_batch_size = 4u;
		const FitPlan plan = plan_model_fit(fp235, hw_metal_only, req);
		assert(plan.fits);
		assert(plan.chosen_mode == FitExecMode::SingleMetal);
		assert(plan.moe_cache_enabled);
		assert(plan.moe_cache_slots >= 8u && plan.moe_cache_slots < 128u);
		assert(plan.moe_cache_vram_bytes > 0u);
		assert(plan.metal_bytes <= plan.metal_budget_bytes);
		assert(plan.reason.find("moe-cache=") != std::string::npos);

		/* JSON & text formatters surface moe_cache fields cleanly. */
		const std::string jtxt = format_fit_plan_json(fp235, hw_metal_only, plan);
		JsonValue j;
		std::string perr;
		assert(json_parse(jtxt, j, &perr) == 0 && j.is_object());
		assert(j.find("moe_cache_enabled") && j.find("moe_cache_enabled")->as_bool(false));
		assert(j.find("moe_cache_slots") &&
		       j.find("moe_cache_slots")->as_int(0) == plan.moe_cache_slots);
		const std::string ttxt =
			format_fit_plan_text("qwen-235b", fp235, hw_metal_only, plan);
		assert(ttxt.find("moe_cache=") != std::string::npos);
	}

	/* 2b. Oversized 671B-class DeepSeek MoE falls back cleanly in dual-GPU UnifiedFirst too. */
	{
		ModelFootprint fp671 = make_moe(16u, 320u, 60u, 256u);
		fp671.arch = ArchKind::DeepSeekMla;
		fp671.n_experts_used = 8u;
		fp671.moe_layer_count = 58u;
		fp671.per_layer_routed_expert_bytes.assign(60u, 0u);
		for (uint32_t l = 2u; l < 60u; ++l)
			fp671.per_layer_routed_expert_bytes[l] = (320ull * kGiB) / 58u;
		FitRequest req;
		req.policy = AutoPolicy::UnifiedFirst;
		req.max_batch_size = 2u;
		const FitPlan plan = plan_model_fit(fp671, hw_dual, req);
		assert(plan.fits);
		assert(plan.moe_cache_enabled);
		assert(plan.moe_cache_slots >= 8u && plan.moe_cache_slots < 256u);
		assert(plan.metal_bytes <= plan.metal_budget_bytes);
		assert(plan.hip_bytes <= plan.hip_budget_bytes);
	}

	/* 3. Explicit moe_cache_gb and moe_cache_slots overrides work even when full model fits. */
	{
		ModelFootprint fp = make_moe(4u, 16u, 32u, 64u); /* 0.25 GiB / slot */
		fp.n_experts_used = 4u;
		fp.moe_layer_count = 32u;
		fp.per_layer_routed_expert_bytes.assign(32u, (16ull * kGiB) / 32u);

		FitRequest r_slots;
		r_slots.policy = AutoPolicy::MetalOnly;
		r_slots.moe_cache_slots = 12u;
		r_slots.moe_cold_tier = MoeColdTier::Cpu;
		const FitPlan ps = plan_model_fit(fp, hw_metal_only, r_slots);
		assert(ps.fits && ps.moe_cache_enabled && ps.moe_cache_slots == 12u);
		assert(ps.moe_cold_tier == MoeColdTier::Cpu);
		assert(ps.metal_bytes < fp.total_weight_bytes);

		FitRequest r_gb;
		r_gb.policy = AutoPolicy::MetalOnly;
		r_gb.moe_cache_gb = 4.0f; /* ~4 GB / 0.25 GiB = ~14 slots */
		const FitPlan pg = plan_model_fit(fp, hw_metal_only, r_gb);
		assert(pg.fits && pg.moe_cache_enabled);
		assert(pg.moe_cache_slots >= 8u && pg.moe_cache_slots <= 16u);

		/* Requesting >= n_experts slots disables caching cleanly. */
		FitRequest r_all;
		r_all.policy = AutoPolicy::MetalOnly;
		r_all.moe_cache_slots = 128u;
		const FitPlan pa = plan_model_fit(fp, hw_metal_only, r_all);
		assert(pa.fits && !pa.moe_cache_enabled && pa.moe_cache_slots == 0u);
	}

	/* 4. Floor violation (even min_slots exceeds budget) returns fits == false with explicit diagnostic. */
	{
		ModelFootprint fp_huge =
			make_moe(38u, 256u, 64u,
		                 64u); /* 4 GiB/slot, min_slots=8 -> 32 GiB cache + 38 GiB trunk */
		fp_huge.n_experts_used = 8u;
		fp_huge.moe_layer_count = 64u;
		fp_huge.per_layer_routed_expert_bytes.assign(64u, 4ull * kGiB);
		FitRequest req;
		req.policy = AutoPolicy::MetalOnly;
		const FitPlan plan = plan_model_fit(fp_huge, hw_metal_only, req);
		assert(!plan.fits);
		assert(plan.reason.find("minimum MoE cached footprint") != std::string::npos);
	}

	/* 5. Dense models ignore moe_cache_gb / moe_cache_slots cleanly. */
	{
		const ModelFootprint fp_dense = make_dense(16u);
		FitRequest req;
		req.policy = AutoPolicy::MetalOnly;
		req.moe_cache_gb = 4.0f;
		req.moe_cache_slots = 8u;
		const FitPlan plan = plan_model_fit(fp_dense, hw_metal_only, req);
		assert(plan.fits);
		assert(!plan.moe_cache_enabled);
		assert(plan.moe_cache_slots == 0u);
		assert(plan.moe_cache_vram_bytes == 0u);
	}

	/* 6. inspect_model_footprint_store populates n_experts_used, moe_layer_count, per_layer_routed_expert_bytes. */
	{
		FakeStore s;
		s.add("token_embd.weight", 64ull * kMiB);
		s.add("output.weight", 64ull * kMiB);
		s.add("blk.0.attn_q.weight", 32ull * kMiB);
		s.add("blk.0.ffn_gate.weight", 32ull * kMiB); /* dense layer 0 */
		s.add("blk.1.attn_q.weight", 32ull * kMiB);
		s.add("blk.1.ffn_gate_exps.weight", 256ull * kMiB);
		s.add("blk.1.ffn_up_exps.weight", 256ull * kMiB);
		s.add("blk.1.ffn_down_exps.weight", 256ull * kMiB);
		ModelConfig mc;
		mc.arch = ArchKind::Qwen35Moe;
		mc.n_layers = 2u;
		mc.d_model = 512u;
		mc.n_heads = 8u;
		mc.n_kv_heads = 4u;
		mc.head_dim = 64u;
		mc.n_experts = 16u;
		mc.n_experts_used = 4u;
		mc.max_seq_len = 8192u;
		ModelFootprint fp;
		assert(inspect_model_footprint_store(s, mc, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);
		assert(fp.is_moe && fp.n_experts == 16u && fp.n_experts_used == 4u);
		assert(fp.moe_layer_count == 1u);
		assert(fp.per_layer_routed_expert_bytes.size() == 2u);
		assert(fp.per_layer_routed_expert_bytes[0] == 0u);
		assert(fp.per_layer_routed_expert_bytes[1] == 768ull * kMiB);
		assert(fp.moe_cache_supported);

		/* Embedded MTP layer (blk.2.*) routed experts stay in shared_trunk_bytes (100% resident). */
		s.add("blk.2.ffn_gate_exps.weight", 256ull * kMiB);
		s.add("blk.2.ffn_up_exps.weight", 256ull * kMiB);
		s.add("blk.2.ffn_down_exps.weight", 256ull * kMiB);
		ModelFootprint fp_mtp;
		assert(inspect_model_footprint_store(s, mc, KvCacheType::F16, KvCacheType::F16,
		                                     fp_mtp) == 0);
		assert(fp_mtp.routed_expert_bytes == 768ull * kMiB);
		assert(fp_mtp.shared_trunk_bytes == fp.shared_trunk_bytes + 768ull * kMiB);

		/* Unsupported architectures (mHC / Qwen4Exp, MLA + swiglu_limit > 0) set moe_cache_supported == false. */
		ModelConfig mc_mhc = mc;
		mc_mhc.arch = ArchKind::Qwen4Exp;
		mc_mhc.hc_mult = 4u;
		ModelFootprint fp_mhc;
		assert(inspect_model_footprint_store(s, mc_mhc, KvCacheType::F16, KvCacheType::F16,
		                                     fp_mhc) == 0);
		assert(!fp_mhc.moe_cache_supported);

		ModelConfig mc_mla_lim = mc;
		mc_mla_lim.arch = ArchKind::DeepSeekMla;
		mc_mla_lim.mla.kv_lora_rank = 64u;
		mc_mla_lim.mla.qk_nope_head_dim = 32u;
		mc_mla_lim.mla.qk_rope_head_dim = 32u;
		mc_mla_lim.mla.v_head_dim = 32u;
		mc_mla_lim.swiglu_limit = 7.0f;
		ModelFootprint fp_mla_lim;
		assert(inspect_model_footprint_store(s, mc_mla_lim, KvCacheType::F16,
		                                     KvCacheType::F16, fp_mla_lim) == 0);
		assert(!fp_mla_lim.moe_cache_supported);

		/* Oversized Qwen4Exp (mHC) fails fit cleanly instead of producing an unsupported cached plan. */
		ModelFootprint big_mhc = make_moe(10u, 128u, 64u, 128u);
		big_mhc.arch = ArchKind::Qwen4Exp;
		big_mhc.moe_cache_supported = false;
		FitRequest req_mhc;
		req_mhc.policy = AutoPolicy::MetalOnly;
		assert(!plan_model_fit(big_mhc, hw_metal_only, req_mhc).fits);
	}

	/* 7. CLI flag parsing for --moe-cache-gb, --moe-cache-slots, --moe-cold-tier. */
	{
		EngineOptions opts;
		cli::EngineCliState st;
		char a0[] = "cinder-serve";
		char a1[] = "--moe-cache-gb", a2[] = "12.5";
		char a3[] = "--moe-cache-slots", a4[] = "16";
		char a5[] = "--moe-cold-tier", a6[] = "cpu";
		char *argv[] = {a0, a1, a2, a3, a4, a5, a6};
		for (int i = 1; i < 7; ++i)
			assert(cli::try_parse_engine_flag(7, argv, i, opts, st) == 1);
		assert(opts.moe_cache_gb == 12.5f);
		assert(opts.moe_cache_slots == 16u);
		assert(opts.moe_cold_tier == MoeColdTier::Cpu);

		char b1[] = "--moe-cold-tier", b2[] = "invalid";
		char *bad1[] = {a0, b1, b2};
		int bi = 1;
		assert(cli::try_parse_engine_flag(3, bad1, bi, opts, st) == -1);

		char c1[] = "--moe-cache-gb", c2[] = "-1.0";
		char *bad2[] = {a0, c1, c2};
		bi = 1;
		assert(cli::try_parse_engine_flag(3, bad2, bi, opts, st) == -1);

		char d1[] = "--moe-cache-slots", d2[] = "abc";
		char *bad3[] = {a0, d1, d2};
		bi = 1;
		assert(cli::try_parse_engine_flag(3, bad3, bi, opts, st) == -1);
	}

	std::printf("  [PASS] MoE expert cache model_fit placement and CLI flag parsing\n");
}

void test_auto_disagg_and_prefill_first()
{
	AutoPolicy parsed = AutoPolicy::HipFirst;
	assert(parse_auto_policy("prefill-first", parsed));
	assert(parsed == AutoPolicy::PrefillFirst);
	assert(std::string(auto_policy_name(AutoPolicy::PrefillFirst)) == "prefill-first");

	HardwareProfile hw = make_mac64_r9700(/*hip_online=*/true);
	hw.host_ram_bytes = 128ull * kGiB;
	hw.metal_working_set_bytes = 96ull * kGiB;
	const ModelFootprint small_fp = make_dense(/*weight_gib=*/14u, /*layers=*/32u);
	const ModelFootprint big_fp = make_dense(/*weight_gib=*/48u, /*layers=*/64u);

	/* 1. Default HipFirst without allow_auto_disagg stays SingleHip (backward compatibility). */
	{
		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 600.0;
		req.calibration.metal_mem_bw_gbps = 800.0;
		req.calibration.pd_min_prompt_tokens = 384u;
		const FitPlan p = plan_model_fit(small_fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::SingleHip);
		assert(p.resolved_pd_min_prompt_tokens == 0u);
	}

	/* 2. HipFirst + allow_auto_disagg with asymmetric GPUs upgrades small model to PrefillDecode(Hip -> Metal). */
	{
		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		req.allow_auto_disagg = true;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 600.0;
		req.calibration.metal_mem_bw_gbps = 800.0;
		req.calibration.pd_min_prompt_tokens = 384u;
		const FitPlan p = plan_model_fit(small_fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::PrefillDecode);
		assert(p.first_gpu == FitGpuChoice::Hip);
		assert(p.second_gpu == FitGpuChoice::Metal);
		assert(p.resolved_pd_min_prompt_tokens == 384u);
	}

	/* 3. Reversed asymmetry (Metal compute > 1.15x HIP, HIP BW > Metal BW) flips roles to Metal -> Hip. */
	{
		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;
		req.calibration.valid = true;
		req.calibration.metal_peak_gflops = 50000.0;
		req.calibration.hip_peak_gflops = 25000.0;
		req.calibration.metal_mem_bw_gbps = 400.0;
		req.calibration.hip_vram_bw_gbps = 640.0;
		req.calibration.pd_min_prompt_tokens = 512u;
		const FitPlan p = plan_model_fit(small_fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::PrefillDecode);
		assert(p.first_gpu == FitGpuChoice::Metal);
		assert(p.second_gpu == FitGpuChoice::Hip);
		assert(p.resolved_pd_min_prompt_tokens == 512u);
	}

	/* 4. < 1.15x compute ratio declines calibrated disaggregation -> falls back to SingleHip. */
	{
		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 22000.0;
		req.calibration.metal_peak_gflops = 20000.0; /* 1.10x < 1.15x */
		req.calibration.hip_vram_bw_gbps = 600.0;
		req.calibration.metal_mem_bw_gbps = 800.0;
		const FitPlan p = plan_model_fit(small_fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::SingleHip);
	}

	/* 5. Same GPU wins both compute & BW:
	 *    - allow_auto_disagg under HipFirst stays SingleHip when small model fits HIP.
	 *    - PrefillFirst with max_batch_size > 1 still picks PrefillDecode for concurrency.
	 *    - PrefillFirst with max_batch_size == 1 stays SingleHip when small model fits HIP.
	 *    - Big model (48 GiB, fits Metal 96 GiB but not HIP 32 GiB) picks PrefillAccel(Hip -> Metal). */
	{
		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		req.allow_auto_disagg = true;
		req.max_batch_size = 4u;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 640.0;
		req.calibration.metal_mem_bw_gbps = 273.0;
		req.calibration.pd_min_prompt_tokens = 256u;

		const FitPlan p_small_disagg = plan_model_fit(small_fp, hw, req);
		assert(p_small_disagg.fits);
		assert(p_small_disagg.chosen_mode == FitExecMode::SingleHip);

		req.policy = AutoPolicy::PrefillFirst;
		const FitPlan p_small_pf = plan_model_fit(small_fp, hw, req);
		assert(p_small_pf.fits);
		assert(p_small_pf.chosen_mode == FitExecMode::PrefillDecode);

		req.max_batch_size = 1u;
		const FitPlan p_small_pf1 = plan_model_fit(small_fp, hw, req);
		assert(p_small_pf1.fits);
		assert(p_small_pf1.chosen_mode == FitExecMode::SingleHip);

		req.max_batch_size = 4u;
		const FitPlan p_big_pa = plan_model_fit(big_fp, hw, req);
		assert(p_big_pa.fits);
		assert(p_big_pa.chosen_mode == FitExecMode::PrefillAccel);
		assert(p_big_pa.first_gpu == FitGpuChoice::Hip);
		assert(p_big_pa.second_gpu == FitGpuChoice::Metal);
		assert(p_big_pa.split_layer > 0u && p_big_pa.split_layer < big_fp.n_layers);
		assert(p_big_pa.resolved_pd_min_prompt_tokens == 256u);
	}

	/* 6. Uncalibrated PrefillFirst defaults to Hip prefill + Metal decode. */
	{
		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;
		const FitPlan p_small = plan_model_fit(small_fp, hw, req);
		assert(p_small.fits);
		assert(p_small.chosen_mode == FitExecMode::PrefillDecode);
		assert(p_small.first_gpu == FitGpuChoice::Hip);
		assert(p_small.second_gpu == FitGpuChoice::Metal);

		const FitPlan p_big = plan_model_fit(big_fp, hw, req);
		assert(p_big.fits);
		assert(p_big.chosen_mode == FitExecMode::PrefillAccel);
		assert(p_big.first_gpu == FitGpuChoice::Hip);
		assert(p_big.second_gpu == FitGpuChoice::Metal);
	}

	/* 7. MetalOnly never disaggregates even with allow_auto_disagg = true. */
	{
		FitRequest req;
		req.policy = AutoPolicy::MetalOnly;
		req.allow_auto_disagg = true;
		const FitPlan p = plan_model_fit(small_fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::SingleMetal);
	}

	/* 8. Offline HIP falls back cleanly to SingleMetal under PrefillFirst. */
	{
		HardwareProfile hw_no_hip = make_mac64_r9700(/*hip_online=*/false);
		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;
		const FitPlan p = plan_model_fit(small_fp, hw_no_hip, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::SingleMetal);
	}

	/* 9. Same-GPU-wins-both with multi-slot KV exceeding HIP still picks 1-slot PrefillDecode
	 *    before falling back to PrefillAccel. */
	{
		ModelFootprint tight_kv_fp =
			make_dense(/*weight_gib=*/18u, /*layers=*/32u, /*max_ctx=*/8192u);
		tight_kv_fp.kv_bytes_per_token = 512ull * 1024ull; /* 4 GiB per 8k slot */

		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;
		req.requested_context_len = 8192u;
		req.max_batch_size =
			4u; /* 4-slot = 34.5 GiB > ~25.2 GiB HIP budget; 1-slot = 22.5 GiB fits */
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 640.0;
		req.calibration.metal_mem_bw_gbps = 273.0;
		req.calibration.pd_min_prompt_tokens = 384u;

		const FitPlan p = plan_model_fit(tight_kv_fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::PrefillDecode);
		assert(p.first_gpu == FitGpuChoice::Hip);
		assert(p.second_gpu == FitGpuChoice::Metal);
		assert(p.resolved_pd_min_prompt_tokens == 384u);
	}

	/* 10. Trivial < 25% PrefillAccel sliver under locked prefill_gpu VRAM is rejected. */
	{
		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;
		req.hip_locked_bytes =
			20ull *
			kGiB; /* leaves ~5.2 GiB on ~25.2 GiB usable HIP for 48 GiB model (< 25% of 64 layers) */
		const FitPlan p = plan_model_fit(big_fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode != FitExecMode::PrefillAccel);
	}

	/* 11. Exact BW tie treats neither GPU as winning both roles symmetrically. */
	{
		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		req.allow_auto_disagg = true;
		req.max_batch_size = 1u;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 500.0;
		req.calibration.metal_mem_bw_gbps = 500.0;
		const FitPlan p_hip_win = plan_model_fit(small_fp, hw, req);
		assert(p_hip_win.fits && p_hip_win.chosen_mode == FitExecMode::PrefillDecode);
		assert(p_hip_win.first_gpu == FitGpuChoice::Hip &&
		       p_hip_win.second_gpu == FitGpuChoice::Metal);

		req.calibration.hip_peak_gflops = 20000.0;
		req.calibration.metal_peak_gflops = 45000.0;
		const FitPlan p_metal_win = plan_model_fit(small_fp, hw, req);
		assert(p_metal_win.fits && p_metal_win.chosen_mode == FitExecMode::PrefillDecode);
		assert(p_metal_win.first_gpu == FitGpuChoice::Metal &&
		       p_metal_win.second_gpu == FitGpuChoice::Hip);
	}

	/* 12. disagg_eligible excludes bidirectional, 1-layer, and audio/loop architectures. */
	{
		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;

		ModelFootprint bidir_fp = small_fp;
		bidir_fp.bidirectional = true;
		assert(plan_model_fit(bidir_fp, hw, req).chosen_mode != FitExecMode::PrefillDecode);

		ModelFootprint one_layer_fp = small_fp;
		one_layer_fp.n_layers = 1u;
		assert(plan_model_fit(one_layer_fp, hw, req).chosen_mode !=
		       FitExecMode::PrefillDecode);

		ModelFootprint whisper_fp = small_fp;
		whisper_fp.arch = ArchKind::Whisper;
		assert(plan_model_fit(whisper_fp, hw, req).chosen_mode !=
		       FitExecMode::PrefillDecode);
	}

	/* 13. format_fit_plan_json emits resolved_pd_min_prompt_tokens. */
	{
		FitRequest req;
		req.policy = AutoPolicy::PrefillFirst;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 600.0;
		req.calibration.metal_mem_bw_gbps = 800.0;
		req.calibration.pd_min_prompt_tokens = 384u;
		const FitPlan p = plan_model_fit(small_fp, hw, req);
		const std::string json = format_fit_plan_json(small_fp, hw, p);
		JsonValue j;
		std::string jerr;
		assert(json_parse(json, j, &jerr) == 0 && j.is_object());
		assert(j.find("resolved_pd_min_prompt_tokens") &&
		       j.find("resolved_pd_min_prompt_tokens")->as_int(0) == 384);
	}

	/* 14. CLI flag parsing, CINDER_AUTO_DISAGG env var, --no-auto-disagg, and
	 *     build_engine_fit_request forwarding. */
	{
		EngineOptions opts;
		setenv("CINDER_AUTO_DISAGG", "1", 1);
		cli::apply_engine_env_defaults(opts);
		unsetenv("CINDER_AUTO_DISAGG");
		assert(opts.allow_auto_disagg);

		cli::EngineCliState st;
		char a0[] = "cinder-serve";
		char a1[] = "--auto-policy", a2[] = "prefill-first";
		char a3[] = "--no-auto-disagg";
		char a4[] = "--auto-disagg";
		char *argv[] = {a0, a1, a2, a3, a4};
		int idx = 1;
		assert(cli::try_parse_engine_flag(5, argv, idx, opts, st) == 1);
		assert(opts.auto_policy == AutoPolicy::PrefillFirst);
		idx = 3;
		assert(cli::try_parse_engine_flag(5, argv, idx, opts, st) == 1);
		assert(!opts.allow_auto_disagg);
		idx = 4;
		assert(cli::try_parse_engine_flag(5, argv, idx, opts, st) == 1);
		assert(opts.allow_auto_disagg);

		const FakeStore store = make_target_store();
		const ModelConfig cfg = make_target_cfg();
		FitRequest built;
		std::string berr;
		assert(build_engine_fit_request(opts, store, cfg, built, &berr) == 0);
		assert(built.policy == AutoPolicy::PrefillFirst);
		assert(built.allow_auto_disagg);
	}

	std::printf("  [PASS] Calibration-aware auto PrefillDecode/PrefillAccel and PrefillFirst "
	            "policy\n");
}

void test_cuda_and_multidev_fit(const std::string &mock_cuda_path)
{
	/* 1. Enum names, policy parsing (cuda-first & egpu-first alias), and ABI match. */
	{
		AutoPolicy p = AutoPolicy::HipFirst;
		assert(parse_auto_policy("cuda-first", p) && p == AutoPolicy::CudaFirst);
		assert(std::string(auto_policy_name(AutoPolicy::CudaFirst)) == "cuda-first");
		assert(parse_auto_policy("egpu-first", p) && p == AutoPolicy::HipFirst);
		assert(std::string(fit_exec_mode_name(FitExecMode::SingleCuda)) == "single-cuda");
		assert(std::string(fit_gpu_choice_name(FitGpuChoice::Cuda)) == "cuda");
		assert(static_cast<uint32_t>(FitExecMode::SingleCuda) == 7u);
		assert(static_cast<uint32_t>(FitGpuChoice::Cuda) == 3u);
	}

	/* 2. normalize_hardware_profile bidirectional sync & enforce_single_egpu_gate. */
	{
		HardwareProfile hw;
		hw.host_ram_bytes = 64ull * kGiB;
		hw.metal_working_set_bytes = 48ull * kGiB;
		hw.hip_available = true;
		hw.hip_vram_total_bytes = 32ull * kGiB;
		hw.hip_vram_free_bytes = 31ull * kGiB;
		hw.cuda_available = true;
		hw.cuda_vram_total_bytes = 24ull * kGiB;
		hw.cuda_vram_free_bytes = 23ull * kGiB;
		normalize_hardware_profile(hw);
		assert(hw.external_gpus.size() == 2u);
		assert(hw.external_gpus[0].id == "hip:0" && hw.external_gpus[0].online);
		assert(hw.external_gpus[1].id == "cuda:0" && hw.external_gpus[1].online);

		/* Single-eGPU gate keeps HIP under HipFirst and CUDA under CudaFirst. */
		HardwareProfile hw_hip_pref = hw;
		enforce_single_egpu_gate(hw_hip_pref, AutoPolicy::HipFirst,
		                         /*allow_multi_egpu=*/false);
		assert(hw_hip_pref.hip_available && !hw_hip_pref.cuda_available);

		HardwareProfile hw_cuda_pref = hw;
		enforce_single_egpu_gate(hw_cuda_pref, AutoPolicy::CudaFirst,
		                         /*allow_multi_egpu=*/false);
		assert(!hw_cuda_pref.hip_available && hw_cuda_pref.cuda_available);

		/* Multi-eGPU opt-in preserves both. */
		HardwareProfile hw_multi = hw;
		enforce_single_egpu_gate(hw_multi, AutoPolicy::HipFirst, /*allow_multi_egpu=*/true);
		assert(hw_multi.hip_available && hw_multi.cuda_available);
	}

	const ModelFootprint small_fp = make_dense(/*weight_gib=*/10u, /*layers=*/32u);
	const ModelFootprint big_fp = make_dense(/*weight_gib=*/30u, /*layers=*/64u);

	HardwareProfile cuda_only;
	cuda_only.host_ram_bytes = 64ull * kGiB;
	cuda_only.metal_working_set_bytes = 48ull * kGiB;
	cuda_only.cuda_available = true;
	cuda_only.cuda_vram_total_bytes = 24ull * kGiB;
	cuda_only.cuda_vram_free_bytes = 23ull * kGiB;

	/* 3. Explicit SingleCuda fits small model, rejects oversized, and rejects Metal+CUDA splits. */
	{
		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::SingleCuda;
		const FitPlan p_ok = plan_model_fit(small_fp, cuda_only, req);
		assert(p_ok.fits);
		assert(p_ok.chosen_mode == FitExecMode::SingleCuda);
		assert(p_ok.first_gpu == FitGpuChoice::Cuda);
		assert(p_ok.first_device_id == "cuda:0");
		assert(p_ok.cuda_bytes > 0u && p_ok.metal_bytes == 0u && p_ok.hip_bytes == 0u);
		assert(p_ok.cuda_budget_bytes > 0u);
		assert(fit_request_needs_cuda(req) && !fit_request_needs_hip(req));

		const FitPlan p_oom = plan_model_fit(big_fp, cuda_only, req);
		assert(!p_oom.fits);

		/* Unsupported Metal + CUDA LayerSplit / PrefillDecode rejected cleanly. */
		FitRequest split_req;
		split_req.mode_explicit = true;
		split_req.explicit_mode = FitExecMode::LayerSplit;
		split_req.has_first_gpu = true;
		split_req.first_gpu = FitGpuChoice::Cuda;
		split_req.has_second_gpu = true;
		split_req.second_gpu = FitGpuChoice::Metal;
		const FitPlan p_split = plan_model_fit(big_fp, cuda_only, split_req);
		assert(!p_split.fits);
		assert(p_split.reason.find("single-cuda mode only") != std::string::npos);

		/* MoE expert cache fallback on SingleCuda. */
		const ModelFootprint moe_fp = make_moe(/*trunk_gib=*/4u, /*exp_gib=*/32u, 24u, 64u);
		const FitPlan p_moe = plan_model_fit(moe_fp, cuda_only, req);
		assert(p_moe.fits);
		assert(p_moe.chosen_mode == FitExecMode::SingleCuda);
		assert(p_moe.moe_cache_enabled && p_moe.moe_cache_slots > 0u);
	}

	/* 4. Auto policies on CUDA-only and HIP+CUDA hosts. */
	{
		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		const FitPlan p_hip_first_small = plan_model_fit(small_fp, cuda_only, req);
		assert(p_hip_first_small.fits &&
		       p_hip_first_small.chosen_mode == FitExecMode::SingleCuda);
		assert(p_hip_first_small.first_device_id == "cuda:0");

		/* Oversized for 24 GiB CUDA falls back cleanly to SingleMetal (no unsupported split). */
		const FitPlan p_hip_first_big = plan_model_fit(big_fp, cuda_only, req);
		assert(p_hip_first_big.fits &&
		       p_hip_first_big.chosen_mode == FitExecMode::SingleMetal);
		assert(p_hip_first_big.first_device_id == "metal");
		assert(p_hip_first_big.reason.find("[macrdnad offline]") == std::string::npos);

		/* MetalOnly never selects CUDA. */
		req.policy = AutoPolicy::MetalOnly;
		assert(!fit_request_needs_cuda(req));
		const FitPlan p_mo = plan_model_fit(small_fp, cuda_only, req);
		assert(p_mo.fits && p_mo.chosen_mode == FitExecMode::SingleMetal);

		/* CudaFirst selects CUDA even when HIP is also present; MetalFirst uses Metal first. */
		HardwareProfile both = cuda_only;
		both.hip_available = true;
		both.hip_vram_total_bytes = 32ull * kGiB;
		both.hip_vram_free_bytes = 31ull * kGiB;

		req.policy = AutoPolicy::CudaFirst;
		const FitPlan p_cf = plan_model_fit(small_fp, both, req);
		assert(p_cf.fits && p_cf.chosen_mode == FitExecMode::SingleCuda);
		assert(p_cf.first_device_id == "cuda:0");

		req.policy = AutoPolicy::MetalFirst;
		const FitPlan p_mf = plan_model_fit(small_fp, cuda_only, req);
		assert(p_mf.fits && p_mf.chosen_mode == FitExecMode::SingleMetal);
	}

	/* 5. Multi-device preferred_device_id targeting ("hip:1" and offline rejection). */
	{
		HardwareProfile multi;
		multi.host_ram_bytes = 64ull * kGiB;
		multi.metal_working_set_bytes = 48ull * kGiB;
		ExternalGpuInfo h0;
		h0.id = "hip:0";
		h0.kind = FitGpuChoice::Hip;
		h0.device_index = 0u;
		h0.online = true;
		h0.vram_total_bytes = 16ull * kGiB;
		h0.vram_free_bytes = 15ull * kGiB;
		ExternalGpuInfo h1;
		h1.id = "hip:1";
		h1.kind = FitGpuChoice::Hip;
		h1.device_index = 1u;
		h1.online = true;
		h1.vram_total_bytes = 32ull * kGiB;
		h1.vram_free_bytes = 31ull * kGiB;
		multi.external_gpus = {h0, h1};

		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		req.preferred_device_id = "hip:1";
		const ModelFootprint med_fp = make_dense(/*weight_gib=*/20u, /*layers=*/32u);
		const FitPlan p_h1 = plan_model_fit(med_fp, multi, req);
		assert(p_h1.fits && p_h1.chosen_mode == FitExecMode::SingleHip);
		assert(p_h1.first_device_id == "hip:1");

		req.preferred_device_id = "cuda:0";
		const FitPlan p_off = plan_model_fit(small_fp, multi, req);
		assert(!p_off.fits &&
		       p_off.reason.find("offline or unavailable") != std::string::npos);
	}

	/* 6. JSON formatting emits cuda_bytes, first_device_id, and hardware.external_gpus[]. */
	{
		FitRequest req;
		req.policy = AutoPolicy::CudaFirst;
		const FitPlan p = plan_model_fit(small_fp, cuda_only, req);
		const std::string jtxt = format_fit_plan_json(small_fp, cuda_only, p);
		JsonValue j;
		std::string jerr;
		assert(json_parse(jtxt, j, &jerr) == 0 && j.is_object());
		assert(j.find("mode") && j.find("mode")->as_string() == "single-cuda");
		assert(j.find("first_device_id") &&
		       j.find("first_device_id")->as_string() == "cuda:0");
		assert(j.find("cuda_bytes") && j.find("cuda_bytes")->as_int(0) > 0);
		const JsonValue *hwo = j.find("hardware");
		assert(hwo && hwo->find("cuda_available") &&
		       hwo->find("cuda_available")->as_bool(false));
		assert(hwo->find("external_gpus") && hwo->find("external_gpus")->is_array() &&
		       hwo->find("external_gpus")->as_array().size() == 1u);
	}

	/* 7. Zero-link probe_cuda_devices(): missing library -> -ENOENT; mock dylib -> cuda:0. */
	{
		std::vector<ExternalGpuInfo> missing;
		assert(probe_cuda_devices(missing, "/nonexistent/libcuda.dylib") == -ENOENT);
		assert(missing.empty());

		std::string mp = mock_cuda_path;
		if (mp.empty()) {
#if defined(__SANITIZE_ADDRESS__)
			mp = "./build/asan/test_mock_cuda.dylib";
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
			mp = "./build/asan/test_mock_cuda.dylib";
#else
			mp = "./build/test_mock_cuda.dylib";
#endif
#else
			mp = "./build/test_mock_cuda.dylib";
#endif
		}
		assert(std::filesystem::exists(mp));
		void *dl = ::dlopen(mp.c_str(), RTLD_LAZY | RTLD_LOCAL);
		assert(dl != nullptr);
		auto reset_fn = reinterpret_cast<void (*)()>(::dlsym(dl, "mock_cuda_reset_state"));
		auto state_fn = reinterpret_cast<mock_cuda_state *(*)()>(
			::dlsym(dl, "mock_cuda_get_state"));
		assert(reset_fn && state_fn);
		reset_fn();
		mock_cuda_state *st = state_fn();
		st->device_count = 2;
		st->total_vram_bytes = 24ull * kGiB;

		std::vector<ExternalGpuInfo> probed;
		const int rc = probe_cuda_devices(probed, mp);
		assert(rc == 0 && probed.size() == 2u);
		assert(probed[0].id == "cuda:0" && probed[0].kind == FitGpuChoice::Cuda &&
		       probed[0].online && probed[0].vram_total_bytes == 24ull * kGiB &&
		       probed[0].name == "Mock NVIDIA GeForce RTX 3090");
		assert(probed[1].id == "cuda:1" && probed[1].device_index == 1u &&
		       probed[1].online);
		/* Calling probe_cuda_devices() a second time uses cached API without teardown races. */
		std::vector<ExternalGpuInfo> probed2;
		assert(probe_cuda_devices(probed2, mp) == 0 && probed2.size() == 2u);
		reset_fn();
	}

	/* 8. Multi-GPU default device ID stays hip:0 / cuda:0 (never overwritten by device 1). */
	{
		HardwareProfile hw;
		hw.host_ram_bytes = 64ull * kGiB;
		hw.metal_working_set_bytes = 48ull * kGiB;
		ExternalGpuInfo h0, h1;
		h0.id = "hip:0";
		h0.kind = FitGpuChoice::Hip;
		h0.device_index = 0u;
		h0.online = true;
		h0.vram_total_bytes = 32ull * kGiB;
		h0.vram_free_bytes = 31ull * kGiB;
		h1.id = "hip:1";
		h1.kind = FitGpuChoice::Hip;
		h1.device_index = 1u;
		h1.online = true;
		h1.vram_total_bytes = 16ull * kGiB;
		h1.vram_free_bytes = 15ull * kGiB;
		hw.external_gpus = {h0, h1};
		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		const FitPlan p = plan_model_fit(make_dense(8u), hw, req);
		assert(p.fits && p.chosen_mode == FitExecMode::SingleHip &&
		       p.first_device_id == "hip:0");
	}

	/* 9. Audio/TTS architectures reject explicit SingleCuda and skip CUDA in auto mode;
	 *    bidirectional encoders still allow SingleCuda. */
	{
		HardwareProfile hw;
		hw.host_ram_bytes = 64ull * kGiB;
		hw.metal_working_set_bytes = 48ull * kGiB;
		hw.cuda_available = true;
		hw.cuda_vram_total_bytes = 24ull * kGiB;
		hw.cuda_vram_free_bytes = 23ull * kGiB;

		for (ArchKind arch : {ArchKind::Whisper, ArchKind::Parakeet, ArchKind::Qwen3Tts,
		                      ArchKind::Kokoro}) {
			ModelFootprint afp = make_dense(2u);
			afp.arch = arch;
			FitRequest exp_req;
			exp_req.mode_explicit = true;
			exp_req.explicit_mode = FitExecMode::SingleCuda;
			assert(!plan_model_fit(afp, hw, exp_req).fits);

			FitRequest auto_req;
			auto_req.policy = AutoPolicy::CudaFirst;
			const FitPlan ap = plan_model_fit(afp, hw, auto_req);
			assert(ap.fits && ap.chosen_mode == FitExecMode::SingleMetal);

			/* When too large for Metal, auto diagnostic must NOT cite untried CUDA. */
			ModelFootprint big_afp = make_dense(60u);
			big_afp.arch = arch;
			const FitPlan big_ap = plan_model_fit(big_afp, hw, auto_req);
			assert(!big_ap.fits);
			assert(big_ap.reason.find("CUDA") == std::string::npos);
		}

		ModelFootprint bfp = make_dense(1u);
		bfp.bidirectional = true;
		FitRequest breq;
		breq.mode_explicit = true;
		breq.explicit_mode = FitExecMode::SingleCuda;
		assert(plan_model_fit(bfp, hw, breq).fits);
	}

	/* 10. normalize_hardware_profile() preserves legacy scalar override for missing kind;
	 *     CudaFirst tries SingleCuda ahead of allow_auto_disagg; speculative-on-CUDA gates
	 *     on spec_cuda_supported; preferred_device_id edge cases. */
	{
		HardwareProfile hw = make_mac64_r9700();
		normalize_hardware_profile(hw); /* populates external_gpus with hip:0 */
		hw.cuda_available = true;
		hw.cuda_vram_total_bytes = 24ull * kGiB;
		hw.cuda_vram_free_bytes = 23ull * kGiB;
		normalize_hardware_profile(hw);
		assert(hw.hip_available && hw.cuda_available && hw.external_gpus.size() == 2u);

		/* CudaFirst with allow_auto_disagg still picks SingleCuda when it fits. */
		FitRequest cf_req;
		cf_req.policy = AutoPolicy::CudaFirst;
		cf_req.allow_auto_disagg = true;
		const FitPlan cfp = plan_model_fit(make_dense(6u), hw, cf_req);
		assert(cfp.fits && cfp.chosen_mode == FitExecMode::SingleCuda);

		/* Speculative on CUDA: unsupported when spec_cuda_supported == false, fits when true. */
		FitRequest sp_req;
		sp_req.mode_explicit = true;
		sp_req.explicit_mode = FitExecMode::Speculative;
		sp_req.has_first_gpu = true;
		sp_req.first_gpu = FitGpuChoice::Cuda;
		sp_req.has_second_gpu = true;
		sp_req.second_gpu = FitGpuChoice::Cuda;
		sp_req.spec_draft_sized = true;
		sp_req.spec_cuda_supported = false;
		assert(!plan_model_fit(make_dense(6u), hw, sp_req).fits);
		sp_req.spec_cuda_supported = true;
		assert(plan_model_fit(make_dense(6u), hw, sp_req).fits);

		/* preferred_device_id edge cases: metal (no false offline tag), cpu, and unknown. */
		FitRequest pm_req;
		pm_req.policy = AutoPolicy::HipFirst;
		pm_req.preferred_device_id = "metal";
		const FitPlan pmp = plan_model_fit(make_dense(4u), hw, pm_req);
		assert(pmp.fits && pmp.chosen_mode == FitExecMode::SingleMetal &&
		       pmp.reason.find("offline") == std::string::npos);

		FitRequest pc_req;
		pc_req.preferred_device_id = "cpu";
		const FitPlan pcp = plan_model_fit(make_dense(4u), hw, pc_req);
		assert(pcp.fits && pcp.chosen_mode == FitExecMode::SingleCpu);

		FitRequest pbad_req;
		pbad_req.preferred_device_id = "gpu:0";
		assert(!plan_model_fit(make_dense(4u), hw, pbad_req).fits);

		/* Speculative eagle3 on CUDA does not require macrdnad. */
		assert(!cinder::cli::engine_args_require_hip(
			{"--mode", "speculative", "--draft-mode", "eagle3", "--draft-gpu", "cuda",
		         "--target-gpu", "cuda"}));
	}

	std::printf("  [PASS] SingleCuda, ExternalGpuInfo, single-eGPU gate, and CUDA probe\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	const std::string mock_cuda_path = (argc > 1 && argv[1]) ? argv[1] : "";
	test_policy_parse();
	test_hip_first_selection();
	test_metal_first_and_unified_first_and_metal_only();
	test_pinned_spillover_and_explicit_shortfall();
	test_json_and_text_formatting();
	test_cli_auto_mode_and_daemon_check();
	test_round1_regressions();
	test_speculative_drafter_sizing();
	test_kv_and_recurrent_state_compression_cli_and_fit();
	test_moe_expert_cache_fit_and_cli();
	test_auto_disagg_and_prefill_first();
	test_cuda_and_multidev_fit(mock_cuda_path);
	std::printf("[PASS] test_model_fit: all auto-fit and placement policy checks passed\n");
	return 0;
}
