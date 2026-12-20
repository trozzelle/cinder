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
#include "engine_config.h"
#include "gguf.h"
#include "hip_runtime.h"
#include "mock_cuda.h"
#include "model_fit.h"
#include "model_memory_geometry.h"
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
#include <type_traits>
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
	void add_2d(const std::string &name, uint64_t d0, uint64_t d1, uint64_t nbytes)
	{
		TensorView tv;
		tv.name = name;
		tv.ndims = 2u;
		tv.dims[0] = d0;
		tv.dims[1] = d1;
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
	static_assert(std::is_same_v<FitExecMode, ExecMode>);

	AutoPolicy p = AutoPolicy::MetalOnly;
	assert(parse_auto_policy("hip-first", p) && p == AutoPolicy::HipFirst);
	assert(parse_auto_policy("egpu-first", p) && p == AutoPolicy::HipFirst);
	assert(parse_auto_policy("metal-first", p) && p == AutoPolicy::MetalFirst);
	assert(parse_auto_policy("unified-first", p) && p == AutoPolicy::UnifiedFirst);
	assert(parse_auto_policy("metal-only", p) && p == AutoPolicy::MetalOnly);
	assert(parse_auto_policy("prefill-first", p) && p == AutoPolicy::PrefillFirst);
	assert(!parse_auto_policy("invalid", p));
	assert(std::string(auto_policy_name(AutoPolicy::HipFirst)) == "hip-first");
	assert(std::string(auto_policy_name(AutoPolicy::MetalFirst)) == "metal-first");
	assert(std::string(auto_policy_name(AutoPolicy::UnifiedFirst)) == "unified-first");
	assert(std::string(auto_policy_name(AutoPolicy::MetalOnly)) == "metal-only");
	assert(std::string(auto_policy_name(AutoPolicy::PrefillFirst)) == "prefill-first");

	ExecMode m = ExecMode::SingleCpu;
	assert(parse_exec_mode("single-cuda", m) && m == ExecMode::SingleCuda);
	assert(std::string(exec_mode_name(ExecMode::SingleCuda)) == "single-cuda");
	assert(std::string(fit_exec_mode_name(FitExecMode::SingleCuda)) == "single-cuda");
	assert(parse_exec_mode("prefill-accel", m) && m == ExecMode::PrefillAccel);

	KvCacheType kv = KvCacheType::F16;
	assert(parse_kv_cache_type("fp8", kv) && kv == KvCacheType::F8_E4M3);
	assert(parse_kv_cache_type("tq4", kv) && kv == KvCacheType::TQ4);
	assert(parse_kv_cache_type("tq3", kv) && kv == KvCacheType::TQ3);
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
	assert(p2.first_gpu == GpuChoice::Metal);
	assert(p2.second_gpu == GpuChoice::Hip);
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
		req.first_gpu = GpuChoice::Metal;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Cpu;
		req.split_layer    = 12u;
		const FitPlan plan = plan_model_fit(fp, hw, req);
		assert(plan.fits);
		assert(plan.chosen_mode == FitExecMode::LayerSplit);
		assert(plan.first_gpu == GpuChoice::Metal && plan.second_gpu == GpuChoice::Cpu);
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
		req.first_gpu = GpuChoice::Metal;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Metal;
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
		req1.first_gpu = GpuChoice::Hip;
		req1.has_second_gpu = true;
		req1.second_gpu = GpuChoice::Metal;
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
		req.first_gpu = GpuChoice::Hip;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Metal;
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
		req.first_gpu = GpuChoice::Hip;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Hip;
		const FitPlan base = plan_model_fit(fp, hw, req);
		assert(base.fits);
		assert(base.chosen_mode == FitExecMode::Speculative);
		assert(base.first_gpu == GpuChoice::Hip && base.second_gpu == GpuChoice::Hip);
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

	/* 4c. Explicit expert_ratio uses lround matching DualGpuEngine::init placement. */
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
		assert(plan.first_gpu == GpuChoice::Hip && plan.second_gpu == GpuChoice::Metal);
		assert(plan.hip_bytes >= fp.total_weight_bytes);
		assert(plan.metal_bytes >= req.spec_draft_fixed_bytes && plan.metal_bytes < fp.total_weight_bytes);
		assert(plan.resolved_context_len >= 2048u);

		/* Requiring the full target on the draft GPU (an unsized drafter) cannot fit there. */
		FitRequest unsized       = req;
		unsized.spec_draft_sized = false;
		assert(!plan_for(unsized, fp).fits);

		/* An embedded MTP block on the target GPU shares the target's weights (0 fixed
		 * bytes on non-DSA models) but still allocates its dedicated one-slot FP16 MTP KV
		 * cache (contiguous, not block-rounded). */
		FitRequest same;
		assert(build_engine_fit_request(make_spec_opts(DraftMode::Mtp, GpuChoice::Hip, GpuChoice::Hip), store,
						cfg, same, &err) == 0);
		assert(same.spec_draft_sized && !same.spec_draft_kv_paged &&
		       same.spec_draft_fixed_bytes == 0u &&
		       same.spec_draft_kv_bytes_per_token == 2ull * 8u * 128u * sizeof(uint16_t));

		/* GLM-5 DSA MTP geometry includes the 2-row pooled tail upper bound. */
		ModelConfig dsa_cfg = cfg;
		dsa_cfg.arch = ArchKind::Glm5Next;
		dsa_cfg.mla.kv_lora_rank = 512u;
		dsa_cfg.mla.qk_rope_head_dim = 64u;
		dsa_cfg.glm5.dsa.head_dim = 64u;
		dsa_cfg.glm5.dsa.kpool = 16u;
		const MtpStateGeometry dsa_geom = estimate_mtp_state_geometry(dsa_cfg);
		dsa_cfg.mla.qk_nope_head_dim = 128u;
		dsa_cfg.mla.v_head_dim = 128u;
		assert(dsa_geom.fixed_tail_bytes == 2ull * 64u * sizeof(float));
		assert(dsa_geom.kv_bytes_per_token >
		       static_cast<uint64_t>(dsa_cfg.mla.kv_row_elems()) * sizeof(uint16_t));
		const uint64_t kvb_metal =
			estimate_mtp_mla_dense_kvb_bytes(dsa_cfg, /*fp32_resident=*/false);
		const uint64_t kvb_hip =
			estimate_mtp_mla_dense_kvb_bytes(dsa_cfg, /*fp32_resident=*/true);
		assert(kvb_metal > 0u && kvb_hip == 2ull * kvb_metal);

		/* Unaligned context length: contiguous MTP charges exact ctx tokens, whereas paged
		 * External draft KV rounds up to physical kKvBlockSize (16-token) blocks. */
		FitRequest mtp_unaligned = same;
		mtp_unaligned.requested_context_len = 2050u;
		FitRequest ext_unaligned = same;
		ext_unaligned.spec_draft_kv_paged = true;
		ext_unaligned.requested_context_len = 2050u;
		const FitPlan p_mtp = plan_for(mtp_unaligned, fp);
		const FitPlan p_ext = plan_for(ext_unaligned, fp);
		assert(p_mtp.fits && p_ext.fits);
		assert(p_ext.hip_bytes - p_mtp.hip_bytes ==
		       (2064ull - 2050ull) * same.spec_draft_kv_bytes_per_token);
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

		/* Shared standalone drafter estimator matches build_engine_fit_request() and scales
		 * launch-width scratch/SWA state when prefill_chunk grows. */
		FitRequest standalone_req{};
		assert(inspect_standalone_spec_drafter_fit(o, "", standalone_req, &err) == 0);
		assert(standalone_req.spec_draft_sized);
		assert(standalone_req.spec_draft_fixed_bytes == req.spec_draft_fixed_bytes);
		assert(standalone_req.spec_draft_kv_bytes_per_token ==
		       req.spec_draft_kv_bytes_per_token);

		EngineOptions o_wide = o;
		o_wide.prefill_chunk = 2048u;
		FitRequest wide_req{};
		assert(inspect_standalone_spec_drafter_fit(o_wide, "", wide_req, &err) == 0);
		assert(wide_req.spec_draft_fixed_bytes > standalone_req.spec_draft_fixed_bytes);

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
		assert(p.first_gpu == GpuChoice::Hip);
		assert(p.second_gpu == GpuChoice::Metal);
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
		assert(p.first_gpu == GpuChoice::Metal);
		assert(p.second_gpu == GpuChoice::Hip);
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
		assert(p_big_pa.first_gpu == GpuChoice::Hip);
		assert(p_big_pa.second_gpu == GpuChoice::Metal);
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
		assert(p_small.first_gpu == GpuChoice::Hip);
		assert(p_small.second_gpu == GpuChoice::Metal);

		const FitPlan p_big = plan_model_fit(big_fp, hw, req);
		assert(p_big.fits);
		assert(p_big.chosen_mode == FitExecMode::PrefillAccel);
		assert(p_big.first_gpu == GpuChoice::Hip);
		assert(p_big.second_gpu == GpuChoice::Metal);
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
		assert(p.first_gpu == GpuChoice::Hip);
		assert(p.second_gpu == GpuChoice::Metal);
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
		assert(p_hip_win.first_gpu == GpuChoice::Hip &&
		       p_hip_win.second_gpu == GpuChoice::Metal);

		req.calibration.hip_peak_gflops = 20000.0;
		req.calibration.metal_peak_gflops = 45000.0;
		const FitPlan p_metal_win = plan_model_fit(small_fp, hw, req);
		assert(p_metal_win.fits && p_metal_win.chosen_mode == FitExecMode::PrefillDecode);
		assert(p_metal_win.first_gpu == GpuChoice::Metal &&
		       p_metal_win.second_gpu == GpuChoice::Hip);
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

void test_layer_split_asymmetric_swa_full_pricing()
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma;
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

	FakeStore store;
	const uint64_t layer_w = 512ull * kMiB;
	const uint64_t embed_w = 512ull * kMiB;
	const uint64_t head_w = 512ull * kMiB;
	store.add("token_embd.weight", embed_w);
	store.add("output.weight", head_w);
	for (uint32_t l = 0u; l < cfg.n_layers; ++l)
		store.add("blk." + std::to_string(l) + ".attn_q.weight", layer_w);

	ModelFootprint fp{};
	assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16, fp) ==
	       0);

	const HardwareProfile hw = make_mac64_r9700(/*hip_online=*/true);
	for (uint32_t req_chunk : {0u, 256u}) {
		const uint32_t eff_chunk = (req_chunk > 0u) ? req_chunk : kDefaultPrefillChunk;
		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::LayerSplit;
		req.has_first_gpu = true;
		req.first_gpu = GpuChoice::Hip;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Metal;
		req.split_layer = 5u;
		req.requested_context_len = 32768u;
		req.max_batch_size = 2u;
		req.prefill_chunk = req_chunk;

		const FitPlan p = plan_model_fit(fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::LayerSplit);
		assert(p.split_layer == 5u);

		const PartitionStateEstimate s1 = estimate_partition_state_bytes(
			cfg, 0u, 5u, 32768u, eff_chunk, 2u, 2u, 1u, KvCacheType::F16,
			KvCacheType::F16, RecurrentStateFormat::Fp32);
		const PartitionStateEstimate s2 = estimate_partition_state_bytes(
			cfg, 5u, 12u, 32768u, eff_chunk, 2u, 2u, 1u, KvCacheType::F16,
			KvCacheType::F16, RecurrentStateFormat::Fp32);
		assert(s1.kv_bytes_per_token == 0u);

		EngineOptions eff_opts{};
		eff_opts.prefill_chunk = eff_chunk;
		eff_opts.max_batch_size = 2u;
		const uint64_t scratch_hip = estimate_partition_scratch_bytes(
			cfg, eff_opts, /*experts_only=*/false, /*has_head=*/false, 32768u);
		const uint64_t scratch_metal = estimate_partition_scratch_bytes(
			cfg, eff_opts, /*experts_only=*/false, /*has_head=*/true, 32768u);
		const uint64_t embed_est = (embed_w + head_w) / 2u;
		const uint64_t head_est = (embed_w + head_w) - embed_est;
		const uint64_t expected_hip =
			embed_est + 5ull * layer_w + s1.total_bytes(32768u, 2u) + scratch_hip;
		const uint64_t expected_metal =
			head_est + 7ull * layer_w + s2.total_bytes(32768u, 2u) + scratch_metal;
		assert(p.hip_bytes == expected_hip);
		assert(p.metal_bytes == expected_metal);
	}

	std::printf("  [PASS] LayerSplit asymmetric 5:1 SWA/Full ownership pricing\n");
}

void test_audio_vlm_single_hip_charges_hip()
{
	HardwareProfile hw = make_mac64_r9700(/*hip_online=*/true);

	/* 1. Direct footprint construction with separate audio_vlm_bytes. */
	{
		ModelFootprint fp = make_dense(/*weight_gib=*/8u, /*layers=*/32u);
		fp.has_audio_vlm = true;
		fp.audio_vlm_bytes = 512ull * kMiB;

		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::SingleHip;
		req.requested_context_len = 4096u;
		req.vision_gpu = VisionGpuChoice::Auto;

		const FitPlan p_hip = plan_model_fit(fp, hw, req);
		assert(p_hip.fits);
		assert(p_hip.chosen_mode == FitExecMode::SingleHip);
		assert(p_hip.metal_bytes == 0u);

		ModelFootprint text_only = fp;
		text_only.has_audio_vlm = false;
		text_only.audio_vlm_bytes = 0u;
		const FitPlan p_text = plan_model_fit(text_only, hw, req);
		assert(p_text.fits);
		assert(p_hip.hip_bytes == p_text.hip_bytes + fp.audio_vlm_bytes);
	}

	/* 2. inspect_model_footprint_store keeps audio_vlm_bytes separate from vision_bytes. */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Gemma4;
		cfg.n_layers = 4u;
		cfg.d_model = 1024u;
		cfg.n_heads = 8u;
		cfg.n_kv_heads = 4u;
		cfg.head_dim = 128u;
		cfg.max_seq_len = 8192u;
		cfg.audio_vlm.arch = AudioVlmArch::Gemma4Conformer;
		cfg.audio_vlm.out_hidden_size = 1024u;

		FakeStore store;
		store.add("token_embd.weight", 64ull * kMiB);
		for (uint32_t l = 0u; l < 4u; ++l)
			store.add("blk." + std::to_string(l) + ".attn_q.weight", 64ull * kMiB);
		store.add_2d("audio_vlm.enc.0.wq.weight", 1024u, 1024u, 2ull * 1024u * 1024u);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);
		assert(!fp.has_vision);
		assert(fp.vision_bytes == 0u);
		assert(fp.has_audio_vlm);
		assert(fp.audio_vlm_bytes == 2ull * 1024u * 1024u + 64ull * kMiB);
	}

	/* 3. Auto disagg solo-HIP short-circuit deducts audio_vlm_auto_bytes (boundary case). */
	{
		ModelFootprint fp = make_dense(/*weight_gib=*/20u, /*layers=*/32u);
		fp.has_audio_vlm = true;
		fp.audio_vlm_bytes = 4ull * kGiB;

		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		req.allow_auto_disagg = true;
		req.requested_context_len = 4096u;
		req.max_batch_size = 1u;
		req.vision_gpu = VisionGpuChoice::Auto;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 800.0;
		req.calibration.metal_mem_bw_gbps = 600.0;

		/*
		 * Text footprint (~20.8 GiB) fits R9700 budget (~23.5 GiB), while text + 4 GiB
		 * audio-VLM (~24.8 GiB) does not fit SingleHip. Solo short-circuit must check
		 * avail_hip_single so PrefillDecode (text prefill on HIP, decode + audio-VLM on
		 * Metal) is selected instead of falling through to LayerSplit/SingleMetal.
		 */
		const FitPlan p = plan_model_fit(fp, hw, req);
		assert(p.fits);
		assert(p.chosen_mode == FitExecMode::PrefillDecode);
		assert(p.first_gpu == GpuChoice::Hip);
		assert(p.second_gpu == GpuChoice::Metal);

		/* Failure diagnostic includes audio_vlm_auto_bytes when no placement fits. */
		HardwareProfile small_hw = hw;
		small_hw.metal_working_set_bytes = 20ull * kGiB;
		small_hw.hip_vram_total_bytes = 20ull * kGiB;
		ModelFootprint too_big = make_dense(/*weight_gib=*/32u, /*layers=*/32u);
		too_big.has_audio_vlm = true;
		too_big.audio_vlm_bytes = 4ull * kGiB;
		const FitPlan fail_p = plan_model_fit(too_big, small_hw, req);
		assert(!fail_p.fits);
		assert(fail_p.reason.find("audio-VLM") != std::string::npos);
	}

	std::printf("  [PASS] SingleHip Audio-VLM placement charges HIP (not Metal)\n");
}

void test_arch_descriptors()
{
	static_assert(kArchDescriptors.size() == 30u);

	struct ExpectedArch {
		ArchKind arch;
		const char *name;
	};
	const ExpectedArch kExpectedNames[] = {
		{ArchKind::Llama, "llama"},
		{ArchKind::Qwen2, "qwen2"},
		{ArchKind::Qwen3, "qwen3"},
		{ArchKind::Qwen35, "qwen35"},
		{ArchKind::Qwen35Moe, "qwen35moe"},
		{ArchKind::Qwen4Exp, "qwen4exp"},
		{ArchKind::Inkling2Loop, "inkling2_loop"},
		{ArchKind::DeepSeekMla, "deepseek2"},
		{ArchKind::Glm5Next, "glm5_next"},
		{ArchKind::Mistral, "mistral"},
		{ArchKind::Gemma, "gemma"},
		{ArchKind::Bert, "bert"},
		{ArchKind::ModernBert, "modernbert"},
		{ArchKind::Gemma3, "gemma3"},
		{ArchKind::Phi3, "phi3"},
		{ArchKind::GptOss, "gpt-oss"},
		{ArchKind::Whisper, "whisper"},
		{ArchKind::Llama4, "llama4"},
		{ArchKind::Gemma4, "gemma4"},
		{ArchKind::Qwen3Tts, "qwen3_tts"},
		{ArchKind::MiniMaxM2, "minimax_m2"},
		{ArchKind::Cohere, "cohere"},
		{ArchKind::Parakeet, "parakeet"},
		{ArchKind::Kokoro, "kokoro"},
		{ArchKind::OrpheusTts, "orpheus_tts"},
		{ArchKind::NemotronH, "nemotron_h"},
		{ArchKind::Lfm2, "lfm2"},
		{ArchKind::GraniteHybrid, "granitehybrid"},
		{ArchKind::Bamba, "bamba"},
		{ArchKind::Gemma3n, "gemma3n"},
	};
	assert(sizeof(kExpectedNames) / sizeof(kExpectedNames[0]) == kArchDescriptors.size());

	for (size_t i = 0u; i < kArchDescriptors.size(); ++i) {
		const ArchKind a = static_cast<ArchKind>(i);
		const ArchDescriptor &d = arch_descriptor(a);
		assert(d.arch == a);
		assert(kExpectedNames[i].arch == a);
		assert(d.canonical_name == kExpectedNames[i].name);
		assert(std::strcmp(fit_arch_name(a), kExpectedNames[i].name) == 0);

		const bool exp_modality = (a == ArchKind::Whisper || a == ArchKind::Parakeet ||
		                           a == ArchKind::Qwen3Tts || a == ArchKind::Kokoro);
		const bool exp_bidir =
			(a == ArchKind::Bert || a == ArchKind::ModernBert || a == ArchKind::Gemma3);
		const bool exp_dual = !exp_modality && !exp_bidir;
		const bool exp_prefill_accel = exp_dual && a != ArchKind::Inkling2Loop;
		const bool exp_disagg = exp_prefill_accel && a != ArchKind::OrpheusTts;
		const bool exp_moe_cache = exp_disagg && a != ArchKind::Glm5Next &&
		                           a != ArchKind::Qwen4Exp && a != ArchKind::NemotronH;

		assert(d.is_modality == exp_modality);
		assert(d.is_bidirectional_arch == exp_bidir);
		assert(d.supports_dual_gpu == exp_dual);
		assert(d.supports_prefill_accel == exp_prefill_accel);
		assert(d.supports_disagg == exp_disagg);
		assert(d.supports_moe_cache == exp_moe_cache);
	}

	const ArchDescriptor &unk = arch_descriptor(static_cast<ArchKind>(999u));
	assert(unk.canonical_name == "unknown");
	assert(!unk.is_modality && !unk.is_bidirectional_arch && !unk.supports_dual_gpu &&
	       !unk.supports_disagg && !unk.supports_prefill_accel && !unk.supports_moe_cache);
	assert(std::strcmp(fit_arch_name(static_cast<ArchKind>(999u)), "unknown") == 0);

	/* End-to-end fit gating matches descriptor flags. */
	const HardwareProfile hw = make_mac64_r9700(/*hip_online=*/true);
	for (ArchKind a :
	     {ArchKind::Bert, ArchKind::ModernBert, ArchKind::Gemma3, ArchKind::Whisper,
	      ArchKind::Parakeet, ArchKind::Qwen3Tts, ArchKind::Kokoro}) {
		ModelFootprint fp = make_dense(/*weight_gib=*/4u, /*layers=*/12u);
		fp.arch = a;
		fp.bidirectional = false;
		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::LayerSplit;
		const FitPlan p = plan_model_fit(fp, hw, req);
		assert(!p.fits);
		const char *expected_modes =
			arch_descriptor(a).is_modality
				? "support only single-cpu, single-metal, and single-hip"
				: "support only single-cpu, single-metal, single-hip, and "
				  "single-cuda";
		assert(p.reason.find(expected_modes) != std::string::npos);
	}

	{
		ModelFootprint fp = make_dense(/*weight_gib=*/28u, /*layers=*/32u);
		fp.arch = ArchKind::Inkling2Loop;
		FitRequest req;
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::PrefillAccel;
		assert(!plan_model_fit(fp, hw, req).fits);

		req.explicit_mode = FitExecMode::LayerSplit;
		assert(plan_model_fit(fp, hw, req).fits);
	}

	{
		ModelFootprint fp = make_dense(/*weight_gib=*/8u, /*layers=*/32u);
		fp.arch = ArchKind::OrpheusTts;
		FitRequest req;
		req.policy = AutoPolicy::HipFirst;
		req.allow_auto_disagg = true;
		req.max_batch_size = 4u;
		req.calibration.valid = true;
		req.calibration.hip_peak_gflops = 45000.0;
		req.calibration.metal_peak_gflops = 20000.0;
		req.calibration.hip_vram_bw_gbps = 800.0;
		req.calibration.metal_mem_bw_gbps = 600.0;
		const FitPlan auto_p = plan_model_fit(fp, hw, req);
		assert(auto_p.fits);
		assert(auto_p.chosen_mode != FitExecMode::PrefillDecode &&
		       auto_p.chosen_mode != FitExecMode::PrefillAccel);

		ModelFootprint small_fp = make_dense(/*weight_gib=*/4u, /*layers=*/16u);
		small_fp.arch = ArchKind::OrpheusTts;
		FitRequest pa_req;
		pa_req.mode_explicit = true;
		pa_req.explicit_mode = FitExecMode::PrefillAccel;
		pa_req.requested_context_len = 2048u;
		assert(plan_model_fit(small_fp, hw, pa_req).fits);
	}

	for (ArchKind a : {ArchKind::Glm5Next, ArchKind::Qwen4Exp, ArchKind::NemotronH,
	                   ArchKind::OrpheusTts, ArchKind::Inkling2Loop}) {
		ModelFootprint fp = make_moe(/*trunk_gib=*/10u, /*exp_gib=*/60u, /*layers=*/32u);
		fp.arch = a;
		fp.moe_cache_supported = true;
		FitRequest req;
		req.moe_cache_gb = 16.0f;
		req.requested_context_len = 2048u;
		const FitPlan p = plan_model_fit(fp, hw, req);
		assert(!p.fits);
	}

	std::printf("  [PASS] Declarative ArchDescriptor table and capability gating\n");
}

void test_physical_kv_pool_and_scratch_pricing()
{
	/* 1. Explicit kv_pool_tokens prices block-rounded physical KV rows rather than slots * ctx. */
	{
		ModelFootprint fp =
			make_dense(/*weight_gib=*/1u, /*layers=*/16u, /*max_ctx=*/4096u);
		fp.kv_bytes_per_token =
			65536u; /* 64 KiB/tok -> 512 rows = 32 MiB vs 2000 rows = 125 MiB */
		fp.shared_trunk_bytes = 64ull * kMiB;
		fp.per_layer_bytes.assign(16u, 60ull * kMiB);
		fp.runtime_overhead_bytes = 128ull * kMiB;

		HardwareProfile hw{};
		hw.metal_working_set_bytes =
			1400ull *
			kMiB; /* 90% = 1260 MiB: fits 512 rows (1184 MiB), rejects 2000 rows (1277 MiB) */

		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::SingleMetal;
		req.requested_context_len = 1000u;
		req.max_batch_size = 2u;
		req.kv_pool_tokens = 500u; /* ceil(500 / 16) * 16 = 512 physical rows */
		req.kv_pool_grow = false;

		const FitPlan plan = plan_model_fit(fp, hw, req);
		assert(plan.fits);
		const uint64_t expected_kv = 512ull * fp.kv_bytes_per_token;
		assert(plan.metal_bytes ==
		       fp.total_weight_bytes + fp.runtime_overhead_bytes + expected_kv);

		/* kv_pool_tokens == 0 preserves logical slots * ctx max-reservation safety. */
		FitRequest dyn_req = req;
		dyn_req.kv_pool_tokens = 0u;
		dyn_req.kv_pool_grow = true;
		assert(!plan_model_fit(fp, hw, dyn_req).fits);
	}

	/* 2. build_engine_fit_request propagates kv_pool_tokens and kv_pool_grow. */
	{
		const FakeStore store = make_target_store();
		const ModelConfig cfg = make_target_cfg();
		EngineOptions opts{};
		opts.mode = ExecMode::SingleMetal;
		opts.kv_pool_tokens = 768u;
		opts.kv_pool_grow = false;
		FitRequest req{};
		std::string err;
		assert(build_engine_fit_request(opts, store, cfg, req, &err) == 0);
		assert(req.kv_pool_tokens == 768u);
		assert(!req.kv_pool_grow);
	}

	/* 3. runtime_overhead_bytes uses estimate_partition_scratch_bytes (no hardcoded 512 MiB slack),
	 *    retaining 8 MiB SNAC scratch for OrpheusTts. */
	{
		ModelConfig base_cfg = make_target_cfg();
		base_cfg.arch = ArchKind::Llama;
		base_cfg.d_model = 2048u;
		base_cfg.n_heads = 16u;
		base_cfg.n_kv_heads = 4u;
		base_cfg.head_dim = 128u;
		base_cfg.vocab_size = 32000u;

		ModelConfig orpheus_cfg = base_cfg;
		orpheus_cfg.arch = ArchKind::OrpheusTts;

		FakeStore s;
		s.add("token_embd.weight", 64ull * kMiB);
		ModelFootprint fp_base{}, fp_orpheus{};
		assert(inspect_model_footprint_store(s, base_cfg, KvCacheType::F16,
		                                     KvCacheType::F16, fp_base) == 0);
		assert(inspect_model_footprint_store(s, orpheus_cfg, KvCacheType::F16,
		                                     KvCacheType::F16, fp_orpheus) == 0);
		const EngineOptions def_opts{};
		const uint64_t expected_scratch = estimate_partition_scratch_bytes(
			base_cfg, def_opts, /*experts_only=*/false, /*has_head=*/true,
			std::min(base_cfg.max_seq_len, 32768u));
		assert(fp_base.runtime_overhead_bytes == expected_scratch);
		assert(fp_orpheus.runtime_overhead_bytes == expected_scratch + 8ull * kMiB);
	}

	std::printf("  [PASS] physical kv_pool_tokens pricing and geometry-backed scratch\n");
}

void test_unaligned_auto_pool_block_rounding_boundary()
{
	ModelFootprint fp = make_dense(/*weight_gib=*/1u, /*layers=*/16u, /*max_ctx=*/4096u);
	fp.kv_bytes_per_token = 65536u; /* 64 KiB/tok */
	fp.shared_trunk_bytes = 64ull * kMiB;
	fp.per_layer_bytes.assign(16u, 60ull * kMiB);
	fp.runtime_overhead_bytes = 128ull * kMiB;

	/* Unaligned ctx=1000, slots=1: raw 1000 rows need 1152 MiB + 64000 KiB (< 1216 MiB),
	 * while KvBlockPool block ceiling (63 * 16 = 1008 rows) needs 1152 MiB + 64512 KiB. */
	const uint64_t fixed = fp.total_weight_bytes + fp.runtime_overhead_bytes;
	const uint64_t raw_need = fixed + 1000ull * fp.kv_bytes_per_token;
	const uint64_t block_need = fixed + 1008ull * fp.kv_bytes_per_token;
	assert(block_need > raw_need);

	HardwareProfile hw_too_tight{};
	hw_too_tight.metal_working_set_bytes =
		((raw_need + (block_need - raw_need) / 2ull) * 10ull + 8ull) / 9ull;
	assert(fit_resolve_metal_budget_bytes(0.0f, hw_too_tight.metal_working_set_bytes) >=
	       raw_need);
	assert(fit_resolve_metal_budget_bytes(0.0f, hw_too_tight.metal_working_set_bytes) <
	       block_need);

	HardwareProfile hw_exact{};
	hw_exact.metal_working_set_bytes = (block_need * 10ull + 8ull) / 9ull;
	assert(fit_resolve_metal_budget_bytes(0.0f, hw_exact.metal_working_set_bytes) >=
	       block_need);

	for (bool grow : {true, false}) {
		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::SingleMetal;
		req.requested_context_len = 1000u;
		req.max_batch_size = 1u;
		req.kv_pool_tokens = 0u;
		req.kv_pool_grow = grow;

		assert(!plan_model_fit(fp, hw_too_tight, req).fits);

		const FitPlan ok = plan_model_fit(fp, hw_exact, req);
		assert(ok.fits);
		assert(ok.metal_bytes == block_need);
	}

	std::printf(
		"  [PASS] unaligned context block-rounding boundary for kv_pool_grow=true/false\n");
}

void test_launch_config_scratch_parity()
{
	const HardwareProfile hw = make_mac64_r9700(/*hip_online=*/true);

	/* 1. Non-default prefill_chunk (2048), max_batch_size (8), and parallel_attn_ffn. */
	ModelConfig cfg{};
	cfg.arch = ArchKind::Cohere;
	cfg.n_layers = 4u;
	cfg.d_model = 2048u;
	cfg.d_ff = 4096u;
	cfg.n_heads = 16u;
	cfg.n_kv_heads = 4u;
	cfg.head_dim = 128u;
	cfg.vocab_size = 64000u;
	cfg.max_seq_len = 8192u;
	cfg.parallel_attn_ffn = false;
	cfg.layer_kinds.assign(4u, LayerKind::FullAttention);

	FakeStore store;
	store.add("token_embd.weight", 256ull * kMiB);
	store.add("output.weight", 256ull * kMiB);
	for (uint32_t l = 0u; l < cfg.n_layers; ++l)
		store.add("blk." + std::to_string(l) + ".attn_q.weight", 128ull * kMiB);

	ModelFootprint fp_seq{}, fp_par{};
	assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
	                                     fp_seq) == 0);
	cfg.parallel_attn_ffn = true;
	assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
	                                     fp_par) == 0);

	auto expected_single = [&](const ModelFootprint &fp, uint32_t ctx, uint32_t chunk,
	                           uint32_t slots) {
		EngineOptions eo{};
		eo.prefill_chunk = chunk;
		eo.max_batch_size = slots;
		const PartitionStateEstimate st = estimate_partition_state_bytes(
			fp.state_cfg, 0u, fp.n_layers, ctx, chunk, slots, slots, /*hist_slots=*/1u,
			KvCacheType::F16, KvCacheType::F16, RecurrentStateFormat::Fp32);
		const uint64_t sc = estimate_partition_scratch_bytes(
			fp.state_cfg, eo, /*experts_only=*/false, /*has_head=*/true, ctx);
		return fp.total_weight_bytes + st.total_bytes(ctx, slots) + sc;
	};

	FitRequest r_def{};
	r_def.mode_explicit = true;
	r_def.explicit_mode = FitExecMode::SingleMetal;
	r_def.requested_context_len = 2048u;
	r_def.prefill_chunk = 0u; /* resolves to kDefaultPrefillChunk (128) */
	r_def.max_batch_size = 1u;

	FitRequest r_big = r_def;
	r_big.prefill_chunk = 2048u;
	r_big.max_batch_size = 8u;

	const FitPlan p_def = plan_model_fit(fp_seq, hw, r_def);
	const FitPlan p_big = plan_model_fit(fp_seq, hw, r_big);
	const FitPlan p_par = plan_model_fit(fp_par, hw, r_big);
	assert(p_def.fits && p_big.fits && p_par.fits);
	assert(p_def.metal_bytes == expected_single(fp_seq, 2048u, kDefaultPrefillChunk, 1u));
	assert(p_big.metal_bytes == expected_single(fp_seq, 2048u, 2048u, 8u));
	assert(p_par.metal_bytes == expected_single(fp_par, 2048u, 2048u, 8u));
	assert(p_big.metal_bytes > p_def.metal_bytes);
	assert(p_par.metal_bytes > p_big.metal_bytes);

	/* 2. Expert-worker scratch uses estimate_partition_scratch_bytes(experts_only=true, has_head=false)
	 *    with actual prefill_chunk instead of a hardcoded 512 MiB cap. */
	ModelConfig moe_cfg{};
	moe_cfg.arch = ArchKind::GptOss;
	moe_cfg.n_layers = 4u;
	moe_cfg.d_model = 4096u;
	moe_cfg.n_heads = 32u;
	moe_cfg.n_kv_heads = 8u;
	moe_cfg.head_dim = 128u;
	moe_cfg.vocab_size = 32000u;
	moe_cfg.max_seq_len = 4096u;
	moe_cfg.n_experts = 8u;
	moe_cfg.n_experts_used = 4u;
	moe_cfg.d_ff_expert = 8192u;
	moe_cfg.swiglu_limit =
		1.0f; /* triggers per-chunk exp_in + 3*d_ff_expert scratch (> 512 MiB at chunk=4096) */
	moe_cfg.layer_kinds.assign(4u, LayerKind::FullAttention);

	FakeStore moe_store;
	moe_store.add("token_embd.weight", 256ull * kMiB);
	moe_store.add("output.weight", 256ull * kMiB);
	for (uint32_t l = 0u; l < moe_cfg.n_layers; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		moe_store.add(p + "attn_q.weight", 256ull * kMiB);
		moe_store.add(p + "ffn_gate_exps.weight", 512ull * kMiB);
	}
	ModelFootprint moe_fp{};
	assert(inspect_model_footprint_store(moe_store, moe_cfg, KvCacheType::F16, KvCacheType::F16,
	                                     moe_fp) == 0);

	EngineOptions worker_opts{};
	worker_opts.prefill_chunk = 4096u;
	worker_opts.max_batch_size = 2u;
	const uint64_t expected_worker_scratch = estimate_partition_scratch_bytes(
		moe_cfg, worker_opts, /*experts_only=*/true, /*has_head=*/false, 2048u);
	assert(expected_worker_scratch > 512ull * kMiB);

	FitRequest exp_req{};
	exp_req.mode_explicit = true;
	exp_req.explicit_mode = FitExecMode::ExpertSplit;
	exp_req.has_first_gpu = true;
	exp_req.first_gpu = GpuChoice::Metal;
	exp_req.has_second_gpu = true;
	exp_req.second_gpu = GpuChoice::Hip;
	exp_req.expert_ratio = 0.5f; /* 4 of 8 experts -> 1 GiB */
	exp_req.requested_context_len = 2048u;
	exp_req.prefill_chunk = 4096u;
	exp_req.max_batch_size = 2u;

	const FitPlan p_exp = plan_model_fit(moe_fp, hw, exp_req);
	assert(p_exp.fits);
	const uint64_t half_exp_bytes = moe_fp.routed_expert_bytes / 2u;
	assert(p_exp.hip_bytes == half_exp_bytes + expected_worker_scratch);

	std::printf("  [PASS] non-default launch config & expert-worker scratch parity\n");
}

void test_auto_context_qsa_dsa_small_kv_pool_tokens()
{
	/* QSA model: small explicit kv_pool_tokens shrinks paged KV, but indexer still scales with logical slots * ctx. */
	{
		ModelConfig qsa{};
		qsa.arch = ArchKind::Llama;
		qsa.n_layers = 4u;
		qsa.d_model = 2048u;
		qsa.n_heads = 16u;
		qsa.n_kv_heads = 4u;
		qsa.head_dim = 128u;
		qsa.vocab_size = 32000u;
		qsa.max_seq_len = 32768u;
		qsa.indexer_n_heads = 8u;
		qsa.indexer_head_dim =
			512u; /* 2 KiB/tok/slot/layer -> 8 KiB/tok/slot across 4 layers */
		qsa.indexer_kpool = 64u;
		qsa.indexer_top_k = 2048u;
		qsa.compress_ratios.assign(4u, 64u);
		qsa.layer_kinds.assign(4u, LayerKind::FullAttention);

		FakeStore store;
		store.add("token_embd.weight", 64ull * kMiB);
		store.add("output.weight", 64ull * kMiB);
		for (uint32_t l = 0u; l < qsa.n_layers; ++l)
			store.add("blk." + std::to_string(l) + ".attn_q.weight", 64ull * kMiB);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, qsa, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);

		const uint32_t slots = 4u;
		const uint32_t target_ctx = 4096u;
		const uint32_t pool_tokens = 256u; /* deliberately small physical KV pool */
		EngineOptions eo{};
		eo.prefill_chunk = kDefaultPrefillChunk;
		eo.max_batch_size = slots;
		const PartitionStateEstimate est_target = estimate_partition_state_bytes(
			qsa, 0u, qsa.n_layers, target_ctx, kDefaultPrefillChunk, slots, slots,
			/*hist_slots=*/1u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint64_t scratch_target = estimate_partition_scratch_bytes(
			qsa, eo, /*experts_only=*/false, /*has_head=*/true, target_ctx);
		const uint64_t need_at_4096 =
			fp.total_weight_bytes +
			est_target.total_bytes(target_ctx, slots, pool_tokens) + scratch_target;

		const PartitionStateEstimate est_cap = estimate_partition_state_bytes(
			qsa, 0u, qsa.n_layers, 32768u, kDefaultPrefillChunk, slots, slots,
			/*hist_slots=*/1u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		assert(est_cap.indexer_bytes > est_target.indexer_bytes + 512ull * kMiB);

		/* Budget comfortably fits ctx=4096 (with slack), but is far below ctx=32768 indexer cost. */
		const uint64_t budget = need_at_4096 + 16ull * kMiB;
		HardwareProfile hw{};
		hw.metal_working_set_bytes = (budget * 10ull + 8ull) / 9ull;
		const uint64_t eff_budget =
			fit_resolve_metal_budget_bytes(0.0f, hw.metal_working_set_bytes);

		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::SingleMetal;
		req.requested_context_len = 0u; /* auto-context */
		req.max_batch_size = slots;
		req.kv_pool_tokens = pool_tokens;

		const FitPlan p = plan_model_fit(fp, hw, req);
		assert(p.fits);
		assert(p.resolved_context_len >= target_ctx);
		assert(p.resolved_context_len < 32768u);
		assert(p.metal_bytes <= eff_budget);

		const PartitionStateEstimate est_sel = estimate_partition_state_bytes(
			qsa, 0u, qsa.n_layers, p.resolved_context_len, kDefaultPrefillChunk, slots,
			slots, /*hist_slots=*/1u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint64_t scratch_sel = estimate_partition_scratch_bytes(
			qsa, eo, /*experts_only=*/false, /*has_head=*/true, p.resolved_context_len);
		assert(p.metal_bytes ==
		       fp.total_weight_bytes +
		               est_sel.total_bytes(p.resolved_context_len, slots, pool_tokens) +
		               scratch_sel);
	}

	/* DSA (Glm5Next) model: auto-context with small kv_pool_tokens scales DSA indexer by slots * ctx. */
	{
		ModelConfig dsa{};
		dsa.arch = ArchKind::Glm5Next;
		dsa.n_layers = 4u;
		dsa.d_model = 2048u;
		dsa.n_heads = 16u;
		dsa.n_kv_heads = 16u;
		dsa.head_dim = 128u;
		dsa.vocab_size = 32000u;
		dsa.max_seq_len = 32768u;
		dsa.mla.q_lora_rank = 512u;
		dsa.mla.kv_lora_rank = 512u;
		dsa.mla.qk_nope_head_dim = 128u;
		dsa.mla.qk_rope_head_dim = 64u;
		dsa.mla.v_head_dim = 128u;
		dsa.glm5.dsa.head_dim =
			512u; /* 2*idx_row = 4 KiB/tok/slot/layer -> 16 KiB/tok/slot */
		dsa.glm5.dsa.n_heads = 8u;
		dsa.glm5.dsa.kpool = 64u;
		dsa.glm5.dsa.topk = 2048u;
		dsa.layer_kinds.assign(4u, LayerKind::DsaMla);

		FakeStore store;
		store.add("token_embd.weight", 64ull * kMiB);
		store.add("output.weight", 64ull * kMiB);
		for (uint32_t l = 0u; l < dsa.n_layers; ++l)
			store.add("blk." + std::to_string(l) + ".attn_kv_a_mqa.weight",
			          64ull * kMiB);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, dsa, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);

		const uint32_t slots = 2u;
		const uint32_t pool_tokens = 128u;
		const uint32_t target_ctx = 4096u;
		EngineOptions eo{};
		eo.prefill_chunk = kDefaultPrefillChunk;
		eo.max_batch_size = slots;
		const PartitionStateEstimate est_target = estimate_partition_state_bytes(
			dsa, 0u, dsa.n_layers, target_ctx, kDefaultPrefillChunk, slots, slots,
			/*hist_slots=*/1u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint64_t scratch_target = estimate_partition_scratch_bytes(
			dsa, eo, /*experts_only=*/false, /*has_head=*/true, target_ctx);
		const uint64_t budget = fp.total_weight_bytes +
		                        est_target.total_bytes(target_ctx, slots, pool_tokens) +
		                        scratch_target + 16ull * kMiB;

		HardwareProfile hw{};
		hw.metal_working_set_bytes = (budget * 10ull + 8ull) / 9ull;
		const uint64_t eff_budget =
			fit_resolve_metal_budget_bytes(0.0f, hw.metal_working_set_bytes);

		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::SingleMetal;
		req.requested_context_len = 0u;
		req.max_batch_size = slots;
		req.kv_pool_tokens = pool_tokens;

		const FitPlan p = plan_model_fit(fp, hw, req);
		assert(p.fits);
		assert(p.resolved_context_len >= target_ctx);
		assert(p.resolved_context_len < 32768u);
		assert(p.metal_bytes <= eff_budget);

		const PartitionStateEstimate est_sel = estimate_partition_state_bytes(
			dsa, 0u, dsa.n_layers, p.resolved_context_len, kDefaultPrefillChunk, slots,
			slots, /*hist_slots=*/1u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint64_t scratch_sel = estimate_partition_scratch_bytes(
			dsa, eo, /*experts_only=*/false, /*has_head=*/true, p.resolved_context_len);
		assert(p.metal_bytes ==
		       fp.total_weight_bytes +
		               est_sel.total_bytes(p.resolved_context_len, slots, pool_tokens) +
		               scratch_sel);
	}

	std::printf("  [PASS] auto-context QSA/DSA indexer scaling with small kv_pool_tokens\n");
}

void test_spec_verify_rows_matmul_path_and_tight_split_cache_auto_ctx()
{
	/* 1. MatmulPath::Scalar vs Auto and speculative verify_rows (logits + recurrent hist_slots). */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen35;
		cfg.n_layers = 4u;
		cfg.d_model = 2048u;
		cfg.d_ff = 4096u;
		cfg.vocab_size = 151936u;
		cfg.n_heads = 16u;
		cfg.n_kv_heads = 4u;
		cfg.head_dim = 128u;
		cfg.max_seq_len = 8192u;
		cfg.ssm_conv_kernel = 4u;
		cfg.ssm_qkv_dim = 6144u;
		cfg.ssm_inner_dim = 2048u;
		cfg.ssm_val_heads = 16u;
		cfg.ssm_key_dim = 128u;
		cfg.ssm_val_dim = 128u;
		cfg.layer_kinds = {LayerKind::LinearAttention, LayerKind::FullAttention,
		                   LayerKind::LinearAttention, LayerKind::FullAttention};

		FakeStore store;
		store.add("token_embd.weight", 64ull * kMiB);
		store.add("output.weight", 64ull * kMiB);
		for (uint32_t l = 0u; l < cfg.n_layers; ++l)
			store.add("blk." + std::to_string(l) + ".attn_q.weight", 64ull * kMiB);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);

		HardwareProfile hw{};
		hw.metal_working_set_bytes = 64ull * kGiB;

		/* MatmulPath::Scalar drops DeltaNet chunk scratch compared to Auto. */
		FitRequest r_auto{};
		r_auto.mode_explicit = true;
		r_auto.explicit_mode = FitExecMode::SingleMetal;
		r_auto.requested_context_len = 2048u;
		r_auto.max_batch_size = 1u;
		r_auto.matmul_path = MatmulPath::Auto;

		FitRequest r_scalar = r_auto;
		r_scalar.matmul_path = MatmulPath::Scalar;

		const FitPlan p_auto = plan_model_fit(fp, hw, r_auto);
		const FitPlan p_scalar = plan_model_fit(fp, hw, r_scalar);
		assert(p_auto.fits && p_scalar.fits);
		assert(p_scalar.metal_bytes < p_auto.metal_bytes);

		EngineOptions eo_scalar{};
		eo_scalar.prefill_chunk = kDefaultPrefillChunk;
		eo_scalar.max_batch_size = 1u;
		eo_scalar.matmul_path = MatmulPath::Scalar;
		const PartitionStateEstimate est_base = estimate_partition_state_bytes(
			cfg, 0u, cfg.n_layers, 2048u, kDefaultPrefillChunk, 1u, 1u,
			/*hist_slots=*/1u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint64_t sc_scalar = estimate_partition_scratch_bytes(
			cfg, eo_scalar, /*experts_only=*/false, /*has_head=*/true, 2048u);
		assert(p_scalar.metal_bytes ==
		       fp.total_weight_bytes + est_base.total_bytes(2048u, 1u) + sc_scalar);

		/* Speculative build_engine_fit_request propagates matmul_path + spec_verify_rows
		 * into both logit scratch and recurrent history ring sizing. */
		EngineOptions spec_opts{};
		spec_opts.auto_mode = false;
		spec_opts.mode = ExecMode::Speculative;
		spec_opts.target_gpu = GpuChoice::Metal;
		spec_opts.draft_gpu = GpuChoice::Metal;
		spec_opts.draft_mode = DraftMode::Ngram;
		spec_opts.draft_tokens = 16u;
		spec_opts.draft_tokens_explicit = true;
		spec_opts.context_len = 2048u;
		spec_opts.max_batch_size = 1u;
		spec_opts.matmul_path = MatmulPath::Scalar;

		FitRequest r_spec{};
		std::string err;
		assert(build_engine_fit_request(spec_opts, store, cfg, r_spec, &err) == 0);
		assert(r_spec.matmul_path == MatmulPath::Scalar);
		assert(r_spec.spec_verify_rows == spec_max_verify_rows(spec_opts));
		assert(r_spec.spec_verify_rows == 17u);

		const FitPlan p_spec = plan_model_fit(fp, hw, r_spec);
		assert(p_spec.fits);
		const PartitionStateEstimate est_spec = estimate_partition_state_bytes(
			cfg, 0u, cfg.n_layers, 2048u, kDefaultPrefillChunk, 1u, 1u,
			/*hist_slots=*/17u + 1u, KvCacheType::F16, KvCacheType::F16,
			RecurrentStateFormat::Fp32);
		const uint64_t sc_spec = estimate_partition_scratch_bytes(
			cfg, spec_opts, /*experts_only=*/false, /*has_head=*/true, 2048u);
		assert(p_spec.metal_bytes ==
		       fp.total_weight_bytes + est_spec.total_bytes(2048u, 1u) + sc_spec);
		assert(p_spec.metal_bytes > p_scalar.metal_bytes);
	}

	/* 2. Tight-budget auto-context LayerSplit, PrefillAccel, SingleDeviceCached, and
	 *    LayerSplitCached must not reject partitions feasible at min_ctx=2048 when
	 *    sizing_ctx=32768 scratch/SWA exceeds the budget. */
	{
		ModelConfig swa_moe{};
		swa_moe.arch = ArchKind::Llama;
		swa_moe.n_layers = 4u;
		swa_moe.d_model = 2048u;
		swa_moe.d_ff = 4096u;
		swa_moe.d_ff_expert = 1024u;
		swa_moe.n_experts = 8u;
		swa_moe.n_experts_used = 2u;
		swa_moe.vocab_size = 32000u;
		swa_moe.n_heads = 16u;
		swa_moe.n_kv_heads = 8u;
		swa_moe.head_dim = 256u;
		swa_moe.max_seq_len = 32768u;
		swa_moe.sliding_window = 16384u; /* SWA ring shrinks sharply from 32768 -> 2048 */
		swa_moe.layer_kinds.assign(4u, LayerKind::FullAttention);
		swa_moe.layer_sliding_windows.assign(4u, 16384u);

		FakeStore store;
		store.add("token_embd.weight", 128ull * kMiB);
		store.add("output.weight", 128ull * kMiB);
		for (uint32_t l = 0u; l < swa_moe.n_layers; ++l) {
			store.add("blk." + std::to_string(l) + ".attn_q.weight", 1024ull * kMiB);
			store.add("blk." + std::to_string(l) + ".ffn_gate_exps.weight",
			          256ull * kMiB);
		}
		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, swa_moe, KvCacheType::F16,
		                                     KvCacheType::F16, fp) == 0);

		const uint32_t slots = 4u;
		EngineOptions eo{};
		eo.prefill_chunk = kDefaultPrefillChunk;
		eo.max_batch_size = slots;

		/* Compute exact LayerSplit (split=2) bytes at min_ctx=2048 vs sizing_ctx=32768. */
		const uint64_t w1 = 128ull * kMiB + 2ull * (1024ull + 256ull) * kMiB;
		const uint64_t w2 = 128ull * kMiB + 2ull * (1024ull + 256ull) * kMiB;
		const auto side_bytes = [&](uint32_t l0, uint32_t l1, uint32_t ctx, uint64_t w,
		                            bool has_head, uint32_t sl) {
			EngineOptions o = eo;
			o.max_batch_size = sl;
			const PartitionStateEstimate e = estimate_partition_state_bytes(
				swa_moe, l0, l1, ctx, kDefaultPrefillChunk, sl, sl, 1u,
				KvCacheType::F16, KvCacheType::F16, RecurrentStateFormat::Fp32);
			return w + e.total_bytes(ctx, sl) +
			       estimate_partition_scratch_bytes(swa_moe, o, false, has_head, ctx);
		};
		const uint64_t ls1_2048 = side_bytes(0u, 2u, 2048u, w1, false, slots);
		const uint64_t ls1_32k = side_bytes(0u, 2u, 32768u, w1, false, slots);
		const uint64_t ls2_2048 = side_bytes(2u, 4u, 2048u, w2, true, slots);
		const uint64_t ls2_32k = side_bytes(2u, 4u, 32768u, w2, true, slots);
		assert(ls1_2048 < ls1_32k && ls2_2048 < ls2_32k);

		/* Budget sits strictly between 2048 and 32768 requirements on BOTH sides. */
		const uint64_t b1 = ls1_2048 + (ls1_32k - ls1_2048) / 4u;
		const uint64_t b2 = ls2_2048 + (ls2_32k - ls2_2048) / 4u;

		HardwareProfile hw{};
		hw.hip_available = true;
		hw.hip_vram_total_bytes = 32ull * kGiB;
		hw.metal_working_set_bytes = (b2 * 10ull + 8ull) / 9ull;

		FitRequest r_ls{};
		r_ls.mode_explicit = true;
		r_ls.explicit_mode = FitExecMode::LayerSplit;
		r_ls.has_first_gpu = true;
		r_ls.first_gpu = GpuChoice::Hip;
		r_ls.has_second_gpu = true;
		r_ls.second_gpu = GpuChoice::Metal;
		r_ls.split_layer = 2u;
		r_ls.requested_context_len = 0u;
		r_ls.max_batch_size = slots;
		/* Pin HIP usable budget to exact b1 via hip_vram_budget_gb (usable = gb * 1e9 * 0.9). */
		r_ls.hip_vram_budget_gb = static_cast<float>(static_cast<double>(b1) / (0.9 * 1e9));
		r_ls.hip_locked_bytes = 0u;
		const uint64_t eff_hip_b1 = fit_resolve_hip_usable_bytes(r_ls.hip_vram_budget_gb,
		                                                         hw.hip_vram_total_bytes);
		if (eff_hip_b1 < ls1_2048)
			r_ls.hip_vram_budget_gb += 0.05f;
		assert(fit_resolve_hip_usable_bytes(r_ls.hip_vram_budget_gb,
		                                    hw.hip_vram_total_bytes) < ls1_32k);

		const FitPlan p_ls = plan_model_fit(fp, hw, r_ls);
		assert(p_ls.fits);
		assert(p_ls.chosen_mode == FitExecMode::LayerSplit);
		assert(p_ls.resolved_context_len >= 2048u && p_ls.resolved_context_len < 32768u);

		/* Single-device cached MoE with tight budget between 2048 and 32768 SWA state. */
		const uint64_t per_slot_exp = fp.routed_expert_bytes / fp.n_experts;
		const uint64_t cached_w = fp.shared_trunk_bytes + 4ull * per_slot_exp;
		const uint64_t sc_2048 = side_bytes(0u, 4u, 2048u, cached_w, true, slots);
		const uint64_t sc_32k = side_bytes(0u, 4u, 32768u, cached_w, true, slots);
		assert(sc_2048 < sc_32k);
		const uint64_t b_cache = sc_2048 + (sc_32k - sc_2048) / 4u;
		HardwareProfile hw_c{};
		hw_c.metal_working_set_bytes = (b_cache * 10ull + 8ull) / 9ull;
		FitRequest r_c{};
		r_c.mode_explicit = true;
		r_c.explicit_mode = FitExecMode::SingleMetal;
		r_c.requested_context_len = 0u;
		r_c.max_batch_size = slots;
		r_c.moe_cache_slots = 4u;
		const FitPlan p_c = plan_model_fit(fp, hw_c, r_c);
		assert(p_c.fits);
		assert(p_c.moe_cache_enabled && p_c.moe_cache_slots == 4u);
		assert(p_c.resolved_context_len >= 2048u && p_c.resolved_context_len < 32768u);

		/* LayerSplit cached MoE with tight budgets between 2048 and 32768 SWA state. */
		const uint64_t per_slot_half = (2ull * 256ull * kMiB) / fp.n_experts;
		const uint64_t cw1 = 128ull * kMiB + 2ull * 1024ull * kMiB + 4ull * per_slot_half;
		const uint64_t cw2 = 128ull * kMiB + 2ull * 1024ull * kMiB + 4ull * per_slot_half;
		const uint64_t lsc1_2048 = side_bytes(0u, 2u, 2048u, cw1, false, slots);
		const uint64_t lsc1_32k = side_bytes(0u, 2u, 32768u, cw1, false, slots);
		const uint64_t lsc2_2048 = side_bytes(2u, 4u, 2048u, cw2, true, slots);
		const uint64_t lsc2_32k = side_bytes(2u, 4u, 32768u, cw2, true, slots);
		assert(lsc1_2048 < lsc1_32k && lsc2_2048 < lsc2_32k);
		const uint64_t bc1 = lsc1_2048 + (lsc1_32k - lsc1_2048) / 4u;
		const uint64_t bc2 = lsc2_2048 + (lsc2_32k - lsc2_2048) / 4u;
		HardwareProfile hw_lsc{};
		hw_lsc.hip_available = true;
		hw_lsc.hip_vram_total_bytes = 32ull * kGiB;
		hw_lsc.metal_working_set_bytes = (bc2 * 10ull + 8ull) / 9ull;
		FitRequest r_lsc = r_ls;
		r_lsc.moe_cache_slots = 4u;
		r_lsc.hip_vram_budget_gb =
			static_cast<float>(static_cast<double>(bc1) / (0.9 * 1e9)) + 0.01f;
		assert(fit_resolve_hip_usable_bytes(r_lsc.hip_vram_budget_gb,
		                                    hw_lsc.hip_vram_total_bytes) < lsc1_32k);
		const FitPlan p_lsc = plan_model_fit(fp, hw_lsc, r_lsc);
		assert(p_lsc.fits);
		assert(p_lsc.chosen_mode == FitExecMode::LayerSplit);
		assert(p_lsc.moe_cache_enabled && p_lsc.moe_cache_slots == 4u);
		assert(p_lsc.resolved_context_len >= 2048u && p_lsc.resolved_context_len < 32768u);

		/* PrefillAccel with tight prefill GPU budget between 2048 and 32768 SWA state. */
		const uint64_t pa1_2048 = side_bytes(0u, 2u, 2048u, w1, false, 1u);
		const uint64_t pa1_32k = side_bytes(0u, 2u, 32768u, w1, false, 1u);
		assert(pa1_2048 < pa1_32k);
		const uint64_t bpa1 = pa1_2048 + (pa1_32k - pa1_2048) / 4u;
		HardwareProfile hw_pa{};
		hw_pa.hip_available = true;
		hw_pa.hip_vram_total_bytes = 32ull * kGiB;
		hw_pa.metal_working_set_bytes = 32ull * kGiB;
		FitRequest r_pa{};
		r_pa.mode_explicit = true;
		r_pa.explicit_mode = FitExecMode::PrefillAccel;
		r_pa.has_first_gpu = true;
		r_pa.first_gpu = GpuChoice::Hip;
		r_pa.has_second_gpu = true;
		r_pa.second_gpu = GpuChoice::Metal;
		r_pa.split_layer = 2u;
		r_pa.requested_context_len = 0u;
		r_pa.max_batch_size = 2u;
		r_pa.hip_vram_budget_gb =
			static_cast<float>(static_cast<double>(bpa1) / (0.9 * 1e9)) + 0.01f;
		assert(fit_resolve_hip_usable_bytes(r_pa.hip_vram_budget_gb,
		                                    hw_pa.hip_vram_total_bytes) < pa1_32k);
		const FitPlan p_pa = plan_model_fit(fp, hw_pa, r_pa);
		assert(p_pa.fits);
		assert(p_pa.chosen_mode == FitExecMode::PrefillAccel);
		assert(p_pa.resolved_context_len >= 2048u && p_pa.resolved_context_len < 32768u);

		/* ExpertSplit cached MoE with tight budget between 2048 and 32768 SWA state. */
		{
			const uint64_t es1_2048 = side_bytes(
				0u, 4u, 2048u, fp.shared_trunk_bytes + 2ull * per_slot_exp, true,
				slots);
			const uint64_t es1_32k = side_bytes(
				0u, 4u, 32768u, fp.shared_trunk_bytes + 2ull * per_slot_exp, true,
				slots);
			assert(es1_2048 < es1_32k);
			const uint64_t bes1 = es1_2048 + (es1_32k - es1_2048) / 4u;
			HardwareProfile hw_es{};
			hw_es.hip_available = true;
			hw_es.hip_vram_total_bytes = 32ull * kGiB;
			hw_es.metal_working_set_bytes = (bes1 * 10ull + 8ull) / 9ull;
			FitRequest r_es{};
			r_es.mode_explicit = true;
			r_es.explicit_mode = FitExecMode::ExpertSplit;
			r_es.has_first_gpu = true;
			r_es.first_gpu = GpuChoice::Metal;
			r_es.has_second_gpu = true;
			r_es.second_gpu = GpuChoice::Hip;
			r_es.expert_ratio = 0.5f;
			r_es.moe_cache_slots = 2u;
			r_es.requested_context_len = 0u;
			r_es.max_batch_size = slots;
			const FitPlan p_es = plan_model_fit(fp, hw_es, r_es);
			assert(p_es.fits);
			assert(p_es.chosen_mode == FitExecMode::ExpertSplit);
			assert(p_es.moe_cache_enabled && p_es.moe_cache_slots == 2u);
			assert(p_es.resolved_context_len >= 2048u &&
			       p_es.resolved_context_len < 32768u);
		}

		/* Shared-device (Metal + Metal) auto-context LayerSplit and PrefillAccel:
		 * combined budget fits both partitions at min_ctx=2048 but NOT at max solo ctx. */
		{
			const uint64_t comb_ls_2048 = ls1_2048 + ls2_2048;
			const uint64_t comb_ls_32k = ls1_32k + ls2_32k;
			assert(comb_ls_2048 < comb_ls_32k);
			const uint64_t b_same_ls = comb_ls_2048 + (comb_ls_32k - comb_ls_2048) / 4u;
			HardwareProfile hw_sl{};
			hw_sl.metal_working_set_bytes = (b_same_ls * 10ull + 8ull) / 9ull;
			FitRequest r_sl{};
			r_sl.mode_explicit = true;
			r_sl.explicit_mode = FitExecMode::LayerSplit;
			r_sl.has_first_gpu = true;
			r_sl.first_gpu = GpuChoice::Metal;
			r_sl.has_second_gpu = true;
			r_sl.second_gpu = GpuChoice::Metal;
			r_sl.split_layer = 2u;
			r_sl.requested_context_len = 0u;
			r_sl.max_batch_size = slots;
			const FitPlan p_sl = plan_model_fit(fp, hw_sl, r_sl);
			assert(p_sl.fits);
			assert(p_sl.chosen_mode == FitExecMode::LayerSplit);
			assert(p_sl.metal_bytes <=
			       fit_resolve_metal_budget_bytes(0.0f, hw_sl.metal_working_set_bytes));
			assert(p_sl.resolved_context_len >= 2048u &&
			       p_sl.resolved_context_len < 32768u);

			const uint64_t dec_2048 =
				side_bytes(0u, 4u, 2048u, fp.total_weight_bytes, true, 2u);
			const uint64_t dec_32k =
				side_bytes(0u, 4u, 32768u, fp.total_weight_bytes, true, 2u);
			const uint64_t comb_pa_2048 = dec_2048 + pa1_2048;
			const uint64_t comb_pa_32k = dec_32k + pa1_32k;
			assert(comb_pa_2048 < comb_pa_32k);
			const uint64_t b_same_pa = comb_pa_2048 + (comb_pa_32k - comb_pa_2048) / 4u;
			HardwareProfile hw_spa{};
			hw_spa.metal_working_set_bytes = (b_same_pa * 10ull + 8ull) / 9ull;
			FitRequest r_spa{};
			r_spa.mode_explicit = true;
			r_spa.explicit_mode = FitExecMode::PrefillAccel;
			r_spa.has_first_gpu = true;
			r_spa.first_gpu = GpuChoice::Metal;
			r_spa.has_second_gpu = true;
			r_spa.second_gpu = GpuChoice::Metal;
			r_spa.split_layer = 2u;
			r_spa.requested_context_len = 0u;
			r_spa.max_batch_size = 2u;
			const FitPlan p_spa = plan_model_fit(fp, hw_spa, r_spa);
			assert(p_spa.fits);
			assert(p_spa.chosen_mode == FitExecMode::PrefillAccel);
			assert(p_spa.metal_bytes <= fit_resolve_metal_budget_bytes(
							    0.0f, hw_spa.metal_working_set_bytes));
			assert(p_spa.resolved_context_len >= 2048u &&
			       p_spa.resolved_context_len < 32768u);
		}
	}

	/* 3. Wide speculative verify rows (>128) widen activation/MLA scratch & SWA ring,
	 *    and QSA indexer scratch respects native max_seq_len + 256-block floor. */
	{
		ModelConfig mla_qsa{};
		mla_qsa.arch = ArchKind::DeepSeekMla;
		mla_qsa.n_layers = 2u;
		mla_qsa.d_model = 2048u;
		mla_qsa.d_ff = 4096u;
		mla_qsa.vocab_size = 32000u;
		mla_qsa.n_heads = 16u;
		mla_qsa.n_kv_heads = 16u;
		mla_qsa.head_dim = 128u;
		mla_qsa.max_seq_len = 32768u;
		mla_qsa.mla.kv_lora_rank = 512u;
		mla_qsa.mla.qk_nope_head_dim = 128u;
		mla_qsa.mla.qk_rope_head_dim = 64u;
		mla_qsa.mla.v_head_dim = 128u;
		mla_qsa.indexer_n_heads = 4u;
		mla_qsa.indexer_head_dim = 128u;
		mla_qsa.indexer_kpool = 64u;
		mla_qsa.indexer_top_k = 2048u;
		mla_qsa.layer_kinds.assign(2u, LayerKind::FullAttention);

		EngineOptions eo_narrow{};
		eo_narrow.prefill_chunk = 128u;
		eo_narrow.draft_tokens = 4u;
		EngineOptions eo_wide = eo_narrow;
		eo_wide.draft_tokens = 256u; /* 257 verify rows > 128 prefill_chunk */

		const uint64_t sc_narrow = estimate_partition_scratch_bytes(
			mla_qsa, eo_narrow, /*experts_only=*/false, /*has_head=*/true, 4096u);
		const uint64_t sc_wide = estimate_partition_scratch_bytes(
			mla_qsa, eo_wide, /*experts_only=*/false, /*has_head=*/true, 4096u);
		assert(sc_wide > sc_narrow);

		/* Wide verify rows (>128) also widen non-head activation/MLA scratch (has_head=false). */
		const uint64_t sc_nohead_narrow = estimate_partition_scratch_bytes(
			mla_qsa, eo_narrow, /*experts_only=*/false, /*has_head=*/false, 4096u);
		const uint64_t sc_nohead_wide = estimate_partition_scratch_bytes(
			mla_qsa, eo_wide, /*experts_only=*/false, /*has_head=*/false, 4096u);
		assert(sc_nohead_wide > sc_nohead_narrow);

		/* Native max_seq_len=32768 dominates resolved ctx=4096 in QSA scratch score buffer,
		 * and heterogeneous qsa_compress_ratios use the minimum positive ratio (4 vs 64),
		 * while small contexts respect HIP's 256-block QSA floor. */
		ModelConfig mla_qsa_short = mla_qsa;
		mla_qsa_short.max_seq_len = 4096u;
		const uint64_t sc_32k_native = estimate_partition_scratch_bytes(
			mla_qsa, eo_narrow, /*experts_only=*/false, /*has_head=*/true, 4096u);
		const uint64_t sc_4k_native = estimate_partition_scratch_bytes(
			mla_qsa_short, eo_narrow, /*experts_only=*/false, /*has_head=*/true, 4096u);
		assert(sc_32k_native > sc_4k_native);

		ModelConfig mla_qsa_hetero = mla_qsa;
		mla_qsa_hetero.compress_ratios = {64u, 4u};
		const uint64_t sc_hetero = estimate_partition_scratch_bytes(
			mla_qsa_hetero, eo_narrow, /*experts_only=*/false, /*has_head=*/true,
			4096u);
		/* 32768/4 + 2 = 8194 vs 32768/64 + 2 = 514 blocks -> delta == cap * (8194-514)*4 + ... */
		assert(sc_hetero > sc_32k_native + 128ull * 7000ull * sizeof(float));

		/* Bidirectional encoder retains full-sequence overhead instead of chunk-128 scratch. */
		ModelConfig enc{};
		enc.arch = ArchKind::Gemma3;
		enc.encoder.bidirectional = true;
		enc.encoder.task = ModelTask::Embedding;
		enc.n_layers = 4u;
		enc.d_model = 2048u;
		enc.d_ff = 4096u;
		enc.n_heads = 16u;
		enc.n_kv_heads = 4u;
		enc.head_dim = 128u;
		enc.max_seq_len = 8192u;
		enc.layer_kinds.assign(4u, LayerKind::FullAttention);
		FakeStore enc_store;
		enc_store.add("token_embd.weight", 64ull * kMiB);
		for (uint32_t l = 0u; l < enc.n_layers; ++l)
			enc_store.add("blk." + std::to_string(l) + ".attn_q.weight", 64ull * kMiB);
		ModelFootprint enc_fp{};
		assert(inspect_model_footprint_store(enc_store, enc, KvCacheType::F16,
		                                     KvCacheType::F16, enc_fp) == 0);
		assert(enc_fp.bidirectional);
		HardwareProfile enc_hw{};
		enc_hw.metal_working_set_bytes = 32ull * kGiB;
		FitRequest enc_req{};
		enc_req.mode_explicit = true;
		enc_req.explicit_mode = FitExecMode::SingleMetal;
		enc_req.requested_context_len = 8192u;
		enc_req.max_batch_size = 1u;
		const FitPlan enc_plan = plan_model_fit(enc_fp, enc_hw, enc_req);
		assert(enc_plan.fits);
		assert(enc_plan.metal_bytes >=
		       enc_fp.total_weight_bytes + enc_fp.runtime_overhead_bytes);
	}

	std::printf("  [PASS] spec_verify_rows, matmul_path, and tight-budget split/cache "
	            "auto-context\n");
}

void test_routed_expert_suffixes_and_token_embd_layer_split()
{
	/* (a) Sliceable routed-expert suffixes vs replicated latent-MoE suffixes. */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen35Moe;
		cfg.n_layers = 2u;
		cfg.n_experts = 8u;
		cfg.n_experts_used = 2u;
		cfg.d_model = 1024u;
		cfg.d_ff = 2048u;
		cfg.d_ff_expert = 1024u;
		cfg.n_heads = 8u;
		cfg.n_kv_heads = 2u;
		cfg.head_dim = 128u;
		cfg.max_seq_len = 8192u;
		cfg.layer_kinds.assign(2u, LayerKind::FullAttention);

		static constexpr const char *kRoutedSuffixes[8] = {
			".ffn_gate_exps.weight",  ".ffn_up_exps.weight", ".ffn_gate_up_exps.weight",
			".ffn_down_exps.weight",  ".ffn_gate_exps.bias", ".ffn_up_exps.bias",
			".ffn_gate_up_exps.bias", ".ffn_down_exps.bias",
		};
		static constexpr const char *kRepLatentSuffixes[3] = {
			".ffn_latent_down.weight",
			".ffn_latent_down.bias",
			".ffn_latent_up.weight",
		};
		FakeStore store;
		store.add("token_embd.weight", 64ull * kMiB);
		store.add("output.weight", 64ull * kMiB);
		uint64_t expected_l0 = 0u;
		uint64_t expected_l1 = 0u;
		for (size_t i = 0u; i < 8u; ++i) {
			const uint64_t b0 = (static_cast<uint64_t>(i) + 1ull) * kMiB;
			const uint64_t b1 = (static_cast<uint64_t>(i) + 13ull) * kMiB;
			store.add(std::string("blk.0") + kRoutedSuffixes[i], b0);
			store.add(std::string("blk.1") + kRoutedSuffixes[i], b1);
			expected_l0 += b0;
			expected_l1 += b1;
		}
		uint64_t expected_rep0 = 0u;
		uint64_t expected_rep1 = 0u;
		for (size_t i = 0u; i < 3u; ++i) {
			const uint64_t b0 = (static_cast<uint64_t>(i) + 9ull) * kMiB;
			const uint64_t b1 = (static_cast<uint64_t>(i) + 21ull) * kMiB;
			store.add(std::string("blk.0") + kRepLatentSuffixes[i], b0);
			store.add(std::string("blk.1") + kRepLatentSuffixes[i], b1);
			expected_rep0 += b0;
			expected_rep1 += b1;
		}
		store.add("blk.0.ffn_latent_up.bias", 5ull * kMiB);
		store.add("blk.1.ffn_latent_up.bias", 6ull * kMiB);
		/* Non-routed tensors and out-of-range MTP layers must not enter routed or replicated totals. */
		store.add("blk.0.attn_q.weight", 16ull * kMiB);
		store.add("blk.0.ffn_gate_shexp.weight", 32ull * kMiB);
		store.add("blk.2.ffn_latent_down.weight", 128ull * kMiB);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);
		assert(fp.is_moe);
		assert(fp.routed_expert_bytes == expected_l0 + expected_l1);
		assert(fit_routed_expert_bytes_in_layers(fp, 0u, 1u) == expected_l0);
		assert(fit_routed_expert_bytes_in_layers(fp, 1u, 2u) == expected_l1);
		assert(fp.replicated_latent_bytes == expected_rep0 + expected_rep1);
		assert(fit_replicated_latent_bytes_in_layers(fp, 0u, 1u) == expected_rep0);
		assert(fit_replicated_latent_bytes_in_layers(fp, 1u, 2u) == expected_rep1);

		/* Latent-MoE matrices alone are replicated trunk weights, not sliceable routed experts. */
		FakeStore latent_store;
		latent_store.add("token_embd.weight", 32ull * kMiB);
		latent_store.add("blk.0.ffn_latent_down.weight", 40ull * kMiB);
		latent_store.add("blk.0.ffn_latent_down.bias", 1ull * kMiB);
		latent_store.add("blk.0.ffn_latent_up.weight", 40ull * kMiB);
		latent_store.add("blk.0.ffn_latent_up.bias", 2ull * kMiB);
		ModelFootprint latent_fp{};
		assert(inspect_model_footprint_store(latent_store, cfg, KvCacheType::F16,
		                                     KvCacheType::F16, latent_fp) == 0);
		assert(latent_fp.routed_expert_bytes == 0u);
		assert(latent_fp.replicated_latent_bytes == 81ull * kMiB);
		assert(latent_fp.shared_trunk_bytes == 32ull * kMiB + 83ull * kMiB);
	}

	/* (b) LayerSplit charges exact fp.token_embd_bytes instead of non_layer_bytes / 2u. */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen3;
		cfg.n_layers = 4u;
		cfg.d_model = 2048u;
		cfg.d_ff = 4096u;
		cfg.n_heads = 16u;
		cfg.n_kv_heads = 4u;
		cfg.head_dim = 128u;
		cfg.vocab_size = 151936u;
		cfg.max_seq_len = 8192u;
		cfg.layer_kinds.assign(4u, LayerKind::FullAttention);

		FakeStore store;
		const uint64_t emb_bytes = 6ull * kGiB;
		const uint64_t head_bytes = 512ull * kMiB;
		const uint64_t layer_bytes = 1ull * kGiB;
		store.add("token_embd.weight", emb_bytes);
		store.add("output.weight", head_bytes - 4ull * kMiB);
		store.add("output_norm.weight", 4ull * kMiB);
		for (uint32_t l = 0u; l < cfg.n_layers; ++l)
			store.add("blk." + std::to_string(l) + ".attn_q.weight", layer_bytes);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);
		assert(fp.token_embd_bytes == emb_bytes);
		assert(fp.head_weight_bytes == head_bytes);

		/*
		 * non_layer_bytes is 6.5 GiB (half would be 3.25 GiB). With ~7.5 GiB usable HIP
		 * VRAM, exact token_embd_bytes (6 GiB) + 1 layer (1 GiB) fits, while 2 layers
		 * (8 GiB) does not -- forcing split_layer == 1 rather than >= 2.
		 */
		HardwareProfile hw = make_mac64_r9700(true);
		hw.metal_working_set_bytes = 64ull * kGiB;
		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::LayerSplit;
		req.has_first_gpu = true;
		req.first_gpu = GpuChoice::Hip;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Metal;
		req.requested_context_len = 512u;
		req.max_batch_size = 1u;
		req.hip_vram_budget_gb = 8.95f; /* * 0.90 = ~8.055 GB = ~7.50 GiB usable */
		const FitPlan plan = plan_model_fit(fp, hw, req);
		assert(plan.fits);
		assert(plan.chosen_mode == FitExecMode::LayerSplit);
		assert(plan.split_layer == 1u);
		assert(plan.hip_bytes >= emb_bytes + layer_bytes);
		assert(plan.metal_bytes >= head_bytes + 3ull * layer_bytes);
		assert(plan.metal_bytes < (emb_bytes + head_bytes) / 2u + 3ull * layer_bytes);
	}

	/* (c) Explicit --mode layer-split with split_layer = 0 resolves identically via build_engine_fit_request. */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen3;
		cfg.n_layers = 8u;
		cfg.d_model = 1024u;
		cfg.d_ff = 2048u;
		cfg.n_heads = 8u;
		cfg.n_kv_heads = 2u;
		cfg.head_dim = 128u;
		cfg.vocab_size = 32000u;
		cfg.max_seq_len = 4096u;
		cfg.layer_kinds.assign(8u, LayerKind::FullAttention);

		FakeStore store;
		store.add("token_embd.weight", 128ull * kMiB);
		store.add("output.weight", 128ull * kMiB);
		for (uint32_t l = 0u; l < cfg.n_layers; ++l)
			store.add("blk." + std::to_string(l) + ".attn_q.weight", 256ull * kMiB);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);

		EngineOptions opts{};
		opts.auto_mode = false;
		opts.mode = ExecMode::LayerSplit;
		opts.first_gpu = GpuChoice::Cpu;
		opts.second_gpu = GpuChoice::Cpu;
		opts.split_layer = 0u;
		opts.context_len = 512u;
		opts.max_batch_size = 1u;

		FitRequest req{};
		std::string err;
		assert(build_engine_fit_request(opts, store, cfg, req, &err) == 0);
		assert(req.mode_explicit);
		assert(req.explicit_mode == FitExecMode::LayerSplit);
		assert(req.split_layer == 0u);
		assert(req.prefill_chunk == kDefaultPrefillChunk);

		HardwareProfile hw = detect_host_hardware_profile(false, 0u, 0u, 0u, 0u);
		hw.host_ram_bytes = 64ull * kGiB;
		const FitPlan plan = plan_model_fit(fp, hw, req);
		assert(plan.fits && plan.chosen_mode == FitExecMode::LayerSplit);
		assert(plan.split_layer > 0u && plan.split_layer < cfg.n_layers);

		/* Calibrated HIP+Metal layer-split with split_layer = 0 honors hip_split_ratio when active. */
		EngineOptions hip_opts = opts;
		hip_opts.first_gpu = GpuChoice::Hip;
		hip_opts.second_gpu = GpuChoice::Metal;
		hip_opts.calibrated.hip_active = true;
		hip_opts.calibrated.hip_split_ratio = 0.25f;
		FitRequest hip_req{};
		assert(build_engine_fit_request(hip_opts, store, cfg, hip_req, &err) == 0);
		assert(hip_req.calibrated_hip_split_ratio == 0.25f);
		const HardwareProfile hip_hw = make_mac64_r9700(true);
		const FitPlan hip_plan = plan_model_fit(fp, hip_hw, hip_req);
		assert(hip_plan.fits && hip_plan.split_layer == 2u);

		/* Inactive calibration must not forward stale hip_split_ratio. */
		hip_opts.calibrated.hip_active = false;
		FitRequest uncal_req{};
		assert(build_engine_fit_request(hip_opts, store, cfg, uncal_req, &err) == 0);
		assert(uncal_req.calibrated_hip_split_ratio == 0.0f);
	}

	std::printf("  [PASS] routed-expert suffixes, token_embd_bytes pricing, and explicit "
	            "layer-split split_layer=0 fit\n");
}

void test_replicated_latent_moe_expert_split_and_sym_layer_cap()
{
	/* 1. 50/50 ExpertSplit charges full replicated latent matrices to BOTH GPUs,
	 *    primary-only ffn_latent_up.bias to primary only, and slices routed experts 50/50. */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen35Moe;
		cfg.n_layers = 2u;
		cfg.n_experts = 8u;
		cfg.n_experts_used = 2u;
		cfg.moe_latent_size = 256u;
		cfg.d_model = 1024u;
		cfg.d_ff = 2048u;
		cfg.d_ff_expert = 1024u;
		cfg.n_heads = 8u;
		cfg.n_kv_heads = 2u;
		cfg.head_dim = 128u;
		cfg.max_seq_len = 8192u;
		cfg.layer_kinds.assign(2u, LayerKind::FullAttention);

		const uint64_t emb_b = 64ull * kMiB;
		const uint64_t head_b = 64ull * kMiB;
		const uint64_t attn_b = 128ull * kMiB;     /* per layer */
		const uint64_t lat_down_w = 500ull * kMiB; /* per layer */
		const uint64_t lat_down_b = 4ull * kMiB;   /* per layer */
		const uint64_t lat_up_w = 500ull * kMiB;   /* per layer */
		const uint64_t lat_up_b = 16ull * kMiB;    /* per layer, primary-only */
		const uint64_t routed_per_layer = 2ull * kGiB;

		FakeStore store;
		store.add("token_embd.weight", emb_b);
		store.add("output.weight", head_b);
		for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
			const std::string pfx = "blk." + std::to_string(l) + ".";
			store.add(pfx + "attn_q.weight", attn_b);
			store.add(pfx + "ffn_latent_down.weight", lat_down_w);
			store.add(pfx + "ffn_latent_down.bias", lat_down_b);
			store.add(pfx + "ffn_latent_up.weight", lat_up_w);
			store.add(pfx + "ffn_latent_up.bias", lat_up_b);
			store.add(pfx + "ffn_gate_up_exps.weight", routed_per_layer / 2u);
			store.add(pfx + "ffn_down_exps.weight", routed_per_layer / 2u);
		}

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);
		const uint64_t expected_rep =
			cfg.n_layers * (lat_down_w + lat_down_b + lat_up_w);      /* 2008 MiB */
		const uint64_t expected_up_bias = cfg.n_layers * lat_up_b;        /* 32 MiB */
		const uint64_t expected_routed = cfg.n_layers * routed_per_layer; /* 4 GiB */
		const uint64_t expected_base_trunk =
			emb_b + head_b + cfg.n_layers * attn_b + expected_up_bias;
		assert(fp.replicated_latent_bytes == expected_rep);
		assert(fp.routed_expert_bytes == expected_routed);
		assert(fp.shared_trunk_bytes == expected_base_trunk + expected_rep);

		/* Reference non-latent footprint (same total trunk/routed, 0 replicated latent) for delta comparison. */
		ModelFootprint non_latent_fp = fp;
		non_latent_fp.replicated_latent_bytes = 0u;
		non_latent_fp.per_layer_replicated_latent_bytes.assign(cfg.n_layers, 0u);

		HardwareProfile hw = make_mac64_r9700(true);
		hw.metal_working_set_bytes = 64ull * kGiB;

		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::ExpertSplit;
		req.has_first_gpu = true;
		req.first_gpu = GpuChoice::Metal;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Hip;
		req.expert_ratio = 0.5f;
		req.requested_context_len = 512u;
		req.max_batch_size = 1u;

		const FitPlan lat_plan = plan_model_fit(fp, hw, req);
		const FitPlan non_lat_plan = plan_model_fit(non_latent_fp, hw, req);
		assert(lat_plan.fits && non_lat_plan.fits);
		assert(lat_plan.chosen_mode == FitExecMode::ExpertSplit);
		assert(lat_plan.expert_ratio == 0.5f);
		/* Primary Metal bytes include full trunk (including replicated latent + latent_up.bias) + 50% routed experts. */
		assert(lat_plan.metal_bytes == non_lat_plan.metal_bytes);
		assert(lat_plan.metal_bytes >= fp.shared_trunk_bytes + fp.routed_expert_bytes / 2u);
		/* Worker HIP bytes charge full replicated latent weights in addition to 50% routed experts + overhead. */
		assert(lat_plan.hip_bytes == non_lat_plan.hip_bytes + expected_rep);
		assert(lat_plan.hip_bytes >= expected_rep + fp.routed_expert_bytes / 2u);

		/* Tight HIP worker budget that fits 50% routed experts alone (2 GiB) + overhead,
		 * but NOT + replicated latent (2008 MiB), must reject 50/50 ExpertSplit. */
		HardwareProfile tight_hw = hw;
		req.hip_vram_budget_gb =
			3.5f; /* * 0.90 = 3.15 GB (< ~4.15 GiB needed with replicated latent, > ~2.15 GiB without) */
		assert(plan_model_fit(non_latent_fp, tight_hw, req).fits);
		assert(!plan_model_fit(fp, tight_hw, req).fits);
	}

	/* 2. Symmetric LayerSplit metal_max_buffer_bytes cap applies to BOTH Metal and HIP sides. */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen3;
		cfg.n_layers = 4u;
		cfg.d_model = 1024u;
		cfg.d_ff = 2048u;
		cfg.n_heads = 32u;
		cfg.n_kv_heads = 32u;
		cfg.head_dim = 256u;
		cfg.max_seq_len = 8192u;
		cfg.layer_kinds.assign(4u, LayerKind::FullAttention);

		FakeStore store;
		store.add("token_embd.weight", 32ull * kMiB);
		store.add("output.weight", 32ull * kMiB);
		for (uint32_t l = 0u; l < cfg.n_layers; ++l)
			store.add("blk." + std::to_string(l) + ".attn_q.weight", 64ull * kMiB);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);
		/* 32 kv heads * 256 * 2 B = 16 KiB per K or V plane/token; 16-tok block = 256 KiB.
		 * max_buffer_bytes = 256 KiB * 64 blocks = 16 MiB -> caps pool_tokens to 1024 tokens! */
		HardwareProfile hw = make_mac64_r9700(true);
		hw.metal_working_set_bytes = 64ull * kGiB;
		hw.metal_max_buffer_bytes = 16ull * 1024ull * 1024ull;

		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = FitExecMode::LayerSplit;
		req.has_first_gpu = true;
		req.first_gpu = GpuChoice::Metal;
		req.has_second_gpu = true;
		req.second_gpu = GpuChoice::Hip;
		req.split_layer = 2u;
		req.requested_context_len = 8192u;
		req.max_batch_size = 4u;
		req.kv_pool_tokens = 32768u; /* uncapped = 2 GiB KV; capped = 64 MiB KV */
		/* Budget (1.0 GB * 0.9 = 900 MB) fits capped 1024 pool (~284 MiB) but NOT uncapped 32768 pool (> 2 GiB). */
		req.hip_vram_budget_gb = 1.0f;

		const FitPlan capped_plan = plan_model_fit(fp, hw, req);
		assert(capped_plan.fits && capped_plan.chosen_mode == FitExecMode::LayerSplit);
		HardwareProfile uncapped_hw = hw;
		uncapped_hw.metal_max_buffer_bytes = 0u;
		assert(!plan_model_fit(fp, uncapped_hw, req).fits);

		/* Shared helper parity with scheduler clamp_kv_pool_tokens_for_max_buffer(). */
		bool clamped = false;
		uint64_t cap = 0u;
		assert(clamp_kv_pool_tokens_for_max_buffer(cfg, KvCacheType::F16, KvCacheType::F16,
		                                           32768u, hw.metal_max_buffer_bytes,
		                                           &clamped, &cap) == 1024u);
		assert(clamped && cap == 1024u);
	}

	/* 3. Uncalibrated explicit 0.35 default vs auto policy behavior preserved separately. */
	{
		ModelFootprint moe = make_moe(4u, 28u, 32u, 16u);
		HardwareProfile hw = make_mac64_r9700(true);
		hw.metal_working_set_bytes = 64ull * kGiB;

		FitRequest exp_req{};
		exp_req.mode_explicit = true;
		exp_req.explicit_mode = FitExecMode::ExpertSplit;
		exp_req.has_first_gpu = true;
		exp_req.first_gpu = GpuChoice::Metal;
		exp_req.has_second_gpu = true;
		exp_req.second_gpu = GpuChoice::Hip;
		exp_req.requested_context_len = 512u;
		exp_req.max_batch_size = 1u;
		const FitPlan exp_plan = plan_model_fit(moe, hw, exp_req);
		assert(exp_plan.fits);
		/* Uncalibrated explicit ExpertSplit targets 0.35 -> round(0.35 * 16) = 6/16 = 0.375. */
		assert(std::lround(exp_plan.expert_ratio * 16.0f) == 6);

		/* Auto policy with tight Metal + ample HIP still offloads cap_ratio (> 0.35) to HIP. */
		HardwareProfile tight_metal_hw = hw;
		tight_metal_hw.metal_working_set_bytes =
			16ull * kGiB; /* 14.4 GiB usable: trunk 4G + <=10G experts */
		FitRequest auto_req{};
		auto_req.mode_explicit = false;
		auto_req.policy = AutoPolicy::HipFirst;
		auto_req.requested_context_len = 512u;
		auto_req.max_batch_size = 1u;
		const FitPlan auto_plan = plan_model_fit(moe, tight_metal_hw, auto_req);
		assert(auto_plan.fits && auto_plan.chosen_mode == FitExecMode::ExpertSplit);
		assert(auto_plan.expert_ratio > 0.60f);
	}

	/* 4. PrefillAccel independent 1-slot automatic producer pool vs reduced multi-slot decoder pool. */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Qwen3;
		cfg.n_layers = 4u;
		cfg.d_model = 1024u;
		cfg.d_ff = 2048u;
		cfg.n_heads = 32u;
		cfg.n_kv_heads = 32u;
		cfg.head_dim = 256u; /* K+V = 32 * 256 * 2 * 2 = 32 KiB/token/layer */
		cfg.max_seq_len = 4096u;
		cfg.layer_kinds.assign(4u, LayerKind::FullAttention);

		FakeStore store;
		store.add("token_embd.weight", 512ull * kMiB);
		store.add("output.weight", 512ull * kMiB);
		for (uint32_t l = 0u; l < cfg.n_layers; ++l)
			store.add("blk." + std::to_string(l) + ".attn_q.weight", 512ull * kMiB);

		ModelFootprint fp{};
		assert(inspect_model_footprint_store(store, cfg, KvCacheType::F16, KvCacheType::F16,
		                                     fp) == 0);

		/* Measure exact 1-layer producer @ 512 vs 1024 tokens, and full 4-layer decoder @ 1024 vs 2048. */
		HardwareProfile hw_probe = make_mac64_r9700(true);
		hw_probe.metal_working_set_bytes = 64ull * kGiB;
		FitRequest r_base{};
		r_base.mode_explicit = true;
		r_base.explicit_mode = FitExecMode::PrefillAccel;
		r_base.has_first_gpu = true;
		r_base.first_gpu = GpuChoice::Hip;
		r_base.has_second_gpu = true;
		r_base.second_gpu = GpuChoice::Metal;
		r_base.split_layer = 1u;
		r_base.requested_context_len = 512u;
		r_base.max_batch_size = 4u;

		/* Probe producer 1-slot @ 512 tokens vs explicit 1024 tokens. */
		const FitPlan p_full = plan_model_fit(fp, hw_probe, r_base);
		assert(p_full.fits);
		const uint64_t prod_512 = p_full.hip_bytes;
		const uint64_t dec_2048 = p_full.metal_bytes;

		FitRequest r_1024 = r_base;
		r_1024.kv_pool_tokens = 1024u;
		const FitPlan p_1024 = plan_model_fit(fp, hw_probe, r_1024);
		assert(p_1024.fits);
		const uint64_t prod_1024 = p_1024.hip_bytes;
		const uint64_t dec_1024 = p_1024.metal_bytes;
		assert(prod_512 < prod_1024 && dec_1024 < dec_2048);

		/* Set effective producer budget strictly between prod_512 and prod_1024, and
		 * effective decoder budget strictly between dec_1024 and dec_2048. Strict 4x512
		 * fails on decoder; live explicit fit reduces decoder pool to >=1024 while
		 * keeping 1-slot producer at 512 tokens. */
		const uint64_t mid_prod = prod_512 + (prod_1024 - prod_512) / 2u;
		const uint64_t mid_dec = dec_1024 + (dec_2048 - dec_1024) / 2u;
		FitRequest r_tight = r_base;
		r_tight.hip_vram_budget_gb =
			static_cast<float>(static_cast<double>(mid_prod) / 0.9e9);
		r_tight.metal_vram_budget_gb =
			static_cast<float>(static_cast<double>(mid_dec) / 1e9);
		const uint64_t eff_hip = fit_resolve_hip_usable_bytes(
			r_tight.hip_vram_budget_gb, hw_probe.hip_vram_total_bytes);
		const uint64_t eff_metal = fit_resolve_metal_budget_bytes(
			r_tight.metal_vram_budget_gb, hw_probe.metal_working_set_bytes);
		assert(eff_hip > prod_512 && eff_hip < prod_1024);
		assert(eff_metal > dec_1024 && eff_metal < dec_2048);

		assert(!plan_model_fit(fp, hw_probe, r_tight).fits);
		uint32_t resolved_pool = 0u;
		const FitPlan p_live =
			plan_live_explicit_fit(fp, hw_probe, r_tight, &resolved_pool);
		assert(p_live.fits);
		assert(p_live.chosen_mode == FitExecMode::PrefillAccel);
		assert(p_live.split_layer == 1u);
		assert(resolved_pool >= 1024u && resolved_pool < 2048u);
		assert(p_live.hip_bytes == prod_512);
	}

	/* 5. Explicit cached LayerSplit & ExpertSplit preserve 0.35 default with inactive calibration,
	 *    price asymmetric caches by actual runtime resident count, search feasible tight-budget
	 *    worker counts, and round half-integer LayerSplit ties up like std::lround(). */
	{
		ModelFootprint moe16 = make_moe(4u, 28u, 16u, 16u);
		HardwareProfile hw = make_mac64_r9700(true);
		hw.metal_working_set_bytes = 64ull * kGiB;

		/* Ample-budget 16-layer HIP-first LayerSplit with explicit moe_cache_slots=4. */
		FitRequest ls_cached{};
		ls_cached.mode_explicit = true;
		ls_cached.explicit_mode = FitExecMode::LayerSplit;
		ls_cached.has_first_gpu = true;
		ls_cached.first_gpu = GpuChoice::Hip;
		ls_cached.has_second_gpu = true;
		ls_cached.second_gpu = GpuChoice::Metal;
		ls_cached.requested_context_len = 512u;
		ls_cached.max_batch_size = 1u;
		ls_cached.moe_cache_slots = 4u;
		const FitPlan p_ls_cached = plan_model_fit(moe16, hw, ls_cached);
		assert(p_ls_cached.fits && p_ls_cached.moe_cache_enabled);
		assert(p_ls_cached.split_layer == 6u); /* round(0.35 * 16) = 6, not 15 */

		/* Ample-budget 16-expert Metal->HIP ExpertSplit with explicit moe_cache_slots=4. */
		FitRequest es_cached = ls_cached;
		es_cached.explicit_mode = FitExecMode::ExpertSplit;
		es_cached.first_gpu = GpuChoice::Metal;
		es_cached.second_gpu = GpuChoice::Hip;
		const FitPlan p_es_cached = plan_model_fit(moe16, hw, es_cached);
		assert(p_es_cached.fits && p_es_cached.moe_cache_enabled);
		assert(std::lround(p_es_cached.expert_ratio * 16.0f) ==
		       6); /* round(0.35 * 16) = 6 */

		/* Half-integer LayerSplit tie: 10 layers * 0.35 = 3.5 -> rounds up to 4 (std::lround). */
		ModelFootprint moe10 = make_moe(2u, 10u, 10u, 16u);
		FitRequest ls10{};
		ls10.mode_explicit = true;
		ls10.explicit_mode = FitExecMode::LayerSplit;
		ls10.has_first_gpu = true;
		ls10.first_gpu = GpuChoice::Hip;
		ls10.has_second_gpu = true;
		ls10.second_gpu = GpuChoice::Metal;
		ls10.requested_context_len = 512u;
		ls10.max_batch_size = 1u;
		const FitPlan p_ls10 = plan_model_fit(moe10, hw, ls10);
		assert(p_ls10.fits && p_ls10.split_layer == 4u);

		/* Asymmetric cached ExpertSplit pricing: 16 experts with moe_cache_slots=8 splits
		 * 10 (primary) / 6 (worker); primary caches 8 slots, worker holds all 6 resident
		 * (not clamped down to 6/6). */
		FitRequest es_asym = es_cached;
		es_asym.moe_cache_slots = 8u;
		const FitPlan p_asym8 = plan_model_fit(moe16, hw, es_asym);
		FitRequest es_sym6 = es_cached;
		es_sym6.moe_cache_slots = 6u;
		const FitPlan p_sym6 = plan_model_fit(moe16, hw, es_sym6);
		assert(p_asym8.fits && p_sym6.fits);
		assert(p_asym8.moe_cache_enabled && p_asym8.moe_cache_slots == 8u);
		assert(std::lround(p_asym8.expert_ratio * 16.0f) == 6);
		const uint64_t per_slot16 = (moe16.routed_expert_bytes + 15u) / 16u;
		assert(p_asym8.metal_bytes >= p_sym6.metal_bytes + 2u * per_slot16);
		assert(p_asym8.hip_bytes == p_sym6.hip_bytes);

		/* Tight-budget cached ExpertSplit fallback: 16 experts (1 GiB/expert), 4 cache
		 * slots requested; worker usable budget (~3.42 GB) fits 2 * 1 GiB experts + 512 MiB
		 * scratch (not 3), while primary fits trunk + 4 cached slots + KV. Preferred (6)
		 * and proportional (4) both fail, so the fallback search finds 2. */
		ModelFootprint moe_tight = make_moe(4u, 16u, 16u, 16u);
		FitRequest es_tight = es_cached;
		es_tight.moe_cache_slots = 4u;
		es_tight.metal_vram_budget_gb = 14.0f;
		es_tight.hip_vram_budget_gb =
			3.8f; /* usable = 3.42 GB -> fits 2 * 1 GiB + scratch */
		const FitPlan p_tight_es = plan_model_fit(moe_tight, hw, es_tight);
		assert(p_tight_es.fits && p_tight_es.chosen_mode == FitExecMode::ExpertSplit);
		assert(p_tight_es.moe_cache_enabled);
		assert(std::lround(p_tight_es.expert_ratio * 16.0f) == 2);

		/* Explicit pinned expert_ratio that overflows worker budget must NOT fall back. */
		FitRequest es_pinned_infeasible = es_tight;
		es_pinned_infeasible.expert_ratio = 0.5f; /* 8 workers -> overflows 3.42 GB */
		assert(!plan_model_fit(moe_tight, hw, es_pinned_infeasible).fits);

		/* Shared-device (Metal+Metal) cached ExpertSplit evaluates aggregate usage inside
		 * candidate selection so an overflowing preferred split (6 workers) falls back to
		 * a smaller feasible worker count within the 12 GB shared Metal budget. */
		FitRequest es_same_dev = es_cached;
		es_same_dev.first_gpu = GpuChoice::Metal;
		es_same_dev.second_gpu = GpuChoice::Metal;
		es_same_dev.moe_cache_slots = 4u;
		es_same_dev.metal_vram_budget_gb = 12.0f;
		const FitPlan p_same_dev = plan_model_fit(moe_tight, hw, es_same_dev);
		assert(p_same_dev.fits && p_same_dev.chosen_mode == FitExecMode::ExpertSplit);
		assert(p_same_dev.metal_bytes <= p_same_dev.metal_budget_bytes);
		assert(std::lround(p_same_dev.expert_ratio * 16.0f) <= 2);

		/* CPU slice in cached ExpertSplit does not cache: charges full local expert count. */
		FitRequest es_cpu_worker = es_cached;
		es_cpu_worker.first_gpu = GpuChoice::Metal;
		es_cpu_worker.second_gpu = GpuChoice::Cpu;
		es_cpu_worker.moe_cache_slots = 4u;
		es_cpu_worker.expert_ratio =
			0.5f; /* 8 primary (cached=4), 8 CPU worker (uncached=8) */
		const FitPlan p_cpu_worker = plan_model_fit(moe_tight, hw, es_cpu_worker);
		assert(p_cpu_worker.fits && p_cpu_worker.moe_cache_enabled);
		/* Metal only holds primary (4 cached experts); CPU slice holds all 8 uncached experts. */
		assert(p_cpu_worker.moe_cache_vram_bytes == 12ull * kGiB);

		/* Shared-device (Metal+Metal) automatic cache sizing with pinned 1/16 worker ratio
		 * under a 16 GB budget clamps the scalar auto cap against combined residency
		 * (8 primary + 1 worker <= 16 GB) rather than rejecting after an oversized 10-slot
		 * primary-only solve. */
		FitRequest es_same_auto = es_same_dev;
		es_same_auto.moe_cache_slots = 0u;
		es_same_auto.expert_ratio = 1.0f / 16.0f;
		es_same_auto.metal_vram_budget_gb = 16.0f;
		const FitPlan p_same_auto = plan_model_fit(moe_tight, hw, es_same_auto);
		assert(p_same_auto.fits && p_same_auto.chosen_mode == FitExecMode::ExpertSplit);
		assert(p_same_auto.moe_cache_enabled && p_same_auto.moe_cache_slots >= 8u);
		assert(p_same_auto.metal_bytes <= p_same_auto.metal_budget_bytes);
	}

	std::printf("  [PASS] replicated latent ExpertSplit, symmetric LayerSplit buffer cap, "
	            "independent PrefillAccel pool, cached 0.35 defaults, asymmetric caches, "
	            "tight-budget fallback, and tie rounding\n");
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
		assert(std::string(fit_gpu_choice_name(GpuChoice::Cuda)) == "cuda");
		assert(static_cast<uint32_t>(FitExecMode::SingleCuda) == 7u);
		assert(static_cast<uint32_t>(GpuChoice::Cuda) == 3u);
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
		assert(p_ok.first_gpu == GpuChoice::Cuda);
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
		split_req.first_gpu = GpuChoice::Cuda;
		split_req.has_second_gpu = true;
		split_req.second_gpu = GpuChoice::Metal;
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
		h0.kind = GpuChoice::Hip;
		h0.device_index = 0u;
		h0.online = true;
		h0.vram_total_bytes = 16ull * kGiB;
		h0.vram_free_bytes = 15ull * kGiB;
		ExternalGpuInfo h1;
		h1.id = "hip:1";
		h1.kind = GpuChoice::Hip;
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
		/* Default zero-GPU probe must never retain/create CUDA primary contexts (ADR 0004). */
		assert(st->primary_ctx_retain_count == 0 && st->primary_ctx_release_count == 0);
		assert(probed[0].id == "cuda:0" && probed[0].kind == GpuChoice::Cuda &&
		       probed[0].online && probed[0].vram_total_bytes == 24ull * kGiB &&
		       probed[0].name == "Mock NVIDIA GeForce RTX 3090");
		assert(probed[1].id == "cuda:1" && probed[1].device_index == 1u &&
		       probed[1].online);
		/* Opt-in query_free_mem=true retains and releases primary contexts cleanly. */
		std::vector<ExternalGpuInfo> probed2;
		assert(probe_cuda_devices(probed2, mp, /*query_free_mem=*/true) == 0 &&
		       probed2.size() == 2u);
		assert(st->primary_ctx_retain_count == 2 && st->primary_ctx_release_count == 2);
		reset_fn();
	}

	/* 8. Multi-GPU default device ID stays hip:0 / cuda:0 (never overwritten by device 1). */
	{
		HardwareProfile hw;
		hw.host_ram_bytes = 64ull * kGiB;
		hw.metal_working_set_bytes = 48ull * kGiB;
		ExternalGpuInfo h0, h1;
		h0.id = "hip:0";
		h0.kind = GpuChoice::Hip;
		h0.device_index = 0u;
		h0.online = true;
		h0.vram_total_bytes = 32ull * kGiB;
		h0.vram_free_bytes = 31ull * kGiB;
		h1.id = "hip:1";
		h1.kind = GpuChoice::Hip;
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
		sp_req.first_gpu = GpuChoice::Cuda;
		sp_req.has_second_gpu = true;
		sp_req.second_gpu = GpuChoice::Cuda;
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
	test_layer_split_asymmetric_swa_full_pricing();
	test_audio_vlm_single_hip_charges_hip();
	test_arch_descriptors();
	test_physical_kv_pool_and_scratch_pricing();
	test_unaligned_auto_pool_block_rounding_boundary();
	test_launch_config_scratch_parity();
	test_auto_context_qsa_dsa_small_kv_pool_tokens();
	test_spec_verify_rows_matmul_path_and_tight_split_cache_auto_ctx();
	test_routed_expert_suffixes_and_token_embd_layer_split();
	test_replicated_latent_moe_expert_split_and_sym_layer_cap();
	test_cuda_and_multidev_fit(mock_cuda_path);
	std::printf("[PASS] test_model_fit: all auto-fit and placement policy checks passed\n");
	return 0;
}
