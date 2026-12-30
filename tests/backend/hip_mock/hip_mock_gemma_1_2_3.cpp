#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip_mock/hip_mock_wmma_helpers.h"
#include "backend/hip_mock/hip_mock_graph_helpers.h"
#include "base/artifact_paths.h"
#include "base/json.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::hip_mock_test
{

namespace gemma_mock
{

enum class Gen { Gemma1, Gemma2, Gemma3 };

/* A two-layer checkpoint whose ModelConfig carries the Gemma generation's contract. */
struct Fixture {
	std::string lib;
	std::string hsaco;
	TempFile model_file;
	GgufFile gguf;
	ModelConfig cfg;
	Gen gen = Gen::Gemma1;

	bool open(Gen g, uint32_t hd = 16u)
	{
		gen = g;
		const uint32_t norms = (g == Gen::Gemma1) ? 0u : (g == Gen::Gemma2 ? 1u : 3u);
		write_minimal_qwen3_gguf(model_file, hd, GgmlType::F32, 32u, 64u, GgmlType::F32,
		                         16u, 2u, 2u, norms);
		if (gguf.open(model_file.path) != 0 || gguf.parse_model_config(cfg) != 0)
			return false;
		cfg.arch = ArchKind::Gemma;
		cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
		cfg.ffn_act = FfnActivation::GeGluTanh;
		cfg.rope_neox = true;
		cfg.has_post_norms = (g != Gen::Gemma1);
		cfg.has_qk_norm = (g == Gen::Gemma3);
		if (g == Gen::Gemma2) {
			cfg.attn_scale_override = 1.0f / std::sqrt(12.0f);
			cfg.attn_logit_softcap = 50.0f;
			cfg.final_logit_softcap = 30.0f;
			cfg.layer_sliding_windows = {32u, 0u};
		} else if (g == Gen::Gemma3) {
			cfg.attn_scale_override = 1.0f / std::sqrt(24.0f);
			cfg.rope_theta_local = 10000.0f;
			cfg.rope_theta = 1000000.0f;
			cfg.layer_sliding_windows = {32u, 0u};
			cfg.rope_scaling.type = RopeScalingType::Linear;
			cfg.rope_scaling.factor = 8.0f;
		}
		return true;
	}

	std::unique_ptr<ComputeBackend> backend(uint32_t max_seq = 256u, uint32_t slots = 2u,
	                                        uint32_t chunk = 32u)
	{
		auto hip = create_hip_backend(lib, hsaco);
		if (!hip || hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0)
			return nullptr;
		KvPoolConfig pc{};
		pc.max_seq_len = max_seq;
		pc.max_slots = slots;
		pc.kv_pool_tokens = max_seq * slots;
		pc.prefill_chunk = chunk;
		return hip->alloc_state_paged(pc) == 0 ? std::move(hip) : nullptr;
	}

	int prefill(ComputeBackend &hip, uint32_t n)
	{
		const std::vector<int32_t> toks(n, 2);
		int rc = hip.embed_tokens(toks.data(), n);
		return rc != 0 ? rc : hip.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n);
	}

	int decode(ComputeBackend &hip, uint32_t pos)
	{
		const int32_t tok = 3;
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		int rc = hip.embed_tokens(&tok, 1u);
		if (rc == 0)
			rc = hip.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u);
		if (rc == 0)
			rc = hip.final_norm_and_lm_head(1u, true, logits.data());
		return rc;
	}
};

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && swa_mock::register_swa_signatures(mock) &&
	       set_signature("vec_scale", "pQf") == 0 &&
	       set_signature("logit_softcap", "pQf") == 0 &&
	       set_signature("geglu_mul", "pppu") == 0;
}

int norm_launches(const mock_hip_state *s)
{
	int n = 0;
	for (int i = 0; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, "rmsnorm") == 0 ||
		    std::strcmp(s->launch_log[i].name, "add_residual_rmsnorm") == 0)
			n++;
	}
	return n;
}

int count_by_name(const mock_hip_state *s, const char *name)
{
	return static_cast<int>(swa_mock::launches_of(s, name).size());
}

/* Position of the first launch called `name` after launch index `from`, or -1. */
int index_of(const mock_hip_state *s, const char *name, int from = 0)
{
	for (int i = from; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			return i;
	}
	return -1;
}

float expect_cap(float cap, float x)
{
	return cap * std::tanh(x / cap);
}

/* Gemma 1: embedding scale, GeGLU instead of SwiGLU, two norms per layer, no soft-cap. */
void test_gemma1(const std::string &lib, const std::string &hsaco, mock_hip_state *(*get_state)(),
                 void (*reset_state)())
{
	ScopedGraphEnv off("1");
	reset_state();
	mock_hip_state *s = get_state();
	Fixture fx;
	fx.lib = lib;
	fx.hsaco = hsaco;
	CHECK(fx.open(Gen::Gemma1));
	auto hip = fx.backend();
	CHECK(hip != nullptr);

	const uint32_t L = fx.cfg.n_layers;
	s->launch_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u), 0);
	CHECK_EQ(s->launch_vec_scale, 1);
	CHECK_EQ(s->launch_geglu_mul, static_cast<int>(L));
	CHECK_EQ(count_by_name(s, "swiglu_mul"), 0);
	CHECK_EQ(s->launch_logit_softcap, 0);
	/* attn_norm + ffn_norm per layer, plus the output norm. */
	CHECK_EQ(norm_launches(s), 2 * static_cast<int>(L) + 1);

	/* vec_scale runs right after the embedding gather with count = n * d_model and scale = embed_scale. */
	const int embed_i = index_of(s, "embed_lookup");
	const int scale_i = index_of(s, "vec_scale");
	CHECK(embed_i >= 0 && scale_i == embed_i + 1);
	CHECK_EQ(s->launch_log[scale_i].args[1], fx.cfg.d_model);
	CHECK(swa_mock::arg_f32(s->launch_log[scale_i].args[2]) == fx.cfg.embed_scale);

	/* A 5-token prefill scales all rows; attention gets the default scale and no soft-cap. */
	s->launch_log_count = 0;
	CHECK_EQ(fx.prefill(*hip, 5u), 0);
	const auto vs = swa_mock::launches_of(s, "vec_scale");
	CHECK_EQ(vs.size(), 1u);
	CHECK_EQ(vs[0]->args[1], 5u * fx.cfg.d_model);
	const auto attn = swa_mock::launches_of(s, "gqa_attention_paged");
	CHECK_EQ(attn.size(), static_cast<size_t>(L));
	CHECK(swa_mock::arg_f32(attn[0]->args[21]) == fx.cfg.effective_attn_scale());
	CHECK(swa_mock::arg_f32(attn[0]->args[22]) == 0.0f);

	hip.reset();
	CHECK_EQ(s->active_allocs, 0);
}

/* Gemma 2: post-norms, attention + final soft-cap, custom scale, eager and HIP Graph decode, HeadScreen top-k. */
void test_gemma2(const std::string &lib, const std::string &hsaco, mock_hip_state *(*get_state)(),
                 void (*reset_state)())
{
	Fixture fx;
	fx.lib = lib;
	fx.hsaco = hsaco;
	CHECK(fx.open(Gen::Gemma2));
	const uint32_t L = fx.cfg.n_layers;

	/* Eager decode. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend();
		CHECK(hip != nullptr);
		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u), 0);
		CHECK_EQ(s->launch_vec_scale, 1);
		CHECK_EQ(s->launch_geglu_mul, static_cast<int>(L));
		/* attn_norm, post-attn norm, ffn_norm and post-ffn norm per layer, plus the output norm. */
		CHECK_EQ(norm_launches(s), 4 * static_cast<int>(L) + 1);
		/* The final soft-cap runs once, after the lm head matmul, over vocab logits. */
		CHECK_EQ(s->launch_logit_softcap, 1);
		const int cap_i = index_of(s, "logit_softcap");
		CHECK(cap_i > 0);
		CHECK(std::strncmp(s->launch_log[cap_i - 1].name, "matmul_", 7) == 0);
		CHECK_EQ(s->launch_log[cap_i].args[1], fx.cfg.vocab_size);
		CHECK(swa_mock::arg_f32(s->launch_log[cap_i].args[2]) == 30.0f);
		/* Attention carries the 1/sqrt(144)-style scale and the attention soft-cap in both layers. */
		const auto attn = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK_EQ(attn.size(), static_cast<size_t>(L));
		for (const auto *r : attn) {
			CHECK(swa_mock::arg_f32(r->args[21]) == 1.0f / std::sqrt(12.0f));
			CHECK(swa_mock::arg_f32(r->args[22]) == 50.0f);
		}

		/* extract_last_hidden returns the pre-cap normalized hidden state: it never soft-caps. */
		s->launch_log_count = 0;
		std::vector<float> hidden(fx.cfg.d_model, 0.0f);
		CHECK_EQ(hip->extract_last_hidden(1u, hidden.data()), 0);
		CHECK_EQ(count_by_name(s, "logit_softcap"), 0);
		CHECK_EQ(count_by_name(s, "rmsnorm"), 1);

		/* project_hidden_to_logits applies the cap too. */
		s->launch_log_count = 0;
		std::vector<float> logits(fx.cfg.vocab_size, 0.0f);
		CHECK(hip->scope_capability() != nullptr);
		CHECK_EQ(hip->scope_capability()->project_hidden_to_logits(hidden.data(), 1u,
		                                                           logits.data()),
		         0);
		CHECK_EQ(count_by_name(s, "logit_softcap"), 1);

		/* A prefill chunk of 20 tokens (FlashAttention when eligible, scalar otherwise) carries the soft-cap too. */
		s->launch_log_count = 0;
		CHECK_EQ(fx.prefill(*hip, 20u), 0);
		const auto fl = swa_mock::launches_of(s, "gqa_attention_paged_flash_d64");
		const auto sc = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK_EQ(fl.size() + sc.size(), static_cast<size_t>(L));
		for (const auto *r : fl) {
			CHECK(swa_mock::arg_f32(r->args[17]) == 1.0f / std::sqrt(12.0f));
			CHECK(swa_mock::arg_f32(r->args[18]) == 50.0f);
		}
		for (const auto *r : sc) {
			CHECK(swa_mock::arg_f32(r->args[21]) == 1.0f / std::sqrt(12.0f));
			CHECK(swa_mock::arg_f32(r->args[22]) == 50.0f);
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* HIP Graph capture and replay: the indirect attention kernels carry scale and soft-cap; the soft-cap
	 * stays in the eager tail after the lm head and is never part of the captured body. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend();
		CHECK(hip != nullptr);
		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->illegal_capture_ops, 0);
		{
			const auto nodes = graph_nodes(s);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"),
			         static_cast<int>(L));
			CHECK_EQ(count_kernel(nodes, "geglu_mul"), static_cast<int>(L));
			CHECK_EQ(count_kernel(nodes, "rmsnorm") +
			                 count_kernel(nodes, "add_residual_rmsnorm"),
			         4 * static_cast<int>(
					     L)); /* only the output norm stays in the eager tail */
			CHECK_EQ(count_kernel(nodes, "logit_softcap"), 0);
			CHECK_EQ(count_kernel(nodes, "vec_scale"), 0);
			for (const NodeView &n : nodes) {
				if (n.name != "gqa_attention_paged_ind")
					continue;
				CHECK(swa_mock::arg_f32(n.a[17]) == 1.0f / std::sqrt(12.0f));
				CHECK(swa_mock::arg_f32(n.a[18]) == 50.0f);
			}
		}
		CHECK_EQ(s->launch_logit_softcap, 1);
		for (uint32_t pos = 1u; pos <= 3u; pos++) {
			CHECK_EQ(fx.decode(*hip, pos), 0);
			CHECK_EQ(s->captures, 1);
			CHECK_EQ(s->graph_launches, static_cast<int>(pos) + 1);
			CHECK_EQ(s->launch_logit_softcap, static_cast<int>(pos) + 1);
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}
}

/* HeadScreen top-k: the device ranks raw logits (tanh is monotonic), the host caps the gathered top-k. */
void test_gemma2_head_screen_topk(const std::string &lib, const std::string &hsaco,
                                  mock_hip_state *(*get_state)(), void (*reset_state)())
{
	ScopedGraphEnv off("1");
	reset_state();
	mock_hip_state *st = get_state();
	st->total_vram_bytes = 512ULL << 20;
	st->copy_skip_h2d_data = 1;

	TempFile model;
	write_minimal_qwen3_gguf(model, 64u, GgmlType::F16, 128u, 256u, GgmlType::F16, 65536u);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(model.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	cfg.final_logit_softcap = 30.0f;

	auto hip = create_hip_backend(lib, hsaco);
	CHECK(hip != nullptr);
	hip->set_head_screen_mode(HeadScreenMode::Auto);
	CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
	hip->prepare_head_screen(0u);
	CHECK(hip->alloc_state(8u) == 0);
	int32_t tok = 3;
	CHECK(hip->embed_tokens(&tok, 1u) == 0);
	CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);

	st->copy_log_count = 0;
	CompactLogitRow row{};
	CHECK(hip->final_norm_and_lm_head_topk(1u, true, 2u, &row) == 0);
	/* No dense logit soft-cap kernel: only the gathered rows are capped, on the host. */
	CHECK_EQ(st->launch_logit_softcap, 0);
	void *compact_dev = nullptr;
	for (int c = 0; c < st->copy_log_count; c++) {
		if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H &&
		    st->copy_log[c].bytes == sizeof(CompactLogitRow))
			compact_dev = const_cast<void *>(st->copy_log[c].src);
	}
	CHECK(compact_dev != nullptr);

	/* The mock's gather kernel writes nothing: plant a device-side compact row, then fetch it again. */
	CompactLogitRow planted{};
	planted.count = 3u;
	planted.ids[0] = 11;
	planted.ids[1] = 7;
	planted.ids[2] = 5;
	planted.logits[0] = 100.0f;
	planted.logits[1] = 12.5f;
	planted.logits[2] = -40.0f;
	std::memcpy(compact_dev, &planted, sizeof(planted));
	CompactLogitRow out{};
	CHECK(hip->final_norm_and_lm_head_topk(1u, true, 3u, &out) == 0);
	CHECK_EQ(out.count, 3u);
	CHECK_EQ(out.ids[0], 11);
	CHECK_EQ(out.ids[2], 5);
	for (uint32_t i = 0u; i < 3u; i++)
		CHECK(std::fabs(out.logits[i] - expect_cap(30.0f, planted.logits[i])) < 1e-5f);
	CHECK(out.logits[0] < 30.0f && out.logits[2] > -30.0f);
	/* Entries past `count` are untouched. */
	CHECK(out.logits[3] == 0.0f);

	hip.reset();
	CHECK_EQ(st->active_allocs, 0);
}

/* Gemma 3: QK-norm, 5:1-style SWA ring (window 32 on layer 0), dual local / global RoPE tables, Linear scaling; no soft-cap. */
void test_gemma3(const std::string &lib, const std::string &hsaco, mock_hip_state *(*get_state)(),
                 void (*reset_state)())
{
	ScopedGraphEnv off("1");
	reset_state();
	mock_hip_state *s = get_state();
	Fixture fx;
	fx.lib = lib;
	fx.hsaco = hsaco;
	CHECK(fx.open(Gen::Gemma3));
	const uint32_t L = fx.cfg.n_layers;
	auto hip = fx.backend();
	CHECK(hip != nullptr);

	s->launch_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u), 0);
	CHECK_EQ(s->launch_logit_softcap, 0);
	CHECK_EQ(s->launch_vec_scale, 1);
	CHECK_EQ(s->launch_geglu_mul, static_cast<int>(L));
	/* 4 norms per layer, Q-norm and K-norm per layer, plus the output norm. */
	CHECK_EQ(norm_launches(s), 6 * static_cast<int>(L) + 1);

	const auto attn = swa_mock::launches_of(s, "gqa_attention_paged");
	CHECK_EQ(attn.size(), static_cast<size_t>(L));
	CHECK(swa_mock::arg_f32(attn[0]->args[21]) == 1.0f / std::sqrt(24.0f));
	CHECK(swa_mock::arg_f32(attn[0]->args[22]) == 0.0f);
	/* Layer 0 is the sliding-window ring layer, layer 1 the full-attention layer. */
	CHECK_EQ(attn[0]->args[swa_mock::kAttnSliding], 32u);
	CHECK(attn[0]->args[swa_mock::kAttnRing] > 0u);
	CHECK_EQ(attn[1]->args[swa_mock::kAttnSliding], 0u);
	CHECK_EQ(attn[1]->args[swa_mock::kAttnRing], 0u);

	/* Local layers use the local theta table, global layers the Linear-scaled global one. */
	const auto ropes = swa_mock::launches_of(s, "rope_apply");
	CHECK_EQ(ropes.size(), 2u * L);
	CHECK_EQ(ropes[0]->args[swa_mock::kRopeInvFreq], ropes[1]->args[swa_mock::kRopeInvFreq]);
	CHECK_EQ(ropes[2]->args[swa_mock::kRopeInvFreq], ropes[3]->args[swa_mock::kRopeInvFreq]);
	CHECK(ropes[0]->args[swa_mock::kRopeInvFreq] != ropes[2]->args[swa_mock::kRopeInvFreq]);

	hip.reset();
	CHECK_EQ(s->active_allocs, 0);
}

} /* namespace gemma_mock */

void test_hip_mock_gemma_1_2_3(const std::string &lib, const std::string &hsaco,
                               mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(gemma_mock::register_signatures(mock));
	gemma_mock::test_gemma1(lib, hsaco, get_state, reset_state);
	gemma_mock::test_gemma2(lib, hsaco, get_state, reset_state);
	gemma_mock::test_gemma2_head_screen_topk(lib, hsaco, get_state, reset_state);
	gemma_mock::test_gemma3(lib, hsaco, get_state, reset_state);
}

} /* namespace cinder::hip_mock_test */
