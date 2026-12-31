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

namespace gptoss_mock
{

void write_gptoss_gguf(const std::string &path, bool fused_interleaved, bool include_biases)
{
	const uint32_t vocab = 32u, n_layers = 2u, d = 64u, d_ff_exp = 64u;
	const uint32_t nh = 4u, nkv = 2u, hd = 64u;
	const uint32_t n_exp = 4u, top_k = 2u, sw = 16u;
	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gpt-oss");
	w.add_u32("gpt-oss.context_length", 1024u);
	w.add_u32("gpt-oss.embedding_length", d);
	w.add_u32("gpt-oss.block_count", n_layers);
	w.add_u32("gpt-oss.feed_forward_length", d_ff_exp);
	w.add_u32("gpt-oss.expert_count", n_exp);
	w.add_u32("gpt-oss.expert_used_count", top_k);
	w.add_u32("gpt-oss.attention.head_count", nh);
	w.add_u32("gpt-oss.attention.head_count_kv", nkv);
	w.add_u32("gpt-oss.attention.key_length", hd);
	w.add_u32("gpt-oss.attention.sliding_window", sw);
	w.add_f32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("gpt-oss.rope.freq_base", 150000.0f);
	w.add_f32("gpt-oss.swiglu_limit", 7.0f);

	std::mt19937 rng(2026u);
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
		                 cinder::test_synth::rvec(rng, d * q_dim, 0.1f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.1f));
		w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.1f));
		w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
		                 cinder::test_synth::rvec(rng, q_dim * d, 0.1f));
		std::vector<float> sinks(nh);
		for (uint32_t h = 0u; h < nh; h++)
			sinks[h] = -0.25f + 0.5f * static_cast<float>(h);
		w.add_f32_tensor(p + "attn_sinks.weight", {nh}, sinks);

		w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
		                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
		if (include_biases) {
			w.add_f32_tensor(p + "ffn_gate_inp.bias", {n_exp},
			                 cinder::test_synth::rvec(rng, n_exp, 0.2f));
		}
		if (fused_interleaved) {
			w.add_f32_tensor(
				p + "ffn_gate_up_exps.weight", {d, 2u * d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp * d, 0.1f));
			if (include_biases) {
				w.add_f32_tensor(
					p + "ffn_gate_up_exps.bias", {2u * d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp, 0.2f));
			}
		} else {
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
			if (include_biases) {
				w.add_f32_tensor(
					p + "ffn_gate_exps.bias", {d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp, 0.2f));
				w.add_f32_tensor(
					p + "ffn_up_exps.bias", {d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp, 0.2f));
			}
		}
		w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.1f));
		if (include_biases) {
			w.add_f32_tensor(p + "ffn_down_exps.bias", {d, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d, 0.2f));
		}
	}
	CHECK(w.write(path));
}

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && swa_mock::register_swa_signatures(mock) &&
	       set_signature("gqa_splitk_reduce", "ppppuuuuuupu") == 0 &&
	       set_signature("moe_router_topk", "pppuuuufuup") == 0 &&
	       set_signature("matmul_f32", "ppppuuuuupu") == 0 &&
	       set_signature("gpt_oss_swiglu", "pppufff") == 0 &&
	       set_signature("gpt_oss_swiglu_fused", "ppuufffu") == 0 &&
	       set_signature("glm5_moe_gather_rows", "pppuu") == 0 &&
	       set_signature("glm5_moe_scatter_add", "ppppuu") == 0;
}

} /* namespace gptoss_mock */

void test_hip_mock_gptoss(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(gptoss_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. gpt_oss_swiglu & gpt_oss_swiglu_fused are required symbols: missing one fails creation cleanly. */
	static const char *const kGptOssKernels[] = {
		"gpt_oss_swiglu",
		"gpt_oss_swiglu_fused",
	};
	reset_state();
	std::vector<int> slots;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		for (const char *want : kGptOssKernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			slots.push_back(found);
		}
	}
	for (int slot : slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(lib, hsaco) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. Fused interleaved gpt-oss: FlashAttention prefill, paged decode, Split-K reduce, batched decode,
	 *    router pre-gate bias, softmax-after-top-K, GptOssSwiGlu fused interleaved, and down_exps_bias. */
	TempFile fused_tf;
	gptoss_mock::write_gptoss_gguf(fused_tf.path, /*fused_interleaved=*/true,
	                               /*include_biases=*/true);
	GgufFile fused_gguf;
	ModelConfig fused_cfg;
	CHECK_EQ(fused_gguf.open(fused_tf.path), 0);
	CHECK_EQ(fused_gguf.parse_model_config(fused_cfg), 0);
	CHECK(fused_cfg.arch == ArchKind::GptOss);
	CHECK(fused_cfg.has_attn_sinks);
	CHECK(fused_cfg.moe_softmax_after_topk);
	CHECK(fused_cfg.moe_router_bias_pre_gate);
	CHECK(fused_cfg.moe_gate_up_interleaved);
	CHECK(fused_cfg.ffn_act == FfnActivation::GptOssSwiGlu);

	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{1024u, 2u, 2048u, KvCacheType::F16,
		                                             KvCacheType::F16}),
		         0);

		/* 2a. 16-token prefill -> FlashAttention d64 with sinks. */
		s->launch_log_count = 0;
		s->launch_gpt_oss_swiglu_fused = 0;
		const std::vector<int32_t> prompt(16u, 2);
		CHECK_EQ(hip->embed_tokens(prompt.data(), 16u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, fused_cfg.n_layers, 0u, 0u, 16u), 0);
		const auto flash_launches =
			swa_mock::launches_of(s, "gqa_attention_paged_flash_d64");
		CHECK_EQ(flash_launches.size(), 2u);
		for (const auto *rec : flash_launches) {
			CHECK(rec->args[21] != 0u);
			CHECK_EQ(rec->args[22], 1u); /* has_sinks */
		}
		CHECK(flash_launches[0]->args[21] !=
		      flash_launches[1]->args[21]); /* per-layer sinks */
		CHECK_EQ(s->launch_gpt_oss_swiglu_fused, 2);

		/* Verify router pre-gate bias, softmax_after_topk, fused interleaved args, and down bias. */
		const auto routers = swa_mock::launches_of(s, "moe_router_topk");
		CHECK_EQ(routers.size(), 2u);
		CHECK_EQ(routers[0]->args[8], 1u); /* softmax_after_topk */
		const auto fused_act = swa_mock::launches_of(s, "gpt_oss_swiglu_fused");
		CHECK_EQ(fused_act.size(), 2u);
		CHECK(std::fabs(swa_mock::arg_f32(fused_act[0]->args[4]) - 7.0f) < 1e-6f);
		CHECK(std::fabs(swa_mock::arg_f32(fused_act[0]->args[5]) - 1.702f) < 1e-5f);
		CHECK(std::fabs(swa_mock::arg_f32(fused_act[0]->args[6]) - 1.0f) < 1e-6f);
		CHECK_EQ(fused_act[0]->args[7], 1u); /* interleaved */

		const auto matmuls = swa_mock::launches_of(s, "matmul_f32");
		int biased_router = 0, biased_gu = 0, biased_down = 0;
		for (const auto *m : matmuls) {
			if (m->args[4] == 16u && m->args[6] == fused_cfg.n_experts &&
			    m->args[8] == 1u)
				biased_router++;
			if (m->args[5] == fused_cfg.d_model &&
			    m->args[6] == 2u * fused_cfg.d_ff_expert && m->args[8] == 1u)
				biased_gu++;
			if (m->args[5] == fused_cfg.d_ff_expert &&
			    m->args[6] == fused_cfg.d_model && m->args[8] == 1u)
				biased_down++;
		}
		CHECK_EQ(biased_router, 2);
		CHECK_EQ(biased_gu, 2);
		CHECK_EQ(biased_down, 2);

		/* 2b. Single-token decode at pos=600 -> layer 0 (SWA=16) single-pass paged, layer 1 (full) Split-K. */
		s->launch_log_count = 0;
		const int32_t tok = 3;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, fused_cfg.n_layers, 0u, 600u, 1u), 0);
		const auto paged = swa_mock::launches_of(s, "gqa_attention_paged");
		const auto splitk_red = swa_mock::launches_of(s, "gqa_splitk_reduce");
		CHECK_EQ(paged.size(), 1u);
		CHECK_EQ(paged[0]->args[26], 1u); /* has_sinks */
		CHECK_EQ(splitk_red.size(), 1u);
		CHECK_EQ(splitk_red[0]->args[11], 1u); /* has_sinks */
		CHECK(paged[0]->args[25] != splitk_red[0]->args[10]);

		/* 2c. Batched decode -> gqa_attention_paged batched with sinks. */
		s->launch_log_count = 0;
		const int32_t btoks[2] = {4, 5};
		const BatchItem bitems[2] = {{0u, 601u}, {1u, 0u}};
		CHECK_EQ(hip->reserve_batch_kv_blocks(bitems, 2u), 0);
		CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, fused_cfg.n_layers, bitems, 2u), 0);
		const auto b_paged = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK(!b_paged.empty());
		for (const auto *rec : b_paged)
			CHECK_EQ(rec->args[26], 1u);

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. Split gate/up gpt-oss + ExpertSplit primary/worker with sliced expert biases. */
	TempFile split_tf;
	gptoss_mock::write_gptoss_gguf(split_tf.path, /*fused_interleaved=*/false,
	                               /*include_biases=*/true);
	GgufFile split_gguf;
	ModelConfig split_cfg;
	CHECK_EQ(split_gguf.open(split_tf.path), 0);
	CHECK_EQ(split_gguf.parse_model_config(split_cfg), 0);
	CHECK(!split_cfg.moe_gate_up_interleaved);
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto prim = create_hip_backend(lib, hsaco);
		auto work = create_hip_backend(lib, hsaco);
		CHECK(prim != nullptr && work != nullptr);

		const ExpertSlice ps{0u, 2u, false, false};
		const ExpertSlice ws{2u, 4u, true, false};
		CHECK_EQ(prim->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, true, true,
		                          ps),
		         0);
		CHECK_EQ(work->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, false,
		                          false, ws),
		         0);
		CHECK_EQ(prim->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 128u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK_EQ(work->alloc_state(16u), 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK_EQ(macrdna_metal_ctx_create(&mctx), 0);
		CHECK_EQ(macrdna_metal_hip_alloc(mctx, work->hip_alloc_fns(), 65536u,
		                                 MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared),
		         0);
		macrdna_metal_buf_info bi{};
		CHECK_EQ(macrdna_metal_buf_get_info(shared, &bi), 0);

		const int32_t tok = 2;
		CHECK_EQ(prim->embed_tokens(&tok, 1u), 0);
		s->launch_log_count = 0;
		s->launch_gpt_oss_swiglu = 0;
		uint32_t remote_active = 0u;
		CHECK_EQ(prim->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote_active),
		         0);
		CHECK_EQ(prim->run_layer_split_moe_local(0u, 1u), 0);
		CHECK_EQ(s->launch_gpt_oss_swiglu, 1);

		/* Populate route header with local worker expert 3 so worker exercises bias slicing [2,4). */
		MoeRouteHeader hdr{};
		hdr.n_tokens = 1u;
		hdr.top_k = split_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		int32_t *rids = reinterpret_cast<int32_t *>(static_cast<uint8_t *>(bi.cpu_ptr) +
		                                            4096u + sizeof(hdr));
		float *rwts = reinterpret_cast<float *>(rids + split_cfg.n_experts_used);
		rids[0] = 0;
		rids[1] = 3;
		rwts[0] = 0.4f;
		rwts[1] = 0.6f;

		s->launch_log_count = 0;
		s->launch_gpt_oss_swiglu = 0;
		CHECK_EQ(work->run_moe_experts_from_shared(0u, 1u, shared, 0u, 4096u, 8192u, true),
		         0);
		CHECK_EQ(s->launch_gpt_oss_swiglu, 1);
		const auto split_act = swa_mock::launches_of(s, "gpt_oss_swiglu");
		CHECK_EQ(split_act.size(), 1u);
		CHECK(std::fabs(swa_mock::arg_f32(split_act[0]->args[4]) - 7.0f) < 1e-6f);
		CHECK(std::fabs(swa_mock::arg_f32(split_act[0]->args[5]) - 1.702f) < 1e-5f);
		CHECK(std::fabs(swa_mock::arg_f32(split_act[0]->args[6]) - 1.0f) < 1e-6f);
		CHECK_EQ(prim->run_layer_split_moe_finish(0u, 1u, shared, 8192u, true, true), 0);

		CHECK_EQ(macrdna_metal_buf_destroy(shared), 0);
		macrdna_metal_ctx_destroy(mctx);
		prim.reset();
		work.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 4. HIP Graph behavior:
	 *    4a. Full gpt-oss MoE (limited path) falls back to eager cleanly with 0 illegal_capture_ops.
	 *    4b. Graph-eligible model with has_attn_sinks=true + moe_router_bias_pre_gate + moe_softmax_after_topk
	 *        captures & replays gqa_attention_paged_ind and gqa_splitk_reduce with sinks! */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 2;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, fused_cfg.n_layers, 0u, 0u, 1u), 0);
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->illegal_capture_ops, 0);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}
	{
		ScopedGraphEnv on(nullptr);
		TempFile sink_tf;
		gptoss_mock::write_gptoss_gguf(sink_tf.path, /*fused_interleaved=*/false,
		                               /*include_biases=*/false);
		GgufFile sink_gguf;
		ModelConfig sink_cfg;
		CHECK_EQ(sink_gguf.open(sink_tf.path), 0);
		CHECK_EQ(sink_gguf.parse_model_config(sink_cfg), 0);
		/* Keep has_attn_sinks + moe_softmax_after_topk, use standard SwiGLU without biases/limit
		 * so the MoE layers stay graph-eligible and capture gqa_attention_paged_ind with sinks. */
		sink_cfg.ffn_act = FfnActivation::SwiGlu;
		sink_cfg.swiglu_limit = 0.0f;
		sink_cfg.moe_router_bias_pre_gate = false;
		sink_cfg.moe_gate_up_interleaved = false;

		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(sink_gguf, sink_cfg, 0u, sink_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t p = 0u; p < 3u; p++) {
			const int32_t tok = static_cast<int32_t>(p + 1u);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, sink_cfg.n_layers, 0u, p, 1u), 0);
		}
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 3);
		CHECK_EQ(s->illegal_capture_ops, 0);
		const auto nodes = graph_nodes(s);
		int ind_sinks = 0, rtr_satk = 0;
		for (const auto &n : nodes) {
			if (n.name == "gqa_attention_paged_ind") {
				CHECK(n.a[21] != 0u);
				CHECK_EQ(n.a[22], 1u); /* has_sinks */
				ind_sinks++;
			} else if (n.name == "moe_router_topk") {
				CHECK_EQ(n.a[8], 1u); /* softmax_after_topk */
				rtr_satk++;
			}
		}
		CHECK_EQ(ind_sinks, 2);
		CHECK_EQ(rtr_satk, 2);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
	}

	/* 5. Injection OOM during gpt-oss load leaves zero leaks. */
	reset_state();
	int load_mallocs = 0;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		const int base_m = get_state()->malloc_count;
		CHECK_EQ(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true),
		         0);
		load_mallocs = get_state()->malloc_count - base_m;
	}
	CHECK(load_mallocs > 10);
	for (int k = 0; k < load_mallocs; k += std::max(1, load_mallocs / 8)) {
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		get_state()->fail_malloc_after = k;
		CHECK(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true) !=
		      0);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
}

} /* namespace cinder::hip_mock_test */
