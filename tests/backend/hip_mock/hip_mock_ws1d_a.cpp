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
#include "backend/hip_mock/hip_mock_ws1d_helpers.h"

namespace cinder::hip_mock_test
{

namespace ws1d_mock
{

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && set_signature("layernorm_rows_f32", "ppppuuf") == 0 &&
	       set_signature("layernorm_heads_2d_f32", "ppuuuf") == 0 &&
	       set_signature("rmsnorm", "pppuufu") == 0 &&
	       set_signature("moe_router_noaux_tc", "ppppuuuuuuuuf") == 0 &&
	       set_signature("vec_scale", "pQf") == 0 &&
	       set_signature("logit_softcap", "pQf") == 0 &&
	       set_signature("add_residual_rmsnorm", "ppppuuf") == 0 &&
	       set_signature("matmul_f32", "ppppuuuuupu") == 0 &&
	       set_signature("matmul_gate_up_swiglu_f32", "ppppuuuuu") == 0;
}

void write_minimax_gguf(const std::string &path, uint32_t d, uint32_t nh, uint32_t nkv, uint32_t hd,
                        uint32_t rdim, uint32_t n_exp, uint32_t top_k, uint32_t d_ff_exp,
                        uint32_t vocab, uint32_t n_layers)
{
	std::mt19937 rng(5151u);
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "minimax-m2");
	w.add_u32("minimax-m2.block_count", n_layers);
	w.add_u32("minimax-m2.context_length", 128u);
	w.add_u32("minimax-m2.embedding_length", d);
	w.add_u32("minimax-m2.attention.head_count", nh);
	w.add_u32("minimax-m2.attention.head_count_kv", nkv);
	w.add_u32("minimax-m2.attention.key_length", hd);
	w.add_u32("minimax-m2.attention.value_length", hd);
	w.add_u32("minimax-m2.rope.dimension_count", rdim);
	w.add_f32("minimax-m2.rope.freq_base", 5000000.0f);
	w.add_f32("minimax-m2.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_u32("minimax-m2.expert_count", n_exp);
	w.add_u32("minimax-m2.expert_used_count", top_k);
	w.add_u32("minimax-m2.expert_feed_forward_length", d_ff_exp);

	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;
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
		                 cinder::test_synth::rvec(rng, d * q_dim, 0.05f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
		w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
		w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
		                 cinder::test_synth::rvec(rng, q_dim * d, 0.05f));
		w.add_f32_tensor(p + "attn_q_norm.weight", {q_dim},
		                 std::vector<float>(q_dim, 1.0f));
		w.add_f32_tensor(p + "attn_k_norm.weight", {kv_dim},
		                 std::vector<float>(kv_dim, 1.0f));
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
		                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
		w.add_f32_tensor(p + "exp_probs_b.bias", {n_exp},
		                 cinder::test_synth::rvec(rng, n_exp, 0.2f));
		w.add_f32_tensor(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
		w.add_f32_tensor(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.05f));
	}
	CHECK(w.write(path));
}

void write_command_r_gguf(const std::string &path, uint32_t d, uint32_t nh, uint32_t nkv,
                          uint32_t hd, uint32_t d_ff, uint32_t vocab, uint32_t n_layers,
                          float logit_scale)
{
	std::mt19937 rng(6161u);
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "command-r");
	w.add_u32("command-r.block_count", n_layers);
	w.add_u32("command-r.context_length", 128u);
	w.add_u32("command-r.embedding_length", d);
	w.add_u32("command-r.feed_forward_length", d_ff);
	w.add_u32("command-r.attention.head_count", nh);
	w.add_u32("command-r.attention.head_count_kv", nkv);
	w.add_u32("command-r.attention.key_length", hd);
	w.add_u32("command-r.attention.value_length", hd);
	w.add_u32("command-r.rope.dimension_count", hd);
	w.add_f32("command-r.rope.freq_base", 10000.0f);
	w.add_f32("command-r.attention.layer_norm_epsilon", 1e-5f);
	w.add_f32("command-r.logit_scale", logit_scale);

	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, static_cast<size_t>(d) * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
		                 cinder::test_synth::rvec(rng, d * q_dim, 0.05f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
		w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
		w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
		                 cinder::test_synth::rvec(rng, q_dim * d, 0.05f));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd, nh},
		                 std::vector<float>(q_dim, 1.0f));
		w.add_f32_tensor(p + "attn_k_norm.weight", {hd, nkv},
		                 std::vector<float>(kv_dim, 1.0f));
		w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
		                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));
	}
	CHECK(w.write(path));
}

void write_command_a_gguf(const std::string &path, uint32_t d, uint32_t nh, uint32_t nkv,
                          uint32_t hd, uint32_t d_ff, uint32_t vocab, uint32_t n_layers,
                          uint32_t sliding_window, uint32_t swa_pattern, float logit_scale)
{
	std::mt19937 rng(7171u);
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "cohere2");
	w.add_u32("cohere2.block_count", n_layers);
	w.add_u32("cohere2.context_length", 128u);
	w.add_u32("cohere2.embedding_length", d);
	w.add_u32("cohere2.feed_forward_length", d_ff);
	w.add_u32("cohere2.attention.head_count", nh);
	w.add_u32("cohere2.attention.head_count_kv", nkv);
	w.add_u32("cohere2.attention.key_length", hd);
	w.add_u32("cohere2.attention.value_length", hd);
	w.add_u32("cohere2.rope.dimension_count", hd);
	w.add_f32("cohere2.rope.freq_base", 10000.0f);
	w.add_f32("cohere2.attention.layer_norm_epsilon", 1e-5f);
	w.add_f32("cohere2.logit_scale", logit_scale);
	w.add_u32("cohere2.attention.sliding_window", sliding_window);
	w.add_u32("cohere2.attention.sliding_window_pattern", swa_pattern);

	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
		                 cinder::test_synth::rvec(rng, d * q_dim, 0.05f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
		w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
		w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
		                 cinder::test_synth::rvec(rng, q_dim * d, 0.05f));
		w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
		                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));
	}
	CHECK(w.write(path));
}

int count_log(const mock_hip_launch_record *log, int n, const char *name)
{
	int c = 0;
	for (int i = 0; i < n; i++) {
		if (std::strcmp(log[i].name, name) == 0)
			c++;
	}
	return c;
}

int first_log_index(const mock_hip_launch_record *log, int n, const char *name)
{
	for (int i = 0; i < n; i++) {
		if (std::strcmp(log[i].name, name) == 0)
			return i;
	}
	return -1;
}

} /* namespace ws1d_mock */

void test_hip_mock_ws1d_part2(const std::string &lib, const std::string &hsaco,
                              mock_hip_state *(*get_state)(), void (*reset_state)(),
                              const char *(*function_name)(int));

void test_hip_mock_ws1d(const std::string &lib, const std::string &hsaco,
                        mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(ws1d_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. Required layernorm_heads_2d_f32 kernel lookup + missing-symbol rollback. */
	reset_state();
	int ln2d_slot = -1;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		for (int i = 0; i < get_state()->get_fn_calls; i++) {
			if (std::strcmp(function_name(i), "layernorm_heads_2d_f32") == 0)
				ln2d_slot = i;
		}
		CHECK(ln2d_slot >= 0);
	}
	reset_state();
	get_state()->fail_get_fn_index = ln2d_slot;
	CHECK(create_hip_backend(lib, hsaco) == nullptr);
	CHECK_EQ(get_state()->module_unload_count, 1);
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 2. MiniMax-M2: full-dim QK rmsnorm, moe_router_noaux_tc, validate_mla_support bounds,
	 *    batched decode, HIP Graph capture/replay, and zero-leak teardown. */
	{
		const uint32_t d = 64u, nh = 4u, nkv = 2u, hd = 16u, rdim = 8u;
		const uint32_t n_exp = 8u, top_k = 2u, d_ff_exp = 32u, vocab = 32u;
		const uint32_t q_dim = nh * hd, kv_dim = nkv * hd;
		TempFile mm_tf;
		ws1d_mock::write_minimax_gguf(mm_tf.path, d, nh, nkv, hd, rdim, n_exp, top_k,
		                              d_ff_exp, vocab, 2u);
		GgufFile mm_gguf;
		ModelConfig mm_cfg;
		CHECK_EQ(mm_gguf.open(mm_tf.path), 0);
		CHECK_EQ(mm_gguf.parse_model_config(mm_cfg), 0);
		CHECK(mm_cfg.arch == ArchKind::MiniMaxM2);
		CHECK(mm_cfg.qk_norm_full_dim);
		CHECK(mm_cfg.uses_noaux_tc_router());
		CHECK(!mm_cfg.uses_mla());

		/* 2a. validate_mla_support rejects out-of-bounds noaux_tc configs even without MLA
		 *     before touching device state (kMlaRouterMaxTopK=64, kMlaRouterMaxGroups=128). */
		{
			TempFile mm65_tf;
			ws1d_mock::write_minimax_gguf(mm65_tf.path, 16u, 2u, 2u, 8u, 4u, 65u, 2u,
			                              8u, 16u, 1u);
			GgufFile mm65_gguf;
			ModelConfig mm65_cfg;
			CHECK_EQ(mm65_gguf.open(mm65_tf.path), 0);
			CHECK_EQ(mm65_gguf.parse_model_config(mm65_cfg), 0);
			for (int kind = 0; kind < 2; kind++) {
				ModelConfig bad = mm65_cfg;
				if (kind == 0)
					bad.n_experts_used = 65u; /* > kMlaRouterMaxTopK (64) */
				else
					bad.n_group = 129u; /* > kMlaRouterMaxGroups (128) */
				reset_state();
				auto hip = create_hip_backend(lib, hsaco);
				CHECK(hip != nullptr);
				const int mallocs = get_state()->malloc_count;
				const int copies = get_state()->memcpy_count;
				CHECK_EQ(hip->load_model(mm65_gguf, bad, 0u, bad.n_layers, true,
				                         true),
				         -ENOTSUP);
				CHECK_EQ(get_state()->malloc_count, mallocs);
				CHECK_EQ(get_state()->memcpy_count, copies);
				hip.reset();
				CHECK_EQ(get_state()->active_allocs, 0);
			}
		}

		/* 2b. Eager prefill (n_tokens=3), single-slot decode, and 2-slot batched decode. */
		{
			ScopedGraphEnv off("1");
			reset_state();
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(mm_gguf, mm_cfg, 0u, mm_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);

			auto verify_minimax_step = [&](const mock_hip_launch_record *log, int n,
			                               uint32_t expected_toks) {
				int q_norm_hits = 0, k_norm_hits = 0, noaux_hits = 0;
				for (int i = 0; i < n; i++) {
					const auto &r = log[i];
					if (std::strcmp(r.name, "rmsnorm") == 0) {
						CHECK(r.n_args >= 5);
						const uint32_t n_rows =
							static_cast<uint32_t>(r.args[3]);
						const uint32_t dim =
							static_cast<uint32_t>(r.args[4]);
						/* Full-dim QK norm uses n_rows==expected_toks,
						 * never per-head dim==hd. */
						CHECK(dim != hd);
						if (n_rows == expected_toks && dim == q_dim &&
						    r.args[0] == r.args[2])
							q_norm_hits++;
						if (n_rows == expected_toks && dim == kv_dim &&
						    r.args[0] == r.args[2])
							k_norm_hits++;
					} else if (std::strcmp(r.name, "moe_router_noaux_tc") ==
					           0) {
						CHECK(r.n_args >= 12);
						CHECK_EQ(r.args[4], expected_toks);
						CHECK_EQ(r.args[5], n_exp);
						CHECK_EQ(r.args[6], top_k);
						CHECK_EQ(r.args[10], 1u); /* use_sigmoid */
						CHECK_EQ(r.args[11], 1u); /* has_bias */
						noaux_hits++;
					}
				}
				CHECK_EQ(q_norm_hits, 2);
				CHECK_EQ(k_norm_hits, 2);
				CHECK_EQ(noaux_hits, 2);
				CHECK_EQ(ws1d_mock::count_log(log, n, "moe_router_topk"), 0);
			};

			const int32_t prefill_toks[3] = {1, 2, 3};
			get_state()->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, mm_cfg.n_layers, 0u, 0u, 3u), 0);
			verify_minimax_step(get_state()->launch_log, get_state()->launch_log_count,
			                    3u);

			const int32_t dec_tok = 4;
			get_state()->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, mm_cfg.n_layers, 0u, 3u, 1u), 0);
			verify_minimax_step(get_state()->launch_log, get_state()->launch_log_count,
			                    1u);

			const BatchItem bitems[2] = {{0u, 4u}, {1u, 0u}};
			const int32_t btoks[2] = {5, 6};
			get_state()->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
			CHECK_EQ(hip->run_layer_range_batched(0u, mm_cfg.n_layers, bitems, 2u), 0);
			verify_minimax_step(get_state()->launch_log, get_state()->launch_log_count,
			                    2u);

			hip.reset();
			CHECK_EQ(get_state()->active_allocs, 0);
		}

		/* 2c. MiniMax-M2 HIP Graph capture + replay. */
		{
			ScopedGraphEnv on(nullptr);
			reset_state();
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(mm_gguf, mm_cfg, 0u, mm_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 1u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);
			for (uint32_t step = 0u; step < 2u; step++) {
				const int32_t tok = static_cast<int32_t>(1u + step);
				CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
				CHECK_EQ(hip->run_layer_range_slot(0u, mm_cfg.n_layers, 0u, step,
				                                   1u),
				         0);
			}
			mock_hip_state *st = get_state();
			CHECK_EQ(st->captures, 1);
			CHECK(st->graph_launches >= 1);
			CHECK_EQ(st->illegal_capture_ops, 0);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "moe_router_noaux_tc"),
			         2);
			/* Layer 0 attn_norm + 2*(Q,K full-dim norms) = 5 rmsnorm; remaining norms fuse into add_residual_rmsnorm. */
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "rmsnorm"),
			         5);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "add_residual_rmsnorm"),
			         3);
			hip.reset();
			CHECK_EQ(get_state()->active_allocs, 0);
		}
	}

	test_hip_mock_ws1d_part2(lib, hsaco, get_state, reset_state, function_name);
}

} /* namespace cinder::hip_mock_test */
