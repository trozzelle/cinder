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

namespace phi3_mock
{

void write_phi3_gguf(const std::string &path)
{
	cinder::test_synth::MiniGgufWriter w;
	const uint32_t d = 32u, d_ff = 64u, nh = 4u, nkv = 2u, hd = 16u, rdim = 8u;
	const uint32_t vocab = 16u, n_layers = 2u, orig_ctx = 64u, max_seq = 128u;
	const uint32_t q_dim = nh * hd, kv_dim = nkv * hd;

	w.add_str("general.architecture", "phi3");
	w.add_u32("phi3.context_length", max_seq);
	w.add_u32("phi3.embedding_length", d);
	w.add_u32("phi3.block_count", n_layers);
	w.add_u32("phi3.feed_forward_length", d_ff);
	w.add_u32("phi3.attention.head_count", nh);
	w.add_u32("phi3.attention.head_count_kv", nkv);
	w.add_u32("phi3.attention.key_length", hd);
	w.add_u32("phi3.rope.dimension_count", rdim);
	w.add_f32("phi3.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("phi3.rope.freq_base", 10000.0f);
	w.add_u32("phi3.rope.scaling.original_context_length", orig_ctx);
	w.add_str("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks(vocab);
	for (uint32_t i = 0u; i < vocab; i++)
		toks[i] = "t" + std::to_string(i);
	w.add_str_arr("tokenizer.ggml.tokens", toks);

	std::mt19937 rng(4242u);
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, static_cast<size_t>(d) * vocab, 0.2f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, static_cast<size_t>(d) * vocab, 0.2f));
	w.add_f32_tensor("rope_factors_short.weight", {rdim / 2u}, {1.0f, 1.5f, 2.0f, 2.5f});
	w.add_f32_tensor("rope_factors_long.weight", {rdim / 2u}, {2.0f, 4.0f, 8.0f, 16.0f});

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(
			p + "attn_qkv.weight", {d, q_dim + 2u * kv_dim},
			cinder::test_synth::rvec(
				rng, static_cast<size_t>(d) * (q_dim + 2u * kv_dim), 0.1f));
		w.add_f32_tensor(p + "attn_qkv.bias", {q_dim + 2u * kv_dim},
		                 cinder::test_synth::rvec(rng, q_dim + 2u * kv_dim, 0.05f));
		w.add_f32_tensor(
			p + "attn_output.weight", {q_dim, d},
			cinder::test_synth::rvec(rng, static_cast<size_t>(q_dim) * d, 0.1f));
		w.add_f32_tensor(p + "attn_output.bias", {d},
		                 cinder::test_synth::rvec(rng, d, 0.05f));
		w.add_f32_tensor(
			p + "ffn_up.weight", {d, 2u * d_ff},
			cinder::test_synth::rvec(rng, static_cast<size_t>(d) * 2u * d_ff, 0.1f));
		w.add_f32_tensor(
			p + "ffn_down.weight", {d_ff, d},
			cinder::test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.1f));
		w.add_f32_tensor(p + "ffn_down.bias", {d}, cinder::test_synth::rvec(rng, d, 0.05f));
	}
	CHECK(w.write(path));
}

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && swa_mock::register_swa_signatures(mock) &&
	       set_signature("split_qkv_rows", "ppppuuu") == 0 &&
	       set_signature("geglu_mul_rows_f32", "pppuuuu") == 0;
}

bool check_last_rope_table_h2d(const mock_hip_state *s, const std::vector<float> &expected)
{
	const size_t want_bytes = expected.size() * sizeof(float);
	for (int i = s->copy_log_count - 1; i >= 0; i--) {
		const auto &rec = s->copy_log[i];
		if (rec.kind == MOCK_HIP_COPY_H2D && rec.bytes == want_bytes &&
		    rec.dst != nullptr) {
			const float *got = static_cast<const float *>(rec.dst);
			for (size_t j = 0u; j < expected.size(); j++) {
				if (std::fabs(got[j] - expected[j]) > 1e-6f)
					return false;
			}
			return true;
		}
	}
	return false;
}

} /* namespace phi3_mock */

void test_hip_mock_phi3(const std::string &lib, const std::string &hsaco,
                        mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(phi3_mock::register_signatures(mock));

	TempFile model_tf;
	phi3_mock::write_phi3_gguf(model_tf.path);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(model_tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);
	CHECK(cfg.arch == ArchKind::Phi3);
	CHECK_EQ(cfg.rotary_dim, 8u);
	CHECK(cfg.rope_scaling.type == RopeScalingType::LongRope);
	CHECK_EQ(cfg.rope_scaling.orig_ctx, 64u);

	const uint32_t L = cfg.n_layers;
	const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
	const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;

	std::vector<float> expect_short, expect_long;
	float ms_short = 1.0f, ms_long = 1.0f;
	CHECK_EQ(compute_rope_inv_freq(cfg.rotary_dim, cfg.rope_theta, cfg.rope_scaling,
	                               expect_short, ms_short, 32u),
	         0);
	CHECK_EQ(compute_rope_inv_freq(cfg.rotary_dim, cfg.rope_theta, cfg.rope_scaling,
	                               expect_long, ms_long, 128u),
	         0);

	/* 1. Eager execution: fused QKV, fused gate_up, partial RoPE, LongRoPE short/long switching, batched decode. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, L, true, true), 0);

		/* Short regime (max_seq_len = 32 <= orig_ctx = 64). */
		s->copy_log_count = 0;
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{32u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK(phi3_mock::check_last_rope_table_h2d(s, expect_short));

		s->launch_log_count = 0;
		const std::vector<int32_t> prompt = {1, 2, 3, 4};
		CHECK_EQ(hip->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, 0u, 4u), 0);
		const int32_t dec_tok = 5;
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, 4u, 1u), 0);
		CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);

		CHECK_EQ(s->launch_split_qkv, 2 * static_cast<int>(L));
		CHECK_EQ(swa_mock::launches_of(s, "swiglu_mul").size(), 0u);
		CHECK_EQ(swa_mock::launches_of(s, "geglu_mul").size(), 0u);

		const auto splits = swa_mock::launches_of(s, "split_qkv_rows");
		CHECK_EQ(splits.size(), static_cast<size_t>(2u * L));
		CHECK_EQ(splits[0]->args[4], 4u);
		CHECK_EQ(splits[0]->args[5], q_dim);
		CHECK_EQ(splits[0]->args[6], kv_dim);
		CHECK_EQ(splits[L]->args[4], 1u);

		const auto geglus = swa_mock::launches_of(s, "geglu_mul_rows_f32");
		CHECK_EQ(geglus.size(), static_cast<size_t>(2u * L));
		CHECK_EQ(geglus[0]->args[3], 4u);
		CHECK_EQ(geglus[0]->args[4], cfg.d_ff);
		CHECK_EQ(geglus[0]->args[5], 1u); /* fused = 1 */
		CHECK_EQ(geglus[0]->args[6], 2u); /* mode = 2 (SiLU) */
		CHECK_EQ(geglus[L]->args[3], 1u);

		const auto ropes = swa_mock::launches_of(s, "rope_apply");
		CHECK_EQ(ropes.size(), static_cast<size_t>(4u * L));
		CHECK_EQ(ropes[0]->args[4], cfg.rotary_dim);
		CHECK(std::fabs(swa_mock::arg_f32(ropes[0]->args[swa_mock::kRopeMscale]) -
		                ms_short) < 1e-6f);

		/* Long regime (max_seq_len = 128 > orig_ctx = 64): re-uploads long inv_freq table. */
		s->copy_log_count = 0;
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{128u, 2u, 256u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK(phi3_mock::check_last_rope_table_h2d(s, expect_long));

		s->launch_log_count = 0;
		const int32_t btoks[2] = {6, 7};
		const BatchItem bitems[2] = {{0u, 0u}, {1u, 0u}};
		CHECK_EQ(hip->reserve_batch_kv_blocks(bitems, 2u), 0);
		CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, L, bitems, 2u), 0);
		CHECK_EQ(swa_mock::launches_of(s, "split_qkv_rows").size(), static_cast<size_t>(L));
		CHECK_EQ(swa_mock::launches_of(s, "geglu_mul_rows_f32").size(),
		         static_cast<size_t>(L));
		CHECK_EQ(swa_mock::launches_of(s, "rope_apply_batched").size(),
		         static_cast<size_t>(2u * L));

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 2. HIP Graph capture & replay: fused QKV + fused gate_up stay capture-safe, and
	 *    short -> long alloc_state_paged() invalidates & re-captures with ms_long. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, L, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{32u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		for (uint32_t pos = 0u; pos < 4u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 1u);
			std::vector<float> logits(cfg.vocab_size, 0.0f);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, pos, 1u), 0);
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		}
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 4);
		CHECK_EQ(s->illegal_capture_ops, 0);

		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "split_qkv_rows"), static_cast<int>(L));
		CHECK_EQ(count_kernel(nodes, "geglu_mul_rows_f32"), static_cast<int>(L));
		CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), static_cast<int>(2u * L));
		for (const NodeView &n : nodes) {
			if (n.name == "split_qkv_rows") {
				CHECK_EQ(n.a[4], 1u);
				CHECK_EQ(n.a[5], q_dim);
				CHECK_EQ(n.a[6], kv_dim);
			} else if (n.name == "geglu_mul_rows_f32") {
				CHECK_EQ(n.a[3], 1u);
				CHECK_EQ(n.a[4], cfg.d_ff);
				CHECK_EQ(n.a[5], 1u);
				CHECK_EQ(n.a[6], 2u);
			} else if (n.name == "rope_apply_ind") {
				CHECK_EQ(n.a[4], cfg.head_dim);
				CHECK_EQ(n.a[5], cfg.rotary_dim);
				CHECK(std::fabs(swa_mock::arg_f32(n.a[swa_mock::kRopeIndMscale]) -
				                ms_short) < 1e-6f);
			}
		}

		/* Transition short -> long regime and verify graph invalidation + re-capture with ms_long. */
		s->graph_node_log_count = 0;
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{128u, 2u, 256u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t pos = 0u; pos < 2u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 10u);
			std::vector<float> logits(cfg.vocab_size, 0.0f);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, pos, 1u), 0);
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		}
		CHECK_EQ(s->captures, 2);
		CHECK_EQ(s->graph_launches, 6);
		CHECK_EQ(s->illegal_capture_ops, 0);

		const auto long_nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(long_nodes, "rope_apply_ind"), static_cast<int>(2u * L));
		for (const NodeView &n : long_nodes) {
			if (n.name == "rope_apply_ind") {
				const float *dev = reinterpret_cast<const float *>(
					static_cast<uintptr_t>(n.a[swa_mock::kRopeIndInvFreq]));
				CHECK(dev != nullptr &&
				      std::memcmp(dev, expect_long.data(),
				                  expect_long.size() * sizeof(float)) == 0);
				CHECK(std::fabs(swa_mock::arg_f32(n.a[swa_mock::kRopeIndMscale]) -
				                ms_long) < 1e-6f);
			}
		}

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
	}
}

} /* namespace cinder::hip_mock_test */
