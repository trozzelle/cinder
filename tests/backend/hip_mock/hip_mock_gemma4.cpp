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

namespace gemma4_mock
{

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && gptoss_mock::register_signatures(mock) &&
	       set_signature("rmsnorm_unit_scale", "pppuuff") == 0 &&
	       set_signature("gelu_tanh_mul", "ppuuuu") == 0 &&
	       set_signature("geglu_mul", "pppu") == 0 && set_signature("vec_scale", "pQf") == 0;
}

void write_e2b_gguf(const std::string &path, bool ple_3d = false)
{
	/*
	 * 4-layer Gemma 4 E2B/E4B-style model:
	 *   L0: SWA (hd=256, n_kv_heads=2, d_ff=128)
	 *   L1: Full global (hd=512, n_kv_heads=1, d_ff=128, k_eq_v=true)
	 *   L2: SWA shared KV from L0 (hd=256, n_kv_heads=2, double-wide d_ff=256)
	 *   L3: Full shared KV from L1 (hd=512, n_kv_heads=1, double-wide d_ff=256, k_eq_v=true)
	 *   + weightless v_norm, proportional global RoPE, layer_output_scale, stateless token PLE
	 */
	const uint32_t d = 128u;
	const uint32_t nh = 4u;
	const uint32_t swa_hd = 256u;
	const uint32_t full_hd = 512u;
	const uint32_t ple_dim = 16u;
	const uint32_t vocab = 32u;
	const uint32_t ple_vocab = 24u;
	const uint32_t n_layers = 4u;
	std::mt19937 rng(4242u);

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gemma4");
	w.add_u32("gemma4.block_count", n_layers);
	w.add_u32("gemma4.context_length", 128u);
	w.add_u32("gemma4.embedding_length", d);
	w.add_u32("gemma4.attention.head_count", nh);
	w.add_u32_arr("gemma4.attention.head_count_kv", {2u, 1u, 2u, 1u});
	w.add_u32("gemma4.attention.key_length", full_hd);
	w.add_u32("gemma4.attention.key_length_swa", swa_hd);
	w.add_u32("gemma4.attention.sliding_window", 4u);
	w.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u, 1u, 0u});
	w.add_u32("gemma4.attention.shared_kv_layers", 2u);
	w.add_u32_arr("gemma4.feed_forward_length", {128u, 128u, 256u, 256u});
	w.add_u32("gemma4.embedding_length_per_layer_input", ple_dim);
	w.add_u32("gemma4.rope.dimension_count", full_hd);
	w.add_f32("gemma4.rope.freq_base", 1000000.0f);
	w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
	w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("gemma4.final_logit_softcapping", 30.0f);

	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));

	/* Proportional RoPE frequencies: partial_rotary_factor=0.25 on full_hd=512 (half=256). */
	std::vector<float> rf(full_hd / 2u, 0.0f);
	const uint32_t rot_pairs = (full_hd / 2u) / 4u;
	for (uint32_t i = 0u; i < rot_pairs; i++)
		rf[i] = std::pow(1000000.0f, static_cast<float>(i) / static_cast<float>(rot_pairs));
	w.add_f32_tensor("rope_freqs.weight", {full_hd / 2u}, rf);

	if (ple_3d) {
		w.add_f32_tensor(
			"per_layer_token_embd.weight", {ple_dim, n_layers, ple_vocab},
			cinder::test_synth::rvec(rng, n_layers * ple_dim * ple_vocab, 0.1f));
		w.add_f32_tensor("per_layer_model_proj.weight", {d, ple_dim, n_layers},
		                 cinder::test_synth::rvec(rng, d * n_layers * ple_dim, 0.1f));
	} else {
		w.add_f32_tensor(
			"per_layer_token_embd.weight", {n_layers * ple_dim, ple_vocab},
			cinder::test_synth::rvec(rng, n_layers * ple_dim * ple_vocab, 0.1f));
		w.add_f32_tensor("per_layer_model_proj.weight", {d, n_layers * ple_dim},
		                 cinder::test_synth::rvec(rng, d * n_layers * ple_dim, 0.1f));
	}
	w.add_f32_tensor("per_layer_proj_norm.weight", {ple_dim},
	                 std::vector<float>(ple_dim, 1.0f));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const bool is_swa = (l % 2u) == 0u;
		const bool owns_kv = (l < 2u);
		const uint32_t hd = is_swa ? swa_hd : full_hd;
		const uint32_t kvh = is_swa ? 2u : 1u;
		const uint32_t d_ff = (l >= 2u) ? 256u : 128u;

		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));

		w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd},
		                 cinder::test_synth::rvec(rng, d * nh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		if (owns_kv) {
			w.add_f32_tensor(p + "attn_k.weight", {d, kvh * hd},
			                 cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
			w.add_f32_tensor(p + "attn_k_norm.weight", {hd},
			                 std::vector<float>(hd, 1.0f));
			if (is_swa) {
				w.add_f32_tensor(
					p + "attn_v.weight", {d, kvh * hd},
					cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
			}
		}
		w.add_f32_tensor(p + "attn_output.weight", {nh * hd, d},
		                 cinder::test_synth::rvec(rng, nh * hd * d, 0.05f));

		w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
		                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));

		w.add_f32_tensor(p + "inp_gate.weight", {d, ple_dim},
		                 cinder::test_synth::rvec(rng, d * ple_dim, 0.05f));
		w.add_f32_tensor(p + "proj.weight", {ple_dim, d},
		                 cinder::test_synth::rvec(rng, ple_dim * d, 0.05f));
		w.add_f32_tensor(p + "post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "layer_output_scale.weight", {1u},
		                 std::vector<float>(1u, 0.75f));
	}
	CHECK(w.write(path));
}

void write_26b_moe_gguf(const std::string &path, bool fused_exps)
{
	/* 2-layer Gemma 4 26B-A4B MoE + parallel dense GeGLU:
	 *   L0: SWA (hd=256, n_kv_heads=2)
	 *   L1: Full (hd=256, n_kv_heads=1, k_eq_v=true) */
	const uint32_t d = 128u;
	const uint32_t nh = 4u;
	const uint32_t hd = 256u;
	const uint32_t d_ff = 128u;
	const uint32_t d_ff_exp = 64u;
	const uint32_t n_exp = 4u;
	const uint32_t vocab = 32u;
	std::mt19937 rng(4343u);

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gemma4");
	w.add_u32("gemma4.block_count", 2u);
	w.add_u32("gemma4.context_length", 128u);
	w.add_u32("gemma4.embedding_length", d);
	w.add_u32("gemma4.attention.head_count", nh);
	w.add_u32_arr("gemma4.attention.head_count_kv", {2u, 1u});
	w.add_u32("gemma4.attention.key_length", hd);
	w.add_u32("gemma4.attention.key_length_swa", hd);
	w.add_u32("gemma4.attention.sliding_window", 4u);
	w.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u});
	w.add_u32("gemma4.feed_forward_length", d_ff);
	w.add_u32("gemma4.expert_count", n_exp);
	w.add_u32("gemma4.expert_used_count", 2u);
	w.add_u32("gemma4.expert_feed_forward_length", d_ff_exp);
	w.add_u32("gemma4.rope.dimension_count", hd);
	w.add_f32("gemma4.rope.freq_base", 1000000.0f);
	w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
	w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);

	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));

	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const bool is_swa = (l == 0u);
		const uint32_t kvh = is_swa ? 2u : 1u;

		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "post_ffw_norm_1.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "pre_ffw_norm_2.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "post_ffw_norm_2.weight", {d}, std::vector<float>(d, 1.0f));

		w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd},
		                 cinder::test_synth::rvec(rng, d * nh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kvh * hd},
		                 cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		if (is_swa) {
			w.add_f32_tensor(p + "attn_v.weight", {d, kvh * hd},
			                 cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
		}
		w.add_f32_tensor(p + "attn_output.weight", {nh * hd, d},
		                 cinder::test_synth::rvec(rng, nh * hd * d, 0.05f));

		w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
		                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
		w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
		                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));

		w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
		                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
		w.add_f32_tensor(p + "ffn_gate_inp.scale", {d}, std::vector<float>(d, 0.5f));
		w.add_f32_tensor(p + "ffn_down_exps.scale", {n_exp},
		                 std::vector<float>(n_exp, 1.25f));
		if (fused_exps) {
			w.add_f32_tensor(
				p + "ffn_gate_up_exps.weight", {d, 2u * d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp * d, 0.05f));
		} else {
			w.add_f32_tensor(
				p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
			w.add_f32_tensor(
				p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
		}
		w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.05f));
		w.add_f32_tensor(p + "layer_output_scale.weight", {1u},
		                 std::vector<float>(1u, 0.5f));
	}
	CHECK(w.write(path));
}

} /* namespace gemma4_mock */

void test_hip_mock_gemma4(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(gemma4_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. Missing required Gemma 4 kernels fail cleanly with zero leaks. */
	static const char *const kRequiredKernels[] = {
		"rmsnorm_unit_scale",
		"gelu_tanh_mul",
	};
	reset_state();
	std::vector<int> slots;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		for (const char *want : kRequiredKernels) {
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

	/* 2. E2B/E4B synthetic test: hd=512 (non-flash paged GQA), KV sharing, k_eq_v, token PLE, Graph capture. */
	TempFile e2b_tf;
	gemma4_mock::write_e2b_gguf(e2b_tf.path);
	GgufFile e2b_gguf;
	ModelConfig e2b_cfg;
	CHECK_EQ(e2b_gguf.open(e2b_tf.path), 0);
	CHECK_EQ(e2b_gguf.parse_model_config(e2b_cfg), 0);
	CHECK(e2b_cfg.arch == ArchKind::Gemma4);
	CHECK_EQ(e2b_cfg.max_head_dim(), 512u);
	CHECK(e2b_cfg.attention_k_eq_v);
	CHECK(e2b_cfg.has_v_norm_weightless);
	CHECK(e2b_cfg.has_gemma4_ple());
	CHECK(e2b_cfg.has_layer_scalar);
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		/* Missing set_ple_tokens must be rejected. */
		const int32_t prefill_toks[3] = {1, 2, 3};
		CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b_cfg.n_layers, 0u, 0u, 3u), -EINVAL);

		/* Prefill with PLE tokens. */
		get_state()->launch_gqa_paged = 0;
		get_state()->launch_gqa_paged_splitk = 0;
		get_state()->launch_gelu_tanh_mul = 0;
		get_state()->launch_geglu_mul = 0;
		get_state()->launch_vec_scale = 0;
		CHECK_EQ(hip->set_ple_tokens_slot(0u, prefill_toks, 0u, 3u), 0);
		CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b_cfg.n_layers, 0u, 0u, 3u), 0);
		std::vector<float> logits(e2b_cfg.vocab_size, 0.0f);
		CHECK_EQ(hip->final_norm_and_lm_head(3u, true, logits.data()), 0);
		CHECK(get_state()->launch_gqa_paged + get_state()->launch_gqa_paged_splitk > 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 4);
		CHECK(get_state()->launch_geglu_mul >= 4);
		CHECK(get_state()->launch_vec_scale >= 4);

		/* Single-token decode triggers HIP Graph capture + replay cleanly (H2D PLE uploaded before graph). */
		get_state()->captures = 0;
		get_state()->graph_launches = 0;
		get_state()->illegal_capture_ops = 0;
		for (uint32_t step = 0u; step < 2u; step++) {
			const int32_t dec_tok = static_cast<int32_t>(4u + step);
			CHECK_EQ(hip->set_ple_tokens_slot(0u, &dec_tok, 3u + step, 1u), 0);
			CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, e2b_cfg.n_layers, 0u, 3u + step, 1u),
			         0);
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		}
		CHECK(get_state()->captures >= 1);
		CHECK(get_state()->graph_launches >= 1);
		CHECK_EQ(get_state()->illegal_capture_ops, 0);

		/* Batched decode with n_items=2 + set_ple_tokens_batched. */
		const BatchItem items[2] = {{0u, 5u}, {1u, 0u}};
		const int32_t batch_toks[2] = {6, 7};
		CHECK_EQ(hip->set_ple_tokens_batched(items, batch_toks, 2u), 0);
		CHECK_EQ(hip->embed_tokens(batch_toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, e2b_cfg.n_layers, items, 2u), 0);

		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 3. 26B-A4B MoE synthetic test: fused & split GeGluTanh experts + parallel dense + Gemma4TextRouter + ExpertSplit. */
	for (bool fused : {true, false}) {
		TempFile moe_tf;
		gemma4_mock::write_26b_moe_gguf(moe_tf.path, fused);
		GgufFile moe_gguf;
		ModelConfig moe_cfg;
		CHECK_EQ(moe_gguf.open(moe_tf.path), 0);
		CHECK_EQ(moe_gguf.parse_model_config(moe_cfg), 0);
		CHECK(moe_cfg.moe_parallel_dense);
		CHECK(moe_cfg.moe_router_rms_scale);
		CHECK(moe_cfg.moe_ffn_act == FfnActivation::GeGluTanh);

		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		const int32_t toks[2] = {1, 2};
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		get_state()->launch_rmsnorm_unit_scale = 0;
		get_state()->launch_log_count = 0;
		get_state()->launch_geglu_mul = 0;
		get_state()->launch_geglu_mul_rows_f32 = 0;
		CHECK_EQ(hip->run_layer_range_slot(0u, moe_cfg.n_layers, 0u, 0u, 2u), 0);
		CHECK(get_state()->launch_rmsnorm_unit_scale >= 2);
		CHECK(swa_mock::launches_of(get_state(), "moe_router_topk").size() >= 2u);
		if (fused) {
			CHECK(get_state()->launch_geglu_mul >= 2);
			CHECK(get_state()->launch_geglu_mul_rows_f32 > 0);
		} else {
			CHECK(get_state()->launch_geglu_mul > 2);
			CHECK_EQ(get_state()->launch_geglu_mul_rows_f32, 0);
		}

		const int32_t dec_tok = 3;
		CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, moe_cfg.n_layers, 0u, 2u, 1u), 0);

		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 4. ExpertSplit primary worker split MoE execution on Gemma 4 26B-A4B. */
	{
		TempFile split_tf;
		gemma4_mock::write_26b_moe_gguf(split_tf.path, /*fused_exps=*/true);
		GgufFile split_gguf;
		ModelConfig split_cfg;
		CHECK_EQ(split_gguf.open(split_tf.path), 0);
		CHECK_EQ(split_gguf.parse_model_config(split_cfg), 0);

		ScopedGraphEnv off("1");
		reset_state();
		auto pri = create_hip_backend(lib, hsaco);
		auto wrk = create_hip_backend(lib, hsaco);
		CHECK(pri != nullptr && wrk != nullptr);
		const ExpertSlice ps{0u, 2u, false, false};
		const ExpertSlice ws{2u, 4u, true, false};
		CHECK_EQ(pri->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, true, true,
		                         ps),
		         0);
		CHECK_EQ(wrk->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, false,
		                         false, ws),
		         0);
		CHECK_EQ(pri->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK_EQ(wrk->alloc_state(16u), 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK_EQ(macrdna_metal_ctx_create(&mctx), 0);
		CHECK_EQ(macrdna_metal_hip_alloc(mctx, wrk->hip_alloc_fns(), 65536u,
		                                 MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared),
		         0);
		macrdna_metal_buf_info bi{};
		CHECK_EQ(macrdna_metal_buf_get_info(shared, &bi), 0);

		const int32_t tok = 5;
		CHECK_EQ(pri->embed_tokens(&tok, 1u), 0);
		uint32_t remote_active = 0u;
		CHECK_EQ(pri->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                             4096u, true, &remote_active),
		         0);
		CHECK_EQ(pri->run_layer_split_moe_local(0u, 1u), 0);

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

		get_state()->launch_geglu_mul_rows_f32 = 0;
		CHECK_EQ(wrk->run_moe_experts_from_shared(0u, 1u, shared, 0u, 4096u, 8192u, true),
		         0);
		CHECK(get_state()->launch_geglu_mul_rows_f32 > 0);
		CHECK_EQ(pri->run_layer_split_moe_finish(0u, 1u, shared, 8192u, true, true), 0);

		macrdna_metal_buf_destroy(shared);
		macrdna_metal_ctx_destroy(mctx);
		wrk.reset();
		pri.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 5. OOM during Gemma 4 E2B load_model and ensure_scratch leaves zero leaks. */
	reset_state();
	int load_mallocs = 0;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		const int base_m = get_state()->malloc_count;
		CHECK_EQ(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true), 0);
		load_mallocs = get_state()->malloc_count - base_m;
	}
	CHECK(load_mallocs > 10);
	for (int k = 0; k < load_mallocs; k += std::max(1, load_mallocs / 6)) {
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		get_state()->fail_malloc_after = k;
		CHECK(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true) != 0);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
	{
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 1;
		get_state()->fail_malloc_after = 2;
		CHECK(hip->set_ple_tokens_slot(0u, &tok, 0u, 1u) == -ENOMEM);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 6. 3D per_layer_token_embd + 3D per_layer_model_proj + ScopePlan::disable_lookup ablation
	 *    (fresh solo, disarm after early return, mixed bind-after batch, and ExpertSplit guard). */
	{
		TempFile e2b3d_tf;
		gemma4_mock::write_e2b_gguf(e2b3d_tf.path, /*ple_3d=*/true);
		GgufFile e2b3d_gguf;
		ModelConfig e2b3d_cfg;
		CHECK_EQ(e2b3d_gguf.open(e2b3d_tf.path), 0);
		CHECK_EQ(e2b3d_gguf.parse_model_config(e2b3d_cfg), 0);

		ScopedGraphEnv off("1");
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(e2b3d_gguf, e2b3d_cfg, 0u, e2b3d_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		const int32_t toks[2] = {1, 2};
		cinder::scope::ScopePlan off_plan{};
		off_plan.disable_lookup = true;

		auto *hip_scope = hip->scope_capability();
		CHECK(hip_scope != nullptr);

		/* Fresh solo disable_lookup=true without set_ple_tokens_slot succeeds and skips gelu_tanh_mul. */
		hip_scope->set_scope_context(&off_plan, nullptr);
		get_state()->launch_gelu_tanh_mul = 0;
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b3d_cfg.n_layers, 0u, 0u, 2u), 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 0);

		/* Enabled 3D PLE runs gelu_tanh_mul on all 4 layers. */
		hip_scope->set_scope_context(nullptr, nullptr);
		get_state()->launch_gelu_tanh_mul = 0;
		CHECK_EQ(hip->set_ple_tokens_slot(0u, toks, 2u, 2u), 0);
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b3d_cfg.n_layers, 0u, 2u, 2u), 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 4);

		/* Calling set_ple_tokens_slot under disable_lookup disarms gemma4_ple_tokens_ so a
		 * subsequent opt_on step without set_ple_tokens_slot fails with -EINVAL. */
		hip_scope->set_scope_context(&off_plan, nullptr);
		CHECK_EQ(hip->set_ple_tokens_slot(0u, toks, 4u, 2u), 0);
		hip_scope->set_scope_context(nullptr, nullptr);
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b3d_cfg.n_layers, 0u, 4u, 2u), -EINVAL);

		/* Mixed 2-slot batch with bind-after set_scope_context_batched: only enabled item
		 * launches gelu_tanh_mul (1 slice per layer = 4 launches). */
		const BatchItem mitems[2] = {{0u, 4u}, {1u, 0u}};
		const cinder::scope::ScopePlan *mplans[2] = {&off_plan, nullptr};
		CHECK_EQ(hip->set_ple_tokens_batched(mitems, toks, 2u), 0);
		hip_scope->set_scope_context_batched(mplans, nullptr, 2u);
		get_state()->launch_gelu_tanh_mul = 0;
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, e2b3d_cfg.n_layers, mitems, 2u), 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 4);
		hip_scope->set_scope_context_batched(nullptr, nullptr, 0u);

		/* ExpertSplit guard: missing set_ple_tokens_slot rejected with -EINVAL in begin. */
		hip_scope->set_scope_context(&off_plan, nullptr);
		CHECK_EQ(hip->set_ple_tokens_slot(0u, toks, 5u, 1u),
		         0); /* disarms gemma4_ple_tokens_ */
		hip_scope->set_scope_context(nullptr, nullptr);
		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK_EQ(macrdna_metal_ctx_create(&mctx), 0);
		CHECK_EQ(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
		                                 MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared),
		         0);
		uint32_t remote_active = 0u;
		CHECK_EQ(hip->embed_tokens(toks, 1u), 0);
		CHECK_EQ(hip->run_layer_split_moe_begin_slot(0u, 0u, 5u, 1u, 0u, 1u, shared, 0u,
		                                             4096u, true, &remote_active),
		         -EINVAL);
		CHECK_EQ(macrdna_metal_buf_destroy(shared), 0);
		macrdna_metal_ctx_destroy(mctx);

		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
}

} /* namespace cinder::hip_mock_test */
