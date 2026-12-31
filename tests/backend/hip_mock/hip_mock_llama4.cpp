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

namespace llama4_mock
{

void write_llama4_gguf(const std::string &path, uint32_t top_k = 1u, bool fused_exps = true,
                       bool with_swiglu_limit = false)
{
	const uint32_t vocab = 32u, n_layers = 4u, d = 64u, d_ff = 96u, d_ff_exp = 64u;
	const uint32_t nh = 4u, nkv = 2u, hd = 64u;
	const uint32_t n_exp = 4u, chunk_w = 4u;
	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "llama4");
	w.add_u32("llama4.context_length", 16384u);
	w.add_u32("llama4.embedding_length", d);
	w.add_u32("llama4.block_count", n_layers);
	w.add_u32("llama4.feed_forward_length", d_ff);
	w.add_u32("llama4.expert_feed_forward_length", d_ff_exp);
	w.add_u32("llama4.expert_count", n_exp);
	w.add_u32("llama4.expert_used_count", top_k);
	w.add_u32("llama4.attention.head_count", nh);
	w.add_u32("llama4.attention.head_count_kv", nkv);
	w.add_u32("llama4.attention.key_length", hd);
	w.add_u32("llama4.attention.sliding_window", chunk_w);
	w.add_u32("llama4.no_rope_layer_interval", 4u);
	w.add_u32("llama4.interleave_moe_layer_step", 2u);
	w.add_u32("llama4.use_qk_norm", 1u);
	w.add_f32("llama4.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("llama4.rope.freq_base", 500000.0f);
	w.add_f32("llama4.attention.temperature_tuning_scale", 0.1f);
	w.add_f32("llama4.attention.temperature_tuning_floor_scale", 8192.0f);
	if (with_swiglu_limit)
		w.add_f32("llama4.swiglu_limit", 6.0f);

	std::mt19937 rng(4242u);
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

		if ((l % 2u) == 1u) {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
			                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
			if (fused_exps) {
				w.add_f32_tensor(p + "ffn_gate_up_exps.weight",
				                 {d, 2u * d_ff_exp, n_exp},
				                 cinder::test_synth::rvec(
							 rng, n_exp * 2u * d_ff_exp * d, 0.1f));
			} else {
				w.add_f32_tensor(
					p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
				w.add_f32_tensor(
					p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
			}
			w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.1f));
			w.add_f32_tensor(p + "ffn_gate_shexp.weight", {d, d_ff_exp},
			                 cinder::test_synth::rvec(rng, d * d_ff_exp, 0.1f));
			w.add_f32_tensor(p + "ffn_up_shexp.weight", {d, d_ff_exp},
			                 cinder::test_synth::rvec(rng, d * d_ff_exp, 0.1f));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {d_ff_exp, d},
			                 cinder::test_synth::rvec(rng, d_ff_exp * d, 0.1f));
		} else {
			w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.1f));
			w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.1f));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
			                 cinder::test_synth::rvec(rng, d_ff * d, 0.1f));
		}
	}
	CHECK(w.write(path));
}

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && gptoss_mock::register_signatures(mock) &&
	       set_signature("rmsnorm", "pppuufu") == 0 &&
	       set_signature("q_temp_scale", "ppuuuuufff") == 0 &&
	       set_signature("moe_scale_x_slots", "pppuuu") == 0 &&
	       set_signature("moe_sum_slots", "ppuuu") == 0 &&
	       set_signature("moe_scale_rows", "pppuuu") == 0;
}

} /* namespace llama4_mock */

void test_hip_mock_llama4(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(llama4_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. New required kernels fail backend creation cleanly when absent from HSACO. */
	static const char *const kRequiredKernels[] = {
		"q_temp_scale",
		"moe_scale_x_slots",
		"moe_sum_slots",
		"moe_scale_rows",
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

	/* 2. Llama 4 4-layer interleaved Maverick-style model (top_k=1, fused experts):
	 *    L0: RoPE + chunked(4) + dense FFN
	 *    L1: RoPE + chunked(4) + MoE (sigmoid + moe_scale_input) + shexp
	 *    L2: RoPE + chunked(4) + dense FFN
	 *    L3: NoPE + full + temp_scale + MoE (sigmoid + moe_scale_input) + shexp */
	TempFile l4_tf;
	llama4_mock::write_llama4_gguf(l4_tf.path, /*top_k=*/1u, /*fused_exps=*/true,
	                               /*with_swiglu_limit=*/false);
	GgufFile l4_gguf;
	ModelConfig l4_cfg;
	CHECK_EQ(l4_gguf.open(l4_tf.path), 0);
	CHECK_EQ(l4_gguf.parse_model_config(l4_cfg), 0);
	CHECK(l4_cfg.arch == ArchKind::Llama4);
	CHECK(l4_cfg.swa_is_chunked);
	CHECK(l4_cfg.qk_norm_weightless);
	CHECK(l4_cfg.moe_router_sigmoid);
	CHECK(l4_cfg.moe_scale_input);
	CHECK(l4_cfg.attn_temp_nope_only);
	CHECK_EQ(l4_cfg.moe_layer_count(), 2u);
	CHECK(l4_cfg.has_any_dense_ffn_layer());

	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16384u, 2u, 32768u, KvCacheType::F16,
		                                             KvCacheType::F16}),
		         0);

		/* 2a. 16-token prefill: iRoPE (6 rope_apply), post-RoPE unit QK-norm (6 weightless rmsnorm
		 *     after rope_apply), Q temp scaling on NoPE layer 3 only, chunked FlashAttention,
		 *     sigmoid moe_router_topk, and grouped moe_scale_rows. */
		s->launch_log_count = 0;
		s->launch_q_temp_scale = 0;
		s->launch_moe_scale_rows = 0;
		const std::vector<int32_t> prompt(16u, 2);
		CHECK_EQ(hip->embed_tokens(prompt.data(), 16u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, 0u, 16u), 0);

		const auto ropes = swa_mock::launches_of(s, "rope_apply");
		CHECK_EQ(ropes.size(), 6u); /* Q & K on layers 0, 1, 2; skipped on layer 3 (NoPE) */

		/* Post-RoPE weightless QK-norm: 6 rmsnorm launches with w == 0, each strictly after its rope_apply. */
		std::vector<int> rope_idx, unit_qk_idx;
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &rec = s->launch_log[i];
			if (std::strcmp(rec.name, "rope_apply") == 0)
				rope_idx.push_back(i);
			else if (std::strcmp(rec.name, "rmsnorm") == 0 && rec.args[1] == 0u)
				unit_qk_idx.push_back(i);
		}
		CHECK_EQ(rope_idx.size(), 6u);
		CHECK_EQ(unit_qk_idx.size(), 6u);
		for (size_t i = 0u; i < 6u; i++)
			CHECK(unit_qk_idx[i] > rope_idx[i]);

		CHECK_EQ(s->launch_q_temp_scale, 1);
		const auto qtemps = swa_mock::launches_of(s, "q_temp_scale");
		CHECK_EQ(qtemps.size(), 1u);
		CHECK_EQ(qtemps[0]->args[2], 16u); /* n_tokens */
		CHECK_EQ(qtemps[0]->args[5], 0u);  /* pos_base */
		CHECK_EQ(qtemps[0]->args[6], 0u);  /* is_batched */
		CHECK(std::fabs(swa_mock::arg_f32(qtemps[0]->args[7]) - 0.1f) < 1e-6f);
		CHECK(std::fabs(swa_mock::arg_f32(qtemps[0]->args[8]) - 8192.0f) < 1e-3f);

		const auto flash = swa_mock::launches_of(s, "gqa_attention_paged_flash_d64");
		CHECK_EQ(flash.size(), 4u);
		for (size_t l = 0u; l < 4u; l++) {
			CHECK_EQ(flash[l]->args[19], (l < 3u) ? 4u : 0u); /* sliding_window */
			CHECK_EQ(flash[l]->args[23], 1u);                 /* swa_is_chunked */
		}

		const auto routers = swa_mock::launches_of(s, "moe_router_topk");
		CHECK_EQ(routers.size(), 2u);
		for (const auto *r : routers)
			CHECK_EQ(r->args[9], 1u); /* sigmoid == 1 */
		CHECK_EQ(s->launch_moe_scale_rows,
		         2); /* grouped prefill scales sorted_x on both MoE layers */

		/* 2b. Single-token eager decode at pos = 8192 (chunked single-pass on L0..L2, Split-K on L3)
		 *     exercises eager moe_scale_x_slots + swa_is_chunked on paged & splitk + q_temp_scale. */
		s->launch_log_count = 0;
		s->launch_q_temp_scale = 0;
		s->launch_moe_scale_x_slots = 0;
		const int32_t tok = 3;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, 8192u, 1u), 0);
		CHECK_EQ(swa_mock::launches_of(s, "rope_apply").size(), 6u);
		CHECK_EQ(s->launch_q_temp_scale, 1);
		const auto d_qtemp = swa_mock::launches_of(s, "q_temp_scale");
		CHECK_EQ(d_qtemp[0]->args[5], 8192u); /* pos_base */
		CHECK_EQ(s->launch_moe_scale_x_slots, 2);
		const auto d_paged = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK_EQ(d_paged.size(), 3u);
		for (const auto *p : d_paged)
			CHECK_EQ(p->args[27], 1u); /* swa_is_chunked */
		const auto d_splitk_gqa =
			swa_mock::launches_of(s, "gqa_attention_paged_splitk_gqa");
		const auto d_splitk = swa_mock::launches_of(s, "gqa_attention_paged_splitk");
		CHECK(d_splitk_gqa.size() + d_splitk.size() >= 1u);
		for (const auto *sk : d_splitk_gqa)
			CHECK_EQ(sk->args[25], 1u); /* swa_is_chunked */
		for (const auto *sk : d_splitk)
			CHECK_EQ(sk->args[25], 1u); /* swa_is_chunked */

		/* 2c. Batched decode: rope_apply_batched skipped on L3, weightless QK-norm on L0..L2,
		 *     q_temp_scale batched on L3 with batch_positions_buf_, swa_is_chunked on paged. */
		s->launch_log_count = 0;
		s->launch_q_temp_scale = 0;
		const int32_t btoks[2] = {4, 5};
		const BatchItem bitems[2] = {{0u, 8193u}, {1u, 0u}};
		CHECK_EQ(hip->reserve_batch_kv_blocks(bitems, 2u), 0);
		CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, l4_cfg.n_layers, bitems, 2u), 0);
		CHECK_EQ(swa_mock::launches_of(s, "rope_apply_batched").size(), 6u);
		CHECK_EQ(s->launch_q_temp_scale, 1);
		const auto b_qtemp = swa_mock::launches_of(s, "q_temp_scale");
		CHECK_EQ(b_qtemp[0]->args[6], 1u); /* is_batched */
		CHECK(b_qtemp[0]->args[1] != 0u);  /* batch_positions_buf_ */
		const auto b_paged = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK(!b_paged.empty());
		for (const auto *p : b_paged)
			CHECK_EQ(p->args[27], 1u);

		/* 2d. Scope capture with interleaved dense/MoE: n_moe_layers == 2 (not 3),
		 *     layer 1 writes moe_idx=0 and layer 3 writes moe_idx=1. */
		scope::ScopePlan sp{};
		sp.flags = scope::kScopeCaptureRouting;
		scope::ScopeStepCapture sc{};
		CHECK(hip->scope_capability() != nullptr);
		hip->scope_capability()->set_scope_context(&sp, &sc);
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, 8194u, 1u), 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(sc.n_moe_layers, 2u);
		CHECK_EQ(sc.expert_k, 1u);
		CHECK_EQ(sc.expert_ids.size(), 2u);

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. HIP Graph capture & replay for Llama 4:
	 *    Stays graph-eligible (captures == 1, graph_launches == 3, illegal_capture_ops == 0),
	 *    skips rope_apply_ind on NoPE L3, captures weightless QK-norm after rope_apply_ind on L0..L2,
	 *    captures q_temp_scale_ind on L3, gqa_attention_paged_ind with swa_is_chunked=1,
	 *    moe_router_topk with sigmoid=1, and moe_scale_x_slots. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t p = 0u; p < 3u; p++) {
			const int32_t tok = static_cast<int32_t>(p + 1u);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, p, 1u), 0);
		}
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 3);
		CHECK_EQ(s->illegal_capture_ops, 0);
		const auto nodes = graph_nodes(s);
		int rope_ind = 0, unit_qk = 0, qtemp_ind = 0, paged_ind = 0, rtr_sig = 0,
		    scale_slots = 0;
		for (const auto &n : nodes) {
			if (n.name == "rope_apply_ind") {
				rope_ind++;
			} else if (n.name == "rmsnorm" && n.a[1] == 0u) {
				unit_qk++;
			} else if (n.name == "q_temp_scale_ind") {
				qtemp_ind++;
				CHECK(n.a[1] != 0u); /* d_step_args_ */
			} else if (n.name == "gqa_attention_paged_ind") {
				paged_ind++;
				CHECK_EQ(n.a[23], 1u); /* swa_is_chunked */
			} else if (n.name == "moe_router_topk") {
				CHECK_EQ(n.a[9], 1u); /* sigmoid */
				rtr_sig++;
			} else if (n.name == "moe_scale_x_slots") {
				scale_slots++;
			}
		}
		CHECK_EQ(rope_ind, 6);
		CHECK_EQ(unit_qk, 6);
		CHECK_EQ(qtemp_ind, 1);
		CHECK_EQ(paged_ind, 4);
		CHECK_EQ(rtr_sig, 2);
		CHECK_EQ(scale_slots, 2);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
	}

	/* 4. Mistral 3 all-layer temperature scaling (attn_temp_nope_only == false):
	 *    RoPE + q_temp_scale (eager & _ind) run on ALL 4 layers. */
	{
		ModelConfig m3_cfg = l4_cfg;
		m3_cfg.arch = ArchKind::Mistral;
		m3_cfg.layer_use_rope.clear();
		m3_cfg.qk_norm_weightless = false;
		m3_cfg.swa_is_chunked = false;
		m3_cfg.attn_temp_pos_offset = 0.0f;
		m3_cfg.attn_temp_nope_only = false;

		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, m3_cfg, 0u, m3_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 2;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, m3_cfg.n_layers, 0u, 0u, 1u), 0);
		CHECK_EQ(s->captures, 1);
		const auto nodes = graph_nodes(s);
		int rope_ind = 0, qtemp_ind = 0;
		for (const auto &n : nodes) {
			if (n.name == "rope_apply_ind")
				rope_ind++;
			else if (n.name == "q_temp_scale_ind")
				qtemp_ind++;
		}
		CHECK_EQ(rope_ind, 8);  /* Q & K on all 4 layers */
		CHECK_EQ(qtemp_ind, 4); /* Q temp scale on all 4 layers */
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 5. top_k > 1 + split gate/up + limited path (swiglu_limit > 0) + ExpertSplit on interleaved dense/MoE. */
	TempFile split_tf;
	llama4_mock::write_llama4_gguf(split_tf.path, /*top_k=*/2u, /*fused_exps=*/false,
	                               /*with_swiglu_limit=*/true);
	GgufFile split_gguf;
	ModelConfig split_cfg;
	CHECK_EQ(split_gguf.open(split_tf.path), 0);
	CHECK_EQ(split_gguf.parse_model_config(split_cfg), 0);
	split_cfg.swiglu_limit = 7.0f;
	CHECK(split_cfg.moe_scale_input);
	CHECK(split_cfg.swiglu_limit > 0.0f);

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

		/* Dense layer 0: remote_active == 0, local runs dense FFN, worker refuses dense layer. */
		const int32_t tok = 2;
		CHECK_EQ(prim->embed_tokens(&tok, 1u), 0);
		uint32_t remote_active = 99u;
		CHECK_EQ(prim->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote_active),
		         0);
		CHECK_EQ(remote_active, 0u);
		CHECK_EQ(prim->run_layer_split_moe_local(0u, 1u), 0);
		CHECK_EQ(prim->run_layer_split_moe_finish(0u, 1u, shared, 8192u, false, true), 0);
		CHECK_EQ(work->run_moe_experts_from_shared(0u, 1u, shared, 0u, 4096u, 8192u, true),
		         -EINVAL);

		/* MoE layer 1 (limited path due to swiglu_limit > 0): primary + worker both invoke moe_scale_rows. */
		CHECK_EQ(prim->run_layer_split_moe_begin_slot(1u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote_active),
		         0);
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

		s->launch_moe_scale_rows = 0;
		CHECK_EQ(work->run_moe_experts_from_shared(1u, 1u, shared, 0u, 4096u, 8192u, true),
		         0);
		CHECK_EQ(s->launch_moe_scale_rows, 1); /* pre-scaled gathered input once */
		CHECK_EQ(prim->run_layer_split_moe_finish(1u, 1u, shared, 8192u, true, true), 0);

		CHECK_EQ(macrdna_metal_buf_destroy(shared), 0);
		macrdna_metal_ctx_destroy(mctx);
		prim.reset();
		work.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 6. top_k=2 eager non-limited (moe_scale_x_slots + moe_sum_slots) + OOM zero-leak teardown. */
	{
		ModelConfig tk2_cfg = split_cfg;
		tk2_cfg.swiglu_limit = 0.0f;
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(split_gguf, tk2_cfg, 0u, tk2_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 2;
		s->launch_moe_scale_x_slots = 0;
		s->launch_moe_sum_slots = 0;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, tk2_cfg.n_layers, 0u, 0u, 1u), 0);
		CHECK_EQ(s->launch_moe_scale_x_slots, 2);
		CHECK_EQ(s->launch_moe_sum_slots, 2);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* OOM during Llama 4 load_model and ensure_scratch (moe_scale_input buffers) leaves zero leaks. */
	reset_state();
	int load_mallocs = 0;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		const int base_m = get_state()->malloc_count;
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		load_mallocs = get_state()->malloc_count - base_m;
	}
	CHECK(load_mallocs > 10);
	for (int k = 0; k < load_mallocs; k += std::max(1, load_mallocs / 8)) {
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		get_state()->fail_malloc_after = k;
		CHECK(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true) != 0);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
	{
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 1;
		get_state()->fail_malloc_after = 12; /* mid-way through ensure_scratch */
		CHECK_EQ(hip->embed_tokens(&tok, 1u), -ENOMEM);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
}

} /* namespace cinder::hip_mock_test */
