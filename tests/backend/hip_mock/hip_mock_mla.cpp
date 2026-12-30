#include "backend/hip_mock/hip_mock_glm5_helpers.h"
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

template <typename T> void mla_put(std::vector<uint8_t> &b, T v)
{
	uint8_t raw[sizeof(T)];
	std::memcpy(raw, &v, sizeof(T));
	b.insert(b.end(), raw, raw + sizeof(T));
}

void mla_put_str(std::vector<uint8_t> &b, const std::string &s)
{
	mla_put<uint64_t>(b, s.size());
	b.insert(b.end(), s.begin(), s.end());
}

/* Synthetic F32 `deepseek2` checkpoint: layer 0 dense, layer 1 MoE + shared expert + score-correction bias, and an
 * optional embedded MTP block (blk.2). The weights are zero: the mock never executes a kernel. */
void write_minimal_deepseek2_gguf(const TempFile &tf, const MlaGgufSpec &s)
{
	std::vector<uint8_t> kv;
	uint64_t n_kv = 0u;
	auto key = [&](const std::string &k, uint32_t type) {
		mla_put_str(kv, k);
		mla_put<uint32_t>(kv, type);
		n_kv++;
	};
	auto k_u32 = [&](const std::string &k, uint32_t v) {
		key(k, 4u);
		mla_put<uint32_t>(kv, v);
	};
	auto k_f32 = [&](const std::string &k, float v) {
		key(k, 6u);
		mla_put<float>(kv, v);
	};
	auto k_bool = [&](const std::string &k, bool v) {
		key(k, 7u);
		mla_put<uint8_t>(kv, v ? 1u : 0u);
	};
	auto k_str = [&](const std::string &k, const std::string &v) {
		key(k, 8u);
		mla_put_str(kv, v);
	};

	const uint32_t dq = s.nope + s.rope;
	const std::string a = "deepseek2.";
	k_str("general.architecture", "deepseek2");
	k_u32(a + "block_count", 2u + (s.mtp ? 1u : 0u));
	k_u32(a + "context_length", 256u);
	k_u32(a + "embedding_length", s.D);
	k_u32(a + "feed_forward_length", s.dense_ff);
	k_u32(a + "attention.head_count", s.H);
	k_u32(a + "attention.head_count_kv", 1u);
	k_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f);
	k_f32(a + "rope.freq_base", 10000.0f);
	k_u32(a + "leading_dense_block_count", 1u);
	k_u32(a + "attention.q_lora_rank", s.qlora);
	k_u32(a + "attention.kv_lora_rank", s.kvl);
	k_u32(a + "attention.key_length", s.kvl + s.rope);
	k_u32(a + "attention.value_length", s.kvl);
	k_u32(a + "attention.key_length_mla", dq);
	k_u32(a + "attention.value_length_mla", s.v);
	k_u32(a + "rope.dimension_count", s.rope);
	k_u32(a + "expert_feed_forward_length", s.d_ff_exp);
	k_u32(a + "expert_count", s.n_exp);
	k_u32(a + "expert_used_count", s.top_k);
	k_u32(a + "expert_shared_count", 1u);
	k_f32(a + "expert_weights_scale", 1.5f);
	k_bool(a + "expert_weights_norm", true);
	k_u32(a + "expert_gating_func", 2u);
	if (s.mtp)
		k_u32(a + "nextn_predict_layers", 1u);

	struct TInfo {
		std::string name;
		std::vector<uint64_t> dims;
	};
	std::vector<TInfo> ts;
	auto t = [&](const std::string &name, std::vector<uint64_t> dims) {
		ts.push_back(TInfo{name, std::move(dims)});
	};
	auto add_layer = [&](const std::string &p, bool moe) {
		const uint64_t d_sh = static_cast<uint64_t>(s.d_ff_exp);
		t(p + "attn_norm.weight", {s.D});
		t(p + "attn_q_a.weight", {s.D, s.qlora});
		t(p + "attn_q_a_norm.weight", {s.qlora});
		t(p + "attn_q_b.weight", {s.qlora, static_cast<uint64_t>(s.H) * dq});
		t(p + "attn_kv_a_mqa.weight", {s.D, static_cast<uint64_t>(s.kvl) + s.rope});
		t(p + "attn_kv_a_norm.weight", {s.kvl});
		t(p + "attn_kv_b.weight", {s.kvl, static_cast<uint64_t>(s.H) * (s.nope + s.v)});
		t(p + "attn_output.weight", {static_cast<uint64_t>(s.H) * s.v, s.D});
		t(p + "ffn_norm.weight", {s.D});
		if (!moe) {
			t(p + "ffn_gate.weight", {s.D, s.dense_ff});
			t(p + "ffn_up.weight", {s.D, s.dense_ff});
			t(p + "ffn_down.weight", {s.dense_ff, s.D});
			return;
		}
		t(p + "ffn_gate_inp.weight", {s.D, s.n_exp});
		t(p + "exp_probs_b.bias", {s.n_exp});
		t(p + "ffn_gate_exps.weight", {s.D, s.d_ff_exp, s.n_exp});
		t(p + "ffn_up_exps.weight", {s.D, s.d_ff_exp, s.n_exp});
		t(p + "ffn_down_exps.weight", {s.d_ff_exp, s.D, s.n_exp});
		t(p + "ffn_gate_shexp.weight", {s.D, d_sh});
		t(p + "ffn_up_shexp.weight", {s.D, d_sh});
		t(p + "ffn_down_shexp.weight", {d_sh, s.D});
	};
	t("token_embd.weight", {s.D, s.vocab});
	t("output_norm.weight", {s.D});
	t("output.weight", {s.D, s.vocab});
	add_layer("blk.0.", false);
	add_layer("blk.1.", true);
	if (s.mtp) {
		add_layer("blk.2.", true);
		t("blk.2.nextn.eh_proj.weight", {2u * s.D, s.D});
		t("blk.2.nextn.enorm.weight", {s.D});
		t("blk.2.nextn.hnorm.weight", {s.D});
		t("blk.2.nextn.shared_head_norm.weight", {s.D});
	}

	std::vector<uint8_t> out;
	mla_put<uint32_t>(out, 0x46554747u);
	mla_put<uint32_t>(out, 3u);
	mla_put<uint64_t>(out, ts.size());
	mla_put<uint64_t>(out, n_kv);
	out.insert(out.end(), kv.begin(), kv.end());
	size_t rel = 0u;
	for (const auto &ti : ts) {
		mla_put_str(out, ti.name);
		mla_put<uint32_t>(out, static_cast<uint32_t>(ti.dims.size()));
		size_t n = 1u;
		for (uint64_t d : ti.dims) {
			mla_put<uint64_t>(out, d);
			n *= static_cast<size_t>(d);
		}
		mla_put<uint32_t>(out, static_cast<uint32_t>(GgmlType::F32));
		mla_put<uint64_t>(out, rel);
		rel = (rel + n * sizeof(float) + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0u);
	out.resize(out.size() + rel, 0u);
	(void)tf.write_bytes(out.data(), out.size());
}

const mock_hip_launch_record *mla_find(const mock_hip_state *st, const char *name, int nth)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0 && nth-- == 0)
			return &st->launch_log[i];
	}
	return nullptr;
}

uint32_t mla_f32_bits(float f)
{
	uint32_t b = 0u;
	std::memcpy(&b, &f, sizeof(b));
	return b;
}

/*
 * HipBackend DeepSeek-family MLA on the mock runtime: the ENOTSUP guard is gone, the ten MLA kernel symbols are
 * required, weight upload / state / scratch allocation roll back without leaks, and the launch structure of
 * decompressed prefill, absorbed decode, Scalar-path chunked prefill, batched slots, expert-split, embedded MTP,
 * snapshots, prefix sharing and the HIP Graph eager fallback is the one the kernels' contract expects.
 */
void test_hip_mla(const std::string &mock_lib_path, const std::string &hsaco_path,
                  mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	CHECK(function_name != nullptr && set_sig != nullptr);
	/* Launch-argument layouts asserted below: p pointer, u uint32_t, f float. */
	CHECK(set_sig("moe_router_noaux_tc",
	              (std::string(4u, 'p') + std::string(8u, 'u') + "f").c_str()) == 0);
	CHECK(set_sig("mla_kv_commit",
	              (std::string(6u, 'p') + std::string(11u, 'u') + "f").c_str()) == 0);
	CHECK(set_sig("mla_decode_splitk_p1",
	              (std::string(8u, 'p') + std::string(14u, 'u') + "f").c_str()) == 0);
	CHECK(set_sig("glm5_moe_gather_rows", "pppuu") == 0);

	MlaGgufSpec spec;
	TempFile tf;
	write_minimal_deepseek2_gguf(tf, spec);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.is_deepseek_mla());
	CHECK_EQ(cfg.n_layers, 2);
	const unsigned H = cfg.n_heads;
	std::vector<int32_t> toks(64u);
	for (size_t i = 0u; i < toks.size(); i++)
		toks[i] = static_cast<int32_t>(i % cfg.vocab_size);

	/* 1. The MLA kernel symbols are required: each missing one fails creation with the module unloaded. */
	static const char *const kMlaKernels[] = {
		"mla_rope_interleaved", "mla_kv_commit",     "mla_gather_latent",
		"mla_absorb_q_proj",    "mla_absorb_o_proj", "mla_decode_splitk_p1",
		"mla_decode_splitk_p2", "mla_prefill_flash", "moe_router_noaux_tc",
		"mla_swiglu_limit",
	};
	reset_state();
	std::vector<int> mla_slots;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		for (const char *want : kMlaKernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			mla_slots.push_back(found);
		}
	}
	for (int slot : mla_slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(mock_lib_path, hsaco_path) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. Load (RoPE, q_lora, dense layer 0, MoE layer 1 with shared expert + router bias), then the dispatch of
	 *    decompressed prefill / absorbed decode / Scalar-path chunks / batched slots / snapshots / prefix sharing. */
	reset_state();
	int total_mallocs = 0;
	int total_h2d = 0;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(64u, 4u) == 0);
		mock_hip_state *st = get_state();

		/* 16 tokens: decompressed prefill (gather -> kv_b matmul -> flash) on both layers, noaux_tc on the MoE one */
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 16u) == 0);
		CHECK_EQ(s1b_count(st, "mla_rope_interleaved"), 4);
		CHECK(s1b_all_launches(st, "mla_kv_commit", 2, 16u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_gather_latent", 2, 16u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_prefill_flash", 2, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_absorb_q_proj"), 0);
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p1"), 0);
		CHECK_EQ(s1b_count(st, "gqa_attention_paged"), 0);
		CHECK_EQ(s1b_count(st, "moe_router_topk"), 0);
		CHECK_EQ(s1b_count(st, "mla_swiglu_limit"), 0);
		CHECK(s1b_all_launches(st, "moe_router_noaux_tc", 1, 16u, 1u, 128u));
		const mock_hip_launch_record *router = mla_find(st, "moe_router_noaux_tc");
		CHECK(router != nullptr);
		CHECK_EQ(router->n_args, 13);
		CHECK_EQ(router->args[4], 16);
		CHECK_EQ(router->args[5], cfg.n_experts);
		CHECK_EQ(router->args[6], cfg.n_experts_used);
		CHECK_EQ(router->args[7], cfg.n_group);
		CHECK_EQ(router->args[8], cfg.topk_group);
		CHECK_EQ(router->args[9], cfg.norm_topk_prob ? 1 : 0);
		CHECK_EQ(router->args[10], cfg.moe_router_sigmoid ? 1 : 0);
		CHECK_EQ(router->args[11], 1); /* the checkpoint carries exp_probs_b.bias */
		CHECK_EQ(router->args[12] & 0xffffffffull, mla_f32_bits(cfg.routed_scaling_factor));
		const mock_hip_launch_record *commit = mla_find(st, "mla_kv_commit");
		CHECK(commit != nullptr);
		CHECK_EQ(commit->n_args, 18);
		CHECK_EQ(commit->args[6], 16);                     /* n_tokens */
		CHECK_EQ(commit->args[7], cfg.mla.kv_lora_rank);   /* kv_lora */
		CHECK_EQ(commit->args[8], cfg.mla.rope_dim());     /* rope_dim */
		CHECK_EQ(commit->args[9], cfg.mla.kv_row_elems()); /* raw_stride */
		CHECK_EQ(commit->args[10], 0);                     /* slot_id */
		CHECK_EQ(commit->args[11], 0);                     /* pos_base */
		CHECK_EQ(commit->args[13], static_cast<uint32_t>(KvCacheType::F16));
		CHECK_EQ(commit->args[14], cfg.mla.kv_row_elems() * 2u); /* one F16 row */
		CHECK_EQ(commit->args[15], 0);                           /* not batched */
		CHECK_EQ(commit->args[16], 0);                           /* paged, not contiguous */

		/* decode at pos 16: absorbed (q projection -> Split-K p1 -> p2 -> o projection), no gather / flash */
		const int32_t one = 3;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 16u, 1u) == 0);
		CHECK(s1b_all_launches(st, "mla_absorb_q_proj", 2, H, 1u, 128u));
		CHECK(s1b_all_launches(st, "mla_decode_splitk_p1", 2, H, 1u, 128u));
		CHECK(s1b_all_launches(st, "mla_decode_splitk_p2", 2, H, 1u, 128u));
		CHECK(s1b_all_launches(st, "mla_absorb_o_proj", 2, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_gather_latent"), 0);
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		const mock_hip_launch_record *p1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(p1 != nullptr);
		CHECK_EQ(p1->n_args, 23);
		CHECK_EQ(p1->args[8], 1); /* n_items */
		CHECK_EQ(p1->args[10], cfg.mla.kv_lora_rank);
		CHECK_EQ(p1->args[15], 16); /* pos_base */
		CHECK_EQ(p1->args[19], 0);  /* not batched */
		CHECK_EQ(p1->args[20], 0);  /* paged cache */
		CHECK_EQ(p1->args[21], 1);  /* one split below the Split-K threshold */

		/* Scalar path: 20 tokens of a fresh slot attend absorbed in sub-chunks of 16 + 4 items, never decompressed */
		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(hip->embed_tokens(toks.data(), 20u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 20u) == 0);
		CHECK_EQ(s1b_count(st, "mla_absorb_q_proj"), 4);
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		CHECK_EQ(s1b_count(st, "mla_gather_latent"), 0);
		CHECK_EQ(mla_find(st, "mla_absorb_q_proj", 0)->gy, 16u);
		CHECK_EQ(mla_find(st, "mla_absorb_q_proj", 1)->gy, 4u);
		CHECK(hip->set_matmul_path(MatmulPath::Auto) == 0);

		/* batched decode of slots 0 (pos 17) and 1 (pos 20): one launch per kernel covers both items */
		const BatchItem items[2] = {{0u, 17u}, {1u, 20u}};
		const int32_t btoks[2] = {4, 5};
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0);
		CHECK(s1b_all_launches(st, "mla_absorb_q_proj", 2, H, 2u, 128u));
		CHECK(s1b_all_launches(st, "mla_kv_commit", 2, 2u, 1u, 256u));
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		const mock_hip_launch_record *bp1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(bp1 != nullptr);
		CHECK_EQ(bp1->args[8], 2);  /* n_items */
		CHECK_EQ(bp1->args[19], 1); /* batched */
		const mock_hip_launch_record *bcommit = mla_find(st, "mla_kv_commit");
		CHECK(bcommit != nullptr);
		CHECK_EQ(bcommit->args[15], 1);

		/* snapshot of slot 0 (17 tokens): the latent K plane only, no V plane; restores into another slot */
		StateSnapshot snap;
		CHECK(hip->capture_state_snapshot_slot(0u, 17u, 0u, snap) == 0);
		CHECK_EQ(snap.seq_len, 17);
		CHECK_EQ(snap.payload.size(),
		         sizeof(StateSnapshotHeader) + 2u * 17u * cfg.mla.kv_row_elems() * 2u);
		CHECK(hip->restore_state_snapshot_slot(2u, snap, 0u, 0u) == 0);

		/* prefix sharing: slot 3 pins slot 1's first full block; a write inside that sealed shared block is refused
		 * (-EINVAL, no kernel launched), the first token after the pinned prefix decodes normally */
		CHECK(hip->commit_full_kv_blocks(1u, toks.data(), 0u, 20u) == 0);
		uint32_t matched = 0u;
		CHECK(hip->match_and_pin_prefix_blocks(3u, toks.data(), 20u, matched) == 0);
		CHECK_EQ(matched, 16);
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 3u, 8u, 1u) == -EINVAL);
		CHECK_EQ(s1b_count(st, "mla_kv_commit"), 0);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 3u, 16u, 1u) == 0);
		CHECK_EQ(s1b_count(st, "mla_kv_commit"), 2);
		CHECK(hip->sync() == 0);
		total_mallocs = st->malloc_count;
		total_h2d = st->memcpy_count;
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 3. A hipMalloc / hipMemcpyAsync failure at ANY step of load + state + first prefill leaks nothing. */
	CHECK(total_mallocs > 20);
	for (int mode = 0; mode < 2; mode++) {
		const int limit = mode == 0 ? total_mallocs : total_h2d;
		for (int k = 0; k < limit; k++) {
			reset_state();
			if (mode == 0)
				get_state()->fail_malloc_after = k;
			else
				get_state()->fail_memcpy_after = k;
			{
				auto hip = create_hip_backend(mock_lib_path, hsaco_path);
				if (hip) {
					int rc = hip->load_model(gguf, cfg, 0u, cfg.n_layers, true,
					                         true);
					if (rc == 0)
						rc = hip->alloc_state_slots(64u, 4u);
					if (rc == 0)
						rc = hip->embed_tokens(toks.data(), 16u);
					if (rc == 0)
						rc = hip->run_layer_range(0u, cfg.n_layers, 0u,
						                          16u);
					if (rc != 0)
						CHECK(rc < 0);
					(void)hip->sync();
				}
			}
			CHECK_EQ(get_state()->active_allocs, 0);
		}
	}

	/* 4. HIP Graph decode stays eager for MLA: no capture is attempted even with graphs enabled. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(64u) == 0);
		mock_hip_state *st = get_state();
		for (uint32_t pos = 0u; pos < 3u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 1u);
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0);
			CHECK(s1b_count(st, "mla_absorb_q_proj") == 2);
		}
		CHECK_EQ(st->capture_begin_calls, 0);
		CHECK_EQ(st->captures, 0);
		CHECK_EQ(st->graph_launches, 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5. Models the kernels cannot serve fail with -ENOTSUP before any device state changes. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		mock_hip_state *st = get_state();
		const int mallocs = st->malloc_count;
		const int copies = st->memcpy_count;
		ModelConfig many_groups = cfg;
		many_groups.n_group = 129u;
		many_groups.topk_group = 1u;
		CHECK(hip->load_model(gguf, many_groups, 0u, many_groups.n_layers, true, true) ==
		      -ENOTSUP);
		CHECK_EQ(st->malloc_count, mallocs);
		CHECK_EQ(st->memcpy_count, copies);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5b. A routed-expert swiglu_limit runs the clamped per-expert path: the 16 tokens' top-k rows are gathered by expert,
	 *     activated by the clamp kernel and scattered back (the dense / shared FFNs clamp too). */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		ModelConfig limited = cfg;
		limited.swiglu_limit = 4.0f;
		CHECK(hip->load_model(gguf, limited, 0u, limited.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(64u, 4u) == 0);
		mock_hip_state *st = get_state();
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, limited.n_layers, 0u, 16u) == 0);
		const int gathers = s1b_count(st, "glm5_moe_gather_rows");
		CHECK(gathers >= 1);
		CHECK_EQ(s1b_count(st, "glm5_moe_scatter_add"), gathers);
		uint64_t rows = 0u;
		for (int i = 0; i < gathers; i++)
			rows += mla_find(st, "glm5_moe_gather_rows", i)->args[3] & 0xffffffffull;
		CHECK_EQ(
			rows,
			16u * limited.n_experts_used); /* the mock router leaves every id at expert 0 */
		CHECK(s1b_count(st, "mla_swiglu_limit") +
		              s1b_count(st, "glm5_swiglu_limit_fused") >=
		      gathers + 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5c. Multi-slot verify_batched with n_items > mla_abs_items() (16) offsets batch_slots_buf_ and
	 *     batch_positions_buf_ across sub-chunks (16 + 16 + 3) in mla_attend_absorbed(). */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(64u, 4u) == 0);
		mock_hip_state *st = get_state();

		std::vector<BatchItem> vitems;
		for (uint32_t s = 0u; s < 3u; s++) {
			for (uint32_t p = 0u; p < 10u; p++)
				vitems.push_back({s, p});
		}
		for (uint32_t p = 0u; p < 5u; p++)
			vitems.push_back({3u, p});
		std::vector<int32_t> vtoks(35u);
		for (size_t i = 0u; i < vtoks.size(); i++)
			vtoks[i] = static_cast<int32_t>(i % cfg.vocab_size);

		CHECK(hip->embed_tokens(vtoks.data(), 35u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_verify_batched(0u, cfg.n_layers, vitems.data(), 35u) ==
		      0);
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p1"), 6);
		const mock_hip_launch_record *c0 = mla_find(st, "mla_decode_splitk_p1", 0);
		const mock_hip_launch_record *c1 = mla_find(st, "mla_decode_splitk_p1", 1);
		const mock_hip_launch_record *c2 = mla_find(st, "mla_decode_splitk_p1", 2);
		CHECK(c0 != nullptr && c1 != nullptr && c2 != nullptr);
		CHECK_EQ(c0->gy, 16u);
		CHECK_EQ(c0->args[8], 16u);
		CHECK_EQ(c0->args[19], 1u);
		CHECK_EQ(c1->gy, 16u);
		CHECK_EQ(c1->args[8], 16u);
		CHECK_EQ(c1->args[19], 1u);
		CHECK_EQ(c1->args[6], c0->args[6] + 16ull * sizeof(uint32_t));
		CHECK_EQ(c1->args[7], c0->args[7] + 16ull * sizeof(uint32_t));
		CHECK_EQ(c2->gy, 3u);
		CHECK_EQ(c2->args[8], 3u);
		CHECK_EQ(c2->args[19], 1u);
		CHECK_EQ(c2->args[6], c0->args[6] + 32ull * sizeof(uint32_t));
		CHECK_EQ(c2->args[7], c0->args[7] + 32ull * sizeof(uint32_t));
		CHECK(hip->sync() == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 6. Expert-split + embedded MTP: the experts-only worker skips the leading dense layer, the trunk routes with
	 *    noaux_tc through the split path, and the MTP block commits its latent row into the contiguous F16 cache. */
	MlaGgufSpec mtp_spec;
	mtp_spec.mtp = true;
	TempFile mtp_tf;
	write_minimal_deepseek2_gguf(mtp_tf, mtp_spec);
	GgufFile mtp_gguf;
	ModelConfig mtp_cfg;
	CHECK(mtp_gguf.open(mtp_tf.path) == 0);
	CHECK(mtp_gguf.parse_model_config(mtp_cfg) == 0);
	reset_state();
	{
		auto trunk = create_hip_backend(mock_lib_path, hsaco_path);
		auto worker = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(trunk != nullptr && worker != nullptr);
		ExpertSlice trunk_sl{};
		trunk_sl.exp_start = 2u;
		trunk_sl.exp_end = mtp_cfg.n_experts;
		trunk_sl.load_mtp = true;
		CHECK(trunk->load_model(mtp_gguf, mtp_cfg, 0u, mtp_cfg.n_layers, true, true,
		                        trunk_sl) == 0);
		CHECK(trunk->alloc_state(64u) == 0);
		ExpertSlice worker_sl{};
		worker_sl.exp_start = 0u;
		worker_sl.exp_end = 2u;
		worker_sl.experts_only = true;
		CHECK(worker->load_model(mtp_gguf, mtp_cfg, 0u, mtp_cfg.n_layers, false, false,
		                         worker_sl) == 0);
		CHECK(worker->alloc_state(64u) == 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, trunk->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();

		const int32_t toks2[2] = {1, 2};
		CHECK(trunk->embed_tokens(toks2, 2u) == 0);
		CHECK(trunk->run_layer_range(0u, 1u, 0u, 2u) == 0); /* dense layer 0 */
		uint32_t remote_active = 0u;
		st->launch_log_count = 0;
		CHECK(trunk->run_layer_split_moe_begin(1u, 0u, 2u, 0u, 2u, shared, 0u, 4096u, true,
		                                       &remote_active) == 0);
		CHECK(s1b_all_launches(st, "moe_router_noaux_tc", 1, 2u, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_absorb_q_proj"), 1);
		CHECK(trunk->run_layer_split_moe_local(1u, 2u) == 0);
		CHECK(trunk->run_layer_split_moe_finish(1u, 2u, shared, 8192u, false, true) == 0);

		struct macrdna_metal_buf_info bi{};
		CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
		MoeRouteHeader hdr{};
		hdr.n_tokens = 2u;
		hdr.top_k = mtp_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		CHECK(worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u, 8192u, true) ==
		      0);

		CHECK(trunk->export_mtp_hidden(shared, 0u, 2u, true) == 0);
		st->launch_log_count = 0;
		CHECK(trunk->run_mtp_step(toks2, 0u, 2u, shared, 0u, true, nullptr) == 0);
		const mock_hip_launch_record *mc = mla_find(st, "mla_kv_commit");
		CHECK(mc != nullptr);
		CHECK_EQ(mc->args[16], 1); /* contiguous FP16 MTP cache, not the paged pool */
		CHECK_EQ(mc->args[13], static_cast<uint32_t>(KvCacheType::F16));

		StateSnapshot msnap;
		const int snap_rc = trunk->capture_state_snapshot_slot(0u, 2u, 2u, msnap);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK(snap_rc == 0);
		/* K plane only (no V plane): 2 trunk layers x 2 tokens + 1 MTP layer x 2 tokens, one latent F16 row each */
		CHECK_EQ(msnap.payload.size(),
		         sizeof(StateSnapshotHeader) +
		                 (2u * 2u + 2u) * mtp_cfg.mla.kv_row_elems() * sizeof(uint16_t));
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 7. A standalone MLA MTP block (no trunk layers, hence no paged KV pool) decodes one token through its own
	 *    Split-K scratch: the absorbed kernels launch with valid partial buffers on the contiguous latent cache. */
	reset_state();
	{
		auto mtp_only = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(mtp_only != nullptr);
		ExpertSlice mtp_sl{};
		mtp_sl.load_mtp = true;
		CHECK(mtp_only->load_model(mtp_gguf, mtp_cfg, 0u, 0u, true, true, mtp_sl) == 0);
		CHECK(mtp_only->alloc_state(64u) == 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, mtp_only->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();
		const int32_t tok = 3;
		std::vector<float> logits(mtp_cfg.vocab_size, 0.0f);
		st->launch_log_count = 0;
		const int step_rc =
			mtp_only->run_mtp_step(&tok, 0u, 1u, shared, 0u, true, logits.data());
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(step_rc, 0);
		CHECK(s1b_all_launches(st, "mla_absorb_q_proj", 1, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p2"), 1);
		const mock_hip_launch_record *sp1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(sp1 != nullptr);
		CHECK(sp1->args[4] != 0u && sp1->args[5] != 0u); /* splitk_o / splitk_ml scratch */
		CHECK_EQ(sp1->args[20], 1);                      /* contiguous latent cache */
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 8. A routed-expert swiglu_limit with only the MTP block holding routed experts (empty trunk slice) loads and
	 *    serves its MTP token through the clamped per-expert path: every routed row is gathered and scattered once. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		ExpertSlice empty_trunk{};
		empty_trunk.exp_start = 0u;
		empty_trunk.exp_end = 0u;
		empty_trunk.load_mtp = true;
		ModelConfig limited = mtp_cfg;
		limited.swiglu_limit = 4.0f;
		CHECK(hip->load_model(mtp_gguf, limited, 0u, 0u, true, true, empty_trunk) == 0);
		CHECK(hip->alloc_state(64u) == 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();
		const int32_t tok = 3;
		std::vector<float> logits(mtp_cfg.vocab_size, 0.0f);
		st->launch_log_count = 0;
		const int step_rc =
			hip->run_mtp_step(&tok, 0u, 1u, shared, 0u, true, logits.data());
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(step_rc, 0);
		const int gathers = s1b_count(st, "glm5_moe_gather_rows");
		CHECK(gathers >= 1);
		CHECK_EQ(s1b_count(st, "glm5_moe_scatter_add"), gathers);
		uint64_t rows = 0u;
		for (int i = 0; i < gathers; i++)
			rows += mla_find(st, "glm5_moe_gather_rows", i)->args[3] & 0xffffffffull;
		CHECK_EQ(rows,
		         mtp_cfg.n_experts_used); /* the one token routed to its top-k experts */
		CHECK(s1b_count(st, "mla_swiglu_limit") >= gathers);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
}

} /* namespace cinder::hip_mock_test */
