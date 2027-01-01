/*
 * Cinder: tests/test_engine_lora_hip.cpp
 *
 * Offline unit & ASan/UBSan tests for HipBackend runtime LoRA adapters
 * using build/test_mock_hip.dylib:
 *   1. Missing HSACO LoRA kernel symbols fail load_lora_adapter with -ENOTSUP
 *   2. Adapter upload, shape validation, mid-upload OOM rollback, reload &
 *      unload with zero VRAM leaks and zero async-pending frees
 *   3. Prefill & decode LoRA kernel dispatch (single, stacked, scale==0,
 *      SwiGLU bypass, fused attn_qkv_full & ffn_gate_up slices, lm_head)
 *      and zero-overhead bypass when set_active_loras(nullptr, 0)
 *   4. HIP Graph cache invalidation on load / scale change / unload, plus
 *      zero illegal capture ops during LoRA-active graph capture & replay
 *   5. HeadScreen bypass when LmHead LoRA is active (while non-LmHead LoRAs
 *      keep HeadScreen active and deactivation restores HeadScreen)
 */

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(actual, expected)                                                                 \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(actual);                               \
		const long long e_ = static_cast<long long>(expected);                             \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr,                                                       \
			             "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",        \
			             __FILE__, __LINE__, #actual, #expected, a_, e_);              \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct MockApi {
	void *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;
};

MockApi g_mock;

mock_hip_state *st()
{
	return g_mock.get_state();
}

void reset_mock()
{
	g_mock.reset_state();
}

void clear_logs()
{
	st()->launch_log_count = 0;
	st()->copy_log_count = 0;
	st()->graph_node_log_count = 0;
}

void register_signatures()
{
	g_mock.set_signature("lora_project_a_f16", "pppuiu");
	g_mock.set_signature("lora_project_b_add_f16", "pppuuuuuf");
	g_mock.set_signature("split_pair_rows", "pppuuu");
}

int count_launches_in_log(const mock_hip_launch_record *log, int count, const char *name)
{
	int n = 0;
	for (int i = 0; i < count; i++) {
		if (std::strcmp(log[i].name, name) == 0)
			n++;
	}
	return n;
}

int count_launches_named(const char *name)
{
	return count_launches_in_log(st()->launch_log, st()->launch_log_count, name);
}

int count_graph_nodes_named(const char *name)
{
	return count_launches_in_log(st()->graph_node_log, st()->graph_node_log_count, name);
}

const mock_hip_launch_record *find_launch(const char *name, int occurrence = 0)
{
	int seen = 0;
	for (int i = 0; i < st()->launch_log_count; i++) {
		if (std::strcmp(st()->launch_log[i].name, name) == 0) {
			if (seen == occurrence)
				return &st()->launch_log[i];
			seen++;
		}
	}
	return nullptr;
}

float u32_bits_to_f32(uint32_t bits)
{
	float f = 0.0f;
	std::memcpy(&f, &bits, sizeof(f));
	return f;
}

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_lora_hip_XXXXXX";
		const int fd = ::mkstemp(tmpl);
		if (fd >= 0) {
			::close(fd);
			path = tmpl;
		}
	}
	~TempFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
	bool write_bytes(const void *data, size_t n) const
	{
		const int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
		if (fd < 0)
			return false;
		size_t off = 0u;
		while (off < n) {
			const ssize_t w =
				::write(fd, static_cast<const uint8_t *>(data) + off, n - off);
			if (w <= 0) {
				::close(fd);
				return false;
			}
			off += static_cast<size_t>(w);
		}
		::close(fd);
		return true;
	}
};

void write_qwen3_test_gguf(const TempFile &tf, uint32_t n_layers = 2u, uint32_t d = 32u,
                           uint32_t d_ff = 64u, uint32_t nh = 2u, uint32_t nkv = 2u,
                           uint32_t hd = 16u, uint32_t vocab = 32u,
                           GgmlType dense_type = GgmlType::F32, bool fused_qkv = false,
                           bool fused_gate_up = false)
{
	test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "qwen3");
	w.add_u32("qwen3.block_count", n_layers);
	w.add_u32("qwen3.embedding_length", d);
	w.add_u32("qwen3.feed_forward_length", d_ff);
	w.add_u32("qwen3.attention.head_count", nh);
	w.add_u32("qwen3.attention.head_count_kv", nkv);
	w.add_u32("qwen3.attention.key_length", hd);
	w.add_u32("qwen3.attention.value_length", hd);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 10000.0f);
	w.add_u32("qwen3.context_length", 64u);

	std::mt19937 rng(42u);
	w.add_matrix_quant("token_embd.weight", d, vocab, dense_type,
	                   test_synth::rvec(rng, static_cast<size_t>(vocab) * d, 0.05f));
	w.add_f32_tensor("output_norm.weight", {d}, test_synth::nvec(rng, d));
	w.add_matrix_quant("output.weight", d, vocab, dense_type,
	                   test_synth::rvec(rng, static_cast<size_t>(vocab) * d, 0.05f));

	const uint32_t qd = nh * hd;
	const uint32_t kvd = nkv * hd;
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, test_synth::nvec(rng, d));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, test_synth::nvec(rng, d));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, test_synth::nvec(rng, hd));
		w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, test_synth::nvec(rng, hd));
		if (fused_qkv) {
			w.add_matrix_quant(p + "attn_qkv.weight", d, qd + 2u * kvd, dense_type,
			                   test_synth::rvec(rng,
			                                    static_cast<size_t>(qd + 2u * kvd) * d,
			                                    0.05f));
		} else {
			w.add_matrix_quant(
				p + "attn_q.weight", d, qd, dense_type,
				test_synth::rvec(rng, static_cast<size_t>(qd) * d, 0.05f));
			w.add_matrix_quant(
				p + "attn_k.weight", d, kvd, dense_type,
				test_synth::rvec(rng, static_cast<size_t>(kvd) * d, 0.05f));
			w.add_matrix_quant(
				p + "attn_v.weight", d, kvd, dense_type,
				test_synth::rvec(rng, static_cast<size_t>(kvd) * d, 0.05f));
		}
		w.add_matrix_quant(p + "attn_output.weight", qd, d, dense_type,
		                   test_synth::rvec(rng, static_cast<size_t>(d) * qd, 0.05f));
		if (fused_gate_up) {
			w.add_matrix_quant(
				p + "ffn_gate_up.weight", d, 2u * d_ff, dense_type,
				test_synth::rvec(rng, static_cast<size_t>(2u * d_ff) * d, 0.05f));
		} else {
			w.add_matrix_quant(
				p + "ffn_gate.weight", d, d_ff, dense_type,
				test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.05f));
			w.add_matrix_quant(
				p + "ffn_up.weight", d, d_ff, dense_type,
				test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.05f));
		}
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d, dense_type,
		                   test_synth::rvec(rng, static_cast<size_t>(d) * d_ff, 0.05f));
	}
	if (!w.write(tf.path))
		std::abort();
}

LoraTensor make_lora_tensor(const std::string &canon, uint32_t in_dim, uint32_t out_dim,
                            uint32_t rank, float base_scale, uint16_t a_fill = 0x3C00u,
                            uint16_t b_fill = 0x3800u)
{
	LoraTensor t;
	t.key = lora_slot_key_from_canonical(canon);
	t.canonical_name = canon;
	t.in_dim = in_dim;
	t.out_dim = out_dim;
	t.rank = rank;
	t.base_scale = base_scale;
	t.a_f16.assign(static_cast<size_t>(rank) * in_dim, a_fill);
	t.b_f16.assign(static_cast<size_t>(out_dim) * rank, b_fill);
	return t;
}

void test_missing_symbols_validation_and_leak_free_teardown(const std::string &mock_path,
                                                            const std::string &hsaco_path)
{
	TempFile tf;
	write_qwen3_test_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	{
		reset_mock();
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, 1u, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 2u, 16u}), 0);

		LoraAdapter ad;
		ad.name = "test";
		ad.tensors.push_back(make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.5f));

		/* Missing lora_project_a_f16 -> -ENOTSUP, zero allocs */
		std::string err;
		const int allocs_before = st()->active_allocs;
		st()->fail_get_fn_index = st()->get_fn_calls;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad, &err), -ENOTSUP);
		CHECK(!err.empty());
		CHECK_EQ(st()->active_allocs, allocs_before);

		/* Missing lora_project_b_add_f16 -> -ENOTSUP, zero allocs */
		err.clear();
		st()->fail_get_fn_index = st()->get_fn_calls + 1;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad, &err), -ENOTSUP);
		CHECK(!err.empty());
		CHECK_EQ(st()->active_allocs, allocs_before);

		/* Both symbols present -> succeeds */
		st()->fail_get_fn_index = -1;
		LoraAdapter multi;
		multi.name = "multi";
		multi.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.5f));
		multi.tensors.push_back(
			make_lora_tensor("blk.0.ffn_gate.weight", 32u, 64u, 4u, 1.5f));
		multi.tensors.push_back(make_lora_tensor("output.weight", 32u, 32u, 4u, 1.5f));
		/* Valid off-shard layer (< n_layers) is ignored when sharded (not an error) */
		multi.tensors.push_back(
			make_lora_tensor("blk.1.attn_q.weight", 32u, 32u, 4u, 1.5f));
		std::sort(multi.tensors.begin(), multi.tensors.end(),
		          [](const LoraTensor &x, const LoraTensor &y) { return x.key < y.key; });

		const int malloc_before = st()->malloc_count;
		const size_t h2d_before = st()->h2d_memcpy_bytes;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, multi, &err), 0);
		/* 3 owned targets * 2 matrices (A + B) = 6 device buffers */
		CHECK_EQ(st()->malloc_count - malloc_before, 6);
		CHECK_EQ(st()->active_allocs - allocs_before, 6);
		size_t expected_bytes = 0u;
		for (size_t i = 0u; i < 3u; i++)
			expected_bytes += multi.tensors[i].payload_bytes();
		CHECK_EQ(st()->h2d_memcpy_bytes - h2d_before, expected_bytes);

		/* Shape mismatch rejections (zero leaked allocations) */
		LoraAdapter bad_in;
		bad_in.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 16u, 32u, 4u, 1.0f));
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(2u, bad_in, &err), -EINVAL);
		CHECK_EQ(st()->active_allocs - allocs_before, 6);

		LoraAdapter bad_out;
		bad_out.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 32u, 48u, 4u, 1.0f));
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(2u, bad_out, &err), -EINVAL);
		CHECK_EQ(st()->active_allocs - allocs_before, 6);

		LoraAdapter bad_kvb;
		bad_kvb.tensors.push_back(
			make_lora_tensor("blk.0.attn_kv_b.weight", 32u, 32u, 4u, 1.0f));
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(2u, bad_kvb, &err), -ENOTSUP);
		CHECK_EQ(st()->active_allocs - allocs_before, 6);

		/* Mid-upload OOM rollback (1st alloc succeeds, 2nd fails -> zero leaks) */
		st()->fail_malloc_after = 1;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(2u, ad, &err), -ENOMEM);
		st()->fail_malloc_after = -1;
		CHECK_EQ(st()->active_allocs - allocs_before, 6);
		CHECK_EQ(st()->free_while_async_pending, 0);

		/* set_active_loras validation */
		const ActiveLoraBinding bad_id{99u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&bad_id, 1u), -ENOENT);
		const ActiveLoraBinding bad_scale{1u, std::numeric_limits<float>::infinity()};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&bad_scale, 1u), -EINVAL);
		CHECK_EQ(hip->lora_capability()->set_active_loras(nullptr, 1u), -EINVAL);

		/* Reloading existing adapter ID replaces old buffers cleanly */
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad, &err), 0);
		CHECK_EQ(st()->active_allocs - allocs_before, 2);
		CHECK_EQ(st()->free_while_async_pending, 0);

		/* Unload frees adapter buffers (leaving reusable lora_tmp_dev_ until teardown) */
		const ActiveLoraBinding b1{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b1, 1u), 0);
		const int allocs_while_active = st()->active_allocs;
		hip->lora_capability()->unload_lora_adapter(1u);
		CHECK_EQ(allocs_while_active - st()->active_allocs, 2);
		CHECK_EQ(st()->free_while_async_pending, 0);
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b1, 1u), -ENOENT);
	}
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP LoRA symbol check, validation, OOM rollback & teardown\n");
}

void test_prefill_decode_dispatch_stacked_and_fused(const std::string &mock_path,
                                                    const std::string &hsaco_path)
{
	/* 1. Unfused model: prefill, eager decode, stacked adapters, SwiGLU bypass, deactivation */
	{
		reset_mock();
		TempFile tf;
		write_qwen3_test_gguf(tf, 2u, 32u, 64u, 2u, 2u, 16u, 32u, GgmlType::F32, false,
		                      false);
		GgufFile gguf;
		ModelConfig cfg;
		CHECK_EQ(gguf.open(tf.path), 0);
		CHECK_EQ(gguf.parse_model_config(cfg), 0);

		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_hip_graph_enabled(
			false); /* keep decode eager so launch_log captures nodes */
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 2u, 16u}), 0);

		LoraAdapter ad1;
		ad1.tensors.push_back(make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.5f));
		ad1.tensors.push_back(
			make_lora_tensor("blk.0.ffn_gate.weight", 32u, 64u, 8u, 2.0f));
		ad1.tensors.push_back(
			make_lora_tensor("blk.1.ffn_down.weight", 64u, 32u, 4u, 1.0f));
		ad1.tensors.push_back(make_lora_tensor("output.weight", 32u, 32u, 4u, 1.25f));

		LoraAdapter ad2;
		ad2.tensors.push_back(make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 10u, 0.5f));

		std::string err;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad1, &err), 0);
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(2u, ad2, &err), 0);

		/* Empty active set: zero LoRA launches */
		CHECK_EQ(hip->lora_capability()->set_active_loras(nullptr, 0u), 0);
		const int32_t prefill[4] = {1, 2, 3, 4};
		std::vector<float> logits(32u);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(prefill, 4u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 4u), 0);
		CHECK_EQ(hip->final_norm_and_lm_head(4u, true, logits.data()), 0);
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 0);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 0);

		/* Activate stacked adapters (ad1 @ 0.8 -> eff, ad2 @ 1.5 -> eff, plus zero-scale ad) */
		const ActiveLoraBinding stack[2] = {{1u, 0.8f}, {2u, 1.5f}};
		CHECK_EQ(hip->lora_capability()->set_active_loras(stack, 2u), 0);

		clear_logs();
		CHECK_EQ(hip->embed_tokens(prefill, 4u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 4u), 0);
		CHECK_EQ(hip->final_norm_and_lm_head(4u, true, logits.data()), 0);

		/* 4 targets from ad1 (attn_q, ffn_gate, ffn_down, lm_head) + 1 from ad2 (attn_q) = 5 pairs */
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 5);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 5);
		/* SwiGLU bypass: blk.0 has ffn_gate LoRA so separate swiglu_mul runs on blk.0 */
		CHECK(count_launches_named("swiglu_mul") >= 1);

		/* Check prefill geometry & eff_scale on first attn_q launch (ad1: rank=4, n_tokens=4, eff=1.5*0.8=1.2) */
		const mock_hip_launch_record *a0 = find_launch("lora_project_a_f16", 0);
		const mock_hip_launch_record *b0 = find_launch("lora_project_b_add_f16", 0);
		CHECK(a0 != nullptr && b0 != nullptr);
		CHECK_EQ(a0->gx, 1u); /* ceil(4 / 8) */
		CHECK_EQ(a0->gy, 4u);
		CHECK_EQ(a0->bx, 256u);
		CHECK_EQ(a0->args[3], 32u); /* in_dim */
		CHECK_EQ(a0->args[4], 4u);  /* rank */
		CHECK_EQ(a0->args[5], 4u);  /* n_tokens */
		CHECK_EQ(b0->gx, 1u);       /* ceil(32 / 256) */
		CHECK_EQ(b0->gy, 4u);
		CHECK_EQ(b0->args[3], 4u);  /* rank */
		CHECK_EQ(b0->args[4], 32u); /* out_dim */
		CHECK_EQ(b0->args[5], 32u); /* out_stride */
		CHECK_EQ(b0->args[6], 0u);  /* out_offset */
		CHECK_EQ(b0->args[7], 4u);  /* n_tokens */
		CHECK(std::fabs(u32_bits_to_f32(static_cast<uint32_t>(b0->args[8])) - 1.2f) <
		      1e-6f);

		/* Second attn_q launch is ad2: rank=10 -> gx_a = ceil(10/8) = 2, eff=0.5*1.5=0.75 */
		const mock_hip_launch_record *a1 = find_launch("lora_project_a_f16", 1);
		const mock_hip_launch_record *b1 = find_launch("lora_project_b_add_f16", 1);
		CHECK(a1 != nullptr && b1 != nullptr);
		CHECK_EQ(a1->gx, 2u);
		CHECK_EQ(a1->args[4], 10u);
		CHECK(std::fabs(u32_bits_to_f32(static_cast<uint32_t>(b1->args[8])) - 0.75f) <
		      1e-6f);

		/* Last launch is lm_head (n_tokens=1 because last_token_only=true) */
		const mock_hip_launch_record *b_lm = find_launch("lora_project_b_add_f16", 4);
		CHECK(b_lm != nullptr);
		CHECK_EQ(b_lm->gy, 1u);
		CHECK_EQ(b_lm->args[7], 1u);

		/* Eager single-token decode */
		const int32_t dec = 5;
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&dec, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 4u, 1u), 0);
		CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 5);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 5);

		/* Deactivate restores zero-overhead fast path */
		CHECK_EQ(hip->lora_capability()->set_active_loras(nullptr, 0u), 0);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&dec, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 5u, 1u), 0);
		CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 0);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 0);
	}

	/* 2. Fused attn_qkv_full & fused ffn_gate_up resolve split LoRA offsets/strides */
	{
		reset_mock();
		TempFile tf;
		/* nh=2, nkv=1, hd=16 -> q_dim=32, kv_dim=16, qkv_dim=64; d_ff=64 -> gate_up=128 */
		write_qwen3_test_gguf(tf, 1u, 32u, 64u, 2u, 1u, 16u, 32u, GgmlType::F32, true,
		                      true);
		GgufFile gguf;
		ModelConfig cfg;
		CHECK_EQ(gguf.open(tf.path), 0);
		CHECK_EQ(gguf.parse_model_config(cfg), 0);

		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_hip_graph_enabled(false);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 2u, 16u}), 0);

		LoraAdapter fused_ad;
		fused_ad.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.0f));
		fused_ad.tensors.push_back(
			make_lora_tensor("blk.0.attn_k.weight", 32u, 16u, 4u, 1.0f));
		fused_ad.tensors.push_back(
			make_lora_tensor("blk.0.attn_v.weight", 32u, 16u, 4u, 1.0f));
		fused_ad.tensors.push_back(
			make_lora_tensor("blk.0.ffn_gate.weight", 32u, 64u, 4u, 1.0f));
		fused_ad.tensors.push_back(
			make_lora_tensor("blk.0.ffn_up.weight", 32u, 64u, 4u, 1.0f));

		std::string err;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, fused_ad, &err), 0);
		const ActiveLoraBinding b{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b, 1u), 0);

		const int32_t toks[2] = {1, 2};
		clear_logs();
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 2u), 0);

		CHECK_EQ(count_launches_named("lora_project_a_f16"), 5);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 5);

		/* Q slice: out_dim=32, out_stride=64, out_offset=0 */
		const mock_hip_launch_record *bq = find_launch("lora_project_b_add_f16", 0);
		/* K slice: out_dim=16, out_stride=64, out_offset=32 */
		const mock_hip_launch_record *bk = find_launch("lora_project_b_add_f16", 1);
		/* V slice: out_dim=16, out_stride=64, out_offset=48 */
		const mock_hip_launch_record *bv = find_launch("lora_project_b_add_f16", 2);
		/* Gate slice: out_dim=64, out_stride=128, out_offset=0 */
		const mock_hip_launch_record *bg = find_launch("lora_project_b_add_f16", 3);
		/* Up slice: out_dim=64, out_stride=128, out_offset=64 */
		const mock_hip_launch_record *bu = find_launch("lora_project_b_add_f16", 4);
		CHECK(bq && bk && bv && bg && bu);

		CHECK_EQ(bq->args[4], 32u);
		CHECK_EQ(bq->args[5], 64u);
		CHECK_EQ(bq->args[6], 0u);

		CHECK_EQ(bk->args[4], 16u);
		CHECK_EQ(bk->args[5], 64u);
		CHECK_EQ(bk->args[6], 32u);

		CHECK_EQ(bv->args[4], 16u);
		CHECK_EQ(bv->args[5], 64u);
		CHECK_EQ(bv->args[6], 48u);

		CHECK_EQ(bg->args[4], 64u);
		CHECK_EQ(bg->args[5], 128u);
		CHECK_EQ(bg->args[6], 0u);

		CHECK_EQ(bu->args[4], 64u);
		CHECK_EQ(bu->args[5], 128u);
		CHECK_EQ(bu->args[6], 64u);
	}

	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf(
		"  [PASS] mock-HIP LoRA prefill/decode dispatch, stacked scales & fused slices\n");
}

void test_hip_graph_invalidation_on_adapter_switch(const std::string &mock_path,
                                                   const std::string &hsaco_path)
{
	reset_mock();
	TempFile tf;
	write_qwen3_test_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	{
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_hip_graph_enabled(true);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 2u, 16u}), 0);

		/* Step 0 (no LoRA): captures & launches graph 1 with 0 LoRA nodes */
		int32_t tok = 1;
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u), 0);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 1);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(count_graph_nodes_named("lora_project_a_f16"), 0);

		/* Step 1 (no LoRA): replays graph 1; identical empty binding keeps graph intact */
		CHECK_EQ(hip->lora_capability()->set_active_loras(nullptr, 0u), 0);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 1u, 1u), 0);
		CHECK_EQ(st()->graph_launches, 2);
		CHECK_EQ(st()->captures, 1);

		/* Loading an adapter invalidates graph_cache_ */
		LoraAdapter ad;
		ad.tensors.push_back(make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.5f));
		std::string err;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad, &err), 0);
		CHECK_EQ(st()->live_graph_execs, 0);

		/* Activate adapter at scale 0.8, capture graph 2 with LoRA nodes */
		const ActiveLoraBinding b1{1u, 0.8f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b1, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 2u, 1u), 0);
		CHECK_EQ(st()->captures, 2);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(count_graph_nodes_named("lora_project_a_f16"), 1);
		CHECK_EQ(count_graph_nodes_named("lora_project_b_add_f16"), 1);

		/* Repeating identical set_active_loras keeps graph 2 and replays it */
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b1, 1u), 0);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 3u, 1u), 0);
		CHECK_EQ(st()->graph_launches, 4);
		CHECK_EQ(st()->captures, 2);

		/* Changing scale invalidates graph 2 and captures graph 3 with new scale */
		const ActiveLoraBinding b2{1u, 0.5f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b2, 1u), 0);
		CHECK_EQ(st()->live_graph_execs, 0);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 4u, 1u), 0);
		CHECK_EQ(st()->captures, 3);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(count_graph_nodes_named("lora_project_b_add_f16"), 1);
		bool found_scaled_node = false;
		for (int i = 0; i < st()->graph_node_log_count; i++) {
			if (std::strcmp(st()->graph_node_log[i].name, "lora_project_b_add_f16") ==
			            0 &&
			    std::fabs(u32_bits_to_f32(static_cast<uint32_t>(
					      st()->graph_node_log[i].args[8])) -
			              0.75f) < 1e-6f) {
				found_scaled_node = true;
			}
		}
		CHECK(found_scaled_node);

		/* Unloading invalidates graph 3 and restores clean non-LoRA graph capture */
		hip->lora_capability()->unload_lora_adapter(1u);
		CHECK_EQ(st()->live_graph_execs, 0);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 5u, 1u), 0);
		CHECK_EQ(st()->captures, 4);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(count_graph_nodes_named("lora_project_a_f16"), 0);
	}

	CHECK_EQ(st()->live_graphs, 0);
	CHECK_EQ(st()->live_graph_execs, 0);
	CHECK_EQ(st()->graph_bad_destroys, 0);
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP LoRA HIP Graph invalidation & capture safety\n");
}

void test_head_screen_bypass_when_lm_head_lora_active(const std::string &mock_path,
                                                      const std::string &hsaco_path)
{
	reset_mock();
	st()->total_vram_bytes = 512ULL << 20;

	TempFile tf;
	write_qwen3_test_gguf(tf, 1u, 128u, 256u, 2u, 2u, 64u, 256u, GgmlType::Q8_0, false, false);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	{
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::On);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		hip->prepare_head_screen(0u);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 2u, 16u}), 0);

		LoraAdapter layer_only;
		layer_only.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 128u, 128u, 4u, 1.0f));
		LoraAdapter with_lm_head;
		with_lm_head.tensors.push_back(
			make_lora_tensor("output.weight", 128u, 256u, 4u, 1.0f));

		std::string err;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, layer_only, &err), 0);
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(2u, with_lm_head, &err), 0);

		const int32_t tok = 3;
		CompactLogitRow row{};

		/* 1. No LoRA: HeadScreen topk runs normally */
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &row), 0);
		CHECK_EQ(count_launches_named("head_screen_4b"), 1);

		/* 2. Non-LmHead LoRA: HeadScreen still runs normally */
		const ActiveLoraBinding b_layer{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b_layer, 1u), 0);
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 1u, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &row), 0);
		CHECK_EQ(count_launches_named("head_screen_4b"), 1);

		/* 3. LmHead LoRA active: HeadScreen is bypassed (-ENOTSUP) and dense lm_head runs LoRA */
		const ActiveLoraBinding b_head{2u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b_head, 1u), 0);
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 2u, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &row), -ENOTSUP);
		CHECK_EQ(count_launches_named("head_screen_4b"), 0);

		std::vector<float> logits(256u);
		clear_logs();
		CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 1);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 1);

		/* 4. Deactivating LmHead LoRA restores HeadScreen without rebuilding index */
		CHECK_EQ(hip->lora_capability()->set_active_loras(nullptr, 0u), 0);
		clear_logs();
		CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &row), 0);
		CHECK_EQ(count_launches_named("head_screen_4b"), 1);
	}

	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP HeadScreen bypass when LmHead LoRA is active\n");
}

void write_direct_q_mla_gguf(const TempFile &tf)
{
	const uint32_t d = 32u, d_ff = 64u, nh = 2u, nope = 8u, rope = 8u;
	const uint32_t dq = nope + rope, kvl = 16u, v = 16u, vocab = 32u;
	test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "deepseek2");
	w.add_u32("deepseek2.block_count", 1u);
	w.add_u32("deepseek2.context_length", 64u);
	w.add_u32("deepseek2.embedding_length", d);
	w.add_u32("deepseek2.feed_forward_length", d_ff);
	w.add_u32("deepseek2.attention.head_count", nh);
	w.add_u32("deepseek2.attention.head_count_kv", 1u);
	w.add_f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("deepseek2.rope.freq_base", 10000.0f);
	w.add_u32("deepseek2.leading_dense_block_count", 1u);
	w.add_u32("deepseek2.attention.q_lora_rank", 0u);
	w.add_u32("deepseek2.attention.kv_lora_rank", kvl);
	w.add_u32("deepseek2.attention.key_length", kvl + rope);
	w.add_u32("deepseek2.attention.value_length", kvl);
	w.add_u32("deepseek2.attention.key_length_mla", dq);
	w.add_u32("deepseek2.attention.value_length_mla", v);
	w.add_u32("deepseek2.rope.dimension_count", rope);

	std::mt19937 rng(77u);
	w.add_matrix_quant("token_embd.weight", d, vocab, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(vocab) * d, 0.05f));
	w.add_f32_tensor("output_norm.weight", {d}, test_synth::nvec(rng, d));
	w.add_matrix_quant("output.weight", d, vocab, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(vocab) * d, 0.05f));
	w.add_f32_tensor("blk.0.attn_norm.weight", {d}, test_synth::nvec(rng, d));
	w.add_matrix_quant("blk.0.attn_q.weight", d, nh * dq, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(nh) * dq * d, 0.05f));
	w.add_matrix_quant("blk.0.attn_kv_a_mqa.weight", d, kvl + rope, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(kvl + rope) * d, 0.05f));
	w.add_f32_tensor("blk.0.attn_kv_a_norm.weight", {kvl}, test_synth::nvec(rng, kvl));
	w.add_matrix_quant(
		"blk.0.attn_kv_b.weight", kvl, nh * (nope + v), GgmlType::F32,
		test_synth::rvec(rng, static_cast<size_t>(nh) * (nope + v) * kvl, 0.05f));
	w.add_matrix_quant("blk.0.attn_output.weight", nh * v, d, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(d) * nh * v, 0.05f));
	w.add_f32_tensor("blk.0.ffn_norm.weight", {d}, test_synth::nvec(rng, d));
	w.add_matrix_quant("blk.0.ffn_gate.weight", d, d_ff, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.05f));
	w.add_matrix_quant("blk.0.ffn_up.weight", d, d_ff, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.05f));
	w.add_matrix_quant("blk.0.ffn_down.weight", d_ff, d, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(d) * d_ff, 0.05f));
	if (!w.write(tf.path))
		std::abort();
}

void test_direct_q_mla_attn_q(const std::string &mock_path, const std::string &hsaco_path)
{
	reset_mock();
	TempFile tf;
	write_direct_q_mla_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);
	CHECK_EQ(cfg.mla.q_lora_rank, 0u);

	{
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 2u, 16u}), 0);

		LoraAdapter ad;
		ad.tensors.push_back(make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.25f));
		std::string err;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad, &err), 0);

		const ActiveLoraBinding b{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b, 1u), 0);

		const int32_t tok = 2;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u), 0);
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 1);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 1);

		const mock_hip_launch_record *la = find_launch("lora_project_a_f16");
		const mock_hip_launch_record *lb = find_launch("lora_project_b_add_f16");
		CHECK(la != nullptr && lb != nullptr);
		CHECK_EQ(la->args[3], 32ULL); /* in_dim */
		CHECK_EQ(la->args[4], 4ULL);  /* rank */
		CHECK_EQ(la->args[5], 1ULL);  /* rows */
		CHECK_EQ(lb->args[3], 4ULL);  /* rank */
		CHECK_EQ(lb->args[4], 32ULL); /* out_dim */
		CHECK_EQ(lb->args[5], 32ULL); /* out_stride */
		CHECK_EQ(lb->args[6], 0ULL);  /* out_offset */
		CHECK_EQ(lb->args[7], 1ULL);  /* rows */
		CHECK(std::fabs(u32_bits_to_f32(static_cast<uint32_t>(lb->args[8])) - 1.25f) <
		      1e-6f);
	}

	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP direct-Q MLA (lw.mla_q) AttnQ LoRA\n");
}

struct ScopedTempDir {
	std::string path;
	explicit ScopedTempDir(const std::string &tag)
	{
		path = "/tmp/cinder_lora_hip_" + tag + "_" + std::to_string(::getpid());
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
		std::filesystem::create_directories(path, ec);
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
	}
};

void write_modernbert_model_dir(const std::string &dir)
{
	const std::string cfg = R"({
		"model_type": "modernbert",
		"architectures": ["ModernBertModel"],
		"hidden_size": 32,
		"num_hidden_layers": 1,
		"num_attention_heads": 4,
		"intermediate_size": 64,
		"vocab_size": 64,
		"max_position_embeddings": 64,
		"norm_eps": 1e-5,
		"global_rope_theta": 160000.0,
		"local_rope_theta": 10000.0,
		"global_attn_every_n_layers": 1,
		"local_attention": 4
	})";
	std::ofstream cf(dir + "/config.json", std::ios::binary | std::ios::trunc);
	cf.write(cfg.data(), static_cast<std::streamsize>(cfg.size()));
	cf.close();

	struct StEntry {
		std::string name;
		std::vector<uint64_t> shape;
		std::vector<float> vals;
	};
	std::vector<StEntry> entries;
	auto add_zero = [&](const std::string &name, std::vector<uint64_t> shape) {
		uint64_t ne = 1u;
		for (uint64_t d : shape)
			ne *= d;
		entries.push_back({name, std::move(shape), std::vector<float>(ne, 0.01f)});
	};
	add_zero("model.embeddings.tok_embeddings.weight", {64u, 32u});
	add_zero("model.embeddings.norm.weight", {32u});
	add_zero("model.layers.0.attn.Wqkv.weight", {96u, 32u});
	add_zero("model.layers.0.attn.Wo.weight", {32u, 32u});
	add_zero("model.layers.0.mlp_norm.weight", {32u});
	add_zero("model.layers.0.mlp.Wi.weight", {128u, 32u});
	add_zero("model.layers.0.mlp.Wo.weight", {32u, 64u});
	add_zero("model.final_norm.weight", {32u});

	std::string hdr = "{";
	uint64_t off = 0u;
	for (size_t i = 0; i < entries.size(); i++) {
		const uint64_t nb = static_cast<uint64_t>(entries[i].vals.size()) * sizeof(float);
		if (i > 0)
			hdr += ",";
		hdr += "\"" + entries[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
		for (size_t j = 0; j < entries[i].shape.size(); j++) {
			if (j > 0)
				hdr += ",";
			hdr += std::to_string(entries[i].shape[j]);
		}
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
		       std::to_string(off + nb) + "]}";
		off += nb;
	}
	hdr += "}";
	const uint64_t hlen = hdr.size();
	std::ofstream sf(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
	sf.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
	sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const StEntry &e : entries) {
		sf.write(reinterpret_cast<const char *>(e.vals.data()),
		         static_cast<std::streamsize>(e.vals.size() * sizeof(float)));
	}
}

void test_bidirectional_split_wqkv(const std::string &mock_path, const std::string &hsaco_path)
{
	reset_mock();
	ScopedTempDir td("modernbert");
	write_modernbert_model_dir(td.path);

	ModelConfig cfg;
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK_EQ(open_model_store(td.path, store, &err), 0);
	CHECK_EQ(store->parse_model_config(cfg, &err), 0);
	CHECK(cfg.is_bidirectional());

	{
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, false), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}), 0);

		/* Shape mismatch on split Wqkv is rejected cleanly */
		LoraAdapter bad_shape;
		bad_shape.tensors.push_back(
			make_lora_tensor("blk.0.attn_qkv.weight", 32u, 64u, 4u, 1.0f));
		const int allocs_before = st()->active_allocs;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, bad_shape, &err), -EINVAL);
		CHECK_EQ(st()->active_allocs, allocs_before);

		/* Mid-upload OOM on the 2nd split target rolls back all device allocations */
		LoraAdapter good;
		good.tensors.push_back(
			make_lora_tensor("blk.0.attn_qkv.weight", 32u, 96u, 4u, 1.5f));
		st()->fail_malloc_after = 3; /* Q A+B succeed, K A succeeds, K B fails */
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, good, &err), -ENOMEM);
		st()->fail_malloc_after = -1;
		CHECK_EQ(st()->active_allocs, allocs_before);

		/* Successful split Wqkv load dispatches 3 LoRA residuals with out_offset = 0 */
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, good, &err), 0);
		const ActiveLoraBinding b{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b, 1u), 0);

		const int32_t toks[2] = {1, 2};
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		clear_logs();
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 2u), 0);
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 3);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 3);

		const mock_hip_launch_record *lb0 = find_launch("lora_project_b_add_f16", 0);
		const mock_hip_launch_record *lb1 = find_launch("lora_project_b_add_f16", 1);
		const mock_hip_launch_record *lb2 = find_launch("lora_project_b_add_f16", 2);
		CHECK(lb0 != nullptr && lb1 != nullptr && lb2 != nullptr);
		const mock_hip_launch_record *lbs[3] = {lb0, lb1, lb2};
		for (int i = 0; i < 3; i++) {
			CHECK_EQ(lbs[i]->args[3], 4ULL);  /* rank */
			CHECK_EQ(lbs[i]->args[4], 32ULL); /* out_dim */
			CHECK_EQ(lbs[i]->args[5], 32ULL); /* out_stride */
			CHECK_EQ(lbs[i]->args[6], 0ULL);  /* out_offset */
			CHECK_EQ(lbs[i]->args[7], 2ULL);  /* rows */
			CHECK(std::fabs(u32_bits_to_f32(static_cast<uint32_t>(lbs[i]->args[8])) -
			                1.5f) < 1e-6f);
		}
		CHECK(lb0->args[1] != lb1->args[1] && lb1->args[1] != lb2->args[1] &&
		      lb0->args[1] != lb2->args[1]);
	}

	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP bidirectional split Wqkv LoRA & OOM rollback\n");
}

void test_scratch_growth_oom_rollback_and_graph_safety(const std::string &mock_path,
                                                       const std::string &hsaco_path)
{
	reset_mock();
	TempFile tf;
	write_qwen3_test_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	{
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_hip_graph_enabled(true);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 2u, 16u}), 0);

		LoraAdapter ad_r4;
		ad_r4.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.5f));
		LoraAdapter ad_r8;
		ad_r8.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 8u, 1.0f));
		LoraAdapter ad_r16;
		ad_r16.tensors.push_back(
			make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 16u, 2.0f));

		std::string err;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad_r4, &err), 0);
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(2u, ad_r8, &err), 0);

		const ActiveLoraBinding b_r4{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b_r4, 1u), 0);

		int32_t tok = 1;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u), 0);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(st()->illegal_capture_ops, 0);

		/* 1. OOM growing scratch in set_active_loras preserves rank-4 buffer & graph safety */
		const int allocs_with_r4 = st()->active_allocs;
		const ActiveLoraBinding b_r8{2u, 1.0f};
		st()->fail_malloc_after = 0;
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b_r8, 1u), -ENOMEM);
		st()->fail_malloc_after = -1;
		CHECK_EQ(st()->active_allocs, allocs_with_r4);

		/* Rolled-back adapter 1 remains capture-safe on scale change */
		const ActiveLoraBinding b_r4_scaled{1u, 0.5f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b_r4_scaled, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 1u, 1u), 0);
		CHECK_EQ(st()->captures, 2);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(count_graph_nodes_named("lora_project_a_f16"), 1);

		/* 2. OOM growing scratch during active reload preserves old adapter & scratch */
		const int allocs_before_reload = st()->active_allocs;
		st()->fail_malloc_after = 2; /* A + B upload succeed, scratch realloc fails */
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad_r16, &err), -ENOMEM);
		st()->fail_malloc_after = -1;
		CHECK_EQ(st()->active_allocs, allocs_before_reload);

		/* Old adapter 1 (rank 4, scale 1.5 * 0.5 = 0.75) still runs capture-safely */
		const ActiveLoraBinding b_r4_recheck{1u, 0.25f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b_r4_recheck, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 2u, 1u), 0);
		CHECK_EQ(st()->captures, 3);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(count_graph_nodes_named("lora_project_a_f16"), 1);
		bool saw_r4_old = false;
		for (int i = 0; i < st()->graph_node_log_count; i++) {
			if (std::strcmp(st()->graph_node_log[i].name, "lora_project_b_add_f16") ==
			            0 &&
			    st()->graph_node_log[i].args[3] == 4ULL &&
			    std::fabs(u32_bits_to_f32(static_cast<uint32_t>(
					      st()->graph_node_log[i].args[8])) -
			              0.375f) < 1e-6f) {
				saw_r4_old = true;
			}
		}
		CHECK(saw_r4_old);

		/* 3. Subsequent successful growth to rank 8 updates scratch without token-buf teardown */
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b_r8, 1u), 0);
		clear_logs();
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range(0u, cfg.n_layers, 3u, 1u), 0);
		CHECK_EQ(st()->captures, 4);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(count_graph_nodes_named("lora_project_a_f16"), 1);
	}

	CHECK_EQ(st()->live_graphs, 0);
	CHECK_EQ(st()->live_graph_execs, 0);
	CHECK_EQ(st()->graph_bad_destroys, 0);
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP LoRA scratch-growth OOM rollback & graph capture safety\n");
}

void test_embed_only_shard_lora_noop(const std::string &mock_path, const std::string &hsaco_path)
{
	reset_mock();
	TempFile tf;
	write_qwen3_test_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	{
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, 0u, /*load_embed=*/true,
		                         /*load_head=*/false),
		         0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}), 0);

		LoraAdapter ad;
		ad.tensors.push_back(make_lora_tensor("blk.0.attn_q.weight", 32u, 32u, 4u, 1.0f));
		ad.tensors.push_back(make_lora_tensor("output.weight", 32u, 32u, 4u, 1.0f));

		std::string err;
		const int allocs_before = st()->active_allocs;
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad, &err), 0);
		CHECK_EQ(st()->active_allocs, allocs_before);

		const ActiveLoraBinding b{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&b, 1u), 0);
		const int32_t tok = 1;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		hip->lora_capability()->unload_lora_adapter(1u);
		CHECK_EQ(hip->lora_capability()->set_active_loras(nullptr, 0u), 0);
	}

	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP embed-only pipeline shard LoRA zero-target no-op\n");
}

struct TempDirHip {
	std::filesystem::path path;
	TempDirHip()
	{
		char tmpl[] = "/tmp/cinder_lora_hip_dir_XXXXXX";
		char *d = ::mkdtemp(tmpl);
		if (d)
			path = d;
	}
	~TempDirHip()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

struct RawSfEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_simple_safetensors(const std::filesystem::path &dst,
                              const std::vector<RawSfEntry> &entries)
{
	std::string hdr = "{";
	uint64_t off = 0u;
	for (size_t i = 0u; i < entries.size(); i++) {
		const RawSfEntry &e = entries[i];
		if (i > 0u)
			hdr += ",";
		hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
		for (size_t d = 0u; d < e.shape.size(); d++) {
			if (d > 0u)
				hdr += ",";
			hdr += std::to_string(e.shape[d]);
		}
		const uint64_t end = off + static_cast<uint64_t>(e.bytes.size());
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) +
		       "]}";
		off = end;
	}
	hdr += "}";
	while ((hdr.size() & 7u) != 0u)
		hdr.push_back(' ');

	std::ofstream ofs(dst, std::ios::binary);
	const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
	ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
	ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const RawSfEntry &e : entries) {
		if (!e.bytes.empty()) {
			ofs.write(reinterpret_cast<const char *>(e.bytes.data()),
			          static_cast<std::streamsize>(e.bytes.size()));
		}
	}
}

void test_fused_qkvz_exl3_lora_dispatch(const std::string &mock_path, const std::string &hsaco_path)
{
	reset_mock();
	const uint32_t V = 32u, D = 128u, DFF = 128u;
	const uint32_t SSM_KH = 2u, SSM_KD = 64u, SSM_VH = 64u, SSM_VD = 4u;
	const uint32_t SSM_INNER = SSM_VH * SSM_VD;                /* 256 */
	const uint32_t SSM_QKV = 2u * SSM_KH * SSM_KD + SSM_INNER; /* 512 */
	const uint32_t QKVZ_R = SSM_QKV + SSM_INNER;               /* 768 */

	TempDirHip td;
	CHECK(!td.path.empty());
	{
		std::ofstream ofs(td.path / "config.json");
		ofs << R"({"model_type":"qwen3_5_text","vocab_size":32,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"linear_num_key_heads":2,"linear_key_head_dim":64,"linear_num_value_heads":64,"linear_value_head_dim":4,"linear_conv_kernel_dim":4,"layer_types":["linear_attention"],"quantization_config":{"quant_method":"exl3","version":1}})";
	}

	std::vector<RawSfEntry> ts;
	auto add_bf16 = [&](const std::string &name, const std::vector<uint64_t> &shape) {
		uint64_t nelem = 1u;
		for (uint64_t s : shape)
			nelem *= s;
		ts.push_back(RawSfEntry{name, "BF16", shape,
		                        std::vector<uint8_t>(static_cast<size_t>(nelem) * 2u, 0u)});
	};
	auto add_f32 = [&](const std::string &name, const std::vector<uint64_t> &shape) {
		uint64_t nelem = 1u;
		for (uint64_t s : shape)
			nelem *= s;
		ts.push_back(RawSfEntry{name, "F32", shape,
		                        std::vector<uint8_t>(static_cast<size_t>(nelem) * 4u, 0u)});
	};

	add_bf16("model.embed_tokens.weight", {V, D});
	add_bf16("model.norm.weight", {D});
	const std::string p0 = "model.layers.0.";
	add_bf16(p0 + "input_layernorm.weight", {D});
	add_bf16(p0 + "post_attention_layernorm.weight", {D});

	/* Non-row-sliceable EXL3 fused in_proj_qkvz ([K/16=8, R/16=48, 8*8=64] I16, 4 bpw). */
	ts.push_back(RawSfEntry{p0 + "linear_attn.in_proj_qkvz.trellis",
	                        "I16",
	                        {D / 16u, QKVZ_R / 16u, 64u},
	                        std::vector<uint8_t>((D / 16u) * (QKVZ_R / 16u) * 64u * 2u, 0u)});
	ts.push_back(RawSfEntry{
		p0 + "linear_attn.in_proj_qkvz.suh", "F16", {D}, std::vector<uint8_t>(D * 2u, 0u)});
	ts.push_back(RawSfEntry{p0 + "linear_attn.in_proj_qkvz.svh",
	                        "F16",
	                        {QKVZ_R},
	                        std::vector<uint8_t>(QKVZ_R * 2u, 0u)});

	add_bf16(p0 + "linear_attn.in_proj_a.weight", {SSM_VH, D});
	add_bf16(p0 + "linear_attn.in_proj_b.weight", {SSM_VH, D});
	add_bf16(p0 + "linear_attn.out_proj.weight", {D, SSM_INNER});
	add_f32(p0 + "linear_attn.A_log", {SSM_VH});
	add_bf16(p0 + "linear_attn.dt_bias", {SSM_VH});
	add_bf16(p0 + "linear_attn.norm.weight", {SSM_VD});
	add_bf16(p0 + "linear_attn.conv1d.weight", {SSM_QKV, 1u, 4u});
	add_bf16(p0 + "mlp.gate_proj.weight", {DFF, D});
	add_bf16(p0 + "mlp.up_proj.weight", {DFF, D});
	add_bf16(p0 + "mlp.down_proj.weight", {D, DFF});
	write_simple_safetensors(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK_EQ(open_model_store(td.path.string(), store, &err), 0);
	CHECK(store != nullptr);
	ModelConfig cfg{};
	CHECK_EQ(store->parse_model_config(cfg, &err), 0);

	{
		auto hip = create_hip_backend(mock_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(*store, cfg, 0u, 1u, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}), 0);

		LoraAdapter ad;
		ad.name = "hip_fused_qkvz_lora";
		ad.tensors.push_back(
			make_lora_tensor("blk.0.attn_qkv.weight", D, SSM_QKV, 4u, 1.5f));
		ad.tensors.push_back(
			make_lora_tensor("blk.0.attn_gate.weight", D, SSM_INNER, 4u, 0.75f));

		err.clear();
		CHECK_EQ(hip->lora_capability()->load_lora_adapter(1u, ad, &err), 0);
		const ActiveLoraBinding bind{1u, 1.0f};
		CHECK_EQ(hip->lora_capability()->set_active_loras(&bind, 1u), 0);

		clear_logs();
		const int32_t toks[2] = {1, 2};
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range(0u, 1u, 0u, 2u), 0);

		CHECK_EQ(count_launches_named("split_pair_rows"), 1);
		CHECK_EQ(count_launches_named("lora_project_a_f16"), 2);
		CHECK_EQ(count_launches_named("lora_project_b_add_f16"), 2);

		const mock_hip_launch_record *b0 = find_launch("lora_project_b_add_f16", 0);
		const mock_hip_launch_record *b1 = find_launch("lora_project_b_add_f16", 1);
		CHECK(b0 != nullptr && b1 != nullptr);
		/* Signature: pppuuuuuf -> args[3]=rank, args[4]=out_dim, args[5]=out_stride, args[6]=out_offset */
		CHECK_EQ(b0->args[4], SSM_QKV);
		CHECK_EQ(b0->args[5], QKVZ_R);
		CHECK_EQ(b0->args[6], 0u);
		CHECK_EQ(b1->args[4], SSM_INNER);
		CHECK_EQ(b1->args[5], QKVZ_R);
		CHECK_EQ(b1->args[6], SSM_QKV);

		hip->lora_capability()->unload_lora_adapter(1u);
	}

	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	CHECK_EQ(st()->free_while_async_pending, 0);
	std::printf("  [PASS] mock-HIP fused EXL3 attn_qkvz LoRA dispatch (AttnQkv + AttnGate)\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	const std::string mock_path = (argc > 1) ? argv[1] : "./build/test_mock_hip.dylib";
	g_mock.dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!g_mock.dl) {
		std::fprintf(stderr, "cannot load %s: %s\n", mock_path.c_str(), dlerror());
		return 1;
	}
	g_mock.get_state =
		reinterpret_cast<mock_hip_state *(*)()>(dlsym(g_mock.dl, "mock_hip_get_state"));
	g_mock.reset_state = reinterpret_cast<void (*)()>(dlsym(g_mock.dl, "mock_hip_reset_state"));
	g_mock.set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(g_mock.dl, "mock_hip_set_signature"));
	if (!g_mock.get_state || !g_mock.reset_state || !g_mock.set_signature) {
		std::fprintf(stderr, "mock HIP dylib missing required entry points\n");
		return 1;
	}
	register_signatures();

	TempFile elf_hsaco;
	const uint8_t elf_hdr[128] = {0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u};
	if (!elf_hsaco.write_bytes(elf_hdr, sizeof(elf_hdr))) {
		std::fprintf(stderr, "failed to create dummy HSACO\n");
		return 1;
	}

	std::printf("=== test_engine_lora_hip ===\n");
	test_missing_symbols_validation_and_leak_free_teardown(mock_path, elf_hsaco.path);
	test_prefill_decode_dispatch_stacked_and_fused(mock_path, elf_hsaco.path);
	test_hip_graph_invalidation_on_adapter_switch(mock_path, elf_hsaco.path);
	test_head_screen_bypass_when_lm_head_lora_active(mock_path, elf_hsaco.path);
	test_direct_q_mla_attn_q(mock_path, elf_hsaco.path);
	test_bidirectional_split_wqkv(mock_path, elf_hsaco.path);
	test_scratch_growth_oom_rollback_and_graph_safety(mock_path, elf_hsaco.path);
	test_embed_only_shard_lora_noop(mock_path, elf_hsaco.path);
	test_fused_qkvz_exl3_lora_dispatch(mock_path, elf_hsaco.path);

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_lora_hip: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("=== ALL test_engine_lora_hip PASSED ===\n");
	return 0;
}
