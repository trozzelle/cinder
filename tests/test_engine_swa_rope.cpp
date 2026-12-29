/*
 * Cinder: tests/test_engine_swa_rope.cpp
 *
 * Unit & oracle tests for generalized per-layer Sliding Window Attention (bounded ring),
 * generalized RoPE scaling (Standard / Linear / Llama 3 / YaRN / local theta),
 * qwen3moe GGUF, Mistral / Ministral / Mixtral loaders, BackendStateCoordinator
 * SWA ring lifecycle/snapshots, and CpuRefBackend SWA + RoPE reference execution.
 */
#include "backend_state_coordinator.h"
#include "gguf.h"
#include "hf_config.h"
#include "kv_block_pool.h"
#include "mla_model.h"
#include "model_config.h"
#include "json.h"
#include "model_fit.h"
#include "model_store.h"
#include <unistd.h>
#include "backend.h"
#include <map>
#include <memory>
#include "rope_math.h"
#include "tokenizer.h"
#include "scheduler.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

void test_swa_ring_sizing()
{
	CHECK(KvBlockPool::swa_ring_blocks_for(0u, 131072u, 128u) == 0u, "W=0 -> 0 blocks");
	CHECK(KvBlockPool::swa_ring_blocks_for(128u, 0u, 128u) == 0u, "max_seq=0 -> 0 blocks");
	CHECK(KvBlockPool::swa_ring_blocks_for(128u, 131072u, 128u) == 17u,
	      "W=128 chunk=128 -> ceil(255/16)+1 = 17");
	CHECK(KvBlockPool::swa_ring_blocks_for(128u, 131072u, 1u) == 9u,
	      "W=128 chunk=1 -> ceil(128/16)+1 = 9");
	CHECK(KvBlockPool::swa_ring_blocks_for(4096u, 131072u, 128u) == 265u,
	      "W=4096 chunk=128 -> ceil(4223/16)+1 = 265");
	CHECK(KvBlockPool::swa_ring_blocks_for(4096u, 2048u, 128u) == 128u,
	      "clamped to max_seq blocks");
	CHECK(KvBlockPool::swa_ring_blocks_for(24u, 512u, 16u) == 4u,
	      "W=24 chunk=16 -> ceil(39/16)+1 = 4");
}

void test_rope_math_oracle()
{
	std::vector<float> inv;
	float mscale = 0.0f;

	/* 1. Validation failures */
	RopeScalingParams bad{};
	CHECK(compute_rope_inv_freq(0u, 10000.0f, bad, inv, mscale) == -EINVAL, "dim=0 rejected");
	CHECK(compute_rope_inv_freq(63u, 10000.0f, bad, inv, mscale) == -EINVAL,
	      "odd dim rejected");
	CHECK(compute_rope_inv_freq(64u, 0.0f, bad, inv, mscale) == -EINVAL, "theta=0 rejected");
	bad.factor = 0.0f;
	CHECK(compute_rope_inv_freq(64u, 10000.0f, bad, inv, mscale) == -EINVAL,
	      "factor=0 rejected");
	bad = RopeScalingParams{};
	bad.type = RopeScalingType::Llama3;
	bad.orig_ctx = 0u;
	CHECK(compute_rope_inv_freq(64u, 500000.0f, bad, inv, mscale) == -EINVAL,
	      "llama3 orig_ctx=0 rejected");
	bad.orig_ctx = 8192u;
	bad.low_freq_factor = 4.0f;
	bad.high_freq_factor = 2.0f;
	CHECK(compute_rope_inv_freq(64u, 500000.0f, bad, inv, mscale) == -EINVAL,
	      "llama3 high<low rejected");
	/* Equal low_freq_factor == high_freq_factor (e.g. Llama 4 Scout: 1.0 == 1.0) is valid. */
	bad.low_freq_factor = 1.0f;
	bad.high_freq_factor = 1.0f;
	bad.factor = 16.0f;
	CHECK(compute_rope_inv_freq(64u, 500000.0f, bad, inv, mscale) == 0,
	      "llama3 high==low accepted");

	/* 2. Standard None */
	RopeScalingParams p_none{};
	CHECK(compute_rope_inv_freq(64u, 10000.0f, p_none, inv, mscale) == 0, "None succeeds");
	CHECK(inv.size() == 32u && std::fabs(mscale - 1.0f) < 1e-6f, "None size/mscale");
	for (uint32_t i = 0u; i < 32u; i++) {
		const float exp_f = static_cast<float>(std::pow(10000.0, -2.0 * i / 64.0));
		CHECK(std::fabs(inv[i] - exp_f) < 1e-7f, "None inv_freq exact");
	}

	/* 3. Linear */
	RopeScalingParams p_lin{};
	p_lin.type = RopeScalingType::Linear;
	p_lin.factor = 8.0f;
	CHECK(compute_rope_inv_freq(64u, 1000000.0f, p_lin, inv, mscale) == 0, "Linear succeeds");
	CHECK(std::fabs(mscale - 1.0f) < 1e-6f, "Linear mscale=1");
	for (uint32_t i = 0u; i < 32u; i++) {
		const float exp_f = static_cast<float>(std::pow(1000000.0, -2.0 * i / 64.0) / 8.0);
		CHECK(std::fabs(inv[i] - exp_f) < 1e-7f, "Linear inv_freq exact");
	}

	/* 4. Llama 3 wavelength bands */
	RopeScalingParams p_l3{};
	p_l3.type = RopeScalingType::Llama3;
	p_l3.factor = 8.0f;
	p_l3.orig_ctx = 8192u;
	p_l3.low_freq_factor = 1.0f;
	p_l3.high_freq_factor = 4.0f;
	CHECK(compute_rope_inv_freq(128u, 500000.0f, p_l3, inv, mscale) == 0, "Llama3 succeeds");
	CHECK(inv.size() == 64u && std::fabs(mscale - 1.0f) < 1e-6f, "Llama3 size/mscale");
	/* i=0 has wavelength 2*pi << 2048 -> unchanged (1.0) */
	CHECK(std::fabs(inv[0] - 1.0f) < 1e-6f, "Llama3 high-freq band preserved");
	/* i=63 has very long wavelength > 8192 -> scaled by 1/8 */
	const float l3_last_exp = static_cast<float>(std::pow(500000.0, -2.0 * 63.0 / 128.0) / 8.0);
	CHECK(std::fabs(inv[63] - l3_last_exp) < 1e-9f, "Llama3 low-freq band divided by factor");

	/* 5. YaRN matches mla_rope_inv_freq bit-for-bit */
	RopeScalingParams p_yarn{};
	p_yarn.type = RopeScalingType::Yarn;
	p_yarn.factor = 32.0f;
	p_yarn.orig_ctx = 4096u;
	p_yarn.beta_fast = 32.0f;
	p_yarn.beta_slow = 1.0f;
	p_yarn.mscale = 1.0f;
	p_yarn.mscale_all_dim = 0.0f;
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0, "YaRN succeeds");

	MlaParams mp{};
	mp.qk_rope_head_dim = 64u;
	mp.rope_yarn_factor = 32.0f;
	mp.rope_yarn_orig_ctx = 4096u;
	mp.rope_yarn_beta_fast = 32.0f;
	mp.rope_yarn_beta_slow = 1.0f;
	std::vector<float> mla_inv;
	mla_rope_inv_freq(mp, 150000.0f, mla_inv);
	CHECK(inv.size() == mla_inv.size(), "YaRN matches mla_rope_inv_freq size");
	for (size_t i = 0; i < inv.size(); i++)
		CHECK(inv[i] == mla_inv[i], "YaRN inv_freq matches mla_rope_inv_freq bit-for-bit");
	const float exp_ms = rope_yarn_get_mscale(32.0f, 1.0f);
	CHECK(std::fabs(mscale - exp_ms) < 1e-6f, "YaRN default mscale");

	/* YaRN explicit attention_factor overrides mscale */
	p_yarn.attention_factor = 1.25f;
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0,
	      "YaRN attn_factor succeeds");
	CHECK(std::fabs(mscale - 1.25f) < 1e-6f, "YaRN explicit attention_factor wins");

	/* YaRN mscale_all_dim ratio */
	p_yarn.attention_factor = 0.0f;
	p_yarn.mscale = 1.0f;
	p_yarn.mscale_all_dim = 1.0f;
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0,
	      "YaRN mscale_all_dim succeeds");
	CHECK(std::fabs(mscale - 1.0f) < 1e-6f, "YaRN mscale == mscale_all_dim -> 1.0");
	/* Explicit mscale=0 with mscale_all_dim>0 matches HF truthy guard -> get_mscale(factor, 1.0) */
	p_yarn.mscale = 0.0f;
	p_yarn.mscale_all_dim = 1.0f;
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0,
	      "YaRN mscale=0 mscale_all_dim=1 succeeds");
	CHECK(std::fabs(mscale - exp_ms) < 1e-6f, "YaRN fallback uses get_mscale(factor, 1.0)");
	/* Non-1 mscale without mscale_all_dim also falls back to get_mscale(factor, 1.0) */
	p_yarn.mscale = 2.0f;
	p_yarn.mscale_all_dim = 0.0f;
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0,
	      "YaRN mscale=2 mscale_all_dim=0 succeeds");
	CHECK(std::fabs(mscale - exp_ms) < 1e-6f,
	      "YaRN mscale without mscale_all_dim uses get_mscale(factor, 1.0)");
}

void test_model_config_swa_helpers()
{
	ModelConfig cfg{};
	cfg.n_layers = 4u;
	cfg.n_kv_heads = 4u;
	cfg.head_dim = 64u;
	cfg.sliding_window = 128u;
	cfg.layer_sliding_windows = {128u, 0u, 128u, 0u};
	cfg.rope_theta_local = 10000.0f;

	CHECK(cfg.has_any_swa(), "hybrid has_any_swa");
	CHECK(cfg.has_any_full_kv(), "hybrid has_any_full_kv");
	CHECK(cfg.layer_sliding_window(0u) == 128u, "layer 0 SWA");
	CHECK(cfg.layer_sliding_window(1u) == 0u, "layer 1 full");
	CHECK(rope_uses_local_table(cfg, 0u), "SWA layer uses local RoPE table");
	CHECK(!rope_uses_local_table(cfg, 1u), "full layer uses global RoPE table");

	/* layer_state_bytes caps SWA layers at W */
	const size_t full_b = cfg.layer_state_bytes(1u, 1000u);
	const size_t swa_b = cfg.layer_state_bytes(0u, 1000u);
	CHECK(full_b == 2u * 1000u * 4u * 64u * 2u, "full layer state bytes");
	CHECK(swa_b == 2u * 128u * 4u * 64u * 2u, "SWA layer state bytes capped at W");
	CHECK(tool_call_format_for(ArchKind::Mistral, false) == ToolCallFormat::Mistral,
	      "ArchKind::Mistral auto tool call format");
}

/* Minimal synthetic GGUF v3 writer for loader tests */
struct MiniGgufWriter {
	std::vector<uint8_t> kv_buf;
	std::vector<uint8_t> ti_buf;
	std::vector<uint8_t> data_buf;
	uint64_t n_kv = 0u;
	uint64_t n_tensors = 0u;

	static void push_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		push_u32(b, u);
	}
	static void push_str(std::vector<uint8_t> &b, const std::string &s)
	{
		push_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_str(const std::string &k, const std::string &v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 8u); /* GGUF_TYPE_STRING */
		push_str(kv_buf, v);
		n_kv++;
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 4u); /* GGUF_TYPE_UINT32 */
		push_u32(kv_buf, v);
		n_kv++;
	}
	void add_f32(const std::string &k, float v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 6u); /* GGUF_TYPE_FLOAT32 */
		push_f32(kv_buf, v);
		n_kv++;
	}
	void add_u32_arr(const std::string &k, const std::vector<uint32_t> &arr)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 9u); /* GGUF_TYPE_ARRAY */
		push_u32(kv_buf, 4u); /* UINT32 */
		push_u64(kv_buf, arr.size());
		for (uint32_t x : arr)
			push_u32(kv_buf, x);
		n_kv++;
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &vals)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 9u); /* GGUF_TYPE_ARRAY */
		push_u32(kv_buf, 8u); /* GGUF_TYPE_STRING */
		push_u64(kv_buf, vals.size());
		for (const std::string &s : vals)
			push_str(kv_buf, s);
		n_kv++;
	}
	void add_f32_tensor_vals(const std::string &name, const std::vector<uint64_t> &dims,
	                         const std::vector<float> &vals)
	{
		while ((data_buf.size() & 31u) != 0u)
			data_buf.push_back(0u);
		const uint64_t off = data_buf.size();
		push_str(ti_buf, name);
		push_u32(ti_buf, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			push_u64(ti_buf, d);
		push_u32(ti_buf, 0u); /* F32 */
		push_u64(ti_buf, off);
		const size_t nb = vals.size() * sizeof(float);
		const size_t cur = data_buf.size();
		data_buf.resize(cur + nb);
		std::memcpy(data_buf.data() + cur, vals.data(), nb);
		n_tensors++;
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims)
	{
		while ((data_buf.size() & 31u) != 0u)
			data_buf.push_back(0u);
		const uint64_t off = data_buf.size();
		push_str(ti_buf, name);
		push_u32(ti_buf, static_cast<uint32_t>(dims.size()));
		uint64_t ne = 1u;
		for (uint64_t d : dims) {
			push_u64(ti_buf, d);
			ne *= d;
		}
		push_u32(ti_buf, 0u); /* F32 */
		push_u64(ti_buf, off);
		data_buf.resize(data_buf.size() + static_cast<size_t>(ne * 4u), 0u);
		n_tensors++;
	}

	bool write_file(const std::string &path) const
	{
		std::vector<uint8_t> out;
		push_u32(out, 0x46554747u); /* GGUF */
		push_u32(out, 3u);          /* v3 */
		push_u64(out, n_tensors);
		push_u64(out, n_kv);
		out.insert(out.end(), kv_buf.begin(), kv_buf.end());
		out.insert(out.end(), ti_buf.begin(), ti_buf.end());
		while ((out.size() & 31u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data_buf.begin(), data_buf.end());
		FILE *f = std::fopen(path.c_str(), "wb");
		if (!f)
			return false;
		const bool ok = (std::fwrite(out.data(), 1u, out.size(), f) == out.size());
		std::fclose(f);
		return ok;
	}
};

void test_gguf_loaders()
{
	const std::string p1 = "/tmp/cinder_test_qwen3moe_" + std::to_string(::getpid()) + ".gguf";
	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "qwen3moe");
		w.add_u32("qwen3moe.block_count", 2u);
		w.add_u32("qwen3moe.embedding_length", 64u);
		w.add_u32("qwen3moe.feed_forward_length", 128u);
		w.add_u32("qwen3moe.attention.head_count", 4u);
		w.add_u32("qwen3moe.attention.head_count_kv", 2u);
		w.add_u32("qwen3moe.expert_count", 4u);
		w.add_u32("qwen3moe.expert_used_count", 2u);
		w.add_f32("qwen3moe.rope.freq_base", 1000000.0f);
		w.add_f32_tensor("token_embd.weight", {64u, 256u});
		/* Layer 0 dense, Layer 1 MoE -> verifies first_moe_layer scan */
		w.add_f32_tensor("blk.0.ffn_gate.weight", {64u, 128u});
		w.add_f32_tensor("blk.1.ffn_gate_exps.weight", {64u, 96u, 4u});
		w.add_f32_tensor("blk.0.attn_q_norm.weight", {16u});
		CHECK(w.write_file(p1), "write synthetic qwen3moe gguf");

		GgufFile gf;
		std::string err;
		CHECK(gf.open(p1, &err) == 0, "open qwen3moe gguf");
		ModelConfig cfg;
		CHECK(gf.parse_model_config(cfg, &err) == 0, "parse qwen3moe gguf");
		CHECK(cfg.arch == ArchKind::Qwen3, "qwen3moe -> ArchKind::Qwen3");
		CHECK(cfg.rope_neox, "qwen3moe rope_neox = true");
		CHECK(cfg.has_qk_norm, "qwen3moe qk_norm detected");
		CHECK(cfg.n_experts == 4u && cfg.n_experts_used == 2u, "qwen3moe expert counts");
		CHECK(cfg.d_ff_expert == 96u, "qwen3moe d_ff_expert inferred from blk.1");
	}
	::unlink(p1.c_str());

	const std::string p2 = "/tmp/cinder_test_mistral3_" + std::to_string(::getpid()) + ".gguf";
	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "mistral3");
		w.add_u32("mistral3.block_count", 4u);
		w.add_u32("mistral3.embedding_length", 64u);
		w.add_u32("mistral3.feed_forward_length", 128u);
		w.add_u32("mistral3.attention.head_count", 4u);
		w.add_u32("mistral3.attention.head_count_kv", 2u);
		w.add_f32("mistral3.rope.freq_base", 1000000.0f);
		w.add_u32_arr("mistral3.attention.sliding_window", {128u, 128u, 128u, 0u});
		w.add_str("mistral3.rope.scaling.type", "yarn");
		w.add_f32("mistral3.rope.scaling.factor", 16.0f);
		w.add_u32("mistral3.rope.scaling.original_context_length", 16384u);
		w.add_f32("mistral3.rope.scaling.yarn_log_multiplier", 1.0f);
		w.add_f32_tensor("token_embd.weight", {64u, 256u});
		CHECK(w.write_file(p2), "write synthetic mistral3 gguf");

		GgufFile gf;
		std::string err;
		CHECK(gf.open(p2, &err) == 0, "open mistral3 gguf");
		ModelConfig cfg;
		CHECK(gf.parse_model_config(cfg, &err) == 0, "parse mistral3 gguf");
		CHECK(cfg.arch == ArchKind::Mistral, "mistral3 -> ArchKind::Mistral");
		CHECK(!cfg.rope_neox, "mistral3 GGUF uses interleaved RoPE");
		CHECK(cfg.layer_sliding_window(0u) == 128u && cfg.layer_sliding_window(3u) == 0u,
		      "mistral3 per-layer SWA array");
		CHECK(cfg.rope_scaling.type == RopeScalingType::Yarn,
		      "mistral3 YaRN scaling parsed");
		CHECK(std::fabs(cfg.rope_scaling.factor - 16.0f) < 1e-6f, "mistral3 YaRN factor");
		CHECK(cfg.rope_scaling.orig_ctx == 16384u, "mistral3 YaRN orig_ctx");
		CHECK(std::fabs(cfg.rope_scaling.mscale - 1.0f) < 1e-5f,
		      "mistral3 YaRN default mscale=1");
		CHECK(std::fabs(cfg.rope_scaling.mscale_all_dim - 1.0f) < 1e-5f,
		      "mistral3 yarn_log_multiplier maps to mscale_all_dim=1");
		std::vector<float> inv;
		float mscale_out = 0.0f;
		CHECK(compute_rope_inv_freq(16u, cfg.rope_theta, cfg.rope_scaling, inv,
		                            mscale_out) == 0,
		      "compute ministral3 YaRN inv_freq");
		CHECK(std::fabs(mscale_out - 1.0f) < 1e-6f,
		      "ministral3 YaRN mscale_out == 1.0 for factor=16");
	}
	::unlink(p2.c_str());

	/* 2b. Ministral 3 GGUF attention.temperature_scale fails fast with -ENOTSUP */
	const std::string p2b =
		"/tmp/cinder_test_mistral3_ts_" + std::to_string(::getpid()) + ".gguf";
	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "mistral3");
		w.add_u32("mistral3.block_count", 2u);
		w.add_u32("mistral3.embedding_length", 64u);
		w.add_u32("mistral3.feed_forward_length", 128u);
		w.add_u32("mistral3.attention.head_count", 4u);
		w.add_u32("mistral3.attention.head_count_kv", 2u);
		w.add_f32("mistral3.attention.temperature_scale", 0.1f);
		w.add_f32_tensor("token_embd.weight", {64u, 256u});
		CHECK(w.write_file(p2b), "write mistral3 temp_scale gguf");
		GgufFile gf;
		std::string err;
		CHECK(gf.open(p2b, &err) == 0, "open mistral3 temp_scale gguf");
		ModelConfig cfg;
		CHECK(gf.parse_model_config(cfg, &err) == 0,
		      "GGUF attention.temperature_scale parsed cleanly");
		CHECK(std::fabs(cfg.attn_temp_scale - 0.1f) < 1e-6f &&
		              std::fabs(cfg.attn_temp_floor_scale - 8192.0f) < 1e-3f &&
		              !cfg.attn_temp_nope_only && cfg.layer_uses_attn_temp(0u),
		      "GGUF attention.temperature_scale sets all-layer temp tuning");
	}
	::unlink(p2b.c_str());

	const std::string p3 = "/tmp/cinder_test_llama_swa_" + std::to_string(::getpid()) + ".gguf";
	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "llama");
		w.add_u32("llama.block_count", 4u);
		w.add_u32("llama.embedding_length", 64u);
		w.add_u32("llama.feed_forward_length", 128u);
		w.add_u32("llama.attention.head_count", 4u);
		w.add_u32("llama.attention.head_count_kv", 2u);
		w.add_u32("llama.attention.sliding_window", 4096u);
		w.add_u32("llama.attention.sliding_window_pattern", 2u);
		w.add_f32_tensor("token_embd.weight", {64u, 256u});
		CHECK(w.write_file(p3), "write synthetic llama SWA gguf");

		GgufFile gf;
		std::string err;
		CHECK(gf.open(p3, &err) == 0, "open llama SWA gguf");
		ModelConfig cfg;
		CHECK(gf.parse_model_config(cfg, &err) == 0, "parse llama SWA gguf");
		CHECK(cfg.layer_sliding_window(0u) == 4096u && cfg.layer_sliding_window(1u) == 0u &&
		              cfg.layer_sliding_window(2u) == 4096u &&
		              cfg.layer_sliding_window(3u) == 0u,
		      "llama SWA scalar period=2 alternating");
	}
	::unlink(p3.c_str());
}

void test_hf_loaders_and_mixtral_mapping()
{
	/* 1. Mixtral HF config + block_sparse_moe tensor mapping */
	{
		const char *js = R"({
			"model_type": "mixtral",
			"vocab_size": 32000,
			"num_hidden_layers": 2,
			"hidden_size": 64,
			"intermediate_size": 128,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"max_position_embeddings": 32768,
			"rope_theta": 1000000.0,
			"sliding_window": 4096,
			"num_local_experts": 8,
			"num_experts_per_tok": 2
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js, root, &err) == 0, "parse mixtral json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == 0, "hf parse mixtral");
		CHECK(cfg.arch == ArchKind::Mistral, "mixtral -> ArchKind::Mistral");
		CHECK(cfg.rope_neox, "HF mixtral uses NeoX RoPE");
		CHECK(cfg.n_experts == 8u && cfg.n_experts_used == 2u, "mixtral num_local_experts");
		CHECK(cfg.d_ff_expert == 128u, "mixtral d_ff_expert fallback");
		CHECK(cfg.expert_weights_norm, "mixtral expert_weights_norm default true");
		CHECK(cfg.layer_sliding_window(0u) == 4096u &&
		              cfg.layer_sliding_window(1u) == 4096u,
		      "mixtral pure SWA 4096");
		CHECK(!cfg.has_any_full_kv(), "mixtral pure SWA has no full KV");

		std::string canon, ekind;
		int32_t eidx = -1;
		uint32_t elayer = 0u;
		CHECK(hf_map_to_canonical("layers.1.block_sparse_moe.gate.weight", cfg, canon),
		      "map mixtral gate");
		CHECK(canon == "blk.1.ffn_gate_inp.weight", "mixtral gate canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.experts.5.w1.weight", cfg,
		                          canon, &eidx, &ekind, &elayer),
		      "map mixtral w1");
		CHECK(canon == "blk.0.ffn_gate_exps.weight" && eidx == 5 && ekind == "gate" &&
		              elayer == 0u,
		      "mixtral w1 canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.experts.5.w3.weight", cfg,
		                          canon, &eidx, &ekind, &elayer),
		      "map mixtral w3");
		CHECK(canon == "blk.0.ffn_up_exps.weight" && eidx == 5 && ekind == "up",
		      "mixtral w3 canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.experts.5.w2.weight", cfg,
		                          canon, &eidx, &ekind, &elayer),
		      "map mixtral w2");
		CHECK(canon == "blk.0.ffn_down_exps.weight" && eidx == 5 && ekind == "down",
		      "mixtral w2 canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.switch_mlp.gate_proj.weight",
		                          cfg, canon),
		      "map mixtral switch_mlp");
		CHECK(canon == "blk.0.ffn_gate_exps.weight", "mixtral switch_mlp canonical");
	}

	/* 2. Ministral 3 nested text_config + layer_types + YaRN + rope_local_base_freq */
	{
		const char *js = R"({
			"model_type": "mistral3",
			"text_config": {
				"model_type": "ministral3",
				"vocab_size": 131072,
				"num_hidden_layers": 4,
				"hidden_size": 128,
				"intermediate_size": 256,
				"num_attention_heads": 4,
				"num_key_value_heads": 2,
				"head_dim": 32,
				"max_position_embeddings": 131072,
				"rope_theta": 1000000.0,
				"rope_local_base_freq": 10000.0,
				"sliding_window": 1024,
				"layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
				"rope_parameters": {
					"rope_type": "yarn",
					"factor": 16.0,
					"original_max_position_embeddings": 16384,
					"beta_fast": 32.0,
					"beta_slow": 1.0
				}
			}
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js, root, &err) == 0, "parse ministral3 json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == 0, "hf parse ministral3");
		CHECK(cfg.arch == ArchKind::Mistral, "ministral3 -> ArchKind::Mistral");
		CHECK(cfg.layer_sliding_window(0u) == 1024u &&
		              cfg.layer_sliding_window(2u) == 1024u &&
		              cfg.layer_sliding_window(3u) == 0u,
		      "ministral3 layer_types SWA");
		CHECK(std::fabs(cfg.rope_theta_local - 10000.0f) < 1e-3f,
		      "rope_local_base_freq parsed");
		CHECK(cfg.rope_scaling.type == RopeScalingType::Yarn &&
		              cfg.rope_scaling.orig_ctx == 16384u,
		      "ministral3 YaRN rope_parameters");
	}

	/* 3. Unsupported rope_type fails fast with -ENOTSUP */
	{
		const char *js = R"({
			"model_type": "mistral",
			"vocab_size": 32000,
			"num_hidden_layers": 2,
			"hidden_size": 64,
			"intermediate_size": 128,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"rope_scaling": {"rope_type": "dynamic_bogus", "factor": 2.0}
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js, root, &err) == 0, "parse bad rope json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == -ENOTSUP,
		      "unknown rope_type -> -ENOTSUP");
	}
	/* 4. Qwen2-style use_sliding_window: false disables scalar sliding_window */
	{
		const char *js = R"({
			"model_type": "qwen2",
			"vocab_size": 32000,
			"num_hidden_layers": 4,
			"hidden_size": 64,
			"intermediate_size": 128,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"sliding_window": 4096,
			"use_sliding_window": false,
			"max_window_layers": 2
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js, root, &err) == 0, "parse qwen2 use_swa=false json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == 0,
		      "hf parse qwen2 use_swa=false");
		CHECK(!cfg.has_any_swa() && cfg.sliding_window == 0u,
		      "use_sliding_window=false disables SWA despite sliding_window=4096");
	}

	/* 5. Qwen2-style use_sliding_window: true + max_window_layers: 2 */
	{
		const char *js = R"({
			"model_type": "qwen2",
			"vocab_size": 32000,
			"num_hidden_layers": 4,
			"hidden_size": 64,
			"intermediate_size": 128,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"sliding_window": 4096,
			"use_sliding_window": true,
			"max_window_layers": 2
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js, root, &err) == 0, "parse qwen2 use_swa=true json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == 0,
		      "hf parse qwen2 use_swa=true");
		CHECK(cfg.layer_sliding_window(0u) == 0u && cfg.layer_sliding_window(1u) == 0u &&
		              cfg.layer_sliding_window(2u) == 4096u &&
		              cfg.layer_sliding_window(3u) == 4096u,
		      "use_sliding_window=true applies SWA to layers >= max_window_layers");
	}

	/* 6. All full_attention layer_types clears stale scalar sliding_window; wrong length -> -EINVAL */
	{
		const char *js_full = R"({
			"model_type": "mistral",
			"vocab_size": 32000,
			"num_hidden_layers": 2,
			"hidden_size": 64,
			"intermediate_size": 128,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"sliding_window": 4096,
			"layer_types": ["full_attention", "full_attention"]
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js_full, root, &err) == 0, "parse all-full layer_types json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == 0,
		      "hf parse all-full layer_types");
		CHECK(!cfg.has_any_swa() && cfg.sliding_window == 0u,
		      "all full_attention layer_types disables scalar sliding_window");

		const char *js_bad = R"({
			"model_type": "mistral",
			"vocab_size": 32000,
			"num_hidden_layers": 4,
			"hidden_size": 64,
			"intermediate_size": 128,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"layer_types": ["full_attention", "sliding_attention"]
		})";
		JsonValue bad_root;
		CHECK(json_parse(js_bad, bad_root, &err) == 0, "parse wrong-len layer_types json");
		ModelConfig bad_cfg;
		CHECK(hf_parse_model_config_json(bad_root, bad_cfg, &err) == -EINVAL,
		      "wrong-length layer_types -> -EINVAL");
	}

	/* 7. llama_4_scaling_beta populates Mistral 3 attention temperature tuning (all layers) */
	{
		const char *js_beta = R"({
			"model_type": "ministral3",
			"vocab_size": 32000,
			"num_hidden_layers": 2,
			"hidden_size": 64,
			"intermediate_size": 128,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"rope_parameters": {
				"rope_type": "yarn",
				"factor": 16.0,
				"original_max_position_embeddings": 16384,
				"llama_4_scaling_beta": 0.1
			}
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js_beta, root, &err) == 0, "parse llama_4_scaling_beta json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == 0,
		      "llama_4_scaling_beta parsed cleanly");

		CHECK(std::fabs(cfg.attn_temp_scale - 0.1f) < 1e-6f &&
		              std::fabs(cfg.attn_temp_floor_scale - 16384.0f) < 1e-3f &&
		              !cfg.attn_temp_nope_only && cfg.layer_uses_attn_temp(0u) &&
		              cfg.layer_uses_attn_temp(1u),
		      "llama_4_scaling_beta configures all-layer attention temperature tuning");
	}
}

void test_model_fit_swa_accounting()
{
	/* Synthetic minimal ModelStore to exercise inspect_model_footprint_store */
	class EmptyStore : public ModelStore
	{
	public:
		bool is_open() const override
		{
			return true;
		}
		size_t file_size() const override
		{
			return 0u;
		}
		size_t shard_count() const override
		{
			return 1u;
		}
		int parse_model_config(ModelConfig &, std::string *) const override
		{
			return -ENOTSUP;
		}
		int resolve_tokenizer_source(TokenizerSource &, std::string *) const override
		{
			return -ENOTSUP;
		}
		const TensorView *find_tensor(const std::string &) const override
		{
			return nullptr;
		}
		void for_each_tensor(const std::function<void(const std::string &,
		                                              const TensorView &)> &) const override
		{
		}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **,
		                       size_t *, std::string *) const override
		{
			return -ENOTSUP;
		}
	};
	EmptyStore store;

	/* 1. Pure SWA 32 layers, 128k context, W=4096 -> kv_bytes_per_token == 0, bounded rec_per_slot */
	ModelConfig pure{};
	pure.arch = ArchKind::Mistral;
	pure.n_layers = 32u;
	pure.n_heads = 32u;
	pure.n_kv_heads = 8u;
	pure.head_dim = 128u;
	pure.max_seq_len = 131072u;
	pure.sliding_window = 4096u;

	ModelFootprint fp_pure{};
	CHECK(inspect_model_footprint_store(store, pure, KvCacheType::F16, KvCacheType::F16,
	                                    fp_pure) == 0,
	      "footprint pure SWA");
	CHECK(fp_pure.kv_bytes_per_token == 0u, "pure SWA has 0 unbounded kv_bytes_per_token");
	const uint64_t row_bytes = 8ull * (256ull + 256ull);
	const uint64_t exp_rblks =
		KvBlockPool::swa_ring_blocks_for(4096u, 131072u, kDefaultPrefillChunk);
	CHECK(fp_pure.recurrent_state_per_slot == 32ull * exp_rblks * kKvBlockSize * row_bytes,
	      "pure SWA bounded ring bytes in recurrent_state_per_slot");

	/* 2. 6-layer 5:1 hybrid SWA -> kv_bytes_per_token charges only 1 full layer */
	ModelConfig hyb = pure;
	hyb.n_layers = 6u;
	hyb.layer_sliding_windows = {1024u, 1024u, 1024u, 1024u, 1024u, 0u};
	ModelFootprint fp_hyb{};
	CHECK(inspect_model_footprint_store(store, hyb, KvCacheType::F16, KvCacheType::F16,
	                                    fp_hyb) == 0,
	      "footprint hybrid SWA");
	CHECK(fp_hyb.kv_bytes_per_token == row_bytes, "5:1 hybrid charges 1 full layer per token");
	const uint64_t exp_hyb_blks =
		KvBlockPool::swa_ring_blocks_for(1024u, 131072u, kDefaultPrefillChunk);
	CHECK(fp_hyb.recurrent_state_per_slot == 5ull * exp_hyb_blks * kKvBlockSize * row_bytes,
	      "5:1 hybrid charges 5 SWA rings");
}

/* -------------------------------------------------------------------------- */
/* Task 4: BackendStateCoordinator bounded SWA ring & snapshot unit tests     */
/* -------------------------------------------------------------------------- */

class FakeSwaAdapter : public DeviceStateAdapter
{
public:
	struct LayerBuf {
		std::vector<uint8_t> k;
		std::vector<uint8_t> v;
	};
	std::vector<LayerBuf> layers;
	DeviceStateAllocPlan last_plan{};

	int alloc_device_state(const DeviceStateAllocPlan &plan, const KvBlockPool &) override
	{
		last_plan = plan;
		layers.clear();
		layers.resize(plan.layer_swa_ring_blocks.size());
		for (size_t i = 0u; i < layers.size(); i++) {
			if (plan.layer_swa_ring_blocks[i] > 0u) {
				layers[i].k.assign(plan.layer_swa_k_bytes[i], 0u);
				layers[i].v.assign(plan.layer_swa_v_bytes[i], 0u);
			} else if (plan.has_paged_kv) {
				layers[i].k.assign(plan.k_pool_bytes, 0u);
				layers[i].v.assign(plan.v_pool_bytes, 0u);
			}
		}
		return 0;
	}
	void reset_slot_non_kv(uint32_t, bool) override {}
	void reset_all_non_kv() override {}
	int transfer_batch(const StateTransferBatch &batch) override
	{
		for (const auto &op : batch.ops) {
			if (op.kind != StateTransferKind::KvRange)
				continue;
			if (op.layer_idx >= layers.size())
				return -EINVAL;
			transfer_kv_range_direct(batch, op, layers[op.layer_idx].k.data(),
			                         layers[op.layer_idx].v.data());
		}
		return 0;
	}
};

void test_state_coordinator_swa_ring()
{
	/* 1. Reject SWA ring when backend has supports_swa_ring == false */
	{
		BackendStateGeometry geom{};
		geom.magic = kSnapMagicCpu;
		geom.layer_start = 0u;
		geom.layer_end = 1u;
		geom.n_kv_heads = 2u;
		geom.head_dim = 32u;
		geom.supports_swa_ring = false;
		StateLayerDesc ld{};
		ld.kind = LayerKind::FullAttention;
		ld.sliding_window = 32u;
		geom.layers.push_back(ld);

		BackendStateCoordinator coord;
		coord.configure(geom);
		FakeSwaAdapter adapter;
		KvPoolConfig kv{};
		kv.max_seq_len = 256u;
		kv.max_slots = 2u;
		kv.prefill_chunk = 16u;
		CHECK(coord.alloc_state_paged(kv, adapter) == -ENOTSUP,
		      "SWA ring rejected with -ENOTSUP when !supports_swa_ring");
	}

	/* 2. Pure-SWA allocates 0 full-KV blocks and bounded ring */
	{
		BackendStateGeometry geom{};
		geom.magic = kSnapMagicCpu;
		geom.layer_start = 0u;
		geom.layer_end = 2u;
		geom.n_kv_heads = 2u;
		geom.head_dim = 32u;
		geom.supports_swa_ring = true;
		for (int i = 0; i < 2; i++) {
			StateLayerDesc ld{};
			ld.kind = LayerKind::FullAttention;
			ld.sliding_window = 24u;
			geom.layers.push_back(ld);
		}
		BackendStateCoordinator coord;
		coord.configure(geom);
		FakeSwaAdapter adapter;
		KvPoolConfig kv{};
		kv.max_seq_len = 256u;
		kv.max_slots = 2u;
		kv.prefill_chunk = 16u;
		CHECK(coord.alloc_state_paged(kv, adapter) == 0, "pure SWA alloc succeeds");
		CHECK(!coord.has_paged_kv(), "pure SWA has no shared full-KV pool");
		CHECK(coord.has_swa_ring(), "pure SWA has_swa_ring");
		CHECK(!coord.is_portable_pure_kv(), "pure SWA is not portable pure KV");
		CHECK(adapter.last_plan.num_blocks == 0u, "pure SWA allocates 0 shared blocks");
		CHECK(coord.layer_swa_ring_blocks(0u) == 4u, "W=24 chunk=16 -> 4 ring blocks/slot");
	}

	/* 3. Hybrid SWA+Full snapshot capture/restore past 3*W */
	{
		const uint32_t W = 24u;
		const uint32_t seq_len = 3u * W + 7u; /* 79 tokens -> multiple ring wraps */
		BackendStateGeometry geom{};
		geom.magic = kSnapMagicCpu;
		geom.layer_start = 0u;
		geom.layer_end = 2u;
		geom.n_kv_heads = 2u;
		geom.head_dim = 32u;
		geom.supports_swa_ring = true;
		StateLayerDesc l0{};
		l0.kind = LayerKind::FullAttention;
		l0.sliding_window = W;
		StateLayerDesc l1{};
		l1.kind = LayerKind::FullAttention;
		l1.sliding_window = 0u;
		geom.layers = {l0, l1};

		BackendStateCoordinator coord;
		coord.configure(geom);
		FakeSwaAdapter adapter;
		KvPoolConfig kv{};
		kv.max_seq_len = 256u;
		kv.max_slots = 2u;
		kv.prefill_chunk = 16u;
		CHECK(coord.alloc_state_paged(kv, adapter) == 0, "hybrid SWA+Full alloc");
		CHECK(coord.has_paged_kv() && coord.has_swa_ring(),
		      "hybrid owns both full and ring");
		CHECK(coord.ensure_writable_slot_blocks(0u, 0u, seq_len) == 0,
		      "reserve full blocks slot 0");

		const uint32_t rblks = coord.layer_swa_ring_blocks(0u);
		const size_t rb = coord.k_row_bytes();
		for (uint32_t p = 0u; p < seq_len; p++) {
			const uint32_t blk = p >> kKvBlockShift;
			const uint32_t off = p & (kKvBlockSize - 1u);
			const uint32_t p0 = 0u * rblks + (blk % rblks);
			const uint32_t p1 = coord.kv_pool().lookup_block(0u, blk);
			for (uint32_t kvh = 0u; kvh < 2u; kvh++) {
				const uint8_t tag =
					static_cast<uint8_t>((p * 13u + kvh * 7u) & 0xFFu);
				std::memset(adapter.layers[0].k.data() +
				                    kv_pool_row_offset(p0, kvh, off, 2u, rb),
				            tag, rb);
				std::memset(adapter.layers[0].v.data() +
				                    kv_pool_row_offset(p0, kvh, off, 2u, rb),
				            tag ^ 0x5Au, rb);
				std::memset(adapter.layers[1].k.data() +
				                    kv_pool_row_offset(p1, kvh, off, 2u, rb),
				            tag ^ 0xA5u, rb);
				std::memset(adapter.layers[1].v.data() +
				                    kv_pool_row_offset(p1, kvh, off, 2u, rb),
				            tag ^ 0xFFu, rb);
			}
		}

		StateSnapshot snap;
		CHECK(coord.capture_state_snapshot_slot(0u, seq_len, 0u, snap, adapter) == 0,
		      "capture hybrid SWA snapshot");
		const size_t expect_bytes = sizeof(StateSnapshotHeader) +
		                            static_cast<size_t>(W) * 2u * 2u * rb +
		                            static_cast<size_t>(seq_len) * 2u * 2u * rb;
		CHECK(snap.payload.size() == expect_bytes,
		      "hybrid snapshot stores W rows for SWA and seq_len for full");

		CHECK(coord.restore_state_snapshot_slot(1u, snap, seq_len - 1u, 0u, adapter) ==
		              -EINVAL,
		      "truncated restore rejected for SWA ring snapshot");

		CHECK(coord.restore_state_snapshot_slot(1u, snap, seq_len, 0u, adapter) == 0,
		      "restore hybrid SWA snapshot into slot 1");

		for (uint32_t p = seq_len - W; p < seq_len; p++) {
			const uint32_t blk = p >> kKvBlockShift;
			const uint32_t off = p & (kKvBlockSize - 1u);
			const uint32_t p0 = 1u * rblks + (blk % rblks);
			for (uint32_t kvh = 0u; kvh < 2u; kvh++) {
				const uint8_t tag =
					static_cast<uint8_t>((p * 13u + kvh * 7u) & 0xFFu);
				const uint8_t *kp = adapter.layers[0].k.data() +
				                    kv_pool_row_offset(p0, kvh, off, 2u, rb);
				const uint8_t *vp = adapter.layers[0].v.data() +
				                    kv_pool_row_offset(p0, kvh, off, 2u, rb);
				CHECK(kp[0] == tag && kp[rb - 1u] == tag,
				      "restored SWA ring K matches");
				CHECK(vp[0] == static_cast<uint8_t>(tag ^ 0x5Au),
				      "restored SWA ring V matches");
			}
		}
		for (uint32_t p = 0u; p < seq_len; p++) {
			const uint32_t blk = p >> kKvBlockShift;
			const uint32_t off = p & (kKvBlockSize - 1u);
			const uint32_t p1 = coord.kv_pool().lookup_block(1u, blk);
			for (uint32_t kvh = 0u; kvh < 2u; kvh++) {
				const uint8_t tag =
					static_cast<uint8_t>((p * 13u + kvh * 7u) & 0xFFu);
				const uint8_t *kp = adapter.layers[1].k.data() +
				                    kv_pool_row_offset(p1, kvh, off, 2u, rb);
				CHECK(kp[0] == static_cast<uint8_t>(tag ^ 0xA5u),
				      "restored full KV K matches");
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Task 5: CpuRefBackend SWA ring & generalized RoPE end-to-end oracle tests  */
/* -------------------------------------------------------------------------- */

class SyntheticSwaStore : public ModelStore
{
public:
	explicit SyntheticSwaStore(const ModelConfig &cfg, uint32_t seed = 42u)
	    : cfg_(cfg), state_(seed)
	{
		const uint32_t d = cfg.d_model;
		const uint32_t d_ff = cfg.d_ff;
		const uint32_t nh = cfg.n_heads;
		const uint32_t nkvh = cfg.n_kv_heads;
		const uint32_t hd = cfg.head_dim;
		const uint32_t v = cfg.vocab_size;

		add_f32("token_embd.weight", {d, v}, 0.15f);
		add_ones("output_norm.weight", {d});
		if (!cfg.tied_embeddings)
			add_f32("output.weight", {d, v}, 0.15f);

		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			add_ones(p + "attn_norm.weight", {d});
			add_ones(p + "ffn_norm.weight", {d});
			add_f32(p + "attn_q.weight", {d, nh * hd}, 0.12f);
			add_f32(p + "attn_k.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_v.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_output.weight", {nh * hd, d}, 0.12f);
			if (cfg.is_moe()) {
				add_f32(p + "ffn_gate_inp.weight", {d, cfg.n_experts}, 0.15f);
				add_f32(p + "ffn_gate_exps.weight",
				        {d, cfg.d_ff_expert, cfg.n_experts}, 0.10f);
				add_f32(p + "ffn_up_exps.weight",
				        {d, cfg.d_ff_expert, cfg.n_experts}, 0.10f);
				add_f32(p + "ffn_down_exps.weight",
				        {cfg.d_ff_expert, d, cfg.n_experts}, 0.10f);
			} else {
				add_f32(p + "ffn_gate.weight", {d, d_ff}, 0.10f);
				add_f32(p + "ffn_up.weight", {d, d_ff}, 0.10f);
				add_f32(p + "ffn_down.weight", {d_ff, d}, 0.10f);
			}
		}
	}

	bool is_open() const override
	{
		return true;
	}
	size_t file_size() const override
	{
		return 0u;
	}
	size_t shard_count() const override
	{
		return 1u;
	}
	int parse_model_config(ModelConfig &out, std::string *) const override
	{
		out = cfg_;
		return 0;
	}
	int resolve_tokenizer_source(TokenizerSource &, std::string *) const override
	{
		return -ENOTSUP;
	}
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = views_.find(name);
		return (it != views_.end()) ? &it->second : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		for (const auto &kv : views_)
			fn(kv.first, kv.second);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *) const override
	{
		*out_ptr = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	float next_f(float scale)
	{
		state_ = state_ * 1664525u + 1013904223u;
		const float u = static_cast<float>(state_ >> 8) / static_cast<float>(1u << 24);
		return (u * 2.0f - 1.0f) * scale;
	}
	void add_f32(const std::string &name, const std::vector<uint64_t> &dims, float scale)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		auto buf = std::make_unique<std::vector<float>>(static_cast<size_t>(ne));
		for (size_t i = 0; i < buf->size(); i++)
			(*buf)[i] = next_f(scale);
		register_view(name, dims, std::move(buf));
	}
	void add_ones(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		auto buf = std::make_unique<std::vector<float>>(static_cast<size_t>(ne), 1.0f);
		register_view(name, dims, std::move(buf));
	}
	void register_view(const std::string &name, const std::vector<uint64_t> &dims,
	                   std::unique_ptr<std::vector<float>> buf)
	{
		TensorView tv{};
		tv.name = name;
		tv.format = WeightFormat::GgmlBlock;
		tv.type = GgmlType::F32;
		tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0; i < dims.size() && i < 4u; i++)
			tv.dims[i] = dims[i];
		tv.data = reinterpret_cast<const uint8_t *>(buf->data());
		tv.nbytes = buf->size() * sizeof(float);
		blobs_.push_back(std::move(buf));
		views_[name] = tv;
	}

	ModelConfig cfg_;
	uint32_t state_;
	std::vector<std::unique_ptr<std::vector<float>>> blobs_;
	std::map<std::string, TensorView> views_;
};

float run_cpu_sequence(ComputeBackend &be, const std::vector<int32_t> &tokens, uint32_t chunk,
                       uint32_t slot_id, std::vector<float> &last_logits, uint32_t vocab_size)
{
	uint32_t pos = 0u;
	uint32_t last_n = 1u;
	while (pos < tokens.size()) {
		const uint32_t n =
			std::min<uint32_t>(chunk, static_cast<uint32_t>(tokens.size() - pos));
		if (be.embed_tokens(tokens.data() + pos, n) != 0)
			return -1.0f;
		if (be.run_layer_range_slot(0u, 2u, slot_id, pos, n) != 0)
			return -1.0f;
		pos += n;
		last_n = n;
	}
	last_logits.resize(vocab_size);
	if (be.final_norm_and_lm_head(last_n, /*last_token_only=*/true, last_logits.data()) != 0)
		return -1.0f;
	return 0.0f;
}

void test_cpu_swa_ring_and_rope_oracle()
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Mistral;
	cfg.vocab_size = 64u;
	cfg.n_layers = 2u;
	cfg.d_model = 64u;
	cfg.d_ff = 128u;
	cfg.n_heads = 2u;
	cfg.n_kv_heads = 2u;
	cfg.head_dim = 32u;
	cfg.rotary_dim = 32u;
	cfg.max_seq_len = 256u;
	cfg.rope_theta = 100000.0f;
	cfg.rope_neox = true;
	cfg.sliding_window = 24u;
	cfg.layer_sliding_windows = {24u, 0u}; /* hybrid: L0 SWA(24), L1 Full */

	SyntheticSwaStore store(cfg, 1234u);
	const uint32_t seq_len = 3u * 24u + 19u; /* 91 tokens -> 3+ ring wraps */
	std::vector<int32_t> toks(seq_len);
	for (uint32_t i = 0u; i < seq_len; i++)
		toks[i] = static_cast<int32_t>((i * 11u + 3u) % cfg.vocab_size);

	/* 1. Compare bounded ring (chunk=16 -> 4 ring blocks) vs un-wrapped ring (chunk=256 -> 16 blocks)
	 *    across all 7 KvCacheType formats */
	const KvCacheType types[] = {
		KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::Q8_0,
		KvCacheType::Q4_0, KvCacheType::TQ4,  KvCacheType::TQ3,
	};
	for (KvCacheType kt : types) {
		auto be_ring = create_cpu_backend();
		auto be_ref = create_cpu_backend();
		CHECK(be_ring->load_model(store, cfg, 0u, 2u, true, true) == 0, "load cpu ring");
		CHECK(be_ref->load_model(store, cfg, 0u, 2u, true, true) == 0, "load cpu ref");

		KvPoolConfig kv_ring{256u,
		                     2u,
		                     0u,
		                     kt,
		                     kt,
		                     RecurrentStateFormat::Fp32,
		                     RecurrentStateFormat::Fp32,
		                     16u};
		KvPoolConfig kv_ref{256u,
		                    2u,
		                    0u,
		                    kt,
		                    kt,
		                    RecurrentStateFormat::Fp32,
		                    RecurrentStateFormat::Fp32,
		                    256u};
		CHECK(be_ring->alloc_state_paged(kv_ring) == 0, "alloc cpu ring");
		CHECK(be_ref->alloc_state_paged(kv_ref) == 0, "alloc cpu ref");

		std::vector<float> logits_ring, logits_ref;
		CHECK(run_cpu_sequence(*be_ring, toks, 16u, 0u, logits_ring, cfg.vocab_size) ==
		              0.0f,
		      "run cpu ring chunked");
		CHECK(run_cpu_sequence(*be_ref, toks, 1u, 0u, logits_ref, cfg.vocab_size) == 0.0f,
		      "run cpu ref token-by-token");

		float max_diff = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++)
			max_diff = std::max(max_diff, std::fabs(logits_ring[v] - logits_ref[v]));
		CHECK(max_diff < 1e-5f,
		      "bounded ring matches unwrapped masked reference across KV types");
	}

	/* 2. Verify SWA actually masks old keys (logits differ from full causal model once seq_len > W) */
	{
		ModelConfig full_cfg = cfg;
		full_cfg.sliding_window = 0u;
		full_cfg.layer_sliding_windows.clear();
		auto be_swa = create_cpu_backend();
		auto be_full = create_cpu_backend();
		CHECK(be_swa->load_model(store, cfg, 0u, 2u, true, true) == 0, "load swa");
		CHECK(be_full->load_model(store, full_cfg, 0u, 2u, true, true) == 0, "load full");
		KvPoolConfig kv{256u,
		                2u,
		                0u,
		                KvCacheType::F16,
		                KvCacheType::F16,
		                RecurrentStateFormat::Fp32,
		                RecurrentStateFormat::Fp32,
		                16u};
		CHECK(be_swa->alloc_state_paged(kv) == 0 && be_full->alloc_state_paged(kv) == 0,
		      "alloc swa & full");

		std::vector<float> l_swa, l_full;
		CHECK(run_cpu_sequence(*be_swa, toks, 16u, 0u, l_swa, cfg.vocab_size) == 0.0f,
		      "run swa");
		CHECK(run_cpu_sequence(*be_full, toks, 16u, 0u, l_full, cfg.vocab_size) == 0.0f,
		      "run full");
		float max_diff = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++)
			max_diff = std::max(max_diff, std::fabs(l_swa[v] - l_full[v]));
		CHECK(max_diff > 1e-4f,
		      "SWA masking produces distinct logits from full causal past W");

		/* Oversized chunk guard: ring allocated for chunk=16 (4 blocks); n_tokens=64 must fail with -EINVAL */
		CHECK(be_swa->embed_tokens(toks.data(), 64u) == 0, "embed 64");
		CHECK(be_swa->run_layer_range_slot(0u, 2u, 1u, 0u, 64u) == -EINVAL,
		      "oversized prefill chunk exceeding SWA ring rejected with -EINVAL");

		/* Snapshot round-trip on live CpuRefBackend: capture slot 0 at seq_len, restore to slot 1, decode next */
		StateSnapshot snap;
		CHECK(be_swa->capture_state_snapshot_slot(0u, seq_len, 0u, snap) == 0,
		      "cpu capture SWA snap");
		CHECK(be_swa->restore_state_snapshot_slot(1u, snap, seq_len, 0u) == 0,
		      "cpu restore SWA snap");
		const int32_t next_tok = 7;
		std::vector<float> d0(cfg.vocab_size), d1(cfg.vocab_size);
		CHECK(be_swa->embed_tokens(&next_tok, 1u) == 0 &&
		              be_swa->run_layer_range_slot(0u, 2u, 0u, seq_len, 1u) == 0 &&
		              be_swa->final_norm_and_lm_head(1u, true, d0.data()) == 0,
		      "decode slot 0 after snap");
		CHECK(be_swa->embed_tokens(&next_tok, 1u) == 0 &&
		              be_swa->run_layer_range_slot(0u, 2u, 1u, seq_len, 1u) == 0 &&
		              be_swa->final_norm_and_lm_head(1u, true, d1.data()) == 0,
		      "decode slot 1 after restore");
		float snap_diff = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++)
			snap_diff = std::max(snap_diff, std::fabs(d0[v] - d1[v]));
		CHECK(snap_diff == 0.0f, "snapshot restore continues bit-exact decode past 3*W");

		/* Batched decode on both slots simultaneously */
		BatchItem items[2] = {{0u, seq_len + 1u}, {1u, seq_len + 1u}};
		const int32_t btoks[2] = {9, 9};
		std::vector<float> bl(2u * cfg.vocab_size);
		CHECK(be_swa->embed_tokens(btoks, 2u) == 0 &&
		              be_swa->run_layer_range_batched(0u, 2u, items, 2u) == 0 &&
		              be_swa->final_norm_and_lm_head(2u, false, bl.data()) == 0,
		      "batched decode SWA");
		float batch_diff = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++)
			batch_diff =
				std::max(batch_diff, std::fabs(bl[v] - bl[cfg.vocab_size + v]));
		CHECK(batch_diff == 0.0f,
		      "batched decode across SWA ring slots matches identically");
	}

	/* 3. Pure-SWA + Mixtral MoE + YaRN + rope_theta_local end-to-end on CpuRefBackend */
	{
		ModelConfig moe_cfg = cfg;
		moe_cfg.n_experts = 4u;
		moe_cfg.n_experts_used = 2u;
		moe_cfg.d_ff_expert = 64u;
		moe_cfg.sliding_window = 24u;
		moe_cfg.layer_sliding_windows.clear(); /* pure SWA on all layers */
		moe_cfg.rope_theta_local = 10000.0f;
		moe_cfg.rope_scaling.type = RopeScalingType::Yarn;
		moe_cfg.rope_scaling.factor = 8.0f;
		moe_cfg.rope_scaling.orig_ctx = 64u;

		SyntheticSwaStore moe_store(moe_cfg, 999u);
		auto be = create_cpu_backend();
		CHECK(be->load_model(moe_store, moe_cfg, 0u, 2u, true, true) == 0,
		      "load pure-SWA MoE YaRN");
		KvPoolConfig kv{256u,
		                2u,
		                0u,
		                KvCacheType::F16,
		                KvCacheType::F16,
		                RecurrentStateFormat::Fp32,
		                RecurrentStateFormat::Fp32,
		                16u};
		CHECK(be->alloc_state_paged(kv) == 0, "alloc pure-SWA MoE YaRN");
		std::vector<float> logits;
		CHECK(run_cpu_sequence(*be, toks, 16u, 0u, logits, moe_cfg.vocab_size) == 0.0f,
		      "run pure-SWA MoE YaRN past 3*W");
		bool all_finite = true;
		for (float x : logits)
			all_finite = all_finite && std::isfinite(x);
		CHECK(all_finite, "pure-SWA MoE YaRN logits all finite");
	}
}
void test_dual_gpu_engine_hybrid_swa_prefix_cache()
{
	const std::string path =
		"/tmp/cinder_test_hyb_swa_prefix_" + std::to_string(::getpid()) + ".gguf";
	const uint32_t V = 32u, D = 32u, Dff = 64u, Nh = 2u, Nkvh = 2u, Hd = 16u;
	auto make_vals = [](size_t n, uint32_t seed, float scale) {
		std::vector<float> v(n);
		uint32_t s = seed ? seed : 1u;
		for (size_t i = 0u; i < n; i++) {
			s ^= s << 13;
			s ^= s >> 17;
			s ^= s << 5;
			v[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * scale;
		}
		return v;
	};
	auto make_ones = [](size_t n) { return std::vector<float>(n, 1.0f); };

	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "mistral3");
		w.add_u32("mistral3.block_count", 2u);
		w.add_u32("mistral3.embedding_length", D);
		w.add_u32("mistral3.feed_forward_length", Dff);
		w.add_u32("mistral3.attention.head_count", Nh);
		w.add_u32("mistral3.attention.head_count_kv", Nkvh);
		w.add_u32("mistral3.context_length", 128u);
		w.add_f32("mistral3.rope.freq_base", 10000.0f);
		w.add_f32("mistral3.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_u32_arr("mistral3.attention.sliding_window",
		              {16u, 0u}); /* Layer 0 SWA(16), Layer 1 Full */
		std::vector<std::string> vocab;
		vocab.reserve(V);
		for (uint32_t i = 0u; i < V; i++)
			vocab.push_back("t" + std::to_string(i));
		w.add_str_arr("tokenizer.ggml.tokens", vocab);
		w.add_u32("tokenizer.ggml.bos_token_id", 0u);
		w.add_u32("tokenizer.ggml.eos_token_id", 31u);

		w.add_f32_tensor_vals("token_embd.weight", {D, V}, make_vals(V * D, 11u, 0.25f));
		w.add_f32_tensor_vals("output_norm.weight", {D}, make_ones(D));
		w.add_f32_tensor_vals("output.weight", {D, V}, make_vals(V * D, 22u, 0.25f));
		for (uint32_t l = 0u; l < 2u; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			const uint32_t b = 100u + l * 31u;
			w.add_f32_tensor_vals(p + "attn_norm.weight", {D}, make_ones(D));
			w.add_f32_tensor_vals(p + "attn_q.weight", {D, Nh * Hd},
			                      make_vals(Nh * Hd * D, b + 1u, 0.15f));
			w.add_f32_tensor_vals(p + "attn_k.weight", {D, Nkvh * Hd},
			                      make_vals(Nkvh * Hd * D, b + 2u, 0.15f));
			w.add_f32_tensor_vals(p + "attn_v.weight", {D, Nkvh * Hd},
			                      make_vals(Nkvh * Hd * D, b + 3u, 0.15f));
			w.add_f32_tensor_vals(p + "attn_output.weight", {Nh * Hd, D},
			                      make_vals(D * Nh * Hd, b + 4u, 0.15f));
			w.add_f32_tensor_vals(p + "ffn_norm.weight", {D}, make_ones(D));
			w.add_f32_tensor_vals(p + "ffn_gate.weight", {D, Dff},
			                      make_vals(Dff * D, b + 5u, 0.15f));
			w.add_f32_tensor_vals(p + "ffn_up.weight", {D, Dff},
			                      make_vals(Dff * D, b + 6u, 0.15f));
			w.add_f32_tensor_vals(p + "ffn_down.weight", {Dff, D},
			                      make_vals(D * Dff, b + 7u, 0.15f));
		}
		CHECK(w.write_file(path), "write hybrid SWA prefix-cache GGUF");
	}

	/* Prompt A (24 tokens > W=16) populates cache; Prompt B shares 20-token prefix (> W=16) with different tail */
	std::vector<int32_t> prompt_a(24u);
	for (uint32_t i = 0u; i < 24u; i++)
		prompt_a[i] = static_cast<int32_t>((i % 20u) + 1u);
	std::vector<int32_t> prompt_b(prompt_a.begin(), prompt_a.begin() + 20);
	prompt_b.push_back(25);
	prompt_b.push_back(26);
	prompt_b.push_back(27);
	prompt_b.push_back(28);

	auto run_one = [&](DualGpuEngine &eng, const std::vector<int32_t> &prompt,
	                   uint32_t checkpoint_pos, std::vector<int32_t> &out_toks) -> int {
		GenerateRequest req{};
		req.prompt_ids = prompt;
		req.max_tokens = 6u;
		req.prefix_checkpoint_pos = checkpoint_pos;
		req.temperature = 0.0f;
		RunStats stats{};
		out_toks.clear();
		return eng.generate(req, stats, [&](int32_t tid, const std::string &) {
			out_toks.push_back(tid);
			return true;
		});
	};

	EngineOptions opts_cached{};
	opts_cached.model_path = path;
	opts_cached.mode = ExecMode::SingleCpu;
	opts_cached.context_len = 128u;
	opts_cached.prefill_chunk = 16u;
	opts_cached.prefill_chunk_explicit = true;
	opts_cached.max_batch_size = 2u;
	opts_cached.prefix_cache_slots = 4u;
	opts_cached.temperature = 0.0f;

	DualGpuEngine eng_cached;
	std::string err;
	CHECK(eng_cached.init(opts_cached, &err) == 0, "init hybrid SWA DualGpuEngine (cached)");
	std::vector<int32_t> toks_a, toks_b_cached;
	CHECK(run_one(eng_cached, prompt_a, 20u, toks_a) == 0, "generate prompt A (hybrid SWA)");
	CHECK(run_one(eng_cached, prompt_b, 20u, toks_b_cached) == 0,
	      "generate prompt B (hybrid SWA cached)");
	CHECK(eng_cached.prefix_cache_stats().hits >= 1u, "hybrid SWA prefix cache recorded a hit");

	EngineOptions opts_plain = opts_cached;
	opts_plain.prefix_cache_slots = 0u;
	DualGpuEngine eng_plain;
	CHECK(eng_plain.init(opts_plain, &err) == 0, "init hybrid SWA DualGpuEngine (uncached)");
	std::vector<int32_t> toks_b_plain;
	CHECK(run_one(eng_plain, prompt_b, 0u, toks_b_plain) == 0,
	      "generate prompt B (hybrid SWA uncached)");
	CHECK(toks_b_cached == toks_b_plain && !toks_b_plain.empty(),
	      "hybrid SWA+Full cached prefix reuse matches uncached generation bit-for-bit");

	::unlink(path.c_str());
}

} /* namespace */

int main()
{
	test_swa_ring_sizing();
	test_rope_math_oracle();
	test_gguf_loaders();
	test_hf_loaders_and_mixtral_mapping();
	test_model_fit_swa_accounting();
	test_model_config_swa_helpers();
	test_state_coordinator_swa_ring();
	test_cpu_swa_ring_and_rope_oracle();
	test_dual_gpu_engine_hybrid_swa_prefix_cache();

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_swa_rope\n");
	return 0;
}
