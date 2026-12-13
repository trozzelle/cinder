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
#include "rope_math.h"
#include "tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace cinder;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                        \
	do {                                                                                    \
		if (!(cond)) {                                                                  \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
			g_failures++;                                                           \
		}                                                                               \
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
	CHECK(compute_rope_inv_freq(63u, 10000.0f, bad, inv, mscale) == -EINVAL, "odd dim rejected");
	CHECK(compute_rope_inv_freq(64u, 0.0f, bad, inv, mscale) == -EINVAL, "theta=0 rejected");
	bad.factor = 0.0f;
	CHECK(compute_rope_inv_freq(64u, 10000.0f, bad, inv, mscale) == -EINVAL, "factor=0 rejected");
	bad = RopeScalingParams{};
	bad.type = RopeScalingType::Llama3;
	bad.orig_ctx = 0u;
	CHECK(compute_rope_inv_freq(64u, 500000.0f, bad, inv, mscale) == -EINVAL, "llama3 orig_ctx=0 rejected");
	bad.orig_ctx = 8192u;
	bad.low_freq_factor = 4.0f;
	bad.high_freq_factor = 4.0f;
	CHECK(compute_rope_inv_freq(64u, 500000.0f, bad, inv, mscale) == -EINVAL, "llama3 high<=low rejected");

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
	p_lin.type   = RopeScalingType::Linear;
	p_lin.factor = 8.0f;
	CHECK(compute_rope_inv_freq(64u, 1000000.0f, p_lin, inv, mscale) == 0, "Linear succeeds");
	CHECK(std::fabs(mscale - 1.0f) < 1e-6f, "Linear mscale=1");
	for (uint32_t i = 0u; i < 32u; i++) {
		const float exp_f = static_cast<float>(std::pow(1000000.0, -2.0 * i / 64.0) / 8.0);
		CHECK(std::fabs(inv[i] - exp_f) < 1e-7f, "Linear inv_freq exact");
	}

	/* 4. Llama 3 wavelength bands */
	RopeScalingParams p_l3{};
	p_l3.type             = RopeScalingType::Llama3;
	p_l3.factor           = 8.0f;
	p_l3.orig_ctx         = 8192u;
	p_l3.low_freq_factor  = 1.0f;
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
	p_yarn.type           = RopeScalingType::Yarn;
	p_yarn.factor         = 32.0f;
	p_yarn.orig_ctx       = 4096u;
	p_yarn.beta_fast      = 32.0f;
	p_yarn.beta_slow      = 1.0f;
	p_yarn.mscale         = 1.0f;
	p_yarn.mscale_all_dim = 0.0f;
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0, "YaRN succeeds");

	MlaParams mp{};
	mp.qk_rope_head_dim    = 64u;
	mp.rope_yarn_factor    = 32.0f;
	mp.rope_yarn_orig_ctx  = 4096u;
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
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0, "YaRN attn_factor succeeds");
	CHECK(std::fabs(mscale - 1.25f) < 1e-6f, "YaRN explicit attention_factor wins");

	/* YaRN mscale_all_dim ratio */
	p_yarn.attention_factor = 0.0f;
	p_yarn.mscale           = 1.0f;
	p_yarn.mscale_all_dim   = 1.0f;
	CHECK(compute_rope_inv_freq(64u, 150000.0f, p_yarn, inv, mscale) == 0, "YaRN mscale_all_dim succeeds");
	CHECK(std::fabs(mscale - 1.0f) < 1e-6f, "YaRN mscale == mscale_all_dim -> 1.0");
}

void test_model_config_swa_helpers()
{
	ModelConfig cfg{};
	cfg.n_layers       = 4u;
	cfg.n_kv_heads     = 4u;
	cfg.head_dim       = 64u;
	cfg.sliding_window = 128u;
	cfg.layer_sliding_windows = {128u, 0u, 128u, 0u};
	cfg.rope_theta_local      = 10000.0f;

	CHECK(cfg.has_any_swa(), "hybrid has_any_swa");
	CHECK(cfg.has_any_full_kv(), "hybrid has_any_full_kv");
	CHECK(cfg.layer_sliding_window(0u) == 128u, "layer 0 SWA");
	CHECK(cfg.layer_sliding_window(1u) == 0u, "layer 1 full");
	CHECK(rope_uses_local_table(cfg, 0u), "SWA layer uses local RoPE table");
	CHECK(!rope_uses_local_table(cfg, 1u), "full layer uses global RoPE table");

	/* layer_state_bytes caps SWA layers at W */
	const size_t full_b = cfg.layer_state_bytes(1u, 1000u);
	const size_t swa_b  = cfg.layer_state_bytes(0u, 1000u);
	CHECK(full_b == 2u * 1000u * 4u * 64u * 2u, "full layer state bytes");
	CHECK(swa_b  == 2u * 128u * 4u * 64u * 2u, "SWA layer state bytes capped at W");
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
		for (int i = 0; i < 4; i++) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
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
		for (uint32_t x : arr) push_u32(kv_buf, x);
		n_kv++;
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims)
	{
		while ((data_buf.size() & 31u) != 0u) data_buf.push_back(0u);
		const uint64_t off = data_buf.size();
		push_str(ti_buf, name);
		push_u32(ti_buf, static_cast<uint32_t>(dims.size()));
		uint64_t ne = 1u;
		for (uint64_t d : dims) { push_u64(ti_buf, d); ne *= d; }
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
		while ((out.size() & 31u) != 0u) out.push_back(0u);
		out.insert(out.end(), data_buf.begin(), data_buf.end());
		FILE *f = std::fopen(path.c_str(), "wb");
		if (!f) return false;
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
		w.add_f32("mistral3.rope.scaling.factor", 8.0f);
		w.add_u32("mistral3.rope.scaling.original_context_length", 16384u);
		w.add_f32("mistral3.rope.scaling.yarn_log_multiplier", 0.1f);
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
		CHECK(cfg.rope_scaling.type == RopeScalingType::Yarn, "mistral3 YaRN scaling parsed");
		CHECK(std::fabs(cfg.rope_scaling.factor - 8.0f) < 1e-6f, "mistral3 YaRN factor");
		CHECK(cfg.rope_scaling.orig_ctx == 16384u, "mistral3 YaRN orig_ctx");
		CHECK(std::fabs(cfg.rope_scaling.mscale - 1.0f) < 1e-5f, "mistral3 yarn_log_mul -> mscale=1");
	}
	::unlink(p2.c_str());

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
		      cfg.layer_sliding_window(2u) == 4096u && cfg.layer_sliding_window(3u) == 0u,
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
		CHECK(cfg.layer_sliding_window(0u) == 4096u && cfg.layer_sliding_window(1u) == 4096u,
		      "mixtral pure SWA 4096");
		CHECK(!cfg.has_any_full_kv(), "mixtral pure SWA has no full KV");

		std::string canon, ekind;
		int32_t eidx = -1;
		uint32_t elayer = 0u;
		CHECK(hf_map_to_canonical("layers.1.block_sparse_moe.gate.weight", cfg, canon),
		      "map mixtral gate");
		CHECK(canon == "blk.1.ffn_gate_inp.weight", "mixtral gate canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.experts.5.w1.weight", cfg,
					  canon, &eidx, &ekind, &elayer), "map mixtral w1");
		CHECK(canon == "blk.0.ffn_gate_exps.weight" && eidx == 5 && ekind == "gate" && elayer == 0u,
		      "mixtral w1 canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.experts.5.w3.weight", cfg,
					  canon, &eidx, &ekind, &elayer), "map mixtral w3");
		CHECK(canon == "blk.0.ffn_up_exps.weight" && eidx == 5 && ekind == "up", "mixtral w3 canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.experts.5.w2.weight", cfg,
					  canon, &eidx, &ekind, &elayer), "map mixtral w2");
		CHECK(canon == "blk.0.ffn_down_exps.weight" && eidx == 5 && ekind == "down", "mixtral w2 canonical");
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.switch_mlp.gate_proj.weight", cfg, canon),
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
		CHECK(cfg.layer_sliding_window(0u) == 1024u && cfg.layer_sliding_window(2u) == 1024u &&
		      cfg.layer_sliding_window(3u) == 0u, "ministral3 layer_types SWA");
		CHECK(std::fabs(cfg.rope_theta_local - 10000.0f) < 1e-3f, "rope_local_base_freq parsed");
		CHECK(cfg.rope_scaling.type == RopeScalingType::Yarn && cfg.rope_scaling.orig_ctx == 16384u,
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
		CHECK(hf_parse_model_config_json(root, cfg, &err) == -ENOTSUP, "unknown rope_type -> -ENOTSUP");
	}
}

void test_model_fit_swa_accounting()
{
	/* Synthetic minimal ModelStore to exercise inspect_model_footprint_store */
	class EmptyStore : public ModelStore {
	public:
		bool   is_open() const override { return true; }
		size_t file_size() const override { return 0u; }
		size_t shard_count() const override { return 1u; }
		int parse_model_config(ModelConfig &, std::string *) const override { return -ENOTSUP; }
		int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
		const TensorView *find_tensor(const std::string &) const override { return nullptr; }
		void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &) const override {}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **, size_t *, std::string *) const override { return -ENOTSUP; }
	};
	EmptyStore store;

	/* 1. Pure SWA 32 layers, 128k context, W=4096 -> kv_bytes_per_token == 0, bounded rec_per_slot */
	ModelConfig pure{};
	pure.arch           = ArchKind::Mistral;
	pure.n_layers       = 32u;
	pure.n_heads        = 32u;
	pure.n_kv_heads     = 8u;
	pure.head_dim       = 128u;
	pure.max_seq_len    = 131072u;
	pure.sliding_window = 4096u;

	ModelFootprint fp_pure{};
	CHECK(inspect_model_footprint_store(store, pure, KvCacheType::F16, KvCacheType::F16, fp_pure) == 0,
	      "footprint pure SWA");
	CHECK(fp_pure.kv_bytes_per_token == 0u, "pure SWA has 0 unbounded kv_bytes_per_token");
	const uint64_t row_bytes = 8ull * (256ull + 256ull);
	const uint64_t exp_rblks = KvBlockPool::swa_ring_blocks_for(4096u, 131072u, 128u);
	CHECK(fp_pure.recurrent_state_per_slot == 32ull * exp_rblks * kKvBlockSize * row_bytes,
	      "pure SWA bounded ring bytes in recurrent_state_per_slot");

	/* 2. 6-layer 5:1 hybrid SWA -> kv_bytes_per_token charges only 1 full layer */
	ModelConfig hyb = pure;
	hyb.n_layers = 6u;
	hyb.layer_sliding_windows = {1024u, 1024u, 1024u, 1024u, 1024u, 0u};
	ModelFootprint fp_hyb{};
	CHECK(inspect_model_footprint_store(store, hyb, KvCacheType::F16, KvCacheType::F16, fp_hyb) == 0,
	      "footprint hybrid SWA");
	CHECK(fp_hyb.kv_bytes_per_token == row_bytes, "5:1 hybrid charges 1 full layer per token");
	const uint64_t exp_hyb_blks = KvBlockPool::swa_ring_blocks_for(1024u, 131072u, 128u);
	CHECK(fp_hyb.recurrent_state_per_slot == 5ull * exp_hyb_blks * kKvBlockSize * row_bytes,
	      "5:1 hybrid charges 5 SWA rings");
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

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_swa_rope\n");
	return 0;
}
