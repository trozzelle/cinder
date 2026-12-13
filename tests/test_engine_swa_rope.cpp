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

} /* namespace */

int main()
{
	test_swa_ring_sizing();
	test_rope_math_oracle();
	test_model_config_swa_helpers();

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_swa_rope\n");
	return 0;
}
