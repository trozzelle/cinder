/*
 * Cinder: tests/test_engine_moe_cache_metal.mm
 *
 * MetalBackend MoE expert slot cache (WS-4B PR 2a) tests, with ExpertSlice::cache_slots < n_local:
 *   1. Qwen35Moe (E=8, top_k=2) with S=1/2/4: multi-wave chunked prefill + decode parity vs the
 *      fully resident MetalBackend and CpuRefBackend, plus cache counters (misses, evictions, waves)
 *   2. GPT-OSS (clamped SwiGLU, interleaved gate_up + biases, and split gate/up biases, with
 *      moe_scale_input) S=2 parity vs the fully resident MetalBackend
 *   3. MoeColdTier::Cpu: misses evaluated on the host (cpu_cold_evals > 0, nothing streamed to the
 *      GPU) with parity vs the fully resident MetalBackend
 *   4. cache_vram_bytes scales with the slot count and stays below the fully resident footprint
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/kv_block_pool.h"
#include "harness/mini_gguf.h"
#include "core/model_config.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
using cinder::test_synth::MiniGgufWriter;
using cinder::test_synth::nvec;
using cinder::test_synth::rvec;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempFile {
	std::string path;
	explicit TempFile(std::string p) : path(std::move(p)) {}
	TempFile(const TempFile &) = delete;
	TempFile &operator=(const TempFile &) = delete;
	~TempFile()
	{
		if (!path.empty())
			(void)::unlink(path.c_str());
	}
};

std::string temp_path(const char *tag, uint32_t seed)
{
	return std::string("/tmp/cinder_moe_cache_metal_") + tag + "_" + std::to_string(seed) +
	       "_" + std::to_string(::getpid()) + ".gguf";
}

std::vector<std::string> make_vocab(uint32_t V)
{
	std::vector<std::string> v(V);
	for (uint32_t i = 0u; i < V; i++)
		v[i] = "t" + std::to_string(i);
	return v;
}

constexpr uint32_t kQwenD = 32u;
constexpr uint32_t kQwenFfExp = 16u;
constexpr uint32_t kQwenLayers = 2u;
constexpr uint32_t kQwenExperts = 8u;

/* Tiny qwen35moe GGUF: layer 0 Gated DeltaNet, layer 1 full attention, routed + shared MoE FFN. */
bool write_qwen35moe(const std::string &path, uint32_t seed)
{
	std::mt19937 rng(seed);
	constexpr uint32_t V = 48u, D = kQwenD, NH = 2u, NKV = 1u, HD = 16u;
	constexpr uint32_t NE = kQwenExperts, TOPK = 2u, DFF_E = kQwenFfExp, DFF_S = 16u;

	MiniGgufWriter w;
	w.add_str("general.architecture", "qwen35moe");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("qwen35moe.vocab_size", V);
	w.add_u32("qwen35moe.context_length", 128u);
	w.add_u32("qwen35moe.embedding_length", D);
	w.add_u32("qwen35moe.block_count", kQwenLayers);
	w.add_u32("qwen35moe.attention.head_count", NH);
	w.add_u32("qwen35moe.attention.head_count_kv", NKV);
	w.add_u32("qwen35moe.attention.key_length", HD);
	w.add_u32("qwen35moe.attention.value_length", HD);
	w.add_u32("qwen35moe.full_attention_interval", 2u);
	w.add_u32("qwen35moe.ssm.conv_kernel", 4u);
	w.add_u32("qwen35moe.ssm.state_size", 8u);
	w.add_u32("qwen35moe.ssm.group_count", 2u);
	w.add_u32("qwen35moe.ssm.time_step_rank", 2u);
	w.add_u32("qwen35moe.ssm.inner_size", 16u);
	w.add_u32("qwen35moe.expert_count", NE);
	w.add_u32("qwen35moe.expert_used_count", TOPK);
	w.add_u32("qwen35moe.expert_feed_forward_length", DFF_E);
	w.add_u32("qwen35moe.expert_shared_feed_forward_length", DFF_S);
	w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35moe.rope.freq_base", 10000.0f);
	w.add_u32("qwen35moe.rope.dimension_count", HD);
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	w.add_f32_tensor("token_embd.weight", {D, V}, rvec(rng, V * D, 0.3f));
	w.add_f32_tensor("output_norm.weight", {D}, nvec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, rvec(rng, V * D, 0.3f));

	const float s = 0.10f;
	const float se = 0.25f; /* routed experts contribute visibly to the logits */
	for (uint32_t l = 0u; l < kQwenLayers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, nvec(rng, D));
		w.add_f32_tensor(p + "post_attention_norm.weight", {D}, nvec(rng, D));
		if (l == 0u) {
			const uint32_t qkv = 48u, ssm_in = 16u, nv = 2u;
			w.add_f32_tensor(p + "attn_qkv.weight", {D, qkv}, rvec(rng, D * qkv, s));
			w.add_f32_tensor(p + "attn_gate.weight", {D, ssm_in},
			                 rvec(rng, D * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, nv}, rvec(rng, D * nv, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, nv}, rvec(rng, D * nv, s));
			w.add_f32_tensor(p + "ssm_conv1d.weight", {4u, qkv},
			                 rvec(rng, 4u * qkv, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {nv}, rvec(rng, nv, 0.1f));
			w.add_f32_tensor(p + "ssm_a", {nv}, {-0.5f, -0.4f});
			w.add_f32_tensor(p + "ssm_norm.weight", {8u}, nvec(rng, 8u));
			w.add_f32_tensor(p + "ssm_out.weight", {ssm_in, D},
			                 rvec(rng, ssm_in * D, s));
		} else {
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, nvec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, nvec(rng, HD));
			w.add_f32_tensor(p + "attn_q.weight", {D, 2u * NH * HD},
			                 rvec(rng, D * 2u * NH * HD, s));
			w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD},
			                 rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD},
			                 rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D},
			                 rvec(rng, NH * HD * D, s));
		}
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rvec(rng, D * NE, 0.6f));
		w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE},
		                 rvec(rng, D * DFF_E * NE, se));
		w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE},
		                 rvec(rng, D * DFF_E * NE, se));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE},
		                 rvec(rng, DFF_E * D * NE, se));
		w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rvec(rng, D, 0.2f));
		w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
		w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
		w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rvec(rng, DFF_S * D, s));
	}
	return w.write(path);
}

/* Tiny gpt-oss GGUF: sinks, clamped SwiGLU, router bias, expert biases; fused-interleaved or split gate/up. */
bool write_gptoss(const std::string &path, uint32_t seed, bool fused_interleaved)
{
	std::mt19937 rng(seed);
	constexpr uint32_t D = 64u, FF = 32u, NH = 4u, NKV = 2u, HD = 64u, NE = 4u, TOPK = 2u,
			   V = 32u, L = 2u;
	constexpr float kLimit = 7.0f;

	MiniGgufWriter w;
	w.add_str("general.architecture", "gpt-oss");
	w.add_u32("gpt-oss.context_length", 128u);
	w.add_u32("gpt-oss.embedding_length", D);
	w.add_u32("gpt-oss.block_count", L);
	w.add_u32("gpt-oss.feed_forward_length", FF);
	w.add_u32("gpt-oss.expert_count", NE);
	w.add_u32("gpt-oss.expert_used_count", TOPK);
	w.add_u32("gpt-oss.attention.head_count", NH);
	w.add_u32("gpt-oss.attention.head_count_kv", NKV);
	w.add_u32("gpt-oss.attention.key_length", HD);
	w.add_u32("gpt-oss.attention.sliding_window", 8u);
	w.add_f32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("gpt-oss.rope.freq_base", 150000.0f);
	w.add_f32("gpt-oss.swiglu_limit", kLimit);
	w.add_str("gpt-oss.rope.scaling.type", "yarn");
	w.add_f32("gpt-oss.rope.scaling.factor", 4.0f);
	w.add_u32("gpt-oss.rope.scaling.original_context_length", 32u);
	w.add_str("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks = make_vocab(V);
	toks[1] = "<|endoftext|>";
	toks[2] = "<|return|>";
	toks[3] = "<|end|>";
	w.add_str_arr("tokenizer.ggml.tokens", toks);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	w.add_f32_tensor("token_embd.weight", {D, V}, rvec(rng, V * D, 0.2f));
	w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	std::vector<float> head = rvec(rng, V * D, 0.2f);
	for (uint32_t eid : {1u, 2u})
		std::fill(head.begin() + static_cast<size_t>(eid) * D,
		          head.begin() + static_cast<size_t>(eid + 1u) * D, 0.0f);
	w.add_f32_tensor("output.weight", {D, V}, head);

	const uint32_t qdim = NH * HD, kvdim = NKV * HD;
	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {D, qdim}, rvec(rng, D * qdim, 0.12f));
		w.add_f32_tensor(p + "attn_k.weight", {D, kvdim}, rvec(rng, D * kvdim, 0.12f));
		w.add_f32_tensor(p + "attn_v.weight", {D, kvdim}, rvec(rng, D * kvdim, 0.12f));
		w.add_f32_tensor(p + "attn_output.weight", {qdim, D}, rvec(rng, qdim * D, 0.12f));
		w.add_f32_tensor(p + "attn_q.bias", {qdim}, rvec(rng, qdim, 0.05f));
		w.add_f32_tensor(p + "attn_k.bias", {kvdim}, rvec(rng, kvdim, 0.05f));
		w.add_f32_tensor(p + "attn_v.bias", {kvdim}, rvec(rng, kvdim, 0.05f));
		w.add_f32_tensor(p + "attn_output.bias", {D}, rvec(rng, D, 0.05f));
		std::vector<float> sinks(NH);
		for (uint32_t h = 0u; h < NH; h++)
			sinks[h] = -0.4f + 1.1f * static_cast<float>(h) +
			           0.35f * static_cast<float>(l);
		w.add_f32_tensor(p + "attn_sinks.weight", {NH}, sinks);
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rvec(rng, NE * D, 0.5f));
		w.add_f32_tensor(p + "ffn_gate_inp.bias", {NE}, rvec(rng, NE, 0.35f));

		const std::vector<float> gate_w = rvec(rng, NE * FF * D, 0.25f);
		const std::vector<float> up_w = rvec(rng, NE * FF * D, 0.25f);
		const std::vector<float> gate_b = rvec(rng, NE * FF, 0.30f);
		const std::vector<float> up_b = rvec(rng, NE * FF, 0.30f);
		if (fused_interleaved) {
			std::vector<float> gu_w(static_cast<size_t>(NE) * 2u * FF * D);
			std::vector<float> gu_b(static_cast<size_t>(NE) * 2u * FF);
			for (uint32_t e = 0u; e < NE; e++) {
				for (uint32_t j = 0u; j < FF; j++) {
					const size_t src = (static_cast<size_t>(e) * FF + j) * D;
					const size_t dst =
						(static_cast<size_t>(e) * 2u * FF + 2u * j) * D;
					std::copy(gate_w.begin() + src, gate_w.begin() + src + D,
					          gu_w.begin() + dst);
					std::copy(up_w.begin() + src, up_w.begin() + src + D,
					          gu_w.begin() + dst + D);
					gu_b[static_cast<size_t>(e) * 2u * FF + 2u * j] =
						gate_b[static_cast<size_t>(e) * FF + j];
					gu_b[static_cast<size_t>(e) * 2u * FF + 2u * j + 1u] =
						up_b[static_cast<size_t>(e) * FF + j];
				}
			}
			w.add_f32_tensor(p + "ffn_gate_up_exps.weight", {D, 2u * FF, NE}, gu_w);
			w.add_f32_tensor(p + "ffn_gate_up_exps.bias", {2u * FF, NE}, gu_b);
		} else {
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, FF, NE}, gate_w);
			w.add_f32_tensor(p + "ffn_up_exps.weight", {D, FF, NE}, up_w);
			w.add_f32_tensor(p + "ffn_gate_exps.bias", {FF, NE}, gate_b);
			w.add_f32_tensor(p + "ffn_up_exps.bias", {FF, NE}, up_b);
		}
		w.add_f32_tensor(p + "ffn_down_exps.weight", {FF, D, NE},
		                 rvec(rng, NE * D * FF, 0.25f));
		w.add_f32_tensor(p + "ffn_down_exps.bias", {D, NE}, rvec(rng, NE * D, 0.20f));
	}
	return w.write(path);
}

struct OpenedModel {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
};

bool open_model(const std::string &path, OpenedModel &out)
{
	std::string err;
	if (open_model_store(path, out.store, &err) != 0) {
		std::fprintf(stderr, "open_model_store(%s): %s\n", path.c_str(), err.c_str());
		return false;
	}
	if (out.store->parse_model_config(out.cfg, &err) != 0) {
		std::fprintf(stderr, "parse_model_config(%s): %s\n", path.c_str(), err.c_str());
		return false;
	}
	return true;
}

struct Scenario {
	uint32_t prefill_chunk = 12u;
	uint32_t seq_len = 24u;
	uint32_t n_decode = 6u;
};

struct RunResult {
	std::vector<float> logits; /* last prefill row, then one row per decode step */
	MoeCacheStats stats{};
};

bool run_scenario(ComputeBackend &be, const OpenedModel &m, const ExpertSlice &slice,
                  const Scenario &sc, RunResult &out)
{
	out = RunResult{};
	const ModelConfig &cfg = m.cfg;
	if (be.load_model(*m.store, cfg, 0u, cfg.n_layers, true, true, slice) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = 128u;
	kv.max_slots = 1u;
	kv.kv_type_k = KvCacheType::F16;
	kv.kv_type_v = KvCacheType::F16;
	kv.prefill_chunk = sc.prefill_chunk;
	if (be.alloc_state_paged(kv) != 0)
		return false;

	const uint32_t V = cfg.vocab_size;
	std::vector<float> row(V);
	std::vector<int32_t> toks(sc.seq_len);
	for (uint32_t i = 0u; i < sc.seq_len; i++)
		toks[i] = static_cast<int32_t>((i * 11u + 3u) % V);
	uint32_t pos = 0u, last_n = 1u;
	while (pos < sc.seq_len) {
		const uint32_t n = std::min(sc.prefill_chunk, sc.seq_len - pos);
		for (uint32_t t = 0u; t < n; t++) {
			BatchItem b{0u, pos + t};
			if (be.reserve_batch_kv_blocks(&b, 1u) != 0)
				return false;
		}
		if (be.embed_tokens(toks.data() + pos, n) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, n) != 0)
			return false;
		pos += n;
		last_n = n;
	}
	if (be.final_norm_and_lm_head(last_n, true, row.data()) != 0)
		return false;
	out.logits.insert(out.logits.end(), row.begin(), row.end());

	for (uint32_t step = 0u; step < sc.n_decode; step++) {
		const int32_t tok = static_cast<int32_t>((step * 7u + 13u) % V);
		BatchItem b{0u, sc.seq_len + step};
		if (be.reserve_batch_kv_blocks(&b, 1u) != 0 || be.embed_tokens(&tok, 1u) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, sc.seq_len + step, 1u) != 0 ||
		    be.final_norm_and_lm_head(1u, true, row.data()) != 0)
			return false;
		out.logits.insert(out.logits.end(), row.begin(), row.end());
	}
	if (be.sync() != 0)
		return false;
	const auto *mc = be.moe_cache_capability();
	out.stats = mc ? mc->moe_cache_stats() : MoeCacheStats{};
	return true;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return INFINITY;
		m = std::max(m, std::fabs(a[i] - b[i]));
	}
	return m;
}

ExpertSlice make_slice(uint32_t slots, MoeColdTier tier = MoeColdTier::GpuStream)
{
	ExpertSlice s{};
	s.cache_slots = slots;
	s.cold_tier = tier;
	return s;
}

/* Test 1: Qwen35Moe S=1/2/4 multi-wave prefill + decode vs resident Metal and CpuRefBackend. */
void test_qwen35moe_cache_parity()
{
	TempFile f(temp_path("qwen", 11u));
	CHECK(write_qwen35moe(f.path, 11u), "write qwen35moe GGUF");
	OpenedModel m;
	CHECK(open_model(f.path, m), "open qwen35moe");
	CHECK(m.cfg.arch == ArchKind::Qwen35Moe && m.cfg.n_experts == kQwenExperts &&
	              m.cfg.n_experts_used == 2u,
	      "parsed Qwen35Moe E=8 top_k=2");

	const Scenario sc{};
	RunResult resident, ref;
	{
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend resident");
		CHECK(run_scenario(*be, m, ExpertSlice{}, sc, resident), "resident Metal run");
		CHECK(!resident.stats.enabled, "resident Metal reports no expert cache");
	}
	{
		auto cpu = create_cpu_backend();
		CHECK(cpu != nullptr, "create_cpu_backend");
		CHECK(run_scenario(*cpu, m, ExpertSlice{}, sc, ref), "CpuRef run");
	}
	const float base = max_abs_diff(ref.logits, resident.logits);
	CHECK(base < 1e-4f, "resident Metal vs CpuRef: " + std::to_string(base));

	for (uint32_t slots : {1u, 2u, 4u}) {
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend cached");
		RunResult got;
		CHECK(run_scenario(*be, m, make_slice(slots), sc, got),
		      "cached Metal run S=" + std::to_string(slots));

		const float d_res = max_abs_diff(resident.logits, got.logits);
		const float d_ref = max_abs_diff(ref.logits, got.logits);
		const MoeCacheStats &st = got.stats;
		std::printf(
			"  S=%u: vs-resident=%.3e vs-cpu=%.3e hits=%llu misses=%llu evictions=%llu "
			"waves=%llu stream_bytes=%llu vram=%llu\n",
			slots, d_res, d_ref, static_cast<unsigned long long>(st.hits),
			static_cast<unsigned long long>(st.misses),
			static_cast<unsigned long long>(st.evictions),
			static_cast<unsigned long long>(st.waves_total),
			static_cast<unsigned long long>(st.stream_bytes),
			static_cast<unsigned long long>(st.cache_vram_bytes));
		CHECK(d_res < 1e-4f, "cached vs resident Metal S=" + std::to_string(slots) + ": " +
		                             std::to_string(d_res));
		CHECK(d_ref < 1e-4f, "cached Metal vs CpuRef S=" + std::to_string(slots) + ": " +
		                             std::to_string(d_ref));
		CHECK(st.enabled && st.slots_per_layer == slots &&
		              st.n_cached_layers == kQwenLayers,
		      "cache stats describe the configured cache");
		CHECK(st.misses > 0u && st.evictions > 0u && st.waves_total >= 2u &&
		              st.stream_bytes > 0u,
		      "cache counters show streaming and eviction");
		if (slots >= 2u)
			CHECK(st.hits > 0u, "resident slots are reused across calls");
	}
	std::printf("[PASS] test_qwen35moe_cache_parity\n");
}

/* Test 2: GPT-OSS biases + clamped SwiGLU (+ moe_scale_input) at S=2 vs resident Metal. */
void test_gptoss_cache_parity()
{
	struct Variant {
		const char *label;
		bool fused;
		bool scale_input;
	};
	const Variant variants[] = {
		{"fused-interleaved + gate_up/down bias + moe_scale_input", true, true},
		{"split gate/up + gate/up/down bias", false, false},
	};
	uint32_t seed = 4100u;
	for (const Variant &v : variants) {
		TempFile f(temp_path("gptoss", seed));
		CHECK(write_gptoss(f.path, seed, v.fused), "write gpt-oss GGUF");
		OpenedModel m;
		CHECK(open_model(f.path, m), "open gpt-oss");
		CHECK(m.cfg.arch == ArchKind::GptOss &&
		              m.cfg.ffn_act == FfnActivation::GptOssSwiGlu,
		      "parsed GptOss config");
		m.cfg.moe_scale_input = v.scale_input;
		seed++;

		const Scenario sc{};
		RunResult resident, got;
		{
			auto be = create_metal_backend(nullptr);
			CHECK(be != nullptr, "create_metal_backend resident");
			CHECK(run_scenario(*be, m, ExpertSlice{}, sc, resident),
			      std::string("resident Metal run: ") + v.label);
		}
		{
			auto be = create_metal_backend(nullptr);
			CHECK(be != nullptr, "create_metal_backend cached");
			CHECK(run_scenario(*be, m, make_slice(2u), sc, got),
			      std::string("cached Metal run: ") + v.label);
		}
		const float d = max_abs_diff(resident.logits, got.logits);
		std::printf("  %s: max_abs_diff=%.3e misses=%llu hits=%llu\n", v.label, d,
		            static_cast<unsigned long long>(got.stats.misses),
		            static_cast<unsigned long long>(got.stats.hits));
		CHECK(d < 1e-4f, std::string("gpt-oss cached vs resident: ") + v.label + ": " +
		                         std::to_string(d));
		CHECK(got.stats.enabled && got.stats.misses > 0u && got.stats.hits > 0u,
		      "gpt-oss cache served hits and misses");
	}
	std::printf("[PASS] test_gptoss_cache_parity\n");
}

/* Test 3: cold tier Cpu evaluates misses on the host instead of streaming them to the GPU. */
void test_cpu_cold_tier()
{
	TempFile f(temp_path("qwen_cpu", 11u));
	CHECK(write_qwen35moe(f.path, 11u), "write qwen35moe GGUF");
	OpenedModel m;
	CHECK(open_model(f.path, m), "open qwen35moe");

	const Scenario sc{};
	RunResult resident, got;
	{
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend resident");
		CHECK(run_scenario(*be, m, ExpertSlice{}, sc, resident), "resident Metal run");
	}
	{
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend cpu-cold");
		CHECK(run_scenario(*be, m, make_slice(2u, MoeColdTier::Cpu), sc, got),
		      "Cpu cold tier run");
	}
	const float d = max_abs_diff(resident.logits, got.logits);
	std::printf("  Cpu cold tier: max_abs_diff=%.3e cpu_cold_evals=%llu stream_bytes=%llu\n", d,
	            static_cast<unsigned long long>(got.stats.cpu_cold_evals),
	            static_cast<unsigned long long>(got.stats.stream_bytes));
	CHECK(got.stats.enabled && got.stats.cold_tier == MoeColdTier::Cpu, "Cpu tier is reported");
	CHECK(got.stats.cpu_cold_evals > 0u, "cold experts ran on the CPU");
	CHECK(got.stats.stream_bytes == 0u, "nothing streamed to the GPU with the Cpu cold tier");
	CHECK(d < 1e-4f, "Cpu cold tier vs resident Metal: " + std::to_string(d));
	std::printf("[PASS] test_cpu_cold_tier\n");
}

/* Test 4: cache_vram_bytes tracks the slot count and stays below the fully resident experts. */
void test_cache_vram_scaling()
{
	TempFile f(temp_path("qwen_vram", 11u));
	CHECK(write_qwen35moe(f.path, 11u), "write qwen35moe GGUF");
	OpenedModel m;
	CHECK(open_model(f.path, m), "open qwen35moe");

	auto vram_for = [&](uint32_t slots, uint64_t &bytes) {
		auto be = create_metal_backend(nullptr);
		if (!be || be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true,
		                          make_slice(slots)) != 0)
			return false;
		const auto *mc = be->moe_cache_capability();
		bytes = mc ? mc->moe_cache_stats().cache_vram_bytes : 0u;
		return true;
	};
	uint64_t b2 = 0u, b4 = 0u;
	CHECK(vram_for(2u, b2) && vram_for(4u, b4), "load cached models");

	/* gate + up + down F32 slices of one expert, per layer */
	const uint64_t per_expert = 3ull * kQwenD * kQwenFfExp * sizeof(float);
	const uint64_t full = static_cast<uint64_t>(kQwenLayers) * kQwenExperts * per_expert;
	std::printf("  cache_vram_bytes: S=2 -> %llu, S=4 -> %llu, fully resident -> %llu\n",
	            static_cast<unsigned long long>(b2), static_cast<unsigned long long>(b4),
	            static_cast<unsigned long long>(full));
	CHECK(b2 == 2ull * kQwenLayers * per_expert, "S=2 footprint is two slots per layer");
	CHECK(b4 == 4ull * kQwenLayers * per_expert, "S=4 footprint is four slots per layer");
	CHECK(b2 < b4 && b4 < full, "cache footprint stays strictly below fully resident experts");
	std::printf("[PASS] test_cache_vram_scaling\n");
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_qwen35moe_cache_parity();
		test_gptoss_cache_parity();
		test_cpu_cold_tier();
		test_cache_vram_scaling();
	}
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_moe_cache_metal\n");
	return 0;
}
