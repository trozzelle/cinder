/*
 * Cinder: tests/test_engine_ring2_metal.cpp
 *
 * Metal Ring 2 layer-glue fusion parity & telemetry tests:
 *   - add_rmsnorm (intra-layer attn_res + pre_ffn_norm, cross-layer ffn_res + pre_attn_norm,
 *     and final-layer ffn_res + output_norm in run_decode_step_batched)
 *   - qk_norm_rope & qk_norm_rope_batched (split_q_gate, Q/K RMSNorm, NeoX & interleaved RoPE,
 *     partial rotary_dim, head_dim up to 256, optional Q/K norm disabled)
 *   - shexp_gate_add_res (non-deferred MoE shared expert + residual add)
 *   - Tight-tolerance logits & hidden-state parity vs CpuRefBackend across:
 *       * Dense Qwen3 (Q/K norm + NeoX RoPE)
 *       * Dense Llama (no Q/K norm + interleaved RoPE, hd=16 and hd=256)
 *       * Qwen3.5 Hybrid (Gated DeltaNet + gated full-attention + partial RoPE)
 *       * Qwen3.5-MoE (routed experts + gated shared expert)
 *     across prefill, chunked prefill, B=1 decode, B=4 batched decode, ScopePlan capture & steering,
 *     and DualGpuEngine SingleMetal vs SingleCpu (--profile-ops).
 */
#include "backend.h"
#include "json.h"
#include "perf_profiler.h"
#include "scheduler.h"
#include "scope_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;

namespace {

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
	explicit TempFile(const std::string &tag)
	{
		std::string tmpl = "/tmp/cinder_ring2_metal_" + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		int fd = ::mkstemp(buf.data());
		if (fd < 0)
			std::abort();
		::close(fd);
		path.assign(buf.data());
	}
	~TempFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
	TempFile(const TempFile &) = delete;
	TempFile &operator=(const TempFile &) = delete;
};

class MiniGgufWriter {
public:
	void add_str(const std::string &k, const std::string &v)
	{
		KV kv;
		kv.key = k;
		kv.type = 8u;
		kv.sval = v;
		kvs_.push_back(std::move(kv));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		KV kv;
		kv.key = k;
		kv.type = 4u;
		kv.u32 = v;
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		KV kv;
		kv.key = k;
		kv.type = 6u;
		kv.f32 = v;
		kvs_.push_back(std::move(kv));
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		KV kv;
		kv.key = k;
		kv.type = 9u;
		kv.arr_elem_type = 8u;
		kv.sarr = v;
		kvs_.push_back(std::move(kv));
	}

	void add_f32_tensor(const std::string &name,
			    const std::vector<uint64_t> &dims,
			    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.type = 0u;
		t.raw.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(t.raw.data(), vals.data(), t.raw.size());
		tensors_.push_back(std::move(t));
	}

	bool write(const std::string &path) const
	{
		std::FILE *f = std::fopen(path.c_str(), "wb");
		if (!f)
			return false;
		auto w_u32 = [&](uint32_t v) { std::fwrite(&v, sizeof(v), 1, f); };
		auto w_u64 = [&](uint64_t v) { std::fwrite(&v, sizeof(v), 1, f); };
		auto w_f32 = [&](float v) { std::fwrite(&v, sizeof(v), 1, f); };
		auto w_str = [&](const std::string &s) {
			w_u64(static_cast<uint64_t>(s.size()));
			if (!s.empty())
				std::fwrite(s.data(), 1, s.size(), f);
		};

		w_u32(0x46554747u);
		w_u32(3u);
		w_u64(static_cast<uint64_t>(tensors_.size()));
		w_u64(static_cast<uint64_t>(kvs_.size()));

		for (const auto &kv : kvs_) {
			w_str(kv.key);
			w_u32(kv.type);
			if (kv.type == 8u) {
				w_str(kv.sval);
			} else if (kv.type == 4u) {
				w_u32(kv.u32);
			} else if (kv.type == 6u) {
				w_f32(kv.f32);
			} else if (kv.type == 9u) {
				w_u32(kv.arr_elem_type);
				w_u64(static_cast<uint64_t>(kv.sarr.size()));
				for (const auto &s : kv.sarr)
					w_str(s);
			}
		}

		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			w_str(t.name);
			w_u32(static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				w_u64(d);
			w_u32(t.type);
			w_u64(off);
			off = (off + t.raw.size() + 31ull) & ~31ull;
		}

		const long pos = std::ftell(f);
		const size_t pad = (32u - (static_cast<size_t>(pos) % 32u)) % 32u;
		for (size_t i = 0u; i < pad; i++)
			std::fputc(0, f);

		for (const auto &t : tensors_) {
			if (!t.raw.empty())
				std::fwrite(t.raw.data(), 1, t.raw.size(), f);
			const size_t tpad = (32u - (t.raw.size() % 32u)) % 32u;
			for (size_t i = 0u; i < tpad; i++)
				std::fputc(0, f);
		}
		std::fclose(f);
		return true;
	}

private:
	struct KV {
		std::string              key;
		uint32_t                 type = 0u;
		uint32_t                 u32 = 0u;
		float                    f32 = 0.0f;
		std::string              sval;
		uint32_t                 arr_elem_type = 0u;
		std::vector<std::string> sarr;
	};
	struct Tensor {
		std::string           name;
		std::vector<uint64_t> dims;
		uint32_t              type = 0u;
		std::vector<uint8_t>  raw;
	};
	std::vector<KV>     kvs_;
	std::vector<Tensor> tensors_;
};

std::vector<std::string> make_vocab(uint32_t V)
{
	std::vector<std::string> v(V);
	for (uint32_t i = 0u; i < V; i++)
		v[i] = "t" + std::to_string(i);
	return v;
}

std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float amp)
{
	std::uniform_real_distribution<float> dist(-amp, amp);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.85f, 1.15f);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

enum class SynthArch {
	DenseQwen3,
	DenseLlama,
	DenseLlamaHd256,
	HybridQwen35,
	MoeQwen35,
};

bool write_synth_model(const std::string &path,
		       SynthArch arch,
		       uint32_t V,
		       uint32_t seed)
{
	const bool     hd256 = (arch == SynthArch::DenseLlamaHd256);
	const uint32_t L     = hd256 ? 2u : 4u;
	const uint32_t HD    = hd256 ? 256u : 16u;
	const uint32_t NH    = hd256 ? 2u : 4u;
	const uint32_t NKV   = hd256 ? 1u : 2u;
	const uint32_t D     = hd256 ? 512u : 64u;
	const uint32_t FF    = hd256 ? 256u : 128u;
	std::mt19937 rng(seed);
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	const bool is_llama = (arch == SynthArch::DenseLlama || arch == SynthArch::DenseLlamaHd256);
	const bool is_hybrid = (arch == SynthArch::HybridQwen35 || arch == SynthArch::MoeQwen35);
	const std::string a = is_llama ? "llama"
			      : (arch == SynthArch::DenseQwen3) ? "qwen3"
			      : (arch == SynthArch::HybridQwen35) ? "qwen35" : "qwen35moe";

	MiniGgufWriter w;
	w.add_str("general.architecture", a);
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
	w.add_u32(a + ".block_count", L);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".attention.head_count", NH);
	w.add_u32(a + ".attention.head_count_kv", NKV);
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".rope.dimension_count", is_hybrid ? (HD / 2u) : HD);
	w.add_u32(a + ".context_length", 128u);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(a + ".rope.freq_base", 10000.0f);

	const uint32_t conv_k = 4u, ssm_kh = 2u, ssm_vh = 2u, ssm_kd = HD, ssm_vd = HD;
	const uint32_t ssm_in = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv = 2u * ssm_kh * ssm_kd + ssm_in;
	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;

	if (arch == SynthArch::MoeQwen35) {
		w.add_u32(a + ".expert_count", NE);
		w.add_u32(a + ".expert_used_count", TOPK);
		w.add_u32(a + ".expert_feed_forward_length", DFF_E);
		w.add_u32(a + ".expert_shared_feed_forward_length", DFF_S);
	} else {
		w.add_u32(a + ".feed_forward_length", FF);
	}
	if (is_hybrid) {
		w.add_u32(a + ".full_attention_interval", 2u);
		w.add_u32(a + ".ssm.conv_kernel", conv_k);
		w.add_u32(a + ".ssm.state_size", ssm_kd);
		w.add_u32(a + ".ssm.group_count", ssm_kh);
		w.add_u32(a + ".ssm.time_step_rank", ssm_vh);
		w.add_u32(a + ".ssm.inner_size", ssm_in);
	}

	w.add_f32_tensor("token_embd.weight", {D, V}, rand_vec(rng, static_cast<size_t>(V) * D, 0.25f));
	w.add_f32_tensor("output_norm.weight", {D}, norm_vec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, rand_vec(rng, static_cast<size_t>(V) * D, s * 2.0f));

	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, norm_vec(rng, D));
		w.add_f32_tensor(p + (is_hybrid ? "post_attention_norm.weight" : "ffn_norm.weight"),
				 {D}, norm_vec(rng, D));
		const bool is_lin = is_hybrid && ((l % 2u) == 0u);
		if (is_lin) {
			w.add_f32_tensor(p + "attn_qkv.weight", {D, ssm_qkv}, rand_vec(rng, D * ssm_qkv, s));
			w.add_f32_tensor(p + "attn_gate.weight", {D, ssm_in}, rand_vec(rng, D * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, ssm_vh}, rand_vec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, ssm_vh}, rand_vec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {ssm_vh}, rand_vec(rng, ssm_vh, 0.2f));
			w.add_f32_tensor(p + "ssm_a", {ssm_vh}, std::vector<float>(ssm_vh, -0.45f));
			w.add_f32_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, rand_vec(rng, conv_k * ssm_qkv, 0.25f));
			w.add_f32_tensor(p + "ssm_norm.weight", {ssm_vd}, norm_vec(rng, ssm_vd));
			w.add_f32_tensor(p + "ssm_out.weight", {ssm_in, D}, rand_vec(rng, ssm_in * D, s * 2.0f));
		} else {
			if (!is_llama) {
				w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, norm_vec(rng, HD));
				w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, norm_vec(rng, HD));
			}
			const uint32_t q_out = is_hybrid ? (2u * NH * HD) : (NH * HD);
			w.add_f32_tensor(p + "attn_q.weight", {D, q_out}, rand_vec(rng, D * q_out, s));
			w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rand_vec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rand_vec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rand_vec(rng, NH * HD * D, s * 2.0f));
		}
		if (arch == SynthArch::MoeQwen35) {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rand_vec(rng, D * NE, 0.25f));
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rand_vec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rand_vec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rand_vec(rng, DFF_E * D * NE, s * 2.0f));
			w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rand_vec(rng, D, 0.2f));
			w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rand_vec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rand_vec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rand_vec(rng, DFF_S * D, s * 2.0f));
		} else {
			w.add_f32_tensor(p + "ffn_gate.weight", {D, FF}, rand_vec(rng, D * FF, s));
			w.add_f32_tensor(p + "ffn_up.weight", {D, FF}, rand_vec(rng, D * FF, s));
			w.add_f32_tensor(p + "ffn_down.weight", {FF, D}, rand_vec(rng, FF * D, s * 2.0f));
		}
	}
	return w.write(path);
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

void test_direct_backend_parity(SynthArch arch, const std::string &label, uint32_t seed)
{
	const uint32_t V = 64u;
	TempFile tf("direct_" + label);
	CHECK(write_synth_model(tf.path, arch, V, seed), label + ": write_synth_model failed");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      label + ": open_model_store: " + err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, label + ": backend creation failed");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, label + ": cpu load");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, label + ": mtl load");
	CHECK(cpu->alloc_state_slots(64u, 4u) == 0, label + ": cpu alloc");
	CHECK(mtl->alloc_state_slots(64u, 4u) == 0, label + ": mtl alloc");

	/* 1. Multi-token prefill + extract_last_hidden + full logits parity (slot 0) */
	const std::vector<int32_t> prompt = {2, 5, 9, 13, 17, 21, 25};
	const uint32_t P = static_cast<uint32_t>(prompt.size());
	CHECK(cpu->embed_tokens(prompt.data(), P) == 0, label + ": cpu embed");
	CHECK(mtl->embed_tokens(prompt.data(), P) == 0, label + ": mtl embed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, P) == 0, label + ": cpu prefill");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, P) == 0, label + ": mtl prefill");

	std::vector<float> cpu_h(static_cast<size_t>(P) * cfg.d_model);
	std::vector<float> mtl_h(static_cast<size_t>(P) * cfg.d_model);
	CHECK(cpu->extract_last_hidden(P, cpu_h.data()) == 0, label + ": cpu hidden");
	CHECK(mtl->extract_last_hidden(P, mtl_h.data()) == 0, label + ": mtl hidden");
	const float h_diff = max_abs_diff(cpu_h, mtl_h);
	CHECK(h_diff < 5e-4f, label + ": prefill hidden diff=" + std::to_string(h_diff));

	std::vector<float> cpu_l(static_cast<size_t>(P) * V);
	std::vector<float> mtl_l(static_cast<size_t>(P) * V);
	CHECK(cpu->final_norm_and_lm_head(P, false, cpu_l.data()) == 0, label + ": cpu prefill logits");
	CHECK(mtl->final_norm_and_lm_head(P, false, mtl_l.data()) == 0, label + ": mtl prefill logits");
	const float p_diff = max_abs_diff(cpu_l, mtl_l);
	CHECK(p_diff < 5e-4f, label + ": prefill logits diff=" + std::to_string(p_diff));

	/* 2. B=1 decode via run_decode_step_batched (exercises final-layer -> output_norm add_rmsnorm & shexp_gate_add_res) */
	for (uint32_t s = 0u; s < 4u; s++) {
		const int32_t tok = static_cast<int32_t>(30u + s);
		const BatchItem bi{0u, P + s};
		std::vector<float> cl(V), ml(V);
		CHECK(cpu->embed_tokens(&tok, 1u) == 0, label + ": cpu b1 embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, P + s, 1u) == 0, label + ": cpu b1 layers");
		CHECK(cpu->final_norm_and_lm_head(1u, true, cl.data()) == 0, label + ": cpu b1 lm_head");
		CHECK(mtl->run_decode_step_batched(&tok, &bi, 1u, nullptr, nullptr, ml.data()) == 0,
		      label + ": mtl b1 fused decode");
		const float d = max_abs_diff(cl, ml);
		CHECK(d < 5e-4f, label + ": B=1 step " + std::to_string(s) + " logits diff=" + std::to_string(d));
	}

	/* 3. B=4 batched decode at heterogeneous positions (exercises qk_norm_rope_batched) */
	const std::vector<int32_t> slot_prompts[4] = {
		{3, 4},
		{5, 6, 7, 8},
		{9, 10, 11},
		{12, 13, 14, 15, 16},
	};
	for (uint32_t slot = 0u; slot < 4u; slot++) {
		const uint32_t n = static_cast<uint32_t>(slot_prompts[slot].size());
		if (slot == 1u) {
			const uint32_t c1 = 2u;
			const uint32_t c2 = n - c1;
			CHECK(cpu->embed_tokens(slot_prompts[slot].data(), c1) == 0, label + ": cpu chunk1 embed");
			CHECK(mtl->embed_tokens(slot_prompts[slot].data(), c1) == 0, label + ": mtl chunk1 embed");
			CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, slot, 0u, c1) == 0, label + ": cpu chunk1");
			CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, slot, 0u, c1) == 0, label + ": mtl chunk1");
			CHECK(cpu->embed_tokens(slot_prompts[slot].data() + c1, c2) == 0, label + ": cpu chunk2 embed");
			CHECK(mtl->embed_tokens(slot_prompts[slot].data() + c1, c2) == 0, label + ": mtl chunk2 embed");
			CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, slot, c1, c2) == 0, label + ": cpu chunk2");
			CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, slot, c1, c2) == 0, label + ": mtl chunk2");
			std::vector<float> ccl(c2 * V), mcl(c2 * V);
			CHECK(cpu->final_norm_and_lm_head(c2, false, ccl.data()) == 0, label + ": cpu chunk2 head");
			CHECK(mtl->final_norm_and_lm_head(c2, false, mcl.data()) == 0, label + ": mtl chunk2 head");
			const float cd = max_abs_diff(ccl, mcl);
			CHECK(cd < 5e-4f, label + ": chunked prefill diff=" + std::to_string(cd));
		} else {
			CHECK(cpu->embed_tokens(slot_prompts[slot].data(), n) == 0, label + ": cpu slot embed");
			CHECK(mtl->embed_tokens(slot_prompts[slot].data(), n) == 0, label + ": mtl slot embed");
			CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, slot, 0u, n) == 0, label + ": cpu slot prefill");
			CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, slot, 0u, n) == 0, label + ": mtl slot prefill");
		}
	}
	for (uint32_t step = 0u; step < 3u; step++) {
		int32_t toks[4];
		BatchItem items[4];
		std::vector<float> cl_all(4u * V), ml_all(4u * V);
		for (uint32_t i = 0u; i < 4u; i++) {
			toks[i] = static_cast<int32_t>(18u + step * 4u + i);
			items[i] = BatchItem{i, static_cast<uint32_t>(slot_prompts[i].size()) + step};
			CHECK(cpu->embed_tokens(&toks[i], 1u) == 0, label + ": cpu b4 embed");
			CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, items[i].slot_id, items[i].pos, 1u) == 0,
			      label + ": cpu b4 layers");
			CHECK(cpu->final_norm_and_lm_head(1u, true, cl_all.data() + static_cast<size_t>(i) * V) == 0,
			      label + ": cpu b4 lm_head");
		}
		CHECK(mtl->run_decode_step_batched(toks, items, 4u, nullptr, nullptr, ml_all.data()) == 0,
		      label + ": mtl b4 fused decode");
		const float d = max_abs_diff(cl_all, ml_all);
		CHECK(d < 5e-4f, label + ": B=4 step " + std::to_string(step) + " logits diff=" + std::to_string(d));
	}

	std::printf("[PASS] direct parity (%s): prefill_h=%.2e prefill_l=%.2e\n",
		    label.c_str(), h_diff, p_diff);
}

void test_scope_steer_and_capture_parity()
{
	const uint32_t V = 64u;
	TempFile tf("scope_steer");
	CHECK(write_synth_model(tf.path, SynthArch::MoeQwen35, V, 8888u), "write_synth_model failed");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      "open_model_store: " + err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl load");
	CHECK(cpu->alloc_state_slots(32u, 2u) == 0, "cpu alloc");
	CHECK(mtl->alloc_state_slots(32u, 2u) == 0, "mtl alloc");

	std::mt19937 rng(999u);
	scope::ScopePlan plan;
	plan.flags = scope::kScopeCaptureNone;
	scope::SteerOp op;
	op.layer = 1u;
	op.only_at_pos = -1;
	{
		std::vector<float> u = rand_vec(rng, cfg.d_model, 1.0f);
		double norm2 = 0.0;
		for (float x : u)
			norm2 += static_cast<double>(x) * static_cast<double>(x);
		const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
		for (float &x : u)
			x *= inv;
		op.remove_basis.push_back(std::move(u));
	}
	op.add_vec = rand_vec(rng, cfg.d_model, 0.1f);
	plan.steer_ops.push_back(op);

	/* 1. Steering only (!want_capture): layer 0->1 defers, layer 1->2 must NOT defer */
	cpu->set_scope_context(&plan, nullptr);
	mtl->set_scope_context(&plan, nullptr);
	const int32_t p_toks[3] = {2, 4, 6};
	CHECK(cpu->embed_tokens(p_toks, 3u) == 0 && mtl->embed_tokens(p_toks, 3u) == 0, "embed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "cpu steer layers");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "mtl steer layers");
	std::vector<float> cl(V), ml(V);
	CHECK(cpu->final_norm_and_lm_head(3u, true, cl.data()) == 0, "cpu steer head");
	CHECK(mtl->final_norm_and_lm_head(3u, true, ml.data()) == 0, "mtl steer head");
	const float steer_diff = max_abs_diff(cl, ml);
	CHECK(steer_diff < 5e-4f, "steer-only logits diff=" + std::to_string(steer_diff));

	/* B=1 run_decode_step_batched with steering on final layer too */
	scope::SteerOp op_last = op;
	op_last.layer = cfg.n_layers - 1u;
	plan.steer_ops.push_back(op_last);
	const scope::ScopePlan *plan_ptr = &plan;
	scope::ScopeStepCapture *null_cap = nullptr;
	mtl->set_scope_context_batched(&plan_ptr, &null_cap, 1u);
	const int32_t d_tok = 9;
	const BatchItem d_item{0u, 3u};
	CHECK(cpu->embed_tokens(&d_tok, 1u) == 0, "cpu steer b1 embed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 3u, 1u) == 0, "cpu steer b1 layers");
	CHECK(cpu->final_norm_and_lm_head(1u, true, cl.data()) == 0, "cpu steer b1 head");
	CHECK(mtl->run_decode_step_batched(&d_tok, &d_item, 1u, nullptr, nullptr, ml.data()) == 0,
	      "mtl steer b1 decode");
	const float steer_b1_diff = max_abs_diff(cl, ml);
	CHECK(steer_b1_diff < 5e-4f, "steer b1 logits diff=" + std::to_string(steer_b1_diff));
	/* 2. Capture + steering (want_capture == true) */
	plan.flags = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, cfg.n_layers - 1u};
	scope::ScopeStepCapture cap_cpu, cap_mtl;
	cpu->set_scope_context(&plan, &cap_cpu);
	mtl->set_scope_context(&plan, &cap_mtl);

	const int32_t c_tok = 11;
	CHECK(cpu->embed_tokens(&c_tok, 1u) == 0 && mtl->embed_tokens(&c_tok, 1u) == 0, "cap embed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0, "cpu cap layers");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0, "mtl cap layers");
	CHECK(cap_cpu.writes.size() == cap_mtl.writes.size(), "writes size");
	const float writes_diff = max_abs_diff(cap_cpu.writes, cap_mtl.writes);
	CHECK(writes_diff < 5e-4f, "capture writes diff=" + std::to_string(writes_diff));
	const float lens_diff = max_abs_diff(cap_cpu.lens_hidden, cap_mtl.lens_hidden);
	CHECK(lens_diff < 5e-4f, "capture lens diff=" + std::to_string(lens_diff));

	std::printf("[PASS] scope steer & capture parity: steer=%.2e steer_b1=%.2e lens=%.2e\n",
		    steer_diff, steer_b1_diff, lens_diff);
}

struct EngineRun {
	std::vector<std::vector<int32_t>> seqs;
	JsonValue                         prof_json;
};

void run_engine_b1(const std::string &model_path,
		   ExecMode mode,
		   bool profile_ops,
		   uint32_t n_gen,
		   EngineRun &out)
{
	EngineOptions opts;
	opts.mode               = mode;
	opts.model_path         = model_path;
	opts.context_len        = 128u;
	opts.max_tokens         = n_gen;
	opts.temperature        = 0.0f;
	opts.top_k              = 40u;
	opts.top_p              = 0.95f;
	opts.seed               = 12345u;
	opts.prefix_cache_slots = 0u;
	opts.profile            = profile_ops;
	opts.profile_ops        = profile_ops;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);

	GenerateRequest req;
	req.prompt_ids = {2, 3, 4, 5, 6, 7};
	req.max_tokens = n_gen;
	req.seed       = 12345u;
	req.has_seed   = true;
	RunStats stats;
	CHECK(eng.generate(req, stats, nullptr, &err) == 0, "generate failed: " + err);
	out.seqs.push_back(stats.generated_ids);
	if (eng.perf_profiler() != nullptr)
		out.prof_json = eng.perf_profiler()->to_json();
	eng.shutdown();
}

void run_engine_b4(const std::string &model_path,
		   ExecMode mode,
		   uint32_t n_gen,
		   EngineRun &out)
{
	EngineOptions opts;
	opts.mode               = mode;
	opts.model_path         = model_path;
	opts.context_len        = 128u;
	opts.max_tokens         = n_gen;
	opts.max_batch_size     = 4u;
	opts.temperature        = 0.0f;
	opts.top_k              = 40u;
	opts.top_p              = 0.95f;
	opts.seed               = 12345u;
	opts.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init(B=4) failed: " + err);

	out.seqs.resize(4u);
	bool done_ok[4]{};
	for (uint32_t i = 0u; i < 4u; i++) {
		BatchSubmitItem item;
		item.req.prompt_ids = {
			static_cast<int32_t>(2u + i),
			static_cast<int32_t>(3u + i),
			static_cast<int32_t>(4u + i),
			static_cast<int32_t>(5u + i),
			static_cast<int32_t>(6u + i),
		};
		item.req.max_tokens  = n_gen;
		item.req.temperature = 0.0f;
		item.req.top_k       = 40;
		item.req.top_p       = 0.95f;
		item.req.seed        = 1000u + i;
		item.req.has_seed    = true;
		item.on_done = [&, i](int rc, const RunStats &st, const std::string &e) {
			if (rc == 0) {
				out.seqs[i] = st.generated_ids;
				done_ok[i] = true;
			} else {
				std::fprintf(stderr, "slot %u failed rc=%d: %s\n", i, rc, e.c_str());
			}
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit_batch_request failed");
	}
	while (eng.step_batch(&err)) {
	}
	CHECK(err.empty(), "step_batch error: " + err);
	for (uint32_t i = 0u; i < 4u; i++)
		CHECK(done_ok[i], "batch request did not finish cleanly");
	eng.shutdown();
}

void test_e2e_parity(SynthArch arch, const std::string &label, uint32_t seed)
{
	TempFile tf("e2e_" + label);
	CHECK(write_synth_model(tf.path, arch, 64u, seed), label + ": write_synth_model failed");
	const uint32_t n_gen = 6u;

	EngineRun cpu_b1, mtl_b1, mtl_ops;
	run_engine_b1(tf.path, ExecMode::SingleCpu, false, n_gen, cpu_b1);
	run_engine_b1(tf.path, ExecMode::SingleMetal, false, n_gen, mtl_b1);
	run_engine_b1(tf.path, ExecMode::SingleMetal, true, n_gen, mtl_ops);
	CHECK(mtl_b1.seqs[0] == cpu_b1.seqs[0], label + ": B=1 SingleMetal != SingleCpu");
	CHECK(mtl_ops.seqs[0] == cpu_b1.seqs[0], label + ": B=1 --profile-ops != SingleCpu");

	const JsonValue *m = mtl_ops.prof_json.find("metal");
	if (m != nullptr && m->find("op_timing_available")->as_bool()) {
		const JsonValue *dec = mtl_ops.prof_json.find("op_buckets_decode");
		CHECK(dec != nullptr && dec->find("layer_glue_ms")->as_double() > 0.0,
		      label + ": op_buckets_decode.layer_glue_ms must be > 0");
	}

	EngineRun cpu_b4, mtl_b4;
	run_engine_b4(tf.path, ExecMode::SingleCpu, n_gen, cpu_b4);
	run_engine_b4(tf.path, ExecMode::SingleMetal, n_gen, mtl_b4);
	for (uint32_t i = 0u; i < 4u; i++) {
		CHECK(mtl_b4.seqs[i] == cpu_b4.seqs[i],
		      label + ": B=4 SingleMetal != SingleCpu slot " + std::to_string(i));
	}

	std::printf("[PASS] e2e parity (%s): B=1 + B=4 + --profile-ops\n", label.c_str());
}

} /* namespace */

int main()
{
	test_direct_backend_parity(SynthArch::DenseQwen3, "dense_qwen3", 101u);
	test_direct_backend_parity(SynthArch::DenseLlama, "dense_llama", 202u);
	test_direct_backend_parity(SynthArch::DenseLlamaHd256, "dense_llama_hd256", 303u);
	test_direct_backend_parity(SynthArch::HybridQwen35, "hybrid_qwen35", 404u);
	test_direct_backend_parity(SynthArch::MoeQwen35, "moe_qwen35", 505u);
	test_scope_steer_and_capture_parity();
	test_e2e_parity(SynthArch::DenseQwen3, "dense_qwen3", 606u);
	test_e2e_parity(SynthArch::DenseLlama, "dense_llama", 707u);
	test_e2e_parity(SynthArch::HybridQwen35, "hybrid_qwen35", 808u);
	test_e2e_parity(SynthArch::MoeQwen35, "moe_qwen35", 909u);

	if (g_fails != 0) {
		std::fprintf(stderr, "[FAIL] test_engine_ring2_metal: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_ring2_metal\n");
	return 0;
}
