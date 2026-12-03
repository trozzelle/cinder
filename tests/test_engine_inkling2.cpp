/*
 * Cinder engine: tests/test_engine_inkling2.cpp
 *
 * Offline tests for Inkling 2 (inkling2_loop):
 *   - GGUF hyperparameter parsing and the looped visit schedule,
 *   - CPU reference backend vs an independent full-sequence FP32 recompute
 *     on a tiny synthetic checkpoint (NVFP4 + Q8_0 experts, BF16 sink /
 *     dynamic-tap projections, sliding + full layers, loop core x3),
 *   - chunked prefill == token-by-token decode, slot isolation under batched
 *     decode, reset_slot, and unsupported-topology / KV-format rejection.
 */

#include "backend.h"
#include "ggml_dequant.h"
#include "gguf.h"
#include "inkling2_model.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_format.h"
#include "scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

/* ------------------------------------------------------------------------ */
/* Tiny synthetic checkpoint                                                */
/* ------------------------------------------------------------------------ */

constexpr uint32_t kD = 64, kH = 4, kHkv = 2, kHd = 16, kRel = 4;
constexpr uint32_t kLayers = 6, kBlock = 2, kLoopStart = 2, kLoopEnd = 4, kPasses = 3;
constexpr uint32_t kWindow = 4, kExtent = 6, kConv = 4, kExperts = 8, kTopK = 2, kFf = 64;
constexpr uint32_t kRank = 8, kVocab = 40, kVocabPad = 48, kLogFloor = 4;
constexpr float kQkClip = 3.0f, kRelClip = 1.5f, kAlpha = 0.1f, kSoftcap = 3.0f;
constexpr uint32_t kTypeF32 = 0u, kTypeQ8_0 = 8u, kTypeBf16 = 30u, kTypeNvfp4 = 40u;

bool is_swa_layer(uint32_t l) { return ((l + 1u) % 2u) != 0u; }

class GgufWriter {
public:
	void u32(const std::string &k, uint32_t v) { scalar(k, 4u, &v, 4u); }
	void f32(const std::string &k, float v) { scalar(k, 6u, &v, 4u); }
	void boolean(const std::string &k, bool v)
	{
		uint8_t b = v ? 1u : 0u;
		scalar(k, 7u, &b, 1u);
	}
	void str(const std::string &k, const std::string &s)
	{
		Kv e{k, 8u, {}};
		app64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void u32_arr(const std::string &k, const std::vector<uint32_t> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 4u);
		app64(e.raw, v.size());
		for (uint32_t x : v)
			app32(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void bool_arr(const std::string &k, const std::vector<bool> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 7u);
		app64(e.raw, v.size());
		for (bool x : v)
			e.raw.push_back(x ? 1u : 0u);
		kvs_.push_back(std::move(e));
	}
	void str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 8u);
		app64(e.raw, v.size());
		for (const auto &s : v) {
			app64(e.raw, s.size());
			e.raw.insert(e.raw.end(), s.begin(), s.end());
		}
		kvs_.push_back(std::move(e));
	}
	void tensor(const std::string &name, std::vector<uint64_t> dims, uint32_t type,
		    std::vector<uint8_t> bytes)
	{
		tensors_.push_back({name, std::move(dims), type, std::move(bytes)});
	}
	bool write(const std::string &path) const
	{
		std::vector<uint8_t> h{'G', 'G', 'U', 'F'};
		app32(h, 3u);
		app64(h, tensors_.size());
		app64(h, kvs_.size());
		for (const auto &kv : kvs_) {
			app64(h, kv.key.size());
			h.insert(h.end(), kv.key.begin(), kv.key.end());
			app32(h, kv.type);
			h.insert(h.end(), kv.raw.begin(), kv.raw.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			app64(h, t.name.size());
			h.insert(h.end(), t.name.begin(), t.name.end());
			app32(h, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				app64(h, d);
			app32(h, t.type);
			app64(h, off);
			off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
		}
		while (h.size() % 32u)
			h.push_back(0u);
		std::ofstream f(path, std::ios::binary);
		f.write(reinterpret_cast<const char *>(h.data()), static_cast<std::streamsize>(h.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
			const size_t pad = ((t.bytes.size() + 31u) & ~size_t(31u)) - t.bytes.size();
			const uint8_t z[32]{};
			f.write(reinterpret_cast<const char *>(z), static_cast<std::streamsize>(pad));
		}
		return f.good();
	}

private:
	struct Kv {
		std::string key;
		uint32_t type;
		std::vector<uint8_t> raw;
	};
	struct T {
		std::string name;
		std::vector<uint64_t> dims;
		uint32_t type;
		std::vector<uint8_t> bytes;
	};
	static void app32(std::vector<uint8_t> &b, uint32_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 4);
	}
	static void app64(std::vector<uint8_t> &b, uint64_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 8);
	}
	void scalar(const std::string &k, uint32_t type, const void *v, size_t n)
	{
		Kv e{k, type, std::vector<uint8_t>(n)};
		std::memcpy(e.raw.data(), v, n);
		kvs_.push_back(std::move(e));
	}
	std::vector<Kv> kvs_;
	std::vector<T> tensors_;
};

class Synth {
public:
	explicit Synth(uint32_t seed) : rng_(seed) {}

	std::vector<uint8_t> f32(size_t n, float scale, float bias = 0.0f)
	{
		std::uniform_real_distribution<float> u(-scale, scale);
		std::vector<uint8_t> b(n * 4u);
		for (size_t i = 0u; i < n; i++) {
			const float v = bias + u(rng_);
			std::memcpy(b.data() + i * 4u, &v, 4u);
		}
		return b;
	}
	std::vector<uint8_t> bf16(size_t n, float scale)
	{
		std::uniform_real_distribution<float> u(-scale, scale);
		std::vector<uint8_t> b(n * 2u);
		for (size_t i = 0u; i < n; i++) {
			const uint16_t v = f32_to_bf16(u(rng_));
			std::memcpy(b.data() + i * 2u, &v, 2u);
		}
		return b;
	}
	/* Random Q8_0 blocks: n must be a multiple of 32. */
	std::vector<uint8_t> q8_0(size_t n, float d)
	{
		std::uniform_int_distribution<int> q(-127, 127);
		std::uniform_real_distribution<float> jitter(0.75f, 1.25f);
		std::vector<uint8_t> b;
		for (size_t blk = 0u; blk < n / 32u; blk++) {
			const uint16_t dh = f32_to_f16(d * jitter(rng_));
			b.push_back(static_cast<uint8_t>(dh & 0xFFu));
			b.push_back(static_cast<uint8_t>(dh >> 8));
			for (int i = 0; i < 32; i++)
				b.push_back(static_cast<uint8_t>(static_cast<int8_t>(q(rng_))));
		}
		return b;
	}
	/* Random NVFP4 blocks (UE4M3 sub-scales around 2^-5..2^-3): n multiple of 64. */
	std::vector<uint8_t> nvfp4(size_t n)
	{
		std::uniform_int_distribution<int> nib(0, 255), man(0, 7), ex(2, 4);
		std::vector<uint8_t> b;
		for (size_t blk = 0u; blk < n / 64u; blk++) {
			for (int s = 0; s < 4; s++)
				b.push_back(static_cast<uint8_t>((ex(rng_) << 3) | man(rng_)));
			for (int i = 0; i < 32; i++)
				b.push_back(static_cast<uint8_t>(nib(rng_)));
		}
		return b;
	}
	std::mt19937 &rng() { return rng_; }

private:
	std::mt19937 rng_;
};

std::string write_model(const std::string &path, uint32_t seed, bool drop_tensor = false,
			uint32_t passes = kPasses, bool scaled_q = false)
{
	Synth s(seed);
	GgufWriter w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 4096u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", passes);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", kVocabPad);
	w.u32(a + "vocab_size_unpadded", kVocab);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", kBlock);
	w.f32(a + "final_logit_softcapping", kSoftcap);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab;
	for (uint32_t i = 0u; i < kVocab; i++)
		vocab.push_back("t" + std::to_string(i));
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", kVocab - 1u);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		if (scaled_q && l == 0u)
			w.tensor(b + "attn_q.scale", {1u}, kTypeF32, s.f32(1u, 0.1f, 1.0f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0, s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32, s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32, s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32, s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32, s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32, s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		if (l < 4u) {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeNvfp4,
				 s.nvfp4(static_cast<size_t>(kD) * 2u * kFf * kExperts));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeNvfp4,
				 s.nvfp4(static_cast<size_t>(kFf) * kD * kExperts));
			w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
			w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
		} else {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
				 s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
				 s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		}
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32, s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32, s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
				/* Drop two tensors: the error must name the first one resolved. */
				if (!(drop_tensor && l == kLoopStart && (c[0] == 'v' || c[0] == 'f')))
					w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
			}
		}
	}
	return w.write(path) ? path : std::string();
}

/* ------------------------------------------------------------------------ */
/* Independent full-sequence FP32 recompute                                 */
/* ------------------------------------------------------------------------ */

class Reference {
public:
	explicit Reference(const ModelStore &st) : st_(st) {}

	const std::vector<float> &w(const std::string &name)
	{
		auto it = cache_.find(name);
		if (it != cache_.end())
			return it->second;
		std::vector<float> v;
		const TensorView *tv = st_.find_tensor(name);
		if (tv)
			load_weight_f32(tv, v);
		return cache_[name] = std::move(v);
	}
	bool has(const std::string &name) const { return st_.find_tensor(name) != nullptr; }

	/* logits[t][kVocab] for every position of `ids`. */
	std::vector<std::vector<float>> forward(const std::vector<int32_t> &ids)
	{
		const uint32_t T = static_cast<uint32_t>(ids.size());
		Seq x(T, Vec(kD));
		const auto &emb = w("token_embd.weight");
		for (uint32_t t = 0u; t < T; t++) {
			Vec e(emb.begin() + ids[t] * kD, emb.begin() + (ids[t] + 1) * kD);
			x[t] = rms(e, &w("token_embd_norm.weight"), 1e-6f);
		}
		Blocks blocks;
		uint32_t visit = 0u;
		for (uint32_t l = 0u; l < kLoopStart; l++)
			layer(l, visit++, x, blocks, nullptr);
		const Seq px = x;
		const Blocks pb = blocks;
		for (uint32_t p = 0u; p < kPasses; p++) {
			Blocks bank;
			Seq bank_out;
			if (p > 0u) {
				bank.assign(blocks.begin() + static_cast<ptrdiff_t>(pb.size() + 1u), blocks.end());
				bank_out = x;
				x = px;
				blocks = pb;
			}
			for (uint32_t l = kLoopStart; l < kLoopEnd; l++) {
				if (p == 0u) {
					layer(l, visit++, x, blocks, nullptr);
					continue;
				}
				const auto &mq = w("blk." + std::to_string(l) + ".loop_msg_query.weight");
				std::vector<Seq> msgs(4u, Seq(T));
				for (uint32_t t = 0u; t < T; t++)
					for (uint32_t c = 0u; c < 4u; c++)
						msgs[c][t] = mixtok(bank, bank_out[t], t, mq.data() + c * kD);
				layer(l, visit++, x, blocks, &msgs);
			}
		}
		for (uint32_t l = kLoopEnd; l < kLayers; l++)
			layer(l, visit++, x, blocks, nullptr);

		std::vector<std::vector<float>> logits(T);
		const auto &head = w("output.weight");
		for (uint32_t t = 0u; t < T; t++) {
			Vec h = mixtok(blocks, x[t], t, w("output_res_query.weight").data());
			h = rms(h, &w("output_norm.weight"), 1e-6f);
			logits[t].resize(kVocab);
			for (uint32_t r = 0u; r < kVocab; r++) {
				float z = 0.0f;
				for (uint32_t i = 0u; i < kD; i++)
					z += head[r * kD + i] * h[i];
				logits[t][r] = std::tanh(z / kSoftcap) * kSoftcap;
			}
		}
		return logits;
	}

private:
	using Vec = std::vector<float>;
	using Seq = std::vector<Vec>;
	using Blocks = std::vector<Seq>; /* normalized */

	static Vec rms(const Vec &x, const Vec *wt, float eps)
	{
		double ss = 0.0;
		for (float v : x)
			ss += static_cast<double>(v) * v;
		const float s = 1.0f / std::sqrt(static_cast<float>(ss / x.size()) + eps);
		Vec y(x.size());
		for (size_t i = 0u; i < x.size(); i++)
			y[i] = x[i] * s * (wt ? (*wt)[i] : 1.0f);
		return y;
	}
	static Vec mv(const Vec &W, const Vec &x, size_t out, size_t off = 0u)
	{
		Vec y(out, 0.0f);
		for (size_t r = 0u; r < out; r++)
			for (size_t i = 0u; i < x.size(); i++)
				y[r] += W[off + r * x.size() + i] * x[i];
		return y;
	}
	static void clip(float *v, const float *scale, uint32_t n, float t)
	{
		double ss = 0.0;
		for (uint32_t i = 0u; i < n; i++) {
			if (scale)
				v[i] *= scale[i];
			ss += static_cast<double>(v[i]) * v[i];
		}
		const float nrm = std::sqrt(static_cast<float>(ss));
		if (nrm > t)
			for (uint32_t i = 0u; i < n; i++)
				v[i] *= t / nrm;
	}
	static float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

	Vec mixtok(const Blocks &blocks, const Vec &cur, uint32_t t, const float *q)
	{
		std::vector<Vec> states;
		for (const auto &b : blocks)
			states.push_back(b[t]);
		states.push_back(rms(cur, nullptr, 1e-6f));
		std::vector<double> sc;
		double mx = -1e300;
		for (const auto &s : states) {
			double z = 0.0;
			for (uint32_t i = 0u; i < kD; i++)
				z += q[i] * s[i];
			z /= std::sqrt(static_cast<double>(kD));
			sc.push_back(z);
			mx = std::max(mx, z);
		}
		double den = 0.0;
		for (double &z : sc)
			den += (z = std::exp(z - mx));
		Vec out(kD, 0.0f);
		for (size_t j = 0u; j < states.size(); j++)
			for (uint32_t i = 0u; i < kD; i++)
				out[i] += static_cast<float>(sc[j] / den) * states[j][i];
		return out;
	}

	Vec control(const Vec &cur, const Vec &msg, const std::string &cb)
	{
		Vec g = rms(cur, nullptr, 1e-6f);
		Vec m = rms(msg, nullptr, 1e-6f);
		g.insert(g.end(), m.begin(), m.end());
		const Vec low = mv(w(cb + "down.weight"), g, kRank);
		const Vec gain = mv(w(cb + "gain.weight"), low, kD);
		const Vec fg = mv(w(cb + "forget.weight"), low, kD);
		Vec out(kD);
		for (uint32_t i = 0u; i < kD; i++)
			out[i] = (1.0f - std::tanh(fg[i])) * cur[i] + std::tanh(gain[i]) * msg[i];
		return out;
	}

	/* Full-sequence causal short convolution from zero history. */
	Seq conv(const Seq &x, const Vec &wt, const Seq *dyn, uint32_t heads)
	{
		const size_t C = x[0].size();
		const float nrm = 1.0f / std::sqrt(static_cast<float>((dyn ? 2u : 1u) * kConv + 1u));
		Seq y(x.size(), Vec(C));
		for (size_t t = 0u; t < x.size(); t++) {
			for (size_t c = 0u; c < C; c++) {
				float acc = 0.0f;
				for (uint32_t k = 0u; k < kConv; k++) {
					const ptrdiff_t src = static_cast<ptrdiff_t>(t) - (kConv - 1 - k);
					if (src >= 0)
						acc += wt[c * kConv + k] * x[src][c];
				}
				if (dyn) {
					const size_t h = c / (C / heads);
					for (uint32_t lag = 0u; lag < kConv; lag++) {
						const ptrdiff_t src = static_cast<ptrdiff_t>(t) - lag;
						if (src >= 0)
							acc += (*dyn)[t][h * kConv + lag] * x[src][c];
					}
				}
				y[t][c] = (x[t][c] + acc) * nrm;
			}
		}
		return y;
	}

	void layer(uint32_t l, uint32_t visit, Seq &x, Blocks &blocks, const std::vector<Seq> *msgs)
	{
		(void)visit;
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t T = static_cast<uint32_t>(x.size());
		const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
		const Seq inp = x;
		std::vector<Seq> in(3u, x);
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			const auto &q = w(b + "attn_res_query.weight");
			for (uint32_t t = 0u; t < T; t++)
				for (uint32_t j = 0u; j < 3u; j++)
					in[j][t] = mixtok(blocks, x[t], t, q.data() + (swa ? 0u : j) * kD);
			(void)nq;
		}
		static const char *const kc[4] = {"q", "k", "v", "ffn"};
		if (msgs)
			for (uint32_t j = 0u; j < 3u; j++)
				for (uint32_t t = 0u; t < T; t++)
					in[j][t] = control(in[j][t], (*msgs)[j][t],
							   b + "loop_" + kc[j] + "_ctrl_");
		const char *norms[3] = {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight",
					"attn_v_inp_norm.weight"};
		for (uint32_t j = 0u; j < 3u; j++)
			for (uint32_t t = 0u; t < T; t++)
				in[j][t] = rms(in[j][t], &w(b + (swa ? "attn_norm.weight" : norms[j])), 1e-6f);

		Seq q(T), kr(T), vr(T), rel(T), sink(T), gate(T), dk(T), dv(T);
		for (uint32_t t = 0u; t < T; t++) {
			q[t] = mv(w(b + "attn_q.weight"), in[0][t], qd);
			kr[t] = mv(w(b + "attn_k.weight"), in[1][t], kvd);
			vr[t] = mv(w(b + "attn_v.weight"), in[2][t], kvd);
			rel[t] = mv(w(b + "attn_rel.weight"), in[0][t], kH * kRel);
			sink[t] = mv(w(b + "attn_sink_proj.weight"), in[0][t], kH);
			gate[t] = mv(w(b + "attn_gate.weight"), in[0][t], qd);
			if (!swa) {
				dk[t] = mv(w(b + "attn_k_conv_proj.weight"), in[1][t], kConv * kHkv);
				dv[t] = mv(w(b + "attn_v_conv_proj.weight"), in[2][t], kConv * kHkv);
			}
		}
		Seq k = conv(kr, w(b + "attn_k_conv.weight"), swa ? nullptr : &dk, kHkv);
		Seq v = conv(vr, w(b + "attn_v_conv.weight"), swa ? nullptr : &dv, kHkv);
		const auto &qc = w(b + "attn_q_clip.weight");
		const auto &rc = w(b + "attn_rel_clip.weight");
		for (uint32_t t = 0u; t < T; t++) {
			const float tau = swa ? 1.0f
					      : 1.0f + kAlpha * std::log(std::max(1.0f, (t + 1.0f) / kLogFloor));
			for (uint32_t h = 0u; h < kH; h++) {
				clip(&q[t][h * kHd], &qc[h * kHd], kHd, kQkClip);
				clip(&rel[t][h * kRel], &rc[h * kRel], kRel, kRelClip);
				for (uint32_t i = 0u; i < kHd; i++)
					q[t][h * kHd + i] *= tau;
				for (uint32_t i = 0u; i < kRel; i++)
					rel[t][h * kRel + i] *= tau;
			}
			for (uint32_t h = 0u; h < kHkv; h++) {
				clip(&k[t][h * kHd], nullptr, kHd, kQkClip);
				Vec vh(v[t].begin() + h * kHd, v[t].begin() + (h + 1) * kHd);
				vh = rms(vh, nullptr, 1e-6f);
				std::copy(vh.begin(), vh.end(), v[t].begin() + h * kHd);
			}
			for (uint32_t i = 0u; i < kvd; i++) { /* the cache stores F16 */
				k[t][i] = f16_to_f32(f32_to_f16(k[t][i]));
				v[t][i] = f16_to_f32(f32_to_f16(v[t][i]));
			}
		}
		const auto &bias = w(b + "attn_rel_bias.weight");
		const uint32_t ext = swa ? kWindow : kExtent;
		Seq o(T);
		for (uint32_t t = 0u; t < T; t++) {
			Vec att(qd, 0.0f);
			for (uint32_t h = 0u; h < kH; h++) {
				const uint32_t g = h / (kH / kHkv);
				std::vector<double> sc;
				std::vector<uint32_t> js;
				double mx = sink[t][h];
				for (uint32_t j = 0u; j <= t; j++) {
					const uint32_t dist = t - j;
					if (swa && dist >= kWindow)
						continue;
					double z = 0.0;
					for (uint32_t i = 0u; i < kHd; i++)
						z += q[t][h * kHd + i] * k[j][g * kHd + i];
					z /= std::sqrt(static_cast<double>(kHd));
					if (dist < ext)
						for (uint32_t r = 0u; r < kRel; r++)
							z += bias[dist * kRel + r] * rel[t][h * kRel + r];
					sc.push_back(z);
					js.push_back(j);
					mx = std::max(mx, z);
				}
				double den = std::exp(sink[t][h] - mx);
				for (double &z : sc)
					den += (z = std::exp(z - mx));
				for (size_t n = 0u; n < js.size(); n++)
					for (uint32_t i = 0u; i < kHd; i++)
						att[h * kHd + i] += static_cast<float>(sc[n] / den) * v[js[n]][g * kHd + i];
			}
			for (uint32_t i = 0u; i < qd; i++)
				att[i] *= sig(gate[t][i]);
			o[t] = mv(w(b + "attn_output.weight"), att, kD);
		}
		o = conv(o, w(b + "attn_post_conv.weight"), nullptr, 1u);
		if (l % kBlock == 0u) {
			Seq nb(T);
			for (uint32_t t = 0u; t < T; t++)
				nb[t] = rms(inp[t], nullptr, 1e-6f);
			blocks.push_back(nb);
			x = o;
		} else {
			for (uint32_t t = 0u; t < T; t++)
				for (uint32_t i = 0u; i < kD; i++)
					x[t][i] = inp[t][i] + o[t][i];
		}

		const auto &gu = w(b + "ffn_gate_up_exps.weight");
		const auto &dn = w(b + "ffn_down_exps.weight");
		const bool scaled = has(b + "ffn_gate_up_exps.scale");
		Seq moe(T, Vec(kD, 0.0f));
		for (uint32_t t = 0u; t < T; t++) {
			Vec f = mixtok(blocks, x[t], t, w(b + "ffn_res_query.weight").data());
			if (msgs)
				f = control(f, (*msgs)[3][t], b + "loop_ffn_ctrl_");
			f = rms(f, &w(b + "ffn_norm.weight"), 1e-6f);
			const Vec logit = mv(w(b + "ffn_gate_inp.weight"), f, kExperts);
			const auto &eb = w(b + "exp_probs_b.bias");
			std::vector<uint32_t> order(kExperts);
			for (uint32_t e = 0u; e < kExperts; e++)
				order[e] = e;
			std::stable_sort(order.begin(), order.end(), [&](uint32_t a2, uint32_t b2) {
				return sig(logit[a2]) + eb[a2] > sig(logit[b2]) + eb[b2];
			});
			float sum = 0.0f;
			for (uint32_t i = 0u; i < kTopK; i++)
				sum += sig(logit[order[i]]);
			for (uint32_t i = 0u; i < kTopK; i++) {
				const uint32_t e = order[i];
				const float wt = sig(logit[e]) / (sum + 1e-20f) * 8.0f;
				const float gs = scaled ? w(b + "ffn_gate_up_exps.scale")[e] : 1.0f;
				const float ds = scaled ? w(b + "ffn_down_exps.scale")[e] : 1.0f;
				const Vec h = mv(gu, f, 2u * kFf, static_cast<size_t>(e) * 2u * kFf * kD);
				Vec act(kFf);
				for (uint32_t j = 0u; j < kFf; j++) {
					const float g = h[j] * gs, u = h[kFf + j] * gs;
					act[j] = 4.0f * std::tanh(g / 4.0f) * sig(g) * 25.0f * std::tanh(u / 25.0f);
				}
				const Vec y = mv(dn, act, kD, static_cast<size_t>(e) * kD * kFf);
				for (uint32_t i2 = 0u; i2 < kD; i2++)
					moe[t][i2] += wt * ds * y[i2];
			}
		}
		moe = conv(moe, w(b + "ffn_post_conv.weight"), nullptr, 1u);
		for (uint32_t t = 0u; t < T; t++)
			for (uint32_t i = 0u; i < kD; i++)
				x[t][i] += moe[t][i];
	}

	const ModelStore &st_;
	std::map<std::string, std::vector<float>> cache_;
};

/* ------------------------------------------------------------------------ */
/* Harness                                                                  */
/* ------------------------------------------------------------------------ */

struct Loaded {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::unique_ptr<ComputeBackend> be;
};

std::string tmp_path(const char *tag)
{
	return "/tmp/cinder_inkling2_" + std::string(tag) + "_" + std::to_string(getpid()) + ".gguf";
}

int load(const std::string &path, Loaded &m, uint32_t slots = 2u)
{
	std::string err;
	int rc = open_model_store(path, m.store, &err);
	if (rc != 0)
		return rc;
	rc = m.store->parse_model_config(m.cfg, &err);
	if (rc != 0)
		return rc;
	m.be = create_inkling2_cpu_backend();
	rc = m.be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	KvPoolConfig kv{};
	kv.max_seq_len = 64u;
	kv.max_slots = slots;
	return m.be->alloc_state_paged(kv);
}

/* Logits of the last token after feeding `ids[from, to)` as one chunk. */
int step(ComputeBackend &be, const std::vector<int32_t> &ids, uint32_t from, uint32_t to,
	 uint32_t slot, std::vector<float> &logits)
{
	int rc = be.embed_tokens(ids.data() + from, to - from);
	if (rc == 0)
		rc = be.run_layer_range_slot(0u, kLayers, slot, from, to - from);
	logits.assign(kVocab, 0.0f);
	if (rc == 0)
		rc = be.final_norm_and_lm_head(to - from, true, logits.data());
	return rc;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	float m = 0.0f;
	for (size_t i = 0u; i < a.size() && i < b.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return a.size() == b.size() ? m : INFINITY;
}

const std::vector<int32_t> kSeq = {3, 17, 5, 29, 11, 2, 38, 7, 21, 13, 34, 9, 1};

void test_config_and_schedule()
{
	const std::string p = tmp_path("cfg");
	CHECK(!write_model(p, 7u).empty(), "write model");
	Loaded m;
	std::string err;
	int rc = open_model_store(p, m.store, &err);
	unlink(p.c_str());
	CHECK(rc == 0, "open store");
	CHECK(m.store->parse_model_config(m.cfg, &err) == 0, err.c_str());
	const ModelConfig &c = m.cfg;
	const Inkling2Params &ik = c.inkling2;
	CHECK(c.arch == ArchKind::Inkling2Loop && c.is_inkling2(), "arch");
	CHECK(c.vocab_size == kVocab && ik.vocab_padded == kVocabPad, "padded vocabulary");
	CHECK(c.n_layers == kLayers && c.d_model == kD && c.n_heads == kH && c.n_kv_heads == kHkv &&
		      c.head_dim == kHd && c.rotary_dim == 0u, "attention geometry, no RoPE");
	CHECK(c.n_experts == kExperts && c.n_experts_used == kTopK && c.d_ff_expert == kFf &&
		      c.expert_weights_scale == 8.0f, "MoE geometry");
	CHECK(ik.loop_start == kLoopStart && ik.loop_end == kLoopEnd && ik.loop_passes == kPasses &&
		      ik.loop_gate_rank == kRank && ik.attn_res_block == kBlock, "loop plan");
	CHECK(ik.sliding_window == kWindow && ik.rel_extent == kExtent && ik.rel_dim == kRel &&
		      ik.shortconv_kernel == kConv && ik.log_scale_floor == kLogFloor, "attention params");
	CHECK(ik.qk_clip == kQkClip && ik.rel_clip == kRelClip && ik.final_logit_softcap == kSoftcap &&
		      ik.situ_beta == 4.0f && ik.situ_linear_beta == 25.0f, "float params");
	for (uint32_t l = 0u; l < kLayers; l++)
		CHECK(ik.is_swa(l) == is_swa_layer(l), "sliding pattern");
	CHECK(ik.n_visits(c.n_layers) == 10u, "visit count");
	const auto sched = inkling2_visit_schedule(c);
	const uint32_t want_layer[10] = {0, 1, 2, 3, 2, 3, 2, 3, 4, 5};
	const uint32_t want_pass[10]  = {0, 0, 0, 0, 1, 1, 2, 2, 0, 0};
	CHECK(sched.size() == 10u, "schedule size");
	for (uint32_t v = 0u; v < 10u; v++)
		CHECK(sched[v].layer == want_layer[v] && sched[v].pass == want_pass[v] &&
			      sched[v].core == (v >= 2u && v < 8u), "schedule order");
	std::printf("  [PASS] inkling2_loop GGUF config + looped visit schedule\n");
}

void test_cpu_vs_reference()
{
	const std::string p = tmp_path("ref");
	CHECK(!write_model(p, 11u).empty(), "write model");
	Loaded m;
	const int lrc = load(p, m);
	unlink(p.c_str());
	CHECK(lrc == 0, "load inkling2 CPU backend");

	Reference ref(*m.store);
	const auto want = ref.forward(kSeq);
	float worst = 0.0f;
	float spread = 0.0f;
	std::vector<float> got;
	for (uint32_t t = 0u; t < kSeq.size(); t++) {
		CHECK(step(*m.be, kSeq, t, t + 1u, 0u, got) == 0, "decode step");
		worst = std::max(worst, max_abs_diff(got, want[t]));
		const auto [lo, hi] = std::minmax_element(want[t].begin(), want[t].end());
		spread = std::max(spread, *hi - *lo);
	}
	CHECK(spread > 0.5f, "synthetic logits must be non-degenerate");
	if (worst > 2e-3f)
		std::fprintf(stderr, "  max |cpu - ref| = %g\n", worst);
	CHECK(worst <= 2e-3f, "token-by-token decode matches the full-sequence reference");
	std::printf("  [PASS] CPU backend == full-sequence reference over %zu tokens (max diff %.2e)\n",
		    kSeq.size(), static_cast<double>(worst));
}

void test_chunked_prefill_and_slots()
{
	const std::string p = tmp_path("chunk");
	CHECK(!write_model(p, 23u).empty(), "write model");
	Loaded m;
	const int lrc = load(p, m, 3u);
	unlink(p.c_str());
	CHECK(lrc == 0, "load");
	const uint32_t T = static_cast<uint32_t>(kSeq.size());

	std::vector<float> tok, chunk, tmp;
	for (uint32_t t = 0u; t < T; t++)
		CHECK(step(*m.be, kSeq, t, t + 1u, 0u, tok) == 0, "token decode");

	/* Chunks larger than the sliding window exercise ring-buffer ordering. */
	const uint32_t cuts[] = {0u, 3u, 9u, T};
	for (size_t i = 0u; i + 1u < 4u; i++)
		CHECK(step(*m.be, kSeq, cuts[i], cuts[i + 1u], 1u, chunk) == 0, "chunk prefill");
	CHECK(max_abs_diff(tok, chunk) <= 1e-5f, "chunked prefill == token-by-token decode");

	/* reset_slot fully restarts a sequence. */
	m.be->reset_slot(1u);
	CHECK(step(*m.be, kSeq, 0u, T, 1u, chunk) == 0, "single-chunk prefill after reset");
	CHECK(max_abs_diff(tok, chunk) <= 1e-5f, "reset_slot restores a clean sequence");

	/*
	 * Batched decode across slots at different positions (tau, ring row,
	 * window start and bias distances all differ) matches per-slot decode.
	 */
	std::vector<int32_t> other = {8, 8, 30, 4, 19};
	m.be->reset_slot(0u);
	m.be->reset_slot(2u);
	std::vector<float> solo0, solo2;
	for (uint32_t t = 0u; t < 6u; t++)
		CHECK(step(*m.be, kSeq, t, t + 1u, 0u, solo0) == 0, "slot 0 prefill");
	for (uint32_t t = 0u; t < 3u; t++)
		CHECK(step(*m.be, other, t, t + 1u, 2u, solo2) == 0, "slot 2 prefill");
	const int32_t pair[2] = {kSeq[6], other[3]};
	const BatchItem items[2] = {{0u, 6u}, {2u, 3u}};
	std::vector<float> both(2u * kVocab);
	CHECK(m.be->embed_tokens(pair, 2u) == 0, "batched embed");
	CHECK(m.be->run_layer_range_batched(0u, kLayers, items, 2u) == 0, "batched decode");
	CHECK(m.be->final_norm_and_lm_head(2u, false, both.data()) == 0, "batched head");

	Loaded ref;
	const std::string p2 = tmp_path("chunk2");
	CHECK(!write_model(p2, 23u).empty(), "write model 2");
	const int rrc = load(p2, ref, 1u);
	unlink(p2.c_str());
	CHECK(rrc == 0, "load 2");
	CHECK(step(*ref.be, kSeq, 0u, 7u, 0u, solo0) == 0, "solo slot 0");
	ref.be->reset_slot(0u);
	CHECK(step(*ref.be, other, 0u, 4u, 0u, solo2) == 0, "solo slot 2");
	CHECK(max_abs_diff(std::vector<float>(both.begin(), both.begin() + kVocab), solo0) <= 1e-5f,
	      "batched row 0 == solo decode");
	CHECK(max_abs_diff(std::vector<float>(both.begin() + kVocab, both.end()), solo2) <= 1e-5f,
	      "batched row 1 == solo decode");
	std::printf("  [PASS] chunked prefill, reset_slot, and batched multi-slot isolation\n");
}

void test_rejections()
{
	const std::string p = tmp_path("rej");
	CHECK(!write_model(p, 5u).empty(), "write model");
	Loaded m;
	std::string err;
	CHECK(open_model_store(p, m.store, &err) == 0, "open");
	CHECK(m.store->parse_model_config(m.cfg, &err) == 0, "parse");
	auto be = create_inkling2_cpu_backend();
	CHECK(be->load_model(*m.store, m.cfg, 0u, 3u, true, false) == -ENOTSUP,
	      "partial layer ranges are rejected");
	ExpertSlice slice{};
	slice.experts_only = true;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, slice) == -ENOTSUP,
	      "expert slices are rejected");
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true) == 0, "full load");
	KvPoolConfig kv{};
	kv.max_seq_len = 32u;
	kv.max_slots = 1u;
	kv.kv_type_k = KvCacheType::Q8_0;
	CHECK(be->alloc_state_paged(kv) == -ENOTSUP, "quantized KV is rejected");
	kv.kv_type_k = KvCacheType::F16;
	CHECK(be->alloc_state_paged(kv) == 0, "F16 KV");
	CHECK(be->run_layer_range_slot(0u, 3u, 0u, 0u, 1u) == -ENOTSUP, "partial forward rejected");

	EngineOptions opts{};
	opts.model_path = p;
	opts.mode = ExecMode::LayerSplit;
	opts.context_len = 32u;
	DualGpuEngine eng;
	CHECK(eng.init(opts, &err) == -ENOTSUP, "multi-backend topologies are rejected");

	const std::string q = tmp_path("rej_missing");
	CHECK(!write_model(q, 5u, true).empty(), "write model without a controller tensor");
	Loaded broken;
	CHECK(open_model_store(q, broken.store, &err) == 0, "open broken");
	CHECK(broken.store->parse_model_config(broken.cfg, &err) == 0, "parse broken");
	auto be2 = create_inkling2_cpu_backend();
	CHECK(be2->load_model(*broken.store, broken.cfg, 0u, kLayers, true, true) == -ENOENT,
	      "missing tensors fail the load");
	unlink(q.c_str());
	Inkling2Weights partial;
	std::string rerr;
	CHECK(resolve_inkling2_weights(*broken.store, broken.cfg, partial, &rerr) == -ENOENT,
	      "resolver reports the missing tensor");
	CHECK(rerr.find("blk.2.loop_v_ctrl_forget.weight") != std::string::npos,
	      "the error names the first missing tensor");

	/* Output-scale companions on dense matrices are rejected, not ignored. */
	const std::string sq = tmp_path("rej_scaled");
	CHECK(!write_model(sq, 5u, false, kPasses, true).empty(), "write scaled model");
	Loaded scaled;
	CHECK(open_model_store(sq, scaled.store, &err) == 0, "open scaled");
	CHECK(scaled.store->parse_model_config(scaled.cfg, &err) == 0, "parse scaled");
	auto be3 = create_inkling2_cpu_backend();
	CHECK(be3->load_model(*scaled.store, scaled.cfg, 0u, kLayers, true, true) == -ENOTSUP,
	      "scaled dense matrices are rejected");
	unlink(sq.c_str());

	/* An oversized loop count is rejected before any schedule is built. */
	const std::string big = tmp_path("rej_loop");
	CHECK(!write_model(big, 5u, false, 0x80000001u).empty(), "write oversized loop model");
	Loaded huge;
	CHECK(open_model_store(big, huge.store, &err) == 0, "open oversized loop");
	CHECK(huge.store->parse_model_config(huge.cfg, &err) == -EINVAL, "oversized loop rejected");
	unlink(big.c_str());
	unlink(p.c_str());
	std::printf("  [PASS] unsupported ranges, slices, KV formats, topologies, missing tensors\n");
}

void test_engine_single_cpu_generate()
{
	const std::string p = tmp_path("eng");
	CHECK(!write_model(p, 31u).empty(), "write model");
	EngineOptions opts{};
	opts.model_path = p;
	opts.mode = ExecMode::SingleCpu;
	opts.context_len = 48u;
	opts.prefill_chunk = 5u;
	opts.prefix_cache_slots = 0u;
	DualGpuEngine eng;
	std::string err;
	const int rc = eng.init(opts, &err);
	if (rc != 0)
		std::fprintf(stderr, "  init: %s\n", err.c_str());
	CHECK(rc == 0, "single-cpu engine init");
	RunStats st;
	std::vector<int32_t> prompt(kSeq.begin(), kSeq.begin() + 9);
	CHECK(eng.generate(prompt, 4u, st, nullptr, &err) == 0, "generate");
	CHECK(st.generated_tokens >= 1u, "generated tokens");

	/* Greedy tokens equal the reference argmax chain. */
	Loaded m;
	CHECK(open_model_store(p, m.store, &err) == 0, "open");
	Reference ref(*m.store);
	std::vector<int32_t> seq = prompt;
	for (size_t i = 0u; i < st.generated_ids.size(); i++) {
		const auto logits = ref.forward(seq);
		const auto &last = logits.back();
		const int32_t arg = static_cast<int32_t>(
			std::max_element(last.begin(), last.end()) - last.begin());
		CHECK(arg == st.generated_ids[i], "greedy token equals the reference argmax");
		seq.push_back(arg);
	}
	unlink(p.c_str());
	std::printf("  [PASS] single-cpu engine greedy generation == reference argmax (%u tokens)\n",
		    st.generated_tokens);
}

} /* namespace */

int main()
{
	std::printf("=== test_engine_inkling2 ===\n");
	test_config_and_schedule();
	test_cpu_vs_reference();
	test_chunked_prefill_and_slots();
	test_rejections();
	test_engine_single_cpu_generate();
	if (g_fails) {
		std::printf("test_engine_inkling2: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("=== ALL test_engine_inkling2 PASSED ===\n");
	return 0;
}
