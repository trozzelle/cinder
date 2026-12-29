/*
 * Cinder: tests/inkling2_synth.h
 *
 * Tiny synthetic Inkling 2 (inkling2_loop) GGUF checkpoint shared by the CPU and Metal
 * backend tests: a minimal GGUF writer, random NVFP4 / Q8_0 / BF16 / F32 tensors and
 * write_model(), which emits a 6-layer model (sliding + full layers, a looped core of two
 * layers run for three passes, 8 experts) whose geometry is the k* constants below.
 */
#ifndef CINDER_TESTS_INKLING2_SYNTH_H
#define CINDER_TESTS_INKLING2_SYNTH_H

#include "quant/ggml_dequant.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace ink2_synth {

constexpr uint32_t kD = 64, kH = 4, kHkv = 2, kHd = 16, kRel = 4;
constexpr uint32_t kLayers = 6, kBlock = 2, kLoopStart = 2, kLoopEnd = 4, kPasses = 3;
constexpr uint32_t kWindow = 4, kExtent = 6, kConv = 4, kExperts = 8, kTopK = 2, kFf = 64;
constexpr uint32_t kRank = 8, kVocab = 40, kVocabPad = 48, kLogFloor = 4;
constexpr float kQkClip = 3.0f, kRelClip = 1.5f, kAlpha = 0.1f, kSoftcap = 3.0f;
constexpr uint32_t kTypeF32 = 0u, kTypeQ8_0 = 8u, kTypeBf16 = 30u, kTypeNvfp4 = 40u;

inline bool is_swa_layer(uint32_t l) { return ((l + 1u) % 2u) != 0u; }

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
			const uint16_t v = cinder::f32_to_bf16(u(rng_));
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
			const uint16_t dh = cinder::f32_to_f16(d * jitter(rng_));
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

/*
 * head_dim defaults to kHd; quantized KV caches (Q8_0 / Q4_0) need a multiple of 32, so tests that exercise
 * them write the model with head_dim = 32 (every projection follows the head dimension). top_k routed experts
 * per token default to kTopK; top_k == kExperts removes the discontinuous expert selection.
 */
inline std::string write_model(const std::string &path, uint32_t seed, bool drop_tensor = false,
			       uint32_t passes = kPasses, bool scaled_q = false, float rms_eps = 1e-6f,
			       uint32_t head_dim = kHd, uint32_t top_k = kTopK)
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
	w.f32(a + "attention.layer_norm_rms_epsilon", rms_eps);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", top_k);
	w.u32(a + "attention.key_length", head_dim);
	w.u32(a + "attention.value_length", head_dim);
	w.u32(a + "attention.key_length_swa", head_dim);
	w.u32(a + "attention.value_length_swa", head_dim);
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

	const uint32_t qd = kH * head_dim, kvd = kHkv * head_dim;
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
		w.tensor(b + "attn_q_clip.weight", {head_dim, kH}, kTypeF32, s.f32(head_dim * kH, 0.3f, 1.0f));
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

} /* namespace ink2_synth */

#endif /* CINDER_TESTS_INKLING2_SYNTH_H */
