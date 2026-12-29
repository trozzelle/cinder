/*
 * Cinder: tests/mini_gguf.h
 *
 * Synthetic-model helpers shared by the engine tests: a minimal GGUF writer and a tiny qwen35moe checkpoint whose
 * greedy decode walks a fixed token cycle, so that a drafter (the embedded MTP block) or a prompt-copy lookup can
 * agree with the target token for token.
 */
#ifndef CINDER_TESTS_MINI_GGUF_H
#define CINDER_TESTS_MINI_GGUF_H

#include "quant/ggml_dequant.h"
#include "formats/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder::test_synth {

class MiniGgufWriter {
public:
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Uint32), {}};
		e.raw.resize(4u);
		std::memcpy(e.raw.data(), &v, 4u);
		kvs_.push_back(std::move(e));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Float32), {}};
		e.raw.resize(4u);
		std::memcpy(e.raw.data(), &v, 4u);
		kvs_.push_back(std::move(e));
	}
	void add_str(const std::string &k, const std::string &s)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::String), {}};
		append_u64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void add_u32_arr(const std::string &k, const std::vector<uint32_t> &v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Array), {}};
		append_u32(e.raw, static_cast<uint32_t>(GgufValType::Uint32));
		append_u64(e.raw, v.size());
		for (uint32_t x : v)
			append_u32(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void add_u64_arr(const std::string &k, const std::vector<uint64_t> &v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Array), {}};
		append_u32(e.raw, static_cast<uint32_t>(GgufValType::Uint64));
		append_u64(e.raw, v.size());
		for (uint64_t x : v)
			append_u64(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Array), {}};
		append_u32(e.raw, static_cast<uint32_t>(GgufValType::String));
		append_u64(e.raw, v.size());
		for (const auto &s : v) {
			append_u64(e.raw, s.size());
			e.raw.insert(e.raw.end(), s.begin(), s.end());
		}
		kvs_.push_back(std::move(e));
	}
	void add_f32_tensor(const std::string &name,
			    const std::vector<uint64_t> &dims,
			    const std::vector<float> &vals)
	{
		T t{name, dims, static_cast<uint32_t>(GgmlType::F32),
		    std::vector<uint8_t>(vals.size() * 4u)};
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
		tensors_.push_back(std::move(t));
	}
	void add_matrix_quant(const std::string &name,
			      uint32_t cols,
			      uint32_t rows,
			      GgmlType qtype,
			      const std::vector<float> &vals)
	{
		T t{name, {cols, rows}, static_cast<uint32_t>(qtype),
		    quantize_matrix_2d(vals, cols, rows, qtype)};
		tensors_.push_back(std::move(t));
	}

	static std::vector<uint8_t> quantize_matrix_2d(const std::vector<float> &src,
						       uint32_t cols,
						       uint32_t rows,
						       GgmlType type)
	{
		const size_t row_bytes = ggml_row_nbytes(type, cols);
		std::vector<uint8_t> out(row_bytes * rows, 0u);
		for (uint32_t r = 0u; r < rows; r++) {
			const float *row = src.data() + static_cast<size_t>(r) * cols;
			uint8_t *dst     = out.data() + static_cast<size_t>(r) * row_bytes;
			switch (type) {
			case GgmlType::F32:
				std::memcpy(dst, row, static_cast<size_t>(cols) * sizeof(float));
				break;
			case GgmlType::Q4_0: {
				const uint32_t nb = cols / 32u;
				for (uint32_t b = 0u; b < nb; b++) {
					const float *x = row + b * 32u;
					float amax = 0.0f;
					for (int i = 0; i < 32; i++)
						amax = std::max(amax, std::fabs(x[i]));
					const float d  = amax / 7.0f;
					const float id = d > 0.0f ? (1.0f / d) : 0.0f;
					uint8_t *blk   = dst + b * 18u;
					const uint16_t dh = f32_to_f16(d);
					std::memcpy(blk, &dh, 2u);
					for (int l = 0; l < 16; l++) {
						int q0 = std::max(0, std::min(15, static_cast<int>(std::lround(x[l] * id)) + 8));
						int q1 = std::max(0, std::min(15, static_cast<int>(std::lround(x[l + 16] * id)) + 8));
						blk[2 + l] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
					}
				}
				break;
			}
			case GgmlType::Q8_0: {
				const uint32_t nb = cols / 32u;
				for (uint32_t b = 0u; b < nb; b++) {
					const float *x = row + b * 32u;
					float amax = 0.0f;
					for (int i = 0; i < 32; i++)
						amax = std::max(amax, std::fabs(x[i]));
					const float d  = amax / 127.0f;
					const float id = d > 0.0f ? (1.0f / d) : 0.0f;
					uint8_t *blk   = dst + b * 34u;
					const uint16_t dh = f32_to_f16(d);
					std::memcpy(blk, &dh, 2u);
					for (int i = 0; i < 32; i++) {
						int q = std::max(-127, std::min(127, static_cast<int>(std::lround(x[i] * id))));
						blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
					}
				}
				break;
			}
			case GgmlType::Q4_K: {
				const uint32_t nb = cols / 256u;
				for (uint32_t b = 0u; b < nb; b++) {
					const float *x = row + b * 256u;
					uint8_t *blk   = dst + b * 144u;
					float sb_scale[8], sb_min[8];
					float max_sc = 0.0f, max_mn = 0.0f;
					for (int sb = 0; sb < 8; sb++) {
						const float *xs = x + sb * 32;
						float vmin = xs[0], vmax = xs[0];
						for (int i = 1; i < 32; i++) {
							vmin = std::min(vmin, xs[i]);
							vmax = std::max(vmax, xs[i]);
						}
						const float m = vmin < 0.0f ? -vmin : 0.0f;
						const float s = (vmax + m) / 15.0f;
						sb_scale[sb] = s;
						sb_min[sb]   = m;
						max_sc = std::max(max_sc, s);
						max_mn = std::max(max_mn, m);
					}
					const float d    = max_sc / 63.0f;
					const float dmin = max_mn / 63.0f;
					const uint16_t dh    = f32_to_f16(d);
					const uint16_t dminh = f32_to_f16(dmin);
					std::memcpy(blk + 0, &dh, 2u);
					std::memcpy(blk + 2, &dminh, 2u);
					uint8_t qsc[8], qmn[8];
					for (int sb = 0; sb < 8; sb++) {
						qsc[sb] = static_cast<uint8_t>(std::min(63, std::max(0, d > 0.0f ? static_cast<int>(std::lround(sb_scale[sb] / d)) : 0)));
						qmn[sb] = static_cast<uint8_t>(std::min(63, std::max(0, dmin > 0.0f ? static_cast<int>(std::lround(sb_min[sb] / dmin)) : 0)));
					}
					uint8_t *sc = blk + 4;
					std::memset(sc, 0, 12u);
					for (int j = 0; j < 4; j++) {
						sc[j]     = static_cast<uint8_t>((qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6));
						sc[j + 4] = static_cast<uint8_t>((qmn[j] & 63) | ((qmn[j + 4] >> 4) << 6));
						sc[j + 8] = static_cast<uint8_t>((qsc[j + 4] & 0xF) | ((qmn[j + 4] & 0xF) << 4));
					}
					uint8_t *qs = blk + 16;
					for (int j = 0; j < 4; j++) {
						const float d1 = d * qsc[2 * j],     m1 = dmin * qmn[2 * j];
						const float d2 = d * qsc[2 * j + 1], m2 = dmin * qmn[2 * j + 1];
						const float *x1 = x + (2 * j) * 32;
						const float *x2 = x + (2 * j + 1) * 32;
						for (int l = 0; l < 32; l++) {
							int q1 = std::max(0, std::min(15, d1 > 0.0f ? static_cast<int>(std::lround((x1[l] + m1) / d1)) : 0));
							int q2 = std::max(0, std::min(15, d2 > 0.0f ? static_cast<int>(std::lround((x2[l] + m2) / d2)) : 0));
							qs[j * 32 + l] = static_cast<uint8_t>((q1 & 0xF) | ((q2 & 0xF) << 4));
						}
					}
				}
				break;
			}
			default:
				std::abort();
			}
		}
		return out;
	}

	bool write(const std::string &path) const
	{
		std::vector<uint8_t> hdr;
		hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
		append_u32(hdr, 3u);
		append_u64(hdr, tensors_.size());
		append_u64(hdr, kvs_.size());
		for (const auto &kv : kvs_) {
			append_u64(hdr, kv.key.size());
			hdr.insert(hdr.end(), kv.key.begin(), kv.key.end());
			append_u32(hdr, kv.vtype);
			hdr.insert(hdr.end(), kv.raw.begin(), kv.raw.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			append_u64(hdr, t.name.size());
			hdr.insert(hdr.end(), t.name.begin(), t.name.end());
			append_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				append_u64(hdr, d);
			append_u32(hdr, t.ggml_type);
			append_u64(hdr, off);
			off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
		}
		while ((hdr.size() & 31u) != 0u)
			hdr.push_back(0u);

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
			size_t pad = ((t.bytes.size() + 31u) & ~size_t(31u)) - t.bytes.size();
			if (pad > 0u) {
				uint8_t z[32]{};
				f.write(reinterpret_cast<const char *>(z), static_cast<std::streamsize>(pad));
			}
		}
		return f.good();
	}

private:
	struct Kv {
		std::string          key;
		uint32_t             vtype;
		std::vector<uint8_t> raw;
	};
	struct T {
		std::string           name;
		std::vector<uint64_t> dims;
		uint32_t              ggml_type;
		std::vector<uint8_t>  bytes;
	};
	static void append_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		size_t p = b.size();
		b.resize(p + 4u);
		std::memcpy(b.data() + p, &v, 4u);
	}
	static void append_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		size_t p = b.size();
		b.resize(p + 8u);
		std::memcpy(b.data() + p, &v, 8u);
	}
	std::vector<Kv> kvs_;
	std::vector<T>  tensors_;
};

inline std::vector<float> rvec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

inline std::vector<float> nvec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.85f, 1.15f);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

/*
 * Tiny qwen35moe GGUF (layer 0 Gated DeltaNet, layer 1 full attention, routed + shared MoE FFN, optionally one embedded
 * nextn MTP layer) whose greedy decode walks the token cycle 5 -> 6 -> ... -> 5 + cycle_len - 1 -> 5, whatever the
 * prompt holds: the embedding of token t puts a strong weight on dimension t - 5 and the output head maps dimension
 * k to token next(k). Small non-zero layer weights keep the attention / DeltaNet state relevant, so a KV or
 * recurrent-state error shows up in the logits. With an MTP layer its eh_proj copies the (normalised) embedding of the
 * drafted-from token, so the MTP head agrees with the target (n_accepted == K) on the same cycle.
 * cycle_len must be in [2, 32]; the vocabulary has 48 tokens, EOS is token 1 and the context length is 64.
 */
inline std::string write_cycle_model(uint32_t seed, uint32_t cycle_len, bool with_mtp, const char *tag)
{
	std::mt19937 rng(seed);
	constexpr uint32_t V = 48u, D = 32u, NH = 2u, NKV = 1u, HD = 16u;
	constexpr uint32_t NE = 4u, TOPK = 2u, DFF_E = 16u, DFF_S = 16u;
	constexpr uint32_t n_trunk = 2u;
	const uint32_t n_layers = n_trunk + (with_mtp ? 1u : 0u);
	if (cycle_len < 2u || cycle_len > D)
		std::abort();

	MiniGgufWriter w;
	w.add_str("general.architecture", "qwen35moe");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("qwen35moe.vocab_size", V);
	w.add_u32("qwen35moe.context_length", 64u);
	w.add_u32("qwen35moe.embedding_length", D);
	w.add_u32("qwen35moe.block_count", n_layers);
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
	if (with_mtp)
		w.add_u32("qwen35moe.nextn_predict_layers", 1u);
	w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35moe.rope.freq_base", 10000.0f);
	w.add_u32("qwen35moe.rope.dimension_count", HD);

	std::vector<std::string> vocab(V);
	for (uint32_t i = 0u; i < V; i++)
		vocab[i] = "t" + std::to_string(i);
	vocab[1] = "<|im_end|>";
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	/* Strong cycle in dims 0 .. cycle_len - 1 plus a small non-zero residual perturbation. */
	std::vector<float> emb = rvec(rng, V * D, 0.05f);
	std::vector<float> out = rvec(rng, V * D, 0.05f);
	for (uint32_t t = 0u; t < V; t++) {
		const uint32_t c = (t >= 5u && t < 5u + cycle_len) ? (t - 5u) : 0u;
		emb[t * D + c] = 2.0f;
	}
	for (uint32_t k = 0u; k < cycle_len; k++)
		out[(5u + (k + 1u) % cycle_len) * D + k] = 6.0f;

	w.add_f32_tensor("token_embd.weight", {D, V}, emb);
	w.add_f32_tensor("output_norm.weight", {D}, nvec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, out);

	const float s = 0.03f; /* small non-zero layer weights preserve the cycle while making KV matter */
	for (uint32_t l = 0u; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, nvec(rng, D));
		w.add_f32_tensor(p + "post_attention_norm.weight", {D}, nvec(rng, D));
		const bool is_lin = (l < n_trunk) && ((l + 1u) % 2u != 0u);
		if (is_lin) {
			const uint32_t qkv = 48u, ssm_in = 16u, nv = 2u;
			w.add_f32_tensor(p + "attn_qkv.weight", {D, qkv}, rvec(rng, D * qkv, s));
			w.add_f32_tensor(p + "attn_gate.weight", {D, ssm_in}, rvec(rng, D * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, nv}, rvec(rng, D * nv, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, nv}, rvec(rng, D * nv, s));
			w.add_f32_tensor(p + "ssm_conv1d.weight", {4u, qkv}, rvec(rng, 4u * qkv, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {nv}, rvec(rng, nv, 0.1f));
			w.add_f32_tensor(p + "ssm_a", {nv}, {-0.5f, -0.4f});
			w.add_f32_tensor(p + "ssm_norm.weight", {8u}, nvec(rng, 8u));
			w.add_f32_tensor(p + "ssm_out.weight", {ssm_in, D}, rvec(rng, ssm_in * D, s));
		} else {
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, nvec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, nvec(rng, HD));
			w.add_f32_tensor(p + "attn_q.weight", {D, 2u * NH * HD}, rvec(rng, D * 2u * NH * HD, s));
			w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rvec(rng, NH * HD * D, s));
		}
		if (with_mtp && l == n_trunk) {
			/* eh_proj: [2*D, D] -> copy e_norm (first D cols) + 0.15*h_norm (second D cols) */
			std::vector<float> eh(2u * D * D, 0.0f);
			for (uint32_t i = 0u; i < D; i++) {
				eh[i * (2u * D) + i]      = 1.0f;
				eh[i * (2u * D) + D + i]  = 0.15f;
			}
			w.add_f32_tensor(p + "nextn.eh_proj.weight", {2u * D, D}, eh);
			w.add_f32_tensor(p + "nextn.enorm.weight", {D}, nvec(rng, D));
			w.add_f32_tensor(p + "nextn.hnorm.weight", {D}, nvec(rng, D));
			w.add_f32_tensor(p + "nextn.shared_head_norm.weight", {D}, nvec(rng, D));
		}
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rvec(rng, D * NE, 0.25f));
		w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rvec(rng, D * DFF_E * NE, s));
		w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rvec(rng, D * DFF_E * NE, s));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rvec(rng, DFF_E * D * NE, s));
		w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rvec(rng, D, 0.2f));
		w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
		w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
		w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rvec(rng, DFF_S * D, s));
	}

	std::string path = std::string("/tmp/cinder_") + tag + "_" + std::to_string(seed) + "_" +
			   std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

} /* namespace cinder::test_synth */

#endif /* CINDER_TESTS_MINI_GGUF_H */
