/*
 * Cinder Stage 2b.1: tests/test_engine_parity.cpp
 *
 * Offline end-to-end numerical parity & scheduler verification comparing
 * CpuRefBackend against MetalBackend on Apple Silicon (no R9700 required):
 *
 *   1. Synthetic Qwen3 (2-layer FullAttention + QK-norm + NeoX RoPE) across
 *      ALL 6 supported GGUF quant types: F32, F16, BF16, Q8_0, Q4_K, Q6_K.
 *   2. Synthetic Qwen3.5 4-layer hybrid (3 Gated DeltaNet LinearAttention +
 *      1 gated FullAttention with partial rotary_dim + tied embeddings +
 *      post_attention_norm.weight) across:
 *      - SingleCpu vs SingleMetal (exact logits < 1e-3, identical greedy tokens)
 *      - LayerSplit (Cpu[0..2) -> Metal[2..4), wire FP16 & FP32, multi-chunk
 *        4-slot ring prefill)
 *      - PrefillDecode (Cpu prefill -> 4-slot ring hybrid KV+DeltaNet transfer
 *        -> Metal decode, AND reverse Metal prefill -> Cpu decode)
 *      - Speculative (perturbed draft model forcing rejections + exact
 *        DeltaNet snapshot/rollback/replay against Metal target -> 100%
 *        identical greedy tokens & logits to SingleMetal!)
 */

#include "backend.h"
#include "gguf.h"
#include "model_config.h"
#include "scheduler.h"
#include "tokenizer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

static uint16_t f32_to_f16(float f)
{
	uint32_t x;
	std::memcpy(&x, &f, sizeof(x));
	uint32_t sign = (x >> 16) & 0x8000u;
	int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = x & 0x007FFFFFu;
	if (exp <= 0) {
		if (exp < -10)
			return static_cast<uint16_t>(sign);
		mant |= 0x00800000u;
		uint32_t shift = static_cast<uint32_t>(14 - exp);
		uint32_t half = (mant >> shift);
		uint32_t rem  = mant & ((1u << shift) - 1u);
		uint32_t mid  = 1u << (shift - 1u);
		if (rem > mid || (rem == mid && (half & 1u)))
			half++;
		return static_cast<uint16_t>(sign | half);
	}
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
	uint32_t rem  = mant & 0x1FFFu;
	if (rem > 0x1000u || (rem == 0x1000u && (half & 1u)))
		half++;
	return static_cast<uint16_t>(sign | half);
}

static uint16_t f32_to_bf16(float f)
{
	uint32_t x;
	std::memcpy(&x, &f, sizeof(x));
	uint32_t rounding = 0x7FFFu + ((x >> 16) & 1u);
	return static_cast<uint16_t>((x + rounding) >> 16);
}

/* Pack FP32 matrix [rows, cols] (GGML dims[0]=cols, dims[1]=rows) into any GgmlType. */
static std::vector<uint8_t> quantize_matrix(const std::vector<float> &src,
					    uint32_t cols,
					    uint32_t rows,
					    GgmlType type)
{
	size_t row_bytes = ggml_row_nbytes(type, cols);
	std::vector<uint8_t> out(row_bytes * rows, 0);

	for (uint32_t r = 0; r < rows; r++) {
		const float *row = src.data() + static_cast<size_t>(r) * cols;
		uint8_t *dst = out.data() + static_cast<size_t>(r) * row_bytes;

		switch (type) {
		case GgmlType::F32:
			std::memcpy(dst, row, cols * sizeof(float));
			break;

		case GgmlType::F16: {
			uint16_t *p = reinterpret_cast<uint16_t *>(dst);
			for (uint32_t c = 0; c < cols; c++)
				p[c] = f32_to_f16(row[c]);
			break;
		}

		case GgmlType::BF16: {
			uint16_t *p = reinterpret_cast<uint16_t *>(dst);
			for (uint32_t c = 0; c < cols; c++)
				p[c] = f32_to_bf16(row[c]);
			break;
		}

		case GgmlType::Q8_0: {
			uint32_t nb = cols / 32;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 32;
				float amax = 0.0f;
				for (int i = 0; i < 32; i++)
					amax = std::max(amax, std::fabs(x[i]));
				float d = amax / 127.0f;
				float id = d > 0.0f ? (1.0f / d) : 0.0f;
				uint8_t *blk = dst + b * 34;
				uint16_t dh = f32_to_f16(d);
				std::memcpy(blk, &dh, 2);
				for (int i = 0; i < 32; i++) {
					int q = static_cast<int>(std::lround(x[i] * id));
					q = std::max(-127, std::min(127, q));
					blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
				}
			}
			break;
		}

		case GgmlType::Q4_K: {
			uint32_t nb = cols / 256;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 256;
				uint8_t *blk = dst + b * 144;

				float sb_scale[8];
				float sb_min[8];
				float max_sc = 0.0f;
				float max_mn = 0.0f;

				for (int sb = 0; sb < 8; sb++) {
					const float *xs = x + sb * 32;
					float vmin = xs[0], vmax = xs[0];
					for (int i = 1; i < 32; i++) {
						vmin = std::min(vmin, xs[i]);
						vmax = std::max(vmax, xs[i]);
					}
					float m = vmin < 0.0f ? -vmin : 0.0f;
					float s = (vmax + m) / 15.0f;
					sb_scale[sb] = s;
					sb_min[sb]   = m;
					max_sc = std::max(max_sc, s);
					max_mn = std::max(max_mn, m);
				}

				float d    = max_sc / 63.0f;
				float dmin = max_mn / 63.0f;
				uint16_t dh    = f32_to_f16(d);
				uint16_t dminh = f32_to_f16(dmin);
				std::memcpy(blk + 0, &dh, 2);
				std::memcpy(blk + 2, &dminh, 2);

				uint8_t qsc[8], qmn[8];
				for (int sb = 0; sb < 8; sb++) {
					qsc[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, d > 0.0f ? static_cast<int>(std::lround(sb_scale[sb] / d)) : 0)));
					qmn[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, dmin > 0.0f ? static_cast<int>(std::lround(sb_min[sb] / dmin)) : 0)));
				}

				/* Pack 8 6-bit scales + 8 6-bit mins into 12 bytes matching get_scale_min_k4 */
				uint8_t *sc = blk + 4;
				std::memset(sc, 0, 12);
				for (int j = 0; j < 4; j++) {
					sc[j]     = (qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6);
					sc[j + 4] = (qmn[j] & 63) | ((qmn[j + 4] >> 4) << 6);
					sc[j + 8] = (qsc[j + 4] & 0xF) | ((qmn[j + 4] & 0xF) << 4);
				}

				uint8_t *qs = blk + 16;
				for (int j = 0; j < 4; j++) {
					float d1 = d * qsc[2 * j];
					float m1 = dmin * qmn[2 * j];
					float d2 = d * qsc[2 * j + 1];
					float m2 = dmin * qmn[2 * j + 1];
					const float *x1 = x + (2 * j) * 32;
					const float *x2 = x + (2 * j + 1) * 32;
					for (int l = 0; l < 32; l++) {
						int q1 = d1 > 0.0f ? static_cast<int>(std::lround((x1[l] + m1) / d1)) : 0;
						int q2 = d2 > 0.0f ? static_cast<int>(std::lround((x2[l] + m2) / d2)) : 0;
						q1 = std::max(0, std::min(15, q1));
						q2 = std::max(0, std::min(15, q2));
						qs[j * 32 + l] = static_cast<uint8_t>((q1 & 0xF) | ((q2 & 0xF) << 4));
					}
				}
			}
			break;
		}

		case GgmlType::Q5_K: {
			uint32_t nb = cols / 256;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 256;
				uint8_t *blk = dst + b * 176;
				std::memset(blk, 0, 176);

				float sb_scale[8];
				float sb_min[8];
				float max_sc = 0.0f;
				float max_mn = 0.0f;

				for (int sb = 0; sb < 8; sb++) {
					const float *xs = x + sb * 32;
					float vmin = xs[0], vmax = xs[0];
					for (int i = 1; i < 32; i++) {
						vmin = std::min(vmin, xs[i]);
						vmax = std::max(vmax, xs[i]);
					}
					float m = vmin < 0.0f ? -vmin : 0.0f;
					float s = (vmax + m) / 31.0f;
					sb_scale[sb] = s;
					sb_min[sb]   = m;
					max_sc = std::max(max_sc, s);
					max_mn = std::max(max_mn, m);
				}

				float d    = max_sc / 63.0f;
				float dmin = max_mn / 63.0f;
				uint16_t dh    = f32_to_f16(d);
				uint16_t dminh = f32_to_f16(dmin);
				std::memcpy(blk + 0, &dh, 2);
				std::memcpy(blk + 2, &dminh, 2);

				uint8_t qsc[8], qmn[8];
				for (int sb = 0; sb < 8; sb++) {
					qsc[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, d > 0.0f ? static_cast<int>(std::lround(sb_scale[sb] / d)) : 0)));
					qmn[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, dmin > 0.0f ? static_cast<int>(std::lround(sb_min[sb] / dmin)) : 0)));
				}

				uint8_t *sc = blk + 4;
				for (int j = 0; j < 4; j++) {
					sc[j]     = (qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6);
					sc[j + 4] = (qmn[j] & 63) | ((qmn[j + 4] >> 4) << 6);
					sc[j + 8] = (qsc[j + 4] & 0xF) | ((qmn[j + 4] & 0xF) << 4);
				}

				uint8_t *qh = blk + 16;
				uint8_t *qs = blk + 48;
				uint8_t u1 = 1u, u2 = 2u;
				for (int j = 0; j < 4; j++) {
					float d1 = d * qsc[2 * j];
					float m1 = dmin * qmn[2 * j];
					float d2 = d * qsc[2 * j + 1];
					float m2 = dmin * qmn[2 * j + 1];
					const float *x1 = x + (2 * j) * 32;
					const float *x2 = x + (2 * j + 1) * 32;
					for (int l = 0; l < 32; l++) {
						int q1 = d1 > 0.0f ? static_cast<int>(std::lround((x1[l] + m1) / d1)) : 0;
						int q2 = d2 > 0.0f ? static_cast<int>(std::lround((x2[l] + m2) / d2)) : 0;
						q1 = std::max(0, std::min(31, q1));
						q2 = std::max(0, std::min(31, q2));
						if (q1 >= 16) {
							qh[l] |= u1;
							q1 -= 16;
						}
						if (q2 >= 16) {
							qh[l] |= u2;
							q2 -= 16;
						}
						qs[j * 32 + l] = static_cast<uint8_t>((q1 & 0xF) | ((q2 & 0xF) << 4));
					}
					u1 <<= 2;
					u2 <<= 2;
				}
			}
			break;
		}

		case GgmlType::Q6_K: {
			uint32_t nb = cols / 256;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 256;
				uint8_t *blk = dst + b * 210;
				uint8_t *ql = blk;
				uint8_t *qh = blk + 128;
				int8_t  *sc = reinterpret_cast<int8_t *>(blk + 192);
				std::memset(blk, 0, 210);

				float sb_d[16];
				float max_d = 0.0f;
				for (int sb = 0; sb < 16; sb++) {
					float amax = 0.0f;
					for (int i = 0; i < 16; i++)
						amax = std::max(amax, std::fabs(x[sb * 16 + i]));
					sb_d[sb] = amax / 31.0f;
					max_d = std::max(max_d, sb_d[sb]);
				}
				float d = max_d / 127.0f;
				uint16_t dh = f32_to_f16(d);
				std::memcpy(blk + 208, &dh, 2);

				uint8_t q[256];
				for (int sb = 0; sb < 16; sb++) {
					int isc = d > 0.0f ? static_cast<int>(std::lround(sb_d[sb] / d)) : 0;
					isc = std::max(-127, std::min(127, isc));
					sc[sb] = static_cast<int8_t>(isc);
					float eff_d = d * static_cast<float>(isc);
					for (int i = 0; i < 16; i++) {
						int v = eff_d != 0.0f ? static_cast<int>(std::lround(x[sb * 16 + i] / eff_d)) : 0;
						v = std::max(-32, std::min(31, v));
						q[sb * 16 + i] = static_cast<uint8_t>(v + 32);
					}
				}

				for (int half = 0; half < 2; half++) {
					const uint8_t *qp = q + half * 128;
					uint8_t *qlp = ql + half * 64;
					uint8_t *qhp = qh + half * 32;
					for (int l = 0; l < 32; l++) {
						uint8_t q1 = qp[l + 0];
						uint8_t q2 = qp[l + 32];
						uint8_t q3 = qp[l + 64];
						uint8_t q4 = qp[l + 96];
						qlp[l +  0] = static_cast<uint8_t>((q1 & 0xF) | ((q3 & 0xF) << 4));
						qlp[l + 32] = static_cast<uint8_t>((q2 & 0xF) | ((q4 & 0xF) << 4));
						qhp[l] = static_cast<uint8_t>(
							((q1 >> 4) & 3) |
							(((q2 >> 4) & 3) << 2) |
							(((q3 >> 4) & 3) << 4) |
							(((q4 >> 4) & 3) << 6));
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

class SyntheticGgufWriter {
public:
	struct Kv {
		std::string key;
		GgufValType type;
		uint32_t    u32 = 0;
		float       f32 = 0.0f;
		std::string str;
		std::vector<std::string> str_arr;
	};
	struct Tensor {
		std::string name;
		GgmlType    type;
		std::vector<uint64_t> dims;
		std::vector<uint8_t>  bytes;
	};

	void add_string(const std::string &k, const std::string &v)
	{
		Kv kv;
		kv.key  = k;
		kv.type = GgufValType::String;
		kv.str  = v;
		kvs_.push_back(std::move(kv));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv kv;
		kv.key  = k;
		kv.type = GgufValType::Uint32;
		kv.u32  = v;
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv kv;
		kv.key  = k;
		kv.type = GgufValType::Float32;
		kv.f32  = v;
		kvs_.push_back(std::move(kv));
	}
	void add_string_array(const std::string &k, const std::vector<std::string> &v)
	{
		Kv kv;
		kv.key     = k;
		kv.type    = GgufValType::Array;
		kv.str_arr = v;
		kvs_.push_back(std::move(kv));
	}

	void add_tensor_f32(const std::string &name,
			    const std::vector<uint64_t> &dims,
			    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.type = GgmlType::F32;
		t.dims = dims;
		t.bytes.resize(vals.size() * sizeof(float));
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
		tensors_.push_back(std::move(t));
	}

	void add_matrix_quant(const std::string &name,
			      uint32_t cols,
			      uint32_t rows,
			      GgmlType type,
			      const std::vector<float> &vals)
	{
		Tensor t;
		t.name  = name;
		t.type  = type;
		t.dims  = {cols, rows};
		t.bytes = quantize_matrix(vals, cols, rows, type);
		tensors_.push_back(std::move(t));
	}

	bool write(const std::string &path) const
	{
		std::vector<uint8_t> buf;
		auto put_u32 = [&](uint32_t v) {
			uint8_t b[4];
			std::memcpy(b, &v, 4);
			buf.insert(buf.end(), b, b + 4);
		};
		auto put_u64 = [&](uint64_t v) {
			uint8_t b[8];
			std::memcpy(b, &v, 8);
			buf.insert(buf.end(), b, b + 8);
		};
		auto put_f32 = [&](float v) {
			uint8_t b[4];
			std::memcpy(b, &v, 4);
			buf.insert(buf.end(), b, b + 4);
		};
		auto put_str = [&](const std::string &s) {
			put_u64(s.size());
			buf.insert(buf.end(), s.begin(), s.end());
		};

		put_u32(0x46554747u); /* GGUF */
		put_u32(3u);          /* v3 */
		put_u64(tensors_.size());
		put_u64(kvs_.size());

		for (const auto &kv : kvs_) {
			put_str(kv.key);
			put_u32(static_cast<uint32_t>(kv.type));
			switch (kv.type) {
			case GgufValType::String:
				put_str(kv.str);
				break;
			case GgufValType::Uint32:
				put_u32(kv.u32);
				break;
			case GgufValType::Float32:
				put_f32(kv.f32);
				break;
			case GgufValType::Array:
				put_u32(static_cast<uint32_t>(GgufValType::String));
				put_u64(kv.str_arr.size());
				for (const auto &s : kv.str_arr)
					put_str(s);
				break;
			default:
				return false;
			}
		}

		const size_t align = 32;
		auto align_up = [&](size_t x) { return (x + align - 1) & ~(align - 1); };

		size_t rel_off = 0;
		std::vector<size_t> rel_offsets;
		for (const auto &t : tensors_) {
			rel_off = align_up(rel_off);
			rel_offsets.push_back(rel_off);
			put_str(t.name);
			put_u32(static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				put_u64(d);
			put_u32(static_cast<uint32_t>(t.type));
			put_u64(rel_off);
			rel_off += t.bytes.size();
		}

		size_t data_base = align_up(buf.size());
		buf.resize(data_base, 0);

		for (size_t i = 0; i < tensors_.size(); i++) {
			size_t target = data_base + rel_offsets[i];
			if (buf.size() < target)
				buf.resize(target, 0);
			buf.insert(buf.end(), tensors_[i].bytes.begin(), tensors_[i].bytes.end());
		}

		std::ofstream ofs(path, std::ios::binary);
		if (!ofs)
			return false;
		ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
		return ofs.good();
	}

private:
	std::vector<Kv>     kvs_;
	std::vector<Tensor> tensors_;
};

static std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = dist(rng);
	return v;
}

static std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.8f, 1.2f);
	std::vector<float> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = dist(rng);
	return v;
}

static std::vector<std::string> make_vocab(uint32_t vocab_size)
{
	std::vector<std::string> tok(vocab_size);
	for (uint32_t i = 0; i < vocab_size; i++)
		tok[i] = "t" + std::to_string(i);
	tok[0] = "<|endoftext|>";
	tok[1] = "<|im_end|>";
	return tok;
}

static std::string write_synthetic_qwen3(GgmlType qtype, uint32_t seed)
{
	const uint32_t vocab     = 64;
	const uint32_t n_layers  = 2;
	const uint32_t d_model   = 256;
	const uint32_t d_ff      = 256;
	const uint32_t n_heads   = 4;
	const uint32_t n_kv      = 2;
	const uint32_t head_dim  = 64;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", "qwen3");
	w.add_u32("qwen3.block_count", n_layers);
	w.add_u32("qwen3.embedding_length", d_model);
	w.add_u32("qwen3.feed_forward_length", d_ff);
	w.add_u32("qwen3.attention.head_count", n_heads);
	w.add_u32("qwen3.attention.head_count_kv", n_kv);
	w.add_u32("qwen3.attention.key_length", head_dim);
	w.add_u32("qwen3.context_length", 512);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 1000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, 0.25f));
	w.add_tensor_f32("output_norm.weight", {d_model}, norm_vec(rng, d_model));
	w.add_matrix_quant("output.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, s));

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "ffn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "attn_q_norm.weight", {head_dim}, norm_vec(rng, head_dim));
		w.add_tensor_f32(p + "attn_k_norm.weight", {head_dim}, norm_vec(rng, head_dim));

		w.add_matrix_quant(p + "attn_q.weight", d_model, n_heads * head_dim, qtype, rand_vec(rng, d_model * n_heads * head_dim, s));
		w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, qtype, rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, qtype, rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, qtype, rand_vec(rng, n_heads * head_dim * d_model, s));

		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, qtype, rand_vec(rng, d_ff * d_model, s));
	}

	std::string path = "/tmp/cinder_parity_qwen3_" + std::to_string(getpid()) + "_" +
			   std::to_string(static_cast<uint32_t>(qtype)) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

static std::string write_synthetic_qwen35(GgmlType qtype, uint32_t seed, bool flip_head = false)
{
	const uint32_t vocab        = 64;
	const uint32_t n_layers     = 4; /* layers 0,1,2 = LinearAttention, layer 3 = FullAttention */
	const uint32_t d_model      = 256;
	const uint32_t d_ff         = 256;
	const uint32_t n_heads      = 4;
	const uint32_t n_kv         = 2;
	const uint32_t head_dim     = 64;
	const uint32_t rotary_dim   = 32; /* partial RoPE */
	const uint32_t conv_k       = 4;
	const uint32_t ssm_kh       = 2;
	const uint32_t ssm_vh       = 4;
	const uint32_t ssm_kd       = 64;
	const uint32_t ssm_vd       = 64;
	const uint32_t ssm_inner    = ssm_vh * ssm_vd;                    /* 256 */
	const uint32_t ssm_qkv_dim  = 2 * ssm_kh * ssm_kd + ssm_inner;    /* 512 */

	std::mt19937 rng(seed);

	SyntheticGgufWriter w;
	w.add_string("general.architecture", "qwen35");
	w.add_u32("qwen35.block_count", n_layers);
	w.add_u32("qwen35.embedding_length", d_model);
	w.add_u32("qwen35.feed_forward_length", d_ff);
	w.add_u32("qwen35.attention.head_count", n_heads);
	w.add_u32("qwen35.attention.head_count_kv", n_kv);
	w.add_u32("qwen35.attention.key_length", head_dim);
	w.add_u32("qwen35.rope.dimension_count", rotary_dim);
	w.add_u32("qwen35.full_attention_interval", 4);
	w.add_u32("qwen35.ssm.conv_kernel", conv_k);
	w.add_u32("qwen35.ssm.state_size", ssm_kd);
	w.add_u32("qwen35.ssm.group_count", ssm_kh);
	w.add_u32("qwen35.ssm.time_step_rank", ssm_vh);
	w.add_u32("qwen35.ssm.inner_size", ssm_inner);
	w.add_u32("qwen35.context_length", 512);
	w.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35.rope.freq_base", 10000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	/* Tied embeddings (no output.weight); scale up projections slightly so tokens evolve naturally */
	w.add_matrix_quant("token_embd.weight", d_model, vocab, qtype,
			   rand_vec(rng, d_model * vocab, 0.30f));
	auto out_norm = norm_vec(rng, d_model);
	if (flip_head) {
		for (float &x : out_norm)
			x = -x;
	}
	w.add_tensor_f32("output_norm.weight", {d_model}, out_norm);

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		/* Use post_attention_norm.weight just like real Qwen3.5 GGUFs */
		w.add_tensor_f32(p + "post_attention_norm.weight", {d_model}, norm_vec(rng, d_model));

		if (l < 3) {
			/* LinearAttention (Gated DeltaNet) */
			w.add_matrix_quant(p + "attn_qkv.weight", d_model, ssm_qkv_dim, qtype,
					   rand_vec(rng, d_model * ssm_qkv_dim, s));
			w.add_matrix_quant(p + "attn_gate.weight", d_model, ssm_inner, qtype,
					   rand_vec(rng, d_model * ssm_inner, s));
			w.add_matrix_quant(p + "ssm_alpha.weight", d_model, ssm_vh, GgmlType::F32,
					   rand_vec(rng, d_model * ssm_vh, s));
			w.add_matrix_quant(p + "ssm_beta.weight", d_model, ssm_vh, GgmlType::F32,
					   rand_vec(rng, d_model * ssm_vh, s));
			w.add_tensor_f32(p + "ssm_dt.bias", {ssm_vh}, rand_vec(rng, ssm_vh, 0.2f));
			/* Negative decay multipliers like real Qwen3.5 (-exp(A_log)) */
			std::vector<float> ssm_a(ssm_vh);
			for (uint32_t h = 0; h < ssm_vh; h++)
				ssm_a[h] = -0.35f - 0.15f * static_cast<float>(h);
			w.add_tensor_f32(p + "ssm_a", {ssm_vh}, ssm_a);
			w.add_tensor_f32(p + "ssm_conv1d.weight", {conv_k, ssm_qkv_dim},
					 rand_vec(rng, conv_k * ssm_qkv_dim, 0.3f));
			w.add_tensor_f32(p + "ssm_norm.weight", {ssm_vd}, norm_vec(rng, ssm_vd));
			w.add_matrix_quant(p + "ssm_out.weight", ssm_inner, d_model, qtype,
					   rand_vec(rng, ssm_inner * d_model, s * 2.5f));
		} else {
			/* FullAttention with gated Q projection (2 * n_heads * head_dim) + QK norm */
			w.add_tensor_f32(p + "attn_q_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_tensor_f32(p + "attn_k_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_matrix_quant(p + "attn_q.weight", d_model, 2 * n_heads * head_dim, qtype,
					   rand_vec(rng, d_model * 2 * n_heads * head_dim, s));
			w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, qtype,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, qtype,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, qtype,
					   rand_vec(rng, n_heads * head_dim * d_model, s * 2.5f));
		}

		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, qtype, rand_vec(rng, d_ff * d_model, s * 2.5f));
	}

	std::string path = "/tmp/cinder_parity_qwen35_" + std::to_string(getpid()) + "_" +
			   std::to_string(static_cast<uint32_t>(qtype)) + "_" +
			   (flip_head ? "draft" : "target") + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

static float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return std::numeric_limits<float>::infinity();
	float m = 0.0f;
	for (size_t i = 0; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return std::numeric_limits<float>::infinity();
		m = std::max(m, std::fabs(a[i] - b[i]));
	}
	return m;
}

static bool tokens_equal(const std::vector<int32_t> &a, const std::vector<int32_t> &b)
{
	return a == b;
}

static const char *qtype_name(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:  return "F32";
	case GgmlType::F16:  return "F16";
	case GgmlType::BF16: return "BF16";
	case GgmlType::Q8_0: return "Q8_0";
	case GgmlType::Q4_K: return "Q4_K";
	case GgmlType::Q5_K: return "Q5_K";
	case GgmlType::Q6_K: return "Q6_K";
	default:             return "UNKNOWN";
	}
}

static void fail(const std::string &msg)
{
	std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
	std::exit(1);
}

static void run_engine_or_fail(const EngineOptions &opts,
			       const std::vector<int32_t> &prompt,
			       RunStats &stats,
			       const std::string &label)
{
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(opts, &err);
	if (rc != 0)
		fail(label + " init failed (" + std::to_string(rc) + "): " + err);
	rc = eng.generate(prompt, opts.max_tokens, stats, nullptr, &err);
	if (rc != 0)
		fail(label + " generate failed (" + std::to_string(rc) + "): " + err);
	eng.shutdown();
}

static void test_qwen3_all_quants()
{
	const GgmlType types[] = {
		GgmlType::F32,
		GgmlType::F16,
		GgmlType::BF16,
		GgmlType::Q8_0,
		GgmlType::Q4_K,
		GgmlType::Q5_K,
		GgmlType::Q6_K,
	};
	const std::vector<int32_t> prompt = {5, 12, 23, 7, 41};

	for (GgmlType qt : types) {
		std::string path = write_synthetic_qwen3(qt, 100u + static_cast<uint32_t>(qt));

		EngineOptions cpu_opts;
		cpu_opts.mode        = ExecMode::SingleCpu;
		cpu_opts.model_path  = path;
		cpu_opts.context_len = 128;
		cpu_opts.max_tokens  = 6;
		cpu_opts.temperature = 0.0f;
		cpu_opts.dump_logits = true;

		EngineOptions mtl_opts = cpu_opts;
		mtl_opts.mode          = ExecMode::SingleMetal;

		RunStats cpu_st, mtl_st;
		run_engine_or_fail(cpu_opts, prompt, cpu_st, std::string("qwen3 cpu ") + qtype_name(qt));
		run_engine_or_fail(mtl_opts, prompt, mtl_st, std::string("qwen3 metal ") + qtype_name(qt));

		unlink(path.c_str());

		float err = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
		std::printf("[PASS] qwen3 %-4s Cpu vs Metal: max_logit_err=%.3e tokens_match=%d\n",
			    qtype_name(qt), err, tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids) ? 1 : 0);
		if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids))
			fail(std::string("qwen3 ") + qtype_name(qt) + " greedy token mismatch");
		if (err >= 1e-3f)
			fail(std::string("qwen3 ") + qtype_name(qt) + " logit error too large: " + std::to_string(err));
	}
}

static void test_qwen35_hybrid_all_modes()
{
	std::string target_path = write_synthetic_qwen35(GgmlType::Q4_K, 777u, false);
	/* Head-flipped drafter guarantees draft/target disagreements to stress DeltaNet rollback */
	std::string draft_path  = write_synthetic_qwen35(GgmlType::Q4_K, 777u, true);

	const std::vector<int32_t> prompt = {3, 17, 29, 8, 52, 11, 44};

	/* 1. SingleCpu vs SingleMetal */
	EngineOptions base;
	base.model_path    = target_path;
	base.context_len   = 128;
	base.max_tokens    = 8;
	base.prefill_chunk = 3; /* multi-chunk prefill */
	base.temperature   = 0.0f;
	base.dump_logits   = true;

	EngineOptions cpu_opts = base;
	cpu_opts.mode = ExecMode::SingleCpu;

	EngineOptions mtl_opts = base;
	mtl_opts.mode = ExecMode::SingleMetal;

	RunStats cpu_st, mtl_st;
	run_engine_or_fail(cpu_opts, prompt, cpu_st, "qwen35 SingleCpu");
	run_engine_or_fail(mtl_opts, prompt, mtl_st, "qwen35 SingleMetal");

	float err_single = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
	std::printf("[PASS] qwen35 SingleCpu vs SingleMetal: max_logit_err=%.3e gen=%u\n",
		    err_single, mtl_st.generated_tokens);
	if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids))
		fail("qwen35 SingleCpu vs SingleMetal token mismatch");
	if (err_single >= 1e-3f)
		fail("qwen35 SingleCpu vs SingleMetal logit error: " + std::to_string(err_single));

	/* 2. LayerSplit (Cpu[0..2) -> Metal[2..4), wire FP32 & FP16, multi-chunk ring) */
	for (bool wire_f32 : {true, false}) {
		EngineOptions ls = base;
		ls.mode        = ExecMode::LayerSplit;
		ls.split_layer = 2;
		ls.first_gpu   = GpuChoice::Cpu;
		ls.second_gpu  = GpuChoice::Metal;
		ls.wire_f32    = wire_f32;

		RunStats ls_st;
		run_engine_or_fail(ls, prompt, ls_st, wire_f32 ? "qwen35 LayerSplit(f32)" : "qwen35 LayerSplit(f16)");

		float err_ls = max_abs_diff(mtl_st.last_logits, ls_st.last_logits);
		float tol    = wire_f32 ? 1e-3f : 5e-3f;
		std::printf("[PASS] qwen35 LayerSplit(%s): max_logit_err=%.3e handoffs=%llu zero_copy=%d\n",
			    wire_f32 ? "f32" : "f16", err_ls,
			    static_cast<unsigned long long>(ls_st.handoff_count),
			    ls_st.shared_zero_copy ? 1 : 0);
		if (!tokens_equal(mtl_st.generated_ids, ls_st.generated_ids))
			fail("qwen35 LayerSplit token mismatch");
		if (err_ls >= tol)
			fail("qwen35 LayerSplit logit error: " + std::to_string(err_ls));
		if (ls_st.handoff_count == 0)
			fail("qwen35 LayerSplit expected handoff_count > 0");
	}

	/* 3. PrefillDecode (both directions: Cpu->Metal and Metal->Cpu, single-chunk overlapped & multi-chunk) */
	for (int dir = 0; dir < 2; dir++) {
		EngineOptions pd = base;
		pd.mode          = ExecMode::PrefillDecode;
		pd.prefill_gpu   = (dir == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
		pd.decode_gpu    = (dir == 0) ? GpuChoice::Metal : GpuChoice::Cpu;
		pd.prefill_chunk = (dir == 0) ? 16 : 3; /* dir 0 tests overlapped layer streaming; dir 1 tests chunked */

		RunStats pd_st;
		run_engine_or_fail(pd, prompt, pd_st, dir == 0 ? "qwen35 PD(Cpu->Metal)" : "qwen35 PD(Metal->Cpu)");

		float err_pd = max_abs_diff(mtl_st.last_logits, pd_st.last_logits);
		std::printf("[PASS] qwen35 PrefillDecode(%s): max_logit_err=%.3e state_bytes=%zu\n",
			    dir == 0 ? "Cpu->Metal" : "Metal->Cpu", err_pd, pd_st.state_transfer_bytes);
		if (!tokens_equal(mtl_st.generated_ids, pd_st.generated_ids))
			fail("qwen35 PrefillDecode token mismatch");
		if (err_pd >= 1e-3f)
			fail("qwen35 PrefillDecode logit error: " + std::to_string(err_pd));
		if (pd_st.state_transfer_bytes == 0)
			fail("qwen35 PrefillDecode expected state_transfer_bytes > 0");
	}

	/* 4. Speculative (perturbed Cpu drafter -> Metal target on hybrid Qwen3.5 with DeltaNet rollback!) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_model_path = draft_path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = GpuChoice::Metal;
		sp.draft_tokens     = 4;

		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen35 Speculative(perturbed)");

		float err_sp = max_abs_diff(mtl_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen35 Speculative(perturbed): max_logit_err=%.3e drafted=%llu accepted=%llu rounds=%llu\n",
			    err_sp,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted),
			    static_cast<unsigned long long>(sp_st.spec_rounds));
		if (!tokens_equal(mtl_st.generated_ids, sp_st.generated_ids))
			fail("qwen35 Speculative(perturbed) token mismatch vs SingleMetal");
		if (err_sp >= 1e-3f)
			fail("qwen35 Speculative(perturbed) logit mismatch: " + std::to_string(err_sp));
		if (sp_st.spec_drafted == 0 || sp_st.spec_rounds == 0)
			fail("qwen35 Speculative expected drafted > 0 and rounds > 0");
		if (sp_st.spec_accepted >= sp_st.spec_drafted)
			fail("qwen35 Speculative(perturbed) expected at least one forced rejection to test DeltaNet rollback");
	}

	/* 5. Speculative (identical drafter -> 100% acceptance path + bonus token!) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_model_path = target_path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = GpuChoice::Metal;
		sp.draft_tokens     = 3;

		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen35 Speculative(exact)");

		float err_sp = max_abs_diff(mtl_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen35 Speculative(exact): max_logit_err=%.3e drafted=%llu accepted=%llu (%.0f%%)\n",
			    err_sp,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted),
			    sp_st.spec_accept_rate() * 100.0);
		if (!tokens_equal(mtl_st.generated_ids, sp_st.generated_ids))
			fail("qwen35 Speculative(exact) token mismatch vs SingleMetal");
		if (sp_st.spec_accepted != sp_st.spec_drafted)
			fail("qwen35 Speculative(exact) expected 100% draft acceptance");
		if (err_sp >= 1e-3f)
			fail("qwen35 Speculative(exact) logit mismatch: " + std::to_string(err_sp));
	}

	unlink(target_path.c_str());
	unlink(draft_path.c_str());
}

} /* namespace */

int main()
{
	test_qwen3_all_quants();
	test_qwen35_hybrid_all_modes();
	std::printf("test_engine_parity: ALL TESTS PASSED\n");
	return 0;
}
