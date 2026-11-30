/*
 * Cinder Stage 2b.1: tests/test_engine_parity.cpp
 *
 * Offline end-to-end numerical parity & scheduler verification comparing
 * CpuRefBackend against MetalBackend on Apple Silicon (no R9700 required):
 *
 *   1. Synthetic Qwen3 (2-layer FullAttention + QK-norm + NeoX RoPE) across
 *      ALL 7 supported GGUF quant types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K.
 *   2. Synthetic Llama (interleaved RoPE) & Qwen2 (QKV biases + invalid bias check).
 *   3. Synthetic Qwen3.5 4-layer hybrid (3 Gated DeltaNet LinearAttention +
 *      1 gated FullAttention with partial rotary_dim + tied embeddings +
 *      post_attention_norm.weight) across:
 *      - SingleCpu vs SingleMetal (exact logits < 1e-3, identical greedy tokens)
 *      - LayerSplit (wire FP16 & FP32, multi-chunk 4-slot ring, force_staged)
 *      - PrefillDecode (both directions, overlapped & chunked, force_staged)
 *      - Speculative (forced rejection + DeltaNet rollback, 100% acceptance,
 *        partial acceptance, stochastic Leviathan sampling, K==0 fallback,
 *        EOS mid-round, multi-call generate() reuse)
 *   4. Hardening & telemetry invariants (CpuRef overflow/states_ guards,
 *      Metal unaligned blit check, RunStats::decode_tok_s()).
 *
 * Pass --cpu-only for pure CPU+scheduler ASan/UBSan execution.
 */

#include "backend.h"
#include "ggml_dequant.h"
#include "gguf.h"
#include "model_config.h"
#include "scheduler.h"
#include "tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

bool g_cpu_only = false;

struct ScopedFile {
	std::string path;
	explicit ScopedFile(std::string p) : path(std::move(p)) {}
	~ScopedFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
	ScopedFile(const ScopedFile &) = delete;
	ScopedFile &operator=(const ScopedFile &) = delete;
	ScopedFile(ScopedFile &&o) noexcept : path(std::move(o.path)) { o.path.clear(); }
};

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

static std::string next_temp_gguf_path(const std::string &tag)
{
	static uint64_t seq = 0;
	return "/tmp/cinder_parity_" + tag + "_" + std::to_string(getpid()) + "_" +
	       std::to_string(++seq) + ".gguf";
}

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

	std::string path = next_temp_gguf_path("qwen3_" + std::to_string(static_cast<uint32_t>(qtype)));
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

	std::string path = next_temp_gguf_path(
		"qwen35_" + std::to_string(static_cast<uint32_t>(qtype)) + "_" +
		(flip_head ? "draft" : "target"));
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
	throw std::runtime_error(msg);
}

static std::string write_synthetic_llama_or_qwen2(const std::string &arch,
						  GgmlType qtype,
						  uint32_t seed,
						  bool add_qkv_bias,
						  bool bad_bias_len = false,
						  int32_t eos_token = 1)
{
	const uint32_t vocab    = 64;
	const uint32_t n_layers = 2;
	const uint32_t d_model  = 128;
	const uint32_t d_ff     = 128;
	const uint32_t n_heads  = 4;
	const uint32_t n_kv     = 2;
	const uint32_t head_dim = 32;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", arch);
	w.add_u32(arch + ".block_count", n_layers);
	w.add_u32(arch + ".embedding_length", d_model);
	w.add_u32(arch + ".feed_forward_length", d_ff);
	w.add_u32(arch + ".attention.head_count", n_heads);
	w.add_u32(arch + ".attention.head_count_kv", n_kv);
	w.add_u32(arch + ".attention.key_length", head_dim);
	w.add_u32(arch + ".context_length", 256);
	w.add_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(arch + ".rope.freq_base", 10000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(eos_token));

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, 0.25f));
	w.add_tensor_f32("output_norm.weight", {d_model}, norm_vec(rng, d_model));
	w.add_matrix_quant("output.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, s));

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "ffn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_matrix_quant(p + "attn_q.weight", d_model, n_heads * head_dim, qtype,
				   rand_vec(rng, d_model * n_heads * head_dim, s));
		w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, qtype,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, qtype,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, qtype,
				   rand_vec(rng, n_heads * head_dim * d_model, s));
		if (add_qkv_bias) {
			const uint32_t q_b_len = bad_bias_len ? (n_heads * head_dim - 1u) : (n_heads * head_dim);
			w.add_tensor_f32(p + "attn_q.bias", {q_b_len}, rand_vec(rng, q_b_len, 0.2f));
			w.add_tensor_f32(p + "attn_k.bias", {n_kv * head_dim}, rand_vec(rng, n_kv * head_dim, 0.2f));
			w.add_tensor_f32(p + "attn_v.bias", {n_kv * head_dim}, rand_vec(rng, n_kv * head_dim, 0.2f));
			w.add_tensor_f32(p + "attn_output.bias", {d_model}, rand_vec(rng, d_model, 0.1f));
		}
		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, qtype, rand_vec(rng, d_ff * d_model, s));
	}

	std::string path = next_temp_gguf_path(
		arch + "_" + std::to_string(seed) + (bad_bias_len ? "_badbias" : "") +
		"_eos" + std::to_string(eos_token));
	if (!w.write(path))
		fail("failed writing synthetic GGUF: " + path);
	return path;
}

/* Synthetic Llama model with odd (n_kv * head_dim == 3) so odd-length FP16 KV slices
 * are not 4-byte aligned (half_bytes = 3 * n_tokens * 2), exercising MetalBackend's
 * unaligned transfer_layer_state() fallback in both zero-copy and staged modes. */
static std::string write_synthetic_odd_kv_llama(uint32_t seed)
{
	const uint32_t vocab      = 32;
	const uint32_t n_layers   = 2;
	const uint32_t d_model    = 32;
	const uint32_t d_ff       = 32;
	const uint32_t n_heads    = 2;
	const uint32_t n_kv       = 1;
	const uint32_t head_dim   = 3;
	const uint32_t rotary_dim = 2;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", "llama");
	w.add_u32("llama.block_count", n_layers);
	w.add_u32("llama.embedding_length", d_model);
	w.add_u32("llama.feed_forward_length", d_ff);
	w.add_u32("llama.attention.head_count", n_heads);
	w.add_u32("llama.attention.head_count_kv", n_kv);
	w.add_u32("llama.attention.key_length", head_dim);
	w.add_u32("llama.rope.dimension_count", rotary_dim);
	w.add_u32("llama.context_length", 128);
	w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("llama.rope.freq_base", 10000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, GgmlType::F32, rand_vec(rng, d_model * vocab, 0.25f));
	w.add_tensor_f32("output_norm.weight", {d_model}, norm_vec(rng, d_model));
	w.add_matrix_quant("output.weight", d_model, vocab, GgmlType::F32, rand_vec(rng, d_model * vocab, s));

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "ffn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_matrix_quant(p + "attn_q.weight", d_model, n_heads * head_dim, GgmlType::F32,
				   rand_vec(rng, d_model * n_heads * head_dim, s));
		w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, GgmlType::F32,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, GgmlType::F32,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, GgmlType::F32,
				   rand_vec(rng, n_heads * head_dim * d_model, s));
		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, GgmlType::F32, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, GgmlType::F32, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, GgmlType::F32, rand_vec(rng, d_ff * d_model, s));
	}

	std::string path = next_temp_gguf_path("odd_kv_llama_" + std::to_string(seed));
	if (!w.write(path))
		fail("failed writing synthetic odd-KV GGUF: " + path);
	return path;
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
		ScopedFile sf(write_synthetic_qwen3(qt, 100u + static_cast<uint32_t>(qt)));

		EngineOptions cpu_opts;
		cpu_opts.mode        = ExecMode::SingleCpu;
		cpu_opts.model_path  = sf.path;
		cpu_opts.context_len = 128;
		cpu_opts.max_tokens  = 6;
		cpu_opts.temperature = 0.0f;
		cpu_opts.dump_logits = true;

		RunStats cpu_st;
		run_engine_or_fail(cpu_opts, prompt, cpu_st, std::string("qwen3 cpu ") + qtype_name(qt));

		if (g_cpu_only) {
			std::printf("[PASS] qwen3 %-4s Cpu (cpu-only): gen=%u\n",
				    qtype_name(qt), cpu_st.generated_tokens);
			continue;
		}

		EngineOptions mtl_opts = cpu_opts;
		mtl_opts.mode          = ExecMode::SingleMetal;
		RunStats mtl_st;
		run_engine_or_fail(mtl_opts, prompt, mtl_st, std::string("qwen3 metal ") + qtype_name(qt));

		float err = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
		std::printf("[PASS] qwen3 %-4s Cpu vs Metal: max_logit_err=%.3e tokens_match=%d\n",
			    qtype_name(qt), err, tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids) ? 1 : 0);
		if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids))
			fail(std::string("qwen3 ") + qtype_name(qt) + " greedy token mismatch");
		if (err >= 1e-3f)
			fail(std::string("qwen3 ") + qtype_name(qt) + " logit error too large: " + std::to_string(err));
	}
}

static void test_llama_and_qwen2_arches()
{
	const std::vector<int32_t> prompt = {4, 15, 22, 9};

	/* 1. Llama (interleaved RoPE, rope_neox = false) */
	{
		ScopedFile sf(write_synthetic_llama_or_qwen2("llama", GgmlType::F16, 301u, false));
		EngineOptions cpu_opts;
		cpu_opts.mode        = ExecMode::SingleCpu;
		cpu_opts.model_path  = sf.path;
		cpu_opts.context_len = 64;
		cpu_opts.max_tokens  = 5;
		cpu_opts.dump_logits = true;
		RunStats cpu_st;
		run_engine_or_fail(cpu_opts, prompt, cpu_st, "llama cpu");

		if (!g_cpu_only) {
			EngineOptions mtl_opts = cpu_opts;
			mtl_opts.mode = ExecMode::SingleMetal;
			RunStats mtl_st;
			run_engine_or_fail(mtl_opts, prompt, mtl_st, "llama metal");
			float err = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
			if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids) || err >= 1e-3f)
				fail("llama interleaved RoPE parity mismatch: " + std::to_string(err));
			std::printf("[PASS] llama (interleaved RoPE) Cpu vs Metal: max_logit_err=%.3e\n", err);
		}
	}

	/* 2. Qwen2 (QKV + output biases) */
	{
		ScopedFile sf(write_synthetic_llama_or_qwen2("qwen2", GgmlType::Q8_0, 302u, true));
		EngineOptions cpu_opts;
		cpu_opts.mode        = ExecMode::SingleCpu;
		cpu_opts.model_path  = sf.path;
		cpu_opts.context_len = 64;
		cpu_opts.max_tokens  = 5;
		cpu_opts.dump_logits = true;
		RunStats cpu_st;
		run_engine_or_fail(cpu_opts, prompt, cpu_st, "qwen2 cpu");

		if (!g_cpu_only) {
			EngineOptions mtl_opts = cpu_opts;
			mtl_opts.mode = ExecMode::SingleMetal;
			RunStats mtl_st;
			run_engine_or_fail(mtl_opts, prompt, mtl_st, "qwen2 metal");
			float err = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
			if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids) || err >= 1e-3f)
				fail("qwen2 QKV bias parity mismatch: " + std::to_string(err));
			std::printf("[PASS] qwen2 (QKV bias) Cpu vs Metal: max_logit_err=%.3e\n", err);
		}
	}

	/* 3. Mismatched attention bias length must be rejected by CpuRefBackend (and MetalBackend) */
	{
		ScopedFile sf(write_synthetic_llama_or_qwen2("qwen2", GgmlType::F32, 303u, true, true));
		DualGpuEngine eng;
		EngineOptions opts;
		opts.mode       = ExecMode::SingleCpu;
		opts.model_path = sf.path;
		if (eng.init(opts) != -EINVAL)
			fail("expected -EINVAL on mismatched Qwen2 attention bias length (Cpu)");
		if (!g_cpu_only) {
			opts.mode = ExecMode::SingleMetal;
			if (eng.init(opts) != -EINVAL)
				fail("expected -EINVAL on mismatched Qwen2 attention bias length (Metal)");
		}
		std::printf("[PASS] qwen2 mismatched attention bias length rejected (-EINVAL)\n");
	}
}

static void test_qwen35_hybrid_all_modes()
{
	ScopedFile target_sf(write_synthetic_qwen35(GgmlType::Q4_K, 777u, false));
	/* Head-flipped drafter guarantees draft/target disagreements to stress DeltaNet rollback */
	ScopedFile draft_sf(write_synthetic_qwen35(GgmlType::Q4_K, 777u, true));
	/* Slightly different seed drafter for partial speculative acceptance & Leviathan tests */
	ScopedFile mild_sf(write_synthetic_qwen35(GgmlType::Q8_0, 778u, false));

	const std::vector<int32_t> prompt = {3, 17, 29, 8, 52, 11, 44};
	const GpuChoice peer_gpu = g_cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;

	/* 1. SingleCpu vs SingleMetal + multi-call generate() reuse */
	EngineOptions base;
	base.model_path    = target_sf.path;
	base.context_len   = 128;
	base.max_tokens    = 8;
	base.prefill_chunk = 3; /* multi-chunk prefill */
	base.temperature   = 0.0f;
	base.dump_logits   = true;

	EngineOptions cpu_opts = base;
	cpu_opts.mode = ExecMode::SingleCpu;

	RunStats cpu_st;
	{
		DualGpuEngine eng;
		std::string err;
		if (eng.init(cpu_opts, &err) != 0)
			fail("qwen35 SingleCpu init failed: " + err);
		if (eng.generate(prompt, cpu_opts.max_tokens, cpu_st, nullptr, &err) != 0)
			fail("qwen35 SingleCpu generate #1 failed: " + err);
		RunStats cpu_st2;
		if (eng.generate(prompt, cpu_opts.max_tokens, cpu_st2, nullptr, &err) != 0)
			fail("qwen35 SingleCpu generate #2 failed: " + err);
		if (!tokens_equal(cpu_st.generated_ids, cpu_st2.generated_ids) ||
		    max_abs_diff(cpu_st.last_logits, cpu_st2.last_logits) != 0.0f)
			fail("multi-call generate() reuse produced non-identical output");
		eng.shutdown();
	}

	RunStats ref_st = cpu_st;
	if (!g_cpu_only) {
		EngineOptions mtl_opts = base;
		mtl_opts.mode = ExecMode::SingleMetal;
		run_engine_or_fail(mtl_opts, prompt, ref_st, "qwen35 SingleMetal");

		float err_single = max_abs_diff(cpu_st.last_logits, ref_st.last_logits);
		std::printf("[PASS] qwen35 SingleCpu vs SingleMetal: max_logit_err=%.3e gen=%u\n",
			    err_single, ref_st.generated_tokens);
		if (!tokens_equal(cpu_st.generated_ids, ref_st.generated_ids))
			fail("qwen35 SingleCpu vs SingleMetal token mismatch");
		if (err_single >= 1e-3f)
			fail("qwen35 SingleCpu vs SingleMetal logit error: " + std::to_string(err_single));
	}

	/* 2. LayerSplit (wire FP32 & FP16, plus force_staged = true) */
	for (int variant = 0; variant < 3; variant++) {
		const bool wire_f32     = (variant == 0);
		const bool force_staged = (variant == 2);
		EngineOptions ls = base;
		ls.mode         = ExecMode::LayerSplit;
		ls.split_layer  = 2;
		ls.first_gpu    = GpuChoice::Cpu;
		ls.second_gpu   = peer_gpu;
		ls.wire_f32     = wire_f32;
		ls.force_staged = force_staged;

		RunStats ls_st;
		run_engine_or_fail(ls, prompt, ls_st,
				   force_staged ? "qwen35 LayerSplit(staged)"
						: (wire_f32 ? "qwen35 LayerSplit(f32)" : "qwen35 LayerSplit(f16)"));

		float err_ls = max_abs_diff(ref_st.last_logits, ls_st.last_logits);
		float tol    = wire_f32 ? 1e-3f : 5e-3f;
		std::printf("[PASS] qwen35 LayerSplit(%s): max_logit_err=%.3e handoffs=%llu zero_copy=%d\n",
			    force_staged ? "f16,staged" : (wire_f32 ? "f32" : "f16"), err_ls,
			    static_cast<unsigned long long>(ls_st.handoff_count),
			    ls_st.shared_zero_copy ? 1 : 0);
		if (!tokens_equal(ref_st.generated_ids, ls_st.generated_ids))
			fail("qwen35 LayerSplit token mismatch");
		if (err_ls >= tol)
			fail("qwen35 LayerSplit logit error: " + std::to_string(err_ls));
		if (ls_st.handoff_count == 0)
			fail("qwen35 LayerSplit expected handoff_count > 0");
		if (force_staged && ls_st.shared_zero_copy)
			fail("force_staged expected shared_zero_copy == false");
	}

	/* 3. PrefillDecode (both directions, overlapped & chunked) */
	for (int dir = 0; dir < 2; dir++) {
		EngineOptions pd = base;
		pd.mode          = ExecMode::PrefillDecode;
		pd.prefill_gpu   = (dir == 0) ? GpuChoice::Cpu : peer_gpu;
		pd.decode_gpu    = (dir == 0) ? peer_gpu : GpuChoice::Cpu;
		pd.prefill_chunk = (dir == 0) ? 16 : 3;

		RunStats pd_st;
		run_engine_or_fail(pd, prompt, pd_st, dir == 0 ? "qwen35 PD(fwd)" : "qwen35 PD(rev)");

		float err_pd = max_abs_diff(ref_st.last_logits, pd_st.last_logits);
		std::printf("[PASS] qwen35 PrefillDecode(%s): max_logit_err=%.3e state_bytes=%zu\n",
			    dir == 0 ? "fwd" : "rev", err_pd, pd_st.state_transfer_bytes);
		if (!tokens_equal(ref_st.generated_ids, pd_st.generated_ids))
			fail("qwen35 PrefillDecode token mismatch");
		if (err_pd >= 1e-3f)
			fail("qwen35 PrefillDecode logit error: " + std::to_string(err_pd));
		if (pd_st.state_transfer_bytes == 0)
			fail("qwen35 PrefillDecode expected state_transfer_bytes > 0");
	}

	/* 4. Speculative (perturbed drafter forcing DeltaNet rollback) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_model_path = draft_sf.path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = peer_gpu;
		sp.draft_tokens     = 4;

		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen35 Speculative(perturbed)");

		float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen35 Speculative(perturbed): max_logit_err=%.3e drafted=%llu accepted=%llu rounds=%llu\n",
			    err_sp,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted),
			    static_cast<unsigned long long>(sp_st.spec_rounds));
		if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids))
			fail("qwen35 Speculative(perturbed) token mismatch vs reference");
		if (err_sp >= 1e-3f)
			fail("qwen35 Speculative(perturbed) logit mismatch: " + std::to_string(err_sp));
		if (sp_st.spec_drafted == 0 || sp_st.spec_rounds == 0)
			fail("qwen35 Speculative expected drafted > 0 and rounds > 0");
		if (sp_st.spec_accepted >= sp_st.spec_drafted)
			fail("qwen35 Speculative(perturbed) expected at least one forced rejection");
	}

	/* 5. Speculative (identical drafter -> 100% acceptance path + bonus token) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_model_path = target_sf.path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = peer_gpu;
		sp.draft_tokens     = 3;

		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen35 Speculative(exact)");

		float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen35 Speculative(exact): max_logit_err=%.3e drafted=%llu accepted=%llu (%.0f%%)\n",
			    err_sp,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted),
			    sp_st.spec_accept_rate() * 100.0);
		if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids))
			fail("qwen35 Speculative(exact) token mismatch vs reference");
		if (sp_st.spec_accepted != sp_st.spec_drafted)
			fail("qwen35 Speculative(exact) expected 100% draft acceptance");
		if (err_sp >= 1e-3f)
			fail("qwen35 Speculative(exact) logit mismatch: " + std::to_string(err_sp));
	}

	/* 6. Stochastic sampling (temp > 0, top_k, top_p) + Leviathan speculative decoding */
	{
		EngineOptions st_opts = base;
		st_opts.mode        = ExecMode::SingleCpu;
		st_opts.temperature = 0.8f;
		st_opts.top_k       = 16;
		st_opts.top_p       = 0.9f;
		st_opts.seed        = 1337u;
		st_opts.max_tokens  = 10;

		RunStats s1, s2;
		run_engine_or_fail(st_opts, prompt, s1, "stochastic run #1");
		run_engine_or_fail(st_opts, prompt, s2, "stochastic run #2");
		if (!tokens_equal(s1.generated_ids, s2.generated_ids))
			fail("stochastic sampling with same seed must be deterministic");

		/* Leviathan speculative sampling with mild drafter (tests accept + residual resample) */
		EngineOptions lsp = st_opts;
		lsp.mode             = ExecMode::Speculative;
		lsp.draft_model_path = mild_sf.path;
		lsp.draft_gpu        = GpuChoice::Cpu;
		lsp.target_gpu       = peer_gpu;
		lsp.draft_tokens     = 4;

		RunStats lsp_st;
		run_engine_or_fail(lsp, prompt, lsp_st, "qwen35 Speculative(Leviathan)");
		if (lsp_st.generated_tokens == 0 || lsp_st.spec_rounds == 0)
			fail("Leviathan speculative produced 0 tokens/rounds");
		std::printf("[PASS] qwen35 Speculative(Leviathan temp=0.8): gen=%u drafted=%llu accepted=%llu\n",
			    lsp_st.generated_tokens,
			    static_cast<unsigned long long>(lsp_st.spec_drafted),
			    static_cast<unsigned long long>(lsp_st.spec_accepted));
	}

	/* 7. Speculative K == 0 1-slot context fallback (prompt_len == context_len - 1) */
	{
		EngineOptions sp0 = base;
		sp0.mode             = ExecMode::Speculative;
		sp0.draft_model_path = target_sf.path;
		sp0.draft_gpu        = GpuChoice::Cpu;
		sp0.target_gpu       = peer_gpu;
		sp0.context_len      = static_cast<uint32_t>(prompt.size()) + 1u; /* 1 slot left -> K == 0 */
		sp0.max_tokens       = 4;
		sp0.draft_tokens     = 4;

		RunStats sp0_st;
		run_engine_or_fail(sp0, prompt, sp0_st, "qwen35 Speculative(K==0 fallback)");
		if (sp0_st.generated_tokens != 2u || sp0_st.spec_rounds != 0u)
			fail("K==0 fallback expected 2 generated tokens (1 prefill + 1 fallback) and 0 spec rounds");
		if (sp0_st.generated_ids[0] != ref_st.generated_ids[0] ||
		    sp0_st.generated_ids[1] != ref_st.generated_ids[1])
			fail("K==0 fallback tokens mismatch reference");
		std::printf("[PASS] qwen35 Speculative(K==0 1-slot fallback): gen=%u\n", sp0_st.generated_tokens);
	}

	/* 8. Speculative EOS mid-round termination */
	{
		/* Use a Llama model whose eos_token_id matches its 3rd greedy token */
		ScopedFile eos_probe(write_synthetic_llama_or_qwen2("llama", GgmlType::F32, 405u, false, false, 1));
		EngineOptions probe_opts;
		probe_opts.mode       = ExecMode::SingleCpu;
		probe_opts.model_path = eos_probe.path;
		probe_opts.max_tokens = 6;
		RunStats p_st;
		run_engine_or_fail(probe_opts, {3, 4, 5}, p_st, "eos probe");
		if (p_st.generated_ids.size() >= 3u) {
			const int32_t mid_eos = p_st.generated_ids[2];
			ScopedFile eos_model(write_synthetic_llama_or_qwen2("llama", GgmlType::F32, 405u, false, false, mid_eos));
			EngineOptions sp_eos;
			sp_eos.mode             = ExecMode::Speculative;
			sp_eos.model_path       = eos_model.path;
			sp_eos.draft_model_path = eos_model.path;
			sp_eos.draft_gpu        = GpuChoice::Cpu;
			sp_eos.target_gpu       = peer_gpu;
			sp_eos.draft_tokens     = 4;
			sp_eos.max_tokens       = 10;
			RunStats e_st;
			run_engine_or_fail(sp_eos, {3, 4, 5}, e_st, "Speculative(EOS mid-round)");
			if (e_st.generated_tokens != 3u || e_st.generated_ids.back() != mid_eos)
				fail("Speculative EOS mid-round did not stop on EOS token");
			std::printf("[PASS] Speculative(EOS mid-round): stopped cleanly at token 3 (id=%d)\n", mid_eos);
		}
	}

	/* 9. Speculative NaN temperature falls back cleanly to greedy (no OOB on draft_probs) */
	{
		EngineOptions sp_nan = base;
		sp_nan.mode             = ExecMode::Speculative;
		sp_nan.draft_model_path = target_sf.path;
		sp_nan.draft_gpu        = GpuChoice::Cpu;
		sp_nan.target_gpu       = peer_gpu;
		sp_nan.draft_tokens     = 3;
		sp_nan.temperature      = std::numeric_limits<float>::quiet_NaN();

		RunStats nan_st;
		run_engine_or_fail(sp_nan, prompt, nan_st, "qwen35 Speculative(NaN temp)");
		if (!tokens_equal(nan_st.generated_ids, ref_st.generated_ids))
			fail("Speculative(NaN temp) tokens diverged from greedy reference");
		std::printf("[PASS] qwen35 Speculative(NaN temp -> greedy): gen=%u\n", nan_st.generated_tokens);
	}

	/* 10. PrefillDecode with force_staged=true on odd-element FP16 KV slice (both directions) */
	{
		ScopedFile odd_sf(write_synthetic_odd_kv_llama(606u));
		const std::vector<int32_t> odd_prompt = {2, 5, 9}; /* 3 tokens * 3 elems * 2 B = 18 B (unaligned!) */

		EngineOptions odd_ref_opts;
		odd_ref_opts.mode        = ExecMode::SingleCpu;
		odd_ref_opts.model_path  = odd_sf.path;
		odd_ref_opts.max_tokens  = 4;
		odd_ref_opts.dump_logits = true;
		RunStats odd_ref;
		run_engine_or_fail(odd_ref_opts, odd_prompt, odd_ref, "odd-KV SingleCpu");

		for (int dir = 0; dir < 2; dir++) {
			EngineOptions pd_st_opts = odd_ref_opts;
			pd_st_opts.mode         = ExecMode::PrefillDecode;
			pd_st_opts.prefill_gpu  = (dir == 0) ? peer_gpu : GpuChoice::Cpu;
			pd_st_opts.decode_gpu   = (dir == 0) ? GpuChoice::Cpu : peer_gpu;
			pd_st_opts.force_staged = true;

			RunStats pd_st;
			const char *label = (dir == 0) ? "odd-KV PrefillDecode(peer->CPU, staged)"
						       : "odd-KV PrefillDecode(CPU->peer, staged)";
			run_engine_or_fail(pd_st_opts, odd_prompt, pd_st, label);
			const float diff = max_abs_diff(odd_ref.last_logits, pd_st.last_logits);
			if (!tokens_equal(odd_ref.generated_ids, pd_st.generated_ids) || diff > 5e-3f)
				fail(std::string(label) + " parity mismatch: diff=" + std::to_string(diff));
			std::printf("[PASS] %s: max_diff=%.6g\n", label, diff);
		}
	}
}

static void test_hardening_and_telemetry()
{
	/* 1. RunStats::decode_tok_s() divides by (generated_tokens - 1) */
	{
		RunStats st;
		st.decode_ms = 1000.0;
		st.generated_tokens = 1u;
		if (st.decode_tok_s() != 0.0)
			fail("decode_tok_s() must be 0.0 when generated_tokens == 1");
		st.generated_tokens = 11u;
		if (std::fabs(st.decode_tok_s() - 10.0) > 1e-6)
			fail("decode_tok_s() must divide by (generated_tokens - 1)");
	}

	/* 2. CpuRefBackend missing alloc_state() guards & uint32_t pos+n_tokens overflow */
	{
		ScopedFile sf(write_synthetic_qwen35(GgmlType::F32, 901u, false));
		GgufFile gguf;
		ModelConfig cfg;
		if (gguf.open(sf.path) != 0 || gguf.parse_model_config(cfg) != 0)
			fail("hardening GGUF open failed");

		auto cpu = create_cpu_backend();
		if (cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0)
			fail("cpu load_model failed");

		/* Before alloc_state(), all state-dependent methods must return -EINVAL safely */
		if (cpu->snapshot_recurrent_state() != -EINVAL ||
		    cpu->rollback_recurrent_state() != -EINVAL ||
		    cpu->run_layer_range(0u, 1u, 0u, 1u) != -EINVAL)
			fail("CpuRefBackend did not guard unallocated states_");

		if (cpu->alloc_state(16u) != 0)
			fail("cpu alloc_state failed");
		const int32_t tok = 3;
		if (cpu->embed_tokens(&tok, 1u) != 0)
			fail("cpu embed_tokens failed");

		/* uint32_t wrap-around: UINT32_MAX + 1 == 0 <= 16 would have bypassed naive check */
		if (cpu->run_layer_range(0u, 1u, UINT32_MAX, 1u) != -EINVAL)
			fail("CpuRefBackend did not catch pos + n_tokens uint32_t wrap-around");

		/* Extreme-small positive temperature must converge cleanly to greedy argmax (no +inf inversion) */
		{
			EngineOptions greedy_o;
			greedy_o.mode       = ExecMode::SingleCpu;
			greedy_o.model_path = sf.path;
			greedy_o.max_tokens = 4;
			greedy_o.temperature = 0.0f;
			RunStats g_st;
			run_engine_or_fail(greedy_o, {3, 4, 5}, g_st, "tiny-temp greedy ref");

			EngineOptions tiny_o = greedy_o;
			tiny_o.temperature = 1e-38f;
			tiny_o.seed        = 123u;
			RunStats t_st;
			run_engine_or_fail(tiny_o, {3, 4, 5}, t_st, "tiny-temp 1e-38");
			if (!tokens_equal(g_st.generated_ids, t_st.generated_ids))
				fail("temperature=1e-38f inverted/diverged from greedy argmax");
		}

		/* MetalBackend unaligned wire_f32 byte_offset must return -EINVAL */
		if (!g_cpu_only) {
			cinder_metal_ctx_t *mctx = nullptr;
			cinder_metal_buf_t *shared = nullptr;
			if (cinder_metal_ctx_create(&mctx) != 0)
				fail("cinder_metal_ctx_create failed");
			auto mtl = create_metal_backend(mctx);
			if (!mtl || mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0 ||
			    mtl->alloc_state(16u) != 0 || mtl->embed_tokens(&tok, 1u) != 0)
				fail("metal setup failed");

			void *raw = nullptr;
			if (posix_memalign(&raw, 16384u, 16384u) != 0 || !raw)
				fail("posix_memalign(16384) failed");
			std::memset(raw, 0, 16384u);
			struct AlignedGuard {
				void *p;
				~AlignedGuard() { std::free(p); }
			} raw_guard{raw};

			if (cinder_metal_buf_wrap(mctx, raw, 0u, 16384u,
						  CINDER_METAL_FLAG_FORCE_STAGED, nullptr, nullptr, &shared) != 0)
				fail("cinder_metal_buf_wrap(16 KiB aligned, FORCE_STAGED) failed");
			if (mtl->write_hidden_to_shared(shared, 2u, 1u, true) != -EINVAL)
				fail("MetalBackend did not reject unaligned wire_f32 byte_offset=2");
			if (mtl->export_layer_state(0u, 0u, 1u, shared, 2u) != -EINVAL)
				fail("MetalBackend did not reject unaligned state transfer byte_offset=2");
			(void)cinder_metal_buf_destroy(shared);
			mtl.reset();
			cinder_metal_ctx_destroy(mctx);
		}
	}

	std::printf("[PASS] hardening & telemetry checks passed\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			g_cpu_only = true;
	}
	try {
		test_qwen3_all_quants();
		test_llama_and_qwen2_arches();
		test_qwen35_hybrid_all_modes();
		test_hardening_and_telemetry();
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL: %s\n", e.what());
		return 1;
	}
	std::printf("test_engine_parity: ALL TESTS PASSED\n");
	return 0;
}
