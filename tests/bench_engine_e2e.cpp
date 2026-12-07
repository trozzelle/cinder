/*
 * Cinder: tests/bench_engine_e2e.cpp
 *
 * Synthetic end-to-end performance benchmark harness across Metal 4, R9700 HIP 7,
 * and heterogeneous Metal + R9700 dual-GPU topologies. Generates deterministic,
 * zero-download GGUF checkpoints directly at block level (fast startup) and emits
 * canonical schema_version 1 JSON reports compatible with scripts/diff-perf-report.py.
 */

#include "cli_options.h"
#include "ggml_dequant.h"
#include "gguf.h"
#include "json.h"
#include "model_config.h"
#include "perf_profiler.h"
#include "scheduler.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

struct ScopedTempDir {
	std::string path;

	ScopedTempDir()
	{
		char tmpl[] = "/tmp/cinder_bench_e2e_XXXXXX";
		char *d = ::mkdtemp(tmpl);
		if (!d) {
			std::fprintf(stderr, "bench_engine_e2e: mkdtemp failed: %s\n", std::strerror(errno));
			std::exit(2);
		}
		path = d;
	}

	~ScopedTempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

/* Fast deterministic xorshift32 for block-level weight synthesis. */
struct FastRng {
	uint32_t s = 0x12345678u;
	explicit FastRng(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
	uint32_t next_u32()
	{
		uint32_t x = s;
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		s = x;
		return x;
	}
};

/*
 * Fast block-level GGUF writer: fills F32, F16, Q8_0, and Q4_K weight payloads
 * directly with valid finite scale/mantissa bytes (no float-to-quant inner loop),
 * keeping 16-layer synthetic benchmark startup under a second.
 */
class FastGgufWriter {
public:
	struct KvEntry {
		std::string              key;
		uint32_t                 type = 0u;
		uint32_t                 u32  = 0u;
		float                    f32  = 0.0f;
		std::string              str;
		std::vector<std::string> str_arr;
	};
	struct TensorEntry {
		std::string           name;
		std::vector<uint64_t> dims;
		GgmlType              type = GgmlType::F32;
		uint64_t              nbytes = 0u;
		uint64_t              offset = 0u;
		std::vector<uint8_t>  explicit_data; /* used for small 1D norms/biases */
		uint32_t              seed = 1u;
		float                 scale = 0.02f;
	};

	void add_string(const std::string &k, const std::string &v)
	{
		KvEntry e{};
		e.key = k;
		e.type = 8u;
		e.str = v;
		kvs_.push_back(std::move(e));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		KvEntry e{};
		e.key = k;
		e.type = 4u;
		e.u32 = v;
		kvs_.push_back(std::move(e));
	}
	void add_f32(const std::string &k, float v)
	{
		KvEntry e{};
		e.key = k;
		e.type = 6u;
		e.f32 = v;
		kvs_.push_back(std::move(e));
	}
	void add_string_array(const std::string &k, std::vector<std::string> arr)
	{
		KvEntry e{};
		e.key = k;
		e.type = 9u;
		e.str_arr = std::move(arr);
		kvs_.push_back(std::move(e));
	}

	void add_f32_const(const std::string &name, const std::vector<uint64_t> &dims, float val)
	{
		uint64_t n = 1u;
		for (uint64_t d : dims)
			n *= d;
		TensorEntry t{};
		t.name   = name;
		t.dims   = dims;
		t.type   = GgmlType::F32;
		t.nbytes = n * sizeof(float);
		t.explicit_data.resize(static_cast<size_t>(t.nbytes));
		float *dst = reinterpret_cast<float *>(t.explicit_data.data());
		for (uint64_t i = 0u; i < n; i++)
			dst[i] = val;
		tensors_.push_back(std::move(t));
	}

	void add_f32_vec(const std::string &name, const std::vector<uint64_t> &dims, const std::vector<float> &vals)
	{
		TensorEntry t{};
		t.name   = name;
		t.dims   = dims;
		t.type   = GgmlType::F32;
		t.nbytes = static_cast<uint64_t>(vals.size()) * sizeof(float);
		t.explicit_data.resize(static_cast<size_t>(t.nbytes));
		std::memcpy(t.explicit_data.data(), vals.data(), static_cast<size_t>(t.nbytes));
		tensors_.push_back(std::move(t));
	}

	void add_quant_tensor(const std::string &name,
			      const std::vector<uint64_t> &dims,
			      GgmlType type,
			      uint32_t seed,
			      float scale = 0.02f)
	{
		uint64_t rows = 1u;
		for (size_t i = 1u; i < dims.size(); i++)
			rows *= dims[i];
		const uint64_t row_bytes = ggml_row_nbytes(type, static_cast<uint32_t>(dims[0]));
		TensorEntry t{};
		t.name   = name;
		t.dims   = dims;
		t.type   = type;
		t.nbytes = rows * row_bytes;
		t.seed   = seed;
		t.scale  = scale;
		tensors_.push_back(std::move(t));
	}

	bool write(const std::string &path)
	{
		std::vector<uint8_t> hdr;
		hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
		put_u32(hdr, 3u);
		put_u64(hdr, tensors_.size());
		put_u64(hdr, kvs_.size());

		for (const auto &kv : kvs_) {
			put_str(hdr, kv.key);
			put_u32(hdr, kv.type);
			if (kv.type == 8u) {
				put_str(hdr, kv.str);
			} else if (kv.type == 4u) {
				put_u32(hdr, kv.u32);
			} else if (kv.type == 6u) {
				put_f32(hdr, kv.f32);
			} else if (kv.type == 9u) {
				put_u32(hdr, 8u);
				put_u64(hdr, kv.str_arr.size());
				for (const auto &s : kv.str_arr)
					put_str(hdr, s);
			}
		}

		uint64_t cur_off = 0u;
		for (auto &t : tensors_) {
			t.offset = cur_off;
			put_str(hdr, t.name);
			put_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				put_u64(hdr, d);
			put_u32(hdr, static_cast<uint32_t>(t.type));
			put_u64(hdr, t.offset);
			cur_off += align32(t.nbytes);
		}
		while ((hdr.size() & 31u) != 0u)
			hdr.push_back(0u);

		std::FILE *fp = std::fopen(path.c_str(), "wb");
		if (!fp)
			return false;
		if (std::fwrite(hdr.data(), 1u, hdr.size(), fp) != hdr.size()) {
			std::fclose(fp);
			return false;
		}

		std::vector<uint8_t> chunk;
		const uint8_t zeros[32]{};
		for (const auto &t : tensors_) {
			if (!t.explicit_data.empty()) {
				if (std::fwrite(t.explicit_data.data(), 1u, t.explicit_data.size(), fp) !=
				    t.explicit_data.size()) {
					std::fclose(fp);
					return false;
				}
			} else {
				chunk.resize(static_cast<size_t>(t.nbytes));
				fill_quant_payload(chunk.data(), chunk.size(), t.type, t.seed, t.scale);
				if (std::fwrite(chunk.data(), 1u, chunk.size(), fp) != chunk.size()) {
					std::fclose(fp);
					return false;
				}
			}
			const size_t pad = static_cast<size_t>(align32(t.nbytes) - t.nbytes);
			if (pad > 0u && std::fwrite(zeros, 1u, pad, fp) != pad) {
				std::fclose(fp);
				return false;
			}
		}
		return std::fclose(fp) == 0;
	}

private:
	std::vector<KvEntry>     kvs_;
	std::vector<TensorEntry> tensors_;

	static uint64_t align32(uint64_t v) { return (v + 31u) & ~31ull; }
	static void put_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void put_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void put_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t bits = 0u;
		std::memcpy(&bits, &v, sizeof(bits));
		put_u32(b, bits);
	}
	static void put_str(std::vector<uint8_t> &b, const std::string &s)
	{
		put_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	static void fill_quant_payload(uint8_t *dst, size_t nbytes, GgmlType type, uint32_t seed, float scale)
	{
		FastRng rng(seed);
		if (type == GgmlType::F32) {
			float *p = reinterpret_cast<float *>(dst);
			const size_t n = nbytes / sizeof(float);
			for (size_t i = 0; i < n; i++) {
				const int32_t q = static_cast<int32_t>(rng.next_u32() & 15u) - 8;
				p[i] = static_cast<float>(q) * scale * 0.125f;
			}
			return;
		}
		if (type == GgmlType::F16) {
			uint16_t *p = reinterpret_cast<uint16_t *>(dst);
			const size_t n = nbytes / sizeof(uint16_t);
			uint16_t lut[16];
			for (int i = 0; i < 16; i++)
				lut[i] = f32_to_f16(static_cast<float>(i - 8) * scale * 0.125f);
			for (size_t i = 0; i < n; i++)
				p[i] = lut[rng.next_u32() & 15u];
			return;
		}
		if (type == GgmlType::Q8_0) {
			/* 34 bytes/block: 2B fp16 d + 32B int8 qs */
			const uint16_t d16 = f32_to_f16(scale / 64.0f);
			for (size_t off = 0; off + 34u <= nbytes; off += 34u) {
				std::memcpy(dst + off, &d16, 2u);
				for (size_t k = 0; k < 32u; k += 4u) {
					const uint32_t w = rng.next_u32() & 0x3F3F3F3Fu;
					std::memcpy(dst + off + 2u + k, &w, 4u);
				}
			}
			return;
		}
		if (type == GgmlType::Q4_K) {
			/* 144 bytes/block: 2B fp16 d + 2B fp16 dmin + 12B scales + 128B qs */
			const uint16_t d16 = f32_to_f16(scale / 32.0f);
			const uint16_t m16 = f32_to_f16(scale / 64.0f);
			for (size_t off = 0; off + 144u <= nbytes; off += 144u) {
				std::memcpy(dst + off, &d16, 2u);
				std::memcpy(dst + off + 2u, &m16, 2u);
				for (size_t s = 0; s < 12u; s++)
					dst[off + 4u + s] = static_cast<uint8_t>((rng.next_u32() & 7u) + 1u);
				for (size_t k = 0; k < 128u; k += 4u) {
					const uint32_t w = rng.next_u32();
					std::memcpy(dst + off + 16u + k, &w, 4u);
				}
			}
			return;
		}
		std::memset(dst, 0, nbytes);
	}
};

std::vector<std::string> make_vocab(uint32_t v)
{
	std::vector<std::string> out;
	out.reserve(v);
	for (uint32_t i = 0; i < v; i++)
		out.push_back("tok" + std::to_string(i));
	return out;
}

bool build_dense_qwen3(const std::string &path,
		       GgmlType qtype,
		       uint32_t n_layers,
		       uint32_t d_model,
		       uint32_t n_heads,
		       uint32_t n_kv,
		       uint32_t head_dim,
		       uint32_t d_ff,
		       uint32_t vocab,
		       uint32_t ctx_len,
		       uint32_t seed)
{
	FastGgufWriter w;
	w.add_string("general.architecture", "qwen3");
	w.add_u32("qwen3.block_count", n_layers);
	w.add_u32("qwen3.embedding_length", d_model);
	w.add_u32("qwen3.feed_forward_length", d_ff);
	w.add_u32("qwen3.attention.head_count", n_heads);
	w.add_u32("qwen3.attention.head_count_kv", n_kv);
	w.add_u32("qwen3.attention.key_length", head_dim);
	w.add_u32("qwen3.context_length", ctx_len);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 1000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_quant_tensor("token_embd.weight", {d_model, vocab}, qtype, seed + 1u, 0.1f);
	w.add_f32_const("output_norm.weight", {d_model}, 1.0f);
	w.add_quant_tensor("output.weight", {d_model, vocab}, qtype, seed + 2u, s);

	for (uint32_t l = 0; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t ls = seed + 100u * (l + 1u);
		w.add_f32_const(p + "attn_norm.weight", {d_model}, 1.0f);
		w.add_f32_const(p + "ffn_norm.weight", {d_model}, 1.0f);
		w.add_f32_const(p + "attn_q_norm.weight", {head_dim}, 1.0f);
		w.add_f32_const(p + "attn_k_norm.weight", {head_dim}, 1.0f);
		w.add_quant_tensor(p + "attn_q.weight", {d_model, n_heads * head_dim}, qtype, ls + 1u, s);
		w.add_quant_tensor(p + "attn_k.weight", {d_model, n_kv * head_dim}, qtype, ls + 2u, s);
		w.add_quant_tensor(p + "attn_v.weight", {d_model, n_kv * head_dim}, qtype, ls + 3u, s);
		w.add_quant_tensor(p + "attn_output.weight", {n_heads * head_dim, d_model}, qtype, ls + 4u, s);
		w.add_quant_tensor(p + "ffn_gate.weight", {d_model, d_ff}, qtype, ls + 5u, s);
		w.add_quant_tensor(p + "ffn_up.weight", {d_model, d_ff}, qtype, ls + 6u, s);
		w.add_quant_tensor(p + "ffn_down.weight", {d_ff, d_model}, qtype, ls + 7u, s);
	}
	return w.write(path);
}

bool build_hybrid_qwen35(const std::string &path,
			 GgmlType qtype,
			 uint32_t n_layers,
			 uint32_t d_model,
			 uint32_t d_ff,
			 uint32_t vocab,
			 uint32_t ctx_len,
			 uint32_t seed)
{
	const uint32_t n_heads   = 16u;
	const uint32_t n_kv      = 4u;
	const uint32_t head_dim  = 128u;
	const uint32_t rot_dim   = 64u;
	const uint32_t conv_k    = 4u;
	const uint32_t ssm_kh    = 16u;
	const uint32_t ssm_vh    = 32u;
	const uint32_t ssm_kd    = 128u;
	const uint32_t ssm_vd    = 128u;
	const uint32_t ssm_inner = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv   = 2u * ssm_kh * ssm_kd + ssm_inner;

	FastGgufWriter w;
	w.add_string("general.architecture", "qwen35");
	w.add_u32("qwen35.block_count", n_layers);
	w.add_u32("qwen35.embedding_length", d_model);
	w.add_u32("qwen35.feed_forward_length", d_ff);
	w.add_u32("qwen35.attention.head_count", n_heads);
	w.add_u32("qwen35.attention.head_count_kv", n_kv);
	w.add_u32("qwen35.attention.key_length", head_dim);
	w.add_u32("qwen35.rope.dimension_count", rot_dim);
	w.add_u32("qwen35.full_attention_interval", 4u);
	w.add_u32("qwen35.ssm.conv_kernel", conv_k);
	w.add_u32("qwen35.ssm.state_size", ssm_kd);
	w.add_u32("qwen35.ssm.group_count", ssm_kh);
	w.add_u32("qwen35.ssm.time_step_rank", ssm_vh);
	w.add_u32("qwen35.ssm.inner_size", ssm_inner);
	w.add_u32("qwen35.context_length", ctx_len);
	w.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35.rope.freq_base", 10000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_quant_tensor("token_embd.weight", {d_model, vocab}, qtype, seed + 1u, 0.1f);
	w.add_f32_const("output_norm.weight", {d_model}, 1.0f);
	w.add_quant_tensor("output.weight", {d_model, vocab}, qtype, seed + 2u, s);

	std::vector<float> ssm_a(ssm_vh, -0.5f);
	for (uint32_t l = 0; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t ls = seed + 200u * (l + 1u);
		w.add_f32_const(p + "attn_norm.weight", {d_model}, 1.0f);
		w.add_f32_const(p + "post_attention_norm.weight", {d_model}, 1.0f);
		const bool is_full = ((l + 1u) % 4u) == 0u;
		if (!is_full) {
			w.add_quant_tensor(p + "attn_qkv.weight", {d_model, ssm_qkv}, qtype, ls + 1u, s);
			w.add_quant_tensor(p + "attn_gate.weight", {d_model, ssm_inner}, qtype, ls + 2u, s);
			w.add_quant_tensor(p + "ssm_alpha.weight", {d_model, ssm_vh}, GgmlType::F32, ls + 3u, s);
			w.add_quant_tensor(p + "ssm_beta.weight", {d_model, ssm_vh}, GgmlType::F32, ls + 4u, s);
			w.add_f32_const(p + "ssm_dt.bias", {ssm_vh}, 0.1f);
			w.add_f32_vec(p + "ssm_a", {ssm_vh}, ssm_a);
			w.add_quant_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, GgmlType::F32, ls + 5u, 0.1f);
			w.add_f32_const(p + "ssm_norm.weight", {ssm_vd}, 1.0f);
			w.add_quant_tensor(p + "ssm_out.weight", {ssm_inner, d_model}, qtype, ls + 6u, s);
		} else {
			w.add_f32_const(p + "attn_q_norm.weight", {head_dim}, 1.0f);
			w.add_f32_const(p + "attn_k_norm.weight", {head_dim}, 1.0f);
			w.add_quant_tensor(p + "attn_q.weight", {d_model, 2u * n_heads * head_dim}, qtype, ls + 1u, s);
			w.add_quant_tensor(p + "attn_k.weight", {d_model, n_kv * head_dim}, qtype, ls + 2u, s);
			w.add_quant_tensor(p + "attn_v.weight", {d_model, n_kv * head_dim}, qtype, ls + 3u, s);
			w.add_quant_tensor(p + "attn_output.weight", {n_heads * head_dim, d_model}, qtype, ls + 4u, s);
		}
		w.add_quant_tensor(p + "ffn_gate.weight", {d_model, d_ff}, qtype, ls + 7u, s);
		w.add_quant_tensor(p + "ffn_up.weight", {d_model, d_ff}, qtype, ls + 8u, s);
		w.add_quant_tensor(p + "ffn_down.weight", {d_ff, d_model}, qtype, ls + 9u, s);
	}
	return w.write(path);
}

bool build_moe_qwen35moe(const std::string &path,
			 GgmlType qtype,
			 uint32_t n_layers,
			 uint32_t d_model,
			 uint32_t n_experts,
			 uint32_t top_k,
			 uint32_t d_ff_exp,
			 uint32_t vocab,
			 uint32_t ctx_len,
			 uint32_t seed)
{
	const uint32_t n_heads   = 16u;
	const uint32_t n_kv      = 4u;
	const uint32_t head_dim  = 128u;
	const uint32_t rot_dim   = 64u;
	const uint32_t conv_k    = 4u;
	const uint32_t ssm_kh    = 16u;
	const uint32_t ssm_vh    = 32u;
	const uint32_t ssm_kd    = 128u;
	const uint32_t ssm_vd    = 128u;
	const uint32_t ssm_inner = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv   = 2u * ssm_kh * ssm_kd + ssm_inner;

	FastGgufWriter w;
	w.add_string("general.architecture", "qwen35moe");
	w.add_u32("qwen35moe.block_count", n_layers);
	w.add_u32("qwen35moe.embedding_length", d_model);
	w.add_u32("qwen35moe.attention.head_count", n_heads);
	w.add_u32("qwen35moe.attention.head_count_kv", n_kv);
	w.add_u32("qwen35moe.attention.key_length", head_dim);
	w.add_u32("qwen35moe.attention.value_length", head_dim);
	w.add_u32("qwen35moe.rope.dimension_count", rot_dim);
	w.add_u32("qwen35moe.full_attention_interval", 4u);
	w.add_u32("qwen35moe.ssm.conv_kernel", conv_k);
	w.add_u32("qwen35moe.ssm.state_size", ssm_kd);
	w.add_u32("qwen35moe.ssm.group_count", ssm_kh);
	w.add_u32("qwen35moe.ssm.time_step_rank", ssm_vh);
	w.add_u32("qwen35moe.ssm.inner_size", ssm_inner);
	w.add_u32("qwen35moe.expert_count", n_experts);
	w.add_u32("qwen35moe.expert_used_count", top_k);
	w.add_u32("qwen35moe.expert_feed_forward_length", d_ff_exp);
	w.add_u32("qwen35moe.expert_shared_feed_forward_length", d_ff_exp);
	w.add_u32("qwen35moe.context_length", ctx_len);
	w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35moe.rope.freq_base", 10000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_quant_tensor("token_embd.weight", {d_model, vocab}, qtype, seed + 1u, 0.1f);
	w.add_f32_const("output_norm.weight", {d_model}, 1.0f);
	w.add_quant_tensor("output.weight", {d_model, vocab}, qtype, seed + 2u, s);

	std::vector<float> ssm_a(ssm_vh, -0.5f);
	for (uint32_t l = 0; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t ls = seed + 300u * (l + 1u);
		w.add_f32_const(p + "attn_norm.weight", {d_model}, 1.0f);
		w.add_f32_const(p + "post_attention_norm.weight", {d_model}, 1.0f);
		const bool is_full = ((l + 1u) % 4u) == 0u;
		if (!is_full) {
			w.add_quant_tensor(p + "attn_qkv.weight", {d_model, ssm_qkv}, qtype, ls + 1u, s);
			w.add_quant_tensor(p + "attn_gate.weight", {d_model, ssm_inner}, qtype, ls + 2u, s);
			w.add_quant_tensor(p + "ssm_alpha.weight", {d_model, ssm_vh}, GgmlType::F32, ls + 3u, s);
			w.add_quant_tensor(p + "ssm_beta.weight", {d_model, ssm_vh}, GgmlType::F32, ls + 4u, s);
			w.add_f32_const(p + "ssm_dt.bias", {ssm_vh}, 0.1f);
			w.add_f32_vec(p + "ssm_a", {ssm_vh}, ssm_a);
			w.add_quant_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, GgmlType::F32, ls + 5u, 0.1f);
			w.add_f32_const(p + "ssm_norm.weight", {ssm_vd}, 1.0f);
			w.add_quant_tensor(p + "ssm_out.weight", {ssm_inner, d_model}, qtype, ls + 6u, s);
		} else {
			w.add_f32_const(p + "attn_q_norm.weight", {head_dim}, 1.0f);
			w.add_f32_const(p + "attn_k_norm.weight", {head_dim}, 1.0f);
			w.add_quant_tensor(p + "attn_q.weight", {d_model, 2u * n_heads * head_dim}, qtype, ls + 1u, s);
			w.add_quant_tensor(p + "attn_k.weight", {d_model, n_kv * head_dim}, qtype, ls + 2u, s);
			w.add_quant_tensor(p + "attn_v.weight", {d_model, n_kv * head_dim}, qtype, ls + 3u, s);
			w.add_quant_tensor(p + "attn_output.weight", {n_heads * head_dim, d_model}, qtype, ls + 4u, s);
		}
		w.add_quant_tensor(p + "ffn_gate_inp.weight", {d_model, n_experts}, GgmlType::F32, ls + 7u, 0.1f);
		w.add_quant_tensor(p + "ffn_gate_exps.weight", {d_model, d_ff_exp, n_experts}, qtype, ls + 8u, s);
		w.add_quant_tensor(p + "ffn_up_exps.weight", {d_model, d_ff_exp, n_experts}, qtype, ls + 9u, s);
		w.add_quant_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d_model, n_experts}, qtype, ls + 10u, s);
		w.add_f32_const(p + "ffn_gate_inp_shexp.weight", {d_model}, 0.1f);
		w.add_quant_tensor(p + "ffn_gate_shexp.weight", {d_model, d_ff_exp}, qtype, ls + 11u, s);
		w.add_quant_tensor(p + "ffn_up_shexp.weight", {d_model, d_ff_exp}, qtype, ls + 12u, s);
		w.add_quant_tensor(p + "ffn_down_shexp.weight", {d_ff_exp, d_model}, qtype, ls + 13u, s);
	}
	return w.write(path);
}

std::vector<int32_t> make_cold_prompt(uint32_t prompt_len, uint32_t vocab, uint32_t salt)
{
	const uint32_t span = (vocab > 2u) ? (vocab - 2u) : 1u;
	std::vector<int32_t> prompt(prompt_len);
	for (uint32_t t = 0u; t < prompt_len; t++) {
		const uint32_t raw = (t == 0u)
					     ? salt
					     : (t * 131u + salt * 17u);
		prompt[t] = static_cast<int32_t>(raw % span) + 2;
	}
	return prompt;
}

int run_one_iteration(DualGpuEngine &eng,
		      uint32_t prompt_len,
		      uint32_t vocab,
		      uint32_t iter_salt_base,
		      uint32_t gen_tokens,
		      uint32_t batch_size,
		      JsonValue &out_case_json,
		      std::string *err)
{
	if (PerfProfiler *p = eng.perf_profiler_mut())
		p->reset();

	if (batch_size <= 1u) {
		GenerateRequest req;
		req.prompt_ids = make_cold_prompt(prompt_len, vocab, iter_salt_base);
		req.max_tokens = gen_tokens;
		RunStats st{};
		int rc = eng.generate(req, st, nullptr, err);
		if (rc != 0)
			return rc;
		if (st.prefix_cache_hit || st.cached_prompt_tokens > 0u) {
			if (err)
				*err = "unexpected prefix cache hit during cold prefill (" +
				       std::to_string(st.cached_prompt_tokens) + " cached tokens)";
			return -EIO;
		}
	} else {
		double batch_pre_ms = 0.0;
		double batch_dec_ms = 0.0;
		uint32_t completed = 0u;
		int first_rc = 0;
		std::string first_err;
		double max_pre = 0.0;
		uint32_t total_p = 0u, total_g = 0u, total_dec = 0u;
		for (uint32_t b = 0u; b < batch_size; b++) {
			BatchSubmitItem item{};
			item.req.prompt_ids = make_cold_prompt(prompt_len, vocab, iter_salt_base + b);
			item.req.max_tokens = gen_tokens;
			item.on_done = [&](int slot_rc, const RunStats &st, const std::string &serr) {
				completed++;
				if (slot_rc != 0 && first_rc == 0) {
					first_rc  = slot_rc;
					first_err = serr;
				} else if ((st.prefix_cache_hit || st.cached_prompt_tokens > 0u) && first_rc == 0) {
					first_rc  = -EIO;
					first_err = "unexpected prefix cache hit during cold batched prefill (" +
						    std::to_string(st.cached_prompt_tokens) + " cached tokens)";
				}
				max_pre  = std::max(max_pre, st.prefill_ms);
				total_p += st.prompt_tokens;
				total_g += st.generated_tokens;
				if (st.generated_tokens > 1u)
					total_dec += (st.generated_tokens - 1u);
			};
			int src = eng.submit_batch_request(std::move(item));
			if (src != 0) {
				if (err)
					*err = "submit_batch_request failed";
				return src;
			}
		}
		std::string step_err;
		while (completed < batch_size) {
			bool more = eng.step_batch(&step_err, false);
			const BatchRuntimeStatus bs = eng.batch_status();
			batch_pre_ms += bs.last_step_prefill_ms;
			batch_dec_ms += bs.last_step_decode_ms;
			if (!more && completed < batch_size) {
				if (err)
					*err = step_err.empty() ? "batch stalled" : step_err;
				return -EIO;
			}
		}
		if (first_rc != 0) {
			if (err)
				*err = first_err;
			return first_rc;
		}
		if (PerfProfiler *p = eng.perf_profiler_mut()) {
			p->set_throughput(batch_pre_ms, batch_dec_ms, max_pre,
					  total_p, total_g, static_cast<int32_t>(total_dec));
		}
	}

	const PerfProfiler *prof = eng.perf_profiler();
	if (!prof)
		return -EINVAL;
	out_case_json = prof->to_json();
	return 0;
}

int run_self_test()
{
	ScopedTempDir td;
	const std::string model_path = td.path + "/tiny_dense.gguf";
	constexpr uint32_t kSelfVocab = 32u;
	if (!build_dense_qwen3(model_path, GgmlType::F32, 2u, 32u, 2u, 2u, 16u, 64u, kSelfVocab, 64u, 42u)) {
		std::fprintf(stderr, "bench_engine_e2e --self-test: failed to write tiny GGUF\n");
		return 1;
	}
	EngineOptions opts;
	opts.mode               = ExecMode::SingleCpu;
	opts.model_path         = model_path;
	opts.context_len        = 64u;
	opts.max_tokens         = 4u;
	opts.max_batch_size     = 2u;
	opts.temperature        = 0.0f;
	opts.prefix_cache_slots = 0u;
	opts.profile            = true;

	DualGpuEngine eng;
	std::string err;
	if (eng.init(opts, &err) != 0) {
		std::fprintf(stderr, "bench_engine_e2e --self-test: init failed: %s\n", err.c_str());
		return 1;
	}
	/* Prompt length 24 > kKvBlockSize (16) exercises CoW KV-block pinning across repeats/slots. */
	JsonValue warmup_j, cj, cj_b2;
	if (run_one_iteration(eng, 24u, kSelfVocab, 0u, 4u, 1u, warmup_j, &err) != 0 ||
	    run_one_iteration(eng, 24u, kSelfVocab, 1u, 4u, 1u, cj, &err) != 0 ||
	    run_one_iteration(eng, 24u, kSelfVocab, 2u, 4u, 2u, cj_b2, &err) != 0) {
		std::fprintf(stderr, "bench_engine_e2e --self-test: run failed: %s\n", err.c_str());
		eng.shutdown();
		return 1;
	}
	eng.shutdown();
	cj["name"] = "selftest_dense_cpu_b1";
	JsonValue suite = JsonValue::make_object();
	suite["schema_version"] = static_cast<int64_t>(1);
	suite["suite"]          = "bench_engine_e2e_selftest";
	JsonValue cases = JsonValue::make_array();
	cases.push_back(std::move(cj));
	suite["cases"] = std::move(cases);

	const std::string out_json = json_dumps_python(suite, {.indent = 2});
	JsonValue reparsed;
	if (json_parse(out_json, reparsed, &err) != 0 ||
	    reparsed.find("schema_version")->as_int() != 1 ||
	    reparsed.find("cases")->as_array().size() != 1u) {
		std::fprintf(stderr, "bench_engine_e2e --self-test: JSON validation failed: %s\n", err.c_str());
		return 1;
	}
	std::printf("[PASS] bench_engine_e2e --self-test\n");
	return 0;
}

std::vector<std::string> split_csv(const std::string &s)
{
	std::vector<std::string> out;
	std::stringstream ss(s);
	std::string item;
	while (std::getline(ss, item, ',')) {
		if (!item.empty())
			out.push_back(item);
	}
	return out;
}

bool csv_matches(const std::vector<std::string> &filter, const std::string &val)
{
	if (filter.empty())
		return true;
	for (const auto &f : filter) {
		if (f == "all" || f == val)
			return true;
	}
	return false;
}

GgmlType parse_fmt_ggml(const std::string &fmt)
{
	if (fmt == "gguf:q4_k") return GgmlType::Q4_K;
	if (fmt == "gguf:q8_0") return GgmlType::Q8_0;
	if (fmt == "gguf:f16")  return GgmlType::F16;
	return GgmlType::Unknown;
}

void print_usage(const char *prog)
{
	std::fprintf(stderr,
		"Usage: %s [options]\n"
		"  --self-test                  Run fast CPU smoke check and exit\n"
		"  --backend metal|hip|both     Target backend family (default: metal)\n"
		"  --mode <csv|all>             Modes filter (single-metal,single-hip,layer-split,expert-split,prefill-decode,speculative)\n"
		"  --arch <csv|all>             Architectures: dense,hybrid,moe (default: dense,hybrid,moe)\n"
		"  --format <csv|all>           Synthetic GGUF formats: gguf:q4_k,gguf:q8_0,gguf:f16 (default: gguf:q4_k)\n"
		"  --context short|long|all     short (128->64), long (2048->64), or all (default: all)\n"
		"  --batch 1|4|all              Batch sizes: 1, 4, or all (default: all)\n"
		"  --gen-tokens <N>             Decode token budget per request (default: 64)\n"
		"  --prefill-chunk <N>          Prefill chunk size (default: 128)\n"
		"  --kv-type f16|q8_0|q4_0      KV cache format (default: f16)\n"
		"  --profile-ops                Enable inside-layer 6-bucket op breakdown\n"
		"  --trace-dir <dir>            Optional directory to save per-case median Perfetto trace JSONs\n"
		"  --quick                      1 warmup + 1 measured run (default: 1 warmup + 3 runs)\n"
		"  --out <path.json>            Write schema_version 1 suite JSON\n",
		prog ? prog : "bench_engine_e2e");
}

} /* anonymous namespace */

int main(int argc, char **argv)
{
	std::string backend = "metal";
	std::string mode_csv = "all";
	std::string arch_csv = "dense,hybrid,moe";
	std::string fmt_csv  = "gguf:q4_k";
	std::string ctx_sel  = "all";
	std::string bat_sel  = "all";
	std::string out_path;
	std::string trace_dir;
	uint32_t prefill_chunk = 128u;
	uint32_t gen_tokens    = 64u;
	KvCacheType kv_type = KvCacheType::F16;
	bool profile_ops = false;
	bool quick       = false;

	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		auto req = [&](const char *f) -> const char * {
			if (i + 1 >= argc) {
				std::fprintf(stderr, "Error: %s requires a value\n", f);
				return nullptr;
			}
			return argv[++i];
		};
		if (a == "--help" || a == "-h") {
			print_usage(argv[0]);
			return 0;
		} else if (a == "--self-test") {
			return run_self_test();
		} else if (a == "--backend") {
			const char *v = req("--backend");
			if (!v) return 2;
			backend = v;
		} else if (a == "--mode") {
			const char *v = req("--mode");
			if (!v) return 2;
			mode_csv = v;
		} else if (a == "--arch") {
			const char *v = req("--arch");
			if (!v) return 2;
			arch_csv = v;
		} else if (a == "--format") {
			const char *v = req("--format");
			if (!v) return 2;
			fmt_csv = v;
		} else if (a == "--context") {
			const char *v = req("--context");
			if (!v) return 2;
			ctx_sel = v;
		} else if (a == "--batch") {
			const char *v = req("--batch");
			if (!v) return 2;
			bat_sel = v;
		} else if (a == "--gen-tokens") {
			const char *v = req("--gen-tokens");
			if (!v || !cli::parse_u32(v, gen_tokens) || gen_tokens == 0u) {
				std::fprintf(stderr, "Error: invalid --gen-tokens\n");
				return 2;
			}
		} else if (a == "--prefill-chunk") {
			const char *v = req("--prefill-chunk");
			if (!v || !cli::parse_u32(v, prefill_chunk) || prefill_chunk == 0u) {
				std::fprintf(stderr, "Error: invalid --prefill-chunk\n");
				return 2;
			}
		} else if (a == "--kv-type") {
			const char *v = req("--kv-type");
			if (!v || !cli::parse_kv_type(v, kv_type)) {
				std::fprintf(stderr, "Error: invalid --kv-type\n");
				return 2;
			}
		} else if (a == "--profile-ops") {
			profile_ops = true;
		} else if (a == "--trace-dir") {
			const char *v = req("--trace-dir");
			if (!v || v[0] == '\0') return 2;
			trace_dir = v;
		} else if (a == "--quick") {
			quick = true;
		} else if (a == "--out") {
			const char *v = req("--out");
			if (!v || v[0] == '\0') return 2;
			out_path = v;
		} else {
			std::fprintf(stderr, "Error: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	std::vector<ExecMode> modes;
	if (backend == "metal") {
		modes = {ExecMode::SingleMetal};
	} else if (backend == "hip") {
		modes = {ExecMode::SingleHip};
	} else if (backend == "both") {
		modes = {ExecMode::SingleMetal, ExecMode::SingleHip, ExecMode::LayerSplit,
			 ExecMode::ExpertSplit, ExecMode::PrefillDecode, ExecMode::Speculative};
	} else {
		std::fprintf(stderr, "Error: --backend must be metal|hip|both\n");
		return 2;
	}

	const auto mode_filter = split_csv(mode_csv);
	const auto arch_filter = split_csv(arch_csv);
	const auto fmt_filter  = split_csv(fmt_csv);
	const std::vector<std::string> all_arches = {"dense", "hybrid", "moe"};
	const std::vector<std::string> all_fmts   = {"gguf:q4_k", "gguf:q8_0", "gguf:f16"};
	const std::vector<std::string> valid_modes = {
		"single-metal", "single-hip", "layer-split",
		"expert-split", "prefill-decode", "speculative"
	};

	auto validate_tokens = [](const char *flag, const std::vector<std::string> &toks,
				  const std::vector<std::string> &allowed) -> bool {
		if (toks.empty()) {
			std::fprintf(stderr, "Error: %s cannot be empty\n", flag);
			return false;
		}
		for (const auto &t : toks) {
			if (t == "all")
				continue;
			if (std::find(allowed.begin(), allowed.end(), t) == allowed.end()) {
				std::fprintf(stderr, "Error: invalid %s value '%s'\n", flag, t.c_str());
				return false;
			}
		}
		return true;
	};
	if (!validate_tokens("--mode", mode_filter, valid_modes) ||
	    !validate_tokens("--arch", arch_filter, all_arches) ||
	    !validate_tokens("--format", fmt_filter, all_fmts))
		return 2;

	std::vector<std::pair<std::string, uint32_t>> contexts;
	if (ctx_sel == "short")
		contexts.push_back({"short", 128u});
	else if (ctx_sel == "long")
		contexts.push_back({"long", 2048u});
	else if (ctx_sel == "all") {
		contexts.push_back({"short", 128u});
		contexts.push_back({"long", 2048u});
	} else {
		std::fprintf(stderr, "Error: invalid --context '%s' (expected short|long|all)\n", ctx_sel.c_str());
		return 2;
	}

	std::vector<uint32_t> batches;
	if (bat_sel == "1")
		batches.push_back(1u);
	else if (bat_sel == "4")
		batches.push_back(4u);
	else if (bat_sel == "all") {
		batches.push_back(1u);
		batches.push_back(4u);
	} else {
		std::fprintf(stderr, "Error: invalid --batch '%s' (expected 1|4|all)\n", bat_sel.c_str());
		return 2;
	}

	ScopedTempDir td;
	if (!trace_dir.empty()) {
		std::error_code ec;
		std::filesystem::create_directories(trace_dir, ec);
		if (ec) {
			std::fprintf(stderr, "Error: failed creating --trace-dir '%s': %s\n",
				     trace_dir.c_str(), ec.message().c_str());
			return 1;
		}
	}

	JsonValue suite = JsonValue::make_object();
	suite["schema_version"] = static_cast<int64_t>(1);
	suite["suite"]          = "bench_engine_e2e";
	JsonValue cases_arr = JsonValue::make_array();

	const uint32_t n_measured = quick ? 1u : 3u;
	const uint32_t ctx_len    = std::max<uint32_t>(2560u, 2048u + gen_tokens + 256u);
	for (const auto &arch : all_arches) {
		if (!csv_matches(arch_filter, arch))
			continue;
		for (const auto &fmt : all_fmts) {
			if (!csv_matches(fmt_filter, fmt))
				continue;
			const GgmlType qtype = parse_fmt_ggml(fmt);
			if (qtype == GgmlType::Unknown)
				continue;

			const std::string model_path = td.path + "/" + arch + "_" +
						       std::to_string(static_cast<uint32_t>(qtype)) + ".gguf";
			const std::string draft_path = td.path + "/" + arch + "_draft_" +
						       std::to_string(static_cast<uint32_t>(qtype)) + ".gguf";

			bool built = false;
			if (arch == "dense") {
				built = build_dense_qwen3(model_path, qtype, 16u, 2048u, 16u, 4u, 128u, 5632u,
							  32768u, ctx_len, 1001u);
			} else if (arch == "hybrid") {
				built = build_hybrid_qwen35(model_path, qtype, 12u, 2048u, 5632u, 32768u, ctx_len, 2001u);
			} else if (arch == "moe") {
				built = build_moe_qwen35moe(model_path, qtype, 12u, 2048u, 64u, 8u, 1024u, 32768u, ctx_len, 3001u);
			}
			if (!built) {
				std::fprintf(stderr, "Error: failed synthesizing %s/%s checkpoint\n",
					     arch.c_str(), fmt.c_str());
				return 1;
			}
			bool has_draft = false;

			for (ExecMode mode : modes) {
				const std::string mname = exec_mode_name(mode);
				if (!csv_matches(mode_filter, mname))
					continue;
				if (mode == ExecMode::ExpertSplit && arch != "moe")
					continue;
				if (mode == ExecMode::Speculative && arch != "dense")
					continue;
				if (mode == ExecMode::Speculative && !has_draft) {
					if (!build_dense_qwen3(draft_path, qtype, 4u, 2048u, 16u, 4u, 128u, 5632u,
							       32768u, ctx_len, 1099u))
						return 1;
					has_draft = true;
				}

				for (const auto &[ctx_name, prompt_len] : contexts) {
					for (uint32_t B : batches) {
						if ((mode == ExecMode::PrefillDecode || mode == ExecMode::Speculative) && B > 1u)
							continue;

						const std::string cname = arch + "_" + fmt + "_" + mname + "_" +
									  ctx_name + "_b" + std::to_string(B);

						EngineOptions opts;
						cli::apply_engine_env_defaults(opts);
						opts.mode               = mode;
						opts.model_path         = model_path;
						if (mode == ExecMode::Speculative) {
							opts.draft_model_path = draft_path;
							opts.draft_mode       = DraftMode::External;
							opts.draft_gpu        = GpuChoice::Hip;
							opts.target_gpu       = GpuChoice::Metal;
						} else if (mode == ExecMode::ExpertSplit) {
							opts.first_gpu  = GpuChoice::Metal;
							opts.second_gpu = GpuChoice::Hip;
						}
						opts.context_len        = ctx_len;
						opts.max_tokens         = gen_tokens;
						opts.prefill_chunk      = prefill_chunk;
						opts.max_batch_size     = B;
						opts.kv_type_k          = kv_type;
						opts.kv_type_v          = kv_type;
						opts.temperature        = 0.0f;
						opts.prefix_cache_slots = 0u;
						opts.profile            = true;
						opts.profile_ops        = profile_ops;

						DualGpuEngine eng;
						std::string err;
						int rc = eng.init(opts, &err);
						if (rc != 0) {
							std::fprintf(stderr, "[FAIL] %s: init failed (%d): %s\n",
								     cname.c_str(), rc, err.c_str());
							return 1;
						}

						constexpr uint32_t kBenchVocab = 32768u;
						const uint32_t salt_stride = std::max<uint32_t>(1u, B);

						/* 1 warmup iteration (distinct prompt salt so measured runs stay cold) */
						JsonValue warmup_j;
						rc = run_one_iteration(eng, prompt_len, kBenchVocab, 0u, 8u, B, warmup_j, &err);
						if (rc != 0) {
							std::fprintf(stderr, "[FAIL] %s: warmup failed (%d): %s\n",
								     cname.c_str(), rc, err.c_str());
							eng.shutdown();
							return 1;
						}

						/* N measured iterations; select median by decode_tok_s */
						std::vector<JsonValue> runs;
						runs.reserve(n_measured);
						std::vector<std::string> run_traces;
						for (uint32_t r = 0; r < n_measured; r++) {
							JsonValue rj;
							rc = run_one_iteration(eng, prompt_len, kBenchVocab,
									       (r + 1u) * salt_stride,
									       gen_tokens, B, rj, &err);
							if (rc != 0) {
								std::fprintf(stderr, "[FAIL] %s: run %u failed (%d): %s\n",
									     cname.c_str(), r, rc, err.c_str());
								eng.shutdown();
								return 1;
							}
							if (!trace_dir.empty() && eng.perf_profiler()) {
								const std::string tmp_t = td.path + "/trace_r" + std::to_string(r) + ".json";
								std::string terr;
								if (eng.perf_profiler()->write_trace_json(tmp_t, &terr) != 0) {
									std::fprintf(stderr, "Error writing trace: %s\n", terr.c_str());
									eng.shutdown();
									return 1;
								}
								run_traces.push_back(tmp_t);
							}
							runs.push_back(std::move(rj));
						}

						std::vector<size_t> order(runs.size());
						for (size_t k = 0; k < order.size(); k++)
							order[k] = k;
						std::sort(order.begin(), order.end(), [&](size_t a_i, size_t b_i) {
							return runs[a_i].find("throughput")->find("decode_tok_s")->as_double() <
							       runs[b_i].find("throughput")->find("decode_tok_s")->as_double();
						});
						const size_t med_idx = order[order.size() / 2u];
						JsonValue best = runs[med_idx];
						best["name"] = cname;

						if (!trace_dir.empty() && med_idx < run_traces.size()) {
							const std::string tpath = trace_dir + "/" + cname + ".trace.json";
							std::error_code ec;
							std::filesystem::copy_file(run_traces[med_idx], tpath,
										   std::filesystem::copy_options::overwrite_existing, ec);
							if (ec) {
								std::fprintf(stderr, "Error saving trace '%s': %s\n",
									     tpath.c_str(), ec.message().c_str());
								eng.shutdown();
								return 1;
							}
						}

						const JsonValue *tp = best.find("throughput");
						std::printf("[BENCH] %-42s prefill=%8.1f tok/s  decode=%7.2f tok/s  "
							    "ttft=%7.1f ms  p50=%6.2f ms  p95=%6.2f ms\n",
							    cname.c_str(),
							    tp->find("prefill_tok_s")->as_double(),
							    tp->find("decode_tok_s")->as_double(),
							    tp->find("ttft_ms")->as_double(),
							    tp->find("decode_step_p50_ms")->as_double(),
							    tp->find("decode_step_p95_ms")->as_double());
						std::fflush(stdout);

						cases_arr.push_back(std::move(best));
						eng.shutdown();
					}
				}
			}
		}
	}

	if (cases_arr.as_array().empty()) {
		std::fprintf(stderr, "Error: no benchmark cases matched the selected filters\n");
		return 1;
	}

	suite["cases"] = std::move(cases_arr);
	if (!out_path.empty()) {
		const std::string text = json_dumps_python(suite, {.indent = 2}) + "\n";
		std::FILE *fp = std::fopen(out_path.c_str(), "wb");
		if (!fp) {
			std::fprintf(stderr, "Error: failed opening '%s': %s\n",
				     out_path.c_str(), std::strerror(errno));
			return 1;
		}
		if (std::fwrite(text.data(), 1u, text.size(), fp) != text.size()) {
			std::fprintf(stderr, "Error: failed writing '%s': %s\n",
				     out_path.c_str(), std::strerror(errno));
			std::fclose(fp);
			return 1;
		}
		if (std::fclose(fp) != 0) {
			std::fprintf(stderr, "Error: failed closing '%s': %s\n",
				     out_path.c_str(), std::strerror(errno));
			return 1;
		}
	}
	return 0;
}
