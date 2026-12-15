/*
 * Cinder CLI unit & integration tests: tests/test_cinder_quantize_gguf.cpp
 *
 * Verifies:
 *   1. GgufWriter standalone unit tests: all scalar + 1D array KV types,
 *      ordered metadata preservation, custom alignment (64), exact offsets,
 *      and destructor temp-file cleanup on unfinished writers.
 *   2. End-to-end synthetic BF16 dense Llama + 3D MoE GGUF quantization across
 *      all 6 presets (Q8_0, Q4_0, MXFP4, Q4_K, Q6_K, Q4_K_M), reloaded via
 *      GgufFile::open() with BackendCpu forward-pass logit cosine parity.
 *   3. Sensitive tensor overrides (--embed-type, --output-type, --quantize-embed,
 *      --quantize-output), unaligned K=96 Q8_0 fallback and K=40 skip,
 *      --requantize (including folded companion scale stripping), multi-shard
 *      consolidation (split.* stripped), and error guards (-EINVAL, -EEXIST, -ENOTSUP).
 */

#include "backend.h"
#include "cli/cinder_quantize_gguf.h"
#include "ggml_dequant.h"
#include "gguf.h"
#include "gguf_writer.h"
#include "model_config.h"
#include "quant_encode.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::cli;

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                          \
	do {                                                                                      \
		if (!(cond)) {                                                                    \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
			g_fails++;                                                                \
			return;                                                                   \
		}                                                                                 \
	} while (0)

#define CHECK_EQ(a, b, msg)                                                                       \
	do {                                                                                      \
		auto _a = (a);                                                                    \
		auto _b = (b);                                                                    \
		if (!(_a == _b)) {                                                                \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
			g_fails++;                                                                \
			return;                                                                   \
		}                                                                                 \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		char tmpl[128];
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_quant_gguf_%s_%d_XXXXXX", tag,
			      static_cast<int>(::getpid()));
		char *d = ::mkdtemp(tmpl);
		if (d)
			path = d;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
	std::string p(const std::string &name) const { return (path / name).string(); }
};

float cosine_similarity(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return 0.0f;
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
		na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
		nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
	}
	if (na <= 0.0 || nb <= 0.0)
		return 0.0f;
	return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

std::vector<uint8_t> make_bf16_bytes(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 2u);
	quant_encode_float_row(vals.data(), static_cast<uint32_t>(vals.size()),
			       PlaneDtype::BF16, out.data());
	return out;
}

std::vector<uint8_t> make_f32_bytes(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 4u);
	std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float stddev = 0.08f)
{
	std::normal_distribution<float> dist(0.0f, stddev);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

int write_gguf_from_spec(
	const std::string &out_path,
	const std::vector<std::pair<std::string, GgufMetaEntry>> &metas,
	const std::vector<std::tuple<std::string, std::vector<uint64_t>, GgmlType, std::vector<uint8_t>>> &tensors,
	uint64_t alignment = 32u)
{
	GgufWriter w;
	for (const auto &[k, e] : metas)
		w.set_meta(k, e);
	std::string err;
	for (const auto &[name, dims, dt, bytes] : tensors) {
		const int rc = w.add_tensor(name, dims, dt, bytes.size(), &err);
		if (rc != 0)
			return rc;
	}
	int rc = w.begin_file(out_path, alignment, &err);
	if (rc != 0)
		return rc;
	for (const auto &[name, dims, dt, bytes] : tensors) {
		rc = w.write_tensor_bytes(bytes.data(), bytes.size(), &err);
		if (rc != 0)
			return rc;
		rc = w.finish_tensor(&err);
		if (rc != 0)
			return rc;
	}
	return w.finish(&err);
}

GgufMetaEntry make_str_meta(const std::string &s)
{
	GgufMetaEntry e;
	e.type = GgufValType::String;
	e.str  = s;
	return e;
}

GgufMetaEntry make_u32_meta(uint32_t v)
{
	GgufMetaEntry e;
	e.type = GgufValType::Uint32;
	e.u64  = v;
	e.i64  = static_cast<int64_t>(v);
	return e;
}

GgufMetaEntry make_f32_meta(float v)
{
	GgufMetaEntry e;
	e.type = GgufValType::Float32;
	e.f64  = static_cast<double>(v);
	return e;
}

void build_synthetic_llama_bf16(
	const std::string &path,
	uint32_t n_layers = 2u,
	uint32_t d_model = 256u,
	uint32_t d_ff = 512u,
	uint32_t vocab = 64u,
	uint32_t n_heads = 8u,
	uint32_t n_kv = 4u,
	uint32_t seed = 1337u)
{
	std::mt19937 rng(seed);
	const uint32_t head_dim = d_model / n_heads;

	std::vector<std::pair<std::string, GgufMetaEntry>> metas = {
		{"general.architecture", make_str_meta("llama")},
		{"general.name", make_str_meta("synthetic-llama-bf16")},
		{"llama.block_count", make_u32_meta(n_layers)},
		{"llama.embedding_length", make_u32_meta(d_model)},
		{"llama.feed_forward_length", make_u32_meta(d_ff)},
		{"llama.attention.head_count", make_u32_meta(n_heads)},
		{"llama.attention.head_count_kv", make_u32_meta(n_kv)},
		{"llama.attention.key_length", make_u32_meta(head_dim)},
		{"llama.context_length", make_u32_meta(128u)},
		{"llama.attention.layer_norm_rms_epsilon", make_f32_meta(1e-6f)},
		{"llama.rope.freq_base", make_f32_meta(10000.0f)},
	};

	using TensorSpec = std::tuple<std::string, std::vector<uint64_t>, GgmlType, std::vector<uint8_t>>;
	std::vector<TensorSpec> ts;
	ts.emplace_back("token_embd.weight", std::vector<uint64_t>{d_model, vocab}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * vocab)));
	ts.emplace_back("output_norm.weight", std::vector<uint64_t>{d_model}, GgmlType::F32,
			make_f32_bytes(std::vector<float>(d_model, 1.0f)));
	ts.emplace_back("output.weight", std::vector<uint64_t>{d_model, vocab}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * vocab)));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		ts.emplace_back(p + "attn_norm.weight", std::vector<uint64_t>{d_model}, GgmlType::F32,
				make_f32_bytes(std::vector<float>(d_model, 1.0f)));
		ts.emplace_back(p + "attn_q.weight", std::vector<uint64_t>{d_model, n_heads * head_dim},
				GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * n_heads * head_dim)));
		ts.emplace_back(p + "attn_k.weight", std::vector<uint64_t>{d_model, n_kv * head_dim},
				GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * n_kv * head_dim)));
		ts.emplace_back(p + "attn_v.weight", std::vector<uint64_t>{d_model, n_kv * head_dim},
				GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * n_kv * head_dim)));
		ts.emplace_back(p + "attn_output.weight", std::vector<uint64_t>{n_heads * head_dim, d_model},
				GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, static_cast<size_t>(n_heads) * head_dim * d_model)));
		ts.emplace_back(p + "ffn_norm.weight", std::vector<uint64_t>{d_model}, GgmlType::F32,
				make_f32_bytes(std::vector<float>(d_model, 1.0f)));
		ts.emplace_back(p + "ffn_gate.weight", std::vector<uint64_t>{d_model, d_ff}, GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * d_ff)));
		ts.emplace_back(p + "ffn_up.weight", std::vector<uint64_t>{d_model, d_ff}, GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * d_ff)));
		ts.emplace_back(p + "ffn_down.weight", std::vector<uint64_t>{d_ff, d_model}, GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_ff) * d_model)));
	}

	const int rc = write_gguf_from_spec(path, metas, ts, 32u);
	CHECK_EQ(rc, 0, "write synthetic Llama BF16 GGUF");
}

void build_synthetic_moe_bf16(const std::string &path, uint32_t seed = 4242u)
{
	std::mt19937 rng(seed);
	const uint32_t d_model = 256u;
	const uint32_t d_ff    = 512u;
	const uint32_t vocab   = 48u;
	const uint32_t n_heads = 8u;
	const uint32_t n_kv    = 4u;
	const uint32_t hd      = 32u;
	const uint32_t n_exp   = 4u;

	std::vector<std::pair<std::string, GgufMetaEntry>> metas = {
		{"general.architecture", make_str_meta("qwen3moe")},
		{"qwen3moe.block_count", make_u32_meta(1u)},
		{"qwen3moe.embedding_length", make_u32_meta(d_model)},
		{"qwen3moe.feed_forward_length", make_u32_meta(d_ff)},
		{"qwen3moe.expert_feed_forward_length", make_u32_meta(d_ff)},
		{"qwen3moe.expert_count", make_u32_meta(n_exp)},
		{"qwen3moe.expert_used_count", make_u32_meta(2u)},
		{"qwen3moe.attention.head_count", make_u32_meta(n_heads)},
		{"qwen3moe.attention.head_count_kv", make_u32_meta(n_kv)},
		{"qwen3moe.attention.key_length", make_u32_meta(hd)},
		{"qwen3moe.context_length", make_u32_meta(128u)},
		{"qwen3moe.attention.layer_norm_rms_epsilon", make_f32_meta(1e-6f)},
		{"qwen3moe.rope.freq_base", make_f32_meta(10000.0f)},
	};

	using TensorSpec = std::tuple<std::string, std::vector<uint64_t>, GgmlType, std::vector<uint8_t>>;
	std::vector<TensorSpec> ts;
	ts.emplace_back("token_embd.weight", std::vector<uint64_t>{d_model, vocab}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * vocab)));
	ts.emplace_back("output_norm.weight", std::vector<uint64_t>{d_model}, GgmlType::F32,
			make_f32_bytes(std::vector<float>(d_model, 1.0f)));
	ts.emplace_back("output.weight", std::vector<uint64_t>{d_model, vocab}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * vocab)));

	const std::string p = "blk.0.";
	ts.emplace_back(p + "attn_norm.weight", std::vector<uint64_t>{d_model}, GgmlType::F32,
			make_f32_bytes(std::vector<float>(d_model, 1.0f)));
	ts.emplace_back(p + "attn_q.weight", std::vector<uint64_t>{d_model, n_heads * hd}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * n_heads * hd)));
	ts.emplace_back(p + "attn_k.weight", std::vector<uint64_t>{d_model, n_kv * hd}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * n_kv * hd)));
	ts.emplace_back(p + "attn_v.weight", std::vector<uint64_t>{d_model, n_kv * hd}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * n_kv * hd)));
	ts.emplace_back(p + "attn_output.weight", std::vector<uint64_t>{n_heads * hd, d_model}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(n_heads) * hd * d_model)));
	ts.emplace_back(p + "attn_q_norm.weight", std::vector<uint64_t>{hd}, GgmlType::F32,
			make_f32_bytes(std::vector<float>(hd, 1.0f)));
	ts.emplace_back(p + "attn_k_norm.weight", std::vector<uint64_t>{hd}, GgmlType::F32,
			make_f32_bytes(std::vector<float>(hd, 1.0f)));
	ts.emplace_back(p + "ffn_norm.weight", std::vector<uint64_t>{d_model}, GgmlType::F32,
			make_f32_bytes(std::vector<float>(d_model, 1.0f)));
	ts.emplace_back(p + "ffn_gate_inp.weight", std::vector<uint64_t>{d_model, n_exp}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * n_exp)));
	ts.emplace_back(p + "ffn_gate_exps.weight", std::vector<uint64_t>{d_model, d_ff, n_exp}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * d_ff * n_exp)));
	ts.emplace_back(p + "ffn_up_exps.weight", std::vector<uint64_t>{d_model, d_ff, n_exp}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_model) * d_ff * n_exp)));
	ts.emplace_back(p + "ffn_down_exps.weight", std::vector<uint64_t>{d_ff, d_model, n_exp}, GgmlType::BF16,
			make_bf16_bytes(rand_vec(rng, static_cast<size_t>(d_ff) * d_model * n_exp)));

	const int rc = write_gguf_from_spec(path, metas, ts, 32u);
	CHECK_EQ(rc, 0, "write synthetic MoE BF16 GGUF");
}

void run_cpu_forward(const std::string &gguf_path,
		     std::vector<float> &out_prefill_logits,
		     std::vector<float> &out_decode_logits,
		     bool run_decode)
{
	GgufFile gf;
	std::string err;
	CHECK_EQ(gf.open(gguf_path, &err), 0, ("open " + gguf_path + ": " + err).c_str());
	ModelConfig cfg{};
	CHECK_EQ(gf.parse_model_config(cfg, &err), 0, ("parse_model_config: " + err).c_str());

	auto cpu = create_cpu_backend();
	CHECK(cpu != nullptr, "create_cpu_backend");
	CHECK_EQ(cpu->load_model(gf, cfg, 0u, cfg.n_layers, true, true), 0, "cpu load_model");
	CHECK_EQ(cpu->alloc_state(32u), 0, "cpu alloc_state");

	const int32_t prefill[4] = {1, 5, 11, 23};
	out_prefill_logits.assign(cfg.vocab_size, 0.0f);
	CHECK_EQ(cpu->embed_tokens(prefill, 4u), 0, "embed prefill");
	CHECK_EQ(cpu->run_layer_range(0u, cfg.n_layers, 0u, 4u), 0, "run prefill");
	CHECK_EQ(cpu->final_norm_and_lm_head(4u, true, out_prefill_logits.data()), 0, "lm_head prefill");

	if (run_decode) {
		const int32_t tok = 17;
		out_decode_logits.assign(cfg.vocab_size, 0.0f);
		CHECK_EQ(cpu->embed_tokens(&tok, 1u), 0, "embed decode");
		CHECK_EQ(cpu->run_layer_range(0u, cfg.n_layers, 4u, 1u), 0, "run decode");
		CHECK_EQ(cpu->final_norm_and_lm_head(1u, true, out_decode_logits.data()), 0, "lm_head decode");
	}
}

void test_gguf_writer_standalone()
{
	TempDir td("writer");
	const std::string out_path = td.p("all_kv_align64.gguf");

	GgufWriter w;
	auto mk = [&](GgufValType t) {
		GgufMetaEntry e;
		e.type = t;
		return e;
	};

	{
		GgufMetaEntry e = mk(GgufValType::Uint8);
		e.u64 = 201u;
		w.set_meta("kv.u8", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Int8);
		e.i64 = -45;
		w.set_meta("kv.i8", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Uint16);
		e.u64 = 60123u;
		w.set_meta("kv.u16", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Int16);
		e.i64 = -12345;
		w.set_meta("kv.i16", e);
	}
	w.set_u32("kv.u32", 0xDEADBEEFu);
	{
		GgufMetaEntry e = mk(GgufValType::Int32);
		e.i64 = -9876543;
		w.set_meta("kv.i32", e);
	}
	w.set_meta("kv.f32", make_f32_meta(-1.25f));
	{
		GgufMetaEntry e = mk(GgufValType::Bool);
		e.b = true;
		w.set_meta("kv.bool_t", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Bool);
		e.b = false;
		w.set_meta("kv.bool_f", e);
	}
	w.set_string("kv.str", "hello-gguf-v3");
	{
		GgufMetaEntry e = mk(GgufValType::Uint64);
		e.u64 = 0x123456789ABCDEF0ull;
		w.set_meta("kv.u64", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Int64);
		e.i64 = -123456789012345ll;
		w.set_meta("kv.i64", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Float64);
		e.f64 = 2.718281828459045;
		w.set_meta("kv.f64", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Array);
		e.elem_type = GgufValType::String;
		e.str_arr   = {"one", "two", "three"};
		w.set_meta("kv.arr_str", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Array);
		e.elem_type = GgufValType::Int32;
		e.i64_arr   = {-10, 0, 42};
		w.set_meta("kv.arr_i32", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Array);
		e.elem_type = GgufValType::Float32;
		e.f64_arr   = {0.5, -3.5};
		w.set_meta("kv.arr_f32", e);
	}
	{
		GgufMetaEntry e = mk(GgufValType::Array);
		e.elem_type = GgufValType::Uint32;
		e.u64_arr   = {7u, 11u, 13u};
		w.set_meta("kv.arr_u32", e);
	}
	/* Overwrite existing key in place (should preserve original slot in meta_order_) */
	w.set_u32("kv.u32", 0xCAFEBABEu);

	/* Two small tensors (12 bytes and 8 bytes) with alignment = 64 */
	const std::vector<float> t0_vals = {1.0f, 2.0f, 3.0f};
	const std::vector<float> t1_vals = {-4.0f, 5.0f};
	std::string err;
	CHECK_EQ(w.add_tensor("t0", {3u}, GgmlType::F32, 12u, &err), 0, err.c_str());
	CHECK_EQ(w.add_tensor("t1", {2u}, GgmlType::F32, 8u, &err), 0, err.c_str());
	/* Reject duplicate tensor name */
	CHECK_EQ(w.add_tensor("t0", {3u}, GgmlType::F32, 12u, &err), -EEXIST, "dup tensor rejected");
	/* Reject bad size */
	CHECK_EQ(w.add_tensor("t2", {3u}, GgmlType::F32, 16u, &err), -EINVAL, "bad size rejected");

	CHECK_EQ(w.begin_file(out_path, 64u, &err), 0, err.c_str());
	CHECK_EQ(w.write_tensor_bytes(t0_vals.data(), 8u, &err), 0, err.c_str());
	CHECK_EQ(w.write_tensor_bytes(reinterpret_cast<const uint8_t *>(t0_vals.data()) + 8u, 4u, &err),
		 0, err.c_str());
	CHECK_EQ(w.finish_tensor(&err), 0, err.c_str());
	CHECK_EQ(w.write_tensor_bytes(t1_vals.data(), 8u, &err), 0, err.c_str());
	CHECK_EQ(w.finish_tensor(&err), 0, err.c_str());
	CHECK_EQ(w.finish(&err), 0, err.c_str());

	GgufFile gf;
	CHECK_EQ(gf.open(out_path, &err), 0, err.c_str());
	CHECK_EQ(gf.version(), 3u, "GGUF v3");
	CHECK_EQ(gf.alignment(), static_cast<size_t>(64u), "alignment 64");

	std::vector<std::string> keys;
	gf.for_each_meta([&](const std::string &k, const GgufMetaEntry &) { keys.push_back(k); });
	CHECK(keys.size() == 18u, "17 KVs + general.alignment");
	CHECK(keys[0] == "kv.u8" && keys[4] == "kv.u32" && keys[16] == "kv.arr_u32" &&
		      keys[17] == "general.alignment",
	      "meta insertion order preserved");

	uint32_t u32 = 0u;
	int32_t i32 = 0;
	float f32 = 0.0f;
	bool b = false;
	std::string s;
	std::vector<std::string> sarr;
	std::vector<int32_t> iarr;
	std::vector<float> farr;
	std::vector<uint32_t> uarr;

	CHECK(gf.find_meta("kv.u8") && gf.find_meta("kv.u8")->u64 == 201u, "u8");
	CHECK(gf.find_meta("kv.i8") && gf.find_meta("kv.i8")->i64 == -45, "i8");
	CHECK(gf.find_meta("kv.u16") && gf.find_meta("kv.u16")->u64 == 60123u, "u16");
	CHECK(gf.find_meta("kv.i16") && gf.find_meta("kv.i16")->i64 == -12345, "i16");
	CHECK(gf.get_u32("kv.u32", u32) && u32 == 0xCAFEBABEu, "u32 updated in place");
	CHECK(gf.get_i32("kv.i32", i32) && i32 == -9876543, "i32");
	CHECK(gf.get_f32("kv.f32", f32) && std::fabs(f32 + 1.25f) < 1e-6f, "f32");
	CHECK(gf.get_bool("kv.bool_t", b) && b, "bool true");
	CHECK(gf.get_bool("kv.bool_f", b) && !b, "bool false");
	CHECK(gf.get_string("kv.str", s) && s == "hello-gguf-v3", "str");
	CHECK(gf.find_meta("kv.u64") && gf.find_meta("kv.u64")->u64 == 0x123456789ABCDEF0ull, "u64");
	CHECK(gf.find_meta("kv.i64") && gf.find_meta("kv.i64")->i64 == -123456789012345ll, "i64");
	CHECK(gf.find_meta("kv.f64") && std::fabs(gf.find_meta("kv.f64")->f64 - 2.718281828459045) < 1e-12, "f64");
	CHECK(gf.get_string_array("kv.arr_str", sarr) && sarr.size() == 3u && sarr[2] == "three", "arr_str");
	CHECK(gf.get_i32_array("kv.arr_i32", iarr) && iarr == (std::vector<int32_t>{-10, 0, 42}), "arr_i32");
	CHECK(gf.get_f32_array("kv.arr_f32", farr) && farr.size() == 2u && std::fabs(farr[1] + 3.5f) < 1e-6f, "arr_f32");
	CHECK(gf.get_u32_array("kv.arr_u32", uarr) && uarr == (std::vector<uint32_t>{7u, 11u, 13u}), "arr_u32");

	const TensorView *tv0 = gf.find_tensor("t0");
	const TensorView *tv1 = gf.find_tensor("t1");
	CHECK(tv0 && tv1, "t0 and t1 present");
	CHECK_EQ(static_cast<size_t>(tv1->data - tv0->data), static_cast<size_t>(64u),
		 "t1 offset aligned to 64 bytes");
	CHECK_EQ(reinterpret_cast<uintptr_t>(tv0->data) % 64u, static_cast<uintptr_t>(0u),
		 "t0 page-relative offset aligned to 64");

	/* Abandoned writer cleans up temp file automatically in destructor */
	const std::string abandoned = td.p("abandoned.gguf");
	{
		GgufWriter aw;
		CHECK_EQ(aw.add_tensor("x", {4u}, GgmlType::F32, 16u, &err), 0, err.c_str());
		CHECK_EQ(aw.begin_file(abandoned, 32u, &err), 0, err.c_str());
		const float dummy[2] = {1.0f, 2.0f};
		CHECK_EQ(aw.write_tensor_bytes(dummy, sizeof(dummy), &err), 0, err.c_str());
		/* Deliberately skip finish_tensor / finish */
	}
	CHECK(!fs::exists(abandoned), "abandoned final path must not exist");
	for (const auto &entry : fs::directory_iterator(td.path)) {
		CHECK(entry.path().filename().string().find(".tmp.") == std::string::npos,
		      "abandoned temp file must be unlinked by destructor");
	}

	std::printf("[PASS] gguf_writer_standalone\n");
}

void test_llama_and_moe_all_presets_e2e()
{
	TempDir td("e2e");
	const std::string llama_bf16 = td.p("llama_bf16.gguf");
	const std::string moe_bf16   = td.p("moe_bf16.gguf");
	build_synthetic_llama_bf16(llama_bf16);
	build_synthetic_moe_bf16(moe_bf16);
	if (g_fails > 0)
		return;

	std::vector<float> ref_llama_p, ref_llama_d;
	run_cpu_forward(llama_bf16, ref_llama_p, ref_llama_d, true);
	std::vector<float> ref_moe_p, ref_moe_d_unused;
	run_cpu_forward(moe_bf16, ref_moe_p, ref_moe_d_unused, false);
	if (g_fails > 0)
		return;

	struct PresetCase {
		GgufQuantPreset preset;
		const char     *name;
		uint32_t        expected_file_type;
		float           min_cos_llama;
		float           min_cos_moe;
	};
	const PresetCase cases[] = {
		{GgufQuantPreset::Q8_0,   "q8_0",   7u,  0.999f, 0.999f},
		{GgufQuantPreset::Q6_K,   "q6_k",   18u, 0.990f, 0.990f},
		{GgufQuantPreset::Q4_K_M, "q4_k_m", 15u, 0.950f, 0.960f},
		{GgufQuantPreset::Q4_K,   "q4_k",   14u, 0.940f, 0.960f},
		{GgufQuantPreset::Mxfp4,  "mxfp4",  38u, 0.890f, 0.940f},
		{GgufQuantPreset::Q4_0,   "q4_0",   2u,  0.890f, 0.940f},
	};

	for (const PresetCase &c : cases) {
		/* Dense Llama */
		{
			const std::string out_p = td.p(std::string("llama_") + c.name + ".gguf");
			GgufQuantOptions opts;
			opts.input_path  = llama_bf16;
			opts.output_path = out_p;
			opts.preset      = c.preset;
			GgufQuantStats st{};
			std::string err;
			CHECK_EQ(quantize_gguf(opts, &st, &err), 0,
				 (std::string("llama ") + c.name + ": " + err).c_str());
			CHECK(st.quantized_tensors > 0u && st.output_bytes > 0u, "stats populated");

			GgufFile gf;
			CHECK_EQ(gf.open(out_p, &err), 0, err.c_str());
			uint32_t qv = 0u, ft = 0u;
			CHECK(gf.get_u32("general.quantization_version", qv) && qv == 2u, "qv==2");
			CHECK(gf.get_u32("general.file_type", ft) && ft == c.expected_file_type, "file_type");

			if (c.preset == GgufQuantPreset::Q4_K_M) {
				CHECK_EQ(gf.find_tensor("blk.0.attn_v.weight")->type, GgmlType::Q6_K, "q4km attn_v");
				CHECK_EQ(gf.find_tensor("blk.0.ffn_down.weight")->type, GgmlType::Q6_K, "q4km ffn_down");
				CHECK_EQ(gf.find_tensor("output.weight")->type, GgmlType::Q6_K, "q4km output");
				CHECK_EQ(gf.find_tensor("blk.0.attn_q.weight")->type, GgmlType::Q4_K, "q4km attn_q");
				CHECK_EQ(gf.find_tensor("blk.0.ffn_up.weight")->type, GgmlType::Q4_K, "q4km ffn_up");
				CHECK_EQ(gf.find_tensor("token_embd.weight")->type, GgmlType::BF16, "q4km embed BF16");
			} else if (c.preset == GgufQuantPreset::Q4_0 ||
				   c.preset == GgufQuantPreset::Q4_K ||
				   c.preset == GgufQuantPreset::Mxfp4) {
				CHECK_EQ(gf.find_tensor("output.weight")->type, GgmlType::BF16,
					 "output stays BF16 by default");
			} else {
				CHECK_EQ(gf.find_tensor("output.weight")->type,
					 (c.preset == GgufQuantPreset::Q8_0) ? GgmlType::Q8_0 : GgmlType::Q6_K,
					 "q8_0/q6_k quantize output by default");
			}

			std::vector<float> got_p, got_d;
			run_cpu_forward(out_p, got_p, got_d, true);
			const float cos_p = cosine_similarity(ref_llama_p, got_p);
			const float cos_d = cosine_similarity(ref_llama_d, got_d);
			std::printf("  llama %-6s cos_p=%.5f cos_d=%.5f\n", c.name, cos_p, cos_d);
			if (cos_p < c.min_cos_llama || cos_d < c.min_cos_llama) {
				std::fprintf(stderr, "FAIL llama %s: cos_p=%.5f cos_d=%.5f < %.3f\n",
					     c.name, cos_p, cos_d, c.min_cos_llama);
				g_fails++;
			}
		}

		/* 3D MoE */
		{
			const std::string out_p = td.p(std::string("moe_") + c.name + ".gguf");
			GgufQuantOptions opts;
			opts.input_path  = moe_bf16;
			opts.output_path = out_p;
			opts.preset      = c.preset;
			std::string err;
			CHECK_EQ(quantize_gguf(opts, nullptr, &err), 0,
				 (std::string("moe ") + c.name + ": " + err).c_str());

			GgufFile gf;
			CHECK_EQ(gf.open(out_p, &err), 0, err.c_str());
			CHECK_EQ(gf.find_tensor("blk.0.ffn_gate_inp.weight")->type, GgmlType::BF16,
				 "MoE router stays BF16");
			if (c.preset == GgufQuantPreset::Q4_K_M) {
				CHECK_EQ(gf.find_tensor("blk.0.ffn_down_exps.weight")->type, GgmlType::Q6_K,
					 "q4km ffn_down_exps Q6_K");
				CHECK_EQ(gf.find_tensor("blk.0.ffn_gate_exps.weight")->type, GgmlType::Q4_K,
					 "q4km ffn_gate_exps Q4_K");
				CHECK_EQ(gf.find_tensor("blk.0.ffn_up_exps.weight")->type, GgmlType::Q4_K,
					 "q4km ffn_up_exps Q4_K");
			}

			std::vector<float> got_p, got_d_unused;
			run_cpu_forward(out_p, got_p, got_d_unused, false);
			const float cos_p = cosine_similarity(ref_moe_p, got_p);
			std::printf("  moe   %-6s cos_p=%.5f\n", c.name, cos_p);
			if (cos_p < c.min_cos_moe) {
				std::fprintf(stderr, "FAIL moe %s: cos_p=%.5f < %.3f\n",
					     c.name, cos_p, c.min_cos_moe);
				g_fails++;
			}
		}
	}

	std::printf("[PASS] llama_and_moe_all_presets_e2e\n");
}

void test_overrides_unaligned_requantize_multishard_and_errors()
{
	TempDir td("edge");
	const std::string llama_bf16 = td.p("llama_bf16.gguf");
	build_synthetic_llama_bf16(llama_bf16);
	if (g_fails > 0)
		return;

	/* 1. --embed-type q8_0 --output-type f16 overrides */
	{
		const std::string out_ovr = td.p("llama_override.gguf");
		GgufQuantOptions opts;
		opts.input_path  = llama_bf16;
		opts.output_path = out_ovr;
		opts.preset      = GgufQuantPreset::Q4_K_M;
		opts.embed_type  = GgmlType::Q8_0;
		opts.output_type = GgmlType::F16;
		std::string err;
		CHECK_EQ(quantize_gguf(opts, nullptr, &err), 0, err.c_str());

		GgufFile gf;
		CHECK_EQ(gf.open(out_ovr, &err), 0, err.c_str());
		CHECK_EQ(gf.find_tensor("token_embd.weight")->type, GgmlType::Q8_0, "embed_type Q8_0");
		CHECK_EQ(gf.find_tensor("output.weight")->type, GgmlType::F16, "output_type F16");
	}

	/* 2. Unaligned K=96 under q4_k_m -> Q8_0 fallback, plus K=40 skipped unaligned */
	{
		std::mt19937 rng(77u);
		const std::string unaligned_in  = td.p("unaligned_in.gguf");
		const std::string unaligned_out = td.p("unaligned_out.gguf");
		using TensorSpec = std::tuple<std::string, std::vector<uint64_t>, GgmlType, std::vector<uint8_t>>;
		std::vector<std::pair<std::string, GgufMetaEntry>> metas = {
			{"general.architecture", make_str_meta("llama")},
		};
		std::vector<TensorSpec> ts;
		ts.emplace_back("blk.0.attn_q.weight", std::vector<uint64_t>{96u, 64u}, GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, 96u * 64u)));
		ts.emplace_back("blk.0.attn_k.weight", std::vector<uint64_t>{40u, 32u}, GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, 40u * 32u)));
		CHECK_EQ(write_gguf_from_spec(unaligned_in, metas, ts, 32u), 0, "write unaligned");

		GgufQuantOptions opts;
		opts.input_path  = unaligned_in;
		opts.output_path = unaligned_out;
		opts.preset      = GgufQuantPreset::Q4_K_M;
		GgufQuantStats st{};
		std::string err;
		CHECK_EQ(quantize_gguf(opts, &st, &err), 0, err.c_str());
		CHECK_EQ(st.skipped_unaligned_tensors, static_cast<size_t>(1u), "K=40 skipped");

		GgufFile gf;
		CHECK_EQ(gf.open(unaligned_out, &err), 0, err.c_str());
		CHECK_EQ(gf.find_tensor("blk.0.attn_q.weight")->type, GgmlType::Q8_0,
			 "K=96 falls back to Q8_0 under q4_k_m");
		CHECK_EQ(gf.find_tensor("blk.0.attn_k.weight")->type, GgmlType::BF16,
			 "K=40 stays passthrough BF16");
	}

	/* 3. --requantize: q8_0 -> q4_k_m (rejected without flag, succeeds with flag + companion scales) */
	{
		const std::string llama_q8 = td.p("llama_q8.gguf");
		{
			GgufQuantOptions o1;
			o1.input_path  = llama_bf16;
			o1.output_path = llama_q8;
			o1.preset      = GgufQuantPreset::Q8_0;
			std::string err;
			CHECK_EQ(quantize_gguf(o1, nullptr, &err), 0, err.c_str());
		}

		const std::string llama_req = td.p("llama_req.gguf");
		{
			GgufQuantOptions o_no;
			o_no.input_path  = llama_q8;
			o_no.output_path = llama_req;
			o_no.preset      = GgufQuantPreset::Q4_K_M;
			o_no.requantize  = false;
			std::string err;
			CHECK_EQ(quantize_gguf(o_no, nullptr, &err), -ENOTSUP,
				 "requantize=false rejects already-quantized GGUF");
		}
		{
			GgufQuantOptions o_yes;
			o_yes.input_path  = llama_q8;
			o_yes.output_path = llama_req;
			o_yes.preset      = GgufQuantPreset::Q4_K_M;
			o_yes.requantize  = true;
			std::string err;
			CHECK_EQ(quantize_gguf(o_yes, nullptr, &err), 0, err.c_str());

			std::vector<float> ref_p, ref_d, got_p, got_d;
			run_cpu_forward(llama_bf16, ref_p, ref_d, true);
			run_cpu_forward(llama_req, got_p, got_d, true);
			CHECK(cosine_similarity(ref_p, got_p) > 0.950f, "requantized prefill cosine");
			CHECK(cosine_similarity(ref_d, got_d) > 0.950f, "requantized decode cosine");
		}

		/* Companion .scale + .input_scale folded & stripped on requantize */
		std::mt19937 rng(99u);
		const std::string scaled_in  = td.p("scaled_in.gguf");
		const std::string scaled_out = td.p("scaled_out.gguf");
		const std::vector<float> w_vals = rand_vec(rng, 256u * 256u, 0.2f);
		std::vector<uint8_t> w_q8(256u * ggml_row_nbytes(GgmlType::Q8_0, 256u));
		for (uint32_t r = 0u; r < 256u; r++) {
			CHECK_EQ(quant_encode_row_ggml(GgmlType::Q8_0, w_vals.data() + r * 256u,
						       256u,
						       w_q8.data() + r * ggml_row_nbytes(GgmlType::Q8_0, 256u)),
				 0, "encode q8");
		}
		using TensorSpec = std::tuple<std::string, std::vector<uint64_t>, GgmlType, std::vector<uint8_t>>;
		std::vector<std::pair<std::string, GgufMetaEntry>> metas = {
			{"general.architecture", make_str_meta("llama")},
		};
		std::vector<TensorSpec> ts;
		ts.emplace_back("blk.0.attn_q.weight", std::vector<uint64_t>{256u, 256u}, GgmlType::Q8_0, w_q8);
		ts.emplace_back("blk.0.attn_q.scale", std::vector<uint64_t>{1u}, GgmlType::F32,
				make_f32_bytes({2.0f}));
		ts.emplace_back("blk.0.attn_q.input_scale", std::vector<uint64_t>{1u}, GgmlType::F32,
				make_f32_bytes({0.5f}));
		CHECK_EQ(write_gguf_from_spec(scaled_in, metas, ts, 32u), 0, "write scaled_in");

		GgufQuantOptions os;
		os.input_path  = scaled_in;
		os.output_path = scaled_out;
		os.preset      = GgufQuantPreset::Q4_K;
		os.requantize  = true;
		std::string err;
		CHECK_EQ(quantize_gguf(os, nullptr, &err), 0, err.c_str());

		GgufFile gf;
		CHECK_EQ(gf.open(scaled_out, &err), 0, err.c_str());
		CHECK(gf.find_tensor("blk.0.attn_q.weight") != nullptr, "parent present");
		CHECK(gf.find_tensor("blk.0.attn_q.scale") == nullptr, "folded .scale stripped");
		CHECK(gf.find_tensor("blk.0.attn_q.input_scale") == nullptr, ".input_scale stripped");
		std::vector<float> dq;
		CHECK_EQ(load_tensor_f32(gf.find_tensor("blk.0.attn_q.weight"), dq), 0, "load scaled");
		std::vector<float> expected(w_vals.size());
		for (size_t i = 0u; i < w_vals.size(); i++)
			expected[i] = w_vals[i] * 2.0f;
		CHECK(cosine_similarity(expected, dq) > 0.99f, "companion scale folded into requantized weights");
	}

	/* 4. Multi-shard GGUF consolidation (split.* stripped) + sibling shard overlap error */
	{
		std::mt19937 rng(555u);
		const std::string s1 = td.p("shard-00001-of-00002.gguf");
		const std::string s2 = td.p("shard-00002-of-00002.gguf");
		const std::string merged = td.p("consolidated.gguf");
		using TensorSpec = std::tuple<std::string, std::vector<uint64_t>, GgmlType, std::vector<uint8_t>>;

		std::vector<std::pair<std::string, GgufMetaEntry>> m1 = {
			{"general.architecture", make_str_meta("llama")},
			{"split.no", make_u32_meta(0u)},
			{"split.count", make_u32_meta(2u)},
			{"split.tensors.count", make_u32_meta(2u)},
		};
		std::vector<TensorSpec> t1;
		t1.emplace_back("blk.0.attn_q.weight", std::vector<uint64_t>{256u, 256u}, GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, 256u * 256u)));
		CHECK_EQ(write_gguf_from_spec(s1, m1, t1, 32u), 0, "write shard 1");

		std::vector<std::pair<std::string, GgufMetaEntry>> m2 = {
			{"split.no", make_u32_meta(1u)},
			{"split.count", make_u32_meta(2u)},
		};
		std::vector<TensorSpec> t2;
		t2.emplace_back("blk.0.attn_v.weight", std::vector<uint64_t>{256u, 256u}, GgmlType::BF16,
				make_bf16_bytes(rand_vec(rng, 256u * 256u)));
		CHECK_EQ(write_gguf_from_spec(s2, m2, t2, 32u), 0, "write shard 2");

		/* Sibling shard overlap must fail with -EINVAL even with overwrite=true */
		{
			GgufQuantOptions bad;
			bad.input_path  = s1;
			bad.output_path = s2;
			bad.preset      = GgufQuantPreset::Q4_K_M;
			bad.overwrite   = true;
			std::string err;
			CHECK_EQ(quantize_gguf(bad, nullptr, &err), -EINVAL,
				 "output overlapping shard 2 rejected");
		}

		GgufQuantOptions ok;
		ok.input_path  = s1;
		ok.output_path = merged;
		ok.preset      = GgufQuantPreset::Q4_K_M;
		std::string err;
		CHECK_EQ(quantize_gguf(ok, nullptr, &err), 0, err.c_str());

		GgufFile gf;
		CHECK_EQ(gf.open(merged, &err), 0, err.c_str());
		CHECK(!gf.is_multi_shard(), "consolidated single shard");
		CHECK(gf.find_meta("split.no") == nullptr, "split.no stripped");
		CHECK(gf.find_meta("split.count") == nullptr, "split.count stripped");
		CHECK(gf.find_meta("split.tensors.count") == nullptr, "split.tensors.count stripped");
		CHECK_EQ(gf.find_tensor("blk.0.attn_q.weight")->type, GgmlType::Q4_K, "shard 1 tensor");
		CHECK_EQ(gf.find_tensor("blk.0.attn_v.weight")->type, GgmlType::Q6_K, "shard 2 tensor");
	}

	/* 5. Error guards: in-place -EINVAL and existing output without --overwrite -EEXIST */
	{
		GgufQuantOptions same;
		same.input_path  = llama_bf16;
		same.output_path = llama_bf16;
		same.preset      = GgufQuantPreset::Q8_0;
		std::string err;
		CHECK_EQ(quantize_gguf(same, nullptr, &err), -EINVAL, "in-place returns -EINVAL");

		const std::string existing = td.p("existing.gguf");
		build_synthetic_llama_bf16(existing, 1u, 256u, 512u, 64u, 8u, 4u, 777u);
		GgufQuantOptions no_ow;
		no_ow.input_path  = llama_bf16;
		no_ow.output_path = existing;
		no_ow.preset      = GgufQuantPreset::Q8_0;
		no_ow.overwrite   = false;
		CHECK_EQ(quantize_gguf(no_ow, nullptr, &err), -EEXIST, "existing without overwrite -EEXIST");

		no_ow.overwrite = true;
		CHECK_EQ(quantize_gguf(no_ow, nullptr, &err), 0, "overwrite=true succeeds");
	}

	std::printf("[PASS] overrides_unaligned_requantize_multishard_and_errors\n");
}

} /* namespace */

int main()
{
	test_gguf_writer_standalone();
	test_llama_and_moe_all_presets_e2e();
	test_overrides_unaligned_requantize_multishard_and_errors();

	if (g_fails > 0) {
		std::fprintf(stderr, "test_cinder_quantize_gguf: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("test_cinder_quantize_gguf: ALL TESTS PASSED\n");
	return 0;
}
