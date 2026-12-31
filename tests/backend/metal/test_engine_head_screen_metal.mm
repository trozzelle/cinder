/*
 * Cinder: tests/test_engine_head_screen_metal.mm
 *
 * MetalResidencyTracker unit tests and live Apple Silicon Metal 3.1 / Metal 4
 * exact HeadScreen top-k parity tests across GGUF (F16, Q8_0, Q4_K) and
 * MLX Affine (4-bit g64) checkpoints, logit_scale / final_logit_softcap,
 * HeadScreenMode::Off, active LmHead LoRA bypass, and working-set headroom skip.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf_writer.h"
#include "fit/head_screen.h"
#include "base/json.h"
#include "formats/lora.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/metal_residency.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "quant/quant_encode.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		char tmpl[128];
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_hs_metal_%s_%d_XXXXXX", tag,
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
};

struct EnvGuard {
	std::string name;
	bool        had_prev = false;
	std::string prev_val;
	explicit EnvGuard(const char *n) : name(n)
	{
		const char *v = std::getenv(n);
		if (v) {
			had_prev = true;
			prev_val = v;
		}
	}
	~EnvGuard()
	{
		if (had_prev)
			::setenv(name.c_str(), prev_val.c_str(), 1);
		else
			::unsetenv(name.c_str());
	}
};

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_minimal_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	vocab["<pad>"] = 0;
	vocab["<eos>"] = 1;
	vocab["<bos>"] = 2;
	for (uint32_t i = 3u; i < vocab_size; i++)
		vocab["tok" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue model = JsonValue::make_object();
	model["type"]   = "BPE";
	model["vocab"]  = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue added = JsonValue::make_array();
	auto add_tok = [&](int64_t id, const char *content) {
		JsonValue o = JsonValue::make_object();
		o["id"]      = id;
		o["content"] = content;
		o["special"] = true;
		added.push_back(std::move(o));
	};
	add_tok(1, "<eos>");
	add_tok(2, "<bos>");
	JsonValue root = JsonValue::make_object();
	root["model"]        = std::move(model);
	root["added_tokens"] = std::move(added);
	write_text(dir / "tokenizer.json", json_stringify(root));
}

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void add_f16_sf_tensor(std::vector<SfTensor> &list,
		       const std::string &name,
		       std::vector<uint64_t> shape,
		       const std::vector<float> &vals)
{
	SfTensor t;
	t.name  = name;
	t.dtype = "F16";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * sizeof(uint16_t));
	for (size_t i = 0u; i < vals.size(); i++) {
		const uint16_t b = f32_to_f16(vals[i]);
		std::memcpy(t.bytes.data() + i * sizeof(uint16_t), &b, sizeof(uint16_t));
	}
	list.push_back(std::move(t));
}

void add_f32_sf_tensor(std::vector<SfTensor> &list,
		       const std::string &name,
		       std::vector<uint64_t> shape,
		       const std::vector<float> &vals)
{
	SfTensor t;
	t.name  = name;
	t.dtype = "F32";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * sizeof(float));
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	list.push_back(std::move(t));
}

void add_mlx_affine_sf_tensor(std::vector<SfTensor> &list,
			      const std::string &prefix,
			      uint32_t rows,
			      uint32_t cols,
			      uint32_t bits,
			      uint32_t group_size,
			      const std::vector<float> &vals)
{
	const uint32_t words_per_row  = (cols / 32u) * bits;
	const uint32_t groups_per_row = cols / group_size;

	SfTensor w, s, b;
	w.name  = prefix + ".weight";
	w.dtype = "U32";
	w.shape = {rows, words_per_row};
	w.bytes.resize(static_cast<size_t>(rows) * words_per_row * sizeof(uint32_t));

	s.name  = prefix + ".scales";
	s.dtype = "F16";
	s.shape = {rows, groups_per_row};
	s.bytes.resize(static_cast<size_t>(rows) * groups_per_row * sizeof(uint16_t));

	b.name  = prefix + ".biases";
	b.dtype = "F16";
	b.shape = {rows, groups_per_row};
	b.bytes.resize(static_cast<size_t>(rows) * groups_per_row * sizeof(uint16_t));

	for (uint32_t r = 0u; r < rows; r++) {
		quant_encode_row_mlx_affine(
			vals.data() + static_cast<size_t>(r) * cols,
			cols, bits, group_size,
			w.bytes.data() + static_cast<size_t>(r) * words_per_row * sizeof(uint32_t),
			s.bytes.data() + static_cast<size_t>(r) * groups_per_row * sizeof(uint16_t),
			b.bytes.data() + static_cast<size_t>(r) * groups_per_row * sizeof(uint16_t));
	}
	list.push_back(std::move(w));
	list.push_back(std::move(s));
	list.push_back(std::move(b));
}

void write_safetensors_file(const fs::path &p, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off  = 0u;
	for (const SfTensor &t : tensors) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(JsonValue(static_cast<int64_t>(d)));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(off)));
		offs.push_back(JsonValue(static_cast<int64_t>(off + t.bytes.size())));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
		off += t.bytes.size();
	}
	std::string hdr_str = json_stringify(hdr);
	while ((hdr_str.size() % 8u) != 0u)
		hdr_str.push_back(' ');
	uint64_t hdr_len = hdr_str.size();
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const SfTensor &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
			static_cast<std::streamsize>(t.bytes.size()));
}

std::vector<float> make_rand_vec(std::mt19937 &rng, size_t n, float stddev)
{
	std::normal_distribution<float> dist(0.0f, stddev);
	std::vector<float> out(n);
	for (float &v : out)
		v = dist(rng);
	return out;
}

std::vector<uint8_t> encode_ggml_matrix(const std::vector<float> &vals,
					uint32_t cols,
					uint32_t rows,
					GgmlType type)
{
	const size_t row_bytes = ggml_row_nbytes(type, cols);
	std::vector<uint8_t> out(row_bytes * rows, 0u);
	for (uint32_t r = 0u; r < rows; r++) {
		const float *row = vals.data() + static_cast<size_t>(r) * cols;
		uint8_t     *dst = out.data() + static_cast<size_t>(r) * row_bytes;
		if (type == GgmlType::F32) {
			std::memcpy(dst, row, static_cast<size_t>(cols) * sizeof(float));
		} else if (type == GgmlType::F16) {
			for (uint32_t c = 0u; c < cols; c++) {
				const uint16_t h = f32_to_f16(row[c]);
				std::memcpy(dst + static_cast<size_t>(c) * sizeof(uint16_t),
					    &h, sizeof(uint16_t));
			}
		} else {
			if (quant_encode_row_ggml(type, row, cols, dst) != 0)
				std::abort();
		}
	}
	return out;
}

void write_qwen3_gguf(const fs::path &out_path,
		      uint32_t vocab,
		      uint32_t K,
		      GgmlType head_type,
		      uint32_t seed)
{
	std::mt19937 rng(seed);
	const uint32_t n_layers = 1u;
	const uint32_t n_heads = 4u;
	const uint32_t n_kv_heads = 2u;
	const uint32_t head_dim = K / n_heads;
	const uint32_t d_ff = K;

	GgufWriter w;
	w.set_string("general.architecture", "qwen3");
	w.set_u32("qwen3.vocab_size", vocab);
	w.set_u32("qwen3.context_length", 256u);
	w.set_u32("qwen3.embedding_length", K);
	w.set_u32("qwen3.block_count", n_layers);
	w.set_u32("qwen3.feed_forward_length", d_ff);
	w.set_u32("qwen3.attention.head_count", n_heads);
	w.set_u32("qwen3.attention.head_count_kv", n_kv_heads);
	w.set_u32("qwen3.attention.key_length", head_dim);
	w.set_u32("qwen3.attention.value_length", head_dim);
	auto make_f32_meta = [](float v) {
		GgufMetaEntry e;
		e.type = GgufValType::Float32;
		e.f64  = static_cast<double>(v);
		return e;
	};
	w.set_meta("qwen3.attention.layer_norm_rms_epsilon", make_f32_meta(1e-6f));
	w.set_meta("qwen3.rope.freq_base", make_f32_meta(10000.0f));
	w.set_u32("tokenizer.ggml.bos_token_id", 2u);
	w.set_u32("tokenizer.ggml.eos_token_id", 1u);

	std::vector<std::string> toks(vocab);
	for (uint32_t i = 0u; i < vocab; i++)
		toks[i] = "t" + std::to_string(i);
	toks[0] = "<pad>";
	toks[1] = "<eos>";
	toks[2] = "<bos>";
	GgufMetaEntry tok_entry;
	tok_entry.type      = GgufValType::Array;
	tok_entry.elem_type = GgufValType::String;
	tok_entry.str_arr   = std::move(toks);
	w.set_meta("tokenizer.ggml.tokens", tok_entry);

	struct TensorData {
		std::vector<uint8_t> bytes;
	};
	std::vector<TensorData> payloads;
	auto add_mat = [&](const std::string &name, uint32_t cols, uint32_t rows,
			   GgmlType t, float sd) {
		auto vals = make_rand_vec(rng, static_cast<size_t>(cols) * rows, sd);
		auto enc  = encode_ggml_matrix(vals, cols, rows, t);
		w.add_tensor(name, {cols, rows}, t, enc.size());
		payloads.push_back(TensorData{std::move(enc)});
	};
	auto add_f32_1d = [&](const std::string &name, uint32_t n, float v) {
		std::vector<float> vals(n, v);
		std::vector<uint8_t> enc(vals.size() * sizeof(float));
		std::memcpy(enc.data(), vals.data(), enc.size());
		w.add_tensor(name, {n}, GgmlType::F32, enc.size());
		payloads.push_back(TensorData{std::move(enc)});
	};

	add_mat("token_embd.weight", K, vocab, GgmlType::F16, 0.25f);
	add_f32_1d("output_norm.weight", K, 1.0f);
	add_mat("output.weight", K, vocab, head_type, 0.08f);

	add_f32_1d("blk.0.attn_norm.weight", K, 1.0f);
	add_f32_1d("blk.0.ffn_norm.weight", K, 1.0f);
	add_f32_1d("blk.0.attn_q_norm.weight", head_dim, 1.0f);
	add_f32_1d("blk.0.attn_k_norm.weight", head_dim, 1.0f);
	add_mat("blk.0.attn_q.weight", K, n_heads * head_dim, head_type, 0.05f);
	add_mat("blk.0.attn_k.weight", K, n_kv_heads * head_dim, head_type, 0.05f);
	add_mat("blk.0.attn_v.weight", K, n_kv_heads * head_dim, head_type, 0.05f);
	add_mat("blk.0.attn_output.weight", n_heads * head_dim, K, head_type, 0.05f);
	add_mat("blk.0.ffn_gate.weight", K, d_ff, head_type, 0.05f);
	add_mat("blk.0.ffn_up.weight", K, d_ff, head_type, 0.05f);
	add_mat("blk.0.ffn_down.weight", d_ff, K, head_type, 0.05f);

	std::string err;
	if (w.begin_file(out_path.string(), 32u, &err) != 0) {
		std::fprintf(stderr, "GgufWriter begin_file failed: %s\n", err.c_str());
		std::abort();
	}
	for (const auto &p : payloads) {
		if (w.write_tensor_bytes(p.bytes.data(), p.bytes.size(), &err) != 0 ||
		    w.finish_tensor(&err) != 0) {
			std::fprintf(stderr, "GgufWriter write failed: %s\n", err.c_str());
			std::abort();
		}
	}
	if (w.finish(&err) != 0) {
		std::fprintf(stderr, "GgufWriter finish failed: %s\n", err.c_str());
		std::abort();
	}
}

void write_qwen3_mlx4_dir(const fs::path &dir,
			  uint32_t vocab,
			  uint32_t K,
			  uint32_t seed)
{
	std::mt19937 rng(seed);
	const uint32_t n_layers = 1u;
	const uint32_t n_heads = 4u;
	const uint32_t n_kv_heads = 2u;
	const uint32_t head_dim = K / n_heads;
	const uint32_t d_ff = K;
	const uint32_t bits = 4u;
	const uint32_t group_size = 64u;

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(vocab);
	cfg["num_hidden_layers"] = static_cast<int64_t>(n_layers);
	cfg["hidden_size"] = static_cast<int64_t>(K);
	cfg["intermediate_size"] = static_cast<int64_t>(d_ff);
	cfg["num_attention_heads"] = static_cast<int64_t>(n_heads);
	cfg["num_key_value_heads"] = static_cast<int64_t>(n_kv_heads);
	cfg["head_dim"] = static_cast<int64_t>(head_dim);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["max_position_embeddings"] = 256;
	cfg["bos_token_id"] = 2;
	cfg["eos_token_id"] = 1;
	cfg["tie_word_embeddings"] = false;
	JsonValue qcfg = JsonValue::make_object();
	qcfg["bits"]       = static_cast<int64_t>(bits);
	qcfg["group_size"] = static_cast<int64_t>(group_size);
	cfg["quantization"] = std::move(qcfg);
	write_text(dir / "config.json", json_stringify(cfg));
	write_minimal_tokenizer(dir, vocab);

	std::vector<SfTensor> ts;
	add_f16_sf_tensor(ts, "model.embed_tokens.weight", {vocab, K},
			  make_rand_vec(rng, static_cast<size_t>(vocab) * K, 0.25f));
	add_f32_sf_tensor(ts, "model.norm.weight", {K}, std::vector<float>(K, 1.0f));
	add_mlx_affine_sf_tensor(ts, "lm_head", vocab, K, bits, group_size,
				 make_rand_vec(rng, static_cast<size_t>(vocab) * K, 0.08f));

	const std::string lp = "model.layers.0.";
	add_f32_sf_tensor(ts, lp + "input_layernorm.weight", {K}, std::vector<float>(K, 1.0f));
	add_f32_sf_tensor(ts, lp + "post_attention_layernorm.weight", {K},
			  std::vector<float>(K, 1.0f));
	add_f32_sf_tensor(ts, lp + "self_attn.q_norm.weight", {head_dim},
			  std::vector<float>(head_dim, 1.0f));
	add_f32_sf_tensor(ts, lp + "self_attn.k_norm.weight", {head_dim},
			  std::vector<float>(head_dim, 1.0f));
	add_mlx_affine_sf_tensor(ts, lp + "self_attn.q_proj", n_heads * head_dim, K, bits,
				 group_size, make_rand_vec(rng, n_heads * head_dim * K, 0.05f));
	add_mlx_affine_sf_tensor(ts, lp + "self_attn.k_proj", n_kv_heads * head_dim, K, bits,
				 group_size, make_rand_vec(rng, n_kv_heads * head_dim * K, 0.05f));
	add_mlx_affine_sf_tensor(ts, lp + "self_attn.v_proj", n_kv_heads * head_dim, K, bits,
				 group_size, make_rand_vec(rng, n_kv_heads * head_dim * K, 0.05f));
	add_mlx_affine_sf_tensor(ts, lp + "self_attn.o_proj", K, n_heads * head_dim, bits,
				 group_size, make_rand_vec(rng, K * n_heads * head_dim, 0.05f));
	add_mlx_affine_sf_tensor(ts, lp + "mlp.gate_proj", d_ff, K, bits, group_size,
				 make_rand_vec(rng, d_ff * K, 0.05f));
	add_mlx_affine_sf_tensor(ts, lp + "mlp.up_proj", d_ff, K, bits, group_size,
				 make_rand_vec(rng, d_ff * K, 0.05f));
	add_mlx_affine_sf_tensor(ts, lp + "mlp.down_proj", K, d_ff, bits, group_size,
				 make_rand_vec(rng, K * d_ff, 0.05f));

	write_safetensors_file(dir / "model.safetensors", ts);
}

void test_metal_residency_tracker()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		CHECK(dev != nil, "MTLCreateSystemDefaultDevice");
		id<MTLCommandQueue> q = [dev newCommandQueue];
		CHECK(q != nil, "newCommandQueue");

		id<MTLBuffer> b1 = [dev newBufferWithLength:256u
						    options:MTLResourceStorageModeShared];
		id<MTLBuffer> b2 = [dev newBufferWithLength:512u
						    options:MTLResourceStorageModeShared];
		CHECK(b1 != nil && b2 != nil, "alloc test MTLBuffers");

		/* 1. Kill-switch CINDER_NO_METAL_RESIDENCY=1 */
		{
			EnvGuard eg("CINDER_NO_METAL_RESIDENCY");
			::setenv("CINDER_NO_METAL_RESIDENCY", "1", 1);
			MetalResidencyTracker t;
			t.init(dev, q, "cinder.test.disabled");
			CHECK(!t.enabled(), "kill-switch must disable MetalResidencyTracker");
			CHECK(t.tracked_count() == 0u, "disabled tracked_count must be 0");
			t.track(b1);
			CHECK(t.tracked_count() == 0u, "track on disabled tracker must be no-op");
			t.commit_if_dirty();
			CHECK(t.commit_count() == 0u, "commit on disabled tracker must be no-op");
			t.untrack(b1);
			t.shutdown();
		}

		/* 2. Active tracker: refcounting, commit_if_dirty O(1) skip, weight helpers, shutdown */
		{
			EnvGuard eg("CINDER_NO_METAL_RESIDENCY");
			::unsetenv("CINDER_NO_METAL_RESIDENCY");
			MetalResidencyTracker t;
			t.init(dev, q, "cinder.test.active");
			if (@available(macOS 15.0, *)) {
				if (t.enabled()) {
					CHECK(t.tracked_count() == 0u, "initial tracked_count == 0");
					CHECK(t.commit_count() == 0u, "initial commit_count == 0");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 0u,
					      "commit_if_dirty must be no-op when clean");

					t.track(b1);
					CHECK(t.tracked_count() == 1u, "track(b1) -> count 1");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 1u, "commit_count == 1 after b1");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 1u, "repeat commit_if_dirty is no-op");

					/* Duplicate track (aliased buffer) increments refcount only. */
					t.track(b1);
					CHECK(t.tracked_count() == 1u, "duplicate track keeps count 1");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 1u, "duplicate track is not dirty");

					t.track(b2);
					CHECK(t.tracked_count() == 2u, "track(b2) -> count 2");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 2u, "commit_count == 2 after b2");

					/* First untrack(b1) drops 2 -> 1 without removing allocation. */
					t.untrack(b1);
					CHECK(t.tracked_count() == 2u,
					      "untrack(b1) 2->1 must keep b1 tracked");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 2u,
					      "untrack(b1) 2->1 must not mark dirty");

					/* Second untrack(b1) drops 1 -> 0 and removes allocation. */
					t.untrack(b1);
					CHECK(t.tracked_count() == 1u,
					      "untrack(b1) 1->0 must remove b1");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 3u, "commit_count == 3 after remove");

					/* Weight helper refcounting over shared b2. */
					MetalWeight mw{};
					mw.n_planes = 2u;
					mw.bufs[0]  = b1;
					mw.bufs[1]  = b2;
					t.track_weight(mw);
					CHECK(t.tracked_count() == 2u, "track_weight tracks both planes");
					t.untrack(b2);
					CHECK(t.tracked_count() == 2u,
					      "untrack(b2) keeps b2 via mw refcount");
					t.untrack_weight(mw);
					CHECK(t.tracked_count() == 0u,
					      "untrack_weight drops remaining refs to 0");
					t.commit_if_dirty();
					CHECK(t.commit_count() == 4u, "commit_count == 4");

					/* Expert weight helper */
					MetalExpertWeight ew{};
					ew.n_planes  = 1u;
					ew.n_experts = 1u;
					ew.bufs[0]   = b1;
					t.track_expert_weight(ew);
					CHECK(t.tracked_count() == 1u, "track_expert_weight tracks plane");
					t.untrack_expert_weight(ew);
					CHECK(t.tracked_count() == 0u,
					      "untrack_expert_weight drops count to 0");

					t.shutdown();
					CHECK(!t.enabled(), "shutdown disables tracker");
					CHECK(t.tracked_count() == 0u, "shutdown clears refcounts");
				}
			}
		}

		[b1 release];
		[b2 release];
		[q release];
		[dev release];
	}
	std::printf("[PASS] metal_residency_tracker\n");
}

void verify_head_screen_parity(const char *label,
			       const std::string &model_path,
			       bool apply_scale_and_softcap,
			       bool drop_store_before_prepare)
{
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(model_path, store, &err) == 0 && store, err.c_str());

	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
	if (apply_scale_and_softcap) {
		cfg.logit_scale         = 0.25f;
		cfg.final_logit_softcap = 30.0f;
	}
	const uint32_t V = cfg.vocab_size;
	CHECK(V >= 512u && cfg.d_model == 256u, "expected V >= 512 and K == 256");

	auto mtl = create_metal_backend(nullptr);
	CHECK(mtl != nullptr, "create_metal_backend");
	mtl->set_head_screen_mode(HeadScreenMode::On);
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0,
	      "MetalBackend load_model");

	/* Prove prepare_head_screen does not hold a dangling ModelStore pointer. */
	if (drop_store_before_prepare)
		store.reset();

	mtl->prepare_head_screen(0u);

	KvPoolConfig kpc{};
	kpc.max_seq_len = 64u;
	kpc.max_slots   = 1u;
	kpc.kv_type_k   = KvCacheType::F16;
	kpc.kv_type_v   = KvCacheType::F16;
	CHECK(mtl->alloc_state_paged(kpc) == 0, "MetalBackend alloc_state_paged");

	const uint32_t token_counts[] = {1u, 4u, 8u};
	const uint32_t top_ks[]       = {1u, 16u, 64u, 256u};
	const bool     last_flags[]   = {false, true};

	uint32_t kv_pos = 0u;
	for (uint32_t n_tok : token_counts) {
		std::vector<int32_t> toks(n_tok);
		for (uint32_t t = 0u; t < n_tok; t++)
			toks[t] = static_cast<int32_t>((17u * (kv_pos + t) + 5u) % V);

		mtl->reset_slot(0u);
		CHECK(mtl->embed_tokens(toks.data(), n_tok) == 0, "embed_tokens");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n_tok) == 0,
		      "run_layer_range_slot");
		kv_pos += n_tok;

		for (bool last_only : last_flags) {
			const uint32_t out_rows_n = last_only ? 1u : n_tok;

			/* Brute-force Scalar FP32 reference from the exact same hidden states. */
			CHECK(mtl->set_matmul_path(MatmulPath::Scalar) == 0,
			      "set_matmul_path(Scalar)");
			std::vector<float> full_logits(static_cast<size_t>(out_rows_n) * V, 0.0f);
			CHECK(mtl->final_norm_and_lm_head(n_tok, last_only, full_logits.data()) == 0,
			      "final_norm_and_lm_head (Scalar ref)");

			CHECK(mtl->set_matmul_path(MatmulPath::Auto) == 0,
			      "set_matmul_path(Auto)");

			for (uint32_t top_k : top_ks) {
				std::vector<CompactLogitRow> got(out_rows_n);
				const int hs_rc = mtl->final_norm_and_lm_head_topk(
					n_tok, last_only, top_k, got.data());
				if (hs_rc != 0) {
					std::fprintf(stderr,
						     "[FAIL] %s n=%u last=%d top_k=%u hs_rc=%d\n",
						     label, n_tok, last_only ? 1 : 0, top_k, hs_rc);
					g_fails++;
					return;
				}

				const uint32_t expected_k = std::min(top_k, V);
				for (uint32_t r = 0u; r < out_rows_n; r++) {
					const CompactLogitRow &row = got[r];
					CHECK(row.count == expected_k, "CompactLogitRow count");

					const float *ref_row =
						full_logits.data() + static_cast<size_t>(r) * V;
					std::vector<std::pair<int32_t, float>> ref_sorted(V);
					for (uint32_t j = 0u; j < V; j++)
						ref_sorted[j] = {static_cast<int32_t>(j), ref_row[j]};
					std::sort(ref_sorted.begin(), ref_sorted.end(),
						  [](const auto &a, const auto &b) {
							  if (a.second != b.second)
								  return a.second > b.second;
							  return a.first < b.first;
						  });

					for (uint32_t i = 0u; i < row.count; i++) {
						const int32_t id  = row.ids[i];
						const float   val = row.logits[i];
						CHECK(id >= 0 && static_cast<uint32_t>(id) < V,
						      "HeadScreen token id in [0, V)");
						CHECK(std::isfinite(val), "HeadScreen logit finite");
						if (i > 0u) {
							const float   prev_v  = row.logits[i - 1u];
							const int32_t prev_id = row.ids[i - 1u];
							CHECK(prev_v > val ||
							      (prev_v == val && prev_id < id),
							      "HeadScreen output sorted desc");
						}
						const float exact_v = ref_row[id];
						const float err_abs = std::fabs(val - exact_v);
						const float kth_err =
							std::fabs(val - ref_sorted[i].second);
						if (err_abs > 1e-4f || kth_err > 1e-4f) {
							std::fprintf(stderr,
								     "[FAIL] %s n=%u last=%d top_k=%u row=%u rank=%u "
								     "got=(%d, %.6f) ref_id_val=%.6f ref_rank=(%d, %.6f)\n",
								     label, n_tok, last_only ? 1 : 0,
								     top_k, r, i, id, val, exact_v,
								     ref_sorted[i].first,
								     ref_sorted[i].second);
							g_fails++;
							return;
						}
						/* When adjacent ranks are clearly separated, exact ID must match. */
						const float gap_prev = (i > 0u)
							? std::fabs(ref_sorted[i - 1u].second - ref_sorted[i].second)
							: 1.0f;
						const float gap_next = (i + 1u < V)
							? std::fabs(ref_sorted[i].second - ref_sorted[i + 1u].second)
							: 1.0f;
						if (gap_prev > 1e-4f && gap_next > 1e-4f &&
						    id != ref_sorted[i].first) {
							std::fprintf(stderr,
								     "[FAIL] %s ID mismatch n=%u last=%d top_k=%u row=%u rank=%u "
								     "got=%d (%.6f) expected=%d (%.6f)\n",
								     label, n_tok, last_only ? 1 : 0,
								     top_k, r, i, id, val,
								     ref_sorted[i].first,
								     ref_sorted[i].second);
							g_fails++;
							return;
						}
					}
				}
			}
		}
	}

	/* Invalid top_k values bypass with -ENOTSUP */
	{
		CompactLogitRow row{};
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 0u, &row) == -ENOTSUP,
		      "top_k == 0 returns -ENOTSUP");
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, kCompactLogitMaxK + 1u, &row) ==
		      -ENOTSUP,
		      "top_k > kCompactLogitMaxK returns -ENOTSUP");
	}

	/* Runtime HeadScreenMode::Off bypasses with -ENOTSUP and recovers on re-enable */
	{
		CompactLogitRow row{};
		mtl->set_head_screen_mode(HeadScreenMode::Off);
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 16u, &row) == -ENOTSUP,
		      "HeadScreenMode::Off returns -ENOTSUP");
		mtl->set_head_screen_mode(HeadScreenMode::On);
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 16u, &row) == 0,
		      "re-enabling HeadScreenMode::On restores topk");
	}

	std::printf("[PASS] head_screen_parity: %s (V=%u, K=%u%s)\n", label, V, cfg.d_model,
		    apply_scale_and_softcap ? ", scaled+softcap" : "");
}

void test_bypass_and_budget_guards()
{
	TempDir dir("guards");
	const fs::path gguf_path = dir.path / "guard_f16.gguf";
	const uint32_t V = 2600u;
	const uint32_t K = 256u;
	write_qwen3_gguf(gguf_path, V, K, GgmlType::F16, 4242u);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(gguf_path.string(), store, &err) == 0 && store, err.c_str());
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());

	/* 1. HeadScreenMode::Off before load_model skips build and returns -ENOTSUP */
	{
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		mtl->set_head_screen_mode(HeadScreenMode::Off);
		CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load_model");
		mtl->prepare_head_screen(0u);
		KvPoolConfig kpc{};
		kpc.max_seq_len = 32u;
		kpc.max_slots   = 1u;
		CHECK(mtl->alloc_state_paged(kpc) == 0, "alloc_state_paged");
		int32_t tok = 3;
		CHECK(mtl->embed_tokens(&tok, 1u) == 0, "embed");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0, "run");
		CompactLogitRow row{};
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 16u, &row) == -ENOTSUP,
		      "HeadScreenMode::Off before load returns -ENOTSUP");
		std::vector<float> full(V, 0.0f);
		CHECK(mtl->final_norm_and_lm_head(1u, true, full.data()) == 0,
		      "dense fallback succeeds");
	}

	/* 2. Memory-budget skip in prepare_head_screen(reserve_bytes) */
	{
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		mtl->set_head_screen_mode(HeadScreenMode::On);
		CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load_model");
		const uint64_t ws = mtl->recommended_working_set_bytes();
		const uint64_t huge_reserve = (ws > 0u) ? ws : (1ULL << 60);
		mtl->prepare_head_screen(huge_reserve);
		KvPoolConfig kpc{};
		kpc.max_seq_len = 32u;
		kpc.max_slots   = 1u;
		CHECK(mtl->alloc_state_paged(kpc) == 0, "alloc_state_paged");
		int32_t tok = 3;
		CHECK(mtl->embed_tokens(&tok, 1u) == 0, "embed");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0, "run");
		CompactLogitRow row{};
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 16u, &row) == -ENOTSUP,
		      "memory-budget skip must leave HeadScreen disabled (-ENOTSUP)");
		std::vector<float> full(V, 0.0f);
		CHECK(mtl->final_norm_and_lm_head(1u, true, full.data()) == 0,
		      "dense fallback succeeds after budget skip");
	}

	/* 3. Active LmHead LoRA bypass (-ENOTSUP) while non-LmHead LoRA keeps HeadScreen active */
	{
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		mtl->set_head_screen_mode(HeadScreenMode::On);
		CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load_model");
		mtl->prepare_head_screen(0u);
		KvPoolConfig kpc{};
		kpc.max_seq_len = 32u;
		kpc.max_slots   = 1u;
		CHECK(mtl->alloc_state_paged(kpc) == 0, "alloc_state_paged");

		LoraAdapter attn_ad;
		{
			LoraTensor lt;
			lt.canonical_name = "blk.0.attn_q.weight";
			lt.key            = LoraSlotKey{0, LoraTarget::AttnQ};
			lt.in_dim         = K;
			lt.out_dim        = K;
			lt.rank           = 4u;
			lt.base_scale     = 1.0f;
			lt.a_f16.assign(static_cast<size_t>(lt.rank) * lt.in_dim, f32_to_f16(0.05f));
			lt.b_f16.assign(static_cast<size_t>(lt.out_dim) * lt.rank, f32_to_f16(0.05f));
			attn_ad.tensors.push_back(std::move(lt));
		}
		LoraAdapter head_ad;
		{
			LoraTensor lt;
			lt.canonical_name = "output.weight";
			lt.key            = LoraSlotKey{-1, LoraTarget::LmHead};
			lt.in_dim         = K;
			lt.out_dim        = V;
			lt.rank           = 4u;
			lt.base_scale     = 1.0f;
			lt.a_f16.assign(static_cast<size_t>(lt.rank) * lt.in_dim, f32_to_f16(0.05f));
			lt.b_f16.assign(static_cast<size_t>(lt.out_dim) * lt.rank, f32_to_f16(0.05f));
			head_ad.tensors.push_back(std::move(lt));
		}

		auto *mtl_lora = mtl->lora_capability();
		CHECK(mtl_lora != nullptr, "LoraCapability expected");
		CHECK(mtl_lora->load_lora_adapter(1u, attn_ad, &err) == 0, err.c_str());
		CHECK(mtl_lora->load_lora_adapter(2u, head_ad, &err) == 0, err.c_str());

		int32_t tok = 5;
		CHECK(mtl->embed_tokens(&tok, 1u) == 0, "embed");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0, "run");

		/* Non-LmHead LoRA active: HeadScreen still runs! */
		ActiveLoraBinding b_attn{1u, 1.0f};
		CHECK(mtl_lora->set_active_loras(&b_attn, 1u) == 0, "activate AttnQ LoRA");
		CompactLogitRow row{};
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 16u, &row) == 0,
		      "AttnQ-only LoRA must not bypass HeadScreen");

		/* Active LmHead LoRA: must bypass with -ENOTSUP! */
		ActiveLoraBinding b_head{2u, 1.0f};
		CHECK(mtl_lora->set_active_loras(&b_head, 1u) == 0, "activate LmHead LoRA");
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 16u, &row) == -ENOTSUP,
		      "active LmHead LoRA must bypass HeadScreen with -ENOTSUP");

		/* Deactivating LmHead LoRA restores HeadScreen! */
		CHECK(mtl_lora->set_active_loras(nullptr, 0u) == 0, "deactivate LoRAs");
		CHECK(mtl->final_norm_and_lm_head_topk(1u, true, 16u, &row) == 0,
		      "deactivating LmHead LoRA must restore HeadScreen");

		mtl_lora->unload_lora_adapter(2u);
		mtl_lora->unload_lora_adapter(1u);
	}

	std::printf("[PASS] head_screen_bypass_and_budget_guards\n");
}

} /* namespace */

int main()
{
	test_metal_residency_tracker();

	/* V = 2600 (> 512, B = 21 > kHeadScreenHotBlocks=16, non-128 tail block), K = 256. */
	constexpr uint32_t kV = 2600u;
	constexpr uint32_t kK = 256u;

	{
		TempDir d("gguf_f16");
		const fs::path p = d.path / "f16.gguf";
		write_qwen3_gguf(p, kV, kK, GgmlType::F16, 1001u);
		verify_head_screen_parity("GGUF_F16", p.string(), false, true);
		verify_head_screen_parity("GGUF_F16_scaled_softcap", p.string(), true, false);
	}
	{
		TempDir d("gguf_q8_0");
		const fs::path p = d.path / "q8_0.gguf";
		write_qwen3_gguf(p, kV, kK, GgmlType::Q8_0, 2002u);
		verify_head_screen_parity("GGUF_Q8_0", p.string(), false, false);
	}
	{
		TempDir d("gguf_q4_k");
		const fs::path p = d.path / "q4_k.gguf";
		write_qwen3_gguf(p, kV, kK, GgmlType::Q4_K, 3003u);
		verify_head_screen_parity("GGUF_Q4_K", p.string(), false, false);
	}
	{
		TempDir d("mlx4");
		write_qwen3_mlx4_dir(d.path, kV, kK, 4004u);
		verify_head_screen_parity("MLX_Affine_4bit_g64", d.path.string(), false, true);
	}

	test_bypass_and_budget_guards();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_head_screen_metal: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_head_screen_metal: ALL TESTS PASSED\n");
	return 0;
}
