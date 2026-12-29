/*
 * Cinder CLI unit tests: tests/test_cinder_quantize_safetensors.cpp
 *
 * Tests streaming offline safetensors quantization (`quantize_safetensors`):
 *   1. Dense BF16 Llama model quantized to mlx4, mlx8, mlx3 (gs=32), mixed mlx4
 *      (--embed-bits 8 --output-bits 8), mxfp4, fp8 (block2d & row) -> reload via
 *      open_model_store() + BackendCpu forward-pass cosine parity vs BF16 baseline.
 *   2. Multi-shard output (--max-shard-gb 0.00015): index.json generation,
 *      companion plane cohesion (.weight/.scales/.biases and .weight/.weight_scale_inv
 *      in the same shard), and --overwrite stale shard cleanup.
 *   3. 1-layer Qwen3-MoE (3D stacked experts + per-expert 2D) -> mlx4 & fp8, plus
 *      --requantize (mlx8 -> mlx4, and rejection when --requantize is false).
 *   4. Gemma3 zero-centered RMSNorm byte-for-byte preservation + BackendCpu parity,
 *      unaligned K skipping, asset copying, and safety/negative option checks.
 */

#include "backend/common/backend.h"
#include "cli/cinder_quantize_safetensors.h"
#include "quant/ggml_dequant.h"
#include "base/json.h"
#include "formats/model_store.h"
#include "quant/quant_encode.h"
#include "formats/safetensors_hf.h"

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
using namespace cinder::cli;

namespace
{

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
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_qst_%s_%d_XXXXXX", tag,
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

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string read_text(const fs::path &p)
{
	std::ifstream f(p, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void add_bf16_st(std::vector<SfTensor> &list, const std::string &name, std::vector<uint64_t> shape,
                 const std::vector<float> &vals)
{
	SfTensor t;
	t.name = name;
	t.dtype = "BF16";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * 2u);
	quant_encode_float_row(vals.data(), static_cast<uint32_t>(vals.size()), PlaneDtype::BF16,
	                       t.bytes.data());
	list.push_back(std::move(t));
}

void add_f32_st(std::vector<SfTensor> &list, const std::string &name, std::vector<uint64_t> shape,
                const std::vector<float> &vals)
{
	SfTensor t;
	t.name = name;
	t.dtype = "F32";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * 4u);
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	list.push_back(std::move(t));
}

void add_mlx8_st(std::vector<SfTensor> &list, const std::string &stem, uint32_t R, uint32_t K,
                 const std::vector<float> &vals)
{
	const uint32_t gs = 64u;
	const uint32_t w_cols = (K >> 5) * 8u;
	const uint32_t s_cols = K / gs;

	SfTensor w, s, b;
	w.name = stem + ".weight";
	w.dtype = "U32";
	w.shape = {R, w_cols};
	w.bytes.resize(static_cast<size_t>(R) * w_cols * 4u);

	s.name = stem + ".scales";
	s.dtype = "F16";
	s.shape = {R, s_cols};
	s.bytes.resize(static_cast<size_t>(R) * s_cols * 2u);

	b.name = stem + ".biases";
	b.dtype = "F16";
	b.shape = {R, s_cols};
	b.bytes.resize(static_cast<size_t>(R) * s_cols * 2u);

	for (uint32_t r = 0u; r < R; r++) {
		quant_encode_row_mlx_affine(vals.data() + static_cast<size_t>(r) * K, K, 8u, gs,
		                            w.bytes.data() + static_cast<size_t>(r) * w_cols * 4u,
		                            s.bytes.data() + static_cast<size_t>(r) * s_cols * 2u,
		                            b.bytes.data() + static_cast<size_t>(r) * s_cols * 2u);
	}
	list.push_back(std::move(w));
	list.push_back(std::move(s));
	list.push_back(std::move(b));
}

bool read_safetensors_header(const fs::path &p, JsonValue &hdr_out, std::string &err)
{
	std::ifstream f(p, std::ios::binary);
	if (!f.is_open()) {
		err = "failed to open safetensors file: " + p.string();
		return false;
	}
	uint8_t lb[8] = {};
	f.read(reinterpret_cast<char *>(lb), 8);
	if (!f.good()) {
		err = "failed to read header length: " + p.string();
		return false;
	}
	uint64_t hlen = 0u;
	for (int i = 0; i < 8; i++)
		hlen |= static_cast<uint64_t>(lb[i]) << (i * 8);
	std::string hstr(static_cast<size_t>(hlen), '\0');
	f.read(hstr.data(), static_cast<std::streamsize>(hlen));
	if (!f.good()) {
		err = "failed to read JSON header: " + p.string();
		return false;
	}
	return json_parse(hstr, hdr_out, &err) == 0 && hdr_out.is_object();
}

void write_safetensors_file(const fs::path &p, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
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
	const uint64_t hdr_len = hdr_str.size();
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const SfTensor &t : tensors) {
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
	}
}

double cosine_similarity(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return -1.0;
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		const double x = a[i];
		const double y = b[i];
		dot += x * y;
		na += x * x;
		nb += y * y;
	}
	if (na <= 0.0 || nb <= 0.0)
		return -1.0;
	return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool run_cpu_logits(const std::string &model_dir, const int32_t *toks, uint32_t n_toks,
                    std::vector<float> &out_logits, std::string &err)
{
	std::unique_ptr<ModelStore> store;
	if (open_model_store(model_dir, store, &err) != 0 || !store)
		return false;
	ModelConfig cfg{};
	if (store->parse_model_config(cfg, &err) != 0)
		return false;
	auto cpu = create_cpu_backend();
	if (!cpu) {
		err = "create_cpu_backend returned null";
		return false;
	}
	if (cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0) {
		err = "cpu->load_model failed";
		return false;
	}
	if (cpu->alloc_state(16u) != 0) {
		err = "cpu->alloc_state failed";
		return false;
	}
	out_logits.assign(cfg.vocab_size, 0.0f);
	if (cpu->embed_tokens(toks, n_toks) != 0 ||
	    cpu->run_layer_range(0u, cfg.n_layers, 0u, n_toks) != 0 ||
	    cpu->final_norm_and_lm_head(n_toks, true, out_logits.data()) != 0) {
		err = "cpu forward pass failed";
		return false;
	}
	return true;
}

void build_dense_llama_bf16(const fs::path &dir, uint32_t V, uint32_t D, uint32_t FF, uint32_t NH,
                            uint32_t NKV, uint32_t HD, uint32_t L, uint32_t seed)
{
	std::mt19937 rng(seed);
	std::normal_distribution<float> dist(0.0f, 0.06f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "llama";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = static_cast<int64_t>(L);
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	cfg["torch_dtype"] = "bfloat16";
	write_text(dir / "config.json", json_stringify(cfg));
	write_text(dir / "tokenizer.json", R"({"version":"1.0"})");
	write_text(dir / "tokenizer_config.json", R"({"model_max_length":4096})");
	write_text(dir / "generation_config.json", R"({"eos_token_id":2})");
	write_text(dir / "chat_template.jinja", "{{ bos_token }}");
	write_text(dir / "preprocessor_config.json", R"({"size":{"height":224,"width":224}})");

	std::vector<SfTensor> ts;
	add_bf16_st(ts, "model.embed_tokens.weight", {V, D}, rvec(static_cast<size_t>(V) * D));
	add_bf16_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16_st(ts, "lm_head.weight", {V, D}, rvec(static_cast<size_t>(V) * D));
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		add_bf16_st(ts, lp + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16_st(ts, lp + "post_attention_layernorm.weight", {D},
		            std::vector<float>(D, 1.0f));
		add_bf16_st(ts, lp + "self_attn.q_proj.weight", {NH * HD, D}, rvec(NH * HD * D));
		add_bf16_st(ts, lp + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16_st(ts, lp + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16_st(ts, lp + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
		add_bf16_st(ts, lp + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16_st(ts, lp + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16_st(ts, lp + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));
	}
	write_safetensors_file(dir / "model.safetensors", ts);
}

void test_dense_formats_and_parity()
{
	const uint32_t V = 192u, D = 128u, FF = 256u, NH = 4u, NKV = 2u, HD = 32u, L = 2u;
	TempDir src("dense_src");
	build_dense_llama_bf16(src.path, V, D, FF, NH, NKV, HD, L, 12345u);

	const int32_t toks[3] = {1, 17, 42};
	std::vector<float> base_logits;
	std::string err;
	CHECK(run_cpu_logits(src.path.string(), toks, 3u, base_logits, err), err.c_str());

	struct CaseSpec {
		const char *tag;
		SafetensorsQuantFormat fmt;
		uint32_t bits;
		uint32_t gs;
		Fp8ScaleMode fp8_mode;
		uint32_t fp8_bs;
		uint32_t embed_bits;
		uint32_t output_bits;
		double min_cos;
	};
	const CaseSpec cases[] = {
		{"mlx4", SafetensorsQuantFormat::MlxAffine, 4u, 64u, Fp8ScaleMode::Block2D, 128u,
	         0u, 0u, 0.95},
		{"mlx8", SafetensorsQuantFormat::MlxAffine, 8u, 64u, Fp8ScaleMode::Block2D, 128u,
	         0u, 0u, 0.999},
		{"mlx3_gs32", SafetensorsQuantFormat::MlxAffine, 3u, 32u, Fp8ScaleMode::Block2D,
	         128u, 0u, 0u, 0.90},
		{"mlx4_mixed", SafetensorsQuantFormat::MlxAffine, 4u, 64u, Fp8ScaleMode::Block2D,
	         128u, 8u, 8u, 0.95},
		{"mxfp4", SafetensorsQuantFormat::MlxMxfp4, 4u, 32u, Fp8ScaleMode::Block2D, 128u,
	         0u, 0u, 0.93},
		{"fp8_block", SafetensorsQuantFormat::Fp8, 8u, 64u, Fp8ScaleMode::Block2D, 32u, 0u,
	         0u, 0.995},
		{"fp8_row", SafetensorsQuantFormat::Fp8, 8u, 64u, Fp8ScaleMode::Row, 128u, 0u, 0u,
	         0.995},
	};

	for (const CaseSpec &c : cases) {
		TempDir out(c.tag);
		SafetensorsQuantOptions opts;
		opts.input_path = src.path.string();
		opts.output_dir = out.path.string();
		opts.format = c.fmt;
		opts.bits = c.bits;
		opts.group_size = c.gs;
		opts.fp8_mode = c.fp8_mode;
		opts.fp8_block_size = c.fp8_bs;
		opts.embed_bits = c.embed_bits;
		opts.output_bits = c.output_bits;

		SafetensorsQuantStats st{};
		CHECK(quantize_safetensors(opts, &st, &err) == 0, err.c_str());
		const size_t expected_q = (c.embed_bits != 0u && c.output_bits != 0u) ? 16u : 14u;
		CHECK(st.quantized_tensors == expected_q, "unexpected quantized tensor count");
		CHECK(st.skipped_unaligned_tensors == 0u, "expected 0 skipped unaligned");
		CHECK(st.shards_written == 1u, "expected 1 shard");

		/* Verify asset copying */
		CHECK(fs::exists(out.path / "tokenizer.json"), "tokenizer.json copied");
		CHECK(fs::exists(out.path / "tokenizer_config.json"),
		      "tokenizer_config.json copied");
		CHECK(fs::exists(out.path / "generation_config.json"),
		      "generation_config.json copied");
		CHECK(fs::exists(out.path / "chat_template.jinja"), "chat_template.jinja copied");
		CHECK(fs::exists(out.path / "preprocessor_config.json"),
		      "preprocessor_config.json copied");

		/* Verify config.json schema */
		JsonValue out_cfg;
		CHECK(json_parse(read_text(out.path / "config.json"), out_cfg, &err) == 0,
		      "parse output config.json");
		if (c.fmt == SafetensorsQuantFormat::MlxAffine) {
			const JsonValue *q = out_cfg.find("quantization");
			CHECK(q && q->is_object(), "MLX quantization object present");
			CHECK(q->find("quant_method") == nullptr, "MLX omits quant_method");
			CHECK(q->find("bits") && q->find("bits")->as_int(0) == c.bits,
			      "MLX bits match");
			CHECK(q->find("group_size") && q->find("group_size")->as_int(0) == c.gs,
			      "MLX group_size match");
			if (c.embed_bits == 0u) {
				const JsonValue *eb = q->find("model.embed_tokens");
				CHECK(eb && eb->is_bool() && !eb->as_bool(),
				      "unquantized embed_tokens marked false");
			} else {
				const JsonValue *eb = q->find("model.embed_tokens");
				CHECK(eb && eb->is_object() &&
				              eb->find("bits")->as_int(0) == c.embed_bits &&
				              eb->find("group_size")->as_int(0) == c.gs,
				      "embed_bits override recorded");
			}
			if (c.output_bits == 0u) {
				const JsonValue *ob = q->find("lm_head");
				CHECK(ob && ob->is_bool() && !ob->as_bool(),
				      "unquantized lm_head marked false");
			} else {
				const JsonValue *ob = q->find("lm_head");
				CHECK(ob && ob->is_object() &&
				              ob->find("bits")->as_int(0) == c.output_bits &&
				              ob->find("group_size")->as_int(0) == c.gs,
				      "output_bits override recorded");
			}
		} else if (c.fmt == SafetensorsQuantFormat::MlxMxfp4) {
			const JsonValue *q = out_cfg.find("quantization");
			CHECK(q && q->is_object(), "MXFP4 quantization object present");
			CHECK(q->find("quant_method") == nullptr, "MXFP4 omits quant_method");
			CHECK(q->find("mode") && q->find("mode")->as_string() == "mxfp4",
			      "MXFP4 mode is mxfp4");
			CHECK(q->find("bits") && q->find("bits")->as_int(0) == 4,
			      "MXFP4 bits == 4");
			CHECK(q->find("group_size") && q->find("group_size")->as_int(0) == 32,
			      "MXFP4 group_size == 32");
			CHECK(q->find("model.embed_tokens") &&
			              !q->find("model.embed_tokens")->as_bool(true),
			      "MXFP4 embed_tokens false");
			CHECK(q->find("lm_head") && !q->find("lm_head")->as_bool(true),
			      "MXFP4 lm_head false");
		} else {
			const JsonValue *qc = out_cfg.find("quantization_config");
			CHECK(qc && qc->is_object(), "FP8 quantization_config present");
			CHECK(qc->find("quant_method") &&
			              qc->find("quant_method")->as_string() == "fp8",
			      "FP8 quant_method == fp8");
			CHECK(qc->find("fmt") && qc->find("fmt")->as_string() == "e4m3",
			      "FP8 fmt == e4m3");
			CHECK(qc->find("activation_scheme") &&
			              qc->find("activation_scheme")->as_string() == "dynamic",
			      "FP8 activation_scheme == dynamic");
			const JsonValue *wbs = qc->find("weight_block_size");
			if (c.fp8_mode == Fp8ScaleMode::Block2D) {
				CHECK(wbs && wbs->is_array() && wbs->as_array().size() == 2u &&
				              wbs->as_array()[0].as_int(0) == c.fp8_bs &&
				              wbs->as_array()[1].as_int(0) == c.fp8_bs,
				      "FP8 Block2D weight_block_size present");
			} else {
				CHECK(wbs == nullptr, "FP8 Row omits weight_block_size");
				SafetensorsHfArchive ar;
				CHECK(ar.open(out.path.string(), &err) == 0, err.c_str());
				auto it = ar.raw_tensors().find(
					"model.layers.0.self_attn.q_proj.weight_scale_inv");
				CHECK(it != ar.raw_tensors().end(), "FP8 row scale exists");
				CHECK(it->second.shape.size() == 2u &&
				              it->second.shape[0] == NH * HD &&
				              it->second.shape[1] == 1u,
				      "FP8 Row scale has shape [R, 1]");
			}
			const JsonValue *ntc = qc->find("modules_to_not_convert");
			CHECK(ntc && ntc->is_array() && ntc->as_array().size() >= 2u,
			      "FP8 modules_to_not_convert present");
		}

		/* Reload via open_model_store() + BackendCpu forward pass */
		std::vector<float> q_logits;
		CHECK(run_cpu_logits(out.path.string(), toks, 3u, q_logits, err), err.c_str());
		const double cos = cosine_similarity(base_logits, q_logits);
		std::printf("[PASS] dense %-10s (q=%zu/%zu, cos=%.6f)\n", c.tag,
		            st.quantized_tensors, st.total_tensors, cos);
		CHECK(cos >= c.min_cos, "cosine similarity below threshold");
	}
}

void test_multi_shard_companion_cohesion()
{
	const uint32_t V = 192u, D = 128u, FF = 256u, NH = 4u, NKV = 2u, HD = 32u, L = 2u;
	TempDir src("shard_src"), out_mlx("shard_mlx"), out_fp8("shard_fp8");
	build_dense_llama_bf16(src.path, V, D, FF, NH, NKV, HD, L, 54321u);

	const int32_t toks[2] = {3, 19};
	std::vector<float> base_logits;
	std::string err;
	CHECK(run_cpu_logits(src.path.string(), toks, 2u, base_logits, err), err.c_str());

	/* MLX4 multi-shard */
	SafetensorsQuantOptions opts;
	opts.input_path = src.path.string();
	opts.output_dir = out_mlx.path.string();
	opts.format = SafetensorsQuantFormat::MlxAffine;
	opts.bits = 4u;
	opts.group_size = 64u;
	opts.max_shard_gb = 0.00015; /* 150 KB -> forces >= 2 shards */
	SafetensorsQuantStats st{};
	CHECK(quantize_safetensors(opts, &st, &err) == 0, err.c_str());
	CHECK(st.shards_written >= 2u, "expected multiple shards");
	CHECK(fs::exists(out_mlx.path / "model.safetensors.index.json"),
	      "multi-shard index.json exists");

	JsonValue idx;
	CHECK(json_parse(read_text(out_mlx.path / "model.safetensors.index.json"), idx, &err) == 0,
	      "parse index.json");
	const JsonValue *wm = idx.find("weight_map");
	CHECK(wm && wm->is_object(), "weight_map present");
	for (const auto &kv : wm->as_object()) {
		if (kv.first.size() > 7u &&
		    kv.first.compare(kv.first.size() - 7u, 7u, ".scales") == 0) {
			const std::string stem = kv.first.substr(0u, kv.first.size() - 7u);
			const JsonValue *ws = wm->find(stem + ".weight");
			const JsonValue *bs = wm->find(stem + ".biases");
			CHECK(ws && bs, "weight & biases in weight_map");
			CHECK(ws->as_string() == kv.second.as_string() &&
			              bs->as_string() == kv.second.as_string(),
			      "MLX weight, scales, biases must be in the same shard");
		}
	}

	std::vector<float> q_logits;
	CHECK(run_cpu_logits(out_mlx.path.string(), toks, 2u, q_logits, err), err.c_str());
	const double mlx_shard_cos = cosine_similarity(base_logits, q_logits);
	std::printf("  multi-shard MLX4 cos=%.6f\n", mlx_shard_cos);
	CHECK(mlx_shard_cos >= 0.95, "multi-shard MLX4 parity");

	/* Overwriting multi-shard with single-shard must remove stale index.json & old shards */
	opts.max_shard_gb = 4.5;
	opts.overwrite = true;
	SafetensorsQuantStats st_ow{};
	CHECK(quantize_safetensors(opts, &st_ow, &err) == 0, err.c_str());
	CHECK(st_ow.shards_written == 1u, "overwrite wrote 1 shard");
	CHECK(fs::exists(out_mlx.path / "model.safetensors"), "model.safetensors created");
	CHECK(!fs::exists(out_mlx.path / "model.safetensors.index.json"),
	      "stale index.json removed on single-shard overwrite");
	CHECK(!fs::exists(out_mlx.path / "model-00001-of-00002.safetensors"),
	      "stale multi-shard file removed");

	/* FP8 multi-shard cohesion */
	opts.output_dir = out_fp8.path.string();
	opts.format = SafetensorsQuantFormat::Fp8;
	opts.fp8_mode = Fp8ScaleMode::Block2D;
	opts.fp8_block_size = 32u;
	opts.max_shard_gb = 0.00015;
	opts.overwrite = false;
	SafetensorsQuantStats st_fp8{};
	CHECK(quantize_safetensors(opts, &st_fp8, &err) == 0, err.c_str());
	CHECK(st_fp8.shards_written >= 2u, "FP8 expected multiple shards");
	JsonValue fp8_idx;
	CHECK(json_parse(read_text(out_fp8.path / "model.safetensors.index.json"), fp8_idx, &err) ==
	              0,
	      "parse FP8 index.json");
	const JsonValue *fp8_wm = fp8_idx.find("weight_map");
	CHECK(fp8_wm && fp8_wm->is_object(), "FP8 weight_map present");
	for (const auto &kv : fp8_wm->as_object()) {
		const std::string suf = ".weight_scale_inv";
		if (kv.first.size() > suf.size() &&
		    kv.first.compare(kv.first.size() - suf.size(), suf.size(), suf) == 0) {
			const std::string stem = kv.first.substr(0u, kv.first.size() - suf.size());
			const JsonValue *ws = fp8_wm->find(stem + ".weight");
			CHECK(ws && ws->as_string() == kv.second.as_string(),
			      "FP8 weight & weight_scale_inv must be in the same shard");
		}
	}
	std::vector<float> fp8_logits;
	CHECK(run_cpu_logits(out_fp8.path.string(), toks, 2u, fp8_logits, err), err.c_str());
	const double fp8_shard_cos = cosine_similarity(base_logits, fp8_logits);
	std::printf("  multi-shard FP8 cos=%.6f\n", fp8_shard_cos);
	CHECK(fp8_shard_cos >= 0.995, "multi-shard FP8 parity");

	std::printf("[PASS] multi_shard_companion_cohesion (fp8_shards=%zu)\n",
	            st_fp8.shards_written);
}

void test_moe_3d_and_requantize()
{
	const uint32_t V = 64u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u, E = 4u;
	std::mt19937 rng(98765u);
	std::normal_distribution<float> dist(0.0f, 0.06f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};

	auto make_moe_cfg = [&]() {
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "qwen3_moe";
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["num_hidden_layers"] = 1;
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["intermediate_size"] = static_cast<int64_t>(FF);
		cfg["moe_intermediate_size"] = static_cast<int64_t>(FF);
		cfg["num_experts"] = static_cast<int64_t>(E);
		cfg["num_experts_per_tok"] = 2;
		cfg["decoder_sparse_step"] = 1;
		cfg["num_attention_heads"] = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
		cfg["head_dim"] = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"] = 1e-6;
		cfg["rope_theta"] = 10000.0;
		cfg["tie_word_embeddings"] = false;
		return cfg;
	};

	/* 1. 3D stacked experts: BF16 -> MLX4 and BF16 -> FP8 Block2D */
	TempDir moe3d_src("moe3d_src"), moe3d_mlx("moe3d_mlx"), moe3d_fp8("moe3d_fp8");
	write_text(moe3d_src.path / "config.json", json_stringify(make_moe_cfg()));
	{
		std::vector<SfTensor> ts;
		add_bf16_st(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
		add_bf16_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16_st(ts, "lm_head.weight", {V, D}, rvec(V * D));
		add_bf16_st(ts, "model.layers.0.input_layernorm.weight", {D},
		            std::vector<float>(D, 1.0f));
		add_bf16_st(ts, "model.layers.0.post_attention_layernorm.weight", {D},
		            std::vector<float>(D, 1.0f));
		add_bf16_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
		            std::vector<float>(HD, 1.0f));
		add_bf16_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
		            std::vector<float>(HD, 1.0f));
		add_bf16_st(ts, "model.layers.0.self_attn.q_proj.weight", {NH * HD, D},
		            rvec(NH * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
		            rvec(NKV * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
		            rvec(NKV * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.o_proj.weight", {D, NH * HD},
		            rvec(D * NH * HD));
		add_bf16_st(ts, "model.layers.0.mlp.gate.weight", {E, D}, rvec(E * D));
		add_bf16_st(ts, "model.layers.0.mlp.switch_mlp.gate_proj.weight", {E, FF, D},
		            rvec(E * FF * D));
		add_bf16_st(ts, "model.layers.0.mlp.switch_mlp.up_proj.weight", {E, FF, D},
		            rvec(E * FF * D));
		add_bf16_st(ts, "model.layers.0.mlp.switch_mlp.down_proj.weight", {E, D, FF},
		            rvec(E * D * FF));
		write_safetensors_file(moe3d_src.path / "model.safetensors", ts);
	}

	const int32_t toks[2] = {4, 21};
	std::vector<float> base_logits;
	std::string err;
	CHECK(run_cpu_logits(moe3d_src.path.string(), toks, 2u, base_logits, err), err.c_str());

	{
		SafetensorsQuantOptions opts;
		opts.input_path = moe3d_src.path.string();
		opts.output_dir = moe3d_mlx.path.string();
		opts.format = SafetensorsQuantFormat::MlxAffine;
		opts.bits = 4u;
		opts.group_size = 64u;
		SafetensorsQuantStats st{};
		CHECK(quantize_safetensors(opts, &st, &err) == 0, err.c_str());
		CHECK(st.quantized_tensors == 7u, "MoE 3D MLX4 quantized 7 tensors");
		std::vector<float> ql;
		CHECK(run_cpu_logits(moe3d_mlx.path.string(), toks, 2u, ql, err), err.c_str());
		const double moe_mlx_cos = cosine_similarity(base_logits, ql);
		std::printf("  MoE 3D MLX4 cos=%.6f\n", moe_mlx_cos);
		CHECK(moe_mlx_cos >= 0.92, "MoE 3D MLX4 parity");
	}
	{
		SafetensorsQuantOptions opts;
		opts.input_path = moe3d_src.path.string();
		opts.output_dir = moe3d_fp8.path.string();
		opts.format = SafetensorsQuantFormat::Fp8;
		opts.fp8_mode = Fp8ScaleMode::Block2D;
		opts.fp8_block_size = 32u;
		SafetensorsQuantStats st{};
		CHECK(quantize_safetensors(opts, &st, &err) == 0, err.c_str());
		CHECK(st.quantized_tensors == 7u, "MoE 3D FP8 quantized 7 tensors");
		std::vector<float> ql;
		CHECK(run_cpu_logits(moe3d_fp8.path.string(), toks, 2u, ql, err), err.c_str());
		const double moe_fp8_cos = cosine_similarity(base_logits, ql);
		std::printf("  MoE 3D FP8 cos=%.6f\n", moe_fp8_cos);
		CHECK(moe_fp8_cos >= 0.995, "MoE 3D FP8 parity");
	}

	/* 2. --requantize: dense mlx8 -> mlx4 (and rejection without --requantize) */
	{
		TempDir d_src("req_src"), d_m8("req_m8"), d_m4("req_m4");
		build_dense_llama_bf16(d_src.path, 96u, 128u, 256u, 4u, 2u, 32u, 1u, 112233u);
		std::vector<float> d_base;
		CHECK(run_cpu_logits(d_src.path.string(), toks, 2u, d_base, err), err.c_str());

		SafetensorsQuantOptions o8;
		o8.input_path = d_src.path.string();
		o8.output_dir = d_m8.path.string();
		o8.format = SafetensorsQuantFormat::MlxAffine;
		o8.bits = 8u;
		o8.group_size = 64u;
		CHECK(quantize_safetensors(o8, nullptr, &err) == 0, err.c_str());

		SafetensorsQuantOptions o4;
		o4.input_path = d_m8.path.string();
		o4.output_dir = d_m4.path.string();
		o4.format = SafetensorsQuantFormat::MlxAffine;
		o4.bits = 4u;
		o4.group_size = 64u;
		o4.requantize = false;
		CHECK(quantize_safetensors(o4, nullptr, &err) == -ENOTSUP,
		      "already-quantized input without --requantize must fail with -ENOTSUP");

		o4.requantize = true;
		SafetensorsQuantStats st4{};
		CHECK(quantize_safetensors(o4, &st4, &err) == 0, err.c_str());
		CHECK(st4.quantized_tensors == 7u, "requantized 7 tensors");
		std::vector<float> d_m4_logits;
		CHECK(run_cpu_logits(d_m4.path.string(), toks, 2u, d_m4_logits, err), err.c_str());
		const double req_cos = cosine_similarity(d_base, d_m4_logits);
		std::printf("  requantize mlx8->mlx4 cos=%.6f\n", req_cos);
		CHECK(req_cos >= 0.95, "requantize mlx8 -> mlx4 parity");
	}

	/* 3. --requantize on per-expert 2D MoE (mlx8 -> mlx4) */
	{
		TempDir pe_src("pe_src"), pe_m8("pe_m8"), pe_m4("pe_m4");
		write_text(pe_src.path / "config.json", json_stringify(make_moe_cfg()));
		std::vector<SfTensor> ts;
		add_bf16_st(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
		add_bf16_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16_st(ts, "lm_head.weight", {V, D}, rvec(V * D));
		add_bf16_st(ts, "model.layers.0.input_layernorm.weight", {D},
		            std::vector<float>(D, 1.0f));
		add_bf16_st(ts, "model.layers.0.post_attention_layernorm.weight", {D},
		            std::vector<float>(D, 1.0f));
		add_bf16_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
		            std::vector<float>(HD, 1.0f));
		add_bf16_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
		            std::vector<float>(HD, 1.0f));
		add_bf16_st(ts, "model.layers.0.self_attn.q_proj.weight", {NH * HD, D},
		            rvec(NH * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
		            rvec(NKV * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
		            rvec(NKV * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.o_proj.weight", {D, NH * HD},
		            rvec(D * NH * HD));
		add_bf16_st(ts, "model.layers.0.mlp.gate.weight", {E, D}, rvec(E * D));
		for (uint32_t e = 0u; e < E; e++) {
			const std::string ep =
				"model.layers.0.mlp.experts." + std::to_string(e) + ".";
			add_bf16_st(ts, ep + "gate_proj.weight", {FF, D}, rvec(FF * D));
			add_bf16_st(ts, ep + "up_proj.weight", {FF, D}, rvec(FF * D));
			add_bf16_st(ts, ep + "down_proj.weight", {D, FF}, rvec(D * FF));
		}
		write_safetensors_file(pe_src.path / "model.safetensors", ts);

		std::vector<float> pe_base;
		CHECK(run_cpu_logits(pe_src.path.string(), toks, 2u, pe_base, err), err.c_str());

		SafetensorsQuantOptions o8;
		o8.input_path = pe_src.path.string();
		o8.output_dir = pe_m8.path.string();
		o8.format = SafetensorsQuantFormat::MlxAffine;
		o8.bits = 8u;
		o8.group_size = 64u;
		CHECK(quantize_safetensors(o8, nullptr, &err) == 0, err.c_str());

		SafetensorsQuantOptions o4 = o8;
		o4.input_path = pe_m8.path.string();
		o4.output_dir = pe_m4.path.string();
		o4.bits = 4u;
		o4.requantize = true;
		CHECK(quantize_safetensors(o4, nullptr, &err) == 0, err.c_str());

		std::vector<float> pe_m4_logits;
		CHECK(run_cpu_logits(pe_m4.path.string(), toks, 2u, pe_m4_logits, err),
		      err.c_str());
		const double pe_cos = cosine_similarity(pe_base, pe_m4_logits);
		std::printf("  per-expert MoE requantize cos=%.6f\n", pe_cos);
		CHECK(pe_cos >= 0.92, "per-expert MoE requantize mlx8 -> mlx4 parity");
	}

	std::printf("[PASS] moe_3d_and_requantize\n");
}

void test_zero_centered_norm_unaligned_and_safety()
{
	/* 1. Gemma3 zero-centered RMSNorm byte-for-byte preservation + BackendCpu parity */
	{
		const uint32_t V = 64u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u;
		std::mt19937 rng(445566u);
		std::normal_distribution<float> dist(0.0f, 0.05f);
		auto rvec = [&](size_t n) {
			std::vector<float> v(n);
			for (float &x : v)
				x = dist(rng);
			return v;
		};

		TempDir g_src("gemma3_src"), g_out("gemma3_mlx4");
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "gemma3_text";
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["num_hidden_layers"] = 1;
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["intermediate_size"] = static_cast<int64_t>(FF);
		cfg["num_attention_heads"] = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
		cfg["head_dim"] = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"] = 1e-6;
		cfg["rope_theta"] = 10000.0;
		cfg["sliding_window"] = 512;
		cfg["tie_word_embeddings"] = true;
		write_text(g_src.path / "config.json", json_stringify(cfg));

		std::vector<float> zero_norm(D);
		for (uint32_t i = 0u; i < D; i++)
			zero_norm[i] = -0.25f + 0.005f * static_cast<float>(i);

		std::vector<SfTensor> ts;
		add_bf16_st(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
		add_bf16_st(ts, "model.norm.weight", {D}, zero_norm);
		add_bf16_st(ts, "model.layers.0.input_layernorm.weight", {D}, zero_norm);
		add_bf16_st(ts, "model.layers.0.post_attention_layernorm.weight", {D}, zero_norm);
		add_bf16_st(ts, "model.layers.0.pre_feedforward_layernorm.weight", {D}, zero_norm);
		add_bf16_st(ts, "model.layers.0.post_feedforward_layernorm.weight", {D}, zero_norm);
		add_bf16_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
		            std::vector<float>(HD, 0.125f));
		add_bf16_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
		            std::vector<float>(HD, -0.125f));
		add_bf16_st(ts, "model.layers.0.self_attn.q_proj.weight", {NH * HD, D},
		            rvec(NH * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
		            rvec(NKV * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
		            rvec(NKV * HD * D));
		add_bf16_st(ts, "model.layers.0.self_attn.o_proj.weight", {D, NH * HD},
		            rvec(D * NH * HD));
		add_bf16_st(ts, "model.layers.0.mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16_st(ts, "model.layers.0.mlp.up_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16_st(ts, "model.layers.0.mlp.down_proj.weight", {D, FF}, rvec(D * FF));
		write_safetensors_file(g_src.path / "model.safetensors", ts);

		const int32_t toks[2] = {5, 19};
		std::vector<float> base_logits;
		std::string err;
		CHECK(run_cpu_logits(g_src.path.string(), toks, 2u, base_logits, err), err.c_str());

		SafetensorsQuantOptions opts;
		opts.input_path = g_src.path.string();
		opts.output_dir = g_out.path.string();
		opts.format = SafetensorsQuantFormat::MlxAffine;
		opts.bits = 4u;
		opts.group_size = 64u;
		CHECK(quantize_safetensors(opts, nullptr, &err) == 0, err.c_str());

		SafetensorsHfArchive ar_in, ar_out;
		CHECK(ar_in.open(g_src.path.string(), &err) == 0 &&
		              ar_out.open(g_out.path.string(), &err) == 0,
		      err.c_str());
		for (const char *nname :
		     {"model.norm.weight", "model.layers.0.input_layernorm.weight",
		      "model.layers.0.self_attn.q_norm.weight"}) {
			const auto it_in = ar_in.raw_tensors().find(nname);
			const auto it_out = ar_out.raw_tensors().find(nname);
			CHECK(it_in != ar_in.raw_tensors().end() &&
			              it_out != ar_out.raw_tensors().end(),
			      "norm tensor present");
			CHECK(it_in->second.dtype == it_out->second.dtype &&
			              it_in->second.nbytes == it_out->second.nbytes &&
			              std::memcmp(it_in->second.data, it_out->second.data,
			                          it_in->second.nbytes) == 0,
			      "zero-centered RMSNorm weight must be preserved byte-for-byte");
		}

		std::vector<float> q_logits;
		CHECK(run_cpu_logits(g_out.path.string(), toks, 2u, q_logits, err), err.c_str());
		const double g_cos = cosine_similarity(base_logits, q_logits);
		std::printf("  Gemma3 MLX4 cos=%.6f\n", g_cos);
		CHECK(g_cos >= 0.95, "Gemma3 zero-centered norm MLX4 parity");
	}

	/* 2. Unaligned K skipping (K=96 with mlx4 group_size=64 -> skipped_unaligned_tensors) */
	{
		const uint32_t V = 32u, D = 96u, FF = 128u, NH = 3u, NKV = 3u, HD = 32u;
		TempDir ua_src("ua_src"), ua_out("ua_out");
		build_dense_llama_bf16(ua_src.path, V, D, FF, NH, NKV, HD, 1u, 777u);

		SafetensorsQuantOptions opts;
		opts.input_path = ua_src.path.string();
		opts.output_dir = ua_out.path.string();
		opts.format = SafetensorsQuantFormat::MlxAffine;
		opts.bits = 4u;
		opts.group_size = 64u;
		SafetensorsQuantStats st{};
		std::string err;
		CHECK(quantize_safetensors(opts, &st, &err) == 0, err.c_str());
		/* K=96 projections (q,k,v,gate,up -> 5) are unaligned; o_proj (K=96) and down_proj (K=128) -> 6 unaligned, 1 quantized */
		CHECK(st.quantized_tensors == 1u && st.skipped_unaligned_tensors == 6u,
		      "expected 1 quantized (down_proj K=128) and 6 skipped_unaligned (K=96)");

		JsonValue cfg;
		CHECK(json_parse(read_text(ua_out.path / "config.json"), cfg, &err) == 0,
		      "parse unaligned config.json");
		const JsonValue *q = cfg.find("quantization");
		CHECK(q && q->find("model.layers.0.self_attn.q_proj") &&
		              !q->find("model.layers.0.self_attn.q_proj")->as_bool(true),
		      "unaligned linear stem marked false in config.json");

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(ua_out.path.string(), store, &err) == 0, err.c_str());
	}

	/* 3. Safety & negative option checks */
	{
		TempDir s_src("neg_src"), s_out("neg_out");
		build_dense_llama_bf16(s_src.path, 32u, 64u, 64u, 2u, 2u, 32u, 1u, 888u);
		write_text(s_out.path / "existing.txt", "keep");

		std::string err;
		SafetensorsQuantOptions opts;
		opts.input_path = s_src.path.string();
		opts.output_dir = s_src.path.string();
		opts.overwrite = true;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "in-place input==output must fail with -EINVAL");

		opts.output_dir = (s_src.path / "nested_child").string();
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "child output inside input dir must fail with -EINVAL");

		opts.output_dir = s_out.path.string();
		opts.overwrite = false;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EEXIST,
		      "non-empty output dir without --overwrite must fail with -EEXIST");

		TempDir s_fresh("neg_fresh");
		opts.output_dir = s_fresh.path.string();
		opts.format = SafetensorsQuantFormat::Fp8;
		opts.quantize_embed = true;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "--quantize-embed with fp8 must fail with -EINVAL");

		opts.quantize_embed = false;
		opts.embed_bits = 8u;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "embed_bits on fp8 must fail with -EINVAL");

		opts.embed_bits = 0u;
		opts.fp8_mode = Fp8ScaleMode::Block2D;
		opts.fp8_block_size = 24u;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "fp8_block_size not multiple of 16 must fail with -EINVAL");

		opts.format = SafetensorsQuantFormat::MlxAffine;
		opts.bits = 7u;
		opts.group_size = 64u;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "unsupported mlx bits=7 must fail with -EINVAL");

		opts.bits = 4u;
		opts.group_size = 48u;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "unsupported mlx group_size=48 must fail with -EINVAL");
	}

	std::printf("[PASS] zero_centered_norm_unaligned_and_safety\n");
}

void test_qwen35_norm_and_i64_passthrough()
{
	/* 1. Qwen3.5 zero-centered RMSNorm conversion across dense -> MLX, dense -> FP8,
	 *    MLX -> FP8 (--requantize), and FP8 -> MLX (--requantize). */
	const uint32_t V = 64u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u;
	std::mt19937 rng(314159u);
	std::normal_distribution<float> dist(0.0f, 0.05f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};

	TempDir q_src("q35_src"), q_mlx("q35_mlx"), q_fp8("q35_fp8"), q_m2f("q35_m2f"),
		q_f2m("q35_f2m");

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3_5_text";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 1;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	cfg["torch_dtype"] = "bfloat16";
	JsonValue lt = JsonValue::make_array();
	lt.push_back("full_attention");
	cfg["layer_types"] = std::move(lt);
	write_text(q_src.path / "config.json", json_stringify(cfg));

	std::vector<float> zero_w(D);
	for (uint32_t i = 0u; i < D; i++)
		zero_w[i] = -0.15f + 0.004f * static_cast<float>(i);
	std::vector<float> zero_qk(HD);
	for (uint32_t i = 0u; i < HD; i++)
		zero_qk[i] = 0.25f - 0.01f * static_cast<float>(i);

	/* Also include I64 and F64 auxiliary tensors to verify verbatim dtype round-trip. */
	std::vector<int64_t> pos_ids(16u);
	for (int64_t i = 0; i < 16; i++)
		pos_ids[static_cast<size_t>(i)] = i * 3 + 1;
	const std::vector<double> aux_f64_vals = {1.25, -0.5, 3.75, 0.125};
	std::vector<uint8_t> aux_f64_bytes(aux_f64_vals.size() * sizeof(double));
	std::memcpy(aux_f64_bytes.data(), aux_f64_vals.data(), aux_f64_bytes.size());

	std::vector<SfTensor> ts;
	add_bf16_st(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16_st(ts, "model.norm.weight", {D}, zero_w);
	add_bf16_st(ts, "lm_head.weight", {V, D}, rvec(V * D));
	add_bf16_st(ts, "model.layers.0.input_layernorm.weight", {D}, zero_w);
	add_bf16_st(ts, "model.layers.0.post_attention_layernorm.weight", {D}, zero_w);
	add_bf16_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD}, zero_qk);
	add_bf16_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD}, zero_qk);
	add_bf16_st(ts, "model.layers.0.self_attn.q_proj.weight", {2u * NH * HD, D},
	            rvec(2u * NH * HD * D));
	add_bf16_st(ts, "model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
	            rvec(NKV * HD * D));
	add_bf16_st(ts, "model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
	            rvec(NKV * HD * D));
	add_bf16_st(ts, "model.layers.0.self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
	add_bf16_st(ts, "model.layers.0.mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16_st(ts, "model.layers.0.mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16_st(ts, "model.layers.0.mlp.down_proj.weight", {D, FF}, rvec(D * FF));
	{
		SfTensor pid;
		pid.name = "position_ids";
		pid.dtype = "I64";
		pid.shape = {1u, 16u};
		pid.bytes.resize(16u * sizeof(int64_t));
		std::memcpy(pid.bytes.data(), pos_ids.data(), pid.bytes.size());
		ts.push_back(std::move(pid));

		SfTensor f64t;
		f64t.name = "aux_f64_scale";
		f64t.dtype = "F64";
		f64t.shape = {4u};
		f64t.bytes = aux_f64_bytes;
		ts.push_back(std::move(f64t));
	}
	write_safetensors_file(q_src.path / "model.safetensors", ts);

	const int32_t toks[2] = {3, 17};
	std::vector<float> base_logits;
	std::string err;
	CHECK(run_cpu_logits(q_src.path.string(), toks, 2u, base_logits, err), err.c_str());

	auto check_norm_and_logits = [&](const fs::path &dir, bool expect_prebaked_disk,
	                                 double min_cos, const char *label) {
		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(dir.string(), store, &err) == 0, err.c_str());
		for (const auto &np :
		     std::vector<std::pair<const char *, const std::vector<float> *>>{
			     {"output_norm.weight", &zero_w},
			     {"blk.0.attn_norm.weight", &zero_w},
			     {"blk.0.post_attention_norm.weight", &zero_w},
			     {"blk.0.attn_q_norm.weight", &zero_qk},
			     {"blk.0.attn_k_norm.weight", &zero_qk},
		     }) {
			const TensorView *tv = store->find_tensor(np.first);
			CHECK(tv != nullptr, label);
			std::vector<uint8_t> sc;
			const uint8_t *ptr = nullptr;
			size_t nb = 0u;
			CHECK(store->materialize_tensor(*tv, sc, &ptr, &nb, &err) == 0,
			      err.c_str());
			const auto *fv = reinterpret_cast<const float *>(ptr);
			for (size_t i = 0u; i < np.second->size(); i++) {
				const float expected = 1.0f + (*np.second)[i];
				CHECK(std::fabs(fv[i] - expected) < 2e-2f, label);
			}
		}

		SafetensorsHfArchive ar;
		CHECK(ar.open(dir.string(), &err) == 0, err.c_str());
		const auto it = ar.raw_tensors().find("model.norm.weight");
		CHECK(it != ar.raw_tensors().end(), label);
		std::vector<float> raw_norm(D);
		quant_decode_float_row(it->second.data, it->second.dtype, D, raw_norm.data());
		const float exp_disk0 = expect_prebaked_disk ? (1.0f + zero_w[0]) : zero_w[0];
		CHECK(std::fabs(raw_norm[0] - exp_disk0) < 2e-2f, label);

		/* Verify I64 position_ids and F64 aux_f64_scale survived with verbatim dtypes and exact bytes. */
		JsonValue hdr;
		CHECK(read_safetensors_header(dir / "model.safetensors", hdr, err), err.c_str());
		const JsonValue *pe = hdr.find("position_ids");
		CHECK(pe && pe->find("dtype") && pe->find("dtype")->as_string() == "I64",
		      "position_ids verbatim dtype must remain I64");
		const auto pit = ar.raw_tensors().find("position_ids");
		CHECK(pit != ar.raw_tensors().end() &&
		              pit->second.nbytes == pos_ids.size() * sizeof(int64_t) &&
		              std::memcmp(pit->second.data, pos_ids.data(), pit->second.nbytes) ==
		                      0,
		      "position_ids payload preserved byte-for-byte");

		const JsonValue *fe = hdr.find("aux_f64_scale");
		CHECK(fe && fe->find("dtype") && fe->find("dtype")->as_string() == "F64",
		      "aux_f64_scale verbatim dtype must remain F64");
		const auto fit = ar.raw_tensors().find("aux_f64_scale");
		CHECK(fit != ar.raw_tensors().end() && fit->second.dtype == PlaneDtype::Unknown &&
		              fit->second.raw_dtype == "F64" &&
		              fit->second.nbytes == aux_f64_bytes.size() &&
		              std::memcmp(fit->second.data, aux_f64_bytes.data(),
		                          fit->second.nbytes) == 0,
		      "aux_f64_scale payload preserved byte-for-byte");

		std::vector<float> ql;
		CHECK(run_cpu_logits(dir.string(), toks, 2u, ql, err), err.c_str());
		const double cos = cosine_similarity(base_logits, ql);
		std::printf("  Qwen3.5 %s cos=%.6f\n", label, cos);
		CHECK(cos >= min_cos, label);
	};

	/* dense -> MLX4 */
	SafetensorsQuantOptions o_mlx;
	o_mlx.input_path = q_src.path.string();
	o_mlx.output_dir = q_mlx.path.string();
	o_mlx.format = SafetensorsQuantFormat::MlxAffine;
	o_mlx.bits = 4u;
	o_mlx.group_size = 64u;
	CHECK(quantize_safetensors(o_mlx, nullptr, &err) == 0, err.c_str());
	check_norm_and_logits(q_mlx.path, true, 0.95, "dense->MLX4");

	/* dense -> FP8 */
	SafetensorsQuantOptions o_fp8;
	o_fp8.input_path = q_src.path.string();
	o_fp8.output_dir = q_fp8.path.string();
	o_fp8.format = SafetensorsQuantFormat::Fp8;
	o_fp8.fp8_mode = Fp8ScaleMode::Block2D;
	o_fp8.fp8_block_size = 32u;
	CHECK(quantize_safetensors(o_fp8, nullptr, &err) == 0, err.c_str());
	check_norm_and_logits(q_fp8.path, false, 0.995, "dense->FP8");

	/* MLX4 -> FP8 (--requantize) */
	SafetensorsQuantOptions o_m2f = o_fp8;
	o_m2f.input_path = q_mlx.path.string();
	o_m2f.output_dir = q_m2f.path.string();
	o_m2f.requantize = true;
	CHECK(quantize_safetensors(o_m2f, nullptr, &err) == 0, err.c_str());
	check_norm_and_logits(q_m2f.path, false, 0.95, "MLX4->FP8");

	/* FP8 -> MLX4 (--requantize) */
	SafetensorsQuantOptions o_f2m = o_mlx;
	o_f2m.input_path = q_fp8.path.string();
	o_f2m.output_dir = q_f2m.path.string();
	o_f2m.requantize = true;
	CHECK(quantize_safetensors(o_f2m, nullptr, &err) == 0, err.c_str());
	check_norm_and_logits(q_f2m.path, true, 0.95, "FP8->MLX4");

	std::printf("[PASS] qwen35_norm_and_i64_passthrough\n");
}

void test_vision_whisper_requantize_and_llama4_reject()
{
	std::mt19937 rng(202612u);
	std::normal_distribution<float> dist(0.0f, 0.05f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};
	std::string err;

	/* 1. Vision linear weight under --requantize (Qwen3-VL MLX8 -> MLX4) */
	{
		TempDir v_src("vis_src"), v_out("vis_out");
		write_text(v_src.path / "config.json", R"({
			"model_type": "qwen3_vl",
			"text_config": {
				"model_type": "qwen3",
				"vocab_size": 32,
				"hidden_size": 64,
				"intermediate_size": 64,
				"num_hidden_layers": 1,
				"num_attention_heads": 2,
				"num_key_value_heads": 2,
				"head_dim": 32,
				"rms_norm_eps": 1e-6,
				"rope_theta": 10000.0
			},
			"vision_config": {
				"model_type": "qwen3_vl",
				"depth": 1,
				"hidden_size": 64,
				"intermediate_size": 128,
				"out_hidden_size": 64,
				"num_heads": 2,
				"in_channels": 3,
				"patch_size": 4,
				"temporal_patch_size": 2,
				"spatial_merge_size": 2
			},
			"quantization": {"bits": 8, "group_size": 64}
		})");

		const std::vector<float> vis_qkv = rvec(192u * 64u);
		std::vector<SfTensor> ts;
		add_bf16_st(ts, "model.language_model.embed_tokens.weight", {32, 64},
		            rvec(32u * 64u));
		add_bf16_st(ts, "model.language_model.norm.weight", {64},
		            std::vector<float>(64, 1.0f));
		add_mlx8_st(ts, "model.language_model.layers.0.self_attn.q_proj", 64u, 64u,
		            rvec(64u * 64u));
		add_mlx8_st(ts, "model.visual.blocks.0.attn.qkv", 192u, 64u, vis_qkv);
		write_safetensors_file(v_src.path / "model.safetensors", ts);

		SafetensorsQuantOptions opts;
		opts.input_path = v_src.path.string();
		opts.output_dir = v_out.path.string();
		opts.format = SafetensorsQuantFormat::MlxAffine;
		opts.bits = 4u;
		opts.group_size = 64u;
		opts.requantize = true;
		SafetensorsQuantStats st{};
		CHECK(quantize_safetensors(opts, &st, &err) == 0, err.c_str());
		CHECK(st.quantized_tensors == 1u, "only text projection quantized");

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(v_out.path.string(), store, &err) == 0, err.c_str());
		const TensorView *vtv = store->find_tensor("vision.blk.0.attn_qkv.weight");
		CHECK(vtv != nullptr && vtv->type == GgmlType::BF16,
		      "vision linear weight dequantized to BF16");
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		CHECK(store->materialize_tensor(*vtv, sc, &ptr, &nb, &err) == 0, err.c_str());
		std::vector<float> got(192u * 64u);
		quant_decode_float_row(ptr, PlaneDtype::BF16, 192u * 64u, got.data());
		const double cos = cosine_similarity(vis_qkv, got);
		CHECK(cos >= 0.999, "vision dequantized weight parity");
	}

	/* 2. Whisper linear weight under --requantize */
	{
		TempDir w_src("whisp_src"), w_out("whisp_out");
		write_text(w_src.path / "config.json", R"({
			"architectures": ["WhisperForConditionalGeneration"],
			"n_mels": 80,
			"n_audio_state": 64,
			"n_audio_head": 2,
			"n_audio_layer": 1,
			"n_text_state": 64,
			"n_text_head": 2,
			"n_text_layer": 1,
			"n_vocab": 128,
			"n_audio_ctx": 1500,
			"n_text_ctx": 64,
			"quantization": {"bits": 8, "group_size": 64}
		})");

		const std::vector<float> w_q = rvec(64u * 64u);
		std::vector<SfTensor> ts;
		add_mlx8_st(ts, "model.encoder.layers.0.self_attn.q_proj", 64u, 64u, w_q);
		write_safetensors_file(w_src.path / "model.safetensors", ts);

		SafetensorsQuantOptions opts;
		opts.input_path = w_src.path.string();
		opts.output_dir = w_out.path.string();
		opts.format = SafetensorsQuantFormat::MlxAffine;
		opts.bits = 4u;
		opts.group_size = 64u;
		opts.requantize = true;
		CHECK(quantize_safetensors(opts, nullptr, &err) == 0, err.c_str());

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(w_out.path.string(), store, &err) == 0, err.c_str());
		const TensorView *wtv =
			store->find_tensor("whisper.encoder.layers.0.self_attn.q_proj.weight");
		CHECK(wtv != nullptr && wtv->type == GgmlType::BF16,
		      "whisper linear weight dequantized to BF16");
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		CHECK(store->materialize_tensor(*wtv, sc, &ptr, &nb, &err) == 0, err.c_str());
		std::vector<float> got(64u * 64u);
		quant_decode_float_row(ptr, PlaneDtype::BF16, 64u * 64u, got.data());
		CHECK(cosine_similarity(w_q, got) >= 0.999, "whisper dequantized weight parity");
	}

	/* 3. Reject Llama 4 HF BF16 transposed [E, in, out] 3D expert tensors before touching out_dir */
	{
		TempDir l4_src("l4_src"), l4_parent("l4_parent");
		const fs::path l4_out = l4_parent.path / "never_created";
		write_text(l4_src.path / "config.json", R"({
			"model_type": "llama4_text",
			"vocab_size": 64,
			"hidden_size": 64,
			"intermediate_size": 128,
			"intermediate_size_mlp": 128,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 2,
			"head_dim": 32,
			"num_local_experts": 2,
			"num_experts_per_tok": 1,
			"torch_dtype": "bfloat16"
		})");
		std::vector<SfTensor> ts;
		add_bf16_st(ts, "model.embed_tokens.weight", {64, 64}, rvec(64u * 64u));
		add_bf16_st(ts, "model.layers.0.feed_forward.experts.gate_up_proj", {2, 64, 256},
		            rvec(2u * 64u * 256u));
		write_safetensors_file(l4_src.path / "model.safetensors", ts);

		SafetensorsQuantOptions opts;
		opts.input_path = l4_src.path.string();
		opts.output_dir = l4_out.string();
		opts.format = SafetensorsQuantFormat::MlxAffine;
		opts.bits = 4u;
		opts.group_size = 64u;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -ENOTSUP,
		      "Llama 4 transposed [E, in, out] experts must fail with -ENOTSUP");
		CHECK(!fs::exists(l4_out), "Llama 4 rejection must not create or touch output_dir");
	}

	std::printf("[PASS] vision_whisper_requantize_and_llama4_reject\n");
}

void test_assets_overwrite_and_sentence_transformers()
{
	std::mt19937 rng(778899u);
	std::normal_distribution<float> dist(0.0f, 0.05f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};
	std::string err;

	/* 1. SentenceTransformers sidecars (modules.json + 1_Pooling + 2_Dense) + st_dense exclusion */
	TempDir st_src("st_src"), st_out("st_out"), st_src2("st_src2");
	build_dense_llama_bf16(st_src.path, 64u, 128u, 128u, 4u, 2u, 32u, 1u, 5511u);
	/* Switch config.json to qwen3 embedding-friendly config while keeping existing tensors. */
	{
		JsonValue cfg;
		CHECK(json_parse(read_text(st_src.path / "config.json"), cfg, &err) == 0,
		      err.c_str());
		cfg["model_type"] = "qwen3";
		write_text(st_src.path / "config.json", json_stringify(cfg));
	}
	write_text(st_src.path / "tokenizer.model", "dummy_tok_model");
	write_text(st_src.path / "chat_template.jinja", "old_template");
	write_text(st_src.path / "config_sentence_transformers.json",
	           R"({"prompts":{"query":"Query: "}})");
	write_text(st_src.path / "modules.json", R"([
		{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},
		{"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},
		{"idx":2,"name":"2","path":"2_Dense","type":"sentence_transformers.models.Dense"},
		{"idx":3,"name":"3","path":"","type":"sentence_transformers.models.Normalize"}
	])");
	fs::create_directories(st_src.path / "1_Pooling");
	write_text(st_src.path / "1_Pooling/config.json",
	           R"({"pooling_mode_mean_tokens":true,"pooling_mode_cls_token":false})");
	fs::create_directories(st_src.path / "2_Dense");
	write_text(
		st_src.path / "2_Dense/config.json",
		R"({"in_features":128,"out_features":64,"bias":true,"activation_function":"torch.nn.modules.activation.Tanh"})");
	{
		std::vector<SfTensor> dts;
		add_f32_st(dts, "linear.weight", {64, 128}, rvec(64u * 128u));
		add_f32_st(dts, "linear.bias", {64}, rvec(64u));
		write_safetensors_file(st_src.path / "2_Dense/model.safetensors", dts);
	}

	SafetensorsQuantOptions opts;
	opts.input_path = st_src.path.string();
	opts.output_dir = st_out.path.string();
	opts.format = SafetensorsQuantFormat::MlxAffine;
	opts.bits = 4u;
	opts.group_size = 64u;
	CHECK(quantize_safetensors(opts, nullptr, &err) == 0, err.c_str());

	CHECK(fs::exists(st_out.path / "modules.json"), "modules.json copied");
	CHECK(fs::exists(st_out.path / "config_sentence_transformers.json"),
	      "config_sentence_transformers.json copied");
	CHECK(fs::exists(st_out.path / "1_Pooling/config.json"), "1_Pooling copied");
	CHECK(fs::exists(st_out.path / "2_Dense/config.json"), "2_Dense config copied");
	CHECK(fs::exists(st_out.path / "2_Dense/model.safetensors"), "2_Dense weights copied");

	/* Root model.safetensors must NOT contain synthetic "st_dense." tensors. */
	{
		JsonValue root_hdr;
		CHECK(read_safetensors_header(st_out.path / "model.safetensors", root_hdr, err),
		      err.c_str());
		for (const auto &kv : root_hdr.as_object()) {
			CHECK(kv.first.compare(0u, 9u, "st_dense.") != 0,
			      "root model.safetensors must exclude synthetic st_dense. entries");
		}
	}

	/* Reload via open_model_store() and verify SentenceTransformers metadata + st_dense weights. */
	{
		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(st_out.path.string(), store, &err) == 0, err.c_str());
		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0, err.c_str());
		CHECK(mc.encoder.default_pool == EmbedPoolMode::Mean, "1_Pooling mean mode loaded");
		CHECK(mc.encoder.normalize_embeddings, "Normalize module active");
		CHECK(mc.encoder.st_dense_layers.size() == 1u &&
		              mc.encoder.st_dense_layers[0].in_features == 128u &&
		              mc.encoder.st_dense_layers[0].out_features == 64u,
		      "2_Dense layer config loaded");
		CHECK(store->find_tensor("st_dense.0.weight") != nullptr &&
		              store->find_tensor("st_dense.0.bias") != nullptr,
		      "st_dense.0 weights loaded");
	}

	/* 2. Overwrite with read-only (0444) asset + stale asset/subdir cleanup */
	std::error_code perm_ec;
	fs::permissions(st_out.path / "chat_template.jinja",
	                fs::perms::owner_read | fs::perms::group_read | fs::perms::others_read,
	                fs::perm_options::replace, perm_ec);
	CHECK(!perm_ec, "chmod 0444 chat_template.jinja");

	build_dense_llama_bf16(st_src2.path, 64u, 128u, 128u, 4u, 2u, 32u, 1u, 6622u);
	write_text(st_src2.path / "chat_template.jinja", "new_template");
	/* Note: st_src2 intentionally omits tokenizer.model, modules.json, 1_Pooling, 2_Dense. */

	opts.input_path = st_src2.path.string();
	opts.overwrite = true;
	CHECK(quantize_safetensors(opts, nullptr, &err) == 0, err.c_str());
	CHECK(read_text(st_out.path / "chat_template.jinja") == "new_template",
	      "0444 destination asset unlinked and replaced on --overwrite");
	CHECK(!fs::exists(st_out.path / "tokenizer.model"),
	      "stale tokenizer.model purged on --overwrite");
	CHECK(!fs::exists(st_out.path / "modules.json"),
	      "stale modules.json purged on --overwrite");
	CHECK(!fs::exists(st_out.path / "1_Pooling") && !fs::exists(st_out.path / "2_Dense"),
	      "stale SentenceTransformers subdirs purged on --overwrite");

	/* 3. Unsafe relative path in modules.json rejected with -EINVAL */
	{
		TempDir bad_st("bad_st"), bad_parent("bad_st_out");
		const fs::path bad_out = bad_parent.path / "never_created";
		build_dense_llama_bf16(bad_st.path, 64u, 128u, 128u, 4u, 2u, 32u, 1u, 7733u);
		write_text(bad_st.path / "modules.json", R"([
			{"idx":0,"name":"1","path":"../escape","type":"sentence_transformers.models.Pooling"}
		])");
		opts.input_path = bad_st.path.string();
		opts.output_dir = bad_out.string();
		opts.overwrite = false;
		CHECK(quantize_safetensors(opts, nullptr, &err) == -EINVAL,
		      "unsafe '..' path in modules.json must fail with -EINVAL");
		CHECK(!fs::exists(bad_out),
		      "unsafe modules.json path must fail before touching output_dir");
	}

	std::printf("[PASS] assets_overwrite_and_sentence_transformers\n");
}

} /* namespace */

int main()
{
	test_dense_formats_and_parity();
	test_multi_shard_companion_cohesion();
	test_moe_3d_and_requantize();
	test_zero_centered_norm_unaligned_and_safety();
	test_qwen35_norm_and_i64_passthrough();
	test_vision_whisper_requantize_and_llama4_reject();
	test_assets_overwrite_and_sentence_transformers();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_cinder_quantize_safetensors: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_cinder_quantize_safetensors: ALL TESTS PASSED\n");
	return 0;
}
