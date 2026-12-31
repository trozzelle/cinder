/*
 * Cinder: tests/test_engine_isq_metal.mm
 *
 * Live Apple Silicon Metal 3.1 / Metal 4 end-to-end parity tests for load-time
 * in-situ quantization (ISQ / --weights auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4):
 *   1. Synthetic BF16 Qwen3 dense checkpoint quantized on-the-fly with all 6
 *      ISQ schemes -> CPU vs MetalBackend parity (prefill n=8 + decode n=1)
 *      across Auto, Scalar, Wmma, and Mpp matmul paths.
 *   2. Synthetic BF16 Qwen3-MoE checkpoint quantized on-the-fly with all 6
 *      ISQ schemes -> CPU vs MetalBackend parity (prefill n=5 + decode n=1)
 *      across Auto, Scalar, Wmma, and Mpp matmul paths.
 *   3. End-to-end DualGpuEngine integration on SingleMetal with explicit
 *      --weights mlx4 and --weights auto (verifying both ample-budget no-op
 *      and tight-budget automatic scheme downgrade + clean generation).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "base/json.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "fit/quant_isq.h"
#include "runtime/scheduler/scheduler.h"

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
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_isq_metal_%s_%d_XXXXXX", tag,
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

uint16_t f32_to_bf16_bits(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	if ((u & 0x7F800000u) == 0x7F800000u)
		return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
	uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
	return static_cast<uint16_t>((u + round_bias) >> 16);
}

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void add_bf16_tensor(std::vector<SfTensor> &list, const std::string &name,
                     std::vector<uint64_t> shape, const std::vector<float> &vals)
{
	SfTensor t;
	t.name = name;
	t.dtype = "BF16";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		uint16_t b = f32_to_bf16_bits(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	list.push_back(std::move(t));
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
	uint64_t hdr_len = hdr_str.size();
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const SfTensor &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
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
	model["type"] = "BPE";
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue added = JsonValue::make_array();
	auto add_tok = [&](int64_t id, const char *content) {
		JsonValue o = JsonValue::make_object();
		o["id"] = id;
		o["content"] = content;
		o["special"] = true;
		added.push_back(std::move(o));
	};
	add_tok(1, "<eos>");
	add_tok(2, "<bos>");
	JsonValue root = JsonValue::make_object();
	root["model"] = std::move(model);
	root["added_tokens"] = std::move(added);
	write_text(dir / "tokenizer.json", json_stringify(root));
}

struct ParityErr {
	double max_abs = 0.0;
	double rel_l2 = 0.0;
	bool finite = true;
};

ParityErr compare_logits(const std::vector<float> &got, const std::vector<float> &ref)
{
	ParityErr e;
	double num = 0.0;
	double den = 0.0;
	for (size_t i = 0u; i < ref.size(); i++) {
		if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
			e.finite = false;
			return e;
		}
		const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
		e.max_abs = std::max(e.max_abs, std::fabs(d));
		num += d * d;
		den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
	}
	e.rel_l2 = (den > 1e-18) ? std::sqrt(num / den) : std::sqrt(num);
	return e;
}

const char *path_name(MatmulPath p)
{
	switch (p) {
	case MatmulPath::Auto:
		return "auto";
	case MatmulPath::Scalar:
		return "scalar";
	case MatmulPath::Wmma:
		return "wmma";
	case MatmulPath::Mpp:
		return "mpp";
	}
	return "unknown";
}

void build_dense_bf16_checkpoint(const fs::path &dir, uint32_t V, uint32_t L, uint32_t D,
                                 uint32_t FF, uint32_t NH, uint32_t NKV, uint32_t HD, uint32_t seed)
{
	std::mt19937 rng(seed);
	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = static_cast<int64_t>(L);
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["max_position_embeddings"] = 2048;
	cfg["bos_token_id"] = 2;
	cfg["eos_token_id"] = 1;
	cfg["tie_word_embeddings"] = false;
	write_text(dir / "config.json", json_stringify(cfg));
	write_minimal_tokenizer(dir, V);

	std::normal_distribution<float> wdist(0.0f, 0.06f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = wdist(rng);
		return v;
	};

	std::vector<SfTensor> ts;
	add_bf16_tensor(ts, "model.embed_tokens.weight", {V, D},
	                rand_vec(static_cast<size_t>(V) * D));
	add_bf16_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16_tensor(ts, "lm_head.weight", {V, D}, rand_vec(static_cast<size_t>(V) * D));
	for (uint32_t l = 0u; l < L; l++) {
		std::string lp = "model.layers." + std::to_string(l) + ".";
		add_bf16_tensor(ts, lp + "input_layernorm.weight", {D},
		                std::vector<float>(D, 1.0f));
		add_bf16_tensor(ts, lp + "post_attention_layernorm.weight", {D},
		                std::vector<float>(D, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.q_norm.weight", {HD},
		                std::vector<float>(HD, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.k_norm.weight", {HD},
		                std::vector<float>(HD, 1.0f));
		add_bf16_tensor(ts, lp + "self_attn.q_proj.weight", {NH * HD, D},
		                rand_vec(static_cast<size_t>(NH) * HD * D));
		add_bf16_tensor(ts, lp + "self_attn.k_proj.weight", {NKV * HD, D},
		                rand_vec(static_cast<size_t>(NKV) * HD * D));
		add_bf16_tensor(ts, lp + "self_attn.v_proj.weight", {NKV * HD, D},
		                rand_vec(static_cast<size_t>(NKV) * HD * D));
		add_bf16_tensor(ts, lp + "self_attn.o_proj.weight", {D, NH * HD},
		                rand_vec(static_cast<size_t>(D) * NH * HD));
		add_bf16_tensor(ts, lp + "mlp.gate_proj.weight", {FF, D},
		                rand_vec(static_cast<size_t>(FF) * D));
		add_bf16_tensor(ts, lp + "mlp.up_proj.weight", {FF, D},
		                rand_vec(static_cast<size_t>(FF) * D));
		add_bf16_tensor(ts, lp + "mlp.down_proj.weight", {D, FF},
		                rand_vec(static_cast<size_t>(D) * FF));
	}
	write_safetensors_file(dir / "model.safetensors", ts);
}

void build_moe_bf16_checkpoint(const fs::path &dir, uint32_t V, uint32_t D, uint32_t FF, uint32_t E,
                               uint32_t NH, uint32_t NKV, uint32_t HD, uint32_t seed)
{
	std::mt19937 rng(seed);
	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3_moe";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 1;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["moe_intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_experts"] = static_cast<int64_t>(E);
	cfg["num_experts_per_tok"] = 2;
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["max_position_embeddings"] = 2048;
	cfg["bos_token_id"] = 2;
	cfg["eos_token_id"] = 1;
	cfg["tie_word_embeddings"] = false;
	write_text(dir / "config.json", json_stringify(cfg));
	write_minimal_tokenizer(dir, V);

	std::normal_distribution<float> wdist(0.0f, 0.06f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = wdist(rng);
		return v;
	};

	std::vector<SfTensor> ts;
	add_bf16_tensor(ts, "model.embed_tokens.weight", {V, D},
	                rand_vec(static_cast<size_t>(V) * D));
	add_bf16_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16_tensor(ts, "lm_head.weight", {V, D}, rand_vec(static_cast<size_t>(V) * D));
	add_bf16_tensor(ts, "model.layers.0.input_layernorm.weight", {D},
	                std::vector<float>(D, 1.0f));
	add_bf16_tensor(ts, "model.layers.0.post_attention_layernorm.weight", {D},
	                std::vector<float>(D, 1.0f));
	add_bf16_tensor(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
	                std::vector<float>(HD, 1.0f));
	add_bf16_tensor(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
	                std::vector<float>(HD, 1.0f));
	add_bf16_tensor(ts, "model.layers.0.self_attn.q_proj.weight", {NH * HD, D},
	                rand_vec(static_cast<size_t>(NH) * HD * D));
	add_bf16_tensor(ts, "model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
	                rand_vec(static_cast<size_t>(NKV) * HD * D));
	add_bf16_tensor(ts, "model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
	                rand_vec(static_cast<size_t>(NKV) * HD * D));
	add_bf16_tensor(ts, "model.layers.0.self_attn.o_proj.weight", {D, NH * HD},
	                rand_vec(static_cast<size_t>(D) * NH * HD));
	add_bf16_tensor(ts, "model.layers.0.mlp.gate.weight", {E, D},
	                rand_vec(static_cast<size_t>(E) * D));
	for (uint32_t e = 0u; e < E; e++) {
		std::string ep = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
		add_bf16_tensor(ts, ep + "gate_proj.weight", {FF, D},
		                rand_vec(static_cast<size_t>(FF) * D));
		add_bf16_tensor(ts, ep + "up_proj.weight", {FF, D},
		                rand_vec(static_cast<size_t>(FF) * D));
		add_bf16_tensor(ts, ep + "down_proj.weight", {D, FF},
		                rand_vec(static_cast<size_t>(D) * FF));
	}
	write_safetensors_file(dir / "model.safetensors", ts);
}

void run_cpu_vs_metal_isq_suite(const fs::path &ckpt_dir, const char *label,
                                const std::vector<int32_t> &prefill_toks, int32_t decode_tok)
{
	static constexpr IsqScheme kSchemes[] = {
		IsqScheme::Q8_0, IsqScheme::Fp8,  IsqScheme::Mlx8,
		IsqScheme::Mlx4, IsqScheme::Q4_0, IsqScheme::Mxfp4,
	};
	static constexpr MatmulPath kPaths[] = {
		MatmulPath::Scalar,
		MatmulPath::Wmma,
		MatmulPath::Mpp,
		MatmulPath::Auto,
	};

	for (IsqScheme sc : kSchemes) {
		std::unique_ptr<ModelStore> raw;
		std::string err;
		CHECK(open_model_store(ckpt_dir.string(), raw, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(raw->parse_model_config(cfg, &err) == 0, err.c_str());

		IsqOptions isq{};
		isq.scheme = sc;
		auto store = wrap_model_store_isq(std::move(raw), isq);
		const auto *isq_st = dynamic_cast<const IsqModelStore *>(store.get());
		CHECK(isq_st != nullptr && isq_st->quantized_tensor_count() > 0u,
		      "ISQ store must quantize eligible tensors");

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "cpu load ISQ");
		CHECK(cpu->alloc_state(32u) == 0, "cpu alloc_state");
		std::vector<float> ref_p(cfg.vocab_size, 0.0f);
		std::vector<float> ref_d(cfg.vocab_size, 0.0f);
		CHECK(cpu->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
		              cpu->run_layer_range(0u, cfg.n_layers, 0u, prefill_toks.size()) ==
		                      0 &&
		              cpu->final_norm_and_lm_head(prefill_toks.size(), true,
		                                          ref_p.data()) == 0,
		      "cpu prefill");
		CHECK(cpu->embed_tokens(&decode_tok, 1u) == 0 &&
		              cpu->run_layer_range(0u, cfg.n_layers, prefill_toks.size(), 1u) ==
		                      0 &&
		              cpu->final_norm_and_lm_head(1u, true, ref_d.data()) == 0,
		      "cpu decode");

		for (MatmulPath mp : kPaths) {
			auto mtl = create_metal_backend(nullptr);
			CHECK(mtl != nullptr, "create_metal_backend");
			const int mrc = mtl->set_matmul_path(mp);
			if (mp == MatmulPath::Mpp && mrc == -ENOTSUP)
				continue; /* Skip Metal 4 MPP only on pre-Apple10 hardware */
			CHECK(mrc == 0, "set_matmul_path");
			CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0,
			      "metal load ISQ");
			CHECK(mtl->alloc_state(32u) == 0, "metal alloc_state");
			std::vector<float> got_p(cfg.vocab_size, 0.0f);
			std::vector<float> got_d(cfg.vocab_size, 0.0f);
			CHECK(mtl->embed_tokens(prefill_toks.data(), prefill_toks.size()) == 0 &&
			              mtl->run_layer_range(0u, cfg.n_layers, 0u,
			                                   prefill_toks.size()) == 0 &&
			              mtl->final_norm_and_lm_head(prefill_toks.size(), true,
			                                          got_p.data()) == 0,
			      "metal prefill");
			CHECK(mtl->embed_tokens(&decode_tok, 1u) == 0 &&
			              mtl->run_layer_range(0u, cfg.n_layers, prefill_toks.size(),
			                                   1u) == 0 &&
			              mtl->final_norm_and_lm_head(1u, true, got_d.data()) == 0,
			      "metal decode");

			const ParityErr ep = compare_logits(got_p, ref_p);
			const ParityErr ed = compare_logits(got_d, ref_d);
			const double max_rel = (mp == MatmulPath::Scalar) ? 2e-3 : 2e-2;
			if (!ep.finite || !ed.finite || ep.rel_l2 > max_rel ||
			    ed.rel_l2 > max_rel) {
				std::fprintf(stderr,
				             "[FAIL] %s scheme=%s path=%s: "
				             "prefill(fin=%d rel=%.5g abs=%.5g) "
				             "decode(fin=%d rel=%.5g abs=%.5g) limit=%.5g\n",
				             label, isq_scheme_name(sc), path_name(mp),
				             ep.finite ? 1 : 0, ep.rel_l2, ep.max_abs,
				             ed.finite ? 1 : 0, ed.rel_l2, ed.max_abs, max_rel);
				g_fails++;
			}
		}
	}
	std::printf("[PASS] metal_isq_e2e_%s (all 6 schemes x Scalar/Wmma/Mpp/Auto)\n", label);
}

void test_metal_isq_dense_and_moe()
{
	TempDir dense_dir("dense");
	build_dense_bf16_checkpoint(dense_dir.path, 64u, 2u, 128u, 128u, 4u, 2u, 32u, 20261213u);
	run_cpu_vs_metal_isq_suite(dense_dir.path, "dense", {2, 5, 11, 17, 23, 31, 42, 55}, 19);

	TempDir moe_dir("moe");
	build_moe_bf16_checkpoint(moe_dir.path, 32u, 128u, 64u, 4u, 4u, 2u, 32u, 987654u);
	run_cpu_vs_metal_isq_suite(moe_dir.path, "moe", {2, 4, 9, 15, 27}, 12);
}

void test_dual_gpu_engine_isq_explicit_and_auto()
{
	/*
	 * Build a synthetic BF16 checkpoint (~64 MiB BF16 weights -> ~34 MiB Q8_0 -> ~18 MiB MLX4)
	 * so we can verify:
	 *   1. Explicit --weights mlx4 on SingleMetal initializes and generates cleanly.
	 *   2. --weights auto with generous Metal budget keeps IsqScheme::None.
	 *   3. --weights auto with a budget tighter than BF16+overhead (~600 MiB) automatically
	 *      downgrades to a quantized scheme and generates cleanly.
	 */
	TempDir td("engine");
	build_dense_bf16_checkpoint(td.path, 64u, 2u, 1024u, 2048u, 8u, 2u, 128u, 771133u);

	/* Measure exact native vs Q8_0 vs Mlx4 footprints to set an exact budget bracket. */
	ModelFootprint fp_none{}, fp_q8{}, fp_mlx4{};
	std::string err;
	CHECK(inspect_model_footprint(td.path.string(), KvCacheType::F16, KvCacheType::F16, fp_none,
	                              &err) == 0,
	      err.c_str());
	IsqOptions q8_opts{};
	q8_opts.scheme = IsqScheme::Q8_0;
	CHECK(inspect_model_footprint(td.path.string(), KvCacheType::F16, KvCacheType::F16, fp_q8,
	                              &err, RecurrentStateFormat::Fp32, q8_opts) == 0,
	      err.c_str());
	IsqOptions mlx4_opts{};
	mlx4_opts.scheme = IsqScheme::Mlx4;
	CHECK(inspect_model_footprint(td.path.string(), KvCacheType::F16, KvCacheType::F16, fp_mlx4,
	                              &err, RecurrentStateFormat::Fp32, mlx4_opts) == 0,
	      err.c_str());
	CHECK(fp_none.total_weight_bytes > fp_q8.total_weight_bytes &&
	              fp_q8.total_weight_bytes > fp_mlx4.total_weight_bytes,
	      "ISQ footprints must strictly shrink from BF16 -> Q8_0 -> MLX4");
	CHECK(fp_mlx4.weight_format_label.find("ISQ mlx4") != std::string::npos,
	      "weight_format_label must annotate ISQ scheme");

	/* 1. Explicit --weights mlx4 on SingleMetal */
	{
		EngineOptions opts;
		opts.mode = ExecMode::SingleMetal;
		opts.model_path = td.path.string();
		opts.context_len = 64u;
		opts.max_tokens = 4u;
		opts.prefix_cache_slots = 0u;
		opts.isq.scheme = IsqScheme::Mlx4;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(eng.options().isq.scheme == IsqScheme::Mlx4,
		      "explicit ISQ scheme must stay Mlx4");
		RunStats st{};
		std::vector<int32_t> out_toks;
		CHECK(eng.generate(
			      {2, 3, 4}, 4u, st,
			      [&](int32_t tok, const std::string &) {
				      out_toks.push_back(tok);
				      return true;
			      },
			      &err) == 0,
		      err.c_str());
		CHECK(!out_toks.empty(), "explicit ISQ mlx4 must generate tokens");
		eng.shutdown();
	}

	/* 2. --weights auto with ample budget -> keeps IsqScheme::None */
	{
		EngineOptions opts;
		opts.mode = ExecMode::SingleMetal;
		opts.model_path = td.path.string();
		opts.context_len = 64u;
		opts.max_tokens = 2u;
		opts.prefix_cache_slots = 0u;
		opts.isq.is_auto = true;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(!eng.options().isq.is_auto && eng.options().isq.scheme == IsqScheme::None,
		      "--weights auto with ample budget must resolve to None");
		eng.shutdown();
	}

	/* 3. --weights auto with budget strictly between Q8_0 need and BF16 need -> Q8_0 */
	{
		const uint64_t kv_64 = fp_none.kv_bytes_per_token * 64u;
		const uint64_t need_none =
			fp_none.total_weight_bytes + kv_64 + fp_none.runtime_overhead_bytes;
		const uint64_t need_q8 =
			fp_q8.total_weight_bytes + kv_64 + fp_q8.runtime_overhead_bytes;
		CHECK(need_none > need_q8 + 4ull * 1024ull * 1024ull,
		      "need_none must exceed need_q8 by > 4 MiB");
		const double mid_gb =
			static_cast<double>(need_q8 + (need_none - need_q8) / 2ull) / 1e9;

		EngineOptions opts;
		opts.mode = ExecMode::SingleMetal;
		opts.model_path = td.path.string();
		opts.context_len = 64u;
		opts.max_tokens = 3u;
		opts.prefix_cache_slots = 0u;
		opts.metal_vram_budget_gb = static_cast<float>(mid_gb);
		opts.isq.is_auto = true;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, err.c_str());
		CHECK(!eng.options().isq.is_auto && eng.options().isq.scheme == IsqScheme::Q8_0,
		      "--weights auto with mid budget must downgrade to Q8_0");
		RunStats st{};
		std::vector<int32_t> out_toks;
		CHECK(eng.generate(
			      {2, 5, 6}, 3u, st,
			      [&](int32_t tok, const std::string &) {
				      out_toks.push_back(tok);
				      return true;
			      },
			      &err) == 0,
		      err.c_str());
		CHECK(!out_toks.empty(), "auto-ISQ Q8_0 must generate tokens");
		eng.shutdown();
	}

	std::printf("[PASS] dual_gpu_engine_isq_explicit_and_auto\n");
}

} /* namespace */

int main()
{
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (!dev) {
			std::fprintf(stderr, "No Metal device available\n");
			return 1;
		}
		std::printf("test_engine_isq_metal on %s\n", [[dev name] UTF8String]);
		test_metal_isq_dense_and_moe();
		test_dual_gpu_engine_isq_explicit_and_auto();
	}
	if (g_fails > 0) {
		std::fprintf(stderr, "test_engine_isq_metal: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_isq_metal: all ISQ Metal 4 E2E parity & auto-fit tests "
	            "passed\n");
	return 0;
}
