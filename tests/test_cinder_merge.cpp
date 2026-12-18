/*
 * Cinder CLI unit tests: tests/test_cinder_merge.cpp
 *
 * Tests zero-Python streaming offline LoRA merge (`cinder merge`):
 *   1. Multi-format stacked merge (HF PEFT + MLX-LM + GGUF LoRA) into F32 / BF16
 *      single-shard and multi-shard safetensors checkpoints with index.json and
 *      tokenizer asset copying.
 *   2. Exact CpuRefBackend equivalence between merged checkpoint and base + runtime LoRA.
 *   3. --dequantize merge of an MLX 4-bit quantized safetensors base checkpoint.
 *   4. Error guards: non-empty output dir without --overwrite (-EEXIST), quantized
 *      base without --dequantize (-ENOTSUP).
 */

#include "backend.h"
#include "cli/cinder_merge.h"
#include "ggml_dequant.h"
#include "json.h"
#include "lora.h"
#include "model_store.h"
#include "quant_isq.h"
#include "safetensors_hf.h"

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
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_merge_%s_%d_XXXXXX", tag,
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

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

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
	for (const SfTensor &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
}

void write_gguf_lora(const fs::path &p, float alpha, const std::string &stem, uint32_t in_d,
                     uint32_t out_d, uint32_t rank, const std::vector<float> &A,
                     const std::vector<float> &B)
{
	std::vector<uint8_t> buf;
	auto put_raw = [&](const void *src, size_t n) {
		const auto *b = static_cast<const uint8_t *>(src);
		buf.insert(buf.end(), b, b + n);
	};
	auto put_u32 = [&](uint32_t v) { put_raw(&v, 4u); };
	auto put_u64 = [&](uint64_t v) { put_raw(&v, 8u); };
	auto put_f32 = [&](float v) { put_raw(&v, 4u); };
	auto put_str = [&](const std::string &s) {
		put_u64(s.size());
		put_raw(s.data(), s.size());
	};
	auto put_kv_str = [&](const std::string &k, const std::string &v) {
		put_str(k);
		put_u32(8u);
		put_str(v);
	};
	auto put_kv_f32 = [&](const std::string &k, float v) {
		put_str(k);
		put_u32(6u);
		put_f32(v);
	};

	put_raw("GGUF", 4u);
	put_u32(3u);
	put_u64(2u);
	put_u64(3u);
	put_kv_str("general.type", "adapter");
	put_kv_str("adapter.type", "lora");
	put_kv_f32("adapter.lora.alpha", alpha);

	const uint64_t nb_a = A.size() * 4u;
	const uint64_t off_b = (nb_a + 31ull) & ~31ull;
	put_str(stem + ".lora_a");
	put_u32(2u);
	put_u64(in_d);
	put_u64(rank);
	put_u32(0u);
	put_u64(0u);
	put_str(stem + ".lora_b");
	put_u32(2u);
	put_u64(rank);
	put_u64(out_d);
	put_u32(0u);
	put_u64(off_b);
	while ((buf.size() % 32u) != 0u)
		buf.push_back(0u);
	put_raw(A.data(), A.size() * 4u);
	while ((buf.size() % 32u) != 0u)
		buf.push_back(0u);
	put_raw(B.data(), B.size() * 4u);
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(buf.data()),
	        static_cast<std::streamsize>(buf.size()));
}

std::vector<float> transpose_2d(const std::vector<float> &m, uint32_t R, uint32_t C)
{
	std::vector<float> out(m.size());
	for (uint32_t r = 0u; r < R; r++)
		for (uint32_t c = 0u; c < C; c++)
			out[static_cast<size_t>(c) * R + r] = m[static_cast<size_t>(r) * C + c];
	return out;
}

void test_streaming_merge_and_multi_shard_equivalence()
{
	const uint32_t V = 32u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u;
	std::mt19937 rng(778899u);
	std::normal_distribution<float> dist(0.0f, 0.08f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = f16_to_f32(f32_to_f16(dist(rng)));
		return v;
	};

	TempDir base_dir("base"), peft_dir("peft"), mlx_dir("mlx"), gguf_dir("gguf"),
		out_f32("out_f32"), out_sharded("out_sharded");

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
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
	write_text(base_dir.path / "config.json", json_stringify(cfg));
	write_text(base_dir.path / "tokenizer.json", R"({"version":"1.0"})");

	std::vector<SfTensor> bts;
	add_f32_st(bts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_f32_st(bts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_f32_st(bts, "lm_head.weight", {V, D}, rvec(V * D));
	add_f32_st(bts, "model.layers.0.input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_f32_st(bts, "model.layers.0.post_attention_layernorm.weight", {D},
	           std::vector<float>(D, 1.0f));
	add_f32_st(bts, "model.layers.0.self_attn.q_norm.weight", {HD},
	           std::vector<float>(HD, 1.0f));
	add_f32_st(bts, "model.layers.0.self_attn.k_norm.weight", {HD},
	           std::vector<float>(HD, 1.0f));
	add_f32_st(bts, "model.layers.0.self_attn.q_proj.weight", {NH * HD, D}, rvec(NH * HD * D));
	add_f32_st(bts, "model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
	           rvec(NKV * HD * D));
	add_f32_st(bts, "model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
	           rvec(NKV * HD * D));
	add_f32_st(bts, "model.layers.0.self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
	add_f32_st(bts, "model.layers.0.mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_f32_st(bts, "model.layers.0.mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_f32_st(bts, "model.layers.0.mlp.down_proj.weight", {D, FF}, rvec(D * FF));
	write_safetensors_file(base_dir.path / "model.safetensors", bts);

	/* Three distinct format adapters: HF PEFT (q_proj), MLX-LM (gate_proj), GGUF LoRA (o_proj) */
	write_text(peft_dir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":8})");
	{
		std::vector<SfTensor> pt;
		add_f32_st(pt, "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
		           {4, D}, rvec(4u * D));
		add_f32_st(pt, "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
		           {NH * HD, 4}, rvec(NH * HD * 4u));
		write_safetensors_file(peft_dir.path / "adapter_model.safetensors", pt);
	}

	write_text(mlx_dir.path / "adapter_config.json",
	           R"({"lora_parameters":{"rank":2,"scale":1.5}})");
	{
		auto A = rvec(2u * D);
		auto B = rvec(FF * 2u);
		std::vector<SfTensor> mt;
		add_f32_st(mt, "model.layers.0.mlp.gate_proj.lora_a", {D, 2},
		           transpose_2d(A, 2u, D));
		add_f32_st(mt, "model.layers.0.mlp.gate_proj.lora_b", {2, FF},
		           transpose_2d(B, FF, 2u));
		write_safetensors_file(mlx_dir.path / "adapters.safetensors", mt);
	}

	const fs::path gguf_path = gguf_dir.path / "o_proj.gguf";
	write_gguf_lora(gguf_path, 4.0f, "blk.0.attn_output.weight", NH * HD, D, 4u,
	                rvec(4u * NH * HD), rvec(D * 4u));

	/* 1. Multi-shard F32 merge with tiny max_shard_gb to exercise sharding + index.json */
	MergeOptions mopts;
	mopts.base_model_path = base_dir.path.string();
	mopts.output_dir = out_sharded.path.string();
	mopts.overwrite = true;
	mopts.dtype = MergeDtype::F32;
	mopts.max_shard_gb = 0.0001; /* 100 KB -> forces multiple shards */
	mopts.loras = {
		{"", peft_dir.path.string(), 0.7f, true},
		{"", mlx_dir.path.string(), 0.9f, true},
		{"", gguf_path.string(), 1.1f, true},
	};
	MergeStats st{};
	std::string err;
	CHECK(merge_lora_to_safetensors(mopts, &st, &err) == 0, err.c_str());
	CHECK(st.merged_tensors == 3u && st.shards_written > 1u,
	      "must merge 3 tensors across multiple shards");
	CHECK(fs::exists(out_sharded.path / "model.safetensors.index.json"),
	      "multi-shard merge must write index.json");
	CHECK(fs::exists(out_sharded.path / "tokenizer.json"), "merge must copy tokenizer.json");

	/* Refusing non-empty output directory without --overwrite */
	mopts.overwrite = false;
	CHECK(merge_lora_to_safetensors(mopts, nullptr, &err) == -EEXIST,
	      "non-empty output dir without --overwrite must return -EEXIST");

	/* Refusing in-place overwrite of base_model_path (prevents SIGBUS / base corruption) */
	{
		MergeOptions inplace = mopts;
		inplace.output_dir = base_dir.path.string();
		inplace.overwrite = true;
		CHECK(merge_lora_to_safetensors(inplace, nullptr, &err) == -EINVAL,
		      "in-place output_dir == base_model_path must return -EINVAL");
	}

	/* Overwriting a multi-shard dir with a single-shard merge removes stale index.json & old shards */
	{
		TempDir ow_dir("overwrite_cleanup");
		MergeOptions ow = mopts;
		ow.output_dir = ow_dir.path.string();
		ow.overwrite = true;
		ow.max_shard_gb = 0.0001;
		CHECK(merge_lora_to_safetensors(ow, nullptr, &err) == 0, err.c_str());
		CHECK(fs::exists(ow_dir.path / "model.safetensors.index.json"),
		      "initial multi-shard creates index.json");
		ow.max_shard_gb = 4.5;
		MergeStats ow_st{};
		CHECK(merge_lora_to_safetensors(ow, &ow_st, &err) == 0, err.c_str());
		CHECK(ow_st.shards_written == 1u, "second merge writes single shard");
		CHECK(fs::exists(ow_dir.path / "model.safetensors"),
		      "single-shard model.safetensors exists");
		CHECK(!fs::exists(ow_dir.path / "model.safetensors.index.json"),
		      "stale model.safetensors.index.json must be removed on --overwrite");
	}

	/* 2. Exact CpuRefBackend equivalence: merged sharded checkpoint == base + 3 runtime LoRAs */
	std::unique_ptr<ModelStore> st_base, st_merged;
	CHECK(open_model_store(base_dir.path.string(), st_base, &err) == 0, err.c_str());
	CHECK(open_model_store(out_sharded.path.string(), st_merged, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(st_base->parse_model_config(mcfg, &err) == 0, err.c_str());

	LoraAdapter ad1, ad2, ad3;
	CHECK(load_lora_adapter(peft_dir.path.string(), &mcfg, ad1, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(mlx_dir.path.string(), &mcfg, ad2, &err) == 0, err.c_str());
	CHECK(load_lora_adapter(gguf_path.string(), &mcfg, ad3, &err) == 0, err.c_str());

	auto cpu_rt = create_cpu_backend();
	CHECK(cpu_rt->load_model(*st_base, mcfg, 0u, 1u, true, true) == 0, "load base");
	CHECK(cpu_rt->alloc_state(16u) == 0, "alloc base");
	auto *cpu_rt_lora = cpu_rt->lora_capability();
	CHECK(cpu_rt_lora != nullptr && cpu_rt_lora->load_lora_adapter(1u, ad1, &err) == 0 &&
	              cpu_rt_lora->load_lora_adapter(2u, ad2, &err) == 0 &&
	              cpu_rt_lora->load_lora_adapter(3u, ad3, &err) == 0,
	      "load 3 runtime LoRAs");
	const ActiveLoraBinding binds[3] = {{1u, 0.7f}, {2u, 0.9f}, {3u, 1.1f}};
	CHECK(cpu_rt_lora->set_active_loras(binds, 3u) == 0, "activate 3 LoRAs");

	auto cpu_m = create_cpu_backend();
	CHECK(cpu_m->load_model(*st_merged, mcfg, 0u, 1u, true, true) == 0, "load merged");
	CHECK(cpu_m->alloc_state(16u) == 0, "alloc merged");

	const int32_t toks[3] = {1, 8, 19};
	std::vector<float> rt_out(V), m_out(V);
	CHECK(cpu_rt->embed_tokens(toks, 3u) == 0 && cpu_rt->run_layer_range(0u, 1u, 0u, 3u) == 0 &&
	              cpu_rt->final_norm_and_lm_head(3u, true, rt_out.data()) == 0,
	      "runtime forward");
	CHECK(cpu_m->embed_tokens(toks, 3u) == 0 && cpu_m->run_layer_range(0u, 1u, 0u, 3u) == 0 &&
	              cpu_m->final_norm_and_lm_head(3u, true, m_out.data()) == 0,
	      "merged forward");

	double max_diff = 0.0;
	for (uint32_t i = 0u; i < V; i++)
		max_diff = std::max<double>(max_diff, std::fabs(rt_out[i] - m_out[i]));
	CHECK(max_diff < 1e-4,
	      "merged multi-shard checkpoint must match 3 runtime LoRAs within 1e-4");

	std::printf(
		"[PASS] streaming_merge_and_multi_shard_equivalence (shards=%zu, max_diff=%.2e)\n",
		st.shards_written, max_diff);
}

void test_dequantize_mlx4_merge()
{
	/* Build a synthetic MLX 4-bit quantized Qwen3 base checkpoint and merge a LoRA with --dequantize. */
	const uint32_t V = 32u, D = 64u, FF = 64u, NH = 4u, NKV = 2u, HD = 16u;
	std::mt19937 rng(314159u);
	std::normal_distribution<float> dist(0.0f, 0.06f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};

	TempDir qdir("mlx4_base"), ldir("mlx4_lora"), odir("mlx4_merged");
	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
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
	JsonValue qcfg = JsonValue::make_object();
	qcfg["group_size"] = 64;
	qcfg["bits"] = 4;
	cfg["quantization"] = std::move(qcfg);
	write_text(qdir.path / "config.json", json_stringify(cfg));

	std::vector<SfTensor> ts;
	add_f32_st(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_f32_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_f32_st(ts, "lm_head.weight", {V, D}, rvec(V * D));
	add_f32_st(ts, "model.layers.0.input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_f32_st(ts, "model.layers.0.post_attention_layernorm.weight", {D},
	           std::vector<float>(D, 1.0f));
	add_f32_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
	           std::vector<float>(HD, 1.0f));
	add_f32_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
	           std::vector<float>(HD, 1.0f));

	auto add_mlx4 = [&](const std::string &stem, uint32_t R, uint32_t K) {
		auto f = rvec(static_cast<size_t>(R) * K);
		SfTensor tw, tsc, tb;
		tw.name = stem + ".weight";
		tw.dtype = "U32";
		tw.shape = {R, K / 8u};
		tw.bytes.resize(static_cast<size_t>(R) * (K / 2u));
		tsc.name = stem + ".scales";
		tsc.dtype = "F16";
		tsc.shape = {R, K / 64u};
		tsc.bytes.resize(static_cast<size_t>(R) * (K / 64u) * 2u);
		tb.name = stem + ".biases";
		tb.dtype = "F16";
		tb.shape = {R, K / 64u};
		tb.bytes.resize(static_cast<size_t>(R) * (K / 64u) * 2u);
		for (uint32_t r = 0u; r < R; r++) {
			isq_quantize_row_mlx4(
				f.data() + static_cast<size_t>(r) * K, K,
				tw.bytes.data() + static_cast<size_t>(r) * (K / 2u),
				tsc.bytes.data() + static_cast<size_t>(r) * (K / 64u) * 2u,
				tb.bytes.data() + static_cast<size_t>(r) * (K / 64u) * 2u);
		}
		ts.push_back(std::move(tw));
		ts.push_back(std::move(tsc));
		ts.push_back(std::move(tb));
	};
	add_mlx4("model.layers.0.self_attn.q_proj", NH * HD, D);
	add_mlx4("model.layers.0.self_attn.k_proj", NKV * HD, D);
	add_mlx4("model.layers.0.self_attn.v_proj", NKV * HD, D);
	add_mlx4("model.layers.0.self_attn.o_proj", D, NH * HD);
	add_mlx4("model.layers.0.mlp.gate_proj", FF, D);
	add_mlx4("model.layers.0.mlp.up_proj", FF, D);
	add_mlx4("model.layers.0.mlp.down_proj", D, FF);
	/* Include a regular .bias tensor to verify --dequantize NEVER deletes .bias tensors */
	add_f32_st(ts, "model.layers.0.self_attn.q_proj.bias", {NH * HD}, rvec(NH * HD));
	write_safetensors_file(qdir.path / "model.safetensors", ts);

	write_text(ldir.path / "adapter_config.json",
	           R"({"peft_type":"LORA","r":4,"lora_alpha":4})");
	{
		std::vector<SfTensor> lt;
		add_f32_st(lt, "model.layers.0.self_attn.q_proj.lora_A.weight", {4, D},
		           rvec(4u * D));
		add_f32_st(lt, "model.layers.0.self_attn.q_proj.lora_B.weight", {NH * HD, 4},
		           rvec(NH * HD * 4u));
		write_safetensors_file(ldir.path / "adapter_model.safetensors", lt);
	}

	/* Without --dequantize: must fail fast with -ENOTSUP */
	MergeOptions opts;
	opts.base_model_path = qdir.path.string();
	opts.output_dir = odir.path.string();
	opts.overwrite = true;
	opts.loras = {{"", ldir.path.string(), 1.0f, true}};
	std::string err;
	CHECK(merge_lora_to_safetensors(opts, nullptr, &err) == -ENOTSUP,
	      "quantized base without --dequantize must return -ENOTSUP");

	/* With --dequantize: succeeds, strips quantization from config.json, matches runtime LoRA */
	opts.dequantize = true;
	opts.dtype = MergeDtype::F32;
	MergeStats st{};
	CHECK(merge_lora_to_safetensors(opts, &st, &err) == 0, err.c_str());
	CHECK(st.dequantized_tensors == 7u && st.merged_tensors == 1u,
	      "dequantized 7 MLX4 projections and merged 1 LoRA target");

	std::unique_ptr<ModelStore> st_q, st_m;
	CHECK(open_model_store(qdir.path.string(), st_q, &err) == 0, err.c_str());
	CHECK(open_model_store(odir.path.string(), st_m, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(st_q->parse_model_config(mcfg, &err) == 0, err.c_str());
	LoraAdapter ad;
	CHECK(load_lora_adapter(ldir.path.string(), &mcfg, ad, &err) == 0, err.c_str());

	auto cpu_q = create_cpu_backend();
	CHECK(cpu_q->load_model(*st_q, mcfg, 0u, 1u, true, true) == 0 &&
	              cpu_q->alloc_state(16u) == 0,
	      "load MLX4 base");
	auto *cpu_q_lora = cpu_q->lora_capability();
	CHECK(cpu_q_lora != nullptr && cpu_q_lora->load_lora_adapter(1u, ad, &err) == 0,
	      "load LoRA on MLX4");
	const ActiveLoraBinding b{1u, 1.0f};
	CHECK(cpu_q_lora->set_active_loras(&b, 1u) == 0, "activate LoRA on MLX4");

	auto cpu_m = create_cpu_backend();
	CHECK(cpu_m->load_model(*st_m, mcfg, 0u, 1u, true, true) == 0 &&
	              cpu_m->alloc_state(16u) == 0,
	      "load dequantized+merged checkpoint");

	const int32_t toks[2] = {2, 11};
	std::vector<float> q_out(V), m_out(V);
	CHECK(cpu_q->embed_tokens(toks, 2u) == 0 && cpu_q->run_layer_range(0u, 1u, 0u, 2u) == 0 &&
	              cpu_q->final_norm_and_lm_head(2u, true, q_out.data()) == 0,
	      "MLX4+LoRA forward");
	CHECK(cpu_m->embed_tokens(toks, 2u) == 0 && cpu_m->run_layer_range(0u, 1u, 0u, 2u) == 0 &&
	              cpu_m->final_norm_and_lm_head(2u, true, m_out.data()) == 0,
	      "dequantized+merged forward");

	double max_diff = 0.0;
	for (uint32_t i = 0u; i < V; i++)
		max_diff = std::max<double>(max_diff, std::fabs(q_out[i] - m_out[i]));
	CHECK(max_diff < 1e-4, "dequantized+merged MLX4 must match MLX4+runtime LoRA within 1e-4");

	/* Verify regular .bias tensor was preserved in the dequantized output archive */
	{
		SafetensorsHfArchive out_arch;
		CHECK(out_arch.open(odir.path.string(), &err) == 0, err.c_str());
		CHECK(out_arch.raw_tensors().count("model.layers.0.self_attn.q_proj.bias") == 1u,
		      "--dequantize must preserve regular .bias tensors");
		CHECK(out_arch.raw_tensors().count("model.layers.0.self_attn.q_proj.scales") == 0u,
		      "--dequantize must drop .scales companion tensors");
	}

	std::printf("[PASS] dequantize_mlx4_merge (max_diff=%.2e)\n", max_diff);
}

void test_dequantize_per_expert_moe_and_qwen35_norm()
{
	/*
	 * 1. Per-expert 2D quantized MoE (qwen3_moe with MLX4 experts.<e>.{gate,up,down}_proj.*):
	 *    --dequantize must emit 2D [R, K] per-expert tensors (NOT 3D [E, R, K] per expert)
	 *    that reload cleanly via open_model_store() and match MLX4 + runtime LoRA.
	 */
	const uint32_t V = 32u, D = 64u, FF = 64u, NH = 4u, NKV = 2u, HD = 16u, E = 2u;
	std::mt19937 rng(777888u);
	std::normal_distribution<float> dist(0.0f, 0.05f);
	auto rvec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};
	auto add_mlx4 = [&](std::vector<SfTensor> &ts, const std::string &stem, uint32_t R,
	                    uint32_t K) {
		auto f = rvec(static_cast<size_t>(R) * K);
		SfTensor tw, tsc, tb;
		tw.name = stem + ".weight";
		tw.dtype = "U32";
		tw.shape = {R, K / 8u};
		tw.bytes.resize(static_cast<size_t>(R) * (K / 2u));
		tsc.name = stem + ".scales";
		tsc.dtype = "F16";
		tsc.shape = {R, K / 64u};
		tsc.bytes.resize(static_cast<size_t>(R) * (K / 64u) * 2u);
		tb.name = stem + ".biases";
		tb.dtype = "F16";
		tb.shape = {R, K / 64u};
		tb.bytes.resize(static_cast<size_t>(R) * (K / 64u) * 2u);
		for (uint32_t r = 0u; r < R; r++) {
			isq_quantize_row_mlx4(
				f.data() + static_cast<size_t>(r) * K, K,
				tw.bytes.data() + static_cast<size_t>(r) * (K / 2u),
				tsc.bytes.data() + static_cast<size_t>(r) * (K / 64u) * 2u,
				tb.bytes.data() + static_cast<size_t>(r) * (K / 64u) * 2u);
		}
		ts.push_back(std::move(tw));
		ts.push_back(std::move(tsc));
		ts.push_back(std::move(tb));
	};

	{
		TempDir qdir("moe_mlx4_base"), ldir("moe_lora"), odir("moe_deq");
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
		JsonValue qcfg = JsonValue::make_object();
		qcfg["group_size"] = 64;
		qcfg["bits"] = 4;
		cfg["quantization"] = std::move(qcfg);
		write_text(qdir.path / "config.json", json_stringify(cfg));

		std::vector<SfTensor> ts;
		add_f32_st(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
		add_f32_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
		add_f32_st(ts, "lm_head.weight", {V, D}, rvec(V * D));
		add_f32_st(ts, "model.layers.0.input_layernorm.weight", {D},
		           std::vector<float>(D, 1.0f));
		add_f32_st(ts, "model.layers.0.post_attention_layernorm.weight", {D},
		           std::vector<float>(D, 1.0f));
		add_f32_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
		           std::vector<float>(HD, 1.0f));
		add_f32_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
		           std::vector<float>(HD, 1.0f));
		add_f32_st(ts, "model.layers.0.mlp.gate.weight", {E, D}, rvec(E * D));
		add_mlx4(ts, "model.layers.0.self_attn.q_proj", NH * HD, D);
		add_mlx4(ts, "model.layers.0.self_attn.k_proj", NKV * HD, D);
		add_mlx4(ts, "model.layers.0.self_attn.v_proj", NKV * HD, D);
		add_mlx4(ts, "model.layers.0.self_attn.o_proj", D, NH * HD);
		for (uint32_t e = 0u; e < E; e++) {
			const std::string ep =
				"model.layers.0.mlp.experts." + std::to_string(e) + ".";
			add_mlx4(ts, ep + "gate_proj", FF, D);
			add_mlx4(ts, ep + "up_proj", FF, D);
			add_mlx4(ts, ep + "down_proj", D, FF);
		}
		write_safetensors_file(qdir.path / "model.safetensors", ts);

		write_text(ldir.path / "adapter_config.json",
		           R"({"peft_type":"LORA","r":4,"lora_alpha":4})");
		std::vector<SfTensor> lt;
		add_f32_st(lt, "model.layers.0.self_attn.q_proj.lora_A.weight", {4, D},
		           rvec(4u * D));
		add_f32_st(lt, "model.layers.0.self_attn.q_proj.lora_B.weight", {NH * HD, 4},
		           rvec(NH * HD * 4u));
		write_safetensors_file(ldir.path / "adapter_model.safetensors", lt);

		MergeOptions opts;
		opts.base_model_path = qdir.path.string();
		opts.output_dir = odir.path.string();
		opts.overwrite = true;
		opts.dequantize = true;
		opts.dtype = MergeDtype::F32;
		opts.loras = {{"", ldir.path.string(), 1.0f, true}};
		std::string err;
		CHECK(merge_lora_to_safetensors(opts, nullptr, &err) == 0, err.c_str());

		/* Verify per-expert output tensors are 2D [R, K] and reload cleanly. */
		SafetensorsHfArchive out_arch;
		CHECK(out_arch.open(odir.path.string(), &err) == 0, err.c_str());
		const auto it0 = out_arch.raw_tensors().find(
			"model.layers.0.mlp.experts.0.gate_proj.weight");
		CHECK(it0 != out_arch.raw_tensors().end() && it0->second.shape.size() == 2u &&
		              it0->second.shape[0] == FF && it0->second.shape[1] == D,
		      "per-expert dequantized tensor must have 2D [FF, D] shape");

		std::unique_ptr<ModelStore> st_q, st_m;
		CHECK(open_model_store(qdir.path.string(), st_q, &err) == 0, err.c_str());
		CHECK(open_model_store(odir.path.string(), st_m, &err) == 0, err.c_str());
		ModelConfig mcfg{};
		CHECK(st_q->parse_model_config(mcfg, &err) == 0, err.c_str());
		LoraAdapter ad;
		CHECK(load_lora_adapter(ldir.path.string(), &mcfg, ad, &err) == 0, err.c_str());
		auto cpu_q = create_cpu_backend();
		auto cpu_m = create_cpu_backend();
		auto *cpu_q_lora = cpu_q->lora_capability();
		CHECK(cpu_q->load_model(*st_q, mcfg, 0u, 1u, true, true) == 0 &&
		              cpu_q->alloc_state(16u) == 0 && cpu_q_lora != nullptr &&
		              cpu_q_lora->load_lora_adapter(1u, ad, &err) == 0,
		      "load MLX4 MoE + LoRA");
		const ActiveLoraBinding b{1u, 1.0f};
		CHECK(cpu_q_lora->set_active_loras(&b, 1u) == 0, "activate LoRA");
		CHECK(cpu_m->load_model(*st_m, mcfg, 0u, 1u, true, true) == 0 &&
		              cpu_m->alloc_state(16u) == 0,
		      "load dequantized MoE");
		const int32_t toks[2] = {1, 7};
		std::vector<float> q_out(V), m_out(V);
		CHECK(cpu_q->embed_tokens(toks, 2u) == 0 &&
		              cpu_q->run_layer_range(0u, 1u, 0u, 2u) == 0 &&
		              cpu_q->final_norm_and_lm_head(2u, true, q_out.data()) == 0,
		      "MLX4 MoE forward");
		CHECK(cpu_m->embed_tokens(toks, 2u) == 0 &&
		              cpu_m->run_layer_range(0u, 1u, 0u, 2u) == 0 &&
		              cpu_m->final_norm_and_lm_head(2u, true, m_out.data()) == 0,
		      "dequantized MoE forward");
		double max_diff = 0.0;
		for (uint32_t i = 0u; i < V; i++)
			max_diff = std::max<double>(max_diff, std::fabs(q_out[i] - m_out[i]));
		CHECK(max_diff < 1e-4, "dequantized per-expert MoE must match MLX4 + runtime LoRA");
	}

	/*
	 * 2. MLX quantized Qwen3.5 zero-centered RMSNorm re-centering:
	 *    MLX quantized checkpoint stores pre-baked effective norm (1 + w = 1.25).
	 *    After --dequantize strips quantization, the raw safetensors norm must be
	 *    zero-centered (w = 0.25) so reloading adds +1.0 once (effective 1.25, not 2.25).
	 */
	{
		TempDir qdir("q35_mlx4_base"), ldir("q35_lora"), odir("q35_deq");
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
		JsonValue lt_arr = JsonValue::make_array();
		lt_arr.push_back("full_attention");
		cfg["layer_types"] = std::move(lt_arr);
		JsonValue qcfg = JsonValue::make_object();
		qcfg["group_size"] = 64;
		qcfg["bits"] = 4;
		cfg["quantization"] = std::move(qcfg);
		write_text(qdir.path / "config.json", json_stringify(cfg));

		std::vector<SfTensor> ts;
		add_f32_st(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
		add_f32_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.25f));
		add_f32_st(ts, "lm_head.weight", {V, D}, rvec(V * D));
		add_f32_st(ts, "model.layers.0.input_layernorm.weight", {D},
		           std::vector<float>(D, 1.25f));
		add_f32_st(ts, "model.layers.0.post_attention_layernorm.weight", {D},
		           std::vector<float>(D, 1.25f));
		add_f32_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
		           std::vector<float>(HD, 1.25f));
		add_f32_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
		           std::vector<float>(HD, 1.25f));
		add_mlx4(ts, "model.layers.0.self_attn.q_proj", 2u * NH * HD, D);
		add_mlx4(ts, "model.layers.0.self_attn.k_proj", NKV * HD, D);
		add_mlx4(ts, "model.layers.0.self_attn.v_proj", NKV * HD, D);
		add_mlx4(ts, "model.layers.0.self_attn.o_proj", D, NH * HD);
		add_mlx4(ts, "model.layers.0.mlp.gate_proj", FF, D);
		add_mlx4(ts, "model.layers.0.mlp.up_proj", FF, D);
		add_mlx4(ts, "model.layers.0.mlp.down_proj", D, FF);
		write_safetensors_file(qdir.path / "model.safetensors", ts);

		write_text(ldir.path / "adapter_config.json",
		           R"({"peft_type":"LORA","r":4,"lora_alpha":4})");
		std::vector<SfTensor> lt;
		add_f32_st(lt, "model.layers.0.mlp.gate_proj.lora_A.weight", {4, D}, rvec(4u * D));
		add_f32_st(lt, "model.layers.0.mlp.gate_proj.lora_B.weight", {FF, 4},
		           rvec(FF * 4u));
		write_safetensors_file(ldir.path / "adapter_model.safetensors", lt);

		MergeOptions opts;
		opts.base_model_path = qdir.path.string();
		opts.output_dir = odir.path.string();
		opts.overwrite = true;
		opts.dequantize = true;
		opts.dtype = MergeDtype::F32;
		opts.loras = {{"", ldir.path.string(), 1.0f, true}};
		std::string err;
		CHECK(merge_lora_to_safetensors(opts, nullptr, &err) == 0, err.c_str());

		/* Reload dequantized checkpoint and verify effective norm is still 1.25 (not 2.25). */
		std::unique_ptr<ModelStore> st_m;
		CHECK(open_model_store(odir.path.string(), st_m, &err) == 0, err.c_str());
		const TensorView *norm_tv = st_m->find_tensor("output_norm.weight");
		CHECK(norm_tv != nullptr, "dequantized output_norm.weight exists");
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		CHECK(st_m->materialize_tensor(*norm_tv, sc, &ptr, &nb, &err) == 0, err.c_str());
		const auto *fv = reinterpret_cast<const float *>(ptr);
		CHECK(std::fabs(fv[0] - 1.25f) < 1e-5f,
		      "reloaded dequantized Qwen3.5 RMSNorm effective weight must remain 1.25");
	}

	std::printf("[PASS] dequantize_per_expert_moe_and_qwen35_norm\n");
}

} /* namespace */

int main()
{
	test_streaming_merge_and_multi_shard_equivalence();
	test_dequantize_mlx4_merge();
	test_dequantize_per_expert_moe_and_qwen35_norm();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_cinder_merge: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_cinder_merge: ALL TESTS PASSED\n");
	return 0;
}
