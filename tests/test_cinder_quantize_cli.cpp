/*
 * Cinder CLI Test: tests/test_cinder_quantize_cli.cpp
 *
 * Tests unified CLI argument parsing, format/flag scope validation, container
 * auto-detection, cross-container rejection, JSON summary output, and
 * end-to-end `cmd_quantize()` dispatch for both Safetensors and GGUF inputs.
 */

#include "cli/cinder_quantize.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "formats/gguf_writer.h"
#include "base/json.h"
#include "formats/model_store.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::cli;

namespace
{

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (cond) {                                                                        \
			g_pass++;                                                                  \
		} else {                                                                           \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		path = fs::temp_directory_path() /
		       (std::string("cinder_qcli_") + tag + "_" + std::to_string(::getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path, ec);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

std::vector<uint8_t> make_bf16_weights(size_t n, uint32_t seed)
{
	std::vector<uint8_t> out(n * 2u, 0u);
	uint32_t s = seed;
	for (size_t i = 0u; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		const float v =
			(static_cast<float>(static_cast<int32_t>(s)) / 2147483648.0f) * 0.5f;
		write_u16_le(out.data() + i * 2u, f32_to_bf16(v));
	}
	return out;
}

std::vector<uint8_t> make_f32_ones(size_t n)
{
	std::vector<uint8_t> out(n * 4u, 0u);
	const float one = 1.0f;
	for (size_t i = 0u; i < n; i++)
		std::memcpy(out.data() + i * 4u, &one, 4u);
	return out;
}

bool write_mini_safetensors_model(const fs::path &dir)
{
	std::error_code ec;
	fs::create_directories(dir, ec);
	const uint32_t V = 64u, D = 64u, FF = 128u;

	{
		std::ofstream cofs(dir / "config.json");
		cofs << R"({
  "model_type": "llama",
  "architectures": ["LlamaForCausalLM"],
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "vocab_size": 64,
  "rms_norm_eps": 1e-5,
  "max_position_embeddings": 256,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16"
})";
	}
	{
		std::ofstream tofs(dir / "tokenizer.json");
		tofs << "{\"version\":\"1.0\"}\n";
	}

	struct TensorSpec {
		std::string name;
		std::string dtype;
		std::vector<uint64_t> shape;
		std::vector<uint8_t> bytes;
	};
	std::vector<TensorSpec> ts;
	ts.push_back({"model.embed_tokens.weight", "BF16", {V, D}, make_bf16_weights(V * D, 1u)});
	ts.push_back({"model.layers.0.input_layernorm.weight", "F32", {D}, make_f32_ones(D)});
	ts.push_back({"model.layers.0.self_attn.q_proj.weight",
	              "BF16",
	              {D, D},
	              make_bf16_weights(D * D, 2u)});
	ts.push_back({"model.layers.0.self_attn.k_proj.weight",
	              "BF16",
	              {D, D},
	              make_bf16_weights(D * D, 3u)});
	ts.push_back({"model.layers.0.self_attn.v_proj.weight",
	              "BF16",
	              {D, D},
	              make_bf16_weights(D * D, 4u)});
	ts.push_back({"model.layers.0.self_attn.o_proj.weight",
	              "BF16",
	              {D, D},
	              make_bf16_weights(D * D, 5u)});
	ts.push_back(
		{"model.layers.0.post_attention_layernorm.weight", "F32", {D}, make_f32_ones(D)});
	ts.push_back({"model.layers.0.mlp.gate_proj.weight",
	              "BF16",
	              {FF, D},
	              make_bf16_weights(FF * D, 6u)});
	ts.push_back({"model.layers.0.mlp.up_proj.weight",
	              "BF16",
	              {FF, D},
	              make_bf16_weights(FF * D, 7u)});
	ts.push_back({"model.layers.0.mlp.down_proj.weight",
	              "BF16",
	              {D, FF},
	              make_bf16_weights(D * FF, 8u)});
	ts.push_back({"model.norm.weight", "F32", {D}, make_f32_ones(D)});
	ts.push_back({"lm_head.weight", "BF16", {V, D}, make_bf16_weights(V * D, 9u)});

	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
	for (const auto &t : ts) {
		JsonValue e = JsonValue::make_object();
		e["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(JsonValue(static_cast<int64_t>(d)));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(off)));
		offs.push_back(JsonValue(static_cast<int64_t>(off + t.bytes.size())));
		e["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(e);
		off += t.bytes.size();
	}
	std::string hdr_str = json_stringify(hdr);
	while ((hdr_str.size() % 8u) != 0u)
		hdr_str.push_back(' ');
	const uint64_t hlen = hdr_str.size();

	std::ofstream ofs(dir / "model.safetensors", std::ios::binary | std::ios::trunc);
	ofs.write(reinterpret_cast<const char *>(&hlen), 8);
	ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const auto &t : ts)
		ofs.write(reinterpret_cast<const char *>(t.bytes.data()),
		          static_cast<std::streamsize>(t.bytes.size()));
	return ofs.good();
}

bool write_mini_gguf_model(const fs::path &path)
{
	const uint32_t V = 64u, D = 256u, FF = 512u;
	GgufWriter w;
	w.set_string("general.architecture", "llama");
	w.set_string("general.name", "mini-llama");
	w.set_u32("llama.context_length", 256u);
	w.set_u32("llama.embedding_length", D);
	w.set_u32("llama.block_count", 1u);
	w.set_u32("llama.feed_forward_length", FF);
	w.set_u32("llama.attention.head_count", 4u);
	w.set_u32("llama.attention.head_count_kv", 4u);
	GgufMetaEntry eps{};
	eps.type = GgufValType::Float32;
	eps.f64 = 1e-5;
	w.set_meta("llama.attention.layer_norm_rms_epsilon", eps);

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		GgmlType type;
		std::vector<uint8_t> bytes;
	};
	std::vector<TSpec> ts;
	ts.push_back({"token_embd.weight", {D, V}, GgmlType::BF16, make_bf16_weights(D * V, 11u)});
	ts.push_back({"blk.0.attn_norm.weight", {D}, GgmlType::F32, make_f32_ones(D)});
	ts.push_back(
		{"blk.0.attn_q.weight", {D, D}, GgmlType::BF16, make_bf16_weights(D * D, 12u)});
	ts.push_back(
		{"blk.0.attn_k.weight", {D, D}, GgmlType::BF16, make_bf16_weights(D * D, 13u)});
	ts.push_back(
		{"blk.0.attn_v.weight", {D, D}, GgmlType::BF16, make_bf16_weights(D * D, 14u)});
	ts.push_back({"blk.0.attn_output.weight",
	              {D, D},
	              GgmlType::BF16,
	              make_bf16_weights(D * D, 15u)});
	ts.push_back({"blk.0.ffn_norm.weight", {D}, GgmlType::F32, make_f32_ones(D)});
	ts.push_back(
		{"blk.0.ffn_gate.weight", {D, FF}, GgmlType::BF16, make_bf16_weights(D * FF, 16u)});
	ts.push_back(
		{"blk.0.ffn_up.weight", {D, FF}, GgmlType::BF16, make_bf16_weights(D * FF, 17u)});
	ts.push_back(
		{"blk.0.ffn_down.weight", {FF, D}, GgmlType::BF16, make_bf16_weights(FF * D, 18u)});
	ts.push_back({"output_norm.weight", {D}, GgmlType::F32, make_f32_ones(D)});
	ts.push_back({"output.weight", {D, V}, GgmlType::BF16, make_bf16_weights(D * V, 19u)});

	std::string err;
	for (const auto &t : ts) {
		if (w.add_tensor(t.name, t.dims, t.type, t.bytes.size(), &err) != 0)
			return false;
	}
	if (w.begin_file(path.string(), 32u, &err) != 0)
		return false;
	for (const auto &t : ts) {
		if (w.write_tensor_bytes(t.bytes.data(), t.bytes.size(), &err) != 0 ||
		    w.finish_tensor(&err) != 0)
			return false;
	}
	return w.finish(&err) == 0;
}

void test_arg_parsing()
{
	QuantizeCliOptions opts;
	std::string err;

	/* Help */
	CHECK(parse_quantize_args({"--help"}, opts, err) == 0 && opts.help, "--help sets help");

	/* Missing required args */
	CHECK(parse_quantize_args({"model_dir"}, opts, err) == -EINVAL,
	      "missing --format/-o fails");
	CHECK(parse_quantize_args({"model_dir", "--format", "mlx4"}, opts, err) == -EINVAL,
	      "missing -o fails");

	/* Valid MLX with mixed bits & --flag=val syntax */
	CHECK(parse_quantize_args({"src", "--format=mlx4", "-o", "out", "--group-size=32",
	                           "--embed-bits", "8", "--output-bits=6", "--max-shard-gb", "2.0",
	                           "--threads", "4", "--requantize", "--overwrite", "--json"},
	                          opts, err) == 0,
	      "valid MLX args parse");
	CHECK(opts.format == QuantizeTargetFormat::Mlx4, "format == Mlx4");
	CHECK(opts.group_size == 32u && opts.embed_bits == 8u && opts.output_bits == 6u,
	      "MLX group_size and mixed bits parsed");
	CHECK(opts.quantize_embed && opts.quantize_output && opts.requantize && opts.overwrite &&
	              opts.json_out,
	      "MLX boolean flags parsed");

	/* Valid FP8 row & block */
	CHECK(parse_quantize_args({"src", "-f", "fp8", "-o", "out", "--fp8-mode", "block",
	                           "--block-size", "64"},
	                          opts, err) == 0,
	      "valid FP8 block args parse");
	CHECK(parse_quantize_args({"src", "-f", "fp8", "-o", "out", "--fp8-mode", "row"}, opts,
	                          err) == 0,
	      "valid FP8 row args parse");

	/* Valid GGUF overrides */
	CHECK(parse_quantize_args({"src.gguf", "-f", "q4_k_m", "-o", "out.gguf", "--embed-type",
	                           "q8_0", "--output-type", "f16"},
	                          opts, err) == 0,
	      "valid GGUF args parse");
	CHECK(opts.embed_type == GgmlType::Q8_0 && opts.output_type == GgmlType::F16,
	      "GGUF embed/output overrides parsed");

	/* Scope rejections */
	CHECK(parse_quantize_args({"src", "-f", "fp8", "-o", "out", "--group-size", "64"}, opts,
	                          err) == -EINVAL,
	      "--group-size rejected on fp8");
	CHECK(parse_quantize_args({"src", "-f", "q4_k_m", "-o", "out", "--group-size", "64"}, opts,
	                          err) == -EINVAL,
	      "--group-size rejected on q4_k_m");
	CHECK(parse_quantize_args({"src", "-f", "mlx4", "-o", "out", "--block-size", "64"}, opts,
	                          err) == -EINVAL,
	      "--block-size rejected on mlx4");
	CHECK(parse_quantize_args(
		      {"src", "-f", "fp8", "-o", "out", "--fp8-mode", "row", "--block-size", "64"},
		      opts, err) == -EINVAL,
	      "--block-size rejected on fp8 row mode");
	CHECK(parse_quantize_args({"src", "-f", "fp8", "-o", "out", "--quantize-embed"}, opts,
	                          err) == -EINVAL,
	      "--quantize-embed rejected on fp8");
	CHECK(parse_quantize_args({"src", "-f", "mlx4", "-o", "out", "--embed-type", "q8_0"}, opts,
	                          err) == -EINVAL,
	      "--embed-type rejected on mlx4");
	CHECK(parse_quantize_args({"src", "-f", "q8_0", "-o", "out", "--embed-bits", "8"}, opts,
	                          err) == -EINVAL,
	      "--embed-bits rejected on q8_0");
	CHECK(parse_quantize_args({"src", "-f", "q8_0", "-o", "out", "--max-shard-gb", "2"}, opts,
	                          err) == -EINVAL,
	      "--max-shard-gb rejected on q8_0");
	CHECK(parse_quantize_args({"src", "-f", "fp8", "-o", "out", "--block-size", "20"}, opts,
	                          err) == -EINVAL,
	      "non-multiple-of-16 --block-size rejected");
	CHECK(parse_quantize_args({"src", "-f", "mlx4", "-o", "out", "--dir", ""}, opts, err) ==
	              -EINVAL,
	      "empty --dir rejected");
	CHECK(parse_quantize_args({"src", "-f", "mlx4", "-o", "out", "--threads", " 4"}, opts,
	                          err) == -EINVAL,
	      "leading-whitespace --threads rejected");
	CHECK(parse_quantize_args({"src", "-f", "mlx4", "-o", "out", "--threads", " +4"}, opts,
	                          err) == -EINVAL,
	      "leading-whitespace signed --threads rejected");
	CHECK(parse_quantize_args({"src", "-f", "mlx4", "-o", "out", "--max-shard-gb", " 2.0"},
	                          opts, err) == -EINVAL,
	      "leading-whitespace --max-shard-gb rejected");
	CHECK(parse_quantize_args({"src", "-f", "mlx4", "-o", "out", "--max-shard-gb", "0x1p1"},
	                          opts, err) == -EINVAL,
	      "hex-float --max-shard-gb rejected");
}

std::string json_str(const JsonValue &obj, const char *key)
{
	const JsonValue *v = obj.find(key);
	return (v && v->is_string()) ? v->as_string() : std::string();
}

int64_t json_i64(const JsonValue &obj, const char *key, int64_t def = -1)
{
	const JsonValue *v = obj.find(key);
	return (v && v->is_number()) ? v->as_int(def) : def;
}

bool json_bool_val(const JsonValue &obj, const char *key, bool def)
{
	const JsonValue *v = obj.find(key);
	return (v && v->is_bool()) ? v->as_bool(def) : def;
}

double json_num(const JsonValue &obj, const char *key, double def = -1.0)
{
	const JsonValue *v = obj.find(key);
	return (v && v->is_number()) ? v->as_double(def) : def;
}

int run_capturing_stdout(const std::function<int()> &fn, std::string &captured)
{
	captured.clear();
	std::fflush(stdout);
	const int saved = ::dup(STDOUT_FILENO);
	int pipefd[2] = {-1, -1};
	if (saved < 0 || ::pipe(pipefd) != 0) {
		if (saved >= 0)
			::close(saved);
		return -1;
	}
	::dup2(pipefd[1], STDOUT_FILENO);
	::close(pipefd[1]);

	const int rc = fn();
	std::fflush(stdout);
	::dup2(saved, STDOUT_FILENO);
	::close(saved);

	char buf[1024];
	for (;;) {
		const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
		if (n <= 0)
			break;
		captured.append(buf, static_cast<size_t>(n));
	}
	::close(pipefd[0]);
	return rc;
}

void test_e2e_dispatch_and_cross_container()
{
	TempDir tmp("e2e");
	const fs::path st_in = tmp.path / "st_in";
	const fs::path gg_in = tmp.path / "model.gguf";
	CHECK(write_mini_safetensors_model(st_in), "create mini safetensors model");
	CHECK(write_mini_gguf_model(gg_in), "create mini gguf model");

	CHECK(detect_quantize_container(st_in.string()) == QuantizeContainer::Safetensors,
	      "detect safetensors dir");
	CHECK(detect_quantize_container(gg_in.string()) == QuantizeContainer::Gguf,
	      "detect gguf file");

	InstallPaths dummy_paths{};

	/* Cross-container rejections must return exit code 2 */
	CHECK(cmd_quantize(dummy_paths, {st_in.string(), "--format", "q4_k_m", "-o",
	                                 (tmp.path / "bad1.gguf").string()}) == 2,
	      "safetensors + q4_k_m rejected with exit 2");
	CHECK(cmd_quantize(dummy_paths, {gg_in.string(), "--format", "mlx4", "-o",
	                                 (tmp.path / "bad2").string()}) == 2,
	      "gguf + mlx4 rejected with exit 2");
	CHECK(cmd_quantize(dummy_paths,
	                   {gg_in.string(), "--format", "mxfp4", "-o",
	                    (tmp.path / "bad3.gguf").string(), "--max-shard-gb", "2.0"}) == 2,
	      "gguf + mxfp4 + --max-shard-gb rejected with exit 2");
	CHECK(cmd_quantize(dummy_paths, {st_in.string(), "--format", "mxfp4", "-o",
	                                 (tmp.path / "bad4").string(), "--embed-type", "q8_0"}) ==
	              2,
	      "safetensors + mxfp4 + --embed-type rejected with exit 2");

	/* End-to-end Safetensors -> mlx4 + reload */
	const fs::path st_out = tmp.path / "st_mlx4";
	CHECK(cmd_quantize(dummy_paths, {st_in.string(), "--format", "mlx4", "-o", st_out.string(),
	                                 "--threads", "2"}) == 0,
	      "cmd_quantize safetensors -> mlx4 succeeds");
	{
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(st_out.string(), store, &err) == 0 && store != nullptr,
		      "reload mlx4 safetensors output via open_model_store");
	}

	/* End-to-end Safetensors -> mxfp4 (ambiguous format name auto-routes to Safetensors) */
	const fs::path st_mxfp4 = tmp.path / "st_mxfp4";
	{
		std::string st_json_raw;
		CHECK(run_capturing_stdout(
			      [&]() {
				      return cmd_quantize(dummy_paths,
			                                  {st_in.string(), "-f", "mxfp4", "-o",
			                                   st_mxfp4.string(), "--json"});
			      },
			      st_json_raw) == 0,
		      "cmd_quantize safetensors -> mxfp4 --json succeeds");
		JsonValue j;
		std::string jerr;
		CHECK(json_parse(st_json_raw, j, &jerr) == 0 && j.is_object(),
		      "safetensors --json output parses as JSON object");
		CHECK(json_str(j, "schema") == "cinder.quantize/v1",
		      "safetensors --json schema == cinder.quantize/v1");
		CHECK(json_str(j, "container") == "safetensors",
		      "safetensors --json container == safetensors");
		CHECK(json_str(j, "format") == "mxfp4", "safetensors --json format == mxfp4");
		CHECK(json_bool_val(j, "requantized", true) == false,
		      "safetensors --json requantized == false");
		CHECK(json_i64(j, "total_tensors") == 12 && json_i64(j, "quantized_tensors") == 7 &&
		              json_i64(j, "passthrough_tensors") == 5 &&
		              json_i64(j, "skipped_unaligned_tensors") == 0,
		      "safetensors --json tensor counts match");
		CHECK(json_i64(j, "shards_written") == 1 && json_i64(j, "input_weight_bytes") > 0 &&
		              json_i64(j, "output_bytes") > 0 && json_num(j, "elapsed_ms") >= 0.0,
		      "safetensors --json shards, bytes, and elapsed_ms valid");
	}
	{
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(st_mxfp4.string(), store, &err) == 0 && store != nullptr,
		      "reload mxfp4 safetensors output via open_model_store");
	}

	/* End-to-end GGUF -> q4_k_m + reload */
	const fs::path gg_out = tmp.path / "out_q4km.gguf";
	CHECK(cmd_quantize(dummy_paths, {gg_in.string(), "--format", "q4_k_m", "-o",
	                                 gg_out.string(), "--threads", "2"}) == 0,
	      "cmd_quantize gguf -> q4_k_m succeeds");
	{
		GgufFile gf;
		std::string err;
		CHECK(gf.open(gg_out.string(), &err) == 0, "reload q4_k_m gguf output");
		uint32_t ftype = 0u;
		CHECK(gf.get_u32("general.file_type", ftype) && ftype == 15u,
		      "q4_k_m sets general.file_type = 15");
	}

	/* End-to-end GGUF -> mxfp4 (ambiguous format name auto-routes to GGUF) */
	const fs::path gg_mxfp4 = tmp.path / "out_mxfp4.gguf";
	{
		std::string gg_json_raw;
		CHECK(run_capturing_stdout(
			      [&]() {
				      return cmd_quantize(dummy_paths,
			                                  {gg_in.string(), "-f", "mxfp4", "-o",
			                                   gg_mxfp4.string(), "--json"});
			      },
			      gg_json_raw) == 0,
		      "cmd_quantize gguf -> mxfp4 --json succeeds");
		JsonValue j;
		std::string jerr;
		CHECK(json_parse(gg_json_raw, j, &jerr) == 0 && j.is_object(),
		      "gguf --json output parses as JSON object");
		CHECK(json_str(j, "schema") == "cinder.quantize/v1",
		      "gguf --json schema == cinder.quantize/v1");
		CHECK(json_str(j, "container") == "gguf", "gguf --json container == gguf");
		CHECK(json_str(j, "format") == "mxfp4", "gguf --json format == mxfp4");
		CHECK(json_bool_val(j, "requantized", true) == false,
		      "gguf --json requantized == false");
		CHECK(json_i64(j, "total_tensors") == 12 && json_i64(j, "quantized_tensors") == 7 &&
		              json_i64(j, "passthrough_tensors") == 5 &&
		              json_i64(j, "skipped_unaligned_tensors") == 0,
		      "gguf --json tensor counts match");
		CHECK(json_i64(j, "shards_written") == 1 && json_i64(j, "input_weight_bytes") > 0 &&
		              json_i64(j, "output_bytes") > 0 && json_num(j, "elapsed_ms") >= 0.0,
		      "gguf --json shards, bytes, and elapsed_ms valid");
	}
	{
		GgufFile gf;
		std::string err;
		CHECK(gf.open(gg_mxfp4.string(), &err) == 0, "reload mxfp4 gguf output");
		uint32_t ftype = 0u;
		CHECK(gf.get_u32("general.file_type", ftype) && ftype == 38u,
		      "gguf mxfp4 sets general.file_type = 38");
	}

	/* Directory with only config.json (no .safetensors files) must not misclassify */
	const fs::path cfg_only = tmp.path / "config_only_dir";
	{
		std::error_code ec;
		fs::create_directories(cfg_only, ec);
		std::ofstream ofs(cfg_only / "config.json");
		ofs << "{\"model_type\":\"llama\"}\n";
	}
	CHECK(detect_quantize_container(cfg_only.string()) == QuantizeContainer::Unknown,
	      "config.json-only directory is not misclassified as safetensors");
	CHECK(cmd_quantize(dummy_paths, {cfg_only.string(), "--format", "q4_k_m", "-o",
	                                 (tmp.path / "bad_cfg.gguf").string()}) == 1,
	      "config.json-only directory returns exit 1 (not cross-container exit 2)");

	/* Non-existent input path returns exit 1; --help returns exit 0 */
	CHECK(cmd_quantize(dummy_paths, {(tmp.path / "does_not_exist").string(), "-f", "mlx4", "-o",
	                                 (tmp.path / "bad_missing").string()}) == 1,
	      "missing input path returns exit 1");
	{
		std::string help_out;
		CHECK(run_capturing_stdout([&]() { return cmd_quantize(dummy_paths, {"--help"}); },
		                           help_out) == 0 &&
		              help_out.find("Usage: cinder quantize") != std::string::npos,
		      "cmd_quantize --help returns 0 and prints usage");
	}

	/* Cached model resolution via --dir */
	const fs::path cache_dir = tmp.path / "models_cache";
	const fs::path cached_entry = cache_dir / "acme--mini-llama";
	CHECK(write_mini_safetensors_model(cached_entry), "create cached mini safetensors model");
	{
		std::ofstream mofs(cached_entry / "cinder-model.json");
		mofs << R"({"id":"acme/mini-llama","format":"mlx","entry":".","revision":"main","total_bytes":100000,"pulled_at":"2026-12-15T00:00:00Z"})";
	}
	const fs::path cached_out = tmp.path / "cached_mlx4";
	CHECK(cmd_quantize(dummy_paths, {"acme/mini-llama", "--dir", cache_dir.string(), "-f",
	                                 "mlx4", "-o", cached_out.string()}) == 0,
	      "cmd_quantize resolves cached model via --dir");
	{
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(cached_out.string(), store, &err) == 0 && store != nullptr,
		      "reload quantized cached model via open_model_store");
	}
}

} /* namespace */

int main()
{
	test_arg_parsing();
	test_e2e_dispatch_and_cross_container();
	std::printf("test_cinder_quantize_cli: %d passed, %d failed\n", g_pass, g_fail);
	return g_fail == 0 ? 0 : 1;
}
