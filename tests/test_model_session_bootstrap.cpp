/*
 * Cinder Unit Tests: tests/test_model_session_bootstrap.cpp
 *
 * Offline ASan/UBSan unit tests for engine/model_session_bootstrap.{h,cpp}:
 *   - Canonical probe order (open_model_store(Metadata) -> parse_model_config ->
 *     tts_apply_arch_override before STT/TTS branching)
 *   - Single-device modality mode resolution & dual-GPU rejection
 *   - Unified --estimate-only fit evaluation
 *   - Uniform STT/TTS backend factory validation
 */
#include "model_session_bootstrap.h"
#include "json.h"
#include "mini_gguf.h"
#include "scheduler.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define CHECK_MSG(cond, msg)                                                                       \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s -- %s\n", __FILE__, __LINE__, #cond,  \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_bootstrap_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *res = mkdtemp(buf.data());
		if (res)
			path = res;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
};

void write_text_file(const fs::path &p, const std::string &content)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_minimal_safetensors(const fs::path &p)
{
	JsonValue header = JsonValue::make_object();
	JsonValue info = JsonValue::make_object();
	info["dtype"] = "F32";
	JsonValue shape = JsonValue::make_array();
	shape.push_back(JsonValue(static_cast<int64_t>(4)));
	info["shape"] = std::move(shape);
	JsonValue offs = JsonValue::make_array();
	offs.push_back(JsonValue(static_cast<int64_t>(0)));
	offs.push_back(JsonValue(static_cast<int64_t>(16)));
	info["data_offsets"] = std::move(offs);
	header["model.encoder.conv1.weight"] = std::move(info);

	const std::string hdr_str = json_stringify(header);
	const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
	const std::vector<uint8_t> payload(16u, 0u);

	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	f.write(reinterpret_cast<const char *>(payload.data()),
	        static_cast<std::streamsize>(payload.size()));
}

void write_minimal_whisper_fixture(const fs::path &dir)
{
	JsonValue vocab = JsonValue::make_object();
	vocab["a"] = static_cast<int64_t>(0);
	vocab["b"] = static_cast<int64_t>(1);
	write_text_file(dir / "vocab.json", json_stringify(vocab));
	write_text_file(dir / "merges.txt", "#version: 0.2\na b\n");

	JsonValue added = JsonValue::make_object();
	added["<|endoftext|>"] = static_cast<int64_t>(2);
	added["<|startoftranscript|>"] = static_cast<int64_t>(3);
	added["<|transcribe|>"] = static_cast<int64_t>(4);
	added["<|notimestamps|>"] = static_cast<int64_t>(5);
	write_text_file(dir / "added_tokens.json", json_stringify(added));

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "whisper";
	cfg["num_mel_bins"] = static_cast<int64_t>(80);
	cfg["d_model"] = static_cast<int64_t>(64);
	cfg["encoder_layers"] = static_cast<int64_t>(1);
	cfg["decoder_layers"] = static_cast<int64_t>(1);
	cfg["encoder_attention_heads"] = static_cast<int64_t>(2);
	cfg["decoder_attention_heads"] = static_cast<int64_t>(2);
	cfg["encoder_ffn_dim"] = static_cast<int64_t>(128);
	cfg["decoder_ffn_dim"] = static_cast<int64_t>(128);
	cfg["vocab_size"] = static_cast<int64_t>(6);
	cfg["max_source_positions"] = static_cast<int64_t>(1500);
	cfg["max_target_positions"] = static_cast<int64_t>(448);
	write_text_file(dir / "config.json", json_stringify(cfg));

	JsonValue prep = JsonValue::make_object();
	prep["feature_size"] = static_cast<int64_t>(80);
	prep["n_fft"] = static_cast<int64_t>(400);
	prep["hop_length"] = static_cast<int64_t>(160);
	prep["chunk_length"] = static_cast<int64_t>(30);
	prep["sampling_rate"] = static_cast<int64_t>(16000);
	write_text_file(dir / "preprocessor_config.json", json_stringify(prep));

	write_minimal_safetensors(dir / "model.safetensors");
}

struct SafetensorsEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_zero_bytes(size_t count)
{
	return std::vector<uint8_t>(count * sizeof(float), 0u);
}

std::vector<uint8_t> f32_const_bytes(size_t count, float val)
{
	std::vector<float> tmp(count, val);
	std::vector<uint8_t> out(count * sizeof(float));
	if (!tmp.empty())
		std::memcpy(out.data(), tmp.data(), out.size());
	return out;
}

void write_safetensors_entries(const fs::path &p, const std::vector<SafetensorsEntry> &entries)
{
	JsonValue header = JsonValue::make_object();
	uint64_t offset = 0u;
	for (const auto &e : entries) {
		JsonValue info = JsonValue::make_object();
		info["dtype"] = e.dtype;
		JsonValue shape = JsonValue::make_array();
		for (uint64_t d : e.shape)
			shape.push_back(JsonValue(static_cast<int64_t>(d)));
		info["shape"] = std::move(shape);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(offset)));
		offset += e.bytes.size();
		offs.push_back(JsonValue(static_cast<int64_t>(offset)));
		info["data_offsets"] = std::move(offs);
		header[e.name] = std::move(info);
	}
	std::string hdr = json_stringify(header);
	while ((hdr.size() % 8u) != 0u)
		hdr.push_back(' ');
	const uint64_t hlen = hdr.size();

	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const auto &e : entries) {
		if (!e.bytes.empty()) {
			f.write(reinterpret_cast<const char *>(e.bytes.data()),
			        static_cast<std::streamsize>(e.bytes.size()));
		}
	}
}

void write_full_whisper_fixture(const fs::path &dir)
{
	const uint32_t d_model = 16u;
	const uint32_t ffn = 32u;
	const uint32_t n_mels = 80u;
	const uint32_t vocab_sz = 6u;
	const uint32_t max_src = 1500u;
	const uint32_t max_tgt = 32u;

	JsonValue vocab = JsonValue::make_object();
	vocab["a"] = static_cast<int64_t>(0);
	vocab["b"] = static_cast<int64_t>(1);
	write_text_file(dir / "vocab.json", json_stringify(vocab));
	write_text_file(dir / "merges.txt", "#version: 0.2\na b\n");

	JsonValue added = JsonValue::make_object();
	added["<|endoftext|>"] = static_cast<int64_t>(2);
	added["<|startoftranscript|>"] = static_cast<int64_t>(3);
	added["<|transcribe|>"] = static_cast<int64_t>(4);
	added["<|notimestamps|>"] = static_cast<int64_t>(5);
	write_text_file(dir / "added_tokens.json", json_stringify(added));

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "whisper";
	cfg["num_mel_bins"] = static_cast<int64_t>(n_mels);
	cfg["d_model"] = static_cast<int64_t>(d_model);
	cfg["encoder_layers"] = static_cast<int64_t>(1);
	cfg["decoder_layers"] = static_cast<int64_t>(1);
	cfg["encoder_attention_heads"] = static_cast<int64_t>(2);
	cfg["decoder_attention_heads"] = static_cast<int64_t>(2);
	cfg["encoder_ffn_dim"] = static_cast<int64_t>(ffn);
	cfg["decoder_ffn_dim"] = static_cast<int64_t>(ffn);
	cfg["vocab_size"] = static_cast<int64_t>(vocab_sz);
	cfg["max_source_positions"] = static_cast<int64_t>(max_src);
	cfg["max_target_positions"] = static_cast<int64_t>(max_tgt);
	write_text_file(dir / "config.json", json_stringify(cfg));

	JsonValue prep = JsonValue::make_object();
	prep["feature_size"] = static_cast<int64_t>(n_mels);
	prep["n_fft"] = static_cast<int64_t>(400);
	prep["hop_length"] = static_cast<int64_t>(160);
	prep["chunk_length"] = static_cast<int64_t>(30);
	prep["sampling_rate"] = static_cast<int64_t>(16000);
	write_text_file(dir / "preprocessor_config.json", json_stringify(prep));

	std::vector<SafetensorsEntry> entries;
	auto add_lin = [&](const std::string &p, uint32_t out_d, uint32_t in_d, bool omit_bias) {
		entries.push_back({p + ".weight",
		                   "F32",
		                   {out_d, in_d},
		                   f32_const_bytes(out_d * in_d, 0.01f)});
		if (!omit_bias)
			entries.push_back({p + ".bias", "F32", {out_d}, f32_zero_bytes(out_d)});
	};
	auto add_ln = [&](const std::string &p) {
		entries.push_back(
			{p + ".weight", "F32", {d_model}, f32_const_bytes(d_model, 1.0f)});
		entries.push_back({p + ".bias", "F32", {d_model}, f32_zero_bytes(d_model)});
	};

	entries.push_back({"model.encoder.conv1.weight",
	                   "F32",
	                   {d_model, n_mels, 3u},
	                   f32_const_bytes(static_cast<size_t>(d_model) * n_mels * 3u, 0.01f)});
	entries.push_back({"model.encoder.conv1.bias", "F32", {d_model}, f32_zero_bytes(d_model)});
	entries.push_back({"model.encoder.conv2.weight",
	                   "F32",
	                   {d_model, d_model, 3u},
	                   f32_const_bytes(static_cast<size_t>(d_model) * d_model * 3u, 0.01f)});
	entries.push_back({"model.encoder.conv2.bias", "F32", {d_model}, f32_zero_bytes(d_model)});
	entries.push_back({"model.encoder.embed_positions.weight",
	                   "F32",
	                   {max_src, d_model},
	                   f32_zero_bytes(static_cast<size_t>(max_src) * d_model)});

	const std::string ep = "model.encoder.layers.0.";
	add_ln(ep + "self_attn_layer_norm");
	add_lin(ep + "self_attn.q_proj", d_model, d_model, false);
	add_lin(ep + "self_attn.k_proj", d_model, d_model, true);
	add_lin(ep + "self_attn.v_proj", d_model, d_model, false);
	add_lin(ep + "self_attn.out_proj", d_model, d_model, false);
	add_ln(ep + "final_layer_norm");
	add_lin(ep + "fc1", ffn, d_model, false);
	add_lin(ep + "fc2", d_model, ffn, false);
	add_ln("model.encoder.layer_norm");

	entries.push_back({"model.decoder.embed_tokens.weight",
	                   "F32",
	                   {vocab_sz, d_model},
	                   f32_const_bytes(static_cast<size_t>(vocab_sz) * d_model, 0.01f)});
	entries.push_back({"model.decoder.embed_positions.weight",
	                   "F32",
	                   {max_tgt, d_model},
	                   f32_zero_bytes(static_cast<size_t>(max_tgt) * d_model)});

	const std::string dp = "model.decoder.layers.0.";
	add_ln(dp + "self_attn_layer_norm");
	add_lin(dp + "self_attn.q_proj", d_model, d_model, false);
	add_lin(dp + "self_attn.k_proj", d_model, d_model, true);
	add_lin(dp + "self_attn.v_proj", d_model, d_model, false);
	add_lin(dp + "self_attn.out_proj", d_model, d_model, false);
	add_ln(dp + "encoder_attn_layer_norm");
	add_lin(dp + "encoder_attn.q_proj", d_model, d_model, false);
	add_lin(dp + "encoder_attn.k_proj", d_model, d_model, true);
	add_lin(dp + "encoder_attn.v_proj", d_model, d_model, false);
	add_lin(dp + "encoder_attn.out_proj", d_model, d_model, false);
	add_ln(dp + "final_layer_norm");
	add_lin(dp + "fc1", ffn, d_model, false);
	add_lin(dp + "fc2", d_model, ffn, false);
	add_ln("model.decoder.layer_norm");

	write_safetensors_entries(dir / "model.safetensors", entries);
}

void write_full_snac_fixture(const fs::path &dir)
{
	JsonValue cfg = JsonValue::make_object();
	cfg["sampling_rate"] = 24000;
	cfg["encoder_dim"] = 1;
	cfg["decoder_dim"] = 16;
	cfg["codebook_size"] = 8;
	cfg["codebook_dim"] = 4;
	JsonValue dr = JsonValue::make_array();
	dr.push_back(2);
	dr.push_back(2);
	dr.push_back(2);
	dr.push_back(2);
	cfg["decoder_rates"] = std::move(dr);
	JsonValue vq = JsonValue::make_array();
	vq.push_back(4);
	vq.push_back(2);
	vq.push_back(1);
	cfg["vq_strides"] = std::move(vq);
	cfg["noise"] = true;
	cfg["depthwise"] = true;
	write_text_file(dir / "config.json", json_stringify(cfg));

	std::vector<SafetensorsEntry> entries;
	auto add_wn_conv = [&](const std::string &pfx, uint32_t d0, uint32_t chan, uint32_t k,
	                       uint32_t bias_len) {
		entries.push_back({pfx + ".parametrizations.weight.original0",
		                   "F32",
		                   {d0, 1u, 1u},
		                   f32_const_bytes(d0, 1.0f)});
		entries.push_back({pfx + ".parametrizations.weight.original1",
		                   "F32",
		                   {d0, chan, k},
		                   f32_const_bytes(static_cast<size_t>(d0) * chan * k, 0.01f)});
		if (bias_len > 0u)
			entries.push_back(
				{pfx + ".bias", "F32", {bias_len}, f32_zero_bytes(bias_len)});
	};

	const uint32_t L = 16u;
	const uint32_t D = 16u;
	for (uint32_t q = 0u; q < 3u; ++q) {
		const std::string qp = "quantizer.quantizers." + std::to_string(q);
		entries.push_back(
			{qp + ".codebook.weight", "F32", {8u, 4u}, f32_const_bytes(32u, 0.01f)});
		add_wn_conv(qp + ".out_proj", L, 4u, 1u, L);
	}
	add_wn_conv("decoder.model.0", L, 1u, 7u, L);
	add_wn_conv("decoder.model.1", D, L, 1u, D);

	for (uint32_t b = 0u; b < 4u; ++b) {
		const uint32_t c_in = D >> b;
		const uint32_t c_out = c_in >> 1u;
		const std::string bp = "decoder.model." + std::to_string(2u + b) + ".block.";
		entries.push_back(
			{bp + "0.alpha", "F32", {1u, c_in, 1u}, f32_const_bytes(c_in, 1.0f)});
		add_wn_conv(bp + "1", c_in, c_out, 4u, c_out);
		add_wn_conv(bp + "2.linear", c_out, c_out, 1u, 0u);
		for (uint32_t r = 0u; r < 3u; ++r) {
			const std::string rp = bp + std::to_string(3u + r) + ".block.";
			entries.push_back({rp + "0.alpha",
			                   "F32",
			                   {1u, c_out, 1u},
			                   f32_const_bytes(c_out, 1.0f)});
			add_wn_conv(rp + "1", c_out, 1u, 7u, c_out);
			entries.push_back({rp + "2.alpha",
			                   "F32",
			                   {1u, c_out, 1u},
			                   f32_const_bytes(c_out, 1.0f)});
			add_wn_conv(rp + "3", c_out, c_out, 1u, c_out);
		}
	}
	const uint32_t c_final = D >> 4u;
	entries.push_back({"decoder.model.6.alpha",
	                   "F32",
	                   {1u, c_final, 1u},
	                   f32_const_bytes(c_final, 1.0f)});
	add_wn_conv("decoder.model.7", 1u, c_final, 7u, 1u);

	write_safetensors_entries(dir / "model.safetensors", entries);
}

void test_probe_stt_and_early_tts_override_rejection()
{
	TempDir tmp("whisper");
	CHECK(!tmp.path.empty());
	write_minimal_whisper_fixture(tmp.path);

	EngineOptions opts;
	opts.model_path = tmp.path.string();
	opts.mode = ExecMode::SingleCpu;

	ProbedModelSession probed;
	std::string err;
	CHECK_MSG(probe_model_session(opts, probed, &err) == 0, err);
	CHECK(probed.store != nullptr);
	CHECK(probed.modality == SessionModality::Whisper);
	CHECK(probed.cfg.is_stt());
	CHECK(!probed.cfg.is_tts());

	CHECK(!probed.usage_error);

	/* Invalid --tts-arch against STT checkpoint must fail immediately with -EINVAL
	 * and usage_error == true before STT branching. */
	for (TtsArchOverride ov :
	     {TtsArchOverride::Qwen3, TtsArchOverride::Kokoro, TtsArchOverride::Orpheus}) {
		EngineOptions bad_opts = opts;
		bad_opts.tts_arch = ov;
		ProbedModelSession bad_probed;
		std::string berr;
		const int rc = probe_model_session(bad_opts, bad_probed, &berr);
		CHECK(rc == -EINVAL);
		CHECK(bad_probed.usage_error);
		CHECK_MSG(berr.find("--tts-arch") != std::string::npos, berr);
	}

	/* Corrupt/non-model checkpoint open/parse -EINVAL must keep usage_error == false. */
	{
		TempDir bad_dir("corrupt");
		CHECK(!bad_dir.path.empty());
		const fs::path bad_gguf = bad_dir.path / "corrupt.gguf";
		write_text_file(bad_gguf, "NOT_A_GGUF_HEADER");
		EngineOptions corrupt_opts;
		corrupt_opts.model_path = bad_gguf.string();
		ProbedModelSession corrupt_probed;
		std::string cerr;
		const int crc = probe_model_session(corrupt_opts, corrupt_probed, &cerr);
		CHECK(crc == -EINVAL);
		CHECK(!corrupt_probed.usage_error);
		CHECK(!cerr.empty());

		const fs::path bad_st_dir = bad_dir.path / "non_model_dir";
		fs::create_directories(bad_st_dir);
		write_minimal_safetensors(bad_st_dir / "model.safetensors");
		write_text_file(bad_st_dir / "config.json", "{}");
		EngineOptions non_model_opts;
		non_model_opts.model_path = bad_st_dir.string();
		ProbedModelSession non_model_probed;
		std::string nerr;
		const int nrc = probe_model_session(non_model_opts, non_model_probed, &nerr);
		CHECK(nrc != 0);
		CHECK(!non_model_probed.usage_error);
		CHECK(!nerr.empty());
	}

	/* Missing model path fails cleanly with usage_error == false. */
	EngineOptions missing;
	missing.model_path = (tmp.path / "nonexistent_dir").string();
	ProbedModelSession missing_probed;
	std::string merr;
	CHECK(probe_model_session(missing, missing_probed, &merr) != 0);
	CHECK(!missing_probed.usage_error);
	CHECK(!merr.empty());
}

void test_resolve_single_device_modality_mode()
{
	TempDir tmp("mode");
	CHECK(!tmp.path.empty());
	write_minimal_whisper_fixture(tmp.path);

	EngineOptions opts;
	opts.model_path = tmp.path.string();

	ProbedModelSession probed;
	std::string err;
	CHECK_MSG(probe_model_session(opts, probed, &err) == 0, err);

	/* Explicit single-device modes succeed with usage_error == false. */
	for (ExecMode m : {ExecMode::SingleCpu, ExecMode::SingleMetal, ExecMode::SingleHip}) {
		EngineOptions eo = opts;
		eo.auto_mode = false;
		eo.mode = m;
		ExecMode out_mode = ExecMode::LayerSplit;
		std::string merr;
		bool usage_err = true;
		CHECK_MSG(resolve_single_device_modality_mode(eo, *probed.store, probed.cfg, 0u,
		                                              out_mode, &merr, nullptr,
		                                              &usage_err) == 0,
		          merr);
		CHECK(out_mode == m);
		CHECK(!usage_err);
	}

	/* Dual-GPU and unsupported modes are rejected cleanly with -EINVAL and usage_error == true. */
	for (ExecMode bad : {ExecMode::LayerSplit, ExecMode::ExpertSplit, ExecMode::Speculative,
	                     ExecMode::PrefillDecode}) {
		EngineOptions eo = opts;
		eo.auto_mode = false;
		eo.mode = bad;
		ExecMode out_mode = ExecMode::SingleCpu;
		std::string merr;
		bool usage_err = false;
		const int rc = resolve_single_device_modality_mode(
			eo, *probed.store, probed.cfg, 0u, out_mode, &merr, nullptr, &usage_err);
		CHECK(rc == -EINVAL);
		CHECK(usage_err);
		CHECK(!merr.empty());
	}

	/* Auto mode resolves to a valid single-device mode; budget failure keeps usage_error == false. */
	{
		EngineOptions eo = opts;
		eo.auto_mode = true;
		eo.auto_policy = AutoPolicy::MetalOnly;
		ExecMode out_mode = ExecMode::LayerSplit;
		std::string merr;
		bool usage_err = true;
		CHECK_MSG(resolve_single_device_modality_mode(eo, *probed.store, probed.cfg, 4096u,
		                                              out_mode, &merr, nullptr,
		                                              &usage_err) == 0,
		          merr);
		CHECK(out_mode == ExecMode::SingleMetal || out_mode == ExecMode::SingleCpu ||
		      out_mode == ExecMode::SingleHip);
		CHECK(!usage_err);

		EngineOptions tiny_budget = eo;
		tiny_budget.metal_vram_budget_gb = 1e-6f;
		bool fit_usage_err = true;
		std::string ferr;
		const int frc = resolve_single_device_modality_mode(tiny_budget, *probed.store,
		                                                    probed.cfg, 0u, out_mode, &ferr,
		                                                    nullptr, &fit_usage_err);
		CHECK(frc == -ENOMEM);
		CHECK(!fit_usage_err);
		CHECK(!ferr.empty());
	}
}

void test_evaluate_model_fit_plan_llm()
{
	TempDir tmp("fit");
	CHECK(!tmp.path.empty());
	const fs::path gguf_path = tmp.path / "mini.gguf";
	{
		test_synth::MiniGgufWriter w;
		w.add_str("general.architecture", "llama");
		w.add_str("general.name", "mini-llama");
		w.add_u32("llama.context_length", 2048u);
		w.add_u32("llama.embedding_length", 64u);
		w.add_u32("llama.block_count", 2u);
		w.add_u32("llama.feed_forward_length", 128u);
		w.add_u32("llama.attention.head_count", 4u);
		w.add_u32("llama.attention.head_count_kv", 2u);
		w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_f32("llama.rope.freq_base", 10000.0f);
		w.add_str("tokenizer.ggml.model", "gpt2");
		w.add_str_arr("tokenizer.ggml.tokens", {"<unk>", "<s>", "</s>", "hi"});
		w.add_u32("tokenizer.ggml.bos_token_id", 1u);
		w.add_u32("tokenizer.ggml.eos_token_id", 2u);
		w.add_f32_tensor("token_embd.weight", {64u, 4u}, std::vector<float>(256u, 0.01f));
		w.add_f32_tensor("output_norm.weight", {64u}, std::vector<float>(64u, 1.0f));
		w.add_f32_tensor("output.weight", {64u, 4u}, std::vector<float>(256u, 0.01f));
		CHECK(w.write(gguf_path.string()));
	}

	EngineOptions opts;
	opts.model_path = gguf_path.string();
	opts.auto_mode = true;
	opts.auto_policy = AutoPolicy::MetalOnly;

	ProbedModelSession probed;
	std::string err;
	CHECK_MSG(probe_model_session(opts, probed, &err) == 0, err);
	CHECK(probed.modality == SessionModality::Llm);

	HardwareProfile hw{};
	ModelFootprint fp{};
	FitPlan plan{};
	CHECK_MSG(evaluate_model_fit_plan(opts, probed, hw, fp, plan, &err) == 0, err);
	CHECK(plan.fits);
	CHECK(plan.chosen_mode == ExecMode::SingleMetal);
	CHECK(fp.total_weight_bytes > 0u);

	/* Null store fails cleanly. */
	ProbedModelSession empty_probed;
	std::string eerr;
	CHECK(evaluate_model_fit_plan(opts, empty_probed, hw, fp, plan, &eerr) == -EINVAL);
}

void test_session_backend_factories()
{
	std::string err;
	{
		std::unique_ptr<WhisperBackend> wb;
		CHECK_MSG(create_whisper_session_backend(ExecMode::SingleCpu, wb, &err) == 0, err);
		CHECK(wb != nullptr);
		std::unique_ptr<WhisperBackend> bad;
		err.clear();
		CHECK(create_whisper_session_backend(ExecMode::LayerSplit, bad, &err) == -EINVAL);
		CHECK(bad == nullptr && !err.empty());
	}
	{
		std::unique_ptr<ParakeetBackend> pb;
		CHECK_MSG(create_parakeet_session_backend(ExecMode::SingleCpu, pb, &err) == 0, err);
		CHECK(pb != nullptr);
		std::unique_ptr<ParakeetBackend> bad;
		err.clear();
		CHECK(create_parakeet_session_backend(ExecMode::LayerSplit, bad, &err) == -EINVAL);
		CHECK(bad == nullptr && !err.empty());
	}
	{
		std::unique_ptr<KokoroBackend> kb;
		CHECK_MSG(create_kokoro_session_backend(ExecMode::SingleCpu, kb, &err) == 0, err);
		CHECK(kb != nullptr);
		std::unique_ptr<KokoroBackend> bad;
		err.clear();
		CHECK(create_kokoro_session_backend(ExecMode::ExpertSplit, bad, &err) == -EINVAL);
		CHECK(bad == nullptr && !err.empty());
	}
	{
		std::unique_ptr<TtsBackend> tb;
		CHECK_MSG(create_qwen3_tts_session_backend(ExecMode::SingleCpu, tb, &err) == 0,
		          err);
		CHECK(tb != nullptr);
		std::unique_ptr<TtsBackend> bad;
		err.clear();
		CHECK(create_qwen3_tts_session_backend(ExecMode::LayerSplit, bad, &err) == -EINVAL);
		CHECK(bad == nullptr && !err.empty());
	}
	{
		std::unique_ptr<SnacDecoderBackend> sb;
		CHECK_MSG(create_snac_session_backend(ExecMode::SingleCpu, sb, &err) == 0, err);
		CHECK(sb != nullptr);
		std::unique_ptr<SnacDecoderBackend> bad;
		err.clear();
		CHECK(create_snac_session_backend(ExecMode::LayerSplit, bad, &err) == -EINVAL);
		CHECK(bad == nullptr && !err.empty());
	}
}

void test_speech_factory_propagates_hip_lib_and_hsaco()
{
	::unsetenv("CINDER_HIP_LIB");
	::unsetenv("CINDER_HSACO");

	TempDir tmp("hip_sentinel");
	CHECK(!tmp.path.empty());
	const fs::path whisper_dir = tmp.path / "whisper";
	const fs::path snac_dir = tmp.path / "snac";
	fs::create_directories(whisper_dir);
	fs::create_directories(snac_dir);
	write_full_whisper_fixture(whisper_dir);
	write_full_snac_fixture(snac_dir);

	SessionRuntimeHandles rt{};
	rt.hip_lib_path = "/nonexistent/cinder_bootstrap_sentinel_hip.dylib";
	rt.hsaco_path = "/nonexistent/cinder_bootstrap_sentinel.hsaco";

	std::unique_ptr<WhisperBackend> w;
	std::string err;
	CHECK_MSG(create_whisper_session_backend(ExecMode::SingleHip, w, &err, &rt) == 0 &&
	                  w != nullptr,
	          err);

	std::unique_ptr<SnacDecoderBackend> snac;
	CHECK_MSG(create_snac_session_backend(ExecMode::SingleHip, snac, &err, &rt) == 0 &&
	                  snac != nullptr,
	          err);

	std::string init_err;
	int rc = snac->init(snac_dir.string(), &init_err);
	CHECK_MSG(rc != 0 &&
	                  init_err.find("cinder_bootstrap_sentinel_hip.dylib") != std::string::npos,
	          init_err);

	std::unique_ptr<ModelStore> store;
	CHECK_MSG(open_model_store(whisper_dir.string(), store, &err, ModelStoreOpenMode::Full) ==
	                          0 &&
	                  store != nullptr,
	          err);
	ModelConfig cfg{};
	CHECK_MSG(store->parse_model_config(cfg, &err) == 0, err);
	init_err.clear();
	rc = w->init(*store, cfg.whisper, &init_err);
	CHECK_MSG(rc != 0 &&
	                  init_err.find("cinder_bootstrap_sentinel_hip.dylib") != std::string::npos,
	          init_err);
}

void test_bootstrap_speech_session_full_store_and_mode_rejection()
{
	TempDir tmp("full_speech");
	CHECK(!tmp.path.empty());
	write_full_whisper_fixture(tmp.path);

	EngineOptions base_opts;
	base_opts.model_path = tmp.path.string();
	base_opts.auto_mode = false;
	base_opts.mode = ExecMode::SingleCpu;

	ProbedModelSession probed;
	std::string err;
	CHECK_MSG(probe_model_session(base_opts, probed, &err) == 0, err);
	CHECK(probed.modality == SessionModality::Whisper);
	CHECK(probed.store != nullptr);

	/* Verify probe_model_session preserves Metadata mode (-EPERM on materialization). */
	const TensorView *tv = probed.store->find_tensor("whisper.encoder.conv1.weight");
	CHECK(tv != nullptr);
	if (tv) {
		std::vector<std::vector<uint8_t>> pscratch;
		WeightBundle bundle{};
		std::string perr;
		CHECK(probed.store->materialize_bundle(*tv, pscratch, bundle, &perr) == -EPERM);
	}

	SessionRuntimeHandles rt{};

	/* Dual-GPU modes must be rejected cleanly with -EINVAL and usage_error == true. */
	for (ExecMode bad : {ExecMode::LayerSplit, ExecMode::ExpertSplit, ExecMode::Speculative,
	                     ExecMode::PrefillDecode}) {
		EngineOptions bad_opts = base_opts;
		bad_opts.mode = bad;
		BootstrappedSpeechSession bad_sess;
		std::string berr;
		const int brc = bootstrap_speech_session(bad_opts, probed, rt, bad_sess, &berr);
		CHECK(brc == -EINVAL);
		CHECK(bad_sess.usage_error);
		CHECK(bad_sess.stt == nullptr && bad_sess.tts == nullptr);
		CHECK(!berr.empty());
	}

	/* Single-CPU opens Full ModelStore (no -EPERM) and returns ready SttEngine. */
	BootstrappedSpeechSession sess;
	CHECK_MSG(bootstrap_speech_session(base_opts, probed, rt, sess, &err) == 0, err);
	CHECK(!sess.usage_error);
	CHECK(sess.modality == SessionModality::Whisper);
	CHECK(sess.resolved_mode == ExecMode::SingleCpu);
	CHECK(sess.stt != nullptr);
	CHECK(sess.tts == nullptr);
	CHECK(std::string(sess.stt->arch_name()) == "whisper");
	CHECK(std::string(sess.stt->backend_name()) == "cpu");
	CHECK(sess.cfg.whisper.d_model == 16u);

	/* Single-HIP propagates SessionRuntimeHandles.hip_lib_path end-to-end through
	 * bootstrap_speech_session() without env vars. */
	{
		::unsetenv("CINDER_HIP_LIB");
		::unsetenv("CINDER_HSACO");
		EngineOptions hip_opts = base_opts;
		hip_opts.mode = ExecMode::SingleHip;
		SessionRuntimeHandles hip_rt{};
		hip_rt.hip_lib_path = "/nonexistent/cinder_bootstrap_sentinel_hip.dylib";
		hip_rt.hsaco_path = "/nonexistent/cinder_bootstrap_sentinel.hsaco";
		BootstrappedSpeechSession hip_sess;
		std::string herr;
		const int hrc = bootstrap_speech_session(hip_opts, probed, hip_rt, hip_sess, &herr);
		CHECK_MSG(hrc != 0 && herr.find("cinder_bootstrap_sentinel_hip.dylib") !=
		                              std::string::npos,
		          herr);
		CHECK(!hip_sess.usage_error);
		CHECK(hip_sess.stt == nullptr && hip_sess.tts == nullptr);
	}

	/* Orpheus helpers reject non-Orpheus probed sessions cleanly with -EINVAL. */
	{
		std::string snac_path;
		std::string oerr;
		CHECK(resolve_orpheus_snac_path(base_opts, probed, snac_path, &oerr) == -EINVAL);
		CHECK(snac_path.empty() && !oerr.empty());

		DualGpuEngine dummy_llm;
		BootstrappedSpeechSession osess;
		oerr.clear();
		CHECK(bootstrap_orpheus_tts_session(base_opts, probed, dummy_llm, rt, osess,
		                                    &oerr) == -EINVAL);
		CHECK(!oerr.empty());
		CHECK(osess.tts == nullptr);
	}
}

} /* namespace */

int main()
{
	test_probe_stt_and_early_tts_override_rejection();
	test_resolve_single_device_modality_mode();
	test_evaluate_model_fit_plan_llm();
	test_session_backend_factories();
	test_speech_factory_propagates_hip_lib_and_hsaco();
	test_bootstrap_speech_session_full_store_and_mode_rejection();
	if (g_fails != 0) {
		std::fprintf(stderr, "[FAIL] test_model_session_bootstrap: %d failure(s)\n",
		             g_fails);
		return 1;
	}
	std::printf("[PASS] test_model_session_bootstrap\n");
	return 0;
}
