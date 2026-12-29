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
#include "metal_runtime.h"
#include "mini_gguf.h"
#include "mock_hip.h"
#include "scheduler.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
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

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define REQUIRE_MSG(cond, msg)                                                                     \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s -- %s\n", __FILE__, __LINE__, #cond,  \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempFile {
	std::string path;
	explicit TempFile(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_bootstrap_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		const int fd = mkstemp(buf.data());
		if (fd >= 0) {
			::close(fd);
			path = buf.data();
		}
	}
	~TempFile()
	{
		if (!path.empty())
			std::remove(path.c_str());
	}
	bool write_bytes(const void *data, size_t n) const
	{
		if (path.empty())
			return false;
		const int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
		if (fd < 0)
			return false;
		size_t off = 0u;
		while (off < n) {
			const ssize_t w =
				::write(fd, static_cast<const uint8_t *>(data) + off, n - off);
			if (w <= 0) {
				::close(fd);
				return false;
			}
			off += static_cast<size_t>(w);
		}
		::close(fd);
		return true;
	}
};

bool write_elf_hsaco(const TempFile &tf)
{
	std::vector<uint8_t> elf(128u, 0u);
	elf[0] = 0x7Fu;
	elf[1] = 'E';
	elf[2] = 'L';
	elf[3] = 'F';
	return tf.write_bytes(elf.data(), elf.size());
}

class SyntheticTensorStore final : public ModelStore
{
public:
	ModelConfig model_cfg{};

	void add_f32(const std::string &name, const std::vector<uint64_t> &dims,
	             const std::vector<float> &vals)
	{
		Entry e;
		e.bytes.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
		e.tv.name = name;
		e.tv.type = GgmlType::F32;
		e.tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0u; i < dims.size() && i < 4u; ++i)
			e.tv.dims[i] = dims[i];
		e.tv.nbytes = e.bytes.size();
		entries_[name] = std::move(e);
		entries_[name].tv.data = entries_[name].bytes.data();
	}

	bool is_open() const override
	{
		return true;
	}
	size_t file_size() const override
	{
		return 1024u;
	}
	size_t shard_count() const override
	{
		return 1u;
	}
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = entries_.find(name);
		return (it != entries_.end()) ? &it->second.tv : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		for (const auto &kv : entries_)
			fn(kv.first, kv.second.tv);
	}
	int parse_model_config(ModelConfig &out, std::string * /*err*/) const override
	{
		out = model_cfg;
		return 0;
	}
	int resolve_tokenizer_source(TokenizerSource & /*tok*/, std::string * /*err*/) const override
	{
		return -ENOTSUP;
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> & /*scratch*/,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string * /*err*/) const override
	{
		*out_ptr = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	struct Entry {
		std::vector<uint8_t> bytes;
		TensorView tv{};
	};
	std::unordered_map<std::string, Entry> entries_;
};

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.04f)
{
	std::vector<float> v(n);
	uint32_t x = seed * 2654435761u + 17u;
	for (size_t i = 0u; i < n; ++i) {
		x = x * 1664525u + 1013904223u;
		const float u = static_cast<float>((x >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
		v[i] = u * scale;
	}
	return v;
}

std::vector<float> det_pos_vec(size_t n, uint32_t seed, float lo = 0.7f, float hi = 1.3f)
{
	std::vector<float> v(n);
	uint32_t x = seed * 2246822519u + 31u;
	for (size_t i = 0u; i < n; ++i) {
		x = x * 1664525u + 1013904223u;
		const float u = static_cast<float>(x & 0xFFFFu) / 65535.0f;
		v[i] = lo + (hi - lo) * u;
	}
	return v;
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(float));
	if (!v.empty())
		std::memcpy(out.data(), v.data(), out.size());
	return out;
}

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

void build_synthetic_parakeet(ParakeetConfig &cfg, SyntheticTensorStore &store)
{
	cfg = ParakeetConfig{};
	cfg.mel.features = 16u;
	cfg.feat_in = 16u;
	cfg.n_layers = 1u;
	cfg.d_model = 16u;
	cfg.n_heads = 2u;
	cfg.ff_expansion_factor = 2u;
	cfg.subsampling_factor = 8u;
	cfg.subsampling_conv_channels = 8u;
	cfg.conv_kernel_size = 3u;
	cfg.pos_emb_max_len = 32u;
	cfg.batch_norm_eps = 1e-5f;
	cfg.layer_norm_eps = 1e-5f;
	cfg.use_bias = true;
	cfg.xscaling = true;
	cfg.vocab_size = 16u;
	cfg.num_classes = 16u;
	cfg.blank_id = 16;
	cfg.blank_as_pad = true;
	cfg.pred_hidden = 16u;
	cfg.pred_rnn_layers = 1u;
	cfg.joint_hidden = 16u;
	cfg.joint_encoder_hidden = 16u;
	cfg.joint_pred_hidden = 16u;
	cfg.durations = {0u, 1u};
	cfg.num_extra_outputs = 2u;

	store.model_cfg.arch = ArchKind::Parakeet;
	store.model_cfg.parakeet = cfg;

	uint32_t seed = 200u;
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d) {
		store.add_f32(prefix + ".weight", {in_d, out_d},
		              det_vec(static_cast<size_t>(out_d) * in_d, seed++));
		store.add_f32(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};
	auto add_ln = [&](const std::string &prefix) {
		store.add_f32(prefix + ".weight", {cfg.d_model}, det_pos_vec(cfg.d_model, seed++));
		store.add_f32(prefix + ".bias", {cfg.d_model}, det_vec(cfg.d_model, seed++, 0.01f));
	};
	auto add_conv2d = [&](const std::string &prefix, uint32_t out_ch, uint32_t in_ch,
	                      uint32_t kh, uint32_t kw) {
		store.add_f32(prefix + ".weight", {kw, kh, in_ch, out_ch},
		              det_vec(static_cast<size_t>(out_ch) * in_ch * kh * kw, seed++));
		store.add_f32(prefix + ".bias", {out_ch}, det_vec(out_ch, seed++, 0.01f));
	};

	add_conv2d("encoder.pre_encode.conv.0", cfg.subsampling_conv_channels, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.2", cfg.subsampling_conv_channels, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.3", cfg.subsampling_conv_channels,
	           cfg.subsampling_conv_channels, 1u, 1u);
	add_conv2d("encoder.pre_encode.conv.5", cfg.subsampling_conv_channels, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.6", cfg.subsampling_conv_channels,
	           cfg.subsampling_conv_channels, 1u, 1u);
	add_lin("encoder.pre_encode.out", cfg.d_model, cfg.pre_encode_out_in_dim());

	const std::string p = "encoder.layers.0.";
	const uint32_t d_ff = cfg.d_ff();
	add_ln(p + "norm_feed_forward1");
	add_lin(p + "feed_forward1.linear1", d_ff, cfg.d_model);
	add_lin(p + "feed_forward1.linear2", cfg.d_model, d_ff);
	add_ln(p + "norm_self_att");
	add_lin(p + "self_attn.linear_q", cfg.d_model, cfg.d_model);
	add_lin(p + "self_attn.linear_k", cfg.d_model, cfg.d_model);
	add_lin(p + "self_attn.linear_v", cfg.d_model, cfg.d_model);
	add_lin(p + "self_attn.linear_pos", cfg.d_model, cfg.d_model);
	add_lin(p + "self_attn.linear_out", cfg.d_model, cfg.d_model);
	store.add_f32(p + "self_attn.pos_bias_u", {cfg.head_dim(), cfg.n_heads},
	              det_vec(cfg.d_model, seed++));
	store.add_f32(p + "self_attn.pos_bias_v", {cfg.head_dim(), cfg.n_heads},
	              det_vec(cfg.d_model, seed++));
	add_ln(p + "norm_conv");
	store.add_f32(p + "conv.pointwise_conv1.weight", {1u, cfg.d_model, 2u * cfg.d_model},
	              det_vec(static_cast<size_t>(2u * cfg.d_model) * cfg.d_model, seed++));
	store.add_f32(p + "conv.pointwise_conv1.bias", {2u * cfg.d_model},
	              det_vec(2u * cfg.d_model, seed++, 0.01f));
	store.add_f32(p + "conv.depthwise_conv.weight", {cfg.conv_kernel_size, 1u, cfg.d_model},
	              det_vec(static_cast<size_t>(cfg.d_model) * cfg.conv_kernel_size, seed++));
	store.add_f32(p + "conv.depthwise_conv.bias", {cfg.d_model},
	              det_vec(cfg.d_model, seed++, 0.01f));
	store.add_f32(p + "conv.batch_norm.weight", {cfg.d_model},
	              det_pos_vec(cfg.d_model, seed++));
	store.add_f32(p + "conv.batch_norm.bias", {cfg.d_model},
	              det_vec(cfg.d_model, seed++, 0.01f));
	store.add_f32(p + "conv.batch_norm.running_mean", {cfg.d_model},
	              det_vec(cfg.d_model, seed++, 0.01f));
	store.add_f32(p + "conv.batch_norm.running_var", {cfg.d_model},
	              det_pos_vec(cfg.d_model, seed++));
	store.add_f32(p + "conv.pointwise_conv2.weight", {1u, cfg.d_model, cfg.d_model},
	              det_vec(static_cast<size_t>(cfg.d_model) * cfg.d_model, seed++));
	store.add_f32(p + "conv.pointwise_conv2.bias", {cfg.d_model},
	              det_vec(cfg.d_model, seed++, 0.01f));
	add_ln(p + "norm_feed_forward2");
	add_lin(p + "feed_forward2.linear1", d_ff, cfg.d_model);
	add_lin(p + "feed_forward2.linear2", cfg.d_model, d_ff);
	add_ln(p + "norm_out");

	store.add_f32("decoder.prediction.embed.weight", {cfg.pred_hidden, cfg.vocab_size + 1u},
	              det_vec(static_cast<size_t>(cfg.vocab_size + 1u) * cfg.pred_hidden, seed++));
	const std::string lp = "decoder.prediction.dec_rnn.lstm.0.";
	store.add_f32(lp + "Wx", {cfg.pred_hidden, 4u * cfg.pred_hidden},
	              det_vec(static_cast<size_t>(4u * cfg.pred_hidden) * cfg.pred_hidden, seed++));
	store.add_f32(lp + "Wh", {cfg.pred_hidden, 4u * cfg.pred_hidden},
	              det_vec(static_cast<size_t>(4u * cfg.pred_hidden) * cfg.pred_hidden, seed++));
	store.add_f32(lp + "bias", {4u * cfg.pred_hidden},
	              det_vec(4u * cfg.pred_hidden, seed++, 0.01f));

	add_lin("joint.enc", cfg.joint_hidden, cfg.d_model);
	add_lin("joint.pred", cfg.joint_hidden, cfg.pred_hidden);
	add_lin("joint.joint_net.2", cfg.joint_out_dim(), cfg.joint_hidden);
}

void build_synthetic_qwen3_tts(const fs::path &dir, Qwen3TtsConfig &cfg,
                               SyntheticTensorStore &store)
{
	cfg = Qwen3TtsConfig{};
	cfg.mode = Qwen3TtsMode::CustomVoice;
	cfg.model_size = "0b6";
	cfg.hidden_size = 16u;
	cfg.text_hidden_size = 16u;
	cfg.intermediate_size = 32u;
	cfg.num_hidden_layers = 1u;
	cfg.num_attention_heads = 2u;
	cfg.num_key_value_heads = 1u;
	cfg.head_dim = 8u;
	cfg.vocab_size = 1040u;
	cfg.text_vocab_size = 64u;
	cfg.max_position_embeddings = 32u;
	cfg.mrope_section = {2u, 1u, 1u};
	cfg.mrope_interleaved = true;
	cfg.codec_pad_id = 40;
	cfg.codec_bos_id = 41;
	cfg.codec_eos_token_id = 42;
	cfg.tts_bos_token_id = 10;
	cfg.tts_eos_token_id = 11;
	cfg.tts_pad_token_id = 12;

	cfg.cp_hidden_size = 16u;
	cfg.cp_intermediate_size = 32u;
	cfg.cp_num_hidden_layers = 1u;
	cfg.cp_num_attention_heads = 2u;
	cfg.cp_num_key_value_heads = 1u;
	cfg.cp_head_dim = 8u;
	cfg.cp_vocab_size = 16u;
	cfg.num_code_groups = 4u;

	cfg.output_sample_rate = 24000u;
	cfg.decode_upsample_rate = 4u;
	cfg.dec_codebook_dim = 8u;
	cfg.dec_codebook_size = 16u;
	cfg.dec_latent_dim = 8u;
	cfg.dec_decoder_dim = 16u;
	cfg.dec_hidden_size = 8u;
	cfg.dec_intermediate_size = 16u;
	cfg.dec_num_hidden_layers = 1u;
	cfg.dec_num_attention_heads = 2u;
	cfg.dec_num_key_value_heads = 2u;
	cfg.dec_head_dim = 4u;
	cfg.dec_sliding_window = 4u;
	cfg.dec_upsampling_ratios = {2u};
	cfg.dec_upsample_rates = {2u};
	cfg.speech_tokenizer_dir = (dir / "speech_tokenizer").string();

	store.model_cfg.arch = ArchKind::Qwen3Tts;
	store.model_cfg.tts = cfg;

	uint32_t seed = 300u;
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d, bool bias) {
		store.add_f32(prefix + ".weight", {in_d, out_d},
		              det_vec(static_cast<size_t>(out_d) * in_d, seed++));
		if (bias)
			store.add_f32(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};
	store.add_f32(
		"talker.model.text_embedding.weight", {cfg.text_hidden_size, cfg.text_vocab_size},
		det_vec(static_cast<size_t>(cfg.text_vocab_size) * cfg.text_hidden_size, seed++));
	add_lin("talker.text_projection.linear_fc1", cfg.text_hidden_size, cfg.text_hidden_size,
	        true);
	add_lin("talker.text_projection.linear_fc2", cfg.hidden_size, cfg.text_hidden_size, true);
	store.add_f32("talker.model.codec_embedding.weight", {cfg.hidden_size, cfg.vocab_size},
	              det_vec(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size, seed++));
	for (uint32_t g = 0u; g < cfg.num_code_groups - 1u; ++g) {
		store.add_f32(
			"talker.code_predictor.model.codec_embedding." + std::to_string(g) +
				".weight",
			{cfg.hidden_size, cfg.cp_vocab_size},
			det_vec(static_cast<size_t>(cfg.cp_vocab_size) * cfg.hidden_size, seed++));
	}

	const std::string tp = "talker.model.layers.0.";
	store.add_f32(tp + "input_layernorm.weight", {cfg.hidden_size},
	              det_pos_vec(cfg.hidden_size, seed++));
	store.add_f32(tp + "post_attention_layernorm.weight", {cfg.hidden_size},
	              det_pos_vec(cfg.hidden_size, seed++));
	store.add_f32(tp + "self_attn.q_norm.weight", {cfg.head_dim},
	              det_pos_vec(cfg.head_dim, seed++));
	store.add_f32(tp + "self_attn.k_norm.weight", {cfg.head_dim},
	              det_pos_vec(cfg.head_dim, seed++));
	const uint32_t tq = cfg.num_attention_heads * cfg.head_dim;
	const uint32_t tk = cfg.num_key_value_heads * cfg.head_dim;
	add_lin(tp + "self_attn.q_proj", tq, cfg.hidden_size, false);
	add_lin(tp + "self_attn.k_proj", tk, cfg.hidden_size, false);
	add_lin(tp + "self_attn.v_proj", tk, cfg.hidden_size, false);
	add_lin(tp + "self_attn.o_proj", cfg.hidden_size, tq, false);
	add_lin(tp + "mlp.gate_proj", cfg.intermediate_size, cfg.hidden_size, false);
	add_lin(tp + "mlp.up_proj", cfg.intermediate_size, cfg.hidden_size, false);
	add_lin(tp + "mlp.down_proj", cfg.hidden_size, cfg.intermediate_size, false);
	store.add_f32("talker.model.norm.weight", {cfg.hidden_size},
	              det_pos_vec(cfg.hidden_size, seed++));
	add_lin("talker.codec_head", cfg.vocab_size, cfg.hidden_size, false);

	const std::string cpp = "talker.code_predictor.model.layers.0.";
	store.add_f32(cpp + "input_layernorm.weight", {cfg.cp_hidden_size},
	              det_pos_vec(cfg.cp_hidden_size, seed++));
	store.add_f32(cpp + "post_attention_layernorm.weight", {cfg.cp_hidden_size},
	              det_pos_vec(cfg.cp_hidden_size, seed++));
	store.add_f32(cpp + "self_attn.q_norm.weight", {cfg.cp_head_dim},
	              det_pos_vec(cfg.cp_head_dim, seed++));
	store.add_f32(cpp + "self_attn.k_norm.weight", {cfg.cp_head_dim},
	              det_pos_vec(cfg.cp_head_dim, seed++));
	const uint32_t cpq = cfg.cp_num_attention_heads * cfg.cp_head_dim;
	const uint32_t cpk = cfg.cp_num_key_value_heads * cfg.cp_head_dim;
	add_lin(cpp + "self_attn.q_proj", cpq, cfg.cp_hidden_size, false);
	add_lin(cpp + "self_attn.k_proj", cpk, cfg.cp_hidden_size, false);
	add_lin(cpp + "self_attn.v_proj", cpk, cfg.cp_hidden_size, false);
	add_lin(cpp + "self_attn.o_proj", cfg.cp_hidden_size, cpq, false);
	add_lin(cpp + "mlp.gate_proj", cfg.cp_intermediate_size, cfg.cp_hidden_size, false);
	add_lin(cpp + "mlp.up_proj", cfg.cp_intermediate_size, cfg.cp_hidden_size, false);
	add_lin(cpp + "mlp.down_proj", cfg.cp_hidden_size, cfg.cp_intermediate_size, false);
	store.add_f32("talker.code_predictor.model.norm.weight", {cfg.cp_hidden_size},
	              det_pos_vec(cfg.cp_hidden_size, seed++));
	for (uint32_t g = 0u; g < cfg.num_code_groups - 1u; ++g) {
		add_lin("talker.code_predictor.lm_head." + std::to_string(g), cfg.cp_vocab_size,
		        cfg.cp_hidden_size, false);
	}

	std::vector<SafetensorsEntry> dec;
	auto add_dec = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                   const std::vector<float> &vals) {
		dec.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
	};
	auto add_dec_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                       bool bias) {
		add_dec(prefix + ".weight", {out_d, in_d},
		        det_vec(static_cast<size_t>(out_d) * in_d, seed++));
		if (bias)
			add_dec(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};
	auto add_dec_conv1d = [&](const std::string &prefix, uint32_t oc, uint32_t icg,
	                          uint32_t k) {
		add_dec(prefix + ".weight", {oc, icg, k},
		        det_vec(static_cast<size_t>(oc) * icg * k, seed++));
		add_dec(prefix + ".bias", {oc}, det_vec(oc, seed++, 0.01f));
	};
	auto add_dec_conv_t = [&](const std::string &prefix, uint32_t ic, uint32_t oc, uint32_t k) {
		add_dec(prefix + ".weight", {ic, oc, k},
		        det_vec(static_cast<size_t>(ic) * oc * k, seed++));
		add_dec(prefix + ".bias", {oc}, det_vec(oc, seed++, 0.01f));
	};
	auto add_dec_snake = [&](const std::string &prefix, uint32_t c) {
		add_dec(prefix + ".alpha", {c}, det_vec(c, seed++, 0.2f));
		add_dec(prefix + ".beta", {c}, det_vec(c, seed++, 0.2f));
	};

	const uint32_t vq_dim = cfg.dec_codebook_dim / 2u;
	add_dec("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
	        {cfg.dec_codebook_size, vq_dim},
	        det_vec(static_cast<size_t>(cfg.dec_codebook_size) * vq_dim, seed++));
	add_dec("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage",
	        {cfg.dec_codebook_size}, det_pos_vec(cfg.dec_codebook_size, seed++, 1.0f, 3.0f));
	add_dec("decoder.quantizer.rvq_first.output_proj.weight",
	        {cfg.dec_codebook_dim, vq_dim, 1u},
	        det_vec(static_cast<size_t>(cfg.dec_codebook_dim) * vq_dim, seed++));
	for (uint32_t g = 0u; g < cfg.num_code_groups - 1u; ++g) {
		const std::string qp =
			"decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.";
		add_dec(qp + "embedding_sum", {cfg.dec_codebook_size, vq_dim},
		        det_vec(static_cast<size_t>(cfg.dec_codebook_size) * vq_dim, seed++));
		add_dec(qp + "cluster_usage", {cfg.dec_codebook_size},
		        det_pos_vec(cfg.dec_codebook_size, seed++, 1.0f, 3.0f));
	}
	add_dec("decoder.quantizer.rvq_rest.output_proj.weight", {cfg.dec_codebook_dim, vq_dim, 1u},
	        det_vec(static_cast<size_t>(cfg.dec_codebook_dim) * vq_dim, seed++));

	add_dec_conv1d("decoder.pre_conv.conv", cfg.dec_latent_dim, cfg.dec_codebook_dim, 3u);
	add_dec_lin("decoder.pre_transformer.input_proj", cfg.dec_hidden_size, cfg.dec_latent_dim,
	            true);
	add_dec_lin("decoder.pre_transformer.output_proj", cfg.dec_latent_dim, cfg.dec_hidden_size,
	            true);
	add_dec("decoder.pre_transformer.norm.weight", {cfg.dec_hidden_size},
	        det_pos_vec(cfg.dec_hidden_size, seed++));

	const std::string pt = "decoder.pre_transformer.layers.0.";
	const uint32_t ptq = cfg.dec_num_attention_heads * cfg.dec_head_dim;
	const uint32_t ptk = cfg.dec_num_key_value_heads * cfg.dec_head_dim;
	add_dec(pt + "input_layernorm.weight", {cfg.dec_hidden_size},
	        det_pos_vec(cfg.dec_hidden_size, seed++));
	add_dec(pt + "post_attention_layernorm.weight", {cfg.dec_hidden_size},
	        det_pos_vec(cfg.dec_hidden_size, seed++));
	add_dec_lin(pt + "self_attn.q_proj", ptq, cfg.dec_hidden_size, false);
	add_dec_lin(pt + "self_attn.k_proj", ptk, cfg.dec_hidden_size, false);
	add_dec_lin(pt + "self_attn.v_proj", ptk, cfg.dec_hidden_size, false);
	add_dec_lin(pt + "self_attn.o_proj", cfg.dec_hidden_size, ptq, false);
	add_dec_lin(pt + "mlp.gate_proj", cfg.dec_intermediate_size, cfg.dec_hidden_size, false);
	add_dec_lin(pt + "mlp.up_proj", cfg.dec_intermediate_size, cfg.dec_hidden_size, false);
	add_dec_lin(pt + "mlp.down_proj", cfg.dec_hidden_size, cfg.dec_intermediate_size, false);
	add_dec(pt + "self_attn_layer_scale.scale", {cfg.dec_hidden_size},
	        det_pos_vec(cfg.dec_hidden_size, seed++));
	add_dec(pt + "mlp_layer_scale.scale", {cfg.dec_hidden_size},
	        det_pos_vec(cfg.dec_hidden_size, seed++));

	const uint32_t lat = cfg.dec_latent_dim;
	add_dec_conv_t("decoder.upsample.0.0.conv", lat, lat, 2u);
	add_dec_conv1d("decoder.upsample.0.1.dwconv.conv", lat, 1u, 7u);
	add_dec("decoder.upsample.0.1.norm.weight", {lat}, det_pos_vec(lat, seed++));
	add_dec("decoder.upsample.0.1.norm.bias", {lat}, det_vec(lat, seed++, 0.01f));
	add_dec_lin("decoder.upsample.0.1.pwconv1", lat * 4u, lat, true);
	add_dec_lin("decoder.upsample.0.1.pwconv2", lat, lat * 4u, true);
	add_dec("decoder.upsample.0.1.gamma", {lat}, det_pos_vec(lat, seed++));

	add_dec_conv1d("decoder.decoder.0.conv", cfg.dec_decoder_dim, lat, 7u);
	const uint32_t c_out = cfg.dec_decoder_dim >> 1u;
	add_dec_snake("decoder.decoder.1.block.0", cfg.dec_decoder_dim);
	add_dec_conv_t("decoder.decoder.1.block.1.conv", cfg.dec_decoder_dim, c_out, 4u);
	for (uint32_t u = 0u; u < 3u; ++u) {
		const std::string rp = "decoder.decoder.1.block." + std::to_string(2u + u) + ".";
		add_dec_snake(rp + "act1", c_out);
		add_dec_conv1d(rp + "conv1.conv", c_out, c_out, 7u);
		add_dec_snake(rp + "act2", c_out);
		add_dec_conv1d(rp + "conv2.conv", c_out, c_out, 1u);
	}
	add_dec_snake("decoder.decoder.2", c_out);
	add_dec_conv1d("decoder.decoder.3.conv", 1u, c_out, 7u);
	fs::create_directories(dir / "speech_tokenizer");
	write_safetensors_entries(dir / "speech_tokenizer" / "model.safetensors", dec);
}

void write_kokoro_tensors(
	const std::function<void(const std::string &, const std::vector<uint64_t> &,
                                 const std::vector<float> &)> &add_tensor,
	KokoroConfig &cfg)
{
	cfg = KokoroConfig{};
	cfg.dim_in = 8u;
	cfg.hidden_dim = 16u;
	cfg.max_conv_dim = 16u;
	cfg.max_dur = 4u;
	cfg.multispeaker = true;
	cfg.n_layer = 1u;
	cfg.n_mels = 80u;
	cfg.n_token = 32u;
	cfg.style_dim = 16u;
	cfg.text_encoder_kernel_size = 5u;

	cfg.plbert.embedding_size = 16u;
	cfg.plbert.hidden_size = 16u;
	cfg.plbert.num_attention_heads = 2u;
	cfg.plbert.intermediate_size = 32u;
	cfg.plbert.max_position_embeddings = 32u;
	cfg.plbert.num_hidden_layers = 1u;
	cfg.plbert.type_vocab_size = 2u;

	cfg.istftnet.upsample_rates = {2u};
	cfg.istftnet.upsample_kernel_sizes = {4u};
	cfg.istftnet.gen_istft_hop_size = 2u;
	cfg.istftnet.gen_istft_n_fft = 4u;
	cfg.istftnet.resblock_kernel_sizes = {3u};
	cfg.istftnet.resblock_dilation_sizes = {{1u, 3u, 5u}};
	cfg.istftnet.upsample_initial_channel = 16u;
	cfg.vocab["a"] = 1;

	uint32_t seed = 400u;
	const uint32_t H = cfg.hidden_dim;
	const uint32_t S = cfg.style_dim;
	const uint32_t dec_dim = cfg.decoder_mid_dim();
	const uint32_t up_init = cfg.istftnet.upsample_initial_channel;
	const uint32_t har_ch = cfg.istftnet.gen_istft_n_fft + 2u;

	auto add_linear = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d) {
		add_tensor(prefix + ".weight", {out_d, in_d},
		           det_vec(static_cast<size_t>(out_d) * in_d, seed++));
		add_tensor(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};
	auto add_ln = [&](const std::string &prefix, uint32_t dim, bool gamma_beta) {
		add_tensor(prefix + (gamma_beta ? ".gamma" : ".weight"), {dim},
		           det_pos_vec(dim, seed++));
		add_tensor(prefix + (gamma_beta ? ".beta" : ".bias"), {dim},
		           det_vec(dim, seed++, 0.01f));
	};
	auto add_conv = [&](const std::string &prefix, uint32_t d0, uint32_t chan, uint32_t k,
	                    bool wn, bool bias) {
		if (wn) {
			add_tensor(prefix + ".weight_g", {d0, 1u, 1u}, det_pos_vec(d0, seed++));
			add_tensor(prefix + ".weight_v", {d0, chan, k},
			           det_vec(static_cast<size_t>(d0) * chan * k, seed++));
		} else {
			add_tensor(prefix + ".weight", {d0, chan, k},
			           det_vec(static_cast<size_t>(d0) * chan * k, seed++));
		}
		if (bias)
			add_tensor(prefix + ".bias", {d0}, det_vec(d0, seed++, 0.01f));
	};
	auto add_conv_t = [&](const std::string &prefix, uint32_t d0, uint32_t chan, uint32_t k,
	                      uint32_t bias_len) {
		add_tensor(prefix + ".weight_g", {d0, 1u, 1u}, det_pos_vec(d0, seed++));
		add_tensor(prefix + ".weight_v", {d0, chan, k},
		           det_vec(static_cast<size_t>(d0) * chan * k, seed++));
		add_tensor(prefix + ".bias", {bias_len}, det_vec(bias_len, seed++, 0.01f));
	};
	auto add_bilstm = [&](const std::string &prefix, uint32_t in_d, uint32_t h_half) {
		const uint32_t g4 = 4u * h_half;
		for (const char *suf : {"_l0", "_l0_reverse"}) {
			add_tensor(prefix + ".weight_ih" + suf, {g4, in_d},
			           det_vec(static_cast<size_t>(g4) * in_d, seed++));
			add_tensor(prefix + ".weight_hh" + suf, {g4, h_half},
			           det_vec(static_cast<size_t>(g4) * h_half, seed++));
			add_tensor(prefix + ".bias_ih" + suf, {g4}, det_vec(g4, seed++, 0.01f));
			add_tensor(prefix + ".bias_hh" + suf, {g4}, det_vec(g4, seed++, 0.01f));
		}
	};
	auto add_adain_blk = [&](const std::string &prefix, uint32_t d_in, uint32_t d_out,
	                         bool up) {
		add_linear(prefix + ".norm1.fc", 2u * d_in, S);
		add_linear(prefix + ".norm2.fc", 2u * d_out, S);
		add_conv(prefix + ".conv1", d_out, d_in, 3u, true, true);
		add_conv(prefix + ".conv2", d_out, d_out, 3u, true, true);
		if (d_in != d_out)
			add_conv(prefix + ".conv1x1", d_out, d_in, 1u, true, false);
		if (up)
			add_conv_t(prefix + ".pool", d_in, 1u, 3u, d_in);
	};
	auto add_resblock1 = [&](const std::string &prefix, uint32_t ch, uint32_t k) {
		for (uint32_t m = 0u; m < 3u; ++m) {
			const std::string ms = std::to_string(m);
			add_conv(prefix + ".convs1." + ms, ch, ch, k, true, true);
			add_conv(prefix + ".convs2." + ms, ch, ch, k, true, true);
			add_linear(prefix + ".adain1." + ms + ".fc", 2u * ch, S);
			add_linear(prefix + ".adain2." + ms + ".fc", 2u * ch, S);
			add_tensor(prefix + ".alpha1." + ms, {1u, ch, 1u}, det_pos_vec(ch, seed++));
			add_tensor(prefix + ".alpha2." + ms, {1u, ch, 1u}, det_pos_vec(ch, seed++));
		}
	};

	add_tensor("bert.embeddings.word_embeddings.weight",
	           {cfg.n_token, cfg.plbert.embedding_size},
	           det_vec(static_cast<size_t>(cfg.n_token) * cfg.plbert.embedding_size, seed++));
	add_tensor("bert.embeddings.position_embeddings.weight",
	           {cfg.plbert.max_position_embeddings, cfg.plbert.embedding_size},
	           det_vec(static_cast<size_t>(cfg.plbert.max_position_embeddings) *
	                           cfg.plbert.embedding_size,
	                   seed++));
	add_tensor(
		"bert.embeddings.token_type_embeddings.weight",
		{cfg.plbert.type_vocab_size, cfg.plbert.embedding_size},
		det_vec(static_cast<size_t>(cfg.plbert.type_vocab_size) * cfg.plbert.embedding_size,
	                seed++));
	add_ln("bert.embeddings.LayerNorm", cfg.plbert.embedding_size, false);
	add_linear("bert.encoder.embedding_hidden_mapping_in", cfg.plbert.hidden_size,
	           cfg.plbert.embedding_size);
	const std::string ap = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
	add_linear(ap + "attention.query", cfg.plbert.hidden_size, cfg.plbert.hidden_size);
	add_linear(ap + "attention.key", cfg.plbert.hidden_size, cfg.plbert.hidden_size);
	add_linear(ap + "attention.value", cfg.plbert.hidden_size, cfg.plbert.hidden_size);
	add_linear(ap + "attention.dense", cfg.plbert.hidden_size, cfg.plbert.hidden_size);
	add_ln(ap + "attention.LayerNorm", cfg.plbert.hidden_size, false);
	add_linear(ap + "ffn", cfg.plbert.intermediate_size, cfg.plbert.hidden_size);
	add_linear(ap + "ffn_output", cfg.plbert.hidden_size, cfg.plbert.intermediate_size);
	add_ln(ap + "full_layer_layer_norm", cfg.plbert.hidden_size, false);
	add_linear("bert_encoder", H, cfg.plbert.hidden_size);

	add_tensor("text_encoder.embedding.weight", {cfg.n_token, H},
	           det_vec(static_cast<size_t>(cfg.n_token) * H, seed++));
	add_conv("text_encoder.cnn.0.0", H, H, cfg.text_encoder_kernel_size, true, true);
	add_ln("text_encoder.cnn.0.1", H, true);
	add_bilstm("text_encoder.lstm", H, H / 2u);

	for (uint32_t i = 0u; i < 3u; ++i) {
		add_bilstm("predictor.text_encoder.lstms." + std::to_string(i * 2u), H + S, H / 2u);
		add_linear("predictor.text_encoder.lstms." + std::to_string(i * 2u + 1u) + ".fc",
		           2u * H, S);
	}
	add_bilstm("predictor.lstm", H + S, H / 2u);
	add_linear("predictor.duration_proj.linear_layer", cfg.max_dur, H);
	add_bilstm("predictor.shared", H + S, H / 2u);

	add_adain_blk("predictor.F0.0", H, H, false);
	add_adain_blk("predictor.F0.1", H, H / 2u, true);
	add_adain_blk("predictor.F0.2", H / 2u, H / 2u, false);
	add_conv("predictor.F0_proj", 1u, H / 2u, 1u, false, true);

	add_adain_blk("predictor.N.0", H, H, false);
	add_adain_blk("predictor.N.1", H, H / 2u, true);
	add_adain_blk("predictor.N.2", H / 2u, H / 2u, false);
	add_conv("predictor.N_proj", 1u, H / 2u, 1u, false, true);

	add_conv("decoder.F0_conv", 1u, 1u, 3u, true, true);
	add_conv("decoder.N_conv", 1u, 1u, 3u, true, true);
	add_conv("decoder.asr_res.0", cfg.dim_in, H, 1u, true, true);
	add_adain_blk("decoder.encode", H + 2u, dec_dim, false);
	for (uint32_t b = 0u; b < 3u; ++b)
		add_adain_blk("decoder.decode." + std::to_string(b), dec_dim + cfg.dim_in + 2u,
		              dec_dim, false);
	add_adain_blk("decoder.decode.3", dec_dim + cfg.dim_in + 2u, up_init, true);

	add_linear("decoder.generator.m_source.l_linear", 1u, 9u);
	const uint32_t ch_out = up_init >> 1u;
	add_conv_t("decoder.generator.ups.0", up_init, ch_out, 4u, ch_out);
	add_conv("decoder.generator.noise_convs.0", ch_out, har_ch, 1u, false, true);
	add_resblock1("decoder.generator.noise_res.0", ch_out, 7u);
	add_resblock1("decoder.generator.resblocks.0", ch_out, 3u);
	add_conv("decoder.generator.conv_post", har_ch, ch_out, 7u, true, true);
}

void build_synthetic_kokoro(KokoroConfig &cfg, SyntheticTensorStore &store)
{
	write_kokoro_tensors(
		[&](const std::string &name, const std::vector<uint64_t> &shape,
	            const std::vector<float> &vals) {
			std::vector<uint64_t> rev(shape.rbegin(), shape.rend());
			store.add_f32(name, rev, vals);
		},
		cfg);
	store.model_cfg.arch = ArchKind::Kokoro;
	store.model_cfg.kokoro = cfg;
}

void write_full_kokoro_fixture(const fs::path &dir)
{
	KokoroConfig cfg;
	std::vector<SafetensorsEntry> entries;
	write_kokoro_tensors(
		[&](const std::string &name, const std::vector<uint64_t> &shape,
	            const std::vector<float> &vals) {
			entries.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
		},
		cfg);

	JsonValue jcfg = JsonValue::make_object();
	jcfg["model_type"] = "kokoro";
	jcfg["dim_in"] = static_cast<int64_t>(cfg.dim_in);
	jcfg["hidden_dim"] = static_cast<int64_t>(cfg.hidden_dim);
	jcfg["max_conv_dim"] = static_cast<int64_t>(cfg.max_conv_dim);
	jcfg["max_dur"] = static_cast<int64_t>(cfg.max_dur);
	jcfg["multispeaker"] = cfg.multispeaker;
	jcfg["n_layer"] = static_cast<int64_t>(cfg.n_layer);
	jcfg["n_mels"] = static_cast<int64_t>(cfg.n_mels);
	jcfg["n_token"] = static_cast<int64_t>(cfg.n_token);
	jcfg["style_dim"] = static_cast<int64_t>(cfg.style_dim);
	jcfg["text_encoder_kernel_size"] = static_cast<int64_t>(cfg.text_encoder_kernel_size);

	JsonValue pb = JsonValue::make_object();
	pb["embedding_size"] = static_cast<int64_t>(cfg.plbert.embedding_size);
	pb["hidden_size"] = static_cast<int64_t>(cfg.plbert.hidden_size);
	pb["num_attention_heads"] = static_cast<int64_t>(cfg.plbert.num_attention_heads);
	pb["intermediate_size"] = static_cast<int64_t>(cfg.plbert.intermediate_size);
	pb["max_position_embeddings"] = static_cast<int64_t>(cfg.plbert.max_position_embeddings);
	pb["num_hidden_layers"] = static_cast<int64_t>(cfg.plbert.num_hidden_layers);
	pb["type_vocab_size"] = static_cast<int64_t>(cfg.plbert.type_vocab_size);
	jcfg["plbert"] = std::move(pb);

	JsonValue ist = JsonValue::make_object();
	auto make_u32_arr = [](const std::vector<uint32_t> &v) {
		JsonValue a = JsonValue::make_array();
		for (uint32_t x : v)
			a.push_back(JsonValue(static_cast<int64_t>(x)));
		return a;
	};
	ist["upsample_rates"] = make_u32_arr(cfg.istftnet.upsample_rates);
	ist["upsample_kernel_sizes"] = make_u32_arr(cfg.istftnet.upsample_kernel_sizes);
	ist["gen_istft_hop_size"] = static_cast<int64_t>(cfg.istftnet.gen_istft_hop_size);
	ist["gen_istft_n_fft"] = static_cast<int64_t>(cfg.istftnet.gen_istft_n_fft);
	ist["resblock_kernel_sizes"] = make_u32_arr(cfg.istftnet.resblock_kernel_sizes);
	JsonValue rd = JsonValue::make_array();
	for (const auto &row : cfg.istftnet.resblock_dilation_sizes)
		rd.push_back(make_u32_arr(row));
	ist["resblock_dilation_sizes"] = std::move(rd);
	ist["upsample_initial_channel"] =
		static_cast<int64_t>(cfg.istftnet.upsample_initial_channel);
	jcfg["istftnet"] = std::move(ist);

	JsonValue vb = JsonValue::make_object();
	vb["a"] = static_cast<int64_t>(1);
	jcfg["vocab"] = std::move(vb);

	write_text_file(dir / "config.json", json_stringify(jcfg));
	write_safetensors_entries(dir / "model.safetensors", entries);
}

void write_parakeet_config_json(const fs::path &p)
{
	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "parakeet";
	cfg["sample_rate"] = 16000;

	JsonValue pp = JsonValue::make_object();
	pp["sample_rate"] = 16000;
	pp["features"] = 16;
	pp["n_fft"] = 512;
	pp["window_size"] = 0.025;
	pp["window_stride"] = 0.01;
	pp["window"] = "hann";
	cfg["preprocessor"] = std::move(pp);

	JsonValue enc = JsonValue::make_object();
	enc["feat_in"] = 16;
	enc["n_layers"] = 1;
	enc["d_model"] = 16;
	enc["n_heads"] = 2;
	enc["ff_expansion_factor"] = 2;
	enc["subsampling_factor"] = 8;
	enc["subsampling_conv_channels"] = 8;
	enc["conv_kernel_size"] = 3;
	enc["pos_emb_max_len"] = 32;
	cfg["encoder"] = std::move(enc);

	JsonValue pn = JsonValue::make_object();
	pn["pred_hidden"] = 16;
	pn["pred_rnn_layers"] = 1;
	JsonValue dec = JsonValue::make_object();
	dec["vocab_size"] = 4;
	dec["blank_as_pad"] = true;
	dec["prednet"] = std::move(pn);
	cfg["decoder"] = std::move(dec);

	JsonValue jn = JsonValue::make_object();
	jn["joint_hidden"] = 16;
	jn["encoder_hidden"] = 16;
	jn["pred_hidden"] = 16;
	JsonValue voc = JsonValue::make_array();
	for (const char *tok : {"<unk>", "a", "b", "c"})
		voc.push_back(JsonValue(tok));
	JsonValue jnt = JsonValue::make_object();
	jnt["num_classes"] = 4;
	jnt["num_extra_outputs"] = 2;
	jnt["jointnet"] = std::move(jn);
	jnt["vocabulary"] = std::move(voc);
	cfg["joint"] = std::move(jnt);

	JsonValue dk = JsonValue::make_object();
	JsonValue dur = JsonValue::make_array();
	dur.push_back(0);
	dur.push_back(1);
	dk["durations"] = std::move(dur);
	cfg["decoding"] = std::move(dk);

	write_text_file(p, json_stringify(cfg));
}

void test_probe_stt_and_early_tts_override_rejection()
{
	TempDir tmp("whisper");
	REQUIRE(!tmp.path.empty());
	write_minimal_whisper_fixture(tmp.path);

	EngineOptions opts;
	opts.model_path = tmp.path.string();
	opts.mode = ExecMode::SingleCpu;

	ProbedModelSession probed;
	std::string err;
	REQUIRE_MSG(probe_model_session(opts, probed, &err) == 0, err);
	REQUIRE(probed.store != nullptr);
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
	REQUIRE(!tmp.path.empty());
	write_minimal_whisper_fixture(tmp.path);

	EngineOptions opts;
	opts.model_path = tmp.path.string();

	ProbedModelSession probed;
	std::string err;
	REQUIRE_MSG(probe_model_session(opts, probed, &err) == 0, err);
	REQUIRE(probed.store != nullptr);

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
	REQUIRE(!tmp.path.empty());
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

	/* Explicit LayerSplit with auto KV pool sizing matches plan_live_explicit_fit()
	 * when strict full slots * ctx overflows Metal budget but a reduced physical pool fits. */
	{
		EngineOptions tight_opts = opts;
		tight_opts.auto_mode = false;
		tight_opts.mode = ExecMode::LayerSplit;
		tight_opts.first_gpu = GpuChoice::Metal;
		tight_opts.second_gpu = GpuChoice::Metal;
		tight_opts.split_layer = 1u;
		tight_opts.context_len = 2048u;
		tight_opts.max_batch_size = 4u;
		tight_opts.kv_pool_tokens = 0u;

		/* Compute exact footprint for 4x2048 (full) vs 2048 (reduced) so budget sits between them. */
		FitRequest req_full{};
		CHECK(build_engine_fit_request(tight_opts, *probed.store, probed.cfg, req_full,
		                               &err) == 0);
		const FitPlan p_full_ref = plan_model_fit(fp, hw, req_full);
		FitRequest req_red = req_full;
		req_red.kv_pool_tokens = 2048u;
		const FitPlan p_red_ref = plan_model_fit(fp, hw, req_red);
		CHECK(p_full_ref.fits && p_red_ref.fits);
		CHECK(p_full_ref.metal_bytes > p_red_ref.metal_bytes);
		{
			const uint64_t mid_b =
				p_red_ref.metal_bytes +
				(p_full_ref.metal_bytes - p_red_ref.metal_bytes) / 2u;
			/* Explicit metal_vram_budget_gb maps directly to budget_gb * 1e9 bytes. */
			tight_opts.metal_vram_budget_gb =
				static_cast<float>(static_cast<double>(mid_b) / 1e9);
			const uint64_t eff_metal = fit_resolve_metal_budget_bytes(
				tight_opts.metal_vram_budget_gb, hw.metal_working_set_bytes);
			CHECK(eff_metal > p_red_ref.metal_bytes &&
			      eff_metal < p_full_ref.metal_bytes);
			FitRequest req_tight{};
			CHECK(build_engine_fit_request(tight_opts, *probed.store, probed.cfg,
			                               req_tight, &err) == 0);
			CHECK(!plan_model_fit(fp, hw, req_tight).fits);
			const FitPlan p_live = plan_live_explicit_fit(fp, hw, req_tight);
			CHECK(p_live.fits);

			HardwareProfile est_hw{};
			ModelFootprint est_fp{};
			FitPlan est_plan{};
			CHECK_MSG(evaluate_model_fit_plan(tight_opts, probed, est_hw, est_fp,
			                                  est_plan, &err) == 0,
			          err);
			CHECK(est_plan.fits);
			CHECK(est_plan.chosen_mode == p_live.chosen_mode);
			CHECK(est_plan.split_layer == p_live.split_layer);
		}
	}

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

void test_speech_factory_propagates_hip_lib_and_hsaco(const std::string &mock_hip_path,
                                                      const std::string &mock_nomemset_path)
{
	TempDir tmp("hip_sentinel");
	REQUIRE(!tmp.path.empty());
	const fs::path whisper_dir = tmp.path / "whisper";
	const fs::path snac_dir = tmp.path / "snac";
	const fs::path tts_dir = tmp.path / "qwen3_tts";
	fs::create_directories(whisper_dir);
	fs::create_directories(snac_dir);
	fs::create_directories(tts_dir);
	write_full_whisper_fixture(whisper_dir);
	write_full_snac_fixture(snac_dir);

	std::string err;
	std::unique_ptr<ModelStore> whisper_store;
	REQUIRE_MSG(open_model_store(whisper_dir.string(), whisper_store, &err,
	                             ModelStoreOpenMode::Full) == 0 &&
	                    whisper_store != nullptr,
	            err);
	ModelConfig whisper_cfg{};
	REQUIRE_MSG(whisper_store->parse_model_config(whisper_cfg, &err) == 0, err);

	ParakeetConfig parakeet_cfg{};
	SyntheticTensorStore parakeet_store;
	build_synthetic_parakeet(parakeet_cfg, parakeet_store);

	KokoroConfig kokoro_cfg{};
	SyntheticTensorStore kokoro_store;
	build_synthetic_kokoro(kokoro_cfg, kokoro_store);

	Qwen3TtsConfig tts_cfg{};
	SyntheticTensorStore tts_store;
	build_synthetic_qwen3_tts(tts_dir, tts_cfg, tts_store);

	TempFile elf_hsaco("elf");
	REQUIRE(write_elf_hsaco(elf_hsaco));

	auto check_all_five_fail_with = [&](const SessionRuntimeHandles &rt,
	                                    const char *expected_substr) {
		std::string init_err;
		{
			std::unique_ptr<WhisperBackend> w;
			REQUIRE_MSG(create_whisper_session_backend(ExecMode::SingleHip, w, &err,
			                                           &rt) == 0 &&
			                    w != nullptr,
			            err);
			init_err.clear();
			const int rc = w->init(*whisper_store, whisper_cfg.whisper, &init_err);
			CHECK_MSG(rc != 0 && init_err.find(expected_substr) != std::string::npos,
			          init_err);
		}
		{
			std::unique_ptr<ParakeetBackend> p;
			REQUIRE_MSG(create_parakeet_session_backend(ExecMode::SingleHip, p, &err,
			                                            &rt) == 0 &&
			                    p != nullptr,
			            err);
			init_err.clear();
			const int rc = p->init(parakeet_store, parakeet_cfg, &init_err);
			CHECK_MSG(rc != 0 && init_err.find(expected_substr) != std::string::npos,
			          init_err);
		}
		{
			std::unique_ptr<KokoroBackend> k;
			REQUIRE_MSG(create_kokoro_session_backend(ExecMode::SingleHip, k, &err,
			                                          &rt) == 0 &&
			                    k != nullptr,
			            err);
			init_err.clear();
			const int rc = k->init(kokoro_store, kokoro_cfg, &init_err);
			CHECK_MSG(rc != 0 && init_err.find(expected_substr) != std::string::npos,
			          init_err);
		}
		{
			std::unique_ptr<TtsBackend> t;
			REQUIRE_MSG(create_qwen3_tts_session_backend(ExecMode::SingleHip, t, &err,
			                                             &rt) == 0 &&
			                    t != nullptr,
			            err);
			init_err.clear();
			const int rc = t->init(tts_store, tts_cfg, &init_err);
			CHECK_MSG(rc != 0 && init_err.find(expected_substr) != std::string::npos,
			          init_err);
		}
		{
			std::unique_ptr<SnacDecoderBackend> snac;
			REQUIRE_MSG(create_snac_session_backend(ExecMode::SingleHip, snac, &err,
			                                        &rt) == 0 &&
			                    snac != nullptr,
			            err);
			init_err.clear();
			const int rc = snac->init(snac_dir.string(), &init_err);
			CHECK_MSG(rc != 0 && init_err.find(expected_substr) != std::string::npos,
			          init_err);
		}
	};

	/* 1. Invalid hip_lib_path sentinel fails dlopen across all 5 factories. */
	{
		SessionRuntimeHandles bad_lib_rt{};
		bad_lib_rt.hip_lib_path = "/nonexistent/cinder_bootstrap_sentinel_hip.dylib";
		bad_lib_rt.hsaco_path = "/nonexistent/cinder_bootstrap_sentinel.hsaco";
		check_all_five_fail_with(bad_lib_rt, "cinder_bootstrap_sentinel_hip.dylib");
	}

	/* 2. Real mock_hip_path + distinct invalid HSACO sentinel: dlopen succeeds and
	 *    module loading reports the injected HSACO sentinel across all 5 factories. */
	{
		SessionRuntimeHandles bad_hsaco_rt{};
		bad_hsaco_rt.hip_lib_path = mock_hip_path;
		bad_hsaco_rt.hsaco_path = "/nonexistent/cinder_bootstrap_sentinel.hsaco";
		check_all_five_fail_with(bad_hsaco_rt, "cinder_bootstrap_sentinel.hsaco");
	}

	/* 3. Per-backend require_memset defaults with mock lacking hipMemsetAsync:
	 *    Kokoro and SNAC succeed (require_memset = false), while Whisper, Parakeet,
	 *    and Qwen3-TTS fail with -ENOSYS (require_memset = true). */
	{
		SessionRuntimeHandles nomem_rt{};
		nomem_rt.hip_lib_path = mock_nomemset_path;
		nomem_rt.hsaco_path = elf_hsaco.path;

		std::unique_ptr<KokoroBackend> k;
		REQUIRE_MSG(create_kokoro_session_backend(ExecMode::SingleHip, k, &err,
		                                          &nomem_rt) == 0 &&
		                    k != nullptr,
		            err);
		CHECK_MSG(k->init(kokoro_store, kokoro_cfg, &err) == 0, err);

		std::unique_ptr<SnacDecoderBackend> snac;
		REQUIRE_MSG(create_snac_session_backend(ExecMode::SingleHip, snac, &err,
		                                        &nomem_rt) == 0 &&
		                    snac != nullptr,
		            err);
		CHECK_MSG(snac->init(snac_dir.string(), &err) == 0, err);

		std::unique_ptr<WhisperBackend> w;
		REQUIRE_MSG(create_whisper_session_backend(ExecMode::SingleHip, w, &err,
		                                           &nomem_rt) == 0 &&
		                    w != nullptr,
		            err);
		std::string werr;
		CHECK_MSG(w->init(*whisper_store, whisper_cfg.whisper, &werr) == -ENOSYS &&
		                  werr.find("memset") != std::string::npos,
		          werr);

		std::unique_ptr<ParakeetBackend> p;
		REQUIRE_MSG(create_parakeet_session_backend(ExecMode::SingleHip, p, &err,
		                                            &nomem_rt) == 0 &&
		                    p != nullptr,
		            err);
		std::string perr;
		CHECK_MSG(p->init(parakeet_store, parakeet_cfg, &perr) == -ENOSYS &&
		                  perr.find("memset") != std::string::npos,
		          perr);

		std::unique_ptr<TtsBackend> t;
		REQUIRE_MSG(create_qwen3_tts_session_backend(ExecMode::SingleHip, t, &err,
		                                             &nomem_rt) == 0 &&
		                    t != nullptr,
		            err);
		std::string terr;
		CHECK_MSG(t->init(tts_store, tts_cfg, &terr) == -ENOSYS &&
		                  terr.find("memset") != std::string::npos,
		          terr);
	}

	/* 4. Live borrowed HipRuntime reuse across all 5 factories and survival after
	 *    backend destruction. */
	{
		void *dl = ::dlopen(mock_hip_path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		REQUIRE(dl != nullptr);
		auto get_state = reinterpret_cast<struct mock_hip_state *(*)()>(
			::dlsym(dl, "mock_hip_get_state"));
		auto reset_state =
			reinterpret_cast<void (*)()>(::dlsym(dl, "mock_hip_reset_state"));
		REQUIRE(get_state != nullptr && reset_state != nullptr);
		reset_state();

		HipRuntime borrowed_rt;
		HipRuntimeConfig rcfg{};
		rcfg.lib_path = mock_hip_path;
		rcfg.module_path = elf_hsaco.path;
		rcfg.require_memset = true;
		REQUIRE_MSG(borrowed_rt.init(rcfg, &err) == 0, err);
		REQUIRE(borrowed_rt.ready());
		CHECK(get_state()->module_load_count == 1);

		SessionRuntimeHandles rt{};
		rt.hip_rt = &borrowed_rt;

		{
			std::unique_ptr<WhisperBackend> w;
			std::unique_ptr<ParakeetBackend> p;
			std::unique_ptr<KokoroBackend> k;
			std::unique_ptr<TtsBackend> t;
			std::unique_ptr<SnacDecoderBackend> snac;

			REQUIRE_MSG(create_whisper_session_backend(ExecMode::SingleHip, w, &err,
			                                           &rt) == 0 &&
			                    w != nullptr,
			            err);
			REQUIRE_MSG(create_parakeet_session_backend(ExecMode::SingleHip, p, &err,
			                                            &rt) == 0 &&
			                    p != nullptr,
			            err);
			REQUIRE_MSG(create_kokoro_session_backend(ExecMode::SingleHip, k, &err,
			                                          &rt) == 0 &&
			                    k != nullptr,
			            err);
			REQUIRE_MSG(create_qwen3_tts_session_backend(ExecMode::SingleHip, t, &err,
			                                             &rt) == 0 &&
			                    t != nullptr,
			            err);
			REQUIRE_MSG(create_snac_session_backend(ExecMode::SingleHip, snac, &err,
			                                        &rt) == 0 &&
			                    snac != nullptr,
			            err);

			CHECK_MSG(w->init(*whisper_store, whisper_cfg.whisper, &err) == 0, err);
			CHECK_MSG(p->init(parakeet_store, parakeet_cfg, &err) == 0, err);
			CHECK_MSG(k->init(kokoro_store, kokoro_cfg, &err) == 0, err);
			CHECK_MSG(t->init(tts_store, tts_cfg, &err) == 0, err);
			CHECK_MSG(snac->init(snac_dir.string(), &err) == 0, err);

			CHECK(get_state()->module_load_count == 1);
			CHECK(get_state()->active_allocs > 0);
		}

		/* All backends destroyed; borrowed runtime must remain ready with zero module
		 * unloads and zero leaked device allocations. */
		CHECK(borrowed_rt.ready());
		CHECK(get_state()->module_unload_count == 0);
		CHECK(get_state()->active_allocs == 0);

		borrowed_rt.shutdown();
		CHECK(!borrowed_rt.ready());
		CHECK(get_state()->module_unload_count == 1);
	}

	/* 5. Ready borrowed no-memset HipRuntime* fails fast with -ENOSYS for memset-requiring
	 *    modalities (Whisper/Parakeet/Qwen3-TTS) and succeeds for Kokoro/SNAC, while an
	 *    unready borrowed HipRuntime* fails with -ENODEV. */
	{
		HipRuntime unready_rt;
		SessionRuntimeHandles unready_handles{};
		unready_handles.hip_rt = &unready_rt;
		std::unique_ptr<KokoroBackend> k_unready;
		std::string uerr;
		CHECK(create_kokoro_session_backend(ExecMode::SingleHip, k_unready, &uerr,
		                                    &unready_handles) == -ENODEV);
		CHECK(k_unready == nullptr && !uerr.empty());

		HipRuntime nomem_borrowed_rt;
		HipRuntimeConfig rcfg{};
		rcfg.lib_path = mock_nomemset_path;
		rcfg.module_path = elf_hsaco.path;
		rcfg.require_memset = false;
		REQUIRE_MSG(nomem_borrowed_rt.init(rcfg, &err) == 0, err);
		REQUIRE(nomem_borrowed_rt.ready());
		CHECK(!nomem_borrowed_rt.has_memset());

		SessionRuntimeHandles nomem_handles{};
		nomem_handles.hip_rt = &nomem_borrowed_rt;

		std::unique_ptr<WhisperBackend> w;
		std::string werr;
		CHECK_MSG(create_whisper_session_backend(ExecMode::SingleHip, w, &werr,
		                                         &nomem_handles) == -ENOSYS &&
		                  werr.find("hipMemsetAsync") != std::string::npos,
		          werr);
		CHECK(w == nullptr);

		std::unique_ptr<ParakeetBackend> p;
		std::string perr;
		CHECK_MSG(create_parakeet_session_backend(ExecMode::SingleHip, p, &perr,
		                                          &nomem_handles) == -ENOSYS &&
		                  perr.find("hipMemsetAsync") != std::string::npos,
		          perr);
		CHECK(p == nullptr);

		std::unique_ptr<TtsBackend> t;
		std::string terr;
		CHECK_MSG(create_qwen3_tts_session_backend(ExecMode::SingleHip, t, &terr,
		                                           &nomem_handles) == -ENOSYS &&
		                  terr.find("hipMemsetAsync") != std::string::npos,
		          terr);
		CHECK(t == nullptr);

		std::unique_ptr<KokoroBackend> k;
		REQUIRE_MSG(create_kokoro_session_backend(ExecMode::SingleHip, k, &err,
		                                          &nomem_handles) == 0 &&
		                    k != nullptr,
		            err);
		CHECK_MSG(k->init(kokoro_store, kokoro_cfg, &err) == 0, err);

		std::unique_ptr<SnacDecoderBackend> snac;
		REQUIRE_MSG(create_snac_session_backend(ExecMode::SingleHip, snac, &err,
		                                        &nomem_handles) == 0 &&
		                    snac != nullptr,
		            err);
		CHECK_MSG(snac->init(snac_dir.string(), &err) == 0, err);
	}
}

void test_bootstrap_speech_session_modality_mismatch()
{
	/* Speech -> different speech modality mismatch (Whisper -> Parakeet). */
	{
		TempDir tmp("mismatch_speech");
		REQUIRE(!tmp.path.empty());
		write_full_whisper_fixture(tmp.path);

		EngineOptions opts;
		opts.model_path = tmp.path.string();
		opts.auto_mode = false;
		opts.mode = ExecMode::SingleCpu;

		ProbedModelSession probed;
		std::string err;
		REQUIRE_MSG(probe_model_session(opts, probed, &err) == 0, err);
		REQUIRE(probed.modality == SessionModality::Whisper);

		write_parakeet_config_json(tmp.path / "config.json");

		SessionRuntimeOwner rt_owner;
		BootstrappedSpeechSession sess;
		std::string berr;
		const int rc = bootstrap_speech_session(opts, probed, rt_owner, sess, &berr);
		CHECK(rc == -EINVAL);
		CHECK(!sess.usage_error);
		CHECK(sess.stt == nullptr && sess.tts == nullptr);
		CHECK_MSG(berr.find("whisper") != std::string::npos &&
		                  berr.find("parakeet") != std::string::npos,
		          berr);
		CHECK(rt_owner.metal_rt() == nullptr && rt_owner.hip_rt() == nullptr);
	}

	/* Speech -> non-speech LLM modality mismatch (Whisper -> Llama). */
	{
		TempDir tmp("mismatch_llm");
		REQUIRE(!tmp.path.empty());
		write_full_whisper_fixture(tmp.path);

		EngineOptions opts;
		opts.model_path = tmp.path.string();
		opts.auto_mode = false;
		opts.mode = ExecMode::SingleCpu;

		ProbedModelSession probed;
		std::string err;
		REQUIRE_MSG(probe_model_session(opts, probed, &err) == 0, err);
		REQUIRE(probed.modality == SessionModality::Whisper);

		JsonValue llm = JsonValue::make_object();
		llm["model_type"] = "llama";
		llm["hidden_size"] = 64;
		llm["intermediate_size"] = 128;
		llm["num_hidden_layers"] = 1;
		llm["num_attention_heads"] = 2;
		llm["num_key_value_heads"] = 2;
		llm["vocab_size"] = 16;
		llm["max_position_embeddings"] = 128;
		write_text_file(tmp.path / "config.json", json_stringify(llm));

		SessionRuntimeOwner rt_owner;
		BootstrappedSpeechSession sess;
		std::string berr;
		const int rc = bootstrap_speech_session(opts, probed, rt_owner, sess, &berr);
		CHECK(rc == -EINVAL);
		CHECK(!sess.usage_error);
		CHECK(sess.stt == nullptr && sess.tts == nullptr);
		CHECK_MSG(berr.find("whisper") != std::string::npos &&
		                  berr.find("llm") != std::string::npos,
		          berr);
	}
}

void test_session_runtime_owner_and_kokoro_hip_bootstrap(const std::string &mock_hip_path,
                                                         const std::string &mock_nomemset_path,
                                                         bool run_metal_tests)
{
	TempDir tmp("rt_owner");
	REQUIRE(!tmp.path.empty());
	const fs::path whisper_dir = tmp.path / "whisper";
	const fs::path kokoro_dir = tmp.path / "kokoro";
	fs::create_directories(whisper_dir);
	fs::create_directories(kokoro_dir);
	write_full_whisper_fixture(whisper_dir);
	write_full_kokoro_fixture(kokoro_dir);

	TempFile elf_hsaco("owner_elf");
	REQUIRE(write_elf_hsaco(elf_hsaco));

	void *dl = ::dlopen(mock_hip_path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
	REQUIRE(dl != nullptr);
	auto get_state =
		reinterpret_cast<struct mock_hip_state *(*)()>(::dlsym(dl, "mock_hip_get_state"));
	auto reset_state = reinterpret_cast<void (*)()>(::dlsym(dl, "mock_hip_reset_state"));
	REQUIRE(get_state != nullptr && reset_state != nullptr);

	/* 1. CPU mode never initializes MetalRuntime or HipRuntime in SessionRuntimeOwner. */
	{
		EngineOptions cpu_opts;
		cpu_opts.model_path = whisper_dir.string();
		cpu_opts.auto_mode = false;
		cpu_opts.mode = ExecMode::SingleCpu;

		ProbedModelSession probed;
		std::string err;
		REQUIRE_MSG(probe_model_session(cpu_opts, probed, &err) == 0, err);

		SessionRuntimeOwner owner;
		BootstrappedSpeechSession sess;
		REQUIRE_MSG(bootstrap_speech_session(cpu_opts, probed, owner, sess, &err) == 0,
		            err);
		REQUIRE(sess.stt != nullptr);
		CHECK(owner.metal_rt() == nullptr);
		CHECK(owner.hip_rt() == nullptr);
	}

	/* 2. Single-HIP lazily initializes HipRuntime once, keeps it ready across engine
	 *    reset (simulating Phase::Dormant), and reuses it on reload. */
	{
		reset_state();
		EngineOptions hip_opts;
		hip_opts.model_path = whisper_dir.string();
		hip_opts.auto_mode = false;
		hip_opts.mode = ExecMode::SingleHip;
		hip_opts.hip_lib_path = mock_hip_path;
		hip_opts.hsaco_path = elf_hsaco.path;

		ProbedModelSession probed;
		std::string err;
		REQUIRE_MSG(probe_model_session(hip_opts, probed, &err) == 0, err);

		SessionRuntimeOwner owner;
		HipRuntime *first_rt = nullptr;
		{
			BootstrappedSpeechSession sess1;
			REQUIRE_MSG(
				bootstrap_speech_session(hip_opts, probed, owner, sess1, &err) == 0,
				err);
			REQUIRE(sess1.stt != nullptr);
			CHECK(owner.metal_rt() == nullptr);
			REQUIRE(owner.hip_rt() != nullptr);
			CHECK(owner.hip_rt()->ready());
			CHECK(get_state()->module_load_count == 1);
			first_rt = owner.hip_rt();
		}

		/* Backend destroyed (dormant release): runtime remains ready, weights freed. */
		REQUIRE(owner.hip_rt() == first_rt);
		CHECK(owner.hip_rt()->ready());
		CHECK(get_state()->module_unload_count == 0);
		CHECK(get_state()->active_allocs == 0);

		{
			BootstrappedSpeechSession sess2;
			REQUIRE_MSG(
				bootstrap_speech_session(hip_opts, probed, owner, sess2, &err) == 0,
				err);
			REQUIRE(sess2.stt != nullptr);
			CHECK(owner.hip_rt() == first_rt);
			CHECK(get_state()->module_load_count == 1);
		}
		CHECK(get_state()->active_allocs == 0);
		owner.reset();
		CHECK(get_state()->module_unload_count == 1);
	}

	/* 3. Kokoro Single-HIP via SessionRuntimeOwner succeeds against mock lacking
	 *    hipMemsetAsync (require_memset = false preserved end-to-end). Requesting an
	 *    incompatible Whisper or mismatched-path runtime on the active owner fails with
	 *    -EBUSY without destroying/invalidating owner.hip_rt(), and succeeds after reset(). */
	{
		EngineOptions k_opts;
		k_opts.model_path = kokoro_dir.string();
		k_opts.auto_mode = false;
		k_opts.mode = ExecMode::SingleHip;
		k_opts.hip_lib_path = mock_nomemset_path;
		k_opts.hsaco_path = elf_hsaco.path;

		ProbedModelSession k_probed;
		std::string err;
		REQUIRE_MSG(probe_model_session(k_opts, k_probed, &err) == 0, err);
		REQUIRE(k_probed.modality == SessionModality::KokoroTts);

		EngineOptions w_opts;
		w_opts.model_path = whisper_dir.string();
		w_opts.auto_mode = false;
		w_opts.mode = ExecMode::SingleHip;
		w_opts.hip_lib_path = mock_nomemset_path;
		w_opts.hsaco_path = elf_hsaco.path;

		ProbedModelSession w_probed;
		REQUIRE_MSG(probe_model_session(w_opts, w_probed, &err) == 0, err);
		REQUIRE(w_probed.modality == SessionModality::Whisper);

		SessionRuntimeOwner owner;
		BootstrappedSpeechSession k_sess;
		REQUIRE_MSG(bootstrap_speech_session(k_opts, k_probed, owner, k_sess, &err) == 0,
		            err);
		REQUIRE(k_sess.tts != nullptr);
		CHECK(k_sess.modality == SessionModality::KokoroTts);
		HipRuntime *kokoro_rt = owner.hip_rt();
		REQUIRE(kokoro_rt != nullptr);
		CHECK(kokoro_rt->ready());
		CHECK(!kokoro_rt->has_memset());

		/* Requesting Whisper (require_memset=true) while active no-memset runtime is
		 * held must fail with -EBUSY and preserve kokoro_rt intact. */
		BootstrappedSpeechSession w_sess_fail;
		std::string werr;
		const int wrc =
			bootstrap_speech_session(w_opts, w_probed, owner, w_sess_fail, &werr);
		CHECK(wrc == -EBUSY);
		CHECK(w_sess_fail.stt == nullptr);
		CHECK_MSG(werr.find("reset()") != std::string::npos, werr);
		REQUIRE(owner.hip_rt() == kokoro_rt);
		CHECK(owner.hip_rt()->ready());

		/* Requesting different hip_lib_path/hsaco_path on active owner also fails with
		 * -EBUSY without destroying kokoro_rt. */
		int busy_rc = 0;
		std::string berr;
		CHECK(owner.ensure_hip_rt(mock_hip_path, elf_hsaco.path, false, &berr, &busy_rc) ==
		      nullptr);
		CHECK(busy_rc == -EBUSY);
		CHECK_MSG(berr.find("reset()") != std::string::npos, berr);
		REQUIRE(owner.hip_rt() == kokoro_rt);
		CHECK(owner.hip_rt()->ready());

		/* After destroying the live borrower and calling reset(), Whisper succeeds on
		 * the memset-capable HIP runtime. */
		k_sess.tts.reset();
		owner.reset();
		CHECK(owner.hip_rt() == nullptr);

		w_opts.hip_lib_path = mock_hip_path;
		BootstrappedSpeechSession w_sess_ok;
		REQUIRE_MSG(bootstrap_speech_session(w_opts, w_probed, owner, w_sess_ok, &err) == 0,
		            err);
		REQUIRE(w_sess_ok.stt != nullptr);
		REQUIRE(owner.hip_rt() != nullptr);
		CHECK(owner.hip_rt()->ready());
		CHECK(owner.hip_rt()->has_memset());
		w_sess_ok.stt.reset();
		owner.reset();
	}

	/* 4. Ready borrowed no-memset HipRuntime* passed directly to bootstrap_speech_session()
	 *    fails with -ENOSYS for Whisper and succeeds for Kokoro. */
	{
		HipRuntime nomem_rt;
		HipRuntimeConfig rcfg{};
		rcfg.lib_path = mock_nomemset_path;
		rcfg.module_path = elf_hsaco.path;
		rcfg.require_memset = false;
		std::string err;
		REQUIRE_MSG(nomem_rt.init(rcfg, &err) == 0, err);
		REQUIRE(nomem_rt.ready());
		CHECK(!nomem_rt.has_memset());

		SessionRuntimeHandles rt{};
		rt.hip_rt = &nomem_rt;

		EngineOptions w_opts;
		w_opts.model_path = whisper_dir.string();
		w_opts.auto_mode = false;
		w_opts.mode = ExecMode::SingleHip;

		ProbedModelSession w_probed;
		REQUIRE_MSG(probe_model_session(w_opts, w_probed, &err) == 0, err);
		BootstrappedSpeechSession w_sess;
		std::string werr;
		CHECK_MSG(bootstrap_speech_session(w_opts, w_probed, rt, w_sess, &werr) ==
		                          -ENOSYS &&
		                  werr.find("hipMemsetAsync") != std::string::npos,
		          werr);
		CHECK(w_sess.stt == nullptr);

		EngineOptions k_opts;
		k_opts.model_path = kokoro_dir.string();
		k_opts.auto_mode = false;
		k_opts.mode = ExecMode::SingleHip;

		ProbedModelSession k_probed;
		REQUIRE_MSG(probe_model_session(k_opts, k_probed, &err) == 0, err);
		BootstrappedSpeechSession k_sess;
		REQUIRE_MSG(bootstrap_speech_session(k_opts, k_probed, rt, k_sess, &err) == 0, err);
		REQUIRE(k_sess.tts != nullptr);
		k_sess.tts.reset();
	}

	/* 5. SessionRuntimeOwner::flush_residency() is safe when null and (under --metal)
	 *    preserves MetalRuntime across SingleMetal dormant unload and reload. */
	{
		SessionRuntimeOwner owner;
		owner.flush_residency();
		CHECK(owner.metal_rt() == nullptr);

		if (run_metal_tests) {
			EngineOptions m_opts;
			m_opts.model_path = whisper_dir.string();
			m_opts.auto_mode = false;
			m_opts.mode = ExecMode::SingleMetal;

			ProbedModelSession w_probed;
			std::string err;
			REQUIRE_MSG(probe_model_session(m_opts, w_probed, &err) == 0, err);

			MetalRuntime *first_mrt = nullptr;
			{
				BootstrappedSpeechSession sess1;
				REQUIRE_MSG(bootstrap_speech_session(m_opts, w_probed, owner, sess1,
				                                     &err) == 0,
				            err);
				REQUIRE(sess1.stt != nullptr);
				first_mrt = owner.metal_rt();
				REQUIRE(first_mrt != nullptr);
				CHECK(first_mrt->ready());
			}

			/* Simulate CinderServer::unload_engine_to_dormant() residency flush. */
			owner.flush_residency();
			REQUIRE(owner.metal_rt() == first_mrt);
			CHECK(owner.metal_rt()->ready());

			{
				BootstrappedSpeechSession sess2;
				REQUIRE_MSG(bootstrap_speech_session(m_opts, w_probed, owner, sess2,
				                                     &err) == 0,
				            err);
				REQUIRE(sess2.stt != nullptr);
				CHECK(owner.metal_rt() == first_mrt);
			}
			owner.flush_residency();
			owner.reset();
			CHECK(owner.metal_rt() == nullptr);
		}
	}
}

void test_bootstrap_speech_session_full_store_and_mode_rejection()
{
	TempDir tmp("full_speech");
	REQUIRE(!tmp.path.empty());
	write_full_whisper_fixture(tmp.path);

	EngineOptions base_opts;
	base_opts.model_path = tmp.path.string();
	base_opts.auto_mode = false;
	base_opts.mode = ExecMode::SingleCpu;

	ProbedModelSession probed;
	std::string err;
	REQUIRE_MSG(probe_model_session(base_opts, probed, &err) == 0, err);
	CHECK(probed.modality == SessionModality::Whisper);
	REQUIRE(probed.store != nullptr);

	/* Verify probe_model_session preserves Metadata mode (-EPERM on materialization). */
	const TensorView *tv = probed.store->find_tensor("whisper.encoder.conv1.weight");
	REQUIRE(tv != nullptr);
	{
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
	REQUIRE_MSG(bootstrap_speech_session(base_opts, probed, rt, sess, &err) == 0, err);
	CHECK(!sess.usage_error);
	CHECK(sess.modality == SessionModality::Whisper);
	CHECK(sess.resolved_mode == ExecMode::SingleCpu);
	REQUIRE(sess.stt != nullptr);
	CHECK(sess.tts == nullptr);
	CHECK(std::string(sess.stt->arch_name()) == "whisper");
	CHECK(std::string(sess.stt->backend_name()) == "cpu");
	CHECK(sess.cfg.whisper.d_model == 16u);

	/* Single-HIP propagates SessionRuntimeHandles.hip_lib_path end-to-end through
	 * bootstrap_speech_session() without env vars. */
	{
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
		CHECK(bootstrap_orpheus_tts_session(base_opts, probed, std::string(), dummy_llm, rt,
		                                    osess, &oerr) == -EINVAL);
		CHECK(!oerr.empty());
		CHECK(osess.tts == nullptr);

		oerr.clear();
		CHECK(bootstrap_orpheus_tts_session(base_opts, probed, "/tmp/snac_pre_resolved",
		                                    dummy_llm, rt, osess, &oerr) == -EINVAL);
		CHECK(!oerr.empty());
		CHECK(osess.tts == nullptr);
	}
}

std::string resolve_default_mock_hip_path()
{
	if (::access("./build/asan/test_mock_hip.dylib", R_OK) == 0)
		return "./build/asan/test_mock_hip.dylib";
	return "./build/test_mock_hip.dylib";
}

std::string resolve_default_mock_nomemset_path()
{
	if (::access("./build/asan/test_mock_hip_nomemset.dylib", R_OK) == 0)
		return "./build/asan/test_mock_hip_nomemset.dylib";
	return "./build/test_mock_hip_nomemset.dylib";
}

} /* namespace */

int main(int argc, char **argv)
{
	bool run_metal_tests = false;
	std::vector<std::string> pos_args;
	for (int i = 1; i < argc; ++i) {
		if (std::string(argv[i]) == "--metal")
			run_metal_tests = true;
		else
			pos_args.emplace_back(argv[i]);
	}
	const std::string mock_hip_path =
		(!pos_args.empty()) ? pos_args[0] : resolve_default_mock_hip_path();
	const std::string mock_nomemset_path =
		(pos_args.size() > 1u) ? pos_args[1] : resolve_default_mock_nomemset_path();

	test_probe_stt_and_early_tts_override_rejection();
	test_resolve_single_device_modality_mode();
	test_evaluate_model_fit_plan_llm();
	test_session_backend_factories();
	test_speech_factory_propagates_hip_lib_and_hsaco(mock_hip_path, mock_nomemset_path);
	test_bootstrap_speech_session_modality_mismatch();
	test_session_runtime_owner_and_kokoro_hip_bootstrap(mock_hip_path, mock_nomemset_path,
	                                                    run_metal_tests);
	test_bootstrap_speech_session_full_store_and_mode_rejection();
	if (g_fails != 0) {
		std::fprintf(stderr, "[FAIL] test_model_session_bootstrap: %d failure(s)\n",
		             g_fails);
		return 1;
	}
	std::printf("[PASS] test_model_session_bootstrap\n");
	return 0;
}
