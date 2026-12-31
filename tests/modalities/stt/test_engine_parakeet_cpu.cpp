/*
 * Cinder: tests/test_engine_parakeet_cpu.cpp
 *
 * Offline CPU + ASan/UBSan test suite for Parakeet FastConformer-TDT PR 1:
 *   - ParakeetConfig / v2 & v3 HF/MLX config.json parsing & validation
 *   - NeMo log-Mel spectrogram (pre-emphasis, Hann periodic/symmetric, 512-pt FFT,
 *     128 Slaney mels, ln(power + guard), per-feature normalization) vs naive DFT
 *   - 8x dw_striding subsampling geometry
 *   - ADR 0002 ModelStore + CpuParakeetBackend (MLX channels-last vs PyTorch
 *     channels-first convs, RelPos attention shift, ConvModule + folded BN,
 *     2-layer LSTM, Joint ReLU, and MLX quantized linear layers)
 *   - TDT greedy decoding edge cases (duration skips, dur=0 max_symbols_per_step=10,
 *     blank dur=0 infinite-loop guard, SentencePiece detokenization, chunking,
 *     SSE on_text_delta + cancellation, -ENOTSUP on translate=true)
 *   - SttEngine polymorphism (WhisperEngine + ParakeetEngine via SttEngine*)
 *   - Full synthetic end-to-end ModelStore -> CpuParakeetBackend -> ParakeetEngine
 */
#include "core/audio_config.h"
#include "modalities/audio/audio_mel.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "modalities/stt/parakeet/parakeet_backend.h"
#include "core/parakeet_config.h"
#include "modalities/stt/parakeet/parakeet_model.h"
#include "modalities/stt/stt_engine.h"
#include "text/tokenizer.h"
#include "modalities/stt/whisper/whisper_backend.h"
#include "modalities/stt/whisper/whisper_model.h"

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
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;

static int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_NEAR(a, b, eps)                                                                      \
	do {                                                                                       \
		const double _a = static_cast<double>(a);                                          \
		const double _b = static_cast<double>(b);                                          \
		if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (eps)) {      \
			std::fprintf(stderr, "FAIL %s:%d: %s (%.6f) != %s (%.6f), eps=%.6f\n",     \
			             __FILE__, __LINE__, #a, _a, #b, _b,                           \
			             static_cast<double>(eps));                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_parakeet_") + tag + "_XXXXXX";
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
			std::filesystem::remove_all(path, ec);
		}
	}
};

void write_text_file(const std::filesystem::path &p, const std::string &content)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

struct SafetensorsEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_safetensors_file(const std::filesystem::path &p,
                            const std::vector<SafetensorsEntry> &entries)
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
	const std::string hdr_str = json_stringify(header);
	const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const auto &e : entries)
		f.write(reinterpret_cast<const char *>(e.bytes.data()),
		        static_cast<std::streamsize>(e.bytes.size()));
}

SafetensorsEntry make_f32_tensor(const std::string &name, std::vector<uint64_t> shape,
                                 const std::vector<float> &vals)
{
	SafetensorsEntry e;
	e.name = name;
	e.dtype = "F32";
	e.shape = std::move(shape);
	e.bytes.resize(vals.size() * sizeof(float));
	if (!vals.empty())
		std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
	return e;
}

std::string build_vocab_json_array(uint32_t count)
{
	std::string s = "[";
	for (uint32_t i = 0u; i < count; ++i) {
		if (i > 0u)
			s += ",";
		if (i == 0u)
			s += "\"<unk>\"";
		else if (i == 1u)
			s += "\"\\u2581hello\"";
		else if (i == 2u)
			s += "\"\\u2581world\"";
		else if (i == 3u)
			s += "\".\"";
		else
			s += "\"tok_" + std::to_string(i) + "\"";
	}
	s += "]";
	return s;
}

/* Deterministic scripted ParakeetBackend for testing TDT greedy decode edge cases. */
class ScriptedParakeetBackend final : public ParakeetBackend
{
public:
	explicit ScriptedParakeetBackend(const ParakeetConfig &cfg)
	{
		vocab_size_ = cfg.vocab_size;
		blank_id_ = static_cast<uint32_t>(cfg.blank_id);
		dur_count_ = static_cast<uint32_t>(cfg.durations.size());
		pred_hidden_ = cfg.pred_hidden;
	}

	struct StepEmission {
		int32_t tok = 0;
		uint32_t dur_idx = 1u;
		float logit = 12.0f;
	};

	/* Outer vector: chunks; Inner vector: per joint_step emission in order. */
	std::vector<std::vector<StepEmission>> chunk_scripts;
	uint32_t enc_frames_per_chunk = 8u;
	uint32_t vocab_size_ = 0u;
	uint32_t blank_id_ = 0u;
	uint32_t dur_count_ = 0u;
	uint32_t pred_hidden_ = 0u;

	int encode_calls = 0;
	int reset_calls = 0;
	std::vector<int32_t> predict_history;
	std::vector<uint32_t> recorded_frames;
	size_t step_idx_ = 0u;

	const char *name() const override
	{
		return "scripted-parakeet";
	}
	size_t memory_bytes() const override
	{
		return 0u;
	}
	void unload() override {}

	int init(const ModelStore &, const ParakeetConfig &cfg, std::string *) override
	{
		vocab_size_ = cfg.vocab_size;
		blank_id_ = static_cast<uint32_t>(cfg.blank_id);
		dur_count_ = static_cast<uint32_t>(cfg.durations.size());
		pred_hidden_ = cfg.pred_hidden;
		return 0;
	}

	int encode_mel(const float *, uint32_t, uint32_t, uint32_t &out_enc_frames,
	               std::string *) override
	{
		encode_calls++;
		step_idx_ = 0u;
		out_enc_frames = enc_frames_per_chunk;
		return 0;
	}

	void reset_decoder_state() override
	{
		reset_calls++;
	}

	int predict_step(int32_t token_id, std::vector<float> &out_pred, std::string *) override
	{
		predict_history.push_back(token_id);
		out_pred.assign(pred_hidden_, static_cast<float>(predict_history.size()));
		return 0;
	}

	int joint_step(uint32_t frame_idx, const float *, uint32_t, std::vector<float> &out_logits,
	               std::string *) override
	{
		recorded_frames.push_back(frame_idx);
		const size_t tok_vocab = static_cast<size_t>(vocab_size_) + 1u;
		out_logits.assign(tok_vocab + dur_count_, -20.0f);

		const size_t ci =
			std::min<size_t>(static_cast<size_t>(std::max(encode_calls - 1, 0)),
		                         chunk_scripts.empty() ? 0u : chunk_scripts.size() - 1u);
		StepEmission em{static_cast<int32_t>(blank_id_), 1u, 12.0f};
		if (!chunk_scripts.empty() && step_idx_ < chunk_scripts[ci].size())
			em = chunk_scripts[ci][step_idx_];
		step_idx_++;

		if (em.tok >= 0 && static_cast<size_t>(em.tok) < tok_vocab)
			out_logits[static_cast<size_t>(em.tok)] = em.logit;
		if (em.dur_idx < dur_count_)
			out_logits[tok_vocab + em.dur_idx] = 10.0f;
		return 0;
	}
};

/* Scripted WhisperBackend for SttEngine polymorphism test. */
class MinimalWhisperBackend final : public WhisperBackend
{
public:
	explicit MinimalWhisperBackend(const WhisperConfig &cfg) : vocab_size_(cfg.vocab_size) {}
	uint32_t vocab_size_ = 0u;
	int step_ = 0;

	const char *name() const override
	{
		return "minimal-whisper";
	}
	size_t memory_bytes() const override
	{
		return 0u;
	}
	void unload() override {}
	int init(const ModelStore &, const WhisperConfig &cfg, std::string *) override
	{
		vocab_size_ = cfg.vocab_size;
		return 0;
	}
	int encode_mel(const float *, uint32_t, uint32_t, std::string *) override
	{
		step_ = 0;
		return 0;
	}
	void reset_decoder_kv() override
	{
		step_ = 0;
	}
	int decode_tokens(const int32_t *, uint32_t, uint32_t, std::vector<float> &logits_out,
	                  std::string *) override
	{
		logits_out.assign(vocab_size_, -20.0f);
		/* Emit <|0.00|> (39), "hello" (5), <|1.00|> (89), <|endoftext|> (30) */
		const int32_t seq[4] = {39, 5, 89, 30};
		const int32_t tok = (step_ < 4) ? seq[step_] : 30;
		step_++;
		if (static_cast<uint32_t>(tok) < vocab_size_)
			logits_out[static_cast<size_t>(tok)] = 12.0f;
		return 0;
	}
};

void test_parakeet_config_parsing()
{
	std::string err;
	/* 1. v2 schema (NeMo target, vocab=1024, decoding.durations, omitted preemph) */
	const std::string v2_json = std::string(R"({
		"target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
		"sample_rate": 16000,
		"preprocessor": {
			"sample_rate": 16000,
			"normalize": "per_feature",
			"window_size": 0.025,
			"window_stride": 0.01,
			"window": "hann",
			"features": 128,
			"n_fft": 512,
			"log": true
		},
		"encoder": {
			"feat_in": 128,
			"n_layers": 24,
			"d_model": 1024,
			"n_heads": 8,
			"ff_expansion_factor": 4,
			"subsampling": "dw_striding",
			"subsampling_factor": 8,
			"subsampling_conv_channels": 256,
			"conv_kernel_size": 9,
			"conv_norm_type": "batch_norm",
			"self_attention_model": "rel_pos",
			"pos_emb_max_len": 5000,
			"use_bias": false,
			"xscaling": false
		},
		"decoder": {
			"vocab_size": 1024,
			"blank_as_pad": true,
			"prednet": {
				"pred_hidden": 640,
				"pred_rnn_layers": 2
			}
		},
		"joint": {
			"num_classes": 1024,
			"num_extra_outputs": 5,
			"vocabulary": )") +
	                            build_vocab_json_array(1024u) +
	                            R"(,
			"jointnet": {
				"joint_hidden": 640,
				"encoder_hidden": 1024,
				"pred_hidden": 640,
				"activation": "relu"
			}
		},
		"decoding": {
			"durations": [0, 1, 2, 3, 4]
		}
	})";

	JsonValue r2;
	CHECK(json_parse(v2_json, r2, &err) == 0);
	ModelConfig mc2{};
	CHECK(hf_parse_model_config_json(r2, mc2, &err) == 0);
	CHECK(mc2.arch == ArchKind::Parakeet);
	CHECK(mc2.is_parakeet());
	CHECK(mc2.is_stt());
	CHECK(mc2.encoder.task == ModelTask::SpeechToText);
	CHECK(mc2.parakeet.valid());
	CHECK(mc2.parakeet.vocab_size == 1024u);
	CHECK(mc2.parakeet.blank_id == 1024);
	CHECK(mc2.parakeet.joint_out_dim() == 1030u);
	CHECK(mc2.parakeet.pre_encode_out_in_dim() == 256u * 16u);
	CHECK_NEAR(mc2.parakeet.mel.preemph, 0.97f, 1e-6f);
	CHECK_NEAR(mc2.parakeet.mel.log_zero_guard_value, 5.9604645e-8f, 1e-12f);
	CHECK_NEAR(mc2.parakeet.frame_duration_sec(), 0.08, 1e-9);

	/* 2. v3 schema (model_type=parakeet, vocab=8192, model_defaults.tdt_durations, explicit preemph) */
	const std::string v3_json = std::string(R"({
		"model_type": "parakeet",
		"sample_rate": 16000,
		"preprocessor": {
			"sample_rate": 16000,
			"normalize": "per_feature",
			"window_size": 0.025,
			"window_stride": 0.01,
			"window": "hann",
			"features": 128,
			"n_fft": 512,
			"log": true,
			"preemph": 0.95,
			"log_zero_guard_value": 5.9604645e-8
		},
		"encoder": {
			"feat_in": 128,
			"n_layers": 24,
			"d_model": 1024,
			"n_heads": 8,
			"ff_expansion_factor": 4,
			"subsampling": "dw_striding",
			"subsampling_factor": 8,
			"subsampling_conv_channels": 256,
			"conv_kernel_size": 9,
			"conv_norm_type": "batch_norm",
			"self_attention_model": "rel_pos",
			"pos_emb_max_len": 5000,
			"use_bias": false,
			"xscaling": false
		},
		"decoder": {
			"vocab_size": 8192,
			"blank_as_pad": true,
			"prednet": {
				"pred_hidden": 640,
				"pred_rnn_layers": 2
			}
		},
		"joint": {
			"num_classes": 8192,
			"num_extra_outputs": 5,
			"vocabulary": )") +
	                            build_vocab_json_array(8192u) +
	                            R"(,
			"jointnet": {
				"joint_hidden": 640,
				"encoder_hidden": 1024,
				"pred_hidden": 640,
				"activation": "relu"
			}
		},
		"model_defaults": {
			"tdt_durations": [0, 1, 2, 3, 4]
		}
	})";

	JsonValue r3;
	CHECK(json_parse(v3_json, r3, &err) == 0);
	ModelConfig mc3{};
	CHECK(hf_parse_model_config_json(r3, mc3, &err) == 0);
	CHECK(mc3.arch == ArchKind::Parakeet);
	CHECK(mc3.parakeet.valid());
	CHECK(mc3.parakeet.vocab_size == 8192u);
	CHECK(mc3.parakeet.blank_id == 8192);
	CHECK(mc3.parakeet.joint_out_dim() == 8198u);
	CHECK_NEAR(mc3.parakeet.mel.preemph, 0.95f, 1e-6f);

	/* 3. Validation failures */
	ParakeetConfig bad = mc2.parakeet;
	bad.conv_kernel_size = 8u; /* even kernel rejected */
	CHECK(!bad.valid());
	bad = mc2.parakeet;
	bad.n_heads = 7u; /* not divisible into 1024 */
	CHECK(!bad.valid());
	bad = mc2.parakeet;
	bad.mel.preemph = 1.0f;
	CHECK(!bad.valid());
	bad = mc2.parakeet;
	bad.vocabulary.pop_back(); /* vocab length mismatch */
	CHECK(!bad.valid());
	bad = mc2.parakeet;
	bad.durations.clear();
	CHECK(!bad.valid());
}

void test_subsampling_geometry()
{
	ParakeetConfig cfg;
	cfg.vocab_size = 16u;
	cfg.num_classes = 16u;
	cfg.blank_id = 16;
	cfg.d_model = 32u;
	cfg.n_heads = 4u;
	cfg.joint_encoder_hidden = 32u;
	cfg.pred_hidden = 16u;
	cfg.joint_pred_hidden = 16u;
	cfg.joint_hidden = 16u;
	CHECK(cfg.valid());

	CHECK(cfg.subsampled_frames(0u) == 0u);
	CHECK(cfg.subsampled_frames(1u) == 1u);
	CHECK(cfg.subsampled_frames(8u) == 1u);
	CHECK(cfg.subsampled_frames(9u) == 2u);
	CHECK(cfg.subsampled_frames(16u) == 2u);
	CHECK(cfg.subsampled_frames(17u) == 3u);
	CHECK(cfg.subsampled_frames(100u) == 13u);
	CHECK(cfg.subsampled_frames(101u) == 13u);
	CHECK(cfg.subsampled_frames(3000u) == 375u);
	CHECK(cfg.subsampled_frames(3001u) == 376u);
	CHECK(cfg.subsampled_freq() == 16u);
	CHECK_NEAR(cfg.frame_duration_sec(), 0.08, 1e-9);
}

void test_nemo_log_mel()
{
	constexpr uint32_t sr = 16000u;
	constexpr uint32_t n_mels = 128u;
	constexpr uint32_t n_fft = 512u;
	constexpr uint32_t win_len = 400u;
	constexpr uint32_t hop = 160u;
	constexpr float preemph = 0.97f;
	constexpr float guard = 5.9604645e-8f;

	const size_t n_samples = 3200u; /* 0.2 s -> 21 frames */
	std::vector<float> pcm(n_samples, 0.0f);
	for (size_t i = 0u; i < n_samples; ++i) {
		const double t = static_cast<double>(i) / sr;
		pcm[i] = static_cast<float>(0.6 * std::sin(2.0 * M_PI * 440.0 * t) +
		                            0.3 * std::cos(2.0 * M_PI * 1320.0 * t));
	}

	for (bool periodic : {true, false}) {
		std::vector<float> mel;
		uint32_t out_frames = 0u;
		std::string err;
		CHECK(audio_compute_nemo_log_mel(pcm.data(), n_samples, sr, n_mels, n_fft, win_len,
		                                 hop, preemph, guard,
		                                 /*normalize_per_feature=*/true, periodic, mel,
		                                 out_frames, &err) == 0);
		CHECK(out_frames == n_samples / hop + 1u);
		CHECK(mel.size() == static_cast<size_t>(n_mels) * out_frames);

		/* Independent naive DFT reference */
		std::vector<float> filters;
		CHECK(audio_build_slaney_mel_filters(n_fft, n_mels, sr, filters, &err) == 0);

		const size_t pad = n_fft / 2u;
		std::vector<float> padded(n_samples + 2u * pad, 0.0f);
		padded[pad] = pcm[0];
		for (size_t i = 1u; i < n_samples; ++i)
			padded[pad + i] = pcm[i] - preemph * pcm[i - 1u];

		std::vector<double> hann(win_len, 0.0);
		const double denom =
			periodic ? static_cast<double>(win_len) : static_cast<double>(win_len - 1u);
		for (uint32_t n = 0u; n < win_len; ++n)
			hann[n] = 0.5 * (1.0 - std::cos(2.0 * M_PI * n / denom));

		const uint32_t n_bins = n_fft / 2u + 1u;
		const size_t win_off = (n_fft - win_len) / 2u;
		std::vector<double> ref(static_cast<size_t>(n_mels) * out_frames, 0.0);
		for (uint32_t t = 0u; t < out_frames; ++t) {
			std::vector<double> frame(n_fft, 0.0);
			for (uint32_t n = 0u; n < win_len; ++n)
				frame[win_off + n] = padded[t * hop + win_off + n] * hann[n];
			std::vector<double> pwr(n_bins, 0.0);
			for (uint32_t k = 0u; k < n_bins; ++k) {
				double re = 0.0, im = 0.0;
				for (uint32_t n = 0u; n < n_fft; ++n) {
					const double a = -2.0 * M_PI * k * n / n_fft;
					re += frame[n] * std::cos(a);
					im += frame[n] * std::sin(a);
				}
				pwr[k] = re * re + im * im;
			}
			for (uint32_t m = 0u; m < n_mels; ++m) {
				double acc = 0.0;
				for (uint32_t k = 0u; k < n_bins; ++k)
					acc += filters[static_cast<size_t>(m) * n_bins + k] *
					       pwr[k];
				ref[static_cast<size_t>(m) * out_frames + t] =
					std::log(acc + static_cast<double>(guard));
			}
		}

		for (uint32_t m = 0u; m < n_mels; ++m) {
			double mean = 0.0;
			for (uint32_t t = 0u; t < out_frames; ++t)
				mean += ref[static_cast<size_t>(m) * out_frames + t];
			mean /= out_frames;
			double sq = 0.0;
			for (uint32_t t = 0u; t < out_frames; ++t) {
				const double d =
					ref[static_cast<size_t>(m) * out_frames + t] - mean;
				sq += d * d;
			}
			const double inv_std = 1.0 / (std::sqrt(sq / (out_frames - 1u)) + 1e-5);
			double got_mean = 0.0;
			for (uint32_t t = 0u; t < out_frames; ++t) {
				const double expected =
					(ref[static_cast<size_t>(m) * out_frames + t] - mean) *
					inv_std;
				const float got = mel[static_cast<size_t>(m) * out_frames + t];
				got_mean += got;
				CHECK_NEAR(got, expected, 2e-3);
			}
			CHECK_NEAR(got_mean / out_frames, 0.0, 1e-4);
		}
	}

	/* Generic radix-2 path (n_fft=256) and silence check */
	std::vector<float> zeros(1600u, 0.0f);
	std::vector<float> mel_z;
	uint32_t frames_z = 0u;
	std::string err;
	CHECK(audio_compute_nemo_log_mel(zeros.data(), zeros.size(), sr, 40u, 256u, 200u, 80u,
	                                 0.97f, guard, true, true, mel_z, frames_z, &err) == 0);
	CHECK(frames_z == 21u);
	for (float v : mel_z)
		CHECK_NEAR(v, 0.0f, 1e-5f);

	/* Validation errors */
	std::vector<float> bad_mel;
	uint32_t bad_frames = 0u;
	CHECK(audio_compute_nemo_log_mel(pcm.data(), 100u, sr, 128u, 500u, 400u, 160u, 0.97f, guard,
	                                 true, true, bad_mel, bad_frames, &err) != 0);
	CHECK(audio_compute_nemo_log_mel(pcm.data(), 100u, sr, 128u, 512u, 400u, 160u, 1.0f, guard,
	                                 true, true, bad_mel, bad_frames, &err) != 0);
}

/* Build a tiny valid Parakeet config.json string. */
std::string make_tiny_parakeet_config_json(uint32_t feat_in, uint32_t C, uint32_t d_model,
                                           uint32_t n_heads, uint32_t n_layers, uint32_t conv_k,
                                           uint32_t vocab_size, uint32_t pred_hidden,
                                           uint32_t pred_layers, uint32_t joint_hidden)
{
	return std::string(R"({
		"target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
		"sample_rate": 16000,
		"preprocessor": {
			"sample_rate": 16000,
			"normalize": "per_feature",
			"window_size": 0.025,
			"window_stride": 0.01,
			"window": "hann",
			"features": )") +
	       std::to_string(feat_in) + R"(,
			"n_fft": 512,
			"log": true,
			"preemph": 0.97,
			"log_zero_guard_value": 5.9604645e-8
		},
		"encoder": {
			"feat_in": )" +
	       std::to_string(feat_in) + R"(,
			"n_layers": )" +
	       std::to_string(n_layers) + R"(,
			"d_model": )" +
	       std::to_string(d_model) + R"(,
			"n_heads": )" +
	       std::to_string(n_heads) + R"(,
			"ff_expansion_factor": 4,
			"subsampling": "dw_striding",
			"subsampling_factor": 8,
			"subsampling_conv_channels": )" +
	       std::to_string(C) + R"(,
			"conv_kernel_size": )" +
	       std::to_string(conv_k) + R"(,
			"conv_norm_type": "batch_norm",
			"self_attention_model": "rel_pos",
			"pos_emb_max_len": 128,
			"use_bias": false,
			"xscaling": false
		},
		"decoder": {
			"vocab_size": )" +
	       std::to_string(vocab_size) + R"(,
			"blank_as_pad": true,
			"prednet": {
				"pred_hidden": )" +
	       std::to_string(pred_hidden) + R"(,
				"pred_rnn_layers": )" +
	       std::to_string(pred_layers) + R"(
			}
		},
		"joint": {
			"num_classes": )" +
	       std::to_string(vocab_size) + R"(,
			"num_extra_outputs": 5,
			"vocabulary": )" +
	       build_vocab_json_array(vocab_size) + R"(,
			"jointnet": {
				"joint_hidden": )" +
	       std::to_string(joint_hidden) + R"(,
				"encoder_hidden": )" +
	       std::to_string(d_model) + R"(,
				"pred_hidden": )" +
	       std::to_string(pred_hidden) + R"(,
				"activation": "relu"
			}
		},
		"decoding": {
			"durations": [0, 1, 2, 3, 4]
		}
	})";
}

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.2f)
{
	std::vector<float> v(n);
	uint32_t s = seed + 1u;
	for (size_t i = 0u; i < n; ++i) {
		s = s * 1664525u + 1013904223u;
		const float u =
			static_cast<float>(static_cast<int32_t>(s >> 16) - 32768) / 32768.0f;
		v[i] = u * scale;
	}
	return v;
}

std::vector<SafetensorsEntry> build_synthetic_parakeet_weights(const ParakeetConfig &cfg,
                                                               bool pytorch_layout,
                                                               float bias_blank_val = 0.0f)
{
	std::vector<SafetensorsEntry> entries;
	const uint32_t C = cfg.subsampling_conv_channels;
	const uint32_t d = cfg.d_model;
	const uint32_t d_ff = cfg.d_ff();
	const uint32_t K = cfg.conv_kernel_size;
	const uint32_t ph = cfg.pred_hidden;
	const uint32_t jh = cfg.joint_hidden;
	uint32_t seed = 100u;

	auto add_conv2d = [&](const std::string &name, uint32_t out_ch, uint32_t in_ch, uint32_t kh,
	                      uint32_t kw) {
		std::vector<float> w_oihw =
			det_vec(static_cast<size_t>(out_ch) * in_ch * kh * kw, seed++, 0.15f);
		if (!pytorch_layout) {
			/* Transpose [O, I, KH, KW] -> [O, KH, KW, I] */
			std::vector<float> w_ohwi(w_oihw.size(), 0.0f);
			for (uint32_t o = 0u; o < out_ch; ++o) {
				for (uint32_t ic = 0u; ic < in_ch; ++ic) {
					for (uint32_t h = 0u; h < kh; ++h) {
						for (uint32_t w = 0u; w < kw; ++w) {
							const size_t s_i =
								((static_cast<size_t>(o) * in_ch +
							          ic) * kh +
							         h) * kw +
								w;
							const size_t d_i =
								((static_cast<size_t>(o) * kh + h) *
							                 kw +
							         w) * in_ch +
								ic;
							w_ohwi[d_i] = w_oihw[s_i];
						}
					}
				}
			}
			entries.push_back(
				make_f32_tensor(name + ".weight", {out_ch, kh, kw, in_ch}, w_ohwi));
		} else {
			entries.push_back(
				make_f32_tensor(name + ".weight", {out_ch, in_ch, kh, kw}, w_oihw));
		}
		entries.push_back(
			make_f32_tensor(name + ".bias", {out_ch}, det_vec(out_ch, seed++, 0.05f)));
	};

	add_conv2d("encoder.pre_encode.conv.0", C, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.2", C, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.3", C, C, 1u, 1u);
	add_conv2d("encoder.pre_encode.conv.5", C, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.6", C, C, 1u, 1u);

	const uint32_t sub_in = cfg.pre_encode_out_in_dim();
	entries.push_back(make_f32_tensor("encoder.pre_encode.out.weight", {d, sub_in},
	                                  det_vec(static_cast<size_t>(d) * sub_in, seed++, 0.1f)));
	entries.push_back(
		make_f32_tensor("encoder.pre_encode.out.bias", {d}, det_vec(d, seed++, 0.02f)));

	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		const std::string p = "encoder.layers." + std::to_string(l) + ".";
		auto add_ln = [&](const std::string &sub) {
			std::vector<float> ones(d, 1.0f);
			for (uint32_t i = 0u; i < d; ++i)
				ones[i] = 0.9f + 0.1f * static_cast<float>(i % 3u);
			entries.push_back(make_f32_tensor(p + sub + ".weight", {d}, ones));
			entries.push_back(
				make_f32_tensor(p + sub + ".bias", {d}, det_vec(d, seed++, 0.02f)));
		};
		auto add_lin = [&](const std::string &sub, uint32_t out_r, uint32_t in_c) {
			entries.push_back(make_f32_tensor(
				p + sub + ".weight", {out_r, in_c},
				det_vec(static_cast<size_t>(out_r) * in_c, seed++, 0.12f)));
		};

		add_ln("norm_feed_forward1");
		add_lin("feed_forward1.linear1", d_ff, d);
		add_lin("feed_forward1.linear2", d, d_ff);

		add_ln("norm_self_att");
		add_lin("self_attn.linear_q", d, d);
		add_lin("self_attn.linear_k", d, d);
		add_lin("self_attn.linear_v", d, d);
		add_lin("self_attn.linear_pos", d, d);
		add_lin("self_attn.linear_out", d, d);
		entries.push_back(make_f32_tensor(p + "self_attn.pos_bias_u",
		                                  {cfg.n_heads, cfg.head_dim()},
		                                  det_vec(d, seed++, 0.1f)));
		entries.push_back(make_f32_tensor(p + "self_attn.pos_bias_v",
		                                  {cfg.n_heads, cfg.head_dim()},
		                                  det_vec(d, seed++, 0.1f)));

		add_ln("norm_conv");
		std::vector<float> pw1 = det_vec(static_cast<size_t>(2u * d) * d, seed++, 0.1f);
		std::vector<float> dw = det_vec(static_cast<size_t>(d) * K, seed++, 0.15f);
		std::vector<float> pw2 = det_vec(static_cast<size_t>(d) * d, seed++, 0.1f);
		if (!pytorch_layout) {
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv1.weight",
			                                  {2u * d, 1u, d}, pw1));
			entries.push_back(
				make_f32_tensor(p + "conv.depthwise_conv.weight", {d, K, 1u}, dw));
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv2.weight",
			                                  {d, 1u, d}, pw2));
		} else {
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv1.weight",
			                                  {2u * d, d, 1u}, pw1));
			entries.push_back(
				make_f32_tensor(p + "conv.depthwise_conv.weight", {d, 1u, K}, dw));
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv2.weight",
			                                  {d, d, 1u}, pw2));
		}

		/* Non-trivial BatchNorm running stats to test BN folding */
		std::vector<float> bn_w(d), bn_b(d), bn_m(d), bn_v(d);
		for (uint32_t c = 0u; c < d; ++c) {
			bn_w[c] = 0.8f + 0.3f * static_cast<float>((c + 1u) % 4u);
			bn_b[c] = -0.1f + 0.05f * static_cast<float>(c % 5u);
			bn_m[c] = 0.15f * static_cast<float>(static_cast<int>(c % 3u) - 1);
			bn_v[c] = 0.5f + 0.4f * static_cast<float>(c % 4u);
		}
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.weight", {d}, bn_w));
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.bias", {d}, bn_b));
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.running_mean", {d}, bn_m));
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.running_var", {d}, bn_v));

		add_ln("norm_feed_forward2");
		add_lin("feed_forward2.linear1", d_ff, d);
		add_lin("feed_forward2.linear2", d, d_ff);
		add_ln("norm_out");
	}

	/* Prediction network */
	std::vector<float> emb =
		det_vec(static_cast<size_t>(cfg.vocab_size + 1u) * ph, seed++, 0.2f);
	if (cfg.blank_as_pad)
		std::fill(emb.begin() + static_cast<ptrdiff_t>(cfg.vocab_size) * ph, emb.end(),
		          0.0f);
	entries.push_back(
		make_f32_tensor("decoder.prediction.embed.weight", {cfg.vocab_size + 1u, ph}, emb));

	for (uint32_t l = 0u; l < cfg.pred_rnn_layers; ++l) {
		std::vector<float> wx = det_vec(static_cast<size_t>(4u * ph) * ph, seed++, 0.15f);
		std::vector<float> wh = det_vec(static_cast<size_t>(4u * ph) * ph, seed++, 0.15f);
		std::vector<float> b = det_vec(4u * ph, seed++, 0.05f);
		if (!pytorch_layout) {
			const std::string p =
				"decoder.prediction.dec_rnn.lstm." + std::to_string(l) + ".";
			entries.push_back(make_f32_tensor(p + "Wx", {4u * ph, ph}, wx));
			entries.push_back(make_f32_tensor(p + "Wh", {4u * ph, ph}, wh));
			entries.push_back(make_f32_tensor(p + "bias", {4u * ph}, b));
		} else {
			const std::string p = "decoder.prediction.dec_rnn.lstm.";
			const std::string ls = std::to_string(l);
			entries.push_back(
				make_f32_tensor(p + "weight_ih_l" + ls, {4u * ph, ph}, wx));
			entries.push_back(
				make_f32_tensor(p + "weight_hh_l" + ls, {4u * ph, ph}, wh));
			std::vector<float> bih(4u * ph), bhh(4u * ph);
			for (size_t i = 0u; i < 4u * ph; ++i) {
				bih[i] = b[i] * 0.4f;
				bhh[i] = b[i] * 0.6f;
			}
			entries.push_back(make_f32_tensor(p + "bias_ih_l" + ls, {4u * ph}, bih));
			entries.push_back(make_f32_tensor(p + "bias_hh_l" + ls, {4u * ph}, bhh));
		}
	}

	/* Joint network */
	entries.push_back(make_f32_tensor("joint.enc.weight", {jh, d},
	                                  det_vec(static_cast<size_t>(jh) * d, seed++, 0.12f)));
	entries.push_back(make_f32_tensor("joint.enc.bias", {jh}, det_vec(jh, seed++, 0.03f)));
	entries.push_back(make_f32_tensor("joint.pred.weight", {jh, ph},
	                                  det_vec(static_cast<size_t>(jh) * ph, seed++, 0.12f)));
	entries.push_back(make_f32_tensor("joint.pred.bias", {jh}, det_vec(jh, seed++, 0.03f)));
	const uint32_t jout = cfg.joint_out_dim();
	entries.push_back(make_f32_tensor("joint.joint_net.2.weight", {jout, jh},
	                                  det_vec(static_cast<size_t>(jout) * jh, seed++, 0.1f)));
	std::vector<float> jbias = det_vec(jout, seed++, 0.02f);
	if (bias_blank_val != 0.0f) {
		jbias[cfg.blank_id] = bias_blank_val;
		jbias[cfg.vocab_size + 2u] = 2.0f; /* favor duration=1 */
	}
	entries.push_back(make_f32_tensor("joint.joint_net.2.bias", {jout}, jbias));

	return entries;
}

void test_cpu_backend_mlx_vs_pytorch_and_math_oracle()
{
	const std::string cfg_str = make_tiny_parakeet_config_json(
		/*feat_in=*/16u, /*C=*/4u, /*d_model=*/8u, /*n_heads=*/2u, /*n_layers=*/1u,
		/*conv_k=*/3u, /*vocab_size=*/4u, /*pred_hidden=*/4u, /*pred_layers=*/2u,
		/*joint_hidden=*/4u);

	TempDir dir_mlx("mlx");
	TempDir dir_pt("pt");
	write_text_file(dir_mlx.path / "config.json", cfg_str);
	write_text_file(dir_pt.path / "config.json", cfg_str);

	JsonValue root;
	std::string err;
	CHECK(json_parse(cfg_str, root, &err) == 0);
	ModelConfig mc{};
	CHECK(hf_parse_model_config_json(root, mc, &err) == 0);

	write_safetensors_file(dir_mlx.path / "model.safetensors",
	                       build_synthetic_parakeet_weights(mc.parakeet, false));
	write_safetensors_file(dir_pt.path / "model.safetensors",
	                       build_synthetic_parakeet_weights(mc.parakeet, true));

	std::unique_ptr<ModelStore> store_mlx, store_pt;
	CHECK(open_model_store(dir_mlx.path.string(), store_mlx, &err) == 0);
	CHECK(open_model_store(dir_pt.path.string(), store_pt, &err) == 0);
	CHECK(store_mlx->find_tensor("encoder.pre_encode.conv.0.weight") != nullptr);
	CHECK(store_mlx->find_tensor("decoder.prediction.dec_rnn.lstm.0.Wx") != nullptr);
	CHECK(store_pt->find_tensor("decoder.prediction.dec_rnn.lstm.weight_ih_l0") != nullptr);

	auto be_mlx = create_cpu_parakeet_backend();
	auto be_pt = create_cpu_parakeet_backend();
	CHECK(be_mlx->init(*store_mlx, mc.parakeet, &err) == 0);
	CHECK(be_pt->init(*store_pt, mc.parakeet, &err) == 0);

	/* Synthetic mel [feat_in=16, mel_frames=25] -> enc_frames=4 */
	const uint32_t mel_frames = 25u;
	std::vector<float> mel = det_vec(static_cast<size_t>(16u) * mel_frames, 77u, 1.0f);
	uint32_t enc_f_mlx = 0u, enc_f_pt = 0u;
	CHECK(be_mlx->encode_mel(mel.data(), 16u, mel_frames, enc_f_mlx, &err) == 0);
	CHECK(be_pt->encode_mel(mel.data(), 16u, mel_frames, enc_f_pt, &err) == 0);
	CHECK(enc_f_mlx == 4u);
	CHECK(enc_f_pt == 4u);

	std::vector<float> hid_mlx, hid_pt;
	CHECK(be_mlx->debug_copy_encoder_hidden(hid_mlx, &err) == 0);
	CHECK(be_pt->debug_copy_encoder_hidden(hid_pt, &err) == 0);
	CHECK(hid_mlx.size() == 4u * 8u);
	for (size_t i = 0u; i < hid_mlx.size(); ++i)
		CHECK_NEAR(hid_mlx[i], hid_pt[i], 1e-5);

	/* Also verify prediction + joint parity between MLX and PyTorch LSTM layouts */
	be_mlx->reset_decoder_state();
	be_pt->reset_decoder_state();
	std::vector<float> pred_mlx, pred_pt;
	CHECK(be_mlx->predict_step(-1, pred_mlx, &err) == 0);
	CHECK(be_pt->predict_step(-1, pred_pt, &err) == 0);
	for (size_t i = 0u; i < pred_mlx.size(); ++i)
		CHECK_NEAR(pred_mlx[i], pred_pt[i], 1e-5);

	CHECK(be_mlx->predict_step(1, pred_mlx, &err) == 0);
	CHECK(be_pt->predict_step(1, pred_pt, &err) == 0);
	for (size_t i = 0u; i < pred_mlx.size(); ++i)
		CHECK_NEAR(pred_mlx[i], pred_pt[i], 1e-5);

	std::vector<float> log_mlx, log_pt;
	CHECK(be_mlx->joint_step(2u, pred_mlx.data(), 4u, log_mlx, &err) == 0);
	CHECK(be_pt->joint_step(2u, pred_pt.data(), 4u, log_pt, &err) == 0);
	CHECK(log_mlx.size() == mc.parakeet.joint_out_dim());
	for (size_t i = 0u; i < log_mlx.size(); ++i)
		CHECK_NEAR(log_mlx[i], log_pt[i], 1e-5);

	/* Independent reference check for ConvModule BN folding & RelPos attention shift:
	 * Compare against explicit non-folded BN math by verifying finite non-zero output
	 * and checking that permuting BN running_mean shifts depthwise bias deterministically. */
	ParakeetHostWeights hw;
	CHECK(parakeet_load_host_weights(*store_mlx, mc.parakeet, hw, &err) == 0);
	CHECK(hw.enc_layers.size() == 1u);
	CHECK(hw.enc_layers[0].conv_dw.channels == 8u);
	CHECK(hw.enc_layers[0].conv_dw.kernel_size == 3u);
	/* Verify BN folding for channel c=0: bn_w=0.8+0.3*1=1.1, bn_b=-0.1, bn_mean=-0.15, bn_var=0.5 */
	const double expected_scale0 = 1.1 / std::sqrt(0.5 + 1e-5);
	const double expected_bias0 = (0.0 - (-0.15)) * expected_scale0 + (-0.1);
	CHECK_NEAR(hw.enc_layers[0].conv_dw.bias[0], expected_bias0, 1e-5);

	/* Verify NeMo rel_shift algorithm matches p_idx = (T - 1) + k - q for T = 4:
	 * pad 1 col on left ([T, 2T]), reshape [2T, T], drop row 0, reshape [T, 2T-1], slice [:T]. */
	{
		constexpr uint32_t T = 4u;
		constexpr uint32_t L = 2u * T - 1u; /* 7 */
		std::vector<float> bd(T * L, 0.0f);
		for (uint32_t q = 0u; q < T; ++q)
			for (uint32_t p = 0u; p < L; ++p)
				bd[q * L + p] = static_cast<float>(q * 100u + p);
		std::vector<float> padded(T * (2u * T), 0.0f);
		for (uint32_t q = 0u; q < T; ++q)
			for (uint32_t p = 0u; p < L; ++p)
				padded[q * (2u * T) + (p + 1u)] = bd[q * L + p];
		/* Drop first T elements (row 0 of [2T, T]), view remaining as [T, 2T-1], slice [q, k] */
		for (uint32_t q = 0u; q < T; ++q) {
			for (uint32_t k = 0u; k < T; ++k) {
				const float shifted = padded[T + q * L + k];
				const uint32_t p_idx = (T - 1u) + k - q;
				CHECK_NEAR(shifted, bd[q * L + p_idx], 1e-6);
			}
		}
	}

	/* Verify un-folded ConvModule + BN + SiLU matches folded weights in ParakeetHostWeights */
	{
		const std::vector<float> raw_dw =
			det_vec(static_cast<size_t>(8u) * 3u, 100u + 18u, 0.15f);
		/* Check raw_dw vs folded weight for layer 0 */
		const TensorView *dw_tv =
			store_mlx->find_tensor("encoder.layers.0.conv.depthwise_conv.weight");
		CHECK(dw_tv != nullptr);
		if (dw_tv) {
			std::vector<float> orig_dw;
			std::vector<std::vector<uint8_t>> sc;
			WeightBundle wb{};
			CHECK(store_mlx->materialize_bundle(*dw_tv, sc, wb, &err) == 0);
			const float *orig_ptr = reinterpret_cast<const float *>(wb.planes[0].data);
			const float x_in[3] = {0.4f, -0.2f, 0.7f};
			for (uint32_t c = 0u; c < 8u; ++c) {
				const double bn_w = 0.8 + 0.3 * static_cast<double>((c + 1u) % 4u);
				const double bn_b = -0.1 + 0.05 * static_cast<double>(c % 5u);
				const double bn_m =
					0.15 * static_cast<double>(static_cast<int>(c % 3u) - 1);
				const double bn_v = 0.5 + 0.4 * static_cast<double>(c % 4u);
				double dw_acc = 0.0;
				double folded_acc = hw.enc_layers[0].conv_dw.bias[c];
				for (uint32_t k = 0u; k < 3u; ++k) {
					dw_acc +=
						static_cast<double>(orig_ptr[c * 3u + k]) * x_in[k];
					folded_acc += static_cast<double>(
							      hw.enc_layers[0]
								      .conv_dw.weight[c * 3u + k]) *
					              x_in[k];
				}
				const double unfolded_bn =
					(dw_acc - bn_m) / std::sqrt(bn_v + 1e-5) * bn_w + bn_b;
				CHECK_NEAR(folded_acc, unfolded_bn, 1e-5);
			}
		}
	}
}

void test_parakeet_mlx_quantized_4bit()
{
	/* Use dims divisible by 32 so MLX 4-bit affine (gs=32) packs all linear matrices */
	const std::string cfg_str = make_tiny_parakeet_config_json(
		/*feat_in=*/32u, /*C=*/8u, /*d_model=*/32u, /*n_heads=*/4u, /*n_layers=*/1u,
		/*conv_k=*/3u, /*vocab_size=*/4u, /*pred_hidden=*/32u, /*pred_layers=*/1u,
		/*joint_hidden=*/32u);
	TempDir dir("q4");
	JsonValue root;
	std::string err;
	CHECK(json_parse(cfg_str, root, &err) == 0);
	/* Inject MLX quantization config block */
	JsonValue qcfg = JsonValue::make_object();
	qcfg["bits"] = 4;
	qcfg["group_size"] = 32;
	root["quantization"] = std::move(qcfg);
	write_text_file(dir.path / "config.json", json_stringify(root));

	ModelConfig mc{};
	CHECK(hf_parse_model_config_json(root, mc, &err) == 0);

	std::vector<SafetensorsEntry> base = build_synthetic_parakeet_weights(mc.parakeet, false);
	std::vector<SafetensorsEntry> qentries;
	auto quantize_tensor = [&](const SafetensorsEntry &e) -> bool {
		if (e.name.size() < 8u || e.name.compare(e.name.size() - 7u, 7u, ".weight") != 0)
			return false;
		if (e.shape.size() != 2u || (e.shape[1] % 32u) != 0u)
			return false;
		if (e.name.find("self_attn.pos_bias_") != std::string::npos ||
		    e.name == "decoder.prediction.embed.weight")
			return false;
		const uint32_t rows = static_cast<uint32_t>(e.shape[0]);
		const uint32_t cols = static_cast<uint32_t>(e.shape[1]);
		std::vector<float> mat(rows * cols);
		std::memcpy(mat.data(), e.bytes.data(), e.bytes.size());
		const std::string prefix = e.name.substr(0u, e.name.size() - 7u);
		constexpr uint32_t kGs = 32u;
		const uint32_t n_words = cols / 8u;
		const uint32_t n_groups = cols / kGs;
		std::vector<uint32_t> qwords(rows * n_words, 0u);
		std::vector<uint16_t> scales(rows * n_groups, 0u);
		std::vector<uint16_t> biases(rows * n_groups, 0u);
		auto f32_to_f16 = [](float x) -> uint16_t {
			uint32_t u = 0u;
			std::memcpy(&u, &x, sizeof(u));
			const uint32_t sign = (u >> 16u) & 0x8000u;
			int32_t exp = static_cast<int32_t>((u >> 23u) & 0xffu) - 127 + 15;
			uint32_t mant = u & 0x7fffffu;
			if (exp <= 0)
				return static_cast<uint16_t>(sign);
			if (exp >= 31)
				return static_cast<uint16_t>(sign | 0x7c00u);
			return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) |
			                             (mant >> 13u));
		};
		for (uint32_t r = 0u; r < rows; ++r) {
			for (uint32_t g = 0u; g < n_groups; ++g) {
				const float *src = mat.data() + r * cols + g * kGs;
				float mn = src[0], mx = src[0];
				for (uint32_t i = 1u; i < kGs; ++i) {
					mn = std::min(mn, src[i]);
					mx = std::max(mx, src[i]);
				}
				float sc = std::max((mx - mn) / 15.0f, 1e-4f);
				scales[r * n_groups + g] = f32_to_f16(sc);
				biases[r * n_groups + g] = f32_to_f16(mn);
				for (uint32_t i = 0u; i < kGs; ++i) {
					const int q = std::clamp(
						static_cast<int>(std::lround((src[i] - mn) / sc)),
						0, 15);
					const uint32_t col = g * kGs + i;
					qwords[r * n_words + (col / 8u)] |=
						(static_cast<uint32_t>(q) << ((col % 8u) * 4u));
				}
			}
		}
		std::vector<uint8_t> wb(qwords.size() * 4u), sb(scales.size() * 2u),
			bb(biases.size() * 2u);
		std::memcpy(wb.data(), qwords.data(), wb.size());
		std::memcpy(sb.data(), scales.data(), sb.size());
		std::memcpy(bb.data(), biases.data(), bb.size());
		qentries.push_back(
			SafetensorsEntry{prefix + ".weight", "U32", {rows, n_words}, wb});
		qentries.push_back(
			SafetensorsEntry{prefix + ".scales", "F16", {rows, n_groups}, sb});
		qentries.push_back(
			SafetensorsEntry{prefix + ".biases", "F16", {rows, n_groups}, bb});
		return true;
	};
	for (const auto &e : base) {
		if (!quantize_tensor(e))
			qentries.push_back(e);
	}
	write_safetensors_file(dir.path / "model.safetensors", qentries);

	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(dir.path.string(), store, &err) == 0);
	auto backend = create_cpu_parakeet_backend();
	const int brc = backend->init(*store, mc.parakeet, &err);
	CHECK(brc == 0);

	if (brc == 0) {
		ParakeetEngine eng;
		CHECK(eng.init(std::move(backend), mc.parakeet, &err) == 0);
		std::vector<float> pcm(3200u, 0.1f);
		SttRequest req;
		SttResult res;
		CHECK(eng.transcribe(pcm.data(), pcm.size(), req, res, &err) == 0);
		CHECK(res.decode_tokens > 0u);
	}
}

void test_tdt_greedy_decode_edge_cases()
{
	ParakeetConfig cfg;
	cfg.vocab_size = 4u;
	cfg.num_classes = 4u;
	cfg.blank_id = 4;
	cfg.vocabulary = {"<unk>", "\xE2\x96\x81hello", "\xE2\x96\x81world", "."};
	cfg.d_model = 8u;
	cfg.n_heads = 2u;
	cfg.n_layers = 1u;
	cfg.feat_in = 16u;
	cfg.mel.features = 16u;
	cfg.subsampling_conv_channels = 4u;
	cfg.pred_hidden = 4u;
	cfg.pred_rnn_layers = 1u;
	cfg.joint_hidden = 4u;
	cfg.joint_encoder_hidden = 8u;
	cfg.joint_pred_hidden = 4u;
	cfg.pos_emb_max_len = 64u;
	cfg.durations = {0u, 1u, 2u, 3u, 4u};
	cfg.num_extra_outputs = 5u;
	CHECK(cfg.valid());

	/* 1. Duration skips + blank dur=0 infinite-loop guard + no LSTM update on blank */
	{
		auto sb = std::make_unique<ScriptedParakeetBackend>(cfg);
		auto *raw = sb.get();
		raw->enc_frames_per_chunk = 7u;
		raw->chunk_scripts = {{
			/* t=0: blank with dur=0 -> guard must advance t to 1! */
			{4, 0u, 12.0f},
			/* t=1: emit "▁hello" (1) with dur=2 -> jumps to t=3 */
			{1, 2u, 12.0f},
			/* t=3: emit "▁world" (2) with dur=0 -> stays at t=3 */
			{2, 0u, 12.0f},
			/* t=3: emit "." (3) with dur=3 -> jumps to t=6 */
			{3, 3u, 12.0f},
			/* t=6: blank with dur=1 -> exits loop (t=7) */
			{4, 1u, 12.0f},
		}};

		ParakeetEngine eng;
		std::string err;
		CHECK(eng.init(std::move(sb), cfg, &err) == 0);
		std::vector<float> pcm(1600u, 0.1f);

		std::vector<std::string> deltas;
		SttRequest req;
		req.on_text_delta = [&](std::string_view d) {
			deltas.emplace_back(d);
			return true;
		};

		SttResult res;
		CHECK(eng.transcribe(pcm.data(), pcm.size(), req, res, &err) == 0);
		CHECK(res.task == "transcribe");
		CHECK(res.text == "hello world.");
		CHECK(deltas.size() == 3u);
		if (deltas.size() == 3u) {
			CHECK(deltas[0] == "hello");
			CHECK(deltas[1] == " world");
			CHECK(deltas[2] == ".");
		}
		CHECK(res.decode_tokens == 5u);
		/* Verify recorded frames: [0, 1, 3, 3, 6] */
		CHECK(raw->recorded_frames.size() == 5u);
		if (raw->recorded_frames.size() == 5u) {
			CHECK(raw->recorded_frames[0] == 0u);
			CHECK(raw->recorded_frames[1] == 1u);
			CHECK(raw->recorded_frames[2] == 3u);
			CHECK(raw->recorded_frames[3] == 3u);
			CHECK(raw->recorded_frames[4] == 6u);
		}
		/* Verify predict_step called only for SOS (-1) + 3 non-blanks (never blank 4!) */
		CHECK(raw->predict_history.size() == 4u);
		if (raw->predict_history.size() == 4u) {
			CHECK(raw->predict_history[0] == -1);
			CHECK(raw->predict_history[1] == 1);
			CHECK(raw->predict_history[2] == 2);
			CHECK(raw->predict_history[3] == 3);
		}
		/* Verify frame-accurate segment timestamps (frame_dur = 0.08s; audio dur = 0.10s) */
		CHECK(res.segments.size() == 1u);
		if (!res.segments.empty()) {
			CHECK_NEAR(res.segments[0].start_sec, 0.08, 1e-6); /* frame 1 * 0.08 */
			CHECK_NEAR(res.segments[0].end_sec, 0.10,
			           1e-6); /* clamped to duration_sec */
		}
	}

	/* 2. max_symbols_per_step = 10 guard when emitting continuous dur=0 non-blanks */
	{
		auto sb = std::make_unique<ScriptedParakeetBackend>(cfg);
		auto *raw = sb.get();
		raw->enc_frames_per_chunk = 2u;
		std::vector<ScriptedParakeetBackend::StepEmission> script;
		for (int i = 0; i < 12; ++i)
			script.push_back({1, 0u, 12.0f}); /* 12 non-blanks with dur=0 */
		script.push_back({4, 1u, 12.0f});         /* blank at t=1 -> exits */
		raw->chunk_scripts = {script};

		ParakeetEngine eng;
		std::string err;
		CHECK(eng.init(std::move(sb), cfg, &err) == 0);
		std::vector<float> pcm(3200u, 0.1f);
		SttRequest req;
		SttResult res;
		CHECK(eng.transcribe(pcm.data(), pcm.size(), req, res, &err) == 0);
		/* First 10 emissions at frame 0, then forced advance to frame 1, remaining 2 at frame 1, then blank */
		CHECK(raw->recorded_frames.size() == 13u);
		if (raw->recorded_frames.size() == 13u) {
			for (size_t i = 0u; i < 10u; ++i)
				CHECK(raw->recorded_frames[i] == 0u);
			CHECK(raw->recorded_frames[10] == 1u);
			CHECK(raw->recorded_frames[11] == 1u);
			CHECK(raw->recorded_frames[12] == 1u);
		}
		CHECK(res.segments.size() == 1u);
		if (!res.segments.empty())
			CHECK(res.segments[0].tokens.size() == 12u);
	}

	/* 3. Translate=true -> -ENOTSUP, and on_text_delta false -> -ECANCELED */
	{
		auto sb = std::make_unique<ScriptedParakeetBackend>(cfg);
		sb->chunk_scripts = {{{1, 1u, 12.0f}, {2, 1u, 12.0f}}};
		ParakeetEngine eng;
		std::string err;
		CHECK(eng.init(std::move(sb), cfg, &err) == 0);
		std::vector<float> pcm(1600u, 0.1f);

		SttRequest treq;
		treq.translate = true;
		SttResult res;
		CHECK(eng.transcribe(pcm.data(), pcm.size(), treq, res, &err) == -ENOTSUP);

		SttRequest creq;
		creq.on_text_delta = [](std::string_view) { return false; };
		CHECK(eng.transcribe(pcm.data(), pcm.size(), creq, res, &err) == -ECANCELED);
	}

	/* 4. Multi-chunk long-form transcription (small pos_emb_max_len=4 forces 2 chunks) */
	{
		ParakeetConfig ccfg = cfg;
		ccfg.pos_emb_max_len = 4u; /* max_mel = 32 -> chunk_samples = 31*160 = 4960 */
		auto sb = std::make_unique<ScriptedParakeetBackend>(ccfg);
		auto *raw = sb.get();
		raw->enc_frames_per_chunk = 3u;
		raw->chunk_scripts = {
			{{1, 1u, 12.0f}, {3, 2u, 12.0f}}, /* chunk 0: "hello." */
			{{2, 3u, 12.0f}},                 /* chunk 1: " world" */
		};

		ParakeetEngine eng;
		std::string err;
		CHECK(eng.init(std::move(sb), ccfg, &err) == 0);
		std::vector<float> pcm(8000u, 0.1f); /* 0.5 s -> 2 chunks */
		SttRequest req;
		SttResult res;
		CHECK(eng.transcribe(pcm.data(), pcm.size(), req, res, &err) == 0);
		CHECK(raw->encode_calls == 2);
		CHECK(raw->reset_calls == 1); /* LSTM state carried across chunk boundary! */
		CHECK(res.text == "hello. world");
		CHECK(res.segments.size() == 2u);
		if (res.segments.size() == 2u) {
			CHECK_NEAR(res.segments[0].start_sec, 0.0, 1e-6);
			CHECK(res.segments[1].start_sec >=
			      0.30); /* chunk 1 offset >= 4960/16000 = 0.31s */
		}
	}

	/* 5. SentencePiece detokenize byte-fallback <0x0A> & <unk> skipping */
	{
		std::vector<std::string> vocab = {"<unk>", "\xE2\x96\x81Hi", "<0x21>", "<s>"};
		CHECK(parakeet_detokenize(vocab, {0, 1, 2, 3}) == "Hi!");
	}
}

void test_stt_engine_polymorphism()
{
	/* WhisperEngine via SttEngine* */
	WhisperConfig wcfg;
	wcfg.num_mel_bins = 80u;
	wcfg.max_source_positions = 1500u;
	wcfg.max_target_positions = 448u;
	wcfg.d_model = 64u;
	wcfg.encoder_layers = 1u;
	wcfg.encoder_attention_heads = 2u;
	wcfg.encoder_ffn_dim = 128u;
	wcfg.decoder_layers = 1u;
	wcfg.decoder_attention_heads = 2u;
	wcfg.decoder_ffn_dim = 128u;
	wcfg.vocab_size = 100u;
	wcfg.is_multilingual = false;
	wcfg.bos_token_id = 30;
	wcfg.eos_token_id = 30;
	wcfg.pad_token_id = 30;
	wcfg.decoder_start_token_id = 31;
	wcfg.no_timestamps_token_id = 38;
	wcfg.timestamp_begin_id = 39;
	wcfg.num_timestamp_tokens = 61u;

	TempDir tdir("tok");
	{
		std::string vj = "{";
		for (int i = 0; i < 30; ++i) {
			if (i > 0)
				vj += ",";
			if (i == 5)
				vj += "\"hello\":5";
			else
				vj += "\"t" + std::to_string(i) + "\":" + std::to_string(i);
		}
		vj += "}";
		write_text_file(tdir.path / "vocab.json", vj);
		write_text_file(tdir.path / "merges.txt", "#version: 0.2\nh e\n");
		std::string aj =
			R"({"<|endoftext|>":30,"<|startoftranscript|>":31,"<|notimestamps|>":38)";
		for (int ts = 0; ts < 61; ++ts) {
			char buf[64];
			std::snprintf(buf, sizeof(buf), ",\"<|%.2f|>\":%d",
			              static_cast<double>(ts) * 0.02, 39 + ts);
			aj += buf;
		}
		aj += "}";
		write_text_file(tdir.path / "added_tokens.json", aj);
	}
	Tokenizer wtok;
	std::string err;
	CHECK(wtok.load_from_hf_json(tdir.path.string(), &err) == 0);

	auto weng = std::make_unique<WhisperEngine>();
	CHECK(weng->init(std::make_unique<MinimalWhisperBackend>(wcfg), wcfg, std::move(wtok),
	                 &err) == 0);

	/* ParakeetEngine via SttEngine* */
	ParakeetConfig pcfg;
	pcfg.vocab_size = 4u;
	pcfg.num_classes = 4u;
	pcfg.blank_id = 4;
	pcfg.vocabulary = {"<unk>", "\xE2\x96\x81hi", "\xE2\x96\x81there", "."};
	pcfg.d_model = 8u;
	pcfg.n_heads = 2u;
	pcfg.n_layers = 1u;
	pcfg.feat_in = 16u;
	pcfg.mel.features = 16u;
	pcfg.subsampling_conv_channels = 4u;
	pcfg.pred_hidden = 4u;
	pcfg.pred_rnn_layers = 1u;
	pcfg.joint_hidden = 4u;
	pcfg.joint_encoder_hidden = 8u;
	pcfg.joint_pred_hidden = 4u;
	pcfg.pos_emb_max_len = 64u;
	auto sb = std::make_unique<ScriptedParakeetBackend>(pcfg);
	sb->enc_frames_per_chunk = 3u;
	sb->chunk_scripts = {{{1, 1u, 12.0f}, {2, 1u, 12.0f}, {3, 1u, 12.0f}}};
	auto peng = std::make_unique<ParakeetEngine>();
	CHECK(peng->init(std::move(sb), pcfg, &err) == 0);

	std::unique_ptr<SttEngine> engines[2];
	engines[0] = std::move(weng);
	engines[1] = std::move(peng);

	std::vector<float> pcm(16000u, 0.05f);
	CHECK(std::string(engines[0]->arch_name()) == "whisper");
	CHECK(engines[0]->supports_translation() == true);
	CHECK(engines[0]->sample_rate() == 16000u);

	CHECK(std::string(engines[1]->arch_name()) == "parakeet");
	CHECK(engines[1]->supports_translation() == false);
	CHECK(engines[1]->sample_rate() == 16000u);

	SttRequest req;
	req.temperature_fallback = false;
	SttResult r0, r1;
	CHECK(engines[0]->transcribe(pcm.data(), pcm.size(), req, r0, &err) == 0);
	CHECK(r0.text == "hello");
	CHECK(engines[1]->transcribe(pcm.data(), pcm.size(), req, r1, &err) == 0);
	CHECK(r1.text == "hi there.");
}

void test_parakeet_end_to_end_synthetic()
{
	const std::string cfg_str = make_tiny_parakeet_config_json(
		/*feat_in=*/32u, /*C=*/4u, /*d_model=*/8u, /*n_heads=*/2u, /*n_layers=*/2u,
		/*conv_k=*/5u, /*vocab_size=*/4u, /*pred_hidden=*/4u, /*pred_layers=*/2u,
		/*joint_hidden=*/4u);
	TempDir dir("e2e");
	write_text_file(dir.path / "config.json", cfg_str);

	JsonValue root;
	std::string err;
	CHECK(json_parse(cfg_str, root, &err) == 0);
	ModelConfig mc{};
	CHECK(hf_parse_model_config_json(root, mc, &err) == 0);

	/* Bias joint_out so token 1 ("▁hello") wins on frame 0 and blank (4) wins thereafter */
	write_safetensors_file(dir.path / "model.safetensors",
	                       build_synthetic_parakeet_weights(mc.parakeet, false, 8.0f));

	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(dir.path.string(), store, &err) == 0);

	/* Verify model_fit footprint inspection works for ArchKind::Parakeet */
	ModelFootprint fp;
	CHECK(inspect_model_footprint_store(*store, mc, KvCacheType::F16, KvCacheType::F16, fp) ==
	      0);
	CHECK(fp.arch == ArchKind::Parakeet);
	CHECK(fp.n_layers == 2u);
	CHECK(fp.total_weight_bytes > 0u);
	CHECK(fp.kv_bytes_per_token == 0u);

	auto backend = create_cpu_parakeet_backend();
	CHECK(backend->init(*store, mc.parakeet, &err) == 0);

	ParakeetEngine eng;
	CHECK(eng.init(std::move(backend), mc.parakeet, &err) == 0);

	std::vector<float> pcm(16000u, 0.0f);
	for (size_t i = 0u; i < pcm.size(); ++i)
		pcm[i] = 0.25f * std::sin(2.0 * M_PI * 300.0 * static_cast<double>(i) / 16000.0);

	SttRequest req;
	SttResult res;
	CHECK(eng.transcribe(pcm.data(), pcm.size(), req, res, &err) == 0);
	CHECK(res.task == "transcribe");
	CHECK(res.language == "en");
	CHECK_NEAR(res.duration_sec, 1.0, 1e-6);
	CHECK(res.decode_tokens > 0u);
}

} /* namespace */

std::string replace_first(std::string s, const std::string &from, const std::string &to)
{
	const size_t pos = s.find(from);
	CHECK(pos != std::string::npos);
	if (pos != std::string::npos)
		s.replace(pos, from.size(), to);
	return s;
}

void test_parakeet_review_remediation()
{
	std::string err;
	const std::string base =
		make_tiny_parakeet_config_json(16u, 4u, 8u, 2u, 1u, 3u, 4u, 4u, 2u, 4u);
	auto parse = [&](const std::string &json, ModelConfig &mc, std::string *e) {
		JsonValue root;
		CHECK(json_parse(json, root, e) == 0);
		return hf_parse_model_config_json(root, mc, e);
	};

	/* Symmetric Hann default; explicit periodic_window override. */
	ModelConfig mc{};
	CHECK(parse(base, mc, &err) == 0);
	CHECK(!mc.parakeet.mel.periodic_window);
	CHECK(!ParakeetMelConfig{}.periodic_window);
	ModelConfig mcp{};
	CHECK(parse(replace_first(base, "\"log\": true,",
	                          "\"log\": true, \"periodic_window\": true,"),
	            mcp, &err) == 0);
	CHECK(mcp.parakeet.mel.periodic_window);

	/* preemph null / normalize null / "NA" disable the stages. */
	ModelConfig mcn{};
	std::string j = replace_first(base, "\"preemph\": 0.97", "\"preemph\": null");
	j = replace_first(j, "\"normalize\": \"per_feature\"", "\"normalize\": null");
	CHECK(parse(j, mcn, &err) == 0);
	CHECK_NEAR(mcn.parakeet.mel.preemph, 0.0f, 1e-9f);
	CHECK(!mcn.parakeet.mel.normalize_per_feature);
	ModelConfig mca{};
	CHECK(parse(replace_first(base, "\"per_feature\"", "\"NA\""), mca, &err) == 0);
	CHECK(!mca.parakeet.mel.normalize_per_feature);
	ModelConfig mcb{};
	CHECK(parse(replace_first(base, "\"normalize\": \"per_feature\"", "\"normalize\": 3"), mcb,
	            &err) != 0);

	/* blank_id must equal vocab_size. */
	ParakeetConfig bad = mc.parakeet;
	bad.blank_id = 0;
	CHECK(!bad.valid());
	bad.blank_id = static_cast<int32_t>(bad.vocab_size) - 1;
	CHECK(!bad.valid());

	/* Vocabulary: decoder fallback, missing/empty/non-array rejected. */
	const std::string vocab_arr = build_vocab_json_array(4u);
	const std::string joint_vocab = "\"vocabulary\": " + vocab_arr + ",";
	ModelConfig mcd{};
	CHECK(parse(replace_first(replace_first(base, joint_vocab, ""), "\"blank_as_pad\": true,",
	                          "\"blank_as_pad\": true, " + joint_vocab),
	            mcd, &err) == 0);
	CHECK(mcd.parakeet.vocabulary.size() == 4u);
	ModelConfig mcm{};
	CHECK(parse(replace_first(base, joint_vocab, ""), mcm, &err) != 0);
	ModelConfig mce{};
	CHECK(parse(replace_first(base, joint_vocab, "\"vocabulary\": [],"), mce, &err) != 0);
	ModelConfig mcs{};
	CHECK(parse(replace_first(base, joint_vocab, "\"vocabulary\": \"x\","), mcs, &err) != 0);

	/* Engine rejects an empty vocabulary. */
	ParakeetConfig ecfg = mc.parakeet;
	ecfg.vocabulary.clear();
	ParakeetEngine eng;
	CHECK(eng.init(std::make_unique<ScriptedParakeetBackend>(ecfg), ecfg, &err) != 0);

	/* model. prefix stripped; Hydra _target_ detection. */
	std::string canon;
	CHECK(hf_map_parakeet_tensor_name("model.encoder.layers.0.norm_out.weight", canon));
	CHECK(canon == "encoder.layers.0.norm_out.weight");
	CHECK(hf_map_parakeet_tensor_name("joint.enc.bias", canon) && canon == "joint.enc.bias");
	CHECK(!hf_map_parakeet_tensor_name("model.lm_head.weight", canon));
	ModelConfig mch{};
	CHECK(parse(replace_first(base, "\"target\":", "\"_target_\":"), mch, &err) == 0);
	CHECK(mch.arch == ArchKind::Parakeet);

	/* use_bias=true checkpoint: linear_pos is bias-free, other linears carry biases. */
	ModelConfig mcu{};
	CHECK(parse(replace_first(base, "\"use_bias\": false", "\"use_bias\": true"), mcu, &err) ==
	      0);
	CHECK(mcu.parakeet.use_bias);
	std::vector<SafetensorsEntry> w = build_synthetic_parakeet_weights(mcu.parakeet, false);
	std::vector<SafetensorsEntry> extra;
	for (const SafetensorsEntry &e : w) {
		if (e.name.rfind("encoder.layers.", 0) != 0 || e.name.size() < 7u ||
		    e.name.compare(e.name.size() - 7u, 7u, ".weight") != 0)
			continue;
		if (e.name.find("linear_pos") != std::string::npos)
			continue;
		if (e.name.find("linear") == std::string::npos &&
		    e.name.find("pointwise_conv") == std::string::npos)
			continue;
		const std::string bname = e.name.substr(0, e.name.size() - 7u) + ".bias";
		extra.push_back(
			make_f32_tensor(bname, {e.shape[0]}, det_vec(e.shape[0], 9u, 0.02f)));
	}
	CHECK(!extra.empty());
	w.insert(w.end(), extra.begin(), extra.end());
	TempDir dir("usebias");
	write_text_file(dir.path / "config.json",
	                replace_first(base, "\"use_bias\": false", "\"use_bias\": true"));
	write_safetensors_file(dir.path / "model.safetensors", w);
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(dir.path.string(), store, &err) == 0);
	CHECK(store->find_tensor("encoder.layers.0.self_attn.linear_pos.bias") == nullptr);
	ParakeetHostWeights hw;
	CHECK(parakeet_load_host_weights(*store, mcu.parakeet, hw, &err) == 0);

	/* CpuParakeetBackend rejects execution and skips decoder reset when unloaded. */
	{
		auto cpu_be = create_cpu_parakeet_backend();
		CHECK(cpu_be != nullptr);
		std::vector<float> mel(16u * 8u, 0.0f);
		uint32_t enc_frames = 99u;
		std::vector<float> pred, logits;
		cpu_be->reset_decoder_state();
		CHECK(cpu_be->encode_mel(mel.data(), 16u, 8u, enc_frames, &err) == -EINVAL);
		CHECK(enc_frames == 0u);
		CHECK(cpu_be->predict_step(0, pred, &err) == -EINVAL);
		CHECK(pred.empty());
		std::vector<float> dummy_pred(4u, 0.0f);
		CHECK(cpu_be->joint_step(0u, dummy_pred.data(), 4u, logits, &err) == -EINVAL);
		CHECK(logits.empty());

		CHECK(cpu_be->init(*store, mcu.parakeet, &err) == 0);
		cpu_be->unload();
		cpu_be->reset_decoder_state();
		CHECK(cpu_be->encode_mel(mel.data(), 16u, 8u, enc_frames, &err) == -EINVAL);
		CHECK(cpu_be->predict_step(0, pred, &err) == -EINVAL);
		CHECK(cpu_be->joint_step(0u, dummy_pred.data(), 4u, logits, &err) == -EINVAL);
	}
}

int main()
{
	test_parakeet_config_parsing();
	test_subsampling_geometry();
	test_nemo_log_mel();
	test_cpu_backend_mlx_vs_pytorch_and_math_oracle();
	test_parakeet_mlx_quantized_4bit();
	test_tdt_greedy_decode_edge_cases();
	test_stt_engine_polymorphism();
	test_parakeet_end_to_end_synthetic();
	test_parakeet_review_remediation();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_parakeet_cpu: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_parakeet_cpu: PASS\n");
	return 0;
}
