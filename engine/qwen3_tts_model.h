/*
 * Cinder: engine/qwen3_tts_model.h
 *
 * Backend-agnostic Qwen3-TTS 12 Hz speech synthesis engine: prompt construction
 * (CustomVoice / VoiceDesign / Base + ICL hook), autoregressive Talker +
 * 5-layer CodePredictor generation loop, chunked streaming vocoding, and
 * WSOLA time-scaling.
 */
#ifndef CINDER_ENGINE_QWEN3_TTS_MODEL_H
#define CINDER_ENGINE_QWEN3_TTS_MODEL_H

#include "tokenizer.h"
#include "tts_backend.h"
#include "tts_config.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cinder
{

struct TtsIclRef {
	std::vector<int32_t> ref_text_ids;
	std::vector<int32_t> ref_codec_frames; /* [n_ref_frames * num_code_groups] */
	uint32_t n_ref_frames = 0u;
};

struct TtsRequest {
	std::string input;
	std::string voice;
	std::string instructions;
	std::string language = "auto";
	float speed = 1.0f;
	float temperature = -1.0f;        /* <0 = use cfg default */
	float top_p = -1.0f;              /* <0 = use cfg default */
	int32_t top_k = -1;               /* <0 = use cfg default */
	float repetition_penalty = -1.0f; /* <0 = use cfg default */
	float subtalker_temperature = -1.0f;
	float subtalker_top_p = -1.0f;
	int32_t subtalker_top_k = -1;
	uint32_t max_audio_seconds = kDefaultMaxTtsSec;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::optional<std::vector<float>> speaker_embedding; /* WS-5c.2 Base x-vector/ICL hook */
	std::optional<TtsIclRef> icl_ref;                    /* WS-5c.2 Base ICL hook */
	std::function<bool(const float *pcm, size_t n_samples)>
		on_pcm_chunk; /* return false to cancel */
	std::function<bool()> should_cancel;
};

struct TtsResult {
	std::vector<float>
		pcm_24k; /* populated when !req.on_pcm_chunk, or always populated if <= max */
	uint32_t sample_rate = 24000u;
	double duration_sec = 0.0;
	uint32_t n_codec_frames = 0u;
	std::string resolved_voice;
	std::string resolved_language;
	bool cancelled = false;
};

class Qwen3TtsEngine
{
public:
	Qwen3TtsEngine() = default;

	int init(const ModelStore &store, const Qwen3TtsConfig &cfg, const Tokenizer &tok,
	         std::unique_ptr<TtsBackend> backend, std::string *err = nullptr);

	bool is_ready() const
	{
		return ready_;
	}
	const Qwen3TtsConfig &config() const
	{
		return cfg_;
	}
	const char *backend_name() const
	{
		if (backend_)
			return backend_->name();
		return "none";
	}

	int synthesize(const TtsRequest &req, TtsResult &out, std::string *err = nullptr);

private:
	int text_embed_proj(int32_t tid, float *dst, std::string *err) const;

	bool ready_ = false;
	Qwen3TtsConfig cfg_;
	Tokenizer tok_;
	std::unique_ptr<TtsBackend> backend_;
	TtsHostWeights emb_weights_;

	std::vector<float> tts_bos_emb_;
	std::vector<float> tts_eos_emb_;
	std::vector<float> tts_pad_emb_;
	std::vector<int32_t> newline_ids_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_QWEN3_TTS_MODEL_H */
