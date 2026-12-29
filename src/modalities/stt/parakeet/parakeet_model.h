/*
 * Cinder: engine/parakeet_model.h
 *
 * Backend-agnostic Parakeet FastConformer-TDT decoding engine implementing
 * SttEngine (chunked NeMo log-Mel encoding, TDT greedy decoding with duration
 * skips and infinite-loop guards, frame-accurate timestamps, SentencePiece
 * detokenization, and incremental SSE delta streaming).
 */
#ifndef CINDER_ENGINE_PARAKEET_MODEL_H
#define CINDER_ENGINE_PARAKEET_MODEL_H

#include "modalities/stt/parakeet/parakeet_backend.h"
#include "core/parakeet_config.h"
#include "modalities/stt/stt_engine.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

/* Decode a single SentencePiece token ID using `vocabulary` (replacing ▁ with space). */
std::string parakeet_decode_piece(const std::vector<std::string> &vocabulary, int32_t token_id);

/* Detokenize a sequence of Parakeet token IDs into clean UTF-8 text. */
std::string parakeet_detokenize(const std::vector<std::string> &vocabulary,
                                const std::vector<int32_t> &tokens);

class ParakeetEngine : public SttEngine
{
public:
	ParakeetEngine() = default;

	int init(std::unique_ptr<ParakeetBackend> backend, const ParakeetConfig &cfg,
	         std::string *err = nullptr);

	bool is_ready() const
	{
		return backend_ != nullptr && cfg_.valid();
	}
	const ParakeetConfig &config() const
	{
		return cfg_;
	}

	const char *arch_name() const override
	{
		return "parakeet";
	}
	const char *backend_name() const override
	{
		return backend_ ? backend_->name() : "none";
	}
	uint32_t sample_rate() const override
	{
		return cfg_.mel.sample_rate;
	}
	bool supports_translation() const override
	{
		return false;
	}

	/*
	 * Transcribe mono FP32 PCM audio (at cfg.mel.sample_rate, 16 kHz).
	 * Returns 0 on success, -ENOTSUP if req.translate is true, -ECANCELED if
	 * cancelled via req.on_text_delta, or negative errno.
	 */
	int transcribe(const float *pcm, size_t n_samples, const SttRequest &req, SttResult &out,
	               std::string *err = nullptr) override;

private:
	std::unique_ptr<ParakeetBackend> backend_;
	ParakeetConfig cfg_{};
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_PARAKEET_MODEL_H */
