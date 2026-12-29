/*
 * Cinder: engine/orpheus_tts_model.h
 *
 * Orpheus-3B TTS engine implementing polymorphic TtsEngine:
 * Llama-3.2 3B backbone (DualGpuEngine or synthetic token stream) ->
 * 7-token SNAC frame unpacker -> sliding-window SNAC 24 kHz vocoder + WSOLA.
 */
#ifndef CINDER_ENGINE_ORPHEUS_TTS_MODEL_H
#define CINDER_ENGINE_ORPHEUS_TTS_MODEL_H

#include "core/orpheus_config.h"
#include "modalities/tts/snac/snac_decoder_backend.h"
#include "text/tokenizer.h"
#include "modalities/tts/tts_engine.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

struct OrpheusGenParams {
	std::vector<int32_t> prompt_ids;
	uint32_t max_tokens = 16384u;
	float temperature = 0.6f;
	float top_p = 0.9f;
	float repeat_penalty = 1.1f;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::atomic<bool> *cancel_flag = nullptr;
};

using OrpheusTokenStreamFn = std::function<int(const OrpheusGenParams &params,
                                               const std::function<void(int32_t)> &on_token,
                                               bool &out_cancelled, std::string *err)>;

class OrpheusTtsEngine final : public TtsEngine
{
public:
	OrpheusTtsEngine() = default;

	/* Initialize with a token stream (wired to DualGpuEngine by model_session_bootstrap or mocked in tests). */
	int init_with_token_stream(const Tokenizer &tok, const OrpheusTtsConfig &cfg,
	                           std::unique_ptr<SnacDecoderBackend> snac,
	                           OrpheusTokenStreamFn stream_fn, std::string backend_label,
	                           std::string *err = nullptr);

	const char *arch_name() const override
	{
		return "orpheus_tts";
	}
	const char *mode_name() const override
	{
		return "orpheus";
	}
	const char *backend_name() const override
	{
		return backend_label_.c_str();
	}
	bool is_ready() const override
	{
		return ready_;
	}
	uint32_t output_sample_rate() const override
	{
		return cfg_.output_sample_rate;
	}
	std::vector<std::string> supported_voices() const override
	{
		return cfg_.supported_voices();
	}

	int build_prompt_tokens(std::string_view text, std::string_view voice,
	                        std::string &out_resolved_voice,
	                        std::vector<int32_t> &out_prompt_ids,
	                        std::string *err = nullptr) const;

	int synthesize(const TtsRequest &req, TtsResult &out, std::string *err = nullptr) override;

private:
	bool ready_ = false;
	OrpheusTtsConfig cfg_;
	Tokenizer tok_;
	std::unique_ptr<SnacDecoderBackend> snac_;
	OrpheusTokenStreamFn stream_fn_;
	std::string backend_label_ = "none";
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_ORPHEUS_TTS_MODEL_H */
