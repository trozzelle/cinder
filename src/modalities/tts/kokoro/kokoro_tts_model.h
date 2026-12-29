/*
 * Cinder: engine/kokoro_tts_model.h
 *
 * Kokoro-82M TTS engine implementing polymorphic TtsEngine:
 * zero-Python G2P + chunking -> voicepack lookup -> KokoroBackend -> 24 kHz PCM.
 */
#ifndef CINDER_ENGINE_KOKORO_TTS_MODEL_H
#define CINDER_ENGINE_KOKORO_TTS_MODEL_H

#include "modalities/tts/kokoro/kokoro_backend.h"
#include "core/kokoro_config.h"
#include "modalities/tts/kokoro/kokoro_g2p.h"
#include "modalities/tts/tts_engine.h"

#include <memory>
#include <string>
#include <vector>

namespace cinder
{

class KokoroTtsEngine final : public TtsEngine
{
public:
	KokoroTtsEngine() = default;

	int init(const ModelStore &store, const KokoroConfig &cfg,
	         std::unique_ptr<KokoroBackend> backend, std::string *err = nullptr);

	const char *arch_name() const override
	{
		return "kokoro";
	}
	const char *mode_name() const override
	{
		return "kokoro";
	}
	const char *backend_name() const override
	{
		return backend_ ? backend_->name() : "none";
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
	const KokoroConfig &config() const
	{
		return cfg_;
	}

	int synthesize(const TtsRequest &req, TtsResult &out, std::string *err = nullptr) override;

private:
	bool ready_ = false;
	KokoroConfig cfg_;
	std::unique_ptr<KokoroBackend> backend_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_KOKORO_TTS_MODEL_H */
