/*
 * Cinder: engine/kokoro_tts_model.cpp
 *
 * Kokoro-82M TTS engine: G2P + <=510-token chunking -> voicepack lookup ->
 * per-chunk KokoroBackend synthesis -> streaming/batch 24 kHz mono FP32 PCM.
 */
#include "kokoro_tts_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

constexpr size_t kMaxStreamingResultSamples = 24000u * 600u;

int fail_err(std::string *err, int code, const std::string &msg)
{
	if (err)
		*err = msg;
	return code;
}

} /* namespace */

int KokoroTtsEngine::init(const ModelStore &store, const KokoroConfig &cfg,
                          std::unique_ptr<KokoroBackend> backend, std::string *err)
{
	ready_ = false;
	if (!cfg.valid())
		return fail_err(err, -EINVAL, "invalid KokoroConfig");
	if (!backend)
		return fail_err(err, -EINVAL, "KokoroTtsEngine: null backend");
	int rc = backend->init(store, cfg, err);
	if (rc != 0)
		return rc;
	cfg_ = cfg;
	backend_ = std::move(backend);
	ready_ = true;
	return 0;
}

int KokoroTtsEngine::synthesize(const TtsRequest &req, TtsResult &out, std::string *err)
{
	out = TtsResult();
	out.sample_rate = cfg_.output_sample_rate;

	if (!ready_ || !backend_)
		return fail_err(err, -EINVAL, "KokoroTtsEngine is not initialized");
	if (tts_trim_sv(req.input).empty())
		return fail_err(err, -EINVAL, "input text must not be empty");
	if (!std::isfinite(req.speed) || req.speed < kMinTtsSpeed || req.speed > kMaxTtsSpeed)
		return fail_err(err, -EINVAL, "speed must be in [0.25, 4.0]");

	KokoroVoicePack vp;
	std::string resolved_voice;
	int rc = kokoro_load_voicepack(cfg_.model_dir, req.voice, vp, resolved_voice, err,
	                               2u * cfg_.style_dim);
	if (rc != 0)
		return rc;
	out.resolved_voice = resolved_voice;

	std::string lang = tts_ascii_lower(tts_trim_sv(req.language));
	if (lang.empty() || lang == "auto") {
		size_t comma = resolved_voice.find(',');
		std::string first_v = (comma == std::string::npos)
		                              ? resolved_voice
		                              : resolved_voice.substr(0u, comma);
		lang = kokoro_lang_for_voice(first_v);
	}
	out.resolved_language = lang;

	std::vector<KokoroPhonemeChunk> chunks = KokoroG2P::process(cfg_, req.input, lang, true);
	if (chunks.empty())
		return fail_err(err, -EINVAL, "input text produced zero Kokoro phoneme tokens");

	const uint32_t max_sec = std::clamp(req.max_audio_seconds, kMinMaxTtsSec, kMaxMaxTtsSec);
	const size_t max_samples =
		static_cast<size_t>(max_sec) * static_cast<size_t>(cfg_.output_sample_rate);

	size_t emitted_samples = 0u;
	for (const KokoroPhonemeChunk &ch : chunks) {
		if (req.should_cancel && req.should_cancel()) {
			out.cancelled = true;
			break;
		}
		const float *ref_s = vp.row_for_phoneme_count(ch.phoneme_ids.size());
		if (!ref_s)
			return fail_err(err, -EINVAL, "empty Kokoro voicepack");

		std::vector<float> pcm;
		rc = backend_->synthesize_chunk(ch.input_ids.data(),
		                                static_cast<uint32_t>(ch.input_ids.size()), ref_s,
		                                req.speed, req.has_seed, pcm, err);
		if (rc != 0)
			return rc;

		if (emitted_samples >= max_samples)
			break;
		if (emitted_samples + pcm.size() > max_samples)
			pcm.resize(max_samples - emitted_samples);
		emitted_samples += pcm.size();

		if (!req.on_pcm_chunk ||
		    out.pcm_24k.size() + pcm.size() <= kMaxStreamingResultSamples) {
			out.pcm_24k.insert(out.pcm_24k.end(), pcm.begin(), pcm.end());
		}
		if (req.on_pcm_chunk && !pcm.empty() && !req.on_pcm_chunk(pcm.data(), pcm.size())) {
			out.cancelled = true;
			break;
		}
	}

	out.n_codec_frames = static_cast<uint32_t>(chunks.size());
	out.duration_sec =
		static_cast<double>(emitted_samples) / static_cast<double>(cfg_.output_sample_rate);
	return 0;
}

} /* namespace cinder */
