/*
 * Cinder: engine/orpheus_tts_model.cpp
 *
 * Orpheus-3B TTS engine: prompt formatting, Llama-3.2 token stream handling,
 * 7-token SNAC frame unpacking, sliding 4-frame streaming vocoding, and WSOLA
 * speed control.
 */
#include "modalities/tts/orpheus/orpheus_tts_model.h"

#include "modalities/audio/audio_wsola.h"

#include <algorithm>
#include <atomic>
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

int OrpheusTtsEngine::init_with_token_stream(const Tokenizer &tok, const OrpheusTtsConfig &cfg,
                                             std::unique_ptr<SnacDecoderBackend> snac,
                                             OrpheusTokenStreamFn stream_fn,
                                             std::string backend_label, std::string *err)
{
	ready_ = false;
	if (!cfg.valid())
		return fail_err(err, -EINVAL, "invalid OrpheusTtsConfig");
	if (!snac || !snac->is_ready())
		return fail_err(err, -EINVAL, "OrpheusTtsEngine: SNAC decoder backend not ready");
	if (!stream_fn)
		return fail_err(err, -EINVAL, "OrpheusTtsEngine: null token stream");
	cfg_ = cfg;
	tok_ = tok;
	snac_ = std::move(snac);
	stream_fn_ = std::move(stream_fn);
	backend_label_ = backend_label.empty() ? snac_->name() : std::move(backend_label);
	ready_ = true;
	return 0;
}

int OrpheusTtsEngine::build_prompt_tokens(std::string_view text, std::string_view voice,
                                          std::string &out_resolved_voice,
                                          std::vector<int32_t> &out_prompt_ids,
                                          std::string *err) const
{
	out_prompt_ids.clear();
	if (tts_trim_sv(text).empty())
		return fail_err(err, -EINVAL, "input text must not be empty");
	if (!cfg_.resolve_voice(voice, out_resolved_voice))
		return fail_err(err, -EINVAL, "unknown Orpheus voice: " + std::string(voice));

	const std::string adapted = out_resolved_voice.empty()
	                                    ? std::string(text)
	                                    : (out_resolved_voice + ": " + std::string(text));
	std::vector<int32_t> body = tok_.encode(adapted, /*add_bos=*/false, /*parse_special=*/true);

	out_prompt_ids.reserve(body.size() + 6u);
	out_prompt_ids.push_back(kOrpheusStartOfHumanId);
	out_prompt_ids.push_back(kOrpheusBosTokenId);
	out_prompt_ids.insert(out_prompt_ids.end(), body.begin(), body.end());
	out_prompt_ids.push_back(kOrpheusEotTokenId);
	out_prompt_ids.push_back(kOrpheusEndOfHumanId);
	out_prompt_ids.push_back(kOrpheusStartOfAiId);
	out_prompt_ids.push_back(kOrpheusStartOfSpeechId);
	return 0;
}

int OrpheusTtsEngine::synthesize(const TtsRequest &req, TtsResult &out, std::string *err)
{
	out = TtsResult();
	out.sample_rate = cfg_.output_sample_rate;

	if (!ready_ || !snac_ || !stream_fn_)
		return fail_err(err, -EINVAL, "OrpheusTtsEngine is not initialized");
	if (!std::isfinite(req.speed) || req.speed < kMinTtsSpeed || req.speed > kMaxTtsSpeed)
		return fail_err(err, -EINVAL, "speed must be in [0.25, 4.0]");
	if (std::isnan(req.temperature) || std::isnan(req.top_p) ||
	    std::isnan(req.repetition_penalty))
		return fail_err(err, -EINVAL, "sampling parameters must not be NaN");
	if ((req.temperature >= 0.0f && !std::isfinite(req.temperature)) ||
	    (req.top_p >= 0.0f && !std::isfinite(req.top_p)) ||
	    (req.repetition_penalty >= 0.0f && !std::isfinite(req.repetition_penalty)))
		return fail_err(err, -EINVAL, "sampling parameters must be finite");
	if (req.top_p > 1.0f)
		return fail_err(err, -EINVAL, "top_p must be <= 1.0");
	if (req.repetition_penalty >= 0.0f && req.repetition_penalty < 1.0f)
		return fail_err(err, -EINVAL, "repetition_penalty must be >= 1.0");

	std::string resolved_voice;
	std::vector<int32_t> prompt_ids;
	int rc = build_prompt_tokens(req.input, req.voice, resolved_voice, prompt_ids, err);
	if (rc != 0)
		return rc;
	out.resolved_voice = resolved_voice;
	out.resolved_language = "en";

	const uint32_t max_sec = std::clamp(req.max_audio_seconds, kMinMaxTtsSec, kMaxMaxTtsSec);
	const uint32_t spf = snac_->samples_per_frame();
	const double frames_per_sec =
		static_cast<double>(cfg_.output_sample_rate) / static_cast<double>(spf);
	const uint64_t max_frames_u64 = static_cast<uint64_t>(
		std::ceil(static_cast<double>(max_sec) * frames_per_sec * req.speed));
	const uint32_t max_tokens = static_cast<uint32_t>(std::min<uint64_t>(
		cfg_.default_max_new_tokens, std::max<uint64_t>(7ull, max_frames_u64 * 7ull)));

	OrpheusGenParams gp;
	gp.prompt_ids = std::move(prompt_ids);
	gp.max_tokens = max_tokens;
	gp.temperature = (req.temperature >= 0.0f) ? req.temperature : cfg_.default_temperature;
	gp.top_p = (req.top_p >= 0.0f) ? req.top_p : cfg_.default_top_p;
	gp.repeat_penalty = (req.repetition_penalty >= 0.0f) ? req.repetition_penalty
	                                                     : cfg_.default_repetition_penalty;
	gp.seed = req.seed;
	gp.has_seed = req.has_seed;

	std::atomic<bool> cancel_flag{false};
	gp.cancel_flag = &cancel_flag;

	AudioWsola wsola;
	wsola.reset(cfg_.output_sample_rate, req.speed);
	const uint64_t noise_seed = req.has_seed ? req.seed : 0u;

	auto emit_pcm = [&](const float *samples, size_t n_samples) -> bool {
		if (n_samples == 0u)
			return true;
		std::vector<float> scaled;
		wsola.process(samples, n_samples, scaled);
		if (scaled.empty())
			return true;
		if (!req.on_pcm_chunk ||
		    out.pcm_24k.size() + scaled.size() <= kMaxStreamingResultSamples) {
			out.pcm_24k.insert(out.pcm_24k.end(), scaled.begin(), scaled.end());
		}
		if (req.on_pcm_chunk && !req.on_pcm_chunk(scaled.data(), scaled.size()))
			return false;
		return true;
	};

	std::vector<int32_t> frame_buf;
	frame_buf.reserve(kOrpheusTokensPerFrame);
	std::vector<int32_t> all_codes;
	uint32_t total_frames = 0u;
	bool stopped_on_eos = false;
	bool user_cancelled = false;
	int decode_rc = 0;
	std::string decode_err;
	std::vector<float> win_pcm;

	auto on_token = [&](int32_t tid) {
		if (cancel_flag.load(std::memory_order_relaxed))
			return;
		if (req.should_cancel && req.should_cancel()) {
			user_cancelled = true;
			cancel_flag.store(true, std::memory_order_relaxed);
			return;
		}
		if (orpheus_is_stop_token(tid)) {
			stopped_on_eos = true;
			cancel_flag.store(true, std::memory_order_relaxed);
			return;
		}
		if (tid < kOrpheusAudioTokenBase || tid > kOrpheusAudioTokenMax)
			return;
		frame_buf.push_back(tid);
		if (frame_buf.size() < kOrpheusTokensPerFrame)
			return;

		int32_t codes[kOrpheusTokensPerFrame]{};
		if (!orpheus_unpack_frame(frame_buf.data(), codes)) {
			frame_buf.clear();
			return;
		}
		frame_buf.clear();
		all_codes.insert(all_codes.end(), codes, codes + kOrpheusTokensPerFrame);
		++total_frames;

		if (total_frames >= 4u) {
			const int32_t *win =
				all_codes.data() + static_cast<size_t>(total_frames - 4u) * 7u;
			decode_rc = snac_->decode_frames(win, 4u, win_pcm, false, noise_seed,
			                                 &decode_err);
			if (decode_rc != 0) {
				cancel_flag.store(true, std::memory_order_relaxed);
				return;
			}
			const float *emit_ptr =
				(total_frames == 4u) ? win_pcm.data() : (win_pcm.data() + spf);
			const size_t emit_n = (total_frames == 4u) ? (2u * spf) : spf;
			if (!emit_pcm(emit_ptr, emit_n)) {
				user_cancelled = true;
				cancel_flag.store(true, std::memory_order_relaxed);
				return;
			}
		}
	};

	bool llm_cancelled = false;
	std::string gen_err;
	rc = stream_fn_(gp, on_token, llm_cancelled, &gen_err);
	if (decode_rc != 0)
		return fail_err(err, decode_rc,
		                decode_err.empty() ? "SNAC decode failed" : decode_err);
	if (rc != 0)
		return fail_err(err, rc, gen_err.empty() ? "Orpheus generation failed" : gen_err);
	if (user_cancelled || (llm_cancelled && !stopped_on_eos)) {
		out.cancelled = true;
		out.n_codec_frames = total_frames;
		out.duration_sec = static_cast<double>(out.pcm_24k.size()) /
		                   static_cast<double>(cfg_.output_sample_rate);
		return 0;
	}

	if (total_frames > 0u && total_frames < 4u) {
		decode_rc = snac_->decode_frames(all_codes.data(), total_frames, win_pcm, false,
		                                 noise_seed, &decode_err);
		if (decode_rc != 0)
			return fail_err(err, decode_rc,
			                decode_err.empty() ? "SNAC decode failed" : decode_err);
		if (!emit_pcm(win_pcm.data(), win_pcm.size())) {
			out.cancelled = true;
			out.n_codec_frames = total_frames;
			out.duration_sec = static_cast<double>(out.pcm_24k.size()) /
			                   static_cast<double>(cfg_.output_sample_rate);
			return 0;
		}
	} else if (total_frames >= 4u) {
		const int32_t *win = all_codes.data() + static_cast<size_t>(total_frames - 4u) * 7u;
		decode_rc = snac_->decode_frames(win, 4u, win_pcm, false, noise_seed, &decode_err);
		if (decode_rc != 0)
			return fail_err(err, decode_rc,
			                decode_err.empty() ? "SNAC decode failed" : decode_err);
		if (!emit_pcm(win_pcm.data() + 2u * spf, 2u * spf)) {
			out.cancelled = true;
			out.n_codec_frames = total_frames;
			out.duration_sec = static_cast<double>(out.pcm_24k.size()) /
			                   static_cast<double>(cfg_.output_sample_rate);
			return 0;
		}
	}

	std::vector<float> tail;
	wsola.flush(tail);
	if (!tail.empty()) {
		if (!req.on_pcm_chunk ||
		    out.pcm_24k.size() + tail.size() <= kMaxStreamingResultSamples) {
			out.pcm_24k.insert(out.pcm_24k.end(), tail.begin(), tail.end());
		}
		if (req.on_pcm_chunk && !req.on_pcm_chunk(tail.data(), tail.size())) {
			out.cancelled = true;
		}
	}

	out.n_codec_frames = total_frames;
	out.duration_sec = static_cast<double>(out.pcm_24k.size()) /
	                   static_cast<double>(cfg_.output_sample_rate);
	return 0;
}

} /* namespace cinder */
