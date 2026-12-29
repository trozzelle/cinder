/*
 * Cinder: engine/qwen3_tts_model.cpp
 *
 * Qwen3-TTS 12 Hz speech synthesis engine: prompt construction, autoregressive
 * Talker + CodePredictor sampling loop, streaming/batch vocoding, and WSOLA
 * speed adjustment.
 */
#include "modalities/tts/qwen3/qwen3_tts_model.h"

#include "modalities/audio/audio_wsola.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kStreamFirstChunkFrames = 4u;
constexpr uint32_t kStreamChunkStepFrames = 8u;
constexpr uint32_t kBatchChunkFrames = 128u;
constexpr uint32_t kVocoderLeftContextFrames = 25u;
constexpr size_t kMaxStreamingResultSamples = 24000u * 600u; /* 10 min @ 24 kHz */

int fail_err(std::string *err, int code, const std::string &msg)
{
	if (err)
		*err = msg;
	return code;
}

inline double silu_f64(double x)
{
	if (x >= 0.0)
		return x / (1.0 + std::exp(-x));
	const double e = std::exp(x);
	return x * (e / (1.0 + e));
}

void linear_f32(const TtsLinearF32 &lin, const float *in, float *out)
{
	const uint32_t out_dim = lin.out_dim;
	const uint32_t in_dim = lin.in_dim;
	const bool has_bias = (lin.bias.size() == out_dim);
	for (uint32_t o = 0u; o < out_dim; ++o) {
		double acc = has_bias ? static_cast<double>(lin.bias[o]) : 0.0;
		const float *row = &lin.weight[static_cast<size_t>(o) * in_dim];
		for (uint32_t i = 0u; i < in_dim; ++i)
			acc += static_cast<double>(row[i]) * static_cast<double>(in[i]);
		out[o] = static_cast<float>(acc);
	}
}

struct TtsPrng {
	uint64_t s[4]{};

	static uint64_t splitmix64(uint64_t &x)
	{
		x += 0x9e3779b97f4a7c15ull;
		uint64_t z = x;
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
		return z ^ (z >> 31);
	}

	void seed(uint64_t val)
	{
		uint64_t sm = val;
		for (int i = 0; i < 4; ++i)
			s[i] = splitmix64(sm);
		if ((s[0] | s[1] | s[2] | s[3]) == 0ull)
			s[0] = 0x9e3779b97f4a7c15ull;
	}

	static inline uint64_t rotl(uint64_t x, int k)
	{
		return (x << k) | (x >> (64 - k));
	}

	uint64_t next_u64()
	{
		const uint64_t result = rotl(s[1] * 5ull, 7) * 9ull;
		const uint64_t t = s[1] << 17;
		s[2] ^= s[0];
		s[3] ^= s[1];
		s[1] ^= s[2];
		s[0] ^= s[3];
		s[2] ^= t;
		s[3] = rotl(s[3], 45);
		return result;
	}

	double next_unit_f64()
	{
		return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
	}
};

int32_t argmax_finite(const std::vector<float> &logits)
{
	int32_t best_id = 0;
	float best_val = -std::numeric_limits<float>::infinity();
	bool found = false;
	for (size_t i = 0u; i < logits.size(); ++i) {
		const float v = logits[i];
		if (!std::isfinite(v))
			continue;
		if (!found || v > best_val) {
			best_val = v;
			best_id = static_cast<int32_t>(i);
			found = true;
		}
	}
	return best_id;
}

int32_t sample_tts_token(const std::vector<float> &logits, float temperature, int32_t top_k,
                         float top_p, TtsPrng &rng)
{
	if (logits.empty())
		return 0;
	if (!std::isfinite(temperature) || temperature <= 0.0f)
		return argmax_finite(logits);

	struct Cand {
		double score;
		int32_t id;
	};
	std::vector<Cand> cands;
	cands.reserve(logits.size());
	for (size_t i = 0u; i < logits.size(); ++i) {
		if (std::isfinite(logits[i]))
			cands.push_back({static_cast<double>(logits[i]), static_cast<int32_t>(i)});
	}
	if (cands.empty())
		return 0;

	auto desc_score = [](const Cand &a, const Cand &b) {
		if (a.score != b.score)
			return a.score > b.score;
		return a.id < b.id;
	};

	if (top_k > 0 && static_cast<size_t>(top_k) < cands.size()) {
		const size_t k = static_cast<size_t>(top_k);
		std::nth_element(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k),
		                 cands.end(), desc_score);
		cands.resize(k);
	}

	double max_l = cands[0].score;
	for (size_t i = 1u; i < cands.size(); ++i) {
		if (cands[i].score > max_l)
			max_l = cands[i].score;
	}

	const double inv_t = 1.0 / static_cast<double>(temperature);
	double sum = 0.0;
	for (Cand &c : cands) {
		const double p = std::exp((c.score - max_l) * inv_t);
		c.score = std::isfinite(p) ? p : 0.0;
		sum += c.score;
	}
	if (!(sum > 0.0) || !std::isfinite(sum))
		return argmax_finite(logits);

	for (Cand &c : cands)
		c.score /= sum;

	if (std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f && cands.size() > 1u) {
		std::sort(cands.begin(), cands.end(), desc_score);
		double cum = 0.0;
		size_t keep = 0u;
		for (size_t i = 0u; i < cands.size(); ++i) {
			cum += cands[i].score;
			keep = i + 1u;
			if (cum >= static_cast<double>(top_p))
				break;
		}
		cands.resize(std::max<size_t>(1u, keep));
		double norm_sum = 0.0;
		for (const Cand &c : cands)
			norm_sum += c.score;
		if (!(norm_sum > 0.0) || !std::isfinite(norm_sum))
			return cands[0].id;
		for (Cand &c : cands)
			c.score /= norm_sum;
	}

	const double u = rng.next_unit_f64();
	double cum = 0.0;
	for (size_t i = 0u; i < cands.size(); ++i) {
		cum += cands[i].score;
		if (u < cum)
			return cands[i].id;
	}
	return cands.back().id;
}

bool valid_text_tok(const Qwen3TtsConfig &cfg, int32_t id)
{
	return id >= 0 && static_cast<uint32_t>(id) < cfg.text_vocab_size;
}

bool valid_codec_tok(const Qwen3TtsConfig &cfg, int32_t id)
{
	return id >= 0 && static_cast<uint32_t>(id) < cfg.vocab_size;
}

bool valid_cp_tok(const Qwen3TtsConfig &cfg, int32_t id)
{
	return id >= 0 && static_cast<uint32_t>(id) < cfg.cp_vocab_size;
}

void add_vec(const float *a, const float *b, uint32_t dim, float *dst)
{
	for (uint32_t i = 0u; i < dim; ++i)
		dst[i] = a[i] + b[i];
}

void accum_vec(const float *src, uint32_t dim, float *dst)
{
	for (uint32_t i = 0u; i < dim; ++i)
		dst[i] += src[i];
}

} /* namespace */

int Qwen3TtsEngine::text_embed_proj(int32_t tid, float *dst, std::string *err) const
{
	if (!valid_text_tok(cfg_, tid)) {
		return fail_err(err, -EINVAL, "text token ID out of range: " + std::to_string(tid));
	}
	const uint32_t T = cfg_.text_hidden_size;
	const float *x = &emb_weights_.text_embedding[static_cast<size_t>(tid) * T];
	std::vector<float> mid(T, 0.0f);
	linear_f32(emb_weights_.text_proj_fc1, x, mid.data());
	for (uint32_t i = 0u; i < T; ++i)
		mid[i] = static_cast<float>(silu_f64(static_cast<double>(mid[i])));
	linear_f32(emb_weights_.text_proj_fc2, mid.data(), dst);
	return 0;
}

int Qwen3TtsEngine::init(const ModelStore &store, const Qwen3TtsConfig &cfg, const Tokenizer &tok,
                         std::unique_ptr<TtsBackend> backend, std::string *err)
{
	ready_ = false;
	if (!backend)
		return fail_err(err, -EINVAL, "TtsBackend must not be null");
	if (!cfg.valid())
		return fail_err(err, -EINVAL, "invalid Qwen3TtsConfig");
	if (!valid_text_tok(cfg, cfg.im_start_token_id) ||
	    !valid_text_tok(cfg, cfg.im_end_token_id) ||
	    !valid_text_tok(cfg, cfg.assistant_token_id)) {
		return fail_err(err, -EINVAL,
		                "chat special token IDs out of text_vocab_size range");
	}
	if (!valid_codec_tok(cfg, cfg.codec_think_id) ||
	    !valid_codec_tok(cfg, cfg.codec_nothink_id) ||
	    !valid_codec_tok(cfg, cfg.codec_think_bos_id) ||
	    !valid_codec_tok(cfg, cfg.codec_think_eos_id)) {
		return fail_err(err, -EINVAL, "codec think/eos token IDs out of vocab_size range");
	}

	int rc = backend->init(store, cfg, err);
	if (rc != 0)
		return rc;

	TtsHostWeights embs;
	rc = tts_load_embedding_tables(store, cfg, embs, err);
	if (rc != 0)
		return rc;

	const uint32_t H = cfg.hidden_size;
	const uint32_t T = cfg.text_hidden_size;
	if (embs.text_embedding.size() != static_cast<size_t>(cfg.text_vocab_size) * T)
		return fail_err(err, -EINVAL, "text_embedding size mismatch");
	if (embs.text_proj_fc1.out_dim != T || embs.text_proj_fc1.in_dim != T ||
	    embs.text_proj_fc1.weight.size() != static_cast<size_t>(T) * T) {
		return fail_err(err, -EINVAL, "text_proj_fc1 shape mismatch");
	}
	if (embs.text_proj_fc2.out_dim != H || embs.text_proj_fc2.in_dim != T ||
	    embs.text_proj_fc2.weight.size() != static_cast<size_t>(H) * T) {
		return fail_err(err, -EINVAL, "text_proj_fc2 shape mismatch");
	}
	if (embs.talker_codec_embedding.size() != static_cast<size_t>(cfg.vocab_size) * H)
		return fail_err(err, -EINVAL, "talker_codec_embedding size mismatch");
	if (embs.cp_codec_embeddings.size() != static_cast<size_t>(cfg.num_code_groups - 1u))
		return fail_err(err, -EINVAL, "cp_codec_embeddings group count mismatch");
	for (uint32_t g = 0u; g < cfg.num_code_groups - 1u; ++g) {
		if (embs.cp_codec_embeddings[g].size() !=
		    static_cast<size_t>(cfg.cp_vocab_size) * H) {
			return fail_err(err, -EINVAL, "cp_codec_embeddings group size mismatch");
		}
	}

	cfg_ = cfg;
	tok_ = tok;
	backend_ = std::move(backend);
	emb_weights_ = std::move(embs);

	tts_bos_emb_.resize(H);
	tts_eos_emb_.resize(H);
	tts_pad_emb_.resize(H);
	rc = text_embed_proj(cfg_.tts_bos_token_id, tts_bos_emb_.data(), err);
	if (rc != 0)
		return rc;
	rc = text_embed_proj(cfg_.tts_eos_token_id, tts_eos_emb_.data(), err);
	if (rc != 0)
		return rc;
	rc = text_embed_proj(cfg_.tts_pad_token_id, tts_pad_emb_.data(), err);
	if (rc != 0)
		return rc;

	newline_ids_ = tok_.encode("\n", false, false);
	ready_ = true;
	return 0;
}

int Qwen3TtsEngine::extract_voice_profile(const float *pcm_24k, size_t n_samples,
                                          std::string_view ref_text, bool x_vector_only,
                                          std::string_view profile_name,
                                          std::shared_ptr<const TtsVoiceProfile> &out_profile,
                                          std::string *err)
{
	out_profile.reset();
	if (!ready_ || !backend_)
		return fail_err(err, -EINVAL, "Qwen3TtsEngine is not initialized");
	if (!cfg_.is_base())
		return fail_err(err, -EINVAL, "voice cloning requires a Qwen3-TTS Base checkpoint");
	if (!pcm_24k || n_samples == 0u)
		return fail_err(err, -EINVAL, "reference audio is empty");
	const double dur_sec =
		static_cast<double>(n_samples) / static_cast<double>(cfg_.spk_sample_rate);
	if (dur_sec < static_cast<double>(kMinRefAudioSec))
		return fail_err(err, -EINVAL,
		                "reference audio is shorter than minimum 0.5 seconds");
	if (dur_sec > static_cast<double>(kMaxMaxRefAudioSec))
		return fail_err(err, -EINVAL, "reference audio exceeds maximum duration");

	const std::string trimmed_ref(tts_trim_sv(ref_text));
	const bool eff_xvec_only = x_vector_only || trimmed_ref.empty();

	const std::string key = tts_voice_cache_key(pcm_24k, n_samples, trimmed_ref, eff_xvec_only);
	if (profile_name.empty()) {
		auto hit = voice_cache_.lookup_lru(key);
		if (hit) {
			out_profile = std::move(hit);
			return 0;
		}
	}

	auto prof = std::make_shared<TtsVoiceProfile>();
	prof->name = tts_ascii_lower(tts_trim_sv(profile_name));
	prof->ref_text = trimmed_ref;
	prof->x_vector_only = eff_xvec_only;
	prof->ref_duration_sec = dur_sec;

	int rc = backend_->extract_speaker_embedding(pcm_24k, n_samples, prof->speaker_embedding,
	                                             err);
	if (rc != 0)
		return rc;
	if (prof->speaker_embedding.size() != cfg_.hidden_size)
		return fail_err(err, -EINVAL, "extracted speaker_embedding dimension mismatch");

	if (!eff_xvec_only) {
		TtsIclRef icl;
		icl.ref_text_ids = tok_.encode(trimmed_ref, false, false);
		if (icl.ref_text_ids.empty())
			return fail_err(err, -EINVAL, "ref_text produced zero tokens");
		for (int32_t tid : icl.ref_text_ids) {
			if (!valid_text_tok(cfg_, tid))
				return fail_err(err, -EINVAL,
				                "ref_text token ID out of text_vocab_size");
		}
		rc = backend_->encode_audio_codes(pcm_24k, n_samples, icl.ref_codec_frames,
		                                  icl.n_ref_frames, err);
		if (rc != 0)
			return rc;
		if (icl.n_ref_frames == 0u ||
		    icl.ref_codec_frames.size() !=
		            static_cast<size_t>(icl.n_ref_frames) * cfg_.num_code_groups) {
			return fail_err(err, -EINVAL,
			                "speech_tokenizer encoder returned invalid codec frames");
		}
		prof->icl_ref = std::move(icl);
	}

	if (profile_name.empty())
		voice_cache_.insert_lru(key, prof);
	out_profile = std::move(prof);
	return 0;
}

int Qwen3TtsEngine::register_voice_profile(const std::string &name, const float *pcm_24k,
                                           size_t n_samples, std::string_view ref_text,
                                           bool x_vector_only, std::string *err)
{
	const std::string norm_name = tts_ascii_lower(tts_trim_sv(name));
	if (!tts_valid_voice_profile_name(norm_name))
		return fail_err(err, -EINVAL,
		                "invalid voice name (expected 1..64 ASCII [a-zA-Z0-9_-])");
	std::shared_ptr<const TtsVoiceProfile> prof;
	int rc = extract_voice_profile(pcm_24k, n_samples, ref_text, x_vector_only, norm_name, prof,
	                               err);
	if (rc != 0)
		return rc;
	return voice_cache_.register_named(norm_name, std::move(prof), err);
}

bool Qwen3TtsEngine::remove_voice_profile(std::string_view name)
{
	return voice_cache_.remove_named(name);
}

std::vector<std::shared_ptr<const TtsVoiceProfile>> Qwen3TtsEngine::list_voice_profiles() const
{
	return voice_cache_.list_named();
}

TtsVoiceCacheStats Qwen3TtsEngine::voice_cache_stats() const
{
	return voice_cache_.stats();
}

int Qwen3TtsEngine::synthesize(const TtsRequest &req, TtsResult &out, std::string *err)
{
	out = TtsResult();
	out.sample_rate = cfg_.output_sample_rate;
	if (!ready_ || !backend_)
		return fail_err(err, -EINVAL, "Qwen3TtsEngine is not initialized");
	if (tts_trim_sv(req.input).empty())
		return fail_err(err, -EINVAL, "input text must not be empty");
	if (!std::isfinite(req.speed) || req.speed < kMinTtsSpeed || req.speed > kMaxTtsSpeed)
		return fail_err(err, -EINVAL, "speed must be in [0.25, 4.0]");
	if (std::isnan(req.temperature) || std::isnan(req.top_p) ||
	    std::isnan(req.repetition_penalty) || std::isnan(req.subtalker_temperature) ||
	    std::isnan(req.subtalker_top_p)) {
		return fail_err(err, -EINVAL, "sampling parameters must not be NaN");
	}
	if ((req.temperature >= 0.0f && !std::isfinite(req.temperature)) ||
	    (req.top_p >= 0.0f && !std::isfinite(req.top_p)) ||
	    (req.repetition_penalty >= 0.0f && !std::isfinite(req.repetition_penalty)) ||
	    (req.subtalker_temperature >= 0.0f && !std::isfinite(req.subtalker_temperature)) ||
	    (req.subtalker_top_p >= 0.0f && !std::isfinite(req.subtalker_top_p))) {
		return fail_err(err, -EINVAL, "sampling parameters must be finite");
	}

	bool lang_valid = false;
	std::string resolved_lang;
	int32_t lang_id = cfg_.resolve_language_id(req.language, lang_valid, &resolved_lang);
	if (!lang_valid)
		return fail_err(err, -EINVAL, "unknown language: " + req.language);
	if (lang_id >= 0 && !valid_codec_tok(cfg_, lang_id))
		return fail_err(err, -EINVAL, "resolved language token ID out of range");

	const uint32_t H = cfg_.hidden_size;
	const uint32_t G = cfg_.num_code_groups;

	std::string resolved_voice;
	const float *speaker_emb_ptr = nullptr;
	std::shared_ptr<const TtsVoiceProfile> resolved_profile;
	const TtsIclRef *active_icl_ref = nullptr;

	if (!cfg_.is_base() && !req.ref_audio_pcm_24k.empty()) {
		return fail_err(err, -EINVAL,
		                "ref_audio voice cloning is only supported on Qwen3-TTS Base "
		                "checkpoints");
	}

	if (cfg_.is_custom_voice()) {
		const int32_t spk_id = cfg_.resolve_speaker_id(req.voice, &resolved_voice);
		if (spk_id < 0 || !valid_codec_tok(cfg_, spk_id))
			return fail_err(err, -EINVAL, "unknown voice: " + req.voice);
		speaker_emb_ptr =
			&emb_weights_.talker_codec_embedding[static_cast<size_t>(spk_id) * H];
		if (resolved_lang == "auto" || resolved_lang == "chinese") {
			const auto dit = cfg_.spk_is_dialect.find(resolved_voice);
			if (dit != cfg_.spk_is_dialect.end() && !dit->second.empty()) {
				const auto lit = cfg_.codec_language_id.find(dit->second);
				if (lit != cfg_.codec_language_id.end()) {
					if (!valid_codec_tok(cfg_, lit->second)) {
						return fail_err(err, -EINVAL,
						                "resolved dialect language token "
						                "ID out of range");
					}
					lang_id = lit->second;
					resolved_lang = dit->second;
				}
			}
		}
	} else if (cfg_.is_base()) {
		if (req.speaker_embedding.has_value()) {
			if (req.speaker_embedding->size() != H)
				return fail_err(err, -EINVAL,
				                "speaker_embedding dimension mismatch");
			for (float v : *req.speaker_embedding) {
				if (!std::isfinite(v))
					return fail_err(
						err, -EINVAL,
						"speaker_embedding contains non-finite values");
			}
			speaker_emb_ptr = req.speaker_embedding->data();
			if (req.icl_ref.has_value())
				active_icl_ref = &(*req.icl_ref);
			resolved_voice = req.voice.empty() ? "base" : req.voice;
		} else if (!req.ref_audio_pcm_24k.empty()) {
			int prc = extract_voice_profile(req.ref_audio_pcm_24k.data(),
			                                req.ref_audio_pcm_24k.size(), req.ref_text,
			                                req.x_vector_only, std::string_view{},
			                                resolved_profile, err);
			if (prc != 0)
				return prc;
			speaker_emb_ptr = resolved_profile->speaker_embedding.data();
			if (resolved_profile->icl_ref.has_value())
				active_icl_ref = &(*resolved_profile->icl_ref);
			resolved_voice = req.voice.empty() ? "cloned" : req.voice;
		} else if (!tts_trim_sv(req.voice).empty()) {
			resolved_profile = voice_cache_.lookup_named(req.voice);
			if (!resolved_profile) {
				return fail_err(err, -EINVAL,
				                "unknown Base voice profile '" + req.voice +
				                        "' (register via /v1/audio/voices or "
				                        "provide ref_audio)");
			}
			speaker_emb_ptr = resolved_profile->speaker_embedding.data();
			if (resolved_profile->icl_ref.has_value())
				active_icl_ref = &(*resolved_profile->icl_ref);
			resolved_voice = resolved_profile->name;
		} else {
			return fail_err(err, -ENOTSUP,
			                "Qwen3-TTS Base mode requires ref_audio, a registered "
			                "voice profile, or speaker_embedding");
		}
	} else {
		resolved_voice = req.voice.empty() ? "voice_design" : req.voice;
	}

	if (active_icl_ref == nullptr && req.icl_ref.has_value())
		active_icl_ref = &(*req.icl_ref);

	if (active_icl_ref != nullptr) {
		const TtsIclRef &icl = *active_icl_ref;
		if (icl.ref_codec_frames.size() != static_cast<size_t>(icl.n_ref_frames) * G)
			return fail_err(err, -EINVAL, "icl_ref codec frame buffer size mismatch");
		for (int32_t tid : icl.ref_text_ids) {
			if (!valid_text_tok(cfg_, tid))
				return fail_err(err, -EINVAL, "icl_ref text token ID out of range");
		}
		const uint32_t max_c0 = std::min(cfg_.vocab_size, cfg_.dec_codebook_size);
		for (uint32_t f = 0u; f < icl.n_ref_frames; ++f) {
			const int32_t *fr = &icl.ref_codec_frames[static_cast<size_t>(f) * G];
			if (fr[0] < 0 || static_cast<uint32_t>(fr[0]) >= max_c0)
				return fail_err(err, -EINVAL,
				                "icl_ref codec_0 token ID out of range");
			for (uint32_t g = 1u; g < G; ++g) {
				if (!valid_cp_tok(cfg_, fr[g]))
					return fail_err(err, -EINVAL,
					                "icl_ref codebook token ID out of range");
			}
		}
	}

	if (req.should_cancel && req.should_cancel()) {
		out.cancelled = true;
		return -ECANCELED;
	}

	const std::vector<int32_t> target_ids = tok_.encode(req.input, false, false);
	if (target_ids.empty())
		return fail_err(err, -EINVAL, "input text produced zero tokens");
	for (int32_t tid : target_ids) {
		if (!valid_text_tok(cfg_, tid))
			return fail_err(err, -EINVAL, "input token ID out of text_vocab_size");
	}

	std::vector<float> prompt_embeds;
	auto push_text_only = [&](int32_t tid) -> int {
		const size_t off = prompt_embeds.size();
		prompt_embeds.resize(off + H);
		return text_embed_proj(tid, prompt_embeds.data() + off, err);
	};
	auto codec_row = [&](int32_t cid) -> const float * {
		return &emb_weights_.talker_codec_embedding[static_cast<size_t>(cid) * H];
	};
	auto push_summed = [&](const float *text_v, const float *codec_v) {
		const size_t off = prompt_embeds.size();
		prompt_embeds.resize(off + H);
		add_vec(text_v, codec_v, H, prompt_embeds.data() + off);
	};

	/* 1. Optional instruction block: "<|im_start|>user\n" + instructions + "<|im_end|>\n" */
	if (!tts_trim_sv(req.instructions).empty()) {
		if (push_text_only(cfg_.im_start_token_id) != 0)
			return -EINVAL;
		const std::vector<int32_t> user_nl = tok_.encode("user\n", false, false);
		for (int32_t tid : user_nl) {
			if (push_text_only(tid) != 0)
				return -EINVAL;
		}
		const std::vector<int32_t> inst_ids = tok_.encode(req.instructions, false, false);
		for (int32_t tid : inst_ids) {
			if (push_text_only(tid) != 0)
				return -EINVAL;
		}
		if (push_text_only(cfg_.im_end_token_id) != 0)
			return -EINVAL;
		for (int32_t tid : newline_ids_) {
			if (push_text_only(tid) != 0)
				return -EINVAL;
		}
	}

	/* 2. Role prefix: [im_start, assistant, newline] -> text_proj only */
	if (push_text_only(cfg_.im_start_token_id) != 0 ||
	    push_text_only(cfg_.assistant_token_id) != 0) {
		return -EINVAL;
	}
	for (int32_t tid : newline_ids_) {
		if (push_text_only(tid) != 0)
			return -EINVAL;
	}

	/* 3. Codec prefix */
	std::vector<const float *> codec_prefix;
	codec_prefix.reserve(6u);
	if (lang_id >= 0) {
		codec_prefix.push_back(codec_row(cfg_.codec_think_id));
		codec_prefix.push_back(codec_row(cfg_.codec_think_bos_id));
		codec_prefix.push_back(codec_row(lang_id));
		codec_prefix.push_back(codec_row(cfg_.codec_think_eos_id));
	} else {
		codec_prefix.push_back(codec_row(cfg_.codec_nothink_id));
		codec_prefix.push_back(codec_row(cfg_.codec_think_bos_id));
		codec_prefix.push_back(codec_row(cfg_.codec_think_eos_id));
	}
	if (speaker_emb_ptr != nullptr)
		codec_prefix.push_back(speaker_emb_ptr);
	codec_prefix.push_back(codec_row(cfg_.codec_pad_id));

	for (size_t i = 0u; i < codec_prefix.size(); ++i) {
		const float *t_emb = tts_pad_emb_.data();
		if (i + 1u == codec_prefix.size())
			t_emb = tts_bos_emb_.data();
		push_summed(t_emb, codec_prefix[i]);
	}

	/* 4. Target text (non_streaming_mode = true) or ICL splice */
	std::vector<float> tmp_text(H, 0.0f);
	std::vector<float> tmp_codec(H, 0.0f);
	const float *pad_codec_v = codec_row(cfg_.codec_pad_id);
	const float *bos_codec_v = codec_row(cfg_.codec_bos_id);

	if (active_icl_ref != nullptr) {
		const TtsIclRef &icl = *active_icl_ref;
		for (int32_t tid : icl.ref_text_ids) {
			if (text_embed_proj(tid, tmp_text.data(), err) != 0)
				return -EINVAL;
			push_summed(tmp_text.data(), pad_codec_v);
		}
		for (int32_t tid : target_ids) {
			if (text_embed_proj(tid, tmp_text.data(), err) != 0)
				return -EINVAL;
			push_summed(tmp_text.data(), pad_codec_v);
		}
		push_summed(tts_eos_emb_.data(), pad_codec_v);
		push_summed(tts_pad_emb_.data(), bos_codec_v);
		for (uint32_t f = 0u; f < icl.n_ref_frames; ++f) {
			const int32_t *fr = &icl.ref_codec_frames[static_cast<size_t>(f) * G];
			const float *c0 = codec_row(fr[0]);
			std::copy(c0, c0 + H, tmp_codec.begin());
			for (uint32_t g = 0u; g < G - 1u; ++g) {
				const float *cg = &emb_weights_.cp_codec_embeddings
				                           [g][static_cast<size_t>(fr[g + 1u]) * H];
				accum_vec(cg, H, tmp_codec.data());
			}
			push_summed(tts_pad_emb_.data(), tmp_codec.data());
		}
	} else {
		for (int32_t tid : target_ids) {
			if (text_embed_proj(tid, tmp_text.data(), err) != 0)
				return -EINVAL;
			push_summed(tmp_text.data(), pad_codec_v);
		}
		push_summed(tts_eos_emb_.data(), pad_codec_v);
		push_summed(tts_pad_emb_.data(), bos_codec_v);
	}

	const uint32_t n_prompt_tokens = static_cast<uint32_t>(prompt_embeds.size() / H);
	if (n_prompt_tokens >= cfg_.max_position_embeddings)
		return fail_err(err, -EINVAL, "TTS prompt exceeds max_position_embeddings");

	uint32_t eff_sec = req.max_audio_seconds;
	if (eff_sec == 0u)
		eff_sec = kDefaultMaxTtsSec;
	eff_sec = std::clamp(eff_sec, kMinMaxTtsSec, kMaxMaxTtsSec);

	uint32_t max_frames = static_cast<uint32_t>(
		std::max(1.0, std::ceil(static_cast<double>(eff_sec) * cfg_.frame_rate_hz())));
	if (cfg_.default_max_new_tokens > 0u)
		max_frames = std::min(max_frames, cfg_.default_max_new_tokens);
	max_frames = std::min(max_frames, cfg_.max_position_embeddings - n_prompt_tokens);

	const float temp = (req.temperature >= 0.0f) ? req.temperature : cfg_.default_temperature;
	const float top_p = (req.top_p >= 0.0f) ? req.top_p : cfg_.default_top_p;
	const int32_t top_k = (req.top_k >= 0) ? req.top_k : cfg_.default_top_k;
	float rep_pen = cfg_.default_repetition_penalty;
	if (req.repetition_penalty >= 0.0f)
		rep_pen = req.repetition_penalty;

	float sub_temp = cfg_.subtalker_temperature;
	if (req.subtalker_temperature >= 0.0f)
		sub_temp = req.subtalker_temperature;
	float sub_top_p = cfg_.subtalker_top_p;
	if (req.subtalker_top_p >= 0.0f)
		sub_top_p = req.subtalker_top_p;
	int32_t sub_top_k = cfg_.subtalker_top_k;
	if (req.subtalker_top_k >= 0)
		sub_top_k = req.subtalker_top_k;

	TtsPrng rng;
	if (req.has_seed) {
		rng.seed(req.seed);
	} else {
		std::random_device rd;
		const uint64_t rseed =
			(static_cast<uint64_t>(rd()) << 32) | static_cast<uint64_t>(rd());
		rng.seed(rseed);
	}

	const bool streaming = static_cast<bool>(req.on_pcm_chunk);
	AudioWsola wsola;
	wsola.reset(cfg_.output_sample_rate, req.speed);

	std::vector<int32_t> all_codes;
	std::vector<uint8_t> code0_seen(cfg_.vocab_size, 0u);
	std::vector<int32_t> code0_history;
	all_codes.reserve(static_cast<size_t>(std::min<uint32_t>(max_frames, 512u)) * G);

	std::vector<float> last_hidden;
	std::vector<float> talker_logits;
	std::vector<float> cp_logits;
	std::vector<float> cp_in(static_cast<size_t>(2u) * H, 0.0f);
	std::vector<float> next_emb(H, 0.0f);

	std::vector<float> raw_chunk;
	std::vector<float> stretched_chunk;
	size_t total_emitted_samples = 0u;

	auto push_output_pcm = [&](const std::vector<float> &samples) -> int {
		if (samples.empty())
			return 0;
		total_emitted_samples += samples.size();
		if (!streaming ||
		    out.pcm_24k.size() + samples.size() <= kMaxStreamingResultSamples) {
			out.pcm_24k.insert(out.pcm_24k.end(), samples.begin(), samples.end());
		}
		if (streaming) {
			if (!req.on_pcm_chunk(samples.data(), samples.size())) {
				out.cancelled = true;
				return -ECANCELED;
			}
		}
		return 0;
	};

	std::vector<int32_t> decode_scratch;
	auto decode_and_push = [&](uint32_t start_frame, uint32_t end_frame) -> int {
		if (end_frame <= start_frame)
			return 0;
		uint32_t ctx_start = 0u;
		if (start_frame > kVocoderLeftContextFrames)
			ctx_start = start_frame - kVocoderLeftContextFrames;
		const uint32_t ctx_frames = end_frame - ctx_start;
		uint32_t ref_ctx = 0u;
		const int32_t *codes_ptr = &all_codes[static_cast<size_t>(ctx_start) * G];
		uint32_t total_frames = ctx_frames;
		if (active_icl_ref != nullptr && start_frame < kVocoderLeftContextFrames &&
		    active_icl_ref->n_ref_frames > 0u) {
			ref_ctx = std::min<uint32_t>(kVocoderLeftContextFrames - start_frame,
			                             active_icl_ref->n_ref_frames);
			const uint32_t ref_off = active_icl_ref->n_ref_frames - ref_ctx;
			decode_scratch.resize(static_cast<size_t>(ref_ctx + ctx_frames) * G);
			std::copy_n(active_icl_ref->ref_codec_frames.data() +
			                    static_cast<size_t>(ref_off) * G,
			            static_cast<size_t>(ref_ctx) * G, decode_scratch.data());
			std::copy_n(codes_ptr, static_cast<size_t>(ctx_frames) * G,
			            decode_scratch.data() + static_cast<size_t>(ref_ctx) * G);
			codes_ptr = decode_scratch.data();
			total_frames = ref_ctx + ctx_frames;
		}
		int drc = backend_->decode_audio_codes(codes_ptr, total_frames, raw_chunk, err);
		if (drc != 0)
			return drc;
		const size_t skip = static_cast<size_t>(ref_ctx + (start_frame - ctx_start)) *
		                    static_cast<size_t>(cfg_.decode_upsample_rate);
		if (skip >= raw_chunk.size())
			return 0;
		wsola.process(raw_chunk.data() + skip, raw_chunk.size() - skip, stretched_chunk);
		return push_output_pcm(stretched_chunk);
	};

	backend_->reset_talker_kv();
	int rc = backend_->talker_forward(prompt_embeds.data(), n_prompt_tokens, 0u, last_hidden,
	                                  talker_logits, err);
	if (rc != 0)
		return rc;
	if (last_hidden.size() != H || talker_logits.size() != cfg_.vocab_size)
		return fail_err(err, -EINVAL, "talker_forward returned unexpected dimensions");

	uint32_t talker_pos = n_prompt_tokens;
	uint32_t n_frames = 0u;
	uint32_t emitted_frames = 0u;
	uint32_t next_stream_target = kStreamFirstChunkFrames;
	const uint32_t mask_start = (cfg_.vocab_size > 1024u) ? (cfg_.vocab_size - 1024u) : 0u;
	const float neg_inf = -std::numeric_limits<float>::infinity();

	for (uint32_t t = 0u; t < max_frames; ++t) {
		if (req.should_cancel && req.should_cancel()) {
			out.cancelled = true;
			return -ECANCELED;
		}

		for (uint32_t v = mask_start; v < cfg_.vocab_size; ++v) {
			if (static_cast<int32_t>(v) == cfg_.codec_eos_token_id && t >= 2u)
				continue;
			talker_logits[v] = neg_inf;
		}
		if (t < 2u && valid_codec_tok(cfg_, cfg_.codec_eos_token_id))
			talker_logits[static_cast<size_t>(cfg_.codec_eos_token_id)] = neg_inf;

		if (rep_pen > 0.0f && rep_pen != 1.0f) {
			for (int32_t prev : code0_history) {
				if (!valid_codec_tok(cfg_, prev))
					continue;
				float &l = talker_logits[static_cast<size_t>(prev)];
				if (!std::isfinite(l))
					continue;
				l = (l > 0.0f) ? (l / rep_pen) : (l * rep_pen);
			}
		}

		const int32_t code0 = sample_tts_token(talker_logits, temp, top_k, top_p, rng);
		if (!valid_codec_tok(cfg_, code0))
			return fail_err(err, -EINVAL, "sampled code_0 out of vocab range");
		if (code0 == cfg_.codec_eos_token_id)
			break;

		if (code0_seen[static_cast<size_t>(code0)] == 0u) {
			code0_seen[static_cast<size_t>(code0)] = 1u;
			code0_history.push_back(code0);
		}

		const size_t frame_off = all_codes.size();
		all_codes.resize(frame_off + G);
		all_codes[frame_off] = code0;

		backend_->reset_code_predictor_kv();
		const float *c0_emb = codec_row(code0);
		std::copy(last_hidden.begin(), last_hidden.end(), cp_in.begin());
		std::copy(c0_emb, c0_emb + H, cp_in.begin() + static_cast<ptrdiff_t>(H));

		std::copy(tts_pad_emb_.begin(), tts_pad_emb_.end(), next_emb.begin());
		accum_vec(c0_emb, H, next_emb.data());

		for (uint32_t g = 0u; g < G - 1u; ++g) {
			if (g == 0u) {
				rc = backend_->code_predictor_step(cp_in.data(), 2u, 0u, 0u,
				                                   cp_logits, err);
			} else {
				const int32_t prev_cg = all_codes[frame_off + g];
				const float *prev_cg_emb =
					&emb_weights_.cp_codec_embeddings
						 [g - 1u][static_cast<size_t>(prev_cg) * H];
				rc = backend_->code_predictor_step(prev_cg_emb, 1u, g + 1u, g,
				                                   cp_logits, err);
			}
			if (rc != 0)
				return rc;
			if (cp_logits.size() != cfg_.cp_vocab_size) {
				return fail_err(err, -EINVAL,
				                "code_predictor_step returned unexpected logits");
			}
			const int32_t code_g1 =
				sample_tts_token(cp_logits, sub_temp, sub_top_k, sub_top_p, rng);
			if (!valid_cp_tok(cfg_, code_g1)) {
				return fail_err(err, -EINVAL,
				                "sampled codebook token out of cp_vocab_size");
			}
			all_codes[frame_off + 1u + g] = code_g1;
			const float *cg1_emb =
				&emb_weights_
					 .cp_codec_embeddings[g][static_cast<size_t>(code_g1) * H];
			accum_vec(cg1_emb, H, next_emb.data());
		}

		++n_frames;

		if (streaming && n_frames >= next_stream_target) {
			rc = decode_and_push(emitted_frames, n_frames);
			if (rc != 0)
				return rc;
			emitted_frames = n_frames;
			next_stream_target += kStreamChunkStepFrames;
		}

		if (t + 1u < max_frames) {
			rc = backend_->talker_forward(next_emb.data(), 1u, talker_pos, last_hidden,
			                              talker_logits, err);
			if (rc != 0)
				return rc;
			if (last_hidden.size() != H || talker_logits.size() != cfg_.vocab_size) {
				return fail_err(err, -EINVAL,
				                "talker_forward returned unexpected dimensions");
			}
			++talker_pos;
		}
	}

	if (req.should_cancel && req.should_cancel()) {
		out.cancelled = true;
		return -ECANCELED;
	}

	if (streaming) {
		if (emitted_frames < n_frames) {
			rc = decode_and_push(emitted_frames, n_frames);
			if (rc != 0)
				return rc;
		}
		wsola.flush(stretched_chunk);
		rc = push_output_pcm(stretched_chunk);
		if (rc != 0)
			return rc;
	} else if (n_frames > 0u) {
		for (uint32_t start = 0u; start < n_frames; start += kBatchChunkFrames) {
			if (req.should_cancel && req.should_cancel()) {
				out.cancelled = true;
				return -ECANCELED;
			}
			const uint32_t end = std::min(n_frames, start + kBatchChunkFrames);
			rc = decode_and_push(start, end);
			if (rc != 0)
				return rc;
		}
		wsola.flush(stretched_chunk);
		rc = push_output_pcm(stretched_chunk);
		if (rc != 0)
			return rc;
	}

	out.sample_rate = cfg_.output_sample_rate;
	out.n_codec_frames = n_frames;
	if (cfg_.output_sample_rate > 0u) {
		out.duration_sec = static_cast<double>(total_emitted_samples) /
		                   static_cast<double>(cfg_.output_sample_rate);
	}
	out.resolved_voice = resolved_voice;
	out.resolved_language = resolved_lang;
	out.cancelled = false;
	return 0;
}

} /* namespace cinder */
