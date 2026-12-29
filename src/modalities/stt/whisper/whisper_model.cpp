/*
 * Cinder: engine/whisper_model.cpp
 *
 * Whisper language/special-token resolution, OpenAI timestamp logit rules,
 * zlib compression-ratio quality heuristics, temperature fallback, long-form
 * sliding-window decoding, and JSON / verbose_json / SRT / VTT / text formatters.
 */
#include "modalities/stt/whisper/whisper_model.h"

#include "modalities/audio/audio_mel.h"
#include "base/json.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cinder
{
namespace
{

struct LangAlias {
	const char *code;
	const char *name;
};

/* Standard 99 OpenAI Whisper language codes + English names. */
constexpr LangAlias kWhisperLanguages[] = {
	{"en", "english"},     {"zh", "chinese"},    {"de", "german"},
	{"es", "spanish"},     {"ru", "russian"},    {"ko", "korean"},
	{"fr", "french"},      {"ja", "japanese"},   {"pt", "portuguese"},
	{"tr", "turkish"},     {"pl", "polish"},     {"ca", "catalan"},
	{"nl", "dutch"},       {"ar", "arabic"},     {"sv", "swedish"},
	{"it", "italian"},     {"id", "indonesian"}, {"hi", "hindi"},
	{"fi", "finnish"},     {"vi", "vietnamese"}, {"he", "hebrew"},
	{"uk", "ukrainian"},   {"el", "greek"},      {"ms", "malay"},
	{"cs", "czech"},       {"ro", "romanian"},   {"da", "danish"},
	{"hu", "hungarian"},   {"ta", "tamil"},      {"no", "norwegian"},
	{"th", "thai"},        {"ur", "urdu"},       {"hr", "croatian"},
	{"bg", "bulgarian"},   {"lt", "lithuanian"}, {"la", "latin"},
	{"mi", "maori"},       {"ml", "malayalam"},  {"cy", "welsh"},
	{"sk", "slovak"},      {"te", "telugu"},     {"fa", "persian"},
	{"lv", "latvian"},     {"bn", "bengali"},    {"sr", "serbian"},
	{"az", "azerbaijani"}, {"sl", "slovenian"},  {"kn", "kannada"},
	{"et", "estonian"},    {"mk", "macedonian"}, {"br", "breton"},
	{"eu", "basque"},      {"is", "icelandic"},  {"hy", "armenian"},
	{"ne", "nepali"},      {"mn", "mongolian"},  {"bs", "bosnian"},
	{"kk", "kazakh"},      {"sq", "albanian"},   {"sw", "swahili"},
	{"gl", "galician"},    {"mr", "marathi"},    {"pa", "punjabi"},
	{"si", "sinhala"},     {"km", "khmer"},      {"sn", "shona"},
	{"yo", "yoruba"},      {"so", "somali"},     {"af", "afrikaans"},
	{"oc", "occitan"},     {"ka", "georgian"},   {"be", "belarusian"},
	{"tg", "tajik"},       {"sd", "sindhi"},     {"gu", "gujarati"},
	{"am", "amharic"},     {"yi", "yiddish"},    {"lo", "lao"},
	{"uz", "uzbek"},       {"fo", "faroese"},    {"ht", "haitian creole"},
	{"ps", "pashto"},      {"tk", "turkmen"},    {"nn", "nynorsk"},
	{"mt", "maltese"},     {"sa", "sanskrit"},   {"lb", "luxembourgish"},
	{"my", "myanmar"},     {"bo", "tibetan"},    {"tl", "tagalog"},
	{"mg", "malagasy"},    {"as", "assamese"},   {"tt", "tatar"},
	{"haw", "hawaiian"},   {"ln", "lingala"},    {"ha", "hausa"},
	{"ba", "bashkir"},     {"jw", "javanese"},   {"su", "sundanese"},
	{"yue", "cantonese"},
};

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string lower_trimmed(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1u);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1u);
	std::string out(s.size(), '\0');
	for (size_t i = 0u; i < s.size(); ++i)
		out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
	return out;
}

std::string trim_copy(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1u);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1u);
	return std::string(s);
}

int32_t find_tok_id(const Tokenizer &tok, const char *piece)
{
	const int32_t sp = tok.find_special_token_id(piece);
	if (sp >= 0)
		return sp;
	const std::vector<int32_t> enc =
		tok.encode(piece, /*add_bos=*/false, /*parse_special=*/true);
	if (enc.size() == 1u && tok.decode_token(enc[0]) == piece)
		return enc[0];
	return -1;
}

bool is_timestamp_token(const WhisperConfig &cfg, int32_t id)
{
	return cfg.timestamp_begin_id >= 0 && id >= cfg.timestamp_begin_id &&
	       id < cfg.timestamp_begin_id + static_cast<int32_t>(cfg.num_timestamp_tokens);
}

double timestamp_token_sec(const WhisperConfig &cfg, int32_t id)
{
	return static_cast<double>(id - cfg.timestamp_begin_id) * 0.02;
}

float log_sum_exp(const float *vals, size_t n)
{
	float m = -std::numeric_limits<float>::infinity();
	for (size_t i = 0u; i < n; ++i) {
		if (vals[i] > m)
			m = vals[i];
	}
	if (!std::isfinite(m))
		return -std::numeric_limits<float>::infinity();
	double s = 0.0;
	for (size_t i = 0u; i < n; ++i) {
		if (std::isfinite(vals[i]))
			s += std::exp(static_cast<double>(vals[i] - m));
	}
	return (s > 0.0) ? static_cast<float>(static_cast<double>(m) + std::log(s))
	                 : -std::numeric_limits<float>::infinity();
}

int32_t sample_token_and_logprob(const std::vector<float> &logits, float temperature,
                                 std::mt19937_64 &rng, float &out_logprob)
{
	const size_t V = logits.size();
	float max_l = -std::numeric_limits<float>::infinity();
	size_t best_i = 0u;
	for (size_t i = 0u; i < V; ++i) {
		if (std::isfinite(logits[i]) && logits[i] > max_l) {
			max_l = logits[i];
			best_i = i;
		}
	}
	if (!std::isfinite(max_l)) {
		out_logprob = -100.0f;
		return 0;
	}
	/* Compute exact log_softmax at temperature=1.0 for OpenAI avg_logprob scoring. */
	const float lse_1 = log_sum_exp(logits.data(), V);
	if (temperature <= 0.0f) {
		out_logprob = logits[best_i] - lse_1;
		return static_cast<int32_t>(best_i);
	}
	const double inv_t = 1.0 / static_cast<double>(temperature);
	std::vector<double> probs(V, 0.0);
	double sum = 0.0;
	for (size_t i = 0u; i < V; ++i) {
		if (std::isfinite(logits[i])) {
			const double p = std::exp(
				(static_cast<double>(logits[i]) - static_cast<double>(max_l)) *
				inv_t);
			probs[i] = p;
			sum += p;
		}
	}
	if (sum <= 0.0) {
		out_logprob = logits[best_i] - lse_1;
		return static_cast<int32_t>(best_i);
	}
	std::uniform_real_distribution<double> uni(0.0, sum);
	double r = uni(rng);
	size_t chosen = best_i;
	for (size_t i = 0u; i < V; ++i) {
		if (probs[i] <= 0.0)
			continue;
		if (r <= probs[i]) {
			chosen = i;
			break;
		}
		r -= probs[i];
	}
	out_logprob = logits[chosen] - lse_1;
	return static_cast<int32_t>(chosen);
}

std::string format_srt_time(double sec, char ms_sep)
{
	if (!std::isfinite(sec) || sec < 0.0)
		sec = 0.0;
	const uint64_t total_ms = static_cast<uint64_t>(std::llround(sec * 1000.0));
	const uint64_t ms = total_ms % 1000ull;
	const uint64_t total_s = total_ms / 1000ull;
	const uint64_t s = total_s % 60ull;
	const uint64_t m = (total_s / 60ull) % 60ull;
	const uint64_t h = total_s / 3600ull;
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%02llu:%02llu:%02llu%c%03llu",
	              static_cast<unsigned long long>(h), static_cast<unsigned long long>(m),
	              static_cast<unsigned long long>(s), ms_sep,
	              static_cast<unsigned long long>(ms));
	return buf;
}

} /* namespace */

std::string whisper_normalize_language(std::string_view raw)
{
	const std::string low = lower_trimmed(raw);
	if (low.empty())
		return {};
	for (const auto &e : kWhisperLanguages) {
		if (low == e.code || low == e.name)
			return e.code;
	}
	/* Common aliases */
	if (low == "zh-cn" || low == "zh-tw" || low == "mandarin")
		return "zh";
	if (low == "pt-br" || low == "pt-pt")
		return "pt";
	if (low == "en-us" || low == "en-gb")
		return "en";
	if (low == "castilian")
		return "es";
	return {};
}

void whisper_resolve_tokenizer_ids(const Tokenizer &tok, WhisperConfig &cfg)
{
	const int32_t tok_sot = find_tok_id(tok, "<|startoftranscript|>");
	if (tok_sot >= 0 &&
	    (cfg.decoder_start_token_id < 0 ||
	     tok.decode_token(cfg.decoder_start_token_id) != "<|startoftranscript|>")) {
		cfg.decoder_start_token_id = tok_sot;
	}
	const int32_t old_eos = cfg.eos_token_id;
	const int32_t tok_eot = find_tok_id(tok, "<|endoftext|>");
	if (tok_eot >= 0 &&
	    (cfg.eos_token_id < 0 || tok.decode_token(cfg.eos_token_id) != "<|endoftext|>")) {
		cfg.eos_token_id = tok_eot;
	}
	int32_t tok_vocab_i32 = std::numeric_limits<int32_t>::max();
	if (tok.vocab_size() < static_cast<size_t>(tok_vocab_i32))
		tok_vocab_i32 = static_cast<int32_t>(tok.vocab_size());
	auto should_sync_eos = [&](int32_t cur) {
		if (cur < 0)
			return true;
		if (tok_vocab_i32 > 0 && cur >= tok_vocab_i32)
			return true;
		if (cur == old_eos && cfg.eos_token_id >= 0 && cfg.eos_token_id != old_eos)
			return true;
		if (tok_eot >= 0 && cur == 50257 && tok.decode_token(cur) != "<|endoftext|>")
			return true;
		return false;
	};
	if (should_sync_eos(cfg.bos_token_id))
		cfg.bos_token_id = cfg.eos_token_id;
	if (should_sync_eos(cfg.pad_token_id))
		cfg.pad_token_id = cfg.eos_token_id;
	if (cfg.translate_token_id < 0)
		cfg.translate_token_id = find_tok_id(tok, "<|translate|>");
	if (cfg.transcribe_token_id < 0)
		cfg.transcribe_token_id = find_tok_id(tok, "<|transcribe|>");
	if (cfg.startofprev_token_id < 0)
		cfg.startofprev_token_id = find_tok_id(tok, "<|startofprev|>");
	if (cfg.startoflm_token_id < 0)
		cfg.startoflm_token_id = find_tok_id(tok, "<|startoflm|>");
	if (cfg.no_speech_token_id < 0) {
		cfg.no_speech_token_id = find_tok_id(tok, "<|nospeech|>");
		if (cfg.no_speech_token_id < 0)
			cfg.no_speech_token_id = find_tok_id(tok, "<|nocaptions|>");
	}
	if (cfg.no_timestamps_token_id < 0)
		cfg.no_timestamps_token_id = find_tok_id(tok, "<|notimestamps|>");
	if (cfg.timestamp_begin_id < 0) {
		cfg.timestamp_begin_id = find_tok_id(tok, "<|0.00|>");
		if (cfg.timestamp_begin_id < 0 && cfg.no_timestamps_token_id >= 0)
			cfg.timestamp_begin_id = cfg.no_timestamps_token_id + 1;
	}
	for (const auto &e : kWhisperLanguages) {
		if (cfg.lang_to_id.find(e.code) != cfg.lang_to_id.end())
			continue;
		const std::string piece = std::string("<|") + e.code + "|>";
		const int32_t id = find_tok_id(tok, piece.c_str());
		if (id >= 0)
			cfg.lang_to_id[e.code] = id;
	}
}

float whisper_compression_ratio(std::string_view text)
{
	if (text.empty())
		return 1.0f;
	uLongf dest_len = compressBound(static_cast<uLong>(text.size()));
	std::vector<Bytef> compressed(static_cast<size_t>(dest_len));
	const int rc = compress2(compressed.data(), &dest_len,
	                         reinterpret_cast<const Bytef *>(text.data()),
	                         static_cast<uLong>(text.size()), Z_DEFAULT_COMPRESSION);
	if (rc != Z_OK || dest_len == 0u)
		return 1.0f;
	return static_cast<float>(static_cast<double>(text.size()) / static_cast<double>(dest_len));
}

void whisper_apply_logit_rules(const WhisperConfig &cfg,
                               const std::vector<int32_t> &generated_tokens,
                               bool timestamps_enabled, uint32_t max_initial_timestamp_idx,
                               std::vector<float> &logits)
{
	const float neg_inf = -std::numeric_limits<float>::infinity();
	const int32_t V = static_cast<int32_t>(logits.size());
	auto mask_id = [&](int32_t id) {
		if (id >= 0 && id < V)
			logits[static_cast<size_t>(id)] = neg_inf;
	};

	for (int32_t id : cfg.suppress_tokens)
		mask_id(id);
	if (generated_tokens.empty()) {
		for (int32_t id : cfg.begin_suppress_tokens)
			mask_id(id);
	}

	/* Always mask Whisper control/task/language special tokens during generation. */
	mask_id(cfg.decoder_start_token_id);
	mask_id(cfg.translate_token_id);
	mask_id(cfg.transcribe_token_id);
	mask_id(cfg.startofprev_token_id);
	mask_id(cfg.startoflm_token_id);
	mask_id(cfg.no_speech_token_id);
	mask_id(cfg.no_timestamps_token_id);
	for (const auto &kv : cfg.lang_to_id)
		mask_id(kv.second);

	if (cfg.timestamp_begin_id < 0 || cfg.timestamp_begin_id >= V)
		return;

	const int32_t ts_begin = cfg.timestamp_begin_id;
	const int64_t ts_end_i64 =
		static_cast<int64_t>(ts_begin) + static_cast<int64_t>(cfg.num_timestamp_tokens);
	const int32_t ts_end = static_cast<int32_t>(std::min<int64_t>(V, ts_end_i64));

	/* Mask padded vocabulary rows above the timestamp range. */
	for (int32_t i = ts_end; i < V; ++i)
		logits[static_cast<size_t>(i)] = neg_inf;

	if (!timestamps_enabled) {
		for (int32_t i = ts_begin; i < ts_end; ++i)
			logits[static_cast<size_t>(i)] = neg_inf;
		return;
	}

	/* Step 0: must begin with a timestamp token in [0.00, max_initial_timestamp]. */
	if (generated_tokens.empty()) {
		for (int32_t i = 0; i < ts_begin; ++i)
			logits[static_cast<size_t>(i)] = neg_inf;
		const int64_t max_init_i64 = static_cast<int64_t>(ts_begin) +
		                             static_cast<int64_t>(max_initial_timestamp_idx) + 1;
		const int32_t max_init =
			static_cast<int32_t>(std::min<int64_t>(ts_end, max_init_i64));
		for (int32_t i = max_init; i < V; ++i)
			logits[static_cast<size_t>(i)] = neg_inf;
		return;
	}

	const bool last_was_ts = is_timestamp_token(cfg, generated_tokens.back());
	const bool penultimate_was_ts =
		generated_tokens.size() < 2u ||
		is_timestamp_token(cfg, generated_tokens[generated_tokens.size() - 2u]);

	if (last_was_ts) {
		if (penultimate_was_ts) {
			/* After initial opening timestamp (len==1) or two consecutive timestamps,
			 * the next token must be non-timestamp text (or EOS). */
			for (int32_t i = ts_begin; i < ts_end; ++i)
				logits[static_cast<size_t>(i)] = neg_inf;
		} else {
			/* After a closing timestamp (preceded by text), disallow normal text tokens
			 * so the decoder must either emit EOS or open the next segment with a timestamp. */
			for (int32_t i = 0; i < ts_begin; ++i) {
				if (i != cfg.eos_token_id)
					logits[static_cast<size_t>(i)] = neg_inf;
			}
		}
	}

	/* Enforce strictly/weakly monotonic timestamps relative to the last timestamp emitted. */
	int32_t last_ts = -1;
	for (auto it = generated_tokens.rbegin(); it != generated_tokens.rend(); ++it) {
		if (is_timestamp_token(cfg, *it)) {
			last_ts = *it;
			break;
		}
	}
	if (last_ts >= ts_begin) {
		const int32_t min_next = last_was_ts ? last_ts : (last_ts + 1);
		for (int32_t i = ts_begin; i < std::min<int32_t>(min_next, ts_end); ++i)
			logits[static_cast<size_t>(i)] = neg_inf;
	}

	/* OpenAI rule: if total probability mass on timestamps exceeds max text probability, mask non-timestamps. */
	if (!last_was_ts) {
		const float ts_lse = log_sum_exp(logits.data() + ts_begin,
		                                 static_cast<size_t>(ts_end - ts_begin));
		float max_text = neg_inf;
		for (int32_t i = 0; i < ts_begin; ++i) {
			if (logits[static_cast<size_t>(i)] > max_text)
				max_text = logits[static_cast<size_t>(i)];
		}
		if (std::isfinite(ts_lse) && ts_lse > max_text) {
			for (int32_t i = 0; i < ts_begin; ++i)
				logits[static_cast<size_t>(i)] = neg_inf;
		}
	}
}

int WhisperEngine::init(std::unique_ptr<WhisperBackend> backend, const WhisperConfig &cfg,
                        Tokenizer tok, std::string *err)
{
	if (!backend || !cfg.valid()) {
		set_err(err, "invalid WhisperBackend or WhisperConfig");
		return -EINVAL;
	}
	backend_ = std::move(backend);
	cfg_ = cfg;
	tok_ = std::move(tok);
	whisper_resolve_tokenizer_ids(tok_, cfg_);
	return 0;
}

int WhisperEngine::transcribe(const float *pcm, size_t n_samples, const WhisperRequest &req,
                              WhisperResult &out, std::string *err)
{
	out = WhisperResult{};
	if (!is_ready()) {
		set_err(err, "WhisperEngine is not initialized");
		return -EINVAL;
	}
	if (!pcm && n_samples > 0u) {
		set_err(err, "null PCM buffer with non-zero sample count");
		return -EINVAL;
	}
	if (!std::isfinite(req.temperature) || req.temperature < 0.0f || req.temperature > 1.0f) {
		set_err(err, "temperature must be in [0.0, 1.0]");
		return -EINVAL;
	}

	out.task = req.translate ? "translate" : "transcribe";
	out.duration_sec = static_cast<double>(n_samples) / static_cast<double>(cfg_.sample_rate);

	std::string resolved_lang;
	if (!req.language.empty()) {
		resolved_lang = whisper_normalize_language(req.language);
		if (resolved_lang.empty()) {
			set_err(err, "unsupported Whisper language: '" + req.language + "'");
			return -EINVAL;
		}
		if (cfg_.is_multilingual && !cfg_.lang_to_id.empty() &&
		    cfg_.lang_to_id.find(resolved_lang) == cfg_.lang_to_id.end()) {
			set_err(err,
			        "language '" + resolved_lang + "' not present in model vocabulary");
			return -EINVAL;
		}
	} else if (!cfg_.is_multilingual) {
		resolved_lang = "en";
	}

	if (n_samples == 0u) {
		out.language = resolved_lang.empty() ? "en" : resolved_lang;
		return 0;
	}

	const uint32_t target_frames = cfg_.mel_frames_per_chunk();
	const size_t chunk_samples = static_cast<size_t>(target_frames) * cfg_.hop_length;
	const bool use_ts = req.timestamps && (cfg_.timestamp_begin_id >= 0);

	const uint32_t half_tgt = cfg_.max_target_positions / 2u;
	const size_t max_prev = half_tgt > 16u ? static_cast<size_t>(half_tgt - 16u) : 0u;

	/* Optional initial user prompt tokens for <|startofprev|>. */
	std::vector<int32_t> prev_tokens;
	if (!req.prompt.empty() && cfg_.startofprev_token_id >= 0 && max_prev > 0u) {
		prev_tokens = tok_.encode(req.prompt, /*add_bos=*/false, /*parse_special=*/false);
		if (prev_tokens.size() > max_prev)
			prev_tokens.erase(
				prev_tokens.begin(),
				prev_tokens.begin() +
					static_cast<ptrdiff_t>(prev_tokens.size() - max_prev));
	}

	std::vector<float> mel;
	std::vector<float> logits;
	size_t seek_sample = 0u;
	uint32_t next_seg_id = 0u;
	std::mt19937_64 rng(req.seed);

	while (seek_sample < n_samples) {
		const size_t rem_samples = n_samples - seek_sample;
		const size_t win_samples = std::min(rem_samples, chunk_samples);
		const double win_offset_sec =
			static_cast<double>(seek_sample) / static_cast<double>(cfg_.sample_rate);
		const double win_dur_sec =
			static_cast<double>(win_samples) / static_cast<double>(cfg_.sample_rate);

		int rc = audio_compute_log_mel(pcm + seek_sample, win_samples, cfg_.sample_rate,
		                               cfg_.num_mel_bins, cfg_.n_fft, cfg_.hop_length,
		                               target_frames, mel, err);
		if (rc != 0)
			return rc;

		rc = backend_->encode_mel(mel.data(), cfg_.num_mel_bins, target_frames, err);
		if (rc != 0)
			return rc;

		/* Auto-detect language on first window for multilingual checkpoints. */
		if (resolved_lang.empty()) {
			if (cfg_.is_multilingual && cfg_.decoder_start_token_id >= 0 &&
			    !cfg_.lang_to_id.empty()) {
				backend_->reset_decoder_kv();
				const int32_t sot = cfg_.decoder_start_token_id;
				rc = backend_->decode_tokens(&sot, 1u, 0u, logits, err);
				if (rc != 0)
					return rc;
				float best_v = -std::numeric_limits<float>::infinity();
				std::string best_l = "en";
				for (const auto &kv : cfg_.lang_to_id) {
					if (kv.second >= 0 &&
					    static_cast<size_t>(kv.second) < logits.size() &&
					    logits[static_cast<size_t>(kv.second)] > best_v) {
						best_v = logits[static_cast<size_t>(kv.second)];
						best_l = kv.first;
					}
				}
				resolved_lang = best_l;
			} else {
				resolved_lang = "en";
			}
		}

		/* Build SOT prefix for this chunk. */
		std::vector<int32_t> prefix;
		if (!prev_tokens.empty() && cfg_.startofprev_token_id >= 0) {
			prefix.push_back(cfg_.startofprev_token_id);
			prefix.insert(prefix.end(), prev_tokens.begin(), prev_tokens.end());
		}
		if (cfg_.decoder_start_token_id >= 0)
			prefix.push_back(cfg_.decoder_start_token_id);
		if (cfg_.is_multilingual) {
			auto lit = cfg_.lang_to_id.find(resolved_lang);
			if (lit != cfg_.lang_to_id.end() && lit->second >= 0)
				prefix.push_back(lit->second);
			const int32_t task_id =
				req.translate ? cfg_.translate_token_id : cfg_.transcribe_token_id;
			if (task_id >= 0)
				prefix.push_back(task_id);
		}
		if (!use_ts && cfg_.no_timestamps_token_id >= 0)
			prefix.push_back(cfg_.no_timestamps_token_id);

		if (prefix.empty() || prefix.size() >= cfg_.max_target_positions) {
			set_err(err, "Whisper decoder prefix length exceeds max_target_positions");
			return -EINVAL;
		}

		std::vector<float> temps;
		if (req.temperature == 0.0f && req.temperature_fallback) {
			temps = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f};
		} else {
			temps = {req.temperature};
		}

		struct DecodeAttempt {
			std::vector<int32_t> tokens;
			std::string text;
			float temp = 0.0f;
			float avg_logprob = 0.0f;
			float compression_ratio = 1.0f;
			float no_speech_prob = 0.0f;
		};
		DecodeAttempt chosen;
		bool accepted = false;

		const uint32_t max_gen =
			cfg_.max_target_positions - static_cast<uint32_t>(prefix.size());
		for (size_t ti = 0u; ti < temps.size(); ++ti) {
			const float temp = temps[ti];
			backend_->reset_decoder_kv();

			DecodeAttempt cur;
			cur.temp = temp;

			rc = backend_->decode_tokens(prefix.data(),
			                             static_cast<uint32_t>(prefix.size()), 0u,
			                             logits, err);
			if (rc != 0)
				return rc;

			/* Measure no_speech_prob from the initial step distribution. */
			if (cfg_.no_speech_token_id >= 0 &&
			    static_cast<size_t>(cfg_.no_speech_token_id) < logits.size()) {
				const float lse = log_sum_exp(logits.data(), logits.size());
				if (std::isfinite(lse)) {
					cur.no_speech_prob =
						static_cast<float>(std::exp(static_cast<double>(
							logits[static_cast<size_t>(
								cfg_.no_speech_token_id)] -
							lse)));
				}
			}

			double sum_logprob = 0.0;
			size_t scored_tokens = 0u;
			uint32_t pos = static_cast<uint32_t>(prefix.size());
			const bool can_stream_live =
				(temps.size() == 1u) &&
				!(use_ts && seek_sample + win_samples < n_samples) &&
				(cur.no_speech_prob <= 0.6f);

			for (uint32_t step = 0u; step < max_gen; ++step) {
				whisper_apply_logit_rules(cfg_, cur.tokens, use_ts,
				                          /*max_initial_ts=1.0s*/ 50u, logits);
				float lp = 0.0f;
				const int32_t next_id =
					sample_token_and_logprob(logits, temp, rng, lp);
				out.decode_tokens++;
				sum_logprob += static_cast<double>(lp);
				++scored_tokens;
				if (next_id == cfg_.eos_token_id)
					break;
				cur.tokens.push_back(next_id);

				/* Stream per-token only when single-attempt, non-silent, and no seek tail discard can happen. */
				if (can_stream_live && req.on_text_delta &&
				    !is_timestamp_token(cfg_, next_id)) {
					const std::string piece = tok_.decode_token(next_id);
					if (!piece.empty() && !req.on_text_delta(piece))
						return -ECANCELED;
				}
				if (pos + 1u >= cfg_.max_target_positions)
					break;
				rc = backend_->decode_tokens(&next_id, 1u, pos, logits, err);
				if (rc != 0)
					return rc;
				++pos;
			}

			/* Decode text tokens (excluding timestamp special tokens). */
			std::vector<int32_t> text_ids;
			text_ids.reserve(cur.tokens.size());
			for (int32_t id : cur.tokens) {
				if (!is_timestamp_token(cfg_, id))
					text_ids.push_back(id);
			}
			cur.text = tok_.decode(text_ids);
			cur.avg_logprob = static_cast<float>(
				sum_logprob /
				static_cast<double>(std::max<size_t>(scored_tokens, 1u)));
			cur.compression_ratio = whisper_compression_ratio(cur.text);

			const bool bad_compression = (cur.compression_ratio > 2.4f);
			const bool bad_logprob = (cur.avg_logprob < -1.0f);
			const bool is_silence =
				(cur.no_speech_prob > 0.6f && cur.avg_logprob < -1.0f);
			chosen = std::move(cur);
			if (is_silence || (!bad_compression && !bad_logprob)) {
				accepted = true;
				break;
			}
		}
		(void)accepted;

		const bool did_stream_live = (temps.size() == 1u) &&
		                             !(use_ts && seek_sample + win_samples < n_samples) &&
		                             (chosen.no_speech_prob <= 0.6f);
		const bool silent_chunk =
			(chosen.no_speech_prob > 0.6f && chosen.avg_logprob < -1.0f);
		size_t advance_samples = win_samples;
		const uint32_t seek_frames = static_cast<uint32_t>(seek_sample / cfg_.hop_length);
		std::vector<int32_t> committed_text_toks;

		if (!silent_chunk && !chosen.tokens.empty()) {
			auto commit_segment = [&](double seg_start, double seg_end,
			                          const std::string &stext,
			                          const std::vector<int32_t> &seg_toks,
			                          const std::vector<int32_t> &seg_text_toks) {
				if (trim_copy(stext).empty())
					return 0;
				WhisperSegment seg;
				seg.id = next_seg_id++;
				seg.seek = seek_frames;
				seg.start_sec = seg_start;
				seg.end_sec = seg_end;
				seg.text = stext;
				seg.tokens = seg_toks;
				seg.temperature = chosen.temp;
				seg.avg_logprob = chosen.avg_logprob;
				seg.compression_ratio = chosen.compression_ratio;
				seg.no_speech_prob = chosen.no_speech_prob;
				out.segments.push_back(std::move(seg));
				out.text += stext;
				committed_text_toks.insert(committed_text_toks.end(),
				                           seg_text_toks.begin(),
				                           seg_text_toks.end());
				if (!did_stream_live && req.on_text_delta &&
				    !req.on_text_delta(stext))
					return -ECANCELED;
				return 0;
			};

			if (use_ts) {
				/* Parse paired timestamp segments [ts_start, text..., ts_end]. */
				double cur_start = 0.0;
				bool has_start = false;
				std::vector<int32_t> seg_toks;
				std::vector<int32_t> seg_text_toks;
				double last_closed_ts = -1.0;

				for (int32_t id : chosen.tokens) {
					if (is_timestamp_token(cfg_, id)) {
						const double t = std::min(
							timestamp_token_sec(cfg_, id), win_dur_sec);
						if (!has_start) {
							cur_start = t;
							has_start = true;
							seg_toks.push_back(id);
						} else if (!seg_text_toks.empty()) {
							seg_toks.push_back(id);
							const std::string stext =
								tok_.decode(seg_text_toks);
							rc = commit_segment(
								win_offset_sec + cur_start,
								win_offset_sec +
									std::max(t, cur_start),
								stext, seg_toks, seg_text_toks);
							if (rc != 0)
								return rc;
							last_closed_ts = t;
							has_start = false;
							seg_toks.clear();
							seg_text_toks.clear();
						} else {
							cur_start = t;
							seg_toks.clear();
							seg_toks.push_back(id);
						}
					} else {
						seg_toks.push_back(id);
						seg_text_toks.push_back(id);
					}
				}
				/* Trailing unclosed segment if window finished at end of audio or without closing ts. */
				if (!seg_text_toks.empty() &&
				    (seek_sample + win_samples >= n_samples ||
				     last_closed_ts < 0.0)) {
					const std::string stext = tok_.decode(seg_text_toks);
					rc = commit_segment(win_offset_sec +
					                            (has_start ? cur_start : 0.0),
					                    win_offset_sec + win_dur_sec, stext,
					                    seg_toks, seg_text_toks);
					if (rc != 0)
						return rc;
				}
				if (has_start && last_closed_ts > 0.0 &&
				    seek_sample + win_samples < n_samples) {
					const size_t ts_samples = static_cast<size_t>(std::llround(
						last_closed_ts *
						static_cast<double>(cfg_.sample_rate)));
					if (ts_samples > 0u && ts_samples < win_samples)
						advance_samples = ts_samples;
				}
			} else {
				std::vector<int32_t> text_toks;
				text_toks.reserve(chosen.tokens.size());
				for (int32_t id : chosen.tokens) {
					if (!is_timestamp_token(cfg_, id))
						text_toks.push_back(id);
				}
				rc = commit_segment(win_offset_sec, win_offset_sec + win_dur_sec,
				                    chosen.text, chosen.tokens, text_toks);
				if (rc != 0)
					return rc;
			}
		}

		/* Carry only committed segment text tokens into next window's <|startofprev|>;
		 * reset context when conditioning is disabled or temperature >= 0.5. */
		if (!req.condition_on_previous_text || cfg_.startofprev_token_id < 0 ||
		    chosen.temp >= 0.5f || max_prev == 0u) {
			prev_tokens.clear();
		} else if (!committed_text_toks.empty()) {
			prev_tokens.insert(prev_tokens.end(), committed_text_toks.begin(),
			                   committed_text_toks.end());
			if (prev_tokens.size() > max_prev) {
				prev_tokens.erase(prev_tokens.begin(),
				                  prev_tokens.begin() +
				                          static_cast<ptrdiff_t>(
								  prev_tokens.size() - max_prev));
			}
		}

		seek_sample += std::max<size_t>(advance_samples, 1u);
	}

	out.language = resolved_lang.empty() ? "en" : resolved_lang;
	out.text = trim_copy(out.text);
	return 0;
}

std::string whisper_format_json(const WhisperResult &res)
{
	JsonValue obj = JsonValue::make_object();
	obj["text"] = res.text;
	return json_stringify(obj);
}

std::string whisper_format_verbose_json(const WhisperResult &res)
{
	JsonValue obj = JsonValue::make_object();
	obj["task"] = res.task;
	obj["language"] = res.language;
	obj["duration"] = res.duration_sec;
	obj["text"] = res.text;
	JsonValue segs = JsonValue::make_array();
	for (const WhisperSegment &s : res.segments) {
		JsonValue so = JsonValue::make_object();
		so["id"] = static_cast<int64_t>(s.id);
		so["seek"] = static_cast<int64_t>(s.seek);
		so["start"] = s.start_sec;
		so["end"] = s.end_sec;
		so["text"] = s.text;
		JsonValue toks = JsonValue::make_array();
		for (int32_t t : s.tokens)
			toks.push_back(JsonValue(static_cast<int64_t>(t)));
		so["tokens"] = std::move(toks);
		so["temperature"] = static_cast<double>(s.temperature);
		so["avg_logprob"] = static_cast<double>(s.avg_logprob);
		so["compression_ratio"] = static_cast<double>(s.compression_ratio);
		so["no_speech_prob"] = static_cast<double>(s.no_speech_prob);
		segs.push_back(std::move(so));
	}
	obj["segments"] = std::move(segs);
	return json_stringify(obj);
}

std::string whisper_format_srt(const WhisperResult &res)
{
	std::ostringstream ss;
	uint32_t idx = 1u;
	if (!res.segments.empty()) {
		for (const WhisperSegment &s : res.segments) {
			const std::string t = trim_copy(s.text);
			if (t.empty())
				continue;
			ss << idx++ << "\n"
			   << format_srt_time(s.start_sec, ',') << " --> "
			   << format_srt_time(s.end_sec, ',') << "\n"
			   << t << "\n\n";
		}
	} else if (!res.text.empty()) {
		ss << "1\n"
		   << format_srt_time(0.0, ',') << " --> " << format_srt_time(res.duration_sec, ',')
		   << "\n"
		   << res.text << "\n\n";
	}
	return ss.str();
}

std::string whisper_format_vtt(const WhisperResult &res)
{
	std::ostringstream ss;
	ss << "WEBVTT\n\n";
	if (!res.segments.empty()) {
		for (const WhisperSegment &s : res.segments) {
			const std::string t = trim_copy(s.text);
			if (t.empty())
				continue;
			ss << format_srt_time(s.start_sec, '.') << " --> "
			   << format_srt_time(s.end_sec, '.') << "\n"
			   << t << "\n\n";
		}
	} else if (!res.text.empty()) {
		ss << format_srt_time(0.0, '.') << " --> " << format_srt_time(res.duration_sec, '.')
		   << "\n"
		   << res.text << "\n\n";
	}
	return ss.str();
}

std::string whisper_format_text(const WhisperResult &res)
{
	return res.text + "\n";
}

} /* namespace cinder */
