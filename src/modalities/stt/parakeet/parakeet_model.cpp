/*
 * Cinder: engine/parakeet_model.cpp
 *
 * Parakeet FastConformer-TDT decoding orchestration: chunked NeMo log-Mel
 * encoding, stateful LSTM prediction, TDT greedy decoding with duration skips,
 * SentencePiece detokenization, segment timestamps, and SSE delta streaming.
 */
#include "modalities/stt/parakeet/parakeet_model.h"

#include "modalities/audio/audio_mel.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kMaxSymbolsPerStep = 10u;
constexpr uint32_t kPauseSplitFrames = 12u;   /* ~0.96 s at 80 ms/frame */
constexpr uint32_t kMaxChunkEncFrames = 375u; /* 30.0 s at 80 ms/frame */

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string trim_copy(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1u);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1u);
	return std::string(s);
}

float compression_ratio_zlib(std::string_view text)
{
	if (text.empty())
		return 1.0f;
	uLongf dst_len = compressBound(static_cast<uLong>(text.size()));
	std::vector<Bytef> dst(dst_len);
	const int zrc =
		compress2(dst.data(), &dst_len, reinterpret_cast<const Bytef *>(text.data()),
	                  static_cast<uLong>(text.size()), Z_DEFAULT_COMPRESSION);
	if (zrc != Z_OK || dst_len == 0u)
		return 1.0f;
	return static_cast<float>(text.size()) / static_cast<float>(dst_len);
}

float log_sum_exp(const float *vals, size_t n)
{
	float m = -std::numeric_limits<float>::infinity();
	for (size_t i = 0u; i < n; ++i) {
		if (std::isfinite(vals[i]) && vals[i] > m)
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

int hex_nibble(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	return -1;
}

bool ends_with_sentence_punct(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1u);
	if (s.empty())
		return false;
	const char c = s.back();
	return c == '.' || c == '!' || c == '?';
}

} /* namespace */

std::string parakeet_decode_piece(const std::vector<std::string> &vocabulary, int32_t token_id)
{
	if (token_id < 0 || static_cast<size_t>(token_id) >= vocabulary.size())
		return {};
	const std::string &raw = vocabulary[static_cast<size_t>(token_id)];
	if (raw.empty() || raw == "<unk>" || raw == "<s>" || raw == "</s>" || raw == "<pad>" ||
	    raw == "<blk>") {
		return {};
	}
	/* SentencePiece byte-fallback token <0xHH> */
	if (raw.size() == 6u && raw.compare(0u, 3u, "<0x") == 0 && raw[5] == '>') {
		const int hi = hex_nibble(raw[3]);
		const int lo = hex_nibble(raw[4]);
		if (hi >= 0 && lo >= 0) {
			const char b = static_cast<char>((hi << 4) | lo);
			return std::string(1u, b);
		}
	}
	/* Replace UTF-8 SentencePiece word boundary U+2581 (\xE2\x96\x81) with ASCII space. */
	std::string out;
	out.reserve(raw.size());
	for (size_t i = 0u; i < raw.size();) {
		if (i + 2u < raw.size() && static_cast<unsigned char>(raw[i]) == 0xE2u &&
		    static_cast<unsigned char>(raw[i + 1u]) == 0x96u &&
		    static_cast<unsigned char>(raw[i + 2u]) == 0x81u) {
			out.push_back(' ');
			i += 3u;
		} else {
			out.push_back(raw[i]);
			++i;
		}
	}
	return out;
}

std::string parakeet_detokenize(const std::vector<std::string> &vocabulary,
                                const std::vector<int32_t> &tokens)
{
	std::string out;
	for (int32_t id : tokens) {
		std::string p = parakeet_decode_piece(vocabulary, id);
		if (p.empty())
			continue;
		if (out.empty()) {
			size_t first = 0u;
			while (first < p.size() && p[first] == ' ')
				++first;
			p.erase(0u, first);
		}
		out += p;
	}
	return out;
}

int ParakeetEngine::init(std::unique_ptr<ParakeetBackend> backend, const ParakeetConfig &cfg,
                         std::string *err)
{
	if (!backend || !cfg.valid() || cfg.vocabulary.size() != cfg.vocab_size) {
		set_err(err, "invalid ParakeetBackend or ParakeetConfig");
		return -EINVAL;
	}
	backend_ = std::move(backend);
	cfg_ = cfg;
	return 0;
}

int ParakeetEngine::transcribe(const float *pcm, size_t n_samples, const SttRequest &req,
                               SttResult &out, std::string *err)
{
	out = SttResult{};
	if (!is_ready()) {
		set_err(err, "ParakeetEngine is not initialized");
		return -EINVAL;
	}
	if (req.translate) {
		set_err(err, "Parakeet does not support speech translation");
		return -ENOTSUP;
	}
	if (!pcm && n_samples > 0u) {
		set_err(err, "null PCM buffer with non-zero sample count");
		return -EINVAL;
	}

	out.task = "transcribe";
	if (!req.language.empty())
		out.language = req.language;
	else
		out.language = (cfg_.vocab_size <= 2048u) ? "en" : "auto";
	out.duration_sec =
		static_cast<double>(n_samples) / static_cast<double>(cfg_.mel.sample_rate);

	if (n_samples == 0u)
		return 0;

	const uint32_t win_len = cfg_.mel.win_length();
	const uint32_t hop_len = cfg_.mel.hop_length();
	const uint32_t max_enc = std::min<uint32_t>(cfg_.pos_emb_max_len, kMaxChunkEncFrames);
	const uint32_t max_mel = max_enc * cfg_.subsampling_factor;
	if (win_len == 0u || hop_len == 0u || max_mel == 0u) {
		set_err(err, "invalid Parakeet mel/chunk geometry");
		return -EINVAL;
	}
	const size_t chunk_samples =
		(max_mel > 1u) ? static_cast<size_t>(max_mel - 1u) * hop_len : hop_len;
	const double frame_dur = cfg_.frame_duration_sec();
	const size_t tok_vocab = static_cast<size_t>(cfg_.vocab_size) + 1u;
	const size_t dur_count = cfg_.durations.size();

	backend_->reset_decoder_state();
	std::vector<float> pred_vec;
	int rc = backend_->predict_step(-1, pred_vec, err);
	if (rc != 0)
		return rc;

	struct PendingSegment {
		bool active = false;
		uint32_t seek = 0u;
		double start_sec = 0.0;
		double end_sec = 0.0;
		uint64_t last_global_frame = 0u;
		std::string text;
		std::vector<int32_t> tokens;
		double sum_logprob = 0.0;
	};
	PendingSegment cur;
	uint32_t next_seg_id = 0u;

	auto flush_segment = [&]() {
		if (!cur.active)
			return;
		std::string stext = trim_copy(cur.text);
		if (!stext.empty()) {
			SttSegment seg;
			seg.id = next_seg_id++;
			seg.seek = cur.seek;
			seg.start_sec = cur.start_sec;
			seg.end_sec = std::max(cur.end_sec, cur.start_sec);
			seg.compression_ratio = compression_ratio_zlib(stext);
			seg.text = std::move(stext);
			seg.tokens = std::move(cur.tokens);
			seg.avg_logprob = seg.tokens.empty()
			                          ? 0.0f
			                          : static_cast<float>(
							    cur.sum_logprob /
							    static_cast<double>(seg.tokens.size()));
			out.segments.push_back(std::move(seg));
		}
		cur = PendingSegment{};
	};

	std::vector<float> mel;
	std::vector<float> logits;
	size_t seek_sample = 0u;
	uint64_t global_enc_offset = 0u;

	while (seek_sample < n_samples) {
		const size_t rem_samples = n_samples - seek_sample;
		const size_t win_samples = std::min(rem_samples, chunk_samples);
		const double chunk_offset_sec = static_cast<double>(seek_sample) /
		                                static_cast<double>(cfg_.mel.sample_rate);
		const uint32_t chunk_seek_10ms = static_cast<uint32_t>(seek_sample / hop_len);

		uint32_t mel_frames = 0u;
		rc = audio_compute_nemo_log_mel(
			pcm + seek_sample, win_samples, cfg_.mel.sample_rate, cfg_.mel.features,
			cfg_.mel.n_fft, win_len, hop_len, cfg_.mel.preemph,
			cfg_.mel.log_zero_guard_value, cfg_.mel.normalize_per_feature,
			cfg_.mel.periodic_window, mel, mel_frames, err, cfg_.mel.log);
		if (rc != 0)
			return rc;

		uint32_t enc_frames = 0u;
		rc = backend_->encode_mel(mel.data(), cfg_.feat_in, mel_frames, enc_frames, err);
		if (rc != 0)
			return rc;

		uint32_t t = 0u;
		uint32_t syms_on_frame = 0u;
		while (t < enc_frames) {
			rc = backend_->joint_step(t, pred_vec.data(), cfg_.pred_hidden, logits,
			                          err);
			if (rc != 0)
				return rc;
			if (logits.size() != tok_vocab + dur_count) {
				set_err(err, "Parakeet joint_step returned unexpected logit count");
				return -EINVAL;
			}
			out.decode_tokens++;

			int32_t best_tok = cfg_.blank_id;
			float best_tok_logit = -std::numeric_limits<float>::infinity();
			for (size_t i = 0u; i < tok_vocab; ++i) {
				if (std::isfinite(logits[i]) && logits[i] > best_tok_logit) {
					best_tok_logit = logits[i];
					best_tok = static_cast<int32_t>(i);
				}
			}
			const float lse = log_sum_exp(logits.data(), tok_vocab);
			const float tok_lp = std::isfinite(lse) && std::isfinite(best_tok_logit)
			                             ? (best_tok_logit - lse)
			                             : -10.0f;

			size_t best_dur_idx = 0u;
			float best_dur_logit = -std::numeric_limits<float>::infinity();
			for (size_t d = 0u; d < dur_count; ++d) {
				const float lv = logits[tok_vocab + d];
				if (std::isfinite(lv) && lv > best_dur_logit) {
					best_dur_logit = lv;
					best_dur_idx = d;
				}
			}
			const uint32_t dur = cfg_.durations[best_dur_idx];

			if (best_tok == cfg_.blank_id) {
				/* Infinite-loop guard: blank emission always advances >= 1 frame. */
				t += std::max<uint32_t>(dur, 1u);
				syms_on_frame = 0u;
				continue;
			}

			/* Non-blank token emitted */
			std::string piece = parakeet_decode_piece(cfg_.vocabulary, best_tok);
			if (out.text.empty() && !piece.empty()) {
				size_t first = 0u;
				while (first < piece.size() && piece[first] == ' ')
					++first;
				piece.erase(0u, first);
			}
			out.text += piece;

			if (!piece.empty() && req.on_text_delta && !req.on_text_delta(piece))
				return -ECANCELED;

			const uint64_t global_frame = global_enc_offset + t;
			const double tok_start =
				std::min(out.duration_sec,
			                 chunk_offset_sec + static_cast<double>(t) * frame_dur);
			const uint32_t span_frames = std::max<uint32_t>(dur, 1u);
			const double tok_end =
				std::min(out.duration_sec,
			                 chunk_offset_sec +
			                         static_cast<double>(t + span_frames) * frame_dur);

			if (cur.active && global_frame > cur.last_global_frame + kPauseSplitFrames)
				flush_segment();

			if (!cur.active) {
				cur.active = true;
				cur.seek = chunk_seek_10ms;
				cur.start_sec = tok_start;
				cur.end_sec = tok_end;
			} else {
				cur.end_sec = std::max(cur.end_sec, tok_end);
			}
			cur.last_global_frame = global_frame;
			cur.text += piece;
			cur.tokens.push_back(best_tok);
			cur.sum_logprob += static_cast<double>(tok_lp);

			if (ends_with_sentence_punct(piece))
				flush_segment();

			rc = backend_->predict_step(best_tok, pred_vec, err);
			if (rc != 0)
				return rc;

			if (dur == 0u) {
				++syms_on_frame;
				if (syms_on_frame >= kMaxSymbolsPerStep) {
					++t;
					syms_on_frame = 0u;
				}
			} else {
				t += dur;
				syms_on_frame = 0u;
			}
		}

		seek_sample += win_samples;
		global_enc_offset += enc_frames;
	}

	flush_segment();
	return 0;
}

} /* namespace cinder */
