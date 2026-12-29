/*
 * Cinder: engine/kokoro_g2p.h
 *
 * Zero-Python Kokoro-82M grapheme-to-phoneme pipeline:
 *   - Tier 1 (built-in, zero external deps): English text normalization,
 *     [[...]] IPA passthrough, embedded English pronunciation lexicon, and
 *     letter-to-sound rules.
 *   - Tier 2 (optional runtime dlopen): probes libespeak-ng.dylib for
 *     multilingual G2P or out-of-vocabulary words, falling back cleanly to Tier 1.
 *   - Punctuation-aware <= 510 phoneme-token chunker for ALBERT (max 512).
 */
#ifndef CINDER_ENGINE_KOKORO_G2P_H
#define CINDER_ENGINE_KOKORO_G2P_H

#include "core/kokoro_config.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder
{

struct KokoroPhonemeChunk {
	std::string phonemes;
	std::vector<int32_t> phoneme_ids; /* length in [1, kKokoroMaxPhonemeTokens] */
	std::vector<int32_t> input_ids;   /* [0, *phoneme_ids, 0] */
};

class KokoroG2P
{
public:
	static std::string normalize_text(std::string_view text);
	static bool is_espeak_available();

	/* Split text into maximal punctuation-free spans (internal spaces kept) and send each to
	 * phonemize_span in one call; punctuation and the whitespace around it are preserved verbatim.
	 * phonemize_span appends to its output and returns false when a span yields nothing (skipped).
	 * Returns false when no span produced phonemes. */
	static bool phonemize_preserving_punct(
		std::string_view text,
		const std::function<bool(std::string_view, std::string &)> &phonemize_span,
		std::string &out);

	/* Map raw eSpeak IPA to Kokoro's phoneme alphabet (affricate ligatures, tie bar, ...). */
	static std::string map_espeak_ipa(std::string_view raw);

	static std::string text_to_phonemes(std::string_view text, std::string_view lang = "en-us",
	                                    bool allow_espeak = true);

	static std::vector<int32_t>
	phonemes_to_ids(const std::unordered_map<std::string, int32_t> &vocab,
	                std::string_view phonemes);

	static std::vector<KokoroPhonemeChunk>
	chunk_phonemes(const std::unordered_map<std::string, int32_t> &vocab,
	               std::string_view phonemes, uint32_t max_tokens = kKokoroMaxPhonemeTokens);

	static std::vector<KokoroPhonemeChunk> process(const KokoroConfig &cfg,
	                                               std::string_view text,
	                                               std::string_view lang = "en-us",
	                                               bool allow_espeak = true);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_KOKORO_G2P_H */
