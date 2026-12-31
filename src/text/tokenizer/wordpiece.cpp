/*
 * Cinder: text/tokenizer/wordpiece.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"

namespace cinder
{
using namespace cinder::tok_detail;

namespace
{

bool wp_decode_utf8(const std::string &s, size_t &i, uint32_t &cp)
{
	if (i >= s.size())
		return false;
	const unsigned char b0 = static_cast<unsigned char>(s[i]);
	if (b0 < 0x80u) {
		cp = b0;
		i += 1u;
		return true;
	}
	if ((b0 & 0xE0u) == 0xC0u && i + 1u < s.size()) {
		const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
		if ((b1 & 0xC0u) == 0x80u) {
			cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
			i += 2u;
			return true;
		}
	} else if ((b0 & 0xF0u) == 0xE0u && i + 2u < s.size()) {
		const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
		const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
		if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
			cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
			i += 3u;
			return true;
		}
	} else if ((b0 & 0xF8u) == 0xF0u && i + 3u < s.size()) {
		const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
		const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
		const unsigned char b3 = static_cast<unsigned char>(s[i + 3u]);
		if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
			cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) |
			     (b3 & 0x3Fu);
			i += 4u;
			return true;
		}
	}
	cp = b0;
	i += 1u;
	return true;
}

void wp_append_utf8(std::string &out, uint32_t cp)
{
	if (cp < 0x80u) {
		out.push_back(static_cast<char>(cp));
	} else if (cp < 0x800u) {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp < 0x10000u) {
		out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else {
		out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
}

bool wp_is_combining_mark(uint32_t cp)
{
	return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
	       (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
	       (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

uint32_t wp_strip_latin_accent(uint32_t cp)
{
	/* Fold common precomposed Latin-1 Supplement accented letters (U+00C0..U+00FF). */
	if (cp >= 0x00C0u && cp <= 0x00C5u)
		return 'A';
	if (cp == 0x00C7u)
		return 'C';
	if (cp >= 0x00C8u && cp <= 0x00CBu)
		return 'E';
	if (cp >= 0x00CCu && cp <= 0x00CFu)
		return 'I';
	if (cp == 0x00D1u)
		return 'N';
	if ((cp >= 0x00D2u && cp <= 0x00D6u) || cp == 0x00D8u)
		return 'O';
	if (cp >= 0x00D9u && cp <= 0x00DCu)
		return 'U';
	if (cp == 0x00DDu)
		return 'Y';
	if (cp >= 0x00E0u && cp <= 0x00E5u)
		return 'a';
	if (cp == 0x00E7u)
		return 'c';
	if (cp >= 0x00E8u && cp <= 0x00EBu)
		return 'e';
	if (cp >= 0x00ECu && cp <= 0x00EFu)
		return 'i';
	if (cp == 0x00F1u)
		return 'n';
	if ((cp >= 0x00F2u && cp <= 0x00F6u) || cp == 0x00F8u)
		return 'o';
	if (cp >= 0x00F9u && cp <= 0x00FCu)
		return 'u';
	if (cp == 0x00FDu || cp == 0x00FFu)
		return 'y';
	/* Latin Extended-A (U+0100..U+017F) */
	if (cp >= 0x0100u && cp <= 0x0105u)
		return (cp & 1u) ? 'a' : 'A';
	if (cp >= 0x0106u && cp <= 0x010Du)
		return (cp & 1u) ? 'c' : 'C';
	if (cp == 0x010Eu || cp == 0x010Fu)
		return (cp & 1u) ? 'd' : 'D';
	if (cp >= 0x0112u && cp <= 0x011Bu)
		return (cp & 1u) ? 'e' : 'E';
	if (cp >= 0x011Cu && cp <= 0x0123u)
		return (cp & 1u) ? 'g' : 'G';
	if (cp == 0x0124u || cp == 0x0125u)
		return (cp & 1u) ? 'h' : 'H';
	if (cp >= 0x0128u && cp <= 0x0130u)
		return (cp == 0x0130u) ? 'I' : ((cp & 1u) ? 'i' : 'I');
	if (cp == 0x0134u || cp == 0x0135u)
		return (cp & 1u) ? 'j' : 'J';
	if (cp == 0x0136u || cp == 0x0137u)
		return (cp & 1u) ? 'k' : 'K';
	if (cp >= 0x0139u && cp <= 0x0140u)
		return (cp & 1u) ? 'L' : 'l';
	if (cp >= 0x0143u && cp <= 0x0148u)
		return (cp & 1u) ? 'N' : 'n';
	if (cp >= 0x014Cu && cp <= 0x0151u)
		return (cp & 1u) ? 'o' : 'O';
	if (cp >= 0x0154u && cp <= 0x0159u)
		return (cp & 1u) ? 'r' : 'R';
	if (cp >= 0x015Au && cp <= 0x0161u)
		return (cp & 1u) ? 's' : 'S';
	if (cp >= 0x0162u && cp <= 0x0167u)
		return (cp & 1u) ? 't' : 'T';
	if (cp >= 0x0168u && cp <= 0x0173u)
		return (cp & 1u) ? 'u' : 'U';
	if (cp == 0x0174u || cp == 0x0175u)
		return (cp & 1u) ? 'w' : 'W';
	if (cp == 0x0176u || cp == 0x0177u)
		return (cp & 1u) ? 'y' : 'Y';
	if (cp == 0x0178u)
		return 'Y';
	if (cp >= 0x0179u && cp <= 0x017Eu)
		return (cp & 1u) ? 'Z' : 'z';
	/* Vietnamese / Latin Extended Additional (U+1EA0..U+1EF9) */
	if (cp >= 0x1EA0u && cp <= 0x1EB7u)
		return (cp & 1u) ? 'a' : 'A';
	if (cp >= 0x1EB8u && cp <= 0x1EC7u)
		return (cp & 1u) ? 'e' : 'E';
	if (cp >= 0x1EC8u && cp <= 0x1ECBu)
		return (cp & 1u) ? 'i' : 'I';
	if (cp >= 0x1ECCu && cp <= 0x1EE3u)
		return (cp & 1u) ? 'o' : 'O';
	if (cp >= 0x1EE4u && cp <= 0x1EF1u)
		return (cp & 1u) ? 'u' : 'U';
	if (cp >= 0x1EF2u && cp <= 0x1EF9u)
		return (cp & 1u) ? 'y' : 'Y';
	return cp;
}

uint32_t wp_to_lower(uint32_t cp)
{
	if (cp >= 'A' && cp <= 'Z')
		return cp - 'A' + 'a';
	if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu))
		return cp + 0x20u;
	/* Latin Extended-A alternating upper/lower pairs (U+0130 İ -> 'i') */
	if (cp == 0x0130u)
		return 'i';
	if (cp >= 0x0100u && cp <= 0x0136u && (cp & 1u) == 0u)
		return cp + 1u;
	if (cp >= 0x0139u && cp <= 0x0147u && (cp & 1u) == 1u)
		return cp + 1u;
	if (cp >= 0x014Au && cp <= 0x0176u && (cp & 1u) == 0u)
		return cp + 1u;
	if (cp == 0x0178u)
		return 0x00FFu;
	if (cp >= 0x0179u && cp <= 0x017Du && (cp & 1u) == 1u)
		return cp + 1u;
	/* Greek */
	if ((cp >= 0x0391u && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03ABu))
		return cp + 0x20u;
	/* Cyrillic */
	if (cp >= 0x0410u && cp <= 0x042Fu)
		return cp + 0x20u;
	if (cp >= 0x0400u && cp <= 0x040Fu)
		return cp + 0x50u;
	return cp;
}

bool wp_is_whitespace(uint32_t cp)
{
	return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x00A0u ||
	       (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x3000u;
}

bool wp_is_control(uint32_t cp)
{
	if (cp == '\t' || cp == '\n' || cp == '\r')
		return false;
	/* Control (Cc) + Unicode Format (Cf) characters removed by HF BertNormalizer */
	return cp == 0u || cp == 0xFFFDu || (cp < 0x20u) || (cp >= 0x7Fu && cp <= 0x9Fu) ||
	       cp == 0x00ADu || (cp >= 0x0600u && cp <= 0x0605u) ||
	       (cp >= 0x200Bu && cp <= 0x200Fu) || (cp >= 0x202Au && cp <= 0x202Eu) ||
	       (cp >= 0x2060u && cp <= 0x206Fu) || cp == 0xFEFFu;
}

bool wp_is_cjk(uint32_t cp)
{
	return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
	       (cp >= 0x20000u && cp <= 0x2A6DFu) || (cp >= 0x2A700u && cp <= 0x2B73Fu) ||
	       (cp >= 0x2B740u && cp <= 0x2B81Fu) || (cp >= 0x2B820u && cp <= 0x2CEAFu) ||
	       (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x2F800u && cp <= 0x2FA1Fu);
}

bool wp_is_punctuation(uint32_t cp)
{
	if ((cp >= 33u && cp <= 47u) || (cp >= 58u && cp <= 64u) || (cp >= 91u && cp <= 96u) ||
	    (cp >= 123u && cp <= 126u))
		return true;
	return cp == 0x00A1u || cp == 0x00ABu || cp == 0x00B7u || cp == 0x00BBu || cp == 0x00BFu ||
	       (cp >= 0x2010u && cp <= 0x2027u) || (cp >= 0x2030u && cp <= 0x205Eu) ||
	       (cp >= 0x3001u && cp <= 0x303Fu) || (cp >= 0xFF01u && cp <= 0xFF0Fu) ||
	       (cp >= 0xFF1Au && cp <= 0xFF20u) || (cp >= 0xFF3Bu && cp <= 0xFF40u) ||
	       (cp >= 0xFF5Bu && cp <= 0xFF65u);
}
} /* namespace */

std::vector<int32_t> Tokenizer::encode_segment_wordpiece(const std::string &seg) const
{
	std::vector<int32_t> ids;
	if (seg.empty())
		return ids;

	/* 1. BERT normalize + basic pre-tokenize into words/punctuation/CJK pieces. */
	std::vector<std::string> words;
	std::string cur;
	auto flush_cur = [&]() {
		if (!cur.empty()) {
			words.push_back(std::move(cur));
			cur.clear();
		}
	};

	size_t idx = 0u;
	uint32_t cp = 0u;
	while (wp_decode_utf8(seg, idx, cp)) {
		if (wp_is_control(cp))
			continue;
		if (wp_is_whitespace(cp)) {
			flush_cur();
			continue;
		}
		if (wp_strip_accents_) {
			if (wp_is_combining_mark(cp))
				continue;
			cp = wp_strip_latin_accent(cp);
		}
		if (wp_lowercase_)
			cp = wp_to_lower(cp);
		if ((wp_handle_chinese_ && wp_is_cjk(cp)) || wp_is_punctuation(cp)) {
			flush_cur();
			std::string single;
			wp_append_utf8(single, cp);
			words.push_back(std::move(single));
			continue;
		}
		wp_append_utf8(cur, cp);
	}
	flush_cur();

	/* 2. Greedy longest-match WordPiece subword splitting per word. */
	const int32_t fallback_unk = (unk_id_ >= 0) ? unk_id_ : 0;
	for (const std::string &w : words) {
		/* Count UTF-8 codepoints for max_input_chars_per_word check. */
		uint32_t n_chars = 0u;
		std::vector<size_t> char_offsets;
		size_t p = 0u;
		uint32_t dummy = 0u;
		while (p < w.size()) {
			char_offsets.push_back(p);
			wp_decode_utf8(w, p, dummy);
			n_chars++;
		}
		char_offsets.push_back(w.size());

		if (n_chars == 0u)
			continue;
		if (wp_max_word_chars_ > 0u && n_chars > wp_max_word_chars_) {
			ids.push_back(fallback_unk);
			continue;
		}

		bool is_bad = false;
		size_t start_ch = 0u;
		std::vector<int32_t> sub_ids;
		while (start_ch < n_chars) {
			size_t end_ch = n_chars;
			int32_t found = -1;
			while (start_ch < end_ch) {
				const size_t b0 = char_offsets[start_ch];
				const size_t b1 = char_offsets[end_ch];
				std::string cand;
				if (start_ch == 0u && wp_gguf_phantom_space_)
					cand = "\xE2\x96\x81";
				else if (start_ch > 0u)
					cand = wp_prefix_;
				cand.append(w, b0, b1 - b0);
				auto it = token_to_id_.find(cand);
				if (it != token_to_id_.end()) {
					found = it->second;
					break;
				}
				end_ch--;
			}
			if (found < 0) {
				is_bad = true;
				break;
			}
			sub_ids.push_back(found);
			start_ch = end_ch;
		}
		if (is_bad)
			ids.push_back(fallback_unk);
		else
			ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
	}
	return ids;
}

} /* namespace cinder */
