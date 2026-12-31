/*
 * Cinder: text/tokenizer/byte_map_and_pretok.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include <cctype>
#include <cstdio>

namespace cinder
{
using namespace cinder::tok_detail;

namespace tok_detail
{

std::string encode_utf8(uint32_t cp)
{
	std::string out;
	if (cp <= 0x7Fu) {
		out.push_back(static_cast<char>(cp));
	} else if (cp <= 0x7FFu) {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0xFFFFu) {
		out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0x10FFFFu) {
		out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
	return out;
}

/* Decode one valid UTF-8 codepoint at s[pos]. Returns byte length (1..4) on
 * success, or 0 on invalid/truncated UTF-8. */
size_t decode_utf8(const std::string &s, size_t pos, uint32_t &cp)
{
	if (pos >= s.size())
		return 0;
	uint8_t b0 = static_cast<uint8_t>(s[pos]);
	if (b0 < 0x80u) {
		cp = b0;
		return 1;
	}
	if ((b0 & 0xE0u) == 0xC0u) {
		if (pos + 1 >= s.size())
			return 0;
		uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
		if ((b1 & 0xC0u) != 0x80u)
			return 0;
		uint32_t v = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
		if (v < 0x80u)
			return 0;
		cp = v;
		return 2;
	}
	if ((b0 & 0xF0u) == 0xE0u) {
		if (pos + 2 >= s.size())
			return 0;
		uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
		uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
		if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u)
			return 0;
		uint32_t v = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
		if (v < 0x800u || (v >= 0xD800u && v <= 0xDFFFu))
			return 0;
		cp = v;
		return 3;
	}
	if ((b0 & 0xF8u) == 0xF0u) {
		if (pos + 3 >= s.size())
			return 0;
		uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
		uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
		uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
		if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u)
			return 0;
		uint32_t v = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) |
		             (b3 & 0x3Fu);
		if (v < 0x10000u || v > 0x10FFFFu)
			return 0;
		cp = v;
		return 4;
	}
	return 0;
}

Gpt2ByteMap::Gpt2ByteMap()
{
	std::array<bool, 256> direct{};
	for (int b = '!'; b <= '~'; b++)
		direct[static_cast<size_t>(b)] = true;
	for (int b = 0xA1; b <= 0xAC; b++)
		direct[static_cast<size_t>(b)] = true;
	for (int b = 0xAE; b <= 0xFF; b++)
		direct[static_cast<size_t>(b)] = true;

	uint32_t extra = 0;
	for (uint32_t b = 0; b < 256; b++) {
		uint32_t cp = direct[b] ? b : (256u + extra++);
		byte_to_utf8[b] = encode_utf8(cp);
		cp_to_byte[cp] = static_cast<uint8_t>(b);
	}
}

const Gpt2ByteMap &gpt2_byte_map()
{
	static const Gpt2ByteMap kMap;
	return kMap;
}

std::string make_merge_key(const std::string &a, const std::string &b)
{
	std::string key;
	key.reserve(a.size() + 1 + b.size());
	key.append(a);
	key.push_back('\0');
	key.append(b);
	return key;
}

bool is_special_pattern(const std::string &tok)
{
	if (tok == "<s>" || tok == "</s>" || tok == "<unk>")
		return true;
	if (tok.size() >= 5 && tok[0] == '<' && tok[1] == '|' && tok[tok.size() - 2] == '|' &&
	    tok[tok.size() - 1] == '>')
		return true;
	return false;
}

std::string format_spm_byte_token(uint8_t b)
{
	char buf[8];
	std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned>(b));
	return std::string(buf);
}

namespace
{
int hex_nibble(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	return -1;
}

} /* namespace */

bool parse_spm_byte_token(const std::string &tok, uint8_t &out_byte)
{
	if (tok.size() != 6)
		return false;
	if (tok[0] != '<' || tok[1] != '0' || (tok[2] != 'x' && tok[2] != 'X') || tok[5] != '>')
		return false;
	int hi = hex_nibble(tok[3]);
	int lo = hex_nibble(tok[4]);
	if (hi < 0 || lo < 0)
		return false;
	out_byte = static_cast<uint8_t>((hi << 4) | lo);
	return true;
}

bool is_ascii_letter(unsigned char c)
{
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(unsigned char c)
{
	return (c >= '0' && c <= '9');
}

bool is_ascii_space(unsigned char c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

bool is_newline(unsigned char c)
{
	return c == '\n' || c == '\r';
}

/* Returns byte length of letter-like unit at s[pos] (ASCII letter or valid
 * non-ASCII UTF-8 codepoint), or 0 if not a letter. */
size_t letter_unit_len(const std::string &s, size_t pos)
{
	if (pos >= s.size())
		return 0;
	unsigned char c = static_cast<unsigned char>(s[pos]);
	if (is_ascii_letter(c))
		return 1;
	if (c >= 0x80u) {
		uint32_t cp = 0;
		return decode_utf8(s, pos, cp);
	}
	return 0;
}

size_t match_contraction(const std::string &s, size_t pos)
{
	if (pos + 1 >= s.size() || s[pos] != '\'')
		return 0;
	char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
	if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
		return 2;
	if (pos + 2 < s.size()) {
		char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
		if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
		    (c1 == 'l' && c2 == 'l'))
			return 3;
	}
	return 0;
}

/* Lightweight Qwen/GPT-2 regex-free pre-tokenizer. */
std::vector<std::string> pretokenize_gpt2(const std::string &seg)
{
	std::vector<std::string> chunks;
	size_t i = 0;
	const size_t n = seg.size();

	while (i < n) {
		/* 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd */
		if (size_t clen = match_contraction(seg, i); clen > 0) {
			chunks.push_back(seg.substr(i, clen));
			i += clen;
			continue;
		}

		unsigned char c = static_cast<unsigned char>(seg[i]);

		/* 2. Optional single non-CR/LF/letter/digit prefix followed by 1+ letters */
		if (size_t l0 = letter_unit_len(seg, i); l0 > 0) {
			size_t j = i + l0;
			while (j < n) {
				size_t lj = letter_unit_len(seg, j);
				if (lj == 0)
					break;
				j += lj;
			}
			chunks.push_back(seg.substr(i, j - i));
			i = j;
			continue;
		}
		if (!is_newline(c) && !is_ascii_digit(c) && i + 1 < n) {
			if (size_t l1 = letter_unit_len(seg, i + 1); l1 > 0) {
				size_t j = i + 1 + l1;
				while (j < n) {
					size_t lj = letter_unit_len(seg, j);
					if (lj == 0)
						break;
					j += lj;
				}
				chunks.push_back(seg.substr(i, j - i));
				i = j;
				continue;
			}
		}

		/* 3. Single ASCII digit (matches Qwen2/Qwen3/Qwen3.5 \p{N}) */
		if (is_ascii_digit(c)) {
			chunks.push_back(seg.substr(i, 1));
			i += 1;
			continue;
		}

		/* 4. Optional space + 1+ punctuation/symbol chars + trailing [\r\n]* */
		auto is_punct_or_other = [&](size_t pos) -> bool {
			if (pos >= n)
				return false;
			unsigned char b = static_cast<unsigned char>(seg[pos]);
			if (is_ascii_space(b) || is_ascii_digit(b))
				return false;
			return letter_unit_len(seg, pos) == 0;
		};
		if (is_punct_or_other(i) || (c == ' ' && i + 1 < n && is_punct_or_other(i + 1))) {
			size_t j = (c == ' ') ? (i + 1) : i;
			while (j < n && is_punct_or_other(j))
				j++;
			while (j < n && is_newline(static_cast<unsigned char>(seg[j])))
				j++;
			chunks.push_back(seg.substr(i, j - i));
			i = j;
			continue;
		}

		/* 5. Whitespace: check for horizontal space + newline run */
		if (is_ascii_space(c)) {
			size_t j = i;
			while (j < n && is_ascii_space(static_cast<unsigned char>(seg[j])) &&
			       !is_newline(static_cast<unsigned char>(seg[j]))) {
				j++;
			}
			if (j < n && is_newline(static_cast<unsigned char>(seg[j]))) {
				while (j < n && is_newline(static_cast<unsigned char>(seg[j])))
					j++;
				chunks.push_back(seg.substr(i, j - i));
				i = j;
				continue;
			}
			/* Pure horizontal whitespace run: leave final space attached to next word
			 * if followed by a non-space character and run length > 1. */
			if (j > i + 1 && j < n &&
			    !is_ascii_space(static_cast<unsigned char>(seg[j])))
				j--;
			chunks.push_back(seg.substr(i, j - i));
			i = j;
			continue;
		}

		/* Fallback: guarantee strict progress */
		chunks.push_back(seg.substr(i, 1));
		i += 1;
	}

	return chunks;
}

} /* namespace tok_detail */

namespace
{

enum class O200kClass : uint8_t { Upper, Lower, Letter, Digit, Newline, Space, Other };

struct O200kUnit {
	O200kClass cls;
	size_t len;
};

/* Classify the unit at s[pos]. ASCII is exact; any valid non-ASCII codepoint
 * is a Letter (Lo: member of both the "upper" and "lower" word classes);
 * invalid UTF-8 bytes are single-byte Other units. */
O200kUnit o200k_unit(const std::string &s, size_t pos)
{
	const unsigned char c = static_cast<unsigned char>(s[pos]);
	if (c >= 'A' && c <= 'Z')
		return {O200kClass::Upper, 1};
	if (c >= 'a' && c <= 'z')
		return {O200kClass::Lower, 1};
	if (c >= '0' && c <= '9')
		return {O200kClass::Digit, 1};
	if (c == '\n' || c == '\r')
		return {O200kClass::Newline, 1};
	if (is_ascii_space(c))
		return {O200kClass::Space, 1};
	if (c >= 0x80u) {
		uint32_t cp = 0;
		const size_t len = decode_utf8(s, pos, cp);
		if (len > 0)
			return {O200kClass::Letter, len};
	}
	return {O200kClass::Other, 1};
}

/* Alternatives 1 and 2 (case-split words) starting at `start`, after the
 * optional prefix has been consumed. Returns the match end or 0.
 *   alt 1: U* L+ contraction?      alt 2: U+ L* contraction?
 * with U = [Lu Lt Lm Lo M], L = [Ll Lm Lo M]. A Letter belongs to both, an
 * ASCII uppercase only to U and an ASCII lowercase only to L; the regex
 * backtracking of U* is resolved in closed form below. */
size_t o200k_match_word(const std::string &s, size_t start)
{
	const size_t n = s.size();
	size_t p = start;
	size_t last_letter_end = 0;
	while (p < n) {
		const O200kUnit u = o200k_unit(s, p);
		if (u.cls == O200kClass::Upper) {
			p += u.len;
		} else if (u.cls == O200kClass::Letter) {
			p += u.len;
			last_letter_end = p;
		} else {
			break;
		}
	}

	size_t end = 0;
	if (p < n && o200k_unit(s, p).cls == O200kClass::Lower) {
		end = p;
		while (end < n) {
			const O200kUnit u = o200k_unit(s, end);
			if (u.cls != O200kClass::Lower && u.cls != O200kClass::Letter)
				break;
			end += u.len;
		}
	} else if (last_letter_end > 0) {
		/* U* backs off to the last Letter, which L+ then consumes alone. */
		end = last_letter_end;
	} else if (p > start) {
		end = p; /* alt 2: all-uppercase run */
	} else {
		return 0;
	}
	return end + match_contraction(s, end);
}

} /* namespace */

/* Regex-free equivalent of the GPT-4o / o200k pre-tokenizer pattern. */
std::vector<std::string> pretokenize_o200k(const std::string &seg)
{
	std::vector<std::string> chunks;
	const size_t n = seg.size();
	size_t i = 0;

	while (i < n) {
		const O200kUnit u = o200k_unit(seg, i);
		size_t end = 0;

		/* 1/2. [^\r\n\p{L}\p{N}]? word */
		const bool is_word_start = u.cls == O200kClass::Upper ||
		                           u.cls == O200kClass::Lower ||
		                           u.cls == O200kClass::Letter;
		if (is_word_start) {
			end = o200k_match_word(seg, i);
		} else if (u.cls != O200kClass::Newline && u.cls != O200kClass::Digit &&
		           i + u.len < n) {
			end = o200k_match_word(seg, i + u.len);
		}

		/* 3. \p{N}{1,3} */
		if (end == 0 && u.cls == O200kClass::Digit) {
			end = i;
			while (end < n && end - i < 3 &&
			       o200k_unit(seg, end).cls == O200kClass::Digit)
				end++;
		}

		/* 4.  ?[^\s\p{L}\p{N}]+[\r\n/]* */
		if (end == 0) {
			size_t p = (seg[i] == ' ') ? i + 1 : i;
			size_t q = p;
			while (q < n) {
				const O200kUnit v = o200k_unit(seg, q);
				if (v.cls != O200kClass::Other)
					break;
				q += v.len;
			}
			if (q > p) {
				while (q < n && (seg[q] == '\r' || seg[q] == '\n' || seg[q] == '/'))
					q++;
				end = q;
			}
		}

		if (end == 0 && (u.cls == O200kClass::Space || u.cls == O200kClass::Newline)) {
			size_t j = i;
			size_t last_nl = 0;
			while (j < n) {
				const O200kClass c = o200k_unit(seg, j).cls;
				if (c != O200kClass::Space && c != O200kClass::Newline)
					break;
				j++;
				if (c == O200kClass::Newline)
					last_nl = j;
			}
			if (last_nl > 0)
				end = last_nl; /* 5. \s*[\r\n]+ */
			else if (j == n || j - i >= 2)
				end = (j == n) ? j : j - 1; /* 6. \s+(?!\S) */
			else
				end = j; /* 7. \s+ */
		}

		if (end <= i)
			end = i +
			      u.len; /* unreachable for valid classification; guarantees progress */
		chunks.push_back(seg.substr(i, end - i));
		i = end;
	}

	return chunks;
}

} /* namespace cinder */
