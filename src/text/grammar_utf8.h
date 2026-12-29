/*
 * Cinder Track C: engine/grammar_utf8.h
 *
 * Zero-dependency Unicode scalar-set operations and UTF-8 byte-range CFG
 * emission shared across regex/JSON-schema grammars and GBNF compilation.
 */
#ifndef CINDER_ENGINE_GRAMMAR_UTF8_H
#define CINDER_ENGINE_GRAMMAR_UTF8_H

#include "text/grammar.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::grammar_utf8
{

inline constexpr uint32_t kUnicodeMax = 0x10FFFFu;
inline constexpr uint32_t kSurrogateLo = 0xD800u;
inline constexpr uint32_t kSurrogateHi = 0xDFFFu;

struct CpRange {
	uint32_t lo = 0u;
	uint32_t hi = 0u;
};

using CpSet = std::vector<CpRange>;

/* Valid non-ASCII UTF-8 sub-blocks (each has exact Cartesian continuation bounds). */
inline constexpr CpRange kBlocks[] = {
	{0x0080u, 0x07FFu}, {0x0800u, 0x0FFFu},   {0x1000u, 0xCFFFu},   {0xD000u, 0xD7FFu},
	{0xE000u, 0xFFFFu}, {0x10000u, 0x3FFFFu}, {0x40000u, 0xFFFFFu}, {0x100000u, 0x10FFFFu},
};

/* Sort, merge adjacent/overlapping intervals, clamp to U+10FFFF, and strip UTF-16 surrogates. */
inline void normalize_cp_set(CpSet &s)
{
	if (s.empty())
		return;
	CpSet clean;
	clean.reserve(s.size() + 2u);
	for (const CpRange &r : s) {
		if (r.lo > r.hi || r.lo > kUnicodeMax)
			continue;
		const uint32_t lo = r.lo;
		const uint32_t hi = std::min(r.hi, kUnicodeMax);
		if (hi < kSurrogateLo || lo > kSurrogateHi) {
			clean.push_back({lo, hi});
		} else {
			if (lo < kSurrogateLo)
				clean.push_back({lo, kSurrogateLo - 1u});
			if (hi > kSurrogateHi)
				clean.push_back({kSurrogateHi + 1u, hi});
		}
	}
	if (clean.empty()) {
		s.clear();
		return;
	}
	std::sort(clean.begin(), clean.end(), [](const CpRange &a, const CpRange &b) {
		return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
	});
	s.clear();
	for (const CpRange &r : clean) {
		if (!s.empty() && r.lo <= s.back().hi + 1u)
			s.back().hi = std::max(s.back().hi, r.hi);
		else
			s.push_back(r);
	}
}

/* Complement a codepoint set over valid Unicode scalar values [0, 0x10FFFF] \ [0xD800, 0xDFFF]. */
inline CpSet negate_cp_set(CpSet s)
{
	normalize_cp_set(s);
	static constexpr CpRange kUniverse[] = {
		{0u, kSurrogateLo - 1u},
		{kSurrogateHi + 1u, kUnicodeMax},
	};
	CpSet out;
	size_t si = 0u;
	for (const CpRange &u : kUniverse) {
		uint32_t cur = u.lo;
		while (si < s.size() && s[si].hi < cur)
			si++;
		while (si < s.size() && s[si].lo <= u.hi) {
			if (s[si].lo > cur)
				out.push_back({cur, s[si].lo - 1u});
			if (s[si].hi >= u.hi) {
				cur = u.hi + 1u;
				break;
			}
			cur = s[si].hi + 1u;
			si++;
		}
		if (cur <= u.hi)
			out.push_back({cur, u.hi});
	}
	return out;
}

/* Binary search membership in a normalized CpSet. */
inline bool contains_cp(const CpSet &s, uint32_t cp)
{
	size_t lo = 0u, hi = s.size();
	while (lo < hi) {
		const size_t mid = lo + (hi - lo) / 2u;
		if (cp < s[mid].lo)
			hi = mid;
		else if (cp > s[mid].hi)
			lo = mid + 1u;
		else
			return true;
	}
	return false;
}

/* Decode one UTF-8 scalar value from src[pos..]; returns false on invalid or truncated UTF-8. */
inline bool decode_utf8_cp(std::string_view src, size_t &pos, uint32_t &cp)
{
	if (pos >= src.size())
		return false;
	const uint8_t b0 = static_cast<uint8_t>(src[pos]);
	if (b0 < 0x80u) {
		cp = b0;
		pos += 1u;
		return true;
	}
	if ((b0 & 0xE0u) == 0xC0u) {
		if (pos + 2u > src.size())
			return false;
		const uint8_t b1 = static_cast<uint8_t>(src[pos + 1u]);
		if ((b1 & 0xC0u) != 0x80u)
			return false;
		cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
		if (cp < 0x80u)
			return false;
		pos += 2u;
		return true;
	}
	if ((b0 & 0xF0u) == 0xE0u) {
		if (pos + 3u > src.size())
			return false;
		const uint8_t b1 = static_cast<uint8_t>(src[pos + 1u]);
		const uint8_t b2 = static_cast<uint8_t>(src[pos + 2u]);
		if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u)
			return false;
		cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
		     (static_cast<uint32_t>(b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
		if (cp < 0x800u || (cp >= kSurrogateLo && cp <= kSurrogateHi))
			return false;
		pos += 3u;
		return true;
	}
	if ((b0 & 0xF8u) == 0xF0u) {
		if (pos + 4u > src.size())
			return false;
		const uint8_t b1 = static_cast<uint8_t>(src[pos + 1u]);
		const uint8_t b2 = static_cast<uint8_t>(src[pos + 2u]);
		const uint8_t b3 = static_cast<uint8_t>(src[pos + 3u]);
		if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u)
			return false;
		cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
		     (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
		     (static_cast<uint32_t>(b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
		if (cp < 0x10000u || cp > kUnicodeMax)
			return false;
		pos += 4u;
		return true;
	}
	return false;
}

/* Encode a valid Unicode scalar value into 1..4 UTF-8 bytes. */
inline size_t encode_utf8_bytes(uint32_t cp, uint8_t out[4])
{
	if (cp <= 0x7Fu) {
		out[0] = static_cast<uint8_t>(cp);
		return 1u;
	}
	if (cp <= 0x7FFu) {
		out[0] = static_cast<uint8_t>(0xC0u | (cp >> 6));
		out[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
		return 2u;
	}
	if (cp <= 0xFFFFu) {
		out[0] = static_cast<uint8_t>(0xE0u | (cp >> 12));
		out[1] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
		out[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
		return 3u;
	}
	out[0] = static_cast<uint8_t>(0xF0u | (cp >> 18));
	out[1] = static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu));
	out[2] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
	out[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
	return 4u;
}

/*
 * Emit exact UTF-8 byte sequences for equal-length UTF-8 byte vectors lo <= hi
 * inside a single valid UTF-8 sub-block (where continuation bytes span 0x80..0xBF).
 */
inline void emit_same_len_utf8(GrammarBuilder &b, const uint8_t *lo, const uint8_t *hi, size_t len,
                               GrammarBuilder::Seq prefix, std::vector<GrammarBuilder::Seq> &out)
{
	auto range_set = [](uint8_t rlo, uint8_t rhi) {
		ByteSet s;
		s.set_range(rlo, rhi);
		return s;
	};
	if (len == 0u) {
		out.push_back(std::move(prefix));
		return;
	}
	if (len == 1u) {
		prefix.push_back(b.chars(range_set(lo[0], hi[0])));
		out.push_back(std::move(prefix));
		return;
	}
	if (lo[0] == hi[0]) {
		prefix.push_back(b.byte(lo[0]));
		emit_same_len_utf8(b, lo + 1, hi + 1, len - 1u, std::move(prefix), out);
		return;
	}
	bool lo_min = true, hi_max = true;
	for (size_t i = 1u; i < len; i++) {
		lo_min = lo_min && (lo[i] == 0x80u);
		hi_max = hi_max && (hi[i] == 0xBFu);
	}
	uint8_t mid_lo = lo[0], mid_hi = hi[0];
	if (!lo_min) {
		uint8_t hi_sub[4] = {0xBFu, 0xBFu, 0xBFu, 0xBFu};
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte(lo[0]));
		emit_same_len_utf8(b, lo + 1, hi_sub, len - 1u, std::move(p), out);
		mid_lo = static_cast<uint8_t>(lo[0] + 1u);
	}
	if (!hi_max)
		mid_hi = static_cast<uint8_t>(hi[0] - 1u);
	if (mid_lo <= mid_hi) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.chars(range_set(mid_lo, mid_hi)));
		const ByteSet cont = range_set(0x80u, 0xBFu);
		for (size_t i = 1u; i < len; i++)
			p.push_back(b.chars(cont));
		out.push_back(std::move(p));
	}
	if (!hi_max) {
		uint8_t lo_sub[4] = {0x80u, 0x80u, 0x80u, 0x80u};
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte(hi[0]));
		emit_same_len_utf8(b, lo_sub, hi + 1, len - 1u, std::move(p), out);
	}
}

/* Emit CFG byte-sequence alternatives for all non-ASCII scalar intervals in `ranges`. */
inline void emit_utf8_cp_ranges(GrammarBuilder &b, const CpSet &ranges,
                                std::vector<GrammarBuilder::Seq> &out)
{
	for (const CpRange &r : ranges) {
		if (r.hi < 0x80u)
			continue;
		for (const CpRange &blk : kBlocks) {
			const uint32_t lo = std::max(r.lo, blk.lo);
			const uint32_t hi = std::min(r.hi, blk.hi);
			if (lo > hi)
				continue;
			uint8_t lob[4], hib[4];
			const size_t len = encode_utf8_bytes(lo, lob);
			encode_utf8_bytes(hi, hib);
			emit_same_len_utf8(b, lob, hib, len, {}, out);
		}
	}
}

} /* namespace cinder::grammar_utf8 */

#endif /* CINDER_ENGINE_GRAMMAR_UTF8_H */
