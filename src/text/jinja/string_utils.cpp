/*
 * Cinder: text/jinja/string_utils.cpp
 */
#include "text/jinja/internal/jinja_ast.h"

#include <algorithm>
#include <cctype>

namespace cinder::jinja_internal
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

JinjaStr::JinjaStr(std::string s, bool trusted)
{
	if (!s.empty())
		segs.push_back(ChatSegment{std::move(s), trusted, -1});
}

size_t JinjaStr::byte_size() const
{
	size_t n = 0u;
	for (const ChatSegment &s : segs)
		n += s.text.size();
	return n;
}

bool JinjaStr::any_untrusted() const
{
	for (const ChatSegment &s : segs) {
		if (!s.special)
			return true;
	}
	return false;
}

std::string JinjaStr::flat() const
{
	std::string out;
	out.reserve(byte_size());
	for (const ChatSegment &s : segs)
		out += s.text;
	return out;
}

void JinjaStr::append(std::string_view text, bool trusted)
{
	if (text.empty())
		return;
	if (!segs.empty() && segs.back().token < 0 && segs.back().special == trusted) {
		segs.back().text.append(text.data(), text.size());
	} else {
		segs.push_back(ChatSegment{std::string(text), trusted, -1});
	}
}

void JinjaStr::append(const JinjaStr &other)
{
	for (const ChatSegment &s : other.segs)
		append(s.text, s.special);
}

JinjaStr JinjaStr::slice_bytes(size_t start, size_t len) const
{
	JinjaStr out;
	if (len == 0u)
		return out;
	size_t pos = 0u;
	const size_t end = start + len;
	for (const ChatSegment &s : segs) {
		const size_t seg_end = pos + s.text.size();
		if (seg_end > start && pos < end) {
			const size_t a = std::max(start, pos) - pos;
			const size_t b = std::min(end, seg_end) - pos;
			out.append(std::string_view(s.text).substr(a, b - a), s.special);
		}
		pos = seg_end;
		if (pos >= end)
			break;
	}
	return out;
}

JinjaStr JinjaStr::strip_chars(std::string_view chars, bool left, bool right) const
{
	const std::string f = flat();
	auto is_strip = [&](char c) {
		if (chars.empty())
			return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
			       c == '\f';
		return chars.find(c) != std::string_view::npos;
	};
	size_t a = 0u, b = f.size();
	if (left) {
		while (a < b && is_strip(f[a]))
			a++;
	}
	if (right) {
		while (b > a && is_strip(f[b - 1u]))
			b--;
	}
	return slice_bytes(a, b - a);
}

JinjaStr JinjaStr::map_ascii_case(int mode) const
{
	JinjaStr out;
	bool first_char = true;
	bool in_word = false;
	for (const ChatSegment &s : segs) {
		std::string t = s.text;
		for (char &ch : t) {
			const unsigned char uc = static_cast<unsigned char>(ch);
			if (mode == 0) {
				ch = static_cast<char>(std::tolower(uc));
			} else if (mode == 1) {
				ch = static_cast<char>(std::toupper(uc));
			} else if (mode == 2) {
				if (std::isalpha(uc)) {
					ch = static_cast<char>(in_word ? std::tolower(uc)
					                               : std::toupper(uc));
					in_word = true;
				} else {
					in_word = false;
				}
			} else {
				ch = static_cast<char>(first_char ? std::toupper(uc)
				                                  : std::tolower(uc));
				first_char = false;
			}
		}
		out.append(t, s.special);
	}
	return out;
}

JinjaStr JinjaStr::replace_sub(std::string_view old_s, const JinjaStr &new_s, int64_t max_count,
                               size_t max_bytes, bool &overflow) const
{
	overflow = false;
	const std::string f = flat();
	JinjaStr out;
	if (old_s.empty()) {
		int64_t count = 0;
		for (size_t i = 0; i <= f.size(); i++) {
			if (max_count < 0 || count < max_count) {
				if (out.byte_size() + new_s.byte_size() > max_bytes) {
					overflow = true;
					return out;
				}
				out.append(new_s);
				count++;
			}
			if (i < f.size()) {
				if (out.byte_size() + 1u > max_bytes) {
					overflow = true;
					return out;
				}
				out.append(slice_bytes(i, 1u));
			}
		}
		return out;
	}
	size_t pos = 0u;
	int64_t count = 0;
	while (pos <= f.size()) {
		if (max_count >= 0 && count >= max_count)
			break;
		const size_t hit = f.find(old_s, pos);
		if (hit == std::string::npos)
			break;
		if (out.byte_size() + (hit - pos) + new_s.byte_size() > max_bytes) {
			overflow = true;
			return out;
		}
		out.append(slice_bytes(pos, hit - pos));
		out.append(new_s);
		pos = hit + old_s.size();
		count++;
	}
	if (pos < f.size()) {
		if (out.byte_size() + (f.size() - pos) > max_bytes) {
			overflow = true;
			return out;
		}
		out.append(slice_bytes(pos, f.size() - pos));
	}
	return out;
}

/* UTF-8 codepoint byte offsets for Python-accurate string indexing/slicing. */
std::vector<size_t> utf8_codepoint_offsets(std::string_view s)
{
	auto is_cont = [](unsigned char b) { return (b & 0xC0u) == 0x80u; };
	std::vector<size_t> offs;
	offs.reserve(s.size() + 1u);
	for (size_t i = 0u; i < s.size();) {
		offs.push_back(i);
		const unsigned char c = static_cast<unsigned char>(s[i]);
		size_t adv = 1u;
		if (c >= 0xC2u && c <= 0xDFu && i + 1u < s.size() &&
		    is_cont(static_cast<unsigned char>(s[i + 1u]))) {
			adv = 2u;
		} else if (c >= 0xE0u && c <= 0xEFu && i + 2u < s.size() &&
		           is_cont(static_cast<unsigned char>(s[i + 1u])) &&
		           is_cont(static_cast<unsigned char>(s[i + 2u]))) {
			const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
			const bool valid_e0 = (c != 0xE0u || b1 >= 0xA0u);
			const bool not_surrog = (c != 0xEDu || b1 < 0xA0u);
			if (valid_e0 && not_surrog)
				adv = 3u;
		} else if (c >= 0xF0u && c <= 0xF4u && i + 3u < s.size() &&
		           is_cont(static_cast<unsigned char>(s[i + 1u])) &&
		           is_cont(static_cast<unsigned char>(s[i + 2u])) &&
		           is_cont(static_cast<unsigned char>(s[i + 3u]))) {
			const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
			const bool valid_f0 = (c != 0xF0u || b1 >= 0x90u);
			const bool valid_f4 = (c != 0xF4u || b1 <= 0x8Fu);
			if (valid_f0 && valid_f4)
				adv = 4u;
		}
		i += adv;
	}
	offs.push_back(s.size());
	return offs;
}

/* Overflow-free signed int64 step advance toward bound; returns false when loop ends. */
bool safe_advance_step(int64_t &i, int64_t step, int64_t bound)
{
	if (step > 0) {
		if (i >= bound)
			return false;
		const uint64_t dist = static_cast<uint64_t>(bound) - static_cast<uint64_t>(i);
		const uint64_t ustep = static_cast<uint64_t>(step);
		if (ustep >= dist)
			return false;
		i = static_cast<int64_t>(static_cast<uint64_t>(i) + ustep);
		return true;
	}
	if (i <= bound)
		return false;
	const uint64_t dist = static_cast<uint64_t>(i) - static_cast<uint64_t>(bound);
	const uint64_t ustep = 0ull - static_cast<uint64_t>(step);
	if (ustep >= dist)
		return false;
	i = static_cast<int64_t>(static_cast<uint64_t>(i) - ustep);
	return true;
}

} /* namespace cinder::jinja_internal */
