/*
 * Cinder Tier 1E-1: engine/jinja.cpp
 *
 * Zero-dependency C++20 taint-tracking Jinja2 chat-template engine.
 */
#include "text/jinja.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace cinder {

namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

/* ======================================================================== */
/* 1. Taint-Tracking String (ChatSegment provenance)                        */
/* ======================================================================== */

struct JinjaStr {
	std::vector<ChatSegment> segs;

	JinjaStr() = default;
	JinjaStr(std::string s, bool trusted)
	{
		if (!s.empty())
			segs.push_back(ChatSegment{std::move(s), trusted, -1});
	}

	bool empty() const { return segs.empty(); }

	size_t byte_size() const
	{
		size_t n = 0u;
		for (const ChatSegment &s : segs)
			n += s.text.size();
		return n;
	}

	bool any_untrusted() const
	{
		for (const ChatSegment &s : segs) {
			if (!s.special)
				return true;
		}
		return false;
	}

	std::string flat() const
	{
		std::string out;
		out.reserve(byte_size());
		for (const ChatSegment &s : segs)
			out += s.text;
		return out;
	}

	void append(std::string_view text, bool trusted)
	{
		if (text.empty())
			return;
		if (!segs.empty() && segs.back().token < 0 && segs.back().special == trusted) {
			segs.back().text.append(text.data(), text.size());
		} else {
			segs.push_back(ChatSegment{std::string(text), trusted, -1});
		}
	}

	void append(const JinjaStr &other)
	{
		for (const ChatSegment &s : other.segs)
			append(s.text, s.special);
	}

	JinjaStr slice_bytes(size_t start, size_t len) const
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

	JinjaStr strip_chars(std::string_view chars, bool left, bool right) const
	{
		const std::string f = flat();
		auto is_strip = [&](char c) {
			if (chars.empty())
				return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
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

	JinjaStr map_ascii_case(int mode) const /* 0=lower, 1=upper, 2=title, 3=capitalize */
	{
		JinjaStr out;
		bool first_char = true;
		bool in_word    = false;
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
						ch      = static_cast<char>(in_word ? std::tolower(uc) : std::toupper(uc));
						in_word = true;
					} else {
						in_word = false;
					}
				} else {
					ch         = static_cast<char>(first_char ? std::toupper(uc) : std::tolower(uc));
					first_char = false;
				}
			}
			out.append(t, s.special);
		}
		return out;
	}

	JinjaStr replace_sub(std::string_view old_s, const JinjaStr &new_s, int64_t max_count,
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
		size_t pos    = 0u;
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
};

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
			const bool valid_e0    = (c != 0xE0u || b1 >= 0xA0u);
			const bool not_surrog  = (c != 0xEDu || b1 < 0xA0u);
			if (valid_e0 && not_surrog)
				adv = 3u;
		} else if (c >= 0xF0u && c <= 0xF4u && i + 3u < s.size() &&
			   is_cont(static_cast<unsigned char>(s[i + 1u])) &&
			   is_cont(static_cast<unsigned char>(s[i + 2u])) &&
			   is_cont(static_cast<unsigned char>(s[i + 3u]))) {
			const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
			const bool valid_f0    = (c != 0xF0u || b1 >= 0x90u);
			const bool valid_f4    = (c != 0xF4u || b1 <= 0x8Fu);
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
		const uint64_t dist  = static_cast<uint64_t>(bound) - static_cast<uint64_t>(i);
		const uint64_t ustep = static_cast<uint64_t>(step);
		if (ustep >= dist)
			return false;
		i = static_cast<int64_t>(static_cast<uint64_t>(i) + ustep);
		return true;
	}
	if (i <= bound)
		return false;
	const uint64_t dist  = static_cast<uint64_t>(i) - static_cast<uint64_t>(bound);
	const uint64_t ustep = 0ull - static_cast<uint64_t>(step);
	if (ustep >= dist)
		return false;
	i = static_cast<int64_t>(static_cast<uint64_t>(i) - ustep);
	return true;
}

/* ======================================================================== */
/* 2. AST Definitions                                                       */
/* ======================================================================== */

struct Expr;
struct Stmt;
using ExprPtr = std::shared_ptr<Expr>;
using StmtPtr = std::shared_ptr<Stmt>;

struct KwArg {
	std::string name;
	ExprPtr     value;
};

struct CallArgs {
	std::vector<ExprPtr> pos;
	std::vector<KwArg>   kw;
};

struct Expr {
	enum class Kind {
		None,
		Bool,
		Int,
		Float,
		String,
		Var,
		List,
		Tuple,
		Dict,
		Unary,
		Binary,
		Ternary,
		Attr,
		Subscript,
		Slice,
		Call,
		Filter,
		Test,
		ListComp,
	};
	Kind kind = Kind::None;

	bool        bval = false;
	int64_t     ival = 0;
	double      fval = 0.0;
	std::string sval; /* String, Var, Unary/Binary op, Attr/Filter/Test name */
	bool        negated = false; /* is not / not in */

	ExprPtr lhs;
	ExprPtr rhs;
	ExprPtr third; /* ternary false branch, or slice step */
	bool    has_slice_start = false;
	bool    has_slice_stop  = false;
	bool    has_slice_step  = false;

	std::vector<ExprPtr>                      items;
	std::vector<std::pair<ExprPtr, ExprPtr>>  pairs; /* Dict */
	CallArgs                                  args;  /* Call, Filter, Test */

	/* ListComp: [lhs for comp_vars in rhs (if third)] */
	std::vector<std::string> comp_vars;
};

struct MacroParam {
	std::string name;
	ExprPtr     default_val;
};

struct IfBranch {
	ExprPtr              cond; /* nullptr for else */
	std::vector<StmtPtr> body;
};

struct Stmt {
	enum class Kind {
		Text,
		Output,
		If,
		For,
		Set,
		SetAttr,
		SetBlock,
		Macro,
		CallBlock,
		Break,
		Continue,
	};
	Kind kind = Kind::Text;

	std::string              text;
	ExprPtr                  expr;
	std::vector<IfBranch>    branches;
	std::vector<std::string> targets; /* For / Set tuple targets */
	std::string              attr;    /* SetAttr: target.attr = expr */
	ExprPtr                  filter;  /* For ... if filter */
	std::vector<StmtPtr>     body;
	std::vector<StmtPtr>     else_body;
	std::vector<MacroParam>  params;
	CallArgs                 call_args;
};

/* ======================================================================== */
/* 3. Template Lexer & Expression Lexer                                     */
/* ======================================================================== */

struct TplChunk {
	enum class Kind { Text, Expr, Stmt };
	Kind        kind = Kind::Text;
	std::string body;
};

/* Find closing delimiter while respecting quoted strings inside {{ }} / {% %}. */
size_t find_tag_end(std::string_view src, size_t start, std::string_view close_tok)
{
	char quote = '\0';
	for (size_t i = start; i + close_tok.size() <= src.size(); i++) {
		const char c = src[i];
		if (quote != '\0') {
			if (c == '\\' && i + 1u < src.size()) {
				i++;
				continue;
			}
			if (c == quote)
				quote = '\0';
			continue;
		}
		if (c == '\'' || c == '"') {
			quote = c;
			continue;
		}
		if (src.substr(i, close_tok.size()) == close_tok)
			return i;
	}
	return std::string_view::npos;
}

bool is_ws_char(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

void rstrip_all_ws(std::string &s)
{
	while (!s.empty() && is_ws_char(s.back()))
		s.pop_back();
}

void lstrip_line_spaces_at_end(std::string &s)
{
	size_t i = s.size();
	while (i > 0u && (s[i - 1u] == ' ' || s[i - 1u] == '\t'))
		i--;
	if (i == 0u || s[i - 1u] == '\n')
		s.erase(i);
}

int lex_template(std::string_view src, std::vector<TplChunk> &chunks, std::string *err)
{
	chunks.clear();
	size_t pos        = 0u;
	bool   strip_next = false;
	bool   trim_nl    = false;

	auto push_text = [&](std::string text) {
		if (strip_next) {
			size_t a = 0u;
			while (a < text.size() && is_ws_char(text[a]))
				a++;
			text.erase(0u, a);
			strip_next = false;
			trim_nl    = false;
		} else if (trim_nl) {
			if (!text.empty() && text[0] == '\r' && text.size() >= 2u && text[1] == '\n')
				text.erase(0u, 2u);
			else if (!text.empty() && text[0] == '\n')
				text.erase(0u, 1u);
			trim_nl = false;
		}
		if (text.empty())
			return;
		if (!chunks.empty() && chunks.back().kind == TplChunk::Kind::Text)
			chunks.back().body += text;
		else
			chunks.push_back(TplChunk{TplChunk::Kind::Text, std::move(text)});
	};

	while (pos < src.size()) {
		const size_t open = src.find('{', pos);
		if (open == std::string_view::npos || open + 1u >= src.size()) {
			push_text(std::string(src.substr(pos)));
			break;
		}
		const char next_c = src[open + 1u];
		if (next_c != '{' && next_c != '%' && next_c != '#') {
			push_text(std::string(src.substr(pos, open - pos + 1u)));
			pos = open + 1u;
			continue;
		}

		/* Flush preceding text before handling delimiter trim. */
		push_text(std::string(src.substr(pos, open - pos)));

		const char close_ch = (next_c == '{') ? '}' : next_c;
		std::string close_tok;
		close_tok.push_back(close_ch);
		close_tok.push_back('}');

		size_t body_start = open + 2u;
		bool   lstrip_exp = false;
		if (body_start < src.size() && (src[body_start] == '-' || src[body_start] == '+')) {
			lstrip_exp = (src[body_start] == '-');
			body_start++;
		}

		size_t close_pos = std::string_view::npos;
		if (next_c == '#') {
			close_pos = src.find("#}", body_start);
		} else {
			close_pos = find_tag_end(src, body_start, close_tok);
		}
		if (close_pos == std::string_view::npos) {
			set_err(err, "unterminated Jinja2 tag starting at byte " + std::to_string(open));
			return -EINVAL;
		}

		size_t body_end   = close_pos;
		bool   rstrip_exp = false;
		bool   plus_right = false;
		if (body_end > body_start && (src[body_end - 1u] == '-' || src[body_end - 1u] == '+')) {
			rstrip_exp = (src[body_end - 1u] == '-');
			plus_right = (src[body_end - 1u] == '+');
			body_end--;
		}

		if (lstrip_exp) {
			if (!chunks.empty() && chunks.back().kind == TplChunk::Kind::Text) {
				rstrip_all_ws(chunks.back().body);
				if (chunks.back().body.empty())
					chunks.pop_back();
			}
		} else if (next_c == '%' || next_c == '#') {
			/* HF default lstrip_blocks=True on {% ... %} and {# ... #} (unless '+' used),
			 * strictly when the tag is preceded only by spaces/tabs since line start in src. */
			bool line_leading_only = true;
			size_t scan = open;
			while (scan > 0u && (src[scan - 1u] == ' ' || src[scan - 1u] == '\t'))
				scan--;
			if (scan > 0u && src[scan - 1u] != '\n')
				line_leading_only = false;
			if (line_leading_only &&
			    !(open + 2u < src.size() && src[open + 2u] == '+') &&
			    !chunks.empty() && chunks.back().kind == TplChunk::Kind::Text) {
				lstrip_line_spaces_at_end(chunks.back().body);
				if (chunks.back().body.empty())
					chunks.pop_back();
			}
		}

		std::string_view inner = src.substr(body_start, body_end - body_start);
		auto trim_sv = [](std::string_view v) {
			size_t a = 0u, b = v.size();
			while (a < b && is_ws_char(v[a]))
				a++;
			while (b > a && is_ws_char(v[b - 1u]))
				b--;
			return v.substr(a, b - a);
		};

		pos = close_pos + 2u;

		if (next_c == '%' && trim_sv(inner) == "raw") {
			/* Consume until matching {% endraw %}. */
			strip_next = rstrip_exp;
			trim_nl    = (!rstrip_exp && !plus_right);
			std::string raw_buf;
			bool found_end = false;
			while (pos < src.size()) {
				const size_t p2 = src.find("{%", pos);
				if (p2 == std::string_view::npos)
					break;
				size_t bs = p2 + 2u;
				bool   le = false;
				if (bs < src.size() && (src[bs] == '-' || src[bs] == '+')) {
					le = (src[bs] == '-');
					bs++;
				}
				const size_t ce = src.find("%}", bs);
				if (ce == std::string_view::npos)
					break;
				size_t be = ce;
				bool   re = false;
				if (be > bs && (src[be - 1u] == '-' || src[be - 1u] == '+')) {
					re = (src[be - 1u] == '-');
					be--;
				}
				if (trim_sv(src.substr(bs, be - bs)) == "endraw") {
					raw_buf.append(src.substr(pos, p2 - pos));
					if (le)
						rstrip_all_ws(raw_buf);
					push_text(std::move(raw_buf));
					strip_next = re;
					trim_nl    = !re;
					pos        = ce + 2u;
					found_end  = true;
					break;
				}
				raw_buf.append(src.substr(pos, ce + 2u - pos));
				pos = ce + 2u;
			}
			if (!found_end) {
				set_err(err, "unterminated {% raw %} block");
				return -EINVAL;
			}
			continue;
		}

		if (next_c == '{') {
			chunks.push_back(TplChunk{TplChunk::Kind::Expr, std::string(inner)});
			strip_next = rstrip_exp;
			trim_nl    = false;
		} else if (next_c == '%') {
			chunks.push_back(TplChunk{TplChunk::Kind::Stmt, std::string(inner)});
			strip_next = rstrip_exp;
			trim_nl    = (!rstrip_exp && !plus_right);
		} else {
			/* Comment {# ... #}: discard, apply right trim. */
			strip_next = rstrip_exp;
			trim_nl    = (!rstrip_exp && !plus_right);
		}
	}
	return 0;
}

/* Expression tokens */
struct Tok {
	enum class Kind {
		Eof,
		Ident,
		Int,
		Float,
		String,
		LParen,
		RParen,
		LBracket,
		RBracket,
		LBrace,
		RBrace,
		Dot,
		Comma,
		Colon,
		Pipe,
		Tilde,
		Plus,
		Minus,
		Star,
		StarStar,
		Slash,
		SlashSlash,
		Percent,
		Assign,
		Eq,
		Ne,
		Lt,
		Le,
		Gt,
		Ge,
	};
	Kind        kind = Kind::Eof;
	std::string text;
	int64_t     ival = 0;
	double      fval = 0.0;
};

void append_utf8_cp(std::string &out, uint32_t cp)
{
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
}

int parse_hex_digits(std::string_view s, size_t pos, size_t n, uint32_t &out)
{
	if (pos + n > s.size())
		return -EINVAL;
	uint32_t v = 0u;
	for (size_t i = 0u; i < n; i++) {
		const char c = s[pos + i];
		uint32_t   d = 0u;
		if (c >= '0' && c <= '9')
			d = static_cast<uint32_t>(c - '0');
		else if (c >= 'a' && c <= 'f')
			d = 10u + static_cast<uint32_t>(c - 'a');
		else if (c >= 'A' && c <= 'F')
			d = 10u + static_cast<uint32_t>(c - 'A');
		else
			return -EINVAL;
		v = (v << 4) | d;
	}
	out = v;
	return 0;
}

int lex_expr(std::string_view s, std::vector<Tok> &out, std::string *err)
{
	out.clear();
	size_t i = 0u;
	while (i < s.size()) {
		if (is_ws_char(s[i])) {
			i++;
			continue;
		}
		const char c = s[i];
		if (c == '\'' || c == '"') {
			const char q = c;
			i++;
			std::string val;
			bool closed = false;
			while (i < s.size()) {
				if (s[i] == q) {
					i++;
					closed = true;
					break;
				}
				if (s[i] == '\\') {
					i++;
					if (i >= s.size())
						break;
					const char e = s[i++];
					switch (e) {
					case 'n':  val.push_back('\n'); break;
					case 'r':  val.push_back('\r'); break;
					case 't':  val.push_back('\t'); break;
					case 'b':  val.push_back('\b'); break;
					case 'f':  val.push_back('\f'); break;
					case '\\': val.push_back('\\'); break;
					case '\'': val.push_back('\''); break;
					case '"':  val.push_back('"'); break;
					case '0':  val.push_back('\0'); break;
					case 'x': {
						uint32_t cp = 0u;
						if (parse_hex_digits(s, i, 2u, cp) != 0) {
							set_err(err, "invalid \\x escape in Jinja string");
							return -EINVAL;
						}
						val.push_back(static_cast<char>(cp));
						i += 2u;
						break;
					}
					case 'u': {
						uint32_t cp = 0u;
						if (parse_hex_digits(s, i, 4u, cp) != 0) {
							set_err(err, "invalid \\u escape in Jinja string");
							return -EINVAL;
						}
						i += 4u;
						if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6u <= s.size() &&
						    s[i] == '\\' && s[i + 1u] == 'u') {
							uint32_t lo = 0u;
							if (parse_hex_digits(s, i + 2u, 4u, lo) == 0 &&
							    lo >= 0xDC00u && lo <= 0xDFFFu) {
								cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
								i += 6u;
							}
						}
						append_utf8_cp(val, cp);
						break;
					}
					case 'U': {
						uint32_t cp = 0u;
						if (parse_hex_digits(s, i, 8u, cp) != 0) {
							set_err(err, "invalid \\U escape in Jinja string");
							return -EINVAL;
						}
						i += 8u;
						append_utf8_cp(val, cp);
						break;
					}
					default:
						val.push_back('\\');
						val.push_back(e);
						break;
					}
				} else {
					val.push_back(s[i++]);
				}
			}
			if (!closed) {
				set_err(err, "unterminated string literal in Jinja expression");
				return -EINVAL;
			}
			/* Adjacent string literals concatenate in Jinja2/Python. */
			if (!out.empty() && out.back().kind == Tok::Kind::String)
				out.back().text += val;
			else
				out.push_back(Tok{Tok::Kind::String, std::move(val), 0, 0.0});
			continue;
		}
		if (std::isdigit(static_cast<unsigned char>(c))) {
			const size_t start = i;
			bool is_float      = false;
			while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])))
				i++;
			if (i + 1u < s.size() && s[i] == '.' && std::isdigit(static_cast<unsigned char>(s[i + 1u]))) {
				is_float = true;
				i++;
				while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])))
					i++;
			}
			if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
				is_float = true;
				i++;
				if (i < s.size() && (s[i] == '+' || s[i] == '-'))
					i++;
				while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])))
					i++;
			}
			std::string num(s.substr(start, i - start));
			if (is_float) {
				out.push_back(Tok{Tok::Kind::Float, num, 0, std::strtod(num.c_str(), nullptr)});
			} else {
				errno = 0;
				char *ep = nullptr;
				long long v = std::strtoll(num.c_str(), &ep, 10);
				if (errno == ERANGE)
					out.push_back(Tok{Tok::Kind::Float, num, 0, std::strtod(num.c_str(), nullptr)});
				else
					out.push_back(Tok{Tok::Kind::Int, num, static_cast<int64_t>(v), 0.0});
			}
			continue;
		}
		if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
			const size_t start = i;
			while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_'))
				i++;
			out.push_back(Tok{Tok::Kind::Ident, std::string(s.substr(start, i - start)), 0, 0.0});
			continue;
		}
		auto two = [&](char b) { return i + 1u < s.size() && s[i + 1u] == b; };
		switch (c) {
		case '(': out.push_back(Tok{Tok::Kind::LParen, "(", 0, 0.0}); i++; break;
		case ')': out.push_back(Tok{Tok::Kind::RParen, ")", 0, 0.0}); i++; break;
		case '[': out.push_back(Tok{Tok::Kind::LBracket, "[", 0, 0.0}); i++; break;
		case ']': out.push_back(Tok{Tok::Kind::RBracket, "]", 0, 0.0}); i++; break;
		case '{': out.push_back(Tok{Tok::Kind::LBrace, "{", 0, 0.0}); i++; break;
		case '}': out.push_back(Tok{Tok::Kind::RBrace, "}", 0, 0.0}); i++; break;
		case '.': out.push_back(Tok{Tok::Kind::Dot, ".", 0, 0.0}); i++; break;
		case ',': out.push_back(Tok{Tok::Kind::Comma, ",", 0, 0.0}); i++; break;
		case ':': out.push_back(Tok{Tok::Kind::Colon, ":", 0, 0.0}); i++; break;
		case '|': out.push_back(Tok{Tok::Kind::Pipe, "|", 0, 0.0}); i++; break;
		case '~': out.push_back(Tok{Tok::Kind::Tilde, "~", 0, 0.0}); i++; break;
		case '+': out.push_back(Tok{Tok::Kind::Plus, "+", 0, 0.0}); i++; break;
		case '-': out.push_back(Tok{Tok::Kind::Minus, "-", 0, 0.0}); i++; break;
		case '%': out.push_back(Tok{Tok::Kind::Percent, "%", 0, 0.0}); i++; break;
		case '*':
			if (two('*')) { out.push_back(Tok{Tok::Kind::StarStar, "**", 0, 0.0}); i += 2u; }
			else          { out.push_back(Tok{Tok::Kind::Star, "*", 0, 0.0}); i++; }
			break;
		case '/':
			if (two('/')) { out.push_back(Tok{Tok::Kind::SlashSlash, "//", 0, 0.0}); i += 2u; }
			else          { out.push_back(Tok{Tok::Kind::Slash, "/", 0, 0.0}); i++; }
			break;
		case '=':
			if (two('=')) { out.push_back(Tok{Tok::Kind::Eq, "==", 0, 0.0}); i += 2u; }
			else          { out.push_back(Tok{Tok::Kind::Assign, "=", 0, 0.0}); i++; }
			break;
		case '!':
			if (two('=')) { out.push_back(Tok{Tok::Kind::Ne, "!=", 0, 0.0}); i += 2u; }
			else {
				set_err(err, "unexpected '!' in Jinja expression (use 'not' or '!=')");
				return -EINVAL;
			}
			break;
		case '<':
			if (two('=')) { out.push_back(Tok{Tok::Kind::Le, "<=", 0, 0.0}); i += 2u; }
			else          { out.push_back(Tok{Tok::Kind::Lt, "<", 0, 0.0}); i++; }
			break;
		case '>':
			if (two('=')) { out.push_back(Tok{Tok::Kind::Ge, ">=", 0, 0.0}); i += 2u; }
			else          { out.push_back(Tok{Tok::Kind::Gt, ">", 0, 0.0}); i++; }
			break;
		default:
			set_err(err, std::string("unexpected character '") + c + "' in Jinja expression");
			return -EINVAL;
		}
	}
	out.push_back(Tok{Tok::Kind::Eof, "", 0, 0.0});
	return 0;
}

/* ======================================================================== */
/* 4. Expression & Statement Parser                                         */
/* ======================================================================== */

class ExprParser {
public:
	ExprParser(const std::vector<Tok> &toks, uint32_t max_depth, uint32_t base_depth, std::string *err)
	    : toks_(toks), max_depth_(max_depth), depth_(base_depth), err_(err)
	{
	}

	const Tok &peek(size_t off = 0u) const
	{
		return (pos_ + off < toks_.size()) ? toks_[pos_ + off] : toks_.back();
	}
	bool at_eof() const { return peek().kind == Tok::Kind::Eof; }
	bool is_kw(std::string_view kw, size_t off = 0u) const
	{
		return peek(off).kind == Tok::Kind::Ident && peek(off).text == kw;
	}
	const Tok &advance()
	{
		const Tok &t = peek();
		if (pos_ + 1u < toks_.size())
			pos_++;
		return t;
	}
	bool match(Tok::Kind k)
	{
		if (peek().kind == k) {
			advance();
			return true;
		}
		return false;
	}
	bool match_kw(std::string_view kw)
	{
		if (is_kw(kw)) {
			advance();
			return true;
		}
		return false;
	}

	ExprPtr parse_expr(bool allow_ternary = true)
	{
		if (depth_ >= max_depth_) {
			set_err(err_, "Jinja2 expression nesting exceeds max_ast_depth");
			return nullptr;
		}
		depth_++;
		ExprPtr e = parse_or();
		if (e && allow_ternary && match_kw("if")) {
			ExprPtr cond = parse_or();
			if (!cond) {
				depth_--;
				return nullptr;
			}
			ExprPtr fbranch;
			if (match_kw("else")) {
				fbranch = parse_expr(true);
				if (!fbranch) {
					depth_--;
					return nullptr;
				}
			} else {
				fbranch       = std::make_shared<Expr>();
				fbranch->kind = Expr::Kind::String;
			}
			auto t   = std::make_shared<Expr>();
			t->kind  = Expr::Kind::Ternary;
			t->lhs   = cond;
			t->rhs   = e;
			t->third = fbranch;
			e        = std::move(t);
		}
		depth_--;
		return e;
	}

	bool parse_call_args(CallArgs &out)
	{
		if (!match(Tok::Kind::LParen)) {
			set_err(err_, "expected '('");
			return false;
		}
		if (match(Tok::Kind::RParen))
			return true;
		for (;;) {
			if (peek().kind == Tok::Kind::Ident && peek(1u).kind == Tok::Kind::Assign) {
				std::string k = advance().text;
				advance(); /* '=' */
				ExprPtr v = parse_expr();
				if (!v)
					return false;
				out.kw.push_back(KwArg{std::move(k), std::move(v)});
			} else {
				ExprPtr v = parse_expr();
				if (!v)
					return false;
				out.pos.push_back(std::move(v));
			}
			if (match(Tok::Kind::Comma)) {
				if (peek().kind == Tok::Kind::RParen) {
					advance();
					return true;
				}
				continue;
			}
			if (!match(Tok::Kind::RParen)) {
				set_err(err_, "expected ',' or ')' in call arguments");
				return false;
			}
			return true;
		}
	}

private:
	const std::vector<Tok> &toks_;
	size_t                  pos_ = 0u;
	uint32_t                max_depth_;
	uint32_t                depth_;
	std::string            *err_;

	ExprPtr parse_or()
	{
		ExprPtr e = parse_and();
		while (e && match_kw("or")) {
			ExprPtr r = parse_and();
			if (!r)
				return nullptr;
			auto b  = std::make_shared<Expr>();
			b->kind = Expr::Kind::Binary;
			b->sval = "or";
			b->lhs  = std::move(e);
			b->rhs  = std::move(r);
			e       = std::move(b);
		}
		return e;
	}

	ExprPtr parse_and()
	{
		ExprPtr e = parse_not();
		while (e && match_kw("and")) {
			ExprPtr r = parse_not();
			if (!r)
				return nullptr;
			auto b  = std::make_shared<Expr>();
			b->kind = Expr::Kind::Binary;
			b->sval = "and";
			b->lhs  = std::move(e);
			b->rhs  = std::move(r);
			e       = std::move(b);
		}
		return e;
	}

	ExprPtr parse_not()
	{
		if (match_kw("not")) {
			ExprPtr inner = parse_not();
			if (!inner)
				return nullptr;
			auto u  = std::make_shared<Expr>();
			u->kind = Expr::Kind::Unary;
			u->sval = "not";
			u->lhs  = std::move(inner);
			return u;
		}
		return parse_compare();
	}

	ExprPtr parse_compare()
	{
		ExprPtr e = parse_concat();
		if (!e)
			return nullptr;
		for (;;) {
			if (match_kw("is")) {
				bool neg = match_kw("not");
				if (peek().kind != Tok::Kind::Ident) {
					set_err(err_, "expected test name after 'is'");
					return nullptr;
				}
				std::string tname = advance().text;
				auto t            = std::make_shared<Expr>();
				t->kind           = Expr::Kind::Test;
				t->lhs            = std::move(e);
				t->sval           = std::move(tname);
				t->negated        = neg;
				if (peek().kind == Tok::Kind::LParen) {
					if (!parse_call_args(t->args))
						return nullptr;
				} else if (peek().kind == Tok::Kind::String || peek().kind == Tok::Kind::Int ||
					   peek().kind == Tok::Kind::Float ||
					   (peek().kind == Tok::Kind::Ident && !is_kw("and") && !is_kw("or") &&
					    !is_kw("if") && !is_kw("else") && !is_kw("not") && !is_kw("in") &&
					    !is_kw("is"))) {
					/* Support single-arg unparenthesized tests like `x is equalto "foo"` or `x is divisibleby 2`. */
					ExprPtr arg = parse_concat();
					if (!arg)
						return nullptr;
					t->args.pos.push_back(std::move(arg));
				}
				e = std::move(t);
				continue;
			}
			std::string op;
			bool neg = false;
			if (match(Tok::Kind::Eq))        op = "==";
			else if (match(Tok::Kind::Ne))   op = "!=";
			else if (match(Tok::Kind::Lt))   op = "<";
			else if (match(Tok::Kind::Le))   op = "<=";
			else if (match(Tok::Kind::Gt))   op = ">";
			else if (match(Tok::Kind::Ge))   op = ">=";
			else if (match_kw("in"))         op = "in";
			else if (is_kw("not") && is_kw("in", 1u)) {
				advance();
				advance();
				op  = "in";
				neg = true;
			} else {
				break;
			}
			ExprPtr r = parse_concat();
			if (!r)
				return nullptr;
			auto b     = std::make_shared<Expr>();
			b->kind    = Expr::Kind::Binary;
			b->sval    = std::move(op);
			b->negated = neg;
			b->lhs     = std::move(e);
			b->rhs     = std::move(r);
			e          = std::move(b);
		}
		return e;
	}

	ExprPtr parse_concat()
	{
		ExprPtr e = parse_add();
		while (e && match(Tok::Kind::Tilde)) {
			ExprPtr r = parse_add();
			if (!r)
				return nullptr;
			auto b  = std::make_shared<Expr>();
			b->kind = Expr::Kind::Binary;
			b->sval = "~";
			b->lhs  = std::move(e);
			b->rhs  = std::move(r);
			e       = std::move(b);
		}
		return e;
	}

	ExprPtr parse_add()
	{
		ExprPtr e = parse_mul();
		while (e && (peek().kind == Tok::Kind::Plus || peek().kind == Tok::Kind::Minus)) {
			std::string op = advance().text;
			ExprPtr r      = parse_mul();
			if (!r)
				return nullptr;
			auto b  = std::make_shared<Expr>();
			b->kind = Expr::Kind::Binary;
			b->sval = std::move(op);
			b->lhs  = std::move(e);
			b->rhs  = std::move(r);
			e       = std::move(b);
		}
		return e;
	}

	ExprPtr parse_mul()
	{
		ExprPtr e = parse_unary();
		while (e && (peek().kind == Tok::Kind::Star || peek().kind == Tok::Kind::Slash ||
			     peek().kind == Tok::Kind::SlashSlash || peek().kind == Tok::Kind::Percent)) {
			std::string op = advance().text;
			ExprPtr r      = parse_unary();
			if (!r)
				return nullptr;
			auto b  = std::make_shared<Expr>();
			b->kind = Expr::Kind::Binary;
			b->sval = std::move(op);
			b->lhs  = std::move(e);
			b->rhs  = std::move(r);
			e       = std::move(b);
		}
		return e;
	}

	ExprPtr parse_unary()
	{
		if (peek().kind == Tok::Kind::Plus || peek().kind == Tok::Kind::Minus) {
			std::string op = advance().text;
			ExprPtr inner  = parse_unary();
			if (!inner)
				return nullptr;
			auto u  = std::make_shared<Expr>();
			u->kind = Expr::Kind::Unary;
			u->sval = std::move(op);
			u->lhs  = std::move(inner);
			return u;
		}
		return parse_power();
	}

	ExprPtr parse_power()
	{
		ExprPtr e = parse_postfix();
		if (e && match(Tok::Kind::StarStar)) {
			ExprPtr r = parse_unary();
			if (!r)
				return nullptr;
			auto b  = std::make_shared<Expr>();
			b->kind = Expr::Kind::Binary;
			b->sval = "**";
			b->lhs  = std::move(e);
			b->rhs  = std::move(r);
			e       = std::move(b);
		}
		return e;
	}

	ExprPtr parse_postfix()
	{
		ExprPtr e = parse_primary();
		if (!e)
			return nullptr;
		for (;;) {
			if (match(Tok::Kind::Dot)) {
				if (peek().kind != Tok::Kind::Ident && peek().kind != Tok::Kind::Int) {
					set_err(err_, "expected attribute name after '.'");
					return nullptr;
				}
				std::string attr = advance().text;
				auto a           = std::make_shared<Expr>();
				a->kind          = Expr::Kind::Attr;
				a->lhs           = std::move(e);
				a->sval          = std::move(attr);
				e                = std::move(a);
			} else if (match(Tok::Kind::LBracket)) {
				/* Subscript or Slice [a:b:c] */
				ExprPtr start;
				bool    is_slice = false;
				if (peek().kind == Tok::Kind::Colon) {
					is_slice = true;
				} else {
					start = parse_expr();
					if (!start)
						return nullptr;
					if (peek().kind == Tok::Kind::Colon)
						is_slice = true;
				}
				if (!is_slice) {
					if (!match(Tok::Kind::RBracket)) {
						set_err(err_, "expected ']' after subscript");
						return nullptr;
					}
					auto sub  = std::make_shared<Expr>();
					sub->kind = Expr::Kind::Subscript;
					sub->lhs  = std::move(e);
					sub->rhs  = std::move(start);
					e         = std::move(sub);
				} else {
					advance(); /* first ':' */
					auto sl            = std::make_shared<Expr>();
					sl->kind           = Expr::Kind::Slice;
					sl->items.push_back(std::move(e));
					if (start) {
						sl->lhs             = std::move(start);
						sl->has_slice_start = true;
					}
					if (peek().kind != Tok::Kind::Colon && peek().kind != Tok::Kind::RBracket) {
						sl->rhs = parse_expr();
						if (!sl->rhs)
							return nullptr;
						sl->has_slice_stop = true;
					}
					if (match(Tok::Kind::Colon)) {
						if (peek().kind != Tok::Kind::RBracket) {
							sl->third = parse_expr();
							if (!sl->third)
								return nullptr;
							sl->has_slice_step = true;
						}
					}
					if (!match(Tok::Kind::RBracket)) {
						set_err(err_, "expected ']' after slice");
						return nullptr;
					}
					e = std::move(sl);
				}
			} else if (peek().kind == Tok::Kind::LParen) {
				auto c  = std::make_shared<Expr>();
				c->kind = Expr::Kind::Call;
				c->lhs  = std::move(e);
				if (!parse_call_args(c->args))
					return nullptr;
				e = std::move(c);
			} else if (match(Tok::Kind::Pipe)) {
				if (peek().kind != Tok::Kind::Ident) {
					set_err(err_, "expected filter name after '|'");
					return nullptr;
				}
				auto f  = std::make_shared<Expr>();
				f->kind = Expr::Kind::Filter;
				f->lhs  = std::move(e);
				f->sval = advance().text;
				if (peek().kind == Tok::Kind::LParen) {
					if (!parse_call_args(f->args))
						return nullptr;
				}
				e = std::move(f);
			} else {
				break;
			}
		}
		return e;
	}

	ExprPtr parse_primary()
	{
		const Tok &t = peek();
		if (t.kind == Tok::Kind::Int) {
			auto e  = std::make_shared<Expr>();
			e->kind = Expr::Kind::Int;
			e->ival = advance().ival;
			return e;
		}
		if (t.kind == Tok::Kind::Float) {
			auto e  = std::make_shared<Expr>();
			e->kind = Expr::Kind::Float;
			e->fval = advance().fval;
			return e;
		}
		if (t.kind == Tok::Kind::String) {
			auto e  = std::make_shared<Expr>();
			e->kind = Expr::Kind::String;
			e->sval = advance().text;
			return e;
		}
		if (t.kind == Tok::Kind::Ident) {
			std::string id = advance().text;
			auto e         = std::make_shared<Expr>();
			if (id == "true" || id == "True") {
				e->kind = Expr::Kind::Bool;
				e->bval = true;
			} else if (id == "false" || id == "False") {
				e->kind = Expr::Kind::Bool;
				e->bval = false;
			} else if (id == "none" || id == "None") {
				e->kind = Expr::Kind::None;
			} else {
				e->kind = Expr::Kind::Var;
				e->sval = std::move(id);
			}
			return e;
		}
		if (match(Tok::Kind::LParen)) {
			if (match(Tok::Kind::RParen)) {
				auto e  = std::make_shared<Expr>();
				e->kind = Expr::Kind::Tuple;
				return e;
			}
			ExprPtr first = parse_expr();
			if (!first)
				return nullptr;
			if (match(Tok::Kind::Comma)) {
				auto tup  = std::make_shared<Expr>();
				tup->kind = Expr::Kind::Tuple;
				tup->items.push_back(std::move(first));
				if (!match(Tok::Kind::RParen)) {
					for (;;) {
						ExprPtr elem = parse_expr();
						if (!elem)
							return nullptr;
						tup->items.push_back(std::move(elem));
						if (match(Tok::Kind::Comma)) {
							if (match(Tok::Kind::RParen))
								break;
							continue;
						}
						if (!match(Tok::Kind::RParen)) {
							set_err(err_, "expected ')' in tuple literal");
							return nullptr;
						}
						break;
					}
				}
				return tup;
			}
			if (!match(Tok::Kind::RParen)) {
				set_err(err_, "expected ')'");
				return nullptr;
			}
			return first;
		}
		if (match(Tok::Kind::LBracket)) {
			auto lst  = std::make_shared<Expr>();
			lst->kind = Expr::Kind::List;
			if (match(Tok::Kind::RBracket))
				return lst;
			ExprPtr first = parse_expr();
			if (!first)
				return nullptr;
			if (match_kw("for")) {
				/* List comprehension: [expr for x(, y) in seq (if cond)] */
				auto comp  = std::make_shared<Expr>();
				comp->kind = Expr::Kind::ListComp;
				comp->lhs  = std::move(first);
				for (;;) {
					if (peek().kind != Tok::Kind::Ident) {
						set_err(err_, "expected loop variable in list comprehension");
						return nullptr;
					}
					comp->comp_vars.push_back(advance().text);
					if (!match(Tok::Kind::Comma))
						break;
				}
				if (!match_kw("in")) {
					set_err(err_, "expected 'in' in list comprehension");
					return nullptr;
				}
				comp->rhs = parse_expr(false);
				if (!comp->rhs)
					return nullptr;
				if (match_kw("if")) {
					comp->third = parse_expr();
					if (!comp->third)
						return nullptr;
				}
				if (!match(Tok::Kind::RBracket)) {
					set_err(err_, "expected ']' closing list comprehension");
					return nullptr;
				}
				return comp;
			}
			lst->items.push_back(std::move(first));
			while (match(Tok::Kind::Comma)) {
				if (peek().kind == Tok::Kind::RBracket)
					break;
				ExprPtr elem = parse_expr();
				if (!elem)
					return nullptr;
				lst->items.push_back(std::move(elem));
			}
			if (!match(Tok::Kind::RBracket)) {
				set_err(err_, "expected ']' in list literal");
				return nullptr;
			}
			return lst;
		}
		if (match(Tok::Kind::LBrace)) {
			auto d  = std::make_shared<Expr>();
			d->kind = Expr::Kind::Dict;
			if (match(Tok::Kind::RBrace))
				return d;
			for (;;) {
				ExprPtr k = parse_expr();
				if (!k)
					return nullptr;
				if (!match(Tok::Kind::Colon)) {
					set_err(err_, "expected ':' in dict literal");
					return nullptr;
				}
				ExprPtr v = parse_expr();
				if (!v)
					return nullptr;
				d->pairs.emplace_back(std::move(k), std::move(v));
				if (match(Tok::Kind::Comma)) {
					if (peek().kind == Tok::Kind::RBrace) {
						advance();
						return d;
					}
					continue;
				}
				if (!match(Tok::Kind::RBrace)) {
					set_err(err_, "expected '}' in dict literal");
					return nullptr;
				}
				return d;
			}
		}
		set_err(err_, "unexpected token '" + t.text + "' in Jinja expression");
		return nullptr;
	}
};

class TemplateParser {
public:
	TemplateParser(const std::vector<TplChunk> &chunks, uint32_t max_depth, std::string *err)
	    : chunks_(chunks), max_depth_(max_depth), err_(err)
	{
	}

	int parse_block(std::vector<StmtPtr> &out,
			const std::vector<std::string_view> &stop_kws,
			std::string &matched_kw,
			std::vector<Tok> &matched_toks,
			uint32_t depth)
	{
		if (depth > max_depth_) {
			set_err(err_, "Jinja2 block nesting exceeds max_ast_depth");
			return -EINVAL;
		}
		while (pos_ < chunks_.size()) {
			const TplChunk &ch = chunks_[pos_++];
			if (ch.kind == TplChunk::Kind::Text) {
				auto st  = std::make_shared<Stmt>();
				st->kind = Stmt::Kind::Text;
				st->text = ch.body;
				out.push_back(std::move(st));
				continue;
			}
			if (ch.kind == TplChunk::Kind::Expr) {
				std::vector<Tok> toks;
				if (lex_expr(ch.body, toks, err_) != 0)
					return -EINVAL;
				ExprParser ep(toks, max_depth_, depth, err_);
				ExprPtr    e = ep.parse_expr();
				if (!e || !ep.at_eof()) {
					if (e)
						set_err(err_, "unexpected trailing token '" + ep.peek().text + "' in {{ }}");
					return -EINVAL;
				}
				auto st  = std::make_shared<Stmt>();
				st->kind = Stmt::Kind::Output;
				st->expr = std::move(e);
				out.push_back(std::move(st));
				continue;
			}
			/* Statement chunk {% ... %} */
			std::vector<Tok> toks;
			if (lex_expr(ch.body, toks, err_) != 0)
				return -EINVAL;
			if (toks.empty() || toks[0].kind != Tok::Kind::Ident) {
				set_err(err_, "expected statement keyword in {% ... %}");
				return -EINVAL;
			}
			const std::string &kw = toks[0].text;
			for (std::string_view stop : stop_kws) {
				if (kw == stop) {
					matched_kw   = kw;
					matched_toks = std::move(toks);
					return 0;
				}
			}
			if (kw == "if") {
				int rc = parse_if(toks, out, depth + 1u);
				if (rc != 0)
					return rc;
			} else if (kw == "for") {
				int rc = parse_for(toks, out, depth + 1u);
				if (rc != 0)
					return rc;
			} else if (kw == "set") {
				int rc = parse_set(toks, out, depth + 1u);
				if (rc != 0)
					return rc;
			} else if (kw == "macro") {
				int rc = parse_macro(toks, out, depth + 1u);
				if (rc != 0)
					return rc;
			} else if (kw == "call") {
				int rc = parse_call(toks, out, depth + 1u);
				if (rc != 0)
					return rc;
			} else if (kw == "break") {
				auto st  = std::make_shared<Stmt>();
				st->kind = Stmt::Kind::Break;
				out.push_back(std::move(st));
			} else if (kw == "continue") {
				auto st  = std::make_shared<Stmt>();
				st->kind = Stmt::Kind::Continue;
				out.push_back(std::move(st));
			} else if (kw == "do") {
				/* jinja2.ext.do: evaluate expression for side effects (e.g., list.append). */
				ExprParser ep(toks, max_depth_, depth, err_);
				ep.advance();
				ExprPtr e = ep.parse_expr();
				if (!e || !ep.at_eof()) {
					set_err(err_, "invalid {% do %} expression");
					return -EINVAL;
				}
				auto st  = std::make_shared<Stmt>();
				st->kind = Stmt::Kind::Set;
				st->targets.push_back("_");
				st->expr = std::move(e);
				out.push_back(std::move(st));
			} else if (kw == "filter") {
				set_err(err_, "unsupported Jinja2 statement '{% filter %}'");
				return -EINVAL;
			} else {
				set_err(err_, "unexpected Jinja2 statement '{% " + kw + " %}'");
				return -EINVAL;
			}
		}
		if (!stop_kws.empty()) {
			set_err(err_, "unterminated Jinja2 block (expected '" + std::string(stop_kws.back()) + "')");
			return -EINVAL;
		}
		return 0;
	}

private:
	const std::vector<TplChunk> &chunks_;
	size_t                       pos_ = 0u;
	uint32_t                     max_depth_;
	std::string                 *err_;

	int parse_if(const std::vector<Tok> &first_toks, std::vector<StmtPtr> &out, uint32_t depth)
	{
		auto st  = std::make_shared<Stmt>();
		st->kind = Stmt::Kind::If;

		auto parse_cond = [&](const std::vector<Tok> &t) -> ExprPtr {
			ExprParser ep(t, max_depth_, depth, err_);
			ep.advance(); /* if / elif */
			ExprPtr c = ep.parse_expr();
			if (!c || !ep.at_eof()) {
				if (c)
					set_err(err_, "trailing tokens in if/elif condition");
				return nullptr;
			}
			return c;
		};

		ExprPtr cond = parse_cond(first_toks);
		if (!cond)
			return -EINVAL;

		std::vector<Tok> cur_toks;
		std::string      kw;
		bool             in_else = false;

		for (;;) {
			IfBranch br;
			br.cond = in_else ? nullptr : cond;
			const std::vector<std::string_view> stops =
				in_else ? std::vector<std::string_view>{"endif"}
					: std::vector<std::string_view>{"elif", "else", "endif"};
			int rc = parse_block(br.body, stops, kw, cur_toks, depth);
			if (rc != 0)
				return rc;
			st->branches.push_back(std::move(br));
			if (kw == "endif")
				break;
			if (kw == "elif") {
				cond = parse_cond(cur_toks);
				if (!cond)
					return -EINVAL;
			} else if (kw == "else") {
				in_else = true;
			}
		}
		out.push_back(std::move(st));
		return 0;
	}

	int parse_for(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth)
	{
		auto st  = std::make_shared<Stmt>();
		st->kind = Stmt::Kind::For;

		ExprParser ep(toks, max_depth_, depth, err_);
		ep.advance(); /* 'for' */
		for (;;) {
			if (ep.peek().kind != Tok::Kind::Ident) {
				set_err(err_, "expected loop target identifier in {% for %}");
				return -EINVAL;
			}
			st->targets.push_back(ep.advance().text);
			if (!ep.match(Tok::Kind::Comma))
				break;
		}
		if (!ep.match_kw("in")) {
			set_err(err_, "expected 'in' in {% for %}");
			return -EINVAL;
		}
		st->expr = ep.parse_expr(false);
		if (!st->expr)
			return -EINVAL;
		if (ep.match_kw("if")) {
			st->filter = ep.parse_expr();
			if (!st->filter)
				return -EINVAL;
		}
		if (!ep.at_eof()) {
			set_err(err_, "unexpected trailing token in {% for %}");
			return -EINVAL;
		}

		std::string      kw;
		std::vector<Tok> stop_toks;
		int rc = parse_block(st->body, {"else", "endfor"}, kw, stop_toks, depth);
		if (rc != 0)
			return rc;
		if (kw == "else") {
			rc = parse_block(st->else_body, {"endfor"}, kw, stop_toks, depth);
			if (rc != 0)
				return rc;
		}
		out.push_back(std::move(st));
		return 0;
	}

	int parse_set(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth)
	{
		ExprParser ep(toks, max_depth_, depth, err_);
		ep.advance(); /* 'set' */
		if (ep.peek().kind != Tok::Kind::Ident) {
			set_err(err_, "expected identifier after 'set'");
			return -EINVAL;
		}
		std::string first = ep.advance().text;

		/* {% set ns.attr = expr %} */
		if (ep.match(Tok::Kind::Dot)) {
			if (ep.peek().kind != Tok::Kind::Ident) {
				set_err(err_, "expected attribute name in {% set ns.attr = ... %}");
				return -EINVAL;
			}
			std::string attr = ep.advance().text;
			if (!ep.match(Tok::Kind::Assign)) {
				set_err(err_, "expected '=' in {% set ns.attr = ... %}");
				return -EINVAL;
			}
			ExprPtr val = ep.parse_expr();
			if (!val || !ep.at_eof()) {
				set_err(err_, "invalid value expression in {% set ns.attr = ... %}");
				return -EINVAL;
			}
			auto st  = std::make_shared<Stmt>();
			st->kind = Stmt::Kind::SetAttr;
			st->targets.push_back(std::move(first));
			st->attr = std::move(attr);
			st->expr = std::move(val);
			out.push_back(std::move(st));
			return 0;
		}

		/* Block set: {% set name %}...{% endset %} */
		if (ep.at_eof()) {
			auto st  = std::make_shared<Stmt>();
			st->kind = Stmt::Kind::SetBlock;
			st->targets.push_back(std::move(first));
			std::string      kw;
			std::vector<Tok> stop_toks;
			int rc = parse_block(st->body, {"endset"}, kw, stop_toks, depth);
			if (rc != 0)
				return rc;
			out.push_back(std::move(st));
			return 0;
		}

		auto st  = std::make_shared<Stmt>();
		st->kind = Stmt::Kind::Set;
		st->targets.push_back(std::move(first));
		while (ep.match(Tok::Kind::Comma)) {
			if (ep.peek().kind != Tok::Kind::Ident) {
				set_err(err_, "expected identifier in tuple {% set %}");
				return -EINVAL;
			}
			st->targets.push_back(ep.advance().text);
		}
		if (!ep.match(Tok::Kind::Assign)) {
			set_err(err_, "expected '=' in {% set %}");
			return -EINVAL;
		}
		st->expr = ep.parse_expr();
		if (!st->expr || !ep.at_eof()) {
			if (st->expr)
				set_err(err_, "unexpected trailing tokens in {% set %}");
			return -EINVAL;
		}
		out.push_back(std::move(st));
		return 0;
	}

	int parse_macro(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth)
	{
		ExprParser ep(toks, max_depth_, depth, err_);
		ep.advance(); /* 'macro' */
		if (ep.peek().kind != Tok::Kind::Ident) {
			set_err(err_, "expected macro name");
			return -EINVAL;
		}
		auto st  = std::make_shared<Stmt>();
		st->kind = Stmt::Kind::Macro;
		st->text = ep.advance().text;
		if (!ep.match(Tok::Kind::LParen)) {
			set_err(err_, "expected '(' after macro name");
			return -EINVAL;
		}
		if (!ep.match(Tok::Kind::RParen)) {
			for (;;) {
				if (ep.peek().kind != Tok::Kind::Ident) {
					set_err(err_, "expected parameter name in macro");
					return -EINVAL;
				}
				MacroParam mp;
				mp.name = ep.advance().text;
				if (ep.match(Tok::Kind::Assign)) {
					mp.default_val = ep.parse_expr();
					if (!mp.default_val)
						return -EINVAL;
				}
				st->params.push_back(std::move(mp));
				if (ep.match(Tok::Kind::Comma)) {
					if (ep.match(Tok::Kind::RParen))
						break;
					continue;
				}
				if (!ep.match(Tok::Kind::RParen)) {
					set_err(err_, "expected ')' after macro parameters");
					return -EINVAL;
				}
				break;
			}
		}
		if (!ep.at_eof()) {
			set_err(err_, "unexpected trailing tokens in {% macro %}");
			return -EINVAL;
		}
		std::string      kw;
		std::vector<Tok> stop_toks;
		int rc = parse_block(st->body, {"endmacro"}, kw, stop_toks, depth);
		if (rc != 0)
			return rc;
		out.push_back(std::move(st));
		return 0;
	}

	int parse_call(const std::vector<Tok> &toks, std::vector<StmtPtr> &out, uint32_t depth)
	{
		ExprParser ep(toks, max_depth_, depth, err_);
		ep.advance(); /* 'call' */
		auto st  = std::make_shared<Stmt>();
		st->kind = Stmt::Kind::CallBlock;
		/* Optional caller arguments: {% call(a, b) target(...) %} */
		if (ep.match(Tok::Kind::LParen)) {
			if (!ep.match(Tok::Kind::RParen)) {
				for (;;) {
					if (ep.peek().kind != Tok::Kind::Ident) {
						set_err(err_, "expected param name in {% call(...) %}");
						return -EINVAL;
					}
					MacroParam mp;
					mp.name = ep.advance().text;
					st->params.push_back(std::move(mp));
					if (ep.match(Tok::Kind::Comma))
						continue;
					if (!ep.match(Tok::Kind::RParen)) {
						set_err(err_, "expected ')' in {% call(...) %}");
						return -EINVAL;
					}
					break;
				}
			}
		}
		st->expr = ep.parse_expr();
		if (!st->expr || !ep.at_eof()) {
			set_err(err_, "invalid target expression in {% call %}");
			return -EINVAL;
		}
		std::string      kw;
		std::vector<Tok> stop_toks;
		int rc = parse_block(st->body, {"endcall"}, kw, stop_toks, depth);
		if (rc != 0)
			return rc;
		out.push_back(std::move(st));
		return 0;
	}
};

/* ======================================================================== */
/* 5. Runtime Value Model & Evaluator                                       */
/* ======================================================================== */

struct OrderedDict;
struct MacroDef;
struct BoundMethod;
struct CyclerState;
struct JoinerState;

struct JinjaVal {
	enum class Kind {
		Undefined,
		None,
		Bool,
		Int,
		Float,
		String,
		List,
		Tuple,
		Dict,
		Namespace,
		Macro,
		BoundMethod,
		Builtin,
		Cycler,
		Joiner,
	};

	Kind kind = Kind::Undefined;
	bool bval = false;
	int64_t ival = 0;
	double  fval = 0.0;
	JinjaStr str;
	std::shared_ptr<std::vector<JinjaVal>> list;
	std::shared_ptr<OrderedDict>           dict;
	std::shared_ptr<MacroDef>              macro;
	std::shared_ptr<BoundMethod>           method;
	std::string                            builtin_name;
	std::shared_ptr<CyclerState>           cycler;
	std::shared_ptr<JoinerState>           joiner;

	static JinjaVal make_undefined() { return JinjaVal{}; }
	static JinjaVal make_none()      { JinjaVal v; v.kind = Kind::None; return v; }
	static JinjaVal make_bool(bool b){ JinjaVal v; v.kind = Kind::Bool; v.bval = b; return v; }
	static JinjaVal make_int(int64_t i){ JinjaVal v; v.kind = Kind::Int; v.ival = i; return v; }
	static JinjaVal make_float(double d){ JinjaVal v; v.kind = Kind::Float; v.fval = d; return v; }
	static JinjaVal make_string(JinjaStr s){ JinjaVal v; v.kind = Kind::String; v.str = std::move(s); return v; }
	static JinjaVal make_string(std::string s, bool trusted)
	{
		return make_string(JinjaStr(std::move(s), trusted));
	}
	static JinjaVal make_list(std::vector<JinjaVal> items = {})
	{
		JinjaVal v;
		v.kind = Kind::List;
		v.list = std::make_shared<std::vector<JinjaVal>>(std::move(items));
		return v;
	}
	static JinjaVal make_tuple(std::vector<JinjaVal> items = {})
	{
		JinjaVal v;
		v.kind = Kind::Tuple;
		v.list = std::make_shared<std::vector<JinjaVal>>(std::move(items));
		return v;
	}
	static JinjaVal make_dict(std::shared_ptr<OrderedDict> d = nullptr);
	static JinjaVal make_namespace(std::shared_ptr<OrderedDict> d = nullptr);
	static JinjaVal make_builtin(std::string name)
	{
		JinjaVal v;
		v.kind         = Kind::Builtin;
		v.builtin_name = std::move(name);
		return v;
	}

	bool is_truthy() const;
	bool is_number() const { return kind == Kind::Int || kind == Kind::Float; }

	double as_double() const
	{
		if (kind == Kind::Float) return fval;
		if (kind == Kind::Int)   return static_cast<double>(ival);
		if (kind == Kind::Bool)  return bval ? 1.0 : 0.0;
		return 0.0;
	}
};

struct OrderedDict {
	std::vector<std::pair<std::string, JinjaVal>> entries;

	JinjaVal *find(std::string_view k)
	{
		for (auto &kv : entries) {
			if (kv.first == k)
				return &kv.second;
		}
		return nullptr;
	}
	const JinjaVal *find(std::string_view k) const
	{
		for (const auto &kv : entries) {
			if (kv.first == k)
				return &kv.second;
		}
		return nullptr;
	}
	void set(std::string k, JinjaVal v)
	{
		if (JinjaVal *ex = find(k)) {
			*ex = std::move(v);
			return;
		}
		entries.emplace_back(std::move(k), std::move(v));
	}
	bool erase(std::string_view k)
	{
		for (auto it = entries.begin(); it != entries.end(); ++it) {
			if (it->first == k) {
				entries.erase(it);
				return true;
			}
		}
		return false;
	}
};

struct MacroDef {
	std::string              name;
	std::vector<MacroParam>  params;
	std::vector<StmtPtr>     body;
	bool                     is_caller = false;
};

struct BoundMethod {
	std::shared_ptr<JinjaVal> receiver;
	std::string               name;
};

struct CyclerState {
	std::vector<JinjaVal> items;
	size_t                idx = 0u;
};

struct JoinerState {
	JinjaStr sep;
	bool     used = false;
};

JinjaVal JinjaVal::make_dict(std::shared_ptr<OrderedDict> d)
{
	JinjaVal v;
	v.kind = Kind::Dict;
	v.dict = d ? std::move(d) : std::make_shared<OrderedDict>();
	return v;
}

JinjaVal JinjaVal::make_namespace(std::shared_ptr<OrderedDict> d)
{
	JinjaVal v;
	v.kind = Kind::Namespace;
	v.dict = d ? std::move(d) : std::make_shared<OrderedDict>();
	return v;
}

bool JinjaVal::is_truthy() const
{
	switch (kind) {
	case Kind::Undefined:
	case Kind::None:   return false;
	case Kind::Bool:   return bval;
	case Kind::Int:    return ival != 0;
	case Kind::Float:  return fval != 0.0;
	case Kind::String: return !str.empty();
	case Kind::List:
	case Kind::Tuple:  return list && !list->empty();
	case Kind::Dict:   return dict && !dict->entries.empty();
	default:           return true;
	}
}

JinjaVal from_json_untrusted(const JsonValue &j)
{
	switch (j.type()) {
	case JsonValue::Type::Null:   return JinjaVal::make_none();
	case JsonValue::Type::Bool:   return JinjaVal::make_bool(j.as_bool());
	case JsonValue::Type::Int:    return JinjaVal::make_int(j.as_int());
	case JsonValue::Type::Number: return JinjaVal::make_float(j.as_double());
	case JsonValue::Type::String: return JinjaVal::make_string(j.as_string(), false);
	case JsonValue::Type::Array: {
		std::vector<JinjaVal> items;
		items.reserve(j.as_array().size());
		for (const JsonValue &e : j.as_array())
			items.push_back(from_json_untrusted(e));
		return JinjaVal::make_list(std::move(items));
	}
	case JsonValue::Type::Object: {
		auto d = std::make_shared<OrderedDict>();
		for (const std::string *k : j.ordered_keys()) {
			const JsonValue *v = j.find(*k);
			if (v)
				d->set(*k, from_json_untrusted(*v));
		}
		return JinjaVal::make_dict(std::move(d));
	}
	}
	return JinjaVal::make_none();
}

JsonValue to_json_val(const JinjaVal &v, bool &any_untrusted, uint32_t depth = 0u)
{
	if (depth > 64u)
		return JsonValue(nullptr);
	switch (v.kind) {
	case JinjaVal::Kind::Undefined:
	case JinjaVal::Kind::None:
		return JsonValue(nullptr);
	case JinjaVal::Kind::Bool:
		return JsonValue(v.bval);
	case JinjaVal::Kind::Int:
		return JsonValue(v.ival);
	case JinjaVal::Kind::Float:
		return JsonValue(v.fval);
	case JinjaVal::Kind::String:
		if (v.str.any_untrusted())
			any_untrusted = true;
		return JsonValue(v.str.flat());
	case JinjaVal::Kind::List:
	case JinjaVal::Kind::Tuple: {
		JsonValue a = JsonValue::make_array();
		if (v.list) {
			for (const JinjaVal &e : *v.list)
				a.push_back(to_json_val(e, any_untrusted, depth + 1u));
		}
		return a;
	}
	case JinjaVal::Kind::Dict:
	case JinjaVal::Kind::Namespace: {
		JsonValue o = JsonValue::make_object();
		if (v.dict) {
			for (const auto &kv : v.dict->entries)
				o[kv.first] = to_json_val(kv.second, any_untrusted, depth + 1u);
		}
		return o;
	}
	default:
		return JsonValue(nullptr);
	}
}

/* Format a value as Python/Jinja str() while preserving provenance. */
JinjaStr val_to_str(const JinjaVal &v, bool repr_strings = false, uint32_t depth = 0u)
{
	if (depth > 32u)
		return JinjaStr("...", false);
	switch (v.kind) {
	case JinjaVal::Kind::Undefined: return JinjaStr();
	case JinjaVal::Kind::None:      return JinjaStr("None", false);
	case JinjaVal::Kind::Bool:      return JinjaStr(v.bval ? "True" : "False", false);
	case JinjaVal::Kind::Int:       return JinjaStr(std::to_string(v.ival), false);
	case JinjaVal::Kind::Float: {
		JsonDumpsOptions o;
		return JinjaStr(json_dumps_python(JsonValue(v.fval), o), false);
	}
	case JinjaVal::Kind::String:
		if (!repr_strings)
			return v.str;
		{
			JinjaStr out("'", !v.str.any_untrusted());
			out.append(v.str);
			out.append("'", !v.str.any_untrusted());
			return out;
		}
	case JinjaVal::Kind::List:
	case JinjaVal::Kind::Tuple: {
		JinjaStr out;
		out.append(v.kind == JinjaVal::Kind::List ? "[" : "(", false);
		if (v.list) {
			for (size_t i = 0u; i < v.list->size(); i++) {
				if (i > 0u)
					out.append(", ", false);
				out.append(val_to_str((*v.list)[i], true, depth + 1u));
			}
			if (v.kind == JinjaVal::Kind::Tuple && v.list->size() == 1u)
				out.append(",", false);
		}
		out.append(v.kind == JinjaVal::Kind::List ? "]" : ")", false);
		return out;
	}
	case JinjaVal::Kind::Dict: {
		JinjaStr out;
		out.append("{", false);
		if (v.dict) {
			for (size_t i = 0u; i < v.dict->entries.size(); i++) {
				if (i > 0u)
					out.append(", ", false);
				out.append("'", false);
				out.append(v.dict->entries[i].first, false);
				out.append("': ", false);
				out.append(val_to_str(v.dict->entries[i].second, true, depth + 1u));
			}
		}
		out.append("}", false);
		return out;
	}
	default:
		return JinjaStr();
	}
}

bool val_equals(const JinjaVal &a, const JinjaVal &b, uint32_t depth = 0u)
{
	if (depth > 32u)
		return false;
	if (a.kind == JinjaVal::Kind::Undefined && b.kind == JinjaVal::Kind::Undefined)
		return true;
	if (a.kind == JinjaVal::Kind::None && b.kind == JinjaVal::Kind::None)
		return true;
	if (a.kind == JinjaVal::Kind::Bool && b.kind == JinjaVal::Kind::Bool)
		return a.bval == b.bval;
	if ((a.kind == JinjaVal::Kind::Int || a.kind == JinjaVal::Kind::Bool) &&
	    (b.kind == JinjaVal::Kind::Int || b.kind == JinjaVal::Kind::Bool)) {
		const int64_t av = (a.kind == JinjaVal::Kind::Bool) ? (a.bval ? 1 : 0) : a.ival;
		const int64_t bv = (b.kind == JinjaVal::Kind::Bool) ? (b.bval ? 1 : 0) : b.ival;
		return av == bv;
	}
	if ((a.is_number() || a.kind == JinjaVal::Kind::Bool) &&
	    (b.is_number() || b.kind == JinjaVal::Kind::Bool))
		return a.as_double() == b.as_double();
	if (a.kind == JinjaVal::Kind::String && b.kind == JinjaVal::Kind::String)
		return a.str.flat() == b.str.flat();
	if ((a.kind == JinjaVal::Kind::List || a.kind == JinjaVal::Kind::Tuple) &&
	    (b.kind == JinjaVal::Kind::List || b.kind == JinjaVal::Kind::Tuple)) {
		if (!a.list || !b.list || a.list->size() != b.list->size())
			return false;
		for (size_t i = 0u; i < a.list->size(); i++) {
			if (!val_equals((*a.list)[i], (*b.list)[i], depth + 1u))
				return false;
		}
		return true;
	}
	if (a.kind == JinjaVal::Kind::Dict && b.kind == JinjaVal::Kind::Dict) {
		if (!a.dict || !b.dict || a.dict->entries.size() != b.dict->entries.size())
			return false;
		for (const auto &kv : a.dict->entries) {
			const JinjaVal *other = b.dict->find(kv.first);
			if (!other || !val_equals(kv.second, *other, depth + 1u))
				return false;
		}
		return true;
	}
	return false;
}

int val_compare(const JinjaVal &a, const JinjaVal &b, bool &comparable)
{
	comparable = true;
	if ((a.is_number() || a.kind == JinjaVal::Kind::Bool) &&
	    (b.is_number() || b.kind == JinjaVal::Kind::Bool)) {
		const double da = a.as_double();
		const double db = b.as_double();
		return (da < db) ? -1 : ((da > db) ? 1 : 0);
	}
	if (a.kind == JinjaVal::Kind::String && b.kind == JinjaVal::Kind::String) {
		const std::string fa = a.str.flat();
		const std::string fb = b.str.flat();
		return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
	}
	comparable = false;
	return 0;
}

/* ======================================================================== */
/* 6. Evaluator                                                             */
/* ======================================================================== */

enum class FlowCtrl { None, Break, Continue, Error };

class Evaluator {
public:
	Evaluator(const JinjaLimits &limits, std::string *err, bool *raised_exc)
	    : limits_(limits), err_(err), raised_exc_(raised_exc)
	{
		scopes_.emplace_back();
		register_builtins();
	}

	void register_builtins()
	{
		auto &g = scopes_.front();
		g["range"]           = JinjaVal::make_builtin("range");
		g["dict"]            = JinjaVal::make_builtin("dict");
		g["namespace"]       = JinjaVal::make_builtin("namespace");
		g["strftime_now"]    = JinjaVal::make_builtin("strftime_now");
		g["raise_exception"] = JinjaVal::make_builtin("raise_exception");
		g["cycler"]          = JinjaVal::make_builtin("cycler");
		g["joiner"]          = JinjaVal::make_builtin("joiner");
		g["len"]             = JinjaVal::make_builtin("len");
	}

	void set_global(const std::string &name, JinjaVal v) { scopes_.front()[name] = std::move(v); }
	int run(const std::vector<StmtPtr> &stmts, std::vector<ChatSegment> &out)
	{
		JinjaStr buf;
		FlowCtrl fc = exec_stmts(stmts, buf);
		if (fc == FlowCtrl::Error)
			return rc_ != 0 ? rc_ : -EINVAL;
		out = std::move(buf.segs);
		return 0;
	}

private:
	JinjaLimits                                            limits_;
	std::string                                           *err_;
	bool                                                  *raised_exc_;
	int                                                    rc_          = 0;
	uint64_t                                               steps_       = 0u;
	uint32_t                                               call_depth_  = 0u;
	size_t                                                 total_bytes_ = 0u;
	std::vector<std::unordered_map<std::string, JinjaVal>> scopes_;

	FlowCtrl fail(int code, const std::string &msg)
	{
		if (rc_ == 0) {
			rc_ = code;
			set_err(err_, msg);
		}
		return FlowCtrl::Error;
	}

	bool tick()
	{
		if (++steps_ > limits_.max_eval_steps) {
			fail(-E2BIG, "Jinja2 evaluation exceeded max_eval_steps");
			return false;
		}
		return true;
	}

	bool append_out(JinjaStr &dst, const JinjaStr &src)
	{
		const size_t n = src.byte_size();
		if (total_bytes_ + n > limits_.max_output_bytes || dst.byte_size() + n > limits_.max_output_bytes) {
			fail(-E2BIG, "Jinja2 rendered output exceeded max_output_bytes");
			return false;
		}
		total_bytes_ += n;
		dst.append(src);
		return true;
	}

	bool append_out(JinjaStr &dst, std::string_view text, bool trusted)
	{
		if (total_bytes_ + text.size() > limits_.max_output_bytes ||
		    dst.byte_size() + text.size() > limits_.max_output_bytes) {
			fail(-E2BIG, "Jinja2 rendered output exceeded max_output_bytes");
			return false;
		}
		total_bytes_ += text.size();
		dst.append(text, trusted);
		return true;
	}

	JinjaVal lookup_var(const std::string &name) const
	{
		for (size_t i = scopes_.size(); i-- > 0u;) {
			auto it = scopes_[i].find(name);
			if (it != scopes_[i].end())
				return it->second;
		}
		return JinjaVal::make_undefined();
	}

	void bind_var(const std::string &name, JinjaVal v) { scopes_.back()[name] = std::move(v); }

	bool bind_targets(const std::vector<std::string> &targets, const JinjaVal &val)
	{
		if (targets.size() == 1u) {
			bind_var(targets[0], val);
			return true;
		}
		std::vector<JinjaVal> seq;
		if (!to_sequence(val, seq)) {
			fail(-EINVAL, "cannot unpack non-iterable into tuple targets");
			return false;
		}
		if (seq.size() != targets.size()) {
			fail(-EINVAL, "tuple unpack length mismatch");
			return false;
		}
		for (size_t i = 0u; i < targets.size(); i++)
			bind_var(targets[i], seq[i]);
		return true;
	}

	bool to_sequence(const JinjaVal &v, std::vector<JinjaVal> &out) const
	{
		out.clear();
		if (v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple) {
			if (v.list)
				out = *v.list;
			return true;
		}
		if (v.kind == JinjaVal::Kind::Dict) {
			if (v.dict) {
				out.reserve(v.dict->entries.size());
				for (const auto &kv : v.dict->entries)
					out.push_back(JinjaVal::make_string(kv.first, false));
			}
			return true;
		}
		if (v.kind == JinjaVal::Kind::String) {
			const std::string f = v.str.flat();
			const auto offs = utf8_codepoint_offsets(f);
			out.reserve(offs.size() > 0u ? offs.size() - 1u : 0u);
			for (size_t i = 0u; i + 1u < offs.size(); i++)
				out.push_back(JinjaVal::make_string(v.str.slice_bytes(offs[i], offs[i + 1u] - offs[i])));
			return true;
		}
		if (v.kind == JinjaVal::Kind::Undefined || v.kind == JinjaVal::Kind::None)
			return true; /* Jinja2 treats iterating undefined/none as empty */
		return false;
	}

	FlowCtrl exec_stmts(const std::vector<StmtPtr> &stmts, JinjaStr &out)
	{
		for (const StmtPtr &st : stmts) {
			if (!tick())
				return FlowCtrl::Error;
			switch (st->kind) {
			case Stmt::Kind::Text:
				if (!append_out(out, st->text, true))
					return FlowCtrl::Error;
				break;
			case Stmt::Kind::Output: {
				JinjaVal v;
				if (!eval_expr(st->expr, v))
					return FlowCtrl::Error;
				if (v.kind != JinjaVal::Kind::Undefined && v.kind != JinjaVal::Kind::None) {
					if (!append_out(out, val_to_str(v)))
						return FlowCtrl::Error;
				}
				break;
			}
			case Stmt::Kind::If: {
				for (const IfBranch &br : st->branches) {
					bool take = true;
					if (br.cond) {
						JinjaVal cv;
						if (!eval_expr(br.cond, cv))
							return FlowCtrl::Error;
						take = cv.is_truthy();
					}
					if (take) {
						FlowCtrl fc = exec_stmts(br.body, out);
						if (fc != FlowCtrl::None)
							return fc;
						break;
					}
				}
				break;
			}
			case Stmt::Kind::For: {
				JinjaVal seq_val;
				if (!eval_expr(st->expr, seq_val))
					return FlowCtrl::Error;
				std::vector<JinjaVal> raw_seq;
				if (!to_sequence(seq_val, raw_seq))
					return fail(-EINVAL, "for-loop target is not iterable");

				/* Apply optional `if` filter before computing loop metadata. */
				std::vector<JinjaVal> seq;
				if (st->filter) {
					for (const JinjaVal &elem : raw_seq) {
						if (!tick())
							return FlowCtrl::Error;
						scopes_.emplace_back();
						if (!bind_targets(st->targets, elem)) {
							scopes_.pop_back();
							return FlowCtrl::Error;
						}
						JinjaVal fv;
						bool ok = eval_expr(st->filter, fv);
						scopes_.pop_back();
						if (!ok)
							return FlowCtrl::Error;
						if (fv.is_truthy())
							seq.push_back(elem);
					}
				} else {
					seq = std::move(raw_seq);
				}

				if (seq.empty()) {
					if (!st->else_body.empty()) {
						FlowCtrl fc = exec_stmts(st->else_body, out);
						if (fc != FlowCtrl::None)
							return fc;
					}
					break;
				}

				const size_t n = seq.size();
				for (size_t idx = 0u; idx < n; idx++) {
					if (!tick())
						return FlowCtrl::Error;
					scopes_.emplace_back();
					if (!bind_targets(st->targets, seq[idx])) {
						scopes_.pop_back();
						return FlowCtrl::Error;
					}
					auto loop_d = std::make_shared<OrderedDict>();
					loop_d->set("index", JinjaVal::make_int(static_cast<int64_t>(idx + 1u)));
					loop_d->set("index0", JinjaVal::make_int(static_cast<int64_t>(idx)));
					loop_d->set("revindex", JinjaVal::make_int(static_cast<int64_t>(n - idx)));
					loop_d->set("revindex0", JinjaVal::make_int(static_cast<int64_t>(n - idx - 1u)));
					loop_d->set("first", JinjaVal::make_bool(idx == 0u));
					loop_d->set("last", JinjaVal::make_bool(idx + 1u == n));
					loop_d->set("length", JinjaVal::make_int(static_cast<int64_t>(n)));
					loop_d->set("previtem", idx > 0u ? seq[idx - 1u] : JinjaVal::make_undefined());
					loop_d->set("nextitem", idx + 1u < n ? seq[idx + 1u] : JinjaVal::make_undefined());
					bind_var("loop", JinjaVal::make_dict(std::move(loop_d)));

					FlowCtrl fc = exec_stmts(st->body, out);
					scopes_.pop_back();
					if (fc == FlowCtrl::Error)
						return FlowCtrl::Error;
					if (fc == FlowCtrl::Break)
						break;
					if (fc == FlowCtrl::Continue)
						continue;
				}
				break;
			}
			case Stmt::Kind::Set: {
				JinjaVal val;
				if (!eval_expr(st->expr, val))
					return FlowCtrl::Error;
				if (!bind_targets(st->targets, val))
					return FlowCtrl::Error;
				break;
			}
			case Stmt::Kind::SetAttr: {
				JinjaVal target = lookup_var(st->targets[0]);
				if ((target.kind != JinjaVal::Kind::Namespace && target.kind != JinjaVal::Kind::Dict) ||
				    !target.dict)
					return fail(-EINVAL, "cannot set attribute on non-namespace '" + st->targets[0] + "'");
				JinjaVal val;
				if (!eval_expr(st->expr, val))
					return FlowCtrl::Error;
				target.dict->set(st->attr, std::move(val));
				break;
			}
			case Stmt::Kind::SetBlock: {
				JinjaStr block_out;
				FlowCtrl fc = exec_stmts(st->body, block_out);
				if (fc == FlowCtrl::Error)
					return FlowCtrl::Error;
				bind_var(st->targets[0], JinjaVal::make_string(std::move(block_out)));
				break;
			}
			case Stmt::Kind::Macro: {
				auto md    = std::make_shared<MacroDef>();
				md->name   = st->text;
				md->params = st->params;
				md->body   = st->body;
				JinjaVal mv;
				mv.kind  = JinjaVal::Kind::Macro;
				mv.macro = std::move(md);
				bind_var(st->text, std::move(mv));
				break;
			}
			case Stmt::Kind::CallBlock: {
				auto caller_md       = std::make_shared<MacroDef>();
				caller_md->name      = "caller";
				caller_md->params    = st->params;
				caller_md->body      = st->body;
				caller_md->is_caller = true;
				JinjaVal caller_v;
				caller_v.kind  = JinjaVal::Kind::Macro;
				caller_v.macro = std::move(caller_md);

				scopes_.emplace_back();
				bind_var("caller", std::move(caller_v));
				JinjaVal res;
				bool ok = eval_expr(st->expr, res);
				scopes_.pop_back();
				if (!ok)
					return FlowCtrl::Error;
				if (res.kind != JinjaVal::Kind::Undefined && res.kind != JinjaVal::Kind::None) {
					if (!append_out(out, val_to_str(res)))
						return FlowCtrl::Error;
				}
				break;
			}
			case Stmt::Kind::Break:
				return FlowCtrl::Break;
			case Stmt::Kind::Continue:
				return FlowCtrl::Continue;
			}
		}
		return FlowCtrl::None;
	}

	bool eval_call_args(const CallArgs &ca,
			    std::vector<JinjaVal> &pos_out,
			    std::vector<std::pair<std::string, JinjaVal>> &kw_out)
	{
		pos_out.clear();
		kw_out.clear();
		pos_out.reserve(ca.pos.size());
		for (const ExprPtr &e : ca.pos) {
			JinjaVal v;
			if (!eval_expr(e, v))
				return false;
			pos_out.push_back(std::move(v));
		}
		kw_out.reserve(ca.kw.size());
		for (const KwArg &ka : ca.kw) {
			JinjaVal v;
			if (!eval_expr(ka.value, v))
				return false;
			kw_out.emplace_back(ka.name, std::move(v));
		}
		return true;
	}

	static const JinjaVal *find_kw(const std::vector<std::pair<std::string, JinjaVal>> &kw, std::string_view name)
	{
		for (const auto &kv : kw) {
			if (kv.first == name)
				return &kv.second;
		}
		return nullptr;
	}

	bool get_attr(const JinjaVal &obj, const std::string &attr, JinjaVal &out)
	{
		if (obj.kind == JinjaVal::Kind::Undefined || obj.kind == JinjaVal::Kind::None) {
			out = JinjaVal::make_undefined();
			return true;
		}
		if (obj.kind == JinjaVal::Kind::Namespace) {
			if (obj.dict) {
				if (const JinjaVal *v = obj.dict->find(attr)) {
					out = *v;
					return true;
				}
			}
			out = JinjaVal::make_undefined();
			return true;
		}
		if (obj.kind == JinjaVal::Kind::Dict) {
			/* Jinja2 resolves dict built-in methods before key lookup on dot access. */
			if (attr == "get" || attr == "items" || attr == "keys" || attr == "values" ||
			    attr == "pop" || attr == "update" || attr == "copy") {
				out        = JinjaVal{};
				out.kind   = JinjaVal::Kind::BoundMethod;
				out.method = std::make_shared<BoundMethod>(BoundMethod{std::make_shared<JinjaVal>(obj), attr});
				return true;
			}
			if (obj.dict) {
				if (const JinjaVal *v = obj.dict->find(attr)) {
					out = *v;
					return true;
				}
			}
			out = JinjaVal::make_undefined();
			return true;
		}
		if (obj.kind == JinjaVal::Kind::String) {
			if (attr == "strip" || attr == "lstrip" || attr == "rstrip" ||
			    attr == "split" || attr == "rsplit" || attr == "splitlines" ||
			    attr == "startswith" || attr == "endswith" || attr == "replace" ||
			    attr == "lower" || attr == "upper" || attr == "title" || attr == "capitalize" ||
			    attr == "find" || attr == "rfind" || attr == "count" || attr == "join" ||
			    attr == "format" || attr == "isdigit" || attr == "isalpha" || attr == "isalnum") {
				out        = JinjaVal{};
				out.kind   = JinjaVal::Kind::BoundMethod;
				out.method = std::make_shared<BoundMethod>(BoundMethod{std::make_shared<JinjaVal>(obj), attr});
				return true;
			}
			out = JinjaVal::make_undefined();
			return true;
		}
		if (obj.kind == JinjaVal::Kind::List || obj.kind == JinjaVal::Kind::Tuple) {
			if (attr == "append" || attr == "extend" || attr == "pop" || attr == "copy" ||
			    attr == "index" || attr == "count") {
				out        = JinjaVal{};
				out.kind   = JinjaVal::Kind::BoundMethod;
				out.method = std::make_shared<BoundMethod>(BoundMethod{std::make_shared<JinjaVal>(obj), attr});
				return true;
			}
			/* Support numeric tuple/list index via dot, e.g. x.0 */
			if (!attr.empty() && std::isdigit(static_cast<unsigned char>(attr[0]))) {
				const size_t idx = static_cast<size_t>(std::strtoull(attr.c_str(), nullptr, 10));
				if (obj.list && idx < obj.list->size()) {
					out = (*obj.list)[idx];
					return true;
				}
			}
			out = JinjaVal::make_undefined();
			return true;
		}
		if (obj.kind == JinjaVal::Kind::Cycler && obj.cycler) {
			if (attr == "next" || attr == "reset") {
				out        = JinjaVal{};
				out.kind   = JinjaVal::Kind::BoundMethod;
				out.method = std::make_shared<BoundMethod>(BoundMethod{std::make_shared<JinjaVal>(obj), attr});
				return true;
			}
			if (attr == "current") {
				out = obj.cycler->items.empty()
					      ? JinjaVal::make_undefined()
					      : obj.cycler->items[obj.cycler->idx % obj.cycler->items.size()];
				return true;
			}
		}
		out = JinjaVal::make_undefined();
		return true;
	}

	bool get_subscript(const JinjaVal &obj, const JinjaVal &idx, JinjaVal &out)
	{
		if (obj.kind == JinjaVal::Kind::Undefined || obj.kind == JinjaVal::Kind::None) {
			out = JinjaVal::make_undefined();
			return true;
		}
		if (obj.kind == JinjaVal::Kind::Dict || obj.kind == JinjaVal::Kind::Namespace) {
			const std::string k = (idx.kind == JinjaVal::Kind::String) ? idx.str.flat() : val_to_str(idx).flat();
			if (obj.dict) {
				if (const JinjaVal *v = obj.dict->find(k)) {
					out = *v;
					return true;
				}
			}
			out = JinjaVal::make_undefined();
			return true;
		}
		if (obj.kind == JinjaVal::Kind::List || obj.kind == JinjaVal::Kind::Tuple) {
			if (!obj.list || (idx.kind != JinjaVal::Kind::Int && idx.kind != JinjaVal::Kind::Bool)) {
				out = JinjaVal::make_undefined();
				return true;
			}
			int64_t i       = (idx.kind == JinjaVal::Kind::Bool) ? (idx.bval ? 1 : 0) : idx.ival;
			const int64_t n = static_cast<int64_t>(obj.list->size());
			if (i < 0)
				i += n;
			if (i < 0 || i >= n) {
				out = JinjaVal::make_undefined();
				return true;
			}
			out = (*obj.list)[static_cast<size_t>(i)];
			return true;
		}
		if (obj.kind == JinjaVal::Kind::String) {
			if (idx.kind != JinjaVal::Kind::Int && idx.kind != JinjaVal::Kind::Bool) {
				out = JinjaVal::make_undefined();
				return true;
			}
			const std::string f = obj.str.flat();
			const auto offs     = utf8_codepoint_offsets(f);
			const int64_t n     = static_cast<int64_t>(offs.size()) - 1;
			int64_t i           = (idx.kind == JinjaVal::Kind::Bool) ? (idx.bval ? 1 : 0) : idx.ival;
			if (i < 0)
				i += n;
			if (i < 0 || i >= n) {
				out = JinjaVal::make_undefined();
				return true;
			}
			out = JinjaVal::make_string(obj.str.slice_bytes(offs[static_cast<size_t>(i)],
									offs[static_cast<size_t>(i + 1)] -
										offs[static_cast<size_t>(i)]));
			return true;
		}
		out = JinjaVal::make_undefined();
		return true;
	}

	bool eval_slice(const ExprPtr &e, JinjaVal &out)
	{
		JinjaVal obj;
		if (!eval_expr(e->items[0], obj))
			return false;
		int64_t step = 1;
		if (e->has_slice_step) {
			JinjaVal sv;
			if (!eval_expr(e->third, sv))
				return false;
			if (sv.kind != JinjaVal::Kind::None && sv.kind != JinjaVal::Kind::Undefined)
				step = sv.ival;
		}
		if (step == 0) {
			fail(-EINVAL, "slice step cannot be zero");
			return false;
		}
		bool    has_start = false, has_stop = false;
		int64_t start_v = 0, stop_v = 0;
		if (e->has_slice_start) {
			JinjaVal sv;
			if (!eval_expr(e->lhs, sv))
				return false;
			if (sv.kind != JinjaVal::Kind::None && sv.kind != JinjaVal::Kind::Undefined) {
				has_start = true;
				start_v   = sv.ival;
			}
		}
		if (e->has_slice_stop) {
			JinjaVal sv;
			if (!eval_expr(e->rhs, sv))
				return false;
			if (sv.kind != JinjaVal::Kind::None && sv.kind != JinjaVal::Kind::Undefined) {
				has_stop = true;
				stop_v   = sv.ival;
			}
		}

		auto compute_bounds = [&](int64_t n, int64_t &a, int64_t &b) {
			if (step > 0) {
				a = has_start ? start_v : 0;
				b = has_stop ? stop_v : n;
				if (a < 0) a += n;
				if (b < 0) b += n;
				a = std::clamp<int64_t>(a, 0, n);
				b = std::clamp<int64_t>(b, 0, n);
			} else {
				a = has_start ? start_v : (n - 1);
				b = has_stop ? stop_v : -1;
				if (a < 0) a += n;
				if (has_stop && b < 0) b += n;
				a = std::clamp<int64_t>(a, -1, n - 1);
				b = std::clamp<int64_t>(b, -1, n - 1);
			}
		};

		if (obj.kind == JinjaVal::Kind::List || obj.kind == JinjaVal::Kind::Tuple) {
			std::vector<JinjaVal> res;
			if (obj.list) {
				const int64_t n = static_cast<int64_t>(obj.list->size());
				int64_t a = 0, b = 0;
				compute_bounds(n, a, b);
				if (step > 0 ? a < b : a > b) {
					int64_t i = a;
					for (;;) {
						if (!tick())
							return false;
						res.push_back((*obj.list)[static_cast<size_t>(i)]);
						if (!safe_advance_step(i, step, b))
							break;
					}
				}
			}
			out = (obj.kind == JinjaVal::Kind::Tuple) ? JinjaVal::make_tuple(std::move(res))
								  : JinjaVal::make_list(std::move(res));
			return true;
		}
		if (obj.kind == JinjaVal::Kind::String) {
			const std::string f = obj.str.flat();
			const auto offs     = utf8_codepoint_offsets(f);
			const int64_t n     = static_cast<int64_t>(offs.size()) - 1;
			int64_t a = 0, b = 0;
			compute_bounds(n, a, b);
			if (step == 1) {
				if (a >= b) {
					out = JinjaVal::make_string(JinjaStr());
				} else {
					const size_t ba = offs[static_cast<size_t>(a)];
					const size_t bb = offs[static_cast<size_t>(b)];
					out = JinjaVal::make_string(obj.str.slice_bytes(ba, bb - ba));
				}
				return true;
			}
			JinjaStr res;
			if (step > 0 ? a < b : a > b) {
				int64_t i = a;
				for (;;) {
					if (!tick())
						return false;
					const size_t ba = offs[static_cast<size_t>(i)];
					const size_t bb = offs[static_cast<size_t>(i + 1)];
					res.append(obj.str.slice_bytes(ba, bb - ba));
					if (res.byte_size() > limits_.max_output_bytes) {
						fail(-E2BIG, "string slice exceeded max_output_bytes");
						return false;
					}
					if (!safe_advance_step(i, step, b))
						break;
				}
			}
			out = JinjaVal::make_string(std::move(res));
			return true;
		}
		out = JinjaVal::make_undefined();
		return true;
	}

	bool eval_test(const JinjaVal &v,
		       const std::string &name,
		       const std::vector<JinjaVal> &args,
		       bool &res)
	{
		if (name == "defined")     { res = (v.kind != JinjaVal::Kind::Undefined); return true; }
		if (name == "undefined")   { res = (v.kind == JinjaVal::Kind::Undefined); return true; }
		if (name == "none")        { res = (v.kind == JinjaVal::Kind::None); return true; }
		if (name == "string")      { res = (v.kind == JinjaVal::Kind::String); return true; }
		if (name == "mapping")     { res = (v.kind == JinjaVal::Kind::Dict || v.kind == JinjaVal::Kind::Namespace); return true; }
		if (name == "sequence")    { res = (v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple || v.kind == JinjaVal::Kind::String); return true; }
		if (name == "iterable")    { res = (v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple || v.kind == JinjaVal::Kind::String || v.kind == JinjaVal::Kind::Dict); return true; }
		if (name == "number")      { res = v.is_number(); return true; }
		if (name == "integer")     { res = (v.kind == JinjaVal::Kind::Int); return true; }
		if (name == "float")       { res = (v.kind == JinjaVal::Kind::Float); return true; }
		if (name == "boolean")     { res = (v.kind == JinjaVal::Kind::Bool); return true; }
		if (name == "true")        { res = (v.kind == JinjaVal::Kind::Bool && v.bval); return true; }
		if (name == "false")       { res = (v.kind == JinjaVal::Kind::Bool && !v.bval); return true; }
		if (name == "odd")         { res = (v.kind == JinjaVal::Kind::Int && (v.ival & 1) != 0); return true; }
		if (name == "even")        { res = (v.kind == JinjaVal::Kind::Int && (v.ival & 1) == 0); return true; }
		if (name == "lower") {
			if (v.kind != JinjaVal::Kind::String) { res = false; return true; }
			const std::string f = v.str.flat();
			bool has_alpha = false;
			for (unsigned char c : f) {
				if (std::isupper(c)) { res = false; return true; }
				if (std::islower(c)) has_alpha = true;
			}
			res = has_alpha;
			return true;
		}
		if (name == "upper") {
			if (v.kind != JinjaVal::Kind::String) { res = false; return true; }
			const std::string f = v.str.flat();
			bool has_alpha = false;
			for (unsigned char c : f) {
				if (std::islower(c)) { res = false; return true; }
				if (std::isupper(c)) has_alpha = true;
			}
			res = has_alpha;
			return true;
		}
		if (name == "divisibleby") {
			if (args.empty() || v.kind != JinjaVal::Kind::Int || args[0].kind != JinjaVal::Kind::Int || args[0].ival == 0) {
				res = false;
				return true;
			}
			if (v.ival == std::numeric_limits<int64_t>::min() && args[0].ival == -1) {
				res = true;
				return true;
			}
			res = (v.ival % args[0].ival) == 0;
			return true;
		}
		if (name == "eq" || name == "equalto") {
			res = !args.empty() && val_equals(v, args[0]);
			return true;
		}
		if (name == "ne") {
			res = !args.empty() && !val_equals(v, args[0]);
			return true;
		}
		if (name == "lt" || name == "lessthan" || name == "le" || name == "gt" || name == "greaterthan" || name == "ge") {
			if (args.empty()) { res = false; return true; }
			bool cmp_ok = false;
			const int c = val_compare(v, args[0], cmp_ok);
			if (!cmp_ok) { res = false; return true; }
			if (name == "lt" || name == "lessthan")         res = (c < 0);
			else if (name == "le")                          res = (c <= 0);
			else if (name == "gt" || name == "greaterthan") res = (c > 0);
			else                                            res = (c >= 0);
			return true;
		}
		if (name == "in") {
			res = !args.empty() && eval_in(v, args[0]);
			return true;
		}
		if (name == "startswith" && v.kind == JinjaVal::Kind::String && !args.empty() && args[0].kind == JinjaVal::Kind::String) {
			const std::string f = v.str.flat();
			const std::string p = args[0].str.flat();
			res = f.size() >= p.size() && f.compare(0u, p.size(), p) == 0;
			return true;
		}
		if (name == "endswith" && v.kind == JinjaVal::Kind::String && !args.empty() && args[0].kind == JinjaVal::Kind::String) {
			const std::string f = v.str.flat();
			const std::string p = args[0].str.flat();
			res = f.size() >= p.size() && f.compare(f.size() - p.size(), p.size(), p) == 0;
			return true;
		}
		fail(-EINVAL, "unsupported Jinja2 test '" + name + "'");
		return false;
	}

	bool eval_in(const JinjaVal &needle, const JinjaVal &haystack) const
	{
		if (haystack.kind == JinjaVal::Kind::String && needle.kind == JinjaVal::Kind::String)
			return haystack.str.flat().find(needle.str.flat()) != std::string::npos;
		if ((haystack.kind == JinjaVal::Kind::List || haystack.kind == JinjaVal::Kind::Tuple) && haystack.list) {
			for (const JinjaVal &e : *haystack.list) {
				if (val_equals(needle, e))
					return true;
			}
			return false;
		}
		if ((haystack.kind == JinjaVal::Kind::Dict || haystack.kind == JinjaVal::Kind::Namespace) && haystack.dict) {
			const std::string k = (needle.kind == JinjaVal::Kind::String) ? needle.str.flat() : val_to_str(needle).flat();
			return haystack.dict->find(k) != nullptr;
		}
		return false;
	}

	bool call_macro(const std::shared_ptr<MacroDef> &md,
			const std::vector<JinjaVal> &pos,
			const std::vector<std::pair<std::string, JinjaVal>> &kw,
			JinjaVal &out)
	{
		if (call_depth_ >= limits_.max_call_depth) {
			fail(-E2BIG, "Jinja2 macro call depth exceeded max_call_depth");
			return false;
		}
		call_depth_++;
		scopes_.emplace_back();

		/* Bind positional, keyword, then default values. */
		for (size_t i = 0u; i < md->params.size(); i++) {
			const MacroParam &mp = md->params[i];
			if (i < pos.size()) {
				bind_var(mp.name, pos[i]);
			} else if (const JinjaVal *kv = find_kw(kw, mp.name)) {
				bind_var(mp.name, *kv);
			} else if (mp.default_val) {
				JinjaVal dv;
				if (!eval_expr(mp.default_val, dv)) {
					scopes_.pop_back();
					call_depth_--;
					return false;
				}
				bind_var(mp.name, std::move(dv));
			} else {
				bind_var(mp.name, JinjaVal::make_undefined());
			}
		}

		JinjaStr rendered;
		FlowCtrl fc = exec_stmts(md->body, rendered);
		scopes_.pop_back();
		call_depth_--;
		if (fc == FlowCtrl::Error)
			return false;
		out = JinjaVal::make_string(std::move(rendered));
		return true;
	}

	bool call_builtin(const std::string &name,
			  const std::vector<JinjaVal> &pos,
			  const std::vector<std::pair<std::string, JinjaVal>> &kw,
			  JinjaVal &out)
	{
		if (name == "range") {
			int64_t start = 0, stop = 0, step = 1;
			if (pos.size() == 1u) {
				stop = pos[0].ival;
			} else if (pos.size() == 2u) {
				start = pos[0].ival;
				stop  = pos[1].ival;
			} else if (pos.size() == 3u) {
				start = pos[0].ival;
				stop  = pos[1].ival;
				step  = pos[2].ival;
			} else {
				fail(-EINVAL, "range() expects 1..3 arguments");
				return false;
			}
			if (step == 0) {
				fail(-EINVAL, "range() step cannot be zero");
				return false;
			}
			std::vector<JinjaVal> res;
			if (step > 0 ? start < stop : start > stop) {
				int64_t i = start;
				for (;;) {
					if (!tick())
						return false;
					res.push_back(JinjaVal::make_int(i));
					if (!safe_advance_step(i, step, stop))
						break;
				}
			}
			out = JinjaVal::make_list(std::move(res));
			return true;
		}
		if (name == "namespace" || name == "dict") {
			auto d = std::make_shared<OrderedDict>();
			if (!pos.empty() && pos[0].kind == JinjaVal::Kind::Dict && pos[0].dict)
				*d = *pos[0].dict;
			for (const auto &kv : kw)
				d->set(kv.first, kv.second);
			out = (name == "namespace") ? JinjaVal::make_namespace(std::move(d))
						    : JinjaVal::make_dict(std::move(d));
			return true;
		}
		if (name == "strftime_now") {
			const std::string fmt = pos.empty() ? "%Y-%m-%d" : val_to_str(pos[0]).flat();
			const std::time_t now = std::time(nullptr);
			std::tm           tm_buf{};
			localtime_r(&now, &tm_buf);
			char buf[256];
			const size_t n = std::strftime(buf, sizeof(buf), fmt.c_str(), &tm_buf);
			out            = JinjaVal::make_string(std::string(buf, n), false);
			return true;
		}
		if (name == "raise_exception") {
			const std::string msg = pos.empty() ? "template raised exception" : val_to_str(pos[0]).flat();
			if (raised_exc_)
				*raised_exc_ = true;
			fail(-EINVAL, msg);
			return false;
		}
		if (name == "cycler") {
			auto cs   = std::make_shared<CyclerState>();
			cs->items = pos;
			out       = JinjaVal{};
			out.kind  = JinjaVal::Kind::Cycler;
			out.cycler = std::move(cs);
			return true;
		}
		if (name == "joiner") {
			auto js = std::make_shared<JoinerState>();
			js->sep = pos.empty() ? JinjaStr(", ", true) : val_to_str(pos[0]);
			out     = JinjaVal{};
			out.kind   = JinjaVal::Kind::Joiner;
			out.joiner = std::move(js);
			return true;
		}
		if (name == "len") {
			if (pos.empty()) {
				out = JinjaVal::make_int(0);
				return true;
			}
			return apply_filter(pos[0], "length", {}, {}, out);
		}
		fail(-EINVAL, "unknown Jinja2 global function '" + name + "'");
		return false;
	}

	bool call_method(const BoundMethod &bm,
			 const std::vector<JinjaVal> &pos,
			 const std::vector<std::pair<std::string, JinjaVal>> &kw,
			 JinjaVal &out)
	{
		const JinjaVal &recv = *bm.receiver;
		const std::string &m = bm.name;

		if (recv.kind == JinjaVal::Kind::String) {
			const JinjaStr &s = recv.str;
			if (m == "strip" || m == "lstrip" || m == "rstrip") {
				const std::string chars = (!pos.empty() && pos[0].kind == JinjaVal::Kind::String)
								  ? pos[0].str.flat()
								  : std::string();
				out = JinjaVal::make_string(s.strip_chars(chars, m != "rstrip", m != "lstrip"));
				return true;
			}
			if (m == "lower")      { out = JinjaVal::make_string(s.map_ascii_case(0)); return true; }
			if (m == "upper")      { out = JinjaVal::make_string(s.map_ascii_case(1)); return true; }
			if (m == "title")      { out = JinjaVal::make_string(s.map_ascii_case(2)); return true; }
			if (m == "capitalize") { out = JinjaVal::make_string(s.map_ascii_case(3)); return true; }
			if (m == "startswith" || m == "endswith") {
				const std::string f = s.flat();
				auto check_one = [&](const std::string &p) {
					if (f.size() < p.size())
						return false;
					return (m == "startswith") ? (f.compare(0u, p.size(), p) == 0)
								   : (f.compare(f.size() - p.size(), p.size(), p) == 0);
				};
				bool hit = false;
				if (!pos.empty()) {
					if (pos[0].kind == JinjaVal::Kind::String) {
						hit = check_one(pos[0].str.flat());
					} else if ((pos[0].kind == JinjaVal::Kind::Tuple || pos[0].kind == JinjaVal::Kind::List) && pos[0].list) {
						for (const JinjaVal &e : *pos[0].list) {
							if (e.kind == JinjaVal::Kind::String && check_one(e.str.flat())) {
								hit = true;
								break;
							}
						}
					}
				}
				out = JinjaVal::make_bool(hit);
				return true;
			}
			if (m == "replace") {
				if (pos.size() < 2u) {
					fail(-EINVAL, "str.replace() requires at least 2 arguments");
					return false;
				}
				const std::string old_s = val_to_str(pos[0]).flat();
				const JinjaStr    new_s = val_to_str(pos[1]);
				const int64_t     cnt   = (pos.size() >= 3u) ? pos[2].ival : -1;
				bool overflow           = false;
				JinjaStr res            = s.replace_sub(old_s, new_s, cnt, limits_.max_output_bytes, overflow);
				if (overflow) {
					fail(-E2BIG, "str.replace() exceeded max_output_bytes");
					return false;
				}
				out = JinjaVal::make_string(std::move(res));
				return true;
			}
			if (m == "split" || m == "rsplit") {
				const std::string f     = s.flat();
				const bool        has_sep = !pos.empty() && pos[0].kind == JinjaVal::Kind::String;
				const int64_t     maxsp   = (pos.size() >= 2u) ? pos[1].ival : -1;
				std::vector<JinjaVal> parts;
				if (!has_sep) {
					/* Split on runs of whitespace. */
					size_t i = 0u;
					if (m == "split") {
						int64_t splits = 0;
						while (i < f.size()) {
							while (i < f.size() && is_ws_char(f[i]))
								i++;
							if (i >= f.size())
								break;
							if (maxsp >= 0 && splits >= maxsp) {
								parts.push_back(JinjaVal::make_string(s.slice_bytes(i, f.size() - i)));
								break;
							}
							const size_t a = i;
							while (i < f.size() && !is_ws_char(f[i]))
								i++;
							parts.push_back(JinjaVal::make_string(s.slice_bytes(a, i - a)));
							splits++;
						}
					} else {
						/* rsplit whitespace */
						size_t end     = f.size();
						int64_t splits = 0;
						while (end > 0u) {
							while (end > 0u && is_ws_char(f[end - 1u]))
								end--;
							if (end == 0u)
								break;
							if (maxsp >= 0 && splits >= maxsp) {
								size_t a = 0u;
								while (a < end && is_ws_char(f[a]))
									a++;
								parts.push_back(JinjaVal::make_string(s.slice_bytes(a, end - a)));
								break;
							}
							size_t a = end;
							while (a > 0u && !is_ws_char(f[a - 1u]))
								a--;
							parts.push_back(JinjaVal::make_string(s.slice_bytes(a, end - a)));
							end = a;
							splits++;
						}
						std::reverse(parts.begin(), parts.end());
					}
				} else {
					const std::string sep = pos[0].str.flat();
					if (sep.empty()) {
						fail(-EINVAL, "str.split() separator cannot be empty");
						return false;
					}
					if (m == "split") {
						size_t  p      = 0u;
						int64_t splits = 0;
						for (;;) {
							if (maxsp >= 0 && splits >= maxsp) {
								parts.push_back(JinjaVal::make_string(s.slice_bytes(p, f.size() - p)));
								break;
							}
							const size_t hit = f.find(sep, p);
							if (hit == std::string::npos) {
								parts.push_back(JinjaVal::make_string(s.slice_bytes(p, f.size() - p)));
								break;
							}
							parts.push_back(JinjaVal::make_string(s.slice_bytes(p, hit - p)));
							p = hit + sep.size();
							splits++;
						}
					} else {
						size_t  end    = f.size();
						int64_t splits = 0;
						for (;;) {
							if (maxsp >= 0 && splits >= maxsp) {
								parts.push_back(JinjaVal::make_string(s.slice_bytes(0u, end)));
								break;
							}
							const size_t hit = (end >= sep.size()) ? f.rfind(sep, end - sep.size()) : std::string::npos;
							if (hit == std::string::npos) {
								parts.push_back(JinjaVal::make_string(s.slice_bytes(0u, end)));
								break;
							}
							parts.push_back(JinjaVal::make_string(s.slice_bytes(hit + sep.size(), end - (hit + sep.size()))));
							end = hit;
							splits++;
						}
						std::reverse(parts.begin(), parts.end());
					}
				}
				out = JinjaVal::make_list(std::move(parts));
				return true;
			}
			if (m == "splitlines") {
				const std::string f = s.flat();
				std::vector<JinjaVal> lines;
				size_t p = 0u;
				while (p < f.size()) {
					const size_t nl = f.find_first_of("\r\n", p);
					if (nl == std::string::npos) {
						lines.push_back(JinjaVal::make_string(s.slice_bytes(p, f.size() - p)));
						break;
					}
					lines.push_back(JinjaVal::make_string(s.slice_bytes(p, nl - p)));
					p = (f[nl] == '\r' && nl + 1u < f.size() && f[nl + 1u] == '\n') ? (nl + 2u) : (nl + 1u);
				}
				out = JinjaVal::make_list(std::move(lines));
				return true;
			}
			if (m == "find" || m == "rfind") {
				const std::string f   = s.flat();
				const std::string sub = pos.empty() ? std::string() : val_to_str(pos[0]).flat();
				const size_t hit      = (m == "find") ? f.find(sub) : f.rfind(sub);
				out                   = JinjaVal::make_int(hit == std::string::npos ? -1 : static_cast<int64_t>(hit));
				return true;
			}
			if (m == "count") {
				const std::string f   = s.flat();
				const std::string sub = pos.empty() ? std::string() : val_to_str(pos[0]).flat();
				int64_t cnt           = 0;
				if (sub.empty()) {
					cnt = static_cast<int64_t>(f.size()) + 1;
				} else {
					for (size_t p = 0u; (p = f.find(sub, p)) != std::string::npos; p += sub.size())
						cnt++;
				}
				out = JinjaVal::make_int(cnt);
				return true;
			}
			if (m == "join") {
				std::vector<JinjaVal> seq;
				if (!pos.empty() && !to_sequence(pos[0], seq)) {
					fail(-EINVAL, "str.join() expects an iterable");
					return false;
				}
				JinjaStr res;
				for (size_t i = 0u; i < seq.size(); i++) {
					if (i > 0u)
						res.append(s);
					res.append(val_to_str(seq[i]));
					if (res.byte_size() > limits_.max_output_bytes) {
						fail(-E2BIG, "str.join() exceeded max_output_bytes");
						return false;
					}
				}
				out = JinjaVal::make_string(std::move(res));
				return true;
			}
			if (m == "format") {
				const std::string f = s.flat();
				JinjaStr res;
				size_t p       = 0u;
				size_t auto_ix = 0u;
				while (p < f.size()) {
					const size_t lb = f.find('{', p);
					if (lb == std::string::npos) {
						res.append(s.slice_bytes(p, f.size() - p));
						if (res.byte_size() > limits_.max_output_bytes) {
							fail(-E2BIG, "str.format() exceeded max_output_bytes");
							return false;
						}
						break;
					}
					res.append(s.slice_bytes(p, lb - p));
					if (lb + 1u < f.size() && f[lb + 1u] == '{') {
						res.append(s.slice_bytes(lb, 1u));
						p = lb + 2u;
						if (res.byte_size() > limits_.max_output_bytes) {
							fail(-E2BIG, "str.format() exceeded max_output_bytes");
							return false;
						}
						continue;
					}
					const size_t rb = f.find('}', lb + 1u);
					if (rb == std::string::npos) {
						res.append(s.slice_bytes(lb, f.size() - lb));
						if (res.byte_size() > limits_.max_output_bytes) {
							fail(-E2BIG, "str.format() exceeded max_output_bytes");
							return false;
						}
						break;
					}
					const std::string spec = f.substr(lb + 1u, rb - lb - 1u);
					if (spec.empty()) {
						if (auto_ix < pos.size())
							res.append(val_to_str(pos[auto_ix++]));
					} else if (std::isdigit(static_cast<unsigned char>(spec[0]))) {
						const size_t ix = static_cast<size_t>(std::strtoull(spec.c_str(), nullptr, 10));
						if (ix < pos.size())
							res.append(val_to_str(pos[ix]));
					} else if (const JinjaVal *kv = find_kw(kw, spec)) {
						res.append(val_to_str(*kv));
					}
					if (res.byte_size() > limits_.max_output_bytes) {
						fail(-E2BIG, "str.format() exceeded max_output_bytes");
						return false;
					}
					p = rb + 1u;
				}
				out = JinjaVal::make_string(std::move(res));
				return true;
			}
			if (m == "isdigit" || m == "isalpha" || m == "isalnum") {
				const std::string f = s.flat();
				bool ok = !f.empty();
				for (unsigned char ch : f) {
					if ((m == "isdigit" && !std::isdigit(ch)) ||
					    (m == "isalpha" && !std::isalpha(ch)) ||
					    (m == "isalnum" && !std::isalnum(ch))) {
						ok = false;
						break;
					}
				}
				out = JinjaVal::make_bool(ok);
				return true;
			}
		}

		if (recv.kind == JinjaVal::Kind::Dict && recv.dict) {
			if (m == "get") {
				if (pos.empty()) {
					out = JinjaVal::make_none();
					return true;
				}
				const std::string k = val_to_str(pos[0]).flat();
				if (const JinjaVal *v = recv.dict->find(k)) {
					out = *v;
					return true;
				}
				out = (pos.size() >= 2u) ? pos[1] : JinjaVal::make_none();
				return true;
			}
			if (m == "items") {
				std::vector<JinjaVal> res;
				res.reserve(recv.dict->entries.size());
				for (const auto &kv : recv.dict->entries)
					res.push_back(JinjaVal::make_tuple({JinjaVal::make_string(kv.first, false), kv.second}));
				out = JinjaVal::make_list(std::move(res));
				return true;
			}
			if (m == "keys") {
				std::vector<JinjaVal> res;
				res.reserve(recv.dict->entries.size());
				for (const auto &kv : recv.dict->entries)
					res.push_back(JinjaVal::make_string(kv.first, false));
				out = JinjaVal::make_list(std::move(res));
				return true;
			}
			if (m == "values") {
				std::vector<JinjaVal> res;
				res.reserve(recv.dict->entries.size());
				for (const auto &kv : recv.dict->entries)
					res.push_back(kv.second);
				out = JinjaVal::make_list(std::move(res));
				return true;
			}
			if (m == "pop") {
				if (pos.empty()) {
					out = JinjaVal::make_none();
					return true;
				}
				const std::string k = val_to_str(pos[0]).flat();
				if (const JinjaVal *v = recv.dict->find(k)) {
					out = *v;
					recv.dict->erase(k);
					return true;
				}
				out = (pos.size() >= 2u) ? pos[1] : JinjaVal::make_none();
				return true;
			}
			if (m == "update") {
				if (!pos.empty() && pos[0].kind == JinjaVal::Kind::Dict && pos[0].dict) {
					for (const auto &kv : pos[0].dict->entries)
						recv.dict->set(kv.first, kv.second);
				}
				for (const auto &kv : kw)
					recv.dict->set(kv.first, kv.second);
				out = JinjaVal::make_none();
				return true;
			}
			if (m == "copy") {
				auto d = std::make_shared<OrderedDict>(*recv.dict);
				out    = JinjaVal::make_dict(std::move(d));
				return true;
			}
		}

		if ((recv.kind == JinjaVal::Kind::List || recv.kind == JinjaVal::Kind::Tuple) && recv.list) {
			if (m == "append" && recv.kind == JinjaVal::Kind::List) {
				if (!pos.empty())
					recv.list->push_back(pos[0]);
				out = JinjaVal::make_none();
				return true;
			}
			if (m == "extend" && recv.kind == JinjaVal::Kind::List) {
				if (!pos.empty()) {
					std::vector<JinjaVal> seq;
					if (to_sequence(pos[0], seq)) {
						if (seq.size() > limits_.max_eval_steps ||
						    recv.list->size() > limits_.max_eval_steps - seq.size()) {
							fail(-E2BIG, "list.extend() exceeded item limit");
							return false;
						}
						for (const JinjaVal &item : seq) {
							if (!tick())
								return false;
							recv.list->push_back(item);
						}
					}
				}
				out = JinjaVal::make_none();
				return true;
			}
			if (m == "pop" && recv.kind == JinjaVal::Kind::List) {
				if (recv.list->empty()) {
					fail(-EINVAL, "pop from empty list");
					return false;
				}
				int64_t ix = pos.empty() ? -1 : pos[0].ival;
				if (ix < 0)
					ix += static_cast<int64_t>(recv.list->size());
				if (ix < 0 || ix >= static_cast<int64_t>(recv.list->size())) {
					fail(-EINVAL, "list.pop index out of range");
					return false;
				}
				out = (*recv.list)[static_cast<size_t>(ix)];
				recv.list->erase(recv.list->begin() + ix);
				return true;
			}
			if (m == "copy") {
				out = JinjaVal::make_list(*recv.list);
				return true;
			}
			if (m == "count") {
				int64_t cnt = 0;
				if (!pos.empty()) {
					for (const JinjaVal &e : *recv.list) {
						if (val_equals(e, pos[0]))
							cnt++;
					}
				}
				out = JinjaVal::make_int(cnt);
				return true;
			}
			if (m == "index") {
				if (!pos.empty()) {
					for (size_t i = 0u; i < recv.list->size(); i++) {
						if (val_equals((*recv.list)[i], pos[0])) {
							out = JinjaVal::make_int(static_cast<int64_t>(i));
							return true;
						}
					}
				}
				fail(-EINVAL, "value not found in list.index()");
				return false;
			}
		}

		if (recv.kind == JinjaVal::Kind::Cycler && recv.cycler) {
			if (m == "next") {
				if (recv.cycler->items.empty()) {
					out = JinjaVal::make_undefined();
				} else {
					out = recv.cycler->items[recv.cycler->idx % recv.cycler->items.size()];
					recv.cycler->idx++;
				}
				return true;
			}
			if (m == "reset") {
				recv.cycler->idx = 0u;
				out              = JinjaVal::make_none();
				return true;
			}
		}

		fail(-EINVAL, "unsupported method '." + m + "()'");
		return false;
	}

	bool apply_filter(const JinjaVal &v,
			  const std::string &name,
			  const std::vector<JinjaVal> &pos,
			  const std::vector<std::pair<std::string, JinjaVal>> &kw,
			  JinjaVal &out)
	{
		if (name == "tojson") {
			JsonDumpsOptions opts;
			auto set_indent = [&](int64_t iv) -> bool {
				if (iv > 1024) {
					fail(-E2BIG, "tojson indent width exceeded limit");
					return false;
				}
				opts.indent = (iv < 0) ? -1 : static_cast<int>(iv);
				return true;
			};
			if (!pos.empty() && pos[0].kind == JinjaVal::Kind::Int && !set_indent(pos[0].ival))
				return false;
			if (const JinjaVal *iv = find_kw(kw, "indent")) {
				if (iv->kind == JinjaVal::Kind::Int && !set_indent(iv->ival))
					return false;
			}
			if (const JinjaVal *sk = find_kw(kw, "sort_keys"))
				opts.sort_keys = sk->is_truthy();
			if (const JinjaVal *ea = find_kw(kw, "ensure_ascii"))
				opts.ensure_ascii = ea->is_truthy();
			if (const JinjaVal *sp = find_kw(kw, "separators");
			    sp && (sp->kind == JinjaVal::Kind::Tuple || sp->kind == JinjaVal::Kind::List) &&
			    sp->list && sp->list->size() >= 2u) {
				if (val_to_str((*sp->list)[0]).flat() == "," &&
				    val_to_str((*sp->list)[1]).flat() == ":")
					opts.compact = true;
			}
			opts.max_bytes = limits_.max_output_bytes;
			bool any_untrusted = false;
			const JsonValue jv = to_json_val(v, any_untrusted);
			/* Always mark tojson output untrusted (special = false) to guarantee
			 * serialized data can never inject special/control token IDs. */
			(void)any_untrusted;
			std::string dumped;
			if (json_dumps_python(jv, opts, dumped) != 0) {
				fail(-E2BIG, "tojson output exceeded max_output_bytes");
				return false;
			}
			out = JinjaVal::make_string(std::move(dumped), false);
			return true;
		}
		if (name == "trim") {
			const std::string chars = (!pos.empty() && pos[0].kind == JinjaVal::Kind::String)
							  ? pos[0].str.flat()
							  : std::string();
			out = JinjaVal::make_string(val_to_str(v).strip_chars(chars, true, true));
			return true;
		}
		if (name == "lower")      { out = JinjaVal::make_string(val_to_str(v).map_ascii_case(0)); return true; }
		if (name == "upper")      { out = JinjaVal::make_string(val_to_str(v).map_ascii_case(1)); return true; }
		if (name == "title")      { out = JinjaVal::make_string(val_to_str(v).map_ascii_case(2)); return true; }
		if (name == "capitalize") { out = JinjaVal::make_string(val_to_str(v).map_ascii_case(3)); return true; }
		if (name == "length" || name == "count") {
			int64_t n = 0;
			if (v.kind == JinjaVal::Kind::String) {
				const auto offs = utf8_codepoint_offsets(v.str.flat());
				n = static_cast<int64_t>(offs.size() > 0u ? offs.size() - 1u : 0u);
			} else if ((v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple) && v.list) {
				n = static_cast<int64_t>(v.list->size());
			} else if ((v.kind == JinjaVal::Kind::Dict || v.kind == JinjaVal::Kind::Namespace) && v.dict) {
				n = static_cast<int64_t>(v.dict->entries.size());
			}
			out = JinjaVal::make_int(n);
			return true;
		}
		if (name == "default" || name == "d") {
			JinjaVal def = pos.empty() ? JinjaVal::make_string("", true) : pos[0];
			bool use_bool = (pos.size() >= 2u) ? pos[1].is_truthy() : false;
			if (const JinjaVal *bv = find_kw(kw, "boolean"))
				use_bool = bv->is_truthy();
			if (use_bool)
				out = v.is_truthy() ? v : def;
			else
				out = (v.kind != JinjaVal::Kind::Undefined) ? v : def;
			return true;
		}
		if (name == "join") {
			JinjaStr sep;
			if (!pos.empty())
				sep = val_to_str(pos[0]);
			else if (const JinjaVal *sv = find_kw(kw, "d"))
				sep = val_to_str(*sv);
			std::string attr;
			if (pos.size() >= 2u && pos[1].kind == JinjaVal::Kind::String)
				attr = pos[1].str.flat();
			else if (const JinjaVal *av = find_kw(kw, "attribute"); av && av->kind == JinjaVal::Kind::String)
				attr = av->str.flat();

			std::vector<JinjaVal> seq;
			if (!to_sequence(v, seq)) {
				out = JinjaVal::make_string("", true);
				return true;
			}
			JinjaStr res;
			for (size_t i = 0u; i < seq.size(); i++) {
				if (i > 0u)
					res.append(sep);
				JinjaVal elem = seq[i];
				if (!attr.empty())
					get_attr(seq[i], attr, elem);
				res.append(val_to_str(elem));
				if (res.byte_size() > limits_.max_output_bytes) {
					fail(-E2BIG, "join filter exceeded max_output_bytes");
					return false;
				}
			}
			out = JinjaVal::make_string(std::move(res));
			return true;
		}
		if (name == "replace") {
			if (pos.size() < 2u) {
				fail(-EINVAL, "replace filter requires 2 arguments");
				return false;
			}
			const int64_t cnt = (pos.size() >= 3u) ? pos[2].ival
							       : (find_kw(kw, "count") ? find_kw(kw, "count")->ival : -1);
			bool overflow     = false;
			JinjaStr res      = val_to_str(v).replace_sub(val_to_str(pos[0]).flat(), val_to_str(pos[1]),
								      cnt, limits_.max_output_bytes, overflow);
			if (overflow) {
				fail(-E2BIG, "replace filter exceeded max_output_bytes");
				return false;
			}
			out = JinjaVal::make_string(std::move(res));
			return true;
		}
		if (name == "selectattr" || name == "rejectattr" || name == "select" || name == "reject") {
			const bool is_attr   = (name == "selectattr" || name == "rejectattr");
			const bool is_reject = (name == "rejectattr" || name == "reject");
			std::vector<JinjaVal> seq;
			if (!to_sequence(v, seq)) {
				out = JinjaVal::make_list();
				return true;
			}
			std::string attr_name;
			std::string test_name;
			std::vector<JinjaVal> test_args;
			size_t arg_i = 0u;
			if (is_attr) {
				if (pos.empty()) {
					fail(-EINVAL, name + " requires attribute name");
					return false;
				}
				attr_name = val_to_str(pos[arg_i++]).flat();
			}
			if (arg_i < pos.size())
				test_name = val_to_str(pos[arg_i++]).flat();
			while (arg_i < pos.size())
				test_args.push_back(pos[arg_i++]);

			std::vector<JinjaVal> res;
			for (const JinjaVal &elem : seq) {
				JinjaVal target = elem;
				if (is_attr) {
					/* Support dotted attribute paths like "function.name". */
					size_t p = 0u;
					while (p <= attr_name.size()) {
						const size_t dot = attr_name.find('.', p);
						const std::string part = (dot == std::string::npos)
										 ? attr_name.substr(p)
										 : attr_name.substr(p, dot - p);
						JinjaVal next;
						get_attr(target, part, next);
						target = std::move(next);
						if (dot == std::string::npos)
							break;
						p = dot + 1u;
					}
				}
				bool matched = false;
				if (test_name.empty()) {
					matched = target.is_truthy();
				} else if (!eval_test(target, test_name, test_args, matched)) {
					return false;
				}
				if (is_reject)
					matched = !matched;
				if (matched)
					res.push_back(elem);
			}
			out = JinjaVal::make_list(std::move(res));
			return true;
		}
		if (name == "map") {
			std::vector<JinjaVal> seq;
			if (!to_sequence(v, seq)) {
				out = JinjaVal::make_list();
				return true;
			}
			std::vector<JinjaVal> res;
			res.reserve(seq.size());
			if (const JinjaVal *av = find_kw(kw, "attribute"); av && av->kind == JinjaVal::Kind::String) {
				const std::string attr = av->str.flat();
				const JinjaVal   *def  = find_kw(kw, "default");
				for (const JinjaVal &elem : seq) {
					JinjaVal next;
					get_attr(elem, attr, next);
					if (next.kind == JinjaVal::Kind::Undefined && def)
						next = *def;
					res.push_back(std::move(next));
				}
			} else if (!pos.empty() && pos[0].kind == JinjaVal::Kind::String) {
				const std::string fname = pos[0].str.flat();
				std::vector<JinjaVal> fpos(pos.begin() + 1, pos.end());
				for (const JinjaVal &elem : seq) {
					JinjaVal mapped;
					if (!apply_filter(elem, fname, fpos, kw, mapped))
						return false;
					res.push_back(std::move(mapped));
				}
			}
			out = JinjaVal::make_list(std::move(res));
			return true;
		}
		if (name == "list") {
			std::vector<JinjaVal> seq;
			to_sequence(v, seq);
			out = JinjaVal::make_list(std::move(seq));
			return true;
		}
		if (name == "string") {
			out = JinjaVal::make_string(val_to_str(v));
			return true;
		}
		if (name == "int") {
			int64_t def = pos.empty() ? 0 : pos[0].ival;
			if (v.kind == JinjaVal::Kind::Int)        out = v;
			else if (v.kind == JinjaVal::Kind::Bool)  out = JinjaVal::make_int(v.bval ? 1 : 0);
			else if (v.kind == JinjaVal::Kind::Float) out = JinjaVal::make_int(static_cast<int64_t>(v.fval));
			else if (v.kind == JinjaVal::Kind::String) {
				const std::string f = v.str.flat();
				char *ep = nullptr;
				errno    = 0;
				long long iv = std::strtoll(f.c_str(), &ep, 10);
				out = (errno == 0 && ep != f.c_str() && *ep == '\0')
					      ? JinjaVal::make_int(static_cast<int64_t>(iv))
					      : JinjaVal::make_int(def);
			} else {
				out = JinjaVal::make_int(def);
			}
			return true;
		}
		if (name == "float") {
			double def = pos.empty() ? 0.0 : pos[0].as_double();
			if (v.is_number() || v.kind == JinjaVal::Kind::Bool) {
				out = JinjaVal::make_float(v.as_double());
			} else if (v.kind == JinjaVal::Kind::String) {
				const std::string f = v.str.flat();
				char *ep = nullptr;
				double dv = std::strtod(f.c_str(), &ep);
				out = (ep != f.c_str() && *ep == '\0') ? JinjaVal::make_float(dv) : JinjaVal::make_float(def);
			} else {
				out = JinjaVal::make_float(def);
			}
			return true;
		}
		if (name == "bool") {
			out = JinjaVal::make_bool(v.is_truthy());
			return true;
		}
		if (name == "first" || name == "last") {
			std::vector<JinjaVal> seq;
			if (!to_sequence(v, seq) || seq.empty()) {
				out = JinjaVal::make_undefined();
				return true;
			}
			out = (name == "first") ? seq.front() : seq.back();
			return true;
		}
		if (name == "reverse") {
			if (v.kind == JinjaVal::Kind::String) {
				const std::string f = v.str.flat();
				const auto offs     = utf8_codepoint_offsets(f);
				JinjaStr res;
				for (size_t i = offs.size(); i-- > 1u;)
					res.append(v.str.slice_bytes(offs[i - 1u], offs[i] - offs[i - 1u]));
				out = JinjaVal::make_string(std::move(res));
				return true;
			}
			std::vector<JinjaVal> seq;
			to_sequence(v, seq);
			std::reverse(seq.begin(), seq.end());
			out = JinjaVal::make_list(std::move(seq));
			return true;
		}
		if (name == "sort") {
			bool reverse = (!pos.empty() && pos[0].is_truthy());
			if (const JinjaVal *rv = find_kw(kw, "reverse"))
				reverse = rv->is_truthy();
			std::string attr;
			if (const JinjaVal *av = find_kw(kw, "attribute"); av && av->kind == JinjaVal::Kind::String)
				attr = av->str.flat();
			std::vector<JinjaVal> seq;
			to_sequence(v, seq);
			std::stable_sort(seq.begin(), seq.end(), [&](const JinjaVal &a, const JinjaVal &b) {
				JinjaVal ka = a, kb = b;
				if (!attr.empty()) {
					get_attr(a, attr, ka);
					get_attr(b, attr, kb);
				}
				bool ok = false;
				int c   = val_compare(ka, kb, ok);
				if (!ok) {
					const std::string sa = val_to_str(ka).flat();
					const std::string sb = val_to_str(kb).flat();
					c = (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
				}
				return reverse ? (c > 0) : (c < 0);
			});
			out = JinjaVal::make_list(std::move(seq));
			return true;
		}
		if (name == "unique") {
			std::vector<JinjaVal> seq;
			to_sequence(v, seq);
			std::vector<JinjaVal> res;
			for (const JinjaVal &e : seq) {
				bool dup = false;
				for (const JinjaVal &r : res) {
					if (val_equals(e, r)) {
						dup = true;
						break;
					}
				}
				if (!dup)
					res.push_back(e);
			}
			out = JinjaVal::make_list(std::move(res));
			return true;
		}
		if (name == "abs") {
			if (v.kind == JinjaVal::Kind::Int) {
				if (v.ival == std::numeric_limits<int64_t>::min())
					out = JinjaVal::make_float(-static_cast<double>(v.ival));
				else
					out = JinjaVal::make_int(v.ival < 0 ? -v.ival : v.ival);
			} else if (v.kind == JinjaVal::Kind::Float) {
				out = JinjaVal::make_float(std::fabs(v.fval));
			} else {
				out = v;
			}
			return true;
		}
		if (name == "items") {
			std::vector<JinjaVal> res;
			if ((v.kind == JinjaVal::Kind::Dict || v.kind == JinjaVal::Kind::Namespace) && v.dict) {
				res.reserve(v.dict->entries.size());
				for (const auto &kv : v.dict->entries)
					res.push_back(JinjaVal::make_tuple({JinjaVal::make_string(kv.first, false), kv.second}));
			}
			out = JinjaVal::make_list(std::move(res));
			return true;
		}
		if (name == "indent") {
			JinjaStr prefix("    ", true);
			if (!pos.empty()) {
				if (pos[0].kind == JinjaVal::Kind::Int) {
					const int64_t w = std::max<int64_t>(0, pos[0].ival);
					if (static_cast<uint64_t>(w) > limits_.max_output_bytes) {
						fail(-E2BIG, "indent width exceeded max_output_bytes");
						return false;
					}
					prefix = JinjaStr(std::string(static_cast<size_t>(w), ' '), true);
				} else if (pos[0].kind == JinjaVal::Kind::String) {
					prefix = pos[0].str;
				}
			}
			bool first = (pos.size() >= 2u) ? pos[1].is_truthy() : false;
			bool blank = (pos.size() >= 3u) ? pos[2].is_truthy() : false;
			if (const JinjaVal *fv = find_kw(kw, "first")) first = fv->is_truthy();
			if (const JinjaVal *bv = find_kw(kw, "blank")) blank = bv->is_truthy();
			const JinjaStr s    = val_to_str(v);
			const std::string f = s.flat();
			JinjaStr res;
			size_t p    = 0u;
			size_t lnum = 0u;
			while (p < f.size()) {
				if (!tick())
					return false;
				const size_t nl   = f.find('\n', p);
				const size_t end  = (nl == std::string::npos) ? f.size() : (nl + 1u);
				const bool is_emp = (nl == p) || (end == p);
				if ((lnum > 0u || first) && (!is_emp || blank)) {
					if (prefix.byte_size() > limits_.max_output_bytes ||
					    res.byte_size() > limits_.max_output_bytes - prefix.byte_size()) {
						fail(-E2BIG, "indent filter exceeded max_output_bytes");
						return false;
					}
					res.append(prefix);
				}
				const size_t seg_len = end - p;
				if (seg_len > limits_.max_output_bytes ||
				    res.byte_size() > limits_.max_output_bytes - seg_len) {
					fail(-E2BIG, "indent filter exceeded max_output_bytes");
					return false;
				}
				res.append(s.slice_bytes(p, seg_len));
				p = end;
				lnum++;
			}
			out = JinjaVal::make_string(std::move(res));
			return true;
		}
		if (name == "safe") {
			/* HTML autoescape no-op: NEVER upgrades untrusted provenance. */
			out = v;
			return true;
		}
		if (name == "escape" || name == "e") {
			const JinjaStr s = val_to_str(v);
			JinjaStr res;
			for (const ChatSegment &seg : s.segs) {
				std::string esc;
				esc.reserve(seg.text.size());
				for (char c : seg.text) {
					switch (c) {
					case '&':  esc += "&amp;"; break;
					case '<':  esc += "&lt;"; break;
					case '>':  esc += "&gt;"; break;
					case '"':  esc += "&#34;"; break;
					case '\'': esc += "&#39;"; break;
					default:   esc.push_back(c); break;
					}
					if (esc.size() > limits_.max_output_bytes ||
					    res.byte_size() > limits_.max_output_bytes - esc.size()) {
						fail(-E2BIG, "escape filter exceeded max_output_bytes");
						return false;
					}
				}
				res.append(esc, seg.special);
			}
			out = JinjaVal::make_string(std::move(res));
			return true;
		}
		if (name == "pprint") {
			out = JinjaVal::make_string(val_to_str(v, true));
			return true;
		}
		if (name == "min" || name == "max") {
			std::vector<JinjaVal> seq;
			if (!to_sequence(v, seq) || seq.empty()) {
				out = JinjaVal::make_undefined();
				return true;
			}
			JinjaVal best = seq[0];
			for (size_t i = 1u; i < seq.size(); i++) {
				bool ok = false;
				int c   = val_compare(seq[i], best, ok);
				if (ok && ((name == "min" && c < 0) || (name == "max" && c > 0)))
					best = seq[i];
			}
			out = std::move(best);
			return true;
		}
		if (name == "sum") {
			std::vector<JinjaVal> seq;
			to_sequence(v, seq);
			double acc    = 0.0;
			bool is_float = false;
			int64_t iacc  = 0;
			for (const JinjaVal &e : seq) {
				if (e.kind == JinjaVal::Kind::Float) {
					is_float = true;
					acc += e.fval;
				} else if (e.kind == JinjaVal::Kind::Int) {
					acc += static_cast<double>(e.ival);
					int64_t next = 0;
					if (!is_float && __builtin_add_overflow(iacc, e.ival, &next))
						is_float = true;
					else if (!is_float)
						iacc = next;
				}
			}
			out = is_float ? JinjaVal::make_float(acc) : JinjaVal::make_int(iacc);
			return true;
		}
		if (name == "batch" || name == "slice") {
			std::vector<JinjaVal> seq;
			to_sequence(v, seq);
			const int64_t n = pos.empty() ? 1 : std::max<int64_t>(1, pos[0].ival);
			std::vector<JinjaVal> groups;
			if (name == "batch") {
				const size_t step = (static_cast<uint64_t>(n) > limits_.max_eval_steps && pos.size() >= 2u)
							    ? 0u
							    : static_cast<size_t>(std::min<uint64_t>(
								      static_cast<uint64_t>(n),
								      static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
				if (step == 0u) {
					fail(-E2BIG, "batch filter exceeded item limit");
					return false;
				}
				size_t total_items = 0u;
				for (size_t i = 0u; i < seq.size();) {
					if (!tick())
						return false;
					const size_t take = std::min(seq.size() - i, step);
					std::vector<JinjaVal> g;
					g.reserve(pos.size() >= 2u ? step : take);
					for (size_t j = 0u; j < take; j++) {
						if (!tick())
							return false;
						g.push_back(seq[i + j]);
						if (++total_items > limits_.max_eval_steps) {
							fail(-E2BIG, "batch filter exceeded item limit");
							return false;
						}
					}
					if (pos.size() >= 2u) {
						while (g.size() < step) {
							if (!tick())
								return false;
							g.push_back(pos[1]);
							if (++total_items > limits_.max_eval_steps) {
								fail(-E2BIG, "batch filter exceeded item limit");
								return false;
							}
						}
					}
					groups.push_back(JinjaVal::make_list(std::move(g)));
					i += take;
				}
			} else {
				if (static_cast<uint64_t>(n) > limits_.max_eval_steps) {
					fail(-E2BIG, "slice filter exceeded group limit");
					return false;
				}
				const size_t slices = static_cast<size_t>(n);
				const size_t per    = seq.size() / slices;
				const size_t rem    = seq.size() % slices;
				size_t off          = 0u;
				for (size_t s = 0u; s < slices; s++) {
					if (!tick())
						return false;
					const size_t take = per + (s < rem ? 1u : 0u);
					std::vector<JinjaVal> g(seq.begin() + static_cast<ptrdiff_t>(off),
								seq.begin() + static_cast<ptrdiff_t>(off + take));
					off += take;
					groups.push_back(JinjaVal::make_list(std::move(g)));
				}
			}
			out = JinjaVal::make_list(std::move(groups));
			return true;
		}
		fail(-EINVAL, "unsupported Jinja2 filter '" + name + "'");
		return false;
	}

	bool eval_expr(const ExprPtr &e, JinjaVal &out)
	{
		if (!tick())
			return false;
		switch (e->kind) {
		case Expr::Kind::None:   out = JinjaVal::make_none(); return true;
		case Expr::Kind::Bool:   out = JinjaVal::make_bool(e->bval); return true;
		case Expr::Kind::Int:    out = JinjaVal::make_int(e->ival); return true;
		case Expr::Kind::Float:  out = JinjaVal::make_float(e->fval); return true;
		case Expr::Kind::String: out = JinjaVal::make_string(e->sval, true); return true;
		case Expr::Kind::Var:    out = lookup_var(e->sval); return true;
		case Expr::Kind::List:
		case Expr::Kind::Tuple: {
			std::vector<JinjaVal> items;
			items.reserve(e->items.size());
			for (const ExprPtr &it : e->items) {
				JinjaVal v;
				if (!eval_expr(it, v))
					return false;
				items.push_back(std::move(v));
			}
			out = (e->kind == Expr::Kind::Tuple) ? JinjaVal::make_tuple(std::move(items))
							     : JinjaVal::make_list(std::move(items));
			return true;
		}
		case Expr::Kind::Dict: {
			auto d = std::make_shared<OrderedDict>();
			for (const auto &kv : e->pairs) {
				JinjaVal k, v;
				if (!eval_expr(kv.first, k) || !eval_expr(kv.second, v))
					return false;
				d->set(val_to_str(k).flat(), std::move(v));
			}
			out = JinjaVal::make_dict(std::move(d));
			return true;
		}
		case Expr::Kind::Unary: {
			JinjaVal v;
			if (!eval_expr(e->lhs, v))
				return false;
			if (e->sval == "not") {
				out = JinjaVal::make_bool(!v.is_truthy());
			} else if (e->sval == "-") {
				if (v.kind == JinjaVal::Kind::Float)
					out = JinjaVal::make_float(-v.fval);
				else if (v.ival == std::numeric_limits<int64_t>::min())
					out = JinjaVal::make_float(-static_cast<double>(v.ival));
				else
					out = JinjaVal::make_int(-v.ival);
			} else {
				out = std::move(v);
			}
			return true;
		}
		case Expr::Kind::Binary: {
			/* Short-circuit boolean operators */
			if (e->sval == "and") {
				JinjaVal l;
				if (!eval_expr(e->lhs, l))
					return false;
				if (!l.is_truthy()) {
					out = std::move(l);
					return true;
				}
				return eval_expr(e->rhs, out);
			}
			if (e->sval == "or") {
				JinjaVal l;
				if (!eval_expr(e->lhs, l))
					return false;
				if (l.is_truthy()) {
					out = std::move(l);
					return true;
				}
				return eval_expr(e->rhs, out);
			}
			JinjaVal l, r;
			if (!eval_expr(e->lhs, l) || !eval_expr(e->rhs, r))
				return false;
			if (e->sval == "==") { out = JinjaVal::make_bool(val_equals(l, r)); return true; }
			if (e->sval == "!=") { out = JinjaVal::make_bool(!val_equals(l, r)); return true; }
			if (e->sval == "in") {
				bool hit = eval_in(l, r);
				out      = JinjaVal::make_bool(e->negated ? !hit : hit);
				return true;
			}
			if (e->sval == "<" || e->sval == "<=" || e->sval == ">" || e->sval == ">=") {
				bool ok = false;
				int c   = val_compare(l, r, ok);
				if (!ok) {
					out = JinjaVal::make_bool(false);
					return true;
				}
				if (e->sval == "<")       out = JinjaVal::make_bool(c < 0);
				else if (e->sval == "<=") out = JinjaVal::make_bool(c <= 0);
				else if (e->sval == ">")  out = JinjaVal::make_bool(c > 0);
				else                      out = JinjaVal::make_bool(c >= 0);
				return true;
			}
			if (e->sval == "~") {
				JinjaStr res = val_to_str(l);
				JinjaStr rhs = val_to_str(r);
				if (res.byte_size() + rhs.byte_size() > limits_.max_output_bytes) {
					fail(-E2BIG, "string concatenation exceeded max_output_bytes");
					return false;
				}
				res.append(rhs);
				out = JinjaVal::make_string(std::move(res));
				return true;
			}
			if (e->sval == "+") {
				if (l.kind == JinjaVal::Kind::String || r.kind == JinjaVal::Kind::String) {
					JinjaStr res = val_to_str(l);
					JinjaStr rhs = val_to_str(r);
					if (res.byte_size() + rhs.byte_size() > limits_.max_output_bytes) {
						fail(-E2BIG, "string concatenation exceeded max_output_bytes");
						return false;
					}
					res.append(rhs);
					out = JinjaVal::make_string(std::move(res));
					return true;
				}
				if (l.kind == JinjaVal::Kind::List && r.kind == JinjaVal::Kind::List) {
					const size_t lsz = l.list ? l.list->size() : 0u;
					const size_t rsz = r.list ? r.list->size() : 0u;
					if (lsz > limits_.max_eval_steps || rsz > limits_.max_eval_steps - lsz) {
						fail(-E2BIG, "list concatenation exceeded item limit");
						return false;
					}
					std::vector<JinjaVal> items;
					items.reserve(lsz + rsz);
					if (l.list) {
						for (const JinjaVal &it : *l.list) {
							if (!tick())
								return false;
							items.push_back(it);
						}
					}
					if (r.list) {
						for (const JinjaVal &it : *r.list) {
							if (!tick())
								return false;
							items.push_back(it);
						}
					}
					out = JinjaVal::make_list(std::move(items));
					return true;
				}
				if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
					int64_t sum = 0;
					if (__builtin_add_overflow(l.ival, r.ival, &sum))
						out = JinjaVal::make_float(static_cast<double>(l.ival) + static_cast<double>(r.ival));
					else
						out = JinjaVal::make_int(sum);
					return true;
				}
				out = JinjaVal::make_float(l.as_double() + r.as_double());
				return true;
			}
			if (e->sval == "-") {
				if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
					int64_t diff = 0;
					if (__builtin_sub_overflow(l.ival, r.ival, &diff))
						out = JinjaVal::make_float(static_cast<double>(l.ival) - static_cast<double>(r.ival));
					else
						out = JinjaVal::make_int(diff);
				} else {
					out = JinjaVal::make_float(l.as_double() - r.as_double());
				}
				return true;
			}
			if (e->sval == "*") {
				if (l.kind == JinjaVal::Kind::String && r.kind == JinjaVal::Kind::Int) {
					const int64_t cnt = std::max<int64_t>(0, r.ival);
					if (l.str.byte_size() > 0u &&
					    static_cast<uint64_t>(cnt) > limits_.max_output_bytes / l.str.byte_size()) {
						fail(-E2BIG, "string repetition exceeded max_output_bytes");
						return false;
					}
					JinjaStr res;
					for (int64_t i = 0; i < cnt; i++) {
						if (!tick())
							return false;
						res.append(l.str);
					}
					out = JinjaVal::make_string(std::move(res));
					return true;
				}
				if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
					int64_t prod = 0;
					if (__builtin_mul_overflow(l.ival, r.ival, &prod))
						out = JinjaVal::make_float(static_cast<double>(l.ival) * static_cast<double>(r.ival));
					else
						out = JinjaVal::make_int(prod);
				} else {
					out = JinjaVal::make_float(l.as_double() * r.as_double());
				}
				return true;
			}
			if (e->sval == "/") {
				const double rv = r.as_double();
				if (rv == 0.0) {
					fail(-EINVAL, "division by zero in Jinja expression");
					return false;
				}
				out = JinjaVal::make_float(l.as_double() / rv);
				return true;
			}
			if (e->sval == "//") {
				if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
					if (r.ival == 0) {
						fail(-EINVAL, "integer division by zero in Jinja expression");
						return false;
					}
					if (l.ival == std::numeric_limits<int64_t>::min() && r.ival == -1) {
						out = JinjaVal::make_float(-static_cast<double>(l.ival));
					} else {
						int64_t q   = l.ival / r.ival;
						int64_t rem = l.ival % r.ival;
						if (rem != 0 && ((rem < 0) != (r.ival < 0)))
							q--;
						out = JinjaVal::make_int(q);
					}
				} else {
					const double rv = r.as_double();
					if (rv == 0.0) {
						fail(-EINVAL, "division by zero in Jinja expression");
						return false;
					}
					out = JinjaVal::make_float(std::floor(l.as_double() / rv));
				}
				return true;
			}
			if (e->sval == "%") {
				if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
					if (r.ival == 0) {
						fail(-EINVAL, "modulo by zero in Jinja expression");
						return false;
					}
					if (l.ival == std::numeric_limits<int64_t>::min() && r.ival == -1) {
						out = JinjaVal::make_int(0);
					} else {
						int64_t rem = l.ival % r.ival;
						if (rem != 0 && ((rem < 0) != (r.ival < 0)))
							rem += r.ival;
						out = JinjaVal::make_int(rem);
					}
				} else {
					const double rv = r.as_double();
					if (rv == 0.0) {
						fail(-EINVAL, "modulo by zero in Jinja expression");
						return false;
					}
					out = JinjaVal::make_float(std::fmod(l.as_double(), rv));
				}
				return true;
			}
			if (e->sval == "**") {
				out = JinjaVal::make_float(std::pow(l.as_double(), r.as_double()));
				return true;
			}
			fail(-EINVAL, "unsupported binary operator '" + e->sval + "'");
			return false;
		}
		case Expr::Kind::Ternary: {
			JinjaVal cv;
			if (!eval_expr(e->lhs, cv))
				return false;
			return eval_expr(cv.is_truthy() ? e->rhs : e->third, out);
		}
		case Expr::Kind::Attr: {
			JinjaVal obj;
			if (!eval_expr(e->lhs, obj))
				return false;
			return get_attr(obj, e->sval, out);
		}
		case Expr::Kind::Subscript: {
			JinjaVal obj, idx;
			if (!eval_expr(e->lhs, obj) || !eval_expr(e->rhs, idx))
				return false;
			return get_subscript(obj, idx, out);
		}
		case Expr::Kind::Slice:
			return eval_slice(e, out);
		case Expr::Kind::Call: {
			JinjaVal callee;
			if (!eval_expr(e->lhs, callee))
				return false;
			std::vector<JinjaVal>                         pos;
			std::vector<std::pair<std::string, JinjaVal>> kw;
			if (!eval_call_args(e->args, pos, kw))
				return false;
			if (callee.kind == JinjaVal::Kind::Macro && callee.macro)
				return call_macro(callee.macro, pos, kw, out);
			if (callee.kind == JinjaVal::Kind::Builtin)
				return call_builtin(callee.builtin_name, pos, kw, out);
			if (callee.kind == JinjaVal::Kind::BoundMethod && callee.method)
				return call_method(*callee.method, pos, kw, out);
			if (callee.kind == JinjaVal::Kind::Joiner && callee.joiner) {
				if (!callee.joiner->used) {
					callee.joiner->used = true;
					out                 = JinjaVal::make_string("", true);
				} else {
					out = JinjaVal::make_string(callee.joiner->sep);
				}
				return true;
			}
			fail(-EINVAL, "attempted to call non-callable Jinja2 value");
			return false;
		}
		case Expr::Kind::Filter: {
			JinjaVal v;
			if (!eval_expr(e->lhs, v))
				return false;
			std::vector<JinjaVal>                         pos;
			std::vector<std::pair<std::string, JinjaVal>> kw;
			if (!eval_call_args(e->args, pos, kw))
				return false;
			return apply_filter(v, e->sval, pos, kw, out);
		}
		case Expr::Kind::Test: {
			JinjaVal v;
			if (!eval_expr(e->lhs, v))
				return false;
			std::vector<JinjaVal>                         pos;
			std::vector<std::pair<std::string, JinjaVal>> kw;
			if (!eval_call_args(e->args, pos, kw))
				return false;
			bool matched = false;
			if (!eval_test(v, e->sval, pos, matched))
				return false;
			out = JinjaVal::make_bool(e->negated ? !matched : matched);
			return true;
		}
		case Expr::Kind::ListComp: {
			JinjaVal seq_val;
			if (!eval_expr(e->rhs, seq_val))
				return false;
			std::vector<JinjaVal> seq;
			if (!to_sequence(seq_val, seq)) {
				fail(-EINVAL, "list comprehension target is not iterable");
				return false;
			}
			std::vector<JinjaVal> res;
			for (const JinjaVal &elem : seq) {
				if (!tick())
					return false;
				scopes_.emplace_back();
				if (!bind_targets(e->comp_vars, elem)) {
					scopes_.pop_back();
					return false;
				}
				bool keep = true;
				if (e->third) {
					JinjaVal fv;
					if (!eval_expr(e->third, fv)) {
						scopes_.pop_back();
						return false;
					}
					keep = fv.is_truthy();
				}
				if (keep) {
					JinjaVal item;
					if (!eval_expr(e->lhs, item)) {
						scopes_.pop_back();
						return false;
					}
					res.push_back(std::move(item));
				}
				scopes_.pop_back();
			}
			out = JinjaVal::make_list(std::move(res));
			return true;
		}
		}
		return false;
	}
};

} /* namespace */

/* ======================================================================== */
/* 7. Public JinjaTemplate Implementation                                   */
/* ======================================================================== */

struct JinjaTemplate::Program {
	std::vector<StmtPtr> stmts;
};

JinjaTemplate::JinjaTemplate()                                    = default;
JinjaTemplate::~JinjaTemplate()                                   = default;
JinjaTemplate::JinjaTemplate(const JinjaTemplate &)               = default;
JinjaTemplate &JinjaTemplate::operator=(const JinjaTemplate &)    = default;
JinjaTemplate::JinjaTemplate(JinjaTemplate &&) noexcept           = default;
JinjaTemplate &JinjaTemplate::operator=(JinjaTemplate &&) noexcept = default;

bool JinjaTemplate::valid() const { return prog_ != nullptr; }

int JinjaTemplate::compile(std::string_view source,
			   JinjaTemplate &out,
			   std::string *err,
			   const JinjaLimits &limits)
{
	out = JinjaTemplate();
	std::vector<TplChunk> chunks;
	int rc = lex_template(source, chunks, err);
	if (rc != 0)
		return rc;

	auto prog = std::make_shared<Program>();
	TemplateParser tp(chunks, limits.max_ast_depth, err);
	std::string      unused_kw;
	std::vector<Tok> unused_toks;
	rc = tp.parse_block(prog->stmts, {}, unused_kw, unused_toks, 0u);
	if (rc != 0)
		return rc;

	out.source_.assign(source.data(), source.size());
	out.prog_ = std::move(prog);
	return 0;
}

int JinjaTemplate::render(const JinjaContext &ctx,
			  std::vector<ChatSegment> &out,
			  std::string *err,
			  bool *out_raised_exception,
			  const JinjaLimits &limits) const
{
	out.clear();
	if (out_raised_exception)
		*out_raised_exception = false;
	if (!prog_) {
		set_err(err, "JinjaTemplate is not compiled");
		return -EINVAL;
	}

	Evaluator ev(limits, err, out_raised_exception);

	/* Extra kwargs first (untrusted), then re-register built-ins and core variables so client
	 * chat_template_kwargs can never clobber built-ins or trusted template globals. */
	if (ctx.extra_kwargs.is_object()) {
		for (const std::string *k : ctx.extra_kwargs.ordered_keys()) {
			const JsonValue *v = ctx.extra_kwargs.find(*k);
			if (v)
				ev.set_global(*k, from_json_untrusted(*v));
		}
	}
	ev.register_builtins();

	ev.set_global("messages", ctx.messages.is_array() ? from_json_untrusted(ctx.messages) : JinjaVal::make_list());
	if (ctx.tools.is_array() && !ctx.tools.as_array().empty())
		ev.set_global("tools", from_json_untrusted(ctx.tools));
	else
		ev.set_global("tools", JinjaVal::make_none());

	ev.set_global("add_generation_prompt", JinjaVal::make_bool(ctx.add_generation_prompt));
	/* Respect enable_thinking override if extra_kwargs explicitly supplied it, else use ctx.enable_thinking. */
	if (!ctx.extra_kwargs.is_object() || !ctx.extra_kwargs.find("enable_thinking"))
		ev.set_global("enable_thinking", JinjaVal::make_bool(ctx.enable_thinking));

	/* Tokenizer control tokens are trusted (special = true). */
	ev.set_global("bos_token", JinjaVal::make_string(ctx.bos_token, true));
	ev.set_global("eos_token", JinjaVal::make_string(ctx.eos_token, true));
	ev.set_global("unk_token", JinjaVal::make_string(ctx.unk_token, true));
	ev.set_global("pad_token", JinjaVal::make_string(ctx.pad_token, true));

	return ev.run(prog_->stmts, out);
}

} /* namespace cinder */
