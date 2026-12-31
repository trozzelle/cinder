/*
 * Cinder: text/grammar/regex_parser.cpp
 */
#include "text/grammar/internal/regex_internal.h"

#include <cerrno>
#include <cstdlib>

namespace cinder::grammar_internal
{

namespace
{

using grammar_utf8::CpSet;
using grammar_utf8::decode_utf8_cp;
using grammar_utf8::kSurrogateHi;
using grammar_utf8::kSurrogateLo;
using grammar_utf8::kUnicodeMax;
using grammar_utf8::negate_cp_set;
using grammar_utf8::normalize_cp_set;

CpSet cp_digit()
{
	return {{'0', '9'}};
}
CpSet cp_word()
{
	return {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}};
}
CpSet cp_space()
{
	return {{0x09u, 0x0Du}, {0x20u, 0x20u}};
}
CpSet cp_dot()
{
	return negate_cp_set({{0x0Au, 0x0Au}});
}

int hex_val(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	return -1;
}

} /* namespace */

int RegexParser::parse(uint32_t &root)
{
	if (pat_.size() > kMaxRegexPatternBytes)
		return fail(-E2BIG, "regex pattern exceeds length limit of " +
		                            std::to_string(kMaxRegexPatternBytes) + " bytes");
	int rc = parse_alt(root, 0u);
	if (rc != 0)
		return rc;
	if (ast_overflow_)
		return fail(-E2BIG,
		            "regex AST exceeds node limit of " + std::to_string(kMaxRegexAstNodes));
	if (pos_ != pat_.size())
		return fail(-EINVAL, "unexpected ')' in regex pattern");
	return 0;
}

int RegexParser::fail(int rc, const std::string &msg)
{
	if (err_.empty())
		err_ = msg;
	return rc;
}

uint32_t RegexParser::add(RxNode n)
{
	if (nodes_.size() >= kMaxRegexAstNodes) {
		ast_overflow_ = true;
		return 0u;
	}
	nodes_.push_back(std::move(n));
	return static_cast<uint32_t>(nodes_.size() - 1u);
}

int RegexParser::parse_hex_digits(size_t count, uint32_t &out)
{
	if (pos_ + count > pat_.size())
		return fail(-EINVAL, "incomplete hex escape in regex pattern");
	uint32_t v = 0u;
	for (size_t i = 0; i < count; i++) {
		const int d = hex_val(pat_[pos_ + i]);
		if (d < 0)
			return fail(-EINVAL, "invalid hex digit in regex escape");
		v = (v << 4) | static_cast<uint32_t>(d);
	}
	pos_ += count;
	out = v;
	return 0;
}

/* Parse \... after the backslash. Sets is_set=true for shorthand classes, else cp. */
int RegexParser::parse_escape(bool in_class, bool &is_set, CpSet &set_out, uint32_t &cp_out)
{
	is_set = false;
	if (pos_ >= pat_.size())
		return fail(-EINVAL, "trailing backslash in regex pattern");
	const char c = pat_[pos_++];
	switch (c) {
	case 'd':
		is_set = true;
		set_out = cp_digit();
		return 0;
	case 'D':
		is_set = true;
		set_out = negate_cp_set(cp_digit());
		return 0;
	case 'w':
		is_set = true;
		set_out = cp_word();
		return 0;
	case 'W':
		is_set = true;
		set_out = negate_cp_set(cp_word());
		return 0;
	case 's':
		is_set = true;
		set_out = cp_space();
		return 0;
	case 'S':
		is_set = true;
		set_out = negate_cp_set(cp_space());
		return 0;
	case 'n':
		cp_out = 0x0Au;
		return 0;
	case 'r':
		cp_out = 0x0Du;
		return 0;
	case 't':
		cp_out = 0x09u;
		return 0;
	case 'f':
		cp_out = 0x0Cu;
		return 0;
	case 'v':
		cp_out = 0x0Bu;
		return 0;
	case '0':
		if (pos_ < pat_.size() && pat_[pos_] >= '0' && pat_[pos_] <= '9')
			return fail(-ENOTSUP, "octal regex escapes are not supported");
		cp_out = 0x00u;
		return 0;
	case '1':
	case '2':
	case '3':
	case '4':
	case '5':
	case '6':
	case '7':
	case '8':
	case '9':
		if (!in_class)
			return fail(-ENOTSUP, "regex backreferences are not supported");
		return fail(-ENOTSUP, "octal regex escapes are not supported");
	case 'b':
		if (in_class) {
			cp_out = 0x08u;
			return 0;
		}
		return fail(-ENOTSUP, "regex word boundary \\b is not supported");
	case 'B':
		if (!in_class)
			return fail(-ENOTSUP, "regex word boundary \\B is not supported");
		return fail(-ENOTSUP, "unsupported regex escape '\\B'");
	case 'p':
	case 'P':
	case 'k':
	case 'c':
		return fail(-ENOTSUP, std::string("unsupported regex escape '\\") + c + "'");
	case 'x':
		return parse_hex_digits(2u, cp_out);
	case 'u': {
		if (pos_ < pat_.size() && pat_[pos_] == '{') {
			pos_++;
			uint32_t v = 0u;
			size_t digits = 0u;
			while (pos_ < pat_.size() && pat_[pos_] != '}') {
				const int d = hex_val(pat_[pos_++]);
				if (d < 0)
					return fail(-EINVAL,
					            "invalid \\u{...} escape in regex pattern");
				if (++digits > 16u)
					return fail(
						-EINVAL,
						"\\u{...} escape exceeds maximum hex digit count");
				if (v > (kUnicodeMax >> 4))
					return fail(-EINVAL, "\\u{...} code point out of range");
				v = (v << 4) | static_cast<uint32_t>(d);
				if (v > kUnicodeMax)
					return fail(-EINVAL, "\\u{...} code point out of range");
			}
			if (digits == 0u || pos_ >= pat_.size() || pat_[pos_] != '}' ||
			    (v >= kSurrogateLo && v <= kSurrogateHi))
				return fail(-EINVAL, "invalid \\u{...} escape in regex pattern");
			pos_++;
			cp_out = v;
			return 0;
		}
		uint32_t u1 = 0u;
		int rc = parse_hex_digits(4u, u1);
		if (rc != 0)
			return rc;
		if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
			if (pos_ + 2u <= pat_.size() && pat_[pos_] == '\\' &&
			    pat_[pos_ + 1u] == 'u') {
				pos_ += 2u;
				uint32_t u2 = 0u;
				rc = parse_hex_digits(4u, u2);
				if (rc != 0)
					return rc;
				if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
					cp_out = 0x10000u + ((u1 - 0xD800u) << 10) + (u2 - 0xDC00u);
					return 0;
				}
			}
			return fail(-EINVAL, "unpaired surrogate escape in regex pattern");
		}
		if (u1 >= 0xDC00u && u1 <= 0xDFFFu)
			return fail(-EINVAL, "unpaired surrogate escape in regex pattern");
		cp_out = u1;
		return 0;
	}
	default:
		if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
			return fail(-ENOTSUP,
			            std::string("unsupported regex escape '\\") + c + "'");
		pos_--; /* re-decode UTF-8 or punctuation identity escape */
		if (!decode_utf8_cp(pat_, pos_, cp_out))
			return fail(-EINVAL, "invalid UTF-8 in regex escape");
		return 0;
	}
}

int RegexParser::parse_char_class(uint32_t &out)
{
	bool negated = false;
	if (pos_ < pat_.size() && pat_[pos_] == '^') {
		negated = true;
		pos_++;
	}
	CpSet cs;
	auto read_item = [&](bool &is_set, CpSet &s, uint32_t &cp) -> int {
		is_set = false;
		if (pat_[pos_] == '\\') {
			pos_++;
			return parse_escape(true, is_set, s, cp);
		}
		if (!decode_utf8_cp(pat_, pos_, cp))
			return fail(-EINVAL, "invalid UTF-8 inside regex character class");
		return 0;
	};
	while (pos_ < pat_.size() && pat_[pos_] != ']') {
		bool is_set = false;
		CpSet item_set;
		uint32_t cp = 0u;
		int rc = read_item(is_set, item_set, cp);
		if (rc != 0)
			return rc;
		if (pos_ + 1u < pat_.size() && pat_[pos_] == '-' && pat_[pos_ + 1u] != ']') {
			if (is_set)
				return fail(-EINVAL,
				            "character class shorthand cannot start a range");
			pos_++; /* consume '-' */
			bool is_set2 = false;
			CpSet item_set2;
			uint32_t cp2 = 0u;
			rc = read_item(is_set2, item_set2, cp2);
			if (rc != 0)
				return rc;
			if (is_set2)
				return fail(-EINVAL,
				            "character class shorthand cannot end a range");
			if (cp > cp2)
				return fail(-EINVAL, "reversed range in regex character class");
			cs.push_back({cp, cp2});
		} else if (is_set) {
			cs.insert(cs.end(), item_set.begin(), item_set.end());
		} else {
			cs.push_back({cp, cp});
		}
	}
	if (pos_ >= pat_.size() || pat_[pos_] != ']')
		return fail(-EINVAL, "unterminated '[' in regex pattern");
	pos_++;
	normalize_cp_set(cs);
	if (negated)
		cs = negate_cp_set(std::move(cs));
	RxNode n;
	n.kind = RxKind::CharSet;
	n.cs = std::move(cs);
	out = add(std::move(n));
	return 0;
}

/* Try parsing {m}, {m,}, or {m,n}. Returns 1 if parsed, 0 if literal '{', <0 on error. */
int RegexParser::try_parse_brace_quant(uint32_t &rmin, uint32_t &rmax)
{
	if (pos_ >= pat_.size() || pat_[pos_] != '{')
		return 0;
	if (pos_ + 1u >= pat_.size() || pat_[pos_ + 1u] < '0' || pat_[pos_ + 1u] > '9')
		return 0; /* non-quantifier literal '{' */
	size_t p = pos_ + 1u;
	uint64_t lo = 0u;
	bool overflow = false;
	while (p < pat_.size() && pat_[p] >= '0' && pat_[p] <= '9') {
		lo = lo * 10u + static_cast<uint64_t>(pat_[p] - '0');
		if (lo > max_repeat_)
			overflow = true;
		p++;
	}
	uint64_t hi = lo;
	bool unbounded = false;
	if (p < pat_.size() && pat_[p] == ',') {
		p++;
		if (p < pat_.size() && pat_[p] == '}') {
			unbounded = true;
		} else if (p < pat_.size() && pat_[p] >= '0' && pat_[p] <= '9') {
			hi = 0u;
			while (p < pat_.size() && pat_[p] >= '0' && pat_[p] <= '9') {
				hi = hi * 10u + static_cast<uint64_t>(pat_[p] - '0');
				if (hi > max_repeat_)
					overflow = true;
				p++;
			}
		} else {
			return fail(-EINVAL, "malformed '{...}' quantifier in regex pattern");
		}
	}
	if (p >= pat_.size() || pat_[p] != '}')
		return fail(-EINVAL, "unterminated '{...}' quantifier in regex pattern");
	pos_ = p + 1u;
	if (overflow)
		return fail(-E2BIG, "regex quantifier exceeds repetition cap of " +
		                            std::to_string(max_repeat_));
	if (!unbounded && hi < lo)
		return fail(-EINVAL, "regex quantifier upper bound is smaller than lower bound");
	rmin = static_cast<uint32_t>(lo);
	rmax = unbounded ? kRegexRepeatInf : static_cast<uint32_t>(hi);
	return 1;
}

int RegexParser::parse_alt(uint32_t &out, uint32_t depth)
{
	if (depth > kRegexMaxDepth)
		return fail(-EINVAL, "regex nesting depth exceeds limit");
	std::vector<uint32_t> branches;
	for (;;) {
		uint32_t s = 0u;
		int rc = parse_seq(s, depth);
		if (rc != 0)
			return rc;
		if (ast_overflow_)
			return fail(-E2BIG, "regex AST exceeds node limit of " +
			                            std::to_string(kMaxRegexAstNodes));
		branches.push_back(s);
		if (pos_ < pat_.size() && pat_[pos_] == '|') {
			pos_++;
			continue;
		}
		break;
	}
	if (branches.size() == 1u) {
		out = branches[0];
		return 0;
	}
	RxNode n;
	n.kind = RxKind::Alt;
	n.kids = std::move(branches);
	out = add(std::move(n));
	return 0;
}

int RegexParser::parse_seq(uint32_t &out, uint32_t depth)
{
	std::vector<uint32_t> items;
	while (pos_ < pat_.size() && pat_[pos_] != '|' && pat_[pos_] != ')') {
		uint32_t atom = 0u;
		const char c = pat_[pos_];
		if (c == '*' || c == '+' || c == '?')
			return fail(-EINVAL,
			            std::string("unexpected regex quantifier '") + c + "'");
		if (c == '^') {
			pos_++;
			RxNode n;
			n.kind = RxKind::AnchorStart;
			atom = add(std::move(n));
		} else if (c == '$') {
			pos_++;
			RxNode n;
			n.kind = RxKind::AnchorEnd;
			atom = add(std::move(n));
		} else if (c == '.') {
			pos_++;
			RxNode n;
			n.kind = RxKind::CharSet;
			n.cs = cp_dot();
			atom = add(std::move(n));
		} else if (c == '[') {
			pos_++;
			int rc = parse_char_class(atom);
			if (rc != 0)
				return rc;
		} else if (c == '(') {
			pos_++;
			if (pos_ < pat_.size() && pat_[pos_] == '?') {
				if (pos_ + 1u < pat_.size() && pat_[pos_ + 1u] == ':') {
					pos_ += 2u;
				} else if (pos_ + 1u < pat_.size() &&
				           (pat_[pos_ + 1u] == '=' || pat_[pos_ + 1u] == '!')) {
					return fail(-ENOTSUP,
					            "regex lookahead assertions are not supported");
				} else if (pos_ + 2u < pat_.size() && pat_[pos_ + 1u] == '<' &&
				           (pat_[pos_ + 2u] == '=' || pat_[pos_ + 2u] == '!')) {
					return fail(
						-ENOTSUP,
						"regex lookbehind assertions are not supported");
				} else {
					return fail(-ENOTSUP,
					            "unsupported regex '(?...' group construct");
				}
			}
			int rc = parse_alt(atom, depth + 1u);
			if (rc != 0)
				return rc;
			if (pos_ >= pat_.size() || pat_[pos_] != ')')
				return fail(-EINVAL, "unterminated '(' in regex pattern");
			pos_++;
		} else if (c == '\\') {
			pos_++;
			bool is_set = false;
			CpSet cs;
			uint32_t cp = 0u;
			int rc = parse_escape(false, is_set, cs, cp);
			if (rc != 0)
				return rc;
			RxNode n;
			n.kind = RxKind::CharSet;
			n.cs = is_set ? std::move(cs) : CpSet{{cp, cp}};
			atom = add(std::move(n));
		} else if (c == '{' && pos_ + 1u < pat_.size() && pat_[pos_ + 1u] >= '0' &&
		           pat_[pos_ + 1u] <= '9') {
			return fail(-EINVAL, "unexpected '{...}' quantifier in regex pattern");
		} else {
			uint32_t cp = 0u;
			if (!decode_utf8_cp(pat_, pos_, cp))
				return fail(-EINVAL, "invalid UTF-8 in regex pattern");
			RxNode n;
			n.kind = RxKind::CharSet;
			n.cs = {{cp, cp}};
			atom = add(std::move(n));
		}

		/* Optional quantifier on atom. */
		bool has_q = false;
		uint32_t rmin = 1u, rmax = 1u;
		if (pos_ < pat_.size()) {
			const char q = pat_[pos_];
			if (q == '*') {
				pos_++;
				has_q = true;
				rmin = 0u;
				rmax = kRegexRepeatInf;
			} else if (q == '+') {
				pos_++;
				has_q = true;
				rmin = 1u;
				rmax = kRegexRepeatInf;
			} else if (q == '?') {
				pos_++;
				has_q = true;
				rmin = 0u;
				rmax = 1u;
			} else if (q == '{') {
				int qrc = try_parse_brace_quant(rmin, rmax);
				if (qrc < 0)
					return qrc;
				if (qrc > 0)
					has_q = true;
			}
		}
		if (has_q) {
			if (nodes_[atom].kind == RxKind::AnchorStart ||
			    nodes_[atom].kind == RxKind::AnchorEnd)
				return fail(-EINVAL, "cannot quantify regex anchor");
			if (pos_ < pat_.size() && pat_[pos_] == '?')
				pos_++; /* lazy modifier: identical accepted language */
			if (pos_ < pat_.size() &&
			    (pat_[pos_] == '*' || pat_[pos_] == '+' || pat_[pos_] == '?'))
				return fail(-EINVAL, "nested regex quantifiers are invalid");
			if (rmin == 0u && rmax == 0u) {
				RxNode e;
				e.kind = RxKind::Empty;
				atom = add(std::move(e));
			} else if (!(rmin == 1u && rmax == 1u)) {
				RxNode rn;
				rn.kind = RxKind::Repeat;
				rn.child = atom;
				rn.rmin = rmin;
				rn.rmax = rmax;
				atom = add(std::move(rn));
			}
		}
		items.push_back(atom);
		if (ast_overflow_)
			return fail(-E2BIG, "regex AST exceeds node limit of " +
			                            std::to_string(kMaxRegexAstNodes));
	}
	if (items.empty()) {
		RxNode e;
		e.kind = RxKind::Empty;
		out = add(std::move(e));
		return 0;
	}
	if (items.size() == 1u) {
		out = items[0];
		return 0;
	}
	RxNode n;
	n.kind = RxKind::Concat;
	n.kids = std::move(items);
	out = add(std::move(n));
	return 0;
}

} /* namespace cinder::grammar_internal */
