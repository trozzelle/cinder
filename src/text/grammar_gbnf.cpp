/*
 * Cinder Track C: engine/grammar_gbnf.cpp
 *
 * llama.cpp-compatible GBNF grammar parser and compiler targeting GrammarBuilder.
 */
#include "text/grammar_gbnf.h"

#include "text/grammar_utf8.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder {

namespace {

using grammar_utf8::CpRange;
using grammar_utf8::CpSet;
using grammar_utf8::decode_utf8_cp;
using grammar_utf8::emit_utf8_cp_ranges;
using grammar_utf8::encode_utf8_bytes;
using grammar_utf8::kSurrogateHi;
using grammar_utf8::kSurrogateLo;
using grammar_utf8::kUnicodeMax;
using grammar_utf8::negate_cp_set;
using grammar_utf8::normalize_cp_set;

constexpr uint32_t kMaxGroupDepth = 64u;

bool is_ident_start(char c)
{
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ident_cont(char c)
{
	return is_ident_start(c) || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

int hex_digit(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	return -1;
}

void append_utf8_cp(uint32_t cp, std::string &out)
{
	uint8_t buf[4];
	const size_t n = encode_utf8_bytes(cp, buf);
	out.append(reinterpret_cast<const char *>(buf), n);
}

class GbnfParser {
public:
	GbnfParser(std::string_view src, const GbnfCompileOptions &opts, std::string *err)
	    : src_(src), opts_(opts), err_(err) {}

	int parse_and_build(Grammar &out)
	{
		if (src_.size() > opts_.max_input_bytes)
			return fail(-E2BIG, "GBNF grammar exceeds maximum input size");

		for (;;) {
			skip_top_ws();
			if (pos_ >= src_.size())
				break;
			const int rc = parse_rule();
			if (rc != 0)
				return rc;
			if (b_.over_budget())
				return fail(-E2BIG, "GBNF grammar exceeds builder element or rule budget");
		}

		if (rules_.empty())
			return fail(-EINVAL, "GBNF grammar is empty");

		auto root_it = rule_ids_.find("root");
		if (root_it == rule_ids_.end() || !rules_[root_it->second].defined)
			return fail(-EINVAL, "GBNF grammar is missing required 'root' rule");

		for (const RuleMeta &rm : rules_) {
			if (!rm.defined)
				return fail(-EINVAL, "undefined GBNF rule reference '" + rm.name + "'");
		}

		const uint32_t gbnf_root_id = rules_[root_it->second].id;
		uint32_t final_root = gbnf_root_id;
		if (!opts_.root.optional_block_open.empty() && !opts_.root.optional_block_close.empty()) {
			final_root = b_.add_rule();
			GrammarBuilder::Seq s{b_.json_lead_ws()};
			b_.append_literal(s, opts_.root.optional_block_open);
			s.push_back(b_.until(opts_.root.optional_block_close));
			s.push_back(b_.json_lead_ws());
			s.push_back(GrammarBuilder::ref(gbnf_root_id));
			b_.add_alt(final_root, std::move(s));
			b_.add_alt(final_root, {GrammarBuilder::ref(gbnf_root_id)});
		}

		Grammar tmp;
		const int rc = b_.finish(final_root, tmp, err_);
		if (rc == 0) {
			out = std::move(tmp);
			return 0;
		}
		if (rc == -ENOTSUP)
			return fail(-E2BIG, "GBNF grammar exceeds per-step state fan-out limit");
		return rc;
	}

private:
	struct RuleMeta {
		uint32_t    id      = 0u;
		std::string name;
		bool        defined = false;
	};

	struct Atom {
		GrammarBuilder::Seq seq;
		bool                is_single_chars = false;
		ByteSet             bs;
	};

	std::string_view                          src_;
	const GbnfCompileOptions                 &opts_;
	std::string                              *err_;
	size_t                                    pos_ = 0u;
	GrammarBuilder                            b_;
	std::vector<RuleMeta>                     rules_;
	std::unordered_map<std::string, size_t>   rule_ids_;

	int fail(int rc, const std::string &msg)
	{
		if (err_)
			*err_ = msg;
		return rc;
	}

	size_t get_or_create_rule_idx(std::string_view name)
	{
		std::string key(name);
		auto it = rule_ids_.find(key);
		if (it != rule_ids_.end())
			return it->second;
		const uint32_t id = b_.add_rule();
		const size_t idx = rules_.size();
		rules_.push_back(RuleMeta{id, key, false});
		rule_ids_.emplace(std::move(key), idx);
		return idx;
	}

	void skip_horiz_ws()
	{
		while (pos_ < src_.size() && (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r'))
			pos_++;
	}

	void skip_top_ws()
	{
		while (pos_ < src_.size()) {
			const char c = src_[pos_];
			if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
				pos_++;
			} else if (c == '#') {
				while (pos_ < src_.size() && src_[pos_] != '\n')
					pos_++;
			} else {
				break;
			}
		}
	}

	bool looks_like_rule_def(size_t p) const
	{
		while (p < src_.size() && (src_[p] == ' ' || src_[p] == '\t' || src_[p] == '\r'))
			p++;
		if (p >= src_.size() || !is_ident_start(src_[p]))
			return false;
		p++;
		while (p < src_.size() && is_ident_cont(src_[p]))
			p++;
		while (p < src_.size() && (src_[p] == ' ' || src_[p] == '\t' || src_[p] == '\r'))
			p++;
		return p + 3u <= src_.size() && src_[p] == ':' && src_[p + 1u] == ':' && src_[p + 2u] == '=';
	}

	void skip_expr_ws(bool in_group, bool &at_rule_end)
	{
		at_rule_end = false;
		if (in_group) {
			skip_top_ws();
			return;
		}
		while (pos_ < src_.size()) {
			const char c = src_[pos_];
			if (c == ' ' || c == '\t' || c == '\r') {
				pos_++;
			} else if (c == '#') {
				while (pos_ < src_.size() && src_[pos_] != '\n')
					pos_++;
			} else {
				break;
			}
		}
		if (pos_ >= src_.size()) {
			at_rule_end = true;
			return;
		}
		if (src_[pos_] != '\n')
			return;

		while (pos_ < src_.size() && src_[pos_] == '\n') {
			pos_++;
			skip_horiz_ws();
			if (pos_ < src_.size() && src_[pos_] == '#') {
				while (pos_ < src_.size() && src_[pos_] != '\n')
					pos_++;
			}
			if (pos_ >= src_.size()) {
				at_rule_end = true;
				return;
			}
			if (src_[pos_] == '\n')
				continue;
			if (looks_like_rule_def(pos_))
				at_rule_end = true;
			return;
		}
	}

	int parse_hex(size_t n_digits, uint32_t &out)
	{
		if (pos_ + n_digits > src_.size())
			return fail(-EINVAL, "incomplete hex escape in GBNF grammar");
		uint32_t v = 0u;
		for (size_t i = 0u; i < n_digits; i++) {
			const int d = hex_digit(src_[pos_ + i]);
			if (d < 0)
				return fail(-EINVAL, "invalid hex digit in GBNF escape");
			v = (v << 4) | static_cast<uint32_t>(d);
		}
		pos_ += n_digits;
		out = v;
		return 0;
	}

	int parse_unicode_escape(size_t n_digits, uint32_t &cp)
	{
		const int rc = parse_hex(n_digits, cp);
		if (rc != 0)
			return rc;
		if (cp > kUnicodeMax)
			return fail(-EINVAL, "Unicode escape exceeds U+10FFFF");
		if (cp >= kSurrogateLo && cp <= kSurrogateHi)
			return fail(-EINVAL, "surrogate codepoint in Unicode escape");
		return 0;
	}

	int parse_string_literal(Atom &out)
	{
		pos_++; /* consume opening '"' */
		std::string bytes;
		while (pos_ < src_.size() && src_[pos_] != '"') {
			const char c = src_[pos_];
			if (c == '\\') {
				pos_++;
				if (pos_ >= src_.size())
					return fail(-EINVAL, "unterminated escape in GBNF string literal");
				const char esc = src_[pos_++];
				switch (esc) {
				case '"':
					bytes.push_back('"');
					break;
				case '\\':
					bytes.push_back('\\');
					break;
				case 'n':
					bytes.push_back('\n');
					break;
				case 'r':
					bytes.push_back('\r');
					break;
				case 't':
					bytes.push_back('\t');
					break;
				case '[':
					bytes.push_back('[');
					break;
				case ']':
					bytes.push_back(']');
					break;
				case 'x': {
					uint32_t v = 0u;
					const int rc = parse_hex(2u, v);
					if (rc != 0)
						return rc;
					bytes.push_back(static_cast<char>(static_cast<uint8_t>(v)));
					break;
				}
				case 'u': {
					uint32_t cp = 0u;
					const int rc = parse_unicode_escape(4u, cp);
					if (rc != 0)
						return rc;
					append_utf8_cp(cp, bytes);
					break;
				}
				case 'U': {
					uint32_t cp = 0u;
					const int rc = parse_unicode_escape(8u, cp);
					if (rc != 0)
						return rc;
					append_utf8_cp(cp, bytes);
					break;
				}
				default:
					return fail(-EINVAL, std::string("invalid escape '\\") + esc + "' in GBNF string literal");
				}
			} else {
				const size_t start = pos_;
				uint32_t cp = 0u;
				if (!decode_utf8_cp(src_, pos_, cp))
					return fail(-EINVAL, "invalid UTF-8 in GBNF string literal");
				bytes.append(src_.substr(start, pos_ - start));
			}
		}
		if (pos_ >= src_.size() || src_[pos_] != '"')
			return fail(-EINVAL, "unterminated GBNF string literal");
		pos_++; /* consume closing '"' */

		out = Atom{};
		if (bytes.size() == 1u) {
			out.is_single_chars = true;
			out.bs = ByteSet::of(static_cast<uint8_t>(bytes[0]));
			out.seq = {b_.chars(out.bs)};
		} else if (!bytes.empty()) {
			out.seq = b_.literal(bytes);
		}
		return 0;
	}

	int parse_class_char(uint32_t &cp)
	{
		if (pos_ >= src_.size())
			return fail(-EINVAL, "unterminated GBNF character class");
		if (src_[pos_] == '\\') {
			pos_++;
			if (pos_ >= src_.size())
				return fail(-EINVAL, "unterminated escape in GBNF character class");
			const char esc = src_[pos_++];
			switch (esc) {
			case 'n':
				cp = '\n';
				return 0;
			case 'r':
				cp = '\r';
				return 0;
			case 't':
				cp = '\t';
				return 0;
			case '\\':
				cp = '\\';
				return 0;
			case ']':
				cp = ']';
				return 0;
			case '[':
				cp = '[';
				return 0;
			case '-':
				cp = '-';
				return 0;
			case '"':
				cp = '"';
				return 0;
			case 'x':
				return parse_hex(2u, cp);
			case 'u':
				return parse_unicode_escape(4u, cp);
			case 'U':
				return parse_unicode_escape(8u, cp);
			default:
				return fail(-EINVAL, std::string("invalid escape '\\") + esc + "' in GBNF character class");
			}
		}
		if (!decode_utf8_cp(src_, pos_, cp))
			return fail(-EINVAL, "invalid UTF-8 in GBNF character class");
		return 0;
	}

	int parse_char_class(Atom &out)
	{
		pos_++; /* consume '[' */
		bool negated = false;
		if (pos_ < src_.size() && src_[pos_] == '^') {
			negated = true;
			pos_++;
		}

		CpSet ranges;
		while (pos_ < src_.size() && src_[pos_] != ']') {
			uint32_t lo = 0u;
			const int rc1 = parse_class_char(lo);
			if (rc1 != 0)
				return rc1;
			if (pos_ + 1u < src_.size() && src_[pos_] == '-' && src_[pos_ + 1u] != ']') {
				pos_++; /* consume '-' */
				uint32_t hi = 0u;
				const int rc2 = parse_class_char(hi);
				if (rc2 != 0)
					return rc2;
				if (lo > hi)
					return fail(-EINVAL, "reversed range in GBNF character class");
				ranges.push_back({lo, hi});
			} else {
				ranges.push_back({lo, lo});
			}
		}
		if (pos_ >= src_.size() || src_[pos_] != ']')
			return fail(-EINVAL, "unterminated GBNF character class");
		pos_++; /* consume ']' */

		normalize_cp_set(ranges);
		if (!negated && ranges.empty())
			return fail(-EINVAL, "empty GBNF character class");
		if (negated) {
			ranges = negate_cp_set(std::move(ranges));
			if (ranges.empty())
				return fail(-EINVAL, "negated GBNF character class matches no codepoints");
		}

		out = Atom{};
		if (ranges.back().hi <= 0x7Fu) {
			ByteSet bs;
			for (const CpRange &r : ranges)
				bs.set_range(static_cast<uint8_t>(r.lo), static_cast<uint8_t>(r.hi));
			out.is_single_chars = true;
			out.bs = bs;
			out.seq = {b_.chars(bs)};
			return 0;
		}

		std::vector<GrammarBuilder::Seq> alts;
		ByteSet ascii_bs;
		for (const CpRange &r : ranges) {
			if (r.lo > 0x7Fu)
				break;
			ascii_bs.set_range(static_cast<uint8_t>(r.lo),
					   static_cast<uint8_t>(std::min<uint32_t>(r.hi, 0x7Fu)));
		}
		if (!ascii_bs.empty())
			alts.push_back({b_.chars(ascii_bs)});
		emit_utf8_cp_ranges(b_, ranges, alts);

		if (alts.size() == 1u) {
			out.seq = std::move(alts[0]);
		} else {
			const uint32_t cls_rule = b_.alt_rule(std::move(alts));
			out.seq = {GrammarBuilder::ref(cls_rule)};
		}
		return 0;
	}

	int parse_brace_quantifier(uint32_t &rmin, uint32_t &rmax)
	{
		pos_++; /* consume '{' */
		if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9')
			return fail(-EINVAL, "expected digit in GBNF '{...}' quantifier");

		auto parse_uint = [&](uint64_t &val) {
			val = 0u;
			const uint64_t cap = static_cast<uint64_t>(opts_.max_repeat) + 1ull;
			while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
				const uint64_t d = static_cast<uint64_t>(src_[pos_++] - '0');
				if (val < cap)
					val = std::min(cap, val * 10ull + d);
			}
		};

		uint64_t lo = 0u;
		parse_uint(lo);

		uint64_t hi = lo;
		bool unbounded = false;
		if (pos_ < src_.size() && src_[pos_] == ',') {
			pos_++;
			if (pos_ < src_.size() && src_[pos_] == '}') {
				unbounded = true;
			} else if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
				parse_uint(hi);
			} else {
				return fail(-EINVAL, "malformed GBNF '{...}' quantifier");
			}
		}

		if (pos_ >= src_.size() || src_[pos_] != '}')
			return fail(-EINVAL, "unterminated GBNF '{...}' quantifier");
		pos_++; /* consume '}' */

		if (!unbounded && hi < lo)
			return fail(-EINVAL, "quantifier upper bound is smaller than lower bound");
		if (lo > opts_.max_repeat || (!unbounded && hi > opts_.max_repeat))
			return fail(-E2BIG, "quantifier exceeds max_repeat limit");

		rmin = static_cast<uint32_t>(lo);
		rmax = unbounded ? kGrammarRepInf : static_cast<uint32_t>(hi);
		return 0;
	}

	int apply_quantifier(Atom &atom, uint32_t rmin, uint32_t rmax)
	{
		if (atom.is_single_chars) {
			if (rmin == 0u && rmax == 0u) {
				atom.seq.clear();
				atom.is_single_chars = false;
				atom.bs = ByteSet{};
			} else if (!(rmin == 1u && rmax == 1u)) {
				atom.seq = {b_.rep(atom.bs, rmin, rmax)};
				atom.is_single_chars = false;
			}
			return 0;
		}
		if (atom.seq.empty() || (rmin == 0u && rmax == 0u)) {
			atom.seq.clear();
			return 0;
		}
		if (rmin == 1u && rmax == 1u)
			return 0;

		GrammarBuilder::Seq item = std::move(atom.seq);
		if (item.size() > 1u && (rmin > 1u || (rmax != kGrammarRepInf && rmax > 1u))) {
			const uint32_t sub = b_.add_rule();
			b_.add_alt(sub, std::move(item));
			item = {GrammarBuilder::ref(sub)};
		}
		const uint32_t rep_rule = b_.repeat_rule(item, {}, rmin, rmax);
		if (b_.over_budget())
			return fail(-E2BIG, "GBNF grammar exceeds builder element or rule budget");
		atom.seq = {GrammarBuilder::ref(rep_rule)};
		return 0;
	}

	int parse_sequence(bool in_group, GrammarBuilder::Seq &out_seq, bool &at_rule_end,
			   bool *single_chars_out, ByteSet *single_bs_out, uint32_t depth)
	{
		out_seq.clear();
		bool only_single_chars = true;
		ByteSet single_bs;
		size_t atom_count = 0u;

		for (;;) {
			skip_expr_ws(in_group, at_rule_end);
			if (at_rule_end || pos_ >= src_.size() || src_[pos_] == '|' || src_[pos_] == ')')
				break;

			Atom atom;
			const char c = src_[pos_];
			if (c == '"') {
				const int rc = parse_string_literal(atom);
				if (rc != 0)
					return rc;
			} else if (c == '[') {
				const int rc = parse_char_class(atom);
				if (rc != 0)
					return rc;
			} else if (c == '(') {
				if (depth + 1u > kMaxGroupDepth)
					return fail(-EINVAL, "GBNF grouping exceeds maximum nesting depth");
				pos_++;
				std::vector<GrammarBuilder::Seq> sub_alts;
				bool sub_single = false;
				ByteSet sub_bs;
				const int rc = parse_alternates(true, sub_alts, &sub_single, &sub_bs, depth + 1u);
				if (rc != 0)
					return rc;
				if (sub_alts.size() == 1u) {
					atom.seq = std::move(sub_alts[0]);
					if (sub_single) {
						atom.is_single_chars = true;
						atom.bs = sub_bs;
					}
				} else {
					const uint32_t grp = b_.alt_rule(std::move(sub_alts));
					atom.seq = {GrammarBuilder::ref(grp)};
				}
			} else if (is_ident_start(c)) {
				const size_t start = pos_++;
				while (pos_ < src_.size() && is_ident_cont(src_[pos_]))
					pos_++;
				const size_t target_idx = get_or_create_rule_idx(src_.substr(start, pos_ - start));
				atom.seq = {GrammarBuilder::ref(rules_[target_idx].id)};
			} else {
				return fail(-EINVAL, std::string("unexpected character '") + c + "' in GBNF expression");
			}

			/* Allow whitespace between atom and trailing quantifier (matching llama.cpp GBNF). */
			const size_t before_q_ws = pos_;
			if (in_group)
				skip_top_ws();
			else
				skip_horiz_ws();
			if (pos_ < src_.size() &&
			    (src_[pos_] == '?' || src_[pos_] == '*' || src_[pos_] == '+' ||
			     src_[pos_] == '{')) {
				const char q = src_[pos_];
				uint32_t rmin = 0u, rmax = 0u;
					if (q == '?') {
						pos_++;
						rmin = 0u;
						rmax = 1u;
					} else if (q == '*') {
						pos_++;
						rmin = 0u;
						rmax = kGrammarRepInf;
					} else if (q == '+') {
						pos_++;
						rmin = 1u;
						rmax = kGrammarRepInf;
					} else {
						const int rc = parse_brace_quantifier(rmin, rmax);
						if (rc != 0)
							return rc;
					}
					const int qrc = apply_quantifier(atom, rmin, rmax);
					if (qrc != 0)
						return qrc;
			} else {
				pos_ = before_q_ws;
			}

			if (b_.over_budget())
				return fail(-E2BIG, "GBNF grammar exceeds builder element or rule budget");

			if (atom_count == 0u && atom.is_single_chars)
				single_bs = atom.bs;
			else
				only_single_chars = false;
			atom_count++;

			GrammarBuilder::append(out_seq, atom.seq);
		}

		if (single_chars_out)
			*single_chars_out = (atom_count == 1u && only_single_chars);
		if (single_bs_out && atom_count == 1u && only_single_chars)
			*single_bs_out = single_bs;
		return 0;
	}

	int parse_alternates(bool in_group, std::vector<GrammarBuilder::Seq> &out_alts,
			     bool *single_chars_out, ByteSet *single_bs_out, uint32_t depth)
	{
		out_alts.clear();
		bool single_chars = false;
		ByteSet single_bs;

		for (;;) {
			GrammarBuilder::Seq seq;
			bool at_rule_end = false;
			bool seq_single = false;
			ByteSet seq_bs;
			const int rc = parse_sequence(in_group, seq, at_rule_end, &seq_single, &seq_bs, depth);
			if (rc != 0)
				return rc;
			if (out_alts.empty()) {
				single_chars = seq_single;
				single_bs = seq_bs;
			} else {
				single_chars = false;
			}
			out_alts.push_back(std::move(seq));

			if (at_rule_end || pos_ >= src_.size()) {
				if (in_group)
					return fail(-EINVAL, "unterminated '(' group in GBNF expression");
				break;
			}
			if (src_[pos_] == '|') {
				pos_++;
				continue;
			}
			if (src_[pos_] == ')') {
				if (!in_group)
					return fail(-EINVAL, "unexpected ')' in GBNF expression");
				pos_++;
				break;
			}
			return fail(-EINVAL, std::string("unexpected character '") + src_[pos_] + "' in GBNF expression");
		}

		if (single_chars_out)
			*single_chars_out = (out_alts.size() == 1u && single_chars);
		if (single_bs_out && out_alts.size() == 1u && single_chars)
			*single_bs_out = single_bs;
		return 0;
	}

	int parse_rule()
	{
		if (pos_ >= src_.size() || !is_ident_start(src_[pos_]))
			return fail(-EINVAL, "expected GBNF rule identifier");
		const size_t name_start = pos_++;
		while (pos_ < src_.size() && is_ident_cont(src_[pos_]))
			pos_++;
		const std::string_view name = src_.substr(name_start, pos_ - name_start);

		skip_horiz_ws();
		if (pos_ + 3u > src_.size() || src_[pos_] != ':' || src_[pos_ + 1u] != ':' || src_[pos_ + 2u] != '=')
			return fail(-EINVAL, "expected '::=' after rule '" + std::string(name) + "'");
		pos_ += 3u;

		const size_t rule_idx = get_or_create_rule_idx(name);
		if (b_.over_budget())
			return fail(-E2BIG, "GBNF grammar exceeds builder rule budget");
		if (rules_[rule_idx].defined)
			return fail(-EINVAL, "duplicate GBNF rule definition '" + std::string(name) + "'");
		rules_[rule_idx].defined = true;
		const uint32_t rule_id = rules_[rule_idx].id;

		std::vector<GrammarBuilder::Seq> alts;
		const int rc = parse_alternates(false, alts, nullptr, nullptr, 0u);
		if (rc != 0)
			return rc;
		for (auto &alt : alts)
			b_.add_alt(rule_id, std::move(alt));
		return 0;
	}
};

} /* namespace */

int build_gbnf_grammar(std::string_view gbnf, Grammar &out, std::string *err,
		       const GbnfCompileOptions &opts)
{
	GbnfParser parser(gbnf, opts, err);
	return parser.parse_and_build(out);
}

} /* namespace cinder */
