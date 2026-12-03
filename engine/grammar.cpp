/*
 * Cinder Track C: engine/grammar.cpp
 *
 * Byte-level grammar IR, persistent-stack matcher, shared token trie with
 * fast-path token masks, JSON Schema compiler, and GrammarConstraint.
 */
#include "grammar.h"

#include "json.h"
#include "tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace cinder {

namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

ByteSet digit_set()
{
	ByteSet s;
	s.set_range('0', '9');
	return s;
}

ByteSet range_set(uint8_t lo, uint8_t hi)
{
	ByteSet s;
	s.set_range(lo, hi);
	return s;
}

/* Bytes allowed unescaped inside a JSON string (lenient for raw UTF-8 bytes >= 0x80). */
ByteSet json_string_safe_set()
{
	ByteSet s;
	s.set_range(0x20, 0xFF);
	s.w[0x22 >> 6] &= ~(uint64_t{1} << (0x22 & 63));
	s.w[0x5C >> 6] &= ~(uint64_t{1} << (0x5C & 63));
	return s;
}

constexpr uint32_t kMaxTopsPerState = 1024u;
constexpr uint32_t kMaxExpandDepth  = 2048u;
constexpr size_t   kCompactThreshold = size_t{1} << 16;

} /* namespace */

/* ------------------------------------------------------------------------ */
/* GrammarBuilder                                                           */
/* ------------------------------------------------------------------------ */

uint32_t GrammarBuilder::add_rule()
{
	if (rules_.size() >= kMaxRules) {
		overflow_ = true;
		return rules_.empty() ? 0u : static_cast<uint32_t>(rules_.size() - 1u);
	}
	rules_.emplace_back();
	return static_cast<uint32_t>(rules_.size() - 1u);
}

void GrammarBuilder::add_alt(uint32_t rule, Seq seq)
{
	if (overflow_ || rule >= rules_.size())
		return;
	n_elems_ += seq.size() + 1u;
	if (n_elems_ > kMaxElems) {
		overflow_ = true;
		return;
	}
	rules_[rule].push_back(std::move(seq));
}

uint32_t GrammarBuilder::set_id(const ByteSet &s)
{
	auto it = set_ids_.find(s);
	if (it != set_ids_.end())
		return it->second;
	const uint32_t id = static_cast<uint32_t>(sets_.size());
	sets_.push_back(s);
	set_ids_.emplace(s, id);
	return id;
}

GElem GrammarBuilder::chars(const ByteSet &s)
{
	return GElem{GElemKind::Chars, set_id(s), 0u, 0u};
}

GElem GrammarBuilder::rep(const ByteSet &s, uint32_t min, uint32_t max)
{
	return GElem{GElemKind::Rep, set_id(s), min, max};
}

GElem GrammarBuilder::until(std::string_view pattern)
{
	for (size_t i = 0; i < patterns_.size(); i++) {
		if (patterns_[i] == pattern)
			return GElem{GElemKind::Until, static_cast<uint32_t>(i), 0u, 0u};
	}
	patterns_.emplace_back(pattern);
	return GElem{GElemKind::Until, static_cast<uint32_t>(patterns_.size() - 1u), 0u, 0u};
}

void GrammarBuilder::append_literal(Seq &dst, std::string_view lit)
{
	for (char c : lit)
		dst.push_back(byte(static_cast<uint8_t>(c)));
}

uint32_t GrammarBuilder::alt_rule(std::vector<Seq> alts)
{
	const uint32_t r = add_rule();
	for (auto &a : alts)
		add_alt(r, std::move(a));
	return r;
}

uint32_t GrammarBuilder::repeat_rule(const Seq &item, const Seq &sep, uint32_t min, uint32_t max)
{
	if (max != kGrammarRepInf && max < min) {
		overflow_ = true;
		return add_rule();
	}
	auto item_then = [&](Seq &dst, bool with_sep) {
		if (with_sep)
			append(dst, sep);
		append(dst, item);
	};

	if (max == kGrammarRepInf) {
		const uint32_t tail = add_rule();
		add_alt(tail, {});
		Seq t;
		item_then(t, true);
		t.push_back(ref(tail));
		add_alt(tail, std::move(t));

		const uint32_t r = add_rule();
		if (min == 0u) {
			add_alt(r, {});
			Seq s;
			item_then(s, false);
			s.push_back(ref(tail));
			add_alt(r, std::move(s));
		} else {
			if (static_cast<size_t>(min) * (item.size() + sep.size()) > kMaxElems) {
				overflow_ = true;
				return r;
			}
			Seq s;
			for (uint32_t i = 0; i < min; i++)
				item_then(s, i > 0u);
			s.push_back(ref(tail));
			add_alt(r, std::move(s));
		}
		return r;
	}

	const uint32_t chain_len = (min == 0u) ? (max == 0u ? 0u : max - 1u) : (max - min);
	if (chain_len > kMaxRules || static_cast<size_t>(max) * (item.size() + sep.size() + 1u) > kMaxElems) {
		overflow_ = true;
		return add_rule();
	}
	/* opt_k: zero to k further items, each preceded by sep. */
	uint32_t prev = add_rule();
	add_alt(prev, {});
	for (uint32_t k = 1; k <= chain_len && !overflow_; k++) {
		const uint32_t o = add_rule();
		add_alt(o, {});
		Seq s;
		item_then(s, true);
		s.push_back(ref(prev));
		add_alt(o, std::move(s));
		prev = o;
	}
	const uint32_t r = add_rule();
	if (min == 0u) {
		add_alt(r, {});
		if (max > 0u) {
			Seq s;
			item_then(s, false);
			s.push_back(ref(prev));
			add_alt(r, std::move(s));
		}
	} else {
		Seq s;
		for (uint32_t i = 0; i < min; i++)
			item_then(s, i > 0u);
		s.push_back(ref(prev));
		add_alt(r, std::move(s));
	}
	return r;
}

GElem GrammarBuilder::json_ws()
{
	/* ws ::= eps | ' ' | '\n' [ \t]{0,20}: one optional space, or one newline plus indentation. */
	if (ws_rule_ == UINT32_MAX) {
		ByteSet indent;
		indent.set(' ');
		indent.set('\t');
		ws_rule_ = add_rule();
		add_alt(ws_rule_, {});
		add_alt(ws_rule_, {byte(' ')});
		add_alt(ws_rule_, {byte('\n'), rep(indent, 0u, kJsonMaxWs)});
	}
	return ref(ws_rule_);
}

GElem GrammarBuilder::json_lead_ws()
{
	ByteSet ws;
	ws.set(' ');
	ws.set('\t');
	ws.set('\n');
	ws.set('\r');
	return rep(ws, 0u, kJsonMaxWs);
}

uint32_t GrammarBuilder::literal_set_rule(std::vector<std::string> lits)
{
	std::sort(lits.begin(), lits.end());
	lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
	/*
	 * Prefix tree with path compression: each rule fans out by distinct next byte only.
	 * Built with an explicit work stack (no recursion), so literal depth never touches the C stack.
	 */
	struct Work {
		uint32_t rule;
		size_t   lo, hi, depth;
	};
	const uint32_t root = add_rule();
	std::vector<Work> work{{root, 0u, lits.size(), 0u}};
	while (!work.empty() && !overflow_) {
		const Work w = work.back();
		work.pop_back();
		size_t i = w.lo;
		if (i < w.hi && lits[i].size() == w.depth) {
			add_alt(w.rule, {});
			i++;
		}
		while (i < w.hi && !overflow_) {
			const char b = lits[i][w.depth];
			size_t j = i + 1u;
			while (j < w.hi && lits[j][w.depth] == b)
				j++;
			size_t d2 = w.depth + 1u;
			for (;;) {
				bool extend = true;
				for (size_t k = i; k < j && extend; k++)
					extend = lits[k].size() > d2 && lits[k][d2] == lits[i][d2];
				if (!extend)
					break;
				d2++;
			}
			Seq s = literal(std::string_view(lits[i]).substr(w.depth, d2 - w.depth));
			if (!(j - i == 1u && lits[i].size() == d2)) {
				const uint32_t child = add_rule();
				s.push_back(ref(child));
				work.push_back({child, i, j, d2});
			}
			add_alt(w.rule, std::move(s));
			i = j;
		}
	}
	return root;
}

uint32_t GrammarBuilder::json_string_excluding_rule(std::vector<std::string> names)
{
	build_json_value_rules();
	std::sort(names.begin(), names.end());
	names.erase(std::unique(names.begin(), names.end()), names.end());
	const ByteSet safe = json_string_safe_set();
	/* free_tail ::= safe* tail '"' : the string already differs from every excluded name. */
	const uint32_t free_tail = add_rule();
	add_alt(free_tail, {rep(safe, 0u, kGrammarRepInf), ref(string_tail_rule_), byte('"')});
	/* Trie over the names, built with an explicit work stack (name length never touches the C stack). */
	struct Work {
		uint32_t rule;
		size_t   lo, hi, depth;
	};
	const uint32_t body = add_rule();
	std::vector<Work> work{{body, 0u, names.size(), 0u}};
	while (!work.empty() && !overflow_) {
		const Work w = work.back();
		work.pop_back();
		size_t i = w.lo;
		if (i < w.hi && names[i].size() == w.depth)
			i++; /* an excluded name ends here: no closing quote at this node */
		else
			add_alt(w.rule, {byte('"')});
		ByteSet other = safe;
		while (i < w.hi && !overflow_) {
			const uint8_t b = static_cast<uint8_t>(names[i][w.depth]);
			size_t j = i + 1u;
			while (j < w.hi && static_cast<uint8_t>(names[j][w.depth]) == b)
				j++;
			if (safe.test(b)) {
				other.w[b >> 6] &= ~(uint64_t{1} << (b & 63u));
				const uint32_t child = add_rule();
				add_alt(w.rule, {byte(b), ref(child)});
				work.push_back({child, i, j, w.depth + 1u});
			}
			i = j;
		}
		if (!other.empty())
			add_alt(w.rule, {chars(other), ref(free_tail)});
		/* Escapes leave the excluded-name prefix (names are matched on their unescaped spelling). */
		add_alt(w.rule, {ref(esc_rule_), ref(free_tail)});
	}
	const uint32_t r = add_rule();
	add_alt(r, {byte('"'), ref(body)});
	return r;
}

void GrammarBuilder::build_json_value_rules()
{
	if (value_rule_ != UINT32_MAX)
		return;

	const ByteSet safe = json_string_safe_set();
	ByteSet hex = digit_set();
	hex.set_range('a', 'f');
	hex.set_range('A', 'F');
	ByteSet esc_c;
	for (char c : std::string_view("\"\\/bfnrt"))
		esc_c.set(static_cast<uint8_t>(c));
	ByteSet d_set;
	d_set.set('d');
	d_set.set('D');
	ByteSet nonsurr_hi = digit_set(); /* first hex digit of a non-surrogate code unit: 0-9 a-c e-f */
	nonsurr_hi.set_range('a', 'c');
	nonsurr_hi.set_range('A', 'C');
	nonsurr_hi.set_range('e', 'f');
	nonsurr_hi.set_range('E', 'F');
	ByteSet hi_surr; /* second digit of a high surrogate D800-DBFF */
	hi_surr.set_range('8', '9');
	hi_surr.set_range('a', 'b');
	hi_surr.set_range('A', 'B');
	ByteSet lo_surr; /* second digit of a low surrogate DC00-DFFF */
	lo_surr.set_range('c', 'f');
	lo_surr.set_range('C', 'F');

	/*
	 * esc ::= '\' [\"\\/bfnrt] | '\u' non-surrogate | '\u' high-surrogate '\u' low-surrogate
	 * (lone surrogates are rejected, like json_parse does).
	 */
	const uint32_t esc = add_rule();
	add_alt(esc, {byte('\\'), chars(esc_c)});
	add_alt(esc, {byte('\\'), byte('u'), chars(nonsurr_hi), chars(hex), chars(hex), chars(hex)});
	add_alt(esc, {byte('\\'), byte('u'), chars(d_set), chars(range_set('0', '7')), chars(hex), chars(hex)});
	add_alt(esc, {byte('\\'), byte('u'), chars(d_set), chars(hi_surr), chars(hex), chars(hex), byte('\\'), byte('u'),
		      chars(d_set), chars(lo_surr), chars(hex), chars(hex)});
	esc_rule_ = esc;

	/* tail ::= eps | esc safe* tail ; string ::= '"' safe* tail '"' */
	const uint32_t tail = add_rule();
	add_alt(tail, {});
	add_alt(tail, {ref(esc), rep(safe, 0u, kGrammarRepInf), ref(tail)});
	string_tail_rule_ = tail;
	string_rule_ = add_rule();
	add_alt(string_rule_, {byte('"'), rep(safe, 0u, kGrammarRepInf), ref(tail), byte('"')});

	/* integer ::= '-'? ('0' | [1-9][0-9]{0,15}) */
	const uint32_t int_body = add_rule();
	add_alt(int_body, {byte('0')});
	add_alt(int_body, {chars(range_set('1', '9')), rep(digit_set(), 0u, 15u)});
	integer_rule_ = add_rule();
	add_alt(integer_rule_, {ref(int_body)});
	add_alt(integer_rule_, {byte('-'), ref(int_body)});

	/* number ::= integer ('.' [0-9]{1,16})? ([eE] [+-]? [0-9]{1,2})? (finite doubles only) */
	const uint32_t frac = add_rule();
	add_alt(frac, {});
	add_alt(frac, {byte('.'), rep(digit_set(), 1u, 16u)});
	opt_frac_rule_ = frac;
	ByteSet e_set;
	e_set.set('e');
	e_set.set('E');
	ByteSet sign_set;
	sign_set.set('+');
	sign_set.set('-');
	const uint32_t expo = add_rule();
	add_alt(expo, {});
	add_alt(expo, {chars(e_set), rep(sign_set, 0u, 1u), rep(digit_set(), 1u, 2u)});
	number_rule_ = add_rule();
	add_alt(number_rule_, {ref(integer_rule_), ref(frac), ref(expo)});

	/*
	 * Generic values nest at most kJsonMaxDepth containers deep (json_parse accepts 128),
	 * built bottom-up: value_d -> object_d / array_d -> value_{d+1}.
	 */
	const GElem ws = json_ws();
	uint32_t inner = add_rule(); /* deepest level: scalars and empty containers */
	add_alt(inner, {ref(string_rule_)});
	add_alt(inner, {ref(number_rule_)});
	add_alt(inner, literal("true"));
	add_alt(inner, literal("false"));
	add_alt(inner, literal("null"));
	add_alt(inner, {byte('{'), ws, byte('}')});
	add_alt(inner, {byte('['), ws, byte(']')});
	for (uint32_t d = kJsonMaxDepth; d-- > 0u;) {
		const uint32_t obj = add_rule();
		const uint32_t arr = add_rule();
		const uint32_t val = add_rule();
		/* members ::= string ws ':' ws value mtail ; mtail ::= eps | ws ',' ws string ws ':' ws value mtail */
		const uint32_t mtail = add_rule();
		add_alt(mtail, {});
		add_alt(mtail, {ws, byte(','), ws, ref(string_rule_), ws, byte(':'), ws, ref(inner), ref(mtail)});
		add_alt(obj, {byte('{'), ws, byte('}')});
		add_alt(obj, {byte('{'), ws, ref(string_rule_), ws, byte(':'), ws, ref(inner), ref(mtail), ws, byte('}')});
		const uint32_t atail = add_rule();
		add_alt(atail, {});
		add_alt(atail, {ws, byte(','), ws, ref(inner), ref(atail)});
		add_alt(arr, {byte('['), ws, byte(']')});
		add_alt(arr, {byte('['), ws, ref(inner), ref(atail), ws, byte(']')});
		add_alt(val, {ref(obj)});
		add_alt(val, {ref(arr)});
		add_alt(val, {ref(string_rule_)});
		add_alt(val, {ref(number_rule_)});
		add_alt(val, literal("true"));
		add_alt(val, literal("false"));
		add_alt(val, literal("null"));
		inner = val;
		if (d == 0u) {
			value_rule_  = val;
			object_rule_ = obj;
			array_rule_  = arr;
		}
	}
}

uint32_t GrammarBuilder::json_string_rule() { build_json_value_rules(); return string_rule_; }
uint32_t GrammarBuilder::json_number_rule() { build_json_value_rules(); return number_rule_; }
uint32_t GrammarBuilder::json_integer_rule() { build_json_value_rules(); return integer_rule_; }
uint32_t GrammarBuilder::json_value_rule() { build_json_value_rules(); return value_rule_; }
uint32_t GrammarBuilder::json_object_rule() { build_json_value_rules(); return object_rule_; }
uint32_t GrammarBuilder::json_array_rule() { build_json_value_rules(); return array_rule_; }
uint32_t GrammarBuilder::json_opt_frac_rule() { build_json_value_rules(); return opt_frac_rule_; }

uint32_t GrammarBuilder::json_string_tail_rule()
{
	build_json_value_rules();
	return string_tail_rule_;
}

uint32_t GrammarBuilder::json_char_unit_rule()
{
	build_json_value_rules();
	if (char_unit_rule_ != UINT32_MAX)
		return char_unit_rule_;
	ByteSet ascii;
	ascii.set_range(0x20, 0x7F);
	ascii.w[0x22 >> 6] &= ~(uint64_t{1} << (0x22 & 63));
	ascii.w[0x5C >> 6] &= ~(uint64_t{1} << (0x5C & 63));
	const ByteSet cont = range_set(0x80, 0xBF);
	char_unit_rule_ = add_rule();
	add_alt(char_unit_rule_, {chars(ascii)});
	add_alt(char_unit_rule_, {ref(esc_rule_)});
	add_alt(char_unit_rule_, {chars(range_set(0xC2, 0xDF)), chars(cont)});
	add_alt(char_unit_rule_, {chars(range_set(0xE0, 0xEF)), chars(cont), chars(cont)});
	add_alt(char_unit_rule_, {chars(range_set(0xF0, 0xF4)), chars(cont), chars(cont), chars(cont)});
	return char_unit_rule_;
}

int GrammarBuilder::finish(uint32_t root, Grammar &out, std::string *err) const
{
	if (overflow_ || over_budget()) {
		set_err(err, "grammar exceeds size limits (too many rules or repetition expansions)");
		return -E2BIG;
	}
	const size_t nr = rules_.size();
	if (root >= nr) {
		set_err(err, "grammar root rule out of range");
		return -EINVAL;
	}
	for (const auto &alts : rules_) {
		for (const Seq &s : alts) {
			for (const GElem &e : s) {
				if (e.kind == GElemKind::Ref && e.arg >= nr) {
					set_err(err, "grammar reference to undefined rule");
					return -EINVAL;
				}
			}
		}
	}
	/*
	 * Productive rules (derive at least one finite string), fixed point. Alternatives
	 * that reference unproductive rules can never complete, so they are dropped: the
	 * matcher then never steers generation into an unfinishable branch.
	 */
	std::vector<uint8_t> productive(nr, 0u);
	auto alt_productive = [&](const Seq &s) {
		for (const GElem &e : s) {
			if (e.kind == GElemKind::Ref && !productive[e.arg])
				return false;
		}
		return true;
	};
	for (bool changed = true; changed;) {
		changed = false;
		for (size_t r = 0; r < nr; r++) {
			if (productive[r])
				continue;
			for (const Seq &s : rules_[r]) {
				if (alt_productive(s)) {
					productive[r] = 1u;
					changed = true;
					break;
				}
			}
		}
	}
	if (!productive[root]) {
		set_err(err, "grammar has no finite sentence (the schema can never be completed)");
		return -EINVAL;
	}

	out = Grammar{};
	out.sets = sets_;
	out.root = root;
	out.alt_begin.resize(nr + 1u);
	for (size_t r = 0; r < nr; r++) {
		out.alt_begin[r] = static_cast<uint32_t>(out.alt_starts.size());
		for (const Seq &s : rules_[r]) {
			if (!alt_productive(s))
				continue;
			out.alt_starts.push_back(static_cast<uint32_t>(out.elems.size()));
			for (const GElem &e : s) {
				if (e.kind == GElemKind::Rep && e.max == 0u)
					continue; /* matches only the empty string */
				out.elems.push_back(e);
			}
			out.elems.push_back(GElem{});
		}
	}
	out.alt_begin[nr] = static_cast<uint32_t>(out.alt_starts.size());

	/* Until patterns: KMP automata + "first byte excluded" fast-path set. */
	std::unordered_map<ByteSet, uint32_t, ByteSetHash> ids;
	for (uint32_t i = 0; i < out.sets.size(); i++)
		ids.emplace(out.sets[i], i);
	for (const std::string &p : patterns_) {
		if (p.empty() || p.size() > 255u) {
			set_err(err, "grammar until-pattern must be 1..255 bytes");
			return -EINVAL;
		}
		Grammar::UntilPattern up;
		up.pat = p;
		const size_t m = p.size();
		std::vector<size_t> pi(m, 0u);
		for (size_t i = 1, k = 0; i < m; i++) {
			while (k > 0 && p[i] != p[k])
				k = pi[k - 1];
			if (p[i] == p[k])
				k++;
			pi[i] = k;
		}
		up.dfa.assign(m * 256u, 0u);
		for (size_t k = 0; k < m; k++) {
			for (unsigned c = 0; c < 256u; c++) {
				uint16_t nk;
				if (static_cast<unsigned char>(p[k]) == c)
					nk = static_cast<uint16_t>(k + 1u);
				else
					nk = (k == 0u) ? 0u : up.dfa[pi[k - 1] * 256u + c];
				up.dfa[k * 256u + c] = nk;
			}
		}
		const ByteSet excl = ByteSet::of(static_cast<uint8_t>(p[0])).complement();
		auto it = ids.find(excl);
		if (it == ids.end()) {
			it = ids.emplace(excl, static_cast<uint32_t>(out.sets.size())).first;
			out.sets.push_back(excl);
		}
		up.first_excl_set = it->second;
		out.patterns.push_back(std::move(up));
	}

	/* Nullable rules (fixed point). */
	out.nullable.assign(nr, 0u);
	auto elem_nullable = [&](const GElem &e) {
		return (e.kind == GElemKind::Rep && e.min == 0u) ||
		       (e.kind == GElemKind::Ref && out.nullable[e.arg]);
	};
	for (bool changed = true; changed;) {
		changed = false;
		for (size_t r = 0; r < nr; r++) {
			if (out.nullable[r])
				continue;
			for (uint32_t a = out.alt_begin[r]; a < out.alt_begin[r + 1u]; a++) {
				bool all = true;
				for (uint32_t p = out.alt_starts[a]; out.elems[p].kind != GElemKind::End; p++) {
					if (!elem_nullable(out.elems[p])) {
						all = false;
						break;
					}
				}
				if (all) {
					out.nullable[r] = 1u;
					changed = true;
					break;
				}
			}
		}
	}

	/* Left-call graph: r -> s when s can be entered before r consumes a byte. Must be acyclic. */
	std::vector<std::vector<uint32_t>> left(nr);
	for (size_t r = 0; r < nr; r++) {
		for (uint32_t a = out.alt_begin[r]; a < out.alt_begin[r + 1u]; a++) {
			for (uint32_t p = out.alt_starts[a]; out.elems[p].kind != GElemKind::End; p++) {
				const GElem &e = out.elems[p];
				if (e.kind == GElemKind::Ref)
					left[r].push_back(e.arg);
				if (!elem_nullable(e))
					break;
			}
		}
	}
	std::vector<uint8_t> color(nr, 0u);
	std::vector<uint32_t> order; /* left-call postorder */
	order.reserve(nr);
	std::vector<std::pair<uint32_t, size_t>> st;
	for (size_t s0 = 0; s0 < nr; s0++) {
		if (color[s0] != 0u)
			continue;
		st.emplace_back(static_cast<uint32_t>(s0), 0u);
		color[s0] = 1u;
		while (!st.empty()) {
			auto &[r, idx] = st.back();
			if (idx < left[r].size()) {
				const uint32_t s = left[r][idx++];
				if (color[s] == 1u) {
					set_err(err, "grammar is left-recursive");
					return -EINVAL;
				}
				if (color[s] == 0u) {
					color[s] = 1u;
					st.emplace_back(s, 0u);
				}
			} else {
				color[r] = 2u;
				order.push_back(r);
				st.pop_back();
			}
		}
	}

	/*
	 * Parse-state fan-out bound: how many matcher states one position can expand to
	 * before the next byte (alternatives entered through nullable prefixes, Rep tops
	 * counted and passed through when nullable). A grammar whose bound exceeds the
	 * matcher's per-state cap could only be matched inexactly, so it is rejected
	 * here rather than failing on the first token at decode time.
	 */
	static constexpr uint64_t kSat = uint64_t{1} << 32;
	auto sat_add = [](uint64_t a, uint64_t b) { return std::min<uint64_t>(a + b, kSat); };
	std::vector<uint64_t> rule_fan(nr, 0u);
	for (uint32_t r : order) { /* left-call postorder: callees first */
		uint64_t f = 0u;
		for (uint32_t a = out.alt_begin[r]; a < out.alt_begin[r + 1u]; a++) {
			for (uint32_t p = out.alt_starts[a]; out.elems[p].kind != GElemKind::End; p++) {
				const GElem &e = out.elems[p];
				if (e.kind == GElemKind::Ref) {
					f = sat_add(f, rule_fan[e.arg]);
					if (!out.nullable[e.arg])
						break;
				} else {
					f = sat_add(f, 1u);
					if (!(e.kind == GElemKind::Rep && e.min == 0u))
						break;
				}
			}
		}
		rule_fan[r] = f;
	}
	uint64_t worst = 0u;
	std::vector<uint64_t> pos_fan(out.elems.size(), 0u);
	for (size_t p = out.elems.size(); p-- > 0;) {
		const GElem &e = out.elems[p];
		uint64_t f = 0u;
		if (e.kind == GElemKind::Ref)
			f = sat_add(rule_fan[e.arg], out.nullable[e.arg] ? pos_fan[p + 1u] : 0u);
		else if (e.kind == GElemKind::Rep && e.min == 0u)
			f = sat_add(1u, pos_fan[p + 1u]);
		else if (e.kind != GElemKind::End)
			f = 1u;
		pos_fan[p] = f;
		worst = std::max(worst, f);
	}
	if (worst > kMaxTopsPerState) {
		set_err(err, "grammar is too ambiguous: up to " + std::to_string(worst) +
				     " parse states per step (limit " + std::to_string(kMaxTopsPerState) +
				     "); reduce anyOf branches or optional properties");
		return -ENOTSUP;
	}
	if (!union_rules_.empty()) {
		/*
		 * Union branches are alive together until their bytes tell them apart, so the
		 * fan-outs at their entry positions add up: for each branch, the worst position
		 * of the branch rule itself (after following $ref wrapper rules), or a nested
		 * union's own entry fan-out. Deeper positions are reached only once the branches
		 * have diverged; a state that still overflows there fails safe at decode time.
		 */
		std::vector<uint8_t> is_union(nr, 0u);
		for (uint32_t u : union_rules_)
			if (u < nr)
				is_union[u] = 1u;
		/* Union sums are memoized; union-in-union nesting at entry positions is acyclic (no left recursion). */
		std::vector<uint64_t> usum(nr, UINT64_MAX);
		auto union_sum = [&](auto &&self, uint32_t u, int depth) -> uint64_t {
			if (usum[u] != UINT64_MAX)
				return usum[u];
			if (depth > 64)
				return kSat;
			/* A branch's entry fan-out: its own rule positions (after $ref wrappers), or a nested union's sum. */
			auto entry_fan = [&](uint32_t b) {
				for (int hops = 0; hops < 64 && !is_union[b]; hops++) {
					if (out.alt_begin[b + 1u] - out.alt_begin[b] != 1u)
						break;
					const uint32_t p = out.alt_starts[out.alt_begin[b]];
					if (out.elems[p].kind != GElemKind::Ref || out.elems[p + 1u].kind != GElemKind::End)
						break;
					b = out.elems[p].arg;
				}
				if (is_union[b])
					return self(self, b, depth + 1);
				uint64_t f = rule_fan[b];
				for (uint32_t a = out.alt_begin[b]; a < out.alt_begin[b + 1u]; a++)
					for (uint32_t p = out.alt_starts[a]; out.elems[p].kind != GElemKind::End; p++)
						f = std::max(f, pos_fan[p]);
				return f;
			};
			uint64_t sum = 0u;
			for (uint32_t a = out.alt_begin[u]; a < out.alt_begin[u + 1u]; a++) {
				const uint32_t p = out.alt_starts[a];
				const bool single_ref = out.elems[p].kind == GElemKind::Ref && out.elems[p + 1u].kind == GElemKind::End;
				sum = sat_add(sum, single_ref ? entry_fan(out.elems[p].arg) : pos_fan[p]);
			}
			usum[u] = sum;
			return sum;
		};
		for (uint32_t u : union_rules_) {
			if (u >= nr)
				continue;
			const uint64_t sum = union_sum(union_sum, u, 0);
			if (sum > kMaxTopsPerState) {
				set_err(err, "grammar is too ambiguous: anyOf branches can need up to " + std::to_string(sum) +
						     " parse states per step together (limit " + std::to_string(kMaxTopsPerState) +
						     "); reduce anyOf branches or optional properties");
				return -ENOTSUP;
			}
		}
	}
	return 0;
}

/* ------------------------------------------------------------------------ */
/* TokenTrie                                                                */
/* ------------------------------------------------------------------------ */

std::shared_ptr<const TokenTrie> TokenTrie::build(const std::vector<std::string> &texts,
						  const std::vector<uint8_t> &excluded,
						  const std::vector<int32_t> &eos_ids)
{
	auto t = std::make_shared<TokenTrie>();
	t->vocab_size_ = static_cast<uint32_t>(texts.size());
	t->tok_text_   = texts;
	t->included_.assign(texts.size(), 0u);
	for (int32_t e : eos_ids) {
		if (e >= 0 && static_cast<size_t>(e) < texts.size())
			t->eos_ids_.push_back(e);
	}
	std::sort(t->eos_ids_.begin(), t->eos_ids_.end());
	t->eos_ids_.erase(std::unique(t->eos_ids_.begin(), t->eos_ids_.end()), t->eos_ids_.end());

	std::vector<int32_t> ids;
	ids.reserve(texts.size());
	for (size_t i = 0; i < texts.size(); i++) {
		if (texts[i].empty() || (i < excluded.size() && excluded[i]))
			continue;
		if (std::binary_search(t->eos_ids_.begin(), t->eos_ids_.end(), static_cast<int32_t>(i)))
			continue;
		t->included_[i] = 1u;
		ids.push_back(static_cast<int32_t>(i));
		t->max_len_ = std::max(t->max_len_, texts[i].size());
	}
	std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
		const int c = texts[static_cast<size_t>(a)].compare(texts[static_cast<size_t>(b)]);
		return c != 0 ? c < 0 : a < b;
	});

	t->nodes_.reserve(ids.size() * 2u + 1u);
	t->node_toks_.reserve(ids.size());
	struct Group {
		size_t  lo, hi;
		uint8_t b;
	};
	/* Recursive construction over the sorted id range sharing a prefix of length depth. */
	auto build_node = [&](auto &&self, size_t lo, size_t hi, size_t depth) -> uint32_t {
		const uint32_t idx = static_cast<uint32_t>(t->nodes_.size());
		t->nodes_.emplace_back();
		size_t i = lo;
		const uint32_t tok_begin = static_cast<uint32_t>(t->node_toks_.size());
		while (i < hi && texts[static_cast<size_t>(ids[i])].size() == depth)
			t->node_toks_.push_back(ids[i++]);
		const size_t n_toks = t->node_toks_.size() - tok_begin;
		std::vector<Group> groups;
		while (i < hi) {
			const uint8_t b = static_cast<uint8_t>(texts[static_cast<size_t>(ids[i])][depth]);
			size_t j = i + 1u;
			while (j < hi && static_cast<uint8_t>(texts[static_cast<size_t>(ids[j])][depth]) == b)
				j++;
			groups.push_back(Group{i, j, b});
			i = j;
		}
		const uint32_t edge_begin = static_cast<uint32_t>(t->edge_byte_.size());
		t->edge_byte_.resize(t->edge_byte_.size() + groups.size());
		t->edge_child_.resize(t->edge_child_.size() + groups.size());
		for (size_t g = 0; g < groups.size(); g++) {
			const uint32_t child = self(self, groups[g].lo, groups[g].hi, depth + 1u);
			t->edge_byte_[edge_begin + g]  = groups[g].b;
			t->edge_child_[edge_begin + g] = child;
		}
		Node &n      = t->nodes_[idx];
		n.edge_begin = edge_begin;
		n.n_edges    = static_cast<uint16_t>(groups.size());
		n.tok_begin  = tok_begin;
		n.n_toks     = static_cast<uint16_t>(std::min<size_t>(n_toks, 0xFFFFu));
		return idx;
	};
	build_node(build_node, 0u, ids.size(), 0u);
	return t;
}

std::shared_ptr<const TokenTrie> TokenTrie::build(const Tokenizer &tok)
{
	const uint32_t n = tok.vocab_size();
	std::vector<std::string> texts(n);
	std::vector<uint8_t> excluded(n, 0u);
	for (uint32_t i = 0; i < n; i++) {
		texts[i] = tok.decode_token(static_cast<int32_t>(i));
		if (tok.is_control_token(static_cast<int32_t>(i)))
			excluded[i] = 1u;
	}
	return build(texts, excluded, tok.eos_token_ids());
}

std::string_view TokenTrie::token_text(int32_t id) const
{
	if (id < 0 || static_cast<uint32_t>(id) >= vocab_size_)
		return {};
	return tok_text_[static_cast<size_t>(id)];
}

bool TokenTrie::is_eos(int32_t id) const
{
	return std::binary_search(eos_ids_.begin(), eos_ids_.end(), id);
}

std::shared_ptr<const TokenTrie::SetTable> TokenTrie::set_table(const ByteSet &s) const
{
	std::lock_guard<std::mutex> lk(cache_mu_);
	auto it = cache_.find(s);
	if (it != cache_.end())
		return it->second;

	auto tbl = std::make_shared<SetTable>();
	tbl->allin.assign(mask_words(), 0u);
	std::vector<uint32_t> stack;
	stack.push_back(0u);
	while (!stack.empty()) {
		const uint32_t ni = stack.back();
		stack.pop_back();
		const Node &n = nodes_[ni];
		for (uint32_t k = 0; k < n.n_toks; k++) {
			const int32_t id = node_toks_[n.tok_begin + k];
			tbl->allin[static_cast<size_t>(id) >> 6] |= uint64_t{1} << (static_cast<uint32_t>(id) & 63u);
		}
		for (uint32_t e = n.edge_begin; e < n.edge_begin + n.n_edges; e++) {
			if (s.test(edge_byte_[e])) {
				stack.push_back(edge_child_[e]);
			} else {
				tbl->exit_node.push_back(edge_child_[e]);
				tbl->exit_byte.push_back(edge_byte_[e]);
			}
		}
	}
	cache_.emplace(s, tbl);
	return tbl;
}

/* ------------------------------------------------------------------------ */
/* GrammarMatcher                                                           */
/* ------------------------------------------------------------------------ */

GrammarMatcher::GrammarMatcher(std::shared_ptr<const Grammar> g) : g_(std::move(g))
{
	arena_.reserve(4096u);
	tops_.reserve(64u);
	buf_.reserve(4096u);
	next_tops_.reserve(64u);
	reset();
}

void GrammarMatcher::reset()
{
	arena_.clear();
	tops_.clear();
	accept_ = false;
	fast_node_ = kNone;
	overflow_  = false;
	const Grammar &g = *g_;
	for (uint32_t a = g.alt_begin[g.root]; a < g.alt_begin[g.root + 1u]; a++)
		expand(g.alt_starts[a], kNone, -1, tops_, 0u, accept_, 0u);
}

uint32_t GrammarMatcher::new_node(uint32_t pos, uint32_t parent, uint32_t count)
{
	arena_.push_back(Node{pos, parent, count});
	return static_cast<uint32_t>(arena_.size() - 1u);
}

bool GrammarMatcher::same_chain(uint32_t a, uint32_t b) const
{
	while (a != b) {
		if (a == kNone || b == kNone)
			return false;
		const Node &na = arena_[a];
		const Node &nb = arena_[b];
		if (na.pos != nb.pos || na.count != nb.count)
			return false;
		a = na.parent;
		b = nb.parent;
	}
	return true;
}

void GrammarMatcher::add_top(std::vector<uint32_t> &out, size_t seg, uint32_t pos, uint32_t parent, uint32_t count)
{
	for (size_t i = seg; i < out.size(); i++) {
		const Node &t = arena_[out[i]];
		if (t.pos == pos && t.count == count && same_chain(t.parent, parent))
			return;
	}
	if (out.size() - seg >= kMaxTopsPerState) {
		overflow_ = true; /* state no longer exact: the constraint fails safe (EOS only) */
		return;
	}
	out.push_back(new_node(pos, parent, count));
}

void GrammarMatcher::add_existing_top(std::vector<uint32_t> &out, size_t seg, uint32_t node)
{
	const Node n = arena_[node];
	for (size_t i = seg; i < out.size(); i++) {
		if (out[i] == node)
			return;
		const Node &t = arena_[out[i]];
		if (t.pos == n.pos && t.count == n.count && same_chain(t.parent, n.parent))
			return;
	}
	if (out.size() - seg >= kMaxTopsPerState) {
		overflow_ = true;
		return;
	}
	out.push_back(node);
}

namespace {

inline uint32_t rep_next_count(const GElem &e, uint32_t count)
{
	const uint32_t nc = count + 1u;
	if (e.max == kGrammarRepInf && nc > e.min)
		return count >= e.min ? count : e.min;
	return nc;
}

} /* namespace */

void GrammarMatcher::expand(uint32_t pos, uint32_t parent, int c, std::vector<uint32_t> &out, size_t seg,
			    bool &accept, uint32_t depth)
{
	if (depth > kMaxExpandDepth) {
		overflow_ = true;
		return;
	}
	const Grammar &g = *g_;
	for (;;) {
		const GElem &e = g.elems[pos];
		switch (e.kind) {
		case GElemKind::End: {
			if (parent == kNone) {
				if (c < 0)
					accept = true;
				return;
			}
			const Node n = arena_[parent];
			pos    = n.pos;
			parent = n.parent;
			continue;
		}
		case GElemKind::Chars:
			if (c < 0)
				add_top(out, seg, pos, parent, 0u);
			else if (g.sets[e.arg].test(static_cast<uint8_t>(c)))
				expand(pos + 1u, parent, -1, out, seg, accept, depth + 1u);
			return;
		case GElemKind::Rep:
			if (c < 0) {
				add_top(out, seg, pos, parent, 0u);
				return;
			}
			if (g.sets[e.arg].test(static_cast<uint8_t>(c))) {
				const uint32_t nc = rep_next_count(e, 0u);
				if (nc <= e.max)
					add_top(out, seg, pos, parent, nc);
			}
			if (e.min == 0u) {
				pos++;
				continue;
			}
			return;
		case GElemKind::Until: {
			if (c < 0) {
				add_top(out, seg, pos, parent, 0u);
				return;
			}
			const Grammar::UntilPattern &up = g.patterns[e.arg];
			const uint16_t k = up.dfa[static_cast<uint8_t>(c)];
			if (k == up.pat.size())
				expand(pos + 1u, parent, -1, out, seg, accept, depth + 1u);
			else
				add_top(out, seg, pos, parent, k);
			return;
		}
		case GElemKind::Ref: {
			const uint32_t ret = (g.elems[pos + 1u].kind == GElemKind::End) ? parent
											: new_node(pos + 1u, parent, 0u);
			for (uint32_t a = g.alt_begin[e.arg]; a < g.alt_begin[e.arg + 1u]; a++)
				expand(g.alt_starts[a], ret, c, out, seg, accept, depth + 1u);
			return;
		}
		}
		return;
	}
}

void GrammarMatcher::step_top(uint32_t node, uint8_t c, std::vector<uint32_t> &out, size_t seg, bool &accept)
{
	const Node n = arena_[node];
	const Grammar &g = *g_;
	const GElem &e = g.elems[n.pos];
	switch (e.kind) {
	case GElemKind::Chars:
		if (g.sets[e.arg].test(c))
			expand(n.pos + 1u, n.parent, -1, out, seg, accept, 0u);
		return;
	case GElemKind::Rep:
		if (n.count < e.max && g.sets[e.arg].test(c)) {
			const uint32_t nc = rep_next_count(e, n.count);
			if (nc == n.count)
				add_existing_top(out, seg, node);
			else
				add_top(out, seg, n.pos, n.parent, nc);
		}
		if (n.count >= e.min)
			expand(n.pos + 1u, n.parent, c, out, seg, accept, 0u);
		return;
	case GElemKind::Until: {
		const Grammar::UntilPattern &up = g.patterns[e.arg];
		const uint16_t k = up.dfa[static_cast<size_t>(n.count) * 256u + c];
		if (k == up.pat.size())
			expand(n.pos + 1u, n.parent, -1, out, seg, accept, 0u);
		else if (k == n.count)
			add_existing_top(out, seg, node);
		else
			add_top(out, seg, n.pos, n.parent, k);
		return;
	}
	default:
		return;
	}
}

bool GrammarMatcher::nullable_to_end(uint32_t pos, uint32_t parent) const
{
	const Grammar &g = *g_;
	for (;;) {
		const GElem &e = g.elems[pos];
		switch (e.kind) {
		case GElemKind::End:
			if (parent == kNone)
				return true;
			pos    = arena_[parent].pos;
			parent = arena_[parent].parent;
			continue;
		case GElemKind::Rep:
			if (e.min != 0u)
				return false;
			pos++;
			continue;
		case GElemKind::Ref:
			if (!g.nullable[e.arg])
				return false;
			pos++;
			continue;
		default:
			return false;
		}
	}
}

bool GrammarMatcher::can_end() const
{
	if (accept_)
		return true;
	const Grammar &g = *g_;
	for (uint32_t t : tops_) {
		const Node &n = arena_[t];
		const GElem &e = g.elems[n.pos];
		if (e.kind == GElemKind::Rep && n.count >= e.min && nullable_to_end(n.pos + 1u, n.parent))
			return true;
	}
	return false;
}

bool GrammarMatcher::advance(std::string_view bytes)
{
	if (bytes.empty())
		return true;
	const size_t mark = arena_.size();
	std::vector<uint32_t> &cur = buf_;
	cur.assign(tops_.begin(), tops_.end());
	bool acc = false;
	for (char ch : bytes) {
		next_tops_.clear();
		acc = false;
		for (uint32_t t : cur)
			step_top(t, static_cast<uint8_t>(ch), next_tops_, 0u, acc);
		if (next_tops_.empty() && !acc) {
			arena_.resize(mark);
			buf_.clear();
			return false;
		}
		cur.assign(next_tops_.begin(), next_tops_.end());
	}
	tops_.assign(cur.begin(), cur.end());
	accept_ = acc;
	buf_.clear();
	maybe_compact();
	return true;
}

bool GrammarMatcher::accepts_prefix(std::string_view bytes)
{
	const size_t mark = arena_.size();
	std::vector<uint32_t> cur(tops_.begin(), tops_.end());
	std::vector<uint32_t> nxt;
	bool acc = accept_;
	for (char ch : bytes) {
		nxt.clear();
		acc = false;
		for (uint32_t t : cur)
			step_top(t, static_cast<uint8_t>(ch), nxt, 0u, acc);
		if (nxt.empty() && !acc) {
			arena_.resize(mark);
			return false;
		}
		cur.swap(nxt);
	}
	arena_.resize(mark);
	return true;
}

void GrammarMatcher::maybe_compact()
{
	if (arena_.size() < kCompactThreshold)
		return;
	remap_.assign(arena_.size(), kNone);
	compact_arena_.clear();
	std::vector<uint32_t> &chain = next_tops_;
	for (uint32_t &t : tops_) {
		chain.clear();
		uint32_t cur = t;
		while (cur != kNone && remap_[cur] == kNone) {
			chain.push_back(cur);
			cur = arena_[cur].parent;
		}
		for (size_t i = chain.size(); i-- > 0;) {
			const Node &n = arena_[chain[i]];
			const uint32_t np = (n.parent == kNone) ? kNone : remap_[n.parent];
			remap_[chain[i]] = static_cast<uint32_t>(compact_arena_.size());
			compact_arena_.push_back(Node{n.pos, np, n.count});
		}
		t = remap_[t];
	}
	chain.clear();
	arena_.swap(compact_arena_);
	fast_node_ = kNone;
}

void GrammarMatcher::mark_tokens(uint32_t tnode)
{
	const TokenTrie::Node &n = trie_->node(tnode);
	for (uint32_t k = 0; k < n.n_toks; k++) {
		const uint32_t id = static_cast<uint32_t>(trie_->node_token(n.tok_begin + k));
		mask_[id >> 6] |= uint64_t{1} << (id & 63u);
	}
}

void GrammarMatcher::dfs(uint32_t tnode, size_t tb, size_t te)
{
	const TokenTrie::Node &n = trie_->node(tnode);
	const uint32_t e_end = n.edge_begin + n.n_edges;
	for (uint32_t ei = n.edge_begin; ei < e_end; ei++) {
		const uint8_t  b     = trie_->edge_byte(ei);
		const uint32_t child = trie_->edge_child(ei);
		const size_t mark = arena_.size();
		const size_t nb   = buf_.size();
		bool acc = false;
		for (size_t i = tb; i < te; i++)
			step_top(buf_[i], b, buf_, nb, acc);
		const size_t ne = buf_.size();
		if (ne > nb || acc) {
			mark_tokens(child);
			if (ne > nb && trie_->node(child).n_edges > 0u)
				dfs(child, nb, ne);
		}
		buf_.resize(nb);
		arena_.resize(mark);
	}
}

bool GrammarMatcher::fast_path_ok(uint32_t top, const ByteSet &s)
{
	/* Exact only if no byte of s can also be consumed by what follows the repetition. */
	if (top == fast_node_)
		return fast_ok_;
	const Node n = arena_[top];
	const size_t mark = arena_.size();
	bool ok = true;
	for (unsigned c = 0; c < 256u && ok; c++) {
		if (!s.test(static_cast<uint8_t>(c)))
			continue;
		const size_t nb = buf_.size();
		bool acc = false;
		expand(n.pos + 1u, n.parent, static_cast<int>(c), buf_, nb, acc, 0u);
		if (buf_.size() > nb)
			ok = false;
		buf_.resize(nb);
		arena_.resize(mark);
	}
	fast_node_ = top;
	fast_ok_   = ok;
	return ok;
}

void GrammarMatcher::fill_token_mask(const TokenTrie &trie,
				     const std::vector<std::shared_ptr<const TokenTrie::SetTable>> &set_tables,
				     uint64_t *mask)
{
	const uint32_t words = trie.mask_words();
	std::memset(mask, 0, static_cast<size_t>(words) * sizeof(uint64_t));
	mask_ = mask;
	trie_ = &trie;
	const size_t mark = arena_.size();
	buf_.clear();

	if (tops_.size() == 1u) {
		const uint32_t top = tops_[0];
		const Node n = arena_[top];
		const GElem &e = g_->elems[n.pos];
		const TokenTrie::SetTable *tbl = nullptr;
		uint32_t set = UINT32_MAX;
		if (e.kind == GElemKind::Rep && e.max == kGrammarRepInf && n.count >= e.min) {
			set = e.arg;
			if (set < set_tables.size() && set_tables[set] && !fast_path_ok(top, g_->sets[set]))
				set = UINT32_MAX;
		} else if (e.kind == GElemKind::Until && n.count == 0u) {
			set = g_->patterns[e.arg].first_excl_set;
		}
		if (set < set_tables.size())
			tbl = set_tables[set].get();
		if (tbl) {
			for (uint32_t w = 0; w < words; w++)
				mask[w] |= tbl->allin[w];
			for (size_t i = 0; i < tbl->exit_node.size(); i++) {
				const uint32_t child = tbl->exit_node[i];
				bool acc = false;
				step_top(top, tbl->exit_byte[i], buf_, 0u, acc);
				const size_t ne = buf_.size();
				if (ne > 0u || acc) {
					mark_tokens(child);
					if (ne > 0u && trie.node(child).n_edges > 0u)
						dfs(child, 0u, ne);
				}
				buf_.clear();
				arena_.resize(mark);
			}
			mask_ = nullptr;
			trie_ = nullptr;
			return;
		}
	}

	buf_.assign(tops_.begin(), tops_.end());
	dfs(0u, 0u, buf_.size());
	buf_.clear();
	arena_.resize(mark);
	mask_ = nullptr;
	trie_ = nullptr;
}

/* ------------------------------------------------------------------------ */
/* JsonSchemaCompiler                                                       */
/* ------------------------------------------------------------------------ */

namespace {

bool is_annotation_key(const std::string &k)
{
	static const std::set<std::string> kAnn = {
		"title", "description", "examples", "default", "$schema", "$id", "$anchor", "$comment",
		"deprecated", "readOnly", "writeOnly", "format", "contentMediaType", "contentEncoding",
		"contentSchema", "$defs", "definitions", "discriminator", "example", "strict", "$ref",
	};
	return kAnn.count(k) != 0u || (k.size() > 2u && k[0] == 'x' && k[1] == '-');
}

bool is_unsupported_key(const std::string &k, const JsonValue &v)
{
	static const std::set<std::string> kUnsupported = {
		"pattern", "patternProperties", "multipleOf", "not", "if", "then", "else", "contains",
		"minContains", "maxContains", "dependentRequired", "dependentSchemas", "dependencies",
		"propertyNames", "unevaluatedItems", "$dynamicRef", "$recursiveRef", "maxProperties",
	};
	if (kUnsupported.count(k) != 0u)
		return true;
	if (k == "uniqueItems")
		return v.as_bool(false);
	if (k == "minProperties")
		return v.as_int(0) > 0;
	if (k == "unevaluatedProperties")
		return v.is_object();
	return false;
}

std::string escape_json_string(std::string_view s)
{
	std::string out;
	json_append_escaped(out, s);
	return out;
}

std::string repeat_char(char c, size_t n) { return std::string(n, c); }

/* Digit-pattern sequences for equal-length decimal strings x <= y. */
void same_len_range(GrammarBuilder &b, const std::string &x, const std::string &y,
		    GrammarBuilder::Seq prefix, std::vector<GrammarBuilder::Seq> &out)
{
	const size_t n = x.size();
	if (n == 0u) {
		out.push_back(std::move(prefix));
		return;
	}
	if (x == y) {
		b.append_literal(prefix, x);
		out.push_back(std::move(prefix));
		return;
	}
	if (n == 1u) {
		prefix.push_back(b.chars(range_set(static_cast<uint8_t>(x[0]), static_cast<uint8_t>(y[0]))));
		out.push_back(std::move(prefix));
		return;
	}
	if (x[0] == y[0]) {
		prefix.push_back(b.byte(static_cast<uint8_t>(x[0])));
		same_len_range(b, x.substr(1), y.substr(1), std::move(prefix), out);
		return;
	}
	const std::string xr = x.substr(1), yr = y.substr(1);
	const bool x_min = xr.find_first_not_of('0') == std::string::npos;
	const bool y_max = yr.find_first_not_of('9') == std::string::npos;
	char lo_d = x[0], hi_d = y[0];
	if (!x_min) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte(static_cast<uint8_t>(x[0])));
		same_len_range(b, xr, repeat_char('9', n - 1u), std::move(p), out);
		lo_d = static_cast<char>(x[0] + 1);
	}
	if (!y_max)
		hi_d = static_cast<char>(y[0] - 1);
	if (lo_d <= hi_d) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.chars(range_set(static_cast<uint8_t>(lo_d), static_cast<uint8_t>(hi_d))));
		p.push_back(b.rep(digit_set(), static_cast<uint32_t>(n - 1u), static_cast<uint32_t>(n - 1u)));
		out.push_back(std::move(p));
	}
	if (!y_max) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte(static_cast<uint8_t>(y[0])));
		same_len_range(b, repeat_char('0', n - 1u), yr, std::move(p), out);
	}
}

constexpr uint64_t kMaxIntMagnitude = 9999999999999999ull; /* 16 digits */

/* Non-negative integer range [a, b] as digit-pattern sequences prefixed by prefix. */
void nonneg_range(GrammarBuilder &b, uint64_t a, uint64_t hi, const GrammarBuilder::Seq &prefix,
		  std::vector<GrammarBuilder::Seq> &out)
{
	hi = std::min(hi, kMaxIntMagnitude);
	if (a > hi)
		return;
	if (a == 0u) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte('0'));
		out.push_back(std::move(p));
		if (hi == 0u)
			return;
		a = 1u;
	}
	const size_t la = std::to_string(a).size(), lb = std::to_string(hi).size();
	uint64_t pow10 = 1u;
	for (size_t i = 1; i < la; i++)
		pow10 *= 10u;
	for (size_t len = la; len <= lb; len++, pow10 *= 10u) {
		const uint64_t lo_l = std::max(a, pow10);
		const uint64_t hi_l = std::min(hi, pow10 * 10u - 1u);
		if (lo_l > hi_l)
			continue;
		same_len_range(b, std::to_string(lo_l), std::to_string(hi_l), prefix, out);
	}
}

/* Signed integer range; lo/hi optional (nullptr flags = unbounded). */
void int_range(GrammarBuilder &b, bool has_lo, int64_t lo, bool has_hi, int64_t hi,
	       std::vector<GrammarBuilder::Seq> &out)
{
	if (!has_hi || hi >= 0) {
		const uint64_t a = (has_lo && lo > 0) ? static_cast<uint64_t>(lo) : 0u;
		nonneg_range(b, a, has_hi ? static_cast<uint64_t>(hi) : kMaxIntMagnitude, {}, out);
	}
	if (!has_lo || lo < 0) {
		const uint64_t m_lo = (has_hi && hi < 0) ? static_cast<uint64_t>(-(hi + 1)) + 1u : 1u;
		const uint64_t m_hi = has_lo ? static_cast<uint64_t>(-(lo + 1)) + 1u : kMaxIntMagnitude;
		GrammarBuilder::Seq neg;
		neg.push_back(b.byte('-'));
		nonneg_range(b, m_lo, m_hi, neg, out);
	}
}

bool json_number_to_i64(const JsonValue &v, bool ceil_mode, int64_t &out)
{
	if (v.is_int()) {
		if (v.as_int() > 9000000000000000ll || v.as_int() < -9000000000000000ll)
			return false;
		out = v.as_int();
		return true;
	}
	if (!v.is_number())
		return false;
	const double d = ceil_mode ? std::ceil(v.as_double()) : std::floor(v.as_double());
	if (!std::isfinite(d) || std::fabs(d) > 9.0e15)
		return false;
	out = static_cast<int64_t>(d);
	return true;
}

} /* namespace */

int JsonSchemaCompiler::fail(int rc, const std::string &msg)
{
	if (err_.empty()) {
		err_    = msg;
		err_rc_ = rc;
	}
	return rc;
}

const JsonValue *JsonSchemaCompiler::lookup_pointer(const std::string &ref)
{
	if (ref.empty() || ref[0] != '#') {
		fail(-ENOTSUP, "unsupported $ref '" + ref + "' (only local '#/...' references are supported)");
		return nullptr;
	}
	const JsonValue *cur = &root_;
	size_t pos = 1u;
	if (pos < ref.size() && ref[pos] != '/') {
		fail(-ENOTSUP, "unsupported $ref '" + ref + "'");
		return nullptr;
	}
	while (pos < ref.size()) {
		pos++; /* skip '/' */
		size_t next = ref.find('/', pos);
		std::string tok = ref.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
		std::string un;
		for (size_t i = 0; i < tok.size(); i++) {
			if (tok[i] == '~' && i + 1u < tok.size() && (tok[i + 1u] == '0' || tok[i + 1u] == '1')) {
				un.push_back(tok[i + 1u] == '0' ? '~' : '/');
				i++;
			} else {
				un.push_back(tok[i]);
			}
		}
		if (cur->is_object()) {
			cur = cur->find(un);
		} else if (cur->is_array()) {
			char *ep = nullptr;
			const unsigned long idx = std::strtoul(un.c_str(), &ep, 10);
			cur = (!un.empty() && ep && *ep == '\0' && idx < cur->as_array().size())
				      ? &cur->as_array()[idx]
				      : nullptr;
		} else {
			cur = nullptr;
		}
		if (!cur) {
			fail(-EINVAL, "unresolvable $ref '" + ref + "'");
			return nullptr;
		}
		if (next == std::string::npos)
			break;
		pos = next;
	}
	return cur;
}

const JsonValue *JsonSchemaCompiler::resolve(const JsonValue &schema)
{
	const JsonValue *cur = &schema;
	for (int hops = 0; hops < 64; hops++) {
		if (!cur->is_object())
			return cur;
		const JsonValue *r = cur->find("$ref");
		if (!r)
			return cur;
		if (!r->is_string()) {
			fail(-EINVAL, "$ref must be a string");
			return nullptr;
		}
		for (const std::string *k : cur->ordered_keys()) {
			if (!is_annotation_key(*k))
				return cur; /* $ref with assertion siblings: caller merges */
		}
		cur = lookup_pointer(r->as_string());
		if (!cur)
			return nullptr;
	}
	fail(-EINVAL, "$ref chain too deep");
	return nullptr;
}

int JsonSchemaCompiler::compile(const JsonValue &schema, uint32_t &out_rule)
{
	if (++depth_ > 96u) {
		depth_--;
		return fail(-EINVAL, "JSON schema nesting too deep");
	}
	const int rc = compile_inner(schema, out_rule);
	depth_--;
	if (rc == 0 && b_.over_budget())
		return fail(-E2BIG, "JSON schema grammar exceeds size limits");
	return rc;
}

int JsonSchemaCompiler::compile_literals(const std::vector<const JsonValue *> &vals, uint32_t &out_rule)
{
	if (vals.empty())
		return fail(-EINVAL, "'enum' must not be empty");
	/* Shortest round-trip number spelling (0.1, not 0.10000000000000001); prefix-shared alternatives. */
	JsonDumpsOptions compact;
	compact.compact = true;
	std::vector<std::string> lits;
	lits.reserve(vals.size());
	for (const JsonValue *v : vals)
		lits.push_back(json_dumps_python(*v, compact));
	out_rule = b_.literal_set_rule(std::move(lits));
	return 0;
}

namespace {

std::vector<std::string> schema_types(const JsonValue &t)
{
	std::vector<std::string> out;
	if (t.is_string())
		out.push_back(t.as_string());
	else if (t.is_array())
		for (const JsonValue &x : t.as_array())
			if (x.is_string())
				out.push_back(x.as_string());
	return out;
}

bool is_lower_bound_key(const std::string &k)
{
	return k == "minimum" || k == "exclusiveMinimum" || k == "minLength" || k == "minItems";
}

bool is_upper_bound_key(const std::string &k)
{
	return k == "maximum" || k == "exclusiveMaximum" || k == "maxLength" || k == "maxItems";
}

bool json_value_has_type(const JsonValue &v, const std::vector<std::string> &types)
{
	for (const std::string &t : types) {
		if ((t == "string" && v.is_string()) || (t == "boolean" && v.is_bool()) || (t == "null" && v.is_null()) ||
		    (t == "object" && v.is_object()) || (t == "array" && v.is_array()) || (t == "number" && v.is_number()) ||
		    (t == "integer" && v.is_number() && (v.is_int() || std::floor(v.as_double()) == v.as_double())))
			return true;
	}
	return false;
}

} /* namespace */

int JsonSchemaCompiler::merge_all_of(const JsonValue &schema, const JsonValue *&merged, bool *unsatisfiable)
{
	if (auto it = merge_memo_.find(&schema); it != merge_memo_.end()) {
		merged = it->second; /* shared definitions merge once */
		return 0;
	}
	if (merge_depth_ >= 32u)
		return fail(-EINVAL, "cyclic or too deeply nested 'allOf'/'$ref'");
	if (++merge_count_ > 4096u)
		return fail(-ENOTSUP, "JSON schema too complex: more than 4096 'allOf'/'$ref' merges");
	struct DepthGuard {
		uint32_t &d;
		explicit DepthGuard(uint32_t &x) : d(x) { d++; }
		~DepthGuard() { d--; }
	} guard(merge_depth_);
	auto unsat = [&](const std::string &msg) {
		if (unsatisfiable) {
			*unsatisfiable = true;
			return -EINVAL;
		}
		return fail(-EINVAL, msg);
	};

	/* Property order: the referenced base first, then the extending siblings, then allOf entries. */
	std::vector<const JsonValue *> parts;
	if (const JsonValue *r = schema.find("$ref")) {
		if (!r->is_string())
			return fail(-EINVAL, "$ref must be a string");
		const JsonValue *t = lookup_pointer(r->as_string());
		if (!t)
			return err_rc_;
		parts.push_back(t);
	}
	{
		JsonValue self = JsonValue::make_object();
		for (const std::string *k : schema.ordered_keys()) {
			if (*k != "allOf" && *k != "$ref")
				self[*k] = *schema.find(*k);
		}
		owned_.push_back(std::make_unique<JsonValue>(std::move(self)));
		parts.push_back(owned_.back().get());
	}
	if (const JsonValue *all = schema.find("allOf")) {
		if (!all->is_array() || all->as_array().empty())
			return fail(-EINVAL, "'allOf' must be a non-empty array");
		for (const JsonValue &s : all->as_array())
			parts.push_back(&s);
	}

	auto m = std::make_unique<JsonValue>(JsonValue::make_object());
	JsonValue props = JsonValue::make_object();
	std::vector<std::string> required, types;
	bool have_props = false, have_types = false;
	size_t n_nullable = 0u, n_null_restricting = 0u;
	for (const JsonValue *p0 : parts) {
		const JsonValue *p = resolve(*p0);
		if (!p)
			return err_rc_;
		if (p->is_bool()) {
			if (!p->as_bool())
				return unsat("'allOf' contains a false schema");
			continue;
		}
		if (!p->is_object())
			return fail(-EINVAL, "'allOf' entries must be schemas");
		if (p->find("allOf") || p->find("$ref")) {
			const JsonValue *inner = nullptr;
			int rc = merge_all_of(*p, inner, unsatisfiable);
			if (rc != 0)
				return rc;
			p = inner;
		}
		/* Draft-4 boolean exclusive flags belong to their own bound: fold them in before bounds are merged. */
		const JsonValue *xmin = p->find("exclusiveMinimum"), *xmax = p->find("exclusiveMaximum");
		if ((xmin && xmin->is_bool()) || (xmax && xmax->is_bool())) {
			auto norm = std::make_unique<JsonValue>(JsonValue::make_object());
			for (const std::string *k : p->ordered_keys()) {
				if (*k != "minimum" && *k != "maximum" && *k != "exclusiveMinimum" && *k != "exclusiveMaximum")
					(*norm)[*k] = *p->find(*k);
			}
			auto fold = [&](const char *bound, const char *excl, const JsonValue *x) {
				const JsonValue *b = p->find(bound);
				if (x && !x->is_bool())
					(*norm)[excl] = *x;
				if (b)
					(*norm)[(x && x->is_bool() && x->as_bool()) ? excl : bound] = *b;
			};
			fold("minimum", "exclusiveMinimum", xmin);
			fold("maximum", "exclusiveMaximum", xmax);
			p = norm.get();
			owned_.push_back(std::move(norm));
		}
		const bool part_nullable = p->find("nullable") && p->find("nullable")->as_bool(false);
		if (p->find("type") || p->find("enum") || p->find("const")) {
			n_null_restricting++;
			n_nullable += part_nullable ? 1u : 0u;
		}
		for (const std::string *k : p->ordered_keys()) {
			const JsonValue &v = *p->find(*k);
			const JsonValue *cur = m->find(*k);
			if (*k == "properties" && v.is_object()) {
				have_props = true;
				for (const std::string *pk : v.ordered_keys()) {
					if (const JsonValue *prev = props.find(*pk)) {
						/* Declared in several parts: the value must satisfy all of them. */
						JsonValue arr = JsonValue::make_array();
						arr.push_back(*prev);
						arr.push_back(*v.find(*pk));
						JsonValue both = JsonValue::make_object();
						both["allOf"] = std::move(arr);
						props[*pk]    = std::move(both);
					} else {
						props[*pk] = *v.find(*pk);
					}
				}
			} else if (*k == "required" && v.is_array()) {
				for (const JsonValue &r : v.as_array()) {
					if (r.is_string() &&
					    std::find(required.begin(), required.end(), r.as_string()) == required.end())
						required.push_back(r.as_string());
				}
			} else if (*k == "type") {
				std::vector<std::string> ts = schema_types(v);
				if (part_nullable && std::find(ts.begin(), ts.end(), "null") == ts.end())
					ts.push_back("null");
				if (!have_types) {
					types      = std::move(ts);
					have_types = true;
				} else {
					std::vector<std::string> inter;
					for (const std::string &a : types) {
						for (const std::string &b : ts) {
							std::string keep;
							if (a == b)
								keep = a;
							else if ((a == "integer" && b == "number") || (a == "number" && b == "integer"))
								keep = "integer";
							if (!keep.empty() && std::find(inter.begin(), inter.end(), keep) == inter.end())
								inter.push_back(keep);
						}
					}
					types = std::move(inter);
				}
				if (types.empty())
					return unsat("'allOf' type constraints can never be satisfied");
			} else if (*k == "additionalProperties") {
				if (!cur || (v.is_bool() && !v.as_bool()))
					(*m)[*k] = v;
				else if (cur->is_object() && v.is_object() && json_stringify(*cur) != json_stringify(v))
					return fail(-ENOTSUP, "'allOf' with different 'additionalProperties' schemas is not supported");
			} else if ((is_lower_bound_key(*k) || is_upper_bound_key(*k)) && v.is_number()) {
				/* Tightest bound wins. */
				if (!cur || !cur->is_number() ||
				    (is_lower_bound_key(*k) ? v.as_double() > cur->as_double() : v.as_double() < cur->as_double()))
					(*m)[*k] = v;
			} else if (*k == "allOf" || *k == "$ref" || *k == "nullable" || is_annotation_key(*k)) {
				continue;
			} else if (!cur) {
				(*m)[*k] = v;
			} else if (json_stringify(*cur) != json_stringify(v)) {
				return fail(-ENOTSUP, "'allOf' with conflicting '" + *k + "' is not supported");
			}
		}
	}
	if (have_types) {
		if (types.size() == 1u) {
			(*m)["type"] = types[0];
		} else {
			JsonValue t = JsonValue::make_array();
			for (const std::string &s : types)
				t.push_back(JsonValue(s));
			(*m)["type"] = std::move(t);
		}
	} else if (n_nullable > 0u && n_nullable == n_null_restricting) {
		(*m)["nullable"] = true;
	}
	if (have_props)
		(*m)["properties"] = std::move(props);
	if (!required.empty()) {
		JsonValue req = JsonValue::make_array();
		for (auto &r : required)
			req.push_back(JsonValue(r));
		(*m)["required"] = std::move(req);
	}
	/* const / enum that no value of the merged type satisfies: the merge has no instance. */
	if (have_types) {
		std::vector<const JsonValue *> lits;
		if (const JsonValue *c = m->find("const"))
			lits.push_back(c);
		if (const JsonValue *en = m->find("enum"); en && en->is_array())
			for (const JsonValue &v : en->as_array())
				lits.push_back(&v);
		bool any = lits.empty();
		for (const JsonValue *v : lits)
			any = any || json_value_has_type(*v, types);
		if (!any)
			return unsat("'allOf' const/enum has no value of the merged 'type'");
	}
	merged = m.get();
	merge_memo_.emplace(&schema, merged);
	owned_.push_back(std::move(m));
	return 0;
}

int JsonSchemaCompiler::compile_inner(const JsonValue &schema, uint32_t &out_rule)
{
	if (schema.is_bool()) {
		if (!schema.as_bool())
			return fail(-EINVAL, "schema 'false' can never be satisfied");
		out_rule = b_.json_value_rule();
		return 0;
	}
	if (!schema.is_object())
		return fail(-EINVAL, "JSON schema must be an object or boolean");

	if (const JsonValue *r = schema.find("$ref")) {
		if (!r->is_string())
			return fail(-EINVAL, "$ref must be a string");
		bool annotation_only = true;
		for (const std::string *k : schema.ordered_keys()) {
			if (!is_annotation_key(*k))
				annotation_only = false;
		}
		if (annotation_only) {
			const std::string &ref = r->as_string();
			auto it = ref_rules_.find(ref);
			if (it != ref_rules_.end()) {
				out_rule = it->second;
				return 0;
			}
			const uint32_t rr = b_.add_rule();
			ref_rules_.emplace(ref, rr);
			const JsonValue *target = lookup_pointer(ref);
			if (!target)
				return err_rc_;
			uint32_t inner = 0u;
			int rc = compile(*target, inner);
			if (rc != 0)
				return rc;
			b_.add_alt(rr, {GrammarBuilder::ref(inner)});
			out_rule = rr;
			return 0;
		}
	}
	if (schema.find("allOf") || schema.find("$ref")) {
		const JsonValue *merged = nullptr;
		int rc = merge_all_of(schema, merged);
		if (rc != 0)
			return rc;
		return compile(*merged, out_rule);
	}

	for (const std::string *k : schema.ordered_keys()) {
		if (is_unsupported_key(*k, *schema.find(*k)))
			return fail(-ENOTSUP, "unsupported JSON schema keyword '" + *k + "'");
	}

	const bool nullable = schema.find("nullable") && schema.find("nullable")->as_bool(false);

	/* const / enum values must also satisfy a sibling 'type' (e.g. one merged in from an anyOf parent). */
	const std::vector<std::string> lit_types = schema.find("type") ? schema_types(*schema.find("type"))
								      : std::vector<std::string>{};
	if (schema.find("const") || schema.find("enum")) {
		std::vector<const JsonValue *> vals;
		if (const JsonValue *c = schema.find("const")) {
			vals.push_back(c);
		} else {
			const JsonValue *en = schema.find("enum");
			if (!en->is_array())
				return fail(-EINVAL, "'enum' must be an array");
			for (const JsonValue &v : en->as_array())
				vals.push_back(&v);
		}
		std::vector<const JsonValue *> kept;
		for (const JsonValue *v : vals)
			if (lit_types.empty() || (v->is_null() && nullable) || json_value_has_type(*v, lit_types))
				kept.push_back(v);
		if (!vals.empty() && kept.empty())
			return fail(-EINVAL, "no 'enum'/'const' value matches the declared 'type'");
		JsonValue null_v(nullptr);
		if (nullable)
			kept.push_back(&null_v);
		return compile_literals(kept, out_rule);
	}

	std::vector<GrammarBuilder::Seq> alts;
	const JsonValue *any_of = schema.find("anyOf");
	const JsonValue *one_of = schema.find("oneOf");
	if (any_of && one_of)
		return fail(-ENOTSUP, "'anyOf' together with 'oneOf' is not supported");
	if (!any_of)
		any_of = one_of;
	if (any_of) {
		if (!any_of->is_array() || any_of->as_array().empty())
			return fail(-EINVAL, "'anyOf'/'oneOf' must be a non-empty array");
		if (any_of->as_array().size() > kMaxSchemaAlternatives)
			return fail(-ENOTSUP, "'anyOf'/'oneOf' with more than 256 branches is not supported");
		/* Sibling assertions apply to every branch: compile each branch as allOf(siblings, branch). */
		JsonValue siblings = JsonValue::make_object();
		bool has_siblings = false;
		for (const std::string *k : schema.ordered_keys()) {
			if (*k == "anyOf" || *k == "oneOf" || *k == "nullable" || is_annotation_key(*k))
				continue;
			siblings[*k] = *schema.find(*k);
			has_siblings = true;
		}
		for (const JsonValue &sub : any_of->as_array()) {
			uint32_t r = 0u;
			if (!has_siblings) {
				int rc = compile(sub, r);
				if (rc != 0)
					return rc;
			} else {
				auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
				JsonValue both = JsonValue::make_array();
				both.push_back(siblings);
				both.push_back(sub);
				(*combo)["allOf"] = std::move(both);
				const JsonValue *cp = combo.get();
				owned_.push_back(std::move(combo));
				const JsonValue *merged = nullptr;
				bool branch_unsat = false;
				int rc = merge_all_of(*cp, merged, &branch_unsat);
				if (branch_unsat)
					continue; /* branch contradicts the siblings: it has no instance */
				if (rc != 0)
					return rc;
				rc = compile(*merged, r);
				if (rc != 0)
					return rc;
			}
			alts.push_back({GrammarBuilder::ref(r)});
		}
		if (alts.empty() && !nullable)
			return fail(-EINVAL, "no 'anyOf'/'oneOf' branch can be satisfied");
	} else {
		std::vector<std::string> types;
		if (const JsonValue *t = schema.find("type")) {
			if (t->is_string()) {
				types.push_back(t->as_string());
			} else if (t->is_array()) {
				for (const JsonValue &tv : t->as_array()) {
					if (!tv.is_string())
						return fail(-EINVAL, "'type' array entries must be strings");
					types.push_back(tv.as_string());
				}
			} else {
				return fail(-EINVAL, "'type' must be a string or array");
			}
			if (types.empty())
				return fail(-EINVAL, "'type' array must not be empty");
		} else if (schema.find("properties") || schema.find("required") ||
			   schema.find("additionalProperties")) {
			types.push_back("object");
		} else if (schema.find("items") || schema.find("prefixItems") ||
			   schema.find("minItems") || schema.find("maxItems")) {
			types.push_back("array");
		} else if (schema.find("minLength") || schema.find("maxLength")) {
			types.push_back("string");
		} else if (schema.find("minimum") || schema.find("maximum") ||
			   schema.find("exclusiveMinimum") || schema.find("exclusiveMaximum")) {
			types.push_back("number");
		}
		if (types.empty()) {
			alts.push_back({GrammarBuilder::ref(b_.json_value_rule())});
		} else {
			for (const std::string &ty : types) {
				GrammarBuilder::Seq s;
				int rc = compile_typed(schema, ty, s);
				if (rc != 0)
					return rc;
				alts.push_back(std::move(s));
			}
		}
	}
	if (nullable)
		alts.push_back(b_.literal("null"));
	if (alts.size() == 1u && alts[0].size() == 1u && alts[0][0].kind == GElemKind::Ref) {
		out_rule = alts[0][0].arg;
		return 0;
	}
	out_rule = b_.alt_rule(std::move(alts));
	if (any_of)
		b_.mark_union(out_rule);
	return 0;
}

int JsonSchemaCompiler::compile_typed(const JsonValue &schema, const std::string &type, GrammarBuilder::Seq &out)
{
	if (type == "string")
		return compile_string(schema, out);
	if (type == "integer")
		return compile_integer(schema, out);
	if (type == "number")
		return compile_number(schema, out);
	if (type == "boolean") {
		out.push_back(GrammarBuilder::ref(b_.alt_rule({b_.literal("true"), b_.literal("false")})));
		return 0;
	}
	if (type == "null") {
		b_.append_literal(out, "null");
		return 0;
	}
	if (type == "object")
		return compile_object(schema, out);
	if (type == "array")
		return compile_array(schema, out);
	return fail(-EINVAL, "unknown JSON schema type '" + type + "'");
}

int JsonSchemaCompiler::compile_string(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	int64_t min_len = 0, max_len = -1;
	if (const JsonValue *v = schema.find("minLength")) {
		if (!v->is_number() || v->as_int(-1) < 0)
			return fail(-EINVAL, "'minLength' must be a non-negative integer");
		min_len = v->as_int(0);
	}
	if (const JsonValue *v = schema.find("maxLength")) {
		if (!v->is_number() || v->as_int(-1) < 0)
			return fail(-EINVAL, "'maxLength' must be a non-negative integer");
		max_len = v->as_int(0);
	}
	if (max_len >= 0 && max_len < min_len)
		return fail(-EINVAL, "'maxLength' is smaller than 'minLength'");
	if (min_len > 4096 || max_len > 4096)
		return fail(-ENOTSUP, "string length bounds above 4096 are not supported");
	if (min_len == 0 && max_len < 0) {
		out.push_back(GrammarBuilder::ref(b_.json_string_rule()));
		return 0;
	}
	const uint32_t unit = b_.json_char_unit_rule();
	out.push_back(b_.byte('"'));
	if (max_len < 0) {
		for (int64_t i = 0; i < min_len; i++)
			out.push_back(GrammarBuilder::ref(unit));
		out.push_back(b_.rep(json_string_safe_set(), 0u, kGrammarRepInf));
		out.push_back(GrammarBuilder::ref(b_.json_string_tail_rule()));
	} else {
		out.push_back(GrammarBuilder::ref(b_.repeat_rule({GrammarBuilder::ref(unit)}, {},
								 static_cast<uint32_t>(min_len),
								 static_cast<uint32_t>(max_len))));
	}
	out.push_back(b_.byte('"'));
	return 0;
}

int JsonSchemaCompiler::compile_integer(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	bool has_lo = false, has_hi = false;
	int64_t lo = 0, hi = 0;
	auto take_lo = [&](int64_t v) {
		if (!has_lo || v > lo)
			lo = v;
		has_lo = true;
	};
	auto take_hi = [&](int64_t v) {
		if (!has_hi || v < hi)
			hi = v;
		has_hi = true;
	};
	const JsonValue *mn = schema.find("minimum");
	const JsonValue *mx = schema.find("maximum");
	const JsonValue *emn = schema.find("exclusiveMinimum");
	const JsonValue *emx = schema.find("exclusiveMaximum");
	int64_t v = 0;
	if (mn) {
		if (!json_number_to_i64(*mn, true, v))
			return fail(mn->is_number() ? -ENOTSUP : -EINVAL, "'minimum' must be a number within +-9e15");
		take_lo((emn && emn->is_bool() && emn->as_bool() && mn->as_double() == static_cast<double>(v)) ? v + 1 : v);
	}
	if (mx) {
		if (!json_number_to_i64(*mx, false, v))
			return fail(mx->is_number() ? -ENOTSUP : -EINVAL, "'maximum' must be a number within +-9e15");
		take_hi((emx && emx->is_bool() && emx->as_bool() && mx->as_double() == static_cast<double>(v)) ? v - 1 : v);
	}
	if (emn && emn->is_number()) {
		if (!json_number_to_i64(*emn, false, v))
			return fail(-ENOTSUP, "'exclusiveMinimum' must be a number within +-9e15");
		take_lo(v + 1);
	}
	if (emx && emx->is_number()) {
		if (!json_number_to_i64(*emx, true, v))
			return fail(-ENOTSUP, "'exclusiveMaximum' must be a number within +-9e15");
		take_hi(v - 1);
	}
	if (!has_lo && !has_hi) {
		out.push_back(GrammarBuilder::ref(b_.json_integer_rule()));
		return 0;
	}
	if (has_lo && has_hi && lo > hi)
		return fail(-EINVAL, "integer bounds can never be satisfied");
	std::vector<GrammarBuilder::Seq> alts;
	int_range(b_, has_lo, lo, has_hi, hi, alts);
	if (alts.empty())
		return fail(-EINVAL, "integer bounds can never be satisfied");
	out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
	return 0;
}

int JsonSchemaCompiler::compile_number(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	if (schema.find("exclusiveMinimum") || schema.find("exclusiveMaximum"))
		return fail(-ENOTSUP, "'exclusiveMinimum'/'exclusiveMaximum' on type 'number' are not supported");
	const JsonValue *mn = schema.find("minimum");
	const JsonValue *mx = schema.find("maximum");
	if (!mn && !mx) {
		out.push_back(GrammarBuilder::ref(b_.json_number_rule()));
		return 0;
	}
	auto integral = [](const JsonValue *v, int64_t &o) {
		if (!v->is_number())
			return false;
		const double d = v->as_double();
		if (!std::isfinite(d) || std::floor(d) != d || std::fabs(d) > 9.0e15)
			return false;
		o = static_cast<int64_t>(d);
		return true;
	};
	int64_t lo = 0, hi = 0;
	const bool has_lo = mn != nullptr, has_hi = mx != nullptr;
	if ((has_lo && !integral(mn, lo)) || (has_hi && !integral(mx, hi)))
		return fail(-ENOTSUP, "non-integral 'minimum'/'maximum' on type 'number' are not supported");
	if (has_lo && has_hi && lo > hi)
		return fail(-EINVAL, "number bounds can never be satisfied");

	const uint32_t opt_frac = b_.json_opt_frac_rule();
	std::vector<GrammarBuilder::Seq> alts;
	auto add_piece = [&](bool neg, bool m_has_hi, uint64_t m_lo, uint64_t m_hi, bool with_frac) {
		if (m_has_hi && m_lo > m_hi)
			return;
		std::vector<GrammarBuilder::Seq> mags;
		nonneg_range(b_, m_lo, m_has_hi ? m_hi : kMaxIntMagnitude, {}, mags);
		if (mags.empty())
			return;
		GrammarBuilder::Seq s;
		if (neg)
			s.push_back(b_.byte('-'));
		s.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(mags))));
		if (with_frac)
			s.push_back(GrammarBuilder::ref(opt_frac));
		alts.push_back(std::move(s));
	};
	/* Non-negative values m[.f]: m in [a, hi-1] with fraction, m == hi without. */
	if (!has_hi || hi >= 0) {
		const uint64_t a = (has_lo && lo > 0) ? static_cast<uint64_t>(lo) : 0u;
		if (!has_hi) {
			add_piece(false, false, a, 0u, true);
		} else {
			if (hi >= 1)
				add_piece(false, true, a, static_cast<uint64_t>(hi - 1), true);
			add_piece(false, true, std::max<uint64_t>(a, static_cast<uint64_t>(hi)), static_cast<uint64_t>(hi), false);
		}
	}
	/* Negative values -m[.f]: m in [m_lo, -lo-1] with fraction, m == -lo without. */
	if (!has_lo || lo < 0) {
		const uint64_t m_lo = (has_hi && hi < 0) ? static_cast<uint64_t>(-hi) : 0u;
		if (!has_lo) {
			add_piece(true, false, m_lo, 0u, true);
		} else {
			const uint64_t neg_lo = static_cast<uint64_t>(-lo);
			if (neg_lo >= 1u)
				add_piece(true, true, m_lo, neg_lo - 1u, true);
			if (neg_lo >= m_lo)
				add_piece(true, true, neg_lo, neg_lo, false);
		}
	}
	if (alts.empty())
		return fail(-EINVAL, "number bounds can never be satisfied");
	out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
	return 0;
}

int JsonSchemaCompiler::compile_object(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	const JsonValue *props = schema.find("properties");
	if (props && !props->is_object())
		return fail(-EINVAL, "'properties' must be an object");
	std::vector<std::string> required;
	if (const JsonValue *req = schema.find("required")) {
		if (!req->is_array())
			return fail(-EINVAL, "'required' must be an array");
		for (const JsonValue &r : req->as_array()) {
			if (!r.is_string())
				return fail(-EINVAL, "'required' entries must be strings");
			required.push_back(r.as_string());
		}
	}
	const bool has_props = props && !props->as_object().empty();
	bool allow_addl = !has_props;
	const JsonValue *addl_schema = nullptr;
	if (const JsonValue *ap = schema.find("additionalProperties")) {
		if (ap->is_bool()) {
			allow_addl = ap->as_bool();
		} else if (ap->is_object()) {
			allow_addl  = true;
			addl_schema = ap;
		} else {
			return fail(-EINVAL, "'additionalProperties' must be a boolean or schema");
		}
	} else if (const JsonValue *up = schema.find("unevaluatedProperties"); up && up->is_bool()) {
		allow_addl = up->as_bool();
	}

	std::vector<const std::string *> keys;
	if (has_props)
		keys = props->ordered_keys();
	for (const std::string &r : required) {
		bool found = false;
		for (const std::string *k : keys)
			found = found || (*k == r);
		if (!found)
			return fail(-ENOTSUP, "required property '" + r + "' is not declared in 'properties'");
	}
	/* Each run of consecutive optional properties fans out into one matcher state per property. */
	{
		size_t run = 0u, worst = 0u;
		for (const std::string *k : keys) {
			const bool req = std::find(required.begin(), required.end(), *k) != required.end();
			run   = req ? 0u : run + 1u;
			worst = std::max(worst, run);
		}
		if (worst + (allow_addl ? 1u : 0u) > kMaxSchemaAlternatives)
			return fail(-ENOTSUP, "objects with more than 256 consecutive optional properties are not supported");
	}

	const GElem ws = b_.json_ws();
	GrammarBuilder::Seq sep{ws, b_.byte(','), ws};
	std::vector<GrammarBuilder::Seq> kv(keys.size());
	for (size_t i = 0; i < keys.size(); i++) {
		uint32_t vr = 0u;
		int rc = compile(*props->find(*keys[i]), vr);
		if (rc != 0)
			return rc;
		b_.append_literal(kv[i], escape_json_string(*keys[i]));
		kv[i].push_back(ws);
		kv[i].push_back(b_.byte(':'));
		kv[i].push_back(ws);
		kv[i].push_back(GrammarBuilder::ref(vr));
	}

	/*
	 * first[i]: properties i..n-1 with nothing emitted yet; rest[i]: something emitted before.
	 *   rest[i]   ::= eps (no required key left) | sep choose[i]
	 *   choose[i] ::= kv[i] rest[i+1] | choose[i+1]   (second alternative only when key i is optional)
	 * One separator serves every remaining key, so the state after a value holds a few
	 * separator states instead of three per remaining optional key. (-1 = epsilon / none.)
	 */
	int64_t first_next = -1, rest_next = -1, choose_next = -1;
	if (allow_addl) {
		uint32_t av = 0u;
		if (addl_schema) {
			int rc = compile(*addl_schema, av);
			if (rc != 0)
				return rc;
		} else {
			av = b_.json_value_rule();
		}
		/* Extra keys never repeat a declared property name. */
		std::vector<std::string> declared;
		for (const std::string *k : keys)
			declared.push_back(*k);
		const uint32_t key_rule = declared.empty() ? b_.json_string_rule()
							   : b_.json_string_excluding_rule(std::move(declared));
		GrammarBuilder::Seq kva{GrammarBuilder::ref(key_rule), ws, b_.byte(':'), ws, GrammarBuilder::ref(av)};
		const uint32_t a_rest = b_.add_rule();
		b_.add_alt(a_rest, {});
		GrammarBuilder::Seq s = sep;
		GrammarBuilder::append(s, kva);
		s.push_back(GrammarBuilder::ref(a_rest));
		b_.add_alt(a_rest, std::move(s));
		const uint32_t choose_addl = b_.add_rule();
		GrammarBuilder::Seq ca = kva;
		ca.push_back(GrammarBuilder::ref(a_rest));
		b_.add_alt(choose_addl, std::move(ca));
		const uint32_t a_first = b_.add_rule();
		b_.add_alt(a_first, {});
		GrammarBuilder::Seq f = kva;
		f.push_back(GrammarBuilder::ref(a_rest));
		b_.add_alt(a_first, std::move(f));
		first_next  = a_first;
		rest_next   = a_rest;
		choose_next = choose_addl;
	}
	auto push_opt_ref = [](GrammarBuilder::Seq &s, int64_t r) {
		if (r >= 0)
			s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(r)));
	};
	std::vector<uint8_t> opt_tail(keys.size() + 1u, 1u); /* no required key in [i, n) */
	for (size_t ii = keys.size(); ii-- > 0;)
		opt_tail[ii] = opt_tail[ii + 1u] && std::find(required.begin(), required.end(), *keys[ii]) == required.end();
	for (size_t ii = keys.size(); ii-- > 0;) {
		const bool req = std::find(required.begin(), required.end(), *keys[ii]) != required.end();
		const uint32_t choose = b_.add_rule();
		GrammarBuilder::Seq cs = kv[ii];
		push_opt_ref(cs, rest_next);
		b_.add_alt(choose, std::move(cs));
		if (!req && choose_next >= 0)
			b_.add_alt(choose, {GrammarBuilder::ref(static_cast<uint32_t>(choose_next))});
		const uint32_t rest = b_.add_rule();
		if (opt_tail[ii])
			b_.add_alt(rest, {});
		GrammarBuilder::Seq rs = sep;
		rs.push_back(GrammarBuilder::ref(choose));
		b_.add_alt(rest, std::move(rs));
		const uint32_t first = b_.add_rule();
		GrammarBuilder::Seq fs = kv[ii];
		push_opt_ref(fs, rest_next);
		b_.add_alt(first, std::move(fs));
		if (!req) {
			GrammarBuilder::Seq skip;
			push_opt_ref(skip, first_next);
			b_.add_alt(first, std::move(skip));
		}
		first_next  = first;
		rest_next   = rest;
		choose_next = choose;
	}
	out.push_back(b_.byte('{'));
	out.push_back(ws);
	push_opt_ref(out, first_next);
	out.push_back(ws);
	out.push_back(b_.byte('}'));
	return 0;
}

int JsonSchemaCompiler::compile_array(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	int64_t min_items = 0, max_items = -1;
	if (const JsonValue *v = schema.find("minItems")) {
		if (!v->is_number() || v->as_int(-1) < 0)
			return fail(-EINVAL, "'minItems' must be a non-negative integer");
		min_items = v->as_int(0);
	}
	if (const JsonValue *v = schema.find("maxItems")) {
		if (!v->is_number() || v->as_int(-1) < 0)
			return fail(-EINVAL, "'maxItems' must be a non-negative integer");
		max_items = v->as_int(0);
	}
	if (max_items >= 0 && max_items < min_items)
		return fail(-EINVAL, "'maxItems' is smaller than 'minItems'");
	if (min_items > 4096 || max_items > 4096)
		return fail(-ENOTSUP, "array length bounds above 4096 are not supported");

	const JsonValue *prefix = schema.find("prefixItems");
	const JsonValue *items  = schema.find("items");
	if (!prefix && items && items->is_array()) {
		prefix = items; /* draft-04 tuple form */
		items  = schema.find("additionalItems");
	}
	if (prefix && prefix->is_array() && prefix->as_array().empty())
		prefix = nullptr; /* an empty tuple constrains nothing */
	bool extra_allowed = true;
	uint32_t item_rule = 0u;
	if (items) {
		if (items->is_bool()) {
			extra_allowed = items->as_bool();
			if (extra_allowed)
				item_rule = b_.json_value_rule();
		} else {
			int rc = compile(*items, item_rule);
			if (rc != 0)
				return rc;
		}
	} else {
		item_rule = b_.json_value_rule();
	}

	const GElem ws = b_.json_ws();
	GrammarBuilder::Seq sep{ws, b_.byte(','), ws};
	const uint32_t umax = max_items < 0 ? kGrammarRepInf : static_cast<uint32_t>(max_items);

	out.push_back(b_.byte('['));
	out.push_back(ws);
	if (!prefix) {
		if (!extra_allowed) {
			if (min_items > 0)
				return fail(-EINVAL, "'items': false with 'minItems' > 0 can never be satisfied");
		} else {
			out.push_back(GrammarBuilder::ref(
				b_.repeat_rule({GrammarBuilder::ref(item_rule)}, sep, static_cast<uint32_t>(min_items), umax)));
		}
	} else {
		if (!prefix->is_array())
			return fail(-EINVAL, "'prefixItems' must be an array");
		const size_t k = prefix->as_array().size();
		std::vector<uint32_t> prules(k);
		for (size_t i = 0; i < k; i++) {
			int rc = compile(prefix->as_array()[i], prules[i]);
			if (rc != 0)
				return rc;
		}
		/* Tail after all k prefix items: extra items, each preceded by sep. */
		int64_t next = -1;
		if (extra_allowed && (umax == kGrammarRepInf || umax > k)) {
			const uint32_t emin = min_items > static_cast<int64_t>(k) ? static_cast<uint32_t>(min_items - static_cast<int64_t>(k)) : 0u;
			const uint32_t emax = umax == kGrammarRepInf ? kGrammarRepInf : umax - static_cast<uint32_t>(k);
			GrammarBuilder::Seq it = sep;
			it.push_back(GrammarBuilder::ref(item_rule));
			next = b_.repeat_rule(it, {}, emin, emax);
		} else if (min_items > static_cast<int64_t>(k)) {
			return fail(-EINVAL, "'minItems' exceeds the tuple length while extra items are not allowed");
		}
		const size_t limit = umax == kGrammarRepInf ? k : std::min<size_t>(k, umax);
		for (size_t ii = limit; ii-- > 0;) {
			const uint32_t r = b_.add_rule();
			GrammarBuilder::Seq s;
			if (ii > 0u)
				GrammarBuilder::append(s, sep);
			s.push_back(GrammarBuilder::ref(prules[ii]));
			if (ii + 1u < limit || limit == k) {
				if (next >= 0)
					s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(next)));
			}
			b_.add_alt(r, std::move(s));
			if (static_cast<int64_t>(ii) >= min_items)
				b_.add_alt(r, {});
			next = r;
		}
		if (next >= 0)
			out.push_back(GrammarBuilder::ref(static_cast<uint32_t>(next)));
	}
	out.push_back(ws);
	out.push_back(b_.byte(']'));
	return 0;
}

int finish_grammar_root(GrammarBuilder &b, uint32_t answer, const GrammarRootOptions &opts, Grammar &out,
			std::string *err)
{
	const uint32_t body = b.add_rule();
	b.add_alt(body, {b.json_lead_ws(), GrammarBuilder::ref(answer)});
	uint32_t root = body;
	if (!opts.optional_block_open.empty() && !opts.optional_block_close.empty()) {
		root = b.add_rule();
		GrammarBuilder::Seq s{b.json_lead_ws()};
		b.append_literal(s, opts.optional_block_open);
		s.push_back(b.until(opts.optional_block_close));
		s.push_back(GrammarBuilder::ref(body));
		b.add_alt(root, std::move(s));
		b.add_alt(root, {GrammarBuilder::ref(body)});
	}
	return b.finish(root, out, err);
}

int build_json_object_grammar(Grammar &out, std::string *err, const GrammarRootOptions &opts)
{
	GrammarBuilder b;
	return finish_grammar_root(b, b.json_object_rule(), opts, out, err);
}

int build_json_schema_grammar(const JsonValue &schema, Grammar &out, std::string *err,
			      const GrammarRootOptions &opts)
{
	GrammarBuilder b;
	JsonSchemaCompiler c(b, schema);
	uint32_t r = 0u;
	int rc = c.compile(schema, r);
	if (rc != 0) {
		set_err(err, c.error().empty() ? "invalid JSON schema" : c.error());
		return rc;
	}
	return finish_grammar_root(b, r, opts, out, err);
}

const JsonValue *json_schema_resolve(const JsonValue &root, const JsonValue &schema)
{
	GrammarBuilder scratch;
	JsonSchemaCompiler c(scratch, root);
	const JsonValue *cur = c.resolve(schema);
	/* Unwrap single-entry allOf wrappers (how generators reference nested models with annotations). */
	for (int hops = 0; cur && hops < 16 && cur->is_object(); hops++) {
		const JsonValue *all = cur->find("allOf");
		if (!all || !all->is_array() || all->as_array().size() != 1u)
			break;
		bool only = true;
		for (const std::string *k : cur->ordered_keys())
			only = only && (*k == "allOf" || is_annotation_key(*k));
		if (!only)
			break;
		cur = c.resolve(all->as_array()[0]);
	}
	return cur;
}

/* ------------------------------------------------------------------------ */
/* GrammarConstraint                                                        */
/* ------------------------------------------------------------------------ */

GrammarConstraint::GrammarConstraint(std::shared_ptr<const Grammar> g,
				     std::shared_ptr<const TokenTrie> trie,
				     GrammarConstraintOptions opts)
	: trie_(std::move(trie)), matcher_(g), opts_(std::move(opts))
{
	active_ = opts_.activate_after.empty();
	mask_.assign(trie_->mask_words(), 0u);
	set_tables_.resize(g->sets.size());
	for (const GElem &e : g->elems) {
		if (e.kind == GElemKind::Rep && e.max == kGrammarRepInf && !set_tables_[e.arg])
			set_tables_[e.arg] = trie_->set_table(g->sets[e.arg]);
	}
	for (const Grammar::UntilPattern &p : g->patterns) {
		if (!set_tables_[p.first_excl_set])
			set_tables_[p.first_excl_set] = trie_->set_table(g->sets[p.first_excl_set]);
	}
	eos_saved_.resize(trie_->eos_ids().size());
}

void GrammarConstraint::mask_logits(float *logits, uint32_t vocab_size)
{
	if (!active_ || !logits)
		return;
	const auto &eos = trie_->eos_ids();
	for (size_t i = 0; i < eos.size(); i++)
		eos_saved_[i] = (static_cast<uint32_t>(eos[i]) < vocab_size) ? logits[eos[i]] : 0.0f;

	const uint32_t words = trie_->mask_words();
	if (!failed_) {
		matcher_.fill_token_mask(*trie_, set_tables_, mask_.data());
		eos_allowed_ = matcher_.can_end();
		bool any = eos_allowed_;
		for (uint32_t w = 0; w < words && !any; w++)
			any = mask_[w] != 0u;
		/* Dead or no longer exact (state cap hit): fail safe, EOS only. */
		if (!any || matcher_.overflowed())
			failed_ = true;
	}
	if (failed_) {
		std::memset(mask_.data(), 0, static_cast<size_t>(words) * sizeof(uint64_t));
		eos_allowed_ = true;
	}

	constexpr float kNegInf = -std::numeric_limits<float>::infinity();
	const uint32_t covered = std::min(vocab_size, trie_->vocab_size());
	for (uint32_t w = 0; w < words; w++) {
		const uint64_t bits = mask_[w];
		if (bits == ~uint64_t{0})
			continue;
		const uint32_t base = w * 64u;
		const uint32_t end  = std::min(base + 64u, covered);
		for (uint32_t i = base; i < end; i++) {
			if (((bits >> (i - base)) & 1u) == 0u)
				logits[i] = kNegInf;
		}
	}
	for (uint32_t i = covered; i < vocab_size; i++)
		logits[i] = kNegInf;
	if (eos_allowed_) {
		for (size_t i = 0; i < eos.size(); i++) {
			if (static_cast<uint32_t>(eos[i]) < vocab_size)
				logits[eos[i]] = eos_saved_[i];
		}
	}
}

bool GrammarConstraint::accept_token(int32_t token_id)
{
	if (!active_) {
		pending_.append(trie_->token_text(token_id));
		const std::string &trig = opts_.activate_after;
		const size_t at = pending_.find(trig);
		if (at == std::string::npos) {
			if (pending_.size() > trig.size())
				pending_.erase(0u, pending_.size() - trig.size());
			return true;
		}
		active_ = true;
		const std::string rest = pending_.substr(at + trig.size());
		pending_.clear();
		pending_.shrink_to_fit();
		if ((!rest.empty() && !matcher_.advance(rest)) || matcher_.overflowed())
			failed_ = true;
		return true;
	}
	if (trie_->is_eos(token_id))
		return failed_ || matcher_.can_end();
	if (failed_)
		return false;
	if (!trie_->is_included(token_id) || !matcher_.advance(trie_->token_text(token_id)) ||
	    matcher_.overflowed()) {
		failed_ = true;
		return false;
	}
	return true;
}

} /* namespace cinder */
