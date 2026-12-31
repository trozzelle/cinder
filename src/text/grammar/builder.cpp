/*
 * Cinder: text/grammar/builder.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace cinder
{

namespace grammar_internal
{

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

} /* namespace grammar_internal */

using namespace grammar_internal;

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

GrammarBuilder::Snapshot GrammarBuilder::snapshot() const
{
	Snapshot s;
	s.n_rules = rules_.size();
	s.n_sets = sets_.size();
	s.n_patterns = patterns_.size();
	s.n_elems = n_elems_;
	s.overflow = overflow_;
	s.n_union_rules = union_rules_.size();
	s.ws_rule = ws_rule_;
	s.string_rule = string_rule_;
	s.number_rule = number_rule_;
	s.esc_rule = esc_rule_;
	s.string_tail_rule = string_tail_rule_;
	s.opt_frac_rule = opt_frac_rule_;
	s.char_unit_rule = char_unit_rule_;
	s.integer_rule = integer_rule_;
	s.value_rule = value_rule_;
	s.object_rule = object_rule_;
	s.array_rule = array_rule_;
	return s;
}

void GrammarBuilder::restore(const Snapshot &s)
{
	rules_.resize(s.n_rules);
	for (size_t i = s.n_sets; i < sets_.size(); i++)
		set_ids_.erase(sets_[i]);
	sets_.resize(s.n_sets);
	patterns_.resize(s.n_patterns);
	n_elems_ = s.n_elems;
	overflow_ = s.overflow;
	union_rules_.resize(s.n_union_rules);
	ws_rule_ = s.ws_rule;
	string_rule_ = s.string_rule;
	number_rule_ = s.number_rule;
	esc_rule_ = s.esc_rule;
	string_tail_rule_ = s.string_tail_rule;
	opt_frac_rule_ = s.opt_frac_rule;
	char_unit_rule_ = s.char_unit_rule;
	integer_rule_ = s.integer_rule;
	value_rule_ = s.value_rule;
	object_rule_ = s.object_rule;
	array_rule_ = s.array_rule;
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
	if (chain_len > kMaxRules ||
	    static_cast<size_t>(max) * (item.size() + sep.size() + 1u) > kMaxElems) {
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
		size_t lo, hi, depth;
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
		size_t lo, hi, depth;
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
	ByteSet nonsurr_hi =
		digit_set(); /* first hex digit of a non-surrogate code unit: 0-9 a-c e-f */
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
	add_alt(esc,
	        {byte('\\'), byte('u'), chars(nonsurr_hi), chars(hex), chars(hex), chars(hex)});
	add_alt(esc, {byte('\\'), byte('u'), chars(d_set), chars(range_set('0', '7')), chars(hex),
	              chars(hex)});
	add_alt(esc, {byte('\\'), byte('u'), chars(d_set), chars(hi_surr), chars(hex), chars(hex),
	              byte('\\'), byte('u'), chars(d_set), chars(lo_surr), chars(hex), chars(hex)});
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
		add_alt(mtail, {ws, byte(','), ws, ref(string_rule_), ws, byte(':'), ws, ref(inner),
		                ref(mtail)});
		add_alt(obj, {byte('{'), ws, byte('}')});
		add_alt(obj, {byte('{'), ws, ref(string_rule_), ws, byte(':'), ws, ref(inner),
		              ref(mtail), ws, byte('}')});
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
			value_rule_ = val;
			object_rule_ = obj;
			array_rule_ = arr;
		}
	}
}

uint32_t GrammarBuilder::json_string_rule()
{
	build_json_value_rules();
	return string_rule_;
}
uint32_t GrammarBuilder::json_number_rule()
{
	build_json_value_rules();
	return number_rule_;
}
uint32_t GrammarBuilder::json_integer_rule()
{
	build_json_value_rules();
	return integer_rule_;
}
uint32_t GrammarBuilder::json_value_rule()
{
	build_json_value_rules();
	return value_rule_;
}
uint32_t GrammarBuilder::json_object_rule()
{
	build_json_value_rules();
	return object_rule_;
}
uint32_t GrammarBuilder::json_array_rule()
{
	build_json_value_rules();
	return array_rule_;
}
uint32_t GrammarBuilder::json_opt_frac_rule()
{
	build_json_value_rules();
	return opt_frac_rule_;
}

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
	add_alt(char_unit_rule_,
	        {chars(range_set(0xF0, 0xF4)), chars(cont), chars(cont), chars(cont)});
	return char_unit_rule_;
}

} /* namespace cinder */
