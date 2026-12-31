/*
 * Cinder: text/grammar/builder_finish.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cerrno>

namespace cinder
{

using namespace grammar_internal;

int GrammarBuilder::finish(uint32_t root, Grammar &out, std::string *err) const
{
	if (overflow_ || over_budget()) {
		set_err(err,
		        "grammar exceeds size limits (too many rules or repetition expansions)");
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
				for (uint32_t p = out.alt_starts[a];
				     out.elems[p].kind != GElemKind::End; p++) {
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
			for (uint32_t p = out.alt_starts[a]; out.elems[p].kind != GElemKind::End;
			     p++) {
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
			for (uint32_t p = out.alt_starts[a]; out.elems[p].kind != GElemKind::End;
			     p++) {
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
		                     " parse states per step (limit " +
		                     std::to_string(kMaxTopsPerState) +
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
					if (out.elems[p].kind != GElemKind::Ref ||
					    out.elems[p + 1u].kind != GElemKind::End)
						break;
					b = out.elems[p].arg;
				}
				if (is_union[b])
					return self(self, b, depth + 1);
				uint64_t f = rule_fan[b];
				for (uint32_t a = out.alt_begin[b]; a < out.alt_begin[b + 1u]; a++)
					for (uint32_t p = out.alt_starts[a];
					     out.elems[p].kind != GElemKind::End; p++)
						f = std::max(f, pos_fan[p]);
				return f;
			};
			uint64_t sum = 0u;
			for (uint32_t a = out.alt_begin[u]; a < out.alt_begin[u + 1u]; a++) {
				const uint32_t p = out.alt_starts[a];
				const bool single_ref = out.elems[p].kind == GElemKind::Ref &&
				                        out.elems[p + 1u].kind == GElemKind::End;
				sum = sat_add(sum, single_ref ? entry_fan(out.elems[p].arg)
				                              : pos_fan[p]);
			}
			usum[u] = sum;
			return sum;
		};
		for (uint32_t u : union_rules_) {
			if (u >= nr)
				continue;
			const uint64_t sum = union_sum(union_sum, u, 0);
			if (sum > kMaxTopsPerState) {
				set_err(err,
				        "grammar is too ambiguous: anyOf branches can need up to " +
				                std::to_string(sum) +
				                " parse states per step together (limit " +
				                std::to_string(kMaxTopsPerState) +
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

int finish_grammar_root(GrammarBuilder &b, uint32_t answer, const GrammarRootOptions &opts,
                        Grammar &out, std::string *err)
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

} /* namespace cinder */
