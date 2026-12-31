/*
 * Cinder: text/grammar/schema_array.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cerrno>
#include <map>
#include <queue>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::compile_array(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	constexpr int64_t kMaxContainsBound = 16;
	constexpr size_t kMaxArrayDpStates = 2048u;

	int64_t min_items = 0, max_items = -1;
	if (const JsonValue *v = schema.find("minItems")) {
		if (!parse_nonneg_int(*v, min_items))
			return fail(-EINVAL, "'minItems' must be a non-negative integer");
	}
	if (const JsonValue *v = schema.find("maxItems")) {
		if (!parse_nonneg_int(*v, max_items))
			return fail(-EINVAL, "'maxItems' must be a non-negative integer");
	}
	if (max_items >= 0 && max_items < min_items)
		return fail_unsat("'maxItems' is smaller than 'minItems'");
	if (min_items > 4096 || max_items > 4096)
		return fail(-ENOTSUP, "array length bounds above 4096 are not supported");

	/* Validate minContains / maxContains even if contains is absent (invalid types still rejected). */
	int64_t min_contains = 1, max_contains = -1;
	bool has_min_contains = false, has_max_contains = false;
	if (const JsonValue *v = schema.find("minContains")) {
		if (!parse_nonneg_int(*v, min_contains))
			return fail(-EINVAL, "'minContains' must be a non-negative integer");
		has_min_contains = true;
	}
	if (const JsonValue *v = schema.find("maxContains")) {
		if (!parse_nonneg_int(*v, max_contains))
			return fail(-EINVAL, "'maxContains' must be a non-negative integer");
		has_max_contains = true;
	}

	const JsonValue *contains_raw = schema.find("contains");
	if (contains_raw) {
		if (min_contains > kMaxContainsBound || max_contains > kMaxContainsBound)
			return fail(-ENOTSUP,
			            "'minContains'/'maxContains' above 16 are not supported");
		if (has_max_contains && max_contains < min_contains)
			return fail_unsat("'maxContains' is smaller than 'minContains'");
		if (max_items >= 0 && min_contains > max_items)
			return fail_unsat("'minContains' exceeds 'maxItems'");
	} else {
		(void)has_min_contains;
	}

	const JsonValue *prefix = schema.find("prefixItems");
	const JsonValue *items = schema.find("items");
	if (!prefix && items && items->is_array()) {
		prefix = items; /* draft-04 tuple form */
		items = schema.find("additionalItems");
	}
	if (prefix && !prefix->is_array())
		return fail(-EINVAL, "'prefixItems' must be an array");
	if (prefix && prefix->as_array().empty())
		prefix = nullptr; /* an empty tuple constrains nothing */

	bool extra_allowed = true;
	const JsonValue *extra_item_schema = nullptr;
	if (items) {
		if (items->is_bool()) {
			extra_allowed = items->as_bool();
		} else {
			extra_item_schema = items;
		}
	}

	const GElem ws = b_.json_ws();
	GrammarBuilder::Seq sep{ws, b_.byte(','), ws};

	/* Handle boolean contains shortcuts before full DP. */
	if (contains_raw) {
		const JsonValue *cr = resolve(*contains_raw);
		if (!cr)
			return err_rc_;
		if (cr->is_bool()) {
			if (cr->as_bool()) {
				/* Every element matches 'contains: true': tightens minItems / maxItems. */
				min_items = std::max(min_items, min_contains);
				if (has_max_contains)
					max_items = (max_items < 0)
					                    ? max_contains
					                    : std::min(max_items, max_contains);
				if (max_items >= 0 && max_items < min_items)
					return fail_unsat("'contains' bounds cannot be satisfied "
					                  "with 'minItems'/'maxItems'");
				contains_raw = nullptr;
			} else {
				/* No element matches 'contains: false'. */
				if (min_contains > 0)
					return fail_unsat("'contains': false with 'minContains' > "
					                  "0 can never be satisfied");
				contains_raw = nullptr;
			}
		}
	}
	/* Standard path when 'contains' is absent (or reduced to length bounds). */
	if (!contains_raw) {
		uint32_t item_rule = 0u;
		if (extra_allowed) {
			if (extra_item_schema) {
				int rc = compile(*extra_item_schema, item_rule);
				if (rc != 0)
					return rc;
			} else {
				item_rule = b_.json_value_rule();
			}
		}
		const uint32_t umax =
			max_items < 0 ? kGrammarRepInf : static_cast<uint32_t>(max_items);
		out.push_back(b_.byte('['));
		out.push_back(ws);
		if (!prefix) {
			if (!extra_allowed) {
				if (min_items > 0)
					return fail_unsat("'items': false with 'minItems' > 0 can "
					                  "never be satisfied");
			} else {
				out.push_back(GrammarBuilder::ref(
					b_.repeat_rule({GrammarBuilder::ref(item_rule)}, sep,
				                       static_cast<uint32_t>(min_items), umax)));
			}
		} else {
			const size_t k = prefix->as_array().size();
			std::vector<uint32_t> prules(k);
			for (size_t i = 0; i < k; i++) {
				int rc = compile(prefix->as_array()[i], prules[i]);
				if (rc != 0)
					return rc;
			}
			int64_t next = -1;
			if (extra_allowed && (umax == kGrammarRepInf || umax > k)) {
				const uint32_t emin =
					min_items > static_cast<int64_t>(k)
						? static_cast<uint32_t>(min_items -
				                                        static_cast<int64_t>(k))
						: 0u;
				const uint32_t emax = umax == kGrammarRepInf
				                              ? kGrammarRepInf
				                              : umax - static_cast<uint32_t>(k);
				GrammarBuilder::Seq it = sep;
				it.push_back(GrammarBuilder::ref(item_rule));
				next = b_.repeat_rule(it, {}, emin, emax);
			} else if (min_items > static_cast<int64_t>(k)) {
				return fail_unsat("'minItems' exceeds the tuple length while extra "
				                  "items are not allowed");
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
						s.push_back(GrammarBuilder::ref(
							static_cast<uint32_t>(next)));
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

	/*
	 * Bounded 'contains' / 'minContains' / 'maxContains' DP over (len_state, match_count).
	 * For each element position slot (prefix[0..k-1] and extra tail slot k), compile:
	 *   match_rule: allOf(pos_schema, contains)  (or -1 if unsatisfiable)
	 *   other_rule: pos_schema (if !has_max_contains) OR pos_schema ^ ~contains (if has_max_contains)
	 */
	const size_t k_prefix = prefix ? prefix->as_array().size() : 0u;
	struct SlotRules {
		int64_t match = -1;
		int64_t other = -1;
	};
	auto compile_slot = [&](const JsonValue *pos_schema, SlotRules &sr) -> int {
		/* Match rule: pos_schema ^ contains */
		{
			const JsonValue *m_schema = contains_raw;
			bool m_unsat = false;
			if (pos_schema) {
				auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
				JsonValue arr = JsonValue::make_array();
				arr.push_back(*pos_schema);
				arr.push_back(*contains_raw);
				(*combo)["allOf"] = std::move(arr);
				const JsonValue *cp = combo.get();
				owned_.push_back(std::move(combo));
				int rc = merge_all_of(*cp, m_schema, &m_unsat);
				if (rc != 0 && !m_unsat)
					return rc;
			}
			if (!m_unsat) {
				uint32_t r = 0u;
				int rc = try_compile_unsat(*m_schema, r, m_unsat);
				if (rc != 0)
					return rc;
				if (!m_unsat)
					sr.match = static_cast<int64_t>(r);
			}
		}
		/* Other rule: pos_schema (unbounded maxContains) OR pos_schema ^ ~contains (bounded maxContains). */
		if (!has_max_contains) {
			uint32_t r = 0u;
			if (pos_schema) {
				int rc = compile(*pos_schema, r);
				if (rc != 0)
					return rc;
			} else {
				r = b_.json_value_rule();
			}
			sr.other = static_cast<int64_t>(r);
		} else {
			const JsonValue *neg_schema = nullptr;
			bool neg_unsat = false;
			int rc = negate_contains_item(pos_schema, *contains_raw, neg_schema,
			                              neg_unsat);
			if (rc != 0)
				return rc;
			if (!neg_unsat) {
				uint32_t r = 0u;
				if (neg_schema) {
					rc = compile(*neg_schema, r);
					if (rc != 0)
						return rc;
				} else {
					r = b_.json_value_rule();
				}
				sr.other = static_cast<int64_t>(r);
			}
		}
		return 0;
	};

	std::vector<SlotRules> prefix_slots(k_prefix);
	for (size_t i = 0u; i < k_prefix; i++) {
		int rc = compile_slot(&prefix->as_array()[i], prefix_slots[i]);
		if (rc != 0)
			return rc;
	}
	SlotRules extra_slot;
	if (extra_allowed) {
		int rc = compile_slot(extra_item_schema, extra_slot);
		if (rc != 0)
			return rc;
	}

	const bool bounded_len = (max_items >= 0) || !extra_allowed;
	const int64_t eff_max_items =
		!extra_allowed
			? (max_items < 0
	                           ? static_cast<int64_t>(k_prefix)
	                           : std::min<int64_t>(max_items, static_cast<int64_t>(k_prefix)))
			: max_items;
	if (bounded_len && eff_max_items < min_items)
		return fail_unsat("'minItems' exceeds maximum allowed array length");
	if (bounded_len && min_contains > eff_max_items)
		return fail_unsat("'minContains' exceeds maximum allowed array length");

	const size_t n_len =
		bounded_len
			? static_cast<size_t>(eff_max_items + 1)
			: static_cast<size_t>(std::max<int64_t>({1, min_items,
	                                                         static_cast<int64_t>(k_prefix)}) +
	                                      1);
	const size_t m_cap = static_cast<size_t>(has_max_contains ? max_contains : min_contains);
	const size_t n_m = m_cap + 1u;
	if (n_len * n_m > kMaxArrayDpStates)
		return fail(-E2BIG, "array 'contains' state space exceeds grammar size limits");

	/* Build transition graph on states id = len * n_m + m and prune dead states backward. */
	const size_t n_states = n_len * n_m;
	struct Edge {
		size_t to;
		uint32_t item_rule;
	};
	std::vector<std::vector<Edge>> edges(n_states);
	std::vector<std::vector<size_t>> rev(n_states);
	std::vector<uint8_t> accept(n_states, 0u);

	for (size_t l = 0u; l < n_len; l++) {
		for (size_t m = 0u; m < n_m; m++) {
			const size_t u = l * n_m + m;
			if (static_cast<int64_t>(l) >= min_items &&
			    static_cast<int64_t>(m) >= min_contains)
				accept[u] = 1u;
			if (bounded_len && l == static_cast<size_t>(eff_max_items))
				continue;
			const SlotRules &sr = (l < k_prefix) ? prefix_slots[l] : extra_slot;
			const size_t nl = bounded_len ? (l + 1u) : std::min(l + 1u, n_len - 1u);
			/* Match transition: only needed while m < m_cap (or m < max_contains). */
			if (sr.match >= 0 && m < m_cap) {
				const size_t v = nl * n_m + (m + 1u);
				edges[u].push_back({v, static_cast<uint32_t>(sr.match)});
				rev[v].push_back(u);
			}
			/* Non-match / any transition: stays at m. */
			if (sr.other >= 0) {
				const size_t v = nl * n_m + m;
				edges[u].push_back({v, static_cast<uint32_t>(sr.other)});
				rev[v].push_back(u);
			}
		}
	}

	std::vector<uint8_t> live(n_states, 0u);
	std::queue<size_t> q;
	for (size_t u = 0u; u < n_states; u++) {
		if (accept[u]) {
			live[u] = 1u;
			q.push(u);
		}
	}
	while (!q.empty()) {
		const size_t v = q.front();
		q.pop();
		for (size_t u : rev[v]) {
			if (!live[u]) {
				live[u] = 1u;
				q.push(u);
			}
		}
	}
	if (!live[0])
		return fail_unsat("array 'contains' constraints can never be satisfied");

	std::vector<int64_t> state_rules(n_states, -1);
	for (size_t u = 0u; u < n_states; u++) {
		if (live[u])
			state_rules[u] = static_cast<int64_t>(b_.add_rule());
	}
	for (size_t l = 0u; l < n_len; l++) {
		for (size_t m = 0u; m < n_m; m++) {
			const size_t u = l * n_m + m;
			if (!live[u])
				continue;
			const uint32_t r = static_cast<uint32_t>(state_rules[u]);
			if (accept[u])
				b_.add_alt(r, {});
			for (const Edge &e : edges[u]) {
				if (!live[e.to])
					continue;
				GrammarBuilder::Seq s;
				if (l > 0u)
					GrammarBuilder::append(s, sep);
				s.push_back(GrammarBuilder::ref(e.item_rule));
				s.push_back(GrammarBuilder::ref(
					static_cast<uint32_t>(state_rules[e.to])));
				b_.add_alt(r, std::move(s));
			}
		}
	}
	if (b_.over_budget())
		return fail(-E2BIG, "array constraints exceed grammar size limits");

	out.push_back(b_.byte('['));
	out.push_back(ws);
	out.push_back(GrammarBuilder::ref(static_cast<uint32_t>(state_rules[0])));
	out.push_back(ws);
	out.push_back(b_.byte(']'));
	return 0;
}

} /* namespace cinder */
