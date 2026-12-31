/*
 * Cinder: text/grammar/schema_object_dp.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cerrno>
#include <map>

namespace cinder::grammar_internal
{

int compile_object_entries(GrammarBuilder &b, const ObjectEntriesSpec &spec,
                           GrammarBuilder::Seq &out, bool &unsat, std::string &err_msg)
{
	constexpr size_t kMaxObjDpStates = 4096u;
	unsat = false;
	err_msg.clear();

	auto push_opt_ref = [](GrammarBuilder::Seq &s, int64_t r) {
		if (r >= 0)
			s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(r)));
	};

	/* Fast path when no dependentRequired and no minProperties/maxProperties bounds. */
	if (!spec.has_dep && spec.min_props == 0 && !spec.has_max_props) {
		int64_t first_next = -1, rest_next = -1, choose_next = -1;
		if (spec.has_extra) {
			GrammarBuilder::Seq kva{GrammarBuilder::ref(spec.extra_entry_rule)};
			const uint32_t a_rest = b.add_rule();
			b.add_alt(a_rest, {});
			GrammarBuilder::Seq s = spec.sep;
			GrammarBuilder::append(s, kva);
			s.push_back(GrammarBuilder::ref(a_rest));
			b.add_alt(a_rest, std::move(s));
			const uint32_t choose_addl = b.add_rule();
			GrammarBuilder::Seq ca = kva;
			ca.push_back(GrammarBuilder::ref(a_rest));
			b.add_alt(choose_addl, std::move(ca));
			const uint32_t a_first = b.add_rule();
			b.add_alt(a_first, {});
			GrammarBuilder::Seq f = kva;
			f.push_back(GrammarBuilder::ref(a_rest));
			b.add_alt(a_first, std::move(f));
			first_next = a_first;
			rest_next = a_rest;
			choose_next = choose_addl;
		}
		std::vector<uint8_t> opt_tail(spec.kv.size() + 1u, 1u);
		for (size_t ii = spec.kv.size(); ii-- > 0;)
			opt_tail[ii] = opt_tail[ii + 1u] && !spec.key_req[ii];
		for (size_t ii = spec.kv.size(); ii-- > 0;) {
			const bool req = spec.key_req[ii] != 0u;
			const uint32_t choose = b.add_rule();
			GrammarBuilder::Seq cs = spec.kv[ii];
			push_opt_ref(cs, rest_next);
			b.add_alt(choose, std::move(cs));
			if (!req && choose_next >= 0)
				b.add_alt(choose, {GrammarBuilder::ref(
							  static_cast<uint32_t>(choose_next))});
			const uint32_t rest = b.add_rule();
			if (opt_tail[ii])
				b.add_alt(rest, {});
			GrammarBuilder::Seq rs = spec.sep;
			rs.push_back(GrammarBuilder::ref(choose));
			b.add_alt(rest, std::move(rs));
			const uint32_t first = b.add_rule();
			GrammarBuilder::Seq fs = spec.kv[ii];
			push_opt_ref(fs, rest_next);
			b.add_alt(first, std::move(fs));
			if (!req) {
				GrammarBuilder::Seq skip;
				push_opt_ref(skip, first_next);
				b.add_alt(first, std::move(skip));
			}
			first_next = first;
			rest_next = rest;
			choose_next = choose;
		}
		out.push_back(b.byte('{'));
		out.push_back(spec.ws);
		push_opt_ref(out, first_next);
		out.push_back(spec.ws);
		out.push_back(b.byte('}'));
		if (b.over_budget()) {
			unsat = false;
			err_msg = "object constraints exceed grammar size limits";
			return -E2BIG;
		}
		return 0;
	}

	/* Special case: maxProperties == 0 (already verified n_req == 0 && spec.min_props == 0). */
	if (spec.has_max_props && spec.max_props == 0) {
		out.push_back(b.byte('{'));
		out.push_back(spec.ws);
		out.push_back(b.byte('}'));
		return 0;
	}

	/*
	 * Unified memoized DP for minProperties / maxProperties + dependentRequired.
	 * Sentinel values: kDead = -1 (no valid completion), kEps = -2 (empty completion).
	 */
	constexpr int64_t kDead = -1;
	constexpr int64_t kEps = -2;
	const uint8_t c_sat = static_cast<uint8_t>(
		spec.has_max_props ? spec.max_props : std::max<int64_t>(1, spec.min_props));

	std::vector<uint8_t> req_after(spec.kv.size() + 1u, 0u);
	for (size_t ii = spec.kv.size(); ii-- > 0;)
		req_after[ii] =
			static_cast<uint8_t>(req_after[ii + 1u] + (spec.key_req[ii] ? 1u : 0u));

	struct DpKey {
		uint32_t i;
		uint8_t c;
		uint16_t must;
		uint16_t forbid;
		bool operator<(const DpKey &o) const
		{
			if (i != o.i)
				return i < o.i;
			if (c != o.c)
				return c < o.c;
			if (must != o.must)
				return must < o.must;
			return forbid < o.forbid;
		}
	};
	struct DpVal {
		int64_t first = kDead;  /* valid when c == 0 */
		int64_t rest = kDead;   /* valid when c >= 1 */
		int64_t choose = kDead; /* valid when c >= 1 */
	};
	std::map<DpKey, DpVal> memo;
	bool dp_overflow = false;

	auto solve = [&](auto &&self, uint32_t i, uint8_t c, uint16_t must,
	                 uint16_t forbid) -> DpVal {
		if (dp_overflow || (must & forbid) != 0u)
			return {};
		const DpKey key{i, c, must, forbid};
		if (auto it = memo.find(key); it != memo.end())
			return it->second;
		if (memo.size() >= kMaxObjDpStates) {
			dp_overflow = true;
			return {};
		}
		DpVal res;
		if (i == spec.kv.size()) {
			if (must != 0u) {
				memo.emplace(key, res);
				return res;
			}
			const uint32_t need_min =
				(static_cast<int64_t>(c) < spec.min_props)
					? static_cast<uint32_t>(spec.min_props -
			                                        static_cast<int64_t>(c))
					: 0u;
			const uint32_t allow_max =
				spec.has_max_props ? static_cast<uint32_t>(spec.max_props -
			                                                   static_cast<int64_t>(c))
						   : kGrammarRepInf;
			if (c == 0u) {
				if (!spec.has_extra) {
					res.first = (need_min == 0u) ? kEps : kDead;
				} else if (need_min <= allow_max) {
					res.first =
						(allow_max == 0u)
							? kEps
							: static_cast<int64_t>(b.repeat_rule(
								  {GrammarBuilder::ref(
									  spec.extra_entry_rule)},
								  spec.sep, need_min, allow_max));
				}
			} else {
				if (!spec.has_extra) {
					res.choose = kDead;
					res.rest = (need_min == 0u) ? kEps : kDead;
				} else if (need_min <= allow_max) {
					if (allow_max >= 1u) {
						const uint32_t c_rule = b.add_rule();
						GrammarBuilder::Seq cs{
							GrammarBuilder::ref(spec.extra_entry_rule)};
						const uint32_t rem_min =
							need_min > 0u ? (need_min - 1u) : 0u;
						const uint32_t rem_max = allow_max == kGrammarRepInf
						                                 ? kGrammarRepInf
						                                 : (allow_max - 1u);
						if (rem_max > 0u) {
							GrammarBuilder::Seq tail_it = spec.sep;
							tail_it.push_back(GrammarBuilder::ref(
								spec.extra_entry_rule));
							cs.push_back(GrammarBuilder::ref(
								b.repeat_rule(tail_it, {}, rem_min,
							                      rem_max)));
						}
						b.add_alt(c_rule, std::move(cs));
						res.choose = static_cast<int64_t>(c_rule);
					}
					if (need_min == 0u && res.choose == kDead) {
						res.rest = kEps;
					} else if (res.choose >= 0) {
						const uint32_t r_rule = b.add_rule();
						if (need_min == 0u)
							b.add_alt(r_rule, {});
						GrammarBuilder::Seq rs = spec.sep;
						rs.push_back(GrammarBuilder::ref(
							static_cast<uint32_t>(res.choose)));
						b.add_alt(r_rule, std::move(rs));
						res.rest = static_cast<int64_t>(r_rule);
					}
				}
			}
			memo.emplace(key, res);
			return res;
		}

		const int bit = spec.dep_bit[i];
		const uint16_t bmask = (bit >= 0) ? static_cast<uint16_t>(1u << bit) : uint16_t{0u};
		const bool forced_take = (spec.key_req[i] != 0u) || ((must & bmask) != 0u);
		const bool forced_skip = (forbid & bmask) != 0u;
		const bool can_take =
			!forced_skip &&
			(!spec.has_max_props || static_cast<int64_t>(c) + 1 <= spec.max_props);
		const bool can_skip = !forced_take;

		const uint16_t clear_i = static_cast<uint16_t>(~bmask);
		const uint8_t next_c =
			spec.has_max_props
				? static_cast<uint8_t>(c + 1u)
				: static_cast<uint8_t>(std::min<uint32_t>(c + 1u, c_sat));

		int64_t take_rest = kDead;
		if (can_take) {
			const uint16_t nm =
				static_cast<uint16_t>((must & clear_i) | spec.must_on_take[i]);
			const uint16_t nf = static_cast<uint16_t>(forbid & clear_i);
			take_rest = self(self, i + 1u, next_c, nm, nf).rest;
		}

		if (c == 0u) {
			int64_t skip_first = kDead;
			if (can_skip) {
				const uint16_t nm = static_cast<uint16_t>(must & clear_i);
				const uint16_t nf = static_cast<uint16_t>((forbid & clear_i) |
				                                          spec.forbid_on_skip[i]);
				skip_first = self(self, i + 1u, 0u, nm, nf).first;
			}
			if (take_rest != kDead || skip_first != kDead) {
				if (take_rest == kDead) {
					res.first = skip_first;
				} else {
					const uint32_t f_rule = b.add_rule();
					GrammarBuilder::Seq fs = spec.kv[i];
					if (take_rest >= 0)
						fs.push_back(GrammarBuilder::ref(
							static_cast<uint32_t>(take_rest)));
					b.add_alt(f_rule, std::move(fs));
					if (skip_first == kEps)
						b.add_alt(f_rule, {});
					else if (skip_first >= 0)
						b.add_alt(f_rule, {GrammarBuilder::ref(
									  static_cast<uint32_t>(
										  skip_first))});
					res.first = static_cast<int64_t>(f_rule);
				}
			}
		} else {
			int64_t skip_choose = kDead;
			if (can_skip) {
				const uint16_t nm = static_cast<uint16_t>(must & clear_i);
				const uint16_t nf = static_cast<uint16_t>((forbid & clear_i) |
				                                          spec.forbid_on_skip[i]);
				skip_choose = self(self, i + 1u, c, nm, nf).choose;
			}
			if (take_rest != kDead && skip_choose != kDead) {
				const uint32_t c_rule = b.add_rule();
				GrammarBuilder::Seq cs = spec.kv[i];
				if (take_rest >= 0)
					cs.push_back(GrammarBuilder::ref(
						static_cast<uint32_t>(take_rest)));
				b.add_alt(c_rule, std::move(cs));
				b.add_alt(c_rule, {GrammarBuilder::ref(
							  static_cast<uint32_t>(skip_choose))});
				res.choose = static_cast<int64_t>(c_rule);
			} else if (take_rest != kDead) {
				const uint32_t c_rule = b.add_rule();
				GrammarBuilder::Seq cs = spec.kv[i];
				if (take_rest >= 0)
					cs.push_back(GrammarBuilder::ref(
						static_cast<uint32_t>(take_rest)));
				b.add_alt(c_rule, std::move(cs));
				res.choose = static_cast<int64_t>(c_rule);
			} else if (skip_choose != kDead) {
				res.choose = skip_choose;
			}

			const bool can_stop = (static_cast<int64_t>(c) >= spec.min_props) &&
			                      (must == 0u) && (req_after[i] == 0u);
			if (can_stop && res.choose == kDead) {
				res.rest = kEps;
			} else if (res.choose >= 0) {
				const uint32_t r_rule = b.add_rule();
				if (can_stop)
					b.add_alt(r_rule, {});
				GrammarBuilder::Seq rs = spec.sep;
				rs.push_back(
					GrammarBuilder::ref(static_cast<uint32_t>(res.choose)));
				b.add_alt(r_rule, std::move(rs));
				res.rest = static_cast<int64_t>(r_rule);
			}
		}
		memo.emplace(key, res);
		return res;
	};

	const DpVal root_res = solve(solve, 0u, 0u, 0u, 0u);
	if (dp_overflow || b.over_budget()) {
		unsat = false;
		err_msg = "object constraints exceed grammar size limits";
		return -E2BIG;
	}
	if (root_res.first == kDead) {
		unsat = true;
		err_msg = "object constraints can never be satisfied";
		return -EINVAL;
	}

	out.push_back(b.byte('{'));
	out.push_back(spec.ws);
	if (root_res.first >= 0)
		out.push_back(GrammarBuilder::ref(static_cast<uint32_t>(root_res.first)));
	out.push_back(spec.ws);
	out.push_back(b.byte('}'));
	return 0;
}

} /* namespace cinder::grammar_internal */
