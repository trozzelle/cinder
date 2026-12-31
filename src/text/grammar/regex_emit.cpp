/*
 * Cinder: text/grammar/regex_emit.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>

namespace cinder
{

namespace grammar_internal
{

using grammar_utf8::CpRange;
using grammar_utf8::CpSet;
using grammar_utf8::emit_utf8_cp_ranges;
using grammar_utf8::normalize_cp_set;

ByteSet hex_nibble_set(uint8_t lo, uint8_t hi)
{
	ByteSet s;
	for (uint8_t d = lo; d <= hi; d++) {
		if (d < 10u) {
			s.set(static_cast<uint8_t>('0' + d));
		} else {
			s.set(static_cast<uint8_t>('a' + (d - 10u)));
			s.set(static_cast<uint8_t>('A' + (d - 10u)));
		}
	}
	return s;
}

void emit_same_len_hex(GrammarBuilder &b, const uint8_t *lo, const uint8_t *hi, size_t len,
                       GrammarBuilder::Seq prefix, std::vector<GrammarBuilder::Seq> &out)
{
	if (len == 0u) {
		out.push_back(std::move(prefix));
		return;
	}
	if (len == 1u) {
		prefix.push_back(b.chars(hex_nibble_set(lo[0], hi[0])));
		out.push_back(std::move(prefix));
		return;
	}
	if (lo[0] == hi[0]) {
		prefix.push_back(b.chars(hex_nibble_set(lo[0], lo[0])));
		emit_same_len_hex(b, lo + 1, hi + 1, len - 1u, std::move(prefix), out);
		return;
	}
	bool lo_min = true, hi_max = true;
	for (size_t i = 1u; i < len; i++) {
		lo_min = lo_min && (lo[i] == 0u);
		hi_max = hi_max && (hi[i] == 15u);
	}
	uint8_t mid_lo = lo[0], mid_hi = hi[0];
	if (!lo_min) {
		uint8_t hi_sub[4] = {15u, 15u, 15u, 15u};
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.chars(hex_nibble_set(lo[0], lo[0])));
		emit_same_len_hex(b, lo + 1, hi_sub, len - 1u, std::move(p), out);
		mid_lo = static_cast<uint8_t>(lo[0] + 1u);
	}
	if (!hi_max)
		mid_hi = static_cast<uint8_t>(hi[0] - 1u);
	if (mid_lo <= mid_hi) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.chars(hex_nibble_set(mid_lo, mid_hi)));
		const ByteSet any_hex = hex_nibble_set(0u, 15u);
		for (size_t i = 1u; i < len; i++)
			p.push_back(b.chars(any_hex));
		out.push_back(std::move(p));
	}
	if (!hi_max) {
		uint8_t lo_sub[4] = {0u, 0u, 0u, 0u};
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.chars(hex_nibble_set(hi[0], hi[0])));
		emit_same_len_hex(b, lo_sub, hi + 1, len - 1u, std::move(p), out);
	}
}

void emit_json_u_hex_ranges(GrammarBuilder &b, const CpSet &ranges,
                            std::vector<GrammarBuilder::Seq> &out)
{
	/* Emit \uXXXX hex tails for control bytes (< 0x20) and BMP non-ASCII (0x80..0xFFFF \ surrogates). */
	static constexpr CpRange kEscBlocks[] = {
		{0x0000u, 0x001Fu},
		{0x0080u, 0xD7FFu},
		{0xE000u, 0xFFFFu},
	};
	for (const CpRange &r : ranges) {
		for (const CpRange &blk : kEscBlocks) {
			const uint32_t lo = std::max(r.lo, blk.lo);
			const uint32_t hi = std::min(r.hi, blk.hi);
			if (lo > hi)
				continue;
			const uint8_t lob[4] = {
				static_cast<uint8_t>((lo >> 12) & 0xFu),
				static_cast<uint8_t>((lo >> 8) & 0xFu),
				static_cast<uint8_t>((lo >> 4) & 0xFu),
				static_cast<uint8_t>(lo & 0xFu),
			};
			const uint8_t hib[4] = {
				static_cast<uint8_t>((hi >> 12) & 0xFu),
				static_cast<uint8_t>((hi >> 8) & 0xFu),
				static_cast<uint8_t>((hi >> 4) & 0xFu),
				static_cast<uint8_t>(hi & 0xFu),
			};
			emit_same_len_hex(b, lob, hib, 4u, {}, out);
		}
	}
}

int emit_regex_dfa(GrammarBuilder &b, const RegexDfa &dfa, bool json_string, uint32_t &out_rule,
                   std::string *err)
{
	const size_t n_states = dfa.trans.size();
	const uint32_t n_syms = static_cast<uint32_t>(dfa.alphabet.size());
	std::vector<uint32_t> rules(n_states);
	for (size_t u = 0u; u < n_states; u++)
		rules[u] = b.add_rule();

	auto extract_safe_ascii = [&](const CpSet &cs) -> ByteSet {
		ByteSet bs;
		const uint32_t min_c = json_string ? 0x20u : 0x00u;
		for (const CpRange &r : cs) {
			if (r.lo > 0x7Fu)
				break;
			const uint32_t lo = std::max(r.lo, min_c);
			const uint32_t hi = std::min(r.hi, 0x7Fu);
			for (uint32_t c = lo; c <= hi; c++) {
				if (json_string && (c == '"' || c == '\\'))
					continue;
				bs.set(static_cast<uint8_t>(c));
			}
		}
		return bs;
	};

	for (size_t u = 0u; u < n_states && !b.over_budget(); u++) {
		std::map<int, CpSet> by_target;
		for (uint32_t sym = 0u; sym < n_syms; sym++) {
			const int v = dfa.trans[u][sym];
			if (v < 0)
				continue;
			CpSet &dst = by_target[v];
			dst.insert(dst.end(), dfa.alphabet[sym].begin(), dfa.alphabet[sym].end());
		}
		for (auto &[v, cs] : by_target)
			normalize_cp_set(cs);

		ByteSet self_ascii;
		if (auto it = by_target.find(static_cast<int>(u)); it != by_target.end())
			self_ascii = extract_safe_ascii(it->second);

		uint32_t src_rule = rules[u];
		if (!self_ascii.empty()) {
			src_rule = b.add_rule();
			b.add_alt(rules[u], {b.rep(self_ascii, 0u, kGrammarRepInf),
			                     GrammarBuilder::ref(src_rule)});
		}
		if (dfa.accept[u])
			b.add_alt(src_rule, {});

		std::vector<GrammarBuilder::Seq> esc_alts;
		std::vector<GrammarBuilder::Seq> u_alts;
		for (const auto &[v, cs] : by_target) {
			const uint32_t tgt = rules[static_cast<size_t>(v)];
			if (v != static_cast<int>(u)) {
				const ByteSet ascii = extract_safe_ascii(cs);
				if (!ascii.empty())
					b.add_alt(src_rule,
					          {b.chars(ascii), GrammarBuilder::ref(tgt)});
			}
			std::vector<GrammarBuilder::Seq> utf8_seqs;
			emit_utf8_cp_ranges(b, cs, utf8_seqs);
			for (auto &seq : utf8_seqs) {
				seq.push_back(GrammarBuilder::ref(tgt));
				b.add_alt(src_rule, std::move(seq));
			}
			if (json_string) {
				static constexpr struct {
					uint32_t cp;
					char esc;
				} kShortEsc[] = {
					{0x22u, '"'}, {0x5Cu, '\\'}, {0x2Fu, '/'}, {0x08u, 'b'},
					{0x0Cu, 'f'}, {0x0Au, 'n'},  {0x0Du, 'r'}, {0x09u, 't'},
				};
				for (const auto &se : kShortEsc) {
					if (contains_cp(cs, se.cp))
						esc_alts.push_back(
							{b.byte(static_cast<uint8_t>(se.esc)),
						         GrammarBuilder::ref(tgt)});
				}
				std::vector<GrammarBuilder::Seq> hex_seqs;
				emit_json_u_hex_ranges(b, cs, hex_seqs);
				for (auto &seq : hex_seqs) {
					seq.push_back(GrammarBuilder::ref(tgt));
					u_alts.push_back(std::move(seq));
				}
			}
		}
		if (!u_alts.empty()) {
			const uint32_t u_rule = b.alt_rule(std::move(u_alts));
			esc_alts.push_back({b.byte('u'), GrammarBuilder::ref(u_rule)});
		}
		if (!esc_alts.empty()) {
			const uint32_t esc_rule = b.alt_rule(std::move(esc_alts));
			b.add_alt(src_rule, {b.byte('\\'), GrammarBuilder::ref(esc_rule)});
		}
	}

	if (b.over_budget()) {
		set_err(err, "regex grammar exceeds size limits");
		return -E2BIG;
	}
	out_rule = rules[0];
	return 0;
}

} /* namespace grammar_internal */

using namespace grammar_internal;

int compile_regex_rule(GrammarBuilder &b, std::string_view pattern, const RegexCompileOptions &opts,
                       uint32_t &out_rule, std::string *err)
{
	RegexDfa dfa;
	int rc = compile_regex_to_dfa(pattern, opts, dfa, err);
	if (rc != 0)
		return rc;
	if (opts.min_length > 0 || opts.max_length >= 0) {
		RegexDfa prod;
		rc = intersect_dfa_length(dfa, opts.min_length, opts.max_length,
		                          opts.max_dfa_states, prod, err);
		if (rc != 0)
			return rc;
		dfa = std::move(prod);
	}
	if (!opts.forbid_substring.empty()) {
		RegexDfa safe;
		rc = dfa_forbid_substring(dfa, opts.forbid_substring,
		                          std::max(opts.max_dfa_states, 512u), safe, err);
		if (rc != 0)
			return rc;
		dfa = std::move(safe);
	}
	return emit_regex_dfa(b, dfa, opts.json_string, out_rule, err);
}

/* ------------------------------------------------------------------------ */
/* JsonSchemaCompiler                                                       */
/* ------------------------------------------------------------------------ */

} /* namespace cinder */
