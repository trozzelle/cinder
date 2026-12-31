/*
 * Cinder: text/jinja/eval_filters.cpp
 */
#include "text/jinja/internal/jinja_runtime.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace cinder::jinja_internal
{

bool Evaluator::apply_filter(const JinjaVal &v, const std::string &name,
                             const std::vector<JinjaVal> &pos,
                             const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out)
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
	if (name == "lower") {
		out = JinjaVal::make_string(val_to_str(v).map_ascii_case(0));
		return true;
	}
	if (name == "upper") {
		out = JinjaVal::make_string(val_to_str(v).map_ascii_case(1));
		return true;
	}
	if (name == "title") {
		out = JinjaVal::make_string(val_to_str(v).map_ascii_case(2));
		return true;
	}
	if (name == "capitalize") {
		out = JinjaVal::make_string(val_to_str(v).map_ascii_case(3));
		return true;
	}
	if (name == "length" || name == "count") {
		int64_t n = 0;
		if (v.kind == JinjaVal::Kind::String) {
			const auto offs = utf8_codepoint_offsets(v.str.flat());
			n = static_cast<int64_t>(offs.size() > 0u ? offs.size() - 1u : 0u);
		} else if ((v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple) &&
		           v.list) {
			n = static_cast<int64_t>(v.list->size());
		} else if ((v.kind == JinjaVal::Kind::Dict ||
		            v.kind == JinjaVal::Kind::Namespace) &&
		           v.dict) {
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
		else if (const JinjaVal *av = find_kw(kw, "attribute");
		         av && av->kind == JinjaVal::Kind::String)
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
		const int64_t cnt =
			(pos.size() >= 3u)
				? pos[2].ival
				: (find_kw(kw, "count") ? find_kw(kw, "count")->ival : -1);
		bool overflow = false;
		JinjaStr res =
			val_to_str(v).replace_sub(val_to_str(pos[0]).flat(), val_to_str(pos[1]),
		                                  cnt, limits_.max_output_bytes, overflow);
		if (overflow) {
			fail(-E2BIG, "replace filter exceeded max_output_bytes");
			return false;
		}
		out = JinjaVal::make_string(std::move(res));
		return true;
	}
	if (name == "selectattr" || name == "rejectattr" || name == "select" || name == "reject") {
		const bool is_attr = (name == "selectattr" || name == "rejectattr");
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
					const std::string part =
						(dot == std::string::npos)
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
		if (const JinjaVal *av = find_kw(kw, "attribute");
		    av && av->kind == JinjaVal::Kind::String) {
			const std::string attr = av->str.flat();
			const JinjaVal *def = find_kw(kw, "default");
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
		if (v.kind == JinjaVal::Kind::Int)
			out = v;
		else if (v.kind == JinjaVal::Kind::Bool)
			out = JinjaVal::make_int(v.bval ? 1 : 0);
		else if (v.kind == JinjaVal::Kind::Float)
			out = JinjaVal::make_int(static_cast<int64_t>(v.fval));
		else if (v.kind == JinjaVal::Kind::String) {
			const std::string f = v.str.flat();
			char *ep = nullptr;
			errno = 0;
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
			out = (ep != f.c_str() && *ep == '\0') ? JinjaVal::make_float(dv)
			                                       : JinjaVal::make_float(def);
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
			const auto offs = utf8_codepoint_offsets(f);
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
		if (const JinjaVal *av = find_kw(kw, "attribute");
		    av && av->kind == JinjaVal::Kind::String)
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
			int c = val_compare(ka, kb, ok);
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
		if ((v.kind == JinjaVal::Kind::Dict || v.kind == JinjaVal::Kind::Namespace) &&
		    v.dict) {
			res.reserve(v.dict->entries.size());
			for (const auto &kv : v.dict->entries)
				res.push_back(JinjaVal::make_tuple(
					{JinjaVal::make_string(kv.first, false), kv.second}));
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
		if (const JinjaVal *fv = find_kw(kw, "first"))
			first = fv->is_truthy();
		if (const JinjaVal *bv = find_kw(kw, "blank"))
			blank = bv->is_truthy();
		const JinjaStr s = val_to_str(v);
		const std::string f = s.flat();
		JinjaStr res;
		size_t p = 0u;
		size_t lnum = 0u;
		while (p < f.size()) {
			if (!tick())
				return false;
			const size_t nl = f.find('\n', p);
			const size_t end = (nl == std::string::npos) ? f.size() : (nl + 1u);
			const bool is_emp = (nl == p) || (end == p);
			if ((lnum > 0u || first) && (!is_emp || blank)) {
				if (prefix.byte_size() > limits_.max_output_bytes ||
				    res.byte_size() >
				            limits_.max_output_bytes - prefix.byte_size()) {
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
				case '&':
					esc += "&amp;";
					break;
				case '<':
					esc += "&lt;";
					break;
				case '>':
					esc += "&gt;";
					break;
				case '"':
					esc += "&#34;";
					break;
				case '\'':
					esc += "&#39;";
					break;
				default:
					esc.push_back(c);
					break;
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
			int c = val_compare(seq[i], best, ok);
			if (ok && ((name == "min" && c < 0) || (name == "max" && c > 0)))
				best = seq[i];
		}
		out = std::move(best);
		return true;
	}
	if (name == "sum") {
		std::vector<JinjaVal> seq;
		to_sequence(v, seq);
		double acc = 0.0;
		bool is_float = false;
		int64_t iacc = 0;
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
			const size_t step =
				(static_cast<uint64_t>(n) > limits_.max_eval_steps &&
			         pos.size() >= 2u)
					? 0u
					: static_cast<size_t>(std::min<uint64_t>(
						  static_cast<uint64_t>(n),
						  static_cast<uint64_t>(
							  std::numeric_limits<size_t>::max())));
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
							fail(-E2BIG,
							     "batch filter exceeded item limit");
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
			const size_t per = seq.size() / slices;
			const size_t rem = seq.size() % slices;
			size_t off = 0u;
			for (size_t s = 0u; s < slices; s++) {
				if (!tick())
					return false;
				const size_t take = per + (s < rem ? 1u : 0u);
				std::vector<JinjaVal> g(seq.begin() + static_cast<ptrdiff_t>(off),
				                        seq.begin() +
				                                static_cast<ptrdiff_t>(off + take));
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

} /* namespace cinder::jinja_internal */
