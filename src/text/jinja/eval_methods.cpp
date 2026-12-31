/*
 * Cinder: text/jinja/eval_methods.cpp
 */
#include "text/jinja/internal/jinja_runtime.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>

namespace cinder::jinja_internal
{

bool Evaluator::call_method(const BoundMethod &bm, const std::vector<JinjaVal> &pos,
                            const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out)
{
	const JinjaVal &recv = *bm.receiver;
	const std::string &m = bm.name;

	if (recv.kind == JinjaVal::Kind::String) {
		const JinjaStr &s = recv.str;
		if (m == "strip" || m == "lstrip" || m == "rstrip") {
			const std::string chars =
				(!pos.empty() && pos[0].kind == JinjaVal::Kind::String)
					? pos[0].str.flat()
					: std::string();
			out = JinjaVal::make_string(
				s.strip_chars(chars, m != "rstrip", m != "lstrip"));
			return true;
		}
		if (m == "lower") {
			out = JinjaVal::make_string(s.map_ascii_case(0));
			return true;
		}
		if (m == "upper") {
			out = JinjaVal::make_string(s.map_ascii_case(1));
			return true;
		}
		if (m == "title") {
			out = JinjaVal::make_string(s.map_ascii_case(2));
			return true;
		}
		if (m == "capitalize") {
			out = JinjaVal::make_string(s.map_ascii_case(3));
			return true;
		}
		if (m == "startswith" || m == "endswith") {
			const std::string f = s.flat();
			auto check_one = [&](const std::string &p) {
				if (f.size() < p.size())
					return false;
				return (m == "startswith")
				               ? (f.compare(0u, p.size(), p) == 0)
				               : (f.compare(f.size() - p.size(), p.size(), p) == 0);
			};
			bool hit = false;
			if (!pos.empty()) {
				if (pos[0].kind == JinjaVal::Kind::String) {
					hit = check_one(pos[0].str.flat());
				} else if ((pos[0].kind == JinjaVal::Kind::Tuple ||
				            pos[0].kind == JinjaVal::Kind::List) &&
				           pos[0].list) {
					for (const JinjaVal &e : *pos[0].list) {
						if (e.kind == JinjaVal::Kind::String &&
						    check_one(e.str.flat())) {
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
			const JinjaStr new_s = val_to_str(pos[1]);
			const int64_t cnt = (pos.size() >= 3u) ? pos[2].ival : -1;
			bool overflow = false;
			JinjaStr res = s.replace_sub(old_s, new_s, cnt, limits_.max_output_bytes,
			                             overflow);
			if (overflow) {
				fail(-E2BIG, "str.replace() exceeded max_output_bytes");
				return false;
			}
			out = JinjaVal::make_string(std::move(res));
			return true;
		}
		if (m == "split" || m == "rsplit") {
			const std::string f = s.flat();
			const bool has_sep = !pos.empty() && pos[0].kind == JinjaVal::Kind::String;
			const int64_t maxsp = (pos.size() >= 2u) ? pos[1].ival : -1;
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
							parts.push_back(JinjaVal::make_string(
								s.slice_bytes(i, f.size() - i)));
							break;
						}
						const size_t a = i;
						while (i < f.size() && !is_ws_char(f[i]))
							i++;
						parts.push_back(JinjaVal::make_string(
							s.slice_bytes(a, i - a)));
						splits++;
					}
				} else {
					/* rsplit whitespace */
					size_t end = f.size();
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
							parts.push_back(JinjaVal::make_string(
								s.slice_bytes(a, end - a)));
							break;
						}
						size_t a = end;
						while (a > 0u && !is_ws_char(f[a - 1u]))
							a--;
						parts.push_back(JinjaVal::make_string(
							s.slice_bytes(a, end - a)));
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
					size_t p = 0u;
					int64_t splits = 0;
					for (;;) {
						if (maxsp >= 0 && splits >= maxsp) {
							parts.push_back(JinjaVal::make_string(
								s.slice_bytes(p, f.size() - p)));
							break;
						}
						const size_t hit = f.find(sep, p);
						if (hit == std::string::npos) {
							parts.push_back(JinjaVal::make_string(
								s.slice_bytes(p, f.size() - p)));
							break;
						}
						parts.push_back(JinjaVal::make_string(
							s.slice_bytes(p, hit - p)));
						p = hit + sep.size();
						splits++;
					}
				} else {
					size_t end = f.size();
					int64_t splits = 0;
					for (;;) {
						if (maxsp >= 0 && splits >= maxsp) {
							parts.push_back(JinjaVal::make_string(
								s.slice_bytes(0u, end)));
							break;
						}
						const size_t hit =
							(end >= sep.size())
								? f.rfind(sep, end - sep.size())
								: std::string::npos;
						if (hit == std::string::npos) {
							parts.push_back(JinjaVal::make_string(
								s.slice_bytes(0u, end)));
							break;
						}
						parts.push_back(JinjaVal::make_string(
							s.slice_bytes(hit + sep.size(),
						                      end - (hit + sep.size()))));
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
					lines.push_back(JinjaVal::make_string(
						s.slice_bytes(p, f.size() - p)));
					break;
				}
				lines.push_back(JinjaVal::make_string(s.slice_bytes(p, nl - p)));
				p = (f[nl] == '\r' && nl + 1u < f.size() && f[nl + 1u] == '\n')
				            ? (nl + 2u)
				            : (nl + 1u);
			}
			out = JinjaVal::make_list(std::move(lines));
			return true;
		}
		if (m == "find" || m == "rfind") {
			const std::string f = s.flat();
			const std::string sub =
				pos.empty() ? std::string() : val_to_str(pos[0]).flat();
			const size_t hit = (m == "find") ? f.find(sub) : f.rfind(sub);
			out = JinjaVal::make_int(
				hit == std::string::npos ? -1 : static_cast<int64_t>(hit));
			return true;
		}
		if (m == "count") {
			const std::string f = s.flat();
			const std::string sub =
				pos.empty() ? std::string() : val_to_str(pos[0]).flat();
			int64_t cnt = 0;
			if (sub.empty()) {
				cnt = static_cast<int64_t>(f.size()) + 1;
			} else {
				for (size_t p = 0u; (p = f.find(sub, p)) != std::string::npos;
				     p += sub.size())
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
			size_t p = 0u;
			size_t auto_ix = 0u;
			while (p < f.size()) {
				const size_t lb = f.find('{', p);
				if (lb == std::string::npos) {
					res.append(s.slice_bytes(p, f.size() - p));
					if (res.byte_size() > limits_.max_output_bytes) {
						fail(-E2BIG,
						     "str.format() exceeded max_output_bytes");
						return false;
					}
					break;
				}
				res.append(s.slice_bytes(p, lb - p));
				if (lb + 1u < f.size() && f[lb + 1u] == '{') {
					res.append(s.slice_bytes(lb, 1u));
					p = lb + 2u;
					if (res.byte_size() > limits_.max_output_bytes) {
						fail(-E2BIG,
						     "str.format() exceeded max_output_bytes");
						return false;
					}
					continue;
				}
				const size_t rb = f.find('}', lb + 1u);
				if (rb == std::string::npos) {
					res.append(s.slice_bytes(lb, f.size() - lb));
					if (res.byte_size() > limits_.max_output_bytes) {
						fail(-E2BIG,
						     "str.format() exceeded max_output_bytes");
						return false;
					}
					break;
				}
				const std::string spec = f.substr(lb + 1u, rb - lb - 1u);
				if (spec.empty()) {
					if (auto_ix < pos.size())
						res.append(val_to_str(pos[auto_ix++]));
				} else if (std::isdigit(static_cast<unsigned char>(spec[0]))) {
					const size_t ix = static_cast<size_t>(
						std::strtoull(spec.c_str(), nullptr, 10));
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
				res.push_back(JinjaVal::make_tuple(
					{JinjaVal::make_string(kv.first, false), kv.second}));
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
			out = JinjaVal::make_dict(std::move(d));
			return true;
		}
	}

	if ((recv.kind == JinjaVal::Kind::List || recv.kind == JinjaVal::Kind::Tuple) &&
	    recv.list) {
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
					    recv.list->size() >
					            limits_.max_eval_steps - seq.size()) {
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
				out = recv.cycler
				              ->items[recv.cycler->idx % recv.cycler->items.size()];
				recv.cycler->idx++;
			}
			return true;
		}
		if (m == "reset") {
			recv.cycler->idx = 0u;
			out = JinjaVal::make_none();
			return true;
		}
	}

	fail(-EINVAL, "unsupported method '." + m + "()'");
	return false;
}

} /* namespace cinder::jinja_internal */
