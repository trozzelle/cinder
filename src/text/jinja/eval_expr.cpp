/*
 * Cinder: text/jinja/eval_expr.cpp
 */
#include "text/jinja/internal/jinja_runtime.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace cinder::jinja_internal
{

bool Evaluator::eval_call_args(const CallArgs &ca, std::vector<JinjaVal> &pos_out,
                               std::vector<std::pair<std::string, JinjaVal>> &kw_out)
{
	pos_out.clear();
	kw_out.clear();
	pos_out.reserve(ca.pos.size());
	for (const ExprPtr &e : ca.pos) {
		JinjaVal v;
		if (!eval_expr(e, v))
			return false;
		pos_out.push_back(std::move(v));
	}
	kw_out.reserve(ca.kw.size());
	for (const KwArg &ka : ca.kw) {
		JinjaVal v;
		if (!eval_expr(ka.value, v))
			return false;
		kw_out.emplace_back(ka.name, std::move(v));
	}
	return true;
}

const JinjaVal *Evaluator::find_kw(const std::vector<std::pair<std::string, JinjaVal>> &kw,
                                   std::string_view name)
{
	for (const auto &kv : kw) {
		if (kv.first == name)
			return &kv.second;
	}
	return nullptr;
}

bool Evaluator::get_attr(const JinjaVal &obj, const std::string &attr, JinjaVal &out)
{
	if (obj.kind == JinjaVal::Kind::Undefined || obj.kind == JinjaVal::Kind::None) {
		out = JinjaVal::make_undefined();
		return true;
	}
	if (obj.kind == JinjaVal::Kind::Namespace) {
		if (obj.dict) {
			if (const JinjaVal *v = obj.dict->find(attr)) {
				out = *v;
				return true;
			}
		}
		out = JinjaVal::make_undefined();
		return true;
	}
	if (obj.kind == JinjaVal::Kind::Dict) {
		/* Jinja2 resolves dict built-in methods before key lookup on dot access. */
		if (attr == "get" || attr == "items" || attr == "keys" || attr == "values" ||
		    attr == "pop" || attr == "update" || attr == "copy") {
			out = JinjaVal{};
			out.kind = JinjaVal::Kind::BoundMethod;
			out.method = std::make_shared<BoundMethod>(
				BoundMethod{std::make_shared<JinjaVal>(obj), attr});
			return true;
		}
		if (obj.dict) {
			if (const JinjaVal *v = obj.dict->find(attr)) {
				out = *v;
				return true;
			}
		}
		out = JinjaVal::make_undefined();
		return true;
	}
	if (obj.kind == JinjaVal::Kind::String) {
		if (attr == "strip" || attr == "lstrip" || attr == "rstrip" || attr == "split" ||
		    attr == "rsplit" || attr == "splitlines" || attr == "startswith" ||
		    attr == "endswith" || attr == "replace" || attr == "lower" || attr == "upper" ||
		    attr == "title" || attr == "capitalize" || attr == "find" || attr == "rfind" ||
		    attr == "count" || attr == "join" || attr == "format" || attr == "isdigit" ||
		    attr == "isalpha" || attr == "isalnum") {
			out = JinjaVal{};
			out.kind = JinjaVal::Kind::BoundMethod;
			out.method = std::make_shared<BoundMethod>(
				BoundMethod{std::make_shared<JinjaVal>(obj), attr});
			return true;
		}
		out = JinjaVal::make_undefined();
		return true;
	}
	if (obj.kind == JinjaVal::Kind::List || obj.kind == JinjaVal::Kind::Tuple) {
		if (attr == "append" || attr == "extend" || attr == "pop" || attr == "copy" ||
		    attr == "index" || attr == "count") {
			out = JinjaVal{};
			out.kind = JinjaVal::Kind::BoundMethod;
			out.method = std::make_shared<BoundMethod>(
				BoundMethod{std::make_shared<JinjaVal>(obj), attr});
			return true;
		}
		/* Support numeric tuple/list index via dot, e.g. x.0 */
		if (!attr.empty() && std::isdigit(static_cast<unsigned char>(attr[0]))) {
			const size_t idx =
				static_cast<size_t>(std::strtoull(attr.c_str(), nullptr, 10));
			if (obj.list && idx < obj.list->size()) {
				out = (*obj.list)[idx];
				return true;
			}
		}
		out = JinjaVal::make_undefined();
		return true;
	}
	if (obj.kind == JinjaVal::Kind::Cycler && obj.cycler) {
		if (attr == "next" || attr == "reset") {
			out = JinjaVal{};
			out.kind = JinjaVal::Kind::BoundMethod;
			out.method = std::make_shared<BoundMethod>(
				BoundMethod{std::make_shared<JinjaVal>(obj), attr});
			return true;
		}
		if (attr == "current") {
			out = obj.cycler->items.empty()
			              ? JinjaVal::make_undefined()
			              : obj.cycler
			                        ->items[obj.cycler->idx % obj.cycler->items.size()];
			return true;
		}
	}
	out = JinjaVal::make_undefined();
	return true;
}

bool Evaluator::get_subscript(const JinjaVal &obj, const JinjaVal &idx, JinjaVal &out)
{
	if (obj.kind == JinjaVal::Kind::Undefined || obj.kind == JinjaVal::Kind::None) {
		out = JinjaVal::make_undefined();
		return true;
	}
	if (obj.kind == JinjaVal::Kind::Dict || obj.kind == JinjaVal::Kind::Namespace) {
		const std::string k = (idx.kind == JinjaVal::Kind::String) ? idx.str.flat()
		                                                           : val_to_str(idx).flat();
		if (obj.dict) {
			if (const JinjaVal *v = obj.dict->find(k)) {
				out = *v;
				return true;
			}
		}
		out = JinjaVal::make_undefined();
		return true;
	}
	if (obj.kind == JinjaVal::Kind::List || obj.kind == JinjaVal::Kind::Tuple) {
		if (!obj.list ||
		    (idx.kind != JinjaVal::Kind::Int && idx.kind != JinjaVal::Kind::Bool)) {
			out = JinjaVal::make_undefined();
			return true;
		}
		int64_t i = (idx.kind == JinjaVal::Kind::Bool) ? (idx.bval ? 1 : 0) : idx.ival;
		const int64_t n = static_cast<int64_t>(obj.list->size());
		if (i < 0)
			i += n;
		if (i < 0 || i >= n) {
			out = JinjaVal::make_undefined();
			return true;
		}
		out = (*obj.list)[static_cast<size_t>(i)];
		return true;
	}
	if (obj.kind == JinjaVal::Kind::String) {
		if (idx.kind != JinjaVal::Kind::Int && idx.kind != JinjaVal::Kind::Bool) {
			out = JinjaVal::make_undefined();
			return true;
		}
		const std::string f = obj.str.flat();
		const auto offs = utf8_codepoint_offsets(f);
		const int64_t n = static_cast<int64_t>(offs.size()) - 1;
		int64_t i = (idx.kind == JinjaVal::Kind::Bool) ? (idx.bval ? 1 : 0) : idx.ival;
		if (i < 0)
			i += n;
		if (i < 0 || i >= n) {
			out = JinjaVal::make_undefined();
			return true;
		}
		out = JinjaVal::make_string(obj.str.slice_bytes(
			offs[static_cast<size_t>(i)],
			offs[static_cast<size_t>(i + 1)] - offs[static_cast<size_t>(i)]));
		return true;
	}
	out = JinjaVal::make_undefined();
	return true;
}

bool Evaluator::eval_slice(const ExprPtr &e, JinjaVal &out)
{
	JinjaVal obj;
	if (!eval_expr(e->items[0], obj))
		return false;
	int64_t step = 1;
	if (e->has_slice_step) {
		JinjaVal sv;
		if (!eval_expr(e->third, sv))
			return false;
		if (sv.kind != JinjaVal::Kind::None && sv.kind != JinjaVal::Kind::Undefined)
			step = sv.ival;
	}
	if (step == 0) {
		fail(-EINVAL, "slice step cannot be zero");
		return false;
	}
	bool has_start = false, has_stop = false;
	int64_t start_v = 0, stop_v = 0;
	if (e->has_slice_start) {
		JinjaVal sv;
		if (!eval_expr(e->lhs, sv))
			return false;
		if (sv.kind != JinjaVal::Kind::None && sv.kind != JinjaVal::Kind::Undefined) {
			has_start = true;
			start_v = sv.ival;
		}
	}
	if (e->has_slice_stop) {
		JinjaVal sv;
		if (!eval_expr(e->rhs, sv))
			return false;
		if (sv.kind != JinjaVal::Kind::None && sv.kind != JinjaVal::Kind::Undefined) {
			has_stop = true;
			stop_v = sv.ival;
		}
	}

	auto compute_bounds = [&](int64_t n, int64_t &a, int64_t &b) {
		if (step > 0) {
			a = has_start ? start_v : 0;
			b = has_stop ? stop_v : n;
			if (a < 0)
				a += n;
			if (b < 0)
				b += n;
			a = std::clamp<int64_t>(a, 0, n);
			b = std::clamp<int64_t>(b, 0, n);
		} else {
			a = has_start ? start_v : (n - 1);
			b = has_stop ? stop_v : -1;
			if (a < 0)
				a += n;
			if (has_stop && b < 0)
				b += n;
			a = std::clamp<int64_t>(a, -1, n - 1);
			b = std::clamp<int64_t>(b, -1, n - 1);
		}
	};

	if (obj.kind == JinjaVal::Kind::List || obj.kind == JinjaVal::Kind::Tuple) {
		std::vector<JinjaVal> res;
		if (obj.list) {
			const int64_t n = static_cast<int64_t>(obj.list->size());
			int64_t a = 0, b = 0;
			compute_bounds(n, a, b);
			if (step > 0 ? a < b : a > b) {
				int64_t i = a;
				for (;;) {
					if (!tick())
						return false;
					res.push_back((*obj.list)[static_cast<size_t>(i)]);
					if (!safe_advance_step(i, step, b))
						break;
				}
			}
		}
		out = (obj.kind == JinjaVal::Kind::Tuple) ? JinjaVal::make_tuple(std::move(res))
		                                          : JinjaVal::make_list(std::move(res));
		return true;
	}
	if (obj.kind == JinjaVal::Kind::String) {
		const std::string f = obj.str.flat();
		const auto offs = utf8_codepoint_offsets(f);
		const int64_t n = static_cast<int64_t>(offs.size()) - 1;
		int64_t a = 0, b = 0;
		compute_bounds(n, a, b);
		if (step == 1) {
			if (a >= b) {
				out = JinjaVal::make_string(JinjaStr());
			} else {
				const size_t ba = offs[static_cast<size_t>(a)];
				const size_t bb = offs[static_cast<size_t>(b)];
				out = JinjaVal::make_string(obj.str.slice_bytes(ba, bb - ba));
			}
			return true;
		}
		JinjaStr res;
		if (step > 0 ? a < b : a > b) {
			int64_t i = a;
			for (;;) {
				if (!tick())
					return false;
				const size_t ba = offs[static_cast<size_t>(i)];
				const size_t bb = offs[static_cast<size_t>(i + 1)];
				res.append(obj.str.slice_bytes(ba, bb - ba));
				if (res.byte_size() > limits_.max_output_bytes) {
					fail(-E2BIG, "string slice exceeded max_output_bytes");
					return false;
				}
				if (!safe_advance_step(i, step, b))
					break;
			}
		}
		out = JinjaVal::make_string(std::move(res));
		return true;
	}
	out = JinjaVal::make_undefined();
	return true;
}

bool Evaluator::eval_expr(const ExprPtr &e, JinjaVal &out)
{
	if (!tick())
		return false;
	switch (e->kind) {
	case Expr::Kind::None:
		out = JinjaVal::make_none();
		return true;
	case Expr::Kind::Bool:
		out = JinjaVal::make_bool(e->bval);
		return true;
	case Expr::Kind::Int:
		out = JinjaVal::make_int(e->ival);
		return true;
	case Expr::Kind::Float:
		out = JinjaVal::make_float(e->fval);
		return true;
	case Expr::Kind::String:
		out = JinjaVal::make_string(e->sval, true);
		return true;
	case Expr::Kind::Var:
		out = lookup_var(e->sval);
		return true;
	case Expr::Kind::List:
	case Expr::Kind::Tuple: {
		std::vector<JinjaVal> items;
		items.reserve(e->items.size());
		for (const ExprPtr &it : e->items) {
			JinjaVal v;
			if (!eval_expr(it, v))
				return false;
			items.push_back(std::move(v));
		}
		out = (e->kind == Expr::Kind::Tuple) ? JinjaVal::make_tuple(std::move(items))
		                                     : JinjaVal::make_list(std::move(items));
		return true;
	}
	case Expr::Kind::Dict: {
		auto d = std::make_shared<OrderedDict>();
		for (const auto &kv : e->pairs) {
			JinjaVal k, v;
			if (!eval_expr(kv.first, k) || !eval_expr(kv.second, v))
				return false;
			d->set(val_to_str(k).flat(), std::move(v));
		}
		out = JinjaVal::make_dict(std::move(d));
		return true;
	}
	case Expr::Kind::Unary: {
		JinjaVal v;
		if (!eval_expr(e->lhs, v))
			return false;
		if (e->sval == "not") {
			out = JinjaVal::make_bool(!v.is_truthy());
		} else if (e->sval == "-") {
			if (v.kind == JinjaVal::Kind::Float)
				out = JinjaVal::make_float(-v.fval);
			else if (v.ival == std::numeric_limits<int64_t>::min())
				out = JinjaVal::make_float(-static_cast<double>(v.ival));
			else
				out = JinjaVal::make_int(-v.ival);
		} else {
			out = std::move(v);
		}
		return true;
	}
	case Expr::Kind::Binary: {
		/* Short-circuit boolean operators */
		if (e->sval == "and") {
			JinjaVal l;
			if (!eval_expr(e->lhs, l))
				return false;
			if (!l.is_truthy()) {
				out = std::move(l);
				return true;
			}
			return eval_expr(e->rhs, out);
		}
		if (e->sval == "or") {
			JinjaVal l;
			if (!eval_expr(e->lhs, l))
				return false;
			if (l.is_truthy()) {
				out = std::move(l);
				return true;
			}
			return eval_expr(e->rhs, out);
		}
		JinjaVal l, r;
		if (!eval_expr(e->lhs, l) || !eval_expr(e->rhs, r))
			return false;
		if (e->sval == "==") {
			out = JinjaVal::make_bool(val_equals(l, r));
			return true;
		}
		if (e->sval == "!=") {
			out = JinjaVal::make_bool(!val_equals(l, r));
			return true;
		}
		if (e->sval == "in") {
			bool hit = eval_in(l, r);
			out = JinjaVal::make_bool(e->negated ? !hit : hit);
			return true;
		}
		if (e->sval == "<" || e->sval == "<=" || e->sval == ">" || e->sval == ">=") {
			bool ok = false;
			int c = val_compare(l, r, ok);
			if (!ok) {
				out = JinjaVal::make_bool(false);
				return true;
			}
			if (e->sval == "<")
				out = JinjaVal::make_bool(c < 0);
			else if (e->sval == "<=")
				out = JinjaVal::make_bool(c <= 0);
			else if (e->sval == ">")
				out = JinjaVal::make_bool(c > 0);
			else
				out = JinjaVal::make_bool(c >= 0);
			return true;
		}
		if (e->sval == "~") {
			JinjaStr res = val_to_str(l);
			JinjaStr rhs = val_to_str(r);
			if (res.byte_size() + rhs.byte_size() > limits_.max_output_bytes) {
				fail(-E2BIG, "string concatenation exceeded max_output_bytes");
				return false;
			}
			res.append(rhs);
			out = JinjaVal::make_string(std::move(res));
			return true;
		}
		if (e->sval == "+") {
			if (l.kind == JinjaVal::Kind::String || r.kind == JinjaVal::Kind::String) {
				JinjaStr res = val_to_str(l);
				JinjaStr rhs = val_to_str(r);
				if (res.byte_size() + rhs.byte_size() > limits_.max_output_bytes) {
					fail(-E2BIG,
					     "string concatenation exceeded max_output_bytes");
					return false;
				}
				res.append(rhs);
				out = JinjaVal::make_string(std::move(res));
				return true;
			}
			if (l.kind == JinjaVal::Kind::List && r.kind == JinjaVal::Kind::List) {
				const size_t lsz = l.list ? l.list->size() : 0u;
				const size_t rsz = r.list ? r.list->size() : 0u;
				if (lsz > limits_.max_eval_steps ||
				    rsz > limits_.max_eval_steps - lsz) {
					fail(-E2BIG, "list concatenation exceeded item limit");
					return false;
				}
				std::vector<JinjaVal> items;
				items.reserve(lsz + rsz);
				if (l.list) {
					for (const JinjaVal &it : *l.list) {
						if (!tick())
							return false;
						items.push_back(it);
					}
				}
				if (r.list) {
					for (const JinjaVal &it : *r.list) {
						if (!tick())
							return false;
						items.push_back(it);
					}
				}
				out = JinjaVal::make_list(std::move(items));
				return true;
			}
			if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
				int64_t sum = 0;
				if (__builtin_add_overflow(l.ival, r.ival, &sum))
					out = JinjaVal::make_float(static_cast<double>(l.ival) +
					                           static_cast<double>(r.ival));
				else
					out = JinjaVal::make_int(sum);
				return true;
			}
			out = JinjaVal::make_float(l.as_double() + r.as_double());
			return true;
		}
		if (e->sval == "-") {
			if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
				int64_t diff = 0;
				if (__builtin_sub_overflow(l.ival, r.ival, &diff))
					out = JinjaVal::make_float(static_cast<double>(l.ival) -
					                           static_cast<double>(r.ival));
				else
					out = JinjaVal::make_int(diff);
			} else {
				out = JinjaVal::make_float(l.as_double() - r.as_double());
			}
			return true;
		}
		if (e->sval == "*") {
			if (l.kind == JinjaVal::Kind::String && r.kind == JinjaVal::Kind::Int) {
				const int64_t cnt = std::max<int64_t>(0, r.ival);
				if (l.str.byte_size() > 0u &&
				    static_cast<uint64_t>(cnt) >
				            limits_.max_output_bytes / l.str.byte_size()) {
					fail(-E2BIG, "string repetition exceeded max_output_bytes");
					return false;
				}
				JinjaStr res;
				for (int64_t i = 0; i < cnt; i++) {
					if (!tick())
						return false;
					res.append(l.str);
				}
				out = JinjaVal::make_string(std::move(res));
				return true;
			}
			if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
				int64_t prod = 0;
				if (__builtin_mul_overflow(l.ival, r.ival, &prod))
					out = JinjaVal::make_float(static_cast<double>(l.ival) *
					                           static_cast<double>(r.ival));
				else
					out = JinjaVal::make_int(prod);
			} else {
				out = JinjaVal::make_float(l.as_double() * r.as_double());
			}
			return true;
		}
		if (e->sval == "/") {
			const double rv = r.as_double();
			if (rv == 0.0) {
				fail(-EINVAL, "division by zero in Jinja expression");
				return false;
			}
			out = JinjaVal::make_float(l.as_double() / rv);
			return true;
		}
		if (e->sval == "//") {
			if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
				if (r.ival == 0) {
					fail(-EINVAL,
					     "integer division by zero in Jinja expression");
					return false;
				}
				if (l.ival == std::numeric_limits<int64_t>::min() && r.ival == -1) {
					out = JinjaVal::make_float(-static_cast<double>(l.ival));
				} else {
					int64_t q = l.ival / r.ival;
					int64_t rem = l.ival % r.ival;
					if (rem != 0 && ((rem < 0) != (r.ival < 0)))
						q--;
					out = JinjaVal::make_int(q);
				}
			} else {
				const double rv = r.as_double();
				if (rv == 0.0) {
					fail(-EINVAL, "division by zero in Jinja expression");
					return false;
				}
				out = JinjaVal::make_float(std::floor(l.as_double() / rv));
			}
			return true;
		}
		if (e->sval == "%") {
			if (l.kind == JinjaVal::Kind::Int && r.kind == JinjaVal::Kind::Int) {
				if (r.ival == 0) {
					fail(-EINVAL, "modulo by zero in Jinja expression");
					return false;
				}
				if (l.ival == std::numeric_limits<int64_t>::min() && r.ival == -1) {
					out = JinjaVal::make_int(0);
				} else {
					int64_t rem = l.ival % r.ival;
					if (rem != 0 && ((rem < 0) != (r.ival < 0)))
						rem += r.ival;
					out = JinjaVal::make_int(rem);
				}
			} else {
				const double rv = r.as_double();
				if (rv == 0.0) {
					fail(-EINVAL, "modulo by zero in Jinja expression");
					return false;
				}
				out = JinjaVal::make_float(std::fmod(l.as_double(), rv));
			}
			return true;
		}
		if (e->sval == "**") {
			out = JinjaVal::make_float(std::pow(l.as_double(), r.as_double()));
			return true;
		}
		fail(-EINVAL, "unsupported binary operator '" + e->sval + "'");
		return false;
	}
	case Expr::Kind::Ternary: {
		JinjaVal cv;
		if (!eval_expr(e->lhs, cv))
			return false;
		return eval_expr(cv.is_truthy() ? e->rhs : e->third, out);
	}
	case Expr::Kind::Attr: {
		JinjaVal obj;
		if (!eval_expr(e->lhs, obj))
			return false;
		return get_attr(obj, e->sval, out);
	}
	case Expr::Kind::Subscript: {
		JinjaVal obj, idx;
		if (!eval_expr(e->lhs, obj) || !eval_expr(e->rhs, idx))
			return false;
		return get_subscript(obj, idx, out);
	}
	case Expr::Kind::Slice:
		return eval_slice(e, out);
	case Expr::Kind::Call: {
		JinjaVal callee;
		if (!eval_expr(e->lhs, callee))
			return false;
		std::vector<JinjaVal> pos;
		std::vector<std::pair<std::string, JinjaVal>> kw;
		if (!eval_call_args(e->args, pos, kw))
			return false;
		if (callee.kind == JinjaVal::Kind::Macro && callee.macro)
			return call_macro(callee.macro, pos, kw, out);
		if (callee.kind == JinjaVal::Kind::Builtin)
			return call_builtin(callee.builtin_name, pos, kw, out);
		if (callee.kind == JinjaVal::Kind::BoundMethod && callee.method)
			return call_method(*callee.method, pos, kw, out);
		if (callee.kind == JinjaVal::Kind::Joiner && callee.joiner) {
			if (!callee.joiner->used) {
				callee.joiner->used = true;
				out = JinjaVal::make_string("", true);
			} else {
				out = JinjaVal::make_string(callee.joiner->sep);
			}
			return true;
		}
		fail(-EINVAL, "attempted to call non-callable Jinja2 value");
		return false;
	}
	case Expr::Kind::Filter: {
		JinjaVal v;
		if (!eval_expr(e->lhs, v))
			return false;
		std::vector<JinjaVal> pos;
		std::vector<std::pair<std::string, JinjaVal>> kw;
		if (!eval_call_args(e->args, pos, kw))
			return false;
		return apply_filter(v, e->sval, pos, kw, out);
	}
	case Expr::Kind::Test: {
		JinjaVal v;
		if (!eval_expr(e->lhs, v))
			return false;
		std::vector<JinjaVal> pos;
		std::vector<std::pair<std::string, JinjaVal>> kw;
		if (!eval_call_args(e->args, pos, kw))
			return false;
		bool matched = false;
		if (!eval_test(v, e->sval, pos, matched))
			return false;
		out = JinjaVal::make_bool(e->negated ? !matched : matched);
		return true;
	}
	case Expr::Kind::ListComp: {
		JinjaVal seq_val;
		if (!eval_expr(e->rhs, seq_val))
			return false;
		std::vector<JinjaVal> seq;
		if (!to_sequence(seq_val, seq)) {
			fail(-EINVAL, "list comprehension target is not iterable");
			return false;
		}
		std::vector<JinjaVal> res;
		for (const JinjaVal &elem : seq) {
			if (!tick())
				return false;
			scopes_.emplace_back();
			if (!bind_targets(e->comp_vars, elem)) {
				scopes_.pop_back();
				return false;
			}
			bool keep = true;
			if (e->third) {
				JinjaVal fv;
				if (!eval_expr(e->third, fv)) {
					scopes_.pop_back();
					return false;
				}
				keep = fv.is_truthy();
			}
			if (keep) {
				JinjaVal item;
				if (!eval_expr(e->lhs, item)) {
					scopes_.pop_back();
					return false;
				}
				res.push_back(std::move(item));
			}
			scopes_.pop_back();
		}
		out = JinjaVal::make_list(std::move(res));
		return true;
	}
	}
	return false;
}

} /* namespace cinder::jinja_internal */
