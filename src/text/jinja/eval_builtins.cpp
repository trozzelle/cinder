/*
 * Cinder: text/jinja/eval_builtins.cpp
 */
#include "text/jinja/internal/jinja_runtime.h"

#include <cctype>
#include <cerrno>
#include <ctime>
#include <limits>

namespace cinder::jinja_internal
{

bool Evaluator::eval_test(const JinjaVal &v, const std::string &name,
                          const std::vector<JinjaVal> &args, bool &res)
{
	if (name == "defined") {
		res = (v.kind != JinjaVal::Kind::Undefined);
		return true;
	}
	if (name == "undefined") {
		res = (v.kind == JinjaVal::Kind::Undefined);
		return true;
	}
	if (name == "none") {
		res = (v.kind == JinjaVal::Kind::None);
		return true;
	}
	if (name == "string") {
		res = (v.kind == JinjaVal::Kind::String);
		return true;
	}
	if (name == "mapping") {
		res = (v.kind == JinjaVal::Kind::Dict || v.kind == JinjaVal::Kind::Namespace);
		return true;
	}
	if (name == "sequence") {
		res = (v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple ||
		       v.kind == JinjaVal::Kind::String);
		return true;
	}
	if (name == "iterable") {
		res = (v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple ||
		       v.kind == JinjaVal::Kind::String || v.kind == JinjaVal::Kind::Dict);
		return true;
	}
	if (name == "number") {
		res = v.is_number();
		return true;
	}
	if (name == "integer") {
		res = (v.kind == JinjaVal::Kind::Int);
		return true;
	}
	if (name == "float") {
		res = (v.kind == JinjaVal::Kind::Float);
		return true;
	}
	if (name == "boolean") {
		res = (v.kind == JinjaVal::Kind::Bool);
		return true;
	}
	if (name == "true") {
		res = (v.kind == JinjaVal::Kind::Bool && v.bval);
		return true;
	}
	if (name == "false") {
		res = (v.kind == JinjaVal::Kind::Bool && !v.bval);
		return true;
	}
	if (name == "odd") {
		res = (v.kind == JinjaVal::Kind::Int && (v.ival & 1) != 0);
		return true;
	}
	if (name == "even") {
		res = (v.kind == JinjaVal::Kind::Int && (v.ival & 1) == 0);
		return true;
	}
	if (name == "lower") {
		if (v.kind != JinjaVal::Kind::String) {
			res = false;
			return true;
		}
		const std::string f = v.str.flat();
		bool has_alpha = false;
		for (unsigned char c : f) {
			if (std::isupper(c)) {
				res = false;
				return true;
			}
			if (std::islower(c))
				has_alpha = true;
		}
		res = has_alpha;
		return true;
	}
	if (name == "upper") {
		if (v.kind != JinjaVal::Kind::String) {
			res = false;
			return true;
		}
		const std::string f = v.str.flat();
		bool has_alpha = false;
		for (unsigned char c : f) {
			if (std::islower(c)) {
				res = false;
				return true;
			}
			if (std::isupper(c))
				has_alpha = true;
		}
		res = has_alpha;
		return true;
	}
	if (name == "divisibleby") {
		if (args.empty() || v.kind != JinjaVal::Kind::Int ||
		    args[0].kind != JinjaVal::Kind::Int || args[0].ival == 0) {
			res = false;
			return true;
		}
		if (v.ival == std::numeric_limits<int64_t>::min() && args[0].ival == -1) {
			res = true;
			return true;
		}
		res = (v.ival % args[0].ival) == 0;
		return true;
	}
	if (name == "eq" || name == "equalto") {
		res = !args.empty() && val_equals(v, args[0]);
		return true;
	}
	if (name == "ne") {
		res = !args.empty() && !val_equals(v, args[0]);
		return true;
	}
	if (name == "lt" || name == "lessthan" || name == "le" || name == "gt" ||
	    name == "greaterthan" || name == "ge") {
		if (args.empty()) {
			res = false;
			return true;
		}
		bool cmp_ok = false;
		const int c = val_compare(v, args[0], cmp_ok);
		if (!cmp_ok) {
			res = false;
			return true;
		}
		if (name == "lt" || name == "lessthan")
			res = (c < 0);
		else if (name == "le")
			res = (c <= 0);
		else if (name == "gt" || name == "greaterthan")
			res = (c > 0);
		else
			res = (c >= 0);
		return true;
	}
	if (name == "in") {
		res = !args.empty() && eval_in(v, args[0]);
		return true;
	}
	if (name == "startswith" && v.kind == JinjaVal::Kind::String && !args.empty() &&
	    args[0].kind == JinjaVal::Kind::String) {
		const std::string f = v.str.flat();
		const std::string p = args[0].str.flat();
		res = f.size() >= p.size() && f.compare(0u, p.size(), p) == 0;
		return true;
	}
	if (name == "endswith" && v.kind == JinjaVal::Kind::String && !args.empty() &&
	    args[0].kind == JinjaVal::Kind::String) {
		const std::string f = v.str.flat();
		const std::string p = args[0].str.flat();
		res = f.size() >= p.size() && f.compare(f.size() - p.size(), p.size(), p) == 0;
		return true;
	}
	fail(-EINVAL, "unsupported Jinja2 test '" + name + "'");
	return false;
}

bool Evaluator::eval_in(const JinjaVal &needle, const JinjaVal &haystack) const
{
	if (haystack.kind == JinjaVal::Kind::String && needle.kind == JinjaVal::Kind::String)
		return haystack.str.flat().find(needle.str.flat()) != std::string::npos;
	if ((haystack.kind == JinjaVal::Kind::List || haystack.kind == JinjaVal::Kind::Tuple) &&
	    haystack.list) {
		for (const JinjaVal &e : *haystack.list) {
			if (val_equals(needle, e))
				return true;
		}
		return false;
	}
	if ((haystack.kind == JinjaVal::Kind::Dict || haystack.kind == JinjaVal::Kind::Namespace) &&
	    haystack.dict) {
		const std::string k = (needle.kind == JinjaVal::Kind::String)
		                              ? needle.str.flat()
		                              : val_to_str(needle).flat();
		return haystack.dict->find(k) != nullptr;
	}
	return false;
}

bool Evaluator::call_macro(const std::shared_ptr<MacroDef> &md, const std::vector<JinjaVal> &pos,
                           const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out)
{
	if (call_depth_ >= limits_.max_call_depth) {
		fail(-E2BIG, "Jinja2 macro call depth exceeded max_call_depth");
		return false;
	}
	call_depth_++;
	scopes_.emplace_back();

	/* Bind positional, keyword, then default values. */
	for (size_t i = 0u; i < md->params.size(); i++) {
		const MacroParam &mp = md->params[i];
		if (i < pos.size()) {
			bind_var(mp.name, pos[i]);
		} else if (const JinjaVal *kv = find_kw(kw, mp.name)) {
			bind_var(mp.name, *kv);
		} else if (mp.default_val) {
			JinjaVal dv;
			if (!eval_expr(mp.default_val, dv)) {
				scopes_.pop_back();
				call_depth_--;
				return false;
			}
			bind_var(mp.name, std::move(dv));
		} else {
			bind_var(mp.name, JinjaVal::make_undefined());
		}
	}

	JinjaStr rendered;
	FlowCtrl fc = exec_stmts(md->body, rendered);
	scopes_.pop_back();
	call_depth_--;
	if (fc == FlowCtrl::Error)
		return false;
	out = JinjaVal::make_string(std::move(rendered));
	return true;
}

bool Evaluator::call_builtin(const std::string &name, const std::vector<JinjaVal> &pos,
                             const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out)
{
	if (name == "range") {
		int64_t start = 0, stop = 0, step = 1;
		if (pos.size() == 1u) {
			stop = pos[0].ival;
		} else if (pos.size() == 2u) {
			start = pos[0].ival;
			stop = pos[1].ival;
		} else if (pos.size() == 3u) {
			start = pos[0].ival;
			stop = pos[1].ival;
			step = pos[2].ival;
		} else {
			fail(-EINVAL, "range() expects 1..3 arguments");
			return false;
		}
		if (step == 0) {
			fail(-EINVAL, "range() step cannot be zero");
			return false;
		}
		std::vector<JinjaVal> res;
		if (step > 0 ? start < stop : start > stop) {
			int64_t i = start;
			for (;;) {
				if (!tick())
					return false;
				res.push_back(JinjaVal::make_int(i));
				if (!safe_advance_step(i, step, stop))
					break;
			}
		}
		out = JinjaVal::make_list(std::move(res));
		return true;
	}
	if (name == "namespace" || name == "dict") {
		auto d = std::make_shared<OrderedDict>();
		if (!pos.empty() && pos[0].kind == JinjaVal::Kind::Dict && pos[0].dict)
			*d = *pos[0].dict;
		for (const auto &kv : kw)
			d->set(kv.first, kv.second);
		out = (name == "namespace") ? JinjaVal::make_namespace(std::move(d))
		                            : JinjaVal::make_dict(std::move(d));
		return true;
	}
	if (name == "strftime_now") {
		const std::string fmt = pos.empty() ? "%Y-%m-%d" : val_to_str(pos[0]).flat();
		const std::time_t now = std::time(nullptr);
		std::tm tm_buf{};
		localtime_r(&now, &tm_buf);
		char buf[256];
		const size_t n = std::strftime(buf, sizeof(buf), fmt.c_str(), &tm_buf);
		out = JinjaVal::make_string(std::string(buf, n), false);
		return true;
	}
	if (name == "raise_exception") {
		const std::string msg =
			pos.empty() ? "template raised exception" : val_to_str(pos[0]).flat();
		if (raised_exc_)
			*raised_exc_ = true;
		fail(-EINVAL, msg);
		return false;
	}
	if (name == "cycler") {
		auto cs = std::make_shared<CyclerState>();
		cs->items = pos;
		out = JinjaVal{};
		out.kind = JinjaVal::Kind::Cycler;
		out.cycler = std::move(cs);
		return true;
	}
	if (name == "joiner") {
		auto js = std::make_shared<JoinerState>();
		js->sep = pos.empty() ? JinjaStr(", ", true) : val_to_str(pos[0]);
		out = JinjaVal{};
		out.kind = JinjaVal::Kind::Joiner;
		out.joiner = std::move(js);
		return true;
	}
	if (name == "len") {
		if (pos.empty()) {
			out = JinjaVal::make_int(0);
			return true;
		}
		return apply_filter(pos[0], "length", {}, {}, out);
	}
	fail(-EINVAL, "unknown Jinja2 global function '" + name + "'");
	return false;
}

} /* namespace cinder::jinja_internal */
