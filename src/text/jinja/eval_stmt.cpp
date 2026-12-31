/*
 * Cinder: text/jinja/eval_stmt.cpp
 */
#include "text/jinja/internal/jinja_runtime.h"

#include <cerrno>

namespace cinder::jinja_internal
{

Evaluator::Evaluator(const JinjaLimits &limits, std::string *err, bool *raised_exc)
    : limits_(limits), err_(err), raised_exc_(raised_exc)
{
	scopes_.emplace_back();
	register_builtins();
}

void Evaluator::register_builtins()
{
	auto &g = scopes_.front();
	g["range"] = JinjaVal::make_builtin("range");
	g["dict"] = JinjaVal::make_builtin("dict");
	g["namespace"] = JinjaVal::make_builtin("namespace");
	g["strftime_now"] = JinjaVal::make_builtin("strftime_now");
	g["raise_exception"] = JinjaVal::make_builtin("raise_exception");
	g["cycler"] = JinjaVal::make_builtin("cycler");
	g["joiner"] = JinjaVal::make_builtin("joiner");
	g["len"] = JinjaVal::make_builtin("len");
}

int Evaluator::run(const std::vector<StmtPtr> &stmts, std::vector<ChatSegment> &out)
{
	JinjaStr buf;
	FlowCtrl fc = exec_stmts(stmts, buf);
	if (fc == FlowCtrl::Error)
		return rc_ != 0 ? rc_ : -EINVAL;
	out = std::move(buf.segs);
	return 0;
}

FlowCtrl Evaluator::fail(int code, const std::string &msg)
{
	if (rc_ == 0) {
		rc_ = code;
		set_err(err_, msg);
	}
	return FlowCtrl::Error;
}

bool Evaluator::tick()
{
	if (++steps_ > limits_.max_eval_steps) {
		fail(-E2BIG, "Jinja2 evaluation exceeded max_eval_steps");
		return false;
	}
	return true;
}

bool Evaluator::append_out(JinjaStr &dst, const JinjaStr &src)
{
	const size_t n = src.byte_size();
	if (total_bytes_ + n > limits_.max_output_bytes ||
	    dst.byte_size() + n > limits_.max_output_bytes) {
		fail(-E2BIG, "Jinja2 rendered output exceeded max_output_bytes");
		return false;
	}
	total_bytes_ += n;
	dst.append(src);
	return true;
}

bool Evaluator::append_out(JinjaStr &dst, std::string_view text, bool trusted)
{
	if (total_bytes_ + text.size() > limits_.max_output_bytes ||
	    dst.byte_size() + text.size() > limits_.max_output_bytes) {
		fail(-E2BIG, "Jinja2 rendered output exceeded max_output_bytes");
		return false;
	}
	total_bytes_ += text.size();
	dst.append(text, trusted);
	return true;
}

JinjaVal Evaluator::lookup_var(const std::string &name) const
{
	for (size_t i = scopes_.size(); i-- > 0u;) {
		auto it = scopes_[i].find(name);
		if (it != scopes_[i].end())
			return it->second;
	}
	return JinjaVal::make_undefined();
}

bool Evaluator::bind_targets(const std::vector<std::string> &targets, const JinjaVal &val)
{
	if (targets.size() == 1u) {
		bind_var(targets[0], val);
		return true;
	}
	std::vector<JinjaVal> seq;
	if (!to_sequence(val, seq)) {
		fail(-EINVAL, "cannot unpack non-iterable into tuple targets");
		return false;
	}
	if (seq.size() != targets.size()) {
		fail(-EINVAL, "tuple unpack length mismatch");
		return false;
	}
	for (size_t i = 0u; i < targets.size(); i++)
		bind_var(targets[i], seq[i]);
	return true;
}

bool Evaluator::to_sequence(const JinjaVal &v, std::vector<JinjaVal> &out) const
{
	out.clear();
	if (v.kind == JinjaVal::Kind::List || v.kind == JinjaVal::Kind::Tuple) {
		if (v.list)
			out = *v.list;
		return true;
	}
	if (v.kind == JinjaVal::Kind::Dict) {
		if (v.dict) {
			out.reserve(v.dict->entries.size());
			for (const auto &kv : v.dict->entries)
				out.push_back(JinjaVal::make_string(kv.first, false));
		}
		return true;
	}
	if (v.kind == JinjaVal::Kind::String) {
		const std::string f = v.str.flat();
		const auto offs = utf8_codepoint_offsets(f);
		out.reserve(offs.size() > 0u ? offs.size() - 1u : 0u);
		for (size_t i = 0u; i + 1u < offs.size(); i++)
			out.push_back(JinjaVal::make_string(
				v.str.slice_bytes(offs[i], offs[i + 1u] - offs[i])));
		return true;
	}
	if (v.kind == JinjaVal::Kind::Undefined || v.kind == JinjaVal::Kind::None)
		return true; /* Jinja2 treats iterating undefined/none as empty */
	return false;
}

FlowCtrl Evaluator::exec_stmts(const std::vector<StmtPtr> &stmts, JinjaStr &out)
{
	for (const StmtPtr &st : stmts) {
		if (!tick())
			return FlowCtrl::Error;
		switch (st->kind) {
		case Stmt::Kind::Text:
			if (!append_out(out, st->text, true))
				return FlowCtrl::Error;
			break;
		case Stmt::Kind::Output: {
			JinjaVal v;
			if (!eval_expr(st->expr, v))
				return FlowCtrl::Error;
			if (v.kind != JinjaVal::Kind::Undefined && v.kind != JinjaVal::Kind::None) {
				if (!append_out(out, val_to_str(v)))
					return FlowCtrl::Error;
			}
			break;
		}
		case Stmt::Kind::If: {
			for (const IfBranch &br : st->branches) {
				bool take = true;
				if (br.cond) {
					JinjaVal cv;
					if (!eval_expr(br.cond, cv))
						return FlowCtrl::Error;
					take = cv.is_truthy();
				}
				if (take) {
					FlowCtrl fc = exec_stmts(br.body, out);
					if (fc != FlowCtrl::None)
						return fc;
					break;
				}
			}
			break;
		}
		case Stmt::Kind::For: {
			JinjaVal seq_val;
			if (!eval_expr(st->expr, seq_val))
				return FlowCtrl::Error;
			std::vector<JinjaVal> raw_seq;
			if (!to_sequence(seq_val, raw_seq))
				return fail(-EINVAL, "for-loop target is not iterable");

			/* Apply optional `if` filter before computing loop metadata. */
			std::vector<JinjaVal> seq;
			if (st->filter) {
				for (const JinjaVal &elem : raw_seq) {
					if (!tick())
						return FlowCtrl::Error;
					scopes_.emplace_back();
					if (!bind_targets(st->targets, elem)) {
						scopes_.pop_back();
						return FlowCtrl::Error;
					}
					JinjaVal fv;
					bool ok = eval_expr(st->filter, fv);
					scopes_.pop_back();
					if (!ok)
						return FlowCtrl::Error;
					if (fv.is_truthy())
						seq.push_back(elem);
				}
			} else {
				seq = std::move(raw_seq);
			}

			if (seq.empty()) {
				if (!st->else_body.empty()) {
					FlowCtrl fc = exec_stmts(st->else_body, out);
					if (fc != FlowCtrl::None)
						return fc;
				}
				break;
			}

			const size_t n = seq.size();
			for (size_t idx = 0u; idx < n; idx++) {
				if (!tick())
					return FlowCtrl::Error;
				scopes_.emplace_back();
				if (!bind_targets(st->targets, seq[idx])) {
					scopes_.pop_back();
					return FlowCtrl::Error;
				}
				auto loop_d = std::make_shared<OrderedDict>();
				loop_d->set("index",
				            JinjaVal::make_int(static_cast<int64_t>(idx + 1u)));
				loop_d->set("index0",
				            JinjaVal::make_int(static_cast<int64_t>(idx)));
				loop_d->set("revindex",
				            JinjaVal::make_int(static_cast<int64_t>(n - idx)));
				loop_d->set("revindex0",
				            JinjaVal::make_int(static_cast<int64_t>(n - idx - 1u)));
				loop_d->set("first", JinjaVal::make_bool(idx == 0u));
				loop_d->set("last", JinjaVal::make_bool(idx + 1u == n));
				loop_d->set("length", JinjaVal::make_int(static_cast<int64_t>(n)));
				loop_d->set("previtem",
				            idx > 0u ? seq[idx - 1u] : JinjaVal::make_undefined());
				loop_d->set("nextitem", idx + 1u < n ? seq[idx + 1u]
				                                     : JinjaVal::make_undefined());
				bind_var("loop", JinjaVal::make_dict(std::move(loop_d)));

				FlowCtrl fc = exec_stmts(st->body, out);
				scopes_.pop_back();
				if (fc == FlowCtrl::Error)
					return FlowCtrl::Error;
				if (fc == FlowCtrl::Break)
					break;
				if (fc == FlowCtrl::Continue)
					continue;
			}
			break;
		}
		case Stmt::Kind::Set: {
			JinjaVal val;
			if (!eval_expr(st->expr, val))
				return FlowCtrl::Error;
			if (!bind_targets(st->targets, val))
				return FlowCtrl::Error;
			break;
		}
		case Stmt::Kind::SetAttr: {
			JinjaVal target = lookup_var(st->targets[0]);
			if ((target.kind != JinjaVal::Kind::Namespace &&
			     target.kind != JinjaVal::Kind::Dict) ||
			    !target.dict)
				return fail(-EINVAL, "cannot set attribute on non-namespace '" +
				                             st->targets[0] + "'");
			JinjaVal val;
			if (!eval_expr(st->expr, val))
				return FlowCtrl::Error;
			target.dict->set(st->attr, std::move(val));
			break;
		}
		case Stmt::Kind::SetBlock: {
			JinjaStr block_out;
			FlowCtrl fc = exec_stmts(st->body, block_out);
			if (fc == FlowCtrl::Error)
				return FlowCtrl::Error;
			bind_var(st->targets[0], JinjaVal::make_string(std::move(block_out)));
			break;
		}
		case Stmt::Kind::Macro: {
			auto md = std::make_shared<MacroDef>();
			md->name = st->text;
			md->params = st->params;
			md->body = st->body;
			JinjaVal mv;
			mv.kind = JinjaVal::Kind::Macro;
			mv.macro = std::move(md);
			bind_var(st->text, std::move(mv));
			break;
		}
		case Stmt::Kind::CallBlock: {
			auto caller_md = std::make_shared<MacroDef>();
			caller_md->name = "caller";
			caller_md->params = st->params;
			caller_md->body = st->body;
			caller_md->is_caller = true;
			JinjaVal caller_v;
			caller_v.kind = JinjaVal::Kind::Macro;
			caller_v.macro = std::move(caller_md);

			scopes_.emplace_back();
			bind_var("caller", std::move(caller_v));
			JinjaVal res;
			bool ok = eval_expr(st->expr, res);
			scopes_.pop_back();
			if (!ok)
				return FlowCtrl::Error;
			if (res.kind != JinjaVal::Kind::Undefined &&
			    res.kind != JinjaVal::Kind::None) {
				if (!append_out(out, val_to_str(res)))
					return FlowCtrl::Error;
			}
			break;
		}
		case Stmt::Kind::Break:
			return FlowCtrl::Break;
		case Stmt::Kind::Continue:
			return FlowCtrl::Continue;
		}
	}
	return FlowCtrl::None;
}

} /* namespace cinder::jinja_internal */
