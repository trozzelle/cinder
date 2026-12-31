/*
 * Cinder: text/jinja/internal/jinja_runtime.h
 *
 * Internal runtime value model and Evaluator class for Jinja2 templates.
 */
#ifndef CINDER_TEXT_JINJA_INTERNAL_RUNTIME_H
#define CINDER_TEXT_JINJA_INTERNAL_RUNTIME_H

#include "text/jinja/internal/jinja_ast.h"

#include <unordered_map>

namespace cinder::jinja_internal
{

struct OrderedDict;
struct MacroDef;
struct BoundMethod;
struct CyclerState;
struct JoinerState;

struct JinjaVal {
	enum class Kind {
		Undefined,
		None,
		Bool,
		Int,
		Float,
		String,
		List,
		Tuple,
		Dict,
		Namespace,
		Macro,
		BoundMethod,
		Builtin,
		Cycler,
		Joiner,
	};

	Kind kind = Kind::Undefined;
	bool bval = false;
	int64_t ival = 0;
	double fval = 0.0;
	JinjaStr str;
	std::shared_ptr<std::vector<JinjaVal>> list;
	std::shared_ptr<OrderedDict> dict;
	std::shared_ptr<MacroDef> macro;
	std::shared_ptr<BoundMethod> method;
	std::string builtin_name;
	std::shared_ptr<CyclerState> cycler;
	std::shared_ptr<JoinerState> joiner;

	static JinjaVal make_undefined()
	{
		return JinjaVal{};
	}
	static JinjaVal make_none()
	{
		JinjaVal v;
		v.kind = Kind::None;
		return v;
	}
	static JinjaVal make_bool(bool b)
	{
		JinjaVal v;
		v.kind = Kind::Bool;
		v.bval = b;
		return v;
	}
	static JinjaVal make_int(int64_t i)
	{
		JinjaVal v;
		v.kind = Kind::Int;
		v.ival = i;
		return v;
	}
	static JinjaVal make_float(double d)
	{
		JinjaVal v;
		v.kind = Kind::Float;
		v.fval = d;
		return v;
	}
	static JinjaVal make_string(JinjaStr s)
	{
		JinjaVal v;
		v.kind = Kind::String;
		v.str = std::move(s);
		return v;
	}
	static JinjaVal make_string(std::string s, bool trusted)
	{
		return make_string(JinjaStr(std::move(s), trusted));
	}
	static JinjaVal make_list(std::vector<JinjaVal> items = {})
	{
		JinjaVal v;
		v.kind = Kind::List;
		v.list = std::make_shared<std::vector<JinjaVal>>(std::move(items));
		return v;
	}
	static JinjaVal make_tuple(std::vector<JinjaVal> items = {})
	{
		JinjaVal v;
		v.kind = Kind::Tuple;
		v.list = std::make_shared<std::vector<JinjaVal>>(std::move(items));
		return v;
	}
	static JinjaVal make_dict(std::shared_ptr<OrderedDict> d = nullptr);
	static JinjaVal make_namespace(std::shared_ptr<OrderedDict> d = nullptr);
	static JinjaVal make_builtin(std::string name)
	{
		JinjaVal v;
		v.kind = Kind::Builtin;
		v.builtin_name = std::move(name);
		return v;
	}

	bool is_truthy() const;
	bool is_number() const
	{
		return kind == Kind::Int || kind == Kind::Float;
	}

	double as_double() const
	{
		if (kind == Kind::Float)
			return fval;
		if (kind == Kind::Int)
			return static_cast<double>(ival);
		if (kind == Kind::Bool)
			return bval ? 1.0 : 0.0;
		return 0.0;
	}
};

struct OrderedDict {
	std::vector<std::pair<std::string, JinjaVal>> entries;

	JinjaVal *find(std::string_view k)
	{
		for (auto &kv : entries) {
			if (kv.first == k)
				return &kv.second;
		}
		return nullptr;
	}
	const JinjaVal *find(std::string_view k) const
	{
		for (const auto &kv : entries) {
			if (kv.first == k)
				return &kv.second;
		}
		return nullptr;
	}
	void set(std::string k, JinjaVal v)
	{
		if (JinjaVal *ex = find(k)) {
			*ex = std::move(v);
			return;
		}
		entries.emplace_back(std::move(k), std::move(v));
	}
	bool erase(std::string_view k)
	{
		for (auto it = entries.begin(); it != entries.end(); ++it) {
			if (it->first == k) {
				entries.erase(it);
				return true;
			}
		}
		return false;
	}
};

struct MacroDef {
	std::string name;
	std::vector<MacroParam> params;
	std::vector<StmtPtr> body;
	bool is_caller = false;
};

struct BoundMethod {
	std::shared_ptr<JinjaVal> receiver;
	std::string name;
};

struct CyclerState {
	std::vector<JinjaVal> items;
	size_t idx = 0u;
};

struct JoinerState {
	JinjaStr sep;
	bool used = false;
};

JinjaVal from_json_untrusted(const JsonValue &j);
JsonValue to_json_val(const JinjaVal &v, bool &any_untrusted, uint32_t depth = 0u);
JinjaStr val_to_str(const JinjaVal &v, bool repr_strings = false, uint32_t depth = 0u);
bool val_equals(const JinjaVal &a, const JinjaVal &b, uint32_t depth = 0u);
int val_compare(const JinjaVal &a, const JinjaVal &b, bool &comparable);

enum class FlowCtrl { None, Break, Continue, Error };

class Evaluator
{
public:
	Evaluator(const JinjaLimits &limits, std::string *err, bool *raised_exc);

	void register_builtins();
	void set_global(const std::string &name, JinjaVal v)
	{
		scopes_.front()[name] = std::move(v);
	}
	int run(const std::vector<StmtPtr> &stmts, std::vector<ChatSegment> &out);

private:
	JinjaLimits limits_;
	std::string *err_;
	bool *raised_exc_;
	int rc_ = 0;
	uint64_t steps_ = 0u;
	uint32_t call_depth_ = 0u;
	size_t total_bytes_ = 0u;
	std::vector<std::unordered_map<std::string, JinjaVal>> scopes_;

	FlowCtrl fail(int code, const std::string &msg);
	bool tick();
	bool append_out(JinjaStr &dst, const JinjaStr &src);
	bool append_out(JinjaStr &dst, std::string_view text, bool trusted);
	JinjaVal lookup_var(const std::string &name) const;
	void bind_var(const std::string &name, JinjaVal v)
	{
		scopes_.back()[name] = std::move(v);
	}
	bool bind_targets(const std::vector<std::string> &targets, const JinjaVal &val);
	bool to_sequence(const JinjaVal &v, std::vector<JinjaVal> &out) const;
	FlowCtrl exec_stmts(const std::vector<StmtPtr> &stmts, JinjaStr &out);

	bool eval_call_args(const CallArgs &ca, std::vector<JinjaVal> &pos_out,
	                    std::vector<std::pair<std::string, JinjaVal>> &kw_out);
	static const JinjaVal *find_kw(const std::vector<std::pair<std::string, JinjaVal>> &kw,
	                               std::string_view name);
	bool get_attr(const JinjaVal &obj, const std::string &attr, JinjaVal &out);
	bool get_subscript(const JinjaVal &obj, const JinjaVal &idx, JinjaVal &out);
	bool eval_slice(const ExprPtr &e, JinjaVal &out);
	bool eval_test(const JinjaVal &v, const std::string &name,
	               const std::vector<JinjaVal> &args, bool &res);
	bool eval_in(const JinjaVal &needle, const JinjaVal &haystack) const;
	bool call_macro(const std::shared_ptr<MacroDef> &md, const std::vector<JinjaVal> &pos,
	                const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out);
	bool call_builtin(const std::string &name, const std::vector<JinjaVal> &pos,
	                  const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out);
	bool call_method(const BoundMethod &bm, const std::vector<JinjaVal> &pos,
	                 const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out);
	bool apply_filter(const JinjaVal &v, const std::string &name,
	                  const std::vector<JinjaVal> &pos,
	                  const std::vector<std::pair<std::string, JinjaVal>> &kw, JinjaVal &out);
	bool eval_expr(const ExprPtr &e, JinjaVal &out);
};

} /* namespace cinder::jinja_internal */

#endif /* CINDER_TEXT_JINJA_INTERNAL_RUNTIME_H */
