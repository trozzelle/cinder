/*
 * Cinder: text/jinja/value.cpp
 */
#include "text/jinja/internal/jinja_runtime.h"

#include <cmath>
#include <sstream>

namespace cinder::jinja_internal
{

JinjaVal JinjaVal::make_dict(std::shared_ptr<OrderedDict> d)
{
	JinjaVal v;
	v.kind = Kind::Dict;
	v.dict = d ? std::move(d) : std::make_shared<OrderedDict>();
	return v;
}

JinjaVal JinjaVal::make_namespace(std::shared_ptr<OrderedDict> d)
{
	JinjaVal v;
	v.kind = Kind::Namespace;
	v.dict = d ? std::move(d) : std::make_shared<OrderedDict>();
	return v;
}

bool JinjaVal::is_truthy() const
{
	switch (kind) {
	case Kind::Undefined:
	case Kind::None:
		return false;
	case Kind::Bool:
		return bval;
	case Kind::Int:
		return ival != 0;
	case Kind::Float:
		return fval != 0.0;
	case Kind::String:
		return !str.empty();
	case Kind::List:
	case Kind::Tuple:
		return list && !list->empty();
	case Kind::Dict:
		return dict && !dict->entries.empty();
	default:
		return true;
	}
}

JinjaVal from_json_untrusted(const JsonValue &j)
{
	switch (j.type()) {
	case JsonValue::Type::Null:
		return JinjaVal::make_none();
	case JsonValue::Type::Bool:
		return JinjaVal::make_bool(j.as_bool());
	case JsonValue::Type::Int:
		return JinjaVal::make_int(j.as_int());
	case JsonValue::Type::Number:
		return JinjaVal::make_float(j.as_double());
	case JsonValue::Type::String:
		return JinjaVal::make_string(j.as_string(), false);
	case JsonValue::Type::Array: {
		std::vector<JinjaVal> items;
		items.reserve(j.as_array().size());
		for (const JsonValue &e : j.as_array())
			items.push_back(from_json_untrusted(e));
		return JinjaVal::make_list(std::move(items));
	}
	case JsonValue::Type::Object: {
		auto d = std::make_shared<OrderedDict>();
		for (const std::string *k : j.ordered_keys()) {
			const JsonValue *v = j.find(*k);
			if (v)
				d->set(*k, from_json_untrusted(*v));
		}
		return JinjaVal::make_dict(std::move(d));
	}
	}
	return JinjaVal::make_none();
}

JsonValue to_json_val(const JinjaVal &v, bool &any_untrusted, uint32_t depth)
{
	if (depth > 64u)
		return JsonValue(nullptr);
	switch (v.kind) {
	case JinjaVal::Kind::Undefined:
	case JinjaVal::Kind::None:
		return JsonValue(nullptr);
	case JinjaVal::Kind::Bool:
		return JsonValue(v.bval);
	case JinjaVal::Kind::Int:
		return JsonValue(v.ival);
	case JinjaVal::Kind::Float:
		return JsonValue(v.fval);
	case JinjaVal::Kind::String:
		if (v.str.any_untrusted())
			any_untrusted = true;
		return JsonValue(v.str.flat());
	case JinjaVal::Kind::List:
	case JinjaVal::Kind::Tuple: {
		JsonValue a = JsonValue::make_array();
		if (v.list) {
			for (const JinjaVal &e : *v.list)
				a.push_back(to_json_val(e, any_untrusted, depth + 1u));
		}
		return a;
	}
	case JinjaVal::Kind::Dict:
	case JinjaVal::Kind::Namespace: {
		JsonValue o = JsonValue::make_object();
		if (v.dict) {
			for (const auto &kv : v.dict->entries)
				o[kv.first] = to_json_val(kv.second, any_untrusted, depth + 1u);
		}
		return o;
	}
	default:
		return JsonValue(nullptr);
	}
}

/* Format a value as Python/Jinja str() while preserving provenance. */
JinjaStr val_to_str(const JinjaVal &v, bool repr_strings, uint32_t depth)
{
	if (depth > 32u)
		return JinjaStr("...", false);
	switch (v.kind) {
	case JinjaVal::Kind::Undefined:
		return JinjaStr();
	case JinjaVal::Kind::None:
		return JinjaStr("None", false);
	case JinjaVal::Kind::Bool:
		return JinjaStr(v.bval ? "True" : "False", false);
	case JinjaVal::Kind::Int:
		return JinjaStr(std::to_string(v.ival), false);
	case JinjaVal::Kind::Float: {
		JsonDumpsOptions o;
		return JinjaStr(json_dumps_python(JsonValue(v.fval), o), false);
	}
	case JinjaVal::Kind::String:
		if (!repr_strings)
			return v.str;
		{
			JinjaStr out("'", !v.str.any_untrusted());
			out.append(v.str);
			out.append("'", !v.str.any_untrusted());
			return out;
		}
	case JinjaVal::Kind::List:
	case JinjaVal::Kind::Tuple: {
		JinjaStr out;
		out.append(v.kind == JinjaVal::Kind::List ? "[" : "(", false);
		if (v.list) {
			for (size_t i = 0u; i < v.list->size(); i++) {
				if (i > 0u)
					out.append(", ", false);
				out.append(val_to_str((*v.list)[i], true, depth + 1u));
			}
			if (v.kind == JinjaVal::Kind::Tuple && v.list->size() == 1u)
				out.append(",", false);
		}
		out.append(v.kind == JinjaVal::Kind::List ? "]" : ")", false);
		return out;
	}
	case JinjaVal::Kind::Dict: {
		JinjaStr out;
		out.append("{", false);
		if (v.dict) {
			for (size_t i = 0u; i < v.dict->entries.size(); i++) {
				if (i > 0u)
					out.append(", ", false);
				out.append("'", false);
				out.append(v.dict->entries[i].first, false);
				out.append("': ", false);
				out.append(val_to_str(v.dict->entries[i].second, true, depth + 1u));
			}
		}
		out.append("}", false);
		return out;
	}
	default:
		return JinjaStr();
	}
}

bool val_equals(const JinjaVal &a, const JinjaVal &b, uint32_t depth)
{
	if (depth > 32u)
		return false;
	if (a.kind == JinjaVal::Kind::Undefined && b.kind == JinjaVal::Kind::Undefined)
		return true;
	if (a.kind == JinjaVal::Kind::None && b.kind == JinjaVal::Kind::None)
		return true;
	if (a.kind == JinjaVal::Kind::Bool && b.kind == JinjaVal::Kind::Bool)
		return a.bval == b.bval;
	if ((a.kind == JinjaVal::Kind::Int || a.kind == JinjaVal::Kind::Bool) &&
	    (b.kind == JinjaVal::Kind::Int || b.kind == JinjaVal::Kind::Bool)) {
		const int64_t av = (a.kind == JinjaVal::Kind::Bool) ? (a.bval ? 1 : 0) : a.ival;
		const int64_t bv = (b.kind == JinjaVal::Kind::Bool) ? (b.bval ? 1 : 0) : b.ival;
		return av == bv;
	}
	if ((a.is_number() || a.kind == JinjaVal::Kind::Bool) &&
	    (b.is_number() || b.kind == JinjaVal::Kind::Bool))
		return a.as_double() == b.as_double();
	if (a.kind == JinjaVal::Kind::String && b.kind == JinjaVal::Kind::String)
		return a.str.flat() == b.str.flat();
	if ((a.kind == JinjaVal::Kind::List || a.kind == JinjaVal::Kind::Tuple) &&
	    (b.kind == JinjaVal::Kind::List || b.kind == JinjaVal::Kind::Tuple)) {
		if (!a.list || !b.list || a.list->size() != b.list->size())
			return false;
		for (size_t i = 0u; i < a.list->size(); i++) {
			if (!val_equals((*a.list)[i], (*b.list)[i], depth + 1u))
				return false;
		}
		return true;
	}
	if (a.kind == JinjaVal::Kind::Dict && b.kind == JinjaVal::Kind::Dict) {
		if (!a.dict || !b.dict || a.dict->entries.size() != b.dict->entries.size())
			return false;
		for (const auto &kv : a.dict->entries) {
			const JinjaVal *other = b.dict->find(kv.first);
			if (!other || !val_equals(kv.second, *other, depth + 1u))
				return false;
		}
		return true;
	}
	return false;
}

int val_compare(const JinjaVal &a, const JinjaVal &b, bool &comparable)
{
	comparable = true;
	if ((a.is_number() || a.kind == JinjaVal::Kind::Bool) &&
	    (b.is_number() || b.kind == JinjaVal::Kind::Bool)) {
		const double da = a.as_double();
		const double db = b.as_double();
		return (da < db) ? -1 : ((da > db) ? 1 : 0);
	}
	if (a.kind == JinjaVal::Kind::String && b.kind == JinjaVal::Kind::String) {
		const std::string fa = a.str.flat();
		const std::string fb = b.str.flat();
		return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
	}
	comparable = false;
	return 0;
}

} /* namespace cinder::jinja_internal */
