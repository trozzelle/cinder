/*
 * Cinder Track C: text/tool_call/tool_call_schema_and_resolve.cpp
 *
 * Shared tool-call helpers, XML schema resolution/coercion, format resolution,
 * OpenAI tools/tool_choice/message validation, and tool-call ID generation.
 */
#include "text/internal/tool_call_internal.h"

#include "base/json.h"
#include "text/grammar.h"
#include "text/tokenizer.h"
#include "text/tool_call.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder
{

namespace tool_call_detail
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_ws(char c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string_view trim_view(std::string_view s)
{
	size_t a = 0, b = s.size();
	while (a < b && is_ws(s[a]))
		a++;
	while (b > a && is_ws(s[b - 1]))
		b--;
	return s.substr(a, b - a);
}

bool tool_name_char(char c)
{
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
	       c == '_' || c == '-';
}

bool valid_tool_name(const std::string &n)
{
	if (n.empty() || n.size() > 64u)
		return false;
	for (char c : n) {
		if (!tool_name_char(c))
			return false;
	}
	return true;
}

std::string dumps_compact(const JsonValue &v)
{
	JsonDumpsOptions o;
	o.compact = true;
	return json_dumps_python(v, o);
}

bool parse_ordered(std::string_view text, JsonValue &out)
{
	JsonParseOptions po;
	po.preserve_key_order = true;
	return json_parse(text, out, nullptr, po) == 0;
}

const ToolFunction *find_tool(const std::vector<ToolFunction> *tools, const std::string &name)
{
	if (!tools)
		return nullptr;
	for (const ToolFunction &t : *tools) {
		if (t.name == name)
			return &t;
	}
	return nullptr;
}

/* Length of the longest suffix of buf that is a proper prefix of tag. */
size_t partial_tag_suffix(std::string_view buf, std::string_view tag)
{
	const size_t max_k = std::min(buf.size(), tag.size() - 1u);
	for (size_t k = max_k; k > 0u; k--) {
		if (buf.compare(buf.size() - k, k, tag.substr(0, k)) == 0)
			return k;
	}
	return 0u;
}

/* True when pos in body lies inside a JSON string literal (body scanned from its start). */
bool inside_json_string(const std::string &body, size_t pos)
{
	bool in_str = false, esc = false;
	for (size_t i = 0; i < pos && i < body.size(); i++) {
		const char c = body[i];
		if (!in_str) {
			in_str = c == '"';
		} else if (esc) {
			esc = false;
		} else if (c == '\\') {
			esc = true;
		} else if (c == '"') {
			in_str = false;
		}
	}
	return in_str;
}

/*
 * Resolve local $ref chains and merge allOf / $ref-with-siblings into one
 * schema object owned by c.
 */
int xml_resolve_schema(JsonSchemaCompiler &c, const JsonValue &schema, const JsonValue *&out,
                       std::string *err)
{
	out = c.resolve(schema);
	if (!out) {
		set_err(err,
		        c.error().empty() ? "unresolvable $ref in tool parameters" : c.error());
		return -EINVAL;
	}
	if (out->is_object() && (out->find("allOf") || out->find("$ref"))) {
		int rc = c.merge_all_of(*out, out);
		if (rc != 0) {
			set_err(err, c.error());
			out = nullptr;
			return rc;
		}
	}
	return 0;
}

/*
 * JSON types a Qwen XML parameter schema admits: its own type / enum / const, those
 * of its anyOf / oneOf members, and the intersection over allOf parts, with local
 * $ref and allOf resolved via c. Each schema node is visited at most once (shared or
 * self-referencing definitions add nothing new), and at most 256 nodes are visited.
 */
void xml_collect_types(JsonSchemaCompiler &c, const JsonValue &s0, std::vector<std::string> &types,
                       std::vector<const JsonValue *> &seen)
{
	const JsonValue *s = nullptr;
	if (xml_resolve_schema(c, s0, s) != 0 || !s || !s->is_object() || seen.size() >= 256u ||
	    std::find(seen.begin(), seen.end(), s) != seen.end())
		return;
	seen.push_back(s);
	auto add = [&](const std::string &t) {
		if (std::find(types.begin(), types.end(), t) == types.end())
			types.push_back(t);
	};
	if (const JsonValue *t = s->find("type")) {
		if (t->is_string())
			add(t->as_string());
		else if (t->is_array())
			for (const JsonValue &x : t->as_array())
				if (x.is_string())
					add(x.as_string());
	}
	std::vector<const JsonValue *> lits;
	if (const JsonValue *c = s->find("const"))
		lits.push_back(c);
	if (const JsonValue *en = s->find("enum"); en && en->is_array())
		for (const JsonValue &v : en->as_array())
			lits.push_back(&v);
	for (const JsonValue *lit : lits)
		add(lit->is_string()   ? "string"
		    : lit->is_bool()   ? "boolean"
		    : lit->is_int()    ? "integer"
		    : lit->is_number() ? "number"
		    : lit->is_null()   ? "null"
		    : lit->is_array()  ? "array"
		                       : "object");
	if (s->find("nullable") && s->find("nullable")->as_bool(false))
		add("null");
	for (const char *k : {"anyOf", "oneOf"}) {
		if (const JsonValue *alts = s->find(k); alts && alts->is_array())
			for (const JsonValue &a : alts->as_array())
				xml_collect_types(c, a, types, seen);
	}
	/* allOf: a value must satisfy every typed part (integer within number). */
	if (const JsonValue *all = s->find("allOf"); all && all->is_array()) {
		std::vector<std::string> inter;
		bool first = true;
		for (const JsonValue &part : all->as_array()) {
			std::vector<std::string> pt;
			xml_collect_types(c, part, pt, seen);
			if (pt.empty())
				continue;
			if (first) {
				inter = std::move(pt);
				first = false;
				continue;
			}
			std::vector<std::string> next;
			for (const std::string &a : inter) {
				for (const std::string &b : pt) {
					const std::string keep =
						a == b ? a
						: ((a == "integer" && b == "number") ||
					           (a == "number" && b == "integer"))
							? "integer"
							: "";
					if (!keep.empty() &&
					    std::find(next.begin(), next.end(), keep) == next.end())
						next.push_back(keep);
				}
			}
			inter = std::move(next);
		}
		for (const std::string &t : inter)
			add(t);
	}
}

std::vector<std::string> xml_schema_types(JsonSchemaCompiler &c, const JsonValue *schema)
{
	std::vector<std::string> types;
	std::vector<const JsonValue *> seen;
	if (schema)
		xml_collect_types(c, *schema, types, seen);
	return types;
}

bool xml_param_is_json_typed(JsonSchemaCompiler &c, const JsonValue *ps)
{
	if (!ps)
		return false;
	const std::vector<std::string> types = xml_schema_types(c, ps);
	return !types.empty() && std::find(types.begin(), types.end(), "string") == types.end();
}

/* Raw XML spelling of an enum / const value: strings as-is, everything else as compact JSON. */
std::string xml_literal(const JsonValue &v)
{
	return v.is_string() ? v.as_string() : dumps_compact(v);
}

/* Convert one Qwen XML parameter value using its JSON schema type(s); c resolves local $ref/allOf. */
JsonValue convert_xml_param(const std::string &raw, const JsonValue *schema, JsonSchemaCompiler *c)
{
	const JsonValue *rs = nullptr;
	if (schema && c)
		xml_resolve_schema(*c, *schema, rs);
	/* enum / const: the value is one of the listed literals, spelled as the forced grammar spells them. */
	if (rs && rs->is_object() && (rs->find("const") || rs->find("enum"))) {
		std::vector<const JsonValue *> lits;
		if (const JsonValue *cv = rs->find("const"))
			lits.push_back(cv);
		if (const JsonValue *en = rs->find("enum"); en && en->is_array()) {
			if (rs->find("const")) {
				std::vector<const JsonValue *> inter;
				for (const JsonValue *v : lits)
					for (const JsonValue &ev : en->as_array())
						if (dumps_compact(*v) == dumps_compact(ev)) {
							inter.push_back(v);
							break;
						}
				lits = std::move(inter);
			} else {
				for (const JsonValue &v : en->as_array())
					lits.push_back(&v);
			}
		}
		for (const JsonValue *v : lits)
			if (raw == xml_literal(*v))
				return *v;
	}
	const std::vector<std::string> types =
		(rs && c) ? xml_schema_types(*c, rs) : std::vector<std::string>{};
	auto has = [&](const char *t) {
		return std::find(types.begin(), types.end(), t) != types.end();
	};
	if (raw == "null" && (types.empty() || has("null")))
		return JsonValue(nullptr);
	if (has("string") || types.empty())
		return JsonValue(raw);
	const std::string_view tv = trim_view(raw);
	const std::string t(tv);
	if (has("integer") && !t.empty()) {
		char *ep = nullptr;
		errno = 0;
		const long long v = std::strtoll(t.c_str(), &ep, 10);
		if (errno == 0 && ep && *ep == '\0')
			return JsonValue(static_cast<int64_t>(v));
	}
	if (has("number") && !t.empty()) {
		char *ep = nullptr;
		const double d = std::strtod(t.c_str(), &ep);
		if (ep && *ep == '\0' && std::isfinite(d)) {
			if (t.find_first_of(".eE") == std::string::npos && std::fabs(d) < 9.0e15)
				return JsonValue(static_cast<int64_t>(d));
			return JsonValue(d);
		}
	}
	if (has("boolean")) {
		std::string l = t;
		for (char &c : l)
			c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		if (l == "true")
			return JsonValue(true);
		if (l == "false")
			return JsonValue(false);
	}
	if (has("null") && (t == "None" || t == "null"))
		return JsonValue(nullptr);
	if (has("object") || has("array")) {
		JsonValue v;
		if (parse_ordered(t, v) && (v.is_object() || v.is_array()))
			return v;
	}
	return JsonValue(raw);
}

} /* namespace tool_call_detail */

using namespace tool_call_detail;

bool parse_tool_call_format_name(std::string_view name, ToolCallFormat &out, bool *is_auto)
{
	if (is_auto)
		*is_auto = false;
	std::string norm;
	norm.reserve(name.size());
	for (char c : trim_view(name)) {
		if (c == '-')
			norm.push_back('_');
		else
			norm.push_back(
				static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	}
	if (norm == "auto") {
		out = ToolCallFormat::None;
		if (is_auto)
			*is_auto = true;
		return true;
	}
	if (norm == "none") {
		out = ToolCallFormat::None;
		return true;
	}
	if (norm == "hermes") {
		out = ToolCallFormat::Hermes;
		return true;
	}
	if (norm == "qwen_xml" || norm == "qwen") {
		out = ToolCallFormat::QwenXml;
		return true;
	}
	if (norm == "llama3" || norm == "llama3_json") {
		out = ToolCallFormat::Llama3Json;
		return true;
	}
	if (norm == "inkling2" || norm == "inkling2_json") {
		out = ToolCallFormat::Inkling2;
		return true;
	}
	if (norm == "glm_xml" || norm == "glm") {
		out = ToolCallFormat::GlmXml;
		return true;
	}
	if (norm == "kimi_k2" || norm == "kimi") {
		out = ToolCallFormat::KimiK2;
		return true;
	}
	if (norm == "mistral") {
		out = ToolCallFormat::Mistral;
		return true;
	}
	if (norm == "deepseek") {
		out = ToolCallFormat::DeepSeek;
		return true;
	}
	if (norm == "gemma") {
		out = ToolCallFormat::Gemma;
		return true;
	}
	if (norm == "minimax") {
		out = ToolCallFormat::MiniMax;
		return true;
	}
	return false;
}

ResolvedToolFormat resolve_tool_call_format(std::string_view parser_override,
                                            std::string_view chat_template,
                                            const Tokenizer &tokenizer, ArchKind arch)
{
	static constexpr std::string_view kDsCallsBegin = "<\xef\xbd\x9c"
							  "tool\xe2\x96\x81"
							  "calls\xe2\x96\x81"
							  "begin\xef\xbd\x9c>";
	static constexpr std::string_view kDsFnSep = "function<\xef\xbd\x9c"
						     "tool\xe2\x96\x81"
						     "sep\xef\xbd\x9c>";

	auto detect_variant = [&](ToolCallFormat fmt) -> ToolFormatVariant {
		if (fmt == ToolCallFormat::Mistral) {
			if (chat_template.find("[ARGS]") != std::string_view::npos ||
			    tokenizer.has_special_token("[ARGS]"))
				return ToolFormatVariant::MistralV11;
		} else if (fmt == ToolCallFormat::DeepSeek) {
			if (chat_template.find(kDsCallsBegin) != std::string_view::npos &&
			    chat_template.find(kDsFnSep) == std::string_view::npos &&
			    chat_template.find("```json") == std::string_view::npos)
				return ToolFormatVariant::DeepSeekV31;
		}
		return ToolFormatVariant::Default;
	};

	/* 1. Explicit CLI override */
	if (!trim_view(parser_override).empty()) {
		ToolCallFormat parsed = ToolCallFormat::None;
		bool is_auto = false;
		if (parse_tool_call_format_name(parser_override, parsed, &is_auto) && !is_auto)
			return ResolvedToolFormat{parsed, detect_variant(parsed)};
	}

	/* 2. Active chat_template marker scan (most specific first) */
	if (!chat_template.empty()) {
		ToolCallFormat detected = ToolCallFormat::None;
		if (chat_template.find("<|content_invoke_tool_json|>") != std::string_view::npos)
			detected = ToolCallFormat::Inkling2;
		else if (chat_template.find("<minimax:tool_call>") != std::string_view::npos)
			detected = ToolCallFormat::MiniMax;
		else if (chat_template.find("<|tool_calls_section_begin|>") !=
		         std::string_view::npos)
			detected = ToolCallFormat::KimiK2;
		else if (chat_template.find(kDsCallsBegin) != std::string_view::npos)
			detected = ToolCallFormat::DeepSeek;
		else if (chat_template.find("<start_function_call>") != std::string_view::npos)
			detected = ToolCallFormat::Gemma;
		else if (chat_template.find("[TOOL_CALLS]") != std::string_view::npos)
			detected = ToolCallFormat::Mistral;
		else if (chat_template.find("<arg_key>") != std::string_view::npos)
			detected = ToolCallFormat::GlmXml;
		else if (chat_template.find("<function=") != std::string_view::npos &&
		         chat_template.find("<parameter=") != std::string_view::npos)
			detected = ToolCallFormat::QwenXml;
		else if (chat_template.find("<tool_call>") != std::string_view::npos)
			detected = ToolCallFormat::Hermes;
		else if (chat_template.find("<|python_tag|>") != std::string_view::npos ||
		         (chat_template.find("<|start_header_id|>") != std::string_view::npos &&
		          chat_template.find("ipython") != std::string_view::npos))
			detected = ToolCallFormat::Llama3Json;

		if (detected != ToolCallFormat::None)
			return ResolvedToolFormat{detected, detect_variant(detected)};
	}

	/* 3. Vocabulary special-token fallback, then ArchKind */
	if (tokenizer.has_special_token("<minimax:tool_call>"))
		return ResolvedToolFormat{ToolCallFormat::MiniMax, ToolFormatVariant::Default};
	if (tokenizer.has_special_token("<|tool_calls_section_begin|>"))
		return ResolvedToolFormat{ToolCallFormat::KimiK2, ToolFormatVariant::Default};
	if (tokenizer.has_special_token(kDsCallsBegin))
		return ResolvedToolFormat{ToolCallFormat::DeepSeek,
		                          detect_variant(ToolCallFormat::DeepSeek)};
	if (tokenizer.has_special_token("[TOOL_CALLS]"))
		return ResolvedToolFormat{ToolCallFormat::Mistral,
		                          detect_variant(ToolCallFormat::Mistral)};
	if (tokenizer.has_special_token("<start_function_call>"))
		return ResolvedToolFormat{ToolCallFormat::Gemma, ToolFormatVariant::Default};
	if (tokenizer.has_special_token("<arg_key>"))
		return ResolvedToolFormat{ToolCallFormat::GlmXml, ToolFormatVariant::Default};
	const ToolCallFormat arch_fmt =
		tool_call_format_for(arch, tokenizer.has_llama3_chat_tokens());
	return ResolvedToolFormat{arch_fmt, detect_variant(arch_fmt)};
}
int parse_tools(const JsonValue &tools, std::vector<ToolFunction> &out, std::string *err)
{
	out.clear();
	if (!tools.is_array()) {
		set_err(err, "'tools' must be an array");
		return -EINVAL;
	}
	if (tools.as_array().size() > 128u) {
		set_err(err, "'tools' supports at most 128 functions");
		return -EINVAL;
	}
	for (size_t i = 0; i < tools.as_array().size(); i++) {
		const JsonValue &t = tools.as_array()[i];
		const std::string where = "tools[" + std::to_string(i) + "]";
		if (!t.is_object()) {
			set_err(err, where + " must be an object");
			return -EINVAL;
		}
		const JsonValue *type = t.find("type");
		if (!type || !type->is_string() || type->as_string() != "function") {
			set_err(err, where + ".type must be \"function\"");
			return -EINVAL;
		}
		const JsonValue *fn = t.find("function");
		if (!fn || !fn->is_object()) {
			set_err(err, where + ".function must be an object");
			return -EINVAL;
		}
		ToolFunction tf;
		const JsonValue *name = fn->find("name");
		if (!name || !name->is_string() || !valid_tool_name(name->as_string())) {
			set_err(err, where + ".function.name must match ^[a-zA-Z0-9_-]{1,64}$");
			return -EINVAL;
		}
		tf.name = name->as_string();
		if (find_tool(&out, tf.name)) {
			set_err(err, "duplicate tool function name '" + tf.name + "'");
			return -EINVAL;
		}
		if (const JsonValue *d = fn->find("description")) {
			if (!d->is_string()) {
				set_err(err, where + ".function.description must be a string");
				return -EINVAL;
			}
			tf.description = d->as_string();
		}
		if (const JsonValue *p = fn->find("parameters")) {
			if (!p->is_object()) {
				set_err(err, where + ".function.parameters must be a JSON schema "
				                     "object");
				return -EINVAL;
			}
			tf.parameters = *p;
			tf.has_parameters = true;
		} else {
			tf.parameters = JsonValue::make_object();
		}
		out.push_back(std::move(tf));
	}
	return 0;
}

int parse_tool_choice(const JsonValue *choice, const std::vector<ToolFunction> &tools,
                      ToolChoice &out, std::string *err)
{
	out = ToolChoice{};
	out.mode = tools.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
	if (!choice || choice->is_null())
		return 0;
	if (choice->is_string()) {
		const std::string &s = choice->as_string();
		if (s == "none") {
			out.mode = ToolChoiceMode::None;
		} else if (s == "auto") {
			out.mode = tools.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
		} else if (s == "required") {
			if (tools.empty()) {
				set_err(err,
				        "tool_choice \"required\" needs a non-empty 'tools' array");
				return -EINVAL;
			}
			out.mode = ToolChoiceMode::Required;
		} else {
			set_err(err, "tool_choice must be \"none\", \"auto\", \"required\" or a "
			             "function object");
			return -EINVAL;
		}
		return 0;
	}
	if (choice->is_object()) {
		const JsonValue *type = choice->find("type");
		if (!type || !type->is_string() || type->as_string() != "function") {
			set_err(err, "tool_choice object must have type \"function\"");
			return -EINVAL;
		}
		const JsonValue *name = nullptr;
		if (const JsonValue *fn = choice->find("function"); fn && fn->is_object())
			name = fn->find("name");
		if (!name)
			name = choice->find("name");
		if (!name || !name->is_string()) {
			set_err(err, "tool_choice.function.name must be a string");
			return -EINVAL;
		}
		if (!find_tool(&tools, name->as_string())) {
			set_err(err,
			        "tool_choice names unknown function '" + name->as_string() + "'");
			return -EINVAL;
		}
		out.mode = ToolChoiceMode::Function;
		out.name = name->as_string();
		return 0;
	}
	set_err(err, "tool_choice must be a string or object");
	return -EINVAL;
}

int parse_message_tool_calls(const JsonValue &tool_calls, std::vector<ChatToolCall> &out,
                             std::string *err)
{
	out.clear();
	if (tool_calls.is_null())
		return 0;
	if (!tool_calls.is_array()) {
		set_err(err, "message tool_calls must be an array");
		return -EINVAL;
	}
	for (const JsonValue &tc : tool_calls.as_array()) {
		if (!tc.is_object()) {
			set_err(err, "each tool_calls entry must be an object");
			return -EINVAL;
		}
		const JsonValue *fn = tc.find("function");
		if (!fn || !fn->is_object()) {
			set_err(err, "tool_calls[].function must be an object");
			return -EINVAL;
		}
		const JsonValue *name = fn->find("name");
		if (!name || !name->is_string() || name->as_string().empty()) {
			set_err(err, "tool_calls[].function.name must be a non-empty string");
			return -EINVAL;
		}
		ChatToolCall c;
		c.name = name->as_string();
		if (const JsonValue *id = tc.find("id"); id && id->is_string())
			c.id = id->as_string();
		if (const JsonValue *a = fn->find("arguments")) {
			if (a->is_string())
				c.arguments = a->as_string();
			else if (a->is_object())
				c.arguments = dumps_compact(*a);
			else {
				set_err(err, "tool_calls[].function.arguments must be a JSON "
				             "string or object");
				return -EINVAL;
			}
		}
		if (c.arguments.empty())
			c.arguments = "{}";
		out.push_back(std::move(c));
	}
	return 0;
}

/* ------------------------------------------------------------------------ */
/* Output parsing                                                           */
/* ------------------------------------------------------------------------ */

std::string make_tool_call_id()
{
	static std::atomic<uint64_t> counter{0u};
	thread_local std::mt19937_64 rng{
		std::random_device{}() ^
		(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&counter)) << 1)};
	const uint64_t a =
		rng() ^ (counter.fetch_add(1u, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
	const uint64_t b = rng();
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%016llx%08llx", static_cast<unsigned long long>(a),
	              static_cast<unsigned long long>(b & 0xFFFFFFFFull));
	return std::string("call_") + buf;
}

} /* namespace cinder */
