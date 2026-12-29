/*
 * Cinder Track C: engine/tool_call.cpp
 *
 * OpenAI tool-calling validation, chat-template pieces, output parsing and
 * forced-call grammars for the Hermes JSON, Qwen XML, Llama 3.x JSON and Inkling 2 JSON formats.
 */
#include "text/tool_call_internal.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace cinder {

namespace tool_call_detail {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string_view trim_view(std::string_view s)
{
	size_t a = 0, b = s.size();
	while (a < b && is_ws(s[a]))
		a++;
	while (b > a && is_ws(s[b - 1]))
		b--;
	return s.substr(a, b - a);
}

static bool tool_name_char(char c)
{
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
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
			norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	}
	if (norm == "auto") {
		out = ToolCallFormat::None;
		if (is_auto)
			*is_auto = true;
		return true;
	}
	if (norm == "none")                                   { out = ToolCallFormat::None;       return true; }
	if (norm == "hermes")                                 { out = ToolCallFormat::Hermes;     return true; }
	if (norm == "qwen_xml" || norm == "qwen")             { out = ToolCallFormat::QwenXml;    return true; }
	if (norm == "llama3" || norm == "llama3_json")        { out = ToolCallFormat::Llama3Json; return true; }
	if (norm == "inkling2" || norm == "inkling2_json")    { out = ToolCallFormat::Inkling2;   return true; }
	if (norm == "glm_xml" || norm == "glm")               { out = ToolCallFormat::GlmXml;     return true; }
	if (norm == "kimi_k2" || norm == "kimi")              { out = ToolCallFormat::KimiK2;     return true; }
	if (norm == "mistral")                                { out = ToolCallFormat::Mistral;    return true; }
	if (norm == "deepseek")                               { out = ToolCallFormat::DeepSeek;   return true; }
	if (norm == "gemma")                                  { out = ToolCallFormat::Gemma;      return true; }
	if (norm == "minimax")                                { out = ToolCallFormat::MiniMax;    return true; }
	return false;
}

ResolvedToolFormat resolve_tool_call_format(std::string_view parser_override,
					    std::string_view chat_template,
					    const Tokenizer &tokenizer,
					    ArchKind arch)
{
	static constexpr std::string_view kDsCallsBegin =
		"<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>";
	static constexpr std::string_view kDsFnSep =
		"function<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>";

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
		bool           is_auto = false;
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
		else if (chat_template.find("<|tool_calls_section_begin|>") != std::string_view::npos)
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
		return ResolvedToolFormat{ToolCallFormat::DeepSeek, detect_variant(ToolCallFormat::DeepSeek)};
	if (tokenizer.has_special_token("[TOOL_CALLS]"))
		return ResolvedToolFormat{ToolCallFormat::Mistral, detect_variant(ToolCallFormat::Mistral)};
	if (tokenizer.has_special_token("<start_function_call>"))
		return ResolvedToolFormat{ToolCallFormat::Gemma, ToolFormatVariant::Default};
	if (tokenizer.has_special_token("<arg_key>"))
		return ResolvedToolFormat{ToolCallFormat::GlmXml, ToolFormatVariant::Default};
	const ToolCallFormat arch_fmt = tool_call_format_for(arch, tokenizer.has_llama3_chat_tokens());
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
				set_err(err, where + ".function.parameters must be a JSON schema object");
				return -EINVAL;
			}
			tf.parameters     = *p;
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
				set_err(err, "tool_choice \"required\" needs a non-empty 'tools' array");
				return -EINVAL;
			}
			out.mode = ToolChoiceMode::Required;
		} else {
			set_err(err, "tool_choice must be \"none\", \"auto\", \"required\" or a function object");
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
			set_err(err, "tool_choice names unknown function '" + name->as_string() + "'");
			return -EINVAL;
		}
		out.mode = ToolChoiceMode::Function;
		out.name = name->as_string();
		return 0;
	}
	set_err(err, "tool_choice must be a string or object");
	return -EINVAL;
}

int parse_message_tool_calls(const JsonValue &tool_calls, std::vector<ChatToolCall> &out, std::string *err)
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
				set_err(err, "tool_calls[].function.arguments must be a JSON string or object");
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
	thread_local std::mt19937_64 rng{std::random_device{}() ^
					 (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&counter)) << 1)};
	const uint64_t a = rng() ^ (counter.fetch_add(1u, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
	const uint64_t b = rng();
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%016llx%08llx", static_cast<unsigned long long>(a),
		      static_cast<unsigned long long>(b & 0xFFFFFFFFull));
	return std::string("call_") + buf;
}

ToolCallStreamParser::ToolCallStreamParser(ToolCallFormat fmt, const std::vector<ToolFunction> *tools)
	: fmt_(fmt), tools_(tools) {}

namespace {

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
} /* namespace */

namespace tool_call_detail {

/*
 * Resolve local $ref chains and merge allOf / $ref-with-siblings into one
 * schema object owned by c.
 */
int xml_resolve_schema(JsonSchemaCompiler &c, const JsonValue &schema, const JsonValue *&out,
		       std::string *err)
{
	out = c.resolve(schema);
	if (!out) {
		set_err(err, c.error().empty() ? "unresolvable $ref in tool parameters" : c.error());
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
	if (xml_resolve_schema(c, s0, s) != 0 || !s || !s->is_object() ||
	    seen.size() >= 256u || std::find(seen.begin(), seen.end(), s) != seen.end())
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
		add(lit->is_string() ? "string" : lit->is_bool() ? "boolean" : lit->is_int() ? "integer"
		    : lit->is_number() ? "number" : lit->is_null() ? "null" : lit->is_array() ? "array" : "object");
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
					const std::string keep = a == b ? a
								: ((a == "integer" && b == "number") || (a == "number" && b == "integer")) ? "integer"
								: "";
					if (!keep.empty() && std::find(next.begin(), next.end(), keep) == next.end())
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
	const std::vector<std::string> types = (rs && c) ? xml_schema_types(*c, rs) : std::vector<std::string>{};
	auto has = [&](const char *t) { return std::find(types.begin(), types.end(), t) != types.end(); };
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
bool ToolCallStreamParser::parse_hermes(const std::string &body, std::vector<ParsedToolCall> &out_calls) const
{
	JsonValue v;
	if (!parse_ordered(trim_view(body), v) || !v.is_object())
		return false;
	const JsonValue *name = v.find("name");
	if (!name || !name->is_string() || name->as_string().empty())
		return false;
	const JsonValue *args = v.find("arguments");
	if (!args)
		args = v.find("parameters");
	ParsedToolCall c;
	c.name = name->as_string();
	if (!args || args->is_null()) {
		c.arguments = "{}";
	} else if (args->is_string()) {
		c.arguments = args->as_string();
	} else if (args->is_object()) {
		c.arguments = dumps_compact(*args);
	} else {
		return false;
	}
	out_calls.push_back(std::move(c));
	return true;
}

namespace {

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
 * First Qwen XML opener ("<parameter=", "<function=", "<tool_call>") at the start of a line
 * inside a value starting at vs (for JSON-typed values, only outside JSON strings). Such an
 * opener before the value's end means the value was never closed (malformed output); the
 * same text mid-line or inside a JSON string is ordinary value content.
 */
size_t xml_value_opener(const std::string &body, size_t vs, bool json_typed)
{
	bool in_str = false, esc = false;
	for (size_t i = vs; i < body.size(); i++) {
		const char c = body[i];
		if (json_typed) {
			if (in_str) {
				if (esc)
					esc = false;
				else if (c == '\\')
					esc = true;
				else if (c == '"')
					in_str = false;
				continue;
			}
			if (c == '"') {
				in_str = true;
				continue;
			}
		}
		if (c != '<' || i == vs || body[i - 1] != '\n')
			continue;
		for (std::string_view op : {std::string_view("<parameter="), std::string_view("<function="), std::string_view("<tool_call>")})
			if (body.compare(i, op.size(), op) == 0)
				return i;
	}
	return std::string::npos;
}

/*
 * End of a Qwen XML parameter value starting at vs: the first "</parameter>", or for
 * JSON-typed values the first one outside a JSON string (as the forced grammar allows).
 * In a complete block, a JSON value that never closes its string falls back to the first
 * one and sets *fallback; while streaming it is simply not closed yet. With recover (output
 * not produced under a grammar), a line-start opener before the end makes the value
 * unterminated. npos when the value is not closed, or never was.
 */
size_t xml_param_end(const std::string &body, size_t vs, bool json_typed, bool complete, bool recover,
		     bool *fallback)
{
	static constexpr std::string_view kClose = "</parameter>";
	const size_t plain = body.find(kClose, vs);
	size_t end = plain;
	if (json_typed) {
		size_t aware = std::string::npos;
		bool in_str = false, esc = false;
		for (size_t i = vs; i < body.size() && aware == std::string::npos; i++) {
			const char c = body[i];
			if (in_str) {
				if (esc)
					esc = false;
				else if (c == '\\')
					esc = true;
				else if (c == '"')
					in_str = false;
			} else if (c == '"') {
				in_str = true;
			} else if (body.compare(i, kClose.size(), kClose) == 0) {
				aware = i;
			}
		}
		JsonValue scratch;
		if (recover && aware != std::string::npos && aware != plain &&
		    !parse_ordered(trim_view(std::string_view(body).substr(vs, aware - vs)), scratch)) {
			/* A skipped "</parameter>" must sit inside a real JSON string; otherwise quote parity is off. */
			end = plain;
			if (complete && fallback)
				*fallback = true;
		} else if (aware != std::string::npos) {
			end = aware;
		} else if (!complete) {
			end = std::string::npos;
		} else if (plain != std::string::npos && fallback) {
			*fallback = true;
		}
	}
	if (recover) {
		const size_t op = xml_value_opener(body, vs, json_typed);
		if (op != std::string::npos && (end == std::string::npos || op < end))
			return std::string::npos;
	}
	return end;
}

/* JSON-string-aware closing-tag scan shared by GLM XML (`</arg_value>`) and MiniMax (`</parameter>`). */
size_t xml_tagged_value_end(std::string_view body, size_t vs, std::string_view close_tag,
			    bool json_typed, bool complete, bool *fallback)
{
	const size_t plain = body.find(close_tag, vs);
	if (!json_typed)
		return plain;
	size_t aware = std::string_view::npos;
	bool   in_str = false, esc = false;
	for (size_t i = vs; i < body.size() && aware == std::string_view::npos; i++) {
		const char c = body[i];
		if (in_str) {
			if (esc)
				esc = false;
			else if (c == '\\')
				esc = true;
			else if (c == '"')
				in_str = false;
		} else if (c == '"') {
			in_str = true;
		} else if (body.compare(i, close_tag.size(), close_tag) == 0) {
			aware = i;
		}
	}
	if (aware != std::string_view::npos) {
		if (complete && aware != plain) {
			JsonValue scratch;
			if (!parse_ordered(trim_view(body.substr(vs, aware - vs)), scratch)) {
				if (fallback)
					*fallback = true;
				return plain;
			}
		}
		return aware;
	}
	if (!complete)
		return std::string_view::npos;
	if (plain != std::string_view::npos && fallback)
		*fallback = true;
	return plain;
}

bool parse_xml_attr(std::string_view tag_attrs, std::string_view attr_name, std::string &out);
} /* namespace */

bool ToolCallStreamParser::param_json_typed(const ToolFunction *fn, const std::string &key) const
{
	if (!fn)
		return false;
	GrammarBuilder scratch;
	JsonSchemaCompiler c(scratch, fn->parameters);
	const JsonValue *proot = nullptr;
	if (xml_resolve_schema(c, fn->parameters, proot) != 0 || !proot || !proot->is_object())
		return false;
	const JsonValue *props = proot->find("properties");
	const JsonValue *ps    = (props && props->is_object()) ? props->find(key) : nullptr;
	return xml_param_is_json_typed(c, ps);
}

bool ToolCallStreamParser::xml_inside_parameter(const std::string &body, size_t pos) const
{
	/* body follows "<function=" (bare block) or "<tool_call>" (wrapped block). */
	size_t name_at = 0u;
	if (block_open_ != "<function=") {
		const size_t f = body.find("<function=");
		if (f == std::string::npos || f >= pos)
			return false;
		name_at = f + 10u;
	}
	const size_t gt = body.find('>', name_at);
	if (gt == std::string::npos || gt >= pos)
		return false;
	const ToolFunction *fn = find_tool(tools_, std::string(trim_view(std::string_view(body).substr(name_at, gt - name_at))));
	static constexpr std::string_view kOpen = "<parameter=";
	size_t cur = gt + 1u;
	for (;;) {
		const size_t p = body.find(kOpen, cur);
		if (p == std::string::npos || p >= pos)
			return false;
		const size_t kend = body.find('>', p + kOpen.size());
		if (kend == std::string::npos || kend >= pos)
			return true;
		const std::string key(trim_view(std::string_view(body).substr(p + kOpen.size(), kend - p - kOpen.size())));
		const bool json_typed = param_json_typed(fn, key);
		const size_t ve = xml_param_end(body, kend + 1u, json_typed, /*complete=*/false, !well_formed_, nullptr);
		if (ve == std::string::npos) {
			/* Not closed: still inside, unless a line-start opener shows the value was never closed. */
			if (well_formed_)
				return true;
			const size_t op = xml_value_opener(body, kend + 1u, json_typed);
			return op == std::string::npos || op >= pos;
		}
		if (ve >= pos)
			return true;
		cur = ve + 12u;
	}
}

bool ToolCallStreamParser::glm_xml_inside_value(const std::string &body, size_t pos) const
{
	static constexpr std::string_view kKeyOpen = "<arg_key>", kKeyClose = "</arg_key>";
	static constexpr std::string_view kValOpen = "<arg_value>", kValClose = "</arg_value>";
	const std::string_view sv = body;
	size_t name_start = 0u;
	while (name_start < sv.size() && is_ws(sv[name_start]))
		name_start++;
	const size_t name_end = sv.find_first_of("\r\n<", name_start);
	const ToolFunction *fn = (name_end != std::string_view::npos && name_end > name_start)
					 ? find_tool(tools_, std::string(trim_view(sv.substr(name_start, name_end - name_start))))
					 : nullptr;
	size_t cur = (name_end == std::string_view::npos) ? sv.size() : name_end;
	while (cur < pos) {
		const size_t ko = sv.find(kKeyOpen, cur);
		if (ko == std::string_view::npos || ko >= pos)
			return false;
		const size_t kc = sv.find(kKeyClose, ko + kKeyOpen.size());
		if (kc == std::string_view::npos || kc >= pos)
			return true;
		const std::string key(trim_view(sv.substr(ko + kKeyOpen.size(), kc - (ko + kKeyOpen.size()))));
		const size_t vo = sv.find(kValOpen, kc + kKeyClose.size());
		if (vo == std::string_view::npos || vo >= pos)
			return false;
		const size_t vs = vo + kValOpen.size();
		if (vs > pos)
			return false;
		const size_t ve = xml_tagged_value_end(sv, vs, kValClose, param_json_typed(fn, key),
						       /*complete=*/false, nullptr);
		if (ve == std::string_view::npos || ve >= pos)
			return true;
		cur = ve + kValClose.size();
	}
	return false;
}

bool ToolCallStreamParser::minimax_inside_parameter(const std::string &body, size_t pos) const
{
	static constexpr std::string_view kInvOpen = "<invoke", kInvClose = "</invoke>";
	static constexpr std::string_view kParOpen = "<parameter", kParClose = "</parameter>";
	const std::string_view sv = body;
	size_t cur = 0u;
	while (cur < pos) {
		const size_t io = sv.find(kInvOpen, cur);
		if (io == std::string_view::npos || io >= pos)
			return false;
		const size_t igt = sv.find('>', io + kInvOpen.size());
		if (igt == std::string_view::npos || igt >= pos)
			return true;
		std::string name;
		(void)parse_xml_attr(sv.substr(io + kInvOpen.size(), igt - (io + kInvOpen.size())), "name", name);
		const ToolFunction *fn = name.empty() ? nullptr : find_tool(tools_, name);
		size_t pcur = igt + 1u;
		for (;;) {
			const size_t po = sv.find(kParOpen, pcur);
			const size_t ic = sv.find(kInvClose, pcur);
			if (ic != std::string_view::npos && (po == std::string_view::npos || ic < po)) {
				if (ic >= pos)
					return false;
				cur = ic + kInvClose.size();
				break;
			}
			if (po == std::string_view::npos || po >= pos)
				return false;
			const size_t pgt = sv.find('>', po + kParOpen.size());
			if (pgt == std::string_view::npos || pgt >= pos)
				return true;
			std::string key;
			(void)parse_xml_attr(sv.substr(po + kParOpen.size(), pgt - (po + kParOpen.size())), "name", key);
			const size_t vs = pgt + 1u;
			if (vs > pos)
				return false;
			const size_t ve = xml_tagged_value_end(sv, vs, kParClose, param_json_typed(fn, key),
							       /*complete=*/false, nullptr);
			if (ve == std::string_view::npos || ve >= pos)
				return true;
			pcur = ve + kParClose.size();
		}
	}
	return false;
}

bool ToolCallStreamParser::parse_qwen_xml(const std::string &body, std::vector<ParsedToolCall> &out_calls,
					  bool *clean) const
{
	/* body starts right after "<function=" */
	const size_t gt = body.find('>');
	if (gt == std::string::npos)
		return false;
	ParsedToolCall c;
	c.name = std::string(trim_view(std::string_view(body).substr(0, gt)));
	if (c.name.empty() || c.name.find('\n') != std::string::npos)
		return false;
	const ToolFunction *fn = find_tool(tools_, c.name);
	GrammarBuilder scratch;
	const JsonValue empty_params = JsonValue::make_object();
	JsonSchemaCompiler compiler(scratch, fn ? fn->parameters : empty_params);
	const JsonValue *proot = nullptr;
	if (fn && xml_resolve_schema(compiler, fn->parameters, proot) != 0)
		proot = nullptr;
	const JsonValue *props = (proot && proot->is_object()) ? proot->find("properties") : nullptr;
	JsonValue args = JsonValue::make_object();
	size_t pos = gt + 1u;
	static constexpr std::string_view kOpen = "<parameter=", kClose = "</parameter>";
	for (;;) {
		const size_t p = body.find(kOpen, pos);
		if (p == std::string::npos)
			break;
		const size_t kend = body.find('>', p + kOpen.size());
		if (kend == std::string::npos)
			return false;
		const std::string key(trim_view(std::string_view(body).substr(p + kOpen.size(), kend - p - kOpen.size())));
		const JsonValue *ps = (props && props->is_object()) ? props->find(key) : nullptr;
		const bool json_typed = xml_param_is_json_typed(compiler, ps);
		bool fallback = false;
		size_t vend = xml_param_end(body, kend + 1u, json_typed, /*complete=*/true, !well_formed_, &fallback);
		if (fallback && clean)
			*clean = false; /* a JSON value that never closed its string: the end is a guess */
		size_t next = vend == std::string::npos ? std::string::npos : vend + kClose.size();
		if (vend == std::string::npos) {
			/* Unterminated value (malformed output): it ends at the next parameter or the body end. */
			if (clean)
				*clean = false;
			/* Under a grammar a cut-off value can only continue: it runs to the end of the block. */
			vend = well_formed_ ? std::string::npos : xml_value_opener(body, kend + 1u, json_typed);
			if (vend == std::string::npos)
				vend = body.size();
			next = vend;
		}
		std::string val = body.substr(kend + 1u, vend - kend - 1u);
		if (!val.empty() && val.front() == '\n')
			val.erase(0, 1);
		if (!val.empty() && val.back() == '\n')
			val.pop_back();
		if (key.empty())
			return false;
		args[key] = convert_xml_param(val, ps, fn ? &compiler : nullptr);
		pos = next;
	}
	c.arguments = dumps_compact(args);
	out_calls.push_back(std::move(c));
	return true;
}

bool ToolCallStreamParser::parse_llama3(const std::string &body, std::vector<ParsedToolCall> &out_calls) const
{
	std::string_view s = trim_view(body);
	static constexpr std::string_view kPyTag = "<|python_tag|>";
	if (s.substr(0, kPyTag.size()) == kPyTag)
		s = trim_view(s.substr(kPyTag.size()));
	JsonValue v;
	if (!parse_ordered(s, v) || !v.is_object())
		return false;
	const JsonValue *name = v.find("name");
	const JsonValue *args = v.find("parameters");
	if (!args)
		args = v.find("arguments");
	if (!name || !name->is_string() || name->as_string().empty() || !args || !args->is_object())
		return false;
	out_calls.push_back(ParsedToolCall{name->as_string(), dumps_compact(*args)});
	return true;
}

bool ToolCallStreamParser::parse_glm_xml(const std::string &body, std::vector<ParsedToolCall> &out_calls,
					 bool *clean) const
{
	if (clean)
		*clean = true;
	std::string_view sv = trim_view(body);
	if (sv.empty())
		return false;
	size_t name_end = sv.find_first_of("\r\n<");
	std::string name(trim_view(name_end == std::string_view::npos ? sv : sv.substr(0u, name_end)));
	if (name.empty() || name.find('>') != std::string::npos || name.find('<') != std::string::npos)
		return false;

	const ToolFunction *fn = find_tool(tools_, name);
	GrammarBuilder      scratch;
	const JsonValue     empty_params = JsonValue::make_object();
	JsonSchemaCompiler  compiler(scratch, fn ? fn->parameters : empty_params);
	const JsonValue    *proot = nullptr;
	if (fn && xml_resolve_schema(compiler, fn->parameters, proot) != 0)
		proot = nullptr;
	const JsonValue *props = (proot && proot->is_object()) ? proot->find("properties") : nullptr;

	JsonValue args = JsonValue::make_object();
	size_t    pos  = (name_end == std::string_view::npos) ? sv.size() : name_end;
	static constexpr std::string_view kKeyOpen = "<arg_key>", kKeyClose = "</arg_key>";
	static constexpr std::string_view kValOpen = "<arg_value>", kValClose = "</arg_value>";

	while (pos < sv.size()) {
		const size_t ko = sv.find(kKeyOpen, pos);
		if (ko == std::string_view::npos)
			break;
		const size_t kc = sv.find(kKeyClose, ko + kKeyOpen.size());
		if (kc == std::string_view::npos)
			return false;
		const std::string key(trim_view(sv.substr(ko + kKeyOpen.size(), kc - (ko + kKeyOpen.size()))));
		if (key.empty())
			return false;
		const size_t vo = sv.find(kValOpen, kc + kKeyClose.size());
		if (vo == std::string_view::npos)
			return false;
		const size_t vs         = vo + kValOpen.size();
		const bool   json_typed = param_json_typed(fn, key);
		bool         fb         = false;
		size_t       vc         = xml_tagged_value_end(sv, vs, kValClose, json_typed,
							       /*complete=*/true, &fb);
		if (fb && clean)
			*clean = false;
		size_t next_pos = sv.size();
		if (vc == std::string_view::npos) {
			if (well_formed_)
				return false;
			if (clean)
				*clean = false;
			const size_t next_key = sv.find(kKeyOpen, vs);
			vc       = (next_key == std::string_view::npos) ? sv.size() : next_key;
			next_pos = vc;
		} else {
			next_pos = vc + kValClose.size();
		}
		std::string raw(sv.substr(vs, vc - vs));
		if (!raw.empty() && raw.front() == '\n')
			raw.erase(0u, 1u);
		if (!raw.empty() && raw.back() == '\n')
			raw.pop_back();
		const JsonValue *ps = props ? props->find(key) : nullptr;
		args[key]           = convert_xml_param(raw, ps, fn ? &compiler : nullptr);
		pos                 = next_pos;
	}
	out_calls.push_back(ParsedToolCall{std::move(name), dumps_compact(args)});
	return true;
}

bool ToolCallStreamParser::parse_kimi_k2(const std::string &body, std::vector<ParsedToolCall> &out_calls) const
{
	static constexpr std::string_view kArgBegin = "<|tool_call_argument_begin|>";
	const size_t sep = body.find(kArgBegin);
	if (sep == std::string::npos)
		return false;
	std::string_view ident = trim_view(std::string_view(body).substr(0u, sep));
	static constexpr std::string_view kFnPrefix = "functions.";
	if (ident.size() > kFnPrefix.size() && ident.substr(0u, kFnPrefix.size()) == kFnPrefix)
		ident.remove_prefix(kFnPrefix.size());
	const size_t colon = ident.rfind(':');
	if (colon != std::string_view::npos) {
		bool all_digits = (colon + 1u < ident.size());
		for (size_t i = colon + 1u; i < ident.size(); i++) {
			if (!std::isdigit(static_cast<unsigned char>(ident[i]))) {
				all_digits = false;
				break;
			}
		}
		if (all_digits)
			ident = ident.substr(0u, colon);
	}
	const std::string name(trim_view(ident));
	if (name.empty())
		return false;
	const std::string_view payload = trim_view(std::string_view(body).substr(sep + kArgBegin.size()));
	if (payload.empty()) {
		out_calls.push_back(ParsedToolCall{name, "{}"});
		return true;
	}
	JsonValue args;
	if (!parse_ordered(payload, args) || !args.is_object())
		return false;
	out_calls.push_back(ParsedToolCall{name, dumps_compact(args)});
	return true;
}

bool ToolCallStreamParser::parse_deepseek(const std::string &body, std::vector<ParsedToolCall> &out_calls) const
{
	static constexpr std::string_view kDsSep = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>";
	const size_t sep = body.find(kDsSep);
	if (sep == std::string::npos)
		return false;
	const std::string_view head = trim_view(std::string_view(body).substr(0u, sep));
	std::string_view       tail = trim_view(std::string_view(body).substr(sep + kDsSep.size()));
	std::string            name;
	if (head == "function" && (tail.empty() || tail.front() != '{')) {
		const size_t nl = tail.find('\n');
		if (nl == std::string_view::npos)
			return false;
		name = std::string(trim_view(tail.substr(0u, nl)));
		tail = trim_view(tail.substr(nl + 1u));
	} else {
		name = std::string(head);
	}
	if (name.empty())
		return false;
	/* Strip optional ```json ... ``` markdown fence (closing fence only when trailing). */
	if (tail.size() >= 3u && tail.substr(0u, 3u) == "```") {
		const size_t nl = tail.find('\n');
		if (nl != std::string_view::npos) {
			tail = trim_view(tail.substr(nl + 1u));
			if (tail.size() >= 3u && tail.substr(tail.size() - 3u) == "```")
				tail = trim_view(tail.substr(0u, tail.size() - 3u));
		}
	}
	if (tail.empty()) {
		out_calls.push_back(ParsedToolCall{std::move(name), "{}"});
		return true;
	}
	JsonValue args;
	if (!parse_ordered(tail, args) || !args.is_object())
		return false;
	out_calls.push_back(ParsedToolCall{std::move(name), dumps_compact(args)});
	return true;
}

namespace {

class GemmaValueParser {
public:
	explicit GemmaValueParser(std::string_view s) : s_(s) {}

	bool parse_object_root(JsonValue &out)
	{
		skip_ws();
		if (!parse_object(out, 0u))
			return false;
		skip_ws();
		return pos_ == s_.size();
	}

private:
	static constexpr std::string_view kEsc = "<escape>";
	std::string_view s_;
	size_t           pos_ = 0u;

	void skip_ws()
	{
		while (pos_ < s_.size() && is_ws(s_[pos_]))
			pos_++;
	}

	bool parse_escape_string(std::string &out)
	{
		if (pos_ + kEsc.size() > s_.size() || s_.substr(pos_, kEsc.size()) != kEsc)
			return false;
		pos_ += kEsc.size();
		const size_t end = s_.find(kEsc, pos_);
		if (end == std::string_view::npos)
			return false;
		out.assign(s_.substr(pos_, end - pos_));
		pos_ = end + kEsc.size();
		return true;
	}

	bool parse_json_string(std::string &out)
	{
		if (pos_ >= s_.size() || s_[pos_] != '"')
			return false;
		const size_t start = pos_;
		bool esc = false;
		pos_++;
		while (pos_ < s_.size()) {
			const char c = s_[pos_++];
			if (esc) {
				esc = false;
			} else if (c == '\\') {
				esc = true;
			} else if (c == '"') {
				JsonValue v;
				if (!parse_ordered(s_.substr(start, pos_ - start), v) || !v.is_string())
					return false;
				out = v.as_string();
				return true;
			}
		}
		return false;
	}

	bool parse_value(JsonValue &out, uint32_t depth)
	{
		if (depth > 32u)
			return false;
		skip_ws();
		if (pos_ >= s_.size())
			return false;
		if (s_.substr(pos_, kEsc.size()) == kEsc) {
			std::string str;
			if (!parse_escape_string(str))
				return false;
			out = JsonValue(std::move(str));
			return true;
		}
		if (s_[pos_] == '"') {
			std::string str;
			if (!parse_json_string(str))
				return false;
			out = JsonValue(std::move(str));
			return true;
		}
		if (s_[pos_] == '{')
			return parse_object(out, depth + 1u);
		if (s_[pos_] == '[') {
			pos_++;
			JsonValue arr = JsonValue::make_array();
			skip_ws();
			if (pos_ < s_.size() && s_[pos_] == ']') {
				pos_++;
				out = std::move(arr);
				return true;
			}
			for (;;) {
				JsonValue elem;
				if (!parse_value(elem, depth + 1u))
					return false;
				arr.push_back(std::move(elem));
				skip_ws();
				if (pos_ < s_.size() && s_[pos_] == ',') {
					pos_++;
					continue;
				}
				if (pos_ < s_.size() && s_[pos_] == ']') {
					pos_++;
					out = std::move(arr);
					return true;
				}
				return false;
			}
		}
		if (s_.substr(pos_, 4u) == "true")  { pos_ += 4u; out = JsonValue(true);    return true; }
		if (s_.substr(pos_, 5u) == "false") { pos_ += 5u; out = JsonValue(false);   return true; }
		if (s_.substr(pos_, 4u) == "null")  { pos_ += 4u; out = JsonValue(nullptr); return true; }
		/* Number */
		const size_t start = pos_;
		if (s_[pos_] == '-')
			pos_++;
		while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
					    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
					    s_[pos_] == '+' || s_[pos_] == '-')) {
			if ((s_[pos_] == '+' || s_[pos_] == '-') && pos_ > start &&
			    s_[pos_ - 1u] != 'e' && s_[pos_ - 1u] != 'E')
				break;
			pos_++;
		}
		return pos_ > start && parse_ordered(s_.substr(start, pos_ - start), out) && out.is_number();
	}

	bool parse_object(JsonValue &out, uint32_t depth)
	{
		if (depth > 32u || pos_ >= s_.size() || s_[pos_] != '{')
			return false;
		pos_++;
		JsonValue obj = JsonValue::make_object();
		skip_ws();
		if (pos_ < s_.size() && s_[pos_] == '}') {
			pos_++;
			out = std::move(obj);
			return true;
		}
		for (;;) {
			skip_ws();
			std::string key;
			if (pos_ < s_.size() && s_[pos_] == '"') {
				if (!parse_json_string(key))
					return false;
			} else if (pos_ + kEsc.size() <= s_.size() && s_.substr(pos_, kEsc.size()) == kEsc) {
				if (!parse_escape_string(key))
					return false;
			} else {
				const size_t ks = pos_;
				while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])) ||
							    s_[pos_] == '_' || s_[pos_] == '-' || s_[pos_] == '.'))
					pos_++;
				if (pos_ == ks)
					return false;
				key.assign(s_.substr(ks, pos_ - ks));
			}
			skip_ws();
			if (pos_ >= s_.size() || s_[pos_] != ':')
				return false;
			pos_++;
			JsonValue val;
			if (!parse_value(val, depth + 1u))
				return false;
			obj[key] = std::move(val);
			skip_ws();
			if (pos_ < s_.size() && s_[pos_] == ',') {
				pos_++;
				continue;
			}
			if (pos_ < s_.size() && s_[pos_] == '}') {
				pos_++;
				out = std::move(obj);
				return true;
			}
			return false;
		}
	}
};

bool gemma_inside_escape(const std::string &body, size_t pos)
{
	static constexpr std::string_view kEsc = "<escape>";
	bool   in_esc = false;
	bool   in_str = false;
	bool   bs_esc = false;
	size_t i      = 0u;
	const size_t limit = std::min(pos, body.size());
	while (i < limit) {
		if (in_str) {
			const char c = body[i++];
			if (bs_esc)
				bs_esc = false;
			else if (c == '\\')
				bs_esc = true;
			else if (c == '"')
				in_str = false;
		} else if (in_esc) {
			if (i + kEsc.size() <= limit && body.compare(i, kEsc.size(), kEsc) == 0) {
				in_esc = false;
				i += kEsc.size();
			} else {
				i++;
			}
		} else {
			if (i + kEsc.size() <= limit && body.compare(i, kEsc.size(), kEsc) == 0) {
				in_esc = true;
				i += kEsc.size();
			} else if (body[i] == '"') {
				in_str = true;
				i++;
			} else {
				i++;
			}
		}
	}
	return in_esc || in_str;
}

bool parse_xml_attr(std::string_view tag_attrs, std::string_view attr_name, std::string &out)
{
	size_t pos = 0u;
	while (pos < tag_attrs.size()) {
		while (pos < tag_attrs.size() && is_ws(tag_attrs[pos]))
			pos++;
		const size_t ks = pos;
		while (pos < tag_attrs.size() && tag_attrs[pos] != '=' && !is_ws(tag_attrs[pos]))
			pos++;
		const std::string_view key = tag_attrs.substr(ks, pos - ks);
		while (pos < tag_attrs.size() && is_ws(tag_attrs[pos]))
			pos++;
		if (pos >= tag_attrs.size() || tag_attrs[pos] != '=')
			break;
		pos++;
		while (pos < tag_attrs.size() && is_ws(tag_attrs[pos]))
			pos++;
		if (pos >= tag_attrs.size())
			break;
		std::string_view val;
		if (tag_attrs[pos] == '"' || tag_attrs[pos] == '\'') {
			const char q = tag_attrs[pos++];
			const size_t vs = pos;
			const size_t ve = tag_attrs.find(q, pos);
			if (ve == std::string_view::npos)
				return false;
			val = tag_attrs.substr(vs, ve - vs);
			pos = ve + 1u;
		} else {
			const size_t vs = pos;
			while (pos < tag_attrs.size() && !is_ws(tag_attrs[pos]))
				pos++;
			val = tag_attrs.substr(vs, pos - vs);
		}
		if (key == attr_name) {
			out.assign(val);
			return true;
		}
	}
	return false;
}

} /* namespace */

bool ToolCallStreamParser::parse_gemma(const std::string &body, std::vector<ParsedToolCall> &out_calls) const
{
	std::string_view sv = trim_view(body);
	if (sv.size() >= 5u && sv.substr(0u, 5u) == "call:")
		sv.remove_prefix(5u);
	sv = trim_view(sv);
	const size_t lb = sv.find('{');
	if (lb == std::string_view::npos)
		return false;
	const std::string name(trim_view(sv.substr(0u, lb)));
	if (name.empty())
		return false;
	const std::string_view obj_sv = trim_view(sv.substr(lb));
	JsonValue args;
	GemmaValueParser gp(obj_sv);
	if (!gp.parse_object_root(args)) {
		if (!parse_ordered(obj_sv, args) || !args.is_object())
			return false;
	}
	out_calls.push_back(ParsedToolCall{name, dumps_compact(args)});
	return true;
}

bool ToolCallStreamParser::parse_minimax(const std::string &body, std::vector<ParsedToolCall> &out_calls,
					 bool *clean) const
{
	if (clean)
		*clean = true;
	std::string_view sv    = body;
	size_t           pos   = 0u;
	size_t           added = 0u;
	static constexpr std::string_view kInvOpen = "<invoke", kInvClose = "</invoke>";
	static constexpr std::string_view kParOpen = "<parameter", kParClose = "</parameter>";
	while (pos < sv.size()) {
		const size_t io = sv.find(kInvOpen, pos);
		if (io == std::string_view::npos)
			break;
		const size_t igt = sv.find('>', io + kInvOpen.size());
		if (igt == std::string_view::npos)
			return false;
		std::string name;
		if (!parse_xml_attr(sv.substr(io + kInvOpen.size(), igt - (io + kInvOpen.size())), "name", name) ||
		    name.empty())
			return false;

		const ToolFunction *fn = find_tool(tools_, name);
		GrammarBuilder      scratch;
		const JsonValue     empty_params = JsonValue::make_object();
		JsonSchemaCompiler  compiler(scratch, fn ? fn->parameters : empty_params);
		const JsonValue    *proot = nullptr;
		if (fn && xml_resolve_schema(compiler, fn->parameters, proot) != 0)
			proot = nullptr;
		const JsonValue *props = (proot && proot->is_object()) ? proot->find("properties") : nullptr;

		JsonValue args = JsonValue::make_object();
		size_t    ppos = igt + 1u;
		size_t    ic   = std::string_view::npos;
		/* Scan <parameter> spans sequentially before matching </invoke> so </invoke> inside values never truncates. */
		while (ppos < sv.size()) {
			const size_t po = sv.find(kParOpen, ppos);
			const size_t cl = sv.find(kInvClose, ppos);
			if (cl != std::string_view::npos && (po == std::string_view::npos || cl < po)) {
				ic = cl;
				break;
			}
			if (po == std::string_view::npos)
				break;
			const size_t pgt = sv.find('>', po + kParOpen.size());
			if (pgt == std::string_view::npos)
				return false;
			std::string key;
			if (!parse_xml_attr(sv.substr(po + kParOpen.size(), pgt - (po + kParOpen.size())), "name", key) ||
			    key.empty())
				return false;
			const size_t vs         = pgt + 1u;
			const bool   json_typed = param_json_typed(fn, key);
			bool         fb         = false;
			const size_t pc = xml_tagged_value_end(sv, vs, kParClose, json_typed,
							       /*complete=*/true, &fb);
			if (fb && clean)
				*clean = false;
			if (pc == std::string_view::npos)
				return false;
			std::string raw(sv.substr(vs, pc - vs));
			if (!raw.empty() && raw.front() == '\n')
				raw.erase(0u, 1u);
			if (!raw.empty() && raw.back() == '\n')
				raw.pop_back();
			const JsonValue *ps = props ? props->find(key) : nullptr;
			args[key]           = convert_xml_param(raw, ps, fn ? &compiler : nullptr);
			ppos                = pc + kParClose.size();
		}
		if (ic == std::string_view::npos)
			return false;
		out_calls.push_back(ParsedToolCall{std::move(name), dumps_compact(args)});
		added++;
		pos = ic + kInvClose.size();
	}
	return added > 0u;
}

bool ToolCallStreamParser::parse_block(const std::string &open, const std::string &body,
				       std::vector<ParsedToolCall> &out_calls, bool *clean) const
{
	if (fmt_ == ToolCallFormat::Hermes)
		return parse_hermes(body, out_calls);
	if (fmt_ == ToolCallFormat::QwenXml) {
		if (open == "<function=")
			return parse_qwen_xml(body, out_calls, clean);
		const size_t f = body.find("<function=");
		if (f == std::string::npos)
			return false;
		std::string inner = body.substr(f + 10u);
		const size_t fe = inner.rfind("</function>");
		if (fe != std::string::npos)
			inner.resize(fe);
		return parse_qwen_xml(inner, out_calls, clean);
	}
	if (fmt_ == ToolCallFormat::GlmXml)
		return parse_glm_xml(body, out_calls, clean);
	if (fmt_ == ToolCallFormat::KimiK2)
		return parse_kimi_k2(body, out_calls);
	if (fmt_ == ToolCallFormat::DeepSeek)
		return parse_deepseek(body, out_calls);
	if (fmt_ == ToolCallFormat::Gemma)
		return parse_gemma(body, out_calls);
	if (fmt_ == ToolCallFormat::MiniMax)
		return parse_minimax(body, out_calls, clean);
	return false;
}

void ToolCallStreamParser::drain_delimited_calls(std::string_view sec_open, std::string_view sec_close,
						 std::string_view call_open, std::string_view call_close,
						 std::string &out_content, std::vector<ParsedToolCall> &out_calls,
						 bool final)
{
	auto emit_text = [&](std::string_view t) { emit_content(t, out_content); };
	if (well_formed_ && leading_ws_only_ && state_ == State::Text) {
		const size_t first = pending_.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) {
			if (!final)
				return;
		} else {
			const std::string_view rest = std::string_view(pending_).substr(first);
			if (!final && rest.size() < sec_open.size() && sec_open.substr(0u, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_     = rest.substr(0u, sec_open.size()) != sec_open;
		}
	}
	if (answer_text_) {
		emit_text(pending_);
		pending_.clear();
		return;
	}
	for (;;) {
		if (state_ == State::Text) {
			const size_t p_sec_o = pending_.find(sec_open);
			const size_t p_sec_c = pending_.find(sec_close);
			const size_t p_call  = pending_.find(call_open);
			const size_t best    = std::min({p_sec_o, p_sec_c, p_call});
			if (best == std::string::npos) {
				size_t hold = 0u;
				if (!final) {
					hold = std::max({partial_tag_suffix(pending_, sec_open),
							 partial_tag_suffix(pending_, sec_close),
							 partial_tag_suffix(pending_, call_open)});
				}
				emit_text(std::string_view(pending_).substr(0u, pending_.size() - hold));
				pending_.erase(0u, pending_.size() - hold);
				return;
			}
			emit_text(std::string_view(pending_).substr(0u, best));
			if (best == p_sec_o) {
				pending_.erase(0u, best + sec_open.size());
				holding_ws_ = true;
				continue;
			}
			if (best == p_sec_c) {
				pending_.erase(0u, best + sec_close.size());
				if (saw_call_)
					hold_ws_.clear();
				holding_ws_ = true;
				continue;
			}
			block_open_.assign(call_open);
			block_close_.assign(call_close);
			block_.clear();
			skipped_close_ = std::string::npos;
			pending_.erase(0u, best + call_open.size());
			state_ = State::InBlock;
			continue;
		}
		/* InBlock */
		const size_t scan_from = block_.size() >= block_close_.size() ? block_.size() - block_close_.size() + 1u : 0u;
		block_.append(pending_);
		pending_.clear();
		size_t ce = block_.find(block_close_, scan_from);
		while (ce != std::string::npos && inside_json_string(block_, ce)) {
			if (skipped_close_ == std::string::npos)
				skipped_close_ = ce;
			ce = block_.find(block_close_, ce + 1u);
		}
		if (ce == std::string::npos && !final)
			return;
		size_t cut    = ce == std::string::npos ? block_.size() : ce;
		size_t resume = ce == std::string::npos ? block_.size() : ce + block_close_.size();
		bool   closed = ce != std::string::npos;
		std::vector<ParsedToolCall> calls;
		bool ok = parse_block(block_open_, block_.substr(0u, cut), calls, nullptr);
		if (!ok && skipped_close_ != std::string::npos && !well_formed_) {
			calls.clear();
			cut    = skipped_close_;
			resume = skipped_close_ + block_close_.size();
			closed = true;
			ok     = parse_block(block_open_, block_.substr(0u, cut), calls, nullptr);
		}
		pending_               = block_.substr(resume);
		const std::string body = block_.substr(0u, cut);
		block_.clear();
		skipped_close_ = std::string::npos;
		state_         = State::Text;
		if (ok)
			record_calls(calls, out_calls);
		else
			emit_text(block_open_ + body + (closed ? block_close_ : std::string()));
	}
}

void ToolCallStreamParser::drain_mistral(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final)
{
	static constexpr std::string_view kTag  = "[TOOL_CALLS]";
	static constexpr std::string_view kArgs = "[ARGS]";
	auto emit_text = [&](std::string_view t) { emit_content(t, out_content); };

	if (well_formed_ && leading_ws_only_ && state_ == State::Text) {
		const size_t first = pending_.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) {
			if (!final)
				return;
		} else {
			const std::string_view rest = std::string_view(pending_).substr(first);
			if (!final && rest.size() < kTag.size() && kTag.substr(0u, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_     = rest.substr(0u, kTag.size()) != kTag;
		}
	}
	if (answer_text_) {
		emit_text(pending_);
		pending_.clear();
		return;
	}

	auto scan_balanced = [](std::string_view s, size_t start, char open_c, char close_c) -> size_t {
		if (start >= s.size() || s[start] != open_c)
			return std::string_view::npos;
		uint32_t depth  = 0u;
		bool     in_str = false;
		bool     esc    = false;
		for (size_t i = start; i < s.size(); i++) {
			const char c = s[i];
			if (in_str) {
				if (esc)          esc = false;
				else if (c == '\\') esc = true;
				else if (c == '"')  in_str = false;
				continue;
			}
			if (c == '"') {
				in_str = true;
			} else if (c == open_c) {
				depth++;
			} else if (c == close_c) {
				if (--depth == 0u)
					return i + 1u;
			}
		}
		return std::string_view::npos;
	};

	for (;;) {
		if (state_ == State::Text) {
			const size_t at = pending_.find(kTag);
			if (at == std::string::npos) {
				const size_t hold = final ? 0u : partial_tag_suffix(pending_, kTag);
				emit_text(std::string_view(pending_).substr(0u, pending_.size() - hold));
				pending_.erase(0u, pending_.size() - hold);
				return;
			}
			emit_text(std::string_view(pending_).substr(0u, at));
			pending_.erase(0u, at + kTag.size());
			block_.clear();
			state_ = State::InBlock;
			continue;
		}
		/* InBlock: right after [TOOL_CALLS] */
		block_.append(pending_);
		pending_.clear();
		auto abandon_block = [&]() {
			emit_text(kTag);
			pending_.swap(block_);
			block_.clear();
			state_ = State::Text;
		};
		size_t first = 0u;
		while (first < block_.size() && is_ws(block_[first]))
			first++;
		if (first == block_.size()) {
			if (!final)
				return;
			abandon_block();
			continue;
		}
		if (block_[first] == '[') {
			/* Mistral v3/v7 JSON array payload */
			const size_t end = scan_balanced(block_, first, '[', ']');
			if (end == std::string_view::npos) {
				if (!final)
					return;
				abandon_block();
				continue;
			}
			JsonValue arr;
			std::vector<ParsedToolCall> calls;
			bool ok = parse_ordered(std::string_view(block_).substr(first, end - first), arr) &&
				  arr.is_array() && !arr.as_array().empty();
			if (ok) {
				for (const JsonValue &item : arr.as_array()) {
					if (!item.is_object()) {
						ok = false;
						break;
					}
					const JsonValue *nm   = item.find("name");
					const JsonValue *args = item.find("arguments");
					if (!args)
						args = item.find("parameters");
					if (!nm || !nm->is_string() || nm->as_string().empty()) {
						ok = false;
						break;
					}
					ParsedToolCall c;
					c.name = nm->as_string();
					if (!args || args->is_null())
						c.arguments = "{}";
					else if (args->is_object())
						c.arguments = dumps_compact(*args);
					else if (args->is_string())
						c.arguments = args->as_string();
					else {
						ok = false;
						break;
					}
					calls.push_back(std::move(c));
				}
			}
			if (ok) {
				pending_ = block_.substr(end);
				block_.clear();
				state_ = State::Text;
				record_calls(calls, out_calls);
			} else {
				abandon_block();
			}
			continue;
		}
		/* Mistral v11: NAME[ARGS]{...} with strict streaming header validation. */
		size_t name_end = first;
		while (name_end < block_.size() && tool_name_char(block_[name_end]) && (name_end - first) < 64u)
			name_end++;
		if (name_end == first) {
			abandon_block();
			continue;
		}
		if (name_end == block_.size()) {
			if (!final)
				return;
			abandon_block();
			continue;
		}
		if ((name_end - first) == 64u && tool_name_char(block_[name_end])) {
			abandon_block();
			continue;
		}
		size_t ap = name_end;
		while (ap < block_.size() && is_ws(block_[ap]))
			ap++;
		if (ap == block_.size()) {
			if (!final)
				return;
			abandon_block();
			continue;
		}
		const size_t avail = block_.size() - ap;
		if (avail < kArgs.size()) {
			if (!final && kArgs.compare(0u, avail, block_, ap, avail) == 0)
				return;
			abandon_block();
			continue;
		}
		if (block_.compare(ap, kArgs.size(), kArgs) != 0) {
			abandon_block();
			continue;
		}
		const std::string name(block_.substr(first, name_end - first));
		size_t            obj_start = ap + kArgs.size();
		while (obj_start < block_.size() && is_ws(block_[obj_start]))
			obj_start++;
		if (obj_start == block_.size()) {
			if (!final)
				return;
			abandon_block();
			continue;
		}
		if (block_[obj_start] != '{') {
			abandon_block();
			continue;
		}
		const size_t end = scan_balanced(block_, obj_start, '{', '}');
		if (end == std::string_view::npos) {
			if (!final)
				return;
			abandon_block();
			continue;
		}
		JsonValue args;
		const bool ok = parse_ordered(std::string_view(block_).substr(obj_start, end - obj_start), args) &&
				args.is_object();
		if (ok) {
			pending_ = block_.substr(end);
			block_.clear();
			state_ = State::Text;
			std::vector<ParsedToolCall> calls{ParsedToolCall{name, dumps_compact(args)}};
			record_calls(calls, out_calls);
		} else {
			abandon_block();
		}
	}
}

void ToolCallStreamParser::drain(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final)
{
	if (fmt_ == ToolCallFormat::Inkling2) {
		drain_inkling2(out_content, out_calls, final);
		return;
	}
	if (fmt_ == ToolCallFormat::KimiK2) {
		drain_delimited_calls("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>",
				      "<|tool_call_begin|>", "<|tool_call_end|>",
				      out_content, out_calls, final);
		return;
	}
	if (fmt_ == ToolCallFormat::DeepSeek) {
		static constexpr std::string_view kDsCallsBegin =
			"<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>";
		static constexpr std::string_view kDsCallsEnd =
			"<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>";
		static constexpr std::string_view kDsCallBegin =
			"<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>";
		static constexpr std::string_view kDsCallEnd =
			"<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>";
		drain_delimited_calls(kDsCallsBegin, kDsCallsEnd, kDsCallBegin, kDsCallEnd,
				      out_content, out_calls, final);
		return;
	}
	if (fmt_ == ToolCallFormat::Mistral) {
		drain_mistral(out_content, out_calls, final);
		return;
	}
	auto emit_text = [&](std::string_view t) { emit_content(t, out_content); };
	auto call_done = [&](std::vector<ParsedToolCall> &calls) { record_calls(calls, out_calls); };
	/* A closing tag inside a JSON string, XML parameter value, or Gemma <escape> string is part of the value. */
	auto real_close = [&](size_t ce) {
		if (fmt_ == ToolCallFormat::Hermes)
			return !inside_json_string(block_, ce);
		if (fmt_ == ToolCallFormat::QwenXml)
			return !xml_inside_parameter(block_, ce);
		if (fmt_ == ToolCallFormat::GlmXml)
			return !glm_xml_inside_value(block_, ce);
		if (fmt_ == ToolCallFormat::MiniMax)
			return !minimax_inside_parameter(block_, ce);
		if (fmt_ == ToolCallFormat::Gemma)
			return !gemma_inside_escape(block_, ce);
		return true;
	};

	if (fmt_ == ToolCallFormat::Llama3Json) {
		if (state_ == State::Text && leading_ws_only_) {
			const std::string_view tv = trim_view(pending_);
			if (tv.empty()) {
				if (final) {
					out_content.append(pending_);
					pending_.clear();
				}
				return;
			}
			static constexpr std::string_view kPyTag = "<|python_tag|>";
			if (tv[0] == '{' || (tv.size() >= kPyTag.size() && tv.substr(0, kPyTag.size()) == kPyTag)) {
				state_ = State::Llama3Buffer;
			} else if (tv.size() < kPyTag.size() && kPyTag.substr(0, tv.size()) == tv) {
				if (!final)
					return; /* still a strict prefix of the tag: decide on more text */
				leading_ws_only_ = false;
			} else {
				leading_ws_only_ = false;
			}
		}
		if (state_ == State::Llama3Buffer) {
			if (!final)
				return;
			/*
			 * Under a grammar a call is exactly {"name": "<declared tool>", "parameters": {...}} with
			 * nothing after the parameters object; any other JSON is the answer.
			 */
			auto grammar_call_shape = [&](std::string_view s) {
				if (!well_formed_)
					return true;
				if (!tools_)
					return false;
				s = trim_view(s);
				for (const ToolFunction &fn : *tools_) {
					const std::string prefix = "{\"name\": \"" + fn.name + "\", \"parameters\": ";
					if (s.size() < prefix.size() + 3u || s.substr(0, prefix.size()) != prefix || s.back() != '}')
						continue;
					/* The call closes right after the parameters object: no further keys, no repeated "name". */
					const std::string_view args = s.substr(prefix.size(), s.size() - prefix.size() - 1u);
					JsonValue v;
					return args.front() == '{' && args.back() == '}' && parse_ordered(args, v);
				}
				return false;
			};
			std::vector<ParsedToolCall> calls;
			if (grammar_call_shape(pending_) && parse_llama3(pending_, calls)) {
				saw_call_ = true;
				out_calls.insert(out_calls.end(), calls.begin(), calls.end());
			} else {
				out_content.append(pending_);
			}
			pending_.clear();
			state_ = State::Text;
			return;
		}
		out_content.append(pending_);
		pending_.clear();
		return;
	}

	std::string_view kToolOpen  = "<tool_call>";
	std::string_view kToolClose = "</tool_call>";
	if (fmt_ == ToolCallFormat::Gemma) {
		kToolOpen  = "<start_function_call>";
		kToolClose = "<end_function_call>";
	} else if (fmt_ == ToolCallFormat::MiniMax) {
		kToolOpen  = "<minimax:tool_call>";
		kToolClose = "</minimax:tool_call>";
	} else if (fmt_ != ToolCallFormat::Hermes && fmt_ != ToolCallFormat::QwenXml &&
		   fmt_ != ToolCallFormat::GlmXml) {
		out_content.append(pending_);
		pending_.clear();
		return;
	}
	static constexpr std::string_view kFnOpen = "<function=", kFnClose = "</function>";
	/*
	 * Under a grammar the answer is either tool calls, which start with <tool_call>, or one JSON
	 * value: once it starts with anything else, all of it is answer text, tag-like strings included.
	 */
	if (well_formed_ && leading_ws_only_ && state_ == State::Text) {
		const size_t first = pending_.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) {
			if (!final)
				return;
		} else {
			const std::string_view rest = std::string_view(pending_).substr(first);
			if (!final && rest.size() < kToolOpen.size() && kToolOpen.substr(0, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_     = rest.substr(0, kToolOpen.size()) != kToolOpen;
		}
	}
	if (answer_text_) {
		emit_text(pending_);
		pending_.clear();
		return;
	}
	for (;;) {
		if (state_ == State::Text) {
			size_t at = pending_.find(kToolOpen);
			std::string_view open = kToolOpen, close = kToolClose;
			/* Bare <function=...> blocks only occur without a grammar (forced calls are always wrapped). */
			if (fmt_ == ToolCallFormat::QwenXml && !well_formed_) {
				const size_t af = pending_.find(kFnOpen);
				if (af != std::string::npos && (at == std::string::npos || af < at)) {
					at    = af;
					open  = kFnOpen;
					close = kFnClose;
				}
				/* Drop a stray closing wrapper left after a bare <function=...> block. */
				const size_t sc = pending_.find(kToolClose);
				if (saw_call_ && sc != std::string::npos && (at == std::string::npos || sc < at)) {
					emit_text(std::string_view(pending_).substr(0, sc));
					pending_.erase(0, sc + kToolClose.size());
					continue;
				}
			}
			if (at == std::string::npos) {
				size_t hold = final ? 0u : partial_tag_suffix(pending_, kToolOpen);
				if (!final && fmt_ == ToolCallFormat::QwenXml && !well_formed_) {
					hold = std::max(hold, partial_tag_suffix(pending_, kFnOpen));
					if (saw_call_)
						hold = std::max(hold, partial_tag_suffix(pending_, kToolClose));
				}
				emit_text(std::string_view(pending_).substr(0, pending_.size() - hold));
				pending_.erase(0, pending_.size() - hold);
				return;
			}
			emit_text(std::string_view(pending_).substr(0, at));
			block_open_.assign(open);
			block_close_.assign(close);
			block_.clear();
			skipped_close_ = std::string::npos;
			pending_.erase(0, at + open.size());
			state_ = State::InBlock;
			continue;
		}
		/* InBlock */
		const size_t scan_from = block_.size() >= block_close_.size() ? block_.size() - block_close_.size() + 1u : 0u;
		block_.append(pending_);
		pending_.clear();
		size_t ce = block_.find(block_close_, scan_from);
		while (ce != std::string::npos && !real_close(ce)) {
			if (skipped_close_ == std::string::npos)
				skipped_close_ = ce;
			ce = block_.find(block_close_, ce + 1u);
		}
		if (ce == std::string::npos && !final)
			return;
		size_t cut    = ce == std::string::npos ? block_.size() : ce;
		size_t resume = ce == std::string::npos ? block_.size() : ce + block_close_.size();
		bool closed   = ce != std::string::npos;
		std::vector<ParsedToolCall> calls;
		bool clean = true;
		bool ok    = parse_block(block_open_, block_.substr(0, cut), calls, &clean);
		if ((!ok || !clean) && skipped_close_ != std::string::npos && !well_formed_) {
			/*
			 * A closing tag was read as part of a value, but the block does not parse cleanly
			 * that way (malformed output without a grammar): end the block at that tag instead.
			 */
			calls.clear();
			cut    = skipped_close_;
			resume = skipped_close_ + block_close_.size();
			closed = true;
			ok     = parse_block(block_open_, block_.substr(0, cut), calls, nullptr);
		}
		pending_ = block_.substr(resume);
		const std::string body = block_.substr(0, cut);
		block_.clear();
		skipped_close_ = std::string::npos;
		state_         = State::Text;
		if (ok)
			call_done(calls);
		else
			emit_text(block_open_ + body + (closed ? block_close_ : std::string()));
	}
}

void ToolCallStreamParser::emit_content(std::string_view t, std::string &out_content)
{
	if (t.empty())
		return;
	if (holding_ws_) {
		/* Hold whitespace before the first text and after each tool call; flush it only before real text. */
		hold_ws_.append(t);
		if (trim_view(hold_ws_).empty())
			return;
		out_content.append(hold_ws_);
		hold_ws_.clear();
		holding_ws_ = false;
		return;
	}
	out_content.append(t);
}

void ToolCallStreamParser::record_calls(const std::vector<ParsedToolCall> &calls, std::vector<ParsedToolCall> &out_calls)
{
	saw_call_   = true;
	holding_ws_ = true;
	hold_ws_.clear();
	out_calls.insert(out_calls.end(), calls.begin(), calls.end());
}

namespace {

constexpr std::string_view kInkOpen     = "<|message_model|>";
constexpr std::string_view kInkInvoke   = "<|content_invoke_tool_json|>";
constexpr std::string_view kInkEnd      = "<|end_message|>";
constexpr std::string_view kInkStopMark = "<|content_model_end_sampling|>";

} /* namespace */

bool ToolCallStreamParser::scan_inkling2_payload()
{
	for (; body_scanned_ < body_.size() && body_end_ == std::string::npos; body_scanned_++) {
		const char c = body_[body_scanned_];
		if (body_start_ == std::string::npos) {
			if (is_ws(c))
				continue;
			if (c != '{')
				return false;
			body_start_ = body_scanned_;
			body_depth_ = 1u;
			continue;
		}
		if (body_in_str_) {
			if (body_escape_)
				body_escape_ = false;
			else if (c == '\\')
				body_escape_ = true;
			else if (c == '"')
				body_in_str_ = false;
		} else if (c == '"') {
			body_in_str_ = true;
		} else if (c == '{') {
			body_depth_++;
		} else if (c == '}' && --body_depth_ == 0u) {
			body_end_ = body_scanned_ + 1u;
		}
	}
	return true;
}

bool ToolCallStreamParser::parse_inkling2(const std::string &name, std::string_view json,
					  std::vector<ParsedToolCall> &out_calls) const
{
	JsonValue v;
	if (!parse_ordered(json, v) || !v.is_object())
		return false;
	/* The header and the payload name the same function. */
	if (const JsonValue *n = v.find("name"); n && (!n->is_string() || n->as_string() != name))
		return false;
	ParsedToolCall c;
	c.name = name;
	/* "args" is the template's key; the other families' keys are read too, so a model that drifts keeps its arguments. */
	const JsonValue *args = v.find("args");
	if (!args)
		args = v.find("arguments");
	if (!args)
		args = v.find("parameters");
	if (!args || args->is_null())
		c.arguments = "{}";
	else if (args->is_object())
		c.arguments = dumps_compact(*args);
	else
		return false;
	out_calls.push_back(std::move(c));
	return true;
}

/*
 * Text -> Inkling2Header -> Inkling2Body -> Text. A <|message_model|> opener starts a header, which is a call's only
 * when it is a function name followed by <|content_invoke_tool_json|>; otherwise the opener is plain text and the rest
 * is read again (it may hold another opener). The payload ends where its JSON object closes; a call that does not
 * parse (or never closes) is plain text again, as written.
 */
void ToolCallStreamParser::drain_inkling2(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final)
{
	/* Under a grammar the reply is calls or one JSON answer: a reply that does not open with a call is all answer text. */
	if (well_formed_ && leading_ws_only_ && state_ == State::Text) {
		const size_t first = pending_.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) {
			if (!final)
				return;
		} else {
			const std::string_view rest = std::string_view(pending_).substr(first);
			if (!final && rest.size() < kInkOpen.size() && kInkOpen.substr(0, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_     = rest.substr(0, kInkOpen.size()) != kInkOpen;
		}
	}
	if (answer_text_) {
		emit_content(pending_, out_content);
		pending_.clear();
		return;
	}
	for (;;) {
		if (state_ == State::Text) {
			const size_t open = pending_.find(kInkOpen);
			const size_t stop = pending_.find(kInkStopMark);
			if (stop != std::string::npos && (open == std::string::npos || stop < open)) {
				/* The end of sampling marker is no content. */
				emit_content(std::string_view(pending_).substr(0, stop), out_content);
				pending_.erase(0, stop + kInkStopMark.size());
				continue;
			}
			if (open == std::string::npos) {
				const size_t hold = final ? 0u : std::max(partial_tag_suffix(pending_, kInkOpen),
									  partial_tag_suffix(pending_, kInkStopMark));
				emit_content(std::string_view(pending_).substr(0, pending_.size() - hold), out_content);
				pending_.erase(0, pending_.size() - hold);
				return;
			}
			emit_content(std::string_view(pending_).substr(0, open), out_content);
			pending_.erase(0, open + kInkOpen.size());
			header_.clear();
			state_ = State::Inkling2Header;
			continue;
		}
		if (state_ == State::Inkling2Header) {
			header_.append(pending_);
			pending_.clear();
			if (header_.empty() && !final)
				return;
			/* A call's header is a function name up to the first '<', then <|content_invoke_tool_json|>. */
			const size_t lt       = header_.find('<');
			const size_t name_end = lt == std::string::npos ? header_.size() : lt;
			bool call_header      = name_end > 0u && name_end <= 64u;
			for (size_t i = 0; call_header && i < name_end; i++)
				call_header = tool_name_char(header_[i]);
			if (call_header && lt == std::string::npos) {
				if (!final)
					return; /* the name is still being written */
				call_header = false;
			}
			if (call_header) {
				const std::string_view rest = std::string_view(header_).substr(lt);
				if (rest.substr(0, kInkInvoke.size()) == kInkInvoke) {
					name_ = header_.substr(0, name_end);
					body_ = header_.substr(lt + kInkInvoke.size());
					header_.clear();
					body_scanned_ = 0u;
					body_start_   = std::string::npos;
					body_end_     = std::string::npos;
					body_depth_   = 0u;
					body_in_str_  = false;
					body_escape_  = false;
					state_        = State::Inkling2Body;
					continue;
				}
				if (!final && rest.size() < kInkInvoke.size() && kInkInvoke.substr(0, rest.size()) == rest)
					return; /* the invoke marker is still arriving */
			}
			emit_content(kInkOpen, out_content);
			pending_ = std::move(header_);
			header_.clear();
			state_ = State::Text;
			continue;
		}
		/* Inkling2Body */
		body_.append(pending_);
		pending_.clear();
		const bool is_object = scan_inkling2_payload();
		if (!is_object || body_end_ == std::string::npos) {
			if (is_object && !final)
				return; /* the payload is still arriving */
			emit_content(std::string(kInkOpen) + name_ + std::string(kInkInvoke), out_content);
			pending_ = std::move(body_);
			body_.clear();
			state_ = State::Text;
			continue;
		}
		/* The object is complete; an end marker (after optional whitespace) closes the message. */
		size_t resume = body_end_;
		size_t marker = body_end_;
		while (marker < body_.size() && is_ws(body_[marker]))
			marker++;
		const std::string_view tail = std::string_view(body_).substr(marker);
		if (tail.substr(0, kInkEnd.size()) == kInkEnd)
			resume = marker + kInkEnd.size();
		else if (!final && kInkEnd.substr(0, tail.size()) == tail)
			return; /* nothing yet, or the start of the end marker */
		std::vector<ParsedToolCall> calls;
		const std::string_view json = std::string_view(body_).substr(body_start_, body_end_ - body_start_);
		const bool ok               = parse_inkling2(name_, json, calls);
		/* A call that does not parse is content again, exactly as it was written. */
		std::string written;
		if (!ok)
			written = std::string(kInkOpen) + name_ + std::string(kInkInvoke) + body_.substr(0, resume);
		pending_ = body_.substr(resume);
		body_.clear();
		state_ = State::Text;
		if (ok)
			record_calls(calls, out_calls);
		else
			emit_content(written, out_content);
	}
}

void ToolCallStreamParser::feed(std::string_view text, std::string &out_content, std::vector<ParsedToolCall> &out_calls)
{
	pending_.append(text);
	drain(out_content, out_calls, false);
}

void ToolCallStreamParser::finish(std::string &out_content, std::vector<ParsedToolCall> &out_calls)
{
	drain(out_content, out_calls, true);
	/* Whitespace-only text next to tool calls is dropped; without calls it is the content. */
	if (!saw_call_)
		out_content.append(hold_ws_);
	hold_ws_.clear();
}
} /* namespace cinder */
