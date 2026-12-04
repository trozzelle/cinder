/*
 * Cinder Track C: engine/tool_call.cpp
 *
 * OpenAI tool-calling validation, chat-template pieces, output parsing and
 * forced-call grammars for the Hermes JSON, Qwen XML, Llama 3.x JSON and Inkling 2 JSON formats.
 */
#include "tool_call.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace cinder {

namespace {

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

bool tool_name_char(char c)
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

constexpr std::string_view kXmlParamTerm  = "\n</parameter>\n";
constexpr std::string_view kXmlParamClose = "</parameter>";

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

} /* namespace */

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

/*
 * Resolve local $ref chains and merge allOf / $ref-with-siblings into one
 * schema object owned by c.
 */
int xml_resolve_schema(JsonSchemaCompiler &c, const JsonValue &schema, const JsonValue *&out,
		       std::string *err = nullptr)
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

} /* namespace */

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
	return false;
}

void ToolCallStreamParser::drain(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final)
{
	if (fmt_ == ToolCallFormat::Inkling2) {
		drain_inkling2(out_content, out_calls, final);
		return;
	}
	auto emit_text = [&](std::string_view t) { emit_content(t, out_content); };
	auto call_done = [&](std::vector<ParsedToolCall> &calls) { record_calls(calls, out_calls); };
	/* A closing tag inside a JSON string or an open XML parameter value is part of the value. */
	auto real_close = [&](size_t ce) {
		if (fmt_ == ToolCallFormat::Hermes)
			return !inside_json_string(block_, ce);
		if (fmt_ == ToolCallFormat::QwenXml)
			return !xml_inside_parameter(block_, ce);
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

	if (fmt_ != ToolCallFormat::Hermes && fmt_ != ToolCallFormat::QwenXml) {
		out_content.append(pending_);
		pending_.clear();
		return;
	}

	static constexpr std::string_view kToolOpen = "<tool_call>", kToolClose = "</tool_call>";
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

/* ------------------------------------------------------------------------ */
/* Forced-call grammars                                                     */
/* ------------------------------------------------------------------------ */

namespace {

int xml_consecutive_optional_check(size_t run, std::string *err)
{
	if (run > JsonSchemaCompiler::kMaxSchemaAlternatives) {
		set_err(err, "more than 256 consecutive optional parameters are not supported");
		return -ENOTSUP;
	}
	return 0;
}

bool xml_has_unsupported_key(const std::string &k, const JsonValue &v)
{
	if (k == "not" || k == "dependentSchemas" || k == "dependencies" ||
	    k == "unevaluatedItems" || k == "$dynamicRef" || k == "$recursiveRef")
		return true;
	if (k == "uniqueItems")
		return v.as_bool(false);
	if (k == "unevaluatedProperties")
		return v.is_object();
	return false;
}

bool has_string_assertions(const JsonValue &s)
{
	return s.find("pattern") || s.find("minLength") || s.find("maxLength");
}
int parse_xml_string_bounds(const JsonValue &s, int64_t &min_len, int64_t &max_len, std::string *err)
{
	min_len = 0;
	max_len = -1;
	if (const JsonValue *v = s.find("minLength")) {
		if (!v->is_number() || v->as_int(-1) < 0) {
			set_err(err, "'minLength' must be a non-negative integer");
			return -EINVAL;
		}
		min_len = v->as_int(0);
	}
	if (const JsonValue *v = s.find("maxLength")) {
		if (!v->is_number() || v->as_int(-1) < 0) {
			set_err(err, "'maxLength' must be a non-negative integer");
			return -EINVAL;
		}
		max_len = v->as_int(0);
	}
	if (max_len >= 0 && max_len < min_len) {
		set_err(err, "'maxLength' is smaller than 'minLength'");
		return -EINVAL;
	}
	if (min_len > 4096 || max_len > 4096) {
		set_err(err, "string length bounds above 4096 are not supported");
		return -ENOTSUP;
	}
	return 0;
}

/* Raw (unescaped) string value with min..max code points, then the parameter terminator. */
int xml_bounded_string(GrammarBuilder &b, const JsonValue &s, GrammarBuilder::Seq &out, std::string *err)
{
	int64_t min_len = 0, max_len = -1;
	int rc = parse_xml_string_bounds(s, min_len, max_len, err);
	if (rc != 0)
		return rc;
	/* '<' is excluded so a bounded value can never contain the closing tag. */
	ByteSet ascii;
	ascii.set('\t');
	ascii.set('\n');
	ascii.set('\r');
	ascii.set_range(0x20, 0x7E);
	ascii.w['<' >> 6] &= ~(uint64_t{1} << ('<' & 63));
	ByteSet cont, l2, l3, l4;
	cont.set_range(0x80, 0xBF);
	l2.set_range(0xC2, 0xDF);
	l3.set_range(0xE0, 0xEF);
	l4.set_range(0xF0, 0xF4);
	const uint32_t unit = b.alt_rule({{b.chars(ascii)},
					  {b.chars(l2), b.chars(cont)},
					  {b.chars(l3), b.chars(cont), b.chars(cont)},
					  {b.chars(l4), b.chars(cont), b.chars(cont), b.chars(cont)}});
	const uint32_t umax = max_len < 0 ? kGrammarRepInf : static_cast<uint32_t>(max_len);
	out.push_back(GrammarBuilder::ref(
		b.repeat_rule({GrammarBuilder::ref(unit)}, {}, static_cast<uint32_t>(min_len), umax)));
	b.append_literal(out, kXmlParamTerm);
	return 0;
}

int xml_value_seq(GrammarBuilder &b, JsonSchemaCompiler &c, const JsonValue &schema,
		  GrammarBuilder::Seq &out, std::string *err)
{
	const JsonValue *s = nullptr;
	if (int rc = xml_resolve_schema(c, schema, s, err); rc != 0)
		return rc;
	/* Free text ends at the first closing tag, exactly where the parser ends it. */
	auto free_text = [&]() {
		out.push_back(b.until(kXmlParamClose));
		b.append_literal(out, "\n");
		return 0;
	};
	auto json_then_term = [&](const JsonValue &sub) {
		uint32_t r = 0u;
		int rc = c.compile(sub, r);
		if (rc != 0) {
			set_err(err, c.error());
			return rc;
		}
		out.push_back(GrammarBuilder::ref(r));
		b.append_literal(out, kXmlParamTerm);
		return 0;
	};
	if (!s->is_object()) {
		if (s->is_bool() && !s->as_bool()) {
			set_err(err, "schema 'false' can never be satisfied");
			return -EINVAL;
		}
		return free_text();
	}
	for (const std::string *k : s->ordered_keys()) {
		if (xml_has_unsupported_key(*k, *s->find(*k))) {
			set_err(err, "unsupported JSON schema keyword '" + *k + "'");
			return -ENOTSUP;
		}
	}
	/* enum / const: raw literals (strings as-is, other values as compact JSON), exactly as the parser reads them. */
	if (s->find("enum") || s->find("const")) {
		if (s->find("if") && (s->find("then") || s->find("else"))) {
			set_err(err, "conditional 'if'/'then'/'else' on parameter is not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		std::vector<const JsonValue *> vals;
		if (const JsonValue *cv = s->find("const"))
			vals.push_back(cv);
		if (const JsonValue *en = s->find("enum")) {
			if (!en->is_array() || en->as_array().empty()) {
				set_err(err, "'enum' must be a non-empty array");
				return -EINVAL;
			}
			if (s->find("const")) {
				std::vector<const JsonValue *> inter;
				for (const JsonValue *v : vals)
					for (const JsonValue &ev : en->as_array())
						if (dumps_compact(*v) == dumps_compact(ev)) {
							inter.push_back(v);
							break;
						}
				vals = std::move(inter);
			} else {
				for (const JsonValue &v : en->as_array())
					vals.push_back(&v);
			}
		}
		std::vector<std::string> lits;
		for (const JsonValue *v : vals)
			lits.push_back(xml_literal(*v) + std::string(kXmlParamTerm));
		if (s->find("nullable") && s->find("nullable")->as_bool(false))
			lits.push_back("null" + std::string(kXmlParamTerm));
		if (lits.empty()) {
			set_err(err, "no 'enum'/'const' value matches the declared constraints");
			return -EINVAL;
		}
		out.push_back(GrammarBuilder::ref(b.literal_set_rule(std::move(lits))));
		return 0;
	}
	const std::vector<std::string> types = xml_schema_types(c, s);
	auto has = [&](const char *t) { return std::find(types.begin(), types.end(), t) != types.end(); };
	if (types.empty()) {
		if (has_string_assertions(*s) || (s->find("if") && (s->find("then") || s->find("else")))) {
			set_err(err, "untyped parameter assertions are not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		return free_text(); /* no type information: the parser keeps the raw text */
	}
	if (has("string")) {
		if (s->find("if") && (s->find("then") || s->find("else"))) {
			set_err(err, "conditional 'if'/'then'/'else' on string parameter is not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		/* Strings are rendered raw, so the value is free text (the parser keeps it as a string). */
		const JsonValue *t = s->find("type");
		if (t && t->is_string() && t->as_string() == "string" && !s->find("anyOf") && !s->find("oneOf")) {
			if (const JsonValue *pat = s->find("pattern")) {
				if (!pat->is_string()) {
					set_err(err, "'pattern' must be a string");
					return -EINVAL;
				}
				int64_t min_len = 0, max_len = -1;
				int rc = parse_xml_string_bounds(*s, min_len, max_len, err);
				if (rc != 0)
					return rc;
				RegexCompileOptions ropts;
				ropts.json_string      = false;
				ropts.anchored         = false;
				ropts.min_length       = min_len;
				ropts.max_length       = max_len;
				ropts.forbid_substring = std::string(kXmlParamClose);
				uint32_t rule = 0u;
				rc = compile_regex_rule(b, pat->as_string(), ropts, rule, err);
				if (rc != 0)
					return rc;
				out.push_back(GrammarBuilder::ref(rule));
				b.append_literal(out, kXmlParamTerm);
				return 0;
			}
			if (s->find("minLength") || s->find("maxLength"))
				return xml_bounded_string(b, *s, out, err);
			return free_text();
		}
		bool asserted = has_string_assertions(*s);
		for (const char *k : {"anyOf", "oneOf"}) {
			if (const JsonValue *alts = s->find(k); alts && alts->is_array()) {
				for (const JsonValue &a : alts->as_array()) {
					const JsonValue *ra = c.resolve(a);
					if (!ra) {
						set_err(err, c.error().empty() ? "unresolvable $ref in tool parameters" : c.error());
						return -EINVAL;
					}
					if (ra->is_object() && (ra->find("allOf") || ra->find("$ref"))) {
						bool bu = false;
						int rc = c.merge_all_of(*ra, ra, &bu);
						if (rc != 0 && !bu) {
							set_err(err, c.error());
							return rc;
						}
						if (bu)
							continue;
					}
					asserted = asserted || (ra && ra->is_object() && has_string_assertions(*ra));
				}
			}
		}
		if (asserted) {
			set_err(err, "string assertions inside a union are not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		return free_text();
	}
	if (types.size() == 1u && types[0] == "boolean") {
		std::vector<std::string> lits;
		for (const char *lit : {"true", "false", "True", "False"})
			lits.push_back(std::string(lit) + std::string(kXmlParamTerm));
		out.push_back(GrammarBuilder::ref(b.literal_set_rule(std::move(lits))));
		return 0;
	}
	return json_then_term(*s);
}

int xml_params_rule(GrammarBuilder &b, const ToolFunction &fn, int64_t &out_rule, std::string *err)
{
	JsonSchemaCompiler c(b, fn.parameters);
	const JsonValue *root = nullptr;
	if (int rc = xml_resolve_schema(c, fn.parameters, root, err); rc != 0)
		return rc;
	if (root->is_bool()) {
		if (!root->as_bool()) {
			set_err(err, "schema 'false' can never be satisfied");
			return -EINVAL;
		}
	} else if (!root->is_object()) {
		set_err(err, "tool parameters must be a JSON schema object");
		return -EINVAL;
	} else {
		if (const JsonValue *t = root->find("type")) {
			bool has_obj = false;
			if (t->is_string()) {
				has_obj = (t->as_string() == "object");
			} else if (t->is_array()) {
				for (const JsonValue &tv : t->as_array()) {
					if (!tv.is_string()) {
						set_err(err, "'type' array entries must be strings");
						return -EINVAL;
					}
					if (tv.as_string() == "object")
						has_obj = true;
				}
			} else {
				set_err(err, "'type' must be a string or array");
				return -EINVAL;
			}
			if (!has_obj) {
				set_err(err, "tool parameters schema must admit 'object'");
				return -EINVAL;
			}
		}
		for (const std::string *k : root->ordered_keys()) {
			const JsonValue &v = *root->find(*k);
			if (xml_has_unsupported_key(*k, v)) {
				set_err(err, "unsupported JSON schema keyword '" + *k + "'");
				return -ENOTSUP;
			}
			if (*k == "dependentRequired" || *k == "minProperties" || *k == "maxProperties" ||
			    *k == "patternProperties" || *k == "propertyNames" || *k == "anyOf" || *k == "oneOf" ||
			    (*k == "if" && (root->find("then") || root->find("else")))) {
				set_err(err, "root keyword '" + *k + "' is not supported for this model's tool-call format");
				return -ENOTSUP;
			}
		}
	}

	std::vector<std::string> required;
	if (root->is_object()) {
		if (const JsonValue *req = root->find("required")) {
			if (!req->is_array()) {
				set_err(err, "'required' must be an array");
				return -EINVAL;
			}
			for (const JsonValue &r : req->as_array()) {
				if (!r.is_string()) {
					set_err(err, "'required' entries must be strings");
					return -EINVAL;
				}
				if (std::find(required.begin(), required.end(), r.as_string()) == required.end())
					required.push_back(r.as_string());
			}
		}
	}
	const JsonValue *props = root->is_object() ? root->find("properties") : nullptr;
	if (props && !props->is_object()) {
		set_err(err, "'properties' must be an object");
		return -EINVAL;
	}
	if (!props || props->as_object().empty()) {
		if (!required.empty()) {
			set_err(err, "required property '" + required[0] + "' is not declared in 'properties'");
			return -ENOTSUP;
		}
		if (root->is_object()) {
			if (const JsonValue *ap = root->find("additionalProperties")) {
				if (ap->is_bool() && !ap->as_bool()) {
					out_rule = -1;
					return 0;
				}
				if (ap->is_object()) {
					set_err(err, "root 'additionalProperties' schema without 'properties' is not supported for this model's tool-call format");
					return -ENOTSUP;
				}
			}
		}
		ByteSet name;
		name.set_range('a', 'z');
		name.set_range('A', 'Z');
		name.set_range('0', '9');
		name.set('_');
		name.set('-');
		name.set('.');
		GrammarBuilder::Seq item = b.literal("<parameter=");
		item.push_back(b.rep(name, 1u, 64u));
		b.append_literal(item, ">\n");
		item.push_back(b.until(kXmlParamClose));
		b.append_literal(item, "\n");
		out_rule = b.repeat_rule(item, {}, 0u, kGrammarRepInf);
		return 0;
	}
	for (const std::string &r : required) {
		if (!props->find(r)) {
			set_err(err, "required property '" + r + "' is not declared in 'properties'");
			return -ENOTSUP;
		}
	}
	const auto keys = props->ordered_keys();
	size_t run = 0u;
	for (const std::string *k : keys) {
		run = std::find(required.begin(), required.end(), *k) != required.end() ? 0u : run + 1u;
		if (int rc = xml_consecutive_optional_check(run, err); rc != 0)
			return rc;
	}
	int64_t next = -1;
	for (size_t ii = keys.size(); ii-- > 0;) {
		const std::string &k = *keys[ii];
		GrammarBuilder::Seq s = b.literal("<parameter=" + k + ">\n");
		int rc = xml_value_seq(b, c, *props->find(k), s, err);
		if (rc != 0)
			return rc;
		if (next >= 0)
			s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(next)));
		const uint32_t r = b.add_rule();
		b.add_alt(r, std::move(s));
		if (std::find(required.begin(), required.end(), k) == required.end()) {
			GrammarBuilder::Seq skip;
			if (next >= 0)
				skip.push_back(GrammarBuilder::ref(static_cast<uint32_t>(next)));
			b.add_alt(r, std::move(skip));
		}
		next = r;
	}
	out_rule = next;
	return 0;
}

} /* namespace */

int build_tool_call_grammar(const ToolGrammarSpec &spec, Grammar &out, std::string *err)
{
	if (spec.fmt == ToolCallFormat::None) {
		set_err(err, "this model has no supported tool-calling format");
		return -ENOTSUP;
	}
	if (!spec.tools || spec.tools->empty()) {
		set_err(err, "no tools to call");
		return -EINVAL;
	}
	GrammarBuilder b;
	std::vector<GrammarBuilder::Seq> call_alts;
	for (const ToolFunction &fn : *spec.tools) {
		if (spec.choice.mode == ToolChoiceMode::Function && fn.name != spec.choice.name)
			continue;
		GrammarBuilder::Seq s;
		if (spec.fmt == ToolCallFormat::QwenXml) {
			int64_t params = -1;
			int rc = xml_params_rule(b, fn, params, err);
			if (rc != 0) {
				if (err)
					*err = "tool '" + fn.name + "': " + *err;
				return rc;
			}
			s = b.literal("<tool_call>\n<function=" + fn.name + ">\n");
			if (params >= 0)
				s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(params)));
			b.append_literal(s, "</function>\n</tool_call>");
		} else {
			uint32_t args = 0u;
			if (fn.has_parameters) {
				/* Arguments must be a JSON object whatever the schema's root allows. */
				JsonValue parts = JsonValue::make_array();
				parts.push_back(fn.parameters);
				JsonValue obj = JsonValue::make_object();
				obj["type"] = "object";
				parts.push_back(std::move(obj));
				JsonValue wrapped = JsonValue::make_object();
				wrapped["allOf"]  = std::move(parts);
				JsonSchemaCompiler c(b, fn.parameters);
				int rc = c.compile(wrapped, args);
				if (rc != 0) {
					set_err(err, "tool '" + fn.name + "': " + c.error());
					return rc;
				}
			} else {
				args = b.json_object_rule();
			}
			if (spec.fmt == ToolCallFormat::Hermes) {
				s = b.literal("<tool_call>\n{\"name\": \"" + fn.name + "\", \"arguments\": ");
				s.push_back(GrammarBuilder::ref(args));
				b.append_literal(s, "}\n</tool_call>");
			} else if (spec.fmt == ToolCallFormat::Inkling2) {
				s = b.literal("<|message_model|>" + fn.name + "<|content_invoke_tool_json|>{\"name\":\"" + fn.name +
					      "\",\"args\":");
				s.push_back(GrammarBuilder::ref(args));
				b.append_literal(s, "}<|end_message|>");
			} else {
				s = b.literal("{\"name\": \"" + fn.name + "\", \"parameters\": ");
				s.push_back(GrammarBuilder::ref(args));
				b.append_literal(s, "}");
			}
		}
		call_alts.push_back(std::move(s));
	}
	if (call_alts.empty()) {
		set_err(err, "tool_choice names unknown function '" + spec.choice.name + "'");
		return -EINVAL;
	}
	const uint32_t call = b.alt_rule(std::move(call_alts));
	uint32_t calls = call;
	if (spec.parallel && spec.fmt != ToolCallFormat::Llama3Json) {
		/* Inkling 2 writes its calls back to back; the other families separate them with a line break. */
		const GrammarBuilder::Seq sep = spec.fmt == ToolCallFormat::Inkling2 ? GrammarBuilder::Seq{} : b.literal("\n");
		calls = b.repeat_rule({GrammarBuilder::ref(call)}, sep, 1u, kGrammarRepInf);
	}

	uint32_t answer = calls;
	if (spec.allow_json_content) {
		uint32_t content = 0u;
		if (spec.content_schema) {
			JsonSchemaCompiler c(b, *spec.content_schema);
			int rc = c.compile(*spec.content_schema, content);
			if (rc != 0) {
				set_err(err, c.error());
				return rc;
			}
		} else {
			content = b.json_object_rule();
		}
		answer = b.alt_rule({{GrammarBuilder::ref(calls)}, {GrammarBuilder::ref(content)}});
	}
	return finish_grammar_root(b, answer, spec.root, out, err);
}

} /* namespace cinder */
