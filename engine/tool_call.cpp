/*
 * Cinder Track C: engine/tool_call.cpp
 *
 * OpenAI tool-calling validation, chat-template pieces, output parsing and
 * forced-call grammars for the Hermes JSON, Qwen XML and Llama 3.x JSON formats.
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

bool valid_tool_name(const std::string &n)
{
	if (n.empty() || n.size() > 64u)
		return false;
	for (char c : n) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
				c == '_' || c == '-';
		if (!ok)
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
 * JSON types a Qwen XML parameter schema admits: its own type / enum / const and
 * those of its anyOf / oneOf members, with local $ref resolved against root.
 */
std::vector<std::string> xml_schema_types(const JsonValue &root, const JsonValue *schema)
{
	std::vector<std::string> types;
	auto collect = [&](const JsonValue &s0) {
		const JsonValue *s = json_schema_resolve(root, s0);
		if (!s || !s->is_object())
			return;
		if (const JsonValue *t = s->find("type")) {
			if (t->is_string())
				types.push_back(t->as_string());
			else if (t->is_array())
				for (const JsonValue &x : t->as_array())
					if (x.is_string())
						types.push_back(x.as_string());
		}
		const JsonValue *lit = s->find("const");
		if (const JsonValue *en = s->find("enum"); en && en->is_array() && !en->as_array().empty())
			lit = &en->as_array()[0];
		if (lit)
			types.push_back(lit->is_string() ? "string" : lit->is_bool() ? "boolean" : lit->is_int() ? "integer"
					: lit->is_number() ? "number" : lit->is_null() ? "null" : "object");
		if (s->find("nullable") && s->find("nullable")->as_bool(false))
			types.push_back("null");
	};
	if (schema) {
		collect(*schema);
		if (const JsonValue *s = json_schema_resolve(root, *schema); s && s->is_object()) {
			for (const char *k : {"anyOf", "oneOf"}) {
				if (const JsonValue *alts = s->find(k); alts && alts->is_array())
					for (const JsonValue &a : alts->as_array())
						collect(a);
			}
		}
	}
	return types;
}

/* Convert one Qwen XML parameter value using its JSON schema type(s); root resolves local $ref. */
JsonValue convert_xml_param(const std::string &raw, const JsonValue *schema, const JsonValue &root)
{
	const std::vector<std::string> types = xml_schema_types(root, schema);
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

bool ToolCallStreamParser::parse_qwen_xml(const std::string &body, std::vector<ParsedToolCall> &out_calls) const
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
	const JsonValue *proot = fn ? json_schema_resolve(fn->parameters, fn->parameters) : nullptr;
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
		size_t vend = body.find(kClose, kend + 1u);
		size_t next = vend == std::string::npos ? std::string::npos : vend + kClose.size();
		if (vend == std::string::npos) {
			vend = body.find(kOpen, kend + 1u);
			if (vend == std::string::npos)
				vend = body.size();
			next = vend;
		}
		std::string val = body.substr(kend + 1u, vend - kend - 1u);
		if (!val.empty() && val.front() == '\n')
			val.erase(0, 1);
		if (!val.empty() && val.back() == '\n')
			val.pop_back();
		const JsonValue *ps = (props && props->is_object()) ? props->find(key) : nullptr;
		if (key.empty())
			return false;
		args[key] = convert_xml_param(val, ps, fn ? fn->parameters : args);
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
				       std::vector<ParsedToolCall> &out_calls) const
{
	if (fmt_ == ToolCallFormat::Hermes)
		return parse_hermes(body, out_calls);
	if (fmt_ == ToolCallFormat::QwenXml) {
		if (open == "<function=")
			return parse_qwen_xml(body, out_calls);
		const size_t f = body.find("<function=");
		if (f == std::string::npos)
			return false;
		std::string inner = body.substr(f + 10u);
		const size_t fe = inner.rfind("</function>");
		if (fe != std::string::npos)
			inner.resize(fe);
		return parse_qwen_xml(inner, out_calls);
	}
	return false;
}

void ToolCallStreamParser::drain(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final)
{
	auto emit_text = [&](std::string_view t) {
		if (t.empty())
			return;
		if (saw_call_ || !emitted_text_) {
			/* Hold whitespace before, between and after tool calls; flush it only before real text. */
			hold_ws_.append(t);
			if (trim_view(hold_ws_).empty())
				return;
			out_content.append(hold_ws_);
			hold_ws_.clear();
			emitted_text_ = true;
			return;
		}
		out_content.append(t);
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
			std::vector<ParsedToolCall> calls;
			if (parse_llama3(pending_, calls)) {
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
	for (;;) {
		if (state_ == State::Text) {
			size_t at = pending_.find(kToolOpen);
			std::string_view open = kToolOpen, close = kToolClose;
			if (fmt_ == ToolCallFormat::QwenXml) {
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
				if (!final && fmt_ == ToolCallFormat::QwenXml) {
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
			pending_.erase(0, at + open.size());
			state_ = State::InBlock;
			continue;
		}
		/* InBlock */
		const size_t scan_from = block_.size() >= block_close_.size() ? block_.size() - block_close_.size() + 1u : 0u;
		block_.append(pending_);
		pending_.clear();
		const size_t ce = block_.find(block_close_, scan_from);
		if (ce == std::string::npos) {
			if (!final)
				return;
			std::vector<ParsedToolCall> calls;
			if (parse_block(block_open_, block_, calls)) {
				saw_call_ = true;
				hold_ws_.clear();
				out_calls.insert(out_calls.end(), calls.begin(), calls.end());
			} else {
				emit_text(block_open_ + block_);
			}
			block_.clear();
			state_ = State::Text;
			return;
		}
		pending_ = block_.substr(ce + block_close_.size());
		const std::string body = block_.substr(0, ce);
		block_.clear();
		state_ = State::Text;
		std::vector<ParsedToolCall> calls;
		if (parse_block(block_open_, body, calls)) {
			saw_call_ = true;
			hold_ws_.clear();
			out_calls.insert(out_calls.end(), calls.begin(), calls.end());
		} else {
			emit_text(block_open_ + body + block_close_);
		}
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

bool has_string_assertions(const JsonValue &s)
{
	return s.find("pattern") || s.find("minLength") || s.find("maxLength");
}

/* Raw (unescaped) string value with min..max code points, then the parameter terminator. */
int xml_bounded_string(GrammarBuilder &b, const JsonValue &s, GrammarBuilder::Seq &out, std::string *err)
{
	int64_t min_len = 0, max_len = -1;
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

int xml_value_seq(GrammarBuilder &b, JsonSchemaCompiler &c, const JsonValue &root, const JsonValue &schema,
		  GrammarBuilder::Seq &out, std::string *err)
{
	const JsonValue *s = json_schema_resolve(root, schema);
	if (!s) {
		set_err(err, "unresolvable $ref in tool parameters");
		return -EINVAL;
	}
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
	if (const JsonValue *en = s->find("enum"); en && en->is_array() && !en->as_array().empty()) {
		bool all_str = true;
		for (const JsonValue &v : en->as_array())
			all_str = all_str && v.is_string();
		if (all_str) {
			std::vector<std::string> lits;
			for (const JsonValue &v : en->as_array())
				lits.push_back(v.as_string() + std::string(kXmlParamTerm));
			out.push_back(GrammarBuilder::ref(b.literal_set_rule(std::move(lits))));
			return 0;
		}
		return json_then_term(*s);
	}
	if (const JsonValue *cv = s->find("const"); cv && cv->is_string()) {
		b.append_literal(out, cv->as_string());
		b.append_literal(out, kXmlParamTerm);
		return 0;
	}
	const std::vector<std::string> types = xml_schema_types(root, s);
	auto has = [&](const char *t) { return std::find(types.begin(), types.end(), t) != types.end(); };
	if (types.empty())
		return free_text(); /* no type information: the parser keeps the raw text */
	if (has("string")) {
		/* Strings are rendered raw, so the value is free text (the parser keeps it as a string). */
		const JsonValue *t = s->find("type");
		if (t && t->is_string() && t->as_string() == "string" && !s->find("anyOf") && !s->find("oneOf")) {
			if (s->find("pattern")) {
				set_err(err, "unsupported JSON schema keyword 'pattern'");
				return -ENOTSUP;
			}
			if (s->find("minLength") || s->find("maxLength"))
				return xml_bounded_string(b, *s, out, err);
			return free_text();
		}
		bool asserted = has_string_assertions(*s);
		for (const char *k : {"anyOf", "oneOf"}) {
			if (const JsonValue *alts = s->find(k); alts && alts->is_array()) {
				for (const JsonValue &a : alts->as_array()) {
					const JsonValue *ra = json_schema_resolve(root, a);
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
	const JsonValue *root = json_schema_resolve(fn.parameters, fn.parameters);
	if (!root) {
		set_err(err, "unresolvable $ref in tool parameters");
		return -EINVAL;
	}
	const JsonValue *props = root->is_object() ? root->find("properties") : nullptr;
	if (!props || !props->is_object() || props->as_object().empty()) {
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
	std::vector<std::string> required;
	if (const JsonValue *req = root->find("required"); req && req->is_array())
		for (const JsonValue &r : req->as_array())
			if (r.is_string())
				required.push_back(r.as_string());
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
		int rc = xml_value_seq(b, c, fn.parameters, *props->find(k), s, err);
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
	if (spec.parallel && spec.fmt != ToolCallFormat::Llama3Json)
		calls = b.repeat_rule({GrammarBuilder::ref(call)}, b.literal("\n"), 1u, kGrammarRepInf);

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
