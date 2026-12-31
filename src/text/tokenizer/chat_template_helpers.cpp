/*
 * Cinder: text/tokenizer/chat_template_helpers.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include <algorithm>

namespace cinder
{
using namespace cinder::tok_detail;

ToolCallFormat tool_call_format_for(ArchKind arch, bool llama3_chat_tokens)
{
	switch (arch) {
	case ArchKind::Qwen2:
	case ArchKind::Qwen3:
		return ToolCallFormat::Hermes;
	case ArchKind::Qwen35:
	case ArchKind::Qwen35Moe:
	case ArchKind::Qwen4Exp:
		return ToolCallFormat::QwenXml;
	case ArchKind::Llama:
	case ArchKind::Llama4:
		return llama3_chat_tokens ? ToolCallFormat::Llama3Json : ToolCallFormat::None;
	case ArchKind::Inkling2Loop:
		return ToolCallFormat::Inkling2;
	case ArchKind::Glm5Next:
		return ToolCallFormat::GlmXml;
	case ArchKind::DeepSeekMla: /* tool-call format depends on checkpoint template/vocab */
		return ToolCallFormat::None;
	case ArchKind::Mistral:
		return ToolCallFormat::Mistral;
	case ArchKind::Gemma:
	case ArchKind::Gemma3n:
		return ToolCallFormat::Gemma;
	case ArchKind::MiniMaxM2:
		return ToolCallFormat::MiniMax;
	case ArchKind::Bert:
	case ArchKind::ModernBert:
	case ArchKind::Gemma3:
	case ArchKind::Gemma4:
	case ArchKind::Cohere:
	case ArchKind::Phi3:
	case ArchKind::GptOss:
	case ArchKind::Whisper:
	case ArchKind::Parakeet:
	case ArchKind::Qwen3Tts:
	case ArchKind::Kokoro:
	case ArchKind::OrpheusTts:
	case ArchKind::NemotronH:
	case ArchKind::Lfm2:
	case ArchKind::GraniteHybrid:
	case ArchKind::Bamba:
		return ToolCallFormat::None;
	}
	return ToolCallFormat::None;
}

const char *tool_call_format_name(ToolCallFormat fmt)
{
	switch (fmt) {
	case ToolCallFormat::Hermes:
		return "hermes";
	case ToolCallFormat::QwenXml:
		return "qwen-xml";
	case ToolCallFormat::Llama3Json:
		return "llama3-json";
	case ToolCallFormat::Inkling2:
		return "inkling2-json";
	case ToolCallFormat::GlmXml:
		return "glm-xml";
	case ToolCallFormat::KimiK2:
		return "kimi-k2";
	case ToolCallFormat::Mistral:
		return "mistral";
	case ToolCallFormat::DeepSeek:
		return "deepseek";
	case ToolCallFormat::Gemma:
		return "gemma";
	case ToolCallFormat::MiniMax:
		return "minimax";
	case ToolCallFormat::None:
		break;
	}
	return "none";
}

const char *chat_template_source_name(ChatTemplateSource src)
{
	switch (src) {
	case ChatTemplateSource::Builtin:
		return "builtin";
	case ChatTemplateSource::Embedded:
		return "embedded";
	case ChatTemplateSource::File:
		return "file";
	}
	return "builtin";
}

namespace tok_detail
{

bool template_renders_json_scalar_args(const std::string &tmpl)
{
	std::string compact;
	compact.reserve(tmpl.size());
	for (char c : tmpl) {
		if (!std::isspace(static_cast<unsigned char>(c)))
			compact.push_back(c);
	}
	return compact.find("elseargs_value|tojson") != std::string::npos;
}

std::string trim_copy(std::string_view s)
{
	size_t a = 0, b = s.size();
	while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r'))
		a++;
	while (b > a &&
	       (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r'))
		b--;
	return std::string(s.substr(a, b - a));
}

std::string strip_char(std::string_view s, char c, bool left, bool right)
{
	size_t a = 0, b = s.size();
	while (left && a < b && s[a] == c)
		a++;
	while (right && b > a && s[b - 1] == c)
		b--;
	return std::string(s.substr(a, b - a));
}

std::string dumps(const JsonValue &v)
{
	return json_dumps_python(v);
}

namespace
{
bool tc_is_ws(char c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string_view trim_view(std::string_view s)
{
	size_t a = 0, b = s.size();
	while (a < b && tc_is_ws(s[a]))
		a++;
	while (b > a && tc_is_ws(s[b - 1]))
		b--;
	return s.substr(a, b - a);
}

bool parse_ordered(std::string_view text, JsonValue &out)
{
	JsonParseOptions po;
	po.preserve_key_order = true;
	return json_parse(text, out, nullptr, po) == 0;
}

/*
 * Qwen XML tool-call history parameter value: strings verbatim, containers as JSON, other scalars as
 * JSON (Qwen3.6+ `| tojson`) or Python str() (Qwen3.5 `| string`: True/False/None).
 */
std::string xml_param_value(const JsonValue &v, bool json_scalars)
{
	if (v.is_string())
		return v.as_string();
	if (!json_scalars) {
		if (v.is_bool())
			return v.as_bool() ? "True" : "False";
		if (v.is_null())
			return "None";
	}
	return dumps(v);
}

constexpr std::string_view kQwenXmlInstructions =
	"\n\nIf you choose to call a function ONLY reply in the following format with NO "
	"suffix:\n\n"
	"<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n<"
	"/parameter>\n"
	"<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can "
	"span\nmultiple lines\n"
	"</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
	"- Function calls MUST follow the specified format: an inner <function=...></function> "
	"block must be nested "
	"within <tool_call></tool_call> XML tags\n"
	"- Required parameters MUST be specified\n"
	"- You may provide optional reasoning for your function call in natural language BEFORE "
	"the function call, "
	"but NOT after\n"
	"- If there is no function call available, answer the question like normal with your "
	"current knowledge and do "
	"not tell the user about function calls\n</IMPORTANT>";

/* ------------------------------------------------------------------------ */
/* Chat-template pieces                                                     */
/* ------------------------------------------------------------------------ */

/*
 * Body of the tools system turn. system_text is messages[0] when that is a system message (nullptr
 * otherwise); default_system selects the Qwen2.5 template's built-in persona for that case.
 */
} /* namespace */

void append_tools_system_body(ToolCallFormat fmt, const JsonValue &tools,
                              const std::string *system_text, bool default_system,
                              std::vector<ChatSegment> &out)
{
	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false});
	};
	const JsonValue::Array empty;
	const JsonValue::Array &arr = tools.is_array() ? tools.as_array() : empty;

	if (fmt == ToolCallFormat::Hermes) {
		if (system_text) {
			usr(*system_text);
			lit("\n\n");
		} else if (default_system) {
			lit("You are Qwen, created by Alibaba Cloud. You are a helpful "
			    "assistant.\n\n");
		}
		lit("# Tools\n\nYou may call one or more functions to assist with the user "
		    "query.\n\n"
		    "You are provided with function signatures within <tools></tools> XML "
		    "tags:\n<tools>");
		for (const JsonValue &t : arr) {
			lit("\n");
			usr(dumps(t));
		}
		lit("\n</tools>\n\nFor each function call, return a json object with function name "
		    "and arguments "
		    "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": "
		    "<function-name>, "
		    "\"arguments\": <args-json-object>}\n</tool_call>");
		return;
	}
	/* ToolCallFormat::QwenXml */
	lit("# Tools\n\nYou have access to the following functions:\n\n<tools>");
	for (const JsonValue &t : arr) {
		lit("\n");
		usr(dumps(t));
	}
	lit("\n</tools>" + std::string(kQwenXmlInstructions));
	if (system_text) {
		const std::string_view sys = trim_view(*system_text);
		if (!sys.empty()) {
			lit("\n\n");
			usr(std::string(sys));
		}
	}
}

void append_llama3_tools_user_prefix(const JsonValue &tools, std::vector<ChatSegment> &out)
{
	out.push_back(ChatSegment{"Given the following functions, please respond with a JSON for a "
	                          "function call with its proper "
	                          "arguments that best answers the given prompt.\n\nRespond in the "
	                          "format {\"name\": function name, "
	                          "\"parameters\": dictionary of argument name and its value}.Do "
	                          "not use variables.\n\n",
	                          true});
	if (!tools.is_array())
		return;
	JsonDumpsOptions o;
	o.indent = 4;
	for (const JsonValue &t : tools.as_array()) {
		out.push_back(ChatSegment{json_dumps_python(t, o), false});
		out.push_back(ChatSegment{"\n\n", true});
	}
}

void append_assistant_tool_calls(ToolCallFormat fmt, const std::vector<ChatToolCall> &calls,
                                 bool content_nonempty, bool json_scalars,
                                 std::vector<ChatSegment> &out)
{
	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false});
	};
	for (size_t i = 0; i < calls.size(); i++) {
		const ChatToolCall &c = calls[i];
		JsonValue args;
		const bool args_obj = parse_ordered(c.arguments, args) && args.is_object();
		switch (fmt) {
		case ToolCallFormat::Hermes:
			if (i > 0u || content_nonempty)
				lit("\n");
			lit("<tool_call>\n{\"name\": \"");
			usr(c.name);
			lit("\", \"arguments\": ");
			usr(args_obj ? dumps(args) : c.arguments);
			lit("}\n</tool_call>");
			break;
		case ToolCallFormat::QwenXml:
			if (i == 0u)
				lit(content_nonempty ? "\n\n<tool_call>\n<function="
				                     : "<tool_call>\n<function=");
			else
				lit("\n<tool_call>\n<function=");
			usr(c.name);
			lit(">\n");
			if (args_obj) {
				for (const std::string *k : args.ordered_keys()) {
					const JsonValue &v = *args.find(*k);
					lit("<parameter=");
					usr(*k);
					lit(">\n");
					usr(xml_param_value(v, json_scalars));
					lit("\n</parameter>\n");
				}
			}
			lit("</function>\n</tool_call>");
			break;
		case ToolCallFormat::Llama3Json:
			if (i > 0u)
				lit("\n");
			lit("{\"name\": \"");
			usr(c.name);
			lit("\", \"parameters\": ");
			usr(args_obj ? dumps(args) : c.arguments);
			lit("}");
			break;
		case ToolCallFormat::Inkling2: /* rendered by render_inkling2() */
		case ToolCallFormat::None:
		default:
			break;
		}
	}
}

/* ------------------------------------------------------------------------ */

namespace
{
std::string dumps_compact(const JsonValue &v)
{
	JsonDumpsOptions o;
	o.compact = true;
	return json_dumps_python(v, o);
}

/* Copy of v with every object's keys in sorted order, as `json.dumps(sort_keys=True)` writes them. */
JsonValue sorted_keys_copy(const JsonValue &v)
{
	if (v.is_object()) {
		JsonValue o = JsonValue::make_object();
		for (const auto &kv :
		     v.as_object()) /* map order: byte order, which is code point order for UTF-8 */
			o[kv.first] = sorted_keys_copy(kv.second);
		return o;
	}
	if (v.is_array()) {
		JsonValue a = JsonValue::make_array();
		for (const JsonValue &e : v.as_array())
			a.push_back(sorted_keys_copy(e));
		return a;
	}
	return v;
}

/* tool_declare payload: [{"description","name","parameters","type"}, ...], keys sorted at every level, compact. */
std::string inkling2_tool_specs_json(const JsonValue &tools)
{
	auto text_or = [](const JsonValue *v, const char *fallback) {
		return v && v->is_string() && !v->as_string().empty() ? v->as_string()
		                                                      : std::string(fallback);
	};
	JsonValue specs = JsonValue::make_array();
	for (const JsonValue &t : tools.as_array()) {
		const JsonValue *fn = t.find("function");
		if (!fn || !fn->is_object())
			fn = &t;
		const JsonValue *name = fn->find("name");
		const JsonValue *params = fn->find("parameters");
		JsonValue spec = JsonValue::make_object();
		spec["description"] = text_or(fn->find("description"), "");
		spec["name"] = name ? *name : JsonValue("");
		spec["parameters"] =
			params && params->is_object() ? *params : JsonValue::make_object();
		spec["type"] = text_or(t.find("type"), "function");
		specs.push_back(std::move(spec));
	}
	return dumps_compact(sorted_keys_copy(specs));
}

/* A tool call as the template writes it: {"name":NAME,"args":{...}} with the top-level arguments sorted by key. */
std::string inkling2_call_json(const ChatToolCall &c)
{
	std::string out = "{\"name\":" + dumps_compact(JsonValue(c.name)) + ",\"args\":";
	JsonValue args;
	if (parse_ordered(c.arguments, args) && args.is_object()) {
		std::vector<const std::string *> keys = args.ordered_keys();
		std::sort(keys.begin(), keys.end(),
		          [](const std::string *a, const std::string *b) { return *a < *b; });
		out += '{';
		for (size_t i = 0; i < keys.size(); i++) {
			if (i > 0u)
				out += ',';
			out += dumps_compact(JsonValue(*keys[i])) + ':' +
			       dumps_compact(*args.find(*keys[i]));
		}
		out += '}';
	} else {
		out += c.arguments; /* not a JSON object: nothing to normalize, keep the client's text */
	}
	return out + '}';
}

/* Function name in a tool message's header: its own name, else that of every assistant tool call carrying its id. */
std::string inkling2_tool_header_name(const std::vector<ChatMessage> &messages,
                                      const ChatMessage &m)
{
	if (!m.name.empty())
		return m.name;
	std::string names;
	if (m.tool_call_id.empty())
		return names;
	for (const ChatMessage &other :
	     messages) { /* the template scans every message, not only the earlier ones */
		if (other.role != "assistant")
			continue;
		for (const ChatToolCall &c : other.tool_calls) {
			if (c.id == m.tool_call_id)
				names += c.name;
		}
	}
	return names;
}

} /* namespace */

/*
 * Inkling 2 chat template: every message is <role marker>[name]<content marker>text<|end_message|>, assistant turns are
 * followed by <|content_model_end_sampling|>, tool declarations come first as one system message, and the thinking-effort
 * system message follows the leading system messages. No BOS and no generation prompt: the model starts its own turn.
 * decl is the OpenAI `tools` array to declare (nullptr: none).
 */
void render_inkling2(const std::vector<ChatMessage> &messages, bool enable_thinking,
                     const JsonValue *decl, std::vector<ChatSegment> &out,
                     size_t *out_system_prefix_segments)
{
	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true, -1}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false, -1});
	};
	auto message = [&](const char *role_marker, const std::string &name,
	                   const char *content_marker, const std::string &text) {
		lit(role_marker);
		usr(name);
		lit(content_marker);
		usr(text);
		lit("<|end_message|>");
	};

	if (decl) {
		lit("<|message_system|>tool_declare<|content_xml|>");
		usr(inkling2_tool_specs_json(*decl));
		lit("<|end_message|>");
	}
	size_t lead = 0;
	while (lead < messages.size() && messages[lead].role == "system")
		lead++;
	for (size_t i = 0; i < lead; i++)
		message("<|message_system|>", "", "<|content_text|>", messages[i].content);
	if ((lead > 0u || decl) && out_system_prefix_segments)
		*out_system_prefix_segments = out.size();
	message("<|message_system|>", "", "<|content_text|>",
	        enable_thinking ? "Thinking effort level: 0.9" : "Thinking effort level: 0");

	for (size_t i = lead; i < messages.size(); i++) {
		const ChatMessage &m = messages[i];
		if (m.role == "assistant") {
			const bool has_reasoning = !m.reasoning_content.empty();
			if (has_reasoning)
				message("<|message_model|>", m.name, "<|content_thinking|>",
				        m.reasoning_content);
			/* The text message is left out when an empty answer only accompanies reasoning or tool calls. */
			if (!m.content.empty() || !(has_reasoning || !m.tool_calls.empty()))
				message("<|message_model|>", m.name, "<|content_text|>", m.content);
			for (const ChatToolCall &c : m.tool_calls) {
				lit("<|message_model|>");
				usr(c.name);
				lit("<|content_invoke_tool_json|>");
				usr(inkling2_call_json(c));
				lit("<|end_message|>");
			}
			lit("<|content_model_end_sampling|>");
		} else if (m.role == "tool") {
			message("<|message_tool|>", inkling2_tool_header_name(messages, m),
			        "<|content_text|>", m.content);
		} else if (m.role == "system") {
			message("<|message_system|>", "", "<|content_text|>", m.content);
		} else {
			message("<|message_user|>", "", "<|content_text|>", m.content);
		}
	}
}

} /* namespace tok_detail */

} /* namespace cinder */
