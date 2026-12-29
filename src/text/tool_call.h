/*
 * Cinder Track C: engine/tool_call.h
 *
 * OpenAI tool calling for cinder-serve: `tools` / `tool_choice` validation,
 * per-model-family tool-calling chat-template pieces, incremental parsing of
 * model output into structured tool calls, and grammars that force tool calls
 * (tool_choice "required" or a named function).
 *
 * Families (selected from the model architecture):
 *   - Hermes JSON (qwen2, qwen3): <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>
 *   - Qwen XML (qwen35, qwen35moe, qwen4exp):
 *       <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
 *   - Llama 3.x JSON: {"name": ..., "parameters": {...}}
 *   - Inkling 2 JSON (inkling2_loop), one message per call, calls back to back:
 *       <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
 */
#ifndef CINDER_ENGINE_TOOL_CALL_H
#define CINDER_ENGINE_TOOL_CALL_H

#include "text/grammar.h"
#include "base/json.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

struct ToolFunction {
	std::string name;
	std::string description;
	JsonValue   parameters;     /* JSON schema object ({} when absent) */
	bool        has_parameters = false;
};

enum class ToolChoiceMode : uint8_t {
	Auto     = 0,
	None     = 1,
	Required = 2,
	Function = 3,
};

enum class ToolFormatVariant : uint8_t {
	Default     = 0,
	MistralV11  = 1, /* [TOOL_CALLS]NAME[ARGS]{...} */
	DeepSeekV31 = 2, /* <｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{...}<｜tool▁call▁end｜> */
};

struct ResolvedToolFormat {
	ToolCallFormat    format  = ToolCallFormat::None;
	ToolFormatVariant variant = ToolFormatVariant::Default;
};

/*
 * Parse a --tool-call-parser CLI string (case-insensitive, '-' and '_' equivalent).
 * Accepts "auto" (sets *is_auto = true, out = ToolCallFormat::None) and all 11 format names
 * ("none", "hermes", "qwen_xml", "llama3", "llama3_json", "inkling2", "inkling2_json",
 * "glm_xml", "kimi_k2", "mistral", "deepseek", "gemma", "minimax").
 */
bool parse_tool_call_format_name(std::string_view name, ToolCallFormat &out, bool *is_auto = nullptr);

/*
 * Resolve tool-call format & wire dialect from:
 *   1. Explicit CLI parser_override (anything other than empty / "auto")
 *   2. Active chat_template markers (most specific first)
 *   3. Tokenizer special-token markers and ArchKind fallback
 */
ResolvedToolFormat resolve_tool_call_format(std::string_view parser_override,
					    std::string_view chat_template,
					    const Tokenizer &tokenizer,
					    ArchKind arch);

struct ToolChoice {
	ToolChoiceMode mode = ToolChoiceMode::Auto;
	std::string    name; /* Function mode */
};

/* Validate an OpenAI `tools` array (type "function", unique ^[A-Za-z0-9_-]{1,64}$ names, object parameters). */
int parse_tools(const JsonValue &tools, std::vector<ToolFunction> &out, std::string *err);

/* Validate `tool_choice` (nullptr = default: "auto" with tools, "none" without). */
int parse_tool_choice(const JsonValue *choice, const std::vector<ToolFunction> &tools,
		      ToolChoice &out, std::string *err);

/* Parse an assistant message's `tool_calls` history array. */
int parse_message_tool_calls(const JsonValue &tool_calls, std::vector<ChatToolCall> &out, std::string *err);

/* ---- Output parsing ----------------------------------------------------- */

struct ParsedToolCall {
	std::string name;
	std::string arguments; /* JSON object text */
};

/*
 * Incremental parser splitting generated content into plain text and tool
 * calls. Text that can still become a tool-call tag is held back; completed
 * calls are reported once their closing tag arrives. Malformed blocks fall back
 * to plain content. Whitespace-only text before, between or after tool calls
 * is dropped (held until real text arrives).
 *
 * Inkling 2: a call is a <|message_model|> message whose header names the function and whose
 * <|content_invoke_tool_json|> payload is a JSON object {"name": the same name, "args": object}.
 * Other messages (text, thinking) are no calls and stay in the content as written; the end of
 * sampling marker is dropped. The payload ends where its object closes, not at the first
 * <|end_message|>, which may be string text. A missing end marker does not make a call malformed.
 */
class ToolCallStreamParser {
public:
	ToolCallStreamParser(ToolCallFormat fmt, const std::vector<ToolFunction> *tools);

	void feed(std::string_view text, std::string &out_content, std::vector<ParsedToolCall> &out_calls);
	void finish(std::string &out_content, std::vector<ParsedToolCall> &out_calls);

	bool saw_tool_call() const { return saw_call_; }

	/*
	 * The output was produced under a tool-call grammar, so it is well formed: closing tags
	 * inside values are always value text, and the recovery heuristics for malformed output
	 * (line-start openers ending a value, re-splitting a block at a skipped closing tag) are off.
	 * A reply is either tool calls or one JSON answer: for Hermes / Qwen XML, a reply that does
	 * not start with <tool_call> is all answer text (bare <function= blocks are ignored); for
	 * Llama 3, only the exact call shape {"name": "<declared tool>", "parameters": ...} is a call;
	 * for Inkling 2, a reply that does not start with <|message_model|> is all answer text.
	 */
	void set_well_formed(bool v) { well_formed_ = v; }

private:
	enum class State : uint8_t {
		Text,
		InBlock,
		Llama3Buffer,
		Inkling2Header, /* after <|message_model|>: the function name, up to <|content_invoke_tool_json|> */
		Inkling2Body,   /* after <|content_invoke_tool_json|>: the JSON payload, then <|end_message|> */
	};

	ToolCallFormat                   fmt_;
	const std::vector<ToolFunction> *tools_;
	State                            state_ = State::Text;
	std::string                      pending_;
	std::string                      block_;
	std::string                      block_close_;
	std::string                      block_open_;
	std::string                      hold_ws_;
	bool                             saw_call_        = false;
	bool                             holding_ws_      = true; /* before the first text and after each call */
	bool                             leading_ws_only_ = true;
	size_t                           skipped_close_   = std::string::npos; /* first closing tag read as value text */
	bool                             well_formed_     = false;
	bool                             answer_text_     = false; /* well formed: the answer is a JSON value, not calls */

	/* Inkling 2: header text, function name, payload text and the incremental scan of the payload's JSON object. */
	std::string                      header_;
	std::string                      name_;
	std::string                      body_;
	size_t                           body_scanned_ = 0u;
	size_t                           body_start_   = std::string::npos; /* index of the payload's opening brace */
	size_t                           body_end_     = std::string::npos; /* one past its closing brace */
	uint32_t                         body_depth_   = 0u;
	bool                             body_in_str_  = false;
	bool                             body_escape_  = false;

	/* Content text with the whitespace policy shared by every format; a completed call, likewise. */
	void emit_content(std::string_view t, std::string &out_content);
	void record_calls(const std::vector<ParsedToolCall> &calls, std::vector<ParsedToolCall> &out_calls);
	void drain(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final);
	void drain_inkling2(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final);
	void drain_delimited_calls(std::string_view sec_open, std::string_view sec_close,
				   std::string_view call_open, std::string_view call_close,
				   std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final);
	void drain_mistral(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final);
	/* Inkling 2: advance the payload scan to the end of its JSON object; false when it cannot be an object. */
	bool scan_inkling2_payload();
	bool parse_inkling2(const std::string &name, std::string_view json, std::vector<ParsedToolCall> &out_calls) const;
	bool parse_block(const std::string &open, const std::string &body, std::vector<ParsedToolCall> &out_calls,
			 bool *clean = nullptr) const;
	bool parse_hermes(const std::string &body, std::vector<ParsedToolCall> &out_calls) const;
	/* clean (optional) is cleared when a parameter value was never closed. */
	bool parse_qwen_xml(const std::string &body, std::vector<ParsedToolCall> &out_calls, bool *clean = nullptr) const;
	bool parse_glm_xml(const std::string &body, std::vector<ParsedToolCall> &out_calls, bool *clean = nullptr) const;
	bool parse_kimi_k2(const std::string &body, std::vector<ParsedToolCall> &out_calls) const;
	bool parse_deepseek(const std::string &body, std::vector<ParsedToolCall> &out_calls) const;
	bool parse_gemma(const std::string &body, std::vector<ParsedToolCall> &out_calls) const;
	bool parse_minimax(const std::string &body, std::vector<ParsedToolCall> &out_calls, bool *clean = nullptr) const;
	bool parse_llama3(const std::string &body, std::vector<ParsedToolCall> &out_calls) const;
	/* XML formats: is the parameter typed as JSON (non-string), so its value ends outside JSON strings? */
	bool param_json_typed(const ToolFunction *fn, const std::string &key) const;
	/* Qwen / GLM / MiniMax XML: does pos fall inside an open parameter value of the block body? */
	bool xml_inside_parameter(const std::string &body, size_t pos) const;
	bool glm_xml_inside_value(const std::string &body, size_t pos) const;
	bool minimax_inside_parameter(const std::string &body, size_t pos) const;
};

/* Unique OpenAI-style tool call id ("call_" + 24 hex chars). */
std::string make_tool_call_id();

/* ---- Forced-call grammars ----------------------------------------------- */

struct ToolGrammarSpec {
	ToolCallFormat                   fmt     = ToolCallFormat::None;
	ToolFormatVariant                variant = ToolFormatVariant::Default;
	const std::vector<ToolFunction> *tools   = nullptr;
	ToolChoice                       choice;
	bool                             parallel = true;
	/* Also allow a JSON answer instead of tool calls (tool_choice "auto" + response_format). */
	bool                             allow_json_content = false;
	const JsonValue                 *content_schema     = nullptr; /* nullptr: any JSON object */
	GrammarRootOptions               root;                         /* e.g. optional <think> block */
};

/* Grammar matching one or more (parallel) tool calls in the family format, then nothing else. */
int build_tool_call_grammar(const ToolGrammarSpec &spec, Grammar &out, std::string *err);

} /* namespace cinder */

#endif /* CINDER_ENGINE_TOOL_CALL_H */
