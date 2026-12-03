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
 */
#ifndef CINDER_ENGINE_TOOL_CALL_H
#define CINDER_ENGINE_TOOL_CALL_H

#include "grammar.h"
#include "json.h"
#include "tokenizer.h"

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
	 * Llama 3, only the exact call shape {"name": "<declared tool>", "parameters": ...} is a call.
	 */
	void set_well_formed(bool v) { well_formed_ = v; }

private:
	enum class State : uint8_t {
		Text,
		InBlock,
		Llama3Buffer,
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

	void drain(std::string &out_content, std::vector<ParsedToolCall> &out_calls, bool final);
	bool parse_block(const std::string &open, const std::string &body, std::vector<ParsedToolCall> &out_calls,
			 bool *clean = nullptr) const;
	bool parse_hermes(const std::string &body, std::vector<ParsedToolCall> &out_calls) const;
	/* clean (optional) is cleared when a parameter value was never closed. */
	bool parse_qwen_xml(const std::string &body, std::vector<ParsedToolCall> &out_calls, bool *clean = nullptr) const;
	bool parse_llama3(const std::string &body, std::vector<ParsedToolCall> &out_calls) const;
	/* Qwen XML: is the parameter typed as JSON (non-string), so its value ends outside JSON strings? */
	bool param_json_typed(const ToolFunction *fn, const std::string &key) const;
	/* Qwen XML: does pos fall inside an open parameter value of the block body? */
	bool xml_inside_parameter(const std::string &body, size_t pos) const;
};

/* Unique OpenAI-style tool call id ("call_" + 24 hex chars). */
std::string make_tool_call_id();

/* ---- Forced-call grammars ----------------------------------------------- */

struct ToolGrammarSpec {
	ToolCallFormat                   fmt   = ToolCallFormat::None;
	const std::vector<ToolFunction> *tools = nullptr;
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
