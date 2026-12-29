/*
 * Cinder: engine/server_output_router.h
 *
 * Zero-socket, zero-GPU per-choice token output router shared across all
 * serving protocol adapters (OpenAI chat, Anthropic Messages, OpenAI Responses,
 * and Ollama). Coordinates per-choice UTF-8 assembly, <think> reasoning split,
 * incremental tool-call parsing, X-Scope-Edit reply-prefix priming, and
 * ordered logprob forwarding.
 */
#ifndef CINDER_ENGINE_SERVER_OUTPUT_ROUTER_H
#define CINDER_ENGINE_SERVER_OUTPUT_ROUTER_H

#include "text/reasoning_parser.h"
#include "server/routes/server_openai.h"
#include "text/tokenizer.h"
#include "text/tool_call.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{

class ServerOutputRouter
{
public:
	struct Sink {
		std::function<void(uint32_t choice, const std::string &)> reasoning = {};
		std::function<void(uint32_t choice, const std::string &)> text = {};
		std::function<void(uint32_t choice, const ParsedToolCall &)> tool_call = {};
		std::function<void(uint32_t choice, OpenAiLogprobItem)> logprob = {};
		std::function<void(uint32_t choice, const std::string &reasoning,
		                   const std::string &text)>
			delta = {};
	};

	struct SingleSink {
		std::function<void(const std::string &)> reasoning = {};
		std::function<void(const std::string &)> text = {};
		std::function<void(const ParsedToolCall &)> tool_call = {};
		std::function<void(OpenAiLogprobItem)> logprob = {};
		std::function<void(const std::string &reasoning, const std::string &text)> delta =
			{};
	};

	ServerOutputRouter(uint32_t n_choices, bool split_reasoning, bool tools_active,
	                   ToolCallFormat fmt, const std::vector<ToolFunction> *tools,
	                   bool well_formed, bool parallel_calls, Sink sink);

	/* Single-choice convenience constructor (n_choices = 1). */
	ServerOutputRouter(bool split_reasoning, bool tools_active, ToolCallFormat fmt,
	                   const std::vector<ToolFunction> *tools, bool well_formed,
	                   bool parallel_calls, SingleSink sink);

	uint32_t num_choices() const
	{
		return static_cast<uint32_t>(choices_.size());
	}

	/*
	 * Advance UTF-8, reasoning, and tool-call stream parsers across a prefilled
	 * assistant reply prefix (used by X-Scope-Edit) without emitting output or
	 * counting those pre-edit tokens toward new reply stats.
	 */
	void prime(uint32_t choice, const Tokenizer &tok, const std::vector<int32_t> &reply_prefix);
	void prime(const Tokenizer &tok, const std::vector<int32_t> &reply_prefix)
	{
		prime(0u, tok, reply_prefix);
	}

	/* Forward one token's logprob item for `choice` in generation order. */
	void feed_logprob(uint32_t choice, OpenAiLogprobItem item);
	void feed_logprob(OpenAiLogprobItem item)
	{
		feed_logprob(0u, std::move(item));
	}

	/* Feed the decoded piece of one generated token for `choice`. */
	void feed(uint32_t choice, const std::string &piece);
	void feed(const std::string &piece)
	{
		feed(0u, piece);
	}

	/* Flush all held-back parser buffers for `choice` (or all choices). */
	void finish(uint32_t choice);
	void finish();

	size_t tool_calls(uint32_t choice = 0u) const;
	/* Generated tokens that carried only reasoning text (approximate at block edges). */
	uint32_t reasoning_tokens(uint32_t choice = 0u) const;

private:
	struct ChoiceState {
		ReasoningStreamParser reasoning;
		Utf8StreamBuffer utf8;
		ToolCallStreamParser calls_parser;
		size_t calls = 0u;
		uint32_t reasoning_tokens = 0u;
		bool finished = false;

		ChoiceState(bool split_reasoning, ToolCallFormat fmt,
		            const std::vector<ToolFunction> *tools, bool well_formed)
		    : reasoning(split_reasoning, false), calls_parser(fmt, tools)
		{
			calls_parser.set_well_formed(well_formed);
		}
	};

	bool tools_active_ = false;
	bool parallel_ = true;
	Sink sink_;
	std::vector<ChoiceState> choices_;

	void route(uint32_t choice, ChoiceState &st, const ReasoningDelta &d);
	void deliver(uint32_t choice, ChoiceState &st, const std::string &reasoning,
	             const std::string &text, const std::vector<ParsedToolCall> &calls);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_OUTPUT_ROUTER_H */
