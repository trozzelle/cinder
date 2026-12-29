/*
 * Cinder: engine/server_output_router.cpp
 *
 * Per-choice streaming output router implementation (zero sockets, zero GPU).
 */
#include "server/server_output_router.h"

#include <utility>

namespace cinder
{

namespace
{

ServerOutputRouter::Sink adapt_single_sink(ServerOutputRouter::SingleSink s)
{
	ServerOutputRouter::Sink out;
	if (s.reasoning) {
		out.reasoning = [fn = std::move(s.reasoning)](uint32_t, const std::string &t) {
			fn(t);
		};
	}
	if (s.text) {
		out.text = [fn = std::move(s.text)](uint32_t, const std::string &t) { fn(t); };
	}
	if (s.tool_call) {
		out.tool_call = [fn = std::move(s.tool_call)](uint32_t, const ParsedToolCall &c) {
			fn(c);
		};
	}
	if (s.logprob) {
		out.logprob = [fn = std::move(s.logprob)](uint32_t, OpenAiLogprobItem lp) {
			fn(std::move(lp));
		};
	}
	if (s.delta) {
		out.delta = [fn = std::move(s.delta)](uint32_t, const std::string &r,
		                                      const std::string &t) { fn(r, t); };
	}
	return out;
}

} /* namespace */

ServerOutputRouter::ServerOutputRouter(uint32_t n_choices, bool split_reasoning, bool tools_active,
                                       ToolCallFormat fmt, const std::vector<ToolFunction> *tools,
                                       bool well_formed, bool parallel_calls, Sink sink)
    : tools_active_(tools_active), parallel_(parallel_calls), sink_(std::move(sink))
{
	const uint32_t count = n_choices > 0u ? n_choices : 1u;
	choices_.reserve(count);
	for (uint32_t i = 0u; i < count; i++)
		choices_.emplace_back(split_reasoning, fmt, tools, well_formed);
}

ServerOutputRouter::ServerOutputRouter(bool split_reasoning, bool tools_active, ToolCallFormat fmt,
                                       const std::vector<ToolFunction> *tools, bool well_formed,
                                       bool parallel_calls, SingleSink sink)
    : ServerOutputRouter(1u, split_reasoning, tools_active, fmt, tools, well_formed, parallel_calls,
                         adapt_single_sink(std::move(sink)))
{
}

void ServerOutputRouter::prime(uint32_t choice, const Tokenizer &tok,
                               const std::vector<int32_t> &reply_prefix)
{
	if (choice >= choices_.size())
		return;
	ChoiceState &st = choices_[choice];
	for (int32_t tid : reply_prefix) {
		if (tid >= 0 && tok.is_eos(tid))
			continue;
		const std::string whole = st.utf8.feed(tok.decode_token(tid));
		if (whole.empty())
			continue;
		const ReasoningDelta d = st.reasoning.feed(whole);
		if (tools_active_ && !d.content.empty()) {
			std::string discard_text;
			std::vector<ParsedToolCall> discard_calls;
			st.calls_parser.feed(d.content, discard_text, discard_calls);
		}
	}
}

void ServerOutputRouter::feed_logprob(uint32_t choice, OpenAiLogprobItem item)
{
	if (choice >= choices_.size())
		return;
	if (sink_.logprob)
		sink_.logprob(choice, std::move(item));
}

void ServerOutputRouter::feed(uint32_t choice, const std::string &piece)
{
	if (choice >= choices_.size())
		return;
	ChoiceState &st = choices_[choice];
	const std::string whole = st.utf8.feed(piece);
	if (whole.empty())
		return;
	const ReasoningDelta d = st.reasoning.feed(whole);
	if (!d.reasoning.empty() && d.content.empty())
		st.reasoning_tokens++;
	route(choice, st, d);
}

void ServerOutputRouter::finish(uint32_t choice)
{
	if (choice >= choices_.size())
		return;
	ChoiceState &st = choices_[choice];
	if (st.finished)
		return;
	st.finished = true;

	ReasoningDelta tail;
	const std::string rest = st.utf8.finish();
	if (!rest.empty())
		tail = st.reasoning.feed(rest);
	const ReasoningDelta fin = st.reasoning.finish();
	tail.reasoning.append(fin.reasoning);
	tail.content.append(fin.content);

	std::string text;
	std::vector<ParsedToolCall> calls;
	if (tools_active_) {
		if (!tail.content.empty())
			st.calls_parser.feed(tail.content, text, calls);
		st.calls_parser.finish(text, calls);
	} else {
		text = std::move(tail.content);
	}
	deliver(choice, st, tail.reasoning, text, calls);
}

void ServerOutputRouter::finish()
{
	for (uint32_t i = 0u; i < static_cast<uint32_t>(choices_.size()); i++)
		finish(i);
}

size_t ServerOutputRouter::tool_calls(uint32_t choice) const
{
	if (choice >= choices_.size())
		return 0u;
	return choices_[choice].calls;
}

uint32_t ServerOutputRouter::reasoning_tokens(uint32_t choice) const
{
	if (choice >= choices_.size())
		return 0u;
	return choices_[choice].reasoning_tokens;
}

void ServerOutputRouter::route(uint32_t choice, ChoiceState &st, const ReasoningDelta &d)
{
	std::string text;
	std::vector<ParsedToolCall> calls;
	if (!d.content.empty()) {
		if (!tools_active_)
			text = d.content;
		else
			st.calls_parser.feed(d.content, text, calls);
	}
	deliver(choice, st, d.reasoning, text, calls);
}

void ServerOutputRouter::deliver(uint32_t choice, ChoiceState &st, const std::string &reasoning,
                                 const std::string &text, const std::vector<ParsedToolCall> &calls)
{
	const std::string clean_reasoning =
		reasoning.empty() ? std::string{} : openai_utf8_lossy(reasoning);
	const std::string clean_text = text.empty() ? std::string{} : openai_utf8_lossy(text);

	if (!clean_reasoning.empty() || !clean_text.empty()) {
		if (sink_.delta) {
			sink_.delta(choice, clean_reasoning, clean_text);
		} else {
			if (!clean_reasoning.empty() && sink_.reasoning)
				sink_.reasoning(choice, clean_reasoning);
			if (!clean_text.empty() && sink_.text)
				sink_.text(choice, clean_text);
		}
	}
	for (const ParsedToolCall &c : calls) {
		if (!parallel_ && st.calls >= 1u)
			break;
		st.calls++;
		if (!sink_.tool_call)
			continue;
		ParsedToolCall clean;
		clean.name = openai_utf8_lossy(c.name);
		clean.arguments = openai_utf8_lossy(c.arguments);
		sink_.tool_call(choice, clean);
	}
}

} /* namespace cinder */
