/*
 * Cinder Track C: text/tool_call/tool_call_inkling2.cpp
 *
 * Inkling 2 streaming payload scanner, block parser, and drain state machine.
 */
#include "text/internal/tool_call_internal.h"

#include "base/json.h"
#include "text/tool_call.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder
{

using namespace tool_call_detail;

namespace
{

constexpr std::string_view kInkOpen = "<|message_model|>";
constexpr std::string_view kInkInvoke = "<|content_invoke_tool_json|>";
constexpr std::string_view kInkEnd = "<|end_message|>";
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
void ToolCallStreamParser::drain_inkling2(std::string &out_content,
                                          std::vector<ParsedToolCall> &out_calls, bool final)
{
	/* Under a grammar the reply is calls or one JSON answer: a reply that does not open with a call is all answer text. */
	if (well_formed_ && leading_ws_only_ && state_ == State::Text) {
		const size_t first = pending_.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) {
			if (!final)
				return;
		} else {
			const std::string_view rest = std::string_view(pending_).substr(first);
			if (!final && rest.size() < kInkOpen.size() &&
			    kInkOpen.substr(0, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_ = rest.substr(0, kInkOpen.size()) != kInkOpen;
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
			if (stop != std::string::npos &&
			    (open == std::string::npos || stop < open)) {
				/* The end of sampling marker is no content. */
				emit_content(std::string_view(pending_).substr(0, stop),
				             out_content);
				pending_.erase(0, stop + kInkStopMark.size());
				continue;
			}
			if (open == std::string::npos) {
				const size_t hold =
					final ? 0u
					      : std::max(
							partial_tag_suffix(pending_, kInkOpen),
							partial_tag_suffix(pending_, kInkStopMark));
				emit_content(std::string_view(pending_).substr(0, pending_.size() -
				                                                          hold),
				             out_content);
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
			const size_t lt = header_.find('<');
			const size_t name_end = lt == std::string::npos ? header_.size() : lt;
			bool call_header = name_end > 0u && name_end <= 64u;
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
					body_start_ = std::string::npos;
					body_end_ = std::string::npos;
					body_depth_ = 0u;
					body_in_str_ = false;
					body_escape_ = false;
					state_ = State::Inkling2Body;
					continue;
				}
				if (!final && rest.size() < kInkInvoke.size() &&
				    kInkInvoke.substr(0, rest.size()) == rest)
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
			emit_content(std::string(kInkOpen) + name_ + std::string(kInkInvoke),
			             out_content);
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
		const std::string_view json =
			std::string_view(body_).substr(body_start_, body_end_ - body_start_);
		const bool ok = parse_inkling2(name_, json, calls);
		/* A call that does not parse is content again, exactly as it was written. */
		std::string written;
		if (!ok)
			written = std::string(kInkOpen) + name_ + std::string(kInkInvoke) +
			          body_.substr(0, resume);
		pending_ = body_.substr(resume);
		body_.clear();
		state_ = State::Text;
		if (ok)
			record_calls(calls, out_calls);
		else
			emit_content(written, out_content);
	}
}

} /* namespace cinder */
