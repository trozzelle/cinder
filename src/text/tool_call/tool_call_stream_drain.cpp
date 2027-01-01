/*
 * Cinder Track C: text/tool_call/tool_call_stream_drain.cpp
 *
 * Incremental streaming parser state machine (feed, finish, drain, delimited
 * calls, Mistral, and shared whitespace/call recording policies).
 */
#include "text/internal/tool_call_internal.h"

#include "base/json.h"
#include "text/grammar.h"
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

ToolCallStreamParser::ToolCallStreamParser(ToolCallFormat fmt,
                                           const std::vector<ToolFunction> *tools)
    : fmt_(fmt), tools_(tools)
{
}

void ToolCallStreamParser::drain_delimited_calls(std::string_view sec_open,
                                                 std::string_view sec_close,
                                                 std::string_view call_open,
                                                 std::string_view call_close,
                                                 std::string &out_content,
                                                 std::vector<ParsedToolCall> &out_calls, bool final)
{
	auto emit_text = [&](std::string_view t) { emit_content(t, out_content); };
	if (well_formed_ && leading_ws_only_ && state_ == State::Text) {
		const size_t first = pending_.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) {
			if (!final)
				return;
		} else {
			const std::string_view rest = std::string_view(pending_).substr(first);
			if (!final && rest.size() < sec_open.size() &&
			    sec_open.substr(0u, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_ = rest.substr(0u, sec_open.size()) != sec_open;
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
			const size_t p_call = pending_.find(call_open);
			const size_t best = std::min({p_sec_o, p_sec_c, p_call});
			if (best == std::string::npos) {
				size_t hold = 0u;
				if (!final) {
					hold = std::max({partial_tag_suffix(pending_, sec_open),
					                 partial_tag_suffix(pending_, sec_close),
					                 partial_tag_suffix(pending_, call_open)});
				}
				emit_text(std::string_view(pending_).substr(0u, pending_.size() -
				                                                        hold));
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
		const size_t scan_from = block_.size() >= block_close_.size()
		                                 ? block_.size() - block_close_.size() + 1u
		                                 : 0u;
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
		size_t cut = ce == std::string::npos ? block_.size() : ce;
		size_t resume = ce == std::string::npos ? block_.size() : ce + block_close_.size();
		bool closed = ce != std::string::npos;
		std::vector<ParsedToolCall> calls;
		bool ok = parse_block(block_open_, block_.substr(0u, cut), calls, nullptr);
		if (!ok && skipped_close_ != std::string::npos && !well_formed_) {
			calls.clear();
			cut = skipped_close_;
			resume = skipped_close_ + block_close_.size();
			closed = true;
			ok = parse_block(block_open_, block_.substr(0u, cut), calls, nullptr);
		}
		pending_ = block_.substr(resume);
		const std::string body = block_.substr(0u, cut);
		block_.clear();
		skipped_close_ = std::string::npos;
		state_ = State::Text;
		if (ok)
			record_calls(calls, out_calls);
		else
			emit_text(block_open_ + body + (closed ? block_close_ : std::string()));
	}
}

void ToolCallStreamParser::drain_mistral(std::string &out_content,
                                         std::vector<ParsedToolCall> &out_calls, bool final)
{
	static constexpr std::string_view kTag = "[TOOL_CALLS]";
	static constexpr std::string_view kArgs = "[ARGS]";
	auto emit_text = [&](std::string_view t) { emit_content(t, out_content); };

	if (well_formed_ && leading_ws_only_ && state_ == State::Text) {
		const size_t first = pending_.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) {
			if (!final)
				return;
		} else {
			const std::string_view rest = std::string_view(pending_).substr(first);
			if (!final && rest.size() < kTag.size() &&
			    kTag.substr(0u, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_ = rest.substr(0u, kTag.size()) != kTag;
		}
	}
	if (answer_text_) {
		emit_text(pending_);
		pending_.clear();
		return;
	}

	auto scan_balanced = [](std::string_view s, size_t start, char open_c,
	                        char close_c) -> size_t {
		if (start >= s.size() || s[start] != open_c)
			return std::string_view::npos;
		uint32_t depth = 0u;
		bool in_str = false;
		bool esc = false;
		for (size_t i = start; i < s.size(); i++) {
			const char c = s[i];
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
				emit_text(std::string_view(pending_).substr(0u, pending_.size() -
				                                                        hold));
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
			bool ok = parse_ordered(std::string_view(block_).substr(first, end - first),
			                        arr) &&
			          arr.is_array() && !arr.as_array().empty();
			if (ok) {
				for (const JsonValue &item : arr.as_array()) {
					if (!item.is_object()) {
						ok = false;
						break;
					}
					const JsonValue *nm = item.find("name");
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
		while (name_end < block_.size() && tool_name_char(block_[name_end]) &&
		       (name_end - first) < 64u)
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
		size_t obj_start = ap + kArgs.size();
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
		const bool ok =
			parse_ordered(std::string_view(block_).substr(obj_start, end - obj_start),
		                      args) &&
			args.is_object();
		if (ok) {
			pending_ = block_.substr(end);
			block_.clear();
			state_ = State::Text;
			std::vector<ParsedToolCall> calls{
				ParsedToolCall{name, dumps_compact(args)}};
			record_calls(calls, out_calls);
		} else {
			abandon_block();
		}
	}
}

void ToolCallStreamParser::drain(std::string &out_content, std::vector<ParsedToolCall> &out_calls,
                                 bool final)
{
	if (fmt_ == ToolCallFormat::Inkling2) {
		drain_inkling2(out_content, out_calls, final);
		return;
	}
	if (fmt_ == ToolCallFormat::KimiK2) {
		drain_delimited_calls("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>",
		                      "<|tool_call_begin|>", "<|tool_call_end|>", out_content,
		                      out_calls, final);
		return;
	}
	if (fmt_ == ToolCallFormat::DeepSeek) {
		static constexpr std::string_view kDsCallsBegin = "<\xef\xbd\x9c"
								  "tool\xe2\x96\x81"
								  "calls\xe2\x96\x81"
								  "begin\xef\xbd\x9c>";
		static constexpr std::string_view kDsCallsEnd = "<\xef\xbd\x9c"
								"tool\xe2\x96\x81"
								"calls\xe2\x96\x81"
								"end\xef\xbd\x9c>";
		static constexpr std::string_view kDsCallBegin = "<\xef\xbd\x9c"
								 "tool\xe2\x96\x81"
								 "call\xe2\x96\x81"
								 "begin\xef\xbd\x9c>";
		static constexpr std::string_view kDsCallEnd = "<\xef\xbd\x9c"
							       "tool\xe2\x96\x81"
							       "call\xe2\x96\x81"
							       "end\xef\xbd\x9c>";
		drain_delimited_calls(kDsCallsBegin, kDsCallsEnd, kDsCallBegin, kDsCallEnd,
		                      out_content, out_calls, final);
		return;
	}
	if (fmt_ == ToolCallFormat::Mistral) {
		drain_mistral(out_content, out_calls, final);
		return;
	}
	auto emit_text = [&](std::string_view t) { emit_content(t, out_content); };
	auto call_done = [&](std::vector<ParsedToolCall> &calls) {
		record_calls(calls, out_calls);
	};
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
			if (tv[0] == '{' ||
			    (tv.size() >= kPyTag.size() && tv.substr(0, kPyTag.size()) == kPyTag)) {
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
					const std::string prefix =
						"{\"name\": \"" + fn.name + "\", \"parameters\": ";
					if (s.size() < prefix.size() + 3u ||
					    s.substr(0, prefix.size()) != prefix || s.back() != '}')
						continue;
					/* The call closes right after the parameters object: no further keys, no repeated "name". */
					const std::string_view args = s.substr(
						prefix.size(), s.size() - prefix.size() - 1u);
					JsonValue v;
					return args.front() == '{' && args.back() == '}' &&
					       parse_ordered(args, v);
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

	std::string_view kToolOpen = "<tool_call>";
	std::string_view kToolClose = "</tool_call>";
	if (fmt_ == ToolCallFormat::Gemma) {
		kToolOpen = "<start_function_call>";
		kToolClose = "<end_function_call>";
	} else if (fmt_ == ToolCallFormat::MiniMax) {
		kToolOpen = "<minimax:tool_call>";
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
			if (!final && rest.size() < kToolOpen.size() &&
			    kToolOpen.substr(0, rest.size()) == rest)
				return;
			leading_ws_only_ = false;
			answer_text_ = rest.substr(0, kToolOpen.size()) != kToolOpen;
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
				if (af != std::string::npos &&
				    (at == std::string::npos || af < at)) {
					at = af;
					open = kFnOpen;
					close = kFnClose;
				}
				/* Drop a stray closing wrapper left after a bare <function=...> block. */
				const size_t sc = pending_.find(kToolClose);
				if (saw_call_ && sc != std::string::npos &&
				    (at == std::string::npos || sc < at)) {
					emit_text(std::string_view(pending_).substr(0, sc));
					pending_.erase(0, sc + kToolClose.size());
					continue;
				}
			}
			if (at == std::string::npos) {
				size_t hold = final ? 0u : partial_tag_suffix(pending_, kToolOpen);
				if (!final && fmt_ == ToolCallFormat::QwenXml && !well_formed_) {
					hold = std::max(hold,
					                partial_tag_suffix(pending_, kFnOpen));
					if (saw_call_)
						hold = std::max(
							hold,
							partial_tag_suffix(pending_, kToolClose));
				}
				emit_text(std::string_view(pending_).substr(0, pending_.size() -
				                                                       hold));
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
		const size_t scan_from = block_.size() >= block_close_.size()
		                                 ? block_.size() - block_close_.size() + 1u
		                                 : 0u;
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
		size_t cut = ce == std::string::npos ? block_.size() : ce;
		size_t resume = ce == std::string::npos ? block_.size() : ce + block_close_.size();
		bool closed = ce != std::string::npos;
		std::vector<ParsedToolCall> calls;
		bool clean = true;
		bool ok = parse_block(block_open_, block_.substr(0, cut), calls, &clean);
		if ((!ok || !clean) && skipped_close_ != std::string::npos && !well_formed_) {
			/*
			 * A closing tag was read as part of a value, but the block does not parse cleanly
			 * that way (malformed output without a grammar): end the block at that tag instead.
			 */
			calls.clear();
			cut = skipped_close_;
			resume = skipped_close_ + block_close_.size();
			closed = true;
			ok = parse_block(block_open_, block_.substr(0, cut), calls, nullptr);
		}
		pending_ = block_.substr(resume);
		const std::string body = block_.substr(0, cut);
		block_.clear();
		skipped_close_ = std::string::npos;
		state_ = State::Text;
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

void ToolCallStreamParser::record_calls(const std::vector<ParsedToolCall> &calls,
                                        std::vector<ParsedToolCall> &out_calls)
{
	saw_call_ = true;
	holding_ws_ = true;
	hold_ws_.clear();
	out_calls.insert(out_calls.end(), calls.begin(), calls.end());
}

void ToolCallStreamParser::feed(std::string_view text, std::string &out_content,
                                std::vector<ParsedToolCall> &out_calls)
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
