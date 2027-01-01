/*
 * Cinder Track C: text/tool_call/tool_call_parse_dialects.cpp
 *
 * Kimi K2, DeepSeek, Gemma, and MiniMax tool-call block parsers and dispatch.
 */
#include "text/internal/tool_call_internal.h"

#include "base/json.h"
#include "text/grammar.h"
#include "text/tool_call.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder
{

namespace tool_call_detail
{

bool gemma_inside_escape(const std::string &body, size_t pos)
{
	static constexpr std::string_view kEsc = "<escape>";
	bool in_esc = false;
	bool in_str = false;
	bool bs_esc = false;
	size_t i = 0u;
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

} /* namespace tool_call_detail */

using namespace tool_call_detail;

namespace
{

class GemmaValueParser
{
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
	size_t pos_ = 0u;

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
				if (!parse_ordered(s_.substr(start, pos_ - start), v) ||
				    !v.is_string())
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
		if (s_.substr(pos_, 4u) == "true") {
			pos_ += 4u;
			out = JsonValue(true);
			return true;
		}
		if (s_.substr(pos_, 5u) == "false") {
			pos_ += 5u;
			out = JsonValue(false);
			return true;
		}
		if (s_.substr(pos_, 4u) == "null") {
			pos_ += 4u;
			out = JsonValue(nullptr);
			return true;
		}
		/* Number */
		const size_t start = pos_;
		if (s_[pos_] == '-')
			pos_++;
		while (pos_ < s_.size() &&
		       (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' ||
		        s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
			if ((s_[pos_] == '+' || s_[pos_] == '-') && pos_ > start &&
			    s_[pos_ - 1u] != 'e' && s_[pos_ - 1u] != 'E')
				break;
			pos_++;
		}
		return pos_ > start && parse_ordered(s_.substr(start, pos_ - start), out) &&
		       out.is_number();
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
			} else if (pos_ + kEsc.size() <= s_.size() &&
			           s_.substr(pos_, kEsc.size()) == kEsc) {
				if (!parse_escape_string(key))
					return false;
			} else {
				const size_t ks = pos_;
				while (pos_ < s_.size() &&
				       (std::isalnum(static_cast<unsigned char>(s_[pos_])) ||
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

} /* namespace */

bool ToolCallStreamParser::parse_kimi_k2(const std::string &body,
                                         std::vector<ParsedToolCall> &out_calls) const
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
	const std::string_view payload =
		trim_view(std::string_view(body).substr(sep + kArgBegin.size()));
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

bool ToolCallStreamParser::parse_deepseek(const std::string &body,
                                          std::vector<ParsedToolCall> &out_calls) const
{
	static constexpr std::string_view kDsSep = "<\xef\xbd\x9c"
						   "tool\xe2\x96\x81"
						   "sep\xef\xbd\x9c>";
	const size_t sep = body.find(kDsSep);
	if (sep == std::string::npos)
		return false;
	const std::string_view head = trim_view(std::string_view(body).substr(0u, sep));
	std::string_view tail = trim_view(std::string_view(body).substr(sep + kDsSep.size()));
	std::string name;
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

bool ToolCallStreamParser::parse_gemma(const std::string &body,
                                       std::vector<ParsedToolCall> &out_calls) const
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

bool ToolCallStreamParser::parse_minimax(const std::string &body,
                                         std::vector<ParsedToolCall> &out_calls, bool *clean) const
{
	if (clean)
		*clean = true;
	std::string_view sv = body;
	size_t pos = 0u;
	size_t added = 0u;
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
		if (!parse_xml_attr(sv.substr(io + kInvOpen.size(), igt - (io + kInvOpen.size())),
		                    "name", name) ||
		    name.empty())
			return false;

		const ToolFunction *fn = find_tool(tools_, name);
		GrammarBuilder scratch;
		const JsonValue empty_params = JsonValue::make_object();
		JsonSchemaCompiler compiler(scratch, fn ? fn->parameters : empty_params);
		const JsonValue *proot = nullptr;
		if (fn && xml_resolve_schema(compiler, fn->parameters, proot) != 0)
			proot = nullptr;
		const JsonValue *props =
			(proot && proot->is_object()) ? proot->find("properties") : nullptr;

		JsonValue args = JsonValue::make_object();
		size_t ppos = igt + 1u;
		size_t ic = std::string_view::npos;
		/* Scan <parameter> spans sequentially before matching </invoke> so </invoke> inside values never truncates. */
		while (ppos < sv.size()) {
			const size_t po = sv.find(kParOpen, ppos);
			const size_t cl = sv.find(kInvClose, ppos);
			if (cl != std::string_view::npos &&
			    (po == std::string_view::npos || cl < po)) {
				ic = cl;
				break;
			}
			if (po == std::string_view::npos)
				break;
			const size_t pgt = sv.find('>', po + kParOpen.size());
			if (pgt == std::string_view::npos)
				return false;
			std::string key;
			if (!parse_xml_attr(
				    sv.substr(po + kParOpen.size(), pgt - (po + kParOpen.size())),
				    "name", key) ||
			    key.empty())
				return false;
			const size_t vs = pgt + 1u;
			const bool json_typed = param_json_typed(fn, key);
			bool fb = false;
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
			args[key] = convert_xml_param(raw, ps, fn ? &compiler : nullptr);
			ppos = pc + kParClose.size();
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

} /* namespace cinder */
