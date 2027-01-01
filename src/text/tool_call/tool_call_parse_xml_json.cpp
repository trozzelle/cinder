/*
 * Cinder Track C: text/tool_call/tool_call_parse_xml_json.cpp
 *
 * Hermes, Qwen XML, Llama 3 JSON, and GLM XML tool-call parsers and
 * XML inside-value helpers.
 */
#include "text/internal/tool_call_internal.h"

#include "base/json.h"
#include "text/grammar.h"
#include "text/tool_call.h"

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder
{

namespace tool_call_detail
{

/* JSON-string-aware closing-tag scan shared by GLM XML (`</arg_value>`) and MiniMax (`</parameter>`). */
size_t xml_tagged_value_end(std::string_view body, size_t vs, std::string_view close_tag,
                            bool json_typed, bool complete, bool *fallback)
{
	const size_t plain = body.find(close_tag, vs);
	if (!json_typed)
		return plain;
	size_t aware = std::string_view::npos;
	bool in_str = false, esc = false;
	for (size_t i = vs; i < body.size() && aware == std::string_view::npos; i++) {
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
		} else if (body.compare(i, close_tag.size(), close_tag) == 0) {
			aware = i;
		}
	}
	if (aware != std::string_view::npos) {
		if (complete && aware != plain) {
			JsonValue scratch;
			if (!parse_ordered(trim_view(body.substr(vs, aware - vs)), scratch)) {
				if (fallback)
					*fallback = true;
				return plain;
			}
		}
		return aware;
	}
	if (!complete)
		return std::string_view::npos;
	if (plain != std::string_view::npos && fallback)
		*fallback = true;
	return plain;
}

bool parse_xml_attr(std::string_view tag_attrs, std::string_view attr_name, std::string &out)
{
	size_t pos = 0u;
	while (pos < tag_attrs.size()) {
		while (pos < tag_attrs.size() && is_ws(tag_attrs[pos]))
			pos++;
		const size_t ks = pos;
		while (pos < tag_attrs.size() && tag_attrs[pos] != '=' && !is_ws(tag_attrs[pos]))
			pos++;
		const std::string_view key = tag_attrs.substr(ks, pos - ks);
		while (pos < tag_attrs.size() && is_ws(tag_attrs[pos]))
			pos++;
		if (pos >= tag_attrs.size() || tag_attrs[pos] != '=')
			break;
		pos++;
		while (pos < tag_attrs.size() && is_ws(tag_attrs[pos]))
			pos++;
		if (pos >= tag_attrs.size())
			break;
		std::string_view val;
		if (tag_attrs[pos] == '"' || tag_attrs[pos] == '\'') {
			const char q = tag_attrs[pos++];
			const size_t vs = pos;
			const size_t ve = tag_attrs.find(q, pos);
			if (ve == std::string_view::npos)
				return false;
			val = tag_attrs.substr(vs, ve - vs);
			pos = ve + 1u;
		} else {
			const size_t vs = pos;
			while (pos < tag_attrs.size() && !is_ws(tag_attrs[pos]))
				pos++;
			val = tag_attrs.substr(vs, pos - vs);
		}
		if (key == attr_name) {
			out.assign(val);
			return true;
		}
	}
	return false;
}

} /* namespace tool_call_detail */

using namespace tool_call_detail;

namespace
{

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
		for (std::string_view op :
		     {std::string_view("<parameter="), std::string_view("<function="),
		      std::string_view("<tool_call>")})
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
size_t xml_param_end(const std::string &body, size_t vs, bool json_typed, bool complete,
                     bool recover, bool *fallback)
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
		    !parse_ordered(trim_view(std::string_view(body).substr(vs, aware - vs)),
		                   scratch)) {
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

bool ToolCallStreamParser::parse_hermes(const std::string &body,
                                        std::vector<ParsedToolCall> &out_calls) const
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
	const JsonValue *ps = (props && props->is_object()) ? props->find(key) : nullptr;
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
	const ToolFunction *fn = find_tool(
		tools_,
		std::string(trim_view(std::string_view(body).substr(name_at, gt - name_at))));
	static constexpr std::string_view kOpen = "<parameter=";
	size_t cur = gt + 1u;
	for (;;) {
		const size_t p = body.find(kOpen, cur);
		if (p == std::string::npos || p >= pos)
			return false;
		const size_t kend = body.find('>', p + kOpen.size());
		if (kend == std::string::npos || kend >= pos)
			return true;
		const std::string key(trim_view(
			std::string_view(body).substr(p + kOpen.size(), kend - p - kOpen.size())));
		const bool json_typed = param_json_typed(fn, key);
		const size_t ve = xml_param_end(body, kend + 1u, json_typed, /*complete=*/false,
		                                !well_formed_, nullptr);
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

bool ToolCallStreamParser::glm_xml_inside_value(const std::string &body, size_t pos) const
{
	static constexpr std::string_view kKeyOpen = "<arg_key>", kKeyClose = "</arg_key>";
	static constexpr std::string_view kValOpen = "<arg_value>", kValClose = "</arg_value>";
	const std::string_view sv = body;
	size_t name_start = 0u;
	while (name_start < sv.size() && is_ws(sv[name_start]))
		name_start++;
	const size_t name_end = sv.find_first_of("\r\n<", name_start);
	const ToolFunction *fn =
		(name_end != std::string_view::npos && name_end > name_start)
			? find_tool(tools_, std::string(trim_view(
						    sv.substr(name_start, name_end - name_start))))
			: nullptr;
	size_t cur = (name_end == std::string_view::npos) ? sv.size() : name_end;
	while (cur < pos) {
		const size_t ko = sv.find(kKeyOpen, cur);
		if (ko == std::string_view::npos || ko >= pos)
			return false;
		const size_t kc = sv.find(kKeyClose, ko + kKeyOpen.size());
		if (kc == std::string_view::npos || kc >= pos)
			return true;
		const std::string key(
			trim_view(sv.substr(ko + kKeyOpen.size(), kc - (ko + kKeyOpen.size()))));
		const size_t vo = sv.find(kValOpen, kc + kKeyClose.size());
		if (vo == std::string_view::npos || vo >= pos)
			return false;
		const size_t vs = vo + kValOpen.size();
		if (vs > pos)
			return false;
		const size_t ve = xml_tagged_value_end(sv, vs, kValClose, param_json_typed(fn, key),
		                                       /*complete=*/false, nullptr);
		if (ve == std::string_view::npos || ve >= pos)
			return true;
		cur = ve + kValClose.size();
	}
	return false;
}

bool ToolCallStreamParser::minimax_inside_parameter(const std::string &body, size_t pos) const
{
	static constexpr std::string_view kInvOpen = "<invoke", kInvClose = "</invoke>";
	static constexpr std::string_view kParOpen = "<parameter", kParClose = "</parameter>";
	const std::string_view sv = body;
	size_t cur = 0u;
	while (cur < pos) {
		const size_t io = sv.find(kInvOpen, cur);
		if (io == std::string_view::npos || io >= pos)
			return false;
		const size_t igt = sv.find('>', io + kInvOpen.size());
		if (igt == std::string_view::npos || igt >= pos)
			return true;
		std::string name;
		(void)parse_xml_attr(sv.substr(io + kInvOpen.size(), igt - (io + kInvOpen.size())),
		                     "name", name);
		const ToolFunction *fn = name.empty() ? nullptr : find_tool(tools_, name);
		size_t pcur = igt + 1u;
		for (;;) {
			const size_t po = sv.find(kParOpen, pcur);
			const size_t ic = sv.find(kInvClose, pcur);
			if (ic != std::string_view::npos &&
			    (po == std::string_view::npos || ic < po)) {
				if (ic >= pos)
					return false;
				cur = ic + kInvClose.size();
				break;
			}
			if (po == std::string_view::npos || po >= pos)
				return false;
			const size_t pgt = sv.find('>', po + kParOpen.size());
			if (pgt == std::string_view::npos || pgt >= pos)
				return true;
			std::string key;
			(void)parse_xml_attr(
				sv.substr(po + kParOpen.size(), pgt - (po + kParOpen.size())),
				"name", key);
			const size_t vs = pgt + 1u;
			if (vs > pos)
				return false;
			const size_t ve =
				xml_tagged_value_end(sv, vs, kParClose, param_json_typed(fn, key),
			                             /*complete=*/false, nullptr);
			if (ve == std::string_view::npos || ve >= pos)
				return true;
			pcur = ve + kParClose.size();
		}
	}
	return false;
}

bool ToolCallStreamParser::parse_qwen_xml(const std::string &body,
                                          std::vector<ParsedToolCall> &out_calls, bool *clean) const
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
	const JsonValue *props =
		(proot && proot->is_object()) ? proot->find("properties") : nullptr;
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
		const std::string key(trim_view(
			std::string_view(body).substr(p + kOpen.size(), kend - p - kOpen.size())));
		const JsonValue *ps = (props && props->is_object()) ? props->find(key) : nullptr;
		const bool json_typed = xml_param_is_json_typed(compiler, ps);
		bool fallback = false;
		size_t vend = xml_param_end(body, kend + 1u, json_typed, /*complete=*/true,
		                            !well_formed_, &fallback);
		if (fallback && clean)
			*clean =
				false; /* a JSON value that never closed its string: the end is a guess */
		size_t next = vend == std::string::npos ? std::string::npos : vend + kClose.size();
		if (vend == std::string::npos) {
			/* Unterminated value (malformed output): it ends at the next parameter or the body end. */
			if (clean)
				*clean = false;
			/* Under a grammar a cut-off value can only continue: it runs to the end of the block. */
			vend = well_formed_ ? std::string::npos
			                    : xml_value_opener(body, kend + 1u, json_typed);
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

bool ToolCallStreamParser::parse_llama3(const std::string &body,
                                        std::vector<ParsedToolCall> &out_calls) const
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

bool ToolCallStreamParser::parse_glm_xml(const std::string &body,
                                         std::vector<ParsedToolCall> &out_calls, bool *clean) const
{
	if (clean)
		*clean = true;
	std::string_view sv = trim_view(body);
	if (sv.empty())
		return false;
	size_t name_end = sv.find_first_of("\r\n<");
	std::string name(
		trim_view(name_end == std::string_view::npos ? sv : sv.substr(0u, name_end)));
	if (name.empty() || name.find('>') != std::string::npos ||
	    name.find('<') != std::string::npos)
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
	size_t pos = (name_end == std::string_view::npos) ? sv.size() : name_end;
	static constexpr std::string_view kKeyOpen = "<arg_key>", kKeyClose = "</arg_key>";
	static constexpr std::string_view kValOpen = "<arg_value>", kValClose = "</arg_value>";

	while (pos < sv.size()) {
		const size_t ko = sv.find(kKeyOpen, pos);
		if (ko == std::string_view::npos)
			break;
		const size_t kc = sv.find(kKeyClose, ko + kKeyOpen.size());
		if (kc == std::string_view::npos)
			return false;
		const std::string key(
			trim_view(sv.substr(ko + kKeyOpen.size(), kc - (ko + kKeyOpen.size()))));
		if (key.empty())
			return false;
		const size_t vo = sv.find(kValOpen, kc + kKeyClose.size());
		if (vo == std::string_view::npos)
			return false;
		const size_t vs = vo + kValOpen.size();
		const bool json_typed = param_json_typed(fn, key);
		bool fb = false;
		size_t vc = xml_tagged_value_end(sv, vs, kValClose, json_typed,
		                                 /*complete=*/true, &fb);
		if (fb && clean)
			*clean = false;
		size_t next_pos = sv.size();
		if (vc == std::string_view::npos) {
			if (well_formed_)
				return false;
			if (clean)
				*clean = false;
			const size_t next_key = sv.find(kKeyOpen, vs);
			vc = (next_key == std::string_view::npos) ? sv.size() : next_key;
			next_pos = vc;
		} else {
			next_pos = vc + kValClose.size();
		}
		std::string raw(sv.substr(vs, vc - vs));
		if (!raw.empty() && raw.front() == '\n')
			raw.erase(0u, 1u);
		if (!raw.empty() && raw.back() == '\n')
			raw.pop_back();
		const JsonValue *ps = props ? props->find(key) : nullptr;
		args[key] = convert_xml_param(raw, ps, fn ? &compiler : nullptr);
		pos = next_pos;
	}
	out_calls.push_back(ParsedToolCall{std::move(name), dumps_compact(args)});
	return true;
}

} /* namespace cinder */
