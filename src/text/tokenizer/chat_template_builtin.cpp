/*
 * Cinder: text/tokenizer/chat_template_builtin.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"

namespace cinder
{
using namespace cinder::tok_detail;

std::vector<ChatSegment>
Tokenizer::render_messages_builtin(ArchKind arch, const std::vector<ChatMessage> &messages,
                                   bool add_generation_prompt, bool enable_thinking,
                                   const JsonValue *tools, size_t *out_system_prefix_segments) const
{
	std::vector<ChatSegment> out;
	if (out_system_prefix_segments)
		*out_system_prefix_segments = 0u;

	const bool is_qwen =
		(arch == ArchKind::Qwen2 || arch == ArchKind::Qwen3 || arch == ArchKind::Qwen35 ||
	         arch == ArchKind::Qwen35Moe || arch == ArchKind::Qwen4Exp);
	const bool is_qwen_thinking_arch =
		(arch == ArchKind::Qwen3 || arch == ArchKind::Qwen35 ||
	         arch == ArchKind::Qwen35Moe || arch == ArchKind::Qwen4Exp);
	const bool has_llama4_tokens =
		(has_special_token("<|header_start|>") && has_special_token("<|header_end|>") &&
	         has_special_token("<|eot|>"));
	const bool is_llama4 = (arch == ArchKind::Llama4 && has_llama4_tokens);
	const bool is_llama3 = ((arch == ArchKind::Llama || arch == ArchKind::OrpheusTts ||
	                         (arch == ArchKind::Llama4 && !is_llama4)) &&
	                        has_llama3_chat_tokens());
	const bool is_phi3 = (arch == ArchKind::Phi3);
	const bool is_gptoss = (arch == ArchKind::GptOss);
	const bool is_cohere = (arch == ArchKind::Cohere);
	const bool has_gemma3n_tokens =
		(has_special_token("<start_of_turn>") && has_special_token("<end_of_turn>"));
	const bool is_gemma3n = (arch == ArchKind::Gemma3n && has_gemma3n_tokens);
	const bool has_gemma4_tokens =
		(has_special_token("<|turn>") && has_special_token("<turn|>"));
	const bool is_gemma4 = (arch == ArchKind::Gemma4 && has_gemma4_tokens);
	const ToolCallFormat fmt = tool_call_format_for(arch, is_llama3);
	const bool has_tools = tools && tools->is_array() && !tools->as_array().empty() &&
	                       fmt != ToolCallFormat::None;

	auto lit = [&](std::string s) { out.push_back(ChatSegment{std::move(s), true, -1}); };
	auto usr = [&](std::string s) {
		if (!s.empty())
			out.push_back(ChatSegment{std::move(s), false, -1});
	};

	if (arch == ArchKind::Inkling2Loop) {
		render_inkling2(messages, enable_thinking, has_tools ? tools : nullptr, out,
		                out_system_prefix_segments);
		return out;
	}

	/* Multimodal parts: text as client text, images as the family's canonical marker. */
	auto image_marker = [&]() -> std::string {
		if (has_special_token("<|vision_start|>") && has_special_token("<|image_pad|>") &&
		    has_special_token("<|vision_end|>"))
			return "<|vision_start|><|image_pad|><|vision_end|>";
		if (has_special_token("[IMG]"))
			return "[IMG]";
		if (has_special_token("<|image>") && has_special_token("<|image|>") &&
		    has_special_token("<image|>"))
			return "<|image><|image|><image|>";
		if (has_special_token("<|image|>"))
			return "<|image|>";
		if (has_special_token("<start_of_image>") &&
		    has_special_token("<image_soft_token>") && has_special_token("<end_of_image>"))
			return "<start_of_image><image_soft_token><end_of_image>";
		if (has_special_token("<image>"))
			return "<image>";
		return std::string();
	};
	auto video_marker = [&]() -> std::string {
		if (has_special_token("<|vision_start|>") && has_special_token("<|video_pad|>") &&
		    has_special_token("<|vision_end|>"))
			return "<|vision_start|><|video_pad|><|vision_end|>";
		if (has_special_token("<|video_pad|>"))
			return "<|video_pad|>";
		return image_marker();
	};
	auto audio_marker = [&]() -> std::string {
		if (has_special_token("<|audio_bos|>") && has_special_token("<|AUDIO|>") &&
		    has_special_token("<|audio_eos|>"))
			return "<|audio_bos|><|AUDIO|><|audio_eos|>";
		if (has_special_token("<|audio_start|>") && has_special_token("<|audio|>") &&
		    has_special_token("<|audio_end|>"))
			return "<|audio_start|><|audio|><|audio_end|>";
		if (has_special_token("<start_of_audio>") && has_special_token("<end_of_audio>")) {
			if (has_special_token("<|audio|>"))
				return "<start_of_audio><|audio|><end_of_audio>";
			return "<start_of_audio>";
		}
		if (has_special_token("<|audio|>"))
			return "<|audio|>";
		if (has_special_token("<|AUDIO|>"))
			return "<|AUDIO|>";
		if (has_special_token("<|audio_pad|>"))
			return "<|audio_pad|>";
		return "<|audio|>";
	};
	auto emit_content = [&](const ChatMessage &m) {
		if (m.parts.empty()) {
			usr(m.content);
			return;
		}
		for (const ChatContentPart &p : m.parts) {
			if (p.kind == ChatContentPart::Kind::Image)
				lit(image_marker());
			else if (p.kind == ChatContentPart::Kind::Video)
				lit(video_marker());
			else if (p.kind == ChatContentPart::Kind::Audio)
				lit(audio_marker());
			else
				usr(p.text);
		}
	};

	auto append_msg = [&](const ChatMessage &m) {
		const std::string role = m.role.empty() ? "user" : m.role;
		if (is_qwen) {
			lit("<|im_start|>");
			usr(role + "\n");
			emit_content(m);
			lit("<|im_end|>\n");
		} else if (is_llama4) {
			lit("<|header_start|>");
			usr(role);
			lit("<|header_end|>\n\n");
			emit_content(m);
			lit("<|eot|>");
		} else if (is_llama3) {
			lit("<|start_header_id|>");
			usr(role);
			lit("<|end_header_id|>\n\n");
			emit_content(m);
			lit("<|eot_id|>");
		} else if (is_phi3) {
			lit("<|" + role + "|>\n");
			emit_content(m);
			lit("<|end|>\n");
		} else if (is_gptoss) {
			lit("<|start|>");
			usr(role);
			lit("<|message|>");
			emit_content(m);
			lit("<|end|>");
		} else if (is_gemma3n) {
			const std::string g_role = (role == "assistant")
			                                   ? "model"
			                                   : (role == "system" ? "user" : role);
			lit("<start_of_turn>");
			usr(g_role + "\n");
			emit_content(m);
			lit("<end_of_turn>\n");
		} else if (is_gemma4) {
			const std::string g_role = (role == "assistant") ? "model" : role;
			lit("<|turn>");
			usr(g_role + "\n");
			emit_content(m);
			lit("<turn|>\n");
		} else if (is_cohere) {
			const char *role_tok = "<|USER_TOKEN|>";
			if (role == "system")
				role_tok = "<|SYSTEM_TOKEN|>";
			else if (role == "assistant" || role == "chatbot")
				role_tok = "<|CHATBOT_TOKEN|>";
			lit(std::string("<|START_OF_TURN_TOKEN|>") + role_tok);
			emit_content(m);
			lit("<|END_OF_TURN_TOKEN|>");
		} else if (!m.parts.empty()) {
			if (!m.role.empty())
				usr(m.role + ": ");
			emit_content(m);
			usr("\n");
		} else {
			std::string plain;
			if (!m.role.empty()) {
				plain += m.role;
				plain += ": ";
			}
			plain += m.content;
			plain += "\n";
			usr(plain);
		}
	};

	/* Assistant turn in the Qwen templates: reasoning wrapping after the last user query + tool calls. */
	auto append_qwen_assistant = [&](const ChatMessage &m, bool after_last_query,
	                                 bool is_last) {
		std::string content = m.content;
		std::string reasoning = m.reasoning_content;
		/* Only the thinking templates split </think> history; Qwen2.5 renders content as-is. */
		if (is_qwen_thinking_arch && reasoning.empty()) {
			const size_t e = content.find("</think>");
			if (e != std::string::npos) {
				std::string before = content.substr(0, e);
				const size_t s = before.rfind("<think>");
				reasoning = strip_char(
					s == std::string::npos ? before : before.substr(s + 7u),
					'\n', true, true);
				content = strip_char(std::string_view(content).substr(e + 8u), '\n',
				                     true, false);
			}
		}
		bool wrap = false;
		if (fmt == ToolCallFormat::QwenXml) {
			content = trim_copy(content);
			reasoning = trim_copy(reasoning);
			wrap = after_last_query;
		} else if (is_qwen_thinking_arch) {
			reasoning = strip_char(reasoning, '\n', true, true);
			wrap = after_last_query && (is_last || !reasoning.empty());
			if (wrap)
				content = strip_char(content, '\n', true, false);
		}
		lit("<|im_start|>");
		usr("assistant\n");
		if (wrap) {
			lit("<think>\n");
			usr(reasoning);
			lit("\n</think>\n\n");
		}
		usr(content);
		if (!m.tool_calls.empty()) {
			const bool nonempty = (fmt == ToolCallFormat::QwenXml)
			                              ? !trim_copy(content).empty()
			                              : !content.empty();
			append_assistant_tool_calls(fmt, m.tool_calls, nonempty,
			                            qwen_xml_json_scalars_, out);
		}
		lit("<|im_end|>\n");
	};

	if (is_llama3 || (is_llama4 && has_special_token("<|begin_of_text|>")))
		lit("<|begin_of_text|>");
	else if (add_bos_default_ && bos_id_ >= 0)
		out.push_back(ChatSegment{std::string(), true, bos_id_});

	size_t sys_end = 0;
	while (sys_end < messages.size() && messages[sys_end].role == "system")
		sys_end++;

	size_t first = sys_end;
	if (has_tools && is_qwen) {
		/* The Qwen templates fold only messages[0] into the tools turn; later system messages stay separate turns. */
		lit("<|im_start|>");
		usr("system\n");
		append_tools_system_body(fmt, *tools, sys_end > 0u ? &messages[0].content : nullptr,
		                         arch == ArchKind::Qwen2, out);
		lit("<|im_end|>\n");
		for (size_t i = 1; i < sys_end; i++)
			append_msg(messages[i]);
	} else if (has_tools && is_llama3) {
		lit("<|start_header_id|>");
		usr("system");
		lit("<|end_header_id|>\n\n");
		lit("Environment: ipython\nCutting Knowledge Date: December 2023\nToday Date: 26 "
		    "Jul 2024\n\n");
		if (sys_end > 0u)
			usr(trim_copy(messages[0].content));
		lit("<|eot_id|>");
		first = sys_end > 0u ? 1u : 0u;
		for (size_t i = first; i < sys_end; i++)
			append_msg(messages[i]);
		first = sys_end;
	} else if (is_gemma3n && sys_end > 0u) {
		/* Gemma 3n has no system turn role; fold leading system text (+ "\n\n") into the
		 * first non-system turn (or a standalone user turn if only system messages exist). */
		std::string sys_text;
		for (size_t i = 0; i < sys_end; i++) {
			std::string piece = messages[i].content;
			if (piece.empty() && !messages[i].parts.empty()) {
				for (const ChatContentPart &p : messages[i].parts) {
					if (p.kind == ChatContentPart::Kind::Text)
						piece += p.text;
				}
			}
			if (piece.empty())
				continue;
			if (!sys_text.empty())
				sys_text += "\n\n";
			sys_text += piece;
		}
		if (first < messages.size()) {
			const ChatMessage &m = messages[first];
			const std::string role = m.role.empty() ? "user" : m.role;
			const std::string g_role = (role == "assistant")
			                                   ? "model"
			                                   : (role == "system" ? "user" : role);
			lit("<start_of_turn>");
			usr(g_role + "\n");
			if (!sys_text.empty())
				usr(sys_text + "\n\n");
			if (out_system_prefix_segments)
				*out_system_prefix_segments = out.size();
			emit_content(m);
			lit("<end_of_turn>\n");
			first++;
		} else if (!sys_text.empty()) {
			lit("<start_of_turn>");
			usr("user\n");
			usr(sys_text);
			lit("<end_of_turn>\n");
			if (out_system_prefix_segments)
				*out_system_prefix_segments = out.size();
		}
	} else {
		for (size_t i = 0; i < sys_end; i++)
			append_msg(messages[i]);
	}
	if (!is_gemma3n && (sys_end > 0u || has_tools) && out_system_prefix_segments)
		*out_system_prefix_segments = out.size();

	if (has_tools && is_llama3 && first < messages.size()) {
		lit("<|start_header_id|>");
		usr("user");
		lit("<|end_header_id|>\n\n");
		append_llama3_tools_user_prefix(*tools, out);
		usr(trim_copy(messages[first].content));
		lit("<|eot_id|>");
		first++;
	}

	/* Qwen templates: index of the last real user query (tool responses do not count). */
	size_t last_query = 0u;
	bool have_query = false;
	for (size_t i = messages.size(); i-- > 0;) {
		if (messages[i].role != "user")
			continue;
		const std::string c = trim_copy(messages[i].content);
		if (c.rfind("<tool_response>", 0) == 0 && c.size() >= 16u &&
		    c.compare(c.size() - 16u, 16u, "</tool_response>") == 0)
			continue;
		last_query = i;
		have_query = true;
		break;
	}

	for (size_t i = first; i < messages.size(); i++) {
		const ChatMessage &m = messages[i];
		const bool is_last = (i + 1u == messages.size());
		if (is_qwen && m.role == "assistant") {
			append_qwen_assistant(m, have_query && i > last_query, is_last);
		} else if (is_qwen && m.role == "tool") {
			if (i == first || messages[i - 1u].role != "tool") {
				lit("<|im_start|>");
				usr("user");
			}
			lit("\n<tool_response>\n");
			usr(fmt == ToolCallFormat::QwenXml ? trim_copy(m.content) : m.content);
			lit("\n</tool_response>");
			if (is_last || messages[i + 1u].role != "tool")
				lit("<|im_end|>\n");
		} else if (is_llama3 && m.role == "assistant" && !m.tool_calls.empty()) {
			lit("<|start_header_id|>");
			usr("assistant");
			lit("<|end_header_id|>\n\n");
			append_assistant_tool_calls(fmt, m.tool_calls, false, false, out);
			lit("<|eot_id|>");
		} else if (is_llama3 && (m.role == "tool" || m.role == "ipython")) {
			lit("<|start_header_id|>");
			usr("ipython");
			lit("<|end_header_id|>\n\n");
			/* Llama 3.1 template quirk: string content counts as iterable and is rendered via tojson. */
			usr(dumps(JsonValue(m.content)));
			lit("<|eot_id|>");
		} else {
			append_msg(m);
		}
	}

	if (add_generation_prompt) {
		if (is_qwen) {
			lit("<|im_start|>assistant\n");
			if (is_qwen_thinking_arch && !enable_thinking)
				lit("<think>\n\n</think>\n\n");
		} else if (is_llama4) {
			lit("<|header_start|>assistant<|header_end|>\n\n");
		} else if (is_llama3) {
			lit("<|start_header_id|>assistant<|end_header_id|>\n\n");
		} else if (is_phi3) {
			lit("<|assistant|>\n");
		} else if (is_gptoss) {
			lit("<|start|>assistant");
		} else if (is_gemma3n) {
			lit("<start_of_turn>model\n");
		} else if (is_gemma4) {
			lit("<|turn>model\n");
		} else if (is_cohere) {
			lit("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
		}
	}
	return out;
}

} /* namespace cinder */
