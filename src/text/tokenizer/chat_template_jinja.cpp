/*
 * Cinder: text/tokenizer/chat_template_jinja.cpp
 */

#include "text/tokenizer/internal/tokenizer_internal.h"
#include "base/log.h"
#include <algorithm>
#include <cerrno>

namespace cinder
{
using namespace cinder::tok_detail;

std::string Tokenizer::format_chat_prompt(ArchKind arch, const std::string &user_prompt,
                                          const std::string &system_prompt) const
{
	if (compiled_template_.valid()) {
		std::vector<ChatMessage> msgs;
		if (!system_prompt.empty())
			msgs.push_back(ChatMessage{"system", system_prompt});
		msgs.push_back(ChatMessage{"user", user_prompt});
		std::vector<ChatSegment> segs;
		std::string rerr;
		if (render_messages_jinja(msgs, true, true, nullptr, nullptr, segs, &rerr) == 0) {
			std::string joined;
			for (const ChatSegment &s : segs) {
				if (s.token >= 0 && static_cast<size_t>(s.token) < vocab_.size())
					joined += vocab_[static_cast<size_t>(s.token)];
				else
					joined += s.text;
			}
			return joined;
		}
	}
	switch (arch) {
	case ArchKind::Qwen2:
	case ArchKind::Qwen3:
	case ArchKind::Qwen35:
	case ArchKind::Qwen35Moe:
	case ArchKind::Qwen4Exp: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|im_start|>system\n";
			out += system_prompt;
			out += "<|im_end|>\n";
		}
		out += "<|im_start|>user\n";
		out += user_prompt;
		out += "<|im_end|>\n<|im_start|>assistant\n";
		return out;
	}
	case ArchKind::Llama4: {
		if (token_to_id_.find("<|header_start|>") != token_to_id_.end() &&
		    token_to_id_.find("<|header_end|>") != token_to_id_.end() &&
		    token_to_id_.find("<|eot|>") != token_to_id_.end()) {
			std::string out =
				(token_to_id_.find("<|begin_of_text|>") != token_to_id_.end())
					? "<|begin_of_text|>"
					: "";
			if (!system_prompt.empty()) {
				out += "<|header_start|>system<|header_end|>\n\n";
				out += system_prompt;
				out += "<|eot|>";
			}
			out += "<|header_start|>user<|header_end|>\n\n";
			out += user_prompt;
			out += "<|eot|><|header_start|>assistant<|header_end|>\n\n";
			return out;
		}
		[[fallthrough]];
	}
	case ArchKind::Llama: {
		if (token_to_id_.find("<|begin_of_text|>") != token_to_id_.end() &&
		    token_to_id_.find("<|start_header_id|>") != token_to_id_.end()) {
			std::string out = "<|begin_of_text|>";
			if (!system_prompt.empty()) {
				out += "<|start_header_id|>system<|end_header_id|>\n\n";
				out += system_prompt;
				out += "<|eot_id|>";
			}
			out += "<|start_header_id|>user<|end_header_id|>\n\n";
			out += user_prompt;
			out += "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
			return out;
		}
		return user_prompt;
	}
	case ArchKind::Mistral: {
		std::string out = "[INST] ";
		if (!system_prompt.empty()) {
			out += system_prompt;
			out += "\n\n";
		}
		out += user_prompt;
		out += " [/INST]";
		return out;
	}
	case ArchKind::Inkling2Loop: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|message_system|><|content_text|>";
			out += system_prompt;
			out += "<|end_message|>";
		}
		out += "<|message_system|><|content_text|>Thinking effort level: "
		       "0.9<|end_message|>";
		out += "<|message_user|><|content_text|>";
		out += user_prompt;
		out += "<|end_message|>";
		return out;
	}
	case ArchKind::DeepSeekMla:
	case ArchKind::Glm5Next:
	case ArchKind::Bert:
	case ArchKind::ModernBert:
	case ArchKind::Gemma3:
	case ArchKind::NemotronH:
	case ArchKind::Lfm2:
	case ArchKind::GraniteHybrid:
	case ArchKind::Bamba:
		/*
		 * DeepSeek-V3, GLM-4.7, GLM-5.3 and Kimi-K2 ship different chat templates under
		 * their architectures: callers render the checkpoint's own template, the raw
		 * prompt is the neutral default.
		 */
		break;
	case ArchKind::Gemma:
	case ArchKind::Gemma3n: {
		std::string out = "<start_of_turn>user\n";
		if (!system_prompt.empty()) {
			out += system_prompt;
			out += "\n\n";
		}
		out += user_prompt;
		out += "<end_of_turn>\n<start_of_turn>model\n";
		return out;
	}
	case ArchKind::Gemma4: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|turn>system\n";
			out += system_prompt;
			out += "<turn|>\n";
		}
		out += "<|turn>user\n";
		out += user_prompt;
		out += "<turn|>\n<|turn>model\n";
		return out;
	}
	case ArchKind::Phi3: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|system|>\n";
			out += system_prompt;
			out += "<|end|>\n";
		}
		out += "<|user|>\n";
		out += user_prompt;
		out += "<|end|>\n<|assistant|>\n";
		return out;
	}
	case ArchKind::GptOss: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|start|>system<|message|>";
			out += system_prompt;
			out += "<|end|>";
		}
		out += "<|start|>user<|message|>";
		out += user_prompt;
		out += "<|end|><|start|>assistant";
		return out;
	}
	case ArchKind::MiniMaxM2:
		return user_prompt;
	case ArchKind::Cohere: {
		std::string out;
		if (!system_prompt.empty()) {
			out += "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>";
			out += system_prompt;
			out += "<|END_OF_TURN_TOKEN|>";
		}
		out += "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>";
		out += user_prompt;
		out += "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
		return out;
	}
	case ArchKind::Whisper:
	case ArchKind::Parakeet:
	case ArchKind::Qwen3Tts:
	case ArchKind::Kokoro:
	case ArchKind::OrpheusTts:
		return user_prompt;
	}
	return user_prompt;
}

int Tokenizer::render_messages_jinja(const std::vector<ChatMessage> &messages,
                                     bool add_generation_prompt, bool enable_thinking,
                                     const JsonValue *tools, const JsonValue *extra_kwargs,
                                     std::vector<ChatSegment> &out, std::string *err,
                                     bool *out_raised) const
{
	JinjaContext ctx;
	ctx.add_generation_prompt = add_generation_prompt;
	ctx.enable_thinking = enable_thinking;
	if (bos_id_ >= 0 && static_cast<size_t>(bos_id_) < vocab_.size())
		ctx.bos_token = vocab_[static_cast<size_t>(bos_id_)];
	if (eos_id_ >= 0 && static_cast<size_t>(eos_id_) < vocab_.size())
		ctx.eos_token = vocab_[static_cast<size_t>(eos_id_)];

	ctx.messages = JsonValue::make_array();
	for (const ChatMessage &m : messages) {
		JsonValue jm = JsonValue::make_object();
		jm["role"] = m.role.empty() ? std::string("user") : m.role;
		if (!m.parts.empty()) {
			JsonValue arr = JsonValue::make_array();
			for (const ChatContentPart &p : m.parts) {
				JsonValue o = JsonValue::make_object();
				if (p.kind == ChatContentPart::Kind::Image) {
					o["type"] = std::string("image");
				} else if (p.kind == ChatContentPart::Kind::Video) {
					o["type"] = std::string("video");
				} else if (p.kind == ChatContentPart::Kind::Audio) {
					o["type"] = std::string("audio");
				} else {
					o["type"] = std::string("text");
					o["text"] = p.text;
				}
				arr.push_back(std::move(o));
			}
			jm["content"] = std::move(arr);
		} else if (m.content.empty() && !m.tool_calls.empty())
			jm["content"] = JsonValue(nullptr);
		else
			jm["content"] = m.content;
		if (!m.reasoning_content.empty())
			jm["reasoning_content"] = m.reasoning_content;
		if (!m.name.empty())
			jm["name"] = m.name;
		if (!m.tool_call_id.empty())
			jm["tool_call_id"] = m.tool_call_id;
		if (!m.tool_calls.empty()) {
			JsonValue tcs = JsonValue::make_array();
			for (const ChatToolCall &c : m.tool_calls) {
				JsonValue fn = JsonValue::make_object();
				fn["name"] = c.name;
				JsonValue parsed_args;
				JsonParseOptions po;
				po.preserve_key_order = true;
				if (json_parse(c.arguments, parsed_args, nullptr, po) == 0 &&
				    parsed_args.is_object())
					fn["arguments"] = std::move(parsed_args);
				else
					fn["arguments"] = c.arguments;
				JsonValue tc = JsonValue::make_object();
				tc["id"] = c.id;
				tc["type"] = "function";
				tc["function"] = std::move(fn);
				tcs.push_back(std::move(tc));
			}
			jm["tool_calls"] = std::move(tcs);
		}
		ctx.messages.push_back(std::move(jm));
	}

	if (tools && tools->is_array() && !tools->as_array().empty())
		ctx.tools = *tools;
	if (extra_kwargs && extra_kwargs->is_object())
		ctx.extra_kwargs = *extra_kwargs;

	bool raised = false;
	int rc = compiled_template_.render(ctx, out, err, &raised);
	if (out_raised)
		*out_raised = raised;
	if (rc != 0)
		return rc;

	/* BOS deduplication: prepend bos_id_ once when add_bos_default_ is active and template omitted bos_token.
	 * Only trusted (special == true) segments or bos_id_ can satisfy the leading BOS check. */
	if (add_bos_default_ && bos_id_ >= 0 && static_cast<size_t>(bos_id_) < vocab_.size()) {
		const std::string &bos_tok = vocab_[static_cast<size_t>(bos_id_)];
		std::string prefix;
		for (const ChatSegment &s : out) {
			if (s.token == bos_id_) {
				prefix = bos_tok;
				break;
			}
			if (s.token >= 0)
				break;
			if (!s.special) {
				if (!s.text.empty())
					break;
				continue;
			}
			prefix += s.text;
			if (prefix.size() >= bos_tok.size())
				break;
		}
		if (bos_tok.empty() || prefix.size() < bos_tok.size() ||
		    prefix.compare(0u, bos_tok.size(), bos_tok) != 0) {
			out.insert(out.begin(), ChatSegment{std::string(), true, bos_id_});
		}
	}
	return 0;
}

std::vector<ChatSegment>
Tokenizer::render_messages(ArchKind arch, const std::vector<ChatMessage> &messages,
                           bool add_generation_prompt, bool enable_thinking, const JsonValue *tools,
                           size_t *out_system_prefix_segments, const JsonValue *extra_kwargs) const
{
	if (out_system_prefix_segments)
		*out_system_prefix_segments = 0u;
	if (compiled_template_.valid()) {
		std::vector<ChatSegment> out;
		std::string rerr;
		if (render_messages_jinja(messages, add_generation_prompt, enable_thinking, tools,
		                          extra_kwargs, out, &rerr) == 0) {
			return out;
		}
		if (template_source_ == ChatTemplateSource::Embedded && runtime_fallback_warned_ &&
		    !runtime_fallback_warned_->exchange(true, std::memory_order_relaxed)) {
			CINDER_LOG_WARN("tokenizer",
			                "embedded chat_template runtime error (%s); falling back "
			                "to built-in renderer",
			                rerr.c_str());
		}
	}
	return render_messages_builtin(arch, messages, add_generation_prompt, enable_thinking,
	                               tools, out_system_prefix_segments);
}

void Tokenizer::encode_segments(const std::vector<ChatSegment> &segs, size_t sys_segments,
                                std::vector<int32_t> &out_ids, uint32_t *out_system_prefix_len,
                                std::vector<size_t> *out_special_boundaries) const
{
	out_ids.clear();
	if (out_system_prefix_len)
		*out_system_prefix_len = 0u;
	if (out_special_boundaries)
		out_special_boundaries->clear();

	/*
	 * Plain text is encoded in maximal runs between special tokens, so BPE pre-tokenization sees the
	 * same text encode() sees for the joined prompt. Adjacent trusted segments are scanned for
	 * special/added tokens as one text; client text joins the pending run but is never scanned.
	 */
	std::string trusted;
	std::string run;
	auto flush_run = [&]() {
		if (run.empty())
			return;
		const std::vector<int32_t> part = encode(run, false, false);
		out_ids.insert(out_ids.end(), part.begin(), part.end());
		run.clear();
	};
	auto flush_trusted = [&]() {
		size_t start = 0;
		for (size_t p = 0; p < trusted.size();) {
			int32_t id = -1;
			const size_t n = match_special(trusted, p, id);
			if (n == 0u) {
				p++;
				continue;
			}
			run.append(trusted, start, p - start);
			flush_run();
			out_ids.push_back(id);
			if (out_special_boundaries)
				out_special_boundaries->push_back(out_ids.size());
			p += n;
			start = p;
		}
		run.append(trusted, start, std::string::npos);
		trusted.clear();
	};

	for (size_t i = 0; i < segs.size(); i++) {
		const ChatSegment &s = segs[i];
		if (i == sys_segments && sys_segments > 0u) {
			/* The system prefix always ends on a run boundary so a PrefixCache checkpoint there stays valid. */
			flush_trusted();
			flush_run();
			if (out_system_prefix_len)
				*out_system_prefix_len = static_cast<uint32_t>(out_ids.size());
		}
		if (s.token >= 0) {
			flush_trusted();
			flush_run();
			out_ids.push_back(s.token);
			if (out_special_boundaries)
				out_special_boundaries->push_back(out_ids.size());
		} else if (s.special) {
			trusted += s.text;
		} else {
			flush_trusted();
			run += s.text;
		}
	}
	flush_trusted();
	flush_run();
	if (sys_segments > 0u && sys_segments == segs.size() && out_system_prefix_len)
		*out_system_prefix_len = static_cast<uint32_t>(out_ids.size());
}

int Tokenizer::format_messages(ArchKind arch, const std::vector<ChatMessage> &messages,
                               bool add_generation_prompt, bool enable_thinking,
                               std::vector<int32_t> &out_ids, uint32_t *out_system_prefix_len,
                               const JsonValue *tools, const JsonValue *extra_kwargs,
                               std::string *err) const
{
	out_ids.clear();
	if (out_system_prefix_len)
		*out_system_prefix_len = 0u;

	if (compiled_template_.valid()) {
		std::vector<ChatSegment> segs;
		std::string rerr;
		bool raised = false;
		int rc = render_messages_jinja(messages, add_generation_prompt, enable_thinking,
		                               tools, extra_kwargs, segs, &rerr, &raised);
		if (rc == 0) {
			std::vector<size_t> boundaries;
			encode_segments(segs, 0u, out_ids, nullptr,
			                out_system_prefix_len ? &boundaries : nullptr);
			if (out_system_prefix_len) {
				size_t sys_end = 0u;
				while (sys_end < messages.size() &&
				       messages[sys_end].role == "system")
					sys_end++;
				const bool has_tools =
					tools && tools->is_array() && !tools->as_array().empty();
				if (sys_end == messages.size() && !add_generation_prompt &&
				    (sys_end > 0u || has_tools)) {
					*out_system_prefix_len =
						static_cast<uint32_t>(out_ids.size());
				} else if (sys_end > 0u || has_tools) {
					std::vector<ChatMessage> probe_msgs(
						messages.begin(),
						messages.begin() + static_cast<ptrdiff_t>(sys_end));
					std::string sentinel = "\x01__cinder_prefix_probe_A__\x01";
					if (sys_end < messages.size() &&
					    messages[sys_end].content.rfind(sentinel, 0u) == 0u) {
						sentinel = "\x01__cinder_prefix_probe_B__\x01";
					}
					probe_msgs.push_back(
						ChatMessage{"user", std::move(sentinel)});
					std::vector<ChatSegment> probe_segs;
					if (render_messages_jinja(
						    probe_msgs, false, enable_thinking, tools,
						    extra_kwargs, probe_segs, nullptr) == 0) {
						std::vector<int32_t> probe_ids;
						encode_segments(probe_segs, 0u, probe_ids, nullptr,
						                nullptr);
						size_t lcp = 0u;
						const size_t n =
							std::min(out_ids.size(), probe_ids.size());
						while (lcp < n && out_ids[lcp] == probe_ids[lcp])
							lcp++;
						/* Clamp down to nearest special-token boundary <= lcp. */
						size_t clamped = 0u;
						for (size_t b : boundaries) {
							if (b <= lcp)
								clamped = b;
							else
								break;
						}
						*out_system_prefix_len =
							static_cast<uint32_t>(clamped);
					}
				}
			}
			return 0;
		}
		if (template_source_ == ChatTemplateSource::File || raised || rc == -E2BIG) {
			if (err)
				*err = rerr;
			return rc;
		}
		if (runtime_fallback_warned_ &&
		    !runtime_fallback_warned_->exchange(true, std::memory_order_relaxed)) {
			CINDER_LOG_WARN("tokenizer",
			                "embedded chat_template runtime error (%s); falling back "
			                "to built-in renderer",
			                rerr.c_str());
		}
	}

	size_t sys_segments = 0u;
	const std::vector<ChatSegment> segs = render_messages_builtin(
		arch, messages, add_generation_prompt, enable_thinking, tools, &sys_segments);
	encode_segments(segs, sys_segments, out_ids, out_system_prefix_len, nullptr);
	return 0;
}

} /* namespace cinder */
