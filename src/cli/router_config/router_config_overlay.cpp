/*
 * Cinder CLI: src/cli/router_config/router_config_overlay.cpp
 *
 * Dialect-specific `<model>:<profile>` request overlays (OpenAI, Anthropic,
 * Responses, and Ollama) for `cinder serve --router`.
 */

#include "cli/cinder_router_config.h"
#include "base/json.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace cinder::cli {
namespace {

bool absent(const JsonValue &obj, const char *key)
{
	const JsonValue *v = obj.find(key);
	return !v || v->is_null();
}

JsonValue text_part(const std::string &text)
{
	JsonValue part = JsonValue::make_object();
	part["type"]   = "text";
	part["text"]   = text;
	return part;
}

std::string with_prompt(const std::string &prompt, const std::string &existing)
{
	return existing.empty() ? prompt : prompt + "\n\n" + existing;
}

void prepend_openai_system(JsonValue &body, const std::string &prompt)
{
	auto &obj = body.as_object();
	auto  it  = obj.find("messages");
	if (it == obj.end() || !it->second.is_array())
		return;
	JsonValue::Array &msgs = it->second.as_array();

	if (!msgs.empty() && msgs.front().is_object()) {
		JsonValue       &first = msgs.front();
		const JsonValue *role  = first.find("role");
		if (role && role->is_string() && (role->as_string() == "system" || role->as_string() == "developer")) {
			const JsonValue *content = first.find("content");
			if (content && content->is_string()) {
				const std::string merged = with_prompt(prompt, content->as_string());
				first["content"]         = merged;
			} else if (content && content->is_array()) {
				first["content"].as_array().insert(first["content"].as_array().begin(),
								   text_part(prompt + "\n\n"));
			} else {
				first["content"] = prompt;
			}
			return;
		}
	}
	JsonValue sys = JsonValue::make_object();
	sys["role"]    = "system";
	sys["content"] = prompt;
	msgs.insert(msgs.begin(), std::move(sys));
}

void prepend_anthropic_system(JsonValue &body, const std::string &prompt)
{
	const JsonValue *sys = body.find("system");
	if (!sys || sys->is_null()) {
		body["system"] = prompt;
	} else if (sys->is_string()) {
		const std::string merged = with_prompt(prompt, sys->as_string());
		body["system"]           = merged;
	} else if (sys->is_array()) {
		auto &arr = body["system"].as_array();
		arr.insert(arr.begin(), text_part(prompt + "\n\n"));
	}
}

void prepend_responses_instructions(JsonValue &body, const std::string &prompt)
{
	const JsonValue *ins = body.find("instructions");
	if (!ins || ins->is_null()) {
		body["instructions"] = prompt;
	} else if (ins->is_string()) {
		const std::string merged = with_prompt(prompt, ins->as_string());
		body["instructions"]     = merged;
	}
}

/* cinder-serve turns thinking off for reasoning.effort "none" and on for any other effort;
 * "medium" is the API's default level. */
void set_reasoning_effort_str(JsonValue &body, const std::string &effort)
{
	const JsonValue *reasoning = body.find("reasoning");
	if (!reasoning || reasoning->is_null()) {
		JsonValue r       = JsonValue::make_object();
		r["effort"]       = effort;
		body["reasoning"] = std::move(r);
	} else if (reasoning->is_object() && absent(*reasoning, "effort")) {
		body["reasoning"]["effort"] = effort;
	}
}

int32_t effort_tier_budget(std::string_view effort)
{
	if (effort == "minimal")
		return 256;
	if (effort == "low")
		return 1024;
	if (effort == "medium")
		return 4096;
	if (effort == "high")
		return 16384;
	return -1;
}

void prepend_ollama_generate_system(JsonValue &body, const std::string &prompt)
{
	const JsonValue *raw = body.find("raw");
	if (raw && raw->is_bool() && raw->as_bool(false))
		return;
	const JsonValue *sys = body.find("system");
	if (!sys || sys->is_null()) {
		body["system"] = prompt;
	} else if (sys->is_string()) {
		const std::string merged = with_prompt(prompt, sys->as_string());
		body["system"] = merged;
	}
}

void apply_ollama_overlay(const RouterProfile &profile, bool is_generate, JsonValue &body)
{
	const bool has_any_option = profile.temperature || profile.top_p || profile.top_k ||
	                            profile.min_p || profile.typical_p || profile.repeat_penalty ||
	                            profile.repeat_last_n || profile.presence_penalty ||
	                            profile.frequency_penalty || profile.max_tokens;
	if (has_any_option) {
		const JsonValue *opts = body.find("options");
		if (!opts || opts->is_null()) {
			body["options"] = JsonValue::make_object();
			opts = body.find("options");
		}
		if (opts && opts->is_object()) {
			JsonValue &o = body["options"];
			if (profile.temperature && absent(o, "temperature"))
				o["temperature"] = *profile.temperature;
			if (profile.top_p && absent(o, "top_p"))
				o["top_p"] = std::max(*profile.top_p, 0.01);
			if (profile.top_k && absent(o, "top_k"))
				o["top_k"] = static_cast<int64_t>(*profile.top_k);
			if (profile.min_p && absent(o, "min_p"))
				o["min_p"] = *profile.min_p;
			if (profile.typical_p && absent(o, "typical_p"))
				o["typical_p"] = *profile.typical_p;
			if (profile.repeat_penalty && absent(o, "repeat_penalty"))
				o["repeat_penalty"] = *profile.repeat_penalty;
			if (profile.repeat_last_n && absent(o, "repeat_last_n"))
				o["repeat_last_n"] = static_cast<int64_t>(*profile.repeat_last_n);
			if (profile.presence_penalty && absent(o, "presence_penalty"))
				o["presence_penalty"] = *profile.presence_penalty;
			if (profile.frequency_penalty && absent(o, "frequency_penalty"))
				o["frequency_penalty"] = *profile.frequency_penalty;
			if (profile.max_tokens && absent(o, "num_predict"))
				o["num_predict"] = static_cast<int64_t>(*profile.max_tokens);
		}
	}

	if (absent(body, "think")) {
		if (!profile.reasoning_effort.empty()) {
			if (profile.reasoning_effort == "none")
				body["think"] = false;
			else if (profile.reasoning_effort == "minimal")
				body["think"] = "low";
			else
				body["think"] = profile.reasoning_effort;
		} else if (profile.enable_thinking) {
			body["think"] = *profile.enable_thinking;
		} else if (profile.thinking_token_budget && *profile.thinking_token_budget == 0) {
			body["think"] = false;
		}
	}

	if (!profile.system_prompt.empty()) {
		if (is_generate)
			prepend_ollama_generate_system(body, profile.system_prompt);
		else
			prepend_openai_system(body, profile.system_prompt);
	}
}

} /* namespace */

void apply_profile_overlay(const RouterProfile &profile,
			   const std::string &canonical_model_id,
			   ProfileApiDialect dialect,
			   JsonValue &body)
{
	if (!body.is_object())
		return;
	body["model"] = canonical_model_id;

	if (dialect == ProfileApiDialect::OllamaChat ||
	    dialect == ProfileApiDialect::OllamaGenerate) {
		apply_ollama_overlay(profile, dialect == ProfileApiDialect::OllamaGenerate, body);
		return;
	}

	if (profile.temperature && absent(body, "temperature"))
		body["temperature"] = *profile.temperature;
	if (profile.top_p && absent(body, "top_p"))
		body["top_p"] = *profile.top_p;
	if (profile.min_p && absent(body, "min_p"))
		body["min_p"] = *profile.min_p;
	if (profile.repeat_penalty && absent(body, "repeat_penalty"))
		body["repeat_penalty"] = *profile.repeat_penalty;

	if (dialect == ProfileApiDialect::OpenAiResponses) {
		if (profile.typical_p && absent(body, "typical_p"))
			body["typical_p"] = *profile.typical_p;
		if (profile.repeat_last_n && absent(body, "repeat_last_n"))
			body["repeat_last_n"] = static_cast<int64_t>(*profile.repeat_last_n);
		if (profile.max_tokens && absent(body, "max_output_tokens"))
			body["max_output_tokens"] = static_cast<int64_t>(*profile.max_tokens);
		if (!profile.reasoning_effort.empty())
			set_reasoning_effort_str(body, profile.reasoning_effort);
		else if (profile.enable_thinking)
			set_reasoning_effort_str(body,
			                         *profile.enable_thinking ? "medium" : "none");
		if (!profile.system_prompt.empty())
			prepend_responses_instructions(body, profile.system_prompt);
		return;
	}

	if (profile.top_k && absent(body, "top_k"))
		body["top_k"] = static_cast<int64_t>(*profile.top_k);

	if (dialect == ProfileApiDialect::AnthropicMessages) {
		if (profile.max_tokens && absent(body, "max_tokens"))
			body["max_tokens"] = static_cast<int64_t>(*profile.max_tokens);
		int32_t profile_budget = effort_tier_budget(profile.reasoning_effort);
		if (profile.thinking_token_budget && *profile.thinking_token_budget >= 0)
			profile_budget = *profile.thinking_token_budget;
		const JsonValue *existing_th = body.find("thinking");
		if (!existing_th || existing_th->is_null()) {
			if (profile.enable_thinking && !*profile.enable_thinking) {
				JsonValue th = JsonValue::make_object();
				th["type"] = "disabled";
				body["thinking"] = std::move(th);
			} else if (!profile.reasoning_effort.empty()) {
				JsonValue th = JsonValue::make_object();
				if (profile.reasoning_effort == "none") {
					th["type"] = "disabled";
				} else {
					th["type"] = "enabled";
					if (profile_budget >= 0) {
						th["budget_tokens"] =
							static_cast<int64_t>(profile_budget);
					}
				}
				body["thinking"] = std::move(th);
			} else if (profile.thinking_token_budget) {
				if (*profile.thinking_token_budget == 0) {
					JsonValue th = JsonValue::make_object();
					th["type"] = "disabled";
					body["thinking"] = std::move(th);
				} else if (*profile.thinking_token_budget > 0) {
					JsonValue th = JsonValue::make_object();
					th["type"] = "enabled";
					th["budget_tokens"] = static_cast<int64_t>(
						*profile.thinking_token_budget);
					body["thinking"] = std::move(th);
				} else if (profile.enable_thinking) {
					JsonValue th = JsonValue::make_object();
					th["type"] =
						*profile.enable_thinking ? "enabled" : "disabled";
					body["thinking"] = std::move(th);
				}
			} else if (profile.enable_thinking) {
				JsonValue th = JsonValue::make_object();
				th["type"] = *profile.enable_thinking ? "enabled" : "disabled";
				body["thinking"] = std::move(th);
			}
		} else if (existing_th->is_object() && absent(*existing_th, "budget_tokens") &&
		           profile_budget >= 0) {
			const JsonValue *tt = existing_th->find("type");
			if (tt && tt->is_string() &&
			    (tt->as_string() == "enabled" || tt->as_string() == "adaptive")) {
				body["thinking"]["budget_tokens"] =
					static_cast<int64_t>(profile_budget);
			}
		}
		if (!profile.system_prompt.empty())
			prepend_anthropic_system(body, profile.system_prompt);
		return;
	}

	if (profile.typical_p && absent(body, "typical_p"))
		body["typical_p"] = *profile.typical_p;
	if (profile.repeat_last_n && absent(body, "repeat_last_n"))
		body["repeat_last_n"] = static_cast<int64_t>(*profile.repeat_last_n);
	if (profile.max_tokens && absent(body, "max_tokens") && absent(body, "max_completion_tokens"))
		body["max_tokens"] = static_cast<int64_t>(*profile.max_tokens);
	if (profile.presence_penalty && absent(body, "presence_penalty"))
		body["presence_penalty"] = *profile.presence_penalty;
	if (profile.frequency_penalty && absent(body, "frequency_penalty"))
		body["frequency_penalty"] = *profile.frequency_penalty;
	/* Treat OpenAI thinking controls as one group so profile defaults never override an
	 * explicit client reasoning_effort, thinking_token_budget, or enable_thinking. */
	const JsonValue *kw = body.find("chat_template_kwargs");
	const bool client_set_kw_think = kw && kw->is_object() && !absent(*kw, "enable_thinking");
	const bool client_set_thinking = !absent(body, "thinking_token_budget") ||
	                                 !absent(body, "reasoning_effort") || client_set_kw_think;
	if (!client_set_thinking) {
		if (profile.thinking_token_budget) {
			body["thinking_token_budget"] =
				static_cast<int64_t>(*profile.thinking_token_budget);
		}
		if (!profile.reasoning_effort.empty())
			body["reasoning_effort"] = profile.reasoning_effort;
		if (profile.enable_thinking) {
			if (!kw || kw->is_null()) {
				JsonValue o = JsonValue::make_object();
				o["enable_thinking"] = *profile.enable_thinking;
				body["chat_template_kwargs"] = std::move(o);
			} else if (kw->is_object()) {
				body["chat_template_kwargs"]["enable_thinking"] =
					*profile.enable_thinking;
			}
		}
	}
	if (!profile.system_prompt.empty())
		prepend_openai_system(body, profile.system_prompt);
}

} /* namespace cinder::cli */
