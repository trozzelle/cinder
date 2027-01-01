/*
 * Cinder CLI: src/cli/router/router_ollama_custom.cpp
 *
 * Ollama /api/copy, /api/create, /api/show (custom overlays), /api/tags, and /api/ps handlers.
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/ollama_protocol.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_ollama_store.h"
#include "cli/cinder_router_config.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder::cli
{

namespace router_internal
{

void send_ollama_custom_show_response(int client_fd, const http::HttpReplyContext &cors,
                                      const CustomOllamaModel &cm, const RouterModelConfig &base)
{
	int64_t disk_size = 0;
	std::string modified_at;
	std::string fmt;
	inspect_model_disk_meta(base.model_path, disk_size, modified_at, fmt);

	std::ostringstream mf;
	mf << "FROM " << cm.from << "\n";
	if (!cm.system_prompt.empty())
		mf << "SYSTEM \"\"\"" << cm.system_prompt << "\"\"\"\n";
	if (!cm.template_text.empty())
		mf << "TEMPLATE \"\"\"" << cm.template_text << "\"\"\"\n";

	std::ostringstream params;
	auto add_param = [&](const char *k, const std::string &v) {
		mf << "PARAMETER " << k << " " << v << "\n";
		params << k << " " << v << "\n";
	};
	if (cm.profile.temperature.has_value())
		add_param("temperature", std::to_string(*cm.profile.temperature));
	if (cm.profile.top_p.has_value())
		add_param("top_p", std::to_string(*cm.profile.top_p));
	if (cm.profile.top_k.has_value())
		add_param("top_k", std::to_string(*cm.profile.top_k));
	if (cm.profile.min_p.has_value())
		add_param("min_p", std::to_string(*cm.profile.min_p));
	if (cm.profile.typical_p.has_value())
		add_param("typical_p", std::to_string(*cm.profile.typical_p));
	if (cm.profile.repeat_penalty.has_value())
		add_param("repeat_penalty", std::to_string(*cm.profile.repeat_penalty));
	if (cm.profile.repeat_last_n.has_value())
		add_param("repeat_last_n", std::to_string(*cm.profile.repeat_last_n));
	if (cm.profile.max_tokens.has_value())
		add_param("num_predict", std::to_string(*cm.profile.max_tokens));
	if (cm.profile.presence_penalty.has_value())
		add_param("presence_penalty", std::to_string(*cm.profile.presence_penalty));
	if (cm.profile.frequency_penalty.has_value())
		add_param("frequency_penalty", std::to_string(*cm.profile.frequency_penalty));
	if (cm.profile.enable_thinking.has_value()) {
		add_param("think", *cm.profile.enable_thinking
		                           ? (cm.profile.reasoning_effort.empty()
		                                      ? std::string("true")
		                                      : cm.profile.reasoning_effort)
		                           : std::string("false"));
	}
	for (const std::string &ad : cm.adapters)
		mf << "ADAPTER " << ad << "\n";

	JsonValue out = JsonValue::make_object();
	out["modelfile"] = mf.str();
	out["parameters"] = params.str();
	out["template"] = cm.template_text;
	out["details"] = make_ollama_details(fmt);
	out["details"]["parent_model"] = cm.from;
	out["model_info"] = JsonValue::make_object();
	out["modified_at"] = cm.modified_at.empty() ? modified_at : cm.modified_at;
	send_http_response(client_fd, 200, "application/json", json_stringify(out), cors);
}

void handle_ollama_tags_route(int client_fd, const http::HttpReplyContext &cors,
                              const http::HttpRequest &req, const RouterConfig &cfg,
                              const PoolStatusSnapshot &snap, const OllamaModelStore *ollama_store)
{
	if (req.method != "GET") {
		send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "method_not_allowed", "invalid_request_error",
		                    "method not allowed", cors);
		return;
	}
	std::unordered_map<std::string, const SlotStatus *> slot_by_id;
	for (const auto &sl : snap.slots)
		slot_by_id[sl.id] = &sl;

	JsonValue models = JsonValue::make_array();
	for (const auto &m : cfg.models) {
		const SlotStatus *sl = nullptr;
		if (auto it = slot_by_id.find(m.id); it != slot_by_id.end())
			sl = it->second;
		int64_t disk_size = 0;
		std::string modified_at, fmt;
		inspect_model_disk_meta(m.model_path, disk_size, modified_at, fmt);
		int64_t ctx_len = static_cast<int64_t>(m.context_len);
		if (sl && sl->plan_valid)
			ctx_len = static_cast<int64_t>(sl->plan.resolved_context_len);
		const bool loaded = sl && sl->state == SlotState::Ready;

		auto make_tag = [&](const std::string &name, const std::string &profile_of,
		                    const std::string &alias_of) -> JsonValue {
			JsonValue item = JsonValue::make_object();
			item["name"] = name;
			item["model"] = name;
			item["modified_at"] = modified_at;
			item["size"] = disk_size;
			item["digest"] = "";
			item["details"] = make_ollama_details(fmt);
			item["loaded"] = loaded;
			if (ctx_len > 0)
				item["context_length"] = ctx_len;
			if (!profile_of.empty())
				item["profile_of"] = profile_of;
			if (!alias_of.empty())
				item["alias_of"] = alias_of;
			return item;
		};

		models.push_back(make_tag(m.id, "", ""));
		for (const auto &alias : m.aliases)
			models.push_back(make_tag(alias, "", m.id));
		for (const auto &prof : m.profiles) {
			models.push_back(make_tag(m.id + ":" + prof.name, m.id, ""));
			for (const auto &alias : m.aliases)
				models.push_back(make_tag(alias + ":" + prof.name, m.id, ""));
		}
		for (const auto &ln : m.lora_names) {
			models.push_back(make_tag(m.id + ":" + ln, "", ""));
			for (const auto &alias : m.aliases)
				models.push_back(make_tag(alias + ":" + ln, "", ""));
		}
	}
	if (ollama_store) {
		std::unordered_map<std::string, const RouterModelConfig *> cfg_by_id;
		for (const auto &m : cfg.models)
			cfg_by_id[m.id] = &m;
		for (const CustomOllamaModel &cm : ollama_store->list()) {
			auto it = cfg_by_id.find(cm.from);
			if (it == cfg_by_id.end())
				continue;
			const RouterModelConfig &base = *it->second;
			const SlotStatus *sl = nullptr;
			if (auto sit = slot_by_id.find(base.id); sit != slot_by_id.end())
				sl = sit->second;
			int64_t disk_size = 0;
			std::string modified_at, fmt;
			inspect_model_disk_meta(base.model_path, disk_size, modified_at, fmt);
			int64_t ctx_len = static_cast<int64_t>(base.context_len);
			if (sl && sl->plan_valid)
				ctx_len = static_cast<int64_t>(sl->plan.resolved_context_len);
			JsonValue item = JsonValue::make_object();
			item["name"] = cm.name;
			item["model"] = cm.name;
			item["modified_at"] = cm.modified_at.empty() ? modified_at : cm.modified_at;
			item["size"] = disk_size;
			item["digest"] = "";
			item["details"] = make_ollama_details(fmt);
			item["details"]["parent_model"] = cm.from;
			item["loaded"] = (sl && sl->state == SlotState::Ready);
			if (ctx_len > 0)
				item["context_length"] = ctx_len;
			item["alias_of"] = cm.from;
			item["custom_from"] = cm.from;
			models.push_back(std::move(item));
		}
	}
	JsonValue root = JsonValue::make_object();
	root["models"] = std::move(models);
	send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
}

void handle_ollama_ps_route(int client_fd, const http::HttpReplyContext &cors,
                            const http::HttpRequest &req, const RouterConfig &cfg,
                            const PoolStatusSnapshot &snap)
{
	if (req.method != "GET") {
		send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "method_not_allowed", "invalid_request_error",
		                    "method not allowed", cors);
		return;
	}
	std::unordered_map<std::string, const RouterModelConfig *> cfg_by_id;
	for (const auto &m : cfg.models)
		cfg_by_id[m.id] = &m;

	JsonValue models = JsonValue::make_array();
	for (const auto &sl : snap.slots) {
		if (sl.state != SlotState::Ready)
			continue;
		const RouterModelConfig *m = nullptr;
		if (auto it = cfg_by_id.find(sl.id); it != cfg_by_id.end())
			m = it->second;
		int64_t disk_size = 0;
		std::string modified_at, fmt;
		if (m)
			inspect_model_disk_meta(m->model_path, disk_size, modified_at, fmt);
		const uint64_t vram_bytes = sl.metal_reserved_bytes + sl.hip_reserved_bytes;
		int64_t ctx_len = static_cast<int64_t>(m ? m->context_len : 0u);
		if (sl.plan_valid)
			ctx_len = static_cast<int64_t>(sl.plan.resolved_context_len);

		JsonValue item = JsonValue::make_object();
		item["name"] = sl.id;
		item["model"] = sl.id;
		int64_t ps_size = disk_size;
		if (vram_bytes > 0u)
			ps_size = static_cast<int64_t>(vram_bytes);
		item["size"] = ps_size;
		item["size_vram"] = static_cast<int64_t>(vram_bytes);
		item["metal_vram_bytes"] = static_cast<int64_t>(sl.metal_reserved_bytes);
		item["hip_vram_bytes"] = static_cast<int64_t>(sl.hip_reserved_bytes);
		if (sl.plan_valid)
			item["mode"] = fit_exec_mode_name(sl.plan.chosen_mode);
		if (ctx_len > 0)
			item["context_length"] = ctx_len;
		item["digest"] = "";
		item["details"] = make_ollama_details(fmt);
		if (sl.idle_remaining_ms >= 0) {
			const int64_t wall_now_ns =
				std::chrono::duration_cast<std::chrono::nanoseconds>(
					std::chrono::system_clock::now().time_since_epoch())
					.count();
			const int64_t exp_ns = wall_now_ns + sl.idle_remaining_ms * 1000000ll;
			item["expires_at"] =
				format_rfc3339_utc(static_cast<std::time_t>(exp_ns / 1000000000ll));
		}
		models.push_back(std::move(item));
	}
	JsonValue root = JsonValue::make_object();
	root["models"] = std::move(models);
	send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
}

} /* namespace router_internal */

using namespace router_internal;

void CinderRouterServer::handle_ollama_custom_show(int client_fd,
                                                   const http::HttpReplyContext &cors,
                                                   const CustomOllamaModel &cm,
                                                   const RouterModelConfig &base)
{
	send_ollama_custom_show_response(client_fd, cors, cm, base);
}

void CinderRouterServer::handle_ollama_copy(int client_fd, const http::HttpReplyContext &cors,
                                            const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors);
		return;
	}
	OllamaCopyRequest cpr;
	std::string perr;
	if (parse_ollama_copy_request(j, cpr, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr, cors);
		return;
	}
	if (!is_valid_custom_ollama_model_name(cpr.destination)) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_model_name", "invalid_request_error",
		                    "invalid destination model name: " + cpr.destination, cors);
		return;
	}
	if (!ollama_store_) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "store_unavailable", "api_error",
		                    "custom model store is unavailable", cors);
		return;
	}

	std::lock_guard<std::mutex> llk(lifecycle_mu_);
	const RouterConfig cfg = copy_config();
	if (name_collides_with_base_catalog(cfg, cpr.destination)) {
		send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
		                    "model_name_conflict", "conflict",
		                    "cannot overwrite configured or cached model '" +
		                            cpr.destination + "'",
		                    cors);
		return;
	}

	const RouterModelConfig *base = nullptr;
	std::optional<RouterProfile> prof;
	std::vector<std::string> adapters;
	std::optional<CustomOllamaModel> src_custom;
	if (!resolve_custom_or_router_model(cfg, cpr.source, base, prof, adapters, &src_custom) ||
	    !base) {
		send_error_envelope(client_fd, 404, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "source model '" + cpr.source + "' not found", cors);
		return;
	}

	const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				       std::chrono::system_clock::now().time_since_epoch())
	                               .count();
	const std::string ts = format_ollama_timestamp(now_ns);

	CustomOllamaModel dst;
	if (src_custom.has_value()) {
		dst = *src_custom;
	} else {
		dst.from = base->id;
		dst.adapters = std::move(adapters);
		if (prof.has_value()) {
			dst.profile = *prof;
			dst.system_prompt = prof->system_prompt;
		}
	}
	dst.name = cpr.destination;
	dst.created_at = ts;
	dst.modified_at = ts;

	std::string serr;
	if (ollama_store_->upsert(std::move(dst), &serr) != 0) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "store_error", "api_error",
		                    serr.empty() ? "failed to save copied model" : serr, cors);
		return;
	}
	send_http_response(client_fd, 200, "application/json", "{}", cors);
}

void CinderRouterServer::handle_ollama_create(int client_fd, const http::HttpReplyContext &cors,
                                              const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors);
		return;
	}
	OllamaCreateRequest crt;
	std::string perr;
	if (parse_ollama_create_request(j, crt, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr, cors);
		return;
	}
	if (!is_valid_custom_ollama_model_name(crt.model)) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_model_name", "invalid_request_error",
		                    "invalid custom model name: " + crt.model, cors);
		return;
	}
	if (!ollama_store_) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "store_unavailable", "api_error",
		                    "custom model store is unavailable", cors);
		return;
	}

	std::lock_guard<std::mutex> llk(lifecycle_mu_);
	const RouterConfig cfg = copy_config();
	if (name_collides_with_base_catalog(cfg, crt.model)) {
		send_error_envelope(
			client_fd, 409, ErrorEnvelope::Ollama, "conflict", "model_name_conflict",
			"conflict",
			"cannot overwrite configured or cached model '" + crt.model + "'", cors);
		return;
	}

	const RouterModelConfig *base = nullptr;
	std::optional<RouterProfile> parent_prof;
	std::vector<std::string> parent_adapters;
	std::optional<CustomOllamaModel> parent_custom;
	if (!resolve_custom_or_router_model(cfg, crt.from, base, parent_prof, parent_adapters,
	                                    &parent_custom) ||
	    !base) {
		send_error_envelope(client_fd, 404, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "base model '" + crt.from + "' not found", cors);
		return;
	}

	/* Validate every requested adapter against the base model's configured lora_names. */
	for (const std::string &ad : crt.adapters) {
		if (ad.find('/') != std::string::npos || ad.find('\\') != std::string::npos ||
		    ad.find("..") != std::string::npos) {
			send_error_envelope(
				client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
				"invalid_adapter", "invalid_request_error",
				"adapter must be a named LoRA on the base model, not a path: " + ad,
				cors);
			return;
		}
		if (std::find(base->lora_names.begin(), base->lora_names.end(), ad) ==
		    base->lora_names.end()) {
			send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "unknown_adapter",
			                    "invalid_request_error",
			                    "unknown LoRA adapter '" + ad + "' for base model '" +
			                            base->id + "'",
			                    cors);
			return;
		}
	}

	const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				       std::chrono::system_clock::now().time_since_epoch())
	                               .count();
	const std::string ts = format_ollama_timestamp(now_ns);

	CustomOllamaModel cm;
	if (parent_custom.has_value()) {
		cm = *parent_custom;
	} else {
		cm.from = base->id;
		cm.adapters = std::move(parent_adapters);
		if (parent_prof.has_value()) {
			cm.profile = *parent_prof;
			cm.system_prompt = parent_prof->system_prompt;
		}
	}
	cm.name = crt.model;
	if (auto existing = ollama_store_->find(crt.model); existing.has_value())
		cm.created_at = existing->created_at;
	else
		cm.created_at = ts;
	cm.modified_at = ts;
	if (!crt.system.empty())
		cm.system_prompt = crt.system;
	if (!crt.template_text.empty())
		cm.template_text = crt.template_text;
	if (!crt.adapters.empty())
		cm.adapters = crt.adapters;
	apply_ollama_options_to_profile(crt.options, crt.enable_thinking, crt.reasoning_effort,
	                                cm.profile);
	cm.profile.name = cm.name;
	cm.profile.system_prompt = cm.system_prompt;

	std::string serr;
	if (ollama_store_->upsert(std::move(cm), &serr) != 0) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "store_error", "api_error",
		                    serr.empty() ? "failed to persist custom model" : serr, cors);
		return;
	}

	if (crt.stream) {
		std::string ndjson;
		ndjson += format_ollama_status("reading model metadata") + "\n";
		ndjson += format_ollama_status("writing manifest") + "\n";
		ndjson += format_ollama_status("success") + "\n";
		send_http_response(client_fd, 200, "application/x-ndjson", ndjson, cors);
		return;
	}
	send_http_response(client_fd, 200, "application/json", format_ollama_status("success"),
	                   cors);
}

} /* namespace cinder::cli */
