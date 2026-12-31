/*
 * Cinder server: request LoRA parsing and /v1/loras management routes.
 */
#include "server/internal/server_impl.h"
#include "server/routes/server_anthropic.h"
#include "server/routes/server_ollama.h"
#include <cerrno>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace cinder
{
using namespace server_internal;

static JsonValue lora_info_to_json(const LoadedLoraInfo &li)
{
	JsonValue o = JsonValue::make_object();
	o["id"] = static_cast<int64_t>(li.id);
	o["name"] = li.name;
	o["path"] = li.path;
	o["format"] = lora_format_name(li.format);
	o["default_scale"] = static_cast<double>(li.default_scale);
	o["default_active"] = li.default_active;
	o["rank_max"] = static_cast<int64_t>(li.rank_max);
	o["target_count"] = static_cast<int64_t>(li.target_count);
	o["memory_bytes"] = static_cast<int64_t>(li.memory_bytes);
	o["draining"] = li.draining;
	return o;
}

int CinderServer::parse_request_lora_selection(const JsonValue &j, GenerateRequest &req,
                                               std::string &err) const
{
	req.loras.clear();
	req.has_explicit_loras = false;

	const JsonValue *jlora = j.find("lora");
	const JsonValue *jadapters = j.find("adapters");
	const bool has_lora = (jlora != nullptr);
	const bool has_adapters = (jadapters != nullptr);

	if (has_lora && has_adapters && !jlora->is_null() && !jadapters->is_null()) {
		err = "cannot specify both 'lora' and 'adapters' in the same request";
		return 400;
	}

	if (has_lora) {
		req.has_explicit_loras = true;
		if (jlora->is_null())
			return 0; /* explicit base-only */
		if (!jlora->is_string()) {
			err = "'lora' must be a string adapter name or null";
			return 400;
		}
		const std::string &name = jlora->as_string();
		if (name.empty())
			return 0; /* explicit base-only */
		req.loras.push_back(LoraRequestItem{name, 1.0f, false});
	} else if (has_adapters) {
		req.has_explicit_loras = true;
		if (jadapters->is_null())
			return 0;
		if (!jadapters->is_array()) {
			err = "'adapters' must be an array of adapter names or {name, scale} "
			      "objects";
			return 400;
		}
		const auto &arr = jadapters->as_array();
		if (arr.size() > 16u) {
			err = "too many adapters in a single request (max 16)";
			return 400;
		}
		for (const JsonValue &el : arr) {
			if (el.is_string()) {
				const std::string &name = el.as_string();
				if (name.empty()) {
					err = "adapter name in 'adapters' cannot be empty";
					return 400;
				}
				req.loras.push_back(LoraRequestItem{name, 1.0f, false});
			} else if (el.is_object()) {
				const JsonValue *nv = el.find("name");
				if (!nv || !nv->is_string() || nv->as_string().empty()) {
					err = "each object in 'adapters' must have a non-empty "
					      "string 'name'";
					return 400;
				}
				LoraRequestItem item;
				item.name = nv->as_string();
				if (const JsonValue *sv = el.find("scale"); sv && !sv->is_null()) {
					if (!sv->is_number()) {
						err = "adapter 'scale' must be a finite number";
						return 400;
					}
					const double d = sv->as_double();
					if (!std::isfinite(d) ||
					    std::fabs(d) >
					            static_cast<double>(
							    std::numeric_limits<float>::max())) {
						err = "adapter 'scale' must be a finite float";
						return 400;
					}
					item.scale = static_cast<float>(d);
					item.has_scale = true;
				}
				req.loras.push_back(std::move(item));
			} else {
				err = "each entry in 'adapters' must be a string or {name, scale} "
				      "object";
				return 400;
			}
		}
	} else if (const JsonValue *jm = j.find("model"); jm && jm->is_string()) {
		const std::string &ms = jm->as_string();
		const std::string prefix = model_alias_ + ":";
		if (ms.size() > prefix.size() && ms.compare(0u, prefix.size(), prefix) == 0) {
			const std::string adapter_name = ms.substr(prefix.size());
			req.has_explicit_loras = true;
			req.loras.push_back(LoraRequestItem{adapter_name, 1.0f, false});
		}
	}

	if (!req.has_explicit_loras || req.loras.empty())
		return 0;

	/* Validate requested adapter names upfront against currently loaded adapters. */
	const std::vector<LoadedLoraInfo> loaded = engine_.list_loras();
	std::unordered_set<std::string> seen;
	for (const LoraRequestItem &want : req.loras) {
		if (!seen.insert(want.name).second) {
			err = "duplicate LoRA adapter in request: " + want.name;
			return 400;
		}
		bool found = false;
		for (const LoadedLoraInfo &li : loaded) {
			if (li.name == want.name && !li.draining) {
				found = true;
				break;
			}
		}
		if (!found) {
			err = "LoRA adapter not found: " + want.name;
			return 404;
		}
	}
	return 0;
}

bool CinderServer::reject_explicit_lora_selection(int fd, const JsonValue &j, ApiErrorStyle style,
                                                  const char *route_label,
                                                  const http::HttpReplyContext &reply_ctx) const
{
	bool explicit_lora = false;
	if (j.find("lora") != nullptr || j.find("adapters") != nullptr) {
		explicit_lora = true;
	} else if (const JsonValue *jm = j.find("model"); jm && jm->is_string()) {
		const std::string &ms = jm->as_string();
		const std::string prefix = model_alias_ + ":";
		if (ms.size() > prefix.size() && ms.compare(0u, prefix.size(), prefix) == 0)
			explicit_lora = true;
	}
	if (!explicit_lora)
		return false;
	const std::string msg =
		std::string("per-request LoRA selection is not supported on ") + route_label;
	if (style == ApiErrorStyle::Ollama)
		send_ollama_error(fd, 400, msg, reply_ctx);
	else if (style == ApiErrorStyle::Anthropic)
		send_anthropic_error(fd, 400, msg, reply_ctx);
	else
		send_json_error(fd, 400, msg, reply_ctx, "invalid_request_error");
	return true;
}

void CinderServer::handle_loras_list(int fd, const http::HttpReplyContext &reply_ctx)
{
	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	JsonValue data = JsonValue::make_array();
	{
		EngineLease lease;
		std::vector<LoadedLoraInfo> loras;
		if (acquire_engine_lease(lease, /*wake=*/false)) {
			loras = engine_.list_loras();
		} else if (model_listed()) {
			std::lock_guard<std::mutex> mlk(meta_mu_);
			loras = cached_loras_;
		}
		for (const LoadedLoraInfo &li : loras)
			data.push_back(lora_info_to_json(li));
	}
	root["data"] = std::move(data);
	send_http_response(fd, 200, "application/json", json_stringify(root), reply_ctx);
}

void CinderServer::handle_loras_load(int fd, const std::string &body,
                                     const std::unordered_map<std::string, std::string> &headers,
                                     const http::HttpReplyContext &reply_ctx)
{
	if (opts_.api_key.empty()) {
		const http::HttpReplyContext empty_ctx{};
		if (!http::is_loopback_peer(fd)) {
			send_json_error(fd, 403,
			                "POST /v1/loras requires loopback access or --api-key "
			                "authentication",
			                empty_ctx, "permission_error");
			return;
		}
		std::string hdr_err;
		if (!http::validate_loopback_request_headers(headers, &hdr_err)) {
			send_json_error(fd, 403,
			                hdr_err.empty() ? "cross-origin LoRA mutation rejected"
			                                : hdr_err,
			                empty_ctx, "permission_error");
			return;
		}
	}
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx))
		return;

	const JsonValue *nv = j.find("name");
	const JsonValue *pv = j.find("path");
	if (!nv || !nv->is_string() || nv->as_string().empty()) {
		send_json_error(fd, 400, "missing or invalid string field 'name'", reply_ctx);
		return;
	}
	if (!pv || !pv->is_string() || pv->as_string().empty()) {
		send_json_error(fd, 400, "missing or invalid string field 'path'", reply_ctx);
		return;
	}
	const std::string name = nv->as_string();
	const std::string path = pv->as_string();
	if (name == "." || name == ".." || name.find('/') != std::string::npos ||
	    name.find('%') != std::string::npos) {
		send_json_error(fd, 400, "invalid LoRA adapter name", reply_ctx);
		return;
	}
	if (name.rfind("__default_", 0u) == 0u) {
		send_json_error(fd, 400, "adapter name prefix '__default_' is reserved", reply_ctx);
		return;
	}

	float scale = 1.0f;
	if (const JsonValue *sv = j.find("scale"); sv && !sv->is_null()) {
		if (!sv->is_number()) {
			send_json_error(fd, 400, "'scale' must be a finite number", reply_ctx);
			return;
		}
		const double d = sv->as_double();
		if (!std::isfinite(d) ||
		    std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max())) {
			send_json_error(fd, 400, "'scale' must be a finite float", reply_ctx);
			return;
		}
		scale = static_cast<float>(d);
	}
	bool default_active = false;
	if (const JsonValue *dv = j.find("default_active"); dv && !dv->is_null()) {
		if (!dv->is_bool()) {
			send_json_error(fd, 400, "'default_active' must be a boolean", reply_ctx);
			return;
		}
		default_active = dv->as_bool(false);
	}

	std::string lerr;
	LoadedLoraInfo loaded_info{};
	const int rc = run_exclusive_engine_task(
		[&](DualGpuEngine &eng, std::string *terr) -> int {
			int r = eng.load_lora(name, path, scale, default_active, terr);
			if (r == 0) {
				opts_.engine.loras.push_back(
					LoraSpec{name, path, scale, default_active});
				live_lora_names_.push_back(name);
				std::vector<LoadedLoraInfo> snap = eng.list_loras();
				for (const LoadedLoraInfo &li : snap) {
					if (li.name == name) {
						loaded_info = li;
						break;
					}
				}
				std::lock_guard<std::mutex> mlk(meta_mu_);
				cached_loras_ = std::move(snap);
			}
			return r;
		},
		nullptr, &lerr);
	if (rc != 0) {
		int http_code = 500;
		const char *etype = "server_error";
		if (rc == -EEXIST) {
			http_code = 409;
			etype = "conflict";
		} else if (rc == -ENOENT) {
			http_code = 404;
			etype = "not_found_error";
		} else if (rc == -EINVAL || rc == -ENOTSUP) {
			http_code = 400;
			etype = "invalid_request_error";
		} else if (rc == -EBUSY || rc == -ECANCELED) {
			http_code = 503;
			etype = "service_unavailable";
		}
		send_json_error(fd, http_code, lerr.empty() ? "failed to load LoRA adapter" : lerr,
		                reply_ctx, etype);
		return;
	}
	send_http_response(fd, 200, "application/json",
	                   json_stringify(lora_info_to_json(loaded_info)), reply_ctx);
}

void CinderServer::handle_loras_delete(int fd, const std::string &name,
                                       const std::unordered_map<std::string, std::string> &headers,
                                       const http::HttpReplyContext &reply_ctx)
{
	if (opts_.api_key.empty()) {
		const http::HttpReplyContext empty_ctx{};
		if (!http::is_loopback_peer(fd)) {
			send_json_error(fd, 403,
			                "DELETE /v1/loras requires loopback access or --api-key "
			                "authentication",
			                empty_ctx, "permission_error");
			return;
		}
		std::string hdr_err;
		if (!http::validate_loopback_request_headers(headers, &hdr_err)) {
			send_json_error(fd, 403,
			                hdr_err.empty() ? "cross-origin LoRA mutation rejected"
			                                : hdr_err,
			                empty_ctx, "permission_error");
			return;
		}
	}
	if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos ||
	    name.find('%') != std::string::npos) {
		send_json_error(fd, 400, "invalid LoRA adapter name", reply_ctx);
		return;
	}
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), reply_ctx, "service_unavailable");
		return;
	}
	std::string lerr;
	const int rc = run_exclusive_engine_task(
		[&](DualGpuEngine &eng, std::string *terr) -> int {
			int r = eng.unload_lora(name, terr);
			if (r == 0) {
				for (size_t i = 0u; i < live_lora_names_.size(); ++i) {
					if (live_lora_names_[i] == name) {
						live_lora_names_.erase(
							live_lora_names_.begin() +
							static_cast<std::ptrdiff_t>(i));
						if (i < opts_.engine.loras.size()) {
							opts_.engine.loras.erase(
								opts_.engine.loras.begin() +
								static_cast<std::ptrdiff_t>(i));
						}
						break;
					}
				}
				std::vector<LoadedLoraInfo> snap = eng.list_loras();
				std::lock_guard<std::mutex> mlk(meta_mu_);
				cached_loras_ = std::move(snap);
			}
			return r;
		},
		nullptr, &lerr);
	if (rc != 0) {
		int http_code = 400;
		const char *etype = "invalid_request_error";
		if (rc == -ENOENT) {
			http_code = 404;
			etype = "not_found_error";
		} else if (rc == -EBUSY || rc == -ECANCELED) {
			http_code = 503;
			etype = "service_unavailable";
		}
		send_json_error(fd, http_code,
		                lerr.empty() ? "failed to unload LoRA adapter" : lerr, reply_ctx,
		                etype);
		return;
	}
	JsonValue resp = JsonValue::make_object();
	resp["deleted"] = true;
	resp["name"] = name;
	send_http_response(fd, 200, "application/json", json_stringify(resp), reply_ctx);
}

} /* namespace cinder */
