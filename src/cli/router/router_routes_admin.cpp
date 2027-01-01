/*
 * Cinder CLI: src/cli/router/router_routes_admin.cpp
 *
 * Router-owned catalog, status, metrics, model load/unload, memory release, and reload routes.
 */
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_ollama_store.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"
#include "fit/model_fit.h"

#include <cerrno>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder::cli::router_internal
{

void handle_v1_models_route(int client_fd, const http::HttpReplyContext &cors,
                            const http::HttpRequest &req, const RouterConfig &cfg,
                            const PoolStatusSnapshot &snap, const OllamaModelStore *ollama_store)
{
	if (req.method != "GET") {
		send_error_json(client_fd, 405, false, "invalid_request_error",
		                "method_not_allowed", "invalid_request_error", "method not allowed",
		                cors);
		return;
	}
	std::unordered_map<std::string, const SlotStatus *> slot_by_id;
	for (const auto &sl : snap.slots)
		slot_by_id[sl.id] = &sl;

	JsonValue data = JsonValue::make_array();
	auto make_entry = [&](const std::string &entry_id, const RouterModelConfig &m,
	                      const SlotStatus *sl, const std::string &profile_of,
	                      const std::string &alias_of,
	                      const std::string &lora_name = "") -> JsonValue {
		JsonValue item = JsonValue::make_object();
		item["id"] = entry_id;
		item["object"] = "model";
		item["owned_by"] = "cinder";
		const bool loaded = sl && sl->state == SlotState::Ready;
		item["loaded"] = loaded;
		item["state"] = sl ? slot_state_name(sl->state) : "unloaded";
		item["pinned"] = sl ? sl->pinned : m.pin;
		int64_t ctx_len = 0;
		if (sl && sl->plan_valid) {
			ctx_len = static_cast<int64_t>(sl->plan.resolved_context_len);
			item["mode"] = fit_exec_mode_name(sl->plan.chosen_mode);
			item["context_length"] = ctx_len;
			item["max_model_len"] = ctx_len;
			item["estimated_metal_bytes"] = static_cast<int64_t>(sl->plan.metal_bytes);
			item["estimated_hip_bytes"] = static_cast<int64_t>(sl->plan.hip_bytes);
		} else {
			ctx_len = static_cast<int64_t>(m.context_len);
			item["mode"] = m.mode_auto ? "auto" : fit_exec_mode_name(m.mode);
			item["context_length"] = ctx_len;
			item["max_model_len"] = ctx_len;
			item["estimated_metal_bytes"] =
				static_cast<int64_t>(sl ? sl->metal_reserved_bytes : 0u);
			item["estimated_hip_bytes"] =
				static_cast<int64_t>(sl ? sl->hip_reserved_bytes : 0u);
		}
		if (!profile_of.empty())
			item["profile_of"] = profile_of;
		if (!alias_of.empty())
			item["alias_of"] = alias_of;
		if (!lora_name.empty()) {
			item["parent"] = m.id;
			item["lora"] = lora_name;
		}
		if (profile_of.empty() && alias_of.empty() && lora_name.empty()) {
			if (!m.aliases.empty()) {
				JsonValue al = JsonValue::make_array();
				for (const auto &a : m.aliases)
					al.push_back(a);
				item["aliases"] = std::move(al);
			}
			if (!m.profiles.empty()) {
				JsonValue pr = JsonValue::make_array();
				for (const auto &p : m.profiles)
					pr.push_back(p.name);
				item["profiles"] = std::move(pr);
			}
			if (!m.lora_names.empty()) {
				JsonValue lr = JsonValue::make_array();
				for (const auto &ln : m.lora_names)
					lr.push_back(ln);
				item["loras"] = std::move(lr);
			}
		}
		return item;
	};

	for (const auto &m : cfg.models) {
		const SlotStatus *sl = nullptr;
		if (auto it = slot_by_id.find(m.id); it != slot_by_id.end())
			sl = it->second;
		data.push_back(make_entry(m.id, m, sl, "", ""));
		for (const auto &alias : m.aliases)
			data.push_back(make_entry(alias, m, sl, "", m.id));
		for (const auto &prof : m.profiles) {
			data.push_back(make_entry(m.id + ":" + prof.name, m, sl, m.id, ""));
			for (const auto &alias : m.aliases)
				data.push_back(
					make_entry(alias + ":" + prof.name, m, sl, m.id, ""));
		}
		for (const auto &ln : m.lora_names) {
			data.push_back(make_entry(m.id + ":" + ln, m, sl, "", "", ln));
			for (const auto &alias : m.aliases)
				data.push_back(make_entry(alias + ":" + ln, m, sl, "", "", ln));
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
			const SlotStatus *sl = nullptr;
			if (auto sit = slot_by_id.find(it->second->id); sit != slot_by_id.end())
				sl = sit->second;
			JsonValue item = make_entry(cm.name, *it->second, sl, "", cm.from);
			item["custom_from"] = cm.from;
			data.push_back(std::move(item));
		}
	}
	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	root["data"] = std::move(data);
	send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
}

void handle_v1_status_route(int client_fd, const http::HttpReplyContext &cors,
                            const RouterConfig &cfg, const PoolStatusSnapshot &snap,
                            bool enable_daemon_telemetry, const std::string &socket_path,
                            bool keep_awake_active)
{
	JsonValue hw = JsonValue::make_object();
	hw["host_ram_bytes"] = static_cast<int64_t>(snap.hardware.host_ram_bytes);
	hw["metal_budget_bytes"] = static_cast<int64_t>(snap.metal_budget_bytes);
	hw["metal_reserved_bytes"] = static_cast<int64_t>(snap.metal_reserved_bytes);
	hw["pinned_metal_bytes"] = static_cast<int64_t>(snap.pinned_metal_bytes);
	hw["hip_available"] = snap.hardware.hip_available;
	hw["hip_budget_bytes"] = static_cast<int64_t>(snap.hip_budget_bytes);
	hw["hip_reserved_bytes"] = static_cast<int64_t>(snap.hip_reserved_bytes);
	hw["pinned_hip_bytes"] = static_cast<int64_t>(snap.pinned_hip_bytes);
	hw["loaded_count"] = static_cast<int64_t>(snap.loaded_count);
	hw["max_loaded"] = static_cast<int64_t>(snap.max_loaded);

	HostUmaStats uma;
	if (probe_host_uma_stats(uma)) {
		hw["uma_total_bytes"] = static_cast<int64_t>(uma.total_bytes);
		hw["uma_used_bytes"] = static_cast<int64_t>(uma.used_bytes);
		hw["uma_wired_bytes"] = static_cast<int64_t>(uma.wired_bytes);
		hw["uma_active_bytes"] = static_cast<int64_t>(uma.active_bytes);
		hw["uma_free_bytes"] = static_cast<int64_t>(uma.free_bytes);
		hw["metal_wired_limit_bytes"] = static_cast<int64_t>(uma.metal_wired_limit_bytes);
	}

	if (enable_daemon_telemetry) {
		DaemonTelemetry tel;
		if (probe_macrdnad(socket_path, &tel, 500) == 0) {
			JsonValue d = JsonValue::make_object();
			d["online"] = true;
			d["product_name"] = tel.product_name;
			d["pci_id"] = tel.pci_id;
			d["gfx_target"] = tel.gfx_target;
			d["active_clients"] = static_cast<int64_t>(tel.active_clients);
			if (tel.has_temp)
				d["gpu_temp_c"] = tel.gpu_temp_c;
			if (tel.has_mem) {
				d["vram_used_bytes"] = static_cast<int64_t>(tel.vram_used_bytes);
				d["vram_total_bytes"] = static_cast<int64_t>(tel.vram_total_bytes);
				d["dart_used_bytes"] = static_cast<int64_t>(tel.dart_used_bytes);
				d["dart_pool_bytes"] = static_cast<int64_t>(tel.dart_pool_bytes);
			}
			hw["daemon"] = std::move(d);
		}
	}

	JsonValue models = JsonValue::make_array();
	for (const auto &sl : snap.slots) {
		JsonValue m = JsonValue::make_object();
		m["id"] = sl.id;
		m["state"] = slot_state_name(sl.state);
		m["pinned"] = sl.pinned;
		m["draining"] = sl.draining;
		m["active_requests"] = static_cast<int64_t>(sl.active_requests);
		m["port"] = static_cast<int64_t>(sl.port);
		m["pid"] = static_cast<int64_t>(sl.pid);
		m["metal_reserved_bytes"] = static_cast<int64_t>(sl.metal_reserved_bytes);
		m["hip_reserved_bytes"] = static_cast<int64_t>(sl.hip_reserved_bytes);
		if (sl.plan_valid) {
			m["mode"] = fit_exec_mode_name(sl.plan.chosen_mode);
			m["context_length"] = static_cast<int64_t>(sl.plan.resolved_context_len);
			m["reason"] = sl.plan.reason;
		}
		if (!sl.last_error.empty())
			m["last_error"] = sl.last_error;
		models.push_back(std::move(m));
	}

	JsonValue root = JsonValue::make_object();
	root["status"] = "ok";
	root["mode"] = "router";
	root["auto_policy"] = auto_policy_name(cfg.auto_policy);
	root["hardware"] = std::move(hw);
	root["models"] = std::move(models);
	root["keep_awake_active"] = keep_awake_active;
	root["logging"] = make_router_logging_config_json(log::runtime_state());
	send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
}

void handle_metrics_route(int client_fd, const http::HttpReplyContext &cors,
                          const PoolStatusSnapshot &snap, bool keep_awake_active)
{
	std::ostringstream out;
	out << "# HELP cinder_router_loaded_models Number of loaded/loading models in the "
	       "router pool.\n"
	    << "# TYPE cinder_router_loaded_models gauge\n"
	    << "cinder_router_loaded_models " << snap.loaded_count << "\n"
	    << "# HELP cinder_router_reserved_bytes Reserved memory bytes per device "
	       "pool.\n"
	    << "# TYPE cinder_router_reserved_bytes gauge\n"
	    << "cinder_router_reserved_bytes{device=\"metal\"} " << snap.metal_reserved_bytes
	    << "\n"
	    << "cinder_router_reserved_bytes{device=\"hip\"} " << snap.hip_reserved_bytes << "\n"
	    << "# HELP cinder_router_evictions_total Pressure LRU evictions performed.\n"
	    << "# TYPE cinder_router_evictions_total counter\n"
	    << "cinder_router_evictions_total " << snap.evictions_total << "\n"
	    << "# HELP cinder_router_cold_loads_total Successful child cold loads.\n"
	    << "# TYPE cinder_router_cold_loads_total counter\n"
	    << "cinder_router_cold_loads_total " << snap.cold_loads_total << "\n"
	    << "# HELP cinder_router_cold_load_seconds_sum Total seconds spent in child "
	       "cold loads.\n"
	    << "# TYPE cinder_router_cold_load_seconds_sum counter\n"
	    << "cinder_router_cold_load_seconds_sum " << snap.cold_load_seconds_sum << "\n"
	    << "# HELP cinder_router_load_failures_total Failed child starts.\n"
	    << "# TYPE cinder_router_load_failures_total counter\n"
	    << "cinder_router_load_failures_total " << snap.load_failures_total << "\n"
	    << "# HELP cinder_router_crashes_total Detected child crashes.\n"
	    << "# TYPE cinder_router_crashes_total counter\n"
	    << "cinder_router_crashes_total " << snap.crashes_total << "\n"
	    << "# HELP cinder_router_keep_awake_active 1 while the router holds a power "
	       "assertion that prevents idle system sleep.\n"
	    << "# TYPE cinder_router_keep_awake_active gauge\n"
	    << "cinder_router_keep_awake_active " << (keep_awake_active ? 1 : 0) << "\n";
	send_http_response(client_fd, 200, "text/plain; version=0.0.4; charset=utf-8", out.str(),
	                   cors);
}

void handle_models_load_route(int client_fd, const http::HttpReplyContext &cors,
                              const http::HttpRequest &req, const RouterConfig &cfg,
                              DevicePoolManager &pool, ActiveKeepAwake *keep_awake)
{
	if (req.method != "POST") {
		send_error_json(client_fd, 405, false, "invalid_request_error",
		                "method_not_allowed", "invalid_request_error", "method not allowed",
		                cors);
		return;
	}
	JsonValue body;
	const JsonValue *mv = nullptr;
	if (json_parse(req.body, body) != 0 || !body.is_object() || !(mv = body.find("model")) ||
	    !mv->is_string() || mv->as_string().empty()) {
		send_error_json(client_fd, 400, false, "invalid_request_error", "model_required",
		                "invalid_request_error", "field 'model' is required", cors);
		return;
	}
	const std::string requested = mv->as_string();
	const RouterModelConfig *m = nullptr;
	const RouterProfile *prof = nullptr;
	if (!resolve_router_model_name(cfg, requested, m, prof)) {
		send_error_json(client_fd, 404, false, "invalid_request_error", "model_not_found",
		                "not_found_error", "unknown model: " + requested, cors);
		return;
	}
	const ActiveKeepAwake::Lease keep_awake_load =
		keep_awake ? keep_awake->acquire_lease() : ActiveKeepAwake::Lease{};
	AcquireResult acq = pool.acquire(m->id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
	if (!acq.ok()) {
		const int st = (acq.error == AcquireError::NotFound)     ? 404
		               : (acq.error == AcquireError::LoadFailed) ? 502
		                                                         : 503;
		send_error_json(client_fd, st, false, "server_error", acquire_error_name(acq.error),
		                "overloaded_error", acq.message, cors);
		return;
	}
	acq.lease.release();
	(void)keep_awake_load;
	JsonValue resp = JsonValue::make_object();
	resp["status"] = "ready";
	resp["model"] = m->id;
	resp["cold_load"] = acq.cold_load;
	resp["evicted"] = static_cast<int64_t>(acq.evicted);
	resp["plan"] = fit_plan_to_json(acq.plan);
	send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
}

void handle_models_unload_route(int client_fd, const http::HttpReplyContext &cors,
                                const http::HttpRequest &req, const RouterConfig &cfg,
                                DevicePoolManager &pool)
{
	if (req.method != "POST") {
		send_error_json(client_fd, 405, false, "invalid_request_error",
		                "method_not_allowed", "invalid_request_error", "method not allowed",
		                cors);
		return;
	}
	JsonValue body;
	const JsonValue *mv = nullptr;
	if (json_parse(req.body, body) != 0 || !body.is_object() || !(mv = body.find("model")) ||
	    !mv->is_string() || mv->as_string().empty()) {
		send_error_json(client_fd, 400, false, "invalid_request_error", "model_required",
		                "invalid_request_error", "field 'model' is required", cors);
		return;
	}
	const std::string requested = mv->as_string();
	const JsonValue *fv = body.find("force");
	const bool force = fv && fv->is_bool() && fv->as_bool();
	const RouterModelConfig *m = nullptr;
	const RouterProfile *prof = nullptr;
	if (!resolve_router_model_name(cfg, requested, m, prof)) {
		send_error_json(client_fd, 404, false, "invalid_request_error", "model_not_found",
		                "not_found_error", "unknown model: " + requested, cors);
		return;
	}
	std::string uerr;
	int urc = pool.unload_model(m->id, force, &uerr);
	if (urc == -EBUSY) {
		send_error_json(client_fd, 409, false, "invalid_request_error", "model_busy",
		                "invalid_request_error",
		                uerr.empty() ? "cannot unload model while requests are active"
		                             : uerr,
		                cors);
		return;
	}
	if (urc != 0) {
		send_error_json(client_fd, urc == -ENOENT ? 404 : 500, false, "server_error",
		                "unload_failed", "api_error", uerr.empty() ? "unload failed" : uerr,
		                cors);
		return;
	}
	JsonValue resp = JsonValue::make_object();
	resp["status"] = "unloaded";
	resp["model"] = m->id;
	send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
}

void handle_memory_release_route(int client_fd, const http::HttpReplyContext &cors,
                                 const http::HttpRequest &req, DevicePoolManager &pool)
{
	if (req.method != "POST") {
		send_error_json(client_fd, 405, false, "invalid_request_error",
		                "method_not_allowed", "invalid_request_error", "method not allowed",
		                cors);
		return;
	}
	std::string device_scope = "all";
	bool include_pinned = false;
	if (!trim_ws(req.body).empty()) {
		JsonValue body;
		if (json_parse(req.body, body) != 0 || !body.is_object()) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "invalid_json", "invalid_request_error",
			                "expected JSON object body", cors);
			return;
		}
		if (const JsonValue *dv = body.find("device")) {
			if (!dv->is_string()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_device", "invalid_request_error",
				                "device must be 'all', 'metal', or 'hip'", cors);
				return;
			}
			device_scope = dv->as_string();
		}
		if (const JsonValue *pv = body.find("include_pinned")) {
			if (!pv->is_bool()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_param", "invalid_request_error",
				                "include_pinned must be a boolean", cors);
				return;
			}
			include_pinned = pv->as_bool();
		}
	}
	ReleaseReport rep = pool.release_memory(device_scope, include_pinned);
	if (!rep.error.empty()) {
		send_error_json(client_fd, 400, false, "invalid_request_error", "invalid_device",
		                "invalid_request_error", rep.error, cors);
		return;
	}
	auto to_arr = [](const std::vector<std::string> &v) {
		JsonValue a = JsonValue::make_array();
		for (const auto &s : v)
			a.push_back(s);
		return a;
	};
	JsonValue resp = JsonValue::make_object();
	resp["status"] = "ok";
	resp["released"] = to_arr(rep.released);
	resp["skipped_busy"] = to_arr(rep.skipped_busy);
	resp["skipped_pinned"] = to_arr(rep.skipped_pinned);
	send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
}

void handle_router_reload_route(int client_fd, const http::HttpReplyContext &cors,
                                const http::HttpRequest &req, CinderRouterServer &server)
{
	if (req.method != "POST") {
		send_error_json(client_fd, 405, false, "invalid_request_error",
		                "method_not_allowed", "invalid_request_error", "method not allowed",
		                cors);
		return;
	}
	std::string rerr;
	int rrc2 = server.reload_config(&rerr);
	if (rrc2 != 0) {
		const int st = (rrc2 == -EINVAL || rrc2 == -ENOENT || rrc2 == -EFBIG) ? 400 : 500;
		send_error_json(client_fd, st, false, "invalid_request_error", "reload_failed",
		                "invalid_request_error",
		                rerr.empty() ? "config reload failed" : rerr, cors);
		return;
	}
	const RouterConfig cur = server.copy_config();
	JsonValue resp = JsonValue::make_object();
	resp["status"] = "reloaded";
	resp["configured_models"] = static_cast<int64_t>(cur.models.size());
	send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
}

} /* namespace cinder::cli::router_internal */
