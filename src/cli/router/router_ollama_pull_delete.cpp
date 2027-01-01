/*
 * Cinder CLI: src/cli/router/router_ollama_pull_delete.cpp
 *
 * Ollama /api/pull and /api/delete lifecycle handlers and conflict-key helpers.
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/keep_awake.h"
#include "base/ollama_protocol.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_models.h"
#include "cli/cinder_ollama_store.h"
#include "cli/cinder_router_config.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::cli
{

using namespace router_internal;

namespace
{

std::string canonical_path_for_compare(const std::string &p)
{
	if (p.empty())
		return {};
	std::string out;
	if (char *rp = ::realpath(p.c_str(), nullptr)) {
		out = rp;
		std::free(rp);
	} else {
		out = p;
	}
	while (out.size() > 1u && out.back() == '/')
		out.pop_back();
	return out;
}

bool path_equals_or_inside(const std::string &child, const std::string &dir)
{
	if (child.empty() || dir.empty())
		return false;
	if (child == dir)
		return true;
	return child.size() > dir.size() && child.compare(0u, dir.size(), dir) == 0 &&
	       child[dir.size()] == '/';
}

std::string normalize_model_key_for_lock(std::string_view id)
{
	std::string repo;
	std::string rev;
	std::string filter;
	if (parse_hf_model_ref(std::string(id), repo, rev, filter))
		return normalize_hf_pull_key(repo, filter);
	std::string lower;
	lower.reserve(id.size());
	for (unsigned char c : id)
		lower.push_back(static_cast<char>(std::tolower(c)));
	return lower;
}

bool pull_delete_keys_conflict(const std::string &a, const std::string &b)
{
	if (a == b)
		return true;
	const bool a_has_colon = (a.find(':') != std::string::npos);
	const bool b_has_colon = (b.find(':') != std::string::npos);
	if (!a_has_colon && b_has_colon && b.size() > a.size() && b.compare(0u, a.size(), a) == 0 &&
	    b[a.size()] == ':') {
		return true;
	}
	if (!b_has_colon && a_has_colon && a.size() > b.size() && a.compare(0u, b.size(), b) == 0 &&
	    a[b.size()] == ':') {
		return true;
	}
	return false;
}

} /* namespace */

void CinderRouterServer::handle_ollama_pull(int client_fd, const http::HttpReplyContext &cors,
                                            const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors);
		return;
	}
	OllamaPullRequest pr;
	std::string perr;
	if (parse_ollama_pull_request(j, pr, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr, cors);
		return;
	}

	std::string repo;
	std::string rev;
	std::string file_filter;
	if (!parse_hf_model_ref(pr.model, repo, rev, file_filter)) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_model_ref", "invalid_request_error",
		                    "invalid Hugging Face model reference: " + pr.model, cors);
		return;
	}

	const std::string pull_key = normalize_hf_pull_key(repo, file_filter);
	{
		std::lock_guard<std::mutex> lk(api_pull_mu_);
		for (const auto &k : active_api_pulls_) {
			if (pull_delete_keys_conflict(k, pull_key)) {
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama,
				                    "conflict", "pull_in_progress", "conflict",
				                    "pull already in progress for " + pr.model,
				                    cors);
				return;
			}
		}
		for (const auto &k : active_api_deletes_) {
			if (pull_delete_keys_conflict(k, pull_key)) {
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama,
				                    "conflict", "delete_in_progress", "conflict",
				                    "delete already in progress for " + pr.model,
				                    cors);
				return;
			}
		}
		active_api_pulls_.insert(pull_key);
	}
	struct PullKeyGuard {
		std::mutex &mu;
		std::set<std::string> &active;
		std::string key;
		~PullKeyGuard()
		{
			std::lock_guard<std::mutex> lk(mu);
			active.erase(key);
		}
	} pull_guard{api_pull_mu_, active_api_pulls_, pull_key};
	const ActiveKeepAwake::Lease keep_awake_pull = keep_awake_lease();

	const RouterConfig cfg = copy_config();
	PullModelOptions popts;
	popts.repo_spec = rev.empty() ? repo : (repo + "@" + rev);
	popts.file_pattern = file_filter;
	popts.models_dir = cfg.models_dir.empty() ? default_models_dir() : cfg.models_dir;
	popts.install_signal_handlers = false;
	popts.should_cancel = [this, client_fd]() {
		return stop_requested_.load(std::memory_order_acquire) ||
		       http::peer_disconnected(client_fd);
	};

	auto send_chunk = [&](const std::string &line) -> bool {
		return http::send_chunked_frame(client_fd, line);
	};

	const PullModelFn &pull_fn =
		opts_.pull_model_fn ? opts_.pull_model_fn : PullModelFn(pull_hf_model);

	if (pr.stream) {
		if (!http::send_sse_headers(client_fd, cors, "application/x-ndjson"))
			return;

		bool client_ok = true;
		CachedModel pulled;
		std::vector<std::string> choices;
		std::string err;
		const int rc = pull_fn(
			popts,
			[&](const PullProgressEvent &ev) -> bool {
				if (ev.status == "success")
					return true; /* emit after catalog refresh */
				const std::string line =
					format_ollama_pull_status(ev.status, ev.digest, ev.total,
			                                          ev.completed) +
					"\n";
				if (!send_chunk(line)) {
					client_ok = false;
					return false;
				}
				return true;
			},
			&pulled, &choices, &err);
		if (!client_ok || rc == -ECANCELED)
			return;
		if (rc != 0) {
			std::string msg = err.empty() ? "model pull failed" : err;
			if (rc == -EAGAIN && !choices.empty()) {
				msg += " (specify owner/repo:<quant>, e.g. " + choices.front() +
				       ")";
			}
			(void)send_chunk(format_ollama_error(msg) + "\n");
			(void)http::send_chunked_eof(client_fd);
			return;
		}
		std::string rerr;
		int rrc = 0;
		{
			std::lock_guard<std::mutex> llk(lifecycle_mu_);
			rrc = refresh_discovered_catalog(&rerr);
		}
		if (rrc != 0) {
			const std::string msg =
				rerr.empty() ? "failed to register pulled model in catalog" : rerr;
			(void)send_chunk(format_ollama_error(msg) + "\n");
			(void)http::send_chunked_eof(client_fd);
			return;
		}
		(void)send_chunk(format_ollama_status("success") + "\n");
		(void)http::send_chunked_eof(client_fd);
		return;
	}

	/* stream: false */
	CachedModel pulled;
	std::vector<std::string> choices;
	std::string err;
	const int rc = pull_fn(popts, nullptr, &pulled, &choices, &err);
	if (rc == -ECANCELED)
		return;
	if (rc != 0) {
		std::string msg = err.empty() ? "model pull failed" : err;
		if (rc == -EAGAIN && !choices.empty())
			msg += " (specify owner/repo:<quant>, e.g. " + choices.front() + ")";
		const int status = (rc == -EINVAL || rc == -EAGAIN) ? 400 : 502;
		send_error_envelope(client_fd, status, ErrorEnvelope::Ollama,
		                    "invalid_request_error", "pull_failed", "api_error", msg, cors);
		return;
	}
	std::string rerr;
	int rrc = 0;
	{
		std::lock_guard<std::mutex> llk(lifecycle_mu_);
		rrc = refresh_discovered_catalog(&rerr);
	}
	if (rrc != 0) {
		send_error_envelope(
			client_fd, 500, ErrorEnvelope::Ollama, "server_error",
			"catalog_refresh_failed", "api_error",
			rerr.empty() ? "failed to register pulled model in catalog" : rerr, cors);
		return;
	}
	send_http_response(client_fd, 200, "application/json", format_ollama_status("success"),
	                   cors);
}

void CinderRouterServer::handle_ollama_delete(int client_fd, const http::HttpReplyContext &cors,
                                              const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors);
		return;
	}
	OllamaDeleteRequest dr;
	std::string perr;
	if (parse_ollama_delete_request(j, dr, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr, cors);
		return;
	}

	std::lock_guard<std::mutex> llk(lifecycle_mu_);

	/* 1. Custom overlay in OllamaModelStore (base weights untouched). */
	if (ollama_store_) {
		bool removed = false;
		std::string serr;
		const int erc = ollama_store_->erase(dr.model, &removed, &serr);
		if (erc != 0) {
			send_error_envelope(
				client_fd, 500, ErrorEnvelope::Ollama, "server_error",
				"store_error", "api_error",
				serr.empty() ? "failed to update custom model store" : serr, cors);
			return;
		}
		if (removed) {
			send_http_response(client_fd, 200, "application/json", "{}", cors);
			return;
		}
	}

	const RouterConfig cfg = copy_config();
	const std::string req_norm_key = normalize_model_key_for_lock(dr.model);

	auto ref_matches_delete = [&](const std::string &ref) -> bool {
		return !ref.empty() &&
		       (ref == dr.model || normalize_model_key_for_lock(ref) == req_norm_key);
	};
	auto find_protecting_explicit_model =
		[&](const RouterConfig &check_cfg,
	            const std::optional<CachedModel> &cm) -> std::string {
		const std::string cm_entry =
			cm.has_value() ? canonical_path_for_compare(cm->entry_path) : std::string();
		const std::string cm_dir =
			(cm.has_value() && !check_cfg.models_dir.empty())
				? canonical_path_for_compare(check_cfg.models_dir + "/" +
		                                             cm->dir_name)
				: std::string();
		for (const auto &m : check_cfg.models) {
			if (m.discovered)
				continue;
			bool matches = (m.id == dr.model || ref_matches_delete(m.model) ||
			                ref_matches_delete(m.draft_model) ||
			                ref_matches_delete(m.mtp_model) ||
			                ref_matches_delete(m.dflash2_model) ||
			                ref_matches_delete(m.eagle3_model) ||
			                ref_matches_delete(m.mmproj));
			for (const auto &a : m.aliases) {
				if (a == dr.model)
					matches = true;
			}
			if (matches)
				return m.id;
			if (cm.has_value()) {
				const std::string *paths[] = {
					&m.model_path,        &m.draft_model_path,
					&m.mtp_model_path,    &m.dflash2_model_path,
					&m.eagle3_model_path, &m.mmproj_path};
				for (const std::string *p : paths) {
					if (p->empty())
						continue;
					const std::string mp = canonical_path_for_compare(*p);
					if (mp == cm_entry || path_equals_or_inside(mp, cm_dir))
						return m.id;
				}
			}
		}
		return {};
	};

	/* 2. Resolve cached model candidate and refuse explicit router.toml [[models]] entries
	 * (by id, alias, model/auxiliary refs, or canonical main/auxiliary weight paths). */
	std::string target_id;
	std::optional<CachedModel> matched_cached;
	for (const auto &m : cfg.models) {
		if (m.discovered && m.id == dr.model) {
			target_id = m.id;
			break;
		}
	}
	if (!cfg.models_dir.empty()) {
		for (const CachedModel &cm : list_cached_models(cfg.models_dir)) {
			if (cm.id == dr.model) {
				matched_cached = cm;
				if (target_id.empty())
					target_id = cm.id;
				break;
			}
		}
	}
	if (const std::string prot = find_protecting_explicit_model(cfg, matched_cached);
	    !prot.empty()) {
		send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
		                    "configured_model_protected", "conflict",
		                    "cannot delete model '" + dr.model + "' backing '" + prot +
		                            "' configured in router.toml",
		                    cors);
		return;
	}
	if (target_id.empty()) {
		send_error_envelope(client_fd, 404, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "model '" + dr.model + "' not found", cors);
		return;
	}

	/* Coordinate with concurrent pulls/deletes under api_pull_mu_ using normalized keys. */
	const std::string del_key = normalize_model_key_for_lock(target_id);
	{
		std::lock_guard<std::mutex> plk(api_pull_mu_);
		for (const auto &k : active_api_pulls_) {
			if (pull_delete_keys_conflict(k, del_key)) {
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama,
				                    "conflict", "pull_in_progress", "conflict",
				                    "cannot delete model '" + target_id +
				                            "' while pull is in progress",
				                    cors);
				return;
			}
		}
		for (const auto &k : active_api_deletes_) {
			if (pull_delete_keys_conflict(k, del_key)) {
				send_error_envelope(
					client_fd, 409, ErrorEnvelope::Ollama, "conflict",
					"delete_in_progress", "conflict",
					"delete already in progress for '" + target_id + "'", cors);
				return;
			}
		}
		active_api_deletes_.insert(del_key);
	}
	struct DeleteKeyGuard {
		std::mutex &mu;
		std::set<std::string> &active;
		std::string key;
		~DeleteKeyGuard()
		{
			std::lock_guard<std::mutex> lk(mu);
			active.erase(key);
		}
	} del_guard{api_pull_mu_, active_api_deletes_, del_key};

	/* Refuse if custom overlays still depend on this base model. */
	if (ollama_store_) {
		const auto deps = ollama_store_->dependents_of(target_id);
		if (!deps.empty()) {
			std::string list;
			for (size_t i = 0u; i < deps.size(); ++i) {
				if (i > 0u)
					list += ", ";
				list += deps[i];
			}
			send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
			                    "model_has_dependents", "conflict",
			                    "cannot delete model '" + target_id +
			                            "': referenced by custom model(s): " + list,
			                    cors);
			return;
		}
	}

	/* Hold reload_mu_ across re-check -> detach -> busy check -> disk removal -> catalog sync so
	 * concurrent SIGHUP / POST /v1/router/reload cannot protect or re-add the model while its
	 * files are being deleted. Lock order remains lifecycle_mu_ -> reload_mu_ -> (pool / cfg_mu_). */
	std::unique_lock<std::mutex> rlk(reload_mu_);
	RouterConfig next = copy_config();
	if (const std::string prot = find_protecting_explicit_model(next, matched_cached);
	    !prot.empty()) {
		rlk.unlock();
		send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
		                    "configured_model_protected", "conflict",
		                    "cannot delete model '" + dr.model + "' backing '" + prot +
		                            "' configured in router.toml",
		                    cors);
		return;
	}
	bool in_pool = false;
	for (const auto &m : next.models) {
		if (m.discovered && m.id == target_id) {
			in_pool = true;
			break;
		}
	}

	if (in_pool) {
		const PoolStatusSnapshot snap = pool_->snapshot();
		for (const auto &sl : snap.slots) {
			if (sl.id == target_id) {
				if (sl.pinned) {
					rlk.unlock();
					send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama,
					                    "conflict", "model_pinned", "conflict",
					                    "cannot delete pinned model '" +
					                            target_id + "'",
					                    cors);
					return;
				}
				if (sl.active_requests > 0u || sl.state == SlotState::Loading) {
					rlk.unlock();
					send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama,
					                    "conflict", "model_busy", "conflict",
					                    "model '" + target_id +
					                            "' is currently busy",
					                    cors);
					return;
				}
				break;
			}
		}

		std::string droperr;
		next.models.erase(std::remove_if(next.models.begin(), next.models.end(),
		                                 [&](const RouterModelConfig &m) {
							 return m.discovered && m.id == target_id;
						 }),
		                  next.models.end());
		const int droprc = pool_->reload_config(next, &droperr);
		if (droprc != 0) {
			rlk.unlock();
			send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
			                    "delete_failed", "api_error",
			                    droperr.empty() ? "failed to detach model before delete"
			                                    : droperr,
			                    cors);
			return;
		}
		{
			std::lock_guard<std::mutex> clk(cfg_mu_);
			cfg_ = std::move(next);
		}
		/* If a request raced in right before reload_config(), the dropped slot remains draining:
		 * restore catalog membership and return 409 instead of deleting files underneath it. */
		const PoolStatusSnapshot post = pool_->snapshot();
		for (const auto &sl : post.slots) {
			if (sl.id == target_id) {
				(void)refresh_discovered_catalog_locked();
				rlk.unlock();
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama,
				                    "conflict", "model_busy", "conflict",
				                    "model '" + target_id + "' is currently busy",
				                    cors);
				return;
			}
		}
	}

	std::string rerr;
	const int rrc = remove_cached_model(cfg.models_dir, target_id, &rerr);
	(void)refresh_discovered_catalog_locked();
	rlk.unlock();
	if (rrc == -ENOENT) {
		send_error_envelope(client_fd, 404, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "model '" + target_id + "' not found in cache", cors);
		return;
	}
	if (rrc != 0) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "delete_failed", "api_error",
		                    rerr.empty() ? "failed to delete cached model" : rerr, cors);
		return;
	}
	send_http_response(client_fd, 200, "application/json", "{}", cors);
}

} /* namespace cinder::cli */
