/*
 * Cinder server: /slots, /tokenize, /detokenize, and slot save-directory helpers.
 */
#include "server/internal/server_impl.h"
#include "runtime/cache/prefix_cache.h"
#include "runtime/cache/prefix_disk_store.h"
#include "server/routes/server_ollama.h"
#include "server/routes/server_openai.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder
{
using namespace server_internal;

namespace server_internal
{
std::string strip_slot_dir_slashes(std::string p)
{
	while (p.size() > 1u && p.back() == '/')
		p.pop_back();
	return p;
}

int ensure_slot_save_directory(const std::string &raw_dir, bool allow_create, std::string *err)
{
	const std::string dir = strip_slot_dir_slashes(raw_dir);
	if (dir.empty()) {
		if (err)
			*err = "--slot-save-path must not be empty";
		return -EINVAL;
	}
	struct stat st{};
	if (::lstat(dir.c_str(), &st) != 0) {
		if (errno != ENOENT) {
			const int e = errno;
			if (err)
				*err = "stat failed on --slot-save-path: " + dir;
			return -e;
		}
		if (!allow_create) {
			if (err)
				*err = "--slot-save-path directory no longer exists: " + dir;
			return -ENOENT;
		}
		std::error_code ec;
		std::filesystem::create_directories(dir, ec);
		if (ec) {
			if (err)
				*err = "failed to create --slot-save-path '" + dir +
				       "': " + ec.message();
			return -EIO;
		}
		if (::lstat(dir.c_str(), &st) != 0) {
			const int e = errno;
			if (err)
				*err = "stat failed after creating --slot-save-path: " + dir;
			return -e;
		}
	}
	if (S_ISLNK(st.st_mode)) {
		if (err)
			*err = "--slot-save-path must not be a symlink: " + dir;
		return -ELOOP;
	}
	if (!S_ISDIR(st.st_mode)) {
		if (err)
			*err = "--slot-save-path is not a directory: " + dir;
		return -ENOTDIR;
	}
	if (st.st_uid != ::geteuid()) {
		if (err)
			*err = "--slot-save-path must be owned by the current user: " + dir;
		return -EACCES;
	}
	if ((st.st_mode & 0777) != 0700) {
		if (::chmod(dir.c_str(), 0700) != 0) {
			const int e = errno;
			if (err)
				*err = "chmod 0700 failed on --slot-save-path '" + dir +
				       "': " + std::strerror(e);
			return -e;
		}
		if (::lstat(dir.c_str(), &st) != 0 || S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode) ||
		    st.st_uid != ::geteuid() || (st.st_mode & 0777) != 0700) {
			if (err)
				*err = "--slot-save-path validation failed after chmod 0700: " +
				       dir;
			return -EINVAL;
		}
	}
	return 0;
}

} /* namespace server_internal */

void CinderServer::handle_tokenize(int fd, const std::string &body,
                                   const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx))
		return;
	const JsonValue *content = j.find("content");
	if (!content || content->is_null())
		content = j.find("prompt");
	if (!content || !content->is_string()) {
		send_json_error(fd, 400, "'content' must be a string", reply_ctx);
		return;
	}
	bool add_special = false, with_pieces = false;
	for (const auto &[key, dst] :
	     {std::pair<const char *, bool *>{"add_special", &add_special},
	      std::pair<const char *, bool *>{"with_pieces", &with_pieces}}) {
		if (const JsonValue *v = j.find(key); v && !v->is_null()) {
			if (!v->is_bool()) {
				send_json_error(fd, 400,
				                std::string("'") + key + "' must be a boolean",
				                reply_ctx);
				return;
			}
			*dst = v->as_bool(false);
		}
	}
	const std::vector<int32_t> ids =
		engine_.tokenizer().encode(content->as_string(), add_special);
	const size_t cap =
		static_cast<size_t>(std::max<uint32_t>(engine_.options().context_len, 1u)) * 2u;
	if (ids.size() > cap) {
		send_json_error(fd, 400,
		                "'content' tokenizes to more than " + std::to_string(cap) +
		                        " tokens",
		                reply_ctx);
		return;
	}
	JsonValue tokens = JsonValue::make_array();
	JsonValue pieces = JsonValue::make_array();
	for (int32_t id : ids) {
		tokens.push_back(static_cast<int64_t>(id));
		if (with_pieces) {
			JsonValue pc = JsonValue::make_object();
			pc["id"] = static_cast<int64_t>(id);
			pc["piece"] = openai_utf8_lossy(engine_.tokenizer().decode_token(id));
			pieces.push_back(std::move(pc));
		}
	}
	JsonValue root = JsonValue::make_object();
	root["tokens"] = std::move(tokens);
	root["count"] = static_cast<int64_t>(ids.size());
	if (with_pieces)
		root["pieces"] = std::move(pieces);
	send_http_response(fd, 200, "application/json", json_stringify(root), reply_ctx);
}

void CinderServer::handle_detokenize(int fd, const std::string &body,
                                     const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx))
		return;
	const JsonValue *tv = j.find("tokens");
	if (!tv || !tv->is_array()) {
		send_json_error(fd, 400, "'tokens' must be an array of token ids", reply_ctx);
		return;
	}
	const uint32_t vocab = engine_.config().vocab_size;
	const size_t cap =
		static_cast<size_t>(std::max<uint32_t>(engine_.options().context_len, 1u)) * 2u;
	if (tv->as_array().size() > cap) {
		send_json_error(fd, 400,
		                "'tokens' accepts at most " + std::to_string(cap) + " entries",
		                reply_ctx);
		return;
	}
	std::string text;
	for (size_t i = 0u; i < tv->as_array().size(); i++) {
		int64_t id = 0;
		if (!openai_json_integer(tv->as_array()[i], id) || id < 0 ||
		    id >= static_cast<int64_t>(vocab)) {
			send_json_error(fd, 400,
			                "'tokens[" + std::to_string(i) +
			                        "]' must be an integer in [0, " +
			                        std::to_string(vocab) + ")",
			                reply_ctx);
			return;
		}
		text += engine_.tokenizer().decode_token(static_cast<int32_t>(id));
	}
	JsonValue root = JsonValue::make_object();
	root["content"] = openai_utf8_lossy(text);
	send_http_response(fd, 200, "application/json", json_stringify(root), reply_ctx);
}

void CinderServer::handle_slots_list(int fd, const http::HttpReplyContext &reply_ctx)
{
	const Phase ph = phase_.load(std::memory_order_acquire);
	if (ph == Phase::Dormant) {
		send_http_response(fd, 200, "application/json", "[]", reply_ctx);
		return;
	}
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/false)) {
		send_json_error(fd, 503, "server not ready", reply_ctx, "service_unavailable");
		return;
	}
	const auto slots = engine_.list_slot_statuses();
	JsonValue arr = JsonValue::make_array();
	for (const auto &st : slots) {
		JsonValue o = JsonValue::make_object();
		o["id"] = static_cast<int64_t>(st.id);
		o["is_processing"] = st.is_processing;
		o["n_ctx"] = static_cast<int64_t>(st.n_ctx);
		o["id_task"] = static_cast<int64_t>(st.id_task);
		o["n_past"] = static_cast<int64_t>(st.n_past);
		o["n_decoded"] = static_cast<int64_t>(st.n_decoded);
		o["has_snapshot"] = st.has_snapshot;
		o["snapshot_tokens"] = static_cast<int64_t>(st.snapshot_tokens);
		arr.push_back(std::move(o));
	}
	send_http_response(fd, 200, "application/json", json_stringify(arr), reply_ctx);
}

void CinderServer::handle_slot_action(int fd, const std::string &slot_id_str,
                                      const std::string &query, const std::string &body,
                                      const http::HttpReplyContext &reply_ctx)
{
	if (slot_id_str.empty()) {
		send_json_error(fd, 400, "invalid slot id", reply_ctx);
		return;
	}
	for (unsigned char c : slot_id_str) {
		if (c < '0' || c > '9') {
			send_json_error(fd, 400, "slot id must be a non-negative integer",
			                reply_ctx);
			return;
		}
	}
	char *endp = nullptr;
	errno = 0;
	const unsigned long raw_id = std::strtoul(slot_id_str.c_str(), &endp, 10);
	if (errno != 0 || !endp || *endp != '\0' || raw_id > UINT32_MAX) {
		send_json_error(fd, 400, "invalid slot id", reply_ctx);
		return;
	}
	const uint32_t slot_id = static_cast<uint32_t>(raw_id);

	std::string action;
	if (!find_query_param(query, "action", action) ||
	    (action != "save" && action != "restore" && action != "erase")) {
		send_json_error(fd, 400, "query parameter 'action' must be save, restore, or erase",
		                reply_ctx);
		return;
	}

	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/false)) {
		send_json_error(fd, 503, "engine not resident", reply_ctx, "service_unavailable");
		return;
	}
	if (slot_id >= engine_.max_batch_slots()) {
		send_json_error(fd, 400, "slot id out of range", reply_ctx);
		return;
	}

	if (action == "erase") {
		uint32_t erased = 0u;
		const int rc = engine_.erase_slot_snapshot(slot_id, erased);
		if (rc == -EBUSY) {
			send_json_error(fd, 409, "slot is currently processing", reply_ctx,
			                "conflict");
			return;
		}
		if (rc != 0) {
			send_json_error(fd, 400, "failed to erase slot", reply_ctx);
			return;
		}
		JsonValue resp = JsonValue::make_object();
		resp["id_slot"] = static_cast<int64_t>(slot_id);
		resp["n_erased"] = static_cast<int64_t>(erased);
		send_http_response(fd, 200, "application/json", json_stringify(resp), reply_ctx);
		return;
	}

	if (opts_.slot_save_path.empty()) {
		send_json_error(fd, 501, "slot save/restore requires --slot-save-path", reply_ctx,
		                "not_implemented");
		return;
	}

	JsonValue j;
	std::string jerr;
	if (json_parse(body, j, &jerr) != 0 || !j.is_object()) {
		send_json_error(fd, 400, jerr.empty() ? "request body must be a JSON object" : jerr,
		                reply_ctx);
		return;
	}
	const JsonValue *fv = j.find("filename");
	if (!fv || !fv->is_string() || !is_valid_slot_filename(fv->as_string())) {
		send_json_error(fd, 400,
		                "'filename' must be a safe basename (1..128 chars, [A-Za-z0-9._-], "
		                "no '..' or '/')",
		                reply_ctx);
		return;
	}
	std::string dir_err;
	if (const int drc = ensure_slot_save_directory(opts_.slot_save_path, /*allow_create=*/false,
	                                               &dir_err);
	    drc != 0) {
		const int http_code = (drc == -ELOOP || drc == -ENOTDIR) ? 400 : 500;
		send_json_error(fd, http_code,
		                dir_err.empty() ? "slot save directory validation failed" : dir_err,
		                reply_ctx,
		                http_code == 400 ? "invalid_request_error" : "server_error");
		return;
	}
	const std::string &filename = fv->as_string();
	const std::string full_path = opts_.slot_save_path + "/" + filename;
	const auto t0 = std::chrono::steady_clock::now();

	if (action == "save") {
		std::shared_ptr<const PrefixCacheEntry> snap;
		const int grc = engine_.get_slot_snapshot(slot_id, snap);
		if (grc == -EBUSY) {
			send_json_error(fd, 409, "slot is currently processing", reply_ctx,
			                "conflict");
			return;
		}
		if (grc == -ENOENT || !snap) {
			send_json_error(fd, 404, "slot has no snapshot to save", reply_ctx,
			                "not_found_error");
			return;
		}
		uint64_t n_written = 0u;
		std::string io_err;
		const int wrc = write_cpx_file(full_path, engine_.prefix_namespace_hash(),
		                               engine_.prefix_portable_pure_kv(), snap->tokens,
		                               snap->primary_snap, snap->secondary_snap, &n_written,
		                               &io_err);
		if (wrc != 0) {
			const int http_code = (wrc == -EINVAL || wrc == -ELOOP) ? 400 : 500;
			send_json_error(
				fd, http_code,
				io_err.empty() ? "failed to save slot snapshot" : io_err, reply_ctx,
				http_code == 400 ? "invalid_request_error" : "server_error");
			return;
		}
		const double ms = std::chrono::duration<double, std::milli>(
					  std::chrono::steady_clock::now() - t0)
		                          .count();
		JsonValue timings = JsonValue::make_object();
		timings["save_ms"] = ms;
		JsonValue resp = JsonValue::make_object();
		resp["id_slot"] = static_cast<int64_t>(slot_id);
		resp["filename"] = filename;
		resp["n_saved"] = static_cast<int64_t>(snap->tokens.size());
		resp["n_written"] = static_cast<int64_t>(n_written);
		resp["timings"] = std::move(timings);
		send_http_response(fd, 200, "application/json", json_stringify(resp), reply_ctx);
		return;
	}

	/* action == "restore" */
	std::vector<int32_t> tokens;
	StateSnapshot pri, sec;
	uint64_t n_read = 0u;
	std::string io_err;
	const int rrc = read_cpx_file(full_path, engine_.prefix_namespace_hash(), tokens, pri, sec,
	                              &n_read, &io_err);
	if (rrc == -ENOENT) {
		send_json_error(fd, 404, "slot snapshot file not found: " + filename, reply_ctx,
		                "not_found_error");
		return;
	}
	if (rrc == -EINVAL || rrc == -ELOOP) {
		send_json_error(fd, 400,
		                io_err.empty() ? "incompatible or invalid slot snapshot file"
		                               : io_err,
		                reply_ctx);
		return;
	}
	if (rrc != 0) {
		send_json_error(fd, 500, io_err.empty() ? "failed to read slot snapshot" : io_err,
		                reply_ctx, "server_error");
		return;
	}
	uint32_t n_restored = 0u;
	const int irc = engine_.install_slot_snapshot(slot_id, std::move(tokens), std::move(pri),
	                                              std::move(sec), n_restored);
	if (irc == -EBUSY) {
		send_json_error(fd, 409, "slot is currently processing", reply_ctx, "conflict");
		return;
	}
	if (irc != 0) {
		send_json_error(fd, 500, "failed to install slot snapshot", reply_ctx,
		                "server_error");
		return;
	}
	const double ms =
		std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
			.count();
	JsonValue timings = JsonValue::make_object();
	timings["restore_ms"] = ms;
	JsonValue resp = JsonValue::make_object();
	resp["id_slot"] = static_cast<int64_t>(slot_id);
	resp["filename"] = filename;
	resp["n_restored"] = static_cast<int64_t>(n_restored);
	resp["n_read"] = static_cast<int64_t>(n_read);
	resp["timings"] = std::move(timings);
	send_http_response(fd, 200, "application/json", json_stringify(resp), reply_ctx);
}

} /* namespace cinder */
