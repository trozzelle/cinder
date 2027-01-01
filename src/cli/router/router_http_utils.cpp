/*
 * Cinder CLI: src/cli/router/router_http_utils.cpp
 *
 * Shared HTTP/CORS/error helpers, request logging state, socket options, and URL/disk utilities.
 */
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/log.h"
#include "base/ollama_protocol.h"
#include "cli/cinder_router_config.h"
#include "fit/model_fit.h"

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

namespace cinder::cli::router_internal
{

std::mutex g_router_req_log_mu;
std::unordered_map<int, RouterRequestLogContext *> g_router_req_log_by_fd;

void record_router_req_status(int fd, int status, std::string_view model,
                              std::optional<bool> stream_opt)
{
	std::lock_guard<std::mutex> lk(g_router_req_log_mu);
	if (auto it = g_router_req_log_by_fd.find(fd);
	    it != g_router_req_log_by_fd.end() && it->second) {
		it->second->status = status;
		if (!model.empty())
			it->second->model.assign(model);
		if (stream_opt.has_value()) {
			it->second->has_stream = true;
			it->second->stream = *stream_opt;
		}
	}
}

void record_router_req_error(int fd, std::string_view msg)
{
	std::lock_guard<std::mutex> lk(g_router_req_log_mu);
	if (auto it = g_router_req_log_by_fd.find(fd);
	    it != g_router_req_log_by_fd.end() && it->second) {
		if (it->second->error.empty() && !msg.empty())
			it->second->error.assign(msg);
	}
}

RouterRequestLogScope::RouterRequestLogScope(int client_fd, std::string method, std::string path,
                                             std::string request_id, bool quiet_poll)
    : fd(client_fd)
{
	ctx.method = std::move(method);
	ctx.path = std::move(path);
	ctx.request_id = std::move(request_id);
	ctx.quiet_poll = quiet_poll;
	ctx.t_start = std::chrono::steady_clock::now();
	std::lock_guard<std::mutex> lk(g_router_req_log_mu);
	g_router_req_log_by_fd[fd] = &ctx;
}

RouterRequestLogScope::~RouterRequestLogScope()
{
	{
		std::lock_guard<std::mutex> lk(g_router_req_log_mu);
		g_router_req_log_by_fd.erase(fd);
	}
	if (ctx.status == 0)
		return;
	log::LogLevel lvl = log::LogLevel::Info;
	if (ctx.status >= 500)
		lvl = log::LogLevel::Error;
	else if (ctx.status >= 400)
		lvl = log::LogLevel::Warn;
	else if (ctx.quiet_poll)
		lvl = log::LogLevel::Debug;
	if (!log::should_log(lvl))
		return;

	const double elapsed_ms = std::chrono::duration<double, std::milli>(
					  std::chrono::steady_clock::now() - ctx.t_start)
	                                  .count();
	log::LogRecord rec;
	rec.level = lvl;
	rec.component = "router";
	rec.request_id = ctx.request_id;
	rec.model = ctx.model;
	rec.message = ctx.method + " " + ctx.path + " " + std::to_string(ctx.status);
	rec.fields.push_back(log::LogField::str("method", ctx.method));
	rec.fields.push_back(log::LogField::str("path", ctx.path));
	rec.fields.push_back(log::LogField::i64("status", ctx.status));
	if (ctx.has_stream)
		rec.fields.push_back(log::LogField::boolean("stream", ctx.stream));
	rec.fields.push_back(log::LogField::f64("elapsed_ms", elapsed_ms));
	if (!ctx.error.empty()) {
		rec.fields.push_back(log::LogField::str("error", log::redact_secrets(ctx.error)));
	}
	log::emit(std::move(rec));
}

size_t compute_router_max_request_body_bytes(const RouterConfig &cfg)
{
	uint64_t max_video = 64ull * 1024ull * 1024ull;
	uint64_t max_audio = 25ull * 1024ull * 1024ull;
	for (const RouterModelConfig &m : cfg.models) {
		if (m.max_video_bytes.has_value() && *m.max_video_bytes > max_video)
			max_video = *m.max_video_bytes;
		if (m.max_audio_bytes.has_value() && *m.max_audio_bytes > max_audio)
			max_audio = *m.max_audio_bytes;
	}
	return http::compute_max_media_http_body_bytes(
		kMinRouterRequestBodyBytes, static_cast<size_t>(max_video),
		static_cast<size_t>(max_audio), /*has_vision=*/true, /*has_audio=*/true);
}

uint32_t saturate_sec_to_ms(uint32_t sec)
{
	const uint64_t ms = static_cast<uint64_t>(sec) * 1000ull;
	return ms > static_cast<uint64_t>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(ms);
}

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string trim_ws(std::string_view s)
{
	size_t a = 0u;
	while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n'))
		++a;
	size_t b = s.size();
	while (b > a &&
	       (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n')) {
		--b;
	}
	return std::string(s.substr(a, b - a));
}

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out) {
		if (c >= 'A' && c <= 'Z')
			c = static_cast<char>(c - 'A' + 'a');
	}
	return out;
}

void set_nosigpipe(int fd)
{
#ifdef SO_NOSIGPIPE
	int one = 1;
	(void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
	(void)fd;
#endif
}

bool set_cloexec(int fd)
{
	int fl = ::fcntl(fd, F_GETFD, 0);
	return fl >= 0 && ::fcntl(fd, F_SETFD, fl | FD_CLOEXEC) == 0;
}

bool set_nonblock(int fd)
{
	int fl = ::fcntl(fd, F_GETFL, 0);
	return fl >= 0 && ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0;
}

void configure_client_socket(int fd)
{
	int fl = ::fcntl(fd, F_GETFL, 0);
	if (fl >= 0 && (fl & O_NONBLOCK))
		(void)::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
	struct timeval tv{};
	tv.tv_sec = 30;
	tv.tv_usec = 0;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool is_router_quiet_poll(std::string_view method, std::string_view path)
{
	if (method != "GET" && method != "HEAD")
		return false;
	return path == "/health" || path == "/v1/health" || path == "/v1/status" ||
	       path == "/metrics" || path == "/slots" || path == "/v1/models" ||
	       path == "/v1/logs" || path == "/v1/logs/stream" || path == "/api/version" ||
	       path == "/api/tags" || path == "/api/ps";
}

bool parse_strict_u64(std::string_view s, uint64_t &out)
{
	if (s.empty())
		return false;
	for (unsigned char c : s) {
		if (c < '0' || c > '9')
			return false;
	}
	std::string tmp(s);
	char *endp = nullptr;
	errno = 0;
	unsigned long long v = std::strtoull(tmp.c_str(), &endp, 10);
	if (errno != 0 || !endp || *endp != '\0')
		return false;
	out = static_cast<uint64_t>(v);
	return true;
}

bool parse_u32_range(std::string_view s, uint32_t lo, uint32_t hi, uint32_t &out)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (c < '0' || c > '9')
			return false;
	}
	const std::string copy(s);
	char *endp = nullptr;
	errno = 0;
	unsigned long long v = std::strtoull(copy.c_str(), &endp, 10);
	if (errno != 0 || !endp || *endp != '\0' || v < lo || v > hi)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

JsonValue make_router_logging_config_json(const log::LogRuntimeState &st)
{
	JsonValue cfg = JsonValue::make_object();
	cfg["level"] = log::log_level_name(st.effective_level);
	cfg["format"] = log::log_format_name(st.format);
	cfg["log_prompts"] = st.log_prompts;
	cfg["full_logging"] = st.full_logging;
	cfg["os_log"] = st.os_log;
	cfg["file_enabled"] = st.file_enabled;
	return cfg;
}

bool has_any_log_override(const log::LogConfigOverrides &ov)
{
	return ov.level.has_value() || ov.format.has_value() || ov.file_path.has_value() ||
	       ov.max_file_mb.has_value() || ov.max_backups.has_value() || ov.os_log.has_value() ||
	       ov.log_prompts.has_value() || ov.full_logging.has_value();
}

void append_cors_headers(std::ostringstream &oss, const http::HttpReplyContext &cors)
{
	if (!cors.allow_origin.empty())
		oss << "Access-Control-Allow-Origin: " << cors.allow_origin << "\r\n";
	if (cors.vary)
		oss << "Vary: Origin\r\n";
	if (!cors.request_id.empty() && !http::has_bare_cr_or_lf(cors.request_id))
		oss << "X-Request-Id: " << cors.request_id << "\r\n";
}

void send_http_response(int fd, int status, const char *content_type, std::string_view body,
                        const http::HttpReplyContext &cors, const std::string &extra_headers)
{
	record_router_req_status(fd, status);
	(void)http::send_http_response(fd, status, content_type ? content_type : "", body, cors,
	                               extra_headers);
}

bool is_anthropic_path(std::string_view path)
{
	return path == "/v1/messages" || path == "/v1/messages/count_tokens";
}

bool is_ollama_path(std::string_view path)
{
	return path.rfind("/api/", 0u) == 0u;
}

ErrorEnvelope error_envelope_for_path(std::string_view path)
{
	if (is_anthropic_path(path))
		return ErrorEnvelope::Anthropic;
	if (is_ollama_path(path))
		return ErrorEnvelope::Ollama;
	return ErrorEnvelope::OpenAi;
}

void send_error_envelope(int fd, int status, ErrorEnvelope env, const char *openai_type,
                         const char *openai_code, const char *anthropic_type,
                         const std::string &message, const http::HttpReplyContext &cors)
{
	record_router_req_error(fd, message);
	JsonValue root = JsonValue::make_object();
	if (env == ErrorEnvelope::Ollama) {
		root["error"] = message;
	} else if (env == ErrorEnvelope::Anthropic) {
		root["type"] = "error";
		JsonValue err = JsonValue::make_object();
		err["type"] = anthropic_type;
		err["message"] = message;
		root["error"] = std::move(err);
	} else {
		JsonValue err = JsonValue::make_object();
		err["message"] = message;
		err["type"] = openai_type;
		if (openai_code && openai_code[0] != '\0')
			err["code"] = openai_code;
		root["error"] = std::move(err);
	}
	const std::string payload = json_stringify(root);
	send_http_response(fd, status, "application/json", payload, cors);
}

void send_error_json(int fd, int status, bool is_anthropic, const char *openai_type,
                     const char *openai_code, const char *anthropic_type,
                     const std::string &message, const http::HttpReplyContext &cors)
{
	send_error_envelope(fd, status,
	                    is_anthropic ? ErrorEnvelope::Anthropic : ErrorEnvelope::OpenAi,
	                    openai_type, openai_code, anthropic_type, message, cors);
}

void send_response_not_found(int client_fd, const http::HttpReplyContext &cors)
{
	send_error_json(client_fd, 404, false, "invalid_request_error", "response_not_found",
	                "not_found_error", "Response not found", cors);
}

std::string format_rfc3339_utc(std::time_t t)
{
	std::tm tm{};
	gmtime_r(&t, &tm);
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", tm.tm_year + 1900,
	              tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
	return buf;
}

/* Value for DevicePoolManager::set_slot_keep_alive(). */
int64_t router_keep_alive_pool_sec(const OllamaKeepAlive &ka)
{
	if (ka.unload_now)
		return 0;
	if (ka.indefinite)
		return -1;
	return static_cast<int64_t>(ka.duration_sec);
}

bool ends_with_ci(std::string_view s, std::string_view suffix)
{
	if (s.size() < suffix.size())
		return false;
	return lower_ascii(s.substr(s.size() - suffix.size())) == lower_ascii(suffix);
}

void inspect_model_disk_meta(const std::string &path, int64_t &out_size,
                             std::string &out_modified_at, std::string &out_format)
{
	out_size = 0;
	out_modified_at = "1970-01-01T00:00:00Z";
	out_format = ends_with_ci(path, ".gguf") ? "gguf" : "";
	if (path.empty())
		return;
	struct stat st = {};
	if (::stat(path.c_str(), &st) != 0)
		return;
	out_modified_at = format_rfc3339_utc(st.st_mtime);
	if (S_ISREG(st.st_mode)) {
		out_size = static_cast<int64_t>(st.st_size);
		if (out_format.empty() && ends_with_ci(path, ".safetensors"))
			out_format = "safetensors";
		return;
	}
	if (S_ISDIR(st.st_mode)) {
		DIR *d = ::opendir(path.c_str());
		if (!d)
			return;
		int64_t total = 0;
		while (dirent *ent = ::readdir(d)) {
			if (std::strcmp(ent->d_name, ".") == 0 ||
			    std::strcmp(ent->d_name, "..") == 0) {
				continue;
			}
			const std::string child = path + "/" + ent->d_name;
			struct stat cst = {};
			if (::stat(child.c_str(), &cst) == 0 && S_ISREG(cst.st_mode)) {
				total += static_cast<int64_t>(cst.st_size);
				if (out_format.empty()) {
					if (ends_with_ci(ent->d_name, ".safetensors"))
						out_format = "safetensors";
					else if (ends_with_ci(ent->d_name, ".gguf"))
						out_format = "gguf";
				}
			}
		}
		::closedir(d);
		out_size = total;
	}
}

JsonValue make_ollama_details(const std::string &format)
{
	JsonValue d = JsonValue::make_object();
	d["parent_model"] = "";
	d["format"] = format;
	d["family"] = "";
	d["families"] = JsonValue::make_array();
	d["parameter_size"] = "";
	d["quantization_level"] = "";
	return d;
}

void remove_dir_files_and_rmdir(const std::string &dir)
{
	if (dir.empty())
		return;
	DIR *d = ::opendir(dir.c_str());
	if (d) {
		while (dirent *ent = ::readdir(d)) {
			if (std::strcmp(ent->d_name, ".") == 0 ||
			    std::strcmp(ent->d_name, "..") == 0) {
				continue;
			}
			std::string p = dir + "/" + ent->d_name;
			(void)::unlink(p.c_str());
		}
		::closedir(d);
	}
	(void)::rmdir(dir.c_str());
}

bool is_audio_multipart_path(std::string_view path)
{
	return path == "/v1/audio/transcriptions" || path == "/v1/audio/translations";
}

bool is_tts_path(std::string_view path)
{
	return path == "/v1/audio/speech" || path == "/v1/audio/voices" ||
	       (path.size() > std::strlen("/v1/audio/voices/") &&
	        path.compare(0u, std::strlen("/v1/audio/voices/"), "/v1/audio/voices/") == 0);
}

bool is_tts_voices_collection_path(std::string_view path)
{
	return path == "/v1/audio/voices";
}

bool is_tts_voices_item_path(std::string_view path)
{
	constexpr std::string_view kPrefix = "/v1/audio/voices/";
	return path.size() > kPrefix.size() && path.compare(0u, kPrefix.size(), kPrefix) == 0;
}

/* Find and percent-decode `key` from a raw request target's query string.
 * Returns std::nullopt when the key is absent, or an empty string for `?key` / `?key=`. */
std::optional<std::string> find_query_param(std::string_view target, std::string_view key)
{
	const size_t qpos = target.find('?');
	if (qpos == std::string_view::npos)
		return std::nullopt;
	std::string_view q = target.substr(qpos + 1u);
	if (const size_t hash = q.find('#'); hash != std::string_view::npos)
		q = q.substr(0u, hash);
	while (!q.empty()) {
		const size_t amp = q.find('&');
		std::string_view pair = q.substr(0u, amp);
		q = (amp == std::string_view::npos) ? std::string_view{} : q.substr(amp + 1u);
		const size_t eq = pair.find('=');
		if (pair.substr(0u, eq) != key)
			continue;
		if (eq == std::string_view::npos)
			return std::string{};
		std::string_view raw = pair.substr(eq + 1u);
		std::string out;
		out.reserve(raw.size());
		auto hexv = [](char c) -> int {
			if (c >= '0' && c <= '9')
				return c - '0';
			if (c >= 'a' && c <= 'f')
				return c - 'a' + 10;
			if (c >= 'A' && c <= 'F')
				return c - 'A' + 10;
			return -1;
		};
		for (size_t i = 0u; i < raw.size(); ++i) {
			if (raw[i] == '+') {
				out.push_back(' ');
			} else if (raw[i] == '%' && i + 2u < raw.size() && hexv(raw[i + 1u]) >= 0 &&
			           hexv(raw[i + 2u]) >= 0) {
				out.push_back(static_cast<char>(hexv(raw[i + 1u]) * 16 +
				                                hexv(raw[i + 2u])));
				i += 2u;
			} else {
				out.push_back(raw[i]);
			}
		}
		return out;
	}
	return std::nullopt;
}

std::string query_param(std::string_view target, std::string_view key)
{
	return find_query_param(target, key).value_or(std::string{});
}

bool is_forwarded_inference_path(std::string_view path)
{
	return path == "/v1/chat/completions" || path == "/v1/completions" ||
	       path == "/v1/embeddings" || path == "/v1/rerank" || path == "/rerank" ||
	       is_audio_multipart_path(path) || is_tts_path(path) || path == "/v1/messages" ||
	       path == "/v1/messages/count_tokens" || path == "/v1/responses" ||
	       path == "/tokenize" || path == "/detokenize" || path == "/api/chat" ||
	       path == "/api/generate" || path == "/api/embed" || path == "/api/embeddings" ||
	       path == "/api/show";
}

bool is_profile_overlay_path(std::string_view path)
{
	return path == "/v1/chat/completions" || path == "/v1/completions" ||
	       path == "/v1/messages" || path == "/v1/messages/count_tokens" ||
	       path == "/v1/responses" || path == "/api/chat" || path == "/api/generate";
}

bool parse_responses_item_path(std::string_view path, std::string &out_id, bool &out_is_input_items)
{
	out_id.clear();
	out_is_input_items = false;

	constexpr std::string_view kPrefix = "/v1/responses/";
	constexpr std::string_view kSuffix = "/input_items";
	if (path.size() <= kPrefix.size() || path.substr(0u, kPrefix.size()) != kPrefix)
		return false;

	std::string_view rest = path.substr(kPrefix.size());
	bool is_input_items = false;
	if (rest.size() > kSuffix.size() && rest.substr(rest.size() - kSuffix.size()) == kSuffix) {
		rest.remove_suffix(kSuffix.size());
		is_input_items = true;
	}

	if (rest.empty() || rest.size() > 128u)
		return false;
	for (unsigned char c : rest) {
		if (c == '/' || std::isspace(c) || c < 0x20u || c == 0x7Fu)
			return false;
	}

	out_id.assign(rest.data(), rest.size());
	out_is_input_items = is_input_items;
	return true;
}

JsonValue fit_plan_to_json(const FitPlan &plan)
{
	JsonValue obj = JsonValue::make_object();
	obj["fits"] = plan.fits;
	obj["mode"] = fit_exec_mode_name(plan.chosen_mode);
	obj["context_len"] = static_cast<int64_t>(plan.resolved_context_len);
	obj["metal_bytes"] = static_cast<int64_t>(plan.metal_bytes);
	obj["hip_bytes"] = static_cast<int64_t>(plan.hip_bytes);
	obj["split_layer"] = static_cast<int64_t>(plan.split_layer);
	obj["expert_hip_ratio"] = static_cast<double>(plan.expert_ratio);
	obj["reason"] = plan.reason;
	return obj;
}

} /* namespace cinder::cli::router_internal */
