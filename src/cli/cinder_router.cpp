/*
 * Cinder CLI: src/cli/cinder_router.cpp
 *
 * Device-aware multi-model HTTP/1.1 + SSE reverse proxy (`cinder serve --router`).
 */
#include "cli/cinder_router.h"
#include "http_multipart.h"

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_models.h"
#include "json.h"
#include "ollama_protocol.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace cinder::cli {
namespace {

constexpr size_t kMinRouterRequestBodyBytes =
	128u * 1024u * 1024u; /* floor for base64 images, PDFs, and videos */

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
	while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n'))
		--b;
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
	tv.tv_sec  = 30;
	tv.tv_usec = 0;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

struct RouterRequestLogContext {
	std::string method;
	std::string path;
	std::string request_id;
	std::string model;
	bool has_stream = false;
	bool stream = false;
	std::string error;
	int status = 0;
	bool quiet_poll = false;
	std::chrono::steady_clock::time_point t_start;
};

std::mutex g_router_req_log_mu;
std::unordered_map<int, RouterRequestLogContext *> g_router_req_log_by_fd;

void record_router_req_status(int fd, int status, std::string_view model = {},
                              std::optional<bool> stream_opt = std::nullopt)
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

struct RouterRequestLogScope {
	int fd = -1;
	RouterRequestLogContext ctx;

	RouterRequestLogScope(int client_fd, std::string method, std::string path,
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

	~RouterRequestLogScope()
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
			rec.fields.push_back(
				log::LogField::str("error", log::redact_secrets(ctx.error)));
		}
		log::emit(std::move(rec));
	}
};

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
                        const http::HttpReplyContext &cors, const std::string &extra_headers = "")
{
	record_router_req_status(fd, status);
	(void)http::send_http_response(fd, status, content_type ? content_type : "", body, cors,
	                               extra_headers);
}

enum class ErrorEnvelope : uint8_t {
	OpenAi,
	Anthropic,
	Ollama,
};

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
		err["type"]    = anthropic_type;
		err["message"] = message;
		root["error"]  = std::move(err);
	} else {
		JsonValue err = JsonValue::make_object();
		err["message"] = message;
		err["type"]    = openai_type;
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

int connect_loopback_with_timeout(uint16_t port, int timeout_ms)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -errno;
	set_nosigpipe(fd);
	set_cloexec(fd);
	set_nonblock(fd);

	sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_port        = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

	int rc = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
	if (rc != 0) {
		if (errno != EINPROGRESS) {
			int e = errno;
			::close(fd);
			return -e;
		}
		pollfd pfd{fd, POLLOUT, 0};
		int pr = ::poll(&pfd, 1, timeout_ms);
		if (pr <= 0) {
			int e = (pr == 0) ? ETIMEDOUT : errno;
			::close(fd);
			return -e;
		}
		int so_err = 0;
		socklen_t slen = sizeof(so_err);
		if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
			int e = (so_err != 0) ? so_err : errno;
			::close(fd);
			return -e;
		}
	}

	int fl = ::fcntl(fd, F_GETFL, 0);
	if (fl >= 0)
		(void)::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
	int one = 1;
	(void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
	return fd;
}

bool client_disconnected(int client_fd, short revents)
{
	if (revents & (POLLHUP | POLLERR | POLLNVAL))
		return true;
	if (revents & POLLIN) {
		/* Drain any unexpected pipelined bytes so POLLIN never busy-spins. */
		char discard[256];
		ssize_t n = ::recv(client_fd, discard, sizeof(discard), MSG_DONTWAIT);
		if (n == 0)
			return true;
		if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
			return true;
	}
	return false;
}

std::string_view skip_json_ws(std::string_view sv)
{
	while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' ||
	                       sv.front() == '\n')) {
		sv.remove_prefix(1u);
	}
	return sv;
}

/* Rewrite top-level "model", Anthropic "message.model", and Responses "response.model"
 * in one parsed SSE event and serialize it back into SSE wire framing. */
std::string rewrite_sse_event_model(const http::SseEvent &ev, const std::string &requested_model)
{
	std::string_view payload = skip_json_ws(ev.data);

	std::string rewritten_data;
	bool changed = false;
	if (!payload.empty() && payload != "[DONE]" && payload.front() == '{') {
		JsonValue obj;
		if (json_parse(payload, obj, nullptr,
		               JsonParseOptions{.preserve_key_order = true}) == 0 &&
		    obj.is_object()) {
			if (const JsonValue *mv = obj.find("model"); mv && mv->is_string()) {
				obj["model"] = requested_model;
				changed = true;
			}
			if (const JsonValue *msg = obj.find("message"); msg && msg->is_object()) {
				if (const JsonValue *mm = msg->find("model");
				    mm && mm->is_string()) {
					obj["message"]["model"] = requested_model;
					changed = true;
				}
			}
			if (const JsonValue *resp = obj.find("response");
			    resp && resp->is_object()) {
				if (const JsonValue *rm = resp->find("model");
				    rm && rm->is_string()) {
					obj["response"]["model"] = requested_model;
					changed = true;
				}
			}
			if (changed) {
				rewritten_data =
					json_dumps_python(obj, JsonDumpsOptions{.compact = true});
			}
		}
	}

	if (!changed)
		return http::format_sse_event(ev);
	http::SseEvent out_ev = ev;
	out_ev.data = std::move(rewritten_data);
	return http::format_sse_event(out_ev);
}

bool try_extract_sse_response_id_payload(std::string_view payload, std::string &out_id)
{
	payload = skip_json_ws(payload);
	if (payload.empty() || payload == "[DONE]" || payload.front() != '{')
		return false;

	JsonValue obj;
	if (json_parse(payload, obj) != 0 || !obj.is_object())
		return false;

	if (const JsonValue *resp = obj.find("response"); resp && resp->is_object()) {
		if (const JsonValue *idv = resp->find("id");
		    idv && idv->is_string() && !idv->as_string().empty()) {
			out_id = idv->as_string();
			return true;
		}
	}
	if (const JsonValue *tv = obj.find("type");
	    tv && tv->is_string() && tv->as_string() == "response.created") {
		if (const JsonValue *idv = obj.find("id");
		    idv && idv->is_string() && !idv->as_string().empty()) {
			out_id = idv->as_string();
			return true;
		}
	}
	return false;
}

void send_response_not_found(int client_fd, const http::HttpReplyContext &cors)
{
	send_error_json(client_fd, 404, false, "invalid_request_error", "response_not_found",
	                "not_found_error", "Response not found", cors);
}

std::string rewrite_ndjson_line_model(std::string_view line, const std::string &requested_model)
{
	std::string_view ending;
	std::string_view core = line;
	if (core.size() >= 2u && core.substr(core.size() - 2u) == "\r\n") {
		ending = "\r\n";
		core.remove_suffix(2u);
	} else if (!core.empty() && core.back() == '\n') {
		ending = "\n";
		core.remove_suffix(1u);
	}
	const std::string trimmed = trim_ws(core);
	if (trimmed.empty() || trimmed.front() != '{')
		return std::string(line);
	JsonValue obj;
	if (json_parse(trimmed, obj, nullptr, JsonParseOptions{.preserve_key_order = true}) != 0 ||
	    !obj.is_object())
		return std::string(line);
	const JsonValue *mv = obj.find("model");
	if (!mv || !mv->is_string())
		return std::string(line);
	obj["model"] = requested_model;
	return json_dumps_python(obj, JsonDumpsOptions{.compact = true}) + std::string(ending);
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
			    std::strcmp(ent->d_name, "..") == 0)
				continue;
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
			if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0)
				continue;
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

bool parse_responses_item_path(std::string_view path, std::string &out_id,
                               bool &out_is_input_items)
{
	out_id.clear();
	out_is_input_items = false;

	constexpr std::string_view kPrefix = "/v1/responses/";
	constexpr std::string_view kSuffix = "/input_items";
	if (path.size() <= kPrefix.size() || path.substr(0u, kPrefix.size()) != kPrefix)
		return false;

	std::string_view rest = path.substr(kPrefix.size());
	bool is_input_items = false;
	if (rest.size() > kSuffix.size() &&
	    rest.substr(rest.size() - kSuffix.size()) == kSuffix) {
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

std::string default_router_config_path()
{
	if (const char *env = std::getenv("CINDER_ROUTER_CONFIG"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0') {
		std::string p = std::string(home) + "/.config/cinder/router.toml";
		struct stat st{};
		if (::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode))
			return p;
	}
	return {};
}

void print_router_usage()
{
	std::printf(
		"Usage: cinder serve --router [options]\n"
		"\n"
		"Device-aware multi-model HTTP/SSE router spawning isolated cinder-serve "
		"children.\n"
		"\n"
		"Options:\n"
		"  --router                     Enable multi-model router mode\n"
		"  --router-config PATH         TOML configuration file (default: "
		"$CINDER_ROUTER_CONFIG or ~/.config/cinder/router.toml)\n"
		"  --no-default-config          Ignore ~/.config/cinder/router.toml when "
		"--router-config is omitted\n"
		"  --host ADDR                  Bind address (default: 127.0.0.1)\n"
		"  --port PORT                  Listen port (default: 18080)\n"
		"  --auto-policy POLICY         Placement policy: hip-first | metal-first | "
		"unified-first | metal-only | prefill-first\n"
		"  --auto-disagg / --no-auto-disagg\n"
		"                               enable or disable calibration-gated auto "
		"PrefillDecode / PrefillAccel\n"
		"  --max-loaded N               Max concurrently loaded models (0 = unlimited, "
		"default: 4)\n"
		"  --idle-ttl DUR               Default per-model idle unload TTL (e.g. 10m, 300s, "
		"off; default: 10m)\n"
		"  --load-wait-timeout DUR      Max wait for cold load or busy capacity (default: "
		"60s)\n"
		"  --shutdown-timeout DUR       Drain timeout on SIGINT/SIGTERM (default: 10s)\n"
		"  --max-connections N          Max concurrent HTTP connections (default: 64)\n"
		"  --api-key KEY                Require Bearer/X-Api-Key auth on non-health routes "
		"(or $CINDER_API_KEY)\n"
		"  --cors-origin ORIGINS        Allowed CORS origins ('*' or comma-separated "
		"http(s)://host[:port])\n"
		"  --models-dir PATH            Model cache directory (default: $CINDER_MODELS_DIR "
		"or ~/.cache/cinder/models)\n"
		"  --no-discover-cache          Serve only explicit [[models]] entries from "
		"router.toml\n"
		"  --keep-awake, --no-keep-awake  Hold (default) or skip a macOS power assertion "
		"that "
		"prevents idle system sleep while a request is active\n"
		"  --auto-pull                  Allow uncached Hugging Face model references to be "
		"pulled on demand\n"
		"  --calibration PATH           Load host/model calibration profile and forward to "
		"children\n"
		"  --no-calibration             Disable calibration auto-loading for router and "
		"children\n"
		"  --socket PATH                macrdnad Unix socket for telemetry (default: "
		"$MACRDNA_SOCKET)\n"
		"  --log-level LVL              Log level: error|warn|info|debug (default: info)\n"
		"  --log-format FMT             Log format: text|json (default: text)\n"
		"  --log-file PATH              Optional rotating log file path (0600)\n"
		"  --log-max-mb N               Max size per log file in MiB (1..1024, default: "
		"50)\n"
		"  --log-backups N              Max rotated log backups (0..20, default: 3)\n"
		"  --os-log / --no-os-log       Emit or disable macOS unified log "
		"(dev.cinder.engine)\n"
		"  --log-prompts                Record full prompt inputs in logs (emits warning)\n"
		"  --full-logging               Enable debug level + untruncated payload logging\n"
		"  --ui-dir PATH                Embedded Web UI static asset directory (default: "
		"$CINDER_UI_DIR or share/cinder/ui)\n"
		"  --no-ui                      Disable the embedded Web UI (or $CINDER_NO_UI=1)\n"
		"  -h, --help                   Show this help text\n");
}

int g_router_sig_pipe[2] = {-1, -1};

void on_router_signal(int sig)
{
	if (g_router_sig_pipe[1] >= 0) {
		unsigned char b = (sig == SIGHUP) ? 'H' : 'Q';
		(void)::write(g_router_sig_pipe[1], &b, 1u);
	}
}

JsonValue fit_plan_to_json(const FitPlan &plan)
{
	JsonValue obj = JsonValue::make_object();
	obj["fits"]             = plan.fits;
	obj["mode"]             = fit_exec_mode_name(plan.chosen_mode);
	obj["context_len"]      = static_cast<int64_t>(plan.resolved_context_len);
	obj["metal_bytes"]      = static_cast<int64_t>(plan.metal_bytes);
	obj["hip_bytes"]        = static_cast<int64_t>(plan.hip_bytes);
	obj["split_layer"]      = static_cast<int64_t>(plan.split_layer);
	obj["expert_hip_ratio"] = static_cast<double>(plan.expert_ratio);
	obj["reason"]           = plan.reason;
	return obj;
}

} /* namespace */

int parse_router_cli_args(const std::vector<std::string> &args,
			  RouterCliOverrides &out,
			  std::string &err)
{
	err.clear();
	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		bool from_eq = false;
		auto split_eq = [&](std::string_view prefix, std::string &val) -> bool {
			if (a.size() > prefix.size() && a.compare(0u, prefix.size(), prefix) == 0 &&
			    a[prefix.size()] == '=') {
				val     = a.substr(prefix.size() + 1u);
				from_eq = true;
				return true;
			}
			return false;
		};
		auto need_val = [&](const char *flag, std::string &dst) -> bool {
			if (from_eq) {
				if (dst.empty()) {
					err = std::string(flag) + " requires a non-empty value";
					return false;
				}
				return true;
			}
			if (i + 1u >= args.size()) {
				err = std::string(flag) + " requires a value";
				return false;
			}
			dst = args[++i];
			return true;
		};

		std::string v;
		if (a == "-h" || a == "--help") {
			out.show_help = true;
			return 0;
		} else if (a == "--router") {
			/* accepted marker flag */
		} else if (a == "--no-default-config") {
			out.no_default_config = true;
		} else if (a == "--no-discover-cache") {
			out.no_discover_cache = true;
		} else if (a == "--keep-awake") {
			out.keep_awake = true;
		} else if (a == "--no-keep-awake") {
			out.keep_awake = false;
		} else if (a == "--auto-pull") {
			out.allow_auto_pull = true;
		} else if (a == "--no-pull") {
			out.allow_auto_pull = false;
		} else if (a == "--router-config" || split_eq("--router-config", v)) {
			if (!need_val("--router-config", v)) return -EINVAL;
			out.config_path = v;
		} else if (a == "--host" || split_eq("--host", v)) {
			if (!need_val("--host", v)) return -EINVAL;
			out.host = v;
		} else if (a == "--port" || split_eq("--port", v)) {
			if (!need_val("--port", v)) return -EINVAL;
			uint32_t port = 0u;
			if (!parse_u32_range(v, 0u, 65535u, port)) {
				err = "invalid --port value: " + v;
				return -EINVAL;
			}
			out.port = static_cast<uint16_t>(port);
		} else if (a == "--auto-policy" || split_eq("--auto-policy", v)) {
			if (!need_val("--auto-policy", v)) return -EINVAL;
			AutoPolicy p = AutoPolicy::HipFirst;
			if (!parse_auto_policy(v, p)) {
				err = "invalid --auto-policy value '" + v +
				      "' (expected hip-first, metal-first, unified-first, "
				      "metal-only, or prefill-first)";
				return -EINVAL;
			}
			out.auto_policy = p;
		} else if (a == "--auto-disagg") {
			out.auto_disagg = true;
		} else if (a == "--no-auto-disagg") {
			out.auto_disagg = false;
		} else if (a == "--max-loaded" || split_eq("--max-loaded", v)) {
			if (!need_val("--max-loaded", v)) return -EINVAL;
			uint32_t n = 0u;
			if (!parse_u32_range(v, 1u, 1024u, n)) {
				err = "invalid --max-loaded value: " + v;
				return -EINVAL;
			}
			out.max_loaded = n;
		} else if (a == "--idle-ttl" || split_eq("--idle-ttl", v)) {
			if (!need_val("--idle-ttl", v)) return -EINVAL;
			uint32_t sec = 0u;
			if (!parse_duration_sec(v, sec)) {
				err = "invalid --idle-ttl duration: " + v;
				return -EINVAL;
			}
			out.idle_ttl_sec = sec;
		} else if (a == "--load-wait-timeout" || split_eq("--load-wait-timeout", v)) {
			if (!need_val("--load-wait-timeout", v)) return -EINVAL;
			uint32_t sec = 0u;
			if (!parse_duration_sec(v, sec) || sec == 0u) {
				err = "invalid --load-wait-timeout duration: " + v;
				return -EINVAL;
			}
			out.load_wait_timeout_sec = sec;
		} else if (a == "--shutdown-timeout" || split_eq("--shutdown-timeout", v)) {
			if (!need_val("--shutdown-timeout", v)) return -EINVAL;
			uint32_t sec = 0u;
			if (!parse_duration_sec(v, sec)) {
				err = "invalid --shutdown-timeout duration: " + v;
				return -EINVAL;
			}
			out.shutdown_timeout_sec = sec;
		} else if (a == "--max-connections" || split_eq("--max-connections", v)) {
			if (!need_val("--max-connections", v)) return -EINVAL;
			uint32_t n = 0u;
			if (!parse_u32_range(v, 1u, 4096u, n)) {
				err = "invalid --max-connections value: " + v;
				return -EINVAL;
			}
			out.max_connections = n;
		} else if (a == "--api-key" || split_eq("--api-key", v)) {
			if (!need_val("--api-key", v)) return -EINVAL;
			out.api_key = v;
		} else if (a == "--cors-origin" || split_eq("--cors-origin", v)) {
			if (!need_val("--cors-origin", v)) return -EINVAL;
			out.cors_origin = v;
		} else if (a == "--models-dir" || split_eq("--models-dir", v)) {
			if (!need_val("--models-dir", v)) return -EINVAL;
			out.models_dir = v;
		} else if (a == "--calibration" || split_eq("--calibration", v)) {
			if (!need_val("--calibration", v))
				return -EINVAL;
			if (v.empty()) {
				err = "--calibration requires a non-empty value";
				return -EINVAL;
			}
			out.calibration_path = v;
			out.no_calibration = false;
		} else if (a == "--no-calibration") {
			out.no_calibration = true;
			out.calibration_path.reset();
		} else if (a == "--socket" || split_eq("--socket", v)) {
			if (!need_val("--socket", v)) return -EINVAL;
			out.socket_path = v;
		} else if (a == "--log-level" || split_eq("--log-level", v)) {
			if (!need_val("--log-level", v))
				return -EINVAL;
			log::LogLevel lvl = log::LogLevel::Info;
			if (!log::parse_log_level(v, lvl)) {
				err = "invalid --log-level '" + v +
				      "' (expected error|warn|info|debug)";
				return -EINVAL;
			}
			out.log.level = lvl;
		} else if (a == "--log-format" || split_eq("--log-format", v)) {
			if (!need_val("--log-format", v))
				return -EINVAL;
			log::LogFormat fmt = log::LogFormat::Text;
			if (!log::parse_log_format(v, fmt)) {
				err = "invalid --log-format '" + v + "' (expected text|json)";
				return -EINVAL;
			}
			out.log.format = fmt;
		} else if (a == "--log-file" || split_eq("--log-file", v)) {
			if (!need_val("--log-file", v))
				return -EINVAL;
			if (v.empty()) {
				err = "--log-file must not be empty";
				return -EINVAL;
			}
			out.log.file_path = v;
		} else if (a == "--log-max-mb" || split_eq("--log-max-mb", v)) {
			if (!need_val("--log-max-mb", v))
				return -EINVAL;
			uint32_t mb = 0u;
			if (!parse_u32_range(v, 1u, 1024u, mb)) {
				err = "invalid --log-max-mb '" + v + "' (expected 1..1024)";
				return -EINVAL;
			}
			out.log.max_file_mb = mb;
		} else if (a == "--log-backups" || split_eq("--log-backups", v)) {
			if (!need_val("--log-backups", v))
				return -EINVAL;
			uint32_t nb = 0u;
			if (!parse_u32_range(v, 0u, 20u, nb)) {
				err = "invalid --log-backups '" + v + "' (expected 0..20)";
				return -EINVAL;
			}
			out.log.max_backups = nb;
		} else if (a == "--os-log") {
			out.log.os_log = true;
		} else if (a == "--no-os-log") {
			out.log.os_log = false;
		} else if (a == "--log-prompts") {
			out.log.log_prompts = true;
		} else if (a == "--full-logging") {
			out.log.full_logging = true;
		} else if (a == "--ui-dir" || split_eq("--ui-dir", v)) {
			if (!need_val("--ui-dir", v))
				return -EINVAL;
			if (v.empty()) {
				err = "--ui-dir requires a non-empty value";
				return -EINVAL;
			}
			out.ui_dir = v;
		} else if (a == "--no-ui") {
			out.no_ui = true;
		} else {
			err = "unknown router option: " + a;
			return -EINVAL;
		}
	}
	return 0;
}

CinderRouterServer::CinderRouterServer(const InstallPaths &paths,
				       RouterServerOptions opts,
				       std::optional<ChildProcessOps> child_ops)
	: paths_(paths),
	  opts_(std::move(opts)),
	  injected_child_ops_(std::move(child_ops)),
	  cfg_(opts_.config)
{
}

CinderRouterServer::~CinderRouterServer()
{
	stop();
}

RouterConfig CinderRouterServer::copy_config() const
{
	std::lock_guard<std::mutex> lk(cfg_mu_);
	return cfg_;
}

namespace {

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
	if (!a_has_colon && b_has_colon && b.size() > a.size() &&
	    b.compare(0u, a.size(), a) == 0 && b[a.size()] == ':')
		return true;
	if (!b_has_colon && a_has_colon && a.size() > b.size() &&
	    a.compare(0u, b.size(), b) == 0 && a[b.size()] == ':')
		return true;
	return false;
}

} /* namespace */

int CinderRouterServer::refresh_discovered_catalog_locked(std::string *err)
{
	RouterConfig next = copy_config();
	refresh_discovered_models_in_config(next);
	std::string rerr;
	const int   rc = pool_->reload_config(next, &rerr);
	if (rc != 0) {
		if (err)
			*err = rerr;
		return rc;
	}
	{
		std::lock_guard<std::mutex> clk(cfg_mu_);
		cfg_ = std::move(next);
	}
	return 0;
}

int CinderRouterServer::refresh_discovered_catalog(std::string *err)
{
	std::lock_guard<std::mutex> rlk(reload_mu_);
	return refresh_discovered_catalog_locked(err);
}

bool CinderRouterServer::name_collides_with_base_catalog(const RouterConfig &cfg,
                                                         std::string_view name) const
{
	const RouterModelConfig *m = nullptr;
	const RouterProfile     *p = nullptr;
	std::string              lora;
	if (resolve_router_model_name(cfg, name, m, p, &lora))
		return true;
	if (!cfg.models_dir.empty()) {
		for (const CachedModel &cm : list_cached_models(cfg.models_dir)) {
			if (cm.id == name)
				return true;
		}
	}
	return false;
}

bool CinderRouterServer::resolve_custom_or_router_model(
	const RouterConfig &cfg,
	std::string_view requested,
	const RouterModelConfig *&out_model,
	std::optional<RouterProfile> &out_profile,
	std::vector<std::string> &out_adapters,
	std::optional<CustomOllamaModel> *out_custom) const
{
	out_model = nullptr;
	out_profile.reset();
	out_adapters.clear();
	if (out_custom)
		out_custom->reset();

	if (ollama_store_) {
		if (auto cm = ollama_store_->find(requested); cm.has_value()) {
			const RouterModelConfig *base = nullptr;
			for (const auto &m : cfg.models) {
				if (m.id == cm->from) {
					base = &m;
					break;
				}
			}
			if (!base) {
				const RouterProfile *bp = nullptr;
				std::string          bl;
				if (resolve_router_model_name(cfg, cm->from, base, bp, &bl)) {
					/* Resolved via alias */
				}
			}
			if (base) {
				out_model    = base;
				out_profile  = cm->profile;
				out_adapters = cm->adapters;
				if (out_custom)
					*out_custom = std::move(*cm);
				return true;
			}
			return false;
		}
	}

	const RouterProfile *prof_ptr = nullptr;
	std::string          lora;
	if (!resolve_router_model_name(cfg, requested, out_model, prof_ptr, &lora))
		return false;
	if (prof_ptr)
		out_profile = *prof_ptr;
	if (!lora.empty())
		out_adapters.push_back(std::move(lora));
	return true;
}

void CinderRouterServer::handle_ollama_custom_show(int client_fd,
                                                   const http::HttpReplyContext &cors,
                                                   const CustomOllamaModel &cm,
                                                   const RouterModelConfig &base)
{
	int64_t     disk_size = 0;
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
	if (cm.profile.enable_thinking.has_value())
		add_param("think", *cm.profile.enable_thinking
		                           ? (cm.profile.reasoning_effort.empty()
		                                      ? std::string("true")
		                                      : cm.profile.reasoning_effort)
		                           : std::string("false"));
	for (const std::string &ad : cm.adapters)
		mf << "ADAPTER " << ad << "\n";

	JsonValue out = JsonValue::make_object();
	out["modelfile"]   = mf.str();
	out["parameters"]  = params.str();
	out["template"]    = cm.template_text;
	out["details"]     = make_ollama_details(fmt);
	out["details"]["parent_model"] = cm.from;
	out["model_info"]  = JsonValue::make_object();
	out["modified_at"] = cm.modified_at.empty() ? modified_at : cm.modified_at;
	send_http_response(client_fd, 200, "application/json", json_stringify(out), cors);
}

ActiveKeepAwake::Lease CinderRouterServer::keep_awake_lease()
{
	return keep_awake_ ? keep_awake_->acquire_lease() : ActiveKeepAwake::Lease{};
}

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
	std::string       perr;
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
		std::mutex            &mu;
		std::set<std::string> &active;
		std::string            key;
		~PullKeyGuard()
		{
			std::lock_guard<std::mutex> lk(mu);
			active.erase(key);
		}
	} pull_guard{api_pull_mu_, active_api_pulls_, pull_key};
	const ActiveKeepAwake::Lease keep_awake_pull = keep_awake_lease();

	const RouterConfig cfg = copy_config();
	PullModelOptions   popts;
	popts.repo_spec               = rev.empty() ? repo : (repo + "@" + rev);
	popts.file_pattern            = file_filter;
	popts.models_dir              = cfg.models_dir.empty() ? default_models_dir() : cfg.models_dir;
	popts.install_signal_handlers = false;
	popts.should_cancel = [this, client_fd]() {
		return stop_requested_.load(std::memory_order_acquire) ||
		       http::peer_disconnected(client_fd);
	};

	auto send_chunk = [&](const std::string &line) -> bool {
		return http::send_chunked_frame(client_fd, line);
	};

	const PullModelFn &pull_fn = opts_.pull_model_fn ? opts_.pull_model_fn : PullModelFn(pull_hf_model);

	if (pr.stream) {
		if (!http::send_sse_headers(client_fd, cors, "application/x-ndjson"))
			return;

		bool        client_ok = true;
		CachedModel pulled;
		std::vector<std::string> choices;
		std::string err;
		const int rc = pull_fn(
			popts,
			[&](const PullProgressEvent &ev) -> bool {
				if (ev.status == "success")
					return true; /* emit after catalog refresh */
				const std::string line =
					format_ollama_pull_status(ev.status, ev.digest, ev.total, ev.completed) +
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
				msg += " (specify owner/repo:<quant>, e.g. " + choices.front() + ")";
			}
			(void)send_chunk(format_ollama_error(msg) + "\n");
			(void)http::send_chunked_eof(client_fd);
			return;
		}
		std::string rerr;
		int         rrc = 0;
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
	CachedModel              pulled;
	std::vector<std::string> choices;
	std::string              err;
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
	int         rrc = 0;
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
	std::string         perr;
	if (parse_ollama_delete_request(j, dr, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr, cors);
		return;
	}

	std::lock_guard<std::mutex> llk(lifecycle_mu_);

	/* 1. Custom overlay in OllamaModelStore (base weights untouched). */
	if (ollama_store_) {
		bool        removed = false;
		std::string serr;
		const int   erc = ollama_store_->erase(dr.model, &removed, &serr);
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
				? canonical_path_for_compare(check_cfg.models_dir + "/" + cm->dir_name)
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
				const std::string *paths[] = {&m.model_path,       &m.draft_model_path,
				                              &m.mtp_model_path,   &m.dflash2_model_path,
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
	std::string                target_id;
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
	if (const std::string prot = find_protecting_explicit_model(cfg, matched_cached); !prot.empty()) {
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
		std::mutex            &mu;
		std::set<std::string> &active;
		std::string            key;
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
	RouterConfig                 next = copy_config();
	if (const std::string prot = find_protecting_explicit_model(next, matched_cached); !prot.empty()) {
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
		next.models.erase(
			std::remove_if(next.models.begin(), next.models.end(),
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
	const int   rrc = remove_cached_model(cfg.models_dir, target_id, &rerr);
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
	std::string       perr;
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
	const RouterConfig          cfg = copy_config();
	if (name_collides_with_base_catalog(cfg, cpr.destination)) {
		send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
		                    "model_name_conflict", "conflict",
		                    "cannot overwrite configured or cached model '" +
		                            cpr.destination + "'",
		                    cors);
		return;
	}

	const RouterModelConfig        *base = nullptr;
	std::optional<RouterProfile>    prof;
	std::vector<std::string>        adapters;
	std::optional<CustomOllamaModel> src_custom;
	if (!resolve_custom_or_router_model(cfg, cpr.source, base, prof, adapters, &src_custom) || !base) {
		send_error_envelope(client_fd, 404, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "source model '" + cpr.source + "' not found", cors);
		return;
	}

	const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		std::chrono::system_clock::now().time_since_epoch()).count();
	const std::string ts = format_ollama_timestamp(now_ns);

	CustomOllamaModel dst;
	if (src_custom.has_value()) {
		dst = *src_custom;
	} else {
		dst.from     = base->id;
		dst.adapters = std::move(adapters);
		if (prof.has_value()) {
			dst.profile       = *prof;
			dst.system_prompt = prof->system_prompt;
		}
	}
	dst.name        = cpr.destination;
	dst.created_at  = ts;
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
	std::string         perr;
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
	const RouterConfig          cfg = copy_config();
	if (name_collides_with_base_catalog(cfg, crt.model)) {
		send_error_envelope(
			client_fd, 409, ErrorEnvelope::Ollama, "conflict", "model_name_conflict",
			"conflict",
			"cannot overwrite configured or cached model '" + crt.model + "'", cors);
		return;
	}

	const RouterModelConfig         *base = nullptr;
	std::optional<RouterProfile>     parent_prof;
	std::vector<std::string>         parent_adapters;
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
		std::chrono::system_clock::now().time_since_epoch()).count();
	const std::string ts = format_ollama_timestamp(now_ns);

	CustomOllamaModel cm;
	if (parent_custom.has_value()) {
		cm = *parent_custom;
	} else {
		cm.from     = base->id;
		cm.adapters = std::move(parent_adapters);
		if (parent_prof.has_value()) {
			cm.profile       = *parent_prof;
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
	apply_ollama_options_to_profile(crt.options, crt.enable_thinking, crt.reasoning_effort, cm.profile);
	cm.profile.name          = cm.name;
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

uint16_t CinderRouterServer::bound_port() const
{
	return bound_port_.load(std::memory_order_acquire);
}

PoolStatusSnapshot CinderRouterServer::pool_snapshot() const
{
	if (!pool_)
		return PoolStatusSnapshot{};
	return pool_->snapshot();
}

int CinderRouterServer::start(std::string *err)
{
	if (started_) {
		set_err(err, "router server already started");
		return -EALREADY;
	}
	if (!http::is_valid_api_key(opts_.api_key)) {
		set_err(err, "invalid --api-key (must be printable non-whitespace ASCII)");
		return -EINVAL;
	}
	if (int crc = http::parse_cors_origin_config(opts_.cors_origin, cors_cfg_, err); crc != 0)
		return crc;
	if (opts_.max_connections == 0u)
		opts_.max_connections = 64u;
	if (opts_.socket_path.empty())
		opts_.socket_path = default_socket_path();

	if (!opts_.logger_initialized &&
	    (has_any_log_override(cfg_.log) ||
	     (opts_.cli_overrides && has_any_log_override(opts_.cli_overrides->log)))) {
		const log::LogConfigOverrides cli_ov =
			opts_.cli_overrides ? opts_.cli_overrides->log : log::LogConfigOverrides{};
		if (int lrc = log::init(log::resolve_log_config(cli_ov, cfg_.log), err); lrc != 0)
			return lrc;
	}
	const log::LogRuntimeState rlog = log::runtime_state();
	if (!cfg_.log.level.has_value())
		cfg_.log.level = rlog.configured_level;
	if (!cfg_.log.log_prompts.has_value())
		cfg_.log.log_prompts = rlog.log_prompts;
	if (!cfg_.log.full_logging.has_value())
		cfg_.log.full_logging = rlog.full_logging;

	ChildProcessOps ops;
	if (injected_child_ops_.has_value()) {
		ops          = *injected_child_ops_;
		runtime_dir_ = opts_.runtime_dir;
	} else {
		if (!opts_.runtime_dir.empty()) {
			runtime_dir_      = opts_.runtime_dir;
			owns_runtime_dir_ = false;
			(void)::mkdir(runtime_dir_.c_str(), 0700);
		} else {
			std::string tmpl = "/tmp/cinder-router-XXXXXX";
			std::vector<char> buf(tmpl.begin(), tmpl.end());
			buf.push_back('\0');
			char *created = ::mkdtemp(buf.data());
			if (!created) {
				set_err(err, "failed to create router runtime dir: " + std::string(std::strerror(errno)));
				return -errno;
			}
			(void)::chmod(created, 0700);
			runtime_dir_      = created;
			owns_runtime_dir_ = true;
		}
		PosixChildOptions popts;
		popts.stop_grace_ms =
			std::max<uint32_t>(1000u, saturate_sec_to_ms(cfg_.shutdown_timeout_sec));
		popts.calibration_path = cfg_.calibration_path;
		popts.no_calibration = cfg_.no_calibration;
		popts.log = cfg_.log;
		popts.log.format = log::LogFormat::Json;
		ops = make_posix_child_ops(paths_, runtime_dir_, popts);
	}
	{
		const std::string store_dir = !cfg_.models_dir.empty() ? cfg_.models_dir : runtime_dir_;
		if (!store_dir.empty()) {
			ollama_store_ = std::make_unique<OllamaModelStore>(store_dir);
			std::string serr;
			if (const int lrc = ollama_store_->load(&serr); lrc != 0) {
				set_err(err, serr.empty() ? "failed to load custom Ollama model store" : serr);
				ollama_store_.reset();
				if (owns_runtime_dir_) {
					remove_dir_files_and_rmdir(runtime_dir_);
					owns_runtime_dir_ = false;
				}
				return lrc;
			}
		}
	}
	{
		const webui::StaticServeConfig init_wcfg =
			webui::resolve_webui_config(cfg_.ui_dir, cfg_.no_ui);
		std::lock_guard<std::mutex> lk(cfg_mu_);
		webui_cfg_ = init_wcfg;
	}
	max_request_body_bytes_.store(compute_router_max_request_body_bytes(cfg_),
	                              std::memory_order_release);
	pool_ = std::make_unique<DevicePoolManager>(std::move(ops));
	if (int rc = pool_->init(cfg_, err); rc != 0) {
		pool_.reset();
		if (owns_runtime_dir_) {
			remove_dir_files_and_rmdir(runtime_dir_);
			owns_runtime_dir_ = false;
		}
		return rc;
	}

	ListenEndpoint listen_ep;
	int brc = parse_listen_endpoint(cfg_.host, cfg_.port, listen_ep, err);
	if (brc == 0)
		brc = bind_listen_socket(listen_ep, 128, listen_sock_, err);
	if (brc != 0) {
		pool_->shutdown_all();
		pool_.reset();
		if (owns_runtime_dir_) {
			remove_dir_files_and_rmdir(runtime_dir_);
			owns_runtime_dir_ = false;
		}
		return brc;
	}
	bound_loopback_ = listen_sock_.is_loopback;
	bound_port_.store(listen_sock_.bound_port, std::memory_order_release);
	set_nosigpipe(listen_sock_.fd);
	set_nonblock(listen_sock_.fd);

	if (::pipe(wake_pipe_) != 0) {
		int e = errno;
		cleanup_listen_socket(listen_sock_);
		bound_port_.store(0u, std::memory_order_release);
		pool_->shutdown_all();
		pool_.reset();
		if (owns_runtime_dir_) {
			remove_dir_files_and_rmdir(runtime_dir_);
			owns_runtime_dir_ = false;
		}
		set_err(err, "pipe() failed: " + std::string(std::strerror(e)));
		return -e;
	}
	set_nonblock(wake_pipe_[0]);
	set_nonblock(wake_pipe_[1]);
	set_cloexec(wake_pipe_[0]);
	set_cloexec(wake_pipe_[1]);

	{
		KeepAwakeOptions kopts;
		kopts.enabled = opts_.config.keep_awake;
		kopts.grace_ms = opts_.keep_awake_grace_ms;
		kopts.reason = "Cinder router active request";
		keep_awake_ =
			std::make_unique<ActiveKeepAwake>(std::move(kopts), opts_.keep_awake_ops);
	}

	stop_requested_.store(false, std::memory_order_release);
	started_ = true;
	pool_->start_idle_reaper(opts_.idle_reaper_interval_ms);
	accept_thread_ = std::thread([this]() { accept_loop(); });
	return 0;
}

void CinderRouterServer::stop()
{
	if (!started_)
		return;
	started_ = false;
	stop_requested_.store(true, std::memory_order_release);
	log::notify_ring_shutdown();

	if (wake_pipe_[1] >= 0) {
		char b = 1;
		(void)::write(wake_pipe_[1], &b, 1u);
	}
	if (accept_thread_.joinable())
		accept_thread_.join();

	const uint32_t drain_sec = copy_config().shutdown_timeout_sec;
	bool need_force_stop = false;
	{
		std::unique_lock<std::mutex> lk(conn_mu_);
		if (active_conns_ > 0u && drain_sec > 0u) {
			conn_cv_.wait_for(lk, std::chrono::seconds(drain_sec),
					  [&]() { return active_conns_ == 0u; });
		}
		if (active_conns_ > 0u) {
			for (int fd : active_client_fds_)
				(void)::shutdown(fd, SHUT_RDWR);
			for (int fd : active_upstream_fds_)
				(void)::shutdown(fd, SHUT_RDWR);
			need_force_stop = true;
		}
	}

	/* Cancel in-flight cold loads/acquire waiters BEFORE waiting for active handlers to exit. */
	if (need_force_stop && pool_)
		pool_->shutdown_all();

	if (need_force_stop) {
		std::unique_lock<std::mutex> lk(conn_mu_);
		conn_cv_.wait(lk, [&]() { return active_conns_ == 0u; });
	}

	if (pool_) {
		pool_->shutdown_all();
		pool_.reset();
	}
	if (keep_awake_)
		keep_awake_->shutdown();
	cleanup_listen_socket(listen_sock_);
	for (int i = 0; i < 2; ++i) {
		if (wake_pipe_[i] >= 0) {
			::close(wake_pipe_[i]);
			wake_pipe_[i] = -1;
		}
	}
	bound_port_.store(0u, std::memory_order_release);

	{
		std::lock_guard<std::mutex> lk(resp_mu_);
		resp_map_.clear();
		resp_lru_.clear();
	}

	if (owns_runtime_dir_) {
		remove_dir_files_and_rmdir(runtime_dir_);
		owns_runtime_dir_ = false;
	}
}

void CinderRouterServer::record_response_route(const std::string &resp_id,
                                               const std::string &model_id,
                                               pid_t child_pid)
{
	if (resp_id.empty() || model_id.empty() || child_pid <= 0)
		return;
	std::lock_guard<std::mutex> lk(resp_mu_);
	if (auto it = resp_map_.find(resp_id); it != resp_map_.end()) {
		it->second->model_id  = model_id;
		it->second->child_pid = child_pid;
		resp_lru_.splice(resp_lru_.begin(), resp_lru_, it->second);
		return;
	}
	while (resp_lru_.size() >= kMaxResponseRoutes) {
		resp_map_.erase(resp_lru_.back().resp_id);
		resp_lru_.pop_back();
	}
	resp_lru_.push_front(ResponseRouteEntry{resp_id, model_id, child_pid});
	resp_map_[resp_id] = resp_lru_.begin();
}

bool CinderRouterServer::lookup_response_route(const std::string &resp_id,
                                               std::string &out_model_id,
                                               pid_t &out_child_pid)
{
	if (resp_id.empty())
		return false;
	std::lock_guard<std::mutex> lk(resp_mu_);
	auto it = resp_map_.find(resp_id);
	if (it == resp_map_.end())
		return false;
	resp_lru_.splice(resp_lru_.begin(), resp_lru_, it->second);
	out_model_id  = it->second->model_id;
	out_child_pid = it->second->child_pid;
	return true;
}

void CinderRouterServer::prune_response_route(const std::string &resp_id,
                                              std::optional<pid_t> expected_pid)
{
	if (resp_id.empty())
		return;
	std::lock_guard<std::mutex> lk(resp_mu_);
	auto it = resp_map_.find(resp_id);
	if (it == resp_map_.end())
		return;
	if (expected_pid.has_value() && it->second->child_pid != *expected_pid)
		return;
	resp_lru_.erase(it->second);
	resp_map_.erase(it);
}

bool CinderRouterServer::is_slot_ready_with_pid(const std::string &model_id,
                                                pid_t expected_pid) const
{
	if (!pool_ || model_id.empty() || expected_pid <= 0)
		return false;
	const PoolStatusSnapshot snap = pool_->snapshot();
	for (const auto &sl : snap.slots) {
		if (sl.id == model_id)
			return sl.state == SlotState::Ready && sl.pid == expected_pid;
	}
	return false;
}

void apply_cli_overrides_to_config(RouterConfig &cfg, const RouterCliOverrides &ov)
{
	if (ov.host.has_value())                  cfg.host                  = *ov.host;
	if (ov.port.has_value())                  cfg.port                  = *ov.port;
	if (ov.auto_policy.has_value())           cfg.auto_policy           = *ov.auto_policy;
	if (ov.auto_disagg.has_value())
		cfg.auto_disagg = *ov.auto_disagg;
	if (ov.max_loaded.has_value())            cfg.max_loaded            = *ov.max_loaded;
	if (ov.idle_ttl_sec.has_value())          cfg.idle_ttl_sec          = *ov.idle_ttl_sec;
	if (ov.load_wait_timeout_sec.has_value()) cfg.load_wait_timeout_sec = *ov.load_wait_timeout_sec;
	if (ov.shutdown_timeout_sec.has_value())  cfg.shutdown_timeout_sec  = *ov.shutdown_timeout_sec;
	if (ov.no_discover_cache) {
		cfg.discover_cache = false;
		cfg.models.erase(std::remove_if(cfg.models.begin(), cfg.models.end(),
						[](const RouterModelConfig &m) { return m.discovered; }),
				 cfg.models.end());
	}
	if (ov.keep_awake.has_value())
		cfg.keep_awake = *ov.keep_awake;
	if (ov.log.level.has_value())
		cfg.log.level = ov.log.level;
	if (ov.log.format.has_value())
		cfg.log.format = ov.log.format;
	if (ov.log.file_path.has_value())
		cfg.log.file_path = ov.log.file_path;
	if (ov.log.max_file_mb.has_value())
		cfg.log.max_file_mb = ov.log.max_file_mb;
	if (ov.log.max_backups.has_value())
		cfg.log.max_backups = ov.log.max_backups;
	if (ov.log.os_log.has_value())
		cfg.log.os_log = ov.log.os_log;
	if (ov.log.log_prompts.has_value())
		cfg.log.log_prompts = ov.log.log_prompts;
	if (ov.log.full_logging.has_value())
		cfg.log.full_logging = ov.log.full_logging;
	if (ov.no_calibration) {
		cfg.no_calibration = true;
		cfg.calibration_path.clear();
	} else if (ov.calibration_path.has_value()) {
		cfg.no_calibration = false;
		cfg.calibration_path = *ov.calibration_path;
	} else {
		if (const char *env_nc = std::getenv("CINDER_NO_CALIBRATION");
		    env_nc && (std::strcmp(env_nc, "1") == 0 || std::strcmp(env_nc, "true") == 0)) {
			cfg.no_calibration = true;
		} else if (const char *env_cp = std::getenv("CINDER_CALIBRATION_PATH");
		           env_cp && env_cp[0] != '\0') {
			cfg.calibration_path = env_cp;
		}
	}
	if (ov.ui_dir.has_value())
		cfg.ui_dir = *ov.ui_dir;
	if (ov.no_ui.has_value())
		cfg.no_ui = *ov.no_ui;
}

int CinderRouterServer::reload_config(std::string *err)
{
	std::lock_guard<std::mutex> rlk(reload_mu_);
	RouterConfig cur = copy_config();
	RouterConfig next;
	const std::string models_dir = cur.models_dir.empty() ? default_models_dir() : cur.models_dir;
	int rc = load_router_config(cur.config_path, models_dir, opts_.allow_auto_pull, next, err);
	if (rc != 0)
		return rc;
	if (opts_.cli_overrides.has_value()) {
		apply_cli_overrides_to_config(next, *opts_.cli_overrides);
	} else {
		next.calibration_path = cur.calibration_path;
		next.no_calibration = cur.no_calibration;
	}
	next.host = cur.host;
	next.port = cur.port;
	next.keep_awake = cur.keep_awake; /* the assertion owner is built once, in start() */
	if (!pool_) {
		set_err(err, "router server is not running");
		return -EINVAL;
	}
	rc = pool_->reload_config(next, err);
	if (rc != 0)
		return rc;
	const webui::StaticServeConfig next_webui =
		webui::resolve_webui_config(next.ui_dir, next.no_ui);
	{
		std::lock_guard<std::mutex> lk(cfg_mu_);
		cfg_ = next;
		webui_cfg_ = next_webui;
	}
	max_request_body_bytes_.store(compute_router_max_request_body_bytes(next),
	                              std::memory_order_release);
	return 0;
}

int CinderRouterServer::reload_config(const RouterConfig &new_cfg, std::string *err)
{
	std::lock_guard<std::mutex> rlk(reload_mu_);
	if (!pool_) {
		set_err(err, "router server is not running");
		return -EINVAL;
	}
	int rc = pool_->reload_config(new_cfg, err);
	if (rc != 0)
		return rc;
	const webui::StaticServeConfig next_webui =
		webui::resolve_webui_config(new_cfg.ui_dir, new_cfg.no_ui);
	{
		std::lock_guard<std::mutex> lk(cfg_mu_);
		cfg_ = new_cfg;
		webui_cfg_ = next_webui;
	}
	max_request_body_bytes_.store(compute_router_max_request_body_bytes(new_cfg),
	                              std::memory_order_release);
	return 0;
}

size_t CinderRouterServer::max_request_body_bytes() const
{
	return max_request_body_bytes_.load(std::memory_order_acquire);
}

void CinderRouterServer::register_conn_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_client_fds_.insert(fd);
}

void CinderRouterServer::unregister_conn_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_client_fds_.erase(fd);
}

void CinderRouterServer::register_upstream_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_upstream_fds_.insert(fd);
}

void CinderRouterServer::unregister_upstream_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_upstream_fds_.erase(fd);
}

void CinderRouterServer::accept_loop()
{
	while (!stop_requested_.load(std::memory_order_acquire)) {
		pollfd pfds[2]{};
		pfds[0].fd = listen_sock_.fd;
		pfds[0].events = POLLIN;
		pfds[1].fd     = wake_pipe_[0];
		pfds[1].events = POLLIN;

		int rc = ::poll(pfds, 2, 250);
		if (rc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (rc == 0)
			continue;
		if (pfds[1].revents & POLLIN) {
			char drain[64];
			while (::read(wake_pipe_[0], drain, sizeof(drain)) > 0) {}
			if (stop_requested_.load(std::memory_order_acquire))
				break;
		}
		if (!(pfds[0].revents & POLLIN))
			continue;

		for (;;) {
			int cfd = ::accept(listen_sock_.fd, nullptr, nullptr);
			if (cfd < 0) {
				if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
					break;
				break;
			}
			configure_client_socket(cfd);
			set_nosigpipe(cfd);
			set_cloexec(cfd);

			bool accepted = false;
			{
				std::lock_guard<std::mutex> lk(conn_mu_);
				if (!stop_requested_.load(std::memory_order_acquire) &&
				    active_conns_ < opts_.max_connections) {
					++active_conns_;
					active_client_fds_.insert(cfd);
					accepted = true;
				}
			}
			if (!accepted) {
				send_error_json(cfd, 503, false, "server_error",
				                "too_many_connections", "overloaded_error",
				                "router connection limit reached",
				                http::HttpReplyContext{});
				::close(cfd);
				continue;
			}

			try {
				std::thread([this, cfd]() {
					try {
						handle_connection(cfd);
					} catch (const std::exception &ex) {
						std::fprintf(stderr, "[cinder-router] connection error: %s\n", ex.what());
					} catch (...) {
						std::fprintf(stderr, "[cinder-router] unknown connection error\n");
					}
					{
						std::lock_guard<std::mutex> lk(conn_mu_);
						active_client_fds_.erase(cfd);
						::close(cfd);
						if (--active_conns_ == 0u)
							conn_cv_.notify_all();
					}
				}).detach();
			} catch (...) {
				std::lock_guard<std::mutex> lk(conn_mu_);
				active_client_fds_.erase(cfd);
				::close(cfd);
				if (--active_conns_ == 0u)
					conn_cv_.notify_all();
			}
		}
	}
}

void CinderRouterServer::handle_connection(int client_fd)
{
	http::HttpRequest req;
	std::string rerr;
	const int rrc = http::read_http_request(
		client_fd, req, max_request_body_bytes_.load(std::memory_order_acquire), 30000,
		&rerr);
	if (rrc < 0)
		return;

	std::string incoming_req_id;
	if (auto it = req.headers.find("x-request-id"); it != req.headers.end())
		incoming_req_id = it->second;
	const std::string req_id = log::sanitize_or_generate_request_id(incoming_req_id);
	RouterRequestLogScope req_log(client_fd, req.method.empty() ? "UNKNOWN" : req.method,
	                              req.path.empty() ? "/" : req.path, req_id,
	                              is_router_quiet_poll(req.method, req.path));

	const ErrorEnvelope err_env =
		req.path.empty() ? ErrorEnvelope::OpenAi : error_envelope_for_path(req.path);
	http::HttpReplyContext base_ctx{};
	base_ctx.request_id = req_id;
	if (rrc > 0) {
		if (rrc == 413) {
			send_error_envelope(client_fd, 413, err_env, "invalid_request_error",
			                    "payload_too_large", "request_too_large",
			                    rerr.empty() ? "request payload too large" : rerr,
			                    base_ctx);
		} else {
			send_error_envelope(client_fd, rrc, err_env, "invalid_request_error",
			                    "bad_request", "invalid_request_error",
			                    rerr.empty() ? http::http_status_text(rrc) : rerr,
			                    base_ctx);
		}
		return;
	}

	/* Block DNS rebinding on loopback listeners (matching cinder-serve). */
	if (bound_loopback_) {
		if (auto hit = req.headers.find("host");
		    hit != req.headers.end() && !http::is_loopback_host_header(hit->second)) {
			send_error_envelope(
				client_fd, 403, err_env, "invalid_request_error", "host_forbidden",
				"permission_error",
				"non-loopback Host header rejected on loopback listener", base_ctx);
			return;
		}
	}

	/* Evaluate CORS (preserves request_id). */
	http::HttpReplyContext cors = base_ctx;
	bool origin_rejected = false;
	http::evaluate_cors_policy(req.headers, cors_cfg_, /*allow_scope_hdr=*/false,
	                           /*is_preflight=*/(req.method == "OPTIONS"), cors,
	                           origin_rejected);

	if (origin_rejected) {
		send_error_envelope(client_fd, 403, err_env, "invalid_request_error",
		                    "origin_forbidden", "permission_error",
		                    "Origin not allowed by CORS policy", base_ctx);
		return;
	}

	if (req.method == "OPTIONS") {
		cors.is_preflight = true;
		send_http_response(client_fd, 204, nullptr, "", cors,
		                   "Access-Control-Max-Age: 86400\r\n");
		return;
	}

	/* Reject cross-site browser POST/DELETE requests when no explicit CORS opt-in is configured. */
	if ((req.method == "POST" || req.method == "DELETE") && !cors_cfg_.wildcard &&
	    cors_cfg_.allowed.empty() && http::is_cross_site_fetch(req.headers)) {
		send_error_envelope(client_fd, 403, err_env, "invalid_request_error",
		                    "cross_site_forbidden", "permission_error",
		                    "cross-site browser " + req.method + " rejected", base_ctx);
		return;
	}
	/* Health endpoints are always unauthenticated */
	if (req.path == "/health" || req.path == "/v1/health") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		const RouterConfig cfg        = copy_config();
		const PoolStatusSnapshot snap = pool_->snapshot();
		JsonValue out = JsonValue::make_object();
		out["status"]            = "ok";
		out["mode"]              = "router";
		out["loaded_models"]     = static_cast<int64_t>(snap.loaded_count);
		out["configured_models"] = static_cast<int64_t>(cfg.models.size());
		send_http_response(client_fd, 200, "application/json", json_stringify(out), cors);
		return;
	}

	/* Serve embedded Web UI unauthenticated before API-key check so the UI can prompt for keys. */
	{
		webui::StaticServeConfig wcfg;
		{
			std::lock_guard<std::mutex> lk(cfg_mu_);
			wcfg = webui_cfg_;
		}
		if (wcfg.enabled && (req.method == "GET" || req.method == "HEAD") &&
		    !webui::is_api_path(req.path)) {
			const webui::StaticServeResult sr =
				webui::try_serve_static(wcfg, req.method, req.path, req.headers);
			if (sr.handled) {
				req_log.ctx.quiet_poll = true;
				record_router_req_status(client_fd, sr.status);
				webui::send_static_response(client_fd, sr, cors);
				return;
			}
		}
	}

	/* Enforce external API key on all other endpoints */
	if (!http::verify_request_api_key(req.headers, opts_.api_key)) {
		send_error_envelope(client_fd, 401, err_env, "authentication_error",
		                    "invalid_api_key", "authentication_error",
		                    "invalid or missing API key", cors);
		return;
	}

	/* GET /v1/models */
	if (req.path == "/v1/models") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		const RouterConfig cfg        = copy_config();
		const PoolStatusSnapshot snap = pool_->snapshot();
		std::unordered_map<std::string, const SlotStatus *> slot_by_id;
		for (const auto &sl : snap.slots)
			slot_by_id[sl.id] = &sl;

		JsonValue data = JsonValue::make_array();
		auto make_entry = [&](const std::string &entry_id, const RouterModelConfig &m,
		                      const SlotStatus *sl, const std::string &profile_of,
		                      const std::string &alias_of,
		                      const std::string &lora_name = "") -> JsonValue {
			JsonValue item = JsonValue::make_object();
			item["id"]       = entry_id;
			item["object"]   = "model";
			item["owned_by"] = "cinder";
			const bool loaded = sl && sl->state == SlotState::Ready;
			item["loaded"]    = loaded;
			item["state"]     = sl ? slot_state_name(sl->state) : "unloaded";
			item["pinned"]    = sl ? sl->pinned : m.pin;
			int64_t ctx_len = 0;
			if (sl && sl->plan_valid) {
				ctx_len = static_cast<int64_t>(sl->plan.resolved_context_len);
				item["mode"]                  = fit_exec_mode_name(sl->plan.chosen_mode);
				item["context_length"] = ctx_len;
				item["max_model_len"] = ctx_len;
				item["estimated_metal_bytes"] = static_cast<int64_t>(sl->plan.metal_bytes);
				item["estimated_hip_bytes"]   = static_cast<int64_t>(sl->plan.hip_bytes);
			} else {
				ctx_len = static_cast<int64_t>(m.context_len);
				item["mode"]                  = m.mode_auto ? "auto" : fit_exec_mode_name(m.mode);
				item["context_length"] = ctx_len;
				item["max_model_len"] = ctx_len;
				item["estimated_metal_bytes"] = static_cast<int64_t>(sl ? sl->metal_reserved_bytes : 0u);
				item["estimated_hip_bytes"]   = static_cast<int64_t>(sl ? sl->hip_reserved_bytes : 0u);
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
					data.push_back(make_entry(alias + ":" + prof.name, m, sl, m.id, ""));
			}
			for (const auto &ln : m.lora_names) {
				data.push_back(make_entry(m.id + ":" + ln, m, sl, "", "", ln));
				for (const auto &alias : m.aliases)
					data.push_back(
						make_entry(alias + ":" + ln, m, sl, "", "", ln));
			}
		}
		if (ollama_store_) {
			std::unordered_map<std::string, const RouterModelConfig *> cfg_by_id;
			for (const auto &m : cfg.models)
				cfg_by_id[m.id] = &m;
			for (const CustomOllamaModel &cm : ollama_store_->list()) {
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
		root["data"]   = std::move(data);
		send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
		return;
	}

	/* GET /api/version (Ollama compatibility) */
	if (req.path == "/api/version") {
		if (req.method != "GET") {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error", "method not allowed", cors);
			return;
		}
		JsonValue root = JsonValue::make_object();
		root["version"] = read_cinder_version(paths_);
		send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
		return;
	}

	/* GET /api/tags (Ollama compatibility: aggregates configured + discovered models without waking children) */
	if (req.path == "/api/tags") {
		if (req.method != "GET") {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error", "method not allowed", cors);
			return;
		}
		const RouterConfig cfg = copy_config();
		const PoolStatusSnapshot snap = pool_->snapshot();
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
					models.push_back(
						make_tag(alias + ":" + prof.name, m.id, ""));
			}
			for (const auto &ln : m.lora_names) {
				models.push_back(make_tag(m.id + ":" + ln, "", ""));
				for (const auto &alias : m.aliases)
					models.push_back(make_tag(alias + ":" + ln, "", ""));
			}
		}
		if (ollama_store_) {
			std::unordered_map<std::string, const RouterModelConfig *> cfg_by_id;
			for (const auto &m : cfg.models)
				cfg_by_id[m.id] = &m;
			for (const CustomOllamaModel &cm : ollama_store_->list()) {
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
		return;
	}

	/* GET /api/ps (Ollama compatibility: aggregates currently loaded children from DevicePoolManager) */
	if (req.path == "/api/ps") {
		if (req.method != "GET") {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error", "method not allowed", cors);
			return;
		}
		const RouterConfig cfg = copy_config();
		const PoolStatusSnapshot snap = pool_->snapshot();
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
		return;
	}

	/* POST /api/pull, DELETE /api/delete, POST /api/copy, POST /api/create (Ollama model lifecycle) */
	if (req.path == "/api/pull" || req.path == "/api/delete" || req.path == "/api/copy" ||
	    req.path == "/api/create") {
		const char *expected = (req.path == "/api/delete") ? "DELETE" : "POST";
		if (req.method != expected) {
			send_error_envelope(
				client_fd, 405, ErrorEnvelope::Ollama, "invalid_request_error",
				"method_not_allowed", "invalid_request_error",
				std::string("method not allowed; expected ") + expected, cors);
			return;
		}
		if (req.path == "/api/pull")
			handle_ollama_pull(client_fd, cors, req.body);
		else if (req.path == "/api/delete")
			handle_ollama_delete(client_fd, cors, req.body);
		else if (req.path == "/api/copy")
			handle_ollama_copy(client_fd, cors, req.body);
		else
			handle_ollama_create(client_fd, cors, req.body);
		return;
	}

	/* GET /v1/status */
	if (req.path == "/v1/status") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		if (find_query_param(req.target, "model").has_value()) {
			handle_observer_child_get(client_fd, cors, req.target, "/v1/status");
			return;
		}
		const RouterConfig cfg        = copy_config();
		const PoolStatusSnapshot snap = pool_->snapshot();

		JsonValue hw = JsonValue::make_object();
		hw["host_ram_bytes"]       = static_cast<int64_t>(snap.hardware.host_ram_bytes);
		hw["metal_budget_bytes"]   = static_cast<int64_t>(snap.metal_budget_bytes);
		hw["metal_reserved_bytes"] = static_cast<int64_t>(snap.metal_reserved_bytes);
		hw["pinned_metal_bytes"]   = static_cast<int64_t>(snap.pinned_metal_bytes);
		hw["hip_available"]        = snap.hardware.hip_available;
		hw["hip_budget_bytes"]     = static_cast<int64_t>(snap.hip_budget_bytes);
		hw["hip_reserved_bytes"]   = static_cast<int64_t>(snap.hip_reserved_bytes);
		hw["pinned_hip_bytes"]     = static_cast<int64_t>(snap.pinned_hip_bytes);
		hw["loaded_count"]         = static_cast<int64_t>(snap.loaded_count);
		hw["max_loaded"]           = static_cast<int64_t>(snap.max_loaded);

		HostUmaStats uma;
		if (probe_host_uma_stats(uma)) {
			hw["uma_total_bytes"] = static_cast<int64_t>(uma.total_bytes);
			hw["uma_used_bytes"] = static_cast<int64_t>(uma.used_bytes);
			hw["uma_wired_bytes"] = static_cast<int64_t>(uma.wired_bytes);
			hw["uma_active_bytes"] = static_cast<int64_t>(uma.active_bytes);
			hw["uma_free_bytes"] = static_cast<int64_t>(uma.free_bytes);
			hw["metal_wired_limit_bytes"] =
				static_cast<int64_t>(uma.metal_wired_limit_bytes);
		}

		if (opts_.enable_daemon_telemetry) {
			DaemonTelemetry tel;
			if (probe_macrdnad(opts_.socket_path, &tel, 500) == 0) {
				JsonValue d = JsonValue::make_object();
				d["online"]         = true;
				d["product_name"]   = tel.product_name;
				d["pci_id"]         = tel.pci_id;
				d["gfx_target"]     = tel.gfx_target;
				d["active_clients"] = static_cast<int64_t>(tel.active_clients);
				if (tel.has_temp)
					d["gpu_temp_c"] = tel.gpu_temp_c;
				if (tel.has_mem) {
					d["vram_used_bytes"]  = static_cast<int64_t>(tel.vram_used_bytes);
					d["vram_total_bytes"] = static_cast<int64_t>(tel.vram_total_bytes);
					d["dart_used_bytes"]  = static_cast<int64_t>(tel.dart_used_bytes);
					d["dart_pool_bytes"]  = static_cast<int64_t>(tel.dart_pool_bytes);
				}
				hw["daemon"] = std::move(d);
			}
		}

		JsonValue models = JsonValue::make_array();
		for (const auto &sl : snap.slots) {
			JsonValue m = JsonValue::make_object();
			m["id"]                   = sl.id;
			m["state"]                = slot_state_name(sl.state);
			m["pinned"]               = sl.pinned;
			m["draining"]             = sl.draining;
			m["active_requests"]      = static_cast<int64_t>(sl.active_requests);
			m["port"]                 = static_cast<int64_t>(sl.port);
			m["pid"]                  = static_cast<int64_t>(sl.pid);
			m["metal_reserved_bytes"] = static_cast<int64_t>(sl.metal_reserved_bytes);
			m["hip_reserved_bytes"]   = static_cast<int64_t>(sl.hip_reserved_bytes);
			if (sl.plan_valid) {
				m["mode"]           = fit_exec_mode_name(sl.plan.chosen_mode);
				m["context_length"] = static_cast<int64_t>(sl.plan.resolved_context_len);
				m["reason"]         = sl.plan.reason;
			}
			if (!sl.last_error.empty())
				m["last_error"] = sl.last_error;
			models.push_back(std::move(m));
		}

		JsonValue root = JsonValue::make_object();
		root["status"]      = "ok";
		root["mode"]        = "router";
		root["auto_policy"] = auto_policy_name(cfg.auto_policy);
		root["hardware"]    = std::move(hw);
		root["models"]      = std::move(models);
		root["keep_awake_active"] = keep_awake_ && keep_awake_->is_active();
		root["logging"] = make_router_logging_config_json(log::runtime_state());
		send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
		return;
	}

	/* GET /v1/logs */
	if (req.path == "/v1/logs") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		handle_logs_list(client_fd, cors, req.target, req.headers);
		return;
	}

	/* GET /v1/logs/stream */
	if (req.path == "/v1/logs/stream") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		handle_logs_stream(client_fd, cors, req.target, req.headers);
		return;
	}

	/* POST /v1/logs/config */
	if (req.path == "/v1/logs/config") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		handle_logs_config(client_fd, cors, req.body, req.headers);
		return;
	}

	/* GET /metrics */
	if (req.path == "/metrics") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		if (find_query_param(req.target, "model").has_value()) {
			handle_observer_child_get(client_fd, cors, req.target, "/metrics");
			return;
		}
		const PoolStatusSnapshot snap = pool_->snapshot();
		std::ostringstream out;
		out << "# HELP cinder_router_loaded_models Number of loaded/loading models in the "
		       "router pool.\n"
		    << "# TYPE cinder_router_loaded_models gauge\n"
		    << "cinder_router_loaded_models " << snap.loaded_count << "\n"
		    << "# HELP cinder_router_reserved_bytes Reserved memory bytes per device "
		       "pool.\n"
		    << "# TYPE cinder_router_reserved_bytes gauge\n"
		    << "cinder_router_reserved_bytes{device=\"metal\"} "
		    << snap.metal_reserved_bytes << "\n"
		    << "cinder_router_reserved_bytes{device=\"hip\"} " << snap.hip_reserved_bytes
		    << "\n"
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
		    << "cinder_router_keep_awake_active "
		    << ((keep_awake_ && keep_awake_->is_active()) ? 1 : 0) << "\n";
		send_http_response(client_fd, 200, "text/plain; version=0.0.4; charset=utf-8",
		                   out.str(), cors);
		return;
	}

	/* GET /slots?model=<id> (read-only child slot telemetry proxy) */
	if (req.path == "/slots") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		if (query_param(req.target, "model").empty()) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "model_required", "invalid_request_error",
			                "query parameter 'model' is required", cors);
			return;
		}
		handle_observer_child_get(client_fd, cors, req.target, "/slots");
		return;
	}

	/* POST /v1/models/load */
	if (req.path == "/v1/models/load") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		JsonValue body;
		const JsonValue *mv = nullptr;
		if (json_parse(req.body, body) != 0 || !body.is_object() ||
		    !(mv = body.find("model")) || !mv->is_string() || mv->as_string().empty()) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "model_required", "invalid_request_error",
			                "field 'model' is required", cors);
			return;
		}
		const std::string requested = mv->as_string();
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (!resolve_router_model_name(cfg, requested, m, prof)) {
			send_error_json(client_fd, 404, false, "invalid_request_error",
			                "model_not_found", "not_found_error",
			                "unknown model: " + requested, cors);
			return;
		}
		const ActiveKeepAwake::Lease keep_awake_load = keep_awake_lease();
		AcquireResult acq = pool_->acquire(m->id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
		if (!acq.ok()) {
			const int st = (acq.error == AcquireError::NotFound) ? 404
				       : (acq.error == AcquireError::LoadFailed) ? 502 : 503;
			send_error_json(client_fd, st, false, "server_error",
			                acquire_error_name(acq.error), "overloaded_error",
			                acq.message, cors);
			return;
		}
		acq.lease.release();
		JsonValue resp = JsonValue::make_object();
		resp["status"]    = "ready";
		resp["model"]     = m->id;
		resp["cold_load"] = acq.cold_load;
		resp["evicted"]   = static_cast<int64_t>(acq.evicted);
		resp["plan"]      = fit_plan_to_json(acq.plan);
		send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
		return;
	}

	/* POST /v1/models/unload */
	if (req.path == "/v1/models/unload") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		JsonValue body;
		const JsonValue *mv = nullptr;
		if (json_parse(req.body, body) != 0 || !body.is_object() ||
		    !(mv = body.find("model")) || !mv->is_string() || mv->as_string().empty()) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "model_required", "invalid_request_error",
			                "field 'model' is required", cors);
			return;
		}
		const std::string requested = mv->as_string();
		const JsonValue *fv = body.find("force");
		const bool force = fv && fv->is_bool() && fv->as_bool();
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (!resolve_router_model_name(cfg, requested, m, prof)) {
			send_error_json(client_fd, 404, false, "invalid_request_error",
			                "model_not_found", "not_found_error",
			                "unknown model: " + requested, cors);
			return;
		}
		std::string uerr;
		int urc = pool_->unload_model(m->id, force, &uerr);
		if (urc == -EBUSY) {
			send_error_json(client_fd, 409, false, "invalid_request_error",
			                "model_busy", "invalid_request_error",
			                uerr.empty()
			                        ? "cannot unload model while requests are active"
			                        : uerr,
			                cors);
			return;
		}
		if (urc != 0) {
			send_error_json(client_fd, urc == -ENOENT ? 404 : 500, false,
			                "server_error", "unload_failed", "api_error",
			                uerr.empty() ? "unload failed" : uerr, cors);
			return;
		}
		JsonValue resp = JsonValue::make_object();
		resp["status"] = "unloaded";
		resp["model"]  = m->id;
		send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
		return;
	}

	/* POST /v1/memory/release */
	if (req.path == "/v1/memory/release") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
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
					send_error_json(
						client_fd, 400, false, "invalid_request_error",
						"invalid_device", "invalid_request_error",
						"device must be 'all', 'metal', or 'hip'", cors);
					return;
				}
				device_scope = dv->as_string();
			}
			if (const JsonValue *pv = body.find("include_pinned")) {
				if (!pv->is_bool()) {
					send_error_json(client_fd, 400, false,
					                "invalid_request_error", "invalid_param",
					                "invalid_request_error",
					                "include_pinned must be a boolean", cors);
					return;
				}
				include_pinned = pv->as_bool();
			}
		}
		ReleaseReport rep = pool_->release_memory(device_scope, include_pinned);
		if (!rep.error.empty()) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "invalid_device", "invalid_request_error", rep.error, cors);
			return;
		}
		auto to_arr = [](const std::vector<std::string> &v) {
			JsonValue a = JsonValue::make_array();
			for (const auto &s : v)
				a.push_back(s);
			return a;
		};
		JsonValue resp = JsonValue::make_object();
		resp["status"]         = "ok";
		resp["released"]       = to_arr(rep.released);
		resp["skipped_busy"]   = to_arr(rep.skipped_busy);
		resp["skipped_pinned"] = to_arr(rep.skipped_pinned);
		send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
		return;
	}

	/* POST /v1/router/reload */
	if (req.path == "/v1/router/reload") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		std::string rerr;
		int rrc2 = reload_config(&rerr);
		if (rrc2 != 0) {
			const int st = (rrc2 == -EINVAL || rrc2 == -ENOENT || rrc2 == -EFBIG) ? 400 : 500;
			send_error_json(client_fd, st, false, "invalid_request_error",
			                "reload_failed", "invalid_request_error",
			                rerr.empty() ? "config reload failed" : rerr, cors);
			return;
		}
		const RouterConfig cur = copy_config();
		JsonValue resp = JsonValue::make_object();
		resp["status"]            = "reloaded";
		resp["configured_models"] = static_cast<int64_t>(cur.models.size());
		send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
		return;
	}

	/* Stateful /v1/responses/{id} and /v1/responses/{id}/input_items routing */
	{
		std::string resp_item_id;
		bool is_input_items = false;
		if (parse_responses_item_path(req.path, resp_item_id, is_input_items)) {
			const bool method_ok = is_input_items
				? (req.method == "GET")
				: (req.method == "GET" || req.method == "DELETE");
			if (!method_ok) {
				send_error_json(client_fd, 405, false, "invalid_request_error",
				                "method_not_allowed", "invalid_request_error",
				                "method not allowed", cors);
				return;
			}
			std::string owner_model_id;
			pid_t owner_pid = 0;
			if (!lookup_response_route(resp_item_id, owner_model_id, owner_pid)) {
				send_response_not_found(client_fd, cors);
				return;
			}
			if (!is_slot_ready_with_pid(owner_model_id, owner_pid)) {
				prune_response_route(resp_item_id, owner_pid);
				send_response_not_found(client_fd, cors);
				return;
			}
			const RouterConfig cfg = copy_config();
			AcquireResult acq = pool_->acquire(
				owner_model_id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
			if (!acq.ok()) {
				if (acq.error == AcquireError::NotFound) {
					prune_response_route(resp_item_id, owner_pid);
					send_response_not_found(client_fd, cors);
					return;
				}
				const int status = (acq.error == AcquireError::LoadFailed) ? 502 : 503;
				send_error_json(client_fd, status, false, "server_error",
				                acquire_error_name(acq.error), "api_error",
				                acq.message, cors);
				return;
			}
			if (acq.lease.pid() != owner_pid) {
				prune_response_route(resp_item_id, owner_pid);
				send_response_not_found(client_fd, cors);
				return;
			}
			forward_http_to_child(client_fd, cors, owner_model_id, acq, req.path,
			                      req.method, req.target, req.headers, "", "", false,
			                      "", false, resp_item_id);
			return;
		}
	}

	/* Forwarded inference and utility routes */
	if (!is_forwarded_inference_path(req.path)) {
		send_error_envelope(client_fd, 404, err_env, "invalid_request_error", "not_found",
		                    "not_found_error", "unknown endpoint: " + req.path, cors);
		return;
	}
	const bool voices_bodyless =
		(req.method == "GET" && is_tts_voices_collection_path(req.path)) ||
		(req.method == "DELETE" && is_tts_voices_item_path(req.path));
	if (req.method != "POST" && !voices_bodyless) {
		const char *expected = is_tts_voices_collection_path(req.path)
		                               ? "expected GET or POST"
		                       : is_tts_voices_item_path(req.path) ? "expected DELETE"
		                                                           : "expected POST";
		send_error_envelope(client_fd, 405, err_env, "invalid_request_error",
		                    "method_not_allowed", "invalid_request_error", expected, cors);
		return;
	}

	bool is_audio_multipart = is_audio_multipart_path(req.path);
	const bool is_responses_post = (req.path == "/v1/responses");
	bool record_responses_route = false;
	bool injected_responses_model = false;
	std::string prev_resp_id;
	std::optional<pid_t> required_owner_pid;
	if (!is_audio_multipart && is_tts_path(req.path)) {
		auto ct_probe = req.headers.find("content-type");
		std::string tmp_b;
		if (ct_probe != req.headers.end() &&
		    parse_multipart_content_type(ct_probe->second, tmp_b, nullptr) == 0) {
			is_audio_multipart = true;
		}
	}
	JsonValue req_json;
	RouterConfig cfg = copy_config();
	std::string requested_model;
	std::string model_field_key = "model";
	std::string outbound_content_type = "application/json";

	if (voices_bodyless) {
		requested_model = query_param(req.target, "model");
		if (requested_model.empty()) {
			std::string sole_tts;
			size_t tts_count = 0u;
			for (const RouterModelConfig &mc : cfg.models) {
				if (mc.role == RouterModelRole::Tts) {
					sole_tts = mc.id;
					++tts_count;
				}
			}
			if (tts_count == 0u) {
				send_error_envelope(client_fd, 404, err_env,
				                    "invalid_request_error", "model_not_found",
				                    "not_found_error", "no tts model is registered",
				                    cors);
				return;
			}
			if (tts_count > 1u) {
				send_error_envelope(client_fd, 400, err_env,
				                    "invalid_request_error", "model_required",
				                    "invalid_request_error",
				                    "multiple tts models are registered; pass "
				                    "?model=<id>",
				                    cors);
				return;
			}
			requested_model = sole_tts;
		}
	} else if (is_audio_multipart) {
		auto ct_it = req.headers.find("content-type");
		if (ct_it == req.headers.end()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_request", "invalid_request_error",
			                    "missing Content-Type: multipart/form-data header",
			                    cors);
			return;
		}
		outbound_content_type = ct_it->second;
		std::string boundary;
		std::string merr;
		if (parse_multipart_content_type(ct_it->second, boundary, &merr) != 0) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_request", "invalid_request_error",
			                    merr.empty() ? "invalid multipart Content-Type" : merr,
			                    cors);
			return;
		}
		std::vector<MultipartPart> parts;
		if (parse_multipart_form_data(req.body, boundary, parts, &merr) != 0) {
			send_error_envelope(
				client_fd, 400, err_env, "invalid_request_error", "invalid_request",
				"invalid_request_error",
				merr.empty() ? "invalid multipart/form-data body" : merr, cors);
			return;
		}
		for (const MultipartPart &p : parts) {
			if (p.name == "model") {
				requested_model.assign(p.data.data(), p.data.size());
				break;
			}
		}
		if (requested_model.empty()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "model_required", "invalid_request_error",
			                    "multipart/form-data request must include a non-empty "
			                    "'model' field",
			                    cors);
			return;
		}
	} else {
		if (json_parse(req.body, req_json, nullptr,
		               JsonParseOptions{.preserve_key_order = true}) != 0 ||
		    !req_json.is_object()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_json", "invalid_request_error",
			                    "request body must be a JSON object", cors);
			return;
		}

		const bool is_show = (req.path == "/api/show");
		const bool is_tok_util = (req.path == "/tokenize" || req.path == "/detokenize");

		if (is_responses_post) {
			const JsonValue *sv = req_json.find("store");
			const bool store_explicit_false =
				(sv && sv->is_bool() && !sv->as_bool());
			record_responses_route = !store_explicit_false;
			if (const JsonValue *prv = req_json.find("previous_response_id");
			    prv && prv->is_string() && !prv->as_string().empty()) {
				prev_resp_id = prv->as_string();
			}
		}

		const JsonValue *mv = req_json.find("model");
		if (is_show &&
		    (!mv || mv->is_null() || (mv->is_string() && mv->as_string().empty()))) {
			if (const JsonValue *nv = req_json.find("name"); nv && !nv->is_null()) {
				mv = nv;
				model_field_key = "name";
			}
		}

		const bool model_omitted_or_empty =
			!mv || mv->is_null() || (mv->is_string() && mv->as_string().empty());
		if (is_responses_post && !prev_resp_id.empty() && model_omitted_or_empty) {
			std::string owner_model_id;
			pid_t owner_pid = 0;
			if (!lookup_response_route(prev_resp_id, owner_model_id, owner_pid)) {
				send_response_not_found(client_fd, cors);
				return;
			}
			if (!is_slot_ready_with_pid(owner_model_id, owner_pid)) {
				prune_response_route(prev_resp_id, owner_pid);
				send_response_not_found(client_fd, cors);
				return;
			}
			requested_model          = owner_model_id;
			req_json["model"]        = owner_model_id;
			injected_responses_model = true;
			required_owner_pid       = owner_pid;
		} else if (!mv || mv->is_null()) {
			if (is_tok_util) {
				const PoolStatusSnapshot snap = pool_->snapshot();
				std::string sole_ready;
				size_t ready_count = 0u;
				for (const auto &sl : snap.slots) {
					if (sl.state == SlotState::Ready) {
						sole_ready = sl.id;
						++ready_count;
					}
				}
				if (ready_count == 1u) {
					requested_model = sole_ready;
				} else if (cfg.models.size() == 1u) {
					requested_model = cfg.models[0].id;
				} else {
					send_error_envelope(
						client_fd, 400, err_env, "invalid_request_error",
						"model_required", "invalid_request_error",
						"model is required", cors);
					return;
				}
			} else {
				send_error_envelope(
					client_fd, 400, err_env, "invalid_request_error",
					"model_required", "invalid_request_error",
					"request must include a non-empty 'model' field", cors);
				return;
			}
		} else if (!mv->is_string() || mv->as_string().empty()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "model_required", "invalid_request_error",
			                    "request must include a non-empty 'model' field", cors);
			return;
		} else {
			requested_model = mv->as_string();
		}
	}

	const RouterModelConfig        *m_ptr = nullptr;
	std::optional<RouterProfile>    profile_copy;
	std::vector<std::string>        resolved_adapters;
	std::optional<CustomOllamaModel> matched_custom;
	if (!resolve_custom_or_router_model(cfg, requested_model, m_ptr, profile_copy,
	                                    resolved_adapters, &matched_custom)) {
		send_error_envelope(client_fd, 404, err_env, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "model not found: " + requested_model, cors);
		return;
	}
	if (req.path == "/api/show" && matched_custom.has_value()) {
		handle_ollama_custom_show(client_fd, cors, *matched_custom, *m_ptr);
		return;
	}
	std::string selected_lora;
	if (resolved_adapters.size() == 1u)
		selected_lora = resolved_adapters[0];
	const bool has_custom_multi_adapters = (resolved_adapters.size() > 1u);
	if (is_responses_post && !prev_resp_id.empty() && !required_owner_pid.has_value()) {
		std::string owner_model_id;
		pid_t owner_pid = 0;
		if (lookup_response_route(prev_resp_id, owner_model_id, owner_pid)) {
			if (!is_slot_ready_with_pid(owner_model_id, owner_pid)) {
				prune_response_route(prev_resp_id, owner_pid);
				send_response_not_found(client_fd, cors);
				return;
			}
			if (owner_model_id != m_ptr->id) {
				send_response_not_found(client_fd, cors);
				return;
			}
			required_owner_pid = owner_pid;
		} else {
			/* Unmapped previous_response_id: never cold-load an unloaded child (its in-memory
			 * ResponsesStore would be empty anyway). Only forward if a Ready slot already
			 * exists for m_ptr->id, pinned to that live PID. */
			const PoolStatusSnapshot snap = pool_->snapshot();
			pid_t ready_pid = 0;
			for (const auto &sl : snap.slots) {
				if (sl.id == m_ptr->id && sl.state == SlotState::Ready) {
					ready_pid = sl.pid;
					break;
				}
			}
			if (ready_pid <= 0) {
				send_response_not_found(client_fd, cors);
				return;
			}
			required_owner_pid = ready_pid;
		}
	}
	if ((req.path == "/v1/embeddings" || req.path == "/v1/rerank" || req.path == "/rerank" ||
	     req.path == "/api/embed" || req.path == "/api/embeddings" ||
	     req.path == "/v1/audio/speech") &&
	    (!selected_lora.empty() || has_custom_multi_adapters || req_json.find("lora") != nullptr ||
	     req_json.find("adapters") != nullptr)) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "unsupported_lora_selection", "invalid_request_error",
		                    "per-request LoRA selection is not supported on " + req.path,
		                    cors);
		return;
	}
	if (is_tts_path(req.path) && m_ptr->role != RouterModelRole::Auto &&
	    m_ptr->role != RouterModelRole::Tts) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "invalid_model_role", "invalid_request_error",
		                    "model '" + m_ptr->id + "' has role '" +
		                            router_role_name(m_ptr->role) +
		                            "' and does not serve " + req.path,
		                    cors);
		return;
	}
	if (!is_tts_path(req.path) && req.path != "/api/show" && req.path != "/tokenize" &&
	    req.path != "/detokenize" && m_ptr->role == RouterModelRole::Tts) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "invalid_model_role", "invalid_request_error",
		                    "model '" + m_ptr->id +
		                            "' has role 'tts' and only serves /v1/audio/speech and "
		                            "/v1/audio/voices",
		                    cors);
		return;
	}
	const std::string canonical_id    = m_ptr->id;
	bool              pending_pull    = m_ptr->pending_pull;
	std::string model_ref = m_ptr->model;
	std::string draft_model_ref = m_ptr->draft_model;
	std::string mtp_model_ref = m_ptr->mtp_model;
	std::string dflash2_model_ref = m_ptr->dflash2_model;
	std::string eagle3_model_ref = m_ptr->eagle3_model;
	std::string cur_model_path = m_ptr->model_path;
	std::string cur_draft_path = m_ptr->draft_model_path;
	std::string cur_mtp_path = m_ptr->mtp_model_path;
	std::string cur_dflash2_path = m_ptr->dflash2_model_path;
	std::string cur_eagle3_path = m_ptr->eagle3_model_path;
	std::string mmproj_ref = m_ptr->mmproj;
	std::string cur_mmproj_path = m_ptr->mmproj_path;
	if (has_custom_multi_adapters && req_json.is_object() &&
	    req_json.find("lora") == nullptr && req_json.find("adapters") == nullptr) {
		JsonValue arr = JsonValue::make_array();
		for (const std::string &ad : resolved_adapters) {
			JsonValue item = JsonValue::make_object();
			item["name"]   = ad;
			arr.push_back(std::move(item));
		}
		req_json["adapters"] = std::move(arr);
	}

	/* Parse Ollama keep_alive and short-circuit empty-request unloads BEFORE auto-pull so
	 * `{"model":"x","keep_alive":0}` or malformed `keep_alive` never downloads weights. */
	const bool is_ollama_keep_alive_path =
		req.path == "/api/chat" || req.path == "/api/generate" || req.path == "/api/embed" ||
		req.path == "/api/embeddings";
	OllamaKeepAlive keep_alive;
	bool            body_mutated = false;
	bool            ollama_lifecycle_only = false;
	if (is_ollama_keep_alive_path && req_json.is_object()) {
		if (const JsonValue *kv = req_json.find("keep_alive")) {
			std::string ka_err;
			if (parse_ollama_keep_alive(*kv, keep_alive, ka_err) != 0) {
				send_error_envelope(client_fd, 400, err_env,
				                    "invalid_request_error", "invalid_keep_alive",
				                    "invalid_request_error", ka_err, cors);
				return;
			}
			req_json.as_object().erase("keep_alive");
			body_mutated = true;
		}
		if (req.path == "/api/chat") {
			const JsonValue *msgs = req_json.find("messages");
			ollama_lifecycle_only =
				!msgs || msgs->is_null() || (msgs->is_array() && msgs->as_array().empty());
		} else if (req.path == "/api/generate") {
			const JsonValue *pr = req_json.find("prompt");
			const JsonValue *im = req_json.find("images");
			const bool no_prompt = !pr || pr->is_null() || (pr->is_string() && pr->as_string().empty());
			const bool no_images = !im || im->is_null() || (im->is_array() && im->as_array().empty());
			ollama_lifecycle_only = no_prompt && no_images;
		} else if (req.path == "/api/embed") {
			const JsonValue *in = req_json.find("input");
			ollama_lifecycle_only =
				!in || in->is_null() || (in->is_string() && in->as_string().empty()) ||
				(in->is_array() && in->as_array().empty());
		} else if (req.path == "/api/embeddings") {
			const JsonValue *pr = req_json.find("prompt");
			ollama_lifecycle_only = !pr || pr->is_null() || (pr->is_string() && pr->as_string().empty());
		}
		if (ollama_lifecycle_only && keep_alive.present && keep_alive.unload_now) {
			pool_->set_slot_keep_alive(canonical_id, 0);
			if (req.path == "/api/embed" || req.path == "/api/embeddings") {
				const bool legacy = (req.path == "/api/embeddings");
				JsonValue resp = JsonValue::make_object();
				if (legacy) {
					resp["embedding"] = JsonValue::make_array();
				} else {
					resp["model"] = requested_model.empty() ? canonical_id : requested_model;
					resp["embeddings"] = JsonValue::make_array();
					resp["total_duration"] = static_cast<int64_t>(0);
					resp["load_duration"] = static_cast<int64_t>(0);
					resp["prompt_eval_count"] = static_cast<int64_t>(0);
				}
				send_http_response(client_fd, 200, "application/json",
				                   json_stringify(resp), cors);
				return;
			}
			const JsonValue *sv = req_json.find("stream");
			const bool       streaming = !(sv && sv->is_bool() && !sv->as_bool());
			const std::string ts = format_rfc3339_utc(std::time(nullptr));
			JsonValue         resp = JsonValue::make_object();
			resp["model"]       = requested_model.empty() ? canonical_id : requested_model;
			resp["created_at"]  = ts;
			if (req.path == "/api/chat") {
				JsonValue msg = JsonValue::make_object();
				msg["role"]    = "assistant";
				msg["content"] = "";
				resp["message"] = std::move(msg);
			} else {
				resp["response"] = "";
			}
			resp["done"]        = true;
			resp["done_reason"] = "unload";
			std::string payload = json_stringify(resp);
			if (streaming)
				payload += "\n";
			send_http_response(client_fd, 200,
			                   streaming ? "application/x-ndjson" : "application/json",
			                   payload, cors);
			return;
		}
	}

	if (pending_pull && opts_.allow_auto_pull) {
		bool is_puller = false;
		{
			std::unique_lock<std::mutex> plk(pull_mu_);
			while (pulling_models_.count(canonical_id) != 0u)
				pull_cv_.wait(plk);
			RouterConfig latest = copy_config();
			bool still_pending = false;
			for (const auto &entry : latest.models) {
				if (entry.id == canonical_id) {
					still_pending = entry.pending_pull;
					model_ref = entry.model;
					draft_model_ref = entry.draft_model;
					mtp_model_ref = entry.mtp_model;
					dflash2_model_ref = entry.dflash2_model;
					eagle3_model_ref = entry.eagle3_model;
					cur_model_path = entry.model_path;
					cur_draft_path = entry.draft_model_path;
					cur_mtp_path = entry.mtp_model_path;
					cur_dflash2_path = entry.dflash2_model_path;
					cur_eagle3_path = entry.eagle3_model_path;
					mmproj_ref = entry.mmproj;
					cur_mmproj_path = entry.mmproj_path;
					break;
				}
			}
			if (still_pending) {
				pulling_models_.insert(canonical_id);
				is_puller = true;
			}
		}
		if (is_puller) {
			const ActiveKeepAwake::Lease keep_awake_pull = keep_awake_lease();
			struct PullGuard {
				std::mutex              &mu;
				std::condition_variable &cv;
				std::set<std::string>   &set;
				std::string              id;
				~PullGuard()
				{
					{
						std::lock_guard<std::mutex> lk(mu);
						set.erase(id);
					}
					cv.notify_all();
				}
			} guard{pull_mu_, pull_cv_, pulling_models_, canonical_id};

			const std::string models_dir = cfg.models_dir.empty() ? default_models_dir() : cfg.models_dir;
			auto pull_if_unresolved = [&](const std::string &ref,
						      const std::string &existing_path,
						      std::string &out_path,
						      std::string &perr) -> bool {
				if (ref.empty() || !existing_path.empty()) {
					out_path.clear();
					return true;
				}
				bool attempted = false;
				out_path = resolve_or_pull_model_arg(paths_, ref, models_dir, true, &attempted, &perr);
				return !out_path.empty();
			};

			std::string resolved_model, resolved_draft, resolved_mtp, resolved_dflash2,
				resolved_eagle3, resolved_mmproj, pull_err;
			if (!pull_if_unresolved(model_ref, cur_model_path, resolved_model,
			                        pull_err) ||
			    !pull_if_unresolved(draft_model_ref, cur_draft_path, resolved_draft,
			                        pull_err) ||
			    !pull_if_unresolved(mtp_model_ref, cur_mtp_path, resolved_mtp,
			                        pull_err) ||
			    !pull_if_unresolved(dflash2_model_ref, cur_dflash2_path,
			                        resolved_dflash2, pull_err) ||
			    !pull_if_unresolved(eagle3_model_ref, cur_eagle3_path, resolved_eagle3,
			                        pull_err) ||
			    !pull_if_unresolved(mmproj_ref, cur_mmproj_path, resolved_mmproj,
			                        pull_err)) {
				send_error_envelope(client_fd, 502, err_env, "server_error",
				                    "model_pull_failed", "api_error",
				                    pull_err.empty() ? ("failed to pull model '" +
				                                        model_ref + "'")
				                                     : pull_err,
				                    cors);
				return;
			}

			std::string rerr;
			int rrc2 = 0;
			{
				std::lock_guard<std::mutex> rlk(reload_mu_);
				RouterConfig updated = copy_config();
				for (auto &entry : updated.models) {
					if (entry.id == canonical_id) {
						if (entry.model_path.empty() && !resolved_model.empty())
							entry.model_path = resolved_model;
						if (entry.draft_model_path.empty() && !resolved_draft.empty())
							entry.draft_model_path = resolved_draft;
						if (entry.mtp_model_path.empty() && !resolved_mtp.empty())
							entry.mtp_model_path = resolved_mtp;
						if (entry.dflash2_model_path.empty() &&
						    !resolved_dflash2.empty())
							entry.dflash2_model_path = resolved_dflash2;
						if (entry.eagle3_model_path.empty() &&
						    !resolved_eagle3.empty())
							entry.eagle3_model_path = resolved_eagle3;
						if (entry.mmproj_path.empty() && !resolved_mmproj.empty())
							entry.mmproj_path = resolved_mmproj;
						entry.pending_pull = false;
						break;
					}
				}
				rrc2 = pool_->reload_config(updated, &rerr);
				if (rrc2 == 0) {
					std::lock_guard<std::mutex> clk(cfg_mu_);
					cfg_ = updated;
				}
			}
			if (rrc2 != 0) {
				send_error_envelope(client_fd, 502, err_env, "server_error",
				                    "model_pull_failed", "api_error",
				                    rerr.empty() ? "failed to register pulled model"
				                                 : rerr,
				                    cors);
				return;
			}
		}
	}

	if (ollama_lifecycle_only && (req.path == "/api/chat" || req.path == "/api/generate")) {
		const ActiveKeepAwake::Lease keep_awake_load = keep_awake_lease();
		AcquireResult pre =
			pool_->acquire(canonical_id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
		if (!pre.ok()) {
			int status = 503;
			const char *anth_type = "overloaded_error";
			if (pre.error == AcquireError::NotFound) {
				status    = 404;
				anth_type = "not_found_error";
			} else if (pre.error == AcquireError::LoadFailed) {
				status    = 502;
				anth_type = "api_error";
			}
			send_error_envelope(client_fd, status, err_env, "server_error",
			                    acquire_error_name(pre.error), anth_type, pre.message,
			                    cors);
			return;
		}
		if (keep_alive.present) {
			pool_->set_slot_keep_alive(canonical_id,
			                           router_keep_alive_pool_sec(keep_alive),
			                           pre.lease.generation());
		}
		const JsonValue *sv = req_json.find("stream");
		const bool       streaming = !(sv && sv->is_bool() && !sv->as_bool());
		const std::string ts = format_rfc3339_utc(std::time(nullptr));
		JsonValue         resp = JsonValue::make_object();
		resp["model"]       = requested_model.empty() ? canonical_id : requested_model;
		resp["created_at"]  = ts;
		if (req.path == "/api/chat") {
			JsonValue msg = JsonValue::make_object();
			msg["role"]    = "assistant";
			msg["content"] = "";
			resp["message"] = std::move(msg);
		} else {
			resp["response"] = "";
		}
		resp["done"]        = true;
		resp["done_reason"] = "load";
		std::string payload = json_stringify(resp);
		if (streaming)
			payload += "\n";
		send_http_response(client_fd, 200,
		                   streaming ? "application/x-ndjson" : "application/json", payload,
		                   cors);
		return;
	}

	const std::string target_child_model =
		selected_lora.empty() ? canonical_id : (canonical_id + ":" + selected_lora);
	const bool need_model_rewrite =
		!voices_bodyless && !is_audio_multipart && (requested_model != target_child_model);
	if (has_custom_multi_adapters)
		body_mutated = true;
	std::string outbound_body;
	if (!is_audio_multipart && profile_copy.has_value() && is_profile_overlay_path(req.path)) {
		ProfileApiDialect dialect = ProfileApiDialect::OpenAiChat;
		if (is_anthropic_path(req.path))
			dialect = ProfileApiDialect::AnthropicMessages;
		else if (req.path == "/v1/responses")
			dialect = ProfileApiDialect::OpenAiResponses;
		else if (req.path == "/api/chat")
			dialect = ProfileApiDialect::OllamaChat;
		else if (req.path == "/api/generate")
			dialect = ProfileApiDialect::OllamaGenerate;
		apply_profile_overlay(*profile_copy, target_child_model, dialect, req_json);
		outbound_body = json_dumps_python(req_json, JsonDumpsOptions{.compact = true});
	} else if (need_model_rewrite || injected_responses_model || body_mutated) {
		req_json[model_field_key] = target_child_model;
		outbound_body = json_dumps_python(req_json, JsonDumpsOptions{.compact = true});
	} else {
		outbound_body = req.body;
	}

	/* Held across the cold-load wait and the whole forward to the child. */
	const ActiveKeepAwake::Lease keep_awake_request = keep_awake_lease();
	AcquireResult acq = pool_->acquire(canonical_id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
	if (!acq.ok()) {
		int status = 503;
		const char *anth_type = "overloaded_error";
		if (acq.error == AcquireError::NotFound) {
			status    = 404;
			anth_type = "not_found_error";
		} else if (acq.error == AcquireError::LoadFailed) {
			status    = 502;
			anth_type = "api_error";
		}
		send_error_envelope(client_fd, status, err_env, "server_error",
		                    acquire_error_name(acq.error), anth_type, acq.message, cors);
		return;
	}
	if (required_owner_pid.has_value() && acq.lease.pid() != *required_owner_pid) {
		prune_response_route(prev_resp_id, *required_owner_pid);
		send_response_not_found(client_fd, cors);
		return;
	}
	const int upstream_status = forward_http_to_child(
		client_fd, cors, canonical_id, acq, req.path, req.method, req.target, req.headers,
		outbound_content_type, outbound_body, need_model_rewrite, requested_model,
		record_responses_route, prev_resp_id);
	if (keep_alive.present && upstream_status >= 200 && upstream_status < 300) {
		pool_->set_slot_keep_alive(canonical_id, router_keep_alive_pool_sec(keep_alive),
		                           acq.lease.generation());
	}
}

void CinderRouterServer::handle_observer_child_get(int client_fd,
                                                   const http::HttpReplyContext &cors,
                                                   std::string_view req_target,
                                                   std::string_view child_path)
{
	const std::string requested = query_param(req_target, "model");
	if (requested.empty()) {
		send_error_json(client_fd, 400, false, "invalid_request_error", "model_required",
		                "invalid_request_error", "query parameter 'model' is required",
		                cors);
		return;
	}
	const RouterConfig cfg = copy_config();
	const RouterModelConfig *m = nullptr;
	const RouterProfile *prof = nullptr;
	if (!resolve_router_model_name(cfg, requested, m, prof) || !m) {
		send_error_json(client_fd, 404, false, "invalid_request_error", "model_not_found",
		                "not_found_error", "unknown model: " + requested, cors);
		return;
	}

	AcquireResult acq = pool_->acquire_observer(m->id);
	if (!acq.ok()) {
		int st = 503;
		const char *openai_type = "server_error";
		const char *anthropic_type = "overloaded_error";
		if (acq.error == AcquireError::NotFound) {
			st = 404;
			openai_type = "invalid_request_error";
			anthropic_type = "not_found_error";
		} else if (acq.error == AcquireError::NotLoaded) {
			st = 409;
			openai_type = "invalid_request_error";
			anthropic_type = "invalid_request_error";
		}
		send_error_json(client_fd, st, false, openai_type, acquire_error_name(acq.error),
		                anthropic_type, acq.message, cors);
		return;
	}

	const uint16_t child_port = acq.lease.port();
	int upstream_fd = connect_loopback_with_timeout(child_port, 2000);
	auto fail_telemetry = [&](const std::string &why) {
		send_error_json(client_fd, 502, false, "server_error",
		                "model_telemetry_unavailable", "api_error", why, cors);
	};
	if (upstream_fd < 0) {
		fail_telemetry("failed to connect to model child for '" + m->id +
		               "': " + std::strerror(-upstream_fd));
		return;
	}

	register_upstream_fd(upstream_fd);
	struct UpstreamGuard {
		CinderRouterServer *self;
		int fd;
		~UpstreamGuard()
		{
			if (fd >= 0) {
				self->unregister_upstream_fd(fd);
				::close(fd);
			}
		}
	} up_guard{this, upstream_fd};

	struct timeval tv{};
	tv.tv_sec = 3;
	tv.tv_usec = 0;
	(void)::setsockopt(upstream_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(upstream_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
	auto remaining_ms = [&]() -> int {
		const auto now = std::chrono::steady_clock::now();
		if (now >= deadline)
			return 0;
		const auto ms =
			std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
				.count();
		return ms <= 0 ? 1 : static_cast<int>(ms);
	};

	std::ostringstream up_req;
	up_req << "GET " << child_path << " HTTP/1.1\r\n"
	       << "Host: 127.0.0.1:" << child_port << "\r\n"
	       << "Authorization: Bearer " << acq.lease.child_token() << "\r\n";
	if (!cors.request_id.empty() && !http::has_bare_cr_or_lf(cors.request_id))
		up_req << "X-Request-Id: " << cors.request_id << "\r\n";
	up_req << "Connection: close\r\n\r\n";
	const std::string up_req_str = up_req.str();
	if (!http::send_all_fd(upstream_fd, up_req_str.data(), up_req_str.size(), remaining_ms())) {
		fail_telemetry("failed to send telemetry request to model child '" + m->id + "'");
		return;
	}

	http::HttpResponseHead up_head;
	std::string leftover;
	std::string head_err;
	if (http::read_http_response_head(upstream_fd, leftover, up_head, remaining_ms(), nullptr,
	                                  &head_err) != 0) {
		fail_telemetry(head_err.empty()
		                       ? ("model child telemetry timed out for '" + m->id + "'")
		                       : head_err);
		return;
	}
	if (up_head.status_code < 200 || up_head.status_code > 599) {
		fail_telemetry("unexpected upstream telemetry status " +
		               std::to_string(up_head.status_code) + " from model child '" + m->id +
		               "'");
		return;
	}

	constexpr size_t kMaxObserverBodyBytes = 4u * 1024u * 1024u;
	std::string resp_body;
	/* RFC 9112 §6.3: 204 and 304 responses never carry a message body, even if
	 * descriptive Content-Length or Transfer-Encoding headers are present. */
	if (up_head.status_code != 204 && up_head.status_code != 304) {
		auto poll_read_ready = [&]() -> bool {
			for (;;) {
				if (stop_requested_.load(std::memory_order_acquire))
					return false;
				const int rem = remaining_ms();
				if (rem <= 0)
					return false;
				pollfd pfd{upstream_fd, POLLIN, 0};
				const int pr = ::poll(&pfd, 1, rem);
				if (pr < 0 && errno == EINTR)
					continue;
				return pr > 0;
			}
		};

		if (up_head.chunked) {
			http::IncrementalChunkDecoder dec;
			std::string chunk_err;
			if (!leftover.empty()) {
				const auto st = dec.feed(leftover, resp_body, kMaxObserverBodyBytes,
				                         &chunk_err);
				if (st == http::IncrementalChunkDecoder::Status::Error) {
					fail_telemetry(chunk_err.empty()
					                       ? "invalid chunked telemetry body"
					                       : chunk_err);
					return;
				}
			}
			char buf[8192];
			while (!dec.finished()) {
				if (!poll_read_ready()) {
					fail_telemetry(
						"model child telemetry timed out reading chunked "
						"body");
					return;
				}
				const ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK)
						continue;
					fail_telemetry("error reading chunked telemetry body");
					return;
				}
				if (n == 0) {
					fail_telemetry(
						"model child closed connection during chunked "
						"telemetry");
					return;
				}
				const auto st =
					dec.feed(std::string_view(buf, static_cast<size_t>(n)),
				                 resp_body, kMaxObserverBodyBytes, &chunk_err);
				if (st == http::IncrementalChunkDecoder::Status::Error) {
					fail_telemetry(chunk_err.empty()
					                       ? "invalid chunked telemetry body"
					                       : chunk_err);
					return;
				}
			}
		} else if (up_head.has_content_length) {
			if (up_head.content_length > kMaxObserverBodyBytes) {
				fail_telemetry(
					"model child telemetry response exceeds 4 MiB limit");
				return;
			}
			resp_body.reserve(up_head.content_length);
			if (!leftover.empty()) {
				const size_t take =
					std::min(leftover.size(), up_head.content_length);
				resp_body.append(leftover.data(), take);
			}
			char buf[8192];
			while (resp_body.size() < up_head.content_length) {
				if (!poll_read_ready()) {
					fail_telemetry(
						"model child telemetry timed out reading body");
					return;
				}
				const size_t want = std::min(sizeof(buf), up_head.content_length -
				                                                  resp_body.size());
				const ssize_t n = ::recv(upstream_fd, buf, want, 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK)
						continue;
					fail_telemetry("error reading model child telemetry body");
					return;
				}
				if (n == 0) {
					fail_telemetry("model child closed connection before "
					               "Content-Length");
					return;
				}
				resp_body.append(buf, static_cast<size_t>(n));
			}
		} else {
			if (leftover.size() > kMaxObserverBodyBytes) {
				fail_telemetry(
					"model child telemetry response exceeds 4 MiB limit");
				return;
			}
			resp_body = std::move(leftover);
			char buf[8192];
			for (;;) {
				if (!poll_read_ready()) {
					fail_telemetry(
						"model child telemetry timed out reading body");
					return;
				}
				const ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK)
						continue;
					fail_telemetry("error reading model child telemetry body");
					return;
				}
				if (n == 0)
					break;
				if (resp_body.size() + static_cast<size_t>(n) >
				    kMaxObserverBodyBytes) {
					fail_telemetry(
						"model child telemetry response exceeds 4 MiB "
						"limit");
					return;
				}
				resp_body.append(buf, static_cast<size_t>(n));
			}
		}
	}

	std::string content_type;
	if (auto it = up_head.headers.find("content-type"); it != up_head.headers.end())
		content_type = it->second;
	if (content_type.empty()) {
		content_type = (child_path == "/metrics") ? "text/plain; charset=utf-8"
		                                          : "application/json";
	}
	send_http_response(client_fd, up_head.status_code, content_type.c_str(), resp_body, cors);
}

int CinderRouterServer::forward_http_to_child(
	int client_fd, const http::HttpReplyContext &cors, const std::string &canonical_id,
	AcquireResult &acq, std::string_view req_path, std::string_view method,
	std::string_view target, const std::unordered_map<std::string, std::string> &req_headers,
	std::string_view outbound_content_type, std::string_view outbound_body,
	bool need_model_rewrite, const std::string &requested_model, bool record_responses_route,
	const std::string &prune_resp_id)
{
	const ErrorEnvelope err_env = error_envelope_for_path(req_path);
	const uint16_t child_port   = acq.lease.port();
	const pid_t    child_pid    = acq.lease.pid();

	int upstream_fd = connect_loopback_with_timeout(child_port, 5000);
	auto fail_child_pre_headers = [&](const std::string &why, bool mark_crashed) {
		if (upstream_fd >= 0) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			upstream_fd = -1;
		}
		if (mark_crashed) {
			pool_->mark_child_crashed(canonical_id, child_pid);
			if (!prune_resp_id.empty())
				prune_response_route(prune_resp_id, child_pid);
		}
		std::string detail = why;
		if (mark_crashed && !runtime_dir_.empty()) {
			const std::string tail = read_child_log_tail(runtime_dir_, canonical_id, 1024u);
			if (!tail.empty())
				detail += "\nchild stderr:\n" + tail;
		}
		send_error_envelope(client_fd, 502, err_env, "server_error", "model_server_failed",
		                    "api_error", detail, cors);
	};

	if (upstream_fd < 0) {
		const int cerr = -upstream_fd;
		const bool child_dead = (cerr == ECONNREFUSED || cerr == ECONNRESET);
		fail_child_pre_headers("failed to connect to model child for '" + canonical_id + "': " +
				       std::strerror(cerr), child_dead);
		return 0;
	}
	register_upstream_fd(upstream_fd);

	std::ostringstream up_req;
	up_req << method << " " << target << " HTTP/1.1\r\n"
	       << "Host: 127.0.0.1:" << child_port << "\r\n";
	if (!outbound_content_type.empty() && (method == "POST" || !outbound_body.empty()))
		up_req << "Content-Type: " << outbound_content_type << "\r\n";
	if (method == "POST" || !outbound_body.empty())
		up_req << "Content-Length: " << outbound_body.size() << "\r\n";
	up_req << "Authorization: Bearer " << acq.lease.child_token() << "\r\n";
	if (!cors.request_id.empty() && !http::has_bare_cr_or_lf(cors.request_id))
		up_req << "X-Request-Id: " << cors.request_id << "\r\n";
	up_req << "Connection: close\r\n";
	for (const char *fwd_hdr : {"anthropic-version", "anthropic-beta", "accept"}) {
		if (auto it = req_headers.find(fwd_hdr); it != req_headers.end())
			up_req << fwd_hdr << ": " << it->second << "\r\n";
	}
	up_req << "\r\n";
	const std::string up_hdr_str = up_req.str();
	const bool write_ok =
		http::send_all_fd(upstream_fd, up_hdr_str.data(), up_hdr_str.size()) &&
		(outbound_body.empty() ||
	         http::send_all_fd(upstream_fd, outbound_body.data(), outbound_body.size()));
	/*
	 * If writing the body failed (e.g., child rejected early with 413/400 and closed its read half),
	 * still attempt to read an HTTP response from the child before assuming a crash.
	 */
	(void)write_ok;

	std::string up_raw;
	size_t hdr_end = std::string::npos;
	char buf[8192];
	while (hdr_end == std::string::npos) {
		pollfd pfds[2]{};
		pfds[0].fd     = upstream_fd;
		pfds[0].events = POLLIN;
		pfds[1].fd     = client_fd;
		pfds[1].events = POLLIN | POLLHUP | POLLERR;
		int pr = ::poll(pfds, 2, 1000);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			fail_child_pre_headers("poll error waiting for model child", false);
			return 0;
		}
		if (pr == 0)
			continue;
		if (client_disconnected(client_fd, pfds[1].revents)) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return 0;
		}
		if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
			ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0) {
				fail_child_pre_headers("model child closed connection before response headers", true);
				return 0;
			}
			up_raw.append(buf, static_cast<size_t>(n));
			hdr_end = up_raw.find("\r\n\r\n");
			if (hdr_end == std::string::npos &&
			    up_raw.size() > http::kMaxHttpHeaderBytes) {
				fail_child_pre_headers("model child sent oversized headers", false);
				return 0;
			}
		}
	}

	if (hdr_end > http::kMaxHttpHeaderBytes) {
		fail_child_pre_headers("model child sent oversized headers", false);
		return 0;
	}
	const std::string initial_body = up_raw.substr(hdr_end + 4u);

	http::HttpResponseHead up_head;
	std::string head_err;
	if (http::parse_http_response_head(std::string_view(up_raw.data(), hdr_end), up_head,
	                                   &head_err) != 0) {
		fail_child_pre_headers("model child sent malformed response headers: " + head_err,
		                       false);
		return 0;
	}

	const int up_status = up_head.status_code;
	std::string content_type;
	if (auto it = up_head.headers.find("content-type"); it != up_head.headers.end())
		content_type = it->second;
	const bool up_chunked = up_head.chunked;
	const std::optional<size_t> up_content_len =
		up_head.has_content_length ? std::optional<size_t>(up_head.content_length)
					   : std::nullopt;

	std::vector<std::pair<std::string, std::string>> up_headers;
	up_headers.reserve(up_head.headers.size());
	for (const auto &[low_k, val] : up_head.headers) {
		if (low_k == "connection" || low_k == "transfer-encoding" ||
		    low_k == "keep-alive" || low_k == "access-control-allow-origin" ||
		    low_k == "vary" || low_k == "x-request-id") {
			continue;
		}
		up_headers.emplace_back(low_k, val);
	}
	std::sort(up_headers.begin(), up_headers.end(),
	          [](const auto &a, const auto &b) { return a.first < b.first; });

	const std::string ct_low = lower_ascii(content_type);
	const bool is_sse = http::is_sse_content_type(content_type);
	const bool is_ndjson = ct_low.find("application/x-ndjson") != std::string::npos;
	const bool is_json       = ct_low.find("application/json") != std::string::npos;
	const bool is_audio = ct_low.rfind("audio/", 0u) == 0u;
	record_router_req_status(client_fd, up_status, canonical_id,
	                         is_sse || is_ndjson ||
	                                 (is_audio && (up_chunked || !up_content_len.has_value())));

	/* Path A: Streaming SSE / NDJSON / chunked audio relay */
	if (is_sse || is_ndjson || (is_audio && (up_chunked || !up_content_len.has_value()))) {
		if (!prune_resp_id.empty() && up_status == 404 && method != "POST")
			prune_response_route(prune_resp_id, child_pid);

		std::ostringstream resp_hdr;
		resp_hdr << "HTTP/1.1 " << up_status << " " << http::http_status_text(up_status)
			 << "\r\n";
		for (const auto &kv : up_headers) {
			if (lower_ascii(kv.first) == "content-length")
				continue;
			resp_hdr << kv.first << ": " << kv.second << "\r\n";
		}
		resp_hdr << "Transfer-Encoding: chunked\r\n";
		append_cors_headers(resp_hdr, cors);
		resp_hdr << "Connection: close\r\n\r\n";
		const std::string hdr_str = resp_hdr.str();
		if (!http::send_all_fd(client_fd, hdr_str.data(), hdr_str.size())) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return 0;
		}

		const bool rewrite_sse = need_model_rewrite && is_sse;
		const bool rewrite_ndjson = need_model_rewrite && is_ndjson && !is_sse;
		const bool inspect_sse_resp = record_responses_route && is_sse && up_status == 200;
		std::string pending_resp_id;
		constexpr size_t kMaxRouterSsePendingBytes = 16u * 1024u * 1024u;

		http::IncrementalChunkDecoder decoder;
		http::SseFrameParser sse_parser;
		http::NdjsonFrameParser ndjson_parser;
		auto handle_sse_event = [&](const http::SseEvent &ev,
		                            std::string *out_chunk) -> bool {
			if (inspect_sse_resp && pending_resp_id.empty()) {
				std::string resp_id;
				if (try_extract_sse_response_id_payload(ev.data, resp_id))
					pending_resp_id = std::move(resp_id);
			}
			if (out_chunk != nullptr)
				*out_chunk += rewrite_sse_event_model(ev, requested_model);
			return true;
		};
		auto handle_sse_comment = [&](std::string_view comment,
		                              std::string *out_chunk) -> bool {
			if (out_chunk != nullptr)
				*out_chunk += http::format_sse_comment(comment);
			return true;
		};
		auto emit_payload = [&](std::string_view decoded) -> bool {
			if (decoded.empty())
				return true;
			if (rewrite_sse) {
				std::string out_chunk;
				sse_parser.feed(
					decoded,
					[&](const http::SseEvent &ev) {
						return handle_sse_event(ev, &out_chunk);
					},
					[&](std::string_view comment) {
						return handle_sse_comment(comment, &out_chunk);
					},
					[&](const http::SseEvent &ctrl) {
						return handle_sse_event(ctrl, &out_chunk);
					});
				if (sse_parser.pending_bytes() > kMaxRouterSsePendingBytes)
					return false;
				return out_chunk.empty()
				               ? true
				               : http::send_chunked_frame(client_fd, out_chunk);
			}
			if (inspect_sse_resp && pending_resp_id.empty()) {
				sse_parser.feed(decoded, [&](const http::SseEvent &ev) {
					return handle_sse_event(ev, nullptr);
				});
				if (sse_parser.pending_bytes() > kMaxRouterSsePendingBytes)
					return false;
				/* Transparent raw byte relay while only inspecting for response ID. */
				return http::send_chunked_frame(client_fd, decoded);
			}
			if (!rewrite_ndjson)
				return http::send_chunked_frame(client_fd, decoded);
			std::string out_chunk;
			ndjson_parser.feed(decoded, [&](std::string_view one_line) {
				out_chunk += rewrite_ndjson_line_model(one_line, requested_model);
				return true;
			});
			return out_chunk.empty() ? true
			                         : http::send_chunked_frame(client_fd, out_chunk);
		};
		size_t raw_body_seen = 0u;
		auto process_bytes = [&](std::string_view raw_bytes) -> bool {
			if (!up_chunked) {
				std::string_view slice = raw_bytes;
				if (up_content_len.has_value()) {
					const size_t rem =
						(*up_content_len > raw_body_seen)
							? (*up_content_len - raw_body_seen)
							: 0u;
					if (slice.size() > rem)
						slice = slice.substr(0u, rem);
					raw_body_seen += slice.size();
				}
				return emit_payload(slice);
			}
			std::string decoded;
			if (decoder.feed(raw_bytes, decoded) ==
			    http::IncrementalChunkDecoder::Status::Error) {
				return false;
			}
			return emit_payload(decoded);
		};

		auto upstream_body_done = [&]() -> bool {
			if (up_chunked)
				return decoder.finished();
			if (up_content_len.has_value())
				return raw_body_seen >= *up_content_len;
			return false;
		};

		bool ok = true;
		if (!initial_body.empty())
			ok = process_bytes(initial_body);
		while (ok && !upstream_body_done()) {
			struct pollfd pfds[2];
			std::memset(pfds, 0, sizeof(pfds));
			pfds[0].fd     = upstream_fd;
			pfds[0].events = POLLIN;
			pfds[1].fd     = client_fd;
			pfds[1].events = POLLIN | POLLHUP | POLLERR;

			int pr = ::poll(pfds, 2, 250);
			if (pr < 0) {
				if (errno == EINTR)
					continue;
				ok = false;
				break;
			}
			if (pr == 0)
				continue;
			if (client_disconnected(client_fd, pfds[1].revents)) {
				ok = false;
				break;
			}
			if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
				ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK)
						continue;
					ok = false;
					break;
				}
				if (n == 0) {
					if (up_chunked && !decoder.finished())
						ok = false;
					else if (up_content_len.has_value() &&
					         raw_body_seen < *up_content_len)
						ok = false;
					break;
				}
				ok = process_bytes(std::string_view(buf, static_cast<size_t>(n)));
			}
		}

		const bool upstream_complete =
			ok && (!up_chunked || decoder.finished()) &&
			(!up_content_len.has_value() || raw_body_seen >= *up_content_len);
		if (upstream_complete && rewrite_sse) {
			std::string out_chunk;
			sse_parser.flush(
				[&](const http::SseEvent &ev) {
					return handle_sse_event(ev, &out_chunk);
				},
				[&](std::string_view comment) {
					return handle_sse_comment(comment, &out_chunk);
				},
				[&](const http::SseEvent &ctrl) {
					return handle_sse_event(ctrl, &out_chunk);
				});
			if (!out_chunk.empty())
				ok = http::send_chunked_frame(client_fd, out_chunk);
		} else if (upstream_complete && inspect_sse_resp && pending_resp_id.empty()) {
			sse_parser.flush([&](const http::SseEvent &ev) {
				return handle_sse_event(ev, nullptr);
			});
		} else if (upstream_complete && rewrite_ndjson &&
		           ndjson_parser.pending_bytes() > 0u) {
			std::string tail;
			ndjson_parser.flush([&](std::string_view one_line) {
				tail += rewrite_ndjson_line_model(one_line, requested_model);
				return true;
			});
			if (!tail.empty())
				ok = http::send_chunked_frame(client_fd, tail);
		}
		const bool final_ok = ok && upstream_complete;
		if (final_ok && inspect_sse_resp && !pending_resp_id.empty())
			record_response_route(pending_resp_id, canonical_id, child_pid);
		if (final_ok)
			(void)http::send_chunked_eof(client_fd);

		unregister_upstream_fd(upstream_fd);
		::close(upstream_fd);
		return final_ok ? up_status : 0;
	}

	/* Path A2: Fixed-Content-Length binary audio relay (stream without buffering) */
	if (is_audio && !up_chunked && up_content_len.has_value()) {
		const size_t total_len = *up_content_len;
		std::ostringstream resp_hdr;
		resp_hdr << "HTTP/1.1 " << up_status << " " << http::http_status_text(up_status)
			 << "\r\n";
		for (const auto &kv : up_headers) {
			if (lower_ascii(kv.first) == "content-length")
				continue;
			resp_hdr << kv.first << ": " << kv.second << "\r\n";
		}
		resp_hdr << "Content-Length: " << total_len << "\r\n";
		append_cors_headers(resp_hdr, cors);
		resp_hdr << "Connection: close\r\n\r\n";
		const std::string hdr_str = resp_hdr.str();
		bool ok = http::send_all_fd(client_fd, hdr_str.data(), hdr_str.size());
		size_t sent_bytes = 0u;
		if (ok && !initial_body.empty()) {
			const size_t take = std::min(initial_body.size(), total_len);
			if (take > 0u)
				ok = http::send_all_fd(client_fd, initial_body.data(), take);
			sent_bytes += take;
		}
		while (ok && sent_bytes < total_len) {
			struct pollfd pfds[2];
			std::memset(pfds, 0, sizeof(pfds));
			pfds[0].fd = upstream_fd;
			pfds[0].events = POLLIN;
			pfds[1].fd = client_fd;
			pfds[1].events = POLLIN | POLLHUP | POLLERR;

			int pr = ::poll(pfds, 2, 250);
			if (pr < 0) {
				if (errno == EINTR)
					continue;
				break;
			}
			if (pr == 0)
				continue;
			if (client_disconnected(client_fd, pfds[1].revents)) {
				ok = false;
				break;
			}
			if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
				ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0 && errno == EINTR)
					continue;
				if (n <= 0)
					break;
				const size_t take =
					std::min(static_cast<size_t>(n), total_len - sent_bytes);
				if (take > 0u)
					ok = http::send_all_fd(client_fd, buf, take);
				sent_bytes += take;
			}
		}
		unregister_upstream_fd(upstream_fd);
		::close(upstream_fd);
		return (ok && sent_bytes >= total_len) ? up_status : 0;
	}

	/* Path B: Non-streaming response */
	std::string decoded_body;
	http::IncrementalChunkDecoder decoder;
	bool chunk_err = false;
	size_t raw_body_seen = initial_body.size();
	if (up_chunked) {
		chunk_err = (decoder.feed(initial_body, decoded_body) ==
		             http::IncrementalChunkDecoder::Status::Error);
	} else {
		decoded_body = initial_body;
	}

	auto body_complete = [&]() -> bool {
		if (up_chunked)
			return decoder.finished() || chunk_err;
		if (up_content_len.has_value())
			return raw_body_seen >= *up_content_len;
		return false;
	};

	while (!body_complete()) {
		pollfd pfds[2]{};
		pfds[0].fd     = upstream_fd;
		pfds[0].events = POLLIN;
		pfds[1].fd     = client_fd;
		pfds[1].events = POLLIN | POLLHUP | POLLERR;

		int pr = ::poll(pfds, 2, 500);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pr == 0)
			continue;
		if (client_disconnected(client_fd, pfds[1].revents)) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return 0;
		}
		if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
			ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				break;
			raw_body_seen += static_cast<size_t>(n);
			if (up_chunked) {
				chunk_err =
					(decoder.feed(std::string_view(buf, static_cast<size_t>(n)),
				                      decoded_body) ==
				         http::IncrementalChunkDecoder::Status::Error);
			} else {
				decoded_body.append(buf, static_cast<size_t>(n));
			}
		}
	}
	unregister_upstream_fd(upstream_fd);
	::close(upstream_fd);

	const bool check_post_404_prune = (!prune_resp_id.empty() && method == "POST" && up_status == 404);
	if (!prune_resp_id.empty() &&
	    ((method == "DELETE" && (up_status == 200 || up_status == 204 || up_status == 404)) ||
	     (method == "GET" && up_status == 404))) {
		prune_response_route(prune_resp_id, child_pid);
	}

	const bool want_record_json = record_responses_route && up_status == 200;
	if ((need_model_rewrite || want_record_json || check_post_404_prune) && is_json &&
	    !decoded_body.empty()) {
		JsonValue resp_json;
		if (json_parse(decoded_body, resp_json) == 0 && resp_json.is_object()) {
			if (check_post_404_prune) {
				const JsonValue *ev = resp_json.find("error");
				const JsonValue *cv = (ev && ev->is_object()) ? ev->find("code") : nullptr;
				if (cv && cv->is_string() && cv->as_string() == "response_not_found")
					prune_response_route(prune_resp_id, child_pid);
			}
			if (want_record_json) {
				if (const JsonValue *idv = resp_json.find("id");
				    idv && idv->is_string() && !idv->as_string().empty()) {
					record_response_route(idv->as_string(), canonical_id, child_pid);
				}
			}
			if (need_model_rewrite) {
				if (const JsonValue *rm = resp_json.find("model"); rm && rm->is_string()) {
					resp_json["model"] = requested_model;
					decoded_body       = json_stringify(resp_json);
				}
			}
		}
	}

	std::ostringstream resp_hdr;
	resp_hdr << "HTTP/1.1 " << up_status << " " << http::http_status_text(up_status) << "\r\n";
	for (const auto &kv : up_headers) {
		if (lower_ascii(kv.first) == "content-length")
			continue;
		resp_hdr << kv.first << ": " << kv.second << "\r\n";
	}
	resp_hdr << "Content-Length: " << decoded_body.size() << "\r\n";
	append_cors_headers(resp_hdr, cors);
	resp_hdr << "Connection: close\r\n\r\n";
	const std::string hdr_str = resp_hdr.str();
	bool client_ok = http::send_all_fd(client_fd, hdr_str.data(), hdr_str.size());
	if (client_ok && !decoded_body.empty())
		client_ok = http::send_all_fd(client_fd, decoded_body.data(), decoded_body.size());
	const bool body_ok = !chunk_err && (!up_chunked || decoder.finished()) &&
	                     (!up_content_len.has_value() || raw_body_seen >= *up_content_len);
	return (client_ok && body_ok) ? up_status : 0;
}

namespace
{

bool parse_router_log_query_filter(int client_fd, const http::HttpReplyContext &cors,
                                   std::string_view req_target, log::LogFilter &filter,
                                   bool &has_after_out)
{
	filter = log::LogFilter{};
	has_after_out = false;
	if (auto v = find_query_param(req_target, "after")) {
		if (!v->empty()) {
			if (!parse_strict_u64(*v, filter.after_seq)) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_after", "invalid_request_error",
				                "'after' must be a non-negative integer", cors);
				return false;
			}
			has_after_out = true;
		}
	}
	if (auto v = find_query_param(req_target, "limit")) {
		uint64_t lim = 0u;
		if (!parse_strict_u64(*v, lim) || lim < 1u || lim > 2000u) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "invalid_limit", "invalid_request_error",
			                "'limit' must be an integer between 1 and 2000", cors);
			return false;
		}
		filter.limit = static_cast<size_t>(lim);
	}
	if (auto v = find_query_param(req_target, "level")) {
		if (!v->empty() && !log::parse_log_level(*v, filter.min_level)) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "invalid_level", "invalid_request_error",
			                "invalid 'level' (expected error, warn, info, or debug)",
			                cors);
			return false;
		}
	}
	if (auto v = find_query_param(req_target, "component"))
		filter.component = *v;
	if (auto v = find_query_param(req_target, "q"))
		filter.query = *v;
	return true;
}

} /* namespace */

bool CinderRouterServer::require_logs_loopback(
	int client_fd, const std::unordered_map<std::string, std::string> &headers,
	const http::HttpReplyContext &cors, const char *endpoint_label)
{
	if (!opts_.api_key.empty())
		return true;
	http::HttpReplyContext err_ctx{};
	err_ctx.request_id = cors.request_id;
	if (!http::is_loopback_peer(client_fd)) {
		send_error_json(client_fd, 403, false, "permission_error", "loopback_required",
		                "permission_error",
		                std::string(endpoint_label) +
		                        " requires loopback access or --api-key authentication",
		                err_ctx);
		return false;
	}
	std::string hdr_err;
	if (!http::validate_loopback_request_headers(headers, &hdr_err)) {
		send_error_json(client_fd, 403, false, "permission_error", "origin_forbidden",
		                "permission_error",
		                hdr_err.empty() ? "cross-origin log request rejected" : hdr_err,
		                err_ctx);
		return false;
	}
	return true;
}

void CinderRouterServer::handle_logs_list(
	int client_fd, const http::HttpReplyContext &cors, std::string_view req_target,
	const std::unordered_map<std::string, std::string> &headers)
{
	if (!require_logs_loopback(client_fd, headers, cors, "GET /v1/logs"))
		return;

	log::LogFilter filter;
	bool has_after = false;
	if (!parse_router_log_query_filter(client_fd, cors, req_target, filter, has_after))
		return;
	const bool has_cursor = has_after;

	const std::optional<std::string> model_q = find_query_param(req_target, "model");
	uint64_t next_seq = 0u;
	std::vector<log::LogRecord> recs;
	if (model_q.has_value()) {
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (model_q->empty() || !resolve_router_model_name(cfg, *model_q, m, prof) || !m) {
			send_error_json(client_fd, 404, false, "invalid_request_error",
			                "model_not_found", "not_found_error",
			                "unknown model: " + *model_q, cors);
			return;
		}
		record_router_req_status(client_fd, 200, m->id);
		recs = read_child_log_records(runtime_dir_, m->id, filter, &next_seq, nullptr,
		                              has_cursor);
	} else {
		log::LogFilter snap_filter = filter;
		if (!has_cursor)
			snap_filter.limit = SIZE_MAX;
		recs = log::snapshot_ring(snap_filter, &next_seq);
		if (!has_cursor && filter.limit > 0u && recs.size() > filter.limit)
			recs.erase(recs.begin(),
			           recs.end() - static_cast<std::ptrdiff_t>(filter.limit));
	}

	std::string out;
	out.reserve(recs.size() * 256u + 256u);
	out += "{\"records\":[";
	for (size_t i = 0u; i < recs.size(); ++i) {
		if (i > 0u)
			out.push_back(',');
		out += log::format_record_json(recs[i]);
	}
	out += "],\"next_seq\":";
	out += std::to_string(next_seq);
	out += ",\"config\":";
	out += json_stringify(make_router_logging_config_json(log::runtime_state()));
	out += "}";
	send_http_response(client_fd, 200, "application/json", out, cors);
}

void CinderRouterServer::handle_logs_stream(
	int client_fd, const http::HttpReplyContext &cors, std::string_view req_target,
	const std::unordered_map<std::string, std::string> &headers)
{
	if (!require_logs_loopback(client_fd, headers, cors, "GET /v1/logs/stream"))
		return;

	log::LogFilter filter;
	bool has_after = false;
	if (!parse_router_log_query_filter(client_fd, cors, req_target, filter, has_after))
		return;
	bool has_last_event_id = false;
	if (auto it = headers.find("last-event-id"); it != headers.end()) {
		uint64_t last_id = 0u;
		const std::string trimmed = trim_ws(it->second);
		if (!trimmed.empty() && parse_strict_u64(trimmed, last_id)) {
			filter.after_seq = last_id;
			has_last_event_id = true;
		}
	}
	const bool has_cursor = has_after || has_last_event_id;

	const std::optional<std::string> model_q = find_query_param(req_target, "model");
	bool child_mode = false;
	std::string target_model_id;
	if (model_q.has_value()) {
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (model_q->empty() || !resolve_router_model_name(cfg, *model_q, m, prof) || !m) {
			send_error_json(client_fd, 404, false, "invalid_request_error",
			                "model_not_found", "not_found_error",
			                "unknown model: " + *model_q, cors);
			return;
		}
		child_mode = true;
		target_model_id = m->id;
	}

	int cur = active_log_streams_.load(std::memory_order_relaxed);
	while (cur < 8 &&
	       !active_log_streams_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel,
	                                                  std::memory_order_relaxed)) {}
	if (cur >= 8) {
		send_error_json(client_fd, 429, false, "rate_limit_error", "too_many_log_streams",
		                "rate_limit_error", "too many concurrent log streams (max 8)",
		                cors);
		return;
	}
	struct StreamGuard {
		std::atomic<int> &ctr;
		~StreamGuard()
		{
			ctr.fetch_sub(1, std::memory_order_acq_rel);
		}
	} stream_guard{active_log_streams_};

	if (!http::send_sse_headers(client_fd, cors, "text/event-stream; charset=utf-8"))
		return;
	record_router_req_status(client_fd, 200, target_model_id, /*stream=*/true);

	uint64_t last_seq = filter.after_seq;
	auto last_send = std::chrono::steady_clock::now();

	auto send_batch = [&](const std::vector<log::LogRecord> &recs) -> bool {
		for (const log::LogRecord &rec : recs) {
			std::string frame;
			frame.reserve(256u);
			frame += "id: ";
			frame += std::to_string(rec.seq);
			frame += "\nevent: log\ndata: ";
			frame += log::format_record_json(rec);
			frame += "\n\n";
			if (!http::send_chunked_frame(client_fd, frame))
				return false;
			if (rec.seq > last_seq)
				last_seq = rec.seq;
			last_send = std::chrono::steady_clock::now();
		}
		return true;
	};

	auto client_gone = [&]() -> bool {
		if (stop_requested_.load(std::memory_order_acquire))
			return true;
		pollfd pfd{client_fd, POLLIN | POLLHUP | POLLERR, 0};
		const int pr = ::poll(&pfd, 1, 0);
		if (pr > 0 && client_disconnected(client_fd, pfd.revents))
			return true;
		return false;
	};

	if (child_mode) {
		ChildLogCursor cursor;
		uint64_t snap_next = last_seq;
		const std::vector<log::LogRecord> backlog = read_child_log_records(
			runtime_dir_, target_model_id, filter, &snap_next, &cursor, has_cursor);
		if (!send_batch(backlog))
			return;
		if (snap_next > last_seq)
			last_seq = snap_next;

		const size_t backlog_limit = filter.limit > 0u ? filter.limit : 200u;
		bool drain_immediately = has_cursor && (backlog.size() >= backlog_limit);

		while (!stop_requested_.load(std::memory_order_acquire)) {
			if (client_gone())
				return;
			if (!drain_immediately) {
				for (int slice = 0; slice < 4; ++slice) {
					if (stop_requested_.load(std::memory_order_acquire) ||
					    client_gone())
						return;
					std::this_thread::sleep_for(std::chrono::milliseconds(50));
				}
			}
			if (stop_requested_.load(std::memory_order_acquire) || client_gone())
				return;

			bool reset = false;
			log::LogFilter poll_filter = filter;
			poll_filter.after_seq = last_seq;
			poll_filter.limit = 2000u;
			const std::vector<log::LogRecord> batch = poll_child_log_records(
				runtime_dir_, target_model_id, poll_filter, cursor, &reset);
			if (reset)
				last_seq = 0u;
			drain_immediately = (batch.size() >= poll_filter.limit);
			if (!batch.empty()) {
				if (!send_batch(batch))
					return;
			} else if (std::chrono::steady_clock::now() - last_send >=
			           std::chrono::seconds(15)) {
				if (!http::send_chunked_frame(client_fd, ": keepalive\n\n"))
					return;
				last_send = std::chrono::steady_clock::now();
			}
		}
	} else {
		if (!has_cursor) {
			log::LogFilter snap_filter = filter;
			snap_filter.limit = SIZE_MAX;
			uint64_t snap_next = last_seq;
			std::vector<log::LogRecord> batch =
				log::snapshot_ring(snap_filter, &snap_next);
			if (filter.limit > 0u && batch.size() > filter.limit) {
				batch.erase(batch.begin(),
				            batch.end() -
				                    static_cast<std::ptrdiff_t>(filter.limit));
			}
			if (!send_batch(batch))
				return;
			if (snap_next > last_seq)
				last_seq = snap_next;
		} else {
			const size_t backlog_batch = filter.limit > 0u ? filter.limit : 200u;
			while (!stop_requested_.load(std::memory_order_acquire)) {
				uint64_t snap_next = last_seq;
				filter.after_seq = last_seq;
				filter.limit = backlog_batch;
				const std::vector<log::LogRecord> batch =
					log::snapshot_ring(filter, &snap_next);
				if (!send_batch(batch))
					return;
				if (snap_next > last_seq)
					last_seq = snap_next;
				if (batch.size() < backlog_batch)
					break;
			}
		}

		while (!stop_requested_.load(std::memory_order_acquire)) {
			if (client_gone())
				return;
			(void)log::wait_for_ring(last_seq, 250);
			if (stop_requested_.load(std::memory_order_acquire) || client_gone())
				return;

			uint64_t snap_next = last_seq;
			filter.after_seq = last_seq;
			filter.limit = 2000u;
			const std::vector<log::LogRecord> batch =
				log::snapshot_ring(filter, &snap_next);
			if (!batch.empty()) {
				if (!send_batch(batch))
					return;
			} else if (std::chrono::steady_clock::now() - last_send >=
			           std::chrono::seconds(15)) {
				if (!http::send_chunked_frame(client_fd, ": keepalive\n\n"))
					return;
				last_send = std::chrono::steady_clock::now();
			}
			if (snap_next > last_seq)
				last_seq = snap_next;
		}
	}

	(void)http::send_chunked_eof(client_fd);
}

void CinderRouterServer::handle_logs_config(
	int client_fd, const http::HttpReplyContext &cors, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers)
{
	if (!require_logs_loopback(client_fd, headers, cors, "POST /v1/logs/config"))
		return;

	JsonValue j;
	std::string jerr;
	if (json_parse(body, j, &jerr) != 0 || !j.is_object()) {
		send_error_json(client_fd, 400, false, "invalid_request_error", "invalid_json",
		                "invalid_request_error",
		                jerr.empty() ? "request body must be a JSON object" : jerr, cors);
		return;
	}

	std::optional<log::LogLevel> level_opt;
	std::optional<bool> log_prompts_opt;
	std::optional<bool> full_logging_opt;

	for (const auto &[k, v] : j.as_object()) {
		if (k == "level") {
			if (!v.is_string()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_param", "invalid_request_error",
				                "'level' must be a string", cors);
				return;
			}
			log::LogLevel lvl = log::LogLevel::Info;
			if (!log::parse_log_level(v.as_string(), lvl)) {
				send_error_json(
					client_fd, 400, false, "invalid_request_error",
					"invalid_level", "invalid_request_error",
					"invalid 'level' (expected error, warn, info, or debug)",
					cors);
				return;
			}
			level_opt = lvl;
		} else if (k == "log_prompts") {
			if (!v.is_bool()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_param", "invalid_request_error",
				                "'log_prompts' must be a boolean", cors);
				return;
			}
			log_prompts_opt = v.as_bool();
		} else if (k == "full_logging") {
			if (!v.is_bool()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_param", "invalid_request_error",
				                "'full_logging' must be a boolean", cors);
				return;
			}
			full_logging_opt = v.as_bool();
		} else {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "unknown_field", "invalid_request_error",
			                "unknown field '" + k + "' in /v1/logs/config", cors);
			return;
		}
	}

	std::string warning;
	const log::LogRuntimeState st =
		log::update_runtime_config(level_opt, log_prompts_opt, full_logging_opt, &warning);

	{
		std::lock_guard<std::mutex> clk(cfg_mu_);
		cfg_.log.level = st.configured_level;
		cfg_.log.log_prompts = st.log_prompts;
		cfg_.log.full_logging = st.full_logging;
	}

	if (pool_) {
		pool_->set_runtime_log_overrides(st.configured_level, st.log_prompts,
		                                 st.full_logging);
		JsonValue fwd = JsonValue::make_object();
		fwd["level"] = log::log_level_name(st.configured_level);
		fwd["log_prompts"] = st.log_prompts;
		fwd["full_logging"] = st.full_logging;
		const std::string fwd_body = json_stringify(fwd);

		const PoolStatusSnapshot snap = pool_->snapshot();
		for (const SlotStatus &sl : snap.slots) {
			if (sl.state != SlotState::Ready)
				continue;
			AcquireResult acq = pool_->acquire_observer(sl.id);
			if (!acq.ok())
				continue;
			const uint16_t child_port = acq.lease.port();
			int up_fd = connect_loopback_with_timeout(child_port, 1000);
			if (up_fd < 0)
				continue;
			std::ostringstream up_req;
			up_req << "POST /v1/logs/config HTTP/1.1\r\n"
			       << "Host: 127.0.0.1:" << child_port << "\r\n"
			       << "Authorization: Bearer " << acq.lease.child_token() << "\r\n"
			       << "Content-Type: application/json\r\n"
			       << "Content-Length: " << fwd_body.size() << "\r\n";
			if (!cors.request_id.empty() && !http::has_bare_cr_or_lf(cors.request_id))
				up_req << "X-Request-Id: " << cors.request_id << "\r\n";
			up_req << "Connection: close\r\n\r\n" << fwd_body;
			const std::string req_str = up_req.str();
			if (http::send_all_fd(up_fd, req_str.data(), req_str.size(), 1500)) {
				http::HttpResponseHead ignore_head;
				std::string ignore_left;
				(void)http::read_http_response_head(up_fd, ignore_left, ignore_head,
				                                    1500, nullptr);
			}
			::close(up_fd);
		}
	}

	JsonValue resp = JsonValue::make_object();
	resp["status"] = "ok";
	resp["config"] = make_router_logging_config_json(st);
	resp["warning"] = warning;
	send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
}

int cmd_serve_router(const InstallPaths &paths, const std::vector<std::string> &args)
{
	RouterCliOverrides ov;
	std::string err;
	if (parse_router_cli_args(args, ov, err) != 0) {
		std::fprintf(stderr, "cinder serve --router: %s\n", err.c_str());
		return 2;
	}
	if (ov.show_help) {
		print_router_usage();
		return 0;
	}

	std::string config_path = ov.config_path;
	if (config_path.empty() && !ov.no_default_config)
		config_path = default_router_config_path();

	const std::string models_dir = ov.models_dir.has_value() ? *ov.models_dir : default_models_dir();

	RouterConfig cfg;
	if (int rc = load_router_config(config_path, models_dir, ov.allow_auto_pull, cfg, &err); rc != 0) {
		std::fprintf(stderr, "cinder serve --router: %s\n", err.c_str());
		return 1;
	}

	apply_cli_overrides_to_config(cfg, ov);

	{
		const char *xpc = std::getenv("XPC_SERVICE_NAME");
		const bool under_launchd =
			(::getppid() == 1) || (xpc && std::strncmp(xpc, "com.cinder.", 11) == 0);
		std::string lerr;
		if (log::init(log::resolve_log_config(ov.log, cfg.log, under_launchd), &lerr) !=
		    0) {
			std::fprintf(stderr, "cinder serve --router: logger init failed: %s\n",
			             lerr.c_str());
			return 1;
		}
	}

	RouterServerOptions opts;
	opts.config          = cfg;
	opts.logger_initialized = true;
	opts.cli_overrides   = ov;
	opts.allow_auto_pull = ov.allow_auto_pull;
	opts.max_connections = ov.max_connections.value_or(64u);
	opts.socket_path     = ov.socket_path.value_or(default_socket_path());
	if (ov.api_key.has_value()) {
		opts.api_key = *ov.api_key;
	} else if (const char *env = std::getenv("CINDER_API_KEY"); env && env[0] != '\0') {
		opts.api_key = env;
	}
	if (ov.cors_origin.has_value()) {
		opts.cors_origin = *ov.cors_origin;
	} else if (const char *env = std::getenv("CINDER_CORS_ORIGIN"); env && env[0] != '\0') {
		opts.cors_origin = env;
	}
	const bool listen_unix = cfg.host.rfind("unix:", 0) == 0;
	if (!listen_unix && !cfg.host.empty() && !cinder::is_loopback_host_address(cfg.host) &&
	    opts.api_key.empty()) {
		std::fprintf(stderr,
			     "[cinder-router] WARNING: listening on non-loopback address '%s' without "
			     "--api-key / $CINDER_API_KEY; router endpoints are unauthenticated\n",
			     cfg.host.c_str());
	}
	if (::pipe(g_router_sig_pipe) != 0) {
		std::fprintf(stderr, "cinder serve --router: pipe() failed: %s\n", std::strerror(errno));
		return 1;
	}
	set_nonblock(g_router_sig_pipe[0]);
	set_nonblock(g_router_sig_pipe[1]);
	set_cloexec(g_router_sig_pipe[0]);
	set_cloexec(g_router_sig_pipe[1]);

	std::signal(SIGPIPE, SIG_IGN);
	std::signal(SIGINT, on_router_signal);
	std::signal(SIGTERM, on_router_signal);
	std::signal(SIGHUP, on_router_signal);

	CinderRouterServer server(paths, opts);
	if (int rc = server.start(&err); rc != 0) {
		std::fprintf(stderr, "cinder serve --router: %s\n", err.c_str());
		::close(g_router_sig_pipe[0]);
		::close(g_router_sig_pipe[1]);
		g_router_sig_pipe[0] = g_router_sig_pipe[1] = -1;
		return 1;
	}

	const PoolStatusSnapshot snap = server.pool_snapshot();
	const std::string listen_addr =
		server.bound_unix_path().empty()
			? "http://" + cfg.host + ":" + std::to_string(server.bound_port())
			: "unix:" + server.bound_unix_path();
	std::fprintf(stderr,
	             "[cinder-router] listening on %s (policy=%s, max_loaded=%u, models=%zu, "
	             "metal_budget=%.1f GiB, hip=%s)\n",
	             listen_addr.c_str(), auto_policy_name(cfg.auto_policy),
	             static_cast<unsigned>(cfg.max_loaded), cfg.models.size(),
	             static_cast<double>(snap.metal_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
	             snap.hardware.hip_available ? "online" : "offline");
	if (!cfg.config_path.empty())
		std::fprintf(stderr, "[cinder-router] config: %s (send SIGHUP to reload)\n", cfg.config_path.c_str());

	bool running = true;
	while (running) {
		pollfd pfd{g_router_sig_pipe[0], POLLIN, 0};
		int pr = ::poll(&pfd, 1, 1000);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pr == 0)
			continue;
		unsigned char sig_b = 0;
		while (::read(g_router_sig_pipe[0], &sig_b, 1u) == 1) {
			if (sig_b == 'H') {
				std::string rerr;
				if (server.reload_config(&rerr) == 0) {
					std::fprintf(stderr, "[cinder-router] reloaded config successfully\n");
				} else {
					std::fprintf(stderr, "[cinder-router] config reload rejected (keeping previous config): %s\n",
						     rerr.c_str());
				}
			} else {
				running = false;
			}
		}
	}

	std::fprintf(stderr, "[cinder-router] shutting down...\n");
	server.stop();
	::close(g_router_sig_pipe[0]);
	::close(g_router_sig_pipe[1]);
	g_router_sig_pipe[0] = g_router_sig_pipe[1] = -1;
	return 0;
}

} /* namespace cinder::cli */
