/*
 * Cinder Stage 2b.3a: engine/server.cpp
 *
 * Zero-dependency POSIX HTTP/1.1 + SSE inference server: OpenAI chat / completions / embeddings, plus the
 * Anthropic Messages (/v1/messages) and OpenAI Responses (/v1/responses) adapters over the same engine queue.
 */
#include "server.h"
#include "audio_decode.h"
#include "audio_encode.h"
#include "grammar_gbnf.h"
#include "http_multipart.h"
#include "json.h"
#include "keep_awake.h"
#include "prefix_cache.h"
#include "prefix_disk_store.h"
#include "model_alias.h"
#include "model_fit.h"
#include "model_store.h"
#include "reasoning_parser.h"
#include "sampling.h"
#include "scope_server.h"
#include "server_anthropic.h"
#include "server_ollama.h"
#include "server_responses.h"
#include "thinking_budget.h"
#include "tool_call.h"
#include "vision_preprocess.h"
#include "kokoro_backend.h"
#include "kokoro_tts_model.h"
#include "orpheus_tts_model.h"
#include "parakeet_backend.h"
#include "parakeet_model.h"
#include "qwen3_tts_model.h"
#include "snac_decoder_backend.h"
#include "stt_engine.h"
#include "tts_backend.h"
#include "tts_engine.h"
#include "whisper_backend.h"
#include "whisper_model.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {

size_t compute_max_http_body_bytes(const EngineOptions &e, bool has_vision, bool has_audio)
{
	constexpr size_t kFloorBytes = 64u * 1024u * 1024u; /* floor for base64 images / PDFs */
	size_t cap = kFloorBytes;
	if (has_vision) {
		const size_t b64 = (e.max_video_bytes / 3u + 1u) * 4u + 4u * 1024u * 1024u;
		cap = std::max<size_t>(cap, b64);
	}
	if (has_audio) {
		const size_t audio_cap = e.max_audio_bytes + 8u * 1024u * 1024u;
		cap = std::max<size_t>(cap, audio_cap);
	}
	return cap;
}

namespace {

constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
constexpr uint64_t kMaxRequestDecodedPixels =
	64ull * 1024ull * 1024ull;          /* summed over a request's images/video frames */
constexpr size_t kMaxRequestImages   = 32u; /* decoded images + PDF pages per request, all adapters */
constexpr size_t kMaxRequestVideos = 4u;    /* native video clips per request */

OllamaModelDetails ollama_details(const std::string &model_path, const std::string &arch_name)
{
	OllamaModelDetails d;
	const bool gguf = model_path.size() >= 5u &&
	                  model_path.compare(model_path.size() - 5u, 5u, ".gguf") == 0;
	d.format = gguf ? "gguf" : "safetensors";
	d.family = arch_name;
	return d;
}

std::string format_supported_voices_suffix(const std::vector<std::string> &voices)
{
	if (voices.empty())
		return {};
	std::string out = "; supported voices: ";
	for (size_t i = 0u; i < voices.size(); ++i) {
		if (i > 0u)
			out += ", ";
		out += voices[i];
	}
	return out;
}

int resolve_single_device_tts_mode(const ModelStore &store, const ModelConfig &cfg,
                                   const EngineOptions &eopts, const char *label, ExecMode &chosen,
                                   std::string &fit_reason, std::string *err)
{
	chosen = eopts.mode;
	fit_reason.clear();
	if (!eopts.auto_mode)
		return 0;
	ModelFootprint fp{};
	const int frc =
		inspect_model_footprint_store(store, cfg, eopts.kv_type_k, eopts.kv_type_v, fp);
	if (frc != 0) {
		if (err)
			*err = std::string("failed to inspect ") + label + " model footprint";
		return frc;
	}
	FitRequest freq{};
	freq.policy = eopts.auto_policy;
	freq.hip_vram_budget_gb = eopts.hip_vram_budget_gb;
	freq.metal_vram_budget_gb = eopts.metal_vram_budget_gb;
	bool hip_avail = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	if (fit_request_needs_hip(freq))
		hip_avail = probe_hip_device_vram(eopts.hip_lib_path, hip_total, hip_free);
	const HardwareProfile hw = detect_host_hardware_profile(hip_avail, hip_total, hip_free, 0u);
	const FitPlan plan = plan_model_fit(fp, hw, freq);
	if (!plan.fits) {
		if (err) {
			*err = plan.reason.empty() ? (std::string(label) +
			                              " model does not fit available device memory")
			                           : plan.reason;
		}
		return -ENOMEM;
	}
	chosen = plan.chosen_mode;
	fit_reason = plan.reason;
	return 0;
}

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

std::string trim_ws(std::string_view s)
{
	size_t a = 0;
	while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n'))
		a++;
	size_t b = s.size();
	while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n'))
		b--;
	return std::string(s.substr(a, b - a));
}

int64_t steady_now_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
		.count();
}

/*
 * Publishes `port` at `path` atomically (temp file, fsync, rename): a reader sees the previous file or the
 * complete new one, never a partial write. On success the published file's identity lands in dev_out / ino_out, so
 * stop() can tell its own file from one a successor swapped in. Returns 0, or a negative errno with the reason in err.
 */
int write_port_file_atomic(const std::string &path, uint16_t port, dev_t &dev_out, ino_t &ino_out, std::string *err)
{
	const std::string tmp  = path + ".tmp";
	const std::string text = std::to_string(port) + "\n";
	(void)::unlink(tmp.c_str()); /* a stale temp file would keep its old mode and owner */
	const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (fd < 0) {
		const int e = errno;
		set_err(err, "cannot create port file " + tmp + ": " + std::strerror(e));
		return -e;
	}
	int    rc  = 0;
	size_t off = 0u;
	while (off < text.size()) {
		const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			rc = -errno;
			break;
		}
		off += static_cast<size_t>(n);
	}
	struct stat st{};
	if (rc == 0 && ::fsync(fd) != 0)
		rc = -errno;
	if (rc == 0 && ::fstat(fd, &st) != 0)
		rc = -errno;
	if (::close(fd) != 0 && rc == 0)
		rc = -errno;
	if (rc == 0 && ::rename(tmp.c_str(), path.c_str()) != 0)
		rc = -errno;
	if (rc != 0) {
		(void)::unlink(tmp.c_str());
		set_err(err, "cannot write port file " + path + ": " + std::strerror(-rc));
		return rc;
	}
	dev_out = st.st_dev;
	ino_out = st.st_ino;
	return rc;
}

bool send_all(int fd, const void *data, size_t len)
{
	const auto *p = static_cast<const uint8_t *>(data);
	size_t off = 0u;
	while (off < len) {
		ssize_t n = ::send(fd, p + off, len - off, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (n == 0)
			return false;
		off += static_cast<size_t>(n);
	}
	return true;
}

bool send_chunk(int fd, std::string_view payload)
{
	if (payload.empty())
		return true;
	char hdr[32];
	int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
	if (hlen <= 0)
		return false;
	return send_all(fd, hdr, static_cast<size_t>(hlen)) &&
	       send_all(fd, payload.data(), payload.size()) &&
	       send_all(fd, "\r\n", 2u);
}

bool send_chunk_eof(int fd)
{
	return send_all(fd, "0\r\n\r\n", 5u);
}

bool peer_disconnected(int fd)
{
	struct pollfd pfd{};
	pfd.fd     = fd;
	pfd.events = POLLIN | POLLERR | POLLHUP;
	int rc = ::poll(&pfd, 1, 0);
	if (rc <= 0)
		return false;
	if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
		return true;
	if (pfd.revents & POLLIN) {
		char peek = 0;
		ssize_t n = ::recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
		if (n == 0)
			return true;
	}
	return false;
}

struct CorsReplyPolicy {
	std::string allow_origin;
	bool        vary            = false;
	bool        allow_scope_hdr = false;
	bool        is_preflight    = false;
};

thread_local CorsReplyPolicy g_cors_reply_policy;

struct ScopedCorsReplyPolicy {
	CorsReplyPolicy prev;
	explicit ScopedCorsReplyPolicy(CorsReplyPolicy next) : prev(std::move(g_cors_reply_policy))
	{
		g_cors_reply_policy = std::move(next);
	}
	~ScopedCorsReplyPolicy() { g_cors_reply_policy = std::move(prev); }
	ScopedCorsReplyPolicy(const ScopedCorsReplyPolicy &)            = delete;
	ScopedCorsReplyPolicy &operator=(const ScopedCorsReplyPolicy &) = delete;
};

bool is_valid_http_origin_literal(std::string_view origin)
{
	if (origin.empty())
		return false;
	for (unsigned char c : origin) {
		if (c <= 0x20u || c >= 0x7Fu)
			return false;
	}
	const size_t sep = origin.find("://");
	if (sep == std::string_view::npos)
		return false;
	const std::string scheme = lower_ascii(origin.substr(0u, sep));
	if (scheme != "http" && scheme != "https")
		return false;
	const std::string_view auth = origin.substr(sep + 3u);
	if (auth.empty() ||
	    auth.find('/') != std::string_view::npos ||
	    auth.find('?') != std::string_view::npos ||
	    auth.find('#') != std::string_view::npos ||
	    auth.find('@') != std::string_view::npos)
		return false;
	return true;
}

int parse_cors_origin_config(const std::string &raw,
			     bool &wildcard_out,
			     std::vector<std::string> &allowed_out,
			     std::string *err)
{
	wildcard_out = false;
	allowed_out.clear();
	std::string trimmed = trim_ws(raw);
	if (trimmed.empty())
		return 0;
	if (trimmed == "*") {
		wildcard_out = true;
		return 0;
	}
	size_t pos = 0u;
	while (pos <= trimmed.size()) {
		size_t comma = trimmed.find(',', pos);
		std::string tok = trim_ws(comma == std::string::npos
						  ? std::string_view(trimmed).substr(pos)
						  : std::string_view(trimmed).substr(pos, comma - pos));
		if (!is_valid_http_origin_literal(tok)) {
			set_err(err, "invalid --cors-origin entry '" + tok +
				     "' (expected '*' or comma-separated http(s)://<host>[:port] origins)");
			return -EINVAL;
		}
		allowed_out.push_back(std::move(tok));
		if (comma == std::string::npos)
			break;
		pos = comma + 1u;
	}
	return 0;
}

void evaluate_cors_policy(const std::unordered_map<std::string, std::string> &headers,
			  bool cors_wildcard,
			  const std::vector<std::string> &cors_allowed,
			  CorsReplyPolicy &policy_out,
			  bool &origin_rejected_out)
{
	policy_out          = CorsReplyPolicy{};
	origin_rejected_out = false;

	auto oit = headers.find("origin");
	if (oit == headers.end()) {
		if (cors_wildcard)
			policy_out.allow_origin = "*";
		return;
	}

	const std::string &req_origin = oit->second;
	if (req_origin.find('\r') != std::string::npos || req_origin.find('\n') != std::string::npos) {
		origin_rejected_out = true;
		return;
	}
	const bool loopback_origin = scope::is_loopback_origin(req_origin);
	if (cors_wildcard) {
		policy_out.allow_origin    = "*";
		policy_out.allow_scope_hdr = loopback_origin;
		return;
	}
	if (!cors_allowed.empty()) {
		for (const auto &allowed : cors_allowed) {
			if (allowed == req_origin) {
				policy_out.allow_origin    = req_origin;
				policy_out.vary            = true;
				policy_out.allow_scope_hdr = loopback_origin;
				return;
			}
		}
		origin_rejected_out = true;
		return;
	}
	/* Default policy: allow loopback browser origins only, never external origins. */
	if (loopback_origin) {
		policy_out.allow_origin    = req_origin;
		policy_out.vary            = true;
		policy_out.allow_scope_hdr = true;
		return;
	}
	origin_rejected_out = true;
}

bool is_valid_api_key(std::string_view key)
{
	if (key.empty())
		return true;
	for (unsigned char c : key) {
		/* Require printable non-whitespace ASCII so header values stay unambiguous. */
		if (c <= 0x20u || c >= 0x7Fu)
			return false;
	}
	return true;
}

bool constant_time_equals(std::string_view input, std::string_view expected)
{
	volatile uint8_t diff = (input.size() == expected.size()) ? 0u : 1u;
	for (size_t i = 0u; i < expected.size(); i++) {
		const uint8_t ca = (i < input.size()) ? static_cast<uint8_t>(input[i]) : 0u;
		const uint8_t cb = static_cast<uint8_t>(expected[i]);
		diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(ca ^ cb));
	}
	return diff == 0u;
}

bool verify_request_api_key(const std::unordered_map<std::string, std::string> &headers,
			    std::string_view expected_key)
{
	if (expected_key.empty())
		return true;

	bool saw_credential = false;
	if (auto ait = headers.find("authorization"); ait != headers.end()) {
		saw_credential = true;
		std::string_view v(ait->second);
		size_t sp = v.find_first_of(" \t");
		if (sp == std::string_view::npos)
			return false;
		if (lower_ascii(v.substr(0u, sp)) != "bearer")
			return false;
		size_t tok_start = v.find_first_not_of(" \t", sp);
		if (tok_start == std::string_view::npos)
			return false;
		std::string_view token = v.substr(tok_start);
		if (!constant_time_equals(token, expected_key))
			return false;
	}
	if (auto xit = headers.find("x-api-key"); xit != headers.end()) {
		saw_credential = true;
		if (!constant_time_equals(xit->second, expected_key))
			return false;
	}
	return saw_credential;
}

const char *http_status_text(int code)
{
	switch (code) {
	case 200: return "OK";
	case 204: return "No Content";
	case 400: return "Bad Request";
	case 401: return "Unauthorized";
	case 403: return "Forbidden";
	case 404: return "Not Found";
	case 405: return "Method Not Allowed";
	case 409: return "Conflict";
	case 413: return "Payload Too Large";
	case 500: return "Internal Server Error";
	case 501: return "Not Implemented";
	case 503: return "Service Unavailable";
	default:  return "Error";
	}
}

void send_http_response(int fd,
			int code,
			const char *content_type,
			const std::string &body)
{
	std::ostringstream ss;
	ss << "HTTP/1.1 " << code << " " << http_status_text(code) << "\r\n"
	   << "Content-Type: " << content_type << "\r\n"
	   << "Content-Length: " << body.size() << "\r\n";
	if (code == 401)
		ss << "WWW-Authenticate: Bearer\r\n";
	if (!g_cors_reply_policy.allow_origin.empty()) {
		ss << "Access-Control-Allow-Origin: " << g_cors_reply_policy.allow_origin << "\r\n";
		if (g_cors_reply_policy.vary)
			ss << "Vary: Origin\r\n";
		if (g_cors_reply_policy.is_preflight) {
			ss << "Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key, Anthropic-Version, "
			      "Anthropic-Beta, Anthropic-Dangerous-Direct-Browser-Access";
			if (g_cors_reply_policy.allow_scope_hdr)
				ss << ", X-Scope-Trace, X-Scope-Trace-Client, X-Scope-Steer, X-Scope-Edit";
			ss << "\r\n";
			ss << "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
		}
	}
	ss << "Connection: close\r\n\r\n";
	std::string hdr = ss.str();
	(void)send_all(fd, hdr.data(), hdr.size());
	if (!body.empty())
		(void)send_all(fd, body.data(), body.size());
}

void send_json_error(int fd, int code, const std::string &msg, const char *err_type = "invalid_request_error")
{
	JsonValue root = JsonValue::make_object();
	JsonValue err  = JsonValue::make_object();
	err["message"] = msg;
	err["type"]    = err_type;
	root["error"]  = std::move(err);
	send_http_response(fd, code, "application/json", json_stringify(root));
}

bool start_sse_response(int fd, const char *content_type = "text/event-stream; charset=utf-8")
{
	std::ostringstream ss;
	ss << "HTTP/1.1 200 OK\r\n"
	   << "Content-Type: " << content_type << "\r\n"
	   << "Cache-Control: no-cache\r\n"
	   << "Transfer-Encoding: chunked\r\n";
	if (!g_cors_reply_policy.allow_origin.empty()) {
		ss << "Access-Control-Allow-Origin: " << g_cors_reply_policy.allow_origin << "\r\n";
		if (g_cors_reply_policy.vary)
			ss << "Vary: Origin\r\n";
	}
	ss << "Connection: close\r\n\r\n";
	std::string hdr = ss.str();
	return send_all(fd, hdr.data(), hdr.size());
}

struct SseStream {
	int fd;
	std::atomic<bool> &cancel_flag;
	bool started = false;
	bool ok      = true;
	const char *content_type =
		"text/event-stream; charset=utf-8"; /* "application/x-ndjson" for the Ollama routes */

	bool ensure_started()
	{
		if (!ok)
			return false;
		if (!started) {
			started = true;
			if (!start_sse_response(fd, content_type)) {
				ok = false;
				cancel_flag.store(true, std::memory_order_relaxed);
				return false;
			}
		}
		return true;
	}

	bool send_json(const JsonValue &chunk)
	{
		if (!ensure_started())
			return false;
		std::string line = "data: " + json_stringify(chunk) + "\n\n";
		if (!send_chunk(fd, line)) {
			ok = false;
			cancel_flag.store(true, std::memory_order_relaxed);
			return false;
		}
		return true;
	}

	void send_error_and_finish(const std::string &msg, const char *type)
	{
		JsonValue err = JsonValue::make_object();
		err["message"] = msg;
		err["type"] = type;
		JsonValue root = JsonValue::make_object();
		root["error"] = std::move(err);
		(void)send_json(root);
		finish_eof();
	}

	/* Sends frames that are already "event: ...\ndata: ...\n\n" (the Anthropic and Responses wire formats). */
	bool send_raw(const std::string &frames)
	{
		if (!ensure_started())
			return false;
		if (!send_chunk(fd, frames)) {
			ok = false;
			cancel_flag.store(true, std::memory_order_relaxed);
			return false;
		}
		return true;
	}

	/* An SSE comment: every EventSource / SDK parser ignores it, a proxy or client read timeout sees traffic. */
	bool send_keepalive_comment()
	{
		return send_raw(": keep-alive\n\n");
	}

	void finish_done()
	{
		if (ok) {
			(void)send_chunk(fd, "data: [DONE]\n\n");
			(void)send_chunk_eof(fd);
		}
	}

	void finish_eof()
	{
		if (started && ok)
			(void)send_chunk_eof(fd);
	}
};

JsonValue build_usage_json(const RunStats &st, bool include_prediction_details = false,
                           uint64_t override_completion_tokens = UINT64_MAX)
{
	const uint64_t comp_toks = (override_completion_tokens != UINT64_MAX)
	                                   ? override_completion_tokens
	                                   : static_cast<uint64_t>(st.generated_tokens);
	JsonValue usage = JsonValue::make_object();
	usage["prompt_tokens"]     = static_cast<int64_t>(st.prompt_tokens);
	usage["completion_tokens"] = static_cast<int64_t>(comp_toks);
	usage["total_tokens"]      = static_cast<int64_t>(st.prompt_tokens + comp_toks);
	if (st.cached_prompt_tokens > 0u) {
		JsonValue ptd = JsonValue::make_object();
		ptd["cached_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);
		usage["prompt_tokens_details"] = std::move(ptd);
	}
	if (include_prediction_details) {
		JsonValue ctd = JsonValue::make_object();
		ctd["accepted_prediction_tokens"] = static_cast<int64_t>(st.accepted_prediction_tokens);
		ctd["rejected_prediction_tokens"] = static_cast<int64_t>(st.rejected_prediction_tokens);
		usage["completion_tokens_details"] = std::move(ctd);
	}
	return usage;
}

bool find_query_param(std::string_view query, std::string_view key, std::string &out_val)
{
	out_val.clear();
	size_t pos = 0u;
	while (pos <= query.size()) {
		const size_t amp = query.find('&', pos);
		const std::string_view part = (amp == std::string_view::npos)
		                                      ? query.substr(pos)
		                                      : query.substr(pos, amp - pos);
		const size_t eq = part.find('=');
		const std::string_view k = (eq == std::string_view::npos) ? part : part.substr(0u, eq);
		if (k == key) {
			out_val = (eq == std::string_view::npos) ? std::string() : std::string(part.substr(eq + 1u));
			return true;
		}
		if (amp == std::string_view::npos)
			break;
		pos = amp + 1u;
	}
	return false;
}

struct Ws6aRequestExtras {
	uint32_t    n = 1u;
	std::string prompt_cache_key;
	int32_t     id_slot = -1;
	std::string grammar;
	bool        has_prediction = false;
	std::string prediction_text;
};

int parse_ws6a_request_extras(const JsonValue &j, uint32_t max_slots, bool allow_prediction,
                              Ws6aRequestExtras &out, std::string &err)
{
	out = Ws6aRequestExtras{};
	if (const JsonValue *nv = j.find("n"); nv && !nv->is_null()) {
		if (!nv->is_int()) {
			err = "'n' must be an integer between 1 and 16";
			return -EINVAL;
		}
		const int64_t nval = nv->as_int(0);
		if (nval < 1 || nval > 16) {
			err = "'n' must be between 1 and 16";
			return -EINVAL;
		}
		out.n = static_cast<uint32_t>(nval);
	}
	if (const JsonValue *pck = j.find("prompt_cache_key"); pck && !pck->is_null()) {
		if (!pck->is_string()) {
			err = "'prompt_cache_key' must be a string";
			return -EINVAL;
		}
		if (pck->as_string().size() > 256u) {
			err = "'prompt_cache_key' exceeds 256 byte limit";
			return -EINVAL;
		}
		out.prompt_cache_key = pck->as_string();
	}
	if (const JsonValue *sv = j.find("id_slot"); sv && !sv->is_null()) {
		if (!sv->is_int()) {
			err = "'id_slot' must be an integer (-1 or 0.." +
			      std::to_string(max_slots > 0u ? max_slots - 1u : 0u) + ")";
			return -EINVAL;
		}
		const int64_t sid = sv->as_int(-1);
		if (sid < -1 || (sid >= 0 && static_cast<uint64_t>(sid) >= max_slots)) {
			err = "'id_slot' out of range (expected -1 or 0.." +
			      std::to_string(max_slots > 0u ? max_slots - 1u : 0u) + ")";
			return -EINVAL;
		}
		out.id_slot = static_cast<int32_t>(sid);
	}
	if (const JsonValue *gv = j.find("grammar"); gv && !gv->is_null()) {
		if (!gv->is_string() || gv->as_string().empty()) {
			err = "'grammar' must be a non-empty GBNF string";
			return -EINVAL;
		}
		out.grammar = gv->as_string();
	}
	if (allow_prediction) {
		if (const JsonValue *pv = j.find("prediction"); pv && !pv->is_null()) {
			if (!pv->is_object()) {
				err = "'prediction' must be an object";
				return -EINVAL;
			}
			const JsonValue *tv = pv->find("type");
			if (!tv || !tv->is_string() || tv->as_string() != "content") {
				err = "'prediction.type' must be \"content\"";
				return -EINVAL;
			}
			const JsonValue *cv = pv->find("content");
			if (!cv) {
				err = "'prediction.content' is required";
				return -EINVAL;
			}
			out.has_prediction = true;
			if (cv->is_string()) {
				out.prediction_text = cv->as_string();
			} else if (cv->is_array()) {
				for (const JsonValue &part : cv->as_array()) {
					if (!part.is_object()) {
						err = "'prediction.content' items must be objects";
						return -EINVAL;
					}
					const JsonValue *pt = part.find("type");
					const JsonValue *tx = part.find("text");
					if (!pt || !pt->is_string() || pt->as_string() != "text" ||
					    !tx || !tx->is_string()) {
						err = "'prediction.content' items must have type \"text\" and string \"text\"";
						return -EINVAL;
					}
					out.prediction_text += tx->as_string();
				}
			} else {
				err = "'prediction.content' must be a string or an array of text parts";
				return -EINVAL;
			}
		}
	}
	return 0;
}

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
				*err = "failed to create --slot-save-path '" + dir + "': " + ec.message();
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
				*err = "chmod 0700 failed on --slot-save-path '" + dir + "': " + std::strerror(e);
			return -e;
		}
		if (::lstat(dir.c_str(), &st) != 0 || S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode) ||
		    st.st_uid != ::geteuid() || (st.st_mode & 0777) != 0700) {
			if (err)
				*err = "--slot-save-path validation failed after chmod 0700: " + dir;
			return -EINVAL;
		}
	}
	return 0;
}

void check_scope_headers_for_multi_choice(
	const std::unordered_map<std::string, std::string> &headers,
	bool peer_is_loopback,
	scope::ScopeHookError &scope_err)
{
	const scope::ScopeRequestHeaders hdrs = scope::parse_scope_headers(headers);
	const bool has_steer = hdrs.has_steer && !hdrs.steer.empty();
	const bool has_edit  = hdrs.has_edit && !hdrs.edit.empty();
	if (has_steer || has_edit) {
		std::string hdr_err;
		if (!peer_is_loopback || !scope::validate_scope_request_headers(headers, &hdr_err)) {
			scope_err.http_status = 403;
			scope_err.detail      = !peer_is_loopback ? "scope steering is loopback-only" : hdr_err;
			return;
		}
		scope_err.http_status = 400;
		scope_err.detail      = "X-Scope-Steer and X-Scope-Edit headers are not supported when n > 1";
		return;
	}
	if (hdrs.trace) {
		scope_err.http_status = 400;
		scope_err.detail      = "X-Scope-Trace is not supported when n > 1";
	}
}

const char *compute_finish_reason(const GenerateRequest &req,
				  const RunStats &st,
				  const Tokenizer &tok)
{
	(void)req;
	const bool hit_eos = (!st.generated_ids.empty() && tok.is_eos(st.generated_ids.back()));
	const bool hit_len = (!st.stopped_by_sequence && !hit_eos);
	return hit_len ? "length" : "stop";
}

struct HttpRequest {
	std::string method;
	std::string path;
	std::string query;
	std::unordered_map<std::string, std::string> headers;
	std::string body;
};

ssize_t recv_some(int fd, char *dst, size_t cap)
{
	for (;;) {
		ssize_t n = ::recv(fd, dst, cap, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		return n;
	}
}

bool has_bare_cr_or_lf(std::string_view s)
{
	return s.find('\r') != std::string_view::npos ||
	       s.find('\n') != std::string_view::npos;
}

bool is_valid_http_header_name(std::string_view name)
{
	if (name.empty())
		return false;
	for (unsigned char c : name) {
		/* RFC 9110 §5.6.2 token characters (rejects whitespace, ':', and CTLs). */
		if (c <= 0x20u || c >= 0x7Fu || c == ':')
			return false;
	}
	return true;
}

int read_chunked_body(int fd, std::string &buf, size_t &cursor, std::string &out_body,
                      size_t max_body_bytes)
{
	char tmp[4096];
	auto ensure_bytes = [&](size_t need) -> int {
		while (buf.size() - cursor < need) {
			if (cursor > 0u && cursor >= 4096u) {
				buf.erase(0u, cursor);
				cursor = 0u;
			}
			ssize_t n = recv_some(fd, tmp, sizeof(tmp));
			if (n <= 0)
				return -1;
			buf.append(tmp, static_cast<size_t>(n));
		}
		return 0;
	};

	auto read_crlf_line = [&](std::string &line, size_t max_len) -> int {
		size_t scan = cursor;
		for (;;) {
			size_t pos = buf.find("\r\n", scan);
			if (pos != std::string::npos) {
				if (pos - cursor > max_len)
					return 400;
				std::string_view sv(buf.data() + cursor, pos - cursor);
				if (has_bare_cr_or_lf(sv))
					return 400;
				line.assign(sv.data(), sv.size());
				cursor = pos + 2u;
				return 0;
			}
			if (buf.size() - cursor > max_len + 2u)
				return 400;
			if (cursor > 0u && cursor >= 4096u) {
				buf.erase(0u, cursor);
				cursor = 0u;
			}
			scan = (buf.size() > cursor) ? (buf.size() - 1u) : cursor;
			ssize_t n = recv_some(fd, tmp, sizeof(tmp));
			if (n <= 0)
				return -1;
			buf.append(tmp, static_cast<size_t>(n));
		}
	};

	out_body.clear();
	for (;;) {
		std::string size_line;
		int lrc = read_crlf_line(size_line, 1024u);
		if (lrc != 0)
			return lrc;
		size_t semi = size_line.find(';');
		std::string hex_s = trim_ws(semi == std::string::npos
						    ? std::string_view(size_line)
						    : std::string_view(size_line).substr(0u, semi));
		if (hex_s.empty())
			return 400;
		uint64_t chunk_len = 0u;
		for (char c : hex_s) {
			uint64_t d = 0u;
			if (c >= '0' && c <= '9')      d = static_cast<uint64_t>(c - '0');
			else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + (c - 'a'));
			else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(10 + (c - 'A'));
			else return 400;
			if (chunk_len > (max_body_bytes - d) / 16u)
				return 413;
			chunk_len = (chunk_len << 4) | d;
		}

		if (chunk_len == 0u) {
			/* Consume optional trailer headers up to empty line. */
			size_t trailer_bytes = 0u;
			for (;;) {
				std::string tline;
				int trc = read_crlf_line(tline, kMaxHttpHeaderBytes);
				if (trc != 0)
					return trc;
				if (tline.empty())
					return 0;
				size_t tcolon = tline.find(':');
				if (tcolon == std::string::npos ||
				    !is_valid_http_header_name(std::string_view(tline).substr(0u, tcolon)))
					return 400;
				trailer_bytes += tline.size() + 2u;
				if (trailer_bytes > kMaxHttpHeaderBytes)
					return 413;
			}
		}

		if (chunk_len > max_body_bytes - out_body.size())
			return 413;

		size_t rem = static_cast<size_t>(chunk_len);
		while (rem > 0u) {
			if (cursor == buf.size()) {
				buf.clear();
				cursor = 0u;
				size_t want = std::min(sizeof(tmp), rem);
				ssize_t n = recv_some(fd, tmp, want);
				if (n <= 0)
					return -1;
				out_body.append(tmp, static_cast<size_t>(n));
				rem -= static_cast<size_t>(n);
			} else {
				size_t take = std::min(rem, buf.size() - cursor);
				out_body.append(buf.data() + cursor, take);
				cursor += take;
				rem -= take;
			}
		}

		int crc = ensure_bytes(2u);
		if (crc != 0)
			return crc;
		if (buf[cursor] != '\r' || buf[cursor + 1u] != '\n')
			return 400;
		cursor += 2u;
	}
}

/*
 * The path of the request target on the first line of the bytes received so far; "" while the line, or the end of its
 * target, has not arrived. A request that is turned away before its headers are complete can still be answered in the
 * error envelope of the endpoint it was addressed to.
 */
std::string peek_request_path(std::string_view received)
{
	const std::string_view line = received.substr(0u, received.find("\r\n"));
	const size_t           sp   = line.find(' ');
	if (sp == std::string_view::npos)
		return {};
	const std::string_view target = line.substr(sp + 1u);
	const size_t           end    = target.find_first_of(" ?");
	return end == std::string_view::npos ? std::string() : std::string(target.substr(0u, end));
}

/* Returns 0 on valid request, >0 HTTP error code on client error, -1 on EOF/IO error. */
int read_http_request(int fd, HttpRequest &out, size_t max_body_bytes)
{
	std::string buf;
	buf.reserve(4096);
	char tmp[4096];
	size_t hdr_end = std::string::npos;

	while (hdr_end == std::string::npos) {
		size_t search_from = (buf.size() >= 3u) ? (buf.size() - 3u) : 0u;
		ssize_t n = recv_some(fd, tmp, sizeof(tmp));
		if (n <= 0)
			return -1;
		buf.append(tmp, static_cast<size_t>(n));
		hdr_end = buf.find("\r\n\r\n", search_from);
		const size_t hdr_bytes = (hdr_end == std::string::npos) ? buf.size() : hdr_end;
		if (hdr_bytes > kMaxHttpHeaderBytes) {
			out.path = peek_request_path(buf);
			return 413;
		}
	}

	std::string_view hdr_block(buf.data(), hdr_end);
	size_t line_end = hdr_block.find("\r\n");
	std::string_view req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
	if (has_bare_cr_or_lf(req_line))
		return 400;

	size_t sp1 = req_line.find(' ');
	if (sp1 == std::string::npos || sp1 == 0u)
		return 400;
	size_t sp2 = req_line.find(' ', sp1 + 1u);
	if (sp2 == std::string::npos || sp2 == sp1 + 1u || sp2 + 1u >= req_line.size())
		return 400;
	if (req_line.find(' ', sp2 + 1u) != std::string_view::npos)
		return 400;

	out.method = std::string(req_line.substr(0, sp1));
	std::string raw_path(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
	size_t qmark = raw_path.find('?');
	out.path = (qmark == std::string::npos) ? raw_path : raw_path.substr(0, qmark);
	out.query = (qmark == std::string::npos) ? std::string() : raw_path.substr(qmark + 1u);

	bool has_content_len = false;
	bool is_chunked = false;
	bool expect_continue = false;
	size_t content_len = 0u;
	if (line_end != std::string::npos) {
		size_t pos = line_end + 2u;
		while (pos < hdr_block.size()) {
			size_t next = hdr_block.find("\r\n", pos);
			std::string_view line = (next == std::string::npos)
						? hdr_block.substr(pos)
						: hdr_block.substr(pos, next - pos);
			if (has_bare_cr_or_lf(line))
				return 400;
			size_t colon = line.find(':');
			if (colon == std::string::npos)
				return 400;
			std::string_view raw_name = line.substr(0u, colon);
			if (!is_valid_http_header_name(raw_name))
				return 400;
			std::string k = lower_ascii(raw_name);
			std::string v = trim_ws(line.substr(colon + 1u));
			if ((k == "host" || k == "origin" || k == "sec-fetch-site" ||
			     k == "authorization" || k == "x-api-key") &&
			    out.headers.find(k) != out.headers.end())
				return 400;
			out.headers[k] = v;
			if (k == "content-length") {
				if (has_content_len || v.empty())
					return 400;
				for (char c : v) {
					if (c < '0' || c > '9')
						return 400;
				}
				char *ep = nullptr;
				errno = 0;
				unsigned long long cl = std::strtoull(v.c_str(), &ep, 10);
				if (errno != 0 || !ep || *ep != '\0')
					return 413;
				if (cl > max_body_bytes)
					return 413;
				content_len = static_cast<size_t>(cl);
				has_content_len = true;
			} else if (k == "transfer-encoding") {
				if (is_chunked)
					return 400;
				std::string te = lower_ascii(v);
				if (te == "chunked")
					is_chunked = true;
				else
					return 400;
			} else if (k == "expect") {
				if (lower_ascii(v) == "100-continue")
					expect_continue = true;
			}
			if (next == std::string::npos)
				break;
			pos = next + 2u;
		}
	}

	if (is_chunked && has_content_len)
		return 400;

	if (expect_continue) {
		static constexpr const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
		if (!send_all(fd, kContinue, sizeof(kContinue) - 1u))
			return -1;
	}

	size_t body_start = hdr_end + 4u;
	if (is_chunked)
		return read_chunked_body(fd, buf, body_start, out.body, max_body_bytes);

	out.body.clear();
	out.body.reserve(content_len);
	if (buf.size() > body_start) {
		size_t avail = std::min(content_len, buf.size() - body_start);
		out.body.append(buf.data() + body_start, avail);
	}
	while (out.body.size() < content_len) {
		size_t want = std::min(sizeof(tmp), content_len - out.body.size());
		ssize_t n = recv_some(fd, tmp, want);
		if (n <= 0)
			return -1;
		out.body.append(tmp, static_cast<size_t>(n));
	}
	return 0;
}

void parse_common_sampling(const JsonValue &j, GenerateRequest &req, uint32_t default_max_tokens)
{
	constexpr int64_t kMaxInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
	req.max_tokens = default_max_tokens;
	if (const JsonValue *mt = j.find("max_completion_tokens"); mt && mt->is_number()) {
		int64_t v = std::clamp<int64_t>(mt->as_int(default_max_tokens), 0, kMaxInt32);
		req.max_tokens = static_cast<uint32_t>(v);
	} else if (const JsonValue *mt2 = j.find("max_tokens"); mt2 && mt2->is_number()) {
		int64_t v = std::clamp<int64_t>(mt2->as_int(default_max_tokens), 0, kMaxInt32);
		req.max_tokens = static_cast<uint32_t>(v);
	}

	if (const JsonValue *t = j.find("temperature"); t && t->is_number()) {
		double tv = t->as_double(0.0);
		if (std::isfinite(tv))
			req.temperature = static_cast<float>(std::clamp(tv, 0.0, 100.0));
	}
	if (const JsonValue *tp = j.find("top_p"); tp && tp->is_number()) {
		double pv = tp->as_double(0.95);
		if (std::isfinite(pv))
			req.top_p = static_cast<float>(std::clamp(pv, 0.01, 1.0));
	}
	if (const JsonValue *tk = j.find("top_k"); tk && tk->is_number()) {
		int64_t kv = std::clamp<int64_t>(tk->as_int(40), 0, kMaxInt32);
		req.top_k = static_cast<int32_t>(kv);
	}
	if (const JsonValue *sd = j.find("seed"); sd && sd->is_number()) {
		req.seed = static_cast<uint64_t>(sd->as_int(42));
		req.has_seed = true;
	}
	if (const JsonValue *st = j.find("stop")) {
		if (st->is_string() && !st->as_string().empty()) {
			req.stop_strings.push_back(st->as_string());
		} else if (st->is_array()) {
			for (const JsonValue &el : st->as_array()) {
				if (el.is_string() && !el.as_string().empty()) {
					req.stop_strings.push_back(el.as_string());
					if (req.stop_strings.size() >= 8u)
						break;
				}
			}
		}
	}
}

std::string extract_message_text(const JsonValue &content_val)
{
	if (content_val.is_string())
		return content_val.as_string();
	if (content_val.is_array()) {
		std::string out;
		for (const JsonValue &part : content_val.as_array()) {
			if (!part.is_object())
				continue;
			const JsonValue *t = part.find("text");
			if (t && t->is_string()) {
				if (!out.empty())
					out.push_back('\n');
				out.append(t->as_string());
			}
		}
		return out;
	}
	return {};
}

/* Decoded images, videos, and audio clips of one request, in prompt marker order. */
struct MediaIngest {
	std::vector<DecodedImage>      images;
	std::vector<VisionDetailLevel> details;
	std::vector<DecodedVideo> videos;
	std::vector<VisionDetailLevel> video_details;
	std::vector<DecodedAudio> audios;
};

const char *const kNoVisionMessage = "image/video input requires a vision-capable model (one "
				     "loaded with an mmproj or embedded vision tensors)";
const char *const kNoAudioVlmMessage =
	"input_audio requires an audio-capable VLM (e.g. Gemma 4 E2B/E4B or Qwen2.5-Omni)";

AudioDecodeOptions make_vlm_audio_options(const AudioVlmConfig &acfg)
{
	AudioDecodeOptions opt;
	opt.target_sample_rate = acfg.sample_rate > 0u ? acfg.sample_rate : 16000u;
	opt.max_raw_bytes = kDefaultMaxVlmAudioBytes;
	opt.max_duration_sec = kDefaultMaxVlmAudioSec;
	return opt;
}

/* HTTP clients never read server files; remote URLs only behind --allow-image-urls. */
MediaLoadOptions make_media_options(const EngineOptions &e)
{
	MediaLoadOptions m;
	m.allow_local_files = false;
	m.allow_remote_urls = e.allow_image_urls;
	m.max_pdf_pages     = e.max_pdf_pages;
	m.pdf_dpi           = e.pdf_dpi;
	return m;
}

VideoLoadOptions make_video_options(const EngineOptions &e)
{
	VideoLoadOptions v;
	v.allow_local_files = false;
	v.allow_remote_urls = e.allow_image_urls;
	v.fps = e.video_fps;
	v.min_frames = 2u;
	v.max_frames = e.max_video_frames;
	v.max_raw_bytes = e.max_video_bytes;
	return v;
}

VisionDetailLevel parse_detail_level(const JsonValue *d)
{
	if (d && d->is_string()) {
		if (d->as_string() == "low")
			return VisionDetailLevel::Low;
		if (d->as_string() == "high")
			return VisionDetailLevel::High;
	}
	return VisionDetailLevel::Auto;
}

/* Rejects a request whose decoded images/pages exceed kMaxRequestDecodedPixels in total. */
int check_request_pixels(uint64_t already, const std::vector<DecodedImage> &more, std::string &err)
{
	uint64_t px = already;
	for (const DecodedImage &im : more) {
		px += static_cast<uint64_t>(im.width) * im.height;
		if (px > kMaxRequestDecodedPixels) {
			err = "images in one request exceed the decoded pixel limit (at most " +
			      std::to_string(kMaxRequestDecodedPixels / (1024ull * 1024ull)) + " megapixels in total)";
			return -EINVAL;
		}
	}
	return 0;
}

uint64_t decoded_pixels(const std::vector<DecodedImage> &imgs,
                        const std::vector<DecodedVideo> &vids = {})
{
	uint64_t px = 0u;
	for (const DecodedImage &im : imgs)
		px += static_cast<uint64_t>(im.width) * im.height;
	for (const DecodedVideo &v : vids)
		for (const DecodedImage &im : v.frames)
			px += static_cast<uint64_t>(im.width) * im.height;
	return px;
}

/* Loads one media URI (data URI, URL or bare base64) and appends its images / PDF pages to the request and message. */
int ingest_media(std::string_view uri, bool allow_raw_base64, VisionDetailLevel detail,
		 const MediaLoadOptions &opt, MediaIngest &ing, ChatMessage &cm, const std::string &at,
		 std::string &err)
{
	std::vector<DecodedImage> decoded;
	std::string               e;
	if (vision_load_media_uri(uri, opt, decoded, &e, allow_raw_base64) != 0) {
		err = at + ": " + (e.empty() ? std::string("cannot load media") : e);
		return -EINVAL;
	}
	if (ing.images.size() + decoded.size() > kMaxRequestImages) {
		err = "too many images/pages in one request (at most " + std::to_string(kMaxRequestImages) + ")";
		return -EINVAL;
	}
	if (check_request_pixels(decoded_pixels(ing.images, ing.videos), decoded, err) != 0)
		return -EINVAL;
	for (DecodedImage &im : decoded) {
		ChatContentPart part;
		part.kind        = ChatContentPart::Kind::Image;
		part.image_index = ing.images.size();
		cm.parts.push_back(std::move(part));
		ing.images.push_back(std::move(im));
		ing.details.push_back(detail);
	}
	return 0;
}

/* Loads one video URI and appends either a native DecodedVideo (Qwen3-VL) or sequential frames (Pixtral/SigLIP). */
int ingest_video(std::string_view uri, VisionDetailLevel detail, const JsonValue *fps_v,
                 const JsonValue *max_frames_v, const VideoLoadOptions &base_opt, bool native_video,
                 MediaIngest &ing, ChatMessage &cm, const std::string &at, std::string &err)
{
	if (cm.role == "system") {
		err = at + ": system messages cannot contain videos";
		return -EINVAL;
	}
	if (cm.role != "user") {
		err = at + ": only user messages can contain videos";
		return -EINVAL;
	}
	VideoLoadOptions vopt = base_opt;
	if (fps_v && !fps_v->is_null()) {
		if (!fps_v->is_number()) {
			err = at + ".fps: must be a number in [0.1, 30.0]";
			return -EINVAL;
		}
		const double fv = fps_v->as_double(0.0);
		if (!std::isfinite(fv) || fv < 0.1 || fv > 30.0) {
			err = at + ".fps: must be in [0.1, 30.0]";
			return -EINVAL;
		}
		vopt.fps = fv;
	}
	const bool explicit_max_frames = (max_frames_v && !max_frames_v->is_null());
	if (explicit_max_frames) {
		if (!max_frames_v->is_int()) {
			err = at + ".max_frames: must be an integer";
			return -EINVAL;
		}
		const int64_t mv = max_frames_v->as_int(0);
		if (mv < 1 || static_cast<uint64_t>(mv) > vopt.max_frames) {
			err = at + ".max_frames: must be in [1, " +
			      std::to_string(vopt.max_frames) + "]";
			return -EINVAL;
		}
		vopt.max_frames = static_cast<uint32_t>(mv);
	}
	if (native_video) {
		if (ing.videos.size() >= kMaxRequestVideos) {
			err = "too many videos in one request (at most " +
			      std::to_string(kMaxRequestVideos) + ")";
			return -EINVAL;
		}
	} else {
		if (ing.images.size() >= kMaxRequestImages) {
			err = "too many images/frames in one request (at most " +
			      std::to_string(kMaxRequestImages) + ")";
			return -EINVAL;
		}
		const uint32_t remaining =
			static_cast<uint32_t>(kMaxRequestImages - ing.images.size());
		if (explicit_max_frames && vopt.max_frames > remaining) {
			err = "too many images/frames in one request (at most " +
			      std::to_string(kMaxRequestImages) + ")";
			return -EINVAL;
		}
		vopt.max_frames = std::min<uint32_t>(vopt.max_frames, remaining);
		vopt.min_frames = std::min<uint32_t>(vopt.min_frames, vopt.max_frames);
	}

	DecodedVideo vid;
	std::string ve;
	if (vision_load_video_uri(uri, vopt, vid, &ve) != 0) {
		err = at + ": " + (ve.empty() ? std::string("cannot load video") : ve);
		return -EINVAL;
	}
	if (!vision_decoded_video_pixels_within_budget(ing.images, ing.videos, vid)) {
		err = "total decoded pixels in request exceed " +
		      std::to_string(kMaxRequestDecodedPixels / (1024ull * 1024ull)) + " MP limit";
		return -EINVAL;
	}
	if (native_video) {
		ChatContentPart part;
		part.kind = ChatContentPart::Kind::Video;
		part.video_index = ing.videos.size();
		cm.parts.push_back(std::move(part));
		ing.videos.push_back(std::move(vid));
		ing.video_details.push_back(detail);
	} else {
		if (ing.images.size() + vid.frames.size() > kMaxRequestImages) {
			err = "too many images/frames in one request (at most " +
			      std::to_string(kMaxRequestImages) + ")";
			return -EINVAL;
		}
		for (DecodedImage &im : vid.frames) {
			ChatContentPart part;
			part.kind = ChatContentPart::Kind::Image;
			part.image_index = ing.images.size();
			cm.parts.push_back(std::move(part));
			ing.images.push_back(std::move(im));
			ing.details.push_back(detail);
		}
	}
	return 0;
}

/*
 * Expands the one-marker-per-image/video prompt `ids` into the visual placeholder runs the vision towers fill,
 * from pure grid geometry (no pixel work, no ViT), and returns the spans.
 */
int expand_media_prompt(const Tokenizer &tok, const VisionConfig &cfg,
                        const std::vector<DecodedImage> &images,
                        const std::vector<VisionDetailLevel> &image_details,
                        const std::vector<DecodedVideo> &videos,
                        const std::vector<VisionDetailLevel> &video_details,
                        std::vector<int32_t> &ids, std::vector<VisionImageSpan> &spans,
                        std::string &err)
{
	std::vector<VisionGridGeometry> geoms(images.size());
	for (size_t i = 0u; i < images.size(); i++) {
		err.clear();
		const VisionDetailLevel d =
			(i < image_details.size()) ? image_details[i] : VisionDetailLevel::Auto;
		if (vision_compute_grid(cfg, images[i].width, images[i].height, d, geoms[i],
		                        &err) != 0) {
			if (err.empty())
				err = "cannot compute the image grid";
			return -EINVAL;
		}
	}
	std::vector<VideoPromptSpec> vspecs(videos.size());
	for (size_t i = 0u; i < videos.size(); i++) {
		err.clear();
		if (videos[i].frames.empty()) {
			err = "empty video";
			return -EINVAL;
		}
		const VisionDetailLevel d =
			(i < video_details.size()) ? video_details[i] : VisionDetailLevel::Auto;
		if (vision_compute_video_grid(cfg, static_cast<uint32_t>(videos[i].frames.size()),
		                              videos[i].frames[0].width, videos[i].frames[0].height,
		                              d, vspecs[i].geom, &err) != 0) {
			if (err.empty())
				err = "cannot compute the video grid";
			return -EINVAL;
		}
		vspecs[i].slice_timestamps_sec = vision_video_slice_timestamps(
			videos[i].timestamps_sec, cfg.temporal_patch_size);
		if (vspecs[i].slice_timestamps_sec.size() != vspecs[i].geom.grid_t)
			vspecs[i].slice_timestamps_sec.assign(vspecs[i].geom.grid_t, 0.0);
	}
	std::vector<int32_t> expanded;
	err.clear();
	if (tok.expand_multimodal_prompt(cfg, geoms, vspecs, ids, expanded, spans, &err) != 0) {
		if (err.empty())
			err = "cannot expand multimodal placeholders";
		return -EINVAL;
	}
	ids = std::move(expanded);
	return 0;
}

int expand_image_prompt(const Tokenizer &tok, const VisionConfig &cfg,
                        const std::vector<DecodedImage> &images,
                        const std::vector<VisionDetailLevel> &details, std::vector<int32_t> &ids,
                        std::vector<VisionImageSpan> &spans, std::string &err)
{
	return expand_media_prompt(tok, cfg, images, details, {}, {}, ids, spans, err);
}

/* Expands req.prompt_ids and hands decoded images and videos to the engine request. */
int attach_media(const Tokenizer &tok, const VisionConfig &cfg, std::vector<DecodedImage> &images,
                 std::vector<VisionDetailLevel> &image_details, std::vector<DecodedVideo> &videos,
                 std::vector<VisionDetailLevel> &video_details, GenerateRequest &req,
                 std::string &err)
{
	DecodedVideo empty_vid;
	if (!vision_decoded_video_pixels_within_budget(images, videos, empty_vid)) {
		err = "total decoded pixels in request exceed " +
		      std::to_string(kMaxRequestDecodedPixels / (1024ull * 1024ull)) + " MP limit";
		return -EINVAL;
	}
	if (expand_media_prompt(tok, cfg, images, image_details, videos, video_details,
	                        req.prompt_ids, req.image_spans, err) != 0)
		return -EINVAL;
	/* The system prefix checkpoint is only valid ahead of the first visual span. */
	if (!req.image_spans.empty() && req.prefix_checkpoint_pos > req.image_spans.front().token_offset)
		req.prefix_checkpoint_pos = 0u;
	req.images        = std::move(images);
	req.image_details = std::move(image_details);
	req.videos = std::move(videos);
	req.video_details = std::move(video_details);
	return 0;
}

/* Expands audio placeholders in req.prompt_ids (shifting any vision spans) and attaches audio clips. */
int attach_vlm_audio(const Tokenizer &tok, const AudioVlmConfig &acfg,
                     std::vector<DecodedAudio> &audios, GenerateRequest &req, std::string &err)
{
	std::vector<uint32_t> counts(audios.size(), 0u);
	for (size_t i = 0u; i < audios.size(); ++i) {
		counts[i] = acfg.compute_soft_token_count_for_samples(audios[i].pcm.size());
		if (counts[i] == 0u) {
			err = "decoded audio clip is too short to produce audio tokens";
			return -EINVAL;
		}
	}
	std::vector<int32_t> expanded;
	err.clear();
	if (tok.expand_audio_prompt(acfg, counts, req.prompt_ids, expanded, req.audio_spans,
	                            req.image_spans.empty() ? nullptr : &req.image_spans,
	                            &err) != 0) {
		if (err.empty())
			err = "cannot expand audio placeholders";
		return -EINVAL;
	}
	req.prompt_ids = std::move(expanded);
	if (!req.audio_spans.empty() &&
	    req.prefix_checkpoint_pos > req.audio_spans.front().prompt_offset) {
		req.prefix_checkpoint_pos = 0u;
	}
	req.audios = std::move(audios);
	return 0;
}

/* The family's single-image placeholder token (what a raw prompt holds one of per image), or -1. */
int32_t image_placeholder_id(const Tokenizer &tok, const VisionConfig &cfg)
{
	if (cfg.image_token_id >= 0)
		return cfg.image_token_id;
	std::initializer_list<const char *> names;
	switch (cfg.arch) {
	case VisionArch::Qwen3Vl: names = {"<|image_pad|>", "<|vision_pad|>"}; break;
	case VisionArch::Pixtral: names = {"[IMG]"}; break;
	case VisionArch::SigLip:  names = {"<image_soft_token>", "<start_of_image>"}; break;
	case VisionArch::Gemma4:
		names = {"<|image|>", "<image_soft_token>", "<start_of_image>"};
		break;
	case VisionArch::Llama4:
		names = {"<|image|>"};
		break;
	default:                  names = {}; break;
	}
	for (const char *n : names)
		if (const int32_t id = tok.find_special_token_id(n); id >= 0)
			return id;
	return tok.find_special_token_id("<image>");
}

/* Parse OpenAI chat messages, including assistant tool_calls history and tool results. */
int parse_chat_messages(const JsonValue &msgs, std::vector<ChatMessage> &out, std::string &err,
                        const MediaLoadOptions *media, MediaIngest &ing,
                        const VideoLoadOptions *video_opt = nullptr, bool native_video = false,
                        const AudioDecodeOptions *audio_opt = nullptr)
{
	out.clear();
	out.reserve(msgs.as_array().size());
	for (const JsonValue &mv : msgs.as_array()) {
		if (!mv.is_object()) {
			err = "each message must be an object";
			return -EINVAL;
		}
		ChatMessage cm;
		if (const JsonValue *rv = mv.find("role"); rv && rv->is_string())
			cm.role = rv->as_string();
		if (cm.role == "developer")
			cm.role = "system";
		else if (cm.role == "function")
			cm.role = "tool";
		if (const JsonValue *cv = mv.find("content")) {
			cm.content = extract_message_text(*cv);
			if (cv->is_array()) {
				const std::string where = "messages[" + std::to_string(out.size()) + "].content";
				for (size_t pi = 0u; pi < cv->as_array().size(); pi++) {
					const JsonValue &part = cv->as_array()[pi];
					if (!part.is_object())
						continue;
					const std::string at = where + "[" + std::to_string(pi) + "]";
					const JsonValue  *ty = part.find("type");
					const std::string kind = ty && ty->is_string() ? ty->as_string() : std::string();
					if (kind == "image_url") {
						if (!media) {
							err = at + ": " + kNoVisionMessage;
							return -EINVAL;
						}
						const JsonValue *iu  = part.find("image_url");
						const JsonValue *url = iu;
						const JsonValue *det = nullptr;
						if (iu && iu->is_object()) {
							url = iu->find("url");
							det = iu->find("detail");
						}
						if (!url || !url->is_string()) {
							err = at + ".image_url.url: must be a string";
							return -EINVAL;
						}
						if (ingest_media(url->as_string(), false, parse_detail_level(det), *media, ing, cm,
								 at + ".image_url", err) != 0)
							return -EINVAL;
					} else if (kind == "video_url") {
						if (!video_opt) {
							err = at + ": " + kNoVisionMessage;
							return -EINVAL;
						}
						const JsonValue *vu = part.find("video_url");
						const JsonValue *url = vu;
						const JsonValue *det = part.find("detail");
						const JsonValue *fps = part.find("fps");
						const JsonValue *mf = part.find("max_frames");
						if (vu && vu->is_object()) {
							url = vu->find("url");
							if (!det)
								det = vu->find("detail");
							if (!fps)
								fps = vu->find("fps");
							if (!mf)
								mf = vu->find("max_frames");
						}
						if (!url || !url->is_string()) {
							err = at +
							      ".video_url.url: must be a string";
							return -EINVAL;
						}
						if (ingest_video(url->as_string(),
						                 parse_detail_level(det), fps, mf,
						                 *video_opt, native_video, ing, cm,
						                 at + ".video_url", err) != 0)
							return -EINVAL;
					} else if (kind == "input_audio") {
						if (!audio_opt) {
							err = at + ": " + kNoAudioVlmMessage;
							return -EINVAL;
						}
						if (cm.role != "user") {
							err = at + ": only user messages can "
							           "contain audio";
							return -EINVAL;
						}
						if (ing.audios.size() >=
						    kDefaultMaxVlmAudiosPerReq) {
							err = "too many audio clips in one request "
							      "(at most " +
							      std::to_string(
								      kDefaultMaxVlmAudiosPerReq) +
							      ")";
							return -EINVAL;
						}
						DecodedAudio decoded;
						if (decode_openai_input_audio_part(
							    part, at, *audio_opt, decoded, err) !=
						    0)
							return -EINVAL;
						ChatContentPart ap;
						ap.kind = ChatContentPart::Kind::Audio;
						ap.audio_index = ing.audios.size();
						cm.parts.push_back(std::move(ap));
						ing.audios.push_back(std::move(decoded));
					} else if (kind == "file") {
						if (!media) {
							err = at + ": " + kNoVisionMessage;
							return -EINVAL;
						}
						const JsonValue *fo   = part.find("file");
						const JsonValue *data = fo && fo->is_object() ? fo->find("file_data") : nullptr;
						if (!data || !data->is_string()) {
							err = at + ".file.file_data: must be a data URI or base64 string (file_id is not supported)";
							return -EINVAL;
						}
						if (ingest_media(data->as_string(), true, VisionDetailLevel::Auto, *media, ing, cm,
								 at + ".file.file_data", err) != 0)
							return -EINVAL;
					} else if (const JsonValue *t = part.find("text");
					           t && t->is_string()) {
						ChatContentPart tp;
						tp.text = t->as_string();
						cm.parts.push_back(std::move(tp));
					}
				}
				const bool has_media = std::any_of(
					cm.parts.begin(), cm.parts.end(),
					[](const ChatContentPart &p) {
						return p.kind == ChatContentPart::Kind::Image ||
					               p.kind == ChatContentPart::Kind::Video ||
					               p.kind == ChatContentPart::Kind::Audio;
					});
				if (!has_media)
					cm.parts.clear();
			}
		}
		if (cm.role == "assistant") {
			if (const JsonValue *rc = mv.find("reasoning_content"); rc && rc->is_string())
				cm.reasoning_content = rc->as_string();
			if (const JsonValue *tc = mv.find("tool_calls")) {
				if (parse_message_tool_calls(*tc, cm.tool_calls, &err) != 0)
					return -EINVAL;
			}
		} else if (cm.role == "tool") {
			if (const JsonValue *id = mv.find("tool_call_id"); id && id->is_string())
				cm.tool_call_id = id->as_string();
		}
		if (cm.role == "assistant" || cm.role == "tool") {
			if (const JsonValue *nm = mv.find("name"); nm && nm->is_string())
				cm.name = nm->as_string();
		}
		out.push_back(std::move(cm));
	}
	return 0;
}

struct ResponseFormat {
	enum class Kind : uint8_t {
		Text,
		JsonObject,
		JsonSchema,
	};
	Kind             kind   = Kind::Text;
	const JsonValue *schema = nullptr; /* JsonSchema */
};

int parse_response_format(const JsonValue *rf, ResponseFormat &out, std::string &err)
{
	out = ResponseFormat{};
	if (!rf || rf->is_null())
		return 0;
	const JsonValue *type = rf->is_object() ? rf->find("type") : nullptr;
	if (!type || !type->is_string()) {
		err = "'response_format' must be an object with a string 'type'";
		return -EINVAL;
	}
	const std::string &t = type->as_string();
	if (t == "text")
		return 0;
	if (t == "json_object") {
		out.kind = ResponseFormat::Kind::JsonObject;
		return 0;
	}
	if (t == "json_schema") {
		const JsonValue *js = rf->find("json_schema");
		if (!js || !js->is_object()) {
			err = "response_format.json_schema must be an object";
			return -EINVAL;
		}
		const JsonValue *schema = js->find("schema");
		if (!schema || !(schema->is_object() || schema->is_bool())) {
			err = "response_format.json_schema.schema must be a JSON schema object";
			return -EINVAL;
		}
		out.kind   = ResponseFormat::Kind::JsonSchema;
		out.schema = schema;
		return 0;
	}
	err = "unsupported response_format type '" + t + "' (expected text, json_object or json_schema)";
	return -EINVAL;
}

/* OpenAI tool_calls entry; index >= 0 adds the streaming delta index. */
JsonValue tool_call_json(const ParsedToolCall &c, const std::string &id, int64_t index)
{
	JsonValue fn = JsonValue::make_object();
	fn["name"]      = c.name;
	fn["arguments"] = c.arguments;
	JsonValue tc = JsonValue::make_object();
	if (index >= 0)
		tc["index"] = index;
	tc["id"]       = id;
	tc["type"]     = "function";
	tc["function"] = std::move(fn);
	return tc;
}

/*
 * Grammar for a chat request: forced tool calls (tool_choice "required" / named
 * function), tool calls or a JSON answer ("auto" + response_format), or a plain
 * response_format. out stays empty when the request is unconstrained. root
 * carries the optional reasoning block that may precede the answer.
 */
int build_request_grammar(bool tools_active, ToolCallFormat fmt, ToolFormatVariant variant,
			  const std::vector<ToolFunction> &tools,
			  const ToolChoice &choice, bool parallel, const ResponseFormat &rf,
			  const GrammarRootOptions &root, std::shared_ptr<const Grammar> &out, std::string &err)
{
	out.reset();
	const bool forced = tools_active && (choice.mode == ToolChoiceMode::Required ||
					     choice.mode == ToolChoiceMode::Function);
	const bool wants_json = rf.kind != ResponseFormat::Kind::Text;
	if (!forced && !wants_json)
		return 0;
	auto g = std::make_shared<Grammar>();
	int rc = 0;
	if (tools_active) {
		ToolGrammarSpec spec;
		spec.fmt                = fmt;
		spec.variant            = variant;
		spec.tools              = &tools;
		spec.choice             = choice;
		spec.parallel           = parallel;
		spec.allow_json_content = !forced;
		spec.content_schema     = rf.kind == ResponseFormat::Kind::JsonSchema ? rf.schema : nullptr;
		spec.root               = root;
		rc = build_tool_call_grammar(spec, *g, &err);
	} else if (rf.kind == ResponseFormat::Kind::JsonObject) {
		rc = build_json_object_grammar(*g, &err, root);
	} else {
		rc = build_json_schema_grammar(*rf.schema, *g, &err, root);
	}
	if (rc != 0) {
		if (err.empty())
			err = "invalid response_format or tool parameter schema";
		return rc;
	}
	out = std::move(g);
	return 0;
}

/* A JSON number that is an integer (7 or 7.0); false for fractions, NaN and out-of-range values. */
bool json_integer(const JsonValue &v, int64_t &out)
{
	if (v.is_int()) {
		out = v.as_int();
		return true;
	}
	if (!v.is_number())
		return false;
	const double d = v.as_double();
	if (!std::isfinite(d) || d != std::floor(d) || std::fabs(d) >= 9.0e18)
		return false;
	out = static_cast<int64_t>(d);
	return true;
}

/*
 * OpenAI sampling controls shared by /v1/chat/completions and /v1/completions: frequency_penalty,
 * presence_penalty, logit_bias and logprobs (plus top_logprobs on chat; the legacy endpoint takes an
 * integer `logprobs`). JSON nulls count as absent. Anything beyond the engine's hard caps is a 400.
 */
int parse_sampling_controls(const JsonValue &j, uint32_t vocab_size, bool legacy_logprobs,
			    GenerateRequest &req, std::string &err)
{
	SamplingPenalties pen;
	auto penalty = [&](const char *key, float &dst) -> int {
		const JsonValue *v = j.find(key);
		if (!v || v->is_null())
			return 0;
		if (!v->is_number()) {
			err = std::string("'") + key + "' must be a number between -2 and 2";
			return -EINVAL;
		}
		dst = static_cast<float>(std::clamp(v->as_double(), -1.0e30, 1.0e30));
		return 0;
	};
	if (penalty("frequency_penalty", pen.frequency_penalty) != 0 ||
	    penalty("presence_penalty", pen.presence_penalty) != 0)
		return -EINVAL;

	if (const JsonValue *lb = j.find("logit_bias"); lb && !lb->is_null()) {
		if (!lb->is_object()) {
			err = "'logit_bias' must be an object mapping token ids to bias values";
			return -EINVAL;
		}
		if (lb->as_object().size() > kMaxLogitBiasEntries) {
			err = "'logit_bias' accepts at most " + std::to_string(kMaxLogitBiasEntries) + " entries (got " +
			      std::to_string(lb->as_object().size()) + ")";
			return -EINVAL;
		}
		for (const auto &[key, val] : lb->as_object()) {
			int64_t id = 0;
			bool ok    = !key.empty() && key.size() <= 10u;
			for (char c : key) {
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				id = id * 10 + (c - '0');
			}
			if (!ok || std::to_string(id) != key) {
				err = "'logit_bias' key '" + key.substr(0u, 32u) + "' is not a token id (a plain non-negative integer)";
				return -EINVAL;
			}
			if (id >= static_cast<int64_t>(vocab_size)) {
				err = "'logit_bias' token id " + key + " is outside the vocabulary [0, " +
				      std::to_string(vocab_size) + ")";
				return -EINVAL;
			}
			if (!val.is_number()) {
				err = "'logit_bias' value for token " + key + " must be a number between -100 and 100";
				return -EINVAL;
			}
			pen.logit_bias.emplace_back(static_cast<int32_t>(id),
						    static_cast<float>(std::clamp(val.as_double(), -1.0e30, 1.0e30)));
		}
	}
	if (validate_sampling_penalties(pen, vocab_size, &err) != 0)
		return -EINVAL;

	bool include_logprobs = false;
	uint32_t top_logprobs = 0u;
	if (legacy_logprobs) {
		if (const JsonValue *lp = j.find("logprobs"); lp && !lp->is_null()) {
			int64_t n = 0;
			if (lp->is_bool() || !json_integer(*lp, n) || n < 0 || n > static_cast<int64_t>(kMaxTopLogprobs)) {
				err = "'logprobs' must be an integer between 0 and " + std::to_string(kMaxTopLogprobs);
				return -EINVAL;
			}
			include_logprobs = true;
			top_logprobs     = static_cast<uint32_t>(n);
		}
	} else {
		if (const JsonValue *lp = j.find("logprobs"); lp && !lp->is_null()) {
			if (!lp->is_bool()) {
				err = "'logprobs' must be a boolean";
				return -EINVAL;
			}
			include_logprobs = lp->as_bool(false);
		}
		if (const JsonValue *tl = j.find("top_logprobs"); tl && !tl->is_null()) {
			int64_t n = 0;
			if (!json_integer(*tl, n) || n < 0 || n > static_cast<int64_t>(kMaxTopLogprobs)) {
				err = "'top_logprobs' must be an integer between 0 and " + std::to_string(kMaxTopLogprobs);
				return -EINVAL;
			}
			if (!include_logprobs) {
				err = "'top_logprobs' requires 'logprobs' to be true";
				return -EINVAL;
			}
			top_logprobs = static_cast<uint32_t>(n);
		}
	}
	if (validate_logprobs_request(include_logprobs, top_logprobs, &err) != 0)
		return -EINVAL;

	req.frequency_penalty = pen.frequency_penalty;
	req.presence_penalty  = pen.presence_penalty;
	req.logit_bias        = std::move(pen.logit_bias);
	req.include_logprobs  = include_logprobs;
	req.top_logprobs      = top_logprobs;
	return 0;
}

/* Chat-completions thinking controls: reasoning_effort (a string) and thinking_token_budget (an integer >= -1). */
struct ChatThinkingControls {
	std::string effort;
	int32_t budget_tokens = -1;
};

int parse_chat_thinking_controls(const JsonValue &j, ChatThinkingControls &out, std::string &err)
{
	if (const JsonValue *e = j.find("reasoning_effort"); e && !e->is_null()) {
		if (!e->is_string()) {
			err = "'reasoning_effort' must be a string";
			return -EINVAL;
		}
		out.effort = e->as_string();
		if (!resolve_reasoning_effort(out.effort).valid) {
			err = "'reasoning_effort' must be one of none, minimal, low, medium, high";
			return -EINVAL;
		}
	}
	if (const JsonValue *b = j.find("thinking_token_budget"); b && !b->is_null()) {
		int64_t v = 0;
		if (!json_integer(*b, v) || v < -1) {
			err = "'thinking_token_budget' must be an integer >= -1 (-1 uses the "
			      "server default)";
			return -EINVAL;
		}
		out.budget_tokens = static_cast<int32_t>(
			std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
	}
	return 0;
}

/* llama.cpp's prompt_progress object: total prompt tokens, cached ones, processed so far (cache included), age. */
JsonValue prompt_progress_value(uint32_t total, uint32_t cached, uint32_t processed, double time_ms)
{
	JsonValue o = JsonValue::make_object();
	o["total"] = static_cast<int64_t>(total);
	o["cache"] = static_cast<int64_t>(cached);
	o["processed"] = static_cast<int64_t>(processed);
	o["time_ms"] = time_ms;
	return o;
}

/* `return_progress` (llama.cpp): a boolean; only streamed requests act on it. */
int parse_return_progress(const JsonValue &j, bool &out, std::string &err)
{
	out = false;
	if (const JsonValue *v = j.find("return_progress"); v && !v->is_null()) {
		if (!v->is_bool()) {
			err = "'return_progress' must be a boolean";
			return -EINVAL;
		}
		out = v->as_bool(false);
	}
	return 0;
}

/*
 * Copies the request's extra sampler controls (min_p, typical_p, repeat_*, xtc_*, dry_*) into the engine request and
 * range-checks them against the values they will run with (the request's, else the server's defaults), so an
 * out-of-range control is a 400 naming the field instead of a failed generation.
 */
int apply_sampler_fields(const OpenAiSamplerFields &f, const EngineOptions &defaults,
                         uint32_t vocab_size, GenerateRequest &req, std::string &err)
{
	req.min_p = f.min_p;
	req.typical_p = f.typical_p;
	req.repeat_penalty = f.repeat_penalty;
	req.repeat_last_n = f.repeat_last_n;
	req.xtc_probability = f.xtc_probability;
	req.xtc_threshold = f.xtc_threshold;
	req.dry_multiplier = f.dry_multiplier;
	req.dry_base = f.dry_base;
	req.dry_allowed_length = f.dry_allowed_length;
	req.dry_penalty_last_n = f.dry_penalty_last_n;
	req.dry_sequence_breakers = f.dry_sequence_breakers;
	req.has_dry_sequence_breakers = f.has_dry_sequence_breakers;

	SamplingPenalties pen;
	pen.frequency_penalty = req.frequency_penalty;
	pen.presence_penalty = req.presence_penalty;
	pen.repeat_penalty = f.repeat_penalty > 0.0f ? f.repeat_penalty : defaults.repeat_penalty;
	pen.repeat_last_n = f.repeat_last_n >= -1 ? f.repeat_last_n : defaults.repeat_last_n;
	pen.dry_multiplier = f.dry_multiplier >= 0.0f ? f.dry_multiplier : defaults.dry_multiplier;
	pen.dry_base = f.dry_base > 0.0f ? f.dry_base : defaults.dry_base;
	pen.dry_allowed_length = f.dry_allowed_length != UINT32_MAX ? f.dry_allowed_length
	                                                            : defaults.dry_allowed_length;
	pen.dry_penalty_last_n =
		f.dry_penalty_last_n >= -1 ? f.dry_penalty_last_n : defaults.dry_penalty_last_n;
	pen.dry_sequence_breakers = f.has_dry_sequence_breakers ? f.dry_sequence_breakers
	                                                        : defaults.dry_sequence_breakers;
	if (validate_sampling_penalties(pen, vocab_size, &err) != 0)
		return -EINVAL;

	SamplingFilters filt = sampling_filters_from_options(defaults);
	if (req.temperature >= 0.0f)
		filt.temperature = req.temperature;
	if (req.top_p > 0.0f)
		filt.top_p = req.top_p;
	if (f.min_p >= 0.0f)
		filt.min_p = f.min_p;
	if (f.typical_p > 0.0f)
		filt.typical_p = f.typical_p;
	if (f.xtc_probability >= 0.0f)
		filt.xtc_probability = f.xtc_probability;
	if (f.xtc_threshold >= 0.0f)
		filt.xtc_threshold = f.xtc_threshold;
	return validate_sampling_filters(filt, &err);
}

/*
 * JSON strings must be valid UTF-8, but a byte-level token can be one half of a multi-byte character: keep
 * the valid bytes and replace every invalid one with U+FFFD (the exact bytes still travel in "bytes").
 */
std::string utf8_lossy(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	size_t i = 0u;
	while (i < s.size()) {
		const auto c = static_cast<unsigned char>(s[i]);
		size_t len   = 0u;
		if (c < 0x80u)
			len = 1u;
		else if (c >= 0xC2u && c <= 0xDFu)
			len = 2u;
		else if (c >= 0xE0u && c <= 0xEFu)
			len = 3u;
		else if (c >= 0xF0u && c <= 0xF4u)
			len = 4u;
		bool ok = len != 0u && i + len <= s.size();
		for (size_t k = 1u; ok && k < len; k++)
			ok = (static_cast<unsigned char>(s[i + k]) & 0xC0u) == 0x80u;
		if (ok && len >= 3u) {
			const auto c1 = static_cast<unsigned char>(s[i + 1u]);
			if ((c == 0xE0u && c1 < 0xA0u) || (c == 0xEDu && c1 >= 0xA0u) || (c == 0xF0u && c1 < 0x90u) ||
			    (c == 0xF4u && c1 >= 0x90u))
				ok = false; /* overlong form, UTF-16 surrogate or beyond U+10FFFF */
		}
		if (ok) {
			out.append(s.substr(i, len));
			i += len;
		} else {
			out.append("\xEF\xBF\xBD");
			i += 1u;
		}
	}
	return out;
}

JsonValue token_bytes_json(std::string_view piece)
{
	JsonValue arr = JsonValue::make_array();
	for (unsigned char c : piece)
		arr.push_back(static_cast<int64_t>(c));
	return arr;
}

/* JSON has no -inf: report a token the sampler could not choose like OpenAI does, as -9999. */
double json_logprob(float lp)
{
	return std::isfinite(lp) ? static_cast<double>(lp) : -9999.0;
}

/* One OpenAI chat `logprobs.content` entry: the sampled token and its sorted top alternatives. */
JsonValue chat_logprob_entry(const Tokenizer &tok, const TokenLogprob &lp)
{
	auto token_obj = [&](int32_t id, float logprob) {
		const std::string piece = tok.decode_token(id);
		JsonValue t = JsonValue::make_object();
		t["token"]   = utf8_lossy(piece);
		t["logprob"] = json_logprob(logprob);
		t["bytes"]   = token_bytes_json(piece);
		return t;
	};
	JsonValue e   = token_obj(lp.token_id, lp.logprob);
	JsonValue top = JsonValue::make_array();
	for (const auto &[id, v] : lp.top)
		top.push_back(token_obj(id, v));
	e["top_logprobs"] = std::move(top);
	return e;
}

JsonValue chat_logprobs_json(const Tokenizer &tok, const std::vector<TokenLogprob> &lps)
{
	JsonValue content = JsonValue::make_array();
	for (const TokenLogprob &lp : lps)
		content.push_back(chat_logprob_entry(tok, lp));
	JsonValue o  = JsonValue::make_object();
	o["content"] = std::move(content);
	o["refusal"] = JsonValue(nullptr);
	return o;
}

/*
 * Legacy /v1/completions logprobs: parallel tokens / token_logprobs / top_logprobs / text_offset arrays.
 * Each top_logprobs object holds the top alternatives plus the sampled token itself. `text_offset` is the
 * running character offset of each token in the completion text and is advanced across calls.
 */
JsonValue completion_logprobs_json(const Tokenizer &tok, const std::vector<TokenLogprob> &lps, size_t &text_offset)
{
	JsonValue tokens = JsonValue::make_array(), token_lps = JsonValue::make_array(),
		  tops = JsonValue::make_array(), offsets = JsonValue::make_array();
	for (const TokenLogprob &lp : lps) {
		const std::string piece = tok.decode_token(lp.token_id);
		const std::string text  = utf8_lossy(piece);
		tokens.push_back(text);
		token_lps.push_back(json_logprob(lp.logprob));
		JsonValue top = JsonValue::make_object();
		for (const auto &[id, v] : lp.top)
			top[utf8_lossy(tok.decode_token(id))] = json_logprob(v);
		top[text] = json_logprob(lp.logprob);
		tops.push_back(std::move(top));
		offsets.push_back(static_cast<int64_t>(text_offset));
		for (unsigned char c : piece) {
			if ((c & 0xC0u) != 0x80u)
				text_offset++;
		}
	}
	JsonValue o          = JsonValue::make_object();
	o["tokens"]          = std::move(tokens);
	o["token_logprobs"]  = std::move(token_lps);
	o["top_logprobs"]    = std::move(tops);
	o["text_offset"]     = std::move(offsets);
	return o;
}

constexpr size_t kMaxEmbeddingInputs = 64u;
constexpr size_t kMaxRerankDocs = 1024u;

/*
 * POST /v1/embeddings `input`: a string, an array of strings, an array of token ids (one input) or an array
 * of token-id arrays; at most 64 inputs, none empty, every token id inside the vocabulary.
 * String inputs are framed via encode_embedding_sequence() (preserving model special tokens and segment IDs);
 * pre-tokenized integer-array inputs are passed through verbatim.
 */
int parse_embedding_input(const JsonValue &in, const Tokenizer &tok, const ModelConfig &cfg,
                          uint32_t max_len, uint32_t vocab, std::vector<std::vector<int32_t>> &out,
                          std::vector<std::vector<int32_t>> &out_type_ids, std::string &err)
{
	out.clear();
	out_type_ids.clear();
	auto add_text = [&](const std::string &s) -> bool {
		if (s.empty()) {
			err = "'input' must not contain an empty string";
			return false;
		}
		std::vector<int32_t> ids;
		std::vector<int32_t> tids;
		if (encode_embedding_sequence(tok, cfg, s, max_len, ids, tids,
		                              /*truncate=*/false) != 0 ||
		    ids.empty()) {
			err = "'input' text tokenized to an empty sequence";
			return false;
		}
		out.push_back(std::move(ids));
		out_type_ids.push_back(std::move(tids));
		return true;
	};
	auto add_ids = [&](const JsonValue::Array &arr) -> bool {
		if (arr.empty()) {
			err = "'input' must not contain an empty token array";
			return false;
		}
		std::vector<int32_t> ids;
		ids.reserve(arr.size());
		for (const JsonValue &e : arr) {
			int64_t v = 0;
			if (!json_integer(e, v)) {
				err = "'input' token arrays must contain only integers";
				return false;
			}
			if (v < 0 || v >= static_cast<int64_t>(vocab)) {
				err = "'input' token id " + std::to_string(v) + " is outside the vocabulary [0, " +
				      std::to_string(vocab) + ")";
				return false;
			}
			ids.push_back(static_cast<int32_t>(v));
		}
		out.push_back(std::move(ids));
		out_type_ids.emplace_back();
		return true;
	};
	const char *kShape = "'input' must be a string, an array of strings, an array of token ids or an array of token id arrays";

	if (in.is_string())
		return add_text(in.as_string()) ? 0 : -EINVAL;
	if (!in.is_array() || in.as_array().empty()) {
		err = in.is_array() ? "'input' must not be empty" : kShape;
		return -EINVAL;
	}
	const JsonValue::Array &arr = in.as_array();
	const bool all_numbers = std::all_of(arr.begin(), arr.end(), [](const JsonValue &v) { return v.is_number(); });
	const bool all_strings = std::all_of(arr.begin(), arr.end(), [](const JsonValue &v) { return v.is_string(); });
	const bool all_arrays  = std::all_of(arr.begin(), arr.end(), [](const JsonValue &v) { return v.is_array(); });
	if (all_numbers)
		return add_ids(arr) ? 0 : -EINVAL;
	if (!all_strings && !all_arrays) {
		err = kShape;
		return -EINVAL;
	}
	if (arr.size() > kMaxEmbeddingInputs) {
		err = "'input' accepts at most " + std::to_string(kMaxEmbeddingInputs) + " inputs (got " +
		      std::to_string(arr.size()) + ")";
		return -EINVAL;
	}
	for (const JsonValue &e : arr) {
		if (all_strings ? !add_text(e.as_string()) : !add_ids(e.as_array()))
			return -EINVAL;
	}
	return 0;
}

std::string base64_encode(const uint8_t *data, size_t n)
{
	static const char *kTable = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((n + 2u) / 3u) * 4u);
	for (size_t i = 0u; i < n; i += 3u) {
		const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
				   (i + 1u < n ? static_cast<uint32_t>(data[i + 1u]) << 8 : 0u) |
				   (i + 2u < n ? static_cast<uint32_t>(data[i + 2u]) : 0u);
		out.push_back(kTable[(v >> 18) & 63u]);
		out.push_back(kTable[(v >> 12) & 63u]);
		out.push_back(i + 1u < n ? kTable[(v >> 6) & 63u] : '=');
		out.push_back(i + 2u < n ? kTable[v & 63u] : '=');
	}
	return out;
}

/* ---- Protocol adapters (/v1/messages, /v1/responses) ---- */

/* The Anthropic-style endpoints: their errors use the {"type":"error",...} envelope. */
bool is_anthropic_path(std::string_view path)
{
	return path == "/v1/messages" || path == "/v1/messages/count_tokens";
}

void send_anthropic_error(int fd, int code, const std::string &msg)
{
	send_http_response(fd, code, "application/json",
			   format_anthropic_error(anthropic_error_type_for_status(code), msg));
}

/* ---- Ollama compatibility (/api routes) ---- */

bool is_ollama_path(const std::string &path)
{
	return path.rfind("/api/", 0u) == 0u;
}

void send_ollama_error(int fd, int code, const std::string &msg)
{
	send_http_response(fd, code, "application/json", format_ollama_error(msg));
}

/*
 * Splits the token stream of one generation into reasoning, answer text and completed tool calls for the protocol
 * adapters. What it reports follows the model's own order, in whole UTF-8 characters (invalid bytes become U+FFFD,
 * JSON cannot carry them): reasoning, then answer text, each tool call once its closing tag has arrived. With
 * parallel_calls == false only the first call is reported.
 */
class OutputRouter {
public:
	struct Sink {
		std::function<void(const std::string &)>    reasoning;
		std::function<void(const std::string &)>    text;
		std::function<void(const ParsedToolCall &)> tool_call;
	};

	OutputRouter(bool split_reasoning, bool tools_active, ToolCallFormat fmt, const std::vector<ToolFunction> *tools,
		     bool well_formed, bool parallel_calls, Sink sink)
		: reasoning_(split_reasoning, false),
		  tools_active_(tools_active),
		  calls_parser_(fmt, tools),
		  parallel_(parallel_calls),
		  sink_(std::move(sink))
	{
		/* Under a grammar the output is well formed: no recovery heuristics for malformed calls. */
		calls_parser_.set_well_formed(well_formed);
	}

	/*
	 * Advance UTF-8, reasoning, and tool-call stream parsers across a prefilled
	 * assistant reply prefix (used by X-Scope-Edit) without emitting output or
	 * counting those pre-edit tokens toward new reply stats.
	 */
	void prime(const Tokenizer &tok, const std::vector<int32_t> &reply_prefix)
	{
		for (int32_t tid : reply_prefix) {
			if (tid >= 0 && tok.is_eos(tid))
				continue;
			const std::string whole = utf8_.feed(tok.decode_token(tid));
			if (whole.empty())
				continue;
			const ReasoningDelta d = reasoning_.feed(whole);
			if (tools_active_ && !d.content.empty()) {
				std::string                 discard_text;
				std::vector<ParsedToolCall> discard_calls;
				calls_parser_.feed(d.content, discard_text, discard_calls);
			}
		}
	}

	/* The text of one generated token. */
	void feed(const std::string &piece)
	{
		const std::string whole = utf8_.feed(piece);
		if (whole.empty())
			return;
		const ReasoningDelta d = reasoning_.feed(whole);
		if (!d.reasoning.empty() && d.content.empty())
			reasoning_tokens_++;
		route(d);
	}

	/* End of generation: whatever the parsers still hold back. */
	void finish()
	{
		const std::string rest = utf8_.finish();
		if (!rest.empty())
			route(reasoning_.feed(rest));
		route(reasoning_.finish());
		if (tools_active_) {
			std::string                 text;
			std::vector<ParsedToolCall> calls;
			calls_parser_.finish(text, calls);
			deliver(text, calls);
		}
	}

	size_t   tool_calls() const { return calls_; }
	/* Generated tokens that carried only reasoning text (a count, not an exact split at the block's edges). */
	uint32_t reasoning_tokens() const { return reasoning_tokens_; }

private:
	ReasoningStreamParser  reasoning_;
	Utf8StreamBuffer       utf8_;
	bool                   tools_active_;
	ToolCallStreamParser   calls_parser_;
	bool                   parallel_;
	Sink                   sink_;
	size_t                 calls_            = 0u;
	uint32_t               reasoning_tokens_ = 0u;

	void route(const ReasoningDelta &d)
	{
		if (!d.reasoning.empty() && sink_.reasoning)
			sink_.reasoning(utf8_lossy(d.reasoning));
		if (d.content.empty())
			return;
		if (!tools_active_) {
			if (sink_.text)
				sink_.text(utf8_lossy(d.content));
			return;
		}
		std::string                 text;
		std::vector<ParsedToolCall> calls;
		calls_parser_.feed(d.content, text, calls);
		deliver(text, calls);
	}

	void deliver(const std::string &text, const std::vector<ParsedToolCall> &calls)
	{
		if (!text.empty() && sink_.text)
			sink_.text(utf8_lossy(text));
		for (const ParsedToolCall &c : calls) {
			if (!parallel_ && calls_ >= 1u)
				break;
			calls_++;
			if (!sink_.tool_call)
				continue;
			ParsedToolCall clean;
			clean.name      = utf8_lossy(c.name);
			clean.arguments = utf8_lossy(c.arguments);
			sink_.tool_call(clean);
		}
	}
};

} /* namespace */

bool parse_idle_release_duration(std::string_view text, uint32_t &seconds_out)
{
	std::string s = lower_ascii(trim_ws(text));
	if (s == "off") {
		seconds_out = 0u;
		return true;
	}
	double unit = 1.0;
	if (!s.empty() && (s.back() == 's' || s.back() == 'm' || s.back() == 'h')) {
		unit = (s.back() == 'h') ? 3600.0 : (s.back() == 'm') ? 60.0 : 1.0;
		s.pop_back();
	}
	/* Digits with at most one '.', and digits on both sides of it: no sign, exponent, hex, inf or nan. */
	const size_t           dot   = s.find('.');
	const std::string_view whole = std::string_view(s).substr(0u, dot);
	const std::string_view frac  = (dot == std::string::npos) ? std::string_view() : std::string_view(s).substr(dot + 1u);
	auto all_digits = [](std::string_view v) {
		return !v.empty() && std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; });
	};
	if (!all_digits(whole) || (dot != std::string::npos && !all_digits(frac)))
		return false;
	const double secs = std::strtod(s.c_str(), nullptr) * unit;
	if (!(secs < 4294967295.5))
		return false;
	const double rounded = std::floor(secs + 0.5);
	if (secs > 0.0 && rounded < 1.0)
		return false;
	seconds_out = static_cast<uint32_t>(rounded);
	return true;
}

CinderServer::CinderServer() : scope_server_(std::make_unique<scope::ScopeServer>()) {}

CinderServer::~CinderServer()
{
	stop();
}

int CinderServer::start(const ServerOptions &opts, std::string *err)
{
	stop();

	opts_ = opts;
	ListenEndpoint listen_ep;
	if (int lrc = parse_listen_endpoint(opts_.host, opts_.port, listen_ep, err); lrc != 0)
		return lrc;
	if (listen_ep.is_unix && !opts_.port_file.empty()) {
		set_err(err, "--port-file cannot be combined with a unix: listen address");
		return -EINVAL;
	}
	if (int crc = parse_cors_origin_config(opts_.cors_origin, cors_wildcard_, cors_allowed_origins_, err); crc != 0)
		return crc;
	if (!is_valid_api_key(opts_.api_key)) {
		set_err(err, "invalid --api-key / $CINDER_API_KEY (must contain printable non-whitespace ASCII characters)");
		return -EINVAL;
	}
	if (!opts_.tool_call_parser.empty() && opts_.tool_call_parser != "auto") {
		ToolCallFormat parsed_fmt = ToolCallFormat::None;
		if (!parse_tool_call_format_name(opts_.tool_call_parser, parsed_fmt)) {
			set_err(err, "invalid --tool-call-parser '" + opts_.tool_call_parser + "'");
			return -EINVAL;
		}
	}
	if (!opts_.slot_save_path.empty()) {
		opts_.slot_save_path = strip_slot_dir_slashes(opts_.slot_save_path);
		if (int drc = ensure_slot_save_directory(opts_.slot_save_path, /*allow_create=*/true, err); drc != 0)
			return drc;
	}
	{
		ResponsesStoreConfig rcfg;
		rcfg.max_entries = opts_.responses_store_max;
		rcfg.max_bytes   = opts_.responses_store_mb * 1024ull * 1024ull;
		rcfg.ttl_sec     = opts_.responses_store_ttl_sec;
		responses_store_ = std::make_unique<ResponsesStore>(rcfg);
	}
	model_alias_ = opts_.model_alias.empty()
		       ? engine::derive_default_model_alias(opts_.engine.model_path)
		       : opts_.model_alias;
	if (opts_.max_queue == 0u)
		opts_.max_queue = 16u;
	max_conns_ = std::max<uint32_t>(64u, opts_.max_queue * 4u + 16u);
	if (::pipe(wake_pipe_) != 0) {
		set_err(err, "pipe() failed");
		return -errno;
	}
	for (int i = 0; i < 2; i++) {
		int fl = fcntl(wake_pipe_[i], F_GETFL, 0);
		if (fl >= 0)
			(void)fcntl(wake_pipe_[i], F_SETFL, fl | O_NONBLOCK);
		(void)fcntl(wake_pipe_[i], F_SETFD, FD_CLOEXEC);
	}

	if (int brc = bind_listen_socket(listen_ep, 64, listen_sock_, err); brc != 0) {
		stop();
		return brc;
	}
	bound_loopback_ = listen_sock_.is_loopback;
	bound_port_ = listen_sock_.bound_port;
	/* Advertise the port before the model loads: a supervisor polls this file, then /health. */
	if (!opts_.port_file.empty()) {
		const int prc = write_port_file_atomic(opts_.port_file, bound_port_, port_file_dev_, port_file_ino_, err);
		if (prc != 0) {
			stop();
			return prc;
		}
		port_file_written_ = true;
	}
	if (!bound_loopback_ && opts_.api_key.empty()) {
		std::fprintf(stderr,
			     "[cinder-serve] WARNING: listening on non-loopback address '%s' without "
			     "--api-key / $CINDER_API_KEY; inference endpoints are unauthenticated\n",
			     opts_.host.c_str());
	}

	stop_requested_.store(false, std::memory_order_release);
	phase_.store(Phase::Loading, std::memory_order_release);
	resolved_mode_.store(opts_.engine.mode, std::memory_order_release);
	resolved_fit_reason_.clear();
	resolved_chat_template_source_.clear();
	resolved_tool_call_parser_.clear();
	init_error_.clear();
	degraded_error_.clear();
	reloading_.store(false, std::memory_order_release);
	zero_copy_.store(false, std::memory_order_release);
	vision_capable_.store(false, std::memory_order_release);
	audio_vlm_capable_.store(false, std::memory_order_release);
	audio_capable_.store(false, std::memory_order_release);
	tts_capable_.store(false, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		engine_leases_     = 0u;
		wake_requested_    = false;
		release_requested_ = false;
		release_declined_  = 0u;
		unloads_completed_ = 0u;
	}
	touch_activity();
	scope_server_ = std::make_unique<scope::ScopeServer>();
	{
		KeepAwakeOptions kopts;
		kopts.enabled = opts_.keep_awake;
		kopts.grace_ms = opts_.keep_awake_grace_ms;
		kopts.reason = "Cinder inference server (" + model_alias_ + ")";
		keep_awake_ =
			std::make_unique<ActiveKeepAwake>(std::move(kopts), opts_.keep_awake_ops);
	}

	/* Armed per dispatch by the worker (never during a model load or while idle), so it must run before the worker. */
	GpuWatchdogConfig wd_cfg;
	wd_cfg.timeout_sec = opts_.gpu_watchdog_sec;
	wd_cfg.poll_interval_ms = opts_.gpu_watchdog_poll_ms;
	gpu_watchdog_.start(std::move(wd_cfg), [this](const GpuWatchdogTripInfo &info) {
		on_gpu_watchdog_trip(info);
	});

	worker_thread_ = std::thread(&CinderServer::worker_loop, this);
	accept_thread_ = std::thread(&CinderServer::accept_loop, this);
	return 0;
}

int CinderServer::wait_ready(uint32_t timeout_ms, std::string *err)
{
	std::unique_lock<std::mutex> lk(phase_mu_);
	auto pred = [&]() {
		Phase p = phase_.load(std::memory_order_acquire);
		return p != Phase::Loading;
	};
	if (timeout_ms == 0u) {
		phase_cv_.wait(lk, pred);
	} else {
		if (!phase_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred)) {
			set_err(err, "timed out waiting for cinder-serve model load");
			return -ETIMEDOUT;
		}
	}
	Phase p = phase_.load(std::memory_order_acquire);
	if (p == Phase::Ready || p == Phase::Dormant || p == Phase::Unloading)
		return 0;
	set_err(err, init_error_.empty() ? "server failed to initialize" : init_error_);
	return -EIO;
}

void CinderServer::fail_pending_jobs(std::deque<std::shared_ptr<PendingJob>> &jobs,
				     const char *err_msg) const
{
	for (auto &j : jobs) {
		{
			std::lock_guard<std::mutex> jlk(j->mu);
			j->stats.cancelled = true;
			j->rc              = -ECANCELED;
			j->err             = err_msg ? err_msg : "request cancelled";
			j->done            = true;
		}
		j->notify_waiters();
	}
	jobs.clear();
}

void CinderServer::fail_pending_embed_jobs(std::deque<std::shared_ptr<EmbedJob>> &jobs,
					   const char *err_msg) const
{
	for (auto &j : jobs) {
		std::lock_guard<std::mutex> jlk(j->mu);
		j->rc   = -ECANCELED;
		j->err  = err_msg ? err_msg : "request cancelled";
		j->done = true;
		j->cv.notify_all();
	}
	jobs.clear();
}

void CinderServer::fail_pending_rerank_jobs(std::deque<std::shared_ptr<RerankJob>> &jobs,
                                            const char *err_msg) const
{
	for (auto &j : jobs) {
		std::lock_guard<std::mutex> jlk(j->mu);
		j->rc = -ECANCELED;
		j->err = err_msg ? err_msg : "request cancelled";
		j->done = true;
		j->cv.notify_all();
	}
	jobs.clear();
}

struct CinderServer::AudioJob {
	DecodedAudio audio;
	SttRequest req;
	SttResult result;
	std::atomic<bool> cancel_flag{false};
	std::mutex mu;
	std::condition_variable cv;
	std::deque<std::string> delta_queue;
	bool done = false;
	int rc = 0;
	std::string err;
};

struct CinderServer::TtsJob {
	TtsRequest req;
	TtsResult result;
	bool streaming = false;
	bool register_voice = false;
	std::string register_voice_name;
	std::atomic<bool> cancel_flag{false};
	std::mutex mu;
	std::condition_variable cv;
	std::deque<std::vector<float>> pcm_queue;
	bool done = false;
	int rc = 0;
	std::string err;
};

void CinderServer::fail_pending_audio_jobs(std::deque<std::shared_ptr<AudioJob>> &jobs,
                                           const char *err_msg) const
{
	for (auto &j : jobs) {
		std::lock_guard<std::mutex> jlk(j->mu);
		j->rc = -ECANCELED;
		j->err = err_msg ? err_msg : "request cancelled";
		j->done = true;
		j->cv.notify_all();
	}
	jobs.clear();
}

void CinderServer::fail_pending_tts_jobs(std::deque<std::shared_ptr<TtsJob>> &jobs,
                                         const char *err_msg) const
{
	for (auto &j : jobs) {
		std::lock_guard<std::mutex> jlk(j->mu);
		j->rc = -ECANCELED;
		j->err = err_msg ? err_msg : "request cancelled";
		j->done = true;
		j->cv.notify_all();
	}
	jobs.clear();
}

void CinderServer::fail_pending_exclusive_tasks(std::deque<std::shared_ptr<ExclusiveTask>> &tasks,
						const char *err_msg) const
{
	for (auto &t : tasks) {
		std::lock_guard<std::mutex> tlk(t->mu);
		t->rc   = -ECANCELED;
		t->err  = err_msg ? err_msg : "task cancelled";
		t->done = true;
		t->cv.notify_all();
	}
	tasks.clear();
}

void CinderServer::record_job_metrics(const RunStats &st, uint64_t dur_us)
{
	prompt_tokens_total_.fetch_add(st.prompt_tokens, std::memory_order_relaxed);
	output_tokens_total_.fetch_add(st.generated_tokens, std::memory_order_relaxed);
	request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
	spec_drafted_total_.fetch_add(st.spec_drafted, std::memory_order_relaxed);
	spec_accepted_total_.fetch_add(st.spec_accepted, std::memory_order_relaxed);
}

void CinderServer::stop()
{
	bool was_ready = false;
	{
		std::lock_guard<std::mutex> qlk(queue_mu_);
		std::lock_guard<std::mutex> plk(phase_mu_);
		was_ready = (phase_.load(std::memory_order_acquire) == Phase::Ready);
		stop_requested_.store(true, std::memory_order_release);
		phase_.store(Phase::Stopping, std::memory_order_release);
		++phase_epoch_;
	}
	phase_cv_.notify_all();
	life_cv_.notify_all();

	/* Stop advertising the port before anything else goes away. Only the file this server published is removed: a
	 * successor that was handed the same --port-file may have swapped in its own since. */
	if (port_file_written_) {
		struct stat st{};
		if (::lstat(opts_.port_file.c_str(), &st) == 0 && st.st_dev == port_file_dev_ && st.st_ino == port_file_ino_)
			(void)::unlink(opts_.port_file.c_str());
		port_file_written_ = false;
	}

	/* Cancel active job(s) & fail queued jobs before shutting down ScopeServer jobs. */
	if (was_ready)
		engine_.cancel_all_batch_requests();
	std::deque<std::shared_ptr<PendingJob>>    drained_queue;
	std::deque<std::shared_ptr<EmbedJob>>      drained_embeds;
	std::deque<std::shared_ptr<RerankJob>> drained_reranks;
	std::deque<std::shared_ptr<AudioJob>> drained_audio;
	std::deque<std::shared_ptr<TtsJob>> drained_tts;
	std::deque<std::shared_ptr<ExclusiveTask>> drained_exclusive;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		drained_queue.swap(queue_);
		drained_embeds.swap(embed_queue_);
		drained_reranks.swap(rerank_queue_);
		drained_audio.swap(audio_queue_);
		drained_tts.swap(tts_queue_);
		drained_exclusive.swap(exclusive_queue_);
		if (exclusive_lease_task_)
			drained_exclusive.push_back(std::move(exclusive_lease_task_));
	}
	fail_pending_jobs(drained_queue, "server shutting down");
	fail_pending_embed_jobs(drained_embeds, "server shutting down");
	fail_pending_rerank_jobs(drained_reranks, "server shutting down");
	fail_pending_audio_jobs(drained_audio, "server shutting down");
	fail_pending_tts_jobs(drained_tts, "server shutting down");
	fail_pending_exclusive_tasks(drained_exclusive, "server shutting down");
	queue_cv_.notify_all();

	if (scope_server_)
		scope_server_->shutdown();

	/* Wake accept_loop */
	if (wake_pipe_[1] >= 0) {
		char b = 1;
		(void)::write(wake_pipe_[1], &b, 1);
	}

	if (accept_thread_.joinable())
		accept_thread_.join();

	/* Interrupt any idle/trickling client sockets and wait for active HTTP threads */
	{
		std::unique_lock<std::mutex> lk(conn_mu_);
		for (int cfd : active_fds_)
			(void)::shutdown(cfd, SHUT_RDWR);
		conn_cv_.wait(lk, [&]() { return active_conns_ == 0u; });
	}

	/* The trip callback takes queue_mu_ and phase_mu_, so the checker is joined with neither held. */
	gpu_watchdog_.stop();
	if (worker_thread_.joinable())
		worker_thread_.join();
	if (scope_server_)
		scope_server_->unbind_and_flush();
	if (keep_awake_)
		keep_awake_->shutdown();

	/* All HTTP and worker threads are stopped: safe to shut down engine now. */
	stt_engine_.reset();
	tts_engine_.reset();
	engine_.shutdown();
	{
		/* The trie and thinking IDs belong to this model's tokenizer; a restart may load another model. */
		std::lock_guard<std::mutex> lk(trie_mu_);
		token_trie_.reset();
		thinking_ids_.reset();
	}
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		cached_ollama_show_.reset();
	}

	cleanup_listen_socket(listen_sock_);
	for (int i = 0; i < 2; i++) {
		if (wake_pipe_[i] >= 0) {
			::close(wake_pipe_[i]);
			wake_pipe_[i] = -1;
		}
	}
	bound_port_ = 0u;
}

const char *CinderServer::phase_name(Phase p)
{
	switch (p) {
	case Phase::Loading:
		return "loading";
	case Phase::Ready:
		return "ready";
	case Phase::Failed:
		return "failed";
	case Phase::Stopping:
		return "stopping";
	case Phase::Dormant:
		return "dormant";
	case Phase::Unloading:
		return "unloading";
	case Phase::Degraded:
		return "degraded";
	}
	return "unknown";
}

/*
 * queue_mu_ held. Publishes a phase change and wakes everything waiting on one; a requested stop always wins, and a
 * degraded server (GPU watchdog tripped) stays degraded until the process restarts.
 */
void CinderServer::set_phase_locked(Phase next)
{
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (stop_requested_.load(std::memory_order_acquire))
			next = Phase::Stopping;
		else if (phase_.load(std::memory_order_acquire) == Phase::Degraded)
			next = Phase::Degraded;
		phase_.store(next, std::memory_order_release);
		++phase_epoch_;
	}
	phase_cv_.notify_all();
	life_cv_.notify_all();
}

/* Checker thread: the hung-GPU watchdog saw a dispatch go silent. */
void CinderServer::on_gpu_watchdog_trip(const GpuWatchdogTripInfo &info)
{
	const std::string msg = "gpu watchdog tripped after " + std::to_string(info.stall_ms) +
	                        "ms in " + info.op_label;
	{
		std::lock_guard<std::mutex> qlk(queue_mu_);
		{
			std::lock_guard<std::mutex> plk(phase_mu_);
			degraded_error_ = msg;
		}
		set_phase_locked(Phase::Degraded);
	}
	if (opts_.gpu_watchdog_exit) {
		std::fprintf(stderr,
		             "[cinder-serve] ERROR: %s (model=%s); exiting with status 75\n",
		             msg.c_str(), model_alias_.c_str());
		std::fflush(stderr);
		if (opts_.gpu_watchdog_exit_fn)
			opts_.gpu_watchdog_exit_fn(75);
		else
			std::_Exit(75);
		return;
	}
	std::fprintf(stderr, "[cinder-serve] ERROR: %s (model=%s)\n", msg.c_str(),
	             model_alias_.c_str());
	std::fflush(stderr);
}

std::string CinderServer::lease_failure_reason() const
{
	const Phase p = phase_.load(std::memory_order_acquire);
	if (p == Phase::Degraded) {
		std::lock_guard<std::mutex> lk(phase_mu_);
		return "server degraded: " + degraded_error_;
	}
	std::string why = "server not ready";
	if (p == Phase::Failed) {
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (!init_error_.empty())
			why += ": " + init_error_;
	}
	return why;
}

int CinderServer::run_engine_task(std::function<int(DualGpuEngine &, std::string *)> fn,
                                  std::string *err)
{
	return run_exclusive_engine_task(std::move(fn), nullptr, err);
}

void CinderServer::touch_activity()
{
	last_activity_ns_.store(steady_now_ns(), std::memory_order_relaxed);
}

/*
 * Takes a lease on a resident engine: until it drops, the idle release leaves the engine loaded. With wake set (an
 * inference request) an engine that is dormant, unloading or reloading is waited for, and a dormant one is woken, so
 * the caller returns once the engine is Ready; the request also counts as activity for the idle clock. Without wake
 * (a status poll) the lease fails unless the engine is resident, and does not count as activity. Fails as well when
 * the engine will not become ready: the first load, a failed load, or a stopping server.
 */
bool CinderServer::acquire_engine_lease(EngineLease &lease, bool wake)
{
	/* Hold keep-awake across dormant model reloads and request-thread preprocessing (media decode,
	 * tokenization) before jobs enter the worker queue, while never acquiring on non-waking status
	 * probes or already-failed/stopping servers. */
	ActiveKeepAwake::Lease ka;
	bool ka_taken = false;
	if (wake && !stop_requested_.load(std::memory_order_acquire)) {
		const Phase p0 = phase_.load(std::memory_order_acquire);
		if (p0 == Phase::Ready || p0 == Phase::Dormant || p0 == Phase::Unloading ||
		    (p0 == Phase::Loading && reloading_.load(std::memory_order_acquire))) {
			ka = keep_awake_lease();
			ka_taken = true;
		}
	}

	bool acquired = false;
	{
		std::unique_lock<std::mutex> lk(queue_mu_);
		struct WaiterGuard {
			uint32_t &waiters;
			uint32_t &leases;
			std::condition_variable &qcv;
			bool counted = false;
			~WaiterGuard()
			{
				if (counted && --waiters == 0u && leases == 0u)
					qcv.notify_one();
			}
		} wg{lease_waiters_, engine_leases_, queue_cv_};
		for (;;) {
			if (stop_requested_.load(std::memory_order_acquire))
				break;
			const Phase p = phase_.load(std::memory_order_acquire);
			if (p == Phase::Degraded)
				break; /* sticky: the engine is not coming back */
			if (p == Phase::Ready) {
				++engine_leases_;
				lease.srv_ = this;
				lease.is_request_ = wake;
				if (wake)
					touch_activity();
				acquired = true;
				break;
			}
			const bool coming_back =
				p == Phase::Dormant || p == Phase::Unloading ||
				(p == Phase::Loading && reloading_.load(std::memory_order_acquire));
			if (!wake || !coming_back)
				break;
			if (!wg.counted) {
				++lease_waiters_;
				wg.counted = true;
			}
			if (p == Phase::Dormant && !wake_requested_) {
				wake_requested_ = true;
				queue_cv_.notify_one();
			}
			const uint64_t seen = phase_epoch_;
			life_cv_.wait(lk, [&]() { return phase_epoch_ != seen; });
		}
	}
	if (!acquired)
		return false;
	if (wake) {
		lease.keep_awake_ = ka_taken ? std::move(ka) : keep_awake_lease();
	}
	return true;
}

void CinderServer::drop_engine_lease(bool is_request)
{
	if (is_request)
		touch_activity();
	std::lock_guard<std::mutex> lk(queue_mu_);
	if (--engine_leases_ == 0u) {
		life_cv_.notify_all(); /* a pending release waits for the last lease to drop */
		if (idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle)
			queue_cv_.notify_one();
	}
}

/*
 * POST /v1/memory/release. Returns 0 once the engine is released (or already was), 409 while requests are active or
 * the model is loading, and 503 when the server cannot release (failed or stopping), with the reason in msg.
 */
int CinderServer::request_memory_release(std::string &msg)
{
	constexpr auto kDrainGrace = std::chrono::seconds(2);
	std::unique_lock<std::mutex> lk(queue_mu_);
	const auto drain_deadline = std::chrono::steady_clock::now() + kDrainGrace;
	for (;;) {
		if (stop_requested_.load(std::memory_order_acquire)) {
			msg = "server shutting down";
			return 503;
		}
		const Phase p = phase_.load(std::memory_order_acquire);
		if (p == Phase::Dormant)
			return 0;
		if (p == Phase::Failed) {
			msg = "server not ready";
			return 503;
		}
		if (p == Phase::Degraded) {
			std::lock_guard<std::mutex> plk(phase_mu_);
			msg = "server degraded: " + degraded_error_;
			return 503;
		}
		if (p == Phase::Loading) {
			msg = "cannot release memory while the model is loading";
			return 409;
		}
		if (p == Phase::Unloading) { /* a release is already under way: wait for it to land */
			const uint64_t seen = phase_epoch_;
			life_cv_.wait(lk, [&]() { return phase_epoch_ != seen; });
			continue;
		}
		/* Ready. A request that holds a lease but has queued nothing and generates nothing is finishing its
		 * response (or was just admitted): it drops the lease in moments, so give it a grace period. A multi-step
		 * Scope job holds no lease between its engine steps, yet releasing would cancel it: it counts as work. */
		const bool working = !queue_.empty() || !embed_queue_.empty() ||
		                     !rerank_queue_.empty() || !audio_queue_.empty() ||
		                     !tts_queue_.empty() || !exclusive_queue_.empty() ||
		                     exclusive_lease_task_ != nullptr || exclusive_lease_active_ ||
		                     (engine_leases_ > 0u &&
		                      active_requests_.load(std::memory_order_relaxed) > 0u) ||
		                     (scope_server_ && scope_server_->has_active_job());
		if (working) {
			msg = "cannot release memory while requests are active";
			return 409;
		}
		if (engine_leases_ == 0u)
			break;
		if (life_cv_.wait_until(lk, drain_deadline) == std::cv_status::timeout) {
			msg = "cannot release memory while requests are active";
			return 409;
		}
	}
	const uint64_t declined = release_declined_;
	const uint64_t unloads  = unloads_completed_;
	release_requested_      = true;
	queue_cv_.notify_one();
	/* The worker unloads at once, or declines because work arrived in the meantime. */
	life_cv_.wait(lk, [&]() {
		return stop_requested_.load(std::memory_order_acquire) || unloads_completed_ != unloads ||
		       release_declined_ != declined;
	});
	if (stop_requested_.load(std::memory_order_acquire)) {
		msg = "server shutting down";
		return 503;
	}
	if (unloads_completed_ != unloads)
		return 0;
	msg = "cannot release memory while requests are active";
	return 409;
}

/*
 * queue_mu_ held, worker thread. Decides whether to release the engine now: when POST /v1/memory/release asked, or
 * once the engine has been idle for idle_release_sec. Only a quiet server qualifies: nothing in flight or queued, no
 * exclusive scope lease, no running Scope job and no request thread holding an engine lease. On yes the phase is
 * already Unloading, so no request can be admitted or enqueued from here on.
 */
bool CinderServer::begin_engine_release_locked(bool engine_idle)
{
	if (phase_.load(std::memory_order_acquire) == Phase::Degraded) {
		/* Never unload an engine whose GPU context may be wedged. Also drop any pending
		 * keep_alive: 0 unload request so worker_loop does not busy-spin on unload_due(). */
		if (idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle)
			idle_override_mode_ = IdleOverrideMode::Default;
		if (release_requested_) {
			release_requested_ = false;
			++release_declined_;
			life_cv_.notify_all();
		}
		return false;
	}
	const bool quiet = engine_idle && queue_.empty() && embed_queue_.empty() &&
	                   rerank_queue_.empty() && audio_queue_.empty() && tts_queue_.empty() &&
	                   exclusive_queue_.empty() && !exclusive_lease_task_ &&
	                   !exclusive_lease_active_ && engine_leases_ == 0u && lease_waiters_ == 0u &&
	                   !(scope_server_ && scope_server_->has_active_job());
	bool release = false;
	if (release_requested_) {
		release_requested_ = false;
		if (quiet) {
			release = true;
		} else {
			++release_declined_;
			life_cv_.notify_all();
		}
	} else if (quiet) {
		const int64_t idle_ns = steady_now_ns() - last_activity_ns_.load(std::memory_order_relaxed);
		switch (idle_override_mode_) {
		case IdleOverrideMode::UnloadWhenIdle:
			release             = true;
			idle_override_mode_ = IdleOverrideMode::Default;
			break;
		case IdleOverrideMode::Indefinite:
			break;
		case IdleOverrideMode::DurationSec:
			release = idle_ns >= static_cast<int64_t>(idle_override_sec_) * 1000000000ll;
			break;
		case IdleOverrideMode::Default:
			if (opts_.idle_release_sec > 0u)
				release = idle_ns >= static_cast<int64_t>(opts_.idle_release_sec) * 1000000000ll;
			break;
		}
	}
	if (release)
		set_phase_locked(Phase::Unloading);
	return release;
}

/* Ollama keep_alive: overrides the idle-release policy until the next request that carries one. */
void CinderServer::apply_keep_alive(const OllamaKeepAlive &ka)
{
	if (!ka.present)
		return;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (ka.unload_now) {
			idle_override_mode_ = IdleOverrideMode::UnloadWhenIdle;
		} else if (ka.indefinite) {
			idle_override_mode_ = IdleOverrideMode::Indefinite;
		} else {
			idle_override_mode_ = IdleOverrideMode::DurationSec;
			idle_override_sec_  = ka.duration_sec;
		}
	}
	queue_cv_.notify_all();
}

/* Loads the engine and binds Cinder Scope to it. Worker thread only: the first load and every reload after a release. */
int CinderServer::init_engine_and_scope(std::string *err)
{
	/* Probe for dedicated STT checkpoints (Whisper / Parakeet) before DualGpuEngine::init(). */
	{
		std::unique_ptr<ModelStore> probe_store;
		std::string perr;
		if (open_model_store(opts_.engine.model_path, probe_store, &perr,
		                     ModelStoreOpenMode::Metadata) == 0 &&
		    probe_store) {
			ModelConfig probe_cfg{};
			if (probe_store->parse_model_config(probe_cfg, &perr) == 0 &&
			    probe_cfg.is_stt()) {
				std::unique_ptr<ModelStore> sstore;
				int src = open_model_store(opts_.engine.model_path, sstore, err);
				if (src != 0 || !sstore)
					return src != 0 ? src : -EIO;
				ModelConfig scfg{};
				src = sstore->parse_model_config(scfg, err);
				if (src != 0)
					return src;
				if (!scfg.is_stt()) {
					set_err(err, "unexpected non-STT model config");
					return -EINVAL;
				}
				const bool is_parakeet = scfg.is_parakeet();
				const char *stt_label = is_parakeet ? "Parakeet" : "Whisper";

				Tokenizer wtok;
				if (scfg.is_whisper()) {
					src = sstore->load_tokenizer(wtok, err);
					if (src != 0)
						return src;
				}

				ExecMode chosen = opts_.engine.mode;
				std::string fit_reason;
				if (opts_.engine.auto_mode) {
					ModelFootprint fp{};
					src = inspect_model_footprint_store(
						*sstore, scfg, opts_.engine.kv_type_k,
						opts_.engine.kv_type_v, fp);
					if (src != 0) {
						set_err(err, std::string("failed to inspect ") +
						                     stt_label +
						                     " model footprint");
						return src;
					}
					FitRequest freq{};
					freq.policy = opts_.engine.auto_policy;
					freq.hip_vram_budget_gb = opts_.engine.hip_vram_budget_gb;
					freq.metal_vram_budget_gb =
						opts_.engine.metal_vram_budget_gb;
					bool hip_avail = false;
					uint64_t hip_total = 0u;
					uint64_t hip_free = 0u;
					if (fit_request_needs_hip(freq)) {
						hip_avail = probe_hip_device_vram(
							opts_.engine.hip_lib_path, hip_total,
							hip_free);
					}
					const HardwareProfile hw = detect_host_hardware_profile(
						hip_avail, hip_total, hip_free, 0u);
					const FitPlan plan = plan_model_fit(fp, hw, freq);
					if (!plan.fits) {
						std::string fit_err = plan.reason;
						if (fit_err.empty()) {
							fit_err = std::string(stt_label) +
							          " model does not fit available "
							          "device memory";
						}
						set_err(err, fit_err);
						return -ENOMEM;
					}
					chosen = plan.chosen_mode;
					fit_reason = plan.reason;
				}

				auto ollama_show = std::make_shared<OllamaShowInfo>();
				ollama_show->modelfile =
					"# Modelfile served by cinder\nFROM " + model_alias_ + "\n";
				ollama_show->capabilities.push_back("audio_transcription");
				ModelMetadata meta;
				meta.valid = true;
				meta.task = model_task_name(ModelTask::SpeechToText);
				meta.reasoning = false;

				if (is_parakeet) {
					std::unique_ptr<ParakeetBackend> pb;
					if (chosen == ExecMode::SingleCpu) {
						pb = create_cpu_parakeet_backend();
					} else if (chosen == ExecMode::SingleMetal) {
						pb = create_metal_parakeet_backend();
					} else if (chosen == ExecMode::SingleHip) {
						pb = create_hip_parakeet_backend();
					} else {
						set_err(err,
						        std::string(
								"Parakeet speech-to-text models "
								"support only single-cpu, "
								"single-metal, and single-hip "
								"(got ") +
						                exec_mode_name(chosen) + ")");
						return -EINVAL;
					}
					if (!pb) {
						set_err(err, "failed to create Parakeet backend");
						return -ENOMEM;
					}
					src = pb->init(*sstore, scfg.parakeet, err);
					if (src != 0)
						return src;
					auto peng = std::make_unique<ParakeetEngine>();
					src = peng->init(std::move(pb), scfg.parakeet, err);
					if (src != 0)
						return src;
					stt_engine_ = std::move(peng);

					ollama_show->details =
						ollama_details(opts_.engine.model_path, "parakeet");
					ollama_show->model_info["general.architecture"] =
						"parakeet";
					ollama_show->model_info["parakeet.context_length"] =
						static_cast<int64_t>(scfg.parakeet.pos_emb_max_len);
					ollama_show->model_info["parakeet.embedding_length"] =
						static_cast<int64_t>(scfg.parakeet.d_model);
					ollama_show->model_info["parakeet.block_count"] =
						static_cast<int64_t>(scfg.parakeet.n_layers);
					ollama_show->model_info["parakeet.attention.head_count"] =
						static_cast<int64_t>(scfg.parakeet.n_heads);
					meta.context_length = scfg.parakeet.pos_emb_max_len;
					meta.max_model_len = scfg.parakeet.pos_emb_max_len;
					meta.architecture = "parakeet";
				} else {
					std::unique_ptr<WhisperBackend> wb;
					if (chosen == ExecMode::SingleCpu) {
						wb = create_cpu_whisper_backend();
					} else if (chosen == ExecMode::SingleMetal) {
						wb = create_metal_whisper_backend();
					} else if (chosen == ExecMode::SingleHip) {
						wb = create_hip_whisper_backend();
					} else {
						set_err(err,
						        std::string("Whisper speech-to-text models "
						                    "support only single-cpu, "
						                    "single-metal, and single-hip "
						                    "(got ") +
						                exec_mode_name(chosen) + ")");
						return -EINVAL;
					}
					if (!wb) {
						set_err(err, "failed to create Whisper backend");
						return -ENOMEM;
					}
					src = wb->init(*sstore, scfg.whisper, err);
					if (src != 0)
						return src;
					auto weng = std::make_unique<WhisperEngine>();
					src = weng->init(std::move(wb), scfg.whisper,
					                 std::move(wtok), err);
					if (src != 0)
						return src;
					stt_engine_ = std::move(weng);

					ollama_show->details =
						ollama_details(opts_.engine.model_path, "whisper");
					ollama_show->model_info["general.architecture"] = "whisper";
					ollama_show->model_info["whisper.context_length"] =
						static_cast<int64_t>(
							scfg.whisper.max_target_positions);
					ollama_show->model_info["whisper.embedding_length"] =
						static_cast<int64_t>(scfg.whisper.d_model);
					const uint32_t total_layers = scfg.whisper.encoder_layers +
					                              scfg.whisper.decoder_layers;
					ollama_show->model_info["whisper.block_count"] =
						static_cast<int64_t>(total_layers);
					ollama_show->model_info["whisper.attention.head_count"] =
						static_cast<int64_t>(
							scfg.whisper.decoder_attention_heads);
					meta.context_length = scfg.whisper.max_target_positions;
					meta.max_model_len = scfg.whisper.max_target_positions;
					meta.architecture = "whisper";
				}

				resolved_mode_.store(chosen, std::memory_order_release);
				{
					std::lock_guard<std::mutex> lk(phase_mu_);
					resolved_fit_reason_ = std::move(fit_reason);
					resolved_chat_template_source_.clear();
					resolved_tool_call_parser_.clear();
					cached_ollama_show_ = std::move(ollama_show);
				}
				{
					std::lock_guard<std::mutex> mlk(meta_mu_);
					model_meta_ = std::move(meta);
				}
				zero_copy_.store(false, std::memory_order_release);
				vision_capable_.store(false, std::memory_order_release);
				audio_vlm_capable_.store(false, std::memory_order_release);
				audio_capable_.store(true, std::memory_order_release);
				tts_capable_.store(false, std::memory_order_release);
				return 0;
			}
			if (probe_store->parse_model_config(probe_cfg, &perr) == 0) {
				if (tts_apply_arch_override(opts_.engine.tts_arch, probe_cfg,
				                            opts_.engine.model_path,
				                            opts_.engine.snac_model_path, err) != 0)
					return -EINVAL;
			}
			if (probe_cfg.is_tts()) {
				auto publish_tts_meta = [&](const std::string &arch_str,
				                            uint32_t ctx_len, uint32_t embed_len,
				                            uint32_t block_count,
				                            uint32_t head_count,
				                            uint32_t kv_head_count,
				                            std::vector<std::string> voices,
				                            std::string fit_reason,
				                            bool zero_copy) {
					std::sort(voices.begin(), voices.end());
					auto ollama_show = std::make_shared<OllamaShowInfo>();
					ollama_show->modelfile =
						"# Modelfile served by cinder\nFROM " +
						model_alias_ + "\n";
					ollama_show->details =
						ollama_details(opts_.engine.model_path, arch_str);
					ollama_show->model_info["general.architecture"] = arch_str;
					ollama_show->model_info[arch_str + ".context_length"] =
						static_cast<int64_t>(ctx_len);
					ollama_show->model_info[arch_str + ".embedding_length"] =
						static_cast<int64_t>(embed_len);
					ollama_show->model_info[arch_str + ".block_count"] =
						static_cast<int64_t>(block_count);
					ollama_show
						->model_info[arch_str + ".attention.head_count"] =
						static_cast<int64_t>(head_count);
					if (kv_head_count > 0u) {
						ollama_show
							->model_info[arch_str +
						                     ".attention.head_count_kv"] =
							static_cast<int64_t>(kv_head_count);
					}
					ollama_show->capabilities.push_back("audio_speech");
					ollama_show->capabilities.push_back("tts");
					ollama_show->capabilities.push_back("voices");
					JsonValue varr = JsonValue::make_array();
					for (const std::string &v : voices)
						varr.push_back(v);
					ollama_show->model_info[arch_str + ".voices"] = varr;
					ollama_show->model_info["tts.voices"] = std::move(varr);
					{
						std::lock_guard<std::mutex> lk(phase_mu_);
						resolved_fit_reason_ = std::move(fit_reason);
						resolved_chat_template_source_.clear();
						resolved_tool_call_parser_.clear();
						cached_ollama_show_ = std::move(ollama_show);
					}
					{
						ModelMetadata meta;
						meta.valid = true;
						meta.context_length = ctx_len;
						meta.max_model_len = ctx_len;
						meta.architecture = arch_str;
						meta.task =
							model_task_name(ModelTask::TextToSpeech);
						meta.reasoning = false;
						meta.voices = std::move(voices);
						std::lock_guard<std::mutex> mlk(meta_mu_);
						model_meta_ = std::move(meta);
					}
					zero_copy_.store(zero_copy, std::memory_order_release);
					vision_capable_.store(false, std::memory_order_release);
					audio_vlm_capable_.store(false, std::memory_order_release);
					audio_capable_.store(false, std::memory_order_release);
					tts_capable_.store(true, std::memory_order_release);
				};

				if (probe_cfg.arch == ArchKind::OrpheusTts) {
					std::string snac_path;
					int src = snac_resolve_model_path(
						opts_.engine.snac_model_path,
						probe_cfg.orpheus.model_dir, snac_path, err);
					if (src != 0)
						return src;
					int rc = engine_.init(opts_.engine, err);
					if (rc != 0)
						return rc;
					const ExecMode chosen = engine_.options().mode;
					std::unique_ptr<SnacDecoderBackend> snac;
					if (chosen == ExecMode::SingleCpu) {
						snac = create_cpu_snac_decoder_backend();
					} else if (chosen == ExecMode::SingleHip) {
						snac = create_hip_snac_decoder_backend();
					} else {
						snac = create_metal_snac_decoder_backend();
					}
					if (!snac) {
						engine_.shutdown();
						set_err(err, "failed to create SNAC 24 kHz decoder "
						             "backend");
						return -ENOMEM;
					}
					src = snac->init(snac_path, err);
					if (src != 0) {
						engine_.shutdown();
						return src;
					}
					OrpheusTtsConfig ocfg = probe_cfg.orpheus;
					ocfg.snac_model_path = snac_path;
					auto oeng = std::make_unique<OrpheusTtsEngine>();
					const int orc =
						oeng->init(&engine_, ocfg, std::move(snac), err);
					if (orc != 0) {
						engine_.shutdown();
						return orc;
					}
					tts_engine_ = std::move(oeng);
					resolved_mode_.store(chosen, std::memory_order_release);
					publish_tts_meta(
						"orpheus_tts", engine_.options().context_len,
						engine_.config().d_model, engine_.config().n_layers,
						engine_.config().n_heads,
						engine_.config().n_kv_heads,
						tts_engine_->supported_voices(),
						engine_.fit_reason(), engine_.is_zero_copy());
					return 0;
				}

				std::unique_ptr<ModelStore> tstore;
				int trc = open_model_store(opts_.engine.model_path, tstore, err);
				if (trc != 0 || !tstore)
					return trc != 0 ? trc : -EIO;
				ModelConfig tcfg{};
				trc = tstore->parse_model_config(tcfg, err);
				if (trc != 0)
					return trc;

				if (probe_cfg.arch == ArchKind::Kokoro) {
					if (tcfg.kokoro.model_dir.empty())
						tcfg.kokoro.model_dir = opts_.engine.model_path;
					ExecMode chosen = opts_.engine.mode;
					std::string fit_reason;
					trc = resolve_single_device_tts_mode(
						*tstore, tcfg, opts_.engine, "Kokoro-82M", chosen,
						fit_reason, err);
					if (trc != 0)
						return trc;
					std::unique_ptr<KokoroBackend> kb;
					if (chosen == ExecMode::SingleCpu) {
						kb = create_cpu_kokoro_backend();
					} else if (chosen == ExecMode::SingleMetal) {
						kb = create_metal_kokoro_backend();
					} else if (chosen == ExecMode::SingleHip) {
						kb = create_hip_kokoro_backend();
					} else {
						set_err(err,
						        std::string("Kokoro-82M text-to-speech "
						                    "models support only "
						                    "single-cpu, single-metal, and "
						                    "single-hip (got ") +
						                exec_mode_name(chosen) + ")");
						return -EINVAL;
					}
					if (!kb) {
						set_err(err, "failed to create Kokoro-82M backend");
						return -ENOMEM;
					}
					auto keng = std::make_unique<KokoroTtsEngine>();
					trc = keng->init(*tstore, tcfg.kokoro, std::move(kb), err);
					if (trc != 0)
						return trc;
					tts_engine_ = std::move(keng);
					resolved_mode_.store(chosen, std::memory_order_release);
					publish_tts_meta("kokoro",
					                 tcfg.kokoro.plbert.max_position_embeddings,
					                 tcfg.kokoro.hidden_dim,
					                 tcfg.kokoro.plbert.num_hidden_layers,
					                 tcfg.kokoro.plbert.num_attention_heads, 0u,
					                 tts_engine_->supported_voices(),
					                 std::move(fit_reason), false);
					return 0;
				}

				/* ArchKind::Qwen3Tts */
				Tokenizer ttok;
				trc = tstore->load_tokenizer(ttok, err);
				if (trc != 0)
					return trc;
				ExecMode chosen = opts_.engine.mode;
				std::string fit_reason;
				trc = resolve_single_device_tts_mode(*tstore, tcfg, opts_.engine,
				                                     "Qwen3-TTS", chosen,
				                                     fit_reason, err);
				if (trc != 0)
					return trc;
				std::unique_ptr<TtsBackend> tb;
				if (chosen == ExecMode::SingleCpu) {
					tb = create_cpu_tts_backend();
				} else if (chosen == ExecMode::SingleMetal) {
					tb = create_metal_tts_backend();
				} else if (chosen == ExecMode::SingleHip) {
					tb = create_hip_tts_backend();
				} else {
					set_err(err, std::string("Qwen3-TTS text-to-speech models "
					                         "support only "
					                         "single-cpu, single-metal, and "
					                         "single-hip (got ") +
					                     exec_mode_name(chosen) + ")");
					return -EINVAL;
				}
				if (!tb) {
					set_err(err, "failed to create Qwen3-TTS backend");
					return -ENOMEM;
				}
				auto teng = std::make_unique<Qwen3TtsEngine>();
				trc = teng->init(*tstore, tcfg.tts, std::move(ttok), std::move(tb),
				                 err);
				if (trc != 0)
					return trc;
				tts_engine_ = std::move(teng);
				resolved_mode_.store(chosen, std::memory_order_release);
				const uint32_t total_layers =
					tcfg.tts.num_hidden_layers + tcfg.tts.cp_num_hidden_layers;
				publish_tts_meta("qwen3_tts", tcfg.tts.max_position_embeddings,
				                 tcfg.tts.hidden_size, total_layers,
				                 tcfg.tts.num_attention_heads, 0u,
				                 tts_engine_->supported_voices(),
				                 std::move(fit_reason), false);
				return 0;
			}
		}
	}

	int rc = engine_.init(opts_.engine, err);
	if (rc == 0 && !stop_requested_.load(std::memory_order_acquire) && scope_server_) {
		std::string scope_err;
		auto runner = [this](std::function<int(DualGpuEngine &, std::string *)> fn,
		                     std::atomic<bool> *cf, std::string *rerr) -> int {
			/* Scope counterfactual lookup runs multi-pass scoring over full traces;
			 * leave it unarmed so long traces do not trigger false watchdog trips. */
			return run_exclusive_engine_task(std::move(fn), cf, rerr,
			                                 /*arm_watchdog=*/false);
		};
		auto        lease_runner = [this](const std::string &pause_reason,
						  std::function<int(DualGpuEngine &, std::string *)> fn,
						  std::atomic<bool> *cf,
						  std::string *rerr) -> int {
			return run_exclusive_lease_task(pause_reason, std::move(fn), cf, rerr);
		};
		auto        gen_runner = [this](const GenerateRequest &req,
						std::string &text_out,
						std::string *rerr) -> int {
			return run_internal_generate(req, text_out, rerr);
		};
		int src = scope_server_->bind_engine(&engine_, model_alias_, opts_.scope_dir,
						     &scope_err, std::move(runner),
						     std::move(lease_runner), std::move(gen_runner));
		if (src != 0 && !(src == -ECANCELED && stop_requested_.load(std::memory_order_acquire))) {
			std::fprintf(stderr, "cinder-serve: scope bind warning (%d): %s\n",
				     src, scope_err.c_str());
		}
	}
	if (rc == 0) {
		resolved_mode_.store(engine_.options().mode, std::memory_order_release);
		const ResolvedToolFormat rtf = resolve_tool_call_format(
			opts_.tool_call_parser, engine_.tokenizer().chat_template(),
			engine_.tokenizer(), engine_.config().arch);
		auto ollama_show = build_ollama_show_info(rtf.format != ToolCallFormat::None);
		std::lock_guard<std::mutex> lk(phase_mu_);
		resolved_fit_reason_           = engine_.fit_reason();
		resolved_chat_template_source_ = chat_template_source_name(engine_.tokenizer().chat_template_source());
		resolved_tool_call_parser_     = tool_call_format_name(rtf.format);
		cached_ollama_show_ = std::move(ollama_show);
	}
	if (rc == 0) {
		/* Kept across Phase::Dormant: /v1/models still describes the model while its memory is released. */
		ModelMetadata meta;
		meta.valid = true;
		meta.context_length = engine_.options().context_len;
		meta.max_model_len = engine_.config().max_seq_len;
		meta.architecture = engine_.config().arch_name.empty()
		                            ? fit_arch_name(engine_.config().arch)
		                            : engine_.config().arch_name;
		meta.task = model_task_name(engine_.model_task());
		meta.reasoning = reasoning_enabled_for_model();
		live_lora_names_.clear();
		live_lora_names_.reserve(opts_.engine.loras.size());
		size_t unnamed_idx = 0u;
		for (const LoraSpec &sp : opts_.engine.loras) {
			live_lora_names_.push_back(
				sp.name.empty() ? ("__default_" + std::to_string(unnamed_idx++))
						: sp.name);
		}
		std::vector<LoadedLoraInfo> loras_snap = engine_.list_loras();
		std::lock_guard<std::mutex> mlk(meta_mu_);
		model_meta_ = std::move(meta);
		cached_loras_ = std::move(loras_snap);
	}
	zero_copy_.store(rc == 0 && engine_.is_zero_copy(), std::memory_order_release);
	if (rc == 0) {
		vision_capable_.store(engine_.has_vision(), std::memory_order_release);
		audio_vlm_capable_.store(engine_.has_audio_vlm(), std::memory_order_release);
	}
	return rc;
}

/* Publishes the outcome of a load: Ready, or Failed (Stopping when a stop was requested meanwhile). */
void CinderServer::finish_engine_load(int rc, const std::string &err)
{
	std::lock_guard<std::mutex> lk(queue_mu_);
	reloading_.store(false, std::memory_order_release);
	if (rc == 0 && !stop_requested_.load(std::memory_order_acquire)) {
		set_phase_locked(Phase::Ready);
		return;
	}
	{
		std::lock_guard<std::mutex> plk(phase_mu_);
		init_error_ = err.empty() ? "engine init failed" : err;
	}
	set_phase_locked(Phase::Failed);
}

/* Worker thread: Unloading -> Dormant. Frees every Metal / HIP / DART allocation the engine holds. */
void CinderServer::unload_engine_to_dormant()
{
	if (scope_server_)
		scope_server_->unbind_and_flush();
	stt_engine_.reset();
	tts_engine_.reset();
	engine_.shutdown();
	zero_copy_.store(false, std::memory_order_release);
	{
		/* The trie and thinking IDs belong to this model's tokenizer; the reload rebuilds them on first use. */
		std::lock_guard<std::mutex> lk(trie_mu_);
		token_trie_.reset();
		thinking_ids_.reset();
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		++unloads_completed_;
		set_phase_locked(Phase::Dormant);
	}
	std::fprintf(stderr, "[cinder-serve] entered dormant state (memory released)\n");
}

/*
 * Worker thread, Dormant: sleeps until a request asks for the engine, then reloads it. Returns true once the engine is
 * Ready again, false when the server is stopping or the reload failed (the phase is then Failed).
 */
bool CinderServer::wake_engine()
{
	{
		std::unique_lock<std::mutex> lk(queue_mu_);
		queue_cv_.wait(lk, [&]() { return stop_requested_.load(std::memory_order_acquire) || wake_requested_; });
		if (stop_requested_.load(std::memory_order_acquire))
			return false;
		wake_requested_ = false;
		if (idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle)
			idle_override_mode_ = IdleOverrideMode::Default;
		reloading_.store(true, std::memory_order_release);
		set_phase_locked(Phase::Loading);
	}
	std::fprintf(stderr, "[cinder-serve] waking from dormant state (reloading model)\n");
	std::string err;
	const int   rc = init_engine_and_scope(&err);
	if (rc == 0)
		touch_activity(); /* the idle clock restarts once the model is back, not when the wake began */
	finish_engine_load(rc, err);
	if (rc != 0) {
		std::fprintf(stderr, "[cinder-serve] model reload failed: %s\n", err.c_str());
		return false;
	}
	return !stop_requested_.load(std::memory_order_acquire);
}

void CinderServer::worker_loop()
{
	std::string err;
	const int   rc = init_engine_and_scope(&err);
	if (rc == 0)
		touch_activity(); /* the idle clock starts when the model is ready, not when it began loading */
	finish_engine_load(rc, err);
	if (rc != 0)
		return;

	static constexpr size_t kMaxPendingTokens = 4096u;
	auto make_queued_on_token =
		[this](const std::shared_ptr<PendingJob> &job) -> TokenCallback {
		return [this, job](int32_t tok_id, const std::string &piece) {
			gpu_watchdog_.heartbeat();
			if (job->cancel_flag.load(std::memory_order_relaxed) ||
			    (job->req.cancel_flag && job->req.cancel_flag->load(std::memory_order_relaxed)))
				return;
			{
				std::lock_guard<std::mutex> jlk(job->mu);
				/* A request with logprobs queues up to two entries (logprob + text) per token. */
				const size_t cap = job->req.include_logprobs ? 2u * kMaxPendingTokens : kMaxPendingTokens;
				if (job->token_queue.size() >= cap) {
					job->cancel_flag.store(true, std::memory_order_relaxed);
				} else {
					QueuedToken qt;
					qt.id    = tok_id;
					qt.piece = piece;
					job->token_queue.push_back(std::move(qt));
				}
			}
			job->notify_waiters();
		};
	};
	/* Logprob entries ride the same ordered queue so the HTTP thread sees each one before its text. */
	auto make_queued_on_logprob = [](const std::shared_ptr<PendingJob> &job) -> TokenLogprobCallback {
		return [job](int32_t tok_id, const TokenLogprob &lp) {
			if (job->cancel_flag.load(std::memory_order_relaxed) ||
			    (job->req.cancel_flag && job->req.cancel_flag->load(std::memory_order_relaxed)))
				return;
			{
				std::lock_guard<std::mutex> jlk(job->mu);
				if (job->token_queue.size() >= 2u * kMaxPendingTokens) {
					job->cancel_flag.store(true, std::memory_order_relaxed);
				} else {
					QueuedToken qt;
					qt.id         = tok_id;
					qt.is_logprob = true;
					qt.logprob    = lp;
					job->token_queue.push_back(std::move(qt));
				}
			}
			job->notify_waiters();
		};
	};

	const auto is_dedicated_audio = [&]() -> bool {
		return audio_capable_.load(std::memory_order_acquire) ||
		       tts_capable_.load(std::memory_order_acquire);
	};
	uint32_t max_slots =
		is_dedicated_audio() ? 1u : std::max<uint32_t>(1u, engine_.max_batch_slots());
	bool more_work = false;
	bool generation_turn = false; /* an embedding just ran: admit waiting generation before the next one */
	uint32_t aux_rr = 0u; /* round-robin across embed_queue_, rerank_queue_, exclusive_queue_ */
	for (;;) {
		const bool is_audio = audio_capable_.load(std::memory_order_acquire);
		const bool is_tts = tts_capable_.load(std::memory_order_acquire);
		const bool is_dedicated = is_audio || is_tts;
		std::deque<std::shared_ptr<PendingJob>> newly_queued;
		std::deque<std::shared_ptr<PendingJob>> cancelled_queued;
		std::deque<std::shared_ptr<EmbedJob>> cancelled_embeds;
		std::shared_ptr<EmbedJob> embed_job;
		std::deque<std::shared_ptr<RerankJob>> cancelled_reranks;
		std::shared_ptr<RerankJob> rerank_job;
		std::deque<std::shared_ptr<AudioJob>> cancelled_audio;
		std::shared_ptr<AudioJob> audio_job;
		std::deque<std::shared_ptr<TtsJob>> cancelled_tts;
		std::shared_ptr<TtsJob> tts_job;
		std::deque<std::shared_ptr<ExclusiveTask>> cancelled_exclusive;
		std::shared_ptr<ExclusiveTask>             exclusive_task;
		bool exclusive_is_lease = false;
		bool has_external_waiters = false;
		bool release_engine = false;
		const BatchRuntimeStatus bstat =
			is_dedicated ? BatchRuntimeStatus{} : engine_.batch_status();
		const uint32_t cur_active = bstat.active_slots;
		const bool engine_idle = !more_work && cur_active == 0u && bstat.pending_slots == 0u;
		uint32_t free_slots = 0u;
		if (!is_dedicated && bstat.pending_slots == 0u && max_slots > cur_active)
			free_slots = max_slots - cur_active;
		{
			std::unique_lock<std::mutex> lk(queue_mu_);
			/* keep_alive: 0 asked for an unload that nothing blocks right now (a held lease or running scope job
			 * makes the worker poll instead of spinning). */
			const auto unload_due = [&]() {
				return phase_.load(std::memory_order_acquire) != Phase::Degraded &&
				       idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle &&
				       engine_idle && engine_leases_ == 0u &&
				       lease_waiters_ == 0u && !exclusive_lease_active_ &&
				       !(scope_server_ && scope_server_->has_active_job());
			};
			if (!more_work && queue_.empty() && embed_queue_.empty() &&
			    rerank_queue_.empty() && audio_queue_.empty() && tts_queue_.empty() &&
			    exclusive_queue_.empty() && !exclusive_lease_task_ &&
			    !release_requested_ && !unload_due() &&
			    !stop_requested_.load(std::memory_order_acquire)) {
				const auto woken = [&]() {
					return stop_requested_.load(std::memory_order_acquire) ||
					       !queue_.empty() || !embed_queue_.empty() ||
					       !rerank_queue_.empty() || !audio_queue_.empty() ||
					       !tts_queue_.empty() || !exclusive_queue_.empty() ||
					       exclusive_lease_task_ != nullptr ||
					       release_requested_ || unload_due();
				};
				int64_t limit_ns = 0;
				bool    timed    = false;
				switch (idle_override_mode_) {
				case IdleOverrideMode::DurationSec:
					limit_ns = static_cast<int64_t>(idle_override_sec_) * 1000000000ll;
					timed    = true;
					break;
				case IdleOverrideMode::Default:
					limit_ns = static_cast<int64_t>(opts_.idle_release_sec) * 1000000000ll;
					timed    = opts_.idle_release_sec > 0u;
					break;
				case IdleOverrideMode::UnloadWhenIdle: /* due now, but a lease still blocks it: poll */
					timed = true;
					break;
				case IdleOverrideMode::Indefinite:
					break;
				}
				/* A degraded server never unloads on idle; wait cleanly without periodic wakeups. */
				if (phase_.load(std::memory_order_acquire) == Phase::Degraded)
					timed = false;
				if (timed) {
					/* Wake when the idle limit is reached, and at least every 500 ms; once it is overdue (a
					 * request thread still holds the engine) check again every 100 ms. */
					const int64_t due_ns   = last_activity_ns_.load(std::memory_order_relaxed) + limit_ns - steady_now_ns();
					const int64_t nap_ns   = (due_ns > 0) ? std::min<int64_t>(due_ns, 500000000ll) : 100000000ll;
					(void)queue_cv_.wait_for(lk, std::chrono::nanoseconds(nap_ns), woken);
				} else {
					queue_cv_.wait(lk, woken);
				}
			}
			if (stop_requested_.load(std::memory_order_acquire)) {
				if (!is_dedicated)
					engine_.cancel_all_batch_requests();
				cancelled_queued.swap(queue_);
				cancelled_embeds.swap(embed_queue_);
				cancelled_reranks.swap(rerank_queue_);
				cancelled_audio.swap(audio_queue_);
				cancelled_tts.swap(tts_queue_);
				cancelled_exclusive.swap(exclusive_queue_);
				if (exclusive_lease_task_)
					cancelled_exclusive.push_back(std::move(exclusive_lease_task_));
			} else {
				/* Sweep cancelled jobs directly from queue_ so disconnected
				 * queued clients never stall holding sockets or queue slots. */
				auto it = queue_.begin();
				while (it != queue_.end()) {
					const auto &j = *it;
					if (j->req.cancel_flag &&
					    j->req.cancel_flag->load(std::memory_order_relaxed)) {
						cancelled_queued.push_back(j);
						it = queue_.erase(it);
					} else {
						++it;
					}
				}

				/* Same sweep for embedding requests whose client went away while they waited. */
				for (auto eit = embed_queue_.begin(); eit != embed_queue_.end();) {
					if ((*eit)->cancel_flag.load(std::memory_order_relaxed)) {
						cancelled_embeds.push_back(*eit);
						eit = embed_queue_.erase(eit);
					} else {
						++eit;
					}
				}
				for (auto rit = rerank_queue_.begin();
				     rit != rerank_queue_.end();) {
					if ((*rit)->cancel_flag.load(std::memory_order_relaxed)) {
						cancelled_reranks.push_back(*rit);
						rit = rerank_queue_.erase(rit);
					} else {
						++rit;
					}
				}
				for (auto ait = audio_queue_.begin(); ait != audio_queue_.end();) {
					if ((*ait)->cancel_flag.load(std::memory_order_relaxed)) {
						cancelled_audio.push_back(*ait);
						ait = audio_queue_.erase(ait);
					} else {
						++ait;
					}
				}
				if (is_audio && engine_idle && !audio_queue_.empty()) {
					audio_job = std::move(audio_queue_.front());
					audio_queue_.pop_front();
				}
				for (auto tit = tts_queue_.begin(); tit != tts_queue_.end();) {
					if ((*tit)->cancel_flag.load(std::memory_order_relaxed)) {
						cancelled_tts.push_back(*tit);
						tit = tts_queue_.erase(tit);
					} else {
						++tit;
					}
				}
				if (is_tts && engine_idle && !tts_queue_.empty()) {
					tts_job = std::move(tts_queue_.front());
					tts_queue_.pop_front();
				}
				for (auto xit = exclusive_queue_.begin(); xit != exclusive_queue_.end();) {
					if ((*xit)->cancel_flag &&
					    (*xit)->cancel_flag->load(std::memory_order_relaxed)) {
						cancelled_exclusive.push_back(*xit);
						xit = exclusive_queue_.erase(xit);
					} else {
						++xit;
					}
				}
				if (exclusive_lease_task_ && exclusive_lease_task_->cancel_flag &&
				    exclusive_lease_task_->cancel_flag->load(std::memory_order_relaxed)) {
					cancelled_exclusive.push_back(std::move(exclusive_lease_task_));
				}
				/* An exclusive lease drains queued generation/embedding/lookup rounds, then holds the engine. */
				if (exclusive_lease_task_ && queue_.empty() &&
				    embed_queue_.empty() && rerank_queue_.empty() &&
				    exclusive_queue_.empty()) {
					free_slots = 0u;
					if (engine_idle) {
						exclusive_task = std::move(exclusive_lease_task_);
						exclusive_is_lease = true;
					}
				} else if ((!embed_queue_.empty() || !rerank_queue_.empty() ||
				            !exclusive_queue_.empty()) &&
				           !generation_turn) {
					/* Embeddings and rerank batches need the engine to themselves: admit nothing new while
					 * one waits, and run it as soon as active generation slots drain. After each round the
					 * next turn belongs to generation, so chat requests cannot be starved. */
					free_slots = 0u;
					if (engine_idle) {
						for (uint32_t step = 0u; step < 3u; step++) {
							const uint32_t qidx = (aux_rr + step) % 3u;
							if (qidx == 0u && !embed_queue_.empty()) {
								embed_job = std::move(
									embed_queue_.front());
								embed_queue_.pop_front();
								aux_rr = 1u;
								break;
							}
							if (qidx == 1u && !rerank_queue_.empty()) {
								rerank_job = std::move(
									rerank_queue_.front());
								rerank_queue_.pop_front();
								aux_rr = 2u;
								break;
							}
							if (qidx == 2u &&
							    !exclusive_queue_.empty()) {
								exclusive_task = std::move(
									exclusive_queue_.front());
								exclusive_queue_.pop_front();
								aux_rr = 0u;
								break;
							}
						}
					}
				}
				/* Pop at most free_slots jobs so excess waiting requests stay
				 * in queue_, preserving --max-queue 503 backpressure and accurate
				 * queued_requests telemetry. */
				while (newly_queued.size() < free_slots && !queue_.empty()) {
					newly_queued.push_back(std::move(queue_.front()));
					queue_.pop_front();
				}
				has_external_waiters = !queue_.empty();
				release_engine = begin_engine_release_locked(
					engine_idle && newly_queued.empty() && !embed_job &&
					!rerank_job && !audio_job && !tts_job && !exclusive_task);
			}
		}

		fail_pending_jobs(cancelled_queued,
				  stop_requested_.load(std::memory_order_acquire)
					  ? "server shutting down"
					  : "request cancelled while queued");
		fail_pending_embed_jobs(cancelled_embeds,
					stop_requested_.load(std::memory_order_acquire)
						? "server shutting down"
						: "request cancelled while queued");
		fail_pending_rerank_jobs(cancelled_reranks,
		                         stop_requested_.load(std::memory_order_acquire)
		                                 ? "server shutting down"
		                                 : "request cancelled while queued");
		const char *audio_cancel_msg = "request cancelled while queued";
		if (stop_requested_.load(std::memory_order_acquire))
			audio_cancel_msg = "server shutting down";
		fail_pending_audio_jobs(cancelled_audio, audio_cancel_msg);
		fail_pending_tts_jobs(cancelled_tts, audio_cancel_msg);
		fail_pending_exclusive_tasks(cancelled_exclusive,
					     stop_requested_.load(std::memory_order_acquire)
						     ? "server shutting down"
						     : "task cancelled while queued");
		if (audio_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "audio");
				run_audio_job(audio_job);
			}
			touch_activity();
			continue;
		}
		if (tts_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "tts");
				run_tts_job(tts_job);
			}
			touch_activity();
			continue;
		}
		if (embed_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "embed");
				run_embed_job(embed_job);
			}
			touch_activity();
			generation_turn = true;
			continue;
		}
		if (rerank_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "rerank");
				run_rerank_job(rerank_job);
			}
			touch_activity();
			generation_turn = true;
			continue;
		}
		if (exclusive_task) {
			if (exclusive_is_lease || !exclusive_task->arm_watchdog) {
				/* Background scope lease jobs and multi-pass scope lookups legitimately run
				 * outside step_batch without per-token heartbeats; leave them unarmed so they
				 * are not falsely treated as a wedged inference dispatch. */
				execute_exclusive_task(exclusive_task);
			} else {
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "exclusive");
				execute_exclusive_task(exclusive_task);
			}
			touch_activity();
			generation_turn = true;
			continue;
		}
		generation_turn = false;

		if (release_engine) {
			/* Idle for long enough, or asked to: free the engine's memory and sleep until a request needs it. */
			unload_engine_to_dormant();
			if (!wake_engine())
				break;
			max_slots = is_dedicated_audio()
			                    ? 1u
			                    : std::max<uint32_t>(1u, engine_.max_batch_slots());
			continue;
		}

		uint32_t submitted = 0u;
		for (auto &job : newly_queued) {
			requests_total_.fetch_add(1u, std::memory_order_relaxed);
			if (job->req.constraint)
				constrained_requests_total_.fetch_add(1u, std::memory_order_relaxed);
			const auto t0 = std::chrono::steady_clock::now();
			BatchSubmitItem bitem{};
			/* Raw pixels are only read by the scheduler; hand them over instead of copying. */
			std::vector<DecodedImage> job_images = std::move(job->req.images);
			bitem.req        = job->req;
			bitem.req.images = std::move(job_images);
			bitem.on_token = make_queued_on_token(job);
			if (job->req.include_logprobs)
				bitem.on_logprob = make_queued_on_logprob(job);
			bitem.on_scope_prefill = job->on_scope_prefill;
			bitem.on_scope_token   = job->on_scope_token;
			bitem.on_prefill_progress = [this, job](uint32_t processed, uint32_t total,
			                                        uint32_t cached) {
				gpu_watchdog_
					.heartbeat(); /* every prefill chunk proves the GPU is still making progress */
				if (total == 0u || !job->on_prefill)
					return;
				{
					std::lock_guard<std::mutex> jlk(job->mu);
					job->prefill_queue.push_back(
						{processed, total, cached,
					         std::chrono::steady_clock::now()});
				}
				job->notify_waiters();
			};
			bitem.on_done  = [this, job, t0](int jrc,
							 const RunStats &st,
							 const std::string &jerr) {
				const auto t1 = std::chrono::steady_clock::now();
				const uint64_t dur_us = static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
				record_job_metrics(st, dur_us);
				/* Refresh active_requests_ before releasing the client so an
				 * immediate /v1/status or /metrics poll does not see a stale count. */
				active_requests_.store(engine_.batch_status().active_slots,
				                       std::memory_order_release);
				{
					std::lock_guard<std::mutex> jlk(job->mu);
					job->stats = st;
					job->rc    = jrc;
					job->err   = jerr;
					job->done  = true;
				}
				job->notify_waiters();
			};
			int src = 0;
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "submit_batch");
				src = engine_.submit_batch_request(std::move(bitem));
			}
			if (src != 0) {
				{
					std::lock_guard<std::mutex> jlk(job->mu);
					job->rc   = src;
					job->err  = "failed to submit batch request";
					job->done = true;
				}
				job->notify_waiters();
			} else {
				submitted++;
				more_work = true;
			}
		}

		if (more_work) {
			active_requests_.store(
				std::min<uint64_t>(max_slots, static_cast<uint64_t>(cur_active) + submitted),
				std::memory_order_relaxed);
			std::string berr;
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "step_batch");
				more_work = engine_.step_batch(&berr, has_external_waiters);
			}
			active_requests_.store(engine_.batch_status().active_slots,
					       std::memory_order_relaxed);
			touch_activity();
		} else if (stop_requested_.load(std::memory_order_acquire)) {
			break;
		}
	}
	active_requests_.store(0u, std::memory_order_relaxed);
}

void CinderServer::accept_loop()
{
	while (!stop_requested_.load(std::memory_order_acquire)) {
		struct pollfd pfds[2]{};
		pfds[0].fd = listen_sock_.fd;
		pfds[0].events = POLLIN;
		pfds[1].fd     = wake_pipe_[0];
		pfds[1].events = POLLIN;

		int rc = ::poll(pfds, 2, -1);
		if (rc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pfds[1].revents & POLLIN) {
			char drain[32];
			(void)::read(wake_pipe_[0], drain, sizeof(drain));
			if (stop_requested_.load(std::memory_order_acquire))
				break;
		}
		if (pfds[0].revents & POLLIN) {
			int cfd = ::accept(listen_sock_.fd, nullptr, nullptr);
			if (cfd < 0)
				continue;
			(void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
			int one = 1;
			(void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
			if (!listen_sock_.is_unix) {
				int nodelay = 1;
				(void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay,
				                 sizeof(nodelay));
			}
			struct timeval tv{};
			tv.tv_sec = 30;
			(void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
			(void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

			bool admitted = false;
			{
				std::lock_guard<std::mutex> lk(conn_mu_);
				if (!stop_requested_.load(std::memory_order_acquire) &&
				    active_conns_ < max_conns_) {
					active_conns_++;
					active_fds_.insert(cfd);
					admitted = true;
				}
			}
			if (!admitted) {
				send_json_error(cfd, 503, "too many concurrent connections", "service_unavailable");
				::close(cfd);
				continue;
			}

			try {
				std::thread([this, cfd]() {
					struct ConnGuard {
						CinderServer *self;
						int fd;
						~ConnGuard()
						{
							{
								std::lock_guard<std::mutex> lk(self->conn_mu_);
								self->active_fds_.erase(fd);
								::close(fd);
								self->active_conns_--;
							}
							self->conn_cv_.notify_all();
						}
					} guard{this, cfd};
					try {
						handle_connection(cfd);
					} catch (...) {
						/* Prevent uncaught client-induced exceptions (e.g. bad_alloc) from terminating daemon. */
					}
				}).detach();
			} catch (...) {
				{
					std::lock_guard<std::mutex> lk(conn_mu_);
					active_fds_.erase(cfd);
					active_conns_--;
				}
				conn_cv_.notify_all();
				send_json_error(cfd, 503, "unable to spawn connection handler", "service_unavailable");
				::close(cfd);
			}
		}
	}
}

bool CinderServer::reasoning_enabled_for_model() const
{
	if (opts_.reasoning_format == ReasoningFormat::None)
		return false;
	if (opts_.reasoning_format == ReasoningFormat::DeepSeek)
		return true;
	ArchKind a = engine_.config().arch;
	return a == ArchKind::Qwen3 || a == ArchKind::Qwen35 ||
	       a == ArchKind::Qwen35Moe || a == ArchKind::Qwen4Exp;
}

std::string CinderServer::format_health_json(int &http_code) const
{
	Phase p = phase_.load(std::memory_order_acquire);
	JsonValue root = JsonValue::make_object();
	root["model"] = model_alias_;
	root["mode"]  = exec_mode_name(resolved_mode_.load(std::memory_order_acquire));
	if (p == Phase::Ready) {
		http_code         = 200;
		root["status"]    = "ok";
		root["zero_copy"] = zero_copy_.load(std::memory_order_acquire);
	} else if (p == Phase::Dormant) {
		/* Memory released, but the next request reloads the model: the server is still serving. */
		http_code      = 200;
		root["status"] = "dormant";
	} else if (p == Phase::Loading) {
		http_code      = 503;
		root["status"] = "loading";
	} else if (p == Phase::Unloading) {
		http_code      = 503;
		root["status"] = "unloading";
	} else if (p == Phase::Degraded) {
		http_code = 503;
		root["status"] = phase_name(p);
		std::lock_guard<std::mutex> lk(phase_mu_);
		root["error"] = degraded_error_;
	} else if (p == Phase::Failed) {
		http_code      = 500;
		root["status"] = "error";
		std::lock_guard<std::mutex> lk(phase_mu_);
		root["error"]  = init_error_;
	} else {
		http_code      = 503;
		root["status"] = "stopping";
	}
	return json_stringify(root);
}

/* True while a request for the model can be served: resident, or released and reloading on demand. */
bool CinderServer::model_listed() const
{
	const Phase p = phase_.load(std::memory_order_acquire);
	return p == Phase::Ready || p == Phase::Dormant || p == Phase::Unloading ||
	       (p == Phase::Loading && reloading_.load(std::memory_order_acquire));
}

/* vision / vision_arch / vision_device / vision_memory_mb; engine == nullptr (not resident): no vision. */
static void add_vision_fields(JsonValue &obj, const DualGpuEngine *engine)
{
	const bool vision = engine && engine->has_vision();
	const bool audio_vlm = engine && engine->has_audio_vlm();
	obj["vision"]        = vision;
	obj["video"] = vision;
	obj["audio_vlm"] = audio_vlm;
	if (audio_vlm)
		obj["audio"] = true;
	obj["vision_arch"]   = std::string(vision ? vision_arch_name(engine->vision_config().arch) : "none");
	obj["vision_device"] = vision ? engine->vision_device_name() : std::string();
	obj["vision_memory_mb"] = vision ? static_cast<double>(engine->vision_memory_bytes()) / (1024.0 * 1024.0) : 0.0;
	obj["audio_vlm_arch"] = std::string(
		audio_vlm ? audio_vlm_arch_name(engine->audio_vlm_config().arch) : "none");
	obj["audio_vlm_device"] = audio_vlm ? engine->audio_vlm_device_name() : std::string();
	obj["audio_vlm_memory_mb"] =
		audio_vlm
			? static_cast<double>(engine->audio_vlm_memory_bytes()) / (1024.0 * 1024.0)
			: 0.0;
}

std::string CinderServer::format_models_json() const
{
	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	JsonValue data = JsonValue::make_array();
	if (model_listed()) {
		JsonValue m = JsonValue::make_object();
		m["id"]       = model_alias_;
		m["object"]   = "model";
		m["created"]  = static_cast<int64_t>(std::time(nullptr));
		m["owned_by"] = "cinder";
		{
			std::lock_guard<std::mutex> lk(meta_mu_);
			if (model_meta_.valid) {
				m["context_length"] =
					static_cast<int64_t>(model_meta_.context_length);
				m["max_model_len"] =
					static_cast<int64_t>(model_meta_.max_model_len);
				m["architecture"] = model_meta_.architecture;
				m["reasoning"] = model_meta_.reasoning;
				m["task"] = model_meta_.task;
				if (!model_meta_.voices.empty()) {
					JsonValue varr = JsonValue::make_array();
					for (const std::string &v : model_meta_.voices)
						varr.push_back(v);
					m["voices"] = std::move(varr);
				}
			}
		}
		data.push_back(std::move(m));
	}
	root["data"] = std::move(data);
	return json_stringify(root);
}

std::string CinderServer::format_status_json(bool engine_resident) const
{
	const Phase p = phase_.load(std::memory_order_acquire);
	/* A dormant model stays registered: its next request reloads it. */
	const char *reg = (p == Phase::Ready || p == Phase::Dormant || p == Phase::Unloading) ? "ready" :
			  (p == Phase::Loading) ? "loading" :
			  (p == Phase::Stopping) ? "stopping" : "failed";
	uint64_t active = active_requests_.load(std::memory_order_acquire);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		queued = queue_.size() + embed_queue_.size() + rerank_queue_.size() +
		         audio_queue_.size() + tts_queue_.size() + exclusive_queue_.size() +
		         (exclusive_lease_task_ ? 1u : 0u);
	}

	const bool is_audio = audio_capable_.load(std::memory_order_acquire);
	const bool is_tts = tts_capable_.load(std::memory_order_acquire);
	const bool is_dedicated = is_audio || is_tts;
	PrefixCacheStats pcs{};
	BatchRuntimeStatus bs{};
	KvPoolRuntimeStats kvs{};
	KvSwapStats sws{};
	MoeCacheStats mcs{};
	LayerSplitPipeStats lsp{};
	mcs.cold_tier = opts_.engine.moe_cold_tier;
	bs.max_slots = is_dedicated ? 1u : opts_.engine.max_batch_size;
	kvs.pool.kv_type_k = opts_.engine.kv_type_k;
	kvs.pool.kv_type_v = opts_.engine.kv_type_v;
	if (engine_resident && !is_dedicated) {
		pcs = engine_.prefix_cache_stats();
		bs  = engine_.batch_status();
		kvs = engine_.kv_pool_stats();
		sws = engine_.kv_swap_stats();
		mcs = engine_.moe_cache_stats();
		lsp = engine_.layer_split_pipe_stats();
		if (bs.max_slots <= 1u) {
			/* The in-flight count is fresher than the engine gauge. spec_mode_active stays the engine's own flag:
			 * an embedding, or a request with penalties / logprobs, never decodes speculatively. */
			bs.active_slots = static_cast<uint32_t>(active);
		} else {
			queued += bs.pending_slots;
		}
	}
	const char *ph = (p != Phase::Ready)                      ? phase_name(p)
	                 : (active > 0u || bs.pending_slots > 0u) ? "active"
	                                                          : "idle";

	const GpuWatchdogStatus wd = gpu_watchdog_.status();
	JsonValue st = JsonValue::make_object();
	st["phase"]           = ph;
	st["active_requests"] = static_cast<int64_t>(active);
	st["queued_requests"] = static_cast<int64_t>(queued);
	st["keep_awake_active"] = keep_awake_ && keep_awake_->is_active();
	st["watchdog_enabled"] = wd.enabled;
	st["watchdog_timeout_sec"] = static_cast<int64_t>(wd.timeout_sec);
	st["watchdog_tripped"] = wd.tripped;
	st["watchdog_trips_total"] = static_cast<int64_t>(wd.trips_total);
	st["watchdog_stall_ms"] = static_cast<int64_t>(wd.stall_ms);
	st["watchdog_op"] = wd.last_op;

	JsonValue pc = JsonValue::make_object();
	pc["entries"]                 = static_cast<int64_t>(pcs.entries);
	pc["bytes"]                   = static_cast<int64_t>(pcs.bytes);
	pc["hits"]                    = static_cast<int64_t>(pcs.hits);
	pc["misses"]                  = static_cast<int64_t>(pcs.misses);
	pc["saved_tokens"]            = static_cast<int64_t>(pcs.saved_tokens);
	pc["disk_enabled"]            = pcs.disk_enabled;
	pc["disk_entries"]            = static_cast<int64_t>(pcs.disk_entries);
	pc["disk_bytes"]              = static_cast<int64_t>(pcs.disk_bytes);
	pc["disk_hits"]               = static_cast<int64_t>(pcs.disk_hits);
	pc["disk_writes"]             = static_cast<int64_t>(pcs.disk_writes);
	pc["disk_bytes_written"]      = static_cast<int64_t>(pcs.disk_bytes_written);
	pc["disk_evictions"]          = static_cast<int64_t>(pcs.disk_evictions);
	pc["disk_write_budget_skips"] = static_cast<int64_t>(pcs.disk_write_budget_skips);
	pc["disk_corrupt_purges"]     = static_cast<int64_t>(pcs.disk_corrupt_purges);
	JsonValue bo = JsonValue::make_object();
	bo["batch_size"]       = static_cast<int64_t>(bs.active_slots);
	bo["max_batch_size"]   = static_cast<int64_t>(bs.max_slots);
	bo["decoding_slots"]   = static_cast<int64_t>(bs.decoding_slots);
	bo["prefilling_slots"] = static_cast<int64_t>(bs.prefilling_slots);
	bo["spec_mode_active"] = bs.spec_mode_active;

	JsonValue kv = JsonValue::make_object();
	kv["block_size"]        = static_cast<int64_t>(kvs.pool.block_size);
	kv["total_blocks"]      = static_cast<int64_t>(kvs.pool.total_blocks);
	kv["initial_blocks"] = static_cast<int64_t>(kvs.pool.initial_blocks);
	kv["max_blocks"] = static_cast<int64_t>(kvs.pool.max_blocks);
	kv["grow_count"] = static_cast<int64_t>(kvs.pool.grow_count);
	kv["used_blocks"]       = static_cast<int64_t>(kvs.pool.used_blocks);
	kv["warm_blocks"]       = static_cast<int64_t>(kvs.pool.warm_blocks);
	kv["free_blocks"]       = static_cast<int64_t>(kvs.pool.free_blocks);
	kv["shared_block_hits"] = static_cast<int64_t>(kvs.pool.shared_block_hits);
	kv["block_evictions"]   = static_cast<int64_t>(kvs.pool.block_evictions);
	kv["preemptions"]       = static_cast<int64_t>(kvs.preemptions);
	kv["kv_type_k"]         = kv_cache_type_name(kvs.pool.kv_type_k);
	kv["kv_type_v"]         = kv_cache_type_name(kvs.pool.kv_type_v);
	kv["state_format"]        = recurrent_state_format_name(opts_.engine.state_format);
	kv["cached_state_format"] = recurrent_state_format_name(opts_.engine.resolved_cached_state_format());

	JsonValue sw = JsonValue::make_object();
	sw["disk_enabled"] = sws.disk_enabled;
	sw["ram_entries"] = static_cast<int64_t>(sws.ram_entries);
	sw["ram_bytes"] = static_cast<int64_t>(sws.ram_bytes);
	sw["disk_entries"] = static_cast<int64_t>(sws.disk_entries);
	sw["disk_bytes"] = static_cast<int64_t>(sws.disk_bytes);
	sw["disk_spills"] = static_cast<int64_t>(sws.disk_spills);
	sw["disk_restores"] = static_cast<int64_t>(sws.disk_restores);
	sw["disk_bytes_written"] = static_cast<int64_t>(sws.disk_bytes_written);
	sw["disk_bytes_read"] = static_cast<int64_t>(sws.disk_bytes_read);
	sw["prefetch_hits"] = static_cast<int64_t>(sws.prefetch_hits);
	sw["wear_budget_skips"] = static_cast<int64_t>(sws.wear_budget_skips);
	sw["disk_full_skips"] = static_cast<int64_t>(sws.disk_full_skips);
	sw["errors"] = static_cast<int64_t>(sws.errors);

	JsonValue cobj = JsonValue::make_object();
	cobj["registration"] = reg;
	cobj["mode"]         = exec_mode_name(resolved_mode_.load(std::memory_order_acquire));
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (!resolved_fit_reason_.empty())
			cobj["fit_reason"] = resolved_fit_reason_;
		if (!resolved_chat_template_source_.empty())
			cobj["chat_template_source"] = resolved_chat_template_source_;
		if (!resolved_tool_call_parser_.empty())
			cobj["tool_call_parser"] = resolved_tool_call_parser_;
	}
	cobj["zero_copy"]    = engine_resident && zero_copy_.load(std::memory_order_acquire);
	cobj["audio"] = is_audio;
	cobj["tts"] = is_tts;
	add_vision_fields(cobj, (engine_resident && !is_dedicated) ? &engine_ : nullptr);
	cobj["status"]       = std::move(st);
	cobj["prefix_cache"] = std::move(pc);
	cobj["batch"]        = std::move(bo);
	cobj["kv_pool"]      = std::move(kv);
	cobj["kv_swap"] = std::move(sw);

	JsonValue mc = JsonValue::make_object();
	mc["enabled"] = mcs.enabled;
	mc["cold_tier"] = moe_cold_tier_name(mcs.cold_tier);
	mc["slots_per_layer"] = static_cast<int64_t>(mcs.slots_per_layer);
	mc["total_experts"] = static_cast<int64_t>(mcs.total_local_experts);
	mc["n_cached_layers"] = static_cast<int64_t>(mcs.n_cached_layers);
	mc["cache_vram_bytes"] = static_cast<int64_t>(mcs.cache_vram_bytes);
	mc["hits"] = static_cast<int64_t>(mcs.hits);
	mc["misses"] = static_cast<int64_t>(mcs.misses);
	const uint64_t mc_lookups = mcs.hits + mcs.misses;
	mc["hit_rate"] = mc_lookups > 0u
	                         ? static_cast<double>(mcs.hits) / static_cast<double>(mc_lookups)
	                         : 0.0;
	mc["evictions"] = static_cast<int64_t>(mcs.evictions);
	mc["cpu_cold_evals"] = static_cast<int64_t>(mcs.cpu_cold_evals);
	mc["stream_bytes"] = static_cast<int64_t>(mcs.stream_bytes);
	mc["waves_total"] = static_cast<int64_t>(mcs.waves_total);
	cobj["moe_cache"] = std::move(mc);

	if (resolved_mode_.load(std::memory_order_acquire) == ExecMode::LayerSplit) {
		JsonValue lp = JsonValue::make_object();
		lp["enabled"] = lsp.enabled;
		lp["microbatch_steps"] = static_cast<int64_t>(lsp.microbatch_steps);
		lp["solo_attempts"] = static_cast<int64_t>(lsp.solo_attempts);
		lp["solo_hits"] = static_cast<int64_t>(lsp.solo_hits);
		lp["solo_misses"] = static_cast<int64_t>(lsp.solo_misses);
		lp["solo_rollbacks"] = static_cast<int64_t>(lsp.solo_rollbacks);
		cobj["layer_split_pipeline"] = std::move(lp);
	}

	JsonValue item = JsonValue::make_object();
	item["id"]     = model_alias_;
	item["cinder"] = std::move(cobj);

	JsonValue data = JsonValue::make_array();
	data.push_back(std::move(item));

	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	root["data"]   = std::move(data);
	return json_stringify(root);
}

std::string CinderServer::format_metrics(bool engine_resident) const
{
	uint64_t active = active_requests_.load(std::memory_order_acquire);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		queued = queue_.size() + embed_queue_.size() + rerank_queue_.size() +
		         audio_queue_.size() + tts_queue_.size() + exclusive_queue_.size() +
		         (exclusive_lease_task_ ? 1u : 0u);
	}
	const bool is_audio = audio_capable_.load(std::memory_order_acquire);
	const bool is_tts = tts_capable_.load(std::memory_order_acquire);
	const bool is_dedicated = is_audio || is_tts;
	PrefixCacheStats pcs{};
	BatchRuntimeStatus bs{};
	KvPoolRuntimeStats kvs{};
	KvSwapStats sws{};
	MoeCacheStats mcs{};
	LayerSplitPipeStats lsp{};
	bs.max_slots = is_dedicated ? 1u : opts_.engine.max_batch_size;
	if (engine_resident && !is_dedicated) {
		pcs = engine_.prefix_cache_stats();
		bs  = engine_.batch_status();
		kvs = engine_.kv_pool_stats();
		sws = engine_.kv_swap_stats();
		mcs = engine_.moe_cache_stats();
		lsp = engine_.layer_split_pipe_stats();
		if (bs.max_slots <= 1u) {
			/* The in-flight count is fresher than the engine gauge. spec_mode_active stays the engine's own flag:
			 * an embedding, or a request with penalties / logprobs, never decodes speculatively. */
			bs.active_slots = static_cast<uint32_t>(active);
		} else {
			queued += bs.pending_slots;
		}
	}

	double dur_s = static_cast<double>(request_duration_us_total_.load(std::memory_order_relaxed)) * 1e-6;
	std::ostringstream ss;
	ss << "# TYPE cinder_serve_requests_total counter\n"
	   << "cinder_serve_requests_total " << requests_total_.load(std::memory_order_relaxed)
	   << "\n"
	   << "# TYPE cinder_serve_active_requests gauge\n"
	   << "cinder_serve_active_requests " << active << "\n"
	   << "# TYPE cinder_serve_queued_requests gauge\n"
	   << "cinder_serve_queued_requests " << queued << "\n"
	   << "# TYPE cinder_serve_keep_awake_active gauge\n"
	   << "cinder_serve_keep_awake_active "
	   << ((keep_awake_ && keep_awake_->is_active()) ? 1 : 0) << "\n"
	   << "# TYPE cinder_serve_batch_size gauge\n"
	   << "cinder_serve_batch_size " << bs.active_slots << "\n"
	   << "# TYPE cinder_serve_max_batch_size gauge\n"
	   << "cinder_serve_max_batch_size " << bs.max_slots << "\n"
	   << "# TYPE cinder_serve_spec_mode_active gauge\n"
	   << "cinder_serve_spec_mode_active " << (bs.spec_mode_active ? 1 : 0) << "\n"
	   << "# TYPE cinder_serve_prompt_tokens_total counter\n"
	   << "cinder_serve_prompt_tokens_total "
	   << prompt_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_output_tokens_total counter\n"
	   << "cinder_serve_output_tokens_total "
	   << output_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_request_duration_seconds_sum counter\n"
	   << "cinder_serve_request_duration_seconds_sum " << dur_s << "\n"
	   << "# TYPE cinder_serve_prefix_cache_hits_total counter\n"
	   << "cinder_serve_prefix_cache_hits_total " << pcs.hits << "\n"
	   << "# TYPE cinder_serve_prefix_cache_tokens_total counter\n"
	   << "cinder_serve_prefix_cache_tokens_total " << pcs.saved_tokens << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_hits_total counter\n"
	   << "cinder_serve_prefix_cache_disk_hits_total " << pcs.disk_hits << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_bytes gauge\n"
	   << "cinder_serve_prefix_cache_disk_bytes " << pcs.disk_bytes << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_writes_total counter\n"
	   << "cinder_serve_prefix_cache_disk_writes_total " << pcs.disk_writes << "\n"
	   << "# TYPE cinder_serve_prefix_cache_disk_bytes_written_total counter\n"
	   << "cinder_serve_prefix_cache_disk_bytes_written_total " << pcs.disk_bytes_written
	   << "\n"
	   << "# TYPE cinder_serve_spec_drafted_total counter\n"
	   << "cinder_serve_spec_drafted_total "
	   << spec_drafted_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_spec_accepted_total counter\n"
	   << "cinder_serve_spec_accepted_total "
	   << spec_accepted_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_kv_blocks_total gauge\n"
	   << "cinder_serve_kv_blocks_total " << kvs.pool.total_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_used gauge\n"
	   << "cinder_serve_kv_blocks_used " << kvs.pool.used_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_warm gauge\n"
	   << "cinder_serve_kv_blocks_warm " << kvs.pool.warm_blocks << "\n"
	   << "# TYPE cinder_serve_kv_shared_hits_total counter\n"
	   << "cinder_serve_kv_shared_hits_total " << kvs.pool.shared_block_hits << "\n"
	   << "# TYPE cinder_serve_kv_blocks_initial gauge\n"
	   << "cinder_serve_kv_blocks_initial " << kvs.pool.initial_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_max gauge\n"
	   << "cinder_serve_kv_blocks_max " << kvs.pool.max_blocks << "\n"
	   << "# TYPE cinder_serve_kv_pool_grows_total counter\n"
	   << "cinder_serve_kv_pool_grows_total " << kvs.pool.grow_count << "\n"
	   << "# TYPE cinder_serve_kv_preemptions_total counter\n"
	   << "cinder_serve_kv_preemptions_total " << kvs.preemptions << "\n"
	   << "# TYPE cinder_serve_kv_swap_ram_bytes gauge\n"
	   << "cinder_serve_kv_swap_ram_bytes " << sws.ram_bytes << "\n"
	   << "# TYPE cinder_serve_kv_swap_disk_bytes gauge\n"
	   << "cinder_serve_kv_swap_disk_bytes " << sws.disk_bytes << "\n"
	   << "# TYPE cinder_serve_kv_swap_spills_total counter\n"
	   << "cinder_serve_kv_swap_spills_total " << sws.disk_spills << "\n"
	   << "# TYPE cinder_serve_kv_swap_restores_total counter\n"
	   << "cinder_serve_kv_swap_restores_total " << sws.disk_restores << "\n"
	   << "# TYPE cinder_serve_kv_swap_prefetch_hits_total counter\n"
	   << "cinder_serve_kv_swap_prefetch_hits_total " << sws.prefetch_hits << "\n"
	   << "# TYPE cinder_serve_kv_swap_errors_total counter\n"
	   << "cinder_serve_kv_swap_errors_total " << sws.errors << "\n"
	   << "# TYPE cinder_serve_moe_cache_slots gauge\n"
	   << "cinder_serve_moe_cache_slots " << mcs.slots_per_layer << "\n"
	   << "# TYPE cinder_serve_moe_cache_vram_bytes gauge\n"
	   << "cinder_serve_moe_cache_vram_bytes " << mcs.cache_vram_bytes << "\n"
	   << "# TYPE cinder_serve_moe_cache_hits_total counter\n"
	   << "cinder_serve_moe_cache_hits_total " << mcs.hits << "\n"
	   << "# TYPE cinder_serve_moe_cache_misses_total counter\n"
	   << "cinder_serve_moe_cache_misses_total " << mcs.misses << "\n"
	   << "# TYPE cinder_serve_moe_cache_evictions_total counter\n"
	   << "cinder_serve_moe_cache_evictions_total " << mcs.evictions << "\n"
	   << "# TYPE cinder_serve_moe_cache_cpu_cold_evals_total counter\n"
	   << "cinder_serve_moe_cache_cpu_cold_evals_total " << mcs.cpu_cold_evals << "\n"
	   << "# TYPE cinder_serve_moe_cache_stream_bytes_total counter\n"
	   << "cinder_serve_moe_cache_stream_bytes_total " << mcs.stream_bytes << "\n"
	   << "# TYPE cinder_serve_moe_cache_waves_total counter\n"
	   << "cinder_serve_moe_cache_waves_total " << mcs.waves_total << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_microbatch_steps_total counter\n"
	   << "cinder_serve_layer_split_pipe_microbatch_steps_total " << lsp.microbatch_steps
	   << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_attempts_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_attempts_total " << lsp.solo_attempts << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_hits_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_hits_total " << lsp.solo_hits << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_misses_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_misses_total " << lsp.solo_misses << "\n"
	   << "# TYPE cinder_serve_layer_split_pipe_solo_rollbacks_total counter\n"
	   << "cinder_serve_layer_split_pipe_solo_rollbacks_total " << lsp.solo_rollbacks << "\n"
	   << "# TYPE cinder_serve_constrained_requests_total counter\n"
	   << "cinder_serve_constrained_requests_total "
	   << constrained_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_tool_calls_total counter\n"
	   << "cinder_serve_tool_calls_total " << tool_calls_total_.load(std::memory_order_relaxed)
	   << "\n"
	   << "# TYPE cinder_serve_embedding_requests_total counter\n"
	   << "cinder_serve_embedding_requests_total "
	   << embedding_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_rerank_requests_total counter\n"
	   << "cinder_serve_rerank_requests_total "
	   << rerank_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_audio_requests_total counter\n"
	   << "cinder_serve_audio_requests_total "
	   << audio_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_tts_requests_total counter\n"
	   << "cinder_serve_tts_requests_total "
	   << tts_requests_total_.load(std::memory_order_relaxed) << "\n";
	const GpuWatchdogStatus wd = gpu_watchdog_.status();
	ss << "# TYPE cinder_serve_watchdog_trips_total counter\n"
	   << "cinder_serve_watchdog_trips_total " << wd.trips_total << "\n"
	   << "# TYPE cinder_serve_watchdog_tripped gauge\n"
	   << "cinder_serve_watchdog_tripped " << (wd.tripped ? 1 : 0) << "\n";
	return ss.str();
}

std::shared_ptr<const TokenTrie> CinderServer::token_trie()
{
	std::lock_guard<std::mutex> lk(trie_mu_);
	if (!token_trie_)
		token_trie_ = TokenTrie::build(engine_.tokenizer());
	return token_trie_;
}

std::shared_ptr<const ThinkingTokenIds> CinderServer::thinking_ids()
{
	std::lock_guard<std::mutex> lk(trie_mu_);
	if (!thinking_ids_)
		thinking_ids_ = std::make_shared<const ThinkingTokenIds>(
			resolve_thinking_token_ids(engine_.tokenizer()));
	return thinking_ids_;
}

int CinderServer::resolve_thinking_plan(int32_t explicit_budget, std::string_view effort,
                                        bool enable_thinking, ThinkingPlan &plan,
                                        std::string &err) const
{
	plan = ThinkingPlan{};
	plan.strict_thinking = opts_.strict_thinking;
	plan.max_thinking_tokens = opts_.thinking_token_budget;
	if (explicit_budget >= 0) {
		plan.max_thinking_tokens = explicit_budget;
	} else if (!effort.empty()) {
		const ReasoningEffortResolution r = resolve_reasoning_effort(effort);
		if (!r.valid) {
			err = "reasoning effort must be one of none, minimal, low, medium, high";
			return 400;
		}
		plan.max_thinking_tokens = r.budget_tokens;
		plan.strict_thinking = plan.strict_thinking || r.strict_thinking;
	}
	/* Strict mode: with thinking off and no explicit per-request budget/effort, forbid <think> even when a server default budget is set. */
	if (plan.strict_thinking && !enable_thinking && explicit_budget < 0 && effort.empty())
		plan.max_thinking_tokens = 0;
	return 0;
}

std::shared_ptr<TokenConstraint>
CinderServer::compose_thinking_constraint(const ThinkingPlan &plan, bool enable_thinking,
                                          const std::vector<int32_t> &prompt_ids,
                                          std::shared_ptr<TokenConstraint> inner)
{
	if (!(plan.max_thinking_tokens >= 0 || (plan.strict_thinking && !enable_thinking)))
		return inner;
	const std::shared_ptr<const ThinkingTokenIds> ids = thinking_ids();
	if (ids->open_ids.empty() && ids->close_ids.empty())
		return inner; /* the model has no <think> tags: nothing to budget */

	ThinkingBudgetConfig cfg;
	cfg.max_thinking_tokens = plan.max_thinking_tokens;
	cfg.strict_thinking = plan.strict_thinking;
	cfg.open_think_ids = ids->open_ids;
	cfg.close_think_ids = ids->close_ids;
	cfg.leading_whitespace = ids->leading_whitespace;
	/* The chat template may have opened the block already: the prompt then ends with <think> (and whitespace). */
	if (enable_thinking && !ids->open_ids.empty()) {
		size_t end = prompt_ids.size();
		while (end > 0u && ids->leading_whitespace.count(prompt_ids[end - 1u]) != 0u)
			end--;
		const size_t n = ids->open_ids.size();
		cfg.prompt_prefilled_think =
			end >= n &&
			std::equal(ids->open_ids.begin(), ids->open_ids.end(),
		                   prompt_ids.begin() + static_cast<ptrdiff_t>(end - n));
	}
	return std::make_shared<ThinkingBudgetConstraint>(std::move(cfg), std::move(inner));
}

void CinderServer::handle_connection(int fd)
{
	ScopedCorsReplyPolicy cors_guard{CorsReplyPolicy{}};
	HttpRequest req;
	const bool vision_capable = (opts_.engine.vision_gpu != VisionGpuChoice::Disabled) &&
	                            vision_capable_.load(std::memory_order_acquire);
	const bool audio_capable = audio_capable_.load(std::memory_order_acquire) ||
	                           audio_vlm_capable_.load(std::memory_order_acquire);
	int rrc = read_http_request(
		fd, req, compute_max_http_body_bytes(opts_.engine, vision_capable, audio_capable));
	if (rrc < 0)
		return;
	if (rrc > 0) {
		/* The request line may have named the endpoint already: its clients expect its own error envelope. */
		if (is_anthropic_path(req.path))
			send_anthropic_error(fd, rrc, http_status_text(rrc));
		else if (is_ollama_path(req.path))
			send_ollama_error(fd, rrc, http_status_text(rrc));
		else
			send_json_error(fd, rrc, http_status_text(rrc));
		return;
	}

	/* Scope routes enforce their own strict loopback peer + Host + Origin + Sec-Fetch-Site gate
	 * (including OPTIONS preflight) and never inherit --cors-origin. */
	if (req.path.rfind("/scope/", 0u) == 0u) {
		/* Scope routes read the engine, so a resident one is pinned for the request. The live stream never touches
		 * the engine and stays open indefinitely: it must not keep an idle engine from being released, and it stays
		 * available while the model is listed (dormant or reloading) so a subscriber sees the requests that wake it. */
		EngineLease lease;
		const bool  is_live = req.path == "/scope/api/live";
		const bool  pinned  = !is_live && acquire_engine_lease(lease, /*wake=*/false);
		scope::ScopeStatusSnapshot snap;
		snap.ready           = pinned || (is_live && model_listed());
		snap.model_name      = model_alias_;
		snap.active_requests = active_requests_.load(std::memory_order_relaxed);
		if (pinned) {
			snap.reasoning = reasoning_enabled_for_model();
			if (snap.reasoning)
				snap.thinking_format = (opts_.reasoning_format == ReasoningFormat::DeepSeek) ? "deepseek" : "qwen";
		}
		if (scope_server_)
			scope_server_->handle_http(fd, req.method, req.path, req.query, req.body, snap, stop_requested_, req.headers);
		return;
	}

	CorsReplyPolicy cors_pol{};
	bool            origin_rejected = false;
	evaluate_cors_policy(req.headers, cors_wildcard_, cors_allowed_origins_, cors_pol, origin_rejected);
	g_cors_reply_policy = cors_pol;

	auto send_forbidden = [&](const std::string &msg) {
		g_cors_reply_policy = CorsReplyPolicy{};
		if (is_anthropic_path(req.path))
			send_anthropic_error(fd, 403, msg);
		else if (is_ollama_path(req.path))
			send_ollama_error(fd, 403, msg);
		else
			send_json_error(fd, 403, msg, "forbidden");
	};
	/* Block DNS rebinding on loopback listeners (when a non-loopback Host header is sent). */
	if (bound_loopback_) {
		if (auto hit = req.headers.find("host"); hit != req.headers.end() &&
		    !scope::is_loopback_host_header(hit->second)) {
			send_forbidden("non-loopback Host header rejected on loopback listener");
			return;
		}
	}

	if (req.method == "OPTIONS") {
		if (origin_rejected) {
			send_forbidden("origin not allowed by CORS policy");
			return;
		}
		g_cors_reply_policy.is_preflight = true;
		send_http_response(fd, 204, "text/plain", "");
		return;
	}

	/* Reject cross-origin/cross-site browser mutations (stops simple-request CSRF even without preflight). */
	if (req.method == "POST" || req.method == "DELETE") {
		if (origin_rejected) {
			send_forbidden("origin not allowed by CORS policy");
			return;
		}
		if (!cors_wildcard_ && cors_allowed_origins_.empty() && scope::is_cross_site_fetch(req.headers)) {
			send_forbidden("cross-site browser " + req.method + " rejected");
			return;
		}
	}

	auto require_method = [&](const char *expected) -> bool {
		if (req.method != expected) {
			if (is_ollama_path(req.path))
				send_ollama_error(fd, 405, "method not allowed");
			else
				send_json_error(fd, 405, "method not allowed");
			return false;
		}
		return true;
	};

	if (req.path == "/health" || req.path == "/v1/health") {
		if (!require_method("GET"))
			return;
		int code = 200;
		std::string body = format_health_json(code);
		send_http_response(fd, code, "application/json", body);
		return;
	}
	if (!opts_.api_key.empty() && !verify_request_api_key(req.headers, opts_.api_key)) {
		if (is_anthropic_path(req.path))
			send_anthropic_error(fd, 401, "invalid or missing API key");
		else if (is_ollama_path(req.path))
			send_ollama_error(fd, 401, "invalid or missing API key");
		else
			send_json_error(fd, 401, "invalid or missing API key", "authentication_error");
		return;
	}
	if (req.path == "/v1/models") {
		if (!require_method("GET"))
			return;
		/* The model list is served without waking a dormant model, so vision facts appear only while it is resident. */
		JsonValue        root;
		JsonParseOptions mo;
		mo.preserve_key_order = true;
		if (json_parse(format_models_json(), root, nullptr, mo) != 0 || !root.is_object()) {
			send_json_error(fd, 500, "internal error building the model list");
			return;
		}
		{
			EngineLease lease;
			const bool resident = acquire_engine_lease(lease, /*wake=*/false);
			const bool is_audio = audio_capable_.load(std::memory_order_acquire);
			const bool is_tts = tts_capable_.load(std::memory_order_acquire);
			const bool is_dedicated = is_audio || is_tts;
			auto &arr = root["data"].as_array();
			for (JsonValue &m : arr) {
				m["audio"] = is_audio;
				m["tts"] = is_tts;
				add_vision_fields(m,
				                  (resident && !is_dedicated) ? &engine_ : nullptr);
			}
			if (!is_dedicated && !arr.empty() && model_listed()) {
				std::vector<LoadedLoraInfo> loras;
				if (resident) {
					loras = engine_.list_loras();
				} else {
					std::lock_guard<std::mutex> mlk(meta_mu_);
					loras = cached_loras_;
				}
				const JsonValue base_entry = arr[0];
				for (const LoadedLoraInfo &li : loras) {
					if (li.draining || li.name.rfind("__default_", 0u) == 0u)
						continue;
					JsonValue lm = base_entry;
					lm["id"] = model_alias_ + ":" + li.name;
					lm["parent"] = model_alias_;
					lm["lora"] = li.name;
					arr.push_back(std::move(lm));
				}
			}
		}
		send_http_response(fd, 200, "application/json", json_stringify(root));
		return;
	}
	if (req.path == "/v1/loras") {
		if (req.method == "GET") {
			handle_loras_list(fd);
			return;
		}
		if (req.method == "POST") {
			handle_loras_load(fd, req.body, req.headers);
			return;
		}
		send_json_error(fd, 405, "method not allowed", "invalid_request_error");
		return;
	}
	if (req.path.size() > 10u && req.path.compare(0u, 10u, "/v1/loras/") == 0) {
		if (!require_method("DELETE"))
			return;
		handle_loras_delete(fd, req.path.substr(10u), req.headers);
		return;
	}
	if (req.path == "/v1/status") {
		if (!require_method("GET"))
			return;
		std::string json;
		{
			EngineLease lease;
			json = format_status_json(acquire_engine_lease(lease, /*wake=*/false));
		}
		send_http_response(fd, 200, "application/json", json);
		return;
	}
	if (req.path == "/metrics") {
		if (!require_method("GET"))
			return;
		std::string text;
		{
			EngineLease lease;
			text = format_metrics(acquire_engine_lease(lease, /*wake=*/false));
		}
		send_http_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", text);
		return;
	}
	if (req.path == "/v1/memory/release") {
		if (!require_method("POST"))
			return;
		std::string msg;
		const int   code = request_memory_release(msg);
		if (code == 0) {
			JsonValue root = JsonValue::make_object();
			root["status"] = "released";
			send_http_response(fd, 200, "application/json", json_stringify(root));
		} else {
			send_json_error(fd, code, msg, code == 409 ? "conflict" : "service_unavailable");
		}
		return;
	}
	if (req.path == "/v1/chat/completions") {
		if (!require_method("POST"))
			return;
		handle_chat_completions(fd, req.body, req.headers);
		return;
	}
	if (req.path == "/v1/completions") {
		if (!require_method("POST"))
			return;
		handle_completions(fd, req.body, req.headers);
		return;
	}
	if (req.path == "/v1/embeddings") {
		if (!require_method("POST"))
			return;
		handle_embeddings(fd, req.body);
		return;
	}
	if (req.path == "/v1/rerank" || req.path == "/rerank") {
		if (!require_method("POST"))
			return;
		handle_rerank(fd, req.body);
		return;
	}
	if (req.path == "/v1/audio/transcriptions" || req.path == "/v1/audio/translations") {
		if (!require_method("POST"))
			return;
		handle_audio_transcription(fd, req.body, req.headers,
		                           req.path == "/v1/audio/translations");
		return;
	}
	if (req.path == "/v1/audio/speech") {
		if (!require_method("POST"))
			return;
		handle_audio_speech(fd, req.body, req.headers);
		return;
	}
	if (req.path == "/v1/audio/voices") {
		if (req.method == "GET") {
			handle_audio_voices_list(fd);
			return;
		}
		if (req.method == "POST") {
			handle_audio_voices_create(fd, req.body, req.headers);
			return;
		}
		send_json_error(fd, 405, "method not allowed", "invalid_request_error");
		return;
	}
	if (req.path.size() > std::strlen("/v1/audio/voices/") &&
	    req.path.compare(0u, std::strlen("/v1/audio/voices/"), "/v1/audio/voices/") == 0) {
		if (req.method != "DELETE") {
			send_json_error(fd, 405, "method not allowed", "invalid_request_error");
			return;
		}
		handle_audio_voices_delete(fd, req.path.substr(std::strlen("/v1/audio/voices/")));
		return;
	}
	if (req.path == "/v1/messages") {
		if (req.method != "POST") {
			send_anthropic_error(fd, 405, "method not allowed");
			return;
		}
		handle_anthropic_messages(fd, req.body, req.headers);
		return;
	}
	if (req.path == "/v1/messages/count_tokens") {
		if (req.method != "POST") {
			send_anthropic_error(fd, 405, "method not allowed");
			return;
		}
		handle_anthropic_count_tokens(fd, req.body);
		return;
	}
	if (req.path == "/tokenize") {
		if (!require_method("POST"))
			return;
		handle_tokenize(fd, req.body);
		return;
	}
	if (req.path == "/detokenize") {
		if (!require_method("POST"))
			return;
		handle_detokenize(fd, req.body);
		return;
	}
	if (req.path == "/slots") {
		if (!require_method("GET"))
			return;
		handle_slots_list(fd);
		return;
	}
	if (req.path.size() > 7u && req.path.compare(0u, 7u, "/slots/") == 0) {
		if (!require_method("POST"))
			return;
		handle_slot_action(fd, req.path.substr(7u), req.query, req.body);
		return;
	}
	if (req.path == "/v1/responses") {
		if (!require_method("POST"))
			return;
		handle_responses(fd, req.body, req.headers);
		return;
	}
	if (req.path.size() > 14u && req.path.compare(0u, 14u, "/v1/responses/") == 0) {
		const std::string rest = req.path.substr(14u);
		const size_t slash = rest.find('/');
		if (slash == std::string::npos) {
			if (req.method == "GET") {
				handle_responses_get(fd, rest);
				return;
			}
			if (req.method == "DELETE") {
				handle_responses_delete(fd, rest);
				return;
			}
			send_json_error(fd, 405, "method not allowed", "invalid_request_error");
			return;
		}
		if (rest.substr(slash) == "/input_items" && slash > 0u) {
			if (!require_method("GET"))
				return;
			handle_responses_input_items(fd, rest.substr(0u, slash), req.query);
			return;
		}
	}

	if (is_ollama_path(req.path)) {
		const bool get_route = req.path == "/api/version" || req.path == "/api/tags" ||
		                       req.path == "/api/ps";
		const bool post_route = req.path == "/api/show" || req.path == "/api/chat" ||
		                        req.path == "/api/generate" || req.path == "/api/embed" ||
		                        req.path == "/api/embeddings";
		const bool router_only_post =
			req.path == "/api/pull" || req.path == "/api/copy" || req.path == "/api/create";
		const bool router_only_delete = (req.path == "/api/delete");
		if (!get_route && !post_route && !router_only_post && !router_only_delete) {
			send_ollama_error(fd, 404, "unknown endpoint: " + req.path);
			return;
		}
		if (!require_method(get_route ? "GET" : (router_only_delete ? "DELETE" : "POST")))
			return;
		if (router_only_post || router_only_delete) {
			send_ollama_error(fd, 501,
			                  req.path + " requires router mode (cinder serve --router)");
			return;
		}
		if (req.path == "/api/version")
			send_http_response(fd, 200, "application/json",
			                   format_ollama_version(ollama_default_version()));
		else if (req.path == "/api/tags")
			handle_ollama_tags(fd);
		else if (req.path == "/api/ps")
			handle_ollama_ps(fd);
		else if (req.path == "/api/show")
			handle_ollama_show(fd, req.body);
		else if (req.path == "/api/chat")
			handle_ollama_chat(fd, req.body, req.headers);
		else if (req.path == "/api/generate")
			handle_ollama_generate(fd, req.body, req.headers);
		else
			handle_ollama_embed(fd, req.body, /*legacy=*/req.path == "/api/embeddings");
		return;
	}

	send_json_error(fd, 404, "unknown endpoint: " + req.path);
}

bool CinderServer::acquire_ready_inference_lease(int fd, EngineLease &lease, ApiErrorStyle style)
{
	auto reject = [&](int code, const std::string &msg, const char *openai_type) {
		if (style == ApiErrorStyle::Anthropic)
			send_anthropic_error(fd, code, msg);
		else if (style == ApiErrorStyle::Ollama)
			send_ollama_error(fd, code, msg);
		else
			send_json_error(fd, code, msg, openai_type);
	};
	/* The lease keeps the engine resident until the caller's handler returns: handlers read its tokenizer and
	 * config throughout, and the idle release never unloads an engine that is leased. A dormant engine is woken
	 * first and the request waits for the reload. */
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		reject(503, lease_failure_reason(), "service_unavailable");
		return false;
	}
	if (audio_capable_.load(std::memory_order_acquire)) {
		reject(400,
		       "loaded model is a speech-to-text model (use /v1/audio/transcriptions or "
		       "/v1/audio/translations)",
		       "invalid_request_error");
		return false;
	}
	if (tts_capable_.load(std::memory_order_acquire)) {
		reject(400, "loaded model is a text-to-speech model (use /v1/audio/speech)",
		       "invalid_request_error");
		return false;
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (exclusive_lease_active_) {
			reject(503,
			       exclusive_pause_reason_.empty()
				       ? "server is paused for an exclusive scope job"
				       : exclusive_pause_reason_,
			       "service_unavailable");
			return false;
		}
	}
	return true;
}

bool CinderServer::parse_ready_json_request(int fd, const std::string &body, JsonValue &out, EngineLease &lease,
					    ApiErrorStyle style)
{
	auto reject = [&](int code, const std::string &msg, const char *openai_type) {
		if (style == ApiErrorStyle::Anthropic)
			send_anthropic_error(fd, code, msg);
		else if (style == ApiErrorStyle::Ollama)
			send_ollama_error(fd, code, msg);
		else
			send_json_error(fd, code, msg, openai_type);
	};
	if (!acquire_ready_inference_lease(fd, lease, style))
		return false;
	std::string perr;
	JsonParseOptions po;
	po.preserve_key_order = true; /* tool schemas / response_format property order is significant */
	if (json_parse(body, out, &perr, po) != 0 || !out.is_object()) {
		reject(400, perr.empty() ? "invalid JSON body" : perr, "invalid_request_error");
		return false;
	}
	return true;
}

/* A protocol request in engine terms: what prepare_adapter_job turns into a PendingJob. */
struct CinderServer::AdapterJobSpec {
	const std::vector<ChatMessage>  *messages            = nullptr;
	const std::vector<ToolFunction> *tools               = nullptr;
	const JsonValue                 *chat_tools          = nullptr; /* OpenAI `tools` array, rendered by the chat template */
	ToolChoice                       tool_choice;
	bool                             parallel_tool_calls = true;
	ResponseFormat                   format;
	bool                             enable_thinking     = false;
	uint32_t                         max_tokens          = 0u; /* 0: the server default */
	float                            temperature         = -1.0f;
	float                            top_p               = -1.0f;
	int32_t                          top_k               = -1;
	const std::vector<std::string>  *stop_sequences      = nullptr;
	const OpenAiSamplerFields *samplers = nullptr; /* null: the server defaults */
	int32_t thinking_budget_tokens = -1; /* explicit cap on reasoning tokens; negative: none */
	std::string_view reasoning_effort;   /* symbolic effort ("" when absent) */
	const std::string *raw_prompt =
		nullptr; /* non-null: tokenized verbatim, no chat template */
	/* Decoded images/videos in marker order (moved into the request); raw prompts get placeholders prepended if absent. */
	std::vector<DecodedImage>      *images        = nullptr;
	std::vector<VisionDetailLevel> *image_details = nullptr;
	std::vector<DecodedVideo> *videos = nullptr;
	std::vector<VisionDetailLevel> *video_details = nullptr;
	std::vector<DecodedAudio> *audios = nullptr;
	std::string                prompt_cache_key;
	std::string                gbnf_grammar;
};

struct CinderServer::PreparedAdapterJob {
	std::shared_ptr<PendingJob>        job;
	std::shared_ptr<GrammarConstraint> constraint; /* null when the request is unconstrained */
	ToolCallFormat                     tool_format     = ToolCallFormat::None;
	bool                               tools_active    = false;
	bool                               split_reasoning = false;
};

int CinderServer::prepare_adapter_job(const AdapterJobSpec &spec, PreparedAdapterJob &out, std::string &err)
{
	out.split_reasoning = reasoning_enabled_for_model() && spec.enable_thinking;
	const ResolvedToolFormat resolved_tool = resolve_tool_call_format(
		opts_.tool_call_parser, engine_.tokenizer().chat_template(),
		engine_.tokenizer(), engine_.config().arch);
	out.tool_format  = resolved_tool.format;
	out.tools_active = !spec.tools->empty() && spec.tool_choice.mode != ToolChoiceMode::None;
	if (out.tools_active && out.tool_format == ToolCallFormat::None) {
		err = "tool calling is not supported for this model's chat template";
		return 400;
	}

	/* With reasoning enabled the answer may follow one <think>...</think> block, which the grammar admits. */
	GrammarRootOptions root_opts;
	if (out.split_reasoning) {
		root_opts.optional_block_open  = "<think>";
		root_opts.optional_block_close = "</think>";
	}
	std::shared_ptr<const Grammar> grammar;
	if (!spec.gbnf_grammar.empty()) {
		auto g = std::make_shared<Grammar>();
		GbnfCompileOptions gopts;
		gopts.root = root_opts;
		if (build_gbnf_grammar(spec.gbnf_grammar, *g, &err, gopts) != 0)
			return 400;
		grammar = std::move(g);
	} else if (build_request_grammar(out.tools_active, out.tool_format, resolved_tool.variant,
				  *spec.tools, spec.tool_choice, spec.parallel_tool_calls,
				  spec.format, root_opts, grammar, err) != 0) {
		return 400;
	}
	if (grammar)
		out.constraint = std::make_shared<GrammarConstraint>(grammar, token_trie());

	auto job             = std::make_shared<PendingJob>();
	job->req.prompt_cache_key = spec.prompt_cache_key;
	job->req.max_tokens  = spec.max_tokens != 0u ? spec.max_tokens
						     : (opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);
	job->req.temperature = spec.temperature;
	job->req.top_p       = spec.top_p;
	job->req.top_k       = spec.top_k;
	if (spec.stop_sequences)
		job->req.stop_strings = *spec.stop_sequences;
	if (spec.samplers && apply_sampler_fields(*spec.samplers, opts_.engine,
	                                          engine_.config().vocab_size, job->req, err) != 0)
		return 400;
	ThinkingPlan thinking;
	if (const int code =
	            resolve_thinking_plan(spec.thinking_budget_tokens, spec.reasoning_effort,
	                                  spec.enable_thinking, thinking, err);
	    code != 0)
		return code;

	const bool has_images = spec.images && !spec.images->empty();
	const bool has_videos = spec.videos && !spec.videos->empty();
	const bool has_audios = spec.audios && !spec.audios->empty();
	if ((has_images || has_videos) && !engine_.has_vision()) {
		err = kNoVisionMessage;
		return 400;
	}
	if (has_audios && !engine_.has_audio_vlm()) {
		err = kNoAudioVlmMessage;
		return 400;
	}
	uint32_t sys_prefix_len = 0u;
	if (spec.raw_prompt) {
		job->req.prompt_ids = engine_.tokenizer().encode(
			*spec.raw_prompt, engine_.tokenizer().should_add_bos(*spec.raw_prompt));
		if (has_images) {
			const int32_t img_tok = image_placeholder_id(engine_.tokenizer(), engine_.vision_config());
			if (img_tok < 0) {
				err = "image placeholder token not found in vocabulary";
				return 400;
			}
			auto &ids = job->req.prompt_ids;
			if (std::find(ids.begin(), ids.end(), img_tok) == ids.end()) {
				const size_t at = !ids.empty() && ids[0] == engine_.tokenizer().bos_id() ? 1u : 0u;
				ids.insert(ids.begin() + static_cast<std::ptrdiff_t>(at), spec.images->size(), img_tok);
			}
		}
	} else if (engine_.tokenizer().format_messages(
			   engine_.config().arch, *spec.messages, true, spec.enable_thinking,
			   job->req.prompt_ids, &sys_prefix_len,
			   out.tools_active ? spec.chat_tools : nullptr, nullptr, &err) != 0) {
		if (err.empty())
			err = "failed to render chat template";
		return 400;
	}
	job->req.prefix_checkpoint_pos = sys_prefix_len;
	if (has_images || has_videos) {
		std::vector<DecodedImage> empty_imgs;
		std::vector<VisionDetailLevel> empty_img_d;
		std::vector<DecodedVideo> empty_vids;
		std::vector<VisionDetailLevel> empty_vid_d;
		auto &imgs = spec.images ? *spec.images : empty_imgs;
		auto &img_d = spec.image_details ? *spec.image_details : empty_img_d;
		auto &vids = spec.videos ? *spec.videos : empty_vids;
		auto &vid_d = spec.video_details ? *spec.video_details : empty_vid_d;
		if (attach_media(engine_.tokenizer(), engine_.vision_config(), imgs, img_d, vids,
		                 vid_d, job->req, err) != 0)
			return 400;
	}
	if (has_audios) {
		if (attach_vlm_audio(engine_.tokenizer(), engine_.audio_vlm_config(), *spec.audios,
		                     job->req, err) != 0)
			return 400;
	}
	if (job->req.prompt_ids.empty()) {
		err = "formatted prompt is empty";
		return 400;
	}
	if (job->req.prompt_ids.size() > engine_.options().context_len) {
		err = "prompt is too long: " + std::to_string(job->req.prompt_ids.size()) +
		      " tokens exceed the server context_len (" + std::to_string(engine_.options().context_len) + ")";
		return 400;
	}
	if (job->req.prompt_ids.size() > engine_.effective_kv_seq_limit()) {
		err = "prompt is too long: " + std::to_string(job->req.prompt_ids.size()) +
		      " tokens exceed the --kv-pool-tokens capacity (" + std::to_string(engine_.effective_kv_seq_limit()) + ")";
		return 400;
	}
	job->req.cancel_flag = &job->cancel_flag;
	job->req.constraint = compose_thinking_constraint(thinking, spec.enable_thinking,
	                                                  job->req.prompt_ids, out.constraint);
	out.job              = std::move(job);
	return 0;
}

ActiveKeepAwake::Lease CinderServer::keep_awake_lease()
{
	return keep_awake_ ? keep_awake_->acquire_lease() : ActiveKeepAwake::Lease{};
}

int CinderServer::enqueue_and_wait(int fd,
				   const std::shared_ptr<PendingJob> &job,
				   std::string &reject_msg)
{
	reject_msg.clear();
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			reject_msg = "server shutting down";
			return 503;
		}
		if (exclusive_lease_active_) {
			reject_msg = exclusive_pause_reason_.empty()
					     ? "server is paused for an exclusive scope job"
					     : exclusive_pause_reason_;
			return 503;
		}
		if (queue_.size() >= opts_.max_queue) {
			reject_msg = "inference queue full";
			return 503;
		}
		queue_.push_back(job);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	/*
	 * Wait for tokens and completion on the client's own HTTP handler thread,
	 * draining job->token_queue outside job->mu so worker_thread_ never blocks
	 * in ::send() on a slow or stalled client socket. Always wait for job->done
	 * even after cancellation/error so the worker releases the slot cleanly.
	 *
	 * A streaming request that is still queued or prefilling gets a keep-alive frame every
	 * ServerOptions::sse_keepalive_ms of silence, so proxies and client read timeouts see traffic; a failed
	 * write cancels the job. Prefill chunk events are handed to job->on_prefill (return_progress) here too.
	 */
	using Clock = std::chrono::steady_clock;
	const Clock::time_point queued_at = Clock::now();
	const auto keepalive = std::chrono::milliseconds(opts_.sse_keepalive_ms);
	const bool use_ka = opts_.sse_keepalive_ms > 0u && static_cast<bool>(job->on_keepalive);
	const auto poll_period = use_ka ? std::min(std::chrono::milliseconds(25), keepalive)
	                                : std::chrono::milliseconds(25);
	Clock::time_point last_write = queued_at;
	bool first_token = false;
	std::deque<QueuedToken> local_tokens;
	std::deque<PrefillEvent> local_events;
	for (;;) {
		bool is_done = false;
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (job->token_queue.empty() && job->prefill_queue.empty() && !job->done) {
				job->cv.wait_for(jlk, poll_period, [&]() {
					return !job->token_queue.empty() ||
					       !job->prefill_queue.empty() || job->done;
				});
			}
			if (!job->token_queue.empty())
				local_tokens.swap(job->token_queue);
			if (!job->prefill_queue.empty())
				local_events.swap(job->prefill_queue);
			is_done = job->done;
		}

		if (!local_events.empty()) {
			try {
				for (const PrefillEvent &ev : local_events) {
					if (job->cancel_flag.load(std::memory_order_relaxed))
						break;
					if (!first_token && job->on_prefill) {
						job->on_prefill(ev, queued_at);
						last_write = Clock::now();
					}
				}
			} catch (...) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				queue_cv_.notify_one();
			}
			local_events.clear();
		}

		if (!local_tokens.empty()) {
			first_token = true;
			try {
				for (const auto &tk : local_tokens) {
					if (job->cancel_flag.load(std::memory_order_relaxed))
						break;
					if (tk.is_logprob) {
						if (job->on_logprob)
							job->on_logprob(tk.id, tk.logprob);
					} else if (job->on_token) {
						job->on_token(tk.id, tk.piece);
					}
				}
			} catch (...) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				queue_cv_.notify_one();
			}
			local_tokens.clear();
		}

		if (is_done)
			break;

		if (use_ka && !first_token && !job->cancel_flag.load(std::memory_order_relaxed) &&
		    Clock::now() - last_write >= keepalive) {
			last_write = Clock::now();
			bool sent = false;
			try {
				sent = job->on_keepalive();
			} catch (...) {
			}
			if (!sent) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				queue_cv_.notify_one();
			}
		}

		if (!job->cancel_flag.load(std::memory_order_relaxed) && peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			queue_cv_.notify_one();
		}
	}
	return 0;
}

int CinderServer::enqueue_and_wait_many(int fd,
					std::vector<std::shared_ptr<PendingJob>> &jobs,
					std::string &reject_msg,
					const std::function<bool()> &on_keepalive)
{
	reject_msg.clear();
	if (jobs.empty())
		return 0;
	if (jobs.size() == 1u) {
		if (on_keepalive && !jobs[0]->on_keepalive)
			jobs[0]->on_keepalive = on_keepalive;
		return enqueue_and_wait(fd, jobs[0], reject_msg);
	}

	auto wake = std::make_shared<MultiJobWake>();
	for (auto &j : jobs)
		j->multi_wake = wake;

	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			reject_msg = "server shutting down";
			return 503;
		}
		if (exclusive_lease_active_) {
			reject_msg = exclusive_pause_reason_.empty()
					     ? "server is paused for an exclusive scope job"
					     : exclusive_pause_reason_;
			return 503;
		}
		if (queue_.size() + jobs.size() > opts_.max_queue) {
			reject_msg = jobs.size() > opts_.max_queue
					     ? "requested n exceeds server --max-queue"
					     : "inference queue full";
			return 503;
		}
		for (auto &j : jobs)
			queue_.push_back(j);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_all();

	using Clock = std::chrono::steady_clock;
	const Clock::time_point queued_at = Clock::now();
	const auto keepalive = std::chrono::milliseconds(opts_.sse_keepalive_ms);
	const bool use_ka = opts_.sse_keepalive_ms > 0u && static_cast<bool>(on_keepalive);
	const auto poll_period = use_ka ? std::min(std::chrono::milliseconds(25), keepalive)
	                                : std::chrono::milliseconds(25);
	Clock::time_point last_write = queued_at;
	bool any_first_token = false;
	bool cancelled_all = false;
	std::deque<QueuedToken> local_tokens;
	std::deque<PrefillEvent> local_events;

	auto cancel_all = [&]() {
		if (cancelled_all)
			return;
		cancelled_all = true;
		for (auto &j : jobs)
			j->cancel_flag.store(true, std::memory_order_relaxed);
		queue_cv_.notify_all();
	};

	for (;;) {
		bool all_done = true;
		bool any_work = false;
		for (auto &j : jobs) {
			bool j_done = false;
			{
				std::lock_guard<std::mutex> jlk(j->mu);
				if (!j->token_queue.empty())
					local_tokens.swap(j->token_queue);
				if (!j->prefill_queue.empty())
					local_events.swap(j->prefill_queue);
				j_done = j->done;
			}
			if (!j_done)
				all_done = false;
			if (!local_events.empty()) {
				any_work = true;
				try {
					for (const PrefillEvent &ev : local_events) {
						if (j->cancel_flag.load(std::memory_order_relaxed))
							break;
						if (!any_first_token && j->on_prefill) {
							j->on_prefill(ev, queued_at);
							last_write = Clock::now();
						}
					}
				} catch (...) {
					cancel_all();
				}
				local_events.clear();
			}
			if (!local_tokens.empty()) {
				any_work = true;
				any_first_token = true;
				try {
					for (const auto &tk : local_tokens) {
						if (j->cancel_flag.load(std::memory_order_relaxed))
							break;
						if (tk.is_logprob) {
							if (j->on_logprob)
								j->on_logprob(tk.id, tk.logprob);
						} else if (j->on_token) {
							j->on_token(tk.id, tk.piece);
						}
					}
				} catch (...) {
					cancel_all();
				}
				local_tokens.clear();
			}
		}

		if (all_done)
			break;

		if (use_ka && !any_first_token && !cancelled_all &&
		    Clock::now() - last_write >= keepalive) {
			last_write = Clock::now();
			bool sent = false;
			try {
				sent = on_keepalive();
			} catch (...) {
			}
			if (!sent)
				cancel_all();
		}

		if (!cancelled_all && peer_disconnected(fd))
			cancel_all();

		if (!any_work) {
			std::unique_lock<std::mutex> wlk(wake->mu);
			if (!wake->notified)
				wake->cv.wait_for(wlk, poll_period, [&]() { return wake->notified; });
			wake->notified = false;
		}
	}
	return 0;
}

int CinderServer::enqueue_embed_and_wait(int fd,
					 const std::shared_ptr<EmbedJob> &job,
					 std::string &reject_msg)
{
	reject_msg.clear();
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			reject_msg = "server shutting down";
			return 503;
		}
		if (exclusive_lease_active_) {
			reject_msg = exclusive_pause_reason_.empty()
					     ? "server is paused for an exclusive scope job"
					     : exclusive_pause_reason_;
			return 503;
		}
		if (embed_queue_.size() >= opts_.max_queue) {
			reject_msg = "inference queue full";
			return 503;
		}
		embed_queue_.push_back(job);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	/* The worker thread computes; this client thread only waits, watching for a client that went away. */
	for (;;) {
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (!job->done)
				job->cv.wait_for(jlk, std::chrono::milliseconds(25), [&]() { return job->done; });
			if (job->done)
				break;
		}
		if (!job->cancel_flag.load(std::memory_order_relaxed) && peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			queue_cv_.notify_one();
		}
	}
	return 0;
}

void CinderServer::run_embed_job(const std::shared_ptr<EmbedJob> &job)
{
	embedding_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	/* The engine is idle while an embedding runs on slot 0: report the server busy for the whole job. */
	active_requests_.store(1u, std::memory_order_relaxed);
	int rc = 0;
	std::string err;
	uint64_t tokens = 0u;
	job->out.assign(job->inputs.size(), {});
	for (size_t i = 0u; i < job->inputs.size(); i++) {
		if (stop_requested_.load(std::memory_order_acquire)) {
			rc  = -ECANCELED;
			err = "server shutting down";
			break;
		}
		if (job->cancel_flag.load(std::memory_order_relaxed)) {
			rc  = -ECANCELED;
			err = "request cancelled";
			break;
		}
		std::string ierr;
		const std::vector<int32_t> *tids =
			(i < job->token_type_ids.size() && !job->token_type_ids[i].empty())
				? &job->token_type_ids[i]
				: nullptr;
		rc = engine_.embed_sequence(job->inputs[i], job->pool, job->l2_normalize,
		                            job->out[i], &ierr, tids);
		if (rc != 0) {
			err = ierr.empty() ? "embedding failed" : ierr;
			break;
		}
		tokens += job->inputs[i].size();
	}
	if (rc == 0)
		prompt_tokens_total_.fetch_add(tokens, std::memory_order_relaxed);
	/* Idle again before the client is released: a status poll right after the response must not see a stale 1. */
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc   = rc;
		job->err  = err;
		job->done = true;
	}
	job->cv.notify_all();
}

int CinderServer::enqueue_rerank_and_wait(int fd, const std::shared_ptr<RerankJob> &job,
                                          std::string &reject_msg)
{
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			reject_msg = "server shutting down";
			return 503;
		}
		if (exclusive_lease_active_) {
			reject_msg = exclusive_pause_reason_.empty()
			                     ? "server is paused for an exclusive scope job"
			                     : exclusive_pause_reason_;
			return 503;
		}
		if (rerank_queue_.size() >= opts_.max_queue) {
			reject_msg = "inference queue full";
			return 503;
		}
		rerank_queue_.push_back(job);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	for (;;) {
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (!job->done)
				job->cv.wait_for(jlk, std::chrono::milliseconds(25),
				                 [&]() { return job->done; });
			if (job->done)
				break;
		}
		if (!job->cancel_flag.load(std::memory_order_relaxed) && peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			queue_cv_.notify_one();
		}
	}
	return 0;
}

void CinderServer::run_rerank_job(const std::shared_ptr<RerankJob> &job)
{
	rerank_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	active_requests_.store(1u, std::memory_order_relaxed);
	int rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc = -ECANCELED;
		err = "server shutting down";
	} else if (job->cancel_flag.load(std::memory_order_relaxed)) {
		rc = -ECANCELED;
		err = "request cancelled";
	} else {
		RerankOptions ro = job->opts;
		ro.cancel_flag = &job->cancel_flag;
		rc = engine_.rerank_documents(job->query, job->documents, ro, job->out, &err);
	}
	if (rc == 0)
		prompt_tokens_total_.fetch_add(job->out.prompt_tokens, std::memory_order_relaxed);
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc = rc;
		job->err = err;
		job->done = true;
	}
	job->cv.notify_all();
}

int CinderServer::enqueue_audio_and_wait(int fd, const std::shared_ptr<AudioJob> &job,
                                         const std::function<bool(const std::string &)> &on_delta,
                                         const std::function<bool()> &on_keepalive,
                                         std::string &reject_msg)
{
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			reject_msg = "server shutting down";
			return 503;
		}
		if (exclusive_lease_active_) {
			reject_msg = exclusive_pause_reason_.empty()
			                     ? "server is paused for an exclusive scope job"
			                     : exclusive_pause_reason_;
			return 503;
		}
		if (audio_queue_.size() >= opts_.max_queue) {
			reject_msg = "inference queue full";
			return 503;
		}
		audio_queue_.push_back(job);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	auto last_wire = std::chrono::steady_clock::now();
	for (;;) {
		std::deque<std::string> deltas;
		bool is_done = false;
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (!job->done && job->delta_queue.empty()) {
				job->cv.wait_for(jlk, std::chrono::milliseconds(25), [&]() {
					return job->done || !job->delta_queue.empty();
				});
			}
			deltas.swap(job->delta_queue);
			is_done = job->done;
		}
		if (on_delta && !job->cancel_flag.load(std::memory_order_relaxed)) {
			for (const std::string &d : deltas) {
				if (!on_delta(d)) {
					job->cancel_flag.store(true, std::memory_order_relaxed);
					queue_cv_.notify_one();
					break;
				}
				last_wire = std::chrono::steady_clock::now();
			}
			if (!is_done && opts_.sse_keepalive_ms > 0u && deltas.empty() &&
			    on_keepalive && !job->cancel_flag.load(std::memory_order_relaxed)) {
				const auto now = std::chrono::steady_clock::now();
				const auto elapsed_ms =
					std::chrono::duration_cast<std::chrono::milliseconds>(
						now - last_wire)
						.count();
				if (elapsed_ms >= static_cast<int64_t>(opts_.sse_keepalive_ms)) {
					if (!on_keepalive()) {
						job->cancel_flag.store(true,
						                       std::memory_order_relaxed);
						queue_cv_.notify_one();
					} else {
						last_wire = now;
					}
				}
			}
		}
		if (is_done)
			break;
		if (!job->cancel_flag.load(std::memory_order_relaxed) && peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			queue_cv_.notify_one();
		}
	}
	return 0;
}

void CinderServer::run_audio_job(const std::shared_ptr<AudioJob> &job)
{
	requests_total_.fetch_add(1u, std::memory_order_relaxed);
	audio_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	active_requests_.store(1u, std::memory_order_relaxed);
	const auto t0 = std::chrono::steady_clock::now();

	int rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc = -ECANCELED;
		err = "server shutting down";
	} else if (job->cancel_flag.load(std::memory_order_relaxed)) {
		rc = -ECANCELED;
		err = "request cancelled";
	} else if (!stt_engine_) {
		rc = -ENODEV;
		err = "speech-to-text engine not ready";
	} else {
		SttRequest sreq = job->req;
		sreq.on_text_delta = [this, job](std::string_view delta) -> bool {
			gpu_watchdog_.heartbeat();
			if (stop_requested_.load(std::memory_order_acquire) ||
			    job->cancel_flag.load(std::memory_order_relaxed))
				return false;
			if (!delta.empty()) {
				std::lock_guard<std::mutex> jlk(job->mu);
				job->delta_queue.emplace_back(delta.data(), delta.size());
			}
			job->cv.notify_all();
			return true;
		};
		rc = stt_engine_->transcribe(job->audio.pcm.data(), job->audio.pcm.size(), sreq,
		                             job->result, &err);
	}

	const auto t1 = std::chrono::steady_clock::now();
	const uint64_t dur_us = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
	request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
	if (rc == 0)
		output_tokens_total_.fetch_add(job->result.decode_tokens,
		                               std::memory_order_relaxed);
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc = rc;
		job->err = std::move(err);
		job->done = true;
	}
	job->cv.notify_all();
}

int CinderServer::enqueue_tts_and_wait(
	int fd, const std::shared_ptr<TtsJob> &job,
	const std::function<bool(const std::vector<float> &)> &on_pcm_chunk,
	std::string &reject_msg)
{
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			reject_msg = "server shutting down";
			return 503;
		}
		if (exclusive_lease_active_) {
			reject_msg = exclusive_pause_reason_.empty()
			                     ? "server is paused for an exclusive scope job"
			                     : exclusive_pause_reason_;
			return 503;
		}
		if (tts_queue_.size() >= opts_.max_queue) {
			reject_msg = "inference queue full";
			return 503;
		}
		tts_queue_.push_back(job);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	for (;;) {
		std::deque<std::vector<float>> chunks;
		bool is_done = false;
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (!job->done && job->pcm_queue.empty()) {
				job->cv.wait_for(jlk, std::chrono::milliseconds(25), [&]() {
					return job->done || !job->pcm_queue.empty();
				});
			}
			chunks.swap(job->pcm_queue);
			is_done = job->done;
		}
		if (on_pcm_chunk && !job->cancel_flag.load(std::memory_order_relaxed)) {
			for (const std::vector<float> &c : chunks) {
				if (!on_pcm_chunk(c)) {
					job->cancel_flag.store(true, std::memory_order_relaxed);
					queue_cv_.notify_one();
					break;
				}
			}
		}
		if (is_done)
			break;
		if (!job->cancel_flag.load(std::memory_order_relaxed) && peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			queue_cv_.notify_one();
		}
	}
	return 0;
}

void CinderServer::run_tts_job(const std::shared_ptr<TtsJob> &job)
{
	requests_total_.fetch_add(1u, std::memory_order_relaxed);
	tts_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	active_requests_.store(1u, std::memory_order_relaxed);
	const auto t0 = std::chrono::steady_clock::now();

	int rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc = -ECANCELED;
		err = "server shutting down";
	} else if (job->cancel_flag.load(std::memory_order_relaxed)) {
		rc = -ECANCELED;
		err = "request cancelled";
	} else if (!tts_engine_ || !tts_engine_->is_ready()) {
		rc = -ENODEV;
		err = "TTS engine not ready";
	} else if (job->register_voice) {
		rc = tts_engine_->register_voice_profile(
			job->register_voice_name, job->req.ref_audio_pcm_24k.data(),
			job->req.ref_audio_pcm_24k.size(), job->req.ref_text,
			job->req.x_vector_only, &err);
	} else {
		TtsRequest treq = job->req;
		treq.should_cancel = [this, job]() -> bool {
			gpu_watchdog_.heartbeat();
			return stop_requested_.load(std::memory_order_acquire) ||
			       job->cancel_flag.load(std::memory_order_relaxed);
		};
		if (job->streaming) {
			treq.on_pcm_chunk = [this, job](const float *pcm, size_t n) -> bool {
				gpu_watchdog_.heartbeat();
				if (stop_requested_.load(std::memory_order_acquire) ||
				    job->cancel_flag.load(std::memory_order_relaxed))
					return false;
				if (pcm && n > 0u) {
					std::vector<float> copy(pcm, pcm + n);
					std::lock_guard<std::mutex> jlk(job->mu);
					job->pcm_queue.push_back(std::move(copy));
				}
				job->cv.notify_all();
				return true;
			};
		}
		rc = tts_engine_->synthesize(treq, job->result, &err);
	}

	const auto t1 = std::chrono::steady_clock::now();
	const uint64_t dur_us = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
	request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
	if (rc == 0)
		output_tokens_total_.fetch_add(job->result.n_codec_frames,
		                               std::memory_order_relaxed);
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc = rc;
		job->err = std::move(err);
		job->done = true;
	}
	job->cv.notify_all();
}

int CinderServer::run_exclusive_engine_task(std::function<int(DualGpuEngine &, std::string *)> fn,
                                            std::atomic<bool> *cancel_flag, std::string *err,
                                            bool arm_watchdog)
{
	if (!fn) {
		if (err)
			*err = "null exclusive task";
		return -EINVAL;
	}
	if (stop_requested_.load(std::memory_order_acquire) ||
	    phase_.load(std::memory_order_acquire) != Phase::Ready) {
		if (err)
			*err = "server not ready";
		return -ECANCELED;
	}
	if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
		if (err)
			*err = "task cancelled";
		return -ECANCELED;
	}

	auto task = std::make_shared<ExclusiveTask>();
	task->fn = std::move(fn);
	task->cancel_flag = cancel_flag;
	task->arm_watchdog = arm_watchdog;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire)) {
			if (err)
				*err = "server shutting down";
			return -ECANCELED;
		}
		if (phase_.load(std::memory_order_acquire) != Phase::Ready) {
			if (err)
				*err = "server not ready";
			return -ECANCELED;
		}
		if (exclusive_lease_active_) {
			if (err) {
				*err = !exclusive_pause_reason_.empty()
					       ? exclusive_pause_reason_
					       : "server paused for background scope job";
			}
			return -EBUSY;
		}
		if (exclusive_queue_.size() >= opts_.max_queue) {
			if (err)
				*err = "server busy: lookup queue full";
			return -EBUSY;
		}
		exclusive_queue_.push_back(task);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	std::unique_lock<std::mutex> tlk(task->mu);
	while (!task->done) {
		if (stop_requested_.load(std::memory_order_acquire) ||
		    (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
			queue_cv_.notify_one();
		}
		task->cv.wait_for(tlk, std::chrono::milliseconds(50));
	}
	if (err && !task->err.empty())
		*err = task->err;
	return task->rc;
}

int CinderServer::run_exclusive_lease_task(const std::string &pause_reason,
					   std::function<int(DualGpuEngine &, std::string *)> fn,
					   std::atomic<bool> *cancel_flag,
					   std::string *err)
{
	if (!fn) {
		if (err)
			*err = "null exclusive lease task";
		return -EINVAL;
	}
	if (stop_requested_.load(std::memory_order_acquire) ||
	    phase_.load(std::memory_order_acquire) != Phase::Ready) {
		if (err)
			*err = "server not ready";
		return -ECANCELED;
	}
	if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
		if (err)
			*err = "task cancelled";
		return -ECANCELED;
	}

	struct LeaseGuard {
		CinderServer *srv = nullptr;
		~LeaseGuard()
		{
			if (!srv)
				return;
			{
				std::lock_guard<std::mutex> lk(srv->queue_mu_);
				srv->exclusive_lease_active_ = false;
				srv->exclusive_pause_reason_.clear();
			}
			srv->queue_cv_.notify_all();
		}
	};

	auto task         = std::make_shared<ExclusiveTask>();
	task->fn          = std::move(fn);
	task->cancel_flag = cancel_flag;

	LeaseGuard lease_guard;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			if (err)
				*err = "server shutting down";
			return -ECANCELED;
		}
		if (exclusive_lease_active_) {
			if (err)
				*err = "server busy: another exclusive scope lease is already active";
			return -EBUSY;
		}
		exclusive_lease_active_ = true;
		exclusive_pause_reason_ = pause_reason.empty()
						  ? "server is paused for an exclusive scope job"
						  : pause_reason;
		lease_guard.srv         = this;
		exclusive_lease_task_   = task;
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	std::unique_lock<std::mutex> tlk(task->mu);
	while (!task->done) {
		if (stop_requested_.load(std::memory_order_acquire) ||
		    (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
			queue_cv_.notify_one();
		}
		task->cv.wait_for(tlk, std::chrono::milliseconds(20));
	}
	if (err && !task->err.empty())
		*err = task->err;
	return task->rc;
}

int CinderServer::run_internal_generate(const GenerateRequest &req,
					std::string &text_out,
					std::string *err)
{
	text_out.clear();
	if (stop_requested_.load(std::memory_order_acquire) ||
	    phase_.load(std::memory_order_acquire) != Phase::Ready) {
		if (err)
			*err = "server not ready";
		return -ECANCELED;
	}
	if (req.cancel_flag && req.cancel_flag->load(std::memory_order_relaxed)) {
		if (err)
			*err = "generation cancelled";
		return -ECANCELED;
	}
	if (req.prompt_ids.empty()) {
		if (err)
			*err = "empty prompt";
		return -EINVAL;
	}

	auto job = std::make_shared<PendingJob>();
	job->req = req;
	job->req.cancel_flag = &job->cancel_flag;

	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			if (err)
				*err = "server shutting down";
			return -ECANCELED;
		}
		if (exclusive_lease_active_) {
			if (err) {
				*err = !exclusive_pause_reason_.empty()
					       ? exclusive_pause_reason_
					       : "server is paused for an exclusive scope job";
			}
			return -EBUSY;
		}
		queue_.push_back(job);
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	std::deque<QueuedToken> local_tokens;
	for (;;) {
		if (stop_requested_.load(std::memory_order_acquire) ||
		    (req.cancel_flag && req.cancel_flag->load(std::memory_order_relaxed))) {
			if (!job->cancel_flag.exchange(true, std::memory_order_relaxed))
				queue_cv_.notify_one();
		}

		bool is_done = false;
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (job->token_queue.empty() && !job->done) {
				job->cv.wait_for(jlk, std::chrono::milliseconds(20), [&]() {
					return !job->token_queue.empty() || job->done;
				});
			}
			if (!job->token_queue.empty())
				local_tokens.swap(job->token_queue);
			is_done = job->done;
		}

		for (const auto &tk : local_tokens) {
			if (tk.is_logprob)
				continue;
			if (tk.id < 0 || !engine_.tokenizer().is_eos(tk.id))
				text_out.append(tk.piece);
		}
		local_tokens.clear();
		if (is_done)
			break;
	}

	if (job->rc != 0) {
		if (err && !job->err.empty())
			*err = job->err;
		return job->rc;
	}
	const bool caller_cancelled =
	    stop_requested_.load(std::memory_order_acquire) ||
	    (req.cancel_flag && req.cancel_flag->load(std::memory_order_relaxed));
	if (job->stats.cancelled || caller_cancelled) {
		if (err)
			*err = "generation cancelled";
		return -ECANCELED;
	}
	if (job->cancel_flag.load(std::memory_order_relaxed)) {
		if (err)
			*err = "internal generation token queue overflow";
		return -EIO;
	}
	return 0;
}

void CinderServer::execute_exclusive_task(const std::shared_ptr<ExclusiveTask> &task)
{
	active_requests_.store(1u, std::memory_order_relaxed);
	int         rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc  = -ECANCELED;
		err = "server shutting down";
	} else if (task->cancel_flag && task->cancel_flag->load(std::memory_order_relaxed)) {
		rc  = -ECANCELED;
		err = "task cancelled";
	} else {
		rc = task->fn(engine_, &err);
	}
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(task->mu);
		task->rc   = rc;
		task->err  = std::move(err);
		task->done = true;
	}
	task->cv.notify_all();
}

void CinderServer::handle_embeddings(int fd, const std::string &body)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;
	if (reject_explicit_lora_selection(fd, j, ApiErrorStyle::OpenAi, "/v1/embeddings"))
		return;

	const uint32_t embed_dim = engine_.embedding_dim();
	const uint32_t vocab = engine_.config().vocab_size;
	const uint32_t max_len =
		std::min(engine_.options().context_len, engine_.effective_kv_seq_limit());

	const JsonValue *in = j.find("input");
	if (!in || in->is_null()) {
		send_json_error(fd, 400,
				"missing 'input': a string, an array of strings, an array of token ids or an array of token id arrays");
		return;
	}
	auto job = std::make_shared<EmbedJob>();
	job->pool = EmbedPoolMode::Auto;
	job->l2_normalize = engine_.config().encoder.normalize_embeddings;
	std::string perr;
	if (parse_embedding_input(*in, engine_.tokenizer(), engine_.config(), max_len, vocab,
	                          job->inputs, job->token_type_ids, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	uint64_t prompt_tokens = 0u;
	for (const std::vector<int32_t> &ids : job->inputs) {
		if (ids.size() > engine_.options().context_len) {
			send_json_error(fd, 400, "an input exceeds the model context (context_len=" +
						 std::to_string(engine_.options().context_len) + " tokens)");
			return;
		}
		if (ids.size() > engine_.effective_kv_seq_limit()) {
			send_json_error(fd, 400,
			                engine_.config().is_bidirectional()
			                        ? "an input exceeds the model max sequence length"
			                        : "an input exceeds --kv-pool-tokens capacity");
			return;
		}
		prompt_tokens += ids.size();
	}

	bool base64 = false;
	if (const JsonValue *ef = j.find("encoding_format"); ef && !ef->is_null()) {
		if (!ef->is_string() || (ef->as_string() != "float" && ef->as_string() != "base64")) {
			send_json_error(fd, 400, "'encoding_format' must be \"float\" or \"base64\"");
			return;
		}
		base64 = (ef->as_string() == "base64");
	}
	uint32_t dims = embed_dim;
	if (const JsonValue *dv = j.find("dimensions"); dv && !dv->is_null()) {
		int64_t v = 0;
		if (!json_integer(*dv, v) || v < 1 || v > static_cast<int64_t>(embed_dim)) {
			send_json_error(fd, 400,
			                "'dimensions' must be an integer between 1 and " +
			                        std::to_string(embed_dim));
			return;
		}
		dims = static_cast<uint32_t>(v);
	}
	if (const JsonValue *pv = j.find("pooling"); pv && !pv->is_null()) {
		if (!pv->is_string() || (pv->as_string() != "auto" && pv->as_string() != "mean" &&
		                         pv->as_string() != "last" && pv->as_string() != "cls")) {
			send_json_error(
				fd, 400,
				"'pooling' must be \"auto\", \"mean\", \"last\" or \"cls\"");
			return;
		}
		const std::string &ps = pv->as_string();
		if (ps == "auto")
			job->pool = EmbedPoolMode::Auto;
		else if (ps == "last")
			job->pool = EmbedPoolMode::LastToken;
		else if (ps == "cls")
			job->pool = EmbedPoolMode::Cls;
		else
			job->pool = EmbedPoolMode::Mean;
	}

	std::string reject_msg;
	if (int rej = enqueue_embed_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable", "service_unavailable");
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ECANCELED) {
			if (!job->cancel_flag.load(std::memory_order_relaxed))
				send_json_error(fd, 503, job->err.empty() ? "request cancelled" : job->err, "service_unavailable");
		} else if (job->rc == -ENOTSUP) {
			send_json_error(fd, 501, "embeddings are not supported by this model or backend", "server_error");
		} else if (job->rc == -EINVAL || job->rc == -ENOSPC) {
			send_json_error(fd, 400, job->err.empty() ? "invalid embedding input" : job->err);
		} else {
			send_json_error(fd, 500, job->err.empty() ? "embedding failed" : job->err, "server_error");
		}
		return;
	}

	std::string out = R"({"object":"list","data":[)";
	char num[32];
	for (size_t i = 0u; i < job->out.size(); i++) {
		std::vector<float> &v = job->out[i];
		if (v.size() != embed_dim) {
			send_json_error(fd, 500, "embedding has an unexpected size", "server_error");
			return;
		}
		if (dims < embed_dim) {
			/* Matryoshka: keep the leading `dims` values and re-normalize when normalization is enabled. */
			v.resize(dims);
			if (job->l2_normalize)
				encoder_l2_normalize(v);
		}
		for (float x : v) {
			if (!std::isfinite(x)) {
				send_json_error(fd, 500, "the model produced a non-finite embedding", "server_error");
				return;
			}
		}
		if (i != 0u)
			out.push_back(',');
		out += R"({"object":"embedding","index":)" + std::to_string(i) + R"(,"embedding":)";
		if (base64) {
			std::vector<uint8_t> bytes(v.size() * 4u);
			for (size_t k = 0u; k < v.size(); k++) {
				uint32_t u = 0u;
				std::memcpy(&u, &v[k], sizeof(u));
				bytes[4u * k + 0u] = static_cast<uint8_t>(u & 0xFFu);
				bytes[4u * k + 1u] = static_cast<uint8_t>((u >> 8) & 0xFFu);
				bytes[4u * k + 2u] = static_cast<uint8_t>((u >> 16) & 0xFFu);
				bytes[4u * k + 3u] = static_cast<uint8_t>((u >> 24) & 0xFFu);
			}
			out.push_back('"');
			out += base64_encode(bytes.data(), bytes.size());
			out.push_back('"');
		} else {
			out.push_back('[');
			for (size_t k = 0u; k < v.size(); k++) {
				if (k != 0u)
					out.push_back(',');
				const int n = std::snprintf(num, sizeof(num), "%.9g", static_cast<double>(v[k]));
				out.append(num, static_cast<size_t>(n > 0 ? n : 0));
			}
			out.push_back(']');
		}
		out.push_back('}');
	}
	out += R"(],"model":)";
	json_append_escaped(out, model_alias_);
	out += R"(,"usage":{"prompt_tokens":)" + std::to_string(prompt_tokens) + R"(,"total_tokens":)" +
	       std::to_string(prompt_tokens) + "}}";
	send_http_response(fd, 200, "application/json", out);
}

void CinderServer::handle_rerank(int fd, const std::string &body)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;
	if (reject_explicit_lora_selection(fd, j, ApiErrorStyle::OpenAi, "/v1/rerank"))
		return;

	if (engine_.model_task() == ModelTask::Embedding) {
		send_json_error(fd, 400, "model does not support reranking");
		return;
	}

	const JsonValue *qv = j.find("query");
	if (!qv || !qv->is_string() || qv->as_string().empty()) {
		send_json_error(fd, 400, "missing non-empty string 'query'");
		return;
	}
	const JsonValue *dv = j.find("documents");
	if (!dv || !dv->is_array()) {
		send_json_error(fd, 400, "missing array 'documents'");
		return;
	}
	const JsonValue::Array &docs_arr = dv->as_array();
	if (docs_arr.size() > kMaxRerankDocs) {
		send_json_error(fd, 400,
		                "'documents' accepts at most " + std::to_string(kMaxRerankDocs) +
		                        " entries (got " + std::to_string(docs_arr.size()) + ")");
		return;
	}

	auto job = std::make_shared<RerankJob>();
	job->query = qv->as_string();
	job->documents.reserve(docs_arr.size());
	for (const JsonValue &d : docs_arr) {
		if (d.is_string()) {
			job->documents.push_back(d.as_string());
		} else if (d.is_object()) {
			const JsonValue *tv = d.find("text");
			if (!tv || !tv->is_string()) {
				send_json_error(fd, 400,
				                "each object in 'documents' must have a string "
				                "'text' field");
				return;
			}
			job->documents.push_back(tv->as_string());
		} else {
			send_json_error(fd, 400,
			                "each entry in 'documents' must be a string or an object "
			                "with 'text'");
			return;
		}
	}

	size_t top_n = job->documents.size();
	if (const JsonValue *tn = j.find("top_n"); tn && !tn->is_null()) {
		int64_t v = 0;
		if (!json_integer(*tn, v) || v < 1) {
			send_json_error(fd, 400, "'top_n' must be an integer >= 1");
			return;
		}
		top_n = std::min<size_t>(static_cast<size_t>(v), job->documents.size());
	}

	bool return_documents = false;
	if (const JsonValue *rd = j.find("return_documents"); rd && !rd->is_null()) {
		if (!rd->is_bool()) {
			send_json_error(fd, 400, "'return_documents' must be a boolean");
			return;
		}
		return_documents = rd->as_bool(false);
	}
	if (const JsonValue *iv = j.find("instruction"); iv && !iv->is_null()) {
		if (!iv->is_string()) {
			send_json_error(fd, 400, "'instruction' must be a string");
			return;
		}
		job->opts.instruction = iv->as_string();
	}
	if (const JsonValue *rs = j.find("raw_scores"); rs && !rs->is_null()) {
		if (!rs->is_bool()) {
			send_json_error(fd, 400, "'raw_scores' must be a boolean");
			return;
		}
		job->opts.raw_scores = rs->as_bool(false);
	}

	if (job->documents.empty()) {
		rerank_requests_total_.fetch_add(1u, std::memory_order_relaxed);
		std::string out = R"({"model":)";
		json_append_escaped(out, model_alias_);
		out += R"(,"results":[],"usage":{"prompt_tokens":0,"total_tokens":0}})";
		send_http_response(fd, 200, "application/json", out);
		return;
	}

	std::string reject_msg;
	if (int rej = enqueue_rerank_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                "service_unavailable");
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ECANCELED) {
			if (!job->cancel_flag.load(std::memory_order_relaxed))
				send_json_error(fd, 503,
				                job->err.empty() ? "request cancelled" : job->err,
				                "service_unavailable");
		} else if (job->rc == -ENOTSUP) {
			send_json_error(fd, 400,
			                job->err.empty() ? "model does not support reranking"
			                                 : job->err);
		} else if (job->rc == -EINVAL || job->rc == -ENOSPC) {
			send_json_error(fd, 400,
			                job->err.empty() ? "invalid rerank request" : job->err);
		} else {
			send_json_error(fd, 500, job->err.empty() ? "rerank failed" : job->err,
			                "server_error");
		}
		return;
	}

	if (job->out.scores.size() != job->documents.size()) {
		send_json_error(fd, 500, "rerank produced an unexpected score count",
		                "server_error");
		return;
	}
	std::vector<size_t> order(job->documents.size());
	for (size_t i = 0u; i < order.size(); i++) {
		if (!std::isfinite(job->out.scores[i])) {
			send_json_error(fd, 500, "the model produced a non-finite rerank score",
			                "server_error");
			return;
		}
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
		if (job->out.scores[a] != job->out.scores[b])
			return job->out.scores[a] > job->out.scores[b];
		return a < b;
	});
	if (top_n < order.size())
		order.resize(top_n);

	std::string out = R"({"model":)";
	json_append_escaped(out, model_alias_);
	out += R"(,"results":[)";
	char num[32];
	for (size_t k = 0u; k < order.size(); k++) {
		const size_t idx = order[k];
		if (k != 0u)
			out.push_back(',');
		out += R"({"index":)" + std::to_string(idx) + R"(,"relevance_score":)";
		const int n = std::snprintf(num, sizeof(num), "%.9g",
		                            static_cast<double>(job->out.scores[idx]));
		out.append(num, static_cast<size_t>(n > 0 ? n : 0));
		if (return_documents) {
			out += R"(,"document":{"text":)";
			json_append_escaped(out, job->documents[idx]);
			out.push_back('}');
		}
		out.push_back('}');
	}
	out += R"(],"usage":{"prompt_tokens":)" + std::to_string(job->out.prompt_tokens) +
	       R"(,"total_tokens":)" + std::to_string(job->out.prompt_tokens) + "}}";
	send_http_response(fd, 200, "application/json", out);
}

void CinderServer::handle_audio_transcription(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers, bool translate)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), "service_unavailable");
		return;
	}
	if (!audio_capable_.load(std::memory_order_acquire)) {
		send_json_error(
			fd, 400,
			"loaded model is not a speech-to-text model (load a Whisper or Parakeet "
			"checkpoint to use /v1/audio/transcriptions or /v1/audio/translations)");
		return;
	}
	if (!stt_engine_) {
		send_json_error(fd, 503, "speech-to-text engine not ready", "service_unavailable");
		return;
	}
	if (translate && !stt_engine_->supports_translation()) {
		send_json_error(fd, 400,
		                "loaded model does not support speech translation (Parakeet TDT "
		                "checkpoints "
		                "only support /v1/audio/transcriptions)");
		return;
	}

	auto ct_it = headers.find("content-type");
	if (ct_it == headers.end()) {
		send_json_error(fd, 400, "missing Content-Type: multipart/form-data header");
		return;
	}
	std::string boundary;
	std::string perr;
	if (parse_multipart_content_type(ct_it->second, boundary, &perr) != 0) {
		send_json_error(fd, 400, perr.empty() ? "invalid multipart Content-Type" : perr);
		return;
	}
	std::vector<MultipartPart> parts;
	if (parse_multipart_form_data(body, boundary, parts, &perr) != 0) {
		send_json_error(fd, 400, perr.empty() ? "invalid multipart/form-data body" : perr);
		return;
	}

	const MultipartPart *file_part = nullptr;
	std::string language;
	std::string prompt;
	std::string response_format = "json";
	float temperature = 0.0f;
	bool stream = false;

	for (const MultipartPart &p : parts) {
		if (p.name == "file") {
			file_part = &p;
		} else if (p.name == "language") {
			language.assign(p.data.data(), p.data.size());
		} else if (p.name == "prompt") {
			prompt.assign(p.data.data(), p.data.size());
		} else if (p.name == "response_format") {
			response_format.assign(p.data.data(), p.data.size());
		} else if (p.name == "temperature") {
			const std::string ts(p.data.data(), p.data.size());
			char *endp = nullptr;
			errno = 0;
			const float v = std::strtof(ts.c_str(), &endp);
			if (ts.empty() || errno != 0 || !endp || *endp != '\0' ||
			    !std::isfinite(v) || v < 0.0f || v > 1.0f) {
				send_json_error(
					fd, 400,
					"temperature must be a finite number in [0.0, 1.0]");
				return;
			}
			temperature = v;
		} else if (p.name == "stream") {
			const std::string sv = lower_ascii(trim_ws(p.data));
			if (sv == "true" || sv == "1") {
				stream = true;
			} else if (sv == "false" || sv == "0" || sv.empty()) {
				stream = false;
			} else {
				send_json_error(fd, 400, "stream must be 'true' or 'false'");
				return;
			}
		} else if (p.name == "timestamp_granularities[]" ||
		           p.name == "timestamp_granularities") {
			const std::string g = lower_ascii(trim_ws(p.data));
			if (g == "word") {
				send_json_error(
					fd, 400,
					"timestamp_granularities[]=word is not supported (only "
					"'segment' is supported)");
				return;
			}
			if (g != "segment") {
				send_json_error(fd, 400,
				                "unsupported timestamp granularity '" + g +
				                        "' (only 'segment' is supported)");
				return;
			}
		}
	}

	if (!file_part || file_part->data.empty()) {
		send_json_error(fd, 400, "missing non-empty 'file' part in multipart/form-data");
		return;
	}
	if (file_part->data.size() > opts_.engine.max_audio_bytes) {
		send_json_error(fd, 413,
		                "audio file exceeds max_audio_bytes (" +
		                        std::to_string(opts_.engine.max_audio_bytes) + " bytes)",
		                "payload_too_large");
		return;
	}
	if (response_format != "json" && response_format != "text" && response_format != "srt" &&
	    response_format != "vtt" && response_format != "verbose_json") {
		send_json_error(fd, 400,
		                "unsupported response_format '" + response_format +
		                        "' (expected json, text, srt, vtt, or verbose_json)");
		return;
	}
	if (stream && (response_format == "srt" || response_format == "vtt" ||
	               response_format == "verbose_json")) {
		send_json_error(fd, 400,
		                "stream=true is not supported with response_format='" +
		                        response_format +
		                        "' (streaming only supports 'json' or 'text')");
		return;
	}

	std::string norm_lang;
	if (!translate && !language.empty()) {
		norm_lang = whisper_normalize_language(language);
		if (norm_lang.empty()) {
			if (std::strcmp(stt_engine_->arch_name(), "whisper") == 0) {
				send_json_error(fd, 400,
				                "unsupported Whisper language '" + language + "'");
				return;
			}
			norm_lang = language;
		}
	}

	auto job = std::make_shared<AudioJob>();
	AudioDecodeOptions dopt{};
	dopt.target_sample_rate = stt_engine_->sample_rate();
	dopt.max_raw_bytes = opts_.engine.max_audio_bytes;
	dopt.max_duration_sec = opts_.engine.max_audio_seconds;
	std::string derr;
	const int drc = audio_decode_bytes(
		reinterpret_cast<const uint8_t *>(file_part->data.data()), file_part->data.size(),
		file_part->filename, dopt, job->audio, &derr);
	if (drc != 0) {
		if (drc == -EFBIG) {
			send_json_error(fd, 413,
			                derr.empty() ? "audio exceeds configured size/duration cap"
			                             : derr,
			                "payload_too_large");
		} else {
			send_json_error(fd, 400,
			                derr.empty() ? "failed to decode audio payload" : derr);
		}
		return;
	}

	job->req.language = std::move(norm_lang);
	job->req.prompt = std::move(prompt);
	job->req.translate = translate;
	job->req.temperature = temperature;

	SseStream sse{fd, job->cancel_flag};
	std::function<bool(const std::string &)> on_delta;
	std::function<bool()> on_keepalive;
	if (stream) {
		on_delta = [&](const std::string &d) -> bool {
			JsonValue ev = JsonValue::make_object();
			ev["type"] = "transcript.text.delta";
			ev["delta"] = d;
			const std::string frame =
				"event: transcript.text.delta\ndata: " + json_stringify(ev) +
				"\n\n";
			return sse.send_raw(frame);
		};
		on_keepalive = [&]() -> bool { return sse.send_keepalive_comment(); };
	}

	std::string reject_msg;
	if (int rej = enqueue_audio_and_wait(fd, job, on_delta, on_keepalive, reject_msg);
	    rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                "service_unavailable");
		return;
	}

	if (job->rc != 0) {
		if (job->cancel_flag.load(std::memory_order_relaxed) || (stream && !sse.ok)) {
			if (stream)
				sse.finish_eof();
			return;
		}
		int status = 500;
		const char *etype = "server_error";
		std::string msg = job->err;
		if (job->rc == -ECANCELED || job->rc == -ENODEV) {
			status = 503;
			etype = "service_unavailable";
			if (msg.empty())
				msg = "request cancelled";
		} else if (job->rc == -EINVAL) {
			status = 400;
			etype = "invalid_request_error";
			if (msg.empty())
				msg = "invalid transcription request";
		} else {
			if (msg.empty())
				msg = "transcription failed";
		}
		if (stream && sse.started)
			sse.send_error_and_finish(msg, etype);
		else
			send_json_error(fd, status, msg, etype);
		return;
	}

	if (stream) {
		if (!job->cancel_flag.load(std::memory_order_relaxed) && sse.ok) {
			JsonValue done = JsonValue::make_object();
			done["type"] = "transcript.text.done";
			done["text"] = job->result.text;
			const std::string frame =
				"event: transcript.text.done\ndata: " + json_stringify(done) +
				"\n\n";
			(void)sse.send_raw(frame);
		}
		sse.finish_eof();
		return;
	}

	if (response_format == "json") {
		send_http_response(fd, 200, "application/json", whisper_format_json(job->result));
	} else if (response_format == "verbose_json") {
		send_http_response(fd, 200, "application/json",
		                   whisper_format_verbose_json(job->result));
	} else if (response_format == "srt") {
		send_http_response(fd, 200, "text/plain; charset=utf-8",
		                   whisper_format_srt(job->result));
	} else if (response_format == "vtt") {
		send_http_response(fd, 200, "text/vtt; charset=utf-8",
		                   whisper_format_vtt(job->result));
	} else {
		send_http_response(fd, 200, "text/plain; charset=utf-8",
		                   whisper_format_text(job->result));
	}
}

namespace
{

int decode_ref_audio_b64_or_data_uri(std::string_view raw, std::vector<uint8_t> &out_bytes,
                                     std::string &out_hint, std::string *err)
{
	out_bytes.clear();
	out_hint = "ref.wav";
	std::string_view b64 = tts_trim_sv(raw);
	if (b64.size() > 5u && b64.substr(0u, 5u) == "data:") {
		const size_t comma = b64.find(',');
		if (comma == std::string_view::npos) {
			if (err)
				*err = "'ref_audio' data URI is missing ',' separator";
			return -EINVAL;
		}
		const std::string_view meta = b64.substr(5u, comma - 5u);
		if (meta.find(";base64") == std::string_view::npos) {
			if (err)
				*err = "'ref_audio' data URI must be base64-encoded";
			return -EINVAL;
		}
		if (meta.find("audio/mpeg") != std::string_view::npos ||
		    meta.find("audio/mp3") != std::string_view::npos)
			out_hint = "ref.mp3";
		else if (meta.find("audio/flac") != std::string_view::npos)
			out_hint = "ref.flac";
		else if (meta.find("audio/mp4") != std::string_view::npos ||
		         meta.find("audio/m4a") != std::string_view::npos ||
		         meta.find("audio/aac") != std::string_view::npos)
			out_hint = "ref.m4a";
		else if (meta.find("audio/ogg") != std::string_view::npos)
			out_hint = "ref.ogg";
		b64 = b64.substr(comma + 1u);
	}
	if (b64.empty()) {
		if (err)
			*err = "'ref_audio' must be non-empty base64 audio bytes";
		return -EINVAL;
	}
	return vision_decode_base64(b64, out_bytes, kDefaultMaxRefAudioBytes, err);
}

bool parse_bool_field(std::string_view raw, bool &out)
{
	const std::string lc = tts_ascii_lower(tts_trim_sv(raw));
	if (lc == "1" || lc == "true" || lc == "yes") {
		out = true;
		return true;
	}
	if (lc == "0" || lc == "false" || lc == "no" || lc.empty()) {
		out = false;
		return true;
	}
	return false;
}

} /* namespace */

void CinderServer::handle_audio_voices_list(int fd)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire) || !tts_engine_ ||
	    !tts_engine_->is_ready()) {
		send_json_error(fd, 400,
		                "loaded model is not a text-to-speech model (load a Qwen3-TTS, "
		                "Orpheus-3B, or Kokoro-82M checkpoint to use /v1/audio/voices)");
		return;
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (exclusive_lease_active_) {
			send_json_error(fd, 503,
			                exclusive_pause_reason_.empty()
			                        ? "server is paused for an exclusive scope job"
			                        : exclusive_pause_reason_,
			                "service_unavailable");
			return;
		}
	}
	std::vector<std::string> voices = tts_engine_->supported_voices();
	std::sort(voices.begin(), voices.end());

	JsonValue resp = JsonValue::make_object();
	resp["object"] = "list";
	resp["model"] = model_alias_;
	resp["architecture"] = tts_engine_->arch_name();
	resp["mode"] = tts_engine_->mode_name();
	resp["backend"] = tts_engine_->backend_name();
	resp["voice_cloning"] = tts_engine_->supports_voice_cloning();
	JsonValue varr = JsonValue::make_array();
	JsonValue data = JsonValue::make_array();
	for (const std::string &v : voices) {
		varr.push_back(v);
		JsonValue item = JsonValue::make_object();
		item["id"] = v;
		item["name"] = v;
		item["object"] = "voice";
		item["type"] = "builtin";
		data.push_back(std::move(item));
	}
	for (const auto &prof : tts_engine_->list_voice_profiles()) {
		varr.push_back(prof->name);
		JsonValue item = JsonValue::make_object();
		item["id"] = prof->name;
		item["name"] = prof->name;
		item["object"] = "voice";
		item["type"] = "cloned";
		item["x_vector_only"] = prof->x_vector_only;
		item["ref_duration_sec"] = prof->ref_duration_sec;
		if (!prof->ref_text.empty())
			item["ref_text"] = prof->ref_text;
		data.push_back(std::move(item));
	}
	resp["voices"] = std::move(varr);
	resp["data"] = std::move(data);
	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_audio_voices_create(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire) || !tts_engine_) {
		send_json_error(fd, 400, "loaded model is not a text-to-speech model");
		return;
	}
	if (!tts_engine_->supports_voice_cloning()) {
		send_json_error(fd, 400,
		                "loaded TTS model does not support voice cloning (load a "
		                "Qwen3-TTS Base checkpoint)");
		return;
	}

	std::string name;
	std::string ref_text;
	bool x_vector_only = false;
	std::vector<uint8_t> ref_bytes;
	std::string ref_filename = "ref.wav";

	auto ct_it = headers.find("content-type");
	std::string boundary;
	const bool is_multipart =
		(ct_it != headers.end() &&
	         parse_multipart_content_type(ct_it->second, boundary, nullptr) == 0);
	if (is_multipart) {
		std::vector<MultipartPart> parts;
		std::string merr;
		if (parse_multipart_form_data(body, boundary, parts, &merr) != 0) {
			send_json_error(fd, 400,
			                merr.empty() ? "invalid multipart/form-data body" : merr);
			return;
		}
		for (const MultipartPart &p : parts) {
			if (p.name == "name") {
				name = p.data;
			} else if (p.name == "ref_text") {
				ref_text = p.data;
			} else if (p.name == "x_vector_only") {
				if (!parse_bool_field(p.data, x_vector_only)) {
					send_json_error(fd, 400,
					                "'x_vector_only' must be a boolean");
					return;
				}
			} else if (p.name == "ref_audio" || p.name == "file") {
				if (p.data.size() > kDefaultMaxRefAudioBytes) {
					send_json_error(fd, 413,
					                "'ref_audio' exceeds 16 MiB limit");
					return;
				}
				ref_bytes.assign(reinterpret_cast<const uint8_t *>(p.data.data()),
				                 reinterpret_cast<const uint8_t *>(p.data.data()) +
				                         p.data.size());
				if (!p.filename.empty())
					ref_filename = p.filename;
			}
		}
	} else {
		JsonValue j;
		std::string perr;
		if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
			send_json_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
			return;
		}
		if (const JsonValue *nv = j.find("name"); nv && nv->is_string())
			name = nv->as_string();
		if (const JsonValue *rtv = j.find("ref_text"); rtv && !rtv->is_null()) {
			if (!rtv->is_string()) {
				send_json_error(fd, 400, "'ref_text' must be a string");
				return;
			}
			ref_text = rtv->as_string();
		}
		if (const JsonValue *xv = j.find("x_vector_only"); xv && !xv->is_null()) {
			if (!xv->is_bool()) {
				send_json_error(fd, 400, "'x_vector_only' must be a boolean");
				return;
			}
			x_vector_only = xv->as_bool();
		}
		if (const JsonValue *rv = j.find("ref_audio"); rv && rv->is_string()) {
			std::string derr;
			if (const int brc = decode_ref_audio_b64_or_data_uri(
				    rv->as_string(), ref_bytes, ref_filename, &derr);
			    brc != 0) {
				send_json_error(fd, brc == -EFBIG ? 413 : 400, derr);
				return;
			}
		}
	}

	const std::string norm_name = tts_ascii_lower(tts_trim_sv(name));
	if (!tts_valid_voice_profile_name(norm_name)) {
		send_json_error(fd, 400, "'name' must be 1..64 ASCII characters in [a-zA-Z0-9_-]");
		return;
	}
	if (ref_bytes.empty()) {
		send_json_error(fd, 400, "'ref_audio' is required");
		return;
	}

	AudioDecodeOptions dec_opt;
	dec_opt.target_sample_rate =
		tts_engine_->ref_sample_rate() > 0u ? tts_engine_->ref_sample_rate() : 24000u;
	dec_opt.max_raw_bytes = kDefaultMaxRefAudioBytes;
	dec_opt.max_duration_sec = kDefaultMaxRefAudioSec;
	DecodedAudio dec_audio;
	std::string aerr;
	if (const int arc = audio_decode_bytes(ref_bytes.data(), ref_bytes.size(), ref_filename,
	                                       dec_opt, dec_audio, &aerr);
	    arc != 0) {
		send_json_error(fd, arc == -EFBIG ? 413 : 400,
		                aerr.empty() ? "failed to decode ref_audio" : aerr);
		return;
	}

	auto job = std::make_shared<TtsJob>();
	job->register_voice = true;
	job->register_voice_name = norm_name;
	job->req.ref_audio_pcm_24k = std::move(dec_audio.pcm);
	job->req.ref_text = std::move(ref_text);
	job->req.x_vector_only = x_vector_only;

	std::string reject_msg;
	if (int rej = enqueue_tts_and_wait(fd, job, nullptr, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                "service_unavailable");
		return;
	}
	if (job->rc != 0) {
		const int status = (job->rc == -EINVAL || job->rc == -ENOTSUP) ? 400
		                   : (job->rc == -ENOSPC)                      ? 429
		                                                               : 500;
		send_json_error(fd, status,
		                job->err.empty() ? "failed to register voice profile" : job->err);
		return;
	}

	JsonValue resp = JsonValue::make_object();
	resp["name"] = norm_name;
	resp["type"] = "cloned";
	resp["x_vector_only"] = x_vector_only || tts_trim_sv(job->req.ref_text).empty();
	resp["ref_duration_sec"] = dec_audio.duration_sec;
	if (!job->req.ref_text.empty())
		resp["ref_text"] = job->req.ref_text;
	send_http_response(fd, 201, "application/json", json_stringify(resp));
}

void CinderServer::handle_audio_voices_delete(int fd, const std::string &voice_name)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire) || !tts_engine_) {
		send_json_error(fd, 400, "loaded model is not a text-to-speech model");
		return;
	}
	const std::string norm = tts_ascii_lower(tts_trim_sv(voice_name));
	if (!tts_valid_voice_profile_name(norm)) {
		send_json_error(fd, 400, "invalid voice profile name");
		return;
	}
	if (!tts_engine_->remove_voice_profile(norm)) {
		send_json_error(fd, 404, "voice profile '" + norm + "' not found");
		return;
	}
	JsonValue resp = JsonValue::make_object();
	resp["deleted"] = true;
	resp["name"] = norm;
	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_audio_speech(int fd, const std::string &body,
                                       const std::unordered_map<std::string, std::string> &headers)
{
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), "service_unavailable");
		return;
	}
	if (!tts_capable_.load(std::memory_order_acquire)) {
		send_json_error(fd, 400,
		                "loaded model is not a text-to-speech model (load a Qwen3-TTS, "
		                "Orpheus-3B, or Kokoro-82M checkpoint to use /v1/audio/speech)");
		return;
	}
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (exclusive_lease_active_) {
			send_json_error(fd, 503,
			                exclusive_pause_reason_.empty()
			                        ? "server is paused for an exclusive scope job"
			                        : exclusive_pause_reason_,
			                "service_unavailable");
			return;
		}
	}

	std::string input_text;
	std::string voice;
	bool voice_explicit = false;
	std::string instructions;
	std::string language = "auto";
	std::string fmt_str = "wav";
	float speed = 1.0f;
	bool stream = false;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::vector<uint8_t> ref_bytes;
	std::string ref_filename = "ref.wav";
	std::string ref_text;
	bool x_vector_only = false;

	auto ct_it = headers.find("content-type");
	std::string boundary;
	const bool is_multipart =
		(ct_it != headers.end() &&
	         parse_multipart_content_type(ct_it->second, boundary, nullptr) == 0);

	if (is_multipart) {
		std::vector<MultipartPart> parts;
		std::string merr;
		if (parse_multipart_form_data(body, boundary, parts, &merr) != 0) {
			send_json_error(fd, 400,
			                merr.empty() ? "invalid multipart/form-data body" : merr);
			return;
		}
		for (const MultipartPart &p : parts) {
			if (p.name == "input") {
				input_text = p.data;
			} else if (p.name == "voice") {
				voice = p.data;
				voice_explicit = true;
			} else if (p.name == "instructions") {
				instructions = p.data;
			} else if (p.name == "language") {
				language = p.data;
			} else if (p.name == "response_format") {
				fmt_str = p.data;
			} else if (p.name == "speed") {
				const std::string sp_str(p.data);
				char *endp = nullptr;
				errno = 0;
				const double sd = std::strtod(sp_str.c_str(), &endp);
				if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(sd) ||
				    sd < 0.25 || sd > 4.0) {
					send_json_error(fd, 400, "'speed' must be in [0.25, 4.0]");
					return;
				}
				speed = static_cast<float>(sd);
			} else if (p.name == "stream") {
				if (!parse_bool_field(p.data, stream)) {
					send_json_error(fd, 400, "'stream' must be a boolean");
					return;
				}
			} else if (p.name == "stream_format") {
				if (p.data == "audio") {
					stream = true;
				} else {
					send_json_error(fd, 400,
					                "unsupported stream_format '" +
					                        std::string(p.data) +
					                        "' (supported: 'audio')");
					return;
				}
			} else if (p.name == "seed") {
				const std::string sd_str(p.data);
				char *endp = nullptr;
				errno = 0;
				const unsigned long long sv =
					std::strtoull(sd_str.c_str(), &endp, 10);
				if (errno != 0 || !endp || *endp != '\0' || sd_str.empty() ||
				    sd_str[0] == '-') {
					send_json_error(fd, 400,
					                "'seed' must be a non-negative integer");
					return;
				}
				seed = static_cast<uint64_t>(sv);
				has_seed = true;
			} else if (p.name == "ref_text") {
				ref_text = p.data;
			} else if (p.name == "x_vector_only") {
				if (!parse_bool_field(p.data, x_vector_only)) {
					send_json_error(fd, 400,
					                "'x_vector_only' must be a boolean");
					return;
				}
			} else if (p.name == "ref_audio" || p.name == "file") {
				if (p.data.size() > kDefaultMaxRefAudioBytes) {
					send_json_error(fd, 413,
					                "'ref_audio' exceeds 16 MiB limit");
					return;
				}
				ref_bytes.assign(reinterpret_cast<const uint8_t *>(p.data.data()),
				                 reinterpret_cast<const uint8_t *>(p.data.data()) +
				                         p.data.size());
				if (!p.filename.empty())
					ref_filename = p.filename;
			}
		}
	} else {
		JsonValue j;
		std::string perr;
		if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
			send_json_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
			return;
		}
		const JsonValue *input_v = j.find("input");
		if (!input_v || !input_v->is_string() || input_v->as_string().empty()) {
			send_json_error(fd, 400, "'input' must be a non-empty string");
			return;
		}
		input_text = input_v->as_string();

		if (const JsonValue *vv = j.find("voice"); vv && !vv->is_null()) {
			if (!vv->is_string()) {
				send_json_error(fd, 400, "'voice' must be a string");
				return;
			}
			voice = vv->as_string();
			voice_explicit = true;
		}
		if (const JsonValue *iv = j.find("instructions"); iv && !iv->is_null()) {
			if (!iv->is_string()) {
				send_json_error(fd, 400, "'instructions' must be a string");
				return;
			}
			instructions = iv->as_string();
		}
		if (const JsonValue *lv = j.find("language"); lv && !lv->is_null()) {
			if (!lv->is_string()) {
				send_json_error(fd, 400, "'language' must be a string");
				return;
			}
			language = lv->as_string();
		}
		if (const JsonValue *fv = j.find("response_format"); fv && !fv->is_null()) {
			if (!fv->is_string()) {
				send_json_error(fd, 400, "'response_format' must be a string");
				return;
			}
			fmt_str = fv->as_string();
		}
		if (const JsonValue *sv = j.find("speed"); sv && !sv->is_null()) {
			if (!sv->is_number()) {
				send_json_error(fd, 400, "'speed' must be a number in [0.25, 4.0]");
				return;
			}
			const double sd = sv->as_double();
			if (!std::isfinite(sd) || sd < 0.25 || sd > 4.0) {
				send_json_error(fd, 400, "'speed' must be in [0.25, 4.0]");
				return;
			}
			speed = static_cast<float>(sd);
		}
		if (const JsonValue *stv = j.find("stream"); stv && !stv->is_null()) {
			if (!stv->is_bool()) {
				send_json_error(fd, 400, "'stream' must be a boolean");
				return;
			}
			stream = stv->as_bool();
		}
		if (const JsonValue *sfv = j.find("stream_format"); sfv && !sfv->is_null()) {
			if (!sfv->is_string()) {
				send_json_error(fd, 400, "'stream_format' must be 'audio'");
				return;
			}
			const std::string &sf = sfv->as_string();
			if (sf == "audio") {
				stream = true;
			} else {
				send_json_error(fd, 400,
				                "unsupported stream_format '" + sf +
				                        "' (supported: 'audio')");
				return;
			}
		}
		if (const JsonValue *sdv = j.find("seed"); sdv && !sdv->is_null()) {
			if (!sdv->is_int() || sdv->as_int() < 0) {
				send_json_error(fd, 400, "'seed' must be a non-negative integer");
				return;
			}
			seed = static_cast<uint64_t>(sdv->as_int());
			has_seed = true;
		}
		if (const JsonValue *rtv = j.find("ref_text"); rtv && !rtv->is_null()) {
			if (!rtv->is_string()) {
				send_json_error(fd, 400, "'ref_text' must be a string");
				return;
			}
			ref_text = rtv->as_string();
		}
		if (const JsonValue *xv = j.find("x_vector_only"); xv && !xv->is_null()) {
			if (!xv->is_bool()) {
				send_json_error(fd, 400, "'x_vector_only' must be a boolean");
				return;
			}
			x_vector_only = xv->as_bool();
		}
		if (const JsonValue *rv = j.find("ref_audio"); rv && !rv->is_null()) {
			if (!rv->is_string()) {
				send_json_error(fd, 400,
				                "'ref_audio' must be a base64 string or data URI");
				return;
			}
			std::string derr;
			if (const int brc = decode_ref_audio_b64_or_data_uri(
				    rv->as_string(), ref_bytes, ref_filename, &derr);
			    brc != 0) {
				send_json_error(fd, brc == -EFBIG ? 413 : 400, derr);
				return;
			}
		}
	}

	if (input_text.empty()) {
		send_json_error(fd, 400, "'input' must be a non-empty string");
		return;
	}
	if (input_text.size() > opts_.engine.max_tts_chars) {
		send_json_error(fd, 400,
		                "'input' length (" + std::to_string(input_text.size()) +
		                        ") exceeds max_tts_chars (" +
		                        std::to_string(opts_.engine.max_tts_chars) + ")");
		return;
	}
	TtsAudioFormat fmt = TtsAudioFormat::Wav;
	if (!parse_tts_audio_format(fmt_str, fmt)) {
		send_json_error(fd, 400,
		                "unsupported response_format '" + fmt_str +
		                        "' (supported: wav, pcm, flac, aac)");
		return;
	}
	if (stream && fmt != TtsAudioFormat::Pcm && fmt != TtsAudioFormat::Wav) {
		send_json_error(fd, 400,
		                "streaming audio is only supported for response_format 'pcm' or "
		                "'wav' (got '" +
		                        fmt_str + "')");
		return;
	}

	/* Default to "alloy" when caller omitted `voice` unless the model requires an explicit voice. */
	if (!voice_explicit && (!tts_engine_ || !tts_engine_->requires_explicit_voice()))
		voice = "alloy";

	std::vector<float> ref_pcm_24k;
	if (!ref_bytes.empty()) {
		AudioDecodeOptions dec_opt;
		const uint32_t ref_sr = tts_engine_ ? tts_engine_->ref_sample_rate() : 0u;
		dec_opt.target_sample_rate = ref_sr > 0u ? ref_sr : 24000u;
		dec_opt.max_raw_bytes = kDefaultMaxRefAudioBytes;
		dec_opt.max_duration_sec = kDefaultMaxRefAudioSec;
		DecodedAudio dec_audio;
		std::string aerr;
		if (const int arc = audio_decode_bytes(ref_bytes.data(), ref_bytes.size(),
		                                       ref_filename, dec_opt, dec_audio, &aerr);
		    arc != 0) {
			send_json_error(fd, arc == -EFBIG ? 413 : 400,
			                aerr.empty() ? "failed to decode ref_audio" : aerr);
			return;
		}
		ref_pcm_24k = std::move(dec_audio.pcm);
	}

	auto job = std::make_shared<TtsJob>();
	job->streaming = stream;
	job->req.input = input_text;
	job->req.voice = std::move(voice);
	job->req.instructions = std::move(instructions);
	job->req.language = std::move(language);
	job->req.speed = speed;
	job->req.max_audio_seconds = opts_.engine.max_tts_seconds;
	job->req.seed = seed;
	job->req.has_seed = has_seed;
	job->req.ref_audio_pcm_24k = std::move(ref_pcm_24k);
	job->req.ref_text = std::move(ref_text);
	job->req.x_vector_only = x_vector_only;

	const uint32_t out_sample_rate = (tts_engine_ && tts_engine_->output_sample_rate() > 0u)
	                                         ? tts_engine_->output_sample_rate()
	                                         : 24000u;

	bool stream_started = false;
	bool stream_ok = true;
	std::vector<uint8_t> pcm_wire;
	std::function<bool(const std::vector<float> &)> on_chunk;
	if (stream) {
		on_chunk = [&](const std::vector<float> &pcm) -> bool {
			if (!stream_ok)
				return false;
			if (pcm.empty())
				return true;
			if (!stream_started) {
				stream_started = true;
				if (!start_sse_response(fd, tts_audio_mime_type(fmt))) {
					stream_ok = false;
					return false;
				}
				if (fmt == TtsAudioFormat::Wav) {
					std::vector<uint8_t> wav_hdr;
					audio_write_wav_header(out_sample_rate, 1u, 0u,
					                       /*streaming=*/true, wav_hdr);
					if (!send_chunk(fd, std::string_view(
								    reinterpret_cast<const char *>(
									    wav_hdr.data()),
								    wav_hdr.size()))) {
						stream_ok = false;
						return false;
					}
				}
			}
			pcm_wire.clear();
			audio_pcm_f32_to_s16le(pcm.data(), pcm.size(), pcm_wire);
			if (!send_chunk(fd, std::string_view(
						    reinterpret_cast<const char *>(pcm_wire.data()),
						    pcm_wire.size()))) {
				stream_ok = false;
				return false;
			}
			return true;
		};
	}

	std::string reject_msg;
	if (int rej = enqueue_tts_and_wait(fd, job, on_chunk, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                "service_unavailable");
		return;
	}

	if (job->rc != 0) {
		if (job->cancel_flag.load(std::memory_order_relaxed) || (stream && !stream_ok))
			return;
		if (stream && stream_started)
			return;
		int status = 500;
		const char *etype = "server_error";
		std::string msg = job->err;
		if (job->rc == -EINVAL || job->rc == -ENOENT) {
			status = 400;
			etype = "invalid_request_error";
			if (msg.empty())
				msg = "invalid speech synthesis request";
			if (tts_engine_ && msg.find("voice") != std::string::npos) {
				std::vector<std::string> supported =
					tts_engine_->supported_voices();
				std::sort(supported.begin(), supported.end());
				msg += format_supported_voices_suffix(supported);
			}
		} else if (job->rc == -ENOTSUP) {
			status = 400;
			etype = "invalid_request_error";
			if (msg.empty())
				msg = "unsupported speech synthesis mode";
		} else if (job->rc == -ECANCELED || job->rc == -ENODEV) {
			status = 503;
			etype = "service_unavailable";
			if (msg.empty())
				msg = "server not ready";
		} else if (msg.empty()) {
			msg = "speech synthesis failed";
		}
		send_json_error(fd, status, msg, etype);
		return;
	}

	if (stream) {
		if (!stream_started) {
			if (!start_sse_response(fd, tts_audio_mime_type(fmt)))
				return;
			if (fmt == TtsAudioFormat::Wav) {
				std::vector<uint8_t> wav_hdr;
				audio_write_wav_header(out_sample_rate, 1u, 0u, /*streaming=*/true,
				                       wav_hdr);
				if (!send_chunk(fd, std::string_view(reinterpret_cast<const char *>(
									     wav_hdr.data()),
				                                     wav_hdr.size())))
					return;
			}
		}
		if (stream_ok)
			(void)send_chunk_eof(fd);
		return;
	}

	std::vector<uint8_t> encoded;
	std::string eerr;
	if (audio_encode_bytes(job->result.pcm_24k.data(), job->result.pcm_24k.size(),
	                       job->result.sample_rate, fmt, encoded, &eerr) != 0) {
		send_json_error(fd, 500, eerr.empty() ? "failed to encode TTS audio" : eerr,
		                "server_error");
		return;
	}
	std::string resp_body(reinterpret_cast<const char *>(encoded.data()), encoded.size());
	send_http_response(fd, 200, tts_audio_mime_type(fmt), resp_body);
}

void CinderServer::handle_chat_completions(int fd,
					   const std::string &body,
					   const std::unordered_map<std::string, std::string> &headers)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;
	if (engine_.config().is_encoder_only()) {
		send_json_error(fd, 400, "model does not support text generation");
		return;
	}

	const JsonValue *msgs_v = j.find("messages");
	if (!msgs_v || !msgs_v->is_array() || msgs_v->as_array().empty()) {
		send_json_error(fd, 400, "missing non-empty 'messages' array");
		return;
	}

	std::vector<ChatMessage> messages;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	const VideoLoadOptions video_opts = make_video_options(opts_.engine);
	const bool native_vid =
		engine_.has_vision() && vision_uses_native_video(engine_.vision_config());
	const AudioDecodeOptions audio_vlm_opts =
		make_vlm_audio_options(engine_.audio_vlm_config());
	MediaIngest            ingest;
	if (parse_chat_messages(*msgs_v, messages, perr,
	                        engine_.has_vision() ? &media_opts : nullptr, ingest,
	                        engine_.has_vision() ? &video_opts : nullptr, native_vid,
	                        engine_.has_audio_vlm() ? &audio_vlm_opts : nullptr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}

	bool stream = false;
	if (const JsonValue *sv = j.find("stream"); sv && sv->is_bool())
		stream = sv->as_bool(false);

	bool include_usage = false;
	if (const JsonValue *so = j.find("stream_options"); so && so->is_object()) {
		if (const JsonValue *iu = so->find("include_usage"); iu && iu->is_bool())
			include_usage = iu->as_bool(false);
	}

	ChatThinkingControls thinking_in;
	if (parse_chat_thinking_controls(j, thinking_in, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	bool return_progress = false;
	if (parse_return_progress(j, return_progress, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	OpenAiSamplerFields sampler_in;
	if (parse_openai_sampler_fields(j, sampler_in, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}

	bool             enable_thinking = opts_.default_enable_thinking;
	if (!thinking_in.effort.empty())
		enable_thinking = resolve_reasoning_effort(thinking_in.effort)
		                          .enable_thinking; /* chat_template_kwargs wins below */
	JsonValue        ctk_norm;
	const JsonValue *ctk = j.find("chat_template_kwargs");
	if (ctk && !ctk->is_null()) {
		if (!ctk->is_object()) {
			send_json_error(fd, 400, "'chat_template_kwargs' must be an object");
			return;
		}
		if (const JsonValue *et = ctk->find("enable_thinking")) {
			if (et->is_bool()) {
				enable_thinking = et->as_bool(enable_thinking);
			} else if (et->is_null()) {
				ctk_norm                    = *ctk;
				ctk_norm["enable_thinking"] = enable_thinking;
				ctk                         = &ctk_norm;
			} else {
				send_json_error(fd, 400, "'chat_template_kwargs.enable_thinking' must be a boolean");
				return;
			}
		}
	} else {
		ctk = nullptr;
	}
	const bool split_reason = reasoning_enabled_for_model() && enable_thinking;

	/* OpenAI tool calling: tools / tool_choice / parallel_tool_calls. */
	std::vector<ToolFunction> tools;
	const JsonValue *tools_v = j.find("tools");
	if (tools_v && !tools_v->is_null() && parse_tools(*tools_v, tools, &perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	ToolChoice choice;
	if (parse_tool_choice(j.find("tool_choice"), tools, choice, &perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	bool parallel_calls = true;
	if (const JsonValue *pv = j.find("parallel_tool_calls"); pv && !pv->is_null()) {
		if (!pv->is_bool()) {
			send_json_error(fd, 400, "'parallel_tool_calls' must be a boolean");
			return;
		}
		parallel_calls = pv->as_bool(true);
	}
	const ResolvedToolFormat resolved_tool = resolve_tool_call_format(
		opts_.tool_call_parser, engine_.tokenizer().chat_template(),
		engine_.tokenizer(), engine_.config().arch);
	const ToolCallFormat tool_fmt = resolved_tool.format;
	const bool tools_active = !tools.empty() && choice.mode != ToolChoiceMode::None;
	if (tools_active && tool_fmt == ToolCallFormat::None) {
		send_json_error(fd, 400, "tool calling is not supported for this model's chat template");
		return;
	}

	Ws6aRequestExtras extras;
	if (parse_ws6a_request_extras(j, engine_.max_batch_slots(), /*allow_prediction=*/true,
	                              extras, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}

	/* Structured outputs: response_format json_object / json_schema, or raw GBNF grammar. */
	ResponseFormat rfmt;
	if (parse_response_format(j.find("response_format"), rfmt, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	if (!extras.grammar.empty()) {
		if (rfmt.kind != ResponseFormat::Kind::Text) {
			send_json_error(fd, 400, "'grammar' cannot be combined with non-text 'response_format'");
			return;
		}
		if (tools_active) {
			send_json_error(fd, 400, "'grammar' cannot be combined with active 'tools'");
			return;
		}
	}
	/*
	 * With reasoning enabled the answer may follow one <think>...</think> block;
	 * the grammar admits it optionally, so the answer is constrained whether or
	 * not the model opens the block.
	 */
	GrammarRootOptions root_opts;
	if (split_reason) {
		root_opts.optional_block_open  = "<think>";
		root_opts.optional_block_close = "</think>";
	}
	std::shared_ptr<const Grammar> grammar;
	if (!extras.grammar.empty()) {
		auto g = std::make_shared<Grammar>();
		GbnfCompileOptions gopts;
		gopts.root = root_opts;
		if (build_gbnf_grammar(extras.grammar, *g, &perr, gopts) != 0) {
			send_json_error(fd, 400, perr);
			return;
		}
		grammar = std::move(g);
	} else if (build_request_grammar(tools_active, tool_fmt, resolved_tool.variant,
				  tools, choice, parallel_calls, rfmt, root_opts, grammar, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}

	GenerateRequest base_req;
	parse_common_sampling(j, base_req, opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);
	if (parse_sampling_controls(j, engine_.config().vocab_size, /*legacy_logprobs=*/false,
	                            base_req, perr) != 0 ||
	    apply_sampler_fields(sampler_in, opts_.engine, engine_.config().vocab_size, base_req,
	                         perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	ThinkingPlan thinking_plan;
	if (const int code = resolve_thinking_plan(thinking_in.budget_tokens, thinking_in.effort,
	                                           enable_thinking, thinking_plan, perr);
	    code != 0) {
		send_json_error(fd, code, perr);
		return;
	}

	uint32_t sys_prefix_len = 0u;
	if (engine_.tokenizer().format_messages(
		    engine_.config().arch, messages, true, enable_thinking,
		    base_req.prompt_ids, &sys_prefix_len, tools_active ? tools_v : nullptr, ctk, &perr) != 0) {
		send_json_error(fd, 400, perr.empty() ? "failed to render chat template" : perr);
		return;
	}
	base_req.prefix_checkpoint_pos = sys_prefix_len;
	base_req.prompt_cache_key      = extras.prompt_cache_key;
	base_req.preferred_slot        = extras.id_slot;
	if ((!ingest.images.empty() || !ingest.videos.empty()) &&
	    attach_media(engine_.tokenizer(), engine_.vision_config(), ingest.images,
	                 ingest.details, ingest.videos, ingest.video_details, base_req,
	                 perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	if (!ingest.audios.empty() &&
	    attach_vlm_audio(engine_.tokenizer(), engine_.audio_vlm_config(), ingest.audios,
	                     base_req, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}

	if (base_req.prompt_ids.empty()) {
		send_json_error(fd, 400, "formatted prompt is empty");
		return;
	}
	if (base_req.prompt_ids.size() > engine_.options().context_len) {
		send_json_error(fd, 400, "prompt exceeds server context_len");
		return;
	}
	if (base_req.prompt_ids.size() > engine_.effective_kv_seq_limit()) {
		send_json_error(fd, 400, "prompt exceeds --kv-pool-tokens capacity", "invalid_request_error");
		return;
	}
	if (const int lcode = parse_request_lora_selection(j, base_req, perr); lcode != 0) {
		send_json_error(fd, lcode, perr,
		                lcode == 404 ? "not_found_error" : "invalid_request_error");
		return;
	}

	/* Tokenize OpenAI prediction content for n == 1 (n > 1 transparently falls back to normal decode). */
	if (extras.has_prediction && extras.n == 1u && !extras.prediction_text.empty()) {
		auto pred_ids = engine_.tokenizer().encode(extras.prediction_text, false);
		if (pred_ids.size() > engine_.options().context_len)
			pred_ids.resize(engine_.options().context_len);
		base_req.prediction_ids = std::move(pred_ids);
		if (split_reason) {
			auto close_ids = engine_.tokenizer().encode("</think>", false);
			if (close_ids.size() == 1u && close_ids[0] >= 0)
				base_req.prediction_think_close_id = close_ids[0];
		}
	}

	const uint64_t comp_seq   = ++req_id_counter_;
	const std::string comp_id = "chatcmpl-" + std::to_string(comp_seq);
	const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));

	const uint32_t n_choices = extras.n;
	std::vector<std::shared_ptr<PendingJob>> jobs;
	std::vector<std::shared_ptr<GrammarConstraint>> gconstraints;
	jobs.reserve(n_choices);
	gconstraints.reserve(n_choices);
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto jptr = std::make_shared<PendingJob>();
		jptr->req = base_req;
		if (n_choices > 1u) {
			jptr->req.has_seed = true;
			const uint64_t seed_base =
				base_req.has_seed
					? base_req.seed
					: (opts_.engine.seed ^ (comp_seq * 0x9E3779B97F4A7C15ULL));
			jptr->req.seed = seed_base + static_cast<uint64_t>(ci);
			if (ci > 0u)
				jptr->req.preferred_slot = -1;
		}
		jptr->req.cancel_flag = &jptr->cancel_flag;
		std::shared_ptr<GrammarConstraint> gc;
		if (grammar)
			gc = std::make_shared<GrammarConstraint>(grammar, token_trie());
		jptr->req.constraint = compose_thinking_constraint(
			thinking_plan, enable_thinking, jptr->req.prompt_ids, gc);
		gconstraints.push_back(std::move(gc));
		jobs.push_back(std::move(jptr));
	}

	scope::ScopeHookError scope_err;
	scope::ScopeServer::RequestHookGuard scope_guard;
	if (scope_server_) {
		if (n_choices == 1u) {
			scope_guard = scope_server_->attach_request_hooks(
				headers, model_alias_, engine_.tokenizer(),
				jobs[0]->req, jobs[0]->on_scope_prefill, jobs[0]->on_scope_token,
				scope::is_loopback_peer(fd), &scope_err);
		} else {
			check_scope_headers_for_multi_choice(headers, scope::is_loopback_peer(fd), scope_err);
		}
	}
	if (scope_err.http_status != 0) {
		send_json_error(fd, scope_err.http_status, scope_err.detail);
		return;
	}

	struct ChatChoiceState {
		ToolCallStreamParser        tparser;
		ReasoningStreamParser       rparser;
		Utf8StreamBuffer            utf8_buf;
		std::vector<ParsedToolCall> calls;
		std::vector<std::string>    call_ids;
		size_t                      calls_sent = 0u;
		std::string                 full_reasoning;
		std::string                 full_content;
		bool                        sent_role = false;
		std::vector<TokenLogprob>   lp_all;
		std::vector<TokenLogprob>   lp_pending;

		ChatChoiceState(ToolCallFormat fmt, const std::vector<ToolFunction> *tools_ptr,
		                bool well_formed, bool split)
			: tparser(fmt, tools_ptr), rparser(split, false)
		{
			tparser.set_well_formed(well_formed);
		}
	};

	std::vector<std::unique_ptr<ChatChoiceState>> states;
	states.reserve(n_choices);
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		states.push_back(std::make_unique<ChatChoiceState>(
			tool_fmt, &tools, grammar != nullptr, split_reason));
	}
	if (!scope_err.edit_reply_prefix.empty()) {
		auto &st0 = *states[0];
		for (int32_t tid : scope_err.edit_reply_prefix) {
			if (tid >= 0 && engine_.tokenizer().is_eos(tid))
				continue;
			const std::string whole = st0.utf8_buf.feed(engine_.tokenizer().decode_token(tid));
			if (whole.empty())
				continue;
			const ReasoningDelta d = st0.rparser.feed(whole);
			if (tools_active && !d.content.empty()) {
				std::string                 discard_text;
				std::vector<ParsedToolCall> discard_calls;
				st0.tparser.feed(d.content, discard_text, discard_calls);
			}
		}
	}

	std::atomic<bool> sse_cancel{false};
	SseStream sse{fd, sse_cancel};
	auto cancel_all_jobs = [&]() {
		sse_cancel.store(true, std::memory_order_relaxed);
		for (auto &jp : jobs)
			jp->cancel_flag.store(true, std::memory_order_relaxed);
	};

	auto route_content = [&](ChatChoiceState &st, std::string_view in, std::string &out_content) {
		if (tools_active)
			st.tparser.feed(in, out_content, st.calls);
		else
			out_content.append(in);
	};
	auto assign_call_ids = [&](ChatChoiceState &st) {
		if (!parallel_calls && st.calls.size() > 1u)
			st.calls.resize(1u);
		while (st.call_ids.size() < st.calls.size())
			st.call_ids.push_back(make_tool_call_id());
	};

	auto send_sse_delta = [&](uint32_t ci,
				  const std::string &reasoning,
				  const std::string &content,
				  const char *finish_reason,
				  const JsonValue *usage_obj,
				  const JsonValue *tool_calls = nullptr) {
		if (!sse.ok)
			return;
		JsonValue chunk = JsonValue::make_object();
		chunk["id"]      = comp_id;
		chunk["object"]  = "chat.completion.chunk";
		chunk["created"] = created_ts;
		chunk["model"]   = model_alias_;

		JsonValue choices = JsonValue::make_array();
		if (usage_obj == nullptr) {
			auto &st = *states[ci];
			JsonValue delta = JsonValue::make_object();
			if (!st.sent_role) {
				delta["role"] = "assistant";
				st.sent_role = true;
			}
			if (!reasoning.empty())
				delta["reasoning_content"] = reasoning;
			if (!content.empty())
				delta["content"] = content;
			if (tool_calls)
				delta["tool_calls"] = *tool_calls;

			JsonValue ch = JsonValue::make_object();
			ch["index"]         = static_cast<int64_t>(ci);
			ch["delta"]         = std::move(delta);
			ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
			if (!st.lp_pending.empty()) {
				ch["logprobs"] = chat_logprobs_json(engine_.tokenizer(), st.lp_pending);
				st.lp_pending.clear();
			}
			choices.push_back(std::move(ch));
		}
		chunk["choices"] = std::move(choices);
		if (usage_obj != nullptr)
			chunk["usage"] = *usage_obj;
		(void)sse.send_json(chunk);
		if (!sse.ok)
			cancel_all_jobs();
	};

	auto flush_tool_calls = [&](uint32_t ci) {
		auto &st = *states[ci];
		assign_call_ids(st);
		for (; st.calls_sent < st.calls.size(); st.calls_sent++) {
			JsonValue arr = JsonValue::make_array();
			arr.push_back(tool_call_json(st.calls[st.calls_sent], st.call_ids[st.calls_sent],
						     static_cast<int64_t>(st.calls_sent)));
			send_sse_delta(ci, "", "", nullptr, nullptr, &arr);
		}
	};

	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		jobs[ci]->on_logprob = [&, ci](int32_t, const TokenLogprob &lp) {
			if (stream)
				states[ci]->lp_pending.push_back(lp);
			else
				states[ci]->lp_all.push_back(lp);
		};
		jobs[ci]->on_token = [&, ci](int32_t tok_id, const std::string &piece) {
			if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
				return;
			if (peer_disconnected(fd)) {
				sse.ok = false;
				cancel_all_jobs();
				return;
			}
			auto &st = *states[ci];
			std::string safe = st.utf8_buf.feed(piece);
			if (!safe.empty()) {
				ReasoningDelta d = st.rparser.feed(safe);
				if (stream) {
					std::string content;
					route_content(st, d.content, content);
					if (!d.reasoning.empty() || !content.empty())
						send_sse_delta(ci, d.reasoning, content, nullptr, nullptr);
					flush_tool_calls(ci);
				} else {
					st.full_reasoning.append(d.reasoning);
					route_content(st, d.content, st.full_content);
				}
			}
		};
	}

	std::function<bool()> ka_fn;
	if (stream) {
		ka_fn = [&]() {
			const bool ok = sse.send_keepalive_comment();
			if (!ok)
				cancel_all_jobs();
			return ok;
		};
		if (return_progress) {
			jobs[0]->on_prefill = [&](const PrefillEvent &ev,
			                          std::chrono::steady_clock::time_point queued_at) {
				JsonValue chunk = JsonValue::make_object();
				chunk["id"] = comp_id;
				chunk["object"] = "chat.completion.chunk";
				chunk["created"] = created_ts;
				chunk["model"] = model_alias_;
				JsonValue ch = JsonValue::make_object();
				ch["index"] = 0;
				ch["delta"] = JsonValue::make_object();
				ch["finish_reason"] = JsonValue(nullptr);
				JsonValue choices = JsonValue::make_array();
				choices.push_back(std::move(ch));
				chunk["choices"] = std::move(choices);
				chunk["prompt_progress"] = prompt_progress_value(
					ev.total, ev.cached, ev.processed,
					std::chrono::duration<double, std::milli>(ev.at - queued_at)
						.count());
				if (!sse.send_json(chunk))
					cancel_all_jobs();
			};
		}
	}

	std::string reject_msg;
	if (int rej = enqueue_and_wait_many(fd, jobs, reject_msg, ka_fn); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable", "service_unavailable");
		return;
	}

	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		const auto &jp = jobs[ci];
		if (jp->stats.cancelled || jp->cancel_flag.load(std::memory_order_relaxed) || !sse.ok) {
			sse.finish_eof();
			return;
		}
		if (jp->rc != 0) {
			const int code = (jp->rc == -ENOENT)
			                         ? 404
			                         : ((jp->rc == -ENOSPC || jp->rc == -EINVAL) ? 400 : 500);
			const char *type =
				(code == 404) ? "not_found_error"
					      : ((code == 400) ? "invalid_request_error" : "server_error");
			std::string msg = jp->err;
			if (msg.empty())
				msg = (jp->rc == -ENOSPC) ? "prompt exceeds KV pool capacity"
				                          : "generation failed";
			if (!sse.started)
				send_json_error(fd, code, msg, type);
			else
				sse.send_error_and_finish(msg, type);
			return;
		}
		if (gconstraints[ci] && gconstraints[ci]->overflowed()) {
			const std::string msg =
				"the response_format / tool / GBNF grammar exceeded the decoder's parse-state "
				"limit; simplify the grammar or schema";
			if (!sse.started)
				send_json_error(fd, 500, msg, "server_error");
			else
				sse.send_error_and_finish(msg, "server_error");
			return;
		}
	}

	uint64_t total_comp_tokens = 0u;
	std::vector<const char *> finish_reasons(n_choices, "stop");
	std::vector<ReasoningDelta> tails(n_choices);
	std::vector<std::string> tail_contents(n_choices);
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto &st = *states[ci];
		total_comp_tokens += jobs[ci]->stats.generated_tokens;
		{
			std::string u8_rem = st.utf8_buf.finish();
			if (!u8_rem.empty()) {
				ReasoningDelta d = st.rparser.feed(u8_rem);
				tails[ci].reasoning.append(d.reasoning);
				tails[ci].content.append(d.content);
			}
		}
		ReasoningDelta fin = st.rparser.finish();
		tails[ci].reasoning.append(fin.reasoning);
		tails[ci].content.append(fin.content);
		route_content(st, tails[ci].content, tail_contents[ci]);
		if (tools_active)
			st.tparser.finish(tail_contents[ci], st.calls);
		assign_call_ids(st);
		if (!st.calls.empty())
			tool_calls_total_.fetch_add(st.calls.size(), std::memory_order_relaxed);
		const char *fr = compute_finish_reason(jobs[ci]->req, jobs[ci]->stats, engine_.tokenizer());
		if (!st.calls.empty() && std::strcmp(fr, "stop") == 0)
			fr = "tool_calls";
		finish_reasons[ci] = fr;
	}
	JsonValue usage = build_usage_json(jobs[0]->stats, extras.has_prediction, total_comp_tokens);

	if (stream) {
		for (uint32_t ci = 0u; ci < n_choices; ci++) {
			if (!tails[ci].reasoning.empty() || !tail_contents[ci].empty())
				send_sse_delta(ci, tails[ci].reasoning, tail_contents[ci], nullptr, nullptr);
			flush_tool_calls(ci);
			send_sse_delta(ci, "", "", finish_reasons[ci], nullptr);
		}
		if (include_usage)
			send_sse_delta(0u, "", "", nullptr, &usage);
		sse.finish_done();
		return;
	}

	JsonValue choices = JsonValue::make_array();
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto &st = *states[ci];
		st.full_reasoning.append(tails[ci].reasoning);
		st.full_content.append(tail_contents[ci]);

		JsonValue msg = JsonValue::make_object();
		msg["role"]    = "assistant";
		msg["content"] = (st.full_content.empty() && !st.calls.empty())
		                         ? JsonValue(nullptr)
		                         : JsonValue(st.full_content);
		if (!st.full_reasoning.empty())
			msg["reasoning_content"] = st.full_reasoning;
		if (!st.calls.empty()) {
			JsonValue arr = JsonValue::make_array();
			for (size_t k = 0; k < st.calls.size(); k++)
				arr.push_back(tool_call_json(st.calls[k], st.call_ids[k], -1));
			msg["tool_calls"] = std::move(arr);
		}

		JsonValue ch = JsonValue::make_object();
		ch["index"]         = static_cast<int64_t>(ci);
		ch["message"]       = std::move(msg);
		ch["finish_reason"] = finish_reasons[ci];
		if (jobs[ci]->req.include_logprobs)
			ch["logprobs"] = chat_logprobs_json(engine_.tokenizer(), st.lp_all);
		choices.push_back(std::move(ch));
	}

	JsonValue resp = JsonValue::make_object();
	resp["id"]      = comp_id;
	resp["object"]  = "chat.completion";
	resp["created"] = created_ts;
	resp["model"]   = model_alias_;
	resp["choices"] = std::move(choices);
	resp["usage"]   = std::move(usage);

	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_completions(int fd,
				      const std::string &body,
				      const std::unordered_map<std::string, std::string> &headers)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;
	if (engine_.config().is_encoder_only()) {
		send_json_error(fd, 400, "model does not support text generation");
		return;
	}

	const JsonValue *pv = j.find("prompt");
	if (!pv || !pv->is_string() || pv->as_string().empty()) {
		send_json_error(fd, 400, "missing non-empty string 'prompt'");
		return;
	}
	const std::string &prompt_text = pv->as_string();

	bool stream = false;
	if (const JsonValue *sv = j.find("stream"); sv && sv->is_bool())
		stream = sv->as_bool(false);
	bool echo = false;
	if (const JsonValue *ev = j.find("echo"); ev && ev->is_bool())
		echo = ev->as_bool(false);
	bool include_usage = false;
	if (const JsonValue *so = j.find("stream_options"); so && so->is_object()) {
		if (const JsonValue *iu = so->find("include_usage"); iu && iu->is_bool())
			include_usage = iu->as_bool(false);
	}

	std::string sampling_err;
	Ws6aRequestExtras extras;
	if (parse_ws6a_request_extras(j, engine_.max_batch_slots(), /*allow_prediction=*/false,
	                              extras, sampling_err) != 0) {
		send_json_error(fd, 400, sampling_err);
		return;
	}
	std::shared_ptr<const Grammar> grammar;
	if (!extras.grammar.empty()) {
		auto g = std::make_shared<Grammar>();
		GbnfCompileOptions gopts;
		if (build_gbnf_grammar(extras.grammar, *g, &sampling_err, gopts) != 0) {
			send_json_error(fd, 400, sampling_err);
			return;
		}
		grammar = std::move(g);
	}

	GenerateRequest base_req;
	parse_common_sampling(j, base_req, opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);
	OpenAiSamplerFields sampler_in;
	bool return_progress = false;
	if (parse_sampling_controls(j, engine_.config().vocab_size, /*legacy_logprobs=*/true,
	                            base_req, sampling_err) != 0 ||
	    parse_openai_sampler_fields(j, sampler_in, sampling_err) != 0 ||
	    apply_sampler_fields(sampler_in, opts_.engine, engine_.config().vocab_size, base_req,
	                         sampling_err) != 0 ||
	    parse_return_progress(j, return_progress, sampling_err) != 0) {
		send_json_error(fd, 400, sampling_err);
		return;
	}
	if (base_req.include_logprobs && echo) {
		send_json_error(fd, 400, "'logprobs' cannot be combined with 'echo' (prompt logprobs are not available)");
		return;
	}
	base_req.prompt_ids       = engine_.tokenizer().encode(prompt_text, false);
	base_req.prompt_cache_key = extras.prompt_cache_key;
	base_req.preferred_slot   = extras.id_slot;
	if (base_req.prompt_ids.empty()) {
		send_json_error(fd, 400, "prompt tokenized to empty sequence");
		return;
	}
	if (base_req.prompt_ids.size() > engine_.options().context_len) {
		send_json_error(fd, 400, "prompt exceeds server context_len");
		return;
	}
	if (base_req.prompt_ids.size() > engine_.effective_kv_seq_limit()) {
		send_json_error(fd, 400, "prompt exceeds --kv-pool-tokens capacity", "invalid_request_error");
		return;
	}
	if (const int lcode = parse_request_lora_selection(j, base_req, sampling_err); lcode != 0) {
		send_json_error(fd, lcode, sampling_err,
		                lcode == 404 ? "not_found_error" : "invalid_request_error");
		return;
	}

	const uint64_t comp_seq   = ++req_id_counter_;
	const std::string comp_id = "cmpl-" + std::to_string(comp_seq);
	const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));

	const uint32_t n_choices = extras.n;
	std::vector<std::shared_ptr<PendingJob>> jobs;
	std::vector<std::shared_ptr<GrammarConstraint>> gconstraints;
	jobs.reserve(n_choices);
	gconstraints.reserve(n_choices);
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto jptr = std::make_shared<PendingJob>();
		jptr->req = base_req;
		if (n_choices > 1u) {
			jptr->req.has_seed = true;
			const uint64_t seed_base =
				base_req.has_seed
					? base_req.seed
					: (opts_.engine.seed ^ (comp_seq * 0x9E3779B97F4A7C15ULL));
			jptr->req.seed = seed_base + static_cast<uint64_t>(ci);
			if (ci > 0u)
				jptr->req.preferred_slot = -1;
		}
		jptr->req.cancel_flag = &jptr->cancel_flag;
		std::shared_ptr<GrammarConstraint> gc;
		if (grammar)
			gc = std::make_shared<GrammarConstraint>(grammar, token_trie());
		jptr->req.constraint = gc;
		gconstraints.push_back(std::move(gc));
		jobs.push_back(std::move(jptr));
	}

	scope::ScopeHookError scope_err;
	scope::ScopeServer::RequestHookGuard scope_guard;
	if (scope_server_) {
		if (n_choices == 1u) {
			scope_guard = scope_server_->attach_request_hooks(
				headers, model_alias_, engine_.tokenizer(),
				jobs[0]->req, jobs[0]->on_scope_prefill, jobs[0]->on_scope_token,
				scope::is_loopback_peer(fd), &scope_err);
		} else {
			check_scope_headers_for_multi_choice(headers, scope::is_loopback_peer(fd), scope_err);
		}
	}
	if (scope_err.http_status != 0) {
		send_json_error(fd, scope_err.http_status, scope_err.detail);
		return;
	}

	const std::string echo_prompt = echo ? (scope_err.edited ? engine_.tokenizer().decode(jobs[0]->req.prompt_ids) : prompt_text) : "";
	struct CompletionChoiceState {
		Utf8StreamBuffer          utf8_buf;
		std::string               full_text;
		bool                      echo_sent = false;
		std::vector<TokenLogprob> lp_all;
		std::vector<TokenLogprob> lp_pending;
		size_t                    lp_text_offset = 0u;
	};
	std::vector<CompletionChoiceState> states(n_choices);
	for (auto &st : states)
		st.full_text = echo_prompt;

	std::atomic<bool> sse_cancel{false};
	SseStream sse{fd, sse_cancel};
	auto cancel_all_jobs = [&]() {
		sse_cancel.store(true, std::memory_order_relaxed);
		for (auto &jp : jobs)
			jp->cancel_flag.store(true, std::memory_order_relaxed);
	};

	auto send_sse_text = [&](uint32_t ci,
				 const std::string &txt,
				 const char *finish_reason,
				 const JsonValue *usage_obj) {
		if (!sse.ok)
			return;
		JsonValue chunk = JsonValue::make_object();
		chunk["id"]      = comp_id;
		chunk["object"]  = "text_completion";
		chunk["created"] = created_ts;
		chunk["model"]   = model_alias_;

		JsonValue choices = JsonValue::make_array();
		if (usage_obj == nullptr) {
			auto &st = states[ci];
			JsonValue ch = JsonValue::make_object();
			ch["index"]         = static_cast<int64_t>(ci);
			ch["text"]          = txt;
			ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
			if (!st.lp_pending.empty()) {
				ch["logprobs"] = completion_logprobs_json(engine_.tokenizer(), st.lp_pending, st.lp_text_offset);
				st.lp_pending.clear();
			}
			choices.push_back(std::move(ch));
		}
		chunk["choices"] = std::move(choices);
		if (usage_obj != nullptr)
			chunk["usage"] = *usage_obj;
		(void)sse.send_json(chunk);
		if (!sse.ok)
			cancel_all_jobs();
	};

	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		jobs[ci]->on_logprob = [&, ci](int32_t, const TokenLogprob &lp) {
			if (stream)
				states[ci].lp_pending.push_back(lp);
			else
				states[ci].lp_all.push_back(lp);
		};
		jobs[ci]->on_token = [&, ci](int32_t tok_id, const std::string &piece) {
			if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
				return;
			if (peer_disconnected(fd)) {
				sse.ok = false;
				cancel_all_jobs();
				return;
			}
			auto &st = states[ci];
			if (stream) {
				if (echo && !st.echo_sent) {
					st.echo_sent = true;
					send_sse_text(ci, echo_prompt, nullptr, nullptr);
				}
				std::string safe = st.utf8_buf.feed(piece);
				if (!safe.empty())
					send_sse_text(ci, safe, nullptr, nullptr);
			} else {
				st.full_text.append(piece);
			}
		};
	}

	std::function<bool()> ka_fn;
	if (stream) {
		ka_fn = [&]() {
			const bool ok = sse.send_keepalive_comment();
			if (!ok)
				cancel_all_jobs();
			return ok;
		};
		if (return_progress) {
			jobs[0]->on_prefill = [&](const PrefillEvent &ev,
			                          std::chrono::steady_clock::time_point queued_at) {
				JsonValue chunk = JsonValue::make_object();
				chunk["id"] = comp_id;
				chunk["object"] = "text_completion";
				chunk["created"] = created_ts;
				chunk["model"] = model_alias_;
				JsonValue ch = JsonValue::make_object();
				ch["index"] = 0;
				ch["text"] = "";
				ch["finish_reason"] = JsonValue(nullptr);
				JsonValue choices = JsonValue::make_array();
				choices.push_back(std::move(ch));
				chunk["choices"] = std::move(choices);
				chunk["prompt_progress"] = prompt_progress_value(
					ev.total, ev.cached, ev.processed,
					std::chrono::duration<double, std::milli>(ev.at - queued_at)
						.count());
				if (!sse.send_json(chunk))
					cancel_all_jobs();
			};
		}
	}

	std::string reject_msg;
	if (int rej = enqueue_and_wait_many(fd, jobs, reject_msg, ka_fn); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable", "service_unavailable");
		return;
	}

	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		const auto &jp = jobs[ci];
		if (jp->stats.cancelled || jp->cancel_flag.load(std::memory_order_relaxed) || !sse.ok) {
			sse.finish_eof();
			return;
		}
		if (jp->rc != 0) {
			const int code = (jp->rc == -ENOENT)
			                         ? 404
			                         : ((jp->rc == -ENOSPC || jp->rc == -EINVAL) ? 400 : 500);
			const char *type =
				(code == 404) ? "not_found_error"
					      : ((code == 400) ? "invalid_request_error" : "server_error");
			std::string msg = jp->err;
			if (msg.empty())
				msg = (jp->rc == -ENOSPC) ? "prompt exceeds KV pool capacity"
				                          : "generation failed";
			if (!sse.started)
				send_json_error(fd, code, msg, type);
			else
				sse.send_error_and_finish(msg, type);
			return;
		}
		if (gconstraints[ci] && gconstraints[ci]->overflowed()) {
			const std::string msg =
				"the GBNF grammar exceeded the decoder's parse-state limit; simplify the grammar";
			if (!sse.started)
				send_json_error(fd, 500, msg, "server_error");
			else
				sse.send_error_and_finish(msg, "server_error");
			return;
		}
	}

	uint64_t total_comp_tokens = 0u;
	std::vector<const char *> finish_reasons(n_choices, "stop");
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		total_comp_tokens += jobs[ci]->stats.generated_tokens;
		finish_reasons[ci] = compute_finish_reason(jobs[ci]->req, jobs[ci]->stats, engine_.tokenizer());
	}
	JsonValue usage = build_usage_json(jobs[0]->stats, /*include_prediction_details=*/false,
	                                   total_comp_tokens);

	if (stream) {
		for (uint32_t ci = 0u; ci < n_choices; ci++) {
			auto &st = states[ci];
			if (echo && !st.echo_sent) {
				st.echo_sent = true;
				send_sse_text(ci, echo_prompt, nullptr, nullptr);
			}
			std::string u8_rem = st.utf8_buf.finish();
			if (!u8_rem.empty())
				send_sse_text(ci, u8_rem, nullptr, nullptr);
			send_sse_text(ci, "", finish_reasons[ci], nullptr);
		}
		if (include_usage)
			send_sse_text(0u, "", nullptr, &usage);
		sse.finish_done();
		return;
	}

	JsonValue choices = JsonValue::make_array();
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto &st = states[ci];
		JsonValue ch = JsonValue::make_object();
		ch["index"]         = static_cast<int64_t>(ci);
		ch["text"]          = st.full_text;
		ch["finish_reason"] = finish_reasons[ci];
		if (jobs[ci]->req.include_logprobs)
			ch["logprobs"] = completion_logprobs_json(engine_.tokenizer(), st.lp_all, st.lp_text_offset);
		choices.push_back(std::move(ch));
	}

	JsonValue resp = JsonValue::make_object();
	resp["id"]      = comp_id;
	resp["object"]  = "text_completion";
	resp["created"] = created_ts;
	resp["model"]   = model_alias_;
	resp["choices"] = std::move(choices);
	resp["usage"]   = std::move(usage);

	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_anthropic_messages(int fd,
					     const std::string &body,
					     const std::unordered_map<std::string, std::string> &headers)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, ApiErrorStyle::Anthropic))
		return;
	if (engine_.config().is_encoder_only()) {
		send_anthropic_error(fd, 400, "model does not support text generation");
		return;
	}
	AnthropicParseResult p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_anthropic_messages_request(j, p, perr, engine_.has_vision() ? &media_opts : nullptr,
					     kMaxRequestImages) != 0) {
		send_anthropic_error(fd, 400, perr);
		return;
	}

	AdapterJobSpec spec;
	spec.messages            = &p.messages;
	spec.tools               = &p.tools;
	spec.chat_tools          = &p.chat_tools;
	spec.tool_choice         = p.tool_choice;
	spec.parallel_tool_calls = p.parallel_tool_calls;
	spec.enable_thinking     = p.enable_thinking;
	spec.max_tokens          = p.max_tokens;
	spec.temperature         = p.temperature;
	spec.top_p               = p.top_p;
	spec.top_k               = p.top_k;
	spec.stop_sequences      = &p.stop_sequences;
	spec.images              = &p.images;
	spec.image_details       = &p.image_details;
	OpenAiSamplerFields samplers;
	samplers.min_p = p.min_p;
	samplers.repeat_penalty = p.repeat_penalty;
	spec.samplers = &samplers;
	spec.thinking_budget_tokens = p.thinking_budget_tokens;
	PreparedAdapterJob prep;
	if (const int code = prepare_adapter_job(spec, prep, perr); code != 0) {
		send_anthropic_error(fd, code, perr);
		return;
	}
	const std::shared_ptr<PendingJob> job = prep.job;
	if (const int lcode = parse_request_lora_selection(j, job->req, perr); lcode != 0) {
		send_anthropic_error(fd, lcode, perr);
		return;
	}
	scope::ScopeHookError scope_err;
	auto scope_guard = scope_server_
	    ? scope_server_->attach_request_hooks(headers, model_alias_, engine_.tokenizer(),
						  job->req, job->on_scope_prefill, job->on_scope_token,
						  scope::is_loopback_peer(fd), &scope_err)
	    : scope::ScopeServer::RequestHookGuard{};
	if (scope_err.http_status != 0) {
		send_anthropic_error(fd, scope_err.http_status, scope_err.detail);
		return;
	}

	AnthropicMessageBuilder builder(make_anthropic_message_id(), model_alias_, p.stream,
					static_cast<uint32_t>(job->req.prompt_ids.size()));
	SseStream sse{fd, job->cancel_flag};
	auto emit = [&](const std::string &frames) {
		if (!frames.empty())
			(void)sse.send_raw(frames);
	};
	/* A failure is an HTTP error until the first event has gone out, an in-band error event after. */
	auto fail = [&](int code, const std::string &msg) {
		if (!sse.started) {
			send_anthropic_error(fd, code, msg);
		} else {
			emit(builder.error(anthropic_error_type_for_status(code), msg));
			sse.finish_eof();
		}
	};
	OutputRouter router(prep.split_reasoning, prep.tools_active, prep.tool_format, &p.tools, prep.constraint != nullptr,
			    p.parallel_tool_calls,
			    {[&](const std::string &t) { emit(builder.add_thinking(t)); },
			     [&](const std::string &t) { emit(builder.add_text(t)); },
			     [&](const ParsedToolCall &c) {
				     emit(builder.add_tool_use(make_anthropic_tool_use_id(), c.name, c.arguments));
			     }});
	if (!scope_err.edit_reply_prefix.empty())
		router.prime(engine_.tokenizer(), scope_err.edit_reply_prefix);

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			sse.ok = false;
			return;
		}
		router.feed(piece);
	};

	if (p.stream)
		job->on_keepalive = [&]() {
			return sse.send_raw("event: ping\ndata: {\"type\":\"ping\"}\n\n");
		};

	std::string reject_msg;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_anthropic_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable");
		return;
	}
	if (job->cancel_flag.load(std::memory_order_relaxed) || !sse.ok) {
		sse.finish_eof(); /* the client went away (or stopped reading) */
		return;
	}
	if (job->stats.cancelled || job->rc == -ECANCELED) {
		fail(503, job->err.empty() ? "request cancelled" : job->err);
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ENOENT)
			fail(404, job->err.empty() ? "LoRA adapter not found" : job->err);
		else if (job->rc == -ENOSPC)
			fail(400, job->err.empty() ? "prompt exceeds KV pool capacity" : job->err);
		else if (job->rc == -EINVAL)
			fail(400, job->err.empty() ? "invalid generation options" : job->err);
		else
			fail(500, job->err.empty() ? "generation failed" : job->err);
		return;
	}
	/* The grammar outgrew the matcher's state cap mid-decode: report it instead of an empty end_turn. */
	if (prep.constraint && prep.constraint->overflowed()) {
		fail(500, "the tool grammar exceeded the decoder's parse-state limit; simplify the tool input_schema "
			  "(fewer anyOf branches or optional properties)");
		return;
	}

	router.finish();
	const RunStats &st        = job->stats;
	const size_t    n_calls   = router.tool_calls();
	const bool      hit_length = std::strcmp(compute_finish_reason(job->req, st, engine_.tokenizer()), "length") == 0;
	if (n_calls > 0u)
		tool_calls_total_.fetch_add(n_calls, std::memory_order_relaxed);
	const char *stop_reason = anthropic_stop_reason(hit_length, st.stopped_by_sequence, n_calls > 0u);
	const std::string stop_sequence =
		std::strcmp(stop_reason, "stop_sequence") == 0 ? st.matched_stop : std::string();
	const AnthropicUsage usage = anthropic_usage(st.prompt_tokens, st.cached_prompt_tokens,
	                                             st.cache_created_tokens, st.generated_tokens);
	emit(builder.finish(stop_reason, stop_sequence, usage));
	if (p.stream) {
		sse.finish_eof();
		return;
	}
	send_http_response(fd, 200, "application/json",
			   format_anthropic_message_response(builder.id(), model_alias_, builder.blocks(), stop_reason,
							     stop_sequence, usage));
}

void CinderServer::handle_anthropic_count_tokens(int fd, const std::string &body)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, ApiErrorStyle::Anthropic))
		return;
	AnthropicParseResult p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_anthropic_count_tokens_request(j, p, perr, engine_.has_vision() ? &media_opts : nullptr,
						 kMaxRequestImages) != 0) {
		send_anthropic_error(fd, 400, perr);
		return;
	}
	/* The prompt /v1/messages would feed the engine: the same template, tools and thinking flag. */
	const bool tools_active = !p.tools.empty() && p.tool_choice.mode != ToolChoiceMode::None;
	if (tools_active) {
		const ResolvedToolFormat resolved = resolve_tool_call_format(
			opts_.tool_call_parser, engine_.tokenizer().chat_template(),
			engine_.tokenizer(), engine_.config().arch);
		if (resolved.format == ToolCallFormat::None) {
			send_anthropic_error(
				fd, 400,
				"tool calling is not supported for this model's chat template");
			return;
		}
	}
	std::vector<int32_t> ids;
	uint32_t sys_prefix_len = 0u;
	if (engine_.tokenizer().format_messages(
		    engine_.config().arch, p.messages, true, p.enable_thinking, ids,
		    &sys_prefix_len, tools_active ? &p.chat_tools : nullptr, nullptr, &perr) != 0) {
		send_anthropic_error(fd, 400,
		                     perr.empty() ? "failed to render chat template" : perr);
		return;
	}
	if (!p.images.empty()) {
		/* Exact count from grid geometry alone: no ViT encode. */
		std::vector<VisionImageSpan> spans;
		if (expand_image_prompt(engine_.tokenizer(), engine_.vision_config(), p.images, p.image_details, ids,
					spans, perr) != 0) {
			send_anthropic_error(fd, 400, perr);
			return;
		}
	}
	JsonValue root = JsonValue::make_object();
	root["input_tokens"] = static_cast<int64_t>(ids.size());
	send_http_response(fd, 200, "application/json", json_stringify(root));
}

void CinderServer::handle_tokenize(int fd, const std::string &body)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;
	const JsonValue *content = j.find("content");
	if (!content || content->is_null())
		content = j.find("prompt");
	if (!content || !content->is_string()) {
		send_json_error(fd, 400, "'content' must be a string");
		return;
	}
	bool add_special = false, with_pieces = false;
	for (const auto &[key, dst] :
	     {std::pair<const char *, bool *>{"add_special", &add_special},
	      std::pair<const char *, bool *>{"with_pieces", &with_pieces}}) {
		if (const JsonValue *v = j.find(key); v && !v->is_null()) {
			if (!v->is_bool()) {
				send_json_error(fd, 400,
				                std::string("'") + key + "' must be a boolean");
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
		                        " tokens");
		return;
	}
	JsonValue tokens = JsonValue::make_array();
	JsonValue pieces = JsonValue::make_array();
	for (int32_t id : ids) {
		tokens.push_back(static_cast<int64_t>(id));
		if (with_pieces) {
			JsonValue pc = JsonValue::make_object();
			pc["id"] = static_cast<int64_t>(id);
			pc["piece"] = utf8_lossy(engine_.tokenizer().decode_token(id));
			pieces.push_back(std::move(pc));
		}
	}
	JsonValue root = JsonValue::make_object();
	root["tokens"] = std::move(tokens);
	root["count"] = static_cast<int64_t>(ids.size());
	if (with_pieces)
		root["pieces"] = std::move(pieces);
	send_http_response(fd, 200, "application/json", json_stringify(root));
}

void CinderServer::handle_detokenize(int fd, const std::string &body)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;
	const JsonValue *tv = j.find("tokens");
	if (!tv || !tv->is_array()) {
		send_json_error(fd, 400, "'tokens' must be an array of token ids");
		return;
	}
	const uint32_t vocab = engine_.config().vocab_size;
	const size_t cap =
		static_cast<size_t>(std::max<uint32_t>(engine_.options().context_len, 1u)) * 2u;
	if (tv->as_array().size() > cap) {
		send_json_error(fd, 400,
		                "'tokens' accepts at most " + std::to_string(cap) + " entries");
		return;
	}
	std::string text;
	for (size_t i = 0u; i < tv->as_array().size(); i++) {
		int64_t id = 0;
		if (!json_integer(tv->as_array()[i], id) || id < 0 ||
		    id >= static_cast<int64_t>(vocab)) {
			send_json_error(fd, 400,
			                "'tokens[" + std::to_string(i) +
			                        "]' must be an integer in [0, " +
			                        std::to_string(vocab) + ")");
			return;
		}
		text += engine_.tokenizer().decode_token(static_cast<int32_t>(id));
	}
	JsonValue root = JsonValue::make_object();
	root["content"] = utf8_lossy(text);
	send_http_response(fd, 200, "application/json", json_stringify(root));
}

void CinderServer::handle_responses(int fd,
				    const std::string &body,
				    const std::unordered_map<std::string, std::string> &headers)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;
	if (engine_.config().is_encoder_only()) {
		send_json_error(fd, 400, "model does not support text generation");
		return;
	}
	ResponsesParseResult p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	const VideoLoadOptions video_opts = make_video_options(opts_.engine);
	const bool native_vid =
		engine_.has_vision() && vision_uses_native_video(engine_.vision_config());
	const AudioDecodeOptions audio_vlm_opts =
		make_vlm_audio_options(engine_.audio_vlm_config());
	if (parse_openai_responses_request(
		    j, p, perr, engine_.has_vision() ? &media_opts : nullptr, kMaxRequestImages,
		    engine_.has_vision() ? &video_opts : nullptr, native_vid,
		    engine_.has_audio_vlm() ? &audio_vlm_opts : nullptr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}

	const int64_t now_sec = static_cast<int64_t>(std::time(nullptr));
	std::shared_ptr<const StoredResponseRecord> prev_rec;
	std::vector<ChatMessage> chained_messages;
	const std::vector<ChatMessage> *effective_messages = &p.messages;
	if (!p.previous_response_id.empty()) {
		if (responses_store_)
			prev_rec = responses_store_->get(p.previous_response_id, now_sec);
		if (!prev_rec) {
			JsonValue eo = JsonValue::make_object();
			eo["message"] = "Previous response not found: " + p.previous_response_id;
			eo["type"]    = "invalid_request_error";
			eo["code"]    = "response_not_found";
			JsonValue root = JsonValue::make_object();
			root["error"] = std::move(eo);
			send_http_response(fd, 404, "application/json", json_stringify(root));
			return;
		}
		bool prev_has_media = false;
		for (const auto &msg : prev_rec->conversation_messages) {
			for (const auto &part : msg.parts) {
				if (part.kind != ChatContentPart::Kind::Text) {
					prev_has_media = true;
					break;
				}
			}
			if (prev_has_media)
				break;
		}
		if (prev_has_media) {
			send_json_error(fd, 400,
			                "previous_response_id chaining is not supported for responses "
			                "containing image, video, or audio inputs; resend media items in 'input'");
			return;
		}
		if (!p.instructions.empty()) {
			ChatMessage sm;
			sm.role    = "system";
			sm.content = p.instructions;
			chained_messages.push_back(std::move(sm));
		}
		chained_messages.insert(chained_messages.end(),
		                        prev_rec->conversation_messages.begin(),
		                        prev_rec->conversation_messages.end());
		chained_messages.insert(chained_messages.end(),
		                        p.turn_messages.begin(),
		                        p.turn_messages.end());
		effective_messages = &chained_messages;
	}

	AdapterJobSpec spec;
	spec.messages            = effective_messages;
	spec.tools               = &p.tools;
	spec.chat_tools          = &p.chat_tools;
	spec.tool_choice         = p.tool_choice;
	spec.parallel_tool_calls = p.parallel_tool_calls;
	spec.images              = &p.images;
	spec.image_details       = &p.image_details;
	spec.videos = &p.videos;
	spec.video_details = &p.video_details;
	spec.audios = &p.audios;
	spec.prompt_cache_key = p.prompt_cache_key;
	spec.gbnf_grammar     = p.grammar;
	if (p.text_format.kind == ResponsesTextFormat::Kind::JsonObject) {
		spec.format.kind = ResponseFormat::Kind::JsonObject;
	} else if (p.text_format.kind == ResponsesTextFormat::Kind::JsonSchema) {
		spec.format.kind   = ResponseFormat::Kind::JsonSchema;
		spec.format.schema = &p.text_format.schema;
	}
	spec.enable_thinking = p.enable_thinking.value_or(opts_.default_enable_thinking);
	spec.max_tokens      = p.max_output_tokens;
	spec.temperature     = p.temperature;
	spec.top_p           = p.top_p;
	spec.samplers = &p.samplers;
	spec.reasoning_effort = p.reasoning_effort;
	PreparedAdapterJob prep;
	if (const int code = prepare_adapter_job(spec, prep, perr); code != 0) {
		send_json_error(fd, code, perr);
		return;
	}
	if (const int lcode = parse_request_lora_selection(j, prep.job->req, perr); lcode != 0) {
		send_json_error(fd, lcode, perr,
		                lcode == 404 ? "not_found_error" : "invalid_request_error");
		return;
	}
	scope::ScopeHookError scope_err;
	auto scope_guard = scope_server_
	    ? scope_server_->attach_request_hooks(headers, model_alias_, engine_.tokenizer(),
						  prep.job->req, prep.job->on_scope_prefill, prep.job->on_scope_token,
						  scope::is_loopback_peer(fd), &scope_err)
	    : scope::ScopeServer::RequestHookGuard{};
	if (scope_err.http_status != 0) {
		send_json_error(fd, scope_err.http_status, scope_err.detail);
		return;
	}
	const std::shared_ptr<PendingJob> job = prep.job;

	ResponsesBuilder builder(make_responses_id("resp_"), model_alias_, static_cast<int64_t>(std::time(nullptr)), p.echo,
				 p.stream);
	SseStream sse{fd, job->cancel_flag};
	auto emit = [&](const std::string &frames) {
		if (!frames.empty())
			(void)sse.send_raw(frames);
	};
	/* A failure is an HTTP error until the first event has gone out, a response.failed event after. */
	auto fail = [&](int code, const std::string &msg) {
		const char *err_type =
			(code == 404) ? "not_found_error"
				      : ((code == 400) ? "invalid_request_error"
		                                       : (code == 503 ? "service_unavailable"
		                                                      : "server_error"));
		if (!sse.started) {
			send_json_error(fd, code, msg, err_type);
		} else {
			emit(builder.fail(code == 404 ? "not_found_error"
			                              : (code == 400 ? "invalid_request_error"
			                                             : "server_error"),
			                  msg));
			sse.finish_eof();
		}
	};
	OutputRouter router(prep.split_reasoning, prep.tools_active, prep.tool_format, &p.tools, prep.constraint != nullptr,
			    p.parallel_tool_calls,
			    {[&](const std::string &t) { emit(builder.add_reasoning(t)); },
			     [&](const std::string &t) { emit(builder.add_text(t)); },
			     [&](const ParsedToolCall &c) { emit(builder.add_function_call(make_tool_call_id(), c.name, c.arguments)); }});
	if (!scope_err.edit_reply_prefix.empty())
		router.prime(engine_.tokenizer(), scope_err.edit_reply_prefix);

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			sse.ok = false;
			return;
		}
		router.feed(piece);
	};

	if (p.stream)
		job->on_keepalive = [&]() { return sse.send_keepalive_comment(); };

	std::string reject_msg;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable", "service_unavailable");
		return;
	}
	if (job->cancel_flag.load(std::memory_order_relaxed) || !sse.ok) {
		sse.finish_eof(); /* the client went away (or stopped reading) */
		return;
	}
	if (job->stats.cancelled || job->rc == -ECANCELED) {
		fail(503, job->err.empty() ? "request cancelled" : job->err);
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ENOENT)
			fail(404, job->err.empty() ? "LoRA adapter not found" : job->err);
		else if (job->rc == -ENOSPC)
			fail(400, job->err.empty() ? "prompt exceeds KV pool capacity" : job->err);
		else if (job->rc == -EINVAL)
			fail(400, job->err.empty() ? "invalid generation options" : job->err);
		else
			fail(500, job->err.empty() ? "generation failed" : job->err);
		return;
	}
	/* The grammar outgrew the matcher's state cap mid-decode: report it instead of an empty "completed". */
	if (prep.constraint && prep.constraint->overflowed()) {
		fail(500, "the text.format / tool grammar exceeded the decoder's parse-state limit; simplify the schema "
			  "(fewer anyOf branches or optional properties)");
		return;
	}

	router.finish();
	const RunStats &st         = job->stats;
	const size_t    n_calls    = router.tool_calls();
	const bool      hit_length = std::strcmp(compute_finish_reason(job->req, st, engine_.tokenizer()), "length") == 0;
	if (n_calls > 0u)
		tool_calls_total_.fetch_add(n_calls, std::memory_order_relaxed);
	const ResponsesUsage usage =
		responses_usage(st.prompt_tokens, st.cached_prompt_tokens, st.generated_tokens, router.reasoning_tokens());
	const std::string finish_frames = builder.finish(hit_length, usage);
	const std::string final_json    = builder.response_json();
	if (p.store && responses_store_ && responses_store_->enabled()) {
		StoredResponseRecord rec;
		rec.id                   = builder.id();
		rec.previous_response_id = p.previous_response_id;
		rec.model                = model_alias_;
		rec.created_at           = now_sec;
		rec.response_json        = final_json;
		if (prev_rec) {
			rec.conversation_messages = prev_rec->conversation_messages;
		}
		rec.conversation_messages.insert(rec.conversation_messages.end(),
		                                 p.turn_messages.begin(),
		                                 p.turn_messages.end());
		rec.conversation_messages.push_back(
			responses_items_to_assistant_message(builder.items()));
		rec.input_items = p.input_items;
		(void)responses_store_->put(std::move(rec), static_cast<int64_t>(std::time(nullptr)));
	}
	emit(finish_frames);
	if (p.stream) {
		sse.finish_eof();
		return;
	}
	send_http_response(fd, 200, "application/json", final_json);
}

void CinderServer::handle_responses_get(int fd, const std::string &id)
{
	auto send_not_found = [&]() {
		JsonValue eo = JsonValue::make_object();
		eo["message"] = "Response not found: " + id;
		eo["type"]    = "invalid_request_error";
		eo["code"]    = "response_not_found";
		JsonValue root = JsonValue::make_object();
		root["error"] = std::move(eo);
		send_http_response(fd, 404, "application/json", json_stringify(root));
	};
	if (!responses_store_ || id.empty()) {
		send_not_found();
		return;
	}
	auto rec = responses_store_->get(id, static_cast<int64_t>(std::time(nullptr)));
	if (!rec) {
		send_not_found();
		return;
	}
	send_http_response(fd, 200, "application/json", rec->response_json);
}

void CinderServer::handle_responses_delete(int fd, const std::string &id)
{
	if (!responses_store_ || id.empty() || !responses_store_->erase(id)) {
		JsonValue eo = JsonValue::make_object();
		eo["message"] = "Response not found: " + id;
		eo["type"]    = "invalid_request_error";
		eo["code"]    = "response_not_found";
		JsonValue root = JsonValue::make_object();
		root["error"] = std::move(eo);
		send_http_response(fd, 404, "application/json", json_stringify(root));
		return;
	}
	JsonValue resp = JsonValue::make_object();
	resp["id"]      = id;
	resp["object"]  = "response.deleted";
	resp["deleted"] = true;
	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_responses_input_items(int fd, const std::string &id,
                                                const std::string &query)
{
	auto send_not_found = [&]() {
		JsonValue eo = JsonValue::make_object();
		eo["message"] = "Response not found: " + id;
		eo["type"]    = "invalid_request_error";
		eo["code"]    = "response_not_found";
		JsonValue root = JsonValue::make_object();
		root["error"] = std::move(eo);
		send_http_response(fd, 404, "application/json", json_stringify(root));
	};
	if (!responses_store_ || id.empty()) {
		send_not_found();
		return;
	}
	auto rec = responses_store_->get(id, static_cast<int64_t>(std::time(nullptr)));
	if (!rec) {
		send_not_found();
		return;
	}

	size_t limit = 20u;
	std::string limit_s;
	if (find_query_param(query, "limit", limit_s)) {
		bool digits_ok = !limit_s.empty();
		for (char c : limit_s) {
			if (c < '0' || c > '9') {
				digits_ok = false;
				break;
			}
		}
		unsigned long v = 0ul;
		if (digits_ok) {
			char *endp = nullptr;
			errno = 0;
			v = std::strtoul(limit_s.c_str(), &endp, 10);
			if (errno != 0 || !endp || *endp != '\0' || v < 1ul || v > 100ul)
				digits_ok = false;
		}
		if (!digits_ok) {
			send_json_error(fd, 400, "'limit' must be an integer between 1 and 100");
			return;
		}
		limit = static_cast<size_t>(v);
	}
	bool asc = false;
	std::string order_s;
	if (find_query_param(query, "order", order_s)) {
		if (order_s == "asc") {
			asc = true;
		} else if (order_s == "desc") {
			asc = false;
		} else {
			send_json_error(fd, 400, "'order' must be \"asc\" or \"desc\"");
			return;
		}
	}
	std::string after_s;
	const bool has_after = find_query_param(query, "after", after_s);
	if (has_after && after_s.empty()) {
		send_json_error(fd, 400, "'after' must not be empty");
		return;
	}
	std::string before_s;
	const bool has_before = find_query_param(query, "before", before_s);
	if (has_before && before_s.empty()) {
		send_json_error(fd, 400, "'before' must not be empty");
		return;
	}

	std::vector<JsonValue> ordered = rec->input_items;
	if (!asc)
		std::reverse(ordered.begin(), ordered.end());
	size_t start_idx = 0u;
	size_t end_idx   = ordered.size();
	if (has_after) {
		size_t found = ordered.size();
		for (size_t i = 0u; i < ordered.size(); i++) {
			if (const JsonValue *iv = ordered[i].find("id");
			    iv && iv->is_string() && iv->as_string() == after_s) {
				found = i;
				break;
			}
		}
		if (found == ordered.size()) {
			send_json_error(fd, 400, "unknown 'after' cursor: " + after_s);
			return;
		}
		start_idx = found + 1u;
	}
	if (has_before) {
		size_t found = ordered.size();
		for (size_t i = 0u; i < ordered.size(); i++) {
			if (const JsonValue *iv = ordered[i].find("id");
			    iv && iv->is_string() && iv->as_string() == before_s) {
				found = i;
				break;
			}
		}
		if (found == ordered.size()) {
			send_json_error(fd, 400, "unknown 'before' cursor: " + before_s);
			return;
		}
		end_idx = found;
	}
	if (start_idx >= end_idx) {
		ordered.clear();
	} else if (start_idx > 0u || end_idx < ordered.size()) {
		std::vector<JsonValue> sliced;
		sliced.reserve(end_idx - start_idx);
		for (size_t i = start_idx; i < end_idx; i++)
			sliced.push_back(std::move(ordered[i]));
		ordered = std::move(sliced);
	}
	const bool has_more = ordered.size() > limit;
	if (has_more)
		ordered.resize(limit);

	JsonValue data = JsonValue::make_array();
	std::string first_id;
	std::string last_id;
	for (size_t i = 0u; i < ordered.size(); i++) {
		if (const JsonValue *iv = ordered[i].find("id"); iv && iv->is_string()) {
			if (i == 0u)
				first_id = iv->as_string();
			last_id = iv->as_string();
		}
		data.push_back(std::move(ordered[i]));
	}

	JsonValue resp = JsonValue::make_object();
	resp["object"]   = "list";
	resp["data"]     = std::move(data);
	resp["first_id"] = first_id.empty() ? JsonValue(nullptr) : JsonValue(first_id);
	resp["last_id"]  = last_id.empty() ? JsonValue(nullptr) : JsonValue(last_id);
	resp["has_more"] = has_more;
	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_slots_list(int fd)
{
	const Phase ph = phase_.load(std::memory_order_acquire);
	if (ph == Phase::Dormant) {
		send_http_response(fd, 200, "application/json", "[]");
		return;
	}
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/false)) {
		send_json_error(fd, 503, "server not ready", "service_unavailable");
		return;
	}
	const auto slots = engine_.list_slot_statuses();
	JsonValue arr = JsonValue::make_array();
	for (const auto &st : slots) {
		JsonValue o = JsonValue::make_object();
		o["id"]              = static_cast<int64_t>(st.id);
		o["is_processing"]   = st.is_processing;
		o["n_ctx"]           = static_cast<int64_t>(st.n_ctx);
		o["id_task"]         = static_cast<int64_t>(st.id_task);
		o["n_past"]          = static_cast<int64_t>(st.n_past);
		o["n_decoded"]       = static_cast<int64_t>(st.n_decoded);
		o["has_snapshot"]    = st.has_snapshot;
		o["snapshot_tokens"] = static_cast<int64_t>(st.snapshot_tokens);
		arr.push_back(std::move(o));
	}
	send_http_response(fd, 200, "application/json", json_stringify(arr));
}

void CinderServer::handle_slot_action(int fd, const std::string &slot_id_str,
                                      const std::string &query, const std::string &body)
{
	if (slot_id_str.empty()) {
		send_json_error(fd, 400, "invalid slot id");
		return;
	}
	for (unsigned char c : slot_id_str) {
		if (c < '0' || c > '9') {
			send_json_error(fd, 400, "slot id must be a non-negative integer");
			return;
		}
	}
	char *endp = nullptr;
	errno = 0;
	const unsigned long raw_id = std::strtoul(slot_id_str.c_str(), &endp, 10);
	if (errno != 0 || !endp || *endp != '\0' || raw_id > UINT32_MAX) {
		send_json_error(fd, 400, "invalid slot id");
		return;
	}
	const uint32_t slot_id = static_cast<uint32_t>(raw_id);

	std::string action;
	if (!find_query_param(query, "action", action) ||
	    (action != "save" && action != "restore" && action != "erase")) {
		send_json_error(fd, 400, "query parameter 'action' must be save, restore, or erase");
		return;
	}

	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/false)) {
		send_json_error(fd, 503, "engine not resident", "service_unavailable");
		return;
	}
	if (slot_id >= engine_.max_batch_slots()) {
		send_json_error(fd, 400, "slot id out of range");
		return;
	}

	if (action == "erase") {
		uint32_t erased = 0u;
		const int rc = engine_.erase_slot_snapshot(slot_id, erased);
		if (rc == -EBUSY) {
			send_json_error(fd, 409, "slot is currently processing", "conflict");
			return;
		}
		if (rc != 0) {
			send_json_error(fd, 400, "failed to erase slot");
			return;
		}
		JsonValue resp = JsonValue::make_object();
		resp["id_slot"]  = static_cast<int64_t>(slot_id);
		resp["n_erased"] = static_cast<int64_t>(erased);
		send_http_response(fd, 200, "application/json", json_stringify(resp));
		return;
	}

	if (opts_.slot_save_path.empty()) {
		send_json_error(fd, 501, "slot save/restore requires --slot-save-path", "not_implemented");
		return;
	}

	JsonValue j;
	std::string jerr;
	if (json_parse(body, j, &jerr) != 0 || !j.is_object()) {
		send_json_error(fd, 400, jerr.empty() ? "request body must be a JSON object" : jerr);
		return;
	}
	const JsonValue *fv = j.find("filename");
	if (!fv || !fv->is_string() || !is_valid_slot_filename(fv->as_string())) {
		send_json_error(fd, 400,
		                "'filename' must be a safe basename (1..128 chars, [A-Za-z0-9._-], no '..' or '/')");
		return;
	}
	std::string dir_err;
	if (const int drc = ensure_slot_save_directory(opts_.slot_save_path, /*allow_create=*/false, &dir_err);
	    drc != 0) {
		const int http_code = (drc == -ELOOP || drc == -ENOTDIR) ? 400 : 500;
		send_json_error(fd, http_code,
		                dir_err.empty() ? "slot save directory validation failed" : dir_err,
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
			send_json_error(fd, 409, "slot is currently processing", "conflict");
			return;
		}
		if (grc == -ENOENT || !snap) {
			send_json_error(fd, 404, "slot has no snapshot to save", "not_found_error");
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
			send_json_error(fd, http_code,
			                io_err.empty() ? "failed to save slot snapshot" : io_err,
			                http_code == 400 ? "invalid_request_error" : "server_error");
			return;
		}
		const double ms = std::chrono::duration<double, std::milli>(
			std::chrono::steady_clock::now() - t0).count();
		JsonValue timings = JsonValue::make_object();
		timings["save_ms"] = ms;
		JsonValue resp = JsonValue::make_object();
		resp["id_slot"]   = static_cast<int64_t>(slot_id);
		resp["filename"]  = filename;
		resp["n_saved"]   = static_cast<int64_t>(snap->tokens.size());
		resp["n_written"] = static_cast<int64_t>(n_written);
		resp["timings"]   = std::move(timings);
		send_http_response(fd, 200, "application/json", json_stringify(resp));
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
		send_json_error(fd, 404, "slot snapshot file not found: " + filename, "not_found_error");
		return;
	}
	if (rrc == -EINVAL || rrc == -ELOOP) {
		send_json_error(fd, 400,
		                io_err.empty() ? "incompatible or invalid slot snapshot file" : io_err);
		return;
	}
	if (rrc != 0) {
		send_json_error(fd, 500, io_err.empty() ? "failed to read slot snapshot" : io_err,
		                "server_error");
		return;
	}
	uint32_t n_restored = 0u;
	const int irc = engine_.install_slot_snapshot(slot_id, std::move(tokens), std::move(pri),
	                                              std::move(sec), n_restored);
	if (irc == -EBUSY) {
		send_json_error(fd, 409, "slot is currently processing", "conflict");
		return;
	}
	if (irc != 0) {
		send_json_error(fd, 500, "failed to install slot snapshot", "server_error");
		return;
	}
	const double ms = std::chrono::duration<double, std::milli>(
		std::chrono::steady_clock::now() - t0).count();
	JsonValue timings = JsonValue::make_object();
	timings["restore_ms"] = ms;
	JsonValue resp = JsonValue::make_object();
	resp["id_slot"]    = static_cast<int64_t>(slot_id);
	resp["filename"]   = filename;
	resp["n_restored"] = static_cast<int64_t>(n_restored);
	resp["n_read"]     = static_cast<int64_t>(n_read);
	resp["timings"]    = std::move(timings);
	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

/* ---- Ollama-compatible API (/api routes, engine/server_ollama.h) ---- */

namespace
{

int64_t wall_clock_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::system_clock::now().time_since_epoch())
	        .count();
}

int64_t ns_since(std::chrono::steady_clock::time_point t0)
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::steady_clock::now() - t0)
	        .count();
}

/* Total size of the model files on disk (a file, or every regular file under a checkpoint directory). */
int64_t model_disk_bytes(const std::string &path)
{
	namespace fs = std::filesystem;
	std::error_code ec;
	if (fs::is_regular_file(path, ec))
		return static_cast<int64_t>(fs::file_size(path, ec));
	int64_t total = 0;
	for (fs::recursive_directory_iterator
	             it(path, fs::directory_options::skip_permission_denied, ec),
	     end;
	     !ec && it != end; it.increment(ec)) {
		std::error_code fec;
		if (it->is_regular_file(fec))
			total += static_cast<int64_t>(it->file_size(fec));
	}
	return total;
}

/* The sampler options of an Ollama request, applied over the engine defaults (every unset one stays the sentinel). */
void apply_ollama_options(const OllamaOptions &o, GenerateRequest &req)
{
	req.min_p = o.min_p;
	req.typical_p = o.typical_p;
	req.repeat_penalty = o.repeat_penalty;
	req.repeat_last_n = o.repeat_last_n;
	req.xtc_probability = o.xtc_probability;
	req.xtc_threshold = o.xtc_threshold;
	req.dry_multiplier = o.dry_multiplier;
	req.dry_base = o.dry_base;
	req.dry_allowed_length = o.dry_allowed_length;
	req.dry_penalty_last_n = o.dry_penalty_last_n;
	req.dry_sequence_breakers = o.dry_sequence_breakers;
	req.has_dry_sequence_breakers = o.has_dry_sequence_breakers;
	req.presence_penalty = o.presence_penalty;
	req.frequency_penalty = o.frequency_penalty;
	req.seed = o.seed;
	req.has_seed = o.has_seed;
}

/* True when the rendered prompt ends inside an open <think> block (the template prefilled it). */
bool prompt_ends_in_open_think(const Tokenizer &tok, const std::vector<int32_t> &ids)
{
	constexpr std::string_view kOpen = "<think>";
	std::string tail;
	for (size_t i = ids.size() > 4u ? ids.size() - 4u : 0u; i < ids.size(); i++)
		tail += tok.decode_token(ids[i]);
	while (!tail.empty() && std::isspace(static_cast<unsigned char>(tail.back())))
		tail.pop_back();
	return tail.size() >= kOpen.size() &&
	       tail.compare(tail.size() - kOpen.size(), kOpen.size(), kOpen) == 0;
}

} /* namespace */

/* An /api/chat or /api/generate request in engine terms; run_ollama_generation prepares, runs and answers it. */
struct CinderServer::OllamaGeneration {
	AdapterJobSpec spec;
	const OllamaOptions *options = nullptr;
	OllamaThink think;
	const std::unordered_map<std::string, std::string> *headers = nullptr;
	std::string model;
	std::vector<LoraRequestItem> loras;
	bool has_explicit_loras = false;
	bool chat = true;
	bool stream = true;
	std::chrono::steady_clock::time_point t_start;
	int64_t load_ns = 0;
};

void CinderServer::list_ollama_models(std::vector<OllamaModelEntry> &out, bool resident_only)
{
	if (!model_listed())
		return;
	EngineLease lease;
	const bool resident = acquire_engine_lease(lease, /*wake=*/false);
	if (resident_only && !resident)
		return;
	OllamaModelEntry m;
	m.name = model_alias_;
	m.size = model_disk_bytes(opts_.engine.model_path);
	struct stat st = {};
	int64_t mtime_s = static_cast<int64_t>(std::time(nullptr));
	if (::stat(opts_.engine.model_path.c_str(), &st) == 0)
		mtime_s = static_cast<int64_t>(st.st_mtime);
	m.modified_at = format_ollama_timestamp(mtime_s * 1000000000);
	const bool is_audio = audio_capable_.load(std::memory_order_acquire);
	const bool is_tts = tts_capable_.load(std::memory_order_acquire);
	const bool is_dedicated = is_audio || is_tts;
	std::string family;
	int64_t audio_ctx_len = 0;
	if (is_dedicated) {
		std::lock_guard<std::mutex> mlk(meta_mu_);
		if (model_meta_.valid) {
			family = model_meta_.architecture;
			audio_ctx_len = static_cast<int64_t>(model_meta_.context_length);
		}
	} else if (resident) {
		family = engine_.config().arch_name;
	} else {
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (cached_ollama_show_)
			family = cached_ollama_show_->details.family;
	}
	m.details = ollama_details(opts_.engine.model_path, family);
	if (resident) {
		IdleOverrideMode omode;
		uint32_t         osec;
		{
			std::lock_guard<std::mutex> qlk(queue_mu_);
			omode = idle_override_mode_;
			osec  = idle_override_sec_;
		}
		const uint32_t eff_sec = omode == IdleOverrideMode::DurationSec ? osec
		                         : omode == IdleOverrideMode::Default   ? opts_.idle_release_sec
		                                                                : 0u;
		if (eff_sec > 0u) {
			const int64_t rem_ns = std::max<int64_t>(
				0, last_activity_ns_.load(std::memory_order_relaxed) +
				           static_cast<int64_t>(eff_sec) * 1000000000ll - steady_now_ns());
			m.expires_at = format_ollama_timestamp(wall_clock_ns() + rem_ns);
		}
		if (resolved_mode_.load(std::memory_order_acquire) == ExecMode::SingleCpu)
			m.size_vram = 0;
		else
			m.size_vram = m.size;
		m.context_length = is_dedicated
		                           ? audio_ctx_len
		                           : static_cast<int64_t>(engine_.options().context_len);
	}
	std::vector<LoadedLoraInfo> loras;
	if (!is_dedicated && !resident_only) {
		if (resident) {
			loras = engine_.list_loras();
		} else {
			std::lock_guard<std::mutex> mlk(meta_mu_);
			loras = cached_loras_;
		}
	}
	out.push_back(m);
	if (!resident_only) {
		for (const LoadedLoraInfo &li : loras) {
			if (li.draining || li.name.rfind("__default_", 0u) == 0u)
				continue;
			OllamaModelEntry lm = m;
			lm.name = model_alias_ + ":" + li.name;
			out.push_back(std::move(lm));
		}
	}
}

void CinderServer::handle_ollama_tags(int fd)
{
	std::vector<OllamaModelEntry> models;
	list_ollama_models(models, /*resident_only=*/false);
	send_http_response(fd, 200, "application/json", format_ollama_tags(models));
}

void CinderServer::handle_ollama_ps(int fd)
{
	std::vector<OllamaModelEntry> models;
	list_ollama_models(models, /*resident_only=*/true);
	send_http_response(fd, 200, "application/json", format_ollama_ps(models));
}

std::shared_ptr<const OllamaShowInfo> CinderServer::build_ollama_show_info(bool has_tools) const
{
	const ModelConfig &cfg = engine_.config();
	auto info = std::make_shared<OllamaShowInfo>();
	info->modelfile = "# Modelfile served by cinder\nFROM " + model_alias_ + "\n";
	info->template_text = engine_.tokenizer().chat_template();
	info->details = ollama_details(opts_.engine.model_path, cfg.arch_name);
	info->model_info["general.architecture"] = cfg.arch_name;
	info->model_info[cfg.arch_name + ".context_length"] = static_cast<int64_t>(cfg.max_seq_len);
	info->model_info[cfg.arch_name + ".embedding_length"] = static_cast<int64_t>(cfg.d_model);
	info->model_info[cfg.arch_name + ".block_count"] = static_cast<int64_t>(cfg.n_layers);
	info->model_info[cfg.arch_name + ".attention.head_count"] =
		static_cast<int64_t>(cfg.n_heads);
	info->model_info[cfg.arch_name + ".attention.head_count_kv"] =
		static_cast<int64_t>(cfg.n_kv_heads);
	info->capabilities.push_back("completion");
	if (has_tools)
		info->capabilities.push_back("tools");
	if (reasoning_enabled_for_model())
		info->capabilities.push_back("thinking");
	if (engine_.has_vision())
		info->capabilities.push_back("vision");
	if (engine_.has_audio_vlm())
		info->capabilities.push_back("audio");
	return info;
}

void CinderServer::handle_ollama_show(int fd, const std::string &body)
{
	JsonValue j;
	std::string perr;
	if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
		send_ollama_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
		return;
	}
	std::string model, err;
	if (!parse_ollama_show_request(j, model, err)) {
		send_ollama_error(fd, 400, err);
		return;
	}
	std::shared_ptr<const OllamaShowInfo> info;
	if (model_listed()) {
		std::lock_guard<std::mutex> lk(phase_mu_);
		info = cached_ollama_show_;
	}
	if (!info) {
		std::string why = "server not ready";
		if (phase_.load(std::memory_order_acquire) == Phase::Failed) {
			std::lock_guard<std::mutex> lk(phase_mu_);
			if (!init_error_.empty())
				why += ": " + init_error_;
		}
		send_ollama_error(fd, 503, why);
		return;
	}
	send_http_response(fd, 200, "application/json", format_ollama_show(*info));
}

void CinderServer::handle_ollama_embed(int fd, const std::string &body, bool legacy)
{
	const auto t0 = std::chrono::steady_clock::now();
	JsonValue j;
	std::string perr;
	{
		JsonParseOptions po;
		po.preserve_key_order = true;
		if (json_parse(body, j, &perr, po) != 0 || !j.is_object()) {
			send_ollama_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
			return;
		}
	}
	OllamaEmbedRequest p;
	if (parse_ollama_embed_request(j, legacy, p, perr) != 0) {
		send_ollama_error(fd, 400, perr);
		return;
	}
	const std::string model = p.model.empty() ? model_alias_ : p.model;
	if (p.inputs.empty() && p.keep_alive.present && p.keep_alive.unload_now) {
		const Phase ph = phase_.load(std::memory_order_acquire);
		if (ph == Phase::Failed) {
			std::string why = "server not ready";
			{
				std::lock_guard<std::mutex> lk(phase_mu_);
				if (!init_error_.empty())
					why += ": " + init_error_;
			}
			send_ollama_error(fd, 503, why);
			return;
		}
		if (ph == Phase::Ready || ph == Phase::Loading)
			apply_keep_alive(p.keep_alive);
		send_http_response(
			fd, 200, "application/json",
			format_ollama_embed_response(model, {}, ns_since(t0), 0, 0, legacy));
		return;
	}
	EngineLease lease;
	if (!acquire_ready_inference_lease(fd, lease, ApiErrorStyle::Ollama))
		return;
	if (reject_explicit_lora_selection(fd, j, ApiErrorStyle::Ollama,
	                                   legacy ? "/api/embeddings" : "/api/embed"))
		return;
	const int64_t load_ns = ns_since(t0);
	if (p.inputs.empty()) {
		apply_keep_alive(p.keep_alive);
		send_http_response(
			fd, 200, "application/json",
			format_ollama_embed_response(model, {}, ns_since(t0), load_ns, 0, legacy));
		return;
	}

	const uint32_t embed_dim = engine_.embedding_dim();
	const size_t max_len =
		std::min<size_t>(engine_.options().context_len, engine_.effective_kv_seq_limit());
	if (p.dimensions > static_cast<int64_t>(embed_dim)) {
		send_ollama_error(
			fd, 400, "'dimensions' must be between 1 and " + std::to_string(embed_dim));
		return;
	}
	const uint32_t dims = p.dimensions > 0 ? static_cast<uint32_t>(p.dimensions) : embed_dim;

	auto job = std::make_shared<EmbedJob>();
	job->pool = EmbedPoolMode::Auto;
	job->l2_normalize = engine_.config().encoder.normalize_embeddings;
	uint64_t prompt_tokens = 0u;
	for (const std::string &text : p.inputs) {
		std::vector<int32_t> ids;
		std::vector<int32_t> tids;
		if (encode_embedding_sequence(engine_.tokenizer(), engine_.config(), text,
		                              static_cast<uint32_t>(max_len), ids, tids,
		                              /*truncate=*/p.truncate) != 0 ||
		    ids.empty()) {
			send_ollama_error(fd, 400, "an input produced no tokens");
			return;
		}
		if (ids.size() > max_len) {
			send_ollama_error(fd, 400,
			                  "an input exceeds the model context (" +
			                          std::to_string(max_len) +
			                          " tokens); set truncate to true to cut it");
			return;
		}
		prompt_tokens += ids.size();
		job->inputs.push_back(std::move(ids));
		job->token_type_ids.push_back(std::move(tids));
	}
	std::string reject_msg;
	if (int rej = enqueue_embed_and_wait(fd, job, reject_msg); rej != 0) {
		send_ollama_error(fd, rej,
		                  !reject_msg.empty() ? reject_msg : "service unavailable");
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ECANCELED) {
			if (!job->cancel_flag.load(std::memory_order_relaxed))
				send_ollama_error(
					fd, 503, job->err.empty() ? "request cancelled" : job->err);
		} else if (job->rc == -ENOTSUP) {
			send_ollama_error(fd, 501,
			                  "embeddings are not supported by this model or backend");
		} else if (job->rc == -EINVAL || job->rc == -ENOSPC) {
			send_ollama_error(fd, 400,
			                  job->err.empty() ? "invalid embedding input" : job->err);
		} else {
			send_ollama_error(fd, 500,
			                  job->err.empty() ? "embedding failed" : job->err);
		}
		return;
	}
	for (std::vector<float> &v : job->out) {
		if (v.size() != embed_dim) {
			send_ollama_error(fd, 500, "embedding has an unexpected size");
			return;
		}
		if (dims < embed_dim) {
			/* Matryoshka: keep the leading `dims` values and re-normalize when normalization is enabled. */
			v.resize(dims);
			if (job->l2_normalize)
				encoder_l2_normalize(v);
		}
		for (float x : v) {
			if (!std::isfinite(x)) {
				send_ollama_error(fd, 500,
				                  "the model produced a non-finite embedding");
				return;
			}
		}
	}
	apply_keep_alive(p.keep_alive);
	send_http_response(fd, 200, "application/json",
	                   format_ollama_embed_response(model, job->out, ns_since(t0), load_ns,
	                                                static_cast<int64_t>(prompt_tokens),
	                                                legacy));
}

void CinderServer::run_ollama_generation(int fd, OllamaGeneration &g)
{
	/* think: true / false / an effort tier over the server's own --thinking-token-budget / --strict-thinking. */
	bool enable = opts_.default_enable_thinking;
	int32_t budget = opts_.thinking_token_budget;
	bool strict = opts_.strict_thinking;
	if (g.think.present) {
		if (!g.think.enabled || !g.think.effort.empty()) {
			const std::string_view effort = g.think.enabled
			                                        ? std::string_view(g.think.effort)
			                                        : std::string_view("none");
			const ReasoningEffortResolution r = resolve_reasoning_effort(effort);
			enable = r.enable_thinking;
			budget = r.budget_tokens;
			strict = r.strict_thinking;
		} else {
			enable = true; /* think: true keeps the server's own budget */
		}
	}
	const OllamaOptions &o = *g.options;
	g.spec.enable_thinking = enable;
	g.spec.max_tokens = o.num_predict > 0 ? static_cast<uint32_t>(o.num_predict) : 0u;
	g.spec.temperature = o.temperature;
	g.spec.top_p = o.top_p;
	g.spec.top_k = o.top_k;
	g.spec.stop_sequences = &o.stop;

	PreparedAdapterJob prep;
	std::string perr;
	if (const int code = prepare_adapter_job(g.spec, prep, perr); code != 0) {
		send_ollama_error(fd, code, perr);
		return;
	}
	const std::shared_ptr<PendingJob> job = prep.job;
	job->req.loras = std::move(g.loras);
	job->req.has_explicit_loras = g.has_explicit_loras;
	apply_ollama_options(o, job->req);
	if (reasoning_enabled_for_model() && (budget >= 0 || (strict && !enable))) {
		const std::shared_ptr<const ThinkingTokenIds> ids = thinking_ids();
		ThinkingBudgetConfig cfg;
		if (strict && !enable)
			cfg.max_thinking_tokens = 0;
		else
			cfg.max_thinking_tokens = budget;
		cfg.strict_thinking = strict && !enable;
		cfg.prompt_prefilled_think =
			prompt_ends_in_open_think(engine_.tokenizer(), job->req.prompt_ids);
		cfg.open_think_ids = ids->open_ids;
		cfg.close_think_ids = ids->close_ids;
		cfg.leading_whitespace = ids->leading_whitespace;
		auto wrapped =
			std::make_shared<ThinkingBudgetConstraint>(std::move(cfg), prep.constraint);
		if (wrapped->active())
			job->req.constraint = std::move(wrapped);
	}

	scope::ScopeHookError scope_err;
	auto scope_guard = scope_server_
	                           ? scope_server_->attach_request_hooks(
					     *g.headers, model_alias_, engine_.tokenizer(),
					     job->req, job->on_scope_prefill, job->on_scope_token,
					     scope::is_loopback_peer(fd), &scope_err)
	                           : scope::ScopeServer::RequestHookGuard{};
	if (scope_err.http_status != 0) {
		send_ollama_error(fd, scope_err.http_status, scope_err.detail);
		return;
	}

	SseStream nd{fd, job->cancel_flag};
	nd.content_type = "application/x-ndjson";
	OllamaChunk whole; /* what a non-streamed reply carries */
	auto emit = [&](OllamaChunk c) {
		c.model = g.model;
		c.created_at = format_ollama_timestamp(wall_clock_ns());
		(void)nd.send_raw(
			(g.chat ? format_ollama_chat_chunk(c) : format_ollama_generate_chunk(c)) +
			"\n");
	};
	/* A failure is an HTTP error until the first line has gone out, an in-band {"error"} line after. */
	auto fail = [&](int code, const std::string &msg) {
		if (!nd.started) {
			send_ollama_error(fd, code, msg);
		} else {
			(void)nd.send_raw(format_ollama_error(msg) + "\n");
			nd.finish_eof();
		}
	};
	OutputRouter router(prep.split_reasoning, prep.tools_active, prep.tool_format, g.spec.tools,
	                    prep.constraint != nullptr,
	                    /*parallel_calls=*/true,
	                    {[&](const std::string &t) {
				     if (g.stream) {
					     OllamaChunk c;
					     c.thinking = t;
					     emit(std::move(c));
				     } else {
					     whole.thinking += t;
				     }
			     },
	                     [&](const std::string &t) {
				     if (g.stream) {
					     OllamaChunk c;
					     c.content = t;
					     emit(std::move(c));
				     } else {
					     whole.content += t;
				     }
			     },
	                     [&](const ParsedToolCall &tc) {
				     if (g.stream) {
					     OllamaChunk c;
					     c.tool_calls.push_back(tc);
					     emit(std::move(c));
				     } else {
					     whole.tool_calls.push_back(tc);
				     }
			     }});
	if (!scope_err.edit_reply_prefix.empty())
		router.prime(engine_.tokenizer(), scope_err.edit_reply_prefix);

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			nd.ok = false;
			return;
		}
		router.feed(piece);
	};

	/* enqueue_and_wait polls the peer every 25 ms while the job is queued or prefilling, writing nothing, and
	 * cancels the job on hang-up. */
	std::string reject_msg;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_ollama_error(fd, rej,
		                  !reject_msg.empty() ? reject_msg : "service unavailable");
		return;
	}
	if (job->cancel_flag.load(std::memory_order_relaxed) || !nd.ok) {
		nd.finish_eof(); /* the client went away (or stopped reading) */
		return;
	}
	if (job->stats.cancelled || job->rc == -ECANCELED) {
		fail(503, job->err.empty() ? "request cancelled" : job->err);
		return;
	}
	if (job->rc != 0) {
		if (job->rc == -ENOENT)
			fail(404, job->err.empty() ? "LoRA adapter not found" : job->err);
		else if (job->rc == -ENOSPC)
			fail(400, job->err.empty() ? "prompt exceeds KV pool capacity" : job->err);
		else if (job->rc == -EINVAL)
			fail(400, job->err.empty() ? "invalid generation options" : job->err);
		else
			fail(500, job->err.empty() ? "generation failed" : job->err);
		return;
	}
	if (prep.constraint && prep.constraint->overflowed()) {
		fail(500, "the format / tool grammar exceeded the decoder's parse-state limit; "
		          "simplify the schema "
		          "(fewer anyOf branches or optional properties)");
		return;
	}

	router.finish();
	const RunStats &st = job->stats;
	if (const size_t n_calls = router.tool_calls(); n_calls > 0u)
		tool_calls_total_.fetch_add(n_calls, std::memory_order_relaxed);
	OllamaChunk &done =
		whole; /* streamed: nothing was collected, so this is just the closing line */
	done.done = true;
	const char *fin = compute_finish_reason(job->req, st, engine_.tokenizer());
	done.done_reason = (std::strcmp(fin, "length") == 0) ? "length" : "stop";
	done.timings.total_duration = ns_since(g.t_start);
	done.timings.load_duration = g.load_ns;
	done.timings.prompt_eval_count = st.prompt_tokens;
	done.timings.prompt_eval_duration = static_cast<int64_t>(st.prefill_ms * 1.0e6);
	done.timings.eval_count = st.generated_tokens;
	done.timings.eval_duration = static_cast<int64_t>(st.decode_ms * 1.0e6);
	if (g.stream) {
		emit(done);
		nd.finish_eof();
		return;
	}
	done.model = g.model;
	done.created_at = format_ollama_timestamp(wall_clock_ns());
	send_http_response(fd, 200, "application/json",
	                   g.chat ? format_ollama_chat_chunk(done)
	                          : format_ollama_generate_chunk(done));
}

/*
 * Ollama's empty "unload" request ({"model": ..., "keep_alive": 0} with no messages / prompt). Answers it without
 * waking a dormant engine. Returns true when the request was fully handled (reply sent), false when it is an ordinary
 * request the caller must continue serving.
 */
bool CinderServer::handle_ollama_lifecycle_unload(int fd, const JsonValue &j, bool chat)
{
	const JsonValue *kav = j.find("keep_alive");
	if (!kav)
		return false;
	OllamaKeepAlive ka;
	std::string     kerr;
	if (parse_ollama_keep_alive(*kav, ka, kerr) != 0) {
		send_ollama_error(fd, 400, kerr);
		return true;
	}
	bool empty;
	if (chat) {
		const JsonValue *m = j.find("messages");
		empty = !m || m->is_null() || (m->is_array() && m->as_array().empty());
	} else {
		const JsonValue *pr = j.find("prompt");
		const JsonValue *im = j.find("images");
		empty = (!pr || pr->is_null() || (pr->is_string() && pr->as_string().empty())) &&
		        (!im || im->is_null() || (im->is_array() && im->as_array().empty()));
	}
	if (!empty || !ka.unload_now)
		return false;
	const Phase ph = phase_.load(std::memory_order_acquire);
	if (ph == Phase::Failed) {
		std::string why = "server not ready";
		{
			std::lock_guard<std::mutex> lk(phase_mu_);
			if (!init_error_.empty())
				why += ": " + init_error_;
		}
		send_ollama_error(fd, 503, why);
		return true;
	}
	if (ph == Phase::Ready || ph == Phase::Loading)
		apply_keep_alive(ka);
	const JsonValue *mv = j.find("model");
	const bool       stream = [&]() {
		const JsonValue *s = j.find("stream");
		return !(s && s->is_bool() && !s->as_bool());
	}();
	OllamaChunk c;
	c.model       = (mv && mv->is_string() && !mv->as_string().empty()) ? mv->as_string() : model_alias_;
	c.created_at  = format_ollama_timestamp(wall_clock_ns());
	c.done        = true;
	c.done_reason = "unload";
	send_http_response(fd, 200, stream ? "application/x-ndjson" : "application/json",
	                   (chat ? format_ollama_chat_chunk(c) : format_ollama_generate_chunk(c)) +
	                           (stream ? "\n" : ""));
	return true;
}

static bool parse_ollama_probe_body(int fd, const std::string &body, JsonValue &j)
{
	std::string      perr;
	JsonParseOptions po;
	po.preserve_key_order = true;
	if (json_parse(body, j, &perr, po) != 0 || !j.is_object()) {
		send_ollama_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
		return false;
	}
	return true;
}

void CinderServer::handle_ollama_chat(int fd, const std::string &body,
                                      const std::unordered_map<std::string, std::string> &headers)
{
	OllamaGeneration g;
	g.t_start = std::chrono::steady_clock::now();
	JsonValue j;
	if (!parse_ollama_probe_body(fd, body, j))
		return;
	if (handle_ollama_lifecycle_unload(fd, j, /*chat=*/true))
		return;
	EngineLease lease;
	if (!acquire_ready_inference_lease(fd, lease, ApiErrorStyle::Ollama))
		return;
	if (engine_.config().is_encoder_only()) {
		send_ollama_error(fd, 400, "model does not support text generation");
		return;
	}
	g.load_ns = ns_since(g.t_start);
	OllamaChatRequest p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_ollama_chat_request(j, p, perr, engine_.has_vision() ? &media_opts : nullptr,
				      kMaxRequestImages) != 0) {
		send_ollama_error(fd, 400, perr);
		return;
	}
	{
		GenerateRequest lora_req;
		if (const int lcode = parse_request_lora_selection(j, lora_req, perr); lcode != 0) {
			send_ollama_error(fd, lcode, perr);
			return;
		}
		g.loras = std::move(lora_req.loras);
		g.has_explicit_loras = lora_req.has_explicit_loras;
	}
	g.model = p.model.empty() ? model_alias_ : p.model;
	if (p.messages.empty()) {
		/* Ollama's "load the model" request: answer without generating. */
		OllamaChunk c;
		c.model = g.model;
		c.created_at = format_ollama_timestamp(wall_clock_ns());
		c.done = true;
		c.done_reason = "load";
		c.timings.load_duration = g.load_ns;
		c.timings.total_duration = ns_since(g.t_start);
		apply_keep_alive(p.keep_alive);
		send_http_response(fd, 200, p.stream ? "application/x-ndjson" : "application/json",
		                   format_ollama_chat_chunk(c) + (p.stream ? "\n" : ""));
		return;
	}
	g.chat = true;
	g.stream = p.stream;
	g.options = &p.options;
	g.think = p.think;
	g.headers = &headers;
	g.spec.messages = &p.messages;
	g.spec.tools = &p.tools;
	g.spec.chat_tools = &p.chat_tools;
	g.spec.images = &p.images;
	g.spec.image_details = &p.image_details;
	if (p.format.kind == OllamaFormat::Kind::JsonObject) {
		g.spec.format.kind = ResponseFormat::Kind::JsonObject;
	} else if (p.format.kind == OllamaFormat::Kind::JsonSchema) {
		g.spec.format.kind = ResponseFormat::Kind::JsonSchema;
		g.spec.format.schema = &p.format.schema;
	}
	run_ollama_generation(fd, g);
	apply_keep_alive(p.keep_alive); /* the lease is still held: a keep_alive of 0 unloads once it drops */
}

void CinderServer::handle_ollama_generate(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers)
{
	OllamaGeneration g;
	g.t_start = std::chrono::steady_clock::now();
	JsonValue j;
	if (!parse_ollama_probe_body(fd, body, j))
		return;
	if (handle_ollama_lifecycle_unload(fd, j, /*chat=*/false))
		return;
	EngineLease lease;
	if (!acquire_ready_inference_lease(fd, lease, ApiErrorStyle::Ollama))
		return;
	if (engine_.config().is_encoder_only()) {
		send_ollama_error(fd, 400, "model does not support text generation");
		return;
	}
	g.load_ns = ns_since(g.t_start);
	OllamaGenerateRequest p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_ollama_generate_request(j, p, perr, engine_.has_vision() ? &media_opts : nullptr,
					  kMaxRequestImages) != 0) {
		send_ollama_error(fd, 400, perr);
		return;
	}
	{
		GenerateRequest lora_req;
		if (const int lcode = parse_request_lora_selection(j, lora_req, perr); lcode != 0) {
			send_ollama_error(fd, lcode, perr);
			return;
		}
		g.loras = std::move(lora_req.loras);
		g.has_explicit_loras = lora_req.has_explicit_loras;
	}
	g.model = p.model.empty() ? model_alias_ : p.model;
	if (p.prompt.empty()) {
		OllamaChunk c;
		c.model = g.model;
		c.created_at = format_ollama_timestamp(wall_clock_ns());
		c.done = true;
		c.done_reason = "load";
		c.timings.load_duration = g.load_ns;
		c.timings.total_duration = ns_since(g.t_start);
		apply_keep_alive(p.keep_alive);
		send_http_response(fd, 200, p.stream ? "application/x-ndjson" : "application/json",
		                   format_ollama_generate_chunk(c) + (p.stream ? "\n" : ""));
		return;
	}
	std::vector<ChatMessage> messages;
	const std::vector<ToolFunction> no_tools;
	if (!p.raw) {
		if (!p.system.empty())
			messages.push_back(ChatMessage{"system", p.system});
		ChatMessage um{"user", p.prompt};
		if (!p.images.empty()) {
			for (size_t k = 0u; k < p.images.size(); k++) {
				ChatContentPart part;
				part.kind        = ChatContentPart::Kind::Image;
				part.image_index = k;
				um.parts.push_back(std::move(part));
			}
			ChatContentPart text;
			text.text = p.prompt;
			um.parts.push_back(std::move(text));
		}
		messages.push_back(std::move(um));
	}
	g.chat = false;
	g.stream = p.stream;
	g.options = &p.options;
	g.think = p.think;
	g.headers = &headers;
	g.spec.messages = &messages;
	g.spec.tools = &no_tools;
	g.spec.raw_prompt = p.raw ? &p.prompt : nullptr;
	g.spec.images = &p.images;
	g.spec.image_details = &p.image_details;
	if (p.format.kind == OllamaFormat::Kind::JsonObject) {
		g.spec.format.kind = ResponseFormat::Kind::JsonObject;
	} else if (p.format.kind == OllamaFormat::Kind::JsonSchema) {
		g.spec.format.kind = ResponseFormat::Kind::JsonSchema;
		g.spec.format.schema = &p.format.schema;
	}
	run_ollama_generation(fd, g);
	apply_keep_alive(p.keep_alive);
}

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
                                                  const char *route_label) const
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
		send_ollama_error(fd, 400, msg);
	else if (style == ApiErrorStyle::Anthropic)
		send_anthropic_error(fd, 400, msg);
	else
		send_json_error(fd, 400, msg, "invalid_request_error");
	return true;
}

void CinderServer::handle_loras_list(int fd)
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
	send_http_response(fd, 200, "application/json", json_stringify(root));
}

void CinderServer::handle_loras_load(int fd, const std::string &body,
                                     const std::unordered_map<std::string, std::string> &headers)
{
	if (opts_.api_key.empty()) {
		if (!scope::is_loopback_peer(fd)) {
			g_cors_reply_policy = CorsReplyPolicy{};
			send_json_error(fd, 403,
			                "POST /v1/loras requires loopback access or --api-key "
			                "authentication",
			                "permission_error");
			return;
		}
		std::string hdr_err;
		if (!scope::validate_scope_request_headers(headers, &hdr_err)) {
			g_cors_reply_policy = CorsReplyPolicy{};
			send_json_error(fd, 403,
			                hdr_err.empty() ? "cross-origin LoRA mutation rejected"
			                                : hdr_err,
			                "permission_error");
			return;
		}
	}
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease))
		return;

	const JsonValue *nv = j.find("name");
	const JsonValue *pv = j.find("path");
	if (!nv || !nv->is_string() || nv->as_string().empty()) {
		send_json_error(fd, 400, "missing or invalid string field 'name'");
		return;
	}
	if (!pv || !pv->is_string() || pv->as_string().empty()) {
		send_json_error(fd, 400, "missing or invalid string field 'path'");
		return;
	}
	const std::string name = nv->as_string();
	const std::string path = pv->as_string();
	if (name == "." || name == ".." || name.find('/') != std::string::npos ||
	    name.find('%') != std::string::npos) {
		send_json_error(fd, 400, "invalid LoRA adapter name");
		return;
	}
	if (name.rfind("__default_", 0u) == 0u) {
		send_json_error(fd, 400, "adapter name prefix '__default_' is reserved");
		return;
	}

	float scale = 1.0f;
	if (const JsonValue *sv = j.find("scale"); sv && !sv->is_null()) {
		if (!sv->is_number()) {
			send_json_error(fd, 400, "'scale' must be a finite number");
			return;
		}
		const double d = sv->as_double();
		if (!std::isfinite(d) ||
		    std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max())) {
			send_json_error(fd, 400, "'scale' must be a finite float");
			return;
		}
		scale = static_cast<float>(d);
	}
	bool default_active = false;
	if (const JsonValue *dv = j.find("default_active"); dv && !dv->is_null()) {
		if (!dv->is_bool()) {
			send_json_error(fd, 400, "'default_active' must be a boolean");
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
		                etype);
		return;
	}
	send_http_response(fd, 200, "application/json",
	                   json_stringify(lora_info_to_json(loaded_info)));
}

void CinderServer::handle_loras_delete(int fd, const std::string &name,
                                       const std::unordered_map<std::string, std::string> &headers)
{
	if (opts_.api_key.empty()) {
		if (!scope::is_loopback_peer(fd)) {
			g_cors_reply_policy = CorsReplyPolicy{};
			send_json_error(fd, 403,
			                "DELETE /v1/loras requires loopback access or --api-key "
			                "authentication",
			                "permission_error");
			return;
		}
		std::string hdr_err;
		if (!scope::validate_scope_request_headers(headers, &hdr_err)) {
			g_cors_reply_policy = CorsReplyPolicy{};
			send_json_error(fd, 403,
			                hdr_err.empty() ? "cross-origin LoRA mutation rejected"
			                                : hdr_err,
			                "permission_error");
			return;
		}
	}
	if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos ||
	    name.find('%') != std::string::npos) {
		send_json_error(fd, 400, "invalid LoRA adapter name");
		return;
	}
	EngineLease lease;
	if (!acquire_engine_lease(lease, /*wake=*/true)) {
		send_json_error(fd, 503, lease_failure_reason(), "service_unavailable");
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
		                lerr.empty() ? "failed to unload LoRA adapter" : lerr, etype);
		return;
	}
	JsonValue resp = JsonValue::make_object();
	resp["deleted"] = true;
	resp["name"] = name;
	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

} /* namespace cinder */
