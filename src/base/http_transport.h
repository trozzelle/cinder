/*
 * Cinder: engine/http_transport.h
 *
 * Pure zero-GPU HTTP/1.1 transport, strict RFC 9112 request/response parsing,
 * incremental chunked transfer decoding, SSE framing, response writing, and
 * security helpers (constant-time bearer auth, explicit value-passed CORS,
 * loopback / DNS-rebinding guards, and media body-limit calculation).
 */
#ifndef CINDER_ENGINE_HTTP_TRANSPORT_H
#define CINDER_ENGINE_HTTP_TRANSPORT_H

#include "base/net_socket.h"

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unordered_map>
#include <vector>

namespace cinder::http
{

inline constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
inline constexpr size_t kMaxChunkLineBytes = 128u;
inline constexpr size_t kMinHttpBodyBytes = 64u * 1024u * 1024u;

struct HttpRequest {
	std::string method;
	std::string target; /* raw request-target */
	std::string path;
	std::string query;
	std::string version;
	std::unordered_map<std::string, std::string> headers; /* lowercased header names */
	std::string body;
};

struct HttpResponseHead {
	int status_code = 0;
	std::string status_text;
	std::unordered_map<std::string, std::string> headers; /* lowercased header names */
	bool chunked = false;
	bool has_content_length = false;
	size_t content_length = 0u;
	bool connection_close = false;
};

/* Explicit value-passed CORS/reply context — replaces thread_local globals */
struct CorsOriginConfig {
	bool wildcard = false;
	std::vector<std::string> allowed;
};

struct HttpReplyContext {
	std::string allow_origin;
	bool vary = false;
	bool allow_scope_hdr = false;
	bool is_preflight = false;
	std::string request_id;
};

/* RFC 9112 strict validators & parsers */
bool has_bare_cr_or_lf(std::string_view s);
bool is_valid_http_header_name(std::string_view name);
bool is_valid_http_origin_literal(std::string_view origin);

/* Returns 0 on success, or HTTP status code (400 / 411 / 413 / 414 / 431 / 501 / 505), or -1 on EOF/IO error */
int parse_http_request_head(std::string_view raw_head, HttpRequest &out, bool &out_chunked,
                            bool &out_has_cl, size_t &out_cl, std::string *err = nullptr);
int read_http_request(int fd, HttpRequest &out, size_t max_body_bytes, int idle_timeout_ms = 30000,
                      std::string *err = nullptr);

int parse_http_response_head(std::string_view raw_head, HttpResponseHead &out,
                             std::string *err = nullptr);
int read_http_response_head(int fd, std::string &io_buf, HttpResponseHead &out, int timeout_ms,
                            const volatile sig_atomic_t *cancel_flag, std::string *err = nullptr);

/* Single strict RFC 9112 incremental chunked transfer decoder (verifies CRLF & consumes trailers) */
class IncrementalChunkDecoder
{
public:
	enum class Status : uint8_t { NeedMore, Done, Error };

	Status feed(std::string_view data, std::string &out_decoded,
	            size_t max_decoded_bytes = SIZE_MAX, std::string *err = nullptr);
	bool finished() const;
	size_t decoded_bytes() const;
	bool overflowed() const;

private:
	enum class State : uint8_t { SizeLine, Data, DataCrlf, Trailers, Done, Error };

	State state_ = State::SizeLine;
	std::string buf_;
	size_t remaining_ = 0u;
	size_t decoded_bytes_ = 0u;
	size_t trailer_bytes_ = 0u;
	bool overflowed_ = false;
};

int read_chunked_body(int fd, std::string &io_buf, size_t &cursor, std::string &out_body,
                      size_t max_body_bytes, int timeout_ms = 30000);

/* True iff the normalized media type (parameters stripped, trimmed, ASCII-lowercased) is text/event-stream. */
bool is_sse_content_type(std::string_view content_type);

/* Single SSE parser & response writer */
struct SseEvent {
	std::string event;
	std::string data;
	std::string id;
	bool has_id = false;
	bool has_retry = false;
	uint64_t retry_ms = 0u;
	bool has_data = false;
};

class SseFrameParser
{
public:
	using EventCallback = std::function<bool(const SseEvent &)>;
	using CommentCallback = std::function<bool(std::string_view)>;
	using ControlCallback = std::function<bool(const SseEvent &)>;

	void feed(std::string_view chunk, const EventCallback &on_event,
	          const CommentCallback &on_comment = {}, const ControlCallback &on_control = {});
	void flush(const EventCallback &on_event, const CommentCallback &on_comment = {},
	           const ControlCallback &on_control = {});
	size_t pending_bytes() const;

private:
	void process_line(std::string_view line, const EventCallback &on_event,
	                  const CommentCallback &on_comment, const ControlCallback &on_control);
	void dispatch_event(const EventCallback &on_event);
	void dispatch_control(const ControlCallback &on_control);

	std::string line_buf_;
	SseEvent cur_;
	bool has_data_ = false;
	bool pending_cr_ = false;
	bool stopped_ = false;
};

std::string format_sse_event(const SseEvent &ev);
std::string format_sse_comment(std::string_view comment);

class NdjsonFrameParser
{
public:
	using LineCallback = std::function<bool(std::string_view)>;

	void feed(std::string_view chunk, const LineCallback &on_line);
	void flush(const LineCallback &on_line);
	size_t pending_bytes() const
	{
		return pending_.size();
	}

private:
	std::string pending_;
	bool stopped_ = false;
};

bool send_all_fd(int fd, const void *data, size_t len, int timeout_ms = -1,
                 const volatile sig_atomic_t *cancel_flag = nullptr);
bool peer_disconnected(int fd);
const char *http_status_text(int code);
bool send_http_response(int fd, int status, std::string_view content_type, std::string_view body,
                        const HttpReplyContext &reply_ctx = {},
                        std::string_view extra_headers = {});
bool send_sse_headers(int fd, const HttpReplyContext &reply_ctx = {},
                      std::string_view content_type = "text/event-stream; charset=utf-8");
bool send_chunked_frame(int fd, std::string_view payload);
bool send_chunked_eof(int fd);

/* Security: constant-time bearer auth, CORS, loopback & DNS-rebinding */
bool is_valid_api_key(std::string_view key);
bool constant_time_equals(std::string_view input, std::string_view expected);
bool verify_request_api_key(const std::unordered_map<std::string, std::string> &headers,
                            std::string_view expected_key);

int parse_cors_origin_config(std::string_view raw, CorsOriginConfig &out,
                             std::string *err = nullptr);
void evaluate_cors_policy(const std::unordered_map<std::string, std::string> &headers,
                          const CorsOriginConfig &cfg, bool allow_scope_hdr, bool is_preflight,
                          HttpReplyContext &policy_out, bool &origin_rejected_out);

bool is_loopback_peer_addr(const struct sockaddr *sa, socklen_t len);
bool is_loopback_peer(int fd);
bool is_loopback_host_header(std::string_view host);
bool is_loopback_origin(std::string_view origin);
bool is_cross_site_fetch(const std::unordered_map<std::string, std::string> &headers);
bool validate_loopback_request_headers(const std::unordered_map<std::string, std::string> &headers,
                                       std::string *err_out = nullptr,
                                       std::string *allowed_origin_out = nullptr);

/* Unified media body-limit calculator */
size_t compute_max_media_http_body_bytes(size_t floor_bytes, size_t max_video_bytes,
                                         size_t max_audio_bytes, bool has_vision, bool has_audio);

} /* namespace cinder::http */

#endif /* CINDER_ENGINE_HTTP_TRANSPORT_H */
