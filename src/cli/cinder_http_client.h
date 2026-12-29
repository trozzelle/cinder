/*
 * Cinder CLI: src/cli/cinder_http_client.h
 *
 * Shared zero-dependency POSIX HTTP/1.1 client (GET, POST JSON, POST SSE with
 * optional Bearer auth, timeouts, and cancellation) plus RAII ManagedServeProcess
 * for spawning ephemeral loopback `cinder-serve` instances.
 */
#ifndef CINDER_CLI_HTTP_CLIENT_H
#define CINDER_CLI_HTTP_CLIENT_H

#include "cli/cinder_paths.h"
#include "base/http_transport.h"

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <vector>

namespace cinder::cli {

struct HttpRequestOptions {
	int timeout_ms = 30000;
	std::string                  bearer_token;
	const volatile sig_atomic_t *cancel_flag = nullptr;
	size_t max_response_bytes = 0u; /* 0 = unlimited for streaming */
	bool require_sse_done = true;
	bool sse_unbounded =
		false; /* when true, lift max_response_bytes only for text/event-stream */
	/* When true, timeout_ms applies per receive/wait step (inactivity) instead of one
	 * fixed total deadline across long-running streams. */
	bool inactivity_timeout = false;
	/* Max buffered bytes per SSE line/event payload (0 = default 1 MiB). */
	size_t max_sse_event_bytes = 1024u * 1024u;
	/* Optional Last-Event-ID header for SSE resume (e.g. GET /v1/logs/stream). */
	std::string last_event_id;
};

/* True iff the normalized media type (parameters stripped, ASCII-lowercased) is text/event-stream. */
bool is_sse_content_type(std::string_view content_type);

struct HttpResponse {
	int         status = 0;
	std::string body;
};

struct HttpStreamResult {
	int status = 0;
	std::string content_type;
	std::string error_body; /* populated on non-2xx */
	bool sse_saw_done = false;
};

int http_get(const std::string &url,
	     const HttpRequestOptions &opts,
	     HttpResponse &out,
	     std::string *err = nullptr);

int http_post_json(const std::string &url,
		   const std::string &json_body,
		   const HttpRequestOptions &opts,
		   HttpResponse &out,
		   std::string *err = nullptr);

int http_post_raw(const std::string &url, const std::string &content_type,
                  const std::string &raw_body, const HttpRequestOptions &opts, HttpResponse &out,
                  std::string *err = nullptr);

/*
 * Streams Server-Sent Events from POST `url`. Invokes `on_event` once per
 * complete SSE `data:` payload. Stops cleanly on `[DONE]` or when `on_event`
 * returns false. Sets `out_status` whenever HTTP response headers were parsed.
 * Returns 0 on HTTP 2xx stream completion, -EIO on non-2xx HTTP status (with
 * response body excerpt in *err when provided), -ETIMEDOUT on timeout,
 * -ECANCELED on cancellation, or negated errno on transport/protocol error.
 */
int http_post_sse(const std::string &url,
		  const std::string &json_body,
		  const HttpRequestOptions &opts,
		  int &out_status,
		  const std::function<bool(std::string_view event_data)> &on_event,
		  std::string *err = nullptr);

/*
 * Streams Server-Sent Events from GET `url` (e.g. /v1/logs/stream).
 * Supports Last-Event-ID (via opts.last_event_id), Bearer auth, unix:PATH,
 * opts.cancel_flag (e.g. SIGINT), and opts.inactivity_timeout.
 * Invokes `on_event` once per parsed SseEvent (including event name, id, and data).
 * Returns 0 on clean EOF or early callback stop, -ECANCELED on cancellation,
 * -EIO on non-2xx status, or negated errno on transport/protocol error.
 */
int http_get_sse(const std::string &url, const HttpRequestOptions &opts, int &out_status,
                 const std::function<bool(const http::SseEvent &ev)> &on_event,
                 std::string *err = nullptr);

/*
 * Generic streaming POST (supports JSON or multipart/raw body):
 * invokes `on_body_chunk` on 2xx binary/text streams, OR routes through
 * `http::SseFrameParser` when the response Content-Type is text/event-stream
 * (or `on_body_chunk` is empty) and `on_sse_event` is set.
 * Always uses non-blocking poll() with `opts.cancel_flag` + deadline, strict
 * Content-Length / chunked / [DONE] EOF verification (-ECONNRESET on premature EOF),
 * and optional Bearer auth.
 */
int http_post_stream(const std::string &url, const std::string &content_type,
                     const std::string &request_body, const HttpRequestOptions &opts,
                     HttpStreamResult &out,
                     const std::function<bool(std::string_view chunk)> &on_body_chunk,
                     const std::function<bool(std::string_view event_data)> &on_sse_event,
                     std::string *err = nullptr);

struct ManagedServeConfig {
	std::string                  model_path;
	std::vector<std::string>     extra_args;
	uint32_t                     startup_timeout_sec = 120u;
	const volatile sig_atomic_t *cancel_flag         = nullptr;
	/* Optional override for the executable path (defaults to find_libexec_binary(paths, "cinder-serve")). */
	std::string                  server_bin_override;
	/* When true, place the child cinder-serve process in its own process group (setpgid(0,0))
	 * so interactive terminal SIGINT (Ctrl-C) does not terminate the managed server. */
	bool                         isolate_process_group = false;
};

class ManagedServeProcess {
public:
	ManagedServeProcess() = default;
	~ManagedServeProcess();

	ManagedServeProcess(const ManagedServeProcess &)            = delete;
	ManagedServeProcess &operator=(const ManagedServeProcess &) = delete;

	int start(const InstallPaths &paths,
		  const ManagedServeConfig &cfg,
		  std::string *err = nullptr);

	void stop();

	bool        running() const { return pid_ > 0; }
	uint16_t    port() const { return port_; }
	std::string base_url() const;
	std::string read_log_tail(size_t max_bytes = 2048u) const;

private:
	pid_t       pid_  = -1;
	uint16_t    port_ = 0u;
	std::string log_path_;
	std::string port_dir_;
	std::string port_file_path_;
};

} /* namespace cinder::cli */

#endif /* CINDER_CLI_HTTP_CLIENT_H */
