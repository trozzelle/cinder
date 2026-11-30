/*
 * Cinder Stage 2b.3a: engine/server.cpp
 *
 * Zero-dependency POSIX HTTP/1.1 + SSE OpenAI-compatible inference server.
 */
#include "server.h"
#include "json.h"
#include "reasoning_parser.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace cinder {

namespace {

constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
constexpr size_t kMaxHttpBodyBytes   = 16u * 1024u * 1024u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string basename_of(const std::string &path)
{
	std::string s = path;
	while (s.size() > 1u && s.back() == '/')
		s.pop_back();
	size_t slash = s.find_last_of('/');
	if (slash != std::string::npos)
		s = s.substr(slash + 1u);
	return s.empty() ? "cinder-model" : s;
}

const char *exec_mode_str(ExecMode m)
{
	switch (m) {
	case ExecMode::SingleCpu:     return "single-cpu";
	case ExecMode::SingleMetal:   return "single-metal";
	case ExecMode::SingleHip:     return "single-hip";
	case ExecMode::LayerSplit:    return "layer-split";
	case ExecMode::ExpertSplit:   return "expert-split";
	case ExecMode::Speculative:   return "speculative";
	case ExecMode::PrefillDecode: return "prefill-decode";
	}
	return "unknown";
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

const char *http_status_text(int code)
{
	switch (code) {
	case 200: return "OK";
	case 204: return "No Content";
	case 400: return "Bad Request";
	case 404: return "Not Found";
	case 405: return "Method Not Allowed";
	case 413: return "Payload Too Large";
	case 500: return "Internal Server Error";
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
	   << "Content-Length: " << body.size() << "\r\n"
	   << "Access-Control-Allow-Origin: *\r\n"
	   << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
	   << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
	   << "Connection: close\r\n\r\n";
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

bool start_sse_response(int fd)
{
	const char *hdr =
		"HTTP/1.1 200 OK\r\n"
		"Content-Type: text/event-stream; charset=utf-8\r\n"
		"Cache-Control: no-cache\r\n"
		"Transfer-Encoding: chunked\r\n"
		"Access-Control-Allow-Origin: *\r\n"
		"Connection: close\r\n\r\n";
	return send_all(fd, hdr, std::strlen(hdr));
}

struct HttpRequest {
	std::string method;
	std::string path;
	std::string body;
};

/* Returns 0 on valid request, >0 HTTP error code on client error, -1 on EOF/IO error. */
int read_http_request(int fd, HttpRequest &out)
{
	std::string buf;
	buf.reserve(4096);
	char tmp[4096];
	size_t hdr_end = std::string::npos;

	while (hdr_end == std::string::npos) {
		ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (n == 0)
			return -1;
		buf.append(tmp, static_cast<size_t>(n));
		hdr_end = buf.find("\r\n\r\n");
		if (hdr_end == std::string::npos && buf.size() > kMaxHttpHeaderBytes)
			return 413;
	}

	std::string_view hdr_block(buf.data(), hdr_end);
	size_t line_end = hdr_block.find("\r\n");
	std::string_view req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);

	size_t sp1 = req_line.find(' ');
	if (sp1 == std::string::npos)
		return 400;
	size_t sp2 = req_line.find(' ', sp1 + 1u);
	if (sp2 == std::string::npos)
		return 400;

	out.method = std::string(req_line.substr(0, sp1));
	std::string raw_path(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
	size_t qmark = raw_path.find('?');
	out.path = (qmark == std::string::npos) ? raw_path : raw_path.substr(0, qmark);

	size_t content_len = 0u;
	if (line_end != std::string::npos) {
		size_t pos = line_end + 2u;
		while (pos < hdr_block.size()) {
			size_t next = hdr_block.find("\r\n", pos);
			std::string_view line = (next == std::string::npos)
						? hdr_block.substr(pos)
						: hdr_block.substr(pos, next - pos);
			size_t colon = line.find(':');
			if (colon != std::string::npos) {
				std::string k = lower_ascii(trim_ws(line.substr(0, colon)));
				std::string v = trim_ws(line.substr(colon + 1u));
				if (k == "content-length") {
					char *ep = nullptr;
					errno = 0;
					unsigned long long cl = std::strtoull(v.c_str(), &ep, 10);
					if (errno != 0 || !ep || *ep != '\0')
						return 400;
					if (cl > kMaxHttpBodyBytes)
						return 413;
					content_len = static_cast<size_t>(cl);
				}
			}
			if (next == std::string::npos)
				break;
			pos = next + 2u;
		}
	}

	size_t body_start = hdr_end + 4u;
	out.body.clear();
	out.body.reserve(content_len);
	if (buf.size() > body_start) {
		size_t avail = std::min(content_len, buf.size() - body_start);
		out.body.append(buf.data() + body_start, avail);
	}
	while (out.body.size() < content_len) {
		size_t want = std::min(sizeof(tmp), content_len - out.body.size());
		ssize_t n = ::recv(fd, tmp, want, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (n == 0)
			return -1;
		out.body.append(tmp, static_cast<size_t>(n));
	}
	return 0;
}

void parse_common_sampling(const JsonValue &j, GenerateRequest &req, uint32_t default_max_tokens)
{
	req.max_tokens = default_max_tokens;
	if (const JsonValue *mt = j.find("max_completion_tokens"); mt && mt->is_number())
		req.max_tokens = static_cast<uint32_t>(std::max<int64_t>(0, mt->as_int(default_max_tokens)));
	else if (const JsonValue *mt2 = j.find("max_tokens"); mt2 && mt2->is_number())
		req.max_tokens = static_cast<uint32_t>(std::max<int64_t>(0, mt2->as_int(default_max_tokens)));

	if (const JsonValue *t = j.find("temperature"); t && t->is_number())
		req.temperature = static_cast<float>(std::max(0.0, t->as_double(0.0)));
	if (const JsonValue *tp = j.find("top_p"); tp && tp->is_number())
		req.top_p = static_cast<float>(std::clamp(tp->as_double(0.95), 0.01, 1.0));
	if (const JsonValue *tk = j.find("top_k"); tk && tk->is_number())
		req.top_k = static_cast<int32_t>(std::max<int64_t>(0, tk->as_int(40)));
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

} /* namespace */

CinderServer::CinderServer() = default;

CinderServer::~CinderServer()
{
	stop();
}

int CinderServer::start(const ServerOptions &opts, std::string *err)
{
	stop();

	opts_        = opts;
	model_alias_ = opts_.model_alias.empty()
		       ? basename_of(opts_.engine.model_path)
		       : opts_.model_alias;
	if (opts_.max_queue == 0u)
		opts_.max_queue = 16u;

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

	struct addrinfo hints{};
	hints.ai_family   = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_flags    = AI_PASSIVE;
	std::string port_s = std::to_string(opts_.port);

	struct addrinfo *res = nullptr;
	int grc = ::getaddrinfo(opts_.host.empty() ? "127.0.0.1" : opts_.host.c_str(),
				port_s.c_str(), &hints, &res);
	if (grc != 0 || !res) {
		set_err(err, std::string("getaddrinfo failed: ") + gai_strerror(grc));
		stop();
		return -EINVAL;
	}

	int fd = -1;
	int last_err = EADDRINUSE;
	for (struct addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
		fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
		if (fd < 0) {
			last_err = errno;
			continue;
		}
		(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
		int one = 1;
		(void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 64) == 0)
			break;
		last_err = errno;
		::close(fd);
		fd = -1;
	}
	::freeaddrinfo(res);

	if (fd < 0) {
		set_err(err, "failed to bind/listen on " + opts_.host + ":" + port_s);
		stop();
		return -last_err;
	}

	listen_fd_ = fd;
	struct sockaddr_storage ss{};
	socklen_t slen = sizeof(ss);
	if (::getsockname(listen_fd_, reinterpret_cast<struct sockaddr *>(&ss), &slen) == 0) {
		if (ss.ss_family == AF_INET)
			bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in *>(&ss)->sin_port);
		else if (ss.ss_family == AF_INET6)
			bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in6 *>(&ss)->sin6_port);
	}

	stop_requested_.store(false, std::memory_order_release);
	phase_.store(Phase::Loading, std::memory_order_release);
	init_error_.clear();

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
	if (p == Phase::Ready)
		return 0;
	set_err(err, init_error_.empty() ? "server failed to initialize" : init_error_);
	return -EIO;
}

void CinderServer::stop()
{
	stop_requested_.store(true, std::memory_order_release);
	phase_.store(Phase::Stopping, std::memory_order_release);
	phase_cv_.notify_all();

	/* Wake accept_loop */
	if (wake_pipe_[1] >= 0) {
		char b = 1;
		(void)::write(wake_pipe_[1], &b, 1);
	}

	/* Cancel active job & fail queued jobs */
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (active_job_ && active_job_->req.cancel_flag)
			active_job_->req.cancel_flag->store(true, std::memory_order_relaxed);
		while (!queue_.empty()) {
			auto j = queue_.front();
			queue_.pop_front();
			std::lock_guard<std::mutex> jlk(j->mu);
			j->rc   = -ECANCELED;
			j->err  = "server shutting down";
			j->done = true;
			j->cv.notify_all();
		}
	}
	queue_cv_.notify_all();

	if (accept_thread_.joinable())
		accept_thread_.join();

	/* Wait for active HTTP connection threads to finish before closing engine */
	{
		std::unique_lock<std::mutex> lk(conn_mu_);
		conn_cv_.wait(lk, [&]() { return active_conns_ == 0u; });
	}

	if (worker_thread_.joinable())
		worker_thread_.join();

	if (listen_fd_ >= 0) {
		::close(listen_fd_);
		listen_fd_ = -1;
	}
	for (int i = 0; i < 2; i++) {
		if (wake_pipe_[i] >= 0) {
			::close(wake_pipe_[i]);
			wake_pipe_[i] = -1;
		}
	}
	bound_port_ = 0u;
}

void CinderServer::worker_loop()
{
	std::string err;
	int rc = engine_.init(opts_.engine, &err);
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (rc == 0 && !stop_requested_.load(std::memory_order_acquire)) {
			phase_.store(Phase::Ready, std::memory_order_release);
		} else {
			init_error_ = err.empty() ? "engine init failed" : err;
			phase_.store(stop_requested_.load(std::memory_order_acquire)
					     ? Phase::Stopping
					     : Phase::Failed,
				     std::memory_order_release);
		}
	}
	phase_cv_.notify_all();

	if (rc != 0) {
		engine_.shutdown();
		return;
	}

	for (;;) {
		std::shared_ptr<PendingJob> job;
		{
			std::unique_lock<std::mutex> lk(queue_mu_);
			queue_cv_.wait(lk, [&]() {
				return stop_requested_.load(std::memory_order_acquire) || !queue_.empty();
			});
			if (stop_requested_.load(std::memory_order_acquire))
				break;
			job = queue_.front();
			queue_.pop_front();
			active_job_ = job;
		}

		active_requests_.fetch_add(1u, std::memory_order_relaxed);
		requests_total_.fetch_add(1u, std::memory_order_relaxed);

		const auto t0 = std::chrono::steady_clock::now();
		std::string jerr;
		int jrc = engine_.generate(job->req, job->stats, job->on_token, &jerr);
		const auto t1 = std::chrono::steady_clock::now();
		const uint64_t dur_us = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());

		active_requests_.fetch_sub(1u, std::memory_order_relaxed);
		prompt_tokens_total_.fetch_add(job->stats.prompt_tokens, std::memory_order_relaxed);
		output_tokens_total_.fetch_add(job->stats.generated_tokens, std::memory_order_relaxed);
		request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
		spec_drafted_total_.fetch_add(job->stats.spec_drafted, std::memory_order_relaxed);
		spec_accepted_total_.fetch_add(job->stats.spec_accepted, std::memory_order_relaxed);

		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			active_job_.reset();
		}
		{
			std::lock_guard<std::mutex> jlk(job->mu);
			job->rc   = jrc;
			job->err  = std::move(jerr);
			job->done = true;
			job->cv.notify_all();
		}
	}

	engine_.shutdown();
}

void CinderServer::accept_loop()
{
	while (!stop_requested_.load(std::memory_order_acquire)) {
		struct pollfd pfds[2]{};
		pfds[0].fd     = listen_fd_;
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
			int cfd = ::accept(listen_fd_, nullptr, nullptr);
			if (cfd < 0)
				continue;
			(void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
			int one = 1;
			(void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
			int nodelay = 1;
			(void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
			struct timeval tv{};
			tv.tv_sec = 30;
			(void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
			(void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

			{
				std::lock_guard<std::mutex> lk(conn_mu_);
				active_conns_++;
			}
			std::thread([this, cfd]() {
				handle_connection(cfd);
				::close(cfd);
				{
					std::lock_guard<std::mutex> lk(conn_mu_);
					active_conns_--;
				}
				conn_cv_.notify_all();
			}).detach();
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
	root["mode"]  = exec_mode_str(opts_.engine.mode);
	if (p == Phase::Ready) {
		http_code         = 200;
		root["status"]    = "ok";
		root["zero_copy"] = engine_.is_zero_copy();
	} else if (p == Phase::Loading) {
		http_code      = 503;
		root["status"] = "loading";
	} else if (p == Phase::Failed) {
		http_code      = 500;
		root["status"] = "error";
		root["error"]  = init_error_;
	} else {
		http_code      = 503;
		root["status"] = "stopping";
	}
	return json_stringify(root);
}

std::string CinderServer::format_models_json() const
{
	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	JsonValue data = JsonValue::make_array();
	if (phase_.load(std::memory_order_acquire) == Phase::Ready) {
		JsonValue m = JsonValue::make_object();
		m["id"]       = model_alias_;
		m["object"]   = "model";
		m["created"]  = static_cast<int64_t>(std::time(nullptr));
		m["owned_by"] = "cinder";
		data.push_back(std::move(m));
	}
	root["data"] = std::move(data);
	return json_stringify(root);
}

std::string CinderServer::format_status_json() const
{
	Phase p = phase_.load(std::memory_order_acquire);
	const char *reg = (p == Phase::Ready) ? "ready" :
			  (p == Phase::Loading) ? "loading" : "failed";
	uint64_t active = active_requests_.load(std::memory_order_relaxed);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(const_cast<std::mutex &>(queue_mu_));
		queued = queue_.size();
	}
	const char *ph = (p == Phase::Failed) ? "failed" :
			 (p == Phase::Loading) ? "loading" :
			 (active > 0u) ? "active" : "idle";

	PrefixCacheStats pcs{};
	if (p == Phase::Ready)
		pcs = engine_.prefix_cache_stats();

	JsonValue st = JsonValue::make_object();
	st["phase"]           = ph;
	st["active_requests"] = static_cast<int64_t>(active);
	st["queued_requests"] = static_cast<int64_t>(queued);

	JsonValue pc = JsonValue::make_object();
	pc["entries"]      = static_cast<int64_t>(pcs.entries);
	pc["bytes"]        = static_cast<int64_t>(pcs.bytes);
	pc["hits"]         = static_cast<int64_t>(pcs.hits);
	pc["misses"]       = static_cast<int64_t>(pcs.misses);
	pc["saved_tokens"] = static_cast<int64_t>(pcs.saved_tokens);

	JsonValue cobj = JsonValue::make_object();
	cobj["registration"] = reg;
	cobj["mode"]         = exec_mode_str(opts_.engine.mode);
	cobj["zero_copy"]    = (p == Phase::Ready) ? engine_.is_zero_copy() : false;
	cobj["status"]       = std::move(st);
	cobj["prefix_cache"] = std::move(pc);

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

std::string CinderServer::format_metrics() const
{
	uint64_t active = active_requests_.load(std::memory_order_relaxed);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(const_cast<std::mutex &>(queue_mu_));
		queued = queue_.size();
	}
	PrefixCacheStats pcs{};
	if (phase_.load(std::memory_order_acquire) == Phase::Ready)
		pcs = engine_.prefix_cache_stats();

	double dur_s = static_cast<double>(request_duration_us_total_.load(std::memory_order_relaxed)) * 1e-6;
	std::ostringstream ss;
	ss << "# TYPE cinder_serve_requests_total counter\n"
	   << "cinder_serve_requests_total " << requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_active_requests gauge\n"
	   << "cinder_serve_active_requests " << active << "\n"
	   << "# TYPE cinder_serve_queued_requests gauge\n"
	   << "cinder_serve_queued_requests " << queued << "\n"
	   << "# TYPE cinder_serve_prompt_tokens_total counter\n"
	   << "cinder_serve_prompt_tokens_total " << prompt_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_output_tokens_total counter\n"
	   << "cinder_serve_output_tokens_total " << output_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_request_duration_seconds_sum counter\n"
	   << "cinder_serve_request_duration_seconds_sum " << dur_s << "\n"
	   << "# TYPE cinder_serve_prefix_cache_hits_total counter\n"
	   << "cinder_serve_prefix_cache_hits_total " << pcs.hits << "\n"
	   << "# TYPE cinder_serve_prefix_cache_tokens_total counter\n"
	   << "cinder_serve_prefix_cache_tokens_total " << pcs.saved_tokens << "\n"
	   << "# TYPE cinder_serve_spec_drafted_total counter\n"
	   << "cinder_serve_spec_drafted_total " << spec_drafted_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_spec_accepted_total counter\n"
	   << "cinder_serve_spec_accepted_total " << spec_accepted_total_.load(std::memory_order_relaxed) << "\n";
	return ss.str();
}

void CinderServer::handle_connection(int fd)
{
	HttpRequest req;
	int rrc = read_http_request(fd, req);
	if (rrc < 0)
		return;
	if (rrc > 0) {
		send_json_error(fd, rrc, http_status_text(rrc));
		return;
	}

	if (req.method == "OPTIONS") {
		send_http_response(fd, 204, "text/plain", "");
		return;
	}
	if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
		int code = 200;
		std::string body = format_health_json(code);
		send_http_response(fd, code, "application/json", body);
		return;
	}
	if (req.method == "GET" && req.path == "/v1/models") {
		send_http_response(fd, 200, "application/json", format_models_json());
		return;
	}
	if (req.method == "GET" && req.path == "/v1/status") {
		send_http_response(fd, 200, "application/json", format_status_json());
		return;
	}
	if (req.method == "GET" && req.path == "/metrics") {
		send_http_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", format_metrics());
		return;
	}
	if (req.method == "POST" && req.path == "/v1/chat/completions") {
		handle_chat_completions(fd, req.body);
		return;
	}
	if (req.method == "POST" && req.path == "/v1/completions") {
		handle_completions(fd, req.body);
		return;
	}

	send_json_error(fd, 404, "unknown endpoint: " + req.path);
}

void CinderServer::handle_chat_completions(int fd, const std::string &body)
{
	if (phase_.load(std::memory_order_acquire) != Phase::Ready) {
		send_json_error(fd, 503, "server not ready", "service_unavailable");
		return;
	}

	JsonValue j;
	std::string perr;
	if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
		send_json_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
		return;
	}

	const JsonValue *msgs_v = j.find("messages");
	if (!msgs_v || !msgs_v->is_array() || msgs_v->as_array().empty()) {
		send_json_error(fd, 400, "missing non-empty 'messages' array");
		return;
	}

	std::vector<ChatMessage> messages;
	messages.reserve(msgs_v->as_array().size());
	for (const JsonValue &mv : msgs_v->as_array()) {
		if (!mv.is_object()) {
			send_json_error(fd, 400, "each message must be an object");
			return;
		}
		ChatMessage cm;
		if (const JsonValue *rv = mv.find("role"); rv && rv->is_string())
			cm.role = rv->as_string();
		if (const JsonValue *cv = mv.find("content"))
			cm.content = extract_message_text(*cv);
		messages.push_back(std::move(cm));
	}

	bool stream = false;
	if (const JsonValue *sv = j.find("stream"); sv && sv->is_bool())
		stream = sv->as_bool(false);

	bool include_usage = false;
	if (const JsonValue *so = j.find("stream_options"); so && so->is_object()) {
		if (const JsonValue *iu = so->find("include_usage"); iu && iu->is_bool())
			include_usage = iu->as_bool(false);
	}

	bool enable_thinking = opts_.default_enable_thinking;
	if (const JsonValue *ctk = j.find("chat_template_kwargs"); ctk && ctk->is_object()) {
		if (const JsonValue *et = ctk->find("enable_thinking"); et && et->is_bool())
			enable_thinking = et->as_bool(enable_thinking);
	}

	auto job = std::make_shared<PendingJob>();
	parse_common_sampling(j, job->req, opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);

	uint32_t sys_prefix_len = 0u;
	bool starts_in_think = false;
	engine_.tokenizer().format_messages(
		engine_.config().arch, messages, true, enable_thinking,
		job->req.prompt_ids, &sys_prefix_len, &starts_in_think);
	job->req.prefix_checkpoint_pos = sys_prefix_len;

	if (job->req.prompt_ids.empty()) {
		send_json_error(fd, 400, "formatted prompt is empty");
		return;
	}
	if (job->req.prompt_ids.size() > engine_.options().context_len) {
		send_json_error(fd, 400, "prompt exceeds server context_len");
		return;
	}

	std::atomic<bool> cancel_flag{false};
	job->req.cancel_flag = &cancel_flag;

	const std::string comp_id = "chatcmpl-" + std::to_string(++req_id_counter_);
	const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));
	const bool split_reason   = reasoning_enabled_for_model() && enable_thinking;

	ReasoningStreamParser rparser(split_reason, starts_in_think);
	std::string full_reasoning;
	std::string full_content;
	bool sent_role = false;
	bool sse_started = false;
	bool sse_ok = true;

	auto send_sse_delta = [&](const std::string &reasoning,
				  const std::string &content,
				  const char *finish_reason,
				  const JsonValue *usage_obj) {
		if (!sse_ok)
			return;
		if (!sse_started) {
			sse_started = true;
			if (!start_sse_response(fd)) {
				sse_ok = false;
				cancel_flag.store(true, std::memory_order_relaxed);
				return;
			}
		}
		JsonValue chunk = JsonValue::make_object();
		chunk["id"]      = comp_id;
		chunk["object"]  = "chat.completion.chunk";
		chunk["created"] = created_ts;
		chunk["model"]   = model_alias_;

		JsonValue choices = JsonValue::make_array();
		if (usage_obj == nullptr) {
			JsonValue delta = JsonValue::make_object();
			if (!sent_role) {
				delta["role"] = "assistant";
				sent_role = true;
			}
			if (!reasoning.empty())
				delta["reasoning_content"] = reasoning;
			if (!content.empty())
				delta["content"] = content;

			JsonValue ch = JsonValue::make_object();
			ch["index"]         = 0;
			ch["delta"]         = std::move(delta);
			ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
			choices.push_back(std::move(ch));
		}
		chunk["choices"] = std::move(choices);
		if (usage_obj != nullptr)
			chunk["usage"] = *usage_obj;

		std::string line = "data: " + json_stringify(chunk) + "\n\n";
		if (!send_chunk(fd, line)) {
			sse_ok = false;
			cancel_flag.store(true, std::memory_order_relaxed);
		}
	};

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (peer_disconnected(fd)) {
			cancel_flag.store(true, std::memory_order_relaxed);
			sse_ok = false;
			return;
		}
		ReasoningDelta d = rparser.feed(piece);
		if (stream) {
			if (!d.reasoning.empty() || !d.content.empty())
				send_sse_delta(d.reasoning, d.content, nullptr, nullptr);
		} else {
			full_reasoning.append(d.reasoning);
			full_content.append(d.content);
		}
	};

	/* Enqueue onto bounded FIFO queue */
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			send_json_error(fd, 503, "server shutting down", "service_unavailable");
			return;
		}
		if (queue_.size() >= opts_.max_queue) {
			send_json_error(fd, 503, "inference queue full", "service_unavailable");
			return;
		}
		queue_.push_back(job);
	}
	queue_cv_.notify_one();

	/* Wait for completion, checking client disconnect periodically */
	{
		std::unique_lock<std::mutex> jlk(job->mu);
		while (!job->done) {
			job->cv.wait_for(jlk, std::chrono::milliseconds(25));
			if (!job->done && peer_disconnected(fd))
				cancel_flag.store(true, std::memory_order_relaxed);
		}
	}

	if (job->stats.cancelled || !sse_ok) {
		if (sse_started && sse_ok)
			(void)send_chunk_eof(fd);
		return;
	}
	if (job->rc != 0) {
		if (!sse_started)
			send_json_error(fd, 500, job->err.empty() ? "generation failed" : job->err, "server_error");
		else
			(void)send_chunk_eof(fd);
		return;
	}

	ReasoningDelta tail = rparser.finish();
	const bool hit_len = (job->stats.generated_tokens >= job->req.max_tokens &&
			      !job->stats.stopped_by_sequence &&
			      (job->stats.generated_ids.empty() ||
			       !engine_.tokenizer().is_eos(job->stats.generated_ids.back())));
	const char *finish_reason = hit_len ? "length" : "stop";

	JsonValue usage = JsonValue::make_object();
	usage["prompt_tokens"]     = static_cast<int64_t>(job->stats.prompt_tokens);
	usage["completion_tokens"] = static_cast<int64_t>(job->stats.generated_tokens);
	usage["total_tokens"]      = static_cast<int64_t>(job->stats.prompt_tokens + job->stats.generated_tokens);
	if (job->stats.cached_prompt_tokens > 0u) {
		JsonValue ptd = JsonValue::make_object();
		ptd["cached_tokens"] = static_cast<int64_t>(job->stats.cached_prompt_tokens);
		usage["prompt_tokens_details"] = std::move(ptd);
	}

	if (stream) {
		if (!tail.reasoning.empty() || !tail.content.empty())
			send_sse_delta(tail.reasoning, tail.content, nullptr, nullptr);
		send_sse_delta("", "", finish_reason, nullptr);
		if (include_usage)
			send_sse_delta("", "", nullptr, &usage);
		if (sse_ok) {
			(void)send_chunk(fd, "data: [DONE]\n\n");
			(void)send_chunk_eof(fd);
		}
		return;
	}

	full_reasoning.append(tail.reasoning);
	full_content.append(tail.content);

	JsonValue msg = JsonValue::make_object();
	msg["role"]    = "assistant";
	msg["content"] = full_content;
	if (!full_reasoning.empty())
		msg["reasoning_content"] = full_reasoning;

	JsonValue ch = JsonValue::make_object();
	ch["index"]         = 0;
	ch["message"]       = std::move(msg);
	ch["finish_reason"] = finish_reason;

	JsonValue choices = JsonValue::make_array();
	choices.push_back(std::move(ch));

	JsonValue resp = JsonValue::make_object();
	resp["id"]      = comp_id;
	resp["object"]  = "chat.completion";
	resp["created"] = created_ts;
	resp["model"]   = model_alias_;
	resp["choices"] = std::move(choices);
	resp["usage"]   = std::move(usage);

	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_completions(int fd, const std::string &body)
{
	if (phase_.load(std::memory_order_acquire) != Phase::Ready) {
		send_json_error(fd, 503, "server not ready", "service_unavailable");
		return;
	}

	JsonValue j;
	std::string perr;
	if (json_parse(body, j, &perr) != 0 || !j.is_object()) {
		send_json_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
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

	auto job = std::make_shared<PendingJob>();
	parse_common_sampling(j, job->req, opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);
	job->req.prompt_ids = engine_.tokenizer().encode(prompt_text, false);
	if (job->req.prompt_ids.empty()) {
		send_json_error(fd, 400, "prompt tokenized to empty sequence");
		return;
	}
	if (job->req.prompt_ids.size() > engine_.options().context_len) {
		send_json_error(fd, 400, "prompt exceeds server context_len");
		return;
	}

	std::atomic<bool> cancel_flag{false};
	job->req.cancel_flag = &cancel_flag;

	const std::string comp_id = "cmpl-" + std::to_string(++req_id_counter_);
	const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));

	std::string full_text = echo ? prompt_text : "";
	bool sse_started = false;
	bool sse_ok = true;

	auto send_sse_text = [&](const std::string &txt, const char *finish_reason) {
		if (!sse_ok)
			return;
		if (!sse_started) {
			sse_started = true;
			if (!start_sse_response(fd)) {
				sse_ok = false;
				cancel_flag.store(true, std::memory_order_relaxed);
				return;
			}
		}
		JsonValue ch = JsonValue::make_object();
		ch["index"]         = 0;
		ch["text"]          = txt;
		ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
		JsonValue choices = JsonValue::make_array();
		choices.push_back(std::move(ch));

		JsonValue chunk = JsonValue::make_object();
		chunk["id"]      = comp_id;
		chunk["object"]  = "text_completion";
		chunk["created"] = created_ts;
		chunk["model"]   = model_alias_;
		chunk["choices"] = std::move(choices);

		std::string line = "data: " + json_stringify(chunk) + "\n\n";
		if (!send_chunk(fd, line)) {
			sse_ok = false;
			cancel_flag.store(true, std::memory_order_relaxed);
		}
	};

	if (stream && echo)
		send_sse_text(prompt_text, nullptr);

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (peer_disconnected(fd)) {
			cancel_flag.store(true, std::memory_order_relaxed);
			sse_ok = false;
			return;
		}
		if (stream) {
			if (!piece.empty())
				send_sse_text(piece, nullptr);
		} else {
			full_text.append(piece);
		}
	};

	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			send_json_error(fd, 503, "server shutting down", "service_unavailable");
			return;
		}
		if (queue_.size() >= opts_.max_queue) {
			send_json_error(fd, 503, "inference queue full", "service_unavailable");
			return;
		}
		queue_.push_back(job);
	}
	queue_cv_.notify_one();

	{
		std::unique_lock<std::mutex> jlk(job->mu);
		while (!job->done) {
			job->cv.wait_for(jlk, std::chrono::milliseconds(25));
			if (!job->done && peer_disconnected(fd))
				cancel_flag.store(true, std::memory_order_relaxed);
		}
	}

	if (job->stats.cancelled || !sse_ok) {
		if (sse_started && sse_ok)
			(void)send_chunk_eof(fd);
		return;
	}
	if (job->rc != 0) {
		if (!sse_started)
			send_json_error(fd, 500, job->err.empty() ? "generation failed" : job->err, "server_error");
		else
			(void)send_chunk_eof(fd);
		return;
	}

	const bool hit_len = (job->stats.generated_tokens >= job->req.max_tokens &&
			      !job->stats.stopped_by_sequence &&
			      (job->stats.generated_ids.empty() ||
			       !engine_.tokenizer().is_eos(job->stats.generated_ids.back())));
	const char *finish_reason = hit_len ? "length" : "stop";

	if (stream) {
		send_sse_text("", finish_reason);
		if (sse_ok) {
			(void)send_chunk(fd, "data: [DONE]\n\n");
			(void)send_chunk_eof(fd);
		}
		return;
	}

	JsonValue ch = JsonValue::make_object();
	ch["index"]         = 0;
	ch["text"]          = full_text;
	ch["finish_reason"] = finish_reason;

	JsonValue choices = JsonValue::make_array();
	choices.push_back(std::move(ch));

	JsonValue usage = JsonValue::make_object();
	usage["prompt_tokens"]     = static_cast<int64_t>(job->stats.prompt_tokens);
	usage["completion_tokens"] = static_cast<int64_t>(job->stats.generated_tokens);
	usage["total_tokens"]      = static_cast<int64_t>(job->stats.prompt_tokens + job->stats.generated_tokens);

	JsonValue resp = JsonValue::make_object();
	resp["id"]      = comp_id;
	resp["object"]  = "text_completion";
	resp["created"] = created_ts;
	resp["model"]   = model_alias_;
	resp["choices"] = std::move(choices);
	resp["usage"]   = std::move(usage);

	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

} /* namespace cinder */
