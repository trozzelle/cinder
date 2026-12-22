/*
 * Offline integration tests for CinderRouterServer (src/cli/cinder_router.{h,cpp}).
 *
 * Uses lightweight in-process loopback mock HTTP/SSE children injected via
 * ChildProcessOps so every routing, streaming, auth, CORS, profile overlay,
 * disconnect-cancellation, crash-recovery, config-reload, and shutdown path
 * runs deterministically with zero GPU dependency and zero ASan/UBSan leaks.
 */
#include "cli/cinder_router.h"
#include "cli/cinder_service.h"
#include "dflash2_model.h"
#include "http_transport.h"
#include "json.h"
#include "log.h"

#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                               \
	do {                                                                                           \
		if (!(cond)) {                                                                         \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
			++g_failures;                                                                  \
			return false;                                                                  \
		}                                                                                      \
	} while (0)

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

int64_t steady_ms()
{
	return std::chrono::duration_cast<std::chrono::milliseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
		.count();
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

bool send_all(int fd, const void *buf, size_t len)
{
	const auto *p = static_cast<const char *>(buf);
	size_t off = 0u;
	while (off < len) {
		ssize_t n = ::send(fd, p + off, len - off, 0);
		if (n > 0) {
			off += static_cast<size_t>(n);
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			return false;
		}
	}
	return true;
}

int connect_loopback(uint16_t port)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	set_nosigpipe(fd);
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port   = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return -1;
	}
	return fd;
}

int connect_unix(const std::string &path)
{
	sockaddr_un addr{};
	if (path.size() >= sizeof(addr.sun_path))
		return -1;
	int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	set_nosigpipe(fd);
	addr.sun_family = AF_UNIX;
	std::memcpy(addr.sun_path, path.c_str(), path.size() + 1u);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return -1;
	}
	return fd;
}

struct HttpResp {
	int                                status = 0;
	std::map<std::string, std::string> headers;
	std::string                        body;
	std::string                        raw;
};

std::string lower_str(std::string s)
{
	for (char &c : s) {
		if (c >= 'A' && c <= 'Z')
			c = static_cast<char>(c - 'A' + 'a');
	}
	return s;
}

std::string trim_str(std::string s)
{
	size_t a = 0u;
	while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n'))
		++a;
	size_t b = s.size();
	while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n'))
		--b;
	return s.substr(a, b - a);
}

std::string decode_chunked_body(const std::string &in)
{
	std::string out;
	size_t pos = 0u;
	while (pos < in.size()) {
		size_t crlf = in.find("\r\n", pos);
		if (crlf == std::string::npos)
			break;
		std::string hex = in.substr(pos, crlf - pos);
		size_t semi = hex.find(';');
		if (semi != std::string::npos)
			hex.resize(semi);
		size_t chunk_len = 0u;
		try {
			chunk_len = std::stoull(hex, nullptr, 16);
		} catch (...) {
			break;
		}
		pos = crlf + 2u;
		if (chunk_len == 0u)
			break;
		if (pos + chunk_len > in.size()) {
			out.append(in, pos, in.size() - pos);
			break;
		}
		out.append(in, pos, chunk_len);
		pos += chunk_len;
		if (pos + 2u <= in.size() && in[pos] == '\r' && in[pos + 1u] == '\n')
			pos += 2u;
	}
	return out;
}

HttpResp http_request_on_fd(int fd, const std::string &host_header, const std::string &method,
                            const std::string &path, const std::string &body,
                            const std::vector<std::pair<std::string, std::string>> &extra_headers)
{
	HttpResp resp;
	if (fd < 0)
		return resp;

	std::ostringstream req;
	req << method << " " << path << " HTTP/1.1\r\n"
	    << "Host: " << host_header << "\r\n"
	    << "Connection: close\r\n";
	if (!body.empty()) {
		req << "Content-Type: application/json\r\n"
		    << "Content-Length: " << body.size() << "\r\n";
	}
	for (const auto &kv : extra_headers)
		req << kv.first << ": " << kv.second << "\r\n";
	req << "\r\n" << body;
	std::string req_str = req.str();
	if (!send_all(fd, req_str.data(), req_str.size())) {
		::close(fd);
		return resp;
	}

	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n > 0) {
			resp.raw.append(buf, static_cast<size_t>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}
	::close(fd);

	size_t hdr_end = resp.raw.find("\r\n\r\n");
	if (hdr_end == std::string::npos)
		return resp;

	std::string hdrs = resp.raw.substr(0u, hdr_end);
	std::string raw_body = resp.raw.substr(hdr_end + 4u);

	std::istringstream iss(hdrs);
	std::string status_line;
	std::getline(iss, status_line);
	{
		std::istringstream sl(status_line);
		std::string http_ver;
		sl >> http_ver >> resp.status;
	}
	std::string line;
	while (std::getline(iss, line)) {
		size_t colon = line.find(':');
		if (colon == std::string::npos)
			continue;
		resp.headers[lower_str(trim_str(line.substr(0u, colon)))] = trim_str(line.substr(colon + 1u));
	}
	auto te = resp.headers.find("transfer-encoding");
	if (te != resp.headers.end() && lower_str(te->second).find("chunked") != std::string::npos)
		resp.body = decode_chunked_body(raw_body);
	else
		resp.body = raw_body;
	return resp;
}

HttpResp http_request(uint16_t port, const std::string &method, const std::string &path,
                      const std::string &body = "",
                      const std::vector<std::pair<std::string, std::string>> &extra_headers = {})
{
	return http_request_on_fd(connect_loopback(port), "127.0.0.1:" + std::to_string(port),
	                          method, path, body, extra_headers);
}

HttpResp
http_request_unix(const std::string &sock_path, const std::string &method, const std::string &path,
                  const std::string &body = "",
                  const std::vector<std::pair<std::string, std::string>> &extra_headers = {})
{
	return http_request_on_fd(connect_unix(sock_path), "localhost", method, path, body,
	                          extra_headers);
}

/*
 * Lightweight in-process mock `cinder-serve` child over loopback TCP.
 * Records every received Authorization header, target path, and JSON body.
 */
struct MockChildServer {
	std::string expected_token;
	std::string model_id;
	pid_t       fake_pid = 0;

	int               listen_fd = -1;
	uint16_t          port      = 0u;
	std::atomic<bool> stop_flag{false};
	std::atomic<bool> refuse_connections{false};
	std::atomic<bool> crash_pre_headers{false};
	std::thread       accept_thread;

	/* Observability for assertions */
	mutable std::mutex mu;
	std::string        last_auth_header;
	std::string last_request_id_header;
	std::string        last_method;
	std::string        last_path;
	std::string        last_body;
	std::string raw_response_override;
	std::map<std::string, std::string> stored_responses;
	std::atomic<int>   resp_seq{1};
	std::atomic<int>   requests_seen{0};
	std::atomic<int> logs_config_posts{0};
	std::atomic<bool>  sse_disconnect_observed{false};
	std::atomic<int64_t> sse_disconnect_ms{0};
	std::atomic<bool>  slow_hold_active{false};
	std::atomic<bool>  release_slow_hold{false};
	std::atomic<int> telemetry_delay_ms{0};

	std::vector<std::thread> workers;
	std::mutex               workers_mu;

	int start()
	{
		listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
		if (listen_fd < 0)
			return -errno;
		int one = 1;
		(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		set_nosigpipe(listen_fd);
		sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_port   = 0;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		if (::bind(listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
			int e = errno;
			::close(listen_fd);
			listen_fd = -1;
			return -e;
		}
		if (::listen(listen_fd, 32) != 0) {
			int e = errno;
			::close(listen_fd);
			listen_fd = -1;
			return -e;
		}
		socklen_t len = sizeof(addr);
		if (::getsockname(listen_fd, reinterpret_cast<sockaddr *>(&addr), &len) != 0) {
			int e = errno;
			::close(listen_fd);
			listen_fd = -1;
			return -e;
		}
		port = ntohs(addr.sin_port);
		int fl = ::fcntl(listen_fd, F_GETFL, 0);
		if (fl >= 0)
			(void)::fcntl(listen_fd, F_SETFL, fl | O_NONBLOCK);

		accept_thread = std::thread([this]() { run_accept(); });
		return 0;
	}

	void stop()
	{
		stop_flag.store(true);
		release_slow_hold.store(true);
		if (listen_fd >= 0) {
			::shutdown(listen_fd, SHUT_RDWR);
			::close(listen_fd);
			listen_fd = -1;
		}
		if (accept_thread.joinable())
			accept_thread.join();
		std::lock_guard<std::mutex> lk(workers_mu);
		for (auto &t : workers) {
			if (t.joinable())
				t.join();
		}
		workers.clear();
	}

	~MockChildServer() { stop(); }

	void run_accept()
	{
		while (!stop_flag.load()) {
			if (refuse_connections.load()) {
				/* Close listener immediately to simulate child crash */
				if (listen_fd >= 0) {
					::close(listen_fd);
					listen_fd = -1;
				}
				break;
			}
			pollfd pfd{};
			pfd.fd     = listen_fd;
			pfd.events = POLLIN;
			int rc = ::poll(&pfd, 1, 20);
			if (rc <= 0)
				continue;
			int cfd = ::accept(listen_fd, nullptr, nullptr);
			if (cfd < 0)
				continue;
			set_nosigpipe(cfd);
			std::lock_guard<std::mutex> lk(workers_mu);
			workers.emplace_back([this, cfd]() { handle_client(cfd); });
		}
	}

	void handle_client(int cfd)
	{
		if (crash_pre_headers.load()) {
			::close(cfd);
			return;
		}
		std::string req;
		char buf[4096];
		size_t hdr_end = std::string::npos;
		size_t content_len = 0u;
		while (!stop_flag.load()) {
			pollfd pfd{cfd, POLLIN, 0};
			int rc = ::poll(&pfd, 1, 200);
			if (rc < 0 && errno == EINTR)
				continue;
			if (rc <= 0)
				break;
			ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			req.append(buf, static_cast<size_t>(n));
			if (hdr_end == std::string::npos) {
				hdr_end = req.find("\r\n\r\n");
				if (hdr_end != std::string::npos) {
					std::string hdrs = req.substr(0u, hdr_end);
					std::istringstream iss(hdrs);
					std::string line;
					std::getline(iss, line);
					while (std::getline(iss, line)) {
						size_t c = line.find(':');
						if (c != std::string::npos &&
						    lower_str(trim_str(line.substr(0u, c))) == "content-length") {
							content_len = std::stoull(trim_str(line.substr(c + 1u)));
						}
					}
				}
			}
			if (hdr_end != std::string::npos && req.size() >= hdr_end + 4u + content_len)
				break;
		}
		if (hdr_end == std::string::npos) {
			::close(cfd);
			return;
		}

		std::string hdrs = req.substr(0u, hdr_end);
		std::string body = req.substr(hdr_end + 4u, content_len);
		std::istringstream iss(hdrs);
		std::string req_line;
		std::getline(iss, req_line);
		std::string method, target;
		{
			std::istringstream rl(req_line);
			rl >> method >> target;
		}
		std::string auth_hdr;
		std::string req_id_hdr;
		std::string line;
		while (std::getline(iss, line)) {
			size_t c = line.find(':');
			if (c == std::string::npos)
				continue;
			const std::string k = lower_str(trim_str(line.substr(0u, c)));
			const std::string v = trim_str(line.substr(c + 1u));
			if (k == "authorization")
				auth_hdr = v;
			else if (k == "x-request-id")
				req_id_hdr = v;
		}

		{
			std::lock_guard<std::mutex> lk(mu);
			last_auth_header = auth_hdr;
			last_request_id_header = req_id_hdr;
			last_method      = method;
			last_path        = target;
			last_body        = body;
		}
		requests_seen.fetch_add(1);

		if (auth_hdr != ("Bearer " + expected_token)) {
			const std::string err_body = "{\"error\":{\"message\":\"unauthorized child\"}}";
			std::ostringstream oss;
			oss << "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
			    << "Content-Length: " << err_body.size() << "\r\nConnection: close\r\n\r\n"
			    << err_body;
			std::string s = oss.str();
			send_all(cfd, s.data(), s.size());
			::close(cfd);
			return;
		}

		{
			std::string override_resp;
			{
				std::lock_guard<std::mutex> lk(mu);
				override_resp = raw_response_override;
			}
			if (!override_resp.empty()) {
				(void)send_all(cfd, override_resp.data(), override_resp.size());
				::close(cfd);
				return;
			}
		}

		if (method == "POST" && target == "/v1/logs/config") {
			logs_config_posts.fetch_add(1);
			const std::string resp_b = R"({"status":"ok","warning":""})";
			std::ostringstream oss;
			oss << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
			    << "Content-Length: " << resp_b.size()
			    << "\r\nConnection: close\r\n\r\n"
			    << resp_b;
			std::string s = oss.str();
			(void)send_all(cfd, s.data(), s.size());
			::close(cfd);
			return;
		}
		if (method == "GET" || method == "DELETE") {
			std::string req_path = target;
			std::string query;
			size_t qpos = target.find('?');
			if (qpos != std::string::npos) {
				req_path = target.substr(0u, qpos);
				query    = target.substr(qpos + 1u);
			}
			if (method == "GET" && (req_path == "/v1/status" ||
			                        req_path == "/metrics" || req_path == "/slots")) {
				const int delay = telemetry_delay_ms.load();
				for (int elapsed = 0; elapsed < delay && !stop_flag.load();
				     elapsed += 20) {
					std::this_thread::sleep_for(std::chrono::milliseconds(20));
				}
				if (stop_flag.load()) {
					::close(cfd);
					return;
				}
				std::string ctype = "application/json";
				std::string resp_body;
				if (req_path == "/v1/status") {
					resp_body = "{\"object\":\"list\",\"status\":\"ok\","
					            "\"model\":\"" +
					            model_id + "\",\"slots_total\":4}";
				} else if (req_path == "/metrics") {
					ctype = "text/plain; version=0.0.4; charset=utf-8";
					resp_body = "# TYPE cinder_requests_total counter\n"
						    "cinder_requests_total 7\n";
				} else {
					resp_body =
						"[{\"id\":0,\"state\":\"idle\",\"n_ctx\":4096}]";
				}
				std::ostringstream oss;
				oss << "HTTP/1.1 200 OK\r\n"
				    << "Content-Type: " << ctype << "\r\n"
				    << "Content-Length: " << resp_body.size() << "\r\n"
				    << "Connection: close\r\n\r\n"
				    << resp_body;
				std::string s = oss.str();
				(void)send_all(cfd, s.data(), s.size());
				::close(cfd);
				return;
			}
			constexpr std::string_view kRespPrefix = "/v1/responses/";
			constexpr std::string_view kItemsSuffix = "/input_items";
			if (req_path.rfind(kRespPrefix, 0u) == 0u) {
				std::string rid = req_path.substr(kRespPrefix.size());
				bool is_items = false;
				if (rid.size() > kItemsSuffix.size() &&
				    rid.substr(rid.size() - kItemsSuffix.size()) == kItemsSuffix) {
					rid.resize(rid.size() - kItemsSuffix.size());
					is_items = true;
				}
				std::string found_body;
				bool found = false;
				{
					std::lock_guard<std::mutex> lk(mu);
					auto it = stored_responses.find(rid);
					if (it != stored_responses.end()) {
						found = true;
						found_body = it->second;
						if (method == "DELETE" && !is_items)
							stored_responses.erase(it);
					}
				}
				int st = 200;
				std::string resp_body;
				if (!found) {
					st = 404;
					resp_body =
						"{\"error\":{\"message\":\"Response not found\","
						"\"type\":\"invalid_request_error\","
						"\"code\":\"response_not_found\"}}";
				} else if (method == "DELETE") {
					resp_body = "{\"id\":\"" + rid +
					            "\",\"object\":\"response.deleted\",\"deleted\":true}";
				} else if (is_items) {
					JsonValue list = JsonValue::make_object();
					list["object"] = "list";
					list["target"] = target;
					list["query"]  = query;
					JsonValue arr  = JsonValue::make_array();
					JsonValue itm  = JsonValue::make_object();
					itm["id"]      = "item_1";
					itm["role"]    = "user";
					arr.push_back(std::move(itm));
					list["data"] = std::move(arr);
					resp_body    = json_stringify(list);
				} else {
					resp_body = found_body;
				}
				std::ostringstream oss;
				oss << "HTTP/1.1 " << st << (st == 200 ? " OK\r\n" : " Not Found\r\n")
				    << "Content-Type: application/json\r\n"
				    << "Content-Length: " << resp_body.size() << "\r\n"
				    << "Connection: close\r\n\r\n"
				    << resp_body;
				std::string s = oss.str();
				send_all(cfd, s.data(), s.size());
				::close(cfd);
				return;
			}
		}

		JsonValue parsed;
		(void)json_parse(body, parsed);
		auto bool_field = [&](const char *k) -> bool {
			const JsonValue *v = parsed.find(k);
			return v && v->is_bool() && v->as_bool();
		};
		bool stream    = bool_field("stream");
		bool slow_sse  = bool_field("slow_sse");
		bool slow_hold = bool_field("slow_hold");
		const bool is_responses_req = (target == "/v1/responses");
		const JsonValue *store_v = parsed.find("store");
		const bool store_enabled =
			!(store_v && store_v->is_bool() && !store_v->as_bool()) &&
			!bool_field("mock_forget_store");
		const std::string generated_resp_id =
			is_responses_req ? ("resp-" + model_id + "-" + std::to_string(fake_pid) +
			                    "-" + std::to_string(resp_seq.fetch_add(1)))
			                 : std::string("resp-1");

		if (slow_hold) {
			slow_hold_active.store(true);
			while (!release_slow_hold.load() && !stop_flag.load())
				std::this_thread::sleep_for(std::chrono::milliseconds(10));
			slow_hold_active.store(false);
		}

		const bool is_ollama_stream_path =
			(target == "/api/chat" || target == "/api/generate");
		const JsonValue *stream_v = parsed.find("stream");
		const bool ollama_stream_off =
			stream_v && stream_v->is_bool() && !stream_v->as_bool(true);
		const bool ollama_stream = is_ollama_stream_path && !ollama_stream_off;
		if (ollama_stream) {
			const std::string hdr = "HTTP/1.1 200 OK\r\n"
						"Content-Type: application/x-ndjson\r\n"
						"Transfer-Encoding: chunked\r\n"
						"Connection: close\r\n\r\n";
			if (!send_all(cfd, hdr.data(), hdr.size())) {
				::close(cfd);
				return;
			}
			auto send_chunk = [&](const std::string &payload) -> bool {
				std::ostringstream ch;
				ch << std::hex << payload.size() << "\r\n" << payload << "\r\n";
				std::string s = ch.str();
				return send_all(cfd, s.data(), s.size());
			};
			const std::string c1 = "{\"model\":\"" + model_id +
			                       "\",\"message\":{\"role\":\"assistant\",\"content\":"
			                       "\"hi\"},\"done\":false}\n";
			const std::string c2 = "{\"model\":\"" + model_id +
			                       "\",\"message\":{\"role\":\"assistant\",\"content\":"
			                       "\"\"},\"done\":true,\"done_reason\":\"stop\"}\n";
			(void)send_chunk(c1);
			(void)send_chunk(c2);
			(void)send_all(cfd, "0\r\n\r\n", 5u);
			::close(cfd);
			return;
		}

		if (stream) {
			const std::string hdr =
				"HTTP/1.1 200 OK\r\n"
				"Content-Type: text/event-stream; charset=utf-8\r\n"
				"Cache-Control: no-cache\r\n"
				"Transfer-Encoding: chunked\r\n"
				"Connection: close\r\n\r\n";
			if (!send_all(cfd, hdr.data(), hdr.size())) {
				::close(cfd);
				return;
			}
			auto send_chunk = [&](const std::string &payload) -> bool {
				std::ostringstream ch;
				ch << std::hex << payload.size() << "\r\n" << payload << "\r\n";
				std::string s = ch.str();
				return send_all(cfd, s.data(), s.size());
			};
			if (slow_sse) {
				std::string c1 = "data: {\"id\":\"cmpl-1\",\"model\":\"" + model_id +
						 "\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
				if (!send_chunk(c1)) {
					sse_disconnect_observed.store(true);
					sse_disconnect_ms.store(steady_ms());
					::close(cfd);
					return;
				}
				/* Wait for client disconnect or send periodic probes */
				for (int i = 0; i < 100 && !stop_flag.load(); ++i) {
					pollfd pfd{cfd, POLLIN | POLLHUP | POLLERR, 0};
					int rc = ::poll(&pfd, 1, 20);
					if (rc > 0) {
						char tmp[16];
						ssize_t rn = ::recv(cfd, tmp, sizeof(tmp), MSG_DONTWAIT);
						if (rn == 0 || (rn < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
							sse_disconnect_observed.store(true);
							sse_disconnect_ms.store(steady_ms());
							::close(cfd);
							return;
						}
					}
				}
			} else if (target == "/v1/messages") {
				std::string e1 = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"" +
						 model_id + "\",\"role\":\"assistant\"}}\n\n";
				std::string e2 = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n";
				(void)send_chunk(e1);
				(void)send_chunk(e2);
			} else if (is_responses_req) {
				JsonValue resp_obj = JsonValue::make_object();
				resp_obj["id"]     = generated_resp_id;
				resp_obj["object"] = "response";
				resp_obj["model"]  = model_id;
				resp_obj["status"] = "completed";
				if (store_enabled) {
					std::lock_guard<std::mutex> lk(mu);
					stored_responses[generated_resp_id] = json_stringify(resp_obj);
				}
				std::string e1 =
					"event: response.created\ndata: {\"type\":\"response.created\","
					"\"response\":{\"id\":\"" + generated_resp_id +
					"\",\"object\":\"response\",\"model\":\"" + model_id +
					"\",\"status\":\"in_progress\"}}\n\n";
				std::string e2 =
					"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\","
					"\"delta\":\"hi\"}\n\n";
				std::string e3 =
					"event: response.completed\ndata: {\"type\":\"response.completed\","
					"\"response\":{\"id\":\"" + generated_resp_id +
					"\",\"object\":\"response\",\"model\":\"" + model_id +
					"\",\"status\":\"completed\"}}\n\n";
				(void)send_chunk(e1);
				(void)send_chunk(e2);
				(void)send_chunk(e3);
				(void)send_chunk("data: [DONE]\n\n");
			} else {
				for (int i = 0; i < 3; ++i) {
					std::string c = "data: {\"id\":\"cmpl-" + std::to_string(i) +
							"\",\"model\":\"" + model_id +
							"\",\"choices\":[{\"delta\":{\"content\":\"tok" +
							std::to_string(i) + "\"}}]}\n\n";
					if (!send_chunk(c))
						break;
					std::this_thread::sleep_for(std::chrono::milliseconds(5));
				}
				(void)send_chunk("data: [DONE]\n\n");
			}
			(void)send_all(cfd, "0\r\n\r\n", 5u);
			::close(cfd);
			return;
		}

		if (bool_field("mock_lora_404")) {
			const std::string err_body =
				"{\"error\":{\"message\":\"unknown lora\",\"type\":\"not_found_error\"}}";
			std::ostringstream oss;
			oss << "HTTP/1.1 404 Not Found\r\n"
			    << "Content-Type: application/json\r\n"
			    << "Content-Length: " << err_body.size() << "\r\n"
			    << "Connection: close\r\n\r\n"
			    << err_body;
			std::string s = oss.str();
			send_all(cfd, s.data(), s.size());
			::close(cfd);
			return;
		}

		JsonValue resp_obj = JsonValue::make_object();
		resp_obj["id"]     = generated_resp_id;
		resp_obj["model"]  = model_id;
		resp_obj["echo_path"] = target;
		if (parsed.is_object())
			resp_obj["echo_req"] = parsed;
		std::string resp_body = json_stringify(resp_obj);
		if (is_responses_req && store_enabled) {
			std::lock_guard<std::mutex> lk(mu);
			stored_responses[generated_resp_id] = resp_body;
		}

		std::ostringstream oss;
		oss << "HTTP/1.1 200 OK\r\n"
		    << "Content-Type: application/json\r\n"
		    << "Content-Length: " << resp_body.size() << "\r\n"
		    << "Connection: close\r\n\r\n"
		    << resp_body;
		std::string s = oss.str();
		send_all(cfd, s.data(), s.size());
		::close(cfd);
	}
};

struct MockCluster {
	std::mutex                                         mu;
	std::map<pid_t, std::shared_ptr<MockChildServer>>  children;
	std::map<std::string, pid_t>                       latest_pid_by_model;
	std::map<std::string, uint64_t>                    weight_bytes_by_path;
	pid_t                                              next_pid = 2000;
	std::atomic<int>                                   spawn_count{0};
	std::atomic<int>                                   reap_count{0};

	ChildProcessOps make_ops()
	{
		ChildProcessOps ops;
		ops.probe_hardware = []() {
			HardwareProfile hw;
			hw.host_ram_bytes          = 64ull * kGiB;
			hw.metal_working_set_bytes = 44ull * kGiB;
			hw.hip_available           = true;
			hw.hip_vram_total_bytes    = 32ull * kGiB;
			hw.hip_vram_free_bytes     = 31ull * kGiB;
			hw.hip_dart_pool_bytes     = 2ull * kGiB;
			return hw;
		};
		ops.inspect_model = [this](const std::string &path, KvCacheType, KvCacheType, ModelFootprint &out,
					   std::string *) -> int {
			uint64_t wbytes = 4ull * kGiB;
			{
				std::lock_guard<std::mutex> lk(mu);
				if (auto it = weight_bytes_by_path.find(path); it != weight_bytes_by_path.end())
					wbytes = it->second;
			}
			out.arch                   = ArchKind::Qwen3;
			out.weight_format_label    = "mlx-affine";
			out.n_layers               = 32u;
			out.max_model_context      = 32768u;
			out.total_weight_bytes     = wbytes;
			out.shared_trunk_bytes     = wbytes;
			out.per_layer_bytes.assign(32u, wbytes / 32u);
			out.kv_bytes_per_token     = 65536u;
			out.runtime_overhead_bytes = 512ull * 1024ull * 1024ull;
			return 0;
		};
		ops.spawn_and_wait_ready = [this](const RouterModelConfig &model,
						  const FitPlan &,
						  const std::string &token,
						  uint16_t &out_port,
						  pid_t &out_pid,
						  std::string &err) -> int {
			auto srv = std::make_shared<MockChildServer>();
			srv->expected_token = token;
			srv->model_id       = model.id;
			int rc = srv->start();
			if (rc != 0) {
				err = "mock child start failed";
				return rc;
			}
			std::lock_guard<std::mutex> lk(mu);
			pid_t pid = next_pid++;
			srv->fake_pid = pid;
			children[pid] = srv;
			latest_pid_by_model[model.id] = pid;
			out_port = srv->port;
			out_pid  = pid;
			spawn_count.fetch_add(1);
			return 0;
		};
		ops.stop_and_reap = [this](pid_t pid) {
			std::shared_ptr<MockChildServer> srv;
			{
				std::lock_guard<std::mutex> lk(mu);
				auto it = children.find(pid);
				if (it != children.end()) {
					srv = it->second;
					children.erase(it);
				}
			}
			if (srv)
				srv->stop();
			reap_count.fetch_add(1);
		};
		ops.is_alive = [this](pid_t pid) -> bool {
			std::lock_guard<std::mutex> lk(mu);
			auto it = children.find(pid);
			return it != children.end() && !it->second->refuse_connections.load();
		};
		ops.now_ms = []() { return steady_ms(); };
		return ops;
	}

	std::shared_ptr<MockChildServer> child_for(const std::string &model_id)
	{
		std::lock_guard<std::mutex> lk(mu);
		auto it = latest_pid_by_model.find(model_id);
		if (it == latest_pid_by_model.end())
			return nullptr;
		auto cit = children.find(it->second);
		return cit == children.end() ? nullptr : cit->second;
	}
};

RouterConfig make_base_config(const std::string &metal_path, const std::string &hip_path)
{
	RouterConfig cfg;
	cfg.host                  = "127.0.0.1";
	cfg.port                  = 0u;
	cfg.auto_policy           = AutoPolicy::HipFirst;
	cfg.discover_cache        = false;
	cfg.max_loaded            = 4u;
	cfg.idle_ttl_sec          = 600u;
	cfg.load_wait_timeout_sec = 5u;
	cfg.shutdown_timeout_sec  = 3u;

	RouterModelConfig m_metal;
	m_metal.id         = "helper";
	m_metal.model      = metal_path;
	m_metal.model_path = metal_path;
	m_metal.aliases    = {"small"};
	m_metal.mode_auto  = false;
	m_metal.mode       = FitExecMode::SingleMetal;
	m_metal.pin        = true;
	cfg.models.push_back(m_metal);

	RouterModelConfig m_hip;
	m_hip.id         = "coder";
	m_hip.model      = hip_path;
	m_hip.model_path = hip_path;
	m_hip.aliases    = {"default"};
	m_hip.mode_auto  = false;
	m_hip.mode       = FitExecMode::SingleHip;
	m_hip.pin        = false;

	RouterProfile fast;
	fast.name            = "fast";
	fast.enable_thinking = false;
	fast.temperature     = 0.2;
	fast.system_prompt   = "Be terse.";
	m_hip.profiles.push_back(fast);

	cfg.models.push_back(m_hip);
	return cfg;
}

std::string make_temp_dir(const char *prefix)
{
	std::string tmpl = std::string("/tmp/") + prefix + "-XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	return res ? std::string(res) : std::string();
}

void write_file_str(const std::string &path, const std::string &content)
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc);
	ofs << content;
}

bool test_health_auth_and_cors()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key                 = "secret-router-key";
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"]   = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	CHECK(port != 0u, "bound_port must be nonzero");

	/* /health and /v1/health require no auth */
	auto h1 = http_request(port, "GET", "/health");
	CHECK(h1.status == 200, "/health must return 200 without auth");
	JsonValue hj;
	CHECK(json_parse(h1.body, hj) == 0 && hj["status"].as_string() == "ok" &&
		      hj["mode"].as_string() == "router" &&
		      hj["configured_models"].as_int() == 2 &&
		      hj["loaded_models"].as_int() == 1,
	      "/health JSON fields mismatch (helper pinned = 1 loaded)");

	auto h2 = http_request(port, "GET", "/v1/health");
	CHECK(h2.status == 200, "/v1/health must return 200 without auth");

	/* Protected endpoints reject missing/wrong key */
	auto m_unauth = http_request(port, "GET", "/v1/models");
	CHECK(m_unauth.status == 401, "/v1/models without key must be 401");

	auto m_bad = http_request(port, "GET", "/v1/models", "",
				  {{"Authorization", "Bearer wrong-key"}});
	CHECK(m_bad.status == 401, "/v1/models with wrong key must be 401");

	/* Bearer and X-Api-Key both succeed */
	auto m_bearer = http_request(port, "GET", "/v1/models", "",
				     {{"Authorization", "Bearer secret-router-key"}});
	CHECK(m_bearer.status == 200, "/v1/models with Bearer key must be 200");

	auto m_xkey = http_request(port, "GET", "/v1/models", "",
				   {{"X-Api-Key", "secret-router-key"}});
	CHECK(m_xkey.status == 200, "/v1/models with X-Api-Key must be 200");

	/* Default CORS allows loopback browser origins and rejects external origins */
	auto cors_ok = http_request(port, "OPTIONS", "/v1/models", "",
				    {{"Origin", "http://127.0.0.1:3000"}});
	CHECK(cors_ok.status == 204, "loopback CORS preflight must be 204");
	CHECK(cors_ok.headers["access-control-allow-origin"] == "http://127.0.0.1:3000",
	      "loopback CORS origin echoed");

	auto cors_bad = http_request(port, "GET", "/health", "",
				     {{"Origin", "https://evil.example"}});
	CHECK(cors_bad.status == 403, "external Origin must be rejected with 403 by default");

	srv.stop();
	std::printf("[PASS] test_health_auth_and_cors\n");
	return true;
}

bool test_unix_socket_listener()
{
	char tmpl[] = "/tmp/cinder_rtr_XXXXXX";
	char *dir = ::mkdtemp(tmpl);
	CHECK(dir != nullptr, "mkdtemp");
	const std::string sock_path = std::string(dir) + "/router.sock";
	auto cleanup = [&]() {
		(void)::unlink(sock_path.c_str());
		(void)::rmdir(dir);
	};

	MockCluster cluster;
	RouterServerOptions opts;
	opts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.config.host = "unix:" + sock_path;
	opts.api_key = "unix-router-key";
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"] = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	if (srv.start(&err) != 0) {
		cleanup();
		CHECK(false, ("unix start failed: " + err).c_str());
	}
	if (srv.bound_port() != 0u || srv.bound_unix_path() != sock_path) {
		srv.stop();
		cleanup();
		CHECK(false,
		      "unix listener must report bound_port()==0 and bound_unix_path()==path");
	}
	struct stat st = {};
	if (::lstat(sock_path.c_str(), &st) != 0 || !S_ISSOCK(st.st_mode) ||
	    (st.st_mode & 0777) != 0600) {
		srv.stop();
		cleanup();
		CHECK(false, "unix socket must exist as a 0600 socket");
	}

	auto h = http_request_unix(sock_path, "GET", "/health");
	auto m_unauth = http_request_unix(sock_path, "GET", "/v1/models");
	auto m_ok = http_request_unix(sock_path, "GET", "/v1/models", "",
	                              {{"Authorization", "Bearer unix-router-key"}});
	auto c_unauth = http_request_unix(
		sock_path, "POST", "/v1/chat/completions",
		"{\"model\":\"helper\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
	auto c_ok = http_request_unix(
		sock_path, "POST", "/v1/chat/completions",
		"{\"model\":\"helper\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
		{{"Authorization", "Bearer unix-router-key"}});
	auto wrong_host = http_request_on_fd(connect_unix(sock_path), "evil.example", "GET",
	                                     "/health", "", {});
	srv.stop();

	const bool unlinked = ::lstat(sock_path.c_str(), &st) != 0 && errno == ENOENT;
	cleanup();
	CHECK(h.status == 200, "/health over AF_UNIX must be 200");
	CHECK(m_unauth.status == 401, "/v1/models over AF_UNIX without key must be 401");
	CHECK(m_ok.status == 200, "/v1/models over AF_UNIX with key must be 200");
	JsonValue mj;
	CHECK(json_parse(m_ok.body, mj) == 0 && mj["object"].as_string() == "list",
	      "/v1/models over AF_UNIX must return a model list");
	CHECK(c_unauth.status == 401, "chat over AF_UNIX without key must be 401");
	CHECK(c_ok.status == 200, "chat over AF_UNIX with key must be 200");
	CHECK(wrong_host.status == 403,
	      "non-loopback Host header on a unix listener must be rejected");
	CHECK(unlinked, "stop() must unlink the unix socket");
	CHECK(srv.bound_unix_path().empty(), "bound_unix_path() must be empty after stop()");
	std::printf("[PASS] test_unix_socket_listener\n");
	return true;
}

bool test_models_listing_and_profiles()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"]   = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());

	auto resp = http_request(srv.bound_port(), "GET", "/v1/models");
	CHECK(resp.status == 200, "GET /v1/models must succeed");

	JsonValue doc;
	CHECK(json_parse(resp.body, doc) == 0 && doc["object"].as_string() == "list" && doc["data"].is_array(),
	      "/v1/models must return OpenAI list");

	std::map<std::string, JsonValue> by_id;
	for (const auto &item : doc["data"].as_array()) {
		if (const JsonValue *idv = item.find("id"); idv && idv->is_string())
			by_id[idv->as_string()] = item;
	}

	CHECK(by_id.count("helper") == 1u, "helper present");
	CHECK(by_id.count("small") == 1u, "alias small present");
	CHECK(by_id.count("coder") == 1u, "coder present");
	CHECK(by_id.count("default") == 1u, "alias default present");
	CHECK(by_id.count("coder:fast") == 1u, "profile coder:fast present");
	CHECK(by_id.count("default:fast") == 1u, "profile default:fast present");

	CHECK(by_id["helper"]["loaded"].as_bool() == true, "pinned helper must be loaded");
	CHECK(by_id["helper"]["pinned"].as_bool() == true, "helper pinned=true");
	CHECK(by_id["helper"]["mode"].as_string() == "single-metal", "helper mode");
	CHECK(by_id["helper"]["estimated_metal_bytes"].as_int() > 0, "helper estimated_metal_bytes");

	CHECK(by_id["coder:fast"]["loaded"].as_bool() == false, "coder:fast starts unloaded");
	CHECK(by_id["coder:fast"]["profile_of"].as_string() == "coder", "coder:fast profile_of=coder");

	srv.stop();
	std::printf("[PASS] test_models_listing_and_profiles\n");
	return true;
}

bool test_chat_json_and_sse_streaming_with_profile_overlay()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key                 = "external-secret";
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"]   = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();

	/* 1. Non-streaming OpenAI chat with <model>:<profile> */
	const std::string chat_req =
		"{\"model\":\"coder:fast\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
	auto r1 = http_request(port, "POST", "/v1/chat/completions", chat_req,
			       {{"Authorization", "Bearer external-secret"}});
	CHECK(r1.status == 200, "non-streaming chat must return 200");

	JsonValue r1j;
	CHECK(json_parse(r1.body, r1j) == 0, "non-streaming chat response must be valid JSON");
	CHECK(r1j["model"].as_string() == "coder:fast",
	      "response model must be restored to requested coder:fast");

	auto child = cluster.child_for("coder");
	CHECK(child != nullptr, "coder mock child must exist");
	{
		std::lock_guard<std::mutex> lk(child->mu);
		CHECK(child->last_auth_header == ("Bearer " + child->expected_token),
		      "router must inject child's internal bearer token");
		CHECK(child->last_auth_header != "Bearer external-secret",
		      "router must never forward external API key to child");
		JsonValue fwd;
		CHECK(json_parse(child->last_body, fwd) == 0, "forwarded body is valid JSON");
		CHECK(fwd["model"].as_string() == "coder", "outbound model rewritten to canonical id");
		CHECK(fwd["temperature"].as_double() == 0.2, "profile temperature applied");
		CHECK(fwd["chat_template_kwargs"]["enable_thinking"].as_bool() == false,
		      "profile enable_thinking applied");
		CHECK(fwd["messages"].is_array() && fwd["messages"].as_array().size() == 2u &&
			      fwd["messages"].as_array()[0]["role"].as_string() == "system" &&
			      fwd["messages"].as_array()[0]["content"].as_string() == "Be terse.",
		      "profile system_prompt prepended");
	}

	/* 2. Streaming SSE OpenAI chat with <model>:<profile> */
	const std::string sse_req =
		"{\"model\":\"coder:fast\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
	auto r2 = http_request(port, "POST", "/v1/chat/completions", sse_req,
			       {{"Authorization", "Bearer external-secret"}});
	CHECK(r2.status == 200, "SSE chat must return 200");
	CHECK(r2.headers["content-type"].find("text/event-stream") != std::string::npos,
	      "SSE response must preserve text/event-stream");
	CHECK(r2.body.find("\"model\":\"coder:fast\"") != std::string::npos,
	      "SSE chunks must restore coder:fast");
	CHECK(r2.body.find("\"model\":\"coder\"") == std::string::npos,
	      "SSE chunks must not leak canonical model id when profile requested");
	CHECK(r2.body.find("data: [DONE]") != std::string::npos, "SSE [DONE] preserved");

	/* 3. Streaming Anthropic /v1/messages with <model>:<profile> */
	const std::string anth_req =
		"{\"model\":\"coder:fast\",\"stream\":true,\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
	auto r3 = http_request(port, "POST", "/v1/messages", anth_req,
			       {{"X-Api-Key", "external-secret"}, {"anthropic-version", "2023-06-01"}});
	CHECK(r3.status == 200, "Anthropic SSE /v1/messages must return 200");
	CHECK(r3.body.find("\"model\":\"coder:fast\"") != std::string::npos,
	      "Anthropic message_start SSE must restore coder:fast");
	{
		std::lock_guard<std::mutex> lk(child->mu);
		JsonValue fwd;
		CHECK(json_parse(child->last_body, fwd) == 0, "Anthropic forwarded body valid JSON");
		CHECK(fwd["thinking"]["type"].as_string() == "disabled",
		      "Anthropic thinking disabled from profile");
		CHECK(fwd["system"].as_string() == "Be terse.", "Anthropic system_prompt set");
	}

	srv.stop();
	std::printf("[PASS] test_chat_json_and_sse_streaming_with_profile_overlay\n");
	return true;
}

bool test_error_envelopes()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();

	/* Unknown model on Anthropic /v1/messages -> Anthropic envelope */
	auto a1 = http_request(port, "POST", "/v1/messages",
			       "{\"model\":\"no-such-model\",\"messages\":[]}");
	CHECK(a1.status == 404, "unknown model on /v1/messages -> 404");
	JsonValue a1j;
	CHECK(json_parse(a1.body, a1j) == 0 && a1j["type"].as_string() == "error" &&
		      a1j["error"]["type"].as_string() == "not_found_error",
	      "Anthropic error envelope mismatch");

	/* Unknown model on OpenAI /v1/chat/completions -> OpenAI envelope */
	auto o1 = http_request(port, "POST", "/v1/chat/completions",
			       "{\"model\":\"no-such-model\",\"messages\":[]}");
	CHECK(o1.status == 404, "unknown model on /v1/chat/completions -> 404");
	JsonValue o1j;
	CHECK(json_parse(o1.body, o1j) == 0 && o1j["error"]["type"].as_string() == "invalid_request_error" &&
		      o1j["error"]["code"].as_string() == "model_not_found",
	      "OpenAI error envelope mismatch");

	/* Missing model -> 400 model_required */
	auto o2 = http_request(port, "POST", "/v1/chat/completions", "{\"messages\":[]}");
	CHECK(o2.status == 400, "missing model -> 400");
	JsonValue o2j;
	CHECK(json_parse(o2.body, o2j) == 0 && o2j["error"]["code"].as_string() == "model_required",
	      "missing model code must be model_required");

	srv.stop();
	std::printf("[PASS] test_error_envelopes\n");
	return true;
}

bool test_client_disconnect_cancels_upstream_sse()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());

	int fd = connect_loopback(srv.bound_port());
	CHECK(fd >= 0, "connect failed");

	const std::string body = "{\"model\":\"coder\",\"stream\":true,\"slow_sse\":true}";
	std::ostringstream req;
	req << "POST /v1/chat/completions HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << srv.bound_port() << "\r\n"
	    << "Content-Type: application/json\r\n"
	    << "Content-Length: " << body.size() << "\r\n"
	    << "Connection: close\r\n\r\n"
	    << body;
	std::string s = req.str();
	CHECK(send_all(fd, s.data(), s.size()), "send slow_sse request");

	/* Read until the first SSE data chunk arrives */
	std::string acc;
	char buf[1024];
	const int64_t deadline = steady_ms() + 3000;
	while (steady_ms() < deadline && acc.find("\"hi\"") == std::string::npos) {
		pollfd pfd{fd, POLLIN, 0};
		if (::poll(&pfd, 1, 50) > 0) {
			ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			acc.append(buf, static_cast<size_t>(n));
		}
	}
	CHECK(acc.find("\"hi\"") != std::string::npos, "first SSE chunk received before disconnect");

	/* Disconnect client abruptly */
	const int64_t closed_at = steady_ms();
	::close(fd);

	auto child = cluster.child_for("coder");
	CHECK(child != nullptr, "coder child exists");

	/* Wait up to 250ms for child to detect disconnect and active_requests to return to 0 */
	bool disconnected_fast = false;
	bool active_zero       = false;
	for (int i = 0; i < 30; ++i) {
		if (child->sse_disconnect_observed.load() &&
		    (child->sse_disconnect_ms.load() - closed_at) <= 250) {
			disconnected_fast = true;
		}
		auto snap = srv.pool_snapshot();
		for (const auto &sl : snap.slots) {
			if (sl.id == "coder" && sl.active_requests == 0u)
				active_zero = true;
		}
		if (disconnected_fast && active_zero)
			break;
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	CHECK(disconnected_fast, "upstream mock child must see disconnect within 250 ms");
	CHECK(active_zero, "active_requests must drop back to 0 within 250 ms");

	srv.stop();
	std::printf("[PASS] test_client_disconnect_cancels_upstream_sse\n");
	return true;
}

bool test_lifecycle_endpoints_and_metrics()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key                 = "k123";
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {{"Authorization", "Bearer k123"}};

	/* Eager load coder */
	auto load_r = http_request(port, "POST", "/v1/models/load", "{\"model\":\"coder\"}", auth);
	CHECK(load_r.status == 200, "POST /v1/models/load must return 200");
	JsonValue load_j;
	CHECK(json_parse(load_r.body, load_j) == 0 && load_j["status"].as_string() == "ready" &&
		      load_j["plan"]["mode"].as_string() == "single-hip",
	      "load response must report ready + FitPlan");

	/* GET /v1/status */
	auto st_r = http_request(port, "GET", "/v1/status", "", auth);
	CHECK(st_r.status == 200, "GET /v1/status must return 200");
	JsonValue st_j;
	CHECK(json_parse(st_r.body, st_j) == 0 && st_j["hardware"]["hip_available"].as_bool() &&
		      st_j["hardware"]["loaded_count"].as_int() == 2 &&
		      st_j["models"].is_array() && st_j["models"].as_array().size() == 2u,
	      "/v1/status hardware and models mismatch");

	/* GET /metrics */
	auto met_r = http_request(port, "GET", "/metrics", "", auth);
	CHECK(met_r.status == 200, "GET /metrics must return 200");
	CHECK(met_r.body.find("cinder_router_loaded_models 2") != std::string::npos,
	      "metrics loaded_models");
	CHECK(met_r.body.find("cinder_router_reserved_bytes{device=\"metal\"}") != std::string::npos,
	      "metrics metal reserved");
	CHECK(met_r.body.find("cinder_router_reserved_bytes{device=\"hip\"}") != std::string::npos,
	      "metrics hip reserved");
	CHECK(met_r.body.find("cinder_router_cold_loads_total") != std::string::npos,
	      "metrics cold_loads_total");

	/* POST /v1/memory/release on hip releases coder, keeps pinned helper */
	auto rel_r = http_request(port, "POST", "/v1/memory/release",
				  "{\"device\":\"hip\",\"include_pinned\":false}", auth);
	CHECK(rel_r.status == 200, "POST /v1/memory/release must return 200");
	JsonValue rel_j;
	CHECK(json_parse(rel_r.body, rel_j) == 0 && rel_j["released"].is_array() &&
		      rel_j["released"].as_array().size() == 1u &&
		      rel_j["released"].as_array()[0].as_string() == "coder",
	      "memory release on hip must release coder");

	/* Reload coder, then hold a slow request and verify unload returns 409 */
	CHECK(http_request(port, "POST", "/v1/models/load", "{\"model\":\"coder\"}", auth).status == 200,
	      "reload coder");
	auto child = cluster.child_for("coder");
	CHECK(child != nullptr, "coder child exists");

	std::thread slow_req([&]() {
		(void)http_request(port, "POST", "/v1/chat/completions",
				   "{\"model\":\"coder\",\"slow_hold\":true}", auth);
	});
	struct JoinGuard {
		std::atomic<bool> &rel;
		std::thread       &t;
		~JoinGuard() { rel.store(true); if (t.joinable()) t.join(); }
	} slow_guard{child->release_slow_hold, slow_req};
	for (int i = 0; i < 100 && !child->slow_hold_active.load(); ++i)
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	CHECK(child->slow_hold_active.load(), "slow request active");

	auto unl_busy = http_request(port, "POST", "/v1/models/unload",
				     "{\"model\":\"coder\",\"force\":false}", auth);
	CHECK(unl_busy.status == 409, "unload while busy must return 409");

	child->release_slow_hold.store(true);
	slow_req.join();
	auto unl_ok = http_request(port, "POST", "/v1/models/unload",
				   "{\"model\":\"coder\",\"force\":false}", auth);
	CHECK(unl_ok.status == 200, "unload when idle must return 200");

	srv.stop();
	std::printf("[PASS] test_lifecycle_endpoints_and_metrics\n");
	return true;
}

bool test_reload_config_atomic()
{
	const std::string dir = make_temp_dir("cinder-router-reload");
	CHECK(!dir.empty(), "mkdtemp failed");
	const std::string fake_model = dir + "/model.gguf";
	write_file_str(fake_model, "GGUF");
	const std::string toml_path = dir + "/router.toml";
	write_file_str(toml_path,
		       "[router]\n"
		       "discover_cache = false\n"
		       "\n"
		       "[[models]]\n"
		       "id = \"coder\"\n"
		       "model = \"" + fake_model + "\"\n"
		       "mode = \"single-hip\"\n"
		       "\n"
		       "[models.profiles.fast]\n"
		       "enable_thinking = false\n");

	RouterConfig cfg;
	std::string err;
	CHECK(load_router_config(toml_path, dir, false, cfg, &err) == 0,
	      ("load_router_config failed: " + err).c_str());
	cfg.port = 0u;

	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = cfg;
	opts.enable_daemon_telemetry = false;
	RouterCliOverrides ov;
	ov.auto_policy = AutoPolicy::MetalFirst;
	ov.max_loaded  = 7u;
	opts.cli_overrides = ov;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();

	/* Load coder once */
	CHECK(http_request(port, "POST", "/v1/chat/completions",
			   "{\"model\":\"coder:fast\",\"messages\":[]}").status == 200,
	      "initial coder:fast request succeeds");
	const int spawns_before = cluster.spawn_count.load();

	/* Corrupt router.toml -> reload must fail and keep old config */
	write_file_str(toml_path, "[[models]]\nunknown_bad_key = 123\n");
	CHECK(srv.reload_config(&err) != 0, "invalid TOML reload must fail");
	CHECK(!err.empty(), "reload error must be populated");

	auto r_after_bad = http_request(port, "POST", "/v1/chat/completions",
					"{\"model\":\"coder:fast\",\"messages\":[]}");
	CHECK(r_after_bad.status == 200, "old config remains active after failed reload");

	/* Valid TOML adding profile 'deep' -> reload succeeds without restarting child */
	write_file_str(toml_path,
		       "[router]\n"
		       "discover_cache = false\n"
		       "\n"
		       "[[models]]\n"
		       "id = \"coder\"\n"
		       "model = \"" + fake_model + "\"\n"
		       "mode = \"single-hip\"\n"
		       "\n"
		       "[models.profiles.fast]\n"
		       "enable_thinking = false\n"
		       "\n"
		       "[models.profiles.deep]\n"
		       "enable_thinking = true\n"
		       "temperature = 0.7\n");
	/* Reload via HTTP POST /v1/router/reload and verify CLI overrides (auto_policy/max_loaded) survive */
	auto r_reload = http_request(port, "POST", "/v1/router/reload", "");
	CHECK(r_reload.status == 200, "POST /v1/router/reload must return 200");
	auto st_after = http_request(port, "GET", "/v1/status");
	JsonValue st_j;
	CHECK(st_after.status == 200 && json_parse(st_after.body, st_j) == 0 &&
		      st_j["auto_policy"].as_string() == "metal-first" &&
		      st_j["hardware"]["max_loaded"].as_int(0) == 7,
	      "CLI overrides must survive POST /v1/router/reload");

	auto r_deep = http_request(port, "POST", "/v1/chat/completions",
				   "{\"model\":\"coder:deep\",\"messages\":[]}");
	CHECK(r_deep.status == 200, "new profile coder:deep routes after reload");
	CHECK(cluster.spawn_count.load() == spawns_before,
	      "valid reload must not restart running child");
	srv.stop();
	::unlink(toml_path.c_str());
	::unlink(fake_model.c_str());
	::rmdir(dir.c_str());
	std::printf("[PASS] test_reload_config_atomic\n");
	return true;
}

bool test_child_crash_recovery_and_shutdown_reaping()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();

	/* Warm coder */
	CHECK(http_request(port, "POST", "/v1/chat/completions",
			   "{\"model\":\"coder\",\"messages\":[]}").status == 200,
	      "initial coder request succeeds");
	auto crashed_child = cluster.child_for("coder");
	CHECK(crashed_child != nullptr, "coder child running");
	const pid_t first_pid = crashed_child->fake_pid;

	/* Simulate child crashing mid-request before sending response headers */
	crashed_child->crash_pre_headers.store(true);
	/* Next request hits crashed child -> 502 model_server_failed, slot cleared */
	auto r_fail = http_request(port, "POST", "/v1/chat/completions",
				   "{\"model\":\"coder\",\"messages\":[]}");
	CHECK(r_fail.status == 502, "crashed child must return 502");
	JsonValue fj;
	CHECK(json_parse(r_fail.body, fj) == 0 && fj["error"]["code"].as_string() == "model_server_failed",
	      "502 error code must be model_server_failed");

	/* Subsequent request respawns fresh child cleanly */
	auto r_ok = http_request(port, "POST", "/v1/chat/completions",
				 "{\"model\":\"coder\",\"messages\":[]}");
	CHECK(r_ok.status == 200, "request after crash must respawn child and succeed");
	auto new_child = cluster.child_for("coder");
	CHECK(new_child != nullptr && new_child->fake_pid != first_pid,
	      "respawned child must have a new PID");

	/* Verify stop() reaps every running child (helper + coder) */
	const int reaps_before_stop = cluster.reap_count.load();
	srv.stop();
	CHECK(cluster.reap_count.load() >= reaps_before_stop + 2,
	      "stop() must stop_and_reap every running child");

	std::printf("[PASS] test_child_crash_recovery_and_shutdown_reaping\n");
	return true;
}

bool test_router_cli_arg_parsing()
{
	RouterCliOverrides ov;
	std::string err;
	int rc = parse_router_cli_args(
		{"--router", "--router-config", "/tmp/r.toml", "--host", "0.0.0.0", "--port", "19090",
		 "--auto-policy", "metal-first", "--max-loaded", "3", "--idle-ttl", "15m",
		 "--load-wait-timeout", "90s", "--shutdown-timeout", "20s", "--max-connections", "32",
		 "--api-key", "abc", "--cors-origin", "*", "--no-discover-cache", "--auto-pull"},
		ov, err);
	CHECK(rc == 0, ("parse_router_cli_args failed: " + err).c_str());
	CHECK(ov.config_path == "/tmp/r.toml", "config_path");
	CHECK(ov.host.has_value() && *ov.host == "0.0.0.0", "host");
	CHECK(ov.port.has_value() && *ov.port == 19090u, "port");
	CHECK(ov.auto_policy.has_value() && *ov.auto_policy == AutoPolicy::MetalFirst, "auto_policy");
	CHECK(ov.max_loaded.has_value() && *ov.max_loaded == 3u, "max_loaded");
	CHECK(ov.idle_ttl_sec.has_value() && *ov.idle_ttl_sec == 900u, "idle_ttl");
	CHECK(ov.load_wait_timeout_sec.has_value() && *ov.load_wait_timeout_sec == 90u, "load_wait");
	CHECK(ov.shutdown_timeout_sec.has_value() && *ov.shutdown_timeout_sec == 20u, "shutdown");
	CHECK(ov.max_connections.has_value() && *ov.max_connections == 32u, "max_connections");
	CHECK(ov.api_key.has_value() && *ov.api_key == "abc", "api_key");
	CHECK(ov.cors_origin.has_value() && *ov.cors_origin == "*", "cors_origin");
	CHECK(ov.no_discover_cache, "no_discover_cache");
	CHECK(ov.allow_auto_pull, "allow_auto_pull");

	RouterCliOverrides bad;
	CHECK(parse_router_cli_args({"--router", "--bogus-flag"}, bad, err) != 0,
	      "unknown flag must fail");
	std::printf("[PASS] test_router_cli_arg_parsing\n");
	return true;
}

bool test_service_install_router_plist()
{
	ServiceInstallConfig cfg;
	std::string err;
	int rc = parse_service_install_args(
		{"--router", "--router-config", "/tmp/router.toml", "--port", "18090", "--", "--max-loaded", "2"},
		cfg, err);
	CHECK(rc == 0, ("parse_service_install_args --router failed: " + err).c_str());
	CHECK(cfg.router_mode, "router_mode must be true");
	CHECK(cfg.router_config_path == "/tmp/router.toml", "router_config_path must match");
	CHECK(cfg.listen_port == 18090u, "listen_port must be 18090");
	CHECK(cfg.extra_server_args.size() == 2u && cfg.extra_server_args[0] == "--max-loaded",
	      "extra_server_args preserved");

	InstallPaths paths;
	paths.bin_dir = "/opt/cinder/bin";
	paths.libexec_dir = "/opt/cinder/libexec";
	paths.exe_path = "/opt/cinder/bin/cinder";

	std::string plist = render_cinder_serve_plist(paths, cfg, "/tmp/cinder-logs");
	CHECK(plist.find("<string>/opt/cinder/bin/cinder</string>") != std::string::npos,
	      "router plist must invoke bin/cinder");
	CHECK(plist.find("<string>serve</string>") != std::string::npos,
	      "router plist must pass serve subcommand");
	CHECK(plist.find("<string>--router</string>") != std::string::npos,
	      "router plist must pass --router");
	CHECK(plist.find("<string>--router-config</string>\n\t\t<string>/tmp/router.toml</string>") != std::string::npos,
	      "router plist must pass --router-config path");
	CHECK(plist.find("<string>--port</string>\n\t\t<string>18090</string>") != std::string::npos,
	      "router plist must pass --port");
	CHECK(plist.find("<string>--max-loaded</string>") != std::string::npos,
	      "router plist must forward extra args");

	ServiceInstallConfig cfg_eq;
	rc = parse_service_install_args({"--router-config=/tmp/r2.toml"}, cfg_eq, err);
	CHECK(rc == 0 && cfg_eq.router_mode && cfg_eq.router_config_path == "/tmp/r2.toml",
	      "--router-config=PATH must imply --router");
	std::string plist_toml = render_cinder_serve_plist(paths, cfg_eq, "/tmp/cinder-logs");
	CHECK(plist_toml.find("<string>--host</string>") == std::string::npos &&
	      plist_toml.find("<string>--port</string>") == std::string::npos,
	      "router plist with --router-config must not override TOML host/port unless explicitly set");

	ServiceInstallConfig cfg_conflict;
	rc = parse_service_install_args({"--router", "--model", "/tmp/m.gguf"}, cfg_conflict, err);
	CHECK(rc != 0, "--router and --model must be mutually exclusive");

	ServiceInstallConfig cfg_default_router;
	rc = parse_service_install_args({"--router"}, cfg_default_router, err);
	CHECK(rc == 0 && cfg_default_router.router_mode, "--router without --router-config must succeed");
	std::string plist_default = render_cinder_serve_plist(paths, cfg_default_router, "/tmp/cinder-logs");
	CHECK(plist_default.find("<string>--host</string>") == std::string::npos &&
	      plist_default.find("<string>--port</string>") == std::string::npos,
	      "default --router plist must not override default router.toml host/port");

	ServiceInstallConfig cfg_dock_noport;
	rc = parse_service_install_args({"--router", "--dock-host", "http://dock.local"}, cfg_dock_noport, err);
	CHECK(rc != 0, "--router with --dock-host must require explicit --port");

	ServiceInstallConfig cfg_mode_conflict;
	rc = parse_service_install_args({"--router", "--mode", "single-metal"}, cfg_mode_conflict, err);
	CHECK(rc != 0, "--router and --mode must be mutually exclusive");

	std::printf("[PASS] test_service_install_router_plist\n");
	return true;
}

int raw_http_status(uint16_t port, const std::string &raw_req)
{
	int fd = connect_loopback(port);
	if (fd < 0)
		return -1;
	struct timeval tv{};
	tv.tv_sec = 5;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)send_all(fd, raw_req.data(), raw_req.size());
	std::string out;
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n > 0)
			out.append(buf, static_cast<size_t>(n));
		else if (n < 0 && errno == EINTR)
			continue;
		else
			break;
	}
	::close(fd);
	size_t sp1 = out.find(' ');
	if (sp1 == std::string::npos)
		return -1;
	return std::atoi(out.c_str() + sp1 + 1u);
}

bool test_round1_security_and_hardening()
{
	MockCluster cluster;
	RouterServerOptions sopts;
	sopts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	sopts.api_key                 = "secret";
	sopts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, sopts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();

	/* B1: negative chunk size wraparound must return 400 immediately, never spin */
	{
		const std::string raw_req =
			"POST /v1/chat/completions HTTP/1.1\r\n"
			"Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
			"Transfer-Encoding: chunked\r\n"
			"Connection: close\r\n\r\n"
			"6\r\nAAAAAA\r\n-6\r\n";
		CHECK(raw_http_status(port, raw_req) == 400, "negative chunk size must return 400 immediately");
	}

	/* M7: non-loopback Host on loopback listener returns 403 */
	{
		CHECK(raw_http_status(port,
			"GET /health HTTP/1.1\r\n"
			"Host: evil.example:18080\r\n"
			"Connection: close\r\n\r\n") == 403,
		      "non-loopback Host must return 403");
	}

	/* M7: duplicate Host header returns 400 */
	{
		CHECK(raw_http_status(port,
			"GET /health HTTP/1.1\r\n"
			"Host: 127.0.0.1\r\n"
			"Host: 127.0.0.1\r\n"
			"Connection: close\r\n\r\n") == 400,
		      "duplicate Host header must return 400");
	}

	/* M7: cross-site browser POST without explicit CORS opt-in returns 403 */
	{
		auto r = http_request(port, "POST", "/v1/models/load", "{\"model\":\"coder\"}",
				      {{"Authorization", "Bearer secret"}, {"Sec-Fetch-Site", "cross-site"}});
		CHECK(r.status == 403, "cross-site POST must return 403");
	}

	/* M2: >128 MiB Content-Length returns 413 without touching any child */
	{
		CHECK(raw_http_status(port, "POST /v1/chat/completions HTTP/1.1\r\n"
		                            "Host: 127.0.0.1\r\n"
		                            "Authorization: Bearer secret\r\n"
		                            "Content-Length: 140000000\r\n"
		                            "Connection: close\r\n\r\n") == 413,
		      ">128 MiB request must return 413");
	}

	/* M5: alias/profile rewriting preserves JSON key order (z_last stays before a_first) */
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
				      "{\"model\":\"default:fast\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
				      "\"response_format\":{\"z_last\":1,\"a_first\":2}}",
				      {{"Authorization", "Bearer secret"}});
		CHECK(r.status == 200, "key-order profile request must succeed");
		auto child = cluster.child_for("coder");
		CHECK(child != nullptr, "coder child spawned");
		const size_t pos_z = child->last_body.find("\"z_last\"");
		const size_t pos_a = child->last_body.find("\"a_first\"");
		CHECK(pos_z != std::string::npos && pos_a != std::string::npos && pos_z < pos_a,
		      "JSON key order must be preserved across profile/alias rewrite");
	}

	/* m1: /v1/responses profile overlay maps enable_thinking=false -> reasoning.effort="none" and instructions */
	{
		auto r = http_request(port, "POST", "/v1/responses",
				      "{\"model\":\"default:fast\",\"input\":\"hello\"}",
				      {{"Authorization", "Bearer secret"}});
		CHECK(r.status == 200, "/v1/responses profile request must succeed");
		auto child = cluster.child_for("coder");
		CHECK(child != nullptr, "coder child spawned");
		JsonValue fwd;
		CHECK(json_parse(child->last_body, fwd) == 0 && fwd.is_object(), "forwarded responses JSON valid");
		CHECK(fwd["model"].as_string() == "coder", "canonical model rewritten on /v1/responses");
		CHECK(fwd["instructions"].as_string() == "Be terse.", "system_prompt applied to instructions");
		CHECK(fwd["reasoning"].is_object() && fwd["reasoning"]["effort"].as_string() == "none",
		      "enable_thinking=false applied to reasoning.effort=none");
	}

	/* M8: POST /v1/router/reload requires auth and succeeds cleanly */
	{
		CHECK(http_request(port, "POST", "/v1/router/reload", "").status == 401,
		      "POST /v1/router/reload without auth must return 401");
	}

	/* CLI nit: --flag= with empty value must fail instead of consuming next arg */
	{
		RouterCliOverrides ov;
		std::string perr;
		CHECK(parse_router_cli_args({"--router", "--host=", "--port", "18080"}, ov, perr) != 0,
		      "--host= empty value must be rejected");
	}

	srv.stop();
	std::printf("[PASS] test_round1_security_and_hardening\n");
	return true;
}

bool test_extended_routes_ollama_and_profiles()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key = "router-key";
	opts.enable_daemon_telemetry = false;

	/* Add a profile with extended samplers and thinking controls onto coder. */
	RouterProfile precise;
	precise.name = "precise";
	precise.min_p = 0.05;
	precise.typical_p = 0.95;
	precise.repeat_penalty = 1.15;
	precise.repeat_last_n = 128;
	precise.thinking_token_budget = 512;
	precise.reasoning_effort = "low";
	precise.max_tokens = 200u;
	precise.system_prompt = "Stay exact.";
	opts.config.models[1].profiles.push_back(precise);
	opts.config.models[1].lora_names = {"peft"};

	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"] = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer router-key"}};

	/* 1. Enriched GET /v1/models exposes max_model_len, aliases, profiles, and LoRAs with parent+lora */
	{
		auto r = http_request(port, "GET", "/v1/models", "", auth);
		CHECK(r.status == 200, "GET /v1/models must return 200");
		JsonValue doc;
		CHECK(json_parse(r.body, doc) == 0 && doc["data"].is_array(),
		      "/v1/models JSON valid");
		bool saw_coder = false;
		bool saw_coder_peft = false;
		bool saw_alias_peft = false;
		for (auto &it : doc["data"].as_array()) {
			const std::string id = it["id"].as_string();
			if (id == "coder") {
				saw_coder = true;
				CHECK(it.find("max_model_len") != nullptr,
				      "coder must have max_model_len");
				CHECK(it.find("aliases") && it["aliases"].is_array() &&
				              it["aliases"].as_array().size() == 1u,
				      "coder must list aliases");
				CHECK(it.find("profiles") && it["profiles"].is_array() &&
				              it["profiles"].as_array().size() == 2u,
				      "coder must list profiles");
				CHECK(it.find("loras") && it["loras"].is_array() &&
				              it["loras"].as_array().size() == 1u,
				      "coder must list loras");
			} else if (id == "coder:peft" || id == "default:peft") {
				if (id == "coder:peft")
					saw_coder_peft = true;
				else
					saw_alias_peft = true;
				CHECK(it.find("profile_of") == nullptr,
				      "LoRA model entry must not set profile_of");
				CHECK(it.find("parent") && it["parent"].as_string() == "coder",
				      "LoRA model entry must set parent=coder");
				CHECK(it.find("lora") && it["lora"].as_string() == "peft",
				      "LoRA model entry must set lora=peft");
			}
		}
		CHECK(saw_coder && saw_coder_peft && saw_alias_peft,
		      "coder, coder:peft, and default:peft must appear in /v1/models");
	}

	/* 2. Ollama native endpoints: /api/version, /api/tags (no wake), /api/ps (only loaded) */
	{
		auto unauth = http_request(port, "GET", "/api/tags");
		CHECK(unauth.status == 401, "GET /api/tags without auth must return 401");
		JsonValue uj;
		CHECK(json_parse(unauth.body, uj) == 0 && uj.find("error") &&
		              uj["error"].is_string(),
		      "Ollama 401 must use flat {\"error\": ...} envelope");

		auto ver = http_request(port, "GET", "/api/version", "", auth);
		CHECK(ver.status == 200, "GET /api/version must return 200");
		JsonValue vj;
		CHECK(json_parse(ver.body, vj) == 0 && vj.find("version") &&
		              vj["version"].is_string() && !vj["version"].as_string().empty(),
		      "GET /api/version must return non-empty version string");

		auto tags = http_request(port, "GET", "/api/tags", "", auth);
		CHECK(tags.status == 200, "GET /api/tags must return 200");
		JsonValue tj;
		CHECK(json_parse(tags.body, tj) == 0 && tj["models"].is_array(),
		      "/api/tags models array");
		bool saw_helper = false, saw_coder_precise = false, saw_coder_peft = false,
		     saw_alias_peft = false;
		for (auto &m : tj["models"].as_array()) {
			const std::string nm = m["name"].as_string();
			if (nm == "helper")
				saw_helper = true;
			if (nm == "coder:precise")
				saw_coder_precise = true;
			if (nm == "coder:peft") {
				saw_coder_peft = true;
				CHECK(m.find("profile_of") == nullptr,
				      "/api/tags LoRA entry must not set profile_of");
			}
			if (nm == "default:peft") {
				saw_alias_peft = true;
				CHECK(m.find("profile_of") == nullptr,
				      "/api/tags alias LoRA entry must not set profile_of");
			}
		}
		CHECK(saw_helper && saw_coder_precise && saw_coder_peft && saw_alias_peft,
		      "/api/tags must include configured models, profiles, and LoRA tags");
		CHECK(cluster.child_for("coder") == nullptr,
		      "GET /api/tags must not wake dormant children");

		/* Embeddings / rerank / /api/embed reject explicit LoRA selection with 400 before spawning */
		auto emb_bad = http_request(port, "POST", "/v1/embeddings",
		                            R"({"model":"coder:peft","input":"hello"})", auth);
		CHECK(emb_bad.status == 400, "/v1/embeddings with <model>:<lora> must return 400");
		auto rrk_bad = http_request(
			port, "POST", "/v1/rerank",
			R"({"model":"coder","lora":"peft","query":"q","documents":["a"]})", auth);
		CHECK(rrk_bad.status == 400, "/v1/rerank with lora field must return 400");
		auto oemb_bad = http_request(port, "POST", "/api/embed",
		                             R"({"model":"coder:peft","input":"hello"})", auth);
		CHECK(oemb_bad.status == 400, "/api/embed with <model>:<lora> must return 400");
		CHECK(cluster.child_for("coder") == nullptr,
		      "rejected LoRA embedding/rerank requests must not wake coder");

		auto ps = http_request(port, "GET", "/api/ps", "", auth);
		CHECK(ps.status == 200, "GET /api/ps must return 200");
		JsonValue pj;
		CHECK(json_parse(ps.body, pj) == 0 && pj["models"].is_array() &&
		              pj["models"].as_array().size() == 1u,
		      "GET /api/ps must report only the 1 pinned loaded child");
		JsonValue &pm = pj["models"].as_array()[0];
		CHECK(pm["name"].as_string() == "helper", "ps entry name must be helper");
		CHECK(pm["size_vram"].as_int() > 0, "ps entry must report positive size_vram");
		CHECK(pm["context_length"].as_int() > 0, "ps entry must report context_length");
		CHECK(pm["mode"].as_string() == "single-metal", "ps entry must report device mode");
	}

	/* 3. POST /v1/messages/count_tokens: Anthropic error envelope + profile overlay */
	{
		auto bad = http_request(port, "POST", "/v1/messages/count_tokens",
		                        "{\"model\":\"missing\",\"messages\":[{\"role\":\"user\","
		                        "\"content\":\"hi\"}]}",
		                        auth);
		CHECK(bad.status == 404, "unknown model on count_tokens must return 404");
		JsonValue bj;
		CHECK(json_parse(bad.body, bj) == 0 && bj["type"].as_string() == "error" &&
		              bj["error"]["type"].as_string() == "not_found_error",
		      "count_tokens must return Anthropic error envelope");

		auto ok = http_request(port, "POST", "/v1/messages/count_tokens",
		                       "{\"model\":\"coder:precise\",\"messages\":[{\"role\":"
		                       "\"user\",\"content\":\"hi\"}]}",
		                       auth);
		CHECK(ok.status == 200, "count_tokens with profile must return 200");
		auto child = cluster.child_for("coder");
		CHECK(child != nullptr, "coder child spawned");
		JsonValue fwd;
		CHECK(json_parse(child->last_body, fwd) == 0, "forwarded count_tokens JSON valid");
		CHECK(fwd["model"].as_string() == "coder",
		      "count_tokens canonical model rewritten");
		CHECK(fwd["system"].as_string() == "Stay exact.",
		      "count_tokens system prompt overlaid");
		CHECK(fwd["thinking"]["type"].as_string() == "enabled" &&
		              fwd["thinking"]["budget_tokens"].as_int() == 512,
		      "count_tokens thinking budget overlaid");
	}

	/* 4. POST /tokenize & /detokenize: explicit model vs omitted model fallback */
	{
		/* Both helper and coder are now loaded -> omitting model must fail 400. */
		auto ambig =
			http_request(port, "POST", "/tokenize", "{\"content\":\"hello\"}", auth);
		CHECK(ambig.status == 400, "omitted model with 2 loaded models must return 400");

		/* Explicit model routes cleanly. */
		auto tok = http_request(port, "POST", "/tokenize",
		                        "{\"model\":\"default\",\"content\":\"hello\"}", auth);
		CHECK(tok.status == 200, "/tokenize with alias must return 200");
		auto child = cluster.child_for("coder");
		CHECK(child->last_path == "/tokenize", "child received /tokenize");

		auto detok = http_request(port, "POST", "/detokenize",
		                          "{\"model\":\"small\",\"tokens\":[1,2,3]}", auth);
		CHECK(detok.status == 200, "/detokenize with alias must return 200");
		auto helper = cluster.child_for("helper");
		CHECK(helper->last_path == "/detokenize", "helper child received /detokenize");

		/* Unload coder so exactly 1 model (helper) is loaded -> omitted model routes to helper. */
		auto unl = http_request(port, "POST", "/v1/models/unload", "{\"model\":\"coder\"}",
		                        auth);
		CHECK(unl.status == 200, "unload coder succeeds");
		auto tok_default =
			http_request(port, "POST", "/tokenize", "{\"content\":\"solo\"}", auth);
		CHECK(tok_default.status == 200,
		      "/tokenize with omitted model routes to sole loaded child");
		CHECK(helper->last_path == "/tokenize", "sole loaded helper received /tokenize");
	}

	/* 5. Ollama forwarded routes: /api/chat (NDJSON + profile), /api/generate, /api/embed, /api/embeddings, /api/show */
	{
		/* Ollama 400/404 error envelope */
		auto no_model = http_request(port, "POST", "/api/chat", "{\"messages\":[]}", auth);
		CHECK(no_model.status == 400, "missing model on /api/chat must return 400");
		JsonValue nmj;
		CHECK(json_parse(no_model.body, nmj) == 0 && nmj.find("error") &&
		              nmj["error"].is_string(),
		      "Ollama 400 uses flat {\"error\": ...}");

		auto missing = http_request(
			port, "POST", "/api/generate",
			"{\"model\":\"ghost\",\"prompt\":\"hi\",\"stream\":false}", auth);
		CHECK(missing.status == 404, "unknown model on /api/generate must return 404");
		JsonValue mj;
		CHECK(json_parse(missing.body, mj) == 0 && mj.find("error") &&
		              mj["error"].is_string(),
		      "Ollama 404 uses flat {\"error\": ...}");

		/* Streaming NDJSON /api/chat with <model>:<profile> overlay and model rewrite on every NDJSON line */
		auto chat = http_request(port, "POST", "/api/chat",
		                         "{\"model\":\"coder:precise\",\"messages\":[{\"role\":"
		                         "\"user\",\"content\":\"hi\"}]}",
		                         auth);
		CHECK(chat.status == 200, "streaming /api/chat must return 200");
		CHECK(chat.headers["content-type"].find("application/x-ndjson") !=
		              std::string::npos,
		      "/api/chat must preserve application/x-ndjson content-type");
		auto child = cluster.child_for("coder");
		CHECK(child != nullptr, "coder spawned for /api/chat");
		{
			JsonValue fwd;
			CHECK(json_parse(child->last_body, fwd) == 0,
			      "forwarded /api/chat JSON valid");
			CHECK(fwd["model"].as_string() == "coder", "canonical model sent to child");
			CHECK(fwd["options"]["min_p"].as_double() == 0.05,
			      "options.min_p overlaid");
			CHECK(fwd["options"]["typical_p"].as_double() == 0.95,
			      "options.typical_p overlaid");
			CHECK(fwd["options"]["repeat_penalty"].as_double() == 1.15,
			      "options.repeat_penalty overlaid");
			CHECK(fwd["options"]["repeat_last_n"].as_int() == 128,
			      "options.repeat_last_n overlaid");
			CHECK(fwd["options"]["num_predict"].as_int() == 200,
			      "options.num_predict overlaid");
			CHECK(fwd["think"].as_string() == "low", "think effort overlaid");
			CHECK(fwd["messages"].as_array()[0]["role"].as_string() == "system" &&
			              fwd["messages"].as_array()[0]["content"].as_string() ==
			                      "Stay exact.",
			      "OllamaChat system prompt overlaid");
		}
		/* Verify every NDJSON line has model rewritten back to coder:precise */
		std::istringstream nss(chat.body);
		std::string nline;
		int nlines = 0;
		while (std::getline(nss, nline)) {
			if (nline.empty())
				continue;
			JsonValue lj;
			CHECK(json_parse(nline, lj) == 0 &&
			              lj["model"].as_string() == "coder:precise",
			      "NDJSON line model must be rewritten to requested profile name");
			++nlines;
		}
		CHECK(nlines == 2, "expected 2 NDJSON lines from mock child");

		/* Non-streaming /api/generate with <model>:<profile> */
		auto gen = http_request(
			port, "POST", "/api/generate",
			"{\"model\":\"default:precise\",\"prompt\":\"hello\",\"stream\":false}",
			auth);
		CHECK(gen.status == 200, "non-streaming /api/generate must return 200");
		{
			JsonValue gj;
			CHECK(json_parse(gen.body, gj) == 0 &&
			              gj["model"].as_string() == "default:precise",
			      "/api/generate response model restored to default:precise");
			JsonValue fwd;
			CHECK(json_parse(child->last_body, fwd) == 0,
			      "forwarded /api/generate JSON valid");
			CHECK(fwd["system"].as_string() == "Stay exact.",
			      "/api/generate system overlaid");
			CHECK(fwd["options"]["min_p"].as_double() == 0.05,
			      "/api/generate options overlaid");
		}

		/* /api/embed and /api/embeddings forward without injecting profile options */
		auto emb = http_request(port, "POST", "/api/embed",
		                        "{\"model\":\"coder:precise\",\"input\":\"abc\"}", auth);
		CHECK(emb.status == 200, "/api/embed must return 200");
		{
			JsonValue fwd;
			CHECK(json_parse(child->last_body, fwd) == 0 &&
			              fwd["model"].as_string() == "coder" &&
			              fwd.find("options") == nullptr &&
			              fwd.find("system") == nullptr,
			      "/api/embed must rewrite model without injecting profile overlay");
		}

		auto emb_legacy = http_request(port, "POST", "/api/embeddings",
		                               "{\"model\":\"default\",\"prompt\":\"abc\"}", auth);
		CHECK(emb_legacy.status == 200, "/api/embeddings must return 200");

		/* /api/show supports "model", legacy "name", and empty "model" falling back to "name" */
		auto show1 =
			http_request(port, "POST", "/api/show", "{\"model\":\"default\"}", auth);
		CHECK(show1.status == 200, "/api/show with model must return 200");
		auto show2 =
			http_request(port, "POST", "/api/show", "{\"name\":\"default\"}", auth);
		CHECK(show2.status == 200, "/api/show with legacy name must return 200");
		{
			JsonValue fwd;
			CHECK(json_parse(child->last_body, fwd) == 0 &&
			              fwd["name"].as_string() == "coder",
			      "/api/show legacy name rewritten to canonical id");
		}
		auto show3 = http_request(port, "POST", "/api/show",
		                          "{\"model\":\"\",\"name\":\"default\"}", auth);
		CHECK(show3.status == 200, "/api/show empty model falls back to name");

		/* Ollama 405, unknown Ollama route 404, and oversized 413 use flat {"error": ...} */
		auto m405 = http_request(port, "POST", "/api/tags", "{}", auth);
		CHECK(m405.status == 405, "POST /api/tags must return 405");
		JsonValue m405j;
		CHECK(json_parse(m405.body, m405j) == 0 && m405j.find("error") &&
		              m405j["error"].is_string(),
		      "Ollama 405 must use flat error envelope");

		auto u404 = http_request(port, "GET", "/api/nonexistent", "", auth);
		CHECK(u404.status == 404, "unknown /api/* route must return 404");
		JsonValue u404j;
		CHECK(json_parse(u404.body, u404j) == 0 && u404j.find("error") &&
		              u404j["error"].is_string(),
		      "unknown /api/* 404 must use flat error envelope");

		CHECK(raw_http_status(port, "POST /api/chat HTTP/1.1\r\n"
		                            "Host: 127.0.0.1\r\n"
		                            "Authorization: Bearer router-key\r\n"
		                            "Content-Length: 140000000\r\n"
		                            "Connection: close\r\n\r\n") == 413,
		      "oversized /api/chat must return 413");

		/* GET /api/ps reports size == size_vram for GPU-resident models */
		auto ps_chk = http_request(port, "GET", "/api/ps", "", auth);
		CHECK(ps_chk.status == 200, "GET /api/ps check succeeds");
		JsonValue ps_chk_j;
		CHECK(json_parse(ps_chk.body, ps_chk_j) == 0 &&
		              ps_chk_j["models"].as_array().size() == 2u,
		      "GET /api/ps lists 2 loaded models");
		for (auto &pm : ps_chk_j["models"].as_array()) {
			CHECK(pm["size"].as_int() == pm["size_vram"].as_int() &&
			              pm["size_vram"].as_int() > 0,
			      "GPU-resident /api/ps entry must report size == size_vram");
		}
		/* GET /api/ps now lists both loaded children */
		auto ps2 = http_request(port, "GET", "/api/ps", "", auth);
		CHECK(ps2.status == 200, "GET /api/ps after load must return 200");
		JsonValue pj2;
		CHECK(json_parse(ps2.body, pj2) == 0 && pj2["models"].as_array().size() == 2u,
		      "GET /api/ps must list both loaded models");
	}

	/* 6. OpenAI chat overlay with extended sampler & thinking fields */
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder:precise\",\"min_p\":0.15,\"messages\":[{"
		                      "\"role\":\"user\",\"content\":\"hi\"}]}",
		                      auth);
		CHECK(r.status == 200, "OpenAI chat with precise profile must return 200");
		auto child = cluster.child_for("coder");
		JsonValue fwd;
		CHECK(json_parse(child->last_body, fwd) == 0, "forwarded OpenAI chat JSON valid");
		CHECK(fwd["min_p"].as_double() == 0.15, "client min_p must not be overwritten");
		CHECK(fwd["typical_p"].as_double() == 0.95, "profile typical_p applied");
		CHECK(fwd["repeat_penalty"].as_double() == 1.15, "profile repeat_penalty applied");
		CHECK(fwd["repeat_last_n"].as_int() == 128, "profile repeat_last_n applied");
		CHECK(fwd["thinking_token_budget"].as_int() == 512,
		      "profile thinking_token_budget applied");
		CHECK(fwd["reasoning_effort"].as_string() == "low",
		      "profile reasoning_effort applied");
	}

	srv.stop();
	std::printf("[PASS] test_extended_routes_ollama_and_profiles\n");
	return true;
}

bool test_dflash2_router_profiles_and_fit()
{
	const std::string dir = make_temp_dir("cinder-router-dflash2");
	CHECK(!dir.empty(), "mkdtemp failed");
	struct DirCleanup {
		std::string path;
		~DirCleanup()
		{
			std::error_code ec;
			if (!path.empty())
				std::filesystem::remove_all(path, ec);
		}
	} cleanup{dir};

	const std::string models_dir = dir + "/cache";
	const std::string conf_dir = dir + "/conf";
	const std::string d2_dir = conf_dir + "/dflash2_ckpt";
	const std::string target_gguf = conf_dir + "/target.gguf";
	const std::string draft_gguf = conf_dir + "/draft.gguf";
	const std::string mtp_gguf = conf_dir + "/mtp.gguf";
	const std::string toml_path = conf_dir + "/router.toml";

	std::filesystem::create_directories(models_dir);
	std::filesystem::create_directories(d2_dir);
	write_file_str(target_gguf, "GGUF");
	write_file_str(draft_gguf, "GGUF");
	write_file_str(mtp_gguf, "GGUF");

	auto make_d2_config = [](uint32_t hidden, uint32_t inter, uint32_t layers) {
		return std::string("{\n") +
		       "  \"architectures\": [\"DFlash2DraftModel\"],\n"
		       "  \"hidden_size\": " +
		       std::to_string(hidden) +
		       ",\n"
		       "  \"intermediate_size\": " +
		       std::to_string(inter) +
		       ",\n"
		       "  \"num_hidden_layers\": " +
		       std::to_string(layers) +
		       ",\n"
		       "  \"num_attention_heads\": 16,\n"
		       "  \"num_key_value_heads\": 2,\n"
		       "  \"head_dim\": 128,\n"
		       "  \"sliding_window\": 2048,\n"
		       "  \"block_size\": 8,\n"
		       "  \"vocab_size\": 248320,\n"
		       "  \"dflash_config\": {\n"
		       "    \"target_hidden_size\": 4096,\n"
		       "    \"target_layer_ids\": [19, 23, 27, 31, 35],\n"
		       "    \"mask_token_id\": 248077,\n"
		       "    \"conv_kernel_size\": 2,\n"
		       "    \"conv_group_size\": 16,\n"
		       "    \"selector_rank\": 256,\n"
		       "    \"selector_top_k\": 16\n"
		       "  }\n"
		       "}\n";
	};
	write_file_str(d2_dir + "/config.json", make_d2_config(2048u, 6144u, 5u));

	/* Also stage a cached HF-directory DFlash2 checkpoint in models_dir. */
	const std::string cached_d2_dir = models_dir + "/owner--qwen-dflash2";
	std::filesystem::create_directories(cached_d2_dir);
	write_file_str(cached_d2_dir + "/config.json", make_d2_config(2048u, 6144u, 5u));
	write_file_str(cached_d2_dir + "/cinder-model.json",
	               "{\"id\":\"owner/qwen-dflash2\",\"format\":\"mlx\",\"entry\":\".\","
	               "\"revision\":\"rev1\",\"total_bytes\":1024,\"files\":[\"config.json\"]}\n");

	/* 1. Valid DFlash2 config parse + build_child_serve_args + router profile routing */
	write_file_str(toml_path,
	               "[router]\n"
	               "discover_cache = false\n"
	               "\n"
	               "[[models]]\n"
	               "id = \"d2-local\"\n"
	               "model = \"./target.gguf\"\n"
	               "mode = \"speculative\"\n"
	               "draft_mode = \"dflash2\"\n"
	               "dflash2_model = \"./dflash2_ckpt\"\n"
	               "draft_tokens = 7\n"
	               "extra_args = [\"--target-gpu\", \"hip\", \"--draft-gpu\", \"hip\"]\n"
	               "\n"
	               "[models.profiles.fast]\n"
	               "enable_thinking = false\n"
	               "temperature = 0.25\n"
	               "\n"
	               "[[models]]\n"
	               "id = \"d2-cached\"\n"
	               "model = \"./target.gguf\"\n"
	               "mode = \"speculative\"\n"
	               "draft_mode = \"dflash2\"\n"
	               "dflash2_model = \"owner/qwen-dflash2\"\n"
	               "extra_args = [\"--target-gpu\", \"hip\", \"--draft-gpu\", \"hip\"]\n");
	{
		RouterConfig cfg;
		std::string err;
		CHECK(load_router_config(toml_path, models_dir, false, cfg, &err) == 0,
		      ("valid dflash2 config must load: " + err).c_str());
		CHECK(cfg.models.size() == 2u, "two dflash2 models loaded");
		const RouterModelConfig &m0 = cfg.models[0];
		const RouterModelConfig &m1 = cfg.models[1];
		CHECK(m0.draft_mode == "dflash2", "draft_mode parsed as dflash2");
		CHECK(m0.dflash2_model == "./dflash2_ckpt", "raw dflash2_model preserved");
		CHECK(!m0.dflash2_model_path.empty(), "local dflash2_model_path resolved");
		CHECK(!m0.pending_pull, "local dflash2 model not pending_pull");
		CHECK(m1.dflash2_model == "owner/qwen-dflash2", "cached dflash2_model preserved");
		CHECK(!m1.dflash2_model_path.empty(), "cached HF dir dflash2_model_path resolved");
		CHECK(!m1.pending_pull, "cached dflash2 model not pending_pull");

		FitPlan plan;
		plan.chosen_mode = FitExecMode::Speculative;
		plan.first_gpu = GpuChoice::Hip;
		plan.second_gpu = GpuChoice::Hip;
		plan.resolved_context_len = 8192u;
		const std::vector<std::string> argv =
			build_child_serve_args(m0, plan, "/run/d2.port");
		auto has_pair = [&](const char *flag, const std::string &val) {
			for (size_t i = 0u; i + 1u < argv.size(); ++i) {
				if (argv[i] == flag && argv[i + 1u] == val)
					return true;
			}
			return false;
		};
		auto has_flag = [&](const char *flag) {
			return std::find(argv.begin(), argv.end(), flag) != argv.end();
		};
		CHECK(has_pair("--mode", "speculative"), "child args emit --mode speculative");
		CHECK(has_pair("--draft-mode", "dflash2"), "child args emit --draft-mode dflash2");
		CHECK(has_pair("--dflash2-model", m0.dflash2_model_path),
		      "child args emit --dflash2-model");
		CHECK(has_pair("--draft-tokens", "7"), "child args emit --draft-tokens");
		CHECK(has_pair("--target-gpu", "hip") && has_pair("--draft-gpu", "hip"),
		      "child args forward --target-gpu/--draft-gpu");
		CHECK(!has_flag("--draft-model") && !has_flag("--mtp-model"),
		      "child args omit --draft-model and --mtp-model");

		/* Route <id>:<profile> through CinderRouterServer */
		cfg.port = 0u;
		MockCluster cluster;
		RouterServerOptions opts;
		opts.config = cfg;
		opts.enable_daemon_telemetry = false;
		CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
		CHECK(srv.start(&err) == 0, ("dflash2 router start failed: " + err).c_str());
		auto r = http_request(srv.bound_port(), "POST", "/v1/chat/completions",
		                      "{\"model\":\"d2-local:fast\",\"messages\":[{\"role\":"
		                      "\"user\",\"content\":\"hi\"}]}");
		CHECK(r.status == 200, ("d2-local:fast routes with status 200 (got " +
		                        std::to_string(r.status) + ": " + r.body + ")")
		                               .c_str());
		auto child = cluster.child_for("d2-local");
		CHECK(child != nullptr, "d2-local child spawned");
		JsonValue fwd;
		CHECK(json_parse(child->last_body, fwd) == 0 &&
		              fwd["model"].as_string() == "d2-local" &&
		              fwd["temperature"].as_double() == 0.25,
		      "d2-local:fast profile overlay applied");
		srv.stop();
	}

	/* 2. Missing dflash2_model and invalid draft_mode rejections */
	auto expect_bad = [&](const std::string &toml_body, int want_rc, const std::string &substr,
	                      bool auto_pull = false) {
		write_file_str(toml_path, toml_body);
		RouterConfig bad_cfg;
		std::string bad_err;
		const int rc =
			load_router_config(toml_path, models_dir, auto_pull, bad_cfg, &bad_err);
		CHECK(rc == want_rc, ("unexpected rc for: " + toml_body +
		                      " got=" + std::to_string(rc) + " err=" + bad_err)
		                             .c_str());
		CHECK(bad_err.find(substr) != std::string::npos,
		      ("expected '" + substr + "' in err: " + bad_err).c_str());
		return true;
	};
	if (!expect_bad(
		    "[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = \"dflash2\"\n",
		    -EINVAL, "draft_mode = \"dflash2\" requires 'dflash2_model'"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = "
	                "\"dflash2\"\ndflash2_model = \"\"\n",
	                -EINVAL, "'dflash2_model' must not be empty"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = "
	                "\"dflash2\"\ndflash2_model = \"./dflash2_ckpt\"\n",
	                -EINVAL, "draft_mode = \"dflash2\" requires mode = \"speculative\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"dflash2\"\ndflash2_model = "
	                "\"./dflash2_ckpt\"\nextra_args = [\"--target-gpu\", \"metal\", "
	                "\"--draft-gpu\", \"hip\"]\n",
	                -EINVAL, "matching --target-gpu and --draft-gpu"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"dflash2\"\ndflash2_model = "
	                "\"./missing_d2\"\nextra_args = [\"--target-gpu\", \"hip\", "
	                "\"--draft-gpu\", \"hip\"]\n",
	                -ENOENT, "does not exist"))
		return false;
	if (!expect_bad(
		    "[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = \"bogus\"\n",
		    -EINVAL, "external, mtp, dflash2 or eagle3"))
		return false;

	/* 3. Mismatched draft_mode and conflicting drafter key rejections */
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndflash2_model = "
	                "\"./dflash2_ckpt\"\n",
	                -EINVAL, "'dflash2_model' requires draft_mode = \"dflash2\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = "
	                "\"external\"\ndflash2_model = \"./dflash2_ckpt\"\n",
	                -EINVAL, "'dflash2_model' requires draft_mode = \"dflash2\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = "
	                "\"mtp\"\ndflash2_model = \"./dflash2_ckpt\"\n",
	                -EINVAL, "'dflash2_model' requires draft_mode = \"dflash2\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = "
	                "\"dflash2\"\ndflash2_model = \"./dflash2_ckpt\"\ndraft_model = "
	                "\"./draft.gguf\"\n",
	                -EINVAL, "'draft_model' cannot be used with draft_mode = \"dflash2\""))
		return false;
	if (!expect_bad(
		    "[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = "
		    "\"dflash2\"\ndflash2_model = \"./dflash2_ckpt\"\nmtp_model = \"./mtp.gguf\"\n",
		    -EINVAL, "'mtp_model' cannot be used with draft_mode = \"dflash2\""))
		return false;

	/* 4. --dflash2-model and malformed two-token GPU/prefill-chunk flags in extra_args rejection */
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nextra_args = "
	                "[\"--dflash2-model\", \"./dflash2_ckpt\"]\n",
	                -EINVAL, "set it with the 'dflash2_model' key instead"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nextra_args = "
	                "[\"--dflash2-model=./dflash2_ckpt\"]\n",
	                -EINVAL, "set it with the 'dflash2_model' key instead"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"dflash2\"\ndflash2_model = "
	                "\"./dflash2_ckpt\"\nextra_args = [\"--target-gpu=metal\", "
	                "\"--draft-gpu\", \"metal\"]\n",
	                -EINVAL, "two-token '--target-gpu <value>'"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"dflash2\"\ndflash2_model = "
	                "\"./dflash2_ckpt\"\nextra_args = [\"--target-gpu\", \"hip\", "
	                "\"--draft-gpu=hip\"]\n",
	                -EINVAL, "two-token '--draft-gpu <value>'"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"dflash2\"\ndflash2_model = "
	                "\"./dflash2_ckpt\"\nextra_args = [\"--target-gpu\", \"hip\", "
	                "\"--draft-gpu\", \"hip\", \"--prefill-chunk=64\"]\n",
	                -EINVAL, "two-token '--prefill-chunk <value>'"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"dflash2\"\ndflash2_model = "
	                "\"./dflash2_ckpt\"\nextra_args = [\"--draft-gpu\", \"hip\", "
	                "\"--target-gpu\"]\n",
	                -EINVAL, "'--target-gpu' in extra_args requires a following value"))
		return false;
	/* Same-device Metal DFlash2 placement remains accepted by router config validation. */
	{
		write_file_str(
			toml_path,
			"[router]\ndiscover_cache = false\n\n[[models]]\nid = \"d2-metal\"\n"
			"model = \"./target.gguf\"\nmode = \"speculative\"\ndraft_mode = "
			"\"dflash2\"\n"
			"dflash2_model = \"./dflash2_ckpt\"\n"
			"extra_args = [\"--target-gpu\", \"metal\", \"--draft-gpu\", \"metal\"]\n");
		RouterConfig metal_cfg;
		std::string metal_err;
		CHECK(load_router_config(toml_path, models_dir, false, metal_cfg, &metal_err) == 0,
		      ("same-device Metal dflash2 config must load: " + metal_err).c_str());
	}

	/* 5. pending_pull handling (config flag + router pull_if_unresolved resolution) */
	const std::string uncached_tomls =
		"[router]\n"
		"discover_cache = false\n"
		"\n"
		"[[models]]\n"
		"id = \"d2-pull\"\n"
		"model = \"./target.gguf\"\n"
		"mode = \"speculative\"\n"
		"draft_mode = \"dflash2\"\n"
		"dflash2_model = \"owner/uncached-dflash2\"\n"
		"extra_args = [\"--target-gpu\", \"hip\", \"--draft-gpu\", \"hip\"]\n";
	if (!expect_bad(uncached_tomls, -ENOENT, "cinder pull owner/uncached-dflash2", false))
		return false;
	{
		write_file_str(toml_path, uncached_tomls);
		RouterConfig pend_cfg;
		std::string err;
		CHECK(load_router_config(toml_path, models_dir, true, pend_cfg, &err) == 0,
		      ("auto-pull dflash2 config must load: " + err).c_str());
		CHECK(pend_cfg.models.size() == 1u && pend_cfg.models[0].pending_pull,
		      "uncached dflash2_model marks pending_pull = true");
		CHECK(!pend_cfg.models[0].model_path.empty() &&
		              pend_cfg.models[0].dflash2_model_path.empty(),
		      "pending dflash2_model_path stays empty until pulled");

		/* Simulate pulling owner/uncached-dflash2 into models_dir before the first request arrives,
		 * verifying cinder_router.cpp resolves dflash2_model_path and clears pending_pull cleanly. */
		pend_cfg.port = 0u;
		MockCluster cluster;
		RouterServerOptions opts;
		opts.config = pend_cfg;
		opts.allow_auto_pull = true;
		opts.enable_daemon_telemetry = false;
		CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
		CHECK(srv.start(&err) == 0, ("pending_pull router start failed: " + err).c_str());

		const std::string pulled_dir = models_dir + "/owner--uncached-dflash2";
		std::filesystem::create_directories(pulled_dir);
		write_file_str(pulled_dir + "/config.json", make_d2_config(2048u, 6144u, 5u));
		write_file_str(
			pulled_dir + "/cinder-model.json",
			"{\"id\":\"owner/uncached-dflash2\",\"format\":\"mlx\",\"entry\":\".\","
			"\"revision\":\"main\",\"total_bytes\":2048,\"files\":[\"config.json\"]}"
			"\n");

		auto r = http_request(srv.bound_port(), "POST", "/v1/chat/completions",
		                      "{\"model\":\"d2-pull\",\"messages\":[{\"role\":\"user\","
		                      "\"content\":\"hi\"}]}");
		CHECK(r.status == 200, "request resolves pending dflash2_model and succeeds");
		srv.stop();
	}

	/* 6. Fit options propagation: speculative GPUs + DFlash2 drafter bytes in DevicePoolManager */
	{
		const std::string large_d2_dir = conf_dir + "/dflash2_large";
		std::filesystem::create_directories(large_d2_dir);
		write_file_str(large_d2_dir + "/config.json", make_d2_config(4096u, 8192u, 6u));

		DFlash2Config d2_cfg;
		std::string d2_err;
		CHECK(parse_dflash2_config(large_d2_dir, d2_cfg, &d2_err) == 0, d2_err.c_str());
		CHECK(d2_cfg.hidden_size == 4096u && d2_cfg.num_hidden_layers == 6u,
		      "parsed large synthetic dflash2 config");

		MockCluster cluster;
		cluster.weight_bytes_by_path["/mock/target-18g.gguf"] = 18ull * kGiB;

		auto make_spec_pool = [&](const std::string &dflash2_path, double hip_budget_gb) {
			RouterConfig pcfg;
			pcfg.models_dir = models_dir;
			RouterModelConfig m;
			m.id = "spec-d2";
			m.model = "/mock/target-18g.gguf";
			m.model_path = "/mock/target-18g.gguf";
			m.mode_auto = false;
			m.mode = FitExecMode::Speculative;
			m.context_len = 4096u;
			m.max_batch_size = 1u;
			m.hip_vram_budget_gb = hip_budget_gb;
			m.extra_args = {"--target-gpu", "hip", "--draft-gpu", "hip"};
			if (!dflash2_path.empty()) {
				m.draft_mode = "dflash2";
				m.dflash2_model = dflash2_path;
				m.dflash2_model_path = dflash2_path;
			}
			pcfg.models.push_back(m);
			return pcfg;
		};

		std::string perr;
		DevicePoolManager pool_base(cluster.make_ops());
		CHECK(pool_base.init(make_spec_pool("", 28.0), &perr) == 0, perr.c_str());
		AcquireResult r_base = pool_base.acquire("spec-d2", 1000u);
		CHECK(r_base.ok() && r_base.plan.chosen_mode == FitExecMode::Speculative,
		      "baseline same-GPU speculative acquires");
		CHECK(r_base.plan.first_gpu == GpuChoice::Hip &&
		              r_base.plan.second_gpu == GpuChoice::Hip &&
		              r_base.plan.metal_bytes == 0u,
		      "--target-gpu/--draft-gpu propagate to same-GPU speculative FitRequest");
		r_base.lease.release();

		{
			RouterConfig eq_cfg = make_spec_pool("", 28.0);
			eq_cfg.models[0].extra_args = {"--target-gpu=hip", "--draft-gpu=hip"};
			DevicePoolManager pool_eq(cluster.make_ops());
			CHECK(pool_eq.init(eq_cfg, &perr) == 0, perr.c_str());
			AcquireResult r_eq = pool_eq.acquire("spec-d2", 1000u);
			CHECK(r_eq.ok() && r_eq.plan.first_gpu == GpuChoice::Metal,
			      "DevicePoolManager ignores = form --target-gpu=hip and uses "
			      "two-token convention");
			r_eq.lease.release();
		}

		DevicePoolManager pool_d2(cluster.make_ops());
		CHECK(pool_d2.init(make_spec_pool(large_d2_dir, 28.0), &perr) == 0, perr.c_str());
		AcquireResult r_d2 = pool_d2.acquire("spec-d2", 1000u);
		CHECK(r_d2.ok(), ("dflash2 speculative acquire failed: " + r_d2.message).c_str());
		CHECK(r_d2.plan.hip_bytes > r_base.plan.hip_bytes + 1ull * kGiB &&
		              r_d2.plan.metal_bytes == 0u,
		      "dflash2_model_path drafter bytes added to same-GPU HIP reservation");
		r_d2.lease.release();

		/* Tight HIP budget: target alone fits (~20.13 GB < 20.7 GB), target + dflash2 drafter overflows */
		DevicePoolManager pool_tight_base(cluster.make_ops());
		CHECK(pool_tight_base.init(make_spec_pool("", 23.0), &perr) == 0, perr.c_str());
		AcquireResult r_tb = pool_tight_base.acquire("spec-d2", 1000u);
		CHECK(r_tb.ok(), "target alone fits tight HIP budget");
		r_tb.lease.release();

		DevicePoolManager pool_tight_d2(cluster.make_ops());
		CHECK(pool_tight_d2.init(make_spec_pool(large_d2_dir, 23.0), &perr) == 0,
		      perr.c_str());
		AcquireResult r_td = pool_tight_d2.acquire("spec-d2", 1000u);
		CHECK(r_td.error == AcquireError::ModelTooLarge,
		      "target + dflash2 drafter exceeding tight HIP budget returns ModelTooLarge");

		/* Broken config.json in dflash2_model_path fails inspection instead of silently dropping bytes */
		const std::string broken_d2_dir = conf_dir + "/dflash2_broken";
		std::filesystem::create_directories(broken_d2_dir);
		write_file_str(broken_d2_dir + "/config.json", "{}");
		DevicePoolManager pool_broken(cluster.make_ops());
		CHECK(pool_broken.init(make_spec_pool(broken_d2_dir, 28.0), &perr) == 0,
		      perr.c_str());
		AcquireResult r_broken = pool_broken.acquire("spec-d2", 1000u);
		CHECK(r_broken.error == AcquireError::LoadFailed &&
		              r_broken.message.find("DFlash2 checkpoint") != std::string::npos,
		      "broken dflash2 config.json fails pool inspection");
	}

	std::printf("[PASS] test_dflash2_router_profiles_and_fit\n");
	return true;
}

bool test_eagle3_router_profiles_and_fit()
{
	const std::string base = make_temp_dir("cinder_router_e3");
	const std::string conf_dir = base + "/conf";
	const std::string models_dir = base + "/models";
	const std::string e3_dir = conf_dir + "/eagle3_ckpt";
	std::filesystem::create_directories(e3_dir);
	std::filesystem::create_directories(models_dir);
	write_file_str(conf_dir + "/target.gguf", "stub-target");
	write_file_str(conf_dir + "/draft.gguf", "stub-draft");
	write_file_str(conf_dir + "/mtp.gguf", "stub-mtp");
	write_file_str(conf_dir + "/dflash2_ckpt/config.json", "{}");

	auto make_e3_config = [](uint32_t H, uint32_t I, uint32_t L, uint32_t V, uint32_t DV) {
		return std::string("{\n") + "  \"hidden_size\": " + std::to_string(H) + ",\n" +
		       "  \"intermediate_size\": " + std::to_string(I) + ",\n" +
		       "  \"num_hidden_layers\": " + std::to_string(L) + ",\n" +
		       "  \"num_attention_heads\": 32,\n" + "  \"num_key_value_heads\": 8,\n" +
		       "  \"vocab_size\": " + std::to_string(V) + ",\n" +
		       "  \"draft_vocab_size\": " + std::to_string(DV) + ",\n" +
		       "  \"rms_norm_eps\": 1e-6,\n" + "  \"rope_theta\": 10000.0,\n" +
		       "  \"eagle_config\": {\"aux_hidden_state_layer_ids\": [1, 16, 29]}\n" +
		       "}\n";
	};
	write_file_str(e3_dir + "/config.json", make_e3_config(2048u, 6144u, 1u, 32000u, 8192u));

	const std::string toml_path = conf_dir + "/router.toml";

	/* 1. Valid draft_mode = "eagle3" + eagle3_model config + child CLI forwarding. */
	{
		write_file_str(
			toml_path,
			"[router]\ndiscover_cache = false\n\n"
			"[[models]]\n"
			"id = \"e3-metal\"\n"
			"model = \"./target.gguf\"\n"
			"mode = \"speculative\"\n"
			"draft_mode = \"eagle3\"\n"
			"eagle3_model = \"./eagle3_ckpt\"\n"
			"draft_tokens = 5\n"
			"extra_args = [\"--target-gpu\", \"metal\", \"--draft-gpu\", \"metal\"]\n");
		RouterConfig cfg;
		std::string err;
		CHECK(load_router_config(toml_path, models_dir, false, cfg, &err) == 0,
		      ("valid eagle3 config failed: " + err).c_str());
		CHECK(cfg.models.size() == 1u && cfg.models[0].draft_mode == "eagle3" &&
		              cfg.models[0].eagle3_model == "./eagle3_ckpt" &&
		              !cfg.models[0].eagle3_model_path.empty() &&
		              !cfg.models[0].pending_pull,
		      "eagle3 config parsed and resolved local checkpoint");

		std::vector<std::string> argv =
			build_child_serve_args(cfg.models[0], FitPlan{}, "/tmp/port");
		auto has_pair = [&](const char *flag, const std::string &val) {
			for (size_t i = 0u; i + 1u < argv.size(); ++i) {
				if (argv[i] == flag && argv[i + 1u] == val)
					return true;
			}
			return false;
		};
		CHECK(has_pair("--draft-mode", "eagle3"), "child argv has --draft-mode eagle3");
		CHECK(has_pair("--eagle3-model", cfg.models[0].eagle3_model_path),
		      "child argv has resolved --eagle3-model");
		CHECK(has_pair("--draft-tokens", "5"), "child argv has --draft-tokens 5");
	}

	/* 2. Validation rejections: missing eagle3_model, empty, non-speculative, mismatched GPUs,
	 * conflicting drafter keys, and --eagle3-model in extra_args. */
	auto expect_bad = [&](const std::string &body, int want_rc, const char *needle,
	                      bool auto_pull = false) -> bool {
		write_file_str(toml_path, "[router]\ndiscover_cache = false\n\n" + body);
		RouterConfig cfg;
		std::string err;
		const int rc = load_router_config(toml_path, models_dir, auto_pull, cfg, &err);
		CHECK(rc == want_rc, ("expected rc=" + std::to_string(want_rc) + " got " +
		                      std::to_string(rc) + " err=" + err)
		                             .c_str());
		CHECK(err.find(needle) != std::string::npos,
		      ("expected error containing '" + std::string(needle) + "' got: " + err)
		              .c_str());
		return true;
	};
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"eagle3\"\n",
	                -EINVAL, "draft_mode = \"eagle3\" requires 'eagle3_model'"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"eagle3\"\neagle3_model = \"\"\n",
	                -EINVAL, "'eagle3_model' must not be empty"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\ndraft_mode = "
	                "\"eagle3\"\neagle3_model = \"./eagle3_ckpt\"\n",
	                -EINVAL, "draft_mode = \"eagle3\" requires mode = \"speculative\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"eagle3\"\neagle3_model = "
	                "\"./eagle3_ckpt\"\nextra_args = [\"--target-gpu\", \"metal\", "
	                "\"--draft-gpu\", \"hip\"]\n",
	                -EINVAL, "requires matching --target-gpu and --draft-gpu"))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\neagle3_model = "
	                "\"./eagle3_ckpt\"\n",
	                -EINVAL, "'eagle3_model' requires draft_mode = \"eagle3\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"eagle3\"\neagle3_model = "
	                "\"./eagle3_ckpt\"\ndraft_model = \"./draft.gguf\"\n",
	                -EINVAL, "'draft_model' cannot be used with draft_mode = \"eagle3\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nmode = "
	                "\"speculative\"\ndraft_mode = \"eagle3\"\neagle3_model = "
	                "\"./eagle3_ckpt\"\nmtp_model = \"./mtp.gguf\"\n",
	                -EINVAL, "'mtp_model' cannot be used with draft_mode = \"eagle3\""))
		return false;
	if (!expect_bad("[[models]]\nid = \"a\"\nmodel = \"./target.gguf\"\nextra_args = "
	                "[\"--eagle3-model\", \"./eagle3_ckpt\"]\n",
	                -EINVAL, "set it with the 'eagle3_model' key instead"))
		return false;

	/* 3. pending_pull handling for uncached HF eagle3_model reference. */
	const std::string uncached_body =
		"[[models]]\n"
		"id = \"e3-pull\"\n"
		"model = \"./target.gguf\"\n"
		"mode = \"speculative\"\n"
		"draft_mode = \"eagle3\"\n"
		"eagle3_model = \"owner/uncached-eagle3\"\n"
		"extra_args = [\"--target-gpu\", \"hip\", \"--draft-gpu\", \"hip\"]\n";
	if (!expect_bad(uncached_body, -ENOENT, "cinder pull owner/uncached-eagle3", false))
		return false;
	{
		write_file_str(toml_path, "[router]\ndiscover_cache = false\n\n" + uncached_body);
		RouterConfig pend_cfg;
		std::string err;
		CHECK(load_router_config(toml_path, models_dir, true, pend_cfg, &err) == 0,
		      ("auto-pull eagle3 config must load: " + err).c_str());
		CHECK(pend_cfg.models.size() == 1u && pend_cfg.models[0].pending_pull &&
		              pend_cfg.models[0].eagle3_model_path.empty(),
		      "uncached eagle3_model marks pending_pull = true");

		pend_cfg.port = 0u;
		MockCluster cluster;
		RouterServerOptions opts;
		opts.config = pend_cfg;
		opts.allow_auto_pull = true;
		opts.enable_daemon_telemetry = false;
		CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
		CHECK(srv.start(&err) == 0,
		      ("pending_pull eagle3 router start failed: " + err).c_str());

		const std::string pulled_dir = models_dir + "/owner--uncached-eagle3";
		std::filesystem::create_directories(pulled_dir);
		write_file_str(pulled_dir + "/config.json",
		               make_e3_config(2048u, 6144u, 1u, 32000u, 8192u));
		write_file_str(
			pulled_dir + "/cinder-model.json",
			"{\"id\":\"owner/uncached-eagle3\",\"format\":\"mlx\",\"entry\":\".\","
			"\"revision\":\"main\",\"total_bytes\":2048,\"files\":[\"config.json\"]}"
			"\n");

		auto r = http_request(srv.bound_port(), "POST", "/v1/chat/completions",
		                      "{\"model\":\"e3-pull\",\"messages\":[{\"role\":\"user\","
		                      "\"content\":\"hi\"}]}");
		CHECK(r.status == 200, "request resolves pending eagle3_model and succeeds");
		srv.stop();
	}

	/* 4. DevicePoolManager VRAM reservation accounts for EAGLE-3 drafter bytes. */
	{
		const std::string large_e3_dir = conf_dir + "/eagle3_large";
		std::filesystem::create_directories(large_e3_dir);
		write_file_str(large_e3_dir + "/config.json",
		               make_e3_config(8192u, 28672u, 2u, 128000u, 32000u));

		MockCluster cluster;
		cluster.weight_bytes_by_path["/mock/target-18g.gguf"] = 18ull * kGiB;

		auto make_spec_pool = [&](const std::string &eagle3_path, double hip_budget_gb) {
			RouterConfig pcfg;
			pcfg.models_dir = models_dir;
			RouterModelConfig m;
			m.id = "spec-e3";
			m.model = "/mock/target-18g.gguf";
			m.model_path = "/mock/target-18g.gguf";
			m.mode_auto = false;
			m.mode = FitExecMode::Speculative;
			m.context_len = 4096u;
			m.max_batch_size = 1u;
			m.hip_vram_budget_gb = hip_budget_gb;
			m.extra_args = {"--target-gpu", "hip", "--draft-gpu", "hip"};
			if (!eagle3_path.empty()) {
				m.draft_mode = "eagle3";
				m.eagle3_model = eagle3_path;
				m.eagle3_model_path = eagle3_path;
			}
			pcfg.models.push_back(m);
			return pcfg;
		};

		std::string perr;
		DevicePoolManager pool_base(cluster.make_ops());
		CHECK(pool_base.init(make_spec_pool("", 28.0), &perr) == 0, perr.c_str());
		AcquireResult r_base = pool_base.acquire("spec-e3", 1000u);
		CHECK(r_base.ok(), "baseline speculative acquires");
		r_base.lease.release();

		DevicePoolManager pool_e3(cluster.make_ops());
		CHECK(pool_e3.init(make_spec_pool(large_e3_dir, 28.0), &perr) == 0, perr.c_str());
		AcquireResult r_e3 = pool_e3.acquire("spec-e3", 1000u);
		CHECK(r_e3.ok(), ("eagle3 speculative acquire failed: " + r_e3.message).c_str());
		CHECK(r_e3.plan.hip_bytes > r_base.plan.hip_bytes + 1ull * kGiB &&
		              r_e3.plan.metal_bytes == 0u,
		      "eagle3_model_path drafter bytes added to same-GPU HIP reservation");
		r_e3.lease.release();

		DevicePoolManager pool_tight_e3(cluster.make_ops());
		CHECK(pool_tight_e3.init(make_spec_pool(large_e3_dir, 22.0), &perr) == 0,
		      perr.c_str());
		AcquireResult r_te = pool_tight_e3.acquire("spec-e3", 1000u);
		CHECK(r_te.error == AcquireError::ModelTooLarge,
		      "target + eagle3 drafter exceeding tight HIP budget returns ModelTooLarge");

		/* Auto context_len (0) charges EAGLE-3 per-token KV across resolved context length. */
		{
			RouterConfig auto_cfg = make_spec_pool(large_e3_dir, 28.0);
			auto_cfg.models[0].context_len = 0u;
			DevicePoolManager pool_auto(cluster.make_ops());
			CHECK(pool_auto.init(auto_cfg, &perr) == 0, perr.c_str());
			AcquireResult r_auto = pool_auto.acquire("spec-e3", 1000u);
			CHECK(r_auto.ok(),
			      ("auto-context eagle3 acquire failed: " + r_auto.message).c_str());
			CHECK(r_auto.plan.resolved_context_len > 4096u,
			      "auto-context eagle3 resolves > 4096 tokens when headroom allows");
			CHECK(r_auto.plan.hip_bytes > r_e3.plan.hip_bytes,
			      "auto-context eagle3 reserves more HIP bytes at larger resolved "
			      "context");
			r_auto.lease.release();

			RouterConfig auto_base_cfg = make_spec_pool("", 28.0);
			auto_base_cfg.models[0].context_len = 0u;
			DevicePoolManager pool_auto_base(cluster.make_ops());
			CHECK(pool_auto_base.init(auto_base_cfg, &perr) == 0, perr.c_str());
			AcquireResult r_ab = pool_auto_base.acquire("spec-e3", 1000u);
			CHECK(r_ab.ok(), "auto-context baseline acquires");
			CHECK(r_auto.plan.resolved_context_len < r_ab.plan.resolved_context_len,
			      "auto-context eagle3 shrinks resolved_context_len relative to "
			      "baseline");
			r_ab.lease.release();
		}
	}

	std::printf("[PASS] test_eagle3_router_profiles_and_fit\n");
	return true;
}

bool test_kv_grow_and_swap_router_config()
{
	char tmpl[] = "/tmp/cinder_router_kvswap_XXXXXX";
	char *d = ::mkdtemp(tmpl);
	CHECK(d != nullptr, "mkdtemp for router kv_swap test");
	std::string root = d;
	std::string gguf_path = root + "/tiny.gguf";
	{
		FILE *f = std::fopen(gguf_path.c_str(), "wb");
		CHECK(f != nullptr, "touch dummy gguf");
		const char hdr[4] = {'G', 'G', 'U', 'F'};
		(void)std::fwrite(hdr, 1, 4, f);
		std::fclose(f);
	}

	auto write_toml = [&](const std::string &name, const std::string &body) -> std::string {
		const std::string p = root + "/" + name;
		FILE *f = std::fopen(p.c_str(), "wb");
		if (f) {
			(void)std::fwrite(body.data(), 1, body.size(), f);
			std::fclose(f);
		}
		return p;
	};

	const std::string good_path =
		write_toml("good.toml", "[router]\n"
	                                "discover_cache = false\n"
	                                "kv_swap_ram_mb = 1024\n"
	                                "kv_swap_disk_mb = 8192\n"
	                                "kv_swap_dir = \"" +
	                                        root +
	                                        "/swap\"\n"
	                                        "kv_swap_disk_writes_gb = 25\n"
	                                        "\n"
	                                        "[[models]]\n"
	                                        "id = \"m1\"\n"
	                                        "model = \"" +
	                                        gguf_path +
	                                        "\"\n"
	                                        "kv_pool_grow = false\n"
	                                        "\n"
	                                        "[[models]]\n"
	                                        "id = \"m2\"\n"
	                                        "model = \"" +
	                                        gguf_path +
	                                        "\"\n"
	                                        "kv_swap_disk = false\n");

	RouterConfig cfg{};
	std::string err;
	CHECK(load_router_config(good_path, root, /*allow_auto_pull=*/false, cfg, &err) == 0,
	      err.c_str());
	CHECK(cfg.kv_swap_ram_mb == 1024u && cfg.kv_swap_disk_mb == 8192u &&
	              cfg.kv_swap_disk_writes_gb == 25u && cfg.kv_swap_dir == root + "/swap",
	      "router [router] kv_swap_* parsed");
	CHECK(cfg.models.size() == 2u, "2 models parsed");
	CHECK(cfg.models[0].kv_pool_grow.has_value() && !*cfg.models[0].kv_pool_grow &&
	              cfg.models[0].kv_swap_disk_mb.has_value() &&
	              *cfg.models[0].kv_swap_disk_mb == 8192u &&
	              cfg.models[0].kv_swap_ram_mb.has_value() &&
	              *cfg.models[0].kv_swap_ram_mb == 1024u &&
	              cfg.models[0].kv_swap_disk_writes_gb.has_value() &&
	              *cfg.models[0].kv_swap_disk_writes_gb == 25u,
	      "m1 inherits kv_swap_* and sets kv_pool_grow=false");
	CHECK(!cfg.models[1].kv_swap_disk_mb.has_value() && cfg.models[1].kv_swap_dir.empty(),
	      "m2 opted out via kv_swap_disk=false");

	/* Verify child serve arg forwarding for m1 */
	FitPlan dummy_plan{};
	dummy_plan.chosen_mode = FitExecMode::SingleMetal;
	dummy_plan.resolved_context_len = 2048u;
	const auto args =
		build_child_serve_args(cfg.models[0], dummy_plan, root + "/port", "", true);
	auto has_flag = [&](const std::string &flag, const std::string &val = "") {
		for (size_t i = 0u; i < args.size(); i++) {
			if (args[i] == flag) {
				if (val.empty())
					return true;
				if (i + 1u < args.size() && args[i + 1u] == val)
					return true;
			}
		}
		return false;
	};
	CHECK(has_flag("--no-kv-pool-grow"), "child args forward --no-kv-pool-grow");
	CHECK(has_flag("--kv-swap-ram-mb", "1024"), "child args forward --kv-swap-ram-mb");
	CHECK(has_flag("--kv-swap-disk-mb", "8192"), "child args forward --kv-swap-disk-mb");
	CHECK(has_flag("--kv-swap-dir", root + "/swap"), "child args forward --kv-swap-dir");
	CHECK(has_flag("--kv-swap-disk-writes-gb", "25"),
	      "child args forward --kv-swap-disk-writes-gb");

	/* Reject kv_swap_disk = true when [router] kv_swap_disk_mb == 0 */
	const std::string bad_path = write_toml("bad.toml", "[router]\n"
	                                                    "discover_cache = false\n"
	                                                    "[[models]]\n"
	                                                    "id = \"m1\"\n"
	                                                    "model = \"" +
	                                                            gguf_path +
	                                                            "\"\n"
	                                                            "kv_swap_disk = true\n");
	RouterConfig bad_cfg{};
	CHECK(load_router_config(bad_path, root, false, bad_cfg, &err) != 0,
	      "reject kv_swap_disk=true without [router] kv_swap_disk_mb > 0");

	/* Reject duplicate --kv-swap-disk-mb in extra_args */
	const std::string dup_path =
		write_toml("dup.toml", "[router]\n"
	                               "discover_cache = false\n"
	                               "[[models]]\n"
	                               "id = \"m1\"\n"
	                               "model = \"" +
	                                       gguf_path +
	                                       "\"\n"
	                                       "extra_args = [\"--kv-swap-disk-mb\", \"512\"]\n");
	CHECK(load_router_config(dup_path, root, false, bad_cfg, &err) != 0,
	      "reject duplicate --kv-swap-disk-mb in extra_args");

	(void)::unlink(good_path.c_str());
	(void)::unlink(bad_path.c_str());
	(void)::unlink(dup_path.c_str());
	(void)::unlink(gguf_path.c_str());
	(void)::rmdir(root.c_str());
	std::printf("[PASS] test_kv_grow_and_swap_router_config\n");
	return true;
}

bool test_moe_cache_router_config()
{
	char tmpl[] = "/tmp/cinder_router_moecache_XXXXXX";
	char *d = ::mkdtemp(tmpl);
	CHECK(d != nullptr, "mkdtemp for router moe_cache test");
	std::string root = d;
	std::string gguf_path = root + "/tiny.gguf";
	{
		FILE *f = std::fopen(gguf_path.c_str(), "wb");
		CHECK(f != nullptr, "touch dummy gguf");
		const char hdr[4] = {'G', 'G', 'U', 'F'};
		(void)std::fwrite(hdr, 1, 4, f);
		std::fclose(f);
	}

	auto write_toml = [&](const std::string &name, const std::string &body) -> std::string {
		const std::string p = root + "/" + name;
		FILE *f = std::fopen(p.c_str(), "wb");
		if (f) {
			(void)std::fwrite(body.data(), 1, body.size(), f);
			std::fclose(f);
		}
		return p;
	};

	const std::string good_path =
		write_toml("good.toml", "[router]\n"
	                                "discover_cache = false\n"
	                                "moe_cache_gb = 16.5\n"
	                                "moe_cold_tier = \"cpu\"\n"
	                                "\n"
	                                "[[models]]\n"
	                                "id = \"inherited\"\n"
	                                "model = \"" +
	                                        gguf_path +
	                                        "\"\n"
	                                        "\n"
	                                        "[[models]]\n"
	                                        "id = \"overridden\"\n"
	                                        "model = \"" +
	                                        gguf_path +
	                                        "\"\n"
	                                        "moe_cache_slots = 12\n"
	                                        "moe_cold_tier = \"gpu-stream\"\n");

	RouterConfig cfg{};
	std::string err;
	CHECK(load_router_config(good_path, root, /*allow_auto_pull=*/false, cfg, &err) == 0,
	      err.c_str());
	CHECK(cfg.moe_cache_gb.has_value() && *cfg.moe_cache_gb == 16.5 &&
	              cfg.moe_cold_tier == "cpu",
	      "router [router] moe_cache_* parsed");
	CHECK(cfg.models.size() == 2u, "2 models parsed");
	CHECK(cfg.models[0].moe_cache_gb.has_value() && *cfg.models[0].moe_cache_gb == 16.5 &&
	              cfg.models[0].moe_cold_tier == "cpu",
	      "inherited model inherits [router] moe_cache_gb & moe_cold_tier");
	CHECK(cfg.models[1].moe_cache_slots.has_value() && *cfg.models[1].moe_cache_slots == 12u &&
	              cfg.models[1].moe_cold_tier == "gpu-stream",
	      "overridden model sets moe_cache_slots & moe_cold_tier");

	auto has_flag = [](const std::vector<std::string> &args, const std::string &flag,
	                   const std::string &val = "") {
		for (size_t i = 0u; i < args.size(); i++) {
			if (args[i] == flag) {
				if (val.empty())
					return true;
				if (i + 1u < args.size() && args[i + 1u] == val)
					return true;
			}
		}
		return false;
	};

	/* Case A: planned moe_cache_enabled forwards exact planned --moe-cache-slots */
	FitPlan cached_plan{};
	cached_plan.chosen_mode = FitExecMode::SingleMetal;
	cached_plan.resolved_context_len = 4096u;
	cached_plan.moe_cache_enabled = true;
	cached_plan.moe_cache_slots = 24u;
	const auto args0 =
		build_child_serve_args(cfg.models[0], cached_plan, root + "/port", "", true);
	CHECK(has_flag(args0, "--moe-cache-slots", "24"),
	      "child args forward planned --moe-cache-slots");
	CHECK(has_flag(args0, "--moe-cold-tier", "cpu"),
	      "child args forward inherited --moe-cold-tier");

	/* Case B: uncached plan must NOT forward MoE cache flags (protects ineligible/dense models inheriting [router] defaults) */
	FitPlan plain_plan{};
	plain_plan.chosen_mode = FitExecMode::SingleMetal;
	plain_plan.resolved_context_len = 4096u;
	const auto args1 =
		build_child_serve_args(cfg.models[1], plain_plan, root + "/port", "", true);
	CHECK(!has_flag(args1, "--moe-cache-slots") && !has_flag(args1, "--moe-cache-gb") &&
	              !has_flag(args1, "--moe-cold-tier"),
	      "uncached plan does not forward --moe-cache-* flags for overridden model");
	const auto args0_plain =
		build_child_serve_args(cfg.models[0], plain_plan, root + "/port", "", true);
	CHECK(!has_flag(args0_plain, "--moe-cache-slots") &&
	              !has_flag(args0_plain, "--moe-cache-gb") &&
	              !has_flag(args0_plain, "--moe-cold-tier"),
	      "uncached plan does not forward inherited [router] --moe-cache-* flags");

	/* Reject invalid moe_cold_tier */
	const std::string bad_tier =
		write_toml("bad_tier.toml", "[router]\n"
	                                    "discover_cache = false\n"
	                                    "[[models]]\n"
	                                    "id = \"m1\"\n"
	                                    "model = \"" +
	                                            gguf_path +
	                                            "\"\n"
	                                            "moe_cold_tier = \"nvme\"\n");
	RouterConfig bad_cfg{};
	CHECK(load_router_config(bad_tier, root, false, bad_cfg, &err) != 0,
	      "reject invalid moe_cold_tier");

	/* Reject negative moe_cache_gb */
	const std::string bad_gb = write_toml("bad_gb.toml", "[router]\n"
	                                                     "discover_cache = false\n"
	                                                     "[[models]]\n"
	                                                     "id = \"m1\"\n"
	                                                     "model = \"" +
	                                                             gguf_path +
	                                                             "\"\n"
	                                                             "moe_cache_gb = -2.0\n");
	CHECK(load_router_config(bad_gb, root, false, bad_cfg, &err) != 0,
	      "reject negative moe_cache_gb");

	/* Reject duplicate --moe-cache-slots in extra_args */
	const std::string dup_flag = write_toml(
		"dup_flag.toml", "[router]\n"
				 "discover_cache = false\n"
				 "[[models]]\n"
				 "id = \"m1\"\n"
				 "model = \"" +
					 gguf_path +
					 "\"\n"
					 "extra_args = [\"--moe-cache-slots\", \"8\"]\n");
	CHECK(load_router_config(dup_flag, root, false, bad_cfg, &err) != 0,
	      "reject duplicate --moe-cache-slots in extra_args");

	std::error_code ec;
	std::filesystem::remove_all(root, ec);
	std::printf("[PASS] test_moe_cache_router_config\n");
	return true;
}

bool test_tts_voices_router_forwarding()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.config.models[0].role = RouterModelRole::Tts; /* sole TTS model: "helper" */
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	auto child = [&]() { return cluster.child_for("helper"); };

	/* POST register: model from JSON body, forwarded as POST */
	auto post = http_request(port, "POST", "/v1/audio/voices",
	                         R"({"model":"helper","name":"narrator","ref_audio":"AAAA"})");
	CHECK(post.status == 200, "POST /v1/audio/voices must be forwarded");
	CHECK(child() != nullptr, "tts child spawned");
	if (child()) {
		std::lock_guard<std::mutex> lk(child()->mu);
		CHECK(child()->last_method == "POST" && child()->last_path == "/v1/audio/voices",
		      "POST upstream method/path preserved");
	}

	/* GET list: no body, sole tts model resolved, forwarded as GET */
	auto get = http_request(port, "GET", "/v1/audio/voices");
	CHECK(get.status == 200, "GET /v1/audio/voices must be forwarded");
	if (child()) {
		std::lock_guard<std::mutex> lk(child()->mu);
		CHECK(child()->last_method == "GET" && child()->last_path == "/v1/audio/voices",
		      "GET upstream method/path preserved");
		CHECK(child()->last_body.empty(), "GET upstream carries no body");
	}

	/* DELETE with explicit ?model= */
	auto del = http_request(port, "DELETE", "/v1/audio/voices/narrator?model=helper");
	CHECK(del.status == 200, "DELETE /v1/audio/voices/{name} must be forwarded");
	if (child()) {
		std::lock_guard<std::mutex> lk(child()->mu);
		CHECK(child()->last_method == "DELETE" &&
		              child()->last_path == "/v1/audio/voices/narrator?model=helper",
		      "DELETE upstream method/path preserved");
	}

	/* Unsupported methods stay 405 */
	CHECK(http_request(port, "DELETE", "/v1/audio/voices").status == 405,
	      "DELETE on collection must be 405");
	CHECK(http_request(port, "GET", "/v1/audio/voices/narrator").status == 405,
	      "GET on item must be 405");
	CHECK(http_request(port, "GET", "/v1/audio/speech").status == 405,
	      "GET on speech must stay 405");

	/* Unknown ?model= -> 404 */
	CHECK(http_request(port, "GET", "/v1/audio/voices?model=nope").status == 404,
	      "unknown ?model= must be 404");
	srv.stop();

	/* Two TTS models: ?model= required (400), explicit selection works */
	{
		MockCluster c2;
		RouterServerOptions o2;
		o2.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
		o2.config.models[0].role = RouterModelRole::Tts;
		o2.config.models[1].role = RouterModelRole::Tts;
		o2.enable_daemon_telemetry = false;
		CinderRouterServer s2(InstallPaths{}, o2, c2.make_ops());
		CHECK(s2.start(&err) == 0, ("start failed: " + err).c_str());
		CHECK(http_request(s2.bound_port(), "GET", "/v1/audio/voices").status == 400,
		      "multiple tts models without ?model= must be 400");
		CHECK(http_request(s2.bound_port(), "GET", "/v1/audio/voices?model=helper")
		                      .status == 200,
		      "?model= selects among multiple tts models");
		s2.stop();
	}

	/* No TTS model registered -> 404 */
	{
		MockCluster c3;
		RouterServerOptions o3;
		o3.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
		o3.enable_daemon_telemetry = false;
		CinderRouterServer s3(InstallPaths{}, o3, c3.make_ops());
		CHECK(s3.start(&err) == 0, ("start failed: " + err).c_str());
		CHECK(http_request(s3.bound_port(), "GET", "/v1/audio/voices").status == 404,
		      "no tts model registered must be 404");
		s3.stop();
	}

	std::printf("[PASS] test_tts_voices_router_forwarding\n");
	return true;
}

} /* namespace */

bool test_responses_stateful_lifecycle_routing()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key                 = "resp-secret";
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer resp-secret"}};

	/* helper is pinned & already spawned; coder is unpinned and unloaded initially. */
	const int spawns_initial = cluster.spawn_count.load();

	/* 1. Auth, method, path validation, and unknown response_id 404 without spawning */
	{
		CHECK(http_request(port, "GET", "/v1/responses/resp-missing").status == 401,
		      "GET /v1/responses/{id} without auth must return 401");
		CHECK(http_request(port, "POST", "/v1/responses/resp-missing", "{}", auth).status == 405,
		      "POST /v1/responses/{id} must return 405");
		CHECK(http_request(port, "DELETE", "/v1/responses/resp-missing/input_items", "", auth)
			      .status == 405,
		      "DELETE /v1/responses/{id}/input_items must return 405");
		CHECK(http_request(port, "GET", "/v1/responses//input_items", "", auth).status == 404,
		      "empty response id before /input_items must return 404");
		CHECK(http_request(port, "GET", "/v1/responses/a/b", "", auth).status == 404,
		      "nested slash in response id must return 404");
		const std::string long_id(129u, 'x');
		CHECK(http_request(port, "GET", "/v1/responses/" + long_id, "", auth).status == 404,
		      "response id > 128 chars must return 404");

		auto miss = http_request(port, "GET", "/v1/responses/resp-never-seen", "", auth);
		CHECK(miss.status == 404, "unknown response id must return 404");
		JsonValue mj;
		CHECK(json_parse(miss.body, mj) == 0 &&
		              mj["error"]["code"].as_string() == "response_not_found" &&
		              mj["error"]["type"].as_string() == "invalid_request_error",
		      "unknown response id 404 must use response_not_found code");
		CHECK(cluster.spawn_count.load() == spawns_initial,
		      "unknown response id must not spawn any child");
	}

	/* 2. Non-streaming POST /v1/responses records id; GET, input_items (with query), DELETE work */
	std::string resp_ns;
	{
		auto r = http_request(port, "POST", "/v1/responses",
		                      "{\"model\":\"coder\",\"input\":\"hello\"}", auth);
		CHECK(r.status == 200, "non-streaming POST /v1/responses must return 200");
		JsonValue rj;
		CHECK(json_parse(r.body, rj) == 0 && rj["id"].is_string(),
		      "non-streaming POST /v1/responses returns JSON id");
		resp_ns = rj["id"].as_string();
		CHECK(!resp_ns.empty(), "recorded non-streaming response id non-empty");

		auto g = http_request(port, "GET", "/v1/responses/" + resp_ns, "", auth);
		CHECK(g.status == 200, "GET /v1/responses/{id} must return 200");
		JsonValue gj;
		CHECK(json_parse(g.body, gj) == 0 && gj["id"].as_string() == resp_ns,
		      "GET /v1/responses/{id} returns stored response");

		auto items = http_request(port, "GET",
		                          "/v1/responses/" + resp_ns +
		                                  "/input_items?limit=5&order=asc",
		                          "", auth);
		CHECK(items.status == 200, "GET /v1/responses/{id}/input_items must return 200");
		JsonValue ij;
		CHECK(json_parse(items.body, ij) == 0 &&
		              ij["query"].as_string() == "limit=5&order=asc",
		      "input_items query string must be preserved to child");

		auto coder_child = cluster.child_for("coder");
		CHECK(coder_child != nullptr, "coder child exists");
		{
			std::lock_guard<std::mutex> lk(coder_child->mu);
			CHECK(coder_child->last_method == "GET" &&
			              coder_child->last_path ==
			                      "/v1/responses/" + resp_ns +
			                              "/input_items?limit=5&order=asc",
			      "child received exact GET target with query string");
		}

		auto del = http_request(port, "DELETE", "/v1/responses/" + resp_ns, "", auth);
		CHECK(del.status == 200, "DELETE /v1/responses/{id} must return 200");
		JsonValue dj;
		CHECK(json_parse(del.body, dj) == 0 && dj["deleted"].as_bool(),
		      "DELETE /v1/responses/{id} returns deleted=true");

		const int reqs_before = coder_child->requests_seen.load();
		auto after_del = http_request(port, "GET", "/v1/responses/" + resp_ns, "", auth);
		CHECK(after_del.status == 404,
		      "GET after DELETE must return 404 response_not_found");
		JsonValue adj;
		CHECK(json_parse(after_del.body, adj) == 0 &&
		              adj["error"]["code"].as_string() == "response_not_found",
		      "GET after DELETE 404 code must be response_not_found");
		CHECK(coder_child->requests_seen.load() == reqs_before,
		      "pruned id after DELETE must not forward to child");
	}

	/* 3. store: false skips recording for both non-streaming and streaming POST /v1/responses */
	{
		auto coder_child = cluster.child_for("coder");
		CHECK(coder_child != nullptr, "coder child active");

		auto ns = http_request(port, "POST", "/v1/responses",
		                       "{\"model\":\"coder\",\"input\":\"ephemeral\",\"store\":false}",
		                       auth);
		CHECK(ns.status == 200, "non-streaming store=false POST must return 200");
		JsonValue nsj;
		CHECK(json_parse(ns.body, nsj) == 0 && nsj["id"].is_string(),
		      "store=false response has id");
		const std::string id_ns = nsj["id"].as_string();

		auto st = http_request(
			port, "POST", "/v1/responses",
			"{\"model\":\"coder\",\"input\":\"ephemeral\",\"stream\":true,\"store\":false}",
			auth);
		CHECK(st.status == 200, "streaming store=false POST must return 200");
		const size_t pos = st.body.find("\"response\":{\"id\":\"");
		CHECK(pos != std::string::npos, "streaming response.created carries id");
		const size_t start = pos + std::strlen("\"response\":{\"id\":\"");
		const size_t end   = st.body.find('"', start);
		CHECK(end != std::string::npos, "parse streaming id");
		const std::string id_st = st.body.substr(start, end - start);

		const int reqs_before = coder_child->requests_seen.load();
		CHECK(http_request(port, "GET", "/v1/responses/" + id_ns, "", auth).status == 404,
		      "non-streaming store=false id must not be recorded");
		CHECK(http_request(port, "GET", "/v1/responses/" + id_st, "", auth).status == 404,
		      "streaming store=false id must not be recorded");
		CHECK(coder_child->requests_seen.load() == reqs_before,
		      "store=false unrecorded ids must not forward to child");
	}

	/* 4. Streaming SSE POST /v1/responses with profile records id, restores model, and supports follow-ups */
	std::string resp_sse;
	{
		auto r = http_request(
			port, "POST", "/v1/responses",
			"{\"model\":\"coder:fast\",\"stream\":true,\"input\":\"turn 1\"}", auth);
		CHECK(r.status == 200, "streaming POST /v1/responses must return 200");
		CHECK(r.body.find("\"model\":\"coder:fast\"") != std::string::npos,
		      "SSE response.created must restore coder:fast");
		const size_t pos = r.body.find("\"response\":{\"id\":\"");
		CHECK(pos != std::string::npos, "SSE response.created includes response.id");
		const size_t start = pos + std::strlen("\"response\":{\"id\":\"");
		const size_t end   = r.body.find('"', start);
		CHECK(end != std::string::npos, "parse SSE response.id");
		resp_sse = r.body.substr(start, end - start);

		auto g = http_request(port, "GET", "/v1/responses/" + resp_sse, "", auth);
		CHECK(g.status == 200, "GET on SSE-recorded response id must return 200");
	}

	/* 5. Follow-up POST /v1/responses with previous_response_id */
	std::string resp_followup;
	std::string resp_f2;
	{
		/* 5a. Omitted model -> auto-routed to coder and "model" injected into forwarded body */
		auto f1 = http_request(port, "POST", "/v1/responses",
		                       "{\"previous_response_id\":\"" + resp_sse +
		                               "\",\"input\":\"turn 2\"}",
		                       auth);
		CHECK(f1.status == 200,
		      "POST /v1/responses with previous_response_id and omitted model must return 200");
		JsonValue f1j;
		CHECK(json_parse(f1.body, f1j) == 0 && f1j["id"].is_string(),
		      "follow-up response returns new id");
		resp_followup = f1j["id"].as_string();
		auto coder_child = cluster.child_for("coder");
		CHECK(coder_child != nullptr, "coder child active");
		{
			std::lock_guard<std::mutex> lk(coder_child->mu);
			JsonValue fwd;
			CHECK(json_parse(coder_child->last_body, fwd) == 0 &&
			              fwd["model"].as_string() == "coder" &&
			              fwd["previous_response_id"].as_string() == resp_sse,
			      "follow-up must inject canonical model and preserve previous_response_id");
		}

		/* 5b. Explicit matching alias/profile ("default:fast" -> coder) succeeds */
		auto f2 = http_request(port, "POST", "/v1/responses",
		                       "{\"model\":\"default:fast\",\"previous_response_id\":\"" +
		                               resp_followup + "\",\"input\":\"turn 3\"}",
		                       auth);
		CHECK(f2.status == 200,
		      "POST /v1/responses with matching alias/profile and previous_response_id succeeds");
		JsonValue f2j;
		CHECK(json_parse(f2.body, f2j) == 0 && f2j["id"].is_string(),
		      "f2 response returns new id");
		resp_f2 = f2j["id"].as_string();

		/* 5b2. Upstream 404 prunes resp_id from router LRU */
		auto f_drop = http_request(
			port, "POST", "/v1/responses",
			"{\"model\":\"coder\",\"input\":\"ephemeral on child\",\"mock_forget_store\":true}",
			auth);
		CHECK(f_drop.status == 200, "mock_forget_store POST returns 200");
		JsonValue fdj;
		CHECK(json_parse(f_drop.body, fdj) == 0 && fdj["id"].is_string(),
		      "mock_forget_store response has id");
		const std::string dropped_id = fdj["id"].as_string();
		const int reqs_before_404 = coder_child->requests_seen.load();
		auto g_up404 = http_request(port, "GET", "/v1/responses/" + dropped_id, "", auth);
		CHECK(g_up404.status == 404, "first GET hits child and returns upstream 404");
		CHECK(coder_child->requests_seen.load() == reqs_before_404 + 1,
		      "first GET forwarded to child");
		auto g_pruned = http_request(port, "GET", "/v1/responses/" + dropped_id, "", auth);
		CHECK(g_pruned.status == 404 &&
		              coder_child->requests_seen.load() == reqs_before_404 + 1,
		      "second GET after upstream 404 is pruned and does not hit child");

		/* 5c. Explicit DIFFERENT model ("helper") -> 404 response_not_found */
		auto helper_child = cluster.child_for("helper");
		CHECK(helper_child != nullptr, "helper child exists");
		const int helper_reqs_before = helper_child->requests_seen.load();
		auto f_mismatch = http_request(port, "POST", "/v1/responses",
		                               "{\"model\":\"helper\",\"previous_response_id\":\"" +
		                                       resp_followup + "\",\"input\":\"wrong\"}",
		                               auth);
		CHECK(f_mismatch.status == 404,
		      "mismatched model + previous_response_id must return 404");
		JsonValue fmj;
		CHECK(json_parse(f_mismatch.body, fmj) == 0 &&
		              fmj["error"]["code"].as_string() == "response_not_found",
		      "mismatched model 404 code must be response_not_found");
		CHECK(helper_child->requests_seen.load() == helper_reqs_before,
		      "mismatched model + previous_response_id must not forward to helper");

		/* 5b3. Unrelated upstream 404 (e.g., missing LoRA) on POST does NOT prune prev_resp_id */
		auto f_lora_404 = http_request(
			port, "POST", "/v1/responses",
			"{\"model\":\"coder\",\"previous_response_id\":\"" + resp_followup +
				"\",\"input\":\"bad lora\",\"mock_lora_404\":true}",
			auth);
		CHECK(f_lora_404.status == 404, "mock_lora_404 POST returns 404");
		auto g_still_valid =
			http_request(port, "GET", "/v1/responses/" + resp_followup, "", auth);
		CHECK(g_still_valid.status == 200,
		      "unrelated POST 404 must not prune valid previous_response_id from router LRU");

		/* 5b4. Cross-site browser DELETE is rejected with 403 when CORS is not opted in */
		auto xsite_hdrs = auth;
		xsite_hdrs.push_back({"Sec-Fetch-Site", "cross-site"});
		auto del_xsite = http_request(
			port, "DELETE", "/v1/responses/" + resp_followup, "", xsite_hdrs);
		CHECK(del_xsite.status == 403,
		      "cross-site browser DELETE without CORS opt-in must return 403");

		/* 5d. Unknown previous_response_id with omitted model -> 404 response_not_found */
		auto f_unk = http_request(
			port, "POST", "/v1/responses",
			"{\"previous_response_id\":\"resp-unknown\",\"input\":\"turn\"}", auth);
		CHECK(f_unk.status == 404,
		      "unknown previous_response_id with omitted model must return 404");
	}

	/* 6. Unload / restart invalidates old resp_id -> immediate 404 with ZERO cold-load spawn */
	{
		auto unl = http_request(port, "POST", "/v1/models/unload",
		                        "{\"model\":\"coder\",\"force\":false}", auth);
		CHECK(unl.status == 200, "unload coder succeeds");

		const int spawns_before = cluster.spawn_count.load();

		auto g_dead = http_request(port, "GET", "/v1/responses/" + resp_followup, "", auth);
		CHECK(g_dead.status == 404, "GET after unload must return 404");
		JsonValue gdj;
		CHECK(json_parse(g_dead.body, gdj) == 0 &&
		              gdj["error"]["code"].as_string() == "response_not_found",
		      "GET after unload 404 code must be response_not_found");
		CHECK(cluster.spawn_count.load() == spawns_before,
		      "GET after unload must not cold-load child");

		auto items_dead = http_request(
			port, "GET", "/v1/responses/" + resp_sse + "/input_items", "", auth);
		CHECK(items_dead.status == 404 && cluster.spawn_count.load() == spawns_before,
		      "GET input_items after unload must return 404 without cold-load");

		auto del_dead = http_request(port, "DELETE", "/v1/responses/" + resp_sse, "", auth);
		CHECK(del_dead.status == 404 && cluster.spawn_count.load() == spawns_before,
		      "DELETE after unload must return 404 without cold-load");

		auto prev_omitted_dead = http_request(
			port, "POST", "/v1/responses",
			"{\"previous_response_id\":\"" + resp_sse + "\",\"input\":\"dead\"}", auth);
		CHECK(prev_omitted_dead.status == 404 &&
		              cluster.spawn_count.load() == spawns_before,
		      "previous_response_id (omitted model) after unload must 404 without cold-load");

		auto prev_explicit_dead = http_request(
			port, "POST", "/v1/responses",
			"{\"model\":\"coder\",\"previous_response_id\":\"" + resp_f2 +
				"\",\"input\":\"dead\"}",
			auth);
		CHECK(prev_explicit_dead.status == 404 &&
		              cluster.spawn_count.load() == spawns_before,
		      "previous_response_id (explicit model) after unload must 404 without cold-load");

		/* Unmapped previous_response_id + explicit unloaded model must also 404 with zero cold-load */
		auto prev_unmapped_unloaded = http_request(
			port, "POST", "/v1/responses",
			"{\"model\":\"coder\",\"previous_response_id\":\"resp-never-existed\","
			"\"input\":\"dead\"}",
			auth);
		CHECK(prev_unmapped_unloaded.status == 404 &&
		              cluster.spawn_count.load() == spawns_before,
		      "unmapped previous_response_id + explicit unloaded model must 404 without cold-load");

		/* Now reload coder (new pid); verify stale resp_id from previous pid still 404s cleanly */
		auto reload_coder = http_request(port, "POST", "/v1/models/load",
		                                 "{\"model\":\"coder\"}", auth);
		CHECK(reload_coder.status == 200, "reload coder with new pid succeeds");
		auto new_coder_child = cluster.child_for("coder");
		CHECK(new_coder_child != nullptr, "new coder child exists");
		const int new_reqs_before = new_coder_child->requests_seen.load();

		/* resp_followup was already pruned above; also check an un-queried id from the old pid */
		/* First test that resp_followup is gone without touching new child: */
		CHECK(http_request(port, "GET", "/v1/responses/" + resp_followup, "", auth).status == 404,
		      "pruned resp_id stays 404 after child reload");
		CHECK(new_coder_child->requests_seen.load() == new_reqs_before,
		      "new child not hit for stale pruned resp_id");
	}

	/* 7. Pid-mismatch check after child restart for un-queried stale resp_ids */
	{
		auto r1 = http_request(port, "POST", "/v1/responses",
		                       "{\"model\":\"coder\",\"input\":\"before restart 1\"}", auth);
		CHECK(r1.status == 200, "POST /v1/responses 1 before restart succeeds");
		JsonValue r1j;
		CHECK(json_parse(r1.body, r1j) == 0 && r1j["id"].is_string(), "extract id 1");
		const std::string stale_id_1 = r1j["id"].as_string();

		auto r2 = http_request(port, "POST", "/v1/responses",
		                       "{\"model\":\"coder\",\"input\":\"before restart 2\"}", auth);
		CHECK(r2.status == 200, "POST /v1/responses 2 before restart succeeds");
		JsonValue r2j;
		CHECK(json_parse(r2.body, r2j) == 0 && r2j["id"].is_string(), "extract id 2");
		const std::string stale_id_2 = r2j["id"].as_string();

		CHECK(http_request(port, "POST", "/v1/models/unload",
		                   "{\"model\":\"coder\",\"force\":false}", auth)
			      .status == 200,
		      "unload coder");
		CHECK(http_request(port, "POST", "/v1/models/load", "{\"model\":\"coder\"}", auth)
			      .status == 200,
		      "reload coder with fresh pid");
		auto fresh_child = cluster.child_for("coder");
		CHECK(fresh_child != nullptr, "fresh child exists");
		const int fresh_reqs_before = fresh_child->requests_seen.load();

		auto g_stale = http_request(port, "GET", "/v1/responses/" + stale_id_1, "", auth);
		CHECK(g_stale.status == 404,
		      "un-queried stale id from previous pid must return 404 after restart");
		auto p_stale = http_request(port, "POST", "/v1/responses",
		                            "{\"model\":\"coder\",\"previous_response_id\":\"" +
		                                    stale_id_2 + "\",\"input\":\"continue\"}",
		                            auth);
		CHECK(p_stale.status == 404,
		      "previous_response_id from previous pid must return 404 after restart");
		CHECK(fresh_child->requests_seen.load() == fresh_reqs_before,
		      "fresh child must not be hit for stale pid resp_ids");
	}

	srv.stop();
	std::printf("[PASS] test_responses_stateful_lifecycle_routing\n");
	return true;
}

bool test_ollama_keep_alive_and_ps_expires_at()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key                 = "k123";
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"]   = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {{"Authorization", "Bearer k123"}};

	auto ps_entry = [&](const char *name) -> JsonValue {
		auto ps = http_request(port, "GET", "/api/ps", "", auth);
		JsonValue pj;
		if (json_parse(ps.body, pj) == 0 && pj["models"].is_array()) {
			for (auto &m : pj["models"].as_array())
				if (m["name"].as_string() == name)
					return m;
		}
		return JsonValue();
	};

	/* Invalid keep_alive -> 400 without waking the model. */
	auto bad = http_request(port, "POST", "/api/chat",
	                        R"({"model":"coder","keep_alive":"soon","messages":[]})", auth);
	CHECK(bad.status == 400, "invalid keep_alive must return 400");
	CHECK(cluster.child_for("coder") == nullptr, "invalid keep_alive must not load the model");

	/* Empty-chat unload on a not-loaded model does not load it. */
	auto unl0 = http_request(port, "POST", "/api/chat",
	                         R"({"model":"coder","keep_alive":0,"messages":[]})", auth);
	CHECK(unl0.status == 200, "unload of an unloaded model returns 200");
	CHECK(cluster.child_for("coder") == nullptr, "keep_alive 0 on empty chat must not load");

	/* Preload with finite keep_alive: loaded, done_reason load, /api/ps carries expires_at. */
	auto pre = http_request(port, "POST", "/api/generate",
	                        R"({"model":"coder","keep_alive":"5m"})", auth);
	CHECK(pre.status == 200, "preload via /api/generate returns 200");
	JsonValue prej;
	CHECK(json_parse(pre.body, prej) == 0 && prej["done"].as_bool() &&
	              prej["done_reason"].as_string() == "load",
	      "preload reports done_reason load");
	JsonValue pe = ps_entry("coder");
	CHECK(pe.is_object() && pe.find("expires_at") && pe["expires_at"].is_string() &&
	              pe["expires_at"].as_string().size() == 20u,
	      "ps entry has RFC 3339 expires_at");
	/* Pinned helper has no finite deadline. */
	JsonValue hp = ps_entry("helper");
	CHECK(hp.is_object() && hp.find("expires_at") == nullptr, "pinned model has no expires_at");

	/* Inference with keep_alive: stripped before the child sees it. */
	auto chat = http_request(port, "POST", "/api/chat",
	                         R"({"model":"coder","keep_alive":-1,"messages":[{"role":"user","content":"hi"}]})",
	                         auth);
	CHECK(chat.status == 200, "chat with keep_alive returns 200");
	auto child = cluster.child_for("coder");
	CHECK(child != nullptr, "coder loaded");
	if (child) {
		std::lock_guard<std::mutex> lk(child->mu);
		CHECK(child->last_body.find("keep_alive") == std::string::npos,
		      "keep_alive must not be forwarded to the child");
	}
	CHECK(ps_entry("coder").find("expires_at") == nullptr, "keep_alive -1 clears expires_at");

	/* Empty chat keep_alive 0 unloads. */
	auto unl = http_request(port, "POST", "/api/chat",
	                        R"({"model":"coder","keep_alive":0})", auth);
	CHECK(unl.status == 200, "unload returns 200");
	JsonValue unlj;
	CHECK(json_parse(unl.body, unlj) == 0 && unlj["done_reason"].as_string() == "unload",
	      "unload reports done_reason unload");
	CHECK(!ps_entry("coder").is_object(), "coder is no longer listed in /api/ps");

	/* Inference with keep_alive 0 unloads once the request finishes. */
	auto once = http_request(port, "POST", "/api/chat",
	                         R"({"model":"coder","keep_alive":0,"messages":[{"role":"user","content":"hi"}]})",
	                         auth);
	CHECK(once.status == 200, "chat with keep_alive 0 returns 200");
	CHECK(!ps_entry("coder").is_object(), "keep_alive 0 inference unloads after the request");

	/* Empty /api/embed with keep_alive 0 does not cold-load an unloaded model. */
	const int spawns_before_embed_unl = cluster.spawn_count.load();
	auto emb_unl = http_request(port, "POST", "/api/embed",
	                            R"({"model":"coder","input":"","keep_alive":0})", auth);
	CHECK(emb_unl.status == 200 && cluster.spawn_count.load() == spawns_before_embed_unl,
	      "empty /api/embed keep_alive 0 returns 200 without cold-loading");

	srv.stop();
	std::printf("[PASS] test_ollama_keep_alive_and_ps_expires_at\n");
	return true;
}

bool test_keep_alive_guards_failed_forwards()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key = "k123";
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"] = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer k123"}};

	auto is_resident = [&](const char *name) -> bool {
		auto ps = http_request(port, "GET", "/api/ps", "", auth);
		JsonValue pj;
		if (json_parse(ps.body, pj) == 0 && pj["models"].is_array()) {
			for (auto &m : pj["models"].as_array()) {
				if (m["name"].as_string() == name)
					return true;
			}
		}
		return false;
	};

	/* Cold load coder with a healthy child. */
	auto ok_chat = http_request(
		port, "POST", "/api/chat",
		R"({"model":"coder","stream":false,"messages":[{"role":"user","content":"hi"}]})",
		auth);
	CHECK(ok_chat.status == 200, "initial coder chat returns 200");
	CHECK(is_resident("coder"), "coder is resident");
	auto child = cluster.child_for("coder");
	CHECK(child != nullptr, "coder child exists");
	const int spawns_before = cluster.spawn_count.load();

	/* 1. Upstream 4xx with keep_alive: 0 must NOT unload the healthy resident child. */
	{
		std::lock_guard<std::mutex> lk(child->mu);
		const std::string body400 = R"({"error":"bad request"})";
		child->raw_response_override = "HTTP/1.1 400 Bad Request\r\n"
		                               "Content-Type: application/json\r\n"
		                               "Content-Length: " +
		                               std::to_string(body400.size()) +
		                               "\r\nConnection: close\r\n\r\n" + body400;
	}
	auto r400 = http_request(
		port, "POST", "/api/chat",
		R"({"model":"coder","stream":false,"keep_alive":0,"messages":[{"role":"user","content":"hi"}]})",
		auth);
	CHECK(r400.status == 400, "upstream 400 forwarded cleanly");
	CHECK(is_resident("coder"),
	      "upstream 400 with keep_alive: 0 must not unload healthy child");

	/* 2. Router-synthesized 502 from malformed upstream headers with keep_alive: 0 must NOT unload. */
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
					       "MalformedHeaderWithoutColon\r\n"
					       "Content-Type: application/json\r\n"
					       "Content-Length: 2\r\n\r\n{}";
	}
	auto r502 = http_request(
		port, "POST", "/api/chat",
		R"({"model":"coder","stream":false,"keep_alive":0,"messages":[{"role":"user","content":"hi"}]})",
		auth);
	CHECK(r502.status == 502, "malformed upstream header yields 502");
	CHECK(is_resident("coder"),
	      "upstream 502 with keep_alive: 0 must not unload healthy child");

	/* Clear override and confirm the same child handles the next request without respawning. */
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override.clear();
	}
	auto ok_after = http_request(
		port, "POST", "/api/chat",
		R"({"model":"coder","stream":false,"messages":[{"role":"user","content":"hi"}]})",
		auth);
	CHECK(ok_after.status == 200, "same resident child serves subsequent request");
	CHECK(cluster.spawn_count.load() == spawns_before,
	      "no respawn occurred after failed forwards with keep_alive: 0");

	srv.stop();
	std::printf("[PASS] test_keep_alive_guards_failed_forwards\n");
	return true;
}

/* One NDJSON line per element; an unparsable line becomes a null value. */
std::vector<JsonValue> parse_ndjson_lines(const std::string &body)
{
	std::vector<JsonValue> out;
	std::istringstream     iss(body);
	std::string            line;
	while (std::getline(iss, line)) {
		if (line.empty())
			continue;
		JsonValue v;
		if (json_parse(line, v) != 0)
			v = JsonValue();
		out.push_back(std::move(v));
	}
	return out;
}

std::string json_str_field(const JsonValue &obj, const char *key)
{
	const JsonValue *v = obj.is_object() ? obj.find(key) : nullptr;
	return (v && v->is_string()) ? v->as_string() : std::string();
}

/* The message of an Ollama {"error": "..."} envelope ("" when the body is anything else). */
std::string ollama_error_message(const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object() || j.as_object().size() != 1u)
		return {};
	return json_str_field(j, "error");
}

bool near(double a, double b)
{
	return std::fabs(a - b) < 1e-3;
}

struct FakePullState {
	std::mutex            mu;
	PullModelOptions      last;
	int                   calls = 0;
	std::atomic<bool>     block_next{false};
	std::atomic<bool>     blocked{false};
	std::atomic<bool>     release{false};
};

bool test_ollama_lifecycle_routes()
{
	const std::string root       = make_temp_dir("cinder-router-lifecycle");
	CHECK(!root.empty(), "temp dir");
	const std::string models_dir = root + "/models";
	std::filesystem::create_directories(models_dir);
	const std::string manifest = models_dir + "/.cinder-ollama-models.json";

	FakePullState ps;
	/* Stand-in for pull_hf_model(): reports progress and caches a tiny model under models_dir. */
	PullModelFn fake_pull = [&ps](const PullModelOptions &po, const PullProgressCallback &cb,
	                               CachedModel *out, std::vector<std::string> *,
	                               std::string *perr) -> int {
		{
			std::lock_guard<std::mutex> lk(ps.mu);
			ps.last = po;
			++ps.calls;
		}
		auto emit = [&](const char *status, const char *digest, uint64_t total,
		                uint64_t completed) -> bool {
			if (!cb)
				return true;
			PullProgressEvent ev;
			ev.status    = status;
			ev.digest    = digest;
			ev.total     = total;
			ev.completed = completed;
			return cb(ev);
		};
		if (!emit("pulling manifest", "", 0u, 0u))
			return -ECANCELED;
		if (po.repo_spec.rfind("owner/broken", 0u) == 0u) {
			if (perr)
				*perr = "boom: upstream refused";
			return -EIO;
		}
		if (ps.block_next.exchange(false)) {
			ps.blocked.store(true);
			while (!ps.release.load())
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		std::string id = po.repo_spec;
		if (const size_t at = id.find('@'); at != std::string::npos)
			id.resize(at);
		std::string dir_name = id;
		for (size_t p = dir_name.find('/'); p != std::string::npos; p = dir_name.find('/', p))
			dir_name.replace(p, 1u, "--");
		const std::string dir = po.models_dir + "/" + dir_name;
		std::filesystem::create_directories(dir);
		write_file_str(dir + "/config.json", "{}");
		write_file_str(dir + "/cinder-model.json",
		               "{\"id\":\"" + id + "\",\"format\":\"mlx\",\"entry\":\".\","
		               "\"revision\":\"main\",\"total_bytes\":2048,"
		               "\"files\":[\"config.json\"]}\n");
		if (!emit("downloading model.safetensors", "sha256:0123abcd", 2048u, 1024u) ||
		    !emit("downloading model.safetensors", "sha256:0123abcd", 2048u, 2048u) ||
		    !emit("verifying sha256 digest", "", 0u, 0u) || !emit("writing manifest", "", 0u, 0u) ||
		    !emit("success", "", 0u, 0u))
			return -ECANCELED;
		if (out) {
			out->id         = id;
			out->dir_name   = dir_name;
			out->format     = "mlx";
			out->entry_path = dir;
		}
		return 0;
	};

	MockCluster cluster;
	MockCluster cluster2; /* backs the restarted router; declared before it so it outlives it */
	RouterServerOptions opts;
	opts.config                  = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.config.models_dir       = models_dir;
	opts.config.discover_cache   = true;
	opts.config.models[1].lora_names = {"peft"};
	opts.api_key                 = "k123";
	opts.enable_daemon_telemetry = false;
	opts.pull_model_fn           = fake_pull;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"]   = 14ull * kGiB;

	auto srv = std::make_unique<CinderRouterServer>(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv->start(&err) == 0, ("start failed: " + err).c_str());
	uint16_t port = srv->bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {{"Authorization", "Bearer k123"}};

	auto call = [&](const std::string &method, const std::string &path,
	                const std::string &body) {
		return http_request(port, method, path, body, auth);
	};
	auto tag_names = [&]() {
		std::set<std::string> names;
		auto r = call("GET", "/api/tags", "");
		JsonValue j;
		if (json_parse(r.body, j) == 0 && j.find("models") && j.find("models")->is_array()) {
			for (const JsonValue &m : j.find("models")->as_array())
				names.insert(json_str_field(m, "name"));
		}
		return names;
	};
	auto tag_entry = [&](const std::string &name) -> JsonValue {
		auto r = call("GET", "/api/tags", "");
		JsonValue j;
		if (json_parse(r.body, j) == 0 && j.find("models") && j.find("models")->is_array()) {
			for (const JsonValue &m : j.find("models")->as_array())
				if (json_str_field(m, "name") == name)
					return m;
		}
		return JsonValue();
	};
	auto read_manifest = [&]() -> JsonValue {
		std::ifstream ifs(manifest);
		std::ostringstream oss;
		oss << ifs.rdbuf();
		JsonValue j;
		if (json_parse(oss.str(), j) != 0)
			return JsonValue();
		return j;
	};
	auto manifest_entry = [&](const std::string &name) -> JsonValue {
		const JsonValue m = read_manifest();
		if (m.find("models") && m.find("models")->is_array()) {
			for (const JsonValue &e : m.find("models")->as_array())
				if (json_str_field(e, "name") == name)
					return e;
		}
		return JsonValue();
	};

	/* ---- (a) structured /api/create: NDJSON stream, then stream:false ---- */
	CHECK(!std::filesystem::exists(manifest), "no manifest before the first create");
	auto cr_stream = call("POST", "/api/create",
	                      R"({"model":"writer","from":"coder","system":"You are a poet.",)"
	                      R"("parameters":{"temperature":0.7,"top_p":0.9,"num_predict":64,"stop":["END"]},)"
	                      R"("adapters":["peft"]})");
	CHECK(cr_stream.status == 200, "streaming create returns 200");
	CHECK(lower_str(cr_stream.headers["content-type"]).find("application/x-ndjson") !=
	              std::string::npos,
	      "streaming create is NDJSON");
	{
		const auto lines = parse_ndjson_lines(cr_stream.body);
		CHECK(lines.size() >= 2u, "streaming create emits progress lines");
		for (const JsonValue &l : lines)
			CHECK(l.is_object() && !json_str_field(l, "status").empty(),
			      "every create line is a status object");
		CHECK(json_str_field(lines.back(), "status") == "success",
		      "streaming create ends with success");
	}
	auto cr_plain = call("POST", "/api/create",
	                     R"({"model":"writer2","from":"coder","stream":false,)"
	                     R"("system":"Be formal.","parameters":{"temperature":0.1}})");
	CHECK(cr_plain.status == 200 && cr_plain.body == R"({"status":"success"})",
	      ("stream:false create returns a single status JSON: " + cr_plain.body).c_str());
	{
		struct stat st{};
		CHECK(::stat(manifest.c_str(), &st) == 0, "manifest written inside models_dir");
		CHECK((st.st_mode & 0777) == 0600, "manifest permissions are 0600");
		const JsonValue m = read_manifest();
		CHECK(m.find("version") && m.find("version")->as_int() == 1, "manifest version 1");
		const JsonValue w = manifest_entry("writer");
		CHECK(json_str_field(w, "from") == "coder" &&
		              json_str_field(w, "system_prompt") == "You are a poet.",
		      "writer persisted with base and system prompt");
		const JsonValue *wad = w.find("adapters");
		CHECK(wad && wad->is_array() && wad->as_array().size() == 1u &&
		              wad->as_array()[0].as_string() == "peft",
		      "writer persisted its adapter");
		const JsonValue *wp = w.find("profile");
		CHECK(wp && wp->find("temperature") && near(wp->find("temperature")->as_double(), 0.7) &&
		              wp->find("top_p") && near(wp->find("top_p")->as_double(), 0.9) &&
		              wp->find("max_tokens") && wp->find("max_tokens")->as_int() == 64,
		      "writer persisted sampling parameters");
		CHECK(!manifest_entry("writer2").is_null(), "writer2 persisted");
	}

	/* ---- (b) legacy modelfile syntax ---- */
	{
		const std::string modelfile =
			"# a comment\n"
			"FROM coder\n"
			"SYSTEM \"\"\"You are Bob.\nStay brief.\"\"\"\n"
			"PARAMETER temperature 0.2\n"
			"PARAMETER num_ctx 4096\n"
			"ADAPTER peft\n"
			"LICENSE \"\"\"MIT-ish license text\nsecond license line\"\"\"\n"
			"MESSAGE user \"\"\"hello there\"\"\"\n";
		JsonValue body = JsonValue::make_object();
		body["model"]     = "bob";
		body["modelfile"] = modelfile;
		body["stream"]    = false;
		auto r = call("POST", "/api/create", json_stringify(body));
		CHECK(r.status == 200 && r.body == R"({"status":"success"})",
		      ("modelfile create: " + r.body).c_str());
		const JsonValue b = manifest_entry("bob");
		CHECK(json_str_field(b, "from") == "coder" &&
		              json_str_field(b, "system_prompt") == "You are Bob.\nStay brief.",
		      "modelfile FROM and multi-line SYSTEM are stored");
		const JsonValue *bp = b.find("profile");
		CHECK(bp && bp->find("temperature") && near(bp->find("temperature")->as_double(), 0.2),
		      "modelfile PARAMETER temperature is stored");
		const JsonValue *bad = b.find("adapters");
		CHECK(bad && bad->is_array() && bad->as_array().size() == 1u &&
		              bad->as_array()[0].as_string() == "peft",
		      "modelfile ADAPTER is stored");
		std::ifstream ifs(manifest);
		std::ostringstream oss;
		oss << ifs.rdbuf();
		CHECK(oss.str().find("MIT-ish") == std::string::npos &&
		              oss.str().find("hello there") == std::string::npos,
		      "LICENSE and MESSAGE directives are ignored");
	}

	auto is_err = [](const HttpResp &r, int status, const char *needle) {
		const std::string msg = ollama_error_message(r.body);
		return r.status == status && !msg.empty() && msg.find(needle) != std::string::npos;
	};

	/* ---- (c) chain flattening, profile bases and rejections ---- */
	{
		auto r = call("POST", "/api/create",
		              R"({"model":"chain-c","from":"bob","stream":false,"parameters":{"top_k":40}})");
		CHECK(r.status == 200, ("chain create: " + r.body).c_str());
		const JsonValue c = manifest_entry("chain-c");
		CHECK(json_str_field(c, "from") == "coder",
		      "a model created from a custom model resolves to the underlying router model");
		CHECK(json_str_field(c, "system_prompt") == "You are Bob.\nStay brief.",
		      "chained model inherits the parent system prompt");
		const JsonValue *cp = c.find("profile");
		CHECK(cp && cp->find("temperature") && near(cp->find("temperature")->as_double(), 0.2) &&
		              cp->find("top_k") && cp->find("top_k")->as_int() == 40,
		      "chained model merges parent and own parameters");
		const JsonValue *cad = c.find("adapters");
		CHECK(cad && cad->is_array() && cad->as_array().size() == 1u &&
		              cad->as_array()[0].as_string() == "peft",
		      "chained model inherits the parent adapter");

		auto t = call("POST", "/api/create", R"({"model":"tersely","from":"coder:fast","stream":false})");
		CHECK(t.status == 200, ("profile-based create: " + t.body).c_str());
		const JsonValue te = manifest_entry("tersely");
		CHECK(json_str_field(te, "from") == "coder" &&
		              json_str_field(te, "system_prompt") == "Be terse.",
		      "creating from <model>:<profile> keeps the profile system prompt");
		const JsonValue *tp = te.find("profile");
		CHECK(tp && tp->find("temperature") && near(tp->find("temperature")->as_double(), 0.2) &&
		              tp->find("enable_thinking") && tp->find("enable_thinking")->is_bool() &&
		              !tp->find("enable_thinking")->as_bool(true),
		      "creating from <model>:<profile> keeps the profile sampling defaults");

		CHECK(is_err(call("POST", "/api/create", R"({"model":"ghost","from":"nope","stream":false})"),
		             404, "nope"),
		      "unknown from -> 404");
		CHECK(is_err(call("POST", "/api/create",
		                  R"({"model":"ghost","from":"coder","adapters":["missing"],"stream":false})"),
		             400, "adapter"),
		      "unknown adapter -> 400");
		CHECK(is_err(call("POST", "/api/create",
		                  R"({"model":"ghost","from":"coder","adapters":["../evil.gguf"],"stream":false})"),
		             400, "adapter"),
		      "path-like adapter -> 400");
		for (const char *taken : {"coder", "helper", "small", "default", "coder:fast", "coder:peft"}) {
			const std::string body = std::string(R"({"model":")") + taken +
			                         R"(","from":"coder","stream":false})";
			CHECK(is_err(call("POST", "/api/create", body), 409, "cannot overwrite"),
			      ("create must not shadow base catalog name " + std::string(taken)).c_str());
		}
		for (const char *bad : {"../evil", "a/b", "bad name", "-lead", ".hidden", "a:b:c", "x\\y",
		                        "trail:"}) {
			JsonValue body = JsonValue::make_object();
			body["model"]  = bad;
			body["from"]   = "coder";
			body["stream"] = false;
			CHECK(is_err(call("POST", "/api/create", json_stringify(body)), 400,
			             "invalid custom model name"),
			      ("invalid custom model name must be rejected: " + std::string(bad)).c_str());
		}
		CHECK(call("POST", "/api/create", "{").status == 400, "malformed create body -> 400");
		CHECK(call("POST", "/api/create", "{}").status == 400, "create without model -> 400");
		CHECK(call("POST", "/api/create", R"({"model":"ghost","stream":false})").status == 400,
		      "create without from -> 400");
		CHECK(call("GET", "/api/create", "").status == 405, "GET /api/create -> 405");
		const auto names = tag_names();
		for (const char *absent : {"ghost", "../evil", "a/b", "bad name", "-lead", ".hidden"})
			CHECK(names.count(absent) == 0u,
			      ("rejected create must not register " + std::string(absent)).c_str());
	}

	/* ---- (d) listing and show for custom models never spawn a child ---- */
	{
		const int spawns_before = cluster.spawn_count.load();
		const auto names        = tag_names();
		for (const char *n : {"writer", "writer2", "bob", "chain-c", "tersely", "coder", "helper"})
			CHECK(names.count(n) == 1u, ("/api/tags lists " + std::string(n)).c_str());
		const JsonValue wt = tag_entry("writer");
		const JsonValue *wd = wt.find("details");
		CHECK(wd && json_str_field(*wd, "parent_model") == "coder" &&
		              json_str_field(wt, "custom_from") == "coder",
		      "/api/tags custom entry names its backing model");
		const JsonValue *wl = wt.find("loaded");
		CHECK(wl && wl->is_bool() && !wl->as_bool(true), "custom entry reports the unloaded base");

		auto models = call("GET", "/v1/models", "");
		CHECK(models.status == 200, "/v1/models 200");
		JsonValue mj;
		CHECK(json_parse(models.body, mj) == 0 && mj.find("data") && mj.find("data")->is_array(),
		      "/v1/models JSON");
		bool saw_writer = false;
		for (const JsonValue &m : mj.find("data")->as_array()) {
			if (json_str_field(m, "id") != "writer")
				continue;
			saw_writer = true;
			CHECK(json_str_field(m, "custom_from") == "coder" &&
			              json_str_field(m, "alias_of") == "coder",
			      "/v1/models custom entry names its backing model");
		}
		CHECK(saw_writer, "/v1/models lists the custom model");

		auto show = call("POST", "/api/show", R"({"model":"writer"})");
		CHECK(show.status == 200, ("show custom: " + show.body).c_str());
		JsonValue sj;
		CHECK(json_parse(show.body, sj) == 0 && sj.is_object(), "show JSON");
		const std::string mf = json_str_field(sj, "modelfile");
		CHECK(mf.find("FROM coder") != std::string::npos &&
		              mf.find("SYSTEM \"\"\"You are a poet.\"\"\"") != std::string::npos &&
		              mf.find("PARAMETER temperature 0.7") != std::string::npos &&
		              mf.find("ADAPTER peft") != std::string::npos,
		      ("show modelfile: " + mf).c_str());
		CHECK(json_str_field(sj, "parameters").find("top_p 0.9") != std::string::npos,
		      "show parameters carry top_p");
		const JsonValue *sd = sj.find("details");
		CHECK(sd && json_str_field(*sd, "parent_model") == "coder", "show details name the parent");

		auto show_bob = call("POST", "/api/show", R"({"name":"bob"})");
		CHECK(show_bob.status == 200, "show accepts the legacy name field");
		JsonValue bj;
		CHECK(json_parse(show_bob.body, bj) == 0, "show bob JSON");
		CHECK(json_str_field(bj, "modelfile").find("MIT-ish") == std::string::npos,
		      "ignored LICENSE never surfaces in show");

		CHECK(cluster.spawn_count.load() == spawns_before && cluster.child_for("coder") == nullptr,
		      "tags, /v1/models and show for custom models must not spawn a child");
	}

	/* ---- (e) inference through custom models reuses the base child ---- */
	{
		auto warm = call("POST", "/api/chat",
		                 R"({"model":"coder","stream":false,"messages":[{"role":"user","content":"warm"}]})");
		CHECK(warm.status == 200 && cluster.child_for("coder") != nullptr, "base model loads");
		const int spawns = cluster.spawn_count.load();

		auto w = call("POST", "/api/chat",
		              R"({"model":"writer","stream":false,"messages":[{"role":"user","content":"hi"}]})");
		CHECK(w.status == 200, ("custom chat: " + w.body).c_str());
		JsonValue wj;
		CHECK(json_parse(w.body, wj) == 0 && json_str_field(wj, "model") == "writer",
		      "response model is rewritten to the custom model name");
		const JsonValue *echo = wj.find("echo_req");
		CHECK(echo && json_str_field(*echo, "model") == "coder:peft",
		      "request is forwarded to the base model with the custom adapter selected");
		const JsonValue *msgs = echo ? echo->find("messages") : nullptr;
		CHECK(msgs && msgs->is_array() && msgs->as_array().size() == 2u &&
		              json_str_field(msgs->as_array()[0], "role") == "system" &&
		              json_str_field(msgs->as_array()[0], "content") == "You are a poet." &&
		              json_str_field(msgs->as_array()[1], "role") == "user",
		      "custom system prompt is injected ahead of the user message");
		const JsonValue *wo = echo ? echo->find("options") : nullptr;
		CHECK(wo && wo->find("temperature") && near(wo->find("temperature")->as_double(), 0.7) &&
		              wo->find("top_p") && near(wo->find("top_p")->as_double(), 0.9) &&
		              wo->find("num_predict") && wo->find("num_predict")->as_int() == 64,
		      "custom parameters are injected as request options");
		CHECK(cluster.spawn_count.load() == spawns, "custom chat reuses the base child");

		/* Client options still win over the custom defaults; no adapter => plain base id. */
		auto w2 = call("POST", "/api/chat",
		               R"({"model":"writer2","stream":false,"options":{"temperature":1.5},)"
		               R"("messages":[{"role":"user","content":"hi"}]})");
		JsonValue w2j;
		CHECK(w2.status == 200 && json_parse(w2.body, w2j) == 0 &&
		              json_str_field(w2j, "model") == "writer2",
		      "writer2 chat");
		const JsonValue *e2 = w2j.find("echo_req");
		CHECK(e2 && json_str_field(*e2, "model") == "coder" && e2->find("options") &&
		              near(e2->find("options")->find("temperature")->as_double(), 1.5),
		      "explicit request options override custom defaults");
		CHECK(e2->find("messages")->as_array()[0].find("content")->as_string() == "Be formal.",
		      "writer2 system prompt injected");

		/* Chain-merged and profile-derived models. */
		auto cc = call("POST", "/api/chat",
		               R"({"model":"chain-c","stream":false,"messages":[{"role":"user","content":"hi"}]})");
		JsonValue ccj;
		CHECK(cc.status == 200 && json_parse(cc.body, ccj) == 0, "chain-c chat");
		const JsonValue *ce = ccj.find("echo_req");
		CHECK(ce && json_str_field(*ce, "model") == "coder:peft" &&
		              ce->find("messages")->as_array()[0].find("content")->as_string() ==
		                      "You are Bob.\nStay brief." &&
		              near(ce->find("options")->find("temperature")->as_double(), 0.2) &&
		              ce->find("options")->find("top_k")->as_int() == 40,
		      "chain-merged system prompt and parameters reach the child");
		auto tc = call("POST", "/api/chat",
		               R"({"model":"tersely","stream":false,"messages":[{"role":"user","content":"hi"}]})");
		JsonValue tcj;
		CHECK(tc.status == 200 && json_parse(tc.body, tcj) == 0, "tersely chat");
		const JsonValue *te = tcj.find("echo_req");
		CHECK(te && json_str_field(*te, "model") == "coder" &&
		              te->find("messages")->as_array()[0].find("content")->as_string() == "Be terse." &&
		              te->find("think") && te->find("think")->is_bool() &&
		              !te->find("think")->as_bool(true),
		      "profile-derived system prompt and thinking default reach the child");

		/* OpenAI-compatible route sees the same overlay. */
		auto oa = call("POST", "/v1/chat/completions",
		               R"({"model":"writer","messages":[{"role":"user","content":"hi"}]})");
		JsonValue oaj;
		CHECK(oa.status == 200 && json_parse(oa.body, oaj) == 0 &&
		              json_str_field(oaj, "model") == "writer",
		      "/v1/chat/completions on a custom model");
		const JsonValue *oe = oaj.find("echo_req");
		CHECK(oe && json_str_field(*oe, "model") == "coder:peft" && oe->find("temperature") &&
		              near(oe->find("temperature")->as_double(), 0.7) &&
		              json_str_field(oe->find("messages")->as_array()[0], "role") == "system",
		      "OpenAI route applies the custom overlay");

		/* Streaming: every NDJSON line reports the custom name. */
		auto ws = call("POST", "/api/chat",
		               R"({"model":"writer","messages":[{"role":"user","content":"hi"}]})");
		CHECK(ws.status == 200, "streaming custom chat");
		const auto sl = parse_ndjson_lines(ws.body);
		CHECK(sl.size() >= 2u, "streaming custom chat emits lines");
		for (const JsonValue &l : sl)
			CHECK(json_str_field(l, "model") == "writer", "streamed model name is restored");
		CHECK(cluster.spawn_count.load() == spawns, "no child was spawned for any custom model");
	}

	/* ---- (f) /api/copy ---- */
	{
		auto c1 = call("POST", "/api/copy", R"({"source":"writer","destination":"writer-copy"})");
		CHECK(c1.status == 200 && c1.body == "{}", ("copy custom: " + c1.body).c_str());
		const JsonValue wc = manifest_entry("writer-copy");
		CHECK(json_str_field(wc, "from") == "coder" &&
		              json_str_field(wc, "system_prompt") == "You are a poet." &&
		              wc.find("adapters") && wc.find("adapters")->as_array().size() == 1u &&
		              wc.find("profile")->find("temperature") &&
		              near(wc.find("profile")->find("temperature")->as_double(), 0.7),
		      "copy of a custom model carries system, adapter and parameters");

		CHECK(call("POST", "/api/copy", R"({"source":"coder","destination":"coder-clone"})").status == 200,
		      "copy of a base model");
		const JsonValue cl = manifest_entry("coder-clone");
		CHECK(json_str_field(cl, "from") == "coder" && json_str_field(cl, "system_prompt").empty() &&
		              cl.find("adapters")->as_array().empty(),
		      "copy of a plain base model is a bare overlay");
		CHECK(call("POST", "/api/copy", R"({"source":"default","destination":"alias-clone"})").status == 200 &&
		              json_str_field(manifest_entry("alias-clone"), "from") == "coder",
		      "copy from an alias resolves to the canonical id");
		CHECK(call("POST", "/api/copy", R"({"source":"coder:fast","destination":"fast-clone"})").status == 200 &&
		              json_str_field(manifest_entry("fast-clone"), "system_prompt") == "Be terse.",
		      "copy from a profile keeps its system prompt");

		for (const char *taken : {"coder", "helper", "small", "default"}) {
			const std::string body = std::string(R"({"source":"writer","destination":")") + taken + R"("})";
			CHECK(is_err(call("POST", "/api/copy", body), 409, "cannot overwrite"),
			      ("copy must not overwrite " + std::string(taken)).c_str());
		}
		CHECK(is_err(call("POST", "/api/copy", R"({"source":"nope","destination":"x1"})"), 404, "nope"),
		      "unknown copy source -> 404");
		CHECK(is_err(call("POST", "/api/copy", R"({"source":"writer","destination":"bad/name"})"), 400,
		             "invalid destination"),
		      "invalid copy destination -> 400");
		CHECK(call("POST", "/api/copy", R"({"source":"writer"})").status == 400,
		      "copy without destination -> 400");
		CHECK(call("GET", "/api/copy", "").status == 405, "GET /api/copy -> 405");
		const auto names = tag_names();
		CHECK(names.count("x1") == 0u && names.count("writer-copy") == 1u &&
		              names.count("coder-clone") == 1u,
		      "copy results show in /api/tags");

		const int spawns = cluster.spawn_count.load();
		auto cc = call("POST", "/api/chat",
		               R"({"model":"writer-copy","stream":false,"messages":[{"role":"user","content":"hi"}]})");
		JsonValue ccj;
		CHECK(cc.status == 200 && json_parse(cc.body, ccj) == 0 &&
		              json_str_field(ccj, "model") == "writer-copy" &&
		              json_str_field(*ccj.find("echo_req"), "model") == "coder:peft",
		      "a copied model serves requests through the same base child");
		CHECK(cluster.spawn_count.load() == spawns, "copied model reuses the base child");
	}

	/* ---- (g) /api/pull ---- */
	{
		CHECK(tag_names().count("owner/tiny") == 0u, "model is not cached before the pull");
		auto pull = call("POST", "/api/pull", R"({"model":"owner/tiny"})");
		CHECK(pull.status == 200, ("streaming pull: " + pull.raw.substr(0u, 200u)).c_str());
		CHECK(lower_str(pull.headers["content-type"]).find("application/x-ndjson") != std::string::npos,
		      "streaming pull is NDJSON");
		const auto lines = parse_ndjson_lines(pull.body);
		CHECK(lines.size() >= 4u, "pull streams progress");
		CHECK(json_str_field(lines.front(), "status") == "pulling manifest", "first pull status");
		bool saw_half = false, saw_full = false;
		size_t successes = 0u;
		for (const JsonValue &l : lines) {
			CHECK(l.is_object() && !l.find("error"), "no pull line is an error");
			const std::string st = json_str_field(l, "status");
			if (st == "success")
				++successes;
			if (st.rfind("downloading", 0u) == 0u && l.find("total") && l.find("completed")) {
				CHECK(l.find("total")->as_int() == 2048, "download total");
				saw_half = saw_half || l.find("completed")->as_int() == 1024;
				saw_full = saw_full || l.find("completed")->as_int() == 2048;
			}
		}
		CHECK(saw_half && saw_full, "download progress reports completed bytes");
		CHECK(successes == 1u && json_str_field(lines.back(), "status") == "success",
		      "pull ends with exactly one success line");
		{
			std::lock_guard<std::mutex> lk(ps.mu);
			CHECK(ps.last.repo_spec == "owner/tiny" && ps.last.models_dir == models_dir &&
			              ps.last.file_pattern.empty(),
			      "pull options carry the repo and the router models_dir");
		}
		CHECK(std::filesystem::exists(models_dir + "/owner--tiny/cinder-model.json"),
		      "pulled model is cached on disk");
		CHECK(tag_names().count("owner/tiny") == 1u,
		      "pulled model is visible in /api/tags immediately after success");
		auto v1 = call("GET", "/v1/models", "");
		CHECK(v1.body.find("\"owner/tiny\"") != std::string::npos,
		      "pulled model is visible in /v1/models immediately after success");

		/* Failures: option parsing, upstream errors, both transports. */
		{
			std::lock_guard<std::mutex> lk(ps.mu);
			ps.calls = 0;
		}
		for (const char *bad : {"../etc/passwd", "/abs/path", "not a ref", "owner/repo.gguf"}) {
			JsonValue body = JsonValue::make_object();
			body["model"]  = bad;
			body["stream"] = false;
			CHECK(is_err(call("POST", "/api/pull", json_stringify(body)), 400,
			             "invalid Hugging Face model reference"),
			      ("invalid pull reference: " + std::string(bad)).c_str());
		}
		CHECK(call("POST", "/api/pull", "{}").status == 400, "pull without model -> 400");
		CHECK(call("POST", "/api/pull", "[").status == 400, "malformed pull body -> 400");
		CHECK(call("GET", "/api/pull", "").status == 405, "GET /api/pull -> 405");
		{
			std::lock_guard<std::mutex> lk(ps.mu);
			CHECK(ps.calls == 0, "invalid pulls never reach the downloader");
		}
		auto bad_plain = call("POST", "/api/pull", R"({"model":"owner/broken@v2:Q4_K_M","stream":false})");
		CHECK(is_err(bad_plain, 502, "boom"), "upstream failure maps to 502 with the reason");
		{
			std::lock_guard<std::mutex> lk(ps.mu);
			CHECK(ps.last.repo_spec == "owner/broken@v2" && ps.last.file_pattern == "Q4_K_M",
			      "revision and quant selector are split for the downloader");
		}
		auto bad_stream = call("POST", "/api/pull", R"({"model":"owner/broken"})");
		const auto bl   = parse_ndjson_lines(bad_stream.body);
		CHECK(bad_stream.status == 200 && !bl.empty() &&
		              json_str_field(bl.back(), "error").find("boom") != std::string::npos,
		      "streaming pull reports a failure as a trailing error line");
		CHECK(tag_names().count("owner/broken") == 0u, "failed pull adds nothing to the catalog");

		/* stream:false success, with a concurrent duplicate rejected while it runs. */
		ps.release.store(false);
		ps.blocked.store(false);
		ps.block_next.store(true);
		HttpResp first;
		std::thread puller([&]() {
			first = http_request(port, "POST", "/api/pull",
			                     R"({"model":"owner/other","stream":false})", auth);
		});
		const int64_t deadline = steady_ms() + 5000;
		while (!ps.blocked.load() && steady_ms() < deadline)
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		const bool saw_block = ps.blocked.load();
		auto dup_plain    = call("POST", "/api/pull", R"({"model":"owner/other","stream":false})");
		auto dup_stream   = call("POST", "/api/pull", R"({"model":"owner/other"})");
		auto dup_rev_case = call("POST", "/api/pull",
		                         R"({"model":"Owner/Other@main","stream":false})");
		auto dup_quant    = call("POST", "/api/pull",
		                         R"({"model":"owner/other:Q4_K_M.gguf","stream":false})");
		ps.release.store(true);
		puller.join();
		CHECK(saw_block, "first pull reached the downloader");
		CHECK(is_err(dup_plain, 409, "in progress"), "concurrent duplicate pull -> 409");
		CHECK(is_err(dup_stream, 409, "in progress"), "concurrent duplicate streaming pull -> 409");
		CHECK(is_err(dup_rev_case, 409, "in progress"),
		      "concurrent pull with @rev / case variant collides on normalized key -> 409");
		CHECK(is_err(dup_quant, 409, "in progress"),
		      "concurrent pull with :quant.gguf collides with active repo pull -> 409");
		{
			std::lock_guard<std::mutex> lk(ps.mu);
			CHECK(!ps.last.install_signal_handlers && static_cast<bool>(ps.last.should_cancel),
			      "router pull disables CLI signal handlers and wires disconnect cancellation");
		}
		CHECK(first.status == 200 && first.body == R"({"status":"success"})",
		      ("stream:false pull returns a single status JSON: " + first.body).c_str());
		CHECK(tag_names().count("owner/other") == 1u, "second pulled model is listed immediately");
	}

	/* ---- (h) /api/delete ---- */
	{
		CHECK(call("POST", "/api/create",
		           R"({"model":"tinychat","from":"owner/tiny","stream":false,"system":"Hi."})")
		              .status == 200,
		      "custom model on a pulled base");
		const std::string del_writer_copy = R"({"model":"writer-copy"})";

		auto noauth = http_request(port, "DELETE", "/api/delete", del_writer_copy);
		CHECK(noauth.status == 401 && !ollama_error_message(noauth.body).empty(),
		      "DELETE without credentials -> 401 Ollama envelope");
		auto xsite = http_request(port, "DELETE", "/api/delete", del_writer_copy,
		                          {{"Authorization", "Bearer k123"}, {"Sec-Fetch-Site", "cross-site"}});
		CHECK(xsite.status == 403, "cross-site DELETE without CORS opt-in -> 403");
		auto xsite_pull = http_request(port, "POST", "/api/pull", R"({"model":"owner/never"})",
		                               {{"Authorization", "Bearer k123"}, {"Sec-Fetch-Site", "cross-site"}});
		CHECK(xsite_pull.status == 403, "cross-site pull -> 403");
		CHECK(tag_names().count("writer-copy") == 1u && !manifest_entry("writer-copy").is_null(),
		      "rejected deletes changed nothing");
		CHECK(call("GET", "/api/delete", "").status == 405, "GET /api/delete -> 405");
		CHECK(call("POST", "/api/delete", del_writer_copy).status == 405, "POST /api/delete -> 405");

		/* Custom overlay: removed from the store, base untouched. */
		const int reaps = cluster.reap_count.load();
		auto d1 = call("DELETE", "/api/delete", del_writer_copy);
		CHECK(d1.status == 200 && d1.body == "{}", ("delete custom: " + d1.body).c_str());
		CHECK(tag_names().count("writer-copy") == 0u && manifest_entry("writer-copy").is_null(),
		      "deleted overlay leaves /api/tags and the manifest");
		CHECK(tag_names().count("coder") == 1u && cluster.child_for("coder") != nullptr &&
		              cluster.reap_count.load() == reaps,
		      "deleting an overlay leaves the base model and its child alone");
		CHECK(is_err(call("DELETE", "/api/delete", del_writer_copy), 404, "not found"),
		      "deleting twice -> 404");

		/* Base with a dependent overlay. */
		auto dep = call("DELETE", "/api/delete", R"({"model":"owner/tiny"})");
		CHECK(is_err(dep, 409, "tinychat"), "base with a dependent overlay -> 409 naming it");
		CHECK(std::filesystem::exists(models_dir + "/owner--tiny/cinder-model.json") &&
		              tag_names().count("owner/tiny") == 1u,
		      "blocked delete keeps the cached model");

		/* Explicit router.toml entries (by id and alias). */
		for (const char *cfgd : {"coder", "default", "helper"}) {
			const std::string body = std::string(R"({"model":")") + cfgd + R"("})";
			CHECK(is_err(call("DELETE", "/api/delete", body), 409, "router.toml"),
			      ("configured model must be protected: " + std::string(cfgd)).c_str());
		}
		CHECK(tag_names().count("coder") == 1u && tag_names().count("helper") == 1u,
		      "configured models stay listed");

		/* Cached weights backing an explicit router.toml [[models]] entry (under a different id)
		 * must NOT be deletable via the cached-model fallback. */
		{
			const std::string prot_dir = models_dir + "/acme--protected";
			std::filesystem::create_directories(prot_dir);
			{
				std::ofstream mf(prot_dir + "/cinder-model.json");
				mf << R"({"id":"acme/protected","format":"mlx","entry":".","revision":"main","total_bytes":16,"pulled_at":"2026-01-01T00:00:00Z","files":["config.json"]})";
			}
			{
				std::ofstream cf(prot_dir + "/config.json");
				cf << R"({"model_type":"qwen3"})";
			}
			RouterConfig prot_cfg = opts.config;
			RouterModelConfig pm;
			pm.id         = "protected-alias";
			pm.model_path = prot_dir; /* exercises canonical model_path match even without pm.model */
			pm.discovered = false;
			prot_cfg.models.push_back(pm);
			refresh_discovered_models_in_config(prot_cfg);
			cluster.weight_bytes_by_path[prot_dir] = 1ull * kGiB;
			std::string rerr;
			CHECK(srv->reload_config(prot_cfg, &rerr) == 0,
			      ("reload with protected cached model: " + rerr).c_str());
			auto prot_del = call("DELETE", "/api/delete", R"({"model":"acme/protected"})");
			CHECK(is_err(prot_del, 409, "router.toml"),
			      "cached weights backing explicit router.toml entry must return 409");
			CHECK(std::filesystem::exists(prot_dir + "/cinder-model.json"),
			      "protected cached weights must remain intact on disk");

			/* Also verify auxiliary draft_model_path backing an explicit router.toml entry
			 * is protected even when listed as a discovered cached model. */
			const std::string draft_dir = models_dir + "/acme--draft";
			std::filesystem::create_directories(draft_dir);
			{
				std::ofstream mf(draft_dir + "/cinder-model.json");
				mf << R"({"id":"acme/draft","format":"mlx","entry":".","revision":"main","total_bytes":16,"pulled_at":"2026-01-01T00:00:00Z","files":["config.json"]})";
			}
			{
				std::ofstream cf(draft_dir + "/config.json");
				cf << R"({"model_type":"qwen3"})";
			}
			for (auto &m : prot_cfg.models) {
				if (m.id == "protected-alias")
					m.draft_model_path = draft_dir;
			}
			refresh_discovered_models_in_config(prot_cfg);
			cluster.weight_bytes_by_path[draft_dir] = 512ull * 1024ull * 1024ull;
			CHECK(srv->reload_config(prot_cfg, &rerr) == 0,
			      ("reload with protected draft model: " + rerr).c_str());
			auto draft_del = call("DELETE", "/api/delete", R"({"model":"acme/draft"})");
			CHECK(is_err(draft_del, 409, "router.toml"),
			      "cached draft weights backing explicit router.toml entry must return 409");
			CHECK(std::filesystem::exists(draft_dir + "/cinder-model.json"),
			      "protected cached draft weights must remain intact on disk");

			/* Remove test cache dirs and restore discovered config cleanly. */
			std::filesystem::remove_all(prot_dir);
			std::filesystem::remove_all(draft_dir);
			RouterConfig restore_cfg = opts.config;
			refresh_discovered_models_in_config(restore_cfg);
			CHECK(srv->reload_config(restore_cfg, &rerr) == 0,
			      ("restore config after prot check: " + rerr).c_str());
		}

		CHECK(is_err(call("DELETE", "/api/delete", R"({"model":"nope"})"), 404, "nope"),
		      "unknown model -> 404");
		CHECK(call("DELETE", "/api/delete", "{}").status == 400, "delete without model -> 400");

		/* Once the dependent is gone, the pulled model can be removed. */
		CHECK(call("DELETE", "/api/delete", R"({"model":"tinychat"})").status == 200, "delete tinychat");
		auto d2 = call("DELETE", "/api/delete", R"({"model":"owner/tiny"})");
		CHECK(d2.status == 200 && d2.body == "{}", ("delete cached: " + d2.body).c_str());
		CHECK(!std::filesystem::exists(models_dir + "/owner--tiny") &&
		              tag_names().count("owner/tiny") == 0u &&
		              call("GET", "/v1/models", "").body.find("\"owner/tiny\"") == std::string::npos,
		      "deleted cached model leaves disk, /api/tags and /v1/models");

		/* A loaded discovered model is unloaded before its directory is removed. */
		auto chat = call("POST", "/api/chat",
		                 R"({"model":"owner/other","stream":false,"messages":[{"role":"user","content":"hi"}]})");
		CHECK(chat.status == 200 && cluster.child_for("owner/other") != nullptr,
		      ("discovered model loads: " + chat.body).c_str());
		const int reaps_before = cluster.reap_count.load();
		auto d3 = call("DELETE", "/api/delete", R"({"model":"owner/other"})");
		CHECK(d3.status == 200 && d3.body == "{}", ("delete loaded: " + d3.body).c_str());
		CHECK(cluster.reap_count.load() > reaps_before && cluster.child_for("owner/other") == nullptr,
		      "delete stops the loaded child");
		CHECK(!std::filesystem::exists(models_dir + "/owner--other") &&
		              tag_names().count("owner/other") == 0u,
		      "loaded model removed from disk and /api/tags");
		CHECK(call("POST", "/api/chat",
		           R"({"model":"owner/other","stream":false,"messages":[{"role":"user","content":"hi"}]})")
		                      .status == 404,
		      "deleted model no longer routes");
	}

	/* ---- (i) custom models survive a restart ---- */
	{
		srv->stop();
		srv.reset();
		cluster2.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
		cluster2.weight_bytes_by_path["/mock/hip.gguf"]   = 14ull * kGiB;
		srv = std::make_unique<CinderRouterServer>(InstallPaths{}, opts, cluster2.make_ops());
		CHECK(srv->start(&err) == 0, ("restart failed: " + err).c_str());
		port = srv->bound_port();
		const int spawns = cluster2.spawn_count.load();

		const auto names = tag_names();
		for (const char *n : {"writer", "writer2", "bob", "chain-c", "tersely", "coder-clone",
		                      "alias-clone", "fast-clone"})
			CHECK(names.count(n) == 1u, ("custom model survives restart: " + std::string(n)).c_str());
		for (const char *gone : {"writer-copy", "tinychat"})
			CHECK(names.count(gone) == 0u, ("deleted model stays deleted: " + std::string(gone)).c_str());
		auto show = call("POST", "/api/show", R"({"model":"chain-c"})");
		JsonValue sj;
		CHECK(show.status == 200 && json_parse(show.body, sj) == 0 &&
		              json_str_field(sj, "modelfile").find("FROM coder") != std::string::npos &&
		              json_str_field(sj, "modelfile").find("You are Bob.") != std::string::npos,
		      "/api/show answers for a restored custom model");
		CHECK(cluster2.spawn_count.load() == spawns, "restored listings spawn nothing");
		struct stat st{};
		CHECK(::stat(manifest.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
		      "manifest keeps 0600 permissions");

		auto chat = call("POST", "/api/chat",
		                 R"({"model":"writer","stream":false,"messages":[{"role":"user","content":"hi"}]})");
		JsonValue cj;
		CHECK(chat.status == 200 && json_parse(chat.body, cj) == 0 &&
		              json_str_field(cj, "model") == "writer" &&
		              json_str_field(*cj.find("echo_req"), "model") == "coder:peft",
		      "restored custom model serves requests");
	}

	srv->stop();
	srv.reset();
	std::filesystem::remove_all(root);
	std::printf("[PASS] test_ollama_lifecycle_routes\n");
	return true;
}

/* Fake power backend with a clock that only moves when the test advances it, so the keep-awake grace window is
 * deterministic: a held assertion survives until the clock passes the release deadline. */
struct FakePower {
	std::atomic<int> acquires{0};
	std::atomic<int> releases{0};
	std::atomic<int64_t> clock{1000};
	std::mutex mu;
	std::string last_reason;

	KeepAwakeOps ops()
	{
		KeepAwakeOps o;
		o.acquire = [this](std::string_view reason, uint32_t &out_id, std::string *) {
			{
				std::lock_guard<std::mutex> lk(mu);
				last_reason.assign(reason);
			}
			out_id = 500u + static_cast<uint32_t>(++acquires);
			return true;
		};
		o.release = [this](uint32_t) { ++releases; };
		o.now_ms = [this] { return clock.load(); };
		return o;
	}
};

bool router_keep_awake_flag(uint16_t port, bool &out)
{
	auto r = http_request(port, "GET", "/v1/status");
	JsonValue j;
	if (r.status != 200 || json_parse(r.body, j) != 0)
		return false;
	const JsonValue *v = j.find("keep_awake_active");
	if (!v || !v->is_bool())
		return false;
	out = v->as_bool();
	return true;
}

int router_keep_awake_metric(uint16_t port)
{
	auto r = http_request(port, "GET", "/metrics");
	if (r.status != 200)
		return -1;
	if (r.body.find("# TYPE cinder_router_keep_awake_active gauge\n") == std::string::npos)
		return -1;
	if (r.body.find("cinder_router_keep_awake_active 1\n") != std::string::npos)
		return 1;
	if (r.body.find("cinder_router_keep_awake_active 0\n") != std::string::npos)
		return 0;
	return -1;
}

bool test_router_keep_awake_lifecycle()
{
	/* Enabled: idle holds nothing, an in-flight request holds the assertion, grace expiry releases it. */
	{
		MockCluster cluster;
		FakePower power;
		RouterServerOptions opts;
		opts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
		opts.enable_daemon_telemetry = false;
		opts.keep_awake_grace_ms = 60u;
		opts.keep_awake_ops = power.ops();

		CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
		std::string err;
		CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
		const uint16_t port = srv.bound_port();

		bool flag = true;
		CHECK(router_keep_awake_flag(port, flag) && !flag,
		      "idle router reports keep_awake_active=false");
		CHECK(router_keep_awake_metric(port) == 0, "idle router metric is 0");
		CHECK(http_request(port, "GET", "/health").status == 200, "health ok");
		CHECK(http_request(port, "GET", "/v1/models").status == 200, "models ok");
		CHECK(power.acquires == 0,
		      "health, models, status and metrics never take the assertion");

		std::thread slow_req([&]() {
			(void)http_request(port, "POST", "/v1/chat/completions",
			                   "{\"model\":\"coder\",\"slow_hold\":true}");
		});
		struct Joiner {
			CinderRouterServer *srv;
			std::shared_ptr<MockChildServer> child;
			std::thread &t;
			~Joiner()
			{
				if (child)
					child->release_slow_hold.store(true);
				if (t.joinable())
					t.join();
			}
		} joiner{&srv, nullptr, slow_req};
		std::shared_ptr<MockChildServer> child;
		for (int i = 0; i < 300; ++i) {
			child = cluster.child_for("coder");
			if (child && child->slow_hold_active.load())
				break;
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
		}
		CHECK(child && child->slow_hold_active.load(), "slow request reached the child");
		joiner.child = child;
		CHECK(power.acquires == 1, "active request took exactly one assertion");
		CHECK(router_keep_awake_flag(port, flag) && flag,
		      "active request reports keep_awake_active=true");
		CHECK(router_keep_awake_metric(port) == 1, "active request metric is 1");
		{
			std::lock_guard<std::mutex> lk(power.mu);
			CHECK(power.last_reason == "Cinder router active request",
			      "assertion reason names the router");
		}

		child->release_slow_hold.store(true);
		slow_req.join();
		CHECK(router_keep_awake_flag(port, flag) && flag,
		      "assertion survives the grace window");
		CHECK(router_keep_awake_metric(port) == 1, "metric stays 1 during grace");
		CHECK(power.releases == 0, "no release before grace expiry");

		power.clock += 61;
		bool released = false;
		for (int i = 0; i < 300 && !released; ++i) {
			released = power.releases == 1;
			if (!released)
				std::this_thread::sleep_for(std::chrono::milliseconds(10));
		}
		CHECK(released, "assertion released after grace expiry");
		CHECK(router_keep_awake_flag(port, flag) && !flag,
		      "status false after grace expiry");
		CHECK(router_keep_awake_metric(port) == 0, "metric 0 after grace expiry");
		srv.stop();
	}

	/* Disabled via config (keep_awake = false / --no-keep-awake): never acquires, still reports false. */
	{
		MockCluster cluster;
		FakePower power;
		RouterServerOptions opts;
		opts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
		opts.config.keep_awake = false;
		opts.enable_daemon_telemetry = false;
		opts.keep_awake_grace_ms = 60u;
		opts.keep_awake_ops = power.ops();

		CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
		std::string err;
		CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
		const uint16_t port = srv.bound_port();
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder\",\"messages\":[{\"role\":\"user\","
		                      "\"content\":\"hi\"}]}");
		CHECK(r.status == 200, "chat succeeds with keep-awake disabled");
		bool flag = true;
		CHECK(router_keep_awake_flag(port, flag) && !flag, "disabled router reports false");
		CHECK(router_keep_awake_metric(port) == 0, "disabled router metric is 0");
		CHECK(power.acquires == 0, "disabled router never takes the assertion");
		srv.stop();
	}

	/* CLI flags and router.toml key. */
	{
		RouterCliOverrides ov;
		std::string err;
		CHECK(parse_router_cli_args({"--router"}, ov, err) == 0 &&
		              !ov.keep_awake.has_value(),
		      "keep_awake override absent by default");
		RouterCliOverrides off;
		CHECK(parse_router_cli_args({"--router", "--no-keep-awake"}, off, err) == 0 &&
		              off.keep_awake.has_value() && !*off.keep_awake,
		      "--no-keep-awake parsed");
		RouterCliOverrides on;
		CHECK(parse_router_cli_args({"--router", "--no-keep-awake", "--keep-awake"}, on,
		                            err) == 0 &&
		              on.keep_awake.has_value() && *on.keep_awake,
		      "--keep-awake parsed (last wins)");

		const std::string root = make_temp_dir("cinder-router-keep-awake");
		CHECK(!root.empty(), "mkdtemp");
		auto load = [&](const std::string &name, const std::string &body, RouterConfig &cfg,
		                std::string &e) {
			write_file_str(root + "/" + name, body);
			return load_router_config(root + "/" + name, root, false, cfg, &e);
		};
		RouterConfig def_cfg;
		CHECK(def_cfg.keep_awake, "RouterConfig keep_awake defaults to true");
		RouterConfig cfg_off;
		CHECK(load("off.toml", "[router]\ndiscover_cache = false\nkeep_awake = false\n",
		           cfg_off, err) == 0,
		      err.c_str());
		CHECK(!cfg_off.keep_awake, "[router] keep_awake = false parsed");
		RouterConfig cfg_bad;
		CHECK(load("bad.toml", "[router]\ndiscover_cache = false\nkeep_awake = \"no\"\n",
		           cfg_bad, err) != 0,
		      "non-boolean keep_awake rejected");
		std::filesystem::remove_all(root);
	}

	/* Router-managed children never duplicate the power assertion. */
	{
		RouterConfig cfg = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
		const std::vector<std::string> argv =
			build_child_serve_args(cfg.models[1], FitPlan{}, "/tmp/port");
		CHECK(std::find(argv.begin(), argv.end(), "--no-keep-awake") != argv.end(),
		      "child serve argv carries --no-keep-awake");
		CHECK(std::find(argv.begin(), argv.end(), "--keep-awake") == argv.end(),
		      "child serve argv never enables keep-awake");
	}

	std::printf("[PASS] test_router_keep_awake_lifecycle\n");
	return true;
}

bool test_auto_disagg_router_config()
{
	const std::string root = make_temp_dir("cinder-router-auto-disagg");
	CHECK(!root.empty(), "mkdtemp");
	const std::string m_a = root + "/a.gguf";
	const std::string m_b = root + "/b.gguf";
	write_file_str(m_a, "dummy");
	write_file_str(m_b, "dummy");

	const std::string toml = "[router]\n"
	                         "discover_cache = false\n"
	                         "auto_policy = \"prefill-first\"\n"
	                         "auto_disagg = true\n"
	                         "\n"
	                         "[[models]]\n"
	                         "id = \"inherit\"\n"
	                         "model = \"" +
	                         m_a +
	                         "\"\n"
	                         "\n"
	                         "[[models]]\n"
	                         "id = \"override\"\n"
	                         "model = \"" +
	                         m_b +
	                         "\"\n"
	                         "auto_policy = \"metal-first\"\n"
	                         "auto_disagg = false\n";
	write_file_str(root + "/router.toml", toml);

	RouterConfig cfg;
	std::string err;
	CHECK(load_router_config(root + "/router.toml", root, false, cfg, &err) == 0, err.c_str());
	CHECK(cfg.auto_policy == AutoPolicy::PrefillFirst, "router auto_policy=prefill-first");
	CHECK(cfg.auto_disagg, "router auto_disagg=true");
	CHECK(cfg.models.size() == 2u, "2 models loaded");
	CHECK(!cfg.models[0].auto_disagg.has_value(),
	      "unset per-model auto_disagg remains nullopt so router CLI/reload overrides apply");
	CHECK(cfg.models[1].auto_disagg.has_value() && !*cfg.models[1].auto_disagg,
	      "overridden model gets auto_disagg=false");
	CHECK(cfg.models[1].auto_policy.has_value() &&
	              *cfg.models[1].auto_policy == AutoPolicy::MetalFirst,
	      "overridden model gets auto_policy=metal-first");

	/* Router CLI parsing for --auto-disagg / --no-auto-disagg and CINDER_AUTO_DISAGG env. */
	{
		RouterCliOverrides ov_on, ov_off;
		std::string perr;
		CHECK(parse_router_cli_args({"--router", "--auto-disagg"}, ov_on, perr) == 0 &&
		              ov_on.auto_disagg.has_value() && *ov_on.auto_disagg,
		      "router CLI parses --auto-disagg");
		CHECK(parse_router_cli_args({"--router", "--auto-disagg", "--no-auto-disagg"},
		                            ov_off, perr) == 0 &&
		              ov_off.auto_disagg.has_value() && !*ov_off.auto_disagg,
		      "router CLI parses --no-auto-disagg");

		RouterConfig env_cfg;
		setenv("CINDER_AUTO_DISAGG", "1", 1);
		const int rc_env = load_router_config("", root, false, env_cfg, &perr);
		unsetenv("CINDER_AUTO_DISAGG");
		CHECK(rc_env == 0 && env_cfg.auto_disagg,
		      "CINDER_AUTO_DISAGG=1 enables router auto_disagg");

		write_file_str(
			root + "/bad_extra.toml",
			"[router]\ndiscover_cache = false\n[[models]]\nid = \"bad\"\nmodel = \"" +
				m_a + "\"\nextra_args = [\"--no-auto-disagg\"]\n");
		RouterConfig bad_cfg;
		CHECK(load_router_config(root + "/bad_extra.toml", root, false, bad_cfg, &perr) !=
		              0,
		      "reserved --no-auto-disagg in extra_args rejected");
	}

	/* DevicePoolManager inherits router auto_disagg for generation models and keeps aux roles
	 * (Embed) Metal-first without disaggregation under prefill-first. */
	{
		MockCluster cluster;
		cluster.weight_bytes_by_path[m_a] = 8ull * kGiB;
		cluster.weight_bytes_by_path[m_b] = 2ull * kGiB;

		RouterConfig pcfg;
		pcfg.models_dir = root;
		pcfg.auto_policy = AutoPolicy::PrefillFirst;
		pcfg.auto_disagg = true;

		RouterModelConfig gen;
		gen.id = "gen";
		gen.model = m_a;
		gen.model_path = m_a;
		gen.mode_auto = true;
		gen.context_len = 4096u;
		pcfg.models.push_back(gen);

		RouterModelConfig emb;
		emb.id = "emb";
		emb.model = m_b;
		emb.model_path = m_b;
		emb.mode_auto = true;
		emb.role = RouterModelRole::Embed;
		emb.context_len = 2048u;
		pcfg.models.push_back(emb);

		std::string perr;
		DevicePoolManager pool(cluster.make_ops());
		CHECK(pool.init(pcfg, &perr) == 0, perr.c_str());

		AcquireResult r_gen = pool.acquire("gen", 1000u);
		CHECK(r_gen.ok() && r_gen.plan.chosen_mode == FitExecMode::PrefillDecode,
		      "generation model under prefill-first acquires PrefillDecode");
		r_gen.lease.release();

		AcquireResult r_emb = pool.acquire("emb", 1000u);
		CHECK(r_emb.ok() && r_emb.plan.chosen_mode == FitExecMode::SingleMetal,
		      "embed aux role under prefill-first stays SingleMetal");
		r_emb.lease.release();
	}

	/* Child serve args forward planned prefill/decode GPUs and split_layer, while omitting
	 * host-default resolved_pd_min_prompt_tokens so the child resolves per-model calibration. */
	{
		FitPlan plan;
		plan.fits = true;
		plan.chosen_mode = FitExecMode::PrefillAccel;
		plan.first_gpu = GpuChoice::Metal;
		plan.second_gpu = GpuChoice::Hip;
		plan.split_layer = 12u;
		plan.resolved_context_len = 8192u;
		plan.resolved_pd_min_prompt_tokens = 384u;

		const std::vector<std::string> argv =
			build_child_serve_args(cfg.models[0], plan, "/tmp/port");
		auto has_pair = [&](const std::string &k, const std::string &v) {
			for (size_t i = 0; i + 1 < argv.size(); ++i) {
				if (argv[i] == k && argv[i + 1] == v)
					return true;
			}
			return false;
		};
		CHECK(has_pair("--mode", "prefill-accel"), "child --mode prefill-accel");
		CHECK(has_pair("--prefill-gpu", "metal"), "child --prefill-gpu metal");
		CHECK(has_pair("--decode-gpu", "hip"), "child --decode-gpu hip");
		CHECK(has_pair("--split-layer", "12"), "child --split-layer 12");
		CHECK(std::find(argv.begin(), argv.end(), "--pd-min-prompt-tokens") == argv.end(),
		      "unset model pd_min_prompt_tokens is not shadowed by host-default plan "
		      "value");

		/* Explicit model pd_min_prompt_tokens IS forwarded to child serve. */
		RouterModelConfig m_exp = cfg.models[0];
		m_exp.pd_min_prompt_tokens = 1024u;
		const std::vector<std::string> argv2 =
			build_child_serve_args(m_exp, plan, "/tmp/port");
		auto has_pair2 = [&](const std::string &k, const std::string &v) {
			for (size_t i = 0; i + 1 < argv2.size(); ++i) {
				if (argv2[i] == k && argv2[i + 1] == v)
					return true;
			}
			return false;
		};
		CHECK(has_pair2("--pd-min-prompt-tokens", "1024"),
		      "explicit pd_min_prompt_tokens forwarded to child serve");
	}

	std::filesystem::remove_all(root);
	std::printf("[PASS] test_auto_disagg_router_config\n");
	return true;
}

bool test_rfc9112_smuggling_rejection()
{
	MockCluster cluster;
	RouterServerOptions sopts;
	sopts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	sopts.api_key = "secret";
	sopts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, sopts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::string host = "127.0.0.1:" + std::to_string(port);

	/* 1. Colon-less header line -> 400 */
	{
		const std::string req = "GET /health HTTP/1.1\r\n"
		                        "Host: " +
		                        host +
		                        "\r\n"
		                        "BadHeaderLine\r\n"
		                        "Connection: close\r\n\r\n";
		CHECK(raw_http_status(port, req) == 400, "colon-less header line must return 400");
	}

	/* 2. Combined Transfer-Encoding: chunked + Content-Length -> 400 */
	{
		const std::string req = "POST /v1/chat/completions HTTP/1.1\r\n"
		                        "Host: " +
		                        host +
		                        "\r\n"
		                        "Authorization: Bearer secret\r\n"
		                        "Transfer-Encoding: chunked\r\n"
		                        "Content-Length: 4\r\n"
		                        "Connection: close\r\n\r\n"
		                        "0\r\n\r\n";
		CHECK(raw_http_status(port, req) == 400,
		      "combined Transfer-Encoding + Content-Length must return 400");
	}

	/* 3. Non-chunked Transfer-Encoding: x-chunked -> 400 or 501 */
	{
		const std::string req = "POST /v1/chat/completions HTTP/1.1\r\n"
		                        "Host: " +
		                        host +
		                        "\r\n"
		                        "Authorization: Bearer secret\r\n"
		                        "Transfer-Encoding: x-chunked\r\n"
		                        "Connection: close\r\n\r\n"
		                        "0\r\n\r\n";
		const int st = raw_http_status(port, req);
		CHECK(st == 400 || st == 501,
		      "non-chunked Transfer-Encoding: x-chunked must return 400 or 501");
	}

	/* 4. Bare LF line endings -> 400 */
	{
		const std::string req = "GET /health HTTP/1.1\n"
		                        "Host: " +
		                        host +
		                        "\n"
		                        "Connection: close\n\n";
		CHECK(raw_http_status(port, req) == 400, "bare LF request headers must return 400");
	}

	srv.stop();
	std::printf("[PASS] test_rfc9112_smuggling_rejection\n");
	return true;
}

bool test_upstream_malformed_response_headers_return_502()
{
	MockCluster cluster;
	RouterServerOptions sopts;
	sopts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	sopts.api_key = "secret";
	sopts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, sopts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer secret"},
	};

	CHECK(http_request(port, "POST", "/v1/chat/completions",
	                   "{\"model\":\"coder\",\"messages\":[]}", auth)
	                      .status == 200,
	      "initial coder request succeeds");
	auto child = cluster.child_for("coder");
	CHECK(child != nullptr, "coder child running");

	/* 1. Colon-less header line from upstream child -> 502 model_server_failed */
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
					       "MalformedHeaderWithoutColon\r\n"
					       "Content-Type: application/json\r\n"
					       "Content-Length: 2\r\n\r\n{}";
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder\",\"messages\":[]}", auth);
		CHECK(r.status == 502, "colon-less upstream header must return 502");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_server_failed",
		      "colon-less upstream header must yield model_server_failed");
	}

	/* 2. Combined Transfer-Encoding + Content-Length from upstream child -> 502 */
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
					       "Content-Type: application/json\r\n"
					       "Transfer-Encoding: chunked\r\n"
					       "Content-Length: 2\r\n\r\n0\r\n\r\n";
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder\",\"messages\":[]}", auth);
		CHECK(r.status == 502, "combined upstream TE+CL headers must return 502");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_server_failed",
		      "combined upstream TE+CL headers must yield model_server_failed");
	}

	/* 3. Oversized upstream response headers (> kMaxHttpHeaderBytes) -> 502 */
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\nX-Pad: " +
		                               std::string(http::kMaxHttpHeaderBytes + 64u, 'a') +
		                               "\r\nContent-Length: 2\r\n\r\n{}";
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder\",\"messages\":[]}", auth);
		CHECK(r.status == 502, "oversized upstream response headers must return 502");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_server_failed",
		      "oversized upstream response headers must yield model_server_failed");
	}

	srv.stop();
	std::printf("[PASS] test_upstream_malformed_response_headers_return_502\n");
	return true;
}

bool test_multiline_sse_model_rewrite_and_response_id_capture()
{
	MockCluster cluster;
	RouterServerOptions opts;
	opts.config = make_base_config("/mock/metal.gguf", "/mock/hip.gguf");
	opts.api_key = "external-secret";
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/metal.gguf"] = 3ull * kGiB;
	cluster.weight_bytes_by_path["/mock/hip.gguf"] = 14ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer external-secret"},
	};

	/* Warm up coder child */
	auto warm = http_request(port, "POST", "/v1/chat/completions",
	                         "{\"model\":\"coder\",\"messages\":[]}", auth);
	CHECK(warm.status == 200, "warmup must succeed");
	auto child = cluster.child_for("coder");
	CHECK(child != nullptr, "coder mock child must exist");

	/* 1. Upstream child emits a two-line data: SSE event with "model":"internal" -> rewritten to "coder:fast" */
	{
		const std::string sse = "event: message\n"
					"data: {\"id\":\"chat-1\",\"model\":\"internal\",\n"
					"data: \"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
					"data: [DONE]\n\n";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Content-Length: " +
		                               std::to_string(sse.size()) +
		                               "\r\n"
		                               "Connection: close\r\n\r\n" +
		                               sse;
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder:fast\",\"stream\":true,\"messages\":[]}",
		                      auth);
		CHECK(r.status == 200, "multiline SSE chat must return 200");
		CHECK(r.body.find("event: message\n") != std::string::npos,
		      "SSE event: field must be preserved across rewrite");
		CHECK(r.body.find("\"model\":\"coder:fast\"") != std::string::npos,
		      "two-line data: SSE event model must be rewritten to coder:fast");
		CHECK(r.body.find("\"model\":\"internal\"") == std::string::npos,
		      "original internal model must not leak after rewrite");
	}

	/* 2. Upstream child emits a two-line data: Responses response.created event -> response ID captured */
	{
		const std::string sse =
			"event: response.created\n"
			"data: {\"type\":\"response.created\",\n"
			"data: \"response\":{\"id\":\"resp_ml_42\",\"model\":\"internal\"}}\n\n"
			"data: [DONE]\n\n";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Content-Length: " +
		                               std::to_string(sse.size()) +
		                               "\r\n"
		                               "Connection: close\r\n\r\n" +
		                               sse;
	}
	{
		auto r = http_request(port, "POST", "/v1/responses",
		                      "{\"model\":\"coder:fast\",\"stream\":true,\"input\":\"hi\"}",
		                      auth);
		CHECK(r.status == 200, "multiline SSE /v1/responses must return 200");
		CHECK(r.body.find("\"model\":\"coder:fast\"") != std::string::npos,
		      "two-line Responses SSE response.model must be rewritten to coder:fast");
		auto g = http_request(port, "GET", "/v1/responses/resp_ml_42", "", auth);
		CHECK(g.status == 200,
		      "router must capture response ID from two-line data: SSE event");
	}

	/* 3. SSE keep-alive comment reaches downstream before first data event when rewriting */
	{
		const std::string sse = ": keep-alive\n\n"
					"data: {\"id\":\"chat-ka\",\"model\":\"internal\","
					"\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
					"data: [DONE]\n\n";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Content-Length: " +
		                               std::to_string(sse.size()) +
		                               "\r\n"
		                               "Connection: close\r\n\r\n" +
		                               sse;
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder:fast\",\"stream\":true,\"messages\":[]}",
		                      auth);
		CHECK(r.status == 200, "keep-alive SSE chat must return 200");
		const size_t ka_pos = r.body.find(": keep-alive\n");
		const size_t data_pos = r.body.find("data: {");
		CHECK(ka_pos != std::string::npos,
		      "SSE keep-alive comment must be preserved during model rewrite");
		CHECK(data_pos != std::string::npos && ka_pos < data_pos,
		      "SSE keep-alive comment must precede first data event");
		CHECK(r.body.find("\"model\":\"coder:fast\"") != std::string::npos,
		      "model must still be rewritten after keep-alive comment");
	}

	/* 4. Leading empty data: line in multiline SSE for both model rewrite and Responses ID */
	{
		const std::string sse = "data:\n"
					"data: {\"id\":\"chat-empty-lead\",\"model\":\"internal\","
					"\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"
					"data: [DONE]\n\n";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Content-Length: " +
		                               std::to_string(sse.size()) +
		                               "\r\n"
		                               "Connection: close\r\n\r\n" +
		                               sse;
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder:fast\",\"stream\":true,\"messages\":[]}",
		                      auth);
		CHECK(r.status == 200, "leading empty data: chat SSE must return 200");
		CHECK(r.body.find("\"model\":\"coder:fast\"") != std::string::npos,
		      "leading empty data: line must still allow model rewrite");
		CHECK(r.body.find("\"model\":\"internal\"") == std::string::npos,
		      "internal model must not leak with leading empty data: line");
	}
	{
		const std::string sse =
			"event: response.created\n"
			"data:\n"
			"data: {\"type\":\"response.created\","
			"\"response\":{\"id\":\"resp_lead_empty\",\"model\":\"internal\"}}\n\n"
			"data: [DONE]\n\n";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Content-Length: " +
		                               std::to_string(sse.size()) +
		                               "\r\n"
		                               "Connection: close\r\n\r\n" +
		                               sse;
	}
	{
		auto r = http_request(port, "POST", "/v1/responses",
		                      "{\"model\":\"coder:fast\",\"stream\":true,\"input\":\"hi\"}",
		                      auth);
		CHECK(r.status == 200, "leading empty data: Responses SSE must return 200");
		CHECK(r.body.find("\"model\":\"coder:fast\"") != std::string::npos,
		      "leading empty data: line must allow Responses model rewrite");
		auto g = http_request(port, "GET", "/v1/responses/resp_lead_empty", "", auth);
		CHECK(g.status == 200,
		      "router must capture response ID after leading empty data: line");
	}

	/* 5. Truncated Responses SSE (CL and chunked) must NOT record route or emit 0\r\n\r\n */
	{
		const std::string sse =
			"event: response.created\n"
			"data: {\"type\":\"response.created\","
			"\"response\":{\"id\":\"resp_trunc_cl\",\"model\":\"internal\"}}\n\n";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Content-Length: " +
		                               std::to_string(sse.size() + 128u) +
		                               "\r\n"
		                               "Connection: close\r\n\r\n" +
		                               sse;
	}
	{
		auto r = http_request(port, "POST", "/v1/responses",
		                      "{\"model\":\"coder\",\"stream\":true,\"input\":\"hi\"}",
		                      auth);
		CHECK(r.raw.find("\r\n0\r\n\r\n") == std::string::npos,
		      "truncated CL Responses SSE must not emit downstream chunked terminator");
		auto g = http_request(port, "GET", "/v1/responses/resp_trunc_cl", "", auth);
		CHECK(g.status == 404, "truncated CL Responses SSE must not record response route");
	}
	{
		const std::string sse =
			"event: response.created\n"
			"data: {\"type\":\"response.created\","
			"\"response\":{\"id\":\"resp_trunc_ck\",\"model\":\"internal\"}}\n\n";
		char hex[32];
		std::snprintf(hex, sizeof(hex), "%zx", sse.size());
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Transfer-Encoding: chunked\r\n"
		                               "Connection: close\r\n\r\n" +
		                               std::string(hex) + "\r\n" + sse + "\r\n";
	}
	{
		auto r = http_request(port, "POST", "/v1/responses",
		                      "{\"model\":\"coder:fast\",\"stream\":true,\"input\":\"hi\"}",
		                      auth);
		CHECK(r.raw.find("\r\n0\r\n\r\n") == std::string::npos,
		      "truncated chunked Responses SSE must not emit downstream chunked "
		      "terminator");
		auto g = http_request(port, "GET", "/v1/responses/resp_trunc_ck", "", auth);
		CHECK(g.status == 404,
		      "truncated chunked Responses SSE must not record response route");
	}

	/* 6. Router SSE rewriting preserves retry:, standalone id:, and explicit empty id:. */
	{
		const std::string sse = "retry: 2500\n\n"
					"id: ctrl-1\n\n"
					"id:\n\n"
					"event: delta\n"
					"id:\n"
					"retry: 5000\n"
					"data: "
					"{\"id\":\"cmpl-1\",\"model\":\"internal\",\"choices\":[{"
					"\"delta\":{\"content\":\"ok\"}}]}\n\n"
					"id: ev-2\n"
					"data: "
					"{\"id\":\"cmpl-2\",\"model\":\"internal\",\"choices\":[{"
					"\"delta\":{\"content\":\"!\"}}]}\n\n"
					"data: [DONE]\n\n";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 200 OK\r\n"
		                               "Content-Type: text/event-stream; charset=utf-8\r\n"
		                               "Content-Length: " +
		                               std::to_string(sse.size()) +
		                               "\r\n"
		                               "Connection: close\r\n\r\n" +
		                               sse;
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder:fast\",\"stream\":true,\"messages\":[]}",
		                      auth);
		CHECK(r.status == 200, "SSE control-field rewrite must return 200");
		const std::string expected = "retry: 2500\n\n"
					     "id: ctrl-1\n\n"
					     "id:\n\n"
					     "event: delta\n"
					     "id:\n"
					     "retry: 5000\n"
					     "data: "
					     "{\"id\":\"cmpl-1\",\"model\":\"coder:fast\","
					     "\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"
					     "id: ev-2\n"
					     "data: "
					     "{\"id\":\"cmpl-2\",\"model\":\"coder:fast\","
					     "\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n"
					     "data: [DONE]\n\n";
		CHECK(r.body == expected, "router SSE rewriting must preserve retry, "
		                          "standalone/empty id, and omit absent fields");
	}

	/* 7. JSON response carrying a text/event-stream parameter is NOT misclassified as SSE. */
	{
		const std::string body =
			"{\"id\":\"cmpl-json\",\"model\":\"internal\",\"choices\":[]}";
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override =
			"HTTP/1.1 200 OK\r\n"
			"Content-Type: application/json; profile=\"text/event-stream\"\r\n"
			"Content-Length: " +
			std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
	}
	{
		auto r = http_request(port, "POST", "/v1/chat/completions",
		                      "{\"model\":\"coder:fast\",\"stream\":false,\"messages\":[]}",
		                      auth);
		CHECK(r.status == 200, "JSON with text/event-stream parameter must return 200");
		CHECK(r.body.find("\"cmpl-json\"") != std::string::npos &&
		              r.body.find("\"model\":\"coder:fast\"") != std::string::npos,
		      "JSON with text/event-stream parameter must preserve body and rewrite model");
	}

	srv.stop();
	std::printf("[PASS] test_multiline_sse_model_rewrite_and_response_id_capture\n");
	return true;
}

bool test_observer_telemetry_proxy_routes()
{
	MockCluster cluster;
	RouterConfig cfg;
	cfg.host = "127.0.0.1";
	cfg.port = 0u;
	cfg.auto_policy = AutoPolicy::HipFirst;
	cfg.discover_cache = false;
	cfg.max_loaded = 4u;
	cfg.idle_ttl_sec = 600u;
	cfg.load_wait_timeout_sec = 5u;
	cfg.shutdown_timeout_sec = 3u;

	RouterModelConfig m1;
	m1.id = "org/m1";
	m1.model = "/mock/org-m1.gguf";
	m1.model_path = "/mock/org-m1.gguf";
	m1.aliases = {"m1-alias"};
	m1.mode_auto = false;
	m1.mode = FitExecMode::SingleMetal;
	m1.pin = false;
	RouterProfile fast;
	fast.name = "fast";
	m1.profiles.push_back(fast);
	cfg.models.push_back(m1);

	RouterServerOptions opts;
	opts.config = cfg;
	opts.api_key = "obs-secret";
	opts.enable_daemon_telemetry = false;
	cluster.weight_bytes_by_path["/mock/org-m1.gguf"] = 3ull * kGiB;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	std::string err;
	CHECK(srv.start(&err) == 0, ("start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer obs-secret"}};

	/* 1. Auth enforcement on observer routes */
	CHECK(http_request(port, "GET", "/slots?model=org%2Fm1").status == 401,
	      "unauthenticated GET /slots must return 401");
	CHECK(http_request(port, "GET", "/v1/status?model=org%2Fm1").status == 401,
	      "unauthenticated GET /v1/status?model=... must return 401");
	CHECK(http_request(port, "GET", "/metrics?model=org%2Fm1").status == 401,
	      "unauthenticated GET /metrics?model=... must return 401");

	/* 2. Missing/empty model / non-GET on /slots, /v1/status, /metrics; unknown model */
	for (const char *path : {"/slots", "/slots?model=", "/slots?model", "/v1/status?model=",
	                         "/v1/status?model", "/metrics?model=", "/metrics?model"}) {
		auto r = http_request(port, "GET", path, "", auth);
		CHECK(r.status == 400, (std::string("GET ") + path + " must return 400").c_str());
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_required",
		      (std::string("GET ") + path + " must return code=model_required").c_str());
	}
	CHECK(http_request(port, "POST", "/slots?model=org%2Fm1", "{}", auth).status == 405,
	      "POST /slots must return 405");
	{
		auto r = http_request(port, "GET", "/v1/status?model=missing", "", auth);
		CHECK(r.status == 404, "unknown model on /v1/status?model=missing must return 404");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_not_found",
		      "unknown model must return code=model_not_found");
	}

	/* 3. Unloaded model -> 409 model_not_loaded, zero cold-loads triggered */
	for (const char *path :
	     {"/v1/status?model=org%2Fm1", "/metrics?model=org%2Fm1", "/slots?model=org%2Fm1"}) {
		auto r = http_request(port, "GET", path, "", auth);
		CHECK(r.status == 409, "unloaded model telemetry must return 409");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_not_loaded",
		      "unloaded model telemetry must return code=model_not_loaded");
	}
	CHECK(cluster.spawn_count.load() == 0, "observer telemetry must never cold-load a model");

	/* 4. Load org/m1 and verify forwarding */
	CHECK(http_request(port, "POST", "/v1/models/load", "{\"model\":\"org/m1\"}", auth)
	                      .status == 200,
	      "load org/m1");
	auto child = cluster.child_for("org/m1");
	CHECK(child != nullptr, "org/m1 child exists");

	/* Router /v1/status without ?model= still returns router status */
	{
		auto r = http_request(port, "GET", "/v1/status", "", auth);
		CHECK(r.status == 200, "GET /v1/status must return 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 && j["mode"].as_string() == "router",
		      "GET /v1/status without model must return router JSON");
	}

	/* Child /v1/status via encoded model ID, encoded profile, and alias+profile */
	for (const char *path : {"/v1/status?model=org%2Fm1", "/v1/status?model=org%2Fm1%3Afast",
	                         "/v1/status?model=m1-alias:fast"}) {
		auto r = http_request(port, "GET", path, "", auth);
		CHECK(r.status == 200, "GET /v1/status?model=... must return 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 && j["object"].as_string() == "list" &&
		              j["model"].as_string() == "org/m1",
		      "child /v1/status JSON mismatch");
		std::lock_guard<std::mutex> lk(child->mu);
		CHECK(child->last_path == "/v1/status", "child must receive /v1/status");
		CHECK(child->last_auth_header == ("Bearer " + child->expected_token),
		      "child must receive internal child bearer token");
	}

	/* Child /metrics */
	{
		auto r = http_request(port, "GET", "/metrics?model=org%2Fm1", "", auth);
		CHECK(r.status == 200, "GET /metrics?model=... must return 200");
		CHECK(r.headers["content-type"].find("text/plain") != std::string::npos,
		      "child /metrics must preserve text/plain content-type");
		CHECK(r.body.find("cinder_requests_total 7") != std::string::npos,
		      "child /metrics body mismatch");
	}

	/* Child /slots */
	{
		auto r = http_request(port, "GET", "/slots?model=org%2Fm1", "", auth);
		CHECK(r.status == 200, "GET /slots?model=... must return 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 && j.is_array() && j.as_array().size() == 1u &&
		              j.as_array()[0]["n_ctx"].as_int() == 4096,
		      "child /slots JSON mismatch");
	}

	/* Verify active_requests remains 0 after observer polls */
	{
		auto r = http_request(port, "GET", "/v1/status", "", auth);
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["models"].as_array()[0]["active_requests"].as_int() == 0,
		      "observer telemetry must not bump active_requests");
	}

	/* 5. Slow child telemetry timeout returns 502 and NEVER crashes/evicts child */
	child->telemetry_delay_ms.store(3500);
	{
		auto r = http_request(port, "GET", "/slots?model=org%2Fm1", "", auth);
		CHECK(r.status == 502, "slow child telemetry timeout must return 502");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_telemetry_unavailable",
		      "slow child telemetry timeout must return code=model_telemetry_unavailable");
	}
	child->telemetry_delay_ms.store(0);
	{
		auto met = http_request(port, "GET", "/metrics", "", auth);
		CHECK(met.status == 200 &&
		              met.body.find("cinder_router_crashes_total 0") != std::string::npos,
		      "observer timeout must not increment crashes_total");
		CHECK(cluster.reap_count.load() == 0, "observer timeout must not reap child");
		auto st = http_request(port, "GET", "/v1/status", "", auth);
		JsonValue j;
		CHECK(json_parse(st.body, j) == 0 &&
		              j["models"].as_array()[0]["state"].as_string() == "ready",
		      "observer timeout must leave model ready");
		auto ok = http_request(port, "GET", "/slots?model=org%2Fm1", "", auth);
		CHECK(ok.status == 200, "child /slots recovers immediately once delay clears");
	}

	/* 6. RFC 9112 §6.3: 204/304 with descriptive Content-Length never stalls; 1xx -> 502 */
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 204 No Content\r\nContent-Length: "
					       "42\r\nConnection: close\r\n\r\n";
	}
	{
		auto r = http_request(port, "GET", "/v1/status?model=org%2Fm1", "", auth);
		CHECK(r.status == 204, "204 with descriptive Content-Length must return 204");
		CHECK(r.body.empty(), "204 response body must be empty");
	}
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override = "HTTP/1.1 304 Not Modified\r\nContent-Length: "
					       "128\r\nConnection: close\r\n\r\n";
	}
	{
		auto r = http_request(port, "GET", "/metrics?model=org%2Fm1", "", auth);
		CHECK(r.status == 304, "304 with descriptive Content-Length must return 304");
		CHECK(r.body.empty(), "304 response body must be empty");
	}
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override =
			"HTTP/1.1 102 Processing\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
	}
	{
		auto r = http_request(port, "GET", "/slots?model=org%2Fm1", "", auth);
		CHECK(r.status == 502, "1xx upstream telemetry status must return 502");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 &&
		              j["error"]["code"].as_string() == "model_telemetry_unavailable",
		      "1xx upstream telemetry status must return code=model_telemetry_unavailable");
	}
	{
		std::lock_guard<std::mutex> lk(child->mu);
		child->raw_response_override.clear();
	}

	srv.stop();
	std::printf("[PASS] test_observer_telemetry_proxy_routes\n");
	return true;
}

bool test_router_logging_api_and_propagation()
{
	/* 1. [router] TOML keys + CLI flag parsing */
	{
		const std::string dir = make_temp_dir("rlog_cfg");
		const std::string mdir = dir + "/models";
		std::filesystem::create_directories(mdir);
		const std::string toml_path = dir + "/router.toml";
		{
			std::ofstream ofs(toml_path);
			ofs << "[router]\n"
			    << "discover_cache = false\n"
			    << "log_level = \"warn\"\n"
			    << "log_format = \"json\"\n"
			    << "log_max_mb = 25\n"
			    << "log_backups = 4\n"
			    << "os_log = false\n"
			    << "log_prompts = true\n"
			    << "full_logging = false\n";
		}
		RouterConfig cfg;
		std::string err;
		CHECK(load_router_config(toml_path, mdir, false, cfg, &err) == 0, err.c_str());
		CHECK(cfg.log.level && *cfg.log.level == log::LogLevel::Warn, "toml log_level");
		CHECK(cfg.log.format && *cfg.log.format == log::LogFormat::Json, "toml log_format");
		CHECK(cfg.log.max_file_mb && *cfg.log.max_file_mb == 25u, "toml log_max_mb");
		CHECK(cfg.log.max_backups && *cfg.log.max_backups == 4u, "toml log_backups");
		CHECK(cfg.log.os_log && !*cfg.log.os_log, "toml os_log");
		CHECK(cfg.log.log_prompts && *cfg.log.log_prompts, "toml log_prompts");
		CHECK(cfg.log.full_logging && !*cfg.log.full_logging, "toml full_logging");

		RouterCliOverrides ov;
		std::string cli_err;
		CHECK(parse_router_cli_args({"--router", "--log-level", "debug", "--log-format",
		                             "text", "--log-max-mb=10", "--log-backups=2",
		                             "--no-os-log", "--log-prompts", "--full-logging"},
		                            ov, cli_err) == 0,
		      cli_err.c_str());
		CHECK(ov.log.level && *ov.log.level == log::LogLevel::Debug, "cli log_level");
		CHECK(ov.log.format && *ov.log.format == log::LogFormat::Text, "cli log_format");
		CHECK(ov.log.max_file_mb && *ov.log.max_file_mb == 10u, "cli log_max_mb");
		CHECK(ov.log.max_backups && *ov.log.max_backups == 2u, "cli log_backups");
		CHECK(ov.log.os_log && !*ov.log.os_log, "cli no-os-log");
		CHECK(ov.log.log_prompts && *ov.log.log_prompts, "cli log_prompts");
		CHECK(ov.log.full_logging && *ov.log.full_logging, "cli full_logging");

		CHECK(parse_router_cli_args({"--log-max-mb", "0"}, ov, cli_err) != 0,
		      "reject out-of-range --log-max-mb");
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
	}

	/* 2. Live router server: X-Request-Id forwarding, ?model=<id> JSONL + SSE tailing without
	 *    waking dormant models, and POST /v1/logs/config propagation to Ready children only. */
	log::LogConfig lcfg;
	lcfg.level = log::LogLevel::Info;
	lcfg.stderr_enabled = false;
	CHECK(log::init(lcfg) == 0, "log::init");

	const std::string dir = make_temp_dir("rlog_srv");
	const std::string rdir = dir + "/runtime";
	std::filesystem::create_directories(rdir);

	MockCluster mc;
	std::atomic<int> dormant_spawns{0};

	RouterConfig cfg;
	cfg.discover_cache = false;
	cfg.max_loaded = 4u;
	cfg.idle_ttl_sec = 0u;
	cfg.host = "127.0.0.1";
	cfg.port = 0u;
	{
		RouterModelConfig m1;
		m1.id = "m1";
		m1.model = "m1";
		m1.model_path = "/models/m1.gguf";
		m1.pin = false;
		m1.context_len = 4096u;
		cfg.models.push_back(m1);

		RouterModelConfig m2;
		m2.id = "m2-dormant";
		m2.model = "m2-dormant";
		m2.model_path = "/models/m2.gguf";
		m2.pin = false;
		m2.context_len = 4096u;
		cfg.models.push_back(m2);
	}

	ChildProcessOps ops = mc.make_ops();
	auto orig_spawn = ops.spawn_and_wait_ready;
	ops.spawn_and_wait_ready = [&](const RouterModelConfig &m, const FitPlan &pl,
	                               const std::string &tok, uint16_t &out_port, pid_t &out_pid,
	                               std::string &serr) -> int {
		if (m.id == "m2-dormant") {
			++dormant_spawns;
			return -EIO;
		}
		return orig_spawn(m, pl, tok, out_port, out_pid, serr);
	};

	RouterServerOptions sopts;
	sopts.config = cfg;
	sopts.api_key = "router-log-key";
	sopts.runtime_dir = rdir;
	sopts.logger_initialized = true;
	sopts.keep_awake_ops = KeepAwakeOps{};

	CinderRouterServer srv(InstallPaths{}, sopts, ops);
	std::string err;
	CHECK(srv.start(&err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth{
		{"Authorization", "Bearer router-log-key"}};

	/* /v1/status includes "logging" block */
	{
		auto r = http_request(port, "GET", "/v1/status", "", auth);
		CHECK(r.status == 200, "status 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 && j.find("logging") != nullptr,
		      "router /v1/status has logging block");
	}

	std::shared_ptr<MockChildServer> child_m1;
	/* Load m1 via chat request with X-Request-Id and verify forwarding + echo */
	{
		std::vector<std::pair<std::string, std::string>> hdrs = auth;
		hdrs.emplace_back("X-Request-Id", "req-rtr-fwd-1");
		auto r = http_request(
			port, "POST", "/v1/chat/completions",
			R"({"model":"m1","messages":[{"role":"user","content":"hi"}]})", hdrs);
		CHECK(r.status == 200, "forwarded chat 200");
		CHECK(r.headers["x-request-id"] == "req-rtr-fwd-1", "router echoes X-Request-Id");
		{
			std::lock_guard<std::mutex> lk(mc.mu);
			auto pid_it = mc.latest_pid_by_model.find("m1");
			CHECK(pid_it != mc.latest_pid_by_model.end(), "m1 spawned");
			child_m1 = mc.children[pid_it->second];
			CHECK(child_m1 != nullptr, "m1 child pointer");
		}
		std::lock_guard<std::mutex> lk(child_m1->mu);
		CHECK(child_m1->last_request_id_header == "req-rtr-fwd-1",
		      "child received forwarded X-Request-Id");
	}

	/* Write JSONL + plain stderr lines for m2-dormant WITHOUT waking it */
	const std::string m2_log = rdir + "/" + child_runtime_stem("m2-dormant") + ".log";
	{
		log::LogRecord r1;
		r1.seq = 1u;
		r1.ts_ms = 1700000000000LL;
		r1.level = log::LogLevel::Info;
		r1.component = "server";
		r1.message = "dormant_prev_run";
		std::ofstream ofs(m2_log, std::ios::app);
		ofs << log::format_record_json(r1) << "\n";
		ofs << "unstructured stderr line\n";
	}
	{
		auto r = http_request(port, "GET", "/v1/logs?model=m2-dormant", "", auth);
		CHECK(r.status == 200, "GET /v1/logs?model=m2-dormant 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0, "parse child logs");
		CHECK(j["records"].as_array().size() == 2u, "expected 2 child log records");
		CHECK(dormant_spawns.load() == 0,
		      "reading ?model= logs must NOT wake dormant model");

		auto r404 = http_request(port, "GET", "/v1/logs?model=does-not-exist", "", auth);
		CHECK(r404.status == 404, "unknown ?model= returns 404");
		auto rempty = http_request(port, "GET", "/v1/logs?model=", "", auth);
		CHECK(rempty.status == 404, "empty ?model= returns 404");
	}

	/* SSE GET /v1/logs/stream?model=m2-dormant tails new JSONL lines */
	{
		int sfd = connect_loopback(port);
		CHECK(sfd >= 0, "connect SSE");
		const std::string req =
			"GET /v1/logs/stream?model=m2-dormant HTTP/1.1\r\nHost: 127.0.0.1:" +
			std::to_string(port) +
			"\r\nAuthorization: Bearer router-log-key\r\nLast-Event-ID: "
			"1\r\nConnection: close\r\n\r\n";
		CHECK(send_all(sfd, req.data(), req.size()), "send SSE req");
		http::HttpResponseHead sh;
		std::string leftover;
		CHECK(http::read_http_response_head(sfd, leftover, sh, 3000, nullptr) == 0,
		      "read SSE head");
		CHECK(sh.status_code == 200, "child SSE 200");

		log::LogRecord r_live;
		r_live.seq = 3u;
		r_live.ts_ms = 1700000002000LL;
		r_live.level = log::LogLevel::Warn;
		r_live.component = "metal";
		r_live.message = "child_tail_live_event";
		{
			std::ofstream ofs(m2_log, std::ios::app);
			ofs << log::format_record_json(r_live) << "\n";
		}

		http::IncrementalChunkDecoder cdec;
		http::SseFrameParser sse_parser;
		std::vector<http::SseEvent> evs;
		auto feed = [&](std::string_view sv) {
			std::string dec;
			(void)cdec.feed(sv, dec);
			if (!dec.empty()) {
				sse_parser.feed(dec, [&](const http::SseEvent &ev) {
					evs.push_back(ev);
					return true;
				});
			}
		};
		if (!leftover.empty())
			feed(leftover);
		const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(3);
		char buf[2048];
		while (evs.size() < 2u && std::chrono::steady_clock::now() < dl) {
			pollfd pfd{sfd, POLLIN, 0};
			if (::poll(&pfd, 1, 100) > 0 && (pfd.revents & POLLIN)) {
				ssize_t n = ::recv(sfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				feed(std::string_view(buf, static_cast<size_t>(n)));
			}
		}
		::close(sfd);
		bool saw_tail = false;
		for (const auto &ev : evs) {
			if (ev.data.find("child_tail_live_event") != std::string::npos)
				saw_tail = true;
		}
		CHECK(saw_tail, "expected live tailed child SSE event");
	}

	/* Raw-header assertion: child X-Request-Id is stripped so router emits exactly ONE */
	{
		auto count_x_request_id_headers = [](const std::string &raw_resp) -> int {
			const size_t sep = raw_resp.find("\r\n\r\n");
			const std::string hdr_block =
				(sep == std::string::npos) ? raw_resp : raw_resp.substr(0u, sep);
			std::istringstream iss(hdr_block);
			std::string line;
			int count = 0;
			while (std::getline(iss, line)) {
				if (!line.empty() && line.back() == '\r')
					line.pop_back();
				const size_t col = line.find(':');
				if (col != std::string::npos &&
				    lower_str(trim_str(line.substr(0u, col))) == "x-request-id") {
					++count;
				}
			}
			return count;
		};

		/* JSON child response with X-Request-Id */
		{
			std::lock_guard<std::mutex> lk(child_m1->mu);
			const std::string jb = R"({"id":"cmpl-x","model":"m1","choices":[]})";
			child_m1->raw_response_override =
				"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
				"X-Request-Id: upstream-dup-id\r\n"
				"Content-Length: " +
				std::to_string(jb.size()) + "\r\nConnection: close\r\n\r\n" + jb;
		}
		std::vector<std::pair<std::string, std::string>> hdrs = auth;
		hdrs.emplace_back("X-Request-Id", "req-single-json");
		auto r = http_request(
			port, "POST", "/v1/chat/completions",
			R"({"model":"m1","messages":[{"role":"user","content":"hi"}]})", hdrs);
		CHECK(r.status == 200, "json proxy 200");
		CHECK(count_x_request_id_headers(r.raw) == 1,
		      "proxied JSON response must contain exactly ONE X-Request-Id header");
		CHECK(r.headers["x-request-id"] == "req-single-json",
		      "proxied JSON X-Request-Id matches router request id");

		/* SSE child response with X-Request-Id */
		{
			std::lock_guard<std::mutex> lk(child_m1->mu);
			const std::string ev =
				"data: {\"id\":\"cmpl-s\",\"model\":\"m1\",\"choices\":[]}\n\n";
			std::ostringstream oss;
			oss << "HTTP/1.1 200 OK\r\n"
			    << "Content-Type: text/event-stream; charset=utf-8\r\n"
			    << "X-Request-Id: upstream-dup-sse\r\n"
			    << "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
			    << std::hex << ev.size() << "\r\n"
			    << ev << "\r\n0\r\n\r\n";
			child_m1->raw_response_override = oss.str();
		}
		hdrs.back().second = "req-single-sse";
		auto rs = http_request(
			port, "POST", "/v1/chat/completions",
			R"({"model":"m1","messages":[{"role":"user","content":"hi"}],"stream":true})",
			hdrs);
		CHECK(rs.status == 200, "sse proxy 200");
		CHECK(count_x_request_id_headers(rs.raw) == 1,
		      "proxied SSE response must contain exactly ONE X-Request-Id header");
		CHECK(rs.headers["x-request-id"] == "req-single-sse",
		      "proxied SSE X-Request-Id matches router request id");

		std::lock_guard<std::mutex> lk(child_m1->mu);
		child_m1->raw_response_override.clear();
	}

	/* Trailing limit (no after / no Last-Event-ID) on router ring & child JSONL */
	{
		for (int i = 0; i < 6; ++i)
			CINDER_LOG_INFO("router", "rtr_tail_%d", i);
		auto r = http_request(port, "GET", "/v1/logs?limit=3", "", auth);
		CHECK(r.status == 200, "router GET /v1/logs?limit=3 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0, "parse router tail");
		auto &arr = j["records"].as_array();
		CHECK(arr.size() == 3u, "router tail size == 3");
		CHECK(arr[0]["msg"].as_string() == "rtr_tail_3",
		      ("router tail[0] == 3, got: " + r.body).c_str());
		CHECK(arr[1]["msg"].as_string() == "rtr_tail_4", "router tail[1] == 4");
		CHECK(arr[2]["msg"].as_string() == "rtr_tail_5", "router tail[2] == 5");

		/* Child JSONL trailing limit on GET /v1/logs and SSE GET /v1/logs/stream */
		{
			std::ofstream ofs(m2_log, std::ios::app);
			for (uint64_t s = 10u; s < 16u; ++s) {
				log::LogRecord lr;
				lr.seq = s;
				lr.ts_ms = 1700000010000LL + static_cast<int64_t>(s);
				lr.level = log::LogLevel::Info;
				lr.component = "server";
				lr.message = "m2_tail_" + std::to_string(s - 10u);
				ofs << log::format_record_json(lr) << "\n";
			}
		}
		auto rc = http_request(port, "GET", "/v1/logs?model=m2-dormant&limit=3", "", auth);
		CHECK(rc.status == 200, "child GET /v1/logs?limit=3 200");
		JsonValue jc;
		CHECK(json_parse(rc.body, jc) == 0, "parse child tail");
		auto &carr = jc["records"].as_array();
		CHECK(carr.size() == 3u, "child tail size == 3");
		CHECK(carr[0]["msg"].as_string() == "m2_tail_3", "child tail[0] == 3");
		CHECK(carr[1]["msg"].as_string() == "m2_tail_4", "child tail[1] == 4");
		CHECK(carr[2]["msg"].as_string() == "m2_tail_5", "child tail[2] == 5");

		/* SSE /v1/logs/stream?model=m2-dormant&limit=2 emits 2 most recent backlog events,
		 * then streams live AND survives unlink+respawn with restarted seq: 1 */
		int sfd = connect_loopback(port);
		CHECK(sfd >= 0, "connect child tail SSE");
		const std::string req =
			"GET /v1/logs/stream?model=m2-dormant&limit=2 HTTP/1.1\r\nHost: "
			"127.0.0.1:" +
			std::to_string(port) +
			"\r\nAuthorization: Bearer router-log-key\r\nConnection: close\r\n\r\n";
		CHECK(send_all(sfd, req.data(), req.size()), "send child tail SSE req");
		http::HttpResponseHead sh;
		std::string leftover;
		CHECK(http::read_http_response_head(sfd, leftover, sh, 3000, nullptr) == 0,
		      "read child tail SSE head");
		CHECK(sh.status_code == 200, "child tail SSE 200");

		http::IncrementalChunkDecoder cdec;
		http::SseFrameParser sse_parser;
		std::vector<http::SseEvent> evs;
		auto feed = [&](std::string_view sv) {
			std::string dec;
			(void)cdec.feed(sv, dec);
			if (!dec.empty()) {
				sse_parser.feed(dec, [&](const http::SseEvent &ev) {
					evs.push_back(ev);
					return true;
				});
			}
		};
		if (!leftover.empty())
			feed(leftover);
		auto pump_until = [&](size_t want_count, int timeout_ms) {
			const auto dl = std::chrono::steady_clock::now() +
			                std::chrono::milliseconds(timeout_ms);
			char buf[2048];
			while (evs.size() < want_count && std::chrono::steady_clock::now() < dl) {
				pollfd pfd{sfd, POLLIN, 0};
				if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN)) {
					ssize_t n = ::recv(sfd, buf, sizeof(buf), 0);
					if (n <= 0)
						break;
					feed(std::string_view(buf, static_cast<size_t>(n)));
				}
			}
		};
		pump_until(2u, 2000);
		CHECK(evs.size() == 2u, "child SSE ?limit=2 must emit 2 backlog events");
		CHECK(evs[0].data.find("m2_tail_4") != std::string::npos,
		      "child SSE tail[0] == m2_tail_4");
		CHECK(evs[1].data.find("m2_tail_5") != std::string::npos,
		      "child SSE tail[1] == m2_tail_5");

		/* Simulate child unlink + respawn with restarted seq: 1 */
		::unlink(m2_log.c_str());
		{
			log::LogRecord rs1;
			rs1.seq = 1u;
			rs1.ts_ms = 1700000020000LL;
			rs1.level = log::LogLevel::Info;
			rs1.component = "server";
			rs1.message = "respawn_seq_1";
			log::LogRecord rs2 = rs1;
			rs2.seq = 2u;
			rs2.message = "respawn_seq_2";
			std::ofstream ofs(m2_log, std::ios::app);
			ofs << log::format_record_json(rs1) << "\n";
			ofs << log::format_record_json(rs2) << "\n";
		}
		pump_until(4u, 3000);
		::close(sfd);
		CHECK(evs.size() >= 4u, "child SSE streams post-respawn seq=1 records");
		bool saw_r1 = false;
		bool saw_r2 = false;
		for (size_t i = 2u; i < evs.size(); ++i) {
			if (evs[i].data.find("respawn_seq_1") != std::string::npos)
				saw_r1 = true;
			if (evs[i].data.find("respawn_seq_2") != std::string::npos)
				saw_r2 = true;
		}
		CHECK(saw_r1 && saw_r2, "expected respawn_seq_1 and respawn_seq_2 after unlink");
	}

	/* POST /v1/logs/config propagates to Ready m1 without waking m2-dormant,
	 * and full_logging: true -> false converges router cfg_.log & child log_prompts */
	{
		std::vector<std::pair<std::string, std::string>> hdrs = auth;
		hdrs.emplace_back("X-Request-Id", "req-cfg-prop");
		auto r = http_request(port, "POST", "/v1/logs/config", R"({"full_logging":true})",
		                      hdrs);
		CHECK(r.status == 200, "POST /v1/logs/config full_logging=true 200");
		CHECK(dormant_spawns.load() == 0,
		      "POST /v1/logs/config must NOT wake dormant models");
		CHECK(child_m1->logs_config_posts.load() == 1,
		      "Ready child received forwarded POST /v1/logs/config");
		{
			std::lock_guard<std::mutex> lk(child_m1->mu);
			CHECK(child_m1->last_request_id_header == "req-cfg-prop",
			      "child config forward carried X-Request-Id");
			JsonValue fwd;
			CHECK(json_parse(child_m1->last_body, fwd) == 0, "parse forwarded body");
			CHECK(fwd["full_logging"].as_bool() == true, "child got full_logging=true");
			CHECK(fwd["log_prompts"].as_bool() == true, "child got log_prompts=true");
		}

		auto r_off = http_request(port, "POST", "/v1/logs/config",
		                          R"({"full_logging":false})", auth);
		CHECK(r_off.status == 200, "POST /v1/logs/config full_logging=false 200");
		{
			std::lock_guard<std::mutex> lk(child_m1->mu);
			JsonValue fwd;
			CHECK(json_parse(child_m1->last_body, fwd) == 0,
			      "parse forwarded disable body");
			CHECK(fwd["full_logging"].as_bool() == false,
			      "child got full_logging=false");
			CHECK(fwd["log_prompts"].as_bool() == false,
			      "disabling full_logging must also clear child log_prompts");
		}

		/* Refresh catalog (reload_config(copy_config())) must keep converged cfg_.log */
		std::string ref_err;
		CHECK(srv.refresh_discovered_catalog(&ref_err) == 0, ref_err.c_str());
		const RouterConfig converged = srv.copy_config();
		CHECK(converged.log.full_logging.has_value() && !*converged.log.full_logging,
		      "router cfg_.log.full_logging converged to false");
		CHECK(converged.log.log_prompts.has_value() && !*converged.log.log_prompts,
		      "router cfg_.log.log_prompts converged to false");
		CHECK(converged.log.level.has_value() &&
		              *converged.log.level == log::LogLevel::Info,
		      "router cfg_.log.level converged to info");
	}

	srv.stop();
	log::shutdown();

	/* 3. Router /v1/logs* loopback + Origin gate when --api-key is unset and --cors-origin '*' */
	{
		CHECK(log::init(lcfg) == 0, "log::init #2");
		RouterServerOptions sopts2;
		sopts2.config = cfg;
		sopts2.api_key = "";
		sopts2.cors_origin = "*";
		sopts2.runtime_dir = rdir;
		sopts2.logger_initialized = true;
		sopts2.keep_awake_ops = KeepAwakeOps{};

		CinderRouterServer srv2(InstallPaths{}, sopts2, ops);
		std::string err2;
		CHECK(srv2.start(&err2) == 0, err2.c_str());
		const uint16_t port2 = srv2.bound_port();

		const std::vector<std::pair<std::string, std::string>> evil_hdrs{
			{"Origin", "https://evil.example"},
			{"X-Request-Id", "req-rtr-cors-deny"},
		};
		for (const auto &[method, path, body] :
		     std::vector<std::tuple<std::string, std::string, std::string>>{
			     {"GET", "/v1/logs", ""},
			     {"GET", "/v1/logs/stream", ""},
			     {"POST", "/v1/logs/config", R"({"level":"debug"})"},
		     }) {
			auto r = http_request(port2, method, path, body, evil_hdrs);
			CHECK(r.status == 403, "expected 403 for cross-origin router /v1/logs*");
			CHECK(r.headers.count("access-control-allow-origin") == 0u,
			      "router 403 must NOT emit Access-Control-Allow-Origin");
			CHECK(r.headers["x-request-id"] == "req-rtr-cors-deny",
			      "router 403 must preserve X-Request-Id");
			JsonValue ej;
			CHECK(json_parse(r.body, ej) == 0, "parse router 403 json");
			CHECK(ej["error"]["type"].as_string() == "permission_error",
			      "router 403 error.type == permission_error");
		}

		auto r_ok = http_request(port2, "GET", "/v1/logs", "", {});
		CHECK(r_ok.status == 200, "loopback router GET /v1/logs without Origin 200");

		srv2.stop();
		log::shutdown();
	}

	std::error_code ec;
	std::filesystem::remove_all(dir, ec);
	std::printf("[PASS] test_router_logging_api_and_propagation\n");
	return true;
}

bool test_webui_static_toml_cli_auth_reload_and_uma()
{
	/* 1. CLI flag parsing for --ui-dir and --no-ui */
	{
		RouterCliOverrides ov;
		std::string err;
		const int rc = parse_router_cli_args({"--router", "--ui-dir", "/tmp/ui", "--no-ui"},
		                                     ov, err);
		CHECK(rc == 0, ("parse_router_cli_args failed: " + err).c_str());
		CHECK(ov.ui_dir.has_value() && *ov.ui_dir == "/tmp/ui", "ov.ui_dir mismatch");
		CHECK(ov.no_ui.has_value() && *ov.no_ui, "ov.no_ui must be true");
	}

	/* Temp workspace for router.toml and two UI directories */
	char tmp_tmpl[] = "/tmp/cinder_router_webui_XXXXXX";
	char *tmp_made = ::mkdtemp(tmp_tmpl);
	CHECK(tmp_made != nullptr, "mkdtemp failed");
	char *tmp_real = ::realpath(tmp_made, nullptr);
	const std::string tmp_root = tmp_real ? std::string(tmp_real) : std::string(tmp_made);
	std::free(tmp_real);

	auto write_text = [](const std::string &p, const std::string &body) {
		std::ofstream ofs(p, std::ios::out | std::ios::trunc | std::ios::binary);
		if (!ofs.is_open()) {
			std::fprintf(stderr, "FAIL: unable to write %s\n", p.c_str());
			std::abort();
		}
		ofs << body;
	};

	const std::string ui1 = tmp_root + "/ui1";
	const std::string ui2 = tmp_root + "/ui2";
	(void)::mkdir(ui1.c_str(), 0755);
	(void)::mkdir(ui2.c_str(), 0755);
	write_text(ui1 + "/index.html", "<html>ui-one</html>");
	write_text(ui2 + "/index.html", "<html>ui-two</html>");

	const std::string mock_model = tmp_root + "/m1.gguf";
	write_text(mock_model, "GGUF");
	const std::string models_dir = tmp_root + "/models";
	(void)::mkdir(models_dir.c_str(), 0755);

	/* 2. TOML parses [router] ui_dir / no_ui, rejects unknown keys and --ui-dir / --no-ui in extra_args */
	{
		const std::string toml_ok = tmp_root + "/ok.toml";
		write_text(toml_ok, "[router]\n"
		                    "discover_cache = false\n"
		                    "ui_dir = \"" +
		                            ui1 +
		                            "\"\n"
		                            "no_ui = true\n");
		RouterConfig parsed;
		std::string err;
		CHECK(load_router_config(toml_ok, models_dir, false, parsed, &err) == 0,
		      ("load_router_config failed: " + err).c_str());
		CHECK(parsed.ui_dir == ui1, "TOML ui_dir mismatch");
		CHECK(parsed.no_ui.has_value() && *parsed.no_ui, "TOML no_ui must be true");

		const std::string toml_bad_key = tmp_root + "/bad_key.toml";
		write_text(toml_bad_key, "[router]\nui_unknown = true\n");
		RouterConfig unused;
		CHECK(load_router_config(toml_bad_key, models_dir, false, unused, &err) != 0,
		      "unknown [router] key must still fail");

		const std::string toml_bad_extra = tmp_root + "/bad_extra.toml";
		write_text(toml_bad_extra, "[[models]]\n"
		                           "id = \"m1\"\n"
		                           "model = \"" +
		                                   mock_model +
		                                   "\"\n"
		                                   "extra_args = [\"--ui-dir\", \"" +
		                                   ui1 + "\"]\n");
		CHECK(load_router_config(toml_bad_extra, models_dir, false, unused, &err) != 0,
		      "--ui-dir in extra_args must be rejected");

		const std::string toml_bad_extra2 = tmp_root + "/bad_extra2.toml";
		write_text(toml_bad_extra2, "[[models]]\n"
		                            "id = \"m1\"\n"
		                            "model = \"" +
		                                    mock_model +
		                                    "\"\n"
		                                    "extra_args = [\"--no-ui\"]\n");
		CHECK(load_router_config(toml_bad_extra2, models_dir, false, unused, &err) != 0,
		      "--no-ui in extra_args must be rejected");
	}

	/* 3. Router HTTP serving: unauthenticated UI, 401-gated /v1/status, UMA fields, atomic reload */
	const std::string live_toml = tmp_root + "/live.toml";
	write_text(live_toml, "[router]\n"
	                      "host = \"127.0.0.1\"\n"
	                      "port = 0\n"
	                      "discover_cache = false\n"
	                      "ui_dir = \"" +
	                              ui1 +
	                              "\"\n"
	                              "no_ui = false\n");

	MockCluster cluster;
	RouterServerOptions opts;
	std::string err;
	CHECK(load_router_config(live_toml, models_dir, false, opts.config, &err) == 0,
	      ("load live_toml failed: " + err).c_str());
	opts.api_key = "router-secret";
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, cluster.make_ops());
	CHECK(srv.start(&err) == 0, ("srv.start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer router-secret"}};

	{
		const auto r_root = http_request(port, "GET", "/", "");
		CHECK(r_root.status == 200, "GET / without auth must return 200");
		CHECK(r_root.body == "<html>ui-one</html>", "GET / must serve ui1 index.html");
		CHECK(r_root.headers.count("content-security-policy") != 0u,
		      "GET / must emit CSP header");

		const auto r_spa = http_request(port, "GET", "/models", "");
		CHECK(r_spa.status == 200 && r_spa.body == "<html>ui-one</html>",
		      "GET /models without auth must fall back to index.html");

		const auto r_unauth = http_request(port, "GET", "/v1/status", "");
		CHECK(r_unauth.status == 401, "GET /v1/status without auth must return 401");

		const auto r_status = http_request(port, "GET", "/v1/status", "", auth);
		CHECK(r_status.status == 200, "GET /v1/status with auth must return 200");
		JsonValue sj;
		CHECK(json_parse(r_status.body, sj) == 0 && sj.is_object(),
		      "router /v1/status must parse");
		JsonValue &hw = sj["hardware"];
		CHECK(hw.is_object() && hw["host_ram_bytes"].as_int() > 0 &&
		              hw["uma_total_bytes"].as_int() > 0 &&
		              hw["uma_used_bytes"].as_int() > 0 &&
		              hw["uma_wired_bytes"].as_int() > 0 &&
		              hw["uma_active_bytes"].as_int() > 0 &&
		              hw["uma_free_bytes"].as_int() >= 0 &&
		              hw["metal_wired_limit_bytes"].as_int() > 0,
		      "router /v1/status hardware must include UMA telemetry alongside "
		      "host_ram_bytes");
	}

	/* 4. reload_config() updates webui_cfg_ atomically on ui_dir change */
	write_text(live_toml, "[router]\n"
	                      "host = \"127.0.0.1\"\n"
	                      "port = 0\n"
	                      "discover_cache = false\n"
	                      "ui_dir = \"" +
	                              ui2 +
	                              "\"\n"
	                              "no_ui = false\n");
	CHECK(srv.reload_config(&err) == 0, ("reload_config to ui2 failed: " + err).c_str());
	{
		const auto r_root = http_request(port, "GET", "/", "");
		CHECK(r_root.status == 200 && r_root.body == "<html>ui-two</html>",
		      "GET / after reload must serve ui2 index.html");
	}

	/* 5. reload_config() to no_ui = true disables static UI serving (returns 404 when authed) */
	write_text(live_toml, "[router]\n"
	                      "host = \"127.0.0.1\"\n"
	                      "port = 0\n"
	                      "discover_cache = false\n"
	                      "ui_dir = \"" +
	                              ui2 +
	                              "\"\n"
	                              "no_ui = true\n");
	CHECK(srv.reload_config(&err) == 0, ("reload_config to no_ui failed: " + err).c_str());
	{
		const auto r_root_unauth = http_request(port, "GET", "/", "");
		CHECK(r_root_unauth.status == 401,
		      "GET / with no_ui=true and no auth falls through to 401");
		const auto r_root_auth = http_request(port, "GET", "/", "", auth);
		CHECK(r_root_auth.status == 404, "GET / with no_ui=true and auth must return 404");
	}

	srv.stop();

	/* Also verify starting directly with config.no_ui = true and no api_key returns 404 on GET / */
	{
		RouterServerOptions no_ui_opts;
		no_ui_opts.config.host = "127.0.0.1";
		no_ui_opts.config.port = 0u;
		no_ui_opts.config.discover_cache = false;
		no_ui_opts.config.ui_dir = ui1;
		no_ui_opts.config.no_ui = true;
		no_ui_opts.enable_daemon_telemetry = false;

		CinderRouterServer srv2(InstallPaths{}, no_ui_opts, cluster.make_ops());
		CHECK(srv2.start(&err) == 0, ("srv2.start failed: " + err).c_str());
		const auto r = http_request(srv2.bound_port(), "GET", "/", "");
		CHECK(r.status == 404, "GET / with no_ui=true must return 404");
		srv2.stop();
	}

	/* 6. CLI > TOML > $CINDER_NO_UI precedence in router config + CLI overrides */
	{
		::setenv("CINDER_NO_UI", "1", 1);

		const std::string toml_false = tmp_root + "/no_ui_false.toml";
		write_text(toml_false, "[router]\n"
		                       "host = \"127.0.0.1\"\n"
		                       "port = 0\n"
		                       "discover_cache = false\n"
		                       "ui_dir = \"" +
		                               ui1 +
		                               "\"\n"
		                               "no_ui = false\n");

		RouterConfig cfg_toml;
		CHECK(load_router_config(toml_false, models_dir, false, cfg_toml, &err) == 0,
		      ("load no_ui_false failed: " + err).c_str());
		CHECK(cfg_toml.no_ui.has_value() && !(*cfg_toml.no_ui),
		      "TOML no_ui = false must stay explicitly set");

		RouterServerOptions env_override_opts;
		env_override_opts.config = cfg_toml;
		env_override_opts.enable_daemon_telemetry = false;
		CinderRouterServer srv_toml(InstallPaths{}, env_override_opts, cluster.make_ops());
		CHECK(srv_toml.start(&err) == 0, ("srv_toml.start failed: " + err).c_str());
		const auto r_toml = http_request(srv_toml.bound_port(), "GET", "/", "");
		CHECK(r_toml.status == 200 && r_toml.body == "<html>ui-one</html>",
		      "[router] no_ui = false must override ambient CINDER_NO_UI=1");
		srv_toml.stop();

		/* CLI --no-ui overrides [router] no_ui = false */
		RouterCliOverrides ov_no_ui;
		CHECK(parse_router_cli_args({"--router", "--no-ui"}, ov_no_ui, err) == 0,
		      ("parse --no-ui failed: " + err).c_str());
		RouterConfig cfg_cli_off = cfg_toml;
		apply_cli_overrides_to_config(cfg_cli_off, ov_no_ui);
		CHECK(cfg_cli_off.no_ui.has_value() && *cfg_cli_off.no_ui,
		      "CLI --no-ui must override [router] no_ui = false");
		const auto wcfg_off =
			webui::resolve_webui_config(cfg_cli_off.ui_dir, cfg_cli_off.no_ui);
		CHECK(!wcfg_off.enabled, "CLI --no-ui must disable Web UI over TOML no_ui=false");

		/* CLI --ui-dir without --no-ui overrides ambient CINDER_NO_UI=1 */
		RouterCliOverrides ov_dir;
		CHECK(parse_router_cli_args({"--router", "--ui-dir", ui2}, ov_dir, err) == 0,
		      ("parse --ui-dir failed: " + err).c_str());
		RouterConfig cfg_cli_dir;
		cfg_cli_dir.discover_cache = false;
		apply_cli_overrides_to_config(cfg_cli_dir, ov_dir);
		const auto wcfg_dir =
			webui::resolve_webui_config(cfg_cli_dir.ui_dir, cfg_cli_dir.no_ui);
		CHECK(wcfg_dir.enabled && wcfg_dir.root_dir == ui2,
		      "CLI --ui-dir must override ambient CINDER_NO_UI=1");

		::unsetenv("CINDER_NO_UI");
	}

	const std::string rm_cmd = "rm -rf '" + tmp_root + "'";
	const int rm_rc = std::system(rm_cmd.c_str());
	(void)rm_rc;

	std::printf("[PASS] test_webui_static_toml_cli_auth_reload_and_uma\n");
	return true;
}

int main()
{
	(void)test_health_auth_and_cors();
	(void)test_unix_socket_listener();
	(void)test_models_listing_and_profiles();
	(void)test_chat_json_and_sse_streaming_with_profile_overlay();
	(void)test_error_envelopes();
	(void)test_client_disconnect_cancels_upstream_sse();
	(void)test_lifecycle_endpoints_and_metrics();
	(void)test_reload_config_atomic();
	(void)test_child_crash_recovery_and_shutdown_reaping();
	(void)test_router_cli_arg_parsing();
	(void)test_service_install_router_plist();
	(void)test_round1_security_and_hardening();
	(void)test_extended_routes_ollama_and_profiles();
	(void)test_dflash2_router_profiles_and_fit();
	(void)test_eagle3_router_profiles_and_fit();
	(void)test_responses_stateful_lifecycle_routing();
	(void)test_kv_grow_and_swap_router_config();
	(void)test_moe_cache_router_config();
	(void)test_tts_voices_router_forwarding();
	(void)test_ollama_keep_alive_and_ps_expires_at();
	(void)test_keep_alive_guards_failed_forwards();
	(void)test_ollama_lifecycle_routes();
	(void)test_router_keep_awake_lifecycle();
	(void)test_auto_disagg_router_config();
	(void)test_rfc9112_smuggling_rejection();
	(void)test_upstream_malformed_response_headers_return_502();
	(void)test_multiline_sse_model_rewrite_and_response_id_capture();
	(void)test_observer_telemetry_proxy_routes();
	(void)test_router_logging_api_and_propagation();
	(void)test_webui_static_toml_cli_auth_reload_and_uma();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_cinder_router: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_cinder_router: HTTP/SSE router server, auth/CORS, profiles, disconnect cancel, lifecycle, reload, crash recovery\n");
	return 0;
}
