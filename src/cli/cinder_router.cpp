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

constexpr size_t kMaxHeaderBytes = 64u * 1024u;
constexpr size_t kMinRouterRequestBodyBytes =
	128u * 1024u * 1024u; /* floor for base64 images, PDFs, and videos */
constexpr size_t kMaxChunkLineBytes = 128u;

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
	const uint64_t b64_bytes = ((max_video + 2ull) / 3ull) * 4ull;
	const uint64_t video_needed = b64_bytes + 4ull * 1024ull * 1024ull;
	const uint64_t audio_needed = max_audio + 8ull * 1024ull * 1024ull;
	return static_cast<size_t>(std::max<uint64_t>(kMinRouterRequestBodyBytes,
	                                              std::max(video_needed, audio_needed)));
}

uint32_t saturate_sec_to_ms(uint32_t sec)
{
	const uint64_t ms = static_cast<uint64_t>(sec) * 1000ull;
	return ms > static_cast<uint64_t>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(ms);
}

bool parse_strict_hex_u64(std::string_view s, uint64_t &out)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		uint64_t d = 0u;
		if (c >= '0' && c <= '9')
			d = static_cast<uint64_t>(c - '0');
		else if (c >= 'a' && c <= 'f')
			d = static_cast<uint64_t>(10 + (c - 'a'));
		else if (c >= 'A' && c <= 'F')
			d = static_cast<uint64_t>(10 + (c - 'A'));
		else
			return false;
		if (v > (UINT64_MAX - d) / 16u)
			return false;
		v = v * 16u + d;
	}
	out = v;
	return true;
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

bool is_loopback_origin(std::string_view origin)
{
	std::string_view rest;
	if (origin.rfind("http://", 0u) == 0u)
		rest = origin.substr(7u);
	else if (origin.rfind("https://", 0u) == 0u)
		rest = origin.substr(8u);
	else
		return false;

	if (rest.empty() || rest.find('/') != std::string_view::npos)
		return false;

	std::string_view host;
	std::string_view port;
	if (rest[0] == '[') {
		size_t rb = rest.find(']');
		if (rb == std::string_view::npos)
			return false;
		host = rest.substr(1u, rb - 1u);
		if (rb + 1u < rest.size()) {
			if (rest[rb + 1u] != ':')
				return false;
			port = rest.substr(rb + 2u);
		}
	} else {
		size_t colon = rest.find(':');
		if (colon == std::string_view::npos) {
			host = rest;
		} else {
			host = rest.substr(0u, colon);
			port = rest.substr(colon + 1u);
		}
	}

	if (!port.empty()) {
		if (port.size() > 5u)
			return false;
		for (char c : port) {
			if (c < '0' || c > '9')
				return false;
		}
	}
	const std::string h = lower_ascii(host);
	return h == "localhost" || h == "127.0.0.1" || h == "::1";
}

bool is_loopback_host_header(std::string_view host_hdr)
{
	std::string_view rest = host_hdr;
	while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t'))
		rest.remove_prefix(1u);
	while (!rest.empty() && (rest.back() == ' ' || rest.back() == '\t'))
		rest.remove_suffix(1u);
	if (rest.empty())
		return false;
	std::string_view host;
	std::string_view port;
	if (rest[0] == '[') {
		size_t rb = rest.find(']');
		if (rb == std::string_view::npos)
			return false;
		host = rest.substr(1u, rb - 1u);
		if (rb + 1u < rest.size()) {
			if (rest[rb + 1u] != ':')
				return false;
			port = rest.substr(rb + 2u);
		}
	} else {
		size_t colon = rest.find(':');
		if (colon == std::string_view::npos) {
			host = rest;
		} else {
			host = rest.substr(0u, colon);
			port = rest.substr(colon + 1u);
		}
	}
	if (!port.empty()) {
		if (port.size() > 5u)
			return false;
		for (char c : port) {
			if (c < '0' || c > '9')
				return false;
		}
	}
	return cinder::is_loopback_host_address(host);
}

bool is_loopback_bind_host(std::string_view host)
{
	if (host.empty())
		return true;
	return cinder::is_loopback_host_address(host);
}

bool is_cross_site_fetch(const std::unordered_map<std::string, std::string> &headers)
{
	auto it = headers.find("sec-fetch-site");
	if (it == headers.end())
		return false;
	return lower_ascii(trim_ws(it->second)) == "cross-site";
}

bool is_valid_http_origin_literal(std::string_view origin)
{
	std::string_view rest;
	if (origin.rfind("http://", 0u) == 0u)
		rest = origin.substr(7u);
	else if (origin.rfind("https://", 0u) == 0u)
		rest = origin.substr(8u);
	else
		return false;
	if (rest.empty())
		return false;
	for (unsigned char c : rest) {
		if (c <= 0x20u || c >= 0x7Fu || c == '/' || c == '?' || c == '#' || c == '\\')
			return false;
	}
	return true;
}

int parse_cors_origin_config(const std::string &raw,
			     bool &wildcard_out,
			     std::vector<std::string> &allowed_out,
			     std::string *err)
{
	wildcard_out = false;
	allowed_out.clear();
	const std::string trimmed = trim_ws(raw);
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

bool is_valid_api_key(std::string_view key)
{
	if (key.empty())
		return true;
	for (unsigned char c : key) {
		if (c <= 0x20u || c >= 0x7Fu)
			return false;
	}
	return true;
}

bool constant_time_equals(std::string_view input, std::string_view expected)
{
	volatile uint8_t diff = (input.size() == expected.size()) ? 0u : 1u;
	for (size_t i = 0u; i < expected.size(); ++i) {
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
		if (!constant_time_equals(v.substr(tok_start), expected_key))
			return false;
	}
	if (auto xit = headers.find("x-api-key"); xit != headers.end()) {
		saw_credential = true;
		if (!constant_time_equals(xit->second, expected_key))
			return false;
	}
	return saw_credential;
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
	case 408: return "Request Timeout";
	case 409: return "Conflict";
	case 413: return "Payload Too Large";
	case 500: return "Internal Server Error";
	case 502: return "Bad Gateway";
	case 503: return "Service Unavailable";
	default:  return "Error";
	}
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
		} else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			pollfd pfd{fd, POLLOUT, 0};
			int pr = ::poll(&pfd, 1, 30000);
			if (pr < 0 && errno == EINTR)
				continue;
			if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)))
				return false;
		} else {
			return false;
		}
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

struct HttpRequest {
	std::string                                  method;
	std::string                                  target; /* raw path + query */
	std::string                                  path;   /* path without query */
	std::unordered_map<std::string, std::string> headers;
	std::string                                  body;
};

int read_chunked_request_body(int fd, std::string &buf, size_t offset, size_t max_body_bytes,
                              std::string &out_body)
{
	out_body.clear();
	size_t pos = offset;
	char tmp[8192];

	auto ensure_bytes = [&](size_t need) -> int {
		while (buf.size() < need) {
			pollfd pfd{fd, POLLIN, 0};
			int rc = ::poll(&pfd, 1, 30000);
			if (rc < 0 && errno == EINTR)
				continue;
			if (rc <= 0)
				return -ETIMEDOUT;
			ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				return -ECONNRESET;
			buf.append(tmp, static_cast<size_t>(n));
			if (buf.size() > max_body_bytes + kMaxHeaderBytes)
				return -EFBIG;
		}
		return 0;
	};

	for (;;) {
		size_t crlf = std::string::npos;
		while ((crlf = buf.find("\r\n", pos)) == std::string::npos) {
			if (buf.size() - pos > kMaxChunkLineBytes)
				return -EINVAL;
			int rc = ensure_bytes(buf.size() + 1u);
			if (rc != 0)
				return rc;
		}
		if (crlf - pos > kMaxChunkLineBytes)
			return -EINVAL;
		std::string size_str = buf.substr(pos, crlf - pos);
		size_t semi = size_str.find(';');
		if (semi != std::string::npos)
			size_str.resize(semi);
		size_str = trim_ws(size_str);
		uint64_t chunk_len = 0u;
		if (!parse_strict_hex_u64(size_str, chunk_len))
			return -EINVAL;
		pos = crlf + 2u;
		if (chunk_len == 0u)
			return 0;
		if (chunk_len > max_body_bytes - out_body.size())
			return -EFBIG;
		const size_t chunk_sz = static_cast<size_t>(chunk_len);
		if (chunk_sz > SIZE_MAX - pos - 2u)
			return -EFBIG;
		int rc = ensure_bytes(pos + chunk_sz + 2u);
		if (rc != 0)
			return rc;
		out_body.append(buf, pos, chunk_sz);
		pos += chunk_sz;
		if (buf[pos] != '\r' || buf[pos + 1u] != '\n')
			return -EINVAL;
		pos += 2u;
	}
}

int read_http_request(int fd, size_t max_body_bytes, HttpRequest &out)
{
	std::string raw;
	char buf[8192];
	size_t hdr_end = std::string::npos;

	while (hdr_end == std::string::npos) {
		pollfd pfd{fd, POLLIN, 0};
		int rc = ::poll(&pfd, 1, 30000);
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0)
			return -ETIMEDOUT;
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n == 0)
			return raw.empty() ? -EAGAIN : -EINVAL;
		if (n < 0)
			return -errno;
		raw.append(buf, static_cast<size_t>(n));
		hdr_end = raw.find("\r\n\r\n");
		if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes)
			return -EFBIG;
	}

	const std::string hdr_block = raw.substr(0u, hdr_end);
	std::istringstream iss(hdr_block);
	std::string req_line;
	if (!std::getline(iss, req_line))
		return -EINVAL;
	if (!req_line.empty() && req_line.back() == '\r')
		req_line.pop_back();
	{
		std::istringstream rl(req_line);
		std::string version;
		if (!(rl >> out.method >> out.target >> version))
			return -EINVAL;
	}
	size_t qpos = out.target.find('?');
	out.path = (qpos == std::string::npos) ? out.target : out.target.substr(0u, qpos);

	std::string line;
	while (std::getline(iss, line)) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (line.empty())
			continue;
		size_t colon = line.find(':');
		if (colon == std::string::npos)
			continue;
		const std::string k = lower_ascii(trim_ws(line.substr(0u, colon)));
		const std::string v = trim_ws(line.substr(colon + 1u));
		const bool single_only = (k == "host" || k == "origin" || k == "sec-fetch-site" ||
					  k == "authorization" || k == "x-api-key" || k == "content-length");
		if (auto it = out.headers.find(k); it != out.headers.end()) {
			if (single_only)
				return -EINVAL;
			it->second += ", " + v;
		} else {
			out.headers[k] = v;
		}
	}

	if (auto exp_it = out.headers.find("expect");
	    exp_it != out.headers.end() && lower_ascii(exp_it->second).find("100-continue") != std::string::npos) {
		static constexpr const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
		(void)send_all(fd, kContinue, sizeof(kContinue) - 1u);
	}

	const size_t body_start = hdr_end + 4u;
	auto te_it = out.headers.find("transfer-encoding");
	if (te_it != out.headers.end() && lower_ascii(te_it->second).find("chunked") != std::string::npos)
		return read_chunked_request_body(fd, raw, body_start, max_body_bytes, out.body);

	size_t content_len = 0u;
	if (auto cl_it = out.headers.find("content-length"); cl_it != out.headers.end()) {
		if (cl_it->second.empty())
			return -EINVAL;
		for (char c : cl_it->second) {
			if (c < '0' || c > '9')
				return -EINVAL;
		}
		char *endp = nullptr;
		errno = 0;
		unsigned long long parsed = std::strtoull(cl_it->second.c_str(), &endp, 10);
		if (errno != 0 || !endp || *endp != '\0')
			return -EINVAL;
		if (parsed > max_body_bytes)
			return -EFBIG;
		content_len = static_cast<size_t>(parsed);
	}
	while (raw.size() < body_start + content_len) {
		pollfd pfd{fd, POLLIN, 0};
		int rc = ::poll(&pfd, 1, 30000);
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0)
			return -ETIMEDOUT;
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return -ECONNRESET;
		raw.append(buf, static_cast<size_t>(n));
	}
	out.body = raw.substr(body_start, content_len);
	return 0;
}

void append_cors_headers(std::ostringstream &oss, const std::string &allow_origin, bool vary)
{
	if (!allow_origin.empty())
		oss << "Access-Control-Allow-Origin: " << allow_origin << "\r\n";
	if (vary)
		oss << "Vary: Origin\r\n";
}

void send_http_response(int fd,
			int status,
			const char *content_type,
			std::string_view body,
			const std::string &allow_origin,
			bool vary,
			const std::string &extra_headers = "")
{
	std::ostringstream oss;
	oss << "HTTP/1.1 " << status << " " << http_status_text(status) << "\r\n";
	if (content_type && content_type[0] != '\0')
		oss << "Content-Type: " << content_type << "\r\n";
	oss << "Content-Length: " << body.size() << "\r\n";
	append_cors_headers(oss, allow_origin, vary);
	if (!extra_headers.empty())
		oss << extra_headers;
	oss << "Connection: close\r\n\r\n";
	const std::string hdr = oss.str();
	(void)send_all(fd, hdr.data(), hdr.size());
	if (!body.empty())
		(void)send_all(fd, body.data(), body.size());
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
                         const std::string &message, const std::string &allow_origin, bool vary,
                         const std::string &extra_headers = "")
{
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
	send_http_response(fd, status, "application/json", payload, allow_origin, vary,
	                   extra_headers);
}

void send_error_json(int fd, int status, bool is_anthropic, const char *openai_type,
                     const char *openai_code, const char *anthropic_type,
                     const std::string &message, const std::string &allow_origin, bool vary,
                     const std::string &extra_headers = "")
{
	send_error_envelope(fd, status,
	                    is_anthropic ? ErrorEnvelope::Anthropic : ErrorEnvelope::OpenAi,
	                    openai_type, openai_code, anthropic_type, message, allow_origin, vary,
	                    extra_headers);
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

/* Rewrite top-level "model", Anthropic "message.model", and Responses "response.model" in one SSE line. */
std::string rewrite_sse_line_model(std::string_view line, const std::string &requested_model)
{
	std::string_view trimmed = line;
	std::string_view ending;
	if (!trimmed.empty() && trimmed.back() == '\n') {
		trimmed.remove_suffix(1u);
		if (!trimmed.empty() && trimmed.back() == '\r') {
			trimmed.remove_suffix(1u);
			ending = "\r\n";
		} else {
			ending = "\n";
		}
	}
	if (trimmed.rfind("data:", 0u) != 0u)
		return std::string(line);
	std::string_view payload = trimmed.substr(5u);
	while (!payload.empty() && (payload.front() == ' ' || payload.front() == '\t'))
		payload.remove_prefix(1u);
	if (payload.empty() || payload == "[DONE]" || payload.front() != '{')
		return std::string(line);

	JsonValue obj;
	if (json_parse(payload, obj, nullptr, JsonParseOptions{.preserve_key_order = true}) != 0 || !obj.is_object())
		return std::string(line);

	bool changed = false;
	if (const JsonValue *mv = obj.find("model"); mv && mv->is_string()) {
		obj["model"] = requested_model;
		changed      = true;
	}
	if (const JsonValue *msg = obj.find("message"); msg && msg->is_object()) {
		if (const JsonValue *mm = msg->find("model"); mm && mm->is_string()) {
			obj["message"]["model"] = requested_model;
			changed                 = true;
		}
	}
	if (const JsonValue *resp = obj.find("response"); resp && resp->is_object()) {
		if (const JsonValue *rm = resp->find("model"); rm && rm->is_string()) {
			obj["response"]["model"] = requested_model;
			changed                  = true;
		}
	}
	if (!changed)
		return std::string(line);
	return "data: " + json_dumps_python(obj, JsonDumpsOptions{.compact = true}) + std::string(ending);
}

bool try_extract_sse_response_id(std::string_view line, std::string &out_id)
{
	std::string_view trimmed = line;
	while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r'))
		trimmed.remove_suffix(1u);
	if (trimmed.rfind("data:", 0u) != 0u)
		return false;
	std::string_view payload = trimmed.substr(5u);
	while (!payload.empty() && (payload.front() == ' ' || payload.front() == '\t'))
		payload.remove_prefix(1u);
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

void send_response_not_found(int client_fd, const std::string &allow_origin, bool vary)
{
	send_error_json(client_fd, 404, false, "invalid_request_error", "response_not_found",
	                "not_found_error", "Response not found", allow_origin, vary);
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

class IncrementalChunkDecoder {
public:
	enum class State { SizeLine, Data, DataCrlf, Done, Error };

	void feed(std::string_view in, std::string &out)
	{
		buf_.append(in.data(), in.size());
		for (;;) {
			if (state_ == State::SizeLine) {
				size_t crlf = buf_.find("\r\n");
				if (crlf == std::string::npos) {
					if (buf_.size() > kMaxChunkLineBytes)
						state_ = State::Error;
					return;
				}
				if (crlf > kMaxChunkLineBytes) {
					state_ = State::Error;
					return;
				}
				std::string hex = buf_.substr(0u, crlf);
				size_t semi = hex.find(';');
				if (semi != std::string::npos)
					hex.resize(semi);
				hex = trim_ws(hex);
				uint64_t n = 0u;
				if (!parse_strict_hex_u64(hex, n) || n > static_cast<uint64_t>(SIZE_MAX)) {
					state_ = State::Error;
					return;
				}
				buf_.erase(0u, crlf + 2u);
				if (n == 0u) {
					state_ = State::Done;
					return;
				}
				remaining_ = static_cast<size_t>(n);
				state_     = State::Data;
			} else if (state_ == State::Data) {
				if (buf_.empty())
					return;
				size_t take = std::min(remaining_, buf_.size());
				out.append(buf_, 0u, take);
				buf_.erase(0u, take);
				remaining_ -= take;
				if (remaining_ == 0u)
					state_ = State::DataCrlf;
			} else if (state_ == State::DataCrlf) {
				if (buf_.size() < 2u)
					return;
				buf_.erase(0u, 2u);
				state_ = State::SizeLine;
			} else {
				return;
			}
		}
	}

	bool done() const { return state_ == State::Done || state_ == State::Error; }
	bool finished_cleanly() const
	{
		return state_ == State::Done;
	}
	bool failed() const
	{
		return state_ == State::Error;
	}

private:
	State       state_     = State::SizeLine;
	size_t      remaining_ = 0u;
	std::string buf_;
};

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

/* Extract and percent-decode `key` from a raw request target's query string. */
std::string query_param(std::string_view target, std::string_view key)
{
	const size_t qpos = target.find('?');
	if (qpos == std::string_view::npos)
		return {};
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
			return {};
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
	return {};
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
		"unified-first | metal-only | prefill-first | cuda-first\n"
		"  --auto-disagg / --no-auto-disagg\n"
		"                               enable or disable calibration-gated auto "
		"PrefillDecode / PrefillAccel\n"
		"  --experimental-multi-egpu / --no-experimental-multi-egpu\n"
		"                               enable or disable >1 concurrent external GPU "
		"(default: off)\n"
		"  --max-loaded N               Max concurrently loaded models (0 = unlimited, "
		"default: 4)\n"
		"  --idle-ttl DUR               Default per-model idle unload TTL (e.g. 10m, 300s, "
		"off; default: 10m)\n"
		"  --load-wait-timeout DUR      Max wait for cold load or busy capacity (default: "
		"60s)\n"
		"  --shutdown-timeout DUR       Drain timeout on SIGINT/SIGTERM (default: 10s)\n"
		"  --egpu-health-interval DUR   Periodic eGPU hot-plug/disconnect probe interval "
		"(e.g. 5s, off; default: 5s)\n"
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

std::string escape_prom_label(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s) {
		if (c == '\\')
			out += "\\\\";
		else if (c == '"')
			out += "\\\"";
		else if (c == '\n')
			out += "\\n";
		else
			out.push_back(c);
	}
	return out;
}

JsonValue fit_plan_to_json(const FitPlan &plan)
{
	JsonValue obj = JsonValue::make_object();
	obj["fits"]             = plan.fits;
	obj["mode"]             = fit_exec_mode_name(plan.chosen_mode);
	obj["context_len"]      = static_cast<int64_t>(plan.resolved_context_len);
	obj["metal_bytes"]      = static_cast<int64_t>(plan.metal_bytes);
	obj["hip_bytes"]        = static_cast<int64_t>(plan.hip_bytes);
	obj["cuda_bytes"] = static_cast<int64_t>(plan.cuda_bytes);
	if (!plan.first_device_id.empty())
		obj["first_device_id"] = plan.first_device_id;
	if (!plan.second_device_id.empty())
		obj["second_device_id"] = plan.second_device_id;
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
				      "metal-only, prefill-first, or cuda-first)";
				return -EINVAL;
			}
			out.auto_policy = p;
		} else if (a == "--auto-disagg") {
			out.auto_disagg = true;
		} else if (a == "--no-auto-disagg") {
			out.auto_disagg = false;
		} else if (a == "--experimental-multi-egpu") {
			out.experimental_multi_egpu = true;
		} else if (a == "--no-experimental-multi-egpu") {
			out.experimental_multi_egpu = false;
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
		} else if (a == "--egpu-health-interval" || split_eq("--egpu-health-interval", v)) {
			if (!need_val("--egpu-health-interval", v))
				return -EINVAL;
			uint32_t sec = 0u;
			if (!parse_duration_sec(v, sec)) {
				err = "invalid --egpu-health-interval duration: " + v;
				return -EINVAL;
			}
			out.egpu_health_interval_sec = sec;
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

bool client_socket_disconnected(int fd)
{
	if (fd < 0)
		return true;
	struct pollfd pfd{};
	pfd.fd     = fd;
	pfd.events = POLLIN | POLLHUP | POLLERR;
	const int prc = ::poll(&pfd, 1u, 0);
	if (prc <= 0)
		return false;
	if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0)
		return true;
	if ((pfd.revents & POLLIN) != 0) {
		char    b = 0;
		ssize_t n = ::recv(fd, &b, 1u, MSG_PEEK | MSG_DONTWAIT);
		if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
			return true;
	}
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
                                                   const CorsPolicy &cors,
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
	send_http_response(client_fd, 200, "application/json", json_stringify(out),
	                   cors.allow_origin, cors.vary);
}

ActiveKeepAwake::Lease CinderRouterServer::keep_awake_lease()
{
	return keep_awake_ ? keep_awake_->acquire_lease() : ActiveKeepAwake::Lease{};
}

void CinderRouterServer::handle_ollama_pull(int client_fd,
                                            const CorsPolicy &cors,
                                            const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors.allow_origin, cors.vary);
		return;
	}
	OllamaPullRequest pr;
	std::string       perr;
	if (parse_ollama_pull_request(j, pr, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr,
		                    cors.allow_origin, cors.vary);
		return;
	}

	std::string repo;
	std::string rev;
	std::string file_filter;
	if (!parse_hf_model_ref(pr.model, repo, rev, file_filter)) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_model_ref", "invalid_request_error",
		                    "invalid Hugging Face model reference: " + pr.model,
		                    cors.allow_origin, cors.vary);
		return;
	}

	const std::string pull_key = normalize_hf_pull_key(repo, file_filter);
	{
		std::lock_guard<std::mutex> lk(api_pull_mu_);
		for (const auto &k : active_api_pulls_) {
			if (pull_delete_keys_conflict(k, pull_key)) {
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
				                    "pull_in_progress", "conflict",
				                    "pull already in progress for " + pr.model,
				                    cors.allow_origin, cors.vary);
				return;
			}
		}
		for (const auto &k : active_api_deletes_) {
			if (pull_delete_keys_conflict(k, pull_key)) {
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
				                    "delete_in_progress", "conflict",
				                    "delete already in progress for " + pr.model,
				                    cors.allow_origin, cors.vary);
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
	popts.should_cancel           = [this, client_fd]() {
		return stop_requested_.load(std::memory_order_acquire) ||
		       client_socket_disconnected(client_fd);
	};

	auto send_chunk = [&](const std::string &line) -> bool {
		std::ostringstream ch;
		ch << std::hex << line.size() << "\r\n" << line << "\r\n";
		const std::string wire = ch.str();
		return send_all(client_fd, wire.data(), wire.size());
	};

	const PullModelFn &pull_fn = opts_.pull_model_fn ? opts_.pull_model_fn : PullModelFn(pull_hf_model);

	if (pr.stream) {
		std::ostringstream hdr;
		hdr << "HTTP/1.1 200 OK\r\n"
		    << "Content-Type: application/x-ndjson\r\n"
		    << "Transfer-Encoding: chunked\r\n";
		append_cors_headers(hdr, cors.allow_origin, cors.vary);
		hdr << "Connection: close\r\n\r\n";
		const std::string hdr_s = hdr.str();
		if (!send_all(client_fd, hdr_s.data(), hdr_s.size()))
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
			(void)send_all(client_fd, "0\r\n\r\n", 5u);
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
			(void)send_all(client_fd, "0\r\n\r\n", 5u);
			return;
		}
		(void)send_chunk(format_ollama_status("success") + "\n");
		(void)send_all(client_fd, "0\r\n\r\n", 5u);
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
		send_error_envelope(client_fd, status, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "pull_failed", "api_error", msg, cors.allow_origin, cors.vary);
		return;
	}
	std::string rerr;
	int         rrc = 0;
	{
		std::lock_guard<std::mutex> llk(lifecycle_mu_);
		rrc = refresh_discovered_catalog(&rerr);
	}
	if (rrc != 0) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "catalog_refresh_failed", "api_error",
		                    rerr.empty() ? "failed to register pulled model in catalog" : rerr,
		                    cors.allow_origin, cors.vary);
		return;
	}
	send_http_response(client_fd, 200, "application/json", format_ollama_status("success"),
	                   cors.allow_origin, cors.vary);
}

void CinderRouterServer::handle_ollama_delete(int client_fd,
                                              const CorsPolicy &cors,
                                              const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors.allow_origin, cors.vary);
		return;
	}
	OllamaDeleteRequest dr;
	std::string         perr;
	if (parse_ollama_delete_request(j, dr, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr,
		                    cors.allow_origin, cors.vary);
		return;
	}

	std::lock_guard<std::mutex> llk(lifecycle_mu_);

	/* 1. Custom overlay in OllamaModelStore (base weights untouched). */
	if (ollama_store_) {
		bool        removed = false;
		std::string serr;
		const int   erc = ollama_store_->erase(dr.model, &removed, &serr);
		if (erc != 0) {
			send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
			                    "store_error", "api_error",
			                    serr.empty() ? "failed to update custom model store" : serr,
			                    cors.allow_origin, cors.vary);
			return;
		}
		if (removed) {
			send_http_response(client_fd, 200, "application/json", "{}",
			                   cors.allow_origin, cors.vary);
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
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (target_id.empty()) {
		send_error_envelope(client_fd, 404, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "model '" + dr.model + "' not found",
		                    cors.allow_origin, cors.vary);
		return;
	}

	/* Coordinate with concurrent pulls/deletes under api_pull_mu_ using normalized keys. */
	const std::string del_key = normalize_model_key_for_lock(target_id);
	{
		std::lock_guard<std::mutex> plk(api_pull_mu_);
		for (const auto &k : active_api_pulls_) {
			if (pull_delete_keys_conflict(k, del_key)) {
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
				                    "pull_in_progress", "conflict",
				                    "cannot delete model '" + target_id +
				                            "' while pull is in progress",
				                    cors.allow_origin, cors.vary);
				return;
			}
		}
		for (const auto &k : active_api_deletes_) {
			if (pull_delete_keys_conflict(k, del_key)) {
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
				                    "delete_in_progress", "conflict",
				                    "delete already in progress for '" + target_id + "'",
				                    cors.allow_origin, cors.vary);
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
			                    cors.allow_origin, cors.vary);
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
		                    cors.allow_origin, cors.vary);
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
					send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
					                    "model_pinned", "conflict",
					                    "cannot delete pinned model '" + target_id + "'",
					                    cors.allow_origin, cors.vary);
					return;
				}
				if (sl.active_requests > 0u || sl.state == SlotState::Loading) {
					rlk.unlock();
					send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
					                    "model_busy", "conflict",
					                    "model '" + target_id + "' is currently busy",
					                    cors.allow_origin, cors.vary);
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
			                    droperr.empty() ? "failed to detach model before delete" : droperr,
			                    cors.allow_origin, cors.vary);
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
				send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
				                    "model_busy", "conflict",
				                    "model '" + target_id + "' is currently busy",
				                    cors.allow_origin, cors.vary);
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
		                    "model '" + target_id + "' not found in cache",
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (rrc != 0) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "delete_failed", "api_error",
		                    rerr.empty() ? "failed to delete cached model" : rerr,
		                    cors.allow_origin, cors.vary);
		return;
	}
	send_http_response(client_fd, 200, "application/json", "{}", cors.allow_origin, cors.vary);
}

void CinderRouterServer::handle_ollama_copy(int client_fd,
                                            const CorsPolicy &cors,
                                            const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors.allow_origin, cors.vary);
		return;
	}
	OllamaCopyRequest cpr;
	std::string       perr;
	if (parse_ollama_copy_request(j, cpr, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr,
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (!is_valid_custom_ollama_model_name(cpr.destination)) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_model_name", "invalid_request_error",
		                    "invalid destination model name: " + cpr.destination,
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (!ollama_store_) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "store_unavailable", "api_error",
		                    "custom model store is unavailable", cors.allow_origin, cors.vary);
		return;
	}

	std::lock_guard<std::mutex> llk(lifecycle_mu_);
	const RouterConfig          cfg = copy_config();
	if (name_collides_with_base_catalog(cfg, cpr.destination)) {
		send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
		                    "model_name_conflict", "conflict",
		                    "cannot overwrite configured or cached model '" + cpr.destination + "'",
		                    cors.allow_origin, cors.vary);
		return;
	}

	const RouterModelConfig        *base = nullptr;
	std::optional<RouterProfile>    prof;
	std::vector<std::string>        adapters;
	std::optional<CustomOllamaModel> src_custom;
	if (!resolve_custom_or_router_model(cfg, cpr.source, base, prof, adapters, &src_custom) || !base) {
		send_error_envelope(client_fd, 404, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "source model '" + cpr.source + "' not found",
		                    cors.allow_origin, cors.vary);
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
		                    serr.empty() ? "failed to save copied model" : serr,
		                    cors.allow_origin, cors.vary);
		return;
	}
	send_http_response(client_fd, 200, "application/json", "{}", cors.allow_origin, cors.vary);
}

void CinderRouterServer::handle_ollama_create(int client_fd,
                                              const CorsPolicy &cors,
                                              const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) != 0 || !j.is_object()) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors.allow_origin, cors.vary);
		return;
	}
	OllamaCreateRequest crt;
	std::string         perr;
	if (parse_ollama_create_request(j, crt, perr) != 0) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_request", "invalid_request_error", perr,
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (!is_valid_custom_ollama_model_name(crt.model)) {
		send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
		                    "invalid_model_name", "invalid_request_error",
		                    "invalid custom model name: " + crt.model,
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (!ollama_store_) {
		send_error_envelope(client_fd, 500, ErrorEnvelope::Ollama, "server_error",
		                    "store_unavailable", "api_error",
		                    "custom model store is unavailable", cors.allow_origin, cors.vary);
		return;
	}

	std::lock_guard<std::mutex> llk(lifecycle_mu_);
	const RouterConfig          cfg = copy_config();
	if (name_collides_with_base_catalog(cfg, crt.model)) {
		send_error_envelope(client_fd, 409, ErrorEnvelope::Ollama, "conflict",
		                    "model_name_conflict", "conflict",
		                    "cannot overwrite configured or cached model '" + crt.model + "'",
		                    cors.allow_origin, cors.vary);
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
		                    "base model '" + crt.from + "' not found",
		                    cors.allow_origin, cors.vary);
		return;
	}

	/* Validate every requested adapter against the base model's configured lora_names. */
	for (const std::string &ad : crt.adapters) {
		if (ad.find('/') != std::string::npos || ad.find('\\') != std::string::npos ||
		    ad.find("..") != std::string::npos) {
			send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
			                    "invalid_adapter", "invalid_request_error",
			                    "adapter must be a named LoRA on the base model, not a path: " + ad,
			                    cors.allow_origin, cors.vary);
			return;
		}
		if (std::find(base->lora_names.begin(), base->lora_names.end(), ad) ==
		    base->lora_names.end()) {
			send_error_envelope(client_fd, 400, ErrorEnvelope::Ollama, "invalid_request_error",
			                    "unknown_adapter", "invalid_request_error",
			                    "unknown LoRA adapter '" + ad + "' for base model '" + base->id + "'",
			                    cors.allow_origin, cors.vary);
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
		                    serr.empty() ? "failed to persist custom model" : serr,
		                    cors.allow_origin, cors.vary);
		return;
	}

	if (crt.stream) {
		std::string ndjson;
		ndjson += format_ollama_status("reading model metadata") + "\n";
		ndjson += format_ollama_status("writing manifest") + "\n";
		ndjson += format_ollama_status("success") + "\n";
		send_http_response(client_fd, 200, "application/x-ndjson", ndjson,
		                   cors.allow_origin, cors.vary);
		return;
	}
	send_http_response(client_fd, 200, "application/json", format_ollama_status("success"),
	                   cors.allow_origin, cors.vary);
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

void CinderRouterServer::probe_devices_now(const std::string &reactive_device_id)
{
	if (pool_)
		pool_->probe_devices_now(reactive_device_id);
}

int CinderRouterServer::start(std::string *err)
{
	if (started_) {
		set_err(err, "router server already started");
		return -EALREADY;
	}
	if (!is_valid_api_key(opts_.api_key)) {
		set_err(err, "invalid --api-key (must be printable non-whitespace ASCII)");
		return -EINVAL;
	}
	if (int crc = parse_cors_origin_config(opts_.cors_origin, cors_wildcard_, cors_allowed_origins_, err);
	    crc != 0) {
		return crc;
	}
	if (opts_.max_connections == 0u)
		opts_.max_connections = 64u;
	if (opts_.socket_path.empty())
		opts_.socket_path = default_socket_path();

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

static void apply_cli_overrides_to_config(RouterConfig &cfg, const RouterCliOverrides &ov)
{
	if (ov.host.has_value())                  cfg.host                  = *ov.host;
	if (ov.port.has_value())                  cfg.port                  = *ov.port;
	if (ov.auto_policy.has_value())           cfg.auto_policy           = *ov.auto_policy;
	if (ov.auto_disagg.has_value())
		cfg.auto_disagg = *ov.auto_disagg;
	if (ov.experimental_multi_egpu.has_value())
		cfg.experimental_multi_egpu = *ov.experimental_multi_egpu;
	if (ov.max_loaded.has_value())            cfg.max_loaded            = *ov.max_loaded;
	if (ov.idle_ttl_sec.has_value())          cfg.idle_ttl_sec          = *ov.idle_ttl_sec;
	if (ov.load_wait_timeout_sec.has_value()) cfg.load_wait_timeout_sec = *ov.load_wait_timeout_sec;
	if (ov.shutdown_timeout_sec.has_value())  cfg.shutdown_timeout_sec  = *ov.shutdown_timeout_sec;
	if (ov.egpu_health_interval_sec.has_value())
		cfg.egpu_health_interval_sec = *ov.egpu_health_interval_sec;
	if (ov.no_discover_cache) {
		cfg.discover_cache = false;
		cfg.models.erase(std::remove_if(cfg.models.begin(), cfg.models.end(),
						[](const RouterModelConfig &m) { return m.discovered; }),
				 cfg.models.end());
	}
	if (ov.keep_awake.has_value())
		cfg.keep_awake = *ov.keep_awake;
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
}

int CinderRouterServer::reload_config(std::string *err)
{
	std::lock_guard<std::mutex> rlk(reload_mu_);
	RouterConfig cur = copy_config();
	RouterConfig next;
	const std::string models_dir = cur.models_dir.empty() ? default_models_dir() : cur.models_dir;
	const std::optional<bool> multi_egpu_ov =
		opts_.cli_overrides.has_value() ? opts_.cli_overrides->experimental_multi_egpu
						: std::nullopt;
	int rc = load_router_config(cur.config_path, models_dir, opts_.allow_auto_pull, next, err,
	                            multi_egpu_ov);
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
	{
		std::lock_guard<std::mutex> lk(cfg_mu_);
		cfg_ = next;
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
	{
		std::lock_guard<std::mutex> lk(cfg_mu_);
		cfg_ = new_cfg;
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
				send_error_json(cfd, 503, false, "server_error", "too_many_connections",
						"overloaded_error", "router connection limit reached", "", false);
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
	HttpRequest req;
	int rrc = read_http_request(client_fd,
	                            max_request_body_bytes_.load(std::memory_order_acquire), req);
	if (rrc == -EAGAIN)
		return;
	const ErrorEnvelope err_env =
		req.path.empty() ? ErrorEnvelope::OpenAi : error_envelope_for_path(req.path);
	if (rrc == -EFBIG) {
		send_error_envelope(client_fd, 413, err_env, "invalid_request_error",
		                    "payload_too_large", "request_too_large",
		                    "request payload too large", "", false);
		return;
	}
	if (rrc == -ETIMEDOUT) {
		send_error_envelope(client_fd, 408, err_env, "invalid_request_error",
		                    "request_timeout", "invalid_request_error", "request timed out",
		                    "", false);
		return;
	}
	if (rrc != 0) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error", "bad_request",
		                    "invalid_request_error", "malformed HTTP request", "", false);
		return;
	}

	/* Block DNS rebinding on loopback listeners (matching cinder-serve). */
	if (bound_loopback_) {
		if (auto hit = req.headers.find("host");
		    hit != req.headers.end() && !is_loopback_host_header(hit->second)) {
			send_error_envelope(
				client_fd, 403, err_env, "invalid_request_error", "host_forbidden",
				"permission_error",
				"non-loopback Host header rejected on loopback listener", "",
				false);
			return;
		}
	}

	/* Evaluate CORS */
	CorsPolicy cors;
	bool origin_rejected = false;
	if (auto oit = req.headers.find("origin"); oit != req.headers.end()) {
		const std::string &origin = oit->second;
		if (origin.find('\r') != std::string::npos || origin.find('\n') != std::string::npos) {
			origin_rejected = true;
		} else if (cors_wildcard_) {
			cors.allow_origin = "*";
		} else if (!cors_allowed_origins_.empty()) {
			bool matched = false;
			for (const auto &a : cors_allowed_origins_) {
				if (a == origin) {
					cors.allow_origin = origin;
					cors.vary         = true;
					matched           = true;
					break;
				}
			}
			if (!matched)
				origin_rejected = true;
		} else if (is_loopback_origin(origin)) {
			cors.allow_origin = origin;
			cors.vary         = true;
		} else {
			origin_rejected = true;
		}
	} else if (cors_wildcard_) {
		cors.allow_origin = "*";
	}

	if (origin_rejected) {
		send_error_envelope(client_fd, 403, err_env, "invalid_request_error",
		                    "origin_forbidden", "permission_error",
		                    "Origin not allowed by CORS policy", "", false);
		return;
	}

	if (req.method == "OPTIONS") {
		send_http_response(client_fd, 204, nullptr, "", cors.allow_origin, cors.vary,
				   "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
				   "Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta\r\n"
				   "Access-Control-Max-Age: 86400\r\n");
		return;
	}

	/* Reject cross-site browser POST/DELETE requests when no explicit CORS opt-in is configured. */
	if ((req.method == "POST" || req.method == "DELETE") &&
	    !cors_wildcard_ && cors_allowed_origins_.empty() &&
	    is_cross_site_fetch(req.headers)) {
		send_error_envelope(client_fd, 403, err_env, "invalid_request_error",
		                    "cross_site_forbidden", "permission_error",
		                    "cross-site browser " + req.method + " rejected", "", false);
		return;
	}
	/* Health endpoints are always unauthenticated */
	if (req.path == "/health" || req.path == "/v1/health") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
			return;
		}
		const RouterConfig cfg        = copy_config();
		const PoolStatusSnapshot snap = pool_->snapshot();
		JsonValue out = JsonValue::make_object();
		out["status"]            = "ok";
		out["mode"]              = "router";
		out["loaded_models"]     = static_cast<int64_t>(snap.loaded_count);
		out["configured_models"] = static_cast<int64_t>(cfg.models.size());
		send_http_response(client_fd, 200, "application/json", json_stringify(out),
				   cors.allow_origin, cors.vary);
		return;
	}

	/* Enforce external API key on all other endpoints */
	if (!verify_request_api_key(req.headers, opts_.api_key)) {
		send_error_envelope(client_fd, 401, err_env, "authentication_error",
		                    "invalid_api_key", "authentication_error",
		                    "invalid or missing API key", cors.allow_origin, cors.vary);
		return;
	}

	/* GET /v1/models */
	if (req.path == "/v1/models") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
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
				item["estimated_cuda_bytes"] =
					static_cast<int64_t>(sl->plan.cuda_bytes);
			} else {
				ctx_len = static_cast<int64_t>(m.context_len);
				item["mode"]                  = m.mode_auto ? "auto" : fit_exec_mode_name(m.mode);
				item["context_length"] = ctx_len;
				item["max_model_len"] = ctx_len;
				item["estimated_metal_bytes"] = static_cast<int64_t>(sl ? sl->metal_reserved_bytes : 0u);
				item["estimated_hip_bytes"]   = static_cast<int64_t>(sl ? sl->hip_reserved_bytes : 0u);
				item["estimated_cuda_bytes"] =
					static_cast<int64_t>(sl ? sl->cuda_reserved_bytes : 0u);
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
		send_http_response(client_fd, 200, "application/json", json_stringify(root),
				   cors.allow_origin, cors.vary);
		return;
	}

	/* GET /api/version (Ollama compatibility) */
	if (req.path == "/api/version") {
		if (req.method != "GET") {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error", "method not allowed",
			                    cors.allow_origin, cors.vary);
			return;
		}
		JsonValue root = JsonValue::make_object();
		root["version"] = read_cinder_version(paths_);
		send_http_response(client_fd, 200, "application/json", json_stringify(root),
		                   cors.allow_origin, cors.vary);
		return;
	}

	/* GET /api/tags (Ollama compatibility: aggregates configured + discovered models without waking children) */
	if (req.path == "/api/tags") {
		if (req.method != "GET") {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error", "method not allowed",
			                    cors.allow_origin, cors.vary);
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
		send_http_response(client_fd, 200, "application/json", json_stringify(root),
		                   cors.allow_origin, cors.vary);
		return;
	}

	/* GET /api/ps (Ollama compatibility: aggregates currently loaded children from DevicePoolManager) */
	if (req.path == "/api/ps") {
		if (req.method != "GET") {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error", "method not allowed",
			                    cors.allow_origin, cors.vary);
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
			const uint64_t vram_bytes = sl.metal_reserved_bytes +
			                            sl.hip_reserved_bytes + sl.cuda_reserved_bytes;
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
			item["cuda_vram_bytes"] = static_cast<int64_t>(sl.cuda_reserved_bytes);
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
		send_http_response(client_fd, 200, "application/json", json_stringify(root),
		                   cors.allow_origin, cors.vary);
		return;
	}

	/* POST /api/pull, DELETE /api/delete, POST /api/copy, POST /api/create (Ollama model lifecycle) */
	if (req.path == "/api/pull" || req.path == "/api/delete" || req.path == "/api/copy" ||
	    req.path == "/api/create") {
		const char *expected = (req.path == "/api/delete") ? "DELETE" : "POST";
		if (req.method != expected) {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error",
			                    std::string("method not allowed; expected ") + expected,
			                    cors.allow_origin, cors.vary);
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
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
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
		hw["cuda_available"] = snap.hardware.cuda_available;
		hw["cuda_budget_bytes"] = static_cast<int64_t>(snap.cuda_budget_bytes);
		hw["cuda_reserved_bytes"] = static_cast<int64_t>(snap.cuda_reserved_bytes);
		hw["pinned_cuda_bytes"] = static_cast<int64_t>(snap.pinned_cuda_bytes);
		hw["loaded_count"]         = static_cast<int64_t>(snap.loaded_count);
		hw["max_loaded"]           = static_cast<int64_t>(snap.max_loaded);
		JsonValue devs = JsonValue::make_array();
		for (const auto &d : snap.devices) {
			JsonValue dobj = JsonValue::make_object();
			dobj["id"] = d.id;
			dobj["kind"] = fit_gpu_choice_name(d.kind);
			dobj["device_index"] = static_cast<int64_t>(d.device_index);
			dobj["name"] = d.name;
			dobj["online"] = d.online;
			dobj["enabled"] = d.enabled;
			dobj["budget_bytes"] = static_cast<int64_t>(d.budget_bytes);
			dobj["reserved_bytes"] = static_cast<int64_t>(d.reserved_bytes);
			dobj["pinned_bytes"] = static_cast<int64_t>(d.pinned_bytes);
			devs.push_back(std::move(dobj));
		}
		hw["devices"] = std::move(devs);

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
			m["cuda_reserved_bytes"] = static_cast<int64_t>(sl.cuda_reserved_bytes);
			JsonValue rbd = JsonValue::make_object();
			for (const auto &kv : sl.reserved_by_device)
				rbd[kv.first] = static_cast<int64_t>(kv.second);
			m["reserved_by_device"] = std::move(rbd);
			if (sl.plan_valid) {
				m["mode"]           = fit_exec_mode_name(sl.plan.chosen_mode);
				m["context_length"] = static_cast<int64_t>(sl.plan.resolved_context_len);
				m["reason"]         = sl.plan.reason;
			}
			if (!sl.last_error.empty())
				m["last_error"] = sl.last_error;
			models.push_back(std::move(m));
		}

		JsonValue egpu_ev = JsonValue::make_object();
		egpu_ev["disconnects"] = static_cast<int64_t>(snap.egpu_disconnects_total);
		egpu_ev["reconnects"] = static_cast<int64_t>(snap.egpu_reconnects_total);
		egpu_ev["failovers"] = static_cast<int64_t>(snap.egpu_failovers_total);

		JsonValue root = JsonValue::make_object();
		root["status"]      = "ok";
		root["mode"]        = "router";
		root["auto_policy"] = auto_policy_name(cfg.auto_policy);
		root["hardware"]    = std::move(hw);
		root["egpu_events"] = std::move(egpu_ev);
		root["models"]      = std::move(models);
		root["keep_awake_active"] = keep_awake_ && keep_awake_->is_active();
		send_http_response(client_fd, 200, "application/json", json_stringify(root),
				   cors.allow_origin, cors.vary);
		return;
	}

	/* GET /metrics */
	if (req.path == "/metrics") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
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
		    << "cinder_router_reserved_bytes{device=\"cuda\"} " << snap.cuda_reserved_bytes
		    << "\n"
		    << "# HELP cinder_router_device_online 1 when a router device is online.\n"
		    << "# TYPE cinder_router_device_online gauge\n";
		for (const auto &d : snap.devices) {
			out << "cinder_router_device_online{device=\"" << escape_prom_label(d.id)
			    << "\"} " << (d.online ? 1 : 0) << "\n";
		}
		out << "# HELP cinder_router_device_budget_bytes Usable budget bytes per device.\n"
		    << "# TYPE cinder_router_device_budget_bytes gauge\n";
		for (const auto &d : snap.devices) {
			out << "cinder_router_device_budget_bytes{device=\""
			    << escape_prom_label(d.id) << "\"} " << d.budget_bytes << "\n";
		}
		out << "# HELP cinder_router_device_reserved_bytes Reserved memory bytes per "
		       "device.\n"
		    << "# TYPE cinder_router_device_reserved_bytes gauge\n";
		for (const auto &d : snap.devices) {
			out << "cinder_router_device_reserved_bytes{device=\""
			    << escape_prom_label(d.id) << "\"} " << d.reserved_bytes << "\n";
		}
		out << "# HELP cinder_router_evictions_total Pressure LRU evictions performed.\n"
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
		    << "# HELP cinder_router_egpu_disconnects_total Detected external GPU "
		       "disconnects.\n"
		    << "# TYPE cinder_router_egpu_disconnects_total counter\n"
		    << "cinder_router_egpu_disconnects_total " << snap.egpu_disconnects_total
		    << "\n"
		    << "# HELP cinder_router_egpu_reconnects_total Detected external GPU "
		       "hot-plug reconnects.\n"
		    << "# TYPE cinder_router_egpu_reconnects_total counter\n"
		    << "cinder_router_egpu_reconnects_total " << snap.egpu_reconnects_total << "\n"
		    << "# HELP cinder_router_egpu_failovers_total Automatic eGPU-to-Metal model "
		       "failovers.\n"
		    << "# TYPE cinder_router_egpu_failovers_total counter\n"
		    << "cinder_router_egpu_failovers_total " << snap.egpu_failovers_total << "\n"
		    << "# HELP cinder_router_keep_awake_active 1 while the router holds a power "
		       "assertion that prevents idle system sleep.\n"
		    << "# TYPE cinder_router_keep_awake_active gauge\n"
		    << "cinder_router_keep_awake_active "
		    << ((keep_awake_ && keep_awake_->is_active()) ? 1 : 0) << "\n";
		send_http_response(client_fd, 200, "text/plain; version=0.0.4; charset=utf-8", out.str(),
				   cors.allow_origin, cors.vary);
		return;
	}

	/* POST /v1/models/load */
	if (req.path == "/v1/models/load") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
			return;
		}
		JsonValue body;
		const JsonValue *mv = nullptr;
		if (json_parse(req.body, body) != 0 || !body.is_object() ||
		    !(mv = body.find("model")) || !mv->is_string() || mv->as_string().empty()) {
			send_error_json(client_fd, 400, false, "invalid_request_error", "model_required",
					"invalid_request_error", "field 'model' is required", cors.allow_origin, cors.vary);
			return;
		}
		const std::string requested = mv->as_string();
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (!resolve_router_model_name(cfg, requested, m, prof)) {
			send_error_json(client_fd, 404, false, "invalid_request_error", "model_not_found",
					"not_found_error", "unknown model: " + requested, cors.allow_origin, cors.vary);
			return;
		}
		const ActiveKeepAwake::Lease keep_awake_load = keep_awake_lease();
		AcquireResult acq = pool_->acquire(m->id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
		if (!acq.ok()) {
			const int st = (acq.error == AcquireError::NotFound) ? 404
				       : (acq.error == AcquireError::LoadFailed) ? 502 : 503;
			const std::string extra_hdr = (acq.error == AcquireError::DeviceOffline)
			                                      ? "Retry-After: 5\r\n"
			                                      : "";
			send_error_json(client_fd, st, false, "server_error",
			                acquire_error_name(acq.error), "overloaded_error",
			                acq.message, cors.allow_origin, cors.vary, extra_hdr);
			return;
		}
		acq.lease.release();
		JsonValue resp = JsonValue::make_object();
		resp["status"]    = "ready";
		resp["model"]     = m->id;
		resp["cold_load"] = acq.cold_load;
		resp["evicted"]   = static_cast<int64_t>(acq.evicted);
		resp["plan"]      = fit_plan_to_json(acq.plan);
		send_http_response(client_fd, 200, "application/json", json_stringify(resp),
				   cors.allow_origin, cors.vary);
		return;
	}

	/* POST /v1/models/unload */
	if (req.path == "/v1/models/unload") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
			return;
		}
		JsonValue body;
		const JsonValue *mv = nullptr;
		if (json_parse(req.body, body) != 0 || !body.is_object() ||
		    !(mv = body.find("model")) || !mv->is_string() || mv->as_string().empty()) {
			send_error_json(client_fd, 400, false, "invalid_request_error", "model_required",
					"invalid_request_error", "field 'model' is required", cors.allow_origin, cors.vary);
			return;
		}
		const std::string requested = mv->as_string();
		const JsonValue *fv = body.find("force");
		const bool force = fv && fv->is_bool() && fv->as_bool();
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (!resolve_router_model_name(cfg, requested, m, prof)) {
			send_error_json(client_fd, 404, false, "invalid_request_error", "model_not_found",
					"not_found_error", "unknown model: " + requested, cors.allow_origin, cors.vary);
			return;
		}
		std::string uerr;
		int urc = pool_->unload_model(m->id, force, &uerr);
		if (urc == -EBUSY) {
			send_error_json(client_fd, 409, false, "invalid_request_error", "model_busy",
					"invalid_request_error",
					uerr.empty() ? "cannot unload model while requests are active" : uerr,
					cors.allow_origin, cors.vary);
			return;
		}
		if (urc != 0) {
			send_error_json(client_fd, urc == -ENOENT ? 404 : 500, false, "server_error", "unload_failed",
					"api_error", uerr.empty() ? "unload failed" : uerr, cors.allow_origin, cors.vary);
			return;
		}
		JsonValue resp = JsonValue::make_object();
		resp["status"] = "unloaded";
		resp["model"]  = m->id;
		send_http_response(client_fd, 200, "application/json", json_stringify(resp),
				   cors.allow_origin, cors.vary);
		return;
	}

	/* POST /v1/memory/release */
	if (req.path == "/v1/memory/release") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
			return;
		}
		std::string device_scope = "all";
		bool include_pinned = false;
		if (!trim_ws(req.body).empty()) {
			JsonValue body;
			if (json_parse(req.body, body) != 0 || !body.is_object()) {
				send_error_json(client_fd, 400, false, "invalid_request_error", "invalid_json",
						"invalid_request_error", "expected JSON object body",
						cors.allow_origin, cors.vary);
				return;
			}
			if (const JsonValue *dv = body.find("device")) {
				if (!dv->is_string()) {
					send_error_json(
						client_fd, 400, false, "invalid_request_error",
						"invalid_device", "invalid_request_error",
						"device must be 'all', 'metal', 'hip', 'cuda', or "
						"'<hip|cuda>:<0..15>'",
						cors.allow_origin, cors.vary);
					return;
				}
				device_scope = dv->as_string();
			}
			if (const JsonValue *pv = body.find("include_pinned")) {
				if (!pv->is_bool()) {
					send_error_json(client_fd, 400, false, "invalid_request_error", "invalid_param",
							"invalid_request_error", "include_pinned must be a boolean",
							cors.allow_origin, cors.vary);
					return;
				}
				include_pinned = pv->as_bool();
			}
		}
		ReleaseReport rep = pool_->release_memory(device_scope, include_pinned);
		if (!rep.error.empty()) {
			send_error_json(client_fd, 400, false, "invalid_request_error", "invalid_device",
					"invalid_request_error", rep.error, cors.allow_origin, cors.vary);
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
		send_http_response(client_fd, 200, "application/json", json_stringify(resp),
				   cors.allow_origin, cors.vary);
		return;
	}

	/* POST /v1/router/reload */
	if (req.path == "/v1/router/reload") {
		if (req.method != "POST") {
			send_error_json(client_fd, 405, false, "invalid_request_error", "method_not_allowed",
					"invalid_request_error", "method not allowed", cors.allow_origin, cors.vary);
			return;
		}
		std::string rerr;
		int rrc2 = reload_config(&rerr);
		if (rrc2 != 0) {
			const int st = (rrc2 == -EINVAL || rrc2 == -ENOENT || rrc2 == -EFBIG) ? 400 : 500;
			send_error_json(client_fd, st, false, "invalid_request_error", "reload_failed",
					"invalid_request_error",
					rerr.empty() ? "config reload failed" : rerr,
					cors.allow_origin, cors.vary);
			return;
		}
		const RouterConfig cur = copy_config();
		JsonValue resp = JsonValue::make_object();
		resp["status"]            = "reloaded";
		resp["configured_models"] = static_cast<int64_t>(cur.models.size());
		send_http_response(client_fd, 200, "application/json", json_stringify(resp),
				   cors.allow_origin, cors.vary);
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
				                "method not allowed", cors.allow_origin, cors.vary);
				return;
			}
			std::string owner_model_id;
			pid_t owner_pid = 0;
			if (!lookup_response_route(resp_item_id, owner_model_id, owner_pid)) {
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
				return;
			}
			if (!is_slot_ready_with_pid(owner_model_id, owner_pid)) {
				prune_response_route(resp_item_id, owner_pid);
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
				return;
			}
			const RouterConfig cfg = copy_config();
			AcquireResult acq = pool_->acquire(
				owner_model_id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
			if (!acq.ok()) {
				if (acq.error == AcquireError::NotFound) {
					prune_response_route(resp_item_id, owner_pid);
					send_response_not_found(client_fd, cors.allow_origin,
					                        cors.vary);
					return;
				}
				const int status = (acq.error == AcquireError::LoadFailed) ? 502 : 503;
				const std::string extra_hdr =
					(acq.error == AcquireError::DeviceOffline)
						? "Retry-After: 5\r\n"
						: "";
				send_error_json(client_fd, status, false, "server_error",
				                acquire_error_name(acq.error), "api_error",
				                acq.message, cors.allow_origin, cors.vary,
				                extra_hdr);
				return;
			}
			if (acq.lease.pid() != owner_pid) {
				prune_response_route(resp_item_id, owner_pid);
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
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
		                    "not_found_error", "unknown endpoint: " + req.path,
		                    cors.allow_origin, cors.vary);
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
		                    "method_not_allowed", "invalid_request_error", expected,
		                    cors.allow_origin, cors.vary);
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
				                    cors.allow_origin, cors.vary);
				return;
			}
			if (tts_count > 1u) {
				send_error_envelope(client_fd, 400, err_env,
				                    "invalid_request_error", "model_required",
				                    "invalid_request_error",
				                    "multiple tts models are registered; pass "
				                    "?model=<id>",
				                    cors.allow_origin, cors.vary);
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
			                    cors.allow_origin, cors.vary);
			return;
		}
		outbound_content_type = ct_it->second;
		std::string boundary;
		std::string merr;
		if (parse_multipart_content_type(ct_it->second, boundary, &merr) != 0) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_request", "invalid_request_error",
			                    merr.empty() ? "invalid multipart Content-Type" : merr,
			                    cors.allow_origin, cors.vary);
			return;
		}
		std::vector<MultipartPart> parts;
		if (parse_multipart_form_data(req.body, boundary, parts, &merr) != 0) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_request", "invalid_request_error",
			                    merr.empty() ? "invalid multipart/form-data body"
			                                 : merr,
			                    cors.allow_origin, cors.vary);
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
			                    cors.allow_origin, cors.vary);
			return;
		}
	} else {
		if (json_parse(req.body, req_json, nullptr,
		               JsonParseOptions{.preserve_key_order = true}) != 0 ||
		    !req_json.is_object()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_json", "invalid_request_error",
			                    "request body must be a JSON object", cors.allow_origin,
			                    cors.vary);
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
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
				return;
			}
			if (!is_slot_ready_with_pid(owner_model_id, owner_pid)) {
				prune_response_route(prev_resp_id, owner_pid);
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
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
						"model is required", cors.allow_origin, cors.vary);
					return;
				}
			} else {
				send_error_envelope(
					client_fd, 400, err_env, "invalid_request_error",
					"model_required", "invalid_request_error",
					"request must include a non-empty 'model' field",
					cors.allow_origin, cors.vary);
				return;
			}
		} else if (!mv->is_string() || mv->as_string().empty()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "model_required", "invalid_request_error",
			                    "request must include a non-empty 'model' field",
			                    cors.allow_origin, cors.vary);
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
		                    "model not found: " + requested_model, cors.allow_origin,
		                    cors.vary);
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
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
				return;
			}
			if (owner_model_id != m_ptr->id) {
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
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
				send_response_not_found(client_fd, cors.allow_origin, cors.vary);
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
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (is_tts_path(req.path) && m_ptr->role != RouterModelRole::Auto &&
	    m_ptr->role != RouterModelRole::Tts) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "invalid_model_role", "invalid_request_error",
		                    "model '" + m_ptr->id + "' has role '" +
		                            router_role_name(m_ptr->role) +
		                            "' and does not serve " + req.path,
		                    cors.allow_origin, cors.vary);
		return;
	}
	if (!is_tts_path(req.path) && req.path != "/api/show" && req.path != "/tokenize" &&
	    req.path != "/detokenize" && m_ptr->role == RouterModelRole::Tts) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "invalid_model_role", "invalid_request_error",
		                    "model '" + m_ptr->id +
		                            "' has role 'tts' and only serves /v1/audio/speech and "
		                            "/v1/audio/voices",
		                    cors.allow_origin, cors.vary);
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
				send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
				                    "invalid_keep_alive", "invalid_request_error", ka_err,
				                    cors.allow_origin, cors.vary);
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
				send_http_response(client_fd, 200, "application/json", json_stringify(resp),
				                   cors.allow_origin, cors.vary);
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
			send_http_response(client_fd, 200, streaming ? "application/x-ndjson" : "application/json",
			                   payload, cors.allow_origin, cors.vary);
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
				                    cors.allow_origin, cors.vary);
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
				                    cors.allow_origin, cors.vary);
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
			const std::string extra_hdr = (pre.error == AcquireError::DeviceOffline)
			                                      ? "Retry-After: 5\r\n"
			                                      : "";
			send_error_envelope(client_fd, status, err_env, "server_error",
			                    acquire_error_name(pre.error), anth_type, pre.message,
			                    cors.allow_origin, cors.vary, extra_hdr);
			return;
		}
		if (keep_alive.present)
			pool_->set_slot_keep_alive(canonical_id, router_keep_alive_pool_sec(keep_alive));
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
		send_http_response(client_fd, 200, streaming ? "application/x-ndjson" : "application/json",
		                   payload, cors.allow_origin, cors.vary);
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
		const std::string extra_hdr =
			(acq.error == AcquireError::DeviceOffline) ? "Retry-After: 5\r\n" : "";
		send_error_envelope(client_fd, status, err_env, "server_error",
		                    acquire_error_name(acq.error), anth_type, acq.message,
		                    cors.allow_origin, cors.vary, extra_hdr);
		return;
	}
	if (required_owner_pid.has_value() && acq.lease.pid() != *required_owner_pid) {
		prune_response_route(prev_resp_id, *required_owner_pid);
		send_response_not_found(client_fd, cors.allow_origin, cors.vary);
		return;
	}
	if (keep_alive.present)
		pool_->set_slot_keep_alive(canonical_id, router_keep_alive_pool_sec(keep_alive));

	forward_http_to_child(client_fd, cors, canonical_id, acq, req.path, req.method, req.target,
	                      req.headers, outbound_content_type, outbound_body, need_model_rewrite,
	                      requested_model, record_responses_route, prev_resp_id);
}

void CinderRouterServer::forward_http_to_child(
	int client_fd,
	const CorsPolicy &cors,
	const std::string &canonical_id,
	AcquireResult &acq,
	std::string_view req_path,
	std::string_view method,
	std::string_view target,
	const std::unordered_map<std::string, std::string> &req_headers,
	std::string_view outbound_content_type,
	std::string_view outbound_body,
	bool need_model_rewrite,
	const std::string &requested_model,
	bool record_responses_route,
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
		                    "api_error", detail, cors.allow_origin, cors.vary);
	};

	if (upstream_fd < 0) {
		const int cerr = -upstream_fd;
		const bool child_dead = (cerr == ECONNREFUSED || cerr == ECONNRESET);
		fail_child_pre_headers("failed to connect to model child for '" + canonical_id + "': " +
				       std::strerror(cerr), child_dead);
		return;
	}
	register_upstream_fd(upstream_fd);

	std::ostringstream up_req;
	up_req << method << " " << target << " HTTP/1.1\r\n"
	       << "Host: 127.0.0.1:" << child_port << "\r\n";
	if (!outbound_content_type.empty() && (method == "POST" || !outbound_body.empty()))
		up_req << "Content-Type: " << outbound_content_type << "\r\n";
	if (method == "POST" || !outbound_body.empty())
		up_req << "Content-Length: " << outbound_body.size() << "\r\n";
	up_req << "Authorization: Bearer " << acq.lease.child_token() << "\r\n"
	       << "Connection: close\r\n";
	for (const char *fwd_hdr : {"anthropic-version", "anthropic-beta", "accept"}) {
		if (auto it = req_headers.find(fwd_hdr); it != req_headers.end())
			up_req << fwd_hdr << ": " << it->second << "\r\n";
	}
	up_req << "\r\n";
	const std::string up_hdr_str = up_req.str();
	const bool write_ok = send_all(upstream_fd, up_hdr_str.data(), up_hdr_str.size()) &&
			      (outbound_body.empty() || send_all(upstream_fd, outbound_body.data(), outbound_body.size()));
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
			return;
		}
		if (pr == 0)
			continue;
		if (client_disconnected(client_fd, pfds[1].revents)) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return;
		}
		if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
			ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0) {
				fail_child_pre_headers("model child closed connection before response headers", true);
				return;
			}
			up_raw.append(buf, static_cast<size_t>(n));
			hdr_end = up_raw.find("\r\n\r\n");
			if (hdr_end == std::string::npos && up_raw.size() > kMaxHeaderBytes) {
				fail_child_pre_headers("model child sent oversized headers", false);
				return;
			}
		}
	}

	const std::string up_hdr_block = up_raw.substr(0u, hdr_end);
	const std::string initial_body = up_raw.substr(hdr_end + 4u);

	std::istringstream iss(up_hdr_block);
	std::string status_line;
	std::getline(iss, status_line);
	if (!status_line.empty() && status_line.back() == '\r')
		status_line.pop_back();
	int up_status = 502;
	{
		std::istringstream sl(status_line);
		std::string ver;
		sl >> ver >> up_status;
	}

	std::vector<std::pair<std::string, std::string>> up_headers;
	std::string content_type;
	bool up_chunked = false;
	std::optional<size_t> up_content_len;
	std::string line;
	while (std::getline(iss, line)) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		size_t colon = line.find(':');
		if (colon == std::string::npos)
			continue;
		const std::string raw_k = trim_ws(line.substr(0u, colon));
		const std::string low_k = lower_ascii(raw_k);
		const std::string val   = trim_ws(line.substr(colon + 1u));
		if (low_k == "content-type")
			content_type = val;
		else if (low_k == "transfer-encoding" && lower_ascii(val).find("chunked") != std::string::npos)
			up_chunked = true;
		else if (low_k == "content-length") {
			char *endp = nullptr;
			errno = 0;
			unsigned long long cl = std::strtoull(val.c_str(), &endp, 10);
			if (errno == 0 && endp && *endp == '\0')
				up_content_len = static_cast<size_t>(cl);
		}
		if (low_k == "connection" || low_k == "transfer-encoding" || low_k == "keep-alive" ||
		    low_k == "access-control-allow-origin" || low_k == "vary") {
			continue;
		}
		up_headers.emplace_back(raw_k, val);
	}

	const std::string ct_low = lower_ascii(content_type);
	const bool is_sse        = ct_low.find("text/event-stream") != std::string::npos;
	const bool is_ndjson = ct_low.find("application/x-ndjson") != std::string::npos;
	const bool is_json       = ct_low.find("application/json") != std::string::npos;
	const bool is_audio = ct_low.rfind("audio/", 0u) == 0u;

	/* Path A: Streaming SSE / NDJSON / chunked audio relay */
	if (is_sse || is_ndjson || (is_audio && (up_chunked || !up_content_len.has_value()))) {
		if (!prune_resp_id.empty() && up_status == 404 && method != "POST")
			prune_response_route(prune_resp_id, child_pid);

		std::ostringstream resp_hdr;
		resp_hdr << "HTTP/1.1 " << up_status << " " << http_status_text(up_status) << "\r\n";
		for (const auto &kv : up_headers) {
			if (lower_ascii(kv.first) == "content-length")
				continue;
			resp_hdr << kv.first << ": " << kv.second << "\r\n";
		}
		resp_hdr << "Transfer-Encoding: chunked\r\n";
		append_cors_headers(resp_hdr, cors.allow_origin, cors.vary);
		resp_hdr << "Connection: close\r\n\r\n";
		const std::string hdr_str = resp_hdr.str();
		if (!send_all(client_fd, hdr_str.data(), hdr_str.size())) {
			unregister_upstream_fd(upstream_fd);
			::close(upstream_fd);
			return;
		}

		const bool rewrite_lines    = need_model_rewrite && (is_sse || is_ndjson);
		const bool inspect_sse_resp = record_responses_route && is_sse && up_status == 200;
		bool sse_resp_recorded      = false;
		auto rewrite_stream_line = [&](std::string_view one_line) -> std::string {
			return is_sse ? rewrite_sse_line_model(one_line, requested_model)
			              : rewrite_ndjson_line_model(one_line, requested_model);
		};

		IncrementalChunkDecoder decoder;
		std::string stream_pending;
		auto emit_payload = [&](std::string_view decoded) -> bool {
			if (decoded.empty())
				return true;
			const bool need_line_split =
				rewrite_lines || (inspect_sse_resp && !sse_resp_recorded);
			if (!need_line_split) {
				if (!stream_pending.empty()) {
					std::string flush = std::move(stream_pending);
					stream_pending.clear();
					flush.append(decoded.data(), decoded.size());
					return send_chunk(client_fd, flush);
				}
				return send_chunk(client_fd, decoded);
			}
			stream_pending.append(decoded.data(), decoded.size());
			std::string out_chunk;
			size_t pos = 0u;
			for (;;) {
				size_t nl = stream_pending.find('\n', pos);
				if (nl == std::string::npos)
					break;
				std::string_view one_line(stream_pending.data() + pos,
				                          nl - pos + 1u);
				if (inspect_sse_resp && !sse_resp_recorded) {
					std::string resp_id;
					if (try_extract_sse_response_id(one_line, resp_id)) {
						record_response_route(resp_id, canonical_id, child_pid);
						sse_resp_recorded = true;
					}
				}
				if (rewrite_lines)
					out_chunk += rewrite_stream_line(one_line);
				else
					out_chunk.append(one_line.data(), one_line.size());
				pos = nl + 1u;
			}
			if (pos > 0u)
				stream_pending.erase(0u, pos);
			return out_chunk.empty() ? true : send_chunk(client_fd, out_chunk);
		};
		auto process_bytes = [&](std::string_view raw_bytes) -> bool {
			if (!up_chunked)
				return emit_payload(raw_bytes);
			std::string decoded;
			decoder.feed(raw_bytes, decoded);
			if (decoder.failed())
				return false;
			return emit_payload(decoded);
		};

		bool ok = process_bytes(initial_body);
		while (ok && !(up_chunked && decoder.done())) {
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
				ok = process_bytes(std::string_view(buf, static_cast<size_t>(n)));
			}
		}
		if (ok && !stream_pending.empty()) {
			if (inspect_sse_resp && !sse_resp_recorded) {
				std::string resp_id;
				if (try_extract_sse_response_id(stream_pending, resp_id)) {
					record_response_route(resp_id, canonical_id, child_pid);
					sse_resp_recorded = true;
				}
			}
			const std::string tail =
				rewrite_lines ? rewrite_stream_line(stream_pending) : stream_pending;
			ok = send_chunk(client_fd, tail);
		}
		if (ok && (!up_chunked || decoder.finished_cleanly()))
			(void)send_all(client_fd, "0\r\n\r\n", 5u);

		unregister_upstream_fd(upstream_fd);
		::close(upstream_fd);
		return;
	}

	/* Path A2: Fixed-Content-Length binary audio relay (stream without buffering) */
	if (is_audio && !up_chunked && up_content_len.has_value()) {
		const size_t total_len = *up_content_len;
		std::ostringstream resp_hdr;
		resp_hdr << "HTTP/1.1 " << up_status << " " << http_status_text(up_status)
			 << "\r\n";
		for (const auto &kv : up_headers) {
			if (lower_ascii(kv.first) == "content-length")
				continue;
			resp_hdr << kv.first << ": " << kv.second << "\r\n";
		}
		resp_hdr << "Content-Length: " << total_len << "\r\n";
		append_cors_headers(resp_hdr, cors.allow_origin, cors.vary);
		resp_hdr << "Connection: close\r\n\r\n";
		const std::string hdr_str = resp_hdr.str();
		bool ok = send_all(client_fd, hdr_str.data(), hdr_str.size());
		size_t sent_bytes = 0u;
		if (ok && !initial_body.empty()) {
			const size_t take = std::min(initial_body.size(), total_len);
			if (take > 0u)
				ok = send_all(client_fd, initial_body.data(), take);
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
					ok = send_all(client_fd, buf, take);
				sent_bytes += take;
			}
		}
		unregister_upstream_fd(upstream_fd);
		::close(upstream_fd);
		return;
	}

	/* Path B: Non-streaming response */
	std::string decoded_body;
	IncrementalChunkDecoder decoder;
	size_t raw_body_seen = initial_body.size();
	if (up_chunked)
		decoder.feed(initial_body, decoded_body);
	else
		decoded_body = initial_body;

	auto body_complete = [&]() -> bool {
		if (up_chunked)
			return decoder.done();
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
			return;
		}
		if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
			ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				break;
			raw_body_seen += static_cast<size_t>(n);
			if (up_chunked)
				decoder.feed(std::string_view(buf, static_cast<size_t>(n)), decoded_body);
			else
				decoded_body.append(buf, static_cast<size_t>(n));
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
	resp_hdr << "HTTP/1.1 " << up_status << " " << http_status_text(up_status) << "\r\n";
	for (const auto &kv : up_headers) {
		if (lower_ascii(kv.first) == "content-length")
			continue;
		resp_hdr << kv.first << ": " << kv.second << "\r\n";
	}
	resp_hdr << "Content-Length: " << decoded_body.size() << "\r\n";
	append_cors_headers(resp_hdr, cors.allow_origin, cors.vary);
	resp_hdr << "Connection: close\r\n\r\n";
	const std::string hdr_str = resp_hdr.str();
	(void)send_all(client_fd, hdr_str.data(), hdr_str.size());
	if (!decoded_body.empty())
		(void)send_all(client_fd, decoded_body.data(), decoded_body.size());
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
	if (int rc = load_router_config(config_path, models_dir, ov.allow_auto_pull, cfg, &err,
	                                ov.experimental_multi_egpu);
	    rc != 0) {
		std::fprintf(stderr, "cinder serve --router: %s\n", err.c_str());
		return 1;
	}

	apply_cli_overrides_to_config(cfg, ov);

	RouterServerOptions opts;
	opts.config          = cfg;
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
	if (!listen_unix && !is_loopback_bind_host(cfg.host) && opts.api_key.empty()) {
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
