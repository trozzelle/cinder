/*
 * Cinder CLI: src/cli/cinder_chat.cpp
 */

#include "cli/cinder_chat.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_models.h"
#include "json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
constexpr size_t kMaxHttpBodyBytes   = 16u * 1024u * 1024u;

volatile sig_atomic_t g_chat_cancel = 0;

void on_chat_sigint(int /*sig*/)
{
	g_chat_cancel = 1;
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
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' || s[hi - 1u] == '\n'))
		--hi;
	return std::string(s.substr(lo, hi - lo));
}

bool parse_u32_strict(const std::string &s, uint32_t &out)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}
	errno = 0;
	char *end = nullptr;
	unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0' || v > 0xfffffffful)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_float_strict(const std::string &s, float &out)
{
	if (s.empty())
		return false;
	errno = 0;
	char *end = nullptr;
	float v = std::strtof(s.c_str(), &end);
	if (errno != 0 || !end || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

struct ParsedUrl {
	std::string host;
	std::string port_str;
	std::string host_header;
	std::string path;
};

int parse_http_url(const std::string &url, ParsedUrl &out, std::string *err)
{
	out = ParsedUrl{};
	for (unsigned char c : url) {
		if (c <= 0x20u || c == 0x7fu) {
			set_err(err, "URL contains whitespace or control characters");
			return -EINVAL;
		}
	}
	constexpr std::string_view kPrefix = "http://";
	if (url.size() <= kPrefix.size() || url.compare(0u, kPrefix.size(), kPrefix) != 0) {
		set_err(err, "URL must start with http://");
		return -EINVAL;
	}

	const std::string rest = url.substr(kPrefix.size());
	size_t slash = rest.find('/');
	const std::string authority = (slash == std::string::npos) ? rest : rest.substr(0u, slash);
	out.path = (slash == std::string::npos) ? "/" : rest.substr(slash);

	if (authority.empty()) {
		set_err(err, "URL missing host");
		return -EINVAL;
	}

	if (authority[0] == '[') {
		size_t rb = authority.find(']');
		if (rb == std::string::npos || rb == 1u) {
			set_err(err, "invalid IPv6 host in URL");
			return -EINVAL;
		}
		out.host = authority.substr(1u, rb - 1u);
		if (rb + 1u == authority.size()) {
			out.port_str    = "80";
			out.host_header = "[" + out.host + "]";
		} else if (authority[rb + 1u] == ':') {
			out.port_str = authority.substr(rb + 2u);
			uint32_t p = 0u;
			if (!parse_u32_strict(out.port_str, p) || p == 0u || p > 65535u) {
				set_err(err, "invalid port in URL");
				return -EINVAL;
			}
			out.host_header = "[" + out.host + "]:" + out.port_str;
		} else {
			set_err(err, "malformed authority in URL");
			return -EINVAL;
		}
	} else {
		size_t colon = authority.rfind(':');
		if (colon == std::string::npos) {
			out.host        = authority;
			out.port_str    = "80";
			out.host_header = out.host;
		} else {
			out.host     = authority.substr(0u, colon);
			out.port_str = authority.substr(colon + 1u);
			uint32_t p = 0u;
			if (out.host.empty() || !parse_u32_strict(out.port_str, p) || p == 0u || p > 65535u) {
				set_err(err, "invalid host or port in URL");
				return -EINVAL;
			}
			out.host_header = out.host + ":" + out.port_str;
		}
	}

	if (out.host.empty()) {
		set_err(err, "empty host in URL");
		return -EINVAL;
	}
	return 0;
}

struct ScopedFd {
	int fd = -1;
	~ScopedFd()
	{
		if (fd >= 0)
			::close(fd);
	}
};

int connect_tcp(const ParsedUrl &u,
		int timeout_ms,
		const volatile sig_atomic_t *cancel_flag,
		int &out_fd,
		std::string *err)
{
	out_fd = -1;
	struct addrinfo hints{};
	hints.ai_family   = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;

	struct addrinfo *res = nullptr;
	int gai = ::getaddrinfo(u.host.c_str(), u.port_str.c_str(), &hints, &res);
	if (gai != 0 || !res) {
		set_err(err, std::string("failed to resolve ") + u.host + ": " + ::gai_strerror(gai));
		return -EHOSTUNREACH;
	}

	int last_errno = ECONNREFUSED;
	for (struct addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
		if (cancel_flag && *cancel_flag) {
			::freeaddrinfo(res);
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
		if (fd < 0) {
			last_errno = errno;
			continue;
		}
#ifdef SO_NOSIGPIPE
		int one = 1;
		(void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
		int flags = ::fcntl(fd, F_GETFL, 0);
		if (flags >= 0)
			(void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

		int crc = ::connect(fd, ai->ai_addr, ai->ai_addrlen);
		if (crc != 0 && errno != EINPROGRESS) {
			last_errno = errno;
			::close(fd);
			continue;
		}
		if (crc != 0) {
			auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
			bool connected = false;
			while (true) {
				if (cancel_flag && *cancel_flag) {
					::close(fd);
					::freeaddrinfo(res);
					set_err(err, "request cancelled");
					return -ECANCELED;
				}
				auto now = std::chrono::steady_clock::now();
				if (now >= deadline) {
					last_errno = ETIMEDOUT;
					break;
				}
				int rem_ms = static_cast<int>(
					std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
				int slice_ms = (rem_ms > 50) ? 50 : std::max(rem_ms, 1);

				struct pollfd pfd{};
				pfd.fd     = fd;
				pfd.events = POLLOUT;
				int prc = ::poll(&pfd, 1, slice_ms);
				if (prc < 0) {
					if (errno == EINTR)
						continue;
					last_errno = errno;
					break;
				}
				if (prc == 0)
					continue;
				int so_err = 0;
				socklen_t slen = sizeof(so_err);
				if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0) {
					last_errno = errno;
					break;
				}
				if (so_err != 0) {
					last_errno = so_err;
					break;
				}
				connected = true;
				break;
			}
			if (!connected) {
				::close(fd);
				continue;
			}
		}

		out_fd = fd;
		::freeaddrinfo(res);
		return 0;
	}

	::freeaddrinfo(res);
	set_err(err, std::string("failed to connect to ") + u.host + ":" + u.port_str +
			     ": " + std::strerror(last_errno));
	return -last_errno;
}

int send_all_poll(int fd,
		  const char *data,
		  size_t len,
		  const volatile sig_atomic_t *cancel_flag,
		  std::string *err)
{
	size_t off = 0u;
	while (off < len) {
		if (cancel_flag && *cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		struct pollfd pfd{};
		pfd.fd     = fd;
		pfd.events = POLLOUT;
		int prc = ::poll(&pfd, 1, 50);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			set_err(err, std::string("poll() failed during send: ") + std::strerror(errno));
			return -errno;
		}
		if (prc == 0)
			continue;

		ssize_t n = ::send(fd, data + off, len - off, 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("send() failed: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0) {
			set_err(err, "connection closed during send");
			return -EPIPE;
		}
		off += static_cast<size_t>(n);
	}
	return 0;
}

struct HttpResponseHeaders {
	int    status_code       = 0;
	bool   chunked           = false;
	bool   has_content_len   = false;
	size_t content_length    = 0u;
};

int parse_http_headers(std::string_view hdr_block, HttpResponseHeaders &out, std::string *err)
{
	out = HttpResponseHeaders{};
	size_t eol = hdr_block.find('\n');
	std::string_view status_line = (eol == std::string_view::npos) ? hdr_block : hdr_block.substr(0u, eol);
	if (!status_line.empty() && status_line.back() == '\r')
		status_line.remove_suffix(1u);

	/* Expect "HTTP/1.x NNN ..." */
	size_t sp1 = status_line.find(' ');
	if (sp1 == std::string_view::npos || status_line.substr(0u, 5u) != "HTTP/") {
		set_err(err, "malformed HTTP response status line");
		return -EPROTO;
	}
	size_t code_start = sp1 + 1u;
	while (code_start < status_line.size() && status_line[code_start] == ' ')
		++code_start;
	size_t sp2 = status_line.find(' ', code_start);
	std::string code_str(sp2 == std::string_view::npos
				     ? status_line.substr(code_start)
				     : status_line.substr(code_start, sp2 - code_start));
	uint32_t code = 0u;
	if (!parse_u32_strict(code_str, code) || code < 100u || code > 599u) {
		set_err(err, "invalid HTTP status code: " + code_str);
		return -EPROTO;
	}
	out.status_code = static_cast<int>(code);

	if (eol == std::string_view::npos)
		return 0;

	size_t pos = eol + 1u;
	while (pos < hdr_block.size()) {
		size_t next = hdr_block.find('\n', pos);
		std::string_view line = (next == std::string_view::npos)
						? hdr_block.substr(pos)
						: hdr_block.substr(pos, next - pos);
		if (!line.empty() && line.back() == '\r')
			line.remove_suffix(1u);
		if (!line.empty()) {
			size_t colon = line.find(':');
			if (colon != std::string_view::npos) {
				std::string k = lower_ascii(trim_ws(line.substr(0u, colon)));
				std::string v = lower_ascii(trim_ws(line.substr(colon + 1u)));
				if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
					out.chunked = true;
				} else if (k == "content-length") {
					errno = 0;
					char *end = nullptr;
					unsigned long long cl = std::strtoull(v.c_str(), &end, 10);
					if (errno == 0 && end && *end == '\0') {
						out.has_content_len = true;
						out.content_length  = static_cast<size_t>(cl);
					}
				}
			}
		}
		if (next == std::string_view::npos)
			break;
		pos = next + 1u;
	}
	return 0;
}

/* Incremental HTTP/1.1 chunked transfer-encoding decoder. */
struct ChunkedDecoder {
	enum class State : uint8_t {
		ReadSize = 0,
		ReadData = 1,
		ReadCrlf = 2,
		Done     = 3,
		Error    = 4,
	};

	State       state     = State::ReadSize;
	size_t      remaining = 0u;
	std::string buf;

	template <typename EmitFn>
	bool feed(std::string_view in, EmitFn &&emit)
	{
		if (state == State::Done || state == State::Error)
			return state == State::Done;
		buf.append(in.data(), in.size());

		while (true) {
			if (state == State::ReadSize) {
				size_t nl = buf.find('\n');
				if (nl == std::string::npos) {
					if (buf.size() > 4096u) {
						state = State::Error;
						return false;
					}
					return true;
				}
				std::string line = buf.substr(0u, nl);
				buf.erase(0u, nl + 1u);
				if (!line.empty() && line.back() == '\r')
					line.pop_back();
				/* Strip optional chunk extensions (;ext=val). */
				size_t semi = line.find(';');
				if (semi != std::string::npos)
					line.resize(semi);
				line = trim_ws(line);
				if (line.empty()) {
					state = State::Error;
					return false;
				}
				for (char c : line) {
					if (!std::isxdigit(static_cast<unsigned char>(c))) {
						state = State::Error;
						return false;
					}
				}
				errno = 0;
				char *end = nullptr;
				unsigned long long sz = std::strtoull(line.c_str(), &end, 16);
				if (errno != 0 || !end || *end != '\0') {
					state = State::Error;
					return false;
				}
				if (sz == 0ull) {
					state = State::Done;
					return true;
				}
				remaining = static_cast<size_t>(sz);
				state     = State::ReadData;
			} else if (state == State::ReadData) {
				if (buf.empty())
					return true;
				size_t take = std::min(remaining, buf.size());
				emit(std::string_view(buf.data(), take));
				buf.erase(0u, take);
				remaining -= take;
				if (remaining == 0u)
					state = State::ReadCrlf;
			} else if (state == State::ReadCrlf) {
				if (buf.empty())
					return true;
				if (buf[0] == '\r') {
					if (buf.size() < 2u)
						return true;
					if (buf[1] != '\n') {
						state = State::Error;
						return false;
					}
					buf.erase(0u, 2u);
					state = State::ReadSize;
				} else if (buf[0] == '\n') {
					buf.erase(0u, 1u);
					state = State::ReadSize;
				} else {
					state = State::Error;
					return false;
				}
			} else {
				return state == State::Done;
			}
		}
	}
};

int read_headers_poll(int fd,
		      int timeout_ms,
		      const volatile sig_atomic_t *cancel_flag,
		      HttpResponseHeaders &hdrs,
		      std::string &leftover_body,
		      std::string *err)
{
	std::string raw;
	leftover_body.clear();
	auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

	while (true) {
		if (cancel_flag && *cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		if (timeout_ms > 0 && std::chrono::steady_clock::now() >= deadline) {
			set_err(err, "timed out waiting for HTTP response headers");
			return -ETIMEDOUT;
		}

		struct pollfd pfd{};
		pfd.fd     = fd;
		pfd.events = POLLIN;
		int prc = ::poll(&pfd, 1, 50);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			set_err(err, std::string("poll() failed reading headers: ") + std::strerror(errno));
			return -errno;
		}
		if (prc == 0)
			continue;

		char buf[4096];
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("recv() failed reading headers: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0) {
			set_err(err, "connection closed before HTTP headers completed");
			return -ECONNRESET;
		}
		raw.append(buf, static_cast<size_t>(n));

		size_t sep = raw.find("\r\n\r\n");
		size_t sep_len = 4u;
		if (sep == std::string::npos) {
			sep = raw.find("\n\n");
			sep_len = 2u;
		}
		if (sep != std::string::npos) {
			int pr = parse_http_headers(std::string_view(raw.data(), sep), hdrs, err);
			if (pr != 0)
				return pr;
			leftover_body = raw.substr(sep + sep_len);
			return 0;
		}
		if (raw.size() > kMaxHttpHeaderBytes) {
			set_err(err, "HTTP response headers exceed limit");
			return -EPROTO;
		}
	}
}

int pick_ephemeral_loopback_port(uint16_t &out_port, std::string &err)
{
	ScopedFd s;
	s.fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (s.fd < 0) {
		err = std::string("socket() failed: ") + std::strerror(errno);
		return -errno;
	}
	int one = 1;
	(void)::setsockopt(s.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

	struct sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port        = htons(0);
	if (::bind(s.fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
		err = std::string("bind(127.0.0.1:0) failed: ") + std::strerror(errno);
		return -errno;
	}
	socklen_t len = sizeof(addr);
	if (::getsockname(s.fd, reinterpret_cast<struct sockaddr *>(&addr), &len) != 0) {
		err = std::string("getsockname() failed: ") + std::strerror(errno);
		return -errno;
	}
	out_port = ntohs(addr.sin_port);
	return 0;
}

struct ManagedServerGuard {
	pid_t       pid = -1;
	std::string log_path;

	~ManagedServerGuard()
	{
		stop();
		if (!log_path.empty())
			::unlink(log_path.c_str());
	}

	void stop()
	{
		if (pid <= 0)
			return;
		::kill(pid, SIGTERM);
		for (int i = 0; i < 60; ++i) {
			int st = 0;
			pid_t w = ::waitpid(pid, &st, WNOHANG);
			if (w == pid || w < 0) {
				pid = -1;
				return;
			}
			::usleep(50000);
		}
		::kill(pid, SIGKILL);
		int st = 0;
		while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
		pid = -1;
	}

	std::string read_log_tail(size_t max_bytes = 2048u) const
	{
		if (log_path.empty())
			return {};
		std::ifstream ifs(log_path);
		if (!ifs.is_open())
			return {};
		std::ostringstream oss;
		oss << ifs.rdbuf();
		std::string s = oss.str();
		if (s.size() > max_bytes)
			return s.substr(s.size() - max_bytes);
		return s;
	}
};

void export_engine_env_for_child(const InstallPaths &paths)
{
	if (!std::getenv("CINDER_HIP_LIB")) {
		std::string hip = find_hip_library(paths);
		if (!hip.empty())
			::setenv("CINDER_HIP_LIB", hip.c_str(), 1);
	}
	if (!std::getenv("CINDER_HSACO")) {
		std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			::setenv("CINDER_HSACO", hsaco.c_str(), 1);
	}
	if (const char *e = std::getenv("MACRDNA_SOCKET"); !e || e[0] == '\0') {
		std::string sock = default_socket_path();
		::setenv("MACRDNA_SOCKET", sock.c_str(), 1);
	}
}

bool valid_tool_name(const std::string &n)
{
	if (n.empty() || n.size() > 64u)
		return false;
	for (char c : n) {
		if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-')
			return false;
	}
	return true;
}

/* Resolve a "<path-or-inline-json>" flag value to JSON text: values starting with '{' or '['
 * are inline JSON, anything else is read as a file. */
int load_json_flag_text(const char *flag, const std::string &value, std::string &text, std::string &err)
{
	const std::string trimmed = trim_ws(value);
	if (trimmed.empty()) {
		err = std::string(flag) + " requires a file path or inline JSON";
		return -EINVAL;
	}
	if (trimmed[0] == '{' || trimmed[0] == '[') {
		text = trimmed;
		return 0;
	}
	std::ifstream ifs(value);
	if (!ifs.is_open()) {
		err = std::string(flag) + ": cannot read file '" + value + "'";
		return -EINVAL;
	}
	std::ostringstream oss;
	oss << ifs.rdbuf();
	text = trim_ws(oss.str());
	return 0;
}

int parse_json_schema_flag(const std::string &value, std::string &text, std::string &err)
{
	if (load_json_flag_text("--json-schema", value, text, err) != 0)
		return -EINVAL;
	JsonValue v;
	std::string perr;
	if (json_parse(text, v, &perr) != 0) {
		err = "--json-schema: invalid JSON" + (perr.empty() ? std::string() : (": " + perr));
		return -EINVAL;
	}
	if (!v.is_object()) {
		err = "--json-schema must be a JSON schema object";
		return -EINVAL;
	}
	return 0;
}

/* --tools: JSON array of OpenAI function tools; names are returned for --tool-choice checks. */
int parse_tools_flag(const std::string &path, std::string &text,
		     std::vector<std::string> &names, std::string &err)
{
	names.clear();
	if (path.empty()) {
		err = "--tools requires a file path";
		return -EINVAL;
	}
	std::ifstream ifs(path);
	if (!ifs.is_open()) {
		err = "--tools: cannot read file '" + path + "'";
		return -EINVAL;
	}
	std::ostringstream oss;
	oss << ifs.rdbuf();
	text = trim_ws(oss.str());

	JsonValue v;
	std::string perr;
	if (json_parse(text, v, &perr) != 0) {
		err = "--tools: invalid JSON" + (perr.empty() ? std::string() : (": " + perr));
		return -EINVAL;
	}
	if (!v.is_array() || v.as_array().empty() || v.as_array().size() > 128u) {
		err = "--tools must be a JSON array of 1..128 function tool definitions";
		return -EINVAL;
	}
	for (size_t i = 0u; i < v.as_array().size(); ++i) {
		const JsonValue &t = v.as_array()[i];
		const std::string where = "--tools[" + std::to_string(i) + "]";
		const JsonValue *type = t.is_object() ? t.find("type") : nullptr;
		const JsonValue *fn   = t.is_object() ? t.find("function") : nullptr;
		const JsonValue *name = (fn && fn->is_object()) ? fn->find("name") : nullptr;
		if (!type || !type->is_string() || type->as_string() != "function" ||
		    !name || !name->is_string() || !valid_tool_name(name->as_string())) {
			err = where + " must be {\"type\":\"function\",\"function\":{\"name\":...}} "
			      "with a name matching [a-zA-Z0-9_-]{1,64}";
			return -EINVAL;
		}
		for (const auto &seen : names) {
			if (seen == name->as_string()) {
				err = where + ": duplicate function name '" + seen + "'";
				return -EINVAL;
			}
		}
		names.push_back(name->as_string());
	}
	return 0;
}

std::string base64_encode_bytes(const unsigned char *p, size_t n)
{
	static const char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve((n + 2u) / 3u * 4u);
	size_t i = 0u;
	for (; i + 3u <= n; i += 3u) {
		const uint32_t v = (static_cast<uint32_t>(p[i]) << 16) | (static_cast<uint32_t>(p[i + 1u]) << 8) | p[i + 2u];
		out.push_back(kAlpha[(v >> 18) & 63u]);
		out.push_back(kAlpha[(v >> 12) & 63u]);
		out.push_back(kAlpha[(v >> 6) & 63u]);
		out.push_back(kAlpha[v & 63u]);
	}
	if (n - i == 1u) {
		const uint32_t v = static_cast<uint32_t>(p[i]) << 16;
		out.push_back(kAlpha[(v >> 18) & 63u]);
		out.push_back(kAlpha[(v >> 12) & 63u]);
		out += "==";
	} else if (n - i == 2u) {
		const uint32_t v = (static_cast<uint32_t>(p[i]) << 16) | (static_cast<uint32_t>(p[i + 1u]) << 8);
		out.push_back(kAlpha[(v >> 18) & 63u]);
		out.push_back(kAlpha[(v >> 12) & 63u]);
		out.push_back(kAlpha[(v >> 6) & 63u]);
		out.push_back('=');
	}
	return out;
}

/* MIME type from magic bytes, else from the file extension; empty when unsupported. */
std::string detect_image_mime(const std::string &bytes, const std::string &path)
{
	auto at = [&](size_t off, const char *lit) {
		const size_t n = std::strlen(lit);
		return bytes.size() >= off + n && bytes.compare(off, n, lit) == 0;
	};
	if (at(0u, "\x89PNG\r\n\x1a\n"))
		return "image/png";
	if (at(0u, "\xff\xd8\xff"))
		return "image/jpeg";
	if (at(0u, "RIFF") && at(8u, "WEBP"))
		return "image/webp";
	if (at(0u, "GIF87a") || at(0u, "GIF89a"))
		return "image/gif";
	if (at(0u, "%PDF"))
		return "application/pdf";
	if (at(4u, "ftyp")) {
		for (const char *brand : {"heic", "heix", "hevc", "hevx", "heim", "heis", "mif1", "msf1"}) {
			if (at(8u, brand))
				return "image/heic";
		}
	}
	const size_t dot = path.rfind('.');
	if (dot == std::string::npos)
		return {};
	const std::string ext = lower_ascii(std::string_view(path).substr(dot + 1u));
	if (ext == "png")
		return "image/png";
	if (ext == "jpg" || ext == "jpeg")
		return "image/jpeg";
	if (ext == "webp")
		return "image/webp";
	if (ext == "gif")
		return "image/gif";
	if (ext == "heic" || ext == "heif")
		return "image/heic";
	if (ext == "pdf")
		return "application/pdf";
	return {};
}

std::string strip_trailing_slashes(std::string s)
{
	while (s.size() > 1u && s.back() == '/')
		s.pop_back();
	return s;
}

void print_chat_usage()
{
	std::printf(
		"Usage:\n"
		"  cinder chat <MODEL> [chat options] [-- serve options...]\n"
		"  cinder chat --url <http://host:port> [MODEL] [chat options]\n"
		"\n"
		"Chat Options:\n"
		"  --url <url>                Attach to an already running OpenAI-compatible "
		"server\n"
		"  --system <text>            System prompt\n"
		"  -p, --prompt <text>        Send a single prompt, print reply to stdout, and "
		"exit\n"
		"  --temperature <float>      Sampling temperature (0.0..2.0)\n"
		"  --max-tokens <N>           Maximum tokens to generate per turn\n"
		"  --show-thinking            Display model reasoning/thinking tokens dimmed\n"
		"  --no-thinking              Request thinking disabled via chat_template_kwargs\n"
		"  --json-schema <file|json>  Constrain replies to a JSON schema (response_format "
		"json_schema)\n"
		"  --json-object              Constrain replies to a JSON object (response_format "
		"json_object)\n"
		"  --tools <file.json>        Send OpenAI function tool definitions (JSON array)\n"
		"  --tool-choice <mode>       auto | required | none | <function name> (requires "
		"--tools)\n"
		"  --image <path>             Attach an image or PDF (PNG, JPEG, WebP, GIF, HEIC, "
		"PDF) to the first\n"
		"                             message; repeatable (vision-capable models only)\n"
		"  --video <path>             Attach a video or animated GIF (MP4, MOV, M4V, WebM, "
		"GIF) to the first\n"
		"                             message; repeatable (vision-capable models only)\n"
		"  --stats                    Print prefill/decode tok/s and token counts after "
		"each reply (stderr)\n"
		"  --startup-timeout <sec>    Max seconds to wait for managed cinder-serve /health "
		"(default: 120)\n"
		"  --no-pull                  Do not auto-pull an uncached "
		"owner/repo[@rev][:quant] model\n"
		"                             (also: CINDER_NO_AUTO_PULL=1)\n"
		"  -h, --help                 Show this help\n"
		"\n"
		"Interactive Commands:\n"
		"  /help                      Show REPL commands\n"
		"  /clear                     Clear conversation history\n"
		"  /system <text>             Update system prompt (omit text to clear)\n"
		"  /image <path>              Attach an image or PDF to the next message\n"
		"  /video <path>              Attach a video or animated GIF to the next message\n"
		"  /bye                       Exit chat (or press Ctrl-D)\n");
}

void print_repl_help()
{
	std::printf("Commands:\n"
	            "  /help            Show this help\n"
	            "  /clear           Reset conversation history\n"
	            "  /system <text>   Set system prompt (or '/system' with no text to clear)\n"
	            "  /image <path>    Attach an image or PDF to the next message\n"
	            "  /video <path>    Attach a video or animated GIF to the next message\n"
	            "  /bye             Exit (also /exit, /quit, or Ctrl-D)\n"
	            "  Ctrl-C           Cancel the active streaming response\n");
}

} /* namespace */

int encode_image_file_as_data_uri(const std::string &path, std::string &out_uri, std::string &err)
{
	out_uri.clear();
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) {
		err = "cannot open image file: " + path;
		return -ENOENT;
	}
	const std::streamoff size = f.tellg();
	if (size < 0) {
		err = "cannot read image file: " + path;
		return -EIO;
	}
	if (static_cast<uint64_t>(size) > kChatMaxImageFileBytes) {
		err = "image file is larger than 32 MiB: " + path;
		return -EFBIG;
	}
	std::string bytes(static_cast<size_t>(size), '\0');
	f.seekg(0, std::ios::beg);
	if (size > 0 && !f.read(bytes.data(), size)) {
		err = "cannot read image file: " + path;
		return -EIO;
	}
	const std::string mime = detect_image_mime(bytes, path);
	if (mime.empty()) {
		err = "unsupported image type (expected PNG, JPEG, WebP, GIF, HEIC or PDF): " + path;
		return -EINVAL;
	}
	out_uri = "data:" + mime + ";base64," +
		  base64_encode_bytes(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size());
	return 0;
}

static std::string detect_video_mime(const std::string &bytes, const std::string &path)
{
	const auto *p = reinterpret_cast<const unsigned char *>(bytes.data());
	const size_t n = bytes.size();
	/* Reject known still-image / document magic bytes even if misnamed with a video extension. */
	if ((n >= 8u && p[0] == 0x89u && p[1] == 'P' && p[2] == 'N' && p[3] == 'G' &&
	     p[4] == 0x0Du && p[5] == 0x0Au && p[6] == 0x1Au && p[7] == 0x0Au) ||
	    (n >= 3u && p[0] == 0xFFu && p[1] == 0xD8u && p[2] == 0xFFu) ||
	    (n >= 12u && std::memcmp(p, "RIFF", 4u) == 0 && std::memcmp(p + 8, "WEBP", 4u) == 0) ||
	    (n >= 5u && std::memcmp(p, "%PDF-", 5u) == 0) ||
	    (n >= 2u && p[0] == 'B' && p[1] == 'M') ||
	    (n >= 4u && ((p[0] == 'I' && p[1] == 'I' && p[2] == 0x2Au && p[3] == 0x00u) ||
	                 (p[0] == 'M' && p[1] == 'M' && p[2] == 0x00u && p[3] == 0x2Au)))) {
		return {};
	}
	if (n >= 6u && (std::memcmp(p, "GIF87a", 6u) == 0 || std::memcmp(p, "GIF89a", 6u) == 0))
		return "image/gif";
	if (n >= 4u && p[0] == 0x1Au && p[1] == 0x45u && p[2] == 0xDFu && p[3] == 0xA3u)
		return "video/webm";
	if (n >= 12u && std::memcmp(p + 4, "ftyp", 4u) == 0) {
		const unsigned char *b = p + 8;
		if (std::memcmp(b, "heic", 4u) == 0 || std::memcmp(b, "heix", 4u) == 0 ||
		    std::memcmp(b, "hevc", 4u) == 0 || std::memcmp(b, "hevx", 4u) == 0 ||
		    std::memcmp(b, "mif1", 4u) == 0 || std::memcmp(b, "msf1", 4u) == 0 ||
		    std::memcmp(b, "avif", 4u) == 0 || std::memcmp(b, "avis", 4u) == 0) {
			return {};
		}
		if (std::memcmp(b, "qt  ", 4u) == 0)
			return "video/quicktime";
		return "video/mp4";
	}
	const size_t dot = path.rfind('.');
	if (dot != std::string::npos) {
		std::string ext = path.substr(dot + 1u);
		for (char &c : ext)
			c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		if (ext == "mp4" || ext == "m4v")
			return "video/mp4";
		if (ext == "mov")
			return "video/quicktime";
		if (ext == "webm")
			return "video/webm";
		if (ext == "gif")
			return "image/gif";
	}
	return {};
}

int encode_video_file_as_data_uri(const std::string &path, std::string &out_uri, std::string &err)
{
	out_uri.clear();
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) {
		err = "cannot open video file: " + path;
		return -ENOENT;
	}
	const std::streamoff size = f.tellg();
	if (size <= 0) {
		err = "cannot read video file: " + path;
		return -EIO;
	}
	if (static_cast<uint64_t>(size) > kChatMaxVideoFileBytes) {
		err = "video file is larger than 256 MiB: " + path;
		return -EFBIG;
	}
	std::string bytes(static_cast<size_t>(size), '\0');
	f.seekg(0, std::ios::beg);
	if (!f.read(bytes.data(), size)) {
		err = "cannot read video file: " + path;
		return -EIO;
	}
	const std::string mime = detect_video_mime(bytes, path);
	if (mime.empty()) {
		err = "unsupported video type (expected MP4, MOV, M4V, WebM, or GIF): " + path;
		return -EINVAL;
	}
	out_uri = "data:" + mime + ";base64," +
	          base64_encode_bytes(reinterpret_cast<const unsigned char *>(bytes.data()),
	                              bytes.size());
	return 0;
}

std::string build_chat_request_json(const std::string &model_id,
				    const ChatOptions &opts,
				    const std::string &system_prompt,
				    const std::vector<ChatMessage> &history)
{
	/* Structured-output schemas and tool parameters are order-sensitive (the server builds
	 * grammars from property order), so parse with key order and dump without sorting. */
	JsonParseOptions po;
	po.preserve_key_order = true;

	JsonValue req = JsonValue::make_object();
	req["model"]  = model_id;
	req["stream"] = true;
	if (opts.temperature_set)
		req["temperature"] = static_cast<double>(opts.temperature);
	if (opts.max_tokens > 0u)
		req["max_tokens"] = static_cast<int64_t>(opts.max_tokens);
	if (opts.no_thinking) {
		JsonValue ctk = JsonValue::make_object();
		ctk["enable_thinking"] = false;
		req["chat_template_kwargs"] = std::move(ctk);
	}
	if (opts.show_stats) {
		JsonValue so = JsonValue::make_object();
		so["include_usage"] = true;
		req["stream_options"] = std::move(so);
	}
	if (!opts.json_schema_raw.empty()) {
		JsonValue schema;
		if (json_parse(opts.json_schema_raw, schema, nullptr, po) == 0) {
			JsonValue js = JsonValue::make_object();
			js["name"]   = "response";
			js["schema"] = std::move(schema);
			JsonValue rf = JsonValue::make_object();
			rf["type"]        = "json_schema";
			rf["json_schema"] = std::move(js);
			req["response_format"] = std::move(rf);
		}
	} else if (opts.json_object) {
		JsonValue rf = JsonValue::make_object();
		rf["type"] = "json_object";
		req["response_format"] = std::move(rf);
	}
	if (!opts.tools_json_raw.empty()) {
		JsonValue tools;
		if (json_parse(opts.tools_json_raw, tools, nullptr, po) == 0)
			req["tools"] = std::move(tools);
	}
	if (!opts.tool_choice.empty()) {
		if (opts.tool_choice == "auto" || opts.tool_choice == "required" || opts.tool_choice == "none") {
			req["tool_choice"] = opts.tool_choice;
		} else {
			JsonValue fn = JsonValue::make_object();
			fn["name"] = opts.tool_choice;
			JsonValue tc = JsonValue::make_object();
			tc["type"]     = "function";
			tc["function"] = std::move(fn);
			req["tool_choice"] = std::move(tc);
		}
	}

	JsonValue msgs = JsonValue::make_array();
	if (!system_prompt.empty()) {
		JsonValue sys = JsonValue::make_object();
		sys["role"]    = "system";
		sys["content"] = system_prompt;
		msgs.push_back(std::move(sys));
	}
	for (const auto &m : history) {
		JsonValue jm = JsonValue::make_object();
		jm["role"] = m.role;
		if (m.role == "user" &&
		    (!m.image_data_uris.empty() || !m.video_data_uris.empty())) {
			JsonValue parts = JsonValue::make_array();
			for (const auto &uri : m.image_data_uris) {
				JsonValue part = JsonValue::make_object();
				if (uri.rfind("data:application/pdf;", 0u) == 0u) {
					JsonValue file = JsonValue::make_object();
					file["filename"]  = "document.pdf";
					file["file_data"] = uri;
					part["type"] = "file";
					part["file"] = std::move(file);
				} else {
					JsonValue img = JsonValue::make_object();
					img["url"]        = uri;
					part["type"]      = "image_url";
					part["image_url"] = std::move(img);
				}
				parts.push_back(std::move(part));
			}
			for (const auto &uri : m.video_data_uris) {
				JsonValue part = JsonValue::make_object();
				JsonValue vid = JsonValue::make_object();
				vid["url"] = uri;
				part["type"] = "video_url";
				part["video_url"] = std::move(vid);
				parts.push_back(std::move(part));
			}
			JsonValue text = JsonValue::make_object();
			text["type"] = "text";
			text["text"] = m.content;
			parts.push_back(std::move(text));
			jm["content"] = std::move(parts);
		} else {
			jm["content"] = m.content;
		}
		msgs.push_back(std::move(jm));
	}
	req["messages"] = std::move(msgs);
	JsonDumpsOptions dopts;
	dopts.compact = true;
	return json_dumps_python(req, dopts);
}

std::string format_chat_stats(const ChatStats &st)
{
	if (!st.has_usage)
		return "[stats unavailable: server reported no token usage]";
	auto rate = [](uint64_t tokens, double seconds) -> std::string {
		if (tokens == 0u || !(seconds > 0.0))
			return "-";
		char buf[32];
		std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(tokens) / seconds);
		return buf;
	};
	/* The first completion token ends prefill, so only the remaining ones were decoded. */
	const uint64_t decoded = st.completion_tokens > 0u ? st.completion_tokens - 1u : 0u;
	return "[prefill " + rate(st.prompt_tokens, st.prefill_seconds) +
	       " tok/s | decode " + rate(decoded, st.decode_seconds) +
	       " tok/s | " + std::to_string(st.prompt_tokens) + " prompt + " +
	       std::to_string(st.completion_tokens) + " completion tokens]";
}

int parse_chat_args(const std::vector<std::string> &args, ChatOptions &out, std::string &err)
{
	out = ChatOptions{};
	err.clear();

	auto need_val = [&](size_t &i, const char *flag, std::string &val) -> bool {
		if (i + 1u >= args.size()) {
			err = std::string(flag) + " requires an argument";
			return false;
		}
		val = args[++i];
		return true;
	};

	std::vector<std::string> tool_names;
	bool                     tool_choice_set = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "--") {
			for (size_t j = i + 1u; j < args.size(); ++j)
				out.serve_args.push_back(args[j]);
			break;
		}
		if (a == "-h" || a == "--help") {
			out.help = true;
			return 0;
		}
		if (a == "--url") {
			if (!need_val(i, "--url", out.url))
				return -EINVAL;
		} else if (a.rfind("--url=", 0u) == 0u) {
			out.url = a.substr(6u);
		} else if (a == "--model") {
			if (!need_val(i, "--model", out.model))
				return -EINVAL;
		} else if (a.rfind("--model=", 0u) == 0u) {
			out.model = a.substr(8u);
		} else if (a == "--system") {
			if (!need_val(i, "--system", out.system_prompt))
				return -EINVAL;
		} else if (a.rfind("--system=", 0u) == 0u) {
			out.system_prompt = a.substr(9u);
		} else if (a == "-p" || a == "--prompt") {
			if (!need_val(i, a.c_str(), out.single_prompt))
				return -EINVAL;
		} else if (a.rfind("--prompt=", 0u) == 0u) {
			out.single_prompt = a.substr(9u);
		} else if (a == "--temperature" || a.rfind("--temperature=", 0u) == 0u) {
			std::string raw;
			if (a == "--temperature") {
				if (!need_val(i, "--temperature", raw))
					return -EINVAL;
			} else {
				raw = a.substr(14u);
			}
			float t = 0.0f;
			if (!parse_float_strict(raw, t) || t < 0.0f || t > 2.0f) {
				err = "--temperature must be a finite number in [0.0, 2.0]";
				return -EINVAL;
			}
			out.temperature     = t;
			out.temperature_set = true;
		} else if (a == "--max-tokens" || a.rfind("--max-tokens=", 0u) == 0u) {
			std::string raw;
			if (a == "--max-tokens") {
				if (!need_val(i, "--max-tokens", raw))
					return -EINVAL;
			} else {
				raw = a.substr(13u);
			}
			uint32_t v = 0u;
			if (!parse_u32_strict(raw, v) || v == 0u || v > 1048576u) {
				err = "--max-tokens must be an integer in 1..1048576";
				return -EINVAL;
			}
			out.max_tokens = v;
		} else if (a == "--startup-timeout" || a.rfind("--startup-timeout=", 0u) == 0u) {
			std::string raw;
			if (a == "--startup-timeout") {
				if (!need_val(i, "--startup-timeout", raw))
					return -EINVAL;
			} else {
				raw = a.substr(18u);
			}
			uint32_t v = 0u;
			if (!parse_u32_strict(raw, v) || v == 0u || v > 3600u) {
				err = "--startup-timeout must be an integer in 1..3600";
				return -EINVAL;
			}
			out.startup_timeout = v;
		} else if (a == "--json-schema" || a.rfind("--json-schema=", 0u) == 0u) {
			std::string raw;
			if (a == "--json-schema") {
				if (!need_val(i, "--json-schema", raw))
					return -EINVAL;
			} else {
				raw = a.substr(14u);
			}
			if (parse_json_schema_flag(raw, out.json_schema_raw, err) != 0)
				return -EINVAL;
		} else if (a == "--json-object") {
			out.json_object = true;
		} else if (a == "--tools" || a.rfind("--tools=", 0u) == 0u) {
			std::string raw;
			if (a == "--tools") {
				if (!need_val(i, "--tools", raw))
					return -EINVAL;
			} else {
				raw = a.substr(8u);
			}
			if (parse_tools_flag(raw, out.tools_json_raw, tool_names, err) != 0)
				return -EINVAL;
		} else if (a == "--tool-choice" || a.rfind("--tool-choice=", 0u) == 0u) {
			if (a == "--tool-choice") {
				if (!need_val(i, "--tool-choice", out.tool_choice))
					return -EINVAL;
			} else {
				out.tool_choice = a.substr(14u);
			}
			tool_choice_set = true;
		} else if (a == "--image" || a.rfind("--image=", 0u) == 0u) {
			std::string raw;
			if (a == "--image") {
				if (!need_val(i, "--image", raw))
					return -EINVAL;
			} else {
				raw = a.substr(8u);
			}
			if (raw.empty()) {
				err = "--image requires a non-empty path";
				return -EINVAL;
			}
			out.images.push_back(std::move(raw));
		} else if (a == "--video" || a.rfind("--video=", 0u) == 0u) {
			std::string raw;
			if (a == "--video") {
				if (!need_val(i, "--video", raw))
					return -EINVAL;
			} else {
				raw = a.substr(8u);
			}
			if (raw.empty()) {
				err = "--video requires a non-empty path";
				return -EINVAL;
			}
			out.videos.push_back(std::move(raw));
		} else if (a == "--stats") {
			out.show_stats = true;
		} else if (a == "--show-thinking") {
			out.show_thinking = true;
		} else if (a == "--no-thinking") {
			out.no_thinking = true;
		} else if (a == "--no-pull") {
			out.no_pull = true;
		} else if (!a.empty() && a[0] == '-') {
			err = "unknown option: " + a;
			return -EINVAL;
		} else if (out.model.empty()) {
			out.model = a;
		} else {
			err = "unexpected positional argument: " + a;
			return -EINVAL;
		}
	}

	if (out.show_thinking && out.no_thinking) {
		err = "--show-thinking and --no-thinking cannot be combined";
		return -EINVAL;
	}
	if (!out.json_schema_raw.empty() && out.json_object) {
		err = "--json-schema and --json-object cannot be combined";
		return -EINVAL;
	}
	if (tool_choice_set) {
		const std::string &tc = out.tool_choice;
		if (out.tools_json_raw.empty()) {
			err = "--tool-choice requires --tools <file.json>";
			return -EINVAL;
		}
		if (tc != "auto" && tc != "required" && tc != "none" &&
		    std::find(tool_names.begin(), tool_names.end(), tc) == tool_names.end()) {
			err = "--tool-choice must be auto, required, none or the name of a function in --tools"
			      " (got '" + tc + "')";
			return -EINVAL;
		}
	}
	if (!out.url.empty()) {
		ParsedUrl pu;
		if (parse_http_url(out.url, pu, &err) != 0)
			return -EINVAL;
	}
	if (out.url.empty() && out.model.empty()) {
		err = "missing MODEL argument or --url <http://host:port>";
		return -EINVAL;
	}
	return 0;
}

void SseStreamParser::feed(std::string_view chunk)
{
	if (done || chunk.empty())
		return;
	buf.append(chunk.data(), chunk.size());

	while (!done) {
		size_t nl = buf.find('\n');
		if (nl == std::string::npos)
			break;
		std::string line = buf.substr(0u, nl);
		buf.erase(0u, nl + 1u);
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (line.empty() || line[0] == ':')
			continue;

		constexpr std::string_view kDataPrefix = "data:";
		if (line.size() < kDataPrefix.size() || line.compare(0u, kDataPrefix.size(), kDataPrefix) != 0)
			continue;

		std::string_view payload(line.data() + kDataPrefix.size(), line.size() - kDataPrefix.size());
		if (!payload.empty() && payload[0] == ' ')
			payload.remove_prefix(1u);

		if (payload == "[DONE]") {
			done = true;
			break;
		}

		JsonValue root;
		if (json_parse(payload, root) != 0 || !root.is_object())
			continue;
		if (const JsonValue *u = root.find("usage"); u && u->is_object()) {
			const JsonValue *pt = u->find("prompt_tokens");
			const JsonValue *ct = u->find("completion_tokens");
			if (pt && pt->is_number() && ct && ct->is_number()) {
				has_usage         = true;
				prompt_tokens     = static_cast<uint64_t>(std::max<int64_t>(0, pt->as_int(0)));
				completion_tokens = static_cast<uint64_t>(std::max<int64_t>(0, ct->as_int(0)));
			}
		}
		const JsonValue *choices = root.find("choices");
		if (!choices || !choices->is_array() || choices->as_array().empty())
			continue;
		const JsonValue &ch0 = choices->as_array()[0];
		if (!ch0.is_object())
			continue;
		const JsonValue *delta = ch0.find("delta");
		if (!delta || !delta->is_object())
			continue;

		std::string content;
		std::string reasoning;
		if (const JsonValue *jc = delta->find("content"); jc && jc->is_string())
			content = jc->as_string();
		if (const JsonValue *jr = delta->find("reasoning_content"); jr && jr->is_string())
			reasoning = jr->as_string();
		else if (const JsonValue *jr2 = delta->find("reasoning"); jr2 && jr2->is_string())
			reasoning = jr2->as_string();

		bool output = !content.empty() || !reasoning.empty();
		if (const JsonValue *jt = delta->find("tool_calls"); jt && jt->is_array()) {
			constexpr size_t kMaxToolCalls = 128u;
			const auto &arr = jt->as_array();
			for (size_t k = 0u; k < arr.size(); ++k) {
				const JsonValue &tc = arr[k];
				if (!tc.is_object())
					continue;
				size_t idx = k;
				if (const JsonValue *ji = tc.find("index"); ji && ji->is_number() && ji->as_int(0) >= 0)
					idx = static_cast<size_t>(ji->as_int(0));
				if (idx >= kMaxToolCalls)
					continue;
				if (tool_calls.size() <= idx)
					tool_calls.resize(idx + 1u);
				if (const JsonValue *fn = tc.find("function"); fn && fn->is_object()) {
					if (const JsonValue *jn = fn->find("name"); jn && jn->is_string() && tool_calls[idx].name.empty())
						tool_calls[idx].name = jn->as_string();
					if (const JsonValue *ja = fn->find("arguments"); ja && ja->is_string())
						tool_calls[idx].arguments.append(ja->as_string());
				}
				output = true;
			}
		}
		if (output && !first_output_seen) {
			first_output_seen = true;
			first_output_at   = std::chrono::steady_clock::now();
		}
		if ((!content.empty() || !reasoning.empty()) && on_delta)
			on_delta(content, reasoning);
	}
}

int http_get_json(const std::string &url,
		  int &http_status,
		  std::string &body,
		  std::string *err)
{
	http_status = 0;
	body.clear();

	ParsedUrl pu;
	int rc = parse_http_url(url, pu, err);
	if (rc != 0)
		return rc;

	ScopedFd sock;
	rc = connect_tcp(pu, 5000, nullptr, sock.fd, err);
	if (rc != 0)
		return rc;

	std::ostringstream req;
	req << "GET " << pu.path << " HTTP/1.1\r\n"
	    << "Host: " << pu.host_header << "\r\n"
	    << "Accept: application/json\r\n"
	    << "Connection: close\r\n\r\n";
	const std::string req_str = req.str();
	rc = send_all_poll(sock.fd, req_str.data(), req_str.size(), nullptr, err);
	if (rc != 0)
		return rc;

	HttpResponseHeaders hdrs;
	std::string leftover;
	rc = read_headers_poll(sock.fd, 10000, nullptr, hdrs, leftover, err);
	if (rc != 0)
		return rc;
	http_status = hdrs.status_code;

	auto append_body = [&](std::string_view sv) -> bool {
		if (body.size() + sv.size() > kMaxHttpBodyBytes) {
			set_err(err, "HTTP response body exceeds size limit");
			return false;
		}
		body.append(sv.data(), sv.size());
		return true;
	};

	if (hdrs.chunked) {
		ChunkedDecoder dec;
		bool overflow = false;
		auto emit = [&](std::string_view sv) {
			if (!overflow && !append_body(sv))
				overflow = true;
		};
		if (!leftover.empty() && !dec.feed(leftover, emit)) {
			set_err(err, "malformed chunked HTTP response");
			return -EPROTO;
		}
		if (overflow)
			return -E2BIG;
		auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
		while (dec.state != ChunkedDecoder::State::Done) {
			if (std::chrono::steady_clock::now() >= deadline) {
				set_err(err, "timed out reading chunked HTTP body");
				return -ETIMEDOUT;
			}
			struct pollfd pfd{};
			pfd.fd     = sock.fd;
			pfd.events = POLLIN;
			int prc = ::poll(&pfd, 1, 50);
			if (prc < 0) {
				if (errno == EINTR)
					continue;
				set_err(err, std::string("poll() failed: ") + std::strerror(errno));
				return -errno;
			}
			if (prc == 0)
				continue;
			char buf[4096];
			ssize_t n = ::recv(sock.fd, buf, sizeof(buf), 0);
			if (n < 0) {
				if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
					continue;
				set_err(err, std::string("recv() failed: ") + std::strerror(errno));
				return -errno;
			}
			if (n == 0)
				break;
			if (!dec.feed(std::string_view(buf, static_cast<size_t>(n)), emit)) {
				set_err(err, "malformed chunked HTTP response");
				return -EPROTO;
			}
			if (overflow)
				return -E2BIG;
		}
		return 0;
	}

	if (!leftover.empty() && !append_body(leftover))
		return -E2BIG;

	auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
	while (!hdrs.has_content_len || body.size() < hdrs.content_length) {
		if (std::chrono::steady_clock::now() >= deadline) {
			set_err(err, "timed out reading HTTP response body");
			return -ETIMEDOUT;
		}
		struct pollfd pfd{};
		pfd.fd     = sock.fd;
		pfd.events = POLLIN;
		int prc = ::poll(&pfd, 1, 50);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			set_err(err, std::string("poll() failed: ") + std::strerror(errno));
			return -errno;
		}
		if (prc == 0)
			continue;
		char buf[4096];
		ssize_t n = ::recv(sock.fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("recv() failed: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0)
			break;
		if (!append_body(std::string_view(buf, static_cast<size_t>(n))))
			return -E2BIG;
	}
	if (hdrs.has_content_len && body.size() > hdrs.content_length)
		body.resize(hdrs.content_length);
	return 0;
}

int http_post_chat_stream(const std::string &url,
			  const std::string &json_body,
			  SseStreamParser &parser,
			  const volatile sig_atomic_t *cancel_flag,
			  std::string *err)
{
	ParsedUrl pu;
	int rc = parse_http_url(url, pu, err);
	if (rc != 0)
		return rc;

	ScopedFd sock;
	rc = connect_tcp(pu, 5000, cancel_flag, sock.fd, err);
	if (rc != 0)
		return rc;

	std::ostringstream req;
	req << "POST " << pu.path << " HTTP/1.1\r\n"
	    << "Host: " << pu.host_header << "\r\n"
	    << "Content-Type: application/json\r\n"
	    << "Accept: text/event-stream\r\n"
	    << "Content-Length: " << json_body.size() << "\r\n"
	    << "Connection: close\r\n\r\n";
	std::string req_str = req.str();
	req_str.append(json_body);

	rc = send_all_poll(sock.fd, req_str.data(), req_str.size(), cancel_flag, err);
	if (rc != 0)
		return rc;

	HttpResponseHeaders hdrs;
	std::string leftover;
	/* Wait indefinitely (0 = no header timeout, polling cancel_flag) since prompt prefill may take seconds. */
	rc = read_headers_poll(sock.fd, 0, cancel_flag, hdrs, leftover, err);
	if (rc != 0)
		return rc;

	if (hdrs.status_code < 200 || hdrs.status_code >= 300) {
		std::string err_body = leftover;
		auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (err_body.size() < 16384u && std::chrono::steady_clock::now() < deadline) {
			struct pollfd pfd{};
			pfd.fd     = sock.fd;
			pfd.events = POLLIN;
			if (::poll(&pfd, 1, 50) <= 0)
				break;
			char buf[2048];
			ssize_t n = ::recv(sock.fd, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			err_body.append(buf, static_cast<size_t>(n));
		}
		std::string detail = trim_ws(err_body);
		if (detail.size() > 512u)
			detail.resize(512u);
		set_err(err, "server returned HTTP " + std::to_string(hdrs.status_code) +
				     (detail.empty() ? "" : (": " + detail)));
		return -EPROTO;
	}

	ChunkedDecoder dec;
	size_t raw_received = 0u;

	auto handle_bytes = [&](std::string_view sv) -> bool {
		if (hdrs.chunked) {
			if (!dec.feed(sv, [&](std::string_view decoded) { parser.feed(decoded); })) {
				set_err(err, "malformed chunked SSE stream");
				return false;
			}
			return true;
		}
		if (hdrs.has_content_len) {
			if (raw_received >= hdrs.content_length)
				return true;
			size_t take = std::min(sv.size(), hdrs.content_length - raw_received);
			parser.feed(sv.substr(0u, take));
			raw_received += take;
		} else {
			parser.feed(sv);
		}
		return true;
	};

	if (!leftover.empty() && !handle_bytes(leftover))
		return -EPROTO;

	while (!parser.done) {
		if (hdrs.chunked && dec.state == ChunkedDecoder::State::Done)
			break;
		if (!hdrs.chunked && hdrs.has_content_len && raw_received >= hdrs.content_length)
			break;
		if (cancel_flag && *cancel_flag) {
			set_err(err, "stream cancelled");
			return -ECANCELED;
		}

		struct pollfd pfd{};
		pfd.fd     = sock.fd;
		pfd.events = POLLIN;
		int prc = ::poll(&pfd, 1, 50);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			set_err(err, std::string("poll() failed during stream: ") + std::strerror(errno));
			return -errno;
		}
		if (prc == 0)
			continue;

		char buf[4096];
		ssize_t n = ::recv(sock.fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("recv() failed during stream: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0)
			break;
		if (!handle_bytes(std::string_view(buf, static_cast<size_t>(n))))
			return -EPROTO;
	}
	return 0;
}

namespace {

/* One "[tool_call] <name> <arguments>" line per tool call streamed in this turn. */
std::string render_tool_calls(const SseStreamParser &parser)
{
	std::string out;
	for (const auto &tc : parser.tool_calls) {
		if (tc.name.empty())
			continue;
		out += "[tool_call] " + tc.name + " " + (tc.arguments.empty() ? "{}" : tc.arguments) + "\n";
	}
	return out;
}

/* --stats footer on stderr so stdout stays the model's output only. */
void print_turn_stats(const SseStreamParser &parser,
		      std::chrono::steady_clock::time_point started,
		      std::chrono::steady_clock::time_point ended)
{
	ChatStats st;
	st.has_usage         = parser.has_usage;
	st.prompt_tokens     = parser.prompt_tokens;
	st.completion_tokens = parser.completion_tokens;
	if (parser.first_output_seen) {
		st.prefill_seconds = std::chrono::duration<double>(parser.first_output_at - started).count();
		st.decode_seconds  = std::chrono::duration<double>(ended - parser.first_output_at).count();
	} else {
		st.prefill_seconds = std::chrono::duration<double>(ended - started).count();
	}
	const std::string line = format_chat_stats(st) + "\n";
	std::fwrite(line.data(), 1u, line.size(), stderr);
}

} /* namespace */

int cmd_chat(const InstallPaths &paths, const std::vector<std::string> &args)
{
	ChatOptions opts;
	std::string err;
	if (parse_chat_args(args, opts, err) != 0) {
		std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
		return 2;
	}
	if (opts.help) {
		print_chat_usage();
		return 0;
	}

	/* Encode --image and --video files up front so a bad path fails before any server is started. */
	std::vector<std::string> pending_images;
	for (const auto &img : opts.images) {
		std::string uri;
		if (encode_image_file_as_data_uri(img, uri, err) != 0) {
			std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
			return 2;
		}
		pending_images.push_back(std::move(uri));
	}
	std::vector<std::string> pending_videos;
	for (const auto &vid : opts.videos) {
		std::string uri;
		if (encode_video_file_as_data_uri(vid, uri, err) != 0) {
			std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
			return 2;
		}
		pending_videos.push_back(std::move(uri));
	}

	std::signal(SIGPIPE, SIG_IGN);
	struct sigaction sa{};
	struct sigaction old_sa{};
	sa.sa_handler = on_chat_sigint;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0; /* Do not set SA_RESTART so poll()/getline() wake on Ctrl-C */
	::sigaction(SIGINT, &sa, &old_sa);
	g_chat_cancel = 0;

	struct SigintRestorer {
		struct sigaction prev;
		~SigintRestorer() { ::sigaction(SIGINT, &prev, nullptr); }
	} restore_sigint{old_sa};

	ManagedServerGuard server_guard;
	std::string base_url;
	std::string model_id = opts.model;

	if (opts.url.empty()) {
		/* Managed mode: resolve model, check macrdnad if HIP required, spawn cinder-serve. */
		bool pull_attempted = false;
		std::string pull_err;
		const std::string resolved_model = resolve_or_pull_model_arg(
			paths, opts.model, default_models_dir(), !opts.no_pull, &pull_attempted, &pull_err);
		if (resolved_model.empty()) {
			if (pull_attempted) {
				std::fprintf(stderr, "cinder chat: %s\n", pull_err.c_str());
			} else {
				std::fprintf(stderr,
					     "cinder chat: model not found: %s\n"
					     "Pass a local GGUF/MLX path or pull a model first with: cinder pull <owner/repo>\n",
					     opts.model.c_str());
			}
			return 1;
		}

		if (engine_args_require_hip(opts.serve_args)) {
			const std::string sock = default_socket_path();
			int prc = probe_macrdnad(sock);
			if (prc != 0) {
				std::string msg = format_daemon_unavailable_error(sock, prc);
				std::fwrite(msg.data(), 1u, msg.size(), stderr);
				return 1;
			}
		}

		const std::string serve_bin = find_libexec_binary(paths, "cinder-serve");
		if (::access(serve_bin.c_str(), X_OK) != 0) {
			std::fprintf(stderr, "cinder chat: cinder-serve executable not found at %s\n",
				     serve_bin.c_str());
			return 127;
		}

		uint16_t port = 0u;
		if (pick_ephemeral_loopback_port(port, err) != 0) {
			std::fprintf(stderr, "cinder chat: failed selecting ephemeral port: %s\n", err.c_str());
			return 1;
		}

		std::string log_tmpl = "/tmp/cinder_chat_serve_XXXXXX";
		std::vector<char> lbuf(log_tmpl.begin(), log_tmpl.end());
		lbuf.push_back('\0');
		int log_fd = ::mkstemp(lbuf.data());
		if (log_fd >= 0)
			server_guard.log_path = lbuf.data();

		std::vector<std::string> child_args;
		child_args.push_back(serve_bin);
		child_args.push_back("--model");
		child_args.push_back(resolved_model);
		child_args.push_back("--host");
		child_args.push_back("127.0.0.1");
		child_args.push_back("--port");
		child_args.push_back(std::to_string(port));
		for (const auto &sa_arg : opts.serve_args)
			child_args.push_back(sa_arg);

		pid_t pid = ::fork();
		if (pid < 0) {
			int e = errno;
			if (log_fd >= 0)
				::close(log_fd);
			std::fprintf(stderr, "cinder chat: fork() failed: %s\n", std::strerror(e));
			return 1;
		}
		if (pid == 0) {
			/* Place managed cinder-serve in its own process group so Ctrl-C only interrupts chat. */
			(void)::setpgid(0, 0);
			int devnull = ::open("/dev/null", O_RDONLY);
			if (devnull >= 0) {
				::dup2(devnull, STDIN_FILENO);
				::close(devnull);
			}
			if (log_fd >= 0) {
				::dup2(log_fd, STDOUT_FILENO);
				::dup2(log_fd, STDERR_FILENO);
				::close(log_fd);
			}
			export_engine_env_for_child(paths);
			std::vector<char *> cargv;
			cargv.reserve(child_args.size() + 1u);
			for (const auto &s : child_args)
				cargv.push_back(const_cast<char *>(s.c_str()));
			cargv.push_back(nullptr);
			::execv(serve_bin.c_str(), cargv.data());
			_exit(127);
		}
		if (log_fd >= 0)
			::close(log_fd);
		(void)::setpgid(pid, pid);
		server_guard.pid = pid;
		base_url = "http://127.0.0.1:" + std::to_string(port);

		/* Poll GET /health until HTTP 200 or timeout/exit. */
		const auto deadline = std::chrono::steady_clock::now() +
				      std::chrono::seconds(opts.startup_timeout);
		bool ready = false;
		while (std::chrono::steady_clock::now() < deadline) {
			if (g_chat_cancel) {
				std::fprintf(stderr, "cinder chat: interrupted while starting server\n");
				return 130;
			}
			int wst = 0;
			pid_t w = ::waitpid(pid, &wst, WNOHANG);
			if (w == pid) {
				server_guard.pid = -1;
				std::fprintf(stderr, "cinder chat: cinder-serve exited prematurely\n");
				std::string tail = server_guard.read_log_tail();
				if (!tail.empty())
					std::fprintf(stderr, "%s\n", tail.c_str());
				return 1;
			}
			int status = 0;
			std::string hbody;
			if (http_get_json(base_url + "/health", status, hbody, nullptr) == 0 && status == 200) {
				ready = true;
				break;
			}
			::usleep(100000);
		}
		if (!ready) {
			std::fprintf(stderr, "cinder chat: timed out after %us waiting for cinder-serve /health\n",
				     opts.startup_timeout);
			std::string tail = server_guard.read_log_tail();
			if (!tail.empty())
				std::fprintf(stderr, "%s\n", tail.c_str());
			return 1;
		}
	} else {
		/* Attach mode: connect to existing server and auto-discover model if omitted. */
		base_url = strip_trailing_slashes(opts.url);
		if (model_id.empty()) {
			int status = 0;
			std::string mbody;
			if (http_get_json(base_url + "/v1/models", status, mbody, &err) != 0) {
				std::fprintf(stderr, "cinder chat: failed querying %s/v1/models: %s\n",
					     base_url.c_str(), err.c_str());
				return 1;
			}
			if (status != 200) {
				std::fprintf(stderr, "cinder chat: %s/v1/models returned HTTP %d\n",
					     base_url.c_str(), status);
				return 1;
			}
			JsonValue root;
			if (json_parse(mbody, root) == 0 && root.is_object()) {
				if (const JsonValue *data = root.find("data");
				    data && data->is_array() && !data->as_array().empty()) {
					const JsonValue &first = data->as_array()[0];
					if (first.is_object()) {
						if (const JsonValue *id = first.find("id"); id && id->is_string())
							model_id = id->as_string();
					}
				}
			}
			if (model_id.empty())
				model_id = "default";
		}
	}

	const std::string completions_url = base_url + "/v1/chat/completions";
	std::string system_prompt = opts.system_prompt;
	std::vector<ChatMessage> history;

	/* Single-shot mode (--prompt TEXT or non-TTY piped stdin). */
	const bool stdin_is_tty  = (::isatty(STDIN_FILENO) != 0);
	const bool stdout_is_tty = (::isatty(STDOUT_FILENO) != 0);
	if (!opts.single_prompt.empty() || !stdin_is_tty) {
		std::string prompt = opts.single_prompt;
		if (prompt.empty()) {
			std::ostringstream oss;
			oss << std::cin.rdbuf();
			prompt = trim_ws(oss.str());
			if (prompt.empty())
				return 0;
		}
		history.push_back(ChatMessage{"user", prompt, std::move(pending_images),
		                              std::move(pending_videos)});
		const std::string req_json = build_chat_request_json(model_id, opts, system_prompt, history);

		std::string reply;
		bool in_thinking = false;
		SseStreamParser parser;
		parser.on_delta = [&](const std::string &content, const std::string &reasoning) {
			if (opts.show_thinking && !reasoning.empty()) {
				if (!in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[2m", stdout);
					in_thinking = true;
				}
				std::fwrite(reasoning.data(), 1u, reasoning.size(), stdout);
				std::fflush(stdout);
			}
			if (!content.empty()) {
				if (in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[0m", stdout);
					std::fputs("\n\n", stdout);
					in_thinking = false;
				}
				std::fwrite(content.data(), 1u, content.size(), stdout);
				std::fflush(stdout);
				reply.append(content);
			}
		};

		g_chat_cancel = 0;
		const auto turn_start = std::chrono::steady_clock::now();
		int rc = http_post_chat_stream(completions_url, req_json, parser, &g_chat_cancel, &err);
		const auto turn_end = std::chrono::steady_clock::now();
		if (in_thinking) {
			if (stdout_is_tty)
				std::fputs("\x1b[0m", stdout);
			in_thinking = false;
		}
		if (rc == -ECANCELED) {
			if (!reply.empty() && reply.back() != '\n')
				std::fputc('\n', stdout);
			return 130;
		}
		if (rc != 0) {
			std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
			return 1;
		}
		if (!reply.empty() && reply.back() != '\n')
			std::fputc('\n', stdout);
		const std::string tool_text = render_tool_calls(parser);
		std::fwrite(tool_text.data(), 1u, tool_text.size(), stdout);
		if (opts.show_stats)
			print_turn_stats(parser, turn_start, turn_end);
		return 0;
	}

	/* Interactive TTY REPL. */
	std::fprintf(stderr, "Connected to %s (model: %s). Type /help for commands, /bye or Ctrl-D to exit.\n",
		     base_url.c_str(), model_id.c_str());

	std::string line;
	while (true) {
		g_chat_cancel = 0;
		std::fprintf(stdout, "> ");
		std::fflush(stdout);

		if (!std::getline(std::cin, line)) {
			if (g_chat_cancel) {
				std::cin.clear();
				std::fprintf(stdout, "\n");
				continue;
			}
			std::fprintf(stdout, "\n");
			break;
		}

		const std::string trimmed = trim_ws(line);
		if (trimmed.empty())
			continue;

		if (trimmed == "/bye" || trimmed == "/exit" || trimmed == "/quit")
			break;
		if (trimmed == "/help") {
			print_repl_help();
			continue;
		}
		if (trimmed == "/clear") {
			history.clear();
			std::fprintf(stderr, "Conversation history cleared.\n");
			continue;
		}
		if (trimmed == "/image" || trimmed.rfind("/image ", 0u) == 0u) {
			const std::string path = trim_ws(std::string_view(trimmed).substr(6u));
			if (path.empty()) {
				std::fprintf(stderr, "Usage: /image <path>\n");
				continue;
			}
			std::string uri, ierr;
			if (encode_image_file_as_data_uri(path, uri, ierr) != 0) {
				std::fprintf(stderr, "cinder chat: %s\n", ierr.c_str());
				continue;
			}
			pending_images.push_back(std::move(uri));
			std::fprintf(stderr, "Attached %s (%zu queued for the next message).\n", path.c_str(),
				     pending_images.size());
			continue;
		}
		if (trimmed == "/video" || trimmed.rfind("/video ", 0u) == 0u) {
			const std::string path = trim_ws(std::string_view(trimmed).substr(6u));
			if (path.empty()) {
				std::fprintf(stderr, "Usage: /video <path>\n");
				continue;
			}
			std::string uri, verr;
			if (encode_video_file_as_data_uri(path, uri, verr) != 0) {
				std::fprintf(stderr, "cinder chat: %s\n", verr.c_str());
				continue;
			}
			pending_videos.push_back(std::move(uri));
			std::fprintf(stderr,
			             "Attached video %s (%zu queued for the next message).\n",
			             path.c_str(), pending_videos.size());
			continue;
		}
		if (trimmed == "/system" || trimmed.rfind("/system ", 0u) == 0u) {
			system_prompt = (trimmed.size() > 8u) ? trim_ws(trimmed.substr(8u)) : "";
			if (system_prompt.empty())
				std::fprintf(stderr, "System prompt cleared.\n");
			else
				std::fprintf(stderr, "System prompt updated.\n");
			continue;
		}

		history.push_back(ChatMessage{"user", trimmed, std::move(pending_images),
		                              std::move(pending_videos)});
		pending_images.clear();
		pending_videos.clear();
		const std::string req_json = build_chat_request_json(model_id, opts, system_prompt, history);

		std::string assistant_reply;
		bool in_thinking = false;
		SseStreamParser parser;
		parser.on_delta = [&](const std::string &content, const std::string &reasoning) {
			if (opts.show_thinking && !reasoning.empty()) {
				if (!in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[2m", stdout);
					in_thinking = true;
				}
				std::fwrite(reasoning.data(), 1u, reasoning.size(), stdout);
				std::fflush(stdout);
			}
			if (!content.empty()) {
				if (in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[0m", stdout);
					std::fputs("\n\n", stdout);
					in_thinking = false;
				}
				std::fwrite(content.data(), 1u, content.size(), stdout);
				std::fflush(stdout);
				assistant_reply.append(content);
			}
		};

		g_chat_cancel = 0;
		const auto turn_start = std::chrono::steady_clock::now();
		int rc = http_post_chat_stream(completions_url, req_json, parser, &g_chat_cancel, &err);
		const auto turn_end = std::chrono::steady_clock::now();
		if (in_thinking) {
			if (stdout_is_tty)
				std::fputs("\x1b[0m", stdout);
			in_thinking = false;
		}

		if (rc == -ECANCELED) {
			std::fprintf(stdout, "\n[interrupted]\n");
			if (assistant_reply.empty())
				history.pop_back();
			else
				history.push_back(ChatMessage{"assistant", assistant_reply});
			continue;
		}
		if (rc != 0) {
			std::fprintf(stderr, "\ncinder chat: %s\n", err.c_str());
			history.pop_back();
			continue;
		}
		if (!assistant_reply.empty() && assistant_reply.back() != '\n')
			std::fputc('\n', stdout);
		const std::string tool_text = render_tool_calls(parser);
		std::fwrite(tool_text.data(), 1u, tool_text.size(), stdout);
		if (opts.show_stats)
			print_turn_stats(parser, turn_start, turn_end);
		/* Tool calls are not executed by the REPL; keep them in history as assistant text. */
		history.push_back(ChatMessage{"assistant", assistant_reply + tool_text});
	}

	return 0;
}

} /* namespace cinder::cli */
