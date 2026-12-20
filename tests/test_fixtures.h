/*
 * Cinder: tests/test_fixtures.h
 *
 * Header-only test fixtures shared across CPU/ASan test suites: scoped
 * temporary directories, safetensors synthesis without external JSON library
 * dependencies, deterministic weight/signal generators, numeric comparison
 * metrics, and loopback TCP/Unix HTTP mock servers and clients.
 */
#ifndef CINDER_TESTS_TEST_FIXTURES_H
#define CINDER_TESTS_TEST_FIXTURES_H

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::test_fixtures
{

/* -------------------------------------------------------------------------- */
/* Filesystem & TempDir                                                       */
/* -------------------------------------------------------------------------- */

struct TempDir {
	std::filesystem::path path;

	explicit TempDir(std::string_view tag)
	{
		static std::atomic<uint64_t> seq{0u};
		const uint64_t seq_id = seq.fetch_add(1u, std::memory_order_relaxed);
		path = std::filesystem::temp_directory_path() /
		       ("cinder_test_" + std::string(tag) + "_" +
		        std::to_string(static_cast<long long>(::getpid())) + "_" +
		        std::to_string(seq_id));
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
		std::filesystem::create_directories(path, ec);
	}

	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
	TempDir(TempDir &&) = delete;
	TempDir &operator=(TempDir &&) = delete;

	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

inline bool write_text_file(const std::filesystem::path &path, std::string_view text)
{
	if (!path.parent_path().empty()) {
		std::error_code ec;
		std::filesystem::create_directories(path.parent_path(), ec);
	}
	std::ofstream f(path, std::ios::binary | std::ios::trunc);
	if (!f)
		return false;
	if (!text.empty())
		f.write(text.data(), static_cast<std::streamsize>(text.size()));
	return static_cast<bool>(f);
}

/* -------------------------------------------------------------------------- */
/* Safetensors Synthesis                                                      */
/* -------------------------------------------------------------------------- */

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

using OffsetMap = std::map<std::string, size_t>;

namespace detail
{

inline void append_json_escaped(std::ostringstream &os, std::string_view s)
{
	for (unsigned char c : s) {
		switch (c) {
		case '"':
			os << "\\\"";
			break;
		case '\\':
			os << "\\\\";
			break;
		case '\b':
			os << "\\b";
			break;
		case '\f':
			os << "\\f";
			break;
		case '\n':
			os << "\\n";
			break;
		case '\r':
			os << "\\r";
			break;
		case '\t':
			os << "\\t";
			break;
		default:
			if (c < 0x20u) {
				char buf[8];
				std::snprintf(buf, sizeof(buf), "\\u%04x",
				              static_cast<unsigned int>(c));
				os << buf;
			} else {
				os << static_cast<char>(c);
			}
			break;
		}
	}
}

inline std::string recv_http_request(int cfd)
{
	std::string req;
	char buf[4096];
	size_t header_end = std::string::npos;
	size_t content_len = 0u;
	while (true) {
		const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			break;
		req.append(buf, static_cast<size_t>(n));
		if (header_end == std::string::npos) {
			header_end = req.find("\r\n\r\n");
			if (header_end != std::string::npos) {
				const std::string hdrs = req.substr(0u, header_end);
				const size_t cl = hdrs.find("Content-Length:");
				if (cl != std::string::npos) {
					content_len = static_cast<size_t>(
						std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
				}
			}
		}
		if (header_end != std::string::npos && req.size() >= header_end + 4u + content_len)
			break;
	}
	return req;
}

} /* namespace detail */

inline uint16_t f32_to_f16_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	const uint32_t sign = (u >> 16) & 0x8000u;
	const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
	const uint32_t mant = (u >> 13) & 0x03FFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

inline uint16_t f32_to_bf16_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline std::vector<uint8_t> encode_f32(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(float));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

inline std::vector<uint8_t> encode_f16(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		const uint16_t h = f32_to_f16_bits(vals[i]);
		out[2u * i] = static_cast<uint8_t>(h & 0xFFu);
		out[2u * i + 1u] = static_cast<uint8_t>((h >> 8) & 0xFFu);
	}
	return out;
}

inline std::vector<uint8_t> encode_bf16(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		const uint16_t h = f32_to_bf16_bits(vals[i]);
		out[2u * i] = static_cast<uint8_t>(h & 0xFFu);
		out[2u * i + 1u] = static_cast<uint8_t>((h >> 8) & 0xFFu);
	}
	return out;
}

inline void add_f32_st(std::vector<SfTensor> &list, std::string name, std::vector<uint64_t> shape,
                       const std::vector<float> &vals)
{
	list.push_back(SfTensor{std::move(name), "F32", std::move(shape), encode_f32(vals)});
}

inline void add_bf16_st(std::vector<SfTensor> &list, std::string name, std::vector<uint64_t> shape,
                        const std::vector<float> &vals)
{
	list.push_back(SfTensor{std::move(name), "BF16", std::move(shape), encode_bf16(vals)});
}

inline OffsetMap write_safetensors_file(const std::filesystem::path &path,
                                        const std::vector<SfTensor> &tensors,
                                        bool *ok_out = nullptr)
{
	OffsetMap offsets;
	if (!path.parent_path().empty()) {
		std::error_code ec;
		std::filesystem::create_directories(path.parent_path(), ec);
	}

	std::ostringstream hdr;
	hdr << '{';
	size_t off = 0u;
	for (size_t i = 0u; i < tensors.size(); i++) {
		const SfTensor &t = tensors[i];
		offsets[t.name] = off;
		if (i > 0u)
			hdr << ',';
		hdr << '"';
		detail::append_json_escaped(hdr, t.name);
		hdr << "\":{\"dtype\":\"";
		detail::append_json_escaped(hdr, t.dtype);
		hdr << "\",\"shape\":[";
		for (size_t j = 0u; j < t.shape.size(); j++) {
			if (j > 0u)
				hdr << ',';
			hdr << t.shape[j];
		}
		hdr << "],\"data_offsets\":[" << off << ',' << (off + t.bytes.size()) << "]}";
		off += t.bytes.size();
	}
	hdr << '}';

	std::string hstr = hdr.str();
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');

	const uint64_t hlen = static_cast<uint64_t>(hstr.size());
	std::ofstream f(path, std::ios::binary | std::ios::trunc);
	if (f) {
		f.write(reinterpret_cast<const char *>(&hlen), 8);
		f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
		for (const SfTensor &t : tensors) {
			if (!t.bytes.empty()) {
				f.write(reinterpret_cast<const char *>(t.bytes.data()),
				        static_cast<std::streamsize>(t.bytes.size()));
			}
		}
	}
	if (ok_out)
		*ok_out = static_cast<bool>(f);
	return offsets;
}

inline void write_multishard_checkpoint(const std::filesystem::path &dir,
                                        const std::vector<SfTensor> &all_tensors)
{
	std::vector<SfTensor> shard0;
	std::vector<SfTensor> shard1;
	for (size_t i = 0u; i < all_tensors.size(); i++) {
		if ((i & 1u) == 0u)
			shard0.push_back(all_tensors[i]);
		else
			shard1.push_back(all_tensors[i]);
	}
	if (shard1.empty()) {
		(void)write_safetensors_file(dir / "model.safetensors", shard0);
		return;
	}
	const std::string f0 = "model-00001-of-00002.safetensors";
	const std::string f1 = "model-00002-of-00002.safetensors";
	(void)write_safetensors_file(dir / f0, shard0);
	(void)write_safetensors_file(dir / f1, shard1);

	std::ostringstream idx;
	idx << "{\"weight_map\":{";
	bool first = true;
	auto emit_shard = [&](const std::vector<SfTensor> &shard, std::string_view fname) {
		for (const SfTensor &t : shard) {
			if (!first)
				idx << ',';
			first = false;
			idx << '"';
			detail::append_json_escaped(idx, t.name);
			idx << "\":\"";
			detail::append_json_escaped(idx, fname);
			idx << '"';
		}
	};
	emit_shard(shard0, f0);
	emit_shard(shard1, f1);
	idx << "}}";
	(void)write_text_file(dir / "model.safetensors.index.json", idx.str());
}

/* -------------------------------------------------------------------------- */
/* Deterministic Fills & Numeric Tolerances                                   */
/* -------------------------------------------------------------------------- */

inline std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.14f)
{
	std::vector<float> out(n);
	uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) << 17);
	for (size_t i = 0u; i < n; i++) {
		st ^= st >> 12;
		st ^= st << 25;
		st ^= st >> 27;
		const uint64_t r = st * 2685821657736338717ULL;
		const float u = static_cast<float>((r >> 40) & 0xFFFFFFu) / 16777216.0f;
		out[i] = (u * 2.0f - 1.0f) * scale;
	}
	return out;
}

inline std::vector<float> det_pos_weights(size_t n, uint32_t seed, float lo = 0.7f, float hi = 1.3f)
{
	std::vector<float> v = det_weights(n, seed, 1.0f);
	for (float &x : v)
		x = lo + (x * 0.5f + 0.5f) * (hi - lo);
	return v;
}

inline std::vector<float> make_signal(size_t n, uint32_t seed)
{
	std::vector<float> v(n);
	uint32_t s = seed;
	for (size_t i = 0u; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		const float u = static_cast<float>(static_cast<int32_t>(s)) / 2147483648.0f;
		v[i] = 0.85f * u + 0.15f * std::sin(static_cast<float>(i) * 0.13f);
	}
	return v;
}

inline float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

inline float cosine_similarity(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 0.0f;
	double dot = 0.0;
	double na = 0.0;
	double nb = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		const double av = static_cast<double>(a[i]);
		const double bv = static_cast<double>(b[i]);
		dot += av * bv;
		na += av * av;
		nb += bv * bv;
	}
	if (na == 0.0 || nb == 0.0)
		return 0.0f;
	return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

inline double compute_rmse(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.empty() || a.size() != b.size())
		return 1e9;
	double sum = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
		sum += d * d;
	}
	return std::sqrt(sum / static_cast<double>(a.size()));
}

inline double compute_max_abs(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9;
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
		if (d > m)
			m = d;
	}
	return m;
}

/* -------------------------------------------------------------------------- */
/* Loopback HTTP Helpers                                                      */
/* -------------------------------------------------------------------------- */

inline void send_all(int fd, std::string_view data)
{
	size_t off = 0u;
	while (off < data.size()) {
		const ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}
}

inline void send_http(int fd, int status, std::string_view ctype, std::string_view body)
{
	std::string hdr = "HTTP/1.1 " + std::to_string(status) +
	                  " OK\r\nContent-Type: " + std::string(ctype) +
	                  "\r\nContent-Length: " + std::to_string(body.size()) +
	                  "\r\nConnection: close\r\n\r\n";
	hdr.append(body);
	send_all(fd, hdr);
}

struct UnixTag {
};

struct MockTcpServer {
	int listen_fd = -1;
	uint16_t port = 0u;
	std::string sock_dir;  /* AF_UNIX only */
	std::string sock_path; /* AF_UNIX only */
	std::atomic<bool> stop{false};
	std::thread worker;
	std::function<void(int, const std::string &)> handler;

	/* AF_UNIX variant listening on <tmpdir>/s.sock. */
	MockTcpServer(UnixTag, std::function<void(int, const std::string &)> h)
	    : handler(std::move(h))
	{
		char tmpl[] = "/tmp/cndr_hc_XXXXXX";
		const char *dir = ::mkdtemp(tmpl);
		assert(dir != nullptr);
		sock_dir = dir;
		sock_path = sock_dir + "/s.sock";
		listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
		assert(listen_fd >= 0);
		struct sockaddr_un addr = {};
		addr.sun_family = AF_UNIX;
		assert(sock_path.size() < sizeof(addr.sun_path));
		std::strcpy(addr.sun_path, sock_path.c_str());
		assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
		              sizeof(addr)) == 0);
		assert(::listen(listen_fd, 4) == 0);
		start_worker();
	}

	explicit MockTcpServer(std::function<void(int, const std::string &)> h)
	    : handler(std::move(h))
	{
		listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(listen_fd >= 0);
		int one = 1;
		(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port = htons(0);
		assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
		              sizeof(addr)) == 0);
		socklen_t len = sizeof(addr);
		assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &len) ==
		       0);
		port = ntohs(addr.sin_port);
		assert(::listen(listen_fd, 4) == 0);
		start_worker();
	}

	MockTcpServer(const MockTcpServer &) = delete;
	MockTcpServer &operator=(const MockTcpServer &) = delete;
	MockTcpServer(MockTcpServer &&) = delete;
	MockTcpServer &operator=(MockTcpServer &&) = delete;

	void start_worker()
	{
		worker = std::thread([this]() {
			while (!stop.load(std::memory_order_acquire)) {
				struct pollfd pfd{listen_fd, POLLIN, 0};
				const int prc = ::poll(&pfd, 1, 20);
				if (prc < 0 && errno == EINTR)
					continue;
				if (prc <= 0 || (pfd.revents & POLLIN) == 0)
					continue;
				const int cfd = ::accept(listen_fd, nullptr, nullptr);
				if (cfd < 0) {
					if (errno == EINTR)
						continue;
					break;
				}
				const std::string req = detail::recv_http_request(cfd);
				handler(cfd, req);
				::close(cfd);
				break;
			}
		});
	}

	~MockTcpServer()
	{
		stop.store(true, std::memory_order_release);
		if (worker.joinable())
			worker.join();
		if (listen_fd >= 0) {
			::shutdown(listen_fd, SHUT_RDWR);
			::close(listen_fd);
			listen_fd = -1;
		}
		if (!sock_path.empty()) {
			(void)::unlink(sock_path.c_str());
			(void)::rmdir(sock_dir.c_str());
		}
	}

	std::string url(std::string_view path) const
	{
		return "http://127.0.0.1:" + std::to_string(port) + std::string(path);
	}

	/* Raw "http+unix://<pct-encoded-path>" form. */
	std::string encoded_unix_base() const
	{
		std::string enc;
		static const char kHex[] = "0123456789ABCDEF";
		for (unsigned char c : sock_path) {
			const bool unreserved = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
			                        (c >= 'a' && c <= 'z') || c == '-' || c == '.' ||
			                        c == '_' || c == '~';
			if (unreserved) {
				enc.push_back(static_cast<char>(c));
			} else {
				enc.push_back('%');
				enc.push_back(kHex[c >> 4]);
				enc.push_back(kHex[c & 0xf]);
			}
		}
		return "http+unix://" + enc;
	}
};

struct MultiConnMockServer {
	int listen_fd = -1;
	uint16_t port = 0u;
	std::atomic<bool> stop{false};
	std::thread accept_thread;
	std::function<void(int, const std::string &)> handler;

	explicit MultiConnMockServer(std::function<void(int, const std::string &)> h)
	    : handler(std::move(h))
	{
		listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(listen_fd >= 0);
		int one = 1;
		(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port = htons(0);
		assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
		              sizeof(addr)) == 0);
		socklen_t len = sizeof(addr);
		assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &len) ==
		       0);
		port = ntohs(addr.sin_port);
		assert(::listen(listen_fd, 16) == 0);

		accept_thread = std::thread([this]() {
			std::vector<std::thread> conns;
			while (!stop.load(std::memory_order_acquire)) {
				struct pollfd pfd{listen_fd, POLLIN, 0};
				const int prc = ::poll(&pfd, 1, 20);
				if (prc < 0 && errno == EINTR)
					continue;
				if (prc <= 0 || (pfd.revents & POLLIN) == 0)
					continue;
				const int cfd = ::accept(listen_fd, nullptr, nullptr);
				if (cfd < 0) {
					if (errno == EINTR)
						continue;
					break;
				}
				conns.emplace_back([this, cfd]() {
					const std::string req = detail::recv_http_request(cfd);
					handler(cfd, req);
					::close(cfd);
				});
			}
			for (auto &t : conns)
				t.join();
		});
	}

	MultiConnMockServer(const MultiConnMockServer &) = delete;
	MultiConnMockServer &operator=(const MultiConnMockServer &) = delete;
	MultiConnMockServer(MultiConnMockServer &&) = delete;
	MultiConnMockServer &operator=(MultiConnMockServer &&) = delete;

	~MultiConnMockServer()
	{
		stop.store(true, std::memory_order_release);
		if (accept_thread.joinable())
			accept_thread.join();
		if (listen_fd >= 0) {
			::shutdown(listen_fd, SHUT_RDWR);
			::close(listen_fd);
			listen_fd = -1;
		}
	}

	std::string base_url() const
	{
		return "http://127.0.0.1:" + std::to_string(port);
	}
};

struct HttpReply {
	int status = 0;
	std::string body;
	std::string raw;
};

inline HttpReply http_request(uint16_t port, std::string_view method, std::string_view path,
                              std::string_view body = "")
{
	HttpReply rep;
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return rep;
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return rep;
	}
	std::string req = std::string(method) + " " + std::string(path) +
	                  " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
	if (!body.empty()) {
		req += "Content-Type: application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n";
	}
	req += "\r\n";
	req.append(body);
	send_all(fd, req);

	char buf[4096];
	for (;;) {
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n > 0)
			rep.raw.append(buf, static_cast<size_t>(n));
		else if (n < 0 && errno == EINTR)
			continue;
		else
			break;
	}
	::close(fd);

	const size_t sp1 = rep.raw.find(' ');
	if (sp1 != std::string::npos)
		rep.status = std::atoi(rep.raw.c_str() + sp1 + 1u);
	const size_t hdr_end = rep.raw.find("\r\n\r\n");
	if (hdr_end != std::string::npos)
		rep.body = rep.raw.substr(hdr_end + 4u);
	return rep;
}

inline bool wait_server_ready(uint16_t port, int timeout_ms = 3000)
{
	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	for (;;) {
		const HttpReply r = http_request(port, "GET", "/health");
		if (r.status == 200)
			return true;
		if (std::chrono::steady_clock::now() >= deadline)
			return false;
		std::this_thread::sleep_for(std::chrono::milliseconds(15));
	}
}

} /* namespace cinder::test_fixtures */

#endif /* CINDER_TESTS_TEST_FIXTURES_H */
