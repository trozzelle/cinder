/*
 * Cinder: base/http_transport/http_security.cpp
 *
 * Constant-time bearer auth, explicit CORS evaluation, loopback /
 * DNS-rebinding guards, and unified media body-limit calculation.
 */

#include "base/http_transport.h"

#include "base/http_transport/internal/http_transport_internal.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <netinet/in.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unordered_map>
#include <utility>

namespace cinder::http
{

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
		const std::string_view v(ait->second);
		const size_t sp = v.find_first_of(" \t");
		if (sp == std::string_view::npos)
			return false;
		if (detail::lower_ascii(v.substr(0u, sp)) != "bearer")
			return false;
		const size_t tok_start = v.find_first_not_of(" \t", sp);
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

int parse_cors_origin_config(std::string_view raw, CorsOriginConfig &out, std::string *err)
{
	out = CorsOriginConfig{};
	const std::string_view trimmed = detail::trim_ows(raw);
	if (trimmed.empty())
		return 0;
	if (trimmed == "*") {
		out.wildcard = true;
		return 0;
	}
	size_t pos = 0u;
	while (pos <= trimmed.size()) {
		const size_t comma = trimmed.find(',', pos);
		const std::string_view tok = detail::trim_ows(
			comma == std::string_view::npos ? trimmed.substr(pos)
							: trimmed.substr(pos, comma - pos));
		if (!is_valid_http_origin_literal(tok)) {
			detail::set_err(err, "invalid --cors-origin entry '" + std::string(tok) +
			                             "' (expected '*' or comma-separated "
			                             "http(s)://<host>[:port] origins)");
			out = CorsOriginConfig{};
			return -EINVAL;
		}
		out.allowed.emplace_back(tok);
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	return 0;
}

void evaluate_cors_policy(const std::unordered_map<std::string, std::string> &headers,
                          const CorsOriginConfig &cfg, bool allow_scope_hdr, bool is_preflight,
                          HttpReplyContext &policy_out, bool &origin_rejected_out)
{
	std::string preserved_req_id = std::move(policy_out.request_id);
	policy_out = HttpReplyContext{};
	policy_out.request_id = std::move(preserved_req_id);
	origin_rejected_out = false;

	auto oit = headers.find("origin");
	if (oit == headers.end()) {
		if (cfg.wildcard) {
			policy_out.allow_origin = "*";
			policy_out.is_preflight = is_preflight;
		}
		return;
	}

	const std::string &req_origin = oit->second;
	if (has_bare_cr_or_lf(req_origin)) {
		origin_rejected_out = true;
		return;
	}
	const bool loopback_origin = is_loopback_origin(req_origin);
	if (cfg.wildcard) {
		policy_out.allow_origin = "*";
		policy_out.allow_scope_hdr = allow_scope_hdr && loopback_origin;
		policy_out.is_preflight = is_preflight;
		return;
	}
	if (!cfg.allowed.empty()) {
		for (const auto &allowed : cfg.allowed) {
			if (allowed == req_origin) {
				policy_out.allow_origin = req_origin;
				policy_out.vary = true;
				policy_out.allow_scope_hdr = allow_scope_hdr && loopback_origin;
				policy_out.is_preflight = is_preflight;
				return;
			}
		}
		origin_rejected_out = true;
		return;
	}
	if (loopback_origin) {
		policy_out.allow_origin = req_origin;
		policy_out.vary = true;
		policy_out.allow_scope_hdr = allow_scope_hdr;
		policy_out.is_preflight = is_preflight;
		return;
	}
	origin_rejected_out = true;
}

bool is_loopback_peer_addr(const struct sockaddr *sa, socklen_t len)
{
	if (!sa)
		return false;
	if (sa->sa_family == AF_UNIX)
		return true;
	if (sa->sa_family == AF_INET) {
		if (len < sizeof(struct sockaddr_in))
			return false;
		const auto *sin = reinterpret_cast<const struct sockaddr_in *>(sa);
		const uint32_t addr = ntohl(sin->sin_addr.s_addr);
		return (addr >> 24) == 127u;
	}
	if (sa->sa_family == AF_INET6) {
		if (len < sizeof(struct sockaddr_in6))
			return false;
		const auto *sin6 = reinterpret_cast<const struct sockaddr_in6 *>(sa);
		if (IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr))
			return true;
		if (IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
			uint32_t v4 = 0u;
			std::memcpy(&v4, &sin6->sin6_addr.s6_addr[12], sizeof(v4));
			return (ntohl(v4) >> 24) == 127u;
		}
		return false;
	}
	return false;
}

bool is_loopback_peer(int fd)
{
	struct sockaddr_storage ss{};
	socklen_t slen = sizeof(ss);
	if (::getpeername(fd, reinterpret_cast<struct sockaddr *>(&ss), &slen) != 0)
		return false;
	return is_loopback_peer_addr(reinterpret_cast<const struct sockaddr *>(&ss), slen);
}

bool is_loopback_host_header(std::string_view host)
{
	if (host.empty() || detail::has_ctl_or_ws(host))
		return false;
	if (host.find('@') != std::string_view::npos || host.find('/') != std::string_view::npos ||
	    host.find('?') != std::string_view::npos || host.find('#') != std::string_view::npos)
		return false;

	if (host.front() == '[') {
		const size_t rb = host.find(']');
		if (rb == std::string_view::npos || rb <= 1u)
			return false;
		const std::string_view ip6 = host.substr(1u, rb - 1u);
		if (ip6.find(':') == std::string_view::npos)
			return false;
		if (rb + 1u < host.size()) {
			if (host[rb + 1u] != ':' ||
			    !detail::is_valid_port_str(host.substr(rb + 2u)))
				return false;
		}
		return cinder::is_loopback_host_address(ip6);
	}

	std::string_view hpart = host;
	const size_t colon = host.find(':');
	if (colon != std::string_view::npos) {
		if (host.find(':', colon + 1u) != std::string_view::npos)
			return false;
		hpart = host.substr(0u, colon);
		if (!detail::is_valid_port_str(host.substr(colon + 1u)))
			return false;
	}
	if (hpart.empty())
		return false;
	return cinder::is_loopback_host_address(hpart);
}

bool is_loopback_origin(std::string_view origin)
{
	if (origin.empty() || detail::has_ctl_or_ws(origin))
		return false;
	const size_t sep = origin.find("://");
	if (sep == std::string_view::npos)
		return false;
	const std::string scheme = detail::lower_ascii(origin.substr(0u, sep));
	if (scheme != "http" && scheme != "https")
		return false;
	return is_loopback_host_header(origin.substr(sep + 3u));
}

bool is_cross_site_fetch(const std::unordered_map<std::string, std::string> &headers)
{
	auto it = headers.find("sec-fetch-site");
	if (it == headers.end())
		return false;
	return detail::lower_ascii(detail::trim_ows(it->second)) == "cross-site";
}

bool validate_loopback_request_headers(const std::unordered_map<std::string, std::string> &headers,
                                       std::string *err_out, std::string *allowed_origin_out)
{
	if (allowed_origin_out)
		allowed_origin_out->clear();
	if (auto hit = headers.find("host"); hit != headers.end()) {
		if (!is_loopback_host_header(hit->second)) {
			detail::set_err(err_out, "loopback API requires a loopback Host header");
			return false;
		}
	}
	if (is_cross_site_fetch(headers)) {
		detail::set_err(err_out, "loopback API rejects cross-site browser requests");
		return false;
	}
	if (auto oit = headers.find("origin"); oit != headers.end()) {
		if (!is_loopback_origin(oit->second)) {
			detail::set_err(err_out, "loopback API rejects non-loopback Origin");
			return false;
		}
		if (allowed_origin_out)
			*allowed_origin_out = oit->second;
	}
	return true;
}

size_t compute_max_media_http_body_bytes(size_t floor_bytes, size_t max_video_bytes,
                                         size_t max_audio_bytes, bool has_vision, bool has_audio)
{
	uint64_t cap = static_cast<uint64_t>(floor_bytes);
	if (has_vision) {
		const uint64_t v = static_cast<uint64_t>(max_video_bytes);
		const uint64_t q = (v / 3u) + ((v % 3u) ? 1ull : 0ull);
		const uint64_t b64 = q * 4ull + 4ull * 1024ull * 1024ull;
		cap = std::max(cap, b64);
	}
	if (has_audio) {
		const uint64_t audio_cap =
			static_cast<uint64_t>(max_audio_bytes) + 8ull * 1024ull * 1024ull;
		cap = std::max(cap, audio_cap);
	}
	if (cap > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return std::numeric_limits<size_t>::max();
	return static_cast<size_t>(cap);
}

} /* namespace cinder::http */
