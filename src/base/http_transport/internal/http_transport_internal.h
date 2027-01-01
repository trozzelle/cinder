/*
 * Cinder: base/http_transport/internal/http_transport_internal.h
 *
 * Internal helpers shared across the split http_transport translation units.
 */
#ifndef CINDER_BASE_HTTP_TRANSPORT_INTERNAL_H
#define CINDER_BASE_HTTP_TRANSPORT_INTERNAL_H

#include "base/http_transport.h"

#include <chrono>
#include <csignal>
#include <cstddef>
#include <string>
#include <string_view>
#include <sys/types.h>

namespace cinder::http::detail
{

inline constexpr int kPollSliceMs = 50;

using Clock = std::chrono::steady_clock;

void set_err(std::string *err, std::string msg);
char lower_ascii_char(char c);
std::string lower_ascii(std::string_view s);
std::string_view trim_ows(std::string_view s);
std::string_view trim_trailing_ows(std::string_view s);
bool has_ctl_except_htab(std::string_view s);
bool has_ctl_or_ws(std::string_view s);
bool is_rfc9110_tchar(unsigned char c);
bool is_valid_port_str(std::string_view port_sv);
bool parse_strict_size_t_dec(std::string_view s, size_t &out, bool &overflowed);
bool parse_strict_size_t_hex(std::string_view s, size_t &out, bool &overflowed);
std::string peek_request_path(std::string_view received);
bool has_bare_line_ending_in_prefix(std::string_view buf, size_t limit);
bool header_has_connection_token(std::string_view val, std::string_view token_lower);

int poll_fd_io(int fd, short events, bool has_deadline, Clock::time_point deadline,
               const volatile sig_atomic_t *cancel_flag, std::string *err);
ssize_t recv_with_timeout(int fd, char *dst, size_t cap, bool has_deadline,
                          Clock::time_point deadline, const volatile sig_atomic_t *cancel_flag,
                          int *err_out, std::string *err);

std::string format_cors_reply_headers(const HttpReplyContext &ctx);

} /* namespace cinder::http::detail */

#endif /* CINDER_BASE_HTTP_TRANSPORT_INTERNAL_H */
