/*
 * Cinder: base/net_socket/internal/net_socket_internal.h
 *
 * Internal POSIX and string helpers shared across net_socket_listen.cpp
 * and net_socket_client.cpp.
 */
#ifndef CINDER_BASE_NET_SOCKET_INTERNAL_H
#define CINDER_BASE_NET_SOCKET_INTERNAL_H

#include "base/net_socket.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <sys/un.h>

namespace cinder::net_detail
{

inline constexpr size_t kSunPathCap = sizeof(sockaddr_un::sun_path);

void set_err(std::string *err, std::string msg);
std::string errno_text(int e);
bool is_ctl_or_space(unsigned char c);
bool has_ctl_or_space(std::string_view s);
char lower_ascii(char c);
bool iequals(std::string_view a, std::string_view b);
bool istarts_with(std::string_view s, std::string_view prefix);
std::string_view trim_ws(std::string_view s);
std::string_view strip_brackets(std::string_view h);
bool host_is_loopback(std::string_view h);
bool fill_sockaddr_un(const std::string &path, sockaddr_un &sa);
int set_cloexec(int fd);
int set_nonblocking(int fd, bool on);
bool validate_unix_path_len(const std::string &path, std::string *err);

} /* namespace cinder::net_detail */

#endif /* CINDER_BASE_NET_SOCKET_INTERNAL_H */
