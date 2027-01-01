/*
 * Cinder: base/log/internal/log_internal.h
 *
 * Internal helpers and sink factory shared across the split log TUs.
 */
#ifndef CINDER_BASE_LOG_INTERNAL_H
#define CINDER_BASE_LOG_INTERNAL_H

#include "base/log.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace cinder::log::detail
{

bool ascii_iequals(std::string_view a, std::string_view b);
bool ascii_icontains(std::string_view haystack, std::string_view needle);
const char *level_upper_name(LogLevel lvl);
void append_escaped_single_line(std::string &out, std::string_view s);
bool needs_quoted_value(std::string_view s);
bool write_all_fd(int fd, std::string_view data);

std::shared_ptr<LogSink> open_rotating_file_sink(const std::string &path, uint32_t max_file_mb,
                                                 uint32_t max_backups, LogFormat fmt,
                                                 std::string *err, int *rc_out = nullptr);
void write_os_log_metadata(const LogRecord &rec);
void sanitize_record_secrets(LogRecord &rec);

} /* namespace cinder::log::detail */

#endif /* CINDER_BASE_LOG_INTERNAL_H */
