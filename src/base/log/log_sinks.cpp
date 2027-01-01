/*
 * Cinder: base/log/log_sinks.cpp
 *
 * 0600 O_NOFOLLOW size-rotated file sink and macOS <os/log.h> metadata sink.
 */

#include "base/log.h"

#include "base/json.h"
#include "base/log/internal/log_internal.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#ifdef __APPLE__
#include <os/log.h>
#endif

namespace cinder::log
{

namespace
{

class RotatingFileSink final : public LogSink
{
public:
	RotatingFileSink(std::string path, uint32_t max_file_mb, uint32_t max_backups,
	                 LogFormat fmt)
	    : path_(std::move(path)), max_file_mb_(max_file_mb), max_backups_(max_backups),
	      fmt_(fmt)
	{
	}

	~RotatingFileSink() override
	{
		close_fd();
	}

	int open_initial(std::string *err)
	{
		if (path_.empty()) {
			if (err)
				*err = "log file path must not be empty";
			return -EINVAL;
		}

		const size_t slash = path_.rfind('/');
		const std::string parent = (slash == std::string::npos) ? "."
		                           : (slash == 0u)              ? "/"
		                                                        : path_.substr(0u, slash);
		struct stat pst{};
		if (::stat(parent.c_str(), &pst) != 0) {
			const int rc = -errno;
			if (err) {
				*err = "log file parent directory '" + parent +
				       "' check failed: " + std::strerror(errno);
			}
			return rc != 0 ? rc : -ENOENT;
		}
		if (!S_ISDIR(pst.st_mode)) {
			if (err)
				*err = "log file parent '" + parent + "' is not a directory";
			return -ENOTDIR;
		}

		return open_fd(false, err);
	}

	void write(const LogRecord &rec, std::string_view text_line,
	           std::string_view json_line) override
	{
		if (fd_ < 0)
			return;
		const std::string_view line = (fmt_ == LogFormat::Json) ? json_line : text_line;
		const size_t need = line.size() + 1u;
		const size_t max_bytes = static_cast<size_t>(max_file_mb_) * 1024u * 1024u;

		if (max_bytes > 0u && current_bytes_ > 0u && current_bytes_ + need > max_bytes)
			rotate();

		if (fd_ < 0)
			return;

		std::string buf;
		buf.reserve(need);
		buf.append(line);
		buf.push_back('\n');
		if (detail::write_all_fd(fd_, buf))
			current_bytes_ += buf.size();

		if (rec.level == LogLevel::Error || rec.level == LogLevel::Warn)
			(void)::fsync(fd_);
	}

	void flush() override
	{
		if (fd_ >= 0)
			(void)::fsync(fd_);
	}

private:
	int open_fd(bool truncate, std::string *err)
	{
		int flags = O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC;
		flags |= truncate ? O_TRUNC : O_APPEND;
		const int fd = ::open(path_.c_str(), flags, 0600);
		if (fd < 0) {
			const int rc = -errno;
			if (err) {
				*err = "failed to open log file '" + path_ +
				       "': " + std::strerror(errno);
			}
			return rc != 0 ? rc : -EIO;
		}

		struct stat st{};
		if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
			const int rc = (::fstat(fd, &st) != 0) ? -errno : -EINVAL;
			::close(fd);
			if (err)
				*err = "log file '" + path_ + "' is not a regular file";
			return rc != 0 ? rc : -EINVAL;
		}

		if ((st.st_mode & 0777) != 0600)
			(void)::fchmod(fd, 0600);

		fd_ = fd;
		current_bytes_ = truncate ? 0u : static_cast<size_t>(st.st_size);
		return 0;
	}

	void close_fd()
	{
		if (fd_ >= 0) {
			::close(fd_);
			fd_ = -1;
		}
	}

	void rotate()
	{
		close_fd();
		if (max_backups_ > 0u) {
			const std::string oldest = path_ + "." + std::to_string(max_backups_);
			(void)::unlink(oldest.c_str());
			for (uint32_t i = max_backups_; i > 1u; --i) {
				const std::string src = path_ + "." + std::to_string(i - 1u);
				const std::string dst = path_ + "." + std::to_string(i);
				(void)::rename(src.c_str(), dst.c_str());
			}
			const std::string dst1 = path_ + ".1";
			const bool moved = (::rename(path_.c_str(), dst1.c_str()) == 0);
			(void)open_fd(/*truncate=*/!moved, nullptr);
		} else {
			(void)open_fd(true, nullptr);
		}
	}

	std::string path_;
	uint32_t max_file_mb_ = 50u;
	uint32_t max_backups_ = 3u;
	LogFormat fmt_ = LogFormat::Text;
	int fd_ = -1;
	size_t current_bytes_ = 0u;
};

#ifdef __APPLE__
os_log_t get_os_log_handle(std::string_view component)
{
	/* Protected by caller holding g_sink_mu. Bounded to 64 categories + "other". */
	static std::unordered_map<std::string, os_log_t> *handles =
		new std::unordered_map<std::string, os_log_t>();

	const std::string key = component.empty() ? std::string("other") : std::string(component);
	auto it = handles->find(key);
	if (it != handles->end())
		return it->second;

	if (handles->size() >= 64u) {
		auto other_it = handles->find("other");
		if (other_it != handles->end())
			return other_it->second;
		os_log_t h = os_log_create("dev.cinder.engine", "other");
		(*handles)["other"] = h;
		return h;
	}

	os_log_t h = os_log_create("dev.cinder.engine", key.c_str());
	(*handles)[key] = h;
	return h;
}
#endif /* __APPLE__ */

} /* namespace */

namespace detail
{

bool write_all_fd(int fd, std::string_view data)
{
	size_t off = 0u;
	while (off < data.size()) {
		const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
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

std::shared_ptr<LogSink> open_rotating_file_sink(const std::string &path, uint32_t max_file_mb,
                                                 uint32_t max_backups, LogFormat fmt,
                                                 std::string *err, int *rc_out)
{
	auto sink = std::make_shared<RotatingFileSink>(path, max_file_mb, max_backups, fmt);
	const int rc = sink->open_initial(err);
	if (rc_out)
		*rc_out = rc;
	if (rc != 0)
		return nullptr;
	return sink;
}

void write_os_log_metadata(const LogRecord &rec)
{
#ifdef __APPLE__
	os_log_t handle = get_os_log_handle(rec.component);
	if (!handle)
		return;

	os_log_type_t type = OS_LOG_TYPE_INFO;
	switch (rec.level) {
	case LogLevel::Error:
		type = OS_LOG_TYPE_ERROR;
		break;
	case LogLevel::Warn:
		type = OS_LOG_TYPE_DEFAULT;
		break;
	case LogLevel::Info:
		type = OS_LOG_TYPE_INFO;
		break;
	case LogLevel::Debug:
		type = OS_LOG_TYPE_DEBUG;
		break;
	}

	/* Metadata only: NEVER write rec.input_payload or rec.output_payload to os_log. */
	std::string summary;
	summary.reserve(rec.message.size() + 64u);
	append_escaped_single_line(summary, rec.message);
	if (!rec.request_id.empty()) {
		summary.append(" request_id=");
		summary.append(rec.request_id);
	}
	if (!rec.model.empty()) {
		summary.append(" model=");
		summary.append(rec.model);
	}
	for (const LogField &f : rec.fields) {
		summary.push_back(' ');
		summary.append(f.key);
		summary.push_back('=');
		switch (f.kind) {
		case LogField::Kind::String:
			if (needs_quoted_value(f.str_val))
				json_append_escaped(summary, f.str_val);
			else
				summary.append(f.str_val);
			break;
		case LogField::Kind::Int:
			summary.append(std::to_string(f.int_val));
			break;
		case LogField::Kind::Double: {
			char buf[48];
			std::snprintf(buf, sizeof(buf), "%.9g", f.double_val);
			summary.append(buf);
			break;
		}
		case LogField::Kind::Bool:
			summary.append(f.bool_val ? "true" : "false");
			break;
		}
	}

	os_log_with_type(handle, type, "%{public}s", summary.c_str());
#else
	(void)rec;
#endif /* __APPLE__ */
}

} /* namespace detail */

} /* namespace cinder::log */
