/*
 * Cinder: engine/log.cpp
 *
 * Zero-GPU structured logging implementation: stderr (text/JSONL),
 * 0600 O_NOFOLLOW size-rotated file sink, macOS <os/log.h> metadata sink,
 * bounded ring buffer with condition_variable pub/sub, linear-time secret
 * redaction, and strict CLI > TOML > Environment > Defaults resolution.
 */
#include "base/log.h"

#include "base/json.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef __APPLE__
#include <os/log.h>
#endif

namespace cinder::log
{

namespace
{

constexpr std::string_view kLogPromptsWarning =
	"WARNING: --log-prompts is ENABLED \xe2\x80\x94 full prompt inputs are being recorded to "
	"logs. Disable when handling sensitive data.";
constexpr std::string_view kFullLoggingWarning =
	"WARNING: --full-logging is ENABLED \xe2\x80\x94 verbose debug logs plus UNTRUNCATED "
	"inputs and outputs are being recorded. Do not leave enabled in production or with "
	"sensitive data.";
constexpr std::string_view kRingTruncSuffix =
	"... [truncated in memory ring; full payload written to file/stderr]";

bool ascii_iequals(std::string_view a, std::string_view b)
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0; i < a.size(); ++i) {
		const unsigned char ca = static_cast<unsigned char>(a[i]);
		const unsigned char cb = static_cast<unsigned char>(b[i]);
		if (std::tolower(ca) != std::tolower(cb))
			return false;
	}
	return true;
}

bool ascii_icontains(std::string_view haystack, std::string_view needle)
{
	if (needle.empty())
		return true;
	if (haystack.size() < needle.size())
		return false;
	for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
		bool match = true;
		for (size_t j = 0; j < needle.size(); ++j) {
			const unsigned char ca = static_cast<unsigned char>(haystack[i + j]);
			const unsigned char cb = static_cast<unsigned char>(needle[j]);
			if (std::tolower(ca) != std::tolower(cb)) {
				match = false;
				break;
			}
		}
		if (match)
			return true;
	}
	return false;
}

bool parse_env_bool(const char *val, bool &out)
{
	if (!val || val[0] == '\0')
		return false;
	const std::string_view sv(val);
	if (sv == "1" || ascii_iequals(sv, "true") || ascii_iequals(sv, "yes") ||
	    ascii_iequals(sv, "on")) {
		out = true;
		return true;
	}
	if (sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "no") ||
	    ascii_iequals(sv, "off")) {
		out = false;
		return true;
	}
	return false;
}

bool parse_env_u32(const char *val, uint32_t min_v, uint32_t max_v, uint32_t &out)
{
	if (!val || val[0] == '\0')
		return false;
	char *end = nullptr;
	errno = 0;
	const unsigned long v = std::strtoul(val, &end, 10);
	if (errno != 0 || end == val || *end != '\0' || v < min_v || v > max_v)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

int64_t wall_now_ms()
{
	using namespace std::chrono;
	return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

const char *level_upper_name(LogLevel lvl)
{
	switch (lvl) {
	case LogLevel::Error:
		return "ERROR";
	case LogLevel::Warn:
		return "WARN";
	case LogLevel::Info:
		return "INFO";
	case LogLevel::Debug:
		return "DEBUG";
	}
	return "INFO";
}

void append_escaped_single_line(std::string &out, std::string_view s)
{
	for (unsigned char c : s) {
		switch (c) {
		case '\n':
			out.append("\\n");
			break;
		case '\r':
			out.append("\\r");
			break;
		case '\t':
			out.append("\\t");
			break;
		default:
			if (c < 0x20u || c == 0x7fu) {
				char buf[8];
				std::snprintf(buf, sizeof(buf), "\\x%02x",
				              static_cast<unsigned>(c));
				out.append(buf);
			} else {
				out.push_back(static_cast<char>(c));
			}
			break;
		}
	}
}

bool needs_quoted_value(std::string_view s)
{
	if (s.empty())
		return true;
	for (unsigned char c : s) {
		if (c <= 0x20u || c == '"' || c == '\\' || c == '=' || c == 0x7fu)
			return true;
	}
	return false;
}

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
		if (write_all_fd(fd_, buf))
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

void write_os_log_metadata(const LogRecord &rec)
{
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
}
#endif /* __APPLE__ */

size_t estimate_record_bytes(const LogRecord &r)
{
	size_t bytes = 128u + r.component.size() + r.message.size() + r.request_id.size() +
	               r.model.size() + r.input_payload.size() + r.output_payload.size();
	for (const LogField &f : r.fields)
		bytes += 64u + f.key.size() + f.str_val.size();
	return bytes;
}

bool match_filter(const LogRecord &r, const LogFilter &f)
{
	if (r.seq <= f.after_seq)
		return false;
	if (static_cast<uint8_t>(r.level) > static_cast<uint8_t>(f.min_level))
		return false;
	if (!f.component.empty() && r.component != f.component)
		return false;
	if (!f.model.empty() && r.model != f.model)
		return false;
	if (!f.query.empty()) {
		const bool hit = ascii_icontains(r.message, f.query) ||
		                 ascii_icontains(r.component, f.query) ||
		                 ascii_icontains(r.request_id, f.query) ||
		                 ascii_icontains(r.model, f.query);
		if (!hit)
			return false;
	}
	return true;
}

/* Global logger state */
std::atomic<uint8_t> g_effective_level{static_cast<uint8_t>(LogLevel::Info)};
std::atomic<bool> g_log_prompts{false};
std::atomic<bool> g_full_logging{false};

std::mutex g_sink_mu;
LogConfig g_cfg{};
LogLevel g_configured_level = LogLevel::Info;
bool g_configured_log_prompts = false;
std::unique_ptr<RotatingFileSink> g_file_sink;
std::vector<std::shared_ptr<LogSink>> g_extra_sinks;
uint64_t g_next_seq = 1u;

thread_local bool g_in_extra_sink = false;

struct ExtraSinkGuard {
	bool active = false;
	ExtraSinkGuard()
	{
		if (!g_in_extra_sink) {
			g_in_extra_sink = true;
			active = true;
		}
	}
	~ExtraSinkGuard()
	{
		if (active)
			g_in_extra_sink = false;
	}
	ExtraSinkGuard(const ExtraSinkGuard &) = delete;
	ExtraSinkGuard &operator=(const ExtraSinkGuard &) = delete;
};

std::mutex g_ring_mu;
std::condition_variable g_ring_cv;
std::deque<LogRecord> g_ring_entries;
size_t g_ring_bytes = 0u;
size_t g_ring_max_entries = 2000u;
size_t g_ring_max_bytes = 16u * 1024u * 1024u;
size_t g_ring_entry_cap = 2u * 1024u * 1024u;
uint64_t g_ring_latest_seq = 0u;
bool g_ring_shutdown = false;

bool is_sensitive_field_key(std::string_view key)
{
	static constexpr std::string_view kSensitiveKeys[] = {
		"authorization", "x-api-key", "proxy-authorization", "cookie",
		"api-key",       "api_key",   "x_api_key",
	};
	for (std::string_view k : kSensitiveKeys) {
		if (ascii_iequals(key, k))
			return true;
	}
	return false;
}

void sanitize_record_secrets(LogRecord &rec)
{
	rec.message = redact_secrets(rec.message);
	if (!rec.input_payload.empty())
		rec.input_payload = redact_secrets(rec.input_payload);
	if (!rec.output_payload.empty())
		rec.output_payload = redact_secrets(rec.output_payload);
	for (LogField &f : rec.fields) {
		if (f.kind == LogField::Kind::String && !f.str_val.empty()) {
			if (is_sensitive_field_key(f.key))
				f.str_val = "[REDACTED]";
			else
				f.str_val = redact_secrets(f.str_val);
		}
	}
}

std::string copy_capped_ring_payload(std::string_view src, size_t cap)
{
	if (cap == 0u || src.size() <= cap)
		return std::string(src);

	size_t keep = (cap > kRingTruncSuffix.size()) ? (cap - kRingTruncSuffix.size()) : 0u;
	while (keep > 0u && (static_cast<unsigned char>(src[keep]) & 0xC0u) == 0x80u)
		--keep;

	std::string out;
	if (keep > 0u) {
		out.reserve(keep + kRingTruncSuffix.size());
		out.append(src.substr(0u, keep));
		out.append(kRingTruncSuffix);
	} else {
		out.assign(kRingTruncSuffix.substr(0u, cap));
	}
	return out;
}

void push_ring_locked(const LogRecord &src)
{
	std::lock_guard<std::mutex> rlk(g_ring_mu);
	g_ring_latest_seq = std::max(g_ring_latest_seq, src.seq);

	if (g_ring_max_entries == 0u) {
		g_ring_entries.clear();
		g_ring_bytes = 0u;
	} else {
		LogRecord ring_rec;
		ring_rec.seq = src.seq;
		ring_rec.ts_ms = src.ts_ms;
		ring_rec.level = src.level;
		ring_rec.component = src.component;
		ring_rec.message = src.message;
		ring_rec.request_id = src.request_id;
		ring_rec.model = src.model;
		ring_rec.fields = src.fields;
		ring_rec.input_payload =
			copy_capped_ring_payload(src.input_payload, g_ring_entry_cap);
		ring_rec.output_payload =
			copy_capped_ring_payload(src.output_payload, g_ring_entry_cap);

		const size_t bytes = estimate_record_bytes(ring_rec);
		g_ring_entries.push_back(std::move(ring_rec));
		g_ring_bytes += bytes;

		while (g_ring_entries.size() > g_ring_max_entries ||
		       (g_ring_max_bytes > 0u && g_ring_bytes > g_ring_max_bytes &&
		        g_ring_entries.size() > 1u)) {
			const size_t front_bytes = estimate_record_bytes(g_ring_entries.front());
			g_ring_entries.pop_front();
			g_ring_bytes =
				(g_ring_bytes > front_bytes) ? (g_ring_bytes - front_bytes) : 0u;
		}
	}
	g_ring_cv.notify_all();
}

void emit_internal(LogRecord rec, bool bypass_level_filter)
{
	if (!bypass_level_filter && !should_log(rec.level))
		return;

	if (rec.ts_ms == 0)
		rec.ts_ms = wall_now_ms();
	if (rec.component.empty())
		rec.component = "engine";
	sanitize_record_secrets(rec);

	std::vector<std::shared_ptr<LogSink>> extras_copy;
	std::string text_line;
	std::string json_line;
	{
		std::lock_guard<std::mutex> lk(g_sink_mu);
		rec.seq = g_next_seq++;

		text_line = format_record_text(rec);
		json_line = format_record_json(rec);

		if (g_cfg.stderr_enabled) {
			const std::string_view line =
				(g_cfg.format == LogFormat::Json) ? json_line : text_line;
			std::fwrite(line.data(), 1u, line.size(), stderr);
			std::fputc('\n', stderr);
			if (rec.level == LogLevel::Error || rec.level == LogLevel::Warn)
				std::fflush(stderr);
		}

		if (g_file_sink)
			g_file_sink->write(rec, text_line, json_line);

#ifdef __APPLE__
		if (g_cfg.os_log)
			write_os_log_metadata(rec);
#endif

		if (!g_in_extra_sink)
			extras_copy = g_extra_sinks;
		push_ring_locked(rec);
	}

	if (!extras_copy.empty()) {
		ExtraSinkGuard guard;
		if (guard.active) {
			for (const std::shared_ptr<LogSink> &sink : extras_copy) {
				if (sink)
					sink->write(rec, text_line, json_line);
			}
		}
	}
}

void emit_verbose_banner_if_enabled(bool log_prompts, bool full_logging)
{
	if (full_logging) {
		LogRecord warn_rec;
		warn_rec.level = LogLevel::Warn;
		warn_rec.component = "log";
		warn_rec.message = std::string(kFullLoggingWarning);
		emit_internal(std::move(warn_rec), true);
	} else if (log_prompts) {
		LogRecord warn_rec;
		warn_rec.level = LogLevel::Warn;
		warn_rec.component = "log";
		warn_rec.message = std::string(kLogPromptsWarning);
		emit_internal(std::move(warn_rec), true);
	}
}

bool parse_iso8601_utc_ms(std::string_view ts, int64_t &out_ms)
{
	/* Expected: YYYY-MM-DDTHH:MM:SS.mmmZ (24 chars) */
	if (ts.size() != 24u || ts[4] != '-' || ts[7] != '-' || ts[10] != 'T' || ts[13] != ':' ||
	    ts[16] != ':' || ts[19] != '.' || ts[23] != 'Z') {
		return false;
	}
	auto parse_digits = [&](size_t pos, size_t len, int &val) -> bool {
		int v = 0;
		for (size_t i = 0; i < len; ++i) {
			const unsigned char c = static_cast<unsigned char>(ts[pos + i]);
			if (!std::isdigit(c))
				return false;
			v = v * 10 + (c - '0');
		}
		val = v;
		return true;
	};

	int year = 0, mon = 0, day = 0, hour = 0, min = 0, sec = 0, ms = 0;
	if (!parse_digits(0, 4, year) || !parse_digits(5, 2, mon) || !parse_digits(8, 2, day) ||
	    !parse_digits(11, 2, hour) || !parse_digits(14, 2, min) || !parse_digits(17, 2, sec) ||
	    !parse_digits(20, 3, ms)) {
		return false;
	}
	if (mon < 1 || mon > 12 || day < 1 || day > 31 || hour > 23 || min > 59 || sec > 60)
		return false;

	std::tm tm_utc{};
	tm_utc.tm_year = year - 1900;
	tm_utc.tm_mon = mon - 1;
	tm_utc.tm_mday = day;
	tm_utc.tm_hour = hour;
	tm_utc.tm_min = min;
	tm_utc.tm_sec = sec;
	tm_utc.tm_isdst = 0;

	const time_t epoch_sec = ::timegm(&tm_utc);
	if (epoch_sec == static_cast<time_t>(-1) && year != 1969)
		return false;

	out_ms = static_cast<int64_t>(epoch_sec) * 1000LL + static_cast<int64_t>(ms);
	return true;
}

bool is_ident_char(unsigned char c)
{
	return std::isalnum(c) != 0 || c == '_';
}

bool is_header_boundary_char(unsigned char c)
{
	return std::isalnum(c) != 0 || c == '_' || c == '-';
}

bool is_bearer_token_char(unsigned char c)
{
	if (c <= 0x20u || c == 0x7fu)
		return false;
	switch (c) {
	case '"':
	case '\'':
	case ',':
	case ';':
	case ')':
	case '}':
	case ']':
	case '\\':
		return false;
	default:
		return true;
	}
}

} /* namespace */

bool parse_log_level(std::string_view s, LogLevel &out)
{
	if (ascii_iequals(s, "error") || ascii_iequals(s, "err")) {
		out = LogLevel::Error;
		return true;
	}
	if (ascii_iequals(s, "warn") || ascii_iequals(s, "warning")) {
		out = LogLevel::Warn;
		return true;
	}
	if (ascii_iequals(s, "info")) {
		out = LogLevel::Info;
		return true;
	}
	if (ascii_iequals(s, "debug") || ascii_iequals(s, "dbg")) {
		out = LogLevel::Debug;
		return true;
	}
	return false;
}

const char *log_level_name(LogLevel lvl)
{
	switch (lvl) {
	case LogLevel::Error:
		return "error";
	case LogLevel::Warn:
		return "warn";
	case LogLevel::Info:
		return "info";
	case LogLevel::Debug:
		return "debug";
	}
	return "info";
}

bool parse_log_format(std::string_view s, LogFormat &out)
{
	if (ascii_iequals(s, "text")) {
		out = LogFormat::Text;
		return true;
	}
	if (ascii_iequals(s, "json")) {
		out = LogFormat::Json;
		return true;
	}
	return false;
}

const char *log_format_name(LogFormat fmt)
{
	switch (fmt) {
	case LogFormat::Text:
		return "text";
	case LogFormat::Json:
		return "json";
	}
	return "text";
}

LogField LogField::str(std::string k, std::string v)
{
	LogField f;
	f.key = std::move(k);
	f.str_val = std::move(v);
	f.kind = Kind::String;
	return f;
}

LogField LogField::i64(std::string k, int64_t v)
{
	LogField f;
	f.key = std::move(k);
	f.int_val = v;
	f.kind = Kind::Int;
	return f;
}

LogField LogField::f64(std::string k, double v)
{
	LogField f;
	f.key = std::move(k);
	f.double_val = v;
	f.kind = Kind::Double;
	return f;
}

LogField LogField::boolean(std::string k, bool v)
{
	LogField f;
	f.key = std::move(k);
	f.bool_val = v;
	f.kind = Kind::Bool;
	return f;
}

LogConfig resolve_log_config(const LogConfigOverrides &cli, const LogConfigOverrides &toml,
                             bool running_under_launchd)
{
	LogConfig cfg;
	cfg.os_log = running_under_launchd;

	/* Environment layer */
	if (const char *env_lvl = std::getenv("CINDER_LOG_LEVEL")) {
		LogLevel parsed{};
		if (parse_log_level(env_lvl, parsed))
			cfg.level = parsed;
	}
	if (const char *env_fmt = std::getenv("CINDER_LOG_FORMAT")) {
		LogFormat parsed{};
		if (parse_log_format(env_fmt, parsed))
			cfg.format = parsed;
	}
	if (const char *env_file = std::getenv("CINDER_LOG_FILE")) {
		if (env_file[0] != '\0')
			cfg.file_path = env_file;
	}
	if (const char *env_mb = std::getenv("CINDER_LOG_MAX_MB")) {
		uint32_t parsed = 0u;
		if (parse_env_u32(env_mb, 1u, 1024u, parsed))
			cfg.max_file_mb = parsed;
	}
	if (const char *env_bak = std::getenv("CINDER_LOG_BACKUPS")) {
		uint32_t parsed = 0u;
		if (parse_env_u32(env_bak, 0u, 20u, parsed))
			cfg.max_backups = parsed;
	}
	if (const char *env_os = std::getenv("CINDER_OS_LOG")) {
		bool parsed = false;
		if (parse_env_bool(env_os, parsed))
			cfg.os_log = parsed;
	}
	if (const char *env_prompts = std::getenv("CINDER_LOG_PROMPTS")) {
		bool parsed = false;
		if (parse_env_bool(env_prompts, parsed))
			cfg.log_prompts = parsed;
	}
	if (const char *env_full = std::getenv("CINDER_FULL_LOGGING")) {
		bool parsed = false;
		if (parse_env_bool(env_full, parsed))
			cfg.full_logging = parsed;
	}

	/* TOML layer */
	if (toml.level.has_value())
		cfg.level = *toml.level;
	if (toml.format.has_value())
		cfg.format = *toml.format;
	if (toml.file_path.has_value())
		cfg.file_path = *toml.file_path;
	if (toml.max_file_mb.has_value())
		cfg.max_file_mb = *toml.max_file_mb;
	if (toml.max_backups.has_value())
		cfg.max_backups = *toml.max_backups;
	if (toml.os_log.has_value())
		cfg.os_log = *toml.os_log;
	if (toml.log_prompts.has_value())
		cfg.log_prompts = *toml.log_prompts;
	if (toml.full_logging.has_value())
		cfg.full_logging = *toml.full_logging;

	/* CLI layer */
	if (cli.level.has_value())
		cfg.level = *cli.level;
	if (cli.format.has_value())
		cfg.format = *cli.format;
	if (cli.file_path.has_value())
		cfg.file_path = *cli.file_path;
	if (cli.max_file_mb.has_value())
		cfg.max_file_mb = *cli.max_file_mb;
	if (cli.max_backups.has_value())
		cfg.max_backups = *cli.max_backups;
	if (cli.os_log.has_value())
		cfg.os_log = *cli.os_log;
	if (cli.log_prompts.has_value())
		cfg.log_prompts = *cli.log_prompts;
	if (cli.full_logging.has_value())
		cfg.full_logging = *cli.full_logging;

	if (cfg.full_logging)
		cfg.log_prompts = true;

	return cfg;
}

int init(const LogConfig &cfg, std::string *err)
{
	const bool configured_log_prompts = cfg.log_prompts;
	LogConfig normalized = cfg;
	normalized.log_prompts = configured_log_prompts || normalized.full_logging;

	std::unique_ptr<RotatingFileSink> new_file;
	if (!normalized.file_path.empty()) {
		new_file = std::make_unique<RotatingFileSink>(
			normalized.file_path, normalized.max_file_mb, normalized.max_backups,
			normalized.format);
		const int rc = new_file->open_initial(err);
		if (rc != 0)
			return rc;
	}

	{
		std::lock_guard<std::mutex> lk(g_sink_mu);
		if (g_file_sink) {
			g_file_sink->flush();
			g_file_sink.reset();
		}
		g_cfg = normalized;
		g_configured_level = normalized.level;
		g_configured_log_prompts = configured_log_prompts;
		g_file_sink = std::move(new_file);

		const LogLevel effective =
			normalized.full_logging ? LogLevel::Debug : normalized.level;
		g_effective_level.store(static_cast<uint8_t>(effective), std::memory_order_relaxed);
		g_log_prompts.store(normalized.log_prompts, std::memory_order_relaxed);
		g_full_logging.store(normalized.full_logging, std::memory_order_relaxed);

		std::lock_guard<std::mutex> rlk(g_ring_mu);
		g_ring_entries.clear();
		g_ring_bytes = 0u;
		g_ring_max_entries = normalized.ring_max_entries;
		g_ring_max_bytes = normalized.ring_max_bytes;
		g_ring_entry_cap = normalized.ring_entry_cap;
		g_ring_shutdown = false;
	}

	emit_verbose_banner_if_enabled(normalized.log_prompts, normalized.full_logging);
	return 0;
}

void shutdown()
{
	std::unique_ptr<RotatingFileSink> old_file;
	std::vector<std::shared_ptr<LogSink>> old_extras;
	{
		std::lock_guard<std::mutex> lk(g_sink_mu);
		old_file = std::move(g_file_sink);
		old_extras.swap(g_extra_sinks);
		std::fflush(stderr);
		g_cfg = LogConfig{};
		g_configured_level = LogLevel::Info;
		g_configured_log_prompts = false;
		g_effective_level.store(static_cast<uint8_t>(LogLevel::Info),
		                        std::memory_order_relaxed);
		g_log_prompts.store(false, std::memory_order_relaxed);
		g_full_logging.store(false, std::memory_order_relaxed);

		std::lock_guard<std::mutex> rlk(g_ring_mu);
		g_ring_shutdown = true;
		g_ring_entries.clear();
		g_ring_bytes = 0u;
		g_ring_cv.notify_all();
	}
	if (old_file) {
		old_file->flush();
		old_file.reset();
	}
	old_extras.clear();
}

LogRuntimeState update_runtime_config(std::optional<LogLevel> level,
                                      std::optional<bool> log_prompts,
                                      std::optional<bool> full_logging, std::string *warning_out)
{
	LogRuntimeState st;
	bool emit_warn_full = false;
	bool emit_warn_prompts = false;
	{
		std::lock_guard<std::mutex> lk(g_sink_mu);
		if (level.has_value())
			g_configured_level = *level;
		if (log_prompts.has_value())
			g_configured_log_prompts = *log_prompts;
		if (full_logging.has_value())
			g_cfg.full_logging = *full_logging;

		const bool effective_log_prompts = g_configured_log_prompts || g_cfg.full_logging;
		g_cfg.level = g_configured_level;
		g_cfg.log_prompts = effective_log_prompts;
		const LogLevel effective =
			g_cfg.full_logging ? LogLevel::Debug : g_configured_level;

		g_effective_level.store(static_cast<uint8_t>(effective), std::memory_order_relaxed);
		g_log_prompts.store(effective_log_prompts, std::memory_order_relaxed);
		g_full_logging.store(g_cfg.full_logging, std::memory_order_relaxed);

		st.configured_level = g_configured_level;
		st.effective_level = effective;
		st.format = g_cfg.format;
		st.log_prompts = effective_log_prompts;
		st.full_logging = g_cfg.full_logging;
		st.os_log = g_cfg.os_log;
		st.file_enabled = (g_file_sink != nullptr);

		if (g_cfg.full_logging) {
			if (warning_out)
				*warning_out = std::string(kFullLoggingWarning);
			emit_warn_full = true;
		} else if (effective_log_prompts) {
			if (warning_out)
				*warning_out = std::string(kLogPromptsWarning);
			emit_warn_prompts = true;
		} else if (warning_out) {
			warning_out->clear();
		}
	}

	if (emit_warn_full || emit_warn_prompts)
		emit_verbose_banner_if_enabled(emit_warn_prompts, emit_warn_full);

	return st;
}

LogRuntimeState runtime_state()
{
	std::lock_guard<std::mutex> lk(g_sink_mu);
	LogRuntimeState st;
	st.configured_level = g_configured_level;
	st.effective_level =
		static_cast<LogLevel>(g_effective_level.load(std::memory_order_relaxed));
	st.format = g_cfg.format;
	st.log_prompts = g_configured_log_prompts || g_cfg.full_logging;
	st.full_logging = g_cfg.full_logging;
	st.os_log = g_cfg.os_log;
	st.file_enabled = (g_file_sink != nullptr);
	return st;
}

bool should_log(LogLevel lvl) noexcept
{
	return static_cast<uint8_t>(lvl) <= g_effective_level.load(std::memory_order_relaxed);
}

bool log_prompts_enabled() noexcept
{
	return g_log_prompts.load(std::memory_order_relaxed);
}

bool full_logging_enabled() noexcept
{
	return g_full_logging.load(std::memory_order_relaxed);
}

void emit(LogRecord rec)
{
	emit_internal(std::move(rec), false);
}

void logf(LogLevel lvl, std::string_view component, const char *fmt, ...)
{
	if (!should_log(lvl) || !fmt)
		return;

	char stack_buf[1024];
	va_list ap;
	va_start(ap, fmt);
	va_list ap2;
	va_copy(ap2, ap);
	const int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
	va_end(ap);

	std::string msg;
	if (n < 0) {
		va_end(ap2);
		msg = fmt;
	} else if (static_cast<size_t>(n) < sizeof(stack_buf)) {
		va_end(ap2);
		msg.assign(stack_buf, static_cast<size_t>(n));
	} else {
		msg.resize(static_cast<size_t>(n));
		std::vsnprintf(msg.data(), msg.size() + 1u, fmt, ap2);
		va_end(ap2);
	}

	while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r'))
		msg.pop_back();

	LogRecord rec;
	rec.level = lvl;
	rec.component = std::string(component);
	rec.message = std::move(msg);
	emit_internal(std::move(rec), false);
}

void register_sink(std::shared_ptr<LogSink> sink)
{
	if (!sink)
		return;
	std::lock_guard<std::mutex> lk(g_sink_mu);
	g_extra_sinks.push_back(std::move(sink));
}

void clear_extra_sinks()
{
	std::vector<std::shared_ptr<LogSink>> old_extras;
	{
		std::lock_guard<std::mutex> lk(g_sink_mu);
		old_extras.swap(g_extra_sinks);
	}
	old_extras.clear();
}

std::vector<LogRecord> snapshot_ring(const LogFilter &filter, uint64_t *next_seq_out)
{
	std::lock_guard<std::mutex> rlk(g_ring_mu);
	std::vector<LogRecord> out;
	const size_t limit = filter.limit;

	for (const LogRecord &rec : g_ring_entries) {
		if (!match_filter(rec, filter))
			continue;
		out.push_back(rec);
		if (limit > 0u && out.size() >= limit)
			break;
	}

	if (next_seq_out) {
		if (!out.empty())
			*next_seq_out = out.back().seq;
		else
			*next_seq_out = std::max(filter.after_seq, g_ring_latest_seq);
	}
	return out;
}

bool wait_for_ring(uint64_t after_seq, int timeout_ms, const volatile sig_atomic_t *cancel_flag)
{
	if (timeout_ms < 0)
		timeout_ms = 0;

	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	std::unique_lock<std::mutex> rlk(g_ring_mu);

	while (true) {
		if (g_ring_shutdown || (cancel_flag && *cancel_flag != 0))
			return false;
		if (g_ring_latest_seq > after_seq)
			return true;

		const auto now = std::chrono::steady_clock::now();
		if (now >= deadline)
			return false;

		if (cancel_flag) {
			const auto slice =
				std::min(deadline - now, std::chrono::steady_clock::duration(
								 std::chrono::milliseconds(100)));
			g_ring_cv.wait_for(rlk, slice);
		} else {
			g_ring_cv.wait_until(rlk, deadline);
		}
	}
}

void notify_ring_shutdown()
{
	std::lock_guard<std::mutex> rlk(g_ring_mu);
	g_ring_shutdown = true;
	g_ring_cv.notify_all();
}

std::string format_utc_iso8601_ms(int64_t ts_ms)
{
	int64_t sec = ts_ms / 1000LL;
	int64_t ms = ts_ms % 1000LL;
	if (ms < 0) {
		ms += 1000LL;
		sec -= 1LL;
	}

	const time_t t = static_cast<time_t>(sec);
	std::tm tm_utc{};
	::gmtime_r(&t, &tm_utc);

	char buf[32];
	std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
	              tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday, tm_utc.tm_hour,
	              tm_utc.tm_min, tm_utc.tm_sec, static_cast<int>(ms));
	return std::string(buf);
}

std::string format_record_text(const LogRecord &rec)
{
	std::string out;
	out.reserve(rec.message.size() + 128u);
	out.append(format_utc_iso8601_ms(rec.ts_ms));
	out.push_back(' ');
	out.append(level_upper_name(rec.level));
	out.append(" [");
	out.append(rec.component.empty() ? std::string_view("engine")
	                                 : std::string_view(rec.component));
	out.append("] ");
	append_escaped_single_line(out, rec.message);

	if (!rec.request_id.empty()) {
		out.append(" request_id=");
		out.append(rec.request_id);
	}
	if (!rec.model.empty()) {
		out.append(" model=");
		if (needs_quoted_value(rec.model))
			json_append_escaped(out, rec.model);
		else
			out.append(rec.model);
	}
	for (const LogField &f : rec.fields) {
		out.push_back(' ');
		out.append(f.key);
		out.push_back('=');
		switch (f.kind) {
		case LogField::Kind::String:
			if (needs_quoted_value(f.str_val))
				json_append_escaped(out, f.str_val);
			else
				out.append(f.str_val);
			break;
		case LogField::Kind::Int:
			out.append(std::to_string(f.int_val));
			break;
		case LogField::Kind::Double: {
			char buf[48];
			std::snprintf(buf, sizeof(buf), "%.15g", f.double_val);
			out.append(buf);
			break;
		}
		case LogField::Kind::Bool:
			out.append(f.bool_val ? "true" : "false");
			break;
		}
	}
	if (!rec.input_payload.empty()) {
		out.append(" input_payload=");
		json_append_escaped(out, rec.input_payload);
	}
	if (!rec.output_payload.empty()) {
		out.append(" output_payload=");
		json_append_escaped(out, rec.output_payload);
	}
	return out;
}

std::string format_record_json(const LogRecord &rec)
{
	JsonValue obj = JsonValue::make_object();
	obj["seq"] = static_cast<int64_t>(rec.seq);
	obj["ts"] = format_utc_iso8601_ms(rec.ts_ms);
	obj["level"] = log_level_name(rec.level);
	obj["component"] = rec.component.empty() ? std::string("engine") : rec.component;
	obj["msg"] = rec.message;
	if (!rec.request_id.empty())
		obj["request_id"] = rec.request_id;
	if (!rec.model.empty())
		obj["model"] = rec.model;

	if (!rec.fields.empty()) {
		JsonValue fields = JsonValue::make_object();
		for (const LogField &f : rec.fields) {
			switch (f.kind) {
			case LogField::Kind::String:
				fields[f.key] = f.str_val;
				break;
			case LogField::Kind::Int:
				fields[f.key] = f.int_val;
				break;
			case LogField::Kind::Double:
				fields[f.key] = f.double_val;
				break;
			case LogField::Kind::Bool:
				fields[f.key] = f.bool_val;
				break;
			}
		}
		obj["fields"] = std::move(fields);
	}
	if (!rec.input_payload.empty())
		obj["input_payload"] = rec.input_payload;
	if (!rec.output_payload.empty())
		obj["output_payload"] = rec.output_payload;

	return json_stringify(obj);
}

bool parse_record_json(std::string_view line, LogRecord &out)
{
	while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' '))
		line.remove_suffix(1u);
	while (!line.empty() && line.front() == ' ')
		line.remove_prefix(1u);
	if (line.empty())
		return false;

	JsonValue root;
	if (json_parse(line, root) != 0 || !root.is_object())
		return false;

	const JsonValue *lvl_v = root.find("level");
	const JsonValue *msg_v = root.find("msg");
	if (!lvl_v || !lvl_v->is_string() || !msg_v || !msg_v->is_string())
		return false;

	LogRecord rec;
	if (!parse_log_level(lvl_v->as_string(), rec.level))
		return false;
	rec.message = msg_v->as_string();

	if (const JsonValue *seq_v = root.find("seq"); seq_v && seq_v->is_int()) {
		const int64_t sv = seq_v->as_int();
		if (sv >= 0)
			rec.seq = static_cast<uint64_t>(sv);
	}
	if (const JsonValue *ts_v = root.find("ts"); ts_v && ts_v->is_string()) {
		(void)parse_iso8601_utc_ms(ts_v->as_string(), rec.ts_ms);
	} else if (const JsonValue *ts_ms_v = root.find("ts_ms"); ts_ms_v && ts_ms_v->is_int()) {
		rec.ts_ms = ts_ms_v->as_int();
	}
	if (const JsonValue *comp_v = root.find("component"); comp_v && comp_v->is_string())
		rec.component = comp_v->as_string();
	if (const JsonValue *req_v = root.find("request_id"); req_v && req_v->is_string())
		rec.request_id = req_v->as_string();
	if (const JsonValue *mod_v = root.find("model"); mod_v && mod_v->is_string())
		rec.model = mod_v->as_string();
	if (const JsonValue *in_v = root.find("input_payload"); in_v && in_v->is_string())
		rec.input_payload = in_v->as_string();
	if (const JsonValue *out_v = root.find("output_payload"); out_v && out_v->is_string())
		rec.output_payload = out_v->as_string();

	if (const JsonValue *fields_v = root.find("fields"); fields_v && fields_v->is_object()) {
		for (const auto &[k, v] : fields_v->as_object()) {
			if (v.is_bool())
				rec.fields.push_back(LogField::boolean(k, v.as_bool()));
			else if (v.is_int())
				rec.fields.push_back(LogField::i64(k, v.as_int()));
			else if (v.is_number())
				rec.fields.push_back(LogField::f64(k, v.as_double()));
			else if (v.is_string())
				rec.fields.push_back(LogField::str(k, v.as_string()));
		}
	}

	out = std::move(rec);
	return true;
}

std::string redact_secrets(std::string_view text)
{
	if (text.empty())
		return {};

	static constexpr std::string_view kHeaders[] = {
		"proxy-authorization",
		"authorization",
		"x-api-key",
		"cookie",
	};

	std::string out;
	out.reserve(text.size());

	const size_t n = text.size();
	size_t i = 0u;
	while (i < n) {
		const bool at_hdr_boundary =
			(i == 0u) ||
			!is_header_boundary_char(static_cast<unsigned char>(text[i - 1u]));

		/* 1. Sensitive headers / JSON keys */
		if (at_hdr_boundary) {
			bool matched_header = false;
			for (std::string_view hdr : kHeaders) {
				if (i + hdr.size() >= n)
					continue;
				if (!ascii_iequals(text.substr(i, hdr.size()), hdr))
					continue;

				size_t j = i + hdr.size();
				if (j + 1u < n && text[j] == '\\' && text[j + 1u] == '"') {
					j += 2u;
				} else if (j < n && (text[j] == '"' || text[j] == '\'')) {
					++j;
				}
				while (j < n && (text[j] == ' ' || text[j] == '\t'))
					++j;
				if (j >= n || text[j] != ':')
					continue;
				++j;
				while (j < n && (text[j] == ' ' || text[j] == '\t'))
					++j;

				if (j + 1u < n && text[j] == '\\' && text[j + 1u] == '"') {
					j += 2u;
					const size_t val_start = j;
					while (j < n && text[j] != '\r' && text[j] != '\n' &&
					       text[j] != '"') {
						if (text[j] == '\\') {
							size_t bs = 0u;
							while (j + bs < n && text[j + bs] == '\\')
								++bs;
							if (j + bs < n && text[j + bs] == '"') {
								if (bs % 4u == 1u) {
									j += bs - 1u;
									break;
								}
								if (bs % 2u == 0u) {
									j += bs;
									break;
								}
								j += bs + 1u;
								continue;
							}
							j += bs;
							if (j < n && (bs % 2u == 1u) &&
							    text[j] != '\r' && text[j] != '\n') {
								++j;
							}
							continue;
						}
						++j;
					}
					if (j > val_start) {
						out.append(text.substr(i, val_start - i));
						out.append("[REDACTED]");
						i = j; /* keep closing \" */
						matched_header = true;
						break;
					}
				} else if (j < n && (text[j] == '"' || text[j] == '\'')) {
					const char quote = text[j];
					++j;
					const size_t val_start = j;
					while (j < n && text[j] != '\r' && text[j] != '\n') {
						if (text[j] == '\\' && j + 1u < n) {
							j += 2u;
							continue;
						}
						if (text[j] == quote)
							break;
						++j;
					}
					if (j > val_start) {
						out.append(text.substr(i, val_start - i));
						out.append("[REDACTED]");
						i = j; /* keep closing quote */
						matched_header = true;
						break;
					}
				} else {
					const size_t val_start = j;
					while (j < n && text[j] != '\r' && text[j] != '\n' &&
					       text[j] != '"') {
						if (text[j] == '\\' && j + 1u < n &&
						    text[j + 1u] == '"') {
							break;
						}
						++j;
					}
					while (j > val_start &&
					       (text[j - 1u] == ' ' || text[j - 1u] == '\t')) {
						--j;
					}
					if (j > val_start) {
						out.append(text.substr(i, val_start - i));
						out.append("[REDACTED]");
						i = j;
						matched_header = true;
						break;
					}
				}
			}
			if (matched_header)
				continue;

			/* 2. Standalone "Bearer <token>" */
			if (i + 6u < n && ascii_iequals(text.substr(i, 6u), "bearer") &&
			    (text[i + 6u] == ' ' || text[i + 6u] == '\t')) {
				size_t j = i + 6u;
				while (j < n && (text[j] == ' ' || text[j] == '\t'))
					++j;
				const size_t tok_start = j;
				while (j < n &&
				       is_bearer_token_char(static_cast<unsigned char>(text[j])))
					++j;
				if (j > tok_start) {
					out.append(text.substr(i, tok_start - i));
					out.append("[REDACTED]");
					i = j;
					continue;
				}
			}
		}

		/* 3. Hugging Face tokens: hf_[A-Za-z0-9]{12,} */
		const bool at_ident_boundary =
			(i == 0u) || !is_ident_char(static_cast<unsigned char>(text[i - 1u]));
		if (at_ident_boundary && i + 15u <= n && text[i] == 'h' && text[i + 1u] == 'f' &&
		    text[i + 2u] == '_') {
			size_t j = i + 3u;
			while (j < n && std::isalnum(static_cast<unsigned char>(text[j])) != 0)
				++j;
			if (j - (i + 3u) >= 12u) {
				out.append("[REDACTED]");
				i = j;
				continue;
			}
		}

		out.push_back(text[i]);
		++i;
	}
	return out;
}

std::string sanitize_or_generate_request_id(std::string_view incoming)
{
	if (!incoming.empty() && incoming.size() <= 64u) {
		bool ok = true;
		for (unsigned char c : incoming) {
			const bool allowed = (std::isalnum(c) != 0) || c == '.' || c == '_' ||
			                     c == ':' || c == '-';
			if (!allowed) {
				ok = false;
				break;
			}
		}
		if (ok)
			return std::string(incoming);
	}

	static std::atomic<uint64_t> counter{1u};
	static const uint64_t seed_base = []() -> uint64_t {
		std::random_device rd;
		uint64_t hi = static_cast<uint64_t>(rd());
		uint64_t lo = static_cast<uint64_t>(rd());
		return (hi << 32) ^ lo ^ static_cast<uint64_t>(::getpid());
	}();

	const uint64_t seq_mix = counter.fetch_add(1u, std::memory_order_relaxed);
	uint64_t x =
		seed_base ^ (seq_mix * 0x9e3779b97f4a7c15ULL) ^
		static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	x ^= x >> 30;
	x *= 0xbf58476d1ce4e5b9ULL;
	x ^= x >> 27;
	x *= 0x94d049bb133111ebULL;
	x ^= x >> 31;

	char buf[24];
	std::snprintf(buf, sizeof(buf), "req_%016llx", static_cast<unsigned long long>(x));
	return std::string(buf);
}

} /* namespace cinder::log */
