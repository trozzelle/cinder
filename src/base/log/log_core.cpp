/*
 * Cinder: base/log/log_core.cpp
 *
 * Global logger state, CLI > TOML > Environment > Defaults config resolution,
 * emission pipeline, extra-sink registry, and ring-buffer pub/sub.
 */

#include "base/log.h"

#include "base/log/internal/log_internal.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

bool parse_env_bool(const char *val, bool &out)
{
	if (!val || val[0] == '\0')
		return false;
	const std::string_view sv(val);
	if (sv == "1" || detail::ascii_iequals(sv, "true") || detail::ascii_iequals(sv, "yes") ||
	    detail::ascii_iequals(sv, "on")) {
		out = true;
		return true;
	}
	if (sv == "0" || detail::ascii_iequals(sv, "false") || detail::ascii_iequals(sv, "no") ||
	    detail::ascii_iequals(sv, "off")) {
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
		const bool hit = detail::ascii_icontains(r.message, f.query) ||
		                 detail::ascii_icontains(r.component, f.query) ||
		                 detail::ascii_icontains(r.request_id, f.query) ||
		                 detail::ascii_icontains(r.model, f.query);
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
std::shared_ptr<LogSink> g_file_sink;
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
	detail::sanitize_record_secrets(rec);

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

		if (g_cfg.os_log)
			detail::write_os_log_metadata(rec);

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

} /* namespace */

bool parse_log_level(std::string_view s, LogLevel &out)
{
	if (detail::ascii_iequals(s, "error") || detail::ascii_iequals(s, "err")) {
		out = LogLevel::Error;
		return true;
	}
	if (detail::ascii_iequals(s, "warn") || detail::ascii_iequals(s, "warning")) {
		out = LogLevel::Warn;
		return true;
	}
	if (detail::ascii_iequals(s, "info")) {
		out = LogLevel::Info;
		return true;
	}
	if (detail::ascii_iequals(s, "debug") || detail::ascii_iequals(s, "dbg")) {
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
	if (detail::ascii_iequals(s, "text")) {
		out = LogFormat::Text;
		return true;
	}
	if (detail::ascii_iequals(s, "json")) {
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

	std::shared_ptr<LogSink> new_file;
	if (!normalized.file_path.empty()) {
		int rc = 0;
		new_file = detail::open_rotating_file_sink(
			normalized.file_path, normalized.max_file_mb, normalized.max_backups,
			normalized.format, err, &rc);
		if (!new_file)
			return (rc != 0) ? rc : -EIO;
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
	std::shared_ptr<LogSink> old_file;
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

} /* namespace cinder::log */
