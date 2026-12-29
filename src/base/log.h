/*
 * Cinder: engine/log.h
 *
 * Zero-GPU, zero-third-party-dependency structured logging and live
 * observability hub shared across cinder-serve, cinder-infer, and the CLI.
 */
#ifndef CINDER_ENGINE_LOG_H
#define CINDER_ENGINE_LOG_H

#include <atomic>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::log
{

enum class LogLevel : uint8_t { Error = 0, Warn = 1, Info = 2, Debug = 3 };
enum class LogFormat : uint8_t { Text = 0, Json = 1 };

bool parse_log_level(std::string_view s, LogLevel &out);
const char *log_level_name(LogLevel lvl);
bool parse_log_format(std::string_view s, LogFormat &out);
const char *log_format_name(LogFormat fmt);

struct LogField {
	enum class Kind : uint8_t { String, Int, Double, Bool };
	std::string key;
	std::string str_val;
	int64_t int_val = 0;
	double double_val = 0.0;
	bool bool_val = false;
	Kind kind = Kind::String;

	static LogField str(std::string k, std::string v);
	static LogField i64(std::string k, int64_t v);
	static LogField f64(std::string k, double v);
	static LogField boolean(std::string k, bool v);
};

struct LogRecord {
	uint64_t seq = 0;
	int64_t ts_ms = 0;
	LogLevel level = LogLevel::Info;
	std::string component;
	std::string message;
	std::string request_id;
	std::string model;
	std::vector<LogField> fields;
	std::string input_payload;  /* populated ONLY when log_prompts || full_logging */
	std::string output_payload; /* populated ONLY when full_logging */
};

struct LogConfig {
	LogLevel level = LogLevel::Info;
	LogFormat format = LogFormat::Text;
	std::string file_path;
	uint32_t max_file_mb = 50u;
	uint32_t max_backups = 3u;
	bool os_log = false;
	bool log_prompts = false;
	bool full_logging = false;
	bool stderr_enabled = true;
	size_t ring_max_entries = 2000u;
	size_t ring_max_bytes = 16u * 1024u * 1024u;
	size_t ring_entry_cap = 2u * 1024u * 1024u;
};

struct LogConfigOverrides {
	std::optional<LogLevel> level;
	std::optional<LogFormat> format;
	std::optional<std::string> file_path;
	std::optional<uint32_t> max_file_mb;
	std::optional<uint32_t> max_backups;
	std::optional<bool> os_log;
	std::optional<bool> log_prompts;
	std::optional<bool> full_logging;
};

struct LogRuntimeState {
	LogLevel configured_level = LogLevel::Info;
	LogLevel effective_level = LogLevel::Info; /* Debug when full_logging is true */
	LogFormat format = LogFormat::Text;
	bool log_prompts = false;
	bool full_logging = false;
	bool os_log = false;
	bool file_enabled = false;
};

struct LogFilter {
	uint64_t after_seq = 0;
	LogLevel min_level =
		LogLevel::Debug; /* inclusive ceiling: emit records with rec.level <= min_level */
	std::string component;
	std::string model;
	std::string
		query; /* case-insensitive substring match on message/component/request_id/model */
	size_t limit = 200u;
};

class LogSink
{
public:
	virtual ~LogSink() = default;
	virtual void write(const LogRecord &rec, std::string_view text_line,
	                   std::string_view json_line) = 0;
	virtual void flush() {}
};

/* Resolve CLI > TOML > Environment > Defaults cleanly. */
LogConfig resolve_log_config(const LogConfigOverrides &cli, const LogConfigOverrides &toml,
                             bool running_under_launchd = false);

/* Initialize or reconfigure global logger; emits WARN banner if log_prompts or full_logging is true. */
int init(const LogConfig &cfg, std::string *err = nullptr);
void shutdown();

/* Runtime atomic update (used by POST /v1/logs/config); returns warning text when verbose capture is enabled. */
LogRuntimeState update_runtime_config(std::optional<LogLevel> level,
                                      std::optional<bool> log_prompts,
                                      std::optional<bool> full_logging,
                                      std::string *warning_out = nullptr);
LogRuntimeState runtime_state();
bool should_log(LogLevel lvl) noexcept;
bool log_prompts_enabled() noexcept;
bool full_logging_enabled() noexcept;

/* Core emission & printf-style helpers. */
void emit(LogRecord rec);
void logf(LogLevel lvl, std::string_view component, const char *fmt, ...)
	__attribute__((format(printf, 3, 4)));

/* Pluggable sink management (Wave B OTLP seam + test capture). */
void register_sink(std::shared_ptr<LogSink> sink);
void clear_extra_sinks();

/* Ring buffer snapshot & blocking subscriber wakeup for SSE /v1/logs/stream. */
std::vector<LogRecord> snapshot_ring(const LogFilter &filter, uint64_t *next_seq_out = nullptr);
bool wait_for_ring(uint64_t after_seq, int timeout_ms,
                   const volatile sig_atomic_t *cancel_flag = nullptr);
void notify_ring_shutdown();

/* Formatting, parsing, and redaction helpers. */
std::string format_record_text(const LogRecord &rec);
std::string format_record_json(const LogRecord &rec);
bool parse_record_json(std::string_view line, LogRecord &out);
std::string redact_secrets(std::string_view text);
std::string sanitize_or_generate_request_id(std::string_view incoming);
std::string format_utc_iso8601_ms(int64_t ts_ms);

} /* namespace cinder::log */

#define CINDER_LOG_ERROR(comp, ...)                                                                \
	do {                                                                                       \
		if (::cinder::log::should_log(::cinder::log::LogLevel::Error))                     \
			::cinder::log::logf(::cinder::log::LogLevel::Error, (comp), __VA_ARGS__);  \
	} while (0)

#define CINDER_LOG_WARN(comp, ...)                                                                 \
	do {                                                                                       \
		if (::cinder::log::should_log(::cinder::log::LogLevel::Warn))                      \
			::cinder::log::logf(::cinder::log::LogLevel::Warn, (comp), __VA_ARGS__);   \
	} while (0)

#define CINDER_LOG_INFO(comp, ...)                                                                 \
	do {                                                                                       \
		if (::cinder::log::should_log(::cinder::log::LogLevel::Info))                      \
			::cinder::log::logf(::cinder::log::LogLevel::Info, (comp), __VA_ARGS__);   \
	} while (0)

#define CINDER_LOG_DEBUG(comp, ...)                                                                \
	do {                                                                                       \
		if (::cinder::log::should_log(::cinder::log::LogLevel::Debug))                     \
			::cinder::log::logf(::cinder::log::LogLevel::Debug, (comp), __VA_ARGS__);  \
	} while (0)

#endif /* CINDER_ENGINE_LOG_H */
