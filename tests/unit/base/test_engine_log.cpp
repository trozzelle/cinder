/*
 * Cinder unit tests: tests/test_engine_log.cpp
 *
 * Offline, zero-GPU verification of cinder::log:
 *   1. Level & format parsing/formatting
 *   2. UTC ISO-8601 millisecond timestamp formatting
 *   3. Request ID sanitization & generation
 *   4. Linear-time secret redaction
 *   5. Text and JSONL formatting & parse round-trip
 *   6. Config precedence: CLI > TOML > Environment > Defaults
 *   7. RotatingFileSink (0600 perms, O_NOFOLLOW symlink refusal, rotation, untruncated payloads)
 *   8. RingBufferSink (entry/byte caps, single-entry ring cap vs file sink, filters, condvar wakeup)
 *   9. update_runtime_config() level restoration, warning strings, and WARN audit records
 *  10. Pluggable register_sink() and macOS OsLogSink smoke check
 */

#include "base/log.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::log;

namespace
{

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,      \
			             #cond);                                                       \
			std::abort();                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_STR(actual, expected)                                                                \
	do {                                                                                       \
		const std::string a_ = (actual);                                                   \
		const std::string e_ = (expected);                                                 \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr,                                                       \
			             "%s:%d: CHECK_STR failed: %s\n"                               \
			             "  actual:   %s\n"                                            \
			             "  expected: %s\n",                                           \
			             __FILE__, __LINE__, #actual, a_.c_str(), e_.c_str());         \
			std::abort();                                                              \
		}                                                                                  \
	} while (0)

struct TempDir {
	std::string path;

	TempDir()
	{
		char tmpl[] = "/tmp/cinder_log_test_XXXXXX";
		char *made = ::mkdtemp(tmpl);
		CHECK(made != nullptr);
		char *real = ::realpath(made, nullptr);
		CHECK(real != nullptr);
		path = real;
		std::free(real);
	}

	~TempDir()
	{
		if (path.rfind("/private/tmp/cinder_log_test_", 0u) == 0u ||
		    path.rfind("/tmp/cinder_log_test_", 0u) == 0u) {
			const std::string cmd = "rm -rf '" + path + "'";
			const int rc = std::system(cmd.c_str());
			(void)rc;
		}
	}

	std::string at(const std::string &rel) const
	{
		return path + "/" + rel;
	}
};

std::string read_file_all(const std::string &path)
{
	std::ifstream ifs(path, std::ios::in | std::ios::binary);
	CHECK(ifs.is_open());
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

struct EnvGuard {
	std::vector<std::pair<std::string, std::optional<std::string>>> saved;

	explicit EnvGuard(std::initializer_list<const char *> keys)
	{
		for (const char *k : keys) {
			const char *v = std::getenv(k);
			if (v)
				saved.emplace_back(k, std::string(v));
			else
				saved.emplace_back(k, std::nullopt);
			::unsetenv(k);
		}
	}

	~EnvGuard()
	{
		for (const auto &[k, v] : saved) {
			if (v.has_value())
				::setenv(k.c_str(), v->c_str(), 1);
			else
				::unsetenv(k.c_str());
		}
	}
};

class CaptureSink final : public LogSink
{
public:
	struct Captured {
		LogRecord rec;
		std::string text;
		std::string json;
	};

	void write(const LogRecord &rec, std::string_view text_line,
	           std::string_view json_line) override
	{
		std::lock_guard<std::mutex> lk(mu);
		items.push_back({rec, std::string(text_line), std::string(json_line)});
	}

	std::vector<Captured> snapshot()
	{
		std::lock_guard<std::mutex> lk(mu);
		return items;
	}

	std::mutex mu;
	std::vector<Captured> items;
};

void test_levels_and_formats()
{
	LogLevel lvl = LogLevel::Info;
	CHECK(parse_log_level("error", lvl) && lvl == LogLevel::Error);
	CHECK(parse_log_level("WARN", lvl) && lvl == LogLevel::Warn);
	CHECK(parse_log_level("Warning", lvl) && lvl == LogLevel::Warn);
	CHECK(parse_log_level("Info", lvl) && lvl == LogLevel::Info);
	CHECK(parse_log_level("deBUG", lvl) && lvl == LogLevel::Debug);
	CHECK(!parse_log_level("", lvl));
	CHECK(!parse_log_level("trace", lvl));

	CHECK_STR(log_level_name(LogLevel::Error), "error");
	CHECK_STR(log_level_name(LogLevel::Warn), "warn");
	CHECK_STR(log_level_name(LogLevel::Info), "info");
	CHECK_STR(log_level_name(LogLevel::Debug), "debug");

	LogFormat fmt = LogFormat::Text;
	CHECK(parse_log_format("text", fmt) && fmt == LogFormat::Text);
	CHECK(parse_log_format("JSON", fmt) && fmt == LogFormat::Json);
	CHECK(!parse_log_format("yaml", fmt));
	CHECK(!parse_log_format("", fmt));

	CHECK_STR(log_format_name(LogFormat::Text), "text");
	CHECK_STR(log_format_name(LogFormat::Json), "json");

	std::printf("  [PASS] level and format parsing/naming\n");
}

void test_iso8601_timestamp()
{
	CHECK_STR(format_utc_iso8601_ms(0), "1970-01-01T00:00:00.000Z");
	CHECK_STR(format_utc_iso8601_ms(1700000000456LL), "2023-11-14T22:13:20.456Z");
	CHECK_STR(format_utc_iso8601_ms(1700000000007LL), "2023-11-14T22:13:20.007Z");

	std::printf("  [PASS] UTC ISO-8601 millisecond formatting\n");
}

void test_request_id_sanitization()
{
	CHECK_STR(sanitize_or_generate_request_id("req-123_abc.4:5"), "req-123_abc.4:5");

	auto is_generated_req_id = [](const std::string &id) {
		if (id.size() != 20u || id.rfind("req_", 0u) != 0u)
			return false;
		for (size_t i = 4u; i < id.size(); ++i) {
			const char c = id[i];
			const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
			if (!hex)
				return false;
		}
		return true;
	};

	const std::string empty_gen = sanitize_or_generate_request_id("");
	const std::string crlf_gen = sanitize_or_generate_request_id("abc\r\ndef");
	const std::string space_gen = sanitize_or_generate_request_id("abc def");
	const std::string long_gen = sanitize_or_generate_request_id(std::string(65u, 'a'));
	const std::string max_ok = sanitize_or_generate_request_id(std::string(64u, 'a'));

	CHECK(is_generated_req_id(empty_gen));
	CHECK(is_generated_req_id(crlf_gen));
	CHECK(is_generated_req_id(space_gen));
	CHECK(is_generated_req_id(long_gen));
	CHECK_STR(max_ok, std::string(64u, 'a'));
	CHECK(empty_gen != crlf_gen);

	std::printf("  [PASS] request_id sanitization and generation\n");
}

void test_secret_redaction()
{
	CHECK_STR(redact_secrets("Authorization: Bearer abc"), "Authorization: [REDACTED]");
	CHECK_STR(redact_secrets("Bearer sk-secret-123"), "Bearer [REDACTED]");
	CHECK_STR(redact_secrets("X-Api-Key: secret"), "X-Api-Key: [REDACTED]");
	CHECK_STR(redact_secrets("Proxy-Authorization: Basic xyz"),
	          "Proxy-Authorization: [REDACTED]");
	CHECK_STR(redact_secrets("Cookie: sid=123; theme=dark"), "Cookie: [REDACTED]");
	CHECK_STR(redact_secrets("token=hf_AbCdEfGhIjKlMnOpQr ok"), "token=[REDACTED] ok");
	CHECK_STR(
		redact_secrets("{\"Authorization\":\"Bearer abc\",\"X-Api-Key\":\"sec\",\"ok\":1}"),
		"{\"Authorization\":\"[REDACTED]\",\"X-Api-Key\":\"[REDACTED]\",\"ok\":1}");
	CHECK_STR(redact_secrets("X-Api-Key: \"secret\""), "X-Api-Key: \"[REDACTED]\"");
	CHECK_STR(redact_secrets("Cookie: \"sid=123\""), "Cookie: \"[REDACTED]\"");
	CHECK_STR(redact_secrets("Authorization: \"sk-abc\""), "Authorization: \"[REDACTED]\"");
	CHECK_STR(redact_secrets("{'x-api-key': 'secret'}"), "{'x-api-key': '[REDACTED]'}");
	CHECK_STR(redact_secrets("\"X-Api-Key\": \"secret\""), "\"X-Api-Key\": \"[REDACTED]\"");
	CHECK_STR(redact_secrets("{\\\"X-Api-Key\\\":\\\"secret\\\"}"),
	          "{\\\"X-Api-Key\\\":\\\"[REDACTED]\\\"}");
	CHECK_STR(redact_secrets("{\\\"Authorization\\\":\\\"Basic dXNlcjpwYXNz\\\"}"),
	          "{\\\"Authorization\\\":\\\"[REDACTED]\\\"}");
	CHECK_STR(redact_secrets("{\\\"X-Api-Key\\\":\\\"a\\\\\\\"b\\\",\\\"ok\\\":1}"),
	          "{\\\"X-Api-Key\\\":\\\"[REDACTED]\\\",\\\"ok\\\":1}");
	CHECK_STR(redact_secrets("X-Api-Key: \"secret\" Cookie: \"sid=123\""),
	          "X-Api-Key: \"[REDACTED]\" Cookie: \"[REDACTED]\"");
	CHECK_STR(redact_secrets("model=qwen3-8b prompt_tokens=42 tok_s=115.2"),
	          "model=qwen3-8b prompt_tokens=42 tok_s=115.2");
	CHECK_STR(redact_secrets("prefix hf_short stays"), "prefix hf_short stays");

	std::printf("  [PASS] secret redaction\n");
}

void test_sensitive_log_fields_redacted()
{
	TempDir td;
	const std::string log_path = td.at("fields_redact.log");

	LogConfig cfg;
	cfg.level = LogLevel::Info;
	cfg.format = LogFormat::Json;
	cfg.file_path = log_path;
	cfg.os_log = true;
	cfg.stderr_enabled = true;
	std::string err;
	CHECK(init(cfg, &err) == 0);

	auto sink = std::make_shared<CaptureSink>();
	register_sink(sink);

	/* Capture stderr output across emit() via pipe */
	int pipe_fds[2]{-1, -1};
	CHECK(::pipe(pipe_fds) == 0);
	std::fflush(stderr);
	const int saved_stderr = ::dup(STDERR_FILENO);
	CHECK(saved_stderr >= 0);
	CHECK(::dup2(pipe_fds[1], STDERR_FILENO) >= 0);
	::close(pipe_fds[1]);

	{
		LogRecord rec;
		rec.level = LogLevel::Info;
		rec.component = "server";
		rec.message = "sensitive_fields_check";
		rec.fields = {
			LogField::str("x-api-key", "sk-secret"),
			LogField::str("cookie", "sid=123"),
			LogField::str("authorization", "Basic abc"),
			LogField::str("Proxy-Authorization", "Digest xyz"),
			LogField::str("API-Key", "raw-key-1"),
			LogField::str("api_key", "raw-key-2"),
			LogField::str("X_API_KEY", "raw-key-3"),
			LogField::str("safe_field", "ok-value"),
		};
		emit(std::move(rec));
	}

	std::fflush(stderr);
	CHECK(::dup2(saved_stderr, STDERR_FILENO) >= 0);
	::close(saved_stderr);

	std::string stderr_out;
	char buf[1024];
	for (;;) {
		const ssize_t n = ::read(pipe_fds[0], buf, sizeof(buf));
		if (n <= 0)
			break;
		stderr_out.append(buf, static_cast<size_t>(n));
	}
	::close(pipe_fds[0]);

	for (const char *secret : {"sk-secret", "sid=123", "Basic abc", "Digest xyz", "raw-key-1",
	                           "raw-key-2", "raw-key-3"}) {
		CHECK(stderr_out.find(secret) == std::string::npos);
	}
	CHECK(stderr_out.find("[REDACTED]") != std::string::npos);
	CHECK(stderr_out.find("ok-value") != std::string::npos);

	const std::string file_out = read_file_all(log_path);
	for (const char *secret : {"sk-secret", "sid=123", "Basic abc", "Digest xyz", "raw-key-1",
	                           "raw-key-2", "raw-key-3"}) {
		CHECK(file_out.find(secret) == std::string::npos);
	}
	CHECK(file_out.find("[REDACTED]") != std::string::npos);
	CHECK(file_out.find("ok-value") != std::string::npos);

	const std::vector<LogRecord> ring = snapshot_ring(LogFilter{});
	CHECK(!ring.empty());
	const LogRecord &ring_rec = ring.back();
	CHECK(ring_rec.fields.size() == 8u);
	for (size_t i = 0; i < 7u; ++i)
		CHECK_STR(ring_rec.fields[i].str_val, "[REDACTED]");
	CHECK_STR(ring_rec.fields[7].str_val, "ok-value");

	auto extra = sink->snapshot();
	CHECK(!extra.empty());
	for (size_t i = 0; i < 7u; ++i)
		CHECK_STR(extra.back().rec.fields[i].str_val, "[REDACTED]");
	CHECK_STR(extra.back().rec.fields[7].str_val, "ok-value");

	clear_extra_sinks();
	shutdown();
	std::printf("  [PASS] sensitive LogField keys redacted across all sinks\n");
}

void test_text_and_json_roundtrip()
{
	LogRecord rec;
	rec.seq = 42u;
	rec.ts_ms = 1700000000456LL;
	rec.level = LogLevel::Warn;
	rec.component = "server";
	rec.message = "hello \"world\"\nline2 café";
	rec.request_id = "req-123_abc.4:5";
	rec.model = "qwen3-8b";
	rec.fields = {
		LogField::str("method", "POST /v1/chat"),
		LogField::i64("status", 200),
		LogField::f64("tok_s", 84.25),
		LogField::boolean("stream", true),
	};
	rec.input_payload = "prompt \"with\" quotes\nand utf8 λ";
	rec.output_payload = "completion output";

	const std::string text = format_record_text(rec);
	CHECK(text.find("2023-11-14T22:13:20.456Z") != std::string::npos);
	CHECK(text.find("[server]") != std::string::npos);
	CHECK(text.find("request_id=req-123_abc.4:5") != std::string::npos);
	CHECK(text.find("model=qwen3-8b") != std::string::npos);
	CHECK(text.find("status=200") != std::string::npos);
	CHECK(text.find("stream=true") != std::string::npos);

	const std::string json = format_record_json(rec);
	CHECK(json.find('\n') == std::string::npos);

	LogRecord parsed;
	CHECK(parse_record_json(json, parsed));
	CHECK(parsed.seq == 42u);
	CHECK(parsed.ts_ms == 1700000000456LL);
	CHECK(parsed.level == LogLevel::Warn);
	CHECK_STR(parsed.component, "server");
	CHECK_STR(parsed.message, rec.message);
	CHECK_STR(parsed.request_id, rec.request_id);
	CHECK_STR(parsed.model, rec.model);
	CHECK_STR(parsed.input_payload, rec.input_payload);
	CHECK_STR(parsed.output_payload, rec.output_payload);
	CHECK(parsed.fields.size() == 4u);

	auto find_field = [&](const std::string &k) -> const LogField * {
		for (const auto &f : parsed.fields) {
			if (f.key == k)
				return &f;
		}
		return nullptr;
	};
	const LogField *f_str = find_field("method");
	const LogField *f_int = find_field("status");
	const LogField *f_dbl = find_field("tok_s");
	const LogField *f_bl = find_field("stream");
	CHECK(f_str && f_str->kind == LogField::Kind::String && f_str->str_val == "POST /v1/chat");
	CHECK(f_int && f_int->kind == LogField::Kind::Int && f_int->int_val == 200);
	CHECK(f_dbl && f_dbl->kind == LogField::Kind::Double && f_dbl->double_val == 84.25);
	CHECK(f_bl && f_bl->kind == LogField::Kind::Bool && f_bl->bool_val == true);

	LogRecord bad;
	CHECK(!parse_record_json("{not json", bad));

	std::printf("  [PASS] text and JSONL format & parse round-trip\n");
}

void test_config_precedence()
{
	EnvGuard env({"CINDER_LOG_LEVEL", "CINDER_LOG_FORMAT", "CINDER_LOG_FILE",
	              "CINDER_LOG_MAX_MB", "CINDER_LOG_BACKUPS", "CINDER_OS_LOG",
	              "CINDER_LOG_PROMPTS", "CINDER_FULL_LOGGING"});

	/* Defaults (including launchd -> os_log default) */
	{
		LogConfig def_plain = resolve_log_config({}, {}, false);
		CHECK(def_plain.level == LogLevel::Info);
		CHECK(def_plain.format == LogFormat::Text);
		CHECK(def_plain.file_path.empty());
		CHECK(def_plain.max_file_mb == 50u);
		CHECK(def_plain.max_backups == 3u);
		CHECK(!def_plain.os_log);
		CHECK(!def_plain.log_prompts);
		CHECK(!def_plain.full_logging);

		LogConfig def_launchd = resolve_log_config({}, {}, true);
		CHECK(def_launchd.os_log);
	}

	/* Environment overrides defaults */
	::setenv("CINDER_LOG_LEVEL", "warn", 1);
	::setenv("CINDER_LOG_FORMAT", "json", 1);
	::setenv("CINDER_LOG_FILE", "/tmp/env.log", 1);
	::setenv("CINDER_LOG_MAX_MB", "25", 1);
	::setenv("CINDER_LOG_BACKUPS", "7", 1);
	::setenv("CINDER_OS_LOG", "1", 1);
	::setenv("CINDER_LOG_PROMPTS", "true", 1);
	::setenv("CINDER_FULL_LOGGING", "0", 1);

	{
		LogConfig from_env = resolve_log_config({}, {}, false);
		CHECK(from_env.level == LogLevel::Warn);
		CHECK(from_env.format == LogFormat::Json);
		CHECK_STR(from_env.file_path, "/tmp/env.log");
		CHECK(from_env.max_file_mb == 25u);
		CHECK(from_env.max_backups == 7u);
		CHECK(from_env.os_log);
		CHECK(from_env.log_prompts);
		CHECK(!from_env.full_logging);
	}

	/* TOML overrides Env (including explicit false overriding CINDER_OS_LOG=1 and launchd=true) */
	LogConfigOverrides toml;
	toml.level = LogLevel::Error;
	toml.format = LogFormat::Text;
	toml.file_path = "/tmp/toml.log";
	toml.max_file_mb = 12u;
	toml.max_backups = 2u;
	toml.os_log = false;
	toml.log_prompts = false;
	{
		LogConfig from_toml = resolve_log_config({}, toml, true);
		CHECK(from_toml.level == LogLevel::Error);
		CHECK(from_toml.format == LogFormat::Text);
		CHECK_STR(from_toml.file_path, "/tmp/toml.log");
		CHECK(from_toml.max_file_mb == 12u);
		CHECK(from_toml.max_backups == 2u);
		CHECK(!from_toml.os_log);
		CHECK(!from_toml.log_prompts);
	}

	/* CLI overrides TOML + full_logging forces log_prompts = true */
	LogConfigOverrides cli;
	cli.level = LogLevel::Info;
	cli.format = LogFormat::Json;
	cli.file_path = "/tmp/cli.log";
	cli.max_file_mb = 100u;
	cli.max_backups = 5u;
	cli.os_log = true;
	cli.log_prompts = false;
	cli.full_logging = true;
	{
		LogConfig from_cli = resolve_log_config(cli, toml, false);
		CHECK(from_cli.level == LogLevel::Info);
		CHECK(from_cli.format == LogFormat::Json);
		CHECK_STR(from_cli.file_path, "/tmp/cli.log");
		CHECK(from_cli.max_file_mb == 100u);
		CHECK(from_cli.max_backups == 5u);
		CHECK(from_cli.os_log);
		CHECK(from_cli.full_logging);
		CHECK(from_cli.log_prompts);
	}

	std::printf("  [PASS] resolve_log_config CLI > TOML > Env > Defaults precedence\n");
}

void test_rotating_file_sink()
{
	TempDir td;

	/* Symlink refusal (O_NOFOLLOW) */
	{
		const std::string target = td.at("real.log");
		const std::string link = td.at("link.log");
		{
			std::ofstream ofs(target);
			ofs << "existing\n";
		}
		CHECK(::symlink(target.c_str(), link.c_str()) == 0);

		LogConfig cfg;
		cfg.file_path = link;
		cfg.stderr_enabled = false;
		std::string err;
		CHECK(init(cfg, &err) != 0);
		CHECK(!err.empty());
		shutdown();
	}

	/* 0600 permissions, rotation across .1 .. .2, and untruncated full_logging payloads */
	{
		const std::string log_path = td.at("cinder.log");
		LogConfig cfg;
		cfg.level = LogLevel::Info;
		cfg.format = LogFormat::Json;
		cfg.file_path = log_path;
		cfg.max_file_mb = 1u; /* 1 MiB threshold */
		cfg.max_backups = 2u;
		cfg.full_logging = true;
		cfg.log_prompts = true;
		cfg.stderr_enabled = false;
		std::string err;
		CHECK(init(cfg, &err) == 0);

		struct stat st{};
		CHECK(::stat(log_path.c_str(), &st) == 0);
		CHECK((st.st_mode & 0777) == 0600);

		/* Write ~2.3 MiB of Info records so .1 and .2 are both populated */
		const std::string chunk(2048u, 'x');
		for (int i = 0; i < 1200; ++i) {
			LogRecord rec;
			rec.level = LogLevel::Info;
			rec.component = "server";
			rec.message = "rot_" + std::to_string(i) + "_" + chunk;
			emit(std::move(rec));
		}

		/* Also verify untruncated (> 2 MiB) payload is written in full to file sink */
		const std::string big_payload(2u * 1024u * 1024u + 4096u, 'P');
		{
			LogRecord rec;
			rec.level = LogLevel::Info;
			rec.component = "server";
			rec.message = "untruncated_payload_test";
			rec.input_payload = big_payload;
			rec.output_payload = "output_tail_marker";
			emit(std::move(rec));
		}

		shutdown();

		struct stat st1{}, st2{};
		CHECK(::stat((log_path + ".1").c_str(), &st1) == 0);
		CHECK(::stat((log_path + ".2").c_str(), &st2) == 0);

		const std::string active_contents = read_file_all(log_path);
		CHECK(active_contents.find(big_payload) != std::string::npos);
		CHECK(active_contents.find("output_tail_marker") != std::string::npos);
	}

	/* Pre-existing 0644 file has permissions tightened to 0600 on open */
	{
		const std::string existing_path = td.at("preexisting_0644.log");
		const int fd = ::open(existing_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		CHECK(fd >= 0);
		::close(fd);
		CHECK(::chmod(existing_path.c_str(), 0644) == 0);

		struct stat st_before{};
		CHECK(::stat(existing_path.c_str(), &st_before) == 0);
		CHECK((st_before.st_mode & 0777) == 0644);

		LogConfig cfg;
		cfg.file_path = existing_path;
		cfg.stderr_enabled = false;
		std::string err;
		CHECK(init(cfg, &err) == 0);

		struct stat st_after{};
		CHECK(::stat(existing_path.c_str(), &st_after) == 0);
		CHECK((st_after.st_mode & 0777) == 0600);
		shutdown();
	}

	std::printf("  [PASS] RotatingFileSink 0600, O_NOFOLLOW, rotation, untruncated payloads\n");
}

void test_ring_buffer_and_pubsub()
{
	TempDir td;
	const std::string log_path = td.at("ring_file.log");

	LogConfig cfg;
	cfg.level = LogLevel::Debug;
	cfg.format = LogFormat::Json;
	cfg.file_path = log_path;
	cfg.max_file_mb = 16u;
	cfg.max_backups = 1u;
	cfg.full_logging = true;
	cfg.log_prompts = true;
	cfg.stderr_enabled = false;
	cfg.ring_max_entries = 5u;
	cfg.ring_max_bytes = 4096u;
	cfg.ring_entry_cap = 256u;
	std::string err;
	CHECK(init(cfg, &err) == 0);

	/* 1. Single-entry ring truncation vs untruncated file sink */
	{
		LogRecord rec;
		rec.level = LogLevel::Info;
		rec.component = "server";
		rec.message = "big_msg";
		rec.request_id = "req_big";
		rec.model = "m1";
		rec.input_payload = std::string(1024u, 'A');
		rec.output_payload = std::string(1024u, 'B');
		emit(std::move(rec));
	}

	{
		LogFilter f;
		uint64_t next_seq = 0;
		std::vector<LogRecord> snap = snapshot_ring(f, &next_seq);
		CHECK(!snap.empty());
		const LogRecord &last = snap.back();
		CHECK(last.input_payload.size() <= 256u);
		CHECK(last.input_payload.find("truncated in memory ring") != std::string::npos);
		CHECK(last.output_payload.size() <= 256u);
		CHECK(last.output_payload.find("truncated in memory ring") != std::string::npos);
	}

	const std::string file_contents = read_file_all(log_path);
	CHECK(file_contents.find(std::string(1024u, 'A')) != std::string::npos);
	CHECK(file_contents.find(std::string(1024u, 'B')) != std::string::npos);

	/* 2. Entry cap eviction & filters */
	for (int i = 0; i < 8; ++i) {
		LogRecord rec;
		rec.level = (i == 6 || i % 2 == 1) ? LogLevel::Warn : LogLevel::Info;
		rec.component = (i < 4) ? "metal" : "scheduler";
		rec.model = (i == 6) ? "qwen3-8b" : "llama";
		rec.request_id = "req_loop_" + std::to_string(i);
		rec.message = "Item_" + std::to_string(i) + " TokenNeedle";
		emit(std::move(rec));
	}

	{
		LogFilter f;
		f.limit = 100u;
		std::vector<LogRecord> all_ring = snapshot_ring(f);
		CHECK(all_ring.size() <= 5u); /* ring_max_entries == 5 */
	}

	{
		LogFilter f;
		f.min_level = LogLevel::Warn;
		f.component = "scheduler";
		f.model = "qwen3-8b";
		f.query = "tokenneedle"; /* case-insensitive */
		uint64_t next_seq = 0;
		std::vector<LogRecord> filtered = snapshot_ring(f, &next_seq);
		CHECK(filtered.size() == 1u);
		CHECK_STR(filtered[0].model, "qwen3-8b");
		CHECK(filtered[0].level == LogLevel::Warn);
		CHECK(next_seq == filtered[0].seq);
	}

	/* 3. Condvar wakeup on emit() and notify_ring_shutdown() */
	uint64_t cursor = 0;
	(void)snapshot_ring(LogFilter{}, &cursor);

	std::atomic<bool> woke_on_emit{false};
	std::thread t1([&] {
		if (wait_for_ring(cursor, 5000, nullptr))
			woke_on_emit.store(true);
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
	CINDER_LOG_INFO("server", "wakeup_ping");
	t1.join();
	CHECK(woke_on_emit.load());

	(void)snapshot_ring(LogFilter{}, &cursor);
	std::atomic<bool> returned_on_shutdown{false};
	std::thread t2([&] {
		const bool res = wait_for_ring(cursor, 5000, nullptr);
		CHECK(!res);
		returned_on_shutdown.store(true);
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
	notify_ring_shutdown();
	t2.join();
	CHECK(returned_on_shutdown.load());

	shutdown();

	/* 4. UTF-8 boundary preservation, JSON round-trip, and bounded capacity on truncation */
	{
		LogConfig ucfg;
		ucfg.level = LogLevel::Info;
		ucfg.full_logging = true;
		ucfg.log_prompts = true;
		ucfg.stderr_enabled = false;
		ucfg.ring_max_entries = 4u;
		ucfg.ring_max_bytes = 64u * 1024u;
		ucfg.ring_entry_cap = 128u; /* 128 - 66 = 62 bytes kept (splits 4B and 3B UTF-8) */
		std::string uerr;
		CHECK(init(ucfg, &uerr) == 0);

		const std::string emoji = "\xf0\x9f\x98\x80"; /* 4-byte UTF-8 */
		const std::string euro = "\xe2\x82\xac";      /* 3-byte UTF-8 */
		std::string big_in;
		big_in.reserve(65536u);
		for (int i = 0; i < 16384; ++i)
			big_in.append(emoji);

		std::string big_out;
		big_out.reserve(65536u);
		for (int i = 0; i < 21845; ++i)
			big_out.append(euro);

		LogRecord rec;
		rec.level = LogLevel::Info;
		rec.component = "server";
		rec.message = "utf8_trunc_test";
		rec.input_payload = std::move(big_in);
		rec.output_payload = std::move(big_out);
		emit(std::move(rec));

		std::vector<LogRecord> snap = snapshot_ring(LogFilter{});
		CHECK(!snap.empty());
		const LogRecord &last = snap.back();
		CHECK(last.input_payload.size() <= 128u);
		CHECK(last.output_payload.size() <= 128u);
		CHECK(last.input_payload.capacity() <= 512u);
		CHECK(last.output_payload.capacity() <= 512u);

		const std::string suffix =
			"... [truncated in memory ring; full payload written to file/stderr]";
		const size_t in_pos = last.input_payload.find(suffix);
		CHECK(in_pos != std::string::npos);
		CHECK(in_pos + suffix.size() == last.input_payload.size());
		CHECK(in_pos % emoji.size() == 0u);
		for (size_t k = 0; k < in_pos; k += emoji.size())
			CHECK(last.input_payload.compare(k, emoji.size(), emoji) == 0);

		const size_t out_pos = last.output_payload.find(suffix);
		CHECK(out_pos != std::string::npos);
		CHECK(out_pos + suffix.size() == last.output_payload.size());
		CHECK(out_pos % euro.size() == 0u);
		for (size_t k = 0; k < out_pos; k += euro.size())
			CHECK(last.output_payload.compare(k, euro.size(), euro) == 0);

		const std::string json_line = format_record_json(last);
		LogRecord parsed;
		CHECK(parse_record_json(json_line, parsed));
		CHECK_STR(parsed.input_payload, last.input_payload);
		CHECK_STR(parsed.output_payload, last.output_payload);

		shutdown();
	}

	std::printf("  [PASS] RingBufferSink caps, truncation, filtering, and condvar pub/sub\n");
}

void test_runtime_config_updates()
{
	LogConfig cfg;
	cfg.level = LogLevel::Warn;
	cfg.stderr_enabled = false;
	std::string err;
	CHECK(init(cfg, &err) == 0);

	auto sink = std::make_shared<CaptureSink>();
	register_sink(sink);

	CHECK(runtime_state().configured_level == LogLevel::Warn);
	CHECK(runtime_state().effective_level == LogLevel::Warn);
	CHECK(!should_log(LogLevel::Info));
	CHECK(!should_log(LogLevel::Debug));

	/* Enable full_logging: raises effective_level -> Debug, forces log_prompts = true, emits WARN */
	std::string warn_msg;
	LogRuntimeState st1 = update_runtime_config(std::nullopt, std::nullopt, true, &warn_msg);
	CHECK(!warn_msg.empty());
	CHECK(st1.configured_level == LogLevel::Warn);
	CHECK(st1.effective_level == LogLevel::Debug);
	CHECK(st1.full_logging);
	CHECK(st1.log_prompts);
	CHECK(should_log(LogLevel::Debug));
	CHECK(log_prompts_enabled());
	CHECK(full_logging_enabled());

	auto captured = sink->snapshot();
	bool saw_warn = false;
	for (const auto &c : captured) {
		if (c.rec.level == LogLevel::Warn &&
		    c.rec.message.find("--full-logging") != std::string::npos) {
			saw_warn = true;
		}
	}
	CHECK(saw_warn);

	/* Disable full_logging + log_prompts: restores configured_level (Warn) */
	std::string warn_msg2;
	LogRuntimeState st2 = update_runtime_config(std::nullopt, false, false, &warn_msg2);
	CHECK(warn_msg2.empty());
	CHECK(st2.configured_level == LogLevel::Warn);
	CHECK(st2.effective_level == LogLevel::Warn);
	CHECK(!st2.full_logging);
	CHECK(!st2.log_prompts);
	CHECK(!should_log(LogLevel::Info));
	CHECK(!should_log(LogLevel::Debug));

	clear_extra_sinks();
	shutdown();

	/* Restore configured log_prompts=false after toggling full_logging on then off */
	{
		LogConfig pcfg;
		pcfg.level = LogLevel::Info;
		pcfg.log_prompts = false;
		pcfg.full_logging = false;
		pcfg.stderr_enabled = false;
		CHECK(init(pcfg, &err) == 0);
		CHECK(!log_prompts_enabled());
		CHECK(!runtime_state().log_prompts);

		LogRuntimeState s_on = update_runtime_config(std::nullopt, std::nullopt, true);
		CHECK(s_on.full_logging);
		CHECK(s_on.log_prompts);
		CHECK(log_prompts_enabled());

		LogRuntimeState s_off = update_runtime_config(std::nullopt, std::nullopt, false);
		CHECK(!s_off.full_logging);
		CHECK(!s_off.log_prompts);
		CHECK(!log_prompts_enabled());
		CHECK(!runtime_state().log_prompts);

		/* Explicit log_prompts=true survives disabling full_logging */
		LogRuntimeState s_both = update_runtime_config(std::nullopt, true, true);
		CHECK(s_both.full_logging);
		CHECK(s_both.log_prompts);
		CHECK(log_prompts_enabled());

		LogRuntimeState s_keep = update_runtime_config(std::nullopt, std::nullopt, false);
		CHECK(!s_keep.full_logging);
		CHECK(s_keep.log_prompts);
		CHECK(log_prompts_enabled());
		CHECK(runtime_state().log_prompts);

		shutdown();
	}

	std::printf(
		"  [PASS] update_runtime_config level/log_prompts restore and WARN audit banner\n");
}

void test_extra_sink_reentrancy_and_dtor_logging()
{
	class ReentrantSink final : public LogSink
	{
	public:
		void write(const LogRecord &rec, std::string_view, std::string_view) override
		{
			calls.fetch_add(1);
			if (rec.component == "outer") {
				CINDER_LOG_INFO("reentrant", "logged inside write()");
				LogRecord inner;
				inner.level = LogLevel::Info;
				inner.component = "reentrant_emit";
				inner.message = "emitted inside write()";
				emit(std::move(inner));
			}
		}

		std::atomic<int> calls{0};
	};

	class DtorLogSink final : public LogSink
	{
	public:
		explicit DtorLogSink(std::atomic<bool> &flag) : dtor_logged_(flag) {}

		~DtorLogSink() override
		{
			CINDER_LOG_INFO("dtor_sink", "logged inside ~DtorLogSink()");
			dtor_logged_.store(true);
		}

		void write(const LogRecord &, std::string_view, std::string_view) override {}

	private:
		std::atomic<bool> &dtor_logged_;
	};

	LogConfig cfg;
	cfg.level = LogLevel::Info;
	cfg.stderr_enabled = false;
	std::string err;
	CHECK(init(cfg, &err) == 0);

	auto reentrant = std::make_shared<ReentrantSink>();
	register_sink(reentrant);

	{
		LogRecord outer;
		outer.level = LogLevel::Info;
		outer.component = "outer";
		outer.message = "trigger reentrant sink";
		emit(std::move(outer));
	}

	CHECK(reentrant->calls.load() == 1);
	{
		LogFilter f;
		f.component = "reentrant";
		CHECK(snapshot_ring(f).size() == 1u);
		f.component = "reentrant_emit";
		CHECK(snapshot_ring(f).size() == 1u);
	}

	clear_extra_sinks();

	std::atomic<bool> dtor_logged{false};
	register_sink(std::make_shared<DtorLogSink>(dtor_logged));
	clear_extra_sinks();
	CHECK(dtor_logged.load());
	{
		LogFilter f;
		f.component = "dtor_sink";
		CHECK(snapshot_ring(f).size() == 1u);
	}

	/* Also verify shutdown() destroys extra sinks outside g_sink_mu without deadlocking */
	std::atomic<bool> dtor_logged_shutdown{false};
	register_sink(std::make_shared<DtorLogSink>(dtor_logged_shutdown));
	shutdown();
	CHECK(dtor_logged_shutdown.load());

	std::printf("  [PASS] extra-sink write re-entrancy guard and destructor lock safety\n");
}

void test_pluggable_and_os_log_sinks()
{
	LogConfig cfg;
	cfg.level = LogLevel::Debug;
	cfg.os_log = true;
	cfg.full_logging = true;
	cfg.log_prompts = true;
	cfg.stderr_enabled = false;
	std::string err;
	CHECK(init(cfg, &err) == 0);

	auto sink = std::make_shared<CaptureSink>();
	register_sink(sink);

	LogRecord rec;
	rec.level = LogLevel::Info;
	rec.component = "metal";
	rec.message = "os_log_smoke Authorization: Bearer topsecret";
	rec.input_payload = "sensitive user prompt never sent to os_log";
	rec.output_payload = "sensitive output never sent to os_log";
	emit(std::move(rec));

	auto items = sink->snapshot();
	bool found = false;
	for (const auto &item : items) {
		if (item.rec.component == "metal") {
			found = true;
			CHECK(item.rec.message.find("[REDACTED]") != std::string::npos);
			CHECK(item.rec.message.find("topsecret") == std::string::npos);
			CHECK(item.text.find("topsecret") == std::string::npos);
			CHECK(item.json.find("topsecret") == std::string::npos);
		}
	}
	CHECK(found);

	clear_extra_sinks();
	shutdown();
	std::printf("  [PASS] pluggable sink fan-out and macOS OsLogSink smoke test\n");
}

} /* namespace */

int main()
{
	std::printf("Running test_engine_log...\n");
	test_levels_and_formats();
	test_iso8601_timestamp();
	test_request_id_sanitization();
	test_secret_redaction();
	test_sensitive_log_fields_redacted();
	test_text_and_json_roundtrip();
	test_config_precedence();
	test_rotating_file_sink();
	test_ring_buffer_and_pubsub();
	test_runtime_config_updates();
	test_pluggable_and_os_log_sinks();
	test_extra_sink_reentrancy_and_dtor_logging();
	std::printf("test_engine_log: ALL PASSED\n");
	return 0;
}
