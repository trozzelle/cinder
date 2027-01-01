/*
 * Cinder: base/log/log_format_redact.cpp
 *
 * Text/JSON log record formatting, JSON record parsing, linear-time secret
 * redaction, and request-id sanitization.
 */

#include "base/log.h"

#include "base/json.h"
#include "base/log/internal/log_internal.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <random>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>

namespace cinder::log
{

namespace
{

bool is_sensitive_field_key(std::string_view key)
{
	static constexpr std::string_view kSensitiveKeys[] = {
		"authorization", "x-api-key", "proxy-authorization", "cookie",
		"api-key",       "api_key",   "x_api_key",
	};
	for (std::string_view k : kSensitiveKeys) {
		if (detail::ascii_iequals(key, k))
			return true;
	}
	return false;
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

namespace detail
{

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

} /* namespace detail */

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
	out.append(detail::level_upper_name(rec.level));
	out.append(" [");
	out.append(rec.component.empty() ? std::string_view("engine")
	                                 : std::string_view(rec.component));
	out.append("] ");
	detail::append_escaped_single_line(out, rec.message);

	if (!rec.request_id.empty()) {
		out.append(" request_id=");
		out.append(rec.request_id);
	}
	if (!rec.model.empty()) {
		out.append(" model=");
		if (detail::needs_quoted_value(rec.model))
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
			if (detail::needs_quoted_value(f.str_val))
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
				if (!detail::ascii_iequals(text.substr(i, hdr.size()), hdr))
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
			if (i + 6u < n && detail::ascii_iequals(text.substr(i, 6u), "bearer") &&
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
