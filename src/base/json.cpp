/*
 * Cinder Stage 2b.3a: engine/json.cpp
 *
 * Strict recursive-descent RFC 8259 JSON parser and serializer.
 */
#include "base/json.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cinder {

namespace {

constexpr uint32_t kMaxJsonDepth = 128u;

void append_utf8(std::string &out, uint32_t cp)
{
	if (cp <= 0x7Fu) {
		out.push_back(static_cast<char>(cp));
	} else if (cp <= 0x7FFu) {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0xFFFFu) {
		out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp <= 0x10FFFFu) {
		out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
}

class Parser {
public:
	explicit Parser(std::string_view input, std::string *err, bool preserve_key_order = false,
	                bool reject_duplicate_keys = false, bool allow_nonfinite = false)
	    : s_(input), err_(err), preserve_key_order_(preserve_key_order),
	      reject_duplicate_keys_(reject_duplicate_keys), allow_nonfinite_(allow_nonfinite)
	{
	}

	int parse_root(JsonValue &out)
	{
		skip_ws();
		int rc = parse_value(out, 0u);
		if (rc != 0)
			return rc;
		skip_ws();
		if (pos_ != s_.size())
			return fail("trailing characters after JSON value");
		return 0;
	}

private:
	std::string_view s_;
	size_t           pos_ = 0;
	std::string     *err_ = nullptr;
	bool             preserve_key_order_    = false;
	bool             reject_duplicate_keys_ = false;
	bool allow_nonfinite_ = false;

	int fail(const char *msg)
	{
		if (err_)
			*err_ = std::string("json parse error at offset ") +
				std::to_string(pos_) + ": " + msg;
		return -EINVAL;
	}

	void skip_ws()
	{
		while (pos_ < s_.size()) {
			char c = s_[pos_];
			if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
				pos_++;
			else
				break;
		}
	}

	bool parse_hex4(uint32_t &out)
	{
		if (pos_ + 4 > s_.size())
			return false;
		uint32_t v = 0;
		for (int i = 0; i < 4; i++) {
			char c = s_[pos_ + static_cast<size_t>(i)];
			uint32_t d = 0;
			if (c >= '0' && c <= '9')
				d = static_cast<uint32_t>(c - '0');
			else if (c >= 'a' && c <= 'f')
				d = static_cast<uint32_t>(c - 'a' + 10);
			else if (c >= 'A' && c <= 'F')
				d = static_cast<uint32_t>(c - 'A' + 10);
			else
				return false;
			v = (v << 4) | d;
		}
		pos_ += 4;
		out = v;
		return true;
	}

	int parse_string(std::string &out)
	{
		if (pos_ >= s_.size() || s_[pos_] != '"')
			return fail("expected '\"'");
		pos_++;
		out.clear();
		while (pos_ < s_.size()) {
			unsigned char uc = static_cast<unsigned char>(s_[pos_++]);
			if (uc == '"')
				return 0;
			if (uc < 0x20u)
				return fail("unescaped control character in string");
			if (uc != '\\') {
				out.push_back(static_cast<char>(uc));
				continue;
			}
			if (pos_ >= s_.size())
				return fail("unterminated escape sequence");
			char esc = s_[pos_++];
			switch (esc) {
			case '"':  out.push_back('"'); break;
			case '\\': out.push_back('\\'); break;
			case '/':  out.push_back('/'); break;
			case 'b':  out.push_back('\b'); break;
			case 'f':  out.push_back('\f'); break;
			case 'n':  out.push_back('\n'); break;
			case 'r':  out.push_back('\r'); break;
			case 't':  out.push_back('\t'); break;
			case 'u': {
				uint32_t cp = 0;
				if (!parse_hex4(cp))
					return fail("invalid \\uXXXX escape");
				if (cp >= 0xD800u && cp <= 0xDBFFu) {
					if (pos_ + 2 > s_.size() ||
					    s_[pos_] != '\\' || s_[pos_ + 1] != 'u')
						return fail("missing low surrogate after high surrogate");
					pos_ += 2;
					uint32_t low = 0;
					if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu)
						return fail("invalid low surrogate");
					cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
				} else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
					return fail("unexpected unpaired low surrogate");
				}
				append_utf8(out, cp);
				break;
			}
			default:
				return fail("invalid escape character");
			}
		}
		return fail("unterminated string");
	}

	int parse_number(JsonValue &out)
	{
		size_t start = pos_;
		if (pos_ < s_.size() && s_[pos_] == '-')
			pos_++;
		if (pos_ >= s_.size())
			return fail("incomplete number");
		if (s_[pos_] == '0') {
			pos_++;
		} else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
			while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9')
				pos_++;
		} else {
			return fail("invalid number");
		}
		bool is_float = false;
		if (pos_ < s_.size() && s_[pos_] == '.') {
			is_float = true;
			pos_++;
			if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
				return fail("missing fraction digits");
			while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9')
				pos_++;
		}
		if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
			is_float = true;
			pos_++;
			if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-'))
				pos_++;
			if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
				return fail("missing exponent digits");
			while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9')
				pos_++;
		}
		std::string tmp(s_.substr(start, pos_ - start));
		if (!is_float) {
			errno = 0;
			char *endp = nullptr;
			long long v = std::strtoll(tmp.c_str(), &endp, 10);
			if (errno == 0 && endp && *endp == '\0') {
				out = JsonValue(static_cast<int64_t>(v));
				return 0;
			}
		}
		errno = 0;
		char *endp = nullptr;
		double d = std::strtod(tmp.c_str(), &endp);
		if (!endp || *endp != '\0' || !std::isfinite(d))
			return fail("number out of range");
		out = JsonValue(d);
		return 0;
	}

	int parse_value(JsonValue &out, uint32_t depth)
	{
		if (depth > kMaxJsonDepth)
			return fail("maximum nesting depth exceeded");
		skip_ws();
		if (pos_ >= s_.size())
			return fail("unexpected end of input");
		char c = s_[pos_];
		if (c == '"') {
			std::string str;
			int rc = parse_string(str);
			if (rc != 0)
				return rc;
			out = JsonValue(std::move(str));
			return 0;
		}
		if (c == '{') {
			pos_++;
			JsonValue::Object obj;
			std::vector<std::string> order;
			skip_ws();
			if (pos_ < s_.size() && s_[pos_] == '}') {
				pos_++;
				out = JsonValue(std::move(obj));
				return 0;
			}
			for (;;) {
				skip_ws();
				std::string key;
				int rc = parse_string(key);
				if (rc != 0)
					return rc;
				skip_ws();
				if (pos_ >= s_.size() || s_[pos_] != ':')
					return fail("expected ':' after object key");
				pos_++;
				JsonValue val;
				rc = parse_value(val, depth + 1u);
				if (rc != 0)
					return rc;
				auto [it, inserted] = obj.try_emplace(key);
				if (!inserted && reject_duplicate_keys_)
					return fail("duplicate key in object");
				if (inserted && preserve_key_order_)
					order.push_back(it->first);
				it->second = std::move(val);
				skip_ws();
				if (pos_ >= s_.size())
					return fail("unterminated object");
				if (s_[pos_] == '}') {
					pos_++;
					out = JsonValue(std::move(obj));
					if (preserve_key_order_)
						out.set_key_order(std::move(order));
					return 0;
				}
				if (s_[pos_] != ',')
					return fail("expected ',' or '}' in object");
				pos_++;
			}
		}
		if (c == '[') {
			pos_++;
			JsonValue::Array arr;
			skip_ws();
			if (pos_ < s_.size() && s_[pos_] == ']') {
				pos_++;
				out = JsonValue(std::move(arr));
				return 0;
			}
			for (;;) {
				JsonValue elem;
				int rc = parse_value(elem, depth + 1u);
				if (rc != 0)
					return rc;
				arr.push_back(std::move(elem));
				skip_ws();
				if (pos_ >= s_.size())
					return fail("unterminated array");
				if (s_[pos_] == ']') {
					pos_++;
					out = JsonValue(std::move(arr));
					return 0;
				}
				if (s_[pos_] != ',')
					return fail("expected ',' or ']' in array");
				pos_++;
			}
		}
		if (c == 't') {
			if (s_.substr(pos_, 4) != "true")
				return fail("invalid literal");
			pos_ += 4;
			out = JsonValue(true);
			return 0;
		}
		if (c == 'f') {
			if (s_.substr(pos_, 5) != "false")
				return fail("invalid literal");
			pos_ += 5;
			out = JsonValue(false);
			return 0;
		}
		if (c == 'n') {
			if (s_.substr(pos_, 4) != "null")
				return fail("invalid literal");
			pos_ += 4;
			out = JsonValue(nullptr);
			return 0;
		}
		if (allow_nonfinite_) {
			if (c == 'I' && s_.substr(pos_, 8) == "Infinity") {
				pos_ += 8;
				out = JsonValue(std::numeric_limits<double>::infinity());
				return 0;
			}
			if (c == '-' && s_.substr(pos_, 9) == "-Infinity") {
				pos_ += 9;
				out = JsonValue(-std::numeric_limits<double>::infinity());
				return 0;
			}
			if (c == 'N' && s_.substr(pos_, 3) == "NaN") {
				pos_ += 3;
				out = JsonValue(std::numeric_limits<double>::quiet_NaN());
				return 0;
			}
		}
		if (c == '-' || (c >= '0' && c <= '9'))
			return parse_number(out);
		return fail("unexpected character");
	}
};

void stringify_into(std::string &out, const JsonValue &v, bool allow_nonfinite = false)
{
	switch (v.type()) {
	case JsonValue::Type::Null:
		out.append("null");
		break;
	case JsonValue::Type::Bool:
		out.append(v.as_bool() ? "true" : "false");
		break;
	case JsonValue::Type::Int:
		out.append(std::to_string(v.as_int()));
		break;
	case JsonValue::Type::Number: {
		double d = v.as_double();
		if (!std::isfinite(d)) {
			if (!allow_nonfinite) {
				out.append("null");
			} else if (std::isnan(d)) {
				out.append("NaN");
			} else {
				out.append(d < 0.0 ? "-Infinity" : "Infinity");
			}
		} else {
			if (d == 0.0)
				d = 0.0; /* normalize -0.0 so compact round-trip is byte-identical */
			char buf[64];
			std::snprintf(buf, sizeof(buf), "%.17g", d);
			out.append(buf);
		}
		break;
	}
	case JsonValue::Type::String:
		json_append_escaped(out, v.as_string());
		break;
	case JsonValue::Type::Array: {
		out.push_back('[');
		const auto &arr = v.as_array();
		for (size_t i = 0; i < arr.size(); i++) {
			if (i > 0)
				out.push_back(',');
			stringify_into(out, arr[i], allow_nonfinite);
		}
		out.push_back(']');
		break;
	}
	case JsonValue::Type::Object: {
		out.push_back('{');
		bool first = true;
		for (const auto &kv : v.as_object()) {
			if (!first)
				out.push_back(',');
			first = false;
			json_append_escaped(out, kv.first);
			out.push_back(':');
			stringify_into(out, kv.second, allow_nonfinite);
		}
		out.push_back('}');
		break;
	}
	}
}

} /* namespace */

void json_append_escaped(std::string &out, std::string_view s)
{
	out.push_back('"');
	for (unsigned char c : s) {
		switch (c) {
		case '"':  out.append("\\\""); break;
		case '\\': out.append("\\\\"); break;
		case '\b': out.append("\\b"); break;
		case '\f': out.append("\\f"); break;
		case '\n': out.append("\\n"); break;
		case '\r': out.append("\\r"); break;
		case '\t': out.append("\\t"); break;
		default:
			if (c < 0x20u) {
				char buf[8];
				std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
				out.append(buf);
			} else {
				out.push_back(static_cast<char>(c));
			}
			break;
		}
	}
	out.push_back('"');
}

std::vector<const std::string *> JsonValue::ordered_keys() const
{
	std::vector<const std::string *> keys;
	if (!is_object())
		return keys;
	keys.reserve(o_.size());
	size_t covered = 0u;
	for (const std::string &k : key_order_) {
		auto it = o_.find(k);
		if (it != o_.end()) {
			keys.push_back(&it->first);
			covered++;
		}
	}
	if (covered != o_.size()) {
		for (const auto &kv : o_) {
			if (std::find(key_order_.begin(), key_order_.end(), kv.first) == key_order_.end())
				keys.push_back(&kv.first);
		}
	}
	return keys;
}

int json_parse(std::string_view input, JsonValue &out, std::string *err)
{
	Parser p(input, err);
	return p.parse_root(out);
}

int json_parse(std::string_view input, JsonValue &out, std::string *err, const JsonParseOptions &opts)
{
	Parser p(input, err, opts.preserve_key_order, opts.reject_duplicate_keys,
	         opts.allow_nonfinite);
	return p.parse_root(out);
}

std::string json_stringify(const JsonValue &v)
{
	std::string out;
	out.reserve(128);
	stringify_into(out, v, false);
	return out;
}

std::string json_stringify_allow_nonfinite(const JsonValue &v)
{
	std::string out;
	out.reserve(128);
	stringify_into(out, v, true);
	return out;
}

namespace {

/* Python float repr(): shortest round-trip digits, fixed for 1e-4 <= |x| < 1e16, else d.ddde+XX. */
void append_python_float(std::string &out, double d)
{
	if (!std::isfinite(d)) {
		out.append("null");
		return;
	}
	char buf[48];
	for (int prec = 1; prec <= 17; prec++) {
		std::snprintf(buf, sizeof(buf), "%.*e", prec - 1, d);
		if (std::strtod(buf, nullptr) == d)
			break;
	}
	const char *p = buf;
	bool neg = false;
	if (*p == '-') {
		neg = true;
		p++;
	}
	std::string digits;
	while (*p && *p != 'e') {
		if (*p != '.')
			digits.push_back(*p);
		p++;
	}
	int exp10 = (*p == 'e') ? std::atoi(p + 1) : 0;
	while (digits.size() > 1u && digits.back() == '0')
		digits.pop_back();
	if (neg)
		out.push_back('-');
	if (exp10 >= -4 && exp10 < 16) {
		if (exp10 >= 0) {
			const size_t int_len = static_cast<size_t>(exp10) + 1u;
			if (digits.size() <= int_len) {
				out.append(digits);
				out.append(int_len - digits.size(), '0');
				out.append(".0");
			} else {
				out.append(digits, 0u, int_len);
				out.push_back('.');
				out.append(digits, int_len, std::string::npos);
			}
		} else {
			out.append("0.");
			out.append(static_cast<size_t>(-exp10 - 1), '0');
			out.append(digits);
		}
		return;
	}
	out.push_back(digits[0]);
	if (digits.size() > 1u) {
		out.push_back('.');
		out.append(digits, 1u, std::string::npos);
	}
	char ebuf[16];
	std::snprintf(ebuf, sizeof(ebuf), "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
	out.append(ebuf);
}
void append_escaped_python(std::string &out, std::string_view s, bool ensure_ascii)
{
	if (!ensure_ascii) {
		json_append_escaped(out, s);
		return;
	}
	out.push_back('"');
	for (size_t i = 0; i < s.size();) {
		const unsigned char c = static_cast<unsigned char>(s[i]);
		if (c < 0x80u) {
			switch (c) {
			case '"':  out.append("\\\""); break;
			case '\\': out.append("\\\\"); break;
			case '\b': out.append("\\b"); break;
			case '\f': out.append("\\f"); break;
			case '\n': out.append("\\n"); break;
			case '\r': out.append("\\r"); break;
			case '\t': out.append("\\t"); break;
			default:
				if (c < 0x20u) {
					char buf[8];
					std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
					out.append(buf);
				} else {
					out.push_back(static_cast<char>(c));
				}
				break;
			}
			i++;
			continue;
		}
		/* Decode UTF-8 scalar value; invalid bytes fall back to \u00XX. */
		uint32_t cp = 0u;
		size_t   n  = 0u;
		if ((c & 0xE0u) == 0xC0u && i + 1u < s.size()) {
			const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
			if ((b1 & 0xC0u) == 0x80u) {
				cp = ((c & 0x1Fu) << 6) | (b1 & 0x3Fu);
				if (cp >= 0x80u)
					n = 2u;
			}
		} else if ((c & 0xF0u) == 0xE0u && i + 2u < s.size()) {
			const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
			const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
			if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
				cp = ((c & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
				if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu))
					n = 3u;
			}
		} else if ((c & 0xF8u) == 0xF0u && i + 3u < s.size()) {
			const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
			const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
			const unsigned char b3 = static_cast<unsigned char>(s[i + 3u]);
			if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
				cp = ((c & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
				if (cp >= 0x10000u && cp <= 0x10FFFFu)
					n = 4u;
			}
		}
		if (n == 0u) {
			char buf[8];
			std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
			out.append(buf);
			i++;
		} else if (cp <= 0xFFFFu) {
			char buf[8];
			std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(cp));
			out.append(buf);
			i += n;
		} else {
			const uint32_t u  = cp - 0x10000u;
			const uint32_t hi = 0xD800u + (u >> 10);
			const uint32_t lo = 0xDC00u + (u & 0x3FFu);
			char buf[16];
			std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x",
				      static_cast<unsigned>(hi), static_cast<unsigned>(lo));
			out.append(buf);
			i += n;
		}
	}
	out.push_back('"');
}

bool dumps_python_into(std::string &out, const JsonValue &v, const JsonDumpsOptions &o, int level)
{
	auto check_cap = [&](size_t add) -> bool {
		if (o.max_bytes == 0u)
			return true;
		return out.size() <= o.max_bytes && add <= o.max_bytes - out.size();
	};
	const char *item_sep = o.compact ? "," : ", ";
	const char *key_sep  = o.compact ? ":" : ": ";
	auto newline_indent = [&](int lvl) -> bool {
		const size_t ind = o.indent > 0 ? static_cast<size_t>(o.indent) : 0u;
		const size_t lv  = lvl > 0 ? static_cast<size_t>(lvl) : 0u;
		if (ind > 0u && lv > (SIZE_MAX - 1u) / ind)
			return false;
		const size_t spaces = ind * lv;
		if (!check_cap(1u + spaces))
			return false;
		out.push_back('\n');
		out.append(spaces, ' ');
		return true;
	};
	switch (v.type()) {
	case JsonValue::Type::Number:
		append_python_float(out, v.as_double());
		return check_cap(0u);
	case JsonValue::Type::String:
		if (o.max_bytes > 0u && !check_cap(v.as_string().size() + 2u))
			return false;
		append_escaped_python(out, v.as_string(), o.ensure_ascii);
		return check_cap(0u);
	case JsonValue::Type::Array: {
		const auto &arr = v.as_array();
		if (arr.empty()) {
			if (!check_cap(2u))
				return false;
			out.append("[]");
			return true;
		}
		if (!check_cap(1u))
			return false;
		out.push_back('[');
		for (size_t i = 0; i < arr.size(); i++) {
			if (i > 0) {
				const char *sep = o.indent >= 0 ? "," : item_sep;
				if (!check_cap(std::strlen(sep)))
					return false;
				out.append(sep);
			}
			if (o.indent >= 0 && !newline_indent(level + 1))
				return false;
			if (!dumps_python_into(out, arr[i], o, level + 1))
				return false;
		}
		if (o.indent >= 0 && !newline_indent(level))
			return false;
		if (!check_cap(1u))
			return false;
		out.push_back(']');
		return true;
	}
	case JsonValue::Type::Object: {
		std::vector<const std::string *> keys;
		if (o.sort_keys) {
			const auto &obj = v.as_object();
			keys.reserve(obj.size());
			for (const auto &kv : obj)
				keys.push_back(&kv.first);
		} else {
			keys = v.ordered_keys();
		}
		if (keys.empty()) {
			if (!check_cap(2u))
				return false;
			out.append("{}");
			return true;
		}
		if (!check_cap(1u))
			return false;
		out.push_back('{');
		bool first = true;
		for (const std::string *k : keys) {
			if (!first) {
				const char *sep = o.indent >= 0 ? "," : item_sep;
				if (!check_cap(std::strlen(sep)))
					return false;
				out.append(sep);
			}
			first = false;
			if (o.indent >= 0 && !newline_indent(level + 1))
				return false;
			if (o.max_bytes > 0u && !check_cap(k->size() + 2u))
				return false;
			append_escaped_python(out, *k, o.ensure_ascii);
			if (!check_cap(std::strlen(key_sep)))
				return false;
			out.append(key_sep);
			if (!dumps_python_into(out, *v.find(*k), o, level + 1))
				return false;
		}
		if (o.indent >= 0 && !newline_indent(level))
			return false;
		if (!check_cap(1u))
			return false;
		out.push_back('}');
		return true;
	}
	default:
		stringify_into(out, v);
		return check_cap(0u);
	}
}

} /* namespace */

int json_dumps_python(const JsonValue &v, const JsonDumpsOptions &opts, std::string &out)
{
	out.clear();
	out.reserve(128);
	if (!dumps_python_into(out, v, opts, 0)) {
		out.clear();
		return -E2BIG;
	}
	return 0;
}

std::string json_dumps_python(const JsonValue &v, const JsonDumpsOptions &opts)
{
	std::string out;
	(void)json_dumps_python(v, opts, out);
	return out;
}

} /* namespace cinder */
