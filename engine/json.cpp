/*
 * Cinder Stage 2b.3a: engine/json.cpp
 *
 * Strict recursive-descent RFC 8259 JSON parser and serializer.
 */
#include "json.h"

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
	explicit Parser(std::string_view input, std::string *err)
		: s_(input), err_(err) {}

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
		if (errno == ERANGE || !endp || *endp != '\0' || !std::isfinite(d))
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
				obj[std::move(key)] = std::move(val);
				skip_ws();
				if (pos_ >= s_.size())
					return fail("unterminated object");
				if (s_[pos_] == '}') {
					pos_++;
					out = JsonValue(std::move(obj));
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
		if (c == '-' || (c >= '0' && c <= '9'))
			return parse_number(out);
		return fail("unexpected character");
	}
};

void stringify_into(std::string &out, const JsonValue &v)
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
			out.append("null");
		} else {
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
			stringify_into(out, arr[i]);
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
			stringify_into(out, kv.second);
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

int json_parse(std::string_view input, JsonValue &out, std::string *err)
{
	Parser p(input, err);
	return p.parse_root(out);
}

std::string json_stringify(const JsonValue &v)
{
	std::string out;
	out.reserve(128);
	stringify_into(out, v);
	return out;
}

} /* namespace cinder */
