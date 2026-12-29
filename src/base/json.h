/*
 * Cinder Stage 2b.3a: engine/json.h
 *
 * Zero-dependency RFC 8259 JSON parser and serializer shared by the MLX
 * safetensors loader, HuggingFace tokenizer.json loader, and cinder-serve
 * OpenAI HTTP/SSE server.
 */
#ifndef CINDER_ENGINE_JSON_H
#define CINDER_ENGINE_JSON_H

#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

class JsonValue {
public:
	enum class Type : uint8_t {
		Null   = 0,
		Bool   = 1,
		Int    = 2,
		Number = 3,
		String = 4,
		Array  = 5,
		Object = 6,
	};

	using Array  = std::vector<JsonValue>;
	using Object = std::map<std::string, JsonValue>;

	JsonValue() = default;
	JsonValue(std::nullptr_t) : type_(Type::Null) {}
	JsonValue(bool b) : type_(Type::Bool), b_(b) {}
	JsonValue(int32_t i) : type_(Type::Int), i_(i) {}
	JsonValue(uint32_t u) : type_(Type::Int), i_(static_cast<int64_t>(u)) {}
	JsonValue(int64_t i) : type_(Type::Int), i_(i) {}
	JsonValue(double d) : type_(Type::Number), d_(d) {}
	JsonValue(const char *s) : type_(Type::String), s_(s ? s : "") {}
	JsonValue(std::string s) : type_(Type::String), s_(std::move(s)) {}
	JsonValue(Array a) : type_(Type::Array), a_(std::move(a)) {}
	JsonValue(Object o) : type_(Type::Object), o_(std::move(o)) {}

	static JsonValue make_array() { return JsonValue(Array{}); }
	static JsonValue make_object() { return JsonValue(Object{}); }

	Type type() const { return type_; }
	bool is_null() const { return type_ == Type::Null; }
	bool is_bool() const { return type_ == Type::Bool; }
	bool is_int() const { return type_ == Type::Int; }
	bool is_number() const { return type_ == Type::Int || type_ == Type::Number; }
	bool is_string() const { return type_ == Type::String; }
	bool is_array() const { return type_ == Type::Array; }
	bool is_object() const { return type_ == Type::Object; }

	bool as_bool(bool def = false) const { return is_bool() ? b_ : def; }
	int64_t as_int(int64_t def = 0) const
	{
		if (type_ == Type::Int)
			return i_;
		if (type_ == Type::Number) {
			/* -2^63 is exact in IEEE-754 double; +2^63 is the first out-of-range value. */
			if (!std::isfinite(d_) ||
			    d_ < -9223372036854775808.0 ||
			    d_ >= 9223372036854775808.0) {
				return def;
			}
			return static_cast<int64_t>(d_);
		}
		return def;
	}
	double as_double(double def = 0.0) const
	{
		if (type_ == Type::Number)
			return d_;
		if (type_ == Type::Int)
			return static_cast<double>(i_);
		return def;
	}
	const std::string &as_string() const { return s_; }
	const Array &as_array() const { return a_; }
	Array &as_array() { return a_; }
	const Object &as_object() const { return o_; }
	Object &as_object() { return o_; }

	const JsonValue *find(const std::string &key) const
	{
		if (!is_object())
			return nullptr;
		auto it = o_.find(key);
		return it == o_.end() ? nullptr : &it->second;
	}

	JsonValue &operator[](const std::string &key)
	{
		if (!is_object()) {
			type_ = Type::Object;
			o_.clear();
			key_order_.clear();
		}
		auto [it, inserted] = o_.try_emplace(key);
		if (inserted)
			key_order_.push_back(key);
		return it->second;
	}

	/*
	 * Object keys in insertion order (operator[] inserts, and json_parse with
	 * JsonParseOptions::preserve_key_order). Falls back to sorted map order for
	 * keys the order list does not cover (e.g. objects built from a raw Object).
	 */
	std::vector<const std::string *> ordered_keys() const;

	/* Record parse-time key order for an object (used by json_parse). */
	void set_key_order(std::vector<std::string> order) { key_order_ = std::move(order); }

	void push_back(JsonValue v)
	{
		if (!is_array()) {
			type_ = Type::Array;
			a_.clear();
		}
		a_.push_back(std::move(v));
	}

private:
	Type        type_ = Type::Null;
	bool        b_    = false;
	int64_t     i_    = 0;
	double      d_    = 0.0;
	std::string s_;
	Array       a_;
	Object      o_;
	std::vector<std::string> key_order_;
};

struct JsonParseOptions {
	/* Record object key insertion order so JsonValue::ordered_keys() follows the source text. */
	bool preserve_key_order = false;
	/* Reject duplicate keys within any JSON object (required by strict canonical formats like FITQ). */
	bool reject_duplicate_keys = false;
	/* Accept Python json.dump() non-finite tokens (Infinity, -Infinity, NaN), e.g. HF config.json. */
	bool allow_nonfinite = false;
};

/* Parse UTF-8 JSON text into out. Returns 0 on success or -EINVAL on syntax error. */
int json_parse(std::string_view input, JsonValue &out, std::string *err = nullptr);
int json_parse(std::string_view input, JsonValue &out, std::string *err, const JsonParseOptions &opts);

/* Serialize JsonValue into compact RFC 8259 JSON string (object keys in sorted order). */
std::string json_stringify(const JsonValue &v);
/*
 * Same as json_stringify(), but emits Python json.dump() non-finite tokens
 * (Infinity, -Infinity, NaN) instead of null. Use when round-tripping
 * HuggingFace config.json files that may carry e.g. time_step_limit: [0.0, Infinity].
 */
std::string json_stringify_allow_nonfinite(const JsonValue &v);

/*
 * Python json.dumps(ensure_ascii=False, sort_keys=False)-compatible writer used to
 * render tool schemas and arguments exactly like Hugging Face chat templates'
 * `tojson` filter: insertion-ordered keys, ", " / ": " separators, optional
 * indentation, Python float repr.
 */
struct JsonDumpsOptions {
	int    indent       = -1;    /* < 0: single line */
	bool   compact      = false; /* true: "," / ":" separators (Python separators=(",", ":")) */
	bool   sort_keys    = false; /* true: lexicographical UTF-8 key order (Python sort_keys=True) */
	bool   ensure_ascii = false; /* true: escape non-ASCII code points as \uXXXX / surrogate pairs */
	size_t max_bytes    = 0u;    /* > 0: abort and return -E2BIG if serialized size exceeds max_bytes */
};
std::string json_dumps_python(const JsonValue &v, const JsonDumpsOptions &opts = {});
int         json_dumps_python(const JsonValue &v, const JsonDumpsOptions &opts, std::string &out);

/* Append escaped JSON string (including surrounding quotes) to out. */
void json_append_escaped(std::string &out, std::string_view s);

} /* namespace cinder */

#endif /* CINDER_ENGINE_JSON_H */
