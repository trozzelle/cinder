/*
 * Cinder CLI: src/cli/cinder_toml.h
 *
 * Zero-dependency parser for the TOML subset used by `router.toml`:
 *   - UTF-8 documents up to 1 MiB, `#` comments, LF or CRLF line endings
 *   - `[table]`, `[table.sub.name]`, `[[array_of_tables]]` and dotted keys (`a.b = 1`); a key or
 *     header has at most kTomlMaxKeyDepth dotted parts
 *   - basic "double-quoted" strings (\b \t \n \f \r \" \\ \uXXXX \UXXXXXXXX, except U+0000) and
 *     'literal' strings
 *   - signed 64-bit integers (decimal with `_` separators, 0x / 0o / 0b), IEEE-754 doubles, booleans
 *   - flat, possibly multi-line arrays of homogeneous scalars
 * Multi-line strings, inline tables, nested arrays, date/times and inf/nan are rejected.
 *
 * Every error is reported as exactly "<source>:<line>: <reason>".
 */
#ifndef CINDER_CLI_TOML_H
#define CINDER_CLI_TOML_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

/* Largest accepted document; anything bigger fails with -EFBIG. */
inline constexpr size_t kTomlMaxBytes = 1024u * 1024u;

/* Most dotted parts in one key or table header, so hostile input cannot nest tables deep enough
 * to exhaust the stack when the document is destroyed. */
inline constexpr size_t kTomlMaxKeyDepth = 16u;

enum class TomlType : uint8_t {
	String,
	Int,
	Float,
	Bool,
	Array,         /* flat array of scalars of one type: TomlValue::items */
	Table,         /* [table] or a table implied by a dotted key: TomlValue::table */
	ArrayOfTables, /* [[name]]: TomlValue::tables, one element per header */
};

struct TomlValue;

struct TomlTable {
	/* How the table came into being; the parser uses this to reject redefinitions. */
	enum class Origin : uint8_t {
		Implicit, /* parent of a deeper [a.b.c] header, never defined itself */
		Header,   /* defined by its own [name] / [[name]] header */
		Dotted,   /* created by a dotted key (`name.key = value`) */
	};

	std::map<std::string, TomlValue> entries;
	int    line   = 0; /* 1-based line that created the table; 0 for the document root */
	Origin origin = Origin::Implicit;

	const TomlValue *find(const std::string &key) const;
};

struct TomlValue {
	TomlType type = TomlType::String;
	int      line = 0; /* 1-based line where the key (or table header) starts */

	std::string            str;    /* String */
	int64_t                i = 0;  /* Int */
	double                 f = 0.0;/* Float */
	bool                   b = false; /* Bool */
	std::vector<TomlValue> items;  /* Array */
	TomlTable              table;  /* Table */
	std::vector<TomlTable> tables; /* ArrayOfTables */

	bool is_string() const { return type == TomlType::String; }
	bool is_int() const { return type == TomlType::Int; }
	bool is_float() const { return type == TomlType::Float; }
	bool is_number() const { return type == TomlType::Int || type == TomlType::Float; }
	bool is_bool() const { return type == TomlType::Bool; }
	bool is_array() const { return type == TomlType::Array; }
	bool is_table() const { return type == TomlType::Table; }
	bool is_array_of_tables() const { return type == TomlType::ArrayOfTables; }
	/* Int or Float as a double. */
	double as_double() const { return type == TomlType::Int ? static_cast<double>(i) : f; }
};

inline const TomlValue *TomlTable::find(const std::string &key) const
{
	auto it = entries.find(key);
	return it == entries.end() ? nullptr : &it->second;
}

/*
 * Parse `text` (UTF-8). `source_name` prefixes every diagnostic. Returns 0 on success;
 * -EFBIG when `text` exceeds kTomlMaxBytes; -EINVAL on malformed input, with *err set to
 * "<source_name>:<line>: <reason>". `out` is cleared first and left empty on failure.
 */
int parse_toml_string(std::string_view text,
		      const std::string &source_name,
		      TomlTable &out,
		      std::string *err = nullptr);

/*
 * Read and parse the file at `path` (diagnostics are prefixed with `path`). Returns 0, a
 * negated errno when the file cannot be read (*err = "<path>: <strerror>"), -EFBIG when it is
 * larger than kTomlMaxBytes, or -EINVAL on a syntax error.
 */
int parse_toml_file(const std::string &path, TomlTable &out, std::string *err = nullptr);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_TOML_H */
