/*
 * Cinder CLI: src/cli/cinder_toml.cpp
 *
 * Zero-dependency TOML subset parser (see cinder_toml.h for the supported grammar).
 * A single-pass cursor parser: no recursion beyond one array level, and keys / headers are capped
 * at kTomlMaxKeyDepth parts, so hostile input can neither exhaust the stack while parsing nor build
 * tables nested deeply enough to do so when they are destroyed. Every diagnostic is
 * "<source>:<line>: <reason>".
 */
#include "cli/cinder_toml.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }

bool is_bare_key_char(char c)
{
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || is_digit(c) || c == '_' || c == '-';
}

/* TOML forbids control characters other than TAB inside strings and comments. */
bool is_control(char c)
{
	const unsigned char u = static_cast<unsigned char>(c);
	return (u < 0x20u && u != '\t') || u == 0x7Fu;
}

int hex_value(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	return -1;
}

/* Offset of the first byte that is not well-formed UTF-8 (or is NUL); npos when valid. */
size_t find_invalid_utf8(std::string_view s)
{
	size_t       i = 0u;
	const size_t n = s.size();
	while (i < n) {
		const unsigned char c = static_cast<unsigned char>(s[i]);
		if (c == 0u)
			return i;
		if (c < 0x80u) {
			++i;
			continue;
		}
		size_t   len = 0u;
		uint32_t cp  = 0u;
		uint32_t min = 0u;
		if ((c & 0xE0u) == 0xC0u) {
			len = 2u;
			cp  = c & 0x1Fu;
			min = 0x80u;
		} else if ((c & 0xF0u) == 0xE0u) {
			len = 3u;
			cp  = c & 0x0Fu;
			min = 0x800u;
		} else if ((c & 0xF8u) == 0xF0u) {
			len = 4u;
			cp  = c & 0x07u;
			min = 0x10000u;
		} else {
			return i;
		}
		if (i + len > n)
			return i;
		for (size_t k = 1u; k < len; ++k) {
			const unsigned char cc = static_cast<unsigned char>(s[i + k]);
			if ((cc & 0xC0u) != 0x80u)
				return i;
			cp = (cp << 6) | (cc & 0x3Fu);
		}
		if (cp < min || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))
			return i;
		i += len;
	}
	return std::string_view::npos;
}

void append_utf8(std::string &out, uint32_t cp)
{
	if (cp < 0x80u) {
		out.push_back(static_cast<char>(cp));
	} else if (cp < 0x800u) {
		out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else if (cp < 0x10000u) {
		out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	} else {
		out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
		out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
	}
}

std::string join_path(const std::string &prefix, const std::string &key)
{
	return prefix.empty() ? key : prefix + "." + key;
}

/* Token text for diagnostics, shortened so a pathological line cannot flood a log. */
std::string clip(std::string_view s)
{
	constexpr size_t kMax = 48u;
	return s.size() <= kMax ? std::string(s) : std::string(s.substr(0u, kMax)) + "...";
}

enum class NumStatus { Ok, Invalid, IntRange, FloatRange };

/* Reads `digits (_ digits)*` into dst; '_' must sit between two digits. */
bool read_digits(std::string_view tok, size_t &p, std::string &dst)
{
	const size_t start = p;
	while (p < tok.size()) {
		const char ch = tok[p];
		if (is_digit(ch)) {
			dst.push_back(ch);
			++p;
		} else if (ch == '_' && p > start && is_digit(tok[p - 1u]) && p + 1u < tok.size() &&
			   is_digit(tok[p + 1u])) {
			++p;
		} else {
			break;
		}
	}
	return p > start;
}

NumStatus parse_number(std::string_view tok, TomlValue &out)
{
	/* 0x / 0o / 0b integers (unsigned magnitude that must fit in int64). */
	if (tok.size() > 2u && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'o' || tok[1] == 'b')) {
		const uint32_t base = tok[1] == 'x' ? 16u : (tok[1] == 'o' ? 8u : 2u);
		uint64_t       v    = 0u;
		bool           prev_digit = false;
		for (size_t i = 2u; i < tok.size(); ++i) {
			const char ch = tok[i];
			if (ch == '_') {
				if (!prev_digit || i + 1u >= tok.size())
					return NumStatus::Invalid;
				prev_digit = false;
				continue;
			}
			const int d = hex_value(ch);
			if (d < 0 || static_cast<uint32_t>(d) >= base)
				return NumStatus::Invalid;
			if (v > (UINT64_MAX - static_cast<uint64_t>(d)) / base)
				return NumStatus::IntRange;
			v          = v * base + static_cast<uint64_t>(d);
			prev_digit = true;
		}
		if (!prev_digit)
			return NumStatus::Invalid;
		if (v > static_cast<uint64_t>(INT64_MAX))
			return NumStatus::IntRange;
		out.type = TomlType::Int;
		out.i    = static_cast<int64_t>(v);
		return NumStatus::Ok;
	}

	size_t p   = 0u;
	bool   neg = false;
	if (!tok.empty() && (tok[0] == '+' || tok[0] == '-')) {
		neg = tok[0] == '-';
		p   = 1u;
	}
	std::string int_part;
	std::string frac_part;
	std::string exp_part;
	bool        exp_neg  = false;
	bool        is_float = false;
	if (!read_digits(tok, p, int_part))
		return NumStatus::Invalid;
	if (int_part.size() > 1u && int_part[0] == '0')
		return NumStatus::Invalid; /* leading zeros */
	if (p < tok.size() && tok[p] == '.') {
		is_float = true;
		++p;
		if (!read_digits(tok, p, frac_part))
			return NumStatus::Invalid;
	}
	if (p < tok.size() && (tok[p] == 'e' || tok[p] == 'E')) {
		is_float = true;
		++p;
		if (p < tok.size() && (tok[p] == '+' || tok[p] == '-')) {
			exp_neg = tok[p] == '-';
			++p;
		}
		if (!read_digits(tok, p, exp_part))
			return NumStatus::Invalid;
	}
	if (p != tok.size())
		return NumStatus::Invalid;

	if (!is_float) {
		const uint64_t limit = neg ? (static_cast<uint64_t>(INT64_MAX) + 1u) : static_cast<uint64_t>(INT64_MAX);
		uint64_t       mag   = 0u;
		for (char ch : int_part) {
			const uint64_t d = static_cast<uint64_t>(ch - '0');
			if (mag > (limit - d) / 10u)
				return NumStatus::IntRange;
			mag = mag * 10u + d;
		}
		out.type = TomlType::Int;
		out.i    = neg ? static_cast<int64_t>(0u - mag) : static_cast<int64_t>(mag);
		return NumStatus::Ok;
	}

	std::string text = int_part;
	if (!frac_part.empty())
		text += "." + frac_part;
	if (!exp_part.empty())
		text += std::string("e") + (exp_neg ? "-" : "+") + exp_part;
	const double v = std::strtod(text.c_str(), nullptr); /* the grammar above admits plain decimals only */
	if (!std::isfinite(v))
		return NumStatus::FloatRange;
	out.type = TomlType::Float;
	out.f    = neg ? -v : v;
	return NumStatus::Ok;
}

class Parser {
public:
	Parser(std::string_view text, const std::string &source, std::string *err)
	    : cur_(text.data()), end_(text.data() + text.size()), source_(source), err_(err)
	{
	}

	int run(TomlTable &root);

private:
	const char        *cur_;
	const char        *end_;
	const std::string &source_;
	std::string       *err_;
	int                line_ = 1;
	TomlTable         *root_ = nullptr;
	std::string        table_path_; /* dotted name of the table that bare keys currently land in */

	bool eof() const { return cur_ >= end_; }
	char peek(size_t off = 0u) const
	{
		return cur_ + off < end_ ? cur_[off] : '\0'; /* NUL never occurs in validated input */
	}

	int fail_at(int line, const std::string &msg)
	{
		if (err_)
			*err_ = source_ + ":" + std::to_string(line) + ": " + msg;
		return -EINVAL;
	}
	int fail(const std::string &msg) { return fail_at(line_, msg); }

	void skip_blanks()
	{
		while (!eof() && (*cur_ == ' ' || *cur_ == '\t'))
			++cur_;
	}
	bool at_newline() const { return peek() == '\n' || (peek() == '\r' && peek(1u) == '\n'); }
	void consume_newline()
	{
		if (*cur_ == '\r')
			++cur_;
		++cur_;
		++line_;
	}
	int skip_comment();
	int skip_blanks_comments_newlines();
	int expect_end_of_line(const char *what);

	int parse_key_path(std::vector<std::string> &parts);
	int parse_key_value(TomlTable &tbl);
	int assign_key(TomlTable &tbl, const std::vector<std::string> &parts, TomlValue &&v, int line);
	int parse_table_header(TomlTable *&cur);
	int descend_header(TomlTable *&t, const std::string &part, const std::string &path, int line);

	int parse_value(TomlValue &out);
	int parse_scalar(TomlValue &out);
	int parse_array(TomlValue &out);
	int parse_basic_string(std::string &out);
	int parse_literal_string(std::string &out);
	int parse_escape(std::string &out);
};

int Parser::skip_comment()
{
	/* Positioned on '#'; leaves the cursor on the terminating newline (or at EOF). */
	while (!eof() && *cur_ != '\n') {
		if (*cur_ == '\r') {
			if (peek(1u) == '\n')
				break;
			return fail("control character in comment");
		}
		if (is_control(*cur_))
			return fail("control character in comment");
		++cur_;
	}
	return 0;
}

int Parser::skip_blanks_comments_newlines()
{
	for (;;) {
		skip_blanks();
		if (eof())
			return 0;
		if (*cur_ == '#') {
			if (int rc = skip_comment())
				return rc;
		} else if (at_newline()) {
			consume_newline();
		} else {
			return 0;
		}
	}
}

int Parser::expect_end_of_line(const char *what)
{
	skip_blanks();
	if (!eof() && *cur_ == '#') {
		if (int rc = skip_comment())
			return rc;
	}
	if (eof())
		return 0;
	if (at_newline()) {
		consume_newline();
		return 0;
	}
	return fail(std::string("unexpected characters after ") + what);
}

int Parser::run(TomlTable &root)
{
	root_ = &root;
	TomlTable *cur = &root;
	if (end_ - cur_ >= 3 && static_cast<unsigned char>(cur_[0]) == 0xEFu &&
	    static_cast<unsigned char>(cur_[1]) == 0xBBu && static_cast<unsigned char>(cur_[2]) == 0xBFu)
		cur_ += 3;

	while (!eof()) {
		skip_blanks();
		if (eof())
			break;
		if (at_newline()) {
			consume_newline();
			continue;
		}
		if (*cur_ == '#') {
			if (int rc = skip_comment())
				return rc;
			continue;
		}
		if (*cur_ == '[') {
			if (int rc = parse_table_header(cur))
				return rc;
			if (int rc = expect_end_of_line("table header"))
				return rc;
		} else {
			if (int rc = parse_key_value(*cur))
				return rc;
			if (int rc = expect_end_of_line("value"))
				return rc;
		}
	}
	return 0;
}

int Parser::parse_key_path(std::vector<std::string> &parts)
{
	parts.clear();
	for (;;) {
		skip_blanks();
		std::string part;
		const char  c = peek();
		if (c == '"') {
			if (int rc = parse_basic_string(part))
				return rc;
		} else if (c == '\'') {
			if (int rc = parse_literal_string(part))
				return rc;
		} else {
			const char *start = cur_;
			while (!eof() && is_bare_key_char(*cur_))
				++cur_;
			if (cur_ == start)
				return fail("expected a key");
			part.assign(start, static_cast<size_t>(cur_ - start));
		}
		parts.push_back(std::move(part));
		if (parts.size() > kTomlMaxKeyDepth)
			return fail("key has more than " + std::to_string(kTomlMaxKeyDepth) + " dotted parts");
		skip_blanks();
		if (peek() == '.') {
			++cur_;
			continue;
		}
		return 0;
	}
}

int Parser::parse_key_value(TomlTable &tbl)
{
	const int                line0 = line_;
	std::vector<std::string> parts;
	if (int rc = parse_key_path(parts))
		return rc;
	skip_blanks();
	if (peek() != '=')
		return fail("expected '=' after key");
	++cur_;
	skip_blanks();
	TomlValue v;
	if (int rc = parse_value(v))
		return rc;
	v.line = line0;
	return assign_key(tbl, parts, std::move(v), line0);
}

int Parser::assign_key(TomlTable &tbl, const std::vector<std::string> &parts, TomlValue &&v, int line)
{
	TomlTable  *t    = &tbl;
	std::string path = table_path_;
	for (size_t i = 0u; i + 1u < parts.size(); ++i) {
		path      = join_path(path, parts[i]);
		auto it   = t->entries.find(parts[i]);
		if (it == t->entries.end()) {
			TomlValue nv;
			nv.type         = TomlType::Table;
			nv.line         = line;
			nv.table.line   = line;
			nv.table.origin = TomlTable::Origin::Dotted;
			it              = t->entries.emplace(parts[i], std::move(nv)).first;
		} else if (it->second.type != TomlType::Table) {
			return fail_at(line, "key '" + path + "' is already defined and is not a table");
		} else if (it->second.table.origin != TomlTable::Origin::Dotted) {
			return fail_at(line, "table '" + path + "' is already defined and cannot be extended with dotted keys");
		}
		t = &it->second.table;
	}
	const std::string &leaf = parts.back();
	if (!t->entries.try_emplace(leaf, std::move(v)).second)
		return fail_at(line, "duplicate key '" + join_path(path, leaf) + "'");
	return 0;
}

/* Walks one intermediate segment of a [a.b.c] header, creating implicit tables as needed. */
int Parser::descend_header(TomlTable *&t, const std::string &part, const std::string &path, int line)
{
	auto it = t->entries.find(part);
	if (it == t->entries.end()) {
		TomlValue nv;
		nv.type         = TomlType::Table;
		nv.line         = line;
		nv.table.line   = line;
		nv.table.origin = TomlTable::Origin::Implicit;
		it              = t->entries.emplace(part, std::move(nv)).first;
	}
	if (it->second.type == TomlType::Table) {
		t = &it->second.table;
		return 0;
	}
	if (it->second.type == TomlType::ArrayOfTables) {
		t = &it->second.tables.back(); /* sub-tables bind to the most recent [[element]] */
		return 0;
	}
	return fail_at(line, "key '" + path + "' is already defined and is not a table");
}

int Parser::parse_table_header(TomlTable *&cur)
{
	const int  line0    = line_;
	const bool is_array = peek(1u) == '[';
	cur_ += is_array ? 2 : 1;

	std::vector<std::string> parts;
	if (int rc = parse_key_path(parts))
		return rc;
	skip_blanks();
	if (peek() != ']')
		return fail(is_array ? "expected ']]' to close array of tables header"
				     : "expected ']' to close table header");
	++cur_;
	if (is_array) {
		if (peek() != ']')
			return fail("expected ']]' to close array of tables header");
		++cur_;
	}

	TomlTable  *t = root_;
	std::string path;
	for (size_t i = 0u; i + 1u < parts.size(); ++i) {
		path = join_path(path, parts[i]);
		if (int rc = descend_header(t, parts[i], path, line0))
			return rc;
	}

	const std::string &leaf = parts.back();
	const std::string  full = join_path(path, leaf);
	auto               it   = t->entries.find(leaf);
	if (!is_array) {
		if (it == t->entries.end()) {
			TomlValue nv;
			nv.type         = TomlType::Table;
			nv.line         = line0;
			nv.table.line   = line0;
			nv.table.origin = TomlTable::Origin::Header;
			it              = t->entries.emplace(leaf, std::move(nv)).first;
		} else if (it->second.type != TomlType::Table) {
			return fail_at(line0, "key '" + full + "' is already defined and is not a table");
		} else if (it->second.table.origin == TomlTable::Origin::Header) {
			return fail_at(line0, "table '" + full + "' is already defined");
		} else if (it->second.table.origin == TomlTable::Origin::Dotted) {
			return fail_at(line0, "table '" + full + "' was already defined via dotted keys");
		} else {
			/* An implicit parent (from a deeper header) may be defined explicitly once. */
			it->second.table.origin = TomlTable::Origin::Header;
			it->second.table.line   = line0;
			it->second.line         = line0;
		}
		cur = &it->second.table;
	} else {
		if (it == t->entries.end()) {
			TomlValue nv;
			nv.type = TomlType::ArrayOfTables;
			nv.line = line0;
			it      = t->entries.emplace(leaf, std::move(nv)).first;
		} else if (it->second.type != TomlType::ArrayOfTables) {
			return fail_at(line0, "key '" + full + "' is already defined and is not an array of tables");
		}
		TomlTable elem;
		elem.line   = line0;
		elem.origin = TomlTable::Origin::Header;
		it->second.tables.push_back(std::move(elem));
		cur = &it->second.tables.back();
	}
	table_path_ = full;
	return 0;
}

int Parser::parse_value(TomlValue &out)
{
	const char c = peek();
	if (eof() || c == '\n' || c == '\r' || c == '#')
		return fail("expected a value");
	if (c == '"') {
		if (peek(1u) == '"' && peek(2u) == '"')
			return fail("multi-line strings are not supported");
		out.type = TomlType::String;
		return parse_basic_string(out.str);
	}
	if (c == '\'') {
		if (peek(1u) == '\'' && peek(2u) == '\'')
			return fail("multi-line strings are not supported");
		out.type = TomlType::String;
		return parse_literal_string(out.str);
	}
	if (c == '[')
		return parse_array(out);
	if (c == '{')
		return fail("inline tables are not supported");
	return parse_scalar(out);
}

int Parser::parse_scalar(TomlValue &out)
{
	const char *start = cur_;
	while (!eof()) {
		const char c = *cur_;
		if (c == ' ' || c == '\t' || c == ',' || c == ']' || c == '}' || c == '#' || c == '\n' || c == '\r')
			break;
		++cur_;
	}
	const std::string_view tok(start, static_cast<size_t>(cur_ - start));
	if (tok.empty())
		return fail("expected a value");
	if (tok == "true" || tok == "false") {
		out.type = TomlType::Bool;
		out.b    = tok == "true";
		return 0;
	}
	switch (parse_number(tok, out)) {
	case NumStatus::Ok:
		return 0;
	case NumStatus::IntRange:
		return fail("integer out of range '" + clip(tok) + "'");
	case NumStatus::FloatRange:
		return fail("float out of range '" + clip(tok) + "'");
	case NumStatus::Invalid:
		break;
	}
	return fail("invalid value '" + clip(tok) + "'");
}

int Parser::parse_array(TomlValue &out)
{
	const int start_line = line_;
	++cur_; /* '[' */
	out.type = TomlType::Array;
	for (;;) {
		if (int rc = skip_blanks_comments_newlines())
			return rc;
		if (eof())
			return fail_at(start_line, "unterminated array");
		if (*cur_ == ']') {
			++cur_;
			return 0;
		}
		if (*cur_ == '[')
			return fail("nested arrays are not supported");
		if (*cur_ == '{')
			return fail("inline tables are not supported");

		TomlValue item;
		item.line = line_;
		if (int rc = parse_value(item))
			return rc;
		if (!out.items.empty() && out.items.front().type != item.type)
			return fail_at(item.line, "array elements must all have the same type");
		out.items.push_back(std::move(item));

		if (int rc = skip_blanks_comments_newlines())
			return rc;
		if (eof())
			return fail_at(start_line, "unterminated array");
		if (*cur_ == ',') {
			++cur_;
			continue;
		}
		if (*cur_ == ']') {
			++cur_;
			return 0;
		}
		return fail("expected ',' or ']' in array");
	}
}

int Parser::parse_basic_string(std::string &out)
{
	++cur_; /* opening quote */
	out.clear();
	for (;;) {
		if (eof())
			return fail("unterminated string");
		const char c = *cur_;
		if (c == '"') {
			++cur_;
			return 0;
		}
		if (c == '\n' || c == '\r')
			return fail("unterminated string");
		if (c == '\\') {
			++cur_;
			if (int rc = parse_escape(out))
				return rc;
			continue;
		}
		if (is_control(c))
			return fail("control character in string");
		out.push_back(c);
		++cur_;
	}
}

int Parser::parse_literal_string(std::string &out)
{
	++cur_; /* opening quote */
	out.clear();
	for (;;) {
		if (eof())
			return fail("unterminated string");
		const char c = *cur_;
		if (c == '\'') {
			++cur_;
			return 0;
		}
		if (c == '\n' || c == '\r')
			return fail("unterminated string");
		if (is_control(c))
			return fail("control character in string");
		out.push_back(c);
		++cur_;
	}
}

int Parser::parse_escape(std::string &out)
{
	if (eof())
		return fail("unterminated string");
	const char c = *cur_++;
	switch (c) {
	case 'b': out.push_back('\b'); return 0;
	case 't': out.push_back('\t'); return 0;
	case 'n': out.push_back('\n'); return 0;
	case 'f': out.push_back('\f'); return 0;
	case 'r': out.push_back('\r'); return 0;
	case '"': out.push_back('"'); return 0;
	case '\\': out.push_back('\\'); return 0;
	case 'u':
	case 'U': {
		const int digits = c == 'u' ? 4 : 8;
		uint32_t  cp     = 0u;
		for (int i = 0; i < digits; ++i) {
			const int h = eof() ? -1 : hex_value(*cur_);
			if (h < 0)
				return fail("invalid unicode escape");
			cp = (cp << 4) | static_cast<uint32_t>(h);
			++cur_;
		}
		if (cp == 0u) /* would truncate the value wherever it becomes a C string (argv, paths) */
			return fail("NUL (\\u0000) is not allowed in strings");
		if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))
			return fail("invalid unicode scalar value in escape");
		append_utf8(out, cp);
		return 0;
	}
	default: {
		const bool printable = static_cast<unsigned char>(c) >= 0x20u && static_cast<unsigned char>(c) < 0x7Fu;
		return fail(std::string("invalid escape sequence '\\") + (printable ? std::string(1u, c) : "?") + "'");
	}
	}
}

} /* namespace */

int parse_toml_string(std::string_view text,
		      const std::string &source_name,
		      TomlTable &out,
		      std::string *err)
{
	out = TomlTable{};
	if (text.size() > kTomlMaxBytes) {
		if (err) {
			*err = source_name + ": document is larger than 1 MiB (limit " +
			       std::to_string(kTomlMaxBytes) + " bytes)";
		}
		return -EFBIG;
	}
	const size_t bad = find_invalid_utf8(text);
	if (bad != std::string_view::npos) {
		int line = 1;
		for (size_t i = 0u; i < bad; ++i) {
			if (text[i] == '\n')
				++line;
		}
		if (err)
			*err = source_name + ":" + std::to_string(line) + ": invalid UTF-8 byte sequence";
		return -EINVAL;
	}
	Parser parser(text, source_name, err);
	const int rc = parser.run(out);
	if (rc != 0)
		out = TomlTable{};
	return rc;
}

int parse_toml_file(const std::string &path, TomlTable &out, std::string *err)
{
	out = TomlTable{};
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		const int e = errno;
		if (err)
			*err = path + ": " + std::strerror(e);
		return -e;
	}
	struct FdCloser {
		int fd;
		~FdCloser() { ::close(fd); }
	} closer{fd};

	struct stat st{};
	if (::fstat(fd, &st) == 0) {
		if (S_ISDIR(st.st_mode)) {
			if (err)
				*err = path + ": " + std::strerror(EISDIR);
			return -EISDIR;
		}
		if (S_ISREG(st.st_mode) && static_cast<uint64_t>(st.st_size) > kTomlMaxBytes) {
			if (err) {
				*err = path + ": document is larger than 1 MiB (limit " +
				       std::to_string(kTomlMaxBytes) + " bytes)";
			}
			return -EFBIG;
		}
	}

	/* Read at most one byte past the cap so non-regular files cannot be unbounded either. */
	std::string text;
	char        buf[16384];
	for (;;) {
		const ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			if (err)
				*err = path + ": " + std::strerror(e);
			return -e;
		}
		if (n == 0)
			break;
		text.append(buf, static_cast<size_t>(n));
		if (text.size() > kTomlMaxBytes)
			break;
	}
	return parse_toml_string(text, path, out, err);
}

} /* namespace cinder::cli */
