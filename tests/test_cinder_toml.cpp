/*
 * Cinder CLI unit tests: tests/test_cinder_toml.cpp
 *
 * Offline, zero-GPU verification of:
 *   - the TOML subset parser (src/cli/cinder_toml.{h,cpp}): value types, escapes, tables,
 *     arrays of tables, dotted keys, CRLF, exact "<source>:<line>: <reason>" diagnostics, the
 *     1 MiB cap, the key depth cap and NUL rejection
 *   - the router.toml loader (src/cli/cinder_router_config.{h,cpp}): durations, strict
 *     validation, forbidden child flags, model path / cache resolution, cache discovery merge
 *   - `<model>:<profile>` route resolution and the request overlay for OpenAI chat, Anthropic
 *     Messages and OpenAI Responses bodies
 */
#include "cli/cinder_router_config.h"
#include "cli/cinder_toml.h"
#include "json.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace {

#define CHECK(cond)                                                                         \
	do {                                                                                \
		if (!(cond)) {                                                              \
			std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
			std::abort();                                                       \
		}                                                                           \
	} while (0)

#define CHECK_STR(actual, expected)                                                         \
	do {                                                                                \
		const std::string a_ = (actual);                                            \
		const std::string e_ = (expected);                                          \
		if (a_ != e_) {                                                             \
			std::fprintf(stderr,                                                \
				     "%s:%d: CHECK_STR failed: %s\n  actual:   %s\n  expected: %s\n", \
				     __FILE__, __LINE__, #actual, a_.c_str(), e_.c_str()); \
			std::abort();                                                       \
		}                                                                           \
	} while (0)

#define CHECK_CONTAINS(haystack, needle)                                                    \
	do {                                                                                \
		const std::string h_ = (haystack);                                          \
		const std::string n_ = (needle);                                            \
		if (h_.find(n_) == std::string::npos) {                                     \
			std::fprintf(stderr,                                                \
				     "%s:%d: CHECK_CONTAINS failed\n  text:   %s\n  needle: %s\n", \
				     __FILE__, __LINE__, h_.c_str(), n_.c_str());           \
			std::abort();                                                       \
		}                                                                           \
	} while (0)

/* ---- fixtures ---------------------------------------------------------------------------- */

void mkdir_p(const std::string &dir)
{
	for (size_t pos = 1u; pos <= dir.size(); ++pos) {
		if (pos == dir.size() || dir[pos] == '/') {
			const std::string part = dir.substr(0u, pos);
			(void)::mkdir(part.c_str(), 0755);
		}
	}
}

void write_file(const std::string &path, const std::string &content)
{
	const size_t slash = path.rfind('/');
	if (slash != std::string::npos)
		mkdir_p(path.substr(0u, slash));
	std::ofstream ofs(path, std::ios::out | std::ios::trunc | std::ios::binary);
	CHECK(ofs.is_open());
	ofs << content;
	CHECK(ofs.good());
}

struct TempDir {
	std::string path; /* canonical (no /tmp -> /private/tmp symlink surprises) */

	TempDir()
	{
		char tmpl[] = "/tmp/cinder_toml_test_XXXXXX";
		char *made  = ::mkdtemp(tmpl);
		CHECK(made != nullptr);
		char *real = ::realpath(made, nullptr);
		CHECK(real != nullptr);
		path = real;
		std::free(real);
	}
	~TempDir()
	{
		if (path.rfind("/private/tmp/cinder_toml_test_", 0u) == 0u ||
		    path.rfind("/tmp/cinder_toml_test_", 0u) == 0u) {
			const std::string cmd = "rm -rf '" + path + "'";
			int rc = std::system(cmd.c_str());
			(void)rc;
		}
	}
	std::string at(const std::string &rel) const { return path + "/" + rel; }
};

std::string join_lines(const std::vector<std::string> &lines)
{
	std::string out;
	for (const auto &l : lines)
		out += l + "\n";
	return out;
}

/* Cached-model fixture understood by list_cached_models()/resolve_model_arg(). */
std::string make_cached_model(const std::string &models_dir,
			      const std::string &dir_name,
			      const std::string &id,
			      const std::string &revision = "rev1",
			      const std::string &entry = "model.gguf")
{
	const std::string dir = models_dir + "/" + dir_name;
	write_file(dir + "/cinder-model.json",
		   "{\"id\":\"" + id + "\",\"format\":\"gguf\",\"entry\":\"" + entry +
			   "\",\"revision\":\"" + revision + "\",\"total_bytes\":1024}");
	write_file(dir + "/" + entry, "gguf");
	return dir + "/" + entry;
}

/* ---- TOML parser ------------------------------------------------------------------------- */

const TomlValue &need(const TomlTable &t, const std::string &key)
{
	const TomlValue *v = t.find(key);
	if (!v) {
		std::fprintf(stderr, "missing TOML key '%s'\n", key.c_str());
		std::abort();
	}
	return *v;
}

std::string full_document(const char *eol)
{
	const std::vector<std::string> lines = {
		"# router config",
		"[router]",
		"host = \"127.0.0.1\"   # trailing comment",
		"port = 18080",
		"idle_ttl = \"10m\"",
		"discover_cache = false",
		"ratio = 0.25",
		"neg = -42",
		"big = 9_007_199_254_740_993",
		"hex = 0xFF",
		"sci = 1.5e3",
		"",
		"[[models]]",
		"id = \"qwen\"",
		"model = 'C:\\literal\\path'",
		"aliases = [\"q\", \"default\",]",
		"extra_args = [",
		"  \"--wire-f32\",   # why",
		"  \"--no-hip-graph\",",
		"]",
		"",
		"[models.profiles.thinking]",
		"enable_thinking = true",
		"system_prompt = \"line1\\nline2\\t\\\"quoted\\\" \\\\ \\u00e9 \\U0001F600\"",
		"",
		"[models.profiles.fast]",
		"temperature = 0.2",
		"",
		"[[models]]",
		"id = \"second\"",
		"a.b.c = 1",
		"[models.profiles.\"odd name\"]",
		"top_k = 20",
	};
	std::string out;
	for (const auto &l : lines)
		out += l + eol;
	return out;
}

void check_full_document(const TomlTable &root)
{
	const TomlValue &router = need(root, "router");
	CHECK(router.is_table());
	CHECK(router.line == 2);
	CHECK_STR(need(router.table, "host").str, "127.0.0.1");
	CHECK(need(router.table, "host").line == 3);
	CHECK(need(router.table, "port").is_int() && need(router.table, "port").i == 18080);
	CHECK_STR(need(router.table, "idle_ttl").str, "10m");
	CHECK(need(router.table, "discover_cache").is_bool() && !need(router.table, "discover_cache").b);
	CHECK(need(router.table, "ratio").is_float() && need(router.table, "ratio").f == 0.25);
	CHECK(need(router.table, "neg").i == -42);
	CHECK(need(router.table, "big").i == 9007199254740993ll);
	CHECK(need(router.table, "hex").i == 255);
	CHECK(need(router.table, "sci").is_float() && need(router.table, "sci").f == 1500.0);

	const TomlValue &models = need(root, "models");
	CHECK(models.is_array_of_tables());
	CHECK(models.tables.size() == 2u);

	const TomlTable &m0 = models.tables[0];
	CHECK(m0.line == 13);
	CHECK_STR(need(m0, "id").str, "qwen");
	CHECK_STR(need(m0, "model").str, "C:\\literal\\path"); /* literal strings keep backslashes */
	const TomlValue &aliases = need(m0, "aliases");
	CHECK(aliases.is_array() && aliases.items.size() == 2u);
	CHECK_STR(aliases.items[0].str, "q");
	CHECK_STR(aliases.items[1].str, "default");
	const TomlValue &extra = need(m0, "extra_args");
	CHECK(extra.is_array() && extra.items.size() == 2u && extra.line == 17);
	CHECK_STR(extra.items[1].str, "--no-hip-graph");

	const TomlValue &profiles = need(m0, "profiles");
	CHECK(profiles.is_table());
	const TomlValue &thinking = need(profiles.table, "thinking");
	CHECK(thinking.is_table() && thinking.line == 22);
	CHECK(need(thinking.table, "enable_thinking").b);
	CHECK_STR(need(thinking.table, "system_prompt").str,
		  "line1\nline2\t\"quoted\" \\ \xC3\xA9 \xF0\x9F\x98\x80");
	CHECK(need(need(profiles.table, "fast").table, "temperature").f == 0.2);

	const TomlTable &m1 = models.tables[1];
	CHECK_STR(need(m1, "id").str, "second");
	const TomlValue &dotted = need(m1, "a");
	CHECK(dotted.is_table());
	CHECK(need(need(dotted.table, "b").table, "c").i == 1);
	const TomlValue &odd = need(need(m1, "profiles").table, "odd name");
	CHECK(odd.is_table() && need(odd.table, "top_k").i == 20);
}

void test_toml_document()
{
	TomlTable root;
	std::string err;
	CHECK(parse_toml_string(full_document("\n"), "router.toml", root, &err) == 0);
	check_full_document(root);

	/* CRLF documents parse identically (and keep the same line numbers). */
	TomlTable crlf;
	CHECK(parse_toml_string(full_document("\r\n"), "router.toml", crlf, &err) == 0);
	check_full_document(crlf);

	/* A UTF-8 BOM and an empty document are fine. */
	TomlTable bom;
	CHECK(parse_toml_string("\xEF\xBB\xBF" "a = 1\n", "bom.toml", bom, &err) == 0);
	CHECK(need(bom, "a").i == 1);
	TomlTable empty;
	CHECK(parse_toml_string("", "empty.toml", empty, &err) == 0 && empty.entries.empty());
	CHECK(parse_toml_string("# only a comment", "c.toml", empty, &err) == 0 && empty.entries.empty());

	/* Super-tables may be defined after their children, and dotted keys can extend each other. */
	TomlTable order;
	CHECK(parse_toml_string("[a.b]\nx = 1\n[a]\ny = 2\n", "order.toml", order, &err) == 0);
	CHECK(need(need(order, "a").table, "y").i == 2);
	CHECK(need(need(need(order, "a").table, "b").table, "x").i == 1);
	TomlTable dots;
	CHECK(parse_toml_string("a.b = 1\na.c = 2\n[t]\nk.j = \"v\"\n", "dots.toml", dots, &err) == 0);
	CHECK(need(need(dots, "a").table, "c").i == 2);

	/* Array of tables sub-tables bind to the most recent element. */
	TomlTable aot;
	CHECK(parse_toml_string("[[m]]\nn = 1\n[m.p.q]\nv = 1\n[[m]]\nn = 2\n[m.p.q]\nv = 2\n",
				"aot.toml", aot, &err) == 0);
	const TomlValue &m = need(aot, "m");
	CHECK(m.tables.size() == 2u);
	CHECK(need(need(need(m.tables[0], "p").table, "q").table, "v").i == 1);
	CHECK(need(need(need(m.tables[1], "p").table, "q").table, "v").i == 2);

	/* Integer forms. */
	TomlTable ints;
	CHECK(parse_toml_string("a = 0\nb = +7\nc = -0\nd = 0o17\ne = 0b101\nf = 9223372036854775807\n"
				"g = -9223372036854775808\nh = 1_000\n",
				"ints.toml", ints, &err) == 0);
	CHECK(need(ints, "b").i == 7 && need(ints, "d").i == 15 && need(ints, "e").i == 5);
	CHECK(need(ints, "f").i == INT64_MAX && need(ints, "g").i == INT64_MIN && need(ints, "h").i == 1000);

	std::printf("  [PASS] TOML document: values, escapes, tables, arrays of tables, dotted keys, CRLF\n");
}

void expect_toml_error(const std::string &text, int expected_rc, const std::string &expected_err)
{
	TomlTable root;
	std::string err;
	const int rc = parse_toml_string(text, "t.toml", root, &err);
	if (rc != expected_rc || err != expected_err) {
		std::fprintf(stderr, "TOML input: %s\n  rc=%d expected %d\n  err:      %s\n  expected: %s\n",
			     text.c_str(), rc, expected_rc, err.c_str(), expected_err.c_str());
		std::abort();
	}
	CHECK(root.entries.empty()); /* nothing half-parsed leaks out */
}

void test_toml_errors()
{
	expect_toml_error("a = \"abc\n", -EINVAL, "t.toml:1: unterminated string");
	expect_toml_error("a = 'abc", -EINVAL, "t.toml:1: unterminated string");
	expect_toml_error("x = 1\nx = 2\n", -EINVAL, "t.toml:2: duplicate key 'x'");
	expect_toml_error("[a]\nb = 1\nb = 2\n", -EINVAL, "t.toml:3: duplicate key 'a.b'");
	expect_toml_error("a.b = 1\na.b = 2\n", -EINVAL, "t.toml:2: duplicate key 'a.b'");
	expect_toml_error("[a]\nb = 1\n[a]\n", -EINVAL, "t.toml:3: table 'a' is already defined");
	expect_toml_error("a = 1\n[a]\n", -EINVAL, "t.toml:2: key 'a' is already defined and is not a table");
	expect_toml_error("[a]\nb.c = 1\n[a.b]\n", -EINVAL,
			  "t.toml:3: table 'a.b' was already defined via dotted keys");
	expect_toml_error("[a.b.c]\n[a]\nb.d = 1\n", -EINVAL,
			  "t.toml:3: table 'a.b' is already defined and cannot be extended with dotted keys");
	expect_toml_error("[[x]]\n[x]\n", -EINVAL, "t.toml:2: key 'x' is already defined and is not a table");
	expect_toml_error("x = 1\n[[x]]\n", -EINVAL,
			  "t.toml:2: key 'x' is already defined and is not an array of tables");
	expect_toml_error("s = \"bad \\q escape\"\n", -EINVAL, "t.toml:1: invalid escape sequence '\\q'");
	expect_toml_error("s = \"\\u12\"\n", -EINVAL, "t.toml:1: invalid unicode escape");
	expect_toml_error("s = \"\\ud800\"\n", -EINVAL, "t.toml:1: invalid unicode scalar value in escape");
	expect_toml_error("a 1\n", -EINVAL, "t.toml:1: expected '=' after key");
	expect_toml_error("= 1\n", -EINVAL, "t.toml:1: expected a key");
	expect_toml_error("a = \n", -EINVAL, "t.toml:1: expected a value");
	expect_toml_error("a = 1 2\n", -EINVAL, "t.toml:1: unexpected characters after value");
	expect_toml_error("[t] x\n", -EINVAL, "t.toml:1: unexpected characters after table header");
	expect_toml_error("\n\n[bad\n", -EINVAL, "t.toml:3: expected ']' to close table header");
	expect_toml_error("[[bad]\n", -EINVAL, "t.toml:1: expected ']]' to close array of tables header");
	expect_toml_error("a = [1, \"x\"]\n", -EINVAL, "t.toml:1: array elements must all have the same type");
	expect_toml_error("a = [1, 2.0]\n", -EINVAL, "t.toml:1: array elements must all have the same type");
	expect_toml_error("a = [[1]]\n", -EINVAL, "t.toml:1: nested arrays are not supported");
	expect_toml_error("a = {b = 1}\n", -EINVAL, "t.toml:1: inline tables are not supported");
	expect_toml_error("a = \"\"\"x\"\"\"\n", -EINVAL, "t.toml:1: multi-line strings are not supported");
	expect_toml_error("a = '''x'''\n", -EINVAL, "t.toml:1: multi-line strings are not supported");
	expect_toml_error("a = [1,\n2\n", -EINVAL, "t.toml:1: unterminated array");
	expect_toml_error("a = [1 2]\n", -EINVAL, "t.toml:1: expected ',' or ']' in array");
	expect_toml_error("a = [1,,2]\n", -EINVAL, "t.toml:1: expected a value");
	expect_toml_error("a = 1979-05-27\n", -EINVAL, "t.toml:1: invalid value '1979-05-27'");
	expect_toml_error("a = 99999999999999999999\n", -EINVAL,
			  "t.toml:1: integer out of range '99999999999999999999'");
	expect_toml_error("a = 9223372036854775808\n", -EINVAL,
			  "t.toml:1: integer out of range '9223372036854775808'");
	expect_toml_error("a = 007\n", -EINVAL, "t.toml:1: invalid value '007'");
	expect_toml_error("a = 1.\n", -EINVAL, "t.toml:1: invalid value '1.'");
	expect_toml_error("a = 1__0\n", -EINVAL, "t.toml:1: invalid value '1__0'");
	expect_toml_error("a = 1e999\n", -EINVAL, "t.toml:1: float out of range '1e999'");
	expect_toml_error("a = nan\n", -EINVAL, "t.toml:1: invalid value 'nan'");
	expect_toml_error("a = tru\n", -EINVAL, "t.toml:1: invalid value 'tru'");
	expect_toml_error("a = \"\xff\"\n", -EINVAL, "t.toml:1: invalid UTF-8 byte sequence");
	expect_toml_error("# fine\n# fine\nb = \"\xc3\"\n", -EINVAL, "t.toml:3: invalid UTF-8 byte sequence");
	expect_toml_error(std::string("a = \"x") + '\0' + "y\"\n", -EINVAL, "t.toml:1: invalid UTF-8 byte sequence");
	expect_toml_error("a = \"x\x01y\"\n", -EINVAL, "t.toml:1: control character in string");
	expect_toml_error("# bad \x01 comment\n", -EINVAL, "t.toml:1: control character in comment");
	/* An escaped NUL would truncate the value wherever it becomes a C string (argv, paths). */
	expect_toml_error("s = \"a\\u0000b\"\n", -EINVAL, "t.toml:1: NUL (\\u0000) is not allowed in strings");
	expect_toml_error("s = \"\\U00000000\"\n", -EINVAL, "t.toml:1: NUL (\\u0000) is not allowed in strings");
	expect_toml_error("\"k\\u0000\" = 1\n", -EINVAL, "t.toml:1: NUL (\\u0000) is not allowed in strings");
	expect_toml_error("a = 1\rb = 2\n", -EINVAL, "t.toml:1: unexpected characters after value");

	/* Line numbers keep counting through CRLF, multi-line arrays and comments. */
	expect_toml_error("a = [\r\n1,\r\n2,\r\n]\r\nb = \"oops\r\n", -EINVAL, "t.toml:5: unterminated string");
	expect_toml_error("a = [\n1, # c\n# only a comment\n2\n]\nb = \"x\n", -EINVAL,
			  "t.toml:6: unterminated string");
	expect_toml_error("a = [\n1,\n", -EINVAL, "t.toml:1: unterminated array");

	std::printf("  [PASS] TOML errors: exact <source>:<line>: <reason> diagnostics\n");
}

void test_toml_key_depth_cap()
{
	auto dotted = [](const char *part, size_t parts) {
		std::string s = part;
		for (size_t i = 1u; i < parts; ++i)
			s += std::string(".") + part;
		return s;
	};
	const std::string too_deep = "key has more than " + std::to_string(kTomlMaxKeyDepth) + " dotted parts";

	/* Keys and headers may use up to kTomlMaxKeyDepth parts ... */
	TomlTable   root;
	std::string err;
	CHECK(parse_toml_string(dotted("k", kTomlMaxKeyDepth) + " = 1\n[" + dotted("h", kTomlMaxKeyDepth) + "]\nv = 2\n",
				"t.toml", root, &err) == 0);
	/* ... and no more, in either position or as an array of tables. */
	expect_toml_error(dotted("k", kTomlMaxKeyDepth + 1u) + " = 1\n", -EINVAL, "t.toml:1: " + too_deep);
	expect_toml_error("x = 1\n[" + dotted("h", kTomlMaxKeyDepth + 1u) + "]\n", -EINVAL, "t.toml:2: " + too_deep);
	expect_toml_error("[[" + dotted("a", kTomlMaxKeyDepth + 1u) + "]]\n", -EINVAL, "t.toml:1: " + too_deep);

	/* A document that is one huge dotted key stops at the cap instead of nesting 300k tables, which
	 * would overflow the stack when they are destroyed. */
	const std::string hostile = dotted("x", 300000u) + " = 1\n";
	CHECK(hostile.size() < kTomlMaxBytes);
	expect_toml_error(hostile, -EINVAL, "t.toml:1: " + too_deep);

	std::printf("  [PASS] TOML key depth cap: dotted keys and headers nest at most %zu levels\n", kTomlMaxKeyDepth);
}

void test_toml_file_and_size_cap()
{
	TempDir td;
	TomlTable root;
	std::string err;

	/* A document of exactly 1 MiB is accepted; one byte more is -EFBIG. */
	std::string at_cap = std::string(kTomlMaxBytes - 1u, '#') + "\n";
	CHECK(at_cap.size() == kTomlMaxBytes);
	write_file(td.at("cap.toml"), at_cap);
	CHECK(parse_toml_file(td.at("cap.toml"), root, &err) == 0);

	std::string over_cap = at_cap + "a = 1\n";
	write_file(td.at("over.toml"), over_cap);
	CHECK(parse_toml_file(td.at("over.toml"), root, &err) == -EFBIG);
	CHECK_CONTAINS(err, td.at("over.toml") + ": document is larger than 1 MiB");
	CHECK(parse_toml_string(over_cap, "inline.toml", root, &err) == -EFBIG);
	CHECK_CONTAINS(err, "inline.toml: document is larger than 1 MiB");

	/* Syntax errors from a file are prefixed with the file path. */
	write_file(td.at("bad.toml"), "ok = 1\nbroken = \n");
	CHECK(parse_toml_file(td.at("bad.toml"), root, &err) == -EINVAL);
	CHECK_STR(err, td.at("bad.toml") + ":2: expected a value");

	/* Missing files and directories report the OS reason. */
	CHECK(parse_toml_file(td.at("missing.toml"), root, &err) == -ENOENT);
	CHECK_STR(err, td.at("missing.toml") + ": No such file or directory");
	CHECK(parse_toml_file(td.path, root, &err) == -EISDIR);
	CHECK_CONTAINS(err, td.path + ": ");

	write_file(td.at("good.toml"), "[router]\nport = 1\n");
	CHECK(parse_toml_file(td.at("good.toml"), root, &err) == 0);
	CHECK(need(need(root, "router").table, "port").i == 1);

	std::printf("  [PASS] TOML files: 1 MiB cap (-EFBIG), path-prefixed diagnostics, OS errors\n");
}

/* ---- durations --------------------------------------------------------------------------- */

void test_parse_duration()
{
	struct Case {
		const char *text;
		uint32_t    sec;
	};
	const Case good[] = {
		{"off", 0u},    {"OFF", 0u},   {"0", 0u},      {"0s", 0u},   {"45", 45u},     {"90s", 90u},
		{"10m", 600u},  {"1.5h", 5400u}, {"1.5m", 90u}, {" 2H ", 7200u}, {"0.5m", 30u}, {"4294967295", 4294967295u},
		{"1h", 3600u},
	};
	for (const auto &c : good) {
		uint32_t sec = 123u;
		if (!parse_duration_sec(c.text, sec) || sec != c.sec) {
			std::fprintf(stderr, "parse_duration_sec(\"%s\") -> %u, expected %u\n", c.text, sec, c.sec);
			std::abort();
		}
	}

	const char *bad[] = {"", " ", "abc", "10x", "-5", "+5", "1.5", ".5s", "5.s", "0.4s", "1e3", "5 m",
			     "10mm", "m", "s", "99999999999", "4294967296", "1.5.2h", "off ish", "10 m", "NaN"};
	for (const char *s : bad) {
		uint32_t sec = 777u;
		if (parse_duration_sec(s, sec) || sec != 777u) {
			std::fprintf(stderr, "parse_duration_sec(\"%s\") should fail and leave out untouched\n", s);
			std::abort();
		}
	}
	std::printf("  [PASS] parse_duration_sec: off/0, seconds, s/m/h suffixes, rejects garbage\n");
}

/* ---- router config loader ---------------------------------------------------------------- */

struct ConfigFixture {
	TempDir     td;
	std::string models_dir;
	std::string toml_path;

	ConfigFixture()
	{
		models_dir = td.at("cache");
		mkdir_p(models_dir);
		toml_path = td.at("conf/router.toml");
	}
	void write(const std::string &content) { write_file(toml_path, content); }
	int  load(const std::string &content, RouterConfig &cfg, std::string &err, bool auto_pull = false)
	{
		write(content);
		return load_router_config(toml_path, models_dir, auto_pull, cfg, &err);
	}
};

/* Loads `content` expecting failure with `rc` and the diagnostic "<toml_path>:<suffix>". */
void expect_config_error(ConfigFixture &fx, const std::string &content, int rc, const std::string &suffix,
			 bool auto_pull = false)
{
	RouterConfig cfg;
	cfg.port = 4242u; /* proves `out` is untouched on failure */
	std::string err;
	const int got = fx.load(content, cfg, err, auto_pull);
	if (got != rc || err != fx.toml_path + ":" + suffix) {
		std::fprintf(stderr, "config:\n%s  rc=%d expected %d\n  err:      %s\n  expected: %s\n",
			     content.c_str(), got, rc, err.c_str(), (fx.toml_path + ":" + suffix).c_str());
		std::abort();
	}
	CHECK(cfg.port == 4242u && cfg.models.empty());
}

const RouterModelConfig *find_model(const RouterConfig &cfg, const std::string &id)
{
	for (const auto &m : cfg.models) {
		if (m.id == id)
			return &m;
	}
	return nullptr;
}

void test_router_config_defaults_and_discovery()
{
	unsetenv("CINDER_AUTO_POLICY");
	ConfigFixture fx;
	const std::string cached_a = make_cached_model(fx.models_dir, "owner--cached-a", "owner/cached-a");
	const std::string cached_q = make_cached_model(fx.models_dir, "owner--other-q4", "owner/other:Q4_K_M");
	write_file(fx.td.at("conf/models/local.gguf"), "gguf");
	write_file(fx.td.at("shared/draft.gguf"), "gguf");

	/* Zero-config: no file, defaults + cache discovery sorted by id. */
	RouterConfig zero;
	std::string  err;
	CHECK(load_router_config("", fx.models_dir, false, zero, &err) == 0);
	CHECK_STR(zero.host, "127.0.0.1");
	CHECK(zero.port == 18080u && zero.auto_policy == AutoPolicy::HipFirst && zero.discover_cache);
	CHECK(zero.max_loaded == 4u && zero.idle_ttl_sec == 600u);
	CHECK(zero.load_wait_timeout_sec == 60u && zero.shutdown_timeout_sec == 10u);
	CHECK(zero.config_path.empty() && zero.models_dir == fx.models_dir);
	CHECK(zero.models.size() == 2u);
	CHECK_STR(zero.models[0].id, "owner/cached-a");
	CHECK(zero.models[0].discovered && zero.models[0].mode_auto && !zero.models[0].pin);
	CHECK(!zero.models[0].idle_ttl_sec.has_value());
	CHECK_STR(zero.models[0].model_path, cached_a);
	CHECK_STR(zero.models[1].id, "owner/other:Q4_K_M");
	CHECK_STR(zero.models[1].model_path, cached_q);

	const std::string full = join_lines({
		"[router]",                                          // 1
		"host = \"0.0.0.0\"",                                // 2
		"port = 19000",                                      // 3
		"auto_policy = \"unified-first\"",                   // 4
		"max_loaded = 2",                                    // 5
		"idle_ttl = \"30m\"",                                // 6
		"load_wait_timeout = \"45s\"",                       // 7
		"shutdown_timeout = 5",                              // 8
		"",                                                  // 9
		"[[models]]",                                        // 10
		"id = \"qwen\"",                                     // 11
		"model = \"owner/cached-a\"",                        // 12
		"aliases = [\"default\", \"q\"]",                    // 13
		"pin = true",                                        // 14
		"idle_ttl = \"off\"",                                // 15
		"mode = \"single-hip\"",                             // 16
		"auto_policy = \"metal-first\"",                     // 17
		"context_len = 32768",                               // 18
		"kv_type = \"q8_0\"",                                // 19
		"kv_type_v = \"f16\"",                               // 20
		"max_batch_size = 2",                                // 21
		"prefix_cache_mb = 512",                             // 22
		"prefix_cache_slots = 3",                            // 23
		"split_layer = 12",                                  // 24
		"expert_ratio = 0.5",                                // 25
		"first_gpu = \"hip\"",                               // 26
		"second_gpu = \"metal\"",                            // 27
		"prefill_gpu = \"hip\"",                             // 28
		"decode_gpu = \"r9700\"",                            // 29
		"pd_min_prompt_tokens = 512",                        // 29b
		"draft_model = \"../shared/draft.gguf\"",            // 30
		"draft_mode = \"external\"",                         // 31
		"draft_tokens = 6",                                  // 32
		"matmul_path = \"wmma\"",                            // 33
		"reasoning_format = \"deepseek\"",                   // 34
		"default_enable_thinking = false",                   // 35
		"hip_vram_budget_gb = 20",                           // 36
		"metal_vram_budget_gb = 30.5",                       // 37
		"extra_args = [\"--no-hip-graph\", \"--wire-f32\"]", // 38
		"",                                                  // 39
		"[models.profiles.thinking]",                        // 40
		"enable_thinking = true",                            // 41
		"temperature = 0.6",                                 // 42
		"top_p = 0.95",                                      // 43
		"top_k = 20",                                        // 44
		"max_tokens = 4096",                                 // 45
		"presence_penalty = 0.5",                            // 46
		"frequency_penalty = -0.25",                         // 47
		"system_prompt = \"Think step by step.\"",           // 48
		"",                                                  // 49
		"[models.profiles.fast]",                            // 50
		"enable_thinking = false",                           // 51
		"",                                                  // 52
		"[[models]]",                                        // 53
		"id = \"local\"",                                    // 54
		"model = \"./models/local.gguf\"",                   // 55
	});
	RouterConfig cfg;
	CHECK(fx.load(full, cfg, err) == 0);
	CHECK_STR(cfg.host, "0.0.0.0");
	CHECK(cfg.port == 19000u && cfg.auto_policy == AutoPolicy::UnifiedFirst);
	CHECK(cfg.max_loaded == 2u && cfg.idle_ttl_sec == 1800u);
	CHECK(cfg.load_wait_timeout_sec == 45u && cfg.shutdown_timeout_sec == 5u);
	CHECK_STR(cfg.config_path, fx.toml_path);

	/* "owner/cached-a" is claimed by the explicit entry (same checkpoint), so only the other
	 * cached model is discovered, after the explicit entries. */
	CHECK(cfg.models.size() == 3u);
	CHECK_STR(cfg.models[0].id, "qwen");
	CHECK_STR(cfg.models[1].id, "local");
	CHECK_STR(cfg.models[2].id, "owner/other:Q4_K_M");
	CHECK(cfg.models[2].discovered && !cfg.models[0].discovered);

	const RouterModelConfig &q = cfg.models[0];
	CHECK(q.line == 10);
	CHECK_STR(q.model, "owner/cached-a");
	CHECK_STR(q.model_path, cached_a);
	CHECK(q.aliases.size() == 2u && q.aliases[0] == "default" && q.aliases[1] == "q");
	CHECK(q.pin && q.idle_ttl_sec.has_value() && *q.idle_ttl_sec == 0u);
	CHECK(!q.mode_auto && q.mode == FitExecMode::SingleHip);
	CHECK(q.auto_policy.has_value() && *q.auto_policy == AutoPolicy::MetalFirst);
	CHECK(q.context_len == 32768u);
	CHECK(q.kv_type_k.has_value() && *q.kv_type_k == KvCacheType::Q8_0);
	CHECK(q.kv_type_v.has_value() && *q.kv_type_v == KvCacheType::F16); /* explicit _v beats kv_type */
	CHECK(*q.max_batch_size == 2u && *q.prefix_cache_mb == 512u && *q.prefix_cache_slots == 3u);
	CHECK(*q.split_layer == 12u && *q.expert_ratio == 0.5);
	CHECK(*q.first_gpu == GpuChoice::Hip && *q.second_gpu == GpuChoice::Metal);
	CHECK(*q.prefill_gpu == GpuChoice::Hip && *q.decode_gpu == GpuChoice::Hip);
	CHECK(q.pd_min_prompt_tokens.has_value() && *q.pd_min_prompt_tokens == 512u);
	CHECK_STR(q.draft_model, "../shared/draft.gguf");
	CHECK_STR(q.draft_model_path, fx.td.at("shared/draft.gguf")); /* ../ resolves against the config dir */
	CHECK_STR(q.draft_mode, "external");
	CHECK(*q.draft_tokens == 6u);
	CHECK_STR(q.matmul_path, "wmma");
	CHECK_STR(q.reasoning_format, "deepseek");
	CHECK(q.default_enable_thinking.has_value() && !*q.default_enable_thinking);
	CHECK(*q.hip_vram_budget_gb == 20.0 && *q.metal_vram_budget_gb == 30.5);
	CHECK(q.extra_args.size() == 2u && q.extra_args[0] == "--no-hip-graph");
	CHECK(!q.pending_pull);

	CHECK(q.profiles.size() == 2u);
	CHECK_STR(q.profiles[0].name, "fast"); /* sorted by name */
	CHECK(q.profiles[0].enable_thinking.has_value() && !*q.profiles[0].enable_thinking);
	CHECK(!q.profiles[0].temperature.has_value() && q.profiles[0].system_prompt.empty());
	const RouterProfile &th = q.profiles[1];
	CHECK_STR(th.name, "thinking");
	CHECK(*th.enable_thinking && *th.temperature == 0.6 && *th.top_p == 0.95);
	CHECK(*th.top_k == 20u && *th.max_tokens == 4096u);
	CHECK(*th.presence_penalty == 0.5 && *th.frequency_penalty == -0.25);
	CHECK_STR(th.system_prompt, "Think step by step.");

	const RouterModelConfig &l = cfg.models[1];
	CHECK(l.mode_auto && !l.pin && !l.idle_ttl_sec.has_value() && l.context_len == 0u);
	CHECK_STR(l.model_path, fx.td.at("conf/models/local.gguf")); /* ./ resolves against the config dir */

	/* discover_cache = false: only explicit entries. */
	RouterConfig no_disc;
	CHECK(fx.load(join_lines({"[router]", "discover_cache = false", "[[models]]", "id = \"qwen\"",
				  "model = \"owner/cached-a\""}),
		      no_disc, err) == 0);
	CHECK(!no_disc.discover_cache && no_disc.models.size() == 1u);

	/* A discovered cache entry never shadows an explicit route, including `<name>:<profile>`. */
	make_cached_model(fx.models_dir, "qwen-fast", "qwen:fast");
	make_cached_model(fx.models_dir, "alias-clash", "default");
	RouterConfig shadow;
	CHECK(fx.load(join_lines({"[[models]]", "id = \"qwen\"", "model = \"owner/cached-a\"",
				  "aliases = [\"default\"]", "[models.profiles.fast]", "temperature = 0.1"}),
		      shadow, err) == 0);
	CHECK(find_model(shadow, "qwen:fast") == nullptr); /* synthesized route wins over cache id */
	CHECK(find_model(shadow, "default") == nullptr);   /* alias wins over cache id */
	CHECK(find_model(shadow, "owner/other:Q4_K_M") != nullptr);

	std::printf("  [PASS] router config: defaults, full schema, ./ and ../ paths, cache discovery merge\n");
}

void test_router_config_env_policy()
{
	ConfigFixture fx;
	RouterConfig  cfg;
	std::string   err;

	setenv("CINDER_AUTO_POLICY", "metal-first", 1);
	CHECK(fx.load("", cfg, err) == 0);
	CHECK(cfg.auto_policy == AutoPolicy::MetalFirst); /* environment beats the built-in default */
	CHECK(fx.load("[router]\nauto_policy = \"metal-only\"\n", cfg, err) == 0);
	CHECK(cfg.auto_policy == AutoPolicy::MetalOnly);  /* ... but the file beats the environment */
	setenv("CINDER_AUTO_POLICY", "bogus", 1);
	CHECK(fx.load("", cfg, err) == 0);
	CHECK(cfg.auto_policy == AutoPolicy::HipFirst);   /* invalid environment values are ignored */
	unsetenv("CINDER_AUTO_POLICY");

	std::printf("  [PASS] router config: auto_policy precedence (file > env > default)\n");
}

void test_router_config_syntax_and_types()
{
	ConfigFixture fx;
	const std::string one_model = "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n";
	write_file(fx.td.at("conf/m.gguf"), "gguf");

	/* TOML syntax errors surface unchanged. */
	expect_config_error(fx, "[router]\nport = \n", -EINVAL, "2: expected a value");

	/* A missing config file is -ENOENT. */
	RouterConfig cfg;
	std::string  err;
	CHECK(load_router_config(fx.td.at("nope/router.toml"), fx.models_dir, false, cfg, &err) == -ENOENT);
	CHECK_STR(err, fx.td.at("nope/router.toml") + ": No such file or directory");

	/* Oversized file. */
	write_file(fx.toml_path, std::string(kTomlMaxBytes + 1u, '#'));
	CHECK(load_router_config(fx.toml_path, fx.models_dir, false, cfg, &err) == -EFBIG);

	/* [router] */
	expect_config_error(fx, "[router]\nport = 70000\n", -EINVAL,
			    "2: 'port' must be an integer between 0 and 65535");
	expect_config_error(fx, "[router]\nport = \"80\"\n", -EINVAL,
			    "2: 'port' must be an integer between 0 and 65535");
	expect_config_error(fx, "[router]\nhost = \"\"\n", -EINVAL,
			    "2: 'host' must be a non-empty string without whitespace");
	expect_config_error(fx, "[router]\nhost = \"a b\"\n", -EINVAL,
			    "2: 'host' must be a non-empty string without whitespace");
	expect_config_error(fx, "[router]\ndiscover_cache = \"yes\"\n", -EINVAL,
			    "2: 'discover_cache' must be a boolean");
	expect_config_error(fx, "[router]\nmax_loaded = 0\n", -EINVAL,
			    "2: 'max_loaded' must be an integer between 1 and 1024");
	expect_config_error(fx, "[router]\nidle_ttl = \"abc\"\n", -EINVAL,
			    "2: invalid duration \"abc\" for 'idle_ttl' (expected off, N, Ns, Nm or Nh)");
	expect_config_error(fx, "[router]\nload_wait_timeout = 1.5\n", -EINVAL,
			    "2: 'load_wait_timeout' must be a duration string (off, 90s, 10m, 1.5h) or an integer number of seconds");
	expect_config_error(fx, "[router]\nauto_policy = \"sideways\"\n", -EINVAL,
	                    "2: 'auto_policy' must be one of hip-first, metal-first, "
	                    "unified-first, metal-only, prefill-first, cuda-first");
	expect_config_error(fx, "[router]\nidle_tll = \"10m\"\n", -EINVAL, "2: unknown key 'idle_tll' in [router]");
	expect_config_error(fx, "\n\nextra = 1\n", -EINVAL,
	                    "3: unknown top-level key 'extra' (expected [router], [[devices]], and "
	                    "[[models]])");
	expect_config_error(fx, "router = 3\n", -EINVAL, "1: 'router' must be a table ([router])");
	expect_config_error(fx, "models = 3\n", -EINVAL, "1: 'models' must be an array of tables ([[models]])");
	expect_config_error(fx, "[models]\nid = \"a\"\n", -EINVAL, "1: 'models' must be an array of tables ([[models]])");

	/* [[models]] required keys, unknown keys, types. */
	expect_config_error(fx, "[[models]]\nmodel = \"./m.gguf\"\n", -EINVAL,
			    "1: [[models]] entry is missing required key 'id'");
	expect_config_error(fx, "[router]\nport = 1\n\n[[models]]\nid = \"a\"\n", -EINVAL,
			    "4: [[models]] entry is missing required key 'model'");
	expect_config_error(fx, one_model + "colour = \"red\"\n", -EINVAL, "4: unknown key 'colour' in [[models]]");
	expect_config_error(fx, one_model + "pin = \"yes\"\n", -EINVAL, "4: 'pin' must be a boolean");
	expect_config_error(fx, one_model + "aliases = \"x\"\n", -EINVAL, "4: 'aliases' must be an array of strings");
	expect_config_error(fx, one_model + "aliases = [1]\n", -EINVAL, "4: 'aliases' must be an array of strings");
	expect_config_error(
		fx, one_model + "mode = \"turbo\"\n", -EINVAL,
		"4: 'mode' must be auto, single-cpu, single-metal, single-hip, single-cuda, "
		"layer-split, expert-split, speculative, prefill-decode or prefill-accel");
	{
		RouterConfig pa_cfg;
		std::string pa_err;
		CHECK(fx.load(one_model + "mode = \"prefill-accel\"\npd_min_prompt_tokens = 512\n",
		              pa_cfg, pa_err) == 0);
		CHECK(!pa_cfg.models.empty() && !pa_cfg.models[0].mode_auto &&
		      pa_cfg.models[0].mode == FitExecMode::PrefillAccel);
		CHECK(pa_cfg.models[0].pd_min_prompt_tokens.has_value() &&
		      *pa_cfg.models[0].pd_min_prompt_tokens == 512u);
	}
	expect_config_error(fx, one_model + "kv_type = \"f32\"\n", -EINVAL,
			    "4: 'kv_type' must be f16, bf16, f8_e4m3, fp8, q8_0, q4_0, tq4 or tq3");
	expect_config_error(fx, one_model + "first_gpu = \"tpu\"\n", -EINVAL,
	                    "4: 'first_gpu' must be cpu, metal, hip or cuda");
	expect_config_error(fx, one_model + "draft_mode = \"x\"\n", -EINVAL,
	                    "4: 'draft_mode' must be external, mtp, dflash2 or eagle3");
	expect_config_error(fx, one_model + "draft_mode = \"dflash2\"\n", -EINVAL,
	                    "4: draft_mode = \"dflash2\" requires 'dflash2_model'");
	expect_config_error(fx, one_model + "draft_mode = \"eagle3\"\n", -EINVAL,
	                    "4: draft_mode = \"eagle3\" requires 'eagle3_model'");
	expect_config_error(fx, one_model + "matmul_path = \"x\"\n", -EINVAL,
			    "4: 'matmul_path' must be auto, scalar, wmma or mpp");
	expect_config_error(fx, one_model + "reasoning_format = \"x\"\n", -EINVAL,
			    "4: 'reasoning_format' must be auto, deepseek or none");
	expect_config_error(fx, one_model + "auto_policy = \"x\"\n", -EINVAL,
	                    "4: 'auto_policy' must be one of hip-first, metal-first, "
	                    "unified-first, metal-only, prefill-first, cuda-first");
	expect_config_error(fx, one_model + "context_len = -1\n", -EINVAL,
			    "4: 'context_len' must be \"auto\" or an integer between 1 and 4294967295");
	expect_config_error(fx, one_model + "max_batch_size = 17\n", -EINVAL,
			    "4: 'max_batch_size' must be an integer between 1 and 16");
	expect_config_error(fx, one_model + "draft_tokens = 0\n", -EINVAL,
			    "4: 'draft_tokens' must be an integer between 1 and 4294967295");
	expect_config_error(fx, one_model + "expert_ratio = 1.5\n", -EINVAL,
			    "4: 'expert_ratio' must be a number between 0 and 1");
	expect_config_error(fx, one_model + "hip_vram_budget_gb = -1\n", -EINVAL,
			    "4: 'hip_vram_budget_gb' must be a number between 0 and 1048576");
	expect_config_error(fx, one_model + "extra_args = \"--wire-f32\"\n", -EINVAL,
			    "4: 'extra_args' must be an array of strings");
	expect_config_error(fx, one_model + "profiles = 3\n", -EINVAL,
			    "4: 'profiles' must be a table of profile tables ([models.profiles.<name>])");

	/* context_len accepts "auto" and integers. */
	RouterConfig ok;
	CHECK(fx.load(one_model + "context_len = \"auto\"\n", ok, err) == 0 && ok.models[0].context_len == 0u);

	/* Profiles. */
	expect_config_error(fx, one_model + "[models.profiles.p]\ncolour = 1\n", -EINVAL,
			    "5: unknown key 'colour' in [models.profiles.p]");
	expect_config_error(fx, one_model + "[models.profiles.p]\ntemperature = 3.5\n", -EINVAL,
			    "5: 'temperature' must be a number between 0 and 2");
	expect_config_error(fx, one_model + "[models.profiles.p]\ntop_p = -0.1\n", -EINVAL,
			    "5: 'top_p' must be a number between 0 and 1");
	expect_config_error(fx, one_model + "[models.profiles.p]\ntop_k = 2.5\n", -EINVAL,
			    "5: 'top_k' must be an integer between 0 and 4294967295");
	expect_config_error(fx, one_model + "[models.profiles.p]\nmax_tokens = 0\n", -EINVAL,
			    "5: 'max_tokens' must be an integer between 1 and 4294967295");
	expect_config_error(fx, one_model + "[models.profiles.p]\npresence_penalty = 2.5\n", -EINVAL,
			    "5: 'presence_penalty' must be a number between -2 and 2");
	expect_config_error(fx, one_model + "[models.profiles.p]\nenable_thinking = 1\n", -EINVAL,
			    "5: 'enable_thinking' must be a boolean");
	expect_config_error(fx, one_model + "[models.profiles.p]\nsystem_prompt = 3\n", -EINVAL,
			    "5: 'system_prompt' must be a string");
	expect_config_error(fx, one_model + "[models.profiles.\"has:colon\"]\ntop_k = 1\n", -EINVAL,
			    "4: invalid profile name 'has:colon': names must be 1-256 printable ASCII characters without whitespace or ':' and must not start with '-'");
	expect_config_error(fx, one_model + "[models.profiles]\np = 3\n", -EINVAL,
			    "5: profile 'p' must be a table ([models.profiles.p])");

	std::printf("  [PASS] router config: key / type / range / enum validation with line numbers\n");
}

void test_router_config_names_and_duplicates()
{
	ConfigFixture fx;
	write_file(fx.td.at("conf/m.gguf"), "gguf");
	auto model = [](const std::string &id_line, const std::string &extra = "") {
		return "[[models]]\n" + id_line + "\nmodel = \"./m.gguf\"\n" + extra;
	};

	/* Invalid ids. */
	const std::string rule =
		": names must be 1-256 printable ASCII characters without whitespace or ':' and must not start with '-'";
	expect_config_error(fx, model("id = \"-bad\""), -EINVAL, "2: invalid model name '-bad'" + rule);
	expect_config_error(fx, model("id = \"has:colon\""), -EINVAL, "2: invalid model name 'has:colon'" + rule);
	expect_config_error(fx, model("id = \"has space\""), -EINVAL, "2: invalid model name 'has space'" + rule);
	expect_config_error(fx, model("id = \"tab\\there\""), -EINVAL, "2: invalid model name 'tab\there'" + rule);
	expect_config_error(fx, model("id = \"\""), -EINVAL, "2: invalid model name ''" + rule);
	expect_config_error(fx, model("id = \"caf\xC3\xA9\""), -EINVAL, "2: invalid model name 'caf\xC3\xA9'" + rule);
	expect_config_error(fx, model("id = \"" + std::string(257u, 'a') + "\""), -EINVAL,
			    "2: invalid model name '" + std::string(64u, 'a') + "...'" + rule);
	expect_config_error(fx, model("id = \"a\"", "aliases = [\"ok\", \"-x\"]\n"), -EINVAL,
			    "4: invalid model name '-x'" + rule);

	RouterConfig cfg;
	std::string  err;
	CHECK(fx.load(model("id = \"" + std::string(256u, 'a') + "\""), cfg, err) == 0); /* 256 is the limit */
	CHECK(fx.load(model("id = \"mlx-community/Qwen3.5_0.8B-4bit@x.y\""), cfg, err) == 0);

	/* Duplicate ids, aliases colliding with ids, repeated aliases. */
	expect_config_error(fx, model("id = \"qwen\"") + model("id = \"qwen\""), -EINVAL,
			    "5: duplicate model name 'qwen' (already defined on line 2)");
	expect_config_error(fx, model("id = \"qwen\"") + model("id = \"other\"", "aliases = [\"qwen\"]\n"), -EINVAL,
			    "7: duplicate model name 'qwen' (already defined on line 2)");
	expect_config_error(fx, model("id = \"qwen\"", "aliases = [\"q\", \"q\"]\n"), -EINVAL,
			    "4: duplicate model name 'q' (already defined on line 4)");
	expect_config_error(fx, model("id = \"qwen\"", "aliases = [\"qwen\"]\n"), -EINVAL,
			    "4: duplicate model name 'qwen' (already defined on line 2)");

	std::printf("  [PASS] router config: id/alias character rules and duplicate-name rejection\n");
}

void test_router_config_forbidden_extra_args()
{
	ConfigFixture fx;
	write_file(fx.td.at("conf/m.gguf"), "gguf");
	auto with_args = [](const std::string &args) {
		return "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\nextra_args = " + args + "\n";
	};

	const char *router_owned[] = {"--host",
	                              "--port",
	                              "--port-file",
	                              "--api-key",
	                              "--cors-origin",
	                              "--model",
	                              "-m",
	                              "--model-alias",
	                              "--idle-release",
	                              "--gpu-watchdog-exit",
	                              "--no-gpu-watchdog-exit"};
	for (const char *flag : router_owned) {
		expect_config_error(fx, with_args(std::string("[\"--wire-f32\", \"") + flag + "\", \"x\"]"), -EINVAL,
				    std::string("4: extra_args must not contain '") + flag +
					    "': the router owns this flag");
		/* The `--flag=value` spelling is rejected too. */
		if (flag[1] == '-') {
			expect_config_error(fx, with_args(std::string("[\"") + flag + "=1\"]"), -EINVAL,
					    std::string("4: extra_args must not contain '") + flag +
						    "': the router owns this flag");
		}
	}

	/* Flags the pool derives its memory reservations from have dedicated keys. */
	const std::pair<const char *, const char *> placement[] = {
		{"--mode", "mode"},
		{"--auto-policy", "auto_policy"},
		{"--context-len", "context_len"},
		{"--context", "context_len"},
		{"--weights", "weights"},
		{"--kv-type", "kv_type"},
		{"--kv-type-k", "kv_type_k"},
		{"--kv-type-v", "kv_type_v"},
		{"--max-batch-size", "max_batch_size"},
		{"--split-layer", "split_layer"},
		{"--expert-ratio", "expert_ratio"},
		{"--first-gpu", "first_gpu"},
		{"--second-gpu", "second_gpu"},
		{"--hip-vram-budget-gb", "hip_vram_budget_gb"},
		{"--metal-vram-budget-gb", "metal_vram_budget_gb"},
		{"--pd-min-prompt-tokens", "pd_min_prompt_tokens"},
		{"--gpu-watchdog-sec", "gpu_watchdog_sec"},
	};
	for (const auto &p : placement) {
		expect_config_error(fx, with_args(std::string("[\"") + p.first + "\", \"1\"]"), -EINVAL,
				    std::string("4: extra_args must not contain '") + p.first +
					    "': set it with the '" + p.second + "' key instead");
	}

	/* Drafter flags cannot bypass the router's dedicated drafter keys. */
	const std::pair<const char *, const char *> drafter_keyed[] = {
		{"--draft-mode", "draft_mode"},     {"--draft-model", "draft_model"},
		{"--mtp-model", "mtp_model"},       {"--dflash2-model", "dflash2_model"},
		{"--eagle3-model", "eagle3_model"},
	};
	for (const auto &p : drafter_keyed) {
		expect_config_error(fx, with_args(std::string("[\"") + p.first + "=dflash2\"]"), -EINVAL,
				    std::string("4: extra_args must not contain '") + p.first +
					    "': set it with the '" + p.second + "' key instead");
	}

	/* Control characters (escaped, since raw ones are TOML errors) cannot smuggle a flag past the
	 * check above - an escaped NUL is refused by the parser already. */
	expect_config_error(fx, with_args("[\"--wire-f32\", \"--mode\\t\", \"single-hip\"]"), -EINVAL,
			    "4: extra_args[1] must not contain NUL or control characters");
	expect_config_error(fx, with_args("[\"--prefill-chunk\", \"25\\u007f6\"]"), -EINVAL,
			    "4: extra_args[1] must not contain NUL or control characters");
	expect_config_error(fx, with_args("[\"--mode\\u0000x\", \"single-hip\"]"), -EINVAL,
			    "4: NUL (\\u0000) is not allowed in strings");

	/* Two-token enforcement for --target-gpu, --draft-gpu, and --prefill-chunk (cinder-serve
	 * only accepts `--flag <val>`). */
	expect_config_error(fx, with_args("[\"--target-gpu=metal\"]"), -EINVAL,
	                    "4: extra_args must use two-token '--target-gpu <value>' form instead "
	                    "of '--target-gpu=...'");
	expect_config_error(fx, with_args("[\"--target-gpu=\"]"), -EINVAL,
	                    "4: extra_args must use two-token '--target-gpu <value>' form instead "
	                    "of '--target-gpu=...'");
	expect_config_error(fx, with_args("[\"--draft-gpu=hip\"]"), -EINVAL,
	                    "4: extra_args must use two-token '--draft-gpu <value>' form instead "
	                    "of '--draft-gpu=...'");
	expect_config_error(fx, with_args("[\"--prefill-chunk=64\"]"), -EINVAL,
	                    "4: extra_args must use two-token '--prefill-chunk <value>' form "
	                    "instead of '--prefill-chunk=...'");
	expect_config_error(fx, with_args("[\"--target-gpu\"]"), -EINVAL,
	                    "4: '--target-gpu' in extra_args requires a following value");
	expect_config_error(fx, with_args("[\"--draft-gpu\"]"), -EINVAL,
	                    "4: '--draft-gpu' in extra_args requires a following value");
	expect_config_error(fx, with_args("[\"--prefill-chunk\"]"), -EINVAL,
	                    "4: '--prefill-chunk' in extra_args requires a following value");
	expect_config_error(fx, with_args("[\"--target-gpu\", \"tpu\"]"), -EINVAL,
	                    "4: invalid --target-gpu value 'tpu' in 'extra_args' "
	                    "(expected cpu, metal, hip or cuda)");
	expect_config_error(
		fx, with_args("[\"--prefill-chunk\", \"abc\"]"), -EINVAL,
		"4: invalid --prefill-chunk value 'abc' in 'extra_args' (expected >= 0, 0 = auto, "
		"or auto:<N> with N >= 1)");
	expect_config_error(
		fx, with_args("[\"--prefill-chunk\", \"auto:0\"]"), -EINVAL,
		"4: invalid --prefill-chunk value 'auto:0' in 'extra_args' (expected >= 0, 0 = "
		"auto, or auto:<N> with N >= 1)");

	/* Flags without a dedicated key pass through (speculative placement included). */
	RouterConfig cfg;
	std::string  err;
	CHECK(fx.load(with_args("[\"--no-hip-graph\", \"--prefill-chunk\", \"256\", \"--draft-gpu\", \"metal\"]"),
		      cfg, err) == 0);
	CHECK(cfg.models[0].extra_args.size() == 5u);
	CHECK(fx.load(with_args("[\"--prefill-chunk\", \"auto:64\"]"), cfg, err) == 0);
	CHECK(cfg.models[0].extra_args.size() == 2u);

	std::printf("  [PASS] router config: router-owned and placement flags rejected in extra_args\n");
}

void test_router_config_disk_prefix_cache()
{
	unsetenv("CINDER_AUTO_POLICY");
	ConfigFixture fx;
	write_file(fx.td.at("conf/m.gguf"), "gguf");
	const std::string cached = make_cached_model(fx.models_dir, "owner--cached-a", "owner/cached-a");
	(void)cached;
	const std::string model_a = "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n";
	RouterConfig      cfg;
	std::string       err;

	/* Off by default: nothing is set on any model, and the router-wide defaults are documented ones. */
	CHECK(fx.load(model_a, cfg, err) == 0);
	CHECK(cfg.prefix_cache_disk_mb == 0u && cfg.prefix_cache_dir.empty());
	CHECK(cfg.prefix_cache_disk_writes_gb == 20u && cfg.cache_history_spacing == 512u);
	CHECK(cfg.models.size() == 2u);
	for (const auto &m : cfg.models) {
		CHECK(!m.prefix_cache_disk_mb.has_value() && m.prefix_cache_dir.empty());
		CHECK(!m.prefix_cache_disk_writes_gb.has_value() && !m.cache_history_spacing.has_value());
	}

	/* Tuning keys alone never enable the cache or leak onto models. */
	CHECK(fx.load("[router]\nprefix_cache_disk_writes_gb = 5\ncache_history_spacing = 64\n" + model_a, cfg, err) == 0);
	CHECK(cfg.prefix_cache_disk_writes_gb == 5u && cfg.cache_history_spacing == 64u);
	for (const auto &m : cfg.models) {
		CHECK(!m.prefix_cache_disk_mb.has_value() && !m.prefix_cache_disk_writes_gb.has_value() &&
		      !m.cache_history_spacing.has_value());
	}

	/* [router] defaults reach explicit and discovered models; per-model spacing overrides and
	 * `prefix_cache_disk = false` opts a model out while keeping the disk cap global. */
	const std::string dir = fx.td.at("ssd/prefix");
	CHECK(fx.load("[router]\nprefix_cache_disk_mb = 2048\nprefix_cache_dir = \"" + dir +
			      "\"\nprefix_cache_disk_writes_gb = 0\ncache_history_spacing = 1024\n" + model_a +
			      "\n[[models]]\nid = \"b\"\nmodel = \"./m.gguf\"\n"
			      "cache_history_spacing = 0\n\n[[models]]\nid = \"off\"\nmodel = \"./m.gguf\"\n"
			      "prefix_cache_disk = false\n",
		      cfg, err) == 0);
	CHECK(cfg.prefix_cache_disk_mb == 2048u && cfg.prefix_cache_dir == dir);
	CHECK(cfg.prefix_cache_disk_writes_gb == 0u && cfg.cache_history_spacing == 1024u);
	CHECK(cfg.models.size() == 4u);
	const RouterModelConfig *a   = find_model(cfg, "a");
	const RouterModelConfig *b   = find_model(cfg, "b");
	const RouterModelConfig *off = find_model(cfg, "off");
	const RouterModelConfig *dis = find_model(cfg, "owner/cached-a");
	CHECK(a && b && off && dis && dis->discovered);
	for (const RouterModelConfig *m : {a, dis}) {
		CHECK(m->prefix_cache_disk_mb && *m->prefix_cache_disk_mb == 2048u);
		CHECK_STR(m->prefix_cache_dir, dir);
		CHECK(m->prefix_cache_disk_writes_gb && *m->prefix_cache_disk_writes_gb == 0u);
		CHECK(m->cache_history_spacing && *m->cache_history_spacing == 1024u);
	}
	CHECK(b->prefix_cache_disk_mb && *b->prefix_cache_disk_mb == 2048u); /* global cap, own spacing */
	CHECK_STR(b->prefix_cache_dir, dir);
	CHECK(b->prefix_cache_disk_writes_gb && *b->prefix_cache_disk_writes_gb == 0u);
	CHECK(b->cache_history_spacing && *b->cache_history_spacing == 0u);
	CHECK(!off->prefix_cache_disk_mb.has_value()); /* opted out via prefix_cache_disk = false */
	CHECK(off->prefix_cache_dir.empty() && !off->prefix_cache_disk_writes_gb.has_value() &&
	      !off->cache_history_spacing.has_value());
	/* Explicit prefix_cache_disk = true is accepted when [router] prefix_cache_disk_mb > 0. */
	CHECK(fx.load("[router]\nprefix_cache_disk_mb = 64\n" + model_a + "prefix_cache_disk = true\n", cfg, err) == 0);
	CHECK(find_model(cfg, "a") && find_model(cfg, "a")->prefix_cache_disk_mb &&
	      *find_model(cfg, "a")->prefix_cache_disk_mb == 64u);

	/* Relative prefix_cache_dir resolves against the config file directory (conf/). */
	CHECK(fx.load("[router]\nprefix_cache_dir = \"../rel_cache\"\nprefix_cache_disk_mb = 64\n" + model_a, cfg, err) == 0);
	CHECK_STR(cfg.prefix_cache_dir, fx.td.at("rel_cache"));
	CHECK_STR(find_model(cfg, "a")->prefix_cache_dir, fx.td.at("rel_cache"));
	/* Without a router directory the engine default applies; the wear cap and spacing defaults
	 * still propagate to enabled models. */
	CHECK(fx.load("[router]\nprefix_cache_disk_mb = 1\n" + model_a, cfg, err) == 0);
	const RouterModelConfig *dflt = find_model(cfg, "a");
	CHECK(dflt && dflt->prefix_cache_dir.empty());
	CHECK(*dflt->prefix_cache_disk_writes_gb == 20u && *dflt->cache_history_spacing == 512u);

	/* UINT32_MAX is accepted. */
	CHECK(fx.load("[router]\nprefix_cache_disk_mb = 4294967295\n" + model_a, cfg, err) == 0);
	CHECK(*find_model(cfg, "a")->prefix_cache_disk_mb == UINT32_MAX);

	/* "~/" expands through $HOME. */
	const char *old_home_c = std::getenv("HOME");
	const std::string old_home = old_home_c ? old_home_c : "";
	setenv("HOME", "/home/tester", 1);
	CHECK(fx.load("[router]\nprefix_cache_dir = \"~/cache/pfx\"\nprefix_cache_disk_mb = 8\n" + model_a, cfg, err) == 0);
	CHECK_STR(cfg.prefix_cache_dir, "/home/tester/cache/pfx");
	CHECK_STR(find_model(cfg, "a")->prefix_cache_dir, "/home/tester/cache/pfx");
	unsetenv("HOME");
	expect_config_error(fx, "[router]\nprefix_cache_dir = \"~/x\"\n", -EINVAL,
			    "2: 'prefix_cache_dir' '~/x': cannot expand '~' because $HOME is not set");
	if (old_home_c)
		setenv("HOME", old_home.c_str(), 1);

	/* Invalid values. */
	expect_config_error(fx, "[router]\nprefix_cache_dir = \"\"\n", -EINVAL,
			    "2: 'prefix_cache_dir' must be a non-empty string without control characters");
	expect_config_error(fx, "[router]\nprefix_cache_dir = 5\n", -EINVAL,
			    "2: 'prefix_cache_dir' must be a non-empty string without control characters");
	expect_config_error(fx, "[router]\nprefix_cache_dir = \"/a\\tb\"\n", -EINVAL,
			    "2: 'prefix_cache_dir' must be a non-empty string without control characters");
	expect_config_error(fx, "[router]\nprefix_cache_dir = \"/a\\u007fb\"\n", -EINVAL,
			    "2: 'prefix_cache_dir' must be a non-empty string without control characters");
	expect_config_error(fx, "[router]\nprefix_cache_disk_mb = -1\n", -EINVAL,
			    "2: 'prefix_cache_disk_mb' must be an integer between 0 and 4294967295");
	expect_config_error(fx, "[router]\nprefix_cache_disk_writes_gb = 4294967296\n", -EINVAL,
			    "2: 'prefix_cache_disk_writes_gb' must be an integer between 0 and 4294967295");
	expect_config_error(fx, "[router]\ncache_history_spacing = \"512\"\n", -EINVAL,
			    "2: 'cache_history_spacing' must be an integer between 0 and 4294967295");
	expect_config_error(fx, model_a + "prefix_cache_disk = \"no\"\n", -EINVAL,
			    "4: 'prefix_cache_disk' must be a boolean");
	expect_config_error(fx, model_a + "prefix_cache_disk = true\n", -EINVAL,
			    "4: 'prefix_cache_disk = true' requires [router] prefix_cache_disk_mb > 0");
	expect_config_error(fx, "[router]\nprefix_cache_disk_mb = 0\n" + model_a + "prefix_cache_disk = true\n", -EINVAL,
			    "6: 'prefix_cache_disk = true' requires [router] prefix_cache_disk_mb > 0");
	expect_config_error(fx, model_a + "cache_history_spacing = -3\n", -EINVAL,
			    "4: 'cache_history_spacing' must be an integer between 0 and 4294967295");
	/* The size cap, directory, and wear cap are router-wide only. */
	expect_config_error(fx, model_a + "prefix_cache_disk_mb = 64\n", -EINVAL,
			    "4: unknown key 'prefix_cache_disk_mb' in [[models]]");
	expect_config_error(fx, model_a + "prefix_cache_dir = \"/x\"\n", -EINVAL,
			    "4: unknown key 'prefix_cache_dir' in [[models]]");
	expect_config_error(fx, model_a + "prefix_cache_disk_writes_gb = 1\n", -EINVAL,
			    "4: unknown key 'prefix_cache_disk_writes_gb' in [[models]]");

	/* The dedicated flags cannot be smuggled through extra_args (either spelling). */
	const std::pair<const char *, const char *> reserved[] = {
		{"--prefix-cache-disk-mb", "[router] prefix_cache_disk_mb"},
		{"--prefix-cache-dir", "[router] prefix_cache_dir"},
		{"--prefix-cache-disk-writes-gb", "[router] prefix_cache_disk_writes_gb"},
		{"--cache-history-spacing", "cache_history_spacing"},
	};
	for (const auto &r : reserved) {
		const std::string want = std::string("4: extra_args must not contain '") + r.first +
					 "': set it with the '" + r.second + "' key instead";
		expect_config_error(fx, model_a + "extra_args = [\"" + r.first + "\", \"1\"]\n", -EINVAL, want);
		expect_config_error(fx, model_a + "extra_args = [\"" + r.first + "=1\"]\n", -EINVAL, want);
	}
	/* The in-memory prefix cache flags keep their dedicated keys and stay unaffected. */
	CHECK(fx.load(model_a + "extra_args = [\"--prefix-cache-mb\", \"16\"]\n", cfg, err) == 0);

	std::printf("  [PASS] router config: SSD prefix cache keys, inheritance, opt-out, validation\n");
}

void test_router_config_model_resolution()
{
	ConfigFixture fx;
	write_file(fx.td.at("conf/m.gguf"), "gguf");
	write_file(fx.td.at("conf/sub/dir/weights.gguf"), "gguf");
	const std::string cached = make_cached_model(fx.models_dir, "owner--repo-q4", "owner/repo:Q4_K_M", "rev9");
	const std::string only = make_cached_model(fx.models_dir, "owner--only", "owner/only");
	RouterConfig cfg;
	std::string  err;

	/* Missing local paths: -ENOENT with the resolved location. */
	const std::string miss_model = "[[models]]\nid = \"a\"\nmodel = \"./nope.gguf\"\n";
	expect_config_error(fx, miss_model, -ENOENT,
			    "3: model './nope.gguf' does not exist (resolved to '" + fx.td.at("conf/nope.gguf") + "')");
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"/definitely/not/here.gguf\"\n", -ENOENT,
			    "3: model '/definitely/not/here.gguf' does not exist (resolved to '/definitely/not/here.gguf')");
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"../up/nope\"\n", -ENOENT,
			    "3: model '../up/nope' does not exist (resolved to '" + fx.td.at("up/nope") + "')");
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\ndraft_model = \"./nodraft.gguf\"\n",
			    -ENOENT,
			    "4: draft_model './nodraft.gguf' does not exist (resolved to '" +
				    fx.td.at("conf/nodraft.gguf") + "')");

	/* A bare name that is neither a path nor a Hugging Face reference. */
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"weights.gguf\"\n", -ENOENT,
			    "3: model 'weights.gguf' not found: it is not an existing path or a cached model id");

	/* Local files and directories, `~/` expansion, bare paths next to router.toml. */
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"./sub/dir\"\n", cfg, err) == 0);
	CHECK_STR(cfg.models[0].model_path, fx.td.at("conf/sub/dir"));
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"m.gguf\"\n", cfg, err) == 0);
	CHECK_STR(cfg.models[0].model_path, fx.td.at("conf/m.gguf"));
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"" + fx.td.at("conf/m.gguf") + "\"\n", cfg, err) == 0);
	CHECK_STR(cfg.models[0].model_path, fx.td.at("conf/m.gguf"));
	const char       *old_home = std::getenv("HOME");
	const std::string saved_home = old_home ? old_home : "";
	setenv("HOME", fx.td.path.c_str(), 1);
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"~/conf/m.gguf\"\n", cfg, err) == 0);
	CHECK_STR(cfg.models[0].model_path, fx.td.at("conf/m.gguf"));
	if (old_home)
		setenv("HOME", saved_home.c_str(), 1);
	else
		unsetenv("HOME");

	/* Cached references: exact id, case-insensitive, repo without quant when unambiguous. */
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"owner/repo:Q4_K_M\"\n[[models]]\nid = \"b\"\n"
		      "model = \"OWNER/REPO\"\n[[models]]\nid = \"c\"\nmodel = \"owner/only\"\n",
		      cfg, err) == 0);
	CHECK_STR(find_model(cfg, "a")->model_path, cached);
	CHECK_STR(find_model(cfg, "b")->model_path, cached);
	CHECK(!find_model(cfg, "a")->pending_pull);

	/* A revision-pinned reference is satisfied only by that exact revision. */
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"owner/repo@rev9:Q4_K_M\"\n", cfg, err) == 0);
	CHECK_STR(cfg.models[0].model_path, cached);
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"owner/repo@other:Q4_K_M\"\n", -ENOENT,
			    "3: model 'owner/repo@other:Q4_K_M' is not cached; fetch it with: "
			    "cinder pull owner/repo@other --file Q4_K_M (or start the router with --auto-pull)");

	/* Uncached Hugging Face references fail fast with the `cinder pull` command. */
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"owner/missing\"\n", -ENOENT,
			    "3: model 'owner/missing' is not cached; fetch it with: cinder pull owner/missing "
			    "(or start the router with --auto-pull)");
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\nmtp_model = \"owner/mtp:Q8_0\"\n",
			    -ENOENT,
			    "4: mtp_model 'owner/mtp:Q8_0' is not cached; fetch it with: cinder pull owner/mtp "
			    "--file Q8_0 (or start the router with --auto-pull)");

	/* With auto-pull the same references are accepted and flagged; nothing is downloaded. */
	RouterConfig pending;
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"owner/missing:Q4_K_M\"\n[[models]]\nid = \"b\"\n"
		      "model = \"./m.gguf\"\ndraft_model = \"owner/draft\"\n",
		      pending, err, true) == 0);
	const RouterModelConfig *pa = find_model(pending, "a");
	CHECK(pa->pending_pull && pa->model_path.empty());
	CHECK_STR(pa->model, "owner/missing:Q4_K_M");
	const RouterModelConfig *pb = find_model(pending, "b");
	CHECK(pb->pending_pull && !pb->model_path.empty() && pb->draft_model_path.empty());
	/* Local paths must exist even with auto-pull. */
	expect_config_error(fx, miss_model, -ENOENT,
			    "3: model './nope.gguf' does not exist (resolved to '" + fx.td.at("conf/nope.gguf") + "')",
			    true);

	/* Bare references never resolve against the working directory, only next to router.toml or
	 * in the cache - even when the working directory holds a same-named file or directory. */
	char *saved_cwd = ::getcwd(nullptr, 0);
	CHECK(saved_cwd != nullptr);
	write_file(fx.td.at("cwd/stray.gguf"), "gguf");
	write_file(fx.td.at("cwd/owner/only/model.gguf"), "gguf");
	CHECK(::chdir(fx.td.at("cwd").c_str()) == 0);
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"stray.gguf\"\n", -ENOENT,
			    "3: model 'stray.gguf' not found: it is not an existing path or a cached model id");
	CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"owner/only\"\n", cfg, err) == 0);
	CHECK_STR(cfg.models[0].model_path, only);
	CHECK(::chdir(saved_cwd) == 0);
	std::free(saved_cwd);

	std::printf("  [PASS] router config: local path / cache / revision resolution, `cinder pull` hints, auto-pull\n");
}

/* ---- name resolution --------------------------------------------------------------------- */

RouterConfig make_route_config()
{
	RouterConfig cfg;
	RouterModelConfig qwen;
	qwen.id      = "qwen";
	qwen.aliases = {"default", "q"};
	RouterProfile fast;
	fast.name = "fast";
	RouterProfile thinking;
	thinking.name = "thinking";
	qwen.profiles = {fast, thinking};
	RouterModelConfig plain;
	plain.id = "plain";
	RouterModelConfig cached;
	cached.id         = "owner/repo:Q4_K_M"; /* discovered ids may contain ':' */
	cached.discovered = true;
	cfg.models        = {qwen, plain, cached};
	return cfg;
}

void test_resolve_model_name()
{
	const RouterConfig cfg = make_route_config();
	const RouterModelConfig *m = nullptr;
	const RouterProfile     *p = nullptr;

	CHECK(resolve_router_model_name(cfg, "qwen", m, p));
	CHECK(m == &cfg.models[0] && p == nullptr);
	CHECK(resolve_router_model_name(cfg, "default", m, p));
	CHECK(m == &cfg.models[0] && p == nullptr);
	CHECK(resolve_router_model_name(cfg, "q", m, p));
	CHECK(m == &cfg.models[0] && p == nullptr);

	CHECK(resolve_router_model_name(cfg, "qwen:fast", m, p));
	CHECK(m == &cfg.models[0] && p == &cfg.models[0].profiles[0]);
	CHECK(resolve_router_model_name(cfg, "default:thinking", m, p));
	CHECK(m == &cfg.models[0] && p == &cfg.models[0].profiles[1]);
	CHECK(resolve_router_model_name(cfg, "q:fast", m, p));
	CHECK(m == &cfg.models[0] && p->name == "fast");

	/* A cached id containing ':' matches exactly before any profile split is attempted. */
	CHECK(resolve_router_model_name(cfg, "owner/repo:Q4_K_M", m, p));
	CHECK(m == &cfg.models[2] && p == nullptr);

	/* Unknown names, unknown profiles and empty strings fail and null both outputs. */
	m = &cfg.models[0];
	p = &cfg.models[0].profiles[0];
	CHECK(!resolve_router_model_name(cfg, "nope", m, p));
	CHECK(m == nullptr && p == nullptr);
	CHECK(!resolve_router_model_name(cfg, "qwen:slow", m, p) && m == nullptr && p == nullptr);
	CHECK(!resolve_router_model_name(cfg, "plain:fast", m, p) && m == nullptr);
	CHECK(!resolve_router_model_name(cfg, "", m, p) && m == nullptr);
	CHECK(!resolve_router_model_name(cfg, ":fast", m, p) && m == nullptr);
	CHECK(!resolve_router_model_name(cfg, "qwen:", m, p) && m == nullptr);
	CHECK(!resolve_router_model_name(cfg, "QWEN", m, p) && m == nullptr); /* names are case-sensitive */

	std::printf("  [PASS] resolve_router_model_name: ids, aliases, <name>:<profile>, unknowns\n");
}

/* ---- profile overlay --------------------------------------------------------------------- */

JsonValue parse_json(const std::string &text)
{
	JsonValue v;
	std::string err;
	CHECK(json_parse(text, v, &err) == 0);
	return v;
}

RouterProfile full_profile()
{
	RouterProfile p;
	p.name              = "fast";
	p.enable_thinking   = false;
	p.temperature       = 0.2;
	p.top_p             = 0.9;
	p.top_k             = 20u;
	p.max_tokens        = 256u;
	p.presence_penalty  = 0.5;
	p.frequency_penalty = 0.25;
	p.system_prompt     = "Answer briefly.";
	return p;
}

void test_overlay_openai()
{
	const RouterProfile p = full_profile();

	/* Everything omitted: every profile field lands, "model" becomes the canonical id. */
	JsonValue body = parse_json(R"({"model":"alias:fast","messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK_STR(body.find("model")->as_string(), "qwen");
	CHECK(body.find("temperature")->as_double() == 0.2);
	CHECK(body.find("top_p")->as_double() == 0.9);
	CHECK(body.find("top_k")->as_int() == 20);
	CHECK(body.find("max_tokens")->as_int() == 256);
	CHECK(body.find("presence_penalty")->as_double() == 0.5);
	CHECK(body.find("frequency_penalty")->as_double() == 0.25);
	const JsonValue *kw = body.find("chat_template_kwargs");
	CHECK(kw && kw->is_object() && kw->find("enable_thinking")->is_bool() && !kw->find("enable_thinking")->as_bool(true));
	CHECK(body.find("thinking") == nullptr); /* the Anthropic field is never added to OpenAI bodies */
	const JsonValue *msgs = body.find("messages");
	CHECK(msgs->as_array().size() == 2u);
	CHECK_STR(msgs->as_array()[0].find("role")->as_string(), "system");
	CHECK_STR(msgs->as_array()[0].find("content")->as_string(), "Answer briefly.");
	CHECK_STR(msgs->as_array()[1].find("content")->as_string(), "hi");

	/* Client values (including null = omitted) are respected. */
	body = parse_json(R"({"model":"x:fast","temperature":0.9,"max_tokens":7,"top_p":null,
			      "chat_template_kwargs":{"enable_thinking":true,"other":1},
			      "messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK(body.find("temperature")->as_double() == 0.9); /* explicit client value wins */
	CHECK(body.find("max_tokens")->as_int() == 7);
	CHECK(body.find("top_p")->as_double() == 0.9);       /* null means omitted: profile fills it */
	CHECK(body.find("top_k")->as_int() == 20);
	const JsonValue *kw2 = body.find("chat_template_kwargs");
	CHECK(kw2->find("enable_thinking")->as_bool(false));  /* client's thinking choice kept */
	CHECK(kw2->find("other")->as_int() == 1);

	/* chat_template_kwargs without enable_thinking gains it while keeping the other keys. */
	body = parse_json(R"({"model":"x:fast","chat_template_kwargs":{"preserve_thinking":true},
			      "messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	const JsonValue *kw3 = body.find("chat_template_kwargs");
	CHECK(kw3->find("preserve_thinking")->as_bool(false));
	CHECK(kw3->find("enable_thinking") && !kw3->find("enable_thinking")->as_bool(true));
	/* ... and a malformed chat_template_kwargs is left alone rather than clobbered. */
	body = parse_json(R"({"model":"x:fast","chat_template_kwargs":"nope","messages":[]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK(body.find("chat_template_kwargs")->is_string());

	/* A client max_completion_tokens suppresses max_tokens. */
	body = parse_json(R"({"model":"x:fast","max_completion_tokens":9,"messages":[]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK(body.find("max_tokens") == nullptr && body.find("max_completion_tokens")->as_int() == 9);

	/* Leading system message (string): prefix with a blank line, only once. */
	body = parse_json(R"({"model":"x:fast","messages":[{"role":"system","content":"Be nice."},
			      {"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	msgs = body.find("messages");
	CHECK(msgs->as_array().size() == 2u);
	CHECK_STR(msgs->as_array()[0].find("content")->as_string(), "Answer briefly.\n\nBe nice.");
	/* Empty system content: no dangling blank lines. */
	body = parse_json(R"({"model":"x:fast","messages":[{"role":"system","content":""},{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK_STR(body.find("messages")->as_array()[0].find("content")->as_string(), "Answer briefly.");
	/* Leading system message with content parts. */
	body = parse_json(R"({"model":"x:fast","messages":[{"role":"system","content":[{"type":"text","text":"Be nice."}]},
			      {"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	const JsonValue &parts = *body.find("messages")->as_array()[0].find("content");
	CHECK(parts.as_array().size() == 2u);
	CHECK_STR(parts.as_array()[0].find("type")->as_string(), "text");
	CHECK_STR(parts.as_array()[0].find("text")->as_string(), "Answer briefly.\n\n");
	CHECK_STR(parts.as_array()[1].find("text")->as_string(), "Be nice.");
	/* A system message that is not first does not count as the leading one. */
	body = parse_json(R"({"model":"x:fast","messages":[{"role":"user","content":"hi"},
			      {"role":"system","content":"late"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	msgs = body.find("messages");
	CHECK(msgs->as_array().size() == 3u);
	CHECK_STR(msgs->as_array()[0].find("role")->as_string(), "system");
	CHECK_STR(msgs->as_array()[2].find("content")->as_string(), "late");
	/* A leading "developer" message is the system message (cinder-serve treats it as one): the
	 * prompt joins it instead of adding a second system turn in front. */
	body = parse_json(R"({"model":"x:fast","messages":[{"role":"developer","content":"Be nice."},
			      {"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	msgs = body.find("messages");
	CHECK(msgs->as_array().size() == 2u);
	CHECK_STR(msgs->as_array()[0].find("role")->as_string(), "developer");
	CHECK_STR(msgs->as_array()[0].find("content")->as_string(), "Answer briefly.\n\nBe nice.");

	/* An empty profile only rewrites the model. */
	RouterProfile none;
	body = parse_json(R"({"model":"x:none","messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(none, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK_STR(json_stringify(body), R"({"messages":[{"content":"hi","role":"user"}],"model":"qwen"})");

	/* Non-object bodies are left untouched. */
	JsonValue arr = parse_json("[1,2]");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, arr);
	CHECK_STR(json_stringify(arr), "[1,2]");

	std::printf("  [PASS] apply_profile_overlay (OpenAI): omitted-only fields, thinking kwargs, system prompt\n");
}

void test_overlay_anthropic()
{
	const RouterProfile p = full_profile();

	JsonValue body = parse_json(R"({"model":"alias:fast","messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::AnthropicMessages, body);
	CHECK_STR(body.find("model")->as_string(), "qwen");
	CHECK(body.find("temperature")->as_double() == 0.2);
	CHECK(body.find("top_p")->as_double() == 0.9);
	CHECK(body.find("top_k")->as_int() == 20);
	CHECK(body.find("max_tokens")->as_int() == 256);
	CHECK(body.find("presence_penalty") == nullptr && body.find("frequency_penalty") == nullptr);
	CHECK(body.find("chat_template_kwargs") == nullptr);
	const JsonValue *th = body.find("thinking");
	CHECK(th && th->is_object() && th->as_object().size() == 1u && th->find("type")->as_string() == "disabled");
	CHECK_STR(body.find("system")->as_string(), "Answer briefly.");
	CHECK(body.find("messages")->as_array().size() == 1u); /* never injected into messages */

	/* Client choices win; enable_thinking = true maps to "enabled". */
	RouterProfile think = p;
	think.enable_thinking = true;
	body = parse_json(R"({"model":"x","max_tokens":5,"temperature":1.0,"thinking":{"type":"enabled","budget_tokens":2048},
			      "system":"Be nice.","messages":[]})");
	apply_profile_overlay(think, "qwen", ProfileApiDialect::AnthropicMessages, body);
	CHECK(body.find("max_tokens")->as_int() == 5 && body.find("temperature")->as_double() == 1.0);
	CHECK(body.find("thinking")->find("budget_tokens")->as_int() == 2048);
	CHECK_STR(body.find("system")->as_string(), "Answer briefly.\n\nBe nice.");
	body = parse_json(R"({"model":"x","messages":[]})");
	apply_profile_overlay(think, "qwen", ProfileApiDialect::AnthropicMessages, body);
	CHECK_STR(body.find("thinking")->find("type")->as_string(), "enabled");

	/* system as text blocks, empty string, and null. */
	body = parse_json(R"({"model":"x","system":[{"type":"text","text":"Be nice."}],"messages":[]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::AnthropicMessages, body);
	const JsonValue &blocks = *body.find("system");
	CHECK(blocks.is_array() && blocks.as_array().size() == 2u);
	CHECK_STR(blocks.as_array()[0].find("text")->as_string(), "Answer briefly.\n\n");
	CHECK_STR(blocks.as_array()[1].find("text")->as_string(), "Be nice.");
	body = parse_json(R"({"model":"x","system":"","messages":[]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::AnthropicMessages, body);
	CHECK_STR(body.find("system")->as_string(), "Answer briefly.");
	body = parse_json(R"({"model":"x","system":null,"messages":[]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::AnthropicMessages, body);
	CHECK_STR(body.find("system")->as_string(), "Answer briefly.");

	std::printf("  [PASS] apply_profile_overlay (Anthropic): sampling fields, thinking mapping, system prepend\n");
}

void test_overlay_responses()
{
	const RouterProfile p = full_profile();

	/* Everything omitted: the Responses spellings land, nothing from the other dialects does. */
	JsonValue body = parse_json(R"({"model":"alias:fast","input":"hi"})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiResponses, body);
	CHECK_STR(body.find("model")->as_string(), "qwen");
	CHECK(body.find("temperature")->as_double() == 0.2);
	CHECK(body.find("top_p")->as_double() == 0.9);
	CHECK(body.find("max_output_tokens")->as_int() == 256);
	const JsonValue *reasoning = body.find("reasoning");
	CHECK(reasoning && reasoning->is_object() && reasoning->as_object().size() == 1u);
	CHECK_STR(reasoning->find("effort")->as_string(), "none"); /* enable_thinking = false */
	CHECK_STR(body.find("instructions")->as_string(), "Answer briefly.");
	CHECK_STR(body.find("input")->as_string(), "hi");
	for (const char *key : {"max_tokens", "top_k", "presence_penalty", "frequency_penalty", "chat_template_kwargs",
				"thinking", "messages", "system"})
		CHECK(body.find(key) == nullptr);

	/* Client values win, null means omitted, and existing instructions get the prompt in front. */
	body = parse_json(R"({"model":"x","input":"hi","temperature":1.0,"top_p":null,"max_output_tokens":9,
			      "reasoning":{"effort":"high"},"instructions":"Be nice."})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiResponses, body);
	CHECK(body.find("temperature")->as_double() == 1.0);
	CHECK(body.find("top_p")->as_double() == 0.9);
	CHECK(body.find("max_output_tokens")->as_int() == 9);
	CHECK_STR(body.find("reasoning")->find("effort")->as_string(), "high");
	CHECK_STR(body.find("instructions")->as_string(), "Answer briefly.\n\nBe nice.");

	/* A reasoning object without an effort gains one and keeps its other keys; enable_thinking =
	 * true asks for the default effort. Empty instructions get no dangling blank lines. */
	RouterProfile think   = p;
	think.enable_thinking = true;
	body = parse_json(R"({"model":"x","input":"hi","reasoning":{"summary":"auto"},"instructions":""})");
	apply_profile_overlay(think, "qwen", ProfileApiDialect::OpenAiResponses, body);
	CHECK_STR(body.find("reasoning")->find("effort")->as_string(), "medium");
	CHECK_STR(body.find("reasoning")->find("summary")->as_string(), "auto");
	CHECK_STR(body.find("instructions")->as_string(), "Answer briefly.");

	/* Malformed fields are left for cinder-serve to reject rather than clobbered. */
	body = parse_json(R"({"model":"x","input":"hi","reasoning":"none","instructions":5})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiResponses, body);
	CHECK(body.find("reasoning")->is_string() && body.find("instructions")->as_int() == 5);

	/* A profile without enable_thinking leaves the reasoning setting to the server default. */
	RouterProfile plain   = p;
	plain.enable_thinking = std::nullopt;
	body = parse_json(R"({"model":"x","input":"hi"})");
	apply_profile_overlay(plain, "qwen", ProfileApiDialect::OpenAiResponses, body);
	CHECK(body.find("reasoning") == nullptr);

	std::printf("  [PASS] apply_profile_overlay (Responses): max_output_tokens, reasoning.effort, instructions\n");
}

void test_profile_extended_samplers_and_ollama_overlay()
{
	/* Parse all extended sampler and thinking-budget profile keys from TOML. */
	TempDir dir;
	write_file(dir.at("m.gguf"), "gguf");
	const std::string cfg_path = dir.at("router.toml");
	write_file(cfg_path, R"(
[router]
discover_cache = false

[[models]]
id = "qwen"
model = "m.gguf"

[models.profiles.precise]
min_p = 0.05
typical_p = 0.95
repeat_penalty = 1.15
repeat_last_n = 128
thinking_token_budget = 512
reasoning_effort = "low"
temperature = 0.3
top_p = 0.9
top_k = 40
max_tokens = 300
presence_penalty = 0.2
frequency_penalty = 0.1
system_prompt = "Be exact."
)");

	RouterConfig cfg;
	std::string err;
	CHECK(load_router_config(cfg_path, dir.path + "/empty", false, cfg, &err) == 0);
	CHECK(cfg.models.size() == 1u && cfg.models[0].profiles.size() == 1u);
	const RouterProfile &p = cfg.models[0].profiles[0];
	CHECK(p.min_p && *p.min_p == 0.05);
	CHECK(p.typical_p && *p.typical_p == 0.95);
	CHECK(p.repeat_penalty && *p.repeat_penalty == 1.15);
	CHECK(p.repeat_last_n && *p.repeat_last_n == 128);
	CHECK(p.thinking_token_budget && *p.thinking_token_budget == 512);
	CHECK_STR(p.reasoning_effort, "low");

	/* Validation rejects out-of-range values and unknown reasoning_effort. */
	auto expect_bad = [&](const std::string &snippet) {
		const std::string bad_path = dir.at("bad.toml");
		write_file(bad_path, "[router]\ndiscover_cache = false\n[[models]]\nid = "
		                     "\"q\"\nmodel = \"m.gguf\"\n[models.profiles.p]\n" +
		                             snippet + "\n");
		RouterConfig tmp;
		std::string e;
		CHECK(load_router_config(bad_path, dir.path + "/empty", false, tmp, &e) == -EINVAL);
	};
	expect_bad("min_p = 1.5");
	expect_bad("typical_p = 0.0");
	expect_bad("repeat_penalty = 0.0");
	expect_bad("repeat_last_n = -2");
	expect_bad("thinking_token_budget = -2");
	expect_bad("reasoning_effort = \"turbo\"");

	/* OpenAI overlay: all new fields land, client values never overwritten. */
	JsonValue body = parse_json(
		R"({"model":"qwen:precise","min_p":0.2,"thinking_token_budget":null,"messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK_STR(body.find("model")->as_string(), "qwen");
	CHECK(body.find("min_p")->as_double() == 0.2); /* client wins */
	CHECK(body.find("typical_p")->as_double() == 0.95);
	CHECK(body.find("repeat_penalty")->as_double() == 1.15);
	CHECK(body.find("repeat_last_n")->as_int() == 128);
	CHECK(body.find("thinking_token_budget")->as_int() == 512);
	CHECK_STR(body.find("reasoning_effort")->as_string(), "low");

	/* Anthropic overlay: min_p, repeat_penalty, thinking.budget_tokens from profile. */
	body = parse_json(
		R"({"model":"qwen:precise","messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::AnthropicMessages, body);
	CHECK(body.find("min_p")->as_double() == 0.05);
	CHECK(body.find("repeat_penalty")->as_double() == 1.15);
	const JsonValue *th = body.find("thinking");
	CHECK(th && th->is_object() && th->find("type")->as_string() == "enabled" &&
	      th->find("budget_tokens")->as_int() == 512);

	/* Responses overlay: sampler fields + reasoning.effort = "low". */
	body = parse_json(R"({"model":"qwen:precise","input":"hi"})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OpenAiResponses, body);
	CHECK(body.find("min_p")->as_double() == 0.05);
	CHECK(body.find("typical_p")->as_double() == 0.95);
	CHECK(body.find("repeat_penalty")->as_double() == 1.15);
	CHECK(body.find("repeat_last_n")->as_int() == 128);
	CHECK_STR(body.find("reasoning")->find("effort")->as_string(), "low");

	/* OllamaChat overlay: options{} populated, think = "low", system message prepended, client wins. */
	body = parse_json(
		R"({"model":"qwen:precise","options":{"temperature":0.9},"messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OllamaChat, body);
	CHECK_STR(body.find("model")->as_string(), "qwen");
	const JsonValue *opts = body.find("options");
	CHECK(opts && opts->is_object());
	CHECK(opts->find("temperature")->as_double() == 0.9); /* client wins */
	CHECK(opts->find("top_p")->as_double() == 0.9);
	CHECK(opts->find("top_k")->as_int() == 40);
	CHECK(opts->find("min_p")->as_double() == 0.05);
	CHECK(opts->find("typical_p")->as_double() == 0.95);
	CHECK(opts->find("repeat_penalty")->as_double() == 1.15);
	CHECK(opts->find("repeat_last_n")->as_int() == 128);
	CHECK(opts->find("presence_penalty")->as_double() == 0.2);
	CHECK(opts->find("frequency_penalty")->as_double() == 0.1);
	CHECK(opts->find("num_predict")->as_int() == 300);
	CHECK_STR(body.find("think")->as_string(), "low");
	CHECK_STR(body.find("messages")->as_array()[0].find("role")->as_string(), "system");
	CHECK_STR(body.find("messages")->as_array()[0].find("content")->as_string(), "Be exact.");

	/* OllamaGenerate overlay: top-level system prepended, raw=true skips system, client think wins. */
	body = parse_json(
		R"({"model":"qwen:precise","prompt":"hi","system":"User sys.","think":false})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OllamaGenerate, body);
	CHECK_STR(body.find("system")->as_string(), "Be exact.\n\nUser sys.");
	CHECK(body.find("think")->is_bool() &&
	      !body.find("think")->as_bool(true)); /* client wins */
	CHECK(body.find("options")->find("num_predict")->as_int() == 300);

	body = parse_json(R"({"model":"qwen:precise","prompt":"hi","raw":true})");
	apply_profile_overlay(p, "qwen", ProfileApiDialect::OllamaGenerate, body);
	CHECK(body.find("system") == nullptr);

	/* reasoning_effort="none" maps to think=false on Ollama. */
	RouterProfile no_think;
	no_think.name = "nothink";
	no_think.reasoning_effort = "none";
	body = parse_json(R"({"model":"qwen:nothink","prompt":"hi"})");
	apply_profile_overlay(no_think, "qwen", ProfileApiDialect::OllamaGenerate, body);
	CHECK(body.find("think")->is_bool() && !body.find("think")->as_bool(true));
	CHECK(body.find("options") == nullptr); /* no empty options object added */

	/* OpenAI thinking-control group: client reasoning_effort / budget / enable_thinking suppresses all profile thinking fields. */
	RouterProfile heavy = p;
	heavy.enable_thinking = true;
	body = parse_json(
		R"({"model":"qwen:precise","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(heavy, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK_STR(body.find("reasoning_effort")->as_string(), "high");
	CHECK(body.find("thinking_token_budget") == nullptr);
	CHECK(body.find("chat_template_kwargs") == nullptr);

	body = parse_json(
		R"({"model":"qwen:precise","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(heavy, "qwen", ProfileApiDialect::OpenAiChat, body);
	CHECK_STR(body.find("reasoning_effort")->as_string(), "none");
	CHECK(body.find("thinking_token_budget") == nullptr);
	CHECK(body.find("chat_template_kwargs") == nullptr);

	/* Anthropic client thinking={"type":"enabled"} without budget_tokens inherits profile reasoning_effort tier budget. */
	RouterProfile effort_only;
	effort_only.name = "effort";
	effort_only.reasoning_effort = "low";
	body = parse_json(
		R"({"model":"qwen:effort","thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]})");
	apply_profile_overlay(effort_only, "qwen", ProfileApiDialect::AnthropicMessages, body);
	CHECK(body.find("thinking")->find("budget_tokens")->as_int() == 1024);

	/* Ollama clamps profile top_p = 0.0 to 0.01 so Ollama's (0, 1] validation accepts it. */
	RouterProfile zero_top_p;
	zero_top_p.name = "z";
	zero_top_p.top_p = 0.0;
	body = parse_json(R"({"model":"qwen:z","prompt":"hi"})");
	apply_profile_overlay(zero_top_p, "qwen", ProfileApiDialect::OllamaGenerate, body);
	CHECK(body.find("options")->find("top_p")->as_double() == 0.01);

	std::printf("  [PASS] extended profile keys & Ollama overlays\n");
}

void test_router_config_weights_isq()
{
	ConfigFixture fx;
	const std::string model_file = fx.td.at("m.gguf");
	write_file(model_file, "GGUF");
	RouterConfig cfg;
	std::string err;
	const std::string toml = "[router]\n"
	                         "discover_cache = false\n"
	                         "weights = \"auto\"\n"
	                         "\n"
	                         "[[models]]\n"
	                         "id = \"inherited\"\n"
	                         "model = \"" +
	                         model_file +
	                         "\"\n"
	                         "\n"
	                         "[[models]]\n"
	                         "id = \"explicit_fp8\"\n"
	                         "model = \"" +
	                         model_file +
	                         "\"\n"
	                         "weights = \"F8_E4M3\"\n"
	                         "\n"
	                         "[[models]]\n"
	                         "id = \"opt_out\"\n"
	                         "model = \"" +
	                         model_file +
	                         "\"\n"
	                         "weights = \"none\"\n";
	CHECK(fx.load(toml, cfg, err) == 0);
	CHECK(cfg.weights == "auto");
	CHECK(cfg.models.size() == 3u);
	CHECK_STR(cfg.models[0].weights, "auto");
	CHECK_STR(cfg.models[1].weights, "fp8");
	CHECK_STR(cfg.models[2].weights, "none");

	RouterConfig bad;
	std::string berr;
	CHECK(fx.load("[router]\nweights = \"int3\"\n", bad, berr) == -EINVAL);
	CHECK(fx.load("[[models]]\nid = \"m\"\nmodel = \"" + model_file +
	                      "\"\nweights = \"bogus\"\n",
	              bad, berr) == -EINVAL);
	std::printf("  [PASS] router config ISQ weights inheritance, normalization & validation\n");
}

void test_router_config_loras()
{
	unsetenv("CINDER_AUTO_POLICY");
	ConfigFixture fx;
	const std::string model_file = fx.td.at("conf/m.gguf");
	const std::string lora_a = fx.td.at("conf/lora_a.gguf");
	const std::string lora_b = fx.td.at("conf/lora_b.gguf");
	write_file(model_file, "gguf");
	write_file(lora_a, "lora-a");
	write_file(lora_b, "lora-b");

	RouterConfig cfg;
	std::string err;
	const std::string toml = "[[models]]\n"
				 "id = \"qwen\"\n"
				 "aliases = [\"default\"]\n"
				 "model = \"./m.gguf\"\n"
				 "loras = [\"coder=./lora_a.gguf:0.75\", \"./lora_b.gguf:0.5\"]\n";
	CHECK(fx.load(toml, cfg, err) == 0);
	const RouterModelConfig *m = find_model(cfg, "qwen");
	CHECK(m != nullptr && m->loras.size() == 2u && m->lora_names.size() == 1u);
	CHECK_STR(m->lora_names[0], "coder");
	CHECK(m->loras[0] == "coder=" + lora_a + ":0.75");
	CHECK(m->loras[1] == lora_b + ":0.5");

	/* Resolve <model>:<lora_name> and <alias>:<lora_name> */
	const RouterModelConfig *rm = nullptr;
	const RouterProfile *rp = nullptr;
	std::string lora_name;
	CHECK(resolve_router_model_name(cfg, "qwen:coder", rm, rp, &lora_name));
	CHECK(rm == m && rp == nullptr && lora_name == "coder");
	CHECK(resolve_router_model_name(cfg, "default:coder", rm, rp, &lora_name));
	CHECK(rm == m && rp == nullptr && lora_name == "coder");

	/* Forbid --lora in extra_args */
	RouterConfig bad;
	std::string berr;
	CHECK(fx.load("[[models]]\nid = \"qwen\"\nmodel = \"./m.gguf\"\nextra_args = [\"--lora\", "
	              "\"./lora_a.gguf\"]\n",
	              bad, berr) == -EINVAL);
	CHECK_CONTAINS(berr, "loras");

	/* Reject profile / LoRA name collision */
	CHECK(fx.load("[[models]]\nid = \"qwen\"\nmodel = \"./m.gguf\"\nloras = "
	              "[\"fast=./lora_a.gguf\"]\n"
	              "[models.profiles.fast]\ntemperature = 0.2\n",
	              bad, berr) == -EINVAL);

	/* Reject missing LoRA path */
	CHECK(fx.load("[[models]]\nid = \"qwen\"\nmodel = \"./m.gguf\"\nloras = "
	              "[\"coder=./missing.gguf\"]\n",
	              bad, berr) == -ENOENT);

	/* Reject '.' and '..' adapter names */
	CHECK(fx.load("[[models]]\nid = \"qwen\"\nmodel = \"./m.gguf\"\nloras = "
	              "[\".=./lora_a.gguf\"]\n",
	              bad, berr) == -EINVAL);
	CHECK(fx.load("[[models]]\nid = \"qwen\"\nmodel = \"./m.gguf\"\nloras = "
	              "[\"..=./lora_a.gguf\"]\n",
	              bad, berr) == -EINVAL);

	std::printf(
		"  [PASS] router config loras resolution, route registration, and validation\n");
}

void test_router_config_gpu_watchdog()
{
	ConfigFixture fx;
	write_file(fx.td.at("conf/m.gguf"), "gguf");

	/* [router] gpu_watchdog_sec inherits into models without an explicit override, while a
	 * per-model setting (including 0 to disable) overrides the router default. */
	RouterConfig cfg;
	std::string err;
	const std::string valid_toml = "[router]\n"
				       "gpu_watchdog_sec = 90\n"
				       "\n"
				       "[[models]]\n"
				       "id = \"inherited\"\n"
				       "model = \"./m.gguf\"\n"
				       "\n"
				       "[[models]]\n"
				       "id = \"disabled\"\n"
				       "model = \"./m.gguf\"\n"
				       "gpu_watchdog_sec = 0\n"
				       "\n"
				       "[[models]]\n"
				       "id = \"custom\"\n"
				       "model = \"./m.gguf\"\n"
				       "gpu_watchdog_sec = 86400\n";
	CHECK(fx.load(valid_toml, cfg, err) == 0);
	CHECK(cfg.gpu_watchdog_sec.has_value() && *cfg.gpu_watchdog_sec == 90u);
	CHECK(cfg.models.size() == 3u);
	CHECK(cfg.models[0].gpu_watchdog_sec.has_value() && *cfg.models[0].gpu_watchdog_sec == 90u);
	CHECK(cfg.models[1].gpu_watchdog_sec.has_value() && *cfg.models[1].gpu_watchdog_sec == 0u);
	CHECK(cfg.models[2].gpu_watchdog_sec.has_value() &&
	      *cfg.models[2].gpu_watchdog_sec == 86400u);

	/* Range and type validation in [router] and [[models]]. */
	expect_config_error(
		fx,
		"[router]\ngpu_watchdog_sec = -1\n[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n",
		-EINVAL, "2: 'gpu_watchdog_sec' must be an integer between 0 and 4294967295");
	expect_config_error(
		fx,
		"[router]\ngpu_watchdog_sec = 4294967296\n[[models]]\nid = \"a\"\nmodel = "
		"\"./m.gguf\"\n",
		-EINVAL, "2: 'gpu_watchdog_sec' must be an integer between 0 and 4294967295");
	expect_config_error(fx,
	                    "[router]\ngpu_watchdog_sec = \"120\"\n[[models]]\nid = \"a\"\nmodel = "
	                    "\"./m.gguf\"\n",
	                    -EINVAL,
	                    "2: 'gpu_watchdog_sec' must be an integer between 0 and 4294967295");
	expect_config_error(
		fx, "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\ngpu_watchdog_sec = -5\n",
		-EINVAL, "4: 'gpu_watchdog_sec' must be an integer between 0 and 4294967295");
	expect_config_error(
		fx, "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\ngpu_watchdog_sec = 4294967296\n",
		-EINVAL, "4: 'gpu_watchdog_sec' must be an integer between 0 and 4294967295");

	std::printf("  [PASS] router config gpu_watchdog_sec inheritance, override, and range "
	            "validation\n");
}

void test_router_config_devices_and_cuda()
{
	/* Canonical device ID parser */
	{
		GpuChoice kind{};
		uint32_t idx = 99u;
		CHECK(parse_canonical_device_id("metal", kind, idx) && kind == GpuChoice::Metal &&
		      idx == 0u);
		CHECK(parse_canonical_device_id("hip:0", kind, idx) && kind == GpuChoice::Hip &&
		      idx == 0u);
		CHECK(parse_canonical_device_id("hip:15", kind, idx) && kind == GpuChoice::Hip &&
		      idx == 15u);
		CHECK(parse_canonical_device_id("cuda:0", kind, idx) && kind == GpuChoice::Cuda &&
		      idx == 0u);
		CHECK(parse_canonical_device_id("cuda:7", kind, idx) && kind == GpuChoice::Cuda &&
		      idx == 7u);

		CHECK(!parse_canonical_device_id("", kind, idx));
		CHECK(!parse_canonical_device_id("metal:0", kind, idx));
		CHECK(!parse_canonical_device_id("hip", kind, idx));
		CHECK(!parse_canonical_device_id("cuda", kind, idx));
		CHECK(!parse_canonical_device_id("hip:16", kind, idx));
		CHECK(!parse_canonical_device_id("cuda:01", kind, idx));
		CHECK(!parse_canonical_device_id("hip:-1", kind, idx));
		CHECK(!parse_canonical_device_id("cpu:0", kind, idx));
	}

	ConfigFixture fx;
	write_file(fx.td.at("conf/m.gguf"), "gguf");

	/* Valid single CUDA device + single-cuda model + cuda_vram_budget_gb + cuda-first policy */
	{
		RouterConfig cfg;
		std::string err;
		const std::string toml = "[router]\n"
					 "auto_policy = \"cuda-first\"\n"
					 "\n"
					 "[[devices]]\n"
					 "id = \"cuda:0\"\n"
					 "vram_budget_gb = 20.5\n"
					 "\n"
					 "[[models]]\n"
					 "id = \"c\"\n"
					 "model = \"./m.gguf\"\n"
					 "mode = \"single-cuda\"\n"
					 "device = \"cuda:0\"\n"
					 "cuda_vram_budget_gb = 18.0\n";
		CHECK(fx.load(toml, cfg, err) == 0);
		CHECK(cfg.auto_policy == AutoPolicy::CudaFirst);
		CHECK(!cfg.experimental_multi_egpu);
		CHECK(cfg.devices.size() == 1u);
		CHECK_STR(cfg.devices[0].id, "cuda:0");
		CHECK(cfg.devices[0].kind == GpuChoice::Cuda);
		CHECK(cfg.devices[0].enabled);
		CHECK(cfg.devices[0].vram_budget_gb.has_value() &&
		      *cfg.devices[0].vram_budget_gb == 20.5);
		CHECK(cfg.models.size() == 1u);
		CHECK(!cfg.models[0].mode_auto);
		CHECK(cfg.models[0].mode == FitExecMode::SingleCuda);
		CHECK_STR(cfg.models[0].device, "cuda:0");
		CHECK(cfg.models[0].cuda_vram_budget_gb.has_value() &&
		      *cfg.models[0].cuda_vram_budget_gb == 18.0);
	}

	/* Single-eGPU gate: >1 enabled external GPU fails by default, passes with opt-in or 2nd
	 * device disabled, and respects CLI override + $CINDER_EXPERIMENTAL_MULTI_EGPU. */
	const std::string two_egpu_toml = "[[devices]]\n"
					  "id = \"hip:0\"\n"
					  "kind = \"hip\"\n"
					  "socket = \"/tmp/macrdnad-0.sock\"\n"
					  "\n"
					  "[[devices]]\n"
					  "id = \"cuda:0\"\n"
					  "kind = \"cuda\"\n"
					  "\n"
					  "[[models]]\n"
					  "id = \"a\"\n"
					  "model = \"./m.gguf\"\n"
					  "device = \"cuda:0\"\n";
	expect_config_error(fx, two_egpu_toml, -EINVAL,
	                    "1: more than one enabled external GPU in [[devices]] requires "
	                    "[router] experimental_multi_egpu = true (macrdna/macnv currently "
	                    "support one active eGPU)");

	{
		/* CLI --experimental-multi-egpu unlocks 2+ [[devices]] even when TOML omits it. */
		const std::string p = fx.td.at("conf/multi_ov.toml");
		write_file(p, two_egpu_toml);
		RouterConfig cfg;
		std::string err;
		CHECK(load_router_config(p, fx.models_dir, false, cfg, &err, true) == 0);
		CHECK(cfg.experimental_multi_egpu);
		CHECK(cfg.devices.size() == 2u);
		CHECK_STR(cfg.devices[0].socket, "/tmp/macrdnad-0.sock");

		/* CLI --no-experimental-multi-egpu rejects even when TOML enables it. */
		const std::string p2 = fx.td.at("conf/multi_toml.toml");
		write_file(p2, "[router]\nexperimental_multi_egpu = true\n" + two_egpu_toml);
		CHECK(load_router_config(p2, fx.models_dir, false, cfg, &err) == 0);
		CHECK(cfg.experimental_multi_egpu);
		CHECK(load_router_config(p2, fx.models_dir, false, cfg, &err, false) == -EINVAL);
		CHECK_CONTAINS(err, "experimental_multi_egpu = true");
	}

	/* Second device disabled does not trip the single-eGPU gate. */
	{
		RouterConfig cfg;
		std::string err;
		const std::string one_enabled = "[[devices]]\n"
						"id = \"hip:0\"\n"
						"[[devices]]\n"
						"id = \"cuda:0\"\n"
						"enabled = false\n"
						"[[models]]\n"
						"id = \"a\"\n"
						"model = \"./m.gguf\"\n"
						"device = \"hip:0\"\n";
		CHECK(fx.load(one_enabled, cfg, err) == 0);
		CHECK(cfg.devices.size() == 2u);
		CHECK(!cfg.devices[1].enabled);
	}

	/* $CINDER_EXPERIMENTAL_MULTI_EGPU=1 enables multi-eGPU unless overridden to false by TOML
	 * or CLI --no-experimental-multi-egpu. */
	{
		::setenv("CINDER_EXPERIMENTAL_MULTI_EGPU", "1", 1);
		RouterConfig cfg;
		std::string err;
		CHECK(fx.load(two_egpu_toml, cfg, err) == 0);
		CHECK(cfg.experimental_multi_egpu);
		CHECK(fx.load("[router]\nexperimental_multi_egpu = false\n" + two_egpu_toml, cfg,
		              err) == -EINVAL);
		CHECK_CONTAINS(err, "experimental_multi_egpu = true");
		const std::string p = fx.td.at("conf/env_ov_false.toml");
		write_file(p, two_egpu_toml);
		CHECK(load_router_config(p, fx.models_dir, false, cfg, &err, false) == -EINVAL);
		CHECK_CONTAINS(err, "experimental_multi_egpu = true");
		::unsetenv("CINDER_EXPERIMENTAL_MULTI_EGPU");
	}

	/* Validation errors on [[devices]], model device, and reserved flags. */
	expect_config_error(fx, "devices = 3\n", -EINVAL,
	                    "1: 'devices' must be an array of tables ([[devices]])");
	expect_config_error(fx, "[[devices]]\nkind = \"hip\"\n", -EINVAL,
	                    "1: [[devices]] entry is missing required key 'id'");
	expect_config_error(fx, "[[devices]]\nid = \"metal\"\n", -EINVAL,
	                    "2: [[devices]] 'id' must be \"hip:<0..15>\" or \"cuda:<0..15>\"");
	expect_config_error(fx, "[[devices]]\nid = \"hip:0\"\nkind = \"cuda\"\n", -EINVAL,
	                    "3: [[devices]] 'kind' does not match device id 'hip:0'");
	expect_config_error(fx, "[[devices]]\nid = \"cuda:0\"\nsocket = \"/tmp/x.sock\"\n", -EINVAL,
	                    "3: [[devices]] 'socket' is valid only for kind = \"hip\"");
	expect_config_error(fx,
	                    "[router]\nexperimental_multi_egpu = true\n"
	                    "[[devices]]\nid = \"hip:0\"\n[[devices]]\nid = \"hip:0\"\n",
	                    -EINVAL, "6: duplicate device id 'hip:0' in [[devices]]");
	expect_config_error(fx,
	                    "[[devices]]\nid = \"hip:0\"\n"
	                    "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\ndevice = \"cuda:0\"\n",
	                    -EINVAL,
	                    "6: model 'a' targets device 'cuda:0' which is not enabled in "
	                    "[[devices]]");
	expect_config_error(fx, "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\ndevice = \"hip\"\n",
	                    -EINVAL,
	                    "4: 'device' must be \"metal\", \"hip:<0..15>\", or \"cuda:<0..15>\"");
	expect_config_error(fx,
	                    "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
	                    "extra_args = [\"--cuda-vram-budget-gb\", \"20\"]\n",
	                    -EINVAL,
	                    "4: extra_args must not contain '--cuda-vram-budget-gb': set it with "
	                    "the 'cuda_vram_budget_gb' key instead");
	expect_config_error(fx,
	                    "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
	                    "extra_args = [\"--experimental-multi-egpu\"]\n",
	                    -EINVAL,
	                    "4: extra_args must not contain '--experimental-multi-egpu': set it "
	                    "with the '[router] experimental_multi_egpu' key instead");
	expect_config_error(fx,
	                    "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
	                    "extra_args = [\"--egpu-health-interval\", \"5s\"]\n",
	                    -EINVAL,
	                    "4: extra_args must not contain '--egpu-health-interval': set it with "
	                    "the '[router] egpu_health_interval' key instead");

	/* [router] egpu_health_interval default (5s), custom duration, off/0 */
	{
		RouterConfig cfg;
		std::string err;
		CHECK(fx.load("[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n", cfg, err) == 0);
		CHECK(cfg.egpu_health_interval_sec == 5u);
		CHECK(fx.load("[router]\negpu_health_interval = \"15s\"\n"
		              "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n",
		              cfg, err) == 0);
		CHECK(cfg.egpu_health_interval_sec == 15u);
		CHECK(fx.load("[router]\negpu_health_interval = \"off\"\n"
		              "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n",
		              cfg, err) == 0);
		CHECK(cfg.egpu_health_interval_sec == 0u);
	}

	/* [[devices]] socket validation: reject control chars, relative/flag paths, and overlong paths. */
	expect_config_error(
		fx, "[[devices]]\nid = \"hip:0\"\nsocket = \"relative.sock\"\n", -EINVAL,
		"3: [[devices]] 'socket' must be an absolute path starting with '/' or '~/'");
	expect_config_error(
		fx, "[[devices]]\nid = \"hip:0\"\nsocket = \"--bad-flag\"\n", -EINVAL,
		"3: [[devices]] 'socket' must be an absolute path starting with '/' or '~/'");
	expect_config_error(fx, "[[devices]]\nid = \"hip:0\"\nsocket = \"/tmp/bad\\n.sock\"\n",
	                    -EINVAL, "3: [[devices]] 'socket' must not contain control characters");
	{
		const std::string long_sock = "/tmp/" + std::string(140u, 'a') + ".sock";
		expect_config_error(
			fx, "[[devices]]\nid = \"hip:0\"\nsocket = \"" + long_sock + "\"\n",
			-EINVAL,
			"3: [[devices]] 'socket' path exceeds Unix socket limit (103 bytes)");
	}
	/* ~/ expansion for [[devices]] socket succeeds and yields an absolute path. */
	{
		RouterConfig cfg;
		std::string err;
		const char *orig_home = std::getenv("HOME");
		const std::string saved_home = orig_home ? orig_home : "";
		::setenv("HOME", "/tmp", 1);
		CHECK(fx.load("[[devices]]\nid = \"hip:0\"\nsocket = \"~/macrdnad.sock\"\n", cfg,
		              err) == 0);
		CHECK(cfg.devices.size() == 1u);
		CHECK_STR(cfg.devices[0].socket, "/tmp/macrdnad.sock");
		if (orig_home)
			::setenv("HOME", saved_home.c_str(), 1);
		else
			::unsetenv("HOME");
	}

	/* Multiple enabled HIP [[devices]] require explicit, distinct sockets. */
	expect_config_error(fx,
	                    "[router]\nexperimental_multi_egpu = true\n"
	                    "[[devices]]\nid = \"hip:0\"\n"
	                    "[[devices]]\nid = \"hip:1\"\n",
	                    -EINVAL,
	                    "3: [[devices]] entry 'hip:0' must set an explicit 'socket' when "
	                    "multiple HIP devices are enabled");
	expect_config_error(fx,
	                    "[router]\nexperimental_multi_egpu = true\n"
	                    "[[devices]]\nid = \"hip:0\"\nsocket = \"/tmp/r9700.sock\"\n"
	                    "[[devices]]\nid = \"hip:1\"\nsocket = \"/tmp/r9700.sock\"\n",
	                    -EINVAL,
	                    "6: duplicate [[devices]] HIP 'socket' '/tmp/r9700.sock' on 'hip:1'");
	{
		RouterConfig cfg;
		std::string err;
		CHECK(fx.load("[router]\nexperimental_multi_egpu = true\n"
		              "[[devices]]\nid = \"hip:0\"\nsocket = \"/tmp/r9700-0.sock\"\n"
		              "[[devices]]\nid = \"hip:1\"\nsocket = \"/tmp/r9700-1.sock\"\n",
		              cfg, err) == 0);
		CHECK(cfg.devices.size() == 2u);
	}

	/* Contradictory (mode, device) combinations are rejected at config load. */
	expect_config_error(fx,
	                    "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
	                    "mode = \"single-metal\"\ndevice = \"cuda:0\"\n",
	                    -EINVAL,
	                    "5: model 'a' sets mode = \"single-metal\" which conflicts with device "
	                    "= \"cuda:0\"");
	expect_config_error(
		fx,
		"[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
		"mode = \"single-cuda\"\ndevice = \"hip:0\"\n",
		-EINVAL,
		"5: model 'a' sets mode = \"single-cuda\" which conflicts with device = \"hip:0\"");
	expect_config_error(
		fx,
		"[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
		"mode = \"single-hip\"\ndevice = \"metal\"\n",
		-EINVAL,
		"5: model 'a' sets mode = \"single-hip\" which conflicts with device = \"metal\"");
	expect_config_error(
		fx,
		"[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
		"mode = \"single-cpu\"\ndevice = \"metal\"\n",
		-EINVAL,
		"5: model 'a' sets mode = \"single-cpu\" which conflicts with device = \"metal\"");
	expect_config_error(fx,
	                    "[[models]]\nid = \"a\"\nmodel = \"./m.gguf\"\n"
	                    "mode = \"layer-split\"\nfirst_gpu = \"hip\"\nsecond_gpu = \"metal\"\n"
	                    "device = \"cuda:0\"\n",
	                    -EINVAL,
	                    "7: model 'a' sets mode = \"layer-split\" which conflicts with device "
	                    "= \"cuda:0\"");

	std::printf("  [PASS] router config [[devices]], CUDA fields, and single-eGPU gate\n");
}

} /* namespace */

int main()
{
	std::printf("test_cinder_toml\n");
	test_toml_document();
	test_toml_errors();
	test_toml_key_depth_cap();
	test_toml_file_and_size_cap();
	test_parse_duration();
	test_router_config_defaults_and_discovery();
	test_router_config_env_policy();
	test_router_config_syntax_and_types();
	test_router_config_names_and_duplicates();
	test_router_config_forbidden_extra_args();
	test_router_config_disk_prefix_cache();
	test_router_config_model_resolution();
	test_resolve_model_name();
	test_overlay_openai();
	test_overlay_anthropic();
	test_overlay_responses();
	test_profile_extended_samplers_and_ollama_overlay();
	test_router_config_weights_isq();
	test_router_config_loras();
	test_router_config_gpu_watchdog();
	test_router_config_devices_and_cuda();
	std::printf("[PASS] test_cinder_toml: TOML subset parser, router config loader, routes and profile overlays\n");
	return 0;
}
