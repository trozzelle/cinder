/*
 * Cinder Track C: tests/test_grammar_gbnf.cpp
 *
 * Zero-GPU unit tests for the llama.cpp-compatible GBNF parser and compiler.
 */
#include "text/grammar_gbnf.h"
#include "text/grammar_utf8.h"

#include <cerrno>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, std::string(msg).c_str()); \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

std::shared_ptr<const Grammar> compile_ok(std::string_view gbnf, const GbnfCompileOptions &opts = {})
{
	auto g = std::make_shared<Grammar>();
	std::string err;
	const int rc = build_gbnf_grammar(gbnf, *g, &err, opts);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] unexpected compile error rc=%d: %s\n", rc, err.c_str());
		g_fails++;
		return nullptr;
	}
	return g;
}

int compile_err(std::string_view gbnf, std::string *err_out = nullptr, const GbnfCompileOptions &opts = {})
{
	Grammar g;
	std::string err;
	const int rc = build_gbnf_grammar(gbnf, g, &err, opts);
	if (err_out)
		*err_out = err;
	return rc;
}

bool full_match(const std::shared_ptr<const Grammar> &g, std::string_view s)
{
	if (!g)
		return false;
	GrammarMatcher m(g);
	return m.advance(s) && m.can_end();
}

/* ------------------------------------------------------------------------ */

void test_basic_alternation_and_epsilon()
{
	auto g = compile_ok(R"(root ::= "yes" | "no")");
	CHECK(g != nullptr, "compile basic alternation");
	CHECK(full_match(g, "yes"), "accept yes");
	CHECK(full_match(g, "no"), "accept no");
	CHECK(!full_match(g, "maybe"), "reject maybe");
	CHECK(!full_match(g, "yes!"), "reject trailing");
	CHECK(!full_match(g, ""), "reject empty");

	auto g_eps = compile_ok(R"(root ::= "a" | "")");
	CHECK(full_match(g_eps, "a"), "accept a");
	CHECK(full_match(g_eps, ""), "accept empty string literal");
	CHECK(!full_match(g_eps, "b"), "reject b");

	auto g_trail_pipe = compile_ok("root ::= \"a\" |\n");
	CHECK(full_match(g_trail_pipe, "a"), "trailing pipe accepts a");
	CHECK(full_match(g_trail_pipe, ""), "trailing pipe accepts epsilon");

	auto g_empty_rule = compile_ok("root ::= \n");
	CHECK(full_match(g_empty_rule, ""), "empty rule accepts epsilon");
	CHECK(!full_match(g_empty_rule, "a"), "empty rule rejects a");

	std::printf("[PASS] basic_alternation_and_epsilon\n");
}

void test_char_classes_escapes_and_negation()
{
	auto g_ident = compile_ok(R"(root ::= [a-zA-Z_][a-zA-Z0-9_-]*)");
	CHECK(full_match(g_ident, "foo_1-bar"), "accept valid ident");
	CHECK(full_match(g_ident, "_"), "accept single underscore");
	CHECK(!full_match(g_ident, "1foo"), "reject leading digit");
	CHECK(!full_match(g_ident, ""), "reject empty ident");

	auto g_neg = compile_ok(R"(root ::= [^"\n]+)");
	CHECK(full_match(g_neg, "hello world!"), "negated class accepts text");
	CHECK(!full_match(g_neg, "a\"b"), "negated class rejects quote");
	CHECK(!full_match(g_neg, "a\nb"), "negated class rejects newline");
	CHECK(!full_match(g_neg, ""), "negated + rejects empty");

	auto g_esc = compile_ok(R"(root ::= [\t\r\n\\\]\-]+)");
	CHECK(full_match(g_esc, "\t\r\n\\]-"), "accept escaped class chars");
	CHECK(!full_match(g_esc, "a"), "reject non-escaped char");

	auto g_dash = compile_ok(R"(root ::= [-a][a-])");
	CHECK(full_match(g_dash, "--"), "leading/trailing dash literal");
	CHECK(full_match(g_dash, "aa"), "dash class accepts a");
	CHECK(!full_match(g_dash, "ab"), "dash class rejects b");

	auto g_hash = compile_ok("root ::= [#a-z]+\n");
	CHECK(full_match(g_hash, "#abc#"), "hash inside char class is literal");

	std::printf("[PASS] char_classes_escapes_and_negation\n");
}

void test_comments_and_multiline_continuations()
{
	const char *gbnf = R"(
# Top-level comment
  root ::= # inline comment after ::=
    prefix # comment mid-expr
    "#" # hash inside literal is not a comment
    suffix

  # Blank and comment lines before next rule
  prefix ::=
    "pre-"
    | "PRE-"

  suffix ::= "ok" |
    "OK"
)";
	auto g = compile_ok(gbnf);
	CHECK(g != nullptr, "compile multiline with comments");
	CHECK(full_match(g, "pre-#ok"), "accept pre-#ok");
	CHECK(full_match(g, "PRE-#OK"), "accept PRE-#OK");
	CHECK(!full_match(g, "pre-ok"), "reject missing literal #");
	CHECK(!full_match(g, "pre-#no"), "reject wrong suffix");

	std::printf("[PASS] comments_and_multiline_continuations\n");
}

void test_quantifiers_and_grouping()
{
	auto g_q = compile_ok(R"(
root ::= "a"? "b"* "c"+ "d"{2} "e"{2,} "f"{1,3}
)");
	CHECK(full_match(g_q, "cddeeff"), "accept minimal bounds");
	CHECK(full_match(g_q, "abbbcddeeefff"), "accept typical match");
	CHECK(!full_match(g_q, "aaddeeff"), "reject two a's");
	CHECK(!full_match(g_q, "ddeeff"), "reject zero c's");
	CHECK(!full_match(g_q, "cdeeff"), "reject one d");
	CHECK(!full_match(g_q, "cdddeeff"), "reject three d's");
	CHECK(!full_match(g_q, "cddf"), "reject zero e's");
	CHECK(!full_match(g_q, "cddef"), "reject one e");
	CHECK(full_match(g_q, "cddeeef"), "accept 3 e's and 1 f");
	CHECK(!full_match(g_q, "cddeeffff"), "reject 4 f's");

	/* Verify single-Chars optimization emits GElemKind::Rep. */
	auto g_rep = compile_ok(R"(root ::= ([0-9]){2,4})");
	bool found_rep = false;
	for (const GElem &e : g_rep->elems) {
		if (e.kind == GElemKind::Rep && e.min == 2u && e.max == 4u)
			found_rep = true;
	}
	CHECK(found_rep, "single-Chars quantifier lowers to GElemKind::Rep");
	CHECK(full_match(g_rep, "12"), "accept 2 digits");
	CHECK(full_match(g_rep, "1234"), "accept 4 digits");
	CHECK(!full_match(g_rep, "1"), "reject 1 digit");
	CHECK(!full_match(g_rep, "12345"), "reject 5 digits");

	/* General multi-byte / grouped atoms with quantifiers. */
	auto g_grp = compile_ok(R"(root ::= ("ab" | "cd"){1,2} ("xy")* ("zz")?)");
	CHECK(full_match(g_grp, "ab"), "accept 1 group");
	CHECK(full_match(g_grp, "abcdxyxyzz"), "accept 2 groups + tail");
	CHECK(!full_match(g_grp, ""), "reject 0 of {1,2}");
	CHECK(!full_match(g_grp, "ababcd"), "reject 3 of {1,2}");
	CHECK(!full_match(g_grp, "abzzzz"), "reject 2 of ?");

	auto g_zero = compile_ok(R"(root ::= "a" [b-c]{0} "d"{0,0} "e"{1})");
	CHECK(full_match(g_zero, "ae"), "zero-count quantifier matches epsilon");
	CHECK(!full_match(g_zero, "abe"), "zero-count quantifier rejects b");

	std::printf("[PASS] quantifiers_and_grouping\n");
}

void test_recursive_json_subset()
{
	const char *json_gbnf = R"(
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
    string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
    value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws

# Optional space
ws ::= ([ \t\n] ws)?
)";
	auto g = compile_ok(json_gbnf);
	CHECK(g != nullptr, "compile JSON-subset GBNF");

	CHECK(full_match(g, R"({"a": 1, "b": [true, false, null, "hi\n", {"nested": -3.5e+2}]})"),
	      "accept valid nested JSON");
	CHECK(full_match(g, "{}"), "accept empty object");
	CHECK(!full_match(g, "[]"), "root requires object, reject array");
	CHECK(!full_match(g, R"({"a": 1,)"), "reject unclosed object");
	CHECK(!full_match(g, R"({"a": 01})"), "reject leading zero in number");
	CHECK(!full_match(g, R"({"a": "bad\q"})"), "reject invalid JSON escape");

	std::printf("[PASS] recursive_json_subset\n");
}

void test_utf8_literals_and_classes()
{
	auto g_lit = compile_ok(R"(root ::= "caf\u00e9" " " "\U0001F600" " " "\xC3\xA9" " " "naïve")");
	CHECK(g_lit != nullptr, "compile UTF-8 escapes and literals");
	CHECK(full_match(g_lit, "café 😀 é naïve"), "accept UTF-8 literal and escapes");
	CHECK(!full_match(g_lit, "cafe 😀 é naïve"), "reject ASCII e instead of é");

	auto g_range = compile_ok(R"(root ::= [\u00e0-\u00ff]+)");
	CHECK(full_match(g_range, "\xC3\xA0\xC3\xA9\xC3\xBF"), "accept U+00E0..U+00FF UTF-8");
	CHECK(!full_match(g_range, "a"), "reject ASCII outside U+00E0..U+00FF");
	CHECK(!full_match(g_range, "\xC3\x9F"), "reject U+00DF below range");
	CHECK(!full_match(g_range, "\xFF"), "reject invalid raw UTF-8 byte");

	auto g_neg = compile_ok(R"(root ::= [^a]+)");
	CHECK(full_match(g_neg, "b"), "negated class accepts ASCII b");
	CHECK(full_match(g_neg, "é"), "negated class accepts 2-byte UTF-8");
	CHECK(full_match(g_neg, "中"), "negated class accepts 3-byte UTF-8");
	CHECK(full_match(g_neg, "🚀"), "negated class accepts 4-byte UTF-8");
	CHECK(!full_match(g_neg, "a"), "negated class rejects a");
	CHECK(!full_match(g_neg, "b\x80"), "negated class rejects stray continuation byte");

	auto g_any = compile_ok(R"(root ::= [^]{1,3})");
	CHECK(full_match(g_any, "Aé🚀"), "[^] matches 1..3 mixed-width UTF-8 codepoints");
	CHECK(!full_match(g_any, "Aé🚀x"), "[^]{1,3} rejects 4 codepoints");

	std::printf("[PASS] utf8_literals_and_classes\n");
}

void test_optional_think_root_wrapper()
{
	GbnfCompileOptions opts;
	opts.root.optional_block_open  = "<think>";
	opts.root.optional_block_close = "</think>";

	auto g = compile_ok(R"(root ::= "yes" | "no")", opts);
	CHECK(g != nullptr, "compile with think wrapper");

	CHECK(full_match(g, "<think>let me consider</think>yes"), "accept think block + yes");
	CHECK(full_match(g, "  \n<think>multi\nline</think>\n\tno"), "accept whitespace around think block");
	CHECK(full_match(g, "yes"), "accept direct yes without think block");
	CHECK(!full_match(g, " yes"), "preserve exact GBNF whitespace when no think block emitted");
	CHECK(!full_match(g, "<think>hi</think>maybe"), "reject invalid answer after think block");
	CHECK(!full_match(g, "<think>unclosed"), "reject unclosed think block");

	std::printf("[PASS] optional_think_root_wrapper\n");
}

void test_error_cases()
{
	std::string err;

	CHECK(compile_err("", &err) == -EINVAL, "empty input -> -EINVAL");
	CHECK(compile_err("   \n# comment only\n\t ", &err) == -EINVAL, "whitespace/comment only -> -EINVAL");

	{
		GbnfCompileOptions small;
		small.max_input_bytes = 10u;
		CHECK(compile_err(R"(root ::= "1234567890")", &err, small) == -E2BIG,
		      "oversized input -> -E2BIG");
	}

	CHECK(compile_err(R"(foo ::= "a")", &err) == -EINVAL, "missing root rule -> -EINVAL");
	CHECK(compile_err(R"(root ::= missing)", &err) == -EINVAL, "undefined rule ref -> -EINVAL");
	CHECK(compile_err("root ::= \"a\"\nunused ::= nope\n", &err) == -EINVAL,
	      "undefined ref in non-root rule -> -EINVAL");
	CHECK(compile_err("root ::= \"a\"\nroot ::= \"b\"\n", &err) == -EINVAL,
	      "duplicate rule def -> -EINVAL");

	/* Left recursion (direct, indirect, through nullable prefix) & unproductive. */
	CHECK(compile_err(R"(root ::= root "a" | "a")", &err) == -EINVAL,
	      "direct left recursion -> -EINVAL");
	CHECK(compile_err("root ::= a \"x\"\na ::= root \"y\" | \"z\"\n", &err) == -EINVAL,
	      "indirect left recursion -> -EINVAL");
	CHECK(compile_err("root ::= opt root \"a\" | \"a\"\nopt ::= \"b\"?\n", &err) == -EINVAL,
	      "nullable-prefix left recursion -> -EINVAL");
	CHECK(compile_err("root ::= a\na ::= a \"x\"\n", &err) == -EINVAL,
	      "unproductive rule -> -EINVAL");

	/* Quantifier bounds errors. */
	CHECK(compile_err(R"(root ::= "a"{5,2})", &err) == -EINVAL, "inverted bounds -> -EINVAL");
	CHECK(compile_err(R"(root ::= "a"{0,257})", &err) == -E2BIG, "exceed default max_repeat -> -E2BIG");
	CHECK(compile_err(R"(root ::= "a"{300,})", &err) == -E2BIG, "lower exceeds max_repeat -> -E2BIG");
	CHECK(compile_err(R"(root ::= "a"{300})", &err) == -E2BIG, "exact exceeds max_repeat -> -E2BIG");
	{
		GbnfCompileOptions cap;
		cap.max_repeat = 4u;
		CHECK(compile_err(R"(root ::= "a"{1,5})", &err, cap) == -E2BIG,
		      "exceed custom max_repeat -> -E2BIG");
	}

	/* Unicode / escape errors. */
	CHECK(compile_err(R"(root ::= "\uD800")", &err) == -EINVAL, "high surrogate in literal -> -EINVAL");
	CHECK(compile_err(R"(root ::= "\uDFFF")", &err) == -EINVAL, "low surrogate in literal -> -EINVAL");
	CHECK(compile_err(R"(root ::= "\U0000DB00")", &err) == -EINVAL, "surrogate in \\U -> -EINVAL");
	CHECK(compile_err(R"(root ::= "\U00110000")", &err) == -EINVAL, "> 0x10FFFF in \\U -> -EINVAL");
	CHECK(compile_err(R"(root ::= [\uD800])", &err) == -EINVAL, "surrogate in class -> -EINVAL");
	CHECK(compile_err(R"(root ::= [\U00110000])", &err) == -EINVAL, "> 0x10FFFF in class -> -EINVAL");
	CHECK(compile_err(R"(root ::= "\q")", &err) == -EINVAL, "invalid escape in literal -> -EINVAL");
	CHECK(compile_err(R"(root ::= [\q])", &err) == -EINVAL, "invalid escape in class -> -EINVAL");
	CHECK(compile_err(R"(root ::= "\x1")", &err) == -EINVAL, "short \\x escape -> -EINVAL");

	/* Syntax errors. */
	CHECK(compile_err(R"(root ::= "unclosed)", &err) == -EINVAL, "unclosed string -> -EINVAL");
	CHECK(compile_err(R"(root ::= [a-z)", &err) == -EINVAL, "unclosed class -> -EINVAL");
	CHECK(compile_err(R"(root ::= [])", &err) == -EINVAL, "empty char class -> -EINVAL");
	CHECK(compile_err(R"(root ::= [z-a])", &err) == -EINVAL, "reversed class range -> -EINVAL");
	CHECK(compile_err(R"(root ::= ("a")", &err) == -EINVAL, "unclosed group -> -EINVAL");
	CHECK(compile_err(R"(root ::= "a"))", &err) == -EINVAL, "stray closing paren -> -EINVAL");
	CHECK(compile_err(R"(root ::= * "a")", &err) == -EINVAL, "leading quantifier -> -EINVAL");
	CHECK(compile_err(R"(root ::= "a"{})", &err) == -EINVAL, "empty brace quantifier -> -EINVAL");
	CHECK(compile_err(R"(root ::= "a"{1,2,3})", &err) == -EINVAL, "malformed brace quantifier -> -EINVAL");
	CHECK(compile_err(R"(1bad ::= "a")", &err) == -EINVAL, "digit-leading ident -> -EINVAL");
	CHECK(compile_err(R"(_bad ::= "a")", &err) == -EINVAL, "underscore-leading ident -> -EINVAL");
	CHECK(compile_err(R"(root "a")", &err) == -EINVAL, "missing ::= -> -EINVAL");

	std::printf("[PASS] error_cases\n");
}

void test_whitespace_before_quantifier_and_bracket_escapes()
{
	const char *gbnf =
		"root ::= (\"a\" | \"b\") + \"\\[ok\\]\" [0-9] *\n";
	auto g = compile_ok(gbnf);
	CHECK(g != nullptr, "whitespace before quantifier and bracket escapes compile");
	CHECK(full_match(g, "aba[ok]123"), "matches valid string");
	CHECK(full_match(g, "a[ok]"), "matches zero trailing digits");
	CHECK(!full_match(g, "[ok]123"), "rejects zero leading a/b");

	std::printf("[PASS] whitespace_before_quantifier_and_bracket_escapes\n");
}

void test_grammar_utf8_helpers_and_boundaries()
{
	using grammar_utf8::CpRange;
	using grammar_utf8::CpSet;
	using grammar_utf8::emit_utf8_cp_ranges;
	using grammar_utf8::negate_cp_set;
	using grammar_utf8::normalize_cp_set;

	auto eq_set = [](const CpSet &a, const CpSet &b) -> bool {
		if (a.size() != b.size())
			return false;
		for (size_t i = 0; i < a.size(); i++) {
			if (a[i].lo != b[i].lo || a[i].hi != b[i].hi)
				return false;
		}
		return true;
	};

	/* normalize_cp_set: drops invalid/surrogates, clamps to U+10FFFF, sorts and merges. */
	{
		CpSet s = {
			{0x110000u, 0x120000u}, {10u, 5u},
			{0xD800u, 0xDFFFu},     {0xD7FFu, 0xE000u},
			{0x0080u, 0x0090u},     {0x007Fu, 0x0080u},
			{0x0091u, 0x00A0u},     {0x10FFFEu, 0x120000u},
		};
		normalize_cp_set(s);
		const CpSet want = {
			{0x007Fu, 0x00A0u},
			{0xD7FFu, 0xD7FFu},
			{0xE000u, 0xE000u},
			{0x10FFFEu, 0x10FFFFu},
		};
		CHECK(eq_set(s, want),
		      "normalize_cp_set strips surrogates, clamps max, sorts and merges");
	}

	/* negate_cp_set: empty <-> full scalar universe, surrogate gap preserved. */
	{
		const CpSet univ = negate_cp_set({});
		CHECK(eq_set(univ, {{0u, 0xD7FFu}, {0xE000u, 0x10FFFFu}}),
		      "negate empty yields scalar universe");
		CHECK(negate_cp_set(univ).empty(), "negate scalar universe yields empty");
		CHECK(negate_cp_set({{0u, 0x10FFFFu}}).empty(),
		      "negate unnormalized full range yields empty");

		CpSet boundary = {
			{0x007Fu, 0x0080u},  {0x07FFu, 0x0800u},     {0xD7FFu, 0xE000u},
			{0xFFFFu, 0x10000u}, {0x10FFFFu, 0x10FFFFu},
		};
		const CpSet comp = negate_cp_set(boundary);
		const CpSet want_comp = {
			{0x0000u, 0x007Eu}, {0x0081u, 0x07FEu},    {0x0801u, 0xD7FEu},
			{0xE001u, 0xFFFEu}, {0x10001u, 0x10FFFEu},
		};
		CHECK(eq_set(comp, want_comp),
		      "negate_cp_set across all UTF-8 and surrogate boundaries");
		normalize_cp_set(boundary);
		CHECK(eq_set(negate_cp_set(comp), boundary),
		      "double negation round-trip matches normalized input");
	}

	/* emit_utf8_cp_ranges: exact byte sequences across 1/2/3/4-byte and surrogate boundaries. */
	auto build_utf8_only = [&](const CpSet &ranges) -> std::shared_ptr<const Grammar> {
		GrammarBuilder b;
		std::vector<GrammarBuilder::Seq> alts;
		emit_utf8_cp_ranges(b, ranges, alts);
		const uint32_t root = alts.empty() ? b.add_rule() : b.alt_rule(std::move(alts));
		auto g = std::make_shared<Grammar>();
		std::string err;
		if (b.finish(root, *g, &err) != 0)
			return nullptr;
		return g;
	};

	{
		GrammarBuilder b;
		std::vector<GrammarBuilder::Seq> alts;
		emit_utf8_cp_ranges(b, {{0x0000u, 0x007Fu}}, alts);
		CHECK(alts.empty(), "ASCII-only range emits zero non-ASCII sequences");

		emit_utf8_cp_ranges(b, {{0xD800u, 0xDFFFu}}, alts);
		CHECK(alts.empty(), "surrogate-only range emits zero sequences");
	}
	{
		auto g = build_utf8_only({{0x007Fu, 0x0080u}});
		CHECK(g != nullptr, "compile U+007F..U+0080");
		CHECK(full_match(g, "\xC2\x80"), "accept U+0080");
		CHECK(!full_match(g, "\x7F"), "U+007F omitted from non-ASCII emitter");
		CHECK(!full_match(g, "\xC1\xBF"), "reject overlong 2-byte U+007F");
		CHECK(!full_match(g, "\xC2\x81"), "reject U+0081");
	}
	{
		auto g = build_utf8_only({{0x07FFu, 0x0800u}});
		CHECK(g != nullptr, "compile U+07FF..U+0800");
		CHECK(full_match(g, "\xDF\xBF"), "accept U+07FF");
		CHECK(full_match(g, "\xE0\xA0\x80"), "accept U+0800");
		CHECK(!full_match(g, "\xDF\xBE"), "reject U+07FE");
		CHECK(!full_match(g, "\xE0\x9F\xBF"), "reject overlong 3-byte U+07FF");
		CHECK(!full_match(g, "\xE0\xA0\x81"), "reject U+0801");
	}
	{
		auto g = build_utf8_only({{0xD7FFu, 0xE000u}});
		CHECK(g != nullptr, "compile U+D7FF..U+E000 across surrogates");
		CHECK(full_match(g, "\xED\x9F\xBF"), "accept U+D7FF");
		CHECK(full_match(g, "\xEE\x80\x80"), "accept U+E000");
		CHECK(!full_match(g, "\xED\xA0\x80"), "reject surrogate U+D800");
		CHECK(!full_match(g, "\xED\xAF\xBF"), "reject surrogate U+DBFF");
		CHECK(!full_match(g, "\xED\xB0\x80"), "reject surrogate U+DC00");
		CHECK(!full_match(g, "\xED\xBF\xBF"), "reject surrogate U+DFFF");
	}
	{
		auto g = build_utf8_only({{0xFFFFu, 0x10000u}});
		CHECK(g != nullptr, "compile U+FFFF..U+10000");
		CHECK(full_match(g, "\xEF\xBF\xBF"), "accept U+FFFF");
		CHECK(full_match(g, "\xF0\x90\x80\x80"), "accept U+10000");
		CHECK(!full_match(g, "\xEF\xBF\xBE"), "reject U+FFFE");
		CHECK(!full_match(g, "\xF0\x8F\xBF\xBF"), "reject overlong 4-byte U+FFFF");
		CHECK(!full_match(g, "\xF0\x90\x80\x81"), "reject U+10001");
	}
	{
		auto g = build_utf8_only({{0x10FFFEu, 0x10FFFFu}});
		CHECK(g != nullptr, "compile U+10FFFE..U+10FFFF");
		CHECK(full_match(g, "\xF4\x8F\xBF\xBE"), "accept U+10FFFE");
		CHECK(full_match(g, "\xF4\x8F\xBF\xBF"), "accept U+10FFFF");
		CHECK(!full_match(g, "\xF4\x8F\xBF\xBD"), "reject U+10FFFD");
		CHECK(!full_match(g, "\xF4\x90\x80\x80"), "reject out-of-range U+110000");
	}

	/* End-to-end GBNF cross-width class & negation across surrogate gap. */
	{
		auto g = compile_ok(
			R"(root ::= [\u007F-\u0080] [\u07FF-\u0800] [\uD7FF-\uE000] [\U0000FFFF-\U00010000] [\U0010FFFE-\U0010FFFF])");
		CHECK(g != nullptr, "compile GBNF cross-width boundary sequence");
		CHECK(full_match(g, "\x7F\xDF\xBF\xED\x9F\xBF\xEF\xBF\xBF\xF4\x8F\xBF\xBE"),
		      "accept lower side of each UTF-8 width boundary");
		CHECK(full_match(
			      g,
			      "\xC2\x80\xE0\xA0\x80\xEE\x80\x80\xF0\x90\x80\x80\xF4\x8F\xBF\xBF"),
		      "accept upper side of each UTF-8 width boundary");
		CHECK(!full_match(g, "\x7F\xDF\xBF\xED\xA0\x80\xEF\xBF\xBF\xF4\x8F\xBF\xBF"),
		      "GBNF class spanning D7FF..E000 rejects UTF-8 encoded surrogate");

		auto g_neg = compile_ok(R"(root ::= [^\x00-\x7F])");
		CHECK(g_neg != nullptr, "compile GBNF negated ASCII class");
		CHECK(!full_match(g_neg, "\x7F"), "negated ASCII rejects 0x7F");
		CHECK(full_match(g_neg, "\xC2\x80"), "negated ASCII accepts U+0080");
		CHECK(full_match(g_neg, "\xED\x9F\xBF"), "negated ASCII accepts U+D7FF");
		CHECK(!full_match(g_neg, "\xED\xA0\x80"), "negated ASCII rejects surrogate U+D800");
		CHECK(full_match(g_neg, "\xEE\x80\x80"), "negated ASCII accepts U+E000");
		CHECK(full_match(g_neg, "\xF4\x8F\xBF\xBF"), "negated ASCII accepts U+10FFFF");
		CHECK(!full_match(g_neg, "\xF4\x90\x80\x80"), "negated ASCII rejects U+110000");
	}

	std::printf("[PASS] grammar_utf8_helpers_and_boundaries\n");
}

} /* namespace */

int main()
{
	test_basic_alternation_and_epsilon();
	test_char_classes_escapes_and_negation();
	test_comments_and_multiline_continuations();
	test_quantifiers_and_grouping();
	test_recursive_json_subset();
	test_utf8_literals_and_classes();
	test_optional_think_root_wrapper();
	test_error_cases();
	test_whitespace_before_quantifier_and_bracket_escapes();
	test_grammar_utf8_helpers_and_boundaries();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_grammar_gbnf: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_grammar_gbnf: ALL TESTS PASSED\n");
	return 0;
}
