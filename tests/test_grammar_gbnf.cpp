/*
 * Cinder Track C: tests/test_grammar_gbnf.cpp
 *
 * Zero-GPU unit tests for the llama.cpp-compatible GBNF parser and compiler.
 */
#include "grammar_gbnf.h"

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
	if (g_fails != 0) {
		std::fprintf(stderr, "test_grammar_gbnf: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_grammar_gbnf: ALL TESTS PASSED\n");
	return 0;
}
