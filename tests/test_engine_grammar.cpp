/*
 * Cinder Track C: tests/test_engine_grammar.cpp
 *
 * Zero-GPU unit tests for cinder-serve structured outputs and tool calling:
 *   - insertion-ordered JSON + Python json.dumps-compatible writer
 *   - byte-level grammar matcher (generic JSON, JSON Schema subset, integer ranges)
 *   - token masks (trie DFS + string fast path) vs brute force on random walks
 *   - GrammarConstraint logit masking, EOS gating and </think> activation
 *   - tool-call validation, output parsing (Hermes / Qwen XML / Llama 3) and forced-call grammars
 *   - tool-calling chat templates vs golden renders of the upstream Jinja templates
 *   - mask latency on a synthetic 150k-token vocabulary (optional real tokenizer via
 *     CINDER_GRAMMAR_BENCH_TOKENIZER=<Hugging Face tokenizer directory>)
 */
#include "grammar.h"
#include "json.h"
#include "tokenizer.h"
#include "tool_call.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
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

JsonValue parse_or_die(const std::string &s)
{
	JsonValue v;
	JsonParseOptions po;
	po.preserve_key_order = true;
	std::string err;
	if (json_parse(s, v, &err, po) != 0) {
		std::fprintf(stderr, "bad test JSON: %s (%s)\n", s.c_str(), err.c_str());
		std::abort();
	}
	return v;
}

std::shared_ptr<const Grammar> schema_grammar(const std::string &schema_json, int *rc_out = nullptr,
					      std::string *err_out = nullptr)
{
	auto g = std::make_shared<Grammar>();
	std::string err;
	const int rc = build_json_schema_grammar(parse_or_die(schema_json), *g, &err);
	if (rc_out)
		*rc_out = rc;
	if (err_out)
		*err_out = err;
	return rc == 0 ? g : nullptr;
}

bool full_match(const std::shared_ptr<const Grammar> &g, std::string_view s)
{
	GrammarMatcher m(g);
	return m.advance(s) && m.can_end();
}

/* ------------------------------------------------------------------------ */

void test_json_ordered_and_dumps()
{
	JsonValue v = parse_or_die(R"({"zeta":1,"alpha":[1,2.5,"x\u00e9"],"mid":{"b":null,"a":true},"f":1.0,"big":1e16,"tiny":0.00001,"neg":-0.5})");
	const auto keys = v.ordered_keys();
	CHECK(keys.size() == 7u && *keys[0] == "zeta" && *keys[1] == "alpha" && *keys[6] == "neg",
	      "ordered_keys must follow source order");
	const std::string d = json_dumps_python(v);
	CHECK(d == "{\"zeta\": 1, \"alpha\": [1, 2.5, \"x\xC3\xA9\"], \"mid\": {\"b\": null, \"a\": true}, \"f\": 1.0, "
		   "\"big\": 1e+16, \"tiny\": 1e-05, \"neg\": -0.5}",
	      "python dumps mismatch: " + d);
	JsonDumpsOptions c;
	c.compact = true;
	CHECK(json_dumps_python(parse_or_die(R"({"b":[1,{}],"a":"q\"\n"})"), c) == R"({"b":[1,{}],"a":"q\"\n"})",
	      "compact python dumps mismatch");
	JsonDumpsOptions ind;
	ind.indent = 2;
	CHECK(json_dumps_python(parse_or_die(R"({"a":[1,2],"b":{},"c":[]})"), ind) ==
		      "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {},\n  \"c\": []\n}",
	      "indented python dumps mismatch");
	JsonValue built = JsonValue::make_object();
	built["z"] = 1;
	built["a"] = 2;
	CHECK(json_dumps_python(built) == "{\"z\": 1, \"a\": 2}", "operator[] must keep insertion order");
	CHECK(json_stringify(built) == "{\"a\":2,\"z\":1}", "json_stringify keeps sorted key order");
	CHECK(json_dumps_python(JsonValue(0.1)) == "0.1" && json_dumps_python(JsonValue(123456789.0)) == "123456789.0" &&
		      json_dumps_python(JsonValue(1.5e300)) == "1.5e+300" && json_dumps_python(JsonValue(0.0001)) == "0.0001",
	      "python float repr mismatch");
	std::printf("[PASS] json_ordered_keys_and_python_dumps\n");
}

void test_generic_json_grammar()
{
	auto g = std::make_shared<Grammar>();
	std::string err;
	CHECK(build_json_object_grammar(*g, &err) == 0, err);
	const char *good[] = {
		"{}", " {}", "{\"a\":1}", "{\"a\": [1, 2, {\"b\": null}], \"c\": \"x\\\"y\\u00e9\\n\"}",
		"{\n  \"k\": -0.5e+10,\n  \"t\": true,\n  \"f\": false\n}", "{\"u\":\"\xC3\xA9\xE2\x82\xAC\"}",
		"{\"nested\":{\"deep\":[[[]]]}}",
	};
	for (const char *s : good)
		CHECK(full_match(g, s), std::string("generic JSON must accept: ") + s);
	const char *bad[] = {
		"[1]", "{\"a\":}", "{\"a\":1,}", "{\"a\":01}", "{\"a\":1}x", "{a:1}", "{\"a\":tru}", "{\"a\":\"\x01\"}",
		"{\"a\":\"\\x\"}", "{\"a\":1.}", "{\"a\":-}",
	};
	for (const char *s : bad)
		CHECK(!full_match(g, s), std::string("generic JSON must reject: ") + s);
	{
		GrammarMatcher m(g);
		CHECK(m.advance("{\"a\":1") && !m.can_end() && m.can_continue(), "incomplete object is a prefix only");
		CHECK(!m.advance("]") && m.advance("}") && m.can_end() && !m.can_continue(), "close object then done");
	}
	/* Soundness fuzz: anything the grammar accepts must parse as a JSON object. */
	std::mt19937 rng(1234u);
	const std::string alphabet = "{}[]\":,0123456789.-+eEtrufalsn \\u\n";
	for (int iter = 0; iter < 4000; iter++) {
		std::string s = "{";
		const int len = static_cast<int>(rng() % 24u);
		for (int i = 0; i < len; i++)
			s.push_back(alphabet[rng() % alphabet.size()]);
		if (full_match(g, s)) {
			JsonValue v;
			CHECK(json_parse(s, v) == 0 && v.is_object(), "grammar accepted invalid JSON: " + s);
		}
	}
	/* Completeness on generated values. */
	for (int iter = 0; iter < 300; iter++) {
		std::function<JsonValue(int)> gen = [&](int depth) -> JsonValue {
			const unsigned k = rng() % (depth > 3 ? 5u : 7u);
			switch (k) {
			case 0: return JsonValue(static_cast<int64_t>(static_cast<int>(rng() % 20000u) - 10000));
			case 1: return JsonValue(static_cast<double>(rng() % 1000u) / 8.0);
			case 2: return JsonValue(std::string("s") + std::to_string(rng() % 97u) + "\"\\\n\xC3\xA9");
			case 3: return JsonValue(rng() % 2u == 0u);
			case 4: return JsonValue(nullptr);
			case 5: {
				JsonValue a = JsonValue::make_array();
				for (unsigned i = 0; i < rng() % 4u; i++)
					a.push_back(gen(depth + 1));
				return a;
			}
			default: {
				JsonValue o = JsonValue::make_object();
				for (unsigned i = 0; i < rng() % 4u; i++)
					o["k" + std::to_string(i)] = gen(depth + 1);
				return o;
			}
			}
		};
		JsonValue o = JsonValue::make_object();
		o["root"] = gen(0);
		const std::string s1 = json_stringify(o), s2 = json_dumps_python(o);
		CHECK(full_match(g, s1) && full_match(g, s2), "generic JSON must accept generated value: " + s2);
	}
	std::printf("[PASS] generic_json_grammar\n");
}

void test_schema_objects_and_refs()
{
	auto g = schema_grammar(R"({"type":"object","properties":{
		"name":{"type":"string"},
		"age":{"type":"integer","minimum":0,"maximum":150},
		"tags":{"type":"array","items":{"type":"string"},"maxItems":3},
		"kind":{"enum":["a","b",3,null]},
		"ok":{"type":["boolean","null"]}},
		"required":["name"],"additionalProperties":false})");
	CHECK(g != nullptr, "schema must compile");
	for (const char *s : {R"({"name":"x"})", R"({"name": "x", "age": 150})", R"({"name":"x","tags":["a","b","c"]})",
			      R"({"name":"x","kind":3,"ok":null})", R"({"name":"x","age":0,"tags":[],"kind":"b","ok":true})",
			      "{\n \"name\" : \"x\"\n}"})
		CHECK(full_match(g, s), std::string("schema must accept: ") + s);
	for (const char *s : {R"({})", R"({"age":3})", R"({"name":"x","age":151})", R"({"name":"x","age":-1})",
			      R"({"name":"x","extra":1})", R"({"age":3,"name":"x"})", R"({"name":"x","tags":["a","b","c","d"]})",
			      R"({"name":"x","kind":"c"})", R"({"name":1})", R"({"name":"x","age":1.5})", R"({"name":"x",})"})
		CHECK(!full_match(g, s), std::string("schema must reject: ") + s);

	auto rec = schema_grammar(R"({"$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},
		"kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["v"]}},"$ref":"#/$defs/node"})");
	CHECK(rec != nullptr, "recursive $ref schema must compile");
	CHECK(full_match(rec, R"({"v":1,"kids":[{"v":2},{"v":3,"kids":[{"v":4,"kids":[]}]}]})"), "recursive tree accepted");
	CHECK(!full_match(rec, R"({"v":1,"kids":[{"x":2}]})"), "recursive tree rejects bad child");

	auto any = schema_grammar(R"({"anyOf":[{"type":"string","maxLength":2},{"type":"object","properties":{"x":{"const":"y"}},"required":["x"]}]})");
	CHECK(any && full_match(any, R"("ab")") && full_match(any, R"({"x":"y"})") && !full_match(any, R"("abc")") &&
		      !full_match(any, R"({"x":"z"})"),
	      "anyOf alternatives");

	auto all = schema_grammar(R"({"allOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},
		{"properties":{"b":{"type":"boolean"}},"required":["b"]}]})");
	CHECK(all && full_match(all, R"({"a":1,"b":true})") && !full_match(all, R"({"a":1})"), "allOf merges objects");

	auto open_obj = schema_grammar(R"({"type":"object"})");
	CHECK(open_obj && full_match(open_obj, R"({"anything":[1,{"x":null}]})"), "bare object schema allows any keys");
	auto addl = schema_grammar(R"({"type":"object","properties":{"id":{"type":"integer"}},"additionalProperties":{"type":"number"}})");
	CHECK(addl && full_match(addl, R"({"id":1,"x":2.5,"y":3})") && !full_match(addl, R"({"id":1,"x":"s"})"),
	      "additionalProperties schema");
	auto tup = schema_grammar(R"({"type":"array","prefixItems":[{"type":"integer"},{"type":"string"}],"items":false,"minItems":1})");
	CHECK(tup && full_match(tup, "[1]") && full_match(tup, R"([1,"a"])") && !full_match(tup, "[]") &&
		      !full_match(tup, R"([1,"a",2])") && !full_match(tup, R"(["a"])"),
	      "prefixItems tuple");
	auto nul = schema_grammar(R"({"type":"string","nullable":true,"enum":["x"]})");
	CHECK(nul && full_match(nul, R"("x")") && full_match(nul, "null"), "nullable enum");
	std::printf("[PASS] schema_objects_refs_anyof_allof\n");
}

void test_schema_scalars()
{
	struct R { const char *schema; long lo, hi; };
	const R ranges[] = {
		{R"({"type":"integer","minimum":0,"maximum":150})", 0, 150},
		{R"({"type":"integer","minimum":-37,"maximum":1042})", -37, 1042},
		{R"({"type":"integer","exclusiveMinimum":-5,"exclusiveMaximum":-2})", -4, -3},
		{R"({"type":"integer","minimum":7})", 7, 1000000},
		{R"({"type":"integer","maximum":-11})", -1000000, -11},
		{R"({"type":"integer","minimum":999,"maximum":1001})", 999, 1001},
		{R"({"type":"integer","minimum":-1000,"maximum":-1000})", -1000, -1000},
	};
	for (const R &r : ranges) {
		auto g = schema_grammar(r.schema);
		CHECK(g != nullptr, std::string("integer range must compile: ") + r.schema);
		for (long v = -1300; v <= 1300; v++) {
			const bool in = v >= r.lo && v <= r.hi;
			CHECK(full_match(g, std::to_string(v)) == in,
			      std::string(r.schema) + " wrong verdict for " + std::to_string(v));
		}
		CHECK(!full_match(g, "007") && !full_match(g, "-0") && !full_match(g, "1.0"), "no leading zeros / fractions");
	}
	auto unit = schema_grammar(R"({"type":"number","minimum":0,"maximum":1})");
	CHECK(unit != nullptr, "number [0,1] compiles");
	for (const char *s : {"0", "0.5", "0.999", "1", "0.0"})
		CHECK(full_match(unit, s), std::string("number [0,1] accepts ") + s);
	for (const char *s : {"1.5", "2", "-0.1", "-1", "1e-3"})
		CHECK(!full_match(unit, s), std::string("number [0,1] rejects ") + s);
	auto neg = schema_grammar(R"({"type":"number","minimum":-5,"maximum":-2})");
	for (const char *s : {"-5", "-4.5", "-2.0", "-2", "-3.25"})
		CHECK(neg && full_match(neg, s), std::string("number [-5,-2] accepts ") + s);
	for (const char *s : {"-5.5", "-1.9", "-1", "0", "2"})
		CHECK(neg && !full_match(neg, s), std::string("number [-5,-2] rejects ") + s);

	auto str = schema_grammar(R"({"type":"string","minLength":2,"maxLength":3})");
	CHECK(str && full_match(str, R"("ab")") && full_match(str, R"("abc")") && !full_match(str, R"("a")") &&
		      !full_match(str, R"("abcd")") && full_match(str, "\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\"") &&
		      full_match(str, R"("a\nb")") && !full_match(str, "\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80x\""),
	      "string length counts code points / escapes");
	auto minonly = schema_grammar(R"({"type":"string","minLength":1})");
	CHECK(minonly && !full_match(minonly, R"("")") && full_match(minonly, R"("a")") &&
		      full_match(minonly, R"("abc\"def ghi")"),
	      "minLength-only string");
	std::printf("[PASS] schema_scalars_ranges_lengths\n");
}

void test_schema_errors_and_builder_checks()
{
	struct E { const char *schema; int rc; };
	const E cases[] = {
		{R"({"type":"string","pattern":"^a"})", -ENOTSUP},
		{R"({"type":"number","multipleOf":2})", -ENOTSUP},
		{R"({"type":"array","uniqueItems":true})", -ENOTSUP},
		{R"({"type":"number","minimum":0.5})", -ENOTSUP},
		{R"({"type":"number","exclusiveMinimum":0})", -ENOTSUP},
		{R"({"$ref":"#/$defs/missing"})", -EINVAL},
		{R"({"$ref":"https://example.com/s.json"})", -ENOTSUP},
		{R"({"type":"wat"})", -EINVAL},
		{R"({"type":"integer","minimum":5,"maximum":1})", -EINVAL},
		{R"({"type":"array","maxItems":100000})", -ENOTSUP},
		{R"({"type":"object","properties":{"a":false},"required":["a"]})", -EINVAL},
		{R"({"type":"object","properties":{"a":{}},"required":["b"]})", -ENOTSUP},
	};
	for (const E &e : cases) {
		int rc = 0;
		std::string err;
		auto g = schema_grammar(e.schema, &rc, &err);
		CHECK(g == nullptr && rc == e.rc, std::string("schema error code for ") + e.schema + " got " +
							   std::to_string(rc) + " (" + err + ")");
		CHECK(!err.empty(), "schema errors must carry a message");
	}
	/* format / annotations are ignored, not rejected. */
	CHECK(schema_grammar(R"({"type":"string","format":"date-time","title":"t","description":"d","examples":["x"]})") != nullptr,
	      "annotation keywords must be ignored");

	GrammarBuilder b;
	const uint32_t a = b.add_rule();
	b.add_alt(a, {GrammarBuilder::ref(a), b.byte('x')});
	b.add_alt(a, {b.byte('y')});
	Grammar g;
	std::string err;
	CHECK(b.finish(a, g, &err) == -EINVAL && err.find("left-recursive") != std::string::npos,
	      "left recursion must be rejected");
	GrammarBuilder b2;
	const uint32_t n = b2.add_rule();
	b2.add_alt(n, {b2.rep(ByteSet::of('a'), 0u, 3u)});
	const uint32_t r = b2.add_rule();
	b2.add_alt(r, {GrammarBuilder::ref(n), GrammarBuilder::ref(r)});
	b2.add_alt(r, {b2.byte('z')});
	CHECK(b2.finish(r, g, &err) == -EINVAL, "left recursion through nullable prefix must be rejected");
	std::printf("[PASS] schema_errors_and_builder_checks\n");
}

/* ---- Token masks ------------------------------------------------------ */

struct SynthVocab {
	std::vector<std::string> texts;
	std::vector<uint8_t>     excluded;
	int32_t                  eos = -1;
	int32_t                  control = -1;
};

SynthVocab make_vocab(std::mt19937 &rng, size_t n_random)
{
	SynthVocab v;
	for (int c = 0x20; c < 0x7F; c++)
		v.texts.emplace_back(1, static_cast<char>(c));
	for (const char *t : {"\n", "\t", "{\"", "\":", "\",", "\"}", " \"", "\": \"", "\": ", "true", "false", "null",
			      "nul", "tr", "ue", "  ", "\n  ", "    ", "\\n", "\\\"", "\\u00", "0.", "12", "123", "-1", "e+",
			      "},", "}]", "[{", ", ", ": ", "<tool_call>", "</tool_call>", "\n</parameter>\n", "</parameter>",
			      "<parameter=", "<function=", ">\n", "\xC3\xA9", "\xC3", "\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80",
			      "ab", "abc", "name", "\"name", "age", "city", "\"city\": \"", "Paris", " Paris", "get_weather",
			      "\n</", "parameter", "function", "}\n", "\"\n", "\"]", "[\"", "\n\n", "</think>", "<think>"})
		v.texts.emplace_back(t);
	const std::string alpha = " abcdefghijklmnopqrstuvwxyz0123456789{}[]\":,.-\\\n<>/=_";
	for (size_t i = 0; i < n_random; i++) {
		const size_t len = 1u + rng() % 8u;
		std::string s;
		for (size_t k = 0; k < len; k++)
			s.push_back(alpha[rng() % alpha.size()]);
		v.texts.push_back(std::move(s));
	}
	v.texts.push_back("");                 /* empty-text token: never allowed */
	v.eos = static_cast<int32_t>(v.texts.size());
	v.texts.push_back("<|im_end|>");
	v.control = static_cast<int32_t>(v.texts.size());
	v.texts.push_back("<|im_start|>");
	v.excluded.assign(v.texts.size(), 0u);
	v.excluded[static_cast<size_t>(v.control)] = 1u;
	return v;
}

/* Random walk comparing GrammarConstraint masks with brute-force acceptance. */
void walk_and_compare(const char *label, const std::shared_ptr<const Grammar> &g, const SynthVocab &v,
		      const std::shared_ptr<const TokenTrie> &trie, uint32_t seed, int steps, bool expect_json)
{
	std::mt19937 rng(seed);
	GrammarConstraint gc(g, trie);
	GrammarMatcher ref(g);
	std::string text;
	const uint32_t V = static_cast<uint32_t>(v.texts.size());
	std::vector<float> logits(V);
	bool ended = false;
	for (int step = 0; step < steps; step++) {
		std::fill(logits.begin(), logits.end(), 0.0f);
		gc.mask_logits(logits.data(), V);
		std::vector<int32_t> allowed;
		for (uint32_t id = 0; id < V; id++) {
			bool brute;
			if (static_cast<int32_t>(id) == v.eos)
				brute = ref.can_end();
			else
				brute = v.excluded[id] == 0u && !v.texts[id].empty() && ref.accepts_prefix(v.texts[id]);
			const bool got = std::isfinite(logits[id]);
			CHECK(brute == got, std::string(label) + ": mask mismatch at step " + std::to_string(step) +
						    " token '" + v.texts[id] + "' brute=" + std::to_string(brute) +
						    " after: " + text);
			if (got)
				allowed.push_back(static_cast<int32_t>(id));
		}
		CHECK(!allowed.empty(), std::string(label) + ": no token allowed after: " + text);
		const bool can_end = std::find(allowed.begin(), allowed.end(), v.eos) != allowed.end();
		int32_t pick;
		if (can_end && (allowed.size() == 1u || rng() % 4u == 0u))
			pick = v.eos;
		else {
			do
				pick = allowed[rng() % allowed.size()];
			while (pick == v.eos);
		}
		CHECK(gc.accept_token(pick), std::string(label) + ": constraint rejected an allowed token");
		if (pick == v.eos) {
			ended = true;
			break;
		}
		CHECK(ref.advance(v.texts[static_cast<size_t>(pick)]), std::string(label) + ": reference rejected token");
		text += v.texts[static_cast<size_t>(pick)];
	}
	if (ended && expect_json) {
		JsonValue out;
		CHECK(json_parse(text, out) == 0, std::string(label) + ": finished output is not JSON: " + text);
	}
}

void test_token_masks_vs_bruteforce()
{
	std::mt19937 rng(99u);
	SynthVocab v = make_vocab(rng, 2500u);
	auto trie = TokenTrie::build(v.texts, v.excluded, {v.eos});
	CHECK(trie->is_eos(v.eos) && !trie->is_included(v.eos) && !trie->is_included(v.control), "trie exclusions");

	auto obj = std::make_shared<Grammar>();
	std::string err;
	CHECK(build_json_object_grammar(*obj, &err) == 0, err);
	auto sch = schema_grammar(R"({"type":"object","properties":{
		"name":{"type":"string","maxLength":6},"city":{"type":"string"},
		"n":{"type":"integer","minimum":-20,"maximum":300},"tags":{"type":"array","items":{"enum":["ab","abc","Paris"]},"maxItems":3},
		"x":{"type":"number"}},"required":["name","city"]})");
	CHECK(sch != nullptr, "walk schema compiles");

	std::vector<ToolFunction> tools;
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
		"properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1,"maximum":14},"metric":{"type":"boolean"}},
		"required":["city"]}}},{"type":"function","function":{"name":"noop"}}])"), tools, &err) == 0, err);
	auto xml = std::make_shared<Grammar>();
	auto hermes = std::make_shared<Grammar>();
	ToolGrammarSpec spec;
	spec.tools = &tools;
	spec.choice.mode = ToolChoiceMode::Required;
	spec.fmt = ToolCallFormat::QwenXml;
	CHECK(build_tool_call_grammar(spec, *xml, &err) == 0, err);
	spec.fmt = ToolCallFormat::Hermes;
	CHECK(build_tool_call_grammar(spec, *hermes, &err) == 0, err);

	for (uint32_t seed = 1; seed <= 12; seed++) {
		walk_and_compare("json_object", obj, v, trie, seed, 40, true);
		walk_and_compare("schema", sch, v, trie, 100u + seed, 40, true);
		walk_and_compare("tool_xml", xml, v, trie, 200u + seed, 40, false);
		walk_and_compare("tool_hermes", hermes, v, trie, 300u + seed, 40, false);
	}
	std::printf("[PASS] token_masks_match_bruteforce\n");
}

void test_grammar_constraint_behavior()
{
	std::mt19937 rng(7u);
	SynthVocab v = make_vocab(rng, 200u);
	auto trie = TokenTrie::build(v.texts, v.excluded, {v.eos});
	const uint32_t V = static_cast<uint32_t>(v.texts.size());
	auto tok = [&](const std::string &t) {
		for (uint32_t i = 0; i < V; i++)
			if (v.texts[i] == t)
				return static_cast<int32_t>(i);
		return -1;
	};
	auto g = schema_grammar(R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})");
	CHECK(g != nullptr, "bool schema compiles");

	/* Inactive until "</think>": no masking, then constrained with the remainder fed. */
	GrammarConstraintOptions o;
	o.activate_after = "</think>";
	GrammarConstraint gc(g, trie, o);
	std::vector<float> logits(V + 5u, 1.0f); /* padded logits row */
	gc.mask_logits(logits.data(), V + 5u);
	CHECK(std::all_of(logits.begin(), logits.end(), [](float x) { return x == 1.0f; }), "inactive constraint must not mask");
	CHECK(gc.accept_token(tok("abc")), "inactive accepts any token");
	const std::string trig = "</think>";
	for (size_t i = 0; i < trig.size(); i++) {
		CHECK(!gc.active(), "partial trigger keeps the constraint inactive");
		CHECK(gc.accept_token(tok(std::string(1, trig[i]))), "inactive accepts trigger bytes");
	}
	CHECK(gc.active(), "constraint activates after a trigger split across tokens");
	gc.mask_logits(logits.data(), V + 5u);
	CHECK(std::isfinite(logits[static_cast<size_t>(tok("{"))]) && std::isfinite(logits[static_cast<size_t>(tok(" "))]) &&
		      !std::isfinite(logits[static_cast<size_t>(tok("a"))]) && !std::isfinite(logits[static_cast<size_t>(v.eos)]) &&
		      !std::isfinite(logits[V + 2u]) && !std::isfinite(logits[static_cast<size_t>(v.control)]),
	      "active mask: JSON start allowed, letters/EOS/padding/control blocked");
	for (const char *t : {"{\"", "o", "k", "\":", "true", "}"}) {
		std::fill(logits.begin(), logits.end(), 0.5f);
		gc.mask_logits(logits.data(), V + 5u);
		CHECK(std::isfinite(logits[static_cast<size_t>(tok(t))]), std::string("expected allowed token ") + t);
		CHECK(gc.accept_token(tok(t)), std::string("accept ") + t);
	}
	std::fill(logits.begin(), logits.end(), 0.5f);
	gc.mask_logits(logits.data(), V + 5u);
	size_t n_allowed = 0;
	for (uint32_t i = 0; i < V; i++)
		n_allowed += std::isfinite(logits[i]) ? 1u : 0u;
	CHECK(n_allowed == 1u && logits[static_cast<size_t>(v.eos)] == 0.5f && gc.can_end(),
	      "complete JSON: only EOS remains, with its original logit");
	CHECK(gc.accept_token(v.eos) && !gc.failed(), "EOS accepted at the end");

	/* Remainder after the trigger inside one token is consumed by the grammar. */
	GrammarConstraint gc2(g, trie, o);
	CHECK(gc2.accept_token(tok("</think>")) && gc2.active(), "single-token trigger");
	CHECK(gc2.accept_token(tok("\n\n")) && gc2.accept_token(tok("{\"")), "leading whitespace then JSON");

	/* Dead grammar state: vocabulary cannot spell the continuation -> EOS only, failed(). */
	SynthVocab tiny;
	tiny.texts = {"a", "<eos>"};
	tiny.excluded = {0u, 0u};
	auto trie2 = TokenTrie::build(tiny.texts, tiny.excluded, {1});
	GrammarConstraint gc3(g, trie2);
	std::vector<float> l2(2, 0.0f);
	gc3.mask_logits(l2.data(), 2u);
	CHECK(!std::isfinite(l2[0]) && std::isfinite(l2[1]) && gc3.failed(), "dead state allows only EOS");
	std::printf("[PASS] grammar_constraint_behavior\n");
}

void test_greedy_generation_terminates()
{
	std::mt19937 rng(4242u);
	SynthVocab v = make_vocab(rng, 3000u);
	auto trie = TokenTrie::build(v.texts, v.excluded, {v.eos});
	auto g = schema_grammar(R"({"type":"object","properties":{"color":{"enum":["red","green","blue"]},
		"n":{"type":"integer","minimum":1,"maximum":12},"on":{"type":"boolean"},"tag":{"const":"x"}},
		"required":["color","n","on","tag"]})");
	CHECK(g != nullptr, "bounded schema compiles");
	const uint32_t V = static_cast<uint32_t>(v.texts.size());
	std::uniform_real_distribution<float> d(-4.0f, 4.0f);
	for (int run = 0; run < 20; run++) {
		GrammarConstraint gc(g, trie);
		std::string out;
		bool done = false;
		std::vector<float> logits(V);
		for (int step = 0; step < 400 && !done; step++) {
			for (float &x : logits)
				x = d(rng);
			gc.mask_logits(logits.data(), V);
			const int32_t best = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
			CHECK(std::isfinite(logits[static_cast<size_t>(best)]) && gc.accept_token(best), "greedy pick allowed");
			if (best == v.eos)
				done = true;
			else
				out += v.texts[static_cast<size_t>(best)];
		}
		/* Whitespace gaps are bounded, so the bounded schema must finish. */
		CHECK(done, "constrained greedy decode must terminate: " + out);
		JsonValue j;
		CHECK(json_parse(out, j) == 0 && j.is_object(), "output must be JSON: " + out);
		const JsonValue *c = j.find("color");
		const JsonValue *n = j.find("n");
		CHECK(c && c->is_string() && (c->as_string() == "red" || c->as_string() == "green" || c->as_string() == "blue") &&
			      n && n->is_int() && n->as_int() >= 1 && n->as_int() <= 12 && j.find("on")->is_bool() &&
			      j.find("tag")->as_string() == "x",
		      "output must satisfy the schema: " + out);
	}
	std::printf("[PASS] constrained_greedy_generation_terminates\n");
}

/* ---- Tool calling ----------------------------------------------------- */

void test_tool_validation()
{
	std::vector<ToolFunction> tools;
	std::string err;
	CHECK(parse_tools(parse_or_die("{}"), tools, &err) == -EINVAL, "tools must be an array");
	CHECK(parse_tools(parse_or_die(R"([{"type":"retrieval"}])"), tools, &err) == -EINVAL, "type must be function");
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"bad name"}}])"), tools, &err) == -EINVAL,
	      "invalid name");
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"a"}}])"),
			  tools, &err) == -EINVAL && err.find("duplicate") != std::string::npos,
	      "duplicate names");
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"a","parameters":[]}}])"), tools, &err) == -EINVAL,
	      "parameters must be an object");
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"get-x_1","description":"d","parameters":{"type":"object"}}}])"),
			  tools, &err) == 0 && tools.size() == 1u && tools[0].has_parameters,
	      "valid tool");
	ToolChoice tc;
	CHECK(parse_tool_choice(nullptr, tools, tc, &err) == 0 && tc.mode == ToolChoiceMode::Auto, "default auto with tools");
	std::vector<ToolFunction> none;
	CHECK(parse_tool_choice(nullptr, none, tc, &err) == 0 && tc.mode == ToolChoiceMode::None, "default none without tools");
	JsonValue req("required");
	CHECK(parse_tool_choice(&req, none, tc, &err) == -EINVAL, "required without tools");
	CHECK(parse_tool_choice(&req, tools, tc, &err) == 0 && tc.mode == ToolChoiceMode::Required, "required");
	JsonValue bogus("sometimes");
	CHECK(parse_tool_choice(&bogus, tools, tc, &err) == -EINVAL, "bad tool_choice string");
	JsonValue fn = parse_or_die(R"({"type":"function","function":{"name":"get-x_1"}})");
	CHECK(parse_tool_choice(&fn, tools, tc, &err) == 0 && tc.mode == ToolChoiceMode::Function && tc.name == "get-x_1",
	      "named function");
	JsonValue unk = parse_or_die(R"({"type":"function","function":{"name":"nope"}})");
	CHECK(parse_tool_choice(&unk, tools, tc, &err) == -EINVAL, "unknown function");
	std::vector<ChatToolCall> calls;
	CHECK(parse_message_tool_calls(parse_or_die(R"([{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},
		{"type":"function","function":{"name":"g","arguments":{"b":2}}}])"), calls, &err) == 0 && calls.size() == 2u &&
		      calls[0].arguments == "{\"a\":1}" && calls[1].arguments == "{\"b\":2}",
	      "message tool_calls parse");
	CHECK(parse_message_tool_calls(parse_or_die(R"([{"function":{"arguments":"{}"}}])"), calls, &err) == -EINVAL,
	      "tool call without name");
	std::printf("[PASS] tool_validation\n");
}

struct ParseOut {
	std::string content;
	std::vector<ParsedToolCall> calls;
};

ParseOut run_parser(ToolCallFormat fmt, const std::vector<ToolFunction> *tools, const std::string &text, size_t chunk)
{
	ToolCallStreamParser p(fmt, tools);
	ParseOut o;
	for (size_t i = 0; i < text.size(); i += chunk)
		p.feed(std::string_view(text).substr(i, chunk), o.content, o.calls);
	p.finish(o.content, o.calls);
	return o;
}

void test_tool_output_parsing()
{
	std::vector<ToolFunction> tools;
	std::string err;
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
		"properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},
		"opts":{"type":"object"},"ratio":{"type":"number"},"maybe":{"type":["string","null"]}}}}}])"), tools, &err) == 0, err);

	const std::string hermes =
		"Sure.<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call>\n"
		"<tool_call>\n{\"name\":\"noop\",\"arguments\":{}}\n</tool_call>";
	for (size_t chunk : {1u, 3u, 7u, 1000u}) {
		ParseOut o = run_parser(ToolCallFormat::Hermes, &tools, hermes, chunk);
		CHECK(o.content == "Sure." && o.calls.size() == 2u && o.calls[0].name == "get_weather" &&
			      o.calls[0].arguments == "{\"city\":\"Paris\",\"days\":2}" && o.calls[1].name == "noop" &&
			      o.calls[1].arguments == "{}",
		      "hermes parse (chunk " + std::to_string(chunk) + "): content='" + o.content + "'");
	}
	ParseOut bad = run_parser(ToolCallFormat::Hermes, &tools, "a<tool_call>\nnot json\n</tool_call>b", 2u);
	CHECK(bad.calls.empty() && bad.content == "a<tool_call>\nnot json\n</tool_call>b", "malformed block stays content");
	ParseOut unclosed = run_parser(ToolCallFormat::Hermes, &tools,
				       "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}", 5u);
	CHECK(unclosed.calls.size() == 1u && unclosed.content.empty(), "unclosed but complete call at EOS");
	{
		ToolCallStreamParser p(ToolCallFormat::Hermes, &tools);
		std::string c;
		std::vector<ParsedToolCall> calls;
		p.feed("abc<tool_", c, calls);
		CHECK(c == "abc", "partial tag held back");
		p.feed("x", c, calls);
		CHECK(c == "abc<tool_x" && calls.empty(), "non-tag released");
	}

	const std::string xml =
		"Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew\nYork\n</parameter>\n"
		"<parameter=days>\n3\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n<parameter=opts>\n{\"unit\": \"C\"}\n"
		"</parameter>\n<parameter=ratio>\n0.5\n</parameter>\n<parameter=maybe>\nnull\n</parameter>\n</function>\n</tool_call>";
	for (size_t chunk : {1u, 4u, 1000u}) {
		ParseOut o = run_parser(ToolCallFormat::QwenXml, &tools, xml, chunk);
		CHECK(o.calls.size() == 1u && o.calls[0].name == "get_weather" &&
			      o.calls[0].arguments ==
				      "{\"city\":\"New\\nYork\",\"days\":3,\"metric\":true,\"opts\":{\"unit\":\"C\"},\"ratio\":0.5,\"maybe\":null}" &&
			      o.content == "Checking.\n\n",
		      "qwen xml parse: " + (o.calls.empty() ? std::string("<none>") : o.calls[0].arguments) + " content='" + o.content + "'");
	}
	ParseOut bare = run_parser(ToolCallFormat::QwenXml, &tools,
				   "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>", 3u);
	CHECK(bare.calls.size() == 1u && bare.calls[0].arguments == "{\"city\":\"Rome\"}" && bare.content.empty(),
	      "bare <function=> block and stray wrapper: content='" + bare.content + "'");
	ParseOut two = run_parser(ToolCallFormat::QwenXml, &tools,
				  "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n",
				  2u);
	CHECK(two.calls.size() == 2u && two.calls[1].arguments == "{\"x\":\"1\"}" && two.content.empty(),
	      "two xml calls, unknown tool params stay strings, trailing whitespace dropped");

	ParseOut l1 = run_parser(ToolCallFormat::Llama3Json, &tools,
				 " {\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}", 4u);
	CHECK(l1.calls.size() == 1u && l1.calls[0].arguments == "{\"city\":\"Paris\"}", "llama3 json call");
	ParseOut l2 = run_parser(ToolCallFormat::Llama3Json, &tools,
				 "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {}}", 1u);
	CHECK(l2.calls.size() == 1u, "llama3 python_tag call");
	ParseOut l3 = run_parser(ToolCallFormat::Llama3Json, &tools, "Hello {there}", 2u);
	CHECK(l3.calls.empty() && l3.content == "Hello {there}", "llama3 plain content");
	ParseOut l4 = run_parser(ToolCallFormat::Llama3Json, &tools, "{not a call}", 2u);
	CHECK(l4.calls.empty() && l4.content == "{not a call}", "llama3 json-looking content");

	const std::string id1 = make_tool_call_id(), id2 = make_tool_call_id();
	CHECK(id1.size() == 29u && id1.rfind("call_", 0) == 0 && id1 != id2, "tool call ids");
	std::printf("[PASS] tool_output_parsing\n");
}

void test_tool_grammars()
{
	std::vector<ToolFunction> tools;
	std::string err;
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
		"properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1,"maximum":14},
		"unit":{"enum":["C","F"]},"metric":{"type":"boolean"},"opts":{"type":"object","properties":{"x":{"type":"integer"}}}},
		"required":["city"]}}},{"type":"function","function":{"name":"noop"}}])"), tools, &err) == 0, err);
	ToolGrammarSpec spec;
	spec.tools = &tools;
	spec.choice.mode = ToolChoiceMode::Required;
	auto build = [&](ToolCallFormat fmt) {
		auto g = std::make_shared<Grammar>();
		spec.fmt = fmt;
		std::string e;
		return build_tool_call_grammar(spec, *g, &e) == 0 ? g : nullptr;
	};
	auto h = build(ToolCallFormat::Hermes);
	CHECK(h != nullptr, "hermes grammar");
	const std::string hc = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>";
	CHECK(full_match(h, hc) && full_match(h, "\n\n" + hc) && full_match(h, hc + "\n" + hc) &&
		      full_match(h, "<tool_call>\n{\"name\": \"noop\", \"arguments\": {\"any\": [1]}}\n</tool_call>"),
	      "hermes grammar accepts calls");
	CHECK(!full_match(h, "<tool_call>\n{\"name\": \"other\", \"arguments\": {}}\n</tool_call>") &&
		      !full_match(h, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"days\": 3}}\n</tool_call>") &&
		      !full_match(h, "hello") && !full_match(h, hc + " trailing"),
	      "hermes grammar rejects bad calls");
	spec.parallel = false;
	auto h1 = build(ToolCallFormat::Hermes);
	CHECK(h1 && !full_match(h1, hc + "\n" + hc), "parallel_tool_calls=false allows one call");
	spec.parallel = true;
	spec.choice.mode = ToolChoiceMode::Function;
	spec.choice.name = "noop";
	auto hn = build(ToolCallFormat::Hermes);
	CHECK(hn && !full_match(hn, hc) && full_match(hn, "<tool_call>\n{\"name\": \"noop\", \"arguments\": {}}\n</tool_call>"),
	      "named function choice restricts the call");
	spec.choice.mode = ToolChoiceMode::Required;

	auto x = build(ToolCallFormat::QwenXml);
	CHECK(x != nullptr, "qwen xml grammar");
	const std::string xc = "<tool_call>\n<function=get_weather>\n<parameter=city>\nNew\nYork <b>\n</parameter>\n"
			       "<parameter=days>\n14\n</parameter>\n<parameter=unit>\nF\n</parameter>\n<parameter=metric>\nTrue\n"
			       "</parameter>\n<parameter=opts>\n{\"x\": 1}\n</parameter>\n</function>\n</tool_call>";
	CHECK(full_match(x, xc), "xml grammar accepts typed params");
	CHECK(full_match(x, "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"),
	      "optional params may be omitted");
	CHECK(!full_match(x, "<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>") &&
		      !full_match(x, "<tool_call>\n<function=get_weather>\n<parameter=city>\nR\n</parameter>\n<parameter=days>\n15\n</parameter>\n</function>\n</tool_call>") &&
		      !full_match(x, "<tool_call>\n<function=get_weather>\n<parameter=city>\nR\n</parameter>\n<parameter=unit>\nK\n</parameter>\n</function>\n</tool_call>"),
	      "xml grammar enforces required/range/enum");
	CHECK(full_match(x, "<tool_call>\n<function=noop>\n<parameter=free_form>\nanything\nat all\n</parameter>\n</function>\n</tool_call>"),
	      "schema-less function accepts free parameters");

	auto l = build(ToolCallFormat::Llama3Json);
	CHECK(l && full_match(l, "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}") &&
		      !full_match(l, "{\"name\": \"get_weather\", \"parameters\": {}}"),
	      "llama3 grammar");

	spec.choice.mode = ToolChoiceMode::Auto;
	spec.allow_json_content = true;
	JsonValue content_schema = parse_or_die(R"({"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]})");
	spec.content_schema = &content_schema;
	auto mixed = build(ToolCallFormat::Hermes);
	CHECK(mixed && full_match(mixed, hc) && full_match(mixed, "{\"answer\": \"42\"}") && !full_match(mixed, "{\"x\": 1}"),
	      "auto + response_format allows a tool call or schema JSON");

	std::vector<ToolFunction> badtools;
	CHECK(parse_tools(parse_or_die(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"string","pattern":"x"}}}}}])"),
			  badtools, &err) == 0, err);
	ToolGrammarSpec bs;
	bs.tools = &badtools;
	bs.fmt = ToolCallFormat::Hermes;
	bs.choice.mode = ToolChoiceMode::Required;
	Grammar gg;
	CHECK(build_tool_call_grammar(bs, gg, &err) == -ENOTSUP && err.find("tool 'f'") != std::string::npos,
	      "unsupported parameter schema is reported per tool: " + err);
	std::printf("[PASS] tool_call_grammars\n");
}

/* ---- Chat templates ---------------------------------------------------- */

#include "test_engine_grammar_golden.inc"

std::string join_segments(const std::vector<ChatSegment> &segs)
{
	std::string s;
	for (const ChatSegment &c : segs)
		s += c.text;
	return s;
}

void test_tool_chat_templates()
{
	const JsonValue tools = parse_or_die(R"([{"type":"function","function":{"name":"get_weather","description":"Get the weather",
		"parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"},"days":{"type":"integer"}},
		"required":["city"]}}}])");
	const std::string a1 = "{\"city\": \"Paris\", \"days\": 2, \"metric\": true, \"opts\": {\"unit\": \"C\"}}";
	auto msg = [](const char *role, std::string content) {
		ChatMessage m;
		m.role = role;
		m.content = std::move(content);
		return m;
	};
	std::vector<ChatMessage> s1 = {msg("system", "You are helpful."), msg("user", "Weather in Paris?"),
				       msg("assistant", ""), msg("tool", "{\"temp\": 20}")};
	s1[2].tool_calls.push_back(ChatToolCall{"call_1", "get_weather", a1});
	std::vector<ChatMessage> s2 = {msg("user", "Compare Paris and Rome."), msg("assistant", "Let me check."),
				       msg("tool", "sunny"), msg("tool", "rain")};
	s2[1].tool_calls.push_back(ChatToolCall{"call_1", "get_weather", "{\"city\": \"Paris\"}"});
	s2[1].tool_calls.push_back(ChatToolCall{"call_2", "get_weather", "{\"city\": \"Rome\"}"});

	Tokenizer qwen; /* Qwen templates need no vocabulary for rendering */
	size_t sys = 0;
	auto r1 = qwen.render_messages(ArchKind::Qwen3, s1, true, false, &tools, &sys);
	CHECK(join_segments(r1) == kGoldenQwen3A, "qwen3 hermes template (system + tool call + response):\n" + join_segments(r1));
	CHECK(sys > 0u && join_segments(std::vector<ChatSegment>(r1.begin(), r1.begin() + static_cast<ptrdiff_t>(sys))).find("</tools>") != std::string::npos,
	      "system prefix covers the tools block");
	bool tool_json_untrusted = false;
	for (const ChatSegment &c : r1)
		if (c.text.find("\"get_weather\", \"description\"") != std::string::npos)
			tool_json_untrusted = !c.special;
	CHECK(tool_json_untrusted, "client tool schemas must be encoded without special-token parsing");
	auto r2 = qwen.render_messages(ArchKind::Qwen3, s2, true, true, &tools);
	CHECK(join_segments(r2) == kGoldenQwen3B, "qwen3 hermes template (parallel calls):\n" + join_segments(r2));
	auto r3 = qwen.render_messages(ArchKind::Qwen35, s1, true, false, &tools);
	CHECK(join_segments(r3) == kGoldenQwen35A, "qwen3.5 xml template:\n" + join_segments(r3));
	auto r4 = qwen.render_messages(ArchKind::Qwen35Moe, s2, false, true, &tools);
	CHECK(join_segments(r4) == kGoldenQwen35B, "qwen3.5 xml template (parallel calls):\n" + join_segments(r4));

	/* Llama 3.x needs header tokens in the vocabulary. */
	const fs::path dir = fs::temp_directory_path() / ("cinder_grammar_tok_" + std::to_string(getpid()));
	fs::create_directories(dir);
	{
		JsonValue vocab = JsonValue::make_object();
		for (int i = 0; i < 26; i++)
			vocab[std::string(1, static_cast<char>('a' + i))] = static_cast<int64_t>(i);
		JsonValue added = JsonValue::make_array();
		int64_t id = 26;
		for (const char *t : {"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"}) {
			JsonValue a = JsonValue::make_object();
			a["id"] = id++;
			a["content"] = t;
			a["special"] = true;
			added.push_back(std::move(a));
		}
		JsonValue m = JsonValue::make_object();
		m["type"] = "BPE";
		m["vocab"] = std::move(vocab);
		m["merges"] = JsonValue::make_array();
		JsonValue tj = JsonValue::make_object();
		tj["model"] = std::move(m);
		tj["added_tokens"] = std::move(added);
		std::ofstream(dir / "tokenizer.json") << json_stringify(tj);
	}
	Tokenizer llama;
	std::string err;
	CHECK(llama.load_from_hf_json(dir.string(), &err) == 0, err);
	fs::remove_all(dir);
	CHECK(llama.has_llama3_chat_tokens() && llama.is_control_token(29) && !llama.is_control_token(0),
	      "llama3 vocabulary detection / control tokens");
	auto r5 = llama.render_messages(ArchKind::Llama, s1, true, false, &tools);
	CHECK(join_segments(r5) == kGoldenLlama31, "llama 3.1 json template:\n" + join_segments(r5));

	/* Without tools, rendering keeps the existing plain chat format. */
	std::vector<ChatMessage> plain = {msg("system", "S"), msg("user", "U")};
	CHECK(join_segments(qwen.render_messages(ArchKind::Qwen3, plain, true, true)) ==
		      "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n",
	      "plain qwen chat unchanged");
	std::printf("[PASS] tool_chat_templates_match_upstream\n");
}

/* ---- Mask latency ------------------------------------------------------ */

double bench_masks(const char *label, const std::shared_ptr<const TokenTrie> &trie, const std::shared_ptr<const Grammar> &g,
		   const std::vector<std::string> &texts, uint32_t seed, int steps)
{
	std::mt19937 rng(seed);
	GrammarConstraint gc(g, trie);
	const uint32_t V = trie->vocab_size();
	std::vector<float> logits(V);
	std::uniform_real_distribution<float> d(-3.0f, 3.0f);
	double total_us = 0.0, max_us = 0.0;
	int n = 0;
	std::string out;
	for (int step = 0; step < steps; step++) {
		for (float &x : logits)
			x = d(rng);
		const auto t0 = std::chrono::steady_clock::now();
		gc.mask_logits(logits.data(), V);
		const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
		total_us += us;
		max_us = std::max(max_us, us);
		n++;
		/* Sample among allowed tokens with a mild preference for longer strings to stay realistic. */
		std::vector<int32_t> allowed;
		for (uint32_t i = 0; i < V; i++)
			if (std::isfinite(logits[i]))
				allowed.push_back(static_cast<int32_t>(i));
		if (allowed.empty())
			break;
		const int32_t pick = allowed[rng() % allowed.size()];
		if (!gc.accept_token(pick) || trie->is_eos(pick))
			break;
		out += texts[static_cast<size_t>(pick)];
	}
	std::printf("  [bench] %-28s vocab=%u trie_nodes=%zu steps=%d mask avg=%.1fus max=%.1fus\n", label, V,
		    trie->node_count(), n, n ? total_us / n : 0.0, max_us);
	return n ? total_us / n : 0.0;
}

void test_mask_latency_bench()
{
	std::mt19937 rng(2026u);
	std::vector<std::string> texts;
	texts.reserve(151700u);
	for (int c = 0; c < 256; c++)
		texts.emplace_back(1, static_cast<char>(c));
	const std::string letters = "etaoinshrdlcumwfgypbvkjxqz";
	auto word = [&](size_t len) {
		std::string w;
		for (size_t i = 0; i < len; i++)
			w.push_back(letters[std::min<size_t>(letters.size() - 1u, static_cast<size_t>(std::abs(std::normal_distribution<double>(0.0, 7.0)(rng))))]);
		return w;
	};
	const char *punct[] = {"{\"", "\":", "\",", "\"}", " \"", "\": \"", ",\n", "\n", "  ", "    ", "(", ")", ".", ", ",
			       "\"", "\\n", "::", "->", "</", "/>", "=\"", "}\n", "]\n", ");\n"};
	while (texts.size() < 151600u) {
		const unsigned k = rng() % 10u;
		if (k < 4u)
			texts.push_back(" " + word(2u + rng() % 9u));
		else if (k < 7u)
			texts.push_back(word(1u + rng() % 9u));
		else if (k < 8u)
			texts.push_back(std::string(punct[rng() % (sizeof(punct) / sizeof(punct[0]))]) + word(rng() % 3u));
		else if (k < 9u)
			texts.push_back(std::to_string(rng() % 1000u));
		else
			texts.push_back("\xE4\xB8" + std::string(1, static_cast<char>(0x80 + rng() % 64u)));
	}
	const int32_t eos = static_cast<int32_t>(texts.size());
	texts.push_back("<|im_end|>");
	std::vector<uint8_t> excluded(texts.size(), 0u);
	const auto t0 = std::chrono::steady_clock::now();
	auto trie = TokenTrie::build(texts, excluded, {eos});
	std::printf("  [bench] synthetic trie build %.1f ms\n",
		    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
	auto obj = std::make_shared<Grammar>();
	std::string err;
	CHECK(build_json_object_grammar(*obj, &err) == 0, err);
	auto sch = schema_grammar(R"({"type":"object","properties":{"summary":{"type":"string"},"score":{"type":"integer","minimum":0,"maximum":100},
		"labels":{"type":"array","items":{"type":"string"}}},"required":["summary","score","labels"]})");
	CHECK(sch != nullptr, "bench schema");
	bench_masks("synthetic json_object", trie, obj, texts, 1u, 200);
	bench_masks("synthetic json_schema", trie, sch, texts, 2u, 200);

	if (const char *dir = std::getenv("CINDER_GRAMMAR_BENCH_TOKENIZER")) {
		Tokenizer tok;
		if (tok.load_from_hf_json(dir, &err) != 0) {
			std::printf("  [bench] could not load %s: %s\n", dir, err.c_str());
		} else {
			const auto t1 = std::chrono::steady_clock::now();
			auto real = TokenTrie::build(tok);
			std::printf("  [bench] real tokenizer trie build %.1f ms\n",
				    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
			std::vector<std::string> rt(tok.vocab_size());
			for (uint32_t i = 0; i < tok.vocab_size(); i++)
				rt[i] = tok.decode_token(static_cast<int32_t>(i));
			bench_masks("real json_object", real, obj, rt, 3u, 300);
			bench_masks("real json_schema", real, sch, rt, 4u, 300);
		}
	}
	std::printf("[PASS] mask_latency_bench\n");
}

} /* namespace */

int main()
{
	test_json_ordered_and_dumps();
	test_generic_json_grammar();
	test_schema_objects_and_refs();
	test_schema_scalars();
	test_schema_errors_and_builder_checks();
	test_token_masks_vs_bruteforce();
	test_grammar_constraint_behavior();
	test_greedy_generation_terminates();
	test_tool_validation();
	test_tool_output_parsing();
	test_tool_grammars();
	test_tool_chat_templates();
	test_mask_latency_bench();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_grammar: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_grammar: ALL TESTS PASSED\n");
	return 0;
}
