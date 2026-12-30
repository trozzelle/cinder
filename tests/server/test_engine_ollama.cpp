/*
 * Cinder Workstream 1: tests/test_engine_ollama.cpp
 *
 * Ollama-compatible API (engine/server_ollama.{h,cpp}):
 *   - pure unit tests of the request parsers and the response formatters
 *   - live loopback tests over CinderServer on a scripted tiny Qwen3 (--cpu-only friendly) for /api/version,
 *     /api/tags, /api/ps, /api/show, /api/chat, /api/generate, /api/embed and /api/embeddings: NDJSON streaming
 *     versus non-streaming parity, tool calls, format json / JSON Schema, think and thinking budgets, error
 *     envelopes, --api-key, the loopback Host check and request-size limits.
 */
#include "base/json.h"
#include "runtime/scheduler/scheduler.h"
#include "harness/scripted_qwen3_synth.h"
#include "server/server.h"
#include "server/routes/server_ollama.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using scripted_synth::create_scripted_qwen3_dir;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

bool near(double a, double b)
{
	return std::fabs(a - b) < 1e-6;
}

JsonValue parse_json(const std::string &s)
{
	JsonValue j;
	if (json_parse(s, j) != 0)
		return JsonValue(nullptr);
	return j;
}

bool str_is(const JsonValue *v, const char *s)
{
	return v && v->is_string() && v->as_string() == s;
}

int64_t int_or(const JsonValue *v, int64_t def = -1)
{
	return (v && v->is_number()) ? v->as_int(def) : def;
}

bool has(const std::string &hay, const char *needle)
{
	return hay.find(needle) != std::string::npos;
}

/* ---- pure translation ---- */

void test_ollama_parse_chat()
{
	const JsonValue j = parse_json(R"({
		"model":"m",
		"messages":[
			{"role":"system","content":"s"},
			{"role":"user","content":"u"},
			{"role":"assistant","content":"","thinking":"hmm","tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]},
			{"role":"tool","content":"r","tool_name":"f"}],
		"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
		"format":{"type":"object","properties":{"x":{"type":"string"}}},
		"think":"high",
		"options":{"temperature":0.5,"top_k":10,"top_p":0.9,"min_p":0.05,"typical_p":0.8,"repeat_penalty":1.1,
			"repeat_last_n":32,"presence_penalty":0.2,"frequency_penalty":0.3,"num_predict":42,"seed":7,
			"stop":["a","b"],"xtc_probability":0.5,"xtc_threshold":0.2,"dry_multiplier":0.8,"dry_base":2,
			"dry_allowed_length":3,"dry_penalty_last_n":128,"dry_sequence_breakers":["\n","."]}})");
	OllamaChatRequest p;
	std::string err;
	CHECK(parse_ollama_chat_request(j, p, err) == 0, err);
	CHECK(p.model == "m" && p.stream, "model, and ollama streams by default");
	CHECK(p.messages.size() == 4u && p.messages[0].role == "system" &&
	              p.messages[1].content == "u",
	      "messages");
	CHECK(p.messages[2].reasoning_content == "hmm" && p.messages[2].tool_calls.size() == 1u &&
	              p.messages[2].tool_calls[0].name == "f" &&
	              !p.messages[2].tool_calls[0].id.empty(),
	      "assistant history: thinking and tool call");
	JsonValue args = parse_json(p.messages[2].tool_calls[0].arguments);
	CHECK(args.is_object() && int_or(args.find("a")) == 1,
	      "history tool call arguments are JSON text: " +
	              p.messages[2].tool_calls[0].arguments);
	CHECK(p.messages[3].role == "tool" && p.messages[3].name == "f",
	      "tool_name becomes the tool message name");
	CHECK(p.tools.size() == 1u && p.tools[0].name == "f" && p.chat_tools.is_array() &&
	              p.chat_tools.as_array().size() == 1u,
	      "tools");
	CHECK(p.format.kind == OllamaFormat::Kind::JsonSchema && p.format.schema.find("properties"),
	      "format schema");
	CHECK(p.think.present && p.think.enabled && p.think.effort == "high", "think tier");
	const OllamaOptions &o = p.options;
	CHECK(near(o.temperature, 0.5) && o.top_k == 10 && near(o.top_p, 0.9) &&
	              near(o.min_p, 0.05) && near(o.typical_p, 0.8),
	      "filters");
	CHECK(near(o.repeat_penalty, 1.1) && o.repeat_last_n == 32 &&
	              near(o.presence_penalty, 0.2) && near(o.frequency_penalty, 0.3),
	      "penalties");
	CHECK(o.num_predict == 42 && o.has_seed && o.seed == 7u && o.stop.size() == 2u &&
	              o.stop[1] == "b",
	      "predict, seed, stop");
	CHECK(near(o.xtc_probability, 0.5) && near(o.xtc_threshold, 0.2), "xtc");
	CHECK(near(o.dry_multiplier, 0.8) && near(o.dry_base, 2.0) && o.dry_allowed_length == 3u &&
	              o.dry_penalty_last_n == 128 && o.has_dry_sequence_breakers &&
	              o.dry_sequence_breakers.size() == 2u && o.dry_sequence_breakers[0] == "\n",
	      "dry");

	/* defaults, stream:false, think bool, format "json", stop as a string */
	const JsonValue d = parse_json(
		R"({"messages":[{"role":"user","content":"hi"}],"stream":false,"think":false,"format":"json",
		"options":{"stop":"END","top_k":-1}})");
	CHECK(parse_ollama_chat_request(d, p, err) == 0, err);
	CHECK(!p.stream && p.think.present && !p.think.enabled &&
	              p.format.kind == OllamaFormat::Kind::JsonObject &&
	              p.options.stop.size() == 1u && p.options.stop[0] == "END" &&
	              p.options.top_k == 0 && p.model.empty(),
	      "stream false, think false, format json, stop string, top_k <= 0 disables");
	CHECK(p.options.temperature < 0.0f && p.options.min_p < 0.0f && !p.options.has_seed &&
	              p.options.repeat_last_n == -2,
	      "unset options stay the sentinels");

	/* a body without messages is the "load the model" request */
	CHECK(parse_ollama_chat_request(parse_json("{}"), p, err) == 0 && p.messages.empty(),
	      "empty chat request");

	auto bad = [&](const char *body, const char *needle) -> bool {
		OllamaChatRequest q;
		std::string e;
		const bool ok = parse_ollama_chat_request(parse_json(body), q, e) == -EINVAL &&
		                e.find(needle) != std::string::npos;
		if (!ok)
			std::fprintf(stderr, "  expected '%s' for %s, got '%s'\n", needle, body,
			             e.c_str());
		return ok;
	};
	CHECK(bad(R"([])", "JSON object"), "non-object body");
	CHECK(bad(R"({"messages":"x"})", "messages"), "messages not an array");
	CHECK(bad(R"({"messages":[{"role":"robot","content":"x"}]})", "role"), "unknown role");
	CHECK(bad(R"({"messages":[{"role":"user","content":7}]})", "content"),
	      "non-string content");
	CHECK(bad(R"({"messages":[{"role":"user","content":"x","images":["AAAA"]}]})", "images"),
	      "images are rejected");
	CHECK(bad(R"({"messages":[{"role":"assistant","tool_calls":[{"x":1}]}]})", "function"),
	      "malformed history tool call");
	CHECK(bad(R"({"stream":"yes"})", "stream"), "stream type");
	CHECK(bad(R"({"think":"max"})", "think"), "unknown think tier");
	CHECK(bad(R"({"format":"xml"})", "format"), "unknown format string");
	CHECK(bad(R"({"format":5})", "format"), "format number");
	CHECK(bad(R"({"tools":[{"type":"function","function":{"name":"bad name"}}]})", "name"),
	      "invalid tool name");
	CHECK(bad(R"({"options":5})", "options"), "options type");
	CHECK(bad(R"({"options":{"temperature":"hot"}})", "options.temperature"),
	      "temperature type");
	CHECK(bad(R"({"options":{"top_p":0}})", "options.top_p"), "top_p lower bound is open");
	CHECK(bad(R"({"options":{"top_p":1.5}})", "options.top_p"), "top_p upper bound");
	CHECK(bad(R"({"options":{"min_p":-0.1}})", "options.min_p"), "min_p range");
	CHECK(bad(R"({"options":{"repeat_penalty":0}})", "options.repeat_penalty"),
	      "repeat_penalty range");
	CHECK(bad(R"({"options":{"repeat_last_n":-5}})", "options.repeat_last_n"),
	      "repeat_last_n range");
	CHECK(bad(R"({"options":{"xtc_threshold":0.9}})", "options.xtc_threshold"),
	      "xtc_threshold range");
	CHECK(bad(R"({"options":{"dry_allowed_length":0}})", "options.dry_allowed_length"),
	      "dry_allowed_length range");
	CHECK(bad(R"({"options":{"dry_allowed_length":257}})", "options.dry_allowed_length"),
	      "dry_allowed_length upper cap");
	CHECK(bad(R"({"options":{"dry_base":0.5}})", "options.dry_base"), "dry_base range");
	CHECK(bad(R"({"options":{"presence_penalty":3}})", "options.presence_penalty"),
	      "presence_penalty range");
	CHECK(bad(R"({"options":{"seed":1.5}})", "options.seed"), "seed integer");
	CHECK(bad(R"({"options":{"stop":[1]}})", "options.stop"), "stop element type");
	CHECK(bad(R"({"options":{"stop":["1","2","3","4","5","6","7","8","9"]}})", "options.stop"),
	      "too many stop sequences");
	CHECK(bad(R"({"options":{"dry_sequence_breakers":"x"}})", "dry_sequence_breakers"),
	      "breakers type");
	CHECK(bad(R"({"options":{"dry_sequence_breakers":[""]}})", "dry_sequence_breakers"),
	      "empty dry breaker rejected");

	/* windows beyond what the engine tracks are capped, not rejected */
	CHECK(parse_ollama_chat_request(
		      parse_json(
			      R"({"options":{"repeat_last_n":99999,"dry_penalty_last_n":99999,"num_predict":-1}})"),
		      p, err) == 0 &&
	              p.options.repeat_last_n == 4096 && p.options.dry_penalty_last_n == 4096 &&
	              p.options.num_predict == -1,
	      "windows are capped; num_predict -1 is accepted");
	std::printf("[PASS] ollama_parse_chat\n");
}

void test_ollama_parse_generate_and_embed()
{
	OllamaGenerateRequest g;
	std::string err;
	CHECK(parse_ollama_generate_request(
		      parse_json(R"({"model":"m","prompt":"p","system":"s","raw":true,"think":true,
		"options":{"temperature":0}})"),
		      g, err) == 0,
	      err);
	CHECK(g.model == "m" && g.prompt == "p" && g.system == "s" && g.raw && g.stream &&
	              g.think.present && g.think.enabled && g.think.effort.empty() &&
	              g.options.temperature == 0.0f,
	      "generate fields");
	CHECK(parse_ollama_generate_request(parse_json(R"({"prompt":"p"})"), g, err) == 0 &&
	              !g.raw && g.model.empty() && !g.think.present &&
	              g.format.kind == OllamaFormat::Kind::Text,
	      "generate defaults");
	CHECK(parse_ollama_generate_request(parse_json(R"({"prompt":5})"), g, err) == -EINVAL &&
	              has(err, "prompt"),
	      "prompt type");
	CHECK(parse_ollama_generate_request(parse_json(R"({"prompt":"p","raw":"x"})"), g, err) ==
	                      -EINVAL &&
	              has(err, "raw"),
	      "raw type");
	CHECK(parse_ollama_generate_request(parse_json(R"({"prompt":"p","system":1})"), g, err) ==
	                      -EINVAL &&
	              has(err, "system"),
	      "system type");
	CHECK(parse_ollama_generate_request(parse_json(R"({"prompt":"p","images":["x"]})"), g,
	                                    err) == -EINVAL &&
	              has(err, "images"),
	      "images are rejected");

	OllamaEmbedRequest e;
	CHECK(parse_ollama_embed_request(
		      parse_json(R"({"model":"m","input":"a","truncate":false,"dimensions":8})"),
		      false, e, err) == 0,
	      err);
	CHECK(e.model == "m" && e.inputs.size() == 1u && e.inputs[0] == "a" && !e.truncate &&
	              e.dimensions == 8,
	      "embed single");
	CHECK(parse_ollama_embed_request(parse_json(R"({"input":["a","b"]})"), false, e, err) ==
	                      0 &&
	              e.inputs.size() == 2u && e.truncate && e.dimensions == 0,
	      "embed list");
	CHECK(parse_ollama_embed_request(parse_json(R"({"input":[]})"), false, e, err) == 0 &&
	              e.inputs.empty(),
	      "empty input list");
	CHECK(parse_ollama_embed_request(parse_json(R"({"input":["a",""]})"), false, e, err) ==
	                      -EINVAL &&
	              has(err, "empty"),
	      "empty element");
	CHECK(parse_ollama_embed_request(parse_json(R"({"input":[1]})"), false, e, err) ==
	                      -EINVAL &&
	              has(err, "input"),
	      "element type");
	CHECK(parse_ollama_embed_request(parse_json(R"({"input":5})"), false, e, err) == -EINVAL &&
	              has(err, "input"),
	      "input type");
	CHECK(parse_ollama_embed_request(parse_json(R"({"input":"a","dimensions":0})"), false, e,
	                                 err) == -EINVAL &&
	              has(err, "dimensions"),
	      "dimensions range");
	CHECK(parse_ollama_embed_request(parse_json(R"({"prompt":"legacy"})"), true, e, err) == 0 &&
	              e.inputs.size() == 1u && e.inputs[0] == "legacy",
	      "legacy prompt");
	CHECK(parse_ollama_embed_request(parse_json(R"({"input":"ignored by the legacy route"})"),
	                                 true, e, err) == 0 &&
	              e.inputs.empty(),
	      "legacy route reads prompt only");
	CHECK(parse_ollama_embed_request(parse_json(R"({"prompt":3})"), true, e, err) == -EINVAL &&
	              has(err, "prompt"),
	      "legacy prompt type");

	std::string model;
	CHECK(parse_ollama_show_request(parse_json(R"({"model":"a"})"), model, err) && model == "a",
	      "show model");
	CHECK(parse_ollama_show_request(parse_json(R"({"name":"b"})"), model, err) && model == "b",
	      "show name alias");
	CHECK(!parse_ollama_show_request(parse_json(R"({})"), model, err) && has(err, "model"),
	      "show needs a model");
	CHECK(!parse_ollama_show_request(parse_json(R"({"model":1})"), model, err) &&
	              has(err, "model"),
	      "show model type");
	std::printf("[PASS] ollama_parse_generate_embed_show\n");
}

void test_ollama_formatters()
{
	JsonValue j = parse_json(format_ollama_error("boom \"x\""));
	CHECK(j.is_object() && j.as_object().size() == 1u && str_is(j.find("error"), "boom \"x\""),
	      "error envelope");
	j = parse_json(format_ollama_version("1.2.3"));
	CHECK(j.is_object() && str_is(j.find("version"), "1.2.3"), "version");

	/* 2023-11-14T22:13:20 UTC */
	CHECK(format_ollama_timestamp(1700000000123456789LL) == "2023-11-14T22:13:20.123456789Z",
	      format_ollama_timestamp(1700000000123456789LL));
	CHECK(format_ollama_timestamp(0) == "1970-01-01T00:00:00.000000000Z", "epoch");

	OllamaModelEntry m;
	m.name = "alias";
	m.modified_at = "2023-11-14T22:13:20.000000000Z";
	m.size = 1234;
	m.size_vram = 99;
	m.context_length = 4096;
	m.details.format = "gguf";
	m.details.family = "qwen3";
	m.details.parameter_size = "8B";
	m.details.quantization_level = "Q4_K_M";
	j = parse_json(format_ollama_tags({m}));
	const JsonValue *models = j.find("models");
	CHECK(models && models->is_array() && models->as_array().size() == 1u, "tags models");
	const JsonValue &t = models->as_array()[0];
	CHECK(str_is(t.find("name"), "alias") && str_is(t.find("model"), "alias") &&
	              str_is(t.find("modified_at"), m.modified_at.c_str()) &&
	              int_or(t.find("size")) == 1234 && t.find("digest") && !t.find("size_vram"),
	      "tags entry: " + json_stringify(t));
	const JsonValue *d = t.find("details");
	CHECK(d && str_is(d->find("format"), "gguf") && str_is(d->find("family"), "qwen3") &&
	              str_is(d->find("parameter_size"), "8B") &&
	              str_is(d->find("quantization_level"), "Q4_K_M") &&
	              d->find("families")->as_array().size() == 1u,
	      "tags details");
	j = parse_json(format_ollama_ps({m}));
	const JsonValue &pe = j.find("models")->as_array()[0];
	CHECK(int_or(pe.find("size_vram")) == 99 && int_or(pe.find("context_length")) == 4096 &&
	              !pe.find("modified_at"),
	      "ps entry");
	CHECK(parse_json(format_ollama_tags({})).find("models")->as_array().empty(), "empty tags");

	OllamaShowInfo si;
	si.modelfile = "FROM x";
	si.template_text = "{{ x }}";
	si.capabilities = {"completion", "tools"};
	si.model_info["general.architecture"] = "qwen3";
	j = parse_json(format_ollama_show(si));
	CHECK(str_is(j.find("modelfile"), "FROM x") && str_is(j.find("template"), "{{ x }}") &&
	              j.find("parameters") && j.find("details") &&
	              str_is(j.find("model_info")->find("general.architecture"), "qwen3") &&
	              j.find("capabilities")->as_array().size() == 2u,
	      "show: " + json_stringify(j));

	/* chat chunk: mid-stream, then done */
	OllamaChunk c;
	c.model = "m";
	c.created_at = "T";
	c.content = "he";
	j = parse_json(format_ollama_chat_chunk(c));
	const JsonValue *msg = j.find("message");
	CHECK(str_is(j.find("model"), "m") && str_is(j.find("created_at"), "T") && msg &&
	              str_is(msg->find("role"), "assistant") &&
	              str_is(msg->find("content"), "he") && !msg->find("thinking") &&
	              !msg->find("tool_calls") && j.find("done") &&
	              !j.find("done")->as_bool(true) && !j.find("total_duration") &&
	              !j.find("done_reason"),
	      "mid-stream chat chunk: " + json_stringify(j));
	c.content.clear();
	c.thinking = "mm";
	CHECK(str_is(parse_json(format_ollama_chat_chunk(c)).find("message")->find("thinking"),
	             "mm"),
	      "thinking chunk");
	c.thinking.clear();
	c.tool_calls.push_back(ParsedToolCall{"get_weather", R"({"city":"Paris","n":2})"});
	c.tool_calls.push_back(ParsedToolCall{"broken", "not json"});
	j = parse_json(format_ollama_chat_chunk(c));
	const JsonValue *calls = j.find("message")->find("tool_calls");
	CHECK(calls && calls->as_array().size() == 2u, "tool calls");
	const JsonValue *fn0 = calls->as_array()[0].find("function");
	CHECK(fn0 && str_is(fn0->find("name"), "get_weather") &&
	              fn0->find("arguments")->is_object() &&
	              str_is(fn0->find("arguments")->find("city"), "Paris") &&
	              int_or(fn0->find("arguments")->find("n")) == 2,
	      "arguments are an object");
	CHECK(calls->as_array()[1].find("function")->find("arguments")->is_object() &&
	              calls->as_array()[1].find("function")->find("arguments")->as_object().empty(),
	      "unparseable arguments become {}");
	c.tool_calls.clear();
	c.done = true;
	c.done_reason = "length";
	c.timings.total_duration = 5;
	c.timings.load_duration = 4;
	c.timings.prompt_eval_count = 3;
	c.timings.prompt_eval_duration = 2;
	c.timings.eval_count = 7;
	c.timings.eval_duration = 6;
	j = parse_json(format_ollama_chat_chunk(c));
	CHECK(j.find("done")->as_bool(false) && str_is(j.find("done_reason"), "length") &&
	              int_or(j.find("total_duration")) == 5 &&
	              int_or(j.find("load_duration")) == 4 &&
	              int_or(j.find("prompt_eval_count")) == 3 &&
	              int_or(j.find("prompt_eval_duration")) == 2 &&
	              int_or(j.find("eval_count")) == 7 && int_or(j.find("eval_duration")) == 6,
	      "done chunk timings: " + json_stringify(j));

	OllamaChunk g;
	g.model = "m";
	g.created_at = "T";
	g.content = "abc";
	g.thinking = "t";
	j = parse_json(format_ollama_generate_chunk(g));
	CHECK(str_is(j.find("response"), "abc") && str_is(j.find("thinking"), "t") &&
	              !j.find("message") && !j.find("done")->as_bool(true),
	      "generate chunk: " + json_stringify(j));
	g.done = true;
	g.done_reason = "stop";
	j = parse_json(format_ollama_generate_chunk(g));
	CHECK(j.find("done")->as_bool(false) && str_is(j.find("done_reason"), "stop") &&
	              j.find("eval_count"),
	      "generate done chunk");

	const std::vector<std::vector<float>> emb{{0.5f, -0.25f}, {1.0f, 0.0f}};
	j = parse_json(format_ollama_embed_response("m", emb, 10, 3, 4, false));
	CHECK(str_is(j.find("model"), "m") && j.find("embeddings")->as_array().size() == 2u &&
	              near(j.find("embeddings")->as_array()[0].as_array()[1].as_double(), -0.25) &&
	              int_or(j.find("total_duration")) == 10 &&
	              int_or(j.find("load_duration")) == 3 &&
	              int_or(j.find("prompt_eval_count")) == 4,
	      "embed response: " + json_stringify(j));
	j = parse_json(format_ollama_embed_response("m", emb, 10, 3, 4, true));
	CHECK(j.is_object() && j.as_object().size() == 1u &&
	              j.find("embedding")->as_array().size() == 2u,
	      "legacy embed response");
	j = parse_json(format_ollama_embed_response("m", {}, 1, 1, 0, true));
	CHECK(j.find("embedding") && j.find("embedding")->as_array().empty(),
	      "legacy embed without vectors");
	std::printf("[PASS] ollama_formatters\n");
}

/* ---- loopback HTTP ---- */

std::string http_request(uint16_t port, const std::string &raw_req)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	struct sockaddr_in sa = {};
	sa.sin_family = AF_INET;
	sa.sin_port = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return "";
	}
	(void)::send(fd, raw_req.data(), raw_req.size(), 0);
	std::string resp;
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

std::string http_body(const std::string &resp)
{
	size_t p = resp.find("\r\n\r\n");
	return p == std::string::npos ? "" : resp.substr(p + 4u);
}

/* The payload of a chunked body. */
std::string dechunk(const std::string &body)
{
	std::string out;
	size_t pos = 0u;
	for (;;) {
		const size_t eol = body.find("\r\n", pos);
		if (eol == std::string::npos)
			break;
		const size_t n = std::strtoull(body.substr(pos, eol - pos).c_str(), nullptr, 16);
		if (n == 0u)
			break;
		out.append(body, eol + 2u, n);
		pos = eol + 2u + n + 2u;
	}
	return out;
}

std::string get(uint16_t port, const std::string &path, const std::string &extra = "")
{
	return http_request(port,
	                    "GET " + path + " HTTP/1.1\r\nHost: localhost\r\n" + extra + "\r\n");
}

std::string post(uint16_t port, const std::string &path, const std::string &body,
                 const std::string &extra = "")
{
	return http_request(
		port, "POST " + path +
			      " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n" +
			      extra + "Content-Length: " + std::to_string(body.size()) +
			      "\r\n\r\n" + body);
}

JsonValue resp_json(const std::string &resp)
{
	return parse_json(http_body(resp));
}

/* A well-formed {"error": "..."} body of a failed request whose status line contains `status`. */
bool is_ollama_error(const std::string &resp, const char *status, const char *needle = "")
{
	const JsonValue j = resp_json(resp);
	return has(resp, status) && j.is_object() && j.as_object().size() == 1u &&
	       j.find("error") && j.find("error")->is_string() &&
	       has(j.find("error")->as_string(), needle) && has(resp, "application/json");
}

/* A streamed reply: every line a JSON object, no blank lines, application/x-ndjson, closing line done. */
struct Ndjson {
	std::vector<JsonValue> lines;
	bool ok = false;
	std::string why;
	std::string content,
		thinking; /* concatenated over chat message.* or generate response/thinking */
	JsonValue tool_calls = JsonValue::make_array();
};

Ndjson read_ndjson(const std::string &resp, bool chat)
{
	Ndjson n;
	if (!has(resp, "200 OK") || !has(resp, "application/x-ndjson") ||
	    !has(resp, "Transfer-Encoding: chunked")) {
		n.why = "status / content-type: " + resp.substr(0u, 300u);
		return n;
	}
	const std::string body = dechunk(http_body(resp));
	size_t pos = 0u;
	while (pos < body.size()) {
		const size_t eol = body.find('\n', pos);
		if (eol == std::string::npos) {
			n.why = "unterminated final line";
			return n;
		}
		const std::string line = body.substr(pos, eol - pos);
		pos = eol + 1u;
		JsonValue j = parse_json(line);
		if (!j.is_object()) {
			n.why = "not a JSON object line: '" + line + "'";
			return n;
		}
		const JsonValue *src = chat ? j.find("message") : &j;
		if (src && src->is_object()) {
			if (const JsonValue *c = src->find(chat ? "content" : "response");
			    c && c->is_string())
				n.content += c->as_string();
			if (const JsonValue *t = src->find("thinking"); t && t->is_string())
				n.thinking += t->as_string();
			if (const JsonValue *tc = src->find("tool_calls"); tc && tc->is_array()) {
				for (const JsonValue &call : tc->as_array())
					n.tool_calls.push_back(call);
			}
		}
		n.lines.push_back(std::move(j));
	}
	if (n.lines.empty()) {
		n.why = "no lines";
		return n;
	}
	for (size_t i = 0u; i + 1u < n.lines.size(); i++) {
		const JsonValue *d = n.lines[i].find("done");
		if (!d || !d->is_bool() || d->as_bool(true)) {
			n.why = "line " + std::to_string(i) + " must have done:false";
			return n;
		}
	}
	const JsonValue *d = n.lines.back().find("done");
	if (!d || !d->as_bool(false)) {
		n.why = "closing line must have done:true: " + json_stringify(n.lines.back());
		return n;
	}
	n.ok = true;
	return n;
}

ServerOptions server_opts(const fs::path &dir, const char *alias)
{
	ServerOptions s;
	s.host = "127.0.0.1";
	s.port = 0u;
	s.model_alias = alias;
	s.engine.model_path = dir.string();
	s.engine.mode = ExecMode::SingleCpu;
	s.engine.context_len = 4096u;
	s.engine.max_tokens = 64u;
	s.engine.max_batch_size = 4u;
	s.engine.prefill_chunk = 256u;
	s.engine.temperature = 0.0f;
	return s;
}

/* A cinder-serve over a scripted model. */
struct ScriptedServer {
	CinderServer srv;
	uint16_t port = 0u;
};

bool start_scripted(ScriptedServer &s, const fs::path &dir, const char *alias,
                    const std::vector<std::string> &script,
                    const std::vector<std::string> &extra_pieces = {},
                    const ServerOptions *override_opts = nullptr)
{
	if (!create_scripted_qwen3_dir(dir, script, extra_pieces)) {
		g_fails++;
		return false;
	}
	ServerOptions opts = override_opts ? *override_opts : server_opts(dir, alias);
	opts.engine.model_path = dir.string();
	std::string err;
	if (s.srv.start(opts, &err) != 0 || s.srv.wait_ready(15000u, &err) != 0) {
		std::fprintf(stderr, "[FAIL] scripted server '%s': %s\n", alias, err.c_str());
		g_fails++;
		return false;
	}
	s.port = s.srv.bound_port();
	return true;
}

const char *const kCallParis = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "
			       "\"Paris\"}}\n</tool_call>";

const char *const kWeatherTool =
	R"([{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object",)"
	R"("properties":{"city":{"type":"string","enum":["Paris","Rome"]}},"required":["city"]}}}])";

const char *const kTestSchema =
	R"({"type":"object","properties":{"color":{"enum":["red","green"]},"ok":{"type":"boolean"},)"
	R"("n":{"type":"integer","minimum":1,"maximum":9}},"required":["color","ok","n"]})";

bool schema_output_ok(const std::string &text)
{
	JsonValue j = parse_json(text);
	if (!j.is_object())
		return false;
	const JsonValue *c = j.find("color"), *ok = j.find("ok"), *n = j.find("n");
	return c && c->is_string() && (c->as_string() == "red" || c->as_string() == "green") &&
	       ok && ok->is_bool() && n && n->is_int() && n->as_int() >= 1 && n->as_int() <= 9 &&
	       j.as_object().size() == 3u;
}

void test_ollama_chat_generate_parity(const fs::path &tmp)
{
	ScriptedServer s;
	CHECK(start_scripted(s, tmp / "think", "scripted-think",
	                     {"<think>", "t", "</think>", "h", "i"}),
	      "scripted-think server");
	const uint16_t port = s.port;
	const std::string msgs = R"("messages":[{"role":"user","content":"hello"}])";

	/* non-streamed chat: thinking split from content, usage in nanoseconds / counts */
	const std::string rn = post(port, "/api/chat",
	                            R"({"model":"mine",)" + msgs +
	                                    R"(,"stream":false,"options":{"temperature":0}})");
	CHECK(has(rn, "200 OK") && has(rn, "application/json"), rn.substr(0u, 300u));
	const JsonValue n = resp_json(rn);
	const JsonValue *nm = n.find("message");
	CHECK(str_is(n.find("model"), "mine") && nm && str_is(nm->find("role"), "assistant") &&
	              str_is(nm->find("content"), "hi") && str_is(nm->find("thinking"), "t") &&
	              n.find("done")->as_bool(false) && str_is(n.find("done_reason"), "stop"),
	      "non-streamed chat: " + http_body(rn));
	std::string created;
	if (const JsonValue *ca = n.find("created_at"); ca && ca->is_string())
		created = ca->as_string();
	CHECK(created.size() == 30u && created.back() == 'Z' && created[10] == 'T',
	      "created_at is RFC 3339 UTC: " + created);
	CHECK(int_or(n.find("eval_count")) > 0 && int_or(n.find("prompt_eval_count")) > 0 &&
	              int_or(n.find("total_duration")) > 0 &&
	              int_or(n.find("load_duration")) >= 0 &&
	              int_or(n.find("prompt_eval_duration")) >= 0 &&
	              int_or(n.find("eval_duration")) >= 0 && !nm->find("tool_calls"),
	      "timings: " + http_body(rn));

	/* the same request streamed (ollama's default): the lines add up to the non-streamed message */
	const std::string rs =
		post(port, "/api/chat",
	             R"({"model":"mine",)" + msgs + R"(,"options":{"temperature":0}})");
	const Ndjson s1 = read_ndjson(rs, true);
	CHECK(s1.ok, s1.why);
	CHECK(s1.content == "hi" && s1.thinking == "t",
	      "streamed chat: content '" + s1.content + "' thinking '" + s1.thinking + "'");
	CHECK(s1.lines.size() >= 3u, "at least thinking, content and the closing line");
	const JsonValue &last = s1.lines.back();
	CHECK(str_is(last.find("done_reason"), "stop") &&
	              int_or(last.find("eval_count")) == int_or(n.find("eval_count")) &&
	              int_or(last.find("prompt_eval_count")) > 0 &&
	              str_is(last.find("model"), "mine") &&
	              str_is(last.find("message")->find("content"), ""),
	      "closing line: " + json_stringify(last));
	for (const JsonValue &line : s1.lines)
		CHECK(line.find("created_at") && line.find("message") &&
		              str_is(line.find("message")->find("role"), "assistant"),
		      "every line is a chat chunk: " + json_stringify(line));
	CHECK(!has(rs, "\r\n\r\n\r\n") && !has(dechunk(http_body(rs)), "\n\n"),
	      "no empty NDJSON lines");

	/* no model in the request: the served alias is echoed */
	const JsonValue dflt =
		resp_json(post(port, "/api/chat", R"({)" + msgs + R"(,"stream":false})"));
	CHECK(str_is(dflt.find("model"), "scripted-think"), "model defaults to the alias");

	/* /api/generate: chat template wrapped prompt, then raw */
	const std::string gn =
		post(port, "/api/generate",
	             R"({"model":"mine","prompt":"hello","system":"be brief","stream":false})");
	const JsonValue g = resp_json(gn);
	CHECK(has(gn, "200 OK") && str_is(g.find("response"), "hi") &&
	              str_is(g.find("thinking"), "t") && !g.find("message") &&
	              g.find("done")->as_bool(false) && str_is(g.find("done_reason"), "stop") &&
	              int_or(g.find("eval_count")) > 0,
	      "non-streamed generate: " + http_body(gn));
	const Ndjson gs =
		read_ndjson(post(port, "/api/generate",
	                         R"({"model":"mine","prompt":"hello","system":"be brief"})"),
	                    false);
	CHECK(gs.ok, gs.why);
	CHECK(gs.content == "hi" && gs.thinking == "t" &&
	              int_or(gs.lines.back().find("eval_count")) == int_or(g.find("eval_count")),
	      "streamed generate matches: " + gs.content);
	/* raw: the prompt reaches the model verbatim (the script still fixes what comes out) */
	const JsonValue rg = resp_json(post(
		port, "/api/generate",
		R"({"prompt":"hello","raw":true,"stream":false,"options":{"temperature":0}})"));
	CHECK(rg.find("response") && rg.find("response")->is_string() &&
	              rg.find("done")->as_bool(false) && int_or(rg.find("prompt_eval_count")) > 0,
	      "raw generate: " + json_stringify(rg));

	/* num_predict caps the reply and reports length */
	const JsonValue cap =
		resp_json(post(port, "/api/generate",
	                       R"({"prompt":"hello","stream":false,"options":{"num_predict":2}})"));
	CHECK(str_is(cap.find("done_reason"), "length") && int_or(cap.find("eval_count")) == 2,
	      "num_predict: " + json_stringify(cap));

	/* empty messages / empty prompt: the load request answers without generating */
	const std::string load = post(port, "/api/chat", R"({"model":"mine"})");
	const JsonValue lj = resp_json(load);
	CHECK(has(load, "200 OK") && lj.find("done")->as_bool(false) &&
	              str_is(lj.find("done_reason"), "load") &&
	              str_is(lj.find("message")->find("content"), ""),
	      "chat load request: " + http_body(load));
	const std::string gload = post(port, "/api/generate", R"({"model":"mine","stream":false})");
	CHECK(str_is(resp_json(gload).find("done_reason"), "load") &&
	              str_is(resp_json(gload).find("response"), ""),
	      "generate load request");
	std::printf("[PASS] ollama_chat_generate (thinking split, NDJSON == non-streamed, "
	            "num_predict, load)\n");
}

void test_ollama_think_control(const fs::path &tmp)
{
	/* think: false forbids the <think> block the scripted model would open; a tier or true keeps it */
	{
		ScriptedServer s;
		CHECK(start_scripted(s, tmp / "think2", "scripted-think2",
		                     {"<think>", "t", "</think>", "h", "i"}),
		      "server");
		const std::string base =
			R"({"messages":[{"role":"user","content":"hello"}],"stream":false)";
		for (const char *think : {R"(,"think":true)", R"(,"think":"low")",
		                          R"(,"think":"medium")", R"(,"think":"high")"}) {
			const JsonValue j =
				resp_json(post(s.port, "/api/chat", base + think + "}"));
			CHECK(j.is_object() && str_is(j.find("message")->find("thinking"), "t") &&
			              str_is(j.find("message")->find("content"), "hi"),
			      std::string("think ") + think + ": " + json_stringify(j));
		}
		const std::string off = post(s.port, "/api/chat", base + R"(,"think":false})");
		const JsonValue oj = resp_json(off);
		CHECK(has(off, "200 OK") && oj.is_object() && !has(http_body(off), "<think>") &&
		              !oj.find("message")->find("thinking"),
		      "think:false must never open a think block: " + http_body(off));
		const JsonValue gj =
			resp_json(post(s.port, "/api/generate",
		                       R"({"prompt":"hello","stream":false,"think":false})"));
		CHECK(gj.is_object() && !has(json_stringify(gj), "<think>") && !gj.find("thinking"),
		      "generate think:false: " + json_stringify(gj));
		CHECK(is_ollama_error(post(s.port, "/api/chat", base + R"(,"think":"extreme"})"),
		                      "400 Bad Request", "think"),
		      "unknown tier");
	}
	/* --thinking-token-budget caps the reasoning of a think:true request: the close tag is forced */
	{
		ScriptedServer s;
		ServerOptions o = server_opts(tmp / "budget", "scripted-budget");
		o.thinking_token_budget = 1;
		CHECK(start_scripted(s, tmp / "budget", "scripted-budget",
		                     {"<think>", "a", "b", "c", "</think>", "h", "i"}, {}, &o),
		      "server");
		const JsonValue j = resp_json(post(
			s.port, "/api/chat",
			R"({"messages":[{"role":"user","content":"hello"}],"stream":false,"think":true})"));
		CHECK(j.is_object() && str_is(j.find("message")->find("thinking"), "a") &&
		              str_is(j.find("message")->find("content"), "hi"),
		      "the thinking budget forces </think> after one token: " + json_stringify(j));
		const Ndjson st = read_ndjson(
			post(s.port, "/api/chat",
		             R"({"messages":[{"role":"user","content":"hello"}],"think":true})"),
			true);
		CHECK(st.ok && st.thinking == "a" && st.content == "hi",
		      "streamed budget: " + st.why + " '" + st.thinking + "' '" + st.content + "'");
	}
	/* --strict-thinking with default_enable_thinking=false and unlimited budget (-1) must still suppress <think> */
	{
		ScriptedServer s;
		ServerOptions o = server_opts(tmp / "strict_default", "scripted-strict");
		o.default_enable_thinking = false;
		o.thinking_token_budget = -1;
		o.strict_thinking = true;
		CHECK(start_scripted(s, tmp / "strict_default", "scripted-strict",
		                     {"<think>", "t", "</think>", "h", "i"}, {}, &o),
		      "strict server");
		const std::string r =
			post(s.port, "/api/chat",
		             R"({"messages":[{"role":"user","content":"hello"}],"stream":false})");
		const JsonValue j = resp_json(r);
		CHECK(has(r, "200 OK") && j.is_object() && !has(http_body(r), "<think>") &&
		              !j.find("message")->find("thinking"),
		      "strict default no-think suppresses <think>: " + http_body(r));
	}
	std::printf("[PASS] ollama_think (bool, tiers, think:false strictness, thinking token "
	            "budget)\n");
}

void test_ollama_tools(const fs::path &tmp)
{
	ScriptedServer s;
	CHECK(start_scripted(s, tmp / "tool", "scripted-tool", {"o", "k", kCallParis},
	                     {kCallParis}),
	      "tool server");
	const std::string req =
		std::string(R"({"messages":[{"role":"user","content":"weather?"}],"tools":)") +
		kWeatherTool;
	const std::string rn = post(s.port, "/api/chat", req + R"(,"stream":false,"think":false})");
	const JsonValue n = resp_json(rn);
	CHECK(has(rn, "200 OK") && n.is_object(), http_body(rn));
	const JsonValue *calls = n.find("message")->find("tool_calls");
	CHECK(calls && calls->is_array() && calls->as_array().size() == 1u &&
	              str_is(n.find("message")->find("content"), "ok"),
	      "text then one tool call: " + http_body(rn));
	const JsonValue *fn = calls->as_array()[0].find("function");
	CHECK(fn && str_is(fn->find("name"), "get_weather") && fn->find("arguments") &&
	              fn->find("arguments")->is_object() &&
	              str_is(fn->find("arguments")->find("city"), "Paris"),
	      "tool call with object arguments: " + http_body(rn));

	const Ndjson st = read_ndjson(post(s.port, "/api/chat", req + R"(,"think":false})"), true);
	CHECK(st.ok, st.why);
	CHECK(st.content == "ok" && json_stringify(st.tool_calls) == json_stringify(*calls),
	      "streamed tool calls equal the non-streamed ones: " + json_stringify(st.tool_calls));
	CHECK(str_is(st.lines.back().find("done_reason"), "stop"), "tool call turn ends with stop");

	/* a tool result goes back in as a tool message */
	const std::string follow = post(
		s.port, "/api/chat",
		std::string(
			R"({"messages":[{"role":"user","content":"weather?"},{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},{"role":"tool","tool_name":"get_weather","content":"sunny"}],"tools":)") +
			kWeatherTool + R"(,"stream":false,"think":false})");
	CHECK(has(follow, "200 OK") && resp_json(follow).find("done")->as_bool(false),
	      "conversation with tool history: " + http_body(follow));

	/* tools on /api/generate do not exist; a malformed tool is a 400 envelope */
	CHECK(is_ollama_error(
		      post(s.port, "/api/chat",
	                   R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"bad name"}}]})"),
		      "400 Bad Request", "name"),
	      "invalid tool");
	std::printf("[PASS] ollama_tools (object arguments, stream == non-stream, tool history, "
	            "invalid tool)\n");
}

void test_ollama_format(const fs::path &tmp)
{
	ScriptedServer s;
	CHECK(start_scripted(s, tmp / "fmt", "scripted-fmt", {"x"}), "format server");
	const std::string msgs = R"("messages":[{"role":"user","content":"Pick a color."}])";
	const std::string opts = R"("think":false,"options":{"temperature":0,"num_predict":512})";

	/* JSON Schema: schema-valid output, stop reason, streamed == non-streamed */
	const std::string schema_req = "{" + msgs + R"(,"format":)" + kTestSchema + "," + opts;
	const std::string rn = post(s.port, "/api/chat", schema_req + R"(,"stream":false})");
	const JsonValue n = resp_json(rn);
	CHECK(has(rn, "200 OK") && n.is_object(), http_body(rn));
	const std::string content = n.find("message")->find("content")->as_string();
	CHECK(schema_output_ok(content) && str_is(n.find("done_reason"), "stop"),
	      "schema-constrained chat: " + http_body(rn));
	const Ndjson st = read_ndjson(post(s.port, "/api/chat", schema_req + "}"), true);
	CHECK(st.ok && st.content == content,
	      "streamed schema output equals the non-streamed one: " + st.why + " / " + st.content);

	/* /api/generate honours format too */
	const JsonValue g = resp_json(post(
		s.port, "/api/generate",
		std::string(R"({"prompt":"Pick a color.","format":)") + kTestSchema +
			R"(,"stream":false,"think":false,"options":{"temperature":0,"num_predict":512}})"));
	CHECK(g.is_object() && g.find("response") &&
	              schema_output_ok(g.find("response")->as_string()),
	      "schema-constrained generate: " + json_stringify(g));

	/* "json": an object (or a valid prefix when cut by num_predict) */
	const JsonValue j = resp_json(post(
		s.port, "/api/chat",
		"{" + msgs +
			R"(,"format":"json","stream":false,"think":false,"options":{"temperature":0,"num_predict":24}})"));
	CHECK(j.is_object() && j.find("message"), json_stringify(j));
	const std::string jc = j.find("message")->find("content")->as_string();
	const size_t first = jc.find_first_not_of(" \t\r\n");
	CHECK(first != std::string::npos && jc[first] == '{',
	      "format json starts an object: " + jc);
	if (str_is(j.find("done_reason"), "stop"))
		CHECK(parse_json(jc).is_object(), "a finished json reply parses: " + jc);

	CHECK(is_ollama_error(
		      post(s.port, "/api/chat",
	                   "{" + msgs +
	                           R"(,"format":{"type":"array","uniqueItems":true},"stream":false})"),
		      "400 Bad Request", "uniqueItems"),
	      "an unsupported schema is a 400 envelope");
	std::printf("[PASS] ollama_format (JSON Schema, json, generate, streamed == non-streamed, "
	            "bad schema)\n");
}

void test_ollama_options_wire(const fs::path &tmp)
{
	ScriptedServer s;
	CHECK(start_scripted(s, tmp / "opts", "scripted-opts", {"w", "o", "r", "d", "s"}),
	      "options server");
	/* every sampler option the engine takes goes through (the greedy scripted model is unaffected by most) */
	const JsonValue j = resp_json(post(
		s.port, "/api/generate",
		R"({"prompt":"x","stream":false,"think":false,"options":{"temperature":0,"top_k":20,"top_p":0.9,"min_p":0.05,"typical_p":0.95,
		"repeat_penalty":1.1,"repeat_last_n":16,"presence_penalty":0.1,"frequency_penalty":0.1,"seed":3,"xtc_probability":0,
		"xtc_threshold":0.1,"dry_multiplier":0,"dry_base":1.75,"dry_allowed_length":2,"dry_penalty_last_n":-1,
		"dry_sequence_breakers":["\n"],"num_predict":16}})"));
	CHECK(j.is_object() && j.find("response") && j.find("done")->as_bool(false) &&
	              int_or(j.find("eval_count")) > 0,
	      "all options accepted: " + json_stringify(j));
	/* active penalties (repeat / DRY) decode through the standard path and still answer */
	const JsonValue p = resp_json(post(
		s.port, "/api/generate",
		R"({"prompt":"x","stream":false,"think":false,"options":{"temperature":0,"repeat_penalty":1.3,
		"dry_multiplier":0.8,"num_predict":8}})"));
	CHECK(p.is_object() && p.find("done")->as_bool(false) && int_or(p.find("eval_count")) > 0,
	      "repeat + dry penalties: " + json_stringify(p));
	/* a stop sequence ends the reply early and is not part of it */
	const JsonValue stp = resp_json(
		post(s.port, "/api/generate",
	             R"({"prompt":"x","stream":false,"think":false,"options":{"stop":["r"]}})"));
	CHECK(stp.is_object() && str_is(stp.find("response"), "wo") &&
	              str_is(stp.find("done_reason"), "stop"),
	      "stop sequence: " + json_stringify(stp));
	/* out-of-range values are 400 envelopes naming the option */
	CHECK(is_ollama_error(
		      post(s.port, "/api/generate", R"({"prompt":"x","options":{"min_p":2}})"),
		      "400 Bad Request", "options.min_p"),
	      "min_p");
	CHECK(is_ollama_error(
		      post(s.port, "/api/chat", R"({"messages":[],"options":{"dry_base":0}})"),
		      "400 Bad Request", "options.dry_base"),
	      "dry_base is validated even for a load request");
	CHECK(is_ollama_error(post(s.port, "/api/generate",
	                           R"({"prompt":"x","options":{"dry_allowed_length":300}})"),
	                      "400 Bad Request", "options.dry_allowed_length"),
	      "dry_allowed_length > 256 returns 400");
	CHECK(is_ollama_error(post(s.port, "/api/generate",
	                           R"({"prompt":"x","options":{"dry_sequence_breakers":[""]}})"),
	                      "400 Bad Request", "options.dry_sequence_breakers"),
	      "empty dry_sequence_breakers entry returns 400");
	std::printf("[PASS] ollama_options_wire\n");
}

void test_ollama_metadata_routes(const fs::path &tmp)
{
	ScriptedServer s;
	CHECK(start_scripted(s, tmp / "meta", "scripted-meta",
	                     {"<think>", "t", "</think>", "h", "i"}),
	      "metadata server");
	const uint16_t port = s.port;

	const std::string rv = get(port, "/api/version");
	const JsonValue v = resp_json(rv);
	CHECK(has(rv, "200 OK") && has(rv, "application/json") && v.is_object() &&
	              v.as_object().size() == 1u && v.find("version") &&
	              v.find("version")->is_string() && !v.find("version")->as_string().empty(),
	      "version: " + http_body(rv));

	const std::string rt = get(port, "/api/tags");
	const JsonValue t = resp_json(rt);
	CHECK(has(rt, "200 OK") && t.is_object() && t.find("models") &&
	              t.find("models")->as_array().size() == 1u,
	      "tags: " + http_body(rt));
	const JsonValue &tm = t.find("models")->as_array()[0];
	CHECK(str_is(tm.find("name"), "scripted-meta") &&
	              str_is(tm.find("model"), "scripted-meta") && int_or(tm.find("size")) > 0 &&
	              tm.find("modified_at")->is_string() && tm.find("digest") &&
	              tm.find("details")->is_object() &&
	              str_is(tm.find("details")->find("format"), "safetensors") &&
	              str_is(tm.find("details")->find("family"), "qwen3"),
	      "tags entry: " + http_body(rt));

	const std::string rp = get(port, "/api/ps");
	const JsonValue p = resp_json(rp);
	CHECK(has(rp, "200 OK") && p.find("models")->as_array().size() == 1u,
	      "ps: " + http_body(rp));
	const JsonValue &pm = p.find("models")->as_array()[0];
	CHECK(str_is(pm.find("name"), "scripted-meta") &&
	              int_or(pm.find("context_length")) == 4096 &&
	              int_or(pm.find("size_vram")) == 0 &&
	              int_or(pm.find("size")) == int_or(tm.find("size")),
	      "ps entry (CPU only: no VRAM): " + http_body(rp));

	const std::string rs = post(port, "/api/show", R"({"model":"scripted-meta"})");
	const JsonValue sh = resp_json(rs);
	CHECK(has(rs, "200 OK") && sh.is_object(), http_body(rs));
	CHECK(sh.find("modelfile") && sh.find("parameters") && sh.find("template") &&
	              sh.find("template")->is_string() && sh.find("details")->is_object(),
	      "show fields: " + http_body(rs).substr(0u, 400u));
	const JsonValue *mi = sh.find("model_info");
	CHECK(mi && str_is(mi->find("general.architecture"), "qwen3") &&
	              int_or(mi->find("qwen3.embedding_length")) == 64 &&
	              int_or(mi->find("qwen3.block_count")) == 2 &&
	              int_or(mi->find("qwen3.context_length")) > 0,
	      "model_info: " + json_stringify(*mi));
	bool completion = false, thinking = false;
	for (const JsonValue &c : sh.find("capabilities")->as_array()) {
		completion = completion || (c.is_string() && c.as_string() == "completion");
		thinking = thinking || (c.is_string() && c.as_string() == "thinking");
	}
	CHECK(completion && thinking, "capabilities carry completion and thinking: " +
	                                      json_stringify(*sh.find("capabilities")));
	CHECK(has(http_body(post(port, "/api/show", R"({"name":"scripted-meta"})")), "model_info"),
	      "show accepts name");
	CHECK(is_ollama_error(post(port, "/api/show", "{}"), "400 Bad Request", "model"),
	      "show without a model");

	/* Dormant model: /api/show answers from cached metadata without waking the engine */
	const std::string rel = post(port, "/v1/memory/release", "{}");
	CHECK(has(rel, "200 OK"), "memory release: " + rel.substr(0u, 200u));
	CHECK(resp_json(get(port, "/api/ps")).find("models")->as_array().empty(),
	      "ps is empty while dormant");
	const std::string rs_dormant = post(port, "/api/show", R"({"model":"scripted-meta"})");
	const JsonValue sh_dormant = resp_json(rs_dormant);
	CHECK(has(rs_dormant, "200 OK") && sh_dormant.is_object() &&
	              sh_dormant.find("model_info") &&
	              str_is(sh_dormant.find("model_info")->find("general.architecture"), "qwen3"),
	      "show while dormant: " + http_body(rs_dormant).substr(0u, 300u));
	CHECK(resp_json(get(port, "/api/ps")).find("models")->as_array().empty(),
	      "show did not wake the dormant engine");
	const std::string embed_empty_str =
		post(port, "/api/embed", R"({"model":"scripted-meta","input":"","keep_alive":0})");
	const JsonValue embed_empty_str_j = resp_json(embed_empty_str);
	CHECK(has(embed_empty_str, "200 OK") && embed_empty_str_j.is_object() &&
	              embed_empty_str_j.find("embeddings") &&
	              embed_empty_str_j.find("embeddings")->is_array() &&
	              embed_empty_str_j.find("embeddings")->as_array().empty(),
	      "dormant /api/embed empty string keep_alive=0: " +
	              http_body(embed_empty_str).substr(0u, 200u));
	const std::string embed_empty_arr =
		post(port, "/api/embed", R"({"model":"scripted-meta","input":[],"keep_alive":0})");
	const JsonValue embed_empty_arr_j = resp_json(embed_empty_arr);
	CHECK(has(embed_empty_arr, "200 OK") && embed_empty_arr_j.is_object() &&
	              embed_empty_arr_j.find("embeddings") &&
	              embed_empty_arr_j.find("embeddings")->is_array() &&
	              embed_empty_arr_j.find("embeddings")->as_array().empty(),
	      "dormant /api/embed empty array keep_alive=0: " +
	              http_body(embed_empty_arr).substr(0u, 200u));
	const std::string embeddings_empty = post(
		port, "/api/embeddings", R"({"model":"scripted-meta","prompt":"","keep_alive":0})");
	const JsonValue embeddings_empty_j = resp_json(embeddings_empty);
	CHECK(has(embeddings_empty, "200 OK") && embeddings_empty_j.is_object() &&
	              embeddings_empty_j.find("embedding") &&
	              embeddings_empty_j.find("embedding")->is_array() &&
	              embeddings_empty_j.find("embedding")->as_array().empty(),
	      "dormant /api/embeddings empty prompt keep_alive=0: " +
	              http_body(embeddings_empty).substr(0u, 200u));
	CHECK(resp_json(get(port, "/api/ps")).find("models")->as_array().empty(),
	      "empty embed keep_alive=0 did not wake the dormant engine");
	const JsonValue tags_dormant = resp_json(get(port, "/api/tags"));
	CHECK(tags_dormant.find("models")->as_array().size() == 1u &&
	              str_is(tags_dormant.find("models")->as_array()[0].find("details")->find(
				     "family"),
	                     "qwen3"),
	      "tags keeps family metadata while dormant");
	/* error envelopes: method, path, body */
	CHECK(is_ollama_error(post(port, "/api/version", "{}"), "405", "method not allowed"),
	      "POST /api/version");
	CHECK(is_ollama_error(get(port, "/api/chat"), "405", "method not allowed"),
	      "GET /api/chat");
	CHECK(is_ollama_error(get(port, "/api/unknown"), "404", "/api/unknown"), "unknown /api route");
	CHECK(is_ollama_error(post(port, "/api/unknown", "{}"), "404", "unknown endpoint"),
	      "unknown /api POST route");
	/* Router-only lifecycle routes: wrong methods are 405, the right method is 501 outside router mode */
	CHECK(is_ollama_error(get(port, "/api/pull"), "405", "method not allowed"),
	      "GET /api/pull is a method error, not an unknown route");
	CHECK(is_ollama_error(post(port, "/api/delete", "{}"), "405", "method not allowed"),
	      "POST /api/delete is a method error");
	CHECK(is_ollama_error(post(port, "/api/pull", R"({"model":"owner/repo"})"), "501",
	                      "requires router mode"),
	      "POST /api/pull on a single-model server");
	CHECK(is_ollama_error(post(port, "/api/copy", R"({"source":"a","destination":"b"})"), "501",
	                      "requires router mode"),
	      "POST /api/copy on a single-model server");
	CHECK(is_ollama_error(post(port, "/api/create", R"({"model":"x","from":"scripted-meta"})"),
	                      "501", "requires router mode"),
	      "POST /api/create on a single-model server");
	{
		const std::string del_body = R"({"model":"scripted-meta"})";
		const std::string del = http_request(
			port, "DELETE /api/delete HTTP/1.1\r\nHost: localhost\r\n"
			      "Content-Type: application/json\r\nContent-Length: " +
				      std::to_string(del_body.size()) + "\r\n\r\n" + del_body);
		CHECK(is_ollama_error(del, "501", "requires router mode"),
		      "DELETE /api/delete on a single-model server");
		CHECK(!resp_json(get(port, "/api/tags")).find("models")->as_array().empty(),
		      "501 lifecycle route left the served model untouched");
	}
	CHECK(is_ollama_error(post(port, "/api/chat", "{not json"), "400 Bad Request"),
	      "invalid JSON");
	CHECK(is_ollama_error(post(port, "/api/embed", "[]"), "400 Bad Request"),
	      "non-object body");
	CHECK(has(http_request(port, "OPTIONS /api/chat HTTP/1.1\r\nHost: localhost\r\n\r\n"),
	          "204"),
	      "preflight");
	/* OpenAI routes keep their own envelope */
	CHECK(has(http_body(post(port, "/v1/chat/completions", "{")), "invalid_request_error"),
	      "openai envelope unchanged");
	std::printf("[PASS] ollama_metadata_routes (version, tags, ps, show, error envelopes)\n");
}

void test_ollama_embeddings(const fs::path &tmp)
{
	ScriptedServer s;
	CHECK(start_scripted(s, tmp / "embed", "scripted-embed", {"a", "b"}), "embed server");
	const uint16_t port = s.port;
	const std::string re = post(port, "/api/embed", R"({"model":"mine","input":["a","ab"]})");
	const JsonValue e = resp_json(re);
	if (has(re, "501")) {
		std::printf("[SKIP] ollama_embeddings: this backend has no embeddings\n");
		return;
	}
	CHECK(has(re, "200 OK") && e.is_object(), "embed: " + http_body(re));
	const JsonValue *embs = e.find("embeddings");
	CHECK(str_is(e.find("model"), "mine") && embs && embs->is_array() &&
	              embs->as_array().size() == 2u && int_or(e.find("total_duration")) > 0 &&
	              int_or(e.find("load_duration")) >= 0 &&
	              int_or(e.find("prompt_eval_count")) == 3,
	      "embed shape: " + http_body(re).substr(0u, 300u));
	for (const JsonValue &v : embs->as_array()) {
		CHECK(v.is_array() && v.as_array().size() == 64u, "one 64-wide vector per input");
		double ss = 0.0;
		for (const JsonValue &x : v.as_array())
			ss += x.as_double() * x.as_double();
		CHECK(std::fabs(std::sqrt(ss) - 1.0) < 1e-3,
		      "vectors are unit length: " + std::to_string(std::sqrt(ss)));
	}
	/* a single string, and the legacy route, give the same vector */
	const JsonValue one = resp_json(post(port, "/api/embed", R"({"input":"a"})"));
	CHECK(one.is_object() && one.find("embeddings")->as_array().size() == 1u &&
	              json_stringify(one.find("embeddings")->as_array()[0]) ==
	                      json_stringify(embs->as_array()[0]),
	      "single-string input equals the first batched vector");
	const std::string rl = post(port, "/api/embeddings", R"({"model":"mine","prompt":"a"})");
	const JsonValue l = resp_json(rl);
	CHECK(has(rl, "200 OK") && l.is_object() && l.as_object().size() == 1u &&
	              l.find("embedding") && l.find("embedding")->as_array().size() == 64u &&
	              json_stringify(*l.find("embedding")) == json_stringify(embs->as_array()[0]),
	      "legacy embeddings: " + http_body(rl).substr(0u, 200u));
	/* dimensions: the leading width, renormalized */
	const JsonValue d = resp_json(post(port, "/api/embed", R"({"input":"a","dimensions":8})"));
	CHECK(d.is_object() && d.find("embeddings")->as_array()[0].as_array().size() == 8u,
	      "dimensions: " + json_stringify(d).substr(0u, 200u));
	/* nothing to embed */
	const JsonValue none = resp_json(post(port, "/api/embed", R"({"input":[]})"));
	CHECK(none.is_object() && none.find("embeddings")->as_array().empty(), "empty input list");
	const JsonValue lnone = resp_json(post(port, "/api/embeddings", R"({"prompt":""})"));
	CHECK(lnone.is_object() && lnone.find("embedding")->as_array().empty(),
	      "legacy empty prompt");
	/* too long: truncated by default, an error when asked not to */
	const std::string longtext(6000, 'a');
	CHECK(has(post(port, "/api/embed", R"({"input":")" + longtext + R"("})"), "200 OK"),
	      "long input is truncated by default");
	CHECK(is_ollama_error(post(port, "/api/embed",
	                           R"({"input":")" + longtext + R"(","truncate":false})"),
	                      "400 Bad Request", "context"),
	      "truncate:false rejects it");
	CHECK(is_ollama_error(post(port, "/api/embed", R"({"input":"a","dimensions":999})"),
	                      "400 Bad Request", "dimensions"),
	      "dimensions beyond the width");
	CHECK(is_ollama_error(post(port, "/api/embed", R"({"input":3})"), "400 Bad Request",
	                      "input"),
	      "input type");
	std::printf(
		"[PASS] ollama_embeddings (/api/embed, /api/embeddings, dimensions, truncate)\n");
}

void test_ollama_auth_and_limits(const fs::path &tmp)
{
	ScriptedServer s;
	ServerOptions o = server_opts(tmp / "auth", "scripted-auth");
	o.api_key = "s3cret-key";
	CHECK(start_scripted(s, tmp / "auth", "scripted-auth", {"h", "i"}, {}, &o), "auth server");
	const uint16_t port = s.port;
	const std::string chat = R"({"messages":[{"role":"user","content":"x"}],"stream":false})";

	for (const char *path : {"/api/version", "/api/tags", "/api/ps"})
		CHECK(is_ollama_error(get(port, path), "401", "API key"),
		      std::string(path) + " needs the key");
	for (const char *path :
	     {"/api/show", "/api/chat", "/api/generate", "/api/embed", "/api/embeddings"})
		CHECK(is_ollama_error(post(port, path, "{}"), "401", "API key"),
		      std::string(path) + " needs the key");
	CHECK(has(http_request(port, "GET /api/tags HTTP/1.1\r\nHost: localhost\r\n\r\n"),
	          "WWW-Authenticate"),
	      "401 carries WWW-Authenticate");
	CHECK(is_ollama_error(get(port, "/api/tags", "Authorization: Bearer wrong\r\n"), "401"),
	      "wrong bearer");
	CHECK(has(get(port, "/api/tags", "Authorization: Bearer s3cret-key\r\n"), "200 OK"),
	      "bearer key");
	CHECK(has(get(port, "/api/version", "X-Api-Key: s3cret-key\r\n"), "200 OK"), "x-api-key");
	CHECK(has(post(port, "/api/chat", chat, "Authorization: Bearer s3cret-key\r\n"), "200 OK"),
	      "chat with key");
	CHECK(has(get(port, "/health"), "200 OK"), "/health bypasses the key");
	CHECK(is_ollama_error(get(port, "/api/nothing"), "401"),
	      "even an unknown /api route is behind the key");

	/* DNS-rebinding guard and cross-site POST guard use the same envelope */
	CHECK(is_ollama_error(
		      http_request(port,
	                           "GET /api/tags HTTP/1.1\r\nHost: evil.example\r\nAuthorization: "
	                           "Bearer s3cret-key\r\n\r\n"),
		      "403", "Host"),
	      "non-loopback Host");
	CHECK(is_ollama_error(
		      post(port, "/api/chat", chat,
	                   "Authorization: Bearer s3cret-key\r\nOrigin: https://evil.example\r\n"),
		      "403"),
	      "cross-origin POST");
	/* oversized bodies are 413 envelopes */
	CHECK(is_ollama_error(http_request(port,
	                                   "POST /api/chat HTTP/1.1\r\nHost: "
	                                   "localhost\r\nContent-Length: 99999999999\r\n\r\n"),
	                      "413"),
	      "oversized body");
	std::printf("[PASS] ollama_auth_and_limits (--api-key, Host guard, CORS, 413)\n");
}

void test_ollama_cors_and_disconnect(const fs::path &tmp)
{
	ScriptedServer s;
	ServerOptions o = server_opts(tmp / "cors", "scripted-cors");
	o.cors_origin = "https://ui.example.com";
	CHECK(start_scripted(s, tmp / "cors", "scripted-cors", {"h", "i"}, {}, &o), "cors server");
	const uint16_t port = s.port;
	const std::string r = get(port, "/api/tags", "Origin: https://ui.example.com\r\n");
	CHECK(has(r, "200 OK") && has(r, "Access-Control-Allow-Origin: https://ui.example.com"),
	      "allowed origin is echoed on /api routes");
	CHECK(is_ollama_error(post(port, "/api/chat", "{}", "Origin: https://evil.example\r\n"),
	                      "403"),
	      "other origins are refused with an Ollama envelope");

	/* a client that hangs up mid-request leaves nothing running */
	auto active_requests = [&]() -> long {
		const std::string m = get(port, "/metrics");
		const std::string key = "\ncinder_serve_active_requests ";
		const size_t p = m.find(key);
		if (p == std::string::npos)
			return -1;
		return std::strtol(m.c_str() + p + key.size(), nullptr, 10);
	};
	for (int i = 0; i < 3; i++) {
		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(fd >= 0, "socket");
		struct sockaddr_in sa = {};
		sa.sin_family = AF_INET;
		sa.sin_port = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "connect");
		const std::string body =
			R"({"messages":[{"role":"user","content":"hello"}],"options":{"num_predict":64}})";
		const std::string req =
			"POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\n\r\n" + body;
		(void)::send(fd, req.data(), req.size(), 0);
		::close(fd);
	}
	long left = -1;
	for (int w = 0; w < 200 && left != 0; w++) {
		left = active_requests();
		if (left != 0)
			std::this_thread::sleep_for(std::chrono::milliseconds(25));
	}
	CHECK(left == 0,
	      "active requests drain after the clients hung up: " + std::to_string(left));
	CHECK(has(post(port, "/api/chat",
	               R"({"messages":[{"role":"user","content":"x"}],"stream":false})"),
	          "200 OK"),
	      "server still answers");
	std::printf("[PASS] ollama_cors_and_disconnect\n");
}

} /* namespace */

static void test_keep_alive_and_lifecycle_parsers()
{
	auto parse_ka = [](const char *json_text, OllamaKeepAlive &ka, std::string &err) -> int {
		JsonValue v;
		if (json_parse(json_text, v) != 0)
			return -EIO;
		return parse_ollama_keep_alive(v, ka, err);
	};
	OllamaKeepAlive ka;
	std::string err;

	/* Numeric values */
	CHECK(parse_ka("null", ka, err) == 0 && !ka.present, "ka null");
	CHECK(parse_ka("0", ka, err) == 0 && ka.present && ka.unload_now && !ka.indefinite, "ka 0");
	CHECK(parse_ka("-1", ka, err) == 0 && ka.present && ka.indefinite && !ka.unload_now, "ka -1");
	CHECK(parse_ka("-5.5", ka, err) == 0 && ka.present && ka.indefinite, "ka -5.5");
	CHECK(parse_ka("300", ka, err) == 0 && ka.present && ka.duration_sec == 300u, "ka 300");
	CHECK(parse_ka("0.2", ka, err) == 0 && ka.present && ka.duration_sec == 1u, "ka 0.2 ceil to 1s");

	/* String values */
	CHECK(parse_ka("\"0\"", ka, err) == 0 && ka.unload_now, "ka \"0\"");
	CHECK(parse_ka("\"0s\"", ka, err) == 0 && ka.unload_now, "ka \"0s\"");
	CHECK(parse_ka("\"-0\"", ka, err) == 0 && ka.unload_now, "ka \"-0\"");
	CHECK(parse_ka("\"-1\"", ka, err) == 0 && ka.indefinite, "ka \"-1\"");
	CHECK(parse_ka("\"-1m\"", ka, err) == 0 && ka.indefinite, "ka \"-1m\"");
	CHECK(parse_ka("\"5m\"", ka, err) == 0 && ka.duration_sec == 300u, "ka \"5m\"");
	CHECK(parse_ka("\"1.5h\"", ka, err) == 0 && ka.duration_sec == 5400u, "ka \"1.5h\"");
	CHECK(parse_ka("\"1h30m15s\"", ka, err) == 0 && ka.duration_sec == 5415u, "ka compound");
	CHECK(parse_ka("\"500ms\"", ka, err) == 0 && ka.duration_sec == 1u, "ka 500ms ceil to 1s");
	CHECK(parse_ka("\"250\xC2\xB5s\"", ka, err) == 0 && ka.duration_sec == 1u, "ka micro-sign us");
	CHECK(parse_ka("\"250\xCE\xBCs\"", ka, err) == 0 && ka.duration_sec == 1u, "ka greek mu us");
	CHECK(parse_ka("\"120\"", ka, err) == 0 && ka.duration_sec == 120u, "ka plain string secs");

	/* Invalid values */
	CHECK(parse_ka("true", ka, err) != 0, "bool rejected");
	CHECK(parse_ka("\"\"", ka, err) != 0, "empty string rejected");
	CHECK(parse_ka("\"abc\"", ka, err) != 0, "garbage string rejected");
	CHECK(parse_ka("\"5d\"", ka, err) != 0, "unsupported unit rejected");
	CHECK(parse_ka("99999999", ka, err) != 0, "overflow >1y rejected");

	/* Chat & generate empty lifecycle + keep_alive */
	{
		JsonValue cj;
		CHECK(json_parse(R"({"model":"qwen","keep_alive":0})", cj) == 0, "chat unload json");
		OllamaChatRequest cr;
		CHECK(parse_ollama_chat_request(cj, cr, err) == 0 && cr.is_lifecycle_only &&
		              cr.keep_alive.present && cr.keep_alive.unload_now,
		      "chat empty lifecycle unload");
	}
	{
		JsonValue gj;
		CHECK(json_parse(R"({"model":"qwen","prompt":"","keep_alive":"10m"})", gj) == 0, "gen load json");
		OllamaGenerateRequest gr;
		CHECK(parse_ollama_generate_request(gj, gr, err) == 0 && gr.is_lifecycle_only &&
		              gr.keep_alive.present && gr.keep_alive.duration_sec == 600u,
		      "generate empty lifecycle load");
	}
	{
		JsonValue ej;
		CHECK(json_parse(R"({"model":"qwen","input":"hi","keep_alive":"2m"})", ej) == 0, "embed json");
		OllamaEmbedRequest er;
		CHECK(parse_ollama_embed_request(ej, false, er, err) == 0 &&
		              er.keep_alive.present && er.keep_alive.duration_sec == 120u,
		      "embed keep_alive");
	}

	/* expires_at in format_ollama_ps */
	{
		OllamaModelEntry pe;
		pe.name = "qwen";
		pe.expires_at = "2026-12-16T18:30:00.000000000Z";
		JsonValue psj;
		CHECK(json_parse(format_ollama_ps({pe}), psj) == 0 &&
		              psj["models"].as_array()[0]["expires_at"].as_string() ==
		                      "2026-12-16T18:30:00.000000000Z",
		      "format_ollama_ps includes expires_at");
	}

	/* Lifecycle parsers: pull, delete, copy, create (JSON + Modelfile) */
	{
		JsonValue pj;
		CHECK(json_parse(R"({"model":"mlx-community/Qwen3-4B-4bit","stream":false})", pj) == 0,
		      "pull json");
		OllamaPullRequest pr;
		CHECK(parse_ollama_pull_request(pj, pr, err) == 0 &&
		              pr.model == "mlx-community/Qwen3-4B-4bit" && !pr.stream,
		      "parse_ollama_pull_request");

		JsonValue pstat;
		CHECK(json_parse(format_ollama_pull_status("downloading", "sha256:abc", 1000u, 250u), pstat) == 0 &&
		              pstat["status"].as_string() == "downloading" &&
		              pstat["digest"].as_string() == "sha256:abc" &&
		              pstat["total"].as_int() == 1000 && pstat["completed"].as_int() == 250,
		      "format_ollama_pull_status");

		JsonValue stj;
		CHECK(json_parse(format_ollama_status("success"), stj) == 0 &&
		              stj["status"].as_string() == "success",
		      "format_ollama_status");
	}
	{
		JsonValue dj;
		CHECK(json_parse(R"({"name":"custom-a"})", dj) == 0, "delete legacy name");
		OllamaDeleteRequest dr;
		CHECK(parse_ollama_delete_request(dj, dr, err) == 0 && dr.model == "custom-a",
		      "parse delete");
	}
	{
		JsonValue cpj;
		CHECK(json_parse(R"({"source":"qwen","destination":"qwen-copy"})", cpj) == 0, "copy json");
		OllamaCopyRequest cpr;
		CHECK(parse_ollama_copy_request(cpj, cpr, err) == 0 && cpr.source == "qwen" &&
		              cpr.destination == "qwen-copy",
		      "parse copy");
	}
	{
		JsonValue crj;
		CHECK(json_parse(R"({
			"model": "coder-fast",
			"modelfile": "# comment\nFROM qwen\nSYSTEM \"\"\"Be brief.\nLine 2.\"\"\"\nPARAMETER temperature 0.7\nPARAMETER num_predict 256\nPARAMETER think false\nADAPTER sql\n",
			"parameters": {"temperature": 0.2, "top_p": 0.9},
			"stream": false
		})", crj) == 0, "create json");
		OllamaCreateRequest crt;
		CHECK(parse_ollama_create_request(crj, crt, err) == 0 &&
		              crt.model == "coder-fast" && crt.from == "qwen" &&
		              crt.system == "Be brief.\nLine 2." &&
		              std::fabs(crt.options.temperature - 0.2f) < 1e-5f &&
		              std::fabs(crt.options.top_p - 0.9f) < 1e-5f &&
		              crt.options.num_predict == 256 &&
		              crt.enable_thinking.has_value() && !*crt.enable_thinking &&
		              crt.adapters.size() == 1u && crt.adapters[0] == "sql" && !crt.stream,
		      "parse_ollama_create_request merges modelfile and structured JSON");

		/* Multi-line MESSAGE with directive-like body lines must not overwrite FROM or fail */
		JsonValue msg_mf;
		CHECK(json_parse(R"({
			"model": "msg-test",
			"modelfile": "FROM qwen\nMESSAGE assistant \"\"\"From now on\nPARAMETER temperature bogus\n\"\"\"\nPARAMETER temperature 0.3\n"
		})", msg_mf) == 0, "multiline MESSAGE json");
		OllamaCreateRequest msg_out;
		CHECK(parse_ollama_create_request(msg_mf, msg_out, err) == 0 &&
		              msg_out.from == "qwen" &&
		              std::fabs(msg_out.options.temperature - 0.3f) < 1e-5f,
		      "multi-line MESSAGE body is skipped safely");

		/* Unterminated triple quote rejected */
		JsonValue bad_mf;
		CHECK(json_parse(R"({"model":"bad","modelfile":"FROM qwen\nSYSTEM \"\"\"unterminated"})",
		                 bad_mf) == 0,
		      "bad modelfile json");
		OllamaCreateRequest bad_out;
		CHECK(parse_ollama_create_request(bad_mf, bad_out, err) != 0,
		      "unterminated triple-quoted modelfile rejected");
	}
	std::printf("[PASS] ollama_keep_alive_and_lifecycle_parsers\n");
}

int main()
{
	test_ollama_parse_chat();
	test_ollama_parse_generate_and_embed();
	test_ollama_formatters();
	test_keep_alive_and_lifecycle_parsers();

	const fs::path tmp =
		fs::temp_directory_path() / ("cinder_ollama_test_" + std::to_string(getpid()));
	fs::remove_all(tmp);
	struct TmpGuard {
		const fs::path &dir;
		~TmpGuard()
		{
			std::error_code ec;
			fs::remove_all(dir, ec);
		}
	} guard{tmp};
	const fs::path scope_dir = tmp / "scope";
	fs::create_directories(scope_dir);
	::setenv("CINDER_SCOPE_DIR", scope_dir.c_str(),
	         1); /* keep every server off the user's live scope store */

	test_ollama_metadata_routes(tmp);
	test_ollama_chat_generate_parity(tmp);
	test_ollama_think_control(tmp);
	test_ollama_tools(tmp);
	test_ollama_format(tmp);
	test_ollama_options_wire(tmp);
	test_ollama_embeddings(tmp);
	test_ollama_auth_and_limits(tmp);
	test_ollama_cors_and_disconnect(tmp);

	if (g_fails != 0) {
		std::fprintf(stderr, "%d check(s) failed\n", g_fails);
		return 1;
	}
	std::printf("ALL TESTS PASSED\n");
	return 0;
}
