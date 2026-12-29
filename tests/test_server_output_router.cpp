/*
 * Cinder Unit Tests: tests/test_server_output_router.cpp
 *
 * Offline ASan/UBSan zero-socket unit tests for:
 *   - engine/server_output_router.{h,cpp}: multi-choice (n = 2) split UTF-8,
 *     <think> reasoning split, tool call parsing, X-Scope-Edit prefix priming,
 *     ordered logprob forwarding, and all 4 protocol sinks (OpenAI chat,
 *     Anthropic, Responses, Ollama).
 *   - engine/server_work_queue.h: ServeJobQueue<Job> admission, queue-full
 *     rejection, exclusive-pause rejection, cancel-sweep removal, disconnect
 *     cancellation during 25 ms poll, and atomic fail_all drain.
 */
#include "server/routes/server_anthropic.h"
#include "server/routes/server_ollama.h"
#include "server/routes/server_openai.h"
#include "server/server_output_router.h"
#include "server/routes/server_responses.h"
#include "server/server_work_queue.h"

#include "base/json.h"
#include "text/tokenizer.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define CHECK_MSG(cond, msg)                                                                       \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s -- %s\n", __FILE__, __LINE__, #cond,  \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct TempDir {
	std::string path;
	TempDir()
	{
		std::string tmpl = "/tmp/cinder_test_output_router_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *res = ::mkdtemp(buf.data());
		if (res)
			path = res;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

bool make_tiny_tokenizer(Tokenizer &tok, const std::string &dir)
{
	{
		std::ofstream f(dir + "/tokenizer.json");
		f << R"({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {
      "<unk>": 0,
      "<s>": 1,
      "</s>": 2,
      "<think>": 3,
      "pre": 4,
      " ": 5,
      "thought": 6,
      "</think>": 7,
      "hello": 8,
      "world": 9
    },
    "merges": []
  }
})";
	}
	{
		std::ofstream f(dir + "/tokenizer_config.json");
		f << R"({
  "bos_token": "<s>",
  "eos_token": "</s>",
  "unk_token": "<unk>"
})";
	}
	std::string err;
	return tok.load_from_hf_json(dir, &err) == 0;
}

std::vector<ToolFunction> sample_tools()
{
	ToolFunction tf;
	tf.name = "get_weather";
	tf.description = "Get weather for a city";
	tf.has_parameters = true;
	std::string err;
	CHECK(json_parse(R"({"type":"object","properties":{"city":{"type":"string"}}})",
	                 tf.parameters, &err) == 0);
	return {tf};
}

void test_router_multichoice_utf8_reasoning_tools_logprobs(const Tokenizer &tok)
{
	const std::vector<ToolFunction> tools = sample_tools();

	struct ChoiceAcc {
		std::string reasoning;
		std::string text;
		std::vector<ParsedToolCall> calls;
		std::vector<OpenAiLogprobItem> logprobs;
	};
	std::vector<ChoiceAcc> acc(2u);

	ServerOutputRouter router(
		2u, /*split_reasoning=*/true, /*tools_active=*/true, ToolCallFormat::Hermes, &tools,
		/*well_formed=*/false, /*parallel_calls=*/false,
		ServerOutputRouter::Sink{
			[&](uint32_t ci, const std::string &r) { acc[ci].reasoning.append(r); },
			[&](uint32_t ci, const std::string &t) { acc[ci].text.append(t); },
			[&](uint32_t ci, const ParsedToolCall &c) { acc[ci].calls.push_back(c); },
			[&](uint32_t ci, OpenAiLogprobItem lp) {
				acc[ci].logprobs.push_back(std::move(lp));
			}});
	CHECK(router.num_choices() == 2u);

	/* Choice 0: split UTF-8 inside <think>, answer text, plus 2 tool calls (parallel_calls=false caps to 1). */
	/* Choice 1: independent state, split 4-byte emoji UTF-8 across feeds + trailing invalid UTF-8 byte at EOF. */
	router.feed_logprob(0u, OpenAiLogprobItem{3, -0.1f, {{3, -0.1f}}});
	router.feed(0u, "<thi");
	router.feed_logprob(1u, OpenAiLogprobItem{8, -0.2f, {{8, -0.2f}}});
	router.feed(1u, "ok ");

	router.feed_logprob(0u, OpenAiLogprobItem{6, -0.3f, {{6, -0.3f}}});
	router.feed(0u, "nk>\xe4\xb8"); /* incomplete 3-byte UTF-8 for "中" */
	CHECK(acc[0].reasoning.empty());

	router.feed_logprob(1u, OpenAiLogprobItem{9, -0.4f, {{9, -0.4f}}});
	router.feed(1u, "\xf0\x9f"); /* incomplete 4-byte UTF-8 for U+1F600 */
	CHECK(acc[1].text == "ok ");

	router.feed_logprob(0u, OpenAiLogprobItem{7, -0.5f, {{7, -0.5f}}});
	router.feed(0u, "\xad");
	router.feed(0u, "</think>\nHi ");
	router.feed(1u, "\x98\x80"); /* completes U+1F600 */
	CHECK(acc[1].text == "ok \xf0\x9f\x98\x80");

	router.feed(0u, "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}"
	                "\n</tool_call>");
	router.feed(0u, "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}"
	                "\n</tool_call>");
	router.feed(1u, "\xc3"); /* incomplete UTF-8 lead byte flushed at finish() -> U+FFFD */

	router.finish();

	CHECK_MSG(acc[0].reasoning == "中", acc[0].reasoning);
	CHECK_MSG(acc[0].text == "Hi ", acc[0].text);
	CHECK(acc[0].calls.size() == 1u);
	CHECK(router.tool_calls(0u) == 1u);
	CHECK(acc[0].calls[0].name == "get_weather");
	CHECK(acc[0].calls[0].arguments.find("Rome") != std::string::npos);
	CHECK(router.reasoning_tokens(0u) >= 1u);

	CHECK(acc[1].reasoning.empty());
	CHECK_MSG(acc[1].text == "ok \xf0\x9f\x98\x80\xef\xbf\xbd", acc[1].text);
	CHECK(acc[1].calls.empty());
	CHECK(router.tool_calls(1u) == 0u);
	CHECK(router.reasoning_tokens(1u) == 0u);

	/* Verify ordered per-choice logprob forwarding and OpenAI JSON/chunk formatting. */
	CHECK(acc[0].logprobs.size() == 3u);
	CHECK(acc[0].logprobs[0].token_id == 3 && acc[0].logprobs[1].token_id == 6 &&
	      acc[0].logprobs[2].token_id == 7);
	CHECK(acc[1].logprobs.size() == 2u);
	CHECK(acc[1].logprobs[0].token_id == 8 && acc[1].logprobs[1].token_id == 9);

	std::vector<OpenAiChatChoice> chat_choices(2u);
	for (uint32_t ci = 0u; ci < 2u; ci++) {
		chat_choices[ci].index = ci;
		chat_choices[ci].reasoning_content = acc[ci].reasoning;
		chat_choices[ci].content = acc[ci].text;
		chat_choices[ci].tool_calls = acc[ci].calls;
		if (!acc[ci].calls.empty())
			chat_choices[ci].tool_call_ids.push_back("call_test_0");
		chat_choices[ci].finish_reason = acc[ci].calls.empty() ? "stop" : "tool_calls";
		chat_choices[ci].include_logprobs = true;
		chat_choices[ci].logprobs = acc[ci].logprobs;
	}
	OpenAiUsage usage{};
	usage.prompt_tokens = 4u;
	usage.completion_tokens = 5u;
	const std::string resp_str = format_openai_chat_completion_response(
		"chatcmpl-test", 1234, "test-model", chat_choices, usage, tok);
	JsonValue resp_json;
	std::string perr;
	CHECK(json_parse(resp_str, resp_json, &perr) == 0);
	CHECK(resp_json["choices"].as_array().size() == 2u);
	CHECK(resp_json["choices"].as_array()[0]["message"]["reasoning_content"].as_string() ==
	      "中");
	CHECK(resp_json["choices"].as_array()[0]["logprobs"]["content"].as_array().size() == 3u);
	CHECK(resp_json["choices"].as_array()[1]["logprobs"]["content"].as_array().size() == 2u);
}

void test_router_scope_edit_priming_and_protocol_sinks(const Tokenizer &tok)
{
	const std::vector<ToolFunction> tools = sample_tools();
	/* Edit prefix: "<think>" (3), "pre" (4), " " (5) -> puts parser inside InThink without emitting. */
	const std::vector<int32_t> prefix = {3, 4, 5, 2}; /* includes EOS 2 which prime() skips */

	/* 1. Anthropic sink */
	{
		AnthropicMessageBuilder builder("msg_test", "test-model", /*stream=*/false, 4u);
		ServerOutputRouter router(
			/*split_reasoning=*/true, /*tools_active=*/true, ToolCallFormat::Hermes,
			&tools, /*well_formed=*/false, /*parallel_calls=*/true,
			ServerOutputRouter::SingleSink{
				[&](const std::string &t) { (void)builder.add_thinking(t); },
				[&](const std::string &t) { (void)builder.add_text(t); },
				[&](const ParsedToolCall &c) {
					(void)builder.add_tool_use("toolu_1", c.name, c.arguments);
				},
				{}});
		router.prime(tok, prefix);
		CHECK(router.reasoning_tokens() == 0u);
		router.feed("thought");
		router.feed("</think>\nanswer ");
		router.feed("<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":"
		            "\"NYC\"}}\n</tool_call>");
		router.finish();
		CHECK(router.reasoning_tokens() == 1u);
		CHECK(router.tool_calls() == 1u);
		(void)builder.finish("tool_use", "", anthropic_usage(4u, 0u, 0u, 5u));
		const std::string msg_json = format_anthropic_message_response(
			builder.id(), "test-model", builder.blocks(), "tool_use", "",
			anthropic_usage(4u, 0u, 0u, 5u));
		JsonValue j;
		std::string perr;
		CHECK(json_parse(msg_json, j, &perr) == 0);
		CHECK(j["content"].as_array().size() == 3u);
		CHECK(j["content"].as_array()[0]["thinking"].as_string() == "thought");
		CHECK(j["content"].as_array()[1]["text"].as_string() == "answer ");
		CHECK(j["content"].as_array()[2]["type"].as_string() == "tool_use");
	}

	/* 2. OpenAI Responses sink */
	{
		ResponsesBuilder builder("resp_test", "test-model", 100, JsonValue::make_object(),
		                         /*stream=*/false);
		ServerOutputRouter router(
			/*split_reasoning=*/true, /*tools_active=*/true, ToolCallFormat::Hermes,
			&tools, /*well_formed=*/false, /*parallel_calls=*/true,
			ServerOutputRouter::SingleSink{
				[&](const std::string &t) { (void)builder.add_reasoning(t); },
				[&](const std::string &t) { (void)builder.add_text(t); },
				[&](const ParsedToolCall &c) {
					(void)builder.add_function_call("call_resp_1", c.name,
			                                                c.arguments);
				},
				{}});
		router.prime(tok, prefix);
		router.feed("step");
		router.feed("</think>\nok ");
		router.feed("<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"LA\"}"
		            "}\n</tool_call>");
		router.finish();
		CHECK(router.reasoning_tokens() == 1u);
		CHECK(router.tool_calls() == 1u);
		(void)builder.finish(false, responses_usage(4u, 0u, 5u, router.reasoning_tokens()));
		JsonValue j;
		std::string perr;
		CHECK(json_parse(builder.response_json(), j, &perr) == 0);
		CHECK(j["output"].as_array().size() == 3u);
		CHECK(j["usage"]["output_tokens_details"]["reasoning_tokens"].as_int() == 1);
	}

	/* 3. Ollama sink */
	{
		OllamaChunk whole;
		ServerOutputRouter router(
			/*split_reasoning=*/true, /*tools_active=*/true, ToolCallFormat::Hermes,
			&tools, /*well_formed=*/false, /*parallel_calls=*/true,
			ServerOutputRouter::SingleSink{
				[&](const std::string &t) { whole.thinking += t; },
				[&](const std::string &t) { whole.content += t; },
				[&](const ParsedToolCall &tc) { whole.tool_calls.push_back(tc); },
				{}});
		router.prime(tok, prefix);
		router.feed("deep");
		router.feed("</think>\ndone ");
		router.feed("<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}"
		            "}\n</tool_call>");
		router.finish();
		CHECK(router.reasoning_tokens() == 1u);
		whole.done = true;
		whole.model = "test-model";
		const std::string nd = format_ollama_chat_chunk(whole);
		JsonValue j;
		std::string perr;
		CHECK(json_parse(nd, j, &perr) == 0);
		CHECK(j["message"]["thinking"].as_string() == "deep");
		CHECK(j["message"]["content"].as_string() == "done ");
		CHECK(j["message"]["tool_calls"].as_array().size() == 1u);
	}
}

void test_router_combined_reasoning_content_sse_boundary(const Tokenizer &tok)
{
	const std::vector<ToolFunction> tools = sample_tools();

	/* 1. Streaming boundary without tools: "x</think>answer" emits ONE combined SSE chunk with pending logprobs */
	{
		std::vector<OpenAiLogprobItem> lp_pending;
		std::vector<JsonValue> chunks;
		bool sent_role = false;

		auto emit_delta = [&](const std::string &r, const std::string &t,
		                      const JsonValue *tc = nullptr) {
			const bool send_role = !sent_role;
			sent_role = true;
			chunks.push_back(make_openai_chat_chunk(
				"chatcmpl-boundary", 1234, "test-model", 0u, send_role, r, t,
				nullptr, nullptr, tc, &tok, &lp_pending));
			lp_pending.clear();
		};

		ServerOutputRouter::Sink sink;
		sink.delta = [&](uint32_t, const std::string &r, const std::string &t) {
			emit_delta(r, t);
		};
		sink.logprob = [&](uint32_t, OpenAiLogprobItem lp) {
			lp_pending.push_back(std::move(lp));
		};

		ServerOutputRouter router(1u, /*split_reasoning=*/true, /*tools_active=*/false,
		                          ToolCallFormat::Hermes, nullptr, /*well_formed=*/false,
		                          /*parallel_calls=*/true, std::move(sink));

		router.feed_logprob(0u, OpenAiLogprobItem{3, -0.1f, {{3, -0.1f}, {4, -1.2f}}});
		router.feed(0u, "<think>pre");
		CHECK(chunks.size() == 1u);
		CHECK(lp_pending.empty());
		CHECK(chunks[0]["choices"]
		              .as_array()[0]["delta"]["reasoning_content"]
		              .as_string() == "pre");
		CHECK(chunks[0]["choices"].as_array()[0]["logprobs"]["content"].as_array().size() ==
		      1u);

		/* Single token crosses </think> into answer content: must emit ONE chunk with both fields + its logprob */
		router.feed_logprob(0u, OpenAiLogprobItem{7, -0.25f, {{7, -0.25f}, {8, -0.9f}}});
		router.feed(0u, "x</think>answer");
		CHECK(chunks.size() == 2u);
		CHECK(lp_pending.empty());
		{
			JsonValue &ch = chunks[1]["choices"].as_array()[0];
			JsonValue &delta = ch["delta"];
			CHECK(delta.find("reasoning_content") != nullptr &&
			      delta["reasoning_content"].as_string() == "x");
			CHECK(delta.find("content") != nullptr &&
			      delta["content"].as_string() == "answer");
			CHECK(ch.find("logprobs") != nullptr);
			auto &arr = ch["logprobs"]["content"].as_array();
			CHECK(arr.size() == 1u);
			CHECK(arr[0]["token"].as_string() == "</think>");
			CHECK(arr[0]["top_logprobs"].as_array().size() == 2u);
		}

		/* Subsequent token gets only its own logprob, no split/duplicate chunk */
		router.feed_logprob(0u, OpenAiLogprobItem{8, -0.05f, {{8, -0.05f}}});
		router.feed(0u, "!");
		CHECK(chunks.size() == 3u);
		CHECK(lp_pending.empty());
		{
			JsonValue &ch = chunks[2]["choices"].as_array()[0];
			CHECK(ch["delta"].find("reasoning_content") == nullptr);
			CHECK(ch["delta"]["content"].as_string() == "!");
			auto &arr = ch["logprobs"]["content"].as_array();
			CHECK(arr.size() == 1u);
			CHECK(arr[0]["token"].as_string() == "hello");
		}
		router.finish(0u);
		CHECK(chunks.size() == 3u);
	}

	/* 2. Streaming boundary with tools_active=true: reasoning + answer emitted together before tool_calls */
	{
		std::vector<OpenAiLogprobItem> lp_pending;
		std::vector<JsonValue> chunks;
		bool sent_role = false;

		auto emit_delta = [&](const std::string &r, const std::string &t,
		                      const JsonValue *tc = nullptr) {
			const bool send_role = !sent_role;
			sent_role = true;
			chunks.push_back(make_openai_chat_chunk(
				"chatcmpl-boundary-tools", 1234, "test-model", 0u, send_role, r, t,
				nullptr, nullptr, tc, &tok, &lp_pending));
			lp_pending.clear();
		};

		ServerOutputRouter::Sink sink;
		sink.delta = [&](uint32_t, const std::string &r, const std::string &t) {
			emit_delta(r, t);
		};
		sink.tool_call = [&](uint32_t, const ParsedToolCall &c) {
			JsonValue arr = JsonValue::make_array();
			arr.push_back(format_openai_tool_call(c, "call_b_0", 0));
			emit_delta("", "", &arr);
		};
		sink.logprob = [&](uint32_t, OpenAiLogprobItem lp) {
			lp_pending.push_back(std::move(lp));
		};

		ServerOutputRouter router(1u, /*split_reasoning=*/true, /*tools_active=*/true,
		                          ToolCallFormat::Hermes, &tools, /*well_formed=*/false,
		                          /*parallel_calls=*/true, std::move(sink));

		router.feed(0u, "<think>");
		router.feed_logprob(0u, OpenAiLogprobItem{7, -0.3f, {{7, -0.3f}}});
		router.feed(0u, "y</think>ok "
		                "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":"
		                "\"Berlin\"}}\n</tool_call>");
		router.finish(0u);

		CHECK(chunks.size() == 2u);
		{
			JsonValue &ch0 = chunks[0]["choices"].as_array()[0];
			CHECK(ch0["delta"]["reasoning_content"].as_string() == "y");
			CHECK(ch0["delta"]["content"].as_string() == "ok ");
			CHECK(ch0["logprobs"]["content"].as_array().size() == 1u);
		}
		{
			JsonValue &ch1 = chunks[1]["choices"].as_array()[0];
			CHECK(ch1["delta"]["tool_calls"].as_array().size() == 1u);
			CHECK(ch1.find("logprobs") == nullptr);
		}
	}
}

void test_serve_job_queue_lifecycle()
{
	struct TestJob : public QueuedJobBase {
		int id = 0;
		bool failed_hooked = false;
		void on_fail_locked() override
		{
			failed_hooked = true;
		}
	};

	ServeJobQueue<TestJob> q;
	ServeQueuePolicy policy;
	policy.max_queue = 2u;

	/* 1. Admission and queue-full rejection */
	auto j1 = std::make_shared<TestJob>();
	j1->id = 1;
	auto j2 = std::make_shared<TestJob>();
	j2->id = 2;
	auto j3 = std::make_shared<TestJob>();
	j3->id = 3;

	std::string reject_msg;
	CHECK(q.admit_or_reject(j1, policy, reject_msg) == QueueAdmitStatus::Admitted);
	CHECK(q.admit_or_reject(j2, policy, reject_msg) == QueueAdmitStatus::Admitted);
	CHECK(q.admit_or_reject(j3, policy, reject_msg) == QueueAdmitStatus::QueueFull);
	CHECK(reject_msg == "inference queue full");

	/* Multi-job oversized batch rejection */
	std::vector<std::shared_ptr<TestJob>> big_batch = {j1, j2, j3};
	CHECK(q.admit_or_reject_many(big_batch, policy, reject_msg) == QueueAdmitStatus::QueueFull);
	CHECK(reject_msg == "requested n exceeds server --max-queue");

	/* 2. Exclusive-pause and not-ready rejections */
	ServeQueuePolicy paused_policy;
	paused_policy.exclusive_paused = true;
	paused_policy.pause_reason = "paused for scope learn";
	CHECK(q.admit_or_reject(j3, paused_policy, reject_msg) == QueueAdmitStatus::Paused);
	CHECK(reject_msg == "paused for scope learn");

	ServeQueuePolicy not_ready_policy;
	not_ready_policy.ready = false;
	CHECK(q.admit_or_reject(j3, not_ready_policy, reject_msg) == QueueAdmitStatus::NotReady);
	CHECK(reject_msg == "server shutting down");

	/* 3. Cancel-sweep removal */
	j1->cancel_flag.store(true, std::memory_order_relaxed);
	const size_t swept = q.sweep_cancelled("request cancelled while queued");
	CHECK(swept == 1u);
	CHECK(j1->done && j1->rc == -ECANCELED && j1->failed_hooked);
	CHECK(j1->err == "request cancelled while queued");
	CHECK(!j2->done);

	/* 4. Disconnect cancellation during 25 ms poll */
	std::atomic<bool> peer_gone{false};
	std::thread worker([&]() {
		std::this_thread::sleep_for(std::chrono::milliseconds(15));
		peer_gone.store(true, std::memory_order_release);
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (!j2->cancel_flag.load(std::memory_order_relaxed) &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		CHECK(j2->cancel_flag.load(std::memory_order_relaxed));
		{
			std::lock_guard<std::mutex> lk(j2->mu);
			j2->rc = -ECANCELED;
			j2->err = "disconnected";
			j2->done = true;
		}
		j2->notify_waiters();
	});
	q.wait_for_completion_with_disconnect(
		j2, [&]() { return peer_gone.load(std::memory_order_acquire); },
		std::chrono::milliseconds(25));
	worker.join();
	CHECK(j2->done && j2->cancel_flag.load(std::memory_order_relaxed) && j2->rc == -ECANCELED);
	CHECK(q.sweep_cancelled("disconnected") == 1u);

	/* 5. Atomic fail_all drain */
	auto j4 = std::make_shared<TestJob>();
	auto j5 = std::make_shared<TestJob>();
	CHECK(q.admit_or_reject(j4, policy, reject_msg) == QueueAdmitStatus::Admitted);
	CHECK(q.admit_or_reject(j5, policy, reject_msg) == QueueAdmitStatus::Admitted);
	const size_t failed = q.fail_all("server shutting down");
	CHECK(failed == 2u);
	CHECK(j4->done && j4->rc == -ECANCELED && j4->err == "server shutting down" &&
	      j4->failed_hooked);
	CHECK(j5->done && j5->rc == -ECANCELED && j5->err == "server shutting down" &&
	      j5->failed_hooked);
	CHECK(q.fail_all("server shutting down") == 0u);

	/* 6. Streaming wait_for_stream_with_disconnect: drains chunks and cancels on callback failure */
	struct StreamJob : public QueuedJobBase {
		std::deque<std::string> chunks;
	};
	ServeJobQueue<StreamJob> sq;
	auto sj = std::make_shared<StreamJob>();
	CHECK(sq.admit_or_reject(sj, policy, reject_msg) == QueueAdmitStatus::Admitted);
	std::vector<std::string> received;
	std::thread stream_worker([&]() {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		{
			std::lock_guard<std::mutex> lk(sj->mu);
			sj->chunks.push_back("a");
			sj->chunks.push_back("b");
		}
		sj->notify_waiters();
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (!sj->cancel_flag.load(std::memory_order_relaxed) &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		CHECK(sj->cancel_flag.load(std::memory_order_relaxed));
		{
			std::lock_guard<std::mutex> lk(sj->mu);
			sj->rc = -ECANCELED;
			sj->done = true;
		}
		sj->notify_waiters();
	});
	std::deque<std::string> local_chunks;
	sq.wait_for_stream_with_disconnect(
		sj,
		[&](StreamJob &j) {
			local_chunks.clear();
			local_chunks.swap(j.chunks);
			return !local_chunks.empty();
		},
		[&]() -> bool {
			for (const std::string &c : local_chunks)
				received.push_back(c);
			return false; /* simulate client write failure -> triggers cancellation */
		},
		[]() { return true; }, []() { return false; }, std::chrono::milliseconds(15));
	stream_worker.join();
	CHECK(received.size() == 2u && received[0] == "a" && received[1] == "b");
	CHECK(sj->done && sj->cancel_flag.load(std::memory_order_relaxed));
}

} /* namespace */

int main()
{
	TempDir tmp;
	CHECK(!tmp.path.empty());
	Tokenizer tok;
	CHECK(make_tiny_tokenizer(tok, tmp.path));

	test_router_multichoice_utf8_reasoning_tools_logprobs(tok);
	test_router_scope_edit_priming_and_protocol_sinks(tok);
	test_router_combined_reasoning_content_sse_boundary(tok);
	test_serve_job_queue_lifecycle();

	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED %d checks in test_server_output_router\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_server_output_router (multi-choice "
	            "UTF-8/reasoning/tools/logprobs/Scope-Edit + ServeJobQueue lifecycle)\n");
	return 0;
}
