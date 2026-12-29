/*
 * Cinder WS-6A: tests/test_responses_store.cpp
 *
 * Offline + ASan unit tests for engine/responses_store.{h,cpp}.
 */
#include "server/responses_store.h"

#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace cinder;

namespace {

std::atomic<int> g_failures{0};

#define CHECK(cond)                                                                          \
	do {                                                                                 \
		if (!(cond)) {                                                               \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failures++;                                                        \
		}                                                                            \
	} while (0)

StoredResponseRecord make_record(const std::string &id,
				 size_t approx_bytes = 0u,
				 const std::string &prev_id = "",
				 const std::string &model = "qwen3-8b")
{
	StoredResponseRecord rec;
	rec.id                   = id;
	rec.previous_response_id = prev_id;
	rec.model                = model;
	rec.created_at           = 1000;
	rec.response_json        = "{\"id\":\"" + id + "\",\"status\":\"completed\"}";
	rec.approx_bytes         = approx_bytes;
	return rec;
}

void test_round_trip_and_auto_bytes()
{
	ResponsesStoreConfig cfg;
	cfg.max_entries = 16u;
	cfg.max_bytes   = 1024u * 1024u;
	cfg.ttl_sec     = 60u;
	ResponsesStore store(cfg);

	CHECK(store.enabled());
	CHECK(store.size() == 0u);
	CHECK(store.bytes() == 0u);
	CHECK(store.get("missing", 1000) == nullptr);
	CHECK(store.get("", 1000) == nullptr);

	/* Empty id rejected */
	CHECK(!store.put(make_record(""), 1000));
	CHECK(store.size() == 0u);

	StoredResponseRecord rec = make_record("resp_1", 0u, "resp_0", "gpt-test");
	ChatMessage sys;
	sys.role    = "system";
	sys.content = "You are concise.";
	ChatMessage asst;
	asst.role              = "assistant";
	asst.reasoning_content = "thinking step";
	asst.tool_calls.push_back(ChatToolCall{"call_1", "lookup", "{\"q\":\"cinder\"}"});
	rec.conversation_messages = {sys, asst};

	JsonValue item = JsonValue::make_object();
	item["type"]   = "message";
	item["role"]   = "user";
	JsonValue arr  = JsonValue::make_array();
	arr.push_back(JsonValue("hello"));
	item["content"] = std::move(arr);
	rec.input_items.push_back(std::move(item));

	CHECK(store.put(rec, 1000));
	CHECK(store.size() == 1u);
	CHECK(store.bytes() > sizeof(StoredResponseRecord));

	auto got = store.get("resp_1", 1010);
	CHECK(got != nullptr);
	CHECK(got->id == "resp_1");
	CHECK(got->previous_response_id == "resp_0");
	CHECK(got->model == "gpt-test");
	CHECK(got->created_at == 1000);
	CHECK(got->expires_at == 1060);
	CHECK(got->approx_bytes == store.bytes());
	CHECK(got->conversation_messages.size() == 2u);
	CHECK(got->conversation_messages[1].reasoning_content == "thinking step");
	CHECK(got->conversation_messages[1].tool_calls.size() == 1u);
	CHECK(got->conversation_messages[1].tool_calls[0].name == "lookup");
	CHECK(got->input_items.size() == 1u);
	CHECK(got->input_items[0].find("type")->as_string() == "message");
}

void test_lru_max_entries_and_touch_refresh()
{
	ResponsesStoreConfig cfg;
	cfg.max_entries = 3u;
	cfg.max_bytes   = 1024u * 1024u;
	cfg.ttl_sec     = 100u;
	ResponsesStore store(cfg);

	CHECK(store.put(make_record("a", 64u), 10));
	CHECK(store.put(make_record("b", 64u), 11));
	CHECK(store.put(make_record("c", 64u), 12));
	CHECK(store.size() == 3u);

	/* Touch "a" so order becomes MRU: a, c, b :LRU */
	CHECK(store.get("a", 13) != nullptr);

	/* Inserting "d" must evict "b", keeping "a" and "c" */
	CHECK(store.put(make_record("d", 64u), 14));
	CHECK(store.size() == 3u);
	CHECK(store.bytes() == 192u);
	CHECK(store.get("b", 15) == nullptr);
	CHECK(store.get("a", 15) != nullptr);
	CHECK(store.get("c", 15) != nullptr);
	CHECK(store.get("d", 15) != nullptr);
}

void test_max_bytes_eviction_and_oversized_rejection()
{
	ResponsesStoreConfig cfg;
	cfg.max_entries = 100u;
	cfg.max_bytes   = 1000u;
	cfg.ttl_sec     = 100u;
	ResponsesStore store(cfg);

	CHECK(store.put(make_record("a", 400u), 10));
	CHECK(store.put(make_record("b", 400u), 11));
	CHECK(store.size() == 2u);
	CHECK(store.bytes() == 800u);

	/* Oversized single entry (> max_bytes) must fail without disturbing existing entries */
	CHECK(!store.put(make_record("huge", 1001u), 12));
	CHECK(store.size() == 2u);
	CHECK(store.bytes() == 800u);
	CHECK(store.get("a", 12) != nullptr);
	CHECK(store.get("b", 12) != nullptr);

	/* Auto-sized oversized entry (> max_bytes) also fails cleanly */
	StoredResponseRecord big_auto = make_record("big_auto", 0u);
	big_auto.response_json.assign(1200u, 'x');
	CHECK(!store.put(std::move(big_auto), 12));
	CHECK(store.size() == 2u);
	CHECK(store.bytes() == 800u);

	/* Refresh "a" so "b" is LRU, then insert 500B "c" -> evicts "b", keeps "a" + "c" */
	CHECK(store.get("a", 13) != nullptr);
	CHECK(store.put(make_record("c", 500u), 14));
	CHECK(store.size() == 2u);
	CHECK(store.bytes() == 900u);
	CHECK(store.get("b", 15) == nullptr);
	CHECK(store.get("a", 15) != nullptr);
	CHECK(store.get("c", 15) != nullptr);

	/* Inserting 1000B "d" evicts both "a" and "c" */
	CHECK(store.put(make_record("d", 1000u), 16));
	CHECK(store.size() == 1u);
	CHECK(store.bytes() == 1000u);
	CHECK(store.get("d", 17) != nullptr);
}

void test_ttl_expiry_and_no_expiry()
{
	/* Finite TTL */
	{
		ResponsesStoreConfig cfg;
		cfg.max_entries = 2u;
		cfg.max_bytes   = 4096u;
		cfg.ttl_sec     = 10u;
		ResponsesStore store(cfg);

		CHECK(store.put(make_record("r1", 100u), 100)); /* expires_at = 110 */
		CHECK(store.get("r1", 109) != nullptr);
		CHECK(store.get("r1", 110) == nullptr);
		CHECK(store.size() == 0u);
		CHECK(store.bytes() == 0u);

		/*
		 * Put r1 at t=200 (expires 210), r2 at t=205 (expires 215).
		 * Touch r1 at t=206 so r1 is MRU and r2 is LRU.
		 * At t=212, r1 is expired while r2 is live; putting r3 must prune
		 * expired r1 rather than evicting live r2.
		 */
		CHECK(store.put(make_record("r1", 100u), 200));
		CHECK(store.put(make_record("r2", 100u), 205));
		CHECK(store.get("r1", 206) != nullptr);
		CHECK(store.put(make_record("r3", 100u), 212));
		CHECK(store.size() == 2u);
		CHECK(store.bytes() == 200u);
		CHECK(store.get("r1", 212) == nullptr);
		CHECK(store.get("r2", 212) != nullptr);
		CHECK(store.get("r3", 212) != nullptr);
	}

	/* ttl_sec == 0 => no expiry */
	{
		ResponsesStoreConfig cfg;
		cfg.max_entries = 4u;
		cfg.max_bytes   = 4096u;
		cfg.ttl_sec     = 0u;
		ResponsesStore store(cfg);

		CHECK(store.put(make_record("forever", 50u), 100));
		auto got = store.get("forever", 999999999LL);
		CHECK(got != nullptr);
		CHECK(got->expires_at == 0);
	}
}

void test_erase_clear_disabled_and_overwrite()
{
	/* Disabled configurations */
	{
		ResponsesStore zero_entries(ResponsesStoreConfig{0u, 4096u, 60u});
		CHECK(!zero_entries.enabled());
		CHECK(!zero_entries.put(make_record("x", 10u), 1));
		CHECK(zero_entries.get("x", 1) == nullptr);
		CHECK(zero_entries.size() == 0u);
		CHECK(zero_entries.bytes() == 0u);

		ResponsesStore zero_bytes(ResponsesStoreConfig{10u, 0u, 60u});
		CHECK(!zero_bytes.enabled());
		CHECK(!zero_bytes.put(make_record("x", 10u), 1));
		CHECK(zero_bytes.get("x", 1) == nullptr);
		CHECK(zero_bytes.size() == 0u);
		CHECK(zero_bytes.bytes() == 0u);
	}

	/* Erase, clear, and overwrite existing id */
	ResponsesStoreConfig cfg;
	cfg.max_entries = 4u;
	cfg.max_bytes   = 500u;
	cfg.ttl_sec     = 60u;
	ResponsesStore store(cfg);

	CHECK(store.put(make_record("a", 200u, "p0"), 10));
	CHECK(store.put(make_record("b", 200u, "p0"), 11));
	CHECK(store.size() == 2u);
	CHECK(store.bytes() == 400u);

	/* Overwrite "a" with 300B -> replaces cleanly and updates bytes + MRU */
	CHECK(store.put(make_record("a", 300u, "p1"), 12));
	CHECK(store.size() == 2u);
	CHECK(store.bytes() == 500u);
	auto a_got = store.get("a", 13);
	CHECK(a_got != nullptr && a_got->previous_response_id == "p1" && a_got->expires_at == 72);

	/* Oversized overwrite fails without disturbing existing "a" or "b" */
	CHECK(!store.put(make_record("a", 501u, "p2"), 14));
	CHECK(store.size() == 2u);
	CHECK(store.bytes() == 500u);
	CHECK(store.get("a", 14)->previous_response_id == "p1");

	/* Erase */
	CHECK(!store.erase("nonexistent"));
	CHECK(!store.erase(""));
	CHECK(store.erase("a"));
	CHECK(store.size() == 1u);
	CHECK(store.bytes() == 200u);
	CHECK(store.get("a", 15) == nullptr);
	CHECK(!store.erase("a"));

	/* Clear */
	store.clear();
	CHECK(store.size() == 0u);
	CHECK(store.bytes() == 0u);
	CHECK(store.get("b", 15) == nullptr);
}

void test_concurrent_stress()
{
	ResponsesStoreConfig cfg;
	cfg.max_entries = 32u;
	cfg.max_bytes   = 8192u;
	cfg.ttl_sec     = 5u;
	ResponsesStore store(cfg);

	constexpr int kThreads = 8;
	constexpr int kIters   = 400;
	std::vector<std::thread> threads;
	threads.reserve(kThreads);

	for (int t = 0; t < kThreads; ++t) {
		threads.emplace_back([&, t]() {
			for (int i = 0; i < kIters; ++i) {
				const std::string id  = "resp_" + std::to_string((t * 17 + i) % 64);
				const int64_t     now = 1000 + (i / 20);
				if ((i % 3) == 0) {
					store.put(make_record(id, static_cast<size_t>(64 + (i % 128))), now);
				} else if ((i % 3) == 1) {
					auto r = store.get(id, now);
					if (r)
						CHECK(r->id == id);
				} else {
					store.erase(id);
				}
				CHECK(store.size() <= cfg.max_entries);
				CHECK(store.bytes() <= cfg.max_bytes);
			}
		});
	}

	for (auto &th : threads)
		th.join();

	store.clear();
	CHECK(store.size() == 0u);
	CHECK(store.bytes() == 0u);
}

} /* namespace */

int main()
{
	test_round_trip_and_auto_bytes();
	test_lru_max_entries_and_touch_refresh();
	test_max_bytes_eviction_and_oversized_rejection();
	test_ttl_expiry_and_no_expiry();
	test_erase_clear_disabled_and_overwrite();
	test_concurrent_stress();

	const int failures = g_failures.load();
	if (failures != 0) {
		std::fprintf(stderr, "[FAIL] test_responses_store: %d failure(s)\n", failures);
		return 1;
	}
	std::printf("[PASS] test_responses_store\n");
	return 0;
}
