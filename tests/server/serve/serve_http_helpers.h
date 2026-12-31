#pragma once

#include "base/json.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::serve_test
{

struct SseSummary {
	std::string content;
	std::vector<JsonValue> tool_calls;
	std::string finish;
	bool done = false;
};

struct SseFrame {
	std::string event;
	JsonValue data;
	bool ok = false;
};

extern const char *const kTestSchema;
extern const char *const kTestTools;
extern const char *const kAnthropicHeaders;

std::string http_request(uint16_t port, const std::string &raw_req);
std::string http_body(const std::string &resp);
std::string dechunked_body(const std::string &resp);
std::string post_chat(uint16_t port, const std::string &body);
std::string post_path(uint16_t port, const char *path, const std::string &body);
std::string post_messages(uint16_t port, const std::string &body,
                          const char *extra_headers = kAnthropicHeaders);
std::string raw_post(const char *path, const std::string &body);
int connect_and_send(uint16_t port, const std::string &raw);
bool wait_until_idle(uint16_t port, int timeout_ms);

JsonValue parse_resp_json(const std::string &resp);
const JsonValue *first_choice(const JsonValue &j);
std::string first_content(const JsonValue &j);
const JsonValue *message_tool_calls(const JsonValue &j);
int64_t usage_prompt_tokens(const JsonValue &j);
int64_t json_int_or(const JsonValue *v, int64_t def = -1);
bool json_str_is(const JsonValue *v, const char *s);

std::string extract_sse_content(const std::string &raw);
SseSummary summarize_sse(const std::string &raw);
std::vector<SseFrame> split_sse_frames(const std::string &payload);
std::vector<JsonValue> sse_data_chunks(const std::string &raw);

uint64_t metric_u64(uint16_t port, const char *name);
bool schema_output_ok(const std::string &text);
bool tool_call_ok(const JsonValue &tc, const char *want_name = nullptr);
bool openai_error_ok(const std::string &resp, int status, const char *type, const char *needle);

} /* namespace cinder::serve_test */
