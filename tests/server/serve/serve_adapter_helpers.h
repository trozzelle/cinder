#pragma once

#include "base/json.h"
#include "server/routes/server_anthropic.h"
#include "server/routes/server_responses.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::serve_test
{

struct AnthropicStream {
	std::string error;
	std::vector<std::string> events;
	JsonValue message_start;
	JsonValue content = JsonValue::make_array();
	std::string stop_reason;
	JsonValue stop_sequence;
	JsonValue delta_usage;
	std::vector<JsonValue> frames;
};

struct ResponsesStream {
	std::string error;
	std::vector<std::string> events;
	std::vector<JsonValue> frames;
	std::string terminal;
	JsonValue created;
	JsonValue final_response;
	JsonValue output = JsonValue::make_array();
};

extern const std::vector<std::string> kTwoBlockEvents;
extern const char *const kAnthropicTools;
extern const char *const kCallParis;
extern const char *const kCallTime;
extern const char *const kResponsesTools;

AnthropicStream read_anthropic_payload(const std::string &payload);
AnthropicStream read_anthropic_stream(const std::string &resp);
std::vector<std::string> collapsed_events(const std::vector<std::string> &events);
std::string content_without_ids(const JsonValue &content);
bool anthropic_tool_use_ok(const JsonValue &b, const char *want_name = nullptr);
bool anthropic_error_ok(const std::string &resp, int status, const char *type, const char *needle);
int translate_anthropic(const std::string &body, AnthropicParseResult &out, std::string &err);
void check_anthropic_stream_matches(uint16_t port, const std::string &body,
                                    const std::string &what);

ResponsesStream read_responses_payload(const std::string &payload);
ResponsesStream read_responses_stream(const std::string &resp);
std::string output_without_ids(const JsonValue &output);
bool function_call_item_ok(const JsonValue &it, const char *want_name = nullptr);
int translate_responses(const std::string &body, ResponsesParseResult &out, std::string &err);
void check_responses_stream_matches(uint16_t port, const std::string &body,
                                    const std::string &what);

} /* namespace cinder::serve_test */
