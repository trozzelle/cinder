#include "server/serve/serve_adapter_helpers.h"
#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_test_harness.h"

namespace cinder::serve_test
{

namespace fs = std::filesystem;

AnthropicStream read_anthropic_payload(const std::string &payload)
{
	AnthropicStream s;
	int phase =
		0; /* 0 before message_start, 1 between blocks, 2 inside a block, 3 after message_delta, 4 done */
	JsonValue block;
	std::string partial;
	auto bad = [&](const std::string &why) {
		if (s.error.empty())
			s.error = why;
	};
	for (const SseFrame &f : split_sse_frames(payload)) {
		s.events.push_back(f.event);
		s.frames.push_back(f.data);
		if (!f.ok) {
			bad("malformed frame '" + f.event + "'");
			break;
		}
		const std::string &ev = f.event;
		const JsonValue *ix = f.data.find("index");
		if (phase == 0) {
			if (ev != "message_start") {
				bad("first event is " + ev);
				break;
			}
			s.message_start = f.data;
			phase = 1;
		} else if (ev == "content_block_start") {
			const JsonValue *cb = f.data.find("content_block");
			if (phase != 1 || !ix ||
			    ix->as_int(-1) != static_cast<int64_t>(s.content.as_array().size()) ||
			    !cb || !cb->is_object()) {
				bad("content_block_start out of order");
				break;
			}
			block = *cb;
			partial.clear();
			phase = 2;
		} else if (ev == "content_block_delta") {
			const JsonValue *d = f.data.find("delta");
			const JsonValue *dt = d ? d->find("type") : nullptr;
			if (phase != 2 || !ix ||
			    ix->as_int(-1) != static_cast<int64_t>(s.content.as_array().size()) ||
			    !dt || !dt->is_string()) {
				bad("content_block_delta out of order");
				break;
			}
			const std::string &t = dt->as_string();
			if (t == "text_delta" && d->find("text")) {
				block["text"] = block.find("text")->as_string() +
				                d->find("text")->as_string();
			} else if (t == "thinking_delta" && d->find("thinking")) {
				block["thinking"] = block.find("thinking")->as_string() +
				                    d->find("thinking")->as_string();
			} else if (t == "input_json_delta" && d->find("partial_json")) {
				partial += d->find("partial_json")->as_string();
			} else {
				bad("unexpected delta " + t);
				break;
			}
		} else if (ev == "content_block_stop") {
			if (phase != 2 || !ix ||
			    ix->as_int(-1) != static_cast<int64_t>(s.content.as_array().size())) {
				bad("content_block_stop out of order");
				break;
			}
			const JsonValue *bt = block.find("type");
			if (bt && bt->is_string() && bt->as_string() == "tool_use") {
				JsonValue input;
				if (json_parse(partial.empty() ? "{}" : partial, input) != 0 ||
				    !input.is_object()) {
					bad("tool_use input_json is not an object: " + partial);
					break;
				}
				block["input"] = std::move(input);
			}
			s.content.push_back(block);
			phase = 1;
		} else if (ev == "message_delta") {
			const JsonValue *d = f.data.find("delta"), *u = f.data.find("usage");
			if (phase != 1 || !d || !u) {
				bad("message_delta out of order");
				break;
			}
			const JsonValue *sr = d->find("stop_reason"),
					*ss = d->find("stop_sequence");
			s.stop_reason = (sr && sr->is_string()) ? sr->as_string() : std::string();
			s.stop_sequence = ss ? *ss : JsonValue(nullptr);
			s.delta_usage = *u;
			phase = 3;
		} else if (ev == "message_stop") {
			if (phase != 3) {
				bad("message_stop out of order");
				break;
			}
			phase = 4;
		} else {
			bad("unexpected event " + ev + " in phase " + std::to_string(phase));
			break;
		}
	}
	if (s.error.empty() && phase != 4)
		bad("stream ended in phase " + std::to_string(phase));
	return s;
}

AnthropicStream read_anthropic_stream(const std::string &resp)
{
	return read_anthropic_payload(dechunked_body(resp));
}

/* The same event names with every run of content_block_delta collapsed to one. */
std::vector<std::string> collapsed_events(const std::vector<std::string> &events)
{
	std::vector<std::string> out;
	for (const std::string &e : events) {
		if (!(e == "content_block_delta" && !out.empty() && out.back() == e))
			out.push_back(e);
	}
	return out;
}

/* collapsed_events() of a message with two content blocks. */
const std::vector<std::string> kTwoBlockEvents = {
	"message_start",      "content_block_start", "content_block_delta",
	"content_block_stop", "content_block_start", "content_block_delta",
	"content_block_stop", "message_delta",       "message_stop"};

std::string content_without_ids(const JsonValue &content)
{
	JsonValue copy = content;
	if (copy.is_array()) {
		for (JsonValue &b : copy.as_array()) {
			if (b.is_object() && b.find("id"))
				b["id"] = "toolu_ID";
		}
	}
	return json_stringify(copy);
}

/* A tool_use block of a response to kAnthropicTools: toolu_ id, a declared tool, schema-valid input. */

bool anthropic_tool_use_ok(const JsonValue &b, const char *want_name)
{
	const JsonValue *id = b.find("id"), *name = b.find("name"), *input = b.find("input");
	if (!json_str_is(b.find("type"), "tool_use") || !id || !id->is_string() ||
	    id->as_string().rfind("toolu_", 0u) != 0u || !name || !name->is_string() || !input ||
	    !input->is_object())
		return false;
	if (want_name && name->as_string() != want_name)
		return false;
	if (name->as_string() == "get_weather") {
		const JsonValue *city = input->find("city"), *unit = input->find("unit");
		return city && city->is_string() &&
		       (city->as_string() == "Paris" || city->as_string() == "Rome") &&
		       (!unit || (unit->is_string() &&
		                  (unit->as_string() == "C" || unit->as_string() == "F")));
	}
	if (name->as_string() == "get_time") {
		const JsonValue *tz = input->find("tz");
		return tz && tz->is_string() &&
		       (tz->as_string() == "UTC" || tz->as_string() == "CET") &&
		       input->as_object().size() == 1u;
	}
	return false;
}

/* The same two functions as kTestTools, declared the Anthropic way. */
const char *const kAnthropicTools =
	R"([{"name":"get_weather","description":"Get the weather","input_schema":{"type":"object",)"
	R"("properties":{"city":{"type":"string","enum":["Paris","Rome"]},"unit":{"type":"string","enum":["C","F"]}},)"
	R"("required":["city"]}},{"name":"get_time","input_schema":{"type":"object",)"
	R"("properties":{"tz":{"enum":["UTC","CET"]}},"required":["tz"]}}])";

/* An Anthropic error envelope: the HTTP status, error.type and a message containing needle. */
bool anthropic_error_ok(const std::string &resp, int status, const char *type, const char *needle)
{
	if (resp.rfind("HTTP/1.1 " + std::to_string(status) + " ", 0u) != 0u)
		return false;
	const JsonValue j = parse_resp_json(resp);
	const JsonValue *e = j.is_object() ? j.find("error") : nullptr;
	if (!e || !e->is_object() || j.as_object().size() != 2u ||
	    !json_str_is(j.find("type"), "error"))
		return false;
	const JsonValue *msg = e->find("message");
	return json_str_is(e->find("type"), type) && msg && msg->is_string() &&
	       msg->as_string().find(needle) != std::string::npos;
}

/* Parses body (key order kept, like the server) and translates it; -EINVAL with err for a rejected request. */
int translate_anthropic(const std::string &body, AnthropicParseResult &out, std::string &err)
{
	JsonValue j;
	JsonParseOptions po;
	po.preserve_key_order = true;
	if (json_parse(body, j, &err, po) != 0)
		return -EPROTO; /* the test's own JSON is malformed */
	return parse_anthropic_messages_request(j, out, err);
}

const char *const kCallParis = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "
			       "\"Paris\"}}\n</tool_call>";
const char *const kCallTime =
	"<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\"}}\n</tool_call>";

/* Posts body as a non-streamed and as a streamed request: the events must rebuild exactly the non-streamed message. */
void check_anthropic_stream_matches(uint16_t port, const std::string &body, const std::string &what)
{
	const std::string r = post_messages(port, body);
	const std::string rs =
		post_messages(port, body.substr(0u, body.size() - 1u) + R"(,"stream":true})");
	CHECK(r.find("200 OK") != std::string::npos &&
	              r.find("application/json") != std::string::npos,
	      what + ": " + http_body(r));
	CHECK(rs.find("200 OK") != std::string::npos &&
	              rs.find("text/event-stream") != std::string::npos,
	      what + " (stream): " + rs.substr(0u, 300u));
	const JsonValue j = parse_resp_json(r);
	const AnthropicStream s = read_anthropic_stream(rs);
	const JsonValue *u = j.is_object() ? j.find("usage") : nullptr;
	const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
	const JsonValue *sr = j.is_object() ? j.find("stop_reason") : nullptr;
	const JsonValue *ss = j.is_object() ? j.find("stop_sequence") : nullptr;
	const JsonValue *id = j.is_object() ? j.find("id") : nullptr;
	CHECK(u && c && sr && sr->is_string() && ss && id && id->is_string(),
	      what + ": message shape: " + http_body(r));
	CHECK(s.error.empty(), what + ": " + s.error);
	CHECK(content_without_ids(s.content) == content_without_ids(*c),
	      what + ": streamed " + json_stringify(s.content) + " vs " + http_body(r));
	CHECK(s.stop_reason == sr->as_string() &&
	              json_stringify(s.stop_sequence) == json_stringify(*ss),
	      what + ": stop_reason / stop_sequence");
	CHECK(json_int_or(s.delta_usage.find("output_tokens")) ==
	              json_int_or(u->find("output_tokens")),
	      what + ": output_tokens");
	/* Input = uncached + cache reads; the second request may hit the cache the first one filled. */
	const int64_t total = json_int_or(u->find("input_tokens")) +
	                      json_int_or(u->find("cache_read_input_tokens")) +
	                      json_int_or(u->find("cache_creation_input_tokens"));
	const int64_t stotal = json_int_or(s.delta_usage.find("input_tokens")) +
	                       json_int_or(s.delta_usage.find("cache_read_input_tokens")) +
	                       json_int_or(s.delta_usage.find("cache_creation_input_tokens"));
	const JsonValue *sm = s.message_start.find("message");
	const JsonValue *su = sm ? sm->find("usage") : nullptr;
	CHECK(total > 0 && stotal == total && su && json_int_or(su->find("input_tokens")) == total,
	      what + ": prompt tokens " + std::to_string(stotal) + " / " + std::to_string(total));
	const JsonValue *sid = sm ? sm->find("id") : nullptr;
	CHECK(sm && json_str_is(sm->find("role"), "assistant") && sid && sid->is_string() &&
	              sid->as_string().rfind("msg_", 0u) == 0u &&
	              sid->as_string() != id->as_string(),
	      what + ": message_start identity");
}

ResponsesStream read_responses_payload(const std::string &payload)
{
	enum class Stage { None, Added, Part, TextDone, PartDone, Args, ArgsDone };
	ResponsesStream s;
	Stage stage = Stage::None;
	JsonValue item;
	std::string text; /* the open item's text, or its arguments */
	std::string kind; /* message / reasoning / function_call */
	int64_t seq = 0;
	bool done = false;
	auto bad = [&](const std::string &why) {
		if (s.error.empty())
			s.error = why;
	};
	for (const SseFrame &f : split_sse_frames(payload)) {
		s.events.push_back(f.event);
		s.frames.push_back(f.data);
		if (!f.ok) {
			bad("malformed frame '" + f.event + "'");
			break;
		}
		if (done) {
			bad("event after the terminal one: " + f.event);
			break;
		}
		const std::string &ev = f.event;
		const JsonValue *sn = f.data.find("sequence_number");
		if (!sn || sn->as_int(-1) != seq) {
			bad("sequence_number out of order at " + ev + " (want " +
			    std::to_string(seq) + ")");
			break;
		}
		seq++;
		const JsonValue *oi = f.data.find("output_index"), *ii = f.data.find("item_id"),
				*ci = f.data.find("content_index");
		const JsonValue *iid = item.is_object() ? item.find("id") : nullptr;
		const bool at_item =
			oi && oi->as_int(-1) == static_cast<int64_t>(s.output.as_array().size()) &&
			ii && ii->is_string() && iid && ii->as_string() == iid->as_string();
		const bool at_part = at_item && ci && ci->as_int(-1) == 0;
		if (s.events.size() == 1u) {
			if (ev != "response.created" || !f.data.find("response")) {
				bad("first event is " + ev);
				break;
			}
			s.created = *f.data.find("response");
		} else if (s.events.size() == 2u) {
			if (ev != "response.in_progress") {
				bad("second event is " + ev);
				break;
			}
		} else if (ev == "response.output_item.added") {
			const JsonValue *it = f.data.find("item");
			const JsonValue *ty = it ? it->find("type") : nullptr;
			if (stage != Stage::None || !oi ||
			    oi->as_int(-1) != static_cast<int64_t>(s.output.as_array().size()) ||
			    !ty || !ty->is_string() || !it->find("id")) {
				bad("output_item.added out of order");
				break;
			}
			item = *it;
			kind = ty->as_string();
			text.clear();
			stage = Stage::Added;
		} else if (ev == "response.content_part.added") {
			if (stage != Stage::Added || !at_part || kind == "function_call") {
				bad("content_part.added out of order");
				break;
			}
			stage = Stage::Part;
		} else if (ev == "response.output_text.delta" ||
		           ev == "response.reasoning_text.delta") {
			const JsonValue *d = f.data.find("delta");
			const bool right_kind =
				(ev == "response.output_text.delta") == (kind == "message");
			if (stage != Stage::Part || !at_part || !d || !d->is_string() ||
			    !right_kind) {
				bad("text delta out of order");
				break;
			}
			text += d->as_string();
		} else if (ev == "response.output_text.done" ||
		           ev == "response.reasoning_text.done") {
			const JsonValue *t = f.data.find("text");
			const bool right_kind =
				(ev == "response.output_text.done") == (kind == "message");
			if (stage != Stage::Part || !at_part || !t || !t->is_string() ||
			    t->as_string() != text || !right_kind) {
				bad("text done out of order or not the concatenated deltas");
				break;
			}
			stage = Stage::TextDone;
		} else if (ev == "response.content_part.done") {
			const JsonValue *p = f.data.find("part");
			const JsonValue *pt = p ? p->find("text") : nullptr;
			if (stage != Stage::TextDone || !at_part || !pt || !pt->is_string() ||
			    pt->as_string() != text) {
				bad("content_part.done out of order");
				break;
			}
			stage = Stage::PartDone;
		} else if (ev == "response.function_call_arguments.delta") {
			const JsonValue *d = f.data.find("delta");
			if ((stage != Stage::Added && stage != Stage::Args) || !at_item ||
			    kind != "function_call" || !d || !d->is_string()) {
				bad("arguments delta out of order");
				break;
			}
			text += d->as_string();
			stage = Stage::Args;
		} else if (ev == "response.function_call_arguments.done") {
			const JsonValue *a = f.data.find("arguments");
			if (stage != Stage::Args || !at_item || !a || !a->is_string() ||
			    a->as_string() != text) {
				bad("arguments done out of order or not the concatenated deltas");
				break;
			}
			stage = Stage::ArgsDone;
		} else if (ev == "response.output_item.done") {
			const JsonValue *it = f.data.find("item");
			const bool closed = (kind == "function_call") ? stage == Stage::ArgsDone
			                                              : stage == Stage::PartDone;
			if (!closed || !oi ||
			    oi->as_int(-1) != static_cast<int64_t>(s.output.as_array().size()) ||
			    !it || !it->is_object() ||
			    !json_str_is(it->find("status"), "completed") || !it->find("id") ||
			    it->find("id")->as_string() != iid->as_string()) {
				bad("output_item.done out of order");
				break;
			}
			s.output.push_back(*it);
			stage = Stage::None;
		} else if (ev == "response.completed" || ev == "response.incomplete" ||
		           ev == "response.failed") {
			const JsonValue *r = f.data.find("response");
			if (stage != Stage::None || !r || !r->is_object()) {
				bad(ev + " with an item still open");
				break;
			}
			s.terminal = ev;
			s.final_response = *r;
			done = true;
		} else {
			bad("unexpected event " + ev);
			break;
		}
	}
	if (s.error.empty() && !done)
		bad("stream ended without a terminal event");
	return s;
}

ResponsesStream read_responses_stream(const std::string &resp)
{
	return read_responses_payload(dechunked_body(resp));
}

/* An output array with item and call ids replaced, so two runs of the same request compare equal. */
std::string output_without_ids(const JsonValue &output)
{
	JsonValue copy = output;
	if (copy.is_array()) {
		for (JsonValue &it : copy.as_array()) {
			if (it.is_object() && it.find("id"))
				it["id"] = "ID";
			if (it.is_object() && it.find("call_id"))
				it["call_id"] = "CALL";
		}
	}
	return json_stringify(copy);
}

/* The same two functions as kTestTools, declared the Responses way (flat, no "function" wrapper). */
const char *const kResponsesTools =
	R"([{"type":"function","name":"get_weather","description":"Get the weather","parameters":{"type":"object",)"
	R"("properties":{"city":{"type":"string","enum":["Paris","Rome"]},"unit":{"type":"string","enum":["C","F"]}},)"
	R"("required":["city"]}},{"type":"function","name":"get_time","parameters":{"type":"object",)"
	R"("properties":{"tz":{"enum":["UTC","CET"]}},"required":["tz"]}}])";

/* A function_call output item for kResponsesTools: fc_ id, call_ call_id, declared tool, schema-valid arguments. */

bool function_call_item_ok(const JsonValue &it, const char *want_name)
{
	const JsonValue *id = it.find("id"), *call_id = it.find("call_id"), *name = it.find("name"),
			*args = it.find("arguments");
	if (!json_str_is(it.find("type"), "function_call") ||
	    !json_str_is(it.find("status"), "completed") || !id || !id->is_string() ||
	    id->as_string().rfind("fc_", 0u) != 0u || !call_id || !call_id->is_string() ||
	    call_id->as_string().rfind("call_", 0u) != 0u || !name || !name->is_string() || !args ||
	    !args->is_string())
		return false;
	if (want_name && name->as_string() != want_name)
		return false;
	JsonValue a;
	if (json_parse(args->as_string(), a) != 0 || !a.is_object())
		return false;
	if (name->as_string() == "get_weather") {
		const JsonValue *city = a.find("city"), *unit = a.find("unit");
		return city && city->is_string() &&
		       (city->as_string() == "Paris" || city->as_string() == "Rome") &&
		       (!unit || (unit->is_string() &&
		                  (unit->as_string() == "C" || unit->as_string() == "F")));
	}
	if (name->as_string() == "get_time") {
		const JsonValue *tz = a.find("tz");
		return tz && tz->is_string() &&
		       (tz->as_string() == "UTC" || tz->as_string() == "CET") &&
		       a.as_object().size() == 1u;
	}
	return false;
}

/* Parses body (key order kept, like the server) and translates it; -EINVAL with err for a rejected request. */
int translate_responses(const std::string &body, ResponsesParseResult &out, std::string &err)
{
	JsonValue j;
	JsonParseOptions po;
	po.preserve_key_order = true;
	if (json_parse(body, j, &err, po) != 0)
		return -EPROTO; /* the test's own JSON is malformed */
	return parse_openai_responses_request(j, out, err);
}

void check_responses_stream_matches(uint16_t port, const std::string &body, const std::string &what)
{
	const std::string r = post_path(port, "/v1/responses", body);
	const std::string rs = post_path(port, "/v1/responses",
	                                 body.substr(0u, body.size() - 1u) + R"(,"stream":true})");
	CHECK(r.find("200 OK") != std::string::npos &&
	              r.find("application/json") != std::string::npos,
	      what + ": " + http_body(r));
	CHECK(rs.find("200 OK") != std::string::npos &&
	              rs.find("text/event-stream") != std::string::npos,
	      what + " (stream): " + rs.substr(0u, 300u));
	CHECK(rs.find("[DONE]") == std::string::npos,
	      what + ": a Responses stream has no [DONE] sentinel");
	const JsonValue j = parse_resp_json(r);
	const ResponsesStream s = read_responses_stream(rs);
	const JsonValue *out = j.is_object() ? j.find("output") : nullptr,
			*status = j.is_object() ? j.find("status") : nullptr,
			*u = j.is_object() ? j.find("usage") : nullptr,
			*id = j.is_object() ? j.find("id") : nullptr;
	CHECK(out && status && status->is_string() && u && id && id->is_string(),
	      what + ": response shape: " + http_body(r));
	CHECK(s.error.empty(), what + ": " + s.error);
	CHECK(output_without_ids(s.output) == output_without_ids(*out),
	      what + ": streamed " + output_without_ids(s.output) + " vs " + http_body(r));
	const std::string want_terminal =
		status->as_string() == "incomplete" ? "response.incomplete" : "response.completed";
	CHECK(s.terminal == want_terminal &&
	              json_str_is(s.final_response.find("status"), status->as_string().c_str()) &&
	              json_stringify(*s.final_response.find("incomplete_details")) ==
	                      json_stringify(*j.find("incomplete_details")),
	      what + ": terminal event " + s.terminal + " vs status " + status->as_string());
	const JsonValue *su = s.final_response.find("usage");
	CHECK(su && json_int_or(su->find("input_tokens")) == json_int_or(u->find("input_tokens")) &&
	              json_int_or(su->find("output_tokens")) ==
	                      json_int_or(u->find("output_tokens")) &&
	              json_int_or(su->find("total_tokens")) == json_int_or(u->find("total_tokens")),
	      what + ": usage " + (su ? json_stringify(*su) : std::string("missing")) + " vs " +
	              json_stringify(*u));
	const JsonValue *sid = s.final_response.find("id");
	CHECK(sid && sid->is_string() && sid->as_string().rfind("resp_", 0u) == 0u &&
	              sid->as_string() != id->as_string() &&
	              json_str_is(s.created.find("id"), sid->as_string().c_str()),
	      what + ": response id");
}

} /* namespace cinder::serve_test */
