#include "server/serve/serve_http_helpers.h"
#include <arpa/inet.h>
#include <chrono>
#include <cstdlib>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

std::string http_request(uint16_t port, const std::string &raw_req)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	struct sockaddr_in sa{};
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

std::string extract_sse_content(const std::string &raw)
{
	std::string out;
	size_t pos = 0u;
	while ((pos = raw.find("data: {", pos)) != std::string::npos) {
		size_t eol = raw.find('\n', pos);
		std::string line = (eol == std::string::npos)
		                           ? raw.substr(pos + 6u)
		                           : raw.substr(pos + 6u, eol - (pos + 6u));
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		JsonValue j;
		if (json_parse(line, j) == 0 && j.is_object()) {
			const JsonValue *choices = j.find("choices");
			if (choices && choices->is_array() && !choices->as_array().empty()) {
				const JsonValue *delta = choices->as_array()[0].find("delta");
				if (delta && delta->is_object()) {
					if (const JsonValue *c = delta->find("content");
					    c && c->is_string())
						out.append(c->as_string());
					if (const JsonValue *r = delta->find("reasoning_content");
					    r && r->is_string())
						out.append(r->as_string());
				}
			}
		}
		if (eol == std::string::npos)
			break;
		pos = eol + 1u;
	}
	return out;
}

std::string post_chat(uint16_t port, const std::string &body)
{
	return http_request(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: "
	                          "localhost\r\nContent-Type: application/json\r\n"
	                          "Content-Length: " +
	                                  std::to_string(body.size()) + "\r\n\r\n" + body);
}

JsonValue parse_resp_json(const std::string &resp)
{
	JsonValue j;
	if (json_parse(http_body(resp), j) != 0)
		return JsonValue(nullptr);
	return j;
}

/* choices[0] of a chat completion response, or nullptr when the response has another shape. */
const JsonValue *first_choice(const JsonValue &j)
{
	const JsonValue *c = j.is_object() ? j.find("choices") : nullptr;
	if (!c || !c->is_array() || c->as_array().empty())
		return nullptr;
	return &c->as_array()[0];
}

/* choices[0].message.content as text ("" when absent or null). */
std::string first_content(const JsonValue &j)
{
	const JsonValue *ch = first_choice(j);
	const JsonValue *m = ch ? ch->find("message") : nullptr;
	const JsonValue *c = m ? m->find("content") : nullptr;
	return c && c->is_string() ? c->as_string() : std::string();
}

SseSummary summarize_sse(const std::string &raw)
{
	SseSummary s;
	s.done = raw.find("data: [DONE]") != std::string::npos;
	size_t pos = 0u;
	while ((pos = raw.find("data: {", pos)) != std::string::npos) {
		size_t eol = raw.find('\n', pos);
		std::string line = raw.substr(pos + 6u, eol == std::string::npos ? std::string::npos
		                                                                 : eol - pos - 6u);
		JsonValue j;
		if (json_parse(line, j) == 0) {
			const JsonValue *choices = j.find("choices");
			if (choices && choices->is_array() && !choices->as_array().empty()) {
				const JsonValue &ch = choices->as_array()[0];
				if (const JsonValue *d = ch.find("delta")) {
					if (const JsonValue *c = d->find("content");
					    c && c->is_string())
						s.content += c->as_string();
					if (const JsonValue *tc = d->find("tool_calls");
					    tc && tc->is_array())
						for (const JsonValue &e : tc->as_array())
							s.tool_calls.push_back(e);
				}
				if (const JsonValue *f = ch.find("finish_reason");
				    f && f->is_string())
					s.finish = f->as_string();
			}
		}
		if (eol == std::string::npos)
			break;
		pos = eol + 1u;
	}
	return s;
}

uint64_t metric_u64(uint16_t port, const char *name)
{
	const std::string m =
		http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	const std::string key = std::string("\n") + name + " ";
	const size_t p = m.find(key);
	return p == std::string::npos ? 0u : std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
}

const char *const kTestSchema =
	R"({"type":"object","properties":{"color":{"enum":["red","green"]},"ok":{"type":"boolean"},)"
	R"("n":{"type":"integer","minimum":1,"maximum":9}},"required":["color","ok","n"]})";

bool schema_output_ok(const std::string &text)
{
	JsonValue j;
	if (json_parse(text, j) != 0 || !j.is_object())
		return false;
	const JsonValue *c = j.find("color"), *ok = j.find("ok"), *n = j.find("n");
	return c && c->is_string() && (c->as_string() == "red" || c->as_string() == "green") &&
	       ok && ok->is_bool() && n && n->is_int() && n->as_int() >= 1 && n->as_int() <= 9 &&
	       j.as_object().size() == 3u;
}

const char *const kTestTools =
	R"([{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object",)"
	R"("properties":{"city":{"type":"string","enum":["Paris","Rome"]},"unit":{"type":"string","enum":["C","F"]}},)"
	R"("required":["city"]}}},{"type":"function","function":{"name":"get_time","parameters":{"type":"object",)"
	R"("properties":{"tz":{"enum":["UTC","CET"]}},"required":["tz"]}}}])";

bool tool_call_ok(const JsonValue &tc, const char *want_name)
{
	const JsonValue *id = tc.find("id"), *type = tc.find("type"), *fn = tc.find("function");
	if (!id || !id->is_string() || id->as_string().rfind("call_", 0) != 0 || !type ||
	    type->as_string() != "function" || !fn || !fn->is_object())
		return false;
	const JsonValue *name = fn->find("name"), *args = fn->find("arguments");
	if (!name || !name->is_string() || !args || !args->is_string())
		return false;
	if (want_name && name->as_string() != want_name)
		return false;
	JsonValue a;
	if (json_parse(args->as_string(), a) != 0 || !a.is_object())
		return false;
	if (name->as_string() == "get_weather") {
		const JsonValue *city = a.find("city"), *unit = a.find("unit");
		return city && (city->as_string() == "Paris" || city->as_string() == "Rome") &&
		       (!unit || unit->as_string() == "C" || unit->as_string() == "F");
	}
	if (name->as_string() == "get_time") {
		const JsonValue *tz = a.find("tz");
		return tz && (tz->as_string() == "UTC" || tz->as_string() == "CET") &&
		       a.as_object().size() == 1u;
	}
	return false;
}

const JsonValue *message_tool_calls(const JsonValue &j)
{
	const JsonValue *ch = first_choice(j);
	const JsonValue *msg = ch ? ch->find("message") : nullptr;
	return msg ? msg->find("tool_calls") : nullptr;
}

int64_t usage_prompt_tokens(const JsonValue &j)
{
	const JsonValue *u = j.is_object() ? j.find("usage") : nullptr;
	const JsonValue *p = u ? u->find("prompt_tokens") : nullptr;
	return p ? p->as_int(-1) : -1;
}

/*
 * Inkling 2 serves native tool calls: the prompt carries the declaration, calls and results in the chat template's markup,
 * forced calls are constrained to the exact <|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|> form (the
 * marker tokens are emitted as single tokens) and parsed back into OpenAI tool_calls, whole or streamed.
 */

std::string post_path(uint16_t port, const char *path, const std::string &body)
{
	return http_request(
		port, std::string("POST ") + path +
			      " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
			      "Content-Length: " +
			      std::to_string(body.size()) + "\r\n\r\n" + body);
}

/* Every parsed `data: {...}` event of an SSE response. */
std::vector<JsonValue> sse_data_chunks(const std::string &raw)
{
	std::vector<JsonValue> out;
	size_t pos = 0u;
	while ((pos = raw.find("data: {", pos)) != std::string::npos) {
		const size_t eol = raw.find('\n', pos);
		const std::string line = raw.substr(
			pos + 6u, eol == std::string::npos ? std::string::npos : eol - pos - 6u);
		JsonValue j;
		if (json_parse(line, j) == 0)
			out.push_back(std::move(j));
		if (eol == std::string::npos)
			break;
		pos = eol + 1u;
	}
	return out;
}

/* One OpenAI chat logprobs.content entry: token / logprob / bytes plus a sorted top_logprobs list. */

const char *const kAnthropicHeaders = "anthropic-version: 2023-06-01\r\nx-api-key: test-key\r\n";

std::string post_messages(uint16_t port, const std::string &body, const char *extra_headers)
{
	return http_request(port, std::string("POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
	                                      "Content-Type: application/json\r\n") +
	                                  extra_headers + "Content-Length: " +
	                                  std::to_string(body.size()) + "\r\n\r\n" + body);
}

/* One Server-Sent Events frame: "event: <name>\ndata: <json>\n\n". */

std::vector<SseFrame> split_sse_frames(const std::string &payload)
{
	std::vector<SseFrame> frames;
	size_t pos = 0u;
	for (;;) {
		const size_t end = payload.find("\n\n", pos);
		if (end == std::string::npos)
			break;
		const std::string frame = payload.substr(pos, end - pos);
		pos = end + 2u;
		SseFrame f;
		const size_t nl = frame.find('\n');
		if (frame.rfind("event: ", 0u) == 0u && nl != std::string::npos &&
		    frame.compare(nl + 1u, 6u, "data: ") == 0) {
			f.event = frame.substr(7u, nl - 7u);
			const bool parsed = json_parse(frame.substr(nl + 7u), f.data) == 0 &&
			                    f.data.is_object();
			const JsonValue *type = parsed ? f.data.find("type") : nullptr;
			f.ok = type && type->is_string() && type->as_string() == f.event;
		}
		frames.push_back(std::move(f));
	}
	return frames;
}

/* The body of a chunked HTTP response with the chunk framing removed. */
std::string dechunked_body(const std::string &resp)
{
	const std::string body = http_body(resp);
	std::string out;
	size_t pos = 0u;
	while (pos < body.size()) {
		const size_t eol = body.find("\r\n", pos);
		if (eol == std::string::npos)
			break;
		const size_t len = std::strtoull(body.substr(pos, eol - pos).c_str(), nullptr, 16);
		if (len == 0u || eol + 2u + len > body.size())
			break;
		out.append(body, eol + 2u, len);
		pos = eol + 2u + len + 2u;
	}
	return out;
}

/* A streamed message rebuilt from its events, in the shape of a non-streamed Message. */

int64_t json_int_or(const JsonValue *v, int64_t def)
{
	return (v && v->is_number()) ? v->as_int(def) : def;
}

bool json_str_is(const JsonValue *v, const char *s)
{
	return v && v->is_string() && v->as_string() == s;
}

/* A content array with every tool_use id replaced, so two runs of the same request compare equal. */

bool openai_error_ok(const std::string &resp, int status, const char *type, const char *needle)
{
	if (resp.rfind("HTTP/1.1 " + std::to_string(status) + " ", 0u) != 0u)
		return false;
	const JsonValue j = parse_resp_json(resp);
	const JsonValue *e = j.is_object() ? j.find("error") : nullptr;
	if (!e || !e->is_object())
		return false;
	const JsonValue *msg = e->find("message");
	return json_str_is(e->find("type"), type) && msg && msg->is_string() &&
	       msg->as_string().find(needle) != std::string::npos;
}

std::string raw_post(const char *path, const std::string &body)
{
	return std::string("POST ") + path +
	       " HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
	       "application/json\r\nContent-Length: " +
	       std::to_string(body.size()) + "\r\n\r\n" + body;
}

/* Connects to the loopback port and sends raw; the open socket, or -1. */
int connect_and_send(uint16_t port, const std::string &raw)
{
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return -1;
	}
	(void)::send(fd, raw.data(), raw.size(), 0);
	return fd;
}

bool wait_until_idle(uint16_t port, int timeout_ms)
{
	for (int waited = 0; waited < timeout_ms; waited += 10) {
		if (metric_u64(port, "cinder_serve_active_requests") == 0u &&
		    metric_u64(port, "cinder_serve_queued_requests") == 0u)
			return true;
		usleep(10000);
	}
	return false;
}

} /* namespace cinder::serve_test */
