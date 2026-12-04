/*
 * Cinder Stage 2b.3a: engine/server.cpp
 *
 * Zero-dependency POSIX HTTP/1.1 + SSE OpenAI-compatible inference server.
 */
#include "server.h"
#include "json.h"
#include "reasoning_parser.h"
#include "tool_call.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <limits>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace cinder {

namespace {

constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
constexpr size_t kMaxHttpBodyBytes   = 16u * 1024u * 1024u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string basename_of(const std::string &path)
{
	std::string s = path;
	while (s.size() > 1u && s.back() == '/')
		s.pop_back();
	size_t slash = s.find_last_of('/');
	if (slash != std::string::npos)
		s = s.substr(slash + 1u);
	return s.empty() ? "cinder-model" : s;
}

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

std::string trim_ws(std::string_view s)
{
	size_t a = 0;
	while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n'))
		a++;
	size_t b = s.size();
	while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n'))
		b--;
	return std::string(s.substr(a, b - a));
}

bool send_all(int fd, const void *data, size_t len)
{
	const auto *p = static_cast<const uint8_t *>(data);
	size_t off = 0u;
	while (off < len) {
		ssize_t n = ::send(fd, p + off, len - off, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (n == 0)
			return false;
		off += static_cast<size_t>(n);
	}
	return true;
}

bool send_chunk(int fd, std::string_view payload)
{
	if (payload.empty())
		return true;
	char hdr[32];
	int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
	if (hlen <= 0)
		return false;
	return send_all(fd, hdr, static_cast<size_t>(hlen)) &&
	       send_all(fd, payload.data(), payload.size()) &&
	       send_all(fd, "\r\n", 2u);
}

bool send_chunk_eof(int fd)
{
	return send_all(fd, "0\r\n\r\n", 5u);
}

bool peer_disconnected(int fd)
{
	struct pollfd pfd{};
	pfd.fd     = fd;
	pfd.events = POLLIN | POLLERR | POLLHUP;
	int rc = ::poll(&pfd, 1, 0);
	if (rc <= 0)
		return false;
	if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
		return true;
	if (pfd.revents & POLLIN) {
		char peek = 0;
		ssize_t n = ::recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
		if (n == 0)
			return true;
	}
	return false;
}

const char *http_status_text(int code)
{
	switch (code) {
	case 200: return "OK";
	case 204: return "No Content";
	case 400: return "Bad Request";
	case 404: return "Not Found";
	case 405: return "Method Not Allowed";
	case 413: return "Payload Too Large";
	case 500: return "Internal Server Error";
	case 503: return "Service Unavailable";
	default:  return "Error";
	}
}

void send_http_response(int fd,
			int code,
			const char *content_type,
			const std::string &body)
{
	std::ostringstream ss;
	ss << "HTTP/1.1 " << code << " " << http_status_text(code) << "\r\n"
	   << "Content-Type: " << content_type << "\r\n"
	   << "Content-Length: " << body.size() << "\r\n"
	   << "Access-Control-Allow-Origin: *\r\n"
	   << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
	   << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
	   << "Connection: close\r\n\r\n";
	std::string hdr = ss.str();
	(void)send_all(fd, hdr.data(), hdr.size());
	if (!body.empty())
		(void)send_all(fd, body.data(), body.size());
}

void send_json_error(int fd, int code, const std::string &msg, const char *err_type = "invalid_request_error")
{
	JsonValue root = JsonValue::make_object();
	JsonValue err  = JsonValue::make_object();
	err["message"] = msg;
	err["type"]    = err_type;
	root["error"]  = std::move(err);
	send_http_response(fd, code, "application/json", json_stringify(root));
}

bool start_sse_response(int fd)
{
	const char *hdr =
		"HTTP/1.1 200 OK\r\n"
		"Content-Type: text/event-stream; charset=utf-8\r\n"
		"Cache-Control: no-cache\r\n"
		"Transfer-Encoding: chunked\r\n"
		"Access-Control-Allow-Origin: *\r\n"
		"Connection: close\r\n\r\n";
	return send_all(fd, hdr, std::strlen(hdr));
}

struct SseStream {
	int fd;
	std::atomic<bool> &cancel_flag;
	bool started = false;
	bool ok      = true;

	bool ensure_started()
	{
		if (!ok)
			return false;
		if (!started) {
			started = true;
			if (!start_sse_response(fd)) {
				ok = false;
				cancel_flag.store(true, std::memory_order_relaxed);
				return false;
			}
		}
		return true;
	}

	bool send_json(const JsonValue &chunk)
	{
		if (!ensure_started())
			return false;
		std::string line = "data: " + json_stringify(chunk) + "\n\n";
		if (!send_chunk(fd, line)) {
			ok = false;
			cancel_flag.store(true, std::memory_order_relaxed);
			return false;
		}
		return true;
	}

	void finish_done()
	{
		if (ok) {
			(void)send_chunk(fd, "data: [DONE]\n\n");
			(void)send_chunk_eof(fd);
		}
	}

	void finish_eof()
	{
		if (started && ok)
			(void)send_chunk_eof(fd);
	}
};

JsonValue build_usage_json(const RunStats &st)
{
	JsonValue usage = JsonValue::make_object();
	usage["prompt_tokens"]     = static_cast<int64_t>(st.prompt_tokens);
	usage["completion_tokens"] = static_cast<int64_t>(st.generated_tokens);
	usage["total_tokens"]      = static_cast<int64_t>(st.prompt_tokens + st.generated_tokens);
	if (st.cached_prompt_tokens > 0u) {
		JsonValue ptd = JsonValue::make_object();
		ptd["cached_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);
		usage["prompt_tokens_details"] = std::move(ptd);
	}
	return usage;
}

const char *compute_finish_reason(const GenerateRequest &req,
				  const RunStats &st,
				  const Tokenizer &tok)
{
	(void)req;
	const bool hit_eos = (!st.generated_ids.empty() && tok.is_eos(st.generated_ids.back()));
	const bool hit_len = (!st.stopped_by_sequence && !hit_eos);
	return hit_len ? "length" : "stop";
}

struct HttpRequest {
	std::string method;
	std::string path;
	std::string body;
};

ssize_t recv_some(int fd, char *dst, size_t cap)
{
	for (;;) {
		ssize_t n = ::recv(fd, dst, cap, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		return n;
	}
}

bool has_bare_cr_or_lf(std::string_view s)
{
	return s.find('\r') != std::string_view::npos ||
	       s.find('\n') != std::string_view::npos;
}

bool is_valid_http_header_name(std::string_view name)
{
	if (name.empty())
		return false;
	for (unsigned char c : name) {
		/* RFC 9110 §5.6.2 token characters (rejects whitespace, ':', and CTLs). */
		if (c <= 0x20u || c >= 0x7Fu || c == ':')
			return false;
	}
	return true;
}

int read_chunked_body(int fd, std::string &buf, size_t &cursor, std::string &out_body)
{
	char tmp[4096];
	auto ensure_bytes = [&](size_t need) -> int {
		while (buf.size() - cursor < need) {
			if (cursor > 0u && cursor >= 4096u) {
				buf.erase(0u, cursor);
				cursor = 0u;
			}
			ssize_t n = recv_some(fd, tmp, sizeof(tmp));
			if (n <= 0)
				return -1;
			buf.append(tmp, static_cast<size_t>(n));
		}
		return 0;
	};

	auto read_crlf_line = [&](std::string &line, size_t max_len) -> int {
		size_t scan = cursor;
		for (;;) {
			size_t pos = buf.find("\r\n", scan);
			if (pos != std::string::npos) {
				if (pos - cursor > max_len)
					return 400;
				std::string_view sv(buf.data() + cursor, pos - cursor);
				if (has_bare_cr_or_lf(sv))
					return 400;
				line.assign(sv.data(), sv.size());
				cursor = pos + 2u;
				return 0;
			}
			if (buf.size() - cursor > max_len + 2u)
				return 400;
			if (cursor > 0u && cursor >= 4096u) {
				buf.erase(0u, cursor);
				cursor = 0u;
			}
			scan = (buf.size() > cursor) ? (buf.size() - 1u) : cursor;
			ssize_t n = recv_some(fd, tmp, sizeof(tmp));
			if (n <= 0)
				return -1;
			buf.append(tmp, static_cast<size_t>(n));
		}
	};

	out_body.clear();
	for (;;) {
		std::string size_line;
		int lrc = read_crlf_line(size_line, 1024u);
		if (lrc != 0)
			return lrc;
		size_t semi = size_line.find(';');
		std::string hex_s = trim_ws(semi == std::string::npos
						    ? std::string_view(size_line)
						    : std::string_view(size_line).substr(0u, semi));
		if (hex_s.empty())
			return 400;
		uint64_t chunk_len = 0u;
		for (char c : hex_s) {
			uint64_t d = 0u;
			if (c >= '0' && c <= '9')      d = static_cast<uint64_t>(c - '0');
			else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + (c - 'a'));
			else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(10 + (c - 'A'));
			else return 400;
			if (chunk_len > (kMaxHttpBodyBytes - d) / 16u)
				return 413;
			chunk_len = (chunk_len << 4) | d;
		}

		if (chunk_len == 0u) {
			/* Consume optional trailer headers up to empty line. */
			size_t trailer_bytes = 0u;
			for (;;) {
				std::string tline;
				int trc = read_crlf_line(tline, kMaxHttpHeaderBytes);
				if (trc != 0)
					return trc;
				if (tline.empty())
					return 0;
				size_t tcolon = tline.find(':');
				if (tcolon == std::string::npos ||
				    !is_valid_http_header_name(std::string_view(tline).substr(0u, tcolon)))
					return 400;
				trailer_bytes += tline.size() + 2u;
				if (trailer_bytes > kMaxHttpHeaderBytes)
					return 413;
			}
		}

		if (chunk_len > kMaxHttpBodyBytes - out_body.size())
			return 413;

		size_t rem = static_cast<size_t>(chunk_len);
		while (rem > 0u) {
			if (cursor == buf.size()) {
				buf.clear();
				cursor = 0u;
				size_t want = std::min(sizeof(tmp), rem);
				ssize_t n = recv_some(fd, tmp, want);
				if (n <= 0)
					return -1;
				out_body.append(tmp, static_cast<size_t>(n));
				rem -= static_cast<size_t>(n);
			} else {
				size_t take = std::min(rem, buf.size() - cursor);
				out_body.append(buf.data() + cursor, take);
				cursor += take;
				rem -= take;
			}
		}

		int crc = ensure_bytes(2u);
		if (crc != 0)
			return crc;
		if (buf[cursor] != '\r' || buf[cursor + 1u] != '\n')
			return 400;
		cursor += 2u;
	}
}

/* Returns 0 on valid request, >0 HTTP error code on client error, -1 on EOF/IO error. */
int read_http_request(int fd, HttpRequest &out)
{
	std::string buf;
	buf.reserve(4096);
	char tmp[4096];
	size_t hdr_end = std::string::npos;

	while (hdr_end == std::string::npos) {
		size_t search_from = (buf.size() >= 3u) ? (buf.size() - 3u) : 0u;
		ssize_t n = recv_some(fd, tmp, sizeof(tmp));
		if (n <= 0)
			return -1;
		buf.append(tmp, static_cast<size_t>(n));
		hdr_end = buf.find("\r\n\r\n", search_from);
		const size_t hdr_bytes = (hdr_end == std::string::npos) ? buf.size() : hdr_end;
		if (hdr_bytes > kMaxHttpHeaderBytes)
			return 413;
	}

	std::string_view hdr_block(buf.data(), hdr_end);
	size_t line_end = hdr_block.find("\r\n");
	std::string_view req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
	if (has_bare_cr_or_lf(req_line))
		return 400;

	size_t sp1 = req_line.find(' ');
	if (sp1 == std::string::npos || sp1 == 0u)
		return 400;
	size_t sp2 = req_line.find(' ', sp1 + 1u);
	if (sp2 == std::string::npos || sp2 == sp1 + 1u || sp2 + 1u >= req_line.size())
		return 400;
	if (req_line.find(' ', sp2 + 1u) != std::string_view::npos)
		return 400;

	out.method = std::string(req_line.substr(0, sp1));
	std::string raw_path(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
	size_t qmark = raw_path.find('?');
	out.path = (qmark == std::string::npos) ? raw_path : raw_path.substr(0, qmark);

	bool has_content_len = false;
	bool is_chunked = false;
	bool expect_continue = false;
	size_t content_len = 0u;
	if (line_end != std::string::npos) {
		size_t pos = line_end + 2u;
		while (pos < hdr_block.size()) {
			size_t next = hdr_block.find("\r\n", pos);
			std::string_view line = (next == std::string::npos)
						? hdr_block.substr(pos)
						: hdr_block.substr(pos, next - pos);
			if (has_bare_cr_or_lf(line))
				return 400;
			size_t colon = line.find(':');
			if (colon == std::string::npos)
				return 400;
			std::string_view raw_name = line.substr(0u, colon);
			if (!is_valid_http_header_name(raw_name))
				return 400;
			std::string k = lower_ascii(raw_name);
			std::string v = trim_ws(line.substr(colon + 1u));
			if (k == "content-length") {
				if (has_content_len || v.empty())
					return 400;
				for (char c : v) {
					if (c < '0' || c > '9')
						return 400;
				}
				char *ep = nullptr;
				errno = 0;
				unsigned long long cl = std::strtoull(v.c_str(), &ep, 10);
				if (errno != 0 || !ep || *ep != '\0')
					return 413;
				if (cl > kMaxHttpBodyBytes)
					return 413;
				content_len = static_cast<size_t>(cl);
				has_content_len = true;
			} else if (k == "transfer-encoding") {
				if (is_chunked)
					return 400;
				std::string te = lower_ascii(v);
				if (te == "chunked")
					is_chunked = true;
				else
					return 400;
			} else if (k == "expect") {
				if (lower_ascii(v) == "100-continue")
					expect_continue = true;
			}
			if (next == std::string::npos)
				break;
			pos = next + 2u;
		}
	}

	if (is_chunked && has_content_len)
		return 400;

	if (expect_continue) {
		static constexpr const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
		if (!send_all(fd, kContinue, sizeof(kContinue) - 1u))
			return -1;
	}

	size_t body_start = hdr_end + 4u;
	if (is_chunked)
		return read_chunked_body(fd, buf, body_start, out.body);

	out.body.clear();
	out.body.reserve(content_len);
	if (buf.size() > body_start) {
		size_t avail = std::min(content_len, buf.size() - body_start);
		out.body.append(buf.data() + body_start, avail);
	}
	while (out.body.size() < content_len) {
		size_t want = std::min(sizeof(tmp), content_len - out.body.size());
		ssize_t n = recv_some(fd, tmp, want);
		if (n <= 0)
			return -1;
		out.body.append(tmp, static_cast<size_t>(n));
	}
	return 0;
}

void parse_common_sampling(const JsonValue &j, GenerateRequest &req, uint32_t default_max_tokens)
{
	constexpr int64_t kMaxInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
	req.max_tokens = default_max_tokens;
	if (const JsonValue *mt = j.find("max_completion_tokens"); mt && mt->is_number()) {
		int64_t v = std::clamp<int64_t>(mt->as_int(default_max_tokens), 0, kMaxInt32);
		req.max_tokens = static_cast<uint32_t>(v);
	} else if (const JsonValue *mt2 = j.find("max_tokens"); mt2 && mt2->is_number()) {
		int64_t v = std::clamp<int64_t>(mt2->as_int(default_max_tokens), 0, kMaxInt32);
		req.max_tokens = static_cast<uint32_t>(v);
	}

	if (const JsonValue *t = j.find("temperature"); t && t->is_number()) {
		double tv = t->as_double(0.0);
		if (std::isfinite(tv))
			req.temperature = static_cast<float>(std::clamp(tv, 0.0, 100.0));
	}
	if (const JsonValue *tp = j.find("top_p"); tp && tp->is_number()) {
		double pv = tp->as_double(0.95);
		if (std::isfinite(pv))
			req.top_p = static_cast<float>(std::clamp(pv, 0.01, 1.0));
	}
	if (const JsonValue *tk = j.find("top_k"); tk && tk->is_number()) {
		int64_t kv = std::clamp<int64_t>(tk->as_int(40), 0, kMaxInt32);
		req.top_k = static_cast<int32_t>(kv);
	}
	if (const JsonValue *sd = j.find("seed"); sd && sd->is_number()) {
		req.seed = static_cast<uint64_t>(sd->as_int(42));
		req.has_seed = true;
	}
	if (const JsonValue *st = j.find("stop")) {
		if (st->is_string() && !st->as_string().empty()) {
			req.stop_strings.push_back(st->as_string());
		} else if (st->is_array()) {
			for (const JsonValue &el : st->as_array()) {
				if (el.is_string() && !el.as_string().empty()) {
					req.stop_strings.push_back(el.as_string());
					if (req.stop_strings.size() >= 8u)
						break;
				}
			}
		}
	}
}

std::string extract_message_text(const JsonValue &content_val)
{
	if (content_val.is_string())
		return content_val.as_string();
	if (content_val.is_array()) {
		std::string out;
		for (const JsonValue &part : content_val.as_array()) {
			if (!part.is_object())
				continue;
			const JsonValue *t = part.find("text");
			if (t && t->is_string()) {
				if (!out.empty())
					out.push_back('\n');
				out.append(t->as_string());
			}
		}
		return out;
	}
	return {};
}

/* Parse OpenAI chat messages, including assistant tool_calls history and tool results. */
int parse_chat_messages(const JsonValue &msgs, std::vector<ChatMessage> &out, std::string &err)
{
	out.clear();
	out.reserve(msgs.as_array().size());
	for (const JsonValue &mv : msgs.as_array()) {
		if (!mv.is_object()) {
			err = "each message must be an object";
			return -EINVAL;
		}
		ChatMessage cm;
		if (const JsonValue *rv = mv.find("role"); rv && rv->is_string())
			cm.role = rv->as_string();
		if (cm.role == "developer")
			cm.role = "system";
		else if (cm.role == "function")
			cm.role = "tool";
		if (const JsonValue *cv = mv.find("content"))
			cm.content = extract_message_text(*cv);
		if (cm.role == "assistant") {
			if (const JsonValue *rc = mv.find("reasoning_content"); rc && rc->is_string())
				cm.reasoning_content = rc->as_string();
			if (const JsonValue *tc = mv.find("tool_calls")) {
				if (parse_message_tool_calls(*tc, cm.tool_calls, &err) != 0)
					return -EINVAL;
			}
		} else if (cm.role == "tool") {
			if (const JsonValue *id = mv.find("tool_call_id"); id && id->is_string())
				cm.tool_call_id = id->as_string();
		}
		if (cm.role == "assistant" || cm.role == "tool") {
			if (const JsonValue *nm = mv.find("name"); nm && nm->is_string())
				cm.name = nm->as_string();
		}
		out.push_back(std::move(cm));
	}
	return 0;
}

struct ResponseFormat {
	enum class Kind : uint8_t {
		Text,
		JsonObject,
		JsonSchema,
	};
	Kind             kind   = Kind::Text;
	const JsonValue *schema = nullptr; /* JsonSchema */
};

int parse_response_format(const JsonValue *rf, ResponseFormat &out, std::string &err)
{
	out = ResponseFormat{};
	if (!rf || rf->is_null())
		return 0;
	const JsonValue *type = rf->is_object() ? rf->find("type") : nullptr;
	if (!type || !type->is_string()) {
		err = "'response_format' must be an object with a string 'type'";
		return -EINVAL;
	}
	const std::string &t = type->as_string();
	if (t == "text")
		return 0;
	if (t == "json_object") {
		out.kind = ResponseFormat::Kind::JsonObject;
		return 0;
	}
	if (t == "json_schema") {
		const JsonValue *js = rf->find("json_schema");
		if (!js || !js->is_object()) {
			err = "response_format.json_schema must be an object";
			return -EINVAL;
		}
		const JsonValue *schema = js->find("schema");
		if (!schema || !(schema->is_object() || schema->is_bool())) {
			err = "response_format.json_schema.schema must be a JSON schema object";
			return -EINVAL;
		}
		out.kind   = ResponseFormat::Kind::JsonSchema;
		out.schema = schema;
		return 0;
	}
	err = "unsupported response_format type '" + t + "' (expected text, json_object or json_schema)";
	return -EINVAL;
}

/* OpenAI tool_calls entry; index >= 0 adds the streaming delta index. */
JsonValue tool_call_json(const ParsedToolCall &c, const std::string &id, int64_t index)
{
	JsonValue fn = JsonValue::make_object();
	fn["name"]      = c.name;
	fn["arguments"] = c.arguments;
	JsonValue tc = JsonValue::make_object();
	if (index >= 0)
		tc["index"] = index;
	tc["id"]       = id;
	tc["type"]     = "function";
	tc["function"] = std::move(fn);
	return tc;
}

/*
 * Grammar for a chat request: forced tool calls (tool_choice "required" / named
 * function), tool calls or a JSON answer ("auto" + response_format), or a plain
 * response_format. out stays empty when the request is unconstrained. root
 * carries the optional reasoning block that may precede the answer.
 */
int build_request_grammar(bool tools_active, ToolCallFormat fmt, const std::vector<ToolFunction> &tools,
			  const ToolChoice &choice, bool parallel, const ResponseFormat &rf,
			  const GrammarRootOptions &root, std::shared_ptr<const Grammar> &out, std::string &err)
{
	out.reset();
	const bool forced = tools_active && (choice.mode == ToolChoiceMode::Required ||
					     choice.mode == ToolChoiceMode::Function);
	const bool wants_json = rf.kind != ResponseFormat::Kind::Text;
	if (!forced && !wants_json)
		return 0;
	auto g = std::make_shared<Grammar>();
	int rc = 0;
	if (tools_active) {
		ToolGrammarSpec spec;
		spec.fmt                = fmt;
		spec.tools              = &tools;
		spec.choice             = choice;
		spec.parallel           = parallel;
		spec.allow_json_content = !forced;
		spec.content_schema     = rf.kind == ResponseFormat::Kind::JsonSchema ? rf.schema : nullptr;
		spec.root               = root;
		rc = build_tool_call_grammar(spec, *g, &err);
	} else if (rf.kind == ResponseFormat::Kind::JsonObject) {
		rc = build_json_object_grammar(*g, &err, root);
	} else {
		rc = build_json_schema_grammar(*rf.schema, *g, &err, root);
	}
	if (rc != 0) {
		if (err.empty())
			err = "invalid response_format or tool parameter schema";
		return rc;
	}
	out = std::move(g);
	return 0;
}

} /* namespace */

CinderServer::CinderServer() = default;

CinderServer::~CinderServer()
{
	stop();
}

int CinderServer::start(const ServerOptions &opts, std::string *err)
{
	stop();

	opts_        = opts;
	model_alias_ = opts_.model_alias.empty()
		       ? basename_of(opts_.engine.model_path)
		       : opts_.model_alias;
	if (opts_.max_queue == 0u)
		opts_.max_queue = 16u;
	max_conns_ = std::max<uint32_t>(64u, opts_.max_queue * 4u + 16u);

	if (::pipe(wake_pipe_) != 0) {
		set_err(err, "pipe() failed");
		return -errno;
	}
	for (int i = 0; i < 2; i++) {
		int fl = fcntl(wake_pipe_[i], F_GETFL, 0);
		if (fl >= 0)
			(void)fcntl(wake_pipe_[i], F_SETFL, fl | O_NONBLOCK);
		(void)fcntl(wake_pipe_[i], F_SETFD, FD_CLOEXEC);
	}

	struct addrinfo hints{};
	hints.ai_family   = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_flags    = AI_PASSIVE;
	std::string port_s = std::to_string(opts_.port);

	struct addrinfo *res = nullptr;
	int grc = ::getaddrinfo(opts_.host.empty() ? "127.0.0.1" : opts_.host.c_str(),
				port_s.c_str(), &hints, &res);
	if (grc != 0 || !res) {
		set_err(err, std::string("getaddrinfo failed: ") + gai_strerror(grc));
		stop();
		return -EINVAL;
	}

	int fd = -1;
	int last_err = EADDRINUSE;
	for (struct addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
		fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
		if (fd < 0) {
			last_err = errno;
			continue;
		}
		(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
		int one = 1;
		(void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 64) == 0)
			break;
		last_err = errno;
		::close(fd);
		fd = -1;
	}
	::freeaddrinfo(res);

	if (fd < 0) {
		set_err(err, "failed to bind/listen on " + opts_.host + ":" + port_s);
		stop();
		return -last_err;
	}

	listen_fd_ = fd;
	struct sockaddr_storage ss{};
	socklen_t slen = sizeof(ss);
	if (::getsockname(listen_fd_, reinterpret_cast<struct sockaddr *>(&ss), &slen) == 0) {
		if (ss.ss_family == AF_INET)
			bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in *>(&ss)->sin_port);
		else if (ss.ss_family == AF_INET6)
			bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in6 *>(&ss)->sin6_port);
	}

	stop_requested_.store(false, std::memory_order_release);
	phase_.store(Phase::Loading, std::memory_order_release);
	init_error_.clear();

	worker_thread_ = std::thread(&CinderServer::worker_loop, this);
	accept_thread_ = std::thread(&CinderServer::accept_loop, this);
	return 0;
}

int CinderServer::wait_ready(uint32_t timeout_ms, std::string *err)
{
	std::unique_lock<std::mutex> lk(phase_mu_);
	auto pred = [&]() {
		Phase p = phase_.load(std::memory_order_acquire);
		return p != Phase::Loading;
	};
	if (timeout_ms == 0u) {
		phase_cv_.wait(lk, pred);
	} else {
		if (!phase_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred)) {
			set_err(err, "timed out waiting for cinder-serve model load");
			return -ETIMEDOUT;
		}
	}
	Phase p = phase_.load(std::memory_order_acquire);
	if (p == Phase::Ready)
		return 0;
	set_err(err, init_error_.empty() ? "server failed to initialize" : init_error_);
	return -EIO;
}

void CinderServer::fail_pending_jobs(std::deque<std::shared_ptr<PendingJob>> &jobs,
				     const char *err_msg) const
{
	for (auto &j : jobs) {
		std::lock_guard<std::mutex> jlk(j->mu);
		j->stats.cancelled = true;
		j->rc              = -ECANCELED;
		j->err             = err_msg ? err_msg : "request cancelled";
		j->done            = true;
		j->cv.notify_all();
	}
	jobs.clear();
}

void CinderServer::record_job_metrics(const RunStats &st, uint64_t dur_us)
{
	prompt_tokens_total_.fetch_add(st.prompt_tokens, std::memory_order_relaxed);
	output_tokens_total_.fetch_add(st.generated_tokens, std::memory_order_relaxed);
	request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
	spec_drafted_total_.fetch_add(st.spec_drafted, std::memory_order_relaxed);
	spec_accepted_total_.fetch_add(st.spec_accepted, std::memory_order_relaxed);
}

void CinderServer::stop()
{
	bool was_ready = false;
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		was_ready = (phase_.load(std::memory_order_acquire) == Phase::Ready);
		stop_requested_.store(true, std::memory_order_release);
		phase_.store(Phase::Stopping, std::memory_order_release);
	}
	phase_cv_.notify_all();

	/* Wake accept_loop */
	if (wake_pipe_[1] >= 0) {
		char b = 1;
		(void)::write(wake_pipe_[1], &b, 1);
	}

	/* Cancel active job(s) & fail queued jobs (only touch engine if init finished) */
	if (was_ready)
		engine_.cancel_all_batch_requests();
	std::deque<std::shared_ptr<PendingJob>> drained_queue;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		drained_queue.swap(queue_);
	}
	fail_pending_jobs(drained_queue, "server shutting down");
	queue_cv_.notify_all();

	if (accept_thread_.joinable())
		accept_thread_.join();

	/* Interrupt any idle/trickling client sockets and wait for active HTTP threads */
	{
		std::unique_lock<std::mutex> lk(conn_mu_);
		for (int cfd : active_fds_)
			(void)::shutdown(cfd, SHUT_RDWR);
		conn_cv_.wait(lk, [&]() { return active_conns_ == 0u; });
	}

	if (worker_thread_.joinable())
		worker_thread_.join();

	/* All HTTP and worker threads are stopped: safe to shut down engine now. */
	engine_.shutdown();
	{
		/* The trie belongs to this model's tokenizer; a restart may load another model. */
		std::lock_guard<std::mutex> lk(trie_mu_);
		token_trie_.reset();
	}

	if (listen_fd_ >= 0) {
		::close(listen_fd_);
		listen_fd_ = -1;
	}
	for (int i = 0; i < 2; i++) {
		if (wake_pipe_[i] >= 0) {
			::close(wake_pipe_[i]);
			wake_pipe_[i] = -1;
		}
	}
	bound_port_ = 0u;
}

void CinderServer::worker_loop()
{
	std::string err;
	int rc = engine_.init(opts_.engine, &err);
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (rc == 0 && !stop_requested_.load(std::memory_order_acquire)) {
			phase_.store(Phase::Ready, std::memory_order_release);
		} else {
			init_error_ = err.empty() ? "engine init failed" : err;
			phase_.store(stop_requested_.load(std::memory_order_acquire)
					     ? Phase::Stopping
					     : Phase::Failed,
				     std::memory_order_release);
		}
	}
	phase_cv_.notify_all();

	if (rc != 0)
		return;

	static constexpr size_t kMaxPendingTokens = 4096u;
	auto make_queued_on_token = [](const std::shared_ptr<PendingJob> &job) -> TokenCallback {
		return [job](int32_t tok_id, const std::string &piece) {
			if (job->cancel_flag.load(std::memory_order_relaxed))
				return;
			{
				std::lock_guard<std::mutex> jlk(job->mu);
				if (job->token_queue.size() >= kMaxPendingTokens) {
					job->cancel_flag.store(true, std::memory_order_relaxed);
				} else {
					job->token_queue.emplace_back(tok_id, piece);
				}
			}
			job->cv.notify_one();
		};
	};

	const uint32_t max_slots = std::max<uint32_t>(1u, engine_.max_batch_slots());
	bool more_work = false;
	for (;;) {
		std::deque<std::shared_ptr<PendingJob>> newly_queued;
		std::deque<std::shared_ptr<PendingJob>> cancelled_queued;
		bool has_external_waiters = false;
		const BatchRuntimeStatus bstat = engine_.batch_status();
		const uint32_t cur_active = bstat.active_slots;
		const uint32_t free_slots = (bstat.pending_slots == 0u && max_slots > cur_active)
						    ? (max_slots - cur_active)
						    : 0u;
		{
			std::unique_lock<std::mutex> lk(queue_mu_);
			if (!more_work && queue_.empty() &&
			    !stop_requested_.load(std::memory_order_acquire)) {
				queue_cv_.wait(lk, [&]() {
					return stop_requested_.load(std::memory_order_acquire) ||
					       !queue_.empty();
				});
			}
			if (stop_requested_.load(std::memory_order_acquire)) {
				engine_.cancel_all_batch_requests();
				cancelled_queued.swap(queue_);
			} else {
				/* Sweep cancelled jobs directly from queue_ so disconnected
				 * queued clients never stall holding sockets or queue slots. */
				auto it = queue_.begin();
				while (it != queue_.end()) {
					const auto &j = *it;
					if (j->req.cancel_flag &&
					    j->req.cancel_flag->load(std::memory_order_relaxed)) {
						cancelled_queued.push_back(j);
						it = queue_.erase(it);
					} else {
						++it;
					}
				}

				/* Pop at most free_slots jobs so excess waiting requests stay
				 * in queue_, preserving --max-queue 503 backpressure and accurate
				 * queued_requests telemetry. */
				while (newly_queued.size() < free_slots && !queue_.empty()) {
					newly_queued.push_back(std::move(queue_.front()));
					queue_.pop_front();
				}
				has_external_waiters = !queue_.empty();
			}
		}

		fail_pending_jobs(cancelled_queued,
				  stop_requested_.load(std::memory_order_acquire)
					  ? "server shutting down"
					  : "request cancelled while queued");

		uint32_t submitted = 0u;
		for (auto &job : newly_queued) {
			requests_total_.fetch_add(1u, std::memory_order_relaxed);
			if (job->req.constraint)
				constrained_requests_total_.fetch_add(1u, std::memory_order_relaxed);
			const auto t0 = std::chrono::steady_clock::now();
			BatchSubmitItem bitem{};
			bitem.req      = job->req;
			bitem.on_token = make_queued_on_token(job);
			bitem.on_done  = [this, job, t0](int jrc,
							 const RunStats &st,
							 const std::string &jerr) {
				const auto t1 = std::chrono::steady_clock::now();
				const uint64_t dur_us = static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
				record_job_metrics(st, dur_us);
				{
					std::lock_guard<std::mutex> jlk(job->mu);
					job->stats = st;
					job->rc    = jrc;
					job->err   = jerr;
					job->done  = true;
				}
				job->cv.notify_all();
			};
			int src = engine_.submit_batch_request(std::move(bitem));
			if (src != 0) {
				std::lock_guard<std::mutex> jlk(job->mu);
				job->rc   = src;
				job->err  = "failed to submit batch request";
				job->done = true;
				job->cv.notify_all();
			} else {
				submitted++;
				more_work = true;
			}
		}

		if (more_work) {
			active_requests_.store(
				std::min<uint64_t>(max_slots, static_cast<uint64_t>(cur_active) + submitted),
				std::memory_order_relaxed);
			std::string berr;
			more_work = engine_.step_batch(&berr, has_external_waiters);
			active_requests_.store(engine_.batch_status().active_slots,
					       std::memory_order_relaxed);
		} else if (stop_requested_.load(std::memory_order_acquire)) {
			break;
		}
	}
	active_requests_.store(0u, std::memory_order_relaxed);
}

void CinderServer::accept_loop()
{
	while (!stop_requested_.load(std::memory_order_acquire)) {
		struct pollfd pfds[2]{};
		pfds[0].fd     = listen_fd_;
		pfds[0].events = POLLIN;
		pfds[1].fd     = wake_pipe_[0];
		pfds[1].events = POLLIN;

		int rc = ::poll(pfds, 2, -1);
		if (rc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pfds[1].revents & POLLIN) {
			char drain[32];
			(void)::read(wake_pipe_[0], drain, sizeof(drain));
			if (stop_requested_.load(std::memory_order_acquire))
				break;
		}
		if (pfds[0].revents & POLLIN) {
			int cfd = ::accept(listen_fd_, nullptr, nullptr);
			if (cfd < 0)
				continue;
			(void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
			int one = 1;
			(void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
			int nodelay = 1;
			(void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
			struct timeval tv{};
			tv.tv_sec = 30;
			(void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
			(void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

			bool admitted = false;
			{
				std::lock_guard<std::mutex> lk(conn_mu_);
				if (!stop_requested_.load(std::memory_order_acquire) &&
				    active_conns_ < max_conns_) {
					active_conns_++;
					active_fds_.insert(cfd);
					admitted = true;
				}
			}
			if (!admitted) {
				send_json_error(cfd, 503, "too many concurrent connections", "service_unavailable");
				::close(cfd);
				continue;
			}

			try {
				std::thread([this, cfd]() {
					struct ConnGuard {
						CinderServer *self;
						int fd;
						~ConnGuard()
						{
							{
								std::lock_guard<std::mutex> lk(self->conn_mu_);
								self->active_fds_.erase(fd);
								::close(fd);
								self->active_conns_--;
							}
							self->conn_cv_.notify_all();
						}
					} guard{this, cfd};
					try {
						handle_connection(cfd);
					} catch (...) {
						/* Prevent uncaught client-induced exceptions (e.g. bad_alloc) from terminating daemon. */
					}
				}).detach();
			} catch (...) {
				{
					std::lock_guard<std::mutex> lk(conn_mu_);
					active_fds_.erase(cfd);
					active_conns_--;
				}
				conn_cv_.notify_all();
				send_json_error(cfd, 503, "unable to spawn connection handler", "service_unavailable");
				::close(cfd);
			}
		}
	}
}

bool CinderServer::reasoning_enabled_for_model() const
{
	if (opts_.reasoning_format == ReasoningFormat::None)
		return false;
	if (opts_.reasoning_format == ReasoningFormat::DeepSeek)
		return true;
	ArchKind a = engine_.config().arch;
	return a == ArchKind::Qwen3 || a == ArchKind::Qwen35 ||
	       a == ArchKind::Qwen35Moe || a == ArchKind::Qwen4Exp;
}

std::string CinderServer::format_health_json(int &http_code) const
{
	Phase p = phase_.load(std::memory_order_acquire);
	JsonValue root = JsonValue::make_object();
	root["model"] = model_alias_;
	root["mode"]  = exec_mode_name(opts_.engine.mode);
	if (p == Phase::Ready) {
		http_code         = 200;
		root["status"]    = "ok";
		root["zero_copy"] = engine_.is_zero_copy();
	} else if (p == Phase::Loading) {
		http_code      = 503;
		root["status"] = "loading";
	} else if (p == Phase::Failed) {
		http_code      = 500;
		root["status"] = "error";
		std::lock_guard<std::mutex> lk(phase_mu_);
		root["error"]  = init_error_;
	} else {
		http_code      = 503;
		root["status"] = "stopping";
	}
	return json_stringify(root);
}

std::string CinderServer::format_models_json() const
{
	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	JsonValue data = JsonValue::make_array();
	if (phase_.load(std::memory_order_acquire) == Phase::Ready) {
		JsonValue m = JsonValue::make_object();
		m["id"]       = model_alias_;
		m["object"]   = "model";
		m["created"]  = static_cast<int64_t>(std::time(nullptr));
		m["owned_by"] = "cinder";
		data.push_back(std::move(m));
	}
	root["data"] = std::move(data);
	return json_stringify(root);
}

std::string CinderServer::format_status_json() const
{
	Phase p = phase_.load(std::memory_order_acquire);
	const char *reg = (p == Phase::Ready) ? "ready" :
			  (p == Phase::Loading) ? "loading" :
			  (p == Phase::Stopping) ? "stopping" : "failed";
	uint64_t active = active_requests_.load(std::memory_order_relaxed);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		queued = queue_.size();
	}

	PrefixCacheStats pcs{};
	BatchRuntimeStatus bs{};
	KvPoolRuntimeStats kvs{};
	bs.max_slots = opts_.engine.max_batch_size;
	kvs.pool.kv_type_k = opts_.engine.kv_type_k;
	kvs.pool.kv_type_v = opts_.engine.kv_type_v;
	if (p == Phase::Ready) {
		pcs = engine_.prefix_cache_stats();
		bs  = engine_.batch_status();
		kvs = engine_.kv_pool_stats();
		if (bs.max_slots <= 1u) {
			bs.active_slots     = static_cast<uint32_t>(active);
			bs.spec_mode_active = (active > 0u && opts_.engine.mode == ExecMode::Speculative);
		} else {
			queued += bs.pending_slots;
		}
	}
	const char *ph = (p == Phase::Failed) ? "failed" :
			 (p == Phase::Loading) ? "loading" :
			 (p == Phase::Stopping) ? "stopping" :
			 (active > 0u || bs.pending_slots > 0u) ? "active" : "idle";

	JsonValue st = JsonValue::make_object();
	st["phase"]           = ph;
	st["active_requests"] = static_cast<int64_t>(active);
	st["queued_requests"] = static_cast<int64_t>(queued);

	JsonValue pc = JsonValue::make_object();
	pc["entries"]      = static_cast<int64_t>(pcs.entries);
	pc["bytes"]        = static_cast<int64_t>(pcs.bytes);
	pc["hits"]         = static_cast<int64_t>(pcs.hits);
	pc["misses"]       = static_cast<int64_t>(pcs.misses);
	pc["saved_tokens"] = static_cast<int64_t>(pcs.saved_tokens);

	JsonValue bo = JsonValue::make_object();
	bo["batch_size"]       = static_cast<int64_t>(bs.active_slots);
	bo["max_batch_size"]   = static_cast<int64_t>(bs.max_slots);
	bo["decoding_slots"]   = static_cast<int64_t>(bs.decoding_slots);
	bo["prefilling_slots"] = static_cast<int64_t>(bs.prefilling_slots);
	bo["spec_mode_active"] = bs.spec_mode_active;

	JsonValue kv = JsonValue::make_object();
	kv["block_size"]        = static_cast<int64_t>(kvs.pool.block_size);
	kv["total_blocks"]      = static_cast<int64_t>(kvs.pool.total_blocks);
	kv["used_blocks"]       = static_cast<int64_t>(kvs.pool.used_blocks);
	kv["warm_blocks"]       = static_cast<int64_t>(kvs.pool.warm_blocks);
	kv["free_blocks"]       = static_cast<int64_t>(kvs.pool.free_blocks);
	kv["shared_block_hits"] = static_cast<int64_t>(kvs.pool.shared_block_hits);
	kv["block_evictions"]   = static_cast<int64_t>(kvs.pool.block_evictions);
	kv["preemptions"]       = static_cast<int64_t>(kvs.preemptions);
	kv["kv_type_k"]         = kv_cache_type_name(kvs.pool.kv_type_k);
	kv["kv_type_v"]         = kv_cache_type_name(kvs.pool.kv_type_v);

	JsonValue cobj = JsonValue::make_object();
	cobj["registration"] = reg;
	cobj["mode"]         = exec_mode_name(opts_.engine.mode);
	cobj["zero_copy"]    = (p == Phase::Ready) ? engine_.is_zero_copy() : false;
	cobj["status"]       = std::move(st);
	cobj["prefix_cache"] = std::move(pc);
	cobj["batch"]        = std::move(bo);
	cobj["kv_pool"]      = std::move(kv);

	JsonValue item = JsonValue::make_object();
	item["id"]     = model_alias_;
	item["cinder"] = std::move(cobj);

	JsonValue data = JsonValue::make_array();
	data.push_back(std::move(item));

	JsonValue root = JsonValue::make_object();
	root["object"] = "list";
	root["data"]   = std::move(data);
	return json_stringify(root);
}

std::string CinderServer::format_metrics() const
{
	uint64_t active = active_requests_.load(std::memory_order_relaxed);
	size_t queued = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		queued = queue_.size();
	}
	PrefixCacheStats pcs{};
	BatchRuntimeStatus bs{};
	KvPoolRuntimeStats kvs{};
	bs.max_slots = opts_.engine.max_batch_size;
	if (phase_.load(std::memory_order_acquire) == Phase::Ready) {
		pcs = engine_.prefix_cache_stats();
		bs  = engine_.batch_status();
		kvs = engine_.kv_pool_stats();
		if (bs.max_slots <= 1u) {
			bs.active_slots     = static_cast<uint32_t>(active);
			bs.spec_mode_active = (active > 0u && opts_.engine.mode == ExecMode::Speculative);
		} else {
			queued += bs.pending_slots;
		}
	}

	double dur_s = static_cast<double>(request_duration_us_total_.load(std::memory_order_relaxed)) * 1e-6;
	std::ostringstream ss;
	ss << "# TYPE cinder_serve_requests_total counter\n"
	   << "cinder_serve_requests_total " << requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_active_requests gauge\n"
	   << "cinder_serve_active_requests " << active << "\n"
	   << "# TYPE cinder_serve_queued_requests gauge\n"
	   << "cinder_serve_queued_requests " << queued << "\n"
	   << "# TYPE cinder_serve_batch_size gauge\n"
	   << "cinder_serve_batch_size " << bs.active_slots << "\n"
	   << "# TYPE cinder_serve_max_batch_size gauge\n"
	   << "cinder_serve_max_batch_size " << bs.max_slots << "\n"
	   << "# TYPE cinder_serve_spec_mode_active gauge\n"
	   << "cinder_serve_spec_mode_active " << (bs.spec_mode_active ? 1 : 0) << "\n"
	   << "# TYPE cinder_serve_prompt_tokens_total counter\n"
	   << "cinder_serve_prompt_tokens_total " << prompt_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_output_tokens_total counter\n"
	   << "cinder_serve_output_tokens_total " << output_tokens_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_request_duration_seconds_sum counter\n"
	   << "cinder_serve_request_duration_seconds_sum " << dur_s << "\n"
	   << "# TYPE cinder_serve_prefix_cache_hits_total counter\n"
	   << "cinder_serve_prefix_cache_hits_total " << pcs.hits << "\n"
	   << "# TYPE cinder_serve_prefix_cache_tokens_total counter\n"
	   << "cinder_serve_prefix_cache_tokens_total " << pcs.saved_tokens << "\n"
	   << "# TYPE cinder_serve_spec_drafted_total counter\n"
	   << "cinder_serve_spec_drafted_total " << spec_drafted_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_spec_accepted_total counter\n"
	   << "cinder_serve_spec_accepted_total " << spec_accepted_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_kv_blocks_total gauge\n"
	   << "cinder_serve_kv_blocks_total " << kvs.pool.total_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_used gauge\n"
	   << "cinder_serve_kv_blocks_used " << kvs.pool.used_blocks << "\n"
	   << "# TYPE cinder_serve_kv_blocks_warm gauge\n"
	   << "cinder_serve_kv_blocks_warm " << kvs.pool.warm_blocks << "\n"
	   << "# TYPE cinder_serve_kv_shared_hits_total counter\n"
	   << "cinder_serve_kv_shared_hits_total " << kvs.pool.shared_block_hits << "\n"
	   << "# TYPE cinder_serve_kv_preemptions_total counter\n"
	   << "cinder_serve_kv_preemptions_total " << kvs.preemptions << "\n"
	   << "# TYPE cinder_serve_constrained_requests_total counter\n"
	   << "cinder_serve_constrained_requests_total " << constrained_requests_total_.load(std::memory_order_relaxed) << "\n"
	   << "# TYPE cinder_serve_tool_calls_total counter\n"
	   << "cinder_serve_tool_calls_total " << tool_calls_total_.load(std::memory_order_relaxed) << "\n";
	return ss.str();
}

std::shared_ptr<const TokenTrie> CinderServer::token_trie()
{
	std::lock_guard<std::mutex> lk(trie_mu_);
	if (!token_trie_)
		token_trie_ = TokenTrie::build(engine_.tokenizer());
	return token_trie_;
}

void CinderServer::handle_connection(int fd)
{
	HttpRequest req;
	int rrc = read_http_request(fd, req);
	if (rrc < 0)
		return;
	if (rrc > 0) {
		send_json_error(fd, rrc, http_status_text(rrc));
		return;
	}

	auto require_method = [&](const char *expected) -> bool {
		if (req.method != expected) {
			send_json_error(fd, 405, "method not allowed");
			return false;
		}
		return true;
	};

	if (req.method == "OPTIONS") {
		send_http_response(fd, 204, "text/plain", "");
		return;
	}
	if (req.path == "/health" || req.path == "/v1/health") {
		if (!require_method("GET"))
			return;
		int code = 200;
		std::string body = format_health_json(code);
		send_http_response(fd, code, "application/json", body);
		return;
	}
	if (req.path == "/v1/models") {
		if (!require_method("GET"))
			return;
		send_http_response(fd, 200, "application/json", format_models_json());
		return;
	}
	if (req.path == "/v1/status") {
		if (!require_method("GET"))
			return;
		send_http_response(fd, 200, "application/json", format_status_json());
		return;
	}
	if (req.path == "/metrics") {
		if (!require_method("GET"))
			return;
		send_http_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", format_metrics());
		return;
	}
	if (req.path == "/v1/chat/completions") {
		if (!require_method("POST"))
			return;
		handle_chat_completions(fd, req.body);
		return;
	}
	if (req.path == "/v1/completions") {
		if (!require_method("POST"))
			return;
		handle_completions(fd, req.body);
		return;
	}

	send_json_error(fd, 404, "unknown endpoint: " + req.path);
}

bool CinderServer::parse_ready_json_request(int fd, const std::string &body, JsonValue &out)
{
	if (phase_.load(std::memory_order_acquire) != Phase::Ready) {
		send_json_error(fd, 503, "server not ready", "service_unavailable");
		return false;
	}
	std::string perr;
	JsonParseOptions po;
	po.preserve_key_order = true; /* tool schemas / response_format property order is significant */
	if (json_parse(body, out, &perr, po) != 0 || !out.is_object()) {
		send_json_error(fd, 400, perr.empty() ? "invalid JSON body" : perr);
		return false;
	}
	return true;
}

int CinderServer::enqueue_and_wait(int fd,
				   const std::shared_ptr<PendingJob> &job,
				   const char *&reject_msg)
{
	reject_msg = nullptr;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			reject_msg = "server shutting down";
			return 503;
		}
		if (queue_.size() >= opts_.max_queue) {
			reject_msg = "inference queue full";
			return 503;
		}
		queue_.push_back(job);
	}
	queue_cv_.notify_one();

	/*
	 * Wait for tokens and completion on the client's own HTTP handler thread,
	 * draining job->token_queue outside job->mu so worker_thread_ never blocks
	 * in ::send() on a slow or stalled client socket. Always wait for job->done
	 * even after cancellation/error so the worker releases the slot cleanly.
	 */
	std::deque<std::pair<int32_t, std::string>> local_tokens;
	for (;;) {
		bool is_done = false;
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (job->token_queue.empty() && !job->done) {
				job->cv.wait_for(jlk, std::chrono::milliseconds(25), [&]() {
					return !job->token_queue.empty() || job->done;
				});
			}
			if (!job->token_queue.empty())
				local_tokens.swap(job->token_queue);
			is_done = job->done;
		}

		if (!local_tokens.empty()) {
			try {
				for (const auto &tk : local_tokens) {
					if (job->cancel_flag.load(std::memory_order_relaxed))
						break;
					if (job->on_token)
						job->on_token(tk.first, tk.second);
				}
			} catch (...) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				queue_cv_.notify_one();
			}
			local_tokens.clear();
		}

		if (is_done)
			break;

		if (!job->cancel_flag.load(std::memory_order_relaxed) && peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			queue_cv_.notify_one();
		}
	}
	return 0;
}

void CinderServer::handle_chat_completions(int fd, const std::string &body)
{
	JsonValue j;
	if (!parse_ready_json_request(fd, body, j))
		return;

	const JsonValue *msgs_v = j.find("messages");
	if (!msgs_v || !msgs_v->is_array() || msgs_v->as_array().empty()) {
		send_json_error(fd, 400, "missing non-empty 'messages' array");
		return;
	}

	std::vector<ChatMessage> messages;
	std::string perr;
	if (parse_chat_messages(*msgs_v, messages, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}

	bool stream = false;
	if (const JsonValue *sv = j.find("stream"); sv && sv->is_bool())
		stream = sv->as_bool(false);

	bool include_usage = false;
	if (const JsonValue *so = j.find("stream_options"); so && so->is_object()) {
		if (const JsonValue *iu = so->find("include_usage"); iu && iu->is_bool())
			include_usage = iu->as_bool(false);
	}

	bool enable_thinking = opts_.default_enable_thinking;
	if (const JsonValue *ctk = j.find("chat_template_kwargs"); ctk && ctk->is_object()) {
		if (const JsonValue *et = ctk->find("enable_thinking"); et && et->is_bool())
			enable_thinking = et->as_bool(enable_thinking);
	}
	const bool split_reason = reasoning_enabled_for_model() && enable_thinking;

	/* OpenAI tool calling: tools / tool_choice / parallel_tool_calls. */
	std::vector<ToolFunction> tools;
	const JsonValue *tools_v = j.find("tools");
	if (tools_v && !tools_v->is_null() && parse_tools(*tools_v, tools, &perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	ToolChoice choice;
	if (parse_tool_choice(j.find("tool_choice"), tools, choice, &perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	bool parallel_calls = true;
	if (const JsonValue *pv = j.find("parallel_tool_calls"); pv && !pv->is_null()) {
		if (!pv->is_bool()) {
			send_json_error(fd, 400, "'parallel_tool_calls' must be a boolean");
			return;
		}
		parallel_calls = pv->as_bool(true);
	}
	const ToolCallFormat tool_fmt =
		tool_call_format_for(engine_.config().arch, engine_.tokenizer().has_llama3_chat_tokens());
	const bool tools_active = !tools.empty() && choice.mode != ToolChoiceMode::None;
	if (tools_active && tool_fmt == ToolCallFormat::None) {
		send_json_error(fd, 400, "tool calling is not supported for this model's chat template");
		return;
	}

	/* Structured outputs: response_format json_object / json_schema. */
	ResponseFormat rfmt;
	if (parse_response_format(j.find("response_format"), rfmt, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	/*
	 * With reasoning enabled the answer may follow one <think>...</think> block;
	 * the grammar admits it optionally, so the answer is constrained whether or
	 * not the model opens the block.
	 */
	GrammarRootOptions root_opts;
	if (split_reason) {
		root_opts.optional_block_open  = "<think>";
		root_opts.optional_block_close = "</think>";
	}
	std::shared_ptr<const Grammar> grammar;
	if (build_request_grammar(tools_active, tool_fmt, tools, choice, parallel_calls, rfmt, root_opts, grammar, perr) != 0) {
		send_json_error(fd, 400, perr);
		return;
	}
	std::shared_ptr<GrammarConstraint> gconstraint;
	if (grammar)
		gconstraint = std::make_shared<GrammarConstraint>(grammar, token_trie());
	std::shared_ptr<TokenConstraint> constraint = gconstraint;

	auto job = std::make_shared<PendingJob>();
	parse_common_sampling(j, job->req, opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);

	uint32_t sys_prefix_len = 0u;
	engine_.tokenizer().format_messages(
		engine_.config().arch, messages, true, enable_thinking,
		job->req.prompt_ids, &sys_prefix_len, tools_active ? tools_v : nullptr);
	job->req.prefix_checkpoint_pos = sys_prefix_len;

	if (job->req.prompt_ids.empty()) {
		send_json_error(fd, 400, "formatted prompt is empty");
		return;
	}
	if (job->req.prompt_ids.size() > engine_.options().context_len) {
		send_json_error(fd, 400, "prompt exceeds server context_len");
		return;
	}
	if (job->req.prompt_ids.size() > engine_.effective_kv_seq_limit()) {
		send_json_error(fd, 400, "prompt exceeds --kv-pool-tokens capacity", "invalid_request_error");
		return;
	}

	job->req.cancel_flag = &job->cancel_flag;
	job->req.constraint  = constraint;

	const std::string comp_id = "chatcmpl-" + std::to_string(++req_id_counter_);
	const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));
	/* Tool calls are split out of the post-reasoning content stream. */
	ToolCallStreamParser tparser(tool_fmt, &tools);
	/* Under a tool grammar the output is well formed: no recovery heuristics for malformed calls. */
	tparser.set_well_formed(grammar != nullptr);
	std::vector<ParsedToolCall> calls;
	std::vector<std::string> call_ids;
	size_t calls_sent = 0u;
	auto route_content = [&](std::string_view in, std::string &out_content) {
		if (tools_active)
			tparser.feed(in, out_content, calls);
		else
			out_content.append(in);
	};
	auto assign_call_ids = [&]() {
		if (!parallel_calls && calls.size() > 1u)
			calls.resize(1u);
		while (call_ids.size() < calls.size())
			call_ids.push_back(make_tool_call_id());
	};

	ReasoningStreamParser rparser(split_reason, false);
	Utf8StreamBuffer utf8_buf;
	std::string full_reasoning;
	std::string full_content;
	bool sent_role = false;
	SseStream sse{fd, job->cancel_flag};

	auto send_sse_delta = [&](const std::string &reasoning,
				  const std::string &content,
				  const char *finish_reason,
				  const JsonValue *usage_obj,
				  const JsonValue *tool_calls = nullptr) {
		if (!sse.ok)
			return;
		JsonValue chunk = JsonValue::make_object();
		chunk["id"]      = comp_id;
		chunk["object"]  = "chat.completion.chunk";
		chunk["created"] = created_ts;
		chunk["model"]   = model_alias_;

		JsonValue choices = JsonValue::make_array();
		if (usage_obj == nullptr) {
			JsonValue delta = JsonValue::make_object();
			if (!sent_role) {
				delta["role"] = "assistant";
				sent_role = true;
			}
			if (!reasoning.empty())
				delta["reasoning_content"] = reasoning;
			if (!content.empty())
				delta["content"] = content;
			if (tool_calls)
				delta["tool_calls"] = *tool_calls;

			JsonValue ch = JsonValue::make_object();
			ch["index"]         = 0;
			ch["delta"]         = std::move(delta);
			ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
			choices.push_back(std::move(ch));
		}
		chunk["choices"] = std::move(choices);
		if (usage_obj != nullptr)
			chunk["usage"] = *usage_obj;
		(void)sse.send_json(chunk);
	};

	/* Stream each completed tool call once (id, type, name and full arguments in one delta). */
	auto flush_tool_calls = [&]() {
		assign_call_ids();
		for (; calls_sent < calls.size(); calls_sent++) {
			JsonValue arr = JsonValue::make_array();
			arr.push_back(tool_call_json(calls[calls_sent], call_ids[calls_sent],
						     static_cast<int64_t>(calls_sent)));
			send_sse_delta("", "", nullptr, nullptr, &arr);
		}
	};

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			sse.ok = false;
			return;
		}
		if (stream) {
			std::string safe = utf8_buf.feed(piece);
			if (!safe.empty()) {
				ReasoningDelta d = rparser.feed(safe);
				std::string content;
				route_content(d.content, content);
				if (!d.reasoning.empty() || !content.empty())
					send_sse_delta(d.reasoning, content, nullptr, nullptr);
				flush_tool_calls();
			}
		} else {
			ReasoningDelta d = rparser.feed(piece);
			full_reasoning.append(d.reasoning);
			route_content(d.content, full_content);
		}
	};

	const char *reject_msg = nullptr;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, reject_msg ? reject_msg : "service unavailable", "service_unavailable");
		return;
	}

	if (job->stats.cancelled || job->cancel_flag.load(std::memory_order_relaxed) || !sse.ok) {
		sse.finish_eof();
		return;
	}
	if (job->rc != 0) {
		if (!sse.started) {
			if (job->rc == -ENOSPC) {
				send_json_error(fd, 400,
						job->err.empty() ? "prompt exceeds KV pool capacity" : job->err,
						"invalid_request_error");
			} else {
				send_json_error(fd, 500,
						job->err.empty() ? "generation failed" : job->err,
						"server_error");
			}
		} else {
			sse.finish_eof();
		}
		return;
	}
	/* The grammar outgrew the matcher's state cap mid-decode: report it instead of an empty "stop". */
	if (gconstraint && gconstraint->overflowed()) {
		if (!sse.started)
			send_json_error(fd, 500,
					"the response_format / tool grammar exceeded the decoder's parse-state limit; "
					"simplify the schema (fewer anyOf branches or optional properties)",
					"server_error");
		else
			sse.finish_eof();
		return;
	}

	ReasoningDelta tail;
	if (stream) {
		std::string u8_rem = utf8_buf.finish();
		if (!u8_rem.empty()) {
			ReasoningDelta d = rparser.feed(u8_rem);
			tail.reasoning.append(d.reasoning);
			tail.content.append(d.content);
		}
	}
	ReasoningDelta fin = rparser.finish();
	tail.reasoning.append(fin.reasoning);
	tail.content.append(fin.content);
	std::string tail_content;
	route_content(tail.content, tail_content);
	if (tools_active)
		tparser.finish(tail_content, calls);
	assign_call_ids();
	if (!calls.empty())
		tool_calls_total_.fetch_add(calls.size(), std::memory_order_relaxed);
	const char *finish_reason = compute_finish_reason(job->req, job->stats, engine_.tokenizer());
	if (!calls.empty() && std::strcmp(finish_reason, "stop") == 0)
		finish_reason = "tool_calls";
	JsonValue usage = build_usage_json(job->stats);

	if (stream) {
		if (!tail.reasoning.empty() || !tail_content.empty())
			send_sse_delta(tail.reasoning, tail_content, nullptr, nullptr);
		flush_tool_calls();
		send_sse_delta("", "", finish_reason, nullptr);
		if (include_usage)
			send_sse_delta("", "", nullptr, &usage);
		sse.finish_done();
		return;
	}

	full_reasoning.append(tail.reasoning);
	full_content.append(tail_content);

	JsonValue msg = JsonValue::make_object();
	msg["role"]    = "assistant";
	msg["content"] = (full_content.empty() && !calls.empty()) ? JsonValue(nullptr) : JsonValue(full_content);
	if (!full_reasoning.empty())
		msg["reasoning_content"] = full_reasoning;
	if (!calls.empty()) {
		JsonValue arr = JsonValue::make_array();
		for (size_t k = 0; k < calls.size(); k++)
			arr.push_back(tool_call_json(calls[k], call_ids[k], -1));
		msg["tool_calls"] = std::move(arr);
	}

	JsonValue ch = JsonValue::make_object();
	ch["index"]         = 0;
	ch["message"]       = std::move(msg);
	ch["finish_reason"] = finish_reason;

	JsonValue choices = JsonValue::make_array();
	choices.push_back(std::move(ch));

	JsonValue resp = JsonValue::make_object();
	resp["id"]      = comp_id;
	resp["object"]  = "chat.completion";
	resp["created"] = created_ts;
	resp["model"]   = model_alias_;
	resp["choices"] = std::move(choices);
	resp["usage"]   = std::move(usage);

	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

void CinderServer::handle_completions(int fd, const std::string &body)
{
	JsonValue j;
	if (!parse_ready_json_request(fd, body, j))
		return;

	const JsonValue *pv = j.find("prompt");
	if (!pv || !pv->is_string() || pv->as_string().empty()) {
		send_json_error(fd, 400, "missing non-empty string 'prompt'");
		return;
	}
	const std::string &prompt_text = pv->as_string();

	bool stream = false;
	if (const JsonValue *sv = j.find("stream"); sv && sv->is_bool())
		stream = sv->as_bool(false);
	bool echo = false;
	if (const JsonValue *ev = j.find("echo"); ev && ev->is_bool())
		echo = ev->as_bool(false);
	bool include_usage = false;
	if (const JsonValue *so = j.find("stream_options"); so && so->is_object()) {
		if (const JsonValue *iu = so->find("include_usage"); iu && iu->is_bool())
			include_usage = iu->as_bool(false);
	}

	auto job = std::make_shared<PendingJob>();
	parse_common_sampling(j, job->req, opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u);
	job->req.prompt_ids = engine_.tokenizer().encode(prompt_text, false);
	if (job->req.prompt_ids.empty()) {
		send_json_error(fd, 400, "prompt tokenized to empty sequence");
		return;
	}
	if (job->req.prompt_ids.size() > engine_.options().context_len) {
		send_json_error(fd, 400, "prompt exceeds server context_len");
		return;
	}
	if (job->req.prompt_ids.size() > engine_.effective_kv_seq_limit()) {
		send_json_error(fd, 400, "prompt exceeds --kv-pool-tokens capacity", "invalid_request_error");
		return;
	}

	job->req.cancel_flag = &job->cancel_flag;

	const std::string comp_id = "cmpl-" + std::to_string(++req_id_counter_);
	const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));

	Utf8StreamBuffer utf8_buf;
	std::string full_text = echo ? prompt_text : "";
	bool echo_sent = false;
	SseStream sse{fd, job->cancel_flag};

	auto send_sse_text = [&](const std::string &txt,
				 const char *finish_reason,
				 const JsonValue *usage_obj) {
		if (!sse.ok)
			return;
		JsonValue chunk = JsonValue::make_object();
		chunk["id"]      = comp_id;
		chunk["object"]  = "text_completion";
		chunk["created"] = created_ts;
		chunk["model"]   = model_alias_;

		JsonValue choices = JsonValue::make_array();
		if (usage_obj == nullptr) {
			JsonValue ch = JsonValue::make_object();
			ch["index"]         = 0;
			ch["text"]          = txt;
			ch["finish_reason"] = finish_reason ? JsonValue(finish_reason) : JsonValue(nullptr);
			choices.push_back(std::move(ch));
		}
		chunk["choices"] = std::move(choices);
		if (usage_obj != nullptr)
			chunk["usage"] = *usage_obj;
		(void)sse.send_json(chunk);
	};

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			sse.ok = false;
			return;
		}
		if (stream) {
			if (echo && !echo_sent) {
				echo_sent = true;
				send_sse_text(prompt_text, nullptr, nullptr);
			}
			std::string safe = utf8_buf.feed(piece);
			if (!safe.empty())
				send_sse_text(safe, nullptr, nullptr);
		} else {
			full_text.append(piece);
		}
	};

	const char *reject_msg = nullptr;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, reject_msg ? reject_msg : "service unavailable", "service_unavailable");
		return;
	}

	if (job->stats.cancelled || job->cancel_flag.load(std::memory_order_relaxed) || !sse.ok) {
		sse.finish_eof();
		return;
	}
	if (job->rc != 0) {
		if (!sse.started) {
			if (job->rc == -ENOSPC) {
				send_json_error(fd, 400,
						job->err.empty() ? "prompt exceeds KV pool capacity" : job->err,
						"invalid_request_error");
			} else {
				send_json_error(fd, 500,
						job->err.empty() ? "generation failed" : job->err,
						"server_error");
			}
		} else {
			sse.finish_eof();
		}
		return;
	}

	const char *finish_reason = compute_finish_reason(job->req, job->stats, engine_.tokenizer());
	JsonValue usage = build_usage_json(job->stats);

	if (stream) {
		if (echo && !echo_sent) {
			echo_sent = true;
			send_sse_text(prompt_text, nullptr, nullptr);
		}
		std::string u8_rem = utf8_buf.finish();
		if (!u8_rem.empty())
			send_sse_text(u8_rem, nullptr, nullptr);
		send_sse_text("", finish_reason, nullptr);
		if (include_usage)
			send_sse_text("", nullptr, &usage);
		sse.finish_done();
		return;
	}

	JsonValue ch = JsonValue::make_object();
	ch["index"]         = 0;
	ch["text"]          = full_text;
	ch["finish_reason"] = finish_reason;

	JsonValue choices = JsonValue::make_array();
	choices.push_back(std::move(ch));

	JsonValue resp = JsonValue::make_object();
	resp["id"]      = comp_id;
	resp["object"]  = "text_completion";
	resp["created"] = created_ts;
	resp["model"]   = model_alias_;
	resp["choices"] = std::move(choices);
	resp["usage"]   = std::move(usage);

	send_http_response(fd, 200, "application/json", json_stringify(resp));
}

} /* namespace cinder */
