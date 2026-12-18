/*
 * Cinder CLI: src/cli/cinder_mcp_protocol.cpp
 *
 * Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server core
 * and dual-mode (NDJSON + Content-Length) POSIX stdio framer.
 */

#include "cli/cinder_mcp_protocol.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <exception>
#include <poll.h>
#include <unistd.h>

namespace cinder::cli
{
namespace
{

constexpr const char *kDefaultProtocolVersion = "2025-06-18";
constexpr const char *kSupportedVersions[] = {
	"2025-06-18",
	"2025-03-26",
	"2024-11-05",
};

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_valid_jsonrpc_id(const JsonValue &id)
{
	return id.is_string() || id.is_int();
}

JsonValue make_result_envelope(const JsonValue &id, JsonValue result)
{
	JsonValue env = JsonValue::make_object();
	env["jsonrpc"] = "2.0";
	env["id"] = id;
	env["result"] = std::move(result);
	return env;
}

JsonValue make_error_envelope(const JsonValue &id, int code, const std::string &message)
{
	JsonValue err_obj = JsonValue::make_object();
	err_obj["code"] = static_cast<int64_t>(code);
	err_obj["message"] = message;

	JsonValue env = JsonValue::make_object();
	env["jsonrpc"] = "2.0";
	env["id"] = id;
	env["error"] = std::move(err_obj);
	return env;
}

std::string ascii_lower(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (unsigned char c : s)
		out.push_back(static_cast<char>(std::tolower(c)));
	return out;
}

std::string_view trim_ascii_ws(std::string_view s)
{
	while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r'))
		s.remove_prefix(1u);
	while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r'))
		s.remove_suffix(1u);
	return s;
}

bool parse_strict_size(std::string_view text, size_t &out)
{
	text = trim_ascii_ws(text);
	if (text.empty())
		return false;
	size_t val = 0u;
	for (unsigned char c : text) {
		if (!std::isdigit(c))
			return false;
		const size_t digit = static_cast<size_t>(c - '0');
		if (val > (static_cast<size_t>(-1) - digit) / 10u)
			return false;
		val = val * 10u + digit;
	}
	out = val;
	return true;
}

int write_all_fd(int fd, const char *data, size_t len, std::string *err)
{
	size_t written = 0u;
	while (written < len) {
		const ssize_t n = ::write(fd, data + written, len - written);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			set_err(err, std::string("write() failed: ") + std::strerror(e));
			return -e;
		}
		if (n == 0) {
			set_err(err, "write() returned 0 bytes");
			return -EIO;
		}
		written += static_cast<size_t>(n);
	}
	return 0;
}

} /* namespace */

McpServer::McpServer(McpServerConfig cfg) : cfg_(std::move(cfg)) {}

void McpServer::register_tool(McpToolDef def)
{
	for (auto &existing : tools_) {
		if (existing.name == def.name) {
			existing = std::move(def);
			return;
		}
	}
	tools_.push_back(std::move(def));
}

void McpServer::register_resource(McpResourceDef def)
{
	for (auto &existing : resources_) {
		if (existing.uri == def.uri) {
			existing = std::move(def);
			return;
		}
	}
	resources_.push_back(std::move(def));
}

JsonValue McpServer::make_parse_error(const std::string &detail) const
{
	const std::string msg = detail.empty() ? "parse error" : ("parse error: " + detail);
	return make_error_envelope(JsonValue(nullptr), kMcpErrParse, msg);
}

std::optional<JsonValue> McpServer::handle_single_message(const JsonValue &msg, bool in_batch)
{
	if (!msg.is_object()) {
		return make_error_envelope(JsonValue(nullptr), kMcpErrInvalidRequest,
		                           "JSON-RPC message must be a JSON object");
	}

	const JsonValue *id_val = msg.find("id");
	const bool has_id = (id_val != nullptr);
	if (has_id && !is_valid_jsonrpc_id(*id_val)) {
		return make_error_envelope(JsonValue(nullptr), kMcpErrInvalidRequest,
		                           "JSON-RPC id must be a string or integer");
	}
	const JsonValue reply_id = has_id ? *id_val : JsonValue(nullptr);

	const JsonValue *ver = msg.find("jsonrpc");
	if (!ver || !ver->is_string() || ver->as_string() != "2.0") {
		return make_error_envelope(reply_id, kMcpErrInvalidRequest,
		                           "jsonrpc must be \"2.0\"");
	}

	const JsonValue *method_val = msg.find("method");
	if (!method_val || !method_val->is_string() || method_val->as_string().empty()) {
		return make_error_envelope(reply_id, kMcpErrInvalidRequest,
		                           "method must be a non-empty string");
	}
	const std::string &method = method_val->as_string();
	const JsonValue *params = msg.find("params");

	/* Notifications never emit a response. */
	if (!has_id) {
		return std::nullopt;
	}

	if (method == "ping") {
		return make_result_envelope(reply_id, JsonValue::make_object());
	}
	if (method == "initialize") {
		if (in_batch) {
			return make_error_envelope(reply_id, kMcpErrInvalidRequest,
			                           "initialize cannot be sent inside a batch");
		}
		return handle_initialize(reply_id, params);
	}
	if (!initialized_) {
		return make_error_envelope(reply_id, kMcpErrInvalidRequest,
		                           "server not initialized");
	}
	if (method == "tools/list") {
		return handle_tools_list(reply_id);
	}
	if (method == "tools/call") {
		return handle_tools_call(reply_id, params);
	}
	if (method == "resources/list") {
		return handle_resources_list(reply_id);
	}
	if (method == "resources/read") {
		return handle_resources_read(reply_id, params);
	}

	return make_error_envelope(reply_id, kMcpErrMethodNotFound, "method not found: " + method);
}

std::optional<JsonValue> McpServer::handle_message(const JsonValue &msg)
{
	if (msg.is_array()) {
		if (!initialized_ || negotiated_version_ != "2025-03-26") {
			return make_error_envelope(JsonValue(nullptr), kMcpErrInvalidRequest,
			                           "JSON-RPC batches are only supported on "
			                           "negotiated protocol 2025-03-26");
		}
		const auto &items = msg.as_array();
		if (items.empty()) {
			return make_error_envelope(JsonValue(nullptr), kMcpErrInvalidRequest,
			                           "empty JSON-RPC batch");
		}
		JsonValue replies = JsonValue::make_array();
		for (const auto &item : items) {
			std::optional<JsonValue> r = handle_single_message(item, /*in_batch=*/true);
			if (r.has_value())
				replies.push_back(std::move(*r));
		}
		if (replies.as_array().empty())
			return std::nullopt;
		return replies;
	}
	return handle_single_message(msg, /*in_batch=*/false);
}

JsonValue McpServer::handle_initialize(const JsonValue &id, const JsonValue *params)
{
	if (!params || !params->is_object()) {
		return make_error_envelope(id, kMcpErrInvalidParams,
		                           "initialize params must be an object");
	}
	const JsonValue *pv = params->find("protocolVersion");
	if (!pv || !pv->is_string() || pv->as_string().empty()) {
		return make_error_envelope(id, kMcpErrInvalidParams,
		                           "initialize requires non-empty string protocolVersion");
	}

	std::string negotiated = kDefaultProtocolVersion;
	for (const char *supported : kSupportedVersions) {
		if (pv->as_string() == supported) {
			negotiated = supported;
			break;
		}
	}

	initialized_ = true;
	negotiated_version_ = negotiated;

	JsonValue tools_cap = JsonValue::make_object();
	tools_cap["listChanged"] = false;

	JsonValue res_cap = JsonValue::make_object();
	res_cap["subscribe"] = false;
	res_cap["listChanged"] = false;

	JsonValue caps = JsonValue::make_object();
	caps["tools"] = std::move(tools_cap);
	caps["resources"] = std::move(res_cap);

	JsonValue info = JsonValue::make_object();
	info["name"] = cfg_.server_name;
	info["version"] = cfg_.server_version;

	JsonValue result = JsonValue::make_object();
	result["protocolVersion"] = std::move(negotiated);
	result["capabilities"] = std::move(caps);
	result["serverInfo"] = std::move(info);
	return make_result_envelope(id, std::move(result));
}

JsonValue McpServer::handle_tools_list(const JsonValue &id) const
{
	JsonValue arr = JsonValue::make_array();
	for (const auto &tool : tools_) {
		if (cfg_.read_only && tool.mutating)
			continue;
		JsonValue entry = JsonValue::make_object();
		entry["name"] = tool.name;
		entry["description"] = tool.description;
		if (tool.input_schema.is_object()) {
			entry["inputSchema"] = tool.input_schema;
		} else {
			JsonValue empty_schema = JsonValue::make_object();
			empty_schema["type"] = "object";
			empty_schema["properties"] = JsonValue::make_object();
			entry["inputSchema"] = std::move(empty_schema);
		}
		JsonValue ann = JsonValue::make_object();
		ann["readOnlyHint"] = !tool.mutating;
		ann["destructiveHint"] = tool.destructive;
		ann["openWorldHint"] = tool.open_world;
		entry["annotations"] = std::move(ann);
		arr.push_back(std::move(entry));
	}

	JsonValue result = JsonValue::make_object();
	result["tools"] = std::move(arr);
	return make_result_envelope(id, std::move(result));
}

JsonValue McpServer::handle_tools_call(const JsonValue &id, const JsonValue *params)
{
	if (!params || !params->is_object()) {
		return make_error_envelope(id, kMcpErrInvalidParams,
		                           "tools/call params must be an object");
	}
	const JsonValue *name_val = params->find("name");
	if (!name_val || !name_val->is_string() || name_val->as_string().empty()) {
		return make_error_envelope(id, kMcpErrInvalidParams,
		                           "tools/call requires non-empty string name");
	}
	const std::string &name = name_val->as_string();

	const JsonValue *args_val = params->find("arguments");
	JsonValue default_args = JsonValue::make_object();
	const JsonValue *effective_args = &default_args;
	if (args_val && !args_val->is_null()) {
		if (!args_val->is_object()) {
			return make_error_envelope(id, kMcpErrInvalidParams,
			                           "tools/call arguments must be an object");
		}
		effective_args = args_val;
	}

	const McpToolDef *found = nullptr;
	for (const auto &t : tools_) {
		if (t.name == name) {
			found = &t;
			break;
		}
	}
	if (!found) {
		return make_error_envelope(id, kMcpErrInvalidParams, "unknown tool: " + name);
	}

	McpToolResult tool_res;
	if (cfg_.read_only && found->mutating) {
		tool_res.is_error = true;
		tool_res.text = "tool '" + name + "' is disabled in --read-only mode";
	} else if (!found->handler) {
		return make_error_envelope(id, kMcpErrInternal,
		                           "tool handler not configured: " + name);
	} else {
		try {
			tool_res = found->handler(*effective_args);
		} catch (const std::exception &ex) {
			return make_error_envelope(id, kMcpErrInternal,
			                           std::string("tool failed: ") + ex.what());
		} catch (...) {
			return make_error_envelope(id, kMcpErrInternal,
			                           "tool failed with unknown exception");
		}
	}

	JsonValue text_item = JsonValue::make_object();
	text_item["type"] = "text";
	text_item["text"] = std::move(tool_res.text);

	JsonValue content = JsonValue::make_array();
	content.push_back(std::move(text_item));

	JsonValue result = JsonValue::make_object();
	result["content"] = std::move(content);
	result["isError"] = tool_res.is_error;
	if (!tool_res.is_error && tool_res.structured.has_value() &&
	    tool_res.structured->is_object()) {
		result["structuredContent"] = std::move(*tool_res.structured);
	}
	return make_result_envelope(id, std::move(result));
}

JsonValue McpServer::handle_resources_list(const JsonValue &id) const
{
	JsonValue arr = JsonValue::make_array();
	for (const auto &res : resources_) {
		JsonValue entry = JsonValue::make_object();
		entry["uri"] = res.uri;
		entry["name"] = res.name;
		entry["description"] = res.description;
		entry["mimeType"] = res.mime_type;
		arr.push_back(std::move(entry));
	}

	JsonValue result = JsonValue::make_object();
	result["resources"] = std::move(arr);
	return make_result_envelope(id, std::move(result));
}

JsonValue McpServer::handle_resources_read(const JsonValue &id, const JsonValue *params)
{
	if (!params || !params->is_object()) {
		return make_error_envelope(id, kMcpErrInvalidParams,
		                           "resources/read params must be an object");
	}
	const JsonValue *uri_val = params->find("uri");
	if (!uri_val || !uri_val->is_string() || uri_val->as_string().empty()) {
		return make_error_envelope(id, kMcpErrInvalidParams,
		                           "resources/read requires non-empty string uri");
	}
	const std::string &uri = uri_val->as_string();

	const McpResourceDef *found = nullptr;
	for (const auto &r : resources_) {
		if (r.uri == uri) {
			found = &r;
			break;
		}
	}
	if (!found) {
		return make_error_envelope(id, kMcpErrResourceNotFound,
		                           "resource not found: " + uri);
	}
	if (!found->handler) {
		return make_error_envelope(id, kMcpErrInternal,
		                           "resource handler not configured: " + uri);
	}

	McpResourceContent content;
	content.uri = found->uri;
	content.mime_type = found->mime_type;
	std::string rerr;
	int rc = 0;
	try {
		rc = found->handler(content, &rerr);
	} catch (const std::exception &ex) {
		return make_error_envelope(id, kMcpErrInternal,
		                           std::string("resource read failed: ") + ex.what());
	} catch (...) {
		return make_error_envelope(id, kMcpErrInternal,
		                           "resource read failed with unknown exception");
	}
	if (rc != 0) {
		return make_error_envelope(id, kMcpErrInternal,
		                           rerr.empty() ? "failed to read resource" : rerr);
	}

	JsonValue item = JsonValue::make_object();
	item["uri"] = content.uri.empty() ? found->uri : content.uri;
	item["mimeType"] = content.mime_type.empty() ? found->mime_type : content.mime_type;
	item["text"] = std::move(content.text);

	JsonValue contents = JsonValue::make_array();
	contents.push_back(std::move(item));

	JsonValue result = JsonValue::make_object();
	result["contents"] = std::move(contents);
	return make_result_envelope(id, std::move(result));
}

McpFrameReader::McpFrameReader(int fd, size_t max_frame_bytes)
    : fd_(fd), max_frame_bytes_(max_frame_bytes == 0u ? kMcpMaxFrameBytes : max_frame_bytes)
{
}

void McpFrameReader::compact()
{
	if (pos_ == 0u)
		return;
	if (pos_ >= buf_.size()) {
		buf_.clear();
		pos_ = 0u;
	} else if (pos_ >= 4096u) {
		buf_.erase(0u, pos_);
		pos_ = 0u;
	}
}

int McpFrameReader::fill_some(const volatile sig_atomic_t *stop_flag, std::string *err)
{
	if (eof_)
		return 0;
	compact();
	char tmp[4096];
	for (;;) {
		if (stop_flag && *stop_flag != 0) {
			set_err(err, "interrupted");
			return -ECANCELED;
		}
		if (stop_flag) {
			struct pollfd pfd = {};
			pfd.fd = fd_;
			pfd.events = POLLIN;
			const int pr = ::poll(&pfd, 1, 50);
			if (pr < 0) {
				if (errno == EINTR)
					continue;
				const int e = errno;
				set_err(err, std::string("poll() failed: ") + std::strerror(e));
				return -e;
			}
			if (pr == 0)
				continue;
		}
		const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
		if (n < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			set_err(err, std::string("read() failed: ") + std::strerror(e));
			return -e;
		}
		if (n == 0) {
			eof_ = true;
			return 0;
		}
		buf_.append(tmp, static_cast<size_t>(n));
		return 1;
	}
}

int McpFrameReader::read_ndjson_line(std::string &out_payload,
                                     const volatile sig_atomic_t *stop_flag, std::string *err)
{
	size_t scanned = 0u;
	for (;;) {
		const size_t nl = buf_.find('\n', pos_ + scanned);
		if (nl != std::string::npos) {
			size_t line_len = nl - pos_;
			if (line_len > 0u && buf_[pos_ + line_len - 1u] == '\r')
				--line_len;
			if (line_len > max_frame_bytes_) {
				pos_ = nl + 1u;
				compact();
				set_err(err, "NDJSON frame exceeds maximum allowed size");
				return -E2BIG;
			}
			out_payload.assign(buf_.data() + pos_, line_len);
			pos_ = nl + 1u;
			compact();
			return 1;
		}
		scanned = available();
		if (scanned > max_frame_bytes_ + 1u) {
			set_err(err, "NDJSON frame exceeds maximum allowed size");
			return -E2BIG;
		}
		const int fr = fill_some(stop_flag, err);
		if (fr < 0)
			return fr;
		if (fr == 0) {
			size_t rem = available();
			if (rem > 0u && buf_[pos_ + rem - 1u] == '\r')
				--rem;
			if (rem == 0u)
				return 0;
			if (rem > max_frame_bytes_) {
				set_err(err, "NDJSON frame exceeds maximum allowed size");
				return -E2BIG;
			}
			out_payload.assign(buf_.data() + pos_, rem);
			pos_ = buf_.size();
			compact();
			return 1;
		}
	}
}

int McpFrameReader::read_content_length_frame(std::string &out_payload,
                                              const volatile sig_atomic_t *stop_flag,
                                              std::string *err)
{
	size_t header_end = std::string::npos;
	size_t delim_len = 0u;
	for (;;) {
		const size_t crlfcrlf = buf_.find("\r\n\r\n", pos_);
		const size_t lflf = buf_.find("\n\n", pos_);
		if (crlfcrlf != std::string::npos &&
		    (lflf == std::string::npos || crlfcrlf < lflf)) {
			header_end = crlfcrlf;
			delim_len = 4u;
			break;
		}
		if (lflf != std::string::npos) {
			header_end = lflf;
			delim_len = 2u;
			break;
		}
		if (available() > kMcpMaxHeaderBytes) {
			set_err(err, "MCP frame header exceeds maximum allowed size");
			return -E2BIG;
		}
		const int fr = fill_some(stop_flag, err);
		if (fr < 0)
			return fr;
		if (fr == 0) {
			set_err(err, "unexpected EOF while reading Content-Length headers");
			return -EINVAL;
		}
	}

	const size_t header_bytes = header_end - pos_;
	if (header_bytes > kMcpMaxHeaderBytes) {
		set_err(err, "MCP frame header exceeds maximum allowed size");
		return -E2BIG;
	}

	const std::string header_block(buf_.data() + pos_, header_bytes);
	const std::string_view header_view(header_block);
	pos_ = header_end + delim_len;
	compact();

	bool saw_content_length = false;
	size_t content_length = 0u;
	size_t line_start = 0u;
	while (line_start <= header_view.size()) {
		size_t line_end = header_view.find('\n', line_start);
		if (line_end == std::string_view::npos)
			line_end = header_view.size();
		std::string_view line = header_view.substr(line_start, line_end - line_start);
		if (!line.empty() && line.back() == '\r')
			line.remove_suffix(1u);
		if (!line.empty()) {
			const size_t colon = line.find(':');
			if (colon == std::string_view::npos) {
				set_err(err, "malformed MCP header line");
				return -EINVAL;
			}
			const std::string key = ascii_lower(trim_ascii_ws(line.substr(0u, colon)));
			const std::string_view val = trim_ascii_ws(line.substr(colon + 1u));
			if (key == "content-length") {
				if (saw_content_length) {
					set_err(err, "duplicate Content-Length header");
					return -EINVAL;
				}
				if (!parse_strict_size(val, content_length)) {
					set_err(err, "invalid Content-Length value");
					return -EINVAL;
				}
				saw_content_length = true;
			}
		}
		if (line_end == header_view.size())
			break;
		line_start = line_end + 1u;
	}

	if (!saw_content_length) {
		set_err(err, "missing Content-Length header");
		return -EINVAL;
	}
	if (content_length > max_frame_bytes_) {
		set_err(err, "Content-Length exceeds maximum allowed frame size");
		return -E2BIG;
	}

	while (available() < content_length) {
		const int fr = fill_some(stop_flag, err);
		if (fr < 0)
			return fr;
		if (fr == 0) {
			set_err(err, "unexpected EOF while reading Content-Length payload");
			return -EIO;
		}
	}

	out_payload.assign(buf_.data() + pos_, content_length);
	pos_ += content_length;
	compact();
	return 1;
}

int McpFrameReader::read_frame(std::string &out_payload, McpFramingMode &out_mode,
                               const volatile sig_atomic_t *stop_flag, std::string *err)
{
	out_payload.clear();
	out_mode = McpFramingMode::Auto;

	/* Skip leading blank lines and horizontal whitespace before deciding framing mode. */
	for (;;) {
		while (pos_ < buf_.size()) {
			const char c = buf_[pos_];
			if (c == '\r' || c == '\n' || c == ' ' || c == '\t') {
				++pos_;
			} else {
				break;
			}
		}
		if (pos_ < buf_.size())
			break;
		compact();
		const int fr = fill_some(stop_flag, err);
		if (fr < 0)
			return fr;
		if (fr == 0)
			return 0;
	}

	const unsigned char first = static_cast<unsigned char>(buf_[pos_]);
	if (std::isalpha(first)) {
		out_mode = McpFramingMode::ContentLength;
		return read_content_length_frame(out_payload, stop_flag, err);
	}
	out_mode = McpFramingMode::Ndjson;
	return read_ndjson_line(out_payload, stop_flag, err);
}

int write_mcp_frame(int fd, std::string_view payload, McpFramingMode mode, std::string *err)
{
	if (mode == McpFramingMode::ContentLength) {
		std::string framed;
		framed.reserve(payload.size() + 40u);
		framed += "Content-Length: ";
		framed += std::to_string(payload.size());
		framed += "\r\n\r\n";
		framed.append(payload.data(), payload.size());
		return write_all_fd(fd, framed.data(), framed.size(), err);
	}
	if (payload.find('\n') != std::string_view::npos ||
	    payload.find('\r') != std::string_view::npos) {
		set_err(err, "NDJSON payload must not contain raw CR/LF characters");
		return -EINVAL;
	}
	std::string framed;
	framed.reserve(payload.size() + 1u);
	framed.append(payload.data(), payload.size());
	framed.push_back('\n');
	return write_all_fd(fd, framed.data(), framed.size(), err);
}

int run_mcp_stdio_loop(McpServer &server, int in_fd, int out_fd,
                       const volatile sig_atomic_t *stop_flag, size_t max_frame_bytes)
{
	McpFrameReader reader(in_fd, max_frame_bytes);
	McpFramingMode last_mode = McpFramingMode::Ndjson;

	for (;;) {
		std::string payload;
		McpFramingMode mode = McpFramingMode::Auto;
		std::string rerr;
		const int rc = reader.read_frame(payload, mode, stop_flag, &rerr);
		if (rc == 0 || rc == -ECANCELED)
			return 0;
		if (rc < 0) {
			const McpFramingMode reply_mode =
				(mode == McpFramingMode::Auto) ? last_mode : mode;
			const std::string err_json = json_stringify(server.make_parse_error(rerr));
			(void)write_mcp_frame(out_fd, err_json, reply_mode, nullptr);
			return rc;
		}
		last_mode = mode;

		JsonValue msg;
		std::string perr;
		if (json_parse(payload, msg, &perr) != 0) {
			const std::string err_json = json_stringify(server.make_parse_error(perr));
			std::string werr;
			if (write_mcp_frame(out_fd, err_json, mode, &werr) != 0)
				return -EIO;
			continue;
		}

		std::optional<JsonValue> reply = server.handle_message(msg);
		if (reply.has_value()) {
			const std::string wire = json_stringify(*reply);
			std::string werr;
			const int wrc = write_mcp_frame(out_fd, wire, mode, &werr);
			if (wrc != 0)
				return wrc;
		}
	}
}

} /* namespace cinder::cli */
