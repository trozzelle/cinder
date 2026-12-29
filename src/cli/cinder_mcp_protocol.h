/*
 * Cinder CLI: src/cli/cinder_mcp_protocol.h
 *
 * Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server core
 * and dual-mode (NDJSON + Content-Length) POSIX stdio framer.
 */
#ifndef CINDER_CLI_MCP_PROTOCOL_H
#define CINDER_CLI_MCP_PROTOCOL_H

#include "base/json.h"

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli
{

inline constexpr int kMcpErrParse = -32700;
inline constexpr int kMcpErrInvalidRequest = -32600;
inline constexpr int kMcpErrMethodNotFound = -32601;
inline constexpr int kMcpErrInvalidParams = -32602;
inline constexpr int kMcpErrInternal = -32603;
inline constexpr int kMcpErrResourceNotFound = -32002;

inline constexpr size_t kMcpMaxFrameBytes = 16u * 1024u * 1024u;
inline constexpr size_t kMcpMaxHeaderBytes = 8192u;

enum class McpFramingMode : uint8_t {
	Auto = 0,
	Ndjson = 1,
	ContentLength = 2,
};

struct McpToolResult {
	bool is_error = false;
	std::string text;
	std::optional<JsonValue> structured;
};

using McpToolHandler = std::function<McpToolResult(const JsonValue &args)>;

struct McpToolDef {
	std::string name;
	std::string description;
	JsonValue input_schema;
	bool mutating = false;
	bool destructive = false;
	bool open_world = false;
	McpToolHandler handler;
};

struct McpResourceContent {
	std::string uri;
	std::string mime_type = "application/json";
	std::string text;
};

using McpResourceHandler = std::function<int(McpResourceContent &out, std::string *err)>;

struct McpResourceDef {
	std::string uri;
	std::string name;
	std::string description;
	std::string mime_type = "application/json";
	McpResourceHandler handler;
};

struct McpServerConfig {
	std::string server_name = "cinder";
	std::string server_version = "0.1.0";
	bool read_only = false;
};

/*
 * Transport-agnostic MCP JSON-RPC 2.0 dispatcher.
 * Register tools and resources before calling handle_message() or run_mcp_stdio_loop().
 */
class McpServer
{
public:
	explicit McpServer(McpServerConfig cfg = {});

	void register_tool(McpToolDef def);
	void register_resource(McpResourceDef def);

	bool initialized() const
	{
		return initialized_;
	}
	bool read_only() const
	{
		return cfg_.read_only;
	}

	/*
	 * Dispatch one parsed JSON-RPC 2.0 message.
	 * Returns std::nullopt for notifications (messages without an "id").
	 */
	std::optional<JsonValue> handle_message(const JsonValue &msg);

	JsonValue make_parse_error(const std::string &detail) const;

private:
	McpServerConfig cfg_;
	bool initialized_ = false;
	std::string negotiated_version_;
	std::vector<McpToolDef> tools_;
	std::vector<McpResourceDef> resources_;

	std::optional<JsonValue> handle_single_message(const JsonValue &msg, bool in_batch);
	JsonValue handle_initialize(const JsonValue &id, const JsonValue *params);
	JsonValue handle_tools_list(const JsonValue &id) const;
	JsonValue handle_tools_call(const JsonValue &id, const JsonValue *params);
	JsonValue handle_resources_list(const JsonValue &id) const;
	JsonValue handle_resources_read(const JsonValue &id, const JsonValue *params);
};

/*
 * Buffered POSIX fd reader supporting both NDJSON (newline-delimited JSON-RPC)
 * and LSP-style Content-Length framing, auto-detected per frame.
 */
class McpFrameReader
{
public:
	explicit McpFrameReader(int fd, size_t max_frame_bytes = kMcpMaxFrameBytes);

	/*
	 * Read the next complete message frame.
	 * Returns:
	 *   1  if a complete frame was read (out_payload and out_mode populated)
	 *   0  on clean EOF with no pending frame
	 *  <0  negated errno (-E2BIG, -EINVAL, -EIO, -ECANCELED)
	 */
	int read_frame(std::string &out_payload, McpFramingMode &out_mode,
	               const volatile sig_atomic_t *stop_flag = nullptr,
	               std::string *err = nullptr);

private:
	int fd_ = -1;
	size_t max_frame_bytes_ = kMcpMaxFrameBytes;
	std::string buf_;
	size_t pos_ = 0u;
	bool eof_ = false;

	size_t available() const
	{
		return buf_.size() - pos_;
	}
	void compact();
	int fill_some(const volatile sig_atomic_t *stop_flag, std::string *err);
	int read_ndjson_line(std::string &out_payload, const volatile sig_atomic_t *stop_flag,
	                     std::string *err);
	int read_content_length_frame(std::string &out_payload,
	                              const volatile sig_atomic_t *stop_flag, std::string *err);
};

int write_mcp_frame(int fd, std::string_view payload, McpFramingMode mode,
                    std::string *err = nullptr);

int run_mcp_stdio_loop(McpServer &server, int in_fd, int out_fd,
                       const volatile sig_atomic_t *stop_flag = nullptr,
                       size_t max_frame_bytes = kMcpMaxFrameBytes);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_MCP_PROTOCOL_H */
