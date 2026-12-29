/*
 * Cinder CLI: src/cli/cinder_chat.h
 *
 * Streaming OpenAI-compatible terminal chat client (`cinder chat`) supporting
 * managed ephemeral `cinder-serve` sessions, attach mode (`--url`), interactive
 * TTY REPL, and piped single-shot mode with zero external dependencies.
 */
#ifndef CINDER_CLI_CHAT_H
#define CINDER_CLI_CHAT_H

#include "cli/cinder_paths.h"
#include "base/http_transport.h"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

struct ChatOptions {
	std::string              model;
	std::string              url;              /* empty => spawn managed cinder-serve */
	std::string api_key;                       /* --api-key (falls back to $CINDER_API_KEY) */
	std::string              system_prompt;
	std::string              single_prompt;    /* --prompt TEXT */
	float                    temperature      = 0.7f;
	bool                     temperature_set  = false;
	uint32_t                 max_tokens       = 0u;
	bool                     show_thinking    = false;
	bool                     no_thinking      = false;
	uint32_t                 startup_timeout  = 120u;
	std::string              json_schema_raw;  /* --json-schema: validated JSON schema text (inline or file contents) */
	bool                     json_object      = false;  /* --json-object */
	std::string              tools_json_raw;   /* --tools: validated JSON array of OpenAI tool definitions */
	std::string              tool_choice;      /* --tool-choice: auto | required | none | <function name> */
	bool                     show_stats       = false;  /* --stats */
	bool                     no_pull          = false;  /* --no-pull: never auto-pull an uncached model */
	std::vector<std::string> images;           /* --image <path> (repeatable): image/PDF files attached to the first user turn */
	std::vector<std::string>
		videos; /* --video <path> (repeatable): video/GIF files attached to the first user turn */
	bool                     help             = false;
	std::vector<std::string> serve_args;       /* flags after -- */
};

int parse_chat_args(const std::vector<std::string> &args, ChatOptions &out, std::string &err);

struct ChatMessage {
	std::string role;
	std::string content;
	std::vector<std::string> image_data_uris = {}; /* user messages only: data: URIs of attached images/PDFs */
	std::vector<std::string> video_data_uris =
		{}; /* user messages only: data: URIs of attached videos/GIFs */
};

/* Maximum raw size of one --image / /image file. */
constexpr uint64_t kChatMaxImageFileBytes = 32u * 1024u * 1024u;
/* Maximum raw size of one --video / /video file. */
constexpr uint64_t kChatMaxVideoFileBytes = 256u * 1024u * 1024u;

/* Read `path`, detect PNG/JPEG/WebP/GIF/HEIC/PDF (magic bytes, then extension) and produce a
 * `data:<mime>;base64,...` URI. Returns 0, or a negative errno with a message in `err`. */
int encode_image_file_as_data_uri(const std::string &path, std::string &out_uri, std::string &err);

/* Read `path`, detect MP4/MOV/M4V/WebM/GIF (magic bytes, then extension) and produce a
 * `data:<mime>;base64,...` URI. Returns 0, or a negative errno with a message in `err`. */
int encode_video_file_as_data_uri(const std::string &path, std::string &out_uri, std::string &err);

/* Build the streaming POST /v1/chat/completions body (response_format, tools, tool_choice and
 * stream_options.include_usage are emitted only when the corresponding options are set). */
std::string build_chat_request_json(const std::string &model_id,
				    const ChatOptions &opts,
				    const std::string &system_prompt,
				    const std::vector<ChatMessage> &history);

/* Timing and token usage of one assistant turn, for the --stats footer. */
struct ChatStats {
	bool     has_usage         = false;
	uint64_t prompt_tokens     = 0u;
	uint64_t completion_tokens = 0u;
	double   prefill_seconds   = 0.0; /* request sent -> first streamed output */
	double   decode_seconds    = 0.0; /* first streamed output -> stream end */
};

/* "[prefill X tok/s | decode Y tok/s | P prompt + C completion tokens]" (a rate that cannot be
 * measured prints "-"), or a one-line notice when the server reported no usage. */
std::string format_chat_stats(const ChatStats &st);

struct ChatToolCall {
	std::string name;
	std::string arguments;
};

/* Incremental SSE parser for OpenAI /v1/chat/completions chunks. */
struct SseStreamParser {
	http::SseFrameParser frame_parser;
	bool        done = false;
	std::function<void(const std::string &content, const std::string &reasoning)> on_delta;

	/* Captured from the stream: token usage (final chunk when stream_options.include_usage),
	 * tool calls accumulated by index, and the arrival of the first content/reasoning/tool delta. */
	bool                      has_usage         = false;
	uint64_t                  prompt_tokens     = 0u;
	uint64_t                  completion_tokens = 0u;
	std::vector<ChatToolCall> tool_calls;
	bool                      first_output_seen = false;
	std::chrono::steady_clock::time_point first_output_at;
	std::string error_message;
	bool feed_event(std::string_view payload);
	void feed(std::string_view chunk);
};

/* HTTP/1.1 client helpers backed by cinder_http_client.
 * Passing std::nullopt resolves $CINDER_API_KEY; passing an explicit string
 * (including "") uses that exact token without consulting the environment. */
int http_get_json(const std::string &url, int &http_status, std::string &body,
                  std::string *err = nullptr,
                  const std::optional<std::string> &bearer_token = std::nullopt);

int http_post_chat_stream(const std::string &url, const std::string &json_body,
                          SseStreamParser &parser, const volatile sig_atomic_t *cancel_flag,
                          std::string *err = nullptr,
                          const std::optional<std::string> &bearer_token = std::nullopt);

int cmd_chat(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_CHAT_H */
