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

#include <csignal>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

struct ChatOptions {
	std::string              model;
	std::string              url;              /* empty => spawn managed cinder-serve */
	std::string              system_prompt;
	std::string              single_prompt;    /* --prompt TEXT */
	float                    temperature      = 0.7f;
	bool                     temperature_set  = false;
	uint32_t                 max_tokens       = 0u;
	bool                     show_thinking    = false;
	bool                     no_thinking      = false;
	uint32_t                 startup_timeout  = 120u;
	bool                     help             = false;
	std::vector<std::string> serve_args;       /* flags after -- */
};

int parse_chat_args(const std::vector<std::string> &args, ChatOptions &out, std::string &err);

/* Incremental SSE parser for OpenAI /v1/chat/completions chunks. */
struct SseStreamParser {
	std::string buf;
	bool        done = false;
	std::function<void(const std::string &content, const std::string &reasoning)> on_delta;
	void feed(std::string_view chunk);
};

/* HTTP/1.1 loopback client helpers (zero external deps, raw POSIX sockets). */
int http_get_json(const std::string &url,
		  int &http_status,
		  std::string &body,
		  std::string *err = nullptr);

int http_post_chat_stream(const std::string &url,
			  const std::string &json_body,
			  SseStreamParser &parser,
			  const volatile sig_atomic_t *cancel_flag,
			  std::string *err = nullptr);

int cmd_chat(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_CHAT_H */
