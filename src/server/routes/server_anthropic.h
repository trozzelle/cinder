/*
 * Cinder Track D3: engine/server_anthropic.h
 *
 * Anthropic Messages API (POST /v1/messages) for cinder-serve: request validation and translation into the
 * engine's chat messages and tool declarations, the Message and error envelopes, and the Server-Sent Events
 * framing of a streamed message. This is pure translation (no sockets, no engine), so every function is unit
 * testable; the HTTP handler in engine/server.cpp feeds the model output into AnthropicMessageBuilder.
 *
 * Where cinder-serve differs from api.anthropic.com:
 *   - usage.input_tokens counts only the prompt tokens that were not served from the prefix cache (those are
 *     usage.cache_read_input_tokens), so input + cache_read + cache_creation is the size of the prompt.
 *   - thinking blocks carry an empty signature: the model's reasoning is not signed, and signatures sent
 *     back in a conversation are ignored. thinking.budget_tokens caps the model's reasoning (the handler forces
 *     the closing </think> once it is spent).
 *   - cache_control breakpoints are validated and accepted; the prefix cache decides what is actually cached,
 *     and usage.cache_creation_input_tokens reports the prompt tokens newly stored for later requests.
 *   - a final assistant message is conversation history, not a prefill to continue.
 */
#ifndef CINDER_ENGINE_SERVER_ANTHROPIC_H
#define CINDER_ENGINE_SERVER_ANTHROPIC_H

#include "base/json.h"
#include "text/tool_call.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_image.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

/* A validated POST /v1/messages request, translated into the engine's chat vocabulary. */
struct AnthropicParseResult {
	std::vector<ChatMessage>  messages;   /* the system prompt first; tool_result blocks become role "tool" */
	std::vector<ToolFunction> tools;
	JsonValue                 chat_tools; /* `tools` as an OpenAI chat `tools` array: what the chat templates render */
	ToolChoice                tool_choice;
	bool                      parallel_tool_calls = true; /* false: tool_choice.disable_parallel_tool_use */
	uint32_t                  max_tokens          = 0u;
	float                     temperature         = -1.0f; /* negative: the server default */
	float                     top_p               = -1.0f;
	int32_t                   top_k               = -1;
	bool                      stream              = false;
	bool                      enable_thinking     = false; /* thinking.type enabled or adaptive; absent means off */
	int32_t thinking_budget_tokens = -1; /* thinking.budget_tokens; negative: unlimited */
	bool has_cache_control =
		false;       /* some system / content / tool block carried cache_control */
	float min_p = -1.0f; /* negative: the server default */
	float repeat_penalty = -1.0f;
	std::vector<std::string>  stop_sequences;
	/* Decoded image / PDF-page blocks in prompt order; ChatContentPart::image_index indexes these. */
	std::vector<DecodedImage>      images;
	std::vector<VisionDetailLevel> image_details; /* parallel to images (Anthropic has no detail: Auto) */
};

/*
 * Validates a /v1/messages body and fills out. Returns 0, or -EINVAL with a message naming the offending
 * field in err (the handler answers HTTP 400 invalid_request_error). Unknown fields are ignored; unsupported
 * content (server tools, ...) is rejected rather than silently dropped.
 *
 * image and document blocks (base64 or url sources) are decoded with `media` into out.images, at most
 * max_images in total (more is an error). When media is null they are rejected as unsupported content.
 */
int parse_anthropic_messages_request(const JsonValue &body, AnthropicParseResult &out, std::string &err,
                                     const MediaLoadOptions *media = nullptr, size_t max_images = 0u);

/*
 * Validates a /v1/messages/count_tokens body: the same checks as parse_anthropic_messages_request, except that
 * max_tokens is optional (and still validated when present).
 */
int parse_anthropic_count_tokens_request(const JsonValue &body, AnthropicParseResult &out,
                                         std::string &err, const MediaLoadOptions *media = nullptr,
                                         size_t max_images = 0u);

/* {"type":"error","error":{"type":<type>,"message":<msg>}} */
std::string format_anthropic_error(const std::string &type, const std::string &msg);

/* "msg_..." / "toolu_..." followed by 24 random hex digits. */
std::string make_anthropic_message_id();
std::string make_anthropic_tool_use_id();

/*
 * The stop_reason of a finished generation: max_tokens when it ran into the token limit, otherwise tool_use
 * when it produced tool calls, stop_sequence when a stop sequence ended it, else end_turn.
 */
const char *anthropic_stop_reason(bool hit_length, bool stopped_by_sequence, bool has_tool_calls);

/*
 * The Anthropic error.type for an HTTP status: invalid_request_error (400, 405), not_found_error (404),
 * request_too_large (413), overloaded_error (503), api_error otherwise.
 */
const char *anthropic_error_type_for_status(int http_status);

struct AnthropicUsage {
	uint32_t input_tokens                = 0u;
	uint32_t output_tokens               = 0u;
	uint32_t cache_read_input_tokens     = 0u;
	uint32_t cache_creation_input_tokens = 0u;
};

/*
 * Splits the prompt into cache reads (cached_prompt_tokens, clamped to prompt_tokens), cache creations
 * (cache_created_tokens, clamped to what remains) and uncached input, so that
 * input_tokens + cache_read_input_tokens + cache_creation_input_tokens == prompt_tokens.
 */
AnthropicUsage anthropic_usage(uint32_t prompt_tokens, uint32_t cached_prompt_tokens,
                               uint32_t cache_created_tokens, uint32_t generated_tokens);

/* One content block of an assistant message. */
struct AnthropicBlock {
	enum class Kind : uint8_t {
		Thinking,
		Text,
		ToolUse,
	};
	Kind        kind = Kind::Text;
	std::string text;  /* Thinking, Text */
	std::string id;    /* ToolUse: toolu_... */
	std::string name;  /* ToolUse */
	std::string input; /* ToolUse: the input object as compact JSON text */
};

/* The non-streaming response: a complete Message object. */
std::string format_anthropic_message_response(const std::string &id,
					      const std::string &model,
					      const std::vector<AnthropicBlock> &content,
					      const char *stop_reason,
					      const std::string &stop_sequence,
					      const AnthropicUsage &usage);

/*
 * Accumulates an assistant message from the model output, in the order the model produced it: consecutive
 * thinking (or text) pieces extend one block, a tool call is a block of its own, and anything else starts a new
 * block. With stream == true every call also returns the Server-Sent Events frames
 * ("event: <type>\ndata: <json>\n\n") that announce the change, so a streamed message is exactly the
 * non-streamed one cut into events: message_start, then per block content_block_start /
 * content_block_delta... / content_block_stop with strictly increasing indices, then message_delta and
 * message_stop. message_start goes out with the first block (or finish()) and reports the whole prompt as
 * input; finish() corrects it with the final usage. Without streaming the calls return "".
 */
class AnthropicMessageBuilder {
public:
	AnthropicMessageBuilder(std::string id, std::string model, bool stream, uint32_t prompt_tokens);

	std::string add_thinking(std::string_view text);
	std::string add_text(std::string_view text);
	/*
	 * input is the tool call's arguments as the model wrote them. The block holds the JSON object they spell, compact
	 * and in the model's key order, or {} when they are not a JSON object; a streamed block carries exactly that as
	 * its one input_json_delta.
	 */
	std::string add_tool_use(std::string id, std::string name, std::string input);

	/* Streaming: closes the open block and ends the message (message_delta, message_stop). */
	std::string finish(const char *stop_reason, const std::string &stop_sequence, const AnthropicUsage &usage);
	/* Streaming: an `error` event (the message cannot be completed). */
	std::string error(const std::string &type, const std::string &message);

	const std::string                 &id() const { return id_; }
	const std::vector<AnthropicBlock> &blocks() const { return blocks_; }

private:
	std::string                 id_;
	std::string                 model_;
	bool                        stream_;
	uint32_t                    prompt_tokens_;
	bool                        started_ = false;
	bool                        open_    = false; /* the last block is a thinking / text block still receiving deltas */
	std::vector<AnthropicBlock> blocks_;

	std::string start();
	std::string close_open();
	std::string add_run(AnthropicBlock::Kind kind, std::string_view text);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_ANTHROPIC_H */
