/*
 * Cinder Track D3: engine/server_responses.h
 *
 * OpenAI Responses API (POST /v1/responses) for cinder-serve: request validation and translation into the
 * engine's chat messages and tool declarations, the Response object, and the Server-Sent Events framing of a
 * streamed response. This is pure translation (no sockets, no engine), so every function is unit testable; the
 * HTTP handler in engine/server.cpp feeds the model output into ResponsesBuilder.
 *
 * Where cinder-serve differs from api.openai.com:
 *   - it keeps no conversation state: previous_response_id, conversation, prompt and background are rejected,
 *     `store` is accepted and ignored (a response cannot be fetched afterwards), and every request carries its
 *     whole conversation in `input`.
 *   - only function tools exist; hosted tools (web_search, file_search, code_interpreter, ...) are rejected.
 *   - reasoning items carry the model's raw reasoning as reasoning_text content (summary stays empty and no
 *     encrypted_content is produced); on input only that reasoning_text is used.
 *   - usage.input_tokens counts the whole prompt (input_tokens_details.cached_tokens is the part served from the
 *     prefix cache); usage.output_tokens_details.reasoning_tokens counts the tokens that carried only reasoning
 *     text, so it is approximate at the edges of the reasoning block.
 */
#ifndef CINDER_ENGINE_SERVER_RESPONSES_H
#define CINDER_ENGINE_SERVER_RESPONSES_H

#include "audio_decode.h"
#include "audio_vlm_config.h"
#include "json.h"
#include "tool_call.h"
#include "vision_config.h"
#include "vision_image.h"
#include "vision_video.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

/*
 * Optional sampler controls a request may carry (the llama.cpp / OpenAI-compatible names). An unset field keeps its
 * sentinel, which the engine reads as "use the server default"; the engine's validate_sampling_* then range-checks
 * the merged values. JSON nulls count as absent.
 */
struct OpenAiSamplerFields {
	float min_p = -1.0f;
	float typical_p = -1.0f;
	float repeat_penalty = -1.0f;
	int32_t repeat_last_n = -2;
	float xtc_probability = -1.0f;
	float xtc_threshold = -1.0f;
	float dry_multiplier = -1.0f;
	float dry_base = -1.0f;
	uint32_t dry_allowed_length = UINT32_MAX;
	int32_t dry_penalty_last_n = -2;
	std::vector<std::string> dry_sequence_breakers;
	bool has_dry_sequence_breakers = false;
};

/* Reads the controls above from a request body: -EINVAL with a message naming the field when one has the wrong type. */
int parse_openai_sampler_fields(const JsonValue &body, OpenAiSamplerFields &out, std::string &err);

/*
 * Validates and decodes an OpenAI `input_audio` content part (`{"input_audio": {"data": ..., "format": ...}}`
 * or flattened `{"data": ..., "format": ...}`). Accepts raw base64 or an optional `data:audio/...;base64,`
 * URI prefix; validates `format` as 1..16 ASCII alphanumeric characters (`[A-Za-z0-9]`).
 */
int decode_openai_input_audio_part(const JsonValue &part, const std::string &path,
                                   const AudioDecodeOptions &audio_opt, DecodedAudio &out,
                                   std::string &err);

/* `text.format`: plain text, a JSON object, or JSON matching a schema (a grammar constrains the output). */
struct ResponsesTextFormat {
	enum class Kind : uint8_t {
		Text,
		JsonObject,
		JsonSchema,
	};
	Kind        kind = Kind::Text;
	std::string name;   /* JsonSchema: the schema's name */
	JsonValue   schema; /* JsonSchema: the JSON schema (an object, or a boolean) */
};

/* A validated POST /v1/responses request, translated into the engine's chat vocabulary. */
struct ResponsesParseResult {
	std::vector<ChatMessage>  messages;   /* `instructions` first; function_call_output items become role "tool" */
	std::vector<ToolFunction> tools;
	JsonValue                 chat_tools; /* `tools` as an OpenAI chat `tools` array: what the chat templates render */
	ToolChoice                tool_choice;
	bool                      parallel_tool_calls = true;
	uint32_t                  max_output_tokens   = 0u;    /* 0: the server default */
	float                     temperature         = -1.0f; /* negative: the server default */
	float                     top_p               = -1.0f;
	bool                      stream              = false;
	std::optional<bool>       enable_thinking;             /* reasoning.effort "none": off, any other effort: on; unset: server default */
	std::string
		reasoning_effort; /* reasoning.effort as sent ("" when absent): the handler maps it to a thinking budget */
	OpenAiSamplerFields samplers;
	ResponsesTextFormat       text_format;
	bool                      store = true;
	std::string               previous_response_id;
	std::string               prompt_cache_key;
	std::string               grammar;
	std::string               instructions;        /* raw `instructions` string (empty if absent) */
	std::vector<ChatMessage>  turn_messages;       /* `input` messages only (without `instructions`) */
	std::vector<JsonValue>    input_items;         /* normalized OpenAI input items for /input_items */
	JsonValue                 echo; /* the request settings every Response object repeats (tools, tool_choice, ...) */
	/* Decoded input_image / input_file media in prompt order; ChatContentPart::image_index indexes these. */
	std::vector<DecodedImage>      images;
	std::vector<VisionDetailLevel> image_details; /* parallel to images */
	/* Decoded native input_video clips in prompt order; ChatContentPart::video_index indexes these. */
	std::vector<DecodedVideo> videos;
	std::vector<VisionDetailLevel> video_details; /* parallel to videos */
	/* Decoded input_audio clips (16 kHz mono FP32 PCM) in prompt order; ChatContentPart::audio_index indexes these. */
	std::vector<DecodedAudio> audios;
};

/*
 * Validates a /v1/responses body and fills out. Returns 0, or -EINVAL with a message naming the offending
 * field in err (the handler answers HTTP 400 invalid_request_error). Unknown fields are ignored; unsupported
 * input (hosted tools, state references, ...) is rejected rather than silently dropped.
 *
 * input_image / input_file parts (data URIs, base64 PDFs, or URLs when media allows them) are decoded with
 * `media` into out.images, at most max_images in total (more is an error). When media is null they are
 * rejected as unsupported content.
 */
int parse_openai_responses_request(const JsonValue &body, ResponsesParseResult &out,
                                   std::string &err, const MediaLoadOptions *media = nullptr,
                                   size_t max_images = 0u, const VideoLoadOptions *video = nullptr,
                                   bool native_video = false,
                                   const AudioDecodeOptions *audio = nullptr);

/* "<prefix>" followed by 24 random hex digits (resp_, msg_, rs_, fc_). */
std::string make_responses_id(const char *prefix);

struct ResponsesUsage {
	uint32_t input_tokens     = 0u; /* the whole prompt */
	uint32_t cached_tokens    = 0u; /* the part of it served from the prefix cache */
	uint32_t output_tokens    = 0u;
	uint32_t reasoning_tokens = 0u; /* part of output_tokens */
};

/* Clamps cached_prompt_tokens to prompt_tokens and reasoning_tokens to generated_tokens. */
ResponsesUsage responses_usage(uint32_t prompt_tokens, uint32_t cached_prompt_tokens, uint32_t generated_tokens,
			       uint32_t reasoning_tokens);

/* One output item of a response. */
struct ResponsesItem {
	enum class Kind : uint8_t {
		Reasoning,
		Message,
		FunctionCall,
	};
	Kind        kind = Kind::Message;
	std::string id;        /* rs_ / msg_ / fc_ */
	std::string text;      /* Reasoning, Message */
	std::string call_id;   /* FunctionCall: call_... */
	std::string name;      /* FunctionCall */
	std::string arguments; /* FunctionCall: JSON object text */
};

/* Convert generated output items into a single assistant ChatMessage for multi-turn state chaining. */
ChatMessage responses_items_to_assistant_message(const std::vector<ResponsesItem> &items);

/*
 * Accumulates the output items of a response from the model output, in the order the model produced it:
 * consecutive reasoning (or answer) pieces extend one item, a function call is an item of its own, and anything
 * else starts a new item. With stream == true every call also returns the Server-Sent Events frames
 * ("event: <type>\ndata: <json>\n\n", every data object carrying its type and a running sequence_number) that
 * announce the change: response.created and response.in_progress, per item response.output_item.added, the
 * content part / delta events of its kind and response.output_item.done, and finally response.completed or
 * response.incomplete. Without streaming the calls return "" and response_json() is the whole answer.
 */
class ResponsesBuilder {
public:
	/* echo: the request settings repeated in every Response object (ResponsesParseResult::echo). */
	ResponsesBuilder(std::string id, std::string model, int64_t created_at, JsonValue echo, bool stream);

	std::string add_reasoning(std::string_view text);
	std::string add_text(std::string_view text);
	/* arguments is the call's JSON object text; a streamed item carries it as one function_call_arguments.delta. */
	std::string add_function_call(std::string call_id, std::string name, std::string arguments);

	/* Closes the open item and ends the response; incomplete: it ran into max_output_tokens. */
	std::string finish(bool incomplete, const ResponsesUsage &usage);
	/* Streaming: the response failed (response.failed, with the items produced so far). */
	std::string fail(const std::string &code, const std::string &message);

	const std::string                &id() const { return id_; }
	const std::vector<ResponsesItem> &items() const { return items_; }
	/* The Response object: in_progress until finish(), then completed or incomplete (failed after fail()). */
	std::string response_json() const;

private:
	enum class Status : uint8_t {
		InProgress,
		Completed,
		Incomplete,
		Failed,
	};

	std::string                id_;
	std::string                model_;
	int64_t                    created_at_;
	JsonValue                  echo_;
	bool                       stream_;
	bool                       started_  = false;
	bool                       open_     = false; /* the last item is a reasoning / message item still receiving deltas */
	Status                     status_   = Status::InProgress;
	ResponsesUsage             usage_;
	std::string                error_code_;
	std::string                error_message_;
	int64_t                    seq_      = 0;
	std::vector<ResponsesItem> items_;

	JsonValue   response_object(bool with_output) const;
	std::string event(const char *type, JsonValue fields);
	std::string start();
	std::string close_open();
	std::string add_run(ResponsesItem::Kind kind, std::string_view text);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_RESPONSES_H */
