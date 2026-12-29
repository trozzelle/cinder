/*
 * Cinder Workstream 1: engine/server_ollama.h
 *
 * Ollama-compatible API (/api/chat, /api/generate, /api/embed, /api/embeddings, /api/tags, /api/ps, /api/show,
 * /api/version) for cinder-serve: request validation and translation into the engine's chat vocabulary, the
 * response and error envelopes, and the NDJSON framing of a streamed chat / generate reply. This is pure
 * translation (no sockets, no engine), so every function is unit testable; the HTTP handlers in
 * engine/server.cpp feed the model output into these formatters.
 *
 * Where cinder-serve differs from ollama:
 *   - "model" is accepted and ignored by the inference routes: the server serves exactly one model.
 *   - options.num_predict <= 0 (including -1 "infinite" and -2 "fill the context") means the server's own
 *     max-token default, never unbounded.
 *   - images (raw base64 or data URIs) are decoded when the caller passes MediaLoadOptions, else rejected.
 *   - tags / ps report what cinder knows (the model alias and the on-disk size); digests are not computed.
 */
#ifndef CINDER_ENGINE_SERVER_OLLAMA_H
#define CINDER_ENGINE_SERVER_OLLAMA_H

#include "base/json.h"
#include "base/ollama_protocol.h"
#include "text/tool_call.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_image.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cinder
{

/* The `format` field: absent / "" (free text), "json", or a JSON Schema object. */
struct OllamaFormat {
	enum class Kind : uint8_t {
		Text,
		JsonObject,
		JsonSchema,
	};
	Kind kind = Kind::Text;
	JsonValue schema; /* JsonSchema */
};

struct OllamaChatRequest {
	std::string model;
	std::vector<ChatMessage> messages;
	std::vector<ToolFunction> tools;
	JsonValue
		chat_tools; /* `tools` as an OpenAI chat `tools` array: what the chat templates render */
	OllamaFormat format;
	OllamaThink think;
	OllamaKeepAlive keep_alive;
	bool is_lifecycle_only = false; /* true when messages absent/empty (preload/unload) */
	bool stream = true; /* ollama streams unless told otherwise */
	OllamaOptions options;
	/* Decoded messages[].images in prompt order; ChatContentPart::image_index indexes these. */
	std::vector<DecodedImage> images;
	std::vector<VisionDetailLevel> image_details; /* parallel to images */
};

struct OllamaGenerateRequest {
	std::string model;
	std::string prompt;
	std::string system;
	bool raw = false; /* true: prompt goes to the model verbatim, with no chat template */
	OllamaFormat format;
	OllamaThink think;
	OllamaKeepAlive keep_alive;
	bool is_lifecycle_only = false; /* true when prompt empty and no images (preload/unload) */
	bool stream = true;
	OllamaOptions options;
	/* Decoded top-level images (each page of a PDF is one image); detail is Auto. */
	std::vector<DecodedImage> images;
	std::vector<VisionDetailLevel> image_details; /* parallel to images */
};

struct OllamaEmbedRequest {
	std::string model;
	std::vector<std::string> inputs;
	OllamaKeepAlive keep_alive;
	bool truncate = true;
	int64_t dimensions = 0; /* 0: the model's full width */
};


/*
 * Each parser validates a body and fills out. Returns 0, or -EINVAL with a message naming the offending field in
 * err (the handler answers HTTP 400 {"error": ...}). Unknown fields are ignored. For parse_ollama_embed_request,
 * legacy_single selects the /api/embeddings body ({"prompt": "..."}) over /api/embed ({"input": str | [str]}).
 *
 * The chat / generate parsers decode `images` entries (raw base64 or data URIs) with `media`, at most max_images
 * in total (more is an error); when media is null a non-empty `images` is rejected.
 */
int parse_ollama_chat_request(const JsonValue &body, OllamaChatRequest &out, std::string &err,
                              const MediaLoadOptions *media = nullptr, size_t max_images = 0u);
int parse_ollama_generate_request(const JsonValue &body, OllamaGenerateRequest &out,
                                  std::string &err, const MediaLoadOptions *media = nullptr,
                                  size_t max_images = 0u);
int parse_ollama_embed_request(const JsonValue &body, bool legacy_single, OllamaEmbedRequest &out,
                               std::string &err);

/* The model name of an /api/show body ("model", or the older "name"); false when absent. */
bool parse_ollama_show_request(const JsonValue &body, std::string &model, std::string &err);

/* {"version": ver} */
std::string format_ollama_version(const std::string &ver);
/* Built-in Cinder version string (compiled into server_ollama.o from CINDER_VERSION_STRING). */
const char *ollama_default_version();

struct OllamaModelDetails {
	std::string format;             /* "gguf" | "safetensors" */
	std::string family;             /* the architecture */
	std::string parameter_size;     /* "" when unknown */
	std::string quantization_level; /* "" when unknown */
};

struct OllamaModelEntry {
	std::string name;
	std::string modified_at; /* RFC 3339 */
	std::string expires_at;  /* ps only: RFC 3339 UTC expiration, omitted when empty */
	int64_t size = 0;
	int64_t size_vram = 0;      /* ps only */
	int64_t context_length = 0; /* ps only, 0: omitted */
	std::string digest;
	OllamaModelDetails details;
};

/* {"models": [{"name","model","modified_at","size","digest","details":{...}}]} */
std::string format_ollama_tags(const std::vector<OllamaModelEntry> &models);
/* {"models": [{"name","model","size","size_vram","context_length","digest","details":{...}}]} (resident models) */
std::string format_ollama_ps(const std::vector<OllamaModelEntry> &models);

struct OllamaShowInfo {
	std::string modelfile;
	std::string parameters;
	std::string template_text;
	std::string modified_at;
	OllamaModelDetails details;
	JsonValue model_info = JsonValue::make_object();
	std::vector<std::string> capabilities;
};
std::string format_ollama_show(const OllamaShowInfo &info);


/* The timings of a finished generation, all durations in nanoseconds. */
struct OllamaTimings {
	int64_t total_duration = 0;
	int64_t load_duration = 0;
	int64_t prompt_eval_count = 0;
	int64_t prompt_eval_duration = 0;
	int64_t eval_count = 0;
	int64_t eval_duration = 0;
};

/* One streamed line, or the whole non-streamed reply, of /api/chat or /api/generate. */
struct OllamaChunk {
	std::string model;
	std::string created_at; /* format_ollama_timestamp */
	std::string content;    /* message.content / response */
	std::string thinking;   /* message.thinking / thinking, omitted when empty */
	std::vector<ParsedToolCall>
		tool_calls; /* chat only: message.tool_calls, arguments as a JSON object */
	bool done = false;
	std::string done_reason; /* "stop" | "length" | "load", done only */
	OllamaTimings timings;   /* done only */
};

/* {"model","created_at","message":{"role":"assistant","content"[,"thinking"][,"tool_calls"]},"done"[,...timings]} */
std::string format_ollama_chat_chunk(const OllamaChunk &c);
/* {"model","created_at","response"[,"thinking"],"done"[,...timings]} */
std::string format_ollama_generate_chunk(const OllamaChunk &c);

/*
 * /api/embed: {"model","embeddings":[[...]],"total_duration","load_duration","prompt_eval_count"}; legacy
 * (/api/embeddings): {"embedding":[...]} holding the first vector (empty when there is none).
 */
std::string format_ollama_embed_response(const std::string &model,
                                         const std::vector<std::vector<float>> &embeddings,
                                         int64_t total_duration_ns, int64_t load_duration_ns,
                                         int64_t prompt_eval_count, bool legacy);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_OLLAMA_H */
