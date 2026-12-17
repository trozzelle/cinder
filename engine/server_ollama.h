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

#include "json.h"
#include "tool_call.h"
#include "vision_config.h"
#include "vision_image.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cinder
{

/* options{} of /api/chat and /api/generate. Negative / sentinel values mean "the server default". */
struct OllamaOptions {
	float temperature = -1.0f;
	float top_p = -1.0f;
	int32_t top_k = -1;
	float min_p = -1.0f;
	float typical_p = -1.0f;
	float repeat_penalty = -1.0f;
	int32_t repeat_last_n = -2;
	float presence_penalty = 0.0f;
	float frequency_penalty = 0.0f;
	int64_t num_predict = 0; /* <= 0: the server default */
	uint64_t seed = 0u;
	bool has_seed = false;
	std::vector<std::string> stop;
	float xtc_probability = -1.0f;
	float xtc_threshold = -1.0f;
	float dry_multiplier = -1.0f;
	float dry_base = -1.0f;
	uint32_t dry_allowed_length = std::numeric_limits<uint32_t>::max();
	int32_t dry_penalty_last_n = -2;
	std::vector<std::string> dry_sequence_breakers;
	bool has_dry_sequence_breakers = false;
};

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

/* The `think` field: absent, a boolean, or an effort tier ("low" / "medium" / "high"). */
struct OllamaThink {
	bool present = false;
	bool enabled = true;
	std::string effort; /* "" unless a tier was given */
};

/*
 * Per-request `keep_alive` residency control:
 *   - !present       : inherit server / pool default
 *   - unload_now     : 0 / "0" / "0s" — unload once quiet (or immediately if idle)
 *   - indefinite     : negative number / negative duration (e.g. -1, "-1m") — keep loaded
 *   - duration_sec>0 : positive duration in whole seconds (1..31536000)
 */
struct OllamaKeepAlive {
	bool     present      = false;
	bool     unload_now   = false;
	bool     indefinite   = false;
	uint32_t duration_sec = 0u;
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

struct OllamaPullRequest {
	std::string model;
	bool        stream = true;
};

struct OllamaDeleteRequest {
	std::string model;
};

struct OllamaCopyRequest {
	std::string source;
	std::string destination;
};

struct OllamaCreateRequest {
	std::string              model;
	std::string              from;
	std::string              system;
	std::string              template_text;
	bool                     stream = true;
	OllamaOptions            options;
	std::optional<bool>      enable_thinking;
	std::string              reasoning_effort;
	std::vector<std::string> adapters;
};

/* Parse a JSON `keep_alive` value (number seconds or duration string). Null leaves out.present=false. */
int parse_ollama_keep_alive(const JsonValue &val, OllamaKeepAlive &out, std::string &err);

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

int parse_ollama_pull_request(const JsonValue &body, OllamaPullRequest &out, std::string &err);
int parse_ollama_delete_request(const JsonValue &body, OllamaDeleteRequest &out, std::string &err);
int parse_ollama_copy_request(const JsonValue &body, OllamaCopyRequest &out, std::string &err);
int parse_ollama_create_request(const JsonValue &body, OllamaCreateRequest &out, std::string &err);

/* {"status": status} */
std::string format_ollama_status(const std::string &status);
/* {"status": status[, "digest": digest][, "total": total, "completed": completed]} */
std::string format_ollama_pull_status(const std::string &status,
                                      const std::string &digest = "",
                                      uint64_t total = 0u,
                                      uint64_t completed = 0u);

/* {"error": msg} */
std::string format_ollama_error(const std::string &msg);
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

/* "2026-12-12T01:02:03.456789012Z" for a Unix time in nanoseconds (UTC). */
std::string format_ollama_timestamp(int64_t unix_ns);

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
