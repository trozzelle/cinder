/*
 * Cinder: engine/server_openai.h
 *
 * Pure wire-translation module for OpenAI-compatible HTTP endpoints
 * (/v1/chat/completions, /v1/completions, /v1/embeddings, /v1/rerank) and
 * centralized engine return-code to HTTP error mapping.
 *
 * Zero sockets, zero DualGpuEngine, and zero GPU headers so every parser and
 * formatter is unit-testable offline.
 */
#ifndef CINDER_ENGINE_SERVER_OPENAI_H
#define CINDER_ENGINE_SERVER_OPENAI_H

#include "formats/encoder_model.h"
#include "base/json.h"
#include "server/media_ingest.h"
#include "server/routes/server_responses.h"
#include "text/tokenizer.h"
#include "text/tool_call.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder
{

inline constexpr size_t kMaxEmbeddingInputs = 64u;
inline constexpr size_t kMaxRerankDocs = 1024u;

inline constexpr float kOpenAiMaxSamplingPenalty = 2.0f;
inline constexpr float kOpenAiMaxLogitBias = 100.0f;
inline constexpr size_t kOpenAiMaxLogitBiasEntries = 256u;
inline constexpr uint32_t kOpenAiMaxTopLogprobs = 20u;

enum class ErrorRouteKind : uint8_t {
	Generation,
	Embeddings,
	Rerank,
	AudioStt,
	AudioTts,
	AudioVoices,
};

struct HttpErrorResult {
	int status = 500;
	const char *type = "server_error";
	std::string message;
};

/*
 * Centralized mapping from negative-errno engine/job return codes to HTTP status,
 * OpenAI error type, and fallback message across all serving routes.
 */
HttpErrorResult map_engine_rc_to_http(int rc, ErrorRouteKind kind, const std::string &detail = "");

struct OpenAiResponseFormat {
	enum class Kind : uint8_t {
		Text,
		JsonObject,
		JsonSchema,
	};
	Kind kind = Kind::Text;
	JsonValue schema;
};

struct OpenAiThinkingControls {
	std::string effort;
	int32_t budget_tokens = -1;
};

struct OpenAiRequestExtras {
	uint32_t n = 1u;
	std::string prompt_cache_key;
	int32_t id_slot = -1;
	std::string grammar;
	bool has_prediction = false;
	std::string prediction_text;
};

struct OpenAiSamplingControls {
	uint32_t max_tokens = 256u;
	float temperature = -1.0f;
	float top_p = -1.0f;
	int32_t top_k = -1;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::vector<std::string> stop_strings;
	float frequency_penalty = 0.0f;
	float presence_penalty = 0.0f;
	std::vector<std::pair<int32_t, float>> logit_bias;
	bool include_logprobs = false;
	uint32_t top_logprobs = 0u;
	OpenAiSamplerFields samplers;
};

struct OpenAiLogprobItem {
	int32_t token_id = -1;
	float logprob = 0.0f;
	std::vector<std::pair<int32_t, float>> top;
};

struct OpenAiUsage {
	uint32_t prompt_tokens = 0u;
	uint32_t cached_prompt_tokens = 0u;
	uint32_t accepted_prediction_tokens = 0u;
	uint32_t rejected_prediction_tokens = 0u;
	uint64_t completion_tokens = 0u;
	bool include_prediction_details = false;
};

struct OpenAiChatRequest {
	std::vector<ChatMessage> messages;
	MediaIngest media;
	bool stream = false;
	bool include_usage = false;
	OpenAiThinkingControls thinking;
	bool return_progress = false;
	bool enable_thinking = true;
	bool has_chat_template_kwargs = false;
	JsonValue chat_template_kwargs;
	std::vector<ToolFunction> tools;
	JsonValue chat_tools;
	ToolChoice tool_choice;
	bool parallel_tool_calls = true;
	OpenAiRequestExtras extras;
	OpenAiResponseFormat response_format;
	OpenAiSamplingControls sampling;
};

struct OpenAiCompletionRequest {
	std::string prompt;
	bool stream = false;
	bool echo = false;
	bool include_usage = false;
	bool return_progress = false;
	OpenAiRequestExtras extras;
	OpenAiSamplingControls sampling;
};

struct OpenAiEmbeddingRequest {
	std::vector<std::vector<int32_t>> inputs;
	std::vector<std::vector<int32_t>> token_type_ids;
	bool base64 = false;
	uint32_t dimensions = 0u;
	EmbedPoolMode pool = EmbedPoolMode::Auto;
	uint64_t prompt_tokens = 0u;
};

struct OpenAiRerankRequest {
	std::string query;
	std::vector<std::string> documents;
	size_t top_n = 0u;
	bool return_documents = false;
	std::string instruction;
	bool raw_scores = false;
};

struct OpenAiChatChoice {
	uint32_t index = 0u;
	std::string reasoning_content;
	std::string content;
	std::vector<ParsedToolCall> tool_calls;
	std::vector<std::string> tool_call_ids;
	const char *finish_reason = "stop";
	bool include_logprobs = false;
	std::vector<OpenAiLogprobItem> logprobs;
};

struct OpenAiCompletionChoice {
	uint32_t index = 0u;
	std::string text;
	const char *finish_reason = "stop";
	bool include_logprobs = false;
	std::vector<OpenAiLogprobItem> logprobs;
	size_t text_offset = 0u;
};

std::string openai_utf8_lossy(std::string_view s);
bool openai_json_integer(const JsonValue &v, int64_t &out);
std::string openai_base64_encode(const uint8_t *data, size_t n);

int parse_openai_chat_messages(const JsonValue &msgs, std::vector<ChatMessage> &out,
                               std::string &err, const MediaLoadOptions *media, MediaIngest &ing,
                               const VideoLoadOptions *video_opt = nullptr,
                               bool native_video = false,
                               const AudioDecodeOptions *audio_opt = nullptr);

int parse_openai_chat_request(const JsonValue &body, uint32_t max_slots, uint32_t vocab_size,
                              uint32_t default_max_tokens, bool default_enable_thinking,
                              const MediaLoadOptions *media, const VideoLoadOptions *video_opt,
                              bool native_video, const AudioDecodeOptions *audio_opt,
                              OpenAiChatRequest &out, std::string &err);

int parse_openai_completion_request(const JsonValue &body, uint32_t max_slots, uint32_t vocab_size,
                                    uint32_t default_max_tokens, OpenAiCompletionRequest &out,
                                    std::string &err);

int parse_openai_embeddings_request(const JsonValue &body, const Tokenizer &tok,
                                    const ModelConfig &cfg, uint32_t context_len,
                                    uint32_t kv_seq_limit, uint32_t embed_dim, uint32_t vocab_size,
                                    OpenAiEmbeddingRequest &out, std::string &err);

int parse_openai_rerank_request(const JsonValue &body, OpenAiRerankRequest &out, std::string &err);

JsonValue format_openai_tool_call(const ParsedToolCall &c, const std::string &id, int64_t index);
JsonValue format_openai_usage(const OpenAiUsage &u);
JsonValue format_openai_prompt_progress(uint32_t total, uint32_t cached, uint32_t processed,
                                        double time_ms);
JsonValue format_openai_chat_logprobs(const Tokenizer &tok,
                                      const std::vector<OpenAiLogprobItem> &lps);
JsonValue format_openai_completion_logprobs(const Tokenizer &tok,
                                            const std::vector<OpenAiLogprobItem> &lps,
                                            size_t &text_offset);

JsonValue make_openai_chat_chunk(const std::string &id, int64_t created, const std::string &model,
                                 uint32_t choice_index, bool send_role,
                                 const std::string &reasoning, const std::string &content,
                                 const char *finish_reason, const JsonValue *usage_obj,
                                 const JsonValue *tool_calls, const Tokenizer *tok,
                                 const std::vector<OpenAiLogprobItem> *logprobs);
std::string format_openai_chat_completion_response(const std::string &id, int64_t created,
                                                   const std::string &model,
                                                   const std::vector<OpenAiChatChoice> &choices,
                                                   const OpenAiUsage &usage, const Tokenizer &tok);

JsonValue make_openai_completion_chunk(const std::string &id, int64_t created,
                                       const std::string &model, uint32_t choice_index,
                                       const std::string &text, const char *finish_reason,
                                       const JsonValue *usage_obj, const Tokenizer *tok,
                                       const std::vector<OpenAiLogprobItem> *logprobs,
                                       size_t *text_offset);
std::string format_openai_completion_response(const std::string &id, int64_t created,
                                              const std::string &model,
                                              const std::vector<OpenAiCompletionChoice> &choices,
                                              const OpenAiUsage &usage, const Tokenizer &tok);

int format_openai_embeddings_response(const std::string &model,
                                      std::vector<std::vector<float>> &vectors, uint32_t embed_dim,
                                      uint32_t dims, bool l2_normalize, bool base64,
                                      uint64_t prompt_tokens, std::string &out_json,
                                      std::string &err);

int format_openai_rerank_response(const std::string &model,
                                  const std::vector<std::string> &documents,
                                  const std::vector<float> &scores, uint32_t prompt_tokens,
                                  size_t top_n, bool return_documents, std::string &out_json,
                                  std::string &err);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_OPENAI_H */
