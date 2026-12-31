/*
 * Cinder: server/internal/server_impl.h
 *
 * Private implementation declarations shared across CinderServer compilation
 * units under src/server/. Never include outside src/server/.
 */
#ifndef CINDER_SERVER_INTERNAL_SERVER_IMPL_H
#define CINDER_SERVER_INTERNAL_SERVER_IMPL_H

#include "base/json.h"
#include "modalities/audio/audio_decode.h"
#include "modalities/stt/stt_engine.h"
#include "modalities/tts/tts_engine.h"
#include "scope/scope_server.h"
#include "server/routes/server_anthropic.h"
#include "server/routes/server_ollama.h"
#include "server/routes/server_openai.h"
#include "server/server.h"
#include "text/grammar.h"
#include "text/tool_call.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder
{

namespace server_internal
{

struct RequestLogContext {
	std::string method;
	std::string path;
	std::string request_id;
	std::string model;
	bool has_stream = false;
	bool stream = false;
	bool has_inference_stats = false;
	uint64_t prompt_tokens = 0u;
	uint64_t completion_tokens = 0u;
	double ttft_ms = 0.0;
	double tok_s = 0.0;
	std::string finish_reason;
	std::string error;
	std::string input_payload;
	std::string output_payload;
	int status = 0;
	bool quiet_poll = false;
	bool suppress = false;
	std::chrono::steady_clock::time_point t_start;
};

struct RequestLogScope {
	int fd = -1;
	RequestLogContext ctx;

	explicit RequestLogScope(int client_fd, std::string method, std::string path,
	                         std::string request_id);
	~RequestLogScope();
	RequestLogScope(const RequestLogScope &) = delete;
	RequestLogScope &operator=(const RequestLogScope &) = delete;
};

struct SseStream {
	int fd;
	std::atomic<bool> &cancel_flag;
	const http::HttpReplyContext &reply_ctx;
	bool started = false;
	bool ok = true;
	const char *content_type =
		"text/event-stream; charset=utf-8"; /* "application/x-ndjson" for the Ollama routes */

	bool ensure_started();
	bool send_json(const JsonValue &chunk);
	void send_error_and_finish(const std::string &msg, const char *type);
	/* Sends frames that are already "event: ...\ndata: ...\n\n" (the Anthropic and Responses wire formats). */
	bool send_raw(const std::string &frames);
	/* An SSE comment: every EventSource / SDK parser ignores it, a proxy or client read timeout sees traffic. */
	bool send_keepalive_comment();
	void finish_done();
	void finish_eof();
};

struct ResponseFormat {
	OpenAiResponseFormat::Kind kind = OpenAiResponseFormat::Kind::Text;
	const JsonValue *schema = nullptr;
};

void set_err(std::string *err, const std::string &msg);
std::string trim_ws(std::string_view s);
int64_t steady_now_ns();
int64_t wall_clock_ns();
int64_t ns_since(std::chrono::steady_clock::time_point t0);
OllamaModelDetails ollama_details(const std::string &model_path, const std::string &arch_name);

RequestLogContext *find_req_log(int fd);
void record_req_log_status(int fd, int status, bool is_stream = false);
void record_req_log_error(int fd, const std::string &msg);
void record_req_log_model(int fd, std::string model, std::optional<bool> stream_opt = std::nullopt);
void record_req_log_finish_reason(int fd, std::string fr);

std::string url_decode_query(std::string_view raw);
bool parse_strict_u64(std::string_view s, uint64_t &out);
JsonValue make_logging_config_json(const log::LogRuntimeState &st);
bool find_query_param(std::string_view query, std::string_view key, std::string &out_val);
bool parse_log_query_filter(std::string_view query, log::LogFilter &filter, std::string &err,
                            bool *has_after_out = nullptr);

void send_http_response(int fd, int code, const char *content_type, const std::string &body,
                        const http::HttpReplyContext &reply_ctx);
void send_json_error(int fd, int code, const std::string &msg,
                     const http::HttpReplyContext &reply_ctx,
                     const char *err_type = "invalid_request_error",
                     const char *err_code = nullptr);
bool start_sse_response(int fd, const http::HttpReplyContext &reply_ctx,
                        const char *content_type = "text/event-stream; charset=utf-8");
void send_anthropic_error(int fd, int code, const std::string &msg,
                          const http::HttpReplyContext &reply_ctx);
void send_ollama_error(int fd, int code, const std::string &msg,
                       const http::HttpReplyContext &reply_ctx);

OpenAiUsage to_openai_usage(const RunStats &st, bool include_prediction_details,
                            uint64_t override_completion_tokens = UINT64_MAX);
std::string strip_slot_dir_slashes(std::string p);
int ensure_slot_save_directory(const std::string &raw_dir, bool allow_create, std::string *err);
const char *compute_finish_reason(const GenerateRequest &req, const RunStats &st,
                                  const Tokenizer &tok);
void add_vision_fields(JsonValue &obj, const DualGpuEngine *engine);

} /* namespace server_internal */

struct CinderServer::AudioJob : public QueuedJobBase {
	DecodedAudio audio;
	SttRequest req;
	SttResult result;
	std::deque<std::string> delta_queue;
};

struct CinderServer::TtsJob : public QueuedJobBase {
	TtsRequest req;
	TtsResult result;
	bool streaming = false;
	bool register_voice = false;
	std::string register_voice_name;
	std::deque<std::vector<float>> pcm_queue;
};

struct CinderServer::GenerationIntakeSpec {
	const std::vector<ChatMessage> *messages = nullptr;
	const std::vector<ToolFunction> *tools = nullptr;
	const JsonValue *chat_tools = nullptr;
	const JsonValue *chat_template_kwargs = nullptr;
	ToolChoice tool_choice;
	bool parallel_tool_calls = true;
	server_internal::ResponseFormat format;
	bool enable_thinking = false;
	bool apply_thinking_budget = true;
	uint32_t max_tokens = 0u; /* 0: the server default */
	float temperature = -1.0f;
	float top_p = -1.0f;
	int32_t top_k = -1;
	const std::vector<std::string> *stop_sequences = nullptr;
	const OpenAiSamplerFields *samplers = nullptr;
	const OpenAiSamplingControls *openai_sampling = nullptr;
	const OllamaOptions *ollama_options = nullptr;
	int32_t thinking_budget_tokens = -1;
	bool has_thinking_override = false;
	bool strict_thinking_override = false;
	std::string_view reasoning_effort;
	const std::string *raw_prompt = nullptr;
	bool raw_add_bos = true;
	std::vector<DecodedImage> *images = nullptr;
	std::vector<VisionDetailLevel> *image_details = nullptr;
	std::vector<DecodedVideo> *videos = nullptr;
	std::vector<VisionDetailLevel> *video_details = nullptr;
	std::vector<DecodedAudio> *audios = nullptr;
	std::string prompt_cache_key;
	int32_t preferred_slot = -1;
	std::string gbnf_grammar;
	uint32_t n = 1u;
	uint64_t request_seq = 0u;
	bool has_prediction = false;
	std::string_view prediction_text;
	const JsonValue *lora_json = nullptr;
	const std::vector<LoraRequestItem> *preparsed_loras = nullptr;
	bool preparsed_has_explicit_loras = false;
	int client_fd = -1;
	const std::unordered_map<std::string, std::string> *headers = nullptr;
};

struct CinderServer::PreparedGenerationIntake {
	std::vector<std::shared_ptr<PendingJob>> jobs;
	std::vector<std::shared_ptr<GrammarConstraint>> constraints;
	std::shared_ptr<const Grammar> grammar;
	ToolCallFormat tool_format = ToolCallFormat::None;
	bool tools_active = false;
	bool split_reasoning = false;
	scope::ScopeHookError scope_err;
	scope::ScopeServer::RequestHookGuard scope_guard;

	const std::shared_ptr<PendingJob> &job() const
	{
		return jobs[0];
	}
	const std::shared_ptr<GrammarConstraint> &constraint() const
	{
		return constraints[0];
	}
};

struct CinderServer::OllamaGeneration {
	GenerationIntakeSpec spec;
	const OllamaOptions *options = nullptr;
	OllamaThink think;
	const std::unordered_map<std::string, std::string> *headers = nullptr;
	std::string model;
	std::vector<LoraRequestItem> loras;
	bool has_explicit_loras = false;
	bool chat = true;
	bool stream = true;
	std::chrono::steady_clock::time_point t_start;
	int64_t load_ns = 0;
};

} /* namespace cinder */

#endif /* CINDER_SERVER_INTERNAL_SERVER_IMPL_H */
