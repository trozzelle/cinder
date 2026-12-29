/*
 * Cinder: engine/ollama_protocol.h
 *
 * Pure zero-dependency Ollama wire-protocol structs, parsers, and formatters
 * shared between single-model `cinder-serve` and multi-model `cinder serve --router`.
 * Depends only on engine/json.h and the C++ standard library (no Vision / ObjC++).
 */
#ifndef CINDER_ENGINE_OLLAMA_PROTOCOL_H
#define CINDER_ENGINE_OLLAMA_PROTOCOL_H

#include "base/json.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cinder
{

/* options{} of /api/chat, /api/generate, and /api/create. Negative / sentinel values mean "the server default". */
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
	bool has_presence_penalty = false;
	bool has_frequency_penalty = false;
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

/* Parse an options/parameters JSON object into `o` (merging on top of existing fields). */
int parse_ollama_options(const JsonValue *opts_v, OllamaOptions &o, std::string &err);
/* Parse a `think` JSON value (bool or "low"|"medium"|"high"). */
int parse_ollama_think(const JsonValue *v, OllamaThink &out, std::string &err);
/* Parse a JSON `keep_alive` value (number seconds or duration string). Null leaves out.present=false. */
int parse_ollama_keep_alive(const JsonValue &val, OllamaKeepAlive &out, std::string &err);

int parse_ollama_pull_request(const JsonValue &body, OllamaPullRequest &out, std::string &err);
int parse_ollama_delete_request(const JsonValue &body, OllamaDeleteRequest &out, std::string &err);
int parse_ollama_copy_request(const JsonValue &body, OllamaCopyRequest &out, std::string &err);
int parse_ollama_create_request(const JsonValue &body, OllamaCreateRequest &out, std::string &err);

/* {"error": msg} */
std::string format_ollama_error(const std::string &msg);
/* {"status": status} */
std::string format_ollama_status(const std::string &status);
/* {"status": status[, "digest": digest][, "total": total, "completed": completed]} */
std::string format_ollama_pull_status(const std::string &status,
                                      const std::string &digest = "",
                                      uint64_t total = 0u,
                                      uint64_t completed = 0u);
/* "2026-12-12T01:02:03.456789012Z" for a Unix time in nanoseconds (UTC). */
std::string format_ollama_timestamp(int64_t unix_ns);

} /* namespace cinder */

#endif /* CINDER_ENGINE_OLLAMA_PROTOCOL_H */
