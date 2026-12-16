/*
 * Cinder CLI: src/cli/cinder_speak.h
 *
 * Native `cinder speak` subcommand supporting:
 *   - Remote HTTP JSON synthesis (`--server URL`) to `POST /v1/audio/speech`
 *     (including chunked audio streaming for WAV and PCM)
 *   - Local Qwen3-TTS inference (`--model REF`) delegating to `cinder-infer --tts`
 *     so `build/cinder` remains strictly zero-GPU.
 */
#ifndef CINDER_CLI_SPEAK_H
#define CINDER_CLI_SPEAK_H

#include "audio_encode_pcm.h"
#include "cli/cinder_paths.h"
#include "json.h"
#include "tts_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::cli
{

struct SpeakCliOptions {
	std::string text;
	std::string input_file;
	std::string server_url; /* e.g. http://127.0.0.1:18080 */
	std::string api_key;
	std::string model;
	std::string voice = "alloy";
	bool voice_explicit = false;
	std::string instructions;
	std::string ref_audio_path;
	std::string ref_text;
	bool x_vector_only = false;
	std::string language = "auto";
	std::string format = "wav"; /* wav | pcm | flac | aac */
	float speed = 1.0f;
	bool stream = false;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::string output_path;
	bool to_stdout = false;
	std::string mode; /* auto | single-metal | single-hip | single-cpu */
	uint32_t max_tts_chars = kDefaultMaxTtsChars;
	uint32_t max_tts_seconds = kDefaultMaxTtsSec;
	bool no_pull = false;
	bool show_help = false;
};

int parse_speak_cli_args(const std::vector<std::string> &args, SpeakCliOptions &out,
                         std::string &err);

/* Build the OpenAI-compatible JSON request payload for POST /v1/audio/speech. */
JsonValue build_speech_request_json(const SpeakCliOptions &opts, const std::string &text);

/* Build an RFC 7578 multipart/form-data request for POST /v1/audio/speech with ref_audio. */
int build_speech_multipart_request(const SpeakCliOptions &opts, const std::string &text,
                                   const std::string &ref_filename,
                                   const std::string &ref_audio_bytes,
                                   std::string &out_content_type, std::string &out_body,
                                   std::string *err = nullptr);

int cmd_speak(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_SPEAK_H */
