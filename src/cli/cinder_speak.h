/*
 * Cinder CLI: src/cli/cinder_speak.h
 *
 * Native `cinder speak` subcommand supporting:
 *   - Remote HTTP JSON synthesis (`--server URL`) to `POST /v1/audio/speech`
 *     (including chunked audio streaming for WAV and PCM)
 *   - Local TTS inference (`--model REF`, Qwen3-TTS / Orpheus-3B / Kokoro-82M)
 *     delegating to `cinder-infer --tts` so `build/cinder` remains strictly zero-GPU.
 */
#ifndef CINDER_CLI_SPEAK_H
#define CINDER_CLI_SPEAK_H

#include "base/audio_encode_pcm.h"
#include "cli/cinder_paths.h"
#include "base/json.h"
#include "core/tts_config.h"

#include <csignal>
#include <cstddef>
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
	std::string snac_model;
	std::string tts_arch; /* auto | qwen3 | orpheus | kokoro */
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

/* Build the argument vector passed to `cinder-infer` for local TTS synthesis. */
std::vector<std::string> build_speak_infer_args(const SpeakCliOptions &opts,
                                                const std::string &resolved_model,
                                                const std::string &resolved_snac_model = {},
                                                const std::string &stdin_text = {});

/* Write `len` bytes to `fd`, retrying on EINTR unless `cancel_flag` is set.
 * Returns 0 on success, -ECANCELED on cancellation, or negated errno on error. */
int write_all_fd(int fd, const void *buf, size_t len,
                 const volatile sig_atomic_t *cancel_flag = nullptr);

int cmd_speak(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_SPEAK_H */
