/*
 * Cinder CLI: src/cli/cinder_transcribe.h
 *
 * Native `cinder transcribe <audio-file>` subcommand supporting:
 *   - Remote HTTP multipart upload (`--server URL`) to `/v1/audio/transcriptions`
 *     or `/v1/audio/translations` (including SSE `stream=true` deltas)
 *   - Local Whisper or Parakeet STT inference (`--model REF`) delegating to
 *     `cinder-infer --audio`
 *     so `build/cinder` remains strictly zero-GPU.
 */
#ifndef CINDER_CLI_TRANSCRIBE_H
#define CINDER_CLI_TRANSCRIBE_H

#include "core/audio_config.h"
#include "cli/cinder_paths.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder::cli
{

struct TranscribeCliOptions {
	std::string audio_path;
	std::string server_url; /* e.g. http://127.0.0.1:18080 */
	std::string api_key;
	std::string model;
	std::string language;
	std::string prompt;
	std::string format = "text"; /* text | json | verbose_json | srt | vtt */
	float temperature = 0.0f;
	bool translate = false;
	bool stream = false;
	std::string output_path;
	std::string mode; /* single-metal | single-hip | single-cpu | auto */
	size_t max_audio_bytes = kDefaultMaxAudioBytes;
	uint32_t max_audio_seconds = kDefaultMaxAudioSec;
	bool no_pull = false;
	bool show_help = false;
};

int parse_transcribe_cli_args(const std::vector<std::string> &args, TranscribeCliOptions &out,
                              std::string &err);

/*
 * Build a binary-safe RFC 7578 `multipart/form-data` payload for
 * `/v1/audio/transcriptions` or `/v1/audio/translations`. Chooses a boundary
 * guaranteed not to appear inside `audio_bytes` and strips control/quote chars
 * from `filename`.
 */
int build_multipart_audio_request(const TranscribeCliOptions &opts, const std::string &filename,
                                  const std::string &audio_bytes, std::string &out_content_type,
                                  std::string &out_body, std::string *err = nullptr);

int cmd_transcribe(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_TRANSCRIBE_H */
