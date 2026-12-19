/*
 * Cinder CLI: src/cli/cinder_transcribe.cpp
 *
 * Implements `cinder transcribe <audio-file>` for both remote OpenAI-compatible
 * HTTP servers (`--server`) and local Whisper or Parakeet STT checkpoints (`--model`,
 * delegating to `cinder-infer --audio`).
 */
#include "cli/cinder_transcribe.h"

#include "cli/cinder_http_client.h"
#include "cli/cinder_models.h"
#include "json.h"
#include "net_socket.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder::cli
{
namespace
{

volatile sig_atomic_t g_transcribe_cancel = 0;

void on_transcribe_sigint(int /*sig*/)
{
	g_transcribe_cancel = 1;
}

void print_transcribe_usage()
{
	std::printf(
		"Usage: cinder transcribe <audio-file> [options]\n"
		"\n"
		"Transcribe speech via a Whisper or Parakeet checkpoint, or translate via "
		"Whisper\n"
		"(local or remote server).\n"
		"\n"
		"Target (choose one):\n"
		"  --model <path|ref>        Local Whisper or Parakeet checkpoint path or HF/cache "
		"model ref\n"
		"  --server <url>            Remote Cinder / OpenAI server URL (e.g. "
		"http://127.0.0.1:18080)\n"
		"  --api-key <key>           Optional Bearer token for --server (or "
		"$CINDER_API_KEY)\n"
		"\n"
		"Options:\n"
		"  --language <code>         ISO-639-1 code or language name (default: "
		"auto-detect)\n"
		"  --translate               Translate speech to English (/v1/audio/translations, "
		"Whisper only)\n"
		"  --prompt <text>           Optional conditioning prompt\n"
		"  --format <fmt>            text | json | verbose_json | srt | vtt (default: "
		"text)\n"
		"  --temperature <float>     Sampling temperature in [0.0, 1.0] (default: 0.0)\n"
		"  --stream                  Stream transcript deltas over SSE (--server mode)\n"
		"  --output <path>           Write output to a file instead of stdout\n"
		"  --mode <mode>             Local backend: auto | single-metal | single-hip | "
		"single-cpu\n"
		"  --max-audio-bytes <N>     Max raw audio file size in bytes (default: 26214400)\n"
		"  --max-audio-seconds <N>   Max decoded audio duration in seconds (default: "
		"7200)\n"
		"  --no-pull                 Disable auto-pulling uncached HF refs\n"
		"  -h, --help                Show this help text\n");
}

std::string sanitize_filename(std::string_view raw)
{
	std::string out;
	out.reserve(raw.size());
	for (char c : raw) {
		const unsigned char uc = static_cast<unsigned char>(c);
		if (uc < 0x20u || uc == 0x7fu || c == '"' || c == '\\' || c == '/' || c == ';')
			out.push_back('_');
		else
			out.push_back(c);
	}
	return out.empty() ? std::string("audio.bin") : out;
}

constexpr size_t kMaxResponseBodyBytes = 64u * 1024u * 1024u;

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

bool has_unsafe_header_bytes(std::string_view s)
{
	for (char c : s) {
		const unsigned char uc = static_cast<unsigned char>(c);
		if (uc <= 0x20u || uc == 0x7fu)
			return true;
	}
	return false;
}

/* Validate a --server URL (http://, http+unix:// or unix:) and normalize it
 * (trailing '/' stripped, unix:<path> rewritten to http+unix://<encoded>). */
bool normalize_server_url(std::string_view url, std::string &out, std::string &err)
{
	out.clear();
	if (has_unsafe_header_bytes(url)) {
		err = "server URL contains invalid control or whitespace character";
		return false;
	}
	if (url.find('?') != std::string_view::npos || url.find('#') != std::string_view::npos) {
		err = "server URL must not contain query or fragment components";
		return false;
	}
	std::string nerr;
	if (cinder::normalize_http_base_url(url, out, &nerr) != 0) {
		err = "invalid server URL '" + std::string(url) + "': " + nerr;
		return false;
	}
	return true;
}

int read_regular_audio_file(const std::string &path, size_t max_bytes, std::string &out,
                            std::string &err)
{
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0) {
		const int e = errno;
		err = "failed to open '" + path + "': " + std::strerror(e);
		return -e;
	}
	struct stat st;
	std::memset(&st, 0, sizeof(st));
	if (::fstat(fd, &st) != 0) {
		const int e = errno;
		::close(fd);
		err = "failed to stat '" + path + "': " + std::strerror(e);
		return -e;
	}
	if (S_ISDIR(st.st_mode)) {
		::close(fd);
		err = "audio path is a directory: " + path;
		return -EISDIR;
	}
	if (!S_ISREG(st.st_mode)) {
		::close(fd);
		err = "audio path is not a regular file: " + path;
		return -EINVAL;
	}
	if (st.st_size <= 0) {
		::close(fd);
		err = "audio file is empty: " + path;
		return -EINVAL;
	}
	if (static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
		::close(fd);
		err = "audio file exceeds max_audio_bytes (" + std::to_string(max_bytes) +
		      " bytes)";
		return -EFBIG;
	}
	out.clear();
	out.reserve(static_cast<size_t>(st.st_size));
	char buf[65536];
	for (;;) {
		const ssize_t r = ::read(fd, buf, sizeof(buf));
		if (r < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			::close(fd);
			err = "failed reading '" + path + "': " + std::strerror(e);
			return -e;
		}
		if (r == 0)
			break;
		if (out.size() + static_cast<size_t>(r) > max_bytes) {
			::close(fd);
			err = "audio file exceeds max_audio_bytes (" + std::to_string(max_bytes) +
			      " bytes)";
			return -EFBIG;
		}
		out.append(buf, static_cast<size_t>(r));
	}
	::close(fd);
	if (out.empty()) {
		err = "audio file is empty: " + path;
		return -EINVAL;
	}
	return 0;
}

int run_remote_transcribe(const TranscribeCliOptions &opts)
{
	std::string normalized_url;
	std::string err;
	if (!normalize_server_url(opts.server_url, normalized_url, err)) {
		std::fprintf(stderr, "cinder transcribe: %s\n", err.c_str());
		return 2;
	}
	std::string api_key = opts.api_key;
	if (api_key.empty()) {
		if (const char *env = std::getenv("CINDER_API_KEY"); env && env[0] != '\0')
			api_key = env;
	}
	if (!api_key.empty() && has_unsafe_header_bytes(api_key)) {
		std::fprintf(stderr,
		             "cinder transcribe: API key contains invalid control or whitespace "
		             "character\n");
		return 2;
	}

	std::string audio_bytes;
	if (read_regular_audio_file(opts.audio_path, opts.max_audio_bytes, audio_bytes, err) != 0) {
		std::fprintf(stderr, "cinder transcribe: %s\n", err.c_str());
		return 1;
	}

	const std::string filename = std::filesystem::path(opts.audio_path).filename().string();
	std::string content_type;
	std::string body;
	if (build_multipart_audio_request(opts, filename, audio_bytes, content_type, body, &err) !=
	    0) {
		std::fprintf(stderr, "cinder transcribe: %s\n", err.c_str());
		return 1;
	}

	struct sigaction sa{};
	struct sigaction old_sa{};
	sa.sa_handler = on_transcribe_sigint;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0;
	::sigaction(SIGINT, &sa, &old_sa);
	g_transcribe_cancel = 0;
	struct SigintRestorer {
		struct sigaction prev;
		~SigintRestorer()
		{
			::sigaction(SIGINT, &prev, nullptr);
		}
	} restore_sigint{old_sa};

	std::ofstream file_out;
	std::ostream *out_stream = &std::cout;
	bool file_opened = false;
	auto ensure_out_stream = [&]() -> bool {
		if (opts.output_path.empty() || file_opened)
			return true;
		file_out.open(opts.output_path, std::ios::binary | std::ios::trunc);
		if (!file_out)
			return false;
		out_stream = &file_out;
		file_opened = true;
		return true;
	};

	std::string full_body;
	bool sse_saw_error = false;
	std::string sse_error_msg;
	bool sse_saw_done = false;
	bool body_err = false;
	std::string body_err_msg;

	auto on_body_chunk = [&](std::string_view chunk) -> bool {
		if (full_body.size() + chunk.size() > kMaxResponseBodyBytes) {
			body_err = true;
			body_err_msg = "response body exceeds 64 MiB limit";
			return false;
		}
		full_body.append(chunk.data(), chunk.size());
		return true;
	};

	auto on_sse_event = [&](std::string_view ev_data) -> bool {
		if (ev_data.empty() || ev_data == "[DONE]" || sse_saw_done)
			return true;
		JsonValue j;
		if (json_parse(ev_data, j) == 0 && j.is_object()) {
			if (const JsonValue *err_v = j.find("error"); err_v && !err_v->is_null()) {
				sse_saw_error = true;
				if (err_v->is_object()) {
					const JsonValue *m = err_v->find("message");
					sse_error_msg = (m && m->is_string())
					                        ? m->as_string()
					                        : json_stringify(*err_v);
				} else if (err_v->is_string()) {
					sse_error_msg = err_v->as_string();
				} else {
					sse_error_msg = json_stringify(*err_v);
				}
				return false;
			}
			const JsonValue *tp = j.find("type");
			if (tp && tp->is_string() && tp->as_string() == "error") {
				sse_saw_error = true;
				const JsonValue *m = j.find("message");
				sse_error_msg = (m && m->is_string()) ? m->as_string()
				                                      : std::string(ev_data);
				return false;
			}
			const JsonValue *dl = j.find("delta");
			if (tp && tp->is_string() && tp->as_string() == "transcript.text.delta" &&
			    dl && dl->is_string()) {
				if (!ensure_out_stream()) {
					body_err = true;
					body_err_msg = "cannot open output file '" +
					               opts.output_path + "'";
					return false;
				}
				*out_stream << dl->as_string();
				out_stream->flush();
			} else if (tp && tp->is_string() &&
			           tp->as_string() == "transcript.text.done") {
				sse_saw_done = true;
			}
		}
		return true;
	};

	HttpRequestOptions hopts;
	hopts.timeout_ms = 600000;
	hopts.bearer_token = api_key;
	hopts.cancel_flag = &g_transcribe_cancel;
	hopts.max_response_bytes = kMaxResponseBodyBytes;
	hopts.sse_unbounded = opts.stream;
	hopts.require_sse_done = false;

	HttpStreamResult res;
	const std::string request_url =
		normalized_url +
		(opts.translate ? "/v1/audio/translations" : "/v1/audio/transcriptions");
	const int rc = http_post_stream(request_url, content_type, body, hopts, res, on_body_chunk,
	                                on_sse_event, &err);

	if (rc == -ECANCELED) {
		std::fprintf(stderr, "cinder transcribe: interrupted\n");
		return 130;
	}
	if (sse_saw_error) {
		std::fprintf(stderr, "cinder transcribe: stream error: %s\n",
		             sse_error_msg.c_str());
		return 1;
	}
	if (body_err) {
		std::fprintf(stderr, "cinder transcribe: %s\n", body_err_msg.c_str());
		return 1;
	}
	if (rc == -EIO) {
		std::fprintf(stderr, "cinder transcribe: server returned HTTP %d: %s\n", res.status,
		             res.error_body.c_str());
		return 1;
	}
	if (rc != 0) {
		std::fprintf(stderr, "cinder transcribe: %s\n", err.c_str());
		return 1;
	}

	const bool is_sse =
		lower_ascii(res.content_type).find("text/event-stream") != std::string::npos;
	if (is_sse && !sse_saw_done && !res.sse_saw_done) {
		std::fprintf(stderr,
		             "cinder transcribe: SSE stream ended without completion marker\n");
		return 1;
	}
	if (!ensure_out_stream()) {
		std::fprintf(stderr, "cinder transcribe: cannot open output file '%s'\n",
		             opts.output_path.c_str());
		return 1;
	}
	if (is_sse) {
		*out_stream << "\n";
		out_stream->flush();
		return 0;
	}
	out_stream->write(full_body.data(), static_cast<std::streamsize>(full_body.size()));
	if (!full_body.empty() && full_body.back() != '\n')
		out_stream->put('\n');
	out_stream->flush();
	return 0;
}

} /* namespace */

int parse_transcribe_cli_args(const std::vector<std::string> &args, TranscribeCliOptions &out,
                              std::string &err)
{
	err.clear();
	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		bool from_eq = false;
		auto split_eq = [&](std::string_view pfx, std::string &v) -> bool {
			if (a.size() > pfx.size() && a.compare(0u, pfx.size(), pfx) == 0 &&
			    a[pfx.size()] == '=') {
				v = a.substr(pfx.size() + 1u);
				from_eq = true;
				return true;
			}
			return false;
		};
		auto need_val = [&](const char *flag, std::string &dst) -> bool {
			if (from_eq) {
				if (dst.empty()) {
					err = std::string(flag) + " requires a non-empty value";
					return false;
				}
				return true;
			}
			if (i + 1u >= args.size()) {
				err = std::string(flag) + " requires a value";
				return false;
			}
			dst = args[++i];
			return true;
		};

		std::string v;
		if (a == "-h" || a == "--help") {
			out.show_help = true;
			return 0;
		} else if (a == "--translate") {
			out.translate = true;
		} else if (a == "--stream") {
			out.stream = true;
		} else if (a == "--no-pull") {
			out.no_pull = true;
		} else if (a == "--server" || split_eq("--server", v)) {
			if (!need_val("--server", v))
				return -EINVAL;
			std::string normalized_url;
			if (!normalize_server_url(v, normalized_url, err))
				return -EINVAL;
			out.server_url = std::move(normalized_url);
		} else if (a == "--api-key" || split_eq("--api-key", v)) {
			if (!need_val("--api-key", v))
				return -EINVAL;
			if (has_unsafe_header_bytes(v)) {
				err = "--api-key contains invalid control or whitespace character";
				return -EINVAL;
			}
			out.api_key = v;
		} else if (a == "--model" || split_eq("--model", v)) {
			if (!need_val("--model", v))
				return -EINVAL;
			out.model = v;
		} else if (a == "--language" || split_eq("--language", v)) {
			if (!need_val("--language", v))
				return -EINVAL;
			out.language = v;
		} else if (a == "--prompt" || split_eq("--prompt", v)) {
			if (!need_val("--prompt", v))
				return -EINVAL;
			out.prompt = v;
		} else if (a == "--format" || split_eq("--format", v)) {
			if (!need_val("--format", v))
				return -EINVAL;
			if (v != "text" && v != "json" && v != "verbose_json" && v != "srt" &&
			    v != "vtt") {
				err = "--format must be text, json, verbose_json, srt, or vtt";
				return -EINVAL;
			}
			out.format = v;
		} else if (a == "--temperature" || split_eq("--temperature", v)) {
			if (!need_val("--temperature", v))
				return -EINVAL;
			char *endp = nullptr;
			errno = 0;
			const float tf = std::strtof(v.c_str(), &endp);
			if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(tf) ||
			    tf < 0.0f || tf > 1.0f) {
				err = "--temperature must be in [0.0, 1.0]";
				return -EINVAL;
			}
			out.temperature = tf;
		} else if (a == "--output" || a == "-o" || split_eq("--output", v)) {
			if (!need_val("--output", v))
				return -EINVAL;
			out.output_path = v;
		} else if (a == "--mode" || split_eq("--mode", v)) {
			if (!need_val("--mode", v))
				return -EINVAL;
			out.mode = v;
		} else if (a == "--max-audio-bytes" || split_eq("--max-audio-bytes", v)) {
			if (!need_val("--max-audio-bytes", v))
				return -EINVAL;
			char *endp = nullptr;
			errno = 0;
			const unsigned long long mb = std::strtoull(v.c_str(), &endp, 10);
			if (errno != 0 || !endp || *endp != '\0' || mb < kMinMaxAudioBytes ||
			    mb > kMaxMaxAudioBytes) {
				err = "--max-audio-bytes out of range [1048576, 268435456]";
				return -EINVAL;
			}
			out.max_audio_bytes = static_cast<size_t>(mb);
		} else if (a == "--max-audio-seconds" || split_eq("--max-audio-seconds", v)) {
			if (!need_val("--max-audio-seconds", v))
				return -EINVAL;
			char *endp = nullptr;
			errno = 0;
			const unsigned long long sec = std::strtoull(v.c_str(), &endp, 10);
			if (errno != 0 || !endp || *endp != '\0' || sec < 1ull ||
			    sec > kMaxAudioSec) {
				err = "--max-audio-seconds out of range [1, 28800]";
				return -EINVAL;
			}
			out.max_audio_seconds = static_cast<uint32_t>(sec);
		} else if (!a.empty() && a[0] != '-' && out.audio_path.empty()) {
			out.audio_path = a;
		} else {
			err = "unexpected argument: " + a;
			return -EINVAL;
		}
	}
	if (out.audio_path.empty()) {
		err = "missing required <audio-file> argument";
		return -EINVAL;
	}
	if (out.server_url.empty() && out.model.empty()) {
		err = "either --server <url> or --model <path|ref> is required";
		return -EINVAL;
	}
	if (out.stream) {
		if (out.server_url.empty()) {
			err = "--stream requires --server <url> (not supported with local --model)";
			return -EINVAL;
		}
		if (out.format != "text") {
			err = "--stream is only supported with --format text (got '" + out.format +
			      "')";
			return -EINVAL;
		}
	}
	return 0;
}

int build_multipart_audio_request(const TranscribeCliOptions &opts, const std::string &filename,
                                  const std::string &audio_bytes, std::string &out_content_type,
                                  std::string &out_body, std::string *err)
{
	if (audio_bytes.empty()) {
		if (err)
			*err = "audio payload is empty";
		return -EINVAL;
	}
	const std::string safe_name = sanitize_filename(filename);
	auto boundary_collides = [&](std::string_view b) -> bool {
		return audio_bytes.find(b) != std::string::npos ||
		       safe_name.find(b) != std::string::npos ||
		       filename.find(b) != std::string::npos ||
		       opts.model.find(b) != std::string::npos ||
		       opts.language.find(b) != std::string::npos ||
		       opts.prompt.find(b) != std::string::npos ||
		       opts.format.find(b) != std::string::npos;
	};
	std::string boundary = "----CinderTranscribeBoundary7e9a3c1f";
	for (uint32_t salt = 0u; boundary_collides(boundary) && salt < 4096u; ++salt) {
		boundary = "----CinderTranscribeBoundary7e9a3c1f_" + std::to_string(salt);
	}
	if (boundary_collides(boundary)) {
		if (err)
			*err = "failed to choose collision-free multipart boundary";
		return -EIO;
	}

	out_content_type = "multipart/form-data; boundary=" + boundary;
	out_body.clear();
	out_body.reserve(audio_bytes.size() + 1024u);

	auto add_field = [&](std::string_view name, std::string_view val) {
		out_body += "--";
		out_body += boundary;
		out_body += "\r\nContent-Disposition: form-data; name=\"";
		out_body.append(name.data(), name.size());
		out_body += "\"\r\n\r\n";
		out_body.append(val.data(), val.size());
		out_body += "\r\n";
	};
	out_body += "--";
	out_body += boundary;
	out_body += "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"";
	out_body += safe_name;
	out_body += "\"\r\nContent-Type: application/octet-stream\r\n\r\n";
	out_body.append(audio_bytes.data(), audio_bytes.size());
	out_body += "\r\n";

	if (!opts.model.empty())
		add_field("model", opts.model);
	if (!opts.language.empty() && !opts.translate)
		add_field("language", opts.language);
	if (!opts.prompt.empty())
		add_field("prompt", opts.prompt);
	add_field("response_format", opts.format);
	if (opts.temperature > 0.0f) {
		char tbuf[32];
		std::snprintf(tbuf, sizeof(tbuf), "%.4g", static_cast<double>(opts.temperature));
		add_field("temperature", tbuf);
	}
	if (opts.stream)
		add_field("stream", "true");

	out_body += "--";
	out_body += boundary;
	out_body += "--\r\n";
	return 0;
}

int cmd_transcribe(const InstallPaths &paths, const std::vector<std::string> &args)
{
	TranscribeCliOptions opts{};
	std::string err;
	if (parse_transcribe_cli_args(args, opts, err) != 0) {
		std::fprintf(stderr, "cinder transcribe: %s\n", err.c_str());
		print_transcribe_usage();
		return 2;
	}
	if (opts.show_help) {
		print_transcribe_usage();
		return 0;
	}
	if (!opts.server_url.empty())
		return run_remote_transcribe(opts);

	/* Local execution: delegate to cinder-infer so `build/cinder` remains zero-GPU. */
	const std::string models_dir = default_models_dir();
	bool attempted = false;
	std::string perr;
	const char *no_auto_pull_env = std::getenv("CINDER_NO_AUTO_PULL");
	const bool env_no_pull = no_auto_pull_env && std::strcmp(no_auto_pull_env, "1") == 0;
	const bool allow_pull = !opts.no_pull && !env_no_pull;
	std::string resolved_model = resolve_or_pull_model_arg(paths, opts.model, models_dir,
	                                                       allow_pull, &attempted, &perr);
	if (resolved_model.empty()) {
		if (attempted) {
			std::fprintf(stderr, "cinder transcribe: failed to pull '%s': %s\n",
			             opts.model.c_str(), perr.c_str());
			return 1;
		}
		resolved_model = opts.model;
	}

	const std::string bin_path = find_libexec_binary(paths, "cinder-infer");
	std::vector<std::string> infer_args;
	infer_args.push_back("--model");
	infer_args.push_back(resolved_model);
	infer_args.push_back("--audio");
	infer_args.push_back(opts.audio_path);
	infer_args.push_back("--audio-format");
	infer_args.push_back(opts.format);
	if (!opts.language.empty()) {
		infer_args.push_back("--language");
		infer_args.push_back(opts.language);
	}
	if (opts.translate)
		infer_args.push_back("--translate");
	if (!opts.prompt.empty()) {
		infer_args.push_back("--prompt");
		infer_args.push_back(opts.prompt);
	}
	if (opts.temperature > 0.0f) {
		char tbuf[32];
		std::snprintf(tbuf, sizeof(tbuf), "%.4g", static_cast<double>(opts.temperature));
		infer_args.push_back("--temp");
		infer_args.push_back(tbuf);
	}
	if (!opts.output_path.empty()) {
		infer_args.push_back("--output");
		infer_args.push_back(opts.output_path);
	}
	if (!opts.mode.empty()) {
		infer_args.push_back("--mode");
		infer_args.push_back(opts.mode);
	}
	infer_args.push_back("--max-audio-bytes");
	infer_args.push_back(std::to_string(opts.max_audio_bytes));
	infer_args.push_back("--max-audio-seconds");
	infer_args.push_back(std::to_string(opts.max_audio_seconds));

	if (::access(bin_path.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "cinder transcribe: executable not found: %s\n",
		             bin_path.c_str());
		return 127;
	}
	std::vector<char *> cargv;
	cargv.reserve(infer_args.size() + 2u);
	cargv.push_back(const_cast<char *>(bin_path.c_str()));
	for (const auto &a : infer_args)
		cargv.push_back(const_cast<char *>(a.c_str()));
	cargv.push_back(nullptr);
	::execv(bin_path.c_str(), cargv.data());
	std::fprintf(stderr, "cinder transcribe: exec %s failed: %s\n", bin_path.c_str(),
	             std::strerror(errno));
	return 127;
}

} /* namespace cinder::cli */
