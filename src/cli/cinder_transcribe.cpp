/*
 * Cinder CLI: src/cli/cinder_transcribe.cpp
 *
 * Implements `cinder transcribe <audio-file>` for both remote OpenAI-compatible
 * HTTP servers (`--server`) and local Whisper or Parakeet STT checkpoints (`--model`,
 * delegating to `cinder-infer --audio`).
 */
#include "cli/cinder_transcribe.h"

#include "cli/cinder_models.h"
#include "http_transport.h"
#include "json.h"
#include "net_socket.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <netdb.h>
#include <sstream>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

namespace cinder::cli
{
namespace
{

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

struct ParsedHttpUrl {
	cinder::HttpEndpoint ep;
	std::string base_path; /* request-path prefix without trailing '/' */
};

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

bool parse_http_url(std::string_view url, ParsedHttpUrl &out, std::string &err)
{
	out = ParsedHttpUrl{};
	std::string normalized;
	if (!normalize_server_url(url, normalized, err))
		return false;
	std::string perr;
	if (cinder::parse_http_endpoint(normalized, out.ep, &perr) != 0) {
		err = "invalid server URL '" + std::string(url) + "': " + perr;
		return false;
	}
	out.base_path = out.ep.path;
	while (!out.base_path.empty() && out.base_path.back() == '/')
		out.base_path.pop_back();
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
	ParsedHttpUrl u{};
	std::string err;
	if (!parse_http_url(opts.server_url, u, err)) {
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

	std::string connect_err;
	const int fd = cinder::connect_http_endpoint(u.ep, 30000, nullptr, &connect_err);
	if (fd < 0) {
		std::fprintf(stderr, "cinder transcribe: failed to connect to server: %s\n",
		             connect_err.c_str());
		return 1;
	}
	const int one = 1;
	(void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	struct timeval tv;
	std::memset(&tv, 0, sizeof(tv));
	tv.tv_sec = 600;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	const std::string endpoint = u.base_path + (opts.translate ? "/v1/audio/translations"
	                                                           : "/v1/audio/transcriptions");
	std::ostringstream req;
	req << "POST " << endpoint << " HTTP/1.1\r\n"
	    << "Host: " << u.ep.host_header << "\r\n"
	    << "Content-Type: " << content_type << "\r\n"
	    << "Content-Length: " << body.size() << "\r\n";
	if (!api_key.empty())
		req << "Authorization: Bearer " << api_key << "\r\n";
	req << "Connection: close\r\n\r\n";
	const std::string req_hdr = req.str();
	const bool send_ok = http::send_all_fd(fd, req_hdr.data(), req_hdr.size(), 600000) &&
	                     http::send_all_fd(fd, body.data(), body.size(), 600000);

	/* Read HTTP response headers (even after early write failure, e.g., early 401/413). */
	std::string rem;
	http::HttpResponseHead hdrs;
	std::string hdr_err;
	if (http::read_http_response_head(fd, rem, hdrs, 600000, nullptr, &hdr_err) != 0) {
		::close(fd);
		if (!send_ok) {
			std::fprintf(stderr, "cinder transcribe: failed sending HTTP request\n");
		} else {
			std::fprintf(stderr, "cinder transcribe: %s\n",
			             hdr_err.empty() ? "incomplete HTTP response"
			                             : hdr_err.c_str());
		}
		return 1;
	}

	const int http_status = hdrs.status_code;
	const bool is_chunked = hdrs.chunked;
	const bool has_content_length = hdrs.has_content_length;
	const size_t content_length = hdrs.content_length;
	bool is_sse = false;
	if (auto ctit = hdrs.headers.find("content-type"); ctit != hdrs.headers.end()) {
		if (lower_ascii(ctit->second).find("text/event-stream") != std::string::npos)
			is_sse = true;
	}

	const bool sse_ok_mode = (http_status >= 200 && http_status < 300 && is_sse);
	if (!is_chunked && has_content_length && !sse_ok_mode &&
	    content_length > kMaxResponseBodyBytes) {
		::close(fd);
		std::fprintf(stderr,
		             "cinder transcribe: response Content-Length exceeds 64 MiB limit\n");
		return 1;
	}

	std::ofstream file_out;
	std::ostream *out_stream = &std::cout;
	if (!opts.output_path.empty()) {
		file_out.open(opts.output_path, std::ios::binary | std::ios::trunc);
		if (!file_out) {
			::close(fd);
			std::fprintf(stderr, "cinder transcribe: cannot open output file '%s'\n",
			             opts.output_path.c_str());
			return 1;
		}
		out_stream = &file_out;
	}

	std::string full_body;
	http::SseFrameParser sse;
	bool sse_saw_error = false;
	std::string sse_error_msg;
	bool body_err = false;
	std::string body_err_msg;

	auto on_sse_event = [&](const http::SseEvent &ev) -> bool {
		if (ev.data.empty() || ev.data == "[DONE]")
			return true;
		JsonValue j;
		if (json_parse(ev.data, j) == 0 && j.is_object()) {
			if (const JsonValue *err_v = j.find("error")) {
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
				sse_error_msg = (m && m->is_string()) ? m->as_string() : ev.data;
				return false;
			}
			const JsonValue *dl = j.find("delta");
			if (tp && tp->is_string() && tp->as_string() == "transcript.text.delta" &&
			    dl && dl->is_string()) {
				*out_stream << dl->as_string();
				out_stream->flush();
			}
		}
		return true;
	};

	auto consume_bytes = [&](std::string &chunk) {
		if (sse_ok_mode) {
			if (chunk.size() > kMaxResponseBodyBytes) {
				body_err = true;
				body_err_msg = "SSE buffer exceeds 64 MiB limit";
				chunk.clear();
				return;
			}
			sse.feed(chunk, on_sse_event);
			if (sse.pending_bytes() > kMaxResponseBodyBytes) {
				body_err = true;
				body_err_msg = "SSE buffer exceeds 64 MiB limit";
				chunk.clear();
				return;
			}
		} else {
			if (full_body.size() + chunk.size() > kMaxResponseBodyBytes) {
				body_err = true;
				body_err_msg = "response body exceeds 64 MiB limit";
				chunk.clear();
				return;
			}
			full_body.append(chunk);
		}
		chunk.clear();
	};

	http::IncrementalChunkDecoder chunk_dec;
	const size_t chunk_cap = sse_ok_mode ? SIZE_MAX : kMaxResponseBodyBytes;
	bool chunk_eof = false;
	size_t received_body_bytes = 0u;
	if (is_chunked) {
		std::string decoded;
		const auto st = chunk_dec.feed(rem, decoded, chunk_cap);
		rem.clear();
		if (st == http::IncrementalChunkDecoder::Status::Error) {
			::close(fd);
			std::fprintf(stderr, "cinder transcribe: %s\n",
			             chunk_dec.overflowed() ? "response body exceeds 64 MiB limit"
			                                    : "malformed chunked response");
			return 1;
		}
		chunk_eof = chunk_dec.finished();
		consume_bytes(decoded);
	} else {
		if (has_content_length && rem.size() > content_length)
			rem.resize(content_length);
		received_body_bytes = rem.size();
		consume_bytes(rem);
	}

	char buf[16384];
	bool io_error = false;
	std::string io_err_msg;
	auto need_more_body = [&]() -> bool {
		if (sse_saw_error || body_err)
			return false;
		if (is_chunked)
			return !chunk_eof;
		if (has_content_length)
			return received_body_bytes < content_length;
		return true;
	};
	while (need_more_body()) {
		const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			io_error = true;
			io_err_msg = std::strerror(errno);
			break;
		}
		if (r == 0)
			break;
		if (is_chunked) {
			std::string decoded;
			const auto st = chunk_dec.feed(
				std::string_view(buf, static_cast<size_t>(r)), decoded, chunk_cap);
			if (st == http::IncrementalChunkDecoder::Status::Error) {
				::close(fd);
				std::fprintf(stderr, "cinder transcribe: %s\n",
				             chunk_dec.overflowed()
				                     ? "response body exceeds 64 MiB limit"
				                     : "malformed chunked response");
				return 1;
			}
			chunk_eof = chunk_dec.finished();
			consume_bytes(decoded);
		} else {
			size_t take = static_cast<size_t>(r);
			if (has_content_length)
				take = std::min(take, content_length - received_body_bytes);
			received_body_bytes += take;
			std::string piece(buf, take);
			consume_bytes(piece);
		}
	}
	::close(fd);

	if (sse_ok_mode && !sse_saw_error && !body_err && !io_error)
		sse.flush(on_sse_event);

	if (sse_saw_error) {
		std::fprintf(stderr, "cinder transcribe: stream error: %s\n",
		             sse_error_msg.c_str());
		return 1;
	}
	if (body_err) {
		std::fprintf(stderr, "cinder transcribe: %s\n", body_err_msg.c_str());
		return 1;
	}
	if (io_error) {
		std::fprintf(stderr, "cinder transcribe: read error: %s\n", io_err_msg.c_str());
		return 1;
	}
	if (http_status < 200 || http_status >= 300) {
		std::fprintf(stderr, "cinder transcribe: server returned HTTP %d: %s\n",
		             http_status, full_body.c_str());
		return 1;
	}
	if (is_chunked && !chunk_eof) {
		std::fprintf(stderr, "cinder transcribe: truncated chunked response\n");
		return 1;
	}
	if (!is_chunked && has_content_length && received_body_bytes < content_length) {
		std::fprintf(stderr,
		             "cinder transcribe: truncated HTTP response (%zu of %zu bytes)\n",
		             received_body_bytes, content_length);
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
