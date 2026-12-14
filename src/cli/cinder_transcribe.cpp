/*
 * Cinder CLI: src/cli/cinder_transcribe.cpp
 *
 * Implements `cinder transcribe <audio-file>` for both remote OpenAI-compatible
 * HTTP servers (`--server`) and local Whisper checkpoints (`--model`, delegating
 * to `cinder-infer --audio`).
 */
#include "cli/cinder_transcribe.h"

#include "cli/cinder_models.h"
#include "json.h"

#include <cctype>
#include <cerrno>
#include <cmath>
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
		"Transcribe or translate speech via a Whisper checkpoint (local or remote "
		"server).\n"
		"\n"
		"Target (choose one):\n"
		"  --model <path|ref>        Local Whisper checkpoint path or HF/cache model ref\n"
		"  --server <url>            Remote Cinder / OpenAI server URL (e.g. "
		"http://127.0.0.1:18080)\n"
		"  --api-key <key>           Optional Bearer token for --server (or "
		"$CINDER_API_KEY)\n"
		"\n"
		"Options:\n"
		"  --language <code>         ISO-639-1 code or language name (default: "
		"auto-detect)\n"
		"  --translate               Translate speech to English (/v1/audio/translations)\n"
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

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

bool send_all_fd(int fd, const void *buf, size_t len)
{
	const char *p = static_cast<const char *>(buf);
	size_t n = 0u;
	while (n < len) {
		const ssize_t w = ::send(fd, p + n, len - n, 0);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (w == 0)
			return false;
		n += static_cast<size_t>(w);
	}
	return true;
}

struct ParsedHttpUrl {
	std::string host;
	std::string port = "80";
	std::string base_path;
};

bool parse_http_url(std::string_view url, ParsedHttpUrl &out, std::string &err)
{
	if (url.rfind("http://", 0u) != 0u) {
		err = "only http:// server URLs are supported (got '" + std::string(url) + "')";
		return false;
	}
	std::string_view rest = url.substr(7u);
	std::string_view authority = rest;
	const size_t slash = rest.find('/');
	if (slash != std::string_view::npos) {
		authority = rest.substr(0u, slash);
		out.base_path = std::string(rest.substr(slash));
		while (!out.base_path.empty() && out.base_path.back() == '/')
			out.base_path.pop_back();
	}
	if (authority.empty()) {
		err = "empty host in server URL";
		return false;
	}
	if (authority.front() == '[') {
		const size_t close = authority.find(']');
		if (close == std::string_view::npos) {
			err = "malformed IPv6 host in server URL";
			return false;
		}
		out.host = std::string(authority.substr(1u, close - 1u));
		if (close + 1u < authority.size()) {
			if (authority[close + 1u] != ':') {
				err = "malformed port in server URL";
				return false;
			}
			out.port = std::string(authority.substr(close + 2u));
		}
	} else {
		const size_t colon = authority.rfind(':');
		if (colon != std::string_view::npos) {
			out.host = std::string(authority.substr(0u, colon));
			out.port = std::string(authority.substr(colon + 1u));
		} else {
			out.host = std::string(authority);
		}
	}
	if (out.host.empty() || out.port.empty()) {
		err = "missing host or port in server URL";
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
	struct stat st{};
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

bool decode_chunked_stream(std::string &pending, std::string &decoded_out, bool &eof_out)
{
	eof_out = false;
	for (;;) {
		const size_t crlf = pending.find("\r\n");
		if (crlf == std::string::npos)
			return true;
		std::string size_str = pending.substr(0u, crlf);
		if (const size_t semi = size_str.find(';'); semi != std::string::npos)
			size_str.resize(semi);
		char *endp = nullptr;
		errno = 0;
		const unsigned long sz = std::strtoul(size_str.c_str(), &endp, 16);
		if (size_str.empty() || errno != 0 || !endp || *endp != '\0')
			return false;
		if (sz == 0ul) {
			if (pending.size() < crlf + 4u)
				return true;
			pending.erase(0u, crlf + 4u);
			eof_out = true;
			return true;
		}
		const size_t need = crlf + 2u + static_cast<size_t>(sz) + 2u;
		if (pending.size() < need)
			return true;
		decoded_out.append(pending.data() + crlf + 2u, static_cast<size_t>(sz));
		pending.erase(0u, need);
	}
}

void process_sse_buffer(std::string &sse_buf, std::ostream &out)
{
	for (;;) {
		size_t sep = sse_buf.find("\n\n");
		size_t adv = 2u;
		if (const size_t cr = sse_buf.find("\r\n\r\n");
		    cr != std::string::npos && (sep == std::string::npos || cr < sep)) {
			sep = cr;
			adv = 4u;
		}
		if (sep == std::string::npos)
			break;
		const std::string block = sse_buf.substr(0u, sep);
		sse_buf.erase(0u, sep + adv);

		std::istringstream iss(block);
		std::string line;
		std::string data;
		while (std::getline(iss, line)) {
			if (!line.empty() && line.back() == '\r')
				line.pop_back();
			if (line.rfind("data:", 0u) == 0u) {
				std::string_view v(line.data() + 5u, line.size() - 5u);
				while (!v.empty() && v.front() == ' ')
					v.remove_prefix(1u);
				if (!data.empty())
					data.push_back('\n');
				data.append(v.data(), v.size());
			}
		}
		if (data.empty() || data == "[DONE]")
			continue;
		JsonValue j;
		if (json_parse(data, j) == 0 && j.is_object()) {
			const JsonValue *tp = j.find("type");
			const JsonValue *dl = j.find("delta");
			if (tp && tp->is_string() && tp->as_string() == "transcript.text.delta" &&
			    dl && dl->is_string()) {
				out << dl->as_string();
				out.flush();
			}
		}
	}
}

int run_remote_transcribe(const TranscribeCliOptions &opts)
{
	ParsedHttpUrl u{};
	std::string err;
	if (!parse_http_url(opts.server_url, u, err)) {
		std::fprintf(stderr, "cinder transcribe: %s\n", err.c_str());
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

	struct addrinfo hints{};
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	struct addrinfo *res = nullptr;
	const int grc = ::getaddrinfo(u.host.c_str(), u.port.c_str(), &hints, &res);
	if (grc != 0 || !res) {
		std::fprintf(stderr, "cinder transcribe: failed to resolve %s:%s (%s)\n",
		             u.host.c_str(), u.port.c_str(), ::gai_strerror(grc));
		return 1;
	}
	int fd = -1;
	for (struct addrinfo *p = res; p; p = p->ai_next) {
		fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
		if (fd < 0)
			continue;
		if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0)
			break;
		::close(fd);
		fd = -1;
	}
	::freeaddrinfo(res);
	if (fd < 0) {
		std::fprintf(stderr, "cinder transcribe: failed to connect to %s:%s\n",
		             u.host.c_str(), u.port.c_str());
		return 1;
	}
	struct timeval tv{};
	tv.tv_sec = 600;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	const std::string endpoint = u.base_path + (opts.translate ? "/v1/audio/translations"
	                                                           : "/v1/audio/transcriptions");
	std::ostringstream req;
	req << "POST " << endpoint << " HTTP/1.1\r\n"
	    << "Host: " << u.host << ":" << u.port << "\r\n"
	    << "Content-Type: " << content_type << "\r\n"
	    << "Content-Length: " << body.size() << "\r\n";
	std::string api_key = opts.api_key;
	if (api_key.empty()) {
		if (const char *env = std::getenv("CINDER_API_KEY"); env && env[0] != '\0')
			api_key = env;
	}
	if (!api_key.empty())
		req << "Authorization: Bearer " << api_key << "\r\n";
	req << "Connection: close\r\n\r\n";
	const std::string req_hdr = req.str();
	if (!send_all_fd(fd, req_hdr.data(), req_hdr.size()) ||
	    !send_all_fd(fd, body.data(), body.size())) {
		::close(fd);
		std::fprintf(stderr, "cinder transcribe: failed sending HTTP request\n");
		return 1;
	}

	/* Read HTTP response headers */
	std::string raw;
	size_t hdr_end = std::string::npos;
	char buf[16384];
	while (hdr_end == std::string::npos) {
		const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			std::fprintf(stderr, "cinder transcribe: read error: %s\n",
			             std::strerror(errno));
			return 1;
		}
		if (r == 0)
			break;
		raw.append(buf, static_cast<size_t>(r));
		hdr_end = raw.find("\r\n\r\n");
		if (raw.size() > 65536u && hdr_end == std::string::npos) {
			::close(fd);
			std::fprintf(stderr, "cinder transcribe: response headers too large\n");
			return 1;
		}
	}
	if (hdr_end == std::string::npos) {
		::close(fd);
		std::fprintf(stderr, "cinder transcribe: incomplete HTTP response\n");
		return 1;
	}

	const std::string hdr_block = raw.substr(0u, hdr_end);
	std::string rem = raw.substr(hdr_end + 4u);

	int http_status = 0;
	bool is_chunked = false;
	bool is_sse = false;
	{
		std::istringstream hss(hdr_block);
		std::string line;
		if (std::getline(hss, line)) {
			const size_t sp = line.find(' ');
			if (sp != std::string::npos)
				http_status = std::atoi(line.c_str() + sp + 1u);
		}
		while (std::getline(hss, line)) {
			if (!line.empty() && line.back() == '\r')
				line.pop_back();
			const size_t col = line.find(':');
			if (col == std::string::npos)
				continue;
			const std::string k = lower_ascii(line.substr(0u, col));
			const std::string v = lower_ascii(line.substr(col + 1u));
			if (k == "transfer-encoding" && v.find("chunked") != std::string::npos)
				is_chunked = true;
			if (k == "content-type" && v.find("text/event-stream") != std::string::npos)
				is_sse = true;
		}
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
	std::string sse_buf;
	auto consume_bytes = [&](std::string &chunk) {
		if (http_status >= 200 && http_status < 300 && is_sse) {
			sse_buf.append(chunk);
			process_sse_buffer(sse_buf, *out_stream);
		} else {
			full_body.append(chunk);
		}
		chunk.clear();
	};

	bool chunk_eof = false;
	if (is_chunked) {
		std::string decoded;
		if (!decode_chunked_stream(rem, decoded, chunk_eof)) {
			::close(fd);
			std::fprintf(stderr, "cinder transcribe: malformed chunked response\n");
			return 1;
		}
		consume_bytes(decoded);
	} else {
		consume_bytes(rem);
	}

	while (!chunk_eof) {
		const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (r == 0)
			break;
		if (is_chunked) {
			rem.append(buf, static_cast<size_t>(r));
			std::string decoded;
			if (!decode_chunked_stream(rem, decoded, chunk_eof)) {
				::close(fd);
				std::fprintf(stderr,
				             "cinder transcribe: malformed chunked response\n");
				return 1;
			}
			consume_bytes(decoded);
		} else {
			std::string piece(buf, static_cast<size_t>(r));
			consume_bytes(piece);
		}
	}
	::close(fd);

	if (http_status < 200 || http_status >= 300) {
		std::fprintf(stderr, "cinder transcribe: server returned HTTP %d: %s\n",
		             http_status, full_body.c_str());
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
			out.server_url = v;
		} else if (a == "--api-key" || split_eq("--api-key", v)) {
			if (!need_val("--api-key", v))
				return -EINVAL;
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
	std::string boundary = "----CinderTranscribeBoundary7e9a3c1f";
	for (uint32_t salt = 0u; audio_bytes.find(boundary) != std::string::npos && salt < 1024u;
	     ++salt) {
		boundary = "----CinderTranscribeBoundary7e9a3c1f_" + std::to_string(salt);
	}
	if (audio_bytes.find(boundary) != std::string::npos) {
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

	const std::string safe_name = sanitize_filename(filename);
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
	const bool allow_pull =
		!opts.no_pull && !(std::getenv("CINDER_NO_AUTO_PULL") &&
		                   std::strcmp(std::getenv("CINDER_NO_AUTO_PULL"), "1") == 0);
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
