/*
 * Cinder CLI: src/cli/cinder_speak.cpp
 *
 * Implements `cinder speak` for both remote OpenAI-compatible HTTP servers
 * (`--server`) and local TTS checkpoints (Qwen3-TTS, Orpheus-3B, Kokoro-82M via
 * `--model`, delegating to `cinder-infer --tts`).
 */
#include "cli/cinder_speak.h"

#include "cli/cinder_models.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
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

constexpr size_t kMaxChunkBytes = 64u * 1024u * 1024u;
constexpr size_t kMaxAudioResponseBytes = 256u * 1024u * 1024u;
constexpr size_t kMaxErrorBodyBytes = 1024u * 1024u;
constexpr size_t kMaxChunkLineBytes = 4096u;
constexpr size_t kMaxTrailerBytes = 64u * 1024u;
constexpr size_t kMaxTextInputBytes = static_cast<size_t>(kMaxMaxTtsChars) * 4u + 65536u;

void print_speak_usage()
{
	std::printf(
		"Usage: cinder speak [TEXT | --input-file PATH|-] [options]\n"
		"\n"
		"Synthesize speech via Qwen3-TTS, Orpheus-3B, or Kokoro-82M (local or remote).\n"
		"\n"
		"Input (choose one):\n"
		"  <text>                    Text to synthesize\n"
		"  --input-file <path|->     Read input text from a file or stdin ('-')\n"
		"\n"
		"Target (choose one):\n"
		"  --model <path|ref>        Local TTS checkpoint path or HF/cache model ref\n"
		"  --snac-model <path|ref>   SNAC 24 kHz vocoder path for local Orpheus-3B\n"
		"  --tts-arch <arch>         TTS architecture override: auto | qwen3 | orpheus | "
		"kokoro\n"
		"  --server <url>            Remote Cinder / OpenAI server URL (e.g. "
		"http://127.0.0.1:18080)\n"
		"  --api-key <key>           Optional Bearer token for --server (or "
		"$CINDER_API_KEY)\n"
		"\n"
		"Options:\n"
		"  --voice <name>            Speaker name or OpenAI voice alias (default: alloy)\n"
		"  --instructions <text>     Style / prosody instructions (VoiceDesign / "
		"CustomVoice)\n"
		"  --ref-audio <path>        Reference audio file for Base voice cloning\n"
		"  --ref-text <text>         Transcript of --ref-audio for Base ICL cloning\n"
		"  --x-vector-only           Use speaker embedding only (skip ICL codec prompt)\n"
		"  --language <lang>         Language code or name (default: auto)\n"
		"  --format <fmt>            wav | pcm | flac | aac (default: wav)\n"
		"  --speed <float>           Speech speed multiplier in [0.25, 4.0] (default: "
		"1.0)\n"
		"  --stream                  Stream chunked audio over HTTP (--server with "
		"wav/pcm)\n"
		"  --seed <u64>              Deterministic sampling seed\n"
		"  -o, --output <path>       Write audio bytes to a file\n"
		"  --stdout                  Write binary audio bytes to stdout (required on a "
		"TTY)\n"
		"  --mode <mode>             Local backend: auto | single-metal | single-hip | "
		"single-cpu\n"
		"  --max-tts-chars <N>       Max input characters in [%u, %u] (default: %u)\n"
		"  --max-tts-seconds <N>     Max output audio seconds in [%u, %u] (default: %u)\n"
		"  --no-pull                 Disable auto-pulling uncached HF refs\n"
		"  -h, --help                Show this help text\n",
		kMinMaxTtsChars, kMaxMaxTtsChars, kDefaultMaxTtsChars, kMinMaxTtsSec, kMaxMaxTtsSec,
		kDefaultMaxTtsSec);
}

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

std::string trim_ascii_ws(std::string_view s)
{
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' ||
	                   s[hi - 1u] == '\n'))
		--hi;
	return std::string(s.substr(lo, hi - lo));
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

bool parse_strict_hex_u64(std::string_view s, uint64_t &out)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		uint64_t d = 0u;
		if (c >= '0' && c <= '9')
			d = static_cast<uint64_t>(c - '0');
		else if (c >= 'a' && c <= 'f')
			d = static_cast<uint64_t>(10 + (c - 'a'));
		else if (c >= 'A' && c <= 'F')
			d = static_cast<uint64_t>(10 + (c - 'A'));
		else
			return false;
		if (v > (UINT64_MAX - d) / 16u)
			return false;
		v = v * 16u + d;
	}
	out = v;
	return true;
}

bool parse_strict_dec_u64(std::string_view s, uint64_t &out)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		if (c < '0' || c > '9')
			return false;
		const uint64_t d = static_cast<uint64_t>(c - '0');
		if (v > (UINT64_MAX - d) / 10u)
			return false;
		v = v * 10u + d;
	}
	out = v;
	return true;
}

bool send_all_fd(int fd, const void *buf, size_t len, int &out_errno)
{
	out_errno = 0;
	const char *p = static_cast<const char *>(buf);
	size_t n = 0u;
	while (n < len) {
		const ssize_t w = ::send(fd, p + n, len - n, 0);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			out_errno = errno;
			return false;
		}
		if (w == 0) {
			out_errno = ECONNRESET;
			return false;
		}
		n += static_cast<size_t>(w);
	}
	return true;
}

bool write_all_fd(int fd, const void *buf, size_t len, int &out_errno)
{
	out_errno = 0;
	const char *p = static_cast<const char *>(buf);
	size_t n = 0u;
	while (n < len) {
		const ssize_t w = ::write(fd, p + n, len - n);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			out_errno = errno;
			return false;
		}
		if (w == 0) {
			out_errno = EIO;
			return false;
		}
		n += static_cast<size_t>(w);
	}
	return true;
}

struct ParsedHttpUrl {
	std::string host;
	std::string port = "80";
	std::string host_header;
	std::string base_path;
	bool is_ipv6 = false;
};

bool parse_http_url(std::string_view url, ParsedHttpUrl &out, std::string &err)
{
	out = ParsedHttpUrl();
	if (has_unsafe_header_bytes(url)) {
		err = "server URL contains invalid control or whitespace character";
		return false;
	}
	if (url.find('?') != std::string_view::npos || url.find('#') != std::string_view::npos) {
		err = "server URL must not contain query or fragment components";
		return false;
	}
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
	bool explicit_port = false;
	if (authority.front() == '[') {
		const size_t close = authority.find(']');
		if (close == std::string_view::npos || close == 1u) {
			err = "malformed IPv6 host in server URL";
			return false;
		}
		out.host = std::string(authority.substr(1u, close - 1u));
		if (out.host.find('[') != std::string::npos ||
		    out.host.find(']') != std::string::npos) {
			err = "malformed IPv6 host in server URL";
			return false;
		}
		out.is_ipv6 = true;
		if (close + 1u < authority.size()) {
			if (authority[close + 1u] != ':') {
				err = "malformed port in server URL";
				return false;
			}
			out.port = std::string(authority.substr(close + 2u));
			explicit_port = true;
		}
	} else {
		const size_t colon = authority.rfind(':');
		if (colon != std::string_view::npos) {
			if (authority.find(':') != colon) {
				err = "IPv6 host in server URL must be enclosed in brackets";
				return false;
			}
			out.host = std::string(authority.substr(0u, colon));
			out.port = std::string(authority.substr(colon + 1u));
			explicit_port = true;
		} else {
			out.host = std::string(authority);
		}
		if (out.host.find('[') != std::string::npos ||
		    out.host.find(']') != std::string::npos) {
			err = "malformed host in server URL";
			return false;
		}
	}
	if (out.host.empty()) {
		err = "missing host in server URL";
		return false;
	}
	uint64_t port_num = 0u;
	if (!parse_strict_dec_u64(out.port, port_num) || port_num == 0u || port_num > 65535u) {
		err = "invalid port in server URL (expected 1..65535)";
		return false;
	}
	if (out.is_ipv6) {
		out.host_header =
			explicit_port ? ("[" + out.host + "]:" + out.port) : ("[" + out.host + "]");
	} else {
		out.host_header = explicit_port ? (out.host + ":" + out.port) : out.host;
	}
	return true;
}

int read_fd_bounded(int fd, size_t max_bytes, const std::string &label, std::string &out,
                    std::string &err)
{
	out.clear();
	char buf[16384];
	for (;;) {
		const ssize_t r = ::read(fd, buf, sizeof(buf));
		if (r < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			err = "failed reading " + label + ": " + std::strerror(e);
			return -e;
		}
		if (r == 0)
			break;
		if (out.size() + static_cast<size_t>(r) > max_bytes) {
			err = label + " exceeds maximum input size (" + std::to_string(max_bytes) +
			      " bytes)";
			return -EFBIG;
		}
		out.append(buf, static_cast<size_t>(r));
	}
	if (out.empty()) {
		err = label + " is empty";
		return -EINVAL;
	}
	return 0;
}

int read_input_text(const SpeakCliOptions &opts, std::string &out_text, std::string &err)
{
	if (!opts.text.empty()) {
		out_text = opts.text;
		return 0;
	}
	if (opts.input_file == "-")
		return read_fd_bounded(STDIN_FILENO, kMaxTextInputBytes, "stdin", out_text, err);

	const int fd = ::open(opts.input_file.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0) {
		const int e = errno;
		err = "failed to open '" + opts.input_file + "': " + std::strerror(e);
		return -e;
	}
	struct stat st;
	std::memset(&st, 0, sizeof(st));
	if (::fstat(fd, &st) != 0) {
		const int e = errno;
		::close(fd);
		err = "failed to stat '" + opts.input_file + "': " + std::strerror(e);
		return -e;
	}
	if (S_ISDIR(st.st_mode)) {
		::close(fd);
		err = "input path is a directory: " + opts.input_file;
		return -EISDIR;
	}
	if (!S_ISREG(st.st_mode)) {
		::close(fd);
		err = "input path is not a regular file: " + opts.input_file;
		return -EINVAL;
	}
	if (st.st_size <= 0) {
		::close(fd);
		err = "input file is empty: " + opts.input_file;
		return -EINVAL;
	}
	if (static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(kMaxTextInputBytes)) {
		::close(fd);
		err = "input file exceeds maximum input size (" +
		      std::to_string(kMaxTextInputBytes) + " bytes)";
		return -EFBIG;
	}
	const int rc =
		read_fd_bounded(fd, kMaxTextInputBytes, "'" + opts.input_file + "'", out_text, err);
	::close(fd);
	return rc;
}

bool decode_chunked_stream(std::string &pending, std::string &decoded_out, bool &eof_out)
{
	eof_out = false;
	for (;;) {
		const size_t crlf = pending.find("\r\n");
		if (crlf == std::string::npos) {
			if (pending.find('\n') != std::string::npos)
				return false;
			return pending.size() <= kMaxChunkLineBytes;
		}
		if (crlf > kMaxChunkLineBytes)
			return false;
		const size_t bare_nl = pending.find('\n');
		if (bare_nl != std::string::npos && bare_nl < crlf)
			return false;
		std::string_view size_sv(pending.data(), crlf);
		if (const size_t semi = size_sv.find(';'); semi != std::string_view::npos) {
			size_sv = size_sv.substr(0u, semi);
			while (!size_sv.empty() &&
			       (size_sv.back() == ' ' || size_sv.back() == '\t'))
				size_sv.remove_suffix(1u);
		}
		uint64_t sz64 = 0u;
		if (!parse_strict_hex_u64(size_sv, sz64))
			return false;
		if (sz64 > kMaxChunkBytes)
			return false;
		const size_t sz = static_cast<size_t>(sz64);
		const size_t data_start = crlf + 2u;
		if (sz == 0u) {
			size_t pos = data_start;
			for (;;) {
				if (pending.size() - pos < 2u)
					return true;
				if (pending[pos] == '\r' && pending[pos + 1u] == '\n') {
					pending.erase(0u, pos + 2u);
					eof_out = true;
					return true;
				}
				const size_t t_end = pending.find("\r\n", pos);
				if (t_end == std::string::npos) {
					if (pending.find('\n', pos) != std::string::npos)
						return false;
					return (pending.size() - data_start) <= kMaxTrailerBytes;
				}
				if ((t_end - data_start) > kMaxTrailerBytes)
					return false;
				const size_t t_nl = pending.find('\n', pos);
				if (t_nl != std::string::npos && t_nl < t_end)
					return false;
				const std::string_view tline(pending.data() + pos, t_end - pos);
				if (tline.empty() || tline.find(':') == std::string_view::npos)
					return false;
				pos = t_end + 2u;
			}
		}
		if (pending.size() - data_start < sz + 2u)
			return true;
		if (pending[data_start + sz] != '\r' || pending[data_start + sz + 1u] != '\n')
			return false;
		decoded_out.append(pending.data() + data_start, sz);
		pending.erase(0u, data_start + sz + 2u);
	}
}

void export_engine_env(const InstallPaths &paths)
{
	if (const char *env = std::getenv("CINDER_HIP_LIB"); !env || env[0] == '\0') {
		const std::string hip = find_hip_library(paths);
		if (!hip.empty())
			::setenv("CINDER_HIP_LIB", hip.c_str(), 1);
	}
	if (const char *env = std::getenv("CINDER_HSACO"); !env || env[0] == '\0') {
		const std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			::setenv("CINDER_HSACO", hsaco.c_str(), 1);
	}
	if (const char *env = std::getenv("MACRDNA_SOCKET"); !env || env[0] == '\0') {
		const std::string sock = default_socket_path();
		::setenv("MACRDNA_SOCKET", sock.c_str(), 1);
	}
}

int run_remote_speak(const SpeakCliOptions &opts)
{
	ParsedHttpUrl u;
	std::string err;
	if (!parse_http_url(opts.server_url, u, err)) {
		std::fprintf(stderr, "cinder speak: %s\n", err.c_str());
		return 2;
	}
	std::string api_key = opts.api_key;
	if (api_key.empty()) {
		if (const char *env = std::getenv("CINDER_API_KEY"); env && env[0] != '\0')
			api_key = env;
	}
	if (!api_key.empty() && has_unsafe_header_bytes(api_key)) {
		std::fprintf(stderr, "cinder speak: API key contains invalid control or whitespace "
		                     "character\n");
		return 2;
	}

	std::string text;
	if (read_input_text(opts, text, err) != 0) {
		std::fprintf(stderr, "cinder speak: %s\n", err.c_str());
		return 1;
	}

	std::string content_type = "application/json";
	std::string body;
	if (!opts.ref_audio_path.empty()) {
		const int rfd =
			::open(opts.ref_audio_path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
		if (rfd < 0) {
			std::fprintf(stderr, "cinder speak: failed to open --ref-audio '%s': %s\n",
			             opts.ref_audio_path.c_str(), std::strerror(errno));
			return 1;
		}
		struct stat rst;
		std::memset(&rst, 0, sizeof(rst));
		if (::fstat(rfd, &rst) != 0 || !S_ISREG(rst.st_mode)) {
			::close(rfd);
			std::fprintf(stderr,
			             "cinder speak: --ref-audio '%s' must be a regular file\n",
			             opts.ref_audio_path.c_str());
			return 2;
		}
		std::string ref_bytes;
		const int rrc = read_fd_bounded(rfd, kDefaultMaxRefAudioBytes, "--ref-audio",
		                                ref_bytes, err);
		::close(rfd);
		if (rrc != 0) {
			std::fprintf(stderr, "cinder speak: %s\n", err.c_str());
			return 1;
		}
		std::string fname = opts.ref_audio_path;
		if (const size_t sl = fname.find_last_of('/'); sl != std::string::npos)
			fname = fname.substr(sl + 1u);
		if (fname.empty())
			fname = "ref.wav";
		if (build_speech_multipart_request(opts, text, fname, ref_bytes, content_type, body,
		                                   &err) != 0) {
			std::fprintf(stderr, "cinder speak: %s\n", err.c_str());
			return 1;
		}
	} else {
		body = json_stringify(build_speech_request_json(opts, text));
	}

	struct addrinfo hints;
	std::memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	struct addrinfo *res = nullptr;
	const int grc = ::getaddrinfo(u.host.c_str(), u.port.c_str(), &hints, &res);
	if (grc != 0 || !res) {
		std::fprintf(stderr, "cinder speak: failed to resolve %s:%s (%s)\n", u.host.c_str(),
		             u.port.c_str(), ::gai_strerror(grc));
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
		std::fprintf(stderr, "cinder speak: failed to connect to %s:%s\n", u.host.c_str(),
		             u.port.c_str());
		return 1;
	}
	const int one = 1;
	(void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	struct timeval tv;
	std::memset(&tv, 0, sizeof(tv));
	tv.tv_sec = 600;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	const std::string endpoint = u.base_path + "/v1/audio/speech";
	std::ostringstream req;
	req << "POST " << endpoint << " HTTP/1.1\r\n"
	    << "Host: " << u.host_header << "\r\n"
	    << "Content-Type: " << content_type << "\r\n"
	    << "Content-Length: " << body.size() << "\r\n";
	if (!api_key.empty())
		req << "Authorization: Bearer " << api_key << "\r\n";
	req << "Connection: close\r\n\r\n";
	const std::string req_hdr = req.str();
	int send_errno = 0;
	const bool send_ok = send_all_fd(fd, req_hdr.data(), req_hdr.size(), send_errno) &&
	                     send_all_fd(fd, body.data(), body.size(), send_errno);
	if (!send_ok && send_errno != EPIPE && send_errno != ECONNRESET) {
		::close(fd);
		std::fprintf(stderr, "cinder speak: failed sending HTTP request: %s\n",
		             std::strerror(send_errno));
		return 1;
	}

	/* Read HTTP response headers (even after EPIPE/ECONNRESET, e.g., early 401/413). */
	std::string raw;
	size_t hdr_end = std::string::npos;
	char buf[16384];
	while (hdr_end == std::string::npos) {
		const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			std::fprintf(stderr, "cinder speak: read error: %s\n",
			             std::strerror(errno));
			return 1;
		}
		if (r == 0)
			break;
		raw.append(buf, static_cast<size_t>(r));
		hdr_end = raw.find("\r\n\r\n");
		if (raw.size() > 65536u && hdr_end == std::string::npos) {
			::close(fd);
			std::fprintf(stderr, "cinder speak: response headers too large\n");
			return 1;
		}
	}
	if (hdr_end == std::string::npos) {
		::close(fd);
		if (!send_ok) {
			std::fprintf(stderr, "cinder speak: failed sending HTTP request: %s\n",
			             std::strerror(send_errno));
		} else {
			std::fprintf(stderr, "cinder speak: incomplete HTTP response\n");
		}
		return 1;
	}

	const std::string hdr_block = raw.substr(0u, hdr_end);
	std::string rem = raw.substr(hdr_end + 4u);

	int http_status = 0;
	bool is_chunked = false;
	bool has_content_length = false;
	size_t content_length = 0u;
	{
		std::istringstream hss(hdr_block);
		std::string line;
		if (!std::getline(hss, line)) {
			::close(fd);
			std::fprintf(stderr, "cinder speak: empty HTTP response\n");
			return 1;
		}
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		const size_t sp = line.find(' ');
		if (sp == std::string::npos || line.rfind("HTTP/", 0u) != 0u) {
			::close(fd);
			std::fprintf(stderr, "cinder speak: malformed HTTP status line\n");
			return 1;
		}
		size_t code_lo = sp + 1u;
		while (code_lo < line.size() && line[code_lo] == ' ')
			++code_lo;
		size_t code_hi = code_lo;
		while (code_hi < line.size() &&
		       std::isdigit(static_cast<unsigned char>(line[code_hi])))
			++code_hi;
		uint64_t code_u64 = 0u;
		if (!parse_strict_dec_u64(
			    std::string_view(line.data() + code_lo, code_hi - code_lo), code_u64) ||
		    code_u64 < 100u || code_u64 > 599u) {
			::close(fd);
			std::fprintf(stderr, "cinder speak: invalid HTTP status code\n");
			return 1;
		}
		http_status = static_cast<int>(code_u64);
		while (std::getline(hss, line)) {
			if (!line.empty() && line.back() == '\r')
				line.pop_back();
			const size_t col = line.find(':');
			if (col == std::string::npos)
				continue;
			const std::string k = lower_ascii(trim_ascii_ws(line.substr(0u, col)));
			const std::string v_raw = trim_ascii_ws(line.substr(col + 1u));
			const std::string v = lower_ascii(v_raw);
			if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
				is_chunked = true;
			} else if (k == "content-length") {
				uint64_t cl64 = 0u;
				if (!parse_strict_dec_u64(v_raw, cl64) ||
				    cl64 > static_cast<uint64_t>(SIZE_MAX)) {
					::close(fd);
					std::fprintf(
						stderr,
						"cinder speak: invalid Content-Length header\n");
					return 1;
				}
				if (has_content_length &&
				    static_cast<size_t>(cl64) != content_length) {
					::close(fd);
					std::fprintf(stderr, "cinder speak: conflicting "
					                     "Content-Length headers\n");
					return 1;
				}
				has_content_length = true;
				content_length = static_cast<size_t>(cl64);
			}
		}
	}
	if (is_chunked && has_content_length) {
		::close(fd);
		std::fprintf(stderr,
		             "cinder speak: conflicting Transfer-Encoding and Content-Length "
		             "headers\n");
		return 1;
	}

	const bool is_ok_status = (http_status >= 200 && http_status < 300);
	const size_t max_body_bytes = is_ok_status ? kMaxAudioResponseBytes : kMaxErrorBodyBytes;
	if (!is_chunked && has_content_length && content_length > max_body_bytes) {
		::close(fd);
		std::fprintf(stderr,
		             "cinder speak: response Content-Length exceeds %zu byte limit\n",
		             max_body_bytes);
		return 1;
	}

	/* Non-2xx: drain error JSON/text without creating output file. */
	if (!is_ok_status) {
		std::string err_body;
		bool chunk_eof = false;
		size_t seen = 0u;
		auto append_err = [&](const char *data, size_t n) -> bool {
			if (err_body.size() + n > kMaxErrorBodyBytes)
				return false;
			err_body.append(data, n);
			return true;
		};
		bool ok = true;
		if (is_chunked) {
			std::string decoded;
			if (!decode_chunked_stream(rem, decoded, chunk_eof))
				ok = false;
			else if (!append_err(decoded.data(), decoded.size()))
				ok = false;
		} else {
			if (has_content_length && rem.size() > content_length)
				rem.resize(content_length);
			seen = rem.size();
			if (!append_err(rem.data(), rem.size()))
				ok = false;
		}
		while (ok && (is_chunked ? !chunk_eof
		                         : (has_content_length ? seen < content_length : true))) {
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
					ok = false;
					break;
				}
				if (!append_err(decoded.data(), decoded.size()))
					break;
			} else {
				size_t take = static_cast<size_t>(r);
				if (has_content_length)
					take = std::min(take, content_length - seen);
				seen += take;
				if (!append_err(buf, take))
					break;
			}
		}
		::close(fd);
		std::fprintf(stderr, "cinder speak: server returned HTTP %d: %s\n", http_status,
		             err_body.c_str());
		return 1;
	}

	int out_fd = STDOUT_FILENO;
	bool owns_out_fd = false;
	bool out_is_regular = false;
	if (!opts.output_path.empty()) {
		out_fd = ::open(opts.output_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
		                0644);
		if (out_fd < 0) {
			const int e = errno;
			::close(fd);
			std::fprintf(stderr, "cinder speak: cannot open output file '%s': %s\n",
			             opts.output_path.c_str(), std::strerror(e));
			return 1;
		}
		owns_out_fd = true;
		struct stat ost;
		std::memset(&ost, 0, sizeof(ost));
		if (::fstat(out_fd, &ost) == 0 && S_ISREG(ost.st_mode))
			out_is_regular = true;
	}

	auto cleanup_fail = [&](const char *msg) -> int {
		::close(fd);
		if (owns_out_fd) {
			::close(out_fd);
			if (out_is_regular)
				(void)::unlink(opts.output_path.c_str());
		}
		std::fprintf(stderr, "cinder speak: %s\n", msg);
		return 1;
	};

	size_t total_audio_bytes = 0u;
	auto emit_audio = [&](const char *data, size_t len, std::string &werr) -> bool {
		if (len == 0u)
			return true;
		if (total_audio_bytes + len > kMaxAudioResponseBytes) {
			werr = "audio response exceeds 256 MiB limit";
			return false;
		}
		int w_errno = 0;
		if (!write_all_fd(out_fd, data, len, w_errno)) {
			werr = std::string("failed writing output: ") + std::strerror(w_errno);
			return false;
		}
		total_audio_bytes += len;
		return true;
	};

	bool chunk_eof = false;
	size_t received_body_bytes = 0u;
	std::string write_err;
	if (is_chunked) {
		std::string decoded;
		if (!decode_chunked_stream(rem, decoded, chunk_eof))
			return cleanup_fail("malformed chunked response");
		if (!emit_audio(decoded.data(), decoded.size(), write_err))
			return cleanup_fail(write_err.c_str());
	} else {
		if (has_content_length && rem.size() > content_length)
			rem.resize(content_length);
		received_body_bytes = rem.size();
		if (!emit_audio(rem.data(), rem.size(), write_err))
			return cleanup_fail(write_err.c_str());
		rem.clear();
	}

	bool io_error = false;
	std::string io_err_msg;
	auto need_more_body = [&]() -> bool {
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
			rem.append(buf, static_cast<size_t>(r));
			std::string decoded;
			if (!decode_chunked_stream(rem, decoded, chunk_eof))
				return cleanup_fail("malformed chunked response");
			if (!emit_audio(decoded.data(), decoded.size(), write_err))
				return cleanup_fail(write_err.c_str());
		} else {
			size_t take = static_cast<size_t>(r);
			if (has_content_length)
				take = std::min(take, content_length - received_body_bytes);
			received_body_bytes += take;
			if (!emit_audio(buf, take, write_err))
				return cleanup_fail(write_err.c_str());
		}
	}
	::close(fd);

	if (io_error) {
		const std::string msg = "read error: " + io_err_msg;
		if (owns_out_fd) {
			::close(out_fd);
			if (out_is_regular)
				(void)::unlink(opts.output_path.c_str());
		}
		std::fprintf(stderr, "cinder speak: %s\n", msg.c_str());
		return 1;
	}
	if (is_chunked && !chunk_eof) {
		if (owns_out_fd) {
			::close(out_fd);
			if (out_is_regular)
				(void)::unlink(opts.output_path.c_str());
		}
		std::fprintf(stderr, "cinder speak: truncated chunked response\n");
		return 1;
	}
	if (!is_chunked && has_content_length && received_body_bytes < content_length) {
		if (owns_out_fd) {
			::close(out_fd);
			if (out_is_regular)
				(void)::unlink(opts.output_path.c_str());
		}
		std::fprintf(stderr, "cinder speak: truncated HTTP response (%zu of %zu bytes)\n",
		             received_body_bytes, content_length);
		return 1;
	}
	if (total_audio_bytes == 0u) {
		if (owns_out_fd) {
			::close(out_fd);
			if (out_is_regular)
				(void)::unlink(opts.output_path.c_str());
		}
		std::fprintf(stderr, "cinder speak: server returned empty audio response\n");
		return 1;
	}
	if (owns_out_fd && ::close(out_fd) != 0) {
		const int e = errno;
		if (out_is_regular)
			(void)::unlink(opts.output_path.c_str());
		std::fprintf(stderr, "cinder speak: failed closing output file '%s': %s\n",
		             opts.output_path.c_str(), std::strerror(e));
		return 1;
	}
	return 0;
}

} /* namespace */

int parse_speak_cli_args(const std::vector<std::string> &args, SpeakCliOptions &out,
                         std::string &err)
{
	out = SpeakCliOptions();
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
		} else if (a == "--stream") {
			out.stream = true;
		} else if (a == "--stdout") {
			out.to_stdout = true;
		} else if (a == "--no-pull") {
			out.no_pull = true;
		} else if (a == "--server" || split_eq("--server", v)) {
			if (!need_val("--server", v))
				return -EINVAL;
			ParsedHttpUrl tmp_u;
			if (!parse_http_url(v, tmp_u, err))
				return -EINVAL;
			out.server_url = v;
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
		} else if (a == "--snac-model" || split_eq("--snac-model", v)) {
			if (!need_val("--snac-model", v))
				return -EINVAL;
			out.snac_model = v;
		} else if (a == "--tts-arch" || split_eq("--tts-arch", v)) {
			if (!need_val("--tts-arch", v))
				return -EINVAL;
			TtsArchOverride parsed_arch = TtsArchOverride::Auto;
			if (!parse_tts_arch_override(v, parsed_arch)) {
				err = "--tts-arch must be auto, qwen3, orpheus, or kokoro";
				return -EINVAL;
			}
			out.tts_arch = tts_arch_override_name(parsed_arch);
		} else if (a == "--voice" || split_eq("--voice", v)) {
			if (!need_val("--voice", v))
				return -EINVAL;
			out.voice = v;
			out.voice_explicit = true;
		} else if (a == "--instructions" || split_eq("--instructions", v)) {
			if (!need_val("--instructions", v))
				return -EINVAL;
			out.instructions = v;
		} else if (a == "--ref-audio" || split_eq("--ref-audio", v)) {
			if (!need_val("--ref-audio", v))
				return -EINVAL;
			out.ref_audio_path = v;
		} else if (a == "--ref-text" || split_eq("--ref-text", v)) {
			if (!need_val("--ref-text", v))
				return -EINVAL;
			out.ref_text = v;
		} else if (a == "--x-vector-only") {
			out.x_vector_only = true;
		} else if (a == "--language" || split_eq("--language", v)) {
			if (!need_val("--language", v))
				return -EINVAL;
			out.language = v;
		} else if (a == "--format" || split_eq("--format", v)) {
			if (!need_val("--format", v))
				return -EINVAL;
			TtsAudioFormat fmt = TtsAudioFormat::Wav;
			if (!parse_tts_audio_format(v, fmt)) {
				err = "--format must be wav, pcm, flac, or aac";
				return -EINVAL;
			}
			out.format = tts_audio_format_name(fmt);
		} else if (a == "--speed" || split_eq("--speed", v)) {
			if (!need_val("--speed", v))
				return -EINVAL;
			char *endp = nullptr;
			errno = 0;
			const float sp = std::strtof(v.c_str(), &endp);
			if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(sp) ||
			    sp < kMinTtsSpeed || sp > kMaxTtsSpeed) {
				err = "--speed must be in [0.25, 4.0]";
				return -EINVAL;
			}
			out.speed = sp;
		} else if (a == "--seed" || split_eq("--seed", v)) {
			if (!need_val("--seed", v))
				return -EINVAL;
			uint64_t seed64 = 0u;
			if (!parse_strict_dec_u64(v, seed64)) {
				err = "--seed must be an unsigned 64-bit integer";
				return -EINVAL;
			}
			out.seed = seed64;
			out.has_seed = true;
		} else if (a == "--input-file" || split_eq("--input-file", v)) {
			if (!need_val("--input-file", v))
				return -EINVAL;
			if (!out.text.empty()) {
				err = "positional text and --input-file are mutually exclusive";
				return -EINVAL;
			}
			out.input_file = v;
		} else if (a == "--output" || a == "-o" || split_eq("--output", v)) {
			if (!need_val("--output", v))
				return -EINVAL;
			out.output_path = v;
		} else if (a == "--mode" || split_eq("--mode", v)) {
			if (!need_val("--mode", v))
				return -EINVAL;
			out.mode = v;
		} else if (a == "--max-tts-chars" || split_eq("--max-tts-chars", v)) {
			if (!need_val("--max-tts-chars", v))
				return -EINVAL;
			uint64_t mc = 0u;
			if (!parse_strict_dec_u64(v, mc) || mc < kMinMaxTtsChars ||
			    mc > kMaxMaxTtsChars) {
				err = "--max-tts-chars out of range [" +
				      std::to_string(kMinMaxTtsChars) + ", " +
				      std::to_string(kMaxMaxTtsChars) + "]";
				return -EINVAL;
			}
			out.max_tts_chars = static_cast<uint32_t>(mc);
		} else if (a == "--max-tts-seconds" || split_eq("--max-tts-seconds", v)) {
			if (!need_val("--max-tts-seconds", v))
				return -EINVAL;
			uint64_t ms = 0u;
			if (!parse_strict_dec_u64(v, ms) || ms < kMinMaxTtsSec ||
			    ms > kMaxMaxTtsSec) {
				err = "--max-tts-seconds out of range [" +
				      std::to_string(kMinMaxTtsSec) + ", " +
				      std::to_string(kMaxMaxTtsSec) + "]";
				return -EINVAL;
			}
			out.max_tts_seconds = static_cast<uint32_t>(ms);
		} else if (a == "-") {
			if (!out.text.empty()) {
				err = "positional text and '-' (stdin) are mutually exclusive";
				return -EINVAL;
			}
			if (!out.input_file.empty()) {
				err = "unexpected argument: -";
				return -EINVAL;
			}
			out.input_file = "-";
		} else if (!a.empty() && a[0] != '-') {
			if (!out.input_file.empty()) {
				err = "positional text and --input-file are mutually exclusive";
				return -EINVAL;
			}
			if (!out.text.empty()) {
				err = "unexpected argument: " + a;
				return -EINVAL;
			}
			out.text = a;
		} else {
			err = "unexpected argument: " + a;
			return -EINVAL;
		}
	}

	if (!out.output_path.empty() && out.to_stdout) {
		err = "cannot combine --output and --stdout";
		return -EINVAL;
	}
	if (out.text.empty() && out.input_file.empty()) {
		err = "missing input text (provide <text> or --input-file <path|->)";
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
		if (out.format != "wav" && out.format != "pcm") {
			err = "--stream is only supported with --format wav or pcm (got '" +
			      out.format + "')";
			return -EINVAL;
		}
	}
	return 0;
}

JsonValue build_speech_request_json(const SpeakCliOptions &opts, const std::string &text)
{
	JsonValue body = JsonValue::make_object();
	if (!opts.model.empty())
		body["model"] = opts.model;
	body["input"] = text;
	if (!opts.voice.empty())
		body["voice"] = opts.voice;
	body["response_format"] = opts.format;
	body["speed"] = static_cast<double>(opts.speed);
	if (!opts.instructions.empty())
		body["instructions"] = opts.instructions;
	if (!opts.language.empty() && opts.language != "auto")
		body["language"] = opts.language;
	if (opts.stream) {
		body["stream"] = true;
		body["stream_format"] = "audio";
	}
	if (opts.has_seed) {
		if (opts.seed <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
			body["seed"] = static_cast<int64_t>(opts.seed);
		else
			body["seed"] = static_cast<double>(opts.seed);
	}
	if (!opts.ref_text.empty())
		body["ref_text"] = opts.ref_text;
	if (opts.x_vector_only)
		body["x_vector_only"] = true;
	return body;
}

int build_speech_multipart_request(const SpeakCliOptions &opts, const std::string &text,
                                   const std::string &ref_filename,
                                   const std::string &ref_audio_bytes,
                                   std::string &out_content_type, std::string &out_body,
                                   std::string *err)
{
	if (ref_audio_bytes.empty()) {
		if (err)
			*err = "ref_audio payload is empty";
		return -EINVAL;
	}
	if (ref_audio_bytes.size() > kDefaultMaxRefAudioBytes) {
		if (err)
			*err = "ref_audio payload exceeds 16 MiB limit";
		return -EFBIG;
	}
	std::string safe_fname;
	for (char c : ref_filename) {
		const unsigned char uc = static_cast<unsigned char>(c);
		if (uc >= 0x20u && uc != 0x7fu && c != '"' && c != '\\' && c != '\r' && c != '\n')
			safe_fname.push_back(c);
	}
	if (safe_fname.empty())
		safe_fname = "ref.wav";

	std::string boundary = "----CinderSpeakBoundary7a9f2e1c";
	for (int attempt = 0; attempt < 32; ++attempt) {
		if (ref_audio_bytes.find(boundary) == std::string::npos &&
		    text.find(boundary) == std::string::npos &&
		    opts.ref_text.find(boundary) == std::string::npos)
			break;
		boundary += std::to_string(attempt);
	}
	out_content_type = "multipart/form-data; boundary=" + boundary;
	out_body.clear();
	auto add_field = [&](std::string_view k, std::string_view v) {
		out_body += "--" + boundary + "\r\n";
		out_body += "Content-Disposition: form-data; name=\"";
		out_body.append(k.data(), k.size());
		out_body += "\"\r\n\r\n";
		out_body.append(v.data(), v.size());
		out_body += "\r\n";
	};
	if (!opts.model.empty())
		add_field("model", opts.model);
	add_field("input", text);
	if (opts.voice_explicit && !opts.voice.empty())
		add_field("voice", opts.voice);
	add_field("response_format", opts.format);
	if (opts.speed != 1.0f) {
		char sbuf[32];
		std::snprintf(sbuf, sizeof(sbuf), "%.4g", static_cast<double>(opts.speed));
		add_field("speed", sbuf);
	}
	if (!opts.instructions.empty())
		add_field("instructions", opts.instructions);
	if (!opts.language.empty() && opts.language != "auto")
		add_field("language", opts.language);
	if (opts.stream) {
		add_field("stream", "true");
		add_field("stream_format", "audio");
	}
	if (opts.has_seed)
		add_field("seed", std::to_string(opts.seed));
	if (!opts.ref_text.empty())
		add_field("ref_text", opts.ref_text);
	if (opts.x_vector_only)
		add_field("x_vector_only", "true");

	out_body += "--" + boundary + "\r\n";
	out_body += "Content-Disposition: form-data; name=\"ref_audio\"; filename=\"" + safe_fname +
	            "\"\r\nContent-Type: application/octet-stream\r\n\r\n";
	out_body.append(ref_audio_bytes.data(), ref_audio_bytes.size());
	out_body += "\r\n--" + boundary + "--\r\n";
	return 0;
}

std::vector<std::string> build_speak_infer_args(const SpeakCliOptions &opts,
                                                const std::string &resolved_model,
                                                const std::string &resolved_snac_model,
                                                const std::string &stdin_text)
{
	std::vector<std::string> infer_args;
	infer_args.push_back("--model");
	infer_args.push_back(resolved_model);
	if (!resolved_snac_model.empty()) {
		infer_args.push_back("--snac-model");
		infer_args.push_back(resolved_snac_model);
	}
	if (!opts.tts_arch.empty()) {
		infer_args.push_back("--tts-arch");
		infer_args.push_back(opts.tts_arch);
	}
	if (!opts.text.empty()) {
		infer_args.push_back("--tts");
		infer_args.push_back(opts.text);
	} else if (opts.input_file == "-") {
		infer_args.push_back("--tts");
		infer_args.push_back(stdin_text);
	} else {
		infer_args.push_back("--tts-file");
		infer_args.push_back(opts.input_file);
	}
	if (opts.voice_explicit && !opts.voice.empty()) {
		infer_args.push_back("--voice");
		infer_args.push_back(opts.voice);
	} else if (opts.ref_audio_path.empty() && !opts.voice.empty()) {
		infer_args.push_back("--voice");
		infer_args.push_back(opts.voice);
	}
	if (!opts.instructions.empty()) {
		infer_args.push_back("--instructions");
		infer_args.push_back(opts.instructions);
	}
	if (!opts.ref_audio_path.empty()) {
		infer_args.push_back("--ref-audio");
		infer_args.push_back(opts.ref_audio_path);
	}
	if (!opts.ref_text.empty()) {
		infer_args.push_back("--ref-text");
		infer_args.push_back(opts.ref_text);
	}
	if (opts.x_vector_only)
		infer_args.push_back("--x-vector-only");
	if (!opts.language.empty()) {
		infer_args.push_back("--language");
		infer_args.push_back(opts.language);
	}
	infer_args.push_back("--tts-format");
	infer_args.push_back(opts.format);
	if (opts.speed != 1.0f) {
		char sbuf[32];
		std::snprintf(sbuf, sizeof(sbuf), "%.4g", static_cast<double>(opts.speed));
		infer_args.push_back("--speed");
		infer_args.push_back(sbuf);
	}
	if (!opts.output_path.empty()) {
		infer_args.push_back("--output");
		infer_args.push_back(opts.output_path);
	} else {
		infer_args.push_back("--stdout");
	}
	if (opts.has_seed) {
		infer_args.push_back("--seed");
		infer_args.push_back(std::to_string(opts.seed));
	}
	if (!opts.mode.empty()) {
		infer_args.push_back("--mode");
		infer_args.push_back(opts.mode);
	}
	infer_args.push_back("--max-tts-chars");
	infer_args.push_back(std::to_string(opts.max_tts_chars));
	infer_args.push_back("--max-tts-seconds");
	infer_args.push_back(std::to_string(opts.max_tts_seconds));
	return infer_args;
}

int cmd_speak(const InstallPaths &paths, const std::vector<std::string> &args)
{
	SpeakCliOptions opts;
	std::string err;
	if (parse_speak_cli_args(args, opts, err) != 0) {
		std::fprintf(stderr, "cinder speak: %s\n", err.c_str());
		print_speak_usage();
		return 2;
	}
	if (opts.show_help) {
		print_speak_usage();
		return 0;
	}
	if (opts.output_path.empty() && !opts.to_stdout && ::isatty(STDOUT_FILENO) == 1) {
		std::fprintf(stderr,
		             "cinder speak: refusing to write binary audio to a terminal; pass "
		             "--output <path> or --stdout\n");
		return 2;
	}
	if (!opts.server_url.empty())
		return run_remote_speak(opts);

	/* Local execution: delegate to cinder-infer so `build/cinder` remains zero-GPU. */
	std::string stdin_text;
	if (opts.text.empty() && opts.input_file == "-") {
		if (read_fd_bounded(STDIN_FILENO, kMaxTextInputBytes, "stdin", stdin_text, err) !=
		    0) {
			std::fprintf(stderr, "cinder speak: %s\n", err.c_str());
			return 1;
		}
		if (stdin_text.find('\0') != std::string::npos) {
			std::fprintf(stderr,
			             "cinder speak: stdin text must not contain NUL bytes\n");
			return 1;
		}
	}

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
			std::fprintf(stderr, "cinder speak: failed to pull '%s': %s\n",
			             opts.model.c_str(), perr.c_str());
			return 1;
		}
		resolved_model = opts.model;
	}

	std::string resolved_snac;
	if (!opts.snac_model.empty()) {
		bool snac_attempted = false;
		resolved_snac = resolve_or_pull_model_arg(paths, opts.snac_model, models_dir,
		                                          allow_pull, &snac_attempted, &perr);
		if (resolved_snac.empty()) {
			if (snac_attempted) {
				std::fprintf(stderr,
				             "cinder speak: failed to pull SNAC model '%s': %s\n",
				             opts.snac_model.c_str(), perr.c_str());
				return 1;
			}
			resolved_snac = opts.snac_model;
		}
	}

	const std::string bin_path = find_libexec_binary(paths, "cinder-infer");
	std::vector<std::string> infer_args =
		build_speak_infer_args(opts, resolved_model, resolved_snac, stdin_text);

	if (::access(bin_path.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "cinder speak: executable not found: %s\n", bin_path.c_str());
		return 127;
	}
	export_engine_env(paths);
	std::vector<char *> cargv;
	cargv.reserve(infer_args.size() + 2u);
	cargv.push_back(const_cast<char *>(bin_path.c_str()));
	for (const auto &a : infer_args)
		cargv.push_back(const_cast<char *>(a.c_str()));
	cargv.push_back(nullptr);
	::execv(bin_path.c_str(), cargv.data());
	std::fprintf(stderr, "cinder speak: exec %s failed: %s\n", bin_path.c_str(),
	             std::strerror(errno));
	return 127;
}

} /* namespace cinder::cli */
