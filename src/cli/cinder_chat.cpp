/*
 * Cinder CLI: src/cli/cinder_chat.cpp
 */

#include "cli/cinder_chat.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_http_client.h"
#include "cli/cinder_models.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/net_socket.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unistd.h>

namespace cinder::cli {
namespace {

volatile sig_atomic_t g_chat_cancel = 0;

void on_chat_sigint(int /*sig*/)
{
	g_chat_cancel = 1;
}

std::string resolve_chat_api_key(const std::string &explicit_key)
{
	if (!explicit_key.empty())
		return explicit_key;
	if (const char *env = std::getenv("CINDER_API_KEY"); env && env[0] != '\0')
		return std::string(env);
	return {};
}

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

std::string trim_ws(std::string_view s)
{
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' || s[hi - 1u] == '\n'))
		--hi;
	return std::string(s.substr(lo, hi - lo));
}

bool parse_u32_strict(const std::string &s, uint32_t &out)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}
	errno = 0;
	char *end = nullptr;
	unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0' || v > 0xfffffffful)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_float_strict(const std::string &s, float &out)
{
	if (s.empty())
		return false;
	errno = 0;
	char *end = nullptr;
	float v = std::strtof(s.c_str(), &end);
	if (errno != 0 || !end || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

bool valid_tool_name(const std::string &n)
{
	if (n.empty() || n.size() > 64u)
		return false;
	for (char c : n) {
		if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-')
			return false;
	}
	return true;
}

/* Resolve a "<path-or-inline-json>" flag value to JSON text: values starting with '{' or '['
 * are inline JSON, anything else is read as a file. */
int load_json_flag_text(const char *flag, const std::string &value, std::string &text, std::string &err)
{
	const std::string trimmed = trim_ws(value);
	if (trimmed.empty()) {
		err = std::string(flag) + " requires a file path or inline JSON";
		return -EINVAL;
	}
	if (trimmed[0] == '{' || trimmed[0] == '[') {
		text = trimmed;
		return 0;
	}
	std::ifstream ifs(value);
	if (!ifs.is_open()) {
		err = std::string(flag) + ": cannot read file '" + value + "'";
		return -EINVAL;
	}
	std::ostringstream oss;
	oss << ifs.rdbuf();
	text = trim_ws(oss.str());
	return 0;
}

int parse_json_schema_flag(const std::string &value, std::string &text, std::string &err)
{
	if (load_json_flag_text("--json-schema", value, text, err) != 0)
		return -EINVAL;
	JsonValue v;
	std::string perr;
	if (json_parse(text, v, &perr) != 0) {
		err = "--json-schema: invalid JSON" + (perr.empty() ? std::string() : (": " + perr));
		return -EINVAL;
	}
	if (!v.is_object()) {
		err = "--json-schema must be a JSON schema object";
		return -EINVAL;
	}
	return 0;
}

/* --tools: JSON array of OpenAI function tools; names are returned for --tool-choice checks. */
int parse_tools_flag(const std::string &path, std::string &text,
		     std::vector<std::string> &names, std::string &err)
{
	names.clear();
	if (path.empty()) {
		err = "--tools requires a file path";
		return -EINVAL;
	}
	std::ifstream ifs(path);
	if (!ifs.is_open()) {
		err = "--tools: cannot read file '" + path + "'";
		return -EINVAL;
	}
	std::ostringstream oss;
	oss << ifs.rdbuf();
	text = trim_ws(oss.str());

	JsonValue v;
	std::string perr;
	if (json_parse(text, v, &perr) != 0) {
		err = "--tools: invalid JSON" + (perr.empty() ? std::string() : (": " + perr));
		return -EINVAL;
	}
	if (!v.is_array() || v.as_array().empty() || v.as_array().size() > 128u) {
		err = "--tools must be a JSON array of 1..128 function tool definitions";
		return -EINVAL;
	}
	for (size_t i = 0u; i < v.as_array().size(); ++i) {
		const JsonValue &t = v.as_array()[i];
		const std::string where = "--tools[" + std::to_string(i) + "]";
		const JsonValue *type = t.is_object() ? t.find("type") : nullptr;
		const JsonValue *fn   = t.is_object() ? t.find("function") : nullptr;
		const JsonValue *name = (fn && fn->is_object()) ? fn->find("name") : nullptr;
		if (!type || !type->is_string() || type->as_string() != "function" ||
		    !name || !name->is_string() || !valid_tool_name(name->as_string())) {
			err = where + " must be {\"type\":\"function\",\"function\":{\"name\":...}} "
			      "with a name matching [a-zA-Z0-9_-]{1,64}";
			return -EINVAL;
		}
		for (const auto &seen : names) {
			if (seen == name->as_string()) {
				err = where + ": duplicate function name '" + seen + "'";
				return -EINVAL;
			}
		}
		names.push_back(name->as_string());
	}
	return 0;
}

std::string base64_encode_bytes(const unsigned char *p, size_t n)
{
	static const char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve((n + 2u) / 3u * 4u);
	size_t i = 0u;
	for (; i + 3u <= n; i += 3u) {
		const uint32_t v = (static_cast<uint32_t>(p[i]) << 16) | (static_cast<uint32_t>(p[i + 1u]) << 8) | p[i + 2u];
		out.push_back(kAlpha[(v >> 18) & 63u]);
		out.push_back(kAlpha[(v >> 12) & 63u]);
		out.push_back(kAlpha[(v >> 6) & 63u]);
		out.push_back(kAlpha[v & 63u]);
	}
	if (n - i == 1u) {
		const uint32_t v = static_cast<uint32_t>(p[i]) << 16;
		out.push_back(kAlpha[(v >> 18) & 63u]);
		out.push_back(kAlpha[(v >> 12) & 63u]);
		out += "==";
	} else if (n - i == 2u) {
		const uint32_t v = (static_cast<uint32_t>(p[i]) << 16) | (static_cast<uint32_t>(p[i + 1u]) << 8);
		out.push_back(kAlpha[(v >> 18) & 63u]);
		out.push_back(kAlpha[(v >> 12) & 63u]);
		out.push_back(kAlpha[(v >> 6) & 63u]);
		out.push_back('=');
	}
	return out;
}

/* MIME type from magic bytes, else from the file extension; empty when unsupported. */
std::string detect_image_mime(const std::string &bytes, const std::string &path)
{
	auto at = [&](size_t off, const char *lit) {
		const size_t n = std::strlen(lit);
		return bytes.size() >= off + n && bytes.compare(off, n, lit) == 0;
	};
	if (at(0u, "\x89PNG\r\n\x1a\n"))
		return "image/png";
	if (at(0u, "\xff\xd8\xff"))
		return "image/jpeg";
	if (at(0u, "RIFF") && at(8u, "WEBP"))
		return "image/webp";
	if (at(0u, "GIF87a") || at(0u, "GIF89a"))
		return "image/gif";
	if (at(0u, "%PDF"))
		return "application/pdf";
	if (at(4u, "ftyp")) {
		for (const char *brand : {"heic", "heix", "hevc", "hevx", "heim", "heis", "mif1", "msf1"}) {
			if (at(8u, brand))
				return "image/heic";
		}
	}
	const size_t dot = path.rfind('.');
	if (dot == std::string::npos)
		return {};
	const std::string ext = lower_ascii(std::string_view(path).substr(dot + 1u));
	if (ext == "png")
		return "image/png";
	if (ext == "jpg" || ext == "jpeg")
		return "image/jpeg";
	if (ext == "webp")
		return "image/webp";
	if (ext == "gif")
		return "image/gif";
	if (ext == "heic" || ext == "heif")
		return "image/heic";
	if (ext == "pdf")
		return "application/pdf";
	return {};
}

void print_chat_usage()
{
	std::printf(
		"Usage:\n"
		"  cinder chat <MODEL> [chat options] [-- serve options...]\n"
		"  cinder chat --url <http://host:port> [MODEL] [chat options]\n"
		"\n"
		"Chat Options:\n"
		"  --url <url>                Attach to an already running OpenAI-compatible "
		"server\n"
		"  --api-key <key>            Optional Bearer token for --url (or "
		"$CINDER_API_KEY)\n"
		"  --system <text>            System prompt\n"
		"  -p, --prompt <text>        Send a single prompt, print reply to stdout, and "
		"exit\n"
		"  --temperature <float>      Sampling temperature (0.0..2.0)\n"
		"  --max-tokens <N>           Maximum tokens to generate per turn\n"
		"  --show-thinking            Display model reasoning/thinking tokens dimmed\n"
		"  --no-thinking              Request thinking disabled via chat_template_kwargs\n"
		"  --json-schema <file|json>  Constrain replies to a JSON schema (response_format "
		"json_schema)\n"
		"  --json-object              Constrain replies to a JSON object (response_format "
		"json_object)\n"
		"  --tools <file.json>        Send OpenAI function tool definitions (JSON array)\n"
		"  --tool-choice <mode>       auto | required | none | <function name> (requires "
		"--tools)\n"
		"  --image <path>             Attach an image or PDF (PNG, JPEG, WebP, GIF, HEIC, "
		"PDF) to the first\n"
		"                             message; repeatable (vision-capable models only)\n"
		"  --video <path>             Attach a video or animated GIF (MP4, MOV, M4V, WebM, "
		"GIF) to the first\n"
		"                             message; repeatable (vision-capable models only)\n"
		"  --stats                    Print prefill/decode tok/s and token counts after "
		"each reply (stderr)\n"
		"  --startup-timeout <sec>    Max seconds to wait for managed cinder-serve /health "
		"(default: 120)\n"
		"  --no-pull                  Do not auto-pull an uncached "
		"owner/repo[@rev][:quant] model\n"
		"                             (also: CINDER_NO_AUTO_PULL=1)\n"
		"  -h, --help                 Show this help\n"
		"\n"
		"Interactive Commands:\n"
		"  /help                      Show REPL commands\n"
		"  /clear                     Clear conversation history\n"
		"  /system <text>             Update system prompt (omit text to clear)\n"
		"  /image <path>              Attach an image or PDF to the next message\n"
		"  /video <path>              Attach a video or animated GIF to the next message\n"
		"  /bye                       Exit chat (or press Ctrl-D)\n");
}

void print_repl_help()
{
	std::printf("Commands:\n"
	            "  /help            Show this help\n"
	            "  /clear           Reset conversation history\n"
	            "  /system <text>   Set system prompt (or '/system' with no text to clear)\n"
	            "  /image <path>    Attach an image or PDF to the next message\n"
	            "  /video <path>    Attach a video or animated GIF to the next message\n"
	            "  /bye             Exit (also /exit, /quit, or Ctrl-D)\n"
	            "  Ctrl-C           Cancel the active streaming response\n");
}

} /* namespace */

int encode_image_file_as_data_uri(const std::string &path, std::string &out_uri, std::string &err)
{
	out_uri.clear();
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) {
		err = "cannot open image file: " + path;
		return -ENOENT;
	}
	const std::streamoff size = f.tellg();
	if (size < 0) {
		err = "cannot read image file: " + path;
		return -EIO;
	}
	if (static_cast<uint64_t>(size) > kChatMaxImageFileBytes) {
		err = "image file is larger than 32 MiB: " + path;
		return -EFBIG;
	}
	std::string bytes(static_cast<size_t>(size), '\0');
	f.seekg(0, std::ios::beg);
	if (size > 0 && !f.read(bytes.data(), size)) {
		err = "cannot read image file: " + path;
		return -EIO;
	}
	const std::string mime = detect_image_mime(bytes, path);
	if (mime.empty()) {
		err = "unsupported image type (expected PNG, JPEG, WebP, GIF, HEIC or PDF): " + path;
		return -EINVAL;
	}
	out_uri = "data:" + mime + ";base64," +
		  base64_encode_bytes(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size());
	return 0;
}

static std::string detect_video_mime(const std::string &bytes, const std::string &path)
{
	const auto *p = reinterpret_cast<const unsigned char *>(bytes.data());
	const size_t n = bytes.size();
	/* Reject known still-image / document magic bytes even if misnamed with a video extension. */
	if ((n >= 8u && p[0] == 0x89u && p[1] == 'P' && p[2] == 'N' && p[3] == 'G' &&
	     p[4] == 0x0Du && p[5] == 0x0Au && p[6] == 0x1Au && p[7] == 0x0Au) ||
	    (n >= 3u && p[0] == 0xFFu && p[1] == 0xD8u && p[2] == 0xFFu) ||
	    (n >= 12u && std::memcmp(p, "RIFF", 4u) == 0 && std::memcmp(p + 8, "WEBP", 4u) == 0) ||
	    (n >= 5u && std::memcmp(p, "%PDF-", 5u) == 0) ||
	    (n >= 2u && p[0] == 'B' && p[1] == 'M') ||
	    (n >= 4u && ((p[0] == 'I' && p[1] == 'I' && p[2] == 0x2Au && p[3] == 0x00u) ||
	                 (p[0] == 'M' && p[1] == 'M' && p[2] == 0x00u && p[3] == 0x2Au)))) {
		return {};
	}
	if (n >= 6u && (std::memcmp(p, "GIF87a", 6u) == 0 || std::memcmp(p, "GIF89a", 6u) == 0))
		return "image/gif";
	if (n >= 4u && p[0] == 0x1Au && p[1] == 0x45u && p[2] == 0xDFu && p[3] == 0xA3u)
		return "video/webm";
	if (n >= 12u && std::memcmp(p + 4, "ftyp", 4u) == 0) {
		const unsigned char *b = p + 8;
		if (std::memcmp(b, "heic", 4u) == 0 || std::memcmp(b, "heix", 4u) == 0 ||
		    std::memcmp(b, "hevc", 4u) == 0 || std::memcmp(b, "hevx", 4u) == 0 ||
		    std::memcmp(b, "mif1", 4u) == 0 || std::memcmp(b, "msf1", 4u) == 0 ||
		    std::memcmp(b, "avif", 4u) == 0 || std::memcmp(b, "avis", 4u) == 0) {
			return {};
		}
		if (std::memcmp(b, "qt  ", 4u) == 0)
			return "video/quicktime";
		return "video/mp4";
	}
	const size_t dot = path.rfind('.');
	if (dot != std::string::npos) {
		std::string ext = path.substr(dot + 1u);
		for (char &c : ext)
			c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		if (ext == "mp4" || ext == "m4v")
			return "video/mp4";
		if (ext == "mov")
			return "video/quicktime";
		if (ext == "webm")
			return "video/webm";
		if (ext == "gif")
			return "image/gif";
	}
	return {};
}

int encode_video_file_as_data_uri(const std::string &path, std::string &out_uri, std::string &err)
{
	out_uri.clear();
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) {
		err = "cannot open video file: " + path;
		return -ENOENT;
	}
	const std::streamoff size = f.tellg();
	if (size <= 0) {
		err = "cannot read video file: " + path;
		return -EIO;
	}
	if (static_cast<uint64_t>(size) > kChatMaxVideoFileBytes) {
		err = "video file is larger than 256 MiB: " + path;
		return -EFBIG;
	}
	std::string bytes(static_cast<size_t>(size), '\0');
	f.seekg(0, std::ios::beg);
	if (!f.read(bytes.data(), size)) {
		err = "cannot read video file: " + path;
		return -EIO;
	}
	const std::string mime = detect_video_mime(bytes, path);
	if (mime.empty()) {
		err = "unsupported video type (expected MP4, MOV, M4V, WebM, or GIF): " + path;
		return -EINVAL;
	}
	out_uri = "data:" + mime + ";base64," +
	          base64_encode_bytes(reinterpret_cast<const unsigned char *>(bytes.data()),
	                              bytes.size());
	return 0;
}

std::string build_chat_request_json(const std::string &model_id,
				    const ChatOptions &opts,
				    const std::string &system_prompt,
				    const std::vector<ChatMessage> &history)
{
	/* Structured-output schemas and tool parameters are order-sensitive (the server builds
	 * grammars from property order), so parse with key order and dump without sorting. */
	JsonParseOptions po;
	po.preserve_key_order = true;

	JsonValue req = JsonValue::make_object();
	req["model"]  = model_id;
	req["stream"] = true;
	if (opts.temperature_set)
		req["temperature"] = static_cast<double>(opts.temperature);
	if (opts.max_tokens > 0u)
		req["max_tokens"] = static_cast<int64_t>(opts.max_tokens);
	if (opts.no_thinking) {
		JsonValue ctk = JsonValue::make_object();
		ctk["enable_thinking"] = false;
		req["chat_template_kwargs"] = std::move(ctk);
	}
	if (opts.show_stats) {
		JsonValue so = JsonValue::make_object();
		so["include_usage"] = true;
		req["stream_options"] = std::move(so);
	}
	if (!opts.json_schema_raw.empty()) {
		JsonValue schema;
		if (json_parse(opts.json_schema_raw, schema, nullptr, po) == 0) {
			JsonValue js = JsonValue::make_object();
			js["name"]   = "response";
			js["schema"] = std::move(schema);
			JsonValue rf = JsonValue::make_object();
			rf["type"]        = "json_schema";
			rf["json_schema"] = std::move(js);
			req["response_format"] = std::move(rf);
		}
	} else if (opts.json_object) {
		JsonValue rf = JsonValue::make_object();
		rf["type"] = "json_object";
		req["response_format"] = std::move(rf);
	}
	if (!opts.tools_json_raw.empty()) {
		JsonValue tools;
		if (json_parse(opts.tools_json_raw, tools, nullptr, po) == 0)
			req["tools"] = std::move(tools);
	}
	if (!opts.tool_choice.empty()) {
		if (opts.tool_choice == "auto" || opts.tool_choice == "required" || opts.tool_choice == "none") {
			req["tool_choice"] = opts.tool_choice;
		} else {
			JsonValue fn = JsonValue::make_object();
			fn["name"] = opts.tool_choice;
			JsonValue tc = JsonValue::make_object();
			tc["type"]     = "function";
			tc["function"] = std::move(fn);
			req["tool_choice"] = std::move(tc);
		}
	}

	JsonValue msgs = JsonValue::make_array();
	if (!system_prompt.empty()) {
		JsonValue sys = JsonValue::make_object();
		sys["role"]    = "system";
		sys["content"] = system_prompt;
		msgs.push_back(std::move(sys));
	}
	for (const auto &m : history) {
		JsonValue jm = JsonValue::make_object();
		jm["role"] = m.role;
		if (m.role == "user" &&
		    (!m.image_data_uris.empty() || !m.video_data_uris.empty())) {
			JsonValue parts = JsonValue::make_array();
			for (const auto &uri : m.image_data_uris) {
				JsonValue part = JsonValue::make_object();
				if (uri.rfind("data:application/pdf;", 0u) == 0u) {
					JsonValue file = JsonValue::make_object();
					file["filename"]  = "document.pdf";
					file["file_data"] = uri;
					part["type"] = "file";
					part["file"] = std::move(file);
				} else {
					JsonValue img = JsonValue::make_object();
					img["url"]        = uri;
					part["type"]      = "image_url";
					part["image_url"] = std::move(img);
				}
				parts.push_back(std::move(part));
			}
			for (const auto &uri : m.video_data_uris) {
				JsonValue part = JsonValue::make_object();
				JsonValue vid = JsonValue::make_object();
				vid["url"] = uri;
				part["type"] = "video_url";
				part["video_url"] = std::move(vid);
				parts.push_back(std::move(part));
			}
			JsonValue text = JsonValue::make_object();
			text["type"] = "text";
			text["text"] = m.content;
			parts.push_back(std::move(text));
			jm["content"] = std::move(parts);
		} else {
			jm["content"] = m.content;
		}
		msgs.push_back(std::move(jm));
	}
	req["messages"] = std::move(msgs);
	JsonDumpsOptions dopts;
	dopts.compact = true;
	return json_dumps_python(req, dopts);
}

std::string format_chat_stats(const ChatStats &st)
{
	if (!st.has_usage)
		return "[stats unavailable: server reported no token usage]";
	auto rate = [](uint64_t tokens, double seconds) -> std::string {
		if (tokens == 0u || !(seconds > 0.0))
			return "-";
		char buf[32];
		std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(tokens) / seconds);
		return buf;
	};
	/* The first completion token ends prefill, so only the remaining ones were decoded. */
	const uint64_t decoded = st.completion_tokens > 0u ? st.completion_tokens - 1u : 0u;
	return "[prefill " + rate(st.prompt_tokens, st.prefill_seconds) +
	       " tok/s | decode " + rate(decoded, st.decode_seconds) +
	       " tok/s | " + std::to_string(st.prompt_tokens) + " prompt + " +
	       std::to_string(st.completion_tokens) + " completion tokens]";
}

int parse_chat_args(const std::vector<std::string> &args, ChatOptions &out, std::string &err)
{
	out = ChatOptions{};
	err.clear();

	auto need_val = [&](size_t &i, const char *flag, std::string &val) -> bool {
		if (i + 1u >= args.size()) {
			err = std::string(flag) + " requires an argument";
			return false;
		}
		val = args[++i];
		return true;
	};

	std::vector<std::string> tool_names;
	bool                     tool_choice_set = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "--") {
			for (size_t j = i + 1u; j < args.size(); ++j)
				out.serve_args.push_back(args[j]);
			break;
		}
		if (a == "-h" || a == "--help") {
			out.help = true;
			return 0;
		}
		if (a == "--url") {
			if (!need_val(i, "--url", out.url))
				return -EINVAL;
		} else if (a.rfind("--url=", 0u) == 0u) {
			out.url = a.substr(6u);
		} else if (a == "--api-key") {
			if (!need_val(i, "--api-key", out.api_key))
				return -EINVAL;
			if (out.api_key.empty() || !http::is_valid_api_key(out.api_key)) {
				err = "--api-key contains invalid control or whitespace character";
				return -EINVAL;
			}
		} else if (a.rfind("--api-key=", 0u) == 0u) {
			out.api_key = a.substr(10u);
			if (out.api_key.empty() || !http::is_valid_api_key(out.api_key)) {
				err = "--api-key contains invalid control or whitespace character";
				return -EINVAL;
			}
		} else if (a == "--model") {
			if (!need_val(i, "--model", out.model))
				return -EINVAL;
		} else if (a.rfind("--model=", 0u) == 0u) {
			out.model = a.substr(8u);
		} else if (a == "--system") {
			if (!need_val(i, "--system", out.system_prompt))
				return -EINVAL;
		} else if (a.rfind("--system=", 0u) == 0u) {
			out.system_prompt = a.substr(9u);
		} else if (a == "-p" || a == "--prompt") {
			if (!need_val(i, a.c_str(), out.single_prompt))
				return -EINVAL;
		} else if (a.rfind("--prompt=", 0u) == 0u) {
			out.single_prompt = a.substr(9u);
		} else if (a == "--temperature" || a.rfind("--temperature=", 0u) == 0u) {
			std::string raw;
			if (a == "--temperature") {
				if (!need_val(i, "--temperature", raw))
					return -EINVAL;
			} else {
				raw = a.substr(14u);
			}
			float t = 0.0f;
			if (!parse_float_strict(raw, t) || t < 0.0f || t > 2.0f) {
				err = "--temperature must be a finite number in [0.0, 2.0]";
				return -EINVAL;
			}
			out.temperature     = t;
			out.temperature_set = true;
		} else if (a == "--max-tokens" || a.rfind("--max-tokens=", 0u) == 0u) {
			std::string raw;
			if (a == "--max-tokens") {
				if (!need_val(i, "--max-tokens", raw))
					return -EINVAL;
			} else {
				raw = a.substr(13u);
			}
			uint32_t v = 0u;
			if (!parse_u32_strict(raw, v) || v == 0u || v > 1048576u) {
				err = "--max-tokens must be an integer in 1..1048576";
				return -EINVAL;
			}
			out.max_tokens = v;
		} else if (a == "--startup-timeout" || a.rfind("--startup-timeout=", 0u) == 0u) {
			std::string raw;
			if (a == "--startup-timeout") {
				if (!need_val(i, "--startup-timeout", raw))
					return -EINVAL;
			} else {
				raw = a.substr(18u);
			}
			uint32_t v = 0u;
			if (!parse_u32_strict(raw, v) || v == 0u || v > 3600u) {
				err = "--startup-timeout must be an integer in 1..3600";
				return -EINVAL;
			}
			out.startup_timeout = v;
		} else if (a == "--json-schema" || a.rfind("--json-schema=", 0u) == 0u) {
			std::string raw;
			if (a == "--json-schema") {
				if (!need_val(i, "--json-schema", raw))
					return -EINVAL;
			} else {
				raw = a.substr(14u);
			}
			if (parse_json_schema_flag(raw, out.json_schema_raw, err) != 0)
				return -EINVAL;
		} else if (a == "--json-object") {
			out.json_object = true;
		} else if (a == "--tools" || a.rfind("--tools=", 0u) == 0u) {
			std::string raw;
			if (a == "--tools") {
				if (!need_val(i, "--tools", raw))
					return -EINVAL;
			} else {
				raw = a.substr(8u);
			}
			if (parse_tools_flag(raw, out.tools_json_raw, tool_names, err) != 0)
				return -EINVAL;
		} else if (a == "--tool-choice" || a.rfind("--tool-choice=", 0u) == 0u) {
			if (a == "--tool-choice") {
				if (!need_val(i, "--tool-choice", out.tool_choice))
					return -EINVAL;
			} else {
				out.tool_choice = a.substr(14u);
			}
			tool_choice_set = true;
		} else if (a == "--image" || a.rfind("--image=", 0u) == 0u) {
			std::string raw;
			if (a == "--image") {
				if (!need_val(i, "--image", raw))
					return -EINVAL;
			} else {
				raw = a.substr(8u);
			}
			if (raw.empty()) {
				err = "--image requires a non-empty path";
				return -EINVAL;
			}
			out.images.push_back(std::move(raw));
		} else if (a == "--video" || a.rfind("--video=", 0u) == 0u) {
			std::string raw;
			if (a == "--video") {
				if (!need_val(i, "--video", raw))
					return -EINVAL;
			} else {
				raw = a.substr(8u);
			}
			if (raw.empty()) {
				err = "--video requires a non-empty path";
				return -EINVAL;
			}
			out.videos.push_back(std::move(raw));
		} else if (a == "--stats") {
			out.show_stats = true;
		} else if (a == "--show-thinking") {
			out.show_thinking = true;
		} else if (a == "--no-thinking") {
			out.no_thinking = true;
		} else if (a == "--no-pull") {
			out.no_pull = true;
		} else if (!a.empty() && a[0] == '-') {
			err = "unknown option: " + a;
			return -EINVAL;
		} else if (out.model.empty()) {
			out.model = a;
		} else {
			err = "unexpected positional argument: " + a;
			return -EINVAL;
		}
	}

	if (out.show_thinking && out.no_thinking) {
		err = "--show-thinking and --no-thinking cannot be combined";
		return -EINVAL;
	}
	if (!out.json_schema_raw.empty() && out.json_object) {
		err = "--json-schema and --json-object cannot be combined";
		return -EINVAL;
	}
	if (tool_choice_set) {
		const std::string &tc = out.tool_choice;
		if (out.tools_json_raw.empty()) {
			err = "--tool-choice requires --tools <file.json>";
			return -EINVAL;
		}
		if (tc != "auto" && tc != "required" && tc != "none" &&
		    std::find(tool_names.begin(), tool_names.end(), tc) == tool_names.end()) {
			err = "--tool-choice must be auto, required, none or the name of a function in --tools"
			      " (got '" + tc + "')";
			return -EINVAL;
		}
	}
	if (!out.url.empty()) {
		std::string normalized;
		if (cinder::normalize_http_base_url(out.url, normalized, &err) != 0)
			return -EINVAL;
		out.url = std::move(normalized);
	}
	if (out.url.empty() && out.model.empty()) {
		err = "missing MODEL argument or --url <http://host:port>";
		return -EINVAL;
	}
	return 0;
}

bool SseStreamParser::feed_event(std::string_view payload)
{
	if (done)
		return false;
	if (payload == "[DONE]") {
		done = true;
		return false;
	}

	JsonValue root;
	if (json_parse(payload, root) != 0 || !root.is_object())
		return true;
	if (const JsonValue *err_v = root.find("error"); err_v && !err_v->is_null()) {
		if (err_v->is_object()) {
			const JsonValue *m = err_v->find("message");
			error_message = (m && m->is_string() && !m->as_string().empty())
			                        ? m->as_string()
			                        : json_stringify(*err_v);
		} else if (err_v->is_string()) {
			error_message = err_v->as_string();
		} else {
			error_message = json_stringify(*err_v);
		}
		if (error_message.empty())
			error_message = "server reported error inside SSE stream";
		return false;
	}
	if (const JsonValue *u = root.find("usage"); u && u->is_object()) {
		const JsonValue *pt = u->find("prompt_tokens");
		const JsonValue *ct = u->find("completion_tokens");
		if (pt && pt->is_number() && ct && ct->is_number()) {
			has_usage = true;
			prompt_tokens = static_cast<uint64_t>(std::max<int64_t>(0, pt->as_int(0)));
			completion_tokens =
				static_cast<uint64_t>(std::max<int64_t>(0, ct->as_int(0)));
		}
	}
	const JsonValue *choices = root.find("choices");
	if (!choices || !choices->is_array() || choices->as_array().empty())
		return true;
	const JsonValue &ch0 = choices->as_array()[0];
	if (!ch0.is_object())
		return true;
	const JsonValue *delta = ch0.find("delta");
	if (!delta || !delta->is_object())
		return true;

	std::string content;
	std::string reasoning;
	if (const JsonValue *jc = delta->find("content"); jc && jc->is_string())
		content = jc->as_string();
	if (const JsonValue *jr = delta->find("reasoning_content"); jr && jr->is_string())
		reasoning = jr->as_string();
	else if (const JsonValue *jr2 = delta->find("reasoning"); jr2 && jr2->is_string())
		reasoning = jr2->as_string();

	bool output = !content.empty() || !reasoning.empty();
	if (const JsonValue *jt = delta->find("tool_calls"); jt && jt->is_array()) {
		constexpr size_t kMaxToolCalls = 128u;
		const auto &arr = jt->as_array();
		for (size_t k = 0u; k < arr.size(); ++k) {
			const JsonValue &tc = arr[k];
			if (!tc.is_object())
				continue;
			size_t idx = k;
			if (const JsonValue *ji = tc.find("index");
			    ji && ji->is_number() && ji->as_int(0) >= 0)
				idx = static_cast<size_t>(ji->as_int(0));
			if (idx >= kMaxToolCalls)
				continue;
			if (tool_calls.size() <= idx)
				tool_calls.resize(idx + 1u);
			if (const JsonValue *fn = tc.find("function"); fn && fn->is_object()) {
				if (const JsonValue *jn = fn->find("name");
				    jn && jn->is_string() && tool_calls[idx].name.empty())
					tool_calls[idx].name = jn->as_string();
				if (const JsonValue *ja = fn->find("arguments");
				    ja && ja->is_string())
					tool_calls[idx].arguments.append(ja->as_string());
			}
			output = true;
		}
	}
	if (output && !first_output_seen) {
		first_output_seen = true;
		first_output_at = std::chrono::steady_clock::now();
	}
	if ((!content.empty() || !reasoning.empty()) && on_delta)
		on_delta(content, reasoning);
	return true;
}

void SseStreamParser::feed(std::string_view chunk)
{
	if (done || chunk.empty())
		return;
	frame_parser.feed(chunk, [this](const http::SseEvent &ev) { return feed_event(ev.data); });
}

int http_get_json(const std::string &url, int &http_status, std::string &body, std::string *err,
                  const std::optional<std::string> &bearer_token)
{
	http_status = 0;
	body.clear();
	HttpRequestOptions hopts;
	hopts.timeout_ms = 15000;
	hopts.bearer_token =
		bearer_token.has_value() ? *bearer_token : resolve_chat_api_key(std::string{});
	HttpResponse resp;
	const int rc = http_get(url, hopts, resp, err);
	http_status = resp.status;
	if (rc == 0)
		body = std::move(resp.body);
	return rc;
}

int http_post_chat_stream(const std::string &url, const std::string &json_body,
                          SseStreamParser &parser, const volatile sig_atomic_t *cancel_flag,
                          std::string *err, const std::optional<std::string> &bearer_token)
{
	HttpRequestOptions hopts;
	/* Wait indefinitely (-1 = no header timeout, polling cancel_flag) since prompt prefill may take seconds. */
	hopts.timeout_ms = -1;
	hopts.bearer_token =
		bearer_token.has_value() ? *bearer_token : resolve_chat_api_key(std::string{});
	hopts.cancel_flag = cancel_flag;

	int status = 0;
	const int rc = http_post_sse(
		url, json_body, hopts, status,
		[&](std::string_view ev_data) -> bool { return parser.feed_event(ev_data); }, err);
	if (!parser.error_message.empty()) {
		if (err)
			*err = parser.error_message;
		return -EPROTO;
	}
	if (rc == 0) {
		parser.done = true;
		return 0;
	}
	if (rc == -EIO && status != 0)
		return -EPROTO;
	return rc;
}

namespace {

/* One "[tool_call] <name> <arguments>" line per tool call streamed in this turn. */
std::string render_tool_calls(const SseStreamParser &parser)
{
	std::string out;
	for (const auto &tc : parser.tool_calls) {
		if (tc.name.empty())
			continue;
		out += "[tool_call] " + tc.name + " " + (tc.arguments.empty() ? "{}" : tc.arguments) + "\n";
	}
	return out;
}

/* --stats footer on stderr so stdout stays the model's output only. */
void print_turn_stats(const SseStreamParser &parser,
		      std::chrono::steady_clock::time_point started,
		      std::chrono::steady_clock::time_point ended)
{
	ChatStats st;
	st.has_usage         = parser.has_usage;
	st.prompt_tokens     = parser.prompt_tokens;
	st.completion_tokens = parser.completion_tokens;
	if (parser.first_output_seen) {
		st.prefill_seconds = std::chrono::duration<double>(parser.first_output_at - started).count();
		st.decode_seconds  = std::chrono::duration<double>(ended - parser.first_output_at).count();
	} else {
		st.prefill_seconds = std::chrono::duration<double>(ended - started).count();
	}
	const std::string line = format_chat_stats(st) + "\n";
	std::fwrite(line.data(), 1u, line.size(), stderr);
}

} /* namespace */

int cmd_chat(const InstallPaths &paths, const std::vector<std::string> &args)
{
	ChatOptions opts;
	std::string err;
	if (parse_chat_args(args, opts, err) != 0) {
		std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
		return 2;
	}
	if (opts.help) {
		print_chat_usage();
		return 0;
	}

	/* Encode --image and --video files up front so a bad path fails before any server is started. */
	std::vector<std::string> pending_images;
	for (const auto &img : opts.images) {
		std::string uri;
		if (encode_image_file_as_data_uri(img, uri, err) != 0) {
			std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
			return 2;
		}
		pending_images.push_back(std::move(uri));
	}
	std::vector<std::string> pending_videos;
	for (const auto &vid : opts.videos) {
		std::string uri;
		if (encode_video_file_as_data_uri(vid, uri, err) != 0) {
			std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
			return 2;
		}
		pending_videos.push_back(std::move(uri));
	}

	std::signal(SIGPIPE, SIG_IGN);
	struct sigaction sa{};
	struct sigaction old_sa{};
	sa.sa_handler = on_chat_sigint;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0; /* Do not set SA_RESTART so poll()/getline() wake on Ctrl-C */
	::sigaction(SIGINT, &sa, &old_sa);
	g_chat_cancel = 0;

	struct SigintRestorer {
		struct sigaction prev;
		~SigintRestorer() { ::sigaction(SIGINT, &prev, nullptr); }
	} restore_sigint{old_sa};

	ManagedServeProcess managed_srv;
	std::string base_url;
	std::string model_id = opts.model;
	std::string api_key;

	if (opts.url.empty()) {
		/* Managed mode: resolve model, check macrdnad if HIP required, spawn cinder-serve. */
		bool pull_attempted = false;
		std::string pull_err;
		const std::string resolved_model = resolve_or_pull_model_arg(
			paths, opts.model, default_models_dir(), !opts.no_pull, &pull_attempted, &pull_err);
		if (resolved_model.empty()) {
			if (pull_attempted) {
				std::fprintf(stderr, "cinder chat: %s\n", pull_err.c_str());
			} else {
				std::fprintf(stderr,
					     "cinder chat: model not found: %s\n"
					     "Pass a local GGUF/MLX path or pull a model first with: cinder pull <owner/repo>\n",
					     opts.model.c_str());
			}
			return 1;
		}

		if (engine_args_require_hip(opts.serve_args)) {
			const std::string sock = default_socket_path();
			int prc = probe_macrdnad(sock);
			if (prc != 0) {
				std::string msg = format_daemon_unavailable_error(sock, prc);
				std::fwrite(msg.data(), 1u, msg.size(), stderr);
				return 1;
			}
		}

		ManagedServeConfig scfg;
		scfg.model_path = resolved_model;
		scfg.extra_args = opts.serve_args;
		scfg.startup_timeout_sec = opts.startup_timeout;
		scfg.cancel_flag = &g_chat_cancel;
		scfg.isolate_process_group = true;

		std::string serr;
		const int src = managed_srv.start(paths, scfg, &serr);
		if (src != 0) {
			if (src == -ECANCELED) {
				std::fprintf(stderr, "cinder chat: interrupted while starting server\n");
				return 130;
			}
			std::fprintf(stderr, "cinder chat: %s\n", serr.c_str());
			return (src == -ENOENT) ? 127 : 1;
		}
		base_url = managed_srv.base_url();
	} else {
		/* Attach mode: connect to existing server and auto-discover model if omitted. */
		if (cinder::normalize_http_base_url(opts.url, base_url, &err) != 0) {
			std::fprintf(stderr, "cinder chat: invalid --url '%s': %s\n",
			             opts.url.c_str(), err.c_str());
			return 1;
		}
		api_key = resolve_chat_api_key(opts.api_key);
		if (!http::is_valid_api_key(api_key)) {
			std::fprintf(stderr, "cinder chat: API key contains invalid control or "
			                     "whitespace character\n");
			return 2;
		}
		if (model_id.empty()) {
			int status = 0;
			std::string mbody;
			if (http_get_json(base_url + "/v1/models", status, mbody, &err, api_key) !=
			    0) {
				std::fprintf(stderr, "cinder chat: failed querying %s/v1/models: %s\n",
					     base_url.c_str(), err.c_str());
				return 1;
			}
			if (status != 200) {
				std::fprintf(stderr, "cinder chat: %s/v1/models returned HTTP %d\n",
					     base_url.c_str(), status);
				return 1;
			}
			JsonValue root;
			if (json_parse(mbody, root) == 0 && root.is_object()) {
				if (const JsonValue *data = root.find("data");
				    data && data->is_array() && !data->as_array().empty()) {
					const JsonValue &first = data->as_array()[0];
					if (first.is_object()) {
						if (const JsonValue *id = first.find("id"); id && id->is_string())
							model_id = id->as_string();
					}
				}
			}
			if (model_id.empty())
				model_id = "default";
		}
	}

	const std::string completions_url = base_url + "/v1/chat/completions";
	std::string system_prompt = opts.system_prompt;
	std::vector<ChatMessage> history;

	/* Single-shot mode (--prompt TEXT or non-TTY piped stdin). */
	const bool stdin_is_tty  = (::isatty(STDIN_FILENO) != 0);
	const bool stdout_is_tty = (::isatty(STDOUT_FILENO) != 0);
	if (!opts.single_prompt.empty() || !stdin_is_tty) {
		std::string prompt = opts.single_prompt;
		if (prompt.empty()) {
			std::ostringstream oss;
			oss << std::cin.rdbuf();
			prompt = trim_ws(oss.str());
			if (prompt.empty())
				return 0;
		}
		history.push_back(ChatMessage{"user", prompt, std::move(pending_images),
		                              std::move(pending_videos)});
		const std::string req_json = build_chat_request_json(model_id, opts, system_prompt, history);

		std::string reply;
		bool in_thinking = false;
		SseStreamParser parser;
		parser.on_delta = [&](const std::string &content, const std::string &reasoning) {
			if (opts.show_thinking && !reasoning.empty()) {
				if (!in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[2m", stdout);
					in_thinking = true;
				}
				std::fwrite(reasoning.data(), 1u, reasoning.size(), stdout);
				std::fflush(stdout);
			}
			if (!content.empty()) {
				if (in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[0m", stdout);
					std::fputs("\n\n", stdout);
					in_thinking = false;
				}
				std::fwrite(content.data(), 1u, content.size(), stdout);
				std::fflush(stdout);
				reply.append(content);
			}
		};

		g_chat_cancel = 0;
		const auto turn_start = std::chrono::steady_clock::now();
		int rc = http_post_chat_stream(completions_url, req_json, parser, &g_chat_cancel,
		                               &err, api_key);
		const auto turn_end = std::chrono::steady_clock::now();
		if (in_thinking) {
			if (stdout_is_tty)
				std::fputs("\x1b[0m", stdout);
			in_thinking = false;
		}
		if (rc == -ECANCELED) {
			if (!reply.empty() && reply.back() != '\n')
				std::fputc('\n', stdout);
			return 130;
		}
		if (rc != 0) {
			std::fprintf(stderr, "cinder chat: %s\n", err.c_str());
			return 1;
		}
		if (!reply.empty() && reply.back() != '\n')
			std::fputc('\n', stdout);
		const std::string tool_text = render_tool_calls(parser);
		std::fwrite(tool_text.data(), 1u, tool_text.size(), stdout);
		if (opts.show_stats)
			print_turn_stats(parser, turn_start, turn_end);
		return 0;
	}

	/* Interactive TTY REPL. */
	std::fprintf(stderr, "Connected to %s (model: %s). Type /help for commands, /bye or Ctrl-D to exit.\n",
		     base_url.c_str(), model_id.c_str());

	std::string line;
	while (true) {
		g_chat_cancel = 0;
		std::fprintf(stdout, "> ");
		std::fflush(stdout);

		if (!std::getline(std::cin, line)) {
			if (g_chat_cancel) {
				std::cin.clear();
				std::fprintf(stdout, "\n");
				continue;
			}
			std::fprintf(stdout, "\n");
			break;
		}

		const std::string trimmed = trim_ws(line);
		if (trimmed.empty())
			continue;

		if (trimmed == "/bye" || trimmed == "/exit" || trimmed == "/quit")
			break;
		if (trimmed == "/help") {
			print_repl_help();
			continue;
		}
		if (trimmed == "/clear") {
			history.clear();
			std::fprintf(stderr, "Conversation history cleared.\n");
			continue;
		}
		if (trimmed == "/image" || trimmed.rfind("/image ", 0u) == 0u) {
			const std::string path = trim_ws(std::string_view(trimmed).substr(6u));
			if (path.empty()) {
				std::fprintf(stderr, "Usage: /image <path>\n");
				continue;
			}
			std::string uri, ierr;
			if (encode_image_file_as_data_uri(path, uri, ierr) != 0) {
				std::fprintf(stderr, "cinder chat: %s\n", ierr.c_str());
				continue;
			}
			pending_images.push_back(std::move(uri));
			std::fprintf(stderr, "Attached %s (%zu queued for the next message).\n", path.c_str(),
				     pending_images.size());
			continue;
		}
		if (trimmed == "/video" || trimmed.rfind("/video ", 0u) == 0u) {
			const std::string path = trim_ws(std::string_view(trimmed).substr(6u));
			if (path.empty()) {
				std::fprintf(stderr, "Usage: /video <path>\n");
				continue;
			}
			std::string uri, verr;
			if (encode_video_file_as_data_uri(path, uri, verr) != 0) {
				std::fprintf(stderr, "cinder chat: %s\n", verr.c_str());
				continue;
			}
			pending_videos.push_back(std::move(uri));
			std::fprintf(stderr,
			             "Attached video %s (%zu queued for the next message).\n",
			             path.c_str(), pending_videos.size());
			continue;
		}
		if (trimmed == "/system" || trimmed.rfind("/system ", 0u) == 0u) {
			system_prompt = (trimmed.size() > 8u) ? trim_ws(trimmed.substr(8u)) : "";
			if (system_prompt.empty())
				std::fprintf(stderr, "System prompt cleared.\n");
			else
				std::fprintf(stderr, "System prompt updated.\n");
			continue;
		}

		history.push_back(ChatMessage{"user", trimmed, std::move(pending_images),
		                              std::move(pending_videos)});
		pending_images.clear();
		pending_videos.clear();
		const std::string req_json = build_chat_request_json(model_id, opts, system_prompt, history);

		std::string assistant_reply;
		bool in_thinking = false;
		SseStreamParser parser;
		parser.on_delta = [&](const std::string &content, const std::string &reasoning) {
			if (opts.show_thinking && !reasoning.empty()) {
				if (!in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[2m", stdout);
					in_thinking = true;
				}
				std::fwrite(reasoning.data(), 1u, reasoning.size(), stdout);
				std::fflush(stdout);
			}
			if (!content.empty()) {
				if (in_thinking) {
					if (stdout_is_tty)
						std::fputs("\x1b[0m", stdout);
					std::fputs("\n\n", stdout);
					in_thinking = false;
				}
				std::fwrite(content.data(), 1u, content.size(), stdout);
				std::fflush(stdout);
				assistant_reply.append(content);
			}
		};

		g_chat_cancel = 0;
		const auto turn_start = std::chrono::steady_clock::now();
		int rc = http_post_chat_stream(completions_url, req_json, parser, &g_chat_cancel,
		                               &err, api_key);
		const auto turn_end = std::chrono::steady_clock::now();
		if (in_thinking) {
			if (stdout_is_tty)
				std::fputs("\x1b[0m", stdout);
			in_thinking = false;
		}

		if (rc == -ECANCELED) {
			std::fprintf(stdout, "\n[interrupted]\n");
			if (assistant_reply.empty())
				history.pop_back();
			else
				history.push_back(ChatMessage{"assistant", assistant_reply});
			continue;
		}
		if (rc != 0) {
			std::fprintf(stderr, "\ncinder chat: %s\n", err.c_str());
			history.pop_back();
			continue;
		}
		if (!assistant_reply.empty() && assistant_reply.back() != '\n')
			std::fputc('\n', stdout);
		const std::string tool_text = render_tool_calls(parser);
		std::fwrite(tool_text.data(), 1u, tool_text.size(), stdout);
		if (opts.show_stats)
			print_turn_stats(parser, turn_start, turn_end);
		/* Tool calls are not executed by the REPL; keep them in history as assistant text. */
		history.push_back(ChatMessage{"assistant", assistant_reply + tool_text});
	}

	return 0;
}

} /* namespace cinder::cli */
