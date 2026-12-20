/*
 * Cinder CLI: src/cli/cinder_mcp.cpp
 *
 * Implements `cinder mcp`: 12 tools and 2 resources over the MCP stdio protocol
 * engine (cinder_mcp_protocol), backed by an injectable McpBackendOps seam.
 * Everything here is zero-GPU; inference runs on the already-running server the
 * tools connect to. All diagnostics go to stderr: stdout is the JSON-RPC wire.
 */
#include "cli/cinder_mcp.h"

#include "cli/cinder_speak.h"
#include "cli/cinder_transcribe.h"
#include "engine_options.h"
#include "hip_runtime.h"
#include "json.h"
#include "net_socket.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace cinder::cli
{

namespace
{

/* Set by SIGINT/SIGTERM in cmd_mcp(); cancels in-flight HTTP calls and downloads. */
volatile sig_atomic_t g_mcp_stop = 0;

constexpr int kDefaultTimeoutMs = 300000;
constexpr int kMinTimeoutMs = 1000;
constexpr int kMaxTimeoutMs = 3600000;
constexpr int kProbeTimeoutMs = 5000;
constexpr size_t kErrorExcerptBytes = 512u;
constexpr size_t kTextExcerptBytes = 4096u;
constexpr const char *kDefaultUrl = "http://127.0.0.1:18080";
constexpr const char *kRedacted = "[redacted]";

const char *const kMcpUsage =
	"Usage: cinder mcp [options]\n"
	"\n"
	"Run a Model Context Protocol (MCP) server on stdio that lets AI hosts inspect Cinder\n"
	"models and hardware and run inference against a running cinder-serve or router.\n"
	"\n"
	"Options:\n"
	"  --url <URL>          Cinder server or router URL (default: $CINDER_URL or\n"
	"                       http://127.0.0.1:18080; http://, unix:/path, http+unix://...)\n"
	"  --api-key <KEY>      Bearer token for server requests (default: $CINDER_API_KEY)\n"
	"  --models-dir <DIR>   Local model cache directory (default: $CINDER_MODELS_DIR or\n"
	"                       the standard cache directory)\n"
	"  --read-only          Disable mutating tools (load, unload, pull) and file writes\n"
	"  --timeout-ms <MS>    HTTP timeout for inference and media requests, 1000..3600000\n"
	"                       (default: 300000)\n"
	"  -h, --help           Show this help and exit\n";

/* ---------------------------------------------------------------------------------------------
 * Shared context, result helpers, secret redaction
 * ------------------------------------------------------------------------------------------- */

struct McpContext {
	InstallPaths paths;
	McpCliOptions opts;
	McpBackendOps ops;
	bool read_only = false;
};
using CtxPtr = std::shared_ptr<const McpContext>;

/* Defense in depth: no output (including echoes inside server replies) may contain the API key. */
std::string redact(const McpContext &c, std::string s)
{
	const std::string &key = c.opts.api_key;
	if (key.empty())
		return s;
	size_t pos = 0u;
	while ((pos = s.find(key, pos)) != std::string::npos) {
		s.replace(pos, key.size(), kRedacted);
		pos += std::strlen(kRedacted);
	}
	return s;
}

void redact_json(const McpContext &c, JsonValue &v)
{
	if (c.opts.api_key.empty())
		return;
	if (v.is_string()) {
		if (v.as_string().find(c.opts.api_key) != std::string::npos)
			v = JsonValue(redact(c, v.as_string()));
	} else if (v.is_array()) {
		for (JsonValue &e : v.as_array())
			redact_json(c, e);
	} else if (v.is_object()) {
		for (auto &kv : v.as_object())
			redact_json(c, kv.second);
	}
}

McpToolResult tool_error(const McpContext &c, std::string msg)
{
	McpToolResult r;
	r.is_error = true;
	r.text = redact(c, std::move(msg));
	return r;
}

McpToolResult tool_json(const McpContext &c, JsonValue payload)
{
	redact_json(c, payload);
	McpToolResult r;
	r.text = json_stringify(payload);
	r.structured = std::move(payload);
	return r;
}

std::string truncate_text(const std::string &s, size_t max_bytes)
{
	if (s.size() <= max_bytes)
		return s;
	return s.substr(0u, max_bytes) + "...";
}

std::string errno_text(int rc)
{
	return std::strerror(rc < 0 ? -rc : rc);
}

/* ---------------------------------------------------------------------------------------------
 * Strict argument reading
 * ------------------------------------------------------------------------------------------- */

/* Enumerated argument values (mode/policy/kv_type come from engine_options.h). */
const char *const kEffortValues[] = {"none", "low", "medium", "high"};
const char *const kRoleValues[] = {"system", "user", "assistant", "tool"};
const char *const kTranscribeFormats[] = {"text", "json", "verbose_json", "srt", "vtt"};
const char *const kSpeakFormats[] = {"wav", "pcm", "flac", "aac"};

/* Reads typed tool arguments. JSON null counts as absent. The first type/range failure sticks. */
class Args
{
public:
	explicit Args(const JsonValue &args) : args_(args) {}

	const std::string &error() const
	{
		return err_;
	}
	bool ok() const
	{
		return err_.empty();
	}

	const JsonValue *get(const char *key) const
	{
		const JsonValue *v = args_.find(key);
		return (v && !v->is_null()) ? v : nullptr;
	}

	bool req_string(const char *key, std::string &out)
	{
		const JsonValue *v = get(key);
		if (!v)
			return fail(std::string("'") + key + "' is required");
		return opt_string(key, out, true);
	}

	bool opt_string(const char *key, std::string &out, bool non_empty = false)
	{
		const JsonValue *v = get(key);
		if (!v)
			return ok();
		if (!v->is_string())
			return fail(std::string("'") + key + "' must be a string");
		if (non_empty && v->as_string().empty())
			return fail(std::string("'") + key + "' must be a non-empty string");
		out = v->as_string();
		return true;
	}

	bool opt_bool(const char *key, bool &out)
	{
		const JsonValue *v = get(key);
		if (!v)
			return ok();
		if (!v->is_bool())
			return fail(std::string("'") + key + "' must be a boolean");
		out = v->as_bool();
		return true;
	}

	bool opt_int(const char *key, int64_t min_v, int64_t max_v, std::optional<int64_t> &out)
	{
		const JsonValue *v = get(key);
		if (!v)
			return ok();
		int64_t n = 0;
		if (v->is_int()) {
			n = v->as_int();
		} else if (v->is_number() && std::isfinite(v->as_double()) &&
		           v->as_double() == std::floor(v->as_double())) {
			n = v->as_int();
		} else {
			return fail(std::string("'") + key + "' must be an integer");
		}
		if (n < min_v || n > max_v) {
			return fail(std::string("'") + key + "' must be between " +
			            std::to_string(min_v) + " and " + std::to_string(max_v));
		}
		out = n;
		return true;
	}

	bool opt_number(const char *key, double min_v, double max_v, std::optional<double> &out)
	{
		const JsonValue *v = get(key);
		if (!v)
			return ok();
		if (!v->is_number() || !std::isfinite(v->as_double()))
			return fail(std::string("'") + key + "' must be a number");
		const double d = v->as_double();
		if (d < min_v || d > max_v) {
			char buf[96];
			std::snprintf(buf, sizeof(buf), "' must be between %g and %g", min_v,
			              max_v);
			return fail(std::string("'") + key + buf);
		}
		out = d;
		return true;
	}

	/* Optional string restricted to `allowed`; out is left untouched when absent. */
	bool opt_enum(const char *key, std::span<const std::string_view> allowed, std::string &out)
	{
		std::string v;
		if (!opt_string(key, v))
			return false;
		if (v.empty() && !get(key))
			return true;
		for (std::string_view a : allowed) {
			if (v == a) {
				out = v;
				return true;
			}
		}
		std::string list;
		for (std::string_view a : allowed) {
			if (!list.empty())
				list += "|";
			list.append(a);
		}
		return fail(std::string("'") + key + "' must be one of " + list);
	}

	template <size_t N>
	bool opt_enum(const char *key, const char *const (&allowed)[N], std::string &out)
	{
		std::string_view views[N];
		for (size_t i = 0u; i < N; ++i)
			views[i] = allowed[i];
		return opt_enum(key, std::span<const std::string_view>(views, N), out);
	}

	bool fail(std::string msg)
	{
		if (err_.empty())
			err_ = std::move(msg);
		return false;
	}

private:
	const JsonValue &args_;
	std::string err_;
};

McpToolResult invalid_args(const McpContext &c, const Args &a)
{
	return tool_error(c, "invalid arguments: " + a.error());
}

/* ---------------------------------------------------------------------------------------------
 * JSON schema helpers
 * ------------------------------------------------------------------------------------------- */

JsonValue sp_typed(const char *type, const char *desc)
{
	JsonValue o = JsonValue::make_object();
	o["type"] = type;
	o["description"] = desc;
	return o;
}

JsonValue sp_string(const char *desc)
{
	return sp_typed("string", desc);
}

JsonValue sp_bool(const char *desc)
{
	return sp_typed("boolean", desc);
}

JsonValue sp_int(const char *desc, int64_t minimum)
{
	JsonValue o = sp_typed("integer", desc);
	o["minimum"] = minimum;
	return o;
}

JsonValue sp_number(const char *desc, double minimum, double maximum)
{
	JsonValue o = sp_typed("number", desc);
	o["minimum"] = minimum;
	o["maximum"] = maximum;
	return o;
}

JsonValue sp_enum(const char *desc, std::span<const std::string_view> values)
{
	JsonValue o = sp_typed("string", desc);
	JsonValue arr = JsonValue::make_array();
	for (std::string_view v : values)
		arr.push_back(JsonValue(std::string(v)));
	o["enum"] = std::move(arr);
	return o;
}

template <size_t N> JsonValue sp_enum(const char *desc, const char *const (&values)[N])
{
	std::string_view views[N];
	for (size_t i = 0u; i < N; ++i)
		views[i] = values[i];
	return sp_enum(desc, std::span<const std::string_view>(views, N));
}

JsonValue sp_object(const char *desc)
{
	return sp_typed("object", desc);
}

using SchemaProps = std::vector<std::pair<std::string, JsonValue>>;

JsonValue make_schema(SchemaProps props, std::initializer_list<const char *> required = {})
{
	JsonValue p = JsonValue::make_object();
	for (auto &kv : props)
		p[kv.first] = std::move(kv.second);
	JsonValue s = JsonValue::make_object();
	s["type"] = "object";
	s["properties"] = std::move(p);
	if (required.size() > 0u) {
		JsonValue req = JsonValue::make_array();
		for (const char *r : required)
			req.push_back(JsonValue(r));
		s["required"] = std::move(req);
	}
	s["additionalProperties"] = false;
	return s;
}

/* ---------------------------------------------------------------------------------------------
 * HTTP helpers
 * ------------------------------------------------------------------------------------------- */

struct HttpResult {
	int rc = 0;
	HttpResponse resp;
	std::string err;

	bool ok() const
	{
		return rc == 0 && resp.status >= 200 && resp.status < 300;
	}
};

HttpRequestOptions make_http_opts(const McpContext &c, int timeout_ms)
{
	HttpRequestOptions o;
	o.timeout_ms = timeout_ms;
	o.bearer_token = c.opts.api_key;
	o.cancel_flag = &g_mcp_stop;
	return o;
}

HttpResult do_get(const McpContext &c, const std::string &path, int timeout_ms)
{
	HttpResult r;
	r.rc = c.ops.http_get(c.opts.url + path, make_http_opts(c, timeout_ms), r.resp, &r.err);
	return r;
}

HttpResult do_post_json(const McpContext &c, const std::string &path, const JsonValue &body,
                        int timeout_ms)
{
	HttpResult r;
	r.rc = c.ops.http_post_json(c.opts.url + path, json_stringify(body),
	                            make_http_opts(c, timeout_ms), r.resp, &r.err);
	return r;
}

/* Message for a transport-level failure (no HTTP response was obtained). */
std::string transport_error(const McpContext &c, const std::string &path, const HttpResult &r)
{
	const std::string detail = r.err.empty() ? errno_text(r.rc) : r.err;
	if (r.rc == -ECONNREFUSED || r.rc == -ENOENT || r.rc == -ETIMEDOUT) {
		return std::string(r.rc == -ETIMEDOUT ? "timed out waiting for" : "cannot reach") +
		       " Cinder server at " + c.opts.url + " (" + detail +
		       "); start 'cinder serve <model>' (or 'cinder serve --router') or pass "
		       "'--url <URL>'";
	}
	return "request to " + c.opts.url + path + " failed: " + detail;
}

/* Message for a non-2xx HTTP status, preferring the server's own error message. */
std::string status_error(const std::string &path, const HttpResponse &resp)
{
	std::string msg = path + " returned HTTP " + std::to_string(resp.status);
	JsonValue j;
	std::string detail;
	if (json_parse(resp.body, j) == 0 && j.is_object()) {
		if (const JsonValue *e = j.find("error")) {
			if (e->is_string()) {
				detail = e->as_string();
			} else if (e->is_object()) {
				if (const JsonValue *m = e->find("message"); m && m->is_string())
					detail = m->as_string();
			}
		}
		if (detail.empty()) {
			if (const JsonValue *m = j.find("message"); m && m->is_string())
				detail = m->as_string();
		}
	}
	if (detail.empty())
		detail = truncate_text(resp.body, kErrorExcerptBytes);
	if (!detail.empty())
		msg += ": " + detail;
	if (resp.status == 401 || resp.status == 403)
		msg += " (check --api-key / $CINDER_API_KEY)";
	return msg;
}

/* Any failure (transport or status) for a call that needed a 2xx reply. */
std::string call_error(const McpContext &c, const std::string &path, const HttpResult &r)
{
	return r.rc != 0 ? transport_error(c, path, r) : status_error(path, r.resp);
}

/* POST JSON and require a 2xx JSON-object reply. */
bool server_json_call(const McpContext &c, const std::string &path, const JsonValue &body,
                      JsonValue &out, std::string &err)
{
	const HttpResult r = do_post_json(c, path, body, c.opts.timeout_ms);
	if (!r.ok()) {
		err = call_error(c, path, r);
		return false;
	}
	std::string perr;
	if (json_parse(r.resp.body, out, &perr) != 0 || !out.is_object()) {
		err = path + " returned a non-JSON-object response";
		return false;
	}
	return true;
}

/* JSON body when parseable, else the (truncated) text. */
JsonValue body_value(const std::string &body)
{
	JsonValue j;
	if (json_parse(body, j) == 0)
		return j;
	return JsonValue(truncate_text(body, kTextExcerptBytes));
}

/* True when a 404 means "this server has no such route" (not "no such model" on a router). */
bool is_route_missing(const HttpResult &r)
{
	if (r.rc != 0 || r.resp.status != 404)
		return false;
	JsonValue j;
	if (json_parse(r.resp.body, j) == 0 && j.is_object()) {
		if (const JsonValue *e = j.find("error"); e && e->is_object()) {
			if (const JsonValue *code = e->find("code");
			    code && code->is_string() && code->as_string() == "model_not_found")
				return false;
		}
	}
	return true;
}

/* ---------------------------------------------------------------------------------------------
 * Resource / diagnostics payloads
 * ------------------------------------------------------------------------------------------- */

JsonValue cached_model_json(const CachedModel &m)
{
	JsonValue o = JsonValue::make_object();
	o["id"] = m.id;
	o["dir_name"] = m.dir_name;
	o["format"] = m.format;
	o["weight_format"] = m.weight_format;
	o["entry_path"] = m.entry_path;
	o["revision"] = m.revision;
	o["total_bytes"] = static_cast<int64_t>(m.total_bytes);
	o["pulled_at"] = m.pulled_at;
	return o;
}

JsonValue build_models_payload(const McpContext &c, bool include_remote)
{
	JsonValue root = JsonValue::make_object();
	root["models_dir"] = c.opts.models_dir;
	JsonValue cached = JsonValue::make_array();
	for (const CachedModel &m : c.ops.list_models(c.opts.models_dir))
		cached.push_back(cached_model_json(m));
	root["cached"] = std::move(cached);
	root["server_url"] = c.opts.url;
	if (!include_remote)
		return root;

	JsonValue served = JsonValue::make_array();
	const HttpResult r = do_get(c, "/v1/models", std::min(c.opts.timeout_ms, kProbeTimeoutMs));
	root["server_reachable"] = (r.rc == 0);
	if (r.rc != 0) {
		root["server_error"] = transport_error(c, "/v1/models", r);
	} else if (!r.ok()) {
		root["server_error"] = status_error("/v1/models", r.resp);
	} else {
		JsonValue j;
		if (json_parse(r.resp.body, j) == 0) {
			const JsonValue *data = j.is_object() ? j.find("data") : &j;
			if (data && data->is_array())
				served = *data;
		}
	}
	root["served"] = std::move(served);
	return root;
}

/* Value of a probed endpoint: parsed JSON / text on 2xx, {"http_status", "error"} otherwise. */
JsonValue endpoint_value(const HttpResult &r)
{
	if (r.ok())
		return body_value(r.resp.body);
	JsonValue o = JsonValue::make_object();
	o["http_status"] = static_cast<int64_t>(r.resp.status);
	o["error"] = truncate_text(r.resp.body, kErrorExcerptBytes);
	return o;
}

JsonValue build_status_payload(const McpContext &c)
{
	JsonValue root = JsonValue::make_object();

	HardwareProfile hw = c.ops.probe_hardware(false);
	normalize_hardware_profile(hw);
	JsonValue hwo = JsonValue::make_object();
	hwo["host_ram_bytes"] = static_cast<int64_t>(hw.host_ram_bytes);
	hwo["metal_working_set_bytes"] = static_cast<int64_t>(hw.metal_working_set_bytes);
	hwo["hip_available"] = hw.hip_available;
	hwo["hip_vram_total_bytes"] = static_cast<int64_t>(hw.hip_vram_total_bytes);
	hwo["hip_vram_free_bytes"] = static_cast<int64_t>(hw.hip_vram_free_bytes);
	hwo["hip_dart_pool_bytes"] = static_cast<int64_t>(hw.hip_dart_pool_bytes);
	hwo["cuda_available"] = hw.cuda_available;
	hwo["cuda_vram_total_bytes"] = static_cast<int64_t>(hw.cuda_vram_total_bytes);
	hwo["cuda_vram_free_bytes"] = static_cast<int64_t>(hw.cuda_vram_free_bytes);
	JsonValue egpus = JsonValue::make_array();
	for (const auto &g : hw.external_gpus) {
		JsonValue ge = JsonValue::make_object();
		ge["id"] = g.id;
		ge["kind"] = fit_gpu_choice_name(g.kind);
		ge["device_index"] = static_cast<int64_t>(g.device_index);
		if (!g.name.empty())
			ge["name"] = g.name;
		ge["online"] = g.online;
		ge["vram_total_bytes"] = static_cast<int64_t>(g.vram_total_bytes);
		ge["vram_free_bytes"] = static_cast<int64_t>(g.vram_free_bytes);
		egpus.push_back(std::move(ge));
	}
	hwo["external_gpus"] = std::move(egpus);
	root["hardware"] = std::move(hwo);

	const std::string sock = default_socket_path();
	DaemonTelemetry tel;
	const int drc = c.ops.probe_daemon(sock, &tel, 1000);
	JsonValue dmn = JsonValue::make_object();
	dmn["socket"] = sock;
	dmn["daemon_online"] = (drc == 0);
	if (drc == 0) {
		dmn["product_name"] = tel.product_name;
		dmn["pci_id"] = tel.pci_id;
		dmn["gfx_target"] = tel.gfx_target;
		if (tel.has_temp)
			dmn["gpu_temp_c"] = tel.gpu_temp_c;
		if (tel.has_mem) {
			dmn["vram_used_bytes"] = static_cast<int64_t>(tel.vram_used_bytes);
			dmn["vram_total_bytes"] = static_cast<int64_t>(tel.vram_total_bytes);
		}
		dmn["dart_used_bytes"] = static_cast<int64_t>(tel.dart_used_bytes);
		dmn["dart_pool_bytes"] = static_cast<int64_t>(tel.dart_pool_bytes);
		dmn["active_clients"] = static_cast<int64_t>(tel.active_clients);
	} else {
		dmn["error"] = format_daemon_unavailable_error(sock, drc);
	}
	root["macrdnad"] = std::move(dmn);

	JsonValue srv = JsonValue::make_object();
	srv["url"] = c.opts.url;
	const int probe_ms = std::min(c.opts.timeout_ms, kProbeTimeoutMs);
	const HttpResult health = do_get(c, "/health", probe_ms);
	srv["reachable"] = (health.rc == 0);
	if (health.rc != 0) {
		srv["error"] = transport_error(c, "/health", health);
		srv["health"] = JsonValue(nullptr);
		srv["status"] = JsonValue(nullptr);
	} else {
		srv["health"] = endpoint_value(health);
		srv["status"] = endpoint_value(do_get(c, "/v1/status", probe_ms));
	}
	root["server"] = std::move(srv);
	return root;
}

/* ---------------------------------------------------------------------------------------------
 * Local file helpers (transcribe input, speak output)
 * ------------------------------------------------------------------------------------------- */

/* Read a regular, non-empty file of at most max_bytes. O_NONBLOCK keeps a FIFO from hanging open(). */
int read_regular_file_bounded(const std::string &path, uint64_t max_bytes, std::string &out,
                              std::string &err)
{
	out.clear();
	if (path.empty() || path.find('\0') != std::string::npos) {
		err = "audio_path must be a non-empty path";
		return -EINVAL;
	}
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0) {
		const int e = errno;
		err = "cannot open '" + path + "': " + std::strerror(e);
		return -e;
	}
	struct stat st = {};
	if (::fstat(fd, &st) != 0) {
		const int e = errno;
		::close(fd);
		err = "cannot stat '" + path + "': " + std::strerror(e);
		return -e;
	}
	if (S_ISDIR(st.st_mode)) {
		::close(fd);
		err = "audio_path is a directory: " + path;
		return -EISDIR;
	}
	if (!S_ISREG(st.st_mode)) {
		::close(fd);
		err = "audio_path is not a regular file: " + path;
		return -EINVAL;
	}
	if (st.st_size <= 0) {
		::close(fd);
		err = "audio file is empty: " + path;
		return -EINVAL;
	}
	if (static_cast<uint64_t>(st.st_size) > max_bytes) {
		::close(fd);
		err = "audio file is " + std::to_string(static_cast<uint64_t>(st.st_size)) +
		      " bytes, larger than the " + std::to_string(max_bytes) + " byte limit";
		return -E2BIG;
	}
	const size_t want = static_cast<size_t>(st.st_size);
	out.resize(want);
	size_t got = 0u;
	while (got < want) {
		const ssize_t n = ::read(fd, &out[got], want - got);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			::close(fd);
			out.clear();
			err = "failed reading '" + path + "': " + std::strerror(e);
			return -e;
		}
		if (n == 0)
			break;
		got += static_cast<size_t>(n);
	}
	::close(fd);
	if (got != want) {
		out.clear();
		err = "audio file changed while reading: " + path;
		return -EIO;
	}
	return 0;
}

/*
 * Atomically write `data` to `path`: refuse an existing directory, symlink or non-regular file,
 * stage into a 0600 O_EXCL|O_NOFOLLOW temp file in the same directory, fsync, then rename().
 */
int write_audio_file_atomic(const std::string &path, std::string_view data, std::string &err)
{
	if (path.empty() || path.find('\0') != std::string::npos) {
		err = "output_path must be a non-empty path";
		return -EINVAL;
	}
	struct stat lst = {};
	if (::lstat(path.c_str(), &lst) == 0) {
		if (S_ISLNK(lst.st_mode)) {
			err = "refusing to write through a symlink: " + path;
			return -ELOOP;
		}
		if (S_ISDIR(lst.st_mode)) {
			err = "output_path is a directory: " + path;
			return -EISDIR;
		}
		if (!S_ISREG(lst.st_mode)) {
			err = "output_path exists and is not a regular file: " + path;
			return -EINVAL;
		}
	} else if (errno != ENOENT) {
		const int e = errno;
		err = "cannot stat '" + path + "': " + std::strerror(e);
		return -e;
	}

	const size_t slash = path.find_last_of('/');
	const std::string dir = slash == std::string::npos ? "."
	                        : slash == 0u              ? "/"
	                                                   : path.substr(0u, slash);
	const std::string base = slash == std::string::npos ? path : path.substr(slash + 1u);
	if (base.empty() || base == "." || base == "..") {
		err = "output_path must name a file: " + path;
		return -EINVAL;
	}

	static std::atomic<uint32_t> counter{0u};
	std::string tmp;
	int fd = -1;
	for (int attempt = 0; attempt < 16; ++attempt) {
		const uint64_t nonce = static_cast<uint64_t>(
			std::chrono::steady_clock::now().time_since_epoch().count());
		tmp = dir + (dir == "/" ? "" : "/") + ".cinder-speak." +
		      std::to_string(static_cast<long>(::getpid())) + "." +
		      std::to_string(counter.fetch_add(1u)) + "." +
		      std::to_string(nonce & 0xFFFFu) + ".tmp";
		fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
		            0600);
		if (fd >= 0)
			break;
		if (errno != EEXIST) {
			const int e = errno;
			err = "cannot create temp file in '" + dir + "': " + std::strerror(e);
			return -e;
		}
	}
	if (fd < 0) {
		err = "cannot create a unique temp file in '" + dir + "'";
		return -EEXIST;
	}

	int rc = 0;
	size_t off = 0u;
	while (off < data.size()) {
		const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			rc = -errno;
			break;
		}
		off += static_cast<size_t>(n);
	}
	if (rc == 0 && ::fsync(fd) != 0)
		rc = -errno;
	if (::close(fd) != 0 && rc == 0)
		rc = -errno;
	if (rc == 0 && ::rename(tmp.c_str(), path.c_str()) != 0)
		rc = -errno;
	if (rc != 0) {
		(void)::unlink(tmp.c_str());
		err = "failed writing '" + path + "': " + std::strerror(-rc);
		return rc;
	}
	return 0;
}

std::string base64_encode(std::string_view bytes)
{
	static const char kAlphabet[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((bytes.size() + 2u) / 3u) * 4u);
	size_t i = 0u;
	for (; i + 3u <= bytes.size(); i += 3u) {
		const uint32_t v =
			(static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
			(static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1u])) << 8) |
			static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 2u]));
		out.push_back(kAlphabet[(v >> 18) & 0x3F]);
		out.push_back(kAlphabet[(v >> 12) & 0x3F]);
		out.push_back(kAlphabet[(v >> 6) & 0x3F]);
		out.push_back(kAlphabet[v & 0x3F]);
	}
	const size_t rem = bytes.size() - i;
	if (rem == 1u) {
		const uint32_t v = static_cast<uint32_t>(static_cast<unsigned char>(bytes[i]))
		                   << 16;
		out.push_back(kAlphabet[(v >> 18) & 0x3F]);
		out.push_back(kAlphabet[(v >> 12) & 0x3F]);
		out += "==";
	} else if (rem == 2u) {
		const uint32_t v =
			(static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
			(static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1u])) << 8);
		out.push_back(kAlphabet[(v >> 18) & 0x3F]);
		out.push_back(kAlphabet[(v >> 12) & 0x3F]);
		out.push_back(kAlphabet[(v >> 6) & 0x3F]);
		out.push_back('=');
	}
	return out;
}

std::string basename_of(const std::string &path)
{
	const size_t slash = path.find_last_of('/');
	return slash == std::string::npos ? path : path.substr(slash + 1u);
}

/* ---------------------------------------------------------------------------------------------
 * Tool handlers
 * ------------------------------------------------------------------------------------------- */

McpToolResult tool_list_models(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	bool include_remote = true;
	a.opt_bool("include_remote", include_remote);
	if (!a.ok())
		return invalid_args(*c, a);
	return tool_json(*c, build_models_payload(*c, include_remote));
}

McpToolResult tool_model_info(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string model, mode, policy, kv_type;
	std::optional<int64_t> context_len;
	a.req_string("model", model);
	a.opt_enum("mode", canonical_exec_mode_names_with_auto(), mode);
	a.opt_enum("auto_policy", canonical_auto_policy_names(), policy);
	a.opt_int("context_len", 0, 0xFFFFFFFFll, context_len);
	a.opt_enum("kv_type", canonical_kv_type_names(), kv_type);
	if (!a.ok())
		return invalid_args(*c, a);

	FitRequest freq;
	if (!policy.empty())
		(void)parse_auto_policy_name(policy, freq.policy);
	if (!mode.empty() && mode != "auto") {
		freq.mode_explicit = true;
		(void)parse_exec_mode(mode, freq.explicit_mode);
	}
	if (context_len)
		freq.requested_context_len = static_cast<uint32_t>(*context_len);
	if (!kv_type.empty()) {
		KvCacheType kv = KvCacheType::F16;
		(void)parse_kv_cache_type(kv_type, kv);
		freq.kv_type_k = kv;
		freq.kv_type_v = kv;
	}

	const std::string resolved = c->ops.resolve_model(model, c->opts.models_dir);
	if (resolved.empty())
		return tool_error(*c, "model not found locally or in cache: " + model);

	HardwareProfile hw =
		c->ops.probe_hardware(!freq.mode_explicit && freq.policy == AutoPolicy::MetalOnly);
	const AutoPolicy gate_policy =
		!freq.mode_explicit ? freq.policy
				    : (fit_request_needs_cuda(freq) ? AutoPolicy::CudaFirst
	                                                            : AutoPolicy::HipFirst);
	enforce_single_egpu_gate(hw, gate_policy, false);
	ModelFootprint fp;
	std::string ferr;
	if (inspect_model_footprint(resolved, freq.kv_type_k, freq.kv_type_v, fp, &ferr) != 0)
		return tool_error(*c, "cannot inspect model '" + model + "': " + ferr);
	const FitPlan plan = plan_model_fit(fp, hw, freq);

	JsonValue out;
	if (json_parse(format_fit_plan_json(fp, hw, plan), out) != 0 || !out.is_object())
		return tool_error(*c, "internal error: unparseable fit plan");
	out["model_id"] = model;
	out["resolved_path"] = resolved;
	return tool_json(*c, std::move(out));
}

McpToolResult tool_status(const CtxPtr &c, const JsonValue &)
{
	return tool_json(*c, build_status_payload(*c));
}

McpToolResult tool_doctor(const CtxPtr &c, const JsonValue &)
{
	const std::vector<DoctorCheck> checks =
		run_doctor_checks(c->paths, default_socket_path(), c->ops.make_doctor_probes());
	JsonValue out;
	if (json_parse(format_doctor_json(checks), out) != 0 || !out.is_object())
		return tool_error(*c, "internal error: unparseable doctor report");
	return tool_json(*c, std::move(out));
}

/* Model for a request that omitted one: the first entry of GET /v1/models, else "". */
int resolve_default_model(const McpContext &c, std::string &model, std::string &err)
{
	model.clear();
	const HttpResult r = do_get(c, "/v1/models", std::min(c.opts.timeout_ms, kProbeTimeoutMs));
	if (r.rc != 0) {
		err = transport_error(c, "/v1/models", r);
		return r.rc;
	}
	if (!r.ok())
		return 0;
	JsonValue j;
	if (json_parse(r.resp.body, j) != 0 || !j.is_object())
		return 0;
	const JsonValue *data = j.find("data");
	if (data && data->is_array() && !data->as_array().empty()) {
		if (const JsonValue *id = data->as_array()[0].find("id"); id && id->is_string())
			model = id->as_string();
	}
	return 0;
}

bool is_chat_role(const std::string &role)
{
	for (const char *r : kRoleValues) {
		if (role == r)
			return true;
	}
	return false;
}

McpToolResult tool_chat(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string model, prompt, system, effort;
	std::optional<double> temperature, top_p;
	std::optional<int64_t> max_tokens;
	a.opt_string("model", model);
	a.opt_string("prompt", prompt, true);
	a.opt_string("system", system);
	a.opt_number("temperature", 0.0, 2.0, temperature);
	a.opt_number("top_p", 0.0, 1.0, top_p);
	a.opt_int("max_tokens", 1, 0x7FFFFFFFll, max_tokens);
	a.opt_enum("reasoning_effort", kEffortValues, effort);
	if (!a.ok())
		return invalid_args(*c, a);

	const JsonValue *msgs = a.get("messages");
	const JsonValue *schema = a.get("json_schema");
	if (msgs && !prompt.empty())
		return tool_error(
			*c, "invalid arguments: pass either 'messages' or 'prompt', not both");
	if (!msgs && prompt.empty())
		return tool_error(*c, "invalid arguments: 'messages' or 'prompt' is required");
	if (schema && !schema->is_object())
		return tool_error(*c, "invalid arguments: 'json_schema' must be an object");

	JsonValue messages = JsonValue::make_array();
	if (!system.empty()) {
		JsonValue m = JsonValue::make_object();
		m["role"] = "system";
		m["content"] = system;
		messages.push_back(std::move(m));
	}
	if (msgs) {
		if (!msgs->is_array() || msgs->as_array().empty())
			return tool_error(
				*c, "invalid arguments: 'messages' must be a non-empty array");
		size_t idx = 0u;
		for (const JsonValue &m : msgs->as_array()) {
			const JsonValue *role = m.find("role");
			const JsonValue *content = m.find("content");
			const bool role_ok =
				role && role->is_string() && is_chat_role(role->as_string());
			if (!role_ok || !content || !content->is_string()) {
				const std::string where = "messages[" + std::to_string(idx) + "]";
				return tool_error(*c, "invalid arguments: " + where + " must be " +
				                              "{role: system|user|assistant|tool, "
				                              "content: string}");
			}
			JsonValue e = JsonValue::make_object();
			e["role"] = role->as_string();
			e["content"] = content->as_string();
			messages.push_back(std::move(e));
			++idx;
		}
	} else {
		JsonValue m = JsonValue::make_object();
		m["role"] = "user";
		m["content"] = prompt;
		messages.push_back(std::move(m));
	}

	if (model.empty()) {
		std::string derr;
		if (resolve_default_model(*c, model, derr) != 0)
			return tool_error(*c, derr);
	}

	JsonValue body = JsonValue::make_object();
	body["model"] = model;
	body["messages"] = std::move(messages);
	body["stream"] = false;
	if (temperature)
		body["temperature"] = *temperature;
	if (top_p)
		body["top_p"] = *top_p;
	if (max_tokens)
		body["max_tokens"] = *max_tokens;
	if (!effort.empty())
		body["reasoning_effort"] = effort;
	if (schema) {
		JsonValue js = JsonValue::make_object();
		js["name"] = "response";
		js["strict"] = true;
		js["schema"] = *schema;
		JsonValue rf = JsonValue::make_object();
		rf["type"] = "json_schema";
		rf["json_schema"] = std::move(js);
		body["response_format"] = std::move(rf);
	}

	JsonValue resp;
	std::string err;
	if (!server_json_call(*c, "/v1/chat/completions", body, resp, err))
		return tool_error(*c, err);

	JsonValue out = JsonValue::make_object();
	const JsonValue *rm = resp.find("model");
	out["model"] = (rm && rm->is_string()) ? rm->as_string() : model;
	std::string content;
	std::string finish;
	std::string reasoning;
	bool has_reasoning = false;
	if (const JsonValue *choices = resp.find("choices");
	    choices && choices->is_array() && !choices->as_array().empty()) {
		const JsonValue &ch = choices->as_array()[0];
		if (const JsonValue *fr = ch.find("finish_reason"); fr && fr->is_string())
			finish = fr->as_string();
		if (const JsonValue *msg = ch.find("message"); msg && msg->is_object()) {
			if (const JsonValue *ct = msg->find("content"); ct && ct->is_string())
				content = ct->as_string();
			for (const char *key : {"reasoning_content", "reasoning"}) {
				if (const JsonValue *rc = msg->find(key); rc && rc->is_string()) {
					reasoning = rc->as_string();
					has_reasoning = true;
					break;
				}
			}
		}
	}
	out["content"] = content;
	if (has_reasoning)
		out["reasoning_content"] = reasoning;
	out["finish_reason"] = finish;
	if (const JsonValue *u = resp.find("usage"); u && u->is_object())
		out["usage"] = *u;
	return tool_json(*c, std::move(out));
}

McpToolResult tool_embed(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string model;
	std::optional<int64_t> dimensions;
	a.opt_string("model", model);
	a.opt_int("dimensions", 1, 0x7FFFFFFFll, dimensions);
	if (!a.ok())
		return invalid_args(*c, a);
	const JsonValue *input = a.get("input");
	if (!input)
		return tool_error(*c, "invalid arguments: 'input' is required");
	if (input->is_array()) {
		if (input->as_array().empty())
			return tool_error(*c,
			                  "invalid arguments: 'input' must not be an empty array");
		for (const JsonValue &e : input->as_array()) {
			if (!e.is_string())
				return tool_error(
					*c, "invalid arguments: 'input' must be a string or an "
					    "array of strings");
		}
	} else if (!input->is_string()) {
		return tool_error(
			*c, "invalid arguments: 'input' must be a string or an array of strings");
	}

	JsonValue body = JsonValue::make_object();
	if (!model.empty())
		body["model"] = model;
	body["input"] = *input;
	if (dimensions)
		body["dimensions"] = *dimensions;

	JsonValue resp;
	std::string err;
	if (!server_json_call(*c, "/v1/embeddings", body, resp, err))
		return tool_error(*c, err);
	return tool_json(*c, std::move(resp));
}

bool has_relevance_score(const JsonValue &r)
{
	const JsonValue *s = r.find("relevance_score");
	return s && s->is_number();
}

bool more_relevant(const JsonValue &x, const JsonValue &y)
{
	return x.find("relevance_score")->as_double() > y.find("relevance_score")->as_double();
}

McpToolResult tool_rerank(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string model, query;
	std::optional<int64_t> top_n;
	a.opt_string("model", model);
	a.req_string("query", query);
	a.opt_int("top_n", 1, 0x7FFFFFFFll, top_n);
	if (!a.ok())
		return invalid_args(*c, a);
	const JsonValue *docs = a.get("documents");
	if (!docs || !docs->is_array() || docs->as_array().empty())
		return tool_error(*c, "invalid arguments: 'documents' must be a non-empty array of "
		                      "strings");
	for (const JsonValue &d : docs->as_array()) {
		if (!d.is_string())
			return tool_error(
				*c, "invalid arguments: 'documents' must be a non-empty array "
				    "of strings");
	}

	JsonValue body = JsonValue::make_object();
	if (!model.empty())
		body["model"] = model;
	body["query"] = query;
	body["documents"] = *docs;
	if (top_n)
		body["top_n"] = *top_n;

	JsonValue resp;
	std::string err;
	if (!server_json_call(*c, "/v1/rerank", body, resp, err))
		return tool_error(*c, err);
	if (JsonValue *results = resp.find("results") ? &resp["results"] : nullptr;
	    results && results->is_array()) {
		auto &arr = results->as_array();
		if (std::all_of(arr.begin(), arr.end(), has_relevance_score))
			std::stable_sort(arr.begin(), arr.end(), more_relevant);
	}
	return tool_json(*c, std::move(resp));
}

McpToolResult tool_transcribe(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	TranscribeCliOptions topts;
	std::string format = "json";
	std::optional<double> temperature;
	a.req_string("audio_path", topts.audio_path);
	a.opt_string("model", topts.model);
	a.opt_string("language", topts.language);
	a.opt_string("prompt", topts.prompt);
	a.opt_bool("translate", topts.translate);
	a.opt_enum("format", kTranscribeFormats, format);
	a.opt_number("temperature", 0.0, 1.0, temperature);
	if (!a.ok())
		return invalid_args(*c, a);
	topts.format = format;
	if (temperature)
		topts.temperature = static_cast<float>(*temperature);

	std::string audio;
	std::string err;
	if (read_regular_file_bounded(topts.audio_path, kDefaultMaxAudioBytes, audio, err) != 0)
		return tool_error(*c, err);

	std::string content_type;
	std::string body;
	if (build_multipart_audio_request(topts, basename_of(topts.audio_path), audio, content_type,
	                                  body, &err) != 0)
		return tool_error(*c, "cannot build upload: " + err);
	audio.clear();
	audio.shrink_to_fit();

	const std::string path =
		topts.translate ? "/v1/audio/translations" : "/v1/audio/transcriptions";
	HttpResult r;
	r.rc = c->ops.http_post_raw(c->opts.url + path, content_type, body,
	                            make_http_opts(*c, c->opts.timeout_ms), r.resp, &r.err);
	if (!r.ok())
		return tool_error(*c, call_error(*c, path, r));

	if (format == "json" || format == "verbose_json") {
		JsonValue j;
		if (json_parse(r.resp.body, j) == 0 && j.is_object())
			return tool_json(*c, std::move(j));
	}
	JsonValue out = JsonValue::make_object();
	out["text"] = r.resp.body;
	return tool_json(*c, std::move(out));
}

McpToolResult tool_speak(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string text, voice = "alloy", format = "wav", language, instructions, model,
			  output_path;
	std::optional<double> speed;
	a.req_string("text", text);
	a.opt_string("model", model);
	a.opt_string("voice", voice, true);
	a.opt_enum("format", kSpeakFormats, format);
	a.opt_number("speed", 0.25, 4.0, speed);
	a.opt_string("language", language);
	a.opt_string("instructions", instructions);
	a.opt_string("output_path", output_path, true);
	if (!a.ok())
		return invalid_args(*c, a);
	if (text.size() > kDefaultMaxTtsChars) {
		return tool_error(*c, "invalid arguments: 'text' exceeds " +
		                              std::to_string(kDefaultMaxTtsChars) + " characters");
	}
	if (!output_path.empty() && c->read_only)
		return tool_error(*c, "output_path is disabled in --read-only mode");

	TtsAudioFormat fmt = TtsAudioFormat::Wav;
	(void)parse_tts_audio_format(format, fmt);
	const std::string mime = tts_audio_mime_type(fmt);

	SpeakCliOptions sopts;
	sopts.model = model;
	sopts.voice = voice;
	sopts.format = format;
	if (speed)
		sopts.speed = static_cast<float>(*speed);
	if (!language.empty())
		sopts.language = language;
	sopts.instructions = instructions;

	const std::string path = "/v1/audio/speech";
	HttpResult r;
	r.rc = c->ops.http_post_json(c->opts.url + path,
	                             json_stringify(build_speech_request_json(sopts, text)),
	                             make_http_opts(*c, c->opts.timeout_ms), r.resp, &r.err);
	if (!r.ok())
		return tool_error(*c, call_error(*c, path, r));
	const std::string &audio = r.resp.body;
	if (audio.empty())
		return tool_error(*c, "server returned an empty audio response");

	JsonValue out = JsonValue::make_object();
	out["bytes"] = static_cast<int64_t>(audio.size());
	out["format"] = format;
	out["mime_type"] = mime;
	if (!output_path.empty()) {
		std::string werr;
		if (write_audio_file_atomic(output_path, audio, werr) != 0)
			return tool_error(*c, werr);
		out["output_path"] = output_path;
		return tool_json(*c, std::move(out));
	}
	if (audio.size() > kMcpMaxInlineAudioBytes) {
		return tool_error(*c,
		                  "synthesized audio is " + std::to_string(audio.size()) +
		                          " bytes, larger than the " +
		                          std::to_string(kMcpMaxInlineAudioBytes) +
		                          " byte inline limit; pass 'output_path' to save it to a "
		                          "file instead");
	}
	/* Redact metadata before attaching locally base64-encoded binary audio so short
	 * base64-alphabet API keys cannot corrupt the audio payload while server replies
	 * remain fully scrubbed everywhere. */
	redact_json(*c, out);
	out["audio_base64"] = base64_encode(audio);
	McpToolResult res;
	res.text = json_stringify(out);
	res.structured = std::move(out);
	return res;
}

McpToolResult tool_load_model(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string model;
	a.req_string("model", model);
	if (!a.ok())
		return invalid_args(*c, a);

	JsonValue body = JsonValue::make_object();
	body["model"] = model;
	HttpResult r = do_post_json(*c, "/v1/models/load", body, c->opts.timeout_ms);
	std::string endpoint = "/v1/models/load";
	if (is_route_missing(r)) {
		/* Single-model cinder-serve: an empty generate with keep_alive -1 wakes a causal
		 * model; encoder-only (embedding/rerank) servers reject /api/generate with 400,
		 * so fall back to /api/embed with empty input and keep_alive -1. */
		JsonValue gen = JsonValue::make_object();
		gen["model"] = model;
		gen["prompt"] = "";
		gen["keep_alive"] = static_cast<int64_t>(-1);
		endpoint = "/api/generate";
		r = do_post_json(*c, endpoint, gen, c->opts.timeout_ms);
		if (r.rc == 0 && r.resp.status == 400) {
			JsonValue emb = JsonValue::make_object();
			emb["model"] = model;
			emb["input"] = JsonValue::make_array();
			emb["keep_alive"] = static_cast<int64_t>(-1);
			endpoint = "/api/embed";
			r = do_post_json(*c, endpoint, emb, c->opts.timeout_ms);
		}
	}
	if (!r.ok())
		return tool_error(*c, call_error(*c, endpoint, r));

	JsonValue out = JsonValue::make_object();
	out["model"] = model;
	out["loaded"] = true;
	out["endpoint"] = endpoint;
	out["server_response"] = body_value(r.resp.body);
	return tool_json(*c, std::move(out));
}

McpToolResult tool_unload_model(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string model;
	bool force = false;
	a.opt_string("model", model);
	a.opt_bool("force", force);
	if (!a.ok())
		return invalid_args(*c, a);

	HttpResult r;
	std::string endpoint = "/v1/models/unload";
	bool route_missing = model.empty();
	if (!model.empty()) {
		JsonValue body = JsonValue::make_object();
		body["model"] = model;
		body["force"] = force;
		r = do_post_json(*c, endpoint, body, c->opts.timeout_ms);
		route_missing = is_route_missing(r);
	}
	if (route_missing) {
		endpoint = "/v1/memory/release";
		r = do_post_json(*c, endpoint, JsonValue::make_object(), c->opts.timeout_ms);
	}
	if (!r.ok())
		return tool_error(*c, call_error(*c, endpoint, r));

	JsonValue out = JsonValue::make_object();
	if (!model.empty())
		out["model"] = model;
	out["unloaded"] = true;
	out["endpoint"] = endpoint;
	out["server_response"] = body_value(r.resp.body);
	return tool_json(*c, std::move(out));
}

McpToolResult tool_pull_model(const CtxPtr &c, const JsonValue &args)
{
	Args a(args);
	std::string repo, file;
	a.req_string("repo", repo);
	a.opt_string("file", file);
	if (!a.ok())
		return invalid_args(*c, a);

	/* Accept owner/repo[@rev][:quant]; the quant suffix is the same selector as 'file'. */
	std::string ref_repo, ref_rev, ref_file;
	if (!parse_hf_model_ref(repo, ref_repo, ref_rev, ref_file)) {
		return tool_error(*c, "invalid arguments: 'repo' must be a Hugging Face reference "
		                      "like owner/repo or owner/repo@rev");
	}
	PullModelOptions popts;
	popts.repo_spec = ref_repo + (ref_rev.empty() ? "" : "@" + ref_rev);
	popts.file_pattern = file.empty() ? ref_file : file;
	popts.models_dir = c->opts.models_dir;
	popts.should_cancel = []() { return g_mcp_stop != 0; };
	popts.install_signal_handlers = false;

	/* Progress goes to stderr only: stdout is the JSON-RPC wire. */
	std::string last_status;
	int last_decile = -1;
	const PullProgressCallback on_progress = [&](const PullProgressEvent &ev) {
		const int decile =
			ev.total > 0u ? static_cast<int>((ev.completed * 10u) / ev.total) : -1;
		if (ev.status != last_status || decile != last_decile) {
			last_status = ev.status;
			last_decile = decile;
			if (ev.total > 0u) {
				std::fprintf(stderr, "cinder mcp: pull %s (%llu/%llu bytes)\n",
				             ev.status.c_str(),
				             static_cast<unsigned long long>(ev.completed),
				             static_cast<unsigned long long>(ev.total));
			} else {
				std::fprintf(stderr, "cinder mcp: pull %s\n", ev.status.c_str());
			}
		}
		return g_mcp_stop == 0;
	};

	CachedModel model;
	std::vector<std::string> choices;
	std::string err;
	const int rc = c->ops.pull_model(popts, on_progress, &model, &choices, &err);
	if (rc == -EAGAIN) {
		std::string msg = "'" + ref_repo +
		                  "' contains multiple GGUF quantizations; retry with "
		                  "'file' set to one of:";
		for (const std::string &ch : choices)
			msg += "\n  " + ch;
		return tool_error(*c, std::move(msg));
	}
	if (rc != 0) {
		return tool_error(*c, "pull of '" + repo +
		                              "' failed: " + (err.empty() ? errno_text(rc) : err));
	}

	JsonValue out = JsonValue::make_object();
	out["repo"] = popts.repo_spec;
	out["model"] = cached_model_json(model);
	return tool_json(*c, std::move(out));
}

void add_tool(McpServer &server, const CtxPtr &c, const char *name, const char *desc,
              JsonValue schema, bool mutating,
              McpToolResult (*fn)(const CtxPtr &, const JsonValue &), bool destructive = false,
              bool open_world = false)
{
	McpToolDef def;
	def.name = name;
	def.description = desc;
	def.input_schema = std::move(schema);
	def.mutating = mutating;
	def.destructive = destructive;
	def.open_world = open_world;
	def.handler = [c, fn](const JsonValue &args) { return fn(c, args); };
	server.register_tool(std::move(def));
}

void add_resource(McpServer &server, const CtxPtr &c, const char *uri, const char *name,
                  const char *desc, JsonValue (*build)(const McpContext &))
{
	McpResourceDef def;
	def.uri = uri;
	def.name = name;
	def.description = desc;
	def.mime_type = "application/json";
	def.handler = [c, uri, build](McpResourceContent &out, std::string *) {
		JsonValue payload = build(*c);
		redact_json(*c, payload);
		out.uri = uri;
		out.mime_type = "application/json";
		out.text = json_stringify(payload);
		return 0;
	};
	server.register_resource(std::move(def));
}

JsonValue models_resource_payload(const McpContext &c)
{
	return build_models_payload(c, true);
}

bool has_unsafe_bytes(std::string_view s)
{
	for (const char ch : s) {
		const unsigned char u = static_cast<unsigned char>(ch);
		if (u <= 0x20u || u == 0x7Fu)
			return true;
	}
	return false;
}

const char *env_nonempty(const char *name)
{
	const char *v = std::getenv(name);
	return (v && v[0] != '\0') ? v : nullptr;
}

void on_mcp_signal(int)
{
	g_mcp_stop = 1;
}

} /* namespace */

int parse_mcp_cli_args(const std::vector<std::string> &args, McpCliOptions &out, std::string &err)
{
	err.clear();
	out = McpCliOptions{};
	std::string url_arg, key_arg, dir_arg;
	bool have_url = false, have_key = false, have_dir = false;
	bool have_timeout = false;
	std::string timeout_arg;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		/* Returns true when `a` is `flag` (value follows) or `flag=value`. */
		auto take = [&](const char *flag, std::string &dst, bool &seen) -> int {
			const std::string f(flag);
			if (a == f) {
				if (i + 1u >= args.size()) {
					err = f + " requires a value";
					return -1;
				}
				dst = args[++i];
			} else if (a.size() > f.size() && a.compare(0u, f.size(), f) == 0 &&
			           a[f.size()] == '=') {
				dst = a.substr(f.size() + 1u);
			} else {
				return 0;
			}
			if (dst.empty()) {
				err = f + " requires a non-empty value";
				return -1;
			}
			seen = true;
			return 1;
		};

		if (a == "-h" || a == "--help") {
			out.show_help = true;
			return 0;
		}
		if (a == "--read-only") {
			out.read_only = true;
			continue;
		}
		int t = take("--url", url_arg, have_url);
		if (t == 0)
			t = take("--api-key", key_arg, have_key);
		if (t == 0)
			t = take("--models-dir", dir_arg, have_dir);
		if (t == 0)
			t = take("--timeout-ms", timeout_arg, have_timeout);
		if (t < 0)
			return -EINVAL;
		if (t == 0) {
			err = (!a.empty() && a[0] == '-') ? "unknown option: " + a
			                                  : "unexpected argument: " + a;
			return -EINVAL;
		}
	}

	if (have_timeout) {
		char *end = nullptr;
		errno = 0;
		const long long v = std::strtoll(timeout_arg.c_str(), &end, 10);
		if (errno != 0 || !end || *end != '\0' || v < kMinTimeoutMs || v > kMaxTimeoutMs) {
			err = "--timeout-ms must be an integer in [" +
			      std::to_string(kMinTimeoutMs) + ", " + std::to_string(kMaxTimeoutMs) +
			      "]";
			return -EINVAL;
		}
		out.timeout_ms = static_cast<int>(v);
	} else {
		out.timeout_ms = kDefaultTimeoutMs;
	}

	const char *env_url = env_nonempty("CINDER_URL");
	const std::string raw_url = have_url ? url_arg : (env_url ? env_url : kDefaultUrl);
	const char *url_src = have_url ? "--url" : (env_url ? "$CINDER_URL" : "default URL");
	if (has_unsafe_bytes(raw_url) || raw_url.find('?') != std::string::npos ||
	    raw_url.find('#') != std::string::npos) {
		err = std::string(url_src) +
		      " must not contain whitespace, control characters, a query, or a fragment";
		return -EINVAL;
	}
	std::string nerr;
	if (normalize_http_base_url(raw_url, out.url, &nerr) != 0) {
		err = std::string("invalid ") + url_src + " '" + raw_url + "': " + nerr;
		return -EINVAL;
	}
	HttpEndpoint ep;
	if (parse_http_endpoint(out.url, ep, &nerr) != 0) {
		err = std::string("invalid ") + url_src + " '" + raw_url + "': " + nerr;
		return -EINVAL;
	}

	const char *env_key = env_nonempty("CINDER_API_KEY");
	out.api_key = have_key ? key_arg : (env_key ? env_key : "");
	if (has_unsafe_bytes(out.api_key)) {
		err = std::string(have_key ? "--api-key" : "$CINDER_API_KEY") +
		      " contains an invalid control or whitespace character";
		out.api_key.clear();
		return -EINVAL;
	}

	const char *env_dir = env_nonempty("CINDER_MODELS_DIR");
	out.models_dir = have_dir ? dir_arg : (env_dir ? env_dir : default_models_dir());
	return 0;
}

namespace
{

HardwareProfile default_probe_hardware(bool skip_egpu)
{
	bool hip_avail = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	uint64_t hip_dart = 0u;
	DaemonTelemetry tel;
	if (!skip_egpu && probe_macrdnad(default_socket_path(), &tel, 1000) == 0) {
		hip_avail = true;
		hip_dart = tel.dart_pool_bytes;
		if (tel.has_mem && tel.vram_total_bytes > 0u) {
			hip_total = tel.vram_total_bytes;
			if (tel.vram_total_bytes > tel.vram_used_bytes)
				hip_free = tel.vram_total_bytes - tel.vram_used_bytes;
		} else {
			hip_total = 32ull * 1024ull * 1024ull * 1024ull;
			hip_free = hip_total;
		}
	}
	HardwareProfile hw = detect_host_hardware_profile(hip_avail, hip_total, hip_free, hip_dart);
	if (!skip_egpu) {
		std::vector<ExternalGpuInfo> cuda_devs;
		if (probe_cuda_devices(cuda_devs) == 0) {
			for (auto &cd : cuda_devs)
				hw.external_gpus.push_back(std::move(cd));
		}
	}
	return hw;
}

} /* namespace */

McpBackendOps make_default_mcp_backend_ops()
{
	McpBackendOps ops;
	ops.http_get = http_get;
	ops.http_post_json = http_post_json;
	ops.http_post_raw = http_post_raw;
	ops.probe_daemon = probe_macrdnad;
	ops.make_doctor_probes = make_default_doctor_probes;
	ops.list_models = list_cached_models;
	ops.resolve_model = resolve_model_arg;
	ops.pull_model = pull_hf_model;
	ops.probe_hardware = default_probe_hardware;
	return ops;
}

namespace
{

void add_prop(SchemaProps &p, const char *name, JsonValue schema)
{
	p.emplace_back(name, std::move(schema));
}

JsonValue schema_list_models()
{
	SchemaProps p;
	add_prop(p, "include_remote", sp_bool("Also query the server's /v1/models (default true)"));
	return make_schema(std::move(p));
}

JsonValue schema_model_info()
{
	SchemaProps p;
	add_prop(p, "model", sp_string("Cached model ID or local model path"));
	add_prop(p, "mode",
	         sp_enum("Execution mode (default auto)", canonical_exec_mode_names_with_auto()));
	add_prop(p, "auto_policy",
	         sp_enum("Placement policy for auto mode", canonical_auto_policy_names()));
	add_prop(p, "context_len", sp_int("Context length in tokens (0 = auto)", 0));
	add_prop(p, "kv_type", sp_enum("KV cache type", canonical_kv_type_names()));
	return make_schema(std::move(p), {"model"});
}

JsonValue schema_empty()
{
	return make_schema({});
}

JsonValue chat_message_schema()
{
	SchemaProps props;
	add_prop(props, "role", sp_enum("Message role", kRoleValues));
	add_prop(props, "content", sp_string("Message text"));
	JsonValue item = make_schema(std::move(props), {"role", "content"});
	JsonValue arr = sp_typed("array", "Chat messages");
	arr["items"] = std::move(item);
	return arr;
}

JsonValue schema_chat()
{
	SchemaProps p;
	add_prop(p, "model", sp_string("Model name; defaults to the server's first model"));
	add_prop(p, "messages", chat_message_schema());
	add_prop(p, "prompt", sp_string("Single user message (alternative to messages)"));
	add_prop(p, "system", sp_string("System prompt prepended to the conversation"));
	add_prop(p, "temperature", sp_number("Sampling temperature", 0.0, 2.0));
	add_prop(p, "top_p", sp_number("Nucleus sampling probability", 0.0, 1.0));
	add_prop(p, "max_tokens", sp_int("Maximum tokens to generate", 1));
	add_prop(p, "reasoning_effort", sp_enum("Reasoning effort", kEffortValues));
	add_prop(p, "json_schema", sp_object("JSON Schema the reply must conform to"));
	return make_schema(std::move(p));
}

JsonValue embed_input_schema()
{
	JsonValue many = sp_typed("array", "Texts to embed");
	many["items"] = sp_typed("string", "A text");
	JsonValue any = JsonValue::make_array();
	any.push_back(sp_typed("string", "A single text"));
	any.push_back(std::move(many));
	JsonValue o = JsonValue::make_object();
	o["anyOf"] = std::move(any);
	o["description"] = "Text or array of texts to embed";
	return o;
}

JsonValue schema_embed()
{
	SchemaProps p;
	add_prop(p, "model", sp_string("Embedding model name"));
	add_prop(p, "input", embed_input_schema());
	add_prop(p, "dimensions", sp_int("Truncate embeddings to this many dimensions", 1));
	return make_schema(std::move(p), {"input"});
}

JsonValue schema_rerank()
{
	JsonValue docs = sp_typed("array", "Documents to rank");
	docs["items"] = sp_typed("string", "A document");
	docs["minItems"] = static_cast<int64_t>(1);
	SchemaProps p;
	add_prop(p, "model", sp_string("Reranker model name"));
	add_prop(p, "query", sp_string("Query text"));
	add_prop(p, "documents", std::move(docs));
	add_prop(p, "top_n", sp_int("Return only the top N results", 1));
	return make_schema(std::move(p), {"query", "documents"});
}

JsonValue schema_transcribe()
{
	SchemaProps p;
	add_prop(p, "audio_path", sp_string("Path to a local audio file"));
	add_prop(p, "model", sp_string("Speech model name"));
	add_prop(p, "language", sp_string("Spoken language hint (e.g. en)"));
	add_prop(p, "prompt", sp_string("Optional context prompt"));
	add_prop(p, "translate", sp_bool("Translate to English instead of transcribing"));
	add_prop(p, "format", sp_enum("Response format (default json)", kTranscribeFormats));
	add_prop(p, "temperature", sp_number("Sampling temperature", 0.0, 1.0));
	return make_schema(std::move(p), {"audio_path"});
}

JsonValue schema_speak()
{
	SchemaProps p;
	add_prop(p, "text", sp_string("Text to speak"));
	add_prop(p, "model", sp_string("TTS model name"));
	add_prop(p, "voice", sp_string("Voice name (default alloy)"));
	add_prop(p, "format", sp_enum("Audio format (default wav)", kSpeakFormats));
	add_prop(p, "speed", sp_number("Speech speed", 0.25, 4.0));
	add_prop(p, "language", sp_string("Language hint"));
	add_prop(p, "instructions", sp_string("Style instructions"));
	add_prop(p, "output_path", sp_string("Write the audio to this file instead of inline"));
	return make_schema(std::move(p), {"text"});
}

JsonValue schema_load_model()
{
	SchemaProps p;
	add_prop(p, "model", sp_string("Model name"));
	return make_schema(std::move(p), {"model"});
}

JsonValue schema_unload_model()
{
	SchemaProps p;
	add_prop(p, "model", sp_string("Model name; omit to release idle memory"));
	add_prop(p, "force", sp_bool("Unload even if requests are active"));
	return make_schema(std::move(p));
}

JsonValue schema_pull_model()
{
	SchemaProps p;
	add_prop(p, "repo", sp_string("Hugging Face repo, e.g. owner/repo or owner/repo@rev"));
	add_prop(p, "file", sp_string("GGUF quantization or file selector"));
	return make_schema(std::move(p), {"repo"});
}

constexpr const char *kDescListModels =
	"List models in the local Cinder cache and, when a Cinder server is reachable, the "
	"models it serves.";
constexpr const char *kDescModelInfo =
	"Inspect a cached or local model's memory footprint and compute its placement on this "
	"machine's Metal / eGPU hardware (whether it fits, which mode, memory per device).";
constexpr const char *kDescStatus =
	"Report host hardware, macrdnad (AMD eGPU daemon) telemetry, and the connected Cinder "
	"server's health and status. Works when the server or daemon is offline.";
constexpr const char *kDescDoctor =
	"Run Cinder installation and host diagnostics (prefix, macrdna SDK, macrdnad) and "
	"return each check with its status and suggested fix.";
constexpr const char *kDescChat =
	"Run a chat completion on the Cinder server. Pass either 'messages' or 'prompt'.";
constexpr const char *kDescEmbed = "Compute text embeddings on the Cinder server.";
constexpr const char *kDescRerank =
	"Rerank documents by relevance to a query on the Cinder server.";
constexpr const char *kDescTranscribe =
	"Transcribe or translate a local audio file with a speech model on the Cinder server.";
constexpr const char *kDescSpeak =
	"Synthesize speech from text with a TTS model on the Cinder server. Returns base64 "
	"audio (up to 10 MiB), or writes it to 'output_path' when provided (not available in "
	"--read-only mode).";
constexpr const char *kDescLoad =
	"Load (pre-warm) a model on the Cinder server or router so it is resident.";
constexpr const char *kDescUnload =
	"Unload a model from the Cinder router, or release memory on a single-model server.";
constexpr const char *kDescPull = "Download a model from Hugging Face into the local Cinder cache.";

constexpr const char *kDescResModels =
	"Cached local models and models served by the connected Cinder server";
constexpr const char *kDescResStatus =
	"Host hardware, macrdnad telemetry, and Cinder server health";

} /* namespace */

void register_cinder_mcp_server(McpServer &server, const InstallPaths &paths,
                                const McpCliOptions &opts, const McpBackendOps &ops)
{
	auto ctx = std::make_shared<McpContext>();
	ctx->paths = paths;
	ctx->opts = opts;
	ctx->ops = ops;
	ctx->read_only = opts.read_only || server.read_only();
	const CtxPtr c = ctx;

	add_tool(server, c, "cinder_list_models", kDescListModels, schema_list_models(), false,
	         tool_list_models);
	add_tool(server, c, "cinder_model_info", kDescModelInfo, schema_model_info(), false,
	         tool_model_info);
	add_tool(server, c, "cinder_status", kDescStatus, schema_empty(), false, tool_status);
	add_tool(server, c, "cinder_doctor", kDescDoctor, schema_empty(), false, tool_doctor);
	add_tool(server, c, "cinder_chat", kDescChat, schema_chat(), false, tool_chat);
	add_tool(server, c, "cinder_embed", kDescEmbed, schema_embed(), false, tool_embed);
	add_tool(server, c, "cinder_rerank", kDescRerank, schema_rerank(), false, tool_rerank);
	add_tool(server, c, "cinder_transcribe", kDescTranscribe, schema_transcribe(), false,
	         tool_transcribe);
	/* Outside --read-only, cinder_speak can overwrite regular files via output_path, so
	 * advertise accurate mutating/destructive hints; under --read-only, output_path is
	 * refused and the tool stays listed as strictly read-only. */
	add_tool(server, c, "cinder_speak", kDescSpeak, schema_speak(), !c->read_only, tool_speak,
	         /*destructive=*/!c->read_only, /*open_world=*/false);
	add_tool(server, c, "cinder_load_model", kDescLoad, schema_load_model(), true,
	         tool_load_model);
	add_tool(server, c, "cinder_unload_model", kDescUnload, schema_unload_model(), true,
	         tool_unload_model, /*destructive=*/true, /*open_world=*/false);
	add_tool(server, c, "cinder_pull_model", kDescPull, schema_pull_model(), true,
	         tool_pull_model, /*destructive=*/false, /*open_world=*/true);

	add_resource(server, c, "cinder://models", "models", kDescResModels,
	             models_resource_payload);
	add_resource(server, c, "cinder://status", "status", kDescResStatus, build_status_payload);
}

int cmd_mcp(const InstallPaths &paths, const std::vector<std::string> &args)
{
	McpCliOptions opts;
	std::string err;
	if (parse_mcp_cli_args(args, opts, err) != 0) {
		std::fprintf(stderr, "cinder mcp: %s\n", err.c_str());
		std::fputs(kMcpUsage, stderr);
		return 2;
	}
	if (opts.show_help) {
		std::fputs(kMcpUsage, stdout);
		return 0;
	}

	McpServerConfig cfg;
	const std::string version = read_cinder_version(paths);
	if (!version.empty())
		cfg.server_version = version;
	cfg.read_only = opts.read_only;
	McpServer server(cfg);
	register_cinder_mcp_server(server, paths, opts, make_default_mcp_backend_ops());

	std::signal(SIGPIPE, SIG_IGN);
	g_mcp_stop = 0;
	struct sigaction sa = {};
	sa.sa_handler = on_mcp_signal;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0; /* no SA_RESTART: poll()/read() must wake on a stop request */
	struct sigaction old_int = {};
	struct sigaction old_term = {};
	::sigaction(SIGINT, &sa, &old_int);
	::sigaction(SIGTERM, &sa, &old_term);

	/*
	 * Wire-clean stdout: keep a private close-on-exec copy of the real stdout for JSON-RPC and
	 * point fd 1 at stderr, so a stray printf or child output can never corrupt the stream.
	 */
	const int wire_fd = ::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
	if (wire_fd < 0) {
		std::fprintf(stderr, "cinder mcp: cannot duplicate stdout: %s\n",
		             std::strerror(errno));
		::sigaction(SIGINT, &old_int, nullptr);
		::sigaction(SIGTERM, &old_term, nullptr);
		return 1;
	}
	std::fflush(stdout);
	if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
		std::fprintf(stderr, "cinder mcp: cannot redirect stdout to stderr: %s\n",
		             std::strerror(errno));
		::close(wire_fd);
		::sigaction(SIGINT, &old_int, nullptr);
		::sigaction(SIGTERM, &old_term, nullptr);
		return 1;
	}

	const int rc = run_mcp_stdio_loop(server, STDIN_FILENO, wire_fd, &g_mcp_stop);
	::close(wire_fd);
	::sigaction(SIGINT, &old_int, nullptr);
	::sigaction(SIGTERM, &old_term, nullptr);
	if (rc < 0 && rc != -EPIPE) {
		std::fprintf(stderr, "cinder mcp: stdio transport error: %s\n",
		             errno_text(rc).c_str());
		return 1;
	}
	return 0;
}

} /* namespace cinder::cli */
