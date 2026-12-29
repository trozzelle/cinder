/*
 * Cinder CLI: src/cli/cinder_launch.cpp
 */

#include "cli/cinder_launch.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_http_client.h"
#include "cli/cinder_models.h"
#include "core/engine_options.h"
#include "base/json.h"
#include "base/model_alias.h"
#include "base/net_socket.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

namespace cinder::cli {
namespace {

constexpr const char *kDefaultServeUrl    = "http://127.0.0.1:18080";
constexpr const char *kPlaceholderApiKey  = "cinder";
constexpr uint32_t    kDefaultCtxWindow   = 32768u;
constexpr uint32_t    kDefaultMaxOutput   = 8192u;
constexpr int         kDefaultProbeMs     = 1000;
constexpr int         kMaxCleanupDepth    = 64;
constexpr int         kTermGraceMs        = 5000;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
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
	const unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0' || v > 0xfffffffful)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

/* True for AF_UNIX base URLs: "unix:<path>" and "http+unix://<encoded-path>...". */
bool is_unix_base_url(std::string_view url)
{
	constexpr std::string_view kUnix = "unix:";
	constexpr std::string_view kHttpUnix = "http+unix://";
	return url.compare(0u, kUnix.size(), kUnix) == 0 ||
	       url.compare(0u, kHttpUnix.size(), kHttpUnix) == 0;
}

bool validate_http_base_url(std::string_view url, std::string &err)
{
	for (unsigned char c : url) {
		if (c <= 0x20u || c == 0x7fu) {
			err = "--url must not contain whitespace or control characters";
			return false;
		}
	}
	if (is_unix_base_url(url)) {
		if (url.find('?') != std::string_view::npos ||
		    url.find('#') != std::string_view::npos) {
			err = "--url must not include a query string or fragment";
			return false;
		}
		std::string normalized;
		std::string nerr;
		if (cinder::normalize_http_base_url(url, normalized, &nerr) != 0) {
			err = "--url is not a valid unix socket URL: " + nerr;
			return false;
		}
		return true;
	}
	constexpr std::string_view kPrefix = "http://";
	if (url.size() <= kPrefix.size() || url.compare(0u, kPrefix.size(), kPrefix) != 0) {
		err = "--url must start with http://, http+unix:// or unix: and include a host";
		return false;
	}
	if (url.find('?') != std::string_view::npos || url.find('#') != std::string_view::npos) {
		err = "--url must not include a query string or fragment";
		return false;
	}

	const std::string_view rest      = url.substr(kPrefix.size());
	const size_t           slash     = rest.find('/');
	const std::string_view authority = (slash == std::string_view::npos) ? rest : rest.substr(0u, slash);
	if (authority.empty()) {
		err = "--url is missing a host";
		return false;
	}
	if (authority.find('@') != std::string_view::npos) {
		err = "--url must not include userinfo (@)";
		return false;
	}

	if (authority[0] == '[') {
		const size_t rb = authority.find(']');
		if (rb == std::string_view::npos || rb <= 1u) {
			err = "--url has an invalid IPv6 host";
			return false;
		}
		if (rb + 1u < authority.size()) {
			if (authority[rb + 1u] != ':') {
				err = "--url has a malformed authority";
				return false;
			}
			const std::string port_s(authority.substr(rb + 2u));
			uint32_t port = 0u;
			if (!parse_u32_strict(port_s, port) || port == 0u || port > 65535u) {
				err = "--url has an invalid port '" + port_s + "'";
				return false;
			}
		}
	} else {
		const size_t colon = authority.rfind(':');
		if (colon != std::string_view::npos) {
			if (colon == 0u) {
				err = "--url is missing a host before ':'";
				return false;
			}
			const std::string port_s(authority.substr(colon + 1u));
			uint32_t port = 0u;
			if (!parse_u32_strict(port_s, port) || port == 0u || port > 65535u) {
				err = "--url has an invalid port '" + port_s + "'";
				return false;
			}
		}
	}
	return true;
}

bool parse_target(std::string_view s, LaunchTarget &out)
{
	if (s == "claude") {
		out = LaunchTarget::Claude;
		return true;
	}
	if (s == "codex") {
		out = LaunchTarget::Codex;
		return true;
	}
	if (s == "opencode") {
		out = LaunchTarget::OpenCode;
		return true;
	}
	if (s == "pi") {
		out = LaunchTarget::Pi;
		return true;
	}
	if (s == "omp") {
		out = LaunchTarget::Omp;
		return true;
	}
	if (s == "env") {
		out = LaunchTarget::Env;
		return true;
	}
	if (s == "exec") {
		out = LaunchTarget::Exec;
		return true;
	}
	return false;
}

const char *target_name(LaunchTarget t)
{
	switch (t) {
	case LaunchTarget::Claude:   return "claude";
	case LaunchTarget::Codex:    return "codex";
	case LaunchTarget::OpenCode: return "opencode";
	case LaunchTarget::Pi:       return "pi";
	case LaunchTarget::Omp:      return "omp";
	case LaunchTarget::Env:      return "env";
	case LaunchTarget::Exec:     return "exec";
	}
	return "unknown";
}

const char *target_install_hint(LaunchTarget t)
{
	switch (t) {
	case LaunchTarget::Claude:   return "Install Claude Code (`npm i -g @anthropic-ai/claude-code`) or ensure `claude` is on PATH.";
	case LaunchTarget::Codex:    return "Install Codex CLI (`npm i -g @openai/codex`) or ensure `codex` is on PATH.";
	case LaunchTarget::OpenCode: return "Install OpenCode (`brew install anomalyco/tap/opencode` or `opencode.ai`) or ensure `opencode` is on PATH.";
	case LaunchTarget::Pi:       return "Install Pi (`npm i -g @earendil-works/pi-coding-agent`) or ensure `pi` is on PATH.";
	case LaunchTarget::Omp:      return "Install OMP or ensure `omp` is on PATH.";
	case LaunchTarget::Env:
	case LaunchTarget::Exec:     return "Ensure the target executable is installed and on PATH.";
	}
	return "Ensure the target executable is installed and on PATH.";
}

std::string toml_quote(std::string_view s)
{
	std::string out;
	out.reserve(s.size() + 2u);
	out.push_back('"');
	for (unsigned char c : s) {
		if (c == '\\')
			out += "\\\\";
		else if (c == '"')
			out += "\\\"";
		else if (c == '\b')
			out += "\\b";
		else if (c == '\t')
			out += "\\t";
		else if (c == '\n')
			out += "\\n";
		else if (c == '\f')
			out += "\\f";
		else if (c == '\r')
			out += "\\r";
		else if (c < 0x20u || c == 0x7fu) {
			char buf[8];
			std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
			out += buf;
		} else {
			out.push_back(static_cast<char>(c));
		}
	}
	out.push_back('"');
	return out;
}

bool looks_like_local_path(std::string_view s)
{
	return (!s.empty() && s[0] == '/') ||
	       s.rfind("./", 0u) == 0u ||
	       s.rfind("../", 0u) == 0u ||
	       s.rfind("~/", 0u) == 0u ||
	       s == "." || s == "..";
}

std::vector<DiscoveredModel> ensure_model_in_list(const std::string &model_id,
						  const std::vector<DiscoveredModel> &discovered,
						  uint32_t fallback_ctx_len)
{
	std::vector<DiscoveredModel> list = discovered;
	if (fallback_ctx_len > 0u) {
		for (auto &m : list) {
			if (m.context_length == 0u)
				m.context_length = fallback_ctx_len;
		}
	}

	bool found = false;
	for (const auto &m : list) {
		if (m.id == model_id) {
			found = true;
			break;
		}
	}
	if (!found && !model_id.empty()) {
		DiscoveredModel dm;
		dm.id             = model_id;
		dm.context_length = fallback_ctx_len;
		/* If model_id is a `<base>:<profile>` overlay not returned explicitly, inherit <base>'s window. */
		if (dm.context_length == 0u) {
			const size_t colon = model_id.rfind(':');
			if (colon != std::string::npos && colon > 0u) {
				const std::string_view base(model_id.data(), colon);
				for (const auto &m : list) {
					if (m.id == base && m.context_length > 0u) {
						dm.context_length = m.context_length;
						break;
					}
				}
			}
		}
		list.insert(list.begin(), std::move(dm));
	}
	return list;
}

std::string build_opencode_config_json(const std::string &base_v1_url,
				       const std::string &api_key,
				       const std::string &model_id,
				       const std::vector<DiscoveredModel> &discovered,
				       uint32_t fallback_ctx_len)
{
	const auto models_list = ensure_model_in_list(model_id, discovered, fallback_ctx_len);

	JsonValue models_obj = JsonValue::make_object();
	for (const auto &m : models_list) {
		JsonValue entry = JsonValue::make_object();
		entry["name"]   = m.id;
		if (m.context_length > 0u) {
			JsonValue limit  = JsonValue::make_object();
			limit["context"] = static_cast<int64_t>(m.context_length);
			limit["output"]  = static_cast<int64_t>(std::min<uint32_t>(m.context_length / 2u, kDefaultMaxOutput));
			entry["limit"]   = std::move(limit);
		}
		models_obj[m.id] = std::move(entry);
	}

	JsonValue opts_obj  = JsonValue::make_object();
	opts_obj["baseURL"] = base_v1_url;
	opts_obj["apiKey"]  = api_key;

	JsonValue cinder_prov = JsonValue::make_object();
	cinder_prov["npm"]     = "@ai-sdk/openai-compatible";
	cinder_prov["name"]    = "Cinder";
	cinder_prov["options"] = std::move(opts_obj);
	cinder_prov["models"]  = std::move(models_obj);

	JsonValue provider = JsonValue::make_object();
	provider["cinder"] = std::move(cinder_prov);

	JsonValue root   = JsonValue::make_object();
	root["provider"] = std::move(provider);
	return json_stringify(root);
}

std::string build_pi_provider_extension_js(const std::string &base_v1_url,
					   const std::string &api_key_env_expr,
					   const std::string &model_id,
					   const std::vector<DiscoveredModel> &discovered,
					   uint32_t fallback_ctx_len)
{
	const auto models_list = ensure_model_in_list(model_id, discovered, fallback_ctx_len);
	JsonValue arr = JsonValue::make_array();
	for (const auto &m : models_list) {
		const uint32_t ctx      = (m.context_length > 0u) ? m.context_length : kDefaultCtxWindow;
		const uint32_t out_toks = std::min<uint32_t>(ctx / 2u, kDefaultMaxOutput);

		JsonValue cost = JsonValue::make_object();
		cost["input"]      = 0;
		cost["output"]     = 0;
		cost["cacheRead"]  = 0;
		cost["cacheWrite"] = 0;

		JsonValue inp = JsonValue::make_array();
		inp.push_back("text");

		JsonValue item = JsonValue::make_object();
		item["id"]            = m.id;
		item["name"]          = m.id;
		item["reasoning"]     = false;
		item["input"]         = std::move(inp);
		item["cost"]          = std::move(cost);
		item["contextWindow"] = static_cast<int64_t>(ctx);
		item["maxTokens"]     = static_cast<int64_t>(out_toks);
		arr.push_back(std::move(item));
	}

	JsonValue cinder_prov = JsonValue::make_object();
	cinder_prov["baseUrl"]    = base_v1_url;
	cinder_prov["api"]        = "openai-completions";
	cinder_prov["apiKey"]     = api_key_env_expr;
	cinder_prov["authHeader"] = true;
	cinder_prov["models"]     = std::move(arr);

	return "export default function (pi) {\n"
	       "  pi.registerProvider(\"cinder\", " +
	       json_stringify(cinder_prov) +
	       ");\n"
	       "}\n";
}

bool is_regular_executable(const std::string &path)
{
	struct stat st{};
	if (::stat(path.c_str(), &st) != 0)
		return false;
	if (!S_ISREG(st.st_mode))
		return false;
	return ::access(path.c_str(), X_OK) == 0;
}

std::string temp_base_dir()
{
	if (const char *td = std::getenv("TMPDIR"); td && td[0] != '\0') {
		std::string s(td);
		while (s.size() > 1u && s.back() == '/')
			s.pop_back();
		return s;
	}
	return "/tmp";
}

void remove_dir_fd_contents(int dir_fd, int depth)
{
	if (depth > kMaxCleanupDepth)
		return;
	const int dup_fd = ::dup(dir_fd);
	if (dup_fd < 0)
		return;
	DIR *d = ::fdopendir(dup_fd);
	if (!d) {
		::close(dup_fd);
		return;
	}
	while (struct dirent *ent = ::readdir(d)) {
		const char *name = ent->d_name;
		if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0)
			continue;
		struct stat st{};
		if (::fstatat(dir_fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0)
			continue;
		if (S_ISDIR(st.st_mode)) {
			const int sub_fd = ::openat(dir_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
			if (sub_fd >= 0) {
				remove_dir_fd_contents(sub_fd, depth + 1);
				::close(sub_fd);
			}
			(void)::unlinkat(dir_fd, name, AT_REMOVEDIR);
		} else {
			(void)::unlinkat(dir_fd, name, 0);
		}
	}
	::closedir(d);
}

void remove_dir_recursive_nofollow(const std::string &path)
{
	const int root_fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
	if (root_fd >= 0) {
		remove_dir_fd_contents(root_fd, 0);
		::close(root_fd);
	}
	(void)::rmdir(path.c_str());
}

class TempDirGuard {
public:
	TempDirGuard() = default;
	~TempDirGuard() { cleanup(); }

	TempDirGuard(const TempDirGuard &)            = delete;
	TempDirGuard &operator=(const TempDirGuard &) = delete;

	int create_with_files(const std::map<std::string, std::string> &files, std::string *err)
	{
		cleanup();
		const std::string tmpl_str = temp_base_dir() + "/cinder-launch-XXXXXX";
		std::vector<char> tmpl(tmpl_str.begin(), tmpl_str.end());
		tmpl.push_back('\0');
		char *created = ::mkdtemp(tmpl.data());
		if (!created) {
			const int e = errno;
			set_err(err, std::string("mkdtemp failed: ") + std::strerror(e));
			return -e;
		}
		dir_ = created;

		for (const auto &[name, content] : files) {
			if (name.empty() || name.find('/') != std::string::npos || name == "." || name == "..") {
				cleanup();
				set_err(err, "invalid temp file name: " + name);
				return -EINVAL;
			}
			const std::string full = dir_ + "/" + name;
			const int fd = ::open(full.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
			if (fd < 0) {
				const int e = errno;
				cleanup();
				set_err(err, "failed to create temp file " + full + ": " + std::strerror(e));
				return -e;
			}
			size_t off = 0u;
			while (off < content.size()) {
				const ssize_t n = ::write(fd, content.data() + off, content.size() - off);
				if (n < 0) {
					if (errno == EINTR)
						continue;
					const int e = errno;
					::close(fd);
					cleanup();
					set_err(err, "failed to write temp file " + full + ": " + std::strerror(e));
					return -e;
				}
				off += static_cast<size_t>(n);
			}
			::close(fd);
		}
		return 0;
	}

	void cleanup()
	{
		if (!dir_.empty()) {
			remove_dir_recursive_nofollow(dir_);
			dir_.clear();
		}
	}

	const std::string &path() const { return dir_; }

private:
	std::string dir_;
};

struct SavedLaunchSignals {
	struct sigaction old_int{};
	struct sigaction old_quit{};
	struct sigaction old_term{};
	struct sigaction old_hup{};
	struct sigaction old_pipe{};
	bool             has_int  = false;
	bool             has_quit = false;
	bool             has_term = false;
	bool             has_hup  = false;
	bool             has_pipe = false;
};

volatile sig_atomic_t g_launch_startup_cancel = 0;
volatile sig_atomic_t g_launch_startup_signal = 0;
volatile sig_atomic_t g_launch_child_pid      = -1;
volatile sig_atomic_t g_launch_term_signal    = 0;

void on_launch_startup_signal(int sig)
{
	const int saved = errno;
	g_launch_startup_cancel = 1;
	if (g_launch_startup_signal == 0)
		g_launch_startup_signal = sig;
	errno = saved;
}

void on_launch_forward_term(int sig)
{
	const int saved = errno;
	if (g_launch_term_signal == 0)
		g_launch_term_signal = sig;
	const pid_t c = static_cast<pid_t>(g_launch_child_pid);
	if (c > 0)
		(void)::kill(c, sig);
	errno = saved;
}

bool is_sig_ignored(const struct sigaction &sa)
{
	return (sa.sa_flags & SA_SIGINFO) == 0 && sa.sa_handler == SIG_IGN;
}

struct LaunchStartupSignalGuard {
	SavedLaunchSignals saved;

	LaunchStartupSignalGuard()
	{
		g_launch_startup_cancel = 0;
		g_launch_startup_signal = 0;

		auto install_if_not_ign = [](int sig, struct sigaction &old_out, bool &has_out) {
			if (::sigaction(sig, nullptr, &old_out) != 0)
				return;
			has_out = true;
			if (is_sig_ignored(old_out))
				return;
			struct sigaction sa{};
			sa.sa_handler = on_launch_startup_signal;
			sigemptyset(&sa.sa_mask);
			sa.sa_flags = 0;
			(void)::sigaction(sig, &sa, nullptr);
		};

		install_if_not_ign(SIGINT, saved.old_int, saved.has_int);
		install_if_not_ign(SIGQUIT, saved.old_quit, saved.has_quit);
		install_if_not_ign(SIGTERM, saved.old_term, saved.has_term);
		install_if_not_ign(SIGHUP, saved.old_hup, saved.has_hup);

		struct sigaction ign{};
		ign.sa_handler = SIG_IGN;
		sigemptyset(&ign.sa_mask);
		ign.sa_flags = 0;
		saved.has_pipe = (::sigaction(SIGPIPE, &ign, &saved.old_pipe) == 0);
	}

	~LaunchStartupSignalGuard()
	{
		if (saved.has_int)  (void)::sigaction(SIGINT, &saved.old_int, nullptr);
		if (saved.has_quit) (void)::sigaction(SIGQUIT, &saved.old_quit, nullptr);
		if (saved.has_term) (void)::sigaction(SIGTERM, &saved.old_term, nullptr);
		if (saved.has_hup)  (void)::sigaction(SIGHUP, &saved.old_hup, nullptr);
		if (saved.has_pipe) (void)::sigaction(SIGPIPE, &saved.old_pipe, nullptr);
	}
};

std::vector<std::string> build_merged_env(
	const std::vector<std::pair<std::string, std::string>> &overrides,
	const std::vector<std::string> &unsets)
{
	std::vector<std::string> out;
	if (environ != nullptr) {
		for (char **ep = environ; *ep != nullptr; ++ep) {
			const std::string_view kv(*ep);
			const size_t eq = kv.find('=');
			const std::string_view k = (eq == std::string_view::npos) ? kv : kv.substr(0u, eq);
			bool drop = false;
			for (const auto &[ok, _] : overrides) {
				if (ok == k) {
					drop = true;
					break;
				}
			}
			if (!drop) {
				for (const auto &uk : unsets) {
					if (uk == k) {
						drop = true;
						break;
					}
				}
			}
			if (!drop)
				out.emplace_back(kv);
		}
	}
	for (const auto &[k, v] : overrides)
		out.push_back(k + "=" + v);
	return out;
}

void replace_all_in_place(std::string &s, const std::string &from, const std::string &to)
{
	if (from.empty())
		return;
	size_t pos = 0u;
	while ((pos = s.find(from, pos)) != std::string::npos) {
		s.replace(pos, from.size(), to);
		pos += to.size();
	}
}

bool is_secret_env_key(std::string_view k)
{
	return k == "OPENAI_API_KEY" || k == "ANTHROPIC_AUTH_TOKEN" || k == "ANTHROPIC_API_KEY";
}

std::string redact_opencode_json_for_display(const std::string &raw)
{
	JsonValue root;
	if (json_parse(raw, root) != 0 || !root.is_object())
		return raw;
	const JsonValue *prov = root.find("provider");
	if (!prov || !prov->is_object())
		return raw;
	const JsonValue *cinder_p = prov->find("cinder");
	if (!cinder_p || !cinder_p->is_object())
		return raw;
	const JsonValue *opts = cinder_p->find("options");
	if (!opts || !opts->is_object())
		return raw;
	const JsonValue *key = opts->find("apiKey");
	if (key && key->is_string() && !key->as_string().empty() && key->as_string() != kPlaceholderApiKey) {
		root["provider"]["cinder"]["options"]["apiKey"] = "<redacted>";
		return json_stringify(root);
	}
	return raw;
}

std::string format_managed_only_flags_list(const LaunchOptions &opts)
{
	std::vector<std::string> flags;
	if (!opts.mode.empty())
		flags.push_back("--mode");
	if (!opts.kv_type.empty())
		flags.push_back("--kv-type");
	if (opts.context_len > 0u || opts.context_len_explicit)
		flags.push_back("--context-len");
	if (!opts.serve_args.empty())
		flags.push_back("--serve-arg");
	if (opts.no_pull)
		flags.push_back("--no-pull");
	if (flags.empty())
		return {};
	std::string out;
	for (size_t i = 0u; i < flags.size(); ++i) {
		if (i > 0u)
			out += ", ";
		out += flags[i];
	}
	return out;
}

int execute_launch_plan_supervised_impl(const LaunchPlan &plan,
					const std::string &resolved_binary,
					std::string *err,
					const SavedLaunchSignals *saved_orig_signals)
{
	if (resolved_binary.empty() || plan.argv.empty()) {
		set_err(err, "missing executable for launch");
		return 127;
	}

	LaunchPlan effective = plan;
	TempDirGuard temp_dir;
	if (effective.needs_temp_dir) {
		const int trc = temp_dir.create_with_files(effective.temp_files, err);
		if (trc != 0)
			return 1;
		const std::string &ph = effective.temp_dir_placeholder;
		if (!ph.empty()) {
			for (auto &a : effective.argv)
				replace_all_in_place(a, ph, temp_dir.path());
			for (auto &[_, v] : effective.env_vars)
				replace_all_in_place(v, ph, temp_dir.path());
		}
	}

	/* Prepare argv, ENOEXEC /bin/sh fallback argv, and envp in the parent so the child executes
	 * strictly async-signal-safe calls between fork() and execve(). */
	std::vector<std::string> argv_strs = effective.argv;
	std::vector<char *> cargv;
	cargv.reserve(argv_strs.size() + 1u);
	for (auto &s : argv_strs)
		cargv.push_back(s.data());
	cargv.push_back(nullptr);

	std::string sh_bin = "/bin/sh";
	std::string resolved_bin_copy = resolved_binary;
	std::vector<char *> sh_cargv;
	sh_cargv.reserve(argv_strs.size() + 2u);
	sh_cargv.push_back(sh_bin.data());
	sh_cargv.push_back(resolved_bin_copy.data());
	for (size_t i = 1u; i < argv_strs.size(); ++i)
		sh_cargv.push_back(argv_strs[i].data());
	sh_cargv.push_back(nullptr);

	std::vector<std::string> env_strs = build_merged_env(effective.env_vars, effective.env_unsets);
	std::vector<char *> cenvp;
	cenvp.reserve(env_strs.size() + 1u);
	for (auto &s : env_strs)
		cenvp.push_back(s.data());
	cenvp.push_back(nullptr);

	int err_pipe[2] = {-1, -1};
	if (::pipe(err_pipe) != 0) {
		const int e = errno;
		set_err(err, std::string("pipe() failed: ") + std::strerror(e));
		return 1;
	}
	(void)::fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);

	/* Capture current dispositions (for restoring after child exits) and determine true pre-launch
	 * dispositions (for restoring inside child and respecting inherited SIG_IGN / nohup). */
	struct sigaction cur_int{}, cur_quit{}, cur_tstp{}, cur_term{}, cur_hup{};
	const bool has_int  = (::sigaction(SIGINT, nullptr, &cur_int) == 0);
	const bool has_quit = (::sigaction(SIGQUIT, nullptr, &cur_quit) == 0);
	const bool has_tstp = (::sigaction(SIGTSTP, nullptr, &cur_tstp) == 0);
	const bool has_term = (::sigaction(SIGTERM, nullptr, &cur_term) == 0);
	const bool has_hup  = (::sigaction(SIGHUP, nullptr, &cur_hup) == 0);
	const struct sigaction &child_int  = (saved_orig_signals && saved_orig_signals->has_int)  ? saved_orig_signals->old_int  : cur_int;
	const struct sigaction &child_quit = (saved_orig_signals && saved_orig_signals->has_quit) ? saved_orig_signals->old_quit : cur_quit;
	const struct sigaction &child_term = (saved_orig_signals && saved_orig_signals->has_term) ? saved_orig_signals->old_term : cur_term;
	const struct sigaction &child_hup  = (saved_orig_signals && saved_orig_signals->has_hup)  ? saved_orig_signals->old_hup  : cur_hup;
	const bool child_has_int  = (saved_orig_signals ? saved_orig_signals->has_int  : has_int);
	const bool child_has_quit = (saved_orig_signals ? saved_orig_signals->has_quit : has_quit);
	const bool child_has_term = (saved_orig_signals ? saved_orig_signals->has_term : has_term);
	const bool child_has_hup  = (saved_orig_signals ? saved_orig_signals->has_hup  : has_hup);

	struct sigaction ign{};
	ign.sa_handler = SIG_IGN;
	sigemptyset(&ign.sa_mask);
	struct sigaction fwd{};
	fwd.sa_handler = on_launch_forward_term;
	sigemptyset(&fwd.sa_mask);

	g_launch_child_pid   = -1;
	g_launch_term_signal = 0;

	/* Block SIGTERM/SIGHUP across handler installation, fork(), and g_launch_child_pid publication
	 * so a forwarded signal cannot race with fork or hit a stale/reaped PID. */
	sigset_t block_set{}, old_mask{};
	sigemptyset(&block_set);
	sigaddset(&block_set, SIGTERM);
	sigaddset(&block_set, SIGHUP);
	(void)::sigprocmask(SIG_BLOCK, &block_set, &old_mask);

	if (has_int)  (void)::sigaction(SIGINT, &ign, nullptr);
	if (has_quit) (void)::sigaction(SIGQUIT, &ign, nullptr);
	if (has_tstp) (void)::sigaction(SIGTSTP, &ign, nullptr);
	if (has_term && !(child_has_term && is_sig_ignored(child_term)))
		(void)::sigaction(SIGTERM, &fwd, nullptr);
	if (has_hup && !(child_has_hup && is_sig_ignored(child_hup)))
		(void)::sigaction(SIGHUP, &fwd, nullptr);

	auto restore_signals = [&]() {
		sigset_t prev{};
		(void)::sigprocmask(SIG_BLOCK, &block_set, &prev);
		g_launch_child_pid = -1;
		if (has_int)  (void)::sigaction(SIGINT, &cur_int, nullptr);
		if (has_quit) (void)::sigaction(SIGQUIT, &cur_quit, nullptr);
		if (has_tstp) (void)::sigaction(SIGTSTP, &cur_tstp, nullptr);
		if (has_term) (void)::sigaction(SIGTERM, &cur_term, nullptr);
		if (has_hup)  (void)::sigaction(SIGHUP, &cur_hup, nullptr);
		(void)::sigprocmask(SIG_SETMASK, &old_mask, nullptr);
	};

	if (saved_orig_signals && g_launch_startup_cancel != 0) {
		::close(err_pipe[0]);
		::close(err_pipe[1]);
		restore_signals();
		const int sig = static_cast<int>(g_launch_startup_signal);
		return (sig > 0) ? (128 + sig) : 130;
	}

	const pid_t child = ::fork();
	if (child < 0) {
		const int e = errno;
		::close(err_pipe[0]);
		::close(err_pipe[1]);
		restore_signals();
		set_err(err, std::string("fork() failed: ") + std::strerror(e));
		return 1;
	}

	if (child == 0) {
		::close(err_pipe[0]);
		if (child_has_int)  (void)::sigaction(SIGINT, &child_int, nullptr);
		if (child_has_quit) (void)::sigaction(SIGQUIT, &child_quit, nullptr);
		if (has_tstp)       (void)::sigaction(SIGTSTP, &cur_tstp, nullptr);
		if (child_has_term) (void)::sigaction(SIGTERM, &child_term, nullptr);
		if (child_has_hup)  (void)::sigaction(SIGHUP, &child_hup, nullptr);
		if (saved_orig_signals && saved_orig_signals->has_pipe)
			(void)::sigaction(SIGPIPE, &saved_orig_signals->old_pipe, nullptr);
		(void)::sigprocmask(SIG_SETMASK, &old_mask, nullptr);

		::execve(resolved_binary.c_str(), cargv.data(), cenvp.data());
		if (errno == ENOEXEC)
			::execve("/bin/sh", sh_cargv.data(), cenvp.data());

		const int exec_err = errno;
		(void)::write(err_pipe[1], &exec_err, sizeof(exec_err));
		::_exit(127);
	}

	::close(err_pipe[1]);
	g_launch_child_pid = static_cast<sig_atomic_t>(child);
	(void)::sigprocmask(SIG_SETMASK, &old_mask, nullptr);

	/* Read child execve errno if execve failed (EOF immediately on successful execve due to FD_CLOEXEC). */
	int child_exec_errno = 0;
	size_t got = 0u;
	char *ebuf = reinterpret_cast<char *>(&child_exec_errno);
	while (got < sizeof(child_exec_errno)) {
		const ssize_t n = ::read(err_pipe[0], ebuf + got, sizeof(child_exec_errno) - got);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (n == 0)
			break;
		got += static_cast<size_t>(n);
	}
	::close(err_pipe[0]);
	if (got != sizeof(child_exec_errno))
		child_exec_errno = 0;

	int status = 0;
	bool term_escalation_started = false;
	std::chrono::steady_clock::time_point kill_deadline{};

	while (true) {
		if (g_launch_term_signal != 0 && !term_escalation_started) {
			term_escalation_started = true;
			kill_deadline = std::chrono::steady_clock::now() +
					std::chrono::milliseconds(kTermGraceMs);
		}
		const int wflags = term_escalation_started ? WNOHANG : WUNTRACED;
		const pid_t w = ::waitpid(child, &status, wflags);
		if (w == child) {
			if (WIFSTOPPED(status)) {
				/* Mirror child stop on parent and resume child when parent is resumed. */
				(void)::raise(SIGSTOP);
				(void)::kill(child, SIGCONT);
				continue;
			}
			break;
		}
		if (w == 0) {
			/* Non-blocking grace period after forwarding SIGTERM/SIGHUP. */
			if (std::chrono::steady_clock::now() >= kill_deadline) {
				(void)::kill(child, SIGKILL);
				while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
				break;
			}
			::usleep(50000);
			continue;
		}
		if (errno == EINTR) {
			if (g_launch_term_signal != 0 && !term_escalation_started) {
				term_escalation_started = true;
				kill_deadline = std::chrono::steady_clock::now() +
						std::chrono::milliseconds(kTermGraceMs);
			}
			continue;
		}
		const int e = errno;
		restore_signals();
		set_err(err, std::string("waitpid() failed: ") + std::strerror(e));
		return 1;
	}

	restore_signals();

	if (child_exec_errno != 0) {
		set_err(err, "failed to exec " + resolved_binary + ": " + std::strerror(child_exec_errno));
		return 127;
	}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	if (WIFSIGNALED(status))
		return 128 + WTERMSIG(status);
	return 1;
}

void print_launch_usage()
{
	const std::string mode_list =
		join_canonical_names(canonical_exec_mode_names_with_auto(), " | ");
	const std::string kv_list = join_canonical_names(canonical_kv_type_names(), " | ");
	std::printf(
		"Usage:\n"
		"  cinder launch <agent> [MODEL] [options] [-- <agent args...>]\n"
		"  cinder launch env [MODEL] [options]\n"
		"  cinder launch exec [MODEL] [options] -- <cmd> [args...]\n"
		"\n"
		"Agents:\n"
		"  claude        Launch Claude Code against Cinder's Anthropic /v1/messages API\n"
		"  codex         Launch OpenAI Codex CLI against Cinder's /v1/responses API\n"
		"  opencode      Launch OpenCode with an ephemeral Cinder OpenAI-compatible "
		"provider\n"
		"  pi            Launch Pi with an ephemeral -e extension registering provider "
		"'cinder'\n"
		"  omp           Launch OMP with an ephemeral -e extension registering provider "
		"'cinder'\n"
		"  env           Print shell-escaped `export ...` lines for `eval \"$(cinder "
		"launch env)\"`\n"
		"  exec          Run any command after `--` with OpenAI + Anthropic env vars "
		"configured\n"
		"\n"
		"Server Discovery (smart attach-first):\n"
		"  -m, --model <MODEL>          Model ID (attach) or checkpoint path / cached ID / "
		"HF ref (managed)\n"
		"  --url <http://host:port|unix:/path>\n"
		"                               Attach directly to a running Cinder server or "
		"router\n"
		"  --api-key <key>              API/Bearer key (default: $CINDER_API_KEY or "
		"\"cinder\")\n"
		"  --managed                    Force spawning a dedicated ephemeral cinder-serve\n"
		"  --no-pull                    Never auto-pull an uncached HF model reference\n"
		"\n"
		"Managed Server Options (when spawning cinder-serve):\n"
		"  --mode <mode>                Engine execution mode (%s)\n"
		"  --kv-type <type>             KV cache format (%s)\n"
		"  --context-len <N|auto>       Context / KV cache length (default: auto for "
		"managed)\n"
		"  --serve-arg <arg>            Extra flag forwarded to cinder-serve (repeatable)\n"
		"  --startup-timeout <sec>      Managed server readiness timeout (default: 120)\n"
		"\n"
		"Inspection:\n"
		"  --print-env                  Print shell-escaped `export ...` lines and exit "
		"(unsupported with pi/omp)\n"
		"  --dry-run                    Print resolved endpoint, env, and command without "
		"running\n"
		"  -h, --help                   Show this help message\n",
		mode_list.c_str(), kv_list.c_str());
}

} /* namespace */

std::string normalize_launch_base_url(std::string url)
{
	if (is_unix_base_url(url)) {
		std::string normalized;
		if (cinder::normalize_http_base_url(url, normalized) == 0)
			url = std::move(normalized);
	}
	const size_t scheme_end = url.find("://");
	const size_t path_start = (scheme_end == std::string::npos)
					  ? 0u
					  : url.find('/', scheme_end + 3u);
	if (path_start == std::string::npos)
		return url;

	std::string auth = url.substr(0u, path_start);
	std::string path = url.substr(path_start);

	while (!path.empty() && path.back() == '/')
		path.pop_back();
	constexpr std::string_view kV1 = "/v1";
	if (path.size() >= kV1.size() && path.compare(path.size() - kV1.size(), kV1.size(), kV1) == 0) {
		path.resize(path.size() - kV1.size());
		while (!path.empty() && path.back() == '/')
			path.pop_back();
	}
	return auth + path;
}

int parse_launch_args(const std::vector<std::string> &args, LaunchOptions &out, std::string &err)
{
	out = LaunchOptions{};
	err.clear();

	if (const char *env_key = std::getenv("CINDER_API_KEY"); env_key && env_key[0] != '\0')
		out.api_key = env_key;

	if (args.empty()) {
		err = "missing target agent (expected claude | codex | opencode | pi | omp | env | exec)";
		return -EINVAL;
	}
	if (args[0] == "-h" || args[0] == "--help") {
		out.help = true;
		return 0;
	}
	if (!parse_target(args[0], out.target)) {
		err = "unknown launch target '" + args[0] +
		      "' (expected claude | codex | opencode | pi | omp | env | exec)";
		return -EINVAL;
	}
	if (out.target == LaunchTarget::Env)
		out.print_env = true;

	bool have_model = false;

	auto take_value = [&](size_t &i, const std::string &arg, const std::string &flag_name, std::string &val) -> bool {
		const size_t eq = arg.find('=');
		if (eq != std::string::npos) {
			val = arg.substr(eq + 1u);
			return true;
		}
		if (i + 1u >= args.size()) {
			err = flag_name + " requires a value";
			return false;
		}
		val = args[++i];
		return true;
	};

	auto match_flag = [](const std::string &arg, const char *f1, const char *f2 = nullptr) -> bool {
		auto check = [&](const char *f) {
			if (!f)
				return false;
			const size_t n = std::strlen(f);
			return arg == f || (arg.size() > n && arg.compare(0u, n, f) == 0 && arg[n] == '=');
		};
		return check(f1) || check(f2);
	};

	for (size_t i = 1u; i < args.size(); ++i) {
		const std::string &arg = args[i];
		if (arg == "--") {
			out.extra_args.insert(out.extra_args.end(),
					      args.begin() + static_cast<std::ptrdiff_t>(i + 1u),
					      args.end());
			break;
		}
		if (arg == "-h" || arg == "--help") {
			out.help = true;
			return 0;
		}
		if (arg == "--managed") {
			out.managed = true;
			continue;
		}
		if (arg == "--print-env") {
			out.print_env = true;
			continue;
		}
		if (arg == "--dry-run") {
			out.dry_run = true;
			continue;
		}
		if (arg == "--no-pull") {
			out.no_pull = true;
			continue;
		}

		std::string val;
		if (match_flag(arg, "-m", "--model")) {
			if (!take_value(i, arg, "--model", val) || val.empty()) {
				if (err.empty())
					err = "--model requires a non-empty value";
				return -EINVAL;
			}
			if (have_model) {
				err = "model specified more than once";
				return -EINVAL;
			}
			out.model  = val;
			have_model = true;
		} else if (match_flag(arg, "--url")) {
			if (!take_value(i, arg, "--url", val) || val.empty()) {
				if (err.empty())
					err = "--url requires a non-empty http:// URL";
				return -EINVAL;
			}
			out.url = val;
		} else if (match_flag(arg, "--api-key")) {
			if (!take_value(i, arg, "--api-key", val))
				return -EINVAL;
			out.api_key = val;
		} else if (match_flag(arg, "--mode")) {
			if (!take_value(i, arg, "--mode", val) || !is_canonical_exec_mode(val)) {
				if (err.empty()) {
					err = "invalid --mode '" + val + "' (expected " +
					      join_canonical_names(
						      canonical_exec_mode_names_with_auto(),
						      " | ") +
					      ")";
				}
				return -EINVAL;
			}
			out.mode = val;
		} else if (match_flag(arg, "--kv-type")) {
			if (!take_value(i, arg, "--kv-type", val) || !is_canonical_kv_type(val)) {
				if (err.empty()) {
					err = "invalid --kv-type '" + val + "' (expected " +
					      join_canonical_names(canonical_kv_type_names(),
					                           " | ") +
					      ")";
				}
				return -EINVAL;
			}
			out.kv_type = val;
		} else if (match_flag(arg, "--context-len")) {
			if (!take_value(i, arg, "--context-len", val))
				return -EINVAL;
			if (val == "auto") {
				out.context_len          = 0u;
				out.context_len_explicit = true;
			} else if (!parse_u32_strict(val, out.context_len) || out.context_len == 0u) {
				err = "invalid --context-len '" + val + "' (expected positive integer or 'auto')";
				return -EINVAL;
			} else {
				out.context_len_explicit = true;
			}
		} else if (match_flag(arg, "--serve-arg")) {
			if (!take_value(i, arg, "--serve-arg", val))
				return -EINVAL;
			out.serve_args.push_back(val);
		} else if (match_flag(arg, "--startup-timeout")) {
			if (!take_value(i, arg, "--startup-timeout", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.startup_timeout_sec) ||
			    out.startup_timeout_sec == 0u || out.startup_timeout_sec > 3600u) {
				err = "invalid --startup-timeout '" + val + "' (expected 1..3600)";
				return -EINVAL;
			}
		} else if (!arg.empty() && arg[0] != '-') {
			if (have_model) {
				err = "unexpected positional argument '" + arg + "' (pass agent flags after '--')";
				return -EINVAL;
			}
			out.model  = arg;
			have_model = true;
		} else {
			err = "unknown option '" + arg + "' (pass agent flags after '--')";
			return -EINVAL;
		}
	}

	if (!out.url.empty() && !validate_http_base_url(out.url, err))
		return -EINVAL;
	if (!out.url.empty() && is_unix_base_url(out.url) && out.target != LaunchTarget::Env &&
	    out.target != LaunchTarget::Exec && !out.print_env) {
		err = "target '" + std::string(target_name(out.target)) +
		      "' requires an http:// TCP URL (unix: sockets are supported only for 'env', "
		      "'exec', or '--print-env')";
		return -EINVAL;
	}
	if (!out.url.empty() && out.managed) {
		err = "--managed cannot be combined with --url";
		return -EINVAL;
	}
	if (out.managed && out.model.empty()) {
		err = "--managed requires a <MODEL> argument";
		return -EINVAL;
	}
	if (out.managed && out.print_env) {
		err = "--print-env / 'env' cannot be combined with --managed (an ephemeral server cannot outlive the command)";
		return -EINVAL;
	}
	if (out.print_env && (out.target == LaunchTarget::Pi || out.target == LaunchTarget::Omp)) {
		err = "--print-env is not supported with '" + std::string(target_name(out.target)) +
		      "' (requires an ephemeral -e extension file); use 'cinder launch env' or launch '" +
		      std::string(target_name(out.target)) + "' directly";
		return -EINVAL;
	}
	if (out.target == LaunchTarget::Env && !out.extra_args.empty()) {
		err = "'cinder launch env' does not accept trailing command arguments after '--' (use 'cinder launch exec' instead)";
		return -EINVAL;
	}
	if (out.target == LaunchTarget::Exec && !out.print_env && out.extra_args.empty()) {
		err = "'cinder launch exec' requires a command after '--' (e.g. cinder launch exec -- env)";
		return -EINVAL;
	}

	return 0;
}

int probe_launch_models(const std::string &base_url,
			const std::string &api_key,
			int timeout_ms,
			std::vector<DiscoveredModel> &out_models,
			std::string *err,
			int *out_http_status,
			const volatile sig_atomic_t *cancel_flag)
{
	out_models.clear();
	if (out_http_status)
		*out_http_status = 0;

	HttpRequestOptions hopts;
	hopts.timeout_ms   = (timeout_ms > 0) ? timeout_ms : 2000;
	hopts.bearer_token = api_key;
	hopts.cancel_flag  = cancel_flag;

	HttpResponse resp;
	const int rc = http_get(normalize_launch_base_url(base_url) + "/v1/models", hopts, resp, err);
	if (rc != 0)
		return rc;
	if (out_http_status)
		*out_http_status = resp.status;
	if (resp.status == 401 || resp.status == 403) {
		set_err(err, "GET /v1/models returned HTTP " + std::to_string(resp.status) + " (unauthorized)");
		return -EACCES;
	}
	if (resp.status < 200 || resp.status >= 300) {
		set_err(err, "GET /v1/models returned HTTP " + std::to_string(resp.status));
		return -EIO;
	}
	JsonValue root;
	std::string perr;
	if (json_parse(resp.body, root, &perr) != 0 || !root.is_object()) {
		set_err(err, "invalid JSON from GET /v1/models" + (perr.empty() ? std::string() : (": " + perr)));
		return -EIO;
	}
	const JsonValue *data = root.find("data");
	if (!data || !data->is_array()) {
		set_err(err, "GET /v1/models response missing 'data' array");
		return -EIO;
	}
	for (const auto &item : data->as_array()) {
		if (!item.is_object())
			continue;
		const JsonValue *id = item.find("id");
		if (!id || !id->is_string() || id->as_string().empty())
			continue;
		DiscoveredModel dm;
		dm.id = id->as_string();
		if (const JsonValue *cl = item.find("context_length"); cl && cl->is_number() && cl->as_int(0) > 0) {
			dm.context_length = static_cast<uint32_t>(cl->as_int(0));
		} else if (const JsonValue *ml = item.find("max_model_len"); ml && ml->is_number() && ml->as_int(0) > 0) {
			dm.context_length = static_cast<uint32_t>(ml->as_int(0));
		}
		out_models.push_back(std::move(dm));
	}
	return 0;
}

bool model_matches_discovered(std::string_view model, const std::vector<DiscoveredModel> &models)
{
	if (model.empty())
		return false;
	for (const auto &m : models) {
		if (m.id == model)
			return true;
	}
	return false;
}

std::string match_discovered_model_id(std::string_view model,
				      const std::vector<DiscoveredModel> &models,
				      const std::string &models_dir)
{
	if (model.empty())
		return {};
	for (const auto &m : models) {
		if (m.id == model)
			return m.id;
	}

	/* Also match the default alias `cinder serve <MODEL>` advertises when `<MODEL>` resolves
	 * locally (e.g. cached `owner/repo` -> `owner--repo`, `/path/x.gguf` -> `x.gguf`, or HF
	 * snapshot path -> `owner/repo`) without triggering any network pull. */
	const std::string effective_dir = models_dir.empty() ? default_models_dir() : models_dir;
	const std::string resolved = resolve_model_arg(std::string(model), effective_dir);
	if (!resolved.empty()) {
		const std::string alias = cinder::engine::derive_default_model_alias(resolved);
		for (const auto &m : models) {
			if (m.id == alias)
				return m.id;
		}
	} else if (looks_like_local_path(model)) {
		const std::string alias = cinder::engine::derive_default_model_alias(std::string(model));
		for (const auto &m : models) {
			if (m.id == alias)
				return m.id;
		}
	}
	return {};
}

int resolve_launch_endpoint(const LaunchOptions &opts,
			    const std::string &default_probe_url,
			    LaunchEndpoint &out,
			    std::string *err,
			    const std::string &models_dir_override)
{
	out = LaunchEndpoint{};

	/* Case 1: Explicit --url attaches directly. */
	if (!opts.url.empty()) {
		out.base_url = normalize_launch_base_url(opts.url);
		std::string perr;
		int http_status = 0;
		const int prc = probe_launch_models(out.base_url, opts.api_key, 3000,
						    out.available_models, &perr, &http_status);
		if (opts.model.empty()) {
			if (prc == -EACCES && http_status > 0) {
				set_err(err, out.base_url + "/v1/models rejected authentication (HTTP " +
					     std::to_string(http_status) +
					     "); pass --api-key <key> or set CINDER_API_KEY");
				return -EACCES;
			}
			if (prc != 0) {
				set_err(err, "failed to query " + out.base_url + "/v1/models: " + perr);
				return prc;
			}
			if (out.available_models.empty()) {
				set_err(err, out.base_url + "/v1/models returned no models (pass --model <id> explicitly)");
				return -ENOENT;
			}
			out.model_id = out.available_models[0].id;
		} else {
			if (prc == -EACCES && http_status > 0) {
				set_err(err, out.base_url + "/v1/models rejected authentication (HTTP " +
					     std::to_string(http_status) +
					     "); pass --api-key <key> or set CINDER_API_KEY");
				return -EACCES;
			}
			if (prc != 0) {
				if (!opts.dry_run && !opts.print_env) {
					set_err(err, "failed to query " + out.base_url + "/v1/models: " + perr);
					return prc;
				}
				out.model_id = opts.model;
				out.warning  = "could not reach " + out.base_url + "/v1/models (" + perr +
					       "); proceeding with '" + opts.model + "'";
			} else {
				const std::string matched =
					match_discovered_model_id(opts.model, out.available_models, models_dir_override);
				if (!matched.empty()) {
					out.model_id = matched;
				} else {
					out.model_id = opts.model;
					if (!out.available_models.empty()) {
						out.warning = "model '" + opts.model + "' was not listed by " + out.base_url +
							      "/v1/models; proceeding anyway";
					}
				}
			}
		}
		return 0;
	}

	/* Case 2: Forced --managed. */
	if (opts.managed) {
		out.uses_managed = true;
		out.model_id     = opts.model;
		return 0;
	}

	/* Case 3: Smart attach-first probe on default local server/router URL. */
	const std::string probe_url = normalize_launch_base_url(
		default_probe_url.empty() ? std::string(kDefaultServeUrl) : default_probe_url);
	std::vector<DiscoveredModel> discovered;
	std::string perr;
	int http_status = 0;
	const int prc = probe_launch_models(probe_url, opts.api_key, kDefaultProbeMs,
					    discovered, &perr, &http_status);

	/* Distinguish auth failures, timeouts, and other errors from "no server listening" (-ECONNREFUSED)
	 * so a key-protected or busy running server never triggers a duplicate managed model load. */
	if (prc == -EACCES && http_status > 0) {
		set_err(err, "Cinder server at " + probe_url + " rejected authentication (HTTP " +
			     std::to_string(http_status) +
			     "); pass --api-key <key> or set CINDER_API_KEY (or pass --managed to start a separate server)");
		return -EACCES;
	}
	if (prc == -ETIMEDOUT) {
		set_err(err, "Cinder server at " + probe_url +
			     " timed out responding to /v1/models (server may be busy; pass --url <U> or --managed)");
		return -ETIMEDOUT;
	}
	if (prc != 0 && prc != -ECONNREFUSED) {
		set_err(err, "failed to probe Cinder server at " + probe_url + ": " + perr +
			     " (pass --url <U> or --managed)");
		return prc;
	}

	if (opts.model.empty()) {
		if (prc != 0) {
			set_err(err, "no running Cinder server found at " + probe_url +
				     " (pass <MODEL> to start a managed server, --url <U>, or start 'cinder serve')");
			return -ECONNREFUSED;
		}
		if (discovered.empty()) {
			set_err(err, probe_url + "/v1/models returned no models (pass <MODEL> explicitly)");
			return -ENOENT;
		}
		out.base_url         = probe_url;
		out.model_id         = discovered[0].id;
		out.available_models = std::move(discovered);
		out.uses_managed     = false;
		return 0;
	}

	/* Model was specified: reuse running server if it already serves this model (exact ID or default alias). */
	if (prc == 0) {
		const std::string matched = match_discovered_model_id(opts.model, discovered, models_dir_override);
		if (!matched.empty()) {
			out.base_url         = probe_url;
			out.model_id         = matched;
			out.available_models = std::move(discovered);
			out.uses_managed     = false;
			return 0;
		}
	}

	/* Otherwise fall back to managed server (unless --print-env / env). */
	if (opts.print_env) {
		set_err(err, "cannot use 'env' / --print-env when model '" + opts.model +
			     "' is not already served at " + probe_url +
			     " (start 'cinder serve' first or pass --url <U>)");
		return -ENOTSUP;
	}

	if (prc == 0 && !discovered.empty()) {
		std::string served;
		for (size_t i = 0u; i < discovered.size() && i < 4u; ++i) {
			if (i > 0u)
				served += ", ";
			served += discovered[i].id;
		}
		if (discovered.size() > 4u)
			served += ", ...";
		out.info = "running server at " + probe_url + " does not list '" + opts.model +
			   "' (serving: " + served + "); starting managed cinder-serve";
	}

	out.uses_managed = true;
	out.model_id     = opts.model;
	return 0;
}

LaunchPlan build_launch_plan(const LaunchOptions &opts,
			     const LaunchEndpoint &endpoint,
			     const std::string &temp_dir_placeholder)
{
	LaunchPlan plan;
	plan.target               = opts.target;
	plan.base_url             = normalize_launch_base_url(endpoint.base_url);
	plan.model_id             = endpoint.model_id;
	plan.uses_managed         = endpoint.uses_managed;
	plan.temp_dir_placeholder = temp_dir_placeholder;

	const std::string base_v1 = plan.base_url.empty() ? std::string() : (plan.base_url + "/v1");
	const std::string api_key = opts.api_key.empty() ? std::string(kPlaceholderApiKey) : opts.api_key;
	const uint32_t fallback_ctx = endpoint.uses_managed ? opts.context_len : 0u;

	auto add_env = [&](std::string k, std::string v) {
		plan.env_vars.emplace_back(std::move(k), std::move(v));
	};

	add_env("CINDER_BASE_URL", plan.base_url);
	add_env("CINDER_MODEL", plan.model_id);

	switch (opts.target) {
	case LaunchTarget::Claude:
		add_env("ANTHROPIC_BASE_URL", plan.base_url);
		add_env("ANTHROPIC_AUTH_TOKEN", api_key);
		add_env("ANTHROPIC_API_KEY", "");
		add_env("ANTHROPIC_MODEL", plan.model_id);
		add_env("ANTHROPIC_DEFAULT_SONNET_MODEL", plan.model_id);
		add_env("ANTHROPIC_DEFAULT_OPUS_MODEL", plan.model_id);
		add_env("ANTHROPIC_DEFAULT_HAIKU_MODEL", plan.model_id);
		add_env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
		plan.env_unsets = {
			"CLAUDE_CODE_USE_BEDROCK",
			"CLAUDE_CODE_USE_VERTEX",
			"CLAUDE_CODE_USE_FOUNDRY",
			"ANTHROPIC_CUSTOM_HEADERS",
		};
		plan.binary = "claude";
		plan.argv   = {"claude", "--model", plan.model_id};
		break;

	case LaunchTarget::Codex:
		add_env("OPENAI_BASE_URL", base_v1);
		add_env("OPENAI_API_KEY", api_key);
		plan.binary = "codex";
		plan.argv   = {
			"codex",
			"-c", "model_provider=\"cinder\"",
			"-c", "model_providers.cinder.name=\"Cinder\"",
			"-c", "model_providers.cinder.base_url=" + toml_quote(base_v1),
			"-c", "model_providers.cinder.wire_api=\"responses\"",
			"-c", "model_providers.cinder.env_key=\"OPENAI_API_KEY\"",
			"-m", plan.model_id,
		};
		break;

	case LaunchTarget::OpenCode:
		add_env("OPENAI_BASE_URL", base_v1);
		add_env("OPENAI_API_KEY", api_key);
		add_env("OPENCODE_CONFIG_CONTENT",
			build_opencode_config_json(base_v1, api_key, plan.model_id,
						   endpoint.available_models, fallback_ctx));
		plan.binary = "opencode";
		plan.argv   = {"opencode", "--model", "cinder/" + plan.model_id};
		break;

	case LaunchTarget::Pi:
	case LaunchTarget::Omp: {
		/* Register the ephemeral "cinder" provider via `-e <temp-dir>/cinder-provider.js`
		 * without overriding PI_CODING_AGENT_DIR so the user's extensions, skills, settings,
		 * named profiles, auth, and per-cwd session history stay completely intact, and no
		 * API key secret is ever written to disk. */
		plan.needs_temp_dir = true;
		add_env("OPENAI_BASE_URL", base_v1);
		add_env("OPENAI_API_KEY", api_key);
		const std::string ext_rel  = "cinder-provider.js";
		const std::string ext_path = temp_dir_placeholder + "/" + ext_rel;
		const std::string key_expr = (opts.target == LaunchTarget::Pi) ? "$OPENAI_API_KEY" : "OPENAI_API_KEY";
		plan.temp_files[ext_rel] = build_pi_provider_extension_js(
			base_v1, key_expr, plan.model_id, endpoint.available_models, fallback_ctx);
		if (opts.target == LaunchTarget::Pi) {
			plan.binary = "pi";
			plan.argv   = {"pi", "-e", ext_path, "--provider", "cinder", "--model", plan.model_id};
		} else {
			plan.binary = "omp";
			plan.argv   = {"omp", "-e", ext_path, "--model", "cinder/" + plan.model_id};
		}
		break;
	}

	case LaunchTarget::Env:
	case LaunchTarget::Exec:
		add_env("OPENAI_BASE_URL", base_v1);
		add_env("OPENAI_API_KEY", api_key);
		add_env("OPENAI_MODEL", plan.model_id);
		add_env("ANTHROPIC_BASE_URL", plan.base_url);
		add_env("ANTHROPIC_AUTH_TOKEN", api_key);
		add_env("ANTHROPIC_API_KEY", api_key);
		add_env("ANTHROPIC_MODEL", plan.model_id);
		if (opts.target == LaunchTarget::Exec && !opts.extra_args.empty()) {
			plan.binary = opts.extra_args[0];
			plan.argv   = opts.extra_args;
		}
		break;
	}

	if (opts.target != LaunchTarget::Exec && opts.target != LaunchTarget::Env) {
		for (const auto &a : opts.extra_args)
			plan.argv.push_back(a);
	}

	return plan;
}

std::string shell_quote_posix(std::string_view value)
{
	std::string out;
	out.reserve(value.size() + 2u);
	out.push_back('\'');
	for (char c : value) {
		if (c == '\'')
			out += "'\\''";
		else
			out.push_back(c);
	}
	out.push_back('\'');
	return out;
}

std::string format_launch_env_shell(const LaunchPlan &plan)
{
	std::ostringstream oss;
	for (const auto &k : plan.env_unsets)
		oss << "unset " << k << "\n";
	for (const auto &[k, v] : plan.env_vars)
		oss << "export " << k << "=" << shell_quote_posix(v) << "\n";
	return oss.str();
}

std::string format_launch_dry_run(const LaunchPlan &plan)
{
	std::ostringstream oss;
	oss << "Target:   " << target_name(plan.target) << "\n"
	    << "Endpoint: " << (plan.base_url.empty() ? "<managed http://127.0.0.1:<ephemeral>>" : plan.base_url)
	    << (plan.uses_managed ? " (managed cinder-serve)" : " (attached)") << "\n"
	    << "Model:    " << plan.model_id << "\n";
	if (!plan.env_unsets.empty()) {
		oss << "Unset:\n";
		for (const auto &k : plan.env_unsets)
			oss << "  " << k << "\n";
	}
	oss << "Env:\n";
	for (const auto &[k, v] : plan.env_vars) {
		std::string display_val = v;
		if (is_secret_env_key(k) && !v.empty() && v != kPlaceholderApiKey)
			display_val = "<redacted>";
		else if (k == "OPENCODE_CONFIG_CONTENT")
			display_val = redact_opencode_json_for_display(v);
		oss << "  " << k << "=" << shell_quote_posix(display_val) << "\n";
	}
	if (!plan.temp_files.empty()) {
		oss << "Temp files:\n";
		for (const auto &[name, _] : plan.temp_files)
			oss << "  " << name << "\n";
	}
	if (!plan.argv.empty()) {
		oss << "Command:\n  ";
		for (size_t i = 0u; i < plan.argv.size(); ++i) {
			if (i > 0u)
				oss << ' ';
			oss << shell_quote_posix(plan.argv[i]);
		}
		oss << "\n";
	}
	return oss.str();
}

std::string find_executable_in_path(const std::string &name, const char *path_override)
{
	if (name.empty())
		return {};
	if (name.find('/') != std::string::npos)
		return is_regular_executable(name) ? name : std::string();

	const char *path_env = path_override ? path_override : std::getenv("PATH");
	if (!path_env || path_env[0] == '\0')
		return {};

	const std::string_view psv(path_env);
	size_t pos = 0u;
	while (pos <= psv.size()) {
		const size_t colon = psv.find(':', pos);
		const std::string_view dir = (colon == std::string_view::npos)
						     ? psv.substr(pos)
						     : psv.substr(pos, colon - pos);
		std::string cand = dir.empty() ? ("./" + name) : (std::string(dir) + "/" + name);
		if (is_regular_executable(cand))
			return cand;
		if (colon == std::string_view::npos)
			break;
		pos = colon + 1u;
	}
	return {};
}

int execute_launch_plan_supervised(const LaunchPlan &plan,
				   const std::string &resolved_binary,
				   std::string *err)
{
	return execute_launch_plan_supervised_impl(plan, resolved_binary, err, nullptr);
}

std::vector<std::string> build_managed_serve_args(const LaunchOptions &opts)
{
	auto has_ctx_override = [](const std::vector<std::string> &args) {
		for (const auto &a : args) {
			if (a == "--context-len" || a == "--context" ||
			    a.rfind("--context-len=", 0u) == 0u || a.rfind("--context=", 0u) == 0u) {
				return true;
			}
		}
		return false;
	};

	std::vector<std::string> serve_args;
	if (!opts.mode.empty()) {
		serve_args.push_back("--mode");
		serve_args.push_back(opts.mode);
	}
	if (!opts.kv_type.empty()) {
		serve_args.push_back("--kv-type");
		serve_args.push_back(opts.kv_type);
	}
	if (opts.context_len > 0u) {
		serve_args.push_back("--context-len");
		serve_args.push_back(std::to_string(opts.context_len));
	} else if (!has_ctx_override(opts.serve_args)) {
		serve_args.push_back("--context-len");
		serve_args.push_back("auto");
	}
	for (const auto &a : opts.serve_args)
		serve_args.push_back(a);
	return serve_args;
}

int cmd_launch(const InstallPaths &paths, const std::vector<std::string> &args)
{
	LaunchOptions opts;
	std::string perr;
	if (parse_launch_args(args, opts, perr) != 0) {
		std::fprintf(stderr, "cinder launch: %s\nRun 'cinder launch --help' for usage.\n", perr.c_str());
		return 2;
	}
	if (opts.help) {
		print_launch_usage();
		return 0;
	}

	/* Dry-run or --print-env don't require the agent binary to be installed. */
	const bool will_exec_agent = !opts.dry_run && !opts.print_env && opts.target != LaunchTarget::Env;
	std::string resolved_binary;
	if (will_exec_agent) {
		const std::string want_bin = (opts.target == LaunchTarget::Exec)
						     ? opts.extra_args[0]
						     : std::string(target_name(opts.target));
		resolved_binary = find_executable_in_path(want_bin);
		if (resolved_binary.empty()) {
			std::fprintf(stderr, "cinder launch: executable '%s' not found on PATH.\n%s\n",
				     want_bin.c_str(), target_install_hint(opts.target));
			return 127;
		}
	}

	LaunchEndpoint ep;
	std::string rerr;
	const int rrc = resolve_launch_endpoint(opts, kDefaultServeUrl, ep, &rerr);
	if (rrc != 0) {
		std::fprintf(stderr, "cinder launch: %s\n", rerr.c_str());
		return (rrc == -EINVAL || rrc == -ENOTSUP) ? 2 : 1;
	}
	if (!ep.warning.empty())
		std::fprintf(stderr, "[cinder launch] warning: %s\n", ep.warning.c_str());
	if (!ep.uses_managed) {
		const std::string ignored = format_managed_only_flags_list(opts);
		if (!ignored.empty()) {
			std::fprintf(stderr,
				     "[cinder launch] warning: ignoring managed-only flag(s) (%s) when attaching to %s (pass --managed to start a dedicated server)\n",
				     ignored.c_str(), ep.base_url.c_str());
		}
	}

	if (opts.dry_run) {
		if (!ep.info.empty())
			std::fprintf(stderr, "[cinder launch] %s\n", ep.info.c_str());
		if (ep.uses_managed)
			ep.base_url = "http://127.0.0.1:<ephemeral>";
		const LaunchPlan plan = build_launch_plan(opts, ep);
		const std::string text = format_launch_dry_run(plan);
		std::fwrite(text.data(), 1u, text.size(), stdout);
		return 0;
	}

	/* Guard signals BEFORE spawning ManagedServeProcess so SIGINT/SIGTERM/SIGHUP during startup
	 * or teardown cleanly cancels and stops the managed server without orphaning it. Declaration
	 * order guarantees ~ManagedServeProcess() runs while startup_sig_guard is still active. */
	std::unique_ptr<LaunchStartupSignalGuard> startup_sig_guard;
	ManagedServeProcess managed_srv;
	if (ep.uses_managed) {
		if (!ep.info.empty())
			std::fprintf(stderr, "[cinder launch] %s\n", ep.info.c_str());

		bool pull_attempted = false;
		std::string merr;
		const std::string resolved_model = resolve_or_pull_model_arg(
			paths, opts.model, default_models_dir(), !opts.no_pull, &pull_attempted, &merr);
		if (resolved_model.empty()) {
			if (pull_attempted && !merr.empty())
				std::fprintf(stderr, "cinder launch: %s\n", merr.c_str());
			else
				std::fprintf(stderr, "cinder launch: model not found: %s\n", opts.model.c_str());
			return 1;
		}

		std::vector<std::string> serve_args = build_managed_serve_args(opts);

		if (engine_args_require_hip(serve_args)) {
			const std::string sock = default_socket_path();
			const int drc = probe_macrdnad(sock);
			if (drc != 0) {
				const std::string msg = format_daemon_unavailable_error(sock, drc);
				std::fwrite(msg.data(), 1u, msg.size(), stderr);
				return 1;
			}
		}

		startup_sig_guard = std::make_unique<LaunchStartupSignalGuard>();

		std::fprintf(stderr, "[cinder launch] starting managed cinder-serve for %s...\n",
			     opts.model.c_str());
		ManagedServeConfig scfg;
		scfg.model_path            = resolved_model;
		scfg.extra_args            = std::move(serve_args);
		scfg.startup_timeout_sec   = opts.startup_timeout_sec;
		scfg.cancel_flag           = &g_launch_startup_cancel;
		scfg.isolate_process_group = true;

		std::string serr;
		const int src = managed_srv.start(paths, scfg, &serr);
		if (src != 0) {
			std::fprintf(stderr, "cinder launch: %s\n", serr.c_str());
			if (src == -ECANCELED) {
				const int sig = static_cast<int>(g_launch_startup_signal);
				return (sig > 0) ? (128 + sig) : 130;
			}
			return 1;
		}
		if (g_launch_startup_cancel != 0) {
			const int sig = static_cast<int>(g_launch_startup_signal);
			return (sig > 0) ? (128 + sig) : 130;
		}

		ep.base_url = managed_srv.base_url();
		std::vector<DiscoveredModel> srv_models;
		std::string perr_post;
		const int post_rc = probe_launch_models(ep.base_url, opts.api_key, 3000, srv_models,
							&perr_post, nullptr, &g_launch_startup_cancel);
		if (g_launch_startup_cancel != 0) {
			const int sig = static_cast<int>(g_launch_startup_signal);
			return (sig > 0) ? (128 + sig) : 130;
		}
		if (post_rc == 0 && !srv_models.empty()) {
			if (opts.context_len > 0u) {
				for (auto &m : srv_models) {
					if (m.context_length == 0u)
						m.context_length = opts.context_len;
				}
			}
			ep.model_id         = srv_models[0].id;
			ep.available_models = std::move(srv_models);
		} else {
			ep.model_id = cinder::engine::derive_default_model_alias(resolved_model);
			std::fprintf(stderr,
				     "[cinder launch] warning: failed to query %s/v1/models after startup (%s); using model alias '%s'\n",
				     ep.base_url.c_str(),
				     perr_post.empty() ? "empty model list" : perr_post.c_str(),
				     ep.model_id.c_str());
		}
	}

	const LaunchPlan plan = build_launch_plan(opts, ep);

	if (opts.print_env) {
		const std::string text = format_launch_env_shell(plan);
		std::fwrite(text.data(), 1u, text.size(), stdout);
		return 0;
	}

	/* Path 1: Clean attach with no temp dir -> direct execve (zero wrapper process). */
	if (!plan.uses_managed && !plan.needs_temp_dir) {
		std::vector<std::string> argv_strs = plan.argv;
		std::vector<char *> cargv;
		cargv.reserve(argv_strs.size() + 1u);
		for (auto &s : argv_strs)
			cargv.push_back(s.data());
		cargv.push_back(nullptr);

		std::vector<std::string> env_strs = build_merged_env(plan.env_vars, plan.env_unsets);
		std::vector<char *> cenvp;
		cenvp.reserve(env_strs.size() + 1u);
		for (auto &s : env_strs)
			cenvp.push_back(s.data());
		cenvp.push_back(nullptr);

		::execve(resolved_binary.c_str(), cargv.data(), cenvp.data());
		if (errno == ENOEXEC) {
			std::string sh_bin = "/bin/sh";
			std::string resolved_bin_copy = resolved_binary;
			std::vector<char *> sh_cargv;
			sh_cargv.reserve(argv_strs.size() + 2u);
			sh_cargv.push_back(sh_bin.data());
			sh_cargv.push_back(resolved_bin_copy.data());
			for (size_t i = 1u; i < argv_strs.size(); ++i)
				sh_cargv.push_back(argv_strs[i].data());
			sh_cargv.push_back(nullptr);
			::execve("/bin/sh", sh_cargv.data(), cenvp.data());
		}
		std::fprintf(stderr, "cinder launch: failed to exec %s: %s\n",
			     resolved_binary.c_str(), std::strerror(errno));
		return 127;
	}

	/* Path 2: Managed server or temp config dir -> supervised foreground child + RAII cleanup. */
	std::string eerr;
	const int exit_code = execute_launch_plan_supervised_impl(
		plan, resolved_binary, &eerr, startup_sig_guard ? &startup_sig_guard->saved : nullptr);
	if (!eerr.empty())
		std::fprintf(stderr, "cinder launch: %s\n", eerr.c_str());
	return exit_code;
}

} /* namespace cinder::cli */
