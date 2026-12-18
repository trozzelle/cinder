/*
 * Cinder CLI: src/cli/cinder_models.cpp
 */

#include "cli/cinder_models.h"
#include "json.h"
#include "cli/cinder_daemon_check.h"
#include "model_fit.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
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

bool ends_with_ci(std::string_view s, std::string_view suffix)
{
	if (suffix.size() > s.size())
		return false;
	const size_t off = s.size() - suffix.size();
	for (size_t i = 0u; i < suffix.size(); ++i) {
		if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
		    std::tolower(static_cast<unsigned char>(suffix[i]))) {
			return false;
		}
	}
	return true;
}

bool starts_with_ci(std::string_view s, std::string_view prefix)
{
	if (prefix.size() > s.size())
		return false;
	for (size_t i = 0u; i < prefix.size(); ++i) {
		if (std::tolower(static_cast<unsigned char>(s[i])) !=
		    std::tolower(static_cast<unsigned char>(prefix[i]))) {
			return false;
		}
	}
	return true;
}

std::string basename_of(std::string_view path)
{
	size_t end = path.size();
	while (end > 1u && path[end - 1u] == '/')
		--end;
	size_t slash = path.rfind('/', end - 1u);
	if (slash == std::string_view::npos)
		return std::string(path.substr(0u, end));
	return std::string(path.substr(slash + 1u, end - slash - 1u));
}

std::string parent_dir(const std::string &path)
{
	if (path.empty())
		return {};
	size_t end = path.size();
	while (end > 1u && path[end - 1u] == '/')
		--end;
	size_t slash = path.rfind('/', end - 1u);
	if (slash == std::string::npos)
		return ".";
	if (slash == 0u)
		return "/";
	return path.substr(0u, slash);
}

bool path_exists_any(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && (S_ISREG(st.st_mode) || S_ISDIR(st.st_mode));
}

bool path_exists_dir(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

int mkdir_p(const std::string &dir)
{
	if (dir.empty())
		return -EINVAL;
	if (path_exists_dir(dir))
		return 0;
	std::string cur;
	size_t pos = 0u;
	if (dir[0] == '/') {
		cur = "/";
		pos = 1u;
	}
	while (pos <= dir.size()) {
		size_t next = dir.find('/', pos);
		std::string part = (next == std::string::npos) ? dir.substr(pos) : dir.substr(pos, next - pos);
		if (!part.empty()) {
			if (!cur.empty() && cur.back() != '/')
				cur.push_back('/');
			cur += part;
			if (!path_exists_dir(cur)) {
				if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST)
					return -errno;
			}
		}
		if (next == std::string::npos)
			break;
		pos = next + 1u;
	}
	return 0;
}

/* Case-insensitive glob matcher supporting '*' and '?'. */
bool glob_match_ci(std::string_view pattern, std::string_view text)
{
	size_t pi = 0u;
	size_t ti = 0u;
	size_t star_p = std::string_view::npos;
	size_t star_t = 0u;

	while (ti < text.size()) {
		if (pi < pattern.size() &&
		    (pattern[pi] == '?' ||
		     std::tolower(static_cast<unsigned char>(pattern[pi])) ==
			     std::tolower(static_cast<unsigned char>(text[ti])))) {
			++pi;
			++ti;
		} else if (pi < pattern.size() && pattern[pi] == '*') {
			star_p = pi++;
			star_t = ti;
		} else if (star_p != std::string_view::npos) {
			pi = star_p + 1u;
			ti = ++star_t;
		} else {
			return false;
		}
	}
	while (pi < pattern.size() && pattern[pi] == '*')
		++pi;
	return pi == pattern.size();
}

bool is_token_boundary(char c)
{
	return c == '/' || c == '-' || c == '_' || c == '.' || c == ' ';
}

/* Case-insensitive token-delimited match (e.g. "Q4_K_M" matches "foo-Q4_K_M.gguf" but not "IQ4_K_M"). */
bool token_match_ci(std::string_view text, std::string_view needle)
{
	if (needle.empty() || needle.size() > text.size())
		return false;
	const std::string lt = lower_ascii(text);
	const std::string ln = lower_ascii(needle);
	size_t pos = 0u;
	while ((pos = lt.find(ln, pos)) != std::string::npos) {
		const bool left_ok = (pos == 0u || is_token_boundary(lt[pos - 1u]));
		const size_t end = pos + ln.size();
		const bool right_ok = (end == lt.size() || is_token_boundary(lt[end]));
		if (left_ok && right_ok)
			return true;
		++pos;
	}
	return false;
}

bool substring_match_ci(std::string_view text, std::string_view needle)
{
	if (needle.empty())
		return false;
	return lower_ascii(text).find(lower_ascii(needle)) != std::string::npos;
}

/* Parse split GGUF filename suffix: "<stem>-00001-of-00004.gguf".
 * Returns true if path is a split shard, setting out_stem and out_shard_idx. */
bool parse_split_gguf(const std::string &path, std::string &out_stem, uint32_t &out_shard_idx)
{
	if (!ends_with_ci(path, ".gguf"))
		return false;
	const std::string no_ext = path.substr(0u, path.size() - 5u);
	/* Look for "-<digits>-of-<digits>" at the end of no_ext. */
	size_t i = no_ext.size();
	size_t total_end = i;
	while (i > 0u && std::isdigit(static_cast<unsigned char>(no_ext[i - 1u])))
		--i;
	if (i == total_end || total_end - i > 6u)
		return false;
	if (i < 4u || no_ext.compare(i - 4u, 4u, "-of-") != 0)
		return false;
	i -= 4u;
	size_t shard_end = i;
	while (i > 0u && std::isdigit(static_cast<unsigned char>(no_ext[i - 1u])))
		--i;
	if (i == shard_end || shard_end - i > 6u)
		return false;
	if (i == 0u || no_ext[i - 1u] != '-')
		return false;

	uint32_t idx = 0u;
	for (size_t k = i; k < shard_end; ++k)
		idx = idx * 10u + static_cast<uint32_t>(no_ext[k] - '0');

	out_stem      = no_ext.substr(0u, i - 1u);
	out_shard_idx = idx;
	return !out_stem.empty();
}

bool is_mlx_repo_file(const std::string &path)
{
	/* Only select top-level model files so nested auxiliary directories are skipped. */
	if (path.find('/') != std::string::npos)
		return false;
	const std::string lc = lower_ascii(path);
	if (lc == "config.json" ||
	    lc == "generation_config.json" ||
	    lc == "quantize_config.json" ||
	    lc == "hf_quant_config.json" ||
	    lc == "quantization_config.json" ||
	    lc == "model.safetensors.index.json" ||
	    lc == "vocab.json" ||
	    lc == "merges.txt" ||
	    lc == "special_tokens_map.json" ||
	    lc == "added_tokens.json" ||
	    lc == "tiktoken.model") {
		return true;
	}
	if (ends_with_ci(lc, ".safetensors") || ends_with_ci(lc, ".safetensors.index.json"))
		return true;
	if (starts_with_ci(lc, "tokenizer") || starts_with_ci(lc, "chat_template"))
		return true;
	return false;
}

struct GgufBundle {
	std::string              key;       /* canonical grouping key (lowercase) */
	std::string              stem;      /* display stem (without -NNNNN-of-MMMMM.gguf or .gguf) */
	bool                     is_split = false;
	std::vector<std::pair<uint32_t, HfTreeEntry>> shards;
};

std::vector<GgufBundle> group_gguf_bundles(const std::vector<HfTreeEntry> &files)
{
	std::map<std::string, GgufBundle> by_key;
	for (const auto &e : files) {
		if (!ends_with_ci(e.path, ".gguf"))
			continue;
		std::string stem;
		uint32_t shard_idx = 0u;
		bool is_split = parse_split_gguf(e.path, stem, shard_idx);
		if (!is_split)
			stem = e.path.substr(0u, e.path.size() - 5u);

		const std::string key = lower_ascii(is_split ? ("split:" + stem) : ("single:" + e.path));
		auto &b = by_key[key];
		if (b.key.empty()) {
			b.key      = key;
			b.stem     = stem;
			b.is_split = is_split;
		}
		b.shards.emplace_back(shard_idx, e);
	}

	std::vector<GgufBundle> bundles;
	bundles.reserve(by_key.size());
	for (auto &kv : by_key) {
		auto &b = kv.second;
		std::sort(b.shards.begin(), b.shards.end(), [](const auto &a, const auto &c) {
			if (a.first != c.first)
				return a.first < c.first;
			return a.second.path < c.second.path;
		});
		bundles.push_back(std::move(b));
	}
	std::sort(bundles.begin(), bundles.end(), [](const GgufBundle &a, const GgufBundle &b) {
		return a.shards.front().second.path < b.shards.front().second.path;
	});
	return bundles;
}

bool validate_repo_and_rev(const std::string &spec,
			   std::string &out_repo,
			   std::string &out_rev,
			   std::string &err)
{
	out_repo.clear();
	out_rev = "main";
	if (spec.empty()) {
		err = "empty repository specifier (expected owner/name[@rev])";
		return false;
	}
	for (unsigned char c : spec) {
		if (c < 0x20u || c == 0x7fu || std::isspace(c)) {
			err = "repository specifier contains whitespace or control characters";
			return false;
		}
	}

	size_t at = spec.find('@');
	if (at != std::string::npos) {
		if (spec.find('@', at + 1u) != std::string::npos) {
			err = "invalid repository specifier (multiple '@')";
			return false;
		}
		out_repo = spec.substr(0u, at);
		out_rev  = spec.substr(at + 1u);
	} else {
		out_repo = spec;
	}

	size_t slash = out_repo.find('/');
	if (slash == std::string::npos || out_repo.find('/', slash + 1u) != std::string::npos) {
		err = "repository must be in 'owner/name' format";
		return false;
	}
	const std::string owner = out_repo.substr(0u, slash);
	const std::string name  = out_repo.substr(slash + 1u);

	auto valid_segment = [](const std::string &seg) -> bool {
		if (seg.empty() || seg == "." || seg == ".." || seg.find("..") != std::string::npos)
			return false;
		for (char c : seg) {
			if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-'))
				return false;
		}
		return true;
	};

	if (!valid_segment(owner) || !valid_segment(name)) {
		err = "repository owner/name contains invalid characters or path traversal";
		return false;
	}

	if (out_rev.empty() || out_rev.front() == '/' || out_rev.back() == '/' ||
	    out_rev.find("..") != std::string::npos || out_rev.find("//") != std::string::npos) {
		err = "invalid revision specifier: " + out_rev;
		return false;
	}
	for (char c : out_rev) {
		if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-' || c == '/')) {
			err = "revision contains invalid characters: " + out_rev;
			return false;
		}
	}
	return true;
}

/* Hub base URL: $HF_ENDPOINT (HF tooling convention, e.g. a mirror) or https://huggingface.co. */
std::string hf_endpoint()
{
	std::string base = "https://huggingface.co";
	if (const char *env = std::getenv("HF_ENDPOINT"); env && env[0] != '\0')
		base = env;
	while (base.size() > 1u && base.back() == '/')
		base.pop_back();
	return base;
}

std::string url_encode_path(std::string_view rel_path)
{
	static const char kHex[] = "0123456789ABCDEF";
	std::string out;
	out.reserve(rel_path.size());
	for (unsigned char c : rel_path) {
		if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
			out.push_back(static_cast<char>(c));
		} else {
			out.push_back('%');
			out.push_back(kHex[(c >> 4u) & 0x0fu]);
			out.push_back(kHex[c & 0x0fu]);
		}
	}
	return out;
}

std::string sanitize_dir_name(std::string_view model_id)
{
	std::string out;
	out.reserve(model_id.size() + 4u);
	for (char c : model_id) {
		if (c == '/' || c == ':') {
			out += "--";
		} else if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-') {
			out.push_back(c);
		} else {
			out.push_back('_');
		}
	}
	if (out.empty() || out == "." || out == "..")
		out = "model";
	return out;
}

std::string derive_gguf_tag(const std::string &file_pattern, const HfTreeEntry &first_file)
{
	if (!file_pattern.empty()) {
		std::string pat = basename_of(file_pattern);
		if (ends_with_ci(pat, ".gguf"))
			pat.resize(pat.size() - 5u);
		std::string clean;
		for (char c : pat) {
			if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-')
				clean.push_back(c);
		}
		if (!clean.empty() && clean != "." && clean != "..")
			return clean;
	}
	std::string stem;
	uint32_t idx = 0u;
	if (parse_split_gguf(first_file.path, stem, idx))
		return basename_of(stem);
	std::string base = basename_of(first_file.path);
	if (ends_with_ci(base, ".gguf"))
		base.resize(base.size() - 5u);
	return base;
}

std::string format_human_bytes(uint64_t bytes)
{
	char buf[64];
	const double d = static_cast<double>(bytes);
	if (bytes >= 1024ull * 1024ull * 1024ull)
		std::snprintf(buf, sizeof(buf), "%.2f GiB", d / (1024.0 * 1024.0 * 1024.0));
	else if (bytes >= 1024ull * 1024ull)
		std::snprintf(buf, sizeof(buf), "%.1f MiB", d / (1024.0 * 1024.0));
	else if (bytes >= 1024ull)
		std::snprintf(buf, sizeof(buf), "%.1f KiB", d / 1024.0);
	else
		std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
	return std::string(buf);
}

std::string utc_iso8601_now()
{
	std::time_t now = std::time(nullptr);
	struct tm utc{};
	::gmtime_r(&now, &utc);
	char buf[32];
	std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
	return std::string(buf);
}

struct SubprocessMonitor {
	std::function<bool()>         should_cancel;
	std::string                   watch_file_path;
	std::function<bool(uint64_t)> on_file_bytes; /* return false to cancel */
};

int run_subprocess_capture(const std::vector<std::string> &argv,
			   std::string *out_stdout,
			   std::string *out_stderr,
			   bool inherit_stderr = false,
			   const SubprocessMonitor *monitor = nullptr)
{
	if (argv.empty())
		return -EINVAL;
	if (monitor && monitor->should_cancel && monitor->should_cancel())
		return -ECANCELED;
	int out_pipe[2] = {-1, -1};
	int err_pipe[2] = {-1, -1};
	if (out_stdout && ::pipe(out_pipe) != 0)
		return -errno;
	if (out_stderr && !inherit_stderr && ::pipe(err_pipe) != 0) {
		int e = errno;
		if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
		return -e;
	}

	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
		if (err_pipe[0] >= 0) { ::close(err_pipe[0]); ::close(err_pipe[1]); }
		return -e;
	}
	if (pid == 0) {
		int devnull = ::open("/dev/null", O_RDWR);
		if (devnull >= 0)
			::dup2(devnull, STDIN_FILENO);
		if (out_stdout) {
			::close(out_pipe[0]);
			::dup2(out_pipe[1], STDOUT_FILENO);
			::close(out_pipe[1]);
		} else if (devnull >= 0) {
			::dup2(devnull, STDOUT_FILENO);
		}
		if (out_stderr && !inherit_stderr) {
			::close(err_pipe[0]);
			::dup2(err_pipe[1], STDERR_FILENO);
			::close(err_pipe[1]);
		} else if (!inherit_stderr && devnull >= 0) {
			::dup2(devnull, STDERR_FILENO);
		}
		if (devnull >= 0)
			::close(devnull);

		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execv(cargv[0], cargv.data());
		_exit(127);
	}

	if (out_pipe[1] >= 0) ::close(out_pipe[1]);
	if (err_pipe[1] >= 0) ::close(err_pipe[1]);

	if (out_stdout)
		out_stdout->clear();
	if (out_stderr && !inherit_stderr)
		out_stderr->clear();

	const bool has_monitor = monitor && (monitor->should_cancel ||
					     (!monitor->watch_file_path.empty() && monitor->on_file_bytes));
	uint64_t last_watched_bytes = 0u;
	bool     cancelled          = false;

	auto check_monitor = [&]() -> bool {
		if (!has_monitor)
			return true;
		if (monitor->should_cancel && monitor->should_cancel()) {
			cancelled = true;
			return false;
		}
		if (!monitor->watch_file_path.empty() && monitor->on_file_bytes) {
			struct stat wst{};
			if (::stat(monitor->watch_file_path.c_str(), &wst) == 0 && wst.st_size > 0) {
				const uint64_t sz = static_cast<uint64_t>(wst.st_size);
				if (sz > last_watched_bytes) {
					last_watched_bytes = sz;
					if (!monitor->on_file_bytes(sz)) {
						cancelled = true;
						return false;
					}
				}
			}
		}
		return true;
	};

	int fd_out = out_stdout ? out_pipe[0] : -1;
	int fd_err = (out_stderr && !inherit_stderr) ? err_pipe[0] : -1;
	while ((fd_out >= 0 || fd_err >= 0) && !cancelled) {
		struct pollfd pfds[2]{};
		nfds_t nfds = 0u;
		int out_slot = -1;
		int err_slot = -1;
		if (fd_out >= 0) {
			out_slot = static_cast<int>(nfds);
			pfds[nfds].fd = fd_out;
			pfds[nfds].events = POLLIN;
			++nfds;
		}
		if (fd_err >= 0) {
			err_slot = static_cast<int>(nfds);
			pfds[nfds].fd = fd_err;
			pfds[nfds].events = POLLIN;
			++nfds;
		}
		int prc = ::poll(pfds, nfds, has_monitor ? 100 : -1);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (prc > 0) {
			auto read_fd = [](int &fd, std::string &dst) {
				char buf[4096];
				ssize_t n = ::read(fd, buf, sizeof(buf));
				if (n > 0) {
					dst.append(buf, static_cast<size_t>(n));
				} else if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) {
					::close(fd);
					fd = -1;
				}
			};
			if (out_slot >= 0 && (pfds[out_slot].revents & (POLLIN | POLLHUP | POLLERR)))
				read_fd(fd_out, *out_stdout);
			if (err_slot >= 0 && (pfds[err_slot].revents & (POLLIN | POLLHUP | POLLERR)))
				read_fd(fd_err, *out_stderr);
		}
		if (!check_monitor())
			break;
	}
	if (fd_out >= 0) ::close(fd_out);
	if (fd_err >= 0) ::close(fd_err);

	int status = 0;
	if (!cancelled && has_monitor) {
		for (;;) {
			pid_t wrc = ::waitpid(pid, &status, WNOHANG);
			if (wrc == pid) {
				if (WIFEXITED(status))
					return WEXITSTATUS(status);
				return 128;
			}
			if (wrc < 0) {
				if (errno == EINTR)
					continue;
				return -errno;
			}
			if (!check_monitor())
				break;
			::poll(nullptr, 0, 50);
		}
	}

	if (cancelled) {
		::kill(pid, SIGTERM);
		bool reaped = false;
		for (int i = 0; i < 4; ++i) {
			pid_t wrc = ::waitpid(pid, &status, WNOHANG);
			if (wrc == pid || (wrc < 0 && errno != EINTR)) {
				reaped = true;
				break;
			}
			::poll(nullptr, 0, 50);
		}
		if (!reaped) {
			::kill(pid, SIGKILL);
			while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
		}
		return -ECANCELED;
	}

	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -errno;
	}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return 128;
}

/*
 * Path of the live temp header file, readable from signal handlers so an
 * interrupted `cinder pull` never leaves a bearer token behind.
 */
char g_hdr_cleanup_path[PATH_MAX];
struct sigaction g_hdr_old_int;
struct sigaction g_hdr_old_term;
struct sigaction g_hdr_old_hup;

void hdr_cleanup_signal_handler(int sig)
{
	if (g_hdr_cleanup_path[0] != '\0')
		::unlink(g_hdr_cleanup_path);
	struct sigaction dfl {};
	dfl.sa_handler = SIG_DFL;
	sigemptyset(&dfl.sa_mask);
	::sigaction(sig, &dfl, nullptr);
	::raise(sig);
}

/* RAII temporary 0600 header file for curl (-H @<path>) so HF tokens never appear in argv. */
struct TempHeaderFile {
	std::string path;
	bool        handlers_installed = false;

	~TempHeaderFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
		release_handlers();
	}

	void install_handlers()
	{
		struct sigaction act {};
		act.sa_handler = hdr_cleanup_signal_handler;
		sigemptyset(&act.sa_mask);
		::sigaction(SIGINT, &act, &g_hdr_old_int);
		::sigaction(SIGTERM, &act, &g_hdr_old_term);
		::sigaction(SIGHUP, &act, &g_hdr_old_hup);
		handlers_installed = true;
	}

	void release_handlers()
	{
		if (!handlers_installed)
			return;
		::sigaction(SIGINT, &g_hdr_old_int, nullptr);
		::sigaction(SIGTERM, &g_hdr_old_term, nullptr);
		::sigaction(SIGHUP, &g_hdr_old_hup, nullptr);
		g_hdr_cleanup_path[0] = '\0';
		handlers_installed = false;
	}

	int create_auth(const std::string &token, std::string &err, bool install_sigs = false)
	{
		for (unsigned char c : token) {
			if (c < 0x20u || c == 0x7fu) {
				err = "HF token contains invalid control characters";
				return -EINVAL;
			}
		}
		std::string tmp_dir = "/tmp";
		if (const char *env = std::getenv("TMPDIR"); env && env[0] != '\0')
			tmp_dir = env;
		while (tmp_dir.size() > 1u && tmp_dir.back() == '/')
			tmp_dir.pop_back();
		std::string tmpl = tmp_dir + "/cinder_hf_hdr_XXXXXX";
		if (install_sigs && tmpl.size() >= sizeof(g_hdr_cleanup_path)) {
			err = "TMPDIR path is too long for the temp header file";
			return -ENAMETOOLONG;
		}
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		int fd = ::mkstemp(buf.data());
		if (fd < 0) {
			err = std::string("failed to create temp header file: ") + std::strerror(errno);
			return -errno;
		}
		path = buf.data();
		if (install_sigs) {
			std::memcpy(g_hdr_cleanup_path, buf.data(), buf.size());
			install_handlers();
		}
		if (::fchmod(fd, 0600) != 0) {
			int e = errno;
			::close(fd);
			::unlink(path.c_str());
			path.clear();
			release_handlers();
			err = std::string("failed to chmod temp header file: ") + std::strerror(e);
			return -e;
		}
		const std::string line = "Authorization: Bearer " + token + "\n";
		size_t off = 0u;
		while (off < line.size()) {
			ssize_t n = ::write(fd, line.data() + off, line.size() - off);
			if (n < 0) {
				if (errno == EINTR)
					continue;
				int e = errno;
				::close(fd);
				::unlink(path.c_str());
				path.clear();
				release_handlers();
				err = std::string("failed writing temp header file: ") + std::strerror(e);
				return -e;
			}
			off += static_cast<size_t>(n);
		}
		::close(fd);
		return 0;
	}
};

} /* namespace */

/* Token precedence: --token, $HF_TOKEN, $HF_TOKEN_PATH, $HF_HOME/token, $XDG_CACHE_HOME/huggingface/token, ~/.cache/huggingface/token. */
std::string resolve_hf_token(const std::string &cli_token)
{
	if (!cli_token.empty())
		return trim_ws(cli_token);
	if (const char *env = std::getenv("HF_TOKEN"); env && env[0] != '\0')
		return trim_ws(env);

	std::vector<std::string> token_files;
	if (const char *p = std::getenv("HF_TOKEN_PATH"); p && p[0] != '\0')
		token_files.emplace_back(p);
	if (const char *hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0')
		token_files.push_back(std::string(hf_home) + "/token");
	if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0')
		token_files.push_back(std::string(xdg) + "/huggingface/token");
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		token_files.push_back(std::string(home) + "/.cache/huggingface/token");

	for (const auto &file : token_files) {
		std::ifstream ifs(file);
		if (!ifs.is_open())
			continue;
		std::ostringstream oss;
		oss << ifs.rdbuf();
		std::string tok = trim_ws(oss.str());
		if (!tok.empty())
			return tok;
	}
	return {};
}

namespace {

int compute_file_sha256(const std::string &path, std::string &out_hex, std::string &err)
{
	std::string stdout_s;
	std::string stderr_s;
	int rc = run_subprocess_capture({"/usr/bin/shasum", "-a", "256", "--", path},
					&stdout_s, &stderr_s, false);
	if (rc != 0) {
		err = "shasum failed: " + trim_ws(stderr_s);
		return -EIO;
	}
	const std::string trimmed = trim_ws(stdout_s);
	if (trimmed.size() < 64u) {
		err = "unexpected shasum output";
		return -EIO;
	}
	out_hex = lower_ascii(std::string_view(trimmed).substr(0u, 64u));
	return 0;
}

int rm_tree_posix(const std::string &dir_path)
{
	DIR *dp = ::opendir(dir_path.c_str());
	if (!dp)
		return -errno;

	int first_err = 0;
	struct dirent *ent = nullptr;
	while ((ent = ::readdir(dp)) != nullptr) {
		if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0)
			continue;
		const std::string child = dir_path + "/" + ent->d_name;
		struct stat st{};
		if (::lstat(child.c_str(), &st) != 0) {
			if (first_err == 0)
				first_err = -errno;
			continue;
		}
		if (S_ISDIR(st.st_mode)) {
			int rc = rm_tree_posix(child);
			if (rc != 0 && first_err == 0)
				first_err = rc;
		} else {
			if (::unlink(child.c_str()) != 0 && first_err == 0)
				first_err = -errno;
		}
	}
	::closedir(dp);
	if (first_err != 0)
		return first_err;
	if (::rmdir(dir_path.c_str()) != 0)
		return -errno;
	return 0;
}

int write_model_manifest(const std::string &model_dir,
			 const CachedModel &meta,
			 const std::string &rel_entry,
			 const std::vector<std::string> &files,
			 std::string &err)
{
	JsonValue root = JsonValue::make_object();
	root["id"]          = meta.id;
	root["format"]      = meta.format;
	root["entry"]       = rel_entry;
	root["revision"]    = meta.revision;
	root["total_bytes"] = static_cast<int64_t>(meta.total_bytes);
	root["pulled_at"]   = meta.pulled_at;
	JsonValue farr = JsonValue::make_array();
	for (const auto &f : files)
		farr.push_back(f);
	root["files"] = std::move(farr);

	const std::string final_path = model_dir + "/cinder-model.json";
	const std::string tmp_path   = final_path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
	{
		std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
		if (!ofs.is_open()) {
			err = "cannot write model metadata: " + tmp_path;
			return -EIO;
		}
		ofs << json_stringify(root) << "\n";
		if (!ofs.good()) {
			err = "failed writing model metadata: " + tmp_path;
			return -EIO;
		}
	}
	if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
		int e = errno;
		::unlink(tmp_path.c_str());
		err = "failed committing model metadata: " + final_path;
		return -e;
	}
	return 0;
}

void print_pull_usage()
{
	std::printf(
		"Usage: cinder pull <owner/repo[@rev]> [options]\n"
		"\n"
		"Options:\n"
		"  --file <pattern>   Select GGUF file/quant pattern (required when multiple quants exist)\n"
		"  --dir <path>       Override local model cache directory (default: $CINDER_MODELS_DIR or ~/.cache/cinder/models)\n"
		"  --token <token>    Hugging Face auth token (or set HF_TOKEN / ~/.cache/huggingface/token)\n"
		"  -h, --help         Show this help\n");
}

void print_models_usage()
{
	std::printf("Usage: cinder models [list [--fit] [--auto-policy <p>] [--json] | path <id> | "
	            "rm <id>] [--dir <path>]\n"
	            "\n"
	            "Subcommands:\n"
	            "  list [--fit] [--json]  List cached models (default); --fit adds "
	            "auto-placement & memory fit\n"
	            "  path <id>              Print resolved local entry path for a cached model\n"
	            "  rm <id>                Remove a cached model from the local store\n"
	            "\n"
	            "Options:\n"
	            "  --fit                  Inspect each model and show hardware fit & "
	            "recommended mode\n"
	            "  --auto-policy <p>      hip-first | metal-first | unified-first | metal-only "
	            "| prefill-first | cuda-first\n"
	            "  --dir <path>           Override local model cache directory\n"
	            "  -h, --help             Show this help\n");
}

void print_info_usage()
{
	std::printf(
		"Usage: cinder info <MODEL> [options]\n"
		"\n"
		"Inspect a local or cached model checkpoint and compute its hardware fit plan.\n"
		"\n"
		"Options:\n"
		"  --auto-policy <p>      hip-first | metal-first | unified-first | metal-only | "
		"prefill-first | cuda-first\n"
		"  --mode <mode>          Evaluate an explicit mode instead of auto placement\n"
		"  --context-len <N|auto> Context length (default: auto)\n"
		"  --weights <mode>       Load-time ISQ: none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4 "
		"(default: none)\n"
		"  --kv-type <type>       KV cache format: f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3 "
		"(default: f16)\n"
		"  --max-batch-size <N>   Concurrent batch slots (default: 4)\n"
		"  --dir <path>           Override local model cache directory\n"
		"  --json                 Output machine-readable JSON\n"
		"  -h, --help             Show this help\n");
}

cinder::HardwareProfile probe_cli_hardware(bool skip_egpu, cinder::AutoPolicy policy)
{
	bool hip_avail = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	uint64_t hip_dart = 0u;
	if (!skip_egpu) {
		DaemonTelemetry tel;
		if (probe_macrdnad(default_socket_path(), &tel, 1000) == 0) {
			hip_avail = true;
			if (tel.has_mem && tel.vram_total_bytes > 0u) {
				hip_total = tel.vram_total_bytes;
				hip_free  = (tel.vram_total_bytes > tel.vram_used_bytes)
						    ? (tel.vram_total_bytes - tel.vram_used_bytes)
						    : 0u;
			} else {
				hip_total = 32ull * 1024ull * 1024ull * 1024ull;
				hip_free  = hip_total;
			}
			hip_dart = tel.dart_pool_bytes;
		}
	}
	cinder::HardwareProfile hw =
		cinder::detect_host_hardware_profile(hip_avail, hip_total, hip_free, hip_dart);
	if (!skip_egpu) {
		cinder::normalize_hardware_profile(hw);
		std::vector<cinder::ExternalGpuInfo> cuda_devs;
		if (cinder::probe_cuda_devices(cuda_devs) == 0) {
			for (auto &cd : cuda_devs)
				hw.external_gpus.push_back(std::move(cd));
		}
		cinder::enforce_single_egpu_gate(hw, policy, false);
	}
	return hw;
}

} /* namespace */

int parse_hf_tree_json(std::string_view json_text,
		       std::vector<HfTreeEntry> &out,
		       std::string *err)
{
	out.clear();
	JsonValue root;
	std::string perr;
	if (json_parse(json_text, root, &perr) != 0) {
		set_err(err, "invalid Hugging Face tree JSON: " + perr);
		return -EINVAL;
	}
	if (!root.is_array()) {
		set_err(err, "expected JSON array from Hugging Face tree API");
		return -EINVAL;
	}

	for (const auto &item : root.as_array()) {
		if (!item.is_object())
			continue;
		const JsonValue *jpath = item.find("path");
		if (!jpath || !jpath->is_string()) {
			set_err(err, "HF tree entry missing string 'path'");
			return -EINVAL;
		}
		const std::string &path = jpath->as_string();
		if (!is_safe_relative_path(path)) {
			set_err(err, "HF tree entry has unsafe path: " + path);
			return -EINVAL;
		}

		HfTreeEntry e;
		e.path = path;
		if (const JsonValue *jt = item.find("type"); jt && jt->is_string())
			e.type = jt->as_string();
		else
			e.type = "file";

		if (const JsonValue *js = item.find("size"); js && js->is_number()) {
			int64_t sz = js->as_int(-1);
			if (sz >= 0)
				e.size = static_cast<uint64_t>(sz);
		}
		if (const JsonValue *jlfs = item.find("lfs"); jlfs && jlfs->is_object()) {
			if (const JsonValue *joid = jlfs->find("oid"); joid && joid->is_string())
				e.lfs_oid = lower_ascii(joid->as_string());
			if (const JsonValue *jlsz = jlfs->find("size"); jlsz && jlsz->is_number()) {
				int64_t sz = jlsz->as_int(-1);
				if (sz > 0 && e.size == 0u)
					e.size = static_cast<uint64_t>(sz);
			}
		}
		out.push_back(std::move(e));
	}
	return 0;
}

int select_hf_download_files(const std::vector<HfTreeEntry> &tree,
			     const std::string &file_pattern,
			     std::string &out_format,
			     std::vector<HfTreeEntry> &out_files,
			     std::vector<std::string> &out_gguf_choices,
			     std::string *err)
{
	out_format.clear();
	out_files.clear();
	out_gguf_choices.clear();

	std::vector<HfTreeEntry> files;
	files.reserve(tree.size());
	for (const auto &e : tree) {
		if (e.type == "file" && is_safe_relative_path(e.path))
			files.push_back(e);
	}

	const std::vector<GgufBundle> gguf_bundles = group_gguf_bundles(files);

	/* Explicit --file selector targets GGUF bundles first. */
	if (!file_pattern.empty()) {
		if (gguf_bundles.empty()) {
			set_err(err, "--file pattern specified, but repository contains no .gguf files");
			return -ENOENT;
		}
		const std::string pat_lc = lower_ascii(file_pattern);
		const bool has_glob = (file_pattern.find('*') != std::string::npos ||
				       file_pattern.find('?') != std::string::npos);

		auto filter_bundles = [&](int tier) -> std::vector<size_t> {
			std::vector<size_t> hits;
			for (size_t i = 0u; i < gguf_bundles.size(); ++i) {
				const auto &b = gguf_bundles[i];
				const std::string stem_lc = lower_ascii(b.stem);
				const std::string stem_base_lc = lower_ascii(basename_of(b.stem));
				bool matched = false;
				if (tier == 0) {
					if (stem_lc == pat_lc || stem_base_lc == pat_lc)
						matched = true;
					for (const auto &sh : b.shards) {
						const std::string p_lc = lower_ascii(sh.second.path);
						const std::string b_lc = lower_ascii(basename_of(sh.second.path));
						if (p_lc == pat_lc || b_lc == pat_lc) {
							matched = true;
							break;
						}
					}
				} else if (tier == 1) {
					if (has_glob) {
						if (glob_match_ci(file_pattern, b.stem) ||
						    glob_match_ci(file_pattern, basename_of(b.stem))) {
							matched = true;
						}
						for (const auto &sh : b.shards) {
							if (glob_match_ci(file_pattern, sh.second.path) ||
							    glob_match_ci(file_pattern, basename_of(sh.second.path))) {
								matched = true;
								break;
							}
						}
					}
				} else if (tier == 2) {
					if (token_match_ci(b.stem, file_pattern))
						matched = true;
					for (const auto &sh : b.shards) {
						if (token_match_ci(sh.second.path, file_pattern)) {
							matched = true;
							break;
						}
					}
				} else {
					if (substring_match_ci(b.stem, file_pattern))
						matched = true;
					for (const auto &sh : b.shards) {
						if (substring_match_ci(sh.second.path, file_pattern)) {
							matched = true;
							break;
						}
					}
				}
				if (matched)
					hits.push_back(i);
			}
			return hits;
		};

		std::vector<size_t> matches;
		for (int tier = 0; tier <= 3; ++tier) {
			matches = filter_bundles(tier);
			if (!matches.empty())
				break;
		}

		if (matches.empty()) {
			for (const auto &b : gguf_bundles)
				out_gguf_choices.push_back(b.shards.front().second.path);
			set_err(err, "no GGUF files matched --file '" + file_pattern + "'");
			return -ENOENT;
		}
		if (matches.size() > 1u) {
			for (size_t idx : matches)
				out_gguf_choices.push_back(gguf_bundles[idx].shards.front().second.path);
			set_err(err, "multiple GGUF files matched --file '" + file_pattern + "'");
			return -EAGAIN;
		}

		const auto &chosen = gguf_bundles[matches[0]];
		out_format = "gguf";
		for (const auto &sh : chosen.shards)
			out_files.push_back(sh.second);
		return 0;
	}

	/* No --file pattern: prefer MLX/safetensors when root config.json + *.safetensors exist. */
	bool has_root_config = false;
	bool has_root_safetensors = false;
	for (const auto &e : files) {
		if (e.path.find('/') != std::string::npos)
			continue;
		const std::string lc = lower_ascii(e.path);
		if (lc == "config.json")
			has_root_config = true;
		if (ends_with_ci(lc, ".safetensors"))
			has_root_safetensors = true;
	}

	if (has_root_config && has_root_safetensors) {
		out_format = "mlx";
		for (const auto &e : files) {
			if (is_mlx_repo_file(e.path))
				out_files.push_back(e);
		}
		std::sort(out_files.begin(), out_files.end(), [](const HfTreeEntry &a, const HfTreeEntry &b) {
			return a.path < b.path;
		});
		return 0;
	}

	/* Otherwise inspect GGUF bundles. */
	if (gguf_bundles.size() == 1u) {
		out_format = "gguf";
		for (const auto &sh : gguf_bundles[0].shards)
			out_files.push_back(sh.second);
		return 0;
	}
	if (gguf_bundles.size() > 1u) {
		for (const auto &b : gguf_bundles)
			out_gguf_choices.push_back(b.shards.front().second.path);
		set_err(err, "repository contains multiple GGUF quantizations; pass --file <pattern>");
		return -EAGAIN;
	}

	set_err(err, "no supported MLX safetensors or GGUF model files found in repository");
	return -ENOENT;
}

namespace {

bool read_small_json_object(const std::string &path, JsonValue &out)
{
	struct stat st{};
	if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size > (4 << 20))
		return false;
	std::ifstream ifs(path);
	if (!ifs.is_open())
		return false;
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return json_parse(oss.str(), out) == 0 && out.is_object();
}

const std::string *json_string_field(const JsonValue &obj, const char *key)
{
	const JsonValue *v = obj.is_object() ? obj.find(key) : nullptr;
	return (v && v->is_string()) ? &v->as_string() : nullptr;
}

/* Map one quant_method / quant_algo token to a display label; empty when unrecognized. */
std::string label_for_quant_token(const std::string &raw)
{
	const std::string t = lower_ascii(raw);
	if (t.find("fp4") != std::string::npos)
		return "FP4";
	if (t.find("fp8") != std::string::npos)
		return "FP8";
	if (t.find("exl3") != std::string::npos)
		return "EXL3";
	if (t == "compressed-tensors" || t == "compressed_tensors")
		return "CT";
	return "";
}

/* Label for a quantization block: quant_algo (top-level or nested under "quantization", the
 * ModelOpt layout) wins, then quant_method. Empty when neither names a known format. */
std::string label_for_quant_block(const JsonValue &q)
{
	if (!q.is_object())
		return "";
	const std::string *algo = json_string_field(q, "quant_algo");
	if (!algo) {
		if (const JsonValue *sub = q.find("quantization"); sub && sub->is_object())
			algo = json_string_field(*sub, "quant_algo");
	}
	if (algo) {
		std::string l = label_for_quant_token(*algo);
		if (!l.empty())
			return l;
	}
	if (const std::string *method = json_string_field(q, "quant_method")) {
		std::string l = label_for_quant_token(*method);
		if (!l.empty())
			return l;
	}
	return "";
}

/* Same lookup order as the engine's safetensors quant probe: root "quantization" /
 * "quantization_config", skipping blocks that name no known format (e.g. only
 * modules_to_not_convert, or MLX group_size/bits). */
std::string label_for_config_object(const JsonValue &obj)
{
	for (const char *key : {"quantization", "quantization_config"}) {
		if (const JsonValue *q = obj.find(key); q && q->is_object()) {
			std::string l = label_for_quant_block(*q);
			if (!l.empty())
				return l;
		}
	}
	return "";
}

} /* namespace */

std::string detect_cached_model_format(const std::string &model_dir,
				       const std::string &manifest_format)
{
	if (manifest_format == "gguf")
		return "GGUF";

	JsonValue cfg;
	if (read_small_json_object(model_dir + "/config.json", cfg)) {
		std::string l = label_for_config_object(cfg);
		if (!l.empty())
			return l;
		if (const JsonValue *tc = cfg.find("text_config"); tc && tc->is_object()) {
			l = label_for_config_object(*tc);
			if (!l.empty())
				return l;
		}
	}

	/* Standalone quantization_config.json (ExLlamaV3 / ModelOpt checkpoints). */
	JsonValue qcfg;
	if (read_small_json_object(model_dir + "/quantization_config.json", qcfg)) {
		std::string l = label_for_quant_block(qcfg);
		if (l.empty())
			l = label_for_config_object(qcfg);
		if (!l.empty())
			return l;
	}

	/* ModelOpt export: {"quantization": {"quant_algo": "NVFP4" | "FP8" | ...}}. */
	JsonValue hfq;
	if (read_small_json_object(model_dir + "/hf_quant_config.json", hfq)) {
		std::string l = label_for_quant_block(hfq);
		if (!l.empty())
			return l;
	}
	return "MLX";
}

std::vector<CachedModel> list_cached_models(const std::string &models_dir)
{
	std::vector<CachedModel> out;
	if (models_dir.empty())
		return out;

	DIR *dp = ::opendir(models_dir.c_str());
	if (!dp)
		return out;

	struct dirent *ent = nullptr;
	while ((ent = ::readdir(dp)) != nullptr) {
		if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0)
			continue;
		const std::string dir_name = ent->d_name;
		const std::string sub_dir  = models_dir + "/" + dir_name;
		struct stat st{};
		if (::lstat(sub_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
			continue;

		const std::string meta_path = sub_dir + "/cinder-model.json";
		std::ifstream ifs(meta_path);
		if (!ifs.is_open())
			continue;
		std::ostringstream oss;
		oss << ifs.rdbuf();

		JsonValue root;
		if (json_parse(oss.str(), root) != 0 || !root.is_object())
			continue;

		const JsonValue *jid  = root.find("id");
		const JsonValue *jfmt = root.find("format");
		if (!jid || !jid->is_string() || jid->as_string().empty())
			continue;
		if (!jfmt || !jfmt->is_string() ||
		    (jfmt->as_string() != "gguf" && jfmt->as_string() != "mlx")) {
			continue;
		}

		std::string rel_entry = ".";
		if (const JsonValue *je = root.find("entry"); je && je->is_string() && !je->as_string().empty())
			rel_entry = je->as_string();

		if (rel_entry != "." && !is_safe_relative_path(rel_entry))
			continue;

		CachedModel m;
		m.id         = jid->as_string();
		m.dir_name   = dir_name;
		m.format     = jfmt->as_string();
		m.weight_format = detect_cached_model_format(sub_dir, m.format);
		m.entry_path = (rel_entry == ".") ? sub_dir : (sub_dir + "/" + rel_entry);
		if (const JsonValue *jrev = root.find("revision"); jrev && jrev->is_string())
			m.revision = jrev->as_string();
		if (const JsonValue *jsz = root.find("total_bytes"); jsz && jsz->is_number()) {
			int64_t v = jsz->as_int(0);
			if (v > 0)
				m.total_bytes = static_cast<uint64_t>(v);
		}
		if (const JsonValue *jp = root.find("pulled_at"); jp && jp->is_string())
			m.pulled_at = jp->as_string();

		out.push_back(std::move(m));
	}
	::closedir(dp);

	std::sort(out.begin(), out.end(), [](const CachedModel &a, const CachedModel &b) {
		return a.id < b.id;
	});
	return out;
}

std::string resolve_model_arg(const std::string &model_arg, const std::string &models_dir)
{
	if (model_arg.empty())
		return {};

	/* 1. Existing local file or directory always takes precedence. */
	if (path_exists_any(model_arg))
		return model_arg;

	/* 2. Look up in cached models directory. */
	const auto cached = list_cached_models(models_dir);
	for (const auto &m : cached) {
		if (m.id == model_arg || m.dir_name == model_arg)
			return m.entry_path;
	}

	const std::string arg_lc = lower_ascii(model_arg);
	for (const auto &m : cached) {
		if (lower_ascii(m.id) == arg_lc || lower_ascii(m.dir_name) == arg_lc)
			return m.entry_path;
	}

	/* 3. If user gave "owner/repo" without ":tag" and exactly one cached quant matches, resolve it. */
	if (model_arg.find(':') == std::string::npos) {
		const std::string prefix = arg_lc + ":";
		std::string hit;
		size_t count = 0u;
		for (const auto &m : cached) {
			if (starts_with_ci(m.id, prefix)) {
				hit = m.entry_path;
				++count;
			}
		}
		if (count == 1u)
			return hit;
	}
	return {};
}

bool parse_hf_model_ref(const std::string &arg,
			std::string &out_repo,
			std::string &out_rev,
			std::string &out_file_filter)
{
	out_repo.clear();
	out_rev.clear();
	out_file_filter.clear();

	if (arg.empty() || arg.front() == '/' || arg.front() == '~' || arg.front() == '-' ||
	    arg.rfind("./", 0u) == 0u || arg.rfind("../", 0u) == 0u)
		return false;
	if (arg.find("..") != std::string::npos || arg.find('\\') != std::string::npos ||
	    arg.find("://") != std::string::npos)
		return false;
	for (unsigned char c : arg) {
		if (c < 0x20u || c == 0x7fu || std::isspace(c))
			return false;
	}

	/* owner/repo[@rev][:quant]: the quant selector follows the only ':'. */
	std::string head = arg;
	std::string quant;
	if (const size_t colon = arg.find(':'); colon != std::string::npos) {
		if (arg.find(':', colon + 1u) != std::string::npos)
			return false;
		head  = arg.substr(0u, colon);
		quant = arg.substr(colon + 1u);
		if (quant.empty() || quant.front() == '-' || quant == "." || quant == ".." ||
		    (ends_with_ci(quant, ".gguf") && quant.size() == 5u))
			return false;
		for (char c : quant) {
			if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-'))
				return false;
		}
	}

	std::string repo;
	std::string rev;
	std::string verr;
	if (!validate_repo_and_rev(head, repo, rev, verr))
		return false;
	const std::string name = repo.substr(repo.find('/') + 1u);
	if (ends_with_ci(name, ".gguf") || ends_with_ci(name, ".safetensors") || ends_with_ci(name, ".bin"))
		return false;

	out_repo        = repo;
	out_rev         = (head.find('@') != std::string::npos) ? rev : std::string();
	out_file_filter = quant;
	return true;
}

namespace {

bool auto_pull_disabled_by_env()
{
	const char *env = std::getenv("CINDER_NO_AUTO_PULL");
	if (!env || env[0] == '\0')
		return false;
	const std::string v = lower_ascii(env);
	return v == "1" || v == "true" || v == "yes";
}

/* Drops a trailing ".gguf" (any case) so `owner/repo:m-Q4_K_M.gguf` addresses the cached
 * `owner/repo:m-Q4_K_M` id that cmd_pull derives from the file pattern. */
std::string normalize_quant_selector(const std::string &quant)
{
	std::string q = quant;
	if (q.size() > 5u && ends_with_ci(q, ".gguf"))
		q.resize(q.size() - 5u);
	return q;
}

/* Entry path of the cached model for repo[:quant] pulled at exactly `rev`, or empty. */
std::string find_cached_at_revision(const std::string &models_dir,
				    const std::string &repo,
				    const std::string &quant,
				    const std::string &rev)
{
	const auto cached = list_cached_models(models_dir);
	const std::string want = lower_ascii(quant.empty() ? repo : repo + ":" + quant);
	for (const auto &m : cached) {
		if (m.revision == rev && lower_ascii(m.id) == want)
			return m.entry_path;
	}
	/* Mirror resolve_model_arg()'s unambiguous single-quant fallback when no :quant was given. */
	if (quant.empty()) {
		const std::string prefix = lower_ascii(repo) + ":";
		std::string hit;
		size_t count = 0u;
		for (const auto &m : cached) {
			if (starts_with_ci(m.id, prefix)) {
				if (m.revision == rev)
					hit = m.entry_path;
				++count;
			}
		}
		if (count == 1u && !hit.empty())
			return hit;
	}
	return {};
}

/* Runs cmd_pull with its progress/summary output redirected to stderr so it never mixes with the
 * stdout of the command that triggered the pull (e.g. `cinder infer`). */
int run_pull_stdout_to_stderr(const InstallPaths &paths, const std::vector<std::string> &pull_args)
{
	std::fflush(stdout);
	std::fflush(stderr);
	const int saved = ::dup(STDOUT_FILENO);
	if (saved >= 0 && ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
		::close(saved);
		return cmd_pull(paths, pull_args);
	}
	const int rc = cmd_pull(paths, pull_args);
	std::fflush(stdout);
	if (saved >= 0) {
		::dup2(saved, STDOUT_FILENO);
		::close(saved);
	}
	return rc;
}

} /* namespace */

std::string resolve_or_pull_model_arg(const InstallPaths &paths,
				      const std::string &model_arg,
				      const std::string &models_dir,
				      bool allow_auto_pull,
				      bool *out_pull_attempted,
				      std::string *err)
{
	if (out_pull_attempted)
		*out_pull_attempted = false;
	set_err(err, std::string());

	std::string resolved = resolve_model_arg(model_arg, models_dir);
	if (!resolved.empty())
		return resolved;

	std::string repo;
	std::string rev;
	std::string quant;
	if (!parse_hf_model_ref(model_arg, repo, rev, quant))
		return {};
	const std::string quant_norm = normalize_quant_selector(quant);
	const std::string base_ref   = quant_norm.empty() ? repo : repo + ":" + quant_norm;

	/* A pinned @rev is served from cache only when the cached copy is at that exact revision
	 * (even under --no-pull); otherwise it is re-pulled below. Unpinned refs use any cached copy. */
	resolved = rev.empty() ? (base_ref != model_arg ? resolve_model_arg(base_ref, models_dir) : std::string())
			       : find_cached_at_revision(models_dir, repo, quant_norm, rev);
	if (!resolved.empty())
		return resolved;

	if (!allow_auto_pull || models_dir.empty() || auto_pull_disabled_by_env())
		return {};

	if (out_pull_attempted)
		*out_pull_attempted = true;
	std::fprintf(stderr,
		     "cinder: model '%s' is not cached; pulling from Hugging Face "
		     "(disable with --no-pull or CINDER_NO_AUTO_PULL=1)\n",
		     model_arg.c_str());

	std::vector<std::string> pull_args;
	pull_args.push_back(rev.empty() ? repo : repo + "@" + rev);
	pull_args.push_back("--dir");
	pull_args.push_back(models_dir);
	if (!quant.empty()) {
		pull_args.push_back("--file");
		pull_args.push_back(quant);
	}
	const int rc = run_pull_stdout_to_stderr(paths, pull_args);
	if (rc != 0) {
		set_err(err, "failed to pull '" + model_arg + "' from Hugging Face (exit " +
				     std::to_string(rc) + ")");
		return {};
	}

	resolved = rev.empty() ? resolve_model_arg(base_ref, models_dir)
			       : find_cached_at_revision(models_dir, repo, quant_norm, rev);
	if (resolved.empty())
		set_err(err, "pulled '" + model_arg + "' but could not locate it in " + models_dir);
	return resolved;
}

int remove_cached_model(const std::string &models_dir,
			const std::string &id,
			std::string *err)
{
	if (models_dir.empty() || id.empty()) {
		set_err(err, "models_dir and model id must be non-empty");
		return -EINVAL;
	}
	if (id == "." || id == ".." || id[0] == '/' ||
	    id.find("..") != std::string::npos ||
	    id.find('\\') != std::string::npos ||
	    id.find('\0') != std::string::npos) {
		set_err(err, "invalid model id (path traversal rejected): " + id);
		return -EINVAL;
	}

	char models_real_buf[PATH_MAX];
	if (::realpath(models_dir.c_str(), models_real_buf) == nullptr) {
		int e = errno;
		set_err(err, "models directory does not exist: " + models_dir);
		return -e;
	}
	std::string models_real(models_real_buf);
	while (models_real.size() > 1u && models_real.back() == '/')
		models_real.pop_back();

	const auto cached = list_cached_models(models_dir);
	std::string target_dir_name;
	for (const auto &m : cached) {
		if (m.id == id || m.dir_name == id) {
			target_dir_name = m.dir_name;
			break;
		}
	}
	if (target_dir_name.empty()) {
		set_err(err, "cached model not found: " + id);
		return -ENOENT;
	}
	if (!is_safe_relative_path(target_dir_name) || target_dir_name.find('/') != std::string::npos) {
		set_err(err, "unsafe cached directory name rejected: " + target_dir_name);
		return -EINVAL;
	}

	const std::string target_path = models_real + "/" + target_dir_name;
	struct stat lst{};
	if (::lstat(target_path.c_str(), &lst) != 0) {
		int e = errno;
		set_err(err, "cannot stat model directory: " + target_path);
		return -e;
	}
	if (S_ISLNK(lst.st_mode) || !S_ISDIR(lst.st_mode)) {
		set_err(err, "refusing to remove non-directory or symlink: " + target_path);
		return -EINVAL;
	}

	char target_real_buf[PATH_MAX];
	if (::realpath(target_path.c_str(), target_real_buf) == nullptr) {
		int e = errno;
		set_err(err, "cannot resolve model directory: " + target_path);
		return -e;
	}
	const std::string target_real(target_real_buf);
	const std::string required_prefix = models_real + "/";
	if (target_real.size() <= required_prefix.size() ||
	    target_real.compare(0u, required_prefix.size(), required_prefix) != 0) {
		set_err(err, "resolved model path escapes models directory: " + target_real);
		return -EPERM;
	}

	int rc = rm_tree_posix(target_real);
	if (rc != 0)
		set_err(err, "failed removing " + target_real + ": " + std::strerror(-rc));
	return rc;
}

namespace {

/* Shared pull pipeline. cli_log mirrors the `cinder pull` stderr progress lines; otherwise curl
 * stderr is captured so library callers stay silent. Failure text is stored in *err without any
 * "cinder pull:" prefix. */
int pull_hf_model_impl(const PullModelOptions &opts,
		       const PullProgressCallback &on_progress,
		       CachedModel *out_model,
		       std::vector<std::string> *out_choices,
		       std::string *err_out,
		       bool cli_log)
{
	std::string err;
	auto fail = [&](int code, const std::string &msg) {
		if (err_out)
			*err_out = msg;
		return code;
	};
	auto emit = [&](const std::string &status, const std::string &digest,
			uint64_t total, uint64_t completed) -> bool {
		if (!on_progress)
			return true;
		PullProgressEvent ev;
		ev.status    = status;
		ev.digest    = digest;
		ev.total     = total;
		ev.completed = completed;
		return on_progress(ev);
	};

	std::string repo;
	std::string rev;
	if (!validate_repo_and_rev(opts.repo_spec, repo, rev, err))
		return fail(-EINVAL, err);
	const std::string &file_pattern = opts.file_pattern;
	const std::string &models_dir   = opts.models_dir;

	TempHeaderFile auth_hdr;
	const std::string token = resolve_hf_token(opts.token);
	if (!token.empty()) {
		if (auth_hdr.create_auth(token, err, opts.install_signal_handlers) != 0)
			return fail(-EIO, err);
	}

	if (opts.should_cancel && opts.should_cancel())
		return -ECANCELED;
	if (!emit("pulling manifest", "", 0u, 0u))
		return -ECANCELED;

	/* 1. Fetch repository tree JSON from Hugging Face API. */
	const std::string tree_url =
		hf_endpoint() + "/api/models/" + repo + "/tree/" + url_encode_path(rev) + "?recursive=1";

	std::vector<std::string> tree_argv = {"/usr/bin/curl", "-fsSL", "--retry", "3"};
	if (!auth_hdr.path.empty()) {
		tree_argv.push_back("-H");
		tree_argv.push_back("@" + auth_hdr.path);
	}
	tree_argv.push_back(tree_url);

	std::string tree_json;
	std::string curl_err;
	SubprocessMonitor tree_mon;
	tree_mon.should_cancel = opts.should_cancel;
	int rc = run_subprocess_capture(tree_argv, &tree_json, &curl_err, false,
					opts.should_cancel ? &tree_mon : nullptr);
	if (rc == -ECANCELED)
		return -ECANCELED;
	if (rc != 0) {
		return fail(-EIO, "failed to query Hugging Face API for " + repo + "@" + rev +
				   " (exit " + std::to_string(rc) + "): " + trim_ws(curl_err));
	}

	std::vector<HfTreeEntry> entries;
	if (parse_hf_tree_json(tree_json, entries, &err) != 0)
		return fail(-EIO, err);

	/* 2. Select files to download. */
	std::string format;
	std::vector<HfTreeEntry> selected;
	std::vector<std::string> choices;
	const int sel_rc = select_hf_download_files(entries, file_pattern, format, selected, choices, &err);
	if (sel_rc == -EAGAIN) {
		if (out_choices)
			*out_choices = std::move(choices);
		return fail(-EAGAIN, err);
	}
	if (sel_rc != 0 || selected.empty())
		return fail(-EIO, err);

	/* 3. Compute model ID, cache directory, and entry path. */
	std::string model_id = repo;
	if (format == "gguf" && !file_pattern.empty())
		model_id = repo + ":" + derive_gguf_tag(file_pattern, selected.front());

	const std::string dir_name  = sanitize_dir_name(model_id);
	const std::string model_dir = models_dir + "/" + dir_name;
	if (int mkrc = mkdir_p(model_dir); mkrc != 0) {
		return fail(-EIO, "failed to create " + model_dir + ": " + std::strerror(-mkrc));
	}

	/* 4. Download each file resumably to .part, verify SHA-256, and atomically rename. */
	uint64_t total_bytes = 0u;
	std::vector<std::string> downloaded_files;
	downloaded_files.reserve(selected.size());

	if (cli_log)
		std::fprintf(stderr, "Pulling %s (%s, %zu file%s) into %s\n",
			     model_id.c_str(),
			     format.c_str(),
			     selected.size(),
			     selected.size() == 1u ? "" : "s",
			     model_dir.c_str());

	for (size_t idx = 0u; idx < selected.size(); ++idx) {
		const auto &f = selected[idx];
		if (!is_safe_relative_path(f.path)) {
			return fail(-EIO, "rejecting unsafe file path '" + f.path + "'");
		}
		const std::string dst_path  = model_dir + "/" + f.path;
		const std::string part_path = dst_path + ".part";
		if (int mkrc = mkdir_p(parent_dir(dst_path)); mkrc != 0) {
			return fail(-EIO, "failed creating directory for " + dst_path + ": " + std::strerror(-mkrc));
		}

		/* Skip already-verified cached file. */
		bool already_valid = false;
		struct stat st{};
		if (::stat(dst_path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
			const uint64_t fsz = static_cast<uint64_t>(st.st_size);
			if (f.size == 0u || fsz == f.size) {
				if (f.lfs_oid.empty()) {
					already_valid = true;
				} else {
					std::string actual_hex;
					if (compute_file_sha256(dst_path, actual_hex, err) == 0 &&
					    actual_hex == f.lfs_oid) {
						already_valid = true;
					}
				}
			}
		}

		const std::string digest = f.lfs_oid.empty() ? std::string() : "sha256:" + f.lfs_oid;
		if (!emit("downloading " + f.path, digest, f.size, already_valid ? f.size : 0u))
			return -ECANCELED;

		if (already_valid) {
			if (cli_log)
				std::fprintf(stderr, "  [%zu/%zu] %s (cached)\n",
					     idx + 1u, selected.size(), f.path.c_str());
		} else {
			if (cli_log)
				std::fprintf(stderr, "  [%zu/%zu] %s (%s)\n",
					     idx + 1u, selected.size(), f.path.c_str(),
					     format_human_bytes(f.size).c_str());

			const std::string file_url =
				hf_endpoint() + "/" + repo + "/resolve/" +
				url_encode_path(rev) + "/" + url_encode_path(f.path);

			std::string dl_err;
			auto run_curl_download = [&](bool resume) -> int {
				std::vector<std::string> dl_argv = {"/usr/bin/curl", "-fsSL", "--retry", "3"};
				if (resume) {
					dl_argv.push_back("-C");
					dl_argv.push_back("-");
				}
				if (!auth_hdr.path.empty()) {
					dl_argv.push_back("-H");
					dl_argv.push_back("@" + auth_hdr.path);
				}
				dl_argv.push_back("-o");
				dl_argv.push_back(part_path);
				dl_argv.push_back(file_url);
				SubprocessMonitor dl_mon;
				dl_mon.should_cancel = opts.should_cancel;
				if (on_progress) {
					dl_mon.watch_file_path = part_path;
					dl_mon.on_file_bytes   = [&](uint64_t bytes) -> bool {
						const uint64_t clamped =
							(f.size > 0u && bytes > f.size) ? f.size : bytes;
						return emit("downloading " + f.path, digest, f.size, clamped);
					};
				}
				const SubprocessMonitor *mon_ptr =
					(opts.should_cancel || on_progress) ? &dl_mon : nullptr;
				return run_subprocess_capture(dl_argv, nullptr, cli_log ? nullptr : &dl_err, cli_log,
							      mon_ptr);
			};

			struct stat pst{};
			const bool had_part = (::stat(part_path.c_str(), &pst) == 0 && pst.st_size > 0);
			int dl_rc = run_curl_download(had_part);
			if (dl_rc == -ECANCELED)
				return -ECANCELED;
			if (had_part && (dl_rc == 33 || dl_rc == 22)) {
				/* Stale .part range mismatch (HTTP 416 / curl 33): reset and retry clean. */
				::unlink(part_path.c_str());
				dl_rc = run_curl_download(false);
				if (dl_rc == -ECANCELED)
					return -ECANCELED;
			}
			if (dl_rc != 0) {
				std::string msg = "curl failed for " + f.path + " (exit " +
						  std::to_string(dl_rc) + ")";
				const std::string detail = trim_ws(dl_err);
				if (!detail.empty())
					msg += ": " + detail;
				return fail(-EIO, msg);
			}

			if (!f.lfs_oid.empty()) {
				if (!emit("verifying sha256 digest", digest, f.size, f.size))
					return -ECANCELED;
				std::string actual_hex;
				if (compute_file_sha256(part_path, actual_hex, err) != 0)
					return fail(-EIO, err);
				if (actual_hex != f.lfs_oid) {
					::unlink(part_path.c_str());
					return fail(-EIO, "SHA-256 mismatch for " + f.path +
							   "\n  expected: " + f.lfs_oid +
							   "\n  actual:   " + actual_hex);
				}
			}

			if (::rename(part_path.c_str(), dst_path.c_str()) != 0)
				return fail(-EIO, "failed to commit " + dst_path + ": " + std::strerror(errno));
			if (!emit("downloading " + f.path, digest, f.size, f.size))
				return -ECANCELED;
		}

		struct stat fst{};
		if (::stat(dst_path.c_str(), &fst) == 0 && fst.st_size > 0)
			total_bytes += static_cast<uint64_t>(fst.st_size);
		else
			total_bytes += f.size;
		downloaded_files.push_back(f.path);
	}

	/* 5. Write cinder-model.json last so partial downloads are never listed. */
	const std::string rel_entry = (format == "gguf") ? selected.front().path : ".";
	CachedModel meta;
	meta.id          = model_id;
	meta.dir_name    = dir_name;
	meta.format      = format;
	meta.entry_path  = (rel_entry == ".") ? model_dir : (model_dir + "/" + rel_entry);
	meta.revision    = rev;
	meta.total_bytes = total_bytes;
	meta.pulled_at   = utc_iso8601_now();

	if (!emit("writing manifest", "", 0u, 0u))
		return -ECANCELED;
	if (write_model_manifest(model_dir, meta, rel_entry, downloaded_files, err) != 0)
		return fail(-EIO, err);

	meta.weight_format = detect_cached_model_format(model_dir, meta.format);
	if (out_model)
		*out_model = meta;
	(void)emit("success", "", 0u, 0u);
	return 0;
}

} /* namespace */

std::string normalize_hf_pull_key(const std::string &repo, const std::string &file_filter)
{
	const std::string q = normalize_quant_selector(file_filter);
	return lower_ascii(q.empty() ? repo : (repo + ":" + q));
}

int pull_hf_model(const PullModelOptions &opts,
		  const PullProgressCallback &on_progress,
		  CachedModel *out_model,
		  std::vector<std::string> *out_choices,
		  std::string *err)
{
	return pull_hf_model_impl(opts, on_progress, out_model, out_choices, err, false);
}

int cmd_pull(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	std::string repo_spec;
	std::string file_pattern;
	std::string models_dir = default_models_dir();
	std::string cli_token;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_pull_usage();
			return 0;
		} else if (a == "--file") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder pull: --file requires an argument\n");
				return 2;
			}
			file_pattern = args[++i];
		} else if (a.rfind("--file=", 0u) == 0u) {
			file_pattern = a.substr(7u);
		} else if (a == "--dir") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder pull: --dir requires an argument\n");
				return 2;
			}
			models_dir = args[++i];
		} else if (a.rfind("--dir=", 0u) == 0u) {
			models_dir = a.substr(6u);
		} else if (a == "--token") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder pull: --token requires an argument\n");
				return 2;
			}
			cli_token = args[++i];
		} else if (a.rfind("--token=", 0u) == 0u) {
			cli_token = a.substr(8u);
		} else if (!a.empty() && a[0] == '-') {
			std::fprintf(stderr, "cinder pull: unknown option '%s'\n", a.c_str());
			return 2;
		} else if (repo_spec.empty()) {
			repo_spec = a;
		} else {
			std::fprintf(stderr, "cinder pull: unexpected argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (repo_spec.empty()) {
		print_pull_usage();
		return 2;
	}

	PullModelOptions opts;
	opts.repo_spec               = repo_spec;
	opts.file_pattern            = file_pattern;
	opts.models_dir              = models_dir;
	opts.token                   = cli_token;
	opts.install_signal_handlers = true;

	CachedModel meta;
	std::vector<std::string> choices;
	std::string err;
	const int rc = pull_hf_model_impl(opts, nullptr, &meta, &choices, &err, true);
	if (rc == -EINVAL) {
		std::fprintf(stderr, "cinder pull: %s\n", err.c_str());
		return 2;
	}
	if (rc == -EAGAIN) {
		std::fprintf(stderr, "cinder pull: %s\n\nAvailable GGUF files:\n", err.c_str());
		for (const auto &ch : choices)
			std::fprintf(stderr, "  %s\n", ch.c_str());
		std::fprintf(stderr, "\nRe-run with --file, for example:\n");
		const size_t n_ex = std::min<size_t>(choices.size(), 2u);
		for (size_t i = 0u; i < n_ex; ++i)
			std::fprintf(stderr, "  cinder pull %s --file '%s'\n", repo_spec.c_str(), choices[i].c_str());
		return 1;
	}
	if (rc != 0) {
		std::fprintf(stderr, "cinder pull: %s\n", err.c_str());
		return 1;
	}

	std::printf("Pulled %s (%s, %s)\nPath: %s\n",
		    meta.id.c_str(),
		    meta.weight_format.c_str(),
		    format_human_bytes(meta.total_bytes).c_str(),
		    meta.entry_path.c_str());
	return 0;
}

int cmd_models(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	std::string subcmd = "list";
	std::string target_id;
	std::string models_dir = default_models_dir();
	bool json_out = false;
	bool show_fit = false;
	bool saw_subcmd = false;
	cinder::AutoPolicy policy = cinder::AutoPolicy::HipFirst;
	if (const char *ep = std::getenv("CINDER_AUTO_POLICY"); ep && ep[0] != '\0')
		(void)cinder::parse_auto_policy(ep, policy);

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_models_usage();
			return 0;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--fit") {
			show_fit = true;
		} else if (a == "--auto-policy") {
			if (i + 1u >= args.size() || !cinder::parse_auto_policy(args[i + 1u], policy)) {
				std::fprintf(stderr,
				             "cinder models: invalid --auto-policy (expected "
				             "hip-first|metal-first|unified-first|metal-only|"
				             "prefill-first|cuda-first)\n");
				return 2;
			}
			++i;
		} else if (a.rfind("--auto-policy=", 0u) == 0u) {
			if (!cinder::parse_auto_policy(a.substr(14u), policy)) {
				std::fprintf(stderr, "cinder models: invalid --auto-policy\n");
				return 2;
			}
		} else if (a == "--dir") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder models: --dir requires an argument\n");
				return 2;
			}
			models_dir = args[++i];
		} else if (a.rfind("--dir=", 0u) == 0u) {
			models_dir = a.substr(6u);
		} else if (!a.empty() && a[0] == '-') {
			std::fprintf(stderr, "cinder models: unknown option '%s'\n", a.c_str());
			return 2;
		} else if (!saw_subcmd) {
			subcmd = a;
			saw_subcmd = true;
		} else if (target_id.empty()) {
			target_id = a;
		} else {
			std::fprintf(stderr, "cinder models: unexpected argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (subcmd == "list") {
		if (!target_id.empty()) {
			std::fprintf(stderr, "cinder models list: unexpected argument '%s'\n", target_id.c_str());
			return 2;
		}
		const auto models = list_cached_models(models_dir);
		cinder::HardwareProfile hw;
		if (show_fit)
			hw = probe_cli_hardware(policy == cinder::AutoPolicy::MetalOnly, policy);
		if (json_out) {
			JsonValue root = JsonValue::make_object();
			root["models_dir"] = models_dir;
			if (show_fit)
				root["auto_policy"] = cinder::auto_policy_name(policy);
			JsonValue arr = JsonValue::make_array();
			for (const auto &m : models) {
				JsonValue o = JsonValue::make_object();
				o["id"]            = m.id;
				o["dir_name"]      = m.dir_name;
				o["format"]        = m.format;
				o["weight_format"] = m.weight_format;
				o["entry_path"]    = m.entry_path;
				o["revision"]      = m.revision;
				o["total_bytes"]   = static_cast<int64_t>(m.total_bytes);
				o["pulled_at"]     = m.pulled_at;
				if (show_fit) {
					cinder::ModelFootprint fp;
					std::string ferr;
					if (cinder::inspect_model_footprint(m.entry_path,
									    cinder::KvCacheType::F16,
									    cinder::KvCacheType::F16,
									    fp, &ferr) == 0) {
						cinder::FitRequest freq;
						freq.policy = policy;
						const cinder::FitPlan plan = cinder::plan_model_fit(fp, hw, freq);
						JsonValue fit_obj;
						if (json_parse(cinder::format_fit_plan_json(fp, hw, plan), fit_obj) == 0)
							o["fit"] = std::move(fit_obj);
					} else {
						o["fit_error"] = ferr;
					}
				}
				arr.push_back(std::move(o));
			}
			root["models"] = std::move(arr);
			std::string s = json_stringify(root) + "\n";
			std::fwrite(s.data(), 1u, s.size(), stdout);
			return 0;
		}

		if (models.empty()) {
			std::printf("No cached models in %s\n"
				    "Pull one with: cinder pull <owner/repo>\n",
				    models_dir.c_str());
			return 0;
		}

		size_t id_w = 2u;
		for (const auto &m : models)
			id_w = std::max(id_w, m.id.size());
		if (show_fit) {
			std::printf("%-*s  %-6s  %-10s  %-5s  %-12s  %-7s  %s\n",
				    static_cast<int>(id_w), "ID", "FORMAT", "SIZE", "FIT", "MODE", "CTX", "REASON");
			for (const auto &m : models) {
				cinder::ModelFootprint fp;
				std::string ferr;
				if (cinder::inspect_model_footprint(m.entry_path,
								    cinder::KvCacheType::F16,
								    cinder::KvCacheType::F16,
								    fp, &ferr) == 0) {
					cinder::FitRequest freq;
					freq.policy = policy;
					const cinder::FitPlan plan = cinder::plan_model_fit(fp, hw, freq);
					const std::string ctx_str = plan.fits
									    ? std::to_string(plan.resolved_context_len)
									    : "-";
					std::printf("%-*s  %-6s  %-10s  %-5s  %-12s  %-7s  %s\n",
						    static_cast<int>(id_w),
						    m.id.c_str(),
						    m.weight_format.c_str(),
						    format_human_bytes(m.total_bytes).c_str(),
						    plan.fits ? "yes" : "no",
						    plan.fits ? cinder::fit_exec_mode_name(plan.chosen_mode) : "-",
						    ctx_str.c_str(),
						    plan.reason.c_str());
				} else {
					std::printf("%-*s  %-6s  %-10s  %-5s  %-12s  %-7s  %s\n",
						    static_cast<int>(id_w),
						    m.id.c_str(),
						    m.weight_format.c_str(),
						    format_human_bytes(m.total_bytes).c_str(),
						    "err", "-", "-", ferr.c_str());
				}
			}
			return 0;
		}
		std::printf("%-*s  %-6s  %-10s  %s\n", static_cast<int>(id_w), "ID", "FORMAT", "SIZE", "PATH");
		for (const auto &m : models) {
			std::printf("%-*s  %-6s  %-10s  %s\n",
				    static_cast<int>(id_w),
				    m.id.c_str(),
				    m.weight_format.c_str(),
				    format_human_bytes(m.total_bytes).c_str(),
				    m.entry_path.c_str());
		}
		return 0;
	}

	if (subcmd == "path") {
		if (target_id.empty()) {
			std::fprintf(stderr, "cinder models path: missing model <id>\n");
			return 2;
		}
		const std::string resolved = resolve_model_arg(target_id, models_dir);
		if (resolved.empty()) {
			std::fprintf(stderr, "cinder models path: model not found: %s\n", target_id.c_str());
			return 1;
		}
		std::printf("%s\n", resolved.c_str());
		return 0;
	}

	if (subcmd == "rm" || subcmd == "remove") {
		if (target_id.empty()) {
			std::fprintf(stderr, "cinder models rm: missing model <id>\n");
			return 2;
		}
		std::string err;
		int rc = remove_cached_model(models_dir, target_id, &err);
		if (rc != 0) {
			std::fprintf(stderr, "cinder models rm: %s\n", err.c_str());
			return 1;
		}
		std::printf("Removed %s\n", target_id.c_str());
		return 0;
	}

	std::fprintf(stderr, "cinder models: unknown subcommand '%s'\n", subcmd.c_str());
	print_models_usage();
	return 2;
}

int cmd_info(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	std::string model_arg;
	std::string models_dir = default_models_dir();
	bool json_out = false;
	cinder::IsqOptions isq{};
	cinder::FitRequest freq;
	if (const char *ep = std::getenv("CINDER_AUTO_POLICY"); ep && ep[0] != '\0')
		(void)cinder::parse_auto_policy(ep, freq.policy);

	auto parse_fit_mode = [](std::string_view s, cinder::FitExecMode &out) -> bool {
		if (s == "single-cpu" || s == "cpu")     { out = cinder::FitExecMode::SingleCpu; return true; }
		if (s == "single-metal" || s == "metal") { out = cinder::FitExecMode::SingleMetal; return true; }
		if (s == "single-hip" || s == "hip")     { out = cinder::FitExecMode::SingleHip; return true; }
		if (s == "single-cuda" || s == "cuda") {
			out = cinder::FitExecMode::SingleCuda;
			return true;
		}
		if (s == "layer-split")                  { out = cinder::FitExecMode::LayerSplit; return true; }
		if (s == "expert-split")                 { out = cinder::FitExecMode::ExpertSplit; return true; }
		if (s == "speculative")                  { out = cinder::FitExecMode::Speculative; return true; }
		if (s == "prefill-decode")               { out = cinder::FitExecMode::PrefillDecode; return true; }
		if (s == "prefill-accel") {
			out = cinder::FitExecMode::PrefillAccel;
			return true;
		}
		return false;
	};

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_info_usage();
			return 0;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--dir" && i + 1u < args.size()) {
			models_dir = args[++i];
		} else if (a == "--auto-policy" && i + 1u < args.size()) {
			if (!cinder::parse_auto_policy(args[++i], freq.policy)) {
				std::fprintf(stderr, "cinder info: invalid --auto-policy\n");
				return 2;
			}
		} else if (a == "--mode" && i + 1u < args.size()) {
			const std::string &m = args[++i];
			if (m == "auto") {
				freq.mode_explicit = false;
			} else if (parse_fit_mode(m, freq.explicit_mode)) {
				freq.mode_explicit = true;
			} else {
				std::fprintf(stderr, "cinder info: invalid --mode '%s'\n", m.c_str());
				return 2;
			}
		} else if (a == "--context-len" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			if (v == "auto" || v == "0") {
				freq.requested_context_len = 0u;
			} else {
				char *end = nullptr;
				unsigned long n = std::strtoul(v.c_str(), &end, 10);
				if (!end || *end != '\0' || n == 0ul || n > 0xFFFFFFFFul) {
					std::fprintf(stderr, "cinder info: invalid --context-len '%s'\n", v.c_str());
					return 2;
				}
				freq.requested_context_len = static_cast<uint32_t>(n);
			}
		} else if (a == "--weights" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			if (!cinder::parse_isq_option(v, isq)) {
				std::fprintf(stderr,
				             "cinder info: invalid --weights '%s' (expected "
				             "none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4)\n",
				             v.c_str());
				return 2;
			}
		} else if (a == "--kv-type" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			cinder::KvCacheType kv{};
			if (v == "f16")                          kv = cinder::KvCacheType::F16;
			else if (v == "bf16")                    kv = cinder::KvCacheType::BF16;
			else if (v == "f8_e4m3" || v == "fp8")   kv = cinder::KvCacheType::F8_E4M3;
			else if (v == "q8_0")                    kv = cinder::KvCacheType::Q8_0;
			else if (v == "q4_0")                    kv = cinder::KvCacheType::Q4_0;
			else if (v == "tq4")                     kv = cinder::KvCacheType::TQ4;
			else if (v == "tq3")                     kv = cinder::KvCacheType::TQ3;
			else {
				std::fprintf(stderr, "cinder info: invalid --kv-type '%s'\n", v.c_str());
				return 2;
			}
			freq.kv_type_k = kv;
			freq.kv_type_v = kv;
		} else if (a == "--max-batch-size" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			char *end = nullptr;
			unsigned long n = std::strtoul(v.c_str(), &end, 10);
			if (!end || *end != '\0' || n == 0ul || n > 16ul) {
				std::fprintf(stderr, "cinder info: invalid --max-batch-size '%s'\n", v.c_str());
				return 2;
			}
			freq.max_batch_size = static_cast<uint32_t>(n);
		} else if (!a.empty() && a[0] == '-') {
			std::fprintf(stderr, "cinder info: unknown or incomplete option '%s'\n", a.c_str());
			return 2;
		} else if (model_arg.empty()) {
			model_arg = a;
		} else {
			std::fprintf(stderr, "cinder info: unexpected argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (model_arg.empty()) {
		std::fprintf(stderr, "cinder info: missing <MODEL>\n");
		print_info_usage();
		return 2;
	}

	const std::string resolved = resolve_model_arg(model_arg, models_dir);
	if (resolved.empty()) {
		std::fprintf(stderr, "cinder info: model not found locally or in cache: %s\n", model_arg.c_str());
		return 1;
	}

	const cinder::AutoPolicy probe_policy =
		!freq.mode_explicit
			? freq.policy
			: (cinder::fit_request_needs_cuda(freq) ? cinder::AutoPolicy::CudaFirst
	                                                        : cinder::AutoPolicy::HipFirst);
	const cinder::HardwareProfile hw = probe_cli_hardware(
		!freq.mode_explicit && freq.policy == cinder::AutoPolicy::MetalOnly, probe_policy);
	cinder::ModelFootprint fp;
	std::string ferr;
	if (isq.is_auto) {
		std::unique_ptr<cinder::ModelStore> store;
		int rc = cinder::open_model_store(resolved, store, &ferr,
		                                  cinder::ModelStoreOpenMode::Metadata);
		if (rc == 0 && !store)
			rc = -EIO;
		cinder::ModelConfig cfg;
		if (rc == 0)
			rc = store->parse_model_config(cfg, &ferr);
		cinder::IsqScheme resolved_scheme = cinder::IsqScheme::None;
		if (rc == 0)
			rc = cinder::resolve_auto_isq_scheme(*store, cfg, hw, freq, isq,
			                                     resolved_scheme);
		if (rc == 0) {
			isq.is_auto = false;
			isq.scheme = resolved_scheme;
			if (isq.scheme != cinder::IsqScheme::None)
				store = cinder::wrap_model_store_isq(std::move(store), isq);
			rc = cinder::inspect_model_footprint_store(*store, cfg, freq.kv_type_k,
			                                           freq.kv_type_v, fp);
		}
		if (rc != 0) {
			std::fprintf(stderr, "cinder info: %s\n",
			             ferr.empty() ? std::strerror(-rc) : ferr.c_str());
			return 1;
		}
	} else {
		if (cinder::inspect_model_footprint(resolved, freq.kv_type_k, freq.kv_type_v, fp,
		                                    &ferr, cinder::RecurrentStateFormat::Fp32,
		                                    isq) != 0) {
			std::fprintf(stderr, "cinder info: %s\n", ferr.c_str());
			return 1;
		}
	}
	const cinder::FitPlan plan = cinder::plan_model_fit(fp, hw, freq);
	const std::string out = json_out
					? (cinder::format_fit_plan_json(fp, hw, plan) + "\n")
					: cinder::format_fit_plan_text(model_arg, fp, hw, plan);
	std::fwrite(out.data(), 1u, out.size(), stdout);
	return plan.fits ? 0 : 3;
}

} /* namespace cinder::cli */
