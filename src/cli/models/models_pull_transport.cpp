/*
 * Cinder CLI: src/cli/models/models_pull_transport.cpp
 *
 * Subprocess capture, HF auth token resolution, curl download transport,
 * SHA-256 verification, and model manifest writing.
 */

#include "cli/cinder_models.h"
#include "cli/models/internal/models_internal.h"
#include "base/json.h"
#include "cli/cinder_paths.h"

#include <cerrno>
#include <climits>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::cli
{
namespace
{

using models_detail::derive_gguf_tag;
using models_detail::format_human_bytes;
using models_detail::hf_endpoint;
using models_detail::lower_ascii;
using models_detail::mkdir_p;
using models_detail::parent_dir;
using models_detail::sanitize_dir_name;
using models_detail::trim_ws;
using models_detail::url_encode_path;
using models_detail::validate_repo_and_rev;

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
	std::function<bool()> should_cancel;
	std::string watch_file_path;
	std::function<bool(uint64_t)> on_file_bytes; /* return false to cancel */
};

int run_subprocess_capture(const std::vector<std::string> &argv, std::string *out_stdout,
                           std::string *out_stderr, bool inherit_stderr = false,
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
		if (out_pipe[0] >= 0) {
			::close(out_pipe[0]);
			::close(out_pipe[1]);
		}
		return -e;
	}

	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		if (out_pipe[0] >= 0) {
			::close(out_pipe[0]);
			::close(out_pipe[1]);
		}
		if (err_pipe[0] >= 0) {
			::close(err_pipe[0]);
			::close(err_pipe[1]);
		}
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

	if (out_pipe[1] >= 0)
		::close(out_pipe[1]);
	if (err_pipe[1] >= 0)
		::close(err_pipe[1]);

	if (out_stdout)
		out_stdout->clear();
	if (out_stderr && !inherit_stderr)
		out_stderr->clear();

	const bool has_monitor =
		monitor && (monitor->should_cancel ||
	                    (!monitor->watch_file_path.empty() && monitor->on_file_bytes));
	uint64_t last_watched_bytes = 0u;
	bool cancelled = false;

	auto check_monitor = [&]() -> bool {
		if (!has_monitor)
			return true;
		if (monitor->should_cancel && monitor->should_cancel()) {
			cancelled = true;
			return false;
		}
		if (!monitor->watch_file_path.empty() && monitor->on_file_bytes) {
			struct stat wst{};
			if (::stat(monitor->watch_file_path.c_str(), &wst) == 0 &&
			    wst.st_size > 0) {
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
			if (out_slot >= 0 &&
			    (pfds[out_slot].revents & (POLLIN | POLLHUP | POLLERR)))
				read_fd(fd_out, *out_stdout);
			if (err_slot >= 0 &&
			    (pfds[err_slot].revents & (POLLIN | POLLHUP | POLLERR)))
				read_fd(fd_err, *out_stderr);
		}
		if (!check_monitor())
			break;
	}
	if (fd_out >= 0)
		::close(fd_out);
	if (fd_err >= 0)
		::close(fd_err);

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
	struct sigaction dfl{};
	dfl.sa_handler = SIG_DFL;
	sigemptyset(&dfl.sa_mask);
	::sigaction(sig, &dfl, nullptr);
	::raise(sig);
}

/* RAII temporary 0600 header file for curl (-H @<path>) so HF tokens never appear in argv. */
struct TempHeaderFile {
	std::string path;
	bool handlers_installed = false;

	~TempHeaderFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
		release_handlers();
	}

	void install_handlers()
	{
		struct sigaction act{};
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
			err = std::string("failed to create temp header file: ") +
			      std::strerror(errno);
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
				err = std::string("failed writing temp header file: ") +
				      std::strerror(e);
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

namespace
{

int compute_file_sha256(const std::string &path, std::string &out_hex, std::string &err)
{
	std::string stdout_s;
	std::string stderr_s;
	int rc = run_subprocess_capture({"/usr/bin/shasum", "-a", "256", "--", path}, &stdout_s,
	                                &stderr_s, false);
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

int write_model_manifest(const std::string &model_dir, const CachedModel &meta,
                         const std::string &rel_entry, const std::vector<std::string> &files,
                         std::string &err)
{
	JsonValue root = JsonValue::make_object();
	root["id"] = meta.id;
	root["format"] = meta.format;
	root["entry"] = rel_entry;
	root["revision"] = meta.revision;
	root["total_bytes"] = static_cast<int64_t>(meta.total_bytes);
	root["pulled_at"] = meta.pulled_at;
	JsonValue farr = JsonValue::make_array();
	for (const auto &f : files)
		farr.push_back(f);
	root["files"] = std::move(farr);

	const std::string final_path = model_dir + "/cinder-model.json";
	const std::string tmp_path =
		final_path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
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

} /* namespace */

namespace models_detail
{

/* Shared pull pipeline. cli_log mirrors the `cinder pull` stderr progress lines; otherwise curl
 * stderr is captured so library callers stay silent. Failure text is stored in *err without any
 * "cinder pull:" prefix. */
int pull_hf_model_impl(const PullModelOptions &opts, const PullProgressCallback &on_progress,
                       CachedModel *out_model, std::vector<std::string> *out_choices,
                       std::string *err_out, bool cli_log)
{
	std::string err;
	auto fail = [&](int code, const std::string &msg) {
		if (err_out)
			*err_out = msg;
		return code;
	};
	auto emit = [&](const std::string &status, const std::string &digest, uint64_t total,
	                uint64_t completed) -> bool {
		if (!on_progress)
			return true;
		PullProgressEvent ev;
		ev.status = status;
		ev.digest = digest;
		ev.total = total;
		ev.completed = completed;
		return on_progress(ev);
	};

	std::string repo;
	std::string rev;
	if (!validate_repo_and_rev(opts.repo_spec, repo, rev, err))
		return fail(-EINVAL, err);
	const std::string &file_pattern = opts.file_pattern;
	const std::string &models_dir = opts.models_dir;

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
	const std::string tree_url = hf_endpoint() + "/api/models/" + repo + "/tree/" +
	                             url_encode_path(rev) + "?recursive=1";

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
		                          " (exit " + std::to_string(rc) +
		                          "): " + trim_ws(curl_err));
	}

	std::vector<HfTreeEntry> entries;
	if (parse_hf_tree_json(tree_json, entries, &err) != 0)
		return fail(-EIO, err);

	/* 2. Select files to download. */
	std::string format;
	std::vector<HfTreeEntry> selected;
	std::vector<std::string> choices;
	const int sel_rc =
		select_hf_download_files(entries, file_pattern, format, selected, choices, &err);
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

	const std::string dir_name = sanitize_dir_name(model_id);
	const std::string model_dir = models_dir + "/" + dir_name;
	if (int mkrc = mkdir_p(model_dir); mkrc != 0) {
		return fail(-EIO, "failed to create " + model_dir + ": " + std::strerror(-mkrc));
	}

	/* 4. Download each file resumably to .part, verify SHA-256, and atomically rename. */
	uint64_t total_bytes = 0u;
	std::vector<std::string> downloaded_files;
	downloaded_files.reserve(selected.size());

	if (cli_log)
		std::fprintf(stderr, "Pulling %s (%s, %zu file%s) into %s\n", model_id.c_str(),
		             format.c_str(), selected.size(), selected.size() == 1u ? "" : "s",
		             model_dir.c_str());

	for (size_t idx = 0u; idx < selected.size(); ++idx) {
		const auto &f = selected[idx];
		if (!is_safe_relative_path(f.path)) {
			return fail(-EIO, "rejecting unsafe file path '" + f.path + "'");
		}
		const std::string dst_path = model_dir + "/" + f.path;
		const std::string part_path = dst_path + ".part";
		if (int mkrc = mkdir_p(parent_dir(dst_path)); mkrc != 0) {
			return fail(-EIO, "failed creating directory for " + dst_path + ": " +
			                          std::strerror(-mkrc));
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

		const std::string digest =
			f.lfs_oid.empty() ? std::string() : "sha256:" + f.lfs_oid;
		if (!emit("downloading " + f.path, digest, f.size, already_valid ? f.size : 0u))
			return -ECANCELED;

		if (already_valid) {
			if (cli_log)
				std::fprintf(stderr, "  [%zu/%zu] %s (cached)\n", idx + 1u,
				             selected.size(), f.path.c_str());
		} else {
			if (cli_log)
				std::fprintf(stderr, "  [%zu/%zu] %s (%s)\n", idx + 1u,
				             selected.size(), f.path.c_str(),
				             format_human_bytes(f.size).c_str());

			const std::string file_url = hf_endpoint() + "/" + repo + "/resolve/" +
			                             url_encode_path(rev) + "/" +
			                             url_encode_path(f.path);

			std::string dl_err;
			auto run_curl_download = [&](bool resume) -> int {
				std::vector<std::string> dl_argv = {"/usr/bin/curl", "-fsSL",
				                                    "--retry", "3"};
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
					dl_mon.on_file_bytes = [&](uint64_t bytes) -> bool {
						const uint64_t clamped =
							(f.size > 0u && bytes > f.size) ? f.size
											: bytes;
						return emit("downloading " + f.path, digest, f.size,
						            clamped);
					};
				}
				const SubprocessMonitor *mon_ptr =
					(opts.should_cancel || on_progress) ? &dl_mon : nullptr;
				return run_subprocess_capture(dl_argv, nullptr,
				                              cli_log ? nullptr : &dl_err, cli_log,
				                              mon_ptr);
			};

			struct stat pst{};
			const bool had_part =
				(::stat(part_path.c_str(), &pst) == 0 && pst.st_size > 0);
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
				return fail(-EIO, "failed to commit " + dst_path + ": " +
				                          std::strerror(errno));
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
	meta.id = model_id;
	meta.dir_name = dir_name;
	meta.format = format;
	meta.entry_path = (rel_entry == ".") ? model_dir : (model_dir + "/" + rel_entry);
	meta.revision = rev;
	meta.total_bytes = total_bytes;
	meta.pulled_at = utc_iso8601_now();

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

} /* namespace models_detail */

int pull_hf_model(const PullModelOptions &opts, const PullProgressCallback &on_progress,
                  CachedModel *out_model, std::vector<std::string> *out_choices, std::string *err)
{
	return models_detail::pull_hf_model_impl(opts, on_progress, out_model, out_choices, err,
	                                         false);
}

} /* namespace cinder::cli */
