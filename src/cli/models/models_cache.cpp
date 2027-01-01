/*
 * Cinder CLI: src/cli/models/models_cache.cpp
 *
 * Local model cache inspection, format detection, resolution, auto-pull bridge,
 * and safe model removal.
 */

#include "cli/cinder_models.h"
#include "cli/models/internal/models_internal.h"
#include "base/json.h"
#include "cli/cinder_paths.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::cli
{

namespace models_detail
{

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
	return !p.empty() && ::stat(p.c_str(), &st) == 0 &&
	       (S_ISREG(st.st_mode) || S_ISDIR(st.st_mode));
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
		std::string part =
			(next == std::string::npos) ? dir.substr(pos) : dir.substr(pos, next - pos);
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

} /* namespace models_detail */

namespace
{

using models_detail::lower_ascii;
using models_detail::normalize_quant_selector;
using models_detail::path_exists_any;
using models_detail::set_err;
using models_detail::starts_with_ci;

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

bool auto_pull_disabled_by_env()
{
	const char *env = std::getenv("CINDER_NO_AUTO_PULL");
	if (!env || env[0] == '\0')
		return false;
	const std::string v = lower_ascii(env);
	return v == "1" || v == "true" || v == "yes";
}

/* Entry path of the cached model for repo[:quant] pulled at exactly `rev`, or empty. */
std::string find_cached_at_revision(const std::string &models_dir, const std::string &repo,
                                    const std::string &quant, const std::string &rev)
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
		const std::string sub_dir = models_dir + "/" + dir_name;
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

		const JsonValue *jid = root.find("id");
		const JsonValue *jfmt = root.find("format");
		if (!jid || !jid->is_string() || jid->as_string().empty())
			continue;
		if (!jfmt || !jfmt->is_string() ||
		    (jfmt->as_string() != "gguf" && jfmt->as_string() != "mlx")) {
			continue;
		}

		std::string rel_entry = ".";
		if (const JsonValue *je = root.find("entry");
		    je && je->is_string() && !je->as_string().empty())
			rel_entry = je->as_string();

		if (rel_entry != "." && !is_safe_relative_path(rel_entry))
			continue;

		CachedModel m;
		m.id = jid->as_string();
		m.dir_name = dir_name;
		m.format = jfmt->as_string();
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

	std::sort(out.begin(), out.end(),
	          [](const CachedModel &a, const CachedModel &b) { return a.id < b.id; });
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

std::string resolve_or_pull_model_arg(const InstallPaths &paths, const std::string &model_arg,
                                      const std::string &models_dir, bool allow_auto_pull,
                                      bool *out_pull_attempted, std::string *err)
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
	const std::string base_ref = quant_norm.empty() ? repo : repo + ":" + quant_norm;

	/* A pinned @rev is served from cache only when the cached copy is at that exact revision
	 * (even under --no-pull); otherwise it is re-pulled below. Unpinned refs use any cached copy. */
	resolved = rev.empty() ? (base_ref != model_arg ? resolve_model_arg(base_ref, models_dir)
	                                                : std::string())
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

int remove_cached_model(const std::string &models_dir, const std::string &id, std::string *err)
{
	if (models_dir.empty() || id.empty()) {
		set_err(err, "models_dir and model id must be non-empty");
		return -EINVAL;
	}
	if (id == "." || id == ".." || id[0] == '/' || id.find("..") != std::string::npos ||
	    id.find('\\') != std::string::npos || id.find('\0') != std::string::npos) {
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
	if (!is_safe_relative_path(target_dir_name) ||
	    target_dir_name.find('/') != std::string::npos) {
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

} /* namespace cinder::cli */
