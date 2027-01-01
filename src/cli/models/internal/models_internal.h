/*
 * Cinder CLI: src/cli/models/internal/models_internal.h
 *
 * Private shared helpers for src/cli/models/. Never include outside src/cli/.
 */
#ifndef CINDER_CLI_MODELS_INTERNAL_H
#define CINDER_CLI_MODELS_INTERNAL_H

#include "cli/cinder_models.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli::models_detail
{

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

inline std::string trim_ws(std::string_view s)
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

inline bool ends_with_ci(std::string_view s, std::string_view suffix)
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

inline bool starts_with_ci(std::string_view s, std::string_view prefix)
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

std::string basename_of(std::string_view path);
std::string parent_dir(const std::string &path);
bool path_exists_any(const std::string &p);
bool path_exists_dir(const std::string &p);
int mkdir_p(const std::string &dir);

bool validate_repo_and_rev(const std::string &spec, std::string &out_repo, std::string &out_rev,
                           std::string &err);
std::string normalize_quant_selector(const std::string &quant);
std::string hf_endpoint();
std::string url_encode_path(std::string_view rel_path);
std::string sanitize_dir_name(std::string_view model_id);
std::string derive_gguf_tag(const std::string &file_pattern, const HfTreeEntry &first_file);
std::string format_human_bytes(uint64_t bytes);

int pull_hf_model_impl(const PullModelOptions &opts, const PullProgressCallback &on_progress,
                       CachedModel *out_model, std::vector<std::string> *out_choices,
                       std::string *err_out, bool cli_log);

} /* namespace cinder::cli::models_detail */

#endif /* CINDER_CLI_MODELS_INTERNAL_H */
