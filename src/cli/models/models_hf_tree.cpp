/*
 * Cinder CLI: src/cli/models/models_hf_tree.cpp
 *
 * Hugging Face repo/ref validation, tree JSON parsing, and MLX/GGUF file selection.
 */

#include "cli/cinder_models.h"
#include "cli/models/internal/models_internal.h"
#include "base/json.h"
#include "cli/cinder_paths.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::cli
{

namespace models_detail
{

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

namespace
{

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

	out_stem = no_ext.substr(0u, i - 1u);
	out_shard_idx = idx;
	return !out_stem.empty();
}

bool is_mlx_repo_file(const std::string &path)
{
	/* Only select top-level model files so nested auxiliary directories are skipped. */
	if (path.find('/') != std::string::npos)
		return false;
	const std::string lc = lower_ascii(path);
	if (lc == "config.json" || lc == "generation_config.json" || lc == "quantize_config.json" ||
	    lc == "hf_quant_config.json" || lc == "quantization_config.json" ||
	    lc == "model.safetensors.index.json" || lc == "vocab.json" || lc == "merges.txt" ||
	    lc == "special_tokens_map.json" || lc == "added_tokens.json" ||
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
	std::string key;  /* canonical grouping key (lowercase) */
	std::string stem; /* display stem (without -NNNNN-of-MMMMM.gguf or .gguf) */
	bool is_split = false;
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

		const std::string key =
			lower_ascii(is_split ? ("split:" + stem) : ("single:" + e.path));
		auto &b = by_key[key];
		if (b.key.empty()) {
			b.key = key;
			b.stem = stem;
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

} /* namespace */

bool validate_repo_and_rev(const std::string &spec, std::string &out_repo, std::string &out_rev,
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
		out_rev = spec.substr(at + 1u);
	} else {
		out_repo = spec;
	}

	size_t slash = out_repo.find('/');
	if (slash == std::string::npos || out_repo.find('/', slash + 1u) != std::string::npos) {
		err = "repository must be in 'owner/name' format";
		return false;
	}
	const std::string owner = out_repo.substr(0u, slash);
	const std::string name = out_repo.substr(slash + 1u);

	auto valid_segment = [](const std::string &seg) -> bool {
		if (seg.empty() || seg == "." || seg == ".." || seg.find("..") != std::string::npos)
			return false;
		for (char c : seg) {
			if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' ||
			      c == '-'))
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
		if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' ||
		      c == '-' || c == '/')) {
			err = "revision contains invalid characters: " + out_rev;
			return false;
		}
	}
	return true;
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
		} else if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' ||
		           c == '-') {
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
			if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' ||
			    c == '-')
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

} /* namespace models_detail */

using namespace models_detail;

int parse_hf_tree_json(std::string_view json_text, std::vector<HfTreeEntry> &out, std::string *err)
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

int select_hf_download_files(const std::vector<HfTreeEntry> &tree, const std::string &file_pattern,
                             std::string &out_format, std::vector<HfTreeEntry> &out_files,
                             std::vector<std::string> &out_gguf_choices, std::string *err)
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
			set_err(err,
			        "--file pattern specified, but repository contains no .gguf files");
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
						const std::string p_lc =
							lower_ascii(sh.second.path);
						const std::string b_lc =
							lower_ascii(basename_of(sh.second.path));
						if (p_lc == pat_lc || b_lc == pat_lc) {
							matched = true;
							break;
						}
					}
				} else if (tier == 1) {
					if (has_glob) {
						if (glob_match_ci(file_pattern, b.stem) ||
						    glob_match_ci(file_pattern,
						                  basename_of(b.stem))) {
							matched = true;
						}
						for (const auto &sh : b.shards) {
							if (glob_match_ci(file_pattern,
							                  sh.second.path) ||
							    glob_match_ci(
								    file_pattern,
								    basename_of(sh.second.path))) {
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
						if (substring_match_ci(sh.second.path,
						                       file_pattern)) {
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
				out_gguf_choices.push_back(
					gguf_bundles[idx].shards.front().second.path);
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
		std::sort(
			out_files.begin(), out_files.end(),
			[](const HfTreeEntry &a, const HfTreeEntry &b) { return a.path < b.path; });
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
		set_err(err,
		        "repository contains multiple GGUF quantizations; pass --file <pattern>");
		return -EAGAIN;
	}

	set_err(err, "no supported MLX safetensors or GGUF model files found in repository");
	return -ENOENT;
}

bool parse_hf_model_ref(const std::string &arg, std::string &out_repo, std::string &out_rev,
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
		head = arg.substr(0u, colon);
		quant = arg.substr(colon + 1u);
		if (quant.empty() || quant.front() == '-' || quant == "." || quant == ".." ||
		    (ends_with_ci(quant, ".gguf") && quant.size() == 5u))
			return false;
		for (char c : quant) {
			if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' ||
			      c == '-'))
				return false;
		}
	}

	std::string repo;
	std::string rev;
	std::string verr;
	if (!validate_repo_and_rev(head, repo, rev, verr))
		return false;
	const std::string name = repo.substr(repo.find('/') + 1u);
	if (ends_with_ci(name, ".gguf") || ends_with_ci(name, ".safetensors") ||
	    ends_with_ci(name, ".bin"))
		return false;

	out_repo = repo;
	out_rev = (head.find('@') != std::string::npos) ? rev : std::string();
	out_file_filter = quant;
	return true;
}

std::string normalize_hf_pull_key(const std::string &repo, const std::string &file_filter)
{
	const std::string q = normalize_quant_selector(file_filter);
	return lower_ascii(q.empty() ? repo : (repo + ":" + q));
}

} /* namespace cinder::cli */
