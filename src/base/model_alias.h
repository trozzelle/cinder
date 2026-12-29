/*
 * Cinder: engine/model_alias.h
 *
 * Default model alias / Scope model id derivation shared by cinder-serve and
 * cinder-infer. The alias is the name a client sees in /v1/models and the id
 * under which Cinder Scope stores steering vectors, so it must be stable and
 * human-readable for the common ways a model is laid out on disk:
 *
 *   - a GGUF file                      /models/qwen3-8b.gguf       -> qwen3-8b.gguf
 *   - a local model directory          /models/MyModel/            -> MyModel
 *   - a relative "." or ".." path      resolved to the real directory name
 *   - a Hugging Face Hub cache snapshot
 *       .../models--<org>--<repo>/snapshots/<rev>  -> <org>/<repo>
 *       .../models--<repo>/snapshots/<rev>         -> <repo>
 *
 * Header-only and independent of any weight-format specifics.
 */
#pragma once

#include <filesystem>
#include <string>
#include <system_error>

namespace cinder::engine {

inline std::string derive_default_model_alias(const std::string &model_path)
{
	namespace fs = std::filesystem;

	std::string s = model_path;
	while (s.size() > 1u && s.back() == '/')
		s.pop_back();

	auto leaf_of = [](const std::string &p) {
		const size_t slash = p.find_last_of('/');
		return slash == std::string::npos ? p : p.substr(slash + 1u);
	};

	std::string leaf = leaf_of(s);
	if (leaf == "." || leaf == "..") {
		/* A lexical "." / ".." names nothing; use the real directory it
		 * points at. Symlinks are only followed in this case. */
		std::error_code ec;
		const fs::path canon = fs::weakly_canonical(fs::path(s), ec);
		if (ec)
			return "cinder-model";
		s = canon.generic_string();
		while (s.size() > 1u && s.back() == '/')
			s.pop_back();
		leaf = leaf_of(s);
	}
	if (leaf.empty())
		return "cinder-model";

	/* Hugging Face Hub cache: <hub>/models--<org>--<repo>/snapshots/<rev>. */
	const fs::path p(s);
	const fs::path snapshots = p.parent_path();
	if (snapshots.filename() == "snapshots") {
		const std::string repo_dir = snapshots.parent_path().filename().string();
		constexpr char kPrefix[] = "models--";
		constexpr size_t kPrefixLen = sizeof(kPrefix) - 1u;
		if (repo_dir.size() > kPrefixLen && repo_dir.compare(0, kPrefixLen, kPrefix) == 0) {
			const std::string rest = repo_dir.substr(kPrefixLen);
			const size_t sep = rest.find("--");
			if (sep == std::string::npos)
				return rest;
			if (sep > 0u && sep + 2u < rest.size())
				return rest.substr(0, sep) + "/" + rest.substr(sep + 2u);
		}
	}
	return leaf;
}

} // namespace cinder::engine
