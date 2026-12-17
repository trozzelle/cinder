/*
 * Cinder CLI: src/cli/cinder_models.h
 *
 * Local model cache management (`cinder models`) and Hugging Face Hub
 * downloader (`cinder pull`) supporting MLX safetensors directories and
 * single/multi-shard GGUF models.
 */
#ifndef CINDER_CLI_MODELS_H
#define CINDER_CLI_MODELS_H

#include "cli/cinder_paths.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

struct CachedModel {
	std::string id;          /* e.g. "mlx-community/Qwen3.5-0.8B-4bit" or "owner/repo:Q4_K_M" */
	std::string dir_name;    /* safe directory name under models_dir */
	std::string format;      /* manifest format: "gguf" | "mlx" (safetensors directory) */
	std::string weight_format; /* display label: GGUF | MLX | FP4 | FP8 | EXL3 | CT */
	std::string entry_path;  /* path passed to --model (first shard .gguf or model dir) */
	std::string revision;
	uint64_t    total_bytes = 0u;
	std::string pulled_at;
};

struct HfTreeEntry {
	std::string path;
	std::string type;        /* "file" | "directory" */
	uint64_t    size = 0u;
	std::string lfs_oid;     /* SHA-256 hex if LFS */
};

struct PullProgressEvent {
	std::string status;    /* e.g. "pulling manifest", "downloading <file>", "verifying sha256 digest", "writing manifest", "success" */
	std::string digest;    /* "sha256:<hex>" when known */
	uint64_t    total     = 0u;
	uint64_t    completed = 0u;
};
using PullProgressCallback = std::function<bool(const PullProgressEvent &)>; /* return false to cancel */

struct PullModelOptions {
	std::string           repo_spec;    /* owner/repo[@rev] */
	std::string           file_pattern; /* optional GGUF quant/file selector */
	std::string           models_dir;
	std::string           token;        /* optional override; falls back to HF_TOKEN / ~/.cache/huggingface/token */
	std::function<bool()> should_cancel; /* optional cooperative cancel predicate polled during download */
	bool                  install_signal_handlers = false; /* CLI-only; library/router callers keep false */
};

/* Canonical lowercase pull/cache dedupe key for repo + optional quant/file selector (strips @rev and .gguf). */
std::string normalize_hf_pull_key(const std::string &repo, const std::string &file_filter);

/* Returns 0 on success, -EINVAL invalid ref, -EAGAIN ambiguous GGUF choices (populates out_choices),
 * -ECANCELED if cancelled via on_progress or should_cancel, -EIO on network/SHA-256/disk failure. */
int pull_hf_model(const PullModelOptions &opts,
		  const PullProgressCallback &on_progress,
		  CachedModel *out_model = nullptr,
		  std::vector<std::string> *out_choices = nullptr,
		  std::string *err = nullptr);

/* Parse Hugging Face /api/models/<repo>/tree/<rev>?recursive=1 JSON array. */
int parse_hf_tree_json(std::string_view json_text,
		       std::vector<HfTreeEntry> &out,
		       std::string *err = nullptr);

/* Select files to download for either an MLX/safetensors repo or GGUF repo (--file filter).
 * Returns 0 on unambiguous selection, -EAGAIN when multiple GGUF quants exist (populates choices). */
int select_hf_download_files(const std::vector<HfTreeEntry> &tree,
			     const std::string &file_pattern,
			     std::string &out_format,
			     std::vector<HfTreeEntry> &out_files,
			     std::vector<std::string> &out_gguf_choices,
			     std::string *err = nullptr);

/* Display label for a cached model's weight format, derived from its manifest format and the
 * downloaded config.json / hf_quant_config.json: "GGUF", "FP4" (nvfp4 / mxfp4 / modelopt FP4),
 * "FP8", "EXL3", "CT" (compressed-tensors) or "MLX" (any other safetensors directory).
 * Missing or malformed config files fall back to "MLX". */
std::string detect_cached_model_format(const std::string &model_dir,
				       const std::string &manifest_format);

/* Resolve user MODEL argument: local file/dir -> cached model ID -> empty if not found. */
std::string resolve_model_arg(const std::string &model_arg, const std::string &models_dir);

/* Parse a Hugging Face model reference: owner/repo, owner/repo@rev, owner/repo:quant or
 * owner/repo@rev:quant. out_rev is empty when no @rev was given; out_file_filter is the quant
 * selector (passed to `cinder pull --file`) or empty. Rejects local-path look-alikes (leading
 * '/', './', '../', '~', '..', '\\', '://', whitespace/control chars) and repos ending in
 * .gguf/.safetensors/.bin. Outputs are cleared on failure. */
bool parse_hf_model_ref(const std::string &arg,
			std::string &out_repo,
			std::string &out_rev,
			std::string &out_file_filter);

/* resolve_model_arg(), then — when nothing local/cached matches, allow_auto_pull is true,
 * $CINDER_NO_AUTO_PULL is not 1/true/yes and the argument parses as a Hugging Face reference —
 * pull it into models_dir (progress on stderr) and resolve it again. Returns the resolved path, or
 * empty when not found / pull failed. *out_pull_attempted reports whether a pull was started;
 * *err receives the failure reason when a pull was attempted and failed. */
std::string resolve_or_pull_model_arg(const InstallPaths &paths,
				      const std::string &model_arg,
				      const std::string &models_dir,
				      bool allow_auto_pull,
				      bool *out_pull_attempted = nullptr,
				      std::string *err = nullptr);

/* Scan models_dir for cached models (sorted by id). */
std::vector<CachedModel> list_cached_models(const std::string &models_dir);

/* Remove a cached model by id (validates path stays strictly inside models_dir). */
int remove_cached_model(const std::string &models_dir,
			const std::string &id,
			std::string *err = nullptr);

/* CLI handlers */
int cmd_pull(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_models(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_info(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_MODELS_H */
