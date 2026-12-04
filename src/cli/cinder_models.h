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

/* Scan models_dir for cached models (sorted by id). */
std::vector<CachedModel> list_cached_models(const std::string &models_dir);

/* Remove a cached model by id (validates path stays strictly inside models_dir). */
int remove_cached_model(const std::string &models_dir,
			const std::string &id,
			std::string *err = nullptr);

/* CLI handlers */
int cmd_pull(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_models(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_MODELS_H */
