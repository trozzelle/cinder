/*
 * Cinder CLI: src/cli/cinder_quantize.h
 *
 * Unified offline zero-Python quantization subcommand (`cinder quantize`):
 *   cinder quantize <MODEL> --format <FMT> -o <OUT> [options]
 *
 * Dispatches Safetensors checkpoints (MLX Affine 2-8 bit, MLX MXFP4, HF FP8)
 * to `quantize_safetensors()` and GGUF checkpoints (Q8_0, Q4_0, MXFP4, Q4_K,
 * Q6_K, Q4_K_M) to `quantize_gguf()`.
 */
#ifndef CINDER_CLI_CINDER_QUANTIZE_H
#define CINDER_CLI_CINDER_QUANTIZE_H

#include "cli/cinder_paths.h"
#include "cli/cinder_quantize_gguf.h"
#include "cli/cinder_quantize_safetensors.h"
#include "core/model_config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::cli
{

enum class QuantizeTargetFormat : uint8_t {
	None = 0,
	/* Safetensors-only */
	Mlx2,
	Mlx3,
	Mlx4,
	Mlx5,
	Mlx6,
	Mlx8,
	Fp8,
	/* Both containers (dispatched by detected input container) */
	Mxfp4,
	/* GGUF-only */
	Q8_0,
	Q4_0,
	Q4_K,
	Q6_K,
	Q4_K_M,
};

enum class QuantizeContainer : uint8_t {
	Unknown = 0,
	Safetensors = 1,
	Gguf = 2,
};

struct QuantizeCliOptions {
	std::string model_arg;
	std::string output_path;
	std::string models_dir;
	QuantizeTargetFormat format = QuantizeTargetFormat::None;

	/* MLX Affine tuning */
	bool group_size_set = false;
	uint32_t group_size = 64u;
	uint32_t embed_bits = 0u;
	uint32_t output_bits = 0u;

	/* FP8 tuning */
	bool fp8_mode_set = false;
	Fp8ScaleMode fp8_mode = Fp8ScaleMode::Block2D;
	bool block_size_set = false;
	uint32_t fp8_block_size = 128u;

	/* GGUF tuning */
	GgmlType embed_type = GgmlType::Unknown;
	GgmlType output_type = GgmlType::Unknown;

	/* Shared options */
	bool quantize_embed = false;
	bool quantize_output = false;
	bool requantize = false;
	bool max_shard_gb_set = false;
	double max_shard_gb = 4.5;
	uint32_t threads = 0u;
	bool overwrite = false;
	bool json_out = false;
	bool help = false;
};

const char *quantize_format_name(QuantizeTargetFormat fmt);

/* Detect Safetensors vs GGUF container for an existing local path. */
QuantizeContainer detect_quantize_container(const std::string &path);

/* Parse CLI arguments for `cinder quantize`. Returns 0 on success or -EINVAL on error. */
int parse_quantize_args(const std::vector<std::string> &args, QuantizeCliOptions &out,
                        std::string &err);

/* Execute `cinder quantize` subcommand (returns 0 on success, 1 on runtime error, 2 on usage error). */
int cmd_quantize(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_CINDER_QUANTIZE_H */
