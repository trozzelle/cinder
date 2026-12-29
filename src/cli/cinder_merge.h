/*
 * Cinder CLI: src/cli/cinder_merge.h
 *
 * Zero-Python streaming offline LoRA merge (`cinder merge`): folds one or more
 * HF PEFT, MLX-LM, or GGUF LoRA adapters into a Hugging Face safetensors base
 * checkpoint (unquantized F32/F16/BF16, or quantized with --dequantize) and
 * writes sharded safetensors + config/tokenizer assets with single-tensor peak RAM.
 */
#ifndef CINDER_CLI_MERGE_H
#define CINDER_CLI_MERGE_H

#include "cli/cinder_paths.h"
#include "formats/lora.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder::cli
{

enum class MergeDtype : uint8_t {
	Auto = 0, /* Preserve base tensor dtype (BF16 for dequantized tensors) */
	Bf16 = 1,
	F16 = 2,
	F32 = 3,
};

struct MergeOptions {
	std::string base_model_path;
	std::vector<LoraSpec> loras;
	std::string output_dir;
	MergeDtype dtype = MergeDtype::Auto;
	double max_shard_gb = 4.5;
	bool dequantize = false;
	bool overwrite = false;
};

struct MergeStats {
	size_t total_tensors = 0u;
	size_t merged_tensors = 0u;
	size_t dequantized_tensors = 0u;
	size_t shards_written = 0u;
	uint64_t total_bytes_written = 0u;
};

int merge_lora_to_safetensors(const MergeOptions &opts, MergeStats *stats = nullptr,
                              std::string *err = nullptr);

int cmd_merge(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_MERGE_H */
