/*
 * Cinder CLI: src/cli/cinder_quantize_safetensors.h
 *
 * Streaming offline safetensors quantizer (`cinder quantize`) producing:
 *   - MLX Affine (2, 3, 4, 5, 6, 8-bit; group_size 32, 64, 128)
 *   - MLX / OCP MXFP4 (mode: "mxfp4", bits=4, group_size=32)
 *   - Hugging Face FP8 E4M3FN (2D [B, B] block or per-row OutputVec scales)
 */
#ifndef CINDER_CLI_CINDER_QUANTIZE_SAFETENSORS_H
#define CINDER_CLI_CINDER_QUANTIZE_SAFETENSORS_H

#include <cstddef>
#include <cstdint>
#include <string>

namespace cinder::cli {

enum class SafetensorsQuantFormat : uint8_t {
	MlxAffine = 0, /* bits in {2,3,4,5,6,8}, group_size in {32,64,128} */
	MlxMxfp4  = 1, /* mode: "mxfp4", bits=4, group_size=32 */
	Fp8       = 2, /* quant_method: "fp8", fmt: "e4m3" */
};

enum class Fp8ScaleMode : uint8_t {
	Block2D = 0, /* [block_size, block_size] weight_scale_inv */
	Row     = 1, /* [R, 1] OutputVec weight_scale_inv */
};

struct SafetensorsQuantOptions {
	std::string            input_path;
	std::string            output_dir;
	SafetensorsQuantFormat format          = SafetensorsQuantFormat::MlxAffine;
	uint32_t               bits            = 4u;
	uint32_t               group_size      = 64u;
	Fp8ScaleMode           fp8_mode        = Fp8ScaleMode::Block2D;
	uint32_t               fp8_block_size  = 128u;
	bool                   quantize_embed  = false;
	bool                   quantize_output = false;
	uint32_t               embed_bits      = 0u; /* 0 = use `bits` */
	uint32_t               output_bits     = 0u; /* 0 = use `bits` */
	bool                   requantize      = false;
	double                 max_shard_gb    = 4.5;
	uint32_t               threads         = 0u; /* 0 = auto */
	bool                   overwrite       = false;
};

struct SafetensorsQuantStats {
	size_t   total_tensors             = 0u;
	size_t   quantized_tensors         = 0u;
	size_t   passthrough_tensors       = 0u;
	size_t   skipped_unaligned_tensors = 0u;
	size_t   shards_written            = 0u;
	uint64_t input_weight_bytes        = 0u;
	uint64_t output_bytes              = 0u;
	double   elapsed_ms                = 0.0;
};

int quantize_safetensors(const SafetensorsQuantOptions &opts,
			 SafetensorsQuantStats *stats = nullptr,
			 std::string *err = nullptr);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_CINDER_QUANTIZE_SAFETENSORS_H */
