/*
 * Cinder CLI: src/cli/cinder_quantize_gguf.h
 *
 * Streaming offline GGUF -> GGUF v3 quantizer supporting Q8_0, Q4_0, MXFP4,
 * Q4_K, Q6_K, and mixed Q4_K_M presets with opt-in --requantize.
 */
#ifndef CINDER_CLI_CINDER_QUANTIZE_GGUF_H
#define CINDER_CLI_CINDER_QUANTIZE_GGUF_H

#include "model_config.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cinder::cli {

enum class GgufQuantPreset : uint8_t {
	Q8_0   = 0,
	Q4_0   = 1,
	Mxfp4  = 2,
	Q4_K   = 3,
	Q6_K   = 4,
	Q4_K_M = 5,
};

struct GgufQuantOptions {
	std::string     input_path;
	std::string     output_path;
	GgufQuantPreset preset          = GgufQuantPreset::Q4_K_M;
	bool            quantize_embed  = false;
	bool            quantize_output = false;
	GgmlType        embed_type      = GgmlType::Unknown; /* Unknown = default */
	GgmlType        output_type     = GgmlType::Unknown; /* Unknown = default */
	bool            requantize      = false;
	uint32_t        threads         = 0u; /* 0 = auto */
	bool            overwrite       = false;
};

struct GgufQuantStats {
	size_t   total_tensors             = 0u;
	size_t   quantized_tensors         = 0u;
	size_t   passthrough_tensors       = 0u;
	size_t   skipped_unaligned_tensors = 0u;
	uint64_t input_weight_bytes        = 0u;
	uint64_t output_bytes              = 0u;
	double   elapsed_ms                = 0.0;
};

int quantize_gguf(const GgufQuantOptions &opts,
		  GgufQuantStats *stats = nullptr,
		  std::string *err = nullptr);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_CINDER_QUANTIZE_GGUF_H */
