/*
 * Cinder: engine/compressed_tensors_safetensors.h
 *
 * Mmap-backed `compressed-tensors` (vLLM / llm-compressor)
 * safetensors ModelStore composed on top of SafetensorsHfArchive. Maps the
 * checkpoint's `quantization_config.config_groups` weight schemes onto the
 * existing native weight bundles so every backend runs them through its
 * existing FP8 / FP4 kernels:
 *
 *   - `float-quantized` FP8 E4M3 (`num_bits: 8`, `type: float`, strategy
 *     `tensor` | `channel` | `block` with `block_structure: [br, bc]`) ->
 *     2-plane WeightFormat::Fp8Block2D (F8E4M3 weights + InputVec / OutputVec /
 *     Tiled2D float scales),
 *   - `nvfp4-pack-quantized` (`num_bits: 4`, `type: float`, strategy
 *     `tensor_group`, `group_size: 16`) -> 3-4 plane WeightFormat::Fp4
 *     (`weight_packed` U8 + `weight_scale` F8E4M3 + global scale [+ input scale]).
 *
 * Quantized tensors are recognized by their payload (F8_E4M3 `.weight`,
 * `.weight_packed`) and validated against the matching config group; modules
 * matched by `ignore` (exact names or `re:` patterns, Python re.match
 * semantics) must stay plain F32 / F16 / BF16 tensors. Unsupported schemes
 * (INT4 / INT8 `pack-quantized`, asymmetric zero-points, other `num_bits`,
 * other strategies, sparse formats) fail fast with -ENOTSUP naming the group.
 *
 * Scale conventions:
 *   - FP8: `weight_scale` is already the multiplicative dequant scale
 *     (W = w_fp8 * weight_scale), identical to the Fp8Block2D plane-1 contract.
 *   - NVFP4: compressed-tensors stores `weight_global_scale` as the
 *     *quantization* scale, W = e2m1 * weight_scale / weight_global_scale,
 *     whereas the Fp4 bundle carries the multiplicative `weight_scale_2`. The
 *     loader exposes `weight_scale_2 = 1.0f / weight_global_scale` (validated
 *     finite and positive) as a tiny 16-byte-aligned store-owned F32 plane
 *     (one float, or one per expert). The packed weights and block scales
 *     stay zero-copy views of the mmap'd shards. `input_global_scale` is
 *     validated and carried verbatim as the optional input-scale plane; no
 *     kernel consumes it.
 *
 * Per-expert `experts.{e}.*` tensors are stacked into 3D expert tensors on
 * materialize_bundle(); native 3D `[E, R, K]` tensors stay zero-copy.
 */
#ifndef CINDER_ENGINE_COMPRESSED_TENSORS_SAFETENSORS_H
#define CINDER_ENGINE_COMPRESSED_TENSORS_SAFETENSORS_H

#include "formats/safetensors_hf.h"

#include <cstddef>
#include <deque>
#include <string>
#include <vector>

namespace cinder {

struct CompressedTensorsQuantConfig; /* parsed quantization_config (defined in the .cpp) */

class CompressedTensorsSafetensorsStore final : public SafetensorsRecipeStore
{
public:
	CompressedTensorsSafetensorsStore() = default;
	~CompressedTensorsSafetensorsStore() override;

protected:
	const char *store_name() const override
	{
		return "CompressedTensorsSafetensorsStore";
	}
	void on_close() override
	{
		owned_scales_.clear();
	}
	int build_canonical_recipes(std::string *err) override;

private:
	/* 16-byte unit so every owned scale block starts on a 16-byte boundary. */
	struct alignas(16) ScaleQuad {
		float v[4];
	};

	/* Store-owned reciprocal NVFP4 global-scale planes; deque keeps every block's address stable. */
	std::deque<std::vector<ScaleQuad>> owned_scales_;

	float *alloc_owned_scales(size_t n_floats);

	int build_fp8_recipe(const CompressedTensorsQuantConfig &qc, const std::string &raw_name,
	                     const std::string &stem, const std::string &canon,
	                     const SafetensorsRawTensor &rt, Recipe &rec, std::string *err);
	int build_nvfp4_recipe(const CompressedTensorsQuantConfig &qc, const std::string &raw_name,
	                       const std::string &stem, const std::string &canon,
	                       const SafetensorsRawTensor &rt, Recipe &rec, std::string *err);
	int build_plain_recipe(const std::string &raw_name, const std::string &canon,
	                       const SafetensorsRawTensor &rt, Recipe &rec, std::string *err) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_COMPRESSED_TENSORS_SAFETENSORS_H */
