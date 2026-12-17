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

#include "model_store.h"
#include "safetensors_hf.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

struct CompressedTensorsQuantConfig; /* parsed quantization_config (defined in the .cpp) */

class CompressedTensorsSafetensorsStore final : public ModelStore {
public:
	CompressedTensorsSafetensorsStore() = default;
	~CompressedTensorsSafetensorsStore() override;

	CompressedTensorsSafetensorsStore(const CompressedTensorsSafetensorsStore &) = delete;
	CompressedTensorsSafetensorsStore &operator=(const CompressedTensorsSafetensorsStore &) = delete;

	int  open(const std::string &path, std::string *err = nullptr);
	void close();

	bool   is_open() const override { return archive_.is_open(); }
	size_t file_size() const override { return archive_.file_size(); }
	size_t shard_count() const override { return archive_.shard_count(); }

	const TensorView *find_tensor(const std::string &name) const override;
	void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const override;
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override;
	int load_tokenizer(Tokenizer &tok, std::string *err = nullptr) const override;
	bool has_vision_weights() const override { return has_vision_; }
	int  parse_vision_config(VisionConfig &out, std::string *err = nullptr) const override;

	int materialize_tensor(const TensorView &tv,
			       std::vector<uint8_t> &scratch,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *err = nullptr) const override;

	int materialize_bundle(const TensorView &tv,
			       std::vector<std::vector<uint8_t>> &plane_scratch,
			       WeightBundle &out,
			       std::string *err = nullptr) const override;

	int materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
	                             std::vector<std::vector<uint8_t>> &plane_scratch,
	                             WeightBundle &out, std::string *err = nullptr) const override;
	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const override
	{
		archive_.for_each_fingerprint_source(fn);
	}

private:
	enum class TransformKind : uint8_t {
		Direct         = 0, /* zero-copy mmap view (1-plane GGML/float) */
		Fp8Block2D     = 1, /* native 2-plane FP8 (F8E4M3 weights, float scales) */
		Fp4            = 2, /* native 3-4 plane NVFP4 (U8 E2M1, F8E4M3 scales, reciprocal global scale) */
		NormAddOneF32  = 3, /* F32(x) + 1.0f for zero-centered Qwen3.5+ RMSNorm */
		NegExpF32      = 4, /* -expf(F32(x)) for linear_attn.A_log -> ssm_a */
		CastF32        = 5, /* F16/BF16 -> F32 (e.g. dt_bias, ssm_norm, conv1d) */
		StackedExperts = 6, /* per-expert experts.{e}.* stacked into 3D [in, out, E] */
	};

	struct TensorRecipe {
		TensorView                view;
		TransformKind             transform = TransformKind::Direct;
		SafetensorsRawTensor      primary;
		std::vector<TensorRecipe> expert_recipes; /* when transform == StackedExperts */
	};

	/* 16-byte unit so every owned scale block starts on a 16-byte boundary. */
	struct alignas(16) ScaleQuad {
		float v[4];
	};

	SafetensorsHfArchive                    archive_;
	std::vector<TensorRecipe>               recipes_;
	std::unordered_map<std::string, size_t> recipe_index_;
	bool                                    has_vision_ = false;
	/* Store-owned reciprocal NVFP4 global-scale planes; deque keeps every block's address stable. */
	std::deque<std::vector<ScaleQuad>>      owned_scales_;

	float *alloc_owned_scales(size_t n_floats);

	int build_canonical_recipes(std::string *err);
	int build_fp8_recipe(const CompressedTensorsQuantConfig &qc,
			     const std::string &raw_name,
			     const std::string &stem,
			     const std::string &canon,
			     const SafetensorsRawTensor &rt,
			     TensorRecipe &rec,
			     std::string *err);
	int build_nvfp4_recipe(const CompressedTensorsQuantConfig &qc,
			       const std::string &raw_name,
			       const std::string &stem,
			       const std::string &canon,
			       const SafetensorsRawTensor &rt,
			       TensorRecipe &rec,
			       std::string *err);
	int build_plain_recipe(const std::string &raw_name,
			       const std::string &canon,
			       const SafetensorsRawTensor &rt,
			       TensorRecipe &rec,
			       std::string *err) const;
	int materialize_recipe(const TensorRecipe &rec,
			       std::vector<uint8_t> &scratch,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *err) const;
	int materialize_recipe_bundle(const TensorRecipe &rec,
				      std::vector<std::vector<uint8_t>> &plane_scratch,
				      WeightBundle &out,
				      std::string *err) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_COMPRESSED_TENSORS_SAFETENSORS_H */
