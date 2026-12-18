/*
 * Cinder Stage 2b.3a+: engine/mlx_safetensors.h
 *
 * Mmap-backed MLX Affine & dense HF safetensors ModelStore composed on top
 * of SafetensorsHfArchive. Exposes MLX Affine quantized weights as native
 * zero-copy 3-plane WeightBundles (U32 weight, F16/BF16/F32 scales,
 * F16/BF16/F32 biases) via materialize_bundle().
 */
#ifndef CINDER_ENGINE_MLX_SAFETENSORS_H
#define CINDER_ENGINE_MLX_SAFETENSORS_H

#include "model_store.h"
#include "safetensors_hf.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

class MlxSafetensorsStore : public ModelStore {
public:
	MlxSafetensorsStore() = default;
	~MlxSafetensorsStore() override;

	MlxSafetensorsStore(const MlxSafetensorsStore &) = delete;
	MlxSafetensorsStore &operator=(const MlxSafetensorsStore &) = delete;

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
		Common = 0,    /* SfCommonTransform (Direct, F32 transforms, StackedExperts) */
		MlxAffine = 1, /* native 3-plane (U32 weight, scales, biases) */
		MlxFp4 = 2,    /* native 2-plane WeightFormat::Fp4 (mxfp4 / nvfp4) */
		MlxFp8 = 3,    /* native 2-plane WeightFormat::Fp8Block2D (mxfp8 E8M0) */
	};

	struct TensorRecipe {
		TensorView                view;
		TransformKind transform = TransformKind::Common;
		SfCommonTransform common = SfCommonTransform::Direct;
		SafetensorsTensorEntry primary;
		SafetensorsTensorEntry scales;
		SafetensorsTensorEntry biases;
		uint32_t                  bits       = 0u;
		uint32_t                  group_size = 0u;
		std::vector<TensorRecipe> expert_recipes; /* when Common + StackedExperts */
	};

	SafetensorsHfArchive                    archive_;
	std::vector<TensorRecipe>               recipes_;
	std::unordered_map<std::string, size_t> recipe_index_;
	bool                                    has_vision_ = false;
	bool                                    patch_embed_channels_last_ = false;

	int build_canonical_recipes(std::string *err);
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

#endif /* CINDER_ENGINE_MLX_SAFETENSORS_H */
