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

#include "formats/safetensors_hf.h"

#include <string>

namespace cinder {

class MlxSafetensorsStore : public SafetensorsRecipeStore
{
protected:
	const char *store_name() const override
	{
		return "MlxSafetensorsStore";
	}
	void on_close() override
	{
		patch_embed_channels_last_ = false;
	}
	void on_vision_config_parsed(VisionConfig &out) const override;
	int build_canonical_recipes(std::string *err) override;

private:
	bool patch_embed_channels_last_ = false;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_MLX_SAFETENSORS_H */
