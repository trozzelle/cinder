/*
 * Cinder: engine/fp8_safetensors.h
 *
 * Mmap-backed Hugging Face FP8 E4M3FN safetensors ModelStore composed on top
 * of SafetensorsHfArchive. Exposes FP8 quantized weights as native zero-copy
 * 2-plane WeightBundles (F8E4M3 weights + Tiled2D / OutputVec / InputVec
 * float scales) via materialize_bundle().
 */
#ifndef CINDER_ENGINE_FP8_SAFETENSORS_H
#define CINDER_ENGINE_FP8_SAFETENSORS_H

#include "formats/safetensors_hf.h"

#include <string>

namespace cinder {

class Fp8SafetensorsStore final : public SafetensorsRecipeStore
{
protected:
	const char *store_name() const override
	{
		return "Fp8SafetensorsStore";
	}
	int build_canonical_recipes(std::string *err) override;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_FP8_SAFETENSORS_H */
