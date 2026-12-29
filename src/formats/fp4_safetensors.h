/*
 * Cinder: engine/fp4_safetensors.h
 *
 * Mmap-backed ModelOpt/Hugging Face NVFP4 (block-16 F8E4M3 + F32 scales) and
 * OCP MXFP4 (block-32 U8 E8M0) safetensors ModelStore composed on top of
 * SafetensorsHfArchive. Exposes FP4 quantized weights as native zero-copy
 * 2-4 plane WeightFormat::Fp4 WeightBundles via materialize_bundle().
 */
#ifndef CINDER_ENGINE_FP4_SAFETENSORS_H
#define CINDER_ENGINE_FP4_SAFETENSORS_H

#include "formats/safetensors_hf.h"

#include <string>

namespace cinder {

class Fp4SafetensorsStore final : public SafetensorsRecipeStore
{
protected:
	const char *store_name() const override
	{
		return "Fp4SafetensorsStore";
	}
	int build_canonical_recipes(std::string *err) override;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_FP4_SAFETENSORS_H */
