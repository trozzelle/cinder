/*
 * Cinder: engine/awq_gptq_safetensors.h
 *
 * Mmap-backed AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel (4-bit & 8-bit,
 * symmetric & asymmetric, gptq & gptq_v2, desc_act false & true) safetensors
 * ModelStore composed on top of SafetensorsHfArchive. Exposes quantized linear
 * and MoE weights as zero-copy 2-4 plane WeightFormat::AwqGptq WeightBundles
 * via materialize_bundle().
 */
#ifndef CINDER_ENGINE_AWQ_GPTQ_SAFETENSORS_H
#define CINDER_ENGINE_AWQ_GPTQ_SAFETENSORS_H

#include "formats/safetensors_hf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

class AwqGptqSafetensorsStore final : public SafetensorsRecipeStore
{
protected:
	const char *store_name() const override
	{
		return "AwqGptqSafetensorsStore";
	}
	int build_canonical_recipes(std::string *err) override;
	int on_stacked_expert_bundle(const Recipe &stacked_rec, uint32_t expert_idx,
	                             std::vector<std::vector<uint8_t>> &scratch,
	                             WeightBundle &expert_bundle, std::string *err) const override;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_AWQ_GPTQ_SAFETENSORS_H */
