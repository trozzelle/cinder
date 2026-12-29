/*
 * Cinder: engine/exl3_safetensors.h
 *
 * Mmap-backed native ExLlamaV3 (EXL3) safetensors ModelStore composed on top
 * of SafetensorsHfArchive. Exposes trellis-quantized weights as native
 * 3-plane WeightFormat::Exl3 WeightBundles (I16 trellis OpaqueBlob + suh
 * InputVec + svh OutputVec/Tiled2D float Hadamard sign/scale vectors) via
 * materialize_bundle(). Modern checkpoints are zero-copy; legacy bit-packed
 * su/sv sign vectors and per-expert 2D groups are repacked into plane scratch.
 */
#ifndef CINDER_ENGINE_EXL3_SAFETENSORS_H
#define CINDER_ENGINE_EXL3_SAFETENSORS_H

#include "quant/quant_exl3.h"
#include "formats/safetensors_hf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder {

class Exl3SafetensorsStore final : public SafetensorsRecipeStore
{
public:
	Exl3SafetensorsStore() = default;
	~Exl3SafetensorsStore() override;

protected:
	const char *store_name() const override
	{
		return "Exl3SafetensorsStore";
	}
	void on_close() override
	{
		exl3_recipes_.clear();
	}
	int build_canonical_recipes(std::string *err) override;
	int materialize_custom_bundle(const Recipe &rec,
	                              std::vector<std::vector<uint8_t>> &plane_scratch,
	                              WeightBundle &out, std::string *err) const override;
	int materialize_custom_expert_slice(const Recipe &rec, uint32_t expert_id,
	                                    std::vector<std::vector<uint8_t>> &plane_scratch,
	                                    WeightBundle &out, std::string *err) const override;

private:
	/* Validated geometry of one EXL3 stem (one trellis tensor + its vectors). */
	struct Exl3Info {
		uint32_t     K            = 0u;
		uint32_t     R            = 0u; /* logical output rows (<= N_pad) */
		uint32_t     N_pad        = 0u;
		uint32_t     halves       = 0u;
		uint32_t     E            = 1u; /* 4D pre-stacked experts; 1 otherwise */
		bool         stacked      = false;
		bool         suh_legacy   = false; /* bit-packed I16 su -> F16 +-1 */
		bool         svh_legacy   = false; /* bit-packed I16 sv -> F16 +-1 */
		bool         suh_shared   = false; /* [K] vector shared across E experts */
		Exl3Codebook codebook     = Exl3Codebook::Inst3;
		PlaneDtype   suh_dtype    = PlaneDtype::Unknown; /* bundle plane dtype */
		PlaneDtype   svh_dtype    = PlaneDtype::Unknown;
	};

	struct Exl3Source {
		Exl3Info             info;
		SafetensorsRawTensor trellis;
		SafetensorsRawTensor suh; /* suh or legacy su */
		SafetensorsRawTensor svh; /* svh or legacy sv */
	};

	struct Exl3CustomRecipe {
		bool is_experts = false;
		Exl3Source matrix;
		std::vector<Exl3Source> experts;
	};

	std::vector<Exl3CustomRecipe> exl3_recipes_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_EXL3_SAFETENSORS_H */
