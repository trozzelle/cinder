/*
 * Cinder: engine/isq_types.h
 *
 * Pure zero-GPU load-time in-situ quantization (ISQ) option enum, struct,
 * and option parser declarations shared by EngineOptions and quant_isq.
 */
#ifndef CINDER_ENGINE_ISQ_TYPES_H
#define CINDER_ENGINE_ISQ_TYPES_H

#include <cstdint>
#include <string>
#include <string_view>

namespace cinder {

enum class IsqScheme : uint8_t {
	None  = 0, /* Pass-through (no load-time quantization) */
	Q8_0  = 1, /* WeightFormat::GgmlBlock, GgmlType::Q8_0 (block 32, 34 B/block) */
	Fp8   = 2, /* WeightFormat::Fp8Block2D, RowMajor F8E4M3 + OutputVec F32 per-row scale */
	Q4_0  = 3, /* WeightFormat::GgmlBlock, GgmlType::Q4_0 (block 32, 18 B/block) */
	Mlx8  = 4, /* WeightFormat::MlxAffine, 8-bit group-64, F16 scales/biases */
	Mlx4  = 5, /* WeightFormat::MlxAffine, 4-bit group-64, F16 scales/biases */
	Mxfp4 = 6, /* WeightFormat::Fp4, kFp4FlagMxfp4, block 32 U8 E8M0 scales */
};

struct IsqOptions {
	bool      is_auto         = false;           /* --weights auto */
	IsqScheme scheme          = IsqScheme::None; /* explicit scheme when !is_auto */
	bool      quantize_embed  = false;           /* opt-in: quantize token_embd.weight */
	bool      quantize_output = false;           /* opt-in: quantize output.weight */

	bool active() const
	{
		return is_auto || scheme != IsqScheme::None;
	}
};

/* Parse "--weights <val>" / router "weights" string (case-insensitive). */
bool        parse_isq_option(std::string_view s, IsqOptions &out);
const char *isq_scheme_name(IsqScheme scheme);
std::string isq_options_label(const IsqOptions &opts);

} /* namespace cinder */

#endif /* CINDER_ENGINE_ISQ_TYPES_H */
