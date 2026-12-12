/*
 * Cinder: engine/hip_quant_ops.cpp
 *
 * Built-in HIP quantization format handlers (WeightFormat::GgmlBlock,
 * native zero-copy 3-plane WeightFormat::MlxAffine, and native zero-copy
 * 2-plane WeightFormat::Fp8Block2D) and HipQuantRegistry, which also owns
 * WeightFormat::Exl3 (hip_quant_exl3.cpp), WeightFormat::Fp4
 * (hip_quant_fp4.cpp), and WeightFormat::Fitq (hip_quant_fitq.cpp).
 */

#include "hip_quant_ops.h"

#include "hip_quant_exl3.h"
#include "hip_quant_fitq.h"
#include "hip_quant_fp4.h"
#include "quant_format.h"

#include <cerrno>
#include <cstdint>
#include <limits>

namespace cinder {
namespace {

/* -------------------------------------------------------------------------- */
/* Matrix-core routing shared by every format handler                         */
/* -------------------------------------------------------------------------- */

/* Output tile edge of every *_wmma kernel (WMMA_BM / WMMA_BN in hip_wmma.hip). */
constexpr uint32_t kWmmaTile        = 64u;
constexpr uint32_t kGgmlWmmaTypes   = 17u;
constexpr uint32_t kMlxWmmaVariants = kMlxAffineBitVariants;

enum class MatmulRoute { Scalar, Wmma, Unsupported };

/*
 * Decode-shaped batches (n_tokens < kWmmaMinTokens) and an explicit Scalar request keep the
 * existing GEMV / scalar kernels; Mpp (Metal 4 only) is unsupported on HIP; Auto and Wmma
 * use the RDNA 4 matrix cores.
 */
MatmulRoute route_matmul(const HipQuantLaunchCtx &lc, uint32_t n_tokens)
{
	if (n_tokens < kWmmaMinTokens || lc.matmul_path == MatmulPath::Scalar)
		return MatmulRoute::Scalar;
	if (lc.matmul_path == MatmulPath::Mpp)
		return MatmulRoute::Unsupported;
	return MatmulRoute::Wmma;
}

/* Token-grouped MoE kernels exist only on the matrix-core path. */
bool grouped_moe_path_ok(const HipQuantLaunchCtx &lc)
{
	return lc.matmul_path == MatmulPath::Auto || lc.matmul_path == MatmulPath::Wmma;
}

unsigned int wmma_tiles(uint32_t n)
{
	return (n + kWmmaTile - 1u) / kWmmaTile;
}

/* -------------------------------------------------------------------------- */
/* Built-in HIP handler 1: WeightFormat::GgmlBlock (1-plane GGML blocks)      */
/* -------------------------------------------------------------------------- */

struct GgmlHipState {
	hipFunction_t fn_embed         = nullptr;
	hipFunction_t fn_matmul_f32    = nullptr;
	hipFunction_t fn_matmul_f16    = nullptr;
	hipFunction_t fn_matmul_bf16   = nullptr;
	hipFunction_t fn_matmul_q4_0   = nullptr;
	hipFunction_t fn_matmul_q5_0   = nullptr;
	hipFunction_t fn_matmul_q5_1   = nullptr;
	hipFunction_t fn_matmul_q8_0   = nullptr;
	hipFunction_t fn_matmul_q4_k   = nullptr;
	hipFunction_t fn_matmul_q5_k   = nullptr;
	hipFunction_t fn_matmul_q6_k   = nullptr;
	hipFunction_t fn_matmul_iq4_nl = nullptr;
	hipFunction_t fn_matmul_nvfp4  = nullptr;
	hipFunction_t fn_matmul_q2_k    = nullptr;
	hipFunction_t fn_matmul_q3_k    = nullptr;
	hipFunction_t fn_matmul_iq3_xxs = nullptr;
	hipFunction_t fn_matmul_iq3_s   = nullptr;
	hipFunction_t fn_matmul_iq4_xs  = nullptr;

	hipFunction_t fn_moe_gu_f32     = nullptr;
	hipFunction_t fn_moe_gu_f16     = nullptr;
	hipFunction_t fn_moe_gu_bf16    = nullptr;
	hipFunction_t fn_moe_gu_q4_0    = nullptr;
	hipFunction_t fn_moe_gu_q5_0    = nullptr;
	hipFunction_t fn_moe_gu_q5_1    = nullptr;
	hipFunction_t fn_moe_gu_q8_0    = nullptr;
	hipFunction_t fn_moe_gu_q4_k    = nullptr;
	hipFunction_t fn_moe_gu_q5_k    = nullptr;
	hipFunction_t fn_moe_gu_q6_k    = nullptr;
	hipFunction_t fn_moe_gu_iq4_nl  = nullptr;
	hipFunction_t fn_moe_gu_nvfp4   = nullptr;
	hipFunction_t fn_moe_gu_q2_k    = nullptr;
	hipFunction_t fn_moe_gu_q3_k    = nullptr;
	hipFunction_t fn_moe_gu_iq3_xxs = nullptr;
	hipFunction_t fn_moe_gu_iq3_s   = nullptr;
	hipFunction_t fn_moe_gu_iq4_xs  = nullptr;
	hipFunction_t fn_moe_gu_generic = nullptr;

	hipFunction_t fn_moe_dn_f32    = nullptr;
	hipFunction_t fn_moe_dn_f16    = nullptr;
	hipFunction_t fn_moe_dn_bf16   = nullptr;
	hipFunction_t fn_moe_dn_q4_0   = nullptr;
	hipFunction_t fn_moe_dn_q5_0   = nullptr;
	hipFunction_t fn_moe_dn_q5_1   = nullptr;
	hipFunction_t fn_moe_dn_q8_0   = nullptr;
	hipFunction_t fn_moe_dn_q4_k   = nullptr;
	hipFunction_t fn_moe_dn_q5_k   = nullptr;
	hipFunction_t fn_moe_dn_q6_k   = nullptr;
	hipFunction_t fn_moe_dn_iq4_nl = nullptr;
	hipFunction_t fn_moe_dn_nvfp4  = nullptr;
	hipFunction_t fn_moe_dn_q2_k    = nullptr;
	hipFunction_t fn_moe_dn_q3_k    = nullptr;
	hipFunction_t fn_moe_dn_iq3_xxs = nullptr;
	hipFunction_t fn_moe_dn_iq3_s   = nullptr;
	hipFunction_t fn_moe_dn_iq4_xs  = nullptr;

	/* Matrix-core (WMMA) kernels indexed by ggml_type_index() */
	hipFunction_t fn_matmul_wmma[kGgmlWmmaTypes] = {};
	hipFunction_t fn_moe_gu_wmma[kGgmlWmmaTypes] = {};
	hipFunction_t fn_moe_dn_wmma[kGgmlWmmaTypes] = {};

	/* SiTU gate+up (Inkling 2) kernels indexed by ggml_type_index() */
	hipFunction_t fn_moe_gu_situ[kGgmlWmmaTypes]      = {};
	hipFunction_t fn_moe_gu_situ_wmma[kGgmlWmmaTypes] = {};
	/* Narrow-R multi-warp FP16/BF16 decode + fused dense gate+up+SwiGLU decode */
	hipFunction_t fn_matmul_f16_narrow   = nullptr;
	hipFunction_t fn_matmul_bf16_narrow  = nullptr;
	hipFunction_t fn_gate_up_f32         = nullptr;
	hipFunction_t fn_gate_up_f16         = nullptr;
	hipFunction_t fn_gate_up_bf16        = nullptr;
	hipFunction_t fn_gate_up_q4_0        = nullptr;
	hipFunction_t fn_gate_up_q8_0        = nullptr;
	hipFunction_t fn_gate_up_q4_k        = nullptr;
	hipFunction_t fn_gate_up_q6_k        = nullptr;
	hipFunction_t fn_matmul_blocks       = nullptr;
};

bool ggml_type_is_pure(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:
	case GgmlType::F16:
	case GgmlType::BF16:
	case GgmlType::Q4_0:
	case GgmlType::Q5_0:
	case GgmlType::Q5_1:
	case GgmlType::Q8_0:
	case GgmlType::Q4_K:
	case GgmlType::Q5_K:
	case GgmlType::Q6_K:
	case GgmlType::IQ4_NL:
	case GgmlType::NVFP4:
	case GgmlType::Q2_K:
	case GgmlType::Q3_K:
	case GgmlType::IQ3_XXS:
	case GgmlType::IQ3_S:
	case GgmlType::IQ4_XS:
		return true;
	default:
		return false;
	}
}

hipFunction_t ggml_matmul_fn(const GgmlHipState &st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st.fn_matmul_f32;
	case GgmlType::F16:    return st.fn_matmul_f16;
	case GgmlType::BF16:   return st.fn_matmul_bf16;
	case GgmlType::Q4_0:   return st.fn_matmul_q4_0;
	case GgmlType::Q5_0:   return st.fn_matmul_q5_0;
	case GgmlType::Q5_1:   return st.fn_matmul_q5_1;
	case GgmlType::Q8_0:   return st.fn_matmul_q8_0;
	case GgmlType::Q4_K:   return st.fn_matmul_q4_k;
	case GgmlType::Q5_K:   return st.fn_matmul_q5_k;
	case GgmlType::Q6_K:   return st.fn_matmul_q6_k;
	case GgmlType::IQ4_NL: return st.fn_matmul_iq4_nl;
	case GgmlType::NVFP4:  return st.fn_matmul_nvfp4;
	case GgmlType::Q2_K:    return st.fn_matmul_q2_k;
	case GgmlType::Q3_K:    return st.fn_matmul_q3_k;
	case GgmlType::IQ3_XXS: return st.fn_matmul_iq3_xxs;
	case GgmlType::IQ3_S:   return st.fn_matmul_iq3_s;
	case GgmlType::IQ4_XS:  return st.fn_matmul_iq4_xs;
	default:               return nullptr;
	}
}

hipFunction_t ggml_moe_gu_fn(const GgmlHipState &st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st.fn_moe_gu_f32;
	case GgmlType::F16:    return st.fn_moe_gu_f16;
	case GgmlType::BF16:   return st.fn_moe_gu_bf16;
	case GgmlType::Q4_0:   return st.fn_moe_gu_q4_0;
	case GgmlType::Q5_0:   return st.fn_moe_gu_q5_0;
	case GgmlType::Q5_1:   return st.fn_moe_gu_q5_1;
	case GgmlType::Q8_0:   return st.fn_moe_gu_q8_0;
	case GgmlType::Q4_K:   return st.fn_moe_gu_q4_k;
	case GgmlType::Q5_K:   return st.fn_moe_gu_q5_k;
	case GgmlType::Q6_K:   return st.fn_moe_gu_q6_k;
	case GgmlType::IQ4_NL: return st.fn_moe_gu_iq4_nl;
	case GgmlType::NVFP4:  return st.fn_moe_gu_nvfp4;
	case GgmlType::Q2_K:    return st.fn_moe_gu_q2_k;
	case GgmlType::Q3_K:    return st.fn_moe_gu_q3_k;
	case GgmlType::IQ3_XXS: return st.fn_moe_gu_iq3_xxs;
	case GgmlType::IQ3_S:   return st.fn_moe_gu_iq3_s;
	case GgmlType::IQ4_XS:  return st.fn_moe_gu_iq4_xs;
	default:               return nullptr;
	}
}

hipFunction_t ggml_moe_dn_fn(const GgmlHipState &st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return st.fn_moe_dn_f32;
	case GgmlType::F16:    return st.fn_moe_dn_f16;
	case GgmlType::BF16:   return st.fn_moe_dn_bf16;
	case GgmlType::Q4_0:   return st.fn_moe_dn_q4_0;
	case GgmlType::Q5_0:   return st.fn_moe_dn_q5_0;
	case GgmlType::Q5_1:   return st.fn_moe_dn_q5_1;
	case GgmlType::Q8_0:   return st.fn_moe_dn_q8_0;
	case GgmlType::Q4_K:   return st.fn_moe_dn_q4_k;
	case GgmlType::Q5_K:   return st.fn_moe_dn_q5_k;
	case GgmlType::Q6_K:   return st.fn_moe_dn_q6_k;
	case GgmlType::IQ4_NL: return st.fn_moe_dn_iq4_nl;
	case GgmlType::NVFP4:  return st.fn_moe_dn_nvfp4;
	case GgmlType::Q2_K:    return st.fn_moe_dn_q2_k;
	case GgmlType::Q3_K:    return st.fn_moe_dn_q3_k;
	case GgmlType::IQ3_XXS: return st.fn_moe_dn_iq3_xxs;
	case GgmlType::IQ3_S:   return st.fn_moe_dn_iq3_s;
	case GgmlType::IQ4_XS:  return st.fn_moe_dn_iq4_xs;
	default:               return nullptr;
	}
}

/* Compact index of the 17 pure GGML types in the *_wmma kernel tables (-1 otherwise). */
int ggml_type_index(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return 0;
	case GgmlType::F16:    return 1;
	case GgmlType::BF16:   return 2;
	case GgmlType::Q4_0:   return 3;
	case GgmlType::Q5_0:   return 4;
	case GgmlType::Q5_1:   return 5;
	case GgmlType::Q8_0:   return 6;
	case GgmlType::Q4_K:   return 7;
	case GgmlType::Q5_K:   return 8;
	case GgmlType::Q6_K:   return 9;
	case GgmlType::IQ4_NL: return 10;
	case GgmlType::NVFP4:  return 11;
	case GgmlType::Q2_K:    return 12;
	case GgmlType::Q3_K:    return 13;
	case GgmlType::IQ3_XXS: return 14;
	case GgmlType::IQ3_S:   return 15;
	case GgmlType::IQ4_XS:  return 16;
	default:               return -1;
	}
}

struct GgmlWmmaNames {
	const char *matmul;
	const char *moe_gu;
	const char *moe_dn;
};

const GgmlWmmaNames kGgmlWmmaNames[kGgmlWmmaTypes] = {
	{"matmul_f32_wmma",    "moe_grouped_gate_up_swiglu_f32_wmma",    "moe_grouped_down_f32_wmma"},
	{"matmul_f16_wmma",    "moe_grouped_gate_up_swiglu_f16_wmma",    "moe_grouped_down_f16_wmma"},
	{"matmul_bf16_wmma",   "moe_grouped_gate_up_swiglu_bf16_wmma",   "moe_grouped_down_bf16_wmma"},
	{"matmul_q4_0_wmma",   "moe_grouped_gate_up_swiglu_q4_0_wmma",   "moe_grouped_down_q4_0_wmma"},
	{"matmul_q5_0_wmma",   "moe_grouped_gate_up_swiglu_q5_0_wmma",   "moe_grouped_down_q5_0_wmma"},
	{"matmul_q5_1_wmma",   "moe_grouped_gate_up_swiglu_q5_1_wmma",   "moe_grouped_down_q5_1_wmma"},
	{"matmul_q8_0_wmma",   "moe_grouped_gate_up_swiglu_q8_0_wmma",   "moe_grouped_down_q8_0_wmma"},
	{"matmul_q4_k_wmma",   "moe_grouped_gate_up_swiglu_q4_k_wmma",   "moe_grouped_down_q4_k_wmma"},
	{"matmul_q5_k_wmma",   "moe_grouped_gate_up_swiglu_q5_k_wmma",   "moe_grouped_down_q5_k_wmma"},
	{"matmul_q6_k_wmma",   "moe_grouped_gate_up_swiglu_q6_k_wmma",   "moe_grouped_down_q6_k_wmma"},
	{"matmul_iq4_nl_wmma", "moe_grouped_gate_up_swiglu_iq4_nl_wmma", "moe_grouped_down_iq4_nl_wmma"},
	{"matmul_nvfp4_wmma",  "moe_grouped_gate_up_swiglu_nvfp4_wmma",  "moe_grouped_down_nvfp4_wmma"},
	{"matmul_q2_k_wmma",    "moe_grouped_gate_up_swiglu_q2_k_wmma",    "moe_grouped_down_q2_k_wmma"},
	{"matmul_q3_k_wmma",    "moe_grouped_gate_up_swiglu_q3_k_wmma",    "moe_grouped_down_q3_k_wmma"},
	{"matmul_iq3_xxs_wmma", "moe_grouped_gate_up_swiglu_iq3_xxs_wmma", "moe_grouped_down_iq3_xxs_wmma"},
	{"matmul_iq3_s_wmma",   "moe_grouped_gate_up_swiglu_iq3_s_wmma",   "moe_grouped_down_iq3_s_wmma"},
	{"matmul_iq4_xs_wmma",  "moe_grouped_gate_up_swiglu_iq4_xs_wmma",  "moe_grouped_down_iq4_xs_wmma"},
};

const char *const kGgmlSituNames[kGgmlWmmaTypes] = {
	"moe_gate_up_situ_f32",  "moe_gate_up_situ_f16",  "moe_gate_up_situ_bf16",  "moe_gate_up_situ_q4_0",
	"moe_gate_up_situ_q5_0", "moe_gate_up_situ_q5_1", "moe_gate_up_situ_q8_0",  "moe_gate_up_situ_q4_k",
	"moe_gate_up_situ_q5_k", "moe_gate_up_situ_q6_k", "moe_gate_up_situ_iq4_nl", "moe_gate_up_situ_nvfp4",
	"moe_gate_up_situ_q2_k", "moe_gate_up_situ_q3_k", "moe_gate_up_situ_iq3_xxs", "moe_gate_up_situ_iq3_s",
	"moe_gate_up_situ_iq4_xs",
};

const char *const kGgmlSituWmmaNames[kGgmlWmmaTypes] = {
	"moe_grouped_gate_up_situ_f32_wmma",    "moe_grouped_gate_up_situ_f16_wmma",
	"moe_grouped_gate_up_situ_bf16_wmma",   "moe_grouped_gate_up_situ_q4_0_wmma",
	"moe_grouped_gate_up_situ_q5_0_wmma",   "moe_grouped_gate_up_situ_q5_1_wmma",
	"moe_grouped_gate_up_situ_q8_0_wmma",   "moe_grouped_gate_up_situ_q4_k_wmma",
	"moe_grouped_gate_up_situ_q5_k_wmma",   "moe_grouped_gate_up_situ_q6_k_wmma",
	"moe_grouped_gate_up_situ_iq4_nl_wmma", "moe_grouped_gate_up_situ_nvfp4_wmma",
	"moe_grouped_gate_up_situ_q2_k_wmma",    "moe_grouped_gate_up_situ_q3_k_wmma",
	"moe_grouped_gate_up_situ_iq3_xxs_wmma", "moe_grouped_gate_up_situ_iq3_s_wmma",
	"moe_grouped_gate_up_situ_iq4_xs_wmma",
};

int ggml_load_functions(void *state, void *loader_ctx, HipQuantGetFn get_fn,
			const HipQuantDeviceOps * /*dev_ops*/)
{
	auto &st = *static_cast<GgmlHipState *>(state);
	struct Spec {
		const char *name;
		hipFunction_t GgmlHipState::*slot;
	};
	static const Spec kSpecs[] = {
		{"embed_lookup",                     &GgmlHipState::fn_embed},
		{"matmul_f32",                       &GgmlHipState::fn_matmul_f32},
		{"matmul_f16",                       &GgmlHipState::fn_matmul_f16},
		{"matmul_bf16",                      &GgmlHipState::fn_matmul_bf16},
		{"matmul_q4_0",                      &GgmlHipState::fn_matmul_q4_0},
		{"matmul_q5_0",                      &GgmlHipState::fn_matmul_q5_0},
		{"matmul_q5_1",                      &GgmlHipState::fn_matmul_q5_1},
		{"matmul_q8_0",                      &GgmlHipState::fn_matmul_q8_0},
		{"matmul_q4_k",                      &GgmlHipState::fn_matmul_q4_k},
		{"matmul_q5_k",                      &GgmlHipState::fn_matmul_q5_k},
		{"matmul_q6_k",                      &GgmlHipState::fn_matmul_q6_k},
		{"matmul_iq4_nl",                    &GgmlHipState::fn_matmul_iq4_nl},
		{"matmul_nvfp4",                     &GgmlHipState::fn_matmul_nvfp4},
		{"matmul_q2_k",                      &GgmlHipState::fn_matmul_q2_k},
		{"matmul_q3_k",                      &GgmlHipState::fn_matmul_q3_k},
		{"matmul_iq3_xxs",                   &GgmlHipState::fn_matmul_iq3_xxs},
		{"matmul_iq3_s",                     &GgmlHipState::fn_matmul_iq3_s},
		{"matmul_iq4_xs",                    &GgmlHipState::fn_matmul_iq4_xs},
		{"moe_gate_up_swiglu_f32",           &GgmlHipState::fn_moe_gu_f32},
		{"moe_gate_up_swiglu_f16",           &GgmlHipState::fn_moe_gu_f16},
		{"moe_gate_up_swiglu_bf16",          &GgmlHipState::fn_moe_gu_bf16},
		{"moe_gate_up_swiglu_q4_0",          &GgmlHipState::fn_moe_gu_q4_0},
		{"moe_gate_up_swiglu_q5_0",          &GgmlHipState::fn_moe_gu_q5_0},
		{"moe_gate_up_swiglu_q5_1",          &GgmlHipState::fn_moe_gu_q5_1},
		{"moe_gate_up_swiglu_q8_0",          &GgmlHipState::fn_moe_gu_q8_0},
		{"moe_gate_up_swiglu_q4_k",          &GgmlHipState::fn_moe_gu_q4_k},
		{"moe_gate_up_swiglu_q5_k",          &GgmlHipState::fn_moe_gu_q5_k},
		{"moe_gate_up_swiglu_q6_k",          &GgmlHipState::fn_moe_gu_q6_k},
		{"moe_gate_up_swiglu_iq4_nl",        &GgmlHipState::fn_moe_gu_iq4_nl},
		{"moe_gate_up_swiglu_nvfp4",         &GgmlHipState::fn_moe_gu_nvfp4},
		{"moe_gate_up_swiglu_q2_k",          &GgmlHipState::fn_moe_gu_q2_k},
		{"moe_gate_up_swiglu_q3_k",          &GgmlHipState::fn_moe_gu_q3_k},
		{"moe_gate_up_swiglu_iq3_xxs",       &GgmlHipState::fn_moe_gu_iq3_xxs},
		{"moe_gate_up_swiglu_iq3_s",         &GgmlHipState::fn_moe_gu_iq3_s},
		{"moe_gate_up_swiglu_iq4_xs",        &GgmlHipState::fn_moe_gu_iq4_xs},
		{"moe_gate_up_swiglu_generic",       &GgmlHipState::fn_moe_gu_generic},
		{"moe_down_weighted_reduce_f32",     &GgmlHipState::fn_moe_dn_f32},
		{"moe_down_weighted_reduce_f16",     &GgmlHipState::fn_moe_dn_f16},
		{"moe_down_weighted_reduce_bf16",    &GgmlHipState::fn_moe_dn_bf16},
		{"moe_down_weighted_reduce_q4_0",    &GgmlHipState::fn_moe_dn_q4_0},
		{"moe_down_weighted_reduce_q5_0",    &GgmlHipState::fn_moe_dn_q5_0},
		{"moe_down_weighted_reduce_q5_1",    &GgmlHipState::fn_moe_dn_q5_1},
		{"moe_down_weighted_reduce_q8_0",    &GgmlHipState::fn_moe_dn_q8_0},
		{"moe_down_weighted_reduce_q4_k",    &GgmlHipState::fn_moe_dn_q4_k},
		{"moe_down_weighted_reduce_q5_k",    &GgmlHipState::fn_moe_dn_q5_k},
		{"moe_down_weighted_reduce_q6_k",    &GgmlHipState::fn_moe_dn_q6_k},
		{"moe_down_weighted_reduce_iq4_nl",  &GgmlHipState::fn_moe_dn_iq4_nl},
		{"moe_down_weighted_reduce_nvfp4",   &GgmlHipState::fn_moe_dn_nvfp4},
		{"moe_down_weighted_reduce_q2_k",    &GgmlHipState::fn_moe_dn_q2_k},
		{"moe_down_weighted_reduce_q3_k",    &GgmlHipState::fn_moe_dn_q3_k},
		{"moe_down_weighted_reduce_iq3_xxs", &GgmlHipState::fn_moe_dn_iq3_xxs},
		{"moe_down_weighted_reduce_iq3_s",   &GgmlHipState::fn_moe_dn_iq3_s},
		{"moe_down_weighted_reduce_iq4_xs",  &GgmlHipState::fn_moe_dn_iq4_xs},
	};
	for (const auto &sp : kSpecs) {
		int rc = get_fn(loader_ctx, sp.name, st.*(sp.slot));
		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		int rc = get_fn(loader_ctx, kGgmlWmmaNames[i].matmul, st.fn_matmul_wmma[i]);
		if (rc == 0)
			rc = get_fn(loader_ctx, kGgmlWmmaNames[i].moe_gu, st.fn_moe_gu_wmma[i]);
		if (rc == 0)
			rc = get_fn(loader_ctx, kGgmlWmmaNames[i].moe_dn, st.fn_moe_dn_wmma[i]);
		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		int rc = get_fn(loader_ctx, kGgmlSituNames[i], st.fn_moe_gu_situ[i]);
		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kGgmlWmmaTypes; i++) {
		int rc = get_fn(loader_ctx, kGgmlSituWmmaNames[i], st.fn_moe_gu_situ_wmma[i]);
		if (rc != 0)
			return rc;
	}
	static const Spec kDecodeOptSpecs[] = {
		{"matmul_f16_narrow",          &GgmlHipState::fn_matmul_f16_narrow},
		{"matmul_bf16_narrow",         &GgmlHipState::fn_matmul_bf16_narrow},
		{"matmul_gate_up_swiglu_f32",  &GgmlHipState::fn_gate_up_f32},
		{"matmul_gate_up_swiglu_f16",  &GgmlHipState::fn_gate_up_f16},
		{"matmul_gate_up_swiglu_bf16", &GgmlHipState::fn_gate_up_bf16},
		{"matmul_gate_up_swiglu_q4_0", &GgmlHipState::fn_gate_up_q4_0},
		{"matmul_gate_up_swiglu_q8_0", &GgmlHipState::fn_gate_up_q8_0},
		{"matmul_gate_up_swiglu_q4_k", &GgmlHipState::fn_gate_up_q4_k},
		{"matmul_gate_up_swiglu_q6_k", &GgmlHipState::fn_gate_up_q6_k},
		{"matmul_ggml_blocks",         &GgmlHipState::fn_matmul_blocks},
	};
	for (const auto &sp : kDecodeOptSpecs) {
		int rc = get_fn(loader_ctx, sp.name, st.*(sp.slot));
		if (rc != 0)
			return rc;
	}
	return 0;
}

void ggml_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<GgmlHipState *>(state) = GgmlHipState{};
}

int ggml_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.n_planes != 1u || K == 0u || R == 0u ||
	    wb.planes[0].layout != PlaneLayout::RowMajor ||
	    wb.planes[0].tile_row_phase != 0u)
		return -EINVAL;
	if (!ggml_type_is_pure(wb.ggml_type))
		return -ENOTSUP;
	const size_t min_rb = ggml_row_nbytes(wb.ggml_type, K);
	if (min_rb == 0u || wb.planes[0].row_bytes < min_rb)
		return -EINVAL;
	if (is_expert) {
		uint64_t min_str = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
					   static_cast<uint64_t>(wb.planes[0].row_bytes),
					   &min_str))
			return -EINVAL;
		if (wb.planes[0].expert_stride != 0u && wb.planes[0].expert_stride < min_str)
			return -EINVAL;
	}
	return 0;
}

int ggml_launch_embed(const void *state,
		      const HipQuantLaunchCtx &lc,
		      const HipWeight &emb,
		      void *token_ids_buf,
		      void *out_ptr,
		      uint32_t n_tokens,
		      uint32_t d_model,
		      int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!st.fn_embed || emb.n_planes != 1u ||
	    emb.plane_layouts[0] != PlaneLayout::RowMajor ||
	    emb.tile_row_phase[0] != 0u ||
	    !emb.valid() || !ggml_type_is_pure(emb.type))
		return -EINVAL;

	void    *emb_w     = emb.bufs[0];
	void    *tok_ptr   = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	uint32_t row_bytes = emb.row_bytes[0];
	uint32_t gtype     = static_cast<uint32_t>(emb.type);
	void *params[] = {
		&emb_w, &tok_ptr, &out_ptr,
		&n_tokens, &d_model, &row_bytes, &gtype, &single_tok_id
	};
	return lc.launch_kernel(lc.ctx, st.fn_embed, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
}

int ggml_launch_matmul(const void *state,
		       const HipQuantLaunchCtx &lc,
		       void *x,
		       uint32_t n_tokens,
		       const HipWeight &w,
		       void *bias,
		       void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (w.n_planes != 1u || w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.tile_row_phase[0] != 0u || !w.valid())
		return -EINVAL;
	const MatmulRoute route = route_matmul(lc, n_tokens);
	if (route == MatmulRoute::Unsupported)
		return -ENOTSUP;
	/* F32 weights keep the exact FP32 scalar kernel (e.g. the MoE router): the matrix cores run f16. */
	const bool    use_wmma = (route == MatmulRoute::Wmma) && (w.type != GgmlType::F32);
	const int     ti       = ggml_type_index(w.type);
	hipFunction_t fn       = use_wmma ? ((ti >= 0) ? st.fn_matmul_wmma[ti] : nullptr)
					  : ggml_matmul_fn(st, w.type);
	if (!fn)
		return -EINVAL;

	void    *w_buf     = w.bufs[0];
	void    *bias_p    = bias ? bias : lc.dummy_buf;
	uint32_t K         = w.K;
	uint32_t R         = w.R;
	uint32_t row_bytes = w.row_bytes[0];
	uint32_t has_bias  = bias ? 1u : 0u;
	void *params[] = {
		&x, &w_buf, &bias_p, &y,
		&n_tokens, &K, &R, &row_bytes, &has_bias
	};
	if (use_wmma)
		return lc.launch_kernel(lc.ctx, fn, wmma_tiles(w.R), wmma_tiles(n_tokens), 1u,
					128u, 1u, 1u, 0u, params);
	if (n_tokens == 1u && w.R <= 512u && w.K >= 512u && (w.K & 7u) == 0u) {
		hipFunction_t fn_narrow = (w.type == GgmlType::BF16) ? st.fn_matmul_bf16_narrow
					: (w.type == GgmlType::F16)  ? st.fn_matmul_f16_narrow
								     : nullptr;
		if (fn_narrow)
			return lc.launch_kernel(lc.ctx, fn_narrow, w.R, 1u, 1u, 128u, 1u, 1u, 0u, params);
	}
	const unsigned int row_blocks = (w.R + 3u) / 4u;
	const unsigned int tok_blocks = (n_tokens + 7u) / 8u;
	return lc.launch_kernel(lc.ctx, fn, row_blocks, tok_blocks, 1u, 128u, 1u, 1u, 0u, params);
}

hipFunction_t ggml_gate_up_fn(const GgmlHipState &st, GgmlType t)
{
	switch (t) {
	case GgmlType::F32:  return st.fn_gate_up_f32;
	case GgmlType::F16:  return st.fn_gate_up_f16;
	case GgmlType::BF16: return st.fn_gate_up_bf16;
	case GgmlType::Q4_0: return st.fn_gate_up_q4_0;
	case GgmlType::Q8_0: return st.fn_gate_up_q8_0;
	case GgmlType::Q4_K: return st.fn_gate_up_q4_k;
	case GgmlType::Q6_K: return st.fn_gate_up_q6_k;
	default:             return nullptr;
	}
}

int ggml_launch_gate_up_swiglu(const void *state,
			       const HipQuantLaunchCtx &lc,
			       void *x,
			       uint32_t n_tokens,
			       const HipWeight &gate,
			       const HipWeight &up,
			       void *out)
{
	if (n_tokens == 0u || gate.R == 0u || gate.K == 0u)
		return 0;
	if (!x || !out)
		return -EINVAL;
	if (gate.K != up.K || gate.R != up.R)
		return -EINVAL;
	if (gate.n_planes != 1u || up.n_planes != 1u ||
	    gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    up.plane_layouts[0] != PlaneLayout::RowMajor ||
	    gate.tile_row_phase[0] != 0u || up.tile_row_phase[0] != 0u ||
	    !gate.valid() || !up.valid())
		return -EINVAL;
	if (route_matmul(lc, n_tokens) != MatmulRoute::Scalar)
		return -ENOTSUP;
	if (gate.type != up.type)
		return -ENOTSUP;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	hipFunction_t fn = ggml_gate_up_fn(st, gate.type);
	if (!fn)
		return -ENOTSUP;

	void    *g_buf = gate.bufs[0];
	void    *u_buf = up.bufs[0];
	uint32_t K     = gate.K;
	uint32_t R     = gate.R;
	uint32_t g_rb  = gate.row_bytes[0];
	uint32_t u_rb  = up.row_bytes[0];
	void *params[] = { &x, &g_buf, &u_buf, &out, &n_tokens, &K, &R, &g_rb, &u_rb };
	const unsigned int row_blocks = (gate.R + 3u) / 4u;
	return lc.launch_kernel(lc.ctx, fn, row_blocks, n_tokens, 1u, 128u, 1u, 1u, 0u, params);
}

int ggml_launch_matmul_blocks(const void *state,
			      const HipQuantLaunchCtx &lc,
			      void *x,
			      uint32_t n_tokens,
			      const HipWeight &w,
			      void *y,
			      uint32_t y_stride_floats,
			      uint32_t n_blocks,
			      const void *block_flags,
			      const void *block_ids,
			      const void *block_counts,
			      uint32_t max_hot_blocks,
			      bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	if (use_ids && (!block_ids || !block_counts || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (!block_flags || n_blocks == 0u))
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (!st.fn_matmul_blocks)
		return -ENOTSUP;
	if (!w.valid() || w.n_planes != 1u ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.tile_row_phase[0] != 0u)
		return -EINVAL;
	if (!ggml_type_is_pure(w.type))
		return -ENOTSUP;

	void    *w_buf       = w.bufs[0];
	uint32_t K           = w.K;
	uint32_t R           = w.R;
	uint32_t qtype       = static_cast<uint32_t>(w.type);
	uint32_t row_bytes   = w.row_bytes[0];
	void    *flags_p     = block_flags ? const_cast<void *>(block_flags) : lc.dummy_buf;
	void    *ids_p       = block_ids ? const_cast<void *>(block_ids) : lc.dummy_buf;
	void    *counts_p    = block_counts ? const_cast<void *>(block_counts) : lc.dummy_buf;
	uint32_t use_ids_u32 = use_ids ? 1u : 0u;
	const unsigned int grid_blocks = use_ids ? max_hot_blocks : n_blocks;

	void *params[] = {
		&x, &w_buf, &y,
		&n_tokens, &K, &R, &qtype, &row_bytes,
		&y_stride_floats, &n_blocks, &flags_p, &ids_p, &counts_p,
		&max_hot_blocks, &use_ids_u32
	};
	return lc.launch_kernel(lc.ctx, st.fn_matmul_blocks,
				grid_blocks * 32u, n_tokens, 1u,
				128u, 1u, 1u, 0u, params);
}

int ggml_launch_moe_gate_up(const void *state,
			    const HipQuantLaunchCtx &lc,
			    void *x,
			    const HipExpertWeight &gate,
			    const HipExpertWeight &up,
			    bool fused_gate_up,
			    void *expert_ids,
			    void *moe_act,
			    uint32_t n_tokens,
			    uint32_t d_model,
			    uint32_t d_ff_exp,
			    uint32_t top_k,
			    uint32_t exp_start,
			    uint32_t exp_end)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !moe_act)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (gate.n_planes != 1u || u_ref.n_planes != 1u ||
	    gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[0] != PlaneLayout::RowMajor ||
	    !gate.valid() || !u_ref.valid())
		return -EINVAL;
	if (!ggml_type_is_pure(gate.type) || !ggml_type_is_pure(u_ref.type))
		return -ENOTSUP;

	void    *g_buf = gate.bufs[0];
	void    *u_buf = u_ref.bufs[0];
	uint32_t grb   = gate.row_bytes[0];
	uint32_t urb   = u_ref.row_bytes[0];
	uint64_t gstr  = gate.expert_stride[0];
	uint64_t ustr  = u_ref.expert_stride[0];
	uint64_t uoff  = fused_gate_up ? (static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(grb)) : 0ull;
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;

	if (gate.type == u_ref.type) {
		hipFunction_t fn = ggml_moe_gu_fn(st, gate.type);
		if (!fn)
			return -ENOTSUP;
		void *params[] = {
			&x, &g_buf, &u_buf, &expert_ids, &moe_act,
			&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
			&grb, &urb, &gstr, &ustr, &uoff
		};
		return lc.launch_kernel(lc.ctx, fn, row_blocks, n_tokens * top_k, 1u,
					128u, 1u, 1u, 0u, params);
	}

	if (!st.fn_moe_gu_generic)
		return -ENOTSUP;
	uint32_t gt = static_cast<uint32_t>(gate.type);
	uint32_t ut = static_cast<uint32_t>(u_ref.type);
	void *params[] = {
		&x, &g_buf, &u_buf, &expert_ids, &moe_act,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&gt, &ut, &grb, &urb, &gstr, &ustr, &uoff
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_gu_generic, row_blocks, n_tokens * top_k, 1u,
				128u, 1u, 1u, 0u, params);
}

int ggml_launch_moe_gate_up_situ(const void *state,
				 const HipQuantLaunchCtx &lc,
				 void *x,
				 const HipExpertWeight &gate_up,
				 void *expert_ids,
				 void *expert_scale,
				 void *moe_act,
				 uint32_t n_tokens,
				 uint32_t d_model,
				 uint32_t d_ff_exp,
				 uint32_t top_k,
				 uint32_t exp_start,
				 uint32_t exp_end,
				 float beta,
				 float linear_beta)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !expert_scale || !moe_act)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (gate_up.n_planes != 1u || gate_up.plane_layouts[0] != PlaneLayout::RowMajor ||
	    !gate_up.valid() || gate_up.K != d_model || gate_up.R != 2u * d_ff_exp ||
	    !(beta > 0.0f) || !(linear_beta > 0.0f))
		return -EINVAL;
	if (!ggml_type_is_pure(gate_up.type))
		return -ENOTSUP;
	const int     ti = ggml_type_index(gate_up.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_gu_situ[ti] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void    *w_buf = gate_up.bufs[0];
	uint32_t rb    = gate_up.row_bytes[0];
	uint64_t str   = gate_up.expert_stride[0];
	uint64_t uoff  = static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(rb);
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;
	void *params[] = {
		&x, &w_buf, &expert_ids, &expert_scale, &moe_act,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&rb, &str, &uoff, &beta, &linear_beta
	};
	return lc.launch_kernel(lc.ctx, fn, row_blocks, n_tokens * top_k, 1u, 128u, 1u, 1u, 0u, params);
}

int ggml_launch_moe_down(const void *state,
			 const HipQuantLaunchCtx &lc,
			 void *moe_act,
			 const HipExpertWeight &down,
			 void *expert_ids,
			 void *expert_weights,
			 void *out,
			 uint32_t n_tokens,
			 uint32_t d_model,
			 uint32_t d_ff_exp,
			 uint32_t top_k,
			 uint32_t exp_start,
			 uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (down.n_planes != 1u || down.plane_layouts[0] != PlaneLayout::RowMajor || !down.valid())
		return -EINVAL;
	hipFunction_t fn = ggml_moe_dn_fn(st, down.type);
	if (!fn)
		return -EINVAL;

	void    *dw   = down.bufs[0];
	uint32_t drb  = down.row_bytes[0];
	uint64_t dstr = down.expert_stride[0];
	const unsigned int row_blocks = (d_model + 3u) / 4u;
	void *params[] = {
		&moe_act, &dw, &expert_ids, &expert_weights, &out,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&drb, &dstr
	};
	return lc.launch_kernel(lc.ctx, fn, row_blocks, n_tokens, 1u, 128u, 1u, 1u, 0u, params);
}

int ggml_launch_moe_grouped_gate_up(const void *state,
				    const HipQuantLaunchCtx &lc,
				    void *sorted_x,
				    const HipExpertWeight &gate,
				    const HipExpertWeight &up,
				    bool fused_gate_up,
				    void *tile_map,
				    void *tile_count_buf,
				    void *sorted_act,
				    uint32_t max_tiles,
				    uint32_t d_model,
				    uint32_t d_ff_exp,
				    uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (gate.n_planes != 1u || u_ref.n_planes != 1u ||
	    gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[0] != PlaneLayout::RowMajor ||
	    !gate.valid() || !u_ref.valid())
		return -EINVAL;
	if (!ggml_type_is_pure(gate.type) || !ggml_type_is_pure(u_ref.type))
		return -ENOTSUP;
	/* Mixed gate / up types have no grouped kernel; ggml_supports_grouped_moe_layer vetoes such layers first. */
	if (gate.type != u_ref.type)
		return -ENOTSUP;
	const int     ti = ggml_type_index(gate.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_gu_wmma[ti] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void    *g_buf = gate.bufs[0];
	void    *u_buf = u_ref.bufs[0];
	uint32_t grb   = gate.row_bytes[0];
	uint32_t urb   = u_ref.row_bytes[0];
	uint64_t gstr  = gate.expert_stride[0];
	uint64_t ustr  = u_ref.expert_stride[0];
	uint64_t uoff  = fused_gate_up ? (static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(grb)) : 0ull;
	void *params[] = {
		&sorted_x, &g_buf, &u_buf, &tile_map, &tile_count_buf, &sorted_act,
		&d_model, &d_ff_exp, &grb, &urb, &gstr, &ustr, &uoff
	};
	return lc.launch_kernel(lc.ctx, fn, wmma_tiles(d_ff_exp), max_tiles, 1u, 128u, 1u, 1u, 0u, params);
}

int ggml_launch_moe_grouped_gate_up_situ(const void *state,
					 const HipQuantLaunchCtx &lc,
					 void *sorted_x,
					 const HipExpertWeight &gate_up,
					 void *expert_scale,
					 void *tile_map,
					 void *tile_count_buf,
					 void *sorted_act,
					 uint32_t max_tiles,
					 uint32_t d_model,
					 uint32_t d_ff_exp,
					 uint32_t exp_start,
					 float beta,
					 float linear_beta)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !expert_scale || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (gate_up.n_planes != 1u || gate_up.plane_layouts[0] != PlaneLayout::RowMajor ||
	    !gate_up.valid() || gate_up.K != d_model || gate_up.R != 2u * d_ff_exp ||
	    !(beta > 0.0f) || !(linear_beta > 0.0f))
		return -EINVAL;
	if (!ggml_type_is_pure(gate_up.type))
		return -ENOTSUP;
	const int     ti = ggml_type_index(gate_up.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_gu_situ_wmma[ti] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void    *w_buf = gate_up.bufs[0];
	uint32_t rb    = gate_up.row_bytes[0];
	uint64_t str   = gate_up.expert_stride[0];
	uint64_t uoff  = static_cast<uint64_t>(d_ff_exp) * static_cast<uint64_t>(rb);
	void *params[] = {
		&sorted_x, &w_buf, &expert_scale, &tile_map, &tile_count_buf, &sorted_act,
		&d_model, &d_ff_exp, &exp_start, &rb, &str, &uoff, &beta, &linear_beta
	};
	return lc.launch_kernel(lc.ctx, fn, wmma_tiles(d_ff_exp), max_tiles, 1u, 128u, 1u, 1u, 0u, params);
}

int ggml_launch_moe_grouped_down(const void *state,
				 const HipQuantLaunchCtx &lc,
				 void *sorted_act,
				 const HipExpertWeight &down,
				 void *tile_map,
				 void *tile_count_buf,
				 void *sorted_out,
				 uint32_t max_tiles,
				 uint32_t d_ff_exp,
				 uint32_t d_model,
				 uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const GgmlHipState *>(state);
	if (down.n_planes != 1u || down.plane_layouts[0] != PlaneLayout::RowMajor || !down.valid())
		return -EINVAL;
	const int     ti = ggml_type_index(down.type);
	hipFunction_t fn = (ti >= 0) ? st.fn_moe_dn_wmma[ti] : nullptr;
	if (!fn)
		return -EINVAL;

	void    *dw   = down.bufs[0];
	uint32_t drb  = down.row_bytes[0];
	uint64_t dstr = down.expert_stride[0];
	void *params[] = {
		&sorted_act, &dw, &tile_map, &tile_count_buf, &sorted_out,
		&d_ff_exp, &d_model, &drb, &dstr
	};
	return lc.launch_kernel(lc.ctx, fn, wmma_tiles(d_model), max_tiles, 1u, 128u, 1u, 1u, 0u, params);
}

/*
 * Per-layer grouped-MoE gate for GGML experts: the same checks ggml_launch_moe_grouped_gate_up /
 * _down apply (pure RowMajor single-plane weights, one gate / up type, loaded kernels), so the
 * backend can reject a layer before it sorts and gathers any rows.
 */
bool ggml_supports_grouped_moe_layer(const void *state,
				     const HipExpertWeight &gate,
				     const HipExpertWeight &up,
				     bool fused_gate_up,
				     const HipExpertWeight &down,
				     uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const GgmlHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	for (const HipExpertWeight *w : {&gate, &u_ref, &down}) {
		if (w->n_planes != 1u || w->plane_layouts[0] != PlaneLayout::RowMajor ||
		    !w->valid() || !ggml_type_is_pure(w->type))
			return false;
	}
	if (gate.type != u_ref.type)
		return false;
	const int gi = ggml_type_index(gate.type);
	const int di = ggml_type_index(down.type);
	return gi >= 0 && di >= 0 && st.fn_moe_gu_wmma[gi] && st.fn_moe_dn_wmma[di];
}

/*
 * Per-layer gate for the grouped SiTU path of GGML experts: the checks ggml_launch_moe_grouped_gate_up_situ and
 * ggml_launch_moe_grouped_down apply (pure RowMajor single-plane weights, loaded kernels), so the backend keeps a
 * layer those kernels would reject on the per-token path before it sorts and gathers any rows. The fused
 * gate+up and the down stack each have their own kernel, so their types are independent.
 */
bool ggml_supports_grouped_moe_situ_layer(const void *state,
					  const HipExpertWeight &gate_up,
					  const HipExpertWeight &down)
{
	const auto &st = *static_cast<const GgmlHipState *>(state);
	for (const HipExpertWeight *w : {&gate_up, &down}) {
		if (w->n_planes != 1u || w->plane_layouts[0] != PlaneLayout::RowMajor ||
		    !w->valid() || !ggml_type_is_pure(w->type))
			return false;
	}
	const int gi = ggml_type_index(gate_up.type);
	const int di = ggml_type_index(down.type);
	return gi >= 0 && di >= 0 && st.fn_moe_gu_situ_wmma[gi] && st.fn_moe_dn_wmma[di];
}

/* -------------------------------------------------------------------------- */
/* Built-in HIP handler 2: WeightFormat::MlxAffine (native 3-plane zero-copy) */
/* -------------------------------------------------------------------------- */

struct MlxHipState {
	hipFunction_t fn_embed          = nullptr;
	hipFunction_t fn_matmul[kMlxAffineBitVariants]      = {}; /* q{2,3,4,5,6,8} */
	hipFunction_t fn_moe_gu[kMlxAffineBitVariants]      = {};
	hipFunction_t fn_moe_gu_generic = nullptr;
	hipFunction_t fn_moe_dn[kMlxAffineBitVariants]      = {};

	/* Matrix-core (WMMA) kernels in the same variant order as fn_matmul */
	hipFunction_t fn_matmul_wmma[kMlxWmmaVariants] = {};
	hipFunction_t fn_moe_gu_wmma[kMlxWmmaVariants] = {};
	hipFunction_t fn_moe_dn_wmma[kMlxWmmaVariants] = {};
	hipFunction_t fn_gate_up_swiglu[kMlxAffineBitVariants] = {};
	hipFunction_t fn_matmul_blocks                         = nullptr;
};

bool mlx_planes_valid(uint32_t n_planes,
		      uint32_t bits,
		      uint32_t group_size,
		      uint32_t K,
		      uint32_t R,
		      const PlaneDtype *dtypes,
		      const uint32_t *row_bytes,
		      const uint64_t *exp_strides)
{
	if (n_planes != 3u)
		return false;
	if (!mlx_affine_bits_supported(bits) || !mlx_affine_group_size_supported(group_size))
		return false;
	if (K == 0u || (K % group_size) != 0u)
		return false;
	if (dtypes[0] != PlaneDtype::U32 ||
	    !plane_dtype_is_float(dtypes[1]) ||
	    !plane_dtype_is_float(dtypes[2]))
		return false;

	uint64_t w_words = 0u;
	uint64_t min_rb0 = 0u;
	if (!mlx_affine_row_words(K, bits, w_words) ||
	    __builtin_mul_overflow(w_words, 4ull, &min_rb0))
		return false;
	const uint64_t s_bytes  = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
	const uint64_t b_bytes  = static_cast<uint64_t>(plane_dtype_bytes(dtypes[2]));
	const uint64_t n_groups = static_cast<uint64_t>(K / group_size);
	const uint64_t min_rb1  = n_groups * s_bytes;
	const uint64_t min_rb2  = n_groups * b_bytes;
	if (s_bytes == 0u || b_bytes == 0u)
		return false;
	if (static_cast<uint64_t>(row_bytes[0]) < min_rb0 || (row_bytes[0] & 3u) != 0u ||
	    static_cast<uint64_t>(row_bytes[1]) < min_rb1 || (static_cast<uint64_t>(row_bytes[1]) % s_bytes) != 0u ||
	    static_cast<uint64_t>(row_bytes[2]) < min_rb2 || (static_cast<uint64_t>(row_bytes[2]) % b_bytes) != 0u)
		return false;

	if (exp_strides) {
		if (R == 0u)
			return false;
		const uint64_t elem_align[3] = {4ull, s_bytes, b_bytes};
		for (uint32_t p = 0u; p < 3u; p++) {
			uint64_t min_str = 0u;
			if ((exp_strides[p] % elem_align[p]) != 0u ||
			    __builtin_mul_overflow(static_cast<uint64_t>(R),
						   static_cast<uint64_t>(row_bytes[p]),
						   &min_str) ||
			    exp_strides[p] < min_str)
				return false;
		}
	}
	return true;
}

int mlx_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.n_planes != 3u || K == 0u || R == 0u)
		return -EINVAL;
	if (!mlx_affine_bits_supported(wb.bits) || !mlx_affine_group_size_supported(wb.group_size))
		return -ENOTSUP;

	PlaneDtype dtypes[3];
	uint32_t   row_bytes[3];
	uint64_t   exp_strides[3] = {};
	for (uint32_t p = 0u; p < 3u; p++) {
		if (wb.planes[p].layout != PlaneLayout::RowMajor ||
		    wb.planes[p].tile_row_phase != 0u)
			return -EINVAL;
		dtypes[p]    = wb.planes[p].dtype;
		row_bytes[p] = wb.planes[p].row_bytes;
		if (is_expert) {
			if (wb.planes[p].expert_stride != 0u) {
				exp_strides[p] = wb.planes[p].expert_stride;
			} else if (__builtin_mul_overflow(static_cast<uint64_t>(R),
							  static_cast<uint64_t>(row_bytes[p]),
							  &exp_strides[p])) {
				return -EINVAL;
			}
		}
	}
	if (!mlx_planes_valid(wb.n_planes, wb.bits, wb.group_size, K, R,
			      dtypes, row_bytes, is_expert ? exp_strides : nullptr))
		return -EINVAL;
	return 0;
}

int mlx_load_functions(void *state, void *loader_ctx, HipQuantGetFn get_fn,
		       const HipQuantDeviceOps * /*dev_ops*/)
{
	auto &st = *static_cast<MlxHipState *>(state);
	static const char *const kMatmulNames[kMlxAffineBitVariants] = {
		"matmul_mlx_q2",
		"matmul_mlx_q3",
		"matmul_mlx_q4",
		"matmul_mlx_q5",
		"matmul_mlx_q6",
		"matmul_mlx_q8",
	};
	static const char *const kMoeGuNames[kMlxAffineBitVariants] = {
		"moe_gate_up_swiglu_mlx_q2",
		"moe_gate_up_swiglu_mlx_q3",
		"moe_gate_up_swiglu_mlx_q4",
		"moe_gate_up_swiglu_mlx_q5",
		"moe_gate_up_swiglu_mlx_q6",
		"moe_gate_up_swiglu_mlx_q8",
	};
	static const char *const kMoeDnNames[kMlxAffineBitVariants] = {
		"moe_down_weighted_reduce_mlx_q2",
		"moe_down_weighted_reduce_mlx_q3",
		"moe_down_weighted_reduce_mlx_q4",
		"moe_down_weighted_reduce_mlx_q5",
		"moe_down_weighted_reduce_mlx_q6",
		"moe_down_weighted_reduce_mlx_q8",
	};
	static const char *const kMatmulWmmaNames[kMlxWmmaVariants] = {
		"matmul_mlx_q2_wmma",
		"matmul_mlx_q3_wmma",
		"matmul_mlx_q4_wmma",
		"matmul_mlx_q5_wmma",
		"matmul_mlx_q6_wmma",
		"matmul_mlx_q8_wmma",
	};
	static const char *const kMoeGuWmmaNames[kMlxWmmaVariants] = {
		"moe_grouped_gate_up_swiglu_mlx_q2_wmma",
		"moe_grouped_gate_up_swiglu_mlx_q3_wmma",
		"moe_grouped_gate_up_swiglu_mlx_q4_wmma",
		"moe_grouped_gate_up_swiglu_mlx_q5_wmma",
		"moe_grouped_gate_up_swiglu_mlx_q6_wmma",
		"moe_grouped_gate_up_swiglu_mlx_q8_wmma",
	};
	static const char *const kMoeDnWmmaNames[kMlxWmmaVariants] = {
		"moe_grouped_down_mlx_q2_wmma",
		"moe_grouped_down_mlx_q3_wmma",
		"moe_grouped_down_mlx_q4_wmma",
		"moe_grouped_down_mlx_q5_wmma",
		"moe_grouped_down_mlx_q6_wmma",
		"moe_grouped_down_mlx_q8_wmma",
	};
	int rc = get_fn(loader_ctx, "embed_lookup_mlx", st.fn_embed);
	if (rc != 0)
		return rc;
	for (int i = 0; i < 6; i++) {
		if ((rc = get_fn(loader_ctx, kMatmulNames[i], st.fn_matmul[i])) != 0)
			return rc;
	}
	for (int i = 0; i < 6; i++) {
		if ((rc = get_fn(loader_ctx, kMoeGuNames[i], st.fn_moe_gu[i])) != 0)
			return rc;
	}
	if ((rc = get_fn(loader_ctx, "moe_gate_up_swiglu_mlx_generic", st.fn_moe_gu_generic)) != 0)
		return rc;
	for (int i = 0; i < 6; i++) {
		if ((rc = get_fn(loader_ctx, kMoeDnNames[i], st.fn_moe_dn[i])) != 0)
			return rc;
	}
	for (uint32_t i = 0u; i < kMlxWmmaVariants; i++) {
		if ((rc = get_fn(loader_ctx, kMatmulWmmaNames[i], st.fn_matmul_wmma[i])) != 0)
			return rc;
		if ((rc = get_fn(loader_ctx, kMoeGuWmmaNames[i], st.fn_moe_gu_wmma[i])) != 0)
			return rc;
		if ((rc = get_fn(loader_ctx, kMoeDnWmmaNames[i], st.fn_moe_dn_wmma[i])) != 0)
			return rc;
	}
	static const char *const kGateUpNames[kMlxAffineBitVariants] = {
		"matmul_mlx_gate_up_swiglu_q2",
		"matmul_mlx_gate_up_swiglu_q3",
		"matmul_mlx_gate_up_swiglu_q4",
		"matmul_mlx_gate_up_swiglu_q5",
		"matmul_mlx_gate_up_swiglu_q6",
		"matmul_mlx_gate_up_swiglu_q8",
	};
	for (uint32_t i = 0u; i < kMlxAffineBitVariants; i++) {
		if ((rc = get_fn(loader_ctx, kGateUpNames[i], st.fn_gate_up_swiglu[i])) != 0)
			return rc;
	}
	if ((rc = get_fn(loader_ctx, "matmul_mlx_blocks", st.fn_matmul_blocks)) != 0)
		return rc;
	return 0;
}

void mlx_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<MlxHipState *>(state) = MlxHipState{};
}

int mlx_launch_embed(const void *state,
		     const HipQuantLaunchCtx &lc,
		     const HipWeight &emb,
		     void *token_ids_buf,
		     void *out_ptr,
		     uint32_t n_tokens,
		     uint32_t d_model,
		     int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!st.fn_embed || !emb.valid() ||
	    emb.plane_layouts[0] != PlaneLayout::RowMajor ||
	    emb.plane_layouts[1] != PlaneLayout::RowMajor ||
	    emb.plane_layouts[2] != PlaneLayout::RowMajor ||
	    emb.tile_row_phase[0] != 0u ||
	    emb.tile_row_phase[1] != 0u ||
	    emb.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(emb.n_planes, emb.bits, emb.group_size, d_model, emb.R,
			      emb.plane_dtypes, emb.row_bytes, nullptr))
		return -EINVAL;

	void    *w_buf       = emb.bufs[0];
	void    *s_buf       = emb.bufs[1];
	void    *b_buf       = emb.bufs[2];
	void    *tok_ptr     = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	uint32_t bits        = emb.bits;
	uint32_t group_size  = emb.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(emb.plane_dtypes[1]);
	uint32_t bias_dtype  = static_cast<uint32_t>(emb.plane_dtypes[2]);
	uint32_t w_rb        = emb.row_bytes[0];
	uint32_t s_rb        = emb.row_bytes[1];
	uint32_t b_rb        = emb.row_bytes[2];

	void *params[] = {
		&w_buf, &s_buf, &b_buf, &tok_ptr, &out_ptr,
		&n_tokens, &d_model, &bits, &group_size,
		&scale_dtype, &bias_dtype, &w_rb, &s_rb, &b_rb, &single_tok_id
	};
	return lc.launch_kernel(lc.ctx, st.fn_embed, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
}

int mlx_launch_matmul(const void *state,
		      const HipQuantLaunchCtx &lc,
		      void *x,
		      uint32_t n_tokens,
		      const HipWeight &w,
		      void *bias,
		      void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!w.valid() ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.plane_layouts[1] != PlaneLayout::RowMajor ||
	    w.plane_layouts[2] != PlaneLayout::RowMajor ||
	    w.tile_row_phase[0] != 0u ||
	    w.tile_row_phase[1] != 0u ||
	    w.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(w.n_planes, w.bits, w.group_size, w.K, w.R,
			      w.plane_dtypes, w.row_bytes, nullptr))
		return -EINVAL;
	const int v = mlx_affine_bits_variant(w.bits);
	const MatmulRoute route = route_matmul(lc, n_tokens);
	if (route == MatmulRoute::Unsupported)
		return -ENOTSUP;
	const bool    use_wmma = (route == MatmulRoute::Wmma);
	hipFunction_t fn       = (v >= 0) ? (use_wmma ? st.fn_matmul_wmma[v] : st.fn_matmul[v]) : nullptr;
	if (!fn)
		return -ENOTSUP;

	void    *w_buf       = w.bufs[0];
	void    *s_buf       = w.bufs[1];
	void    *b_buf       = w.bufs[2];
	void    *bias_p      = bias ? bias : lc.dummy_buf;
	uint32_t K           = w.K;
	uint32_t R           = w.R;
	uint32_t group_size  = w.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t bias_dtype  = static_cast<uint32_t>(w.plane_dtypes[2]);
	uint32_t w_rb        = w.row_bytes[0];
	uint32_t s_rb        = w.row_bytes[1];
	uint32_t b_rb        = w.row_bytes[2];
	uint32_t has_bias    = bias ? 1u : 0u;

	void *params[] = {
		&x, &w_buf, &s_buf, &b_buf, &bias_p, &y,
		&n_tokens, &K, &R, &group_size, &scale_dtype, &bias_dtype,
		&w_rb, &s_rb, &b_rb, &has_bias
	};
	if (use_wmma)
		return lc.launch_kernel(lc.ctx, fn, wmma_tiles(w.R), wmma_tiles(n_tokens), 1u,
					128u, 1u, 1u, 0u, params);
	const unsigned int row_blocks = (w.R + 3u) / 4u;
	const unsigned int tok_blocks = (n_tokens + 7u) / 8u;
	return lc.launch_kernel(lc.ctx, fn, row_blocks, tok_blocks, 1u,
				128u, 1u, 1u, 0u, params);
}

int mlx_launch_gate_up_swiglu(const void *state,
			      const HipQuantLaunchCtx &lc,
			      void *x,
			      uint32_t n_tokens,
			      const HipWeight &gate,
			      const HipWeight &up,
			      void *out)
{
	if (n_tokens == 0u || gate.R == 0u || gate.K == 0u)
		return 0;
	if (!x || !out)
		return -EINVAL;
	if (gate.K != up.K || gate.R != up.R)
		return -EINVAL;
	if (!gate.valid() || !up.valid() ||
	    gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[1] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[2] != PlaneLayout::RowMajor ||
	    up.plane_layouts[0] != PlaneLayout::RowMajor ||
	    up.plane_layouts[1] != PlaneLayout::RowMajor ||
	    up.plane_layouts[2] != PlaneLayout::RowMajor ||
	    gate.tile_row_phase[0] != 0u || gate.tile_row_phase[1] != 0u || gate.tile_row_phase[2] != 0u ||
	    up.tile_row_phase[0] != 0u || up.tile_row_phase[1] != 0u || up.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(gate.n_planes, gate.bits, gate.group_size, gate.K, gate.R,
			      gate.plane_dtypes, gate.row_bytes, nullptr) ||
	    !mlx_planes_valid(up.n_planes, up.bits, up.group_size, up.K, up.R,
			      up.plane_dtypes, up.row_bytes, nullptr))
		return -EINVAL;
	if (route_matmul(lc, n_tokens) != MatmulRoute::Scalar)
		return -ENOTSUP;
	if (gate.bits != up.bits || gate.group_size != up.group_size)
		return -ENOTSUP;
	const auto &st = *static_cast<const MlxHipState *>(state);
	const int   v  = mlx_affine_bits_variant(gate.bits);
	hipFunction_t fn = (v >= 0) ? st.fn_gate_up_swiglu[v] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void    *gw         = gate.bufs[0];
	void    *gs         = gate.bufs[1];
	void    *gb         = gate.bufs[2];
	void    *uw         = up.bufs[0];
	void    *us         = up.bufs[1];
	void    *ub         = up.bufs[2];
	uint32_t K          = gate.K;
	uint32_t R          = gate.R;
	uint32_t group_size = gate.group_size;
	uint32_t gs_dt      = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gb_dt      = static_cast<uint32_t>(gate.plane_dtypes[2]);
	uint32_t us_dt      = static_cast<uint32_t>(up.plane_dtypes[1]);
	uint32_t ub_dt      = static_cast<uint32_t>(up.plane_dtypes[2]);
	uint32_t gw_rb      = gate.row_bytes[0];
	uint32_t gs_rb      = gate.row_bytes[1];
	uint32_t gb_rb      = gate.row_bytes[2];
	uint32_t uw_rb      = up.row_bytes[0];
	uint32_t us_rb      = up.row_bytes[1];
	uint32_t ub_rb      = up.row_bytes[2];

	void *params[] = {
		&x, &gw, &gs, &gb, &uw, &us, &ub, &out,
		&n_tokens, &K, &R, &group_size,
		&gs_dt, &gb_dt, &us_dt, &ub_dt,
		&gw_rb, &gs_rb, &gb_rb, &uw_rb, &us_rb, &ub_rb
	};
	const unsigned int row_blocks = (gate.R + 3u) / 4u;
	return lc.launch_kernel(lc.ctx, fn, row_blocks, n_tokens, 1u, 128u, 1u, 1u, 0u, params);
}

int mlx_launch_matmul_blocks(const void *state,
			     const HipQuantLaunchCtx &lc,
			     void *x,
			     uint32_t n_tokens,
			     const HipWeight &w,
			     void *y,
			     uint32_t y_stride_floats,
			     uint32_t n_blocks,
			     const void *block_flags,
			     const void *block_ids,
			     const void *block_counts,
			     uint32_t max_hot_blocks,
			     bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	if (use_ids && (!block_ids || !block_counts || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (!block_flags || n_blocks == 0u))
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!st.fn_matmul_blocks)
		return -ENOTSUP;
	if (!w.valid() ||
	    w.plane_layouts[0] != PlaneLayout::RowMajor ||
	    w.plane_layouts[1] != PlaneLayout::RowMajor ||
	    w.plane_layouts[2] != PlaneLayout::RowMajor ||
	    w.tile_row_phase[0] != 0u ||
	    w.tile_row_phase[1] != 0u ||
	    w.tile_row_phase[2] != 0u ||
	    !mlx_planes_valid(w.n_planes, w.bits, w.group_size, w.K, w.R,
			      w.plane_dtypes, w.row_bytes, nullptr))
		return -EINVAL;

	void    *w_buf       = w.bufs[0];
	void    *s_buf       = w.bufs[1];
	void    *b_buf       = w.bufs[2];
	uint32_t K           = w.K;
	uint32_t R           = w.R;
	uint32_t bits        = w.bits;
	uint32_t group_size  = w.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t bias_dtype  = static_cast<uint32_t>(w.plane_dtypes[2]);
	uint32_t w_rb        = w.row_bytes[0];
	uint32_t s_rb        = w.row_bytes[1];
	uint32_t b_rb        = w.row_bytes[2];
	void    *flags_p     = block_flags ? const_cast<void *>(block_flags) : lc.dummy_buf;
	void    *ids_p       = block_ids ? const_cast<void *>(block_ids) : lc.dummy_buf;
	void    *counts_p    = block_counts ? const_cast<void *>(block_counts) : lc.dummy_buf;
	uint32_t use_ids_u32 = use_ids ? 1u : 0u;
	const unsigned int grid_blocks = use_ids ? max_hot_blocks : n_blocks;

	void *params[] = {
		&x, &w_buf, &s_buf, &b_buf, &y,
		&n_tokens, &K, &R, &bits, &group_size,
		&scale_dtype, &bias_dtype, &w_rb, &s_rb, &b_rb,
		&y_stride_floats, &n_blocks, &flags_p, &ids_p, &counts_p,
		&max_hot_blocks, &use_ids_u32
	};
	return lc.launch_kernel(lc.ctx, st.fn_matmul_blocks,
				grid_blocks * 32u, n_tokens, 1u,
				128u, 1u, 1u, 0u, params);
}

int mlx_launch_moe_gate_up(const void *state,
			   const HipQuantLaunchCtx &lc,
			   void *x,
			   const HipExpertWeight &gate,
			   const HipExpertWeight &up,
			   bool fused_gate_up,
			   void *expert_ids,
			   void *moe_act,
			   uint32_t n_tokens,
			   uint32_t d_model,
			   uint32_t d_ff_exp,
			   uint32_t top_k,
			   uint32_t exp_start,
			   uint32_t exp_end)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !moe_act)
		return -EINVAL;
	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const MlxHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() ||
	    gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[1] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[2] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[0] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[1] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(gate.n_planes, gate.bits, gate.group_size, d_model, req_rows,
			      gate.plane_dtypes, gate.row_bytes, gate.expert_stride) ||
	    !mlx_planes_valid(u_ref.n_planes, u_ref.bits, u_ref.group_size, d_model, req_rows,
			      u_ref.plane_dtypes, u_ref.row_bytes, u_ref.expert_stride))
		return -EINVAL;

	void    *gw       = gate.bufs[0];
	void    *gs       = gate.bufs[1];
	void    *gb       = gate.bufs[2];
	void    *uw       = u_ref.bufs[0];
	void    *us       = u_ref.bufs[1];
	void    *ub       = u_ref.bufs[2];
	uint32_t gs_dt    = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gb_dt    = static_cast<uint32_t>(gate.plane_dtypes[2]);
	uint32_t us_dt    = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t ub_dt    = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	uint32_t gw_rb    = gate.row_bytes[0];
	uint32_t gs_rb    = gate.row_bytes[1];
	uint32_t gb_rb    = gate.row_bytes[2];
	uint32_t uw_rb    = u_ref.row_bytes[0];
	uint32_t us_rb    = u_ref.row_bytes[1];
	uint32_t ub_rb    = u_ref.row_bytes[2];
	uint64_t gw_str   = gate.expert_stride[0];
	uint64_t gs_str   = gate.expert_stride[1];
	uint64_t gb_str   = gate.expert_stride[2];
	uint64_t uw_str   = u_ref.expert_stride[0];
	uint64_t us_str   = u_ref.expert_stride[1];
	uint64_t ub_str   = u_ref.expert_stride[2];
	uint32_t up_off   = fused_gate_up ? d_ff_exp : 0u;
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;

	uint32_t g_gs = gate.group_size;
	uint32_t u_gs = u_ref.group_size;
	if (gate.bits == u_ref.bits) {
		const int v = mlx_affine_bits_variant(gate.bits);
		if (v < 0 || !st.fn_moe_gu[v])
			return -ENOTSUP;
		void *params[] = {
			&x, &gw, &gs, &gb, &uw, &us, &ub, &expert_ids, &moe_act,
			&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
			&g_gs, &u_gs,
			&gs_dt, &gb_dt, &us_dt, &ub_dt,
			&gw_rb, &gs_rb, &gb_rb, &uw_rb, &us_rb, &ub_rb,
			&gw_str, &gs_str, &gb_str, &uw_str, &us_str, &ub_str,
			&up_off
		};
		return lc.launch_kernel(lc.ctx, st.fn_moe_gu[v], row_blocks, n_tokens * top_k, 1u,
					128u, 1u, 1u, 0u, params);
	}

	if (!st.fn_moe_gu_generic)
		return -ENOTSUP;
	uint32_t g_bits = gate.bits;
	uint32_t u_bits = u_ref.bits;
	void *params[] = {
		&x, &gw, &gs, &gb, &uw, &us, &ub, &expert_ids, &moe_act,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&g_bits, &g_gs, &u_bits, &u_gs,
		&gs_dt, &gb_dt, &us_dt, &ub_dt,
		&gw_rb, &gs_rb, &gb_rb, &uw_rb, &us_rb, &ub_rb,
		&gw_str, &gs_str, &gb_str, &uw_str, &us_str, &ub_str,
		&up_off
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_gu_generic, row_blocks, n_tokens * top_k, 1u,
				128u, 1u, 1u, 0u, params);
}

int mlx_launch_moe_down(const void *state,
			const HipQuantLaunchCtx &lc,
			void *moe_act,
			const HipExpertWeight &down,
			void *expert_ids,
			void *expert_weights,
			void *out,
			uint32_t n_tokens,
			uint32_t d_model,
			uint32_t d_ff_exp,
			uint32_t top_k,
			uint32_t exp_start,
			uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!down.valid() ||
	    down.plane_layouts[0] != PlaneLayout::RowMajor ||
	    down.plane_layouts[1] != PlaneLayout::RowMajor ||
	    down.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(down.n_planes, down.bits, down.group_size, d_ff_exp, d_model,
			      down.plane_dtypes, down.row_bytes, down.expert_stride))
		return -EINVAL;
	const int v = mlx_affine_bits_variant(down.bits);
	if (v < 0 || !st.fn_moe_dn[v])
		return -ENOTSUP;

	void    *dw          = down.bufs[0];
	void    *ds          = down.bufs[1];
	void    *db          = down.bufs[2];
	uint32_t group_size  = down.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t bias_dtype  = static_cast<uint32_t>(down.plane_dtypes[2]);
	uint32_t w_rb        = down.row_bytes[0];
	uint32_t s_rb        = down.row_bytes[1];
	uint32_t b_rb        = down.row_bytes[2];
	uint64_t w_str       = down.expert_stride[0];
	uint64_t s_str       = down.expert_stride[1];
	uint64_t b_str       = down.expert_stride[2];
	const unsigned int row_blocks = (d_model + 3u) / 4u;

	void *params[] = {
		&moe_act, &dw, &ds, &db, &expert_ids, &expert_weights, &out,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&group_size, &scale_dtype, &bias_dtype, &w_rb, &s_rb, &b_rb,
		&w_str, &s_str, &b_str
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_dn[v], row_blocks, n_tokens, 1u,
				128u, 1u, 1u, 0u, params);
}

int mlx_launch_moe_grouped_gate_up(const void *state,
				   const HipQuantLaunchCtx &lc,
				   void *sorted_x,
				   const HipExpertWeight &gate,
				   const HipExpertWeight &up,
				   bool fused_gate_up,
				   void *tile_map,
				   void *tile_count_buf,
				   void *sorted_act,
				   uint32_t max_tiles,
				   uint32_t d_model,
				   uint32_t d_ff_exp,
				   uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const MlxHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() ||
	    gate.plane_layouts[0] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[1] != PlaneLayout::RowMajor ||
	    gate.plane_layouts[2] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[0] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[1] != PlaneLayout::RowMajor ||
	    u_ref.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(gate.n_planes, gate.bits, gate.group_size, d_model, req_rows,
			      gate.plane_dtypes, gate.row_bytes, gate.expert_stride) ||
	    !mlx_planes_valid(u_ref.n_planes, u_ref.bits, u_ref.group_size, d_model, req_rows,
			      u_ref.plane_dtypes, u_ref.row_bytes, u_ref.expert_stride))
		return -EINVAL;
	/* Mixed bit-width gate / up pairs have no grouped kernel; mlx_supports_grouped_moe_layer vetoes such layers first. */
	if (gate.bits != u_ref.bits)
		return -ENOTSUP;
	const int     v  = mlx_affine_bits_variant(gate.bits);
	hipFunction_t fn = (v >= 0) ? st.fn_moe_gu_wmma[v] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void    *gw     = gate.bufs[0];
	void    *gs     = gate.bufs[1];
	void    *gb     = gate.bufs[2];
	void    *uw     = u_ref.bufs[0];
	void    *us     = u_ref.bufs[1];
	void    *ub     = u_ref.bufs[2];
	uint32_t g_gs   = gate.group_size;
	uint32_t u_gs   = u_ref.group_size;
	uint32_t gs_dt  = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gb_dt  = static_cast<uint32_t>(gate.plane_dtypes[2]);
	uint32_t us_dt  = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t ub_dt  = static_cast<uint32_t>(u_ref.plane_dtypes[2]);
	uint32_t gw_rb  = gate.row_bytes[0];
	uint32_t gs_rb  = gate.row_bytes[1];
	uint32_t gb_rb  = gate.row_bytes[2];
	uint32_t uw_rb  = u_ref.row_bytes[0];
	uint32_t us_rb  = u_ref.row_bytes[1];
	uint32_t ub_rb  = u_ref.row_bytes[2];
	uint64_t gw_str = gate.expert_stride[0];
	uint64_t gs_str = gate.expert_stride[1];
	uint64_t gb_str = gate.expert_stride[2];
	uint64_t uw_str = u_ref.expert_stride[0];
	uint64_t us_str = u_ref.expert_stride[1];
	uint64_t ub_str = u_ref.expert_stride[2];
	uint32_t up_off = fused_gate_up ? d_ff_exp : 0u;

	void *params[] = {
		&sorted_x, &gw, &gs, &gb, &uw, &us, &ub, &tile_map, &tile_count_buf, &sorted_act,
		&d_model, &d_ff_exp,
		&g_gs, &u_gs,
		&gs_dt, &gb_dt, &us_dt, &ub_dt,
		&gw_rb, &gs_rb, &gb_rb, &uw_rb, &us_rb, &ub_rb,
		&gw_str, &gs_str, &gb_str, &uw_str, &us_str, &ub_str,
		&up_off
	};
	return lc.launch_kernel(lc.ctx, fn, wmma_tiles(d_ff_exp), max_tiles, 1u, 128u, 1u, 1u, 0u, params);
}

int mlx_launch_moe_grouped_down(const void *state,
				const HipQuantLaunchCtx &lc,
				void *sorted_act,
				const HipExpertWeight &down,
				void *tile_map,
				void *tile_count_buf,
				void *sorted_out,
				uint32_t max_tiles,
				uint32_t d_ff_exp,
				uint32_t d_model,
				uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const MlxHipState *>(state);
	if (!down.valid() ||
	    down.plane_layouts[0] != PlaneLayout::RowMajor ||
	    down.plane_layouts[1] != PlaneLayout::RowMajor ||
	    down.plane_layouts[2] != PlaneLayout::RowMajor ||
	    !mlx_planes_valid(down.n_planes, down.bits, down.group_size, d_ff_exp, d_model,
			      down.plane_dtypes, down.row_bytes, down.expert_stride))
		return -EINVAL;
	const int     v  = mlx_affine_bits_variant(down.bits);
	hipFunction_t fn = (v >= 0) ? st.fn_moe_dn_wmma[v] : nullptr;
	if (!fn)
		return -ENOTSUP;

	void    *dw          = down.bufs[0];
	void    *ds          = down.bufs[1];
	void    *db          = down.bufs[2];
	uint32_t group_size  = down.group_size;
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t bias_dtype  = static_cast<uint32_t>(down.plane_dtypes[2]);
	uint32_t w_rb        = down.row_bytes[0];
	uint32_t s_rb        = down.row_bytes[1];
	uint32_t b_rb        = down.row_bytes[2];
	uint64_t w_str       = down.expert_stride[0];
	uint64_t s_str       = down.expert_stride[1];
	uint64_t b_str       = down.expert_stride[2];

	void *params[] = {
		&sorted_act, &dw, &ds, &db, &tile_map, &tile_count_buf, &sorted_out,
		&d_ff_exp, &d_model,
		&group_size, &scale_dtype, &bias_dtype, &w_rb, &s_rb, &b_rb,
		&w_str, &s_str, &b_str
	};
	return lc.launch_kernel(lc.ctx, fn, wmma_tiles(d_model), max_tiles, 1u, 128u, 1u, 1u, 0u, params);
}

/*
 * Per-layer grouped-MoE gate for MLX experts: gate / up share one bit width (possibly with different
 * group_size values), every projection is a valid 3-plane RowMajor bundle for its own shape, and the
 * matching grouped kernels are loaded. Mirrors mlx_launch_moe_grouped_gate_up / _down.
 */
bool mlx_supports_grouped_moe_layer(const void *state,
				    const HipExpertWeight &gate,
				    const HipExpertWeight &up,
				    bool fused_gate_up,
				    const HipExpertWeight &down,
				    uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const MlxHipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (u_ref.K != gate.K || u_ref.R != gate.R)
		return false;
	for (const HipExpertWeight *w : {&gate, &u_ref, &down}) {
		if (!w->valid() ||
		    w->plane_layouts[0] != PlaneLayout::RowMajor ||
		    w->plane_layouts[1] != PlaneLayout::RowMajor ||
		    w->plane_layouts[2] != PlaneLayout::RowMajor ||
		    !mlx_planes_valid(w->n_planes, w->bits, w->group_size, w->K, w->R,
				      w->plane_dtypes, w->row_bytes, w->expert_stride))
			return false;
	}
	if (gate.bits != u_ref.bits)
		return false;
	const int gv = mlx_affine_bits_variant(gate.bits);
	const int dv = mlx_affine_bits_variant(down.bits);
	return gv >= 0 && dv >= 0 && st.fn_moe_gu_wmma[gv] && st.fn_moe_dn_wmma[dv];
}

/* -------------------------------------------------------------------------- */
/* Built-in HIP handler 3: WeightFormat::Fp8Block2D (native 2-plane FP8)      */
/* -------------------------------------------------------------------------- */

struct Fp8HipState {
	hipFunction_t fn_embed  = nullptr;
	hipFunction_t fn_gemv   = nullptr;
	hipFunction_t fn_gemm   = nullptr;
	hipFunction_t fn_moe_gu = nullptr;
	hipFunction_t fn_moe_dn = nullptr;

	/* Matrix-core (WMMA) kernels: native FP8 x FP8 (*_fp8) and f16 decode fallback (*_f16) */
	hipFunction_t fn_gemm_wmma_fp8   = nullptr;
	hipFunction_t fn_gemm_wmma_f16   = nullptr;
	hipFunction_t fn_moe_gu_wmma_fp8 = nullptr;
	hipFunction_t fn_moe_gu_wmma_f16 = nullptr;
	hipFunction_t fn_moe_dn_wmma_fp8 = nullptr;
	hipFunction_t fn_moe_dn_wmma_f16 = nullptr;
	hipFunction_t fn_matmul_blocks   = nullptr;
};

/*
 * The native FP8 x FP8 matrix-core kernels fold the weight scale once per activation scale block
 * of K, taking block_k = tile_k for Tiled2D scales. A block must hold whole 16-wide K steps, so a
 * Tiled2D scale takes the native kernels only when tile_k is a multiple of 16. The per-column
 * scale is resolved per absolute weight row (fused up half and tile_row_phase included), so tile_r
 * and the row phase never matter. Every other legal layout uses the f16 decode fallback;
 * InputVec / OutputVec scales are always eligible.
 */
bool fp8_wmma_native_ok(uint32_t scale_layout, uint32_t tile_k)
{
	constexpr uint32_t kScaleTiled2D = 2u;
	return scale_layout != kScaleTiled2D || (tile_k % 16u) == 0u;
}

/* Grouped gate/up kernel for a gate / up scale pair (native only when loaded and both operands are eligible). */
hipFunction_t fp8_grouped_gate_up_fn(const Fp8HipState &st,
				     uint32_t g_scale_layout, uint32_t g_tile_k,
				     uint32_t u_scale_layout, uint32_t u_tile_k)
{
	return (st.fn_moe_gu_wmma_fp8 != nullptr &&
		fp8_wmma_native_ok(g_scale_layout, g_tile_k) &&
		fp8_wmma_native_ok(u_scale_layout, u_tile_k))
		       ? st.fn_moe_gu_wmma_fp8 : st.fn_moe_gu_wmma_f16;
}

hipFunction_t fp8_grouped_down_fn(const Fp8HipState &st, uint32_t scale_layout, uint32_t tile_k)
{
	return (st.fn_moe_dn_wmma_fp8 != nullptr && fp8_wmma_native_ok(scale_layout, tile_k))
		       ? st.fn_moe_dn_wmma_fp8 : st.fn_moe_dn_wmma_f16;
}

int fp8_hip_load_functions(void *state, void *loader_ctx, HipQuantGetFn get_fn,
			   const HipQuantDeviceOps *dev_ops)
{
	auto &st = *static_cast<Fp8HipState *>(state);
	struct Spec {
		const char *name;
		hipFunction_t Fp8HipState::*slot;
		bool optional;
	};
	static const Spec kSpecs[] = {
		{"embed_lookup_fp8",             &Fp8HipState::fn_embed,  false},
		{"matmul_fp8_gemv",              &Fp8HipState::fn_gemv,   false},
		{"matmul_fp8_gemm",              &Fp8HipState::fn_gemm,   false},
		{"moe_gate_up_swiglu_fp8",       &Fp8HipState::fn_moe_gu, false},
		{"moe_down_weighted_reduce_fp8", &Fp8HipState::fn_moe_dn, false},
		{"matmul_fp8_wmma_fp8",                     &Fp8HipState::fn_gemm_wmma_fp8,   true},
		{"matmul_fp8_wmma_f16",                     &Fp8HipState::fn_gemm_wmma_f16,   false},
		{"moe_grouped_gate_up_swiglu_fp8_wmma_fp8", &Fp8HipState::fn_moe_gu_wmma_fp8, true},
		{"moe_grouped_gate_up_swiglu_fp8_wmma_f16", &Fp8HipState::fn_moe_gu_wmma_f16, false},
		{"moe_grouped_down_fp8_wmma_fp8",           &Fp8HipState::fn_moe_dn_wmma_fp8, true},
		{"moe_grouped_down_fp8_wmma_f16",           &Fp8HipState::fn_moe_dn_wmma_f16, false},
		{"matmul_fp8_blocks",                       &Fp8HipState::fn_matmul_blocks,   false},
	};
	for (const auto &sp : kSpecs) {
		const HipQuantGetFn lookup =
			(sp.optional && dev_ops && dev_ops->get_optional_fn) ? dev_ops->get_optional_fn : get_fn;
		void *ctx = (sp.optional && dev_ops && dev_ops->get_optional_fn) ? dev_ops->ctx : loader_ctx;
		int rc = lookup(ctx, sp.name, st.*(sp.slot));
		if (rc != 0) {
			if (sp.optional && rc == -ENOTSUP) {
				st.*(sp.slot) = nullptr;
				continue;
			}
			return rc;
		}
	}
	return 0;
}

void fp8_hip_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<Fp8HipState *>(state) = Fp8HipState{};
}

bool fp8_planes_valid(GgmlType ggml_type,
		      uint32_t n_planes,
		      uint32_t bits,
		      uint32_t K,
		      uint32_t R,
		      const PlaneDtype *dtypes,
		      const PlaneLayout *layouts,
		      const uint32_t *row_bytes,
		      const uint16_t *tile_r,
		      const uint16_t *tile_k,
		      const uint16_t *tile_row_phase,
		      const uint64_t *exp_strides,
		      uint32_t &out_scale_layout,
		      uint32_t &out_tile_r,
		      uint32_t &out_tile_k,
		      uint32_t &out_scale_row_elems)
{
	if (ggml_type != GgmlType::Unknown || n_planes != 2u || bits != 8u || K == 0u || R == 0u)
		return false;
	if (dtypes[0] != PlaneDtype::F8E4M3 || layouts[0] != PlaneLayout::RowMajor)
		return false;
	if (tile_row_phase && tile_row_phase[0] != 0u)
		return false;
	if (row_bytes[0] != K)
		return false;
	if (!plane_dtype_is_float(dtypes[1]))
		return false;

	const uint64_t s_elem = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
	if (s_elem == 0u)
		return false;
	const uint16_t s_phase = tile_row_phase ? tile_row_phase[1] : 0u;

	uint64_t min_s_per_exp = 0u;
	switch (layouts[1]) {
	case PlaneLayout::InputVec:
		if (s_phase != 0u)
			return false;
		out_scale_layout    = 0u;
		out_tile_r          = 1u;
		out_tile_k          = 1u;
		out_scale_row_elems = 1u;
		min_s_per_exp       = s_elem;
		break;

	case PlaneLayout::OutputVec:
		if (s_phase != 0u || static_cast<uint64_t>(row_bytes[1]) != s_elem)
			return false;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R), s_elem, &min_s_per_exp) ||
		    min_s_per_exp == 0u)
			return false;
		out_scale_layout    = 1u;
		out_tile_r          = 1u;
		out_tile_k          = 1u;
		out_scale_row_elems = 1u;
		break;

	case PlaneLayout::Tiled2D: {
		if (tile_r[1] == 0u || tile_k[1] == 0u)
			return false;
		if (exp_strides && s_phase != 0u)
			return false;
		if (s_phase >= tile_r[1])
			return false;
		const uint64_t tr = static_cast<uint64_t>(tile_r[1]);
		const uint64_t tk = static_cast<uint64_t>(tile_k[1]);
		const uint64_t sk = (static_cast<uint64_t>(K) / tk) +
				    ((static_cast<uint64_t>(K) % tk) != 0u ? 1u : 0u);
		uint64_t exp_rb = 0u;
		if (sk == 0u ||
		    __builtin_mul_overflow(sk, s_elem, &exp_rb) ||
		    exp_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
		    static_cast<uint64_t>(row_bytes[1]) != exp_rb)
			return false;
		uint64_t eff_rows = 0u;
		if (__builtin_add_overflow(static_cast<uint64_t>(s_phase),
					   static_cast<uint64_t>(R),
					   &eff_rows))
			return false;
		const uint64_t sr = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
		if (sr == 0u || __builtin_mul_overflow(sr, exp_rb, &min_s_per_exp) ||
		    min_s_per_exp == 0u)
			return false;
		out_scale_layout    = 2u;
		out_tile_r          = static_cast<uint32_t>(tile_r[1]);
		out_tile_k          = static_cast<uint32_t>(tile_k[1]);
		out_scale_row_elems = static_cast<uint32_t>(sk);
		break;
	}

	default:
		return false;
	}

	if (exp_strides) {
		uint64_t min_w_str = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
					   static_cast<uint64_t>(row_bytes[0]),
					   &min_w_str) ||
		    exp_strides[0] < min_w_str)
			return false;
		if (layouts[1] == PlaneLayout::InputVec) {
			if (exp_strides[1] != 0u &&
			    ((exp_strides[1] % s_elem) != 0u || exp_strides[1] < s_elem))
				return false;
		} else {
			if ((exp_strides[1] % s_elem) != 0u || exp_strides[1] < min_s_per_exp)
				return false;
		}
	}
	return true;
}

int fp8_hip_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.ggml_type != GgmlType::Unknown || wb.n_planes != 2u || wb.bits != 8u ||
	    K == 0u || R == 0u)
		return -EINVAL;

	PlaneDtype  dtypes[2]{};
	PlaneLayout layouts[2]{};
	uint32_t    row_bytes[2]{};
	uint16_t    tile_r[2]{};
	uint16_t    tile_k[2]{};
	uint16_t    tile_row_phase[2]{};
	uint64_t    exp_strides[2]{};

	for (uint32_t p = 0u; p < 2u; p++) {
		dtypes[p]         = wb.planes[p].dtype;
		layouts[p]        = wb.planes[p].layout;
		row_bytes[p]      = wb.planes[p].row_bytes;
		tile_r[p]         = wb.planes[p].tile_r;
		tile_k[p]         = wb.planes[p].tile_k;
		tile_row_phase[p] = wb.planes[p].tile_row_phase;
	}

	if (is_expert) {
		if (wb.planes[0].expert_stride != 0u) {
			exp_strides[0] = wb.planes[0].expert_stride;
		} else if (__builtin_mul_overflow(static_cast<uint64_t>(R),
						  static_cast<uint64_t>(row_bytes[0]),
						  &exp_strides[0])) {
			return -EINVAL;
		}

		if (layouts[1] == PlaneLayout::InputVec) {
			/* 0 means shared scalar scale across all experts; >0 is per-expert stride */
			exp_strides[1] = wb.planes[1].expert_stride;
		} else if (wb.planes[1].expert_stride != 0u) {
			exp_strides[1] = wb.planes[1].expert_stride;
		} else if (layouts[1] == PlaneLayout::OutputVec) {
			if (__builtin_mul_overflow(static_cast<uint64_t>(R),
						   static_cast<uint64_t>(row_bytes[1]),
						   &exp_strides[1]))
				return -EINVAL;
		} else if (layouts[1] == PlaneLayout::Tiled2D) {
			if (tile_r[1] == 0u)
				return -EINVAL;
			const uint64_t tr = static_cast<uint64_t>(tile_r[1]);
			const uint64_t sr = (static_cast<uint64_t>(R) / tr) +
					    ((static_cast<uint64_t>(R) % tr) != 0u ? 1u : 0u);
			if (__builtin_mul_overflow(sr, static_cast<uint64_t>(row_bytes[1]),
						   &exp_strides[1]))
				return -EINVAL;
		}
	}

	uint32_t scale_layout = 0u, tr_u32 = 0u, tk_u32 = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(wb.ggml_type, wb.n_planes, wb.bits, K, R,
			      dtypes, layouts, row_bytes, tile_r, tile_k, tile_row_phase,
			      is_expert ? exp_strides : nullptr,
			      scale_layout, tr_u32, tk_u32, scale_row_elems))
		return -EINVAL;

	/* When caller populated plane nbytes, also verify they cover the required span */
	if (wb.planes[0].nbytes != 0u) {
		uint64_t w_need = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(R),
					   static_cast<uint64_t>(row_bytes[0]),
					   &w_need) ||
		    wb.planes[0].nbytes < w_need)
			return -EINVAL;
	}
	if (wb.planes[1].nbytes != 0u) {
		const uint64_t s_elem = static_cast<uint64_t>(plane_dtype_bytes(dtypes[1]));
		uint64_t s_need = s_elem;
		if (layouts[1] == PlaneLayout::OutputVec) {
			if (__builtin_mul_overflow(static_cast<uint64_t>(R), s_elem, &s_need))
				return -EINVAL;
		} else if (layouts[1] == PlaneLayout::Tiled2D) {
			uint64_t eff_rows = 0u;
			if (__builtin_add_overflow(static_cast<uint64_t>(tile_row_phase[1]),
						   static_cast<uint64_t>(R),
						   &eff_rows))
				return -EINVAL;
			const uint64_t tr = static_cast<uint64_t>(tile_r[1]);
			const uint64_t sr = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
			if (__builtin_mul_overflow(sr, static_cast<uint64_t>(row_bytes[1]), &s_need))
				return -EINVAL;
		}
		if (wb.planes[1].nbytes < s_need)
			return -EINVAL;
	}
	return 0;
}

int fp8_hip_launch_embed(const void *state,
			 const HipQuantLaunchCtx &lc,
			 const HipWeight &emb,
			 void *token_ids_buf,
			 void *out_ptr,
			 uint32_t n_tokens,
			 uint32_t d_model,
			 int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!st.fn_embed || !emb.valid() || (emb.K != 0u && emb.K != d_model))
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(emb.type, emb.n_planes, emb.bits, d_model, emb.R,
			      emb.plane_dtypes, emb.plane_layouts, emb.row_bytes,
			      emb.tile_r, emb.tile_k, emb.tile_row_phase, nullptr,
			      scale_layout, tile_r, tile_k, scale_row_elems))
		return -EINVAL;

	void    *w_buf          = emb.bufs[0];
	void    *s_buf          = emb.bufs[1];
	void    *tok_ptr        = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	uint32_t scale_dtype    = static_cast<uint32_t>(emb.plane_dtypes[1]);
	uint32_t w_rb           = emb.row_bytes[0];
	uint32_t tile_row_phase = static_cast<uint32_t>(emb.tile_row_phase[1]);

	void *params[] = {
		&w_buf, &s_buf, &tok_ptr, &out_ptr,
		&n_tokens, &d_model, &scale_dtype, &scale_layout,
		&w_rb, &tile_r, &tile_k, &scale_row_elems, &tile_row_phase, &single_tok_id
	};
	return lc.launch_kernel(lc.ctx, st.fn_embed, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
}

int fp8_hip_launch_matmul(const void *state,
			  const HipQuantLaunchCtx &lc,
			  void *x,
			  uint32_t n_tokens,
			  const HipWeight &w,
			  void *bias,
			  void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!w.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(w.type, w.n_planes, w.bits, w.K, w.R,
			      w.plane_dtypes, w.plane_layouts, w.row_bytes,
			      w.tile_r, w.tile_k, w.tile_row_phase, nullptr,
			      scale_layout, tile_r, tile_k, scale_row_elems))
		return -EINVAL;

	const MatmulRoute route = route_matmul(lc, n_tokens);
	if (route == MatmulRoute::Unsupported)
		return -ENOTSUP;
	const bool    use_wmma = (route == MatmulRoute::Wmma);
	const bool    use_gemv = !use_wmma && (n_tokens == 1u);
	hipFunction_t fn       = use_wmma
				 ? ((st.fn_gemm_wmma_fp8 != nullptr && fp8_wmma_native_ok(scale_layout, tile_k))
				    ? st.fn_gemm_wmma_fp8 : st.fn_gemm_wmma_f16)
				 : (use_gemv ? st.fn_gemv : st.fn_gemm);
	if (!fn)
		return -EINVAL;

	void    *w_buf          = w.bufs[0];
	void    *s_buf          = w.bufs[1];
	void    *bias_p         = bias ? bias : lc.dummy_buf;
	uint32_t K              = w.K;
	uint32_t R              = w.R;
	uint32_t scale_dtype    = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t w_rb           = w.row_bytes[0];
	uint32_t tile_row_phase = static_cast<uint32_t>(w.tile_row_phase[1]);
	uint32_t has_bias       = bias ? 1u : 0u;

	void *params[] = {
		&x, &w_buf, &s_buf, &bias_p, &y,
		&n_tokens, &K, &R, &scale_dtype, &scale_layout,
		&w_rb, &tile_r, &tile_k, &scale_row_elems, &tile_row_phase, &has_bias
	};
	if (use_wmma)
		return lc.launch_kernel(lc.ctx, fn, wmma_tiles(w.R), wmma_tiles(n_tokens), 1u,
					128u, 1u, 1u, 0u, params);
	const unsigned int row_blocks = (w.R + 3u) / 4u;
	const unsigned int tok_blocks = use_gemv ? 1u : ((n_tokens + 3u) / 4u);
	return lc.launch_kernel(lc.ctx, fn, row_blocks, tok_blocks, 1u,
				128u, 1u, 1u, 0u, params);
}

int fp8_hip_launch_matmul_blocks(const void *state,
				 const HipQuantLaunchCtx &lc,
				 void *x,
				 uint32_t n_tokens,
				 const HipWeight &w,
				 void *y,
				 uint32_t y_stride_floats,
				 uint32_t n_blocks,
				 const void *block_flags,
				 const void *block_ids,
				 const void *block_counts,
				 uint32_t max_hot_blocks,
				 bool use_ids)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	if (use_ids && (!block_ids || !block_counts || max_hot_blocks == 0u))
		return -EINVAL;
	if (!use_ids && (!block_flags || n_blocks == 0u))
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!st.fn_matmul_blocks)
		return -ENOTSUP;
	if (!w.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(w.type, w.n_planes, w.bits, w.K, w.R,
			      w.plane_dtypes, w.plane_layouts, w.row_bytes,
			      w.tile_r, w.tile_k, w.tile_row_phase, nullptr,
			      scale_layout, tile_r, tile_k, scale_row_elems))
		return -EINVAL;

	void    *w_buf          = w.bufs[0];
	void    *s_buf          = w.bufs[1];
	uint32_t K              = w.K;
	uint32_t R              = w.R;
	uint32_t scale_dtype    = static_cast<uint32_t>(w.plane_dtypes[1]);
	uint32_t w_rb           = w.row_bytes[0];
	uint32_t tile_row_phase = static_cast<uint32_t>(w.tile_row_phase[1]);
	void    *flags_p        = block_flags ? const_cast<void *>(block_flags) : lc.dummy_buf;
	void    *ids_p          = block_ids ? const_cast<void *>(block_ids) : lc.dummy_buf;
	void    *counts_p       = block_counts ? const_cast<void *>(block_counts) : lc.dummy_buf;
	uint32_t use_ids_u32    = use_ids ? 1u : 0u;
	const unsigned int grid_blocks = use_ids ? max_hot_blocks : n_blocks;

	void *params[] = {
		&x, &w_buf, &s_buf, &y,
		&n_tokens, &K, &R, &scale_dtype, &scale_layout,
		&w_rb, &tile_r, &tile_k, &scale_row_elems, &tile_row_phase,
		&y_stride_floats, &n_blocks, &flags_p, &ids_p, &counts_p,
		&max_hot_blocks, &use_ids_u32
	};
	return lc.launch_kernel(lc.ctx, st.fn_matmul_blocks,
				grid_blocks * 32u, n_tokens, 1u,
				128u, 1u, 1u, 0u, params);
}

int fp8_hip_launch_moe_gate_up(const void *state,
			       const HipQuantLaunchCtx &lc,
			       void *x,
			       const HipExpertWeight &gate,
			       const HipExpertWeight &up,
			       bool fused_gate_up,
			       void *expert_ids,
			       void *moe_act,
			       uint32_t n_tokens,
			       uint32_t d_model,
			       uint32_t d_ff_exp,
			       uint32_t top_k,
			       uint32_t exp_start,
			       uint32_t exp_end)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !moe_act)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const Fp8HipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!st.fn_moe_gu || !gate.valid() || !u_ref.valid())
		return -EINVAL;

	uint32_t g_scale_layout = 0u, g_tile_r = 0u, g_tile_k = 0u, g_scale_row_elems = 0u;
	uint32_t u_scale_layout = 0u, u_tile_r = 0u, u_tile_k = 0u, u_scale_row_elems = 0u;
	if (!fp8_planes_valid(gate.type, gate.n_planes, gate.bits, d_model, req_rows,
			      gate.plane_dtypes, gate.plane_layouts, gate.row_bytes,
			      gate.tile_r, gate.tile_k, nullptr, gate.expert_stride,
			      g_scale_layout, g_tile_r, g_tile_k, g_scale_row_elems) ||
	    !fp8_planes_valid(u_ref.type, u_ref.n_planes, u_ref.bits, d_model, req_rows,
			      u_ref.plane_dtypes, u_ref.plane_layouts, u_ref.row_bytes,
			      u_ref.tile_r, u_ref.tile_k, nullptr, u_ref.expert_stride,
			      u_scale_layout, u_tile_r, u_tile_k, u_scale_row_elems))
		return -EINVAL;

	void    *gw            = gate.bufs[0];
	void    *gs            = gate.bufs[1];
	void    *uw            = u_ref.bufs[0];
	void    *us            = u_ref.bufs[1];
	uint32_t fused_u32     = fused_gate_up ? 1u : 0u;
	uint32_t g_scale_dtype = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gw_rb         = gate.row_bytes[0];
	uint32_t u_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t uw_rb         = u_ref.row_bytes[0];
	uint64_t gw_str        = gate.expert_stride[0];
	uint64_t gs_str        = gate.expert_stride[1];
	uint64_t uw_str        = u_ref.expert_stride[0];
	uint64_t us_str        = u_ref.expert_stride[1];
	const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;

	void *params[] = {
		&x, &gw, &gs, &uw, &us, &expert_ids, &moe_act,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end, &fused_u32,
		&g_scale_dtype, &g_scale_layout, &gw_rb, &g_tile_r, &g_tile_k, &g_scale_row_elems,
		&u_scale_dtype, &u_scale_layout, &uw_rb, &u_tile_r, &u_tile_k, &u_scale_row_elems,
		&gw_str, &gs_str, &uw_str, &us_str
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_gu, row_blocks, n_tokens * top_k, 1u,
				128u, 1u, 1u, 0u, params);
}

int fp8_hip_launch_moe_down(const void *state,
			    const HipQuantLaunchCtx &lc,
			    void *moe_act,
			    const HipExpertWeight &down,
			    void *expert_ids,
			    void *expert_weights,
			    void *out,
			    uint32_t n_tokens,
			    uint32_t d_model,
			    uint32_t d_ff_exp,
			    uint32_t top_k,
			    uint32_t exp_start,
			    uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!st.fn_moe_dn || !down.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(down.type, down.n_planes, down.bits, d_ff_exp, d_model,
			      down.plane_dtypes, down.plane_layouts, down.row_bytes,
			      down.tile_r, down.tile_k, nullptr, down.expert_stride,
			      scale_layout, tile_r, tile_k, scale_row_elems))
		return -EINVAL;

	void    *dw          = down.bufs[0];
	void    *ds          = down.bufs[1];
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t dw_rb       = down.row_bytes[0];
	uint64_t dw_str      = down.expert_stride[0];
	uint64_t ds_str      = down.expert_stride[1];
	const unsigned int row_blocks = (d_model + 3u) / 4u;

	void *params[] = {
		&moe_act, &dw, &ds, &expert_ids, &expert_weights, &out,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&scale_dtype, &scale_layout, &dw_rb, &tile_r, &tile_k, &scale_row_elems,
		&dw_str, &ds_str
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_dn, row_blocks, n_tokens, 1u,
				128u, 1u, 1u, 0u, params);
}

int fp8_hip_launch_moe_grouped_gate_up(const void *state,
				       const HipQuantLaunchCtx &lc,
				       void *sorted_x,
				       const HipExpertWeight &gate,
				       const HipExpertWeight &up,
				       bool fused_gate_up,
				       void *tile_map,
				       void *tile_count_buf,
				       void *sorted_act,
				       uint32_t max_tiles,
				       uint32_t d_model,
				       uint32_t d_ff_exp,
				       uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const Fp8HipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid())
		return -EINVAL;

	uint32_t g_scale_layout = 0u, g_tile_r = 0u, g_tile_k = 0u, g_scale_row_elems = 0u;
	uint32_t u_scale_layout = 0u, u_tile_r = 0u, u_tile_k = 0u, u_scale_row_elems = 0u;
	if (!fp8_planes_valid(gate.type, gate.n_planes, gate.bits, d_model, req_rows,
			      gate.plane_dtypes, gate.plane_layouts, gate.row_bytes,
			      gate.tile_r, gate.tile_k, nullptr, gate.expert_stride,
			      g_scale_layout, g_tile_r, g_tile_k, g_scale_row_elems) ||
	    !fp8_planes_valid(u_ref.type, u_ref.n_planes, u_ref.bits, d_model, req_rows,
			      u_ref.plane_dtypes, u_ref.plane_layouts, u_ref.row_bytes,
			      u_ref.tile_r, u_ref.tile_k, nullptr, u_ref.expert_stride,
			      u_scale_layout, u_tile_r, u_tile_k, u_scale_row_elems))
		return -EINVAL;

	hipFunction_t fn = fp8_grouped_gate_up_fn(st, g_scale_layout, g_tile_k, u_scale_layout, u_tile_k);
	if (!fn)
		return -EINVAL;

	void    *gw            = gate.bufs[0];
	void    *gs            = gate.bufs[1];
	void    *uw            = u_ref.bufs[0];
	void    *us            = u_ref.bufs[1];
	uint32_t fused_u32     = fused_gate_up ? 1u : 0u;
	uint32_t g_scale_dtype = static_cast<uint32_t>(gate.plane_dtypes[1]);
	uint32_t gw_rb         = gate.row_bytes[0];
	uint32_t u_scale_dtype = static_cast<uint32_t>(u_ref.plane_dtypes[1]);
	uint32_t uw_rb         = u_ref.row_bytes[0];
	uint64_t gw_str        = gate.expert_stride[0];
	uint64_t gs_str        = gate.expert_stride[1];
	uint64_t uw_str        = u_ref.expert_stride[0];
	uint64_t us_str        = u_ref.expert_stride[1];

	void *params[] = {
		&sorted_x, &gw, &gs, &uw, &us, &tile_map, &tile_count_buf, &sorted_act,
		&d_model, &d_ff_exp, &fused_u32,
		&g_scale_dtype, &g_scale_layout, &gw_rb, &g_tile_r, &g_tile_k, &g_scale_row_elems,
		&u_scale_dtype, &u_scale_layout, &uw_rb, &u_tile_r, &u_tile_k, &u_scale_row_elems,
		&gw_str, &gs_str, &uw_str, &us_str
	};
	return lc.launch_kernel(lc.ctx, fn, wmma_tiles(d_ff_exp), max_tiles, 1u, 128u, 1u, 1u, 0u, params);
}

int fp8_hip_launch_moe_grouped_down(const void *state,
				    const HipQuantLaunchCtx &lc,
				    void *sorted_act,
				    const HipExpertWeight &down,
				    void *tile_map,
				    void *tile_count_buf,
				    void *sorted_out,
				    uint32_t max_tiles,
				    uint32_t d_ff_exp,
				    uint32_t d_model,
				    uint32_t /*max_sorted_rows*/)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!grouped_moe_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const Fp8HipState *>(state);
	if (!down.valid())
		return -EINVAL;

	uint32_t scale_layout = 0u, tile_r = 0u, tile_k = 0u, scale_row_elems = 0u;
	if (!fp8_planes_valid(down.type, down.n_planes, down.bits, d_ff_exp, d_model,
			      down.plane_dtypes, down.plane_layouts, down.row_bytes,
			      down.tile_r, down.tile_k, nullptr, down.expert_stride,
			      scale_layout, tile_r, tile_k, scale_row_elems))
		return -EINVAL;

	hipFunction_t fn = fp8_grouped_down_fn(st, scale_layout, tile_k);
	if (!fn)
		return -EINVAL;

	void    *dw          = down.bufs[0];
	void    *ds          = down.bufs[1];
	uint32_t scale_dtype = static_cast<uint32_t>(down.plane_dtypes[1]);
	uint32_t dw_rb       = down.row_bytes[0];
	uint64_t dw_str      = down.expert_stride[0];
	uint64_t ds_str      = down.expert_stride[1];

	void *params[] = {
		&sorted_act, &dw, &ds, &tile_map, &tile_count_buf, &sorted_out,
		&d_ff_exp, &d_model,
		&scale_dtype, &scale_layout, &dw_rb, &tile_r, &tile_k, &scale_row_elems,
		&dw_str, &ds_str
	};
	return lc.launch_kernel(lc.ctx, fn, wmma_tiles(d_model), max_tiles, 1u, 128u, 1u, 1u, 0u, params);
}

/*
 * Per-layer grouped-MoE gate for FP8 experts: gate / up / down are valid 2-plane bundles for their
 * own shape and the kernel the launch would pick is loaded. Mirrors fp8_hip_launch_moe_grouped_*.
 */
bool fp8_hip_supports_grouped_moe_layer(const void *state,
					const HipExpertWeight &gate,
					const HipExpertWeight &up,
					bool fused_gate_up,
					const HipExpertWeight &down,
					uint32_t /*max_sorted_rows*/)
{
	const auto &st = *static_cast<const Fp8HipState *>(state);
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || !down.valid() ||
	    u_ref.K != gate.K || u_ref.R != gate.R)
		return false;

	uint32_t g_scale_layout = 0u, g_tile_r = 0u, g_tile_k = 0u, g_scale_row_elems = 0u;
	uint32_t u_scale_layout = 0u, u_tile_r = 0u, u_tile_k = 0u, u_scale_row_elems = 0u;
	uint32_t d_scale_layout = 0u, d_tile_r = 0u, d_tile_k = 0u, d_scale_row_elems = 0u;
	if (!fp8_planes_valid(gate.type, gate.n_planes, gate.bits, gate.K, gate.R,
			      gate.plane_dtypes, gate.plane_layouts, gate.row_bytes,
			      gate.tile_r, gate.tile_k, nullptr, gate.expert_stride,
			      g_scale_layout, g_tile_r, g_tile_k, g_scale_row_elems) ||
	    !fp8_planes_valid(u_ref.type, u_ref.n_planes, u_ref.bits, u_ref.K, u_ref.R,
			      u_ref.plane_dtypes, u_ref.plane_layouts, u_ref.row_bytes,
			      u_ref.tile_r, u_ref.tile_k, nullptr, u_ref.expert_stride,
			      u_scale_layout, u_tile_r, u_tile_k, u_scale_row_elems) ||
	    !fp8_planes_valid(down.type, down.n_planes, down.bits, down.K, down.R,
			      down.plane_dtypes, down.plane_layouts, down.row_bytes,
			      down.tile_r, down.tile_k, nullptr, down.expert_stride,
			      d_scale_layout, d_tile_r, d_tile_k, d_scale_row_elems))
		return false;
	return fp8_grouped_gate_up_fn(st, g_scale_layout, g_tile_k, u_scale_layout, u_tile_k) &&
	       fp8_grouped_down_fn(st, d_scale_layout, d_tile_k);
}

const HipQuantOps kGgmlHipOps = {
	WeightFormat::GgmlBlock,
	"ggml_block",
	&ggml_load_functions,
	&ggml_reset,
	&ggml_validate_bundle,
	&ggml_launch_embed,
	&ggml_launch_matmul,
	&ggml_launch_moe_gate_up,
	&ggml_launch_moe_down,
	&ggml_launch_moe_grouped_gate_up,
	&ggml_launch_moe_grouped_down,
	&ggml_supports_grouped_moe_layer,
	&ggml_launch_moe_gate_up_situ,
	&ggml_launch_moe_grouped_gate_up_situ,
	&ggml_supports_grouped_moe_situ_layer,
	nullptr,
	nullptr,
	&ggml_launch_matmul_blocks,
	&ggml_launch_gate_up_swiglu,
};

const HipQuantOps kMlxHipOps = {
	WeightFormat::MlxAffine,
	"mlx_affine",
	&mlx_load_functions,
	&mlx_reset,
	&mlx_validate_bundle,
	&mlx_launch_embed,
	&mlx_launch_matmul,
	&mlx_launch_moe_gate_up,
	&mlx_launch_moe_down,
	&mlx_launch_moe_grouped_gate_up,
	&mlx_launch_moe_grouped_down,
	&mlx_supports_grouped_moe_layer,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	&mlx_launch_matmul_blocks,
	&mlx_launch_gate_up_swiglu,
};

const HipQuantOps kFp8HipOps = {
	WeightFormat::Fp8Block2D,
	"fp8_block2d",
	&fp8_hip_load_functions,
	&fp8_hip_reset,
	&fp8_hip_validate_bundle,
	&fp8_hip_launch_embed,
	&fp8_hip_launch_matmul,
	&fp8_hip_launch_moe_gate_up,
	&fp8_hip_launch_moe_down,
	&fp8_hip_launch_moe_grouped_gate_up,
	&fp8_hip_launch_moe_grouped_down,
	&fp8_hip_supports_grouped_moe_layer,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	&fp8_hip_launch_matmul_blocks,
};

} /* namespace */

struct HipQuantRegistry::Impl {
	static constexpr uint32_t kMaxEntries = 16u;

	GgmlHipState      ggml_state;
	MlxHipState       mlx_state;
	Fp8HipState       fp8_state;
	Exl3HipState      exl3_state;
	Fp4HipState       fp4_state;
	FitqHipState      fitq_state;
	HipQuantDeviceOps dev_ops{};
	bool              has_dev_ops = false;

	struct Entry {
		HipQuantOps ops{};
		void       *state = nullptr;
	};
	Entry    entries[kMaxEntries]{};
	uint32_t count = 0u;

	Impl()
	{
		entries[count++] = Entry{kGgmlHipOps, &ggml_state};
		entries[count++] = Entry{kMlxHipOps,  &mlx_state};
		entries[count++] = Entry{kFp8HipOps,  &fp8_state};
		entries[count++] = Entry{exl3_hip_ops(), &exl3_state};
		entries[count++] = Entry{hip_fp4_quant_ops(), &fp4_state};
		entries[count++] = Entry{hip_fitq_quant_ops(), &fitq_state};
	}

	const Entry *lookup(WeightFormat fmt) const
	{
		for (uint32_t i = 0u; i < count; i++) {
			if (entries[i].ops.format == fmt)
				return &entries[i];
		}
		return nullptr;
	}
};

HipQuantRegistry::HipQuantRegistry()
	: impl_(std::make_unique<Impl>())
{
}

HipQuantRegistry::~HipQuantRegistry()
{
	reset();
}

int HipQuantRegistry::register_ops(const HipQuantOps &ops, void *state)
{
	if (ops.format == WeightFormat::Unknown || !ops.name ||
	    !ops.load_functions || !ops.reset || !ops.validate_bundle ||
	    !ops.launch_embed || !ops.launch_matmul ||
	    !ops.launch_moe_gate_up || !ops.launch_moe_down)
		return -EINVAL;
	if (impl_->lookup(ops.format) != nullptr)
		return -EEXIST;
	if (impl_->count >= Impl::kMaxEntries)
		return -ENOSPC;
	impl_->entries[impl_->count++] = Impl::Entry{ops, state};
	return 0;
}

int HipQuantRegistry::load_functions(void *loader_ctx,
				     HipQuantGetFn get_fn,
				     const HipQuantDeviceOps *dev_ops)
{
	if (!get_fn)
		return -EINVAL;
	if (dev_ops) {
		const bool has_alloc = (dev_ops->alloc_upload != nullptr) || (dev_ops->alloc_dev != nullptr);
		if (has_alloc != (dev_ops->free_dev != nullptr))
			return -EINVAL;
	}
	reset();
	if (dev_ops) {
		impl_->dev_ops     = *dev_ops;
		impl_->has_dev_ops = true;
	} else {
		impl_->dev_ops     = HipQuantDeviceOps{};
		impl_->has_dev_ops = false;
	}
	const HipQuantDeviceOps *active_dev = impl_->has_dev_ops ? &impl_->dev_ops : nullptr;
	for (uint32_t i = 0u; i < impl_->count; i++) {
		auto &e = impl_->entries[i];
		int rc = e.ops.load_functions(e.state, loader_ctx, get_fn, active_dev);
		if (rc != 0) {
			reset();
			return rc;
		}
	}
	return 0;
}

int HipQuantRegistry::prepare_format(WeightFormat fmt)
{
	const auto *e = impl_->lookup(fmt);
	if (!e)
		return -ENOTSUP;
	if (!e->ops.prepare_format)
		return 0;
	const HipQuantDeviceOps *active_dev = impl_->has_dev_ops ? &impl_->dev_ops : nullptr;
	return e->ops.prepare_format(e->state, active_dev);
}

void HipQuantRegistry::reset()
{
	if (!impl_)
		return;
	const HipQuantDeviceOps *active_dev = impl_->has_dev_ops ? &impl_->dev_ops : nullptr;
	for (uint32_t i = 0u; i < impl_->count; i++) {
		auto &e = impl_->entries[i];
		if (e.ops.reset)
			e.ops.reset(e.state, active_dev);
	}
	impl_->dev_ops     = HipQuantDeviceOps{};
	impl_->has_dev_ops = false;
}

const HipQuantOps *HipQuantRegistry::find(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e ? &e->ops : nullptr;
}

int HipQuantRegistry::validate_bundle(const WeightBundle &wb,
				      uint32_t K,
				      uint32_t R,
				      bool is_expert) const
{
	const auto *e = impl_->lookup(wb.format);
	if (!e || !e->ops.validate_bundle)
		return -ENOTSUP;
	return e->ops.validate_bundle(wb, K, R, is_expert);
}

bool HipQuantRegistry::supports_grouped_moe(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e && e->ops.launch_moe_grouped_gate_up && e->ops.launch_moe_grouped_down;
}

bool HipQuantRegistry::supports_grouped_moe_layer(const HipExpertWeight &gate,
						  const HipExpertWeight &up,
						  bool fused_gate_up,
						  const HipExpertWeight &down,
						  uint32_t max_sorted_rows) const
{
	if (gate.format != down.format || (!fused_gate_up && gate.format != up.format))
		return false;
	if (!supports_grouped_moe(gate.format))
		return false;
	const auto *e = impl_->lookup(gate.format);
	if (!e->ops.supports_grouped_moe_layer)
		return true;
	return e->ops.supports_grouped_moe_layer(e->state, gate, up, fused_gate_up, down, max_sorted_rows);
}

uint32_t HipQuantRegistry::max_grouped_moe_rows(const HipExpertWeight &gate,
						const HipExpertWeight &up,
						bool fused_gate_up,
						const HipExpertWeight &down,
						uint32_t d_model,
						uint32_t d_ff_exp) const
{
	if (!supports_grouped_moe_layer(gate, up, fused_gate_up, down))
		return 0u;
	const auto *e = impl_->lookup(gate.format);
	if (!e->ops.max_grouped_moe_rows)
		return 0u;
	return e->ops.max_grouped_moe_rows(e->state, gate, up, fused_gate_up, down, d_model, d_ff_exp);
}

bool HipQuantRegistry::supports_grouped_moe_situ(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e && e->ops.launch_moe_grouped_gate_up_situ && e->ops.launch_moe_grouped_down;
}

bool HipQuantRegistry::supports_grouped_moe_situ_layer(const HipExpertWeight &gate_up,
						       const HipExpertWeight &down) const
{
	if (gate_up.format != down.format)
		return false;
	const auto *e = impl_->lookup(gate_up.format);
	if (!e || !e->ops.launch_moe_grouped_gate_up_situ || !e->ops.launch_moe_grouped_down)
		return false;
	if (!e->ops.supports_grouped_moe_situ_layer)
		return true;
	return e->ops.supports_grouped_moe_situ_layer(e->state, gate_up, down);
}

int HipQuantRegistry::launch_embed(const HipQuantLaunchCtx &lc,
				   const HipWeight &emb,
				   void *token_ids_buf,
				   void *out_ptr,
				   uint32_t n_tokens,
				   uint32_t d_model,
				   int32_t single_tok_id) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(emb.format);
	if (!e)
		return -ENOTSUP;
	return e->ops.launch_embed(e->state, lc, emb, token_ids_buf, out_ptr,
				   n_tokens, d_model, single_tok_id);
}

int HipQuantRegistry::launch_matmul(const HipQuantLaunchCtx &lc,
				    void *x,
				    uint32_t n_tokens,
				    const HipWeight &w,
				    void *bias,
				    void *y) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(w.format);
	if (!e)
		return -ENOTSUP;
	return e->ops.launch_matmul(e->state, lc, x, n_tokens, w, bias, y);
}

int HipQuantRegistry::launch_gate_up_swiglu(const HipQuantLaunchCtx &lc,
					    void *x,
					    uint32_t n_tokens,
					    const HipWeight &gate,
					    const HipWeight &up,
					    void *out) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	if (gate.format != up.format)
		return -ENOTSUP;
	const auto *e = impl_->lookup(gate.format);
	if (!e || !e->ops.launch_gate_up_swiglu)
		return -ENOTSUP;
	return e->ops.launch_gate_up_swiglu(e->state, lc, x, n_tokens, gate, up, out);
}

bool HipQuantRegistry::supports_matmul_blocks(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e && e->ops.launch_matmul_blocks != nullptr;
}

int HipQuantRegistry::launch_matmul_blocks(const HipQuantLaunchCtx &lc,
					   void *x,
					   uint32_t n_tokens,
					   const HipWeight &w,
					   void *y,
					   uint32_t y_stride_floats,
					   uint32_t n_blocks,
					   const void *block_flags,
					   const void *block_ids,
					   const void *block_counts,
					   uint32_t max_hot_blocks,
					   bool use_ids) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(w.format);
	if (!e || !e->ops.launch_matmul_blocks)
		return -ENOTSUP;
	return e->ops.launch_matmul_blocks(e->state, lc, x, n_tokens, w, y,
					   y_stride_floats, n_blocks,
					   block_flags, block_ids, block_counts,
					   max_hot_blocks, use_ids);
}

int HipQuantRegistry::launch_moe_gate_up(const HipQuantLaunchCtx &lc,
					 void *x,
					 const HipExpertWeight &gate,
					 const HipExpertWeight &up,
					 bool fused_gate_up,
					 void *expert_ids,
					 void *moe_act,
					 uint32_t n_tokens,
					 uint32_t d_model,
					 uint32_t d_ff_exp,
					 uint32_t top_k,
					 uint32_t exp_start,
					 uint32_t exp_end) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	if (!fused_gate_up && gate.format != up.format)
		return -ENOTSUP;
	const auto *e = impl_->lookup(gate.format);
	if (!e)
		return -ENOTSUP;
	return e->ops.launch_moe_gate_up(e->state, lc, x, gate, up, fused_gate_up,
					 expert_ids, moe_act, n_tokens, d_model,
					 d_ff_exp, top_k, exp_start, exp_end);
}

int HipQuantRegistry::launch_moe_down(const HipQuantLaunchCtx &lc,
				      void *moe_act,
				      const HipExpertWeight &down,
				      void *expert_ids,
				      void *expert_weights,
				      void *out,
				      uint32_t n_tokens,
				      uint32_t d_model,
				      uint32_t d_ff_exp,
				      uint32_t top_k,
				      uint32_t exp_start,
				      uint32_t exp_end) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(down.format);
	if (!e)
		return -ENOTSUP;
	return e->ops.launch_moe_down(e->state, lc, moe_act, down, expert_ids,
				      expert_weights, out, n_tokens, d_model,
				      d_ff_exp, top_k, exp_start, exp_end);
}

int HipQuantRegistry::launch_moe_grouped_gate_up(const HipQuantLaunchCtx &lc,
						 void *sorted_x,
						 const HipExpertWeight &gate,
						 const HipExpertWeight &up,
						 bool fused_gate_up,
						 void *tile_map,
						 void *tile_count_buf,
						 void *sorted_act,
						 uint32_t max_tiles,
						 uint32_t d_model,
						 uint32_t d_ff_exp,
						 uint32_t max_sorted_rows) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	if (!fused_gate_up && gate.format != up.format)
		return -ENOTSUP;
	const auto *e = impl_->lookup(gate.format);
	if (!e || !e->ops.launch_moe_grouped_gate_up)
		return -ENOTSUP;
	return e->ops.launch_moe_grouped_gate_up(e->state, lc, sorted_x, gate, up,
						 fused_gate_up, tile_map, tile_count_buf,
						 sorted_act, max_tiles, d_model, d_ff_exp,
						 max_sorted_rows);
}

int HipQuantRegistry::launch_moe_grouped_down(const HipQuantLaunchCtx &lc,
					      void *sorted_act,
					      const HipExpertWeight &down,
					      void *tile_map,
					      void *tile_count_buf,
					      void *sorted_out,
					      uint32_t max_tiles,
					      uint32_t d_ff_exp,
					      uint32_t d_model,
					      uint32_t max_sorted_rows) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(down.format);
	if (!e || !e->ops.launch_moe_grouped_down)
		return -ENOTSUP;
	return e->ops.launch_moe_grouped_down(e->state, lc, sorted_act, down, tile_map,
					      tile_count_buf, sorted_out, max_tiles,
					      d_ff_exp, d_model, max_sorted_rows);
}

int HipQuantRegistry::launch_moe_gate_up_situ(const HipQuantLaunchCtx &lc,
					      void *x,
					      const HipExpertWeight &gate_up,
					      void *expert_ids,
					      void *expert_scale,
					      void *moe_act,
					      uint32_t n_tokens,
					      uint32_t d_model,
					      uint32_t d_ff_exp,
					      uint32_t top_k,
					      uint32_t exp_start,
					      uint32_t exp_end,
					      float beta,
					      float linear_beta) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(gate_up.format);
	if (!e || !e->ops.launch_moe_gate_up_situ)
		return -ENOTSUP;
	return e->ops.launch_moe_gate_up_situ(e->state, lc, x, gate_up, expert_ids, expert_scale,
					      moe_act, n_tokens, d_model, d_ff_exp, top_k,
					      exp_start, exp_end, beta, linear_beta);
}

int HipQuantRegistry::launch_moe_grouped_gate_up_situ(const HipQuantLaunchCtx &lc,
						      void *sorted_x,
						      const HipExpertWeight &gate_up,
						      void *expert_scale,
						      void *tile_map,
						      void *tile_count_buf,
						      void *sorted_act,
						      uint32_t max_tiles,
						      uint32_t d_model,
						      uint32_t d_ff_exp,
						      uint32_t exp_start,
						      float beta,
						      float linear_beta) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(gate_up.format);
	if (!e || !e->ops.launch_moe_grouped_gate_up_situ)
		return -ENOTSUP;
	return e->ops.launch_moe_grouped_gate_up_situ(e->state, lc, sorted_x, gate_up,
						      expert_scale, tile_map, tile_count_buf,
						      sorted_act, max_tiles, d_model, d_ff_exp,
						      exp_start, beta, linear_beta);
}

} /* namespace cinder */
