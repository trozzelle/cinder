/*
 * Cinder: backend/hip/quant/hip_quant_fp8.h
 *
 * HIP handler for WeightFormat::Fp8Block2D (native zero-copy 2-plane FP8
 * E4M3FN weights with InputVec / OutputVec / Tiled2D scales): the
 * resolved-kernel table (Fp8HipState) and the HipQuantOps vtable registered
 * as a built-in format by HipQuantRegistry.
 */
#ifndef CINDER_BACKEND_HIP_QUANT_FP8_H
#define CINDER_BACKEND_HIP_QUANT_FP8_H

#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"

#include <cstdint>

namespace cinder
{

struct Fp8HipState {
	hipFunction_t fn_embed = nullptr;
	hipFunction_t fn_gemv = nullptr;
	hipFunction_t fn_gemm = nullptr;
	hipFunction_t fn_moe_gu = nullptr;
	hipFunction_t fn_moe_dn = nullptr;

	/* Matrix-core (WMMA) kernels: native FP8 x FP8 (*_fp8) and f16 decode fallback (*_f16) */
	hipFunction_t fn_gemm_wmma_fp8 = nullptr;
	hipFunction_t fn_gemm_wmma_f16 = nullptr;
	hipFunction_t fn_moe_gu_wmma_fp8 = nullptr;
	hipFunction_t fn_moe_gu_wmma_f16 = nullptr;
	hipFunction_t fn_moe_dn_wmma_fp8 = nullptr;
	hipFunction_t fn_moe_dn_wmma_f16 = nullptr;
	hipFunction_t fn_matmul_blocks = nullptr;
};

/* Vtable for WeightFormat::Fp8Block2D; its `state` is an Fp8HipState. */
const HipQuantOps &fp8_hip_ops();

namespace hip_quant_detail
{

/*
 * The native FP8 x FP8 matrix-core kernels fold the weight scale once per activation scale block
 * of K, taking block_k = tile_k for Tiled2D scales. A block must hold whole 16-wide K steps, so a
 * Tiled2D scale takes the native kernels only when tile_k is a multiple of 16. The per-column
 * scale is resolved per absolute weight row (fused up half and tile_row_phase included), so tile_r
 * and the row phase never matter. Every other legal layout uses the f16 decode fallback;
 * InputVec / OutputVec scales are always eligible.
 */
inline bool fp8_wmma_native_ok(uint32_t scale_layout, uint32_t tile_k)
{
	constexpr uint32_t kScaleTiled2D = 2u;
	return scale_layout != kScaleTiled2D || (tile_k % 16u) == 0u;
}

bool fp8_planes_valid(GgmlType ggml_type, uint32_t n_planes, uint32_t bits, uint32_t K, uint32_t R,
                      const PlaneDtype *dtypes, const PlaneLayout *layouts,
                      const uint32_t *row_bytes, const uint16_t *tile_r, const uint16_t *tile_k,
                      const uint16_t *tile_row_phase, const uint64_t *exp_strides,
                      uint32_t &out_scale_layout, uint32_t &out_tile_r, uint32_t &out_tile_k,
                      uint32_t &out_scale_row_elems);

int fp8_hip_launch_moe_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *x,
                               const HipExpertWeight &gate, const HipExpertWeight &up,
                               bool fused_gate_up, void *expert_ids, void *moe_act,
                               uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                               uint32_t top_k, uint32_t exp_start, uint32_t exp_end);

int fp8_hip_launch_moe_down(const void *state, const HipQuantLaunchCtx &lc, void *moe_act,
                            const HipExpertWeight &down, void *expert_ids, void *expert_weights,
                            void *out, uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                            uint32_t top_k, uint32_t exp_start, uint32_t exp_end);

int fp8_hip_launch_moe_grouped_gate_up(const void *state, const HipQuantLaunchCtx &lc,
                                       void *sorted_x, const HipExpertWeight &gate,
                                       const HipExpertWeight &up, bool fused_gate_up,
                                       void *tile_map, void *tile_count_buf, void *sorted_act,
                                       uint32_t max_tiles, uint32_t d_model, uint32_t d_ff_exp,
                                       uint32_t max_sorted_rows);

int fp8_hip_launch_moe_grouped_down(const void *state, const HipQuantLaunchCtx &lc,
                                    void *sorted_act, const HipExpertWeight &down, void *tile_map,
                                    void *tile_count_buf, void *sorted_out, uint32_t max_tiles,
                                    uint32_t d_ff_exp, uint32_t d_model, uint32_t max_sorted_rows);

bool fp8_hip_supports_grouped_moe_layer(const void *state, const HipExpertWeight &gate,
                                        const HipExpertWeight &up, bool fused_gate_up,
                                        const HipExpertWeight &down, uint32_t max_sorted_rows);

} /* namespace hip_quant_detail */
} /* namespace cinder */

#endif /* CINDER_BACKEND_HIP_QUANT_FP8_H */
