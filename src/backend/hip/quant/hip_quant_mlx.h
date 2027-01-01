/*
 * Cinder: backend/hip/quant/hip_quant_mlx.h
 *
 * HIP handler for WeightFormat::MlxAffine (native zero-copy 3-plane
 * weights, scales, and biases): the resolved-kernel table (MlxHipState)
 * and the HipQuantOps vtable registered as a built-in format by
 * HipQuantRegistry.
 */
#ifndef CINDER_BACKEND_HIP_QUANT_MLX_H
#define CINDER_BACKEND_HIP_QUANT_MLX_H

#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cstdint>

namespace cinder
{

constexpr uint32_t kMlxWmmaVariants = kMlxAffineBitVariants;

struct MlxHipState {
	hipFunction_t fn_embed = nullptr;
	hipFunction_t fn_matmul[kMlxAffineBitVariants] = {}; /* q{2,3,4,5,6,8} */
	hipFunction_t fn_moe_gu[kMlxAffineBitVariants] = {};
	hipFunction_t fn_moe_gu_generic = nullptr;
	hipFunction_t fn_moe_dn[kMlxAffineBitVariants] = {};

	/* Matrix-core (WMMA) kernels in the same variant order as fn_matmul */
	hipFunction_t fn_matmul_wmma[kMlxWmmaVariants] = {};
	hipFunction_t fn_moe_gu_wmma[kMlxWmmaVariants] = {};
	hipFunction_t fn_moe_dn_wmma[kMlxWmmaVariants] = {};
	hipFunction_t fn_gate_up_swiglu[kMlxAffineBitVariants] = {};
	hipFunction_t fn_matmul_blocks = nullptr;
};

/* Vtable for WeightFormat::MlxAffine; its `state` is an MlxHipState. */
const HipQuantOps &mlx_hip_ops();

namespace hip_quant_detail
{

bool mlx_planes_valid(uint32_t n_planes, uint32_t bits, uint32_t group_size, uint32_t K, uint32_t R,
                      const PlaneDtype *dtypes, const uint32_t *row_bytes,
                      const uint64_t *exp_strides);

int mlx_launch_moe_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *x,
                           const HipExpertWeight &gate, const HipExpertWeight &up,
                           bool fused_gate_up, void *expert_ids, void *moe_act, uint32_t n_tokens,
                           uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k, uint32_t exp_start,
                           uint32_t exp_end);

int mlx_launch_moe_down(const void *state, const HipQuantLaunchCtx &lc, void *moe_act,
                        const HipExpertWeight &down, void *expert_ids, void *expert_weights,
                        void *out, uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                        uint32_t top_k, uint32_t exp_start, uint32_t exp_end);

int mlx_launch_moe_grouped_gate_up(const void *state, const HipQuantLaunchCtx &lc, void *sorted_x,
                                   const HipExpertWeight &gate, const HipExpertWeight &up,
                                   bool fused_gate_up, void *tile_map, void *tile_count_buf,
                                   void *sorted_act, uint32_t max_tiles, uint32_t d_model,
                                   uint32_t d_ff_exp, uint32_t max_sorted_rows);

int mlx_launch_moe_grouped_down(const void *state, const HipQuantLaunchCtx &lc, void *sorted_act,
                                const HipExpertWeight &down, void *tile_map, void *tile_count_buf,
                                void *sorted_out, uint32_t max_tiles, uint32_t d_ff_exp,
                                uint32_t d_model, uint32_t max_sorted_rows);

bool mlx_supports_grouped_moe_layer(const void *state, const HipExpertWeight &gate,
                                    const HipExpertWeight &up, bool fused_gate_up,
                                    const HipExpertWeight &down, uint32_t max_sorted_rows);

} /* namespace hip_quant_detail */
} /* namespace cinder */

#endif /* CINDER_BACKEND_HIP_QUANT_MLX_H */
