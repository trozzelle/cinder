/*
 * Cinder: backend/metal/quant/metal_quant_fp8_internal.h
 *
 * Private state, scale-plane helper, and MoE encoder declarations shared
 * between metal_quant_fp8.mm and metal_quant_fp8_moe.mm (-fno-objc-arc).
 */
#ifndef CINDER_BACKEND_METAL_QUANT_METAL_QUANT_FP8_INTERNAL_H
#define CINDER_BACKEND_METAL_QUANT_METAL_QUANT_FP8_INTERNAL_H

#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/engine_options.h"
#include "core/model_config.h"

#include <cstdint>

namespace cinder::metal_quant_internal
{

struct Fp8MetalState {
	id<MTLComputePipelineState> pso_embed = nil;
	id<MTLComputePipelineState> pso_gemv = nil;
	id<MTLComputePipelineState> pso_gemm = nil;
	id<MTLComputePipelineState> pso_matmul_blocks = nil;
	id<MTLComputePipelineState> pso_moe_gu = nil;
	id<MTLComputePipelineState> pso_moe_down = nil;

	/* Matrix-core kernels: Metal 3.1 simdgroup_matrix and (optional) Metal 4 MPP */
	MatrixCorePsoSet mma;
	MatrixCorePsoSet mpp;
	bool have_mpp = false;
};

bool fp8_scale_plane_metrics(PlaneDtype dt, PlaneLayout layout, uint32_t row_bytes, uint16_t tile_r,
                             uint16_t tile_k, uint16_t tile_row_phase, uint32_t K, uint32_t R,
                             bool is_expert, uint32_t &out_layout_code,
                             uint32_t &out_scale_row_elems, uint64_t &out_min_bytes);

bool fp8_supports_expert_weight(const void *raw, const MetalExpertWeight &w);

int fp8_encode_moe_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                           const MetalExpertWeight &gate_w, const MetalExpertWeight &up_w,
                           bool fused_gate_up, id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
                           uint32_t n_tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp,
                           uint32_t exp_start, uint32_t exp_end);

int fp8_encode_moe_down(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> moe_act,
                        const MetalExpertWeight &down_w, id<MTLBuffer> expert_ids,
                        id<MTLBuffer> expert_weights, id<MTLBuffer> out_buf, uint32_t n_tokens,
                        uint32_t top_k, uint32_t d_ff_exp, uint32_t d_model, uint32_t exp_start,
                        uint32_t exp_end);

int fp8_encode_moe_grouped_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_w,
                                   const MetalExpertWeight &up_w, bool fused_gate_up,
                                   id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                   id<MTLBuffer> sorted_act, uint32_t d_model, uint32_t d_ff_exp,
                                   MatmulPath matmul_path, uint32_t max_sorted_rows);

int fp8_encode_moe_grouped_down(const void *raw, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> sorted_act, const MetalExpertWeight &down_w,
                                id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                id<MTLBuffer> sorted_out, uint32_t d_ff_exp, uint32_t d_model,
                                MatmulPath matmul_path, uint32_t max_sorted_rows);

} /* namespace cinder::metal_quant_internal */

#endif /* CINDER_BACKEND_METAL_QUANT_METAL_QUANT_FP8_INTERNAL_H */
