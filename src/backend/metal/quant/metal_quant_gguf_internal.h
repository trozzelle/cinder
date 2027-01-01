/*
 * Cinder: backend/metal/quant/metal_quant_gguf_internal.h
 *
 * Private state and MoE encoder declarations shared between
 * metal_quant_gguf.mm and metal_quant_gguf_moe.mm (-fno-objc-arc).
 */
#ifndef CINDER_BACKEND_METAL_QUANT_METAL_QUANT_GGUF_INTERNAL_H
#define CINDER_BACKEND_METAL_QUANT_METAL_QUANT_GGUF_INTERNAL_H

#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_helpers.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cstddef>
#include <cstdint>

namespace cinder::metal_quant_internal
{

inline constexpr size_t kGgmlVariants = kGgmlTypeCount;

struct GgmlMetalState {
	id<MTLComputePipelineState> pso_embed = nil;
	id<MTLComputePipelineState> pso_moe_gu_generic = nil;
	id<MTLComputePipelineState> pso_matmul_blocks = nil;
	id<MTLComputePipelineState> pso_matmul[kGgmlVariants] = {};
	id<MTLComputePipelineState> pso_moe_gu[kGgmlVariants] = {};
	id<MTLComputePipelineState> pso_moe_down[kGgmlVariants] = {};
	id<MTLComputePipelineState> pso_moe_gu_situ[kGgmlVariants] = {};
	id<MTLComputePipelineState> pso_moe_grouped_gu_situ_mma[kGgmlVariants] = {};
	id<MTLComputePipelineState> pso_moe_grouped_gu_situ_mpp[kGgmlVariants] = {};

	/* Matrix-core kernels: Metal 3.1 simdgroup_matrix and (optional) Metal 4 MPP */
	MatrixCorePsoSet mma[kGgmlVariants];
	MatrixCorePsoSet mpp[kGgmlVariants];
	id<MTLBuffer> dummy_one_buf = nil;
	bool have_mpp = false;
};

id<MTLComputePipelineState> ggml_moe_gu_pso(const GgmlMetalState *st, GgmlType t);
id<MTLComputePipelineState> ggml_moe_down_pso(const GgmlMetalState *st, GgmlType t);
bool ggml_supports_expert_weight(const void *raw, const MetalExpertWeight &w);

int ggml_encode_moe_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                            const MetalExpertWeight &gate_w, const MetalExpertWeight &up_w,
                            bool fused_gate_up, id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act,
                            uint32_t n_tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp,
                            uint32_t exp_start, uint32_t exp_end);

int ggml_encode_moe_down(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> moe_act,
                         const MetalExpertWeight &down_w, id<MTLBuffer> expert_ids,
                         id<MTLBuffer> expert_weights, id<MTLBuffer> out_buf, uint32_t n_tokens,
                         uint32_t top_k, uint32_t d_ff_exp, uint32_t d_model, uint32_t exp_start,
                         uint32_t exp_end);

int ggml_encode_moe_gate_up_situ(const void *raw, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                 const MetalExpertWeight &gate_up_w, id<MTLBuffer> gate_up_scale,
                                 id<MTLBuffer> expert_ids, id<MTLBuffer> moe_act, uint32_t n_tokens,
                                 uint32_t top_k, uint32_t d_model, uint32_t d_ff_exp,
                                 uint32_t exp_start, uint32_t exp_end, float beta,
                                 float linear_beta);

int ggml_encode_moe_grouped_gate_up_situ(const void *raw, id<MTLComputeCommandEncoder> enc,
                                         id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_up_w,
                                         id<MTLBuffer> gate_up_scale, id<MTLBuffer> tile_map,
                                         id<MTLBuffer> indirect_args, id<MTLBuffer> sorted_act,
                                         uint32_t d_model, uint32_t d_ff_exp, uint32_t exp_start,
                                         float beta, float linear_beta, MatmulPath matmul_path);

int ggml_encode_moe_grouped_gate_up(const void *raw, id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> sorted_x, const MetalExpertWeight &gate_w,
                                    const MetalExpertWeight &up_w, bool fused_gate_up,
                                    id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                    id<MTLBuffer> sorted_act, uint32_t d_model, uint32_t d_ff_exp,
                                    MatmulPath matmul_path, uint32_t max_sorted_rows);

int ggml_encode_moe_grouped_down(const void *raw, id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> sorted_act, const MetalExpertWeight &down_w,
                                 id<MTLBuffer> tile_map, id<MTLBuffer> indirect_args,
                                 id<MTLBuffer> sorted_out, uint32_t d_ff_exp, uint32_t d_model,
                                 MatmulPath matmul_path, uint32_t max_sorted_rows);

} /* namespace cinder::metal_quant_internal */

#endif /* CINDER_BACKEND_METAL_QUANT_METAL_QUANT_GGUF_INTERNAL_H */
