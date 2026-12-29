/*
 * Cinder: engine/kernels/metal4_ops.metal
 *
 * Root translation unit of the companion Metal 4 library (build/engine/metal4_ops.metallib,
 * -std=metal4.0), loaded optionally next to the portable Metal 3.1 metal_ops.metallib on
 * Apple10-class GPUs (M5 / Neural Accelerators, macOS 26+). It contains only the
 * MetalPerformancePrimitives matmul2d kernels:
 *   metal4_mpp.metal         shared matmul2d + cooperative-tensor epilogue scaffold
 *   metal4_quant_ggml.metal  matmul_<type>_mpp + grouped MoE (11 GGML types)
 *   metal4_quant_mlx.metal   matmul_mlx_*_mpp + grouped MoE (6 MLX affine variants)
 *   metal4_quant_fp8.metal   matmul_fp8_mpp + grouped MoE (Fp8Block2D)
 *   metal4_quant_exl3.metal  matmul_exl3_mpp + grouped MoE (native EXL3 trellis + Hadamard)
 *   metal4_quant_fp4.metal       matmul_fp4_mpp + grouped MoE (NVFP4 & OCP MXFP4)
 *   metal4_quant_fitq.metal      matmul_fitq_mpp + grouped MoE (native FITQ v1.0)
 *   metal4_quant_awq_gptq.metal  matmul_awq_gptq_mpp + grouped MoE (AutoAWQ & AutoGPTQ/GPTQModel)
 *
 * Everything else (norms, attention, MoE routing and token grouping, scalar kernels)
 * stays in metal_ops.metallib. CINDER_METAL4_COMPANION makes quant_<fmt>.metal expose
 * only their shared weight tile loaders to the metal4_quant_<fmt>.metal modules.
 */

#include <metal_stdlib>
using namespace metal;

#define CINDER_METAL4_COMPANION 1

#include "shared/metal_params.h"
#include "metal/core/metal_common.metal"
#include "metal4/core/metal4_mpp.metal"
#include "metal4/quant/metal4_quant_ggml.metal"
#include "metal4/quant/metal4_quant_mlx.metal"
#include "metal4/quant/metal4_quant_fp8.metal"
#include "metal4/quant/metal4_quant_exl3.metal"
#include "metal4/quant/metal4_quant_fp4.metal"
#include "metal4/quant/metal4_quant_fitq.metal"
#include "metal4/quant/metal4_quant_awq_gptq.metal"
#include "metal4/attn/metal4_flash_attn.metal"
