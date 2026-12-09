/*
 * Cinder: engine/hip_quant_fitq.h
 *
 * HIP handler for WeightFormat::Fitq (native zero-copy 2-4 plane FITQ v1.0:
 * packed t2..t6, plain8, int8row, packedrow, uniform and mixed-code MoE):
 * the resolved-kernel table + lazy bounded device scratch state (FitqHipState)
 * and the HipQuantOps vtable registered as a built-in format by HipQuantRegistry.
 * Kernels live in engine/kernels/quant_fitq.hip (build/engine/r9700_ops.hsaco).
 */
#ifndef CINDER_ENGINE_HIP_QUANT_FITQ_H
#define CINDER_ENGINE_HIP_QUANT_FITQ_H

#include "hip_quant_ops.h"

#include <cstddef>
#include <mutex>

namespace cinder {

/* Kernel handles resolved from the HSACO by load_functions (all 9 or none) plus
 * lazily allocated bounded device scratch for input Hadamard rotations. */
struct FitqHipState {
	hipFunction_t fn_rotate_in       = nullptr; /* fitq_rotate_in */
	hipFunction_t fn_rotate_out      = nullptr; /* fitq_rotate_out */
	hipFunction_t fn_embed_int8row   = nullptr; /* embed_lookup_fitq_int8row */
	hipFunction_t fn_embed_packedrow = nullptr; /* embed_lookup_fitq_packedrow */
	hipFunction_t fn_gemv            = nullptr; /* matmul_fitq_gemv */
	hipFunction_t fn_wmma            = nullptr; /* matmul_fitq_wmma */
	hipFunction_t fn_rotate_in_moe   = nullptr; /* fitq_rotate_in_moe */
	hipFunction_t fn_moe_gu          = nullptr; /* moe_gate_up_swiglu_fitq */
	hipFunction_t fn_moe_down        = nullptr; /* moe_down_weighted_reduce_fitq */

	HipQuantDeviceOps dev_ops{};
	bool              has_dev_ops = false;

	mutable std::mutex scratch_mu;
	mutable void      *scratch_dev   = nullptr;
	mutable size_t     scratch_bytes = 0u;
};

/* Vtable for WeightFormat::Fitq; its `state` is a FitqHipState. */
const HipQuantOps &hip_fitq_quant_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_QUANT_FITQ_H */
