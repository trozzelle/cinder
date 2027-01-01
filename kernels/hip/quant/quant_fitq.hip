/*
 * Cinder: kernels/hip/quant/quant_fitq.hip
 *
 * The FITQ decode is derived from the FITQ FORMAT.md section 6.6 reference decoder, Copyright 2026 Morrowmake,
 * Apache-2.0; modified (re-expressed as HIP kernels). See THIRD_PARTY_LICENSES.md section 4.
 *
 * Native zero-copy 2-4 plane FITQ v1.0 (WeightFormat::Fitq) HIP 7 shared
 * decoders, FWHT rotation helpers, and WMMA tile loaders for AMD R9700
 * (gfx1201, RDNA 4, Wave32). Kernel groups live in sibling quant_fitq_*.hip
 * modules included directly by r9700_ops.hip.
 *
 * Hardware invariants:
 *   - Zero raw __shfl_down/__shfl_xor (uses hip_common.hip wave32_sum / wave32_shfl_xor).
 *   - Zero system-scope PCIe atomics.
 */
#ifndef CINDER_QUANT_FITQ_HIP
#define CINDER_QUANT_FITQ_HIP

#include "hip/core/hip_common.hip"
#include "hip/quant/fitq_decode_swar.hip"
#include "hip/quant/fitq_decode_fwht.hip"
#include "hip/quant/fitq_decode_wmma.hip"

#endif /* CINDER_QUANT_FITQ_HIP */
