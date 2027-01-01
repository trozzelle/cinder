/*
 * Cinder: backend/hip/quant/hip_quant_common.h
 *
 * Shared matrix-core routing helpers used across built-in HIP quantization
 * format handlers. Never include outside src/backend/hip/quant/.
 */
#ifndef CINDER_BACKEND_HIP_QUANT_COMMON_H
#define CINDER_BACKEND_HIP_QUANT_COMMON_H

#include "backend/common/backend.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/engine_options.h"

#include <cstdint>

namespace cinder
{
namespace hip_quant_detail
{

/* Output tile edge of every *_wmma kernel (WMMA_BM / WMMA_BN in hip_wmma.hip). */
constexpr uint32_t kWmmaTile = 64u;

enum class MatmulRoute { Scalar, Wmma, Unsupported };

/*
 * Decode-shaped batches (n_tokens < kWmmaMinTokens) and an explicit Scalar request keep the
 * existing GEMV / scalar kernels; Mpp (Metal 4 only) is unsupported on HIP; Auto and Wmma
 * use the RDNA 4 matrix cores.
 */
inline MatmulRoute route_matmul(const HipQuantLaunchCtx &lc, uint32_t n_tokens)
{
	if (n_tokens < kWmmaMinTokens || lc.matmul_path == MatmulPath::Scalar)
		return MatmulRoute::Scalar;
	if (lc.matmul_path == MatmulPath::Mpp)
		return MatmulRoute::Unsupported;
	return MatmulRoute::Wmma;
}

/* Token-grouped MoE kernels exist only on the matrix-core path. */
inline bool grouped_moe_path_ok(const HipQuantLaunchCtx &lc)
{
	return lc.matmul_path == MatmulPath::Auto || lc.matmul_path == MatmulPath::Wmma;
}

inline unsigned int wmma_tiles(uint32_t n)
{
	return (n + kWmmaTile - 1u) / kWmmaTile;
}

} /* namespace hip_quant_detail */
} /* namespace cinder */

#endif /* CINDER_BACKEND_HIP_QUANT_COMMON_H */
