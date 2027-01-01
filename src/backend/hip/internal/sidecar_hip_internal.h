/*
 * Cinder: backend/hip/internal/sidecar_hip_internal.h
 *
 * Private constants and inline helpers shared across SidecarHipHost compilation
 * units. Never include outside src/backend/hip/.
 */
#ifndef CINDER_BACKEND_HIP_INTERNAL_SIDECAR_HIP_INTERNAL_H
#define CINDER_BACKEND_HIP_INTERNAL_SIDECAR_HIP_INTERNAL_H

#include "backend/hip/quant/hip_quant_ops.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cinder::sidecar_hip_detail
{

constexpr hipError_t kHipSuccess = 0;
constexpr int kHipMemcpyHostToDevice = 1;
constexpr int kHipMemcpyDeviceToHost = 2;
constexpr int kHipMemcpyDeviceToDevice = 3;

/*
 * DFlash2 drafter limits (kDflash2MaxTopK matches r9700_ops.hip; kDflash2MaxKeys caps dynamic
 * attention LDS). load() refuses a checkpoint beyond them before it touches device state.
 */
constexpr uint32_t kDflash2MaxKeys = 8208u;
constexpr uint32_t kDflash2MaxBlock = 16u;
constexpr uint32_t kDflash2MaxTopK = 32u;
constexpr uint32_t kDflash2MaxHeadDim = 256u;
constexpr uint32_t kDflash2IngestChunk = 128u;

constexpr uint32_t kEagle3MaxHeadDim = 256u;
constexpr uint32_t kEagle3IngestChunk = 128u;
constexpr uint32_t kEagle3DefaultDraftSteps = 16u;

constexpr uint32_t kHeadScreenMinVocab = 65536u;

inline void *ptr_add_bytes(void *base, size_t offset)
{
	return static_cast<uint8_t *>(base) + offset;
}

inline int set_err(std::string *err, int rc, const std::string &msg)
{
	if (err)
		*err = msg;
	return rc;
}

} /* namespace cinder::sidecar_hip_detail */

#endif /* CINDER_BACKEND_HIP_INTERNAL_SIDECAR_HIP_INTERNAL_H */
