/*
 * Cinder Stage 2b.1: engine/backend_hip.cpp (Wave 1 offline stub)
 *
 * Replaced in Wave 2 with the full R9700 gfx1201 HIP 7 ComputeBackend
 * (dlopen libamdhip64.dylib + build/engine/r9700_ops.hsaco).
 */
#include "backend.h"

namespace cinder {

std::unique_ptr<ComputeBackend> create_hip_backend(const std::string & /*hip_lib_path*/,
						   const std::string & /*hsaco_path*/)
{
	return nullptr;
}

} /* namespace cinder */
