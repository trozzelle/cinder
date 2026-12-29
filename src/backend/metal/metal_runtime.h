/*
 * Cinder: engine/metal_runtime.h
 *
 * Shared Apple Silicon Metal 4 runtime surface:
 *   - Pure C++20 compatible when included from .cpp translation units
 *     (create_or_borrow_metal_ctx, MetalRuntime lifecycle & working-set query).
 *   - Objective-C++ surface (#ifdef __OBJC__) exposing device/queue/library,
 *     process-cached MTLLibrary loading (with CINDER_METAL_KERNELS_PATH include
 *     inlining), MetalResidencyTracker buffer tracking, and MetalCmdBatch.
 */
#ifndef CINDER_ENGINE_METAL_RUNTIME_H
#define CINDER_ENGINE_METAL_RUNTIME_H

#include <macrdna/metal.h>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "backend/metal/metal_residency.h"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace cinder
{

struct MetalRuntimeConfig {
	macrdna_metal_ctx_t *borrowed_mctx = nullptr; /* non-owning if non-null */
	const char *residency_label = "cinder-metal";
	bool load_metal4_library = false; /* calibrate_probe / Metal 4 MPP */
};

class MetalRuntime
{
public:
	MetalRuntime();
	~MetalRuntime();

	MetalRuntime(const MetalRuntime &) = delete;
	MetalRuntime &operator=(const MetalRuntime &) = delete;

	int init(const MetalRuntimeConfig &cfg = {}, std::string *err = nullptr);
	void shutdown();
	void flush_residency();

	bool ready() const;

	macrdna_metal_ctx_t *mctx() const;
	const std::string &device_name() const;
	uint64_t recommended_max_working_set_bytes() const;
	uint64_t max_buffer_length() const;
	const std::string &metal4_status() const;

#ifdef __OBJC__
	id<MTLDevice> device() const;
	id<MTLCommandQueue> queue() const;
	id<MTLLibrary> library() const;
	id<MTLLibrary> metal4_library() const;
	MetalResidencyTracker &residency();
	const MetalResidencyTracker &residency() const;
	id<MTLComputePipelineState> new_pso(const char *kernel_name, std::string *err = nullptr);
	id<MTLComputePipelineState> new_pso(id<MTLLibrary> lib, const char *kernel_name,
	                                    std::string *err = nullptr);
	id<MTLBuffer> alloc_shared_buffer(size_t nbytes, const void *init_data = nullptr,
	                                  std::string *err = nullptr);
	void release_buffer(id<MTLBuffer> &buf);
#endif

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

#ifdef __OBJC__
/* Reusable single-command-buffer / single-encoder batcher replacing per-modality Cmd helpers. */
class MetalCmdBatch
{
public:
	explicit MetalCmdBatch(MetalRuntime &rt);
	~MetalCmdBatch();

	MetalCmdBatch(const MetalCmdBatch &) = delete;
	MetalCmdBatch &operator=(const MetalCmdBatch &) = delete;

	id<MTLComputeCommandEncoder> encoder();
	int commit_step(std::string *err = nullptr);
	int flush(std::string *err = nullptr);
	void discard();

private:
	MetalRuntime &rt_;
	struct Impl;
	std::unique_ptr<Impl> impl_;
};
#endif

/* Create a new macrdna_metal_ctx_t or borrow `borrowed` for pure-C++ callers. */
int create_or_borrow_metal_ctx(macrdna_metal_ctx_t *borrowed, macrdna_metal_ctx_t **out_mctx,
                               bool *out_owned, std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_METAL_RUNTIME_H */
