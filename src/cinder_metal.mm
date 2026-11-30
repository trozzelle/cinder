/*
 * Cinder Stage 2a: cinder_metal.mm
 *
 * Objective-C++ (manual retain/release, -fno-objc-arc) implementation of
 * libcinder_metal.dylib — zero-copy Apple Silicon Metal MTLBuffer wrapping
 * over 16 KiB-aligned MAP_SHARED mappings, strict @autoreleasepool
 * release-before-free teardown, staged A/B fallback, ring attachment, and
 * pure-C MSL compute helpers.
 *
 * Links ONLY -framework Metal -framework Foundation.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cinder_metal.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

struct cinder_metal_ctx {
	id<MTLDevice>                   device;
	id<MTLCommandQueue>             queue;
	struct cinder_metal_device_info info;
};

struct cinder_metal_buf {
	void                        *cpu_ptr;
	uint64_t                     r9700_gpuva;
	size_t                       size;
	id<MTLBuffer>                mtl_buffer;
	bool                         is_zero_copy;
	cinder_metal_backing_free_fn backing_free;
	void                        *backing_ctx;
	std::atomic<uint32_t>        active_users;
};

struct cinder_metal_pipeline {
	id<MTLComputePipelineState> pso;
};

static void write_err_msg(char *err_buf, size_t err_cap, const char *msg)
{
	if (!err_buf || err_cap == 0u)
		return;
	if (!msg)
		msg = "unknown Metal error";
	std::snprintf(err_buf, err_cap, "%s", msg);
}

static int buf_ring_retain(void *ctx)
{
	return cinder_metal_buf_retain_user(static_cast<cinder_metal_buf_t *>(ctx));
}

static void buf_ring_release(void *ctx)
{
	cinder_metal_buf_release_user(static_cast<cinder_metal_buf_t *>(ctx));
}

static int buf_ring_sync(void *ctx, uint32_t direction, size_t offset, size_t bytes)
{
	auto *buf = static_cast<cinder_metal_buf_t *>(ctx);
	if (direction == CINDER_METAL_DIR_METAL_TO_R9700)
		return cinder_metal_buf_sync_to_r9700(buf, offset, bytes);
	if (direction == CINDER_METAL_DIR_R9700_TO_METAL)
		return cinder_metal_buf_sync_to_metal(buf, offset, bytes);
	return -EINVAL;
}

static const struct cinder_metal_ring_ops k_buf_ring_ops = {
	.retain  = buf_ring_retain,
	.release = buf_ring_release,
	.sync    = buf_ring_sync,
};

extern "C" {

int cinder_metal_ctx_create(cinder_metal_ctx_t **out_ctx)
{
	if (!out_ctx)
		return -EINVAL;
	*out_ctx = nullptr;

	id<MTLDevice> device = nil;
	id<MTLCommandQueue> queue = nil;
	struct cinder_metal_device_info info;
	std::memset(&info, 0, sizeof(info));

	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		if (device == nil)
			return -ENODEV;

		queue = [device newCommandQueue];
		if (queue == nil) {
			[device release];
			return -ENOMEM;
		}

		NSString *ns_name = [device name];
		const char *utf8_name = ns_name != nil ? [ns_name UTF8String] : nullptr;
		if (utf8_name)
			std::snprintf(info.name, sizeof(info.name), "%s", utf8_name);

		info.recommended_max_working_set_bytes =
			static_cast<uint64_t>([device recommendedMaxWorkingSetSize]);
		info.max_buffer_length =
			static_cast<uint64_t>([device maxBufferLength]);
		info.has_unified_memory = [device hasUnifiedMemory] ? 1u : 0u;
		info.supports_metal4 = 0u;

#if defined(__MAC_26_0)
		if (@available(macOS 26.0, *)) {
			if ([device supportsFamily:MTLGPUFamilyMetal4])
				info.supports_metal4 = 1u;
		}
#endif
	}

	auto *ctx = new (std::nothrow) cinder_metal_ctx();
	if (!ctx) {
		@autoreleasepool {
			[queue release];
			[device release];
		}
		return -ENOMEM;
	}

	ctx->device = device;
	ctx->queue  = queue;
	ctx->info   = info;
	*out_ctx    = ctx;
	return 0;
}

void cinder_metal_ctx_destroy(cinder_metal_ctx_t *ctx)
{
	if (!ctx)
		return;

	@autoreleasepool {
		[ctx->queue release];
		ctx->queue = nil;
		[ctx->device release];
		ctx->device = nil;
	}
	delete ctx;
}

int cinder_metal_get_device_info(const cinder_metal_ctx_t *ctx,
				 struct cinder_metal_device_info *out_info)
{
	if (!ctx || !out_info)
		return -EINVAL;
	*out_info = ctx->info;
	return 0;
}

void *cinder_metal_ctx_mtl_device(const cinder_metal_ctx_t *ctx)
{
	if (!ctx)
		return nullptr;
	return static_cast<void *>(ctx->device);
}

void *cinder_metal_ctx_mtl_queue(const cinder_metal_ctx_t *ctx)
{
	if (!ctx)
		return nullptr;
	return static_cast<void *>(ctx->queue);
}

int cinder_metal_buf_wrap(cinder_metal_ctx_t *ctx,
			  void *cpu_ptr,
			  uint64_t r9700_gpuva,
			  size_t size,
			  uint32_t flags,
			  cinder_metal_backing_free_fn backing_free,
			  void *backing_ctx,
			  cinder_metal_buf_t **out_buf)
{
	if (!out_buf)
		return -EINVAL;
	*out_buf = nullptr;

	if (!ctx || !ctx->device || !cpu_ptr || size == 0u)
		return -EINVAL;

	if ((reinterpret_cast<uintptr_t>(cpu_ptr) & (CINDER_METAL_PAGE_SIZE - 1u)) != 0u)
		return -EINVAL;

	if ((size & (CINDER_METAL_PAGE_SIZE - 1u)) != 0u)
		return -EINVAL;

	const uint32_t valid_flags =
		CINDER_METAL_FLAG_ALLOW_STAGED | CINDER_METAL_FLAG_FORCE_STAGED;
	if ((flags & ~valid_flags) != 0u)
		return -EINVAL;

	if (ctx->info.max_buffer_length > 0u &&
	    static_cast<uint64_t>(size) > ctx->info.max_buffer_length)
		return -EINVAL;

	id<MTLBuffer> mb = nil;
	bool is_zero_copy = false;
	int rc = 0;

	@autoreleasepool {
		if ((flags & CINDER_METAL_FLAG_FORCE_STAGED) == 0u) {
			mb = [ctx->device newBufferWithBytesNoCopy:cpu_ptr
							     length:size
							    options:MTLResourceStorageModeShared
							deallocator:nil];
			if (mb != nil)
				is_zero_copy = true;
		}

		if (mb == nil) {
			if ((flags & (CINDER_METAL_FLAG_ALLOW_STAGED |
				      CINDER_METAL_FLAG_FORCE_STAGED)) != 0u) {
				mb = [ctx->device newBufferWithLength:size
							       options:MTLResourceStorageModeShared];
				if (mb == nil)
					rc = -ENOMEM;
				is_zero_copy = false;
			} else {
				rc = -EXDEV;
			}
		}
	}

	if (rc != 0)
		return rc;

	auto *buf = new (std::nothrow) cinder_metal_buf();
	if (!buf) {
		@autoreleasepool {
			[mb release];
		}
		return -ENOMEM;
	}

	buf->cpu_ptr      = cpu_ptr;
	buf->r9700_gpuva  = r9700_gpuva;
	buf->size         = size;
	buf->mtl_buffer   = mb;
	buf->is_zero_copy = is_zero_copy;
	buf->backing_free = backing_free;
	buf->backing_ctx  = backing_ctx;
	buf->active_users.store(0u, std::memory_order_relaxed);

	*out_buf = buf;
	return 0;
}

int cinder_metal_buf_get_info(const cinder_metal_buf_t *buf,
			      struct cinder_metal_buf_info *out_info)
{
	if (!buf || !out_info)
		return -EINVAL;

	out_info->cpu_ptr      = buf->cpu_ptr;
	out_info->r9700_gpuva  = buf->r9700_gpuva;
	out_info->size         = buf->size;
	out_info->mtl_buffer   = static_cast<void *>(buf->mtl_buffer);
	out_info->is_zero_copy = buf->is_zero_copy;
	return 0;
}

int cinder_metal_buf_retain_user(cinder_metal_buf_t *buf)
{
	if (!buf)
		return -EINVAL;

	uint32_t cur = buf->active_users.load(std::memory_order_relaxed);
	while (true) {
		if (cur == UINT32_MAX)
			return -EOVERFLOW;
		if (buf->active_users.compare_exchange_weak(
			    cur, cur + 1u,
			    std::memory_order_acq_rel,
			    std::memory_order_relaxed))
			return 0;
	}
}

void cinder_metal_buf_release_user(cinder_metal_buf_t *buf)
{
	if (!buf)
		return;

	uint32_t cur = buf->active_users.load(std::memory_order_relaxed);
	while (cur > 0u) {
		if (buf->active_users.compare_exchange_weak(
			    cur, cur - 1u,
			    std::memory_order_acq_rel,
			    std::memory_order_relaxed))
			return;
	}
}

int cinder_metal_buf_destroy(cinder_metal_buf_t *buf)
{
	if (!buf)
		return -EINVAL;

	if (buf->active_users.load(std::memory_order_acquire) != 0u)
		return -EBUSY;

	/*
	 * Strict reverse teardown: release id<MTLBuffer> inside an explicit
	 * @autoreleasepool BEFORE freeing the struct or invoking backing_free().
	 */
	@autoreleasepool {
		[buf->mtl_buffer release];
		buf->mtl_buffer = nil;
	}

	cinder_metal_backing_free_fn backing_free = buf->backing_free;
	void *backing_ctx = buf->backing_ctx;
	void *cpu_ptr     = buf->cpu_ptr;
	size_t size       = buf->size;

	delete buf;

	if (backing_free)
		backing_free(backing_ctx, cpu_ptr, size);

	return 0;
}

int cinder_metal_buf_sync_to_r9700(cinder_metal_buf_t *buf, size_t offset, size_t bytes)
{
	if (!buf || offset > buf->size || bytes > buf->size - offset)
		return -EINVAL;

	if (buf->is_zero_copy) {
		cinder_metal_barrier_publish();
		return 0;
	}

	if (bytes > 0u) {
		int rc = 0;
		@autoreleasepool {
			const auto *src = static_cast<const uint8_t *>([buf->mtl_buffer contents]);
			if (!src) {
				rc = -EIO;
			} else {
				std::memcpy(static_cast<uint8_t *>(buf->cpu_ptr) + offset,
					    src + offset, bytes);
			}
		}
		if (rc != 0)
			return rc;
	}

	cinder_metal_barrier_publish();
	return 0;
}

int cinder_metal_buf_sync_to_metal(cinder_metal_buf_t *buf, size_t offset, size_t bytes)
{
	if (!buf || offset > buf->size || bytes > buf->size - offset)
		return -EINVAL;

	if (buf->is_zero_copy) {
		cinder_metal_barrier_acquire();
		return 0;
	}

	cinder_metal_barrier_acquire();

	if (bytes > 0u) {
		int rc = 0;
		@autoreleasepool {
			auto *dst = static_cast<uint8_t *>([buf->mtl_buffer contents]);
			if (!dst) {
				rc = -EIO;
			} else {
				std::memcpy(dst + offset,
					    static_cast<const uint8_t *>(buf->cpu_ptr) + offset,
					    bytes);
			}
		}
		if (rc != 0)
			return rc;
	}

	return 0;
}

int cinder_metal_ring_create_for_buf(cinder_metal_buf_t *buf,
				     uint32_t slot_count,
				     size_t slot_stride,
				     cinder_metal_ring_t **out_ring)
{
	if (!buf || !out_ring)
		return -EINVAL;

	return cinder_metal_ring_create(slot_count, slot_stride, buf->size,
					&k_buf_ring_ops, buf, out_ring);
}

int cinder_metal_pipeline_compile_msl(cinder_metal_ctx_t *ctx,
				      const char *msl_source,
				      const char *fn_name,
				      cinder_metal_pipeline_t **out_pipe,
				      char *err_buf,
				      size_t err_cap)
{
	if (err_buf && err_cap > 0u)
		err_buf[0] = '\0';

	if (!out_pipe)
		return -EINVAL;
	*out_pipe = nullptr;

	if (!ctx || !ctx->device || !msl_source || !fn_name) {
		write_err_msg(err_buf, err_cap, "invalid arguments to pipeline compile");
		return -EINVAL;
	}

	id<MTLComputePipelineState> pso = nil;
	int rc = 0;

	@autoreleasepool {
		NSString *ns_src = [NSString stringWithUTF8String:msl_source];
		NSString *ns_fn  = [NSString stringWithUTF8String:fn_name];
		if (ns_src == nil || ns_fn == nil) {
			write_err_msg(err_buf, err_cap, "invalid UTF-8 in MSL source or function name");
			return -EINVAL;
		}

		NSError *err = nil;
		id<MTLLibrary> lib = [ctx->device newLibraryWithSource:ns_src
							       options:nil
								 error:&err];
		if (lib == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "Metal library compilation failed";
			write_err_msg(err_buf, err_cap, desc);
			return -EINVAL;
		}

		id<MTLFunction> fn = [lib newFunctionWithName:ns_fn];
		[lib release];
		if (fn == nil) {
			write_err_msg(err_buf, err_cap, "MSL kernel function not found");
			return -ENOENT;
		}

		err = nil;
		pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		if (pso == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "Metal compute pipeline creation failed";
			write_err_msg(err_buf, err_cap, desc);
			rc = -EINVAL;
		}
	}

	if (rc != 0)
		return rc;

	auto *pipe = new (std::nothrow) cinder_metal_pipeline();
	if (!pipe) {
		@autoreleasepool {
			[pso release];
		}
		return -ENOMEM;
	}

	pipe->pso = pso;
	*out_pipe = pipe;
	return 0;
}

void cinder_metal_pipeline_destroy(cinder_metal_pipeline_t *pipe)
{
	if (!pipe)
		return;

	@autoreleasepool {
		[pipe->pso release];
		pipe->pso = nil;
	}
	delete pipe;
}

int cinder_metal_dispatch_1d(cinder_metal_ctx_t *ctx,
			     cinder_metal_pipeline_t *pipe,
			     cinder_metal_buf_t *buf,
			     size_t byte_offset,
			     const void *const_bytes,
			     size_t const_len,
			     uint32_t thread_count,
			     bool wait_completed)
{
	if (!ctx || !ctx->queue || !pipe || !pipe->pso || !buf || !buf->mtl_buffer)
		return -EINVAL;

	if (thread_count == 0u)
		return -EINVAL;

	if (byte_offset >= buf->size || (byte_offset & 3u) != 0u)
		return -EINVAL;

	if (const_len > 0u && !const_bytes)
		return -EINVAL;

	if (const_len > 4096u)
		return -EINVAL;

	int rc = 0;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		[enc setComputePipelineState:pipe->pso];
		[enc setBuffer:buf->mtl_buffer offset:static_cast<NSUInteger>(byte_offset) atIndex:0];
		if (const_bytes && const_len > 0u) {
			[enc setBytes:const_bytes
			       length:static_cast<NSUInteger>(const_len)
			      atIndex:1];
		}

		NSUInteger max_tg = [pipe->pso maxTotalThreadsPerThreadgroup];
		if (max_tg == 0u)
			max_tg = 1u;
		NSUInteger tc = static_cast<NSUInteger>(thread_count);
		NSUInteger tg = tc < max_tg ? tc : max_tg;

		[enc dispatchThreads:MTLSizeMake(tc, 1u, 1u)
	       threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
		[enc endEncoding];
		[cb commit];

		if (wait_completed) {
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted)
				rc = -EIO;
		}
	}

	return rc;
}

int cinder_metal_queue_wait_idle(cinder_metal_ctx_t *ctx)
{
	if (!ctx || !ctx->queue)
		return -EINVAL;

	int rc = 0;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		[cb commit];
		[cb waitUntilCompleted];
		if ([cb status] != MTLCommandBufferStatusCompleted)
			rc = -EIO;
	}

	return rc;
}

} /* extern "C" */
