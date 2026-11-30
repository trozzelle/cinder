/*
 * Cinder Stage 2a: cinder_metal.h
 *
 * Pure-C11 public ABI for libcinder_metal.dylib — zero-copy Apple Silicon
 * Metal MTLBuffer wrapping over 16 KiB-aligned Cinder DART GTT slabs,
 * explicit reverse-order teardown, staged-copy A/B baseline mode, and
 * pure-C Metal compute helpers.
 *
 * Zero compile-time or link-time dependency on HIP, HSA, libmlg_drm, or
 * Objective-C headers.
 */
#ifndef CINDER_METAL_H
#define CINDER_METAL_H

#include "cinder_metal_ring.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Wrap flags for cinder_metal_buf_wrap() */
#define CINDER_METAL_FLAG_ZERO_COPY_ONLY 0u
#define CINDER_METAL_FLAG_ALLOW_STAGED   (1u << 0)
#define CINDER_METAL_FLAG_FORCE_STAGED   (1u << 1)

typedef struct cinder_metal_ctx      cinder_metal_ctx_t;
typedef struct cinder_metal_buf      cinder_metal_buf_t;
typedef struct cinder_metal_pipeline cinder_metal_pipeline_t;

typedef void (*cinder_metal_backing_free_fn)(void *backing_ctx,
					     void *cpu_ptr,
					     size_t size);

struct cinder_metal_device_info {
	char     name[128];
	uint64_t recommended_max_working_set_bytes;
	uint64_t max_buffer_length;
	uint32_t has_unified_memory;
	uint32_t supports_metal4;
};

struct cinder_metal_buf_info {
	void     *cpu_ptr;       /* 16 KiB-aligned client virtual address */
	uint64_t  r9700_gpuva;   /* R9700 GPU virtual address (HIP/HSA) */
	size_t    size;          /* non-zero multiple of 16 KiB */
	void     *mtl_buffer;    /* opaque id<MTLBuffer> (owned by cinder_metal_buf_t) */
	bool      is_zero_copy;  /* true iff backed by newBufferWithBytesNoCopy: */
};

/* Context & Metal device lifecycle */
int   cinder_metal_ctx_create(cinder_metal_ctx_t **out_ctx);
void  cinder_metal_ctx_destroy(cinder_metal_ctx_t *ctx);
int   cinder_metal_get_device_info(const cinder_metal_ctx_t *ctx,
				   struct cinder_metal_device_info *out_info);
void *cinder_metal_ctx_mtl_device(const cinder_metal_ctx_t *ctx);
void *cinder_metal_ctx_mtl_queue(const cinder_metal_ctx_t *ctx);

/*
 * Wrap a 16 KiB-aligned Cinder GTT mapping into an MTLBuffer.
 *
 * Default flags (CINDER_METAL_FLAG_ZERO_COPY_ONLY) require true single-VMA
 * newBufferWithBytesNoCopy: and return -EXDEV if Metal returns nil.
 * On any error, backing_free is NOT invoked (caller retains ownership).
 */
int  cinder_metal_buf_wrap(cinder_metal_ctx_t *ctx,
			   void *cpu_ptr,
			   uint64_t r9700_gpuva,
			   size_t size,
			   uint32_t flags,
			   cinder_metal_backing_free_fn backing_free,
			   void *backing_ctx,
			   cinder_metal_buf_t **out_buf);

int  cinder_metal_buf_get_info(const cinder_metal_buf_t *buf,
			       struct cinder_metal_buf_info *out_info);

/* Active-user reference counting (prevents destroy while a ring holds the buffer) */
int  cinder_metal_buf_retain_user(cinder_metal_buf_t *buf);
void cinder_metal_buf_release_user(cinder_metal_buf_t *buf);

/*
 * Destroy a wrapped buffer. Returns -EBUSY if active_users > 0.
 * Otherwise releases id<MTLBuffer> inside an explicit @autoreleasepool
 * strictly BEFORE invoking backing_free(backing_ctx, cpu_ptr, size).
 */
int  cinder_metal_buf_destroy(cinder_metal_buf_t *buf);

/*
 * Directional coherence / staged-sync hooks.
 * When is_zero_copy == true: executes ARM64 dmb osh barrier only (zero memcpy).
 * When is_zero_copy == false: copies [offset, offset + bytes) between cpu_ptr
 * and staged MTLBuffer contents, then executes barrier.
 */
int  cinder_metal_buf_sync_to_r9700(cinder_metal_buf_t *buf, size_t offset, size_t bytes);
int  cinder_metal_buf_sync_to_metal(cinder_metal_buf_t *buf, size_t offset, size_t bytes);

/* Convenience constructor attaching a cinder_metal_ring directly to a cinder_metal_buf */
int  cinder_metal_ring_create_for_buf(cinder_metal_buf_t *buf,
				      uint32_t slot_count,
				      size_t slot_stride,
				      cinder_metal_ring_t **out_ring);

/* Pure-C Metal compute helpers (compile MSL, dispatch 1D grid at byte_offset, wait idle) */
int  cinder_metal_pipeline_compile_msl(cinder_metal_ctx_t *ctx,
				       const char *msl_source,
				       const char *fn_name,
				       cinder_metal_pipeline_t **out_pipe,
				       char *err_buf,
				       size_t err_cap);
void cinder_metal_pipeline_destroy(cinder_metal_pipeline_t *pipe);

int  cinder_metal_dispatch_1d(cinder_metal_ctx_t *ctx,
			      cinder_metal_pipeline_t *pipe,
			      cinder_metal_buf_t *buf,
			      size_t byte_offset,
			      const void *const_bytes,
			      size_t const_len,
			      uint32_t thread_count,
			      bool wait_completed);

int  cinder_metal_queue_wait_idle(cinder_metal_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_METAL_H */
