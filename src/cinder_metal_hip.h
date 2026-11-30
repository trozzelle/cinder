/*
 * Cinder Stage 2a: cinder_metal_hip.h
 *
 * Header-only HIP 7 adapter for libcinder_metal.
 *
 * Allocates 16 KiB-rounded host-mapped GTT memory via caller-supplied HIP
 * function pointers (compatible with both <hip/hip_runtime_api.h> and dlopen),
 * wraps the mapping into a zero-copy Apple Silicon MTLBuffer, and rolls back
 * cleanly with zero leaks on any failure.
 *
 * Zero compile-time or link-time dependency on ROCm/HIP headers.
 */
#ifndef CINDER_METAL_HIP_H
#define CINDER_METAL_HIP_H

#include "cinder_metal.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Matches HIP's hipHostMallocMapped flag value. */
#define CINDER_METAL_HIP_HOST_MALLOC_MAPPED 0x2u

struct cinder_metal_hip_fns {
	int (*host_malloc)(void **ptr, size_t size, unsigned int flags);
	int (*host_get_device_pointer)(void **dev_ptr, void *host_ptr, unsigned int flags);
	int (*host_free)(void *ptr);
};

struct cinder_metal_hip_backing {
	int (*host_free)(void *ptr);
};

static inline void cinder_metal_hip_backing_free_(void *backing_ctx,
						  void *cpu_ptr,
						  size_t size)
{
	struct cinder_metal_hip_backing *closure =
		(struct cinder_metal_hip_backing *)backing_ctx;
	(void)size;
	if (closure) {
		if (closure->host_free && cpu_ptr)
			(void)closure->host_free(cpu_ptr);
		free(closure);
	}
}

/*
 * Allocate `size` bytes (rounded up to CINDER_METAL_PAGE_SIZE) via HIP
 * host-mapped GTT memory and wrap it into a cinder_metal_buf_t.
 *
 * Returns 0 on success or negative errno (-EINVAL, -ENOMEM, -EIO, -EXDEV, ...).
 * On any error, the HIP allocation and internal closure are freed immediately.
 */
static inline int cinder_metal_hip_alloc(cinder_metal_ctx_t *ctx,
					 const struct cinder_metal_hip_fns *fns,
					 size_t size,
					 uint32_t metal_flags,
					 cinder_metal_buf_t **out_buf)
{
	const size_t page_mask = (size_t)(CINDER_METAL_PAGE_SIZE - 1u);
	size_t aligned;
	struct cinder_metal_hip_backing *closure;
	void *cpu_ptr = NULL;
	void *dev_ptr = NULL;
	int rc;

	if (out_buf)
		*out_buf = NULL;

	if (!ctx || !fns || !fns->host_malloc || !fns->host_get_device_pointer ||
	    !fns->host_free || !out_buf || size == 0u ||
	    size > SIZE_MAX - page_mask) {
		return -EINVAL;
	}

	aligned = (size + page_mask) & ~page_mask;

	closure = (struct cinder_metal_hip_backing *)malloc(sizeof(*closure));
	if (!closure)
		return -ENOMEM;
	closure->host_free = fns->host_free;

	if (fns->host_malloc(&cpu_ptr, aligned, CINDER_METAL_HIP_HOST_MALLOC_MAPPED) != 0 ||
	    !cpu_ptr) {
		free(closure);
		return -ENOMEM;
	}

	if (fns->host_get_device_pointer(&dev_ptr, cpu_ptr, 0u) != 0 || !dev_ptr) {
		(void)fns->host_free(cpu_ptr);
		free(closure);
		return -EIO;
	}

	rc = cinder_metal_buf_wrap(ctx,
				   cpu_ptr,
				   (uint64_t)(uintptr_t)dev_ptr,
				   aligned,
				   metal_flags,
				   cinder_metal_hip_backing_free_,
				   closure,
				   out_buf);
	if (rc != 0) {
		(void)fns->host_free(cpu_ptr);
		free(closure);
		return rc;
	}

	return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* CINDER_METAL_HIP_H */
