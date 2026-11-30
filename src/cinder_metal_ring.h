/*
 * Cinder Stage 2a: cinder_metal_ring.h
 *
 * Pure-C11 cross-GPU N-slot FIFO handoff ring with ARM64 outer-shareable
 * coherence barriers (dmb oshst / dmb oshld) and injected buffer ops.
 *
 * Zero Metal, HIP, HSA, or mac_linuxgpu dependencies — compiles standalone
 * under ASan/UBSan/TSan.
 */
#ifndef CINDER_METAL_RING_H
#define CINDER_METAL_RING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CINDER_METAL_PAGE_SIZE      16384u
#define CINDER_METAL_RING_MAX_SLOTS 16u

enum cinder_metal_dir {
	CINDER_METAL_DIR_METAL_TO_R9700 = 1u,
	CINDER_METAL_DIR_R9700_TO_METAL = 2u,
};

enum cinder_metal_slot_state {
	CINDER_METAL_SLOT_FREE             = 0u,
	CINDER_METAL_SLOT_PRODUCER_WRITING = 1u,
	CINDER_METAL_SLOT_READY            = 2u,
	CINDER_METAL_SLOT_CONSUMER_READING = 3u,
};

struct cinder_metal_ring_ops {
	int  (*retain)(void *ctx);
	void (*release)(void *ctx);
	int  (*sync)(void *ctx, uint32_t direction, size_t offset, size_t bytes);
};

struct cinder_metal_ring_slot {
	uint32_t slot_index;
	size_t   byte_offset;    /* 16 KiB-aligned offset inside backing arena */
	size_t   capacity;       /* slot stride in bytes */
	size_t   payload_bytes;  /* valid bytes published by producer */
	uint64_t seq;            /* monotonic publish sequence number (starts at 1) */
	uint64_t tag;            /* caller-defined metadata (layer_id, step, token_pos) */
	uint32_t direction;      /* enum cinder_metal_dir */
};

typedef struct cinder_metal_ring cinder_metal_ring_t;

/* ARM64 outer-shareable publish/acquire barriers (portable fallback off ARM64) */
void cinder_metal_barrier_publish(void);
void cinder_metal_barrier_acquire(void);

/*
 * Create a bounded FIFO handoff ring of `slot_count` (1..16) slots, each
 * `slot_stride` bytes (non-zero multiple of CINDER_METAL_PAGE_SIZE), inside an
 * arena of `arena_size` bytes. Optional `ops` is retained on create and
 * released on destroy.
 *
 * Returns 0 on success or negative errno (-EINVAL, -ENOMEM, or ops->retain error).
 */
int cinder_metal_ring_create(uint32_t slot_count,
			     size_t slot_stride,
			     size_t arena_size,
			     const struct cinder_metal_ring_ops *ops,
			     void *ops_ctx,
			     cinder_metal_ring_t **out_ring);

/*
 * Destroy a ring. Returns -EBUSY (without freeing or calling ops->release) if
 * any slot is not FREE. Call cinder_metal_ring_reset() first after both GPUs
 * are idle if abandoning unconsumed slots.
 */
int cinder_metal_ring_destroy(cinder_metal_ring_t *ring);

/* Reset all slots to FREE (caller guarantees both GPUs are idle). */
int cinder_metal_ring_reset(cinder_metal_ring_t *ring);

/*
 * Producer: claim next FREE slot in FIFO order (-> PRODUCER_WRITING).
 * timeout_ns == 0 returns -EAGAIN immediately if full; UINT64_MAX waits indefinitely.
 */
int cinder_metal_ring_acquire_write(cinder_metal_ring_t *ring,
				    uint64_t timeout_ns,
				    struct cinder_metal_ring_slot *out_slot);

/*
 * Producer: validate payload_bytes <= capacity and direction, invoke ops->sync
 * (if present), execute ARM64 publish barrier, transition PRODUCER_WRITING -> READY.
 * On ops->sync error, slot remains PRODUCER_WRITING.
 */
int cinder_metal_ring_publish(cinder_metal_ring_t *ring,
			      uint32_t slot_index,
			      size_t payload_bytes,
			      uint32_t direction,
			      uint64_t tag);

/*
 * Consumer: wait for next FIFO READY slot (-> CONSUMER_READING) and execute
 * ARM64 acquire barrier. timeout_ns == 0 returns -EAGAIN if empty.
 */
int cinder_metal_ring_acquire_read(cinder_metal_ring_t *ring,
				   uint64_t timeout_ns,
				   struct cinder_metal_ring_slot *out_slot);

/* Consumer: transition CONSUMER_READING -> FREE and wake waiting producers. */
int cinder_metal_ring_release_read(cinder_metal_ring_t *ring, uint32_t slot_index);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_METAL_RING_H */
