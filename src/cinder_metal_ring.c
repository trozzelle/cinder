/*
 * Cinder Stage 2a: cinder_metal_ring.c
 *
 * Pure-C11 cross-GPU N-slot FIFO handoff ring with ARM64 outer-shareable
 * coherence barriers (dmb oshst / dmb oshld) and injected buffer ops.
 *
 * Zero Metal, HIP, HSA, or mac_linuxgpu dependencies.
 */

#include "cinder_metal_ring.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct cinder_metal_ring_slot_entry {
	enum cinder_metal_slot_state state;
	size_t   byte_offset;
	size_t   payload_bytes;
	uint64_t seq;
	uint64_t tag;
	uint32_t direction;
};

struct cinder_metal_ring {
	pthread_mutex_t mu;
	pthread_cond_t  not_full;
	pthread_cond_t  not_empty;

	uint32_t slot_count;
	size_t   slot_stride;
	size_t   arena_size;

	struct cinder_metal_ring_ops ops;
	bool     has_ops;
	void    *ops_ctx;

	uint32_t write_head;
	uint32_t read_head;
	uint32_t free_count;
	uint32_t ready_count;
	uint64_t next_seq;

	struct cinder_metal_ring_slot_entry slots[CINDER_METAL_RING_MAX_SLOTS];
};

void cinder_metal_barrier_publish(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshst" ::: "memory");
#else
	atomic_thread_fence(memory_order_release);
#endif
}

void cinder_metal_barrier_acquire(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshld" ::: "memory");
#else
	atomic_thread_fence(memory_order_acquire);
#endif
}

static int compute_deadline_realtime(uint64_t timeout_ns, struct timespec *out_ts)
{
	struct timespec now;
	if (clock_gettime(CLOCK_REALTIME, &now) != 0)
		return -errno;

	uint64_t add_sec  = timeout_ns / 1000000000ULL;
	uint64_t add_nsec = timeout_ns % 1000000000ULL;
	uint64_t total_nsec = (uint64_t)now.tv_nsec + add_nsec;
	add_sec += total_nsec / 1000000000ULL;
	total_nsec %= 1000000000ULL;

	/*
	 * Cap relative wait to 10 years so neither time_t nor the Darwin kernel's
	 * internal uint64_t nanosecond conversion can overflow.
	 */
	const uint64_t max_add_sec = 315360000ULL;
	if (add_sec > max_add_sec) {
		add_sec    = max_add_sec;
		total_nsec = 0ULL;
	}

	out_ts->tv_sec  = now.tv_sec + (time_t)add_sec;
	out_ts->tv_nsec = (long)total_nsec;
	return 0;
}

int cinder_metal_ring_create(uint32_t slot_count,
			     size_t slot_stride,
			     size_t arena_size,
			     const struct cinder_metal_ring_ops *ops,
			     void *ops_ctx,
			     cinder_metal_ring_t **out_ring)
{
	if (!out_ring)
		return -EINVAL;
	*out_ring = NULL;

	if (slot_count < 1u || slot_count > CINDER_METAL_RING_MAX_SLOTS)
		return -EINVAL;
	if (slot_stride == 0u || (slot_stride & (CINDER_METAL_PAGE_SIZE - 1u)) != 0u)
		return -EINVAL;
	if (slot_stride > arena_size / (size_t)slot_count)
		return -EINVAL;

	struct cinder_metal_ring *ring = calloc(1u, sizeof(*ring));
	if (!ring)
		return -ENOMEM;

	int rc = pthread_mutex_init(&ring->mu, NULL);
	if (rc != 0) {
		free(ring);
		return -rc;
	}
	rc = pthread_cond_init(&ring->not_full, NULL);
	if (rc != 0) {
		pthread_mutex_destroy(&ring->mu);
		free(ring);
		return -rc;
	}
	rc = pthread_cond_init(&ring->not_empty, NULL);
	if (rc != 0) {
		pthread_cond_destroy(&ring->not_full);
		pthread_mutex_destroy(&ring->mu);
		free(ring);
		return -rc;
	}

	ring->slot_count  = slot_count;
	ring->slot_stride = slot_stride;
	ring->arena_size  = arena_size;
	ring->write_head  = 0u;
	ring->read_head   = 0u;
	ring->free_count  = slot_count;
	ring->ready_count = 0u;
	ring->next_seq    = 0u;

	for (uint32_t i = 0u; i < slot_count; i++) {
		ring->slots[i].state       = CINDER_METAL_SLOT_FREE;
		ring->slots[i].byte_offset = (size_t)i * slot_stride;
	}

	if (ops) {
		ring->ops     = *ops;
		ring->has_ops = true;
		ring->ops_ctx = ops_ctx;

		if (ring->ops.retain) {
			rc = ring->ops.retain(ring->ops_ctx);
			if (rc != 0) {
				pthread_cond_destroy(&ring->not_empty);
				pthread_cond_destroy(&ring->not_full);
				pthread_mutex_destroy(&ring->mu);
				free(ring);
				return rc;
			}
		}
	}

	*out_ring = ring;
	return 0;
}

int cinder_metal_ring_destroy(cinder_metal_ring_t *ring)
{
	if (!ring)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	for (uint32_t i = 0u; i < ring->slot_count; i++) {
		if (ring->slots[i].state != CINDER_METAL_SLOT_FREE) {
			pthread_mutex_unlock(&ring->mu);
			return -EBUSY;
		}
	}
	pthread_mutex_unlock(&ring->mu);

	pthread_cond_destroy(&ring->not_empty);
	pthread_cond_destroy(&ring->not_full);
	pthread_mutex_destroy(&ring->mu);

	if (ring->has_ops && ring->ops.release)
		ring->ops.release(ring->ops_ctx);

	free(ring);
	return 0;
}

int cinder_metal_ring_reset(cinder_metal_ring_t *ring)
{
	if (!ring)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	for (uint32_t i = 0u; i < ring->slot_count; i++) {
		ring->slots[i].state         = CINDER_METAL_SLOT_FREE;
		ring->slots[i].byte_offset   = (size_t)i * ring->slot_stride;
		ring->slots[i].payload_bytes = 0u;
		ring->slots[i].seq           = 0u;
		ring->slots[i].tag           = 0u;
		ring->slots[i].direction     = 0u;
	}
	ring->write_head  = 0u;
	ring->read_head   = 0u;
	ring->free_count  = ring->slot_count;
	ring->ready_count = 0u;

	pthread_cond_broadcast(&ring->not_full);
	pthread_cond_broadcast(&ring->not_empty);
	pthread_mutex_unlock(&ring->mu);
	return 0;
}

int cinder_metal_ring_acquire_write(cinder_metal_ring_t *ring,
				    uint64_t timeout_ns,
				    struct cinder_metal_ring_slot *out_slot)
{
	if (!ring || !out_slot)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);

	if (ring->slots[ring->write_head].state != CINDER_METAL_SLOT_FREE) {
		if (timeout_ns == 0u) {
			pthread_mutex_unlock(&ring->mu);
			return -EAGAIN;
		}
		if (timeout_ns == UINT64_MAX) {
			while (ring->slots[ring->write_head].state != CINDER_METAL_SLOT_FREE)
				pthread_cond_wait(&ring->not_full, &ring->mu);
		} else {
			struct timespec deadline;
			int rc = compute_deadline_realtime(timeout_ns, &deadline);
			if (rc != 0) {
				pthread_mutex_unlock(&ring->mu);
				return rc;
			}
			while (ring->slots[ring->write_head].state != CINDER_METAL_SLOT_FREE) {
				rc = pthread_cond_timedwait(&ring->not_full, &ring->mu, &deadline);
				if (ring->slots[ring->write_head].state == CINDER_METAL_SLOT_FREE)
					break;
				if (rc == ETIMEDOUT) {
					pthread_mutex_unlock(&ring->mu);
					return -ETIMEDOUT;
				}
				if (rc != 0 && rc != EINTR) {
					pthread_mutex_unlock(&ring->mu);
					return -rc;
				}
			}
		}
	}

	uint32_t idx = ring->write_head;
	struct cinder_metal_ring_slot_entry *entry = &ring->slots[idx];
	entry->state         = CINDER_METAL_SLOT_PRODUCER_WRITING;
	entry->payload_bytes = 0u;
	entry->seq           = 0u;
	entry->tag           = 0u;
	entry->direction     = 0u;

	ring->write_head = (idx + 1u) % ring->slot_count;
	ring->free_count--;

	out_slot->slot_index    = idx;
	out_slot->byte_offset   = entry->byte_offset;
	out_slot->capacity      = ring->slot_stride;
	out_slot->payload_bytes = 0u;
	out_slot->seq           = 0u;
	out_slot->tag           = 0u;
	out_slot->direction     = 0u;

	pthread_mutex_unlock(&ring->mu);
	return 0;
}

int cinder_metal_ring_publish(cinder_metal_ring_t *ring,
			      uint32_t slot_index,
			      size_t payload_bytes,
			      uint32_t direction,
			      uint64_t tag)
{
	if (!ring)
		return -EINVAL;
	if (slot_index >= ring->slot_count)
		return -EINVAL;
	if (payload_bytes > ring->slot_stride)
		return -EINVAL;
	if (direction != CINDER_METAL_DIR_METAL_TO_R9700 &&
	    direction != CINDER_METAL_DIR_R9700_TO_METAL)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	if (ring->slots[slot_index].state != CINDER_METAL_SLOT_PRODUCER_WRITING) {
		pthread_mutex_unlock(&ring->mu);
		return -EINVAL;
	}
	size_t byte_offset = ring->slots[slot_index].byte_offset;
	int (*sync_fn)(void *, uint32_t, size_t, size_t) =
		ring->has_ops ? ring->ops.sync : NULL;
	void *sync_ctx = ring->ops_ctx;
	pthread_mutex_unlock(&ring->mu);

	/* Run buffer sync outside mutex so staged copies never block peer thread. */
	if (sync_fn) {
		int rc = sync_fn(sync_ctx, direction, byte_offset, payload_bytes);
		if (rc != 0)
			return rc;
	}

	cinder_metal_barrier_publish();

	pthread_mutex_lock(&ring->mu);
	if (ring->slots[slot_index].state != CINDER_METAL_SLOT_PRODUCER_WRITING) {
		pthread_mutex_unlock(&ring->mu);
		return -EINVAL;
	}

	ring->next_seq++;
	ring->slots[slot_index].seq           = ring->next_seq;
	ring->slots[slot_index].payload_bytes = payload_bytes;
	ring->slots[slot_index].direction     = direction;
	ring->slots[slot_index].tag           = tag;
	ring->slots[slot_index].state         = CINDER_METAL_SLOT_READY;
	ring->ready_count++;

	pthread_cond_broadcast(&ring->not_empty);
	pthread_mutex_unlock(&ring->mu);
	return 0;
}

int cinder_metal_ring_acquire_read(cinder_metal_ring_t *ring,
				   uint64_t timeout_ns,
				   struct cinder_metal_ring_slot *out_slot)
{
	if (!ring || !out_slot)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);

	if (ring->slots[ring->read_head].state != CINDER_METAL_SLOT_READY) {
		if (timeout_ns == 0u) {
			pthread_mutex_unlock(&ring->mu);
			return -EAGAIN;
		}
		if (timeout_ns == UINT64_MAX) {
			while (ring->slots[ring->read_head].state != CINDER_METAL_SLOT_READY)
				pthread_cond_wait(&ring->not_empty, &ring->mu);
		} else {
			struct timespec deadline;
			int rc = compute_deadline_realtime(timeout_ns, &deadline);
			if (rc != 0) {
				pthread_mutex_unlock(&ring->mu);
				return rc;
			}
			while (ring->slots[ring->read_head].state != CINDER_METAL_SLOT_READY) {
				rc = pthread_cond_timedwait(&ring->not_empty, &ring->mu, &deadline);
				if (ring->slots[ring->read_head].state == CINDER_METAL_SLOT_READY)
					break;
				if (rc == ETIMEDOUT) {
					pthread_mutex_unlock(&ring->mu);
					return -ETIMEDOUT;
				}
				if (rc != 0 && rc != EINTR) {
					pthread_mutex_unlock(&ring->mu);
					return -rc;
				}
			}
		}
	}

	uint32_t idx = ring->read_head;
	struct cinder_metal_ring_slot_entry *entry = &ring->slots[idx];
	entry->state = CINDER_METAL_SLOT_CONSUMER_READING;

	out_slot->slot_index    = idx;
	out_slot->byte_offset   = entry->byte_offset;
	out_slot->capacity      = ring->slot_stride;
	out_slot->payload_bytes = entry->payload_bytes;
	out_slot->seq           = entry->seq;
	out_slot->tag           = entry->tag;
	out_slot->direction     = entry->direction;

	ring->read_head = (idx + 1u) % ring->slot_count;
	ring->ready_count--;

	pthread_mutex_unlock(&ring->mu);

	cinder_metal_barrier_acquire();
	return 0;
}

int cinder_metal_ring_release_read(cinder_metal_ring_t *ring, uint32_t slot_index)
{
	if (!ring)
		return -EINVAL;
	if (slot_index >= ring->slot_count)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	if (ring->slots[slot_index].state != CINDER_METAL_SLOT_CONSUMER_READING) {
		pthread_mutex_unlock(&ring->mu);
		return -EINVAL;
	}

	ring->slots[slot_index].state         = CINDER_METAL_SLOT_FREE;
	ring->slots[slot_index].payload_bytes = 0u;
	ring->slots[slot_index].seq           = 0u;
	ring->slots[slot_index].tag           = 0u;
	ring->slots[slot_index].direction     = 0u;
	ring->free_count++;

	pthread_cond_broadcast(&ring->not_full);
	pthread_mutex_unlock(&ring->mu);
	return 0;
}
