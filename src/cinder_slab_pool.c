/*
 * Cinder: cinder_slab_pool.c
 *
 * Stateful DART Slab Pool implementation: best-fit suballocator with
 * VA+IOVA-contiguous coalescing, serialized concurrent dynamic growth,
 * VA->slab lookup, DMA address-width check, and complete teardown.
 */

#include "cinder_slab_pool.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

struct slab_block {
	uint8_t           *cpu;
	uint64_t           iova;
	size_t             size;
	uint32_t           slab_id;
	bool               used;
	struct slab_block *next;
	struct slab_block *prev;
};

struct cinder_slab_pool {
	pthread_mutex_t                  dma_lock;
	pthread_mutex_t                  grow_lock;
	struct cinder_slab_allocator_ops ops;
	size_t                           page_size;
	size_t                           default_slab_size;
	size_t                           max_slab_count;
	bool                             verbose;

	struct cinder_slab_backing       slabs[CINDER_SLAB_MAX_SLABS];
	size_t                           slab_count;
	struct slab_block               *blocks;

	uint64_t                         pool_bytes;
	uint64_t                         used_bytes;
	uint64_t                         peak_bytes;
	uint64_t                         alloc_count;
	uint64_t                         free_count;
	uint64_t                         max_iova_end;
};

static bool is_power_of_two(size_t v)
{
	return v != 0 && (v & (v - 1u)) == 0;
}

static bool align_up_checked(size_t v, size_t align, size_t *out)
{
	if (v > SIZE_MAX - (align - 1u))
		return false;
	*out = (v + align - 1u) & ~(align - 1u);
	return true;
}

static void release_backing(const struct cinder_slab_allocator_ops *ops,
			    const struct cinder_slab_backing *slab)
{
	if (!slab)
		return;
	if (ops && ops->release_slab) {
		ops->release_slab(ops->ctx, slab);
		return;
	}
	if (slab->cpu_base && slab->size > 0)
		munmap(slab->cpu_base, slab->size);
	if (slab->shm_fd >= 0)
		close(slab->shm_fd);
}

static struct slab_block *find_best_fit_locked(struct cinder_slab_pool *pool, size_t need)
{
	struct slab_block *best = NULL;
	for (struct slab_block *b = pool->blocks; b; b = b->next) {
		if (b->used || b->size < need)
			continue;
		if (!best || b->size < best->size)
			best = b;
	}
	return best;
}

/*
 * Request a new slab from the backing adapter and atomically install it plus
 * all of its free extents. On any validation or allocation failure, roll back
 * completely and release the backing slab without mutating pool state.
 * When max_seg_added is non-NULL, outputs the largest single usable segment
 * installed by this slab.
 */
static int add_slab(struct cinder_slab_pool *pool, size_t requested_bytes,
		    size_t *max_seg_added)
{
	pthread_mutex_lock(&pool->dma_lock);
	bool full = (pool->slab_count >= pool->max_slab_count);
	pthread_mutex_unlock(&pool->dma_lock);
	if (full)
		return -1;

	size_t slab_size = 0;
	if (!align_up_checked(requested_bytes, pool->page_size, &slab_size))
		return -1;
	if (slab_size < 2u * pool->page_size)
		slab_size = 2u * pool->page_size;

	struct cinder_slab_backing backing;
	memset(&backing, 0, sizeof(backing));
	backing.shm_fd = -1;

	if (pool->ops.alloc_slab(pool->ops.ctx, slab_size, &backing) != 0)
		return -1;

	struct slab_block *new_nodes[CINDER_SLAB_MAX_SEGMENTS];
	size_t nvalid = 0;
	size_t off = 0;
	uint64_t added_bytes = 0;
	uint64_t max_end = 0;
	size_t max_seg = 0;

	if (!backing.cpu_base || backing.size == 0 ||
	    backing.nsegments == 0 || backing.nsegments > CINDER_SLAB_MAX_SEGMENTS) {
		if (pool->verbose) {
			fprintf(stderr,
				"[cinder] slab adapter returned invalid slab (base=%p size=%zu nseg=%zu)\n",
				(void *)backing.cpu_base, backing.size, backing.nsegments);
		}
		goto err;
	}

	/* Build all free-extent nodes up front before mutating pool state */
	for (size_t i = 0; i < backing.nsegments; i++) {
		uint64_t iova = backing.segments[i].iova;
		uint64_t len  = backing.segments[i].len;
		if (len == 0)
			break;
		if (len > (uint64_t)(backing.size - off))
			break;
		if (iova > UINT64_MAX - len)
			goto err;

		struct slab_block *b = (struct slab_block *)calloc(1, sizeof(*b));
		if (!b)
			goto err;

		b->cpu  = backing.cpu_base + off;
		b->iova = iova;
		b->size = (size_t)len;
		b->used = false;
		new_nodes[nvalid++] = b;

		added_bytes += len;
		if (iova + len > max_end)
			max_end = iova + len;
		if ((size_t)len > max_seg)
			max_seg = (size_t)len;
		off += (size_t)len;
	}

	if (nvalid == 0) {
		if (pool->verbose)
			fprintf(stderr, "[cinder] slab adapter returned 0 usable DMA segments\n");
		goto err;
	}

	pthread_mutex_lock(&pool->dma_lock);
	if (pool->slab_count >= pool->max_slab_count) {
		pthread_mutex_unlock(&pool->dma_lock);
		goto err;
	}

	size_t slab_id = pool->slab_count;
	pool->slabs[slab_id] = backing;
	pool->slab_count++;

	for (size_t k = 0; k < nvalid; k++) {
		struct slab_block *b = new_nodes[k];
		b->slab_id = (uint32_t)slab_id;
		b->next = pool->blocks;
		if (pool->blocks)
			pool->blocks->prev = b;
		pool->blocks = b;
		if (pool->verbose) {
			fprintf(stderr,
				"[cinder] DART slab #%zu seg %zu: cpu=%p iova=0x%012llx len=%llu MiB\n",
				slab_id, k, (void *)b->cpu,
				(unsigned long long)b->iova,
				(unsigned long long)(b->size >> 20));
		}
	}
	pool->pool_bytes += added_bytes;
	if (max_end > pool->max_iova_end)
		pool->max_iova_end = max_end;
	pthread_mutex_unlock(&pool->dma_lock);

	if (max_seg_added)
		*max_seg_added = max_seg;
	return 0;

err:
	for (size_t k = 0; k < nvalid; k++)
		free(new_nodes[k]);
	release_backing(&pool->ops, &backing);
	return -1;
}

int cinder_slab_pool_create(const struct cinder_slab_pool_config *cfg,
			    const struct cinder_slab_allocator_ops *ops,
			    struct cinder_slab_pool **out)
{
	if (!ops || !ops->alloc_slab || !out)
		return -1;
	*out = NULL;

	size_t page_size = (cfg && cfg->page_size) ? cfg->page_size : CINDER_SLAB_PAGE_SIZE;
	if (!is_power_of_two(page_size))
		return -1;

	size_t initial_slabs = (cfg && cfg->initial_slabs) ? cfg->initial_slabs : 4u;
	if (initial_slabs > CINDER_SLAB_MAX_SLABS)
		initial_slabs = CINDER_SLAB_MAX_SLABS;

	size_t max_slabs = (cfg && cfg->max_slabs) ? cfg->max_slabs : initial_slabs;
	if (max_slabs < initial_slabs)
		max_slabs = initial_slabs;
	if (max_slabs > CINDER_SLAB_MAX_SLABS)
		max_slabs = CINDER_SLAB_MAX_SLABS;

	size_t slab_size = (cfg && cfg->slab_size_bytes) ? cfg->slab_size_bytes : (64ULL << 20);

	struct cinder_slab_pool *pool = (struct cinder_slab_pool *)calloc(1, sizeof(*pool));
	if (!pool)
		return -1;

	if (pthread_mutex_init(&pool->dma_lock, NULL) != 0) {
		free(pool);
		return -1;
	}
	if (pthread_mutex_init(&pool->grow_lock, NULL) != 0) {
		pthread_mutex_destroy(&pool->dma_lock);
		free(pool);
		return -1;
	}

	pool->ops               = *ops;
	pool->page_size         = page_size;
	pool->default_slab_size = slab_size;
	pool->max_slab_count    = max_slabs;
	pool->verbose           = cfg ? cfg->verbose : false;

	for (size_t i = 0; i < initial_slabs; i++) {
		if (add_slab(pool, slab_size, NULL) != 0) {
			if (pool->verbose) {
				fprintf(stderr,
					"[cinder] Failed to allocate DART slab %zu/%zu\n",
					i, initial_slabs);
			}
			if (i == 0) {
				cinder_slab_pool_destroy(pool);
				return -1;
			}
			break;
		}
	}

	*out = pool;
	return 0;
}

void cinder_slab_pool_destroy(struct cinder_slab_pool *pool)
{
	if (!pool)
		return;

	struct slab_block *cur = pool->blocks;
	while (cur) {
		struct slab_block *next = cur->next;
		free(cur);
		cur = next;
	}
	pool->blocks = NULL;

	for (size_t i = 0; i < pool->slab_count; i++)
		release_backing(&pool->ops, &pool->slabs[i]);
	pool->slab_count = 0;

	pthread_mutex_destroy(&pool->grow_lock);
	pthread_mutex_destroy(&pool->dma_lock);
	free(pool);
}

static int claim_block_locked(struct cinder_slab_pool *pool,
			      struct slab_block *best, size_t need,
			      void **cpu_addr, uint64_t *iova)
{
	if (best->size > need) {
		struct slab_block *rem = (struct slab_block *)calloc(1, sizeof(*rem));
		if (!rem)
			return -1;
		rem->cpu     = best->cpu + need;
		rem->iova    = best->iova + need;
		rem->size    = best->size - need;
		rem->slab_id = best->slab_id;
		rem->used    = false;
		rem->prev    = best;
		rem->next    = best->next;
		if (best->next)
			best->next->prev = rem;
		best->next = rem;
		best->size = need;
	}

	best->used = true;
	pool->used_bytes += need;
	if (pool->used_bytes > pool->peak_bytes)
		pool->peak_bytes = pool->used_bytes;
	pool->alloc_count++;
	*cpu_addr = best->cpu;
	*iova = best->iova;
	return 0;
}

/*
 * Attempt to claim an existing free extent under dma_lock without zeroing.
 * Returns:  1 if claimed (caller exclusively owns *cpu_addr and must zero it),
 *           0 if no free extent fits,
 *          -1 on internal metadata allocation failure.
 */
static int try_claim_existing(struct cinder_slab_pool *pool, size_t need,
			      void **cpu_addr, uint64_t *iova)
{
	pthread_mutex_lock(&pool->dma_lock);
	struct slab_block *best = find_best_fit_locked(pool, need);
	if (!best) {
		pthread_mutex_unlock(&pool->dma_lock);
		return 0;
	}
	int rc = claim_block_locked(pool, best, need, cpu_addr, iova);
	pthread_mutex_unlock(&pool->dma_lock);
	return (rc == 0) ? 1 : -1;
}

int cinder_slab_pool_alloc(struct cinder_slab_pool *pool, size_t size,
			   void **cpu_addr, uint64_t *iova)
{
	if (!pool || size == 0 || !cpu_addr || !iova)
		return -1;

	size_t need = 0;
	if (!align_up_checked(size, pool->page_size, &need))
		return -1;

	void *claimed_cpu = NULL;
	uint64_t claimed_iova = 0;

	/* Fast path: satisfy from existing free extents without taking grow_lock */
	int rc = try_claim_existing(pool, need, &claimed_cpu, &claimed_iova);
	if (rc > 0)
		goto done;
	if (rc < 0)
		return -1;

	/* Slow path: serialize dynamic slab growth; bail if a new slab cannot fit need */
	pthread_mutex_lock(&pool->grow_lock);
	for (;;) {
		rc = try_claim_existing(pool, need, &claimed_cpu, &claimed_iova);
		if (rc != 0) {
			pthread_mutex_unlock(&pool->grow_lock);
			if (rc > 0)
				goto done;
			return -1;
		}

		pthread_mutex_lock(&pool->dma_lock);
		size_t cur_slabs = pool->slab_count;
		size_t max_slabs = pool->max_slab_count;
		uint64_t used_now = pool->used_bytes;
		uint64_t pool_now = pool->pool_bytes;
		size_t grow_sz = (need > pool->default_slab_size) ? need : pool->default_slab_size;
		pthread_mutex_unlock(&pool->dma_lock);

		size_t max_seg_added = 0;
		if (cur_slabs >= max_slabs ||
		    add_slab(pool, grow_sz, &max_seg_added) != 0 ||
		    max_seg_added < need) {
			if (pool->verbose) {
				fprintf(stderr,
					"[cinder] DART slab OOM: requested=%zu (used=%llu / pool=%llu, slabs=%zu/%zu, max_seg=%zu)\n",
					need, (unsigned long long)used_now,
					(unsigned long long)pool_now, cur_slabs, max_slabs,
					max_seg_added);
			}
			pthread_mutex_unlock(&pool->grow_lock);
			return -1;
		}
	}

done:
	/* Block is exclusively owned; zero outside dma_lock and grow_lock */
	memset(claimed_cpu, 0, need);
	*cpu_addr = claimed_cpu;
	*iova = claimed_iova;
	return 0;
}

static void coalesce_with_next_locked(struct slab_block *a)
{
	if (!a || !a->next)
		return;
	struct slab_block *n = a->next;
	if (a->used || n->used)
		return;
	if (a->slab_id != n->slab_id)
		return;
	if (a->cpu + a->size != n->cpu || a->iova + a->size != n->iova)
		return;

	a->size += n->size;
	a->next = n->next;
	if (n->next)
		n->next->prev = a;
	free(n);
}

int cinder_slab_pool_free(struct cinder_slab_pool *pool, void *cpu_addr)
{
	if (!pool || !cpu_addr)
		return -1;

	pthread_mutex_lock(&pool->dma_lock);
	struct slab_block *b = NULL;
	for (struct slab_block *cur = pool->blocks; cur; cur = cur->next) {
		if (cur->cpu == (uint8_t *)cpu_addr && cur->used) {
			b = cur;
			break;
		}
	}
	if (!b) {
		pthread_mutex_unlock(&pool->dma_lock);
		return -1;
	}

	b->used = false;
	pool->used_bytes -= b->size;
	pool->free_count++;

	coalesce_with_next_locked(b);
	coalesce_with_next_locked(b->prev);

	pthread_mutex_unlock(&pool->dma_lock);
	return 0;
}

int cinder_slab_pool_va_to_slab(struct cinder_slab_pool *pool, const void *va,
				uint32_t *slab_id, uint64_t *slab_off,
				uint64_t *slab_rem)
{
	if (!pool || !va)
		return -1;

	uintptr_t p = (uintptr_t)va;
	pthread_mutex_lock(&pool->dma_lock);
	for (size_t i = 0; i < pool->slab_count; i++) {
		uintptr_t base = (uintptr_t)pool->slabs[i].cpu_base;
		size_t sz = pool->slabs[i].size;
		if (p >= base && (size_t)(p - base) < sz) {
			uint64_t off = (uint64_t)(p - base);
			if (slab_id)
				*slab_id = (uint32_t)i;
			if (slab_off)
				*slab_off = off;
			if (slab_rem)
				*slab_rem = (uint64_t)sz - off;
			pthread_mutex_unlock(&pool->dma_lock);
			return 0;
		}
	}
	pthread_mutex_unlock(&pool->dma_lock);
	return -1;
}

int cinder_slab_pool_slab_fd(struct cinder_slab_pool *pool, uint32_t slab_id,
			     size_t *slab_size)
{
	if (!pool)
		return -1;

	pthread_mutex_lock(&pool->dma_lock);
	if (slab_id >= pool->slab_count) {
		pthread_mutex_unlock(&pool->dma_lock);
		return -1;
	}
	int fd = pool->slabs[slab_id].shm_fd;
	if (slab_size)
		*slab_size = pool->slabs[slab_id].size;
	pthread_mutex_unlock(&pool->dma_lock);
	return fd;
}

int cinder_slab_pool_supports_bits(struct cinder_slab_pool *pool, unsigned int bits)
{
	if (bits >= 64u)
		return 1;
	if (!pool || bits == 0u)
		return 0;

	pthread_mutex_lock(&pool->dma_lock);
	uint64_t max_end = pool->max_iova_end;
	pthread_mutex_unlock(&pool->dma_lock);

	uint64_t limit = 1ULL << bits;
	return (max_end > 0 && max_end <= limit) ? 1 : 0;
}

void cinder_slab_pool_get_stats(struct cinder_slab_pool *pool,
				struct cinder_slab_pool_stats *out)
{
	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	if (!pool)
		return;

	pthread_mutex_lock(&pool->dma_lock);
	out->pool_bytes     = pool->pool_bytes;
	out->used_bytes     = pool->used_bytes;
	out->peak_bytes     = pool->peak_bytes;
	out->alloc_count    = pool->alloc_count;
	out->free_count     = pool->free_count;
	out->slab_count     = pool->slab_count;
	out->max_slab_count = pool->max_slab_count;
	out->max_iova_end   = pool->max_iova_end;
	pthread_mutex_unlock(&pool->dma_lock);
}
