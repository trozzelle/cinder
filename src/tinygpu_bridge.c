/*
 * Cinder Stage 0: tinygpu_bridge.c
 *
 * Bridges mac_linuxgpu's LINUXU_DEXT_DK hardware seams (rt/dext_pci.h,
 * rt/dext_dma.h, rt/aperture.h, dext_mem_*, and rt_irq) onto the unmodified,
 * Apple-signed TinyGPU.app Unix socket server (`TinyGPU server <sock>`) in
 * plain macOS userspace — keeping SIP enabled.
 */

#include "cinder_wire.h"
#include "tinygpu_bridge.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <sys/ucontext.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <rt/aperture.h>
#include <rt/dext_dma.h>
#include <rt/dext_pci.h>

extern char **environ;

/* TinyGPU.app server.c wire protocol (verified against upstream) */
enum tinygpu_cmd {
	CMD_PROBE         = 0,
	CMD_MAP_BAR       = 1,
	CMD_MAP_SYSMEM_FD = 2,
	CMD_CFG_READ      = 3,
	CMD_CFG_WRITE     = 4,
	CMD_RESET         = 5,
	CMD_MMIO_READ     = 6,
	CMD_MMIO_WRITE    = 7,
	CMD_MAP_SYSMEM    = 8,
	CMD_SYSMEM_READ   = 9,
	CMD_SYSMEM_WRITE  = 10,
	CMD_RESIZE_BAR    = 11,
};

typedef struct __attribute__((packed)) {
	uint8_t  cmd;
	uint32_t dev_id;
	uint32_t bar;
	uint64_t arg0;
	uint64_t arg1;
	uint64_t arg2;
} tgpu_req_t;

typedef struct __attribute__((packed)) {
	uint8_t  status;
	uint64_t resp0;
	uint64_t resp1;
} tgpu_resp_t;

#define CINDER_PAGE_SIZE      16384ULL
#define CINDER_MAX_SLABS      16
CINDER_STATIC_ASSERT(CINDER_MAX_SLABS <= CINDER_MAX_WIRE_SLABS,
		     "CINDER_MAX_SLABS must not exceed CINDER_MAX_WIRE_SLABS");
#define CINDER_MAX_VMAPS      1024
#define CINDER_BAR0_SYNTH_VA  0x0000600000000000ULL
#define TINYGPU_BIN_PATH      "/Applications/TinyGPU.app/Contents/MacOS/TinyGPU"

/* Symbols provided by libmacamgdu-cinder.a */
extern int  rt_mmio_slot_info(uint32_t token, uint8_t *mem_index, uint64_t *size);
extern int  linuxu_rt_inject_irq(int vector);

/* ------------------------------------------------------------------------- */
/* POSIX replacements for the 4 DriverKit runtime calls left in linuxu       */
/* ------------------------------------------------------------------------- */

int IOSysCtlByName(const char *name, void *oldp, size_t *oldlenp,
		   void *newp, size_t newlen)
{
	return sysctlbyname(name, oldp, oldlenp, newp, newlen);
}

int IOThreadLocalStorageKeyCreate(uint64_t *key)
{
	pthread_key_t pk = 0;
	int rc = pthread_key_create(&pk, NULL);
	if (rc == 0 && key)
		*key = (uint64_t)pk;
	return rc;
}

void *IOThreadLocalStorageGet(uint64_t key)
{
	return pthread_getspecific((pthread_key_t)key);
}

int IOThreadLocalStorageSet(uint64_t key, const void *value)
{
	return pthread_setspecific((pthread_key_t)key, value);
}

/* ------------------------------------------------------------------------- */
/* Bridge state                                                              */
/* ------------------------------------------------------------------------- */

struct bar_info_rec {
	bool     present;
	uint8_t  type;
	uint64_t pci_base;
	uint64_t size;
};

struct dma_slab {
	uint8_t *cpu_base;
	size_t   size;
	int      shm_fd;
};

struct dma_block {
	uint8_t  *cpu;
	uint64_t  iova;
	size_t    size;
	bool      used;
	struct dma_block *next;
	struct dma_block *prev;
};

struct vmap_record {
	bool              in_use;
	mach_vm_address_t addr;
	mach_vm_size_t    size;
};

static pthread_mutex_t g_rpc_lock = PTHREAD_MUTEX_INITIALIZER;
static int             g_sock = -1;
static pid_t           g_server_pid = -1;
static char            g_sock_path[128];

static struct bar_info_rec g_bars[6];
static uint16_t g_vendor_id, g_device_id, g_subsys_vendor, g_subsys_device;
static uint32_t g_class_code;
static uint8_t  g_revision_id;
static int      g_transport_fault = DEXT_PCI_FAULT_NONE;
static uint64_t g_transport_fault_offset = 0;
static void   (*g_fault_hook)(int) = NULL;
static unsigned int g_dma_bits = 44;

/* DART slab allocator */
static pthread_mutex_t  g_dma_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t  g_slab_grow_lock = PTHREAD_MUTEX_INITIALIZER;
static struct dma_slab  g_slabs[CINDER_MAX_SLABS];
static size_t           g_slab_count = 0;
static size_t           g_max_slab_count = 0;
static size_t           g_default_slab_size = 64ULL << 20;
static struct dma_block *g_blocks = NULL;
static uint64_t         g_pool_bytes = 0;
static uint64_t         g_used_bytes = 0;
static uint64_t         g_peak_bytes = 0;
static uint64_t         g_alloc_count = 0;
static uint64_t         g_free_count = 0;
static uint64_t         g_max_iova_end = 0;

/* vmap tracker */
static pthread_mutex_t    g_vmap_lock = PTHREAD_MUTEX_INITIALIZER;
static struct vmap_record g_vmaps[CINDER_MAX_VMAPS];

/* IH-ring poller */
static pthread_t            g_irq_thread;
static atomic_bool          g_irq_running = false;
static unsigned int         g_irq_poll_us = 200;
static atomic_uint_fast64_t g_irq_ticks = 0;
static atomic_uint_fast64_t g_irq_handled = 0;
static atomic_uint_fast64_t g_bar0_trap_reads = 0;
static atomic_uint_fast64_t g_bar0_trap_writes = 0;

static inline size_t align_up(size_t n, size_t align)
{
	return (n + align - 1) & ~(align - 1);
}

/* ------------------------------------------------------------------------- */
/* Socket helpers                                                            */
/* ------------------------------------------------------------------------- */

static int send_all(int fd, const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;
	for (size_t off = 0; off < len; ) {
		ssize_t n = send(fd, p + off, len - off, 0);
		if (n <= 0) {
			if (n < 0 && errno == EINTR)
				continue;
			return -1;
		}
		off += (size_t)n;
	}
	return 0;
}

static int recv_all(int fd, void *buf, size_t len)
{
	uint8_t *p = (uint8_t *)buf;
	for (size_t off = 0; off < len; ) {
		ssize_t n = recv(fd, p + off, len - off, 0);
		if (n <= 0) {
			if (n < 0 && errno == EINTR)
				continue;
			return -1;
		}
		off += (size_t)n;
	}
	return 0;
}

static int recv_response_fd(int fd, tgpu_resp_t *resp, int *out_fd)
{
	if (out_fd)
		*out_fd = -1;
	uint8_t *dst = (uint8_t *)resp;
	size_t got = 0;
	while (got < sizeof(*resp)) {
		struct iovec iov = { dst + got, sizeof(*resp) - got };
		char cmsgbuf[CMSG_SPACE(sizeof(int))];
		struct msghdr msg = {0};
		msg.msg_iov = &iov;
		msg.msg_iovlen = 1;
		if (got == 0 && out_fd) {
			msg.msg_control = cmsgbuf;
			msg.msg_controllen = sizeof(cmsgbuf);
		}
		ssize_t n = recvmsg(fd, &msg, 0);
		if (n <= 0) {
			if (n < 0 && errno == EINTR)
				continue;
			return -1;
		}
		if (got == 0 && out_fd) {
			for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
				if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
					int rfd = -1;
					memcpy(&rfd, CMSG_DATA(cm), sizeof(int));
					*out_fd = rfd;
				}
			}
		}
		got += (size_t)n;
	}
	return 0;
}

static int rpc_call(const tgpu_req_t *req, tgpu_resp_t *resp, int *out_fd)
{
	pthread_mutex_lock(&g_rpc_lock);
	if (g_sock < 0) {
		pthread_mutex_unlock(&g_rpc_lock);
		return -1;
	}
	int rc = send_all(g_sock, req, sizeof(*req));
	if (rc == 0)
		rc = recv_response_fd(g_sock, resp, out_fd);
	pthread_mutex_unlock(&g_rpc_lock);
	if (rc != 0 || resp->status != 0)
		return -1;
	return 0;
}

static int rpc_mmio_read(uint32_t bar, uint64_t off, void *dst, size_t len)
{
	tgpu_req_t req = {
		.cmd = CMD_MMIO_READ,
		.bar = bar,
		.arg0 = off,
		.arg1 = len,
	};
	tgpu_resp_t resp = {0};
	pthread_mutex_lock(&g_rpc_lock);
	if (g_sock < 0) {
		pthread_mutex_unlock(&g_rpc_lock);
		return -1;
	}
	int rc = send_all(g_sock, &req, sizeof(req));
	if (rc == 0)
		rc = recv_response_fd(g_sock, &resp, NULL);
	if (rc == 0 && resp.status == 0)
		rc = recv_all(g_sock, dst, len);
	else
		rc = -1;
	pthread_mutex_unlock(&g_rpc_lock);
	return rc;
}

static int rpc_mmio_write(uint32_t bar, uint64_t off, const void *src, size_t len)
{
	tgpu_req_t req = {
		.cmd = CMD_MMIO_WRITE,
		.bar = bar,
		.arg0 = off,
		.arg1 = len,
	};
	pthread_mutex_lock(&g_rpc_lock);
	if (g_sock < 0) {
		pthread_mutex_unlock(&g_rpc_lock);
		return -1;
	}
	int rc = send_all(g_sock, &req, sizeof(req));
	if (rc == 0)
		rc = send_all(g_sock, src, len);
	pthread_mutex_unlock(&g_rpc_lock);
	return rc;
}

/* ------------------------------------------------------------------------- */
/* DART Slab Pool over CMD_MAP_SYSMEM_FD                                     */
/* ------------------------------------------------------------------------- */

static int add_free_extent_locked(uint8_t *cpu, uint64_t iova, size_t size)
{
	struct dma_block *b = calloc(1, sizeof(*b));
	if (!b)
		return -1;
	b->cpu = cpu;
	b->iova = iova;
	b->size = size;
	b->used = false;
	b->next = g_blocks;
	if (g_blocks)
		g_blocks->prev = b;
	g_blocks = b;
	g_pool_bytes += size;
	if (iova + size > g_max_iova_end)
		g_max_iova_end = iova + size;
	return 0;
}

static int allocate_dart_slab(size_t slab_size)
{
	pthread_mutex_lock(&g_dma_lock);
	bool full = (g_slab_count >= CINDER_MAX_SLABS);
	pthread_mutex_unlock(&g_dma_lock);
	if (full)
		return -1;
	slab_size = align_up(slab_size, CINDER_PAGE_SIZE);
	if (slab_size < 2 * CINDER_PAGE_SIZE)
		slab_size = 2 * CINDER_PAGE_SIZE;

	tgpu_req_t req = {
		.cmd  = CMD_MAP_SYSMEM_FD,
		.arg0 = slab_size,
		.arg1 = 0,
	};
	tgpu_resp_t resp = {0};
	int shm_fd = -1;
	if (rpc_call(&req, &resp, &shm_fd) != 0 || shm_fd < 0) {
		fprintf(stderr, "[cinder] CMD_MAP_SYSMEM_FD(%zu MiB) failed\n",
			slab_size >> 20);
		if (shm_fd >= 0)
			close(shm_fd);
		return -1;
	}

	size_t mapped_sz = (size_t)resp.resp0;
	void *ptr = mmap(NULL, mapped_sz, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
	if (ptr == MAP_FAILED) {
		perror("[cinder] mmap(sysmem shm_fd)");
		close(shm_fd);
		return -1;
	}

	uint8_t *base = (uint8_t *)ptr;
	/* server.c copies PrepareDMA's [iova0, len0, ..., 0, 0] to offset 0 */
	uint64_t segs[64];
	memcpy(segs, base, sizeof(segs));
	memset(base, 0, CINDER_PAGE_SIZE);

	size_t off = 0;
	unsigned seg_idx = 0;
	pthread_mutex_lock(&g_dma_lock);
	if (g_slab_count >= CINDER_MAX_SLABS) {
		pthread_mutex_unlock(&g_dma_lock);
		munmap(base, mapped_sz);
		close(shm_fd);
		return -1;
	}
	size_t slab_id = g_slab_count;
	g_slabs[slab_id].cpu_base = base;
	g_slabs[slab_id].size     = mapped_sz;
	g_slabs[slab_id].shm_fd   = shm_fd;
	g_slab_count++;

	while (seg_idx < 32) {
		uint64_t iova = segs[seg_idx * 2];
		uint64_t len  = segs[seg_idx * 2 + 1];
		if (len == 0)
			break;
		if (off + len > mapped_sz)
			break;
		add_free_extent_locked(base + off, iova, (size_t)len);
		fprintf(stderr,
			"[cinder] DART slab #%zu seg %u: cpu=%p iova=0x%012llx len=%llu MiB\n",
			slab_id, seg_idx, (void *)(base + off),
			(unsigned long long)iova, (unsigned long long)(len >> 20));
		off += (size_t)len;
		seg_idx++;
	}
	pthread_mutex_unlock(&g_dma_lock);

	if (seg_idx == 0) {
		fprintf(stderr, "[cinder] CMD_MAP_SYSMEM_FD returned 0 DMA segments\n");
		return -1;
	}
	return 0;
}

int dext_dma_alloc_coherent(size_t size, void **cpu_addr, uint64_t *iova)
{
	if (!size || !cpu_addr || !iova)
		return -1;
	size_t need = align_up(size, CINDER_PAGE_SIZE);

	for (int attempt = 0; attempt < 2; attempt++) {
		pthread_mutex_lock(&g_dma_lock);
		struct dma_block *best = NULL;
		for (struct dma_block *b = g_blocks; b; b = b->next) {
			if (b->used || b->size < need)
				continue;
			if (!best || b->size < best->size)
				best = b;
		}
		if (!best) {
			size_t cur_slabs = g_slab_count;
			size_t max_slabs = g_max_slab_count;
			size_t grow_sz = (need > g_default_slab_size) ? need : g_default_slab_size;
			pthread_mutex_unlock(&g_dma_lock);

			if (attempt == 0 && cur_slabs < max_slabs) {
				pthread_mutex_lock(&g_slab_grow_lock);
				pthread_mutex_lock(&g_dma_lock);
				bool still_need = (g_slab_count == cur_slabs && g_slab_count < g_max_slab_count);
				pthread_mutex_unlock(&g_dma_lock);
				int grc = still_need ? allocate_dart_slab(grow_sz) : 0;
				pthread_mutex_unlock(&g_slab_grow_lock);
				if (grc == 0)
					continue;
			}
			fprintf(stderr, "[cinder] DART slab OOM: requested=%zu (used=%llu / pool=%llu, slabs=%zu/%zu)\n",
				need, (unsigned long long)g_used_bytes, (unsigned long long)g_pool_bytes,
				cur_slabs, max_slabs);
			return -1;
		}

		if (best->size > need) {
			struct dma_block *rem = calloc(1, sizeof(*rem));
			if (!rem) {
				pthread_mutex_unlock(&g_dma_lock);
				return -1;
			}
			rem->cpu  = best->cpu + need;
			rem->iova = best->iova + need;
			rem->size = best->size - need;
			rem->used = false;
			rem->prev = best;
			rem->next = best->next;
			if (best->next)
				best->next->prev = rem;
			best->next = rem;
			best->size = need;
		}

		best->used = true;
		memset(best->cpu, 0, need);
		g_used_bytes += need;
		if (g_used_bytes > g_peak_bytes)
			g_peak_bytes = g_used_bytes;
		g_alloc_count++;
		*cpu_addr = best->cpu;
		*iova = best->iova;
		pthread_mutex_unlock(&g_dma_lock);
		return 0;
	}
	return -1;
}

int dext_dma_free_coherent(void *cpu_addr, size_t size)
{
	(void)size;
	if (!cpu_addr)
		return -1;

	pthread_mutex_lock(&g_dma_lock);
	struct dma_block *b = NULL;
	for (struct dma_block *cur = g_blocks; cur; cur = cur->next) {
		if (cur->cpu == (uint8_t *)cpu_addr && cur->used) {
			b = cur;
			break;
		}
	}
	if (!b) {
		pthread_mutex_unlock(&g_dma_lock);
		return -1;
	}

	b->used = false;
	g_used_bytes -= b->size;
	g_free_count++;

	if (b->next && !b->next->used &&
	    b->cpu + b->size == b->next->cpu &&
	    b->iova + b->size == b->next->iova) {
		struct dma_block *n = b->next;
		b->size += n->size;
		b->next = n->next;
		if (n->next)
			n->next->prev = b;
		free(n);
	}
	if (b->prev && !b->prev->used &&
	    b->prev->cpu + b->prev->size == b->cpu &&
	    b->prev->iova + b->prev->size == b->iova) {
		struct dma_block *p = b->prev;
		p->size += b->size;
		p->next = b->next;
		if (b->next)
			b->next->prev = p;
		free(b);
	}

	pthread_mutex_unlock(&g_dma_lock);
	return 0;
}

int dext_dma_set_address_bits(unsigned int bits)
{
	if (bits >= 24 && bits <= 64)
		g_dma_bits = bits;
	return 0;
}

unsigned int dext_dma_address_bits(void)
{
	return g_dma_bits;
}

int dext_dma_platform_supports_bits(unsigned int bits)
{
	if (bits >= 64)
		return 1;
	uint64_t limit = 1ULL << bits;
	return (g_max_iova_end > 0 && g_max_iova_end <= limit) ? 1 : 0;
}

void *dext_cpu_alloc_pages(size_t size)
{
	void *p = NULL;
	size_t aligned = align_up(size ? size : CINDER_PAGE_SIZE, CINDER_PAGE_SIZE);
	if (posix_memalign(&p, CINDER_PAGE_SIZE, aligned) != 0)
		return NULL;
	memset(p, 0, aligned);
	return p;
}

int dext_cpu_free_pages(void *cpu_addr, size_t size)
{
	(void)size;
	free(cpu_addr);
	return 0;
}

void *dext_dma_vmap_pages(const void *const *pages, size_t count)
{
	if (!pages || count == 0)
		return NULL;
	if (count == 1)
		return (void *)pages[0];

	mach_vm_size_t total = (mach_vm_size_t)count * CINDER_PAGE_SIZE;
	mach_vm_address_t base = 0;
	kern_return_t kr = mach_vm_allocate(mach_task_self(), &base, total, VM_FLAGS_ANYWHERE);
	if (kr != KERN_SUCCESS)
		return NULL;

	for (size_t i = 0; i < count; i++) {
		mach_vm_address_t dst = base + (mach_vm_size_t)i * CINDER_PAGE_SIZE;
		vm_prot_t cur_prot = VM_PROT_READ | VM_PROT_WRITE;
		vm_prot_t max_prot = VM_PROT_READ | VM_PROT_WRITE;
		kr = mach_vm_remap(
			mach_task_self(), &dst, CINDER_PAGE_SIZE, 0,
			VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
			mach_task_self(), (mach_vm_address_t)(uintptr_t)pages[i],
			FALSE, &cur_prot, &max_prot, VM_INHERIT_NONE);
		if (kr != KERN_SUCCESS) {
			mach_vm_deallocate(mach_task_self(), base, total);
			return NULL;
		}
	}

	pthread_mutex_lock(&g_vmap_lock);
	for (size_t i = 0; i < CINDER_MAX_VMAPS; i++) {
		if (!g_vmaps[i].in_use) {
			g_vmaps[i].in_use = true;
			g_vmaps[i].addr = base;
			g_vmaps[i].size = total;
			break;
		}
	}
	pthread_mutex_unlock(&g_vmap_lock);
	return (void *)(uintptr_t)base;
}

void dext_dma_vunmap_pages(const void *address)
{
	if (!address)
		return;
	mach_vm_address_t target = (mach_vm_address_t)(uintptr_t)address;
	mach_vm_size_t size = 0;

	pthread_mutex_lock(&g_vmap_lock);
	for (size_t i = 0; i < CINDER_MAX_VMAPS; i++) {
		if (g_vmaps[i].in_use && g_vmaps[i].addr == target) {
			size = g_vmaps[i].size;
			g_vmaps[i].in_use = false;
			break;
		}
	}
	pthread_mutex_unlock(&g_vmap_lock);

	if (size > 0)
		mach_vm_deallocate(mach_task_self(), target, size);
}

/* ------------------------------------------------------------------------- */
/* BAR0 Synthetic Aperture (via linuxu_aperture_ops) & BAR MMIO RPCs         */
/* ------------------------------------------------------------------------- */

static void bar0_aperture_read(uint64_t offset, void *value, unsigned int width)
{
	if (rpc_mmio_read(0, offset, value, width) != 0)
		memset(value, 0xff, width);
}

static void bar0_aperture_write(uint64_t offset, const void *value, unsigned int width)
{
	(void)rpc_mmio_write(0, offset, value, width);
}

static const struct linuxu_aperture_ops g_bar0_ops = {
	.read  = bar0_aperture_read,
	.write = bar0_aperture_write,
};

#if defined(__aarch64__)
static inline uint64_t arm64_get_reg(const _STRUCT_ARM_THREAD_STATE64 *ss, unsigned r, bool is_base)
{
	if (r < 29) return ss->__x[r];
	if (r == 29) return ss->__fp;
	if (r == 30) return ss->__lr;
	return is_base ? ss->__sp : 0ULL;
}

static inline void arm64_set_reg(_STRUCT_ARM_THREAD_STATE64 *ss, unsigned r, uint64_t v, bool is_base)
{
	if (r < 29) ss->__x[r] = v;
	else if (r == 29) ss->__fp = v;
	else if (r == 30) ss->__lr = v;
	else if (is_base) ss->__sp = v;
}

static int emulate_bar0_load(uint64_t off, unsigned width, bool sign_ext, unsigned dst_bits,
			     _STRUCT_ARM_THREAD_STATE64 *ss, unsigned rt)
{
	uint64_t val = 0;
	if (rpc_mmio_read(0, off, &val, width) != 0)
		return -1;
	if (sign_ext) {
		if (width == 1) val = (uint64_t)(int64_t)(int8_t)val;
		else if (width == 2) val = (uint64_t)(int64_t)(int16_t)val;
		else if (width == 4) val = (uint64_t)(int64_t)(int32_t)val;
		if (dst_bits == 32) val &= 0xFFFFFFFFULL;
	}
	arm64_set_reg(ss, rt, val, false);
	atomic_fetch_add_explicit(&g_bar0_trap_reads, 1, memory_order_relaxed);
	return 0;
}

static int emulate_bar0_store(uint64_t off, unsigned width,
			      const _STRUCT_ARM_THREAD_STATE64 *ss, unsigned rt)
{
	uint64_t val = arm64_get_reg(ss, rt, false);
	if (rpc_mmio_write(0, off, &val, width) != 0)
		return -1;
	atomic_fetch_add_explicit(&g_bar0_trap_writes, 1, memory_order_relaxed);
	return 0;
}

int cinder_bridge_handle_bar0_fault(void *siginfo_ptr, void *ucontext_ptr)
{
	siginfo_t *si = (siginfo_t *)siginfo_ptr;
	ucontext_t *uc = (ucontext_t *)ucontext_ptr;
	if (!si || !uc || !g_bars[0].present)
		return 0;

	uintptr_t fault = (uintptr_t)si->si_addr;
	if (fault < CINDER_BAR0_SYNTH_VA || fault >= CINDER_BAR0_SYNTH_VA + g_bars[0].size)
		return 0;

	uint64_t off = (uint64_t)(fault - CINDER_BAR0_SYNTH_VA);
	_STRUCT_ARM_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
	uint32_t insn = *(const uint32_t *)(uintptr_t)ss->__pc;

	/* 1. Single-register load/store: unsigned-imm, unscaled, pre/post-index, reg-offset */
	if ((insn & 0x3B000000u) == 0x39000000u ||
	    ((insn & 0x3B200000u) == 0x38000000u && (insn & 0x00000C00u) != 0x00000800u) ||
	    (insn & 0x3B200C00u) == 0x38200800u) {
		unsigned size = (insn >> 30) & 3u;
		unsigned vbit = (insn >> 26) & 1u;
		unsigned opc  = (insn >> 22) & 3u;
		unsigned rn   = (insn >> 5) & 31u;
		unsigned rt   = insn & 31u;
		if (vbit == 0) {
			unsigned width = 1u << size;
			bool is_store = (opc == 0);
			bool is_load  = (opc != 0);
			bool sign_ext = (opc == 2 || opc == 3);
			unsigned dst_bits = (opc == 3) ? 32u : 64u;

			/* Check pre/post-index writeback (bit 24 == 0, bit 21 == 0, bits 11:10 == 01 or 11) */
			bool has_wb = ((insn & 0x01200000u) == 0) &&
				      (((insn >> 10) & 3u) == 1u || ((insn >> 10) & 3u) == 3u);
			int64_t imm9 = (int32_t)(insn << 11) >> 23;

			int rc = -1;
			if (is_store)
				rc = emulate_bar0_store(off, width, ss, rt);
			else if (is_load)
				rc = emulate_bar0_load(off, width, sign_ext, dst_bits, ss, rt);

			if (rc == 0) {
				if (has_wb) {
					uint64_t base = arm64_get_reg(ss, rn, true);
					arm64_set_reg(ss, rn, (uint64_t)((int64_t)base + imm9), true);
				}
				ss->__pc += 4;
				return 1;
			}
		}
	}

	/* 2. Load/Store Pair (STP / LDP / STNP / LDNP) — 32-bit or 64-bit GP */
	if ((insn & 0x3A000000u) == 0x28000000u && ((insn >> 26) & 1u) == 0) {
		unsigned opc = (insn >> 30) & 3u;
		unsigned lbit = (insn >> 22) & 1u;
		unsigned mode = (insn >> 23) & 3u; /* 0=NP, 1=post, 2=signed-off, 3=pre */
		unsigned rt2 = (insn >> 10) & 31u;
		unsigned rn  = (insn >> 5) & 31u;
		unsigned rt  = insn & 31u;
		unsigned width = (opc == 2) ? 8u : 4u;
		bool sign_ext = (opc == 1);
		int64_t imm7 = (int32_t)(insn << 10) >> 25;
		int64_t scaled = imm7 * (int64_t)width;

		int rc = 0;
		if (lbit == 0) {
			rc |= emulate_bar0_store(off, width, ss, rt);
			rc |= emulate_bar0_store(off + width, width, ss, rt2);
		} else {
			rc |= emulate_bar0_load(off, width, sign_ext, 64, ss, rt);
			rc |= emulate_bar0_load(off + width, width, sign_ext, 64, ss, rt2);
		}
		if (rc == 0) {
			if (mode == 1 || mode == 3) {
				uint64_t base = arm64_get_reg(ss, rn, true);
				arm64_set_reg(ss, rn, (uint64_t)((int64_t)base + scaled), true);
			}
			ss->__pc += 4;
			return 1;
		}
	}

	/* 3. Load-Acquire / Store-Release (LDAR/STLR/LDARB/STLRB/LDARH/STLRH) */
	if ((insn & 0x3FBFFC00u) == 0x089FFC00u) {
		unsigned size = (insn >> 30) & 3u;
		unsigned lbit = (insn >> 22) & 1u;
		unsigned rt   = insn & 31u;
		unsigned width = 1u << size;
		int rc = lbit ? emulate_bar0_load(off, width, false, 64, ss, rt)
			      : emulate_bar0_store(off, width, ss, rt);
		if (rc == 0) {
			ss->__pc += 4;
			return 1;
		}
	}

	fprintf(stderr, "[cinder] Unhandled BAR0 fault insn=0x%08x at pc=0x%llx off=0x%llx\n",
		insn, (unsigned long long)ss->__pc, (unsigned long long)off);
	return 0;
}
#else
int cinder_bridge_handle_bar0_fault(void *siginfo_ptr, void *ucontext_ptr)
{
	(void)siginfo_ptr; (void)ucontext_ptr;
	return 0;
}
#endif

void *dext_bar0_cpu_map(uint64_t offset, uint64_t size)
{
	if (!g_bars[0].present)
		return NULL;
	if (offset > g_bars[0].size || size > g_bars[0].size - offset)
		return NULL;
	return (void *)(uintptr_t)(CINDER_BAR0_SYNTH_VA + offset);
}

int dext_bar0_cpu_unmap(const void *address)
{
	if (!g_bars[0].present || !address)
		return -1;
	uintptr_t p = (uintptr_t)address;
	return (p >= CINDER_BAR0_SYNTH_VA &&
		p < CINDER_BAR0_SYNTH_VA + g_bars[0].size) ? 0 : -1;
}

int dext_bar0_cpu_contains(const void *address, size_t size)
{
	if (!g_bars[0].present || !address)
		return 0;
	uintptr_t p = (uintptr_t)address;
	if (p < CINDER_BAR0_SYNTH_VA || p >= CINDER_BAR0_SYNTH_VA + g_bars[0].size)
		return 0;
	return (size <= (CINDER_BAR0_SYNTH_VA + g_bars[0].size) - p) ? 1 : 0;
}

int dext_bar_info(uint8_t bar, uint8_t *memory_index, uint64_t *size)
{
	if (bar >= 6 || !g_bars[bar].present)
		return -1;
	if (memory_index)
		*memory_index = bar;
	if (size)
		*size = g_bars[bar].size;
	return 0;
}

static int resolve_bar(uint32_t token, uint64_t off, size_t width, uint8_t *out_bar)
{
	uint8_t bar = 0;
	uint64_t sz = 0;
	if (rt_mmio_slot_info(token, &bar, &sz) != 0)
		return -1;
	if (bar >= 6 || !g_bars[bar].present || off > g_bars[bar].size || width > g_bars[bar].size - off)
		return -1;
	*out_bar = bar;
	return 0;
}

int dext_mem_read8(uint32_t token, uint64_t off, uint8_t *value)
{
	uint8_t bar = 0;
	if (!value || resolve_bar(token, off, 1, &bar) != 0) return -1;
	return rpc_mmio_read(bar, off, value, 1);
}

int dext_mem_read16(uint32_t token, uint64_t off, uint16_t *value)
{
	uint8_t bar = 0;
	if (!value || resolve_bar(token, off, 2, &bar) != 0) return -1;
	return rpc_mmio_read(bar, off, value, 2);
}

int dext_mem_read32(uint32_t token, uint64_t off, uint32_t *value)
{
	uint8_t bar = 0;
	if (!value || resolve_bar(token, off, 4, &bar) != 0) return -1;
	return rpc_mmio_read(bar, off, value, 4);
}

int dext_mem_read64(uint32_t token, uint64_t off, uint64_t *value)
{
	uint8_t bar = 0;
	if (!value || resolve_bar(token, off, 8, &bar) != 0) return -1;
	return rpc_mmio_read(bar, off, value, 8);
}

int dext_mem_write8(uint32_t token, uint64_t off, uint8_t value)
{
	uint8_t bar = 0;
	if (resolve_bar(token, off, 1, &bar) != 0) return -1;
	return rpc_mmio_write(bar, off, &value, 1);
}

int dext_mem_write16(uint32_t token, uint64_t off, uint16_t value)
{
	uint8_t bar = 0;
	if (resolve_bar(token, off, 2, &bar) != 0) return -1;
	return rpc_mmio_write(bar, off, &value, 2);
}

int dext_mem_write32(uint32_t token, uint64_t off, uint32_t value)
{
	uint8_t bar = 0;
	if (resolve_bar(token, off, 4, &bar) != 0) return -1;
	return rpc_mmio_write(bar, off, &value, 4);
}

int dext_mem_write64(uint32_t token, uint64_t off, uint64_t value)
{
	uint8_t bar = 0;
	if (resolve_bar(token, off, 8, &bar) != 0) return -1;
	return rpc_mmio_write(bar, off, &value, 8);
}

int dext_pci_bar_read32(unsigned int bar, uint64_t offset, uint32_t *value)
{
	if (bar >= 6 || !g_bars[bar].present || !value || offset + 4 > g_bars[bar].size)
		return -1;
	return rpc_mmio_read(bar, offset, value, 4);
}

int dext_pci_bar_write32(unsigned int bar, uint64_t offset, uint32_t value)
{
	if (bar >= 6 || !g_bars[bar].present || offset + 4 > g_bars[bar].size)
		return -1;
	return rpc_mmio_write(bar, offset, &value, 4);
}

/* ------------------------------------------------------------------------- */
/* PCI Config Space & Reset Seam (rt/dext_pci.h)                             */
/* ------------------------------------------------------------------------- */

static int cfg_read_common(uint64_t offset, uint32_t size, uint32_t *value)
{
	tgpu_req_t req = { .cmd = CMD_CFG_READ, .arg0 = offset, .arg1 = size };
	tgpu_resp_t resp = {0};
	if (rpc_call(&req, &resp, NULL) != 0)
		return -1;
	*value = (uint32_t)resp.resp0;
	return 0;
}

static int cfg_write_common(uint64_t offset, uint32_t size, uint32_t value)
{
	tgpu_req_t req = { .cmd = CMD_CFG_WRITE, .arg0 = offset, .arg1 = size, .arg2 = value };
	tgpu_resp_t resp = {0};
	return rpc_call(&req, &resp, NULL);
}

int dext_pci_config_read8(uint64_t offset, uint8_t *value)
{
	uint32_t v = 0;
	if (cfg_read_common(offset, 1, &v) != 0) return -1;
	*value = (uint8_t)v;
	return 0;
}

int dext_pci_config_read16(uint64_t offset, uint16_t *value)
{
	uint32_t v = 0;
	if (cfg_read_common(offset, 2, &v) != 0) return -1;
	*value = (uint16_t)v;
	return 0;
}

int dext_pci_config_read32(uint64_t offset, uint32_t *value)
{
	return cfg_read_common(offset, 4, value);
}

int dext_pci_config_write8(uint64_t offset, uint8_t value)
{
	return cfg_write_common(offset, 1, value);
}

int dext_pci_config_write16(uint64_t offset, uint16_t value)
{
	return cfg_write_common(offset, 2, value);
}

int dext_pci_config_write32(uint64_t offset, uint32_t value)
{
	return cfg_write_common(offset, 4, value);
}

int dext_pci_snapshot(struct dext_pci_snapshot *snap)
{
	if (!snap || g_sock < 0)
		return -1;
	memset(snap, 0, sizeof(*snap));
	snap->vendor           = g_vendor_id;
	snap->device           = g_device_id;
	snap->subsystem_vendor = g_subsys_vendor;
	snap->subsystem_device = g_subsys_device;
	snap->class_code       = g_class_code;
	snap->revision         = g_revision_id;
	for (int i = 0; i < 6; i++) {
		if (!g_bars[i].present)
			continue;
		snap->bar[i].present      = 1;
		snap->bar[i].memory_index = (uint8_t)i;
		snap->bar[i].type         = g_bars[i].type;
		snap->bar[i].base         = g_bars[i].pci_base;
		snap->bar[i].size         = g_bars[i].size;
	}
	return 0;
}

int dext_pci_function_reset(void)
{
	tgpu_req_t req = { .cmd = CMD_RESET };
	tgpu_resp_t resp = {0};
	return rpc_call(&req, &resp, NULL);
}

int dext_pci_irq_status(unsigned int *armed_vectors, unsigned int *type)
{
	if (armed_vectors) *armed_vectors = 1;
	if (type) *type = DEXT_PCI_IRQ_MSI;
	return 0;
}

int dext_pci_removed(void)
{
	return (g_sock < 0) ? 1 : 0;
}

int dext_pci_transport_fault(void) { return g_transport_fault; }
uint64_t dext_pci_transport_fault_offset(void) { return g_transport_fault_offset; }

void dext_pci_transport_record_fault(int fault, uint64_t offset)
{
	if (g_transport_fault == DEXT_PCI_FAULT_NONE) {
		g_transport_fault = fault;
		g_transport_fault_offset = offset;
		fprintf(stderr, "[cinder] transport fault=%d offset=0x%llx\n",
			fault, (unsigned long long)offset);
		if (g_fault_hook)
			g_fault_hook(fault);
	}
}

void dext_pci_set_fault_hook(void (*hook)(int fault)) { g_fault_hook = hook; }

/* Unused lifecycle hooks */
int dext_dma_live_count(void) { return (int)(g_alloc_count - g_free_count); }
int dext_dma_begin_probe(void) { return 0; }
int dext_dma_commit_probe(void) { return 0; }
int dext_dma_begin_shutdown(void) { return 0; }
void dext_dma_quarantine(void) {}
int dext_dma_device_removed(void) { return 0; }
int dext_dma_begin_shutdown_reset(void) { return 0; }
int dext_dma_end_shutdown_reset(int ok) { (void)ok; return 0; }
int dext_dma_begin_reset(void) { return 0; }
void dext_dma_end_reset(void) {}
int dext_dma_fini(void) { return 0; }
int dext_bar0_cpu_release_orphaned(void) { return 0; }
int dext_dma_quarantine_releasable(void) { return 1; }
int dext_dma_lift_quarantine(int keep_hold) { (void)keep_hold; return 0; }
int dext_dma_import(void *d, uint64_t l, uint64_t *a, uint64_t *ls, uint32_t *c, uint64_t *id)
{ (void)d; (void)l; (void)a; (void)ls; (void)c; (void)id; return -1; }
int dext_dma_release_import(uint64_t id) { (void)id; return -1; }

/* ------------------------------------------------------------------------- */
/* IH-Ring Poller Thread                                                     */
/* ------------------------------------------------------------------------- */

static void *irq_poller_main(void *arg)
{
	(void)arg;
	while (atomic_load_explicit(&g_irq_running, memory_order_acquire)) {
		atomic_fetch_add_explicit(&g_irq_ticks, 1, memory_order_relaxed);
		int rc = linuxu_rt_inject_irq(0);
		if (rc != 0)
			atomic_fetch_add_explicit(&g_irq_handled, 1, memory_order_relaxed);
		usleep(g_irq_poll_us);
	}
	return NULL;
}

int cinder_bridge_start_irq_poller(void)
{
	if (atomic_load(&g_irq_running))
		return 0;
	atomic_store(&g_irq_running, true);
	if (pthread_create(&g_irq_thread, NULL, irq_poller_main, NULL) != 0) {
		atomic_store(&g_irq_running, false);
		return -1;
	}
	return 0;
}

void cinder_bridge_stop_irq_poller(void)
{
	if (!atomic_exchange(&g_irq_running, false))
		return;
	pthread_join(g_irq_thread, NULL);
}

/* ------------------------------------------------------------------------- */
/* Spawn / Connect to Apple-signed TinyGPU.app server                        */
/* ------------------------------------------------------------------------- */

static int spawn_and_connect_tinygpu(void)
{
	snprintf(g_sock_path, sizeof(g_sock_path), "/tmp/cinder-tinygpu-%d.sock", (int)getpid());
	unlink(g_sock_path);

	char *argv[] = { (char *)TINYGPU_BIN_PATH, (char *)"server", g_sock_path, NULL };
	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init(&fa);
	posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
	posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
	int rc = posix_spawn(&g_server_pid, TINYGPU_BIN_PATH, &fa, NULL, argv, environ);
	posix_spawn_file_actions_destroy(&fa);
	if (rc != 0) {
		fprintf(stderr, "[cinder] posix_spawn(%s) failed: %s\n", TINYGPU_BIN_PATH, strerror(rc));
		return -1;
	}

	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;

	struct sockaddr_un addr = {0};
	addr.sun_family = AF_UNIX;
	strncpy(addr.sun_path, g_sock_path, sizeof(addr.sun_path) - 1);

	/* Wait up to 3s for TinyGPU server to bind & listen */
	for (int attempt = 0; attempt < 150; attempt++) {
		if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
			int bufsize = 4 << 20;
			setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsize, sizeof(bufsize));
			setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsize, sizeof(bufsize));
			g_sock = fd;
			return 0;
		}
		usleep(20000);
	}

	close(fd);
	fprintf(stderr, "[cinder] Timed out connecting to TinyGPU server at %s\n", g_sock_path);
	return -1;
}

int cinder_bridge_open(const struct cinder_bridge_config *cfg)
{
	size_t slab_count = (cfg && cfg->slab_count) ? cfg->slab_count : 4;
	size_t max_slabs  = (cfg && cfg->max_slab_count) ? cfg->max_slab_count : slab_count;
	size_t slab_size  = (cfg && cfg->slab_size_bytes) ? cfg->slab_size_bytes : (64ULL << 20);
	if (slab_count > CINDER_MAX_SLABS)
		slab_count = CINDER_MAX_SLABS;
	if (max_slabs < slab_count)
		max_slabs = slab_count;
	if (max_slabs > CINDER_MAX_SLABS)
		max_slabs = CINDER_MAX_SLABS;
	g_max_slab_count    = max_slabs;
	g_default_slab_size = slab_size;
	g_irq_poll_us       = (cfg && cfg->irq_poll_us) ? cfg->irq_poll_us : 200;

	if (spawn_and_connect_tinygpu() != 0) {
		cinder_bridge_close();
		return -1;
	}

	if (cfg && cfg->reset_on_open) {
		fprintf(stderr, "[cinder] Issuing TinyGPU CMD_RESET...\n");
		if (dext_pci_function_reset() != 0)
			fprintf(stderr, "[cinder] Warning: CMD_RESET failed, continuing\n");
		usleep(250000);
	}

	/* Ensure IO + Memory Space + Bus Master bits are set in PCI_COMMAND */
	uint16_t cmd_reg = 0;
	if (dext_pci_config_read16(0x04, &cmd_reg) == 0 && (cmd_reg & 0x07u) != 0x07u) {
		fprintf(stderr, "[cinder] Restoring PCI_COMMAND 0x%04x -> 0x%04x\n",
			cmd_reg, (unsigned)(cmd_reg | 0x07u));
		(void)dext_pci_config_write16(0x04, (uint16_t)(cmd_reg | 0x07u));
	}

	uint32_t id_reg = 0, class_reg = 0, subsys_reg = 0;
	if (dext_pci_config_read32(0x00, &id_reg) != 0 ||
	    dext_pci_config_read32(0x08, &class_reg) != 0 ||
	    dext_pci_config_read32(0x2C, &subsys_reg) != 0) {
		fprintf(stderr, "[cinder] Failed to read PCI config header via TinyGPU server\n");
		cinder_bridge_close();
		return -1;
	}

	g_vendor_id     = (uint16_t)(id_reg & 0xFFFFu);
	g_device_id     = (uint16_t)(id_reg >> 16);
	g_revision_id   = (uint8_t)(class_reg & 0xFFu);
	g_class_code    = class_reg >> 8;
	g_subsys_vendor = (uint16_t)(subsys_reg & 0xFFFFu);
	g_subsys_device = (uint16_t)(subsys_reg >> 16);

	fprintf(stderr,
		"[cinder] Connected via Apple-signed TinyGPU server: PCI %04x:%04x rev 0x%02x subsys %04x:%04x class 0x%06x\n",
		g_vendor_id, g_device_id, g_revision_id,
		g_subsys_vendor, g_subsys_device, g_class_code);

	/* Map active BARs inside TinyGPU server and record PCI bases & sizes */
	memset(g_bars, 0, sizeof(g_bars));
	for (uint32_t bar = 0; bar < 6; bar++) {
		uint32_t lo = 0, hi = 0;
		if (dext_pci_config_read32(0x10 + bar * 4, &lo) != 0)
			continue;
		if (lo == 0 || (lo & 1u))
			continue;
		bool is64 = ((lo >> 1) & 0x3u) == 0x2u;
		uint64_t pci_base = (uint64_t)(lo & ~0xFULL);
		if (is64 && bar + 1 < 6) {
			if (dext_pci_config_read32(0x10 + (bar + 1) * 4, &hi) == 0)
				pci_base |= ((uint64_t)hi << 32);
		}

		tgpu_req_t req = { .cmd = CMD_MAP_BAR, .bar = bar };
		tgpu_resp_t resp = {0};
		if (rpc_call(&req, &resp, NULL) == 0 && resp.resp1 > 0) {
			g_bars[bar].present  = true;
			g_bars[bar].type     = is64 ? 2 : 0;
			g_bars[bar].pci_base = pci_base;
			g_bars[bar].size     = resp.resp1;
			fprintf(stderr,
				"[cinder] BAR%u mapped: pci=0x%012llx size=%llu KiB\n",
				bar, (unsigned long long)pci_base,
				(unsigned long long)(resp.resp1 >> 10));
		}
		if (is64)
			bar++;
	}

	if (!g_bars[0].present || !g_bars[5].present) {
		fprintf(stderr, "[cinder] Required BAR0 or BAR5 missing!\n");
		cinder_bridge_close();
		return -1;
	}

	linuxu_aperture_set(CINDER_BAR0_SYNTH_VA, g_bars[0].size);
	linuxu_aperture_set_ops(&g_bar0_ops);

	for (size_t i = 0; i < slab_count; i++) {
		if (allocate_dart_slab(slab_size) != 0) {
			fprintf(stderr, "[cinder] Failed to allocate DART slab %zu/%zu\n", i, slab_count);
			if (i == 0) {
				cinder_bridge_close();
				return -1;
			}
			break;
		}
	}

	return 0;
}

void cinder_bridge_get_stats(struct cinder_bridge_stats *out)
{
	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	out->vendor_id   = g_vendor_id;
	out->device_id   = g_device_id;
	out->revision_id = g_revision_id;
	for (int i = 0; i < 6; i++)
		out->bar_size[i] = g_bars[i].present ? g_bars[i].size : 0;
	pthread_mutex_lock(&g_dma_lock);
	out->dart_pool_bytes  = g_pool_bytes;
	out->dart_used_bytes  = g_used_bytes;
	out->dart_peak_bytes  = g_peak_bytes;
	out->dart_alloc_count = g_alloc_count;
	out->dart_free_count  = g_free_count;
	pthread_mutex_unlock(&g_dma_lock);
	out->irq_poll_ticks    = atomic_load(&g_irq_ticks);
	out->irq_handled_count = atomic_load(&g_irq_handled);
	out->bar0_trap_reads   = atomic_load(&g_bar0_trap_reads);
	out->bar0_trap_writes  = atomic_load(&g_bar0_trap_writes);
}

void cinder_bridge_get_identity(struct cinder_pci_identity *out)
{
	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	out->vendor_id    = g_vendor_id;
	out->device_id    = g_device_id;
	out->subvendor_id = g_subsys_vendor;
	out->subdevice_id = g_subsys_device;
	out->revision_id  = g_revision_id;
}

int cinder_bridge_va_to_slab(const void *va, uint32_t *slab_id, uint64_t *slab_off,
			     uint64_t *slab_rem)
{
	if (!va)
		return -1;
	uintptr_t p = (uintptr_t)va;
	pthread_mutex_lock(&g_dma_lock);
	for (size_t i = 0; i < g_slab_count; i++) {
		uintptr_t base = (uintptr_t)g_slabs[i].cpu_base;
		if (p >= base && p < base + g_slabs[i].size) {
			uint64_t off = (uint64_t)(p - base);
			if (slab_id)
				*slab_id = (uint32_t)i;
			if (slab_off)
				*slab_off = off;
			if (slab_rem)
				*slab_rem = (uint64_t)g_slabs[i].size - off;
			pthread_mutex_unlock(&g_dma_lock);
			return 0;
		}
	}
	pthread_mutex_unlock(&g_dma_lock);
	return -1;
}

int cinder_bridge_slab_fd(uint32_t slab_id, size_t *slab_size)
{
	pthread_mutex_lock(&g_dma_lock);
	if (slab_id >= g_slab_count) {
		pthread_mutex_unlock(&g_dma_lock);
		return -1;
	}
	int fd = g_slabs[slab_id].shm_fd;
	if (slab_size)
		*slab_size = g_slabs[slab_id].size;
	pthread_mutex_unlock(&g_dma_lock);
	return fd;
}

int cinder_bridge_bar_rw(uint32_t bar, uint64_t offset, uint32_t width,
			 bool is_write, uint64_t *val)
{
	if (!val || bar >= 6 || !g_bars[bar].present)
		return -1;
	if (width != 1 && width != 2 && width != 4 && width != 8)
		return -1;
	if (offset > g_bars[bar].size || width > g_bars[bar].size - offset)
		return -1;
	if (is_write) {
		uint64_t v = *val;
		return rpc_mmio_write(bar, offset, &v, width);
	}
	uint64_t v = 0;
	if (rpc_mmio_read(bar, offset, &v, width) != 0)
		return -1;
	*val = v;
	return 0;
}

void cinder_bridge_close(void)
{
	cinder_bridge_stop_irq_poller();
	pthread_mutex_lock(&g_rpc_lock);
	if (g_sock >= 0) {
		close(g_sock);
		g_sock = -1;
	}
	pthread_mutex_unlock(&g_rpc_lock);

	for (size_t i = 0; i < g_slab_count; i++) {
		if (g_slabs[i].cpu_base)
			munmap(g_slabs[i].cpu_base, g_slabs[i].size);
		if (g_slabs[i].shm_fd >= 0)
			close(g_slabs[i].shm_fd);
	}
	g_slab_count = 0;

	if (g_server_pid > 0) {
		kill(g_server_pid, SIGTERM);
		waitpid(g_server_pid, NULL, 0);
		g_server_pid = -1;
	}
	if (g_sock_path[0]) {
		unlink(g_sock_path);
		g_sock_path[0] = '\0';
	}
}
