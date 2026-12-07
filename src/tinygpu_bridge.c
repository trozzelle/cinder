/*
 * Cinder Stage 0: tinygpu_bridge.c
 *
 * Bridges mac_linuxgpu's LINUXU_DEXT_DK hardware seams (rt/dext_pci.h,
 * rt/dext_dma.h, rt/aperture.h, dext_mem_*, and rt_irq) onto the unmodified,
 * Apple-signed TinyGPU.app Unix socket server (`TinyGPU server <sock>`) in
 * plain macOS userspace — keeping SIP enabled.
 */

#ifndef CINDER_WITH_AMD
#define CINDER_WITH_AMD 1
#endif

#include "tinygpu_bridge.h"
#if CINDER_WITH_AMD
#include "cinder_bar_trap.h"
#include "cinder_slab_pool.h"
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#if CINDER_WITH_AMD
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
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
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#if CINDER_WITH_AMD
#include <sys/ucontext.h>
#endif
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#if CINDER_WITH_AMD
#include <rt/aperture.h>
#include <rt/dext_dma.h>
#include <rt/dext_pci.h>
#endif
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

#if CINDER_WITH_AMD
#define CINDER_PAGE_SIZE      CINDER_SLAB_PAGE_SIZE
#define CINDER_MAX_VMAPS      1024
#define CINDER_BAR0_SYNTH_VA  0x0000600000000000ULL
#endif
#define TINYGPU_DEFAULT_BIN   "/Applications/TinyGPU.app/Contents/MacOS/TinyGPU"
#define TINYGPU_BIN_SUFFIX    "/Contents/MacOS/TinyGPU"

#if CINDER_WITH_AMD
/* Symbols provided by libmacamgdu-cinder.a */
extern int  rt_mmio_slot_info(uint32_t token, uint8_t *mem_index, uint64_t *size);
extern int  linuxu_rt_inject_irq(int vector);
#endif
/* ------------------------------------------------------------------------- */
/* POSIX replacements for the 4 DriverKit runtime calls left in linuxu       */
/* ------------------------------------------------------------------------- */

#if CINDER_WITH_AMD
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
#endif /* CINDER_WITH_AMD */

/* ------------------------------------------------------------------------- */
/* Bridge state                                                              */
/* ------------------------------------------------------------------------- */

static pthread_mutex_t g_rpc_lock = PTHREAD_MUTEX_INITIALIZER;
static int             g_sock = -1;
static _Atomic pid_t   g_server_pid = -1;
static atomic_bool     g_sock_path_ready = false;
static char            g_sock_dir[128];   /* private 0700 directory holding the socket */
static char            g_sock_path[128];  /* <g_sock_dir>/s */

#if CINDER_WITH_AMD
static uint32_t        g_dev_id = 0;
struct bar_info_rec {
	bool     present;
	uint8_t  type;
	uint64_t pci_base;
	uint64_t size;
};

struct vmap_record {
	bool              in_use;
	mach_vm_address_t addr;
	mach_vm_size_t    size;
};

static struct bar_info_rec g_bars[6];
static uint16_t g_vendor_id, g_device_id, g_subsys_vendor, g_subsys_device;
static uint32_t g_class_code;
static uint8_t  g_revision_id;
static int      g_transport_fault = DEXT_PCI_FAULT_NONE;
static uint64_t g_transport_fault_offset = 0;
static void   (*g_fault_hook)(int) = NULL;
static unsigned int g_dma_bits = 44;

/* Stateful DART slab pool (backed by TinyGPU CMD_MAP_SYSMEM_FD adapter) */
static struct cinder_slab_pool *g_slab_pool = NULL;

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
#endif /* CINDER_WITH_AMD */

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
		union {
			struct cmsghdr align;
			uint8_t buf[CMSG_SPACE(sizeof(int))];
		} cmsgbuf;
		struct msghdr msg = {0};
		msg.msg_iov = &iov;
		msg.msg_iovlen = 1;
		if (got == 0 && out_fd) {
			msg.msg_control = cmsgbuf.buf;
			msg.msg_controllen = sizeof(cmsgbuf.buf);
		}
		ssize_t n = recvmsg(fd, &msg, 0);
		if (n <= 0) {
			if (n < 0 && errno == EINTR)
				continue;
			return -1;
		}
		if (got == 0 && out_fd) {
			for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
				if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
				    cm->cmsg_len >= CMSG_LEN(sizeof(int))) {
					int rfd = -1;
					memcpy(&rfd, CMSG_DATA(cm), sizeof(rfd));
					*out_fd = rfd;
				}
			}
		}
		got += (size_t)n;
	}
	return 0;
}
static int drain_resp_error(int fd, uint64_t len)
{
	if (len == 0)
		return 0;
	if (len > 4096)
		return -1;
	uint8_t sink[256];
	uint64_t rem = len;
	while (rem > 0) {
		size_t chunk = rem < sizeof(sink) ? (size_t)rem : sizeof(sink);
		if (recv_all(fd, sink, chunk) != 0)
			return -1;
		rem -= chunk;
	}
	return 0;
}

static int rpc_call_fd(int fd, const tgpu_req_t *req, tgpu_resp_t *resp, int *out_fd)
{
	int rc = send_all(fd, req, sizeof(*req));
	if (rc == 0)
		rc = recv_response_fd(fd, resp, out_fd);
	if (rc != 0)
		return -1;
	if (resp->status != 0) {
		(void)drain_resp_error(fd, resp->resp0);
		return -1;
	}
	return 0;
}

#if CINDER_WITH_AMD
static int rpc_call(const tgpu_req_t *req, tgpu_resp_t *resp, int *out_fd)
{
	tgpu_req_t local_req = *req;
	local_req.dev_id = g_dev_id;
	pthread_mutex_lock(&g_rpc_lock);
	if (g_sock < 0) {
		pthread_mutex_unlock(&g_rpc_lock);
		return -1;
	}
	int rc = rpc_call_fd(g_sock, &local_req, resp, out_fd);
	pthread_mutex_unlock(&g_rpc_lock);
	return rc;
}

static int rpc_mmio_read(uint32_t bar, uint64_t off, void *dst, size_t len)
{
	tgpu_req_t req = {
		.cmd = CMD_MMIO_READ,
		.dev_id = g_dev_id,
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
	else {
		if (rc == 0 && resp.status != 0)
			(void)drain_resp_error(g_sock, resp.resp0);
		rc = -1;
	}
	pthread_mutex_unlock(&g_rpc_lock);
	return rc;
}

static int rpc_mmio_write(uint32_t bar, uint64_t off, const void *src, size_t len)
{
	tgpu_req_t req = {
		.cmd = CMD_MMIO_WRITE,
		.dev_id = g_dev_id,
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
/* DART Slab Pool adapter over TinyGPU CMD_MAP_SYSMEM_FD                     */
/* ------------------------------------------------------------------------- */

static int tinygpu_alloc_dart_slab(void *ctx, size_t slab_size,
				   struct cinder_slab_backing *out)
{
	(void)ctx;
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
	if (mapped_sz < CINDER_PAGE_SIZE) {
		fprintf(stderr, "[cinder] CMD_MAP_SYSMEM_FD returned undersized slab (%zu bytes)\n",
			mapped_sz);
		close(shm_fd);
		return -1;
	}
	void *ptr = mmap(NULL, mapped_sz, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
	if (ptr == MAP_FAILED) {
		perror("[cinder] mmap(sysmem shm_fd)");
		close(shm_fd);
		return -1;
	}

	uint8_t *base = (uint8_t *)ptr;
	/* server.c copies PrepareDMA's [iova0, len0, ..., 0, 0] to offset 0 */
	uint64_t segs[CINDER_SLAB_MAX_SEGMENTS * 2];
	memcpy(segs, base, sizeof(segs));
	memset(base, 0, CINDER_PAGE_SIZE);

	out->cpu_base  = base;
	out->size      = mapped_sz;
	out->shm_fd    = shm_fd;
	out->nsegments = 0;

	size_t off = 0;
	for (size_t seg_idx = 0; seg_idx < CINDER_SLAB_MAX_SEGMENTS; seg_idx++) {
		uint64_t iova = segs[seg_idx * 2];
		uint64_t len  = segs[seg_idx * 2 + 1];
		if (len == 0 || len > (uint64_t)(mapped_sz - off))
			break;
		out->segments[out->nsegments].iova = iova;
		out->segments[out->nsegments].len  = len;
		out->nsegments++;
		off += (size_t)len;
	}
	return 0;
}

static const struct cinder_slab_allocator_ops g_tinygpu_slab_ops = {
	.ctx          = NULL,
	.alloc_slab   = tinygpu_alloc_dart_slab,
	.release_slab = NULL, /* default munmap + close */
};

int dext_dma_alloc_coherent(size_t size, void **cpu_addr, uint64_t *iova)
{
	return cinder_slab_pool_alloc(g_slab_pool, size, cpu_addr, iova);
}

int dext_dma_free_coherent(void *cpu_addr, size_t size)
{
	(void)size;
	return cinder_slab_pool_free(g_slab_pool, cpu_addr);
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
	return cinder_slab_pool_supports_bits(g_slab_pool, bits);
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

	bool recorded = false;
	pthread_mutex_lock(&g_vmap_lock);
	for (size_t i = 0; i < CINDER_MAX_VMAPS; i++) {
		if (!g_vmaps[i].in_use) {
			g_vmaps[i].in_use = true;
			g_vmaps[i].addr = base;
			g_vmaps[i].size = total;
			recorded = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_vmap_lock);
	if (!recorded) {
		fprintf(stderr, "[cinder] vmap table full (%d entries)\n", CINDER_MAX_VMAPS);
		mach_vm_deallocate(mach_task_self(), base, total);
		return NULL;
	}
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

static int bar0_trap_mmio(void *ctx, uint32_t bar, uint64_t offset,
			  uint32_t width, bool is_write, uint64_t *val)
{
	(void)ctx;
	int rc = cinder_bridge_bar_rw(bar, offset, width, is_write, val);
	if (rc == 0) {
		if (is_write)
			atomic_fetch_add_explicit(&g_bar0_trap_writes, 1, memory_order_relaxed);
		else
			atomic_fetch_add_explicit(&g_bar0_trap_reads, 1, memory_order_relaxed);
	}
	return rc;
}

#if defined(__aarch64__)
static void write_all_stderr_async(const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;
	while (len > 0) {
		ssize_t n = write(STDERR_FILENO, p, len);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (n == 0)
			break;
		p += (size_t)n;
		len -= (size_t)n;
	}
}

static char *append_lit(char *dst, char *end, const char *s)
{
	while (*s && dst < end)
		*dst++ = *s++;
	return dst;
}

static char *append_hex64(char *dst, char *end, uint64_t val, int min_digits)
{
	static const char hex[] = "0123456789abcdef";
	char tmp[16];
	int n = 0;
	do {
		tmp[n++] = hex[val & 0xfu];
		val >>= 4;
	} while (val > 0 || n < min_digits);
	while (n > 0 && dst < end)
		*dst++ = tmp[--n];
	return dst;
}
#endif

int cinder_bridge_handle_bar0_fault(void *siginfo_ptr, void *ucontext_ptr)
{
#if defined(__aarch64__)
	siginfo_t *si = (siginfo_t *)siginfo_ptr;
	ucontext_t *uc = (ucontext_t *)ucontext_ptr;
	if (!si || !uc || !uc->uc_mcontext || !g_bars[0].present)
		return 0;

	uintptr_t fault = (uintptr_t)si->si_addr;
	if (fault < CINDER_BAR0_SYNTH_VA || fault >= CINDER_BAR0_SYNTH_VA + g_bars[0].size)
		return 0;

	_STRUCT_ARM_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
	uint64_t pc = ss->__pc;
	if (pc == 0 || (pc & 3u) != 0 || fault == (uintptr_t)pc)
		return 0;

	uint64_t off = (uint64_t)(fault - CINDER_BAR0_SYNTH_VA);
	if (cinder_bar_handle_ucontext_bounded(uc, 0u, off, g_bars[0].size - off,
					       bar0_trap_mmio, NULL))
		return 1;

	uint32_t insn = *(const uint32_t *)(uintptr_t)pc;
	char buf[128];
	char *p = buf;
	char *end = buf + sizeof(buf);
	p = append_lit(p, end, "[cinder] Unhandled BAR0 fault insn=0x");
	p = append_hex64(p, end, insn, 8);
	p = append_lit(p, end, " at pc=0x");
	p = append_hex64(p, end, pc, 1);
	p = append_lit(p, end, " off=0x");
	p = append_hex64(p, end, off, 1);
	p = append_lit(p, end, "\n");
	write_all_stderr_async(buf, (size_t)(p - buf));
	return 0;
#else
	(void)siginfo_ptr;
	(void)ucontext_ptr;
	(void)bar0_trap_mmio;
	return 0;
#endif
}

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
	if (bar >= 6 || !g_bars[bar].present || !value ||
	    offset > g_bars[bar].size || 4 > g_bars[bar].size - offset)
		return -1;
	return rpc_mmio_read(bar, offset, value, 4);
}

int dext_pci_bar_write32(unsigned int bar, uint64_t offset, uint32_t value)
{
	if (bar >= 6 || !g_bars[bar].present ||
	    offset > g_bars[bar].size || 4 > g_bars[bar].size - offset)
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
int dext_dma_live_count(void)
{
	struct cinder_slab_pool_stats pst;
	cinder_slab_pool_get_stats(g_slab_pool, &pst);
	return (int)(pst.alloc_count - pst.free_count);
}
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
#endif /* CINDER_WITH_AMD */

/* ------------------------------------------------------------------------- */
/* Spawn / Connect to Apple-signed TinyGPU.app server                        */
/* ------------------------------------------------------------------------- */

/*
 * Resolve the TinyGPU server executable. CINDER_TINYGPU_APP may name the
 * TinyGPU.app bundle (or the executable itself); trailing slashes are ignored.
 * Unset/empty falls back to the stock /Applications location. An explicit but
 * invalid value ("/", the bare executable suffix, or one that does not fit
 * `cap`) is an error: returns NULL rather than silently using another app.
 */
static const char *tinygpu_bin_path(char *buf, size_t cap)
{
	const char *env = getenv("CINDER_TINYGPU_APP");
	if (!env || !env[0])
		return TINYGPU_DEFAULT_BIN;

	size_t len = strlen(env);
	while (len > 1 && env[len - 1] == '/')
		len--;

	const size_t suffix_len = sizeof(TINYGPU_BIN_SUFFIX) - 1;
	const bool has_suffix = len > suffix_len &&
				memcmp(env + len - suffix_len, TINYGPU_BIN_SUFFIX, suffix_len) == 0;
	if ((len == 1 && env[0] == '/') ||
	    (len == suffix_len && memcmp(env, TINYGPU_BIN_SUFFIX, suffix_len) == 0)) {
		fprintf(stderr, "[cinder] CINDER_TINYGPU_APP=%s is not a TinyGPU.app path\n", env);
		return NULL;
	}
	int n;
	if (has_suffix)
		n = snprintf(buf, cap, "%.*s", (int)len, env);
	else
		n = snprintf(buf, cap, "%.*s%s", (int)len, env, TINYGPU_BIN_SUFFIX);
	if (n < 0 || (size_t)n >= cap) {
		fprintf(stderr, "[cinder] CINDER_TINYGPU_APP too long (limit %zu bytes)\n", cap - 1);
		return NULL;
	}
	return buf;
}

/*
 * Create the private directory that holds the TinyGPU server socket. A socket placed directly in a
 * world-writable directory such as /tmp can be pre-created or swapped by another local user, so
 * the socket lives inside a fresh 0700 directory owned by this user instead. Prefers $TMPDIR when
 * the resulting socket path fits in sockaddr_un.sun_path, else /tmp.
 */
static int make_private_sock_dir(void)
{
	struct sockaddr_un probe;
	const size_t sun_cap = sizeof(probe.sun_path);
	char dir_tmpl[sizeof(g_sock_dir)];
	bool have_tmpl = false;

	const char *tmpdir = getenv("TMPDIR");
	if (tmpdir && tmpdir[0] != '\0') {
		size_t len = strlen(tmpdir);
		while (len > 1 && tmpdir[len - 1] == '/')
			len--;
		int n = snprintf(dir_tmpl, sizeof(dir_tmpl), "%.*s/cinder-tgpu.XXXXXX", (int)len, tmpdir);
		/* "<dir>/s" adds two characters plus the terminating NUL. */
		if (n > 0 && (size_t)n < sizeof(dir_tmpl) && (size_t)n + 3 <= sun_cap)
			have_tmpl = true;
	}
	if (!have_tmpl)
		snprintf(dir_tmpl, sizeof(dir_tmpl), "/tmp/cinder-tgpu.XXXXXX");

	if (!mkdtemp(dir_tmpl)) {
		fprintf(stderr, "[cinder] mkdtemp(%s) failed: %s\n", dir_tmpl, strerror(errno));
		return -1;
	}

	struct stat st;
	if (lstat(dir_tmpl, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
	    (st.st_mode & 0077) != 0) {
		fprintf(stderr, "[cinder] %s is not a private directory owned by this user\n", dir_tmpl);
		(void)rmdir(dir_tmpl);
		return -1;
	}

	memcpy(g_sock_dir, dir_tmpl, strlen(dir_tmpl) + 1);
	snprintf(g_sock_path, sizeof(g_sock_path), "%s/s", g_sock_dir);
	return 0;
}

/* Remove the socket and its private directory; async-signal-safe. */
static void remove_sock_dir(void)
{
	if (g_sock_path[0])
		(void)unlink(g_sock_path);
	if (g_sock_dir[0])
		(void)rmdir(g_sock_dir);
}

static int connect_sock_path(const char *sock_path, uint32_t timeout_ms)
{
	struct sockaddr_un addr = {0};
	addr.sun_family = AF_UNIX;
	if (!sock_path || strlen(sock_path) >= sizeof(addr.sun_path))
		return -1;
	strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);

	/* TinyGPU server accepts sequentially and may briefly refuse while listening or closing. */
	for (int attempt = 0; attempt < 25; attempt++) {
		int fd = socket(AF_UNIX, SOCK_STREAM, 0);
		if (fd < 0)
			return -1;
		if (timeout_ms > 0) {
			struct timeval tv = {
				.tv_sec  = (time_t)(timeout_ms / 1000u),
				.tv_usec = (suseconds_t)((timeout_ms % 1000u) * 1000u),
			};
			setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
			setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
		}
		if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
			int bufsize = 4 << 20;
			setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsize, sizeof(bufsize));
			setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsize, sizeof(bufsize));
			return fd;
		}
		int err = errno;
		close(fd);
		if (err != ECONNREFUSED && err != ENOENT && err != EINTR && err != EAGAIN)
			break;
		usleep(20000);
	}
	return -1;
}

int cinder_bridge_spawn_server(char *sock_path_out, size_t sock_path_cap)
{
	pid_t existing = atomic_load_explicit(&g_server_pid, memory_order_acquire);
	if (existing > 0 && g_sock_path[0]) {
		if (sock_path_out && sock_path_cap > 0) {
			if (snprintf(sock_path_out, sock_path_cap, "%s", g_sock_path) >= (int)sock_path_cap)
				return -1;
		}
		return 0;
	}

	char bin_buf[PATH_MAX];
	const char *bin_path = tinygpu_bin_path(bin_buf, sizeof(bin_buf));
	if (!bin_path)
		return -1;

	if (make_private_sock_dir() != 0)
		return -1;
	/* Both paths are stored before the flag is published so the crash handler never sees a partial pair. */
	atomic_store_explicit(&g_sock_path_ready, true, memory_order_release);

	char *argv[] = { (char *)bin_path, (char *)"server", g_sock_path, NULL };
	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init(&fa);
	posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
	posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
	pid_t child_pid = -1;
	int rc = posix_spawn(&child_pid, bin_path, &fa, NULL, argv, environ);
	posix_spawn_file_actions_destroy(&fa);
	if (rc != 0) {
		fprintf(stderr, "[cinder] posix_spawn(%s) failed: %s\n", bin_path, strerror(rc));
		cinder_bridge_stop_server();
		return -1;
	}
	atomic_store_explicit(&g_server_pid, child_pid, memory_order_release);

	/* Wait up to 3s for TinyGPU server to create the listening socket without connect+close churn. */
	for (int attempt = 0; attempt < 150; attempt++) {
		int st = 0;
		pid_t wr = waitpid(child_pid, &st, WNOHANG);
		if (wr == child_pid) {
			atomic_store_explicit(&g_server_pid, -1, memory_order_release);
			fprintf(stderr, "[cinder] TinyGPU server exited prematurely during startup\n");
			cinder_bridge_stop_server();
			return -1;
		}
		struct stat sst;
		if (lstat(g_sock_path, &sst) == 0 && S_ISSOCK(sst.st_mode)) {
			if (sock_path_out && sock_path_cap > 0) {
				if (snprintf(sock_path_out, sock_path_cap, "%s", g_sock_path) >= (int)sock_path_cap) {
					cinder_bridge_stop_server();
					return -1;
				}
			}
			return 0;
		}
		usleep(20000);
	}

	fprintf(stderr, "[cinder] Timed out waiting for TinyGPU socket at %s\n", g_sock_path);
	cinder_bridge_stop_server();
	return -1;
}

const char *cinder_bridge_server_sock_path(void)
{
	return g_sock_path[0] ? g_sock_path : NULL;
}

void cinder_bridge_stop_server(void)
{
	pthread_mutex_lock(&g_rpc_lock);
	if (g_sock >= 0) {
		close(g_sock);
		g_sock = -1;
	}
	pthread_mutex_unlock(&g_rpc_lock);

	pid_t pid = atomic_exchange_explicit(&g_server_pid, -1, memory_order_acq_rel);
	if (pid > 0) {
		kill(pid, SIGTERM);
		waitpid(pid, NULL, 0);
	}
	atomic_store_explicit(&g_sock_path_ready, false, memory_order_release);
	remove_sock_dir();
	g_sock_path[0] = '\0';
	g_sock_dir[0]  = '\0';
}

int cinder_bridge_probe_device(int sock_fd, uint32_t dev_id,
			       struct cinder_bridge_probe_entry *out)
{
	if (sock_fd < 0 || !out)
		return -1;
	memset(out, 0, sizeof(*out));

	tgpu_req_t req = { .cmd = CMD_CFG_READ, .dev_id = dev_id, .arg0 = 0x00, .arg1 = 4 };
	tgpu_resp_t resp = {0};
	if (rpc_call_fd(sock_fd, &req, &resp, NULL) != 0)
		return -1;
	uint32_t id_reg = (uint32_t)resp.resp0;
	uint16_t vendor = (uint16_t)(id_reg & 0xFFFFu);
	uint16_t device = (uint16_t)(id_reg >> 16);
	if (vendor == 0x0000u || vendor == 0xFFFFu)
		return -1;

	uint32_t class_reg = 0, subsys_reg = 0, bar0_lo = 0, bar0_hi = 0;
	req.arg0 = 0x08;
	if (rpc_call_fd(sock_fd, &req, &resp, NULL) == 0)
		class_reg = (uint32_t)resp.resp0;
	req.arg0 = 0x2C;
	if (rpc_call_fd(sock_fd, &req, &resp, NULL) == 0)
		subsys_reg = (uint32_t)resp.resp0;
	req.arg0 = 0x10;
	if (rpc_call_fd(sock_fd, &req, &resp, NULL) == 0) {
		bar0_lo = (uint32_t)resp.resp0;
		if (bar0_lo != 0 && !(bar0_lo & 1u) && ((bar0_lo >> 1) & 0x3u) == 0x2u) {
			req.arg0 = 0x14;
			if (rpc_call_fd(sock_fd, &req, &resp, NULL) == 0)
				bar0_hi = (uint32_t)resp.resp0;
		}
	}

	out->dev_id       = dev_id;
	out->vendor_id    = vendor;
	out->device_id    = device;
	out->revision_id  = (uint8_t)(class_reg & 0xFFu);
	out->class_code   = class_reg >> 8;
	out->subvendor_id = (uint16_t)(subsys_reg & 0xFFFFu);
	out->subdevice_id = (uint16_t)(subsys_reg >> 16);
	out->bar0         = (uint64_t)(bar0_lo & ~0xFULL) | ((uint64_t)bar0_hi << 32);
	return 0;
}

int cinder_bridge_probe_pci_on_sock(const char *sock_path,
				    struct cinder_bridge_probe_entry *out,
				    size_t max_entries,
				    size_t *count_out)
{
	if (count_out)
		*count_out = 0;
	if (!sock_path || !sock_path[0])
		return -1;

	int fd = -1;
	struct cinder_bridge_probe_entry first = {0};
	bool have_first = false;

	/* Retry briefly if TinyGPU server hits EOF while finishing startup or prior Stop_Impl. */
	for (int attempt = 0; attempt < 15; attempt++) {
		fd = connect_sock_path(sock_path, 3000);
		if (fd < 0)
			return -1;
		if (cinder_bridge_probe_device(fd, 0, &first) == 0) {
			have_first = true;
			break;
		}
		close(fd);
		fd = -1;
		usleep(20000);
	}
	if (!have_first)
		return 0;

	size_t found = 0;
	if (out && found < max_entries)
		out[found] = first;
	found++;

	for (uint32_t d = 1; d < CINDER_BRIDGE_MAX_PROBE_DEVS; d++) {
		struct cinder_bridge_probe_entry entry;
		if (cinder_bridge_probe_device(fd, d, &entry) != 0)
			continue;
		/* Stock single-GPU TinyGPU.app ignores dev_id and echoes device 0 on every index. */
		if (entry.vendor_id == first.vendor_id &&
		    entry.device_id == first.device_id &&
		    entry.bar0 == first.bar0) {
			break;
		}
		if (out && found < max_entries)
			out[found] = entry;
		found++;
	}
	close(fd);
	/* Give TinyGPU.app's Stop_Impl a brief settle window to release _g_client_active. */
	usleep(50000);
	if (count_out)
		*count_out = found;
	return 0;
}

int cinder_bridge_probe_devices(struct cinder_bridge_probe_entry *out,
				size_t max_entries,
				size_t *count_out)
{
	bool spawned_here = false;
	char sock_buf[128];
	const char *sock = cinder_bridge_server_sock_path();
	if (!sock) {
		if (cinder_bridge_spawn_server(sock_buf, sizeof(sock_buf)) != 0)
			return -1;
		sock = sock_buf;
		spawned_here = true;
	}
	int rc = cinder_bridge_probe_pci_on_sock(sock, out, max_entries, count_out);
	if (spawned_here)
		cinder_bridge_stop_server();
	return rc;
}

#if CINDER_WITH_AMD
int cinder_bridge_open(const struct cinder_bridge_config *cfg)
{
	size_t slab_count = (cfg && cfg->slab_count) ? cfg->slab_count : 4;
	size_t max_slabs  = (cfg && cfg->max_slab_count) ? cfg->max_slab_count : slab_count;
	size_t slab_size  = (cfg && cfg->slab_size_bytes) ? cfg->slab_size_bytes : (64ULL << 20);
	g_irq_poll_us     = (cfg && cfg->irq_poll_us) ? cfg->irq_poll_us : 200;
	g_dev_id          = cfg ? cfg->dev_id : 0;

	if (atomic_load_explicit(&g_server_pid, memory_order_acquire) <= 0 || !g_sock_path[0]) {
		if (cinder_bridge_spawn_server(NULL, 0) != 0) {
			cinder_bridge_close();
			return -1;
		}
	}

	int fd = connect_sock_path(g_sock_path, 0);
	if (fd < 0) {
		fprintf(stderr, "[cinder] Failed connecting to TinyGPU server at %s\n", g_sock_path);
		cinder_bridge_close();
		return -1;
	}
	pthread_mutex_lock(&g_rpc_lock);
	g_sock = fd;
	pthread_mutex_unlock(&g_rpc_lock);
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

	struct cinder_slab_pool_config pcfg = {
		.initial_slabs   = slab_count,
		.max_slabs       = max_slabs,
		.slab_size_bytes = slab_size,
		.page_size       = CINDER_PAGE_SIZE,
		.verbose         = true,
	};
	if (cinder_slab_pool_create(&pcfg, &g_tinygpu_slab_ops, &g_slab_pool) != 0) {
		cinder_bridge_close();
		return -1;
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
	struct cinder_slab_pool_stats pst;
	cinder_slab_pool_get_stats(g_slab_pool, &pst);
	out->dart_pool_bytes   = pst.pool_bytes;
	out->dart_used_bytes   = pst.used_bytes;
	out->dart_peak_bytes   = pst.peak_bytes;
	out->dart_alloc_count  = pst.alloc_count;
	out->dart_free_count   = pst.free_count;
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
	return cinder_slab_pool_va_to_slab(g_slab_pool, va, slab_id, slab_off, slab_rem);
}

int cinder_bridge_slab_fd(uint32_t slab_id, size_t *slab_size)
{
	return cinder_slab_pool_slab_fd(g_slab_pool, slab_id, slab_size);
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

	pthread_mutex_lock(&g_vmap_lock);
	for (size_t i = 0; i < CINDER_MAX_VMAPS; i++) {
		if (g_vmaps[i].in_use) {
			mach_vm_deallocate(mach_task_self(), g_vmaps[i].addr, g_vmaps[i].size);
			g_vmaps[i].in_use = false;
			g_vmaps[i].addr = 0;
			g_vmaps[i].size = 0;
		}
	}
	pthread_mutex_unlock(&g_vmap_lock);

	if (g_slab_pool) {
		cinder_slab_pool_destroy(g_slab_pool);
		g_slab_pool = NULL;
	}

	cinder_bridge_stop_server();
}
#endif /* CINDER_WITH_AMD */
void cinder_bridge_crash_cleanup_async_safe(void)
{
	pid_t pid = atomic_exchange_explicit(&g_server_pid, -1, memory_order_acq_rel);
	if (pid > 0)
		(void)kill(pid, SIGTERM);
	if (atomic_exchange_explicit(&g_sock_path_ready, false, memory_order_acq_rel))
		remove_sock_dir();
}
