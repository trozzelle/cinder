/*
 * Cinder Stage 0: tinygpu_bridge.c
 *
 * Bridges mac_linuxgpu's LINUXU_DEXT_DK hardware seams (rt/dext_pci.h,
 * rt/dext_dma.h, dext_mem_*, and rt_irq) onto the unmodified, Apple-signed
 * TinyGPU.app DriverKit UserClient (org.tinygrad.tinygpu.driver2) in plain
 * macOS userspace — keeping SIP enabled.
 */

#include "tinygpu_bridge.h"

#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <rt/dext_dma.h>
#include <rt/dext_pci.h>

/* TinyGPUDriverUserClient.iig RPC selectors */
enum tinygpu_rpc {
	TINYGPU_RPC_READ_CFG    = 0,
	TINYGPU_RPC_WRITE_CFG   = 1,
	TINYGPU_RPC_RESET       = 2,
	TINYGPU_RPC_PREPARE_DMA = 3,
};

#define CINDER_PAGE_SIZE 16384ULL
#define CINDER_MAX_SLABS 16
#define CINDER_MAX_VMAPS 1024

/* Symbols provided by libmacamgdu-cinder.a */
extern int  rt_mmio_slot_info(uint32_t token, uint8_t *mem_index, uint64_t *size);
extern void linuxu_aperture_set(uintptr_t base, uint64_t size);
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

struct bar_mapping {
	bool     present;
	uint8_t  type;
	uint64_t pci_base;
	uint64_t size;
	uint8_t *ptr;
};

struct dma_slab {
	uint8_t *cpu_base;
	size_t   size;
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
	bool          in_use;
	mach_vm_address_t addr;
	mach_vm_size_t    size;
};

static io_connect_t g_conn = IO_OBJECT_NULL;
static struct bar_mapping g_bars[6];
static uint16_t g_vendor_id, g_device_id, g_subsys_vendor, g_subsys_device;
static uint32_t g_class_code;
static uint8_t  g_revision_id;
static int      g_transport_fault = DEXT_PCI_FAULT_NONE;
static uint64_t g_transport_fault_offset = 0;
static void   (*g_fault_hook)(int) = NULL;
static unsigned int g_dma_bits = 44;

/* DART slab allocator */
static pthread_mutex_t g_dma_lock = PTHREAD_MUTEX_INITIALIZER;
static struct dma_slab  g_slabs[CINDER_MAX_SLABS];
static size_t           g_slab_count = 0;
static struct dma_block *g_blocks = NULL;
static uint64_t         g_pool_bytes = 0;
static uint64_t         g_used_bytes = 0;
static uint64_t         g_peak_bytes = 0;
static uint64_t         g_alloc_count = 0;
static uint64_t         g_free_count = 0;
static uint64_t         g_max_iova_end = 0;

/* vmap tracker */
static pthread_mutex_t g_vmap_lock = PTHREAD_MUTEX_INITIALIZER;
static struct vmap_record g_vmaps[CINDER_MAX_VMAPS];

/* IH-ring poller */
static pthread_t    g_irq_thread;
static atomic_bool  g_irq_running = false;
static unsigned int g_irq_poll_us = 200;
static atomic_uint_fast64_t g_irq_ticks = 0;
static atomic_uint_fast64_t g_irq_handled = 0;

static inline size_t align_up(size_t n, size_t align)
{
	return (n + align - 1) & ~(align - 1);
}

/* ------------------------------------------------------------------------- */
/* PCI Config Space via TinyGPUDriverUserClient                              */
/* ------------------------------------------------------------------------- */

static int tinygpu_cfg_read(uint32_t off, uint32_t size, uint32_t *out)
{
	if (g_conn == IO_OBJECT_NULL || !out)
		return -1;
	uint64_t in[2] = { off, size };
	uint64_t val = 0;
	uint32_t out_cnt = 1;
	kern_return_t kr = IOConnectCallScalarMethod(
		g_conn, TINYGPU_RPC_READ_CFG, in, 2, &val, &out_cnt);
	if (kr != KERN_SUCCESS)
		return -1;
	*out = (uint32_t)val;
	return 0;
}

static int tinygpu_cfg_write(uint32_t off, uint32_t size, uint32_t val)
{
	if (g_conn == IO_OBJECT_NULL)
		return -1;
	uint64_t in[3] = { off, size, val };
	kern_return_t kr = IOConnectCallScalarMethod(
		g_conn, TINYGPU_RPC_WRITE_CFG, in, 3, NULL, NULL);
	return (kr == KERN_SUCCESS) ? 0 : -1;
}

/* ------------------------------------------------------------------------- */
/* DART Slab Pool                                                            */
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
	if (g_slab_count >= CINDER_MAX_SLABS)
		return -1;
	slab_size = align_up(slab_size, CINDER_PAGE_SIZE);
	if (slab_size < 2 * CINDER_PAGE_SIZE)
		slab_size = 2 * CINDER_PAGE_SIZE;

	mach_vm_address_t addr = 0;
	mach_vm_size_t out_size = 0;
	kern_return_t kr = IOConnectMapMemory64(
		g_conn, (uint32_t)slab_size, mach_task_self(),
		&addr, &out_size, kIOMapAnywhere);
	if (kr != KERN_SUCCESS || !addr || out_size < slab_size) {
		fprintf(stderr, "[cinder] CreateDMA(%zu MiB) failed: kr=0x%x out=%llu\n",
			slab_size >> 20, kr, (unsigned long long)out_size);
		return -1;
	}

	uint8_t *base = (uint8_t *)(uintptr_t)addr;
	/*
	 * Stock TinyGPUDriver::CreateDMA writes [iova0, len0, ..., 0, 0] at
	 * byte offset IOVMPageSize (16384). Copy them out, then zero page 1.
	 */
	uint64_t segs[64];
	memcpy(segs, base + CINDER_PAGE_SIZE, sizeof(segs));
	memset(base + CINDER_PAGE_SIZE, 0, CINDER_PAGE_SIZE);

	g_slabs[g_slab_count].cpu_base = base;
	g_slabs[g_slab_count].size = (size_t)out_size;
	g_slab_count++;

	size_t off = 0;
	unsigned seg_idx = 0;
	pthread_mutex_lock(&g_dma_lock);
	while (seg_idx < 32) {
		uint64_t iova = segs[seg_idx * 2];
		uint64_t len  = segs[seg_idx * 2 + 1];
		if (len == 0)
			break;
		if (off + len > out_size)
			break;
		add_free_extent_locked(base + off, iova, (size_t)len);
		fprintf(stderr,
			"[cinder] DART slab #%zu seg %u: cpu=%p iova=0x%012llx len=%llu MiB\n",
			g_slab_count - 1, seg_idx, (void *)(base + off),
			(unsigned long long)iova, (unsigned long long)(len >> 20));
		off += (size_t)len;
		seg_idx++;
	}
	pthread_mutex_unlock(&g_dma_lock);

	if (seg_idx == 0) {
		fprintf(stderr, "[cinder] CreateDMA slab returned 0 DMA segments\n");
		return -1;
	}
	return 0;
}

int dext_dma_alloc_coherent(size_t size, void **cpu_addr, uint64_t *iova)
{
	if (!size || !cpu_addr || !iova)
		return -1;
	size_t need = align_up(size, CINDER_PAGE_SIZE);

	pthread_mutex_lock(&g_dma_lock);
	struct dma_block *best = NULL;
	for (struct dma_block *b = g_blocks; b; b = b->next) {
		if (b->used || b->size < need)
			continue;
		if (!best || b->size < best->size)
			best = b;
	}
	if (!best) {
		pthread_mutex_unlock(&g_dma_lock);
		fprintf(stderr, "[cinder] DART slab OOM: requested=%zu (used=%llu / pool=%llu)\n",
			need, (unsigned long long)g_used_bytes, (unsigned long long)g_pool_bytes);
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

	/* Coalesce with contiguous next block */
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
	/* Coalesce with contiguous prev block */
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
/* BAR0 CPU Aperture & Direct BAR MMIO                                       */
/* ------------------------------------------------------------------------- */

void *dext_bar0_cpu_map(uint64_t offset, uint64_t size)
{
	if (!g_bars[0].present || !g_bars[0].ptr)
		return NULL;
	if (offset > g_bars[0].size || size > g_bars[0].size - offset)
		return NULL;
	return g_bars[0].ptr + offset;
}

int dext_bar0_cpu_unmap(const void *address)
{
	if (!g_bars[0].present || !g_bars[0].ptr || !address)
		return -1;
	uintptr_t p = (uintptr_t)address;
	uintptr_t b = (uintptr_t)g_bars[0].ptr;
	return (p >= b && p < b + g_bars[0].size) ? 0 : -1;
}

int dext_bar0_cpu_contains(const void *address, size_t size)
{
	if (!g_bars[0].present || !g_bars[0].ptr || !address)
		return 0;
	uintptr_t p = (uintptr_t)address;
	uintptr_t b = (uintptr_t)g_bars[0].ptr;
	if (p < b || p >= b + g_bars[0].size)
		return 0;
	return (size <= (b + g_bars[0].size) - p) ? 1 : 0;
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

static inline uint8_t *resolve_bar_ptr(uint32_t token, uint64_t off, size_t width)
{
	uint8_t bar = 0;
	uint64_t sz = 0;
	if (rt_mmio_slot_info(token, &bar, &sz) != 0)
		return NULL;
	if (bar >= 6 || !g_bars[bar].present || !g_bars[bar].ptr)
		return NULL;
	if (off > g_bars[bar].size || width > g_bars[bar].size - off)
		return NULL;
	return g_bars[bar].ptr + off;
}

int dext_mem_read8(uint32_t token, uint64_t off, uint8_t *value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 1);
	if (!p || !value) return -1;
	*value = *(volatile uint8_t *)p;
	__asm__ volatile("dmb ld" ::: "memory");
	return 0;
}

int dext_mem_read16(uint32_t token, uint64_t off, uint16_t *value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 2);
	if (!p || !value) return -1;
	*value = *(volatile uint16_t *)p;
	__asm__ volatile("dmb ld" ::: "memory");
	return 0;
}

int dext_mem_read32(uint32_t token, uint64_t off, uint32_t *value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 4);
	if (!p || !value) return -1;
	*value = *(volatile uint32_t *)p;
	__asm__ volatile("dmb ld" ::: "memory");
	return 0;
}

int dext_mem_read64(uint32_t token, uint64_t off, uint64_t *value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 8);
	if (!p || !value) return -1;
	*value = *(volatile uint64_t *)p;
	__asm__ volatile("dmb ld" ::: "memory");
	return 0;
}

int dext_mem_write8(uint32_t token, uint64_t off, uint8_t value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 1);
	if (!p) return -1;
	__asm__ volatile("dmb st" ::: "memory");
	*(volatile uint8_t *)p = value;
	return 0;
}

int dext_mem_write16(uint32_t token, uint64_t off, uint16_t value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 2);
	if (!p) return -1;
	__asm__ volatile("dmb st" ::: "memory");
	*(volatile uint16_t *)p = value;
	return 0;
}

int dext_mem_write32(uint32_t token, uint64_t off, uint32_t value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 4);
	if (!p) return -1;
	__asm__ volatile("dmb st" ::: "memory");
	*(volatile uint32_t *)p = value;
	return 0;
}

int dext_mem_write64(uint32_t token, uint64_t off, uint64_t value)
{
	uint8_t *p = resolve_bar_ptr(token, off, 8);
	if (!p) return -1;
	__asm__ volatile("dmb st" ::: "memory");
	*(volatile uint64_t *)p = value;
	return 0;
}

int dext_pci_bar_read32(unsigned int bar, uint64_t offset, uint32_t *value)
{
	if (bar >= 6 || !g_bars[bar].present || !g_bars[bar].ptr || !value)
		return -1;
	if (offset + 4 > g_bars[bar].size)
		return -1;
	*value = *(volatile uint32_t *)(g_bars[bar].ptr + offset);
	__asm__ volatile("dmb ld" ::: "memory");
	return 0;
}

int dext_pci_bar_write32(unsigned int bar, uint64_t offset, uint32_t value)
{
	if (bar >= 6 || !g_bars[bar].present || !g_bars[bar].ptr)
		return -1;
	if (offset + 4 > g_bars[bar].size)
		return -1;
	__asm__ volatile("dmb st" ::: "memory");
	*(volatile uint32_t *)(g_bars[bar].ptr + offset) = value;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* PCI Seam (rt/dext_pci.h)                                                  */
/* ------------------------------------------------------------------------- */

int dext_pci_config_read8(uint64_t offset, uint8_t *value)
{
	uint32_t v = 0;
	if (tinygpu_cfg_read((uint32_t)offset, 1, &v) != 0)
		return -1;
	*value = (uint8_t)v;
	return 0;
}

int dext_pci_config_read16(uint64_t offset, uint16_t *value)
{
	uint32_t v = 0;
	if (tinygpu_cfg_read((uint32_t)offset, 2, &v) != 0)
		return -1;
	*value = (uint16_t)v;
	return 0;
}

int dext_pci_config_read32(uint64_t offset, uint32_t *value)
{
	return tinygpu_cfg_read((uint32_t)offset, 4, value);
}

int dext_pci_config_write8(uint64_t offset, uint8_t value)
{
	return tinygpu_cfg_write((uint32_t)offset, 1, value);
}

int dext_pci_config_write16(uint64_t offset, uint16_t value)
{
	return tinygpu_cfg_write((uint32_t)offset, 2, value);
}

int dext_pci_config_write32(uint64_t offset, uint32_t value)
{
	return tinygpu_cfg_write((uint32_t)offset, 4, value);
}

int dext_pci_snapshot(struct dext_pci_snapshot *snap)
{
	if (!snap || g_conn == IO_OBJECT_NULL)
		return -1;
	memset(snap, 0, sizeof(*snap));
	snap->vendor = g_vendor_id;
	snap->device = g_device_id;
	snap->subsystem_vendor = g_subsys_vendor;
	snap->subsystem_device = g_subsys_device;
	snap->class_code = g_class_code;
	snap->revision = g_revision_id;
	snap->bus = 0;
	snap->slot = 0;
	snap->function = 0;
	for (int i = 0; i < 6; i++) {
		if (!g_bars[i].present)
			continue;
		snap->bar[i].present = 1;
		snap->bar[i].memory_index = (uint8_t)i;
		snap->bar[i].type = g_bars[i].type;
		snap->bar[i].base = g_bars[i].pci_base;
		snap->bar[i].size = g_bars[i].size;
	}
	return 0;
}

int dext_pci_function_reset(void)
{
	if (g_conn == IO_OBJECT_NULL)
		return -1;
	kern_return_t kr = IOConnectCallScalarMethod(
		g_conn, TINYGPU_RPC_RESET, NULL, 0, NULL, NULL);
	return (kr == KERN_SUCCESS) ? 0 : -1;
}

int dext_pci_irq_status(unsigned int *armed_vectors, unsigned int *type)
{
	if (armed_vectors)
		*armed_vectors = 1;
	if (type)
		*type = DEXT_PCI_IRQ_MSI;
	return 0;
}

int dext_pci_removed(void)
{
	return (g_conn == IO_OBJECT_NULL) ? 1 : 0;
}

int dext_pci_transport_fault(void)
{
	return g_transport_fault;
}

uint64_t dext_pci_transport_fault_offset(void)
{
	return g_transport_fault_offset;
}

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

void dext_pci_set_fault_hook(void (*hook)(int fault))
{
	g_fault_hook = hook;
}

/* Unused lifecycle hooks declared in dext_dma.h / dext_pci.h */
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
/* Open / Close TinyGPU UserClient                                           */
/* ------------------------------------------------------------------------- */

static io_service_t find_tinygpu_service(void)
{
	io_service_t svc = IOServiceGetMatchingService(
		kIOMainPortDefault, IOServiceNameMatching("tinygpu"));
	if (svc != IO_OBJECT_NULL)
		return svc;
	return IOServiceGetMatchingService(
		kIOMainPortDefault, IOServiceMatching("TinyGPUDriver"));
}

int cinder_bridge_open(const struct cinder_bridge_config *cfg)
{
	size_t slab_count = (cfg && cfg->slab_count) ? cfg->slab_count : 4;
	size_t slab_size  = (cfg && cfg->slab_size_bytes) ? cfg->slab_size_bytes : (64ULL << 20);
	g_irq_poll_us     = (cfg && cfg->irq_poll_us) ? cfg->irq_poll_us : 200;

	io_service_t svc = find_tinygpu_service();
	if (svc == IO_OBJECT_NULL) {
		fprintf(stderr, "[cinder] TinyGPU IOService not found. Is TinyGPU.app approved in System Settings?\n");
		return -1;
	}

	kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &g_conn);
	IOObjectRelease(svc);
	if (kr != KERN_SUCCESS || g_conn == IO_OBJECT_NULL) {
		fprintf(stderr, "[cinder] IOServiceOpen(TinyGPU) failed: 0x%x\n", kr);
		g_conn = IO_OBJECT_NULL;
		return -1;
	}

	if (cfg && cfg->reset_on_open) {
		fprintf(stderr, "[cinder] Issuing TinyGPURPC::Reset...\n");
		if (dext_pci_function_reset() != 0)
			fprintf(stderr, "[cinder] Warning: Reset failed, continuing\n");
		usleep(200000);
	}

	uint32_t id_reg = 0, class_reg = 0, subsys_reg = 0;
	if (tinygpu_cfg_read(0x00, 4, &id_reg) != 0 ||
	    tinygpu_cfg_read(0x08, 4, &class_reg) != 0 ||
	    tinygpu_cfg_read(0x2C, 4, &subsys_reg) != 0) {
		fprintf(stderr, "[cinder] Failed to read PCI config header\n");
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
		"[cinder] Opened TinyGPU: PCI %04x:%04x rev 0x%02x subsys %04x:%04x class 0x%06x\n",
		g_vendor_id, g_device_id, g_revision_id,
		g_subsys_vendor, g_subsys_device, g_class_code);

	/* Map active BARs (0, 2, 5 for AMD RDNA4; probe all 0..5 cleanly) */
	memset(g_bars, 0, sizeof(g_bars));
	for (uint32_t bar = 0; bar < 6; bar++) {
		uint32_t lo = 0, hi = 0;
		if (tinygpu_cfg_read(0x10 + bar * 4, 4, &lo) != 0)
			continue;
		if (lo == 0 || (lo & 1u)) /* absent or I/O BAR */
			continue;
		bool is64 = ((lo >> 1) & 0x3u) == 0x2u;
		uint64_t pci_base = (uint64_t)(lo & ~0xFULL);
		if (is64 && bar + 1 < 6) {
			if (tinygpu_cfg_read(0x10 + (bar + 1) * 4, 4, &hi) == 0)
				pci_base |= ((uint64_t)hi << 32);
		}

		mach_vm_address_t addr = 0;
		mach_vm_size_t sz = 0;
		kr = IOConnectMapMemory64(g_conn, bar, mach_task_self(),
					  &addr, &sz, kIOMapAnywhere);
		if (kr == KERN_SUCCESS && addr && sz > 0) {
			g_bars[bar].present  = true;
			g_bars[bar].type     = is64 ? 2 : 0;
			g_bars[bar].pci_base = pci_base;
			g_bars[bar].size     = (uint64_t)sz;
			g_bars[bar].ptr      = (uint8_t *)(uintptr_t)addr;
			fprintf(stderr,
				"[cinder] BAR%u mapped: pci=0x%012llx size=%llu KiB cpu=%p\n",
				bar, (unsigned long long)pci_base,
				(unsigned long long)(sz >> 10), (void *)g_bars[bar].ptr);
		}
		if (is64)
			bar++; /* skip upper dword slot */
	}

	if (!g_bars[0].present || !g_bars[5].present) {
		fprintf(stderr, "[cinder] Required BAR0 or BAR5 missing!\n");
		cinder_bridge_close();
		return -1;
	}

	linuxu_aperture_set((uintptr_t)g_bars[0].ptr, g_bars[0].size);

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
}

void cinder_bridge_close(void)
{
	cinder_bridge_stop_irq_poller();
	if (g_conn != IO_OBJECT_NULL) {
		IOServiceClose(g_conn);
		g_conn = IO_OBJECT_NULL;
	}
}
