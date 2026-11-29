#ifndef CINDER_TINYGPU_BRIDGE_H
#define CINDER_TINYGPU_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct cinder_bridge_config {
	size_t slab_count;      /* number of CreateDMA slabs (default 4) */
	size_t slab_size_bytes; /* size per slab, multiple of 16 KiB (default 64 MiB) */
	bool   reset_on_open;   /* issue TinyGPURPC::Reset before probe */
	unsigned int irq_poll_us; /* IH-ring poll interval in microseconds (default 200) */
};

struct cinder_bridge_stats {
	uint16_t vendor_id;
	uint16_t device_id;
	uint8_t  revision_id;
	uint64_t bar_size[6];
	uint64_t dart_pool_bytes;
	uint64_t dart_used_bytes;
	uint64_t dart_peak_bytes;
	uint64_t dart_alloc_count;
	uint64_t dart_free_count;
	uint64_t irq_poll_ticks;
	uint64_t irq_handled_count;
	uint64_t bar0_trap_reads;
	uint64_t bar0_trap_writes;
};

int  cinder_bridge_open(const struct cinder_bridge_config *cfg);
int  cinder_bridge_handle_bar0_fault(void *siginfo_ptr, void *ucontext_ptr);
int  cinder_bridge_start_irq_poller(void);
void cinder_bridge_stop_irq_poller(void);
void cinder_bridge_get_stats(struct cinder_bridge_stats *out);
void cinder_bridge_close(void);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_TINYGPU_BRIDGE_H */
