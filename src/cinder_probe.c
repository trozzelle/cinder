/*
 * Cinder Stage 0: cinder_probe.c
 *
 * Minimal zero-SIP feasibility probe: opens unmodified Apple-signed
 * TinyGPU.app via tinygpu_bridge, boots unmodified upstream Linux
 * amdgpu + amdkfd via mac_linuxgpu's linuxu_driver_bootstrap(), and
 * reports live R9700 probe + compute readiness.
 */

#include "tinygpu_bridge.h"

#include <execinfo.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <rt/bootstrap.h>
#include <rt/compute.h>
#include <rt/klog.h>

static void event_sink(const char *text)
{
	if (text)
		fprintf(stderr, "[klog-event] %s\n", text);
}

static uint64_t g_klog_cur = 0;

static void dump_klog(uint64_t *cursor)
{
	char buf[LINUXU_KLOG_CAPACITY + 1];
	uint64_t end = 0;
	for (;;) {
		size_t n = klog_read(cursor, buf, LINUXU_KLOG_CAPACITY, &end);
		if (n == 0)
			break;
		fwrite(buf, 1, n, stderr);
		if (*cursor >= end)
			break;
	}
	fflush(stderr);
}

static void crash_handler(int sig, siginfo_t *si, void *uap)
{
	if ((sig == SIGSEGV || sig == SIGBUS) && cinder_bridge_handle_bar0_fault(si, uap))
		return;
	fprintf(stderr, "\n=== CRASH: signal %d si_code=%d fault_addr=%p ===\n",
		sig, si ? si->si_code : 0, si ? si->si_addr : NULL);
	void *frames[32];
	int nf = backtrace(frames, 32);
	backtrace_symbols_fd(frames, nf, STDERR_FILENO);
	fprintf(stderr, "\n=== klog up to crash ===\n");
	dump_klog(&g_klog_cur);
	cinder_bridge_close();
	_exit(128 + sig);
}

struct rt_device;
struct pci_dev;

extern struct rt_device *rt_device_alloc(void);
extern void              rt_device_free(struct rt_device *dev);
extern struct pci_dev   *rt_device_get_pdev(struct rt_device *dev);
extern int               rt_pci_probe_result(struct pci_dev *dev);
extern int               fw_table_register_embedded(void);
extern size_t            fw_table_count(void);
extern unsigned int      amdgpu_pp_feature_mask;

#define CINDER_PP_PCIE_DPM_MASK 0x4u

static void usage(const char *argv0)
{
	fprintf(stderr,
		"Usage: %s [--reset] [--no-pcie-dpm] [--pp-mask HEX] [--slabs N] [--slab-mib M] [--irq-poll-us U]\n",
		argv0);
}

int main(int argc, char **argv)
{
	struct cinder_bridge_config cfg = {
		.slab_count = 4,
		.slab_size_bytes = 64ULL << 20,
		.reset_on_open = false,
		.irq_poll_us = 200,
	};

	bool disable_pcie_dpm = true;
	bool custom_pp_mask = false;
	unsigned int pp_mask_val = 0;

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--reset") == 0) {
			cfg.reset_on_open = true;
		} else if (strcmp(argv[i], "--no-pcie-dpm") == 0) {
			disable_pcie_dpm = true;
		} else if (strcmp(argv[i], "--allow-pcie-dpm") == 0) {
			disable_pcie_dpm = false;
		} else if (strcmp(argv[i], "--pp-mask") == 0 && i + 1 < argc) {
			custom_pp_mask = true;
			pp_mask_val = (unsigned int)strtoul(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--slabs") == 0 && i + 1 < argc) {
			cfg.slab_count = (size_t)strtoull(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--slab-mib") == 0 && i + 1 < argc) {
			cfg.slab_size_bytes = (size_t)strtoull(argv[++i], NULL, 0) << 20;
		} else if (strcmp(argv[i], "--irq-poll-us") == 0 && i + 1 < argc) {
			cfg.irq_poll_us = (unsigned int)strtoul(argv[++i], NULL, 0);
		} else {
			usage(argv[0]);
			return 2;
		}
	}

	fprintf(stderr, "=== Cinder Stage 0 Probe (Zero-SIP TinyGPU -> upstream amdgpu) ===\n");

	if (cinder_bridge_open(&cfg) != 0)
		return 1;

	struct rt_device *rdev = rt_device_alloc();
	if (!rdev) {
		fprintf(stderr, "[cinder] rt_device_alloc() failed\n");
		cinder_bridge_close();
		return 1;
	}

	if (cinder_bridge_start_irq_poller() != 0) {
		fprintf(stderr, "[cinder] Failed to start IH-ring poller\n");
		rt_device_free(rdev);
		cinder_bridge_close();
		return 1;
	}

	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_sigaction = crash_handler;
	sa.sa_flags = SA_SIGINFO;
	sigaction(SIGSEGV, &sa, NULL);
	sigaction(SIGBUS, &sa, NULL);
	sigaction(SIGABRT, &sa, NULL);

	/* Compute-only probe (amdgpu.dc=0), matching mac_linuxgpu default */
	(void)linuxu_driver_set_display(0);
	if (custom_pp_mask) {
		amdgpu_pp_feature_mask = pp_mask_val;
	} else if (disable_pcie_dpm) {
		amdgpu_pp_feature_mask &= ~CINDER_PP_PCIE_DPM_MASK;
	}
	fprintf(stderr, "[cinder] amdgpu_pp_feature_mask=0x%08x\n", amdgpu_pp_feature_mask);
	klog_set_event_sink(event_sink);
	g_klog_cur = 0;

	int fw_errs = fw_table_register_embedded();
	fprintf(stderr, "[cinder] Registered %zu embedded firmware images (errs=%d)\n",
		fw_table_count(), fw_errs);

	fprintf(stderr, "[cinder] Calling linuxu_driver_bootstrap()...\n");
	int boot_rc = linuxu_driver_bootstrap();
	int probe_rc = (boot_rc == 0) ? rt_pci_probe_result(rt_device_get_pdev(rdev)) : boot_rc;

	fprintf(stderr, "\n=== Linux amdgpu klog ===\n");
	dump_klog(&g_klog_cur);

	struct cinder_bridge_stats st;
	cinder_bridge_get_stats(&st);

	fprintf(stderr, "\n=== Stage 0 Result ===\n");
	fprintf(stderr, "PCI device:       %04x:%04x (rev 0x%02x)\n",
		st.vendor_id, st.device_id, st.revision_id);
	fprintf(stderr, "bootstrap rc:     %d\n", boot_rc);
	fprintf(stderr, "pci probe rc:     %d (%s)\n", probe_rc,
		probe_rc == 0 ? "PASS" : "FAIL");
	fprintf(stderr, "DART slab pool:   %llu MiB (used=%llu KiB, peak=%llu KiB, allocs=%llu, frees=%llu)\n",
		(unsigned long long)(st.dart_pool_bytes >> 20),
		(unsigned long long)(st.dart_used_bytes >> 10),
		(unsigned long long)(st.dart_peak_bytes >> 10),
		(unsigned long long)st.dart_alloc_count,
		(unsigned long long)st.dart_free_count);
	fprintf(stderr, "IH poller:        ticks=%llu handled=%llu\n",
		(unsigned long long)st.irq_poll_ticks,
		(unsigned long long)st.irq_handled_count);
	fprintf(stderr, "BAR0 traps:       reads=%llu writes=%llu\n",
		(unsigned long long)st.bar0_trap_reads,
		(unsigned long long)st.bar0_trap_writes);

	if (boot_rc == 0) {
		fprintf(stderr, "[cinder] Shutting down upstream driver...\n");
		linuxu_driver_shutdown();
	}

	cinder_bridge_stop_irq_poller();
	rt_device_free(rdev);
	cinder_bridge_close();
	return (probe_rc == 0) ? 0 : 1;
}
