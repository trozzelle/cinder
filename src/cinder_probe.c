/*
 * Cinder Stage 0: cinder_probe.c
 *
 * Minimal zero-SIP feasibility probe: opens unmodified Apple-signed
 * TinyGPU.app + unmodified upstream Linux amdgpu + amdkfd via
 * cinder_gpu_host, and reports live R9700 probe + compute readiness.
 */

#include "cinder_gpu_host.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *argv0)
{
	fprintf(stderr,
		"Usage: %s [--reset] [--no-pcie-dpm] [--pp-mask HEX] [--slabs N] [--slab-mib M] [--irq-poll-us U] [--firmware-dir PATH]\n",
		argv0);
}

int main(int argc, char **argv)
{
	struct cinder_gpu_host_config hcfg;
	cinder_gpu_host_config_init(&hcfg);
	hcfg.tag = "cinder";

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--reset") == 0) {
			hcfg.bridge.reset_on_open = true;
		} else if (strcmp(argv[i], "--no-pcie-dpm") == 0) {
			hcfg.allow_pcie_dpm = false;
		} else if (strcmp(argv[i], "--allow-pcie-dpm") == 0) {
			hcfg.allow_pcie_dpm = true;
		} else if (strcmp(argv[i], "--pp-mask") == 0 && i + 1 < argc) {
			hcfg.override_pp_mask = true;
			hcfg.pp_feature_mask = (unsigned int)strtoul(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--slabs") == 0 && i + 1 < argc) {
			hcfg.bridge.slab_count = (size_t)strtoull(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--slab-mib") == 0 && i + 1 < argc) {
			hcfg.bridge.slab_size_bytes = (size_t)strtoull(argv[++i], NULL, 0) << 20;
		} else if (strcmp(argv[i], "--irq-poll-us") == 0 && i + 1 < argc) {
			hcfg.bridge.irq_poll_us = (unsigned int)strtoul(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--firmware-dir") == 0 && i + 1 < argc) {
			hcfg.firmware_dir = argv[++i];
		} else {
			usage(argv[0]);
			return 2;
		}
	}

	fprintf(stderr, "=== Cinder Stage 0 Probe (Zero-SIP TinyGPU -> upstream amdgpu) ===\n");

	struct cinder_gpu_host *host = NULL;
	struct cinder_gpu_host_open_info info;
	int open_rc = cinder_gpu_host_open(&hcfg, &host, &info);

	fprintf(stderr, "\n=== Stage 0 Result ===\n");
	fprintf(stderr, "PCI device:       %04x:%04x (rev 0x%02x)\n",
		info.stats.vendor_id, info.stats.device_id, info.stats.revision_id);
	fprintf(stderr, "pp_feature_mask:  0x%08x\n", info.pp_feature_mask);
	fprintf(stderr, "bootstrap rc:     %d\n", info.boot_rc);
	fprintf(stderr, "pci probe rc:     %d (%s)\n", info.probe_rc,
		(open_rc == 0 && info.probe_rc == 0) ? "PASS" : "FAIL");
	fprintf(stderr, "DART slab pool:   %llu MiB (used=%llu KiB, peak=%llu KiB, allocs=%llu, frees=%llu)\n",
		(unsigned long long)(info.stats.dart_pool_bytes >> 20),
		(unsigned long long)(info.stats.dart_used_bytes >> 10),
		(unsigned long long)(info.stats.dart_peak_bytes >> 10),
		(unsigned long long)info.stats.dart_alloc_count,
		(unsigned long long)info.stats.dart_free_count);
	fprintf(stderr, "IH poller:        ticks=%llu handled=%llu\n",
		(unsigned long long)info.stats.irq_poll_ticks,
		(unsigned long long)info.stats.irq_handled_count);
	fprintf(stderr, "BAR0 traps:       reads=%llu writes=%llu\n",
		(unsigned long long)info.stats.bar0_trap_reads,
		(unsigned long long)info.stats.bar0_trap_writes);

	if (host) {
		fprintf(stderr, "[cinder] Shutting down upstream driver...\n");
		cinder_gpu_host_close(host);
	}
	return (open_rc == 0 && info.probe_rc == 0) ? 0 : 1;
}
