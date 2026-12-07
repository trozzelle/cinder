/*
 * Cinder: cinder_gpu_host.h
 *
 * Unified GPU Host bring-up & teardown module for processes that own the
 * live AMD RDNA 4 GPU over stock Apple-signed TinyGPU.app + upstream Linux
 * amdgpu/amdkfd (cinderd, cinder_probe, cinder_compute_smoke).
 *
 * Encapsulates:
 *   - BAR0-trapping SIGSEGV/SIGBUS/SIGABRT crash handler install/restore
 *   - 9-step bring-up ordering (TinyGPU bridge -> rt_device -> IH-ring poller
 *     -> display=0 & TB5 PP_PCIE_DPM_MASK clear -> klog sink -> external FW
 *     -> linuxu_driver_bootstrap -> rt_pci_probe_result)
 *   - Linux klog draining
 *   - Exact reverse 5-step teardown on both error paths and normal shutdown
 */
#ifndef CINDER_GPU_HOST_H
#define CINDER_GPU_HOST_H

#include "tinygpu_bridge.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CINDER_PP_PCIE_DPM_MASK 0x4u
#define CINDER_PP_OVERDRIVE_MASK 0x4000u

struct pci_dev;
struct cinder_gpu_host;

struct cinder_gpu_host_config {
	struct cinder_bridge_config bridge;
	const char  *tag;                    /* stderr log prefix (default "cinder") */
	const char  *firmware_dir;           /* optional amdgpu firmware dir override (NULL => env/default) */
	bool         allow_pcie_dpm;         /* false => clear PP_PCIE_DPM_MASK (TB5 invariant) */
	bool         enable_overdrive;       /* true => set PP_OVERDRIVE_MASK (power/fan tuning) */
	bool         override_pp_mask;       /* true => set amdgpu_pp_feature_mask = pp_feature_mask */
	unsigned int pp_feature_mask;        /* used only when override_pp_mask is true */
	bool         enable_display;         /* false => linuxu_driver_set_display(0) */
	bool         log_klog_events;        /* true => emit [klog-event] lines to stderr */
	bool         install_crash_handlers; /* true => install BAR0-trapping fatal signal handler */
};

struct cinder_gpu_host_open_info {
	int                        boot_rc;
	int                        probe_rc;
	size_t                     fw_count;
	int                        fw_errs;
	unsigned int               pp_feature_mask;
	struct cinder_bridge_stats stats;
};

void cinder_gpu_host_config_init(struct cinder_gpu_host_config *cfg);

int  cinder_gpu_host_open(const struct cinder_gpu_host_config *cfg,
			  struct cinder_gpu_host **out,
			  struct cinder_gpu_host_open_info *info_out);

struct pci_dev *cinder_gpu_host_pdev(const struct cinder_gpu_host *host);
void            cinder_gpu_host_dump_klog(struct cinder_gpu_host *host);
void            cinder_gpu_host_close(struct cinder_gpu_host *host);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_GPU_HOST_H */
