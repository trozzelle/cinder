/*
 * Cinder: cinderd_device.h
 *
 * Daemon-wide compute context and KFD device-facts owner shared by both
 * Path 1 (LX DRM/KFD HDP flush + KFD sysfs) and Path 2 (HSA compute RPCs),
 * cleanly decoupling Path 1 from cinderd_hsa.cpp.
 */
#ifndef CINDERD_DEVICE_H
#define CINDERD_DEVICE_H

#include "cinder_kfd_sysfs.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct pci_dev;
struct amdgpu_device;
struct rt_compute_ctx;

/* Open compute context, verify SDMA host memory, and cache static KFD facts. */
int  cinderd_device_init(struct pci_dev *pdev);
void cinderd_device_shutdown(void);

struct rt_compute_ctx *cinderd_device_compute_ctx(void);
struct amdgpu_device  *cinderd_device_adev(void);

/* BAR5 HDP flush window geometry cached from KFD session probe. */
int  cinderd_device_get_hdp_flush(uint32_t *bar, uint64_t *bar_offset, uint64_t *bytes);

/* Snapshot normalized KFD + DRM + PCI device facts for both Path 1 and Path 2. */
int  cinderd_device_snapshot_facts(struct cinder_kfd_device_facts *out);

#ifdef __cplusplus
}
#endif

#endif /* CINDERD_DEVICE_H */
