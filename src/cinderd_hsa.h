/*
 * Cinder Stage 1b.3: cinderd_hsa.h
 *
 * Interface between cinderd.c (connection/socket layer) and cinderd_hsa.cpp
 * (KFD compute session + AQL queue + zero-copy GTT + SDMA + signal events).
 */
#ifndef CINDERD_HSA_H
#define CINDERD_HSA_H

#include "cinder_wire.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct pci_dev;
struct cinder_peer;
struct cinder_slab_ops;
struct cinder_hsa_client;

/* Global compute context lifecycle (opened once by cinderd on startup) */
int  cinderd_hsa_global_init(struct pci_dev *pdev);
void cinderd_hsa_global_shutdown(void);

/* Shared KFD metadata helpers for Path 1 (libamdf / libmlg_drm) */
int  cinderd_hsa_get_hdp_flush(uint32_t *bar, uint64_t *bar_offset, uint64_t *bytes);
int  cinderd_build_kfd_sysfs_blob(uint8_t **out_buf, size_t *out_len, uint32_t *gpu_id_out);

/* Per-connection HSA/KFD session lifecycle */
void cinderd_hsa_handle(struct cinder_peer *peer,
			const struct cinder_slab_ops *slab_ops,
			struct cinder_hsa_client **slot,
			int peer_pid, const char *peer_comm,
			const struct cinder_msg_hdr *hdr,
			const uint8_t *payload);
void cinderd_hsa_destroy(struct cinder_hsa_client *client);

#ifdef __cplusplus
}
#endif

#endif /* CINDERD_HSA_H */
