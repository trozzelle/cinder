/*
 * Cinder Stage 1b.3: cinderd_hsa.h
 *
 * Path 2 (CINDER_OP_HSA_*) per-connection session, queue, BO, SDMA, and
 * signal event handler interface for cinderd.
 */
#ifndef CINDERD_HSA_H
#define CINDERD_HSA_H

#include "cinder_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct cinder_peer;
struct cinder_slab_ops;
struct cinder_hsa_client;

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
