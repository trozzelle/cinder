/*
 * Cinder: cinderd_cuda.h
 *
 * NVIDIA / libtinynv daemon backend for Cinder Wire v2 CINDER_OP_CUDA_*
 * opcodes (0x300..0x315), telemetry, and read-only power queries.
 *
 * Decoupled from libtinynv via struct cinderd_cuda_ops so the entire
 * daemon protocol handler, per-client resource isolation, NOREPLY error
 * latching, and leak-free disconnect teardown can be unit-tested offline.
 */
#ifndef CINDERD_CUDA_H
#define CINDERD_CUDA_H

#include "cinder_wire.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CINDER_WITH_CUDA
#define CINDER_WITH_CUDA 0
#endif

struct cinderd_cuda_device;
struct cinder_cuda_client;

struct cinder_cuda_driver_sensors {
	bool     gpu_temp_ok;
	double   gpu_temp_c;
	bool     power_ok;
	uint32_t gpu_power_mw;
	bool     limit_ok;
	uint32_t power_limit_mw;
	bool     clock_ok;
	uint32_t graphics_mhz;
	uint32_t memory_mhz;
	bool     util_ok;
	uint32_t gpu_busy_pct;
};

struct cinderd_cuda_ops {
	void *ctx;
	int  (*init)(void *ctx);
	void (*shutdown)(void *ctx);
	int  (*get_props)(void *ctx, struct cinder_cuda_info_resp *out);
	int  (*mem_info)(void *ctx, uint64_t *free_bytes, uint64_t *total_bytes);
	int  (*malloc_dev)(void *ctx, size_t nbytes, uint64_t *devptr_out);
	int  (*free_dev)(void *ctx, uint64_t devptr);
	int  (*memcpy_htod)(void *ctx, void *stream, uint64_t dst, const void *src, size_t nbytes);
	int  (*memcpy_dtoh)(void *ctx, void *stream, void *dst, uint64_t src, size_t nbytes);
	int  (*memcpy_dtod)(void *ctx, void *stream, uint64_t dst, uint64_t src, size_t nbytes);
	int  (*memset_dev)(void *ctx, void *stream, uint64_t dst, uint32_t value, size_t nbytes);
	int  (*module_load)(void *ctx, const void *image, size_t len, void **mod_out);
	int  (*module_unload)(void *ctx, void *mod);
	int  (*get_kernel)(void *ctx, void *mod, const char *name,
			   void **kernel_out, struct cinder_cuda_get_kernel_resp *info_out);
	void (*kernel_release)(void *ctx, void *kernel);
	int  (*launch)(void *ctx, void *stream, void *kernel,
		       uint32_t gx, uint32_t gy, uint32_t gz,
		       uint32_t bx, uint32_t by, uint32_t bz,
		       uint32_t dyn_smem, const void *params, size_t params_len);
	int  (*stream_create)(void *ctx, uint32_t flags, void **stream_out);
	int  (*stream_destroy)(void *ctx, void *stream);
	int  (*stream_sync)(void *ctx, void *stream);
	int  (*event_create)(void *ctx, uint32_t flags, void **event_out);
	int  (*event_destroy)(void *ctx, void *event);
	int  (*event_record)(void *ctx, void *event, void *stream);
	int  (*event_sync)(void *ctx, void *event);
	int  (*graph_begin)(void *ctx, void *stream, uint32_t mode);
	int  (*graph_end)(void *ctx, void *stream, void **graph_out);
	int  (*graph_launch)(void *ctx, void *stream, void *graph);
	int  (*graph_destroy)(void *ctx, void *stream, void *graph);
	int  (*sensors)(void *ctx, struct cinder_cuda_driver_sensors *out);
};

struct cinderd_cuda_config {
	const char *tinygpu_sock;
	const char *firmware_dir;
	uint16_t    vendor_id;
	uint16_t    device_id;
	uint8_t     revision_id;
};

int  cinderd_cuda_create(const struct cinderd_cuda_ops *ops,
			 const struct cinderd_cuda_config *cfg,
			 struct cinderd_cuda_device **out);
void cinderd_cuda_destroy(struct cinderd_cuda_device *dev);

int  cinderd_cuda_get_info(struct cinderd_cuda_device *dev,
			   struct cinder_cuda_info_resp *out);

void cinderd_cuda_handle(struct cinderd_cuda_device *dev,
			 struct cinder_peer *peer,
			 struct cinder_cuda_client **client_slot,
			 const struct cinder_msg_hdr *hdr,
			 const uint8_t *payload);

void cinderd_cuda_client_destroy(struct cinder_cuda_client *client);

void cinderd_cuda_fill_telemetry(struct cinderd_cuda_device *dev,
				 struct cinder_telemetry_resp *resp);

int32_t cinderd_cuda_power_get(struct cinderd_cuda_device *dev,
			       struct cinder_power_state_resp *resp);

#if CINDER_WITH_CUDA
const struct cinderd_cuda_ops *cinderd_cuda_tinynv_ops(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* CINDERD_CUDA_H */
