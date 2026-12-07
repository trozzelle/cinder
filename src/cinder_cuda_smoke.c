/*
 * Cinder: cinder_cuda_smoke.c
 *
 * Standalone live NVIDIA hardware smoke test over libcinder_cuda.dylib
 * and cinderd. Exercises device discovery, VRAM info, allocation, chunked
 * H2D / D2D / D2H round-trips, memset, and stream/event synchronization.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Locked C ABI Contract (libcinder_cuda.dylib) */
int         cinder_cuda_init(unsigned int flags);
int         cinder_cuda_get_device_count(int *count);
int         cinder_cuda_set_device(int device);
int         cinder_cuda_device_get_name(char *name, int len, int device);
int         cinder_cuda_device_get_cc(int *major, int *minor, int device);
int         cinder_cuda_mem_get_info(size_t *free_bytes, size_t *total_bytes);
const char *cinder_cuda_get_error_name(int err);
int         cinder_cuda_malloc(void **ptr, size_t size);
int         cinder_cuda_free(void *ptr);
int         cinder_cuda_host_malloc(void **ptr, size_t size, unsigned int flags);
int         cinder_cuda_host_free(void *ptr);
int         cinder_cuda_memcpy_async(void *dst, const void *src, size_t size, int kind, void *stream);
int         cinder_cuda_memset_async(void *dst, int value, size_t size, void *stream);
int         cinder_cuda_stream_create_with_flags(void **stream, unsigned int flags);
int         cinder_cuda_stream_destroy(void *stream);
int         cinder_cuda_event_create_with_flags(void **event, unsigned int flags);
int         cinder_cuda_event_destroy(void *event);
int         cinder_cuda_event_record(void *event, void *stream);
int         cinder_cuda_event_synchronize(void *event);

enum {
	COPY_H2D = 1,
	COPY_D2H = 2,
	COPY_D2D = 3,
};

static double now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

#define CUDA_CHECK(call) do { \
	int rc_ = (call); \
	if (rc_ != 0) { \
		fprintf(stderr, "[cinder-cuda-smoke] FAIL: %s -> %d (%s)\n", \
			#call, rc_, cinder_cuda_get_error_name(rc_)); \
		goto out; \
	} \
} while (0)

int main(int argc, char **argv)
{
	size_t transfer_bytes = 20u * 1024u * 1024u; /* >16 MiB to test multi-chunk path */
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--bytes") == 0 && i + 1 < argc) {
			transfer_bytes = (size_t)strtoull(argv[++i], NULL, 0);
			if (transfer_bytes == 0)
				transfer_bytes = 4096u;
		} else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
			fprintf(stderr, "Usage: %s [--bytes N]\n", argv[0]);
			return 0;
		} else {
			fprintf(stderr, "Usage: %s [--bytes N]\n", argv[0]);
			return 2;
		}
	}

	int exit_code = 1;
	void *stream = NULL;
	void *ev     = NULL;
	void *d_a    = NULL;
	void *d_b    = NULL;
	uint8_t *h_in  = NULL;
	uint8_t *h_out = NULL;

	CUDA_CHECK(cinder_cuda_init(0));

	int count = 0;
	CUDA_CHECK(cinder_cuda_get_device_count(&count));
	if (count < 1) {
		fprintf(stderr, "[cinder-cuda-smoke] FAIL: device count=%d\n", count);
		goto out;
	}
	CUDA_CHECK(cinder_cuda_set_device(0));

	char name[256] = {0};
	int cc_major = 0, cc_minor = 0;
	size_t free_b = 0, total_b = 0;
	CUDA_CHECK(cinder_cuda_device_get_name(name, sizeof(name), 0));
	CUDA_CHECK(cinder_cuda_device_get_cc(&cc_major, &cc_minor, 0));
	CUDA_CHECK(cinder_cuda_mem_get_info(&free_b, &total_b));

	printf("CUDA Device 0: %s (sm_%d%d), VRAM free=%zu MiB / total=%zu MiB\n",
	       name, cc_major, cc_minor, free_b >> 20, total_b >> 20);

	CUDA_CHECK(cinder_cuda_stream_create_with_flags(&stream, 0));
	CUDA_CHECK(cinder_cuda_event_create_with_flags(&ev, 0));

	CUDA_CHECK(cinder_cuda_malloc(&d_a, transfer_bytes));
	CUDA_CHECK(cinder_cuda_malloc(&d_b, transfer_bytes));
	CUDA_CHECK(cinder_cuda_host_malloc((void **)&h_in, transfer_bytes, 0));
	CUDA_CHECK(cinder_cuda_host_malloc((void **)&h_out, transfer_bytes, 0));

	for (size_t i = 0; i < transfer_bytes; i++)
		h_in[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
	memset(h_out, 0, transfer_bytes);

	double t0 = now_ms();
	CUDA_CHECK(cinder_cuda_memcpy_async(d_a, h_in, transfer_bytes, COPY_H2D, stream));
	CUDA_CHECK(cinder_cuda_memcpy_async(d_b, d_a, transfer_bytes, COPY_D2D, stream));
	CUDA_CHECK(cinder_cuda_memcpy_async(h_out, d_b, transfer_bytes, COPY_D2H, stream));
	CUDA_CHECK(cinder_cuda_event_record(ev, stream));
	CUDA_CHECK(cinder_cuda_event_synchronize(ev));
	double dt_ms = now_ms() - t0;

	for (size_t i = 0; i < transfer_bytes; i++) {
		if (h_out[i] != h_in[i]) {
			fprintf(stderr, "[cinder-cuda-smoke] FAIL: H2D/D2D/D2H mismatch at byte %zu "
				"(got 0x%02x expected 0x%02x)\n", i, h_out[i], h_in[i]);
			goto out;
		}
	}
	printf("H2D -> D2D -> D2H (%zu MiB) PASS in %.2f ms\n", transfer_bytes >> 20, dt_ms);

	size_t memset_bytes = transfer_bytes < (4u * 1024u * 1024u)
				      ? transfer_bytes
				      : (4u * 1024u * 1024u);
	memset(h_out, 0, memset_bytes);
	CUDA_CHECK(cinder_cuda_memset_async(d_a, 0x5A, memset_bytes, stream));
	CUDA_CHECK(cinder_cuda_memcpy_async(h_out, d_a, memset_bytes, COPY_D2H, stream));
	CUDA_CHECK(cinder_cuda_event_record(ev, stream));
	CUDA_CHECK(cinder_cuda_event_synchronize(ev));

	for (size_t i = 0; i < memset_bytes; i++) {
		if (h_out[i] != 0x5Au) {
			fprintf(stderr, "[cinder-cuda-smoke] FAIL: memset mismatch at byte %zu "
				"(got 0x%02x expected 0x5a)\n", i, h_out[i]);
			goto out;
		}
	}
	printf("Memset + D2H (%zu KiB) PASS\n", memset_bytes >> 10);

	exit_code = 0;
	printf("cinder_cuda_smoke: ALL CHECKS PASSED\n");

out:
	if (ev)
		(void)cinder_cuda_event_destroy(ev);
	if (stream)
		(void)cinder_cuda_stream_destroy(stream);
	if (d_b)
		(void)cinder_cuda_free(d_b);
	if (d_a)
		(void)cinder_cuda_free(d_a);
	if (h_out)
		(void)cinder_cuda_host_free(h_out);
	if (h_in)
		(void)cinder_cuda_host_free(h_in);
	return exit_code;
}
