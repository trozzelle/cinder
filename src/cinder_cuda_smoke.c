/*
 * Cinder: cinder_cuda_smoke.c
 *
 * Standalone live NVIDIA hardware smoke test over libcinder_cuda.dylib
 * and cinderd. Exercises device discovery, VRAM info, allocation, chunked
 * H2D / D2D / D2H round-trips, memset, and stream/event synchronization.
 */

#include <math.h>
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
int         cinder_cuda_module_load_data_ex(void **module, const void *image, size_t image_len);
int         cinder_cuda_module_unload(void *module);
int         cinder_cuda_module_get_function(void **fn, void *module, const char *name);
int         cinder_cuda_module_launch_kernel(void *fn,
					     unsigned int gx, unsigned int gy, unsigned int gz,
					     unsigned int bx, unsigned int by, unsigned int bz,
					     unsigned int smem, void *stream,
					     void **kernel_params, void **extra);
int         cinder_cuda_stream_begin_capture(void *stream, int mode);
int         cinder_cuda_stream_end_capture(void *stream, void **graph);
int         cinder_cuda_graph_instantiate(void **exec, void *graph, void *err_node,
					  char *log_buf, size_t buf_size);
int         cinder_cuda_graph_launch(void *exec, void *stream);
int         cinder_cuda_graph_exec_destroy(void *exec);
int         cinder_cuda_graph_destroy(void *graph);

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

static int verify_wmma_output(const float *got, const float *ref, const char *label)
{
	float max_err = 0.0f;
	int bad = 0;
	for (int r = 0; r < 16; r++) {
		for (int c = 0; c < 16; c++) {
			float diff = fabsf(got[r * 16 + c] - ref[r * 16 + c]);
			if (diff > max_err)
				max_err = diff;
			if (diff > 1e-4f) {
				if (bad < 8) {
					fprintf(stderr,
						"[cinder-cuda-smoke] FAIL (%s): C[%d,%d] got=%.6f expected=%.6f\n",
						label, r, c, got[r * 16 + c], ref[r * 16 + c]);
				}
				bad++;
			}
		}
	}
	if (bad > 0) {
		fprintf(stderr, "[cinder-cuda-smoke] FAIL (%s): %d/256 mismatches (max_abs_err=%.6g)\n",
			label, bad, max_err);
		return -1;
	}
	printf("WMMA 16x16x16 probe (%s) PASS (max_abs_err=%.6g)\n", label, max_err);
	return 0;
}
static uint16_t f32_to_f16_bits_host(float f)
{
	uint32_t u = 0;
	memcpy(&u, &f, sizeof(u));
	uint32_t sign = (u >> 16) & 0x8000u;
	int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = u & 0x7FFFFFu;
	if (exp <= 0)
		return (uint16_t)sign;
	if (exp >= 31)
		return (uint16_t)(sign | 0x7C00u);
	/* Round-to-nearest-even */
	uint32_t rem = mant & 0x1FFFu;
	uint32_t hmant = mant >> 13;
	if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
		hmant++;
		if (hmant == 0x400u) {
			hmant = 0;
			exp++;
		}
	}
	return (uint16_t)(sign | ((uint32_t)exp << 10) | (hmant & 0x3FFu));
}

static int run_kv_f16_probe(void *mod, void *stream, void *ev)
{
	int rc = -1;
	void *fn = NULL;
	void *d_k = NULL, *d_v = NULL, *d_kp = NULL, *d_vp = NULL, *d_bt = NULL, *d_dum = NULL;
	const uint32_t nt = 2u, nkvh = 2u, hd = 64u, slot_id = 0u, pos_base = 0u;
	const uint32_t max_blks = 1u, kv_f16 = 0u, rb = hd * 2u, batched = 0u, use_g32 = 1u;
	const size_t in_elems = (size_t)nt * nkvh * hd;
	const size_t pool_bytes = (size_t)nkvh * 16u * rb;
	float h_k[2 * 2 * 64], h_v[2 * 2 * 64];
	uint16_t h_kp[2 * 16 * 64], h_vp[2 * 16 * 64];
	uint32_t bt[1] = { 0u };

	for (size_t i = 0; i < in_elems; i++) {
		h_k[i] = cosf((float)i * 0.13f + 0.07f);
		h_v[i] = sinf((float)i * 0.19f + 0.11f);
	}

	CUDA_CHECK(cinder_cuda_module_get_function(&fn, mod, "kv_cache_write_paged"));
	CUDA_CHECK(cinder_cuda_malloc(&d_k, sizeof(h_k)));
	CUDA_CHECK(cinder_cuda_malloc(&d_v, sizeof(h_v)));
	CUDA_CHECK(cinder_cuda_malloc(&d_kp, pool_bytes));
	CUDA_CHECK(cinder_cuda_malloc(&d_vp, pool_bytes));
	CUDA_CHECK(cinder_cuda_malloc(&d_bt, sizeof(bt)));
	CUDA_CHECK(cinder_cuda_malloc(&d_dum, 64u));
	CUDA_CHECK(cinder_cuda_memcpy_async(d_k, h_k, sizeof(h_k), COPY_H2D, stream));
	CUDA_CHECK(cinder_cuda_memcpy_async(d_v, h_v, sizeof(h_v), COPY_H2D, stream));
	CUDA_CHECK(cinder_cuda_memcpy_async(d_bt, bt, sizeof(bt), COPY_H2D, stream));
	CUDA_CHECK(cinder_cuda_memset_async(d_kp, 0xA5, pool_bytes, stream));
	CUDA_CHECK(cinder_cuda_memset_async(d_vp, 0x5A, pool_bytes, stream));

	uint32_t total_g = nt * nkvh * (hd >> 5);
	uint32_t p_nt = nt, p_nkvh = nkvh, p_hd = hd, p_slot = slot_id, p_pos = pos_base;
	uint32_t p_mb = max_blks, p_tk = kv_f16, p_tv = kv_f16, p_krb = rb, p_vrb = rb;
	uint32_t p_bat = batched, p_g32 = use_g32;
	void *params[] = {
		&d_k, &d_v, &d_kp, &d_vp, &d_bt, &d_dum, &d_dum,
		&p_nt, &p_nkvh, &p_hd, &p_slot, &p_pos, &p_mb,
		&p_tk, &p_tv, &p_krb, &p_vrb, &p_bat, &p_g32
	};
	CUDA_CHECK(cinder_cuda_module_launch_kernel(fn, (total_g + 255u) / 256u, 1, 1,
						    256, 1, 1, 0, stream, params, NULL));
	CUDA_CHECK(cinder_cuda_memcpy_async(h_kp, d_kp, pool_bytes, COPY_D2H, stream));
	CUDA_CHECK(cinder_cuda_memcpy_async(h_vp, d_vp, pool_bytes, COPY_D2H, stream));
	CUDA_CHECK(cinder_cuda_event_record(ev, stream));
	CUDA_CHECK(cinder_cuda_event_synchronize(ev));

	int bad = 0;
	for (uint32_t t = 0; t < nt; t++) {
		for (uint32_t h = 0; h < nkvh; h++) {
			for (uint32_t d = 0; d < hd; d++) {
				size_t src = ((size_t)t * nkvh + h) * hd + d;
				size_t dst = ((size_t)h * 16u + t) * hd + d;
				uint16_t rk = f32_to_f16_bits_host(h_k[src]);
				uint16_t rv = f32_to_f16_bits_host(h_v[src]);
				if (h_kp[dst] != rk || h_vp[dst] != rv) {
					if (bad < 4) {
						fprintf(stderr,
							"[cinder-cuda-smoke] FAIL (kv_f16): t=%u h=%u d=%u "
							"K=0x%04x(exp 0x%04x) V=0x%04x(exp 0x%04x)\n",
							t, h, d, h_kp[dst], rk, h_vp[dst], rv);
					}
					bad++;
				}
			}
		}
	}
	if (bad > 0) {
		fprintf(stderr, "[cinder-cuda-smoke] FAIL (kv_f16): %d/%zu mismatches\n", bad, in_elems);
		goto out;
	}
	printf("KV cache F16 write probe (kv_cache_write_paged) PASS (%zu/%zu bit-exact)\n",
	       in_elems, in_elems);
	rc = 0;
out:
	if (d_dum) (void)cinder_cuda_free(d_dum);
	if (d_bt)  (void)cinder_cuda_free(d_bt);
	if (d_vp)  (void)cinder_cuda_free(d_vp);
	if (d_kp)  (void)cinder_cuda_free(d_kp);
	if (d_v)   (void)cinder_cuda_free(d_v);
	if (d_k)   (void)cinder_cuda_free(d_k);
	return rc;
}

static int run_cubin_probes(const char *cubin_path, void *stream, void *ev)
{
	int rc = -1;
	FILE *fp = fopen(cubin_path, "rb");
	if (!fp) {
		fprintf(stderr, "[cinder-cuda-smoke] FAIL: cannot open cubin %s\n", cubin_path);
		return -1;
	}
	if (fseek(fp, 0, SEEK_END) != 0) {
		fclose(fp);
		return -1;
	}
	long sz = ftell(fp);
	if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
		fclose(fp);
		return -1;
	}
	uint8_t *buf = (uint8_t *)malloc((size_t)sz);
	if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
		free(buf);
		fclose(fp);
		return -1;
	}
	fclose(fp);

	void *mod = NULL;
	void *fn = NULL;
	void *d_A = NULL;
	void *d_B = NULL;
	void *d_C = NULL;
	void *graph = NULL;
	void *gexec = NULL;

	float h_A[256], h_B[256], h_C[256], ref_C[256];
	for (int r = 0; r < 16; r++) {
		for (int k = 0; k < 16; k++) {
			/* Exact FP16 quarter-integers with asymmetric coprime strides */
			h_A[r * 16 + k] = (float)(((r + 1) * 7 + (k + 1) * 3) % 19 - 9) * 0.25f;
			h_B[r * 16 + k] = (float)(((r + 1) * 11 + (k + 1) * 5) % 17 - 8) * 0.25f;
		}
	}
	for (int r = 0; r < 16; r++) {
		for (int c = 0; c < 16; c++) {
			float acc = 0.0f;
			for (int k = 0; k < 16; k++)
				acc += h_A[r * 16 + k] * h_B[c * 16 + k];
			ref_C[r * 16 + c] = acc;
		}
	}

	CUDA_CHECK(cinder_cuda_module_load_data_ex(&mod, buf, (size_t)sz));
	CUDA_CHECK(cinder_cuda_module_get_function(&fn, mod, "wmma_lane_probe_f16"));
	CUDA_CHECK(cinder_cuda_malloc(&d_A, sizeof(h_A)));
	CUDA_CHECK(cinder_cuda_malloc(&d_B, sizeof(h_B)));
	CUDA_CHECK(cinder_cuda_malloc(&d_C, sizeof(h_C)));
	CUDA_CHECK(cinder_cuda_memcpy_async(d_A, h_A, sizeof(h_A), COPY_H2D, stream));
	CUDA_CHECK(cinder_cuda_memcpy_async(d_B, h_B, sizeof(h_B), COPY_H2D, stream));
	CUDA_CHECK(cinder_cuda_memset_async(d_C, 0, sizeof(h_C), stream));

	void *params[] = { &d_A, &d_B, &d_C };

	CUDA_CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, params, NULL));
	CUDA_CHECK(cinder_cuda_memcpy_async(h_C, d_C, sizeof(h_C), COPY_D2H, stream));
	CUDA_CHECK(cinder_cuda_event_record(ev, stream));
	CUDA_CHECK(cinder_cuda_event_synchronize(ev));
	if (verify_wmma_output(h_C, ref_C, "direct launch") != 0)
		goto out;

	/* CUDA Graph capture + 2 launches (exercises deferred first-launch & replay) */
	CUDA_CHECK(cinder_cuda_stream_begin_capture(stream, 0));
	CUDA_CHECK(cinder_cuda_memset_async(d_C, 0, sizeof(h_C), stream));
	CUDA_CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0, stream, params, NULL));
	CUDA_CHECK(cinder_cuda_stream_end_capture(stream, &graph));
	CUDA_CHECK(cinder_cuda_graph_instantiate(&gexec, graph, NULL, NULL, 0));

	for (int iter = 1; iter <= 2; iter++) {
		memset(h_C, 0, sizeof(h_C));
		CUDA_CHECK(cinder_cuda_memset_async(d_C, 0xCC, sizeof(h_C), stream));
		CUDA_CHECK(cinder_cuda_graph_launch(gexec, stream));
		CUDA_CHECK(cinder_cuda_memcpy_async(h_C, d_C, sizeof(h_C), COPY_D2H, stream));
		CUDA_CHECK(cinder_cuda_event_record(ev, stream));
		CUDA_CHECK(cinder_cuda_event_synchronize(ev));
		if (verify_wmma_output(h_C, ref_C, iter == 1 ? "graph launch 1" : "graph launch 2") != 0)
			goto out;
	}

	if (run_kv_f16_probe(mod, stream, ev) != 0)
		goto out;
	rc = 0;
out:
	if (gexec)
		(void)cinder_cuda_graph_exec_destroy(gexec);
	if (graph)
		(void)cinder_cuda_graph_destroy(graph);
	if (d_C)
		(void)cinder_cuda_free(d_C);
	if (d_B)
		(void)cinder_cuda_free(d_B);
	if (d_A)
		(void)cinder_cuda_free(d_A);
	if (mod)
		(void)cinder_cuda_module_unload(mod);
	free(buf);
	return rc;
}

int main(int argc, char **argv)
{
	size_t transfer_bytes = 20u * 1024u * 1024u; /* >16 MiB to test multi-chunk path */
	const char *cubin_path = NULL;
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--bytes") == 0 && i + 1 < argc) {
			transfer_bytes = (size_t)strtoull(argv[++i], NULL, 0);
			if (transfer_bytes == 0)
				transfer_bytes = 4096u;
		} else if (strcmp(argv[i], "--cubin") == 0 && i + 1 < argc) {
			cubin_path = argv[++i];
		} else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
			fprintf(stderr, "Usage: %s [--bytes N] [--cubin PATH]\n", argv[0]);
			return 0;
		} else {
			fprintf(stderr, "Usage: %s [--bytes N] [--cubin PATH]\n", argv[0]);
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

	if (cubin_path) {
		if (run_cubin_probes(cubin_path, stream, ev) != 0)
			goto out;
	}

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
