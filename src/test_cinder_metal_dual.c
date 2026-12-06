/*
 * Cinder Stage 2a: test_cinder_metal_dual.c
 *
 * Live Apple Silicon (Metal 4) + AMD Radeon AI PRO R9700 (gfx1201) zero-copy
 * dual-GPU verification and Stage 2b proxy benchmarks over cinderd (SIP ON):
 *   - Gate 0: prove newBufferWithBytesNoCopy: succeeds (is_zero_copy == true)
 *     on 16 KiB-aligned Cinder DART slabs from BOTH HIP 7 (hipHostMallocMapped)
 *     and HSA (hsa_amd_memory_pool_allocate).
 *   - Bit-exact cross-GPU sweep (16 KiB, 256 KiB, 4 MiB, 16 MiB):
 *     Apple Silicon Metal shader -> R9700 gfx1201 shader -> Apple Silicon Metal shader
 *     with zero CPU memcpy and zero hipMemcpy.
 *   - Proxy A (Drafter/Target Ping-Pong): round-trip Metal <-> R9700 latency
 *     (min / median / p95 us) on 16 KiB and 64 KiB packets (zero-copy vs --staged).
 *   - Proxy B (Layer/MoE Overlapped Ring): 4-slot cinder_metal_ring overlapping
 *     Apple Silicon Metal producer with R9700 async hipStreamNonBlocking consumer
 *     across 1 MiB, 4 MiB, and 8 MiB tiles (serialized vs overlapped GB/s).
 */

#include "cinder_metal.h"
#include "cinder_metal_hip.h"
#include "cinder_metal_hsa.h"
#include "cinder_metal_ring.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		return 1; \
	} \
} while (0)

static double now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b)
{
	double da = *(const double *)a;
	double db = *(const double *)b;
	return (da > db) - (da < db);
}

/* ---- MSL compute kernels ---- */

static const char k_msl_dual_kernels[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct Params { uint seed; uint mask; };\n"
	"kernel void metal_fill(device uint *buf [[buffer(0)]],\n"
	"                       constant Params &p [[buffer(1)]],\n"
	"                       uint i [[thread_position_in_grid]]) {\n"
	"    buf[i] = (i ^ p.seed) + 1u;\n"
	"}\n"
	"kernel void metal_finish(device uint *buf [[buffer(0)]],\n"
	"                         constant Params &p [[buffer(1)]],\n"
	"                         uint i [[thread_position_in_grid]]) {\n"
	"    buf[i] = (buf[i] ^ p.mask) + 17u;\n"
	"}\n";

struct msl_params {
	uint32_t seed;
	uint32_t mask;
};

static inline uint32_t expected_val(uint32_t i, uint32_t seed, uint32_t bias, uint32_t mask)
{
	uint32_t v = (i ^ seed) + 1u;
	v = v * 3u + bias;
	v = (v ^ mask) + 17u;
	return v;
}

/* ---- HIP 7 dynamic ABI ---- */

typedef int   hipError_t;
typedef void *hipModule_t;
typedef void *hipFunction_t;
typedef void *hipStream_t;
typedef void *hipEvent_t;

struct hip_api {
	void *dl;
	hipError_t (*hipInit)(unsigned int);
	hipError_t (*hipGetDeviceCount)(int *);
	hipError_t (*hipSetDevice)(int);
	hipError_t (*hipDeviceGetName)(char *, int, int);
	hipError_t (*hipHostMalloc)(void **, size_t, unsigned int);
	hipError_t (*hipHostGetDevicePointer)(void **, void *, unsigned int);
	hipError_t (*hipHostFree)(void *);
	hipError_t (*hipModuleLoadData)(hipModule_t *, const void *);
	hipError_t (*hipModuleUnload)(hipModule_t);
	hipError_t (*hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *);
	hipError_t (*hipModuleLaunchKernel)(
		hipFunction_t, unsigned int, unsigned int, unsigned int,
		unsigned int, unsigned int, unsigned int,
		unsigned int, hipStream_t, void **, void **);
	hipError_t (*hipStreamCreateWithFlags)(hipStream_t *, unsigned int);
	hipError_t (*hipStreamDestroy)(hipStream_t);
	hipError_t (*hipStreamSynchronize)(hipStream_t);
	hipError_t (*hipEventCreateWithFlags)(hipEvent_t *, unsigned int);
	hipError_t (*hipEventDestroy)(hipEvent_t);
	hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t);
	hipError_t (*hipEventSynchronize)(hipEvent_t);
};

#define LOAD_HIP(api, name) do { \
	*(void **)(&(api)->name) = dlsym((api)->dl, #name); \
	if (!(api)->name) { \
		fprintf(stderr, "FAIL missing HIP symbol: %s\n", #name); \
		return -1; \
	} \
} while (0)

static int load_hip_api(const char *path, struct hip_api *api)
{
	memset(api, 0, sizeof(*api));
	api->dl = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!api->dl) {
		fprintf(stderr, "FAIL dlopen(%s): %s\n", path, dlerror());
		return -1;
	}
	LOAD_HIP(api, hipInit);
	LOAD_HIP(api, hipGetDeviceCount);
	LOAD_HIP(api, hipSetDevice);
	LOAD_HIP(api, hipDeviceGetName);
	LOAD_HIP(api, hipHostMalloc);
	LOAD_HIP(api, hipHostGetDevicePointer);
	LOAD_HIP(api, hipHostFree);
	LOAD_HIP(api, hipModuleLoadData);
	LOAD_HIP(api, hipModuleUnload);
	LOAD_HIP(api, hipModuleGetFunction);
	LOAD_HIP(api, hipModuleLaunchKernel);
	LOAD_HIP(api, hipStreamCreateWithFlags);
	LOAD_HIP(api, hipStreamDestroy);
	LOAD_HIP(api, hipStreamSynchronize);
	LOAD_HIP(api, hipEventCreateWithFlags);
	LOAD_HIP(api, hipEventDestroy);
	LOAD_HIP(api, hipEventRecord);
	LOAD_HIP(api, hipEventSynchronize);
	return 0;
}

static unsigned char *compile_r9700_hsaco(const char *hipcc_path,
					  const char *arch,
					  size_t *out_len)
{
	static const char k_hip_src[] =
		"extern \"C\" __attribute__((global)) void cinder_dual_xform("
		"unsigned int *buf, unsigned int n, unsigned int bias) {\n"
		"  unsigned int i = __builtin_amdgcn_workgroup_id_x() * 64u + "
		"__builtin_amdgcn_workitem_id_x();\n"
		"  if (i < n) buf[i] = buf[i] * 3u + bias;\n"
		"}\n";

	char src_path[] = "/tmp/cinder_dual_XXXXXX.hip";
	char out_path[] = "/tmp/cinder_dual_XXXXXX.hsaco";
	int fd1 = mkstemps(src_path, 4);
	int fd2 = mkstemps(out_path, 6);
	if (fd1 < 0 || fd2 < 0) {
		if (fd1 >= 0) { close(fd1); unlink(src_path); }
		if (fd2 >= 0) { close(fd2); unlink(out_path); }
		return NULL;
	}
	close(fd1);
	close(fd2);

	FILE *f = fopen(src_path, "wb");
	if (!f || fwrite(k_hip_src, 1, strlen(k_hip_src), f) != strlen(k_hip_src)) {
		if (f) fclose(f);
		unlink(src_path);
		unlink(out_path);
		return NULL;
	}
	fclose(f);

	char arch_flag[64];
	snprintf(arch_flag, sizeof(arch_flag), "--offload-arch=%s", arch);

	pid_t pid = fork();
	if (pid < 0) {
		unlink(src_path);
		unlink(out_path);
		return NULL;
	}
	if (pid == 0) {
		execl(hipcc_path, hipcc_path,
		      "--genco", arch_flag, "-nogpulib", "-nogpuinc", "-O2",
		      src_path, "-o", out_path, (char *)NULL);
		_exit(127);
	}
	int status = 0;
	int wrc = waitpid(pid, &status, 0);
	unlink(src_path);
	if (wrc < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
		unlink(out_path);
		return NULL;
	}

	FILE *of = fopen(out_path, "rb");
	unsigned char *blob = NULL;
	if (of && fseek(of, 0, SEEK_END) == 0) {
		long sz = ftell(of);
		if (sz > 0 && fseek(of, 0, SEEK_SET) == 0) {
			blob = (unsigned char *)malloc((size_t)sz);
			if (blob && fread(blob, 1, (size_t)sz, of) == (size_t)sz) {
				*out_len = (size_t)sz;
			} else {
				free(blob);
				blob = NULL;
			}
		}
	}
	if (of) fclose(of);
	unlink(out_path);
	return blob;
}

static int launch_r9700_xform(const struct hip_api *hip,
			      hipFunction_t fn,
			      hipStream_t stream,
			      hipEvent_t ev,
			      uint64_t gpuva,
			      uint32_t elems,
			      uint32_t bias)
{
	void *ptr = (void *)(uintptr_t)gpuva;
	unsigned int grid = (elems + 63u) / 64u;
	void *params[] = { &ptr, &elems, &bias };
	if (hip->hipModuleLaunchKernel(fn, grid, 1, 1, 64, 1, 1, 0, stream, params, NULL) != 0)
		return -1;
	if (hip->hipEventRecord(ev, stream) != 0)
		return -1;
	if (hip->hipEventSynchronize(ev) != 0)
		return -1;
	return 0;
}

/* ---- Proxy B overlapped ring worker context ---- */

struct proxy_b_consumer_ctx {
	const struct hip_api *hip;
	hipFunction_t         fn;
	hipStream_t           stream;
	hipEvent_t            ev;
	cinder_metal_ring_t  *ring;
	uint64_t              base_gpuva;
	const uint32_t       *cpu_base;
	uint32_t              tiles;
	uint32_t              elems_per_tile;
	uint32_t              bias;
	int                   err;
};

static void *proxy_b_r9700_consumer(void *arg)
{
	struct proxy_b_consumer_ctx *c = (struct proxy_b_consumer_ctx *)arg;
	int hrc = c->hip->hipSetDevice(0);
	if (hrc != 0) {
		fprintf(stderr, "FAIL Proxy B consumer hipSetDevice(0) rc=%d\n", hrc);
		c->err = -EIO;
		return NULL;
	}
	for (uint32_t t = 0; t < c->tiles; t++) {
		struct cinder_metal_ring_slot slot;
		int rc = cinder_metal_ring_acquire_read(c->ring, 10000000000ULL, &slot);
		if (rc != 0) {
			fprintf(stderr, "FAIL Proxy B consumer acquire_read rc=%d\n", rc);
			c->err = rc;
			return NULL;
		}
		uint64_t gpuva = c->base_gpuva + (uint64_t)slot.byte_offset;
		if (launch_r9700_xform(c->hip, c->fn, c->stream, c->ev,
				       gpuva, c->elems_per_tile, c->bias) != 0) {
			fprintf(stderr, "FAIL Proxy B consumer launch_r9700_xform failed tile=%u\n", t);
			(void)cinder_metal_ring_release_read(c->ring, slot.slot_index);
			c->err = -EIO;
			return NULL;
		}
		/* Spot-check first, middle, and last elements produced by Metal -> R9700 */
		cinder_metal_barrier_acquire();
		const uint32_t *u = c->cpu_base + (slot.byte_offset / sizeof(uint32_t));
		uint32_t seed = (uint32_t)slot.tag;
		uint32_t idxs[3] = { 0u, c->elems_per_tile / 2u, c->elems_per_tile - 1u };
		for (int k = 0; k < 3; k++) {
			uint32_t i = idxs[k];
			uint32_t want = ((i ^ seed) + 1u) * 3u + c->bias;
			if (u[i] != want) {
				fprintf(stderr, "FAIL Proxy B mismatch tile=%u idx=%u got=%u want=%u\n",
					t, i, u[i], want);
				(void)cinder_metal_ring_release_read(c->ring, slot.slot_index);
				c->err = -EIO;
				return NULL;
			}
		}
		rc = cinder_metal_ring_release_read(c->ring, slot.slot_index);
		if (rc != 0) {
			c->err = rc;
			return NULL;
		}
	}
	return NULL;
}

static int run_hip_suite(cinder_metal_ctx_t *mctx,
			 cinder_metal_pipeline_t *pipe_fill,
			 cinder_metal_pipeline_t *pipe_finish,
			 const char *lib_path,
			 const char *hipcc_path,
			 const char *arch,
			 uint32_t metal_flags,
			 uint32_t ping_iters)
{
	size_t hsaco_len = 0;
	unsigned char *hsaco = compile_r9700_hsaco(hipcc_path, arch, &hsaco_len);
	CHECK(hsaco != NULL && hsaco_len > 0);

	struct hip_api hip;
	CHECK(load_hip_api(lib_path, &hip) == 0);
	CHECK(hip.hipInit(0) == 0);
	int count = 0;
	CHECK(hip.hipGetDeviceCount(&count) == 0 && count >= 1);
	CHECK(hip.hipSetDevice(0) == 0);

	char gpu_name[128] = {0};
	CHECK(hip.hipDeviceGetName(gpu_name, (int)sizeof(gpu_name), 0) == 0);
	fprintf(stderr, "  [HIP] R9700 device: %s (HSACO %zu B, flags=0x%x)\n",
		gpu_name, hsaco_len, metal_flags);

	hipModule_t mod = NULL;
	hipFunction_t fn = NULL;
	hipStream_t stream = NULL;
	hipEvent_t ev = NULL;
	CHECK(hip.hipModuleLoadData(&mod, hsaco) == 0 && mod != NULL);
	free(hsaco);
	CHECK(hip.hipModuleGetFunction(&fn, mod, "cinder_dual_xform") == 0 && fn != NULL);
	/* hipStreamNonBlocking = 1, hipEventDisableTiming = 2 */
	CHECK(hip.hipStreamCreateWithFlags(&stream, 1u) == 0 && stream != NULL);
	CHECK(hip.hipEventCreateWithFlags(&ev, 2u) == 0 && ev != NULL);

	const struct cinder_metal_hip_fns hip_fns = {
		.host_malloc             = hip.hipHostMalloc,
		.host_get_device_pointer = hip.hipHostGetDevicePointer,
		.host_free               = hip.hipHostFree,
	};

	const bool expect_zc = (metal_flags & CINDER_METAL_FLAG_FORCE_STAGED) == 0u;
	const uint32_t mask = 0xA5A55A5Au;
	const uint32_t bias = 7u;

	/* 1. Gate 0 + Bit-exact cross-GPU sweep */
	const size_t sweep_sizes[] = {
		16u * 1024u,
		256u * 1024u,
		4u * 1024u * 1024u,
		16u * 1024u * 1024u,
	};
	for (size_t s = 0; s < sizeof(sweep_sizes) / sizeof(sweep_sizes[0]); s++) {
		size_t bytes = sweep_sizes[s];
		uint32_t elems = (uint32_t)(bytes / sizeof(uint32_t));
		cinder_metal_buf_t *buf = NULL;
		CHECK(cinder_metal_hip_alloc(mctx, &hip_fns, bytes, metal_flags, &buf) == 0);

		struct cinder_metal_buf_info info;
		CHECK(cinder_metal_buf_get_info(buf, &info) == 0);
		CHECK(info.is_zero_copy == expect_zc);
		CHECK(info.size == bytes);

		struct msl_params p = { .seed = 0x5A5A0000u + (uint32_t)s, .mask = mask };
		double t0 = now_us();
		CHECK(cinder_metal_dispatch_1d(mctx, pipe_fill, buf, 0, &p, sizeof(p), elems, true) == 0);
		CHECK(cinder_metal_buf_sync_to_r9700(buf, 0, bytes) == 0);
		CHECK(launch_r9700_xform(&hip, fn, stream, ev, info.r9700_gpuva, elems, bias) == 0);
		CHECK(cinder_metal_buf_sync_to_metal(buf, 0, bytes) == 0);
		CHECK(cinder_metal_dispatch_1d(mctx, pipe_finish, buf, 0, &p, sizeof(p), elems, true) == 0);
		CHECK(cinder_metal_buf_sync_to_r9700(buf, 0, bytes) == 0);
		double dt_us = now_us() - t0;

		const uint32_t *u = (const uint32_t *)info.cpu_ptr;
		for (uint32_t i = 0; i < elems; i++) {
			uint32_t want = expected_val(i, p.seed, bias, mask);
			if (u[i] != want) {
				fprintf(stderr, "FAIL sweep %zu B mismatch at [%u]: got=0x%08x want=0x%08x\n",
					bytes, i, u[i], want);
				return 1;
			}
		}
		fprintf(stderr, "  [PASS] Gate 0 sweep %6zu KiB (zero_copy=%d): %u/%u exact in %.1f us\n",
			bytes >> 10, info.is_zero_copy ? 1 : 0, elems, elems, dt_us);
		CHECK(cinder_metal_buf_destroy(buf) == 0);
	}

	/* 2. Proxy A: Drafter/Target ping-pong latency (16 KiB & 64 KiB) */
	const size_t ping_sizes[] = { 16u * 1024u, 64u * 1024u };
	double *samples = (double *)malloc(sizeof(double) * ping_iters);
	CHECK(samples != NULL);

	for (size_t s = 0; s < sizeof(ping_sizes) / sizeof(ping_sizes[0]); s++) {
		size_t bytes = ping_sizes[s];
		uint32_t elems = (uint32_t)(bytes / sizeof(uint32_t));
		cinder_metal_buf_t *buf = NULL;
		cinder_metal_ring_t *ring = NULL;
		CHECK(cinder_metal_hip_alloc(mctx, &hip_fns, bytes, metal_flags, &buf) == 0);
		CHECK(cinder_metal_ring_create_for_buf(buf, 1u, bytes, &ring) == 0);

		struct cinder_metal_buf_info info;
		CHECK(cinder_metal_buf_get_info(buf, &info) == 0);

		const uint32_t warmup = 10u;
		uint32_t last_seed = 0;
		for (uint32_t it = 0; it < warmup + ping_iters; it++) {
			struct msl_params p = { .seed = 0x1000u + it, .mask = mask };
			last_seed = p.seed;
			double t0 = now_us();

			struct cinder_metal_ring_slot wslot, rslot;
			CHECK(cinder_metal_ring_acquire_write(ring, 5000000000ULL, &wslot) == 0);
			CHECK(cinder_metal_dispatch_1d(mctx, pipe_fill, buf, wslot.byte_offset,
						       &p, sizeof(p), elems, true) == 0);
			CHECK(cinder_metal_ring_publish(ring, wslot.slot_index, bytes,
							CINDER_METAL_DIR_METAL_TO_R9700, it) == 0);

			CHECK(cinder_metal_ring_acquire_read(ring, 5000000000ULL, &rslot) == 0);
			CHECK(launch_r9700_xform(&hip, fn, stream, ev,
						 info.r9700_gpuva + rslot.byte_offset,
						 elems, bias) == 0);
			CHECK(cinder_metal_ring_release_read(ring, rslot.slot_index) == 0);

			CHECK(cinder_metal_ring_acquire_write(ring, 5000000000ULL, &wslot) == 0);
			CHECK(cinder_metal_ring_publish(ring, wslot.slot_index, bytes,
							CINDER_METAL_DIR_R9700_TO_METAL, it) == 0);

			CHECK(cinder_metal_ring_acquire_read(ring, 5000000000ULL, &rslot) == 0);
			CHECK(cinder_metal_dispatch_1d(mctx, pipe_finish, buf, rslot.byte_offset,
						       &p, sizeof(p), elems, true) == 0);
			CHECK(cinder_metal_ring_release_read(ring, rslot.slot_index) == 0);

			double dt = now_us() - t0;
			if (it >= warmup)
				samples[it - warmup] = dt;
		}
		CHECK(cinder_metal_buf_sync_to_r9700(buf, 0, bytes) == 0);
		const uint32_t *u = (const uint32_t *)info.cpu_ptr;
		for (uint32_t i = 0; i < elems; i++)
			CHECK(u[i] == expected_val(i, last_seed, bias, mask));

		qsort(samples, ping_iters, sizeof(double), cmp_double);
		double p_min = samples[0];
		double p_med = samples[ping_iters / 2u];
		double p_95  = samples[(ping_iters * 95u) / 100u];
		fprintf(stderr, "  [PASS] Proxy A ping-pong %3zu KiB (%u iters, zero_copy=%d): "
			"min=%.1f us  median=%.1f us  p95=%.1f us\n",
			bytes >> 10, ping_iters, info.is_zero_copy ? 1 : 0,
			p_min, p_med, p_95);

		CHECK(cinder_metal_ring_destroy(ring) == 0);
		CHECK(cinder_metal_buf_destroy(buf) == 0);
	}
	free(samples);

	/* 3. Proxy B: Layer/MoE overlapped 4-slot ring streaming (1 MiB, 4 MiB, 8 MiB tiles) */
	const size_t tile_sizes[] = {
		1u * 1024u * 1024u,
		4u * 1024u * 1024u,
		8u * 1024u * 1024u,
	};
	const uint32_t ring_slots = 4u;
	const uint32_t tile_count = 32u;

	for (size_t s = 0; s < sizeof(tile_sizes) / sizeof(tile_sizes[0]); s++) {
		size_t tile_bytes = tile_sizes[s];
		size_t arena_bytes = tile_bytes * ring_slots;
		uint32_t elems = (uint32_t)(tile_bytes / sizeof(uint32_t));

		cinder_metal_buf_t *buf = NULL;
		cinder_metal_ring_t *ring = NULL;
		CHECK(cinder_metal_hip_alloc(mctx, &hip_fns, arena_bytes, metal_flags, &buf) == 0);
		CHECK(cinder_metal_ring_create_for_buf(buf, ring_slots, tile_bytes, &ring) == 0);

		struct cinder_metal_buf_info info;
		CHECK(cinder_metal_buf_get_info(buf, &info) == 0);
		CHECK(info.is_zero_copy == expect_zc);

		/* 3a: Serialized baseline (Metal fill -> R9700 xform sequentially) */
		double ts0 = now_us();
		for (uint32_t t = 0; t < tile_count; t++) {
			size_t off = (t % ring_slots) * tile_bytes;
			struct msl_params p = { .seed = 0x7000u + t, .mask = mask };
			CHECK(cinder_metal_dispatch_1d(mctx, pipe_fill, buf, off,
						       &p, sizeof(p), elems, true) == 0);
			CHECK(cinder_metal_buf_sync_to_r9700(buf, off, tile_bytes) == 0);
			CHECK(launch_r9700_xform(&hip, fn, stream, ev,
						 info.r9700_gpuva + off, elems, bias) == 0);
		}
		double ser_s = (now_us() - ts0) * 1e-6;

		/* 3b: Overlapped 4-slot ring (Apple Silicon producer thread || R9700 consumer thread) */
		struct proxy_b_consumer_ctx cctx = {
			.hip            = &hip,
			.fn             = fn,
			.stream         = stream,
			.ev             = ev,
			.ring           = ring,
			.base_gpuva     = info.r9700_gpuva,
			.cpu_base       = (const uint32_t *)info.cpu_ptr,
			.tiles          = tile_count,
			.elems_per_tile = elems,
			.bias           = bias,
			.err            = 0,
		};
		pthread_t cthread;
		double to0 = now_us();
		CHECK(pthread_create(&cthread, NULL, proxy_b_r9700_consumer, &cctx) == 0);
		for (uint32_t t = 0; t < tile_count; t++) {
			struct cinder_metal_ring_slot wslot;
			uint32_t seed = 0x9000u + t;
			struct msl_params p = { .seed = seed, .mask = mask };
			CHECK(cinder_metal_ring_acquire_write(ring, 10000000000ULL, &wslot) == 0);
			CHECK(cinder_metal_dispatch_1d(mctx, pipe_fill, buf, wslot.byte_offset,
						       &p, sizeof(p), elems, true) == 0);
			CHECK(cinder_metal_ring_publish(ring, wslot.slot_index, tile_bytes,
							CINDER_METAL_DIR_METAL_TO_R9700, seed) == 0);
		}
		CHECK(pthread_join(cthread, NULL) == 0);
		double ovl_s = (now_us() - to0) * 1e-6;
		CHECK(cctx.err == 0);

		/* Bidirectional traffic: R9700 reads tile_bytes and writes tile_bytes over TB5 */
		double total_gb = ((double)tile_count * (double)tile_bytes * 2.0) / 1e9;
		fprintf(stderr, "  [PASS] Proxy B 4-slot ring %2zu MiB x %u tiles (zero_copy=%d): "
			"serial=%.2f GB/s (%.1f ms)  overlapped=%.2f GB/s (%.1f ms)  speedup=%.2fx\n",
			tile_bytes >> 20, tile_count, info.is_zero_copy ? 1 : 0,
			total_gb / ser_s, ser_s * 1e3,
			total_gb / ovl_s, ovl_s * 1e3,
			ser_s / ovl_s);

		CHECK(cinder_metal_ring_destroy(ring) == 0);
		CHECK(cinder_metal_buf_destroy(buf) == 0);
	}

	CHECK(hip.hipEventDestroy(ev) == 0);
	CHECK(hip.hipStreamDestroy(stream) == 0);
	CHECK(hip.hipModuleUnload(mod) == 0);
	dlclose(hip.dl);
	return 0;
}

/* ---- HSA Path 2 dynamic ABI (Gate 0 + Metal -> R9700 VRAM -> Metal zero-copy) ---- */

typedef struct { uint64_t handle; } hsa_agent_t_;
typedef struct { uint64_t handle; } hsa_pool_t_;
typedef int (*hsa_iter_agent_cb_)(hsa_agent_t_, void *);
typedef int (*hsa_iter_pool_cb_)(hsa_pool_t_, void *);

struct hsa_api {
	void *dl;
	int (*hsa_init)(void);
	int (*hsa_shut_down)(void);
	int (*hsa_iterate_agents)(hsa_iter_agent_cb_, void *);
	int (*hsa_agent_get_info)(hsa_agent_t_, int, void *);
	int (*hsa_amd_agent_iterate_memory_pools)(hsa_agent_t_, hsa_iter_pool_cb_, void *);
	int (*hsa_amd_memory_pool_get_info)(hsa_pool_t_, int, void *);
	int (*hsa_amd_memory_pool_allocate)(hsa_pool_t_, size_t, uint32_t, void **);
	int (*hsa_amd_memory_pool_free)(void *);
	int (*hsa_memory_copy)(void *, const void *, size_t);
};

static struct hsa_api g_hsa_api;

static int hsa_pool_alloc_bridge(uint64_t pool_handle, size_t size, uint32_t flags, void **ptr)
{
	hsa_pool_t_ p = { .handle = pool_handle };
	return g_hsa_api.hsa_amd_memory_pool_allocate(p, size, flags, ptr);
}

static int hsa_pool_free_bridge(void *ptr)
{
	return g_hsa_api.hsa_amd_memory_pool_free(ptr);
}

struct hsa_discovery {
	hsa_agent_t_ gpu;
	hsa_agent_t_ cpu;
	hsa_pool_t_  vram;
	hsa_pool_t_  host;
};

static int find_agents_cb(hsa_agent_t_ agent, void *data)
{
	struct hsa_discovery *d = (struct hsa_discovery *)data;
	int dtype = -1;
	/* HSA_AGENT_INFO_DEVICE = 17; CPU = 0, GPU = 1 */
	g_hsa_api.hsa_agent_get_info(agent, 17, &dtype);
	if (dtype == 1 && !d->gpu.handle) d->gpu = agent;
	if (dtype == 0 && !d->cpu.handle) d->cpu = agent;
	return 0;
}

static int find_vram_cb(hsa_pool_t_ pool, void *data)
{
	struct hsa_discovery *d = (struct hsa_discovery *)data;
	int seg = -1;
	uint32_t flags = 0;
	/* HSA_AMD_MEMORY_POOL_INFO_SEGMENT = 0 (GLOBAL=0), GLOBAL_FLAGS = 1 (COARSE=4) */
	g_hsa_api.hsa_amd_memory_pool_get_info(pool, 0, &seg);
	g_hsa_api.hsa_amd_memory_pool_get_info(pool, 1, &flags);
	if (seg == 0 && (flags & 4u) && !d->vram.handle)
		d->vram = pool;
	return 0;
}

static int find_host_cb(hsa_pool_t_ pool, void *data)
{
	struct hsa_discovery *d = (struct hsa_discovery *)data;
	int seg = -1;
	uint32_t flags = 0;
	/* GLOBAL_FLAGS FINE_GRAINED = 2 */
	g_hsa_api.hsa_amd_memory_pool_get_info(pool, 0, &seg);
	g_hsa_api.hsa_amd_memory_pool_get_info(pool, 1, &flags);
	if (seg == 0 && (flags & 2u) && !d->host.handle)
		d->host = pool;
	return 0;
}

#define LOAD_HSA(name) do { \
	*(void **)(&g_hsa_api.name) = dlsym(g_hsa_api.dl, #name); \
	if (!g_hsa_api.name) { \
		fprintf(stderr, "FAIL missing HSA symbol: %s\n", #name); \
		return 1; \
	} \
} while (0)

static int run_hsa_suite(cinder_metal_ctx_t *mctx,
			 cinder_metal_pipeline_t *pipe_fill,
			 cinder_metal_pipeline_t *pipe_finish,
			 const char *hsa_lib_path,
			 uint32_t metal_flags)
{
	memset(&g_hsa_api, 0, sizeof(g_hsa_api));
	g_hsa_api.dl = dlopen(hsa_lib_path, RTLD_NOW | RTLD_LOCAL);
	if (!g_hsa_api.dl) {
		fprintf(stderr, "FAIL dlopen(%s): %s\n", hsa_lib_path, dlerror());
		return 1;
	}
	LOAD_HSA(hsa_init);
	LOAD_HSA(hsa_shut_down);
	LOAD_HSA(hsa_iterate_agents);
	LOAD_HSA(hsa_agent_get_info);
	LOAD_HSA(hsa_amd_agent_iterate_memory_pools);
	LOAD_HSA(hsa_amd_memory_pool_get_info);
	LOAD_HSA(hsa_amd_memory_pool_allocate);
	LOAD_HSA(hsa_amd_memory_pool_free);
	LOAD_HSA(hsa_memory_copy);

	CHECK(g_hsa_api.hsa_init() == 0);
	struct hsa_discovery d = {0};
	CHECK(g_hsa_api.hsa_iterate_agents(find_agents_cb, &d) == 0);
	CHECK(d.gpu.handle != 0 && d.cpu.handle != 0);
	CHECK(g_hsa_api.hsa_amd_agent_iterate_memory_pools(d.gpu, find_vram_cb, &d) == 0);
	CHECK(g_hsa_api.hsa_amd_agent_iterate_memory_pools(d.cpu, find_host_cb, &d) == 0);
	CHECK(d.vram.handle != 0 && d.host.handle != 0);

	const struct cinder_metal_hsa_fns hsa_fns = {
		.pool_allocate = hsa_pool_alloc_bridge,
		.pool_free     = hsa_pool_free_bridge,
	};

	const size_t bytes = 4u * 1024u * 1024u;
	const uint32_t elems = (uint32_t)(bytes / sizeof(uint32_t));
	cinder_metal_buf_t *src_buf = NULL;
	cinder_metal_buf_t *dst_buf = NULL;
	CHECK(cinder_metal_hsa_alloc(mctx, &hsa_fns, d.host.handle, bytes, metal_flags, &src_buf) == 0);
	CHECK(cinder_metal_hsa_alloc(mctx, &hsa_fns, d.host.handle, bytes, metal_flags, &dst_buf) == 0);

	struct cinder_metal_buf_info sinfo, dinfo;
	CHECK(cinder_metal_buf_get_info(src_buf, &sinfo) == 0);
	CHECK(cinder_metal_buf_get_info(dst_buf, &dinfo) == 0);
	const bool expect_zc = (metal_flags & CINDER_METAL_FLAG_FORCE_STAGED) == 0u;
	CHECK(sinfo.is_zero_copy == expect_zc && dinfo.is_zero_copy == expect_zc);
	CHECK(sinfo.r9700_gpuva == (uint64_t)(uintptr_t)sinfo.cpu_ptr);

	void *d_vram = NULL;
	CHECK(g_hsa_api.hsa_amd_memory_pool_allocate(d.vram, bytes, 0, &d_vram) == 0 && d_vram != NULL);

	struct msl_params p = { .seed = 0x33330000u, .mask = 0xA5A55A5Au };
	/* Metal writes src_buf -> R9700 SDMA copies src_buf -> VRAM -> dst_buf -> Metal finishes dst_buf */
	double t0 = now_us();
	CHECK(cinder_metal_dispatch_1d(mctx, pipe_fill, src_buf, 0, &p, sizeof(p), elems, true) == 0);
	CHECK(cinder_metal_buf_sync_to_r9700(src_buf, 0, bytes) == 0);
	double t_sdma0 = now_us();
	CHECK(g_hsa_api.hsa_memory_copy(d_vram, sinfo.cpu_ptr, bytes) == 0);
	CHECK(g_hsa_api.hsa_memory_copy(dinfo.cpu_ptr, d_vram, bytes) == 0);
	double t_sdma1 = now_us();
	CHECK(cinder_metal_buf_sync_to_metal(dst_buf, 0, bytes) == 0);
	CHECK(cinder_metal_dispatch_1d(mctx, pipe_finish, dst_buf, 0, &p, sizeof(p), elems, true) == 0);
	CHECK(cinder_metal_buf_sync_to_r9700(dst_buf, 0, bytes) == 0);
	double dt_us = now_us() - t0;

	const uint32_t *u = (const uint32_t *)dinfo.cpu_ptr;
	for (uint32_t i = 0; i < elems; i++) {
		uint32_t want = (((i ^ p.seed) + 1u) ^ p.mask) + 17u;
		if (u[i] != want) {
			fprintf(stderr, "FAIL HSA mismatch at [%u]: got=0x%08x want=0x%08x\n",
				i, u[i], want);
			return 1;
		}
	}
	double sdma_gb_s = ((double)bytes * 2.0 / 1e9) / ((t_sdma1 - t_sdma0) * 1e-6);
	fprintf(stderr, "  [PASS] Gate 0 HSA 4 MiB Metal -> R9700 VRAM -> Metal (zero_copy=%d): "
		"%u/%u exact, SDMA=%.2f GB/s, total=%.2f ms\n",
		sinfo.is_zero_copy ? 1 : 0, elems, elems, sdma_gb_s, dt_us * 1e-3);

	CHECK(g_hsa_api.hsa_amd_memory_pool_free(d_vram) == 0);
	CHECK(cinder_metal_buf_destroy(dst_buf) == 0);
	CHECK(cinder_metal_buf_destroy(src_buf) == 0);
	CHECK(g_hsa_api.hsa_shut_down() == 0);
	dlclose(g_hsa_api.dl);
	return 0;
}

int main(int argc, char **argv)
{
	bool use_hsa = false;
	bool force_staged = false;
	uint32_t ping_iters = 200u;
	const char *hip_lib = getenv("CINDER_HIP_LIB");
	const char *hsa_lib = getenv("CINDER_HSA_LIB");
	const char *hipcc = getenv("CINDER_HIPCC");
	const char *arch = getenv("CINDER_HIP_ARCH");

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--hip") == 0) {
			use_hsa = false;
		} else if (strcmp(argv[i], "--hsa") == 0) {
			use_hsa = true;
		} else if (strcmp(argv[i], "--staged") == 0) {
			force_staged = true;
		} else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
			ping_iters = (uint32_t)strtoul(argv[++i], NULL, 10);
			if (ping_iters == 0u) ping_iters = 1u;
		} else if (strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
			if (use_hsa) hsa_lib = argv[++i];
			else hip_lib = argv[++i];
		} else if (strcmp(argv[i], "--hipcc") == 0 && i + 1 < argc) {
			hipcc = argv[++i];
		} else if (strcmp(argv[i], "--arch") == 0 && i + 1 < argc) {
			arch = argv[++i];
		} else {
			fprintf(stderr, "Usage: %s [--hip|--hsa] [--staged] [--iters N] [--lib PATH] [--hipcc PATH] [--arch gfx1201]\n", argv[0]);
			return 2;
		}
	}

	if (!hip_lib || !*hip_lib) {
		hip_lib = (access("build/hip/libamdhip64.dylib", R_OK) == 0)
			? "build/hip/libamdhip64.dylib"
			: "third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib";
	}
	if (!hsa_lib || !*hsa_lib)
		hsa_lib = "build/hsa/libhsa-runtime64.dylib";
	if (!hipcc || !*hipcc)
		hipcc = "scripts/cinder-hipcc.sh";
	if (!arch || !*arch)
		arch = "gfx1201";

	fprintf(stderr, "=== Cinder Stage 2a Live Dual-GPU Metal <-> R9700 Test (%s, %s, SIP ON) ===\n",
		use_hsa ? "HSA" : "HIP 7",
		force_staged ? "STAGED baseline" : "ZERO-COPY");

	cinder_metal_ctx_t *mctx = NULL;
	CHECK(cinder_metal_ctx_create(&mctx) == 0);
	struct cinder_metal_device_info dinfo;
	CHECK(cinder_metal_get_device_info(mctx, &dinfo) == 0);
	fprintf(stderr, "  [Metal] Host GPU: %s (unified=%u, metal4=%u, max_buf=%llu MiB)\n",
		dinfo.name, dinfo.has_unified_memory, dinfo.supports_metal4,
		(unsigned long long)(dinfo.max_buffer_length >> 20));

	char err_buf[256] = {0};
	cinder_metal_pipeline_t *pipe_fill = NULL;
	cinder_metal_pipeline_t *pipe_finish = NULL;
	CHECK(cinder_metal_pipeline_compile_msl(mctx, k_msl_dual_kernels, "metal_fill",
						&pipe_fill, err_buf, sizeof(err_buf)) == 0);
	CHECK(cinder_metal_pipeline_compile_msl(mctx, k_msl_dual_kernels, "metal_finish",
						&pipe_finish, err_buf, sizeof(err_buf)) == 0);

	uint32_t metal_flags = force_staged ? CINDER_METAL_FLAG_FORCE_STAGED
					    : CINDER_METAL_FLAG_ZERO_COPY_ONLY;
	int rc = use_hsa
		? run_hsa_suite(mctx, pipe_fill, pipe_finish, hsa_lib, metal_flags)
		: run_hip_suite(mctx, pipe_fill, pipe_finish, hip_lib, hipcc, arch, metal_flags, ping_iters);

	cinder_metal_pipeline_destroy(pipe_finish);
	cinder_metal_pipeline_destroy(pipe_fill);
	cinder_metal_ctx_destroy(mctx);

	if (rc == 0)
		fprintf(stderr, "=== ALL STAGE 2a DUAL-GPU CHECKS PASSED ===\n");
	return rc;
}
