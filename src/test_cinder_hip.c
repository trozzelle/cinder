/*
 * Cinder Stage 1b.3 Track 3c: test_cinder_hip.c
 *
 * End-to-end live R9700 verification of native macOS arm64 libamdhip64.dylib
 * (ROCm/hrx-system libhrx over libamdf -> libmlg_drm -> cinderd, SIP ON):
 *   1. dlopen libamdhip64.dylib (via CINDER_HIP_LIB / build/hip/libamdhip64.dylib)
 *   2. hipInit(0), hipGetDeviceCount, hipDeviceGetName, hipRuntimeGetVersion,
 *      hipMemGetInfo
 *   3. 4 MiB hipMalloc -> hipMemcpyHtoD -> hipMemcpyDtoH -> hipFree round-trip
 *   4. Optional gfx1201 HSACO kernel compile + hipModuleLoadData +
 *      hipModuleLaunchKernel + hipStreamSynchronize + 256/256 exact verify
 *      (when scripts/cinder-hipcc.sh and LLVM/LLD are available, or --hsaco)
 */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef int hipError_t;
typedef void *hipModule_t;
typedef void *hipFunction_t;
typedef void *hipStream_t;

typedef hipError_t (*pfn_hipInit)(unsigned int);
typedef hipError_t (*pfn_hipGetDeviceCount)(int *);
typedef hipError_t (*pfn_hipSetDevice)(int);
typedef hipError_t (*pfn_hipDeviceGetName)(char *, int, int);
typedef hipError_t (*pfn_hipRuntimeGetVersion)(int *);
typedef hipError_t (*pfn_hipMemGetInfo)(size_t *, size_t *);
typedef hipError_t (*pfn_hipMalloc)(void **, size_t);
typedef hipError_t (*pfn_hipFree)(void *);
typedef hipError_t (*pfn_hipMemcpyHtoD)(void *, const void *, size_t);
typedef hipError_t (*pfn_hipMemcpyDtoH)(void *, const void *, size_t);
typedef hipError_t (*pfn_hipModuleLoadData)(hipModule_t *, const void *);
typedef hipError_t (*pfn_hipModuleUnload)(hipModule_t);
typedef hipError_t (*pfn_hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *);
typedef hipError_t (*pfn_hipModuleLaunchKernel)(
    hipFunction_t, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, hipStream_t, void **, void **);
typedef hipError_t (*pfn_hipStreamCreate)(hipStream_t *);
typedef hipError_t (*pfn_hipStreamDestroy)(hipStream_t);
typedef hipError_t (*pfn_hipStreamSynchronize)(hipStream_t);

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#define LOAD_SYM(h, name) do { \
    p_##name = (pfn_##name)dlsym((h), #name); \
    if (!p_##name) { \
        fprintf(stderr, "FAIL missing symbol: %s\n", #name); \
        return 1; \
    } \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static unsigned char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    unsigned char *buf = (unsigned char *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int compile_smoke_hsaco(const char *hipcc_path, const char *arch,
                               const char *src_path, const char *out_path) {
    static const char kKernelSrc[] =
        "extern \"C\" __attribute__((global)) void cinder_hip_add(unsigned int *out, unsigned int n, unsigned int bias) {\n"
        "  unsigned int i = __builtin_amdgcn_workgroup_id_x() * 64u + __builtin_amdgcn_workitem_id_x();\n"
        "  if (i < n) out[i] = i * 3u + bias;\n"
        "}\n";
    FILE *f = fopen(src_path, "wb");
    if (!f) return -1;
    size_t len = strlen(kKernelSrc);
    if (fwrite(kKernelSrc, 1, len, f) != len) {
        fclose(f);
        return -1;
    }
    fclose(f);

    char arch_flag[64];
    snprintf(arch_flag, sizeof(arch_flag), "--offload-arch=%s", arch);

    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execl(hipcc_path, hipcc_path,
              "--genco", arch_flag, "-nogpulib", "-nogpuinc", "-O2",
              src_path, "-o", out_path, (char *)NULL);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

int main(int argc, char **argv) {
    const char *lib_path = getenv("CINDER_HIP_LIB");
    const char *hipcc_path = getenv("CINDER_HIPCC");
    const char *arch = getenv("CINDER_HIP_ARCH");
    const char *hsaco_path = NULL;
    int skip_kernel = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib_path = argv[++i];
        } else if (strcmp(argv[i], "--hipcc") == 0 && i + 1 < argc) {
            hipcc_path = argv[++i];
        } else if (strcmp(argv[i], "--arch") == 0 && i + 1 < argc) {
            arch = argv[++i];
        } else if (strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) {
            hsaco_path = argv[++i];
        } else if (strcmp(argv[i], "--no-kernel") == 0) {
            skip_kernel = 1;
        } else {
            fprintf(stderr, "Usage: %s [--lib PATH] [--hipcc PATH] [--arch gfx1201] [--hsaco PATH] [--no-kernel]\n", argv[0]);
            return 2;
        }
    }

    if (!lib_path || !*lib_path) {
        if (access("build/hip/libamdhip64.dylib", R_OK) == 0) {
            lib_path = "build/hip/libamdhip64.dylib";
        } else {
            lib_path = "third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib";
        }
    }
    if (!hipcc_path || !*hipcc_path) hipcc_path = "scripts/cinder-hipcc.sh";
    if (!arch || !*arch) arch = "gfx1201";

    /* Compile or load HSACO before dlopen/hipInit so fork() never runs in a
     * multithreaded HIP runtime process. */
    unsigned char *hsaco = NULL;
    size_t hsaco_len = 0;
    if (!skip_kernel) {
        char tmp_src[] = "/tmp/cinder_hip_smoke_XXXXXX.hip";
        char tmp_out[] = "/tmp/cinder_hip_smoke_XXXXXX.hsaco";
        int created_tmp = 0;
        const char *use_hsaco = hsaco_path;
        if (!use_hsaco) {
            if (access(hipcc_path, X_OK) != 0) {
                skip_kernel = 1;
                fprintf(stderr, "  [SKIP] Kernel launch: %s not executable\n", hipcc_path);
            } else {
                int fd1 = mkstemps(tmp_src, 4);
                int fd2 = mkstemps(tmp_out, 6);
                CHECK(fd1 >= 0 && fd2 >= 0);
                close(fd1);
                close(fd2);
                created_tmp = 1;
                if (compile_smoke_hsaco(hipcc_path, arch, tmp_src, tmp_out) != 0) {
                    unlink(tmp_src);
                    unlink(tmp_out);
                    fprintf(stderr, "FAIL compiling %s smoke kernel via %s\n", arch, hipcc_path);
                    return 1;
                }
                use_hsaco = tmp_out;
            }
        }
        if (!skip_kernel) {
            hsaco = read_entire_file(use_hsaco, &hsaco_len);
            if (created_tmp) {
                unlink(tmp_src);
                unlink(tmp_out);
            }
            CHECK(hsaco != NULL && hsaco_len > 0);
        }
    }

    fprintf(stderr, "=== Cinder Stage 1b.3 Live HIP 7 Runtime Test (SIP ON) ===\n");
    void *h = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        free(hsaco);
        fprintf(stderr, "FAIL dlopen(%s): %s\n", lib_path, dlerror());
        return 1;
    }

    pfn_hipInit p_hipInit = NULL;
    pfn_hipGetDeviceCount p_hipGetDeviceCount = NULL;
    pfn_hipSetDevice p_hipSetDevice = NULL;
    pfn_hipDeviceGetName p_hipDeviceGetName = NULL;
    pfn_hipRuntimeGetVersion p_hipRuntimeGetVersion = NULL;
    pfn_hipMemGetInfo p_hipMemGetInfo = NULL;
    pfn_hipMalloc p_hipMalloc = NULL;
    pfn_hipFree p_hipFree = NULL;
    pfn_hipMemcpyHtoD p_hipMemcpyHtoD = NULL;
    pfn_hipMemcpyDtoH p_hipMemcpyDtoH = NULL;
    pfn_hipModuleLoadData p_hipModuleLoadData = NULL;
    pfn_hipModuleUnload p_hipModuleUnload = NULL;
    pfn_hipModuleGetFunction p_hipModuleGetFunction = NULL;
    pfn_hipModuleLaunchKernel p_hipModuleLaunchKernel = NULL;
    pfn_hipStreamCreate p_hipStreamCreate = NULL;
    pfn_hipStreamDestroy p_hipStreamDestroy = NULL;
    pfn_hipStreamSynchronize p_hipStreamSynchronize = NULL;

    LOAD_SYM(h, hipInit);
    LOAD_SYM(h, hipGetDeviceCount);
    LOAD_SYM(h, hipSetDevice);
    LOAD_SYM(h, hipDeviceGetName);
    LOAD_SYM(h, hipRuntimeGetVersion);
    LOAD_SYM(h, hipMemGetInfo);
    LOAD_SYM(h, hipMalloc);
    LOAD_SYM(h, hipFree);
    LOAD_SYM(h, hipMemcpyHtoD);
    LOAD_SYM(h, hipMemcpyDtoH);
    LOAD_SYM(h, hipModuleLoadData);
    LOAD_SYM(h, hipModuleUnload);
    LOAD_SYM(h, hipModuleGetFunction);
    LOAD_SYM(h, hipModuleLaunchKernel);
    LOAD_SYM(h, hipStreamCreate);
    LOAD_SYM(h, hipStreamDestroy);
    LOAD_SYM(h, hipStreamSynchronize);

    CHECK(p_hipInit(0) == 0);
    int count = 0;
    CHECK(p_hipGetDeviceCount(&count) == 0 && count >= 1);
    CHECK(p_hipSetDevice(0) == 0);

    char name[128] = {0};
    int rt_ver = 0;
    size_t mem_free = 0, mem_total = 0;
    CHECK(p_hipDeviceGetName(name, (int)sizeof(name), 0) == 0);
    CHECK(p_hipRuntimeGetVersion(&rt_ver) == 0);
    CHECK(p_hipMemGetInfo(&mem_free, &mem_total) == 0 && mem_total > 0);
    fprintf(stderr, "  [PASS] Device 0: %s (HIP runtime %d, VRAM %zu/%zu MiB)\n",
            name, rt_ver, mem_free >> 20, mem_total >> 20);

    /* 4 MiB HtoD -> DtoH round-trip */
    const size_t kBytes = 4u * 1024u * 1024u;
    uint32_t *h_src = (uint32_t *)malloc(kBytes);
    uint32_t *h_dst = (uint32_t *)calloc(1, kBytes);
    CHECK(h_src && h_dst);
    for (size_t i = 0; i < kBytes / sizeof(uint32_t); i++) {
        h_src[i] = (uint32_t)(i * 2654435761u ^ 0xA5C1D300u);
    }

    void *d_buf = NULL;
    CHECK(p_hipMalloc(&d_buf, kBytes) == 0 && d_buf != NULL);
    double t0 = now_ms();
    CHECK(p_hipMemcpyHtoD(d_buf, h_src, kBytes) == 0);
    double t1 = now_ms();
    CHECK(p_hipMemcpyDtoH(h_dst, d_buf, kBytes) == 0);
    double t2 = now_ms();
    CHECK(memcmp(h_src, h_dst, kBytes) == 0);
    CHECK(p_hipFree(d_buf) == 0);
    fprintf(stderr, "  [PASS] 4 MiB HtoD/DtoH round-trip: HtoD=%.2f ms DtoH=%.2f ms\n",
            t1 - t0, t2 - t1);
    free(h_src);
    free(h_dst);

    if (!skip_kernel) {
        hipModule_t mod = NULL;
        hipFunction_t fn = NULL;
        hipStream_t stream = NULL;
        CHECK(p_hipModuleLoadData(&mod, hsaco) == 0 && mod != NULL);
        CHECK(p_hipModuleGetFunction(&fn, mod, "cinder_hip_add") == 0 && fn != NULL);
        CHECK(p_hipStreamCreate(&stream) == 0 && stream != NULL);

        uint32_t n = 256u;
        uint32_t bias = 42u;
        void *d_out = NULL;
        uint32_t h_out[256] = {0};
        CHECK(p_hipMalloc(&d_out, sizeof(h_out)) == 0);
        void *params[] = { &d_out, &n, &bias };
        CHECK(p_hipModuleLaunchKernel(fn, 4, 1, 1, 64, 1, 1, 0, stream, params, NULL) == 0);
        CHECK(p_hipStreamSynchronize(stream) == 0);
        CHECK(p_hipMemcpyDtoH(h_out, d_out, sizeof(h_out)) == 0);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t want = i * 3u + bias;
            if (h_out[i] != want) {
                fprintf(stderr, "FAIL kernel mismatch at [%u]: got=%u want=%u\n", i, h_out[i], want);
                return 1;
            }
        }
        fprintf(stderr, "  [PASS] %s HSACO kernel dispatch (%zu B code object): 256/256 exact\n",
                arch, hsaco_len);

        CHECK(p_hipFree(d_out) == 0);
        CHECK(p_hipStreamDestroy(stream) == 0);
        CHECK(p_hipModuleUnload(mod) == 0);
        free(hsaco);
    }

    dlclose(h);
    fprintf(stderr, "=== ALL HIP 7 CHECKS PASSED ===\n");
    return 0;
}
