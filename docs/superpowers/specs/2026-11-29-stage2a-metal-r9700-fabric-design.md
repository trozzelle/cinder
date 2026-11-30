# Stage 2a Design Spec: Zero-Copy Metal ↔ R9700 Shared Memory & Synchronization Fabric (`libcinder_metal`)

**Date:** 2026-11-29  
**Branch:** `feat/stage2a-metal-r9700-fabric`  
**Scope:** Stage 2a (in-process zero-copy Metal ↔ R9700 shared-memory and cross-GPU synchronization fabric). Stage 2b (custom heterogeneous dual-GPU inference engine supporting both drafter/prefill + target/decode split and layer/MoE-expert split) will build directly on this ABI in a dedicated follow-on spec.

---

## 1. Context & Hardware Constraints

Cinder runs unmodified upstream Linux `amdgpu` + `amdkfd` in a persistent macOS userspace daemon (`cinderd`) over stock, Apple-signed, notarized `TinyGPU.app` with **SIP enabled**. Stages 0 through 1b.3 already deliver:
- **Path 1 (LX DRM/KFD + HIP 7):** `libmlg_drm` → `libamdf` → `libhrx` `libamdhip64.dylib` + `scripts/cinder-hipcc.sh` (unmodified TensorFold HIP 7 verified live on R9700).
- **Path 2 (Native HSA):** `CINDER_OP_HSA_*` → `libhsa-runtime64.dylib` (`1.1 µs` MES AQL doorbells, `1.65 GB/s` TB5 SDMA).
- **Zero-copy DART Slab Pool:** `cinderd` allocates `16 KiB`-aligned, POSIX `MAP_SHARED` `shm_fd` slabs (`8..16 × 64 MiB = 512..1024 MiB`) via `TinyGPU` `CMD_MAP_SYSMEM_FD` and shares them with clients via lazy `SCM_RIGHTS` Slab Bundles.

Two verified platform invariants govern Stage 2a:
1. **Unmodified `TinyGPU.app` creates DART slabs via `CMD_MAP_SYSMEM_FD` only:** It does not expose an `IOSurfaceLookup` → `PrepareDMA` RPC. True zero-copy with SIP enabled therefore flows **Cinder-allocates → Metal-wraps**: Cinder's HIP/HSA GTT allocators obtain `16 KiB`-aligned `MAP_SHARED` DART-pinned memory, and Apple Metal wraps that existing mapping into an `MTLBuffer` (`MTLResourceStorageModeShared`) via `[MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:]`.
2. **XNU Single-`vm_map_entry` Constraint:** Apple's `newBufferWithBytesNoCopy:` requires the wrapped address range to lie inside a **single XNU virtual memory region (`vm_map_entry`)** with `16 KiB` page alignment and page-multiple length. If a GTT BO is fragmented across multiple `MAP_FIXED`-stitched slab extents, `newBufferWithBytesNoCopy:` returns `nil`. Shared arenas must therefore be allocated cleanly within a single `64 MiB` DART slab (e.g., `4–32 MiB` pre-allocated at engine startup) and sliced by byte offset for individual tensors and ring slots.

---

## 2. Goals & Non-Goals

### Goals
- Provide a pure-C11 ABI (`src/cinder_metal.h`) backed by a minimal ObjC++ library (`src/cinder_metal.mm` → `build/metal/libcinder_metal.dylib`, linking only `-framework Metal -framework Foundation`) usable from C, C++, ObjC++, Swift, Zig, or Python.
- Wrap `16 KiB`-aligned Cinder GTT allocations from **both** HIP 7 (`hipHostMallocMapped`) and HSA (`hsa_amd_memory_pool_allocate`) into zero-copy `MTLBuffer`s with strict lifetime safety and `delta = 0` DART teardown.
- Provide a pure-C11, offline-testable N-slot cross-GPU handoff ring (`src/cinder_metal_ring.h/.c`) supporting both Stage 2b execution modes:
  - **Low-latency ping-pong (1–2 slots):** cross-device speculative drafter/prefill ↔ target/decode.
  - **Overlapped streaming (2–16 slots):** layer or MoE-expert partitioning with concurrent Metal and R9700 execution.
- Prove physical zero-copy execution (`M5 Ultra Metal shader → R9700 gfx1201 shader → M5 Ultra Metal shader`, zero CPU `memcpy`), measure ping-pong latency and overlapped streaming bandwidth, and compare against an explicit staged-copy baseline.

### Non-Goals (Stage 2a)
- No changes to stock Apple-signed `TinyGPU.app`, `third_party/mac_linuxgpu`, or `cinder_wire` v2 opcodes.
- No cross-process buffer export/import (in-process dual-GPU only for Stage 2a).
- No LLM model loader, tokenizer, or inference kernels (deferred to Stage 2b).
- No mandatory link dependency from `libcinder_metal.dylib` onto `libamdhip64.dylib` or `libhsa-runtime64.dylib`.

---

## 3. Architecture & Module Decomposition

```
  Stage 2b Dual-GPU Engine / Stage 2a Benchmarks (C / C++ / ObjC++ / Zig / Swift)
       │
       ├── Header-only runtime adapters (optional, zero link coupling)
       │     ├── src/cinder_metal_hip.h  — hipHostMallocMapped + wrap + safe hipHostFree
       │     └── src/cinder_metal_hsa.h  — hsa_amd_memory_pool_allocate + wrap + safe free
       │
       ├── src/cinder_metal_ring.h/.c    — pure C11, zero Metal/HIP/HSA deps (ASan/UBSan/TSan)
       │     • N-slot (1..16) cross-GPU ring over one or more cinder_metal_buf arenas
       │     • Explicit slot ownership FSM + ARM64 dmb oshst / dmb oshld barriers
       │     • Non-blocking try_* and bounded-timeout wait_* acquire/publish/release
       │
       └── src/cinder_metal.h + src/cinder_metal.mm -> build/metal/libcinder_metal.dylib
             • Links ONLY -framework Metal -framework Foundation
             • Device lifecycle, command queue, MTLSharedEvent signaling, device info
             • Zero-copy MTLBuffer wrap (newBufferWithBytesNoCopy:StorageModeShared)
             • Explicit opt-in staged fallback mode for A/B baseline benchmarking
             • Strict reverse teardown: @autoreleasepool [MTLBuffer release] -> backing_free()
```

### 3.1 Core Public C11 API (`src/cinder_metal.h`)

Error codes use standard negative POSIX errno conventions:
- `0`: success
- `-EINVAL`: null argument, misaligned address/size (not `16 KiB`-aligned), zero size, or out-of-bounds offset
- `-ENODEV`: no Metal GPU device available
- `-EXDEV`: `newBufferWithBytesNoCopy:` rejected the mapping (e.g., multi-`vm_map_entry` fragmented VMA) when `CINDER_METAL_FLAG_ALLOW_STAGED` is not set
- `-EBUSY`: attempted to destroy a buffer while active ring slots/references remain
- `-ENOMEM`: host or Metal resource allocation failure
- `-EAGAIN`: ring full (producer) or empty (consumer) on non-blocking try
- `-ETIMEDOUT`: bounded wait expired

Flags for `cinder_metal_buf_wrap()`:
- `CINDER_METAL_FLAG_ZERO_COPY_ONLY` (`0u`, default): require true `newBufferWithBytesNoCopy:` zero-copy; return `-EXDEV` if Metal rejects the mapping.
- `CINDER_METAL_FLAG_ALLOW_STAGED` (`1u << 0`): if `newBufferWithBytesNoCopy:` fails, allocate a separate `StorageModeShared` `MTLBuffer` and mark `is_zero_copy = false`.
- `CINDER_METAL_FLAG_FORCE_STAGED` (`1u << 1`): unconditionally allocate a separate `StorageModeShared` `MTLBuffer` for A/B staged-copy vs zero-copy benchmarking.

Key types and entry points:

```c
#define CINDER_METAL_PAGE_SIZE 16384u

typedef struct cinder_metal_ctx cinder_metal_ctx_t;
typedef struct cinder_metal_buf cinder_metal_buf_t;

typedef void (*cinder_metal_backing_free_fn)(void *backing_ctx, void *cpu_ptr, size_t size);

struct cinder_metal_device_info {
    char     name[128];
    uint64_t recommended_max_working_set_bytes;
    uint64_t max_buffer_length;
    uint32_t has_unified_memory;
    uint32_t supports_metal4;
};

struct cinder_metal_buf_info {
    void     *cpu_ptr;       /* 16 KiB-aligned client virtual address */
    uint64_t  r9700_gpuva;   /* R9700 GPU virtual address (HIP/HSA) */
    size_t    size;          /* multiple of 16 KiB */
    void     *mtl_buffer;    /* opaque id<MTLBuffer> (unretained view; owned by cinder_metal_buf_t) */
    bool      is_zero_copy;  /* true iff backed by newBufferWithBytesNoCopy: */
};

/* Context & device lifecycle */
int  cinder_metal_ctx_create(cinder_metal_ctx_t **out_ctx);
void cinder_metal_ctx_destroy(cinder_metal_ctx_t *ctx);
int  cinder_metal_get_device_info(const cinder_metal_ctx_t *ctx,
                                  struct cinder_metal_device_info *out_info);
void *cinder_metal_ctx_mtl_device(const cinder_metal_ctx_t *ctx);
void *cinder_metal_ctx_mtl_queue(const cinder_metal_ctx_t *ctx);

/* Buffer wrapping, slicing, staged sync, and safe teardown */
int  cinder_metal_buf_wrap(cinder_metal_ctx_t *ctx,
                           void *cpu_ptr,
                           uint64_t r9700_gpuva,
                           size_t size,
                           uint32_t flags,
                           cinder_metal_backing_free_fn backing_free,
                           void *backing_ctx,
                           cinder_metal_buf_t **out_buf);
int  cinder_metal_buf_get_info(const cinder_metal_buf_t *buf,
                               struct cinder_metal_buf_info *out_info);
int  cinder_metal_buf_retain_user(cinder_metal_buf_t *buf);
void cinder_metal_buf_release_user(cinder_metal_buf_t *buf);
int  cinder_metal_buf_destroy(cinder_metal_buf_t *buf);

/* Explicit coherence / staged-sync hooks (no-op copy when is_zero_copy == true,
 * ARM64 dmb osh barrier only; memcpy when is_zero_copy == false) */
int  cinder_metal_buf_sync_to_r9700(cinder_metal_buf_t *buf, size_t offset, size_t bytes);
int  cinder_metal_buf_sync_to_metal(cinder_metal_buf_t *buf, size_t offset, size_t bytes);

/* Built-in pure-C Metal compute/blit helpers for C/Zig callers & tests */
typedef struct cinder_metal_pipeline cinder_metal_pipeline_t;
int  cinder_metal_pipeline_compile_msl(cinder_metal_ctx_t *ctx,
                                       const char *msl_source,
                                       const char *fn_name,
                                       cinder_metal_pipeline_t **out_pipe,
                                       char *err_buf, size_t err_cap);
void cinder_metal_pipeline_destroy(cinder_metal_pipeline_t *pipe);
int  cinder_metal_dispatch_1d(cinder_metal_ctx_t *ctx,
                              cinder_metal_pipeline_t *pipe,
                              cinder_metal_buf_t *buf,
                              size_t byte_offset,
                              const void *const_bytes, size_t const_len,
                              uint32_t thread_count,
                              bool wait_completed);
int  cinder_metal_queue_wait_idle(cinder_metal_ctx_t *ctx);
```

Notes on design invariants:
- `cinder_metal_buf_destroy()` checks an atomic `active_users` counter (`cinder_metal_buf_retain_user`/`release_user`, incremented by `cinder_metal_ring` while attached). If `active_users > 0`, it returns `-EBUSY` without releasing `MTLBuffer` or freeing the backing GTT memory.
- When `active_users == 0`, `cinder_metal_buf_destroy()` runs inside an explicit `@autoreleasepool { [mtl_buf release]; mtl_buf = nil; }` block **strictly before** calling `backing_free(backing_ctx, cpu_ptr, size)`. This guarantees the XNU/Metal driver unpins its GPU page-table mapping before `hipHostFree` / `hsa_amd_memory_pool_free` unmaps the DART slab.
- If `cinder_metal_buf_wrap()` fails, it **does not** invoke `backing_free()` and does not take ownership of `cpu_ptr`.

### 3.2 Cross-GPU Handoff Ring (`src/cinder_metal_ring.h/.c`)

Pure C11, zero Metal/HIP/HSA link dependencies — compiles standalone into `build/test_cinder_metal_ring`, `make test-asan` (ASan/UBSan), and TSan without linking `Metal.framework`. Buffer retain/release/sync integration is injected through an optional `struct cinder_metal_ring_ops` vtable (following the same dependency-inversion pattern as `cinder_slab_pool.h`), with a convenience constructor `cinder_metal_ring_create_for_buf()` exposed by `libcinder_metal.dylib`:

```c
#define CINDER_METAL_RING_MAX_SLOTS 16u

enum cinder_metal_dir {
    CINDER_METAL_DIR_METAL_TO_R9700 = 1,
    CINDER_METAL_DIR_R9700_TO_METAL = 2,
};

enum cinder_metal_slot_state {
    CINDER_METAL_SLOT_FREE              = 0,
    CINDER_METAL_SLOT_PRODUCER_WRITING  = 1,
    CINDER_METAL_SLOT_READY             = 2,
    CINDER_METAL_SLOT_CONSUMER_READING  = 3,
};

struct cinder_metal_ring_ops {
    int  (*retain)(void *ctx);
    void (*release)(void *ctx);
    int  (*sync)(void *ctx, uint32_t direction, size_t offset, size_t bytes);
};

struct cinder_metal_ring_slot {
    uint32_t slot_index;
    size_t   byte_offset;    /* 16 KiB-aligned offset inside backing arena */
    size_t   capacity;       /* slot stride in bytes */
    size_t   payload_bytes;  /* valid bytes published by producer */
    uint64_t seq;            /* monotonic publish sequence number */
    uint64_t tag;            /* caller-defined metadata (layer_id, step, token_pos, etc.) */
    uint32_t direction;      /* enum cinder_metal_dir */
};
```

Ring behavior:
- Initialized via `cinder_metal_ring_create(slot_count, slot_stride, arena_size, ops, ops_ctx, &ring)` with `slot_count` in `1..16` and `slot_stride` a non-zero multiple of `16 KiB` (`slot_count * slot_stride <= arena_size`, overflow-checked). When `ops` is non-`NULL`, `ops->retain(ops_ctx)` is called on create and `ops->release(ops_ctx)` on destroy (`cinder_metal_ring_create_for_buf()` in `cinder_metal.mm` wires these to `cinder_metal_buf_retain_user`, `release_user`, and `sync_to_r9700`/`sync_to_metal`).
- State transitions:
  1. `cinder_metal_ring_acquire_write(ring, timeout_ns, &slot)`: claims the next `FREE` slot in FIFO order → `PRODUCER_WRITING`.
  2. `cinder_metal_ring_publish(ring, slot_index, payload_bytes, direction, tag)`: validates `slot_index` is `PRODUCER_WRITING` and `payload_bytes <= capacity`, invokes `ops->sync(ops_ctx, direction, byte_offset, payload_bytes)` if provided (barrier-only for zero-copy; explicit copy for staged mode), executes ARM64 `dmb oshst`, transitions to `READY` (`memory_order_release`), and wakes consumer condvar/waiter.
  3. `cinder_metal_ring_acquire_read(ring, timeout_ns, &slot)`: waits for the next FIFO `READY` slot, transitions to `CONSUMER_READING` (`memory_order_acquire`), executes ARM64 `dmb oshld`, and returns populated `slot`.
  4. `cinder_metal_ring_release_read(ring, slot_index)`: validates `CONSUMER_READING`, transitions to `FREE` (`memory_order_release`), and wakes producer waiter.
- `cinder_metal_ring_destroy()` returns `-EBUSY` if any slot is still in `PRODUCER_WRITING`, `READY`, or `CONSUMER_READING` (unless the caller explicitly drains or calls `cinder_metal_ring_reset()` after both GPUs are idle).

### 3.3 Header-Only Runtime Adapters

- **`src/cinder_metal_hip.h`** (header-only `static inline`, zero compile-time ROCm header dependency — accepts function pointers matching `hipHostMalloc`, `hipHostGetDevicePointer`, `hipHostFree` so callers using either `dlopen` or `<hip/hip_runtime_api.h>` can use it cleanly):
  - Rounds requested size up to `16 KiB`, calls `hipHostMalloc(&cpu_ptr, aligned, /*hipHostMallocMapped=*/0x2)`, queries `hipHostGetDevicePointer(&gpuva, cpu_ptr, 0)`, calls `cinder_metal_buf_wrap()` with a `backing_free` callback invoking `hipHostFree(cpu_ptr)`.
  - If `hipHostGetDevicePointer` or `cinder_metal_buf_wrap` fails, immediately calls `hipHostFree(cpu_ptr)` so 0 bytes of DART leak.
- **`src/cinder_metal_hsa.h`** (header-only `static inline`, includes `<hsa/hsa.h>` + `<hsa/hsa_ext_amd.h>`):
  - Rounds requested size up to `16 KiB`, calls `hsa_amd_memory_pool_allocate(host_pool, aligned, 0, &cpu_ptr)` (on Cinder Path 2, fine-grained host pool allocations already satisfy `CPU VA == GPU VA`), wraps via `cinder_metal_buf_wrap()` with `backing_free` invoking `hsa_amd_memory_pool_free(cpu_ptr)`.
  - On wrap failure, immediately frees via `hsa_amd_memory_pool_free(cpu_ptr)`.

---

## 4. Coherence, Synchronization & Concurrency Invariants

1. **Metal → R9700:**
   - Metal command buffer completes (`waitUntilCompleted` or `MTLSharedEvent` signaled) → Apple Silicon Metal flushes GPU L2/SLC writes to coherent unified memory.
   - `cinder_metal_ring_publish()` executes ARM64 `dmb oshst` (and `memcpy` only if `is_zero_copy == false`).
   - R9700 consumer reads `r9700_gpuva + slot.byte_offset` via HIP kernel, HSA AQL kernel, or R9700 SDMA. Because `amdgpu` maps KFD GTT pages coherent/uncached across Apple's coherent DART, R9700 observes the exact Metal-written bytes with zero CPU copy.
2. **R9700 → Metal:**
   - R9700 kernel/SDMA completes (`hipEventSynchronize`/`hipStreamSynchronize` on a `hipStreamNonBlocking` stream, or HSA signal completion) → R9700 GL2 flushes system-scope writes across TB5 PCIe into unified memory before completion signaling.
   - `cinder_metal_ring_publish()` executes ARM64 `dmb osh` (and `memcpy` only if `is_zero_copy == false`).
   - Metal consumer encodes a command buffer reading `mtl_buffer` at `slot.byte_offset` → M5 Ultra GPU reads the R9700-written lines directly from unified memory.
3. **HIP 7 Async-Only Rule (`libhrx`):**
   - `libhrx`'s synchronous `hipMemcpy` calls `iree_hal_streaming_context_synchronize()` across all streams. All Stage 2a HIP ring pipelines must use `hipStreamNonBlocking` (`flags = 1`), async transfers (`hipMemcpyHtoDAsync`/`hipMemcpyDtoHAsync`), `hipModuleLaunchKernel`, and `hipEventRecord`/`hipEventSynchronize` so Metal and R9700 work genuinely overlaps.
4. **DART Slab Budget Discipline:**
   - `cinderd` defaults to `8..16 × 64 MiB` (`512..1024 MiB` DART ceiling), and `libamdhip64` / `libamdf` consumes `~167 MiB` of DART slabs on initialization. Pre-allocating one `16–32 MiB` shared arena at startup fits cleanly inside a single `64 MiB` slab with >`300 MiB` headroom remaining and zero per-token allocation churn.

---

## 5. Verification Gates & Test Plan

### Gate 0 — Empirical Hardware Validation (First Live Run)
Executed live on M5 Ultra + R9700 (`cinderd`, SIP ON) immediately after implementing `cinder_metal.mm`:
1. Confirm `cinder_metal_buf_wrap()` returns `is_zero_copy == true` on a `16 KiB`-aligned `MAP_SHARED` `shm_fd` GTT buffer from **both** `hipHostMalloc(..., hipHostMallocMapped)` and `hsa_amd_memory_pool_allocate(host_pool, ...)`.
2. Confirm physical zero-copy end-to-end: M5 Ultra Metal compute shader writes `in[i] = i ^ 0x5A5A0000` into `mtl_buffer` → R9700 `gfx1201` shader reads `r9700_gpuva` directly (zero `memcpy`, zero `hipMemcpy`), computes `out[i] = in[i] * 3 + 7` in-place → M5 Ultra Metal compute shader reads `mtl_buffer` directly and verifies 100% bit-exact output.
3. Confirm a deliberately stitched 2-`vm_map_entry` mapping (`MAP_FIXED` across two `shm_open` segments) is rejected with `-EXDEV` under `CINDER_METAL_FLAG_ZERO_COPY_ONLY`.

### Offline Suites (Any Apple Silicon Mac, No eGPU Required)
- **`tests/test_cinder_metal_ring.c`** (`make test-metal-ring` + `make test-asan` + TSan):
  - Single-slot (`N = 1`) ping-pong and multi-slot (`N = 2, 4, 8, 16`) FIFO streaming.
  - Bounds/alignment/overflow rejection (`-EINVAL`), empty/full (`-EAGAIN`), timeout (`-ETIMEDOUT`), active-slot destroy guard (`-EBUSY`).
  - 2-thread producer/consumer `100,000`-iteration stress test under ASan/UBSan and TSan.
- **`tests/test_cinder_metal_offline.c`** (`make test-metal-offline`):
  - Uses `shm_open` + `mmap(MAP_SHARED)` to mirror `cinderd` DART slabs.
  - Verifies `cinder_metal_ctx_create()`, zero-copy `cinder_metal_buf_wrap()` (`is_zero_copy == true`), `-EINVAL` on unaligned pointer/size, `-EXDEV` on 2-VMA stitched range, `CINDER_METAL_FLAG_ALLOW_STAGED` / `FORCE_STAGED` fallback, Metal compute shader write → CPU read zero-copy verify, `-EBUSY` destroy while ring holds buffer, and strict teardown ordering (`backing_free` fires only after `MTLBuffer` release).

### Live Dual-GPU Verification & Benchmarks (`src/test_cinder_metal_dual.c` → `build/test_cinder_metal_dual`)
Executed live on M5 Ultra + R9700 over `cinderd` (SIP ON), supporting `--hip` (via `dlopen` `libamdhip64.dylib` + `scripts/cinder-hipcc.sh`) and `--hsa` (via `libhsa-runtime64.dylib`):
1. **Bit-exact cross-GPU sweep:** `Metal → R9700 → Metal` across `16 KiB`, `256 KiB`, `4 MiB`, and `16 MiB` zero-copy arenas.
2. **Stage 2b Proxy A (Drafter/Target Ping-Pong Latency):** 500-iteration round-trip latency (µs: min/median/p95) on `16 KiB` and `64 KiB` packets, comparing zero-copy vs `CINDER_METAL_FLAG_FORCE_STAGED`.
3. **Stage 2b Proxy B (Layer/MoE Split Overlapped Streaming):** 2-slot and 4-slot `cinder_metal_ring` streaming `1 MiB`, `4 MiB`, and `16 MiB` tiles with overlapped M5 Ultra Metal + R9700 compute, reporting sustained bidirectional `GB/s` and overlap speedup vs serialized execution.
4. **Zero-Leak Gate:** `cinder-stat` before and after confirms `delta = 0.0 MiB` DART usage and `0` leaked allocations.

---

## 6. Build & Documentation Integration

- **`Makefile`:** Add `metal` (`build/metal/libcinder_metal.dylib`), `test-metal-ring`, `test-metal-offline`, `test-metal-dual` (`build/test_cinder_metal_dual`), and wire `test_cinder_metal_ring` into `make test-asan` (plus a `test-tsan` check).
- **Documentation:** Update `README.md`, `CONTEXT.md`, and `docs/DESIGN.md` with the shipped Stage 2a `libcinder_metal` API, invariants, and live M5 Ultra + R9700 benchmark numbers.
