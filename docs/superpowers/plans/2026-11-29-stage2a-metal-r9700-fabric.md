# Stage 2a Zero-Copy Metal ↔ R9700 Fabric Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify `libcinder_metal` (`build/metal/libcinder_metal.dylib`), `cinder_metal_ring`, and thin HIP 7 / HSA zero-copy adapters enabling true zero-copy shared memory and pipelined handoff between Apple Silicon Metal and AMD R9700 (`gfx1201`) over `cinderd` with SIP enabled.

**Architecture:** `cinder_metal_ring` (`src/cinder_metal_ring.h/.c`) is a dependency-free C11 N-slot FIFO handoff ring with injected `struct cinder_metal_ring_ops` and ARM64 outer-shareable coherence barriers (`dmb oshst` / `dmb oshld`). `libcinder_metal.dylib` (`src/cinder_metal.h` + `src/cinder_metal.mm`) links only `Metal` and `Foundation`, wrapping `16 KiB`-aligned `MAP_SHARED` Cinder GTT buffers into `MTLBuffer` (`newBufferWithBytesNoCopy:MTLResourceStorageModeShared`) with strict `@autoreleasepool` release-before-free teardown and optional staged fallback for A/B benchmarking. Optional header-only adapters (`src/cinder_metal_hip.h`, `src/cinder_metal_hsa.h`) connect HIP 7 and HSA allocations cleanly without coupling `libcinder_metal.dylib` to either runtime.

**Tech Stack:** C11 (`clang -std=gnu11 -Wall -Wextra -Werror`), Objective-C++ (`clang++ -ObjC++ -fobjc-arc` or manual retain/release with `-framework Metal -framework Foundation`), ARM64 (`__aarch64__`), Homebrew LLVM/LLD (`scripts/cinder-hipcc.sh`), `libamdhip64.dylib` (HIP 7), `libhsa-runtime64.dylib` (HSA), ASan/UBSan/TSan.

## Global Constraints

- **SIP stays enabled**; never modify, re-sign, or fork stock Apple-signed `TinyGPU.app`.
- **Keep `third_party/mac_linuxgpu` unmodified**; do not change `cinder_wire` v2 opcodes or `cinderd` protocol.
- **Zero runtime coupling:** `build/metal/libcinder_metal.dylib` MUST link ONLY `-framework Metal -framework Foundation` (no `libamdhip64`, `libhsa-runtime64`, or `libmlg_drm` link deps).
- **16 KiB alignment invariant:** `CINDER_METAL_PAGE_SIZE = 16384u`; every wrapped `cpu_ptr` and `size` (and ring `slot_stride`) must be non-zero and `16 KiB`-aligned.
- **Single-VMA zero-copy discipline:** Default wrap mode (`CINDER_METAL_FLAG_ZERO_COPY_ONLY = 0u`) MUST return `-EXDEV` if `newBufferWithBytesNoCopy:` returns `nil` (never silently degrade).
- **Strict reverse teardown:** `cinder_metal_buf_destroy()` MUST refuse with `-EBUSY` while `active_users > 0`, release `MTLBuffer` inside an explicit `@autoreleasepool` BEFORE invoking `backing_free()`, and never invoke `backing_free()` if `cinder_metal_buf_wrap()` fails.
- **HIP async-only rule:** All live HIP ring benchmarks use `hipStreamNonBlocking` (`flags = 1`) + async copies/launches + `hipEvent` waits (avoiding `libhrx`'s full-context synchronous `hipMemcpy`).
- **Compiler warnings as errors:** All new C/ObjC++ targets compile cleanly with `-Wall -Wextra -Werror`.
- **Hygiene:** Never commit personal paths or machine hostnames into source, docs, or commits.

---

## File Map

| File | Responsibility |
| --- | --- |
| `src/cinder_metal_ring.h` | Pure-C11 cross-GPU N-slot FIFO ring public API + `struct cinder_metal_ring_ops` |
| `src/cinder_metal_ring.c` | Pure-C11 ring FSM, ARM64 `dmb oshst`/`dmb oshld` barriers, timed condvar waits (0 Metal/HIP/HSA deps) |
| `tests/test_cinder_metal_ring.c` | Offline C11 unit + 2-thread 100k-handoff stress tests (ASan/UBSan + TSan) |
| `src/cinder_metal.h` | Pure-C11 public ABI for `libcinder_metal.dylib` (ctx, zero-copy `MTLBuffer` wrap, staged sync, MSL compute helpers, `cinder_metal_ring_create_for_buf`) |
| `src/cinder_metal.mm` | ObjC++ Metal implementation (`newBufferWithBytesNoCopy:`, explicit `@autoreleasepool` release-before-free, MSL pipeline + 1D dispatch) |
| `tests/test_cinder_metal_offline.c` | Offline Apple Silicon Metal tests over `shm_open` + `MAP_SHARED` (zero-copy, `-EXDEV` 2-VMA check, staged fallback, shader write, `-EBUSY`, teardown order) |
| `src/cinder_metal_hip.h` | Header-only HIP 7 adapter (`hipHostMallocMapped` → wrap → safe `hipHostFree`) |
| `src/cinder_metal_hsa.h` | Header-only HSA adapter (`hsa_amd_memory_pool_allocate` → wrap → safe `hsa_amd_memory_pool_free`) |
| `tests/test_cinder_metal_adapters.c` | Offline unit test exercising both header-only adapters against `shm_open`-backed mocks |
| `src/test_cinder_metal_dual.c` | Live M5 Ultra + R9700 Gate 0 proof, bit-exact sweep (`16 KiB..16 MiB`), Proxy A ping-pong latency, Proxy B overlapped ring streaming (`--hip` / `--hsa` / `--staged`) |
| `Makefile` | Build & test targets: `metal`, `test-metal-ring`, `test-metal-offline`, `test-metal-adapters`, `test-metal-dual`, plus `test-asan` wiring |
| `README.md`, `CONTEXT.md`, `docs/DESIGN.md` | Document shipped Stage 2a API, invariants, and measured live M5 Ultra + R9700 numbers |

---

### Task 1: Pure-C11 Cross-GPU Handoff Ring (`cinder_metal_ring`)

**Files:**
- Create: `src/cinder_metal_ring.h`
- Create: `src/cinder_metal_ring.c`
- Create: `tests/test_cinder_metal_ring.c`
- Modify: `Makefile`

**Interfaces:**
- Consumes: Standard C11 + `<pthread.h>` + `<stdatomic.h>` only (zero Metal/HIP/HSA symbols).
- Produces:
  - `#define CINDER_METAL_PAGE_SIZE 16384u`
  - `#define CINDER_METAL_RING_MAX_SLOTS 16u`
  - `enum cinder_metal_dir { CINDER_METAL_DIR_METAL_TO_R9700 = 1, CINDER_METAL_DIR_R9700_TO_METAL = 2 }`
  - `enum cinder_metal_slot_state { CINDER_METAL_SLOT_FREE = 0, CINDER_METAL_SLOT_PRODUCER_WRITING = 1, CINDER_METAL_SLOT_READY = 2, CINDER_METAL_SLOT_CONSUMER_READING = 3 }`
  - `struct cinder_metal_ring_ops { int (*retain)(void *ctx); void (*release)(void *ctx); int (*sync)(void *ctx, uint32_t direction, size_t offset, size_t bytes); }`
  - `struct cinder_metal_ring_slot { uint32_t slot_index; size_t byte_offset; size_t capacity; size_t payload_bytes; uint64_t seq; uint64_t tag; uint32_t direction; }`
  - `int cinder_metal_ring_create(uint32_t slot_count, size_t slot_stride, size_t arena_size, const struct cinder_metal_ring_ops *ops, void *ops_ctx, cinder_metal_ring_t **out_ring);`
  - `int cinder_metal_ring_destroy(cinder_metal_ring_t *ring);`
  - `int cinder_metal_ring_reset(cinder_metal_ring_t *ring);`
  - `int cinder_metal_ring_acquire_write(cinder_metal_ring_t *ring, uint64_t timeout_ns, struct cinder_metal_ring_slot *out_slot);`
  - `int cinder_metal_ring_publish(cinder_metal_ring_t *ring, uint32_t slot_index, size_t payload_bytes, uint32_t direction, uint64_t tag);`
  - `int cinder_metal_ring_acquire_read(cinder_metal_ring_t *ring, uint64_t timeout_ns, struct cinder_metal_ring_slot *out_slot);`
  - `int cinder_metal_ring_release_read(cinder_metal_ring_t *ring, uint32_t slot_index);`
  - `void cinder_metal_barrier_publish(void);` / `void cinder_metal_barrier_acquire(void);`

- [ ] **Step 1: Write `src/cinder_metal_ring.h` and failing `tests/test_cinder_metal_ring.c`**

Create `src/cinder_metal_ring.h` with the exact public structs and prototypes above, plus `tests/test_cinder_metal_ring.c` covering 7 suites:
1. `validation_and_overflow`: rejects `slot_count == 0`, `slot_count > 16`, unaligned `slot_stride`, `slot_stride == 0`, `slot_count * slot_stride > arena_size`, and `SIZE_MAX` multiplication overflow with `-EINVAL`.
2. `single_slot_ping_pong`: `N = 1`, verifies `acquire_write` → second `acquire_write(timeout=0)` returns `-EAGAIN` → `publish` (with mock `ops->sync` verifying `direction`, `offset`, `bytes`) → `acquire_read` (verifies `seq`, `tag`, `payload_bytes`, `byte_offset`) → `release_read` → next `acquire_write` succeeds with `seq` incrementing monotonically.
3. `multi_slot_fifo_and_bounds`: `N = 4`, fills all 4 slots, verifies 5th `acquire_write(timeout=0)` returns `-EAGAIN`, rejects `payload_bytes > capacity` with `-EINVAL`, rejects invalid `direction` (`0` / `99`) with `-EINVAL`, rejects out-of-state `publish`/`release_read` with `-EINVAL`, drains all 4 in strict FIFO `seq = 1..4` order, verifies 5th `acquire_read(timeout=0)` returns `-EAGAIN`.
4. `timeout_behavior`: verifies `acquire_read(5_000_000ns)` on empty ring and `acquire_write(5_000_000ns)` on full ring both return `-ETIMEDOUT` in `>= 4 ms`.
5. `destroy_busy_and_reset`: verifies `cinder_metal_ring_destroy()` returns `-EBUSY` while any slot is in `PRODUCER_WRITING`, `READY`, or `CONSUMER_READING` (and does NOT call `ops->release`!), then verifies `cinder_metal_ring_reset()` + `destroy()` succeeds and calls `ops->release` exactly once. Also verifies `ops->retain` failure rolls back cleanly without leaking.
6. `sync_failure_keeps_writer_ownership`: when `ops->sync` returns `-EIO`, `publish` returns `-EIO` and leaves the slot in `PRODUCER_WRITING` so the caller can retry or reset without corrupting ring state.
7. `two_thread_stress_100k`: 2 POSIX threads (producer + consumer) over a 4-slot ring backed by a `4 * 16 KiB` host buffer, writing `uint64_t` payload digests per slot across `100,000` handoffs (`timeout_ns = 5s`), asserting every received slot matches `seq`, `tag`, and payload verbatim.

- [ ] **Step 2: Wire `test-metal-ring` in `Makefile` and verify test fails to link before implementation**

Add `build/cinder_metal_ring.o`, `build/test_cinder_metal_ring`, `test-metal-ring`, and ASan entry in `test-asan` to `Makefile`. Run:
```bash
make test-metal-ring
```
Expected: FAIL because `src/cinder_metal_ring.c` does not exist yet.

- [ ] **Step 3: Implement `src/cinder_metal_ring.c`**

Implement `src/cinder_metal_ring.c` with:
- ARM64 outer-shareable barriers:
  ```c
  void cinder_metal_barrier_publish(void) {
  #if defined(__aarch64__)
      __asm__ volatile("dmb oshst" ::: "memory");
  #else
      atomic_thread_fence(memory_order_release);
  #endif
  }
  void cinder_metal_barrier_acquire(void) {
  #if defined(__aarch64__)
      __asm__ volatile("dmb oshld" ::: "memory");
  #else
      atomic_thread_fence(memory_order_acquire);
  #endif
  }
  ```
- Mutex + `pthread_cond_t` (`not_full`, `not_empty`) protecting the `head`/`tail` FIFO indices and per-slot state array (`CINDER_METAL_RING_MAX_SLOTS`), calling `ops->sync` **outside** the mutex so staged copies never block the peer thread's `acquire`/`release`, and using `CLOCK_REALTIME` `pthread_cond_timedwait` (since macOS `pthread_cond_timedwait` uses `CLOCK_REALTIME`, with `timeout_ns == 0` returning `-EAGAIN` immediately and `timeout_ns == UINT64_MAX` waiting indefinitely).
- Exact overflow check `slot_stride > arena_size / slot_count` and alignment check `(slot_stride & (CINDER_METAL_PAGE_SIZE - 1u)) != 0`.

- [ ] **Step 4: Run offline, ASan/UBSan, and TSan verification**

```bash
make test-metal-ring test-asan
cc -std=gnu11 -Wall -Wextra -Werror -O2 -g -Isrc -fsanitize=thread \
  tests/test_cinder_metal_ring.c src/cinder_metal_ring.c -lpthread \
  -o build/test_cinder_metal_ring_tsan && ./build/test_cinder_metal_ring_tsan
```
Expected: ALL 7 suites PASS cleanly under plain, ASan/UBSan, and TSan with 0 warnings/errors.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/cinder_metal_ring.h src/cinder_metal_ring.c tests/test_cinder_metal_ring.c Makefile
git commit -m "Add pure-C11 cross-GPU handoff ring with ARM64 barriers (Stage 2a)"
```

---

### Task 2: Zero-Copy Metal Buffer Wrapper & Compute Helpers (`libcinder_metal.dylib`)

**Files:**
- Create: `src/cinder_metal.h`
- Create: `src/cinder_metal.mm`
- Create: `tests/test_cinder_metal_offline.c`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `src/cinder_metal_ring.h`, `<Metal/Metal.h>`, `<Foundation/Foundation.h>`.
- Produces:
  - `build/metal/libcinder_metal.dylib` (`-install_name @rpath/libcinder_metal.dylib`, linking ONLY `-framework Metal -framework Foundation`)
  - All functions declared in `src/cinder_metal.h` (Section 3.1 of spec), plus:
    `int cinder_metal_ring_create_for_buf(cinder_metal_buf_t *buf, uint32_t slot_count, size_t slot_stride, cinder_metal_ring_t **out_ring);`

- [ ] **Step 1: Write `src/cinder_metal.h` and failing `tests/test_cinder_metal_offline.c`**

Create `src/cinder_metal.h` with the complete C11 ABI from Section 3.1 of the spec plus `cinder_metal_ring_create_for_buf()`.
Create `tests/test_cinder_metal_offline.c` (pure C11 linking `-Lbuild/metal -lcinder_metal`) covering 7 offline Metal suites (using `shm_open` + `ftruncate` + `mmap(MAP_SHARED)` to mirror `cinderd`'s DART slabs):
1. `ctx_and_device_info`: creates context, checks `name[0] != '\0'`, `has_unified_memory == 1` on Apple Silicon, `max_buffer_length > 0`, `mtl_device != NULL`, `mtl_queue != NULL`.
2. `wrap_validation_rejects_bad_args`: verifies `-EINVAL` on `NULL` ptr, misaligned ptr (`ptr + 4096`), `size == 0`, non-page-multiple size (`16384 + 4096`), and confirms `backing_free` is NEVER called on wrap failure.
3. `zero_copy_shm_fd_and_metal_shader`: allocates `64 KiB` `shm_open` + `mmap(MAP_SHARED)`, wraps with `CINDER_METAL_FLAG_ZERO_COPY_ONLY`, asserts `is_zero_copy == true` and `mtl_buffer != NULL`. Compiles a 6-line MSL kernel (`buf[id] = buf[id] * 3u + bias`), fills input via `cpu_ptr`, dispatches via `cinder_metal_dispatch_1d(..., wait_completed=true)`, calls `cinder_metal_buf_sync_to_r9700()`, and asserts all `16,384` `uint32_t` elements read directly from `cpu_ptr` match `i * 3u + 7u` with zero CPU copy. Also tests non-zero `byte_offset = 16384` slicing!
4. `multi_vma_rejected_and_staged_fallback`: reserves `64 KiB` `PROT_NONE`, stitches two `32 KiB` distinct `shm_open` fds via `MAP_SHARED | MAP_FIXED` (creating 2 XNU `vm_map_entry` objects), verifies `CINDER_METAL_FLAG_ZERO_COPY_ONLY` returns `-EXDEV` (and `backing_free` not called), then verifies `CINDER_METAL_FLAG_ALLOW_STAGED` succeeds with `is_zero_copy == false`, and Metal shader + `sync_to_metal` / `sync_to_r9700` produces exact results.
5. `force_staged_baseline`: wraps a single-VMA `shm_fd` with `CINDER_METAL_FLAG_FORCE_STAGED`, verifies `is_zero_copy == false` and round-trip `sync_to_metal` → Metal shader → `sync_to_r9700` is exact.
6. `ring_attach_and_busy_guard`: creates a 4-slot ring via `cinder_metal_ring_create_for_buf()`, asserts `cinder_metal_buf_destroy()` returns `-EBUSY` while ring is alive, runs a full `acquire_write → Metal dispatch → publish → acquire_read → verify → release_read` cycle, destroys ring, then destroys buffer cleanly.
7. `strict_teardown_order`: wraps a `shm_fd` mapping with a `backing_free` callback that immediately `munmap()`s the memory; verifies `cinder_metal_buf_destroy()` runs cleanly with no crash/fault (proving `MTLBuffer` was released before `munmap`).

- [ ] **Step 2: Wire `metal` and `test-metal-offline` in `Makefile` and verify link failure before implementation**

Add `build/metal/libcinder_metal.dylib`, `metal`, and `test-metal-offline` targets to `Makefile` (compiling `src/cinder_metal_ring.c` into `build/metal/cinder_metal_ring.o` and `src/cinder_metal.mm` with `-ObjC++ -std=c++20 -Wall -Wextra -Werror -fPIC -O2 -g -Isrc` — using manual retain/release `-fno-objc-arc` so `@autoreleasepool` + explicit `[obj release]` is 100% deterministic with zero hidden ARC retains!). Run:
```bash
make test-metal-offline
```
Expected: FAIL because `src/cinder_metal.mm` does not exist yet.

- [ ] **Step 3: Implement `src/cinder_metal.mm`**

Implement `src/cinder_metal.mm` with:
- `MTLCreateSystemDefaultDevice()`, `[device newCommandQueue]`, device capabilities (`hasUnifiedMemory`, `recommendedMaxWorkingSetSize`, `maxBufferLength`, `supportsFamily:MTLGPUFamilyMetal4` guarded via `respondsToSelector:` / `@available(macOS 26, *)` so it builds cleanly across SDKs).
- `cinder_metal_buf_wrap()`: validates `16 KiB` alignment & size, wraps with `[device newBufferWithBytesNoCopy:cpu_ptr length:size options:MTLResourceStorageModeShared deallocator:nil]` inside `@autoreleasepool`. Handles `CINDER_METAL_FLAG_ZERO_COPY_ONLY` (`-EXDEV` on `nil`), `ALLOW_STAGED`, and `FORCE_STAGED` (`[device newBufferWithLength:size options:MTLResourceStorageModeShared]`).
- `cinder_metal_buf_destroy()`: checks `atomic_load(&buf->active_users) > 0` → returns `-EBUSY`; otherwise releases `buf->mtl_buffer` inside `@autoreleasepool { [buf->mtl_buffer release]; buf->mtl_buffer = nil; }`, then calls `buf->backing_free(buf->backing_ctx, buf->cpu_ptr, buf->size)`, then `free(buf)`.
- `cinder_metal_buf_sync_to_r9700()` / `sync_to_metal()`: overflow-checked bounds check (`offset <= size && bytes <= size - offset`); if `is_zero_copy` executes `cinder_metal_barrier_publish()` / `cinder_metal_barrier_acquire()` only; if staged copies between `cpu_ptr + offset` and `[mtl_buffer contents] + offset` + barrier.
- `cinder_metal_pipeline_compile_msl()`, `cinder_metal_pipeline_destroy()`, `cinder_metal_dispatch_1d()` (passing `mtl_buffer` at `offset:byte_offset` buffer index 0 and optional `const_bytes` via `setBytes:length:atIndex:1`, committing command buffer, and optionally calling `[cb waitUntilCompleted]` and checking `[cb status] == MTLCommandBufferStatusCompleted`).
- `cinder_metal_ring_create_for_buf()`: binds static `cinder_metal_ring_ops` calling `cinder_metal_buf_retain_user`, `cinder_metal_buf_release_user`, and `sync_to_r9700` / `sync_to_metal` based on `direction`.

- [ ] **Step 4: Run `make metal test-metal-offline` and verify `otool -L` linkage constraint**

```bash
make metal test-metal-offline
otool -L build/metal/libcinder_metal.dylib
```
Expected: ALL 7 offline Metal suites PASS, and `otool -L` shows ONLY `Metal.framework`, `Foundation.framework`, `libobjc`, `libSystem`, and `libc++` (zero `libamdhip64`, `libhsa-runtime64`, or `libmlg_drm`).

- [ ] **Step 5: Commit Task 2**

```bash
git add src/cinder_metal.h src/cinder_metal.mm tests/test_cinder_metal_offline.c Makefile
git commit -m "Implement libcinder_metal zero-copy MTLBuffer wrapper and MSL helpers"
```

---

### Task 3: Header-Only HIP 7 & HSA Zero-Copy Adapters (`cinder_metal_hip.h`, `cinder_metal_hsa.h`)

**Files:**
- Create: `src/cinder_metal_hip.h`
- Create: `src/cinder_metal_hsa.h`
- Create: `tests/test_cinder_metal_adapters.c`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `src/cinder_metal.h` (and `<hsa/hsa.h>` + `<hsa/hsa_ext_amd.h>` for `cinder_metal_hsa.h`).
- Produces:
  - `struct cinder_metal_hip_fns { int (*host_malloc)(void **ptr, size_t size, unsigned int flags); int (*host_get_device_pointer)(void **dev_ptr, void *host_ptr, unsigned int flags); int (*host_free)(void *ptr); };`
  - `static inline int cinder_metal_hip_alloc(cinder_metal_ctx_t *ctx, const struct cinder_metal_hip_fns *fns, size_t size, uint32_t metal_flags, cinder_metal_buf_t **out_buf);`
  - `struct cinder_metal_hsa_fns { int (*pool_allocate)(uint64_t pool_handle, size_t size, uint32_t flags, void **ptr); int (*pool_free)(void *ptr); };` (plus `cinder_metal_hsa_alloc()` inline helper usable directly with `hsa_amd_memory_pool_t` when `HSA_EXT_AMD_H` is included!).

- [ ] **Step 1: Write `tests/test_cinder_metal_adapters.c` (failing before headers exist)**

Write offline tests using `shm_open` + `mmap(MAP_SHARED)` mock implementations of `cinder_metal_hip_fns` and `cinder_metal_hsa_fns`:
1. `hip_adapter_rounds_up_wraps_and_frees`: requests `20,000` bytes (not `16 KiB`-aligned), asserts adapter rounds up to `32,768`, calls `host_malloc(..., /*hipHostMallocMapped=*/0x2)`, queries `host_get_device_pointer`, wraps zero-copy (`is_zero_copy == true`), verifies `r9700_gpuva` matches device pointer, and on `cinder_metal_buf_destroy()` invokes `host_free` exactly once after Metal release.
2. `hip_adapter_zero_leak_on_wrap_failure`: mock `host_malloc` returns a misaligned pointer (`ptr + 4096`); asserts `cinder_metal_hip_alloc()` returns `-EINVAL` AND immediately calls `host_free` (`alloc_count == free_count`).
3. `hsa_adapter_rounds_up_wraps_and_frees`: requests `17,000` bytes, asserts rounding to `32,768`, `r9700_gpuva == (uint64_t)(uintptr_t)cpu_ptr`, `is_zero_copy == true`, and exact single `pool_free` on destroy.
4. `hsa_adapter_zero_leak_on_wrap_failure`: mock `pool_allocate` returns a 2-VMA stitched pointer; asserts `cinder_metal_hsa_alloc()` returns `-EXDEV` AND immediately calls `pool_free` (`alloc_count == free_count`).

- [ ] **Step 2: Wire `test-metal-adapters` in `Makefile` and verify compile failure**

Run: `make test-metal-adapters` → Expected: FAIL (headers not created yet).

- [ ] **Step 3: Implement `src/cinder_metal_hip.h` and `src/cinder_metal_hsa.h`**

Write clean, zero-warning (`-Wall -Wextra -Werror`) header-only `static inline` adapters with checked `16 KiB` round-up (rejecting `size == 0` or `size > SIZE_MAX - 16383` with `-EINVAL`), small heap-allocated teardown closure holding the `free` function pointer (freed inside `backing_free` callback), and immediate rollback on any error.

- [ ] **Step 4: Run `make test-metal-adapters` and ASan/UBSan check**

```bash
make test-metal-adapters
```
Expected: ALL 4 adapter suites PASS with `0` leaks.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/cinder_metal_hip.h src/cinder_metal_hsa.h tests/test_cinder_metal_adapters.c Makefile
git commit -m "Add header-only HIP 7 and HSA zero-copy Metal adapters"
```

---

### Task 4: Live M5 Ultra + R9700 Gate 0 Proof, Dual-GPU Test & Benchmarks (`test_cinder_metal_dual`)

**Files:**
- Create: `src/test_cinder_metal_dual.c`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `src/cinder_metal.h`, `src/cinder_metal_ring.h`, `src/cinder_metal_hip.h`, `src/cinder_metal_hsa.h`, `build/metal/libcinder_metal.dylib`, `build/hip/libamdhip64.dylib` (via `dlopen`), `build/hsa/libhsa-runtime64.dylib` (via `dlopen`), `scripts/cinder-hipcc.sh`.
- Produces: `build/test_cinder_metal_dual` (`make test-metal-dual`).

- [ ] **Step 1: Implement `src/test_cinder_metal_dual.c` and wire `test-metal-dual` in `Makefile`**

Implement `src/test_cinder_metal_dual.c` with CLI flags `--hip` (default), `--hsa`, `--staged` (enables `CINDER_METAL_FLAG_FORCE_STAGED` A/B comparison), `--iters N` (default `500`), `--lib PATH`, `--hipcc PATH`, `--arch gfx1201`:
1. **Pre-init HSACO compile (`--hip`):** Compiles a tiny `gfx1201` transform kernel (`out[i] = in[i] * 3u + bias`) via `scripts/cinder-hipcc.sh` **before** `dlopen`/`hipInit` (never `fork()` in a multithreaded HIP process).
2. **Gate 0 + Bit-Exact Zero-Copy Sweep (`16 KiB`, `256 KiB`, `4 MiB`, `16 MiB`):**
   - Allocates zero-copy shared arena via `cinder_metal_hip_alloc()` (or `cinder_metal_hsa_alloc()` under `--hsa` — testing BOTH `is_zero_copy == true`!), confirms Metal `MTLBuffer` wrapped without copy.
   - M5 Ultra Metal shader fills `buf[i] = i ^ 0x5A5A0000u`.
   - R9700 `gfx1201` shader reads `r9700_gpuva` directly (zero `memcpy`, zero `hipMemcpy`) on a `hipStreamNonBlocking` stream, computes `buf[i] = buf[i] * 3u + 7u` in-place, waits on `hipEventSynchronize`.
   - M5 Ultra Metal verify shader checks every element on the M5 Ultra GPU and writes mismatch count to a 4-byte result slot → asserts `mismatches == 0`.
3. **Stage 2b Proxy A — Drafter/Target Ping-Pong Latency (`16 KiB`, `64 KiB`):**
   - Runs `500` iterations of `Metal write → publish → R9700 transform → publish → Metal read` over a 1-slot `cinder_metal_ring` (with warmup), printing min / median / p95 round-trip latency in `µs` (both zero-copy and `--staged`).
4. **Stage 2b Proxy B — Layer/MoE Split Overlapped Streaming (`1 MiB`, `4 MiB`, `16 MiB`):**
   - Allocates a 4-slot `cinder_metal_ring` (`4 × tile_bytes`, or 2-slot for `16 MiB` = `32 MiB` single-slab arena) and runs a 2-thread producer (M5 Ultra Metal) + consumer (R9700 async `hipStreamNonBlocking` compute/SDMA) pipeline vs a serialized baseline, verifying 100% bit-exact output and reporting sustained `GB/s` and overlap speedup!
5. **HSA Gate 0 Verification (`--hsa`):**
   - Uses `dlopen("build/hsa/libhsa-runtime64.dylib")` + `hsa_amd_memory_pool_allocate` (fine-grained host pool) + `cinder_metal_hsa_alloc()` to prove `is_zero_copy == true`, Metal shader write → R9700 HSA `hsa_memory_copy` GTT→VRAM→GTT round-trip → Metal shader verify (`0` mismatches), and clean `hsa_shut_down()`.

- [ ] **Step 2: Build locally & sync to remote R9700 host, execute Gate 0 + full live dual-GPU suite**

```bash
make test-metal-dual
# Sync and run live on M5 Ultra + R9700 (pausing loom-serve during test, restoring in trap):
# 1. cinder-stat BEFORE
# 2. CINDER_SOCKET=/tmp/cinderd.sock ./build/test_cinder_metal_dual --hip
# 3. CINDER_SOCKET=/tmp/cinderd.sock ./build/test_cinder_metal_dual --hip --staged
# 4. CINDER_SOCKET=/tmp/cinderd.sock ./build/test_cinder_metal_dual --hsa
# 5. sleep 1 && cinder-stat AFTER (verify delta = 0.0 MiB DART leak, 0 leaked allocs)
```
Expected: Gate 0 proves `is_zero_copy == true` on BOTH HIP 7 and HSA, 100% bit-exact zero-copy cross-GPU transforms, clean Proxy A/B numbers, and `delta = 0.0 MiB` DART leak.

*(Contingency documented explicitly if Gate 0 ever observes `newBufferWithBytesNoCopy:` returning `nil` on `MAP_SHARED` `shm_fd`: immediately inspect XNU `vm_region_64` attributes on the slab mapping and evaluate `IOSurfaceCreate` / `mach_vm_remap` before proceeding.)*

- [ ] **Step 3: Commit Task 4**

```bash
git add src/test_cinder_metal_dual.c Makefile
git commit -m "Add live M5 Ultra + R9700 zero-copy dual-GPU test and benchmarks"
```

---

### Task 5: Documentation & Final Full Verification

**Files:**
- Modify: `README.md`
- Modify: `CONTEXT.md`
- Modify: `docs/DESIGN.md`

- [ ] **Step 1: Update `README.md`, `CONTEXT.md`, and `docs/DESIGN.md`**

- `README.md`: Add **Stage 2a (PASSED 2026-11-29)** bullet with exact live M5 Ultra + R9700 numbers (zero-copy `Metal ↔ R9700` HIP 7 + HSA proof, Proxy A ping-pong `µs` zero-copy vs staged, Proxy B overlapped streaming `GB/s`, `delta = 0` DART leak), add `make metal` / `make test-metal-dual` to Quick Run, and add `libcinder_metal` / `cinder_metal_ring` to Layout.
- `CONTEXT.md`: Add canonical terminology entries for **Cinder Metal Fabric (`libcinder_metal`)** and **Cross-GPU Handoff Ring (`cinder_metal_ring`)**.
- `docs/DESIGN.md`: Update Stage 2 section to mark Stage 2a (`libcinder_metal`) shipped (noting why Cinder-allocates → Metal-wraps via `newBufferWithBytesNoCopy:` achieves zero-SIP zero-copy without modifying `TinyGPU.app`, and keeping Stage 2b custom dual-GPU inference engine as the next milestone).

- [ ] **Step 2: Run full verification suite (offline C + ASan/UBSan + TSan + offline Metal + Python + hygiene check)**

```bash
make test-wire test-bar-trap test-slab-pool test-kfd-sysfs test-metal-ring test-asan metal test-metal-offline test-metal-adapters test-hip test-metal-dual
python3 -m unittest discover -s tests -v
git diff main | grep -inE "/Users/|ada@|\bstudio\b" || echo "HYGIENE CLEAN"
```
Expected: Every single suite passes with 0 errors and hygiene is clean.

- [ ] **Step 3: Commit Task 5**

```bash
git add README.md CONTEXT.md docs/DESIGN.md
git commit -m "Document shipped Stage 2a zero-copy Metal <-> R9700 fabric and live results"
```
