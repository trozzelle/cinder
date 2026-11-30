# `libamdf` / `loom-serve` on Cinder Design Document (Stage 1b.3 Track 3a)

## 1. Goal & Target Workload

Run **`ROCm/hrx-system` HEAD** (`libamdf` + IREE AMD GPU HAL + Loom JIT + `loom-serve`) natively on Apple Silicon macOS (arm64) over **`cinderd`** with **SIP enabled**, specifically unlocking **`Geramy/Inkling-2-Mini-loom-serve`** (`chat-r9700` preset on `unsloth/Inkling-2-Mini-GGUF` `UD-Q4_K_XL`, NVFP4 experts + Q8_0 attention, `104.8 tok/s` decode / `3,869 tok/s` prefill Linux R9700 baseline) without LLVM, without ROCm, and without modifying stock Apple-signed `TinyGPU.app`.

---

## 2. Architectural Decision: Reuse `libamdf/umd/kfd` over `libmlg_drm` vs Rewrite 54 UMD Ops

Auditing `ROCm/hrx-system/libamdf/src/gpu/umd/` and `third_party/mac_linuxgpu/linuxu/src/amdgpu-rt/lx_describe.c` surfaced three decisive facts:

1. **11 of the 54 `amdf_gpu_umd_api_t` operations (`kernel_queue_*`) are `UNSUPPORTED` stubs on KFD** (`libamdf/src/gpu/umd/kfd/kernel_queue.c` — KFD uses user-published AQL/SDMA/PM4 queues exclusively).
2. **`libamdf`'s Linux KFD UMD needs two upstream kernel primitives that `rt_kfd_session` (`CINDER_OP_HSA_*`) does *not* expose, but `rt_lx_*` (`libmlg_drm`) *already* exposes:**
   - **SDMA and PM4 user queues** (`AMDKFD_IOC_CREATE_QUEUE` with `KFD_IOC_QUEUE_TYPE_SDMA` / `COMPUTE` / `COMPUTE_AQL`) — `rt_kfd_session` wraps only `COMPUTE_AQL`.
   - **Sparse GPUVM reservations** (`memory_reservation.c` issuing `DRM_IOCTL_AMDGPU_GEM_VA` + `DRM_IOCTL_AMDGPU_CS` / `WAIT_CS` + `AMDKFD_IOC_MAP_MEMORY_TO_GPU` on a shared DRM/KFD VM).
3. **`mac_linuxgpu`'s `lx_describe.c` ALREADY admits every `DRM_IOCTL_AMDGPU_*` and `AMDKFD_IOC_*` ioctl that `libamdf` calls** (it excludes only `AMDKFD_IOC_SVM`, `CRIU_OP`, and `DBG_TRAP`, none of which `libamdf` uses).

| Criterion | Option A: New `libamdf/umd/cinder` over `CINDER_OP_HSA_*` | Option B (Chosen): `libamdf/platform/macos` + `libamdf/umd/kfd` over `libmlg_drm` |
| --- | --- | --- |
| UMD code to author & verify | 43 complex GPU UMD ops (sparse VM, 3 queue formats, scratch, clocks, HDP, profiles) | **0 UMD ops rewritten** — reuses AMD/IREE's R9700-tested `umd/kfd` verbatim |
| `cinderd` additions | ~15 new RPCs duplicating `rt_lx_*` | **1 new RPC** (`CINDER_OP_KFD_TOPOLOGY_TEXT`) + `KFD_MMAP_TYPE_MMIO` 16 KiB fallback |
| Client transport additions | New RPC client | **`MAP_FIXED` + NEON BAR trap** in `mlg_transport_cinder.c` (~120 LOC) |
| CTS & upstream drift risk | High (`libamdf` evolves rapidly) | Low (isolated to `platform/macos/` + ~80 LOC syscall wrapper in `umd/kfd/file.h`) |
| Stage 2 `IOSurface` hook | Direct | Clean (`memory_prepare_import` via `CINDER_OP_IMPORT_IOSURF` -> `PRIME` / `dma-buf` fd) |

**Decision:** Implement **Option B** — a clean `libamdf/src/platform/macos/` layer (~350 LOC) plus minimal portability hooks in `libamdf/src/gpu/umd/kfd/` routing `/dev/dri/renderD128` and `/dev/kfd` operations through Cinder's zero-SIP `libmlg_drm.dylib` over `cinderd`.

---

## 3. Complete 54-Op `amdf_gpu_umd_api_t` Coverage Audit

All 54 operations in `libamdf/src/gpu/umd/api_operations.inc` map cleanly onto `cinderd` + `libmlg_drm`:

| Group (Count) | Operations | Backing Path in `cinderd` / `libmlg_drm` | macOS Adaptation Needed |
| --- | --- | --- | --- |
| **Instance & Endpoint (4)** | `instance_prepare/destroy`, `create_endpoint_profile`, `sample_memory_scope` | `mlg_open("/dev/dri/renderD128")` + `DRM_IOCTL_AMDGPU_INFO` + temp sysfs dir from `CINDER_OP_KFD_TOPOLOGY_TEXT` | New `CINDER_OP_KFD_TOPOLOGY_TEXT` RPC on `cinderd` |
| **Device & Clocks (5)** | `device_create/destroy`, `device_query_memory_profile`, `query_queue_clock_info`, `query_clock_sample` | `mlg_open("/dev/kfd")` + `AMDKFD_IOC_ACQUIRE_VM` / `GET_PROCESS_APERTURES_NEW` + `DRM_IOCTL_AMDGPU_INFO(TIMESTAMP)` + `CLOCK_MONOTONIC_RAW` | Route KFD/DRM fds through `mlg_*`; replace `<emmintrin.h>` in `vm.c` |
| **Memory & Host Mapping (10)** | `memory_prepare`, `memory_prepare_import`, `memory_export`, `memory_host_mapping_source`, `memory_destroy`, `memory_remaining_backing_byte_length`, `memory_abandon`, `memory_map`, `host_mapping_cache_control`, `host_mapping_destroy` | `AMDKFD_IOC_ALLOC/FREE_MEMORY_OF_GPU`, `EXPORT_DMABUF`, `DRM_IOCTL_PRIME_*`, `DRM_IOCTL_GEM_MMAP` + `mlg_mmap` (zero-copy `RT_LX_RANGE_CPU` DART slab `shm_fd`s; BAR0 trap for host-visible VRAM) | Support `MAP_FIXED` in `mlg_mmap`; ARM64 `host_cache_arm64.c` |
| **VM Reservations (8)** | `devices_share_mapping_domain`, `query_memory_reservation_capabilities`, `memory_reservation_create/query_access/update/update_on_queue/detach/destroy` | `DRM_IOCTL_AMDGPU_GEM_VA` + `DRM_IOCTL_AMDGPU_CS` / `WAIT_CS` + `AMDKFD_IOC_MAP_MEMORY_TO_GPU` | Handle `SYNC_IOC_FILE_INFO` check on exported sync_file fd (5 LOC) |
| **Kernel Queues (11)** | `kernel_queue_*` | All return `AMDF_STATUS_CODE_UNSUPPORTED` / `0` / `NULL` verbatim from `kfd/kernel_queue.c` | None |
| **User Queues (12)** | `user_queue_create`, `map`, `mapping_destroy`, `mapping_flush`, `query_status`, `query_scratch`, `resume_scratch`, `trim_scratch`, `set_dispatch_timestamps`, `wait_consumed`, `destroy`, `inactivate` | `AMDKFD_IOC_CREATE/UPDATE/DESTROY_QUEUE` (AQL + SDMA + PM4), ring/rptr/wptr in zero-copy GTT slabs, BAR2 doorbell & BAR5 HDP flush via `RT_LX_RANGE_BAR` trap | `KFD_MMAP_TYPE_MMIO` 16 KiB fallback in `cinderd`; NEON + `NOREPLY` BAR trap in `mlg_transport_cinder.c` |
| **Events (4)** | `event_create`, `event_signal`, `event_wait`, `event_destroy` | `AMDKFD_IOC_CREATE/SET/WAIT/DESTROY_EVENT` + `KFD_MMAP_TYPE_EVENTS` (`RT_LX_RANGE_CPU` DART slab), driven by `cinderd`'s `50 µs` IH-ring poller | None (`lx_describe.c` already handles all 4) |

---

## 4. The Five Concrete Engineering Seams

### Seam 1: `cinderd` Additions (~150 LOC)

1. **`CINDER_OP_KFD_TOPOLOGY_TEXT` (`0x114`):** Reads `kfd_topology_device_by_id()` inside `libmacamgdu-cinder.a` (the exact live KFD node built during `amdgpu_pci_probe`) and returns the Linux sysfs text blobs for `nodes/1/gpu_id`, `nodes/1/properties`, `nodes/1/mem_banks/*/properties`, `nodes/1/caches/*/properties`, and `nodes/1/io_links/*/properties` (formatted with the exact `name value\n` schema parsed by `libamdf/src/gpu/umd/kfd/topology.c`). Zero hardcoded GPU constants — any RDNA 4 card reports its live topology automatically.
2. **`KFD_MMAP_TYPE_MMIO` on 16 KiB Apple Silicon pages:** Upstream Linux `kfd_mmio_mmap()` checks `vma_pages(vma)` assuming 4 KiB pages. In `cinderd.c`'s `CINDER_OP_LX_MMAP` handler, if `offset & KFD_MMAP_TYPE_MASK == KFD_MMAP_TYPE_MMIO` and `rt_lx_mmap` returns `-EINVAL`, `cinderd` falls back to `rt_kfd_session_hdp_flush()` (already verified in Track 3b with `LSE v0.6.2`) and returns the single `16 KiB` `RT_LX_RANGE_BAR` BAR5 extent!
3. **`SYNC_IOC_FILE_INFO` on `sync_file` fds:** `kfd/memory_reservation.c:176` calls `ioctl(sync_fd, SYNC_IOC_FILE_INFO, &info)` after `DRM_IOCTL_AMDGPU_WAIT_CS` succeeds, verifying `info.status == 1`. Add a 10-line `SYNC_IOC_FILE_INFO` handler in `mlg_transport_cinder.c` (or `cinderd`) that verifies the `sync_file` fence signaled without error via `rt_lx` / `sync_wait(fd, 0)` and sets `info.status = 1`.

### Seam 2: `libmlg_drm` / `mlg_transport_cinder.c` Upgrades (~120 LOC)

1. **`MAP_FIXED` support for KFD placed mappings:** `kfd/hdp.c` and `kfd/buffer.c` reserve a `PROT_NONE` VA range and call `mmap(reserved_va, len, PROT_READ|PROT_WRITE, MAP_SHARED|MAP_FIXED, kfd_fd, offset)` so `CPU VA == GPU VA`. Export a small Cinder extension `mlg_mmap_at()` (or allow `MAP_FIXED` in Cinder's `libmlg_drm` build when `addr != NULL`) that:
   - Maps `RT_LX_RANGE_CPU` DART slab extents directly onto `addr + dst` with `MAP_SHARED | MAP_FIXED`.
   - Registers `RT_LX_RANGE_BAR` ranges directly at `addr` (keeping `PROT_NONE`) and commits `client_va = addr` via `CINDER_OP_LX_MMAP_COMMIT`.
2. **Upgraded ARM64 BAR fault trap:** Port the battle-tested `transport_cinder.cpp` fault decoder into `mlg_transport_cinder.c`: pipelined `CINDER_FLAG_NOREPLY` writes for `STR`/`STUR`/`STLR`/`STP`/`STR Q`/`STP Q` (with pre/post-index writeback) and synchronous `CINDER_OP_LX_BAR_RW` reads (acting as a strict FIFO fence on `(void)*hdp_mem_flush`).

### Seam 3: `libamdf/src/platform/macos/` (7 Small Modules, ~350 LOC)

| File | Implementation |
| --- | --- |
| `instance.c` | Creates a per-instance temp sysfs dir (`/tmp/cinder-sysfs-XXXXXX/class/kfd/kfd/topology/nodes/1/...`) populated once from `CINDER_OP_KFD_TOPOLOGY_TEXT`, opens its dirfd as `sysfs_descriptor`, queries `getpagesize()` (`16384`), provides cold `pthread_mutex_t` lock. Cleans up temp dir on destroy. |
| `endpoint.c` | Enumerates the single GPU from `mlg_pci_identity()`, opens `/dev/dri/renderD128` via `mlg_open()`, advertises `AMDF_QUEUE_PUBLICATION_MODE_DIRECT` for AQL/SDMA/PM4. |
| `host_memory.c` | `mmap`/`munmap`/`mprotect` + `sysctlbyname("hw.memsize")` + `host_statistics64(HOST_VM_INFO64)` for free/available pages. |
| `host_reservation.c` | `mmap(NULL, len, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)` aligned reservation + `munmap`. |
| `host_export.c` | Sets `availability = UNSUPPORTED`, `type = NONE` (explicitly optional per `platform/host_export.h`). |
| `observation.c` & `wait.c` | `clock_gettime(CLOCK_MONOTONIC_RAW)` (`1 ns` ticks) + `sched_yield()`. |
| `native_event.c` | Returns `AMDF_STATUS_CODE_UNSUPPORTED` (kernel queues only). |

### Seam 4: `libamdf/src/gpu/umd/kfd/` Portability Hooks (~80 LOC Patch)

1. **`kfd/file.h`:** Introduce `amdf_kfd_open/close/ioctl/mmap/munmap` wrappers — direct POSIX syscalls on Linux, routed to `mlg_open/close/ioctl/mmap/munmap` on `__APPLE__` (leaving `openat`/`read`/`close` on the temp sysfs dirfd as normal macOS POSIX syscalls!).
2. **`host_cache_arm64.c`:** Replace x86 `_mm_clflush` (`<emmintrin.h>` in `kfd/vm.c` and `platform/linux/host_cache_x86_64.c`) with ARM64 data-cache barrier (`__asm__ volatile("dmb ish" ::: "memory")` — Apple Silicon coherent DART + `MAP_SHARED` slabs require only DMB, no user `clflush`).
3. **Sanitized Linux UAPI headers:** Point `libamdf` on macOS at Cinder's already-generated `build/libdrm-mlg/include/libdrm/` plus `kfd_ioctl.h`, `kfd_sysfs.h`, and `sync_file.h` from `third_party/mac_linuxgpu/third_party/linux/include/uapi/`.

### Seam 5: `ROCm/hrx-system` macOS arm64 Build Wiring (~40 LOC Patch)

- Add `@platforms//os:macos` and `@platforms//cpu:aarch64` selects to `libamdf/src/platform/BUILD.bazel`, `libamdf/src/gpu/umd/BUILD.bazel`, and `libamdf/src/gpu/umd/kfd/BUILD.bazel`, linking `libmlg_drm.dylib` via CMake `CINDER_LIBMLG_DRM_DIR`.
- Build natively on macOS arm64 using `python3 dev.py cmake configure -DLIBHRX_BUILD=OFF -DIREE_HAL_DRIVER_AMD_GPU=ON -DIREE_HAL_DRIVER_AMD_XDNA=OFF` + Ninja + AppleClang — **no Bazel, no LLVM, no ROCm SDK required**.
- Keep all patches cleanly tracked under `patches/hrx-system/` in Cinder (never dirtying `third_party/mac_linuxgpu`).

---

## 5. Memory & Latency Budget for Inkling 2 Mini (`chat-r9700`)

- **VRAM fit:** `Inkling-2-Mini-UD-Q4_K_XL` requires `20.57 GB` (weights + 2k prefill transient) + `32 KiB/token` global KV cache → fits comfortably inside R9700's `32,624 MiB` VRAM with up to `294K` context.
- **DART slab budget:** `cinderd` defaults to `512 MiB` initial / `1024 MiB` max DART slabs (leaving ~1 GiB headroom under Apple's `~2,047 MiB` DART ceiling). All AQL/SDMA rings, completion signals, and staging buffers live in zero-copy `MAP_SHARED` slabs.
- **Completion & dispatch latency:** `loom-serve --device='amdgpu://?completion_spin_ns=4294967295'` spins directly on zero-copy `MAP_SHARED` signals (`0 µs` RPC), while pipelined `CINDER_FLAG_NOREPLY` BAR2 doorbells + BAR5 HDP flush add `< 15 µs` per submission (proven at `82,828` launches in Track 3b with `LSE v0.6.2`). If profiling shows BAR0 kernarg writes bottlenecking prefill or decode, we can add a batched `CINDER_OP_LX_BAR_WRITE_BULK` opcode without changing any `libamdf` code.

---

## 6. Phased Track 3a Delivery & Verification Gates

1. **Phase 3a.1 — `cinderd` KFD Topology + `libmlg_drm` `MAP_FIXED` & NEON BAR trap:**
   - Implement `CINDER_OP_KFD_TOPOLOGY_TEXT`, `KFD_MMAP_TYPE_MMIO` 16 KiB fallback, `SYNC_IOC_FILE_INFO`, `mlg_mmap` `MAP_FIXED`, and NEON/pipelined BAR trap in `mlg_transport_cinder.c`.
   - **Gate:** Live `build/test_cinder_kfd_lx` on R9700 (SIP ON) verifies KFD topology text dump, `AMDKFD_IOC_ACQUIRE_VM`, `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` + `MAP_FIXED` GTT BO, BAR5 HDP MMIO `mmap` + write/read, and `AMDKFD_IOC_CREATE_QUEUE` (AQL + SDMA) + BAR2 doorbell ring — with 0-byte DART leak on exit.
2. **Phase 3a.2 — `ROCm/hrx-system` macOS build (`libamdf` + `loom-serve`):**
   - Clone pinned `ROCm/hrx-system` under `third_party/hrx-system` (gitignored), apply `patches/hrx-system/` (`platform/macos/` + `umd/kfd/` portability + `BUILD.bazel` macOS/arm64 selects), and build `libamdf` + `loom-serve` with CMake + Ninja.
   - **Gate:** Pass live `libamdf` endpoint enumeration, device open, memory allocation/reservation, and AQL/SDMA user-queue execution tests on R9700 over `cinderd` (SIP ON).
## 7. Shipped Implementation Notes & Live Results (Passed 2026-11-29)

The shipped Track 3a implementation (`patches/hrx-system/cinder-macos-arm64.patch` against pinned `ROCm/hrx-system @ 5fbb30ba`, built via `make loom-serve`) refined several details discovered during live R9700 bring-up:

- **Opcode & platform tree:** Shipped as `CINDER_OP_LX_KFD_TOPOLOGY = 9` (TLV sysfs bundle) and reused `libamdf/src/platform/linux/` with `#if defined(__APPLE__)` + `host_cache_arm64.c` rather than duplicating a `platform/macos/` tree (every `umd/kfd/` file directly includes `platform/linux/*.h`).
- **16 KiB Apple Silicon KFD geometry:** `code_queue.c` passes `.ring_byte_length = 0` so `libamdf` selects the family minimum (`16384` on macOS arm64, `4096` on Linux); `kfd/target/{pm4,aql,sdma}_queue.c` accept `16384`-byte rings and `max(8192, page_size)` doorbells; `compute_storage.c` validates 4 KiB-aligned `ctl_stack_size` (`28672` bytes on R9700).
- **ARM64 publish barriers:** `runtime/src/iree/hal/memory_scope_host_generic.c` executes outer-shareable `dmb oshst` / `dmb osh` barriers on `__aarch64__` before BAR2 doorbell writes.
- **Zero-`USERPTR` weight streaming:** Disabled `AMDF_MEMORY_PROFILE_ROLE_REGISTER` (KFD `USERPTR`, which requires Linux MMU notifiers) on `__APPLE__` and advertised `AMDF_MEMORY_FLAG_HOST_FILE_IO` / `AMDF_HOST_MAPPING_FEATURE_FILE_IO` on owned GTT profiles (since Cinder GTT slabs are regular `MAP_SHARED` RAM pages), letting `file_staging` stream `16.4 GiB` weights directly through `16 MiB` DART lanes into R9700 GDDR6 in `10.76 s`.
- **Live R9700 results (`thinkingmachines/Inkling-2-Mini` `UD-Q4_K_XL`, `chat-r9700`, SIP ON):** `1.39 s` Loom JIT compile (`2,118` entries), **`111.3 tok/s`** short decode (`+6.2%` vs Linux baseline), **`3,346 / 3,746 / 4,781 tok/s`** prefill (`~1k / ~2k / ~8k`), **`237.1–243.1 tok/s`** 4-stream aggregate decode, `224 MiB` peak DART, `0`-byte leak on teardown.

---

## 8. Native macOS HIP 7 Runtime (`libhrx` / Stage 1b.3 Track 3c, Passed 2026-11-29)

Because `ROCm/hrx-system`'s `libhrx` HIP 7 binding layers directly over the IREE AMD GPU HAL and `libamdf`, enabling native macOS arm64 `libamdhip64.dylib` required only two surgical additions in `patches/hrx-system/cinder-macos-arm64.patch`:

1. **`libhrx/src/binding/hip/BUILD.bazel`:** Added `@platforms//os:macos` compatibility (`_HIP_SHIM_COMPATIBILITY`) for `amdhip64` and its 7 non-ELF helper targets, and gated Linux-only linker flags (`-Wl,--undefined-version`, `-Wl,--version-script`) to `@platforms//os:linux` (`HIPAPI` already exports symbols via `__attribute__((visibility("default")))`).
2. **`libhrx/src/binding/hip/api.c`:** Enabled `mincore()` residency probing on `__APPLE__` (`char` vs Linux `unsigned char` vector element type) and fixed two Darwin LP64 `uint64_t *` vs `iree_device_size_t *` pointer-width mismatches in `iree_hip_array_row_device_pointer` and `iree_hip_array_enqueue_packed_row_batch`.

Paired with `scripts/build-hip.sh`, `scripts/fetch-rocm-sysroot.sh` (ROCm `7.0.51831` `hip-dev` headers + `rocm-device-libs` bitcode), and `scripts/cinder-hipcc.sh` (Homebrew LLVM/LLD `--genco` driver injecting `-O3` by default to match ROCm `hipcc`), live R9700 verification with SIP enabled passed:

- **`./build/test_cinder_hip`:** `HIP runtime 70051831`, `32,624 MiB` VRAM, 4 MiB HtoD `3.25 ms` / DtoH `2.53 ms`, `gfx1201` HSACO kernel dispatch `256/256` exact, `0`-byte DART leak.
- **Unmodified TensorFold HIP 7:** `hip-gpu-test` **`38/38` PASS** (`166 ms`); `hip-affine-test` **`28/30` PASS** (`0` math/golden mismatches across all 30 tests — the 2 `observed_partial_progress` checks reflect `libhrx` synchronous `hipMemcpy` calling `iree_hal_streaming_context_synchronize()` across all streams including `hipStreamNonBlocking`); and live **`Qwen3.5-0.8B-4bit`** served via `tensorfold-native` (`TENSORFOLD_HIP=build/hip/libamdhip64.dylib`) at **`558.6–593.8 tok/s`** decode (`17–37 ms` TTFT, `1.2 s` cold load, `0`-byte DART leak on exit).
