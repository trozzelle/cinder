# `libamdf`, `loom-serve`, and Native macOS HIP 7 Integration

Technical reference for running `ROCm/hrx-system` (`libamdf`, `loom-serve`, and the `libhrx` HIP 7 runtime `libamdhip64.dylib`) on macOS `arm64` over Cinder's zero-SIP `cinderd` + `libmlg_drm.dylib` transport.

---

## 1. Architecture Overview

`ROCm/hrx-system`'s `libamdf` talks to AMD GPUs through Linux `/dev/dri/renderD128`, `/dev/kfd`, and `/sys/class/kfd/kfd/topology/`. Rather than rewriting `libamdf`'s 54-operation UMD surface, Cinder routes those Linux DRM/KFD calls through `libmlg_drm.dylib` (`src/mlg_transport_cinder.c` → `cinderd` Path 1) using a small macOS `arm64` patchset (`patches/hrx-system/cinder-macos-arm64.patch` applied to pinned `ROCm/hrx-system @ 5fbb30ba`).

Because `libhrx` (the HIP 7 binding in `ROCm/hrx-system`) layers directly on top of IREE's AMD GPU HAL and `libamdf`, the same patchset delivers both:
- **`loom-serve` & `amdf-info`** (`make loom-serve`)
- **Native macOS `libamdhip64.dylib` & `hrx-info`** (`make hip`)

---

## 2. Cinder Daemon & Transport Seams

1. **KFD Topology Sysfs Synthesis (`CINDER_OP_LX_KFD_TOPOLOGY = 9`):**
   - `cinderd` reads live KFD topology facts from `libmacamgdu-cinder.a` (`cinderd_device_snapshot_facts()`), serializes them via `src/cinder_kfd_sysfs.c` into a TLV bundle, and `libmlg_drm` materializes a private per-instance temporary sysfs directory cleaned up on teardown.
2. **`MAP_FIXED` Placed KFD Mappings:**
   - `libmlg_drm` supports `MAP_FIXED` mappings (`mlg_mmap_at` / `mlg_mmap` with non-null address) so KFD allocations preserve `CPU VA == GPU VA` by stitching `RT_LX_RANGE_CPU` DART slab extents directly into the reserved VA range and registering `RT_LX_RANGE_BAR` ranges with the shared ARM64 BAR Fault Trap (`src/cinder_bar_trap.c`).
3. **`KFD_MMAP_TYPE_MMIO` on 16 KiB Apple Silicon Pages:**
   - Upstream Linux `kfd_mmio_mmap()` assumes 4 KiB pages. When `rt_lx_mmap()` returns `-EINVAL` on `KFD_MMAP_TYPE_MMIO`, `cinderd` falls back to `rt_kfd_session_hdp_flush()` and returns the `16 KiB` BAR5 extent.
4. **`SYNC_IOC_FILE_INFO` on Exported `sync_file` Fds:**
   - Handled via `cinderd`'s `rt_lx` sync wait so `libamdf`'s VM reservation fence checks succeed without Linux kernel `sync_file` support.

---

## 3. `ROCm/hrx-system` macOS `arm64` Patch Invariants

Key adjustments in `patches/hrx-system/cinder-macos-arm64.patch`:

- **Platform reuse:** Reuses `libamdf/src/platform/linux/` with `#if defined(__APPLE__)` guards and `host_cache_arm64.c` (ARM64 `dmb ish` replacing x86 `_mm_clflush`), routing KFD/DRM file operations through `libmlg_drm` while leaving `openat`/`read`/`close` on the materialized sysfs dirfd as normal macOS POSIX syscalls.
- **16 KiB Apple Silicon KFD geometry:**
  - `code_queue.c` passes `.ring_byte_length = 0` so `libamdf` chooses the page-aligned family minimum (`16384` bytes on macOS `arm64`).
  - `kfd/target/{pm4,aql,sdma}_queue.c` accept `16384`-byte rings and `max(8192, page_size)` doorbells.
  - `compute_storage.c` validates `4 KiB`-aligned `ctl_stack_size` (`28672` bytes on R9700).
- **ARM64 publish barriers:** `iree/hal/memory_scope_host_generic.c` issues outer-shareable `dmb oshst` / `dmb osh` barriers on `__aarch64__` before BAR2 doorbell writes.
- **Zero-`USERPTR` weight streaming:** Disables KFD `USERPTR` (`AMDF_MEMORY_PROFILE_ROLE_REGISTER`, which requires Linux MMU notifiers) on `__APPLE__` and advertises `AMDF_MEMORY_FLAG_HOST_FILE_IO` / `AMDF_HOST_MAPPING_FEATURE_FILE_IO` on owned GTT profiles so `file_staging` streams weights directly through Cinder's `MAP_SHARED` DART slabs into R9700 GDDR6.

---

## 4. Native macOS HIP 7 (`libhrx` + `cinder-hipcc.sh`)

Enabling `libamdhip64.dylib` on macOS `arm64` requires two additions in `patches/hrx-system/cinder-macos-arm64.patch`:

1. **`libhrx/src/binding/hip/BUILD.bazel`:** Enables `@platforms//os:macos` for `amdhip64` and its helper targets while gating Linux-only linker flags (`-Wl,--undefined-version`, `-Wl,--version-script`) to `@platforms//os:linux` (`HIPAPI` exports symbols via `__attribute__((visibility("default")))`).
2. **`libhrx/src/binding/hip/api.c`:** Uses Darwin's `char *` `mincore()` residency vector type on `__APPLE__` and fixes Darwin LP64 `uint64_t *` vs `iree_device_size_t *` pointer-width mismatches in `iree_hip_array_row_device_pointer` and `iree_hip_array_enqueue_packed_row_batch`.

### Building & Compiling `gfx1201` Kernels

- `make hip` runs `scripts/fetch-rocm-sysroot.sh` (extracting ROCm `7.0.51831` `hip-dev` headers and `rocm-device-libs` bitcode into `build/rocm-sysroot/`) and `scripts/build-hip.sh` (building `build/hip/libamdhip64.dylib` and `build/hip/hrx-info`).
- `scripts/cinder-hipcc.sh` wraps Homebrew LLVM/LLD (`clang++` `--genco --offload-arch=gfx1201`) against the extracted ROCm sysroot, defaulting to `-O3` to match ROCm `hipcc`.
- **Stream synchronization note:** `libhrx`'s synchronous `hipMemcpy` calls `iree_hal_streaming_context_synchronize()` across all streams in the context (including `hipStreamNonBlocking`). Performance-sensitive async code should use `hipMemcpyAsync` with explicit stream/event synchronization.
