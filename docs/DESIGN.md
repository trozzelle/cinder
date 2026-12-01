# `cinderd` Design Document (Stage 1b)

## 1. Purpose & Scope

Stage 0 and Stage 1a proved full upstream Linux `amdgpu 3.64.0` + `amdkfd` hardware bring-up, `62.7 GB/s` VRAM SDMA, `1.65 GB/s` TB5 GTT↔VRAM SDMA, `1.1 µs` MES AQL doorbell kicks, and real `gfx1201` CU shader execution on an **AMD Radeon AI PRO R9700 (`1002:7551`)** over unmodified, Apple-signed **`TinyGPU.app`** with **SIP enabled**.

Stage 1a ran in a single standalone process (`cinder_compute_smoke`) that initialized and tore down the GPU on every run (~5 s overhead). **`cinderd`** promotes that runtime into a persistent userspace daemon that owns the GPU once and serves arbitrary macOS client processes over a Unix domain socket with zero-copy shared memory.

### Primary Targets

1. **Path 1 (Primary — Linux-file DRM/KFD via `libmlg_drm`):** Implement `mac_linuxgpu`'s pluggable `struct mlg_transport` (`libmlg_drm/include/mlg_drm.h`) over `cinderd`, backed directly by `linuxu`'s `rt/lx_files.h` (`MLG_LX_DEV_RENDER` + `MLG_LX_DEV_KFD`). This unlocks two stacks through one ABI:
   - **Mesa 26.2.4 RADV Vulkan** (`libvulkan_radeon.dylib` → `libdrm_mlg.dylib` → `libmlg_drm.dylib`) for `vulkaninfo` and **`llama.cpp` Vulkan**.
   - **`ROCm/hrx-system` (`libamdf` + `loom-serve`)** via a thin `libamdf/src/platform/macos` backend over `mlg_open`/`mlg_ioctl`/`mlg_mmap` for **Inkling 2 Mini** serving.
2. **Path 2 (Coexisting — Native HSA via `libhsa-runtime64.dylib`):** Implement `mac_hsa::Connection` (`hsa/src/transport.h`) in a `transport_cinder.cpp` backend talking to the same `cinderd` socket, backed by `rt/compute.h` (`rt_kfd_*` / `rt_compute_*`). This unlocks `Geramy/LSE` and standard ROCm/HSA clients.

### Non-Goals (Stage 1b)

- Do not modify, re-sign, or fork `TinyGPU.app`; keep SIP enabled.
- Do not modify `third_party/mac_linuxgpu` upstream sources; link against the host-built archive `libmacamgdu-cinder.a` and plug into its public transport seams.
- Do not implement Display Engine / `LX_SCANOUT` presentation or Metal↔R9700 `IOSurface` zero-copy yet (reserve clean protocol hooks only).

---

## 2. System Architecture

```
  Client Process A (RADV / llama.cpp)    Client Process B (libamdf / loom)    Client Process C (HSA / LSE)
  ┌─────────────────────────────────┐    ┌───────────────────────────────┐    ┌──────────────────────────┐
  │ libvulkan_radeon → libdrm_mlg   │    │ libamdf/src/platform/macos    │    │ libhsa-runtime64.dylib   │
  │         libmlg_drm.dylib        │    │        libmlg_drm.dylib       │    │   transport_cinder.cpp   │
  │     (mlg_transport_cinder.c)    │    │    (mlg_transport_cinder.c)   │    │                          │
  └────────────────┬────────────────┘    └───────────────┬───────────────┘    └────────────┬─────────────┘
                   │  Unix socket (/tmp/cinderd.sock): framed RPC + lazy SCM_RIGHTS        │
                   │  Direct MAP_SHARED mappings of DART slab shm_fds (zero-copy GTT/AQL)  │
                   └─────────────────────────────────────┼─────────────────────────────────┘
                                                         ▼
  ┌─────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │                                        cinderd (macOS userspace)                                    │
  │  ┌──────────────────────────┐  ┌─────────────────────────────┐  ┌────────────────────────────────┐  │
  │  │ Connection / Dispatch    │  │ Path 1: rt/lx_files.h       │  │ Path 2: rt/compute.h           │  │
  │  │ • 1 rt_lx_client / conn  │  │ • rt_lx_open / close / mmap │  │ • rt_kfd_session_open/close    │  │
  │  │ • 1 rt_kfd_session /conn │  │ • rt_lx_ioctl / ioctl_async │  │ • rt_kfd_bo_alloc/copy/free    │  │
  │  │ • crash-safe retire      │  │ • rt_lx_map_ranges          │  │ • rt_kfd_queue_create/kick     │  │
  │  └──────────────────────────┘  └──────────────┬──────────────┘  └───────────────┬────────────────┘  │
  │                                               └───────────────┬─────────────────┘                   │
  │  ┌────────────────────────────────────────────────────────────▼──────────────────────────────────┐  │
  │  │ libmacamgdu-cinder.a  (upstream Linux amdgpu 3.64.0 + amdkfd + DRM/TTM + 34 firmware blobs)  │  │
  │  └────────────────────────────────────────────────────────────┬──────────────────────────────────┘  │
  │  ┌────────────────────────────────────────────────────────────▼──────────────────────────────────┐  │
  │  │ tinygpu_bridge.c  • DART Slab Pool (8..16×64 MiB shm_fds, growable) • 50 µs IH-ring poller   │  │
  │  │                   • BAR0/BAR2/BAR5 RPC + ARM64 BAR0 fault decoder • SMU PCIe DPM masked       │  │
  │  └────────────────────────────────────────────────────────────┬──────────────────────────────────┘  │
  └───────────────────────────────────────────────────────────────┼─────────────────────────────────────┘
                                                                  │ packed Unix socket RPC
                                                                  ▼
                                    /Applications/TinyGPU.app/Contents/MacOS/TinyGPU server
                                                                  │ IOUserClient (Apple-signed, SIP ON)
                                                                  ▼
                                     org.tinygrad.tinygpu.driver2 (.dext) ──► TB5 ──► R9700 (gfx1201)
```

---

## 3. Daemon Lifecycle & Client Isolation

### Startup & Hardware Ownership

`cinderd` owns a single GPU lifecycle from startup until `SIGINT`/`SIGTERM`:

1. Validate `$CINDER_SOCKET` / `--socket` path length, then acquire the exclusive per-GPU lockfile (`/tmp/cinderd.sock.lock` via `O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW` + `fstat()` regular-file/UID check + `flock`) *before* touching `TinyGPU server` so a second daemon cannot reset the live GPU. Never unlink the lockfile on exit.
2. Call `cinder_gpu_host_open()` (`src/cinder_gpu_host.c`), which runs the shared 9-step bring-up: installs the BAR0-trapping `SIGSEGV`/`SIGBUS`/`SIGABRT` crash handler, initializes `tinygpu_bridge` (spawns `TinyGPU server` with child `stdout`/`stderr` redirected to `/dev/null`, creates the stateful **DART Slab Pool** via `cinder_slab_pool_create()` with `8 × 64 MiB` initial / `16 × 64 MiB` max slabs, issues `CMD_RESET`, restores `PCI_COMMAND |= 0x07`), allocates `rt_device`, starts the `50 µs` IH-ring poller, disables display (`amdgpu.dc=0`) and clears `PP_PCIE_DPM_MASK` (`0x4`) on `amdgpu_pp_feature_mask` (mandatory over `JHL9480` TB5), registers embedded firmware (`fw_table_register_embedded`), runs `linuxu_driver_bootstrap()`, and drains probe `klog`. On failure, `cinder_gpu_host_open()` executes the exact reverse 5-step teardown before returning.
3. Initialize shared compute device & cached KFD facts (`cinderd_device_init`) and open the `rt_drm_info` telemetry reader.
4. Bind `$CINDER_SOCKET` (default `/tmp/cinderd.sock`, mode `0600`, `FD_CLOEXEC`) and enter the `poll()` accept loop (multiplexed with a non-blocking `FD_CLOEXEC` self-pipe written from `SIGINT`/`SIGTERM` for deterministic macOS XNU wakeup). Each accepted client gets a `struct cinder_conn`.

### Per-Client Concurrency & Crash Isolation

- **One client context per connection:** A connection lazily creates at most one `struct rt_lx_client` (on first `CINDER_OP_LX_*` call) and/or one `struct rt_kfd_session` (on first `CINDER_OP_HSA_*` call), tagged with the peer's PID (`LOCAL_PEERPID`) and process name for diagnostics.
- **Non-blocking multiplexed RPC:** Each connection has a dedicated reader thread and a mutex-guarded writer. Non-sleeping calls (`!mlg_lx_cmd_sleeps()`, `HSA_QUEUE_KICK`, metadata queries) execute inline; sleeping calls (`rt_lx_ioctl_async`, `rt_lx_op_async`, `HSA_BO_COPY`, `HSA_EVENT_WAIT`) run on `linuxu` worker threads or a bounded connection worker pool and write their reply tagged with `req_id` when complete. Multiple client threads can share one socket cleanly without head-of-line blocking on fence/event waits.
- **Crash teardown without GPU reset:** On peer `EOF` or socket error, `cinder_peer_serve()` closes the connection via `on_peer_disconnect()`, which tears down any `rt_kfd_session` (`cinderd_hsa_destroy()` → `rt_kfd_session_close()`, freeing its queues, BOs, and events) and calls `rt_lx_client_destroy()` (which cancels blocking waits, drains async workers, unmaps client VMAs, and runs DRM `postclose` / KFD process release). Other connected clients and the live `amdgpu` instance continue undisturbed.
- **Clean daemon shutdown:** On `SIGINT`/`SIGTERM`, stop accepting new connections, close active client sockets, call `rt_lx_retire_drain()`, run `linuxu_driver_shutdown()` (`amdgpu_pci_remove`) before stopping the IH-ring poller (`cinder_bridge_stop_irq_poller()`), and call `cinder_bridge_close()`. The Apple-signed `.dext` is never killed or restarted.

---

## 4. Zero-Copy Shared Memory & BAR Handling

### Why GTT & AQL Memory Is Already Zero-Copy

In `third_party/mac_linuxgpu` compiled with `-DLINUXU_DEXT_DK=1`, both `alloc_pages_backing()` (`linuxu/src/mm/page.c`) and TTM (`linuxu/src/drm/ttm.c`) allocate every DMA-capable page through `linuxu_dma_alloc_coherent()`. In Cinder, `tinygpu_bridge.c` satisfies `linuxu_dma_alloc_coherent()` from its DART slab pool (`g_slab_pool` managed by `src/cinder_slab_pool.c`), where every slab is already a `16 KiB`-aligned POSIX `MAP_SHARED` `shm_fd` created by `TinyGPU server`'s `CMD_MAP_SYSMEM_FD` and mapped at file offset `0`.

`cinderd` turns this into zero-copy client shared memory with **two 10-line helpers** in `tinygpu_bridge.h`:

```c
int cinder_bridge_va_to_slab(const void *va, uint32_t *slab_id, uint64_t *slab_off,
                             uint64_t *slab_rem);
int cinder_bridge_slab_fd(uint32_t slab_id, size_t *slab_size);
```

- **Slab sizing & growth:** Managed by `src/cinder_slab_pool.c` (default `8 × 64 MiB = 512 MiB` via `--slabs`, `--max-slabs`, `--slab-mib`), dynamically growing through its `TinyGPU` `CMD_MAP_SYSMEM_FD` adapter (`tinygpu_alloc_dart_slab()`) up to a configurable ceiling (default `16 × 64 MiB = 1024 MiB`, keeping ~1 GiB headroom under Apple's `~2,047 MiB` DART IOVA window for future Stage 2 `IOSurface` pins).
- **Lazy `SCM_RIGHTS` slab delivery:** Each `cinder_peer` (in `src/cinder_wire.c`) tracks a `uint32_t sent_slabs_mask`. Whenever a reply (`LX_MMAP` or `HSA_BO_ALLOC`) references a `slab_id` whose bit is `0`, `cinder_peer_reply()` attaches `slab_fd` via `SCM_RIGHTS` with a Wire v2 Slab Bundle prefix and sets the bit. Steady-state `mmap` calls transfer **zero file descriptors**.
- **Contiguous multi-range client `mmap`:** For `rt_lx_mmap()`, `cinderd` walks `rt_lx_map_ranges()` and translates each `RT_LX_RANGE_CPU` `(addr, bytes)` extent into `(slab_id, slab_off, bytes)`. The client reserves one contiguous `length`-byte VA range via `mmap(NULL, length, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)` and maps each extent in place via `mmap(base + dst, bytes, prot, MAP_SHARED | MAP_FIXED, slab_fds[slab_id], slab_off)`. Because macOS arm64 VM pages and DART extents are both `16 KiB`-aligned, every multi-segment GTT BO maps contiguously into client memory with zero copies.
- **Kernel-internal CPU pages (`dext_cpu_alloc_pages`):** Backed by `16 KiB`-aligned `posix_memalign()` rather than consuming one of the `16` wire slab IDs, because all client-mappable GTT/TTM/KFD allocations go through `linuxu_dma_alloc_coherent()` and the **DART Slab Pool**.

### VRAM Transfers & BAR Mappings (`RT_LX_RANGE_BAR`)

Apple Silicon maps PCIe BARs as Device memory (where unaligned `memcpy` triggers `SIGBUS`), and stock `TinyGPU.app` exposes BAR0/BAR2/BAR5 only via `CMD_MMIO_READ`/`WRITE` RPC rather than `shm_fd`. `cinderd` handles this cleanly per path:

| Memory / Register Type | Mechanism in `cinderd` | Verified / Expected Cost |
| --- | --- | --- |
| GTT BOs, AQL rings, `amd_queue_t`, `amd_signal_t`, kernargs | Zero-copy `MAP_SHARED` DART slab `shm_fd` (`RT_LX_RANGE_CPU`) | Native host RAM speed, zero syscalls |
| VRAM bulk host↔device upload/download | Direct SDMA GTT↔VRAM (`rt_kfd_bo_copy` / RADV transfer queue) | `1.51–1.65 GB/s` over TB5 (proven in Stage 1a; ~20× faster than staged writes) |
| RADV CPU-mappable buffers | Unchanged `radv-apple-silicon-vram.patch` places all host-visible Vulkan buffers in GTT; device-local buffers stay in 32 GiB VRAM | Zero BAR0 mappings ever requested by RADV |
| HSA queue doorbells (`transport_cinder.cpp`) | `directDoorbell()` returns empty; `kickQueue()` calls `CINDER_OP_HSA_QUEUE_KICK` (optional `NOREPLY`) | `1.1 µs` BAR2 write + ~`5 µs` Unix socket (~`2 µs` async) |
| Unmodified Linux KFD `mmap` of BAR2 doorbells / BAR5 HDP (`libamdf`) & CPU-mapped VRAM (`transport_cinder`) | `LX_MMAP` / `HSA_BO_MAP_CPU` return `CINDER_RANGE_BAR` (`bar`, `offset`, `length`); client maps `PROT_NONE` and registers with the shared **BAR Fault Trap** (`cinder_bar_trap.c`), which decodes scalar, signed, atomic (`LDAR`/`STLR`/`LDAPR`), and NEON ARM64 accesses in a chained `SIGSEGV`/`SIGBUS` handler forwarding to `CINDER_OP_LX_BAR_RW` | ~`6–12 µs` per doorbell write; zero source changes to KFD ring code |

---

## 5. Wire Protocol & Client Surfaces

### Framing

All traffic over `/tmp/cinderd.sock` uses one little-endian binary envelope (plus optional `SCM_RIGHTS` ancillary fds via `sendmsg`/`recvmsg`):

```c
#define CINDER_WIRE_MAGIC   0x434E4452u /* "CNDR" */
#define CINDER_WIRE_VERSION 2u

struct cinder_msg_hdr {
	uint32_t magic;
	uint16_t version;
	uint16_t op;          /* CINDER_OP_* */
	uint32_t flags;       /* bit 0: ASYNC, bit 1: NOREPLY, bit 2: HAS_SLAB_FDS */
	uint32_t req_id;      /* echoed verbatim in reply */
	uint32_t payload_len; /* bytes immediately following header */
	int32_t  status;      /* reply only: 0 or negated Linux errno */
};
```

In Wire v2 (see `docs/adr/0001-uniform-slab-bundle-wire-v2.md`), whenever `hdr.flags & CINDER_FLAG_HAS_SLAB_FDS` is set, the payload begins with a uniform **Slab Bundle** (`uint32_t nslab_fds`, `uint32_t reserved`, `struct cinder_slab_desc[nslab_fds]`) paired in order with the header's `SCM_RIGHTS` fds, followed immediately by the op-specific reply payload.

### Surface A: Linux-File DRM/KFD (`CINDER_OP_LX_*`) & Daemon Telemetry

Directly serves `libmlg_drm`'s `struct mlg_transport` (`libmlg_drm/include/mlg_drm.h`) and `cinder-stat`:

| Opcode | Request Payload | Reply Payload | `linuxu` Call |
| --- | --- | --- | --- |
| `LX_IDENTITY` | — | `struct cinder_lx_identity_resp` | `cinder_bridge_get_identity()` |
| `LX_OPEN` | `dev` (`MLG_LX_DEV_RENDER`/`KFD`), `linux_flags` | `fd` (or `-errno`) | `rt_lx_open()` |
| `LX_CLOSE` | `fd` | `0` | `rt_lx_close()` |
| `LX_IOCTL` | `fd`, `cmd`, `mlg_lx_frame` bytes (`flags & ASYNC`) | `int64_t result` + `mlg_lx_reply` bytes | `rt_lx_ioctl_nosleep()` / `rt_lx_ioctl_async()` |
| `LX_MMAP` | `fd`, `offset`, `length`, `prot`, `flags` | `[Slab Bundle?]` + `cinder_lx_mmap_resp` + `cinder_mmap_extent[]` | `rt_lx_mmap()` + `rt_lx_map_ranges()` |
| `LX_MMAP_COMMIT` | `type`, `client_va` | `0` | `rt_lx_mmap_commit()` |
| `LX_MUNMAP` | `type` | `0` | `rt_lx_munmap()` |
| `LX_BAR_RW` | `bar`, `offset`, `width` (`1/2/4/8`), `is_write`, `val` | `val` (for reads) | `cinder_bridge_bar_rw()` |
| `LX_KFD_TOPOLOGY` (`9`) | — | TLV KFD sysfs attribute bundle | `cinderd_device_snapshot_facts()` + `cinder_kfd_sysfs_encode()` |
| `TELEMETRY` (`0x10`) | — | `struct cinder_telemetry_resp` (376 B, 250 ms SMU cache) | `rt_drm_info_query()` + bridge stats |

**Client library (`src/mlg_transport_cinder.c`):** Implements the 7 callbacks of `struct mlg_transport` (`open`, `close`, `ioctl`, `mmap`, `munmap`, `identity`, `gone`) and installs them into `libmlg_drm` (via `mlg_drm_set_transport()` or as the default transport when `CINDER_SOCKET` is set / built for Cinder). `libdrm_mlg.dylib` and Mesa RADV require **zero patches** beyond `mac_linuxgpu`'s existing 4 Mesa patches.

### Surface B: Native Compute / HSA (`CINDER_OP_HSA_*`)

Directly serves `mac_hsa::Connection` (`hsa/src/transport.h`) without duplicating session or queue state:

| Opcode | Purpose | `linuxu` Call |
| --- | --- | --- |
| `HSA_INFO` / `SET_WINDOW` / `MEM_USAGE` | Query `gfx_target`, CU count, VRAM, clocks, GPUVM window, and live memory usage | `rt_device_topology()` + `rt_kfd_session_*()` |
| `HSA_BO_ALLOC` / `FREE` / `BO_MAP_CPU` | Allocate VRAM or zero-copy GTT (`[Slab Bundle?]` + extents) BO at client-visible GPUVA | `rt_kfd_bo_alloc()` / `rt_kfd_bo_free()` |
| `HSA_BO_READ` / `WRITE` / `COPY` | Direct host I/O or SDMA VRAM↔VRAM / GTT↔VRAM (up to `16 MiB` per call) | `rt_kfd_bo_read/write/copy()` |
| `HSA_CODE_SYNC` | Invalidate instruction caches after shader upload | `rt_compute_cache_sync()` |
| `HSA_QUEUE_CREATE` / `KICK` / `SERVICE` / `DESTROY` | MES AQL user queue lifecycle, scratch service, and BAR2 doorbell ring (supports `NOREPLY`) | `rt_kfd_queue_*()` |
| `HSA_EVENT_CREATE` / `SET` / `WAIT` / `DESTROY` | Interrupt-driven HSA signal waits backed by IH-ring poller | `rt_kfd_event_*()` |
| `HSA_FAULT_QUERY` / `BAR_ENABLE` | Query GPUVM faults and BAR0/BAR5 HDP kernarg write geometry | `rt_kfd_session_*()` |

**Client library (`transport_cinder.cpp`):** Implements `mac_hsa::Connection` and `mac_hsa::discover()` over `cinderd`, declining `directDoorbell()` so `libhsa-runtime64.dylib` routes kicks through `HSA_QUEUE_KICK`, while `enableBarWrites()` maps BAR5 HDP flush registers and `mapBufferForCPU()` maps BAR0 visible VRAM through the shared **BAR Fault Trap** (`cinder_bar_trap.c`).

---

## 6. Latency Budget & Stage 2 Zero-Copy Hook

### Inference Decode Latency Budget

- **Signal completion check:** `0 µs` RPC (client polls or spin-waits on zero-copy `MAP_SHARED` `amd_signal_t` in the DART slab; falls back to `HSA_EVENT_WAIT` / `AMDKFD_IOC_WAIT_EVENTS` after a spin threshold).
- **Queue submission:** ~`2 µs` fire-and-forget `HSA_QUEUE_KICK` (or ~`6–10 µs` synchronous round-trip), well inside the `37.3 µs` live AQL barrier round-trip measured in Stage 1a.
- **Weight & activation transfer:** `1.51–1.65 GB/s` via direct SDMA from zero-copy GTT slabs (`~10 ms` per `16 MiB` chunk).

### Stage 2: Zero-Copy Metal ↔ R9700 Fabric (Stage 2a Shipped) & Dual-GPU Engine (Stage 2b.1–2b.2 Shipped)

Stock Apple-signed `TinyGPU.app` allocates DART-pinned `16 KiB`-aligned `MAP_SHARED` `shm_fd` slabs via `CMD_MAP_SYSMEM_FD` (and has no `.dext` `IOSurfaceLookup` RPC). **Stage 2a (shipped)** achieves true zero-copy shared memory between Apple Silicon Metal 4 and R9700 GPUVM with **SIP enabled** and zero changes to `TinyGPU.app` or `cinder_wire` v2 in the **Cinder-allocates → Metal-wraps** direction:

- **`build/metal/libcinder_metal.dylib` (`src/cinder_metal.h/.mm`):** Links only `Metal.framework` and `Foundation.framework`; wraps `16 KiB`-aligned Cinder DART GTT allocations from HIP 7 (`hipHostMallocMapped` via `src/cinder_metal_hip.h`) or HSA (`hsa_amd_memory_pool_allocate` via `src/cinder_metal_hsa.h`) directly into `MTLBuffer` (`newBufferWithBytesNoCopy:MTLResourceStorageModeShared`) with strict `@autoreleasepool` release-before-free teardown.
- **`src/cinder_metal_ring.h/.c`:** Dependency-free C11 N-slot FIFO handoff ring with ARM64 `dmb oshst` / `dmb oshld` coherence barriers and injected `cinder_metal_ring_ops`, supporting both 1-slot ping-pong (drafter/target) and 4-slot overlapped streaming (layer/MoE split).
- **Verified live on M5 Ultra + R9700 (`build/test_cinder_metal_dual`, SIP ON):** `zero_copy=1` across `16 KiB..16 MiB` bit-exact `Metal 4 → R9700 gfx1201 → Metal 4` compute (`13.84 ms` at `16 MiB`, `1.17×–1.49×` faster than staged copy), `371 µs` min / `494–500 µs` median full dual-GPU ping-pong, `2.60 GB/s` sustained bidirectional overlapped 4-slot ring streaming, `1,048,576/1,048,576` exact HSA `4 MiB` `Metal → R9700 VRAM → Metal`, and `0`-byte DART leak.

*(The wire protocol also retains `CINDER_OP_IMPORT_IOSURFACE` and `~1 GiB` of DART headroom if future cross-process Metal↔R9700 sharing is added.)*

**Stage 2b.1–2b.2 (shipped) — Self-Contained Dual-GPU Inference Engine (`cinder-infer`):** Built directly on `libcinder_metal` + Metal 4 + Cinder HIP 7, supporting configurable heterogeneous execution across M5 Ultra (256 GB unified memory @ ~1.2 TB/s) and R9700 (32 GB GDDR6 @ 640 GB/s) over TB5:
1. **Drafter/Prefill + Target/Decode split** (`prefill-decode` and `speculative` modes — external drafter or native embedded/standalone `--draft-mode mtp` with zero-replay `K+1` recurrent DeltaNet/PLE rollback over low-latency zero-copy handoff).
2. **Layer & MoE-expert split** (`layer-split` with VRAM-aware asymmetric placement and `expert-split` offloading routed MoE experts across the zero-copy `cinder_metal_ring` overlapped with local trunk/shared-expert compute).

---

## 7. Phased Stage 1b Execution & Verification Gates

Every phase runs on live R9700 hardware with SIP enabled and passes its gate before advancing:

1. **Phase 1b.1 — `cinderd` core + `CINDER_OP_LX_*` + `mlg_transport_cinder.c`:**
   - Expose `cinder_bridge_va_to_slab`, `cinder_bridge_slab_fd`, `cinder_bridge_get_identity`, and `cinder_bridge_bar_rw`.
   - Build `build/cinderd` and `build/libmlg_drm_cinder.dylib`.
   - **Gate:** Pass `mac_linuxgpu`'s `test_mlg_drm`, `test_mlg_drm_cs`, and `test_libdrm_mlg` against live `cinderd`, plus a crash-isolation test (kill a client mid-session, confirm a second client continues executing without GPU reset and DART usage returns to baseline).
2. **Phase 1b.2 — Mesa 26.2.4 RADV Vulkan + `llama.cpp` Vulkan:**
   - Build `libdrm_mlg.dylib`, `libvulkan_radeon.dylib` (Mesa 26.2.4 with `mac_linuxgpu`'s 4 patches), and `llama.cpp` (`GGML_VULKAN`) linked against Cinder's `libmlg_drm`.
   - **Gate:** `vulkaninfo --summary` reports `AMD Radeon AI PRO R9700 (RADV GFX1201)` with SIP enabled; `llama.cpp` `test-backend-ops` passes `ADD` and `MUL_MAT`; live GGUF token generation completes on R9700 with measured `tok/s`.
3. **Phase 1b.3 — Compute Runtime (`libamdf` / `loom-serve`, `libhsa-runtime64.dylib`, and `libhrx` HIP 7):**
   - **Track 3a (`libamdf`):** Build `libamdf` + `loom-serve` over `libmlg_drm` (`/dev/dri/renderD128` + `/dev/kfd` + `LX_BAR_RW` trap for doorbells/HDP) and verify live Inkling 2 Mini serving on R9700.
   - **Track 3b (`HSA`):** Implement `CINDER_OP_HSA_*` + `transport_cinder.cpp` for `libhsa-runtime64.dylib` and verify HSA agent discovery, SDMA copy, and AQL shader dispatch against live `cinderd`.
   - **Track 3c (`HIP 7`):** Enable `ROCm/hrx-system` `libhrx` (`libamdhip64.dylib` + `hrx-info`) on macOS arm64, add `scripts/cinder-hipcc.sh` + `scripts/fetch-rocm-sysroot.sh` + `build/test_cinder_hip`, and verify live `gfx1201` HSACO execution and unmodified TensorFold HIP 7 model serving on R9700 with SIP enabled.
4. **Stage 2a, 2b.1 & 2b.2 — Zero-Copy Metal 4 ↔ R9700 Fabric (`libcinder_metal`) and Dual-GPU Inference Engine (`cinder-infer`):**
   - **Stage 2a (`libcinder_metal` + `cinder_metal_ring`):** Wrap `16 KiB`-aligned Cinder DART `MAP_SHARED` slabs into zero-copy `MTLBuffer`s (`newBufferWithBytesNoCopy:`) paired with an N-slot coherence-barriered transfer ring for both HIP 7 and HSA backends.
   - **Stage 2b.1 (`engine/` → `build/cinder-infer` + `build/engine/r9700_ops.hsaco`):** Self-contained C++20/ObjC++ GGUF v2/v3 inference engine with zero external ML framework dependencies:
     - **Model & Quantization Support (`engine/gguf.*`, `engine/ggml_dequant.*`, `engine/tokenizer.*`):** `mmap`-backed GGUF parser + GPT-2 byte-level BPE / SentencePiece tokenizer supporting `Qwen3.5` / `Qwen3.6` hybrid Gated DeltaNet + gated Full Attention (`qwen35`) and classic `llama` / `qwen2` / `qwen3` across all 7 GGML types (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
     - **Symmetric `ComputeBackend` (`engine/backend.h`):** Implemented identically by `CpuRefBackend` (FP32 offline oracle), `MetalBackend` (Apple Silicon Metal 4 MSL over `libcinder_metal.dylib`, single `MTLCommandBuffer` per layer range), and `HipBackend` (AMD R9700 `gfx1201` Wave32 HIP 7 via `dlopen` `libamdhip64.dylib` + offline-compiled `r9700_ops.hsaco`, strictly async `hipStreamNonBlocking` + `hipEventDisableTiming`, zero PCIe/TB5 atomics).
     - **Dual-GPU Scheduler (`engine/scheduler.*`):** Supports `single-cpu`, `single-metal`, `single-hip`, `layer-split` (4-slot ring pipelined prefill + FP16/FP32 zero-copy decode handoff), `prefill-decode` (4-slot ring hybrid FP16 KV + constant-size Gated DeltaNet state streaming), and `speculative` (cross-GPU drafting + batched verification + exact DeltaNet recurrent state snapshot/rollback).
   - **Stage 2b.2 (shipped):** Multi-shard GGUF (`split.count`), 11 GGML quants (`+Q4_0`/`Q5_0`/`Q5_1`/`IQ4_NL`), `qwen35moe` (routed top-K + shared expert + embedded `nextn` MTP), `qwen4exp` (`mHC` 4-stream + `QSA` sparse indexer + lazy host-mmap `PLE` `IQ4_NL` + `Q5_1` MoE + standalone/embedded MTP), heterogeneous `expert-split` (`--mode expert-split`), VRAM-aware asymmetric `layer-split` (`--hip-vram-budget-gb`), zero-replay `K+1` per-token recurrent state ring (DeltaNet + PLE), native `--draft-mode mtp` with prompt KV prefill, and vectorized Metal 4 + R9700 `gfx1201` kernels. Verified live on M5 Ultra + R9700 across `Qwen3.5-9B`, `Qwen3.6-35B-A3B` (`131.0 tok/s` native MTP = `+17.6%` vs M5 Ultra solo), and `Qwen3.8-Flash-Next` 177B 4-shard (`60.3 tok/s` standalone MTP = `+29.1%` vs M5 Ultra solo; `61.0 tok/s` `expert-split` prefill = `+47.1%` vs M5 Ultra solo) with `0`-byte DART leak.
   - **Stage 2b.3a (shipped):** Unified `ModelStore` seam (`engine/model_store.h`) + native MLX 4-bit/8-bit Affine safetensors loader (`engine/mlx_safetensors.h/.cpp`, `MLX_Q4_G{32,64,128}` / `MLX_Q8_G{32,64,128}`, single/multi-shard, mixed-bit overrides, HF `tokenizer.json`, vectorized Metal 4 + R9700 `gfx1201` kernels), bounded LRU host-RAM hybrid `PrefixCache` (`engine/prefix_cache.h/.cpp`, exact-boundary hybrid KV+DeltaNet+PLE+QSA+MTP reuse with `0`-byte DART pressure), and zero-dependency OpenAI HTTP/SSE server `build/cinder-serve` (`engine/server.h/.cpp`, `engine/serve_main.cpp`, `/health` `503→200`, `/v1/models`, `/v1/chat/completions` streaming SSE with `<think>` → `reasoning_content` + `include_usage`, `/v1/completions`, `/v1/status`, `/metrics`, disconnect cancellation, clean `SIGTERM` drain for `llama-swap`, and `tools/cinder_dock_agent.py` integration). Verified live on M5 Ultra + R9700 across `mlx-community/Qwen3.5-0.8B-4bit` (`Δ=1.14e-4` Metal vs R9700; cross-format MLX→GGUF speculative `94.0 tok/s`), `cinder-serve` on `Qwen3.6-35B-A3B` Native MTP (`10.6×` TTFT speedup on prefix cache hit: `867.8 ms` → `81.8 ms`), and `Qwen3.8-Flash-Next` 177B + Standalone MTP (`10.9×` TTFT speedup: `1,929.8 ms` → `176.7 ms`, `84.1 tok/s` decode, `100%` MTP accept) with `0` leaked DART allocations.
   - **Stage 2b.3b (shipped):** Contiguous multi-slot `[max_slots, ...]` `ComputeBackend` (`1..16` slots, Approach A; PagedAttention block tables / Approach B noted as a future orthogonal optimization behind the same seam), 5 batched stateful kernels each on Metal 4 MSL and R9700 `gfx1201` HIP 7 (`rope_apply_batched`, `kv_cache_write_batched`, `gqa_attention_batched`, `deltanet_conv1d_silu_batched`, `deltanet_recurrence_norm_batched`) reusing all 17 GGML/MLX tiled matmuls, iteration-level `ContinuousBatcher` (`engine/batch_scheduler.h/.cpp`) with chunked prefill interleaving, per-slot `PrefixCache` capture/restore, mid-stream disconnect cancellation, **Option 2 Hybrid Speculative Auto-Switch** (solo zero-replay external/MTP speculative decoding → round-boundary transition to batched target decode at concurrency `≥ 2` → resumes automatically on the next solo request once idle), `--max-batch-size` CLI flag (default `4` in `cinder-serve`, clamped `1` for `prefill-decode`), and Prometheus/status batch gauges (`cinder_serve_batch_size`, `cinder_serve_max_batch_size`, `cinder_serve_spec_mode_active`). Verified live on M5 Ultra + R9700 (`0` leaked DART allocations, 100% 4/4 greedy parity): `Qwen3.5-9B` `single-metal` `82.6 → 198.9 tok/s` (`2.41×`), `single-hip` `55.3 → 68.6 tok/s` (`1.24×`), `layer-split` (R9700→M5U zero-copy) `66.7 → 117.8 tok/s` (`1.77×`) + 1-of-4 disconnect clean; `Qwen3.6-35B-A3B` Option 2 MTP (`111.0 tok/s` solo MTP → `226.0 tok/s` 4-way batch [`2.04×`] → `110.4 tok/s` resumed solo MTP); and `mlx-community/Qwen3.5-0.8B-4bit` on R9700 `182.1 → 295.0 tok/s` (`1.62×`).
   - **Stage 2b.4 (shipped — PagedAttention Approach B, KV quantization, CoW prefix sharing & Split-K FlashDecoding):** Replaces contiguous `FullAttention` KV arrays across `CpuRefBackend`, `MetalBackend`, and `HipBackend` with a standalone `KvBlockPool` (`engine/kv_block_pool.h/.cpp`, `block_size = 16`, head-major `[num_blocks, n_kv_heads, 16, row_bytes]` pools) supporting independent `F16`/`Q8_0`/`Q4_0` K/V quantization (`--kv-type`, `--kv-type-k`, `--kv-type-v`, `--kv-pool-tokens`, VRAM-budget-aware auto sizing), 4 warp-uniform paged Metal 4 MSL & R9700 `gfx1201` HIP 7 kernels (`kv_cache_write_paged`, `gqa_attention_paged`, adaptive 2-pass Split-K FlashDecoding `gqa_attention_paged_splitk` + `gqa_splitk_reduce` at `seq_len >= 512`, plus paged QSA `gqa_attention_sparse`), dirty block-table sync, v2 native-quant `StateSnapshot`s, immutable full-block SplitMix64 in-VRAM CoW prefix sharing (integrated with host-RAM `PrefixCache` via `skip_kv_blocks` for hybrid DeltaNet/PLE/QSA/MTP state), immediate block reclamation in `finish_slot()`, watermark-gated admission (`kDecodeHeadroomBlocks = 2`), atomic dual-backend `reserve_batch_kv_blocks()` with graceful host-RAM preemption (`preempted_` prioritized ahead of `pending_`, immediate cancellation sweep, HTTP `400` on `-ENOSPC` oversized prompts), and live `/v1/status` `cinder.kv_pool` + `/metrics` `cinder_serve_kv_*` telemetry. Verified live on M5 Ultra + R9700 (SIP ON, `0` leaked DART allocations, `0`-byte DART delta): `Qwen3.5-9B-Q4_K_M` short-context 6/6 character-exact greedy parity across `f16`/`q8_0`/`q4_0` on M5 Ultra (`82.7`/`84.6`/`85.3 tok/s`) and R9700 (`64.2`/`64.1`/`64.2 tok/s`); 14.5K-token Split-K FlashDecoding on `Qwen3.5-0.8B` (`f16`/`q8_0`/`q4_0`: M5 Ultra `104.7` → `121.4` → `136.9 tok/s` [`+30.7%`], R9700 `102.5` → `103.9` → `105.4 tok/s`) and `Qwen3.5-9B` (`f16`/`q8_0`/`q4_0` 6/6 exact match: M5 Ultra `38.0` → `44.2` → `49.6 tok/s` [`+30.5%`], R9700 `39.4` → `39.8` → `40.2 tok/s`); 8-stream `Qwen3.5-9B` `q8_0` CoW prefix sharing on R9700 (`1,048` in-VRAM `shared_block_hits`, `0` evictions, `6.87s` 8-way wall time for 2,134-token shared prompts); and forced tight-pool preemption on R9700 (`Qwen3.5-0.8B`, `--kv-pool-tokens 160` = 10 blocks, `preemptions = 2`, `block_evictions = 23`, **4/4 exact greedy parity** vs solo).
   - **Format Encapsulation Seam (shipped):** Decouples weight container loading, multi-plane tensor layouts, and per-backend quantized kernel dispatch so new formats (row-strided like AWQ/GPTQ/HQQ as well as 2D tiled / auxiliary-vector formats like EXL3 trellis + `suh`/`svh` or FP8 2D block scales) plug in without modifying existing loaders or backends: `WeightBundle` (up to 4 typed `WeightPlane`s with `PlaneLayout` `{RowMajor, Tiled2D, InputVec, OutputVec, OpaqueBlob}`, tile geometry `tile_r`/`tile_k`, format scalar metadata `format_flags`/`format_meta[2]`, layout-aware span/slice helpers, and `TensorView::total_nbytes()` multi-plane VRAM budgeting) replaces closed `GgmlType` switches across `ModelStore::materialize_bundle()`, `ModelWeightManifest`, `CpuRefBackend` (`QuantCpuOps` registry in `engine/quant_format.{h,cpp}`), `MetalBackend` (`MetalQuantOps` / `MetalQuantRegistry` with `validate_bundle()` and shared `InputVec` split-row retention in `engine/metal_quant_ops.{h,mm}`), and `HipBackend` (`HipQuantOps` / `HipQuantRegistry` with `HipQuantDeviceOps` shared constant-table callbacks in `engine/hip_quant_ops.{h,cpp}`); shared `SafetensorsHfArchive` (`engine/safetensors_hf.{h,cpp}`) and `open_model_store()` (`engine/model_store.cpp`) factor out safetensors/HF config/tokenizer plumbing; Metal 4 MSL and R9700 `gfx1201` HIP 7 kernels are split into modular per-format files (`quant_ggml.*`, `quant_mlx.*`, `*_common.*`); and MLX Affine runs natively zero-copy from its 3 raw `mmap` planes (`U32` weights + native `F16`/`BF16`/`F32` scales and biases) with legacy interleaved `GgmlType::MLX_*` IDs and 1D CPU repacking removed. Verified live on M5 Ultra + R9700 (`0` leaked DART allocations, `0.0 MiB` DART delta): exact greedy parity (`< 1e-4` top-5 logit delta) across `single-metal`, `single-hip`, and `layer-split` on native 3-plane MLX `Qwen3.5-0.8B-4bit` (`116.4` / `150.3` / `149.4 tok/s`) and GGUF `Qwen3.5-9B-Q4_K_M` (`86.1` / `64.6` / `73.0 tok/s`), plus exact greedy parity (`< 1e-3` top-5 logit delta) on `Qwen3.6-35B-A3B-UD-Q4_K_M` `single-metal` vs `expert-split`.
