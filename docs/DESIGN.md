# Cinder System Architecture

Technical architecture reference for Cinder's userspace AMD GPU daemon (`cinderd`), zero-copy Metal ↔ R9700 fabric (`libcinder_metal`), and heterogeneous dual-GPU inference engine (`engine/`).

---

## 1. High-Level Architecture

Cinder runs unmodified upstream Linux `amdgpu`, `amdkfd`, and DRM/TTM (`mac_linuxgpu`'s host-mode `libmacamgdu-cinder.a`) inside a persistent macOS userspace daemon (`cinderd`) on top of unmodified Apple-signed `TinyGPU.app`, keeping System Integrity Protection (SIP) enabled and isolating client crashes from the PCIe DriverKit extension.

```
  cinder-infer / cinder-serve (Metal 4 + HIP 7)      RADV / llama.cpp       libamdf / loom-serve   HSA Clients
  ┌───────────────────────────────────────────────┐  ┌───────────────────┐  ┌───────────────────┐  ┌────────────────┐
  │ DualGpuEngine / BackendStateCoordinator       │  │ libvulkan_radeon  │  │ libamdf (macOS)   │  │ libhsa-runtime │
  │ MetalBackend ◄─ libcinder_metal ─► HipBackend │  │ libdrm_mlg        │  │ libhrx (HIP 7)    │  │                │
  └───────────────────────┬───────────────────────┘  └─────────┬─────────┘  └─────────┬─────────┘  └───────┬────────┘
                          │  libamdhip64.dylib → libamdf → libmlg_drm.dylib           │                    │
                          └──────────────────────────────┬────────────────────────────┘                    │
                                                         │  Unix socket (/tmp/cinderd.sock): Cinder Wire v2│
                                                         │  Zero-copy MAP_SHARED DART slab shm_fds         │
                                                         ▼                                                 ▼
  ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │                                               cinderd (macOS userspace)                                         │
  │  ┌──────────────────────────┐  ┌─────────────────────────────┐  ┌────────────────────────────────────────────┐  │
  │  │ Connection / Dispatch    │  │ Path 1: rt/lx_files.h       │  │ Path 2: rt/compute.h                       │  │
  │  │ • 1 rt_lx_client / conn  │  │ • rt_lx_open / close / mmap │  │ • rt_kfd_session_open / close              │  │
  │  │ • 1 rt_kfd_session /conn │  │ • rt_lx_ioctl_nosleep/async │  │ • rt_kfd_bo_alloc / copy / map             │  │
  │  │ • multiplexed req_id     │  │ • KFD sysfs topology TLV    │  │ • rt_kfd_queue_* / rt_kfd_event_*          │  │
  │  │ • CINDER_OP_TELEMETRY    │  │ • sync_file fence status    │  │ • HDP / BAR0 traps                         │  │
  │  └────────────┬─────────────┘  └──────────────┬──────────────┘  └──────────────────────┬─────────────────────┘  │
  │               └───────────────────────────────┼────────────────────────────────────────┘                        │
  │  ┌────────────────────────────────────────────▼──────────────────────────────────────────────────────────────┐  │
  │  │  libmacamgdu-cinder.a (unmodified upstream Linux amdgpu + amdkfd + DRM/TTM + embedded firmware blobs)    │  │
  │  └────────────────────────────────────────────┬──────────────────────────────────────────────────────────────┘  │
  │  ┌────────────────────────────────────────────▼──────────────────────────────────────────────────────────────┐  │
  │  │  tinygpu_bridge • DART Slab Pool (8..16×64 MiB shm_fds, growable) • 50 µs IH-ring poller                  │  │
  │  │                 • BAR0/BAR2/BAR5 RPC + ARM64 BAR fault trap • SMU PP_PCIE_DPM_MASK cleared                │  │
  │  └────────────────────────────────────────────┬──────────────────────────────────────────────────────────────┘  │
  └───────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────┘
                                                  │ packed Unix socket RPC
                                                  ▼
                                  /Applications/TinyGPU.app/Contents/MacOS/TinyGPU server
                                                  │ IOUserClient (Apple-signed, SIP ON)
                                                  ▼
                                   org.tinygrad.tinygpu.driver2 (.dext) ──► TB5 ──► R9700 (gfx1201)
```

---

## 2. `cinderd` Daemon Lifecycle & Client Isolation

### Startup & Hardware Ownership

`cinderd` owns a single live GPU instance from startup until `SIGINT`/`SIGTERM`:

1. **Exclusive lockfile:** Validates `$CINDER_SOCKET` / `--socket` path length, then acquires an exclusive `flock` on `/tmp/cinderd.sock.lock` (`O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW` + `fstat()` regular-file/UID check) before contacting `TinyGPU server` so a second daemon cannot reset an active GPU. The lockfile is never unlinked on exit.
2. **GPU bring-up (`src/cinder_gpu_host.c`):** Installs the BAR0-trapping signal handler (`SIGSEGV`/`SIGBUS`/`SIGABRT`), initializes `tinygpu_bridge` (spawns `TinyGPU server`, creates the DART Slab Pool via `cinder_slab_pool_create()`, issues `CMD_RESET`, restores `PCI_COMMAND |= 0x07`), allocates `rt_device`, starts the `50 µs` IH-ring poller, disables display (`amdgpu.dc=0`), clears `PP_PCIE_DPM_MASK` (`0x4`) on `amdgpu_pp_feature_mask`, registers embedded firmware, and runs `linuxu_driver_bootstrap()`.
3. **Shared device facts & telemetry:** Initializes `cinderd_device` (`src/cinderd_device.c`, caching normalized `cinder_kfd_device_facts` for both Path 1 and Path 2) and opens the `rt_drm_info` telemetry reader.
4. **Socket accept loop:** Binds `/tmp/cinderd.sock` (`0600`, `FD_CLOEXEC`) and multiplexes client accepts with a non-blocking `FD_CLOEXEC` self-pipe signaled from `SIGINT`/`SIGTERM` for clean wakeup on macOS XNU.

### Per-Client Concurrency & Crash Isolation

- **Per-connection contexts:** Each client connection lazily creates at most one `rt_lx_client` (on first `CINDER_OP_LX_*`) and/or one `rt_kfd_session` (on first `CINDER_OP_HSA_*`), tagged with `LOCAL_PEERPID` and process name for `cinder-stat` diagnostics.
- **Non-blocking multiplexed RPC:** Each connection runs a dedicated reader/dispatcher thread; blocking ioctls (`WAIT_CS`, `WAIT_EVENTS`, `USERQ_WAIT`) execute on a bounded async worker pool while replies carry the caller's `req_id`.
- **Zero-leak teardown:** When a client exits or is killed (`SIGKILL`), `EOF`/`EPIPE` triggers `rt_lx_client_destroy()` and/or `rt_kfd_session_close()`, unmapping GPUVM entries, tearing down MES queues, and returning all suballocated GTT chunks to the DART Slab Pool with zero leaked DART mappings.

---

## 3. Zero-Copy DART Slab Pool & BAR Fault Trap

### DART Slab Pool (`src/cinder_slab_pool.h/.c`)

Stock `TinyGPU.app` does not expose `UnprepareDMA`/`FreeDMA`, so DMA allocations remain pinned until the client disconnects. To stay comfortably inside Apple Silicon's `~2,047 MiB` DART IOVA window:

- `cinder_slab_pool` manages persistent, `16 KiB`-aligned POSIX `MAP_SHARED` `shm_fd` slabs (`8 × 64 MiB = 512 MiB` initial, growable up to `16 × 64 MiB = 1 GiB`) via an injected backing adapter (`TinyGPU` `CMD_MAP_SYSMEM_FD` in production, `shm_open` in offline tests).
- **Lazy `SCM_RIGHTS` delivery:** Each `cinder_peer` tracks a `sent_slabs_mask`. Whenever a reply references a `slab_id` not yet delivered to that client, Cinder Wire v2 prepends a uniform **Slab Bundle** and attaches the corresponding `shm_fd`(s) via `SCM_RIGHTS`. Steady-state `mmap` calls pass zero file descriptors.
- **Contiguous multi-extent client mapping:** `rt_lx_mmap()` translates each `RT_LX_RANGE_CPU` extent into `(slab_id, slab_off, bytes)`. The client reserves one contiguous VA range (`PROT_NONE`) and maps each `16 KiB`-aligned extent into place via `MAP_SHARED | MAP_FIXED`, giving clients contiguous zero-copy access to multi-segment GTT buffers.

### BAR Access & ARM64 BAR Fault Trap (`src/cinder_bar_trap.h/.c`)

Apple Silicon maps PCIe BARs as Device memory, and `TinyGPU.app` serves BAR0/BAR2/BAR5 via MMIO RPC rather than `shm_fd`.

| Memory / Register Type | Mechanism |
|---|---|
| GTT BOs, AQL rings, `amd_queue_t`, `amd_signal_t`, kernargs | Direct `MAP_SHARED` DART slab `shm_fd` (`RT_LX_RANGE_CPU`, zero syscalls) |
| Bulk VRAM transfers | Direct SDMA GTT↔VRAM (`rt_kfd_bo_copy` / RADV transfer queue) |
| HSA queue doorbells (Path 2) | `CINDER_OP_HSA_QUEUE_KICK` (optional `NOREPLY`) |
| Linux KFD `mmap` of BAR2 doorbells / BAR5 HDP / CPU-mapped BAR0 | Mapped `PROT_NONE` and intercepted by the shared ARM64 `SIGSEGV`/`SIGBUS` BAR Fault Trap, decoding scalar, signed, atomic (`LDAR`/`STLR`/`LDAPR`), and NEON loads/stores into `CINDER_OP_LX_BAR_RW` (`NOREPLY` for writes, synchronous for reads) |

---

## 4. Cinder Wire v2 Protocol (`src/cinder_wire.h/.c`)

All client↔daemon RPC over `/tmp/cinderd.sock` shares one little-endian binary envelope (with optional `SCM_RIGHTS` ancillary fds):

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

Whenever `CINDER_FLAG_HAS_SLAB_FDS` is set, the payload begins with a uniform **Slab Bundle** prefix (`docs/adr/0001-uniform-slab-bundle-wire-v2.md`) pairing `SCM_RIGHTS` slab fds with `cinder_slab_desc[]`, followed by the opcode-specific reply payload.

### Opcode Surfaces

- **Path 1 — Linux-File DRM/KFD (`CINDER_OP_LX_*`) & Telemetry:**
  - `LX_IDENTITY`, `LX_OPEN`, `LX_CLOSE`, `LX_IOCTL` (sync/async), `LX_MMAP`, `LX_MMAP_COMMIT`, `LX_MUNMAP`, `LX_BAR_RW`, `LX_KFD_TOPOLOGY` (TLV KFD sysfs bundle), and `TELEMETRY` (`376 B` snapshot with 250 ms SMU cache for `cinder-stat`).
  - Client transport: `src/mlg_transport_cinder.c` implements `libmlg_drm`'s `struct mlg_transport`, serving Mesa RADV Vulkan (`libdrm_mlg`), `libamdf` / `loom-serve`, and `libhrx` (`libamdhip64.dylib`).
- **Path 2 — Native Compute / HSA (`CINDER_OP_HSA_*`):**
  - `HSA_INFO`, `SET_WINDOW`, `MEM_USAGE`, `HSA_BO_ALLOC`/`FREE`/`MAP_CPU`/`READ`/`WRITE`/`COPY`, `HSA_CODE_SYNC`, `HSA_QUEUE_CREATE`/`KICK`/`SERVICE`/`DESTROY`, `HSA_EVENT_CREATE`/`SET`/`WAIT`/`DESTROY`, `HSA_FAULT_QUERY`, `BAR_ENABLE`.
  - Client transport: `src/transport_cinder.cpp` implements `mac_hsa::Connection` for `libhsa-runtime64.dylib`.

---

## 5. Zero-Copy Metal ↔ R9700 Fabric (`libcinder_metal`)

To share activations, tokens, and KV/recurrent state between Apple Silicon Metal 4 and the AMD R9700 without modifying `TinyGPU.app` or introducing host copies:

- **`src/cinder_metal.h/.mm` (`build/metal/libcinder_metal.dylib`):** Wraps `16 KiB`-aligned Cinder DART `MAP_SHARED` GTT slabs (allocated via HIP `hipHostMallocMapped` or HSA fine-grained host pools through header-only `src/cinder_metal_hip.h` / `src/cinder_metal_hsa.h`) directly into zero-copy `MTLBuffer` objects using `newBufferWithBytesNoCopy:MTLResourceStorageModeShared`. Strict `@autoreleasepool` release-before-free teardown ensures Metal never holds a dangling mapping after GTT free.
- **`src/cinder_metal_ring.h/.c`:** Dependency-free C11 N-slot (`1..16`) cross-GPU FIFO ring with explicit slot ownership states and ARM64 outer-shareable memory barriers (`dmb oshst` / `dmb oshld`), supporting both low-latency drafter/target ping-pong and overlapped multi-slot prefill/MoE streaming.

---

## 6. Dual-GPU Inference Engine (`engine/`)

The inference stack compiles into `build/cinder-infer` (CLI), `build/cinder-serve` (OpenAI HTTP/SSE server), `build/engine/metal_ops.metallib` (Metal 3.1 MSL), `build/engine/metal4_ops.metallib` (Metal 4 `mpp::tensor_ops::matmul2d` companion library for Apple Silicon Neural Accelerators), and `build/engine/r9700_ops.hsaco` (R9700 `gfx1201` HIP 7).

### 6.1 Weight Loading & Format Encapsulation

Weight loading and quantized dispatch follow the binding contract in [docs/adr/0002-weight-format-encapsulation-contract.md](adr/0002-weight-format-encapsulation-contract.md) (mechanically enforced by `make check-format-seams`):

- **`ModelStore` (`engine/model_store.{h,cpp}`):** Unified checkpoint interface with format detection strictly in `open_model_store()`. Implemented by `GgufFile` (single/multi-shard GGUF), `MlxSafetensorsStore` (native zero-copy 3-plane MLX Affine safetensors), `Fp8SafetensorsStore` (`engine/fp8_safetensors.{h,cpp}`, native zero-copy 2-plane Hugging Face FP8 E4M3FN `WeightFormat::Fp8Block2D` supporting 2D block-scaled `weight_scale_inv`, per-channel/per-tensor `weight_scale`, and dynamic FP32 activations), `Fp4SafetensorsStore` (`engine/fp4_safetensors.{h,cpp}`, native zero-copy 2–4-plane `WeightFormat::Fp4` selected by `quant_method` `nvfp4` / `mxfp4` or `modelopt` with an `NVFP4` `quant_algo` in `config.json` / `quantization_config.json`), and `Exl3SafetensorsStore` (`engine/exl3_safetensors.{h,cpp}`, native zero-copy 3-plane ExLlamaV3 `WeightFormat::Exl3` supporting circular `I16` trellis bitstreams, all 3 procedural codebooks `3inst`/`mcg`/`mul1`, integer `1..8` bpw + half-bit `1.5`/`2.5`/`3.5` bpw `mul1`, `suh`/`svh` plus legacy bit-packed `su`/`sv` unpacking, padded `N_pad` via `PlaneLayout::Tiled2D`, and native 4D or stacked per-expert MoE tensors) — all four safetensors loaders compose shared `SafetensorsHfArchive` in `engine/safetensors_hf.{h,cpp}` (which also sets `ModelConfig::ssm_v_head_interleaved = true` so Gated DeltaNet uses native HuggingFace `[k_heads, repeat]` head pairing on safetensors while GGUF preserves `[repeat, k_heads]` tiled pairing).
- **Native FP4 (`WeightFormat::Fp4`, `engine/quant_fp4.{h,cpp}`, `engine/fp4_safetensors.{h,cpp}`):** 2–4-plane zero-copy bundles of packed FP4 `E2M1` nibbles (`RowMajor` `U8`, low nibble = even column) with `Tiled2D` block scales — ModelOpt / Hugging Face NVFP4 uses block-16 `F8E4M3` scales plus an `F32` `weight_scale_2` global scale (scalar or per-expert) and an optional `F32` `input_scale` calibration plane that is validated but never folded into dequantized weights, and OCP MXFP4 uses block-32 `E8M0` scales. The loader validates scale NaNs and plane geometry, and row/expert slicing stays O(1). Execution handlers are `QuantCpuOps` (CPU FP32 oracle), `MetalQuantOps` (`engine/metal_quant_fp4.{h,mm}`, `engine/kernels/quant_fp4.metal`: Metal 3.1 GEMV, scalar GEMM, `simdgroup_matrix` MMA, MoE decode, and grouped MoE MMA; `engine/kernels/metal4_quant_fp4.metal`: Metal 4 MPP dense and grouped MoE), and `HipQuantOps` (`engine/hip_quant_fp4.{h,cpp}`, `engine/kernels/quant_fp4.hip`: R9700 `gfx1201` Wave32 GEMV and WMMA dense and grouped MoE). This is distinct from upstream GGML `GgmlType::NVFP4` (GGUF, 64-element blocks with `UE4M3` sub-scales, `inkling2_loop` only), which remains a pure GGUF type.
- **`WeightBundle` & `PlaneLayout` (`engine/model_config.h`, `engine/quant_format.{h,cpp}`):** Multi-plane weight descriptor (up to `4` typed planes per tensor) supporting `RowMajor`, `Tiled2D` (with `tile_r`/`tile_k`/`tile_row_phase` for arbitrary row slicing), `InputVec`, `OutputVec`, and `OpaqueBlob` layouts, layout-aware span/slice helpers (`weight_plane_*_span()`), and multi-plane VRAM budgeting (`TensorView::total_nbytes()`). `GgmlType` stays strictly pure GGUF.
- **`ModelWeightManifest` (`engine/model_weight_manifest.{h,cpp}`):** Zero-copy semantic resolver between `ModelStore` and backends handling tensor alias resolution, fused-vs-split layouts, shape/type invariants, and derived layer/MTP metadata.
- **Per-Backend Quant Registries & Modular Kernels:**
  - CPU: `QuantCpuOps` (`engine/quant_format.{h,cpp}`, `engine/quant_fp4.{h,cpp}`, `engine/quant_exl3.{h,cpp}`)
  - Metal 3.1 / Metal 4: `MetalQuantOps` / `MetalQuantRegistry` (`engine/metal_quant_ops.{h,mm}`, `engine/metal_quant_fp4.{h,mm}`, `engine/metal_quant_exl3.{h,mm}`) + `engine/kernels/{metal_common,metal_mma,metal_flash_attn,metal_deltanet_chunk,inkling2_ops,quant_ggml,quant_mlx,quant_fp8,quant_fp4,quant_exl3}.metal` + Metal 4 companion `engine/kernels/metal4_{ops,mpp,quant_ggml,quant_mlx,quant_fp8,quant_fp4,quant_exl3}.metal`
  - R9700 HIP 7: `HipQuantOps` / `HipQuantRegistry` + `HipQuantDeviceOps` (`engine/hip_quant_ops.{h,cpp}`, `engine/hip_quant_fp4.{h,cpp}`, `engine/hip_quant_exl3.{h,cpp}`) + `engine/kernels/{hip_common,hip_wmma,hip_flash_attn,hip_deltanet_chunk,inkling2_ops,quant_ggml,quant_mlx,quant_fp8,quant_fp4,quant_exl3}.hip`
### 6.2 Symmetric Backends & State Management

- **`ComputeBackend` (`engine/backend.h`):** Implemented symmetrically by `CpuRefBackend` (FP32 reference oracle), `MetalBackend` (Metal 4 MSL, single `MTLCommandBuffer` per layer range), and `HipBackend` (`dlopen` `libamdhip64.dylib` + `r9700_ops.hsaco`, async `hipStreamNonBlocking`, zero PCIe atomics).
- **`KvBlockPool` (`engine/kv_block_pool.{h,cpp}`):** Paged KV allocator (`block_size = 16`, head-major `[num_blocks, n_kv_heads, 16, row_bytes]`) supporting independent `F16`/`Q8_0`/`Q4_0` K/V quantization, content-addressed SplitMix64 immutable full-block CoW prefix sharing with exact 16-token verification, O(1) warm-block LRU eviction, atomic multi-slot batch reservation (`-ENOSPC` with zero partial mutation), and dirty block-table ranges for minimal GPU sync. `deepseek2` (§6.6) caches one compressed latent row per token (`n_kv_heads = 1`, K plane only) in the same pool.
- **`BackendStateCoordinator` (`engine/backend_state_coordinator.{h,cpp}`):** Owns `KvBlockPool` lifecycle, CoW write-guards, `StateSnapshot` v2 framing, and `PrefillDecode` layer-state export/import above the `DeviceStateAdapter` seam using single-batch device transfers.
- **Hardware Matrix-Core GEMM & Token-Grouped MoE Prefill (`--matmul-path auto|scalar|wmma|mpp`):** Prefill-sized matmuls (`n_tokens >= kWmmaMinTokens`) across all pure GGUF types (including `NVFP4` on `inkling2_loop`), all 6 MLX Affine variants, `Fp8Block2D`, `Fp4` (NVFP4 / MXFP4), and `Exl3` (fused on-chip 128-point Sylvester FWHT on input activations and pre-epilogue accumulators with on-the-fly circular trellis decoding — zero weight dequantization into device scratch) use shape-aware `MatmulPath::Auto` routing across Scalar, Metal 3.1 `simdgroup_matrix`, Metal 4 `mpp::tensor_ops::matmul2d`, and R9700 `gfx1201` Wave32 `v_wmma_f32_16x16x16_{f16,bf16,fp8_fp8}` (including native 2×-rate FP8×FP8 WMMA for block-scaled FP8; `GgmlType::F32` stays on exact FP32 scalar to preserve MoE router precision, while explicit `scalar`/`wmma`/`mpp` flags preserve fixed thresholds). MoE prefill uses zero-sync, atomic-free token grouping (`engine/moe_grouping.h`, indirect dispatch on Metal and tile-bounded grids on HIP). Verified by the Layer 2 exactness and microbenchmark harness (`tests/test_engine_kernel_gate.mm`, `make exact-gate`, `make perf-gate`): EXL3 reaches up to `21.7×–22.4×` Metal 4 MPP speedup (`17.4 TFLOP/s` at `4.00bpw mcg 4096×4096 M=512`) and `20.8×–21.6×` R9700 WMMA speedup (`13.7 TFLOP/s` at `4.00bpw mcg 4096×12288 M=128`) over scalar GEMV, with `318/318` Metal 4 and `213/213` R9700 HIP exactness gate checks passing and byte-identical greedy decode across `single-metal`, `single-hip`, `layer-split`, and `expert-split` on `Qwen3.5-9B-exl3` (`4.00bpw`) and `Qwen3.5-35B-A3B-exl3` (`3.00bpw`).
- **EXL3 Decode & FP8 WMMA Kernel Optimizations (`quant_exl3.{metal,hip}`, `quant_fp8.hip`, `hip_wmma.hip`):**
  - **Metal (`engine/metal_quant_exl3.mm`, `engine/kernels/quant_exl3.metal`, `metal4_quant_exl3.metal`):** Coalesced 32-lane `simd_shuffle` `dq8` tile staging with 64-bit register shift-window decoding across dense GEMV, MoE decode, Metal 3.1 MMA, and Metal 4 MPP; function-constant `(halves, codebook)` specialization backed by a lazy thread-safe PSO cache (with negative caching of failed specializations) plus generic fallback; 2-barrier SIMD FWHT on single-pass decode and zero-barrier in-register SIMD FWHT in Split-K reductions; and deterministic 2-pass Split-K dense GEMV, Split-K MoE gate+up SwiGLU, and `top_k`-parallel + Split-K MoE down kernels backed by private scratch.
  - **R9700 HIP (`engine/hip_quant_exl3.cpp`, `engine/kernels/quant_exl3.hip`, `quant_fp8.hip`, `hip_wmma.hip`, `hip_common.hip`):** ADR 0002-compliant `wave32_shfl` cross-lane helpers (`hip_common.hip`); coalesced 32-lane Wave32 `dq8` register staging with compile-time `(halves, codebook)` specialization for the four hot combos (`4bpw mcg`, `3bpw mcg`, `2.5bpw mul1`, `2bpw mcg`) plus generic fallback; deterministic 2-pass Split-K dense GEMV (`matmul_exl3_gemv_splitk` + `matmul_exl3_splitk_reduce`) and `top_k`-parallel + Split-K MoE down (`moe_down_exl3_partial` + `moe_down_exl3_reduce`) backed by a bounded 4 MiB pre-allocated scratch pool via `HipQuantDeviceOps` with clean single-pass fallback; and `gfx1201` hardware `v_cvt_pk_fp8_f32` packing (clamped to `[-448, 448]`) with single-pass `block_k == 128` register amax and 4-subtile LDS staging across dense and grouped-MoE FP8 WMMA.
- **Tiled Paged FlashAttention Prefill (`engine/kernels/metal_flash_attn.metal`, `engine/kernels/hip_flash_attn.hip`):** Single-sequence (`!is_batched`) prefill of `n_tokens >= 16` with `head_dim ∈ {64, 128, 256}` on any non-`scalar` matmul path dispatches `gqa_attention_paged_flash_d{64,128,256}` instead of one-query-token-per-threadgroup `gqa_attention_paged`. Each threadgroup/workgroup owns one head and a query tile (32 rows on Metal, 64 rows on R9700) and streams the paged KV prefix in 16-key tiles that map 1:1 onto physical `KvBlockPool` blocks, so each KV block is read once per query tile. All `F16`/`Q8_0`/`Q4_0` K/V pairs run in a single kernel body via on-the-fly dequantization, causal masking holds for any `pos_base >= 0` (query `t` attends `[0, pos_base + t]`), and the optional `sigmoid(gate)` output-gate epilogue is fused. Matrix products use FP16 operands with FP32 accumulation and an exact FP32 online softmax on Metal `simdgroup_matrix` and R9700 `gfx1201` Wave32 `v_wmma_f32_16x16x16_f16`, with static threadgroup/LDS memory only and zero atomics. Batched, `n_tokens < 16`, and decode paths keep `gqa_attention_paged` / Split-K FlashDecoding.
- **2-Stage On-Chip-State Chunked WY Gated DeltaNet Prefill (`engine/kernels/metal_deltanet_chunk.metal`, `engine/kernels/hip_deltanet_chunk.hip`):** Single-sequence prefill of `n_tokens >= 32` on a non-`scalar` matmul path replaces the token-by-token Gated DeltaNet recurrence with chunks of `C = 32` tokens when `k_dim ∈ {64, 128}`, `v_dim % 32 == 0` and `v_dim <= 256`. Stage 1 (`deltanet_chunk_wy_prep`) L2-normalizes Q/K, builds the cumulative log-decay, and computes the exact WY inverse `A = (I + T)^-1` plus the WY factors `W` and `U`; stage 2 (`deltanet_chunk_state_out_k{64,128}`) keeps the FP32 recurrent state tile `S[k_dim × 32]` on-chip across all chunks while matrix-core MMA (Metal `simdgroup_matrix`, R9700 Wave32 WMMA) computes `V_new = U - W S`, the causal intra-chunk term, `Y_raw`, and the state update; `deltanet_rms_norm_gate` applies per-head RMSNorm and the SiLU/Sigmoid gate. Intermediates live in six bounded head-major FP32 scratch buffers (`dn_q_norm`, `dn_k_norm`, `dn_w`, `dn_u`, `dn_y_raw`, `dn_g_cum`), sized by `deltanet_chunk_scratch_bytes()` and charged to the scheduler scratch budget. Backends allocate them only when `dn_chunk_scratch_wanted()` holds: `--matmul-path scalar` skips the allocation and forces the step-by-step recurrence, as do `record_history` (MTP / speculative snapshots), batched, and `n_tokens < 32` prefill.
- **Stage 1B Prefill Contracts (`engine/prefill_kernels.h`):** Zero-GPU-dependency header shared by the scheduler, both backends, and the tests: `flash_attn_prefill_eligible`, `deltanet_chunk_dims_eligible`, `deltanet_chunk_prefill_eligible`, `deltanet_chunk_scratch_bytes`, and the FP32 CPU reference `deltanet_chunk_wy_ref_cpu`. `make test-engine-prefill-math` verifies eligibility boundaries, 64-bit-safe scratch sizing, and the Chunked WY reference against the step-by-step recurrence (`y_out` and final state). The Layer 2 kernel gate adds `--format attn` and `--format deltanet` end-to-end exactness and microbenchmark suites across scalar / WMMA / MPP paths (e.g. `./build/test_engine_kernel_gate --backend all --mode both --format attn` for Metal + R9700 HIP, and covered on Metal by `make exact-gate` / `make perf-gate`); `make test-engine-hip-mock` asserts the HIP launch geometry and scratch gating.
- **Adaptive Split-K FlashDecoding:** Single-pass `gqa_attention_paged` handles short sequences (`< 512`), while long contexts (`>= 512`) automatically dispatch 2-pass Split-K FlashDecoding (`gqa_attention_paged_splitk` + `gqa_splitk_reduce`) across both Metal 4 and R9700 `gfx1201`.
- **`PrefixCache` (`engine/prefix_cache.{h,cpp}`):** Bounded LRU host-RAM cache of serialized v2 `StateSnapshot`s (KV + Gated DeltaNet + PLE + QSA + MTP state, `0`-byte DART pressure) paired with in-VRAM CoW block pinning (`skip_kv_blocks`) to avoid redundant H2D KV copies.

### 6.3 Execution Engine & HTTP Server

- **`DualGpuEngine` (`engine/scheduler.{h,cpp}`, `engine/scheduler_exec.cpp`):** Drives both synchronous CLI generation and `1..16`-slot iteration-level continuous batching through one loop across all 6 execution modes:
  - `single-cpu`, `single-metal`, `single-hip`
  - `layer-split` (VRAM-aware asymmetric split with 4-slot ring pipelined prefill and zero-copy decode handoff)
  - `expert-split` (heterogeneous trunk + routed-expert split across Apple Silicon and R9700)
  - `prefill-decode` (4-slot ring hybrid KV + recurrent state streaming)
  - `speculative` (external drafter or embedded/standalone native MTP with `K+1` zero-replay recurrent state ring; automatically switches to batched target decode when concurrency `>= 2` and resumes speculative decoding when idle)
  - `inkling2_loop` runs `single-cpu`, `single-metal`, `single-hip`, `expert-split`, and visit-aware `layer-split` (§6.5); `speculative` and `prefill-decode` return `-ENOTSUP` for it.
  - `deepseek2` (DeepSeek-family Multi-head Latent Attention, §6.6) runs every mode above, including native MTP from the embedded block or a standalone `--mtp-model`.
  - Includes chunked prefill interleaving, watermark-gated admission (`kDecodeHeadroomBlocks = 2`), atomic dual-backend block reservation with graceful host-RAM preemption, and mid-stream cancellation.
- **`CinderServer` (`engine/server.{h,cpp}`, `engine/serve_main.cpp`):** Zero-dependency HTTP/1.1 + SSE server exposing `/health`, `/v1/models`, `/v1/chat/completions` (`<think>` reasoning parsing, `include_usage`, tool calling, structured outputs), `/v1/completions`, `/v1/status`, and Prometheus `/metrics` with clean `SIGTERM` drain.

### 6.4 Tool Calling & Grammar-Constrained Decoding

- **Chat templates (`engine/tokenizer.{h,cpp}`):** `Tokenizer::render_messages()` renders tool definitions, assistant `tool_calls`, and `tool` results in each family's native format (Hermes JSON for `qwen2` / `qwen3`, Qwen XML for `qwen35` / `qwen35moe` / `qwen4exp`, Llama 3.x JSON, and Inkling 2's `<|message_system|>tool_declare<|content_xml|>` declaration with `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>` calls and `<|message_tool|>NAME` results) as segments. Trusted template text is encoded with special-token matching, while client-controlled text (content, tool schemas, arguments) never is. Tool schemas use an insertion-ordered, Python `json.dumps`-compatible writer (`engine/json.{h,cpp}`), so prompts match the Hugging Face `tojson` output byte for byte; Inkling 2's template sorts keys instead (declarations at every level, call arguments at the top level only) and writes compact separators.
- **Tool-call contracts (`engine/tool_call.{h,cpp}`):** `tools` / `tool_choice` validation, an incremental output parser that splits post-reasoning content into text and `tool_calls` (holding back partial tags and falling back to text for malformed blocks), and grammars that force one or more calls for `tool_choice: "required"` or a named function. The Inkling 2 parser recognizes a call by its `<|message_model|>` header (a function name followed by `<|content_invoke_tool_json|>`), ends the payload where its JSON object closes rather than at the first `<|end_message|>`, and leaves every other message (text, thinking) in the content as written. The Inkling 2 grammar is the template's exact framing around the schema-constrained arguments object, with parallel calls back to back; its three framing tokens are not control tokens (`Tokenizer::is_control_token()`), so the token trie admits them as single tokens.
- **Grammar engine (`engine/grammar.{h,cpp}`):** A byte-level context-free grammar (byte sets, counted repetitions, "text until pattern" automata, rule references) compiled from JSON Schema or tool definitions. The recognizer keeps persistent graph-structured stacks with tail-call elimination and reuses preallocated buffers, so the per-token path allocates nothing in steady state. Token masks walk a per-tokenizer byte trie shared by all requests and prune dead branches. Inside strings and free text, a cached per-byte-set table covers every token that stays in the set, and the walk resumes only at the edges that leave it. Masks take tens of microseconds on 150k–250k-token vocabularies. JSON whitespace gaps and number digit runs are bounded, so constrained output cannot loop on them.
- **JSON Schema subset:** Beyond structural keywords (`type`, `properties` / `required` / `additionalProperties`, `items` / `prefixItems`, `enum` / `const`, `anyOf` / `oneOf` / `allOf`, local `$ref`), the compiler lowers `pattern` through a bounded ECMA-262 regular-subset compiler (AST → Thompson NFA capped at 512 states → subset-construction DFA capped at 256 states → grammar rules, with JSON-string and raw-byte modes and optional `minLength` / `maxLength` DFA intersection; backreferences, lookarounds, and `\b` / `\B` return `-ENOTSUP`, and cap overflows return `-E2BIG`), exact fixed-decimal `number` bounds with `exclusiveMinimum` / `exclusiveMaximum` (Draft-04 boolean and Draft-07+ numeric forms, up to 12 fractional digits), bounded rational/decimal `multipleOf` (`p / 10^s`, `p <= 1000`, `s <= 6`) through a modulo-`p` digit-remainder DFA, `propertyNames`, `patternProperties` (up to 8 patterns), `minProperties` / `maxProperties` (`0..32`), `dependentRequired` (up to 16 participating properties), `contains` / `minContains` / `maxContains` (`0..16`) through a pruned length / match-count DP, and discriminated `if` / `then` / `else`. `uniqueItems: true`, `not`, `dependentSchemas`, and `unevaluated*` remain rejected. Qwen XML tool parameters accept a raw UTF-8 / ASCII `pattern` (with `minLength` / `maxLength`) that can never contain the closing `</parameter>` tag.
- **Decode-loop integration (`engine/token_constraint.h`, `engine/scheduler_exec.cpp`):** Each request may carry a `TokenConstraint`. Before sampling, the engine masks the request's host logits row: EOS is allowed only when the grammar accepts, and control tokens never are. It then advances the constraint with the sampled token. State is per request, so it is safe across batched slots, moves with the request through preemption, and is released with it on completion or cancellation. Constrained requests decode on the batched path because speculative drafts are not grammar-masked. With reasoning enabled, the grammar root admits one optional `<think>…</think>` block before the answer, so models that skip the block are still constrained. The matcher keeps at most 1024 parse states per step. When a grammar is compiled, positions whose own fan-out exceeds that are rejected, and so are `anyOf` unions whose branches' entry fan-outs sum past it; enum literals compile to prefix-shared trees. Branches that share a long prefix can still overflow during decoding: the constraint then fails safe to EOS and the server reports an error (`500`, or a stream that ends without `[DONE]`) rather than an empty answer.

### 6.5 Inkling 2 Mini Looped-Transformer Architecture (`inkling2_loop`)

- **Shared model contract (`engine/inkling2_model.{h,cpp}`):** Format-agnostic `ArchKind::Inkling2Loop` loader and `inkling2_visit_schedule()` expanding a checkpoint into `prelude` + `loop_passes × shared-weight core` + `coda` (48 visits on Inkling 2 Mini; capped at 4096), resolving every matrix as a `TensorView` without inspecting weight formats while rejecting unsupported scaled-NVFP4 companions and oversized schedules. `engine/tokenizer.{h,cpp}` adds the `o200k` pre-tokenizer with whole-token lookup and the Inkling 2 chat template.
- **GGML `NVFP4` & fused SiTU MoE kernels (`engine/ggml_dequant.{h,cpp}`, `engine/kernels/quant_ggml.{metal,hip}`, `metal4_quant_ggml.metal`):** Adds upstream GGML `NVFP4` (`GgmlType::NVFP4`, ID 40, 64-element blocks with UE4M3 sub-scales; accepted only on `inkling2_loop` checkpoints) across CPU, Metal 4, and R9700 HIP 7 (dense matmul, embedding, MoE gate/up and down, and matrix-core variants), plus an optional fused softcapped SiTU gate+up MoE dispatch entry across all pure GGML types (other weight formats leave it unset and return `-ENOTSUP`). Chunks of `>= kMoeGroupMinTokens` (`8`) tokens on the matrix-core path instead run token-grouped SiTU gate+up (`moe_grouped_gate_up_situ_*` on Metal 3.1 MMA, Metal 4 MPP, and R9700 Wave32 WMMA across all 12 GGML types) plus grouped down kernels behind a per-layer veto, with exact CPU parity.
- **Symmetric backends (`engine/inkling2_cpu.cpp`, `engine/inkling2_metal.mm`, `engine/inkling2_hip.cpp`, `engine/kernels/inkling2_ops.{metal,hip}`):** Implement the full looped forward (attention-residual depth mixing, cross-pass `Q`/`K`/`V`/`FFN` message controllers normalized with model `rms_eps`, dynamic/static short convolutions, sliding-window and full relative-bias + sink attention without RoPE over per-visit paged KV (`F16` / `Q8_0` / `Q4_0`, K and V independent; on CPU, Metal and HIP sliding layers ring over private blocks while full layers share a copy-on-write block pool with prefix caching), sigmoid-routed MoE with per-expert scales and softcapped SiTU, and softcapped output head) with chunked prefill and multi-slot batched decode; on HIP, `Inkling2HipBackend` isolates `HipQuantDeviceOps` registry-owned device tables in a dedicated `registry_pool_` freed only after handler `reset()` so they survive model reloads. `DualGpuEngine` routes every supported mode to `create_inkling2_{cpu,metal,hip}_backend()`. CPU reference and Metal 4 parity are hardware-verified (`make test-engine-inkling2`, `make test-engine-inkling2-metal`); R9700 HIP is compile- and mock-HIP verified (`make engine-hsaco`, `make test-engine-inkling2-hip-mock`) pending live R9700 verification.
- **Dual-device execution (`engine/scheduler.cpp`, `engine/scheduler_exec.cpp`):** `expert-split` keeps the full non-expert trunk plus a local expert slice on the primary backend and loads an `experts_only` remote slice on the secondary, running the whole `Inkling2Params::n_visits()` schedule through `run_layer_split_moe_{begin_slot,begin_batched,local,finish}` and `run_moe_experts_from_shared` over a shared slab carrying the `MoeRouteHeader` and FFN activations. `layer-split` plans visit segments with `inkling2_plan_layer_split_segments()` (auto-split prefers a clean `loop_start` or `loop_end` boundary when VRAM budgets allow, and arbitrary mid-core cuts are supported), moves `Inkling2BoundaryState` (an `Inkling2BoundaryHeader`-validated hidden state `x`, the depth block states, and the optional prelude residual and loop bank, FP32 or FP16 wire format) through the shared slab via `write_hidden_to_shared` / `read_hidden_from_shared`, and computes final logits on the backend that owns the terminal visit. `speculative` and `prefill-decode` return `-ENOTSUP`. CPU+CPU, Metal+CPU, and CPU+Metal splits are parity-tested against `SingleCpu` (auto-split, `loop_start`, `loop_end`, mid-core, chunked prefill, decode, and batched multi-slot); the R9700 split primitives are mock-HIP verified.
- **Inkling 2 performance path:** Per-visit launch fusion folds the depth-mix RMSNorm into `ink2_mix` (when no messages are pending), copies the loop bank in one `ink2_copy_bank` launch, and commits single-token K/V inside `ink2_qkrv_kv_commit`; Metal and HIP both keep scalar decode numerically identical. `Inkling2HipBackend::upload_raw()` streams every weight plane to the R9700 in synchronized `hipMemcpyAsync` chunks of at most 128 MiB so planes above 256 MiB stay inside Apple's DART staging window, draining the stream and leaking nothing on a failed chunk.

### 6.6 DeepSeek-Family Multi-head Latent Attention (`deepseek2`)

- **Shared model contract (`engine/mla_model.{h,cpp}`):** Format-agnostic `ArchKind::DeepSeekMla` loader for GGUF `deepseek2` and Hugging Face / MLX `deepseek_v2`, `deepseek_v3`, `kimi_k2`, `glm4_moe_lite` (and `glm4_moe` when its config carries `kv_lora_rank`), covering DeepSeek-V2/V3/R1, GLM-4.7-Flash, and Kimi-K2: LoRA or full Q projections, YaRN RoPE (interleaved or NeoX) or NoPE, `noaux_tc` sigmoid and V2 softmax group-limited routing with shared experts and leading dense layers, clamped SwiGLU, and an embedded or standalone MTP block. Every matrix resolves as a `TensorView` through `ModelWeightManifest` without inspecting weight formats (mlx-lm pre-split `embed_q` / `unembed_out` included), so every ADR 0002 format runs.
- **Compressed latent KV and absorbed attention:** The cache holds one `[c_kv | k_pe]` row per token and layer (`kv_lora_rank + qk_rope_head_dim` elements, `n_kv_heads = 1`, no V plane). `--kv-type-k` (`F16` / `Q8_0` / `Q4_0`) is validated against that row width and `--kv-type-v` is ignored, so CoW prefix sharing, host `StateSnapshot`s, batched slots, and `prefill-decode` layer-state transfer all carry latent rows. Calls of fewer than `kMlaDecompressMinTokens` (`8`) tokens (decode, batched decode, the Scalar path, MTP) run absorbed attention that reads only the compressed rows; larger single-sequence calls on a matrix-core path decompress the prefix through `kv_b` and run asymmetric `qk_dim != v_dim` FlashAttention. Both formulations compute the same function and are tested against each other and a double-precision textbook oracle.
- **Symmetric backends (`engine/backend_cpu.cpp`, `engine/backend_metal.mm` + `engine/kernels/mla_ops.metal`, `engine/backend_hip.cpp` + `engine/kernels/mla_ops.hip`):** The CPU backend is the FP32 reference. Metal keeps `kv_b` (or split `k_b` / `v_b`) as one FP16 absorbed-weight cache and HIP as one dense FP32 matrix. Geometry beyond a kernel limit (for example `kv_lora_rank > 512` on Metal) is refused with `-ENOTSUP` at model load.
- **Dual-device execution and VRAM sizing (`engine/scheduler.cpp`, `engine/scheduler_exec.cpp`):** `layer-split`, `expert-split` (experts-only workers skip the leading dense layers), `prefill-decode` (one latent K row per token per layer on the wire), and native-MTP `speculative` reuse the architecture-agnostic execution paths; an attention-only target needs no recurrent-state ring, so speculation is zero-replay. Placement models the MLA footprint instead of the generic grouped-query one: `estimate_layer_bytes()` charges the dense FP32 absorbed `kv_b` that the HIP backend uploads in place of the stored `kv_b` (or `k_b` / `v_b`) bytes, `kv_pool_token_bytes()` charges one K-only latent row, and `estimate_mla_attention_scratch_bytes()` mirrors the HIP MLA scratch (query and latent rows, Split-K partials, and the 192 MiB decompressed-prefill buffer on matrix-core paths). These feed `--split-layer` / `--expert-ratio` auto resolution and `--kv-pool-tokens auto`.
- **Verification:** `make test-engine-mla` (also in the ASan CPU lane) runs every mode against single-device CPU and the textbook oracle, including pooled embeddings, batched slots, CoW prefix sharing, MTP snapshots, and the placement-sizing windows; `make test-engine-mla-metal` repeats the topologies with Metal 4 + CPU device pairs. R9700 HIP placement is covered by the sizing unit tests and the HIP backend by the mock-HIP suite; live R9700 runs are pending.

---

## 7. Unified Native CLI & Relocatable Packaging

### Executable-Relative Prefix Resolution (`src/cli/cinder_paths.{h,cpp}`)

`bin/cinder` is a standalone C++20 binary with zero external runtime dependencies (reusing `engine/json.{h,cpp}` and `src/cinder_wire.{h,c}`). On startup it resolves its canonical binary location via `_NSGetExecutablePath()` + `realpath()` and operates identically in both modes:

- **Installed prefix (`LayoutMode::Installed`):** Detected when the canonical binary resides in `<prefix>/bin/cinder` alongside `libexec/cinder/` or `share/cinder/`.
- **In-tree checkout (`LayoutMode::InTree`):** Detected when invoked from `build/cinder` inside a source repository, resolving sibling build artifacts under `build/`.

```text
<prefix>/                                 # Default: ~/.local/cinder (or $CINDER_HOME)
├── bin/cinder                            # Native C++20 CLI (symlinked at ~/.local/bin/cinder)
├── libexec/cinder/                       # Helper binaries (cinderd, cinder-stat, cinder-infer,
│                                         #   cinder-serve, optional hrx-info / loom-serve / llama-*)
├── lib/                                  # Relocated @rpath dylibs (libcinder_metal.dylib,
│                                         #   libmlg_drm.dylib, libdrm_mlg.dylib, libamdhip64.dylib, ...)
├── share/cinder/
│   ├── VERSION                           # Installed version string
│   ├── install.json                      # Tracked runtimes, owned files, and optional source_root
│   ├── metal_ops.metallib                # Precompiled Metal 3.1 inference kernels
│   ├── metal4_ops.metallib               # Precompiled Metal 4 MPP companion kernels
│   ├── r9700_ops.hsaco                   # Precompiled gfx1201 inference kernels
│   └── rocm-sysroot/opt/rocm-7.0.0/      # Device headers, bitcode, and hipcc shim (`cinder hipcc`)
└── share/vulkan/icd.d/radeon_icd.json    # Relocatable ICD (`../../../lib/libvulkan_radeon.dylib`)
```

### Relocatability, Manifest Ownership & Distribution

- **Mach-O relocation (`scripts/install-prefix.sh`):** Strips build-tree `LC_RPATH` entries, rewrites staged library dependencies to `@rpath/<name>` with `@loader_path` (dylibs) or `@executable_path/../../lib` (`libexec/cinder/`), ad-hoc re-signs modified Mach-O binaries (`codesign --force --sign -`), and verifies via `otool -L` and `otool -l` that no build-tree or foreign host paths remain. `engine/backend_hip.cpp` searches executable-relative `../../lib/libamdhip64.dylib` and `../../share/cinder/r9700_ops.hsaco` ahead of in-tree paths.
- **Mode-aware `cinderd` policy (`src/cli/cinder_daemon_check.{h,cpp}`):** `cinder serve`, `cinder chat`, `cinder infer`, and `cinder service install` inspect `--mode` and GPU placement flags so `single-metal` and `single-cpu` execute without requiring `cinderd`, while HIP/hybrid topologies fail fast with actionable remediation if `cinderd` is unreachable.
- **Model cache & streaming chat (`src/cli/cinder_models.{h,cpp}`, `src/cli/cinder_chat.{h,cpp}`):** `cinder pull` downloads GGUF or safetensors (MLX Affine / FP8 / EXL3) models from Hugging Face into `~/.cache/cinder/models` (or `$CINDER_MODELS_DIR`) using resumable `.part` transfers, `0600` temp auth header files, `/usr/bin/shasum -a 256` LFS verification, and atomic `cinder-model.json` commits. `cinder chat` speaks HTTP/1.1 + chunked SSE directly over POSIX sockets, isolating managed `cinder-serve` subprocesses in their own process group (`setpgid`) so Ctrl-C cancels streaming without terminating the server.
- **Services, optional runtimes & releases (`src/cli/cinder_service.{h,cpp}`, `src/cli/cinder_runtime.{h,cpp}`, `packaging/homebrew/cinder.rb.in`):** `cinder service` manages `~/Library/LaunchAgents/com.cinder.*.plist` and `~/Library/Logs/Cinder/`; `cinder runtime` adds or safely removes optional runtimes using `install.json` (preserving shared dylibs and rejecting traversal/symlink-escape paths); and `make dist` generates clean release archives (`cinder-<ver>-macos-arm64.tar.gz`, omitting `source_root`) with `SHA256SUMS`.
- **CI & release workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, `scripts/render-homebrew-formula.sh`):** `ci.yml` runs on a GitHub-hosted macOS `arm64` runner for every push and pull request to `main`: `make check-format-seams`, `make cli`, the headless `make test-asan-cpu` suite (`make test-asan` adds the Metal ASan suites and needs a Metal GPU), and `make test-cinder-install`. `release.yml` runs on `vX.Y.Z` tags or manual dispatch (`dry_run` defaults to on): it builds the macOS `arm64` archive (optionally with the HIP 7 runtime and `r9700_ops.hsaco` via `include_hip`), verifies `SHA256SUMS` and `otool -L` relocatability, renders `packaging/homebrew/cinder.rb.in` into a formula, publishes the GitHub Release, and for stable versions opens a Homebrew tap pull request when a tap repository and token are configured.
- **Multi-device GPU scheduler (`src/cli/cinder_gpu_state.{h,cpp}`, `src/cli/cinder_gpu.{h,cpp}`):** Zero-daemon coordinator for Apple Silicon Metal and AMD R9700 workloads backed by `flock(2)` on `~/.cache/cinder/gpu/coord.lock` (or `$CINDER_GPU_STATE_DIR`) and atomic `state.json` persistence (`O_EXCL | O_NOFOLLOW`, `F_FULLFSYNC`, parent-directory `fsync`, FD-hardened `0700` directories, and bounded integer PID/PGID validation). Supports concurrent single-device leases (`metal` + `r9700`), strict FIFO head-of-line reservation for dual-GPU (`both`/`all`) waiters, per-device pause isolation, process-group (`setpgid`) + interactive foreground TTY (`tcsetpgrp`) signal/job-control propagation, double-fork `setsid` detached async workers (`cinder gpu submit` → `__worker`), process-group-aware dead-PID reaping (`kill(-pgid, 0)`), and lock-free `transition_pid` auto-yield/drain-restore for `com.cinder.loom-serve` and `com.cinder.serve`.
