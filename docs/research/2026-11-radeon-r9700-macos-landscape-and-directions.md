# Radeon AI PRO R9700 on macOS: Landscape Review & Research Directions

Captured: 2026-11-28. Scope: GitHub and ecosystem review of AMD RDNA 4 (`gfx1201`) / Radeon AI PRO R9700 (`1002:7551`) drivers and LLM inference stacks on Apple Silicon macOS, with a primary target of optimized **Inkling 2 Mini** serving and frontier local-Mac inference research.

---

## Executive Summary

Between May/August 2026 and late November 2026, the Apple Silicon + AMD R9700 eGPU ecosystem crossed a major threshold:

1. **Working upstream Linux `amdgpu` + `amdkfd` on macOS now exists.** [`lemonade-sdk/mac_linuxgpu`](https://github.com/lemonade-sdk/mac_linuxgpu) (Oct 2026, successor to `mac-amdgpu`) compiles 468 unmodified upstream Linux `amdgpu`/`amdkfd`/DRM/TTM files against a userspace kernel shim (`linuxu`) inside a `PCIDriverKit` extension, tested specifically on an **R9700 (`gfx1201`) over Thunderbolt 5 on Apple Silicon**. It exposes both **KFD/HSA** (`libhsa-runtime64.dylib`) and **DRM → Mesa 26.2.4 RADV Vulkan** (passing `llama.cpp`'s `test-backend-ops` on R9700 hardware).
2. **Full-Metal RDNA 4 drivers exist — but ONLY for x86_64 Hackintoshes.** [`RX4Darwin/AMDRadeonRDNA4.kext`](https://github.com/RX4Darwin/AMDRadeonRDNA4.kext) (`v0.4.0`, Nov 2026) and [`Almosst-DEV/Cobalt64`](https://github.com/Almosst-DEV/Cobalt64) (Oct 2026) deliver display + Metal/Vulkan acceleration on x86_64 OpenCore systems, not Apple Silicon DriverKit eGPUs.
3. **Top Linux R9700 engines for Inkling 2 Mini have NOT yet been brought to macOS.**
   - [`Geramy/Inkling-2-Mini-loom-serve`](https://github.com/Geramy/Inkling-2-Mini-loom-serve) (Nov 26, 2026) runs **104.8 tok/s decode** (81 tok/s @ 32K, **220.2 tok/s @ 4 streams**) and **3,869 tok/s prefill** on a single R9700 on Linux via [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system) (`libamdf` + `loom-serve`), with **no DFlash2/speculative decoding** yet and sitting at only **17–20% of prefill roofline**. `libamdf` currently implements Linux and Windows backends only — **no macOS backend**.
   - [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (C++/HIP, `libr4d` `gfx1201` kernels) serves Inkling 2 Mini with **IQ4R-V4 trellis + DFlash2 adaptive drafting + BF16 vision**, hitting **104–202 tok/s 1-stream** and **390–479 tok/s @ 8 streams** on R9700s, and [`asf0/radiance-strix-egpu`](https://github.com/asf0/radiance-strix-egpu) (Nov 26) pioneered heterogeneous cross-architecture MoE expert splitting (Strix Halo iGPU + external R9700). Neither runs on macOS.
4. **Zero-SIP `amdgpu`/`amdkfd` over stock Apple-signed `TinyGPU.app` is technically viable.** A code-level audit of upstream `TinyGPU.app` (`TinyGPUDriver.cpp` / `TinyGPUDriverUserClient.cpp`) vs `mac_linuxgpu`'s host-mode build (`make lib` → `build/libmacamgdu.a`) shows that running `linuxu` + unmodified upstream `amdgpu`/`amdkfd` in a **userspace daemon on top of unmodified Apple-signed `TinyGPU.app`** is feasible with two clean engineering shims (slab-pooled DART suballocation + IH-ring polling), eliminating both the SIP/entitlement wall and `mac_linuxgpu`'s `IOPCIFamily` DEXT-crash kernel panic.

---

## 1. Target Hardware & Model Context

### Hardware Envelope
- **Host:** Apple **M5 Ultra** Mac Studio (`Mac17,15`, 36 CPU cores, **80-core Metal 4 GPU** with per-core Neural Accelerators, **256 GB unified memory @ ~1.2 TB/s**, macOS `27.2.1` / Xcode `27.2`).
- **Interconnect:** Negent Dockr (`NEGENT DOCKR 0007 ver1.0` + `2623_0005` + Intel `JHL9480` / Analogix `ANX7415` TB5 daughterboard) negotiated at **80 Gb/s** (~6–7 GB/s PCIe Gen4x4 bidirectional). No PCIe atomics over TB5; ~2,047 MiB Apple DART IOVA window; 256 MiB BAR0 VRAM aperture (no public Apple ReBAR API).
- **eGPU:** **AMD Radeon AI PRO R9700** (`1002:7551`, rev `0xc0`, `gfx1201` / Navi 48) — 64 CUs, 128 RDNA 4 AI Accelerators (WMMA FP16/BF16/FP8/INT8), **32 GB GDDR6 (640 GB/s)**, **64 MB Infinity Cache**, ~48 TFLOPS FP32 / 766 TOPS INT8 sparse, 300 W TBP.

### Target Model: Thinking Machines Inkling 2 Mini (Nov 2026)
- **Parameters:** ~26.4B total; ~3.1–3.4B unique / ~5.4B effective active per token.
- **Looped Transformer Architecture (`Inkling2LoopForConditionalGeneration`):**
  - **24 physical decoder layers → 48 logical passes:** prelude `0..5` (1×), core `6..17` (**looped 3×** with gated rank-64 loop controllers reading the previous pass's bank), coda `18..23` (1×).
  - **Attention & Position:** 24 Q / 8 KV heads (`head_dim = 128`), **no RoPE** — position enters via clipped relative bias (`extent = 1024`) and `tau = 1 + 0.1 ln(max(1, (pos+1)/8192))` on full layers, plus per-row attention sinks, gated output, and **4 short-conv streams (`k=4`) per layer**. Only **8 of 48 passes** are full attention (physical layers `5, 11, 17, 23`); the other **40 passes** use a 1024-token sliding window, enabling **1M context** with compact KV memory.
  - **Attention Residuals (AttnRes):** New block every 6 layers (`ip % 6 == 0`), softmax mix over depth.
  - **MoE:** 128 routed experts, top-8, intermediate `1152`, no shared expert, sigmoid router with selection bias, SiTU activation (`4 tanh(g/4) sigmoid(g)` and `25 tanh(u/25)`).
  - **Multimodality & Drafting:** 23-block ViT vision tower (`2×2` merge to `2304`), native **DSpark** (`mtp.safetensors`) and community **DFlash2** drafters.
  - **Release quantization:** Native **NVFP4** experts on layers `0..19`, **MXFP8** experts on layers `20..23`, BF16 attention/vision, 74 FP32 control/AttnRes tensors.
- **Why it fits this rig uniquely well:**
  - At 4-bit (~14.4–16.5 GiB), weights + vision tower + DFlash2 drafter + **200K–262K KV cache** fit entirely in the R9700's 32 GB VRAM, leaving all **256 GB of M5 Ultra unified RAM** untouched (e.g., for ~196 GiB 594B Inkling 2 Small).
  - Because core layers `6..17` execute **3× per token**, weight/activation reuse heavily favors the R9700's **64 MB Infinity Cache**, while 48 logical passes of small MoE + 4 short-convs + AttnRes make **launch latency, fusion, and MoE dispatch** the decisive speed levers.

---

## 2. Verified Ecosystem Map (November 2026)

### A. Apple Silicon macOS AMD eGPU Drivers

| Repository | Last Active | Architecture & Scope | R9700 Status | Key Constraints |
|---|---|---|---|---|
| [`lemonade-sdk/mac_linuxgpu`](https://github.com/lemonade-sdk/mac_linuxgpu) | Oct 2026 (`v0.1.163`, `release/0.1.164`) | Unmodified upstream Linux `amdgpu` + `amdkfd` + DRM + TTM compiled against `linuxu` inside `PCIDriverKit`. Exposes **KFD/HSA** (`libhsa-runtime64.dylib`), **DRM → Mesa 26.2.4 RADV Vulkan** (`llama.cpp` Vulkan), telemetry ([`amdgpu_mtopg`](https://github.com/lemonade-sdk/amdgpu_mtopg)), and experimental Display Core (`--display`). | **Primary tested GPU** (TB5 Apple Silicon macOS + iPadOS). Runs [`Geramy/LSE`](https://github.com/Geramy/LSE) Qwen3.8-27B Q4 at **1,646 tok/s prefill / 159.4 tok/s decode (DFlash2)**; passes `llama.cpp` Vulkan `test-backend-ops` ADD 103/103 & MUL_MAT 1132/1132. | No prebuilt signed `.dext` release (needs Apple `driverkit.transport.pci` entitlement or SIP off + ad-hoc/dev signing). Killing the `.dext` triggers Apple `IOPCIFamily` NULL Expansion ROM kernel panic (FB25117710). No GPU reset recovery; host sleep drops VRAM. |
| [`lemonade-sdk/mac-amdgpu`](https://github.com/lemonade-sdk/mac-amdgpu) | Sep 30, 2026 (`v0.1.100`) | Predecessor hand-written `PCIDriverKit` + HSA driver for R9700. | Working compute + Qwen3.8-27B inference, now superseded by `mac_linuxgpu`. | Superseded by `mac_linuxgpu`. |
| [`tinygrad/tinygrad`](https://github.com/tinygrad/tinygrad) (`TinyGPU.app` + `am`) | Active (Nov 2026; `tbgpu` dext last updated May 2026) | **Apple-signed, notarized `PCIDriverKit`** extension (`IOPCIClassMatch = 0x03000000`) handing raw BAR/MMIO/Config/DMA/Reset to userspace, paired with tinygrad's Python `am` driver. | Matches `1002:7551` out of the box with **SIP enabled**. | Compute-only via tinygrad; independent 2026 benchmarks show ~1–2% bandwidth utilization in tinygrad eGPU inference (software-bound). No HSA, no Vulkan, no `UnprepareDMA` selector, no MSI-X interrupts. |
| [`SweetPapa/rawgpu`](https://github.com/SweetPapa/rawgpu) | Nov 2026 | Userspace C OpenCL runtime on Apple Silicon over stock `TinyGPU.app` (ports Linux ATOM VBIOS + SMU power management). | Polaris RX 590 (`gfx803`) only so far. | Proof-of-concept showing clean userspace AMD compute over stock signed `TinyGPU.app`. |

### B. x86_64 Hackintosh RDNA 4 Drivers (Not Applicable to Apple Silicon eGPU)

All full-Metal RDNA 4 desktop drivers are **x86_64 OpenCore/Lilu/IOKit kernel extensions** and cannot load on Apple Silicon:
- [`RX4Darwin/AMDRadeonRDNA4.kext`](https://github.com/RX4Darwin/AMDRadeonRDNA4.kext) *(formerly `somestupidgirl/RDNA4FB`)* — Nov 2026 (`v0.4.0`), DCN 4.01 displays + native Metal/OpenGL/Vulkan + custom GFX12 compute on x86_64 macOS Tahoe 26.6.2 (`1002:7551` matched, developed on RX 9070 XT).
- [`Almosst-DEV/Cobalt64`](https://github.com/Almosst-DEV/Cobalt64) — Oct 2026 (212★), x86_64 IOKit kext + Mesa RADV Darwin port + Metal-on-Vulkan (`steelbrain/metal2vulkan`) for RX 9070 XT.
- Navi 44 / RDNA 3 Hackintosh siblings: `pastasugo89/RX9060XT_macOS_driver`, `H-Sami/WhateverRed`, `hailuo2456/AMDRadeonRDNA4-navi44`, `Helemen7/RedNavi`, `leolivm/vermilion`, `luuumi-dev/nullarc`.

*(Adjacent non-AMD Apple Silicon references: [`Davinchy/macuda`](https://github.com/Davinchy/macuda) & [`OakRoller/SiliconWing`](https://github.com/OakRoller/SiliconWing) for NVIDIA over Thunderbolt; [`dracinn/Apple-Silicon-eGPU`](https://github.com/dracinn/Apple-Silicon-eGPU) for Asahi Linux only.)*

### C. Cutting-Edge R9700 Inference Engines for Inkling 2 Mini (Linux SOTA vs macOS Gap)

| Engine | Target | Inkling 2 Mini Status on R9700 (`gfx1201`) | macOS Status |
|---|---|---|---|
| [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system) + [`Geramy/Inkling-2-Mini-loom-serve`](https://github.com/Geramy/Inkling-2-Mini-loom-serve) | AMD `libamdf` + Loom JIT + `loom-serve` | **104.8 tok/s decode** (96.0 @ 2K, 81.0 @ 32K, **220.2 @ 4 streams**), **3,869 tok/s prefill** (UD-Q4_K_XL, 262K ctx). Missing: DFlash2/speculative decoding, vision, sampling, and prefill is only **17–20% of roofline** (19.3K tok/s ceiling). | `hrx-system` builds for `macos-arm64`, **but `libamdf` has only `platform/{linux,windows,dxg}` — no `platform/macos` yet.** |
| [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) + [`asf0/radiance-strix-egpu`](https://github.com/asf0/radiance-strix-egpu) | C++ + HIP (`libr4d` `gfx1201` kernels) | **IQ4R-V4 trellis + DFlash2 adaptive drafting + BF16 vision**, **104–202 tok/s 1-stream** and **390–479 tok/s @ 8 streams** on R9700s; `radiance-strix-egpu` adds cross-architecture aux-GPU MoE expert splitting. Refuses raw NVFP4/MXFP8 (dequantizes to IQ4R-V4). | Linux ROCm/HIP only (`libamdhip64`). |
| [`TensorFold`](https://github.com/trozzelle/TensorFold) | Native Zig engine (`metal`, `cuda`, `hip`, `hip_serve`, `vulkan`) | Has `zig/src/hip/` (R9700 `gfx1201` checked on `dots.mocr`), `zig/src/hip_serve/`, minimal `zig/src/vulkan/`, and `inkling2_native.zig` (Metal EXL3 for Inkling 2 Small). | Metal only on macOS today; neither `hip` nor `vulkan` is wired to `mac_linuxgpu` on macOS. |
| `llama.cpp` Vulkan via `mac_linuxgpu` RADV | Mesa RADV ICD (`libvulkan_radeon.dylib`) | `test-backend-ops` passes on R9700; Inkling 2 Mini graph exists in upstream `llama.cpp` (`inkling2-loop.cpp`), though RADV submit/wait latency is untuned (no client-mapped user queues/doorbells yet). | Runs on macOS with `mac_linuxgpu` `.dext`. |

---

## 3. Code-Level Feasibility Audit: Zero-SIP `linuxu` (`amdgpu`/`amdkfd`) Over Stock Apple-Signed `TinyGPU.app`

A core question for macOS eGPU research is whether we can avoid disabling SIP and avoid Apple's gated `com.apple.developer.driverkit.transport.pci` entitlement while still running full upstream Linux `amdgpu` + `amdkfd` + DRM + HSA + RADV.

### Why It Works
`mac_linuxgpu`'s `Makefile` **already builds all 468 upstream Linux `amdgpu`/`amdkfd` + `linuxu` files as a normal macOS ARM64 userspace static library** (`make lib` → `build/libmacamgdu.a`), independent of DriverKit. Comparing `linuxu`'s hardware seams against upstream Apple-signed `TinyGPU.app` (`TinyGPUDriver.cpp` & `TinyGPUDriverUserClient.cpp`):

| `linuxu` Hardware Seam | Stock Apple-Signed `TinyGPU.app` ABI | Feasibility & Solution |
|---|---|---|
| **BAR0 / BAR2 / BAR5 MMIO** | `CopyClientMemoryForType(bar)` maps BARs directly into userspace | **Native.** Gives `amdgpu` direct-pointer MMIO/doorbell access with zero IOKit IPC overhead. |
| **PCI Config R/W + Reset** | `ReadCfg`/`WriteCfg` (8/16/32-bit), `Reset` (FLR → HotReset); `Start_Impl` enables Bus Master + Memory Space | **Native.** |
| **DART DMA (`CreateDMA` / `PrepareDMA`)** | `CreateDMA` allocates 16 KB-aligned DART-mapped buffers; `PrepareDMA` pins arbitrary userspace memory (`>= 4097` bytes, up to 32 DART-coalesced segments). **Gotcha:** No `UnprepareDMA`/`FreeDMA` selector — handles are only released on `IOUserClient` close (`Stop_Impl`). | **Solvable cleanly:** Pre-allocate a fixed persistent slab pool (e.g., 256–512 MiB via `CreateDMA`) at daemon startup and suballocate/recycle all `amdgpu` GTT/ring/MQD/fence/staging buffers in userspace, staying well inside Apple TB5's ~2,047 MiB DART window. |
| **MSI-X Interrupts (`request_irq`)** | Not exposed in stock `TinyGPU.app`. | **Solvable cleanly:** `amdgpu` delivers hardware interrupts (SDMA/GFX fences, MES/KFD events, faults) into an in-memory **IH ring in GTT**. A lightweight userspace poller watching `ih->wptr` invokes `amdgpu`'s registered IRQ handler directly (active spin when work is in flight, sleep when idle). |
| **Metal ↔ R9700 Zero-Copy Sharing** | `PrepareDMA` accepts any userspace VA `>= 4097` bytes. | **Bonus unlock:** Locking a recycled pool of Metal-backed `IOSurface`s and pinning them with `PrepareDMA` gives **zero-copy Metal `MTLBuffer` ↔ R9700 DART DMA with SIP enabled**. |

### Additional Architectural Benefits Over a Custom `.dext`
1. **Eliminates the `IOPCIFamily` kernel panic (FB25117710):** Because unmodified `TinyGPU.app` stays alive as the thin PCIe owner, crashing or restarting the userspace `amdgpu` daemon never kills a `.dext` owning a PCI device. `TinyGPUDriverUserClient::Stop_Impl` cleanly runs `CompleteDMA` on every handle, and `Reset` recovers the card.
2. **Normal userspace developer loop:** Standard `lldb`/Instruments debugging, instant compile-run iteration, zero `systemextensionsctl` retire/activation friction, and installable by any Mac user on stock SIP-enabled macOS.

### Early Risks to Validate in a 1–2 Day Spike
- Confirm full upstream `amdgpu_pci_probe` (PSP/SMU/GMC/GFX12/SDMA/MES/KFD) completes cleanly on the live R9700 under IH-ring polling with zero out-of-band MSI-X dependencies.
- Verify client-to-daemon IPC (Unix sockets + shared memory/`IOSurface`) preserves low dispatch latency for `libmlg_drm`, `libhsa-runtime64.dylib`, and `libamdf`.

---

## 4. Candidate Research Directions

### Direction A — Bring `ROCm/hrx-system` (`libamdf` + `loom-serve`) to macOS & Push Inkling 2 Mini Past Linux SOTA
- **Core deliverables:**
  1. Implement `libamdf/src/platform/macos` over `mac_linuxgpu` (or the Direction D daemon's `libmlg_drm`/KFD transport), unlocking `loom-serve` and the entire Loom ecosystem on Apple Silicon + R9700.
  2. Push `Inkling-2-Mini` beyond the Nov 26 Linux benchmark (104.8 tok/s decode / 3,869 tok/s prefill): add **DFlash2/DSpark speculative decoding**, **vision tower**, **full sampling**, **native NVFP4 (layers `0..19`) + MXFP8 (layers `20..23`) kernels** (unserved anywhere today), and close the **17% → 50%+ prefill roofline gap** by exploiting 3× loop reuse in R9700's 64 MB Infinity Cache.
- **Impact:** High upstream visibility (`ROCm/hrx-system`), fastest path to 150–200+ tok/s Inkling 2 Mini on macOS, directly advances looped-transformer + RDNA 4 kernel research.
- **Tradeoff:** Single-GPU focus (R9700 only); does not fuse M5 Ultra Metal + R9700 compute.

### Direction B — World-First Cross-Vendor Metal ↔ RDNA 4 Heterogeneous Inference Engine (TensorFold + Zero-Copy `IOSurface`/DART Fabric)
- **Core deliverables:**
  1. Wire **TensorFold** to the R9700 on macOS (via `libhsa-runtime64.dylib` MES user queues for low launch overhead across Inkling 2 Mini's 48 passes, or via Mesa RADV Vulkan for portability) and implement native **Inkling 2 Mini** (EXL3 or native NVFP4/MXFP8 + DFlash2 + vision).
  2. Build a **zero-copy `IOSurface`/`MTLBuffer` ↔ R9700 DART GTT DMA bridge** over TB5 (either via a compute `IOSurface` ioctl in `mac_linuxgpu` or via `TinyGPU::PrepareDMA` on pooled `IOSurface`s).
  3. Demonstrate **true cross-vendor Apple Silicon + AMD RDNA 4 heterogeneous serving**:
     - Cross-vendor MoE expert tiering (the Apple Silicon + R9700 analogue of `radiance-strix-egpu`: hot experts/prefill on R9700, cold experts/KV in M5 Ultra 256 GB unified RAM @ 1.2 TB/s), **and/or**
     - Asymmetric dual-model serving: M5 Ultra serves **594B Inkling 2 Small** while R9700 serves **Inkling 2 Mini** (as a dedicated fast agent tier, vision encoder, or cross-device speculative drafter over zero-copy shared memory).
- **Impact:** Genuinely novel systems research — nobody has demonstrated zero-copy Metal + discrete AMD RDNA 4 heterogeneous LLM inference on Apple Silicon. Leverages your existing [TensorFold](https://github.com/trozzelle/TensorFold) and [inkling2](https://github.com/trozzelle/inkling2) codebase directly.
- **Tradeoff:** Widest vertical scope (transport + GPU kernels + multi-backend scheduler).

### Direction C — Universal macOS HIP Compatibility Layer (`libamdhip64.dylib`) Unlocking `StillDeadcode/radiance`
- **Core deliverables:** Build a focused `libamdhip64.dylib` over `mac_linuxgpu`'s `libhsa-runtime64.dylib` (starting from `hrx-system/libhrx/src/binding/hip/`) sufficient to run `StillDeadcode/radiance` (`libr4d` `gfx1201` kernels, IQ4R-V4 + DFlash2 + vision) and TensorFold's existing `zig/src/hip` backend unmodified on macOS.
- **Impact:** Drops the fastest existing R9700 Inkling 2 Mini engine (150–200+ tok/s) — plus other HIP engines — directly onto macOS.
- **Tradeoff:** Long tail of HIP ABI compatibility edge cases (graphs, streams/events, fatbinary loading, non-atomic host memory).

### Direction D — Zero-SIP Userspace `amdgpu`/`amdkfd` Daemon Over Stock Apple-Signed `TinyGPU.app`
- **Core deliverables:** Build `tinygpu_bridge` for `mac_linuxgpu`'s host-mode `libmacamgdu.a` (slab-pooled DART suballocator + BAR/cfg/reset + IH-ring poller + Unix-socket/SHM daemon) exposing `libmlg_drm`, `libhsa-runtime64.dylib`, and Mesa RADV Vulkan on **stock SIP-enabled macOS**.
- **Impact:** Highest community-unlock breakthrough — removes the SIP and Apple PCI entitlement barrier blocking every serious AMD eGPU stack on macOS, while eliminating `IOPCIFamily` DEXT crash panics.
- **Tradeoff:** Upfront feasibility risk on IH-ring polling during full `amdgpu_pci_probe` (cheap to test in a 1–2 day spike; clean fallback to ad-hoc signed `mac_linuxgpu` `.dext` if blocked).

---

## 5. Recommended Compound Strategy

Direction D does not compete with A or B — it **multiplies** either one:

1. **Stage 0 (1–2 day feasibility spike — zero SIP changes needed on `studio`):**
   - Install stock Apple-signed `TinyGPU.app` on `studio` (SIP stays ON).
   - Build a minimal `tinygpu_bridge` harnessing `mac_linuxgpu`'s host-mode `libmacamgdu.a` and test `amdgpu_pci_probe` + KFD + RADV `vulkaninfo` on the live R9700.
   - *Fallback gate:* If IH-ring polling or DART slab pooling hits an unexpected wall in upstream `amdgpu`, pivot immediately to ad-hoc signed `mac_linuxgpu` `.dext` (SIP disabled) without losing any Stage 1+ work.
2. **Stage 1 (Choose primary research pillar on top of the live R9700):**
   - **Pillar A (AMD Compiler / Kernel SOTA):** Port `libamdf` to macOS → run `loom-serve` Inkling 2 Mini → push past Linux SOTA with DFlash2, native NVFP4/MXFP8, and loop-aware Infinity-Cache prefill optimization.
   - **Pillar B (Apple Silicon + RDNA 4 Heterogeneous Systems):** Bring TensorFold's R9700 backend + Inkling 2 Mini to macOS → add zero-copy `IOSurface`/DART Metal↔R9700 sharing → build the first cross-vendor M5 Ultra + R9700 heterogeneous inference architecture.
