# CONTEXT — Cinder Domain Language

Canonical terminology and architectural boundaries for **Cinder**.

## Core Components

- **TinyGPU Transport (`TinyGPU.app`):** Unmodified, Apple-signed, notarized `PCIDriverKit` extension (`org.tinygrad.tinygpu.driver2`) that owns PCIe attachment on macOS with SIP enabled and exposes BAR mapping, PCI config space R/W, device reset, and DART DMA pinning to userspace.
- **`tinygpu_bridge`:** Cinder's userspace shim implementing `mac_linuxgpu`'s `linuxu` hardware seams (`rt/dext_pci.h`, `rt/dext_dma.h`, `rt/fw_mailbox.h`, and `rt_pci_irq_request` / IH-ring polling) on top of the stock `TinyGPU.app` `IOUserClient`.
- **DART Slab Pool:** Fixed pre-allocated `CreateDMA` region(s) (e.g., 256–512 MiB, 16 KB-aligned) managed by `tinygpu_bridge` in userspace so `amdgpu` GTT/ring/MQD/staging allocations recycle without leaking Apple's ~2,047 MiB DART IOVA window.
- **IH-Ring Poller:** Userspace thread monitoring `amdgpu`'s GTT Interrupt Handler ring (`ih->wptr != ih->rptr`) and dispatching `amdgpu`'s registered IRQ handler in place of hardware MSI-X interrupts.
- **`cinder_probe` (Stage 0):** Minimal userspace bring-up binary linking `tinygpu_bridge` + `mac_linuxgpu`'s host-built `libmacamgdu.a` to prove full upstream `amdgpu_pci_probe` (IP discovery, firmware load, PSP, SMU, GMC, GFX12, SDMA, MES, KFD) on live R9700 hardware over stock `TinyGPU.app`.
- **`cinderd` (Stage 1+):** Persistent userspace daemon owning the `TinyGPU.app` `IOUserClient` and serving client runtimes (`libmlg_drm` / Mesa RADV Vulkan, `libhsa-runtime64.dylib`, `libamdf` / Loom, or TensorFold) over Unix sockets + shared memory / `IOSurface`.

## Non-Goals (Stage 0)

- Do not modify, re-sign, or fork `TinyGPU.app`.
- Do not reimplement AMD IP init (PSP/SMU/GMC/GFX12/SDMA/MES) from scratch; reuse unmodified upstream Linux `amdgpu`/`amdkfd` via `mac_linuxgpu`'s `linuxu`.
- Do not disable SIP on `studio` unless Stage 0 hits an unresolvable hardware blocker in stock `TinyGPU.app` and formally triggers the fallback gate.
