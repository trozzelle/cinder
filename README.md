# Cinder

Zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and LLM inference stack for Apple Silicon Macs over Thunderbolt 5.

## Thesis

Apple Silicon Macs have Thunderbolt 5 (`80 Gb/s`) but no native AMD GPU driver. Existing full-driver bring-ups (`mac_linuxgpu`) require either an Apple-gated `com.apple.developer.driverkit.transport.pci` entitlement or disabling System Integrity Protection (SIP), and suffer from `IOPCIFamily` kernel panics if the `.dext` crashes while owning a PCIe device.

**Cinder** keeps **stock, Apple-signed, notarized `TinyGPU.app`** unmodified as a thin PCIe/BAR/DART transport (so **SIP stays enabled**) and runs upstream Linux `amdgpu` + `amdkfd` + DRM/TTM (`mac_linuxgpu`'s host-built `linuxu`) in a normal macOS userspace process (`cinderd`), targeting:

1. **Stage 0 (PASSED 2026-11-28):** Verified unmodified upstream `amdgpu 3.64.0` + `amdkfd` full hardware bring-up (IP discovery, ATOM VBIOS, 32,624 MiB VRAM / 512 MiB GART, PSP v14.0.3, SMU v14.0.3, MES v12, KFD node `1002:7551`, 64 active CUs, GFX/Compute/SDMA0/SDMA1/VCN/JPEG rings, peak `9.65 MiB` DART usage, `2,200+` polled IH interrupts) on a live **AMD Radeon AI PRO R9700 (`1002:7551` / `gfx1201`)** over stock `TinyGPU.app` on an **M5 Ultra Mac Studio** with SIP enabled.
2. **Stage 1a (PASSED 2026-11-28):** Verified live compute execution (`build/cinder_compute_smoke`) with SIP enabled — `62.7 GB/s` VRAM→VRAM SDMA, `1.51–1.65 GB/s` TB5 GTT↔VRAM KFD SDMA, MES AQL user queue (`1.1 µs` kick / `37.3 µs` round-trip), and real `gfx1201` CU shader dispatch (`atomic_exchange` + `atomic_fetch_add` in `39.6–42.1 µs`).
3. **Stage 1b (designed in `docs/DESIGN.md`):** Persistent `cinderd` userspace daemon exposing zero-copy DART slab `shm_fd`s over a Unix socket for `libmlg_drm` (Mesa RADV Vulkan / `llama.cpp` Vulkan + `ROCm/hrx-system` `libamdf` / `loom-serve` → Inkling 2 Mini) and `libhsa-runtime64.dylib`.

## Quick Run (on `studio`)

```sh
make lib-cinder   # one-time: builds third_party/mac_linuxgpu/build-cinder/libmacamgdu-cinder.a
make probe        # builds build/cinder_probe
./build/cinder_probe --reset --no-pcie-dpm
make smoke        # builds build/cinder_compute_smoke
./build/cinder_compute_smoke
```

## Layout

- `AGENTS.md` — concise hardware, host, and engineering invariants.
- `CONTEXT.md` — canonical project terminology and architectural boundaries.
- `docs/DESIGN.md` — Stage 1b `cinderd` daemon, zero-copy DART slab transport, wire protocol, and phased verification gates.
- `docs/HARDWARE.md` — verified Negent Dockr TB5, R9700 (`gfx1201`), Mac Studio (`M5 Ultra`), and stock `TinyGPU.app` ABI facts.
- `docs/research/2026-11-radeon-r9700-macos-landscape-and-directions.md` — November 2026 ecosystem survey and research roadmap.
- `src/` — `tinygpu_bridge`, Stage 0 probe, Stage 1a compute smoke, and `cinderd` sources.
- `scripts/` — build, sync, and live hardware validation helpers.
