# AGENTS.md — Cinder Workspace Guide

Cinder builds a zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and LLM inference stack on Apple Silicon Macs over Thunderbolt 5, starting with an **AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201`)** attached to an **Apple M5 Ultra Mac Studio** (`ssh studio`).

## Hardware & Host Invariants (Do Not Re-Derive)

1. **Target Machine (`ssh studio`, `adas-Mac-Studio.local`):**
   - Apple **M5 Ultra** (`Mac17,15`), 36 CPU cores, **80-core Metal 4 GPU**, **256 GB unified memory (~1.2 TB/s)**, macOS `27.2.1` (`26B131`), Xcode `27.2` (`27B52`).
   - Homebrew tools live in `/opt/homebrew/bin` (not always on non-login SSH `PATH`; export `PATH="/opt/homebrew/bin:$PATH"` in scripts).
   - **SIP stays ENABLED** for Stage 0. Never ask to modify or re-sign `TinyGPU.app` unless Stage 0 formally fails its fallback gate.
2. **eGPU & Dock Hardware (`Negent Dockr` + `R9700`):**
   - GPU: **AMD Radeon AI PRO R9700** (`pci1002,7551`, rev `0xc0`, `gfx1201` / Navi 48, 64 CUs, 32 GB GDDR6 @ 640 GB/s, 64 MB Infinity Cache) + HDMI audio `pci1002,ab40@0,1`.
   - Dock: `NEGENT DOCKR 0007 ver1.0` + `2623_0005` + `JH-9001` (`JHL9480` TB5 + `ANX7415` PD), negotiated at **80 Gb/s** (`TBGAA`).
   - **Bottom rear USB-C (closest to USB-A)** = TB5 Upstream Host port.
   - **`ANX7415` Boot-Latch Quirk:** Powering the dock on with a TB5 cable attached while no host completes PD negotiation wedges `ANX7415` (`1f29:7406`). Always power on with the dock-side TB5 port empty, or unplug/replug the dock end.
   - **PCIe / TB5 Constraints:** No PCIe atomics over TB5 (use upstream non-atomic firmware path); **256 MiB BAR0 aperture** (no ReBAR API); **~2,047 MiB Apple DART IOVA window** (`16 KB` DART page granularity).
3. **Stock Apple-Signed `TinyGPU.app` Invariants (`org.tinygrad.tinygpu.driver2`):**
   - Treated as an **immutable, unmodified Apple-signed binary** (`TeamIdentifier=9YG3G8543N`), installed and approved on `studio` (`[activated enabled]`).
   - Direct `IOServiceOpen("tinygpu")` from other processes returns `0xe00002e2` (`kIOReturnNotPermitted`) because `TinyGPU.app` holds `com.apple.developer.driverkit.userclient-access` for its own bundle. `src/tinygpu_bridge.c` spawns `/Applications/TinyGPU.app/Contents/MacOS/TinyGPU server <sock>` and speaks its Unix socket protocol (`CMD_MAP_BAR`, `CMD_MAP_SYSMEM_FD` via `SCM_RIGHTS` `MAP_SHARED`, `CMD_CFG_READ/WRITE`, `CMD_RESET`, `CMD_MMIO_READ/WRITE`).
   - **Critical hardware/driver invariants proved in Stage 0–1b:**
     - Stock `TinyGPU.app` has **no `UnprepareDMA`/`FreeDMA`** and **no MSI-X interrupt source**. All `linuxu` coherent/GTT allocations suballocate from a persistent DART slab pool (`8 × 64 MiB = 512 MiB` initial in `cinderd`, dynamically growable to `16 × 64 MiB = 1 GiB`; `4 × 64 MiB` in `cinder_probe`); all `amdgpu` interrupts are driven by a userspace IH-ring poller (`50 µs` default in `cinderd`, `200 µs` in `cinder_probe`) calling `linuxu_rt_inject_irq(0)`.
     - `cinderd` enforces single-GPU ownership via an exclusive `O_CLOEXEC | O_NOFOLLOW` lockfile (`/tmp/cinderd.sock.lock`, never unlinked on close) acquired before `cinder_bridge_open()`, serves clients on `/tmp/cinderd.sock` (`0600`), and wakes `poll()` cleanly on `SIGTERM`/`SIGINT` via a non-blocking self-pipe.
     - Bulk BAR0 accesses route through `linuxu_aperture_ops`; direct scalar and NEON accesses on `PROT_NONE` BAR mappings are transparently trapped and forwarded by the ARM64 load/store decoder.
     - **SMU PCIe DPM (`PP_PCIE_DPM_MASK = 0x4`) MUST stay cleared** (`--no-pcie-dpm`, default in `cinder_probe` and `cinderd`) so SMU `EnableAllSmuFeatures` does not trigger a PCIe link-speed retrain across the `JHL9480` TB5 tunnel.
4. **Upstream Submodule Hygiene (`mac_linuxgpu`):**
   - Keep `third_party/mac_linuxgpu` unmodified on `studio` (`~/Development/ml/tools/cinder/third_party/mac_linuxgpu`). Build host-mode hardware archive `build-cinder/libmacamgdu-cinder.a` via `mk/cinder_lib.mk` (`-DLINUXU_DEXT_DK=1`, excluding the 6 DriverKit-libc stubs `linuxu/src/shims/dext_*.c`) and link `cinder` against it.

## Evidence & Verification Discipline

- Never claim hardware bring-up without live output from the R9700 on `studio`.
- Never kill a DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting Cinder's userspace probe/daemon is safe because unmodified `TinyGPU.app` stays alive and `Stop_Impl` cleans up client DMA handles.

## Git Workflow

- Base branch is `main`. Develop non-trivial changes on feature branches (`feat/<topic>`, `spike/<topic>`).
- Use **Conventional Commits** for both commit messages and PR titles: `<type>(<scope>): <summary>` (or `<type>: <summary>` when repo-wide), e.g., `feat(engine): ...`, `fix(ops): ...`, `docs: ...`, `refactor(metal): ...`, `test(engine): ...`.
- Never commit local-only notes, plans, or session logs; keep them under `.superpowers/` (excluded via `.git/info/exclude`).
