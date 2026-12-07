# Third-Party Licenses & Binary Distribution Notices

Cinder's original source code in this repository is licensed under the **MIT License** (see [LICENSE](LICENSE)).

Prebuilt Cinder binary distributions (`cinder-<version>-macos-arm64.tar.gz`) and builds linking optional or third-party components include software and firmware governed by the licenses below. Every prebuilt release archive stages full copies of these license texts under `share/cinder/licenses/` and alongside external firmware under `share/cinder/firmware/amdgpu/`.

---

## 1. `cinderd` — `mac_linuxgpu` & Upstream Linux Kernel (`amdgpu` / `amdkfd` / DRM / TTM)

- **Components:** `libexec/cinder/cinderd`, `lib/libmlg_drm.dylib`, `lib/libdrm_mlg.dylib`
- **Upstream Projects:**
  - [`lemonade-sdk/mac_linuxgpu`](https://github.com/lemonade-sdk/mac_linuxgpu) (fetched unmodified at pinned commit via `scripts/fetch-mac-linuxgpu.sh`): **MIT OR GPL-2.0-only**, Copyright (c) 2026 Geramy Loveless (`LICENSES/mac_linuxgpu-LICENSE.txt`).
  - Upstream Linux kernel `amdgpu`, `amdkfd`, DRM, TTM, and kernel library helpers compiled into `libmacamgdu-cinder.a` via `mk/cinder_lib.mk`: **GPL-2.0-only** and **GPL-2.0 OR MIT** (`LICENSES/GPL-2.0-only.txt`).
- **Binary Distribution Notice (GPL-2.0-only):** Because `cinderd` statically links `GPL-2.0-only` Linux kernel source files, distributed `cinderd` binaries as a combined work are governed by **GNU General Public License version 2.0 only** (`LICENSES/GPL-2.0-only.txt`).
- **Corresponding Source:** Complete corresponding source for `cinderd` is available from:
  - This Cinder repository (tagged at the matching `v<version>` release),
  - `lemonade-sdk/mac_linuxgpu` at the exact commit pinned in `scripts/fetch-mac-linuxgpu.sh`, and
  - The Linux kernel commit pinned by `mac_linuxgpu`'s `third_party/linux` submodule (fetched automatically by `make lib-cinder`).
- **Isolation from Other Binaries:** `bin/cinder`, `libexec/cinder/cinder-infer`, `libexec/cinder/cinder-serve`, `libexec/cinder/cinder-stat`, and `lib/libcinder_metal.dylib` do **not** link `libmacamgdu-cinder.a` or GPL kernel code; they communicate with `cinderd` strictly over a local Unix domain socket (Cinder Wire v2) or via dynamic loading of `libamdhip64.dylib`.

---

## 2. AMD GPU Microcode Firmware (`linux-firmware`)

- **Components:** Separate runtime data files under `share/cinder/firmware/amdgpu/*.bin`, `share/cinder/firmware/amdgpu/LICENSE.amdgpu`, and `share/cinder/firmware/amdgpu/WHENCE`.
- **License:** Redistributable binary microcode license (`LICENSES/LICENSE.amdgpu.txt`), Copyright (C) 2024 Advanced Micro Devices, Inc. All rights reserved.
- **Separation Boundary:** AMD firmware blobs are **not** statically embedded into `cinderd` (`EMBED_FIRMWARE := 0` in `mk/cinder_lib.mk`). `cinderd` loads `amdgpu/*.bin` at runtime from external files on disk (`$CINDER_FIRMWARE_DIR` or `share/cinder/firmware/amdgpu/`).
- **Redistribution Terms:** Redistributions of `amdgpu/*.bin` must reproduce `LICENSE.amdgpu` (including AMD's copyright notice, no-reverse-engineering restriction, warranty/liability disclaimers, and U.S. export compliance notice) and `WHENCE`.

---

## 3. `ROCm/hrx-system` (`libamdf`, `libhrx` / `libamdhip64.dylib`, `hrx-info`, `loom-serve`)

- **Components:** `lib/libamdhip64.dylib` (and `lib/libamdhip64.7.dylib`), `libexec/cinder/hrx-info`, and optional `libexec/cinder/loom-serve`, `libexec/cinder/amdf-info`.
- **Upstream Project:** [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system) (fetched at pinned commit in `scripts/build-hip.sh` and `scripts/build-loom-serve.sh`).
- **License:** **Apache License 2.0 WITH LLVM-exception** (`LICENSES/Apache-2.0-WITH-LLVM-exception.txt`).
- **Notice of Modifications (Apache-2.0 §4(b)):** Cinder applies `patches/hrx-system/cinder-macos-arm64.patch` to enable native macOS `arm64` compilation and route `libamdf` DRM/KFD operations through Cinder's `libmlg_drm.dylib` transport. The full patchset is included in this repository under `patches/hrx-system/`.

---

## 4. ROCm Sysroot (`hip-dev` Headers & `rocm-device-libs` Bitcode)

- **Components:** `share/cinder/rocm-sysroot/` (fetched via `scripts/fetch-rocm-sysroot.sh` from AMD ROCm 7.0 packages `hip-dev` and `rocm-device-libs`).
- **Licenses:**
  - `rocm-device-libs`: **University of Illinois/NCSA Open Source License** (`LICENSES/NCSA-ROCm-Device-Libs.txt`), Copyright (c) 2014-2016 Advanced Micro Devices, Inc.
  - `hip-dev` headers: **MIT License**, Copyright (c) Advanced Micro Devices, Inc.

---

## 5. External & Optional Dependencies (Not Bundled in Default Release Tarballs)

- **`TinyGPU.app` (`org.tinygrad.tinygpu.driver2`):** Unmodified, Apple-signed, notarized PCIDriverKit extension by [tinygrad](https://github.com/tinygrad/tinygpu_releases) (**MIT License**). Installed separately by the user (or fetched by `install.sh`); never modified or redistributed in Cinder release archives.
- **Mesa RADV (`radv` optional runtime):** Built on demand from Mesa via `scripts/build-radv.sh` (**MIT** and component licenses in Mesa's `licenses/` directory).
- **`llama.cpp` Vulkan (`llama-vulkan` optional runtime):** Built on demand via `scripts/build-llama-vulkan.sh` (**MIT License**).
- **HSA Runtime (`hsa` optional runtime):** Built on demand from `mac_linuxgpu` HSA headers (`hsa/third_party/hsa/LICENSE.txt`, **NCSA**).
- **`Davinchy/macuda` (`libtinynv`, optional CUDA backend):** Fetched unmodified at pinned commit via `scripts/fetch-macuda.sh` (**MIT License**, `LICENSES/macuda-LICENSE.txt`, Copyright (c) 2026 Antonio Torres; C userspace NVIDIA driver ported from MIT-licensed `tinygrad`).
- **NVIDIA GSP Firmware (`linux-firmware`, optional CUDA backend):** External runtime data files staged under `share/cinder/firmware/nvidia/<chip>/gsp/` (or `third_party/macuda/cuda-shim/libtinynv/third_party/firmware/nvidia/<chip>/gsp/`), SHA-256 verified at fetch and load time. Never statically embedded into `cinderd`; governed by NVIDIA's redistributable unmodified firmware license in `linux-firmware`.

---

## 6. Format & Ecosystem Compatibility

Cinder's inference engine (`engine/`) implements clean-room C++20, Metal Shading Language, and HIP 7 support for open model weight formats and APIs, including GGUF/GGML quantization layouts, Hugging Face Safetensors, MLX Affine, FP8 E4M3FN, NVFP4/MXFP4, `compressed-tensors`, and ExLlamaV3 (EXL3) codebooks.
