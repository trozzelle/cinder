# Third-Party Licenses & Binary Distribution Notices

Cinder's original source code in this repository is licensed under the **MIT License** (see [LICENSE](LICENSE)). Portions derived from third-party code are listed below with their licenses.

Prebuilt Cinder binary distributions (`cinder-<version>-macos-arm64.tar.gz`) include Cinder's MIT-licensed executables and Metal shader libraries, plus the precompiled AMD R9700 HIP kernel object (`r9700_ops.hsaco`) linked with ROCm device bitcode governed by the license below. Every prebuilt release archive stages full copies of `LICENSE`, `THIRD_PARTY_LICENSES.md`, `LICENSES/NCSA-ROCm-Device-Libs.txt`, `LICENSES/Apache-2.0.txt` and `LICENSES/NOTICE-FITQ.txt` under `share/cinder/licenses/`.

---

## 1. Precompiled `r9700_ops.hsaco` — ROCm Device Libs (`rocm-device-libs`)

- **Component:** `share/cinder/r9700_ops.hsaco` (compiled with `macrdna-hipcc` against ROCm device bitcode from `macrdna`'s ROCm sysroot).
- **License:** **University of Illinois/NCSA Open Source License** (`LICENSES/NCSA-ROCm-Device-Libs.txt`), Copyright (c) 2014-2016 Advanced Micro Devices, Inc.

---

## 2. External Dependency: `macrdna` (Not Bundled in Cinder Release Tarballs)

Cinder depends on [`trozzelle/macrdna`](https://github.com/trozzelle/macrdna) as an external runtime and build SDK:

- **Shared Metal fabric:** `cinder-infer` and `cinder-serve` link dynamically against `macrdna`'s `libmacrdna_metal.dylib` (`@rpath/libmacrdna_metal.dylib`).
- **AMD R9700 HIP 7 execution:** When running HIP or dual-GPU topologies, Cinder loads `libamdhip64.dylib` from `macrdna` at runtime and queries `macrdnad` via `macrdna-stat --json`.
- **Separate licensing:** `macrdna` (including `macrdnad`, `libamdhip64.dylib`, AMD GPU microcode firmware, and unmodified Apple-signed `TinyGPU.app`) is installed and distributed separately under its own licenses and binary distribution notices. Cinder release tarballs do **not** bundle `macrdna` binaries, GPL kernel drivers, or AMD firmware blobs.

---

## 3. Format & Ecosystem Compatibility

Cinder's inference engine (`engine/`) implements clean-room C++20, Metal Shading Language, and HIP 7 support for open model weight formats and APIs, including GGUF/GGML quantization layouts, Hugging Face Safetensors, MLX Affine, FP8 E4M3FN, NVFP4/MXFP4, `compressed-tensors`, and ExLlamaV3 (EXL3) codebooks. FITQ support is the exception described in section 4.

---

## 4. FITQ Reference Decoder and Conformance Vectors (Morrowmake)

- **Components:** the FITQ trellis bit-stream and SWAR decoders in `engine/quant_fitq.cpp`, and the Metal and HIP FITQ kernels derived from them, are a modified port of the C99 reference decoder in section 6.6 of the [FITQ format specification](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md), Copyright 2026 Morrowmake. Changes: translated to C++20, integrated with Cinder's weight-bundle validation, and re-expressed as Metal and HIP kernels.
- **License:** **Apache License, Version 2.0** (`LICENSES/Apache-2.0.txt`). The upstream `NOTICE` is reproduced in `LICENSES/NOTICE-FITQ.txt`.
- **Test vectors:** `tests/test_engine_fitq.cpp` embeds the conformance vectors of section 6.8 of the same specification, licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). They are reproduced as published, transcribed into C++ arrays. Test sources are not part of the binary distributions.
