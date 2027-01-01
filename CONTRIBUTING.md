# Contributing to Cinder

Thank you for your interest in contributing to Cinder!

## Before You Start

Please read these core project documents to understand Cinder's architecture, terminology, and invariants:

- [CONTEXT.md](CONTEXT.md) — Canonical terminology, component boundaries, and non-negotiable invariants.
- [AGENTS.md](AGENTS.md) — Contributor engineering standards, verification discipline, and PR workflow.
- [docs/DESIGN.md](docs/DESIGN.md) — System architecture (external `macrdna` boundary, dual-GPU inference engine, CLI, and packaging).
- [docs/adr/0002-weight-format-encapsulation-contract.md](docs/adr/0002-weight-format-encapsulation-contract.md) — Weight-format encapsulation seams (enforced by `make check-format-seams`).
- [docs/adr/0003-device-runtime-and-backend-seams.md](docs/adr/0003-device-runtime-and-backend-seams.md) — Shared Metal/HIP device runtimes, zero-GPU isolation, and backend decomposition seams (enforced by `make check-runtime-seams`).
- [docs/adr/0004-single-source-state-and-memory-geometry.md](docs/adr/0004-single-source-state-and-memory-geometry.md) — Single-source zero-GPU state, scratch, and partition memory geometry (enforced by `make check-format-seams`, `make check-runtime-seams`, and `make check-serving-seams`).
- [docs/adr/0005-shared-http-transport-and-option-schema.md](docs/adr/0005-shared-http-transport-and-option-schema.md) — Shared RFC 9112 HTTP/1.1 transport, serving intake, and zero-GPU option schema (enforced by `make check-serving-seams`).
- [docs/adr/0006-project-structure-and-build-architecture.md](docs/adr/0006-project-structure-and-build-architecture.md) — Layered `src/` library DAG, CMake + Ninja build, `<= 800` LOC ceiling, and ongoing `tools/loc_budget.json` ratchet (enforced by `make check-architecture`).
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — Community standards.

## Development Setup

Cinder targets Apple Silicon macOS (`arm64`, macOS 15.0+) with **System Integrity Protection (SIP) enabled**.

- **Metal-only / CPU development** requires an Apple Silicon Mac, Xcode Command Line Tools (`clang`, `make`), CMake (`>= 3.25`) + Ninja (`brew install cmake ninja`), and the [`macrdna`](https://github.com/trozzelle/macrdna) SDK (`brew install trozzelle/tap/macrdna` or `MACRDNA_HOME`) for building `cinder-infer`/`cinder-serve` against `libmacrdna_metal.dylib`. No AMD eGPU or `TinyGPU.app` is needed to run the offline test suites or Metal 4 engine tests.
- **R9700 HIP 7 development** additionally requires an AMD Radeon AI PRO R9700 over Thunderbolt 5 and `macrdna` (`macrdna setup` for `TinyGPU.app`, `macrdnad`, `libamdhip64.dylib`, and `macrdna-hipcc`).

## Building & Testing

```sh
# Architecture & seam guards for ADRs 0002–0006 (also run automatically by test-asan-cpu / test-asan)
make check-architecture check-format-seams check-runtime-seams check-serving-seams

# Core CLI, engine, and server (no eGPU required)
make -j"$(sysctl -n hw.ncpu)" cli engine serve

# Headless ASan/UBSan offline test suite (matches CI; no eGPU or Metal required)
make -j"$(sysctl -n hw.ncpu)" test-asan-cpu

# Full ASan/UBSan suite including Metal 4 tests (requires Apple Silicon Metal)
make -j"$(sysctl -n hw.ncpu)" test-asan

# llvm-cov offline coverage report over the headless CPU suite (build/cmake-cov/)
make coverage

# Installer, prefix staging, Mach-O relocatability, dist archive, .pkg & Homebrew formula checks
make test-cinder-install

# Shell, Python, GitHub Actions, and Markdown link linters
make lint

# Formatting checks (changed C/C++/ObjC++ lines via git-clang-format + ruff format)
make format-check

# libFuzzer + ASan/UBSan smoke harnesses (standalone replay fallback when libFuzzer is absent)
make fuzz FUZZ_SECONDS=10

# Compile R9700 gfx1201 HSACO kernels via macrdna-hipcc
make engine-hsaco
```

CI runs the build and offline suites on `macos-15`, and runs PR Conventional Commits title validation, `make lint`, `make format-check`, and `make fuzz FUZZ_SECONDS=10` on `ubuntu-24.04`.

To run local lint, format, and fuzz targets, install `shellcheck`, `actionlint`, `ruff`, `lychee`, and `clang-format` / `clang` with libFuzzer (included with Homebrew `llvm@22`). An opt-in `.pre-commit-config.yaml` mirrors `make lint` and `make format-check` before each commit (`pre-commit install`).

If you are running concurrent Metal and R9700 jobs across terminals or `git worktree`s, coordinate live GPU access with `macrdna gpu run --device <metal|r9700|both> -- <cmd...>`.
## Pull Request Guidelines

1. **Branching:** Never commit directly to `main`. Create a typed branch from `main` (e.g., `feat/<topic>`, `fix/<topic>`, `refactor/<topic>`, `test/<topic>`, `docs/<topic>`).
2. **Conventional Commits:** Use `<type>(<scope>): <summary>` for commit messages and PR titles (e.g., `feat(engine): ...`, `fix(cli): ...`, `docs: ...`).
3. **Clean builds, seams & LOC ratchet:** Code and build changes must compile cleanly with `-Wall -Wextra -Werror` and pass `make check-architecture check-format-seams check-runtime-seams check-serving-seams`, relevant offline unit tests, and `make test-asan-cpu` (plus `make test-asan` when touching Metal or engine code). Keep new files `<= 800` LOC; legacy files in `tools/loc_budget.json` are burned down opportunistically as an ongoing improvement and may never grow past their recorded ceilings.
4. **Honest backend verification:** In every code PR description, explicitly state each affected backend/platform as **`verified`** (with exact commands/models run) or **`unrun`** (for example: `CPU: verified | Metal 4: verified | R9700 HIP: unrun (mock-only)`). Never claim live R9700 parity without output from an attached R9700.
5. **Licensing:** By contributing to Cinder, you agree that your contributions will be licensed under the repository's [MIT License](LICENSE) (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for upstream component license boundaries).
