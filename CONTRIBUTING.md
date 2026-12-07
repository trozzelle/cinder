# Contributing to Cinder

Thank you for your interest in contributing to Cinder!

## Before You Start

Please read these core project documents to understand Cinder's architecture, terminology, and invariants:

- [CONTEXT.md](CONTEXT.md) — Canonical terminology, component boundaries, and non-negotiable invariants.
- [AGENTS.md](AGENTS.md) — Contributor engineering standards, verification discipline, and PR workflow.
- [docs/DESIGN.md](docs/DESIGN.md) — System architecture (`cinderd`, Cinder Wire v2, Metal ↔ R9700 fabric, dual-GPU inference engine).
- [docs/adr/0001-uniform-slab-bundle-wire-v2.md](docs/adr/0001-uniform-slab-bundle-wire-v2.md) — Uniform Slab Bundle wire framing contract.
- [docs/adr/0002-weight-format-encapsulation-contract.md](docs/adr/0002-weight-format-encapsulation-contract.md) — Weight-format encapsulation seams (enforced by `make check-format-seams`).
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — Community standards.

## Development Setup

Cinder targets Apple Silicon macOS (`arm64`, macOS 15.0+) with **System Integrity Protection (SIP) enabled**.

- **Metal-only / CPU development** requires only an Apple Silicon Mac, Xcode Command Line Tools (`clang`, `make`), and Homebrew (optional for HIP/Vulkan builds). No AMD eGPU or `TinyGPU.app` is needed to run the offline test suites or Metal 4 engine tests.
- **R9700 HIP 7 / daemon development** additionally requires an AMD Radeon AI PRO R9700 over Thunderbolt 5, unmodified Apple-signed `TinyGPU.app`, and Homebrew `llvm@22`, `lld@22`, `cmake`, and `ninja`.

## Building & Testing

```sh
# Format-encapsulation seam guard (required for all changes)
make check-format-seams

# Core CLI, engine, and server (no eGPU required)
make cli engine serve

# Headless ASan/UBSan offline test suite (matches CI; no eGPU or Metal required)
make test-asan-cpu

# Full ASan/UBSan suite including Metal 4 tests (requires Apple Silicon Metal)
make test-asan

# Installer, prefix staging, Mach-O relocatability, dist archive & Homebrew formula checks
make test-cinder-install

# Daemon build (fetches pinned third_party/mac_linuxgpu on first run)
make lib-cinder && make cinderd
```

If you are running concurrent Metal and R9700 jobs across terminals or `git worktree`s, coordinate live GPU access with `cinder gpu run --device <metal|r9700|both> -- <cmd...>`.

## Pull Request Guidelines

1. **Branching:** Never commit directly to `main`. Create a typed branch from `main` (e.g., `feat/<topic>`, `fix/<topic>`, `refactor/<topic>`, `test/<topic>`, `docs/<topic>`).
2. **Conventional Commits:** Use `<type>(<scope>): <summary>` for commit messages and PR titles (e.g., `feat(engine): ...`, `fix(cli): ...`, `docs: ...`).
3. **Clean builds & tests:** Code and build changes must compile cleanly with `-Wall -Wextra -Werror` and pass `make check-format-seams`, relevant offline unit tests, and `make test-asan-cpu` (plus `make test-asan` when touching Metal or engine code).
4. **Honest backend verification:** In every code PR description, explicitly state each affected backend/platform as **`verified`** (with exact commands/models run) or **`unrun`** (for example: `CPU: verified | Metal 4: verified | R9700 HIP: unrun (mock-only)`). Never claim live R9700 parity without output from an attached R9700.
5. **Upstream submodule hygiene:** Keep `third_party/mac_linuxgpu` unmodified; route any host-mode build adjustments through `mk/cinder_lib.mk` or Cinder's `src/` wrappers.
6. **Licensing:** By contributing to Cinder, you agree that your contributions will be licensed under the repository's [MIT License](LICENSE) (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for upstream component license boundaries).
