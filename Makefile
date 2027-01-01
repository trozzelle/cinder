# Thin GNU Make shim delegating to CMake + Ninja (ADR 0006).
# Ninja and CTest handle multi-core parallelism internally; .NOTPARALLEL
# prevents concurrent `make -j cli engine serve` invocations from racing
# on the same CMake preset build directory.
.NOTPARALLEL:

CMAKE ?= cmake
CTEST ?= ctest
CARGO ?= cargo
NPM ?= npm
NCPU ?= $(shell sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)

MACOS_MIN_VERSION ?= $(or $(MACOSX_DEPLOYMENT_TARGET),15.0)
CUDA_ARCH ?= auto
FUZZ_SECONDS ?= 10
FUZZ_CC ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang /usr/local/opt/llvm@22/bin/clang /opt/homebrew/opt/llvm/bin/clang /usr/local/opt/llvm/bin/clang)),$(shell command -v clang 2>/dev/null),cc)
FUZZ_CXX ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang++ /usr/local/opt/llvm@22/bin/clang++ /opt/homebrew/opt/llvm/bin/clang++ /usr/local/opt/llvm/bin/clang++)),$(shell command -v clang++ 2>/dev/null),c++)

_CINDER_GIT_VERSION := $(shell git describe --tags --always 2>/dev/null | sed -E 's/^v([0-9])/\1/')
_CINDER_DEFAULT_VERSION := $(if $(_CINDER_GIT_VERSION),$(_CINDER_GIT_VERSION),0.1.0-dev)
ifeq ($(origin CINDER_VERSION),undefined)
ifeq ($(origin VERSION),undefined)
CINDER_VERSION := $(_CINDER_DEFAULT_VERSION)
else
CINDER_VERSION := $(VERSION)
endif
endif

_CINDER_GIT_BUILD_ID := $(shell git describe --always --dirty 2>/dev/null)
_CINDER_DEFAULT_BUILD_ID := $(if $(_CINDER_GIT_BUILD_ID),$(_CINDER_GIT_BUILD_ID),nogit)
ifeq ($(origin CINDER_BUILD_ID),undefined)
CINDER_BUILD_ID := $(_CINDER_DEFAULT_BUILD_ID)
endif

_MACRDNA_PREFIX_ARG := $(or $(MACRDNA_PREFIX),$(MACRDNA_HOME))
_MACNV_PREFIX_ARG := $(or $(MACNV_PREFIX),$(MACNV_HOME))
_CARGO_PATH := $(shell command -v "$(CARGO)" 2>/dev/null)
_CMAKE_CARGO_ARG := $(if $(filter-out file,$(origin CARGO)),-DCARGO_EXECUTABLE=$(or $(_CARGO_PATH),$(CARGO)),$(if $(_CARGO_PATH),-DCARGO_EXECUTABLE=$(_CARGO_PATH)))

CMAKE_RELEASE_ARGS := \
	-DCINDER_MACOS_MIN_VERSION=$(MACOS_MIN_VERSION) \
	-DCINDER_VERSION=$(CINDER_VERSION) \
	-DCINDER_BUILD_ID=$(CINDER_BUILD_ID) \
	-DCINDER_CUDA_ARCH=$(CUDA_ARCH) \
	$(if $(_MACRDNA_PREFIX_ARG),-DMACRDNA_PREFIX=$(_MACRDNA_PREFIX_ARG)) \
	$(if $(_MACNV_PREFIX_ARG),-DMACNV_PREFIX=$(_MACNV_PREFIX_ARG))

CMAKE_ASAN_ARGS := \
	-DCINDER_MACOS_MIN_VERSION=$(MACOS_MIN_VERSION) \
	-DCINDER_VERSION=$(CINDER_VERSION) \
	-DCINDER_BUILD_ID=$(CINDER_BUILD_ID) \
	$(if $(_MACRDNA_PREFIX_ARG),-DMACRDNA_PREFIX=$(_MACRDNA_PREFIX_ARG))

.PHONY: all cli engine serve tui test-tui webui test-webui engine-metallib engine-hsaco engine-cubin \
	check-hsaco-scratch test-asan test-asan-cpu test-asan-cpu-bins run-asan-cpu-tests \
	test-asan-metal-bins test-cinder-install test-dock-agent exact-gate perf-gate \
	fuzz fuzz-bins run-fuzz coverage \
	check-format-seams check-runtime-seams check-serving-seams check-architecture \
	lint lint-sh lint-py lint-ci lint-docs format format-check \
	install dist pkg clean

all: cli engine serve

cli:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target cinder

engine-metallib:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target cinder_metallib cinder_metal4_metallib

engine:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target cinder-infer cinder-serve cinder_metallib cinder_metal4_metallib

serve:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target cinder-serve cinder_metallib cinder_metal4_metallib

engine-hsaco:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target cinder_hsaco

check-hsaco-scratch: engine-hsaco
	scripts/check-hsaco-scratch.sh --require-tools build/engine/r9700_ops.hsaco

engine-cubin:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target cinder_cubin

tui:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS) $(_CMAKE_CARGO_ARG)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target cinder_tui

test-tui:
	$(CARGO) test --locked --manifest-path tui/Cargo.toml

webui:
	$(NPM) --prefix web ci --no-audit --no-fund
	$(NPM) --prefix web run build
	rm -rf build/share/cinder/ui
	mkdir -p build/share/cinder/ui
	cp -R web/dist/. build/share/cinder/ui/

test-webui: webui
	$(NPM) --prefix web run typecheck
	$(NPM) --prefix web run test
	$(NPM) --prefix web run test:e2e

# ---------------------------------------------------------------------------
# Mechanical architecture & seam guards
# ---------------------------------------------------------------------------

check-format-seams:
	bash scripts/check-format-seams.sh --self-test

check-runtime-seams:
	bash scripts/check-runtime-seams.sh --self-test

check-serving-seams:
	bash scripts/check-serving-seams.sh --self-test

check-architecture:
	python3 tools/check_architecture.py --self-test

# ---------------------------------------------------------------------------
# ASan + UBSan test suites & kernel gates (CTest)
# ---------------------------------------------------------------------------

test-asan-cpu-bins:
	@$(CMAKE) --preset asan $(CMAKE_ASAN_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset asan --target cinder_asan_cpu_tests

test-asan-metal-bins:
	@$(CMAKE) --preset asan $(CMAKE_ASAN_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset asan --target cinder_asan_metal_tests

run-asan-cpu-tests: test-asan-cpu-bins
	@$(CTEST) --preset asan-cpu -j "$(NCPU)" --output-on-failure

test-asan-cpu: check-format-seams check-runtime-seams check-serving-seams check-architecture run-asan-cpu-tests

test-asan: test-asan-cpu test-asan-metal-bins
	@$(CTEST) --preset asan-metal --output-on-failure

exact-gate:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target test_engine_kernel_gate cinder_metallib cinder_metal4_metallib
	./build/cmake-release/test_engine_kernel_gate --backend metal --mode exact --matmul-path all

perf-gate:
	@$(CMAKE) --preset release $(CMAKE_RELEASE_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset release --target test_engine_kernel_gate cinder_metallib cinder_metal4_metallib
	./build/cmake-release/test_engine_kernel_gate --backend metal --mode perf --matmul-path all

test-dock-agent:
	python3 -m unittest tests/unit/tools/test_cinder_dock_agent.py

test-cinder-install:
	bash tests/cli/test_cinder_install.sh

# ---------------------------------------------------------------------------
# Zero-GPU fuzzing & LLVM source coverage
# ---------------------------------------------------------------------------

fuzz-bins:
	@$(CMAKE) --preset fuzz -DCMAKE_C_COMPILER="$(FUZZ_CC)" -DCMAKE_CXX_COMPILER="$(FUZZ_CXX)" -DCINDER_FUZZ_SECONDS=$(FUZZ_SECONDS) -DCINDER_MACOS_MIN_VERSION=$(MACOS_MIN_VERSION)
	@MAKEFLAGS= $(CMAKE) --build --preset fuzz

run-fuzz: fuzz-bins
	@$(CTEST) --preset fuzz -j "$(NCPU)" --output-on-failure

fuzz: run-fuzz

LLVM_PROFDATA ?= $(or $(shell xcrun --find llvm-profdata 2>/dev/null),$(shell command -v llvm-profdata 2>/dev/null),llvm-profdata)
LLVM_COV ?= $(or $(shell xcrun --find llvm-cov 2>/dev/null),$(shell command -v llvm-cov 2>/dev/null),llvm-cov)

coverage:
	@command -v "$(LLVM_PROFDATA)" >/dev/null 2>&1 || { echo "error: llvm-profdata not found" >&2; exit 1; }
	@command -v "$(LLVM_COV)" >/dev/null 2>&1 || { echo "error: llvm-cov not found" >&2; exit 1; }
	@rm -rf build/cmake-cov
	@$(CMAKE) --preset coverage $(CMAKE_ASAN_ARGS)
	@MAKEFLAGS= $(CMAKE) --build --preset coverage --target cinder_asan_cpu_tests
	@$(CTEST) --preset coverage -j "$(NCPU)" --output-on-failure
	@"$(LLVM_PROFDATA)" merge -sparse build/cmake-cov/*.profraw -o build/cmake-cov/coverage.profdata
	@objs=""; first=""; \
	for obj in build/cmake-cov/test_*; do \
		[ -f "$$obj" ] && [ -x "$$obj" ] || continue; \
		case "$$obj" in *.dylib|*_metal|*/test_engine_kernel_gate) continue ;; esac; \
		if [ -z "$$first" ]; then first="$$obj"; else objs="$$objs -object $$obj"; fi; \
	done; \
	"$(LLVM_COV)" report "$$first" $$objs \
		-instr-profile=build/cmake-cov/coverage.profdata \
		-ignore-filename-regex='(^|/)(tests|third_party)/'

# ---------------------------------------------------------------------------
# Packaging & installation
# ---------------------------------------------------------------------------

install:
	bash scripts/install-prefix.sh $(if $(PREFIX),--prefix "$(PREFIX)") $(if $(BIN_DIR),--bin-dir "$(BIN_DIR)") $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(NO_SYMLINK),--no-symlink) --version "$(CINDER_VERSION)"

dist:
	bash scripts/install-prefix.sh --dist-dir "$(if $(DIST_DIR),$(DIST_DIR),dist)" --version "$(CINDER_VERSION)" $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(STAGE_EXISTING),--stage-existing)

pkg: dist
	bash scripts/build-pkg.sh \
		--archive "$(if $(DIST_DIR),$(DIST_DIR),dist)/cinder-$(CINDER_VERSION)-macos-arm64.tar.gz" \
		--version "$(CINDER_VERSION)" \
		--output "$(if $(DIST_DIR),$(DIST_DIR),dist)/cinder-$(CINDER_VERSION)-macos-arm64.pkg"

# ---------------------------------------------------------------------------
# Linting & formatting
# ---------------------------------------------------------------------------

SHELLCHECK ?= shellcheck
ACTIONLINT ?= actionlint
RUFF ?= ruff
LYCHEE ?= lychee
CLANG_FORMAT ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang-format /usr/local/opt/llvm@22/bin/clang-format)),$(shell command -v clang-format 2>/dev/null),$(firstword $(wildcard /opt/homebrew/opt/llvm/bin/clang-format /usr/local/opt/llvm/bin/clang-format)),clang-format)
FORMAT_BASE ?=
FORMAT_ALL ?= 0

LINT_SH_FILES := install.sh $(sort $(wildcard scripts/*.sh tests/*.sh tests/*/*.sh))
LINT_PY_FILES := $(sort $(wildcard tools/*.py tests/*.py tests/*/*.py tests/*/*/*.py))
FORMAT_CPP_PATHSPEC := apps include src tests ':(exclude)third_party'
FORMAT_CPP_EXTS := c,h,cpp,hpp,cc,mm,m
FORMAT_CPP_REGEX := \.(c|h|cpp|hpp|cc|mm|m)$$

format_base_sh = ref="$(FORMAT_BASE)"; if [ -z "$$ref" ]; then if git rev-parse --verify -q origin/main >/dev/null; then ref="origin/main"; elif git rev-parse --verify -q main >/dev/null; then ref="main"; else ref="HEAD~1"; fi; fi; base=$$(git merge-base HEAD "$$ref" 2>/dev/null || echo "$$ref")

lint-sh:
	@command -v "$(SHELLCHECK)" >/dev/null 2>&1 || { echo "error: shellcheck not found (brew install shellcheck)" >&2; exit 1; }
	@echo "==> shellcheck ($(words $(LINT_SH_FILES)) scripts)"
	@"$(SHELLCHECK)" $(LINT_SH_FILES)

lint-py:
	@command -v "$(RUFF)" >/dev/null 2>&1 || { echo "error: ruff not found (brew install ruff)" >&2; exit 1; }
	@echo "==> ruff ($(LINT_PY_FILES))"
	@"$(RUFF)" check $(LINT_PY_FILES)
	@"$(RUFF)" format --check $(LINT_PY_FILES)

lint-ci:
	@command -v "$(ACTIONLINT)" >/dev/null 2>&1 || { echo "error: actionlint not found (brew install actionlint)" >&2; exit 1; }
	@echo "==> actionlint"
	@"$(ACTIONLINT)"

lint-docs:
	@command -v "$(LYCHEE)" >/dev/null 2>&1 || { echo "error: lychee not found (brew install lychee)" >&2; exit 1; }
	@echo "==> lychee (markdown links)"
	@git ls-files -- '*.md' | xargs "$(LYCHEE)" --offline --no-progress --include-fragments

lint: lint-sh lint-py lint-ci lint-docs

format:
	@command -v "$(CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }
	@if [ "$(FORMAT_ALL)" = "1" ]; then \
		files=$$(git ls-files -- $(FORMAT_CPP_PATHSPEC) | grep -E '$(FORMAT_CPP_REGEX)'); \
		[ -z "$$files" ] || printf '%s\n' "$$files" | xargs "$(CLANG_FORMAT)" -i; \
	else \
		$(format_base_sh); \
		if ! git rev-parse --verify -q "$$base^{commit}" >/dev/null; then \
			echo "==> format_diff skipped (base ref '$$base' unavailable)"; \
		else \
			python3 tools/format_diff.py --base "$$base" --clang-format "$(CLANG_FORMAT)" --extensions "$(FORMAT_CPP_EXTS)" -- $(FORMAT_CPP_PATHSPEC); \
		fi; \
	fi
	@if command -v "$(RUFF)" >/dev/null 2>&1; then "$(RUFF)" format $(LINT_PY_FILES); fi

format-check:
	@command -v "$(CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }
	@if [ "$(FORMAT_ALL)" = "1" ]; then \
		echo "==> clang-format --dry-run --Werror (all tracked C/C++/Objective-C++ files)"; \
		files=$$(git ls-files -- $(FORMAT_CPP_PATHSPEC) | grep -E '$(FORMAT_CPP_REGEX)'); \
		[ -z "$$files" ] || printf '%s\n' "$$files" | xargs "$(CLANG_FORMAT)" --dry-run --Werror; \
	else \
		$(format_base_sh); \
		if ! git rev-parse --verify -q "$$base^{commit}" >/dev/null; then \
			echo "==> format_diff skipped (base ref '$$base' unavailable)"; \
		else \
			echo "==> format_diff --check $$base"; \
			python3 tools/format_diff.py --check --base "$$base" --clang-format "$(CLANG_FORMAT)" --extensions "$(FORMAT_CPP_EXTS)" -- $(FORMAT_CPP_PATHSPEC); \
		fi; \
	fi
	@command -v "$(RUFF)" >/dev/null 2>&1 || { echo "error: ruff not found (brew install ruff)" >&2; exit 1; }
	@echo "==> ruff format --check ($(LINT_PY_FILES))"
	@"$(RUFF)" format --check $(LINT_PY_FILES)

clean:
	rm -rf build
	@if [ -L compile_commands.json ]; then rm -f compile_commands.json; fi
