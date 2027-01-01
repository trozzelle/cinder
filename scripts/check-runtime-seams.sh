#!/usr/bin/env bash
#
# scripts/check-runtime-seams.sh — Mechanical enforcement of ADR 0003
# (docs/adr/0003-device-runtime-and-backend-seams.md).
#
# Verifies:
#   1. Single Metal bring-up owner (src/backend/metal/metal_runtime.{h,mm})
#   2. Single HIP/CUDA bring-up owner (src/backend/hip/hip_runtime.{h,cpp})
#   3. Single canonical ggml_type_index definition in src/quant/quant_format.h
#   4. Zero-GPU transitive include isolation on src/fit/**/*.{h,cpp},
#      src/core/engine_{options,config}.h, src/backend/common/scope_capture.{h,cpp},
#      and src/core/snapshot_disk_codec.{h,cpp}
#   5. Zero dflash2 or eagle3 method declarations in src/backend/common/backend.h
#   6. Single-entry SpecDrafter contract in src/runtime/spec/spec_drafter.h
#      (zero legacy propose_slot0( / commit_slot0( declarations;
#      propose_slot0_round( / commit_slot0_round( present)
#
# Pass --self-test to run built-in positive/negative self-checks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

exec python3 - "$REPO_ROOT" "$@" <<'PYEOF'
from __future__ import annotations

import pathlib
import re
import sys
import tempfile

REPO_ROOT = pathlib.Path(sys.argv[1])
ARGS = sys.argv[2:]
SELF_TEST = "--self-test" in ARGS

RAW_STR_START_RE = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')

# Check 1: Metal bring-up owner
METAL_OWNERS = frozenset({"src/backend/metal/metal_runtime.h", "src/backend/metal/metal_runtime.mm"})
METAL_TRANSITIONAL_ALLOWLIST = frozenset()
METAL_CREATE_PAT = re.compile(r"\b(?:macrdna_metal_ctx_create|MTLCreateSystemDefaultDevice)\b")

# Check 2: HIP/CUDA bring-up owner
HIP_OWNERS = frozenset({"src/backend/hip/hip_runtime.h", "src/backend/hip/hip_runtime.cpp"})
NON_GPU_DLOPEN_ALLOWLIST = frozenset(
    {
        "src/modalities/tts/kokoro/kokoro_g2p.cpp",  # dynamic lookup of libespeak-ng C API (non-GPU)
    }
)
HIP_TRANSITIONAL_ALLOWLIST = frozenset()
HIP_DLOPEN_PAT = re.compile(r"\bdlopen\s*\(")
HIP_MODLOAD_PAT = re.compile(r"\b(?:hipModuleLoadData|hipModuleLoad|cuModuleLoadData|cuModuleLoad)\b")

# Check 3: Canonical GGML index uniqueness
GGML_INDEX_DEF_PAT = re.compile(r"\bint\s+ggml_type_index\s*\(")
GGML_VARIANT_PAT = re.compile(r"\bggml_variant\s*\(")

# Check 4: Zero-GPU transitive include isolation
INCLUDE_RE = re.compile(r'^\s*#\s*(?:include|import)\s*([<"])([^>"]+)[>"]', re.MULTILINE)
FORBIDDEN_ZERO_GPU_EXACT = frozenset(
    {
        "scheduler.h",
        "backend.h",
        "metal_runtime.h",
        "metal_residency.h",
        "metal_quant_ops.h",
        "hip_runtime.h",
        "hip_graph_cache.h",
        "hip_quant_ops.h",
        "cuda.h",
        "cuda_runtime.h",
    }
)
FORBIDDEN_ZERO_GPU_PREFIXES = (
    "macrdna/",
    "Metal/",
    "Foundation/",
    "hip/",
    "cuda",
    "objc/",
)

# Check 5: Zero dflash2 / eagle3 drafter method declarations in src/backend/common/backend.h (ADR 0003)
BACKEND_DRAFTER_DECL_PAT = re.compile(r"\b\w*(?:dflash2|eagle3)\w*\s*\(", re.IGNORECASE)

# Check 6: Single-entry SpecDrafter contract in src/runtime/spec/spec_drafter.h (ADR 0003)
LEGACY_SPEC_ENTRY_PAT = re.compile(r"\b(?:propose_slot0|commit_slot0)\s*\(")
CANONICAL_SPEC_ENTRY_PATS = (
    re.compile(r"\bpropose_slot0_round\s*\("),
    re.compile(r"\bcommit_slot0_round\s*\("),
)


def strip_c_comments_and_strings(src: str, *, keep_strings: bool = False) -> str:
    """Strip C/C++ // and /* ... */ comments (and optionally string literals)
    while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ("R", "u", "U", "L"):
            prev_is_ident = i > 0 and (src[i - 1].isalnum() or src[i - 1] == "_")
            if not prev_is_ident:
                rm = RAW_STR_START_RE.match(src, i)
                if rm:
                    delim = rm.group(1)
                    end_marker = ")" + delim + '"'
                    body_start = rm.end()
                    end_pos = src.find(end_marker, body_start)
                    if end_pos == -1:
                        chunk = src[i:]
                        i = n
                    else:
                        chunk = src[i : end_pos + len(end_marker)]
                        i = end_pos + len(end_marker)
                    out.append(chunk if keep_strings else "\n" * chunk.count("\n"))
                    continue

        # Numeric literal with optional C++14 digit separators (e.g., 1'000, 0x1'0000ULL)
        if ch.isdigit() and not (i > 0 and (src[i - 1].isalnum() or src[i - 1] == "_")):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "'")):
                j += 1
            out.append(src[i:j])
            i = j
            continue

        if ch == '"':
            start = i
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
                if c == '"' or c == "\n":
                    break
            chunk = src[start:i]
            out.append(chunk if keep_strings else ('""' + "\n" * chunk.count("\n")))
            continue

        if ch == "'":
            start = i
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
                if c == "'" or c == "\n":
                    break
            chunk = src[start:i]
            out.append(chunk if keep_strings else ("''" + "\n" * chunk.count("\n")))
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            end = src.find("\n", i + 2)
            if end == -1:
                i = n
            else:
                out.append("\n")
                i = end + 1
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            if end == -1:
                out.append("\n" * src[i:].count("\n"))
                i = n
            else:
                out.append("\n" * src[i : end + 2].count("\n"))
                i = end + 2
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def check_forbidden_zero_gpu_inc(inc: str) -> bool:
    norm = inc.strip()
    if norm in FORBIDDEN_ZERO_GPU_EXACT:
        return True
    base = norm.rsplit("/", 1)[-1]
    if base in FORBIDDEN_ZERO_GPU_EXACT:
        return True
    return any(norm.startswith(pfx) for pfx in FORBIDDEN_ZERO_GPU_PREFIXES)


def walk_zero_gpu_includes(root: pathlib.Path, entry_rel: str) -> list[str]:
    errs: list[str] = []
    src_dir = root / "src"
    visited: set[str] = set()

    def visit(rel_path: str, chain: list[str]) -> None:
        p = root / rel_path
        if not p.is_file() or rel_path in visited:
            return
        visited.add(rel_path)
        src = strip_c_comments_and_strings(p.read_text(encoding="utf-8"), keep_strings=True)
        cur_dir = p.parent
        for m in INCLUDE_RE.finditer(src):
            delim = m.group(1)
            inc = m.group(2)
            if check_forbidden_zero_gpu_inc(inc):
                errs.append(
                    f"{entry_rel}: forbidden GPU/scheduler include '{inc}' via {' -> '.join([*chain, inc])}"
                )
                continue
            if delim == '"':
                nxt: pathlib.Path | None = None
                for cand in (cur_dir / inc, src_dir / inc):
                    if cand.is_file():
                        nxt = cand
                        break
                if nxt is not None:
                    nxt_rel = nxt.resolve().relative_to(root.resolve()).as_posix()
                    visit(nxt_rel, [*chain, nxt_rel])

    visit(entry_rel, [entry_rel])
    return errs


def run_repo_checks(root: pathlib.Path) -> list[str]:
    errors: list[str] = []

    def read_rel(rel: str) -> str:
        p = root / rel
        if not p.is_file():
            errors.append(f"missing expected file: {rel}")
            return ""
        return p.read_text(encoding="utf-8")

    for req in (
        "src/backend/metal/metal_runtime.h",
        "src/backend/metal/metal_runtime.mm",
        "src/backend/hip/hip_runtime.h",
        "src/backend/hip/hip_runtime.cpp",
        "src/formats/weight_materializer.h",
        "src/formats/weight_materializer.cpp",
        "src/quant/quant_format.h",
        "src/backend/metal/quant/metal_quant_ops.mm",
        "src/backend/hip/quant/hip_quant_ops.cpp",
        "src/fit/model_fit.h",
        "src/backend/common/backend.h",
        "src/runtime/spec/spec_drafter.h",
    ):
        if not (root / req).is_file():
            errors.append(f"missing expected file: {req}")

    for scan_dir in (root / "src", root / "apps"):
        if not scan_dir.is_dir():
            continue
        for path in sorted(scan_dir.rglob("*")):
            if not path.is_file() or path.suffix not in (".h", ".cpp", ".mm", ".metal", ".hip"):
                continue
            rel = path.relative_to(root).as_posix()
            raw = path.read_text(encoding="utf-8")
            code = strip_c_comments_and_strings(raw, keep_strings=False)

            # Check 1: Single Metal bring-up owner
            if rel not in METAL_OWNERS and rel not in METAL_TRANSITIONAL_ALLOWLIST:
                if METAL_CREATE_PAT.search(code):
                    errors.append(
                        f"{rel}: direct Metal bring-up forbidden outside src/backend/metal/metal_runtime.{{h,mm}} (ADR 0003)"
                    )

            # Check 2: Single HIP/CUDA bring-up owner
            if rel not in HIP_OWNERS and rel not in HIP_TRANSITIONAL_ALLOWLIST:
                if rel not in NON_GPU_DLOPEN_ALLOWLIST and HIP_DLOPEN_PAT.search(code):
                    errors.append(
                        f"{rel}: direct dlopen() forbidden outside src/backend/hip/hip_runtime.{{h,cpp}} (ADR 0003)"
                    )
                if HIP_MODLOAD_PAT.search(code):
                    errors.append(
                        f"{rel}: direct HIP/CUDA module load forbidden outside src/backend/hip/hip_runtime.{{h,cpp}} (ADR 0003)"
                    )

            # Check 3: No duplicate ggml_type_index / legacy ggml_variant
            if rel != "src/quant/quant_format.h":
                if GGML_INDEX_DEF_PAT.search(code):
                    errors.append(
                        f"{rel}: duplicate ggml_type_index() definition; use src/quant/quant_format.h"
                    )
                if GGML_VARIANT_PAT.search(code):
                    errors.append(
                        f"{rel}: legacy ggml_variant() reference; use ggml_type_index() from src/quant/quant_format.h"
                    )

    qf_src = read_rel("src/quant/quant_format.h")
    if qf_src:
        qf_code = strip_c_comments_and_strings(qf_src, keep_strings=False)
        if not GGML_INDEX_DEF_PAT.search(qf_code) or "kGgmlTypeCount" not in qf_code:
            errors.append(
                "src/quant/quant_format.h: missing canonical kGgmlTypeCount / ggml_type_index()"
            )

    # Check 4: Zero-GPU transitive include isolation (ADR 0004 & ADR 0005)
    zero_gpu_entries: list[str] = [
        "src/core/engine_options.h",
        "src/core/engine_config.h",
        "src/core/snapshot_disk_codec.h",
        "src/core/snapshot_disk_codec.cpp",
        "src/backend/common/scope_capture.h",
        "src/backend/common/scope_capture.cpp",
    ]
    fit_dir = root / "src/fit"
    if fit_dir.is_dir():
        for path in sorted(fit_dir.rglob("*")):
            if path.is_file() and path.suffix in (".h", ".cpp"):
                zero_gpu_entries.append(path.relative_to(root).as_posix())
    for rel in dict.fromkeys(zero_gpu_entries):
        if (root / rel).is_file():
            errors.extend(walk_zero_gpu_includes(root, rel))

    # Check 5: Zero dflash2 or eagle3 method declarations in src/backend/common/backend.h
    backend_src = read_rel("src/backend/common/backend.h")
    if backend_src:
        backend_code = strip_c_comments_and_strings(backend_src, keep_strings=False)
        for m in BACKEND_DRAFTER_DECL_PAT.finditer(backend_code):
            errors.append(
                f"src/backend/common/backend.h: drafter-specific declaration '{m.group(0).rstrip('(').strip()}' "
                "forbidden; use SidecarDrafterHost (ADR 0003)"
            )

    # Check 6: Single-entry SpecDrafter contract in src/runtime/spec/spec_drafter.h
    spec_src = read_rel("src/runtime/spec/spec_drafter.h")
    if spec_src:
        spec_code = strip_c_comments_and_strings(spec_src, keep_strings=False)
        for m in LEGACY_SPEC_ENTRY_PAT.finditer(spec_code):
            errors.append(
                f"src/runtime/spec/spec_drafter.h: legacy entry '{m.group(0).rstrip('(').strip()}()' "
                "forbidden; use propose_slot0_round()/commit_slot0_round() (ADR 0003)"
            )
        for pat in CANONICAL_SPEC_ENTRY_PATS:
            if not pat.search(spec_code):
                errors.append(
                    f"src/runtime/spec/spec_drafter.h: missing canonical SpecDrafter entry matching "
                    f"'{pat.pattern}' (ADR 0003)"
                )

    return errors


def _write_tree(root: pathlib.Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def run_self_tests() -> None:
    good = {
        "src/backend/metal/metal_runtime.h": "#pragma once\n",
        "src/backend/metal/metal_runtime.mm": "int x = macrdna_metal_ctx_create(nullptr);\n",
        "src/backend/hip/hip_runtime.h": "#pragma once\n",
        "src/backend/hip/hip_runtime.cpp": "void *p = dlopen(\"x\", 0); hipModuleLoadData(nullptr, nullptr);\n",
        "src/formats/weight_materializer.h": "#pragma once\n",
        "src/formats/weight_materializer.cpp": "int f() { return 0; }\n",
        "src/quant/quant_format.h": (
            "inline constexpr size_t kGgmlTypeCount = 26u;\n"
            "inline int ggml_type_index(GgmlType t) { return 0; }\n"
        ),
        "src/backend/metal/quant/metal_quant_ops.mm": "int k() { return ggml_type_index(GgmlType::F32); }\n",
        "src/backend/hip/quant/hip_quant_ops.cpp": "int k() { return ggml_type_index(GgmlType::F32); }\n",
        "src/modalities/tts/kokoro/kokoro_g2p.cpp": "void *h = ::dlopen(\"libespeak-ng.dylib\", 0);\n",
        "src/core/engine_options.h": "#pragma once\n",
        "src/fit/model_fit.h": '#include "core/engine_options.h"\n',
        "src/backend/common/backend.h": (
            "// (DFlash2, EAGLE-3 sidecar capability)\n"
            "class ComputeBackend { public: virtual SidecarDrafterHost *sidecar_drafter_host(); };\n"
        ),
        "src/runtime/spec/spec_drafter.h": (
            "class SpecDrafter {\n"
            "  virtual int propose_slot0_round(const SpecProposeContext &, SpecProposeOutcome &) = 0;\n"
            "  virtual int commit_slot0_round(const SpecCommitContext &, SpecCommitOutcome &) = 0;\n"
            "};\n"
        ),
    }

    def run_tree(overrides: dict[str, str | None]) -> list[str]:
        tree = dict(good)
        for k, v in overrides.items():
            if v is None:
                tree.pop(k, None)
            else:
                tree[k] = v
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _write_tree(root, tree)
            return run_repo_checks(root)

    # Positive baseline
    assert run_tree({}) == []
    # Comments/strings mentioning forbidden APIs must not trigger false positives
    assert run_tree(
        {
            "src/runtime/foo.cpp": (
                '// macrdna_metal_ctx_create dlopen("x", 0) hipModuleLoadData\n'
                'const char *s = "MTLCreateSystemDefaultDevice ggml_variant(x)";\n'
            )
        }
    ) == []

    # Negative 1: stray Metal bring-up outside owner + allowlist
    errs = run_tree({"src/runtime/stray.mm": "void f() { macrdna_metal_ctx_create(nullptr); }\n"})
    assert len(errs) == 1 and "direct Metal bring-up" in errs[0], errs
    errs = run_tree({"src/runtime/stray2.mm": "void f() { MTLCreateSystemDefaultDevice(); }\n"})
    assert len(errs) == 1 and "direct Metal bring-up" in errs[0], errs

    # Negative 2: stray HIP/CUDA dlopen or module load outside owner + allowlist
    errs = run_tree({"src/runtime/stray_hip.cpp": 'void f() { dlopen("libamdhip64.dylib", 0); }\n'})
    assert len(errs) == 1 and "direct dlopen()" in errs[0], errs
    errs = run_tree({"src/runtime/stray_cu.cpp": "void f() { cuModuleLoad(nullptr, nullptr); }\n"})
    assert len(errs) == 1 and "direct HIP/CUDA module load" in errs[0], errs

    # Negative 3: duplicate ggml_type_index or legacy ggml_variant
    errs = run_tree(
        {"src/backend/hip/quant/hip_quant_ops.cpp": "int ggml_type_index(GgmlType t) { return 0; }\n"}
    )
    assert len(errs) == 1 and "duplicate ggml_type_index" in errs[0], errs
    errs = run_tree(
        {"src/backend/metal/quant/metal_quant_ops.mm": "int ggml_variant(GgmlType t) { return 0; }\n"}
    )
    assert len(errs) == 1 and "legacy ggml_variant" in errs[0], errs

    # Positive: C++14 digit separators must not swallow subsequent code or look like char literals
    assert (
        run_tree(
            {
                "src/runtime/foo.cpp": (
                    "constexpr int a = 1'000;\n"
                    "constexpr unsigned long long b = 0x1'0000ULL;\n"
                )
            }
        )
        == []
    )

    # Negative: C++14 digit separators must not mask forbidden calls or includes
    errs = run_tree(
        {
            "src/runtime/stray_sep.cpp": (
                'void f() { int a = 1\'000; dlopen("libamdhip64.dylib", 0); int b = 2\'000; }\n'
            )
        }
    )
    assert len(errs) == 1 and "direct dlopen()" in errs[0], errs

    # Negative 4: transitive GPU/scheduler include or #import across src/fit/**/*.{h,cpp}
    errs = run_tree(
        {
            "src/fit/helper.h": '#include "backend.h"\n',
            "src/fit/model_fit.h": '#include "fit/helper.h"\n',
        }
    )
    assert any("src/fit/model_fit.h:" in e and "forbidden GPU/scheduler include 'backend.h'" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/helper.h": "#include <macrdna/metal.h>\n",
            "src/fit/model_fit.h": '#include "fit/helper.h"\n',
        }
    )
    assert any("src/fit/model_fit.h:" in e and "macrdna/metal.h" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/helper.h": "#import <Metal/Metal.h>\n",
            "src/fit/model_fit.h": '#include "fit/helper.h"\n',
        }
    )
    assert any("src/fit/model_fit.h:" in e and "Metal/Metal.h" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/helper.h": "#include <hip/hip_runtime.h>\n",
            "src/fit/model_fit.h": '#include "fit/helper.h"\n',
        }
    )
    assert any("src/fit/model_fit.h:" in e and "hip/hip_runtime.h" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/helper.h": "#include <cuda_runtime.h>\n",
            "src/fit/model_fit.h": '#include "fit/helper.h"\n',
        }
    )
    assert any("src/fit/model_fit.h:" in e and "cuda_runtime.h" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/helper.h": "#import <objc/runtime.h>\n",
            "src/fit/model_fit.h": '#include "fit/helper.h"\n',
        }
    )
    assert any("src/fit/model_fit.h:" in e and "objc/runtime.h" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/helper.h": "constexpr int n = 1'000;\n#include \"backend.h\"\n",
            "src/fit/model_fit.h": '#include "fit/helper.h"\n',
        }
    )
    assert any("src/fit/model_fit.h:" in e and "forbidden GPU/scheduler include 'backend.h'" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/model_fit/internal/model_fit_internal.h": '#include "backend.h"\n',
            "src/fit/model_fit/split_foo.cpp": '#include "fit/model_fit/internal/model_fit_internal.h"\n',
        }
    )
    assert any("split_foo.cpp: forbidden GPU/scheduler include 'backend.h'" in e for e in errs), errs
    errs = run_tree(
        {
            "src/fit/model_fit/drafter_fit.cpp": "#include <macrdna/metal.h>\n",
        }
    )
    assert len(errs) == 1 and "macrdna/metal.h" in errs[0], errs

    # Positive 5: comments/strings mentioning DFlash2/EAGLE3 in backend.h are allowed
    assert (
        run_tree(
            {
                "src/backend/common/backend.h": (
                    "/* DFlash2 / EAGLE-3 */\n"
                    'const char *note = "dflash2_step() eagle3_step()";\n'
                    "class ComputeBackend { virtual SidecarDrafterHost *sidecar_drafter_host(); };\n"
                )
            }
        )
        == []
    )

    # Negative 5: dflash2 or eagle3 method declarations in src/backend/common/backend.h
    errs = run_tree(
        {
            "src/backend/common/backend.h": (
                "class ComputeBackend { virtual int load_dflash2_drafter(const char *p); };\n"
            )
        }
    )
    assert len(errs) == 1 and "drafter-specific declaration" in errs[0], errs
    errs = run_tree(
        {
            "src/backend/common/backend.h": (
                "class ComputeBackend { virtual int eagle3_forward(int tok); };\n"
            )
        }
    )
    assert len(errs) == 1 and "drafter-specific declaration" in errs[0], errs

    # Positive 6: comments/strings mentioning legacy propose_slot0()/commit_slot0() are allowed
    assert (
        run_tree(
            {
                "src/runtime/spec/spec_drafter.h": (
                    "/* Legacy propose_slot0() and commit_slot0() removed */\n"
                    'const char *note = "propose_slot0() commit_slot0()";\n'
                    "class SpecDrafter {\n"
                    "  virtual int propose_slot0_round(const SpecProposeContext &, SpecProposeOutcome &) = 0;\n"
                    "  virtual int commit_slot0_round(const SpecCommitContext &, SpecCommitOutcome &) = 0;\n"
                    "};\n"
                )
            }
        )
        == []
    )

    # Negative 6: legacy propose_slot0( / commit_slot0( or missing canonical entries in spec_drafter.h
    errs = run_tree(
        {
            "src/runtime/spec/spec_drafter.h": (
                "class SpecDrafter {\n"
                "  virtual int propose_slot0(int tok) = 0;\n"
                "  virtual int propose_slot0_round(const SpecProposeContext &, SpecProposeOutcome &) = 0;\n"
                "  virtual int commit_slot0_round(const SpecCommitContext &, SpecCommitOutcome &) = 0;\n"
                "};\n"
            )
        }
    )
    assert len(errs) == 1 and "legacy entry 'propose_slot0()'" in errs[0], errs
    errs = run_tree(
        {
            "src/runtime/spec/spec_drafter.h": (
                "class SpecDrafter {\n"
                "  virtual int commit_slot0(const int *t) = 0;\n"
                "  virtual int propose_slot0_round(const SpecProposeContext &, SpecProposeOutcome &) = 0;\n"
                "  virtual int commit_slot0_round(const SpecCommitContext &, SpecCommitOutcome &) = 0;\n"
                "};\n"
            )
        }
    )
    assert len(errs) == 1 and "legacy entry 'commit_slot0()'" in errs[0], errs
    errs = run_tree(
        {
            "src/runtime/spec/spec_drafter.h": (
                "class SpecDrafter {\n"
                "  virtual int propose_slot0_round(const SpecProposeContext &, SpecProposeOutcome &) = 0;\n"
                "};\n"
            )
        }
    )
    assert len(errs) == 1 and "missing canonical SpecDrafter entry" in errs[0], errs


if SELF_TEST:
    run_self_tests()

errs = run_repo_checks(REPO_ROOT)
if errs:
    print("FAIL: ADR 0003 runtime-seam violation(s) detected:", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)

mode = " (+ self-test)" if SELF_TEST else ""
print(f"[PASS] check-runtime-seams{mode}: all ADR 0003 runtime seam invariants verified")
PYEOF
