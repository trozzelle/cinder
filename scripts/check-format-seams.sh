#!/usr/bin/env bash
#
# scripts/check-format-seams.sh — Mechanical enforcement of ADR 0002
# (docs/adr/0002-weight-format-encapsulation-contract.md).
#
# Verifies that core engine files, GgmlType, VRAM budgeting, format loaders,
# and per-format GPU kernel files preserve strict format encapsulation.
# Pass --self-test to also run built-in negative/positive self-checks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

exec python3 - "$REPO_ROOT" "$@" <<'PYEOF'
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(sys.argv[1])
ARGS = sys.argv[2:]
SELF_TEST = "--self-test" in ARGS


def strip_c_comments(src: str) -> str:
    """Strip C/C++ // and /* ... */ comments while preserving string literals and line numbers."""
    out = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        # String or char literal
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        # Line comment
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        # Block comment (preserve newlines for exact line numbers)
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    i += 2
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_line_matches(code: str, pattern: re.Pattern) -> list[tuple[int, str]]:
    hits = []
    for lineno, line in enumerate(code.splitlines(), start=1):
        if pattern.search(line):
            hits.append((lineno, line.strip()))
    return hits


def check_no_weight_format_in_code(relpath: str, src: str) -> list[str]:
    code = strip_c_comments(src)
    pat = re.compile(r"\bWeightFormat::")
    return [
        f"{relpath}:{ln}: forbidden WeightFormat:: reference in format-agnostic file: {txt}"
        for ln, txt in find_line_matches(code, pat)
    ]


def check_ggml_type_pure(relpath: str, src: str) -> list[str]:
    code = strip_c_comments(src)
    errs = []
    m = re.search(r"enum\s+class\s+GgmlType\b[^{]*\{(.*?)\};", code, re.S)
    if not m:
        return [f"{relpath}: could not locate enum class GgmlType definition"]
    body = m.group(1)
    body_offset = m.start(1)
    for em in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:=\s*([^,\s}]+))?", body):
        name = em.group(1)
        val_s = em.group(2)
        ln = code[: body_offset + em.start()].count("\n") + 1
        if re.match(r"^(MLX|EXL|AWQ|GPTQ|PARO)_", name, re.I):
            errs.append(f"{relpath}:{ln}: non-GGUF enumerator '{name}' in GgmlType")
        if val_s is not None:
            clean_val = val_s.rstrip("uUlL")
            try:
                val = int(clean_val, 0)
            except ValueError:
                val = -1
            if 100 <= val < 0xFFFFFFFF:
                errs.append(
                    f"{relpath}:{ln}: private non-GGUF numeric ID {val} on GgmlType::{name}"
                )
    return errs


def check_no_legacy_mlx_ggml_refs(relpath: str, src: str) -> list[str]:
    code = strip_c_comments(src)
    pat = re.compile(r"\bGgmlType::MLX_")
    return [
        f"{relpath}:{ln}: legacy GgmlType::MLX_* reference forbidden: {txt}"
        for ln, txt in find_line_matches(code, pat)
    ]


def check_scheduler_total_nbytes(relpath: str, src: str) -> list[str]:
    code = strip_c_comments(src)
    pat = re.compile(r"(?:\.|->)\s*nbytes\b")
    return [
        f"{relpath}:{ln}: use TensorView::total_nbytes() instead of raw .nbytes in scheduler: {txt}"
        for ln, txt in find_line_matches(code, pat)
    ]


def check_forbidden_includes(relpath: str, src: str, forbidden: list[str]) -> list[str]:
    code = strip_c_comments(src)
    errs = []
    inc_pat = re.compile(r'^\s*#\s*include\s*"([^"]+)"')
    for ln, line in enumerate(code.splitlines(), start=1):
        m = inc_pat.match(line)
        if not m:
            continue
        hdr = m.group(1)
        for bad in forbidden:
            if (bad.startswith("*") and hdr.endswith(bad[1:])) or hdr == bad:
                errs.append(f"{relpath}:{ln}: forbidden cross-loader include \"{hdr}\"")
    return errs


def check_kernel_modularity(relpath: str, src: str, pat: re.Pattern, reason: str) -> list[str]:
    code = strip_c_comments(src)
    return [
        f"{relpath}:{ln}: {reason}: {txt}"
        for ln, txt in find_line_matches(code, pat)
    ]


def run_repo_checks(root: pathlib.Path) -> list[str]:
    errors: list[str] = []

    def read_rel(rel: str) -> str:
        p = root / rel
        if not p.is_file():
            errors.append(f"missing expected file: {rel}")
            return ""
        return p.read_text(encoding="utf-8")

    # 1. Core backends, manifest, and scheduler must be 100% WeightFormat-agnostic.
    format_agnostic_files = [
        "engine/backend_cpu.cpp",
        "engine/backend_metal.mm",
        "engine/backend_hip.cpp",
        "engine/model_weight_manifest.cpp",
        "engine/scheduler.cpp",
        "engine/scheduler_exec.cpp",
    ]
    for rel in format_agnostic_files:
        src = read_rel(rel)
        if src:
            errors.extend(check_no_weight_format_in_code(rel, src))

    # 2. GgmlType must stay strictly pure GGUF, with zero legacy GgmlType::MLX_* refs.
    mc_src = read_rel("engine/model_config.h")
    if mc_src:
        errors.extend(check_ggml_type_pure("engine/model_config.h", mc_src))
    for path in sorted((root / "engine").rglob("*")):
        if path.is_file() and path.suffix in (".h", ".cpp", ".mm", ".metal", ".hip"):
            rel = str(path.relative_to(root))
            errors.extend(check_no_legacy_mlx_ggml_refs(rel, path.read_text(encoding="utf-8")))

    # 3. Scheduler VRAM/weight budgeting must use TensorView::total_nbytes().
    sched_src = read_rel("engine/scheduler.cpp")
    if sched_src:
        errors.extend(check_scheduler_total_nbytes("engine/scheduler.cpp", sched_src))

    # 4. Format loader header isolation.
    include_rules = {
        "engine/gguf.h": ["safetensors_hf.h", "*_safetensors.h"],
        "engine/gguf.cpp": ["safetensors_hf.h", "*_safetensors.h"],
        "engine/safetensors_hf.h": ["gguf.h", "*_safetensors.h"],
        "engine/safetensors_hf.cpp": ["gguf.h", "*_safetensors.h"],
        "engine/mlx_safetensors.h": ["gguf.h"],
        "engine/mlx_safetensors.cpp": ["gguf.h"],
    }
    for rel, forbidden in include_rules.items():
        src = read_rel(rel)
        if src:
            errors.extend(check_forbidden_includes(rel, src, forbidden))

    # 5. Modular per-format GPU kernels (no quantized matmul/embed/MoE kernels in core files or cross-leaked).
    core_quant_pat = re.compile(
        r"\b(?:DEFINE_MATMUL_|DEFINE_MOE_|matmul_(?:q[4568]_|iq4_|mlx_|exl|awq|gptq)"
        r"|embed_lookup_mlx|moe_(?:gate_up_swiglu|down_weighted_reduce)_(?:q[4568]_|iq4_|mlx_|exl))"
    )
    for rel in ("engine/kernels/metal_ops.metal", "engine/kernels/r9700_ops.hip"):
        src = read_rel(rel)
        if src:
            errors.extend(
                check_kernel_modularity(
                    rel,
                    src,
                    core_quant_pat,
                    "quantized kernel must live in engine/kernels/quant_<fmt>.{metal,hip}",
                )
            )

    mlx_in_ggml_pat = re.compile(r"\b(?:matmul_mlx_|embed_lookup_mlx|moe_\w*_mlx_)\b")
    for rel in ("engine/kernels/quant_ggml.metal", "engine/kernels/quant_ggml.hip"):
        src = read_rel(rel)
        if src:
            errors.extend(
                check_kernel_modularity(rel, src, mlx_in_ggml_pat, "MLX kernel leaked into quant_ggml")
            )

    ggml_in_mlx_pat = re.compile(r"\b(?:matmul_q[4568]_[01k]|matmul_iq4_nl)\b")
    for rel in ("engine/kernels/quant_mlx.metal", "engine/kernels/quant_mlx.hip"):
        src = read_rel(rel)
        if src:
            errors.extend(
                check_kernel_modularity(rel, src, ggml_in_mlx_pat, "GGML kernel leaked into quant_mlx")
            )

    return errors


def run_self_tests() -> None:
    # Comment stripping must ignore comments and catch real code.
    assert check_no_weight_format_in_code("x.cpp", "// WeightFormat::MlxAffine\n/* WeightFormat::GgmlBlock */\nint x = 0;\n") == []
    assert len(check_no_weight_format_in_code("x.cpp", "if (wb.format == WeightFormat::MlxAffine) {}\n")) == 1

    # Pure GgmlType check.
    assert check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, BF16 = 30, Unknown = 0xFFFFFFFFu };") == []
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, MLX_Q4_G32 = 100 };")) == 2
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, CUSTOM_Q4 = 105 };")) == 1

    # Scheduler nbytes check.
    assert check_scheduler_total_nbytes("s.cpp", "bytes += tv.total_nbytes(); // not tv.nbytes\n") == []
    assert len(check_scheduler_total_nbytes("s.cpp", "bytes += tv.nbytes;\nfixed += emb->nbytes;\n")) == 2

    # Cross-loader include check.
    assert check_forbidden_includes("a.cpp", '#include "model_store.h"\n// #include "gguf.h"\n', ["gguf.h", "*_safetensors.h"]) == []
    assert len(check_forbidden_includes("a.cpp", '#include "exl3_safetensors.h"\n', ["*_safetensors.h"])) == 1

    # Kernel modularity check.
    pat = re.compile(r"\bmatmul_mlx_")
    assert check_kernel_modularity("k.metal", "// matmul_mlx_q4_g64 lives in quant_mlx.metal\n", pat, "x") == []
    assert len(check_kernel_modularity("k.metal", "kernel void matmul_mlx_q4_g64() {}\n", pat, "x")) == 1


if SELF_TEST:
    run_self_tests()

errs = run_repo_checks(REPO_ROOT)
if errs:
    print("FAIL: ADR 0002 format-encapsulation seam violation(s) detected:", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)

mode = " (+ self-test)" if SELF_TEST else ""
print(f"[PASS] check-format-seams{mode}: all ADR 0002 format encapsulation invariants verified")
PYEOF
