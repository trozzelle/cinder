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
from __future__ import annotations

import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(sys.argv[1])
ARGS = sys.argv[2:]
SELF_TEST = "--self-test" in ARGS

RAW_STR_START_RE = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')

CORE_QUANT_PAT = re.compile(
    r"\b(?:DEFINE_MATMUL_|DEFINE_MOE_"
    r"|matmul_(?:q[4568]_|iq4_|mlx_|exl|awq|gptq|fp8|paro)"
    r"|embed_lookup_mlx\b"
    r"|moe_(?:gate_up_swiglu|down_weighted_reduce)_(?:q[4568]_|iq4_|mlx_|exl|awq|gptq|fp8|paro))"
)

MLX_IN_GGML_PAT = re.compile(
    r"\b(?:matmul_mlx_\w*|embed_lookup_mlx\b|moe_\w*_mlx_\w*)"
)

GGML_IN_MLX_PAT = re.compile(
    r"\b(?:matmul_q[4568]_[01k]|matmul_iq4_nl|embed_lookup\b"
    r"|moe_(?:gate_up_swiglu|down_weighted_reduce)_(?:q[4568]_[01k]|iq4_nl))\b"
)

NON_GGUF_ENUM_NAME_RE = re.compile(
    r"^(?:MLX|EXL\d*|FP8|AWQ|GPTQ|PARO(?:QUANT)?)(?:_|$)", re.I
)


def strip_c_comments(src: str) -> str:
    """Strip C/C++ // and /* ... */ comments while preserving line numbers,
    string/char literals, C++11 raw strings, and C++14 numeric digit separators."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]

        # C++11 raw string literal: R"delim(...)delim" (with optional u8/u/U/L prefix)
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
                    out.append(chunk)
                    continue

        # Numeric literal with optional C++14 digit separators (e.g., 1'000, 0x1'0000ULL)
        if ch.isdigit() and not (i > 0 and (src[i - 1].isalnum() or src[i - 1] == "_")):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "'")):
                j += 1
            out.append(src[i:j])
            i = j
            continue

        # Double-quoted string literal
        if ch == '"':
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
                if c == '"' or c == "\n":
                    break
            continue

        # Single-quoted character literal (cannot span an unescaped newline)
        if ch == "'":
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
                if c == "'" or c == "\n":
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
    errs: list[str] = []
    m = re.search(r"enum\s+class\s+GgmlType\b[^;{]*\{(.*?)\};", code, re.S)
    if not m:
        return [f"{relpath}: could not locate enum class GgmlType definition"]
    body = m.group(1)
    body_offset = m.start(1)

    next_val = 0
    pos = 0
    for raw_item in body.split(","):
        item_offset = body_offset + pos
        pos += len(raw_item) + 1
        item = raw_item.strip()
        if not item:
            continue
        lead_ws = len(raw_item) - len(raw_item.lstrip())
        ln = code[: item_offset + lead_ws].count("\n") + 1

        em = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*=\s*(.+))?$", item, re.S)
        if not em:
            errs.append(f"{relpath}:{ln}: unparseable GgmlType enumerator entry: {item}")
            continue
        name = em.group(1)
        expr = em.group(2)

        if NON_GGUF_ENUM_NAME_RE.match(name):
            errs.append(f"{relpath}:{ln}: non-GGUF enumerator '{name}' in GgmlType")

        if expr is not None:
            clean_expr = expr.strip().replace("'", "").rstrip("uUlL")
            try:
                val = int(clean_expr, 0)
            except ValueError:
                errs.append(
                    f"{relpath}:{ln}: non-literal initializer '{expr.strip()}' on GgmlType::{name}"
                )
                continue
        else:
            val = next_val

        next_val = val + 1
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


def check_forbidden_includes(
    relpath: str, src: str, forbidden: list[str], allow: set[str] | None = None
) -> list[str]:
    code = strip_c_comments(src)
    errs: list[str] = []
    allowed = allow or set()
    inc_pat = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]')
    for ln, line in enumerate(code.splitlines(), start=1):
        m = inc_pat.match(line)
        if not m:
            continue
        hdr = m.group(1).strip()
        base = pathlib.PurePosixPath(hdr).name
        if base in allowed:
            continue
        for bad in forbidden:
            if (bad.startswith("*") and base.endswith(bad[1:])) or base == bad:
                errs.append(f'{relpath}:{ln}: forbidden cross-loader include "{hdr}"')
                break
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

    # 4. Format loader header isolation (covers gguf, safetensors_hf, and all *_safetensors.{h,cpp}).
    fixed_include_rules = {
        "engine/gguf.h": (["safetensors_hf.h", "*_safetensors.h"], set()),
        "engine/gguf.cpp": (["safetensors_hf.h", "*_safetensors.h"], set()),
        "engine/safetensors_hf.h": (["gguf.h", "*_safetensors.h"], set()),
        "engine/safetensors_hf.cpp": (["gguf.h", "*_safetensors.h"], set()),
    }
    for rel, (forbidden, allow) in fixed_include_rules.items():
        src = read_rel(rel)
        if src:
            errors.extend(check_forbidden_includes(rel, src, forbidden, allow))

    for path in sorted((root / "engine").glob("*_safetensors.*")):
        if path.is_file() and path.suffix in (".h", ".cpp"):
            rel = str(path.relative_to(root))
            own_hdr = path.stem + ".h"
            errors.extend(
                check_forbidden_includes(
                    rel,
                    path.read_text(encoding="utf-8"),
                    ["gguf.h", "*_safetensors.h"],
                    allow={own_hdr},
                )
            )

    # 5. Modular per-format GPU kernels (no quantized kernels in core files or cross-leaked).
    for rel in ("engine/kernels/metal_ops.metal", "engine/kernels/r9700_ops.hip"):
        src = read_rel(rel)
        if src:
            errors.extend(
                check_kernel_modularity(
                    rel,
                    src,
                    CORE_QUANT_PAT,
                    "quantized kernel must live in engine/kernels/quant_<fmt>.{metal,hip}",
                )
            )

    for rel in ("engine/kernels/quant_ggml.metal", "engine/kernels/quant_ggml.hip"):
        src = read_rel(rel)
        if src:
            errors.extend(
                check_kernel_modularity(rel, src, MLX_IN_GGML_PAT, "MLX kernel leaked into quant_ggml")
            )

    for rel in ("engine/kernels/quant_mlx.metal", "engine/kernels/quant_mlx.hip"):
        src = read_rel(rel)
        if src:
            errors.extend(
                check_kernel_modularity(rel, src, GGML_IN_MLX_PAT, "GGML kernel leaked into quant_mlx")
            )

    return errors


def run_self_tests() -> None:
    # 1. Comment stripping: comments ignored, real code caught, C++14 digit separators & C++11 raw strings safe.
    assert check_no_weight_format_in_code("x.cpp", "// WeightFormat::MlxAffine\n/* WeightFormat::GgmlBlock */\nint x = 0;\n") == []
    assert len(check_no_weight_format_in_code("x.cpp", "if (wb.format == WeightFormat::MlxAffine) {}\n")) == 1
    assert check_no_weight_format_in_code("x.cpp", "constexpr int n = 1'000;\n/* WeightFormat::MlxAffine */\n") == []
    assert len(check_no_weight_format_in_code("x.cpp", "constexpr int n = 1'000;\nconst char *s = \"don't /*\";\nWeightFormat::MlxAffine;\n")) == 1
    assert len(check_no_weight_format_in_code("x.cpp", 'const char *r = R"(a " /* )";\nWeightFormat::MlxAffine;\n')) == 1
    assert len(check_no_weight_format_in_code("x.cpp", 'const char *r = R"d(foo\\)d";\nWeightFormat::MlxAffine;\n')) == 1

    # 2. Pure GgmlType check: forward decl, names (EXL3/FP8/PAROQUANT/MLX), auto-increment, non-literal expressions.
    assert check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t;\nenum class GgmlType : uint32_t { F32 = 0, BF16 = 30, Unknown = 0xFFFFFFFFu };") == []
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, MLX_Q4_G32 = 100 };")) == 2
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, EXL3_B4 = 40, FP8_E4M3 = 41, PAROQUANT_Q4 = 42 };")) == 3
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 99, IMPLICIT_100 };")) == 1
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, EXPR = (50 + 50) };")) == 1
    assert check_no_legacy_mlx_ggml_refs("a.cpp", "// GgmlType::MLX_Q4_G32\n") == []
    assert len(check_no_legacy_mlx_ggml_refs("a.cpp", "auto t = GgmlType::MLX_Q4_G64;\n")) == 1

    # 3. Scheduler nbytes check.
    assert check_scheduler_total_nbytes("s.cpp", "bytes += tv.total_nbytes(); // not tv.nbytes\n") == []
    assert len(check_scheduler_total_nbytes("s.cpp", "bytes += tv.nbytes;\nfixed += emb->nbytes;\n")) == 2

    # 4. Cross-loader include check (quotes, angle brackets, relative paths, own header allowlist).
    assert check_forbidden_includes("mlx_safetensors.cpp", '#include "mlx_safetensors.h"\n// #include <gguf.h>\n', ["gguf.h", "*_safetensors.h"], {"mlx_safetensors.h"}) == []
    assert len(check_forbidden_includes("mlx_safetensors.cpp", '#include <gguf.h>\n#include "./exl3_safetensors.h"\n', ["gguf.h", "*_safetensors.h"], {"mlx_safetensors.h"})) == 2

    # 5. Kernel modularity checks exercising the ACTUAL module-level constants.
    assert check_kernel_modularity("k.metal", "// matmul_mlx_q4_g64\n", CORE_QUANT_PAT, "x") == []
    assert len(check_kernel_modularity("k.metal", "kernel void matmul_fp8_e4m3() {}\nkernel void moe_gate_up_swiglu_awq() {}\n", CORE_QUANT_PAT, "x")) == 2
    assert len(check_kernel_modularity("quant_ggml.hip", "void matmul_mlx_q4_g64() {}\nvoid moe_gate_up_swiglu_mlx_q4_g64() {}\nvoid embed_lookup_mlx() {}\n", MLX_IN_GGML_PAT, "x")) == 3
    assert len(check_kernel_modularity("quant_mlx.hip", "void matmul_q4_k() {}\nvoid moe_gate_up_swiglu_q4_0() {}\nvoid embed_lookup() {}\n", GGML_IN_MLX_PAT, "x")) == 3
    assert check_kernel_modularity("quant_mlx.hip", "void embed_lookup_mlx() {}\n", GGML_IN_MLX_PAT, "x") == []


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
