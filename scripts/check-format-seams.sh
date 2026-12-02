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

import fnmatch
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

# Explicit allowlist of format-owning basenames directly under engine/ that may
# reference WeightFormat:: (ADR 0002 Invariant 2).
WEIGHT_FORMAT_ALLOWLIST_PATTERNS = (
    "model_config.h",
    "gguf.h",
    "gguf.cpp",
    "ggml_dequant.h",
    "ggml_dequant.cpp",
    "*_safetensors.h",
    "*_safetensors.cpp",
    "quant_format.h",
    "quant_format.cpp",
    "quant_*.h",
    "quant_*.cpp",
    "metal_quant_ops.h",
    "metal_quant_ops.mm",
    "metal_quant_*.h",
    "metal_quant_*.mm",
    "hip_quant_ops.h",
    "hip_quant_ops.cpp",
    "hip_quant_*.h",
    "hip_quant_*.cpp",
)

RAW_HIP_SHFL_PAT = re.compile(r"\b__shfl_(?:down|xor)\b")

NON_FN_KEYWORDS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "sizeof",
        "alignof",
        "decltype",
        "static_assert",
        "__attribute__",
        "__launch_bounds__",
    }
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


def is_weight_format_allowed(relpath: str) -> bool:
    parts = pathlib.PurePosixPath(relpath).parts
    if len(parts) != 2 or parts[0] != "engine":
        return False
    base = parts[1]
    return any(fnmatch.fnmatchcase(base, pat) for pat in WEIGHT_FORMAT_ALLOWLIST_PATTERNS)


def check_scheduler_total_nbytes(relpath: str, src: str) -> list[str]:
    code = strip_c_comments(src)
    pat = re.compile(r"(?:\.|->)\s*nbytes\b")
    return [
        f"{relpath}:{ln}: use TensorView::total_nbytes() or weight_plane_*_span() instead of raw .nbytes: {txt}"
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
            if fnmatch.fnmatchcase(base, bad):
                errs.append(f'{relpath}:{ln}: forbidden cross-module include "{hdr}"')
                break
    return errs


def extract_includes(src: str) -> set[str]:
    code = strip_c_comments(src)
    inc_pat = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]')
    out: set[str] = set()
    for line in code.splitlines():
        m = inc_pat.match(line)
        if m:
            out.add(pathlib.PurePosixPath(m.group(1).strip()).name)
    return out


def extract_makefile_var_items(makefile_src: str, var_name: str) -> set[str]:
    """Parse a Makefile variable assignment (including backslash continuations)."""
    lines = makefile_src.splitlines()
    start_re = re.compile(rf"^\s*{re.escape(var_name)}\s*(?::=|\+=|=)(.*)$")
    tokens: set[str] = set()
    i = 0
    while i < len(lines):
        m = start_re.match(lines[i])
        if not m:
            i += 1
            continue
        chunk = m.group(1)
        while True:
            no_comment = chunk.split("#", 1)[0]
            cont = no_comment.rstrip().endswith("\\")
            body = no_comment.rstrip()[:-1] if cont else no_comment
            tokens.update(body.split())
            if not cont or i + 1 >= len(lines):
                break
            i += 1
            chunk = lines[i]
        i += 1
    return tokens


def extract_top_level_fn_defs(src: str) -> list[tuple[str, int]]:
    """Return (function_name, 1-based line) for top-level C/MSL/HIP function definitions."""
    code = strip_c_comments(src)
    # Blank out preprocessor directive lines (including backslash continuations)
    # while preserving exact line count so macro bodies are not mistaken for functions.
    cleaned_lines: list[str] = []
    in_pp = False
    for line in code.splitlines():
        if in_pp or line.lstrip().startswith("#"):
            cleaned_lines.append("")
            in_pp = line.rstrip().endswith("\\")
        else:
            cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    out: list[tuple[str, int]] = []
    n = len(text)
    i = 0
    depth = 0
    line_no = 1
    in_str: str | None = None

    while i < n:
        ch = text[i]
        if ch == "\n":
            line_no += 1
            i += 1
            continue
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                if text[i + 1] == "\n":
                    line_no += 1
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("R", "u", "U", "L"):
            prev_is_ident = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
            if not prev_is_ident:
                rm = RAW_STR_START_RE.match(text, i)
                if rm:
                    end_marker = ")" + rm.group(1) + '"'
                    end_pos = text.find(end_marker, rm.end())
                    nxt = n if end_pos == -1 else end_pos + len(end_marker)
                    line_no += text.count("\n", i, nxt)
                    i = nxt
                    continue
        if ch.isdigit() and not (i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")):
            while i < n and (text[i].isalnum() or text[i] in ("_", "'")):
                i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0 and (ch.isalpha() or ch == "_"):
            start = i
            fn_line = line_no
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            name = text[start:i]
            if name in NON_FN_KEYWORDS:
                continue
            j = i
            while j < n and text[j] in (" ", "\t", "\r", "\n"):
                j += 1
            if j >= n or text[j] != "(":
                continue
            # Balance parentheses to find the end of the parameter list.
            pdepth = 0
            k = j
            p_str: str | None = None
            while k < n:
                c = text[k]
                if p_str is not None:
                    if c == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if c == p_str:
                        p_str = None
                    k += 1
                    continue
                if c == "'" and k > 0 and (text[k - 1].isalnum() or text[k - 1] == "_"):
                    k += 1
                    continue
                if c in ('"', "'"):
                    p_str = c
                elif c == "(":
                    pdepth += 1
                elif c == ")":
                    pdepth -= 1
                    if pdepth == 0:
                        k += 1
                        break
                k += 1
            else:
                continue
            # Skip trailing whitespace / simple qualifiers before checking for '{'.
            while k < n:
                while k < n and text[k] in (" ", "\t", "\r", "\n"):
                    k += 1
                qm = re.match(r"(?:const|noexcept)\b", text[k:])
                if qm:
                    k += qm.end()
                    continue
                break
            if k < n and text[k] == "{":
                out.append((name, fn_line))
            continue

        i += 1

    return out


def check_no_duplicated_common_helpers(
    relpath: str, src: str, common_helpers: set[str], common_file: str
) -> list[str]:
    errs: list[str] = []
    for name, ln in extract_top_level_fn_defs(src):
        if name in common_helpers:
            errs.append(
                f"{relpath}:{ln}: duplicates shared helper `{name}` owned by {common_file}"
            )
    return errs


def check_no_raw_hip_shuffles(relpath: str, src: str) -> list[str]:
    code = strip_c_comments(src)
    return [
        f"{relpath}:{ln}: raw wave shuffle forbidden outside hip_common.hip (use wave32_* / warp_sum_32): {txt}"
        for ln, txt in find_line_matches(code, RAW_HIP_SHFL_PAT)
    ]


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

    # 1. Core engine files must remain 100% WeightFormat-agnostic (explicit allowlist).
    required_core_files = (
        "engine/backend_cpu.cpp",
        "engine/backend_metal.mm",
        "engine/backend_hip.cpp",
        "engine/model_weight_manifest.cpp",
        "engine/scheduler.cpp",
        "engine/scheduler_exec.cpp",
    )
    for rel in required_core_files:
        if not (root / rel).is_file():
            errors.append(f"missing expected file: {rel}")

    for path in sorted((root / "engine").rglob("*")):
        if not path.is_file() or path.suffix not in (".h", ".cpp", ".mm", ".metal", ".hip"):
            continue
        rel = path.relative_to(root).as_posix()
        if not is_weight_format_allowed(rel):
            errors.extend(check_no_weight_format_in_code(rel, path.read_text(encoding="utf-8")))

    # 2. GgmlType must stay strictly pure GGUF, with zero legacy GgmlType::MLX_* refs.
    mc_src = read_rel("engine/model_config.h")
    if mc_src:
        errors.extend(check_ggml_type_pure("engine/model_config.h", mc_src))
    for path in sorted((root / "engine").rglob("*")):
        if path.is_file() and path.suffix in (".h", ".cpp", ".mm", ".metal", ".hip"):
            rel = path.relative_to(root).as_posix()
            errors.extend(check_no_legacy_mlx_ggml_refs(rel, path.read_text(encoding="utf-8")))

    # 3. Multi-plane VRAM/upload accounting must use TensorView::total_nbytes() / weight_plane_*_span().
    for rel in (
        "engine/scheduler.cpp",
        "engine/scheduler_exec.cpp",
        "engine/backend_metal.mm",
        "engine/backend_hip.cpp",
    ):
        src = read_rel(rel)
        if src:
            errors.extend(check_scheduler_total_nbytes(rel, src))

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
            rel = path.relative_to(root).as_posix()
            own_hdr = path.stem + ".h"
            errors.extend(
                check_forbidden_includes(
                    rel,
                    path.read_text(encoding="utf-8"),
                    ["gguf.h", "*_safetensors.h"],
                    allow={own_hdr},
                )
            )

    # 5. Modular per-format GPU kernels, cross-include isolation, and build wiring.
    metal_ops_src = read_rel("engine/kernels/metal_ops.metal")
    hip_ops_src = read_rel("engine/kernels/r9700_ops.hip")
    makefile_src = read_rel("Makefile")

    for rel, src in (
        ("engine/kernels/metal_ops.metal", metal_ops_src),
        ("engine/kernels/r9700_ops.hip", hip_ops_src),
    ):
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

    metal_ops_includes = extract_includes(metal_ops_src) if metal_ops_src else set()
    hip_ops_includes = extract_includes(hip_ops_src) if hip_ops_src else set()
    makefile_metal_srcs = (
        extract_makefile_var_items(makefile_src, "ENGINE_METAL_KERNEL_SRCS")
        if makefile_src
        else set()
    )

    kernels_dir = root / "engine/kernels"
    for path in sorted(kernels_dir.glob("quant_*.metal")):
        rel = path.relative_to(root).as_posix()
        src = path.read_text(encoding="utf-8")
        errors.extend(check_forbidden_includes(rel, src, ["quant_*.metal"]))
        if path.name not in metal_ops_includes:
            errors.append(f"{rel}: not #included by engine/kernels/metal_ops.metal")
        if rel not in makefile_metal_srcs:
            errors.append(f"{rel}: missing from ENGINE_METAL_KERNEL_SRCS in Makefile")

    for path in sorted(kernels_dir.glob("quant_*.hip")):
        rel = path.relative_to(root).as_posix()
        src = path.read_text(encoding="utf-8")
        errors.extend(check_forbidden_includes(rel, src, ["quant_*.hip"]))
        if path.name not in hip_ops_includes:
            errors.append(f"{rel}: not #included by engine/kernels/r9700_ops.hip")

    # 6. Shared kernel primitive anti-duplication (metal_common.metal / hip_common.hip).
    metal_common_src = read_rel("engine/kernels/metal_common.metal")
    hip_common_src = read_rel("engine/kernels/hip_common.hip")
    metal_common_fns = {name for name, _ in extract_top_level_fn_defs(metal_common_src)}
    hip_common_fns = {name for name, _ in extract_top_level_fn_defs(hip_common_src)}
    if metal_common_src and not metal_common_fns:
        errors.append("engine/kernels/metal_common.metal: failed to extract shared helper names")
    if hip_common_src and not hip_common_fns:
        errors.append("engine/kernels/hip_common.hip: failed to extract shared helper names")

    for path in sorted(kernels_dir.glob("*.metal")):
        if path.name == "metal_common.metal":
            continue
        rel = path.relative_to(root).as_posix()
        errors.extend(
            check_no_duplicated_common_helpers(
                rel, path.read_text(encoding="utf-8"), metal_common_fns, "engine/kernels/metal_common.metal"
            )
        )

    for path in sorted(kernels_dir.glob("*.hip")):
        if path.name == "hip_common.hip":
            continue
        rel = path.relative_to(root).as_posix()
        src = path.read_text(encoding="utf-8")
        errors.extend(
            check_no_duplicated_common_helpers(rel, src, hip_common_fns, "engine/kernels/hip_common.hip")
        )
        if path.name.startswith("quant_"):
            errors.extend(check_no_raw_hip_shuffles(rel, src))

    return errors


def run_self_tests() -> None:
    # 1. Comment stripping + WeightFormat allowlist.
    assert is_weight_format_allowed("engine/model_config.h")
    assert is_weight_format_allowed("engine/quant_format.cpp")
    assert is_weight_format_allowed("engine/quant_exl3.cpp")
    assert is_weight_format_allowed("engine/metal_quant_ops.mm")
    assert is_weight_format_allowed("engine/metal_quant_exl3.mm")
    assert is_weight_format_allowed("engine/hip_quant_ops.cpp")
    assert is_weight_format_allowed("engine/hip_quant_fp8.cpp")
    assert is_weight_format_allowed("engine/exl3_safetensors.cpp")
    assert not is_weight_format_allowed("engine/backend_metal.mm")
    assert not is_weight_format_allowed("engine/backend_hip.cpp")
    assert not is_weight_format_allowed("engine/server.cpp")
    assert not is_weight_format_allowed("engine/new_core_module.cpp")
    assert not is_weight_format_allowed("engine/kernels/quant_mlx.hip")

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

    # 3. Multi-plane nbytes check.
    assert check_scheduler_total_nbytes("s.cpp", "bytes += tv.total_nbytes(); // not tv.nbytes\n") == []
    assert len(check_scheduler_total_nbytes("s.cpp", "bytes += tv.nbytes;\nfixed += emb->nbytes;\n")) == 2

    # 4. Cross-loader & cross-kernel include check (quotes, angle brackets, relative paths, own header allowlist).
    assert check_forbidden_includes("mlx_safetensors.cpp", '#include "mlx_safetensors.h"\n// #include <gguf.h>\n', ["gguf.h", "*_safetensors.h"], {"mlx_safetensors.h"}) == []
    assert len(check_forbidden_includes("mlx_safetensors.cpp", '#include <gguf.h>\n#include "./exl3_safetensors.h"\n', ["gguf.h", "*_safetensors.h"], {"mlx_safetensors.h"})) == 2
    assert len(check_forbidden_includes("quant_exl3.metal", '#include "quant_mlx.metal"\n', ["quant_*.metal"])) == 1
    assert check_forbidden_includes("quant_exl3.metal", '#include "metal_common.metal"\n', ["quant_*.metal"]) == []

    # 5. Kernel modularity + Makefile wiring parser.
    assert check_kernel_modularity("k.metal", "// matmul_mlx_q4_g64\n", CORE_QUANT_PAT, "x") == []
    assert len(check_kernel_modularity("k.metal", "kernel void matmul_fp8_e4m3() {}\nkernel void moe_gate_up_swiglu_awq() {}\n", CORE_QUANT_PAT, "x")) == 2
    assert len(check_kernel_modularity("quant_ggml.hip", "void matmul_mlx_q4_g64() {}\nvoid moe_gate_up_swiglu_mlx_q4_g64() {}\nvoid embed_lookup_mlx() {}\n", MLX_IN_GGML_PAT, "x")) == 3
    assert len(check_kernel_modularity("quant_mlx.hip", "void matmul_q4_k() {}\nvoid moe_gate_up_swiglu_q4_0() {}\nvoid embed_lookup() {}\n", GGML_IN_MLX_PAT, "x")) == 3
    assert check_kernel_modularity("quant_mlx.hip", "void embed_lookup_mlx() {}\n", GGML_IN_MLX_PAT, "x") == []
    mk_items = extract_makefile_var_items(
        "ENGINE_METAL_KERNEL_SRCS := \\\n\tengine/kernels/quant_ggml.metal \\\n\tengine/kernels/quant_mlx.metal # comment\n",
        "ENGINE_METAL_KERNEL_SRCS",
    )
    assert mk_items == {"engine/kernels/quant_ggml.metal", "engine/kernels/quant_mlx.metal"}

    # 6. Shared kernel primitive anti-duplication & raw HIP shuffle guard.
    sample_common = (
        "inline float f16_bits_to_f32(ushort b) { return 0.0f; }\n"
        "__device__ __forceinline__ float read_plane_scalar_f32(\n"
        "    const uint8_t *base,\n"
        "    uint32_t dtype)\n"
        "{\n"
        "    return 0.0f;\n"
        "}\n"
        "inline float fwd_decl_only(float x);\n"
    )
    extracted = {name for name, _ in extract_top_level_fn_defs(sample_common)}
    assert extracted == {"f16_bits_to_f32", "read_plane_scalar_f32"}
    assert check_no_duplicated_common_helpers(
        "quant_exl3.metal",
        "kernel void matmul_exl3() { float x = f16_bits_to_f32(0); }\n",
        extracted,
        "metal_common.metal",
    ) == []
    assert len(
        check_no_duplicated_common_helpers(
            "quant_exl3.metal",
            "constant uint kN = 1'000;\ninline float f16_bits_to_f32(ushort b)\n{\n    return 0.0f;\n}\n",
            extracted,
            "metal_common.metal",
        )
    ) == 1
    assert check_no_raw_hip_shuffles("quant_exl3.hip", "// __shfl_down(v, 16, 32)\nfloat s = wave32_sum(v);\n") == []
    assert len(check_no_raw_hip_shuffles("quant_exl3.hip", "v += __shfl_down(v, 16, 32);\nv += __shfl_xor(v, 8, 32);\n")) == 2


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
