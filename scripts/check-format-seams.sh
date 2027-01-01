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
import posixpath
import re
import sys
import tempfile

REPO_ROOT = pathlib.Path(sys.argv[1])
ARGS = sys.argv[2:]
SELF_TEST = "--self-test" in ARGS

RAW_STR_START_RE = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')

CORE_QUANT_PAT = re.compile(
    r"\b(?:DEFINE_MATMUL_|DEFINE_MOE_"
    r"|matmul_(?:q[4568]_|iq4_|mlx_|exl|awq|gptq|fp8|fp4|fitq|paro)"
    r"|embed_lookup_(?:mlx|exl|awq|gptq|fp8|fp4|fitq|paro)"
    r"|moe_(?:gate_up_swiglu|down_weighted_reduce)_(?:q[4568]_|iq4_|mlx_|exl|awq|gptq|fp8|fp4|fitq|paro))"
)

MLX_IN_GGML_PAT = re.compile(
    r"\b(?:matmul_mlx_\w*|embed_lookup_mlx\b|moe_\w*_mlx_\w*)"
)

GGML_IN_MLX_PAT = re.compile(
    r"\b(?:matmul_q[4568]_[01k]|matmul_iq4_nl|embed_lookup\b"
    r"|moe_(?:gate_up_swiglu|down_weighted_reduce)_(?:q[4568]_[01k]|iq4_nl))\b"
)

NON_GGUF_ENUM_NAME_RE = re.compile(
    r"^(?:MLX|EXL\d*|FP8|FP4|FITQ|AWQ|GPTQ|PARO(?:QUANT)?)(?:_|$)", re.I
)

# Explicit allowlist of format-owning basenames under src/ that may reference
# WeightFormat:: (ADR 0002 Invariant 2).
WEIGHT_FORMAT_ALLOWLIST_PATTERNS = (
    "model_config.h",
    "gguf.h",
    "ggml_dequant.h",
    "ggml_dequant.cpp",
    "fitq_store.h",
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

RAW_HIP_SHFL_PAT = re.compile(r"\b__shfl(?:_(?:up|down|xor))?(?:_sync)?\b")

NON_FN_KEYWORDS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "sizeof",
        "alignof",
        "alignas",
        "decltype",
        "static_assert",
        "noexcept",
        "namespace",
        "extern",
        "__attribute__",
        "__launch_bounds__",
    }
)

TRANSPARENT_SCOPE_RE = re.compile(
    r'^(?:(?:inline\s+)?namespace(?:\s+[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)?|extern\s+"[^"]*")$'
)

FN_TRAILING_QUAL_RE = re.compile(r"(?:const|volatile|final|override|noexcept|__attribute__)\b")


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
    if len(parts) == 3 and parts[0] == "src" and parts[1] in ("core", "quant", "formats", "fit"):
        base = parts[2]
        return any(fnmatch.fnmatchcase(base, pat) for pat in WEIGHT_FORMAT_ALLOWLIST_PATTERNS)
    if (
        parts[:3] in (("src", "formats", "gguf"), ("src", "formats", "fitq"))
        and (
            (len(parts) == 4 and parts[3].endswith(".cpp"))
            or (len(parts) == 5 and parts[3] == "internal" and parts[4].endswith(".h"))
        )
    ):
        return True
    if (
        len(parts) == 5
        and parts[0] == "src"
        and parts[1] == "backend"
        and parts[2] in ("metal", "hip")
        and parts[3] == "quant"
    ):
        base = parts[4]
        return any(fnmatch.fnmatchcase(base, pat) for pat in WEIGHT_FORMAT_ALLOWLIST_PATTERNS)
    return False


def check_loader_internal_header_isolation(root: pathlib.Path) -> list[str]:
    """Rule 4 incoming boundary check: block cross-module includes of
    src/formats/{gguf,hf_config,fitq,manifest,dflash2}/** and src/quant/internal/* headers
    from outside their owning compilation units."""
    errs: list[str] = []
    source_exts = {".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm"}
    dir_boundaries = (
        ("src/formats/gguf/", ["formats/gguf/*", "gguf/internal/*", "gguf_internal.h"]),
        (
            "src/formats/hf_config/",
            ["formats/hf_config/*", "hf_config/internal/*", "hf_config_internal.h"],
        ),
        (
            "src/formats/fitq/",
            ["formats/fitq/*", "fitq/internal/*", "fitq_store_internal.h"],
        ),
        (
            "src/formats/manifest/",
            ["formats/manifest/*", "manifest/internal/*", "manifest_internal.h"],
        ),
        (
            "src/formats/dflash2/",
            ["formats/dflash2/*", "dflash2/internal/*", "dflash2_internal.h"],
        ),
    )
    for top in ("src", "apps"):
        tpath = root / top
        if not tpath.is_dir():
            continue
        for path in sorted(p for p in tpath.rglob("*") if p.is_file() and p.suffix in source_exts):
            rel = path.relative_to(root).as_posix()
            parts = pathlib.PurePosixPath(rel).parts
            forbidden: list[str] = []
            for own_prefix, patterns in dir_boundaries:
                if not rel.startswith(own_prefix):
                    forbidden.extend(patterns)
            is_quant_internal_owner = (
                (len(parts) == 4 and parts[:3] == ("src", "quant", "internal") and path.suffix in (".h", ".hpp"))
                or (len(parts) == 3 and parts[:2] == ("src", "quant") and path.suffix == ".cpp")
            )
            if not is_quant_internal_owner:
                forbidden.extend(
                    ["quant/internal/*", "quant_format_internal.h", "ggml_dequant_internal.h"]
                )
                if len(parts) == 3 and parts[:2] == ("src", "quant") and path.suffix in (".h", ".hpp"):
                    forbidden.append("internal/*")
            if forbidden:
                errs.extend(
                    check_forbidden_includes(
                        rel, path.read_text(encoding="utf-8"), forbidden, set()
                    )
                )
    return errs


def check_loader_dir_isolation(root: pathlib.Path) -> list[str]:
    """Rule 4 directory checks for split src/formats/{gguf,hf_config,fitq,manifest,dflash2}/**."""
    errs: list[str] = []
    dir_rules = (
        ("src/formats/gguf", ["safetensors_hf.h", "*_safetensors.h", "fitq_store.h"]),
        ("src/formats/hf_config", ["gguf.h", "safetensors_hf.h", "*_safetensors.h", "fitq_store.h"]),
        ("src/formats/fitq", ["gguf.h", "safetensors_hf.h", "*_safetensors.h"]),
        ("src/formats/manifest", ["gguf.h", "safetensors_hf.h", "*_safetensors.h", "fitq_store.h"]),
        ("src/formats/dflash2", ["gguf.h", "*_safetensors.h", "fitq_store.h"]),
    )
    for rel_dir, forbidden in dir_rules:
        dpath = root / rel_dir
        if not dpath.is_dir():
            errs.append(f"missing expected directory: {rel_dir}")
            continue
        files = sorted(
            p for p in dpath.rglob("*") if p.is_file() and p.suffix in (".h", ".cpp")
        )
        if not any(p.suffix == ".cpp" for p in files):
            errs.append(f"{rel_dir}: expected at least one .cpp file")
        for path in files:
            rel = path.relative_to(root).as_posix()
            errs.extend(
                check_forbidden_includes(rel, path.read_text(encoding="utf-8"), forbidden, set())
            )
    errs.extend(check_loader_internal_header_isolation(root))
    return errs


def check_scheduler_total_nbytes(relpath: str, src: str) -> list[str]:
    code = strip_c_comments(src)
    pat = re.compile(r"(?:\.|->)\s*nbytes\b")
    return [
        f"{relpath}:{ln}: use TensorView::total_nbytes() or weight_plane_*_span() instead of raw .nbytes: {txt}"
        for ln, txt in find_line_matches(code, pat)
    ]


def check_scheduler_dir_total_nbytes(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    sched_dir = root / "src/runtime/scheduler"
    if not sched_dir.is_dir():
        return errs
    for path in sorted(sched_dir.rglob("*")):
        if path.is_file() and path.suffix in (".h", ".cpp"):
            rel = path.relative_to(root).as_posix()
            errs.extend(
                check_scheduler_total_nbytes(rel, path.read_text(encoding="utf-8"))
            )
    return errs


def check_metal_dir_total_nbytes(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    metal_dir = root / "src/backend/metal"
    if not metal_dir.is_dir():
        return errs
    for path in sorted(metal_dir.rglob("*")):
        if path.is_file() and path.suffix in (".h", ".mm", ".cpp"):
            rel = path.relative_to(root).as_posix()
            if rel.startswith("src/backend/metal/quant/"):
                continue
            errs.extend(
                check_scheduler_total_nbytes(rel, path.read_text(encoding="utf-8"))
            )
    return errs


def check_hip_dir_total_nbytes(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    hip_dir = root / "src/backend/hip"
    if not hip_dir.is_dir():
        return errs
    for path in sorted(hip_dir.rglob("*")):
        if path.is_file() and path.suffix in (".h", ".cpp"):
            rel = path.relative_to(root).as_posix()
            if rel.startswith("src/backend/hip/quant/"):
                continue
            errs.extend(
                check_scheduler_total_nbytes(rel, path.read_text(encoding="utf-8"))
            )
    return errs

def check_fit_dir_total_nbytes(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    fit_dir = root / "src/fit"
    if not fit_dir.is_dir():
        return errs
    for path in sorted(fit_dir.rglob("*")):
        if path.is_file() and path.suffix in (".h", ".cpp"):
            rel = path.relative_to(root).as_posix()
            if rel in ("src/fit/quant_isq.cpp", "src/fit/head_screen.cpp"):
                continue
            errs.extend(
                check_scheduler_total_nbytes(rel, path.read_text(encoding="utf-8"))
            )
    return errs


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
        hdr_norm = posixpath.normpath(hdr.replace("\\", "/"))
        if hdr_norm.startswith("./"):
            hdr_norm = hdr_norm[2:]
        base = pathlib.PurePosixPath(hdr_norm).name
        if base in allowed:
            continue
        for bad in forbidden:
            if "/" in bad:
                matched = fnmatch.fnmatchcase(hdr_norm, bad) or fnmatch.fnmatchcase(
                    hdr_norm, "*/" + bad
                )
            else:
                matched = fnmatch.fnmatchcase(base, bad)
            if matched:
                errs.append(f'{relpath}:{ln}: forbidden cross-module include "{hdr}"')
                break
    return errs


def extract_local_quoted_includes(src: str) -> set[str]:
    """Return normalized local double-quoted #include paths relative to kernels/
    (matching embedded/runtime MSL inliners). Rejects angle-bracket <...> includes,
    absolute paths, backslashes, and parent-directory traversal."""
    code = strip_c_comments(src)
    inc_pat = re.compile(r'^\s*#\s*include\s*"([^"]+)"')
    out: set[str] = set()
    for line in code.splitlines():
        m = inc_pat.match(line)
        if not m:
            continue
        hdr = m.group(1).strip()
        while hdr.startswith("./"):
            hdr = hdr[2:]
        if not hdr or hdr.startswith("/") or "\\" in hdr:
            continue
        parts = pathlib.PurePosixPath(hdr).parts
        if any(part in ("", ".", "..") for part in parts):
            continue
        out.add(pathlib.PurePosixPath(*parts).as_posix())
    return out


def extract_cmake_kernel_items(cmake_src: str, var_name: str) -> set[str]:
    """Parse a CMake set(<var_name> ...) or list(APPEND <var_name> ...) kernel list,
    resolving ${CINDER_KERNELS_DIR} to 'kernels'."""
    cleaned = "\n".join(line.split("#", 1)[0] for line in cmake_src.splitlines())
    set_re = re.compile(rf"\bset\s*\(\s*{re.escape(var_name)}\b(.*?)\)", re.DOTALL)
    append_re = re.compile(
        rf"\blist\s*\(\s*APPEND\s+{re.escape(var_name)}\b(.*?)\)", re.DOTALL
    )
    tokens: set[str] = set()
    events: list[tuple[int, str, str]] = []
    for m in set_re.finditer(cleaned):
        events.append((m.start(), "set", m.group(1)))
    for m in append_re.finditer(cleaned):
        events.append((m.start(), "append", m.group(1)))
    events.sort(key=lambda item: item[0])

    tok_re = re.compile(r'"([^"]+)"|(\S+)')
    for _, kind, body in events:
        parsed: list[str] = []
        for tm in tok_re.finditer(body):
            raw = (tm.group(1) if tm.group(1) is not None else tm.group(2)).strip()
            if not raw:
                continue
            resolved = raw.replace("${CINDER_KERNELS_DIR}", "kernels")
            parsed.append(resolved)
        if kind == "set":
            tokens = set(parsed)
        else:
            tokens.update(parsed)
    return tokens


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in (" ", "\t", "\r", "\n"):
        pos += 1
    return pos


def _skip_balanced(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    """Skip balanced open_ch..close_ch starting at text[pos] == open_ch, respecting
    raw strings, numeric digit separators, strings, and char literals. Returns index
    just past matching close_ch, or -1 if unbalanced."""
    n = len(text)
    if pos >= n or text[pos] != open_ch:
        return -1
    depth = 0
    k = pos
    in_str: str | None = None
    while k < n:
        c = text[k]
        if in_str is not None:
            if c == "\\" and k + 1 < n:
                k += 2
                continue
            if c == in_str:
                in_str = None
            k += 1
            continue
        if c in ("R", "u", "U", "L"):
            prev_is_ident = k > 0 and (text[k - 1].isalnum() or text[k - 1] == "_")
            if not prev_is_ident:
                rm = RAW_STR_START_RE.match(text, k)
                if rm:
                    end_marker = ")" + rm.group(1) + '"'
                    end_pos = text.find(end_marker, rm.end())
                    k = n if end_pos == -1 else end_pos + len(end_marker)
                    continue
        if c.isdigit() and not (k > 0 and (text[k - 1].isalnum() or text[k - 1] == "_")):
            while k < n and (text[k].isalnum() or text[k] in ("_", "'")):
                k += 1
            continue
        if c in ('"', "'"):
            in_str = c
            k += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    return -1


def extract_top_level_fn_defs(src: str) -> list[tuple[str, int]]:
    """Return (function_name, 1-based line) for top-level (and namespace/extern-C)
    C/MSL/HIP function definitions."""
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
    brace_stack: list[bool] = []  # True = transparent namespace/extern "C" scope
    body_depth = 0
    stmt_start = 0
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
        if ch == ";":
            if body_depth == 0:
                stmt_start = i + 1
            i += 1
            continue
        if ch == "{":
            if body_depth == 0:
                header = " ".join(text[stmt_start:i].split())
                if TRANSPARENT_SCOPE_RE.match(header):
                    brace_stack.append(True)
                else:
                    brace_stack.append(False)
                    body_depth += 1
                stmt_start = i + 1
            else:
                brace_stack.append(False)
                body_depth += 1
            i += 1
            continue
        if ch == "}":
            if brace_stack:
                if not brace_stack.pop():
                    body_depth = max(0, body_depth - 1)
            if body_depth == 0:
                stmt_start = i + 1
            i += 1
            continue

        if body_depth == 0 and (ch.isalpha() or ch == "_"):
            start = i
            fn_line = line_no
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            name = text[start:i]
            if name in NON_FN_KEYWORDS:
                continue
            j = _skip_ws(text, i)
            # Optional explicit template specialization arguments: fn<T>(...)
            if j < n and text[j] == "<":
                j_after = _skip_balanced(text, j, "<", ">")
                if j_after != -1:
                    j = _skip_ws(text, j_after)
            if j >= n or text[j] != "(":
                continue
            k = _skip_balanced(text, j, "(", ")")
            if k == -1:
                continue
            # Skip trailing qualifiers, attributes, and optional trailing return type (`-> Type`).
            while k < n:
                k = _skip_ws(text, k)
                qm = FN_TRAILING_QUAL_RE.match(text, k)
                if qm:
                    qword = qm.group(0)
                    k = qm.end()
                    if qword in ("noexcept", "__attribute__"):
                        k_ws = _skip_ws(text, k)
                        if k_ws < n and text[k_ws] == "(":
                            k_after = _skip_balanced(text, k_ws, "(", ")")
                            if k_after == -1:
                                break
                            k = k_after
                    continue
                if text[k : k + 2] == "[[":
                    k_after = _skip_balanced(text, k, "[", "]")
                    if k_after == -1:
                        break
                    k = k_after
                    continue
                if text[k : k + 2] == "->":
                    k += 2
                    while k < n and text[k] not in ("{", ";"):
                        if text[k] == "<":
                            nxt = _skip_balanced(text, k, "<", ">")
                            k = k + 1 if nxt == -1 else nxt
                        elif text[k] == "(":
                            nxt = _skip_balanced(text, k, "(", ")")
                            k = k + 1 if nxt == -1 else nxt
                        elif text[k] == "[":
                            nxt = _skip_balanced(text, k, "[", "]")
                            k = k + 1 if nxt == -1 else nxt
                        else:
                            k += 1
                    continue
                break
            if k < n and text[k] == "{":
                out.append((name, fn_line))
                line_no += text.count("\n", i, k)
                i = k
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
        f"{relpath}:{ln}: raw wave shuffle forbidden in quant_*.hip (use wave32_* / warp_sum_32 from hip_common.hip): {txt}"
        for ln, txt in find_line_matches(code, RAW_HIP_SHFL_PAT)
    ]


def check_kernel_modularity(relpath: str, src: str, pat: re.Pattern, reason: str) -> list[str]:
    code = strip_c_comments(src)
    return [
        f"{relpath}:{ln}: {reason}: {txt}"
        for ln, txt in find_line_matches(code, pat)
    ]


def check_ggml_mlx_isolation(root: pathlib.Path) -> list[str]:
    """Rule 5 GGML <-> MLX isolation across quant_ggml* and ggml_decode_* modules."""
    errs: list[str] = []
    for sub, ext in (("metal", ".metal"), ("hip", ".hip")):
        qdir = root / "kernels" / sub / "quant"
        if not qdir.is_dir():
            continue
        paths = sorted(
            {*qdir.glob(f"quant_ggml*{ext}"), *qdir.glob(f"ggml_decode_*{ext}")}
        )
        for path in paths:
            rel = path.relative_to(root).as_posix()
            errs.extend(
                check_kernel_modularity(
                    rel,
                    path.read_text(encoding="utf-8"),
                    MLX_IN_GGML_PAT,
                    "MLX kernel leaked into quant_ggml",
                )
            )
    return errs


def check_decode_helper_seams(
    root: pathlib.Path, kernels_cmake_src: str, prefix: str, fmt: str
) -> list[str]:
    """Rule 5 isolation & CMake/umbrella wiring for <fmt>_decode_*.{metal,hip} helpers."""
    errs: list[str] = []
    kdir = root / "kernels"
    if not kdir.is_dir():
        return errs

    cmake_metal = (
        extract_cmake_kernel_items(kernels_cmake_src, "CINDER_METAL_KERNEL_SRCS")
        if kernels_cmake_src
        else set()
    )
    cmake_metal4 = (
        extract_cmake_kernel_items(kernels_cmake_src, "CINDER_METAL4_KERNEL_SRCS")
        if kernels_cmake_src
        else set()
    )
    cmake_hip = (
        extract_cmake_kernel_items(kernels_cmake_src, "CINDER_HIP_KERNEL_SRCS")
        if kernels_cmake_src
        else set()
    )

    metal_owner_krel = f"metal/quant/quant_{fmt}.metal"
    metal_owner = kdir / metal_owner_krel
    metal_owner_incs = (
        extract_local_quoted_includes(metal_owner.read_text(encoding="utf-8"))
        if metal_owner.is_file()
        else set()
    )
    has_metal4_owner = (kdir / f"metal4/quant/metal4_quant_{fmt}.metal").is_file()
    for path in sorted(kdir.rglob(f"{prefix}*.metal")):
        rel = path.relative_to(root).as_posix()
        krel = path.relative_to(kdir).as_posix()
        src = path.read_text(encoding="utf-8")
        errs.extend(
            check_forbidden_includes(
                rel, src, ["quant_*.metal", "metal4_quant_*.metal", f"{prefix}*.metal"]
            )
        )
        if metal_owner.is_file() and krel not in metal_owner_incs:
            errs.append(f"{rel}: not #included by kernels/{metal_owner_krel}")
        if kernels_cmake_src and rel not in cmake_metal:
            errs.append(f"{rel}: missing from CINDER_METAL_KERNEL_SRCS in cmake/CinderKernels.cmake")
        if kernels_cmake_src and has_metal4_owner and rel not in cmake_metal4:
            errs.append(f"{rel}: missing from CINDER_METAL4_KERNEL_SRCS in cmake/CinderKernels.cmake")

    for path in sorted(kdir.rglob("*.metal")):
        krel = path.relative_to(kdir).as_posix()
        if krel == metal_owner_krel or path.name.startswith(prefix):
            continue
        rel = path.relative_to(root).as_posix()
        errs.extend(
            check_forbidden_includes(rel, path.read_text(encoding="utf-8"), [f"{prefix}*.metal"])
        )

    hip_owner_krel = f"hip/quant/quant_{fmt}.hip"
    hip_owner = kdir / hip_owner_krel
    hip_owner_incs = (
        extract_local_quoted_includes(hip_owner.read_text(encoding="utf-8"))
        if hip_owner.is_file()
        else set()
    )
    for path in sorted(kdir.rglob(f"{prefix}*.hip")):
        rel = path.relative_to(root).as_posix()
        krel = path.relative_to(kdir).as_posix()
        src = path.read_text(encoding="utf-8")
        errs.extend(
            check_forbidden_includes(rel, src, ["quant_*.hip", f"{prefix}*.hip"])
        )
        if hip_owner.is_file() and krel not in hip_owner_incs:
            errs.append(f"{rel}: not #included by kernels/{hip_owner_krel}")
        if kernels_cmake_src and rel not in cmake_hip:
            errs.append(f"{rel}: missing from CINDER_HIP_KERNEL_SRCS in cmake/CinderKernels.cmake")

    for path in sorted([*kdir.rglob("*.hip"), *kdir.rglob("*.cuh")]):
        krel = path.relative_to(kdir).as_posix()
        if krel == hip_owner_krel or path.name.startswith(prefix):
            continue
        rel = path.relative_to(root).as_posix()
        errs.extend(
            check_forbidden_includes(rel, path.read_text(encoding="utf-8"), [f"{prefix}*.hip"])
        )

    return errs


def check_ggml_decode_seams(root: pathlib.Path, kernels_cmake_src: str) -> list[str]:
    """Rule 5 isolation & CMake/umbrella wiring for ggml_decode_*.{metal,hip} helpers."""
    return check_decode_helper_seams(root, kernels_cmake_src, "ggml_decode_", "ggml")


def check_fitq_decode_seams(root: pathlib.Path, kernels_cmake_src: str) -> list[str]:
    """Rule 5 isolation & CMake/umbrella wiring for fitq_decode_*.{metal,hip} helpers."""
    return check_decode_helper_seams(root, kernels_cmake_src, "fitq_decode_", "fitq")


def check_shared_kernel_primitives(root: pathlib.Path) -> list[str]:
    """ADR 0002 Invariant 7: shared helpers live only in their owner files.

    Owners (Metal): metal/core/metal_common.metal (required), metal/core/metal_mma.metal
    (optional matrix-core primitives). Owners (HIP/CUDA): hip/core/hip_common.hip (required),
    hip/core/hip_wmma.hip (optional), hip/core/cuda_wmma.cuh (optional, paired with
    hip_wmma.hip and #included solely by it). metal4/core/metal4_mpp.metal (optional)
    additionally owns helpers that metal4_quant_*.metal must not redefine. Every other kernel
    file is checked against every owner except itself (and paired hip_wmma.hip <->
    cuda_wmma.cuh definitions).
    """
    errs: list[str] = []
    kdir = root / "kernels"

    def fns_of(krel: str, required: bool) -> set[str]:
        p = kdir / krel
        if not p.is_file():
            if required:
                errs.append(f"missing expected file: kernels/{krel}")
            return set()
        names = {n for n, _ in extract_top_level_fn_defs(p.read_text(encoding="utf-8"))}
        if required and not names:
            errs.append(f"kernels/{krel}: failed to extract shared helper names")
        return names

    metal_owners = {
        "metal/core/metal_common.metal": fns_of("metal/core/metal_common.metal", True),
        "metal/core/metal_mma.metal": fns_of("metal/core/metal_mma.metal", False),
    }
    hip_owners = {
        "hip/core/hip_common.hip": fns_of("hip/core/hip_common.hip", True),
        "hip/core/hip_wmma.hip": fns_of("hip/core/hip_wmma.hip", False),
        "hip/core/cuda_wmma.cuh": fns_of("hip/core/cuda_wmma.cuh", False),
    }
    hip_paired = {
        ("hip/core/hip_wmma.hip", "hip/core/cuda_wmma.cuh"),
        ("hip/core/cuda_wmma.cuh", "hip/core/hip_wmma.hip"),
    }
    mpp_fns = fns_of("metal4/core/metal4_mpp.metal", False)

    if not kdir.is_dir():
        return errs

    for path in sorted(kdir.rglob("*.metal")):
        rel = path.relative_to(root).as_posix()
        krel = path.relative_to(kdir).as_posix()
        src = path.read_text(encoding="utf-8")
        owners = dict(metal_owners)
        if path.name.startswith("metal4_quant_"):
            owners["metal4/core/metal4_mpp.metal"] = mpp_fns
        for oname, fns in owners.items():
            if krel == oname:
                continue
            errs.extend(check_no_duplicated_common_helpers(rel, src, fns, f"kernels/{oname}"))

    for path in sorted([*kdir.rglob("*.hip"), *kdir.rglob("*.cuh")]):
        rel = path.relative_to(root).as_posix()
        krel = path.relative_to(kdir).as_posix()
        src = path.read_text(encoding="utf-8")
        for oname, fns in hip_owners.items():
            if krel == oname or (krel, oname) in hip_paired:
                continue
            errs.extend(check_no_duplicated_common_helpers(rel, src, fns, f"kernels/{oname}"))
        if (
            path.name.startswith("quant_")
            or path.name.startswith("ggml_decode_")
            or path.name.startswith("fitq_decode_")
        ) and path.suffix == ".hip":
            errs.extend(check_no_raw_hip_shuffles(rel, src))
    return errs


METAL4_QUANT_PREFIX = "metal4_quant_"


def check_metal4_kernel_seams(root: pathlib.Path, kernels_cmake_src: str) -> list[str]:
    """Companion Metal 4 (-std=metal4.0) kernel seam. Passes vacuously while neither
    metal4_ops.metal nor any metal4_quant_*.metal exists; wiring rules apply as soon as
    either appears. Leak checks always apply to any metal4_ops/metal4_mpp that exists."""
    errs: list[str] = []
    kdir = root / "kernels"
    ops_p = kdir / "metal4/metal4_ops.metal"
    mpp_p = kdir / "metal4/core/metal4_mpp.metal"
    quants = sorted(kdir.rglob(f"{METAL4_QUANT_PREFIX}*.metal")) if kdir.is_dir() else []

    for p in (ops_p, mpp_p):
        if p.is_file():
            errs.extend(
                check_kernel_modularity(
                    p.relative_to(root).as_posix(),
                    p.read_text(encoding="utf-8"),
                    CORE_QUANT_PAT,
                    "quantized kernel must live in kernels/metal4/quant/metal4_quant_<fmt>.metal",
                )
            )

    if not ops_p.is_file() and not quants:
        return errs

    if not ops_p.is_file():
        errs.append("missing expected file: kernels/metal4/metal4_ops.metal (required by metal4_quant_*.metal)")
    if not mpp_p.is_file():
        errs.append("missing expected file: kernels/metal4/core/metal4_mpp.metal (Metal 4 shared matrix-core scaffold)")

    cmake_items = extract_cmake_kernel_items(kernels_cmake_src, "CINDER_METAL4_KERNEL_SRCS")
    for p in (ops_p, mpp_p):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel not in cmake_items:
            errs.append(f"{rel}: missing from CINDER_METAL4_KERNEL_SRCS in cmake/CinderKernels.cmake")

    ops_includes = (
        extract_local_quoted_includes(ops_p.read_text(encoding="utf-8")) if ops_p.is_file() else set()
    )
    for path in quants:
        rel = path.relative_to(root).as_posix()
        krel = path.relative_to(kdir).as_posix()
        src = path.read_text(encoding="utf-8")
        fmt = path.stem[len(METAL4_QUANT_PREFIX) :]
        # May reuse its own format's Metal 3.1 file; any other format's kernels are forbidden.
        errs.extend(
            check_forbidden_includes(
                rel,
                src,
                [f"{METAL4_QUANT_PREFIX}*.metal", "quant_*.metal", "ggml_decode_*.metal", "fitq_decode_*.metal"],
                allow={path.name, f"quant_{fmt}.metal"},
            )
        )
        if fmt == "ggml":
            errs.extend(check_kernel_modularity(rel, src, MLX_IN_GGML_PAT, "MLX kernel leaked into metal4_quant_ggml"))
        elif fmt == "mlx":
            errs.extend(check_kernel_modularity(rel, src, GGML_IN_MLX_PAT, "GGML kernel leaked into metal4_quant_mlx"))
        if ops_p.is_file() and krel not in ops_includes:
            errs.append(f"{rel}: not #included by kernels/metal4/metal4_ops.metal")
        if rel not in cmake_items:
            errs.append(f"{rel}: missing from CINDER_METAL4_KERNEL_SRCS in cmake/CinderKernels.cmake")
    return errs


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
        "src/backend/cpu/backend_cpu.cpp",
        "src/backend/metal/backend_metal.mm",
        "src/backend/hip/backend_hip.cpp",
        "src/formats/manifest/model_weight_manifest.cpp",
        "src/formats/manifest/manifest_layer.cpp",
        "src/runtime/scheduler/scheduler.cpp",
        "src/runtime/scheduler/scheduler_exec.cpp",
    )
    for rel in required_core_files:
        if not (root / rel).is_file():
            errors.append(f"missing expected file: {rel}")

    scan_files: list[pathlib.Path] = []
    for scan_root in (root / "src", root / "apps", root / "kernels"):
        if scan_root.is_dir():
            for path in sorted(scan_root.rglob("*")):
                if path.is_file() and path.suffix in (".h", ".cpp", ".mm", ".metal", ".hip", ".cuh"):
                    scan_files.append(path)

    for path in scan_files:
        rel = path.relative_to(root).as_posix()
        if not is_weight_format_allowed(rel):
            errors.extend(check_no_weight_format_in_code(rel, path.read_text(encoding="utf-8")))

    # 2. GgmlType must stay strictly pure GGUF, with zero legacy GgmlType::MLX_* refs.
    mc_src = read_rel("src/core/model_config.h")
    if mc_src:
        errors.extend(check_ggml_type_pure("src/core/model_config.h", mc_src))
    for path in scan_files:
        rel = path.relative_to(root).as_posix()
        errors.extend(check_no_legacy_mlx_ggml_refs(rel, path.read_text(encoding="utf-8")))

    # 3. Multi-plane VRAM/upload accounting must use TensorView::total_nbytes() / weight_plane_*_span().
    errors.extend(check_scheduler_dir_total_nbytes(root))
    errors.extend(check_metal_dir_total_nbytes(root))
    errors.extend(check_hip_dir_total_nbytes(root))
    errors.extend(check_fit_dir_total_nbytes(root))

    # 4. Format loader header isolation (covers gguf, hf_config, fitq_store, safetensors_hf, and all *_safetensors.{h,cpp}).
    fixed_include_rules = {
        "src/formats/gguf.h": (["safetensors_hf.h", "*_safetensors.h", "fitq_store.h"], set()),
        "src/formats/hf_config.h": (["gguf.h", "safetensors_hf.h", "*_safetensors.h", "fitq_store.h"], set()),
        "src/formats/fitq_store.h": (["gguf.h", "safetensors_hf.h", "*_safetensors.h"], set()),
        "src/formats/safetensors_hf.h": (["gguf.h", "*_safetensors.h", "fitq_store.h"], set()),
        "src/formats/safetensors_hf.cpp": (["gguf.h", "*_safetensors.h", "fitq_store.h"], set()),
    }
    for rel, (forbidden, allow) in fixed_include_rules.items():
        src = read_rel(rel)
        if src:
            errors.extend(check_forbidden_includes(rel, src, forbidden, allow))
    errors.extend(check_loader_dir_isolation(root))

    formats_dir = root / "src/formats"
    if formats_dir.is_dir():
        for path in sorted(formats_dir.glob("*_safetensors.*")):
            if path.is_file() and path.suffix in (".h", ".cpp"):
                rel = path.relative_to(root).as_posix()
                own_hdr = path.stem + ".h"
                errors.extend(
                    check_forbidden_includes(
                        rel,
                        path.read_text(encoding="utf-8"),
                        ["gguf.h", "*_safetensors.h", "fitq_store.h"],
                        allow={own_hdr},
                    )
                )
    # 5. Modular per-format GPU kernels, cross-include isolation, and build wiring.
    metal_ops_src = read_rel("kernels/metal/metal_ops.metal")
    hip_ops_src = read_rel("kernels/hip/r9700_ops.hip")
    kernels_cmake_src = read_rel("cmake/CinderKernels.cmake")

    for rel, src in (
        ("kernels/metal/metal_ops.metal", metal_ops_src),
        ("kernels/hip/r9700_ops.hip", hip_ops_src),
    ):
        if src:
            errors.extend(
                check_kernel_modularity(
                    rel,
                    src,
                    CORE_QUANT_PAT,
                    "quantized kernel must live in kernels/{metal,hip}/quant/quant_<fmt>.{metal,hip}",
                )
            )

    for rel in ("kernels/metal/quant/quant_ggml.metal", "kernels/hip/quant/quant_ggml.hip"):
        read_rel(rel)
    errors.extend(check_ggml_mlx_isolation(root))

    for rel in ("kernels/metal/quant/quant_mlx.metal", "kernels/hip/quant/quant_mlx.hip"):
        src = read_rel(rel)
        if src:
            errors.extend(
                check_kernel_modularity(rel, src, GGML_IN_MLX_PAT, "GGML kernel leaked into quant_mlx")
            )

    metal_ops_includes = extract_local_quoted_includes(metal_ops_src) if metal_ops_src else set()
    hip_ops_includes = extract_local_quoted_includes(hip_ops_src) if hip_ops_src else set()
    cmake_metal_srcs = (
        extract_cmake_kernel_items(kernels_cmake_src, "CINDER_METAL_KERNEL_SRCS")
        if kernels_cmake_src
        else set()
    )
    cmake_hip_srcs = (
        extract_cmake_kernel_items(kernels_cmake_src, "CINDER_HIP_KERNEL_SRCS")
        if kernels_cmake_src
        else set()
    )

    kernels_dir = root / "kernels"
    if kernels_dir.is_dir():
        for path in sorted(kernels_dir.rglob("quant_*.metal")):
            rel = path.relative_to(root).as_posix()
            krel = path.relative_to(kernels_dir).as_posix()
            src = path.read_text(encoding="utf-8")
            errors.extend(check_forbidden_includes(rel, src, ["quant_*.metal", "metal4_quant_*.metal"]))
            if krel not in metal_ops_includes:
                errors.append(f"{rel}: not #included by kernels/metal/metal_ops.metal")
            if rel not in cmake_metal_srcs:
                errors.append(f"{rel}: missing from CINDER_METAL_KERNEL_SRCS in cmake/CinderKernels.cmake")

        for path in sorted(kernels_dir.rglob("quant_*.hip")):
            rel = path.relative_to(root).as_posix()
            krel = path.relative_to(kernels_dir).as_posix()
            src = path.read_text(encoding="utf-8")
            errors.extend(check_forbidden_includes(rel, src, ["quant_*.hip"]))
            if krel not in hip_ops_includes:
                errors.append(f"{rel}: not #included by kernels/hip/r9700_ops.hip")
            if kernels_cmake_src and rel not in cmake_hip_srcs:
                errors.append(f"{rel}: missing from CINDER_HIP_KERNEL_SRCS in cmake/CinderKernels.cmake")

        for path in sorted([*kernels_dir.rglob("*.hip"), *kernels_dir.rglob("*.cuh")]):
            krel = path.relative_to(kernels_dir).as_posix()
            if krel == "hip/core/hip_wmma.hip":
                continue
            rel = path.relative_to(root).as_posix()
            errors.extend(check_forbidden_includes(rel, path.read_text(encoding="utf-8"), ["cuda_wmma.cuh"]))
    errors.extend(check_ggml_decode_seams(root, kernels_cmake_src))
    errors.extend(check_fitq_decode_seams(root, kernels_cmake_src))

    # 6. Companion Metal 4 kernel seam (vacuous until metal4_ops.metal / metal4_quant_*.metal exist).
    errors.extend(check_metal4_kernel_seams(root, kernels_cmake_src))

    # 7. Shared kernel primitive anti-duplication (metal_common/metal_mma/metal4_mpp, hip_common/hip_wmma).
    errors.extend(check_shared_kernel_primitives(root))

    # 8. Layer 4 reliability seam guards:
    #    - Ban legacy error-swallowing row/expert slicers (slice_matrix_rows / expert_slice_2d) in src/
    #    - Ban 1-plane materialize_tensor() across 100% of src/backend/ and src/modalities/
    #    - Isolate hf_reconcile_model_config() to safetensors_hf.cpp, src/formats/hf_config/, src/formats/fitq/
    #    - Ban -ENOTSUP stub-only encode_embed/launch_embed callbacks in src/backend/{metal,hip}/quant/
    errors.extend(check_reliability_seams(root))

    return errors


def check_no_legacy_slice_helpers(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    pat = re.compile(r"\b(?:slice_matrix_rows|expert_slice_2d)\s*\(")
    src_dir = root / "src"
    if not src_dir.is_dir():
        return errs
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file() or path.suffix not in (".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm"):
            continue
        rel = path.relative_to(root).as_posix()
        code = strip_c_comments(path.read_text(encoding="utf-8"))
        for ln, txt in find_line_matches(code, pat):
            errs.append(f"{rel}:{ln}: forbidden legacy error-swallowing slice helper: {txt}")
    return errs


def check_no_backend_materialize_tensor(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    pat = re.compile(r"\bmaterialize_tensor\s*\(")
    for sub in ("src/backend", "src/modalities"):
        dpath = root / sub
        if not dpath.is_dir():
            continue
        for path in sorted(dpath.rglob("*")):
            if not path.is_file() or path.suffix not in (".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm"):
                continue
            rel = path.relative_to(root).as_posix()
            code = strip_c_comments(path.read_text(encoding="utf-8"))
            for ln, txt in find_line_matches(code, pat):
                errs.append(
                    f"{rel}:{ln}: forbidden 1-plane materialize_tensor() in backend/modality "
                    f"(use materialize_bundle() / load_expert_vec_f32()): {txt}"
                )
    return errs


def check_hf_reconcile_isolation(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    pat = re.compile(r"\bhf_reconcile_model_config\s*\(")
    src_dir = root / "src"
    if not src_dir.is_dir():
        return errs
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file() or path.suffix not in (".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm"):
            continue
        rel = path.relative_to(root).as_posix()
        if (
            rel in ("src/formats/safetensors_hf.cpp", "src/formats/hf_config.h")
            or rel.startswith("src/formats/hf_config/")
            or rel.startswith("src/formats/fitq/")
        ):
            continue
        code = strip_c_comments(path.read_text(encoding="utf-8"))
        for ln, txt in find_line_matches(code, pat):
            errs.append(
                f"{rel}:{ln}: hf_reconcile_model_config() is restricted to "
                f"safetensors_hf.cpp, src/formats/hf_config/, and src/formats/fitq/: {txt}"
            )
    return errs


def check_no_stub_gpu_embed_ops(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    fn_pat = re.compile(r"\b([A-Za-z_]\w*(?:encode_embed|launch_embed))\s*\(")
    ret_pat = re.compile(r"\breturn\b([^;]*);")
    for sub in ("src/backend/metal/quant", "src/backend/hip/quant"):
        dpath = root / sub
        if not dpath.is_dir():
            continue
        for path in sorted(dpath.iterdir()):
            if not path.is_file() or path.suffix not in (".cpp", ".mm"):
                continue
            if path.name in ("metal_quant_ops.mm", "hip_quant_ops.cpp"):
                continue
            rel = path.relative_to(root).as_posix()
            code = strip_c_comments(path.read_text(encoding="utf-8"))
            for m in fn_pat.finditer(code):
                name = m.group(1)
                paren_end = _skip_balanced(code, m.end() - 1, "(", ")")
                if paren_end == -1:
                    continue
                k = _skip_ws(code, paren_end)
                if k >= len(code) or code[k] != "{":
                    continue
                body_end = _skip_balanced(code, k, "{", "}")
                if body_end == -1:
                    continue
                body = code[k + 1 : body_end - 1]
                returns = [rm.group(1).strip() for rm in ret_pat.finditer(body)]
                if returns and all(r == "-ENOTSUP" for r in returns):
                    ln = code[: m.start()].count("\n") + 1
                    errs.append(
                        f"{rel}:{ln}: stub-only -ENOTSUP {name}() forbidden "
                        f"(set ops callback to nullptr for upfront admission)"
                    )
    return errs


def check_reliability_seams(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    errs.extend(check_no_legacy_slice_helpers(root))
    errs.extend(check_no_backend_materialize_tensor(root))
    errs.extend(check_hf_reconcile_isolation(root))
    errs.extend(check_no_stub_gpu_embed_ops(root))
    return errs


def run_self_tests() -> None:
    # 1. Comment stripping + WeightFormat allowlist.
    assert is_weight_format_allowed("src/core/model_config.h")
    assert is_weight_format_allowed("src/quant/quant_format.cpp")
    assert is_weight_format_allowed("src/quant/quant_ggml.cpp")
    assert is_weight_format_allowed("src/quant/quant_exl3.cpp")
    assert not is_weight_format_allowed("src/quant/internal/quant_format_internal.h")
    assert is_weight_format_allowed("src/fit/quant_isq.cpp")
    assert is_weight_format_allowed("src/formats/gguf.h")
    assert is_weight_format_allowed("src/formats/gguf/shards.cpp")
    assert is_weight_format_allowed("src/formats/gguf/internal/gguf_internal.h")
    assert not is_weight_format_allowed("src/formats/gguf/sub/extra.cpp")
    assert is_weight_format_allowed("src/formats/fitq_store.h")
    assert not is_weight_format_allowed("src/formats/fitq_store.cpp")
    assert is_weight_format_allowed("src/formats/fitq/fitq_header_verify.cpp")
    assert is_weight_format_allowed("src/formats/fitq/internal/fitq_store_internal.h")
    assert not is_weight_format_allowed("src/formats/fitq/sub/extra.cpp")
    assert is_weight_format_allowed("src/formats/exl3_safetensors.cpp")
    assert is_weight_format_allowed("src/backend/metal/quant/metal_quant_ops.mm")
    assert is_weight_format_allowed("src/backend/metal/quant/metal_quant_exl3.mm")
    assert is_weight_format_allowed("src/backend/hip/quant/hip_quant_ops.cpp")
    assert is_weight_format_allowed("src/backend/hip/quant/hip_quant_fp4.cpp")
    assert not is_weight_format_allowed("src/formats/model_store.cpp")
    assert not is_weight_format_allowed("src/formats/hf_config.h")
    assert not is_weight_format_allowed("src/formats/hf_config/model_config_parse_core.cpp")
    assert not is_weight_format_allowed("src/formats/hf_config/internal/hf_config_internal.h")
    assert not is_weight_format_allowed("src/formats/manifest/model_weight_manifest.cpp")
    assert not is_weight_format_allowed("src/formats/manifest/manifest_layer.cpp")
    assert not is_weight_format_allowed("src/formats/dflash2/dflash2_store.cpp")
    assert not is_weight_format_allowed("src/quant/ggml_dequant_superblocks.cpp")
    assert not is_weight_format_allowed("src/quant/internal/ggml_dequant_internal.h")
    assert not is_weight_format_allowed("src/base/json.cpp")
    assert not is_weight_format_allowed("src/backend/metal/backend_metal.mm")
    assert not is_weight_format_allowed("src/backend/hip/backend_hip.cpp")
    assert not is_weight_format_allowed("src/backend/common/backend.h")
    assert not is_weight_format_allowed("engine/model_config.h")
    assert not is_weight_format_allowed("engine/metal_quant_ops.mm")
    assert not is_weight_format_allowed("engine/server.cpp")
    assert not is_weight_format_allowed("engine/new_core_module.cpp")
    assert not is_weight_format_allowed("engine/sub/quant_exl3.cpp")
    assert not is_weight_format_allowed("kernels/hip/quant/quant_mlx.hip")

    assert check_no_weight_format_in_code("x.cpp", "// WeightFormat::MlxAffine\n/* WeightFormat::GgmlBlock */\nint x = 0;\n") == []
    assert len(check_no_weight_format_in_code("x.cpp", "if (wb.format == WeightFormat::MlxAffine) {}\n")) == 1
    assert check_no_weight_format_in_code("x.cpp", "constexpr int n = 1'000;\n/* WeightFormat::MlxAffine */\n") == []
    assert len(check_no_weight_format_in_code("x.cpp", "constexpr int n = 1'000;\nconst char *s = \"don't /*\";\nWeightFormat::MlxAffine;\n")) == 1
    assert len(check_no_weight_format_in_code("x.cpp", 'const char *r = R"(a " /* )";\nWeightFormat::MlxAffine;\n')) == 1
    assert len(check_no_weight_format_in_code("x.cpp", 'const char *r = R"d(foo\\)d";\nWeightFormat::MlxAffine;\n')) == 1

    # 2. Pure GgmlType check: forward decl, names (EXL3/FP8/PAROQUANT/MLX), auto-increment, non-literal expressions.
    assert check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t;\nenum class GgmlType : uint32_t { F32 = 0, BF16 = 30, Unknown = 0xFFFFFFFFu };") == []
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, MLX_Q4_G32 = 100 };")) == 2
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, EXL3_B4 = 40, FP8_E4M3 = 41, FITQ_T4 = 42, PAROQUANT_Q4 = 43 };")) == 4
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 99, IMPLICIT_100 };")) == 1
    assert len(check_ggml_type_pure("mc.h", "enum class GgmlType : uint32_t { F32 = 0, EXPR = (50 + 50) };")) == 1
    assert check_no_legacy_mlx_ggml_refs("a.cpp", "// GgmlType::MLX_Q4_G32\n") == []
    assert len(check_no_legacy_mlx_ggml_refs("a.cpp", "auto t = GgmlType::MLX_Q4_G64;\n")) == 1

    # 3. Multi-plane nbytes check (including recursive scan of split scheduler/*.{h,cpp}).
    assert check_scheduler_total_nbytes("s.cpp", "bytes += tv.total_nbytes(); // not tv.nbytes\n") == []
    assert len(check_scheduler_total_nbytes("s.cpp", "bytes += tv.nbytes;\nfixed += emb->nbytes;\n")) == 2
    with tempfile.TemporaryDirectory() as td:
        sched_root = pathlib.Path(td)
        _write_tree(
            sched_root,
            {
                "src/runtime/scheduler/scheduler.cpp": "size_t x = tv.total_nbytes();\n",
                "src/runtime/scheduler/internal/scheduler_impl.h": "size_t y = tv.total_nbytes();\n",
            },
        )
        assert check_scheduler_dir_total_nbytes(sched_root) == []
        bad_split = sched_root / "src/runtime/scheduler/scheduler_split_foo.cpp"
        bad_split.write_text("size_t z = tv.nbytes;\n", encoding="utf-8")
        errs = check_scheduler_dir_total_nbytes(sched_root)
        assert len(errs) == 1 and "scheduler_split_foo.cpp" in errs[0], errs

    with tempfile.TemporaryDirectory() as td:
        metal_root = pathlib.Path(td)
        _write_tree(
            metal_root,
            {
                "src/backend/metal/backend_metal.mm": "size_t x = tv.total_nbytes();\n",
                "src/backend/metal/internal/metal_backend_impl.h": "size_t y = tv.total_nbytes();\n",
                "src/backend/metal/quant/metal_quant_ops.mm": "size_t q = sp.nbytes;\n",
            },
        )
        assert check_metal_dir_total_nbytes(metal_root) == []
        bad_metal_split = metal_root / "src/backend/metal/metal_split_foo.mm"
        bad_metal_split.write_text("size_t z = tv.nbytes;\n", encoding="utf-8")
        errs = check_metal_dir_total_nbytes(metal_root)
        assert len(errs) == 1 and "metal_split_foo.mm" in errs[0], errs

    with tempfile.TemporaryDirectory() as td:
        hip_root = pathlib.Path(td)
        _write_tree(
            hip_root,
            {
                "src/backend/hip/backend_hip.cpp": "size_t x = tv.total_nbytes();\n",
                "src/backend/hip/internal/hip_backend_impl.h": "size_t y = tv.total_nbytes();\n",
                "src/backend/hip/quant/hip_quant_ops.cpp": "pl.nbytes = w.plane_bytes[0];\n",
            },
        )
        assert check_hip_dir_total_nbytes(hip_root) == []
        bad_hip = hip_root / "src/backend/hip/hip_split_foo.cpp"
        bad_hip.write_text("size_t z = tv.nbytes;\n", encoding="utf-8")
        errs = check_hip_dir_total_nbytes(hip_root)
        assert len(errs) == 1 and "hip_split_foo.cpp" in errs[0], errs

    with tempfile.TemporaryDirectory() as td:
        fit_root = pathlib.Path(td)
        _write_tree(
            fit_root,
            {
                "src/fit/model_fit/footprint_inspect.cpp": "size_t x = tv.total_nbytes();\n",
                "src/fit/model_fit/internal/model_fit_internal.h": "size_t y = tv.total_nbytes();\n",
                "src/fit/model_memory_geometry.cpp": "size_t m = tv.total_nbytes();\n",
                "src/fit/quant_isq.cpp": "dst.nbytes = 0;\n",
                "src/fit/head_screen.cpp": "wb.planes[0].nbytes = 0;\n",
            },
        )
        assert check_fit_dir_total_nbytes(fit_root) == []
        bad_fit = fit_root / "src/fit/model_fit/fit_split_foo.cpp"
        bad_fit.write_text("size_t z = tv.nbytes;\n", encoding="utf-8")
        errs = check_fit_dir_total_nbytes(fit_root)
        assert len(errs) == 1 and "fit_split_foo.cpp" in errs[0], errs

    # 4. Cross-loader & cross-kernel include check (quotes, angle brackets, relative paths, own header allowlist).
    assert check_forbidden_includes("mlx_safetensors.cpp", '#include "mlx_safetensors.h"\n// #include <gguf.h>\n', ["gguf.h", "*_safetensors.h"], {"mlx_safetensors.h"}) == []
    assert len(check_forbidden_includes("mlx_safetensors.cpp", '#include <gguf.h>\n#include "./exl3_safetensors.h"\n#include "fitq_store.h"\n', ["gguf.h", "*_safetensors.h", "fitq_store.h"], {"mlx_safetensors.h"})) == 3
    assert len(check_forbidden_includes("fitq_store.cpp", '#include "safetensors_hf.h"\n', ["gguf.h", "safetensors_hf.h", "*_safetensors.h"], set())) == 1
    assert len(check_forbidden_includes("quant_exl3.metal", '#include "quant_mlx.metal"\n', ["quant_*.metal"])) == 1
    assert check_forbidden_includes("quant_exl3.metal", '#include "metal_common.metal"\n', ["quant_*.metal"]) == []

    # 5. Kernel modularity, local quoted includes, and CMake wiring parser.
    assert check_kernel_modularity("k.metal", "// matmul_mlx_q4_g64\n", CORE_QUANT_PAT, "x") == []
    assert len(check_kernel_modularity("k.metal", "kernel void matmul_fp8_e4m3() {}\nkernel void moe_gate_up_swiglu_awq() {}\nkernel void embed_lookup_exl3() {}\nkernel void matmul_fitq_gemv() {}\n", CORE_QUANT_PAT, "x")) == 4
    assert len(check_kernel_modularity("quant_ggml.hip", "void matmul_mlx_q4_g64() {}\nvoid moe_gate_up_swiglu_mlx_q4_g64() {}\nvoid embed_lookup_mlx() {}\n", MLX_IN_GGML_PAT, "x")) == 3
    with tempfile.TemporaryDirectory() as td:
        qroot = pathlib.Path(td)
        _write_tree(
            qroot,
            {
                "kernels/metal/quant/quant_ggml.metal": "inline void ok() {}\n",
                "kernels/metal/quant/quant_ggml_gemv.metal": "kernel void matmul_mlx_q4_g64() {}\n",
                "kernels/metal/quant/ggml_decode_blocks.metal": "inline void embed_lookup_mlx() {}\n",
                "kernels/hip/quant/quant_ggml.hip": "__device__ void ok() {}\n",
                "kernels/hip/quant/quant_ggml_gemv.hip": "__global__ void moe_gate_up_swiglu_mlx_q4_g64() {}\n",
                "kernels/hip/quant/ggml_decode_super.hip": "__global__ void matmul_mlx_q8_g32() {}\n",
            },
        )
        ggml_errs = check_ggml_mlx_isolation(qroot)
        assert len(ggml_errs) == 4, ggml_errs
        assert any("quant_ggml_gemv.metal" in e for e in ggml_errs)
        assert any("ggml_decode_blocks.metal" in e for e in ggml_errs)
        assert any("quant_ggml_gemv.hip" in e for e in ggml_errs)
        assert any("ggml_decode_super.hip" in e for e in ggml_errs)
    assert len(check_kernel_modularity("quant_mlx.hip", "void matmul_q4_k() {}\nvoid moe_gate_up_swiglu_q4_0() {}\nvoid embed_lookup() {}\n", GGML_IN_MLX_PAT, "x")) == 3
    assert check_kernel_modularity("quant_mlx.hip", "void embed_lookup_mlx() {}\n", GGML_IN_MLX_PAT, "x") == []
    assert extract_local_quoted_includes(
        '#include "metal/quant/quant_ggml.metal"\n#include "./metal/quant/quant_mlx.metal"\n'
        '#include <quant_bad.metal>\n#include "/abs/quant_bad.metal"\n'
        '#include "../escape/quant_bad2.metal"\n// #include "metal/quant/quant_comment.metal"\n'
    ) == {"metal/quant/quant_ggml.metal", "metal/quant/quant_mlx.metal"}
    cmake_items = extract_cmake_kernel_items(
        'set(CINDER_METAL_KERNEL_SRCS "old.metal")\n'
        'set(CINDER_METAL_KERNEL_SRCS\n'
        '  "${CINDER_KERNELS_DIR}/metal/quant/quant_ggml.metal"\n'
        '  "${CINDER_KERNELS_DIR}/metal/quant/quant_mlx.metal" # comment\n'
        ')\n'
        'list(APPEND CINDER_METAL_KERNEL_SRCS "${CINDER_KERNELS_DIR}/metal/quant/quant_exl3.metal")\n',
        "CINDER_METAL_KERNEL_SRCS",
    )
    assert cmake_items == {
        "kernels/metal/quant/quant_ggml.metal",
        "kernels/metal/quant/quant_mlx.metal",
        "kernels/metal/quant/quant_exl3.metal",
    }

    # 7. Shared kernel primitive anti-duplication & raw HIP shuffle guard.
    sample_common = (
        "#define MACRO_FN(x) inline float macro_not_fn(int x) { return 0.0f; }\n"
        "struct alignas(16) AlignedRec { int x; };\n"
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
    # Direct re-definition + C++14 digit separator + anonymous/named namespace + extern "C"
    # + prefixed char literal + raw string in params + noexcept(true) + template spec + trailing return.
    assert len(
        check_no_duplicated_common_helpers(
            "quant_exl3.metal",
            "constant uint kN = 1'000;\n"
            "inline float f16_bits_to_f32(ushort b)\n{\n    return 0.0f;\n}\n"
            "namespace { inline float f16_bits_to_f32(wchar_t c = L')') noexcept(true) { return 0.0f; } }\n"
            "namespace exl3::detail { template <> auto read_plane_scalar_f32<1>(const char *s = R\"d(\")\")d\") -> float { return 0.0f; } }\n"
            'extern "C" { inline float f16_bits_to_f32(int x) [[nodiscard]] { return 0.0f; } }\n',
            extracted,
            "metal_common.metal",
        )
    ) == 4
    assert check_no_raw_hip_shuffles("quant_exl3.hip", "// __shfl_down(v, 16, 32)\nfloat s = wave32_sum(v);\n") == []
    assert len(check_no_raw_hip_shuffles("quant_exl3.hip", "v += __shfl_down(v, 16, 32);\nv += __shfl_xor_sync(0xffffffffu, v, 8, 32);\n")) == 2
    assert len(check_no_raw_hip_shuffles("quant_exl3.hip", "v = __shfl_sync(0xffffffffu, v, 0, 32);\n")) == 1
    assert len(check_no_raw_hip_shuffles("quant_exl3.hip", "v = __shfl_up(v, 1, 32);\nv = __shfl_up_sync(0xffffffffu, v, 1, 32);\n")) == 2

    # 4b. Directory-level loader isolation under src/formats/{gguf,hf_config,fitq,manifest,dflash2}/ (positive + negative).
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        good_dirs = {
            "src/formats/gguf/internal/gguf_internal.h": '#include "formats/gguf.h"\n',
            "src/formats/gguf/reader.cpp": '#include "formats/gguf/internal/gguf_internal.h"\n',
            "src/formats/hf_config/internal/hf_config_internal.h": '#include "formats/hf_config.h"\n',
            "src/formats/hf_config/arch.cpp": '#include "formats/hf_config/internal/hf_config_internal.h"\n',
            "src/formats/fitq/internal/fitq_store_internal.h": '#include "formats/fitq_store.h"\n',
            "src/formats/fitq/fitq_header_verify.cpp": '#include "formats/fitq/internal/fitq_store_internal.h"\n',
            "src/formats/manifest/internal/manifest_internal.h": '#include "formats/model_weight_manifest.h"\n',
            "src/formats/manifest/model_weight_manifest.cpp": '#include "formats/manifest/internal/manifest_internal.h"\n',
            "src/formats/dflash2/internal/dflash2_internal.h": '#include "formats/dflash2_model.h"\n',
            "src/formats/dflash2/dflash2_store.cpp": '#include "formats/dflash2/internal/dflash2_internal.h"\n#include "formats/safetensors_hf.h"\n',
            "src/quant/internal/quant_format_internal.h": '#include "quant/quant_format.h"\n',
            "src/quant/internal/ggml_dequant_internal.h": '#include "core/model_config.h"\n',
            "src/quant/quant_ggml.cpp": '#include "quant/internal/quant_format_internal.h"\n',
            "src/quant/ggml_dequant_superblocks.cpp": '#include "quant/internal/ggml_dequant_internal.h"\n',
        }
        _write_tree(root, good_dirs)
        assert check_loader_dir_isolation(root) == []

        bad_gguf = root / "src/formats/gguf/bad.cpp"
        bad_gguf.write_text('#include "formats/safetensors_hf.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 1 and "bad.cpp" in errs[0], errs
        bad_gguf.unlink()

        bad_gguf_hdr = root / "src/formats/gguf/internal/bad_hdr.h"
        bad_gguf_hdr.write_text('#include "formats/exl3_safetensors.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 1 and "bad_hdr.h" in errs[0], errs
        bad_gguf_hdr.unlink()

        bad_hf = root / "src/formats/hf_config/bad_hf.cpp"
        bad_hf.write_text('#include "formats/gguf.h"\n#include "formats/fitq_store.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 2 and all("bad_hf.cpp" in e for e in errs), errs
        bad_hf.unlink()

        bad_hf_hdr = root / "src/formats/hf_config/internal/bad_hf_hdr.h"
        bad_hf_hdr.write_text('#include "formats/mlx_safetensors.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 1 and "bad_hf_hdr.h" in errs[0], errs
        bad_hf_hdr.unlink()

        bad_fitq = root / "src/formats/fitq/bad_fitq.cpp"
        bad_fitq.write_text('#include "formats/gguf.h"\n#include "formats/safetensors_hf.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 2 and all("bad_fitq.cpp" in e for e in errs), errs
        bad_fitq.unlink()

        bad_fitq_hdr = root / "src/formats/fitq/internal/bad_fitq_hdr.h"
        bad_fitq_hdr.write_text('#include "formats/exl3_safetensors.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 1 and "bad_fitq_hdr.h" in errs[0], errs
        bad_fitq_hdr.unlink()

        bad_manifest = root / "src/formats/manifest/bad_manifest.cpp"
        bad_manifest.write_text('#include "formats/gguf.h"\n#include "formats/safetensors_hf.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 2 and all("bad_manifest.cpp" in e for e in errs), errs
        bad_manifest.unlink()

        bad_dflash2 = root / "src/formats/dflash2/bad_dflash2.cpp"
        bad_dflash2.write_text('#include "formats/gguf.h"\n#include "formats/exl3_safetensors.h"\n#include "formats/fitq_store.h"\n', encoding="utf-8")
        errs = check_loader_dir_isolation(root)
        assert len(errs) == 3 and all("bad_dflash2.cpp" in e for e in errs), errs
        bad_dflash2.unlink()

        # Incoming internal-header boundary checks across src/ and apps/.
        for bad_rel, inc_line in (
            ("src/formats/hf_config/bad_in.cpp", '#include "formats/gguf/internal/gguf_internal.h"\n'),
            ("src/formats/safetensors_hf.cpp", '#include "formats/gguf/internal/gguf_internal.h"\n'),
            ("src/formats/gguf.h", '#include "formats/gguf/internal/gguf_internal.h"\n'),
            ("src/formats/gguf/bad_in.cpp", '#include "formats/hf_config/internal/hf_config_internal.h"\n'),
            ("src/formats/model_store.cpp", '#include "formats/hf_config/internal/hf_config_internal.h"\n'),
            ("src/formats/hf_config/bad_rel.cpp", '#include "../gguf/internal/other.h"\n'),
            ("apps/cinder/bad_app.cpp", '#include "formats/gguf/internal/gguf_internal.h"\n'),
            ("src/formats/gguf/bad_fitq_in.cpp", '#include "formats/fitq/internal/fitq_store_internal.h"\n'),
            ("src/formats/model_store.cpp", '#include "formats/fitq/internal/fitq_store_internal.h"\n'),
            ("src/formats/fitq_store.h", '#include "formats/fitq/internal/fitq_store_internal.h"\n'),
            ("src/formats/hf_config/bad_fitq_rel.cpp", '#include "../fitq/internal/other.h"\n'),
            ("apps/cinder/bad_fitq_app.cpp", '#include "formats/fitq/internal/fitq_store_internal.h"\n'),
            ("src/formats/model_store.cpp", '#include "formats/manifest/internal/manifest_internal.h"\n'),
            ("src/formats/model_weight_manifest.h", '#include "formats/manifest/internal/manifest_internal.h"\n'),
            ("apps/cinder/bad_manifest_app.cpp", '#include "formats/manifest/internal/manifest_internal.h"\n'),
            ("src/formats/model_store.cpp", '#include "formats/dflash2/internal/dflash2_internal.h"\n'),
            ("src/formats/dflash2_model.h", '#include "formats/dflash2/internal/dflash2_internal.h"\n'),
            ("apps/cinder/bad_dflash2_app.cpp", '#include "formats/dflash2/internal/dflash2_internal.h"\n'),
            ("src/quant/quant_format.h", '#include "quant/internal/quant_format_internal.h"\n'),
            ("src/quant/quant_format.h", '#include "internal/quant_format_internal.h"\n'),
            ("src/formats/model_store.cpp", '#include "quant/internal/quant_format_internal.h"\n'),
            ("apps/cinder/bad_quant_app.cpp", '#include "quant/internal/quant_format_internal.h"\n'),
            ("src/quant/ggml_dequant.h", '#include "quant/internal/ggml_dequant_internal.h"\n'),
            ("src/quant/ggml_dequant.h", '#include "internal/ggml_dequant_internal.h"\n'),
            ("src/formats/model_store.cpp", '#include "quant/internal/ggml_dequant_internal.h"\n'),
            ("apps/cinder/bad_dequant_app.cpp", '#include "quant/internal/ggml_dequant_internal.h"\n'),
        ):
            bad_path = root / bad_rel
            bad_path.parent.mkdir(parents=True, exist_ok=True)
            bad_path.write_text(inc_line, encoding="utf-8")
            errs = check_loader_dir_isolation(root)
            assert len(errs) == 1 and bad_rel in errs[0], (bad_rel, errs)
            bad_path.unlink()

    # 6. Metal 4 companion seam + shared matrix-core primitive owners (temp-tree fixtures).
    assert check_forbidden_includes(
        "src/formats/hf_config/model_config_parse_core.cpp",
        '#include "fitq_store.h"\n#include "safetensors_hf.h"\n',
        ["gguf.h", "safetensors_hf.h", "*_safetensors.h", "fitq_store.h"],
        set(),
    )
    # 5b. ggml_decode_*.{metal,hip} raw-shuffle, cross-include, and umbrella/CMake wiring self-tests.
    with tempfile.TemporaryDirectory() as td:
        droot = pathlib.Path(td)
        cmake_ok = (
            "set(CINDER_METAL_KERNEL_SRCS\n"
            '  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_blocks.metal"\n'
            ")\n"
            "set(CINDER_METAL4_KERNEL_SRCS\n"
            '  "${CINDER_KERNELS_DIR}/metal/quant/ggml_decode_blocks.metal"\n'
            ")\n"
            "set(CINDER_HIP_KERNEL_SRCS\n"
            '  "${CINDER_KERNELS_DIR}/hip/quant/ggml_decode_super.hip"\n'
            ")\n"
        )
        _write_tree(
            droot,
            {
                "kernels/metal/core/metal_common.metal": "inline float h_m() { return 0.0f; }\n",
                "kernels/hip/core/hip_common.hip": "__device__ __forceinline__ float wave32_sum(float v) { return v; }\n",
                "kernels/metal/quant/quant_ggml.metal": '#include "metal/quant/ggml_decode_blocks.metal"\n',
                "kernels/metal/quant/ggml_decode_blocks.metal": "inline float dec_m() { return 0.0f; }\n",
                "kernels/metal4/quant/metal4_quant_ggml.metal": '#include "metal/quant/quant_ggml.metal"\n',
                "kernels/hip/quant/quant_ggml.hip": '#include "hip/quant/ggml_decode_super.hip"\n',
                "kernels/hip/quant/ggml_decode_super.hip": "__device__ inline float dec_h(float v) { return wave32_sum(v); }\n",
            },
        )
        assert check_ggml_decode_seams(droot, cmake_ok) == []
        assert check_shared_kernel_primitives(droot) == []

        # Raw HIP shuffle inside ggml_decode_*.hip must fail.
        (droot / "kernels/hip/quant/ggml_decode_super.hip").write_text(
            "__device__ inline float dec_h(float v) { return __shfl_down(v, 16, 32); }\n",
            encoding="utf-8",
        )
        errs = check_shared_kernel_primitives(droot)
        assert len(errs) == 1 and "ggml_decode_super.hip" in errs[0], errs
        (droot / "kernels/hip/quant/ggml_decode_super.hip").write_text(
            "__device__ inline float dec_h(float v) { return wave32_sum(v); }\n",
            encoding="utf-8",
        )

        # Missing from quant_ggml.{metal,hip} or CMake lists must fail.
        assert any(
            "ggml_decode_blocks.metal" in e and "CINDER_METAL_KERNEL_SRCS" in e
            for e in check_ggml_decode_seams(droot, cmake_ok.replace("CINDER_METAL_KERNEL_SRCS", "OTHER_VAR"))
        )
        assert any(
            "ggml_decode_blocks.metal" in e and "CINDER_METAL4_KERNEL_SRCS" in e
            for e in check_ggml_decode_seams(droot, cmake_ok.replace("CINDER_METAL4_KERNEL_SRCS", "OTHER_VAR"))
        )
        assert any(
            "ggml_decode_super.hip" in e and "CINDER_HIP_KERNEL_SRCS" in e
            for e in check_ggml_decode_seams(droot, cmake_ok.replace("CINDER_HIP_KERNEL_SRCS", "OTHER_VAR"))
        )
        (droot / "kernels/metal/quant/quant_ggml.metal").write_text("// empty\n", encoding="utf-8")
        assert any("not #included by kernels/metal/quant/quant_ggml.metal" in e for e in check_ggml_decode_seams(droot, cmake_ok))
        (droot / "kernels/metal/quant/quant_ggml.metal").write_text('#include "metal/quant/ggml_decode_blocks.metal"\n', encoding="utf-8")

        # Forbidden incoming include from sibling quant file must fail.
        bad_mlx = droot / "kernels/metal/quant/quant_mlx.metal"
        bad_mlx.write_text('#include "metal/quant/ggml_decode_blocks.metal"\n', encoding="utf-8")
        assert any("quant_mlx.metal" in e for e in check_ggml_decode_seams(droot, cmake_ok))
        bad_mlx.unlink()

        bad_hip_mlx = droot / "kernels/hip/quant/quant_mlx.hip"
        bad_hip_mlx.write_text('#include "hip/quant/ggml_decode_super.hip"\n', encoding="utf-8")
        assert any("quant_mlx.hip" in e for e in check_ggml_decode_seams(droot, cmake_ok))
        bad_hip_mlx.unlink()

        # Forbidden outgoing include from ggml_decode_*.metal must fail.
        (droot / "kernels/metal/quant/ggml_decode_blocks.metal").write_text('#include "metal/quant/quant_mlx.metal"\n', encoding="utf-8")
        assert any("ggml_decode_blocks.metal" in e for e in check_ggml_decode_seams(droot, cmake_ok))

    # 5c. fitq_decode_*.{metal,hip} raw-shuffle, cross-include, and umbrella/CMake wiring self-tests.
    with tempfile.TemporaryDirectory() as td:
        froot = pathlib.Path(td)
        cmake_fitq_ok = (
            "set(CINDER_METAL_KERNEL_SRCS\n"
            '  "${CINDER_KERNELS_DIR}/metal/quant/fitq_decode_swar.metal"\n'
            ")\n"
            "set(CINDER_METAL4_KERNEL_SRCS\n"
            '  "${CINDER_KERNELS_DIR}/metal/quant/fitq_decode_swar.metal"\n'
            ")\n"
            "set(CINDER_HIP_KERNEL_SRCS\n"
            '  "${CINDER_KERNELS_DIR}/hip/quant/fitq_decode_fwht.hip"\n'
            ")\n"
        )
        _write_tree(
            froot,
            {
                "kernels/metal/core/metal_common.metal": "inline float h_m() { return 0.0f; }\n",
                "kernels/hip/core/hip_common.hip": "__device__ __forceinline__ float wave32_sum(float v) { return v; }\n",
                "kernels/metal/quant/quant_fitq.metal": '#include "metal/quant/fitq_decode_swar.metal"\n',
                "kernels/metal/quant/fitq_decode_swar.metal": "inline float fitq_m() { return 0.0f; }\n",
                "kernels/metal4/quant/metal4_quant_fitq.metal": '#include "metal/quant/quant_fitq.metal"\n',
                "kernels/hip/quant/quant_fitq.hip": '#include "hip/quant/fitq_decode_fwht.hip"\n',
                "kernels/hip/quant/fitq_decode_fwht.hip": "__device__ inline float fitq_h(float v) { return wave32_sum(v); }\n",
            },
        )
        assert check_fitq_decode_seams(froot, cmake_fitq_ok) == []
        assert check_shared_kernel_primitives(froot) == []

        # Raw HIP shuffle inside fitq_decode_*.hip must fail.
        (froot / "kernels/hip/quant/fitq_decode_fwht.hip").write_text(
            "__device__ inline float fitq_h(float v) { return __shfl_xor(v, 1, 32); }\n",
            encoding="utf-8",
        )
        errs = check_shared_kernel_primitives(froot)
        assert len(errs) == 1 and "fitq_decode_fwht.hip" in errs[0], errs
        (froot / "kernels/hip/quant/fitq_decode_fwht.hip").write_text(
            "__device__ inline float fitq_h(float v) { return wave32_sum(v); }\n",
            encoding="utf-8",
        )

        # Missing from quant_fitq.{metal,hip} or CMake lists must fail.
        assert any(
            "fitq_decode_swar.metal" in e and "CINDER_METAL_KERNEL_SRCS" in e
            for e in check_fitq_decode_seams(froot, cmake_fitq_ok.replace("CINDER_METAL_KERNEL_SRCS", "OTHER_VAR"))
        )
        assert any(
            "fitq_decode_swar.metal" in e and "CINDER_METAL4_KERNEL_SRCS" in e
            for e in check_fitq_decode_seams(froot, cmake_fitq_ok.replace("CINDER_METAL4_KERNEL_SRCS", "OTHER_VAR"))
        )
        assert any(
            "fitq_decode_fwht.hip" in e and "CINDER_HIP_KERNEL_SRCS" in e
            for e in check_fitq_decode_seams(froot, cmake_fitq_ok.replace("CINDER_HIP_KERNEL_SRCS", "OTHER_VAR"))
        )
        (froot / "kernels/metal/quant/quant_fitq.metal").write_text("// empty\n", encoding="utf-8")
        assert any("not #included by kernels/metal/quant/quant_fitq.metal" in e for e in check_fitq_decode_seams(froot, cmake_fitq_ok))
        (froot / "kernels/metal/quant/quant_fitq.metal").write_text('#include "metal/quant/fitq_decode_swar.metal"\n', encoding="utf-8")

        (froot / "kernels/hip/quant/quant_fitq.hip").write_text("// empty\n", encoding="utf-8")
        assert any("not #included by kernels/hip/quant/quant_fitq.hip" in e for e in check_fitq_decode_seams(froot, cmake_fitq_ok))
        (froot / "kernels/hip/quant/quant_fitq.hip").write_text('#include "hip/quant/fitq_decode_fwht.hip"\n', encoding="utf-8")

        # Forbidden incoming include from sibling quant / metal4_quant file must fail.
        bad_rot = froot / "kernels/metal/quant/quant_fitq_rot.metal"
        bad_rot.write_text('#include "metal/quant/fitq_decode_swar.metal"\n', encoding="utf-8")
        assert any("quant_fitq_rot.metal" in e for e in check_fitq_decode_seams(froot, cmake_fitq_ok))
        bad_rot.unlink()

        bad_hip_gemv = froot / "kernels/hip/quant/quant_fitq_gemv.hip"
        bad_hip_gemv.write_text('#include "hip/quant/fitq_decode_fwht.hip"\n', encoding="utf-8")
        assert any("quant_fitq_gemv.hip" in e for e in check_fitq_decode_seams(froot, cmake_fitq_ok))
        bad_hip_gemv.unlink()

        # Forbidden outgoing include from fitq_decode_*.{metal,hip} must fail.
        (froot / "kernels/metal/quant/fitq_decode_swar.metal").write_text('#include "metal/quant/quant_mlx.metal"\n', encoding="utf-8")
        assert any("fitq_decode_swar.metal" in e for e in check_fitq_decode_seams(froot, cmake_fitq_ok))
        (froot / "kernels/metal/quant/fitq_decode_swar.metal").write_text("inline float fitq_m() { return 0.0f; }\n", encoding="utf-8")
        (froot / "kernels/hip/quant/fitq_decode_fwht.hip").write_text('#include "hip/quant/quant_fitq.hip"\n', encoding="utf-8")
        assert any("fitq_decode_fwht.hip" in e for e in check_fitq_decode_seams(froot, cmake_fitq_ok))

    run_metal4_self_tests()
    run_cuda_self_tests()

def _write_tree(root: pathlib.Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def run_metal4_self_tests() -> None:
    K = "kernels/"
    common = {
        K + "metal/core/metal_common.metal": "inline float f16_bits_to_f32(ushort b) { return 0.0f; }\n",
        K + "hip/core/hip_common.hip": "__device__ __forceinline__ float wave32_sum(float v) { return v; }\n",
    }
    cmake_full = (
        "set(CINDER_METAL4_KERNEL_SRCS\n"
        '  "${CINDER_KERNELS_DIR}/metal4/metal4_ops.metal"\n'
        '  "${CINDER_KERNELS_DIR}/metal4/core/metal4_mpp.metal"\n'
        '  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_ggml.metal"\n'
        '  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_mlx.metal"\n'
        ")\n"
    )
    good = {
        **common,
        K + "metal4/metal4_ops.metal": (
            '#include "shared/metal_params.h"\n#include "metal/core/metal_common.metal"\n#include "metal4/core/metal4_mpp.metal"\n'
            '#include "metal4/quant/metal4_quant_ggml.metal"\n#include "metal4/quant/metal4_quant_mlx.metal"\n'
        ),
        K + "metal4/core/metal4_mpp.metal": "inline float mpp_tile_helper(float x) { return x; }\n",
        K + "metal4/quant/metal4_quant_ggml.metal": (
            '#include "metal/core/metal_common.metal"\n#include "metal4/core/metal4_mpp.metal"\n#include "metal/quant/quant_ggml.metal"\n'
            "kernel void matmul_mpp_ggml() { float x = mpp_tile_helper(f16_bits_to_f32(0)); }\n"
        ),
        K + "metal4/quant/metal4_quant_mlx.metal": (
            '#include "metal/core/metal_common.metal"\n#include "metal4/core/metal4_mpp.metal"\n'
            "kernel void matmul_mpp_mlx() { float x = mpp_tile_helper(1.0f); }\n"
        ),
        K + "metal/quant/quant_ggml.metal": "kernel void matmul_q4_k() {}\n",
        "cmake/CinderKernels.cmake": cmake_full,
    }

    def run(files: dict[str, str], cmake_src: str | None = None) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _write_tree(root, files)
            ck = files.get("cmake/CinderKernels.cmake", "") if cmake_src is None else cmake_src
            return check_metal4_kernel_seams(root, ck) + check_shared_kernel_primitives(root)

    def with_file(rel: str, text: str | None, base: dict[str, str] | None = None) -> dict[str, str]:
        out = dict(good if base is None else base)
        if text is None:
            out.pop(rel, None)
        else:
            out[rel] = text
        return out

    # Vacuous pass: no Metal 4 kernel files at all, with or without CMake var.
    assert run(dict(common, **{"cmake/CinderKernels.cmake": ""})) == []
    assert run(dict(common, **{"cmake/CinderKernels.cmake": "set(CINDER_METAL_KERNEL_SRCS a)\n"})) == []
    # A lone metal4_mpp.metal does not activate wiring rules (no ops/quant yet).
    assert run(dict(common, **{K + "metal4/core/metal4_mpp.metal": "inline float h(float x) { return x; }\n", "cmake/CinderKernels.cmake": ""})) == []
    # Fully wired positive case (own-format quant_ggml include, shared headers, mpp helper use).
    assert run(good) == []
    # ops-only (no quant yet) is active: requires itself + mpp wired.
    ops_only = {**common, K + "metal4/metal4_ops.metal": '#include "metal4/core/metal4_mpp.metal"\n', K + "metal4/core/metal4_mpp.metal": "", "cmake/CinderKernels.cmake": cmake_full}
    assert run(ops_only) == []
    assert len(run(ops_only, cmake_src="")) == 2

    # a/b. Wiring: not #included in ops / not in CMake / ops or mpp missing / unwired ops+mpp.
    errs = run(with_file(K + "metal4/metal4_ops.metal", '#include "metal4/core/metal4_mpp.metal"\n#include "metal4/quant/metal4_quant_ggml.metal"\n'))
    assert len(errs) == 1 and "metal4_quant_mlx.metal: not #included by kernels/metal4/metal4_ops.metal" in errs[0]
    cmake_no_mlx = cmake_full.replace('  "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_mlx.metal"\n', "")
    errs = run(good, cmake_src=cmake_no_mlx)
    assert len(errs) == 1 and "metal4_quant_mlx.metal: missing from CINDER_METAL4_KERNEL_SRCS" in errs[0]
    errs = run(with_file(K + "metal4/metal4_ops.metal", None))
    assert len(errs) == 1 and "metal4_ops.metal (required by metal4_quant_*.metal)" in errs[0]
    errs = run(with_file(K + "metal4/core/metal4_mpp.metal", None))
    assert any("metal4_mpp.metal" in e and "missing expected file" in e for e in errs)
    errs = run(good, cmake_src='set(CINDER_METAL4_KERNEL_SRCS "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_ggml.metal" "${CINDER_KERNELS_DIR}/metal4/quant/metal4_quant_mlx.metal")\n')
    assert len(errs) == 2 and all("missing from CINDER_METAL4_KERNEL_SRCS" in e for e in errs)
    # Only the Metal 3.1 variable present does not satisfy the Metal 4 variable.
    assert len(run(good, cmake_src=cmake_full.replace("METAL4_", "METAL_"))) == 4
    # A metal4_quant file alone (no ops) must fail even when CMake lists it.
    quant_only = {**common, K + "metal4/quant/metal4_quant_ggml.metal": "", "cmake/CinderKernels.cmake": cmake_full}
    assert len(run(quant_only)) >= 2

    # c. Cross-format includes (metal4_quant_a -> metal4_quant_b, -> other format's quant_*.metal).
    errs = run(with_file(K + "metal4/quant/metal4_quant_ggml.metal", '#include "metal4/quant/metal4_quant_mlx.metal"\n'))
    assert len(errs) == 1 and "forbidden cross-module include" in errs[0]
    errs = run(with_file(K + "metal4/quant/metal4_quant_mlx.metal", '#include "metal/quant/quant_ggml.metal"\n'))
    assert len(errs) == 1 and "forbidden cross-module include" in errs[0]
    assert run(with_file(K + "metal4/quant/metal4_quant_mlx.metal", '#include "./metal4/core/metal4_mpp.metal"\n#include <metal_stdlib>\n')) == []
    # Metal 3.1 quant files must not pull in Metal 4 kernels (guard applied in run_repo_checks).
    assert len(check_forbidden_includes("quant_ggml.metal", '#include "metal4/quant/metal4_quant_mlx.metal"\n', ["quant_*.metal", "metal4_quant_*.metal"])) == 1
    assert check_forbidden_includes("quant_ggml.metal", '#include "metal/core/metal_common.metal"\n', ["quant_*.metal", "metal4_quant_*.metal"]) == []

    # Cross-format kernel names leaked between metal4_quant_ggml / metal4_quant_mlx.
    assert len(run(with_file(K + "metal4/quant/metal4_quant_ggml.metal", "kernel void matmul_mlx_q4_g64() {}\n"))) == 1
    assert len(run(with_file(K + "metal4/quant/metal4_quant_mlx.metal", "kernel void matmul_q4_k() {}\n"))) == 1

    # d. Format-specific quantized kernels leaked into metal4_ops.metal / metal4_mpp.metal.
    leaked_ops = good[K + "metal4/metal4_ops.metal"] + "kernel void matmul_q4_k_mpp() {}\nkernel void matmul_fp8_e4m3() {}\n"
    assert len(run(with_file(K + "metal4/metal4_ops.metal", leaked_ops))) == 2
    leaked_mpp = good[K + "metal4/core/metal4_mpp.metal"] + "kernel void moe_gate_up_swiglu_mlx_q4() {}\nDEFINE_MATMUL_FOO(x)\n"
    assert len(run(with_file(K + "metal4/core/metal4_mpp.metal", leaked_mpp))) == 2
    # ...and comments never count.
    assert run(with_file(K + "metal4/core/metal4_mpp.metal", "// matmul_q4_k\ninline float mpp_tile_helper(float x) { return x; }\n")) == []

    # e. Redefinition of helpers owned by metal_common.metal / metal4_mpp.metal / metal_mma.metal.
    dup_common = "inline float f16_bits_to_f32(ushort b) { return 1.0f; }\n"
    errs = run(with_file(K + "metal4/quant/metal4_quant_mlx.metal", dup_common))
    assert len(errs) == 1 and "owned by kernels/metal/core/metal_common.metal" in errs[0]
    dup_mpp = "inline float mpp_tile_helper(float x) { return 2.0f; }\n"
    errs = run(with_file(K + "metal4/quant/metal4_quant_ggml.metal", dup_mpp))
    assert len(errs) == 1 and "owned by kernels/metal4/core/metal4_mpp.metal" in errs[0]
    # metal4_mpp helpers are only protected against metal4_quant_* (quant_*.metal is Metal 3.1).
    assert run(with_file(K + "metal/quant/quant_ggml.metal", dup_mpp)) == []

    # Shared matrix-core primitive headers (metal_mma.metal / hip_wmma.hip) are recognized owners.
    mma_src = "template <typename T> inline void mma_tile_8x8(thread T &a) { }\ninline float mma_acc_zero() { return 0.0f; }\n"
    with_mma = with_file(K + "metal/core/metal_mma.metal", mma_src)
    assert run(with_mma) == []
    for victim in (K + "metal/quant/quant_ggml.metal", K + "metal4/quant/metal4_quant_mlx.metal", K + "metal/metal_ops.metal"):
        errs = run(with_file(victim, "inline float mma_acc_zero() { return 1.0f; }\n", base=with_mma))
        assert len(errs) == 1 and "owned by kernels/metal/core/metal_mma.metal" in errs[0], (victim, errs)
    # metal_mma.metal itself may not redefine metal_common helpers.
    errs = run(with_file(K + "metal/core/metal_mma.metal", mma_src + dup_common))
    assert any("metal_mma.metal:" in e and "owned by kernels/metal/core/metal_common.metal" in e for e in errs), errs
    wmma_src = "__device__ __forceinline__ void wmma_load_tile(const half *p) { }\n"
    with_wmma = with_file(K + "hip/core/hip_wmma.hip", wmma_src)
    assert run(with_wmma) == []
    errs = run(with_file(K + "hip/quant/quant_ggml.hip", "__device__ void wmma_load_tile(const half *p) { }\n", base=with_wmma))
    assert len(errs) == 1 and "owned by kernels/hip/core/hip_wmma.hip" in errs[0]
    errs = run(with_file(K + "hip/r9700_ops.hip", "__device__ void wmma_load_tile(const half *p) { }\n", base=with_wmma))
    assert len(errs) == 1 and "owned by kernels/hip/core/hip_wmma.hip" in errs[0]
    # hip_common helpers still protected; raw shuffles in quant_*.hip still forbidden alongside hip_wmma.hip.
    errs = run(with_file(K + "hip/quant/quant_mlx.hip", "__device__ float wave32_sum(float v) { return v; }\n", base=with_wmma))
    assert len(errs) == 1 and "owned by kernels/hip/core/hip_common.hip" in errs[0]
    assert len(run(with_file(K + "hip/quant/quant_mlx.hip", "void f(float v) { v += __shfl_down(v, 16, 32); }\n", base=with_wmma))) == 1
    # Missing required owner files are reported (metal_common/hip_common are mandatory).
    errs = run({"cmake/CinderKernels.cmake": ""})
    assert len(errs) == 2 and all("missing expected file" in e for e in errs)


def run_cuda_self_tests() -> None:
    K = "kernels/"
    base = {
        K + "metal/core/metal_common.metal": "inline float f16_bits_to_f32(ushort b) { return 0.0f; }\n",
        K + "hip/core/hip_common.hip": "__device__ __forceinline__ float wave32_sum(float v) { return v; }\n",
        K + "hip/core/hip_wmma.hip": (
            '#ifdef __CUDACC__\n#include "hip/core/cuda_wmma.cuh"\n#else\n'
            "__device__ __forceinline__ float wmma_step_f16(float a) { return a; }\n"
            "#endif\n"
        ),
        K + "hip/core/cuda_wmma.cuh": "__device__ __forceinline__ float wmma_step_f16(float a) { return a; }\n",
        K + "hip/quant/quant_ggml.hip": "__device__ void ok_ggml() {}\n",
        K + "hip/r9700_ops.hip": '#include "hip/core/hip_common.hip"\n#include "hip/quant/quant_ggml.hip"\n',
    }

    def run_cuda_tree(files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _write_tree(root, files)
            errs = check_shared_kernel_primitives(root)
            kdir = root / "kernels"
            for path in sorted([*kdir.rglob("*.hip"), *kdir.rglob("*.cuh")]):
                if path.relative_to(kdir).as_posix() == "hip/core/hip_wmma.hip":
                    continue
                errs.extend(
                    check_forbidden_includes(
                        path.relative_to(root).as_posix(),
                        path.read_text(encoding="utf-8"),
                        ["cuda_wmma.cuh"],
                    )
                )
            return errs

    assert run_cuda_tree(base) == []
    # cuda_wmma.cuh may not be included outside hip_wmma.hip.
    for bad_inc in (K + "hip/quant/quant_ggml.hip", K + "hip/r9700_ops.hip", K + "hip/core/hip_common.hip"):
        bad = dict(base)
        bad[bad_inc] = '#include "hip/core/cuda_wmma.cuh"\n' + bad[bad_inc]
        errs = run_cuda_tree(bad)
        assert len(errs) == 1 and "cuda_wmma.cuh" in errs[0], (bad_inc, errs)
    # Other kernel files may not redefine cuda_wmma.cuh helpers.
    for bad_dup in (K + "hip/quant/quant_ggml.hip", K + "hip/r9700_ops.hip"):
        bad = dict(base)
        bad[bad_dup] = bad[bad_dup] + "__device__ float wmma_step_f16(float a) { return a; }\n"
        errs = run_cuda_tree(bad)
        assert any("owned by kernels/hip/core/cuda_wmma.cuh" in e for e in errs), (bad_dup, errs)
    # cuda_wmma.cuh may not redefine hip_common.hip helpers.
    bad_cuh = dict(base)
    bad_cuh[K + "hip/core/cuda_wmma.cuh"] += "__device__ float wave32_sum(float v) { return v; }\n"
    errs = run_cuda_tree(bad_cuh)
    assert any("cuda_wmma.cuh:" in e and "owned by kernels/hip/core/hip_common.hip" in e for e in errs), errs
    # Raw __shfl*_sync in quant_*.hip is forbidden.
    bad_shfl = dict(base)
    bad_shfl[K + "hip/quant/quant_ggml.hip"] = "void f(float v) { v = __shfl_sync(0xffffffffu, v, 0, 32);\nv = __shfl_up_sync(0xffffffffu, v, 1, 32); }\n"
    errs = run_cuda_tree(bad_shfl)
    assert len(errs) == 2 and all("raw wave shuffle forbidden" in e for e in errs), errs

    # 8. Layer 4 reliability seam guards (legacy slicers, backend materialize_tensor,
    #    hf_reconcile_model_config isolation, and -ENOTSUP stub GPU embed ops).
    with tempfile.TemporaryDirectory() as td:
        rroot = pathlib.Path(td)
        _write_tree(
            rroot,
            {
                "src/formats/safetensors_hf.cpp": "void ok() { hf_reconcile_model_config(a, b); }\n",
                "src/formats/hf_config.h": "void hf_reconcile_model_config(int a, int b);\n",
                "src/formats/hf_config/reconcile.cpp": "void hf_reconcile_model_config(int a, int b) {}\n",
                "src/formats/fitq/fitq_open.cpp": "void f() { hf_reconcile_model_config(a, b); }\n",
                "src/backend/cpu/ok.cpp": "// slice_matrix_rows(x) expert_slice_2d(y) materialize_tensor(z)\nvoid ok() {}\n",
                "src/backend/metal/quant/metal_quant_fitq.mm": (
                    "int fitq_mtl_encode_embed(int k) {\n"
                    "  if (k == 0) return -ENOTSUP;\n"
                    "  return 0;\n"
                    "}\n"
                ),
                "src/backend/hip/quant/hip_quant_ops.cpp": (
                    "int HipQuantRegistry::launch_embed() { return -ENOTSUP; }\n"
                ),
            },
        )
        assert check_reliability_seams(rroot) == []

        (rroot / "src/backend/cpu/bad_slice.cpp").write_text(
            "void f() { slice_matrix_rows(a, 0, 1); expert_slice_2d(b, 0); }\n",
            encoding="utf-8",
        )
        errs = check_no_legacy_slice_helpers(rroot)
        assert len(errs) == 1 and "bad_slice.cpp" in errs[0], errs
        (rroot / "src/backend/cpu/bad_slice.cpp").unlink()

        (rroot / "src/backend/hip/bad_mat.cpp").parent.mkdir(parents=True, exist_ok=True)
        (rroot / "src/backend/hip/bad_mat.cpp").write_text(
            "int f() { return store->materialize_tensor(tv, sc, &p, &n); }\n",
            encoding="utf-8",
        )
        (rroot / "src/modalities/bad_mod.cpp").parent.mkdir(parents=True, exist_ok=True)
        (rroot / "src/modalities/bad_mod.cpp").write_text(
            "int g() { return store->materialize_tensor(tv, sc, &p, &n); }\n",
            encoding="utf-8",
        )
        errs = check_no_backend_materialize_tensor(rroot)
        assert len(errs) == 2 and any("bad_mat.cpp" in e for e in errs) and any("bad_mod.cpp" in e for e in errs), errs
        (rroot / "src/backend/hip/bad_mat.cpp").unlink()
        (rroot / "src/modalities/bad_mod.cpp").unlink()

        (rroot / "src/formats/mlx_safetensors.cpp").write_text(
            "void h() { hf_reconcile_model_config(a, b); }\n",
            encoding="utf-8",
        )
        errs = check_hf_reconcile_isolation(rroot)
        assert len(errs) == 1 and "mlx_safetensors.cpp" in errs[0], errs
        (rroot / "src/formats/mlx_safetensors.cpp").unlink()

        (rroot / "src/backend/metal/quant/metal_quant_exl3.mm").write_text(
            "int exl3_mtl_encode_embed(int a) { (void)a; return -ENOTSUP; }\n",
            encoding="utf-8",
        )
        (rroot / "src/backend/hip/quant/hip_quant_awq.cpp").write_text(
            "int awq_hip_launch_embed(int a) { return -ENOTSUP; }\n",
            encoding="utf-8",
        )
        errs = check_no_stub_gpu_embed_ops(rroot)
        assert len(errs) == 2 and any("metal_quant_exl3.mm" in e for e in errs) and any("hip_quant_awq.cpp" in e for e in errs), errs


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
