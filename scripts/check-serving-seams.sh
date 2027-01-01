#!/usr/bin/env bash
#
# scripts/check-serving-seams.sh — Mechanical enforcement of ADR 0005
# (docs/adr/0005-shared-http-transport-and-option-schema.md).
#
# Verifies:
#   1. Zero thread_local CORS/reply globals in src/server/**/*.{h,cpp} and src/scope/**/*.{h,cpp}.
#   2. Single HttpTransport owner for HTTP/auth/CORS/chunked primitives.
#   3. Transitive zero-GPU isolation of engine_options.h / src/core/engine_options/
#      and http_transport.h / src/base/http_transport/, plus zero duplicate option-schema helpers/casts.
#   4. Zero mirrored router drafter sizing helpers in cinder_device_pool.cpp / src/cli/device_pool/.
#
# Pass --self-test to also run built-in positive/negative self-checks.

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

# ADR 0004/0005 transitional allowlists (all emptied upon ADR 0005 acceptance).
THREAD_LOCAL_REPLY_ALLOWLIST: frozenset[str] = frozenset()

HTTP_DUP_ALLOWLIST: frozenset[str] = frozenset()

OPTION_SCHEMA_DUP_ALLOWLIST: frozenset[str] = frozenset()

ROUTER_DRAFTER_ALLOWLIST: frozenset[str] = frozenset()

HTTP_TRANSPORT_SYMBOLS = frozenset(
    {
        "constant_time_equals",
        "verify_request_api_key",
        "is_loopback_origin",
        "parse_cors_origin_config",
        "read_http_request",
    }
)

OPTION_SCHEMA_DUP_FNS = frozenset(
    {
        "is_valid_kv_type",
        "is_valid_mode",
    }
)

ROUTER_DRAFTER_FNS = frozenset(
    {
        "estimate_router_dflash2_bytes",
        "estimate_router_eagle3_bytes",
    }
)

SCOPE_INTERNAL_SUBPKGS = frozenset({"router", "fit", "jobs", "store"})
SCOPE_INTERNAL_PATH_RE = re.compile(
    r"(?:^|/)scope/(router|fit|jobs|store)/internal(?:/|$)"
    r"|^(?:\.\./)*(router|fit|jobs|store)/internal(?:/|$)"
)
SCOPE_INTERNAL_FILE_RE = re.compile(
    r"(?:^|/)scope_(router|fit|jobs|store)_internal\.h$"
)

FORBIDDEN_ZERO_GPU_INCLUDES = (
    "scheduler.h",
    "backend.h",
    "backend_*.h",
    "metal_*.h",
    "hip_*.h",
    "cuda_*.h",
    "Metal.h",
    "Foundation.h",
    "macrdna/*.h",
    "Metal/*.h",
    "Foundation/*.h",
    "hip/*.h",
    "cuda*.h",
    "*.metal",
    "*.hip",
    "*.cuh",
)


def strip_c_comments(src: str) -> str:
    """Strip C/C++ // and /* ... */ comments while preserving line numbers and literals."""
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
                    out.append(chunk)
                    continue

        if ch.isdigit() and not (i > 0 and (src[i - 1].isalnum() or src[i - 1] == "_")):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "'")):
                j += 1
            out.append(src[i:j])
            i = j
            continue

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

        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in (" ", "\t", "\r", "\n"):
        pos += 1
    return pos


def _skip_balanced(text: str, pos: int, open_ch: str, close_ch: str) -> int:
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


def extract_fn_defs_with_bodies(src: str) -> list[tuple[str, int, str]]:
    """Return (function_name, 1-based line, body_text) for namespace/top-level definitions."""
    code = strip_c_comments(src)
    cleaned_lines: list[str] = []
    in_pp = False
    for line in code.splitlines():
        if in_pp or line.lstrip().startswith("#"):
            cleaned_lines.append("")
            in_pp = line.rstrip().endswith("\\")
        else:
            cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    out: list[tuple[str, int, str]] = []
    n = len(text)
    i = 0
    brace_stack: list[bool] = []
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
            if j < n and text[j] == "<":
                j_after = _skip_balanced(text, j, "<", ">")
                if j_after != -1:
                    j = _skip_ws(text, j_after)
            if j >= n or text[j] != "(":
                continue
            k = _skip_balanced(text, j, "(", ")")
            if k == -1:
                continue
            while k < n:
                k = _skip_ws(text, k)
                qm = FN_TRAILING_QUAL_RE.match(text, k)
                if qm:
                    qword = qm.group(0)
                    k = qm.end()
                    if qword in ("noexcept", "__attribute__"):
                        k_ws = _skip_ws(text, k)
                        if k_ws < n and text[k_ws] == "(":
                            k_end = _skip_balanced(text, k_ws, "(", ")")
                            if k_end != -1:
                                k = k_end
                    continue
                if text.startswith("->", k):
                    k += 2
                    while k < n and text[k] not in ("{", ";"):
                        if text[k] == "(":
                            k_end = _skip_balanced(text, k, "(", ")")
                            if k_end == -1:
                                break
                            k = k_end
                        elif text[k] == "<":
                            k_end = _skip_balanced(text, k, "<", ">")
                            if k_end == -1:
                                k += 1
                            else:
                                k = k_end
                        else:
                            k += 1
                    continue
                break
            k = _skip_ws(text, k)
            if k < n and text[k] == "{":
                body_end = _skip_balanced(text, k, "{", "}")
                body_src = text[k:body_end] if body_end != -1 else text[k:]
                out.append((name, fn_line, body_src))
            continue
        i += 1

    return out


def find_line_matches(code: str, pattern: re.Pattern[str]) -> list[tuple[int, str]]:
    matches: list[tuple[int, str]] = []
    for ln, line in enumerate(code.splitlines(), start=1):
        if pattern.search(line):
            matches.append((ln, line.strip()))
    return matches


def check_no_thread_local_reply(
    root: pathlib.Path, allowlist: frozenset[str] = THREAD_LOCAL_REPLY_ALLOWLIST
) -> list[str]:
    errs: list[str] = []
    pat = re.compile(r"\bthread_local\b.*(?:cors|reply_origin|CorsReplyPolicy|g_scope_reply)", re.I)
    files: list[pathlib.Path] = []
    server_dir = root / "src" / "server"
    if server_dir.is_dir():
        for ext in ("*.h", "*.cpp"):
            files.extend(server_dir.rglob(ext))
    scope_dir = root / "src" / "scope"
    if scope_dir.is_dir():
        for ext in ("*.h", "*.cpp"):
            files.extend(scope_dir.rglob(ext))
    for p in sorted(set(files)):
        rel = p.relative_to(root).as_posix()
        if rel in allowlist or not p.is_file():
            continue
        code = strip_c_comments(p.read_text(encoding="utf-8"))
        for ln, txt in find_line_matches(code, pat):
            errs.append(f"{rel}:{ln}: forbidden thread_local HTTP reply/CORS state: {txt}")
    return errs


def _is_scope_forwarding_wrapper(rel: str, name: str, body: str) -> bool:
    if rel not in ("src/scope/scope_server.cpp", "src/scope/scope_server.h") or name != "is_loopback_origin":
        return False
    compact = " ".join(body.split())
    return bool(
        re.fullmatch(
            r"\{\s*return\s+(?:(?:::)?cinder::)?http::is_loopback_origin\([^;{}]+\)\s*;\s*\}",
            compact,
        )
    )


def check_no_duplicate_http_transport(
    root: pathlib.Path, allowlist: frozenset[str] = HTTP_DUP_ALLOWLIST
) -> list[str]:
    errs: list[str] = []
    class_pat = re.compile(r"\b(?:class|struct)\s+IncrementalChunkDecoder\b(?:\s+final)?\s*\{")
    scan_dirs = [root / "src", root / "apps"]
    files: list[pathlib.Path] = []
    for d in scan_dirs:
        if not d.is_dir():
            continue
        for ext in ("*.h", "*.hpp", "*.cpp", "*.mm"):
            files.extend(d.rglob(ext))

    fn_owners: dict[str, list[tuple[str, int]]] = {}
    class_owners: list[tuple[str, int, str]] = []

    for p in sorted(set(files)):
        rel = p.relative_to(root).as_posix()
        if rel in allowlist:
            continue
        is_owner = rel == "src/base/http_transport.h" or rel.startswith(
            "src/base/http_transport/"
        )
        src = p.read_text(encoding="utf-8")
        code = strip_c_comments(src)
        for name, ln, body in extract_fn_defs_with_bodies(src):
            if name in HTTP_TRANSPORT_SYMBOLS:
                if is_owner:
                    fn_owners.setdefault(name, []).append((rel, ln))
                else:
                    if _is_scope_forwarding_wrapper(rel, name, body):
                        continue
                    errs.append(
                        f"{rel}:{ln}: duplicate HTTP/auth/CORS definition '{name}' outside src/base/http_transport{{.h,/}}"
                    )
        code_no_lit = _strip_cpp_literals(code)
        for m in class_pat.finditer(code_no_lit):
            ln = code_no_lit[: m.start()].count("\n") + 1
            txt = " ".join(m.group(0).split())
            if is_owner:
                class_owners.append((rel, ln, txt))
            else:
                errs.append(
                    f"{rel}:{ln}: duplicate IncrementalChunkDecoder definition outside src/base/http_transport{{.h,/}}: {txt}"
                )

    for name, locs in sorted(fn_owners.items()):
        if len(locs) > 1:
            where = ", ".join(f"{r}:{l}" for r, l in locs)
            first_rel, first_ln = locs[0]
            errs.append(
                f"{first_rel}:{first_ln}: duplicate HTTP/auth/CORS definition '{name}' within src/base/http_transport{{.h,/}} ({where})"
            )
    if len(class_owners) > 1:
        where = ", ".join(f"{r}:{l}" for r, l, _ in class_owners)
        first_rel, first_ln, txt = class_owners[0]
        errs.append(
            f"{first_rel}:{first_ln}: duplicate IncrementalChunkDecoder definition within src/base/http_transport{{.h,/}} ({where}): {txt}"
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


def check_base_internal_header_isolation(root: pathlib.Path) -> list[str]:
    """Enforce incoming include isolation for src/base/{http_transport,log,net_socket}/internal/*
    from outside each header's owning src/base/<submod>/ directory."""
    errs: list[str] = []
    source_exts = {".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm"}
    dir_boundaries = (
        (
            "src/base/http_transport/",
            [
                "base/http_transport/internal/*",
                "http_transport/internal/*",
                "http_transport_internal.h",
            ],
        ),
        (
            "src/base/log/",
            [
                "base/log/internal/*",
                "log/internal/*",
                "log_internal.h",
            ],
        ),
        (
            "src/base/net_socket/",
            [
                "base/net_socket/internal/*",
                "net_socket/internal/*",
                "net_socket_internal.h",
            ],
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
            if len(parts) == 3 and parts[:2] == ("src", "base"):
                forbidden.append("internal/*")
            if forbidden:
                errs.extend(
                    check_forbidden_includes(
                        rel, path.read_text(encoding="utf-8"), forbidden, set()
                    )
                )
    return errs


def _resolve_local_include(
    root: pathlib.Path, cur_file: pathlib.Path, inc: str
) -> pathlib.Path | None:
    cand_rel = (cur_file.parent / inc).resolve()
    if cand_rel.is_file():
        return cand_rel
    for base in (root / "src", root / "apps", root):
        cand = (base / inc).resolve()
        if cand.is_file():
            return cand
    return None


def _is_forbidden_gpu_header(hdr: str) -> bool:
    base = pathlib.PurePosixPath(hdr).name
    for pat in FORBIDDEN_ZERO_GPU_INCLUDES:
        if fnmatch.fnmatchcase(hdr, pat) or fnmatch.fnmatchcase(base, pat):
            return True
    return False


def check_transitive_zero_gpu_headers(root: pathlib.Path, entries: tuple[str, ...]) -> list[str]:
    errs: list[str] = []
    inc_re = re.compile(r'^\s*#\s*(include|import)\s*(["<])([^">]+)[">]')
    gpu_tok_re = re.compile(r"\b(?:MTLDevice|id<MTL|hipError_t|cudaError_t|@interface)\b")

    for entry_rel in entries:
        entry = root / entry_rel
        if not entry.is_file():
            continue
        visited: set[pathlib.Path] = set()
        stack: list[tuple[pathlib.Path, list[str]]] = [(entry.resolve(), [entry_rel])]
        while stack:
            cur, chain = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            cur_rel = cur.relative_to(root).as_posix() if cur.is_relative_to(root) else str(cur)
            src = cur.read_text(encoding="utf-8")
            code = strip_c_comments(src)

            for ln, txt in find_line_matches(code, gpu_tok_re):
                errs.append(
                    f"{entry_rel}: transitive zero-GPU violation via {' -> '.join(chain)} ({cur_rel}:{ln}: {txt})"
                )

            for ln, line in enumerate(code.splitlines(), start=1):
                m = inc_re.match(line)
                if not m:
                    continue
                directive, delim, hdr = m.group(1), m.group(2), m.group(3).strip()
                if directive == "import" or _is_forbidden_gpu_header(hdr):
                    errs.append(
                        f"{entry_rel}: forbidden GPU/engine include #{directive} {delim}{hdr}{'>' if delim == '<' else '\"'} "
                        f"via {' -> '.join(chain)} ({cur_rel}:{ln})"
                    )
                    continue
                if delim == '"':
                    nxt = _resolve_local_include(root, cur, hdr)
                    if nxt is not None and nxt not in visited:
                        nxt_rel = (
                            nxt.relative_to(root).as_posix()
                            if nxt.is_relative_to(root)
                            else str(nxt)
                        )
                        stack.append((nxt, [*chain, nxt_rel]))
    return errs


def check_option_schema_dups(
    root: pathlib.Path, allowlist: frozenset[str] = OPTION_SCHEMA_DUP_ALLOWLIST
) -> list[str]:
    errs: list[str] = []
    fit_enum_pat = re.compile(r"\benum\s+(?:class\s+)?FitExecMode\b")
    fit_gpu_pat = re.compile(r"\bFitGpuChoice\b")
    exec_cast_pat = re.compile(r"\bstatic_cast\s*<\s*(?:cinder::)?ExecMode\s*>")
    gpu_cast_pat = re.compile(r"\bstatic_cast\s*<\s*(?:cinder::)?(?:Fit)?GpuChoice\s*>")

    files: list[pathlib.Path] = []
    for d in (root / "src", root / "apps", root / "tests"):
        if not d.is_dir():
            continue
        for ext in ("*.h", "*.hpp", "*.cpp", "*.mm"):
            files.extend(d.rglob(ext))

    for p in sorted(set(files)):
        rel = p.relative_to(root).as_posix()
        src = p.read_text(encoding="utf-8")
        code = strip_c_comments(src)

        if (
            rel not in allowlist
            and rel != "src/core/engine_options.h"
            and not rel.startswith("src/core/engine_options/")
        ):
            for name, ln, _ in extract_fn_defs_with_bodies(src):
                if name in OPTION_SCHEMA_DUP_FNS:
                    errs.append(
                        f"{rel}:{ln}: duplicate option helper '{name}' outside src/core/engine_options/"
                    )
        for ln, txt in find_line_matches(code, fit_enum_pat):
            errs.append(
                f"{rel}:{ln}: duplicate FitExecMode enum definition (alias 'using FitExecMode = ExecMode' only): {txt}"
            )
        for ln, txt in find_line_matches(code, fit_gpu_pat):
            errs.append(
                f"{rel}:{ln}: removed FitGpuChoice type reference (use GpuChoice): {txt}"
            )
        for ln, txt in find_line_matches(code, exec_cast_pat):
            errs.append(f"{rel}:{ln}: forbidden static_cast<ExecMode> bridge: {txt}")
        for ln, txt in find_line_matches(code, gpu_cast_pat):
            errs.append(f"{rel}:{ln}: forbidden static_cast<GpuChoice> bridge: {txt}")
    return errs


def check_scope_internal_header_isolation(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    inc_re = re.compile(r'^\s*#\s*(?:include|import)\s*["<]([^">]+)[">]')
    files: list[pathlib.Path] = []
    for d in (root / "src", root / "apps"):
        if not d.is_dir():
            continue
        for ext in ("*.h", "*.hpp", "*.c", "*.cc", "*.cpp", "*.m", "*.mm"):
            files.extend(d.rglob(ext))

    for p in sorted(set(files)):
        rel = p.relative_to(root).as_posix()
        rel_parts = rel.split("/")
        includer_subpkg: str | None = None
        if (
            len(rel_parts) >= 4
            and rel_parts[0] == "src"
            and rel_parts[1] == "scope"
            and rel_parts[2] in SCOPE_INTERNAL_SUBPKGS
        ):
            includer_subpkg = rel_parts[2]

        code = strip_c_comments(p.read_text(encoding="utf-8"))
        for ln, line in enumerate(code.splitlines(), start=1):
            m = inc_re.match(line)
            if not m:
                continue
            hdr = m.group(1).strip()
            norm = posixpath.normpath(hdr.replace("\\", "/"))
            targets: list[str] = []
            pm = SCOPE_INTERNAL_PATH_RE.search(norm)
            if pm:
                targets.append(pm.group(1) or pm.group(2))
            fm = SCOPE_INTERNAL_FILE_RE.search(norm)
            if fm and fm.group(1) not in targets:
                targets.append(fm.group(1))
            for tgt_subpkg in targets:
                if includer_subpkg != tgt_subpkg:
                    errs.append(
                        f"{rel}:{ln}: forbidden private scope/{tgt_subpkg} internal header include '{hdr}' outside src/scope/{tgt_subpkg}/"
                    )
    return errs


def check_no_duplicate_placement_solver(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    pat = re.compile(r"\bresolve_(?:split_layer|prefill_accel_split_layer|hip_experts)\b")
    sched_dir = root / "src/runtime/scheduler"
    if not sched_dir.is_dir():
        return errs
    for p in sorted(sched_dir.rglob("*")):
        if not p.is_file() or p.suffix not in (".h", ".cpp"):
            continue
        rel = p.relative_to(root).as_posix()
        code = strip_c_comments(p.read_text(encoding="utf-8"))
        for ln, txt in find_line_matches(code, pat):
            errs.append(
                f"{rel}:{ln}: duplicate scheduler placement solver must live in src/fit/model_fit: {txt}"
            )
    return errs


def _iter_device_pool_files(root: pathlib.Path) -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    legacy = root / "src/cli/cinder_device_pool.cpp"
    if legacy.is_file():
        files.append(legacy)
    pool_dir = root / "src/cli/device_pool"
    if pool_dir.is_dir():
        for ext in ("*.h", "*.hpp", "*.cpp", "*.mm"):
            files.extend(pool_dir.rglob(ext))
    return sorted(set(files))


def check_no_mirrored_router_drafter_sizing(
    root: pathlib.Path, allowlist: frozenset[str] = ROUTER_DRAFTER_ALLOWLIST
) -> list[str]:
    errs: list[str] = []
    for p in _iter_device_pool_files(root):
        rel = p.relative_to(root).as_posix()
        if rel in allowlist:
            continue
        src = p.read_text(encoding="utf-8")
        for name, ln, _ in extract_fn_defs_with_bodies(src):
            if name in ROUTER_DRAFTER_FNS:
                errs.append(
                    f"{rel}:{ln}: mirrored router drafter sizing '{name}' must delegate to src/fit/model_memory_geometry"
                )
    return errs


def check_no_duplicate_auto_isq_ladder(root: pathlib.Path) -> list[str]:
    errs: list[str] = []
    ladder_pat = re.compile(
        r"(?:\b(?:cinder::)?IsqScheme\s+\w+\s*\[[^\]]*\]\s*=\s*\{[^}]*(?:cinder::)?IsqScheme::[^}]*\}"
        r"|\bstd::(?:array|vector|initializer_list)\s*<\s*(?:cinder::)?IsqScheme\b[^;{=(]*\s*(?:=\s*)?\{[^}]*(?:cinder::)?IsqScheme::[^}]*\}"
        r"|\{\s*(?:cinder::)?IsqScheme::\w+\s*,\s*(?:cinder::)?IsqScheme::\w+[^}]*\})",
        re.MULTILINE,
    )
    files: list[pathlib.Path] = []
    for d in (root / "src", root / "apps"):
        if not d.is_dir():
            continue
        for ext in ("*.h", "*.hpp", "*.cpp", "*.mm"):
            files.extend(d.rglob(ext))
    for p in sorted(set(files)):
        rel = p.relative_to(root).as_posix()
        if rel == "src/fit/quant_isq.cpp":
            continue
        code = strip_c_comments(p.read_text(encoding="utf-8"))
        for m in ladder_pat.finditer(code):
            ln = code[: m.start()].count("\n") + 1
            snippet = " ".join(m.group(0).split())
            errs.append(
                f"{rel}:{ln}: duplicate auto-ISQ ladder definition outside src/fit/quant_isq.cpp: {snippet}"
            )
    return errs


FLAG_CMP_PAT = re.compile(
    r'(?:==|!=)\s*"(--[a-z0-9-]+)"'
    r'|"(--[a-z0-9-]+)"\s*(?:==|!=)'
    r'|(?:std::)?strcmp\s*\(\s*(?:[^,;()]|\([^()]*\))+\s*,\s*"(--[a-z0-9-]+)"\s*\)'
    r'|(?:std::)?strcmp\s*\(\s*"(--[a-z0-9-]+)"\s*,\s*(?:[^,;()]|\([^()]*\))+\s*\)'
    r'|match_flag\s*\([^,]+,\s*"(--[a-z0-9-]+)"'
    r'|match_value_flag\s*\([^,]+,[^,]+,\s*"(--[a-z0-9-]+)"'
    r'|match_arg_value\s*\([^,]+,[^,]+,\s*"(--[a-z0-9-]+)"'
    r'|split_eq\s*\(\s*"(--[a-z0-9-]+)"',
    re.S,
)


def _strip_cpp_literals(code: str) -> str:
    """Replace C++ string/char/raw-string literals with spaces while preserving line structure."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "R" and i + 1 < n and code[i + 1] == '"':
            j = i + 2
            while j < n and code[j] != "(" and code[j] not in " \t\r\n()\\":
                j += 1
            if j < n and code[j] == "(":
                delim = code[i + 2 : j]
                end_seq = f"){delim}\""
                end_pos = code.find(end_seq, j + 1)
                end_idx = (end_pos + len(end_seq)) if end_pos != -1 else n
                out.append("".join("\n" if c == "\n" else " " for c in code[i:end_idx]))
                i = end_idx
                continue
        if ch in ('"', "'"):
            q = ch
            out.append(" ")
            i += 1
            while i < n:
                c = code[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if code[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == q:
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _body_calls_any(body: str, names: tuple[str, ...]) -> bool:
    clean = _strip_cpp_literals(body)
    for name in names:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", clean):
            return True
    return False


def _split_cpp_init_fields(row: str) -> list[str]:
    """Split a balanced `{ ... }` C++ initializer row into top-level comma-separated fields."""
    if not (row.startswith("{") and row.endswith("}")):
        raise ValueError(f"expected braced initializer row, got: {row[:40]!r}")
    fields: list[str] = []
    cur: list[str] = []
    depth = 0
    in_str: str | None = None
    i = 1
    n = len(row) - 1
    while i < n:
        ch = row[i]
        if in_str is not None:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                cur.append(row[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("R", "u", "U", "L"):
            prev_is_ident = i > 0 and (row[i - 1].isalnum() or row[i - 1] == "_")
            if not prev_is_ident:
                rm = RAW_STR_START_RE.match(row, i)
                if rm:
                    end_marker = ")" + rm.group(1) + '"'
                    end_pos = row.find(end_marker, rm.end())
                    nxt = n if end_pos == -1 else end_pos + len(end_marker)
                    cur.append(row[i:nxt])
                    i = nxt
                    continue
        if ch.isdigit() and not (i > 0 and (row[i - 1].isalnum() or row[i - 1] == "_")):
            j = i + 1
            while j < n and (row[j].isalnum() or row[j] in ("_", "'")):
                j += 1
            cur.append(row[i:j])
            i = j
            continue
        if ch in ('"', "'"):
            in_str = ch
            cur.append(ch)
            i += 1
            continue
        if ch in ("{", "("):
            depth += 1
            cur.append(ch)
        elif ch in ("}", ")"):
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced nested delimiter inside kEngineOptionSpecs row")
            cur.append(ch)
        elif ch == "," and depth == 0:
            fields.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if in_str is not None or depth != 0:
        raise ValueError("unterminated string or nested delimiter inside kEngineOptionSpecs row")
    tail = "".join(cur).strip()
    if tail:
        fields.append(tail)
    return fields


def _bound_engine_flags_from_repo(
    root: pathlib.Path, *, min_cli_exposed: int = 1
) -> frozenset[str]:
    opt_cpp = root / "src/core/engine_options/option_specs.cpp"
    if not opt_cpp.is_file():
        raise ValueError("missing src/core/engine_options/option_specs.cpp")
    opt_rel = opt_cpp.relative_to(root).as_posix()
    code = strip_c_comments(opt_cpp.read_text(encoding="utf-8"))
    decl_m = re.search(r"\bkEngineOptionSpecs\s*\[\s*\]\s*=", code)
    if not decl_m:
        raise ValueError(f"{opt_rel}: missing kEngineOptionSpecs[] initializer")
    brace_start = _skip_ws(code, decl_m.end())
    if brace_start >= len(code) or code[brace_start] != "{":
        raise ValueError(f"{opt_rel}: expected '{{' after kEngineOptionSpecs[] =")

    depth = 0
    in_str: str | None = None
    rows: list[str] = []
    row_start: int | None = None
    i = brace_start
    n = len(code)
    end_pos = -1

    while i < n:
        ch = code[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("R", "u", "U", "L"):
            prev_is_ident = i > 0 and (code[i - 1].isalnum() or code[i - 1] == "_")
            if not prev_is_ident:
                rm = RAW_STR_START_RE.match(code, i)
                if rm:
                    end_marker = ")" + rm.group(1) + '"'
                    raw_end = code.find(end_marker, rm.end())
                    if raw_end == -1:
                        raise ValueError("unterminated raw string inside kEngineOptionSpecs[]")
                    i = raw_end + len(end_marker)
                    continue
        if ch.isdigit() and not (i > 0 and (code[i - 1].isalnum() or code[i - 1] == "_")):
            while i < n and (code[i].isalnum() or code[i] in ("_", "'")):
                i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
            if depth == 2:
                row_start = i
        elif ch == "}":
            if depth == 2:
                if row_start is None:
                    raise ValueError("malformed row inside kEngineOptionSpecs[]")
                rows.append(code[row_start : i + 1])
                row_start = None
            depth -= 1
            if depth == 0:
                end_pos = i + 1
                break
        i += 1

    if end_pos == -1 or depth != 0 or in_str is not None:
        raise ValueError(f"{opt_rel}: unbalanced braces/strings in kEngineOptionSpecs[]")
    semi = _skip_ws(code, end_pos)
    if semi >= n or code[semi] != ";":
        raise ValueError(f"{opt_rel}: expected ';' after kEngineOptionSpecs[]")
    if not rows:
        raise ValueError(f"{opt_rel}: kEngineOptionSpecs[] parsed zero rows")

    flags: set[str] = set()
    for idx, row in enumerate(rows):
        fields = _split_cpp_init_fields(row)
        if len(fields) < 8:
            raise ValueError(
                f"{opt_rel}: kEngineOptionSpecs[{idx}] has {len(fields)} fields (expected >= 8)"
            )
        flag_m = re.fullmatch(r'"(--[a-z0-9-]+)"', fields[0])
        if not flag_m:
            raise ValueError(
                f"{opt_rel}: kEngineOptionSpecs[{idx}] invalid flag token {fields[0]!r}"
            )
        cli_exposed = fields[5]
        if cli_exposed not in ("true", "false"):
            raise ValueError(
                f"{opt_rel}: kEngineOptionSpecs[{idx}] ({flag_m.group(1)}) invalid cli_exposed {cli_exposed!r}"
            )
        help_group = fields[7]
        if cli_exposed == "true":
            if help_group == "OptionHelpGroup::ServerOnly":
                raise ValueError(
                    f"{opt_rel}: kEngineOptionSpecs[{idx}] ({flag_m.group(1)}) cannot be both cli_exposed and ServerOnly"
                )
            flags.add(flag_m.group(1))

    if len(flags) < min_cli_exposed:
        raise ValueError(
            f"{opt_rel}: extracted {len(flags)} cli_exposed flags, expected >= {min_cli_exposed}"
        )
    return frozenset(flags)


def _find_fn_bodies(src: str, name: str) -> list[tuple[int, str]]:
    return [(ln, body) for fn_name, ln, body in extract_fn_defs_with_bodies(src) if fn_name == name]


def check_centralized_bound_engine_options(
    root: pathlib.Path, *, min_cli_exposed: int = 99
) -> list[str]:
    errs: list[str] = []
    try:
        bound_flags = _bound_engine_flags_from_repo(root, min_cli_exposed=min_cli_exposed)
    except ValueError as exc:
        return [f"kEngineOptionSpecs extraction failed: {exc}"]

    cli_h = root / "src/fit/cli_options.h"
    if cli_h.is_file():
        cli_src = cli_h.read_text(encoding="utf-8")
        cli_code = strip_c_comments(cli_src)
        try_parse_bodies = _find_fn_bodies(cli_src, "try_parse_engine_flag")
        if not try_parse_bodies or not any(
            _body_calls_any(body, ("parse_bound_engine_flag",))
            for _, body in try_parse_bodies
        ):
            errs.append(
                "src/fit/cli_options.h: try_parse_engine_flag() body must delegate to parse_bound_engine_flag()"
            )
        for m in FLAG_CMP_PAT.finditer(cli_code):
            flag = next(g for g in m.groups() if g)
            if flag in bound_flags:
                ln = cli_code[: m.start()].count("\n") + 1
                errs.append(
                    f"src/fit/cli_options.h:{ln}: ad-hoc bound option branch '{flag}' must live in src/core/engine_options/"
                )

    for rel in ("apps/cinder-infer/main.cpp", "apps/cinder-serve/serve_main.cpp"):
        p = root / rel
        if p.is_file():
            src = p.read_text(encoding="utf-8")
            usage_bodies = _find_fn_bodies(src, "print_usage")
            if not usage_bodies or not any(
                _body_calls_any(body, ("format_engine_options_usage",))
                for _, body in usage_bodies
            ):
                errs.append(
                    f"{rel}: print_usage() body must delegate to format_engine_options_usage()"
                )

    pool_files = _iter_device_pool_files(root)
    if pool_files:
        build_defs: list[tuple[str, str]] = []
        extra_defs: list[tuple[str, str]] = []
        for p in pool_files:
            rel = p.relative_to(root).as_posix()
            src = p.read_text(encoding="utf-8")
            for _, body in _find_fn_bodies(src, "build_child_serve_args"):
                build_defs.append((rel, body))
            for _, body in _find_fn_bodies(src, "parse_extra_args_via_schema"):
                extra_defs.append((rel, body))
        if not build_defs:
            errs.append(
                "src/cli/device_pool: build_child_serve_args() body must delegate to append_bound_engine_argv()"
            )
        else:
            for loc, body in build_defs:
                if not _body_calls_any(
                    body,
                    (
                        "append_bound_engine_argv",
                        "append_bound_engine_argv_filtered",
                        "append_bound_engine_flag",
                    ),
                ):
                    errs.append(
                        f"{loc}: build_child_serve_args() body must delegate to append_bound_engine_argv()"
                    )
        if not extra_defs:
            errs.append(
                "src/cli/device_pool: parse_extra_args_via_schema() body must delegate to parse_bound_engine_flag() / parse_bound_engine_args_with_arity()"
            )
        else:
            for loc, body in extra_defs:
                if not _body_calls_any(
                    body,
                    ("parse_bound_engine_flag", "parse_bound_engine_args_with_arity"),
                ):
                    errs.append(
                        f"{loc}: parse_extra_args_via_schema() body must delegate to parse_bound_engine_flag() / parse_bound_engine_args_with_arity()"
                    )

    files: list[pathlib.Path] = []
    for d in (root / "src", root / "apps"):
        if not d.is_dir():
            continue
        for ext in ("*.h", "*.hpp", "*.cpp", "*.mm"):
            files.extend(d.rglob(ext))

    strict_thresholds = {
        "apps/cinder-serve/serve_main.cpp": 0,
        "apps/cinder-infer/main.cpp": 1,
        "src/cli/cinder_device_pool.cpp": 1,
    }
    device_pool_matched_flags: set[str] = set()
    device_pool_flag_files: list[str] = []
    for p in sorted(set(files)):
        rel = p.relative_to(root).as_posix()
        if (
            rel in ("src/core/engine_options.h", "src/fit/cli_options.h")
            or rel.startswith("src/core/engine_options/")
        ):
            continue
        code = strip_c_comments(p.read_text(encoding="utf-8"))
        matched_flags: set[str] = set()
        for m in FLAG_CMP_PAT.finditer(code):
            flag = next(g for g in m.groups() if g)
            if flag in bound_flags:
                matched_flags.add(flag)
        if rel.startswith("src/cli/device_pool/"):
            if matched_flags:
                device_pool_matched_flags.update(matched_flags)
                device_pool_flag_files.append(rel)
            continue
        threshold = strict_thresholds.get(rel, 6)
        if len(matched_flags) > threshold:
            sample = ", ".join(sorted(matched_flags)[:5])
            errs.append(
                f"{rel}: ad-hoc bound engine-flag parser chain ({len(matched_flags)} distinct bound flags, e.g. {sample}) "
                f"exceeds limit ({threshold}); delegate to parse_bound_engine_flag()"
            )
    if len(device_pool_matched_flags) > 1:
        sample = ", ".join(sorted(device_pool_matched_flags)[:5])
        where = ", ".join(device_pool_flag_files)
        errs.append(
            f"src/cli/device_pool/ ({where}): ad-hoc bound engine-flag parser chain ({len(device_pool_matched_flags)} distinct bound flags, e.g. {sample}) "
            "exceeds limit (1); delegate to parse_bound_engine_flag()"
        )

    return errs


def _zero_gpu_entries(root: pathlib.Path) -> tuple[str, ...]:
    source_exts = (".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm")

    def append_dir(entries: list[str], rel_dir: str) -> None:
        d = root / rel_dir
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix in source_exts:
                    entries.append(p.relative_to(root).as_posix())

    entries: list[str] = ["src/core/engine_options.h"]
    append_dir(entries, "src/core/engine_options")
    entries.extend(
        (
            "src/fit/cli_options.h",
            "src/base/http_transport.h",
        )
    )
    append_dir(entries, "src/base/http_transport")
    entries.append("src/base/net_socket.h")
    append_dir(entries, "src/base/net_socket")
    entries.append("src/base/log.h")
    append_dir(entries, "src/base/log")
    return tuple(entries)


def run_repo_checks(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for req in (
        "src/base/http_transport.h",
        "src/base/http_transport/internal/http_transport_internal.h",
        "src/base/http_transport/http_wire_parse.cpp",
        "src/base/http_transport/http_framing_sse.cpp",
        "src/base/http_transport/http_wire_send.cpp",
        "src/base/http_transport/http_security.cpp",
        "src/base/net_socket.h",
        "src/base/net_socket/internal/net_socket_internal.h",
        "src/base/net_socket/net_socket_listen.cpp",
        "src/base/net_socket/net_socket_client.cpp",
        "src/base/log.h",
        "src/base/log/internal/log_internal.h",
        "src/base/log/log_core.cpp",
        "src/base/log/log_format_redact.cpp",
        "src/base/log/log_sinks.cpp",
        "src/core/engine_options.h",
        "src/core/engine_options/option_specs.cpp",
    ):
        if not (root / req).is_file():
            errors.append(f"missing expected file: {req}")

    errors.extend(check_no_thread_local_reply(root))
    errors.extend(check_base_internal_header_isolation(root))
    errors.extend(check_no_duplicate_http_transport(root))
    errors.extend(check_transitive_zero_gpu_headers(root, _zero_gpu_entries(root)))
    errors.extend(check_option_schema_dups(root))
    errors.extend(check_no_mirrored_router_drafter_sizing(root))
    errors.extend(check_no_duplicate_auto_isq_ladder(root))
    errors.extend(check_no_duplicate_placement_solver(root))
    errors.extend(check_scope_internal_header_isolation(root))
    errors.extend(check_centralized_bound_engine_options(root))
    return errors


def _write_tree(root: pathlib.Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def run_self_tests() -> None:
    real_rows_sample = (
        '#include "core/engine_options.h"\n'
        "namespace cinder {\n"
        "constexpr EngineOptionSpec kEngineOptionSpecs[] = {\n"
        '    {"--host", OptionValueKind::String, true, "", false, false, "", OptionHelpGroup::ServerOnly, "<addr>", "Listen address (server)"},\n'
        '    {"--model", OptionValueKind::String, true, "", false, true, "-m", OptionHelpGroup::ModelPlacement, "<path>", "GGUF file or dir (required; alias: -m)", {}, {}, nullptr, nullptr},\n'
        '    {"--mode", OptionValueKind::Enum, true, "mode", false, true, "", OptionHelpGroup::ModelPlacement, "<mode>", "Execution mode", {}, {}, nullptr, nullptr},\n'
        '    {"--auto-policy", OptionValueKind::Enum, true, "auto_policy", false, true, "", OptionHelpGroup::ModelPlacement, "<policy>", "Auto placement policy", {}, {}, nullptr, nullptr},\n'
        '    {"--context-len", OptionValueKind::Int, true, "context_len", false, true, "", OptionHelpGroup::SamplingAndCache, "<N>", "Context len; 0=auto", kU32Pos, {}, nullptr, nullptr},\n'
        '    {"--kv-type", OptionValueKind::Enum, true, "kv_type", false, true, "", OptionHelpGroup::KvCacheAndSwap, "<type>", "KV cache format", {}, {}, nullptr, nullptr},\n'
        '    {"--kv-type-k", OptionValueKind::Enum, true, "kv_type_k", false, true, "", OptionHelpGroup::KvCacheAndSwap, "<type>", "Override K format", {}, {}, nullptr, nullptr},\n'
        '    {"--kv-type-v", OptionValueKind::Enum, true, "kv_type_v", false, true, "", OptionHelpGroup::KvCacheAndSwap, "<type>", "Override V format", {}, {}, nullptr, nullptr},\n'
        '    {"--split-layer", OptionValueKind::Int, true, "split_layer", false, true, "", OptionHelpGroup::ModelPlacement, "<N>", "Layer split (0 = auto)", kU32Any, {}, nullptr, nullptr},\n'
        '    {"--expert-ratio", OptionValueKind::Float, true, "expert_ratio", false, true, "", OptionHelpGroup::ModelPlacement, "<float>", "Expert fraction", {}, kUnitClosed, nullptr, nullptr},\n'
        '    {"--pd-min-prompt-tokens", OptionValueKind::Int, true, "pd_min_prompt_tokens", false, true, "", OptionHelpGroup::ModelPlacement, "<N>", "Short-prompt bypass threshold (default: 256; 0=always)", kU32Any, {}, nullptr, nullptr},\n'
        '    {"--draft-mode", OptionValueKind::Enum, true, "draft_mode", false, true, "", OptionHelpGroup::Speculative, "<mode>", "Speculative mode", {}, {}, nullptr, nullptr},\n'
        '    {"--draft-tokens", OptionValueKind::Int, true, "draft_tokens", false, true, "", OptionHelpGroup::Speculative, "<K>", "Draft tokens (default: 4; dflash2: block_size - 1; ngram: 8)", kU32Pos, {}, nullptr, nullptr},\n'
        "};\n"
        "}\n"
    )
    base = {
        "src/base/net_socket.h": "#pragma once\n#include <string>\n",
        "src/base/net_socket/internal/net_socket_internal.h": (
            '#pragma once\n#include "base/net_socket.h"\n'
        ),
        "src/base/net_socket/net_socket_listen.cpp": (
            '#include "base/net_socket.h"\n'
            '#include "base/net_socket/internal/net_socket_internal.h"\n'
        ),
        "src/base/net_socket/net_socket_client.cpp": (
            '#include "base/net_socket.h"\n'
            '#include "internal/net_socket_internal.h"\n'
        ),
        "src/base/log.h": "#pragma once\n#include <string>\n",
        "src/base/log/internal/log_internal.h": (
            '#pragma once\n#include "base/log.h"\n'
        ),
        "src/base/log/log_core.cpp": (
            '#include "base/log.h"\n'
            '#include "base/log/internal/log_internal.h"\n'
        ),
        "src/base/log/log_format_redact.cpp": (
            '#include "base/log.h"\n'
            '#include "internal/log_internal.h"\n'
        ),
        "src/base/log/log_sinks.cpp": (
            '#include "base/log.h"\n'
            '#include "base/log/internal/log_internal.h"\n'
        ),
        "src/base/http_transport.h": (
            '#pragma once\n#include "base/net_socket.h"\n'
            "class IncrementalChunkDecoder\n{\n};\n"
        ),
        "src/base/http_transport/internal/http_transport_internal.h": (
            '#pragma once\n#include "base/http_transport.h"\n'
        ),
        "src/base/http_transport/http_wire_parse.cpp": (
            '#include "base/http_transport.h"\n'
            '#include "base/http_transport/internal/http_transport_internal.h"\n'
            "int read_http_request() { return 0; }\n"
        ),
        "src/base/http_transport/http_framing_sse.cpp": (
            '#include "base/http_transport.h"\n'
            '#include "internal/http_transport_internal.h"\n'
        ),
        "src/base/http_transport/http_wire_send.cpp": (
            '#include "base/http_transport.h"\n'
            '#include "base/http_transport/internal/http_transport_internal.h"\n'
        ),
        "src/base/http_transport/http_security.cpp": (
            '#include "base/http_transport.h"\n'
            '#include "base/http_transport/internal/http_transport_internal.h"\n'
            "bool constant_time_equals(std::string_view, std::string_view) { return true; }\n"
        ),
        "src/core/kv_types.h": "#pragma once\n#include <cstdint>\n",
        "src/core/engine_options.h": '#pragma once\n#include "core/kv_types.h"\n',
        "src/core/engine_options/option_specs.cpp": real_rows_sample,
        "src/fit/model_fit.h": "#pragma once\nusing FitExecMode = ExecMode;\n",
        "src/server/server.cpp": '#include "base/http_transport.h"\nvoid ok() {}\n',
        "src/scope/scope_server.cpp": (
            '#include "base/http_transport.h"\n'
            "namespace cinder::scope {\n"
            "bool is_loopback_origin(std::string_view origin) { return cinder::http::is_loopback_origin(origin); }\n"
            "}\n"
        ),
        "src/fit/cli_options.h": (
            '#pragma once\n#include "core/engine_options.h"\n'
            "inline int try_parse_engine_flag(int argc, char **argv, int &i, EngineOptions &opts, EngineCliState &st) {\n"
            "  bool handled = false; std::string err;\n"
            "  return parse_bound_engine_flag(argv[i], i, argc, argv, opts, handled, err, &st);\n"
            "}\n"
        ),
        "apps/cinder-infer/main.cpp": "void print_usage() { (void)format_engine_options_usage(); }\n",
        "apps/cinder-serve/serve_main.cpp": "void print_usage() { (void)format_engine_options_usage(); }\n",
        "src/runtime/scheduler/scheduler.cpp": "void ok() {}\n",
        "src/cli/cinder_router.cpp": '#include "http_transport.h"\nvoid ok() {}\n',
        "src/cli/cinder_device_pool.cpp": (
            "void parse_extra_args_via_schema() { std::string e; (void)parse_bound_engine_args_with_arity(args, opts, &st, e, false); }\n"
            "std::vector<std::string> build_child_serve_args() { std::vector<std::string> a; append_bound_engine_argv_filtered(opts, def, nullptr, a); return a; }\n"
        ),
    }

    with tempfile.TemporaryDirectory() as td:
        sample_root = pathlib.Path(td)
        _write_tree(sample_root, base)
        extracted = _bound_engine_flags_from_repo(sample_root, min_cli_exposed=12)
        assert "--model" in extracted, extracted
        assert "--pd-min-prompt-tokens" in extracted, extracted
        assert "--draft-tokens" in extracted, extracted
        assert "--host" not in extracted, extracted
        assert len(extracted) == 12, extracted

    def check_all(files: dict[str, str], min_cli_exposed: int = 1) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _write_tree(root, files)
            errs: list[str] = []
            errs.extend(check_no_thread_local_reply(root, allowlist=frozenset()))
            errs.extend(check_base_internal_header_isolation(root))
            errs.extend(check_no_duplicate_http_transport(root, allowlist=frozenset()))
            errs.extend(check_transitive_zero_gpu_headers(root, _zero_gpu_entries(root)))
            errs.extend(check_option_schema_dups(root, allowlist=frozenset()))
            errs.extend(check_no_mirrored_router_drafter_sizing(root, allowlist=frozenset()))
            errs.extend(check_no_duplicate_auto_isq_ladder(root))
            errs.extend(check_no_duplicate_placement_solver(root))
            errs.extend(check_scope_internal_header_isolation(root))
            errs.extend(
                check_centralized_bound_engine_options(root, min_cli_exposed=min_cli_exposed)
            )
            return errs

    def with_file(rel: str, text: str) -> dict[str, str]:
        out = dict(base)
        out[rel] = text
        return out

    # Positive baseline (including scope_server.{cpp,h} forwarding wrappers & FitExecMode alias).
    assert check_all(base) == []
    assert check_all(
        with_file(
            "src/scope/scope_server.cpp",
            '#include "http_transport.h"\nnamespace cinder::scope {\nbool is_loopback_origin(std::string_view origin) { return http::is_loopback_origin(origin); }\n}\n',
        )
    ) == []
    assert check_all(
        with_file(
            "src/scope/scope_server.h",
            '#pragma once\n#include "http_transport.h"\nnamespace cinder::scope {\ninline bool is_loopback_origin(std::string_view origin) { return http::is_loopback_origin(origin); }\n}\n',
        )
    ) == []

    # 1. thread_local CORS/reply globals rejected (across split src/server/** and src/scope/**).
    errs = check_all(with_file("src/server/server.cpp", "thread_local CorsReplyPolicy g_cors_reply_policy;\n"))
    assert len(errs) == 1 and "thread_local" in errs[0], errs
    errs = check_all(with_file("src/server/server_http_loop.cpp", "thread_local CorsReplyPolicy g_cors_reply_policy;\n"))
    assert len(errs) == 1 and "src/server/server_http_loop.cpp" in errs[0] and "thread_local" in errs[0], errs
    errs = check_all(with_file("src/server/internal/server_impl.h", "thread_local std::string g_cors_origin;\n"))
    assert len(errs) == 1 and "src/server/internal/server_impl.h" in errs[0] and "thread_local" in errs[0], errs
    errs = check_all(with_file("src/server/routes/server_openai.cpp", "thread_local std::string g_reply_origin;\n"))
    assert len(errs) == 1 and "src/server/routes/server_openai.cpp" in errs[0] and "thread_local" in errs[0], errs
    errs = check_all(with_file("src/scope/scope_server.cpp", "thread_local std::string g_scope_reply_origin;\n"))
    assert len(errs) == 1 and "thread_local" in errs[0], errs
    errs = check_all(with_file("src/scope/scope_server_hooks.cpp", "thread_local std::string g_scope_reply_origin;\n"))
    assert len(errs) == 1 and "src/scope/scope_server_hooks.cpp" in errs[0] and "thread_local" in errs[0], errs
    errs = check_all(with_file("src/scope/router/scope_router.cpp", "thread_local std::string g_cors_origin;\n"))
    assert len(errs) == 1 and "src/scope/router/scope_router.cpp" in errs[0] and "thread_local" in errs[0], errs

    # 2. Duplicate HTTP/auth/CORS/chunked definitions rejected.
    for sym in ("constant_time_equals", "verify_request_api_key", "parse_cors_origin_config", "read_http_request"):
        errs = check_all(with_file("src/cli/cinder_router.cpp", f"void {sym}() {{}}\n"))
        assert len(errs) == 1 and sym in errs[0], (sym, errs)
    errs = check_all(with_file("src/cli/cinder_router.cpp", "bool is_loopback_origin(std::string_view) { return false; }\n"))
    assert len(errs) == 1 and "is_loopback_origin" in errs[0], errs
    errs = check_all(with_file("src/scope/scope_server.cpp", "bool is_loopback_origin(std::string_view) { return false; }\n"))
    assert len(errs) == 1 and "is_loopback_origin" in errs[0], errs
    errs = check_all(with_file("src/cli/cinder_router.cpp", "class IncrementalChunkDecoder {\n};\n"))
    assert len(errs) == 1 and "IncrementalChunkDecoder" in errs[0], errs

    # 3. Transitive zero-GPU include violations & option-schema duplicates rejected.
    errs = check_all(
        {
            **base,
            "src/base/helper.h": '#include "scheduler.h"\n',
            "src/base/http_transport.h": '#pragma once\n#include "base/helper.h"\n',
        }
    )
    assert any("scheduler.h" in e for e in errs), errs
    errs = check_all(with_file("src/core/engine_options.h", '#pragma once\n#include <macrdna/metal.h>\n'))
    assert any("macrdna/metal.h" in e for e in errs), errs
    errs = check_all(with_file("src/cli/cinder_bench.cpp", "bool is_valid_kv_type(std::string_view) { return true; }\n"))
    assert len(errs) == 1 and "is_valid_kv_type" in errs[0], errs
    errs = check_all(with_file("src/cli/cinder_launch.cpp", "bool is_valid_mode(std::string_view) { return true; }\n"))
    assert len(errs) == 1 and "is_valid_mode" in errs[0], errs
    errs = check_all(with_file("src/fit/model_fit.h", "enum class FitExecMode { SingleCpu };\n"))
    assert len(errs) == 1 and "FitExecMode" in errs[0], errs
    errs = check_all(with_file("src/fit/model_fit.h", "using G = FitGpuChoice;\n"))
    assert len(errs) == 1 and "FitGpuChoice" in errs[0], errs
    def with_pool(extra: str) -> dict[str, str]:
        return with_file("src/cli/cinder_device_pool.cpp", base["src/cli/cinder_device_pool.cpp"] + extra)

    errs = check_all(with_pool("ExecMode m = static_cast<ExecMode>(x);\n"))
    assert len(errs) == 1 and "static_cast<ExecMode>" in errs[0], errs
    errs = check_all(with_pool("GpuChoice g = static_cast<GpuChoice>(x);\n"))
    assert len(errs) == 1 and "static_cast<GpuChoice>" in errs[0], errs
    errs = check_all(with_pool("auto g = static_cast<FitGpuChoice>(x);\n"))
    assert len(errs) == 2 and "static_cast<GpuChoice>" in errs[1], errs
    errs = check_all(with_file("tests/test_engine_options_roundtrip.cpp", "using G = FitGpuChoice;\n"))
    assert len(errs) == 1 and "FitGpuChoice" in errs[0], errs
    errs = check_all(with_file("tests/test_engine_options_roundtrip.cpp", "GpuChoice g = static_cast<GpuChoice>(x);\n"))
    assert len(errs) == 1 and "static_cast<GpuChoice>" in errs[0], errs
    errs = check_all(
        with_file(
            "src/runtime/scheduler/scheduler.cpp",
            "uint32_t resolve_split_layer() { return 1; }\n"
            "uint32_t resolve_prefill_accel_split_layer() { return 1; }\n"
            "uint32_t resolve_hip_experts() { return 1; }\n",
        )
    )
    assert len(errs) == 3 and "resolve_split_layer" in errs[0], errs
    errs = check_all(
        with_file(
            "src/runtime/scheduler/scheduler_placement.cpp",
            "uint32_t resolve_split_layer() { return 1; }\n"
            "uint32_t resolve_prefill_accel_split_layer() { return 1; }\n"
            "uint32_t resolve_hip_experts() { return 1; }\n",
        )
    )
    assert len(errs) == 3 and "scheduler_placement.cpp" in errs[0], errs

    # 4. Mirrored router drafter sizing rejected.
    errs = check_all(with_pool("uint64_t estimate_router_dflash2_bytes() { return 0; }\n"))
    assert len(errs) == 1 and "estimate_router_dflash2_bytes" in errs[0], errs
    errs = check_all(with_pool("uint64_t estimate_router_eagle3_bytes() { return 0; }\n"))
    assert len(errs) == 1 and "estimate_router_eagle3_bytes" in errs[0], errs

    # 5. Duplicate auto-ISQ ladder rejected outside src/fit/quant_isq.cpp (allowed inside it).
    assert check_all(with_file("src/fit/quant_isq.cpp", "static constexpr IsqScheme kLadder[] = { IsqScheme::Q8_0 };\n")) == []
    assert check_all(with_pool("std::vector<IsqScheme> chosen;\n")) == []
    assert check_all(with_pool("std::vector<IsqScheme> empty{};\n")) == []
    assert check_all(with_pool("IsqScheme empty_arr[4] = {};\n")) == []
    assert check_all(
        with_pool("std::vector<IsqScheme> collect() { IsqScheme s = IsqScheme::Q8_0; return {s}; }\n")
    ) == []
    errs = check_all(with_pool("static constexpr IsqScheme kLadder[] = { IsqScheme::Q8_0 };\n"))
    assert len(errs) == 1 and "kLadder" in errs[0], errs
    errs = check_all(
        with_pool(
            "static constexpr IsqScheme\n    kSchemes[] = {\n    IsqScheme::Q8_0,\n    IsqScheme::Q4_0,\n};\n"
        )
    )
    assert len(errs) == 1 and "kSchemes" in errs[0], errs
    errs = check_all(
        with_pool(
            "constexpr std::array<IsqScheme, 3> kArr = {\n    IsqScheme::Q8_0,\n    IsqScheme::Mlx4,\n    IsqScheme::Q4_0,\n};\n"
        )
    )
    assert len(errs) == 1 and "std::array<IsqScheme" in errs[0], errs
    errs = check_all(
        with_file(
            "src/cli/cinder_device_pool.cpp",
            base["src/cli/cinder_device_pool.cpp"]
            + "void f() { for (auto s : { IsqScheme::Q8_0, IsqScheme::Q4_0 }) (void)s; }\n",
        )
    )
    assert len(errs) == 1 and "IsqScheme::Q8_0" in errs[0], errs

    # 6. Centralized bound engine option schema checks + fail-closed extraction + anti-bypass.
    errs = check_all(with_file("src/core/engine_options/option_specs.cpp", "namespace cinder { int x = 0; }\n"))
    assert len(errs) == 1 and "kEngineOptionSpecs extraction failed" in errs[0], errs
    errs = check_all(with_file("src/core/engine_options/option_specs.cpp", "constexpr EngineOptionSpec kEngineOptionSpecs[] = { { \"--model\", \n"))
    assert len(errs) == 1 and "kEngineOptionSpecs extraction failed" in errs[0], errs
    errs = check_all(base, min_cli_exposed=99)
    assert len(errs) == 1 and "expected >= 99" in errs[0], errs

    errs = check_all(with_file("src/fit/cli_options.h", "void parse() { if (arg == \"--kv-type\") {} }\n"))
    assert len(errs) == 2 and "try_parse_engine_flag()" in errs[0] and "--kv-type" in errs[1], errs
    # Whole-file substring outside try_parse_engine_flag must not satisfy delegation.
    errs = check_all(
        with_file(
            "src/fit/cli_options.h",
            "void dummy() { (void)parse_bound_engine_flag(nullptr, i, 0, nullptr, o, h, e); }\n"
            "inline int try_parse_engine_flag(int, char **, int &, EngineOptions &, EngineCliState &) { return 0; }\n",
        )
    )
    assert len(errs) == 1 and "try_parse_engine_flag()" in errs[0], errs
    # Reversed, strcmp/std::strcmp (including long reversed flag), and multiline comparisons must be caught without backtracking.
    errs = check_all(
        with_file(
            "src/fit/cli_options.h",
            base["src/fit/cli_options.h"]
            + 'bool chk(const std::string &arg, const char *c) {\n'
            '  if ("--model" == arg) return true;\n'
            '  if (std::strcmp(arg.c_str(), "--pd-min-prompt-tokens") == 0) return true;\n'
            '  if (strcmp("--draft-tokens", c) == 0) return true;\n'
            '  if (strcmp("--prefix-cache-disk-writes-gb", c) == 0) return true;\n'
            '  if (arg ==\n'
            '      "--kv-type") return true;\n'
            '  return false;\n'
            '}\n',
        )
    )
    assert len(errs) == 4 and all("ad-hoc bound option branch" in e for e in errs), errs
    # Also verify a long reversed bound flag matches quickly when present in kEngineOptionSpecs[].
    long_flag_opts = base["src/core/engine_options/option_specs.cpp"].replace(
        '"--split-layer"', '"--prefix-cache-disk-writes-gb"'
    )
    errs = check_all(
        {
            **base,
            "src/core/engine_options/option_specs.cpp": long_flag_opts,
            "src/fit/cli_options.h": base["src/fit/cli_options.h"]
            + 'bool chk_long(const char *c) { return strcmp("--prefix-cache-disk-writes-gb", c) == 0; }\n',
        }
    )
    assert len(errs) == 1 and "--prefix-cache-disk-writes-gb" in errs[0], errs
    # Prefix-polluted identifiers and string-literal-only mentions must not satisfy delegation.
    errs = check_all(
        with_file(
            "src/fit/cli_options.h",
            'inline int try_parse_engine_flag(int, char **, int &, EngineOptions &, EngineCliState &) {\n'
            '  const char *s = "parse_bound_engine_flag("; (void)s;\n'
            '  return legacy_parse_bound_engine_flag();\n'
            '}\n',
        )
    )
    assert len(errs) == 1 and "try_parse_engine_flag()" in errs[0], errs
    errs = check_all(
        with_file(
            "apps/cinder-infer/main.cpp",
            'void print_usage() { const char *s = "format_engine_options_usage()"; (void)s; legacy_format_engine_options_usage(); }\n',
        )
    )
    assert len(errs) == 1 and "print_usage()" in errs[0], errs
    errs = check_all(
        with_file(
            "src/cli/cinder_device_pool.cpp",
            'void build_child_serve_args() { int append_bound_engine_argv_disabled = 0; (void)append_bound_engine_argv_disabled; const char *s = "append_bound_engine_argv("; (void)s; }\n'
            'void parse_extra_args_via_schema() { const char *s = "parse_bound_engine_flag("; (void)s; legacy_parse_bound_engine_flag(); }\n',
        )
    )
    assert len(errs) == 2 and "build_child_serve_args()" in errs[0] and "parse_extra_args_via_schema()" in errs[1], errs
    errs = check_all(with_file("src/fit/cli_options.h", '#pragma once\n#include "scheduler.h"\nint f() { return parse_bound_engine_flag(); }\n'))
    assert any("scheduler.h" in e for e in errs), errs
    errs = check_all(with_file("apps/cinder-infer/main.cpp", "void other() { (void)format_engine_options_usage(); }\nvoid print_usage() {}\n"))
    assert len(errs) == 1 and "print_usage()" in errs[0], errs
    errs = check_all(with_file("apps/cinder-serve/serve_main.cpp", "void other() { (void)format_engine_options_usage(); }\nvoid print_usage() {}\n"))
    assert len(errs) == 1 and "print_usage()" in errs[0], errs
    errs = check_all(with_file("src/cli/cinder_device_pool.cpp", "void other() { append_bound_engine_argv(); parse_bound_engine_flag(); }\nvoid parse_extra_args_via_schema() {}\nvoid build_child_serve_args() {}\n"))
    assert len(errs) == 2 and "build_child_serve_args()" in errs[0] and "parse_extra_args_via_schema()" in errs[1], errs
    # Tightened branch thresholds (serve_main.cpp=0, main.cpp=1, other=6).
    errs = check_all(
        with_file(
            "apps/cinder-serve/serve_main.cpp",
            base["apps/cinder-serve/serve_main.cpp"] + 'void f(const std::string &a) { if (a == "--model") {} }\n',
        )
    )
    assert len(errs) == 1 and "exceeds limit (0)" in errs[0], errs
    errs = check_all(
        with_file(
            "apps/cinder-infer/main.cpp",
            base["apps/cinder-infer/main.cpp"] + 'void f(const std::string &a) { if (a == "--mode" || a == "--model") {} }\n',
        )
    )
    assert len(errs) == 1 and "exceeds limit (1)" in errs[0], errs
    errs = check_all(
        with_file(
            "src/cli/cinder_fake.cpp",
            'void p(const std::string &arg) {\n'
            '  if (arg == "--mode") {}\n'
            '  else if (arg == "--auto-policy") {}\n'
            '  else if (arg == "--context-len") {}\n'
            '  else if (arg == "--kv-type") {}\n'
            '  else if (arg == "--kv-type-k") {}\n'
            '  else if (arg == "--kv-type-v") {}\n'
            '  else if (arg == "--split-layer") {}\n'
            '}\n',
        )
    )
    assert len(errs) == 1 and "ad-hoc bound engine-flag parser chain" in errs[0] and "exceeds limit (6)" in errs[0], errs

    # Split src/cli/router/ and src/cli/device_pool/ recursive positive + negative checks.
    split_base = {k: v for k, v in base.items() if k not in ("src/cli/cinder_router.cpp", "src/cli/cinder_device_pool.cpp")}
    split_base["src/cli/router/internal/router_internal.h"] = '#pragma once\n#include "base/http_transport.h"\n'
    split_base["src/cli/router/router_http_utils.cpp"] = '#include "cli/router/internal/router_internal.h"\nvoid ok_router() {}\n'
    split_base["src/cli/device_pool/internal/device_pool_internal.h"] = "#pragma once\n"
    split_base["src/cli/device_pool/device_pool_fit.cpp"] = (
        "void parse_extra_args_via_schema() { std::string e; (void)parse_bound_engine_args_with_arity(args, opts, &st, e, false); }\n"
    )
    split_base["src/cli/device_pool/device_pool_child_args.cpp"] = (
        'std::vector<std::string> build_child_serve_args() { std::vector<std::string> a; if (x == "--context-len") {} append_bound_engine_argv_filtered(opts, def, nullptr, a); return a; }\n'
    )
    assert check_all(split_base) == []

    def with_split(rel: str, text: str) -> dict[str, str]:
        out = dict(split_base)
        out[rel] = text
        return out

    # Recursive duplicate HTTP/CORS/chunked check across src/cli/router/**/*.{h,cpp}.
    errs = check_all(with_split("src/cli/router/router_http_utils.cpp", "void verify_request_api_key() {}\n"))
    assert len(errs) == 1 and "src/cli/router/router_http_utils.cpp" in errs[0] and "verify_request_api_key" in errs[0], errs
    errs = check_all(with_split("src/cli/router/internal/router_internal.h", "class IncrementalChunkDecoder {\n};\n"))
    assert len(errs) == 1 and "src/cli/router/internal/router_internal.h" in errs[0] and "IncrementalChunkDecoder" in errs[0], errs

    # Recursive mirrored router drafter sizing check across src/cli/device_pool/**/*.{h,cpp}.
    errs = check_all(with_split("src/cli/device_pool/device_pool_drafter_inspect.cpp", "uint64_t estimate_router_dflash2_bytes() { return 0; }\n"))
    assert len(errs) == 1 and "src/cli/device_pool/device_pool_drafter_inspect.cpp" in errs[0] and "estimate_router_dflash2_bytes" in errs[0], errs
    errs = check_all(with_split("src/cli/device_pool/internal/device_pool_internal.h", "inline uint64_t estimate_router_eagle3_bytes() { return 0; }\n"))
    assert len(errs) == 1 and "src/cli/device_pool/internal/device_pool_internal.h" in errs[0] and "estimate_router_eagle3_bytes" in errs[0], errs

    # Recursive bound-option delegation + strict <= 1 threshold across src/cli/device_pool/**/*.{h,cpp}.
    errs = check_all(with_split("src/cli/device_pool/device_pool_fit.cpp", "void parse_extra_args_via_schema() {}\n"))
    assert len(errs) == 1 and "src/cli/device_pool/device_pool_fit.cpp" in errs[0] and "parse_extra_args_via_schema()" in errs[0], errs
    errs = check_all(with_split("src/cli/device_pool/device_pool_child_args.cpp", "void build_child_serve_args() {}\n"))
    assert len(errs) == 1 and "src/cli/device_pool/device_pool_child_args.cpp" in errs[0] and "build_child_serve_args()" in errs[0], errs
    errs = check_all(
        with_split(
            "src/cli/device_pool/device_pool_fit.cpp",
            split_base["src/cli/device_pool/device_pool_fit.cpp"]
            + 'void adhoc(const std::string &a) { if (a == "--mode") {} }\n',
        )
    )
    assert len(errs) == 1 and "src/cli/device_pool/device_pool_fit.cpp" in errs[0] and "exceeds limit (1)" in errs[0], errs
    errs = check_all(
        with_split(
            "src/cli/device_pool/internal/device_pool_internal.h",
            'inline void adhoc(const std::string &a) { if (a == "--mode") {} }\n',
        )
    )
    assert len(errs) == 1 and "src/cli/device_pool/internal/device_pool_internal.h" in errs[0] and "exceeds limit (1)" in errs[0], errs
    errs = check_all(
        with_split(
            "src/cli/device_pool/device_pool_extra_dup.cpp",
            "void parse_extra_args_via_schema() {}\n",
        )
    )
    assert len(errs) == 1 and "src/cli/device_pool/device_pool_extra_dup.cpp" in errs[0] and "parse_extra_args_via_schema()" in errs[0], errs

    # Split src/core/engine_options/ positive + negative checks.
    split_opt_base = dict(split_base)
    split_opt_base["src/core/engine_options/internal/engine_options_internal.h"] = (
        '#pragma once\n#include "core/engine_options.h"\n'
    )
    split_opt_base["src/core/engine_options/option_binders_placement_kv.cpp"] = (
        '#include "core/engine_options/internal/engine_options_internal.h"\n'
        'bool chk_many(const std::string &a) {\n'
        '  return a == "--model" || a == "--mode" || a == "--auto-policy" ||\n'
        '         a == "--context-len" || a == "--kv-type" || a == "--kv-type-k" ||\n'
        '         a == "--kv-type-v";\n'
        '}\n'
    )
    split_opt_base["src/core/engine_options/option_binders_runtime_media.cpp"] = (
        '#include "core/engine_options/internal/engine_options_internal.h"\n'
        "bool parse_isq_option() { return true; }\n"
    )
    split_opt_base["src/core/engine_options/option_registry_cli.cpp"] = (
        '#include "core/engine_options/internal/engine_options_internal.h"\n'
        "void reg_ok() {}\n"
    )
    split_opt_base["src/core/engine_options/option_specs.cpp"] = (
        real_rows_sample.replace(
            "{}, {}", "OptionIntBounds{}, OptionFloatBounds{}"
        )
        .replace(", kU32Pos, {},", ", kU32Pos, OptionFloatBounds{},")
        .replace(", kU32Any, {},", ", kU32Any, OptionFloatBounds{},")
        .replace(", {}, kUnitClosed,", ", OptionIntBounds{}, kUnitClosed,")
    )
    assert check_all(split_opt_base) == []

    with tempfile.TemporaryDirectory() as td:
        opt_root = pathlib.Path(td)
        _write_tree(opt_root, split_opt_base)
        extracted_split = _bound_engine_flags_from_repo(opt_root, min_cli_exposed=12)
        assert "--model" in extracted_split and len(extracted_split) == 12, extracted_split

    def with_split_opt(rel: str, text: str) -> dict[str, str]:
        out = dict(split_opt_base)
        out[rel] = text
        return out

    errs = check_all(with_split_opt("src/core/engine_options/option_specs.cpp", "namespace cinder {}\n"))
    assert len(errs) == 1 and "kEngineOptionSpecs extraction failed" in errs[0], errs
    errs = check_all(
        with_split_opt(
            "src/core/engine_options/option_binders_placement_kv.cpp",
            '#include <macrdna/metal.h>\n',
        )
    )
    assert len(errs) == 1 and "macrdna/metal.h" in errs[0], errs
    errs = check_all(
        with_split_opt(
            "src/core/engine_options/internal/engine_options_internal.h",
            '#pragma once\n#include "scheduler.h"\n',
        )
    )
    assert any("scheduler.h" in e for e in errs), errs
    errs = check_all(
        with_split_opt(
            "src/core/engine_options/option_binders_runtime_media.cpp",
            '#include "core/engine_options/internal/engine_options_internal.h"\n'
            "bool is_valid_kv_type(std::string_view) { return true; }\n",
        )
    )
    assert errs == []
    errs = check_all(with_split_opt("src/cli/cinder_bench.cpp", "bool is_valid_kv_type(std::string_view) { return true; }\n"))
    assert len(errs) == 1 and "is_valid_kv_type" in errs[0], errs
    errs = check_all(
        with_split_opt(
            "src/core/engine_options/bad_metal.mm",
            "#import <Metal/Metal.h>\n",
        )
    )
    assert any("bad_metal.mm" in e and "Metal" in e for e in errs), errs
    errs = check_all(
        with_split_opt(
            "src/core/engine_options.cpp",
            'bool stray(const std::string &a) {\n'
            '  return a == "--model" || a == "--mode" || a == "--auto-policy" ||\n'
            '         a == "--context-len" || a == "--kv-type" || a == "--kv-type-k" ||\n'
            '         a == "--kv-type-v";\n'
            '}\n',
        )
    )
    assert len(errs) == 1 and "src/core/engine_options.cpp" in errs[0] and "exceeds limit (6)" in errs[0], errs

    # Split src/base/{http_transport,log,net_socket}/ negative checks:
    # duplicates (outside and intra-module), transitive zero-GPU, and internal-header isolation.
    errs = check_all(
        with_file(
            "src/base/other.cpp",
            "bool constant_time_equals(std::string_view, std::string_view) { return false; }\n",
        )
    )
    assert len(errs) == 1 and "src/base/other.cpp" in errs[0] and "constant_time_equals" in errs[0], errs
    errs = check_all(
        with_file(
            "src/server/server.cpp",
            "bool is_loopback_origin(std::string_view) { return false; }\n",
        )
    )
    assert len(errs) == 1 and "src/server/server.cpp" in errs[0] and "is_loopback_origin" in errs[0], errs
    errs = check_all(
        with_file(
            "src/base/http_transport.cpp",
            "int read_http_request() { return 0; }\n",
        )
    )
    assert len(errs) == 1 and "src/base/http_transport.cpp" in errs[0] and "read_http_request" in errs[0], errs
    # Intra-module duplicate across two files inside src/base/http_transport/.
    errs = check_all(
        with_file(
            "src/base/http_transport/http_wire_send.cpp",
            '#include "base/http_transport.h"\n'
            "bool constant_time_equals(std::string_view, std::string_view) { return false; }\n",
        )
    )
    assert len(errs) == 1 and "constant_time_equals" in errs[0] and "http_wire_send.cpp" in errs[0], errs
    errs = check_all(
        with_file(
            "src/base/http_transport/internal/http_transport_internal.h",
            '#pragma once\n#include "base/http_transport.h"\nclass IncrementalChunkDecoder\n{\n};\n',
        )
    )
    assert len(errs) == 1 and "IncrementalChunkDecoder" in errs[0] and "http_transport_internal.h" in errs[0], errs
    errs = check_all(
        with_file(
            "src/cli/cinder_router.cpp",
            "class IncrementalChunkDecoder\n{\n};\n",
        )
    )
    assert len(errs) == 1 and "IncrementalChunkDecoder" in errs[0] and "cinder_router.cpp" in errs[0], errs

    # Transitive zero-GPU checks across http_transport, net_socket, and log.
    errs = check_all(
        with_file(
            "src/base/http_transport/http_wire_parse.cpp",
            "#include <Metal/Metal.h>\n",
        )
    )
    assert any("http_wire_parse.cpp" in e and "Metal/Metal.h" in e for e in errs), errs
    errs = check_all(
        with_file(
            "src/base/http_transport/http_security.cpp",
            "#include <macrdna/metal.h>\n",
        )
    )
    assert any("http_security.cpp" in e and "macrdna/metal.h" in e for e in errs), errs
    errs = check_all(
        with_file(
            "src/base/net_socket/net_socket_listen.cpp",
            '#include "scheduler.h"\n',
        )
    )
    assert any("net_socket_listen.cpp" in e and "scheduler.h" in e for e in errs), errs
    errs = check_all(
        with_file(
            "src/base/net_socket/internal/net_socket_internal.h",
            "#pragma once\n#include <hip/hip_runtime.h>\n",
        )
    )
    assert any("net_socket_internal.h" in e and "hip/hip_runtime.h" in e for e in errs), errs
    errs = check_all(
        with_file(
            "src/base/log/log_core.cpp",
            "#include <macrdna/metal.h>\n",
        )
    )
    assert any("log_core.cpp" in e and "macrdna/metal.h" in e for e in errs), errs
    errs = check_all(
        with_file(
            "src/base/log.h",
            '#pragma once\n#include "backend_metal.h"\n',
        )
    )
    assert any("log.h" in e and "backend_metal.h" in e for e in errs), errs

    # Positive + negative src/base/{http_transport,log,net_socket}/internal/* isolation checks.
    assert (
        check_all(
            with_file(
                "src/server/server.cpp",
                '#include "base/http_transport.h"\n#include "internal/server_impl.h"\nvoid ok() {}\n',
            )
        )
        == []
    )
    for bad_rel, inc_line in (
        ("src/base/http_transport.h", '#include "base/http_transport/internal/http_transport_internal.h"\n'),
        ("src/base/http_transport.h", '#include "http_transport/internal/http_transport_internal.h"\n'),
        ("src/base/http_transport.h", '#include "internal/http_transport_internal.h"\n'),
        ("src/base/http_transport.h", '#include "internal/other.h"\n'),
        ("src/base/log.h", '#include "internal/other.h"\n'),
        ("src/base/net_socket.h", '#include "net_socket/internal/net_socket_internal.h"\n'),
        ("src/base/log/log_core.cpp", '#include "base/http_transport/internal/http_transport_internal.h"\n'),
        ("src/base/log/log_core.cpp", '#include "../http_transport/internal/other.h"\n'),
        ("src/base/net_socket/net_socket_client.cpp", '#include "base/log/internal/log_internal.h"\n'),
        ("src/base/net_socket/net_socket_client.cpp", '#include "log_internal.h"\n'),
        ("src/base/http_transport/http_wire_parse.cpp", '#include "../net_socket/internal/net_socket_internal.h"\n'),
        ("src/server/server.cpp", '#include "base/http_transport/internal/http_transport_internal.h"\n'),
        ("src/server/server.cpp", '#include "base/log/internal/log_internal.h"\n'),
        ("src/server/server.cpp", '#include "net_socket/internal/net_socket_internal.h"\n'),
        ("src/server/server.cpp", '#include "net_socket_internal.h"\n'),
        ("apps/cinder/main.cpp", '#include "base/http_transport/internal/http_transport_internal.h"\n'),
        ("apps/cinder/main.cpp", '#include "log/internal/log_internal.h"\n'),
        ("apps/cinder/main.cpp", '#include "http_transport_internal.h"\n'),
    ):
        errs = check_all(with_file(bad_rel, inc_line))
        assert len(errs) == 1 and bad_rel in errs[0] and "forbidden cross-module include" in errs[0], (
            bad_rel,
            inc_line,
            errs,
        )

    # 7. Scope subpackage internal-header isolation positive + negative checks.
    scope_split_base = {
        **base,
        "src/scope/store/internal/scope_store_internal.h": "#pragma once\n",
        "src/scope/router/internal/scope_router_internal.h": "#pragma once\n",
        "src/scope/fit/internal/scope_fit_internal.h": "#pragma once\n",
        "src/scope/jobs/internal/scope_jobs_internal.h": "#pragma once\n",
        "src/scope/store/scope_store.cpp": '#include "scope/store/internal/scope_store_internal.h"\n',
        "src/scope/router/scope_router.cpp": '#include "scope/router/internal/scope_router_internal.h"\n',
        "src/scope/fit/scope_fit_corpus.cpp": '#include "scope/fit/internal/scope_fit_internal.h"\n',
        "src/scope/jobs/scope_jobs_api.cpp": '#include "scope/jobs/internal/scope_jobs_internal.h"\n',
        "src/scope/scope_router.h": '#pragma once\n/* #include "scope/router/internal/scope_router_internal.h" */\n',
    }
    assert check_all(scope_split_base) == []

    def with_scope_split(rel: str, text: str) -> dict[str, str]:
        out = dict(scope_split_base)
        out[rel] = text
        return out

    errs = check_all(with_scope_split("src/scope/scope_router.h", '#include "scope/router/internal/scope_router_internal.h"\n'))
    assert len(errs) == 1 and "src/scope/scope_router.h" in errs[0] and "scope/router" in errs[0], errs
    errs = check_all(with_scope_split("src/scope/scope_server.cpp", base["src/scope/scope_server.cpp"] + '#include "scope/store/internal/scope_store_internal.h"\n'))
    assert len(errs) == 1 and "src/scope/scope_server.cpp" in errs[0] and "scope/store" in errs[0], errs
    errs = check_all(with_scope_split("src/scope/router/scope_router.cpp", '#include "scope/store/internal/scope_store_internal.h"\n'))
    assert len(errs) == 1 and "src/scope/router/scope_router.cpp" in errs[0] and "scope/store" in errs[0], errs
    errs = check_all(with_scope_split("src/scope/fit/scope_fit_corpus.cpp", '#include "scope/router/internal/scope_router_internal.h"\n'))
    assert len(errs) == 1 and "src/scope/fit/scope_fit_corpus.cpp" in errs[0] and "scope/router" in errs[0], errs
    errs = check_all(with_scope_split("src/scope/jobs/scope_jobs_api.cpp", '#include "scope/fit/internal/scope_fit_internal.h"\n'))
    assert len(errs) == 1 and "src/scope/jobs/scope_jobs_api.cpp" in errs[0] and "scope/fit" in errs[0], errs
    errs = check_all(with_scope_split("src/server/server.cpp", '#include "scope/jobs/internal/scope_jobs_internal.h"\n'))
    assert len(errs) == 1 and "src/server/server.cpp" in errs[0] and "scope/jobs" in errs[0], errs
    errs = check_all(with_scope_split("apps/cinder-serve/serve_main.cpp", base["apps/cinder-serve/serve_main.cpp"] + '#include "scope_router_internal.h"\n'))
    assert len(errs) == 1 and "apps/cinder-serve/serve_main.cpp" in errs[0] and "scope_router_internal.h" in errs[0], errs
    errs = check_all(with_scope_split("src/scope/scope_server.h", '#pragma once\n#include "internal/scope_fit_internal.h"\n'))
    assert len(errs) == 1 and "src/scope/scope_server.h" in errs[0] and "scope_fit_internal.h" in errs[0], errs


if SELF_TEST:
    run_self_tests()

errs = run_repo_checks(REPO_ROOT)
if errs:
    print("FAIL: ADR 0005 serving-seam violation(s) detected:", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)

mode = " (+ self-test)" if SELF_TEST else ""
print(f"[PASS] check-serving-seams{mode}: all ADR 0005 serving & option schema invariants verified")
PYEOF
