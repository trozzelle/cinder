#!/usr/bin/env python3
"""Mechanical enforcement of ADR 0006 (project structure, DAG, and LOC ratchet)."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

MAX_NEW_FILE_LOC = 800
MAX_ROOT_AGENTS_BYTES = 16384

SOURCE_ROOTS = ("include", "src", "kernels", "apps", "tests")
TRACKED_EXTS = frozenset(
    {".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm", ".metal", ".hip", ".cu", ".cuh"}
)
OBJC_EXTS = frozenset({".m", ".mm"})
SKIP_DIRS = frozenset(
    {
        ".git",
        "build",
        "target",
        "__pycache__",
        "node_modules",
        ".worktrees",
        ".superpowers",
    }
)

# Acyclic subsystem DAG under src/ (ADR 0006).
# Each subsystem lists the set of sibling subsystems it is permitted to include.
ALLOWED_LAYER_DEPS: dict[str, frozenset[str]] = {
    "base": frozenset(),
    "core": frozenset({"base"}),
    "quant": frozenset({"base", "core"}),
    "formats": frozenset({"base", "core", "quant"}),
    "text": frozenset({"base", "core", "formats"}),
    "fit": frozenset({"base", "core", "quant", "formats", "text"}),
    "backend": frozenset({"base", "core", "quant", "formats", "text", "fit"}),
    "modalities": frozenset(
        {"base", "core", "quant", "formats", "text", "fit", "backend"}
    ),
    "runtime": frozenset(
        {"base", "core", "quant", "formats", "text", "fit", "backend", "modalities"}
    ),
    "scope": frozenset(
        {"base", "core", "quant", "formats", "text", "fit", "backend", "runtime"}
    ),
    "server": frozenset(
        {
            "base",
            "core",
            "quant",
            "formats",
            "text",
            "fit",
            "backend",
            "modalities",
            "runtime",
            "scope",
        }
    ),
    "cli": frozenset({"base", "core", "quant", "formats", "text", "fit"}),
}

BACKEND_FAMILIES = frozenset({"common", "cpu", "metal", "hip", "cuda"})
MODALITY_FAMILIES = frozenset({"vision", "audio", "stt", "tts", "inkling2"})
SCOPE_SUBPKGS = frozenset({"store", "router", "fit", "jobs"})

ZERO_GPU_SUBSYSTEMS = frozenset(
    {"base", "core", "quant", "formats", "text", "fit", "cli"}
)
ZERO_GPU_SCOPE_STORE_DEPS = frozenset(
    {"base", "core", "quant", "formats", "text", "fit"}
)
SCOPE_STORE_CONSUMERS = frozenset({"cli", "runtime"})
FORBIDDEN_GPU_INCLUDE_PREFIXES = (
    "Metal/",
    "Foundation/",
    "macrdna/",
    "hip/",
    "cuda",
    "objc/",
    "backend/metal/",
    "backend/hip/",
    "backend/cuda/",
)

RAW_STR_START_RE = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')
INCLUDE_RE = re.compile(
    r'^[ \t]*#[ \t]*(?:include|import)[ \t]*([<"])([^>"]+)[>"]', re.MULTILINE
)
AT_IMPORT_RE = re.compile(
    r"^[ \t]*@import[ \t]+([A-Za-z_][A-Za-z0-9_.]*)", re.MULTILINE
)
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+)")


def _is_char_literal_start(src: str, i: int) -> bool:
    """Distinguish C/C++ char literals ('a', u'a', u8'a') from C++14 digit separators (1'000)."""
    if i == 0:
        return True
    prev = src[i - 1]
    if not (prev.isalnum() or prev == "_"):
        return True
    if prev in ("u", "U", "L") and (
        i < 2 or not (src[i - 2].isalnum() or src[i - 2] == "_")
    ):
        return True
    if (
        i >= 2
        and src[i - 2 : i] == "u8"
        and (i < 3 or not (src[i - 3].isalnum() or src[i - 3] == "_"))
    ):
        return True
    return False


def strip_comments_and_raw_strings(src: str) -> str:
    """Strip C/C++ // comments, /* ... */ block comments, and raw string literals,
    while preserving normal double- and single-quoted literals verbatim."""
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
                    end_marker = ")" + rm.group(1) + '"'
                    end_pos = src.find(end_marker, rm.end())
                    chunk = (
                        src[i:] if end_pos == -1 else src[i : end_pos + len(end_marker)]
                    )
                    out.append("\n" * chunk.count("\n"))
                    i = n if end_pos == -1 else end_pos + len(end_marker)
                    continue
        if ch == '"' or (ch == "'" and _is_char_literal_start(src, i)):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append(src[i : i + 2])
                    i += 2
                    continue
                out.append(c)
                i += 1
                if c == quote or c == "\n":
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i + 2)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            chunk = src[i:] if end == -1 else src[i : end + 2]
            out.append("\n" * chunk.count("\n") if "\n" in chunk else " ")
            i = n if end == -1 else end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def iter_tracked_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for root_name in SOURCE_ROOTS:
        root = repo_root / root_name
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(repo_root).parts):
                continue
            if p.is_file() and p.suffix in TRACKED_EXTS:
                found.append(p)
    return found


def count_loc(path: pathlib.Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def generate_budget(repo_root: pathlib.Path) -> dict[str, object]:
    files: dict[str, int] = {}
    for p in iter_tracked_files(repo_root):
        loc = count_loc(p)
        if loc > MAX_NEW_FILE_LOC:
            files[p.relative_to(repo_root).as_posix()] = loc
    return {"max_new_file_loc": MAX_NEW_FILE_LOC, "files": dict(sorted(files.items()))}


def _load_budget(
    budget_path: pathlib.Path, errors: list[str]
) -> tuple[int, dict[str, int]] | None:
    if not budget_path.is_file():
        errors.append("missing tools/loc_budget.json (run with --generate-budget)")
        return None
    try:
        data = json.loads(budget_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"invalid tools/loc_budget.json: {exc}")
        return None
    if not isinstance(data, dict):
        errors.append("invalid tools/loc_budget.json: root must be a JSON object")
        return None

    raw_cap = data.get("max_new_file_loc")
    if (
        isinstance(raw_cap, bool)
        or not isinstance(raw_cap, int)
        or raw_cap != MAX_NEW_FILE_LOC
    ):
        errors.append(
            f"invalid tools/loc_budget.json: max_new_file_loc must equal {MAX_NEW_FILE_LOC} (got {raw_cap!r})"
        )
        return None

    raw_files = data.get("files")
    if not isinstance(raw_files, dict):
        errors.append("invalid tools/loc_budget.json: 'files' must be a JSON object")
        return None

    budget: dict[str, int] = {}
    for k, v in raw_files.items():
        if (
            not isinstance(k, str)
            or isinstance(v, bool)
            or not isinstance(v, int)
            or v <= 0
        ):
            errors.append(
                f"invalid tools/loc_budget.json entry {k!r}: {v!r} (expected positive int)"
            )
            continue
        budget[k] = v
    return raw_cap, budget


def check_loc_ratchet(
    repo_root: pathlib.Path, errors: list[str], warnings: list[str]
) -> None:
    loaded = _load_budget(repo_root / "tools" / "loc_budget.json", errors)
    if loaded is None:
        return
    cap, budget = loaded

    seen: set[str] = set()
    for p in iter_tracked_files(repo_root):
        rel = p.relative_to(repo_root).as_posix()
        seen.add(rel)
        loc = count_loc(p)
        if rel in budget:
            limit = budget[rel]
            if loc > limit:
                errors.append(
                    f"{rel}: {loc} LOC exceeds loc_budget.json ceiling {limit}"
                )
            elif loc <= cap:
                warnings.append(
                    f"{rel}: now {loc} LOC (<= {cap}); remove from tools/loc_budget.json"
                )
            elif limit - loc >= 50:
                warnings.append(
                    f"{rel}: shrank to {loc} LOC (budget {limit}); tighten tools/loc_budget.json"
                )
        elif loc > cap:
            errors.append(
                f"{rel}: {loc} LOC exceeds max new-file ceiling {cap} (split module)"
            )

    for rel in sorted(budget):
        if rel not in seen:
            warnings.append(
                f"{rel}: listed in tools/loc_budget.json but no longer exists; prune entry"
            )


def _check_two_level_include(
    rel_repo: str,
    src_rel: pathlib.PurePosixPath,
    inc: str,
    inc_parts: tuple[str, ...],
    errors: list[str],
) -> None:
    subsys = src_rel.parts[0]
    if (
        subsys == "scope"
        and len(inc_parts) >= 3
        and inc_parts[1] in SCOPE_SUBPKGS
        and "internal" in inc_parts
    ):
        tgt_subpkg = inc_parts[1]
        if not (len(src_rel.parts) >= 3 and src_rel.parts[1] == tgt_subpkg):
            errors.append(f"{rel_repo}: includes private internal header {inc!r}")
    if len(src_rel.parts) < 3 or len(inc_parts) < 2:
        return
    src_subpkg = src_rel.parts[1]
    tgt_subpkg = inc_parts[1]
    if (
        subsys == "backend"
        and src_subpkg in BACKEND_FAMILIES
        and tgt_subpkg in BACKEND_FAMILIES
    ):
        if src_subpkg != tgt_subpkg:
            if "internal" in inc_parts:
                errors.append(f"{rel_repo}: includes private internal header {inc!r}")
            if src_subpkg == "common":
                errors.append(
                    f"{rel_repo}: layer violation (backend/common cannot include backend/{tgt_subpkg} via {inc!r})"
                )
            elif tgt_subpkg != "common":
                errors.append(
                    f"{rel_repo}: layer violation (backend/{src_subpkg} cannot include backend/{tgt_subpkg} via {inc!r})"
                )
    elif (
        subsys == "modalities"
        and src_subpkg in MODALITY_FAMILIES
        and tgt_subpkg in MODALITY_FAMILIES
    ):
        if src_subpkg != tgt_subpkg and "internal" in inc_parts:
            errors.append(f"{rel_repo}: includes private internal header {inc!r}")
    elif subsys == "scope" and src_subpkg == "store":
        if len(inc_parts) < 3 or inc_parts[1] != "store":
            errors.append(
                f"{rel_repo}: layer violation (scope/store cannot include non-store scope via {inc!r})"
            )


def check_src_dag_and_zero_gpu(repo_root: pathlib.Path, errors: list[str]) -> None:
    src_root = repo_root / "src"
    if not src_root.is_dir():
        return
    for p in sorted(src_root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.relative_to(repo_root).parts):
            continue
        if not p.is_file() or p.suffix not in TRACKED_EXTS:
            continue
        rel = p.relative_to(src_root)
        rel_repo = p.relative_to(repo_root).as_posix()
        if len(rel.parts) < 2:
            errors.append(
                f"{rel_repo}: stray source file directly under src/ (assign to a layer)"
            )
            continue
        subsys = rel.parts[0]
        if subsys not in ALLOWED_LAYER_DEPS:
            errors.append(
                f"{rel_repo}: undeclared src/{subsys}/ subsystem (not in ADR 0006 DAG)"
            )
            continue
        if subsys in ("backend", "modalities"):
            valid_families = (
                BACKEND_FAMILIES if subsys == "backend" else MODALITY_FAMILIES
            )
            if len(rel.parts) < 3:
                errors.append(
                    f"{rel_repo}: stray source file directly under src/{subsys}/ (assign to a subpackage)"
                )
                continue
            if rel.parts[1] not in valid_families:
                errors.append(
                    f"{rel_repo}: undeclared src/{subsys}/{rel.parts[1]}/ subpackage (not in ADR 0006)"
                )
                continue

        is_scope_store = (
            subsys == "scope" and len(rel.parts) >= 3 and rel.parts[1] == "store"
        )
        is_zero_gpu = (subsys in ZERO_GPU_SUBSYSTEMS) or is_scope_store
        if is_zero_gpu and p.suffix in OBJC_EXTS:
            layer_label = "scope/store" if is_scope_store else subsys
            errors.append(
                f"{rel_repo}: zero-GPU violation (Objective-C/C++ file in src/{layer_label}/)"
            )

        allowed = (
            ZERO_GPU_SCOPE_STORE_DEPS if is_scope_store else ALLOWED_LAYER_DEPS[subsys]
        )
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
        cleaned = strip_comments_and_raw_strings(raw_text)

        if is_zero_gpu:
            for mod in AT_IMPORT_RE.findall(cleaned):
                errors.append(f"{rel_repo}: zero-GPU violation uses @import {mod}")

        src_posix = pathlib.PurePosixPath(rel.as_posix())
        for _kind, inc in INCLUDE_RE.findall(cleaned):
            norm_inc = inc.strip()
            parts = pathlib.PurePosixPath(norm_inc).parts
            if ".." in parts or norm_inc.startswith("./") or norm_inc == ".":
                errors.append(
                    f"{rel_repo}: relative include {inc!r} forbidden under src/ (use src/-qualified path)"
                )
                continue

            if is_zero_gpu:
                for pref in FORBIDDEN_GPU_INCLUDE_PREFIXES:
                    if norm_inc.startswith(pref):
                        errors.append(
                            f"{rel_repo}: zero-GPU violation includes {inc!r}"
                        )

            if not parts:
                continue
            target_subsys = parts[0]
            if target_subsys not in ALLOWED_LAYER_DEPS:
                continue
            if target_subsys != subsys:
                if "internal" in parts:
                    errors.append(
                        f"{rel_repo}: includes private internal header {inc!r}"
                    )
                target_is_scope_store = (
                    target_subsys == "scope" and len(parts) >= 3 and parts[1] == "store"
                )
                if target_is_scope_store and subsys in SCOPE_STORE_CONSUMERS:
                    continue
                if target_subsys not in allowed:
                    layer_label = "scope/store" if is_scope_store else subsys
                    errors.append(
                        f"{rel_repo}: layer violation ({layer_label} cannot include {target_subsys} via {inc!r})"
                    )
            else:
                _check_two_level_include(rel_repo, src_posix, inc, parts, errors)


def check_agent_docs(repo_root: pathlib.Path, errors: list[str]) -> None:
    agents = repo_root / "AGENTS.md"
    if not agents.is_file():
        errors.append("missing root AGENTS.md")
    else:
        size = agents.stat().st_size
        if size > MAX_ROOT_AGENTS_BYTES:
            errors.append(
                f"AGENTS.md is {size} bytes (exceeds {MAX_ROOT_AGENTS_BYTES} byte budget)"
            )

    claude = repo_root / "CLAUDE.md"
    if not claude.is_file():
        errors.append("missing root CLAUDE.md (expected @AGENTS.md)")
    else:
        lines = [
            ln.strip()
            for ln in claude.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if "@AGENTS.md" not in lines:
            errors.append("CLAUDE.md must contain '@AGENTS.md'")

    md_files: list[pathlib.Path] = []
    if agents.is_file():
        md_files.append(agents)
    adr_dir = repo_root / "docs" / "adr"
    if adr_dir.is_dir():
        md_files.extend(sorted(adr_dir.glob("*.md")))

    for md in md_files:
        raw = md.read_text(encoding="utf-8", errors="ignore")
        cleaned = INLINE_CODE_RE.sub("", FENCED_CODE_RE.sub("", raw))
        for target in MD_LINK_RE.findall(cleaned):
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            if target.startswith("/"):
                resolved = (repo_root / target.lstrip("/")).resolve()
            else:
                resolved = (md.parent / target).resolve()
            if not resolved.is_relative_to(repo_root):
                errors.append(
                    f"{md.relative_to(repo_root).as_posix()}: link escapes repo root {target!r}"
                )
            elif not resolved.exists():
                errors.append(
                    f"{md.relative_to(repo_root).as_posix()}: broken link {target!r}"
                )


def check_no_legacy_engine_dir(repo_root: pathlib.Path, errors: list[str]) -> None:
    if (repo_root / "engine").exists():
        errors.append(
            "legacy top-level engine/ directory must not be re-introduced (ADR 0006)"
        )


def run_checks(
    repo_root: pathlib.Path, *, strict_budget: bool = False
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    check_no_legacy_engine_dir(repo_root, errors)
    check_loc_ratchet(repo_root, errors, warnings)
    check_src_dag_and_zero_gpu(repo_root, errors)
    check_agent_docs(repo_root, errors)
    if strict_budget and warnings:
        errors.extend(warnings)
    return errors, warnings


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Enforce ADR 0006 architecture invariants."
    )
    ap.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
    )
    ap.add_argument(
        "--generate-budget",
        action="store_true",
        help="Write baseline tools/loc_budget.json",
    )
    ap.add_argument(
        "--check-budget-tight",
        action="store_true",
        help="Fail if stale/loose budget entries exist",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run tests/unit/tools/test_check_architecture.py first",
    )
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    if args.generate_budget:
        out = repo_root / "tools" / "loc_budget.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(generate_budget(repo_root), indent=2) + "\n", encoding="utf-8"
        )
        print(f"Wrote {out}")
        return 0

    if args.self_test:
        test_file = (
            repo_root / "tests" / "unit" / "tools" / "test_check_architecture.py"
        )
        if not test_file.is_file():
            print(f"error: missing self-test file {test_file}", file=sys.stderr)
            return 1
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "tests/unit/tools/test_check_architecture.py",
            ],
            cwd=repo_root,
            check=False,
        )
        if res.returncode != 0:
            return res.returncode

    errors, warnings = run_checks(repo_root, strict_budget=args.check_budget_tight)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if errors:
        return 1
    print("check-architecture: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
