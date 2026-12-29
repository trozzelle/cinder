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

SOURCE_ROOTS = ("engine", "src", "kernels", "apps", "tests")
TRACKED_EXTS = frozenset(
    {".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm", ".metal", ".hip", ".cuh"}
)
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

# Acyclic subsystem DAG under src/ (Phase 1+ target layers).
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
    "cli": frozenset({"base", "core", "quant", "formats", "text", "fit", "backend"}),
}

ZERO_GPU_SUBSYSTEMS = frozenset(
    {"base", "core", "quant", "formats", "text", "fit", "cli"}
)
FORBIDDEN_GPU_INCLUDE_PREFIXES = (
    "Metal/",
    "Foundation/",
    "macrdna/",
    "hip/",
    "cuda",
    "objc/",
    "backend/metal/",
    "backend/hip/",
)

INCLUDE_RE = re.compile(
    r'^\s*#\s*(?:include|import)\s*([<"])([^>"]+)[>"]', re.MULTILINE
)
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+)")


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


def check_loc_ratchet(
    repo_root: pathlib.Path, errors: list[str], warnings: list[str]
) -> None:
    budget_path = repo_root / "tools" / "loc_budget.json"
    if not budget_path.is_file():
        errors.append("missing tools/loc_budget.json (run with --generate-budget)")
        return
    data = json.loads(budget_path.read_text(encoding="utf-8"))
    cap = int(data.get("max_new_file_loc", MAX_NEW_FILE_LOC))
    budget: dict[str, int] = {str(k): int(v) for k, v in data.get("files", {}).items()}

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


def check_src_dag_and_zero_gpu(repo_root: pathlib.Path, errors: list[str]) -> None:
    src_root = repo_root / "src"
    if not src_root.is_dir():
        return
    for p in sorted(src_root.rglob("*")):
        if not p.is_file() or p.suffix not in TRACKED_EXTS:
            continue
        rel = p.relative_to(src_root)
        if len(rel.parts) < 2:
            continue
        subsys = rel.parts[0]
        if subsys not in ALLOWED_LAYER_DEPS:
            continue
        allowed = ALLOWED_LAYER_DEPS[subsys]
        text = p.read_text(encoding="utf-8", errors="ignore")
        rel_repo = p.relative_to(repo_root).as_posix()

        for kind, inc in INCLUDE_RE.findall(text):
            if subsys in ZERO_GPU_SUBSYSTEMS:
                for pref in FORBIDDEN_GPU_INCLUDE_PREFIXES:
                    if inc.startswith(pref):
                        errors.append(
                            f"{rel_repo}: zero-GPU violation includes {inc!r}"
                        )
            if kind != '"':
                continue
            parts = pathlib.PurePosixPath(inc).parts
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
                if target_subsys not in allowed:
                    errors.append(
                        f"{rel_repo}: layer violation ({subsys} cannot include {target_subsys} via {inc!r})"
                    )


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
        content = md.read_text(encoding="utf-8", errors="ignore")
        for target in MD_LINK_RE.findall(content):
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                errors.append(
                    f"{md.relative_to(repo_root).as_posix()}: broken link {target!r}"
                )


def run_checks(
    repo_root: pathlib.Path, *, strict_budget: bool = False
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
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
        help="Run tests/test_check_architecture.py first",
    )
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    if args.generate_budget:
        out = repo_root / "tools" / "loc_budget.json"
        out.write_text(
            json.dumps(generate_budget(repo_root), indent=2) + "\n", encoding="utf-8"
        )
        print(f"Wrote {out}")
        return 0

    if args.self_test:
        test_file = repo_root / "tests" / "test_check_architecture.py"
        res = subprocess.run(
            [sys.executable, "-m", "unittest", str(test_file)], check=False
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
