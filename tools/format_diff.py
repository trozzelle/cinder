#!/usr/bin/env python3
"""Rename-aware clang-format wrapper for changed lines (`git diff -U0 -M`)."""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import pathlib
import posixpath
import re
import subprocess
import sys

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _norm_pathspec(spec: str) -> str:
    norm = posixpath.normpath(spec.strip())
    return "" if norm == "." else norm.lstrip("/")


def matches_pathspecs(rel_path: str, pathspecs: list[str]) -> bool:
    """Filter repo-relative paths against git-style prefixes, globs, and exclude specs."""
    if not pathspecs:
        return True
    rel = _norm_pathspec(rel_path)
    includes: list[str] = []
    excludes: list[str] = []
    for raw in pathspecs:
        spec = raw.strip()
        if not spec:
            continue
        if spec.startswith(":(exclude)"):
            excludes.append(_norm_pathspec(spec[len(":(exclude)") :]))
        elif spec.startswith((":!", ":^")):
            excludes.append(_norm_pathspec(spec[2:]))
        else:
            includes.append(_norm_pathspec(spec))

    def _matches(pat: str) -> bool:
        if not pat:
            return True
        if any(ch in pat for ch in "*?["):
            return fnmatch.fnmatchcase(rel, pat)
        return rel == pat or rel.startswith(pat + "/")

    if any(_matches(ex) for ex in excludes):
        return False
    if includes and not any(_matches(inc) for inc in includes):
        return False
    return True


def parse_changed_ranges(
    diff_text: str, extensions: frozenset[str]
) -> dict[str, list[tuple[int, int]]]:
    """Return {repo_rel_path: [(start_line, end_line), ...]} for added/modified lines."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    cur_file: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                cur_file = None
                continue
            if target.startswith("b/"):
                target = target[2:]
            ext = pathlib.PurePosixPath(target).suffix.lstrip(".").lower()
            cur_file = target if ext in extensions else None
            continue
        if cur_file is None:
            continue
        m = HUNK_RE.match(line)
        if not m:
            continue
        start = int(m.group(1))
        count = 1 if m.group(2) is None else int(m.group(2))
        if count <= 0:
            continue
        ranges.setdefault(cur_file, []).append((start, start + count - 1))
    return ranges


def format_file_ranges(
    repo_root: pathlib.Path,
    rel_path: str,
    line_ranges: list[tuple[int, int]],
    clang_format: str,
) -> tuple[str, str]:
    """Return (original_text, formatted_text) for `rel_path` formatting only `line_ranges`."""
    full_path = repo_root / rel_path
    original = full_path.read_text(encoding="utf-8")
    cmd = [clang_format, f"--assume-filename={rel_path}"]
    for start, end in line_ranges:
        cmd.append(f"--lines={start}:{end}")
    res = subprocess.run(
        cmd,
        input=original,
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"clang-format failed on {rel_path} (exit {res.returncode}): {res.stderr.strip()}"
        )
    return original, res.stdout


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Format or check changed C/C++/ObjC++ lines with Git rename detection (-M)."
    )
    ap.add_argument("--base", required=True, help="Git base commit/ref to diff against")
    ap.add_argument("--clang-format", default="clang-format")
    ap.add_argument("--extensions", default="c,h,cpp,hpp,cc,mm,m")
    ap.add_argument(
        "--check", action="store_true", help="Report mismatches without editing"
    )
    ap.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
    )
    ap.add_argument("pathspecs", nargs="*")
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    exts = frozenset(
        e.strip().lstrip(".").lower() for e in args.extensions.split(",") if e.strip()
    )

    # Run git diff -M over the full tree so renames out of removed directories
    # (e.g. engine/ -> src/) are still paired before pathspec filtering.
    diff_cmd = [
        "git",
        "-c",
        "core.quotepath=false",
        "diff",
        "-U0",
        "--no-color",
        "-M",
        args.base,
    ]
    diff_res = subprocess.run(
        diff_cmd, cwd=repo_root, capture_output=True, text=True, check=False
    )
    if diff_res.returncode != 0:
        print(diff_res.stderr, file=sys.stderr)
        return diff_res.returncode

    file_ranges = {
        path: ranges
        for path, ranges in parse_changed_ranges(diff_res.stdout, exts).items()
        if matches_pathspecs(path, args.pathspecs)
    }
    mismatches = 0
    changed_files: list[str] = []

    for rel_path in sorted(file_ranges):
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        original, formatted = format_file_ranges(
            repo_root, rel_path, file_ranges[rel_path], args.clang_format
        )
        if formatted == original:
            continue
        if args.check:
            mismatches += 1
            diff = difflib.unified_diff(
                original.splitlines(keepends=True),
                formatted.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
            sys.stdout.write(f"diff --git a/{rel_path} b/{rel_path}\n")
            sys.stdout.writelines(diff)
        else:
            full_path.write_text(formatted, encoding="utf-8")
            changed_files.append(rel_path)

    if args.check:
        if mismatches:
            print(
                f"error: C/C++ formatting mismatch in {mismatches} file(s); run 'make format' to fix",
                file=sys.stderr,
            )
            return 1
        return 0

    if changed_files:
        print("formatted files:")
        for rel in changed_files:
            print(f"    {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
