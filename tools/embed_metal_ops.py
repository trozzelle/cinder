#!/usr/bin/env python3
"""Expand local #include directives in metal_ops.metal into a C byte-array header."""

from __future__ import annotations

import argparse
import os
import pathlib
import re

INC_RE = re.compile(r'^[ \t]*#include[ \t]+"([^"]+)"[ \t]*$', re.MULTILINE)


def expand_file(
    path: pathlib.Path,
    root: pathlib.Path,
    seen: frozenset[pathlib.Path] = frozenset(),
) -> str:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise RuntimeError(f"include escapes kernels dir: {path}")
    if resolved in seen:
        raise RuntimeError(f"cyclic include: {resolved}")

    def _replace(match: re.Match[str]) -> str:
        rel = match.group(1)
        if not rel or rel.startswith("/"):
            raise RuntimeError(f"absolute include forbidden: {rel}")
        candidate = resolved.parent / rel
        if not candidate.exists():
            candidate = root / rel
        return expand_file(candidate, root, seen | {resolved})

    return INC_RE.sub(_replace, resolved.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate embedded Metal shader byte array header."
    )
    ap.add_argument("--root", type=pathlib.Path, required=True)
    ap.add_argument("--entry", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    args = ap.parse_args()

    root = args.root.resolve()
    src = expand_file(args.entry, root).encode("utf-8") + b"\0"
    rows = [",".join(str(b) for b in src[i : i + 24]) for i in range(0, len(src), 24)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f"{args.output.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(
            "static const unsigned char kEmbeddedMetalOpsSource[] = {\n"
            + ",\n".join(rows)
            + "\n};\n",
            encoding="utf-8",
        )
        os.replace(tmp, args.output)
    finally:
        if tmp.exists():
            tmp.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
