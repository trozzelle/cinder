#!/usr/bin/env python3
"""Compare two Cinder schema_version 1 performance profile JSON reports.

Supports both single-run JSON reports (`cinder-infer --profile-json`) and
multi-case suite reports (`bench_engine_e2e --out`, `bench-cinder-models.py`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_cases(path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"failed to parse '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"'{path}': top-level JSON must be an object")
    if raw.get("schema_version") != 1:
        raise ValueError(
            f"'{path}': unsupported schema_version {raw.get('schema_version')!r} (expected 1)"
        )

    if "cases" in raw:
        cases_list = raw["cases"]
        if not isinstance(cases_list, list):
            raise ValueError(f"'{path}': 'cases' must be an array")
        out: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(cases_list):
            if not isinstance(item, dict):
                raise ValueError(f"'{path}': cases[{idx}] must be an object")
            name = str(item.get("name") or f"case_{idx}")
            if name in out:
                raise ValueError(f"'{path}': duplicate case name {name!r}")
            out[name] = item
        return out, True

    run = raw.get("run") or {}
    default_name = f"{run.get('mode', 'unknown')}:{run.get('model', path.stem)}"
    return {default_name: raw}, False

def pct_delta(before: float, after: float) -> float | None:
    if before == 0.0:
        return None
    return ((after - before) / before) * 100.0


def fmt_pct(delta: float | None) -> str:
    if delta is None:
        return "   n/a"
    return f"{delta:+6.1f}%"


def top_stage_deltas(
    before_case: dict[str, Any], after_case: dict[str, Any], limit: int = 3
) -> list[dict[str, Any]]:
    deltas: list[dict[str, Any]] = []
    for section, prefix in (
        ("stages_decode", "dec."),
        ("stages_prefill", "pre."),
        ("op_buckets_decode", "op.dec."),
        ("op_buckets_prefill", "op.pre."),
    ):
        b_map = before_case.get(section) or {}
        a_map = after_case.get(section) or {}
        for key in sorted(set(b_map.keys()) | set(a_map.keys())):
            bv = float(b_map.get(key, 0.0) or 0.0)
            av = float(a_map.get(key, 0.0) or 0.0)
            diff = av - bv
            if abs(diff) > 1e-6:
                deltas.append(
                    {
                        "stage": prefix + key,
                        "before_ms": bv,
                        "after_ms": av,
                        "delta_ms": diff,
                        "delta_pct": pct_delta(bv, av),
                    }
                )
    deltas.sort(key=lambda d: abs(d["delta_ms"]), reverse=True)
    return deltas[:limit]


def compare_reports(
    before_path: Path,
    after_path: Path,
    fail_regression_pct: float | None = None,
) -> tuple[dict[str, Any], list[str], int]:
    before_cases, b_is_suite = load_cases(before_path)
    after_cases, a_is_suite = load_cases(after_path)

    if not b_is_suite and not a_is_suite and len(before_cases) == 1 and len(after_cases) == 1:
        b_key = next(iter(before_cases))
        a_key = next(iter(after_cases))
        matched_names = [(b_key, a_key, a_key)]
        unmatched_before: list[str] = []
        unmatched_after: list[str] = []
    else:
        common = sorted(set(before_cases.keys()) & set(after_cases.keys()))
        matched_names = [(k, k, k) for k in common]
        unmatched_before = sorted(set(before_cases.keys()) - set(after_cases.keys()))
        unmatched_after = sorted(set(after_cases.keys()) - set(before_cases.keys()))

    lines: list[str] = []
    header = (
        f"{'Case':<34} {'Prefill tok/s':>14} {'Δ%':>7} "
        f"{'Decode tok/s':>13} {'Δ%':>7} {'TTFT ms':>9} {'p50 ms':>8} {'p95 ms':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    regressions: list[str] = []
    diff_cases: list[dict[str, Any]] = []

    for b_key, a_key, label in matched_names:
        bc = before_cases[b_key]
        ac = after_cases[a_key]
        btp = bc.get("throughput") or {}
        atp = ac.get("throughput") or {}

        b_pre = float(btp.get("prefill_tok_s", 0.0) or 0.0)
        a_pre = float(atp.get("prefill_tok_s", 0.0) or 0.0)
        b_dec = float(btp.get("decode_tok_s", 0.0) or 0.0)
        a_dec = float(atp.get("decode_tok_s", 0.0) or 0.0)
        b_ttft = float(btp.get("ttft_ms", 0.0) or 0.0)
        a_ttft = float(atp.get("ttft_ms", 0.0) or 0.0)
        b_p50 = float(btp.get("decode_step_p50_ms", 0.0) or 0.0)
        a_p50 = float(atp.get("decode_step_p50_ms", 0.0) or 0.0)
        b_p95 = float(btp.get("decode_step_p95_ms", 0.0) or 0.0)
        a_p95 = float(atp.get("decode_step_p95_ms", 0.0) or 0.0)

        d_pre = pct_delta(b_pre, a_pre)
        d_dec = pct_delta(b_dec, a_dec)
        d_ttft = pct_delta(b_ttft, a_ttft)
        d_p50 = pct_delta(b_p50, a_p50)
        d_p95 = pct_delta(b_p95, a_p95)
        drivers = top_stage_deltas(bc, ac)

        short_label = label if len(label) <= 34 else (label[:31] + "...")
        lines.append(
            f"{short_label:<34} {a_pre:14.2f} {fmt_pct(d_pre):>7} "
            f"{a_dec:13.2f} {fmt_pct(d_dec):>7} {a_ttft:9.2f} {a_p50:8.2f} {a_p95:8.2f}"
        )
        if drivers:
            drv_str = ", ".join(
                f"{d['stage']} {d['delta_ms']:+.2f}ms ({fmt_pct(d['delta_pct']).strip()})"
                for d in drivers
            )
            lines.append(f"  top stage deltas: {drv_str}")

        if fail_regression_pct is not None:
            if d_pre is not None and d_pre < -fail_regression_pct:
                regressions.append(f"{label}: prefill_tok_s {d_pre:+.2f}% (< -{fail_regression_pct:.2f}%)")
            if d_dec is not None and d_dec < -fail_regression_pct:
                regressions.append(f"{label}: decode_tok_s {d_dec:+.2f}% (< -{fail_regression_pct:.2f}%)")

        diff_cases.append(
            {
                "name": label,
                "prefill_tok_s": {"before": b_pre, "after": a_pre, "delta_pct": d_pre},
                "decode_tok_s": {"before": b_dec, "after": a_dec, "delta_pct": d_dec},
                "ttft_ms": {"before": b_ttft, "after": a_ttft, "delta_pct": d_ttft},
                "decode_step_p50_ms": {"before": b_p50, "after": a_p50, "delta_pct": d_p50},
                "decode_step_p95_ms": {"before": b_p95, "after": a_p95, "delta_pct": d_p95},
                "top_stage_deltas": drivers,
            }
        )

    if not matched_names:
        regressions.append("no matching cases between before and after reports")
    if unmatched_before:
        lines.append(f"Warning: cases only in before: {', '.join(unmatched_before)}")
    if unmatched_after:
        lines.append(f"Warning: cases only in after: {', '.join(unmatched_after)}")
    if regressions:
        lines.append("REGRESSIONS DETECTED:")
        for r in regressions:
            lines.append(f"  - {r}")

    report = {
        "schema_version": 1,
        "before": str(before_path),
        "after": str(after_path),
        "cases": diff_cases,
        "unmatched_before": unmatched_before,
        "unmatched_after": unmatched_after,
        "regressions": regressions,
    }
    exit_code = 1 if regressions else 0
    return report, lines, exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two Cinder schema_version 1 performance profile JSON files."
    )
    parser.add_argument("before", type=Path, help="Baseline JSON file")
    parser.add_argument("after", type=Path, help="Candidate JSON file")
    parser.add_argument(
        "--fail-regression-pct",
        type=float,
        default=None,
        help="Exit with code 1 if prefill or decode tok/s regresses by more than this percentage",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON diff output",
    )
    args = parser.parse_args(argv)

    try:
        report, lines, rc = compare_reports(args.before, args.after, args.fail_regression_pct)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    for line in lines:
        print(line)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
