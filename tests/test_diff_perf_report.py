#!/usr/bin/env python3
"""Offline unit tests for scripts/diff-perf-report.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIFF_SCRIPT = REPO_ROOT / "scripts" / "diff-perf-report.py"


def make_run(
    mode: str,
    model: str,
    prefill_tok_s: float,
    decode_tok_s: float,
    d2h_ms: float,
    layers_ms: float = 100.0,
) -> dict:
    return {
        "schema_version": 1,
        "run": {"mode": mode, "model": model},
        "throughput": {
            "prefill_ms": 100.0,
            "decode_ms": 100.0,
            "ttft_ms": 105.0,
            "prefill_tok_s": prefill_tok_s,
            "decode_tok_s": decode_tok_s,
            "decode_step_p50_ms": 10.0,
            "decode_step_p95_ms": 12.0,
            "decode_step_p99_ms": 15.0,
        },
        "stages_prefill": {"layers_ms": layers_ms, "embed_ms": 1.0},
        "stages_decode": {"layers_ms": layers_ms, "d2h_logits_ms": d2h_ms},
    }


def run_diff(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(DIFF_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_single_run_improvement_and_stage_driver() -> None:
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "before.json"
        a = Path(td) / "after.json"
        out = Path(td) / "diff.json"
        b.write_text(json.dumps(make_run("single-hip", "m1", 500.0, 40.0, 20.0)), encoding="utf-8")
        a.write_text(json.dumps(make_run("single-hip", "m1", 600.0, 50.0, 2.0)), encoding="utf-8")

        res = run_diff(str(b), str(a), "--json-out", str(out))
        assert res.returncode == 0, res.stderr
        assert "+20.0%" in res.stdout
        assert "+25.0%" in res.stdout
        assert "dec.d2h_logits_ms" in res.stdout

        parsed = json.loads(out.read_text(encoding="utf-8"))
        assert parsed["cases"][0]["top_stage_deltas"][0]["stage"] == "dec.d2h_logits_ms"


def test_suite_matching_and_regression_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "before.json"
        a = Path(td) / "after.json"
        b_suite = {
            "schema_version": 1,
            "suite": "test",
            "cases": [
                {"name": "dense_metal_b1", **make_run("single-metal", "d", 1000.0, 100.0, 5.0)},
                {"name": "only_before", **make_run("single-metal", "d", 1000.0, 100.0, 5.0)},
            ],
        }
        a_suite = {
            "schema_version": 1,
            "suite": "test",
            "cases": [
                {"name": "dense_metal_b1", **make_run("single-metal", "d", 1000.0, 90.0, 8.0)},
                {"name": "only_after", **make_run("single-metal", "d", 1000.0, 100.0, 5.0)},
            ],
        }
        b.write_text(json.dumps(b_suite), encoding="utf-8")
        a.write_text(json.dumps(a_suite), encoding="utf-8")

        res_fail = run_diff(str(b), str(a), "--fail-regression-pct", "5.0")
        assert res_fail.returncode == 1
        assert "REGRESSIONS DETECTED" in res_fail.stdout
        assert "only_before" in res_fail.stdout
        assert "only_after" in res_fail.stdout

        res_ok = run_diff(str(b), str(a), "--fail-regression-pct", "15.0")
        assert res_ok.returncode == 0


def test_invalid_schema_rejected() -> None:
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "before.json"
        a = Path(td) / "after.json"
        b.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
        a.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
        res = run_diff(str(b), str(a))
        assert res.returncode == 2
        assert "unsupported schema_version" in res.stderr


def test_disjoint_suites_fail_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "before.json"
        a = Path(td) / "after.json"
        b.write_text(json.dumps({"schema_version": 1, "suite": "s", "cases": [{"name": "c1", **make_run("single-metal", "d", 100.0, 10.0, 1.0)}]}), encoding="utf-8")
        a.write_text(json.dumps({"schema_version": 1, "suite": "s", "cases": [{"name": "c2", **make_run("single-metal", "d", 100.0, 10.0, 1.0)}]}), encoding="utf-8")
        res = run_diff(str(b), str(a), "--fail-regression-pct", "5.0")
        assert res.returncode == 1
        assert "no matching cases" in res.stdout


def test_duplicate_case_names_rejected() -> None:
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "before.json"
        a = Path(td) / "after.json"
        case = {"name": "dup", **make_run("single-metal", "d", 100.0, 10.0, 1.0)}
        b.write_text(json.dumps({"schema_version": 1, "suite": "s", "cases": [case, case]}), encoding="utf-8")
        a.write_text(json.dumps({"schema_version": 1, "suite": "s", "cases": [case]}), encoding="utf-8")
        res = run_diff(str(b), str(a))
        assert res.returncode == 2
        assert "duplicate case name" in res.stderr


def test_bench_cinder_models_dry_run_and_manifest() -> None:
    bench_script = REPO_ROOT / "scripts" / "bench-cinder-models.py"
    res = subprocess.run(
        [
            sys.executable,
            str(bench_script),
            "--model",
            "/tmp/fake.gguf",
            "--mode",
            "single-metal,layer-split",
            "--prompt-len",
            "128,2048",
            "--batch",
            "1,4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    dry_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[DRY-RUN]")]
    assert len(dry_lines) == 8, f"expected 8 planned runs, got {len(dry_lines)}"

    with tempfile.TemporaryDirectory() as td:
        m = Path(td) / "manifest.json"
        m.write_text(
            json.dumps([{"name": "Qwen/Qwen3-8B", "model": "/tmp/a.gguf", "modes": ["prefill-decode"], "batches": [1, 4]}]),
            encoding="utf-8",
        )
        res_m = subprocess.run(
            [sys.executable, str(bench_script), "--manifest", str(m), "--prompt-len", "128", "--trace-dir", "/tmp/traces", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_m.returncode == 0, res_m.stderr
        m_lines = [ln for ln in res_m.stdout.splitlines() if ln.startswith("[DRY-RUN]")]
        # prefill-decode skips batch > 1 cleanly and sanitizes '/' in trace/profile filenames
        assert len(m_lines) == 1
        assert "/tmp/traces/Qwen_Qwen3-8B_prefill-decode_p128_b1.trace.json" in m_lines[0]

def main() -> int:
    test_single_run_improvement_and_stage_driver()
    test_suite_matching_and_regression_gate()
    test_invalid_schema_rejected()
    test_disjoint_suites_fail_gate()
    test_duplicate_case_names_rejected()
    test_bench_cinder_models_dry_run_and_manifest()
    print("[PASS] test_diff_perf_report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
