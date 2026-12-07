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
    b4_lines = [ln for ln in dry_lines if "_b4:" in ln]
    b1_lines = [ln for ln in dry_lines if "_b1:" in ln]
    assert len(b4_lines) == 4 and all("--bench-batch-cold" in ln for ln in b4_lines)
    assert len(b1_lines) == 4 and all("--bench-batch-cold" not in ln for ln in b1_lines)

    res_shared = subprocess.run(
        [
            sys.executable, str(bench_script),
            "--model", "/tmp/fake.gguf", "--mode", "single-metal",
            "--prompt-len", "128", "--batch", "4", "--shared-prefix", "--dry-run",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_shared.returncode == 0, res_shared.stderr
    assert "--bench-batch-cold" not in res_shared.stdout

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


def test_bench_cinder_models_validation_errors() -> None:
    bench_script = REPO_ROOT / "scripts" / "bench-cinder-models.py"

    def run_bench(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(bench_script), *extra, "--dry-run"],
            capture_output=True, text=True, check=False,
        )

    # Empty filtered plan (prefill-decode only supports batch 1)
    r_empty = run_bench("--model", "/tmp/a.gguf", "--mode", "prefill-decode", "--batch", "4")
    assert r_empty.returncode == 2
    assert "no benchmark cases planned" in r_empty.stderr

    # Duplicate CSV entries
    r_dup_csv = run_bench("--model", "/tmp/a.gguf", "--mode", "single-metal,single-metal", "--prompt-len", "128")
    assert r_dup_csv.returncode == 2
    assert "duplicate benchmark case name" in r_dup_csv.stderr

    # Non-positive numeric CLI options
    for bad_args in (
        ("--model", "/tmp/a.gguf", "--prompt-len", "0"),
        ("--model", "/tmp/a.gguf", "--batch", "0"),
        ("--model", "/tmp/a.gguf", "--gen", "0"),
        ("--model", "/tmp/a.gguf", "--prefill-chunk", "0"),
        ("--model", "/tmp/a.gguf", "--runs", "0"),
        ("--model", "/tmp/a.gguf", "--warmup", "-1"),
    ):
        r_bad = run_bench(*bad_args)
        assert r_bad.returncode == 2, f"expected rc=2 for {bad_args}, got {r_bad.returncode}"
        assert "Error:" in r_bad.stderr

    # Missing manifest file exits cleanly with rc=2 (no traceback)
    r_missing = run_bench("--manifest", "/tmp/definitely_nonexistent_cinder_manifest_999.json")
    assert r_missing.returncode == 2
    assert "Traceback" not in r_missing.stderr

    with tempfile.TemporaryDirectory() as td:
        # Duplicate default basenames across two manifest entries
        m_dup = Path(td) / "dup.json"
        m_dup.write_text(json.dumps([{"model": "/a/model.gguf"}, {"model": "/b/model.gguf"}]), encoding="utf-8")
        r_mdup = run_bench("--manifest", str(m_dup), "--prompt-len", "128")
        assert r_mdup.returncode == 2
        assert "duplicate benchmark case name" in r_mdup.stderr

        # Colliding sanitized trace filenames
        m_col = Path(td) / "col.json"
        m_col.write_text(
            json.dumps([{"name": "org/m", "model": "/a.gguf"}, {"name": "org:m", "model": "/b.gguf"}]),
            encoding="utf-8",
        )
        r_mcol = run_bench("--manifest", str(m_col), "--prompt-len", "128")
        assert r_mcol.returncode == 2
        assert "collide on sanitized filename" in r_mcol.stderr

        # Bad manifest field types (string instead of list, null, bool, non-positive)
        for idx, bad_payload in enumerate([
            [{"model": "/a.gguf", "modes": "single-metal"}],
            [{"model": "/a.gguf", "prompt_lens": [None]}],
            [{"model": "/a.gguf", "prompt_lens": [0]}],
            [{"model": "/a.gguf", "batches": [True]}],
            [{"model": "/a.gguf", "extra_args": "--raw"}],
        ]):
            mp = Path(td) / f"bad_{idx}.json"
            mp.write_text(json.dumps(bad_payload), encoding="utf-8")
            r_badm = run_bench("--manifest", str(mp))
            assert r_badm.returncode == 2, f"expected rc=2 for bad manifest {idx}, got {r_badm.returncode}: {r_badm.stderr}"
            assert "Traceback" not in r_badm.stderr


def main() -> int:
    test_single_run_improvement_and_stage_driver()
    test_suite_matching_and_regression_gate()
    test_invalid_schema_rejected()
    test_disjoint_suites_fail_gate()
    test_duplicate_case_names_rejected()
    test_bench_cinder_models_dry_run_and_manifest()
    test_bench_cinder_models_validation_errors()
    print("[PASS] test_diff_perf_report")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
