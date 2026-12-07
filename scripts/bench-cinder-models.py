#!/usr/bin/env python3
"""Run repeatable real-checkpoint benchmarks via cinder-infer --profile-json.

Accepts either a JSON manifest (--manifest models.json) or ad-hoc --model flags,
runs warmup + measured iterations, selects the median decode_tok_s run per case,
and emits a canonical schema_version 1 suite JSON compatible with
scripts/diff-perf-report.py.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "case"


def synthesize_prompt(target_tokens: int) -> str:
    """Deterministic neutral prompt approximating target_tokens (~1 word/token)."""
    words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    ]
    n = max(1, target_tokens)
    return " ".join(words[i % len(words)] for i in range(n))


def load_specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.manifest is not None:
        raw = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("manifest JSON must be an array of model entries")
        specs: list[dict[str, Any]] = []
        for idx, entry in enumerate(raw):
            if not isinstance(entry, dict) or not entry.get("model"):
                raise ValueError(f"manifest[{idx}] must be an object with a 'model' field")
            specs.append(entry)
        return specs

    if not args.model:
        raise ValueError("either --manifest or --model is required")
    return [
        {
            "name": Path(args.model).name,
            "model": args.model,
            "modes": [m for m in args.mode.split(",") if m],
            "prompt_lens": [int(x) for x in args.prompt_len.split(",") if x],
            "batches": [int(x) for x in args.batch.split(",") if x],
            "extra_args": list(args.extra_arg or []),
        }
    ]


def build_command(
    cinder_infer: str,
    model: str,
    mode: str,
    prompt_len: int,
    gen_tokens: int,
    batch_size: int,
    prefill_chunk: int,
    kv_type: str,
    profile_ops: bool,
    profile_json_path: str,
    trace_path: str | None,
    extra_args: list[str],
) -> list[str]:
    ctx_len = max(2048, prompt_len + gen_tokens + 256)
    cmd = [
        cinder_infer,
        "--model", model,
        "--mode", mode,
        "--raw",
        "--prompt", synthesize_prompt(prompt_len),
        "--max-tokens", str(gen_tokens),
        "--context-len", str(ctx_len),
        "--prefill-chunk", str(prefill_chunk),
        "--kv-type", kv_type,
        "--temp", "0",
        "--bench-batch", str(batch_size),
        "--profile-json", profile_json_path,
    ]
    if profile_ops:
        cmd.append("--profile-ops")
    if trace_path:
        cmd.extend(["--trace", trace_path])
    cmd.extend(extra_args)
    return cmd


def expand_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    specs = load_specs(args)
    default_modes = [m for m in args.mode.split(",") if m]
    default_prompts = [int(x) for x in args.prompt_len.split(",") if x]
    default_batches = [int(x) for x in args.batch.split(",") if x]

    planned: list[dict[str, Any]] = []
    for sp in specs:
        label = str(sp.get("name") or Path(sp["model"]).name)
        modes = sp.get("modes") or default_modes
        prompts = sp.get("prompt_lens") or default_prompts
        batches = sp.get("batches") or default_batches
        extra = [str(x) for x in (sp.get("extra_args") or [])]
        for mode in modes:
            for plen in prompts:
                for batch in batches:
                    if mode in ("prefill-decode", "speculative") and int(batch) > 1:
                        continue
                    cname = f"{label}_{mode}_p{plen}_b{batch}"
                    planned.append(
                        {
                            "name": cname,
                            "model": str(sp["model"]),
                            "mode": str(mode),
                            "prompt_len": int(plen),
                            "batch": int(batch),
                            "extra_args": extra,
                        }
                    )
    return planned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible real-checkpoint Cinder benchmarks and emit schema_version 1 JSON."
    )
    parser.add_argument("--manifest", type=Path, default=None, help="JSON array of benchmark model entries")
    parser.add_argument("--model", type=str, default=None, help="Single checkpoint path (GGUF or safetensors dir)")
    parser.add_argument("--mode", type=str, default="single-metal", help="Comma-separated modes")
    parser.add_argument("--prompt-len", type=str, default="128,2048", help="Comma-separated prompt lengths")
    parser.add_argument("--gen", type=int, default=64, help="Generated tokens per request (default: 64)")
    parser.add_argument("--batch", type=str, default="1", help="Comma-separated batch sizes")
    parser.add_argument("--prefill-chunk", type=int, default=128, help="Prefill chunk size (default: 128)")
    parser.add_argument("--kv-type", type=str, default="f16", help="KV cache format (f16|q8_0|q4_0)")
    parser.add_argument("--profile-ops", action="store_true", help="Enable --profile-ops breakdown")
    parser.add_argument("--trace-dir", type=Path, default=None, help="Directory to store per-case Perfetto traces")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per case (default: 1)")
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per case (default: 3)")
    parser.add_argument("--cinder-infer", type=str, default="./build/cinder-infer", help="Path to cinder-infer")
    parser.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to cinder-infer")
    parser.add_argument("--out", type=Path, default=None, help="Output suite JSON path")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    args = parser.parse_args(argv)

    try:
        planned = expand_plan(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        for item in planned:
            fname = safe_filename(item["name"])
            cmd = build_command(
                args.cinder_infer,
                item["model"],
                item["mode"],
                item["prompt_len"],
                args.gen,
                item["batch"],
                args.prefill_chunk,
                args.kv_type,
                args.profile_ops,
                f"/tmp/{fname}.profile.json",
                str(args.trace_dir / f"{fname}.trace.json") if args.trace_dir else None,
                item["extra_args"],
            )
            display = []
            skip_prompt = False
            for tok in cmd:
                if skip_prompt:
                    display.append(f"<prompt:{item['prompt_len']}w>")
                    skip_prompt = False
                else:
                    display.append(tok)
                    if tok == "--prompt":
                        skip_prompt = True
            print(f"[DRY-RUN] {item['name']}: {' '.join(display)}")
        return 0

    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)

    cases_out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cinder_model_bench_") as td:
        td_path = Path(td)
        for item in planned:
            fname = safe_filename(item["name"])
            for w in range(max(0, args.warmup)):
                wjson = td_path / f"{fname}_warmup_{w}.json"
                cmd = build_command(
                    args.cinder_infer,
                    item["model"],
                    item["mode"],
                    item["prompt_len"],
                    min(8, args.gen),
                    item["batch"],
                    args.prefill_chunk,
                    args.kv_type,
                    False,
                    str(wjson),
                    None,
                    item["extra_args"],
                )
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                if res.returncode != 0:
                    print(f"[FAIL] {item['name']} warmup failed:\n{res.stderr}", file=sys.stderr)
                    return res.returncode

            measured: list[tuple[dict[str, Any], Path | None]] = []
            for r in range(max(1, args.runs)):
                rjson = td_path / f"{fname}_run_{r}.json"
                tpath = (td_path / f"{fname}_run_{r}.trace.json") if args.trace_dir is not None else None
                cmd = build_command(
                    args.cinder_infer,
                    item["model"],
                    item["mode"],
                    item["prompt_len"],
                    args.gen,
                    item["batch"],
                    args.prefill_chunk,
                    args.kv_type,
                    args.profile_ops,
                    str(rjson),
                    str(tpath) if tpath is not None else None,
                    item["extra_args"],
                )
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                if res.returncode != 0:
                    print(f"[FAIL] {item['name']} run {r} failed:\n{res.stderr}", file=sys.stderr)
                    return res.returncode
                measured.append((json.loads(rjson.read_text(encoding="utf-8")), tpath))

            measured.sort(key=lambda pair: float((pair[0].get("throughput") or {}).get("decode_tok_s", 0.0)))
            best, best_trace = measured[len(measured) // 2]
            best["name"] = item["name"]
            if args.trace_dir is not None and best_trace is not None and best_trace.exists():
                shutil.copyfile(best_trace, args.trace_dir / f"{fname}.trace.json")
            tp = best.get("throughput") or {}
            print(
                f"[BENCH] {item['name']:<42} prefill={tp.get('prefill_tok_s', 0.0):8.1f} tok/s  "
                f"decode={tp.get('decode_tok_s', 0.0):7.2f} tok/s  "
                f"ttft={tp.get('ttft_ms', 0.0):7.1f} ms  "
                f"p50={tp.get('decode_step_p50_ms', 0.0):6.2f} ms"
            )
            cases_out.append(best)
    suite = {"schema_version": 1, "suite": "cinder-models", "cases": cases_out}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
