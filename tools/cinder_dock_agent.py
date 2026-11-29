#!/usr/bin/env python3
"""Zero-dependency macOS + Cinder R9700 + loom-serve telemetry agent for Negent Dockr.

Pushes host metrics (CPU, RAM, disk, TB5/PCIe), live Cinder GPU telemetry
(VRAM %, GPU temp, power, clocks, load via cinder-stat), and live loom-serve
inference metrics (model, status, live tok/s via /v1/status + /metrics) to a
Negent Console v1 dock over HTTP.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOST = "http://negent-dockr.local"
DEFAULT_SOCKET = "/tmp/cinderd.sock"
DEFAULT_LOOM_URL = "http://127.0.0.1:18080"


def _run(cmd: list[str], timeout: float = 4.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.stdout if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_vm_stat(vm_text: str, total_mem_bytes: int) -> float:
    m_ps = re.search(r"page size of (\d+) bytes", vm_text)
    page_size = int(m_ps.group(1)) if m_ps else 16384
    counts: dict[str, int] = {}
    for line in vm_text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        m = re.search(r"(\d+)", v)
        if m:
            counts[k.strip()] = int(m.group(1))
    used_pages = (
        counts.get("Pages active", 0)
        + counts.get("Pages wired down", 0)
        + counts.get("Pages occupied by compressor", 0)
    )
    if total_mem_bytes <= 0:
        return 0.0
    pct = (used_pages * page_size / total_mem_bytes) * 100.0
    return round(max(0.0, min(100.0, pct)), 1)


def parse_cpu_top(top_text: str) -> float:
    m = re.search(r"CPU usage:\s+([0-9.]+)%\s+user,\s+([0-9.]+)%\s+sys", top_text)
    if not m:
        return 0.0
    return round(min(100.0, float(m.group(1)) + float(m.group(2))), 1)


def parse_df_volume(df_text: str, vol_path: str | None = None) -> tuple[str, float]:
    for line in df_text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 6:
            continue
        mount = " ".join(parts[5:])
        if vol_path and mount != vol_path:
            continue
        if not vol_path and not mount.startswith("/Volumes/"):
            continue
        try:
            avail_kb = int(parts[3])
        except ValueError:
            continue
        name = Path(mount).name
        return name, round(avail_kb / (1024 * 1024), 1)
    return "", 0.0


def parse_iostat_mbs(iostat_text: str) -> float:
    lines = [ln.strip() for ln in iostat_text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return 0.0
    vals = lines[-1].split()
    total = 0.0
    for i in range(2, len(vals), 3):
        try:
            total += float(vals[i])
        except ValueError:
            pass
    return round(total, 1)


def parse_tb_and_pcie(tb_text: str, pci_text: str) -> dict[str, Any]:
    tb_speed = ""
    for marker in ("TBT5 eGPU", "NEGENT", "JH-9001", "80 Gb/s"):
        if marker in tb_text:
            idx = tb_text.find(marker)
            window = tb_text[max(0, idx - 400) : idx + 400]
            m = re.search(r"Speed:\s*([0-9]+(?:\.[0-9]+)?\s*Gb/s)", window)
            tb_speed = m.group(1) if m else "TB5"
            break

    pcie_dev = ""
    if "0x7551" in pci_text or "7551" in pci_text:
        pcie_dev = "Radeon R9700"
    elif "Thunderbolt@" in pci_text:
        m = re.search(r"^\s{4}([^\n:]+):\s*\n(?:[^\n]*\n){1,10}\s*Slot:\s*Thunderbolt@", pci_text, re.MULTILINE)
        if m:
            pcie_dev = m.group(1).strip()

    out: dict[str, Any] = {}
    if tb_speed:
        out["host.tb_speed"] = tb_speed
    if pcie_dev:
        out["host.pcie_dev"] = pcie_dev
    return out


def shorten_model_name(model_id: str, max_len: int = 24) -> str:
    """Shorten 'org/Model-Name' so it fits cleanly inside the 326px TFT badge."""
    name = model_id.strip()
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    if len(name) > max_len:
        name = name[: max_len - 1] + "~"
    return name


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition lines into summed metric values by name."""
    totals: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_key = parts[0]
        name = metric_key.split("{", 1)[0]
        try:
            val = float(parts[1])
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


def parse_cinder_stat_json(raw_json: str) -> dict[str, Any]:
    """Extract Negent Console metrics from `cinder-stat --json` output."""
    if not raw_json.strip():
        return {}
    try:
        data = json.loads(raw_json)
    except ValueError:
        return {}
    if not data.get("ok"):
        return {}

    out: dict[str, Any] = {}
    if data.get("vram_pct") is not None:
        out["inf.vram_pct"] = round(float(data["vram_pct"]), 1)
    if data.get("gpu_temp_c") is not None:
        out["inf.gpu_temp_c"] = round(float(data["gpu_temp_c"]), 1)
    if data.get("gpu_power_w") is not None:
        out["gpu.power_w"] = int(data["gpu_power_w"])
    if data.get("gpu_load_pct") is not None:
        out["gpu.load_pct"] = int(data["gpu_load_pct"])
    if data.get("gfx_sclk_mhz") is not None:
        out["gpu.sclk_mhz"] = int(data["gfx_sclk_mhz"])
    if data.get("gfx_mclk_mhz") is not None:
        out["gpu.mclk_mhz"] = int(data["gfx_mclk_mhz"])
    if data.get("vram_used_bytes") is not None:
        out["gpu.vram_used_gb"] = round(float(data["vram_used_bytes"]) / (1024**3), 2)
    if data.get("vram_total_bytes") is not None:
        out["gpu.vram_total_gb"] = round(float(data["vram_total_bytes"]) / (1024**3), 2)
    if data.get("active_clients") is not None:
        out["gpu.clients"] = int(data["active_clients"])
    if data.get("product_name"):
        out["gpu.name"] = str(data["product_name"])
    return out


class LoomMetricsTracker:
    """Tracks loom-serve /v1/status + /metrics across polls to compute live tok/s."""

    def __init__(self, tok_hold_s: float = 4.0):
        self.tok_hold_s = tok_hold_s
        self._prev_ts: float | None = None
        self._prev_out_tokens: float | None = None
        self._prev_req_dur_sum: float | None = None
        self._last_nonzero_tok_s: float = 0.0
        self._last_nonzero_ts: float = 0.0

    def update(self, status_obj: dict[str, Any] | None, prom_text: str | None, now: float) -> dict[str, Any]:
        if status_obj is None and prom_text is None:
            return {}

        out: dict[str, Any] = {}
        model_id = ""
        registration = ""
        phase = ""
        active_reqs = 0
        queued_reqs = 0

        if isinstance(status_obj, dict):
            models = status_obj.get("data") or []
            if models:
                m0 = models[0]
                model_id = str(m0.get("id") or "")
                loom = m0.get("loom") or {}
                registration = str(loom.get("registration") or "")
                st = loom.get("status") or {}
                phase = str(st.get("phase") or "")
                active_reqs = int(st.get("active_requests") or 0)
                queued_reqs = int(st.get("queued_requests") or 0)

        prom = parse_prometheus_metrics(prom_text or "")
        out_tokens = prom.get("loom_serve_server_output_tokens_total")
        if out_tokens is None:
            out_tokens = prom.get("loom_serve_model_output_tokens_total")
        req_dur_sum = prom.get("loom_serve_server_request_duration_seconds_sum")
        if req_dur_sum is None:
            req_dur_sum = prom.get("loom_serve_model_request_duration_seconds_sum")
        if active_reqs == 0 and prom.get("loom_serve_model_active_requests"):
            active_reqs = int(prom["loom_serve_model_active_requests"])

        tok_s = 0.0
        if out_tokens is not None:
            if self._prev_ts is not None and self._prev_out_tokens is not None:
                dt = max(0.05, now - self._prev_ts)
                d_tok = out_tokens - self._prev_out_tokens
                d_dur = 0.0
                if req_dur_sum is not None and self._prev_req_dur_sum is not None:
                    d_dur = max(0.0, req_dur_sum - self._prev_req_dur_sum)
                if d_tok > 0:
                    # For fast sub-interval completions, prefer server request duration if shorter than dt.
                    denom = d_dur if (active_reqs == 0 and 0.01 < d_dur < dt) else dt
                    tok_s = round(d_tok / denom, 1)
                    self._last_nonzero_tok_s = tok_s
                    self._last_nonzero_ts = now
                elif active_reqs > 0 and self._last_nonzero_tok_s > 0:
                    tok_s = self._last_nonzero_tok_s
                elif self._last_nonzero_tok_s > 0 and (now - self._last_nonzero_ts) <= self.tok_hold_s:
                    tok_s = self._last_nonzero_tok_s
                else:
                    self._last_nonzero_tok_s = 0.0
            self._prev_ts = now
            self._prev_out_tokens = out_tokens
            self._prev_req_dur_sum = req_dur_sum

        if model_id:
            out["inf.model"] = shorten_model_name(model_id)

        if active_reqs > 0 or tok_s > 0.0:
            out["inf.status"] = "ACTIVE"
        elif registration == "failed" or phase == "failed":
            out["inf.status"] = "ERROR"
        elif registration and registration != "ready":
            out["inf.status"] = "LOADING"
        elif model_id:
            out["inf.status"] = "IDLE"
        else:
            out["inf.status"] = "READY"

        out["inf.tok_s"] = tok_s
        out["inf.active_reqs"] = active_reqs
        out["inf.queued_reqs"] = queued_reqs
        return out


def _resolve_host_bounded(hostname: str, port: int, timeout: float = 1.5) -> str:
    """Resolve hostname with a strict wall-clock cap (macOS mDNS ignores socket timeouts)."""
    try:
        socket.inet_aton(hostname)
        return hostname
    except OSError:
        pass
    result: dict[str, Any] = {}

    def _worker() -> None:
        try:
            infos = socket.getaddrinfo(hostname, port, socket.AF_INET, socket.SOCK_STREAM)
            if infos:
                result["ip"] = infos[0][4][0]
        except OSError as exc:
            result["err"] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout)
    if "ip" in result:
        return str(result["ip"])
    if "err" in result:
        raise result["err"]
    raise TimeoutError(f"DNS resolution timed out for {hostname}")


class DockPoster:
    """HTTP poster to Negent Console with automatic primary -> fallback failover."""

    def __init__(self, primary: str, fallback: str = "", token: str = "", timeout: float = 2.0):
        self.primary = primary.rstrip("/")
        self.fallback = fallback.rstrip("/") if fallback else ""
        self.token = token
        self.timeout = timeout
        self._active_url = self.primary
        self._last_primary_retry = 0.0

    def _post_url(self, base_url: str, body: dict[str, Any]) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        resolved_ip = _resolve_host_bounded(host, port, timeout=min(1.5, self.timeout))
        netloc = f"{resolved_ip}:{port}" if parsed.port else resolved_ip
        target_url = urllib.parse.urlunparse((parsed.scheme or "http", netloc, "/api/v1/metrics", "", "", ""))

        headers = {"Content-Type": "application/json"}
        if host:
            headers["Host"] = host
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            target_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def push(self, metrics: dict[str, Any], ttl_s: int = 10) -> tuple[dict[str, Any], str]:
        body = {"ttl_s": ttl_s, "metrics": metrics}
        now = time.monotonic()
        # Periodically retry primary (e.g. mDNS hostname) when running on fallback IP.
        candidates = [self._active_url]
        if self._active_url != self.primary and (now - self._last_primary_retry) >= 60.0:
            candidates = [self.primary, self._active_url]
            self._last_primary_retry = now
        elif self.fallback and self.fallback not in candidates:
            candidates.append(self.fallback)

        last_err: Exception | None = None
        for url in candidates:
            try:
                res = self._post_url(url, body)
                if url != self._active_url and url != self.primary:
                    self._last_primary_retry = now
                self._active_url = url
                return res, url
            except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, ValueError) as exc:
                last_err = exc
        raise last_err if last_err is not None else RuntimeError("No dock hosts configured")


def _http_get_text(url: str, timeout: float = 1.5) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError):
        return None


class CinderDockCollector:
    def __init__(
        self,
        cinder_stat_bin: str | None = None,
        cinder_socket: str = DEFAULT_SOCKET,
        loom_url: str | None = DEFAULT_LOOM_URL,
        volume: str | None = None,
        topology_refresh_s: float = 15.0,
        tok_hold_s: float = 4.0,
    ):
        self.cinder_stat_bin = cinder_stat_bin
        self.cinder_socket = cinder_socket
        self.loom_url = loom_url.rstrip("/") if loom_url else None
        self.volume = volume
        self.topology_refresh_s = topology_refresh_s
        self._last_topo = 0.0
        self._topo_cache: dict[str, Any] = {}
        self._loom = LoomMetricsTracker(tok_hold_s=tok_hold_s)
        raw_mem = _run(["sysctl", "-n", "hw.memsize"]).strip()
        self.total_mem_bytes = int(raw_mem) if raw_mem.isdigit() else 0

    def sample(self) -> dict[str, Any]:
        now = time.monotonic()
        if now - self._last_topo >= self.topology_refresh_s:
            tb_txt = _run(["system_profiler", "SPThunderboltDataType"], timeout=6.0)
            pci_txt = _run(["system_profiler", "SPPCIDataType"], timeout=6.0)
            self._topo_cache = parse_tb_and_pcie(tb_txt, pci_txt)
            self._last_topo = now

        metrics: dict[str, Any] = dict(self._topo_cache)
        metrics["host.mem_pct"] = parse_vm_stat(_run(["vm_stat"]), self.total_mem_bytes)
        metrics["host.cpu_pct"] = parse_cpu_top(_run(["top", "-l", "1", "-n", "0", "-s", "0"], timeout=5.0))
        metrics["host.disk_io_mbs"] = parse_iostat_mbs(_run(["iostat", "-d", "-c", "2", "-w", "1"], timeout=4.0))

        vol_name, free_gb = parse_df_volume(_run(["df", "-k"]), self.volume)
        if vol_name:
            metrics["host.disk_name"] = vol_name
            metrics["host.disk_free_gb"] = free_gb

        if self.cinder_stat_bin and os.path.exists(self.cinder_stat_bin):
            raw = _run([self.cinder_stat_bin, "--socket", self.cinder_socket, "--json"], timeout=3.0)
            cinder_m = parse_cinder_stat_json(raw)
            metrics.update(cinder_m)
            if cinder_m and "host.pcie_dev" not in metrics:
                metrics["host.pcie_dev"] = "Radeon R9700"

        if self.loom_url:
            st_raw = _http_get_text(self.loom_url + "/v1/status", timeout=1.5)
            prom_raw = _http_get_text(self.loom_url + "/metrics", timeout=1.5)
            st_obj = None
            if st_raw:
                try:
                    st_obj = json.loads(st_raw)
                except ValueError:
                    st_obj = None
            loom_m = self._loom.update(st_obj, prom_raw, now)
            metrics.update(loom_m)

        return metrics


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="macOS + Cinder R9700 + loom-serve telemetry agent for Negent Dockr.")
    p.add_argument("--host", default=os.environ.get("NEGENT_HOST", DEFAULT_HOST))
    p.add_argument("--fallback-host", default=os.environ.get("NEGENT_FALLBACK_HOST", ""))
    p.add_argument("--token", default=os.environ.get("NEGENT_TOKEN", ""))
    p.add_argument("--socket", default=os.environ.get("CINDER_SOCKET", DEFAULT_SOCKET))
    p.add_argument("--cinder-stat", default=str(ROOT / "build" / "cinder-stat"))
    p.add_argument("--loom-url", default=os.environ.get("CINDER_LOOM_URL", DEFAULT_LOOM_URL))
    p.add_argument("--interval", type=int, default=2, help="Push interval in seconds")
    p.add_argument("--ttl", type=int, default=10, help="Metric TTL in seconds")
    p.add_argument("--volume", default=None, help="Specific /Volumes/<name> mount to monitor")
    p.add_argument("--once", action="store_true", help="Collect and push one sample, then exit")
    p.add_argument("--dry-run", action="store_true", help="Print collected metrics JSON without pushing")
    args = p.parse_args(argv)

    collector = CinderDockCollector(
        cinder_stat_bin=args.cinder_stat,
        cinder_socket=args.socket,
        loom_url=args.loom_url if args.loom_url else None,
        volume=args.volume,
    )
    poster = DockPoster(args.host, fallback=args.fallback_host, token=args.token)

    backoff = float(max(1, args.interval))
    last_logged_url = ""
    while True:
        try:
            metrics = collector.sample()
            if args.dry_run:
                print(json.dumps(metrics, indent=2))
                if args.once:
                    return
            else:
                res, used_url = poster.push(metrics, ttl_s=args.ttl)
                if used_url != last_logged_url:
                    print(f"[cinder-dock-agent] pushing telemetry to {used_url}", flush=True)
                    last_logged_url = used_url
                if args.once:
                    print(json.dumps({"url": used_url, "metrics": metrics, "response": res}, indent=2))
                    return
            backoff = float(max(1, args.interval))
        except Exception as exc:
            if args.once:
                raise
            print(f"[cinder-dock-agent] push warning: {exc}", file=sys.stderr, flush=True)
            backoff = min(30.0, backoff * 2.0)
        time.sleep(backoff)


if __name__ == "__main__":
    main()
