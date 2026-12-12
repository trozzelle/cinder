#!/usr/bin/env python3
"""Zero-dependency macOS + macrdna R9700 + cinder-serve telemetry agent for Negent Dockr.

Pushes host metrics (CPU, RAM, disk, TB5/PCIe), live R9700 GPU telemetry
(VRAM %, GPU temp, power, clocks, load via macrdna-stat), and live cinder-serve
inference metrics (model, status, live tok/s via /v1/status + /metrics) to a
Negent Console v1 dock over HTTP.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import ipaddress
import json
import math
import os
import queue
import re
import shutil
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


def default_macrdna_stat_bin() -> str:
    """Locate macrdna-stat: CINDER_MACRDNA_STAT_BIN, macrdna SDK prefixes, then PATH."""
    env_bin = os.environ.get("CINDER_MACRDNA_STAT_BIN", "")
    if env_bin:
        return env_bin
    prefixes: list[Path] = []
    macrdna_home = os.environ.get("MACRDNA_HOME", "")
    if macrdna_home:
        prefixes.append(Path(macrdna_home))
    for probe_cmd in (
        ["pkg-config", "--variable=prefix", "macrdna-metal"],
        ["macrdna", "sdk", "prefix"],
    ):
        probed = _run(probe_cmd, timeout=1.0).strip()
        if probed:
            prefixes.append(Path(probed))
    prefixes.extend(
        [
            Path.home() / ".local" / "macrdna",
            Path("/opt/macrdna"),
            Path("/opt/homebrew/opt/macrdna/libexec"),
            Path("/usr/local/opt/macrdna/libexec"),
        ]
    )
    for pfx in prefixes:
        cand = pfx / "bin" / "macrdna-stat"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("macrdna-stat")
    return (
        found
        if found
        else str(Path.home() / ".local" / "macrdna" / "bin" / "macrdna-stat")
    )


# Backward-compatible alias for tests/callers.
default_cinder_stat_bin = default_macrdna_stat_bin

DEFAULT_HOST = "http://negent-dockr.local"
DEFAULT_SOCKET = "/tmp/macrdnad.sock"
DEFAULT_LOOM_URL = "http://127.0.0.1:18080"


def _run(cmd: list[str], timeout: float = 4.0) -> str:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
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
    matches = re.findall(
        r"CPU usage:\s+([0-9.]+)%\s+user,\s+([0-9.]+)%\s+sys", top_text
    )
    if not matches:
        return 0.0
    user_pct, sys_pct = matches[-1]
    return round(min(100.0, float(user_pct) + float(sys_pct)), 1)


_DF_LINE_RE = re.compile(r"\s+\d+\s+\d+\s+(\d+)\s+\d+%\s+(.+)$")


def parse_df_volume(df_text: str, vol_path: str | None = None) -> tuple[str, float]:
    for line in df_text.splitlines()[1:]:
        m = _DF_LINE_RE.search(line.rstrip())
        if not m:
            continue
        avail_kb = int(m.group(1))
        mount = m.group(2)
        if vol_path and mount != vol_path:
            continue
        if not vol_path and not mount.startswith("/Volumes/"):
            continue
        name = Path(mount).name or "/"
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


def _tb_marker_window(tb_text: str, idx: int, radius: int = 200) -> str:
    lines = tb_text.splitlines(keepends=True)
    if not lines:
        return ""
    pos = 0
    line_idx = 0
    for i, ln in enumerate(lines):
        if pos <= idx < pos + len(ln):
            line_idx = i
            break
        pos += len(ln)

    cur_line = lines[line_idx]
    cur_indent = len(cur_line) - len(cur_line.lstrip())
    is_cur_header = cur_line.strip().endswith(":")

    start_i = line_idx
    if not is_cur_header:
        while start_i > 0:
            prev = lines[start_i - 1]
            if prev.strip() and (len(prev) - len(prev.lstrip())) < cur_indent:
                start_i -= 1
                break
            start_i -= 1

    header_line = lines[start_i]
    has_section_header = is_cur_header or header_line.strip().endswith(":")
    header_indent = (
        len(header_line) - len(header_line.lstrip())
        if has_section_header
        else cur_indent
    )
    stop_on_any = is_cur_header or header_indent < cur_indent

    end_i = line_idx + 1
    while end_i < len(lines):
        s = lines[end_i].strip()
        if s:
            ind = len(lines[end_i]) - len(lines[end_i].lstrip())
            if ind <= header_indent and (stop_on_any or s.endswith(":")):
                break
        end_i += 1

    sec_start = sum(len(ln) for ln in lines[:start_i])
    sec_end = sum(len(ln) for ln in lines[:end_i])
    if has_section_header and (sec_end - sec_start) <= 2000:
        return tb_text[sec_start:sec_end]
    return tb_text[max(sec_start, idx - radius) : min(sec_end, idx + radius)]


def parse_tb_and_pcie(tb_text: str, pci_text: str) -> dict[str, Any]:
    tb_speed = ""
    specific = ("TBT5 eGPU", "NEGENT", "JH-9001", "TBGAA")
    generic = ("Thunderbolt 5", "80 Gb/s")
    for markers, skip_idle in ((specific, False), (generic, True)):
        for marker in markers:
            start = 0
            while not tb_speed:
                idx = tb_text.find(marker, start)
                if idx < 0:
                    break
                start = idx + len(marker)
                window = _tb_marker_window(tb_text, idx, radius=200)
                if skip_idle and "No device connected" in window:
                    continue
                m = re.search(
                    r"Speed:\s*(?:Up to\s+)?([0-9]+(?:\.[0-9]+)?\s*Gb/s)", window
                )
                tb_speed = m.group(1) if m else "TB5"
            if tb_speed:
                break
        if tb_speed:
            break

    pcie_dev = ""
    if (
        re.search(r"\b0x7551\b", pci_text, re.IGNORECASE)
        or "Radeon AI PRO R9700" in pci_text
    ):
        pcie_dev = "Radeon R9700"
    elif re.search(r"\b0x7550\b", pci_text, re.IGNORECASE):
        pcie_dev = "Radeon RX 9070"
    elif "Thunderbolt@" in pci_text:
        m = re.search(
            r"^\s{2,8}([^\n:]+):\s*\n(?:[^\n]*\n){1,12}\s*Slot:\s*Thunderbolt@",
            pci_text,
            re.MULTILINE,
        )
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


_PROM_LINE_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?:[^"{}]|"(?:[^"\\]|\\.)*")*\})?\s+([^\s]+)(?:\s+[^\s]+)?$'
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition lines into summed finite metric values by name."""
    totals: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        try:
            val = float(m.group(2))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


_CINDER_STAT_FIELDS: tuple[tuple[str, str, Any], ...] = (
    ("vram_pct", "inf.vram_pct", lambda v: round(float(v), 1)),
    ("gpu_temp_c", "inf.gpu_temp_c", lambda v: round(float(v), 1)),
    ("gpu_power_w", "gpu.power_w", int),
    ("gpu_load_pct", "gpu.load_pct", int),
    ("gfx_sclk_mhz", "gpu.sclk_mhz", int),
    ("gfx_mclk_mhz", "gpu.mclk_mhz", int),
    ("vram_used_bytes", "gpu.vram_used_gb", lambda v: round(float(v) / (1024**3), 2)),
    ("vram_total_bytes", "gpu.vram_total_gb", lambda v: round(float(v) / (1024**3), 2)),
    ("active_clients", "gpu.clients", int),
)


def parse_cinder_stat_json(raw_json: str) -> dict[str, Any]:
    """Extract Negent Console metrics from `macrdna-stat --json` output."""
    if not raw_json.strip():
        return {}
    try:
        data = json.loads(raw_json)
    except ValueError:
        return {}
    if not isinstance(data, dict) or not data.get("ok"):
        return {}

    out: dict[str, Any] = {}
    for src_key, dst_key, conv in _CINDER_STAT_FIELDS:
        val = data.get(src_key)
        if val is not None:
            try:
                out[dst_key] = conv(val)
            except (TypeError, ValueError):
                continue
    if data.get("product_name"):
        out["gpu.name"] = str(data["product_name"])
    return out


def _safe_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        return int(val)
    except (TypeError, ValueError):
        return 0


class LoomMetricsTracker:
    """Tracks cinder-serve /v1/status + /metrics across polls to compute live tok/s."""

    def __init__(self, tok_hold_s: float = 4.0):
        self.tok_hold_s = tok_hold_s
        self._reset()

    def _reset(self) -> None:
        self._prev_ts: float | None = None
        self._prev_out_tokens: float | None = None
        self._prev_req_dur_sum: float | None = None
        self._last_nonzero_tok_s: float = 0.0
        self._last_nonzero_ts: float = 0.0

    def _compute_tok_s(
        self,
        out_tokens: float | None,
        req_dur_sum: float | None,
        active_reqs: int,
        now: float,
    ) -> float:
        if out_tokens is None:
            return 0.0

        tok_s = 0.0
        if self._prev_ts is not None and self._prev_out_tokens is not None:
            dt = max(0.05, now - self._prev_ts)
            d_tok = out_tokens - self._prev_out_tokens
            if d_tok < 0:
                # Counter reset (e.g. server restarted): clear held rate and re-baseline.
                self._last_nonzero_tok_s = 0.0
                self._last_nonzero_ts = 0.0
            elif d_tok > 0:
                d_dur = 0.0
                if req_dur_sum is not None and self._prev_req_dur_sum is not None:
                    d_dur = max(0.0, req_dur_sum - self._prev_req_dur_sum)
                # For fast sub-interval completions, prefer server request duration if shorter than dt.
                denom = d_dur if (active_reqs == 0 and 0.01 < d_dur < dt) else dt
                tok_s = round(d_tok / denom, 1)
                self._last_nonzero_tok_s = tok_s
                self._last_nonzero_ts = now
            elif active_reqs > 0 and self._last_nonzero_tok_s > 0:
                tok_s = self._last_nonzero_tok_s
            elif (
                self._last_nonzero_tok_s > 0
                and (now - self._last_nonzero_ts) <= self.tok_hold_s
            ):
                tok_s = self._last_nonzero_tok_s
            else:
                self._last_nonzero_tok_s = 0.0

        self._prev_ts = now
        self._prev_out_tokens = out_tokens
        self._prev_req_dur_sum = req_dur_sum
        return tok_s

    def update(
        self, status_obj: Any, prom_text: str | None, now: float
    ) -> dict[str, Any]:
        valid_models: list[Any] | None = None
        if isinstance(status_obj, dict) and isinstance(status_obj.get("data"), list):
            models = status_obj["data"]
            if not models or isinstance(models[0], dict):
                valid_models = models

        if valid_models is None and prom_text is None:
            self._reset()
            return {}

        prom = parse_prometheus_metrics(prom_text or "")
        if valid_models is None and not any(
            k.startswith("loom_serve_") or k.startswith("cinder_serve_") for k in prom
        ):
            self._reset()
            return {}

        out: dict[str, Any] = {}
        model_id = ""
        registration = ""
        phase = ""
        active_reqs = 0
        queued_reqs = 0

        if valid_models:
            m0 = valid_models[0]
            model_id = str(m0.get("id") or "")
            svc = m0.get("loom")
            if not isinstance(svc, dict):
                svc = m0.get("cinder")
            if isinstance(svc, dict):
                registration = str(svc.get("registration") or "")
                st = svc.get("status")
                if isinstance(st, dict):
                    phase = str(st.get("phase") or "")
                    active_reqs = _safe_int(st.get("active_requests"))
                    queued_reqs = _safe_int(st.get("queued_requests"))

        out_tokens = prom.get("loom_serve_server_output_tokens_total")
        if out_tokens is None:
            out_tokens = prom.get("loom_serve_model_output_tokens_total")
        if out_tokens is None:
            out_tokens = prom.get("cinder_serve_output_tokens_total")
        req_dur_sum = prom.get("loom_serve_server_request_duration_seconds_sum")
        if req_dur_sum is None:
            req_dur_sum = prom.get("loom_serve_model_request_duration_seconds_sum")
        if req_dur_sum is None:
            req_dur_sum = prom.get("cinder_serve_request_duration_seconds_sum")
        if active_reqs == 0:
            active_metric = prom.get("loom_serve_model_active_requests")
            if active_metric is None:
                active_metric = prom.get("cinder_serve_active_requests")
            if active_metric:
                active_reqs = _safe_int(active_metric)

        tok_s = self._compute_tok_s(out_tokens, req_dur_sum, active_reqs, now)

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


_DNS_CACHE_TTL_S = 30.0
_DNS_WORKERS = 2
_DNS_LOCK = threading.Lock()
_DNS_CACHE: dict[tuple[str, int], tuple[str, float]] = {}
_DNS_INFLIGHT: dict[tuple[str, int], concurrent.futures.Future[str]] = {}
_DNS_QUEUE: queue.Queue[tuple[str, int, concurrent.futures.Future[str]]] = queue.Queue()
_DNS_THREADS: list[threading.Thread] = []

_MAX_DOCK_RESP_BYTES = 64 * 1024
_MAX_LOOM_RESP_BYTES = 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def _refuse(self, req, fp, code, msg, headers):
        if fp is not None:
            fp.close()
        raise urllib.error.HTTPError(
            req.full_url, code, f"Redirect refused: {msg}", headers, None
        )

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._refuse(req, fp, code, msg, headers)

    def http_error_302(self, req, fp, code, msg, headers):
        self._refuse(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


_DOCK_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _dns_worker() -> None:
    while True:
        hostname, port, fut = _DNS_QUEUE.get()
        key = (hostname, port)
        try:
            infos = socket.getaddrinfo(
                hostname, port, socket.AF_UNSPEC, socket.SOCK_STREAM
            )
            if not infos:
                raise socket.gaierror(f"No address info for {hostname}")
            ip = ""
            for fam, _, _, _, sockaddr in infos:
                if fam == socket.AF_INET:
                    ip = str(sockaddr[0])
                    break
            if not ip:
                ip = str(infos[0][4][0])
            with _DNS_LOCK:
                _DNS_CACHE[key] = (ip, time.monotonic() + _DNS_CACHE_TTL_S)
                if _DNS_INFLIGHT.get(key) is fut:
                    _DNS_INFLIGHT.pop(key, None)
            if not fut.done():
                fut.set_result(ip)
        except Exception as exc:
            with _DNS_LOCK:
                if _DNS_INFLIGHT.get(key) is fut:
                    _DNS_INFLIGHT.pop(key, None)
            if not fut.done():
                fut.set_exception(exc)
        finally:
            _DNS_QUEUE.task_done()


def _ensure_dns_workers_locked() -> None:
    # Caller must hold _DNS_LOCK. Daemon threads avoid ThreadPoolExecutor's atexit join hang.
    _DNS_THREADS[:] = [t for t in _DNS_THREADS if t.is_alive()]
    while len(_DNS_THREADS) < _DNS_WORKERS:
        t = threading.Thread(
            target=_dns_worker,
            name=f"dock-dns-{len(_DNS_THREADS)}",
            daemon=True,
        )
        t.start()
        _DNS_THREADS.append(t)


def _format_host_for_url(host: str) -> str:
    try:
        if ipaddress.ip_address(host).version == 6:
            return f"[{host}]"
    except ValueError:
        pass
    return host


def _validate_base_url(url: str, label: str = "URL") -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"Invalid {label} (must use http:// or https:// with a host): {url!r}"
        )
    _ = parsed.port
    return cleaned


def _resolve_host_bounded(hostname: str, port: int, timeout: float = 1.5) -> str:
    """Resolve hostname with a strict wall-clock cap (macOS mDNS ignores socket timeouts)."""
    try:
        ipaddress.ip_address(hostname)
        return hostname
    except ValueError:
        pass

    key = (hostname, port)
    now = time.monotonic()
    with _DNS_LOCK:
        cached = _DNS_CACHE.get(key)
        if cached is not None and cached[1] > now:
            return cached[0]
        fut = _DNS_INFLIGHT.get(key)
        if fut is None or fut.done():
            _ensure_dns_workers_locked()
            fut = concurrent.futures.Future()
            _DNS_INFLIGHT[key] = fut
            _DNS_QUEUE.put((hostname, port, fut))

    try:
        return fut.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(f"DNS resolution timed out for {hostname}") from None


class DockPoster:
    """HTTP poster to Negent Console with automatic primary -> fallback failover."""

    def __init__(
        self, primary: str, fallback: str = "", token: str = "", timeout: float = 2.0
    ):
        self.primary = _validate_base_url(primary, label="dock URL")
        self.fallback = (
            _validate_base_url(fallback, label="dock URL") if fallback.strip() else ""
        )
        self._parsed_urls: dict[str, urllib.parse.ParseResult] = {
            self.primary: urllib.parse.urlparse(self.primary),
        }
        if self.fallback:
            self._parsed_urls[self.fallback] = urllib.parse.urlparse(self.fallback)
        self.token = token
        self.timeout = timeout
        self._active_url = self.primary
        self._last_primary_retry = 0.0

    def _post_url(self, base_url: str, body: dict[str, Any]) -> dict[str, Any]:
        parsed = self._parsed_urls.get(base_url)
        if parsed is None:
            parsed = urllib.parse.urlparse(
                _validate_base_url(base_url, label="dock URL")
            )
        scheme = parsed.scheme
        host = parsed.hostname or ""
        default_port = 443 if scheme == "https" else 80
        port = parsed.port or default_port
        resolved_ip = _resolve_host_bounded(host, port, timeout=min(1.5, self.timeout))

        host_label = _format_host_for_url(host)
        # Keep original hostname intact for HTTPS so TLS SNI and certificate validation work.
        connect_label = (
            host_label if scheme == "https" else _format_host_for_url(resolved_ip)
        )
        netloc = f"{connect_label}:{port}" if parsed.port else connect_label
        target_url = urllib.parse.urlunparse(
            (scheme, netloc, "/api/v1/metrics", "", "", "")
        )

        host_header = (
            f"{host_label}:{port}"
            if (parsed.port and parsed.port != default_port)
            else host_label
        )
        headers = {
            "Content-Type": "application/json",
            "Host": host_header,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            target_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with _DOCK_OPENER.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read(_MAX_DOCK_RESP_BYTES).decode("utf-8"))

    def push(
        self, metrics: dict[str, Any], ttl_s: int = 10
    ) -> tuple[dict[str, Any], str]:
        body = {"ttl_s": ttl_s, "metrics": metrics}
        now = time.monotonic()
        # Periodically retry primary (e.g. mDNS hostname) when running on fallback IP,
        # and immediately fail back to primary if fallback errors inside the retry window.
        if self._active_url != self.primary:
            if (now - self._last_primary_retry) >= 60.0:
                candidates = [self.primary, self._active_url]
                self._last_primary_retry = now
            else:
                candidates = [self._active_url, self.primary]
        else:
            candidates = [self.primary]
            if self.fallback and self.fallback != self.primary:
                candidates.append(self.fallback)

        last_err: Exception | None = None
        for url in candidates:
            try:
                res = self._post_url(url, body)
                if url != self._active_url and url != self.primary:
                    self._last_primary_retry = now
                self._active_url = url
                return res, url
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
                TimeoutError,
                ValueError,
            ) as exc:
                last_err = exc
        raise (
            last_err
            if last_err is not None
            else RuntimeError("No dock hosts configured")
        )


def _http_get_text(url: str, timeout: float = 1.5) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read(_MAX_LOOM_RESP_BYTES).decode("utf-8", errors="replace")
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
        self.loom_url = (
            _validate_base_url(loom_url, label="loom URL")
            if (loom_url and loom_url.strip())
            else None
        )
        self.volume = volume
        self.topology_refresh_s = topology_refresh_s
        self._last_topo: float | None = None
        self._topo_cache: dict[str, Any] = {}
        self._loom = LoomMetricsTracker(tok_hold_s=tok_hold_s)
        raw_mem = _run(["sysctl", "-n", "hw.memsize"]).strip()
        self.total_mem_bytes = int(raw_mem) if raw_mem.isdigit() else 0

    def sample(self) -> dict[str, Any]:
        now = time.monotonic()
        if (
            self._last_topo is None
            or (now - self._last_topo) >= self.topology_refresh_s
        ):
            tb_txt = _run(["system_profiler", "SPThunderboltDataType"], timeout=6.0)
            pci_txt = _run(["system_profiler", "SPPCIDataType"], timeout=6.0)
            self._topo_cache = parse_tb_and_pcie(tb_txt, pci_txt)
            self._last_topo = now

        metrics: dict[str, Any] = dict(self._topo_cache)
        metrics["host.mem_pct"] = parse_vm_stat(_run(["vm_stat"]), self.total_mem_bytes)
        metrics["host.cpu_pct"] = parse_cpu_top(
            _run(["top", "-l", "2", "-n", "0", "-s", "0"], timeout=5.0)
        )
        metrics["host.disk_io_mbs"] = parse_iostat_mbs(
            _run(["iostat", "-d", "-c", "2", "-w", "1"], timeout=4.0)
        )

        vol_name, free_gb = parse_df_volume(_run(["df", "-Pk"]), self.volume)
        if vol_name:
            metrics["host.disk_name"] = vol_name
            metrics["host.disk_free_gb"] = free_gb

        if self.cinder_stat_bin and os.path.exists(self.cinder_stat_bin):
            raw = _run(
                [self.cinder_stat_bin, "--socket", self.cinder_socket, "--json"],
                timeout=3.0,
            )
            cinder_m = parse_cinder_stat_json(raw)
            metrics.update(cinder_m)
            if cinder_m and "host.pcie_dev" not in metrics:
                metrics["host.pcie_dev"] = str(cinder_m.get("gpu.name") or "AMD GPU")

        if self.loom_url:
            st_raw = _http_get_text(self.loom_url + "/v1/status", timeout=1.5)
            prom_raw = _http_get_text(self.loom_url + "/metrics", timeout=1.5)
            loom_now = time.monotonic()
            st_obj = None
            if st_raw:
                try:
                    st_obj = json.loads(st_raw)
                except ValueError:
                    st_obj = None
            loom_m = self._loom.update(st_obj, prom_raw, loom_now)
            metrics.update(loom_m)

        return metrics


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="macOS + macrdna R9700 + cinder-serve telemetry agent for Negent Dockr."
    )
    p.add_argument("--host", default=os.environ.get("NEGENT_HOST", DEFAULT_HOST))
    p.add_argument(
        "--fallback-host", default=os.environ.get("NEGENT_FALLBACK_HOST", "")
    )
    p.add_argument("--token", default=os.environ.get("NEGENT_TOKEN", ""))
    p.add_argument(
        "--socket",
        default=os.environ.get("MACRDNA_SOCKET")
        or os.environ.get("CINDER_SOCKET")
        or DEFAULT_SOCKET,
    )
    p.add_argument(
        "--macrdna-stat",
        "--cinder-stat",
        dest="cinder_stat",
        default=default_macrdna_stat_bin(),
    )
    p.add_argument(
        "--loom-url", default=os.environ.get("CINDER_LOOM_URL", DEFAULT_LOOM_URL)
    )
    p.add_argument("--interval", type=int, default=2, help="Push interval in seconds")
    p.add_argument("--ttl", type=int, default=10, help="Metric TTL in seconds")
    p.add_argument(
        "--volume", default=None, help="Specific /Volumes/<name> mount to monitor"
    )
    p.add_argument(
        "--once", action="store_true", help="Collect and push one sample, then exit"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print collected metrics JSON without pushing",
    )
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
        tick_start = time.monotonic()
        try:
            metrics = collector.sample()
            if args.dry_run:
                print(json.dumps(metrics, indent=2))
                if args.once:
                    return
            else:
                res, used_url = poster.push(metrics, ttl_s=args.ttl)
                if used_url != last_logged_url:
                    print(
                        f"[cinder-dock-agent] pushing telemetry to {used_url}",
                        flush=True,
                    )
                    last_logged_url = used_url
                if args.once:
                    print(
                        json.dumps(
                            {"url": used_url, "metrics": metrics, "response": res},
                            indent=2,
                        )
                    )
                    return
            backoff = float(max(1, args.interval))
        except Exception as exc:
            if args.once:
                raise
            print(
                f"[cinder-dock-agent] push warning: {exc}", file=sys.stderr, flush=True
            )
            backoff = min(30.0, backoff * 2.0)
        next_tick = tick_start + backoff
        sleep_s = next_tick - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)


if __name__ == "__main__":
    main()
