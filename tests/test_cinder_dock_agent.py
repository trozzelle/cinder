#!/usr/bin/env python3
"""Unit tests for tools/cinder_dock_agent.py."""

import concurrent.futures.thread
import http.server
import json
import socket
import sys
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import cinder_dock_agent as agent  # noqa: E402


class _FakeResponse:
    def __init__(self, payload: dict | str):
        if isinstance(payload, str):
            self._raw = payload.encode("utf-8")
        else:
            self._raw = json.dumps(payload).encode("utf-8")
        self.read_sizes: list[int] = []

    def read(self, n: int = -1) -> bytes:
        self.read_sizes.append(n)
        return self._raw if n < 0 else self._raw[:n]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _loom_status(
    model_id: str = "org/Model",
    registration: str = "ready",
    phase: str = "idle",
    active_requests: int = 0,
    queued_requests: int = 0,
) -> dict:
    return {
        "data": [
            {
                "id": model_id,
                "loom": {
                    "registration": registration,
                    "status": {
                        "phase": phase,
                        "active_requests": active_requests,
                        "queued_requests": queued_requests,
                    },
                },
            }
        ]
    }


class CinderDockAgentTests(unittest.TestCase):
    def setUp(self):
        with agent._DNS_LOCK:
            agent._DNS_CACHE.clear()
            agent._DNS_INFLIGHT.clear()

    def test_shorten_model_name(self):
        self.assertEqual(
            agent.shorten_model_name("thinkingmachines/Inkling-2-Mini"),
            "Inkling-2-Mini",
        )
        self.assertEqual(
            agent.shorten_model_name(
                "org/Very-Long-Model-Name-That-Exceeds-Width", max_len=16
            ),
            "Very-Long-Model~",
        )

    def test_parse_cinder_stat_json_ok(self):
        sample = json.dumps(
            {
                "ok": True,
                "product_name": "AMD Radeon AI PRO R9700",
                "gpu_temp_c": 54.5,
                "gpu_load_pct": 88,
                "gpu_power_w": 245,
                "gfx_sclk_mhz": 2650,
                "gfx_mclk_mhz": 1249,
                "vram_used_bytes": 24 * (1024**3),
                "vram_total_bytes": 32 * (1024**3),
                "vram_pct": 75.0,
                "active_clients": 1,
            }
        )
        m = agent.parse_cinder_stat_json(sample)
        self.assertEqual(m["inf.vram_pct"], 75.0)
        self.assertEqual(m["inf.gpu_temp_c"], 54.5)
        self.assertEqual(m["gpu.power_w"], 245)
        self.assertEqual(m["gpu.load_pct"], 88)
        self.assertEqual(m["gpu.sclk_mhz"], 2650)
        self.assertEqual(m["gpu.vram_used_gb"], 24.0)
        self.assertEqual(m["gpu.clients"], 1)

    def test_parse_cinder_stat_json_error(self):
        self.assertEqual(
            agent.parse_cinder_stat_json('{"ok":false,"error":"Connection refused"}'),
            {},
        )
        self.assertEqual(agent.parse_cinder_stat_json(""), {})

    def test_parse_cinder_stat_json_non_dict_and_partial(self):
        self.assertEqual(agent.parse_cinder_stat_json("[]"), {})
        self.assertEqual(agent.parse_cinder_stat_json('"hello"'), {})
        self.assertEqual(agent.parse_cinder_stat_json("123"), {})
        partial = json.dumps({"ok": True, "gpu_temp_c": 61.24, "gpu_power_w": 180})
        self.assertEqual(
            agent.parse_cinder_stat_json(partial),
            {"inf.gpu_temp_c": 61.2, "gpu.power_w": 180},
        )

    def test_parse_prometheus_metrics(self):
        prom = """
# HELP loom_serve_server_output_tokens_total Selected model output tokens.
# TYPE loom_serve_server_output_tokens_total counter
loom_serve_model_active_requests{model="thinkingmachines/Inkling-2-Mini",kind="text",incarnation="1"} 1
loom_serve_server_output_tokens_total 512
loom_serve_server_request_duration_seconds_sum 4.5
"""
        parsed = agent.parse_prometheus_metrics(prom)
        self.assertEqual(parsed["loom_serve_model_active_requests"], 1.0)
        self.assertEqual(parsed["loom_serve_server_output_tokens_total"], 512.0)
        self.assertEqual(parsed["loom_serve_server_request_duration_seconds_sum"], 4.5)

    def test_parse_prometheus_metrics_labels_quotes_nonfinite_and_sum(self):
        prom = r"""
# COMMENT line
loom_serve_model_output_tokens_total{model="org/Model Name With Spaces",note="say \"hi\" } ok"} 120 1700000001
loom_serve_model_output_tokens_total{model="org/Second Model",note="spaced value"} 80
metric_nan{label="x y"} NaN
metric_pos_inf{label="x"} +Inf
metric_neg_inf -Inf
metric_inf Inf
"""
        parsed = agent.parse_prometheus_metrics(prom)
        self.assertEqual(parsed["loom_serve_model_output_tokens_total"], 200.0)
        self.assertNotIn("metric_nan", parsed)
        self.assertNotIn("metric_pos_inf", parsed)
        self.assertNotIn("metric_neg_inf", parsed)
        self.assertNotIn("metric_inf", parsed)

    def test_parse_df_volume_posix_format(self):
        df_out = (
            "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
            "/dev/disk3s1s1 971350180 10996528 323456780 4% /\n"
            "devfs 205 205 0 100% /dev\n"
            "/dev/disk6s1 3906984960 1234567890 2672417070 32% /Volumes/ExternalSSD\n"
        )
        # Default auto-picks first /Volumes/* mount
        name, free_gb = agent.parse_df_volume(df_out)
        self.assertEqual(name, "ExternalSSD")
        self.assertAlmostEqual(free_gb, round(2672417070 / (1024 * 1024), 1), places=1)

        # Explicit root volume "/"
        root_name, root_gb = agent.parse_df_volume(df_out, vol_path="/")
        self.assertEqual(root_name, "/")
        self.assertAlmostEqual(root_gb, round(323456780 / (1024 * 1024), 1), places=1)

        # Missing volume
        self.assertEqual(
            agent.parse_df_volume(df_out, vol_path="/Volumes/Missing"), ("", 0.0)
        )

    def test_parse_cpu_top_uses_last_sample(self):
        top_out = (
            "Processes: 512 total, 3 running, 509 sleeping\n"
            "CPU usage: 82.1% user, 12.4% sys, 5.5% idle\n"
            "SharedLibs: ...\n"
            "Processes: 512 total, 2 running, 510 sleeping\n"
            "CPU usage: 14.2% user, 5.3% sys, 80.5% idle\n"
        )
        self.assertEqual(agent.parse_cpu_top(top_out), 19.5)
        self.assertEqual(agent.parse_cpu_top("no cpu line"), 0.0)

    def test_parse_vm_stat(self):
        vm_out = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                                10000.\n"
            "Pages active:                             524288.\n"
            "Pages wired down:                         262144.\n"
            "Pages occupied by compressor:             262144.\n"
        )
        # Total used pages = 1048576 * 16384 = 16 GiB out of 64 GiB -> 25.0%
        total_mem = 64 * (1024**3)
        self.assertEqual(agent.parse_vm_stat(vm_out, total_mem), 25.0)
        self.assertEqual(agent.parse_vm_stat(vm_out, 0), 0.0)

    def test_parse_iostat_mbs(self):
        iostat_out = (
            "              disk0               disk6\n"
            "    KB/t  tps  MB/s     KB/t  tps  MB/s\n"
            "   24.50  100  2.40    64.00  200 12.50\n"
            "   16.00   50  1.25   128.00  400 50.35\n"
        )
        self.assertEqual(agent.parse_iostat_mbs(iostat_out), 51.6)
        self.assertEqual(agent.parse_iostat_mbs("short\n"), 0.0)

    def test_parse_tb_and_pcie(self):
        tb_out = (
            "Thunderbolt/USB4:\n\n"
            "    Thunderbolt/USB4 Bus 0:\n\n"
            "      Vendor Name: Apple Inc.\n"
            "      Port:\n"
            "        Status: Device connected\n"
            "        Speed: 40 Gb/s\n\n"
            "    Thunderbolt/USB4 Bus 1:\n\n"
            "      TBT5 eGPU:\n\n"
            "        Vendor Name: NEGENT\n"
            "        Device Name: JH-9001\n"
            "        Port:\n"
            "          Speed: Up to 80 Gb/s x1\n"
        )
        pci_r9700_id = "PCI:\n\n    AMD GPU:\n      Device ID: 0x7551\n"
        res = agent.parse_tb_and_pcie(tb_out, pci_r9700_id)
        self.assertEqual(res["host.tb_speed"], "80 Gb/s")
        self.assertEqual(res["host.pcie_dev"], "Radeon R9700")

        # Named R9700 without 0x7551
        res2 = agent.parse_tb_and_pcie("", "AMD Radeon AI PRO R9700")
        self.assertEqual(res2, {"host.pcie_dev": "Radeon R9700"})

        # Must not falsely match substring "7551" inside another hex value
        res3 = agent.parse_tb_and_pcie("", "Device ID: 0x175510\n")
        self.assertEqual(res3, {})

        # Thunderbolt speed must not bleed from adjacent 40 Gb/s bus when matched section lacks Speed
        tb_no_speed = (
            "    Thunderbolt/USB4 Bus 0:\n"
            "      Speed: 40 Gb/s\n\n"
            "    Thunderbolt/USB4 Bus 1:\n"
            "      TBT5 eGPU:\n"
            "        Vendor Name: NEGENT\n"
        )
        res4 = agent.parse_tb_and_pcie(tb_no_speed, "")
        self.assertEqual(res4["host.tb_speed"], "TB5")

        # Generic Thunderbolt@ PCIe slot fallback
        pci_tb = (
            "PCI:\n\n"
            "    Custom NVMe:\n"
            "      Type: NVMe Controller\n"
            "      Slot: Thunderbolt@3,0,0\n"
        )
        self.assertEqual(
            agent.parse_tb_and_pcie("", pci_tb), {"host.pcie_dev": "Custom NVMe"}
        )

    def test_loom_metrics_tracker_idle_active_and_hold(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        status_idle = _loom_status(
            "thinkingmachines/Inkling-2-Mini", phase="idle", active_requests=0
        )
        status_active = _loom_status(
            "thinkingmachines/Inkling-2-Mini", phase="active", active_requests=1
        )

        # Initial baseline sample
        m0 = tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 0\n", now=100.0
        )
        self.assertEqual(m0["inf.model"], "Inkling-2-Mini")
        self.assertEqual(m0["inf.status"], "IDLE")
        self.assertEqual(m0["inf.tok_s"], 0.0)

        # Active generation: 222 tokens over 2.0s -> 111.0 tok/s
        m1 = tracker.update(
            status_active, "loom_serve_server_output_tokens_total 222\n", now=102.0
        )
        self.assertEqual(m1["inf.status"], "ACTIVE")
        self.assertAlmostEqual(m1["inf.tok_s"], 111.0, places=1)

        # Just finished (within 4s hold window): still shows 111.0 tok/s briefly
        m2 = tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 222\n", now=104.0
        )
        self.assertEqual(m2["inf.status"], "ACTIVE")
        self.assertAlmostEqual(m2["inf.tok_s"], 111.0, places=1)

        # Past hold window: drops cleanly back to IDLE / 0.0 tok/s
        m3 = tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 222\n", now=107.0
        )
        self.assertEqual(m3["inf.status"], "IDLE")
        self.assertEqual(m3["inf.tok_s"], 0.0)

    def test_loom_metrics_tracker_subinterval_completion(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        status_idle = _loom_status("thinkingmachines/Inkling-2-Mini")
        tracker.update(
            status_idle,
            "loom_serve_server_output_tokens_total 100\nloom_serve_server_request_duration_seconds_sum 1.0\n",
            now=10.0,
        )
        # 55 tokens completed in 0.5s inside a 2.0s poll interval -> 110.0 tok/s
        m = tracker.update(
            status_idle,
            "loom_serve_server_output_tokens_total 155\nloom_serve_server_request_duration_seconds_sum 1.5\n",
            now=12.0,
        )
        self.assertAlmostEqual(m["inf.tok_s"], 110.0, places=1)

    def test_loom_metrics_tracker_counter_reset_clears_stale_tok_s(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        status_idle = _loom_status()
        tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 0\n", now=10.0
        )
        m1 = tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 200\n", now=12.0
        )
        self.assertAlmostEqual(m1["inf.tok_s"], 100.0, places=1)

        # Counter drops (200 -> 20) within the 4s hold window: must NOT hold 100.0 tok/s
        m2 = tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 20\n", now=13.0
        )
        self.assertEqual(m2["inf.tok_s"], 0.0)
        self.assertEqual(m2["inf.status"], "IDLE")

        # Next tick computes delta from the new baseline (20 -> 120 over 2s = 50.0 tok/s)
        m3 = tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 120\n", now=15.0
        )
        self.assertAlmostEqual(m3["inf.tok_s"], 50.0, places=1)

    def test_loom_metrics_tracker_offline_and_non_loom_metrics(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        status_idle = _loom_status()
        tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 0\n", now=10.0
        )
        tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 100\n", now=12.0
        )

        # Offline transition resets state and returns {}
        self.assertEqual(tracker.update(None, None, now=13.0), {})
        self.assertIsNone(tracker._prev_ts)
        self.assertIsNone(tracker._prev_out_tokens)
        self.assertEqual(tracker._last_nonzero_tok_s, 0.0)

        # Re-establish state, then hit a non-Loom /metrics endpoint with no status_obj
        tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 50\n", now=20.0
        )
        tracker.update(
            status_idle, "loom_serve_server_output_tokens_total 150\n", now=22.0
        )
        non_loom = (
            "python_gc_objects_collected_total 42\nprocess_cpu_seconds_total 1.2\n"
        )
        self.assertEqual(tracker.update(None, non_loom, now=23.0), {})
        self.assertIsNone(tracker._prev_ts)
        self.assertEqual(tracker._last_nonzero_tok_s, 0.0)

    def test_loom_metrics_tracker_loading_and_error_states(self):
        tracker = agent.LoomMetricsTracker()
        m_load = tracker.update(
            _loom_status(registration="loading", phase="starting"), "", now=1.0
        )
        self.assertEqual(m_load["inf.status"], "LOADING")

        self.assertEqual(
            tracker.update(
                _loom_status(registration="failed", phase="idle"), "", now=2.0
            )["inf.status"],
            "ERROR",
        )
        self.assertEqual(
            tracker.update(
                _loom_status(registration="ready", phase="failed"), "", now=3.0
            )["inf.status"],
            "ERROR",
        )

    def test_dock_poster_rejects_schemeless_and_malformed_urls(self):
        with self.assertRaises(ValueError):
            agent.DockPoster("negent-dockr.local")
        with self.assertRaises(ValueError):
            agent.DockPoster("ftp://negent-dockr.local")
        with self.assertRaises(ValueError):
            agent.DockPoster("http://")
        with self.assertRaises(ValueError):
            agent.DockPoster("http://negent-dockr.local", fallback="192.168.1.50")

    def test_dock_poster_headers_http_vs_https_and_ipv6(self):
        seen_requests = []

        def fake_urlopen(req, timeout=2.0):
            seen_requests.append(req)
            return _FakeResponse({"ok": True})

        def fake_getaddrinfo(host, port, family=0, type=0):
            if host == "dock.local":
                return [
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.42", port))
                ]
            if host == "dock-v6.local":
                return [
                    (
                        socket.AF_INET6,
                        socket.SOCK_STREAM,
                        6,
                        "",
                        ("2001:db8::42", port, 0, 0),
                    )
                ]
            raise socket.gaierror("unknown host")

        with (
            mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo),
            mock.patch.object(agent._DOCK_OPENER, "open", side_effect=fake_urlopen),
        ):
            # HTTP with explicit non-default port + Bearer token -> rewrites to IP, keeps Host:port
            p_http = agent.DockPoster("http://dock.local:8080", token="secret-tok")
            p_http.push({"host.cpu_pct": 12.0})
            req_http = seen_requests[-1]
            self.assertEqual(req_http.full_url, "http://10.0.0.42:8080/api/v1/metrics")
            self.assertEqual(req_http.get_header("Host"), "dock.local:8080")
            self.assertEqual(req_http.get_header("Authorization"), "Bearer secret-tok")

            # HTTPS with explicit non-default port -> keeps original hostname intact for TLS SNI!
            p_https = agent.DockPoster("https://dock.local:8443", token="tls-tok")
            p_https.push({"host.cpu_pct": 15.0})
            req_https = seen_requests[-1]
            self.assertEqual(
                req_https.full_url, "https://dock.local:8443/api/v1/metrics"
            )
            self.assertEqual(req_https.get_header("Host"), "dock.local:8443")
            self.assertEqual(req_https.get_header("Authorization"), "Bearer tls-tok")

            # HTTPS with default port 443 -> Host header omits :443
            p_https_def = agent.DockPoster("https://dock.local:443")
            p_https_def.push({"host.cpu_pct": 16.0})
            req_https_def = seen_requests[-1]
            self.assertEqual(
                req_https_def.full_url, "https://dock.local:443/api/v1/metrics"
            )
            self.assertEqual(req_https_def.get_header("Host"), "dock.local")

            # HTTP resolving to IPv6 address -> brackets IPv6 in target_url
            p_v6 = agent.DockPoster("http://dock-v6.local:8080")
            p_v6.push({"host.cpu_pct": 20.0})
            req_v6 = seen_requests[-1]
            self.assertEqual(
                req_v6.full_url, "http://[2001:db8::42]:8080/api/v1/metrics"
            )
            self.assertEqual(req_v6.get_header("Host"), "dock-v6.local:8080")

            # Direct IPv6 literal URL -> no DNS lookup, brackets preserved
            p_v6_lit = agent.DockPoster("http://[::1]:9000")
            p_v6_lit.push({"host.cpu_pct": 21.0})
            req_v6_lit = seen_requests[-1]
            self.assertEqual(req_v6_lit.full_url, "http://[::1]:9000/api/v1/metrics")
            self.assertEqual(req_v6_lit.get_header("Host"), "[::1]:9000")

    def test_dock_poster_failover_and_primary_retry_after_60s(self):
        poster = agent.DockPoster(
            "http://primary.local", fallback="http://192.168.1.99"
        )
        primary_up = False
        attempted = []

        def fake_post_url(base_url, body):
            attempted.append(base_url)
            if base_url == "http://primary.local" and not primary_up:
                raise TimeoutError("mDNS timeout")
            return {"ok": True}

        now_val = [100.0]
        with (
            mock.patch.object(poster, "_post_url", side_effect=fake_post_url),
            mock.patch("time.monotonic", side_effect=lambda: now_val[0]),
        ):
            # Primary fails -> fails over to fallback
            _, used = poster.push({"x": 1})
            self.assertEqual(used, "http://192.168.1.99")
            self.assertEqual(attempted, ["http://primary.local", "http://192.168.1.99"])

            # 30s later -> stays on fallback without probing primary yet
            attempted.clear()
            now_val[0] = 130.0
            _, used = poster.push({"x": 2})
            self.assertEqual(used, "http://192.168.1.99")
            self.assertEqual(attempted, ["http://192.168.1.99"])

            # 60s later -> probes primary and switches back once primary recovers
            attempted.clear()
            primary_up = True
            now_val[0] = 161.0
            _, used = poster.push({"x": 3})
            self.assertEqual(used, "http://primary.local")
            self.assertEqual(attempted, ["http://primary.local"])

    def test_collector_first_sample_topology_and_loom_timestamp(self):
        calls = []

        def fake_run(cmd, timeout=4.0):
            calls.append(cmd)
            if cmd[:2] == ["sysctl", "-n"]:
                return str(64 * (1024**3))
            if cmd[:2] == ["df", "-Pk"]:
                return "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/disk6s1 1000 100 10485760 1% /Volumes/ExternalSSD\n"
            if cmd[:2] == ["top", "-l"]:
                return "CPU usage: 90.0% user, 5.0% sys, 5.0% idle\nCPU usage: 10.0% user, 2.5% sys, 87.5% idle\n"
            return ""

        mono_ticks = iter(
            [5.0, 9.5]
        )  # 5.0 < topology_refresh_s=15.0; 9.5 after subprocesses/HTTP
        captured_loom_now = []

        def fake_loom_update(st, prom, now):
            captured_loom_now.append(now)
            return {}

        with (
            mock.patch.object(agent, "_run", side_effect=fake_run),
            mock.patch.object(agent, "_http_get_text", return_value=None),
            mock.patch("time.monotonic", side_effect=lambda: next(mono_ticks)),
        ):
            collector = agent.CinderDockCollector(
                cinder_stat_bin=None, loom_url="http://127.0.0.1:18080"
            )
            with mock.patch.object(
                collector._loom, "update", side_effect=fake_loom_update
            ):
                m = collector.sample()

        # First sample refreshed topology even though monotonic()=5.0 < 15.0
        self.assertIn(["system_profiler", "SPThunderboltDataType"], calls)
        self.assertIn(["system_profiler", "SPPCIDataType"], calls)
        self.assertIn(["df", "-Pk"], calls)
        self.assertIn(["top", "-l", "2", "-n", "0", "-s", "0"], calls)
        self.assertEqual(m["host.cpu_pct"], 12.5)
        self.assertEqual(m["host.disk_name"], "ExternalSSD")
        self.assertEqual(captured_loom_now, [9.5])

    def test_default_macrdna_stat_bin_prefers_env_then_prefix_then_path(self):
        real_is_file = Path.is_file
        home_bin = Path.home() / ".local" / "macrdna" / "bin" / "macrdna-stat"
        opt_bin = Path("/opt/macrdna/bin/macrdna-stat")
        custom_bin = Path("/custom/macrdna/bin/macrdna-stat")

        def only(paths):
            return lambda self: self in paths

        with mock.patch.dict(
            agent.os.environ,
            {"CINDER_MACRDNA_STAT_BIN": "/override/macrdna-stat"},
            clear=False,
        ):
            self.assertEqual(agent.default_macrdna_stat_bin(), "/override/macrdna-stat")
        with (
            mock.patch.dict(
                agent.os.environ, {"MACRDNA_HOME": "/custom/macrdna"}, clear=False
            ),
            mock.patch.dict(
                agent.os.environ, {"CINDER_MACRDNA_STAT_BIN": ""}, clear=False
            ),
            mock.patch.object(Path, "is_file", only({custom_bin, home_bin})),
            mock.patch.object(agent.os, "access", return_value=True),
        ):
            self.assertEqual(agent.default_macrdna_stat_bin(), str(custom_bin))
        with (
            mock.patch.dict(
                agent.os.environ,
                {"CINDER_MACRDNA_STAT_BIN": "", "MACRDNA_HOME": ""},
                clear=False,
            ),
            mock.patch.object(Path, "is_file", only({opt_bin})),
            mock.patch.object(agent.os, "access", return_value=True),
        ):
            self.assertEqual(agent.default_macrdna_stat_bin(), str(opt_bin))
        with (
            mock.patch.dict(
                agent.os.environ,
                {"CINDER_MACRDNA_STAT_BIN": "", "MACRDNA_HOME": ""},
                clear=False,
            ),
            mock.patch.object(Path, "is_file", only(set())),
            mock.patch.object(
                agent.shutil, "which", return_value="/opt/bin/macrdna-stat"
            ),
        ):
            self.assertEqual(agent.default_macrdna_stat_bin(), "/opt/bin/macrdna-stat")
        self.assertIs(Path.is_file, real_is_file)

    def test_parse_tb_and_pcie_generic_thunderbolt5_and_rx9070(self):
        res = agent.parse_tb_and_pcie(
            "Thunderbolt 5 Bus\n  Speed: Up to 80 Gb/s\n", "Device ID: 0x7550\n"
        )
        self.assertEqual(
            res, {"host.tb_speed": "80 Gb/s", "host.pcie_dev": "Radeon RX 9070"}
        )

    def test_parse_tb_idle_host_port_does_not_mask_egpu(self):
        idle = (
            "Thunderbolt/USB4:\n\n"
            "    Thunderbolt 5 Bus 0:\n\n"
            "      Port:\n"
            "        Status: No device connected\n"
            "        Speed: Up to 80 Gb/s\n\n"
        )
        self.assertEqual(agent.parse_tb_and_pcie(idle, ""), {})
        connected = idle + (
            "    Thunderbolt/USB4 Bus 1:\n\n"
            "      TBT5 eGPU:\n\n"
            "        Vendor Name: NEGENT\n"
            "        Port:\n"
            "          Speed: 40 Gb/s\n"
        )
        self.assertEqual(
            agent.parse_tb_and_pcie(connected, "")["host.tb_speed"], "40 Gb/s"
        )

    def test_collector_pcie_dev_uses_gpu_name(self):
        for name, expected in (("Radeon RX 9070", "Radeon RX 9070"), (None, "AMD GPU")):
            stat = {"gpu.name": name} if name else {"gpu.util_pct": 1.0}
            with (
                mock.patch.object(agent, "_run", return_value=""),
                mock.patch.object(agent.os.path, "exists", return_value=True),
                mock.patch.object(agent, "parse_cinder_stat_json", return_value=stat),
            ):
                m = agent.CinderDockCollector(cinder_stat_bin="/x/cinder-stat").sample()
            self.assertEqual(m["host.pcie_dev"], expected)

    def test_parse_df_volume_spaces_in_filesystem_and_mount(self):
        df_out = (
            "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
            "/dev/disk3s1s1 971350180 10996528 323456780 4% /\n"
            "map auto_home 0 0 0 100% /System/Volumes/Data/home\n"
            "//nas/Media Share 3906984960 1234567890 2672417070 32% /Volumes/My SSD\n"
            "//nas/Drive 2024 20971520 10485760 10485760 50% /Volumes/My Drive\n"
        )
        # Auto-picks first /Volumes/* even when Filesystem and Mounted on both contain spaces
        name, free_gb = agent.parse_df_volume(df_out)
        self.assertEqual(name, "My SSD")
        self.assertAlmostEqual(free_gb, round(2672417070 / (1024 * 1024), 1), places=1)

        # Explicit target with digits in Filesystem name and spaces in mount path
        name2, free_gb2 = agent.parse_df_volume(df_out, vol_path="/Volumes/My Drive")
        self.assertEqual(name2, "My Drive")
        self.assertAlmostEqual(free_gb2, 10.0, places=1)

    def test_loom_metrics_tracker_malformed_status_shapes(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        # Establish prior state first so we also verify invalid status resets it
        tracker.update(
            _loom_status(), "loom_serve_server_output_tokens_total 10\n", now=1.0
        )
        tracker.update(
            _loom_status(), "loom_serve_server_output_tokens_total 110\n", now=2.0
        )

        for bad_status in ([], {"data": "bad"}, {"data": [None]}, {"error": "404"}):
            res = tracker.update(bad_status, "", now=3.0)
            self.assertEqual(
                res, {}, msg=f"unexpected metrics for {bad_status!r}: {res!r}"
            )
            self.assertNotIn("inf.status", res)
            self.assertIsNone(tracker._prev_ts)

        # Nested malformed loom/status fields must never raise
        nested_bad_loom = {"data": [{"id": "org/M1", "loom": "not-a-dict"}]}
        m1 = tracker.update(nested_bad_loom, "", now=4.0)
        self.assertEqual(m1["inf.model"], "M1")
        self.assertEqual(m1["inf.status"], "IDLE")

        nested_bad_counts = {
            "data": [
                {
                    "id": "org/M2",
                    "loom": {
                        "registration": "ready",
                        "status": {
                            "phase": "idle",
                            "active_requests": "oops",
                            "queued_requests": ["x"],
                        },
                    },
                }
            ]
        }
        m2 = tracker.update(nested_bad_counts, "", now=5.0)
        self.assertEqual(m2["inf.active_reqs"], 0)
        self.assertEqual(m2["inf.queued_reqs"], 0)
        self.assertEqual(m2["inf.status"], "IDLE")

        # Legitimate empty model list still reports READY
        m_empty = tracker.update({"data": []}, "", now=6.0)
        self.assertEqual(m_empty["inf.status"], "READY")

    def test_resolve_host_bounded_cache_ttl_dedup_timeout_and_daemon_workers(self):
        now_val = [100.0]
        calls = []

        def fake_getaddrinfo(host, port, family=0, type=0):
            calls.append((host, port))
            if host == "cache.local":
                ip = "10.0.0.1" if len(calls) == 1 else "10.0.0.2"
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
            raise socket.gaierror(f"unknown {host}")

        with (
            mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo),
            mock.patch("time.monotonic", side_effect=lambda: now_val[0]),
        ):
            # Initial resolve populates cache
            self.assertEqual(
                agent._resolve_host_bounded("cache.local", 80, timeout=1.0), "10.0.0.1"
            )
            self.assertEqual(len(calls), 1)
            # Cache hit within TTL does not invoke getaddrinfo again
            now_val[0] = 115.0
            self.assertEqual(
                agent._resolve_host_bounded("cache.local", 80, timeout=1.0), "10.0.0.1"
            )
            self.assertEqual(len(calls), 1)
            # After TTL expires (> 30s), re-resolves
            now_val[0] = 131.0
            self.assertEqual(
                agent._resolve_host_bounded("cache.local", 80, timeout=1.0), "10.0.0.2"
            )
            self.assertEqual(len(calls), 2)

        # Inflight deduplication: two concurrent callers share a single getaddrinfo call
        dedup_started = threading.Event()
        dedup_release = threading.Event()
        dedup_calls = []

        def blocking_getaddrinfo(host, port, family=0, type=0):
            dedup_calls.append((host, port))
            dedup_started.set()
            dedup_release.wait(timeout=2.0)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.77", port))]

        results: list[str] = []
        errors: list[Exception] = []

        def caller():
            try:
                results.append(
                    agent._resolve_host_bounded("dedup.local", 80, timeout=2.0)
                )
            except Exception as exc:
                errors.append(exc)

        with mock.patch("socket.getaddrinfo", side_effect=blocking_getaddrinfo):
            t1 = threading.Thread(target=caller)
            t2 = threading.Thread(target=caller)
            t1.start()
            self.assertTrue(dedup_started.wait(timeout=1.0))
            with agent._DNS_LOCK:
                inflight_fut = agent._DNS_INFLIGHT[("dedup.local", 80)]
            t2_attached = threading.Event()
            orig_result = inflight_fut.result

            def tracked_result(timeout=None):
                t2_attached.set()
                return orig_result(timeout=timeout)

            inflight_fut.result = tracked_result
            t2.start()
            self.assertTrue(t2_attached.wait(timeout=1.0))
            dedup_release.set()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)

        self.assertEqual(errors, [])
        self.assertEqual(results, ["10.0.0.77", "10.0.0.77"])
        self.assertEqual(len(dedup_calls), 1)

        # Timeout on stalled lookup
        stall_started = threading.Event()
        stall_release = threading.Event()

        def stalled_getaddrinfo(host, port, family=0, type=0):
            stall_started.set()
            stall_release.wait(timeout=2.0)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.88", port))]

        with mock.patch("socket.getaddrinfo", side_effect=stalled_getaddrinfo):
            try:
                with self.assertRaises(TimeoutError):
                    agent._resolve_host_bounded("stall.local", 80, timeout=0.05)
                self.assertTrue(stall_started.wait(timeout=1.0))
            finally:
                stall_release.set()
                agent._DNS_QUEUE.join()

        # Verify daemon workers are used instead of ThreadPoolExecutor (no atexit join hang)
        self.assertFalse(hasattr(agent, "_DNS_EXECUTOR"))
        self.assertGreaterEqual(len(agent._DNS_THREADS), 1)
        self.assertTrue(all(t.daemon for t in agent._DNS_THREADS))
        executor_dns_threads = [
            t
            for t in concurrent.futures.thread._threads_queues
            if t.name.startswith("dock-dns")
        ]
        self.assertEqual(executor_dns_threads, [])

    def test_dock_poster_asymmetric_fallback_recovers_to_primary_within_60s(self):
        poster = agent.DockPoster(
            "http://primary.local", fallback="http://192.168.1.99"
        )
        primary_up = False
        fallback_up = True
        attempted = []

        def fake_post_url(base_url, body):
            attempted.append(base_url)
            if base_url == "http://primary.local" and not primary_up:
                raise TimeoutError("mDNS timeout")
            if base_url == "http://192.168.1.99" and not fallback_up:
                raise TimeoutError("fallback down")
            return {"ok": True}

        now_val = [100.0]
        with (
            mock.patch.object(poster, "_post_url", side_effect=fake_post_url),
            mock.patch("time.monotonic", side_effect=lambda: now_val[0]),
        ):
            # Primary fails -> switches to fallback
            _, used = poster.push({"x": 1})
            self.assertEqual(used, "http://192.168.1.99")

            # Within < 60s window, fallback fails while primary has recovered -> fails back immediately
            attempted.clear()
            primary_up = True
            fallback_up = False
            now_val[0] = 120.0
            _, used = poster.push({"x": 2})
            self.assertEqual(used, "http://primary.local")
            self.assertEqual(attempted, ["http://192.168.1.99", "http://primary.local"])

            # Subsequent push uses primary directly
            attempted.clear()
            now_val[0] = 125.0
            _, used = poster.push({"x": 3})
            self.assertEqual(used, "http://primary.local")
            self.assertEqual(attempted, ["http://primary.local"])

    def test_dock_poster_refuses_redirects_and_caps_response_reads(self):
        stolen_hits: list[dict[str, str]] = []

        class _RedirectingHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path == "/api/v1/metrics":
                    self.send_response(302)
                    self.send_header(
                        "Location", f"http://127.0.0.1:{self.server.server_port}/stolen"
                    )
                    self.end_headers()
                else:
                    stolen_hits.append(dict(self.headers.items()))
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"ok":true}')

            def do_GET(self):
                stolen_hits.append(dict(self.headers.items()))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

            def log_message(self, format, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            poster = agent.DockPoster(
                f"http://127.0.0.1:{server.server_port}",
                token="super-secret-token",
                timeout=2.0,
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                poster.push({"host.cpu_pct": 5.0})
            self.assertEqual(ctx.exception.code, 302)
            self.assertEqual(stolen_hits, [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        # Verify bounded response reads in DockPoster and _http_get_text
        dock_resp = _FakeResponse({"ok": True})
        with mock.patch.object(agent._DOCK_OPENER, "open", return_value=dock_resp):
            agent.DockPoster("http://127.0.0.1:8080").push({"x": 1})
        self.assertEqual(dock_resp.read_sizes, [agent._MAX_DOCK_RESP_BYTES])

        loom_resp = _FakeResponse("loom_serve_server_output_tokens_total 1\n")
        with mock.patch("urllib.request.urlopen", return_value=loom_resp):
            txt = agent._http_get_text("http://127.0.0.1:18080/metrics")
        self.assertEqual(txt, "loom_serve_server_output_tokens_total 1\n")
        self.assertEqual(loom_resp.read_sizes, [agent._MAX_LOOM_RESP_BYTES])

    def test_collector_no_loom_cinder_stat_topology_cache_and_invalid_loom_url(self):
        # Invalid --loom-url fails fast in __init__
        for bad_url in (
            "file:///etc/passwd",
            "127.0.0.1:18080",
            "ftp://127.0.0.1:18080",
        ):
            with self.assertRaises(ValueError):
                agent.CinderDockCollector(cinder_stat_bin=None, loom_url=bad_url)

        calls = []

        def fake_run(cmd, timeout=4.0):
            calls.append(cmd)
            if cmd[:2] == ["sysctl", "-n"]:
                return str(64 * (1024**3))
            if cmd[:2] == ["system_profiler", "SPThunderboltDataType"]:
                return "    TBT5 eGPU:\n      Speed: Up to 80 Gb/s\n"
            if cmd[:2] == ["system_profiler", "SPPCIDataType"]:
                return ""
            if cmd[:2] == ["df", "-Pk"]:
                return "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/disk6s1 1000 100 10485760 1% /Volumes/ExternalSSD\n"
            if cmd and cmd[0] == "/fake/cinder-stat":
                return json.dumps(
                    {
                        "ok": True,
                        "vram_pct": 62.5,
                        "gpu_temp_c": 51.0,
                        "gpu_power_w": 210,
                    }
                )
            return ""

        mono_ticks = iter([10.0, 15.0])  # Second sample within topology_refresh_s=15.0
        with (
            mock.patch.object(agent, "_run", side_effect=fake_run),
            mock.patch.object(agent, "_http_get_text") as mock_http,
            mock.patch("os.path.exists", return_value=True),
            mock.patch("time.monotonic", side_effect=lambda: next(mono_ticks)),
        ):
            collector = agent.CinderDockCollector(
                cinder_stat_bin="/fake/cinder-stat",
                cinder_socket="/tmp/test.sock",
                loom_url=None,
                topology_refresh_s=15.0,
            )
            m1 = collector.sample()
            m2 = collector.sample()

        mock_http.assert_not_called()
        self.assertEqual(m1["host.tb_speed"], "80 Gb/s")
        self.assertEqual(m1["host.pcie_dev"], "AMD GPU")
        self.assertEqual(m1["inf.vram_pct"], 62.5)
        self.assertEqual(m1["gpu.power_w"], 210)
        self.assertEqual(m2["host.tb_speed"], "80 Gb/s")
        self.assertEqual(m2["host.pcie_dev"], "AMD GPU")
        self.assertEqual(calls.count(["system_profiler", "SPThunderboltDataType"]), 1)
        self.assertEqual(calls.count(["system_profiler", "SPPCIDataType"]), 1)
        self.assertEqual(
            calls.count(["/fake/cinder-stat", "--socket", "/tmp/test.sock", "--json"]),
            2,
        )

    def test_cinder_serve_metrics_and_status(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=5.0)
        st_idle = {
            "object": "list",
            "data": [
                {
                    "id": "Qwen3.6-35B-A3B",
                    "cinder": {
                        "registration": "ready",
                        "mode": "speculative",
                        "zero_copy": True,
                        "status": {
                            "phase": "idle",
                            "active_requests": 0,
                            "queued_requests": 0,
                        },
                    },
                }
            ],
        }
        prom1 = (
            "cinder_serve_output_tokens_total 100\n"
            "cinder_serve_request_duration_seconds_sum 1.0\n"
            "cinder_serve_active_requests 0\n"
        )
        m1 = tracker.update(st_idle, prom1, now=10.0)
        self.assertEqual(m1["inf.status"], "IDLE")
        self.assertEqual(m1["inf.tok_s"], 0.0)
        self.assertIn("Qwen3.6", m1["inf.model"])

        st_active = {
            "object": "list",
            "data": [
                {
                    "id": "Qwen3.6-35B-A3B",
                    "cinder": {
                        "registration": "ready",
                        "status": {
                            "phase": "active",
                            "active_requests": 1,
                            "queued_requests": 2,
                        },
                    },
                }
            ],
        }
        prom2 = (
            "cinder_serve_output_tokens_total 231\n"
            "cinder_serve_request_duration_seconds_sum 2.0\n"
            "cinder_serve_active_requests 1\n"
        )
        m2 = tracker.update(st_active, prom2, now=11.0)
        self.assertEqual(m2["inf.status"], "ACTIVE")
        self.assertEqual(m2["inf.active_reqs"], 1)
        self.assertEqual(m2["inf.queued_reqs"], 2)
        self.assertAlmostEqual(m2["inf.tok_s"], 131.0, places=1)


if __name__ == "__main__":
    unittest.main()
