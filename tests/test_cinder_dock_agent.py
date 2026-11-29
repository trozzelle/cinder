#!/usr/bin/env python3
"""Unit tests for tools/cinder_dock_agent.py."""

import json
import socket
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import cinder_dock_agent as agent


class _FakeResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class CinderDockAgentTests(unittest.TestCase):
    def setUp(self):
        with agent._DNS_LOCK:
            agent._DNS_CACHE.clear()
            agent._DNS_INFLIGHT.clear()

    def test_shorten_model_name(self):
        self.assertEqual(agent.shorten_model_name("thinkingmachines/Inkling-2-Mini"), "Inkling-2-Mini")
        self.assertEqual(
            agent.shorten_model_name("org/Very-Long-Model-Name-That-Exceeds-Width", max_len=16),
            "Very-Long-Model~",
        )

    def test_parse_cinder_stat_json_ok(self):
        sample = json.dumps({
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
        })
        m = agent.parse_cinder_stat_json(sample)
        self.assertEqual(m["inf.vram_pct"], 75.0)
        self.assertEqual(m["inf.gpu_temp_c"], 54.5)
        self.assertEqual(m["gpu.power_w"], 245)
        self.assertEqual(m["gpu.load_pct"], 88)
        self.assertEqual(m["gpu.sclk_mhz"], 2650)
        self.assertEqual(m["gpu.vram_used_gb"], 24.0)
        self.assertEqual(m["gpu.clients"], 1)

    def test_parse_cinder_stat_json_error(self):
        self.assertEqual(agent.parse_cinder_stat_json('{"ok":false,"error":"Connection refused"}'), {})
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
        prom = r'''
# COMMENT line
loom_serve_model_output_tokens_total{model="org/Model Name With Spaces",note="say \"hi\" } ok"} 120 1700000001
loom_serve_model_output_tokens_total{model="org/Second Model",note="spaced value"} 80
metric_nan{label="x y"} NaN
metric_pos_inf{label="x"} +Inf
metric_neg_inf -Inf
metric_inf Inf
'''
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
            "/dev/disk6s1 3906984960 1234567890 2672417070 32% /Volumes/Moloch\n"
        )
        # Default auto-picks first /Volumes/* mount
        name, free_gb = agent.parse_df_volume(df_out)
        self.assertEqual(name, "Moloch")
        self.assertAlmostEqual(free_gb, round(2672417070 / (1024 * 1024), 1), places=1)

        # Explicit root volume "/"
        root_name, root_gb = agent.parse_df_volume(df_out, vol_path="/")
        self.assertEqual(root_name, "/")
        self.assertAlmostEqual(root_gb, round(323456780 / (1024 * 1024), 1), places=1)

        # Missing volume
        self.assertEqual(agent.parse_df_volume(df_out, vol_path="/Volumes/Missing"), ("", 0.0))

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
        self.assertEqual(agent.parse_tb_and_pcie("", pci_tb), {"host.pcie_dev": "Custom NVMe"})

    def test_loom_metrics_tracker_idle_active_and_hold(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        status_idle = {
            "data": [{
                "id": "thinkingmachines/Inkling-2-Mini",
                "loom": {
                    "registration": "ready",
                    "status": {"phase": "idle", "active_requests": 0, "queued_requests": 0},
                },
            }]
        }
        status_active = {
            "data": [{
                "id": "thinkingmachines/Inkling-2-Mini",
                "loom": {
                    "registration": "ready",
                    "status": {"phase": "active", "active_requests": 1, "queued_requests": 0},
                },
            }]
        }

        # Initial baseline sample
        m0 = tracker.update(status_idle, "loom_serve_server_output_tokens_total 0\n", now=100.0)
        self.assertEqual(m0["inf.model"], "Inkling-2-Mini")
        self.assertEqual(m0["inf.status"], "IDLE")
        self.assertEqual(m0["inf.tok_s"], 0.0)

        # Active generation: 222 tokens over 2.0s -> 111.0 tok/s
        m1 = tracker.update(status_active, "loom_serve_server_output_tokens_total 222\n", now=102.0)
        self.assertEqual(m1["inf.status"], "ACTIVE")
        self.assertAlmostEqual(m1["inf.tok_s"], 111.0, places=1)

        # Just finished (within 4s hold window): still shows 111.0 tok/s briefly
        m2 = tracker.update(status_idle, "loom_serve_server_output_tokens_total 222\n", now=104.0)
        self.assertEqual(m2["inf.status"], "ACTIVE")
        self.assertAlmostEqual(m2["inf.tok_s"], 111.0, places=1)

        # Past hold window: drops cleanly back to IDLE / 0.0 tok/s
        m3 = tracker.update(status_idle, "loom_serve_server_output_tokens_total 222\n", now=107.0)
        self.assertEqual(m3["inf.status"], "IDLE")
        self.assertEqual(m3["inf.tok_s"], 0.0)

    def test_loom_metrics_tracker_subinterval_completion(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        status_idle = {
            "data": [{
                "id": "thinkingmachines/Inkling-2-Mini",
                "loom": {"registration": "ready", "status": {"phase": "idle", "active_requests": 0}},
            }]
        }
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
        status_idle = {
            "data": [{
                "id": "org/Model",
                "loom": {"registration": "ready", "status": {"phase": "idle", "active_requests": 0}},
            }]
        }
        tracker.update(status_idle, "loom_serve_server_output_tokens_total 0\n", now=10.0)
        m1 = tracker.update(status_idle, "loom_serve_server_output_tokens_total 200\n", now=12.0)
        self.assertAlmostEqual(m1["inf.tok_s"], 100.0, places=1)

        # Counter drops (200 -> 20) within the 4s hold window: must NOT hold 100.0 tok/s
        m2 = tracker.update(status_idle, "loom_serve_server_output_tokens_total 20\n", now=13.0)
        self.assertEqual(m2["inf.tok_s"], 0.0)
        self.assertEqual(m2["inf.status"], "IDLE")

        # Next tick computes delta from the new baseline (20 -> 120 over 2s = 50.0 tok/s)
        m3 = tracker.update(status_idle, "loom_serve_server_output_tokens_total 120\n", now=15.0)
        self.assertAlmostEqual(m3["inf.tok_s"], 50.0, places=1)

    def test_loom_metrics_tracker_offline_and_non_loom_metrics(self):
        tracker = agent.LoomMetricsTracker(tok_hold_s=4.0)
        status_idle = {
            "data": [{
                "id": "org/Model",
                "loom": {"registration": "ready", "status": {"phase": "idle", "active_requests": 0}},
            }]
        }
        tracker.update(status_idle, "loom_serve_server_output_tokens_total 0\n", now=10.0)
        tracker.update(status_idle, "loom_serve_server_output_tokens_total 100\n", now=12.0)

        # Offline transition resets state and returns {}
        self.assertEqual(tracker.update(None, None, now=13.0), {})
        self.assertIsNone(tracker._prev_ts)
        self.assertIsNone(tracker._prev_out_tokens)
        self.assertEqual(tracker._last_nonzero_tok_s, 0.0)

        # Re-establish state, then hit a non-Loom /metrics endpoint with no status_obj
        tracker.update(status_idle, "loom_serve_server_output_tokens_total 50\n", now=20.0)
        tracker.update(status_idle, "loom_serve_server_output_tokens_total 150\n", now=22.0)
        non_loom = "python_gc_objects_collected_total 42\nprocess_cpu_seconds_total 1.2\n"
        self.assertEqual(tracker.update(None, non_loom, now=23.0), {})
        self.assertIsNone(tracker._prev_ts)
        self.assertEqual(tracker._last_nonzero_tok_s, 0.0)

    def test_loom_metrics_tracker_loading_and_error_states(self):
        tracker = agent.LoomMetricsTracker()
        status_loading = {
            "data": [{
                "id": "org/Model",
                "loom": {"registration": "loading", "status": {"phase": "starting", "active_requests": 0}},
            }]
        }
        m_load = tracker.update(status_loading, "", now=1.0)
        self.assertEqual(m_load["inf.status"], "LOADING")

        status_err_reg = {
            "data": [{
                "id": "org/Model",
                "loom": {"registration": "failed", "status": {"phase": "idle", "active_requests": 0}},
            }]
        }
        self.assertEqual(tracker.update(status_err_reg, "", now=2.0)["inf.status"], "ERROR")

        status_err_phase = {
            "data": [{
                "id": "org/Model",
                "loom": {"registration": "ready", "status": {"phase": "failed", "active_requests": 0}},
            }]
        }
        self.assertEqual(tracker.update(status_err_phase, "", now=3.0)["inf.status"], "ERROR")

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
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.42", port))]
            if host == "dock-v6.local":
                return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2001:db8::42", port, 0, 0))]
            raise socket.gaierror("unknown host")

        with mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo), mock.patch(
            "urllib.request.urlopen", side_effect=fake_urlopen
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
            self.assertEqual(req_https.full_url, "https://dock.local:8443/api/v1/metrics")
            self.assertEqual(req_https.get_header("Host"), "dock.local:8443")
            self.assertEqual(req_https.get_header("Authorization"), "Bearer tls-tok")

            # HTTPS with default port 443 -> Host header omits :443
            p_https_def = agent.DockPoster("https://dock.local:443")
            p_https_def.push({"host.cpu_pct": 16.0})
            req_https_def = seen_requests[-1]
            self.assertEqual(req_https_def.full_url, "https://dock.local:443/api/v1/metrics")
            self.assertEqual(req_https_def.get_header("Host"), "dock.local")

            # HTTP resolving to IPv6 address -> brackets IPv6 in target_url
            p_v6 = agent.DockPoster("http://dock-v6.local:8080")
            p_v6.push({"host.cpu_pct": 20.0})
            req_v6 = seen_requests[-1]
            self.assertEqual(req_v6.full_url, "http://[2001:db8::42]:8080/api/v1/metrics")
            self.assertEqual(req_v6.get_header("Host"), "dock-v6.local:8080")

            # Direct IPv6 literal URL -> no DNS lookup, brackets preserved
            p_v6_lit = agent.DockPoster("http://[::1]:9000")
            p_v6_lit.push({"host.cpu_pct": 21.0})
            req_v6_lit = seen_requests[-1]
            self.assertEqual(req_v6_lit.full_url, "http://[::1]:9000/api/v1/metrics")
            self.assertEqual(req_v6_lit.get_header("Host"), "[::1]:9000")

    def test_dock_poster_failover_and_primary_retry_after_60s(self):
        poster = agent.DockPoster("http://primary.local", fallback="http://192.168.1.99")
        primary_up = False
        attempted = []

        def fake_post_url(base_url, body):
            attempted.append(base_url)
            if base_url == "http://primary.local" and not primary_up:
                raise TimeoutError("mDNS timeout")
            return {"ok": True}

        now_val = [100.0]
        with mock.patch.object(poster, "_post_url", side_effect=fake_post_url), mock.patch(
            "time.monotonic", side_effect=lambda: now_val[0]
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
                return "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/disk6s1 1000 100 10485760 1% /Volumes/Moloch\n"
            if cmd[:2] == ["top", "-l"]:
                return "CPU usage: 90.0% user, 5.0% sys, 5.0% idle\nCPU usage: 10.0% user, 2.5% sys, 87.5% idle\n"
            return ""

        mono_ticks = iter([5.0, 9.5])  # 5.0 < topology_refresh_s=15.0; 9.5 after subprocesses/HTTP
        captured_loom_now = []

        def fake_loom_update(st, prom, now):
            captured_loom_now.append(now)
            return {}

        with mock.patch.object(agent, "_run", side_effect=fake_run), mock.patch.object(
            agent, "_http_get_text", return_value=None
        ), mock.patch("time.monotonic", side_effect=lambda: next(mono_ticks)):
            collector = agent.CinderDockCollector(cinder_stat_bin=None, loom_url="http://127.0.0.1:18080")
            with mock.patch.object(collector._loom, "update", side_effect=fake_loom_update):
                m = collector.sample()

        # First sample refreshed topology even though monotonic()=5.0 < 15.0
        self.assertIn(["system_profiler", "SPThunderboltDataType"], calls)
        self.assertIn(["system_profiler", "SPPCIDataType"], calls)
        self.assertIn(["df", "-Pk"], calls)
        self.assertIn(["top", "-l", "2", "-n", "0", "-s", "0"], calls)
        self.assertEqual(m["host.cpu_pct"], 12.5)
        self.assertEqual(m["host.disk_name"], "Moloch")
        self.assertEqual(captured_loom_now, [9.5])


if __name__ == "__main__":
    unittest.main()
