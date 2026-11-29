#!/usr/bin/env python3
"""Unit tests for tools/cinder_dock_agent.py."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import cinder_dock_agent as agent


class CinderDockAgentTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
