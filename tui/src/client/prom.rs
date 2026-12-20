use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ServerCounters {
    pub requests_total: u64,
    pub prompt_tokens_total: u64,
    pub output_tokens_total: u64,
    pub spec_drafted_total: u64,
    pub spec_accepted_total: u64,
    pub request_duration_seconds_sum: f64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct RouterCounters {
    pub loaded_models: u64,
    pub metal_reserved_bytes: u64,
    pub hip_reserved_bytes: u64,
    pub evictions_total: u64,
    pub cold_loads_total: u64,
    pub cold_load_seconds_sum: f64,
    pub load_failures_total: u64,
    pub crashes_total: u64,
    pub keep_awake_active: bool,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PromMetrics {
    pub server: ServerCounters,
    pub router: RouterCounters,
}

impl PromMetrics {
    /// Parses Prometheus 0.0.4 text exposition lines, ignoring comments and blank lines.
    pub fn parse(text: &str) -> Self {
        let mut out = Self::default();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((metric_part, val_str)) = split_metric_and_value(line) else {
                continue;
            };
            let (name, labels) = split_name_and_labels(metric_part);
            let Ok(val_f64) = val_str.parse::<f64>() else {
                continue;
            };
            if !val_f64.is_finite() {
                continue;
            }
            let val_u64 = if val_f64 >= 0.0 {
                val_f64.round() as u64
            } else {
                0
            };

            match name {
                "cinder_serve_requests_total" => out.server.requests_total = val_u64,
                "cinder_serve_prompt_tokens_total" => out.server.prompt_tokens_total = val_u64,
                "cinder_serve_output_tokens_total" => out.server.output_tokens_total = val_u64,
                "cinder_serve_spec_drafted_total" => out.server.spec_drafted_total = val_u64,
                "cinder_serve_spec_accepted_total" => out.server.spec_accepted_total = val_u64,
                "cinder_serve_request_duration_seconds_sum" => {
                    out.server.request_duration_seconds_sum = val_f64.max(0.0);
                }
                "cinder_router_loaded_models" => out.router.loaded_models = val_u64,
                "cinder_router_reserved_bytes" => {
                    if labels_contain(labels, "device", "metal") {
                        out.router.metal_reserved_bytes = val_u64;
                    } else if labels_contain(labels, "device", "hip") {
                        out.router.hip_reserved_bytes = val_u64;
                    }
                }
                "cinder_router_evictions_total" => out.router.evictions_total = val_u64,
                "cinder_router_cold_loads_total" => out.router.cold_loads_total = val_u64,
                "cinder_router_cold_load_seconds_sum" => {
                    out.router.cold_load_seconds_sum = val_f64.max(0.0);
                }
                "cinder_router_load_failures_total" => out.router.load_failures_total = val_u64,
                "cinder_router_crashes_total" => out.router.crashes_total = val_u64,
                "cinder_router_keep_awake_active" => out.router.keep_awake_active = val_u64 != 0,
                _ => {}
            }
        }
        out
    }
}

fn split_metric_and_value(line: &str) -> Option<(&str, &str)> {
    if let Some(brace_start) = line.find('{') {
        let brace_end = line[brace_start..].find('}')? + brace_start;
        let metric_part = line[..=brace_end].trim();
        let rest = line[brace_end + 1..].trim();
        let val_str = rest.split_whitespace().next()?;
        Some((metric_part, val_str))
    } else {
        let mut parts = line.split_whitespace();
        let metric_part = parts.next()?;
        let val_str = parts.next()?;
        Some((metric_part, val_str))
    }
}

fn split_name_and_labels(metric: &str) -> (&str, &str) {
    if let Some(idx) = metric.find('{') {
        let name = metric[..idx].trim();
        let labels = metric[idx + 1..].trim_end_matches('}');
        (name, labels)
    } else {
        (metric, "")
    }
}

fn labels_contain(labels: &str, key: &str, expected: &str) -> bool {
    let needle_dq = format!("{key}=\"{expected}\"");
    let needle_sq = format!("{key}='{expected}'");
    labels.split(',').any(|part| {
        let p = part.trim();
        p == needle_dq || p == needle_sq
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ThroughputRates {
    pub decode_tok_s: f64,
    pub prompt_tok_s: f64,
    pub spec_accept_pct: Option<f64>,
}

#[derive(Debug, Clone)]
struct PrevSample {
    identity: String,
    at: Instant,
    counters: ServerCounters,
}

/// Computes instantaneous token throughput rates with counter-reset & identity-switch safety.
#[derive(Debug, Default)]
pub struct RateTracker {
    prev: Option<PrevSample>,
}

impl RateTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.prev = None;
    }

    pub fn update(
        &mut self,
        identity: &str,
        counters: &ServerCounters,
        now: Instant,
    ) -> ThroughputRates {
        let spec_fallback = if counters.spec_drafted_total > 0 {
            Some(
                (100.0 * counters.spec_accepted_total as f64 / counters.spec_drafted_total as f64)
                    .clamp(0.0, 100.0),
            )
        } else {
            None
        };

        let rates = match &self.prev {
            Some(prev)
                if prev.identity == identity
                    && now > prev.at
                    && counters.output_tokens_total >= prev.counters.output_tokens_total
                    && counters.prompt_tokens_total >= prev.counters.prompt_tokens_total
                    && counters.spec_drafted_total >= prev.counters.spec_drafted_total
                    && counters.spec_accepted_total >= prev.counters.spec_accepted_total =>
            {
                let dt = now.duration_since(prev.at).as_secs_f64();
                let d_out = counters.output_tokens_total - prev.counters.output_tokens_total;
                let d_prompt = counters.prompt_tokens_total - prev.counters.prompt_tokens_total;
                let d_drafted = counters.spec_drafted_total - prev.counters.spec_drafted_total;
                let d_accepted = counters.spec_accepted_total - prev.counters.spec_accepted_total;

                let spec_accept_pct = if d_drafted > 0 {
                    Some((100.0 * d_accepted as f64 / d_drafted as f64).clamp(0.0, 100.0))
                } else {
                    spec_fallback
                };

                ThroughputRates {
                    decode_tok_s: if dt > 0.0 { d_out as f64 / dt } else { 0.0 },
                    prompt_tok_s: if dt > 0.0 { d_prompt as f64 / dt } else { 0.0 },
                    spec_accept_pct,
                }
            }
            _ => ThroughputRates {
                decode_tok_s: 0.0,
                prompt_tok_s: 0.0,
                spec_accept_pct: spec_fallback,
            },
        };

        self.prev = Some(PrevSample {
            identity: identity.to_string(),
            at: now,
            counters: counters.clone(),
        });

        rates
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn parses_prometheus_exposition_with_comments_and_labels() {
        let text = r#"
# HELP cinder_router_loaded_models Number of loaded models
# TYPE cinder_router_loaded_models gauge
cinder_router_loaded_models 2
cinder_router_reserved_bytes{device="metal"} 8589934592
cinder_router_reserved_bytes{device="hip"} 12884901888
cinder_router_evictions_total 3
cinder_router_cold_loads_total 5
cinder_router_cold_load_seconds_sum 14.25
cinder_router_load_failures_total 1
cinder_router_crashes_total 0
cinder_router_keep_awake_active 1

# Server counters
cinder_serve_requests_total 42
cinder_serve_prompt_tokens_total 12000
cinder_serve_output_tokens_total 1850
cinder_serve_spec_drafted_total 500
cinder_serve_spec_accepted_total 375
cinder_serve_request_duration_seconds_sum 18.75
"#;

        let parsed = PromMetrics::parse(text);
        assert_eq!(parsed.router.loaded_models, 2);
        assert_eq!(parsed.router.metal_reserved_bytes, 8589934592);
        assert_eq!(parsed.router.hip_reserved_bytes, 12884901888);
        assert_eq!(parsed.router.evictions_total, 3);
        assert_eq!(parsed.router.cold_loads_total, 5);
        assert!((parsed.router.cold_load_seconds_sum - 14.25).abs() < 1e-6);
        assert_eq!(parsed.router.load_failures_total, 1);
        assert_eq!(parsed.router.crashes_total, 0);
        assert!(parsed.router.keep_awake_active);

        assert_eq!(parsed.server.requests_total, 42);
        assert_eq!(parsed.server.prompt_tokens_total, 12000);
        assert_eq!(parsed.server.output_tokens_total, 1850);
        assert_eq!(parsed.server.spec_drafted_total, 500);
        assert_eq!(parsed.server.spec_accepted_total, 375);
        assert!((parsed.server.request_duration_seconds_sum - 18.75).abs() < 1e-6);
    }

    #[test]
    fn rate_tracker_computes_deltas_and_handles_resets_and_identity_switches() {
        let mut tracker = RateTracker::new();
        let t0 = Instant::now();

        let s0 = ServerCounters {
            requests_total: 1,
            prompt_tokens_total: 100,
            output_tokens_total: 20,
            spec_drafted_total: 0,
            spec_accepted_total: 0,
            request_duration_seconds_sum: 0.5,
        };
        let r0 = tracker.update("qwen3", &s0, t0);
        assert_eq!(r0.decode_tok_s, 0.0);
        assert_eq!(r0.prompt_tok_s, 0.0);
        assert_eq!(r0.spec_accept_pct, None);

        let t1 = t0 + Duration::from_secs(2);
        let s1 = ServerCounters {
            requests_total: 3,
            prompt_tokens_total: 2100,
            output_tokens_total: 160,
            spec_drafted_total: 80,
            spec_accepted_total: 60,
            request_duration_seconds_sum: 2.5,
        };
        let r1 = tracker.update("qwen3", &s1, t1);
        assert!((r1.decode_tok_s - 70.0).abs() < 1e-6);
        assert!((r1.prompt_tok_s - 1000.0).abs() < 1e-6);
        assert!((r1.spec_accept_pct.unwrap() - 75.0).abs() < 1e-6);

        // Idle interval: Δdrafted == 0 falls back to cumulative 60 / 80 = 75%
        let t2 = t1 + Duration::from_secs(1);
        let r2 = tracker.update("qwen3", &s1, t2);
        assert_eq!(r2.decode_tok_s, 0.0);
        assert_eq!(r2.prompt_tok_s, 0.0);
        assert!((r2.spec_accept_pct.unwrap() - 75.0).abs() < 1e-6);

        // Counter decrease (server restart): resets cleanly without underflow
        let t3 = t2 + Duration::from_secs(1);
        let s_restart = ServerCounters {
            requests_total: 1,
            prompt_tokens_total: 50,
            output_tokens_total: 10,
            spec_drafted_total: 10,
            spec_accepted_total: 5,
            request_duration_seconds_sum: 0.2,
        };
        let r3 = tracker.update("qwen3", &s_restart, t3);
        assert_eq!(r3.decode_tok_s, 0.0);
        assert_eq!(r3.prompt_tok_s, 0.0);
        assert!((r3.spec_accept_pct.unwrap() - 50.0).abs() < 1e-6);

        // Identity switch: resets cleanly
        let t4 = t3 + Duration::from_secs(1);
        let s_other = ServerCounters {
            requests_total: 10,
            prompt_tokens_total: 5000,
            output_tokens_total: 900,
            spec_drafted_total: 0,
            spec_accepted_total: 0,
            request_duration_seconds_sum: 10.0,
        };
        let r4 = tracker.update("gemma4", &s_other, t4);
        assert_eq!(r4.decode_tok_s, 0.0);
        assert_eq!(r4.prompt_tok_s, 0.0);
        assert_eq!(r4.spec_accept_pct, None);
    }
}
