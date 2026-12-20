use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::transport::{
    percent_encode_query_value, Endpoint, HttpClient, HttpResponse, TransportError,
};

const DEFAULT_READ_TIMEOUT: Duration = Duration::from_millis(2500);
const DEFAULT_ACTION_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq)]
pub enum ParsedStatus {
    Router(Box<RouterStatus>),
    Server(Box<ServerStatus>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RouterStatus {
    pub status: String,
    pub mode: String,
    pub auto_policy: String,
    pub keep_awake_active: bool,
    pub hardware: RouterHardware,
    pub models: Vec<RouterModelSlot>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RouterHardware {
    pub host_ram_bytes: u64,
    pub metal_budget_bytes: u64,
    pub metal_reserved_bytes: u64,
    pub pinned_metal_bytes: u64,
    pub hip_available: bool,
    pub hip_budget_bytes: u64,
    pub hip_reserved_bytes: u64,
    pub pinned_hip_bytes: u64,
    pub loaded_count: u64,
    pub max_loaded: u64,
    pub daemon: Option<DaemonStatusJson>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DaemonStatusJson {
    pub online: bool,
    pub product_name: String,
    pub pci_id: String,
    pub gfx_target: String,
    pub active_clients: u32,
    pub gpu_temp_c: Option<f64>,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub dart_used_bytes: u64,
    pub dart_pool_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RouterModelSlot {
    pub id: String,
    pub state: String,
    pub pinned: bool,
    pub draining: bool,
    pub active_requests: u64,
    pub port: u16,
    pub pid: u32,
    pub metal_reserved_bytes: u64,
    pub hip_reserved_bytes: u64,
    pub mode: Option<String>,
    pub context_length: Option<u64>,
    pub reason: Option<String>,
    pub idle_remaining_ms: Option<u64>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ServerStatus {
    pub model_id: String,
    pub registration: String,
    pub mode: String,
    pub fit_reason: Option<String>,
    pub zero_copy: bool,
    pub vision: bool,
    pub video: bool,
    pub audio: bool,
    pub audio_vlm: bool,
    pub tts: bool,
    pub status: EngineRuntimeStatus,
    pub prefix_cache: PrefixCacheStats,
    pub batch: BatchStats,
    pub kv_pool: KvPoolStats,
    pub kv_swap: KvSwapStats,
    pub moe_cache: MoeCacheStats,
    pub layer_split_pipeline: Option<LayerSplitPipelineStats>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EngineRuntimeStatus {
    pub phase: String,
    pub active_requests: u64,
    pub queued_requests: u64,
    pub keep_awake_active: bool,
    pub watchdog_enabled: bool,
    pub watchdog_timeout_sec: u64,
    pub watchdog_tripped: bool,
    pub watchdog_trips_total: u64,
    pub watchdog_stall_ms: u64,
    pub watchdog_op: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct PrefixCacheStats {
    pub entries: u64,
    pub bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub saved_tokens: u64,
    pub disk_enabled: bool,
    pub disk_entries: u64,
    pub disk_bytes: u64,
    pub disk_hits: u64,
    pub disk_writes: u64,
    pub disk_bytes_written: u64,
    pub disk_evictions: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct BatchStats {
    pub batch_size: u64,
    pub max_batch_size: u64,
    pub decoding_slots: u64,
    pub prefilling_slots: u64,
    pub spec_mode_active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct KvPoolStats {
    pub block_size: u64,
    pub total_blocks: u64,
    pub initial_blocks: u64,
    pub max_blocks: u64,
    pub grow_count: u64,
    pub used_blocks: u64,
    pub warm_blocks: u64,
    pub free_blocks: u64,
    pub shared_block_hits: u64,
    pub block_evictions: u64,
    pub preemptions: u64,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub state_format: String,
    pub cached_state_format: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct KvSwapStats {
    pub disk_enabled: bool,
    pub ram_entries: u64,
    pub ram_bytes: u64,
    pub disk_entries: u64,
    pub disk_bytes: u64,
    pub disk_spills: u64,
    pub disk_restores: u64,
    pub disk_bytes_written: u64,
    pub disk_bytes_read: u64,
    pub prefetch_hits: u64,
    pub errors: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MoeCacheStats {
    pub enabled: bool,
    pub cold_tier: String,
    pub slots_per_layer: u64,
    pub total_experts: u64,
    pub n_cached_layers: u64,
    pub cache_vram_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub evictions: u64,
    pub cpu_cold_evals: u64,
    pub stream_bytes: u64,
    pub waves_total: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct LayerSplitPipelineStats {
    pub enabled: bool,
    pub microbatch_steps: u64,
    pub solo_attempts: u64,
    pub solo_hits: u64,
    pub solo_misses: u64,
    pub solo_rollbacks: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SlotInfo {
    pub id: u64,
    pub is_processing: bool,
    pub n_ctx: u64,
    pub id_task: i64,
    pub n_past: u64,
    pub n_decoded: u64,
    pub has_snapshot: bool,
    pub snapshot_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionOutcome {
    pub status: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApiError {
    Transport(TransportError),
    Unauthorized(String),
    ModelNotLoaded,
    Http {
        status: u16,
        code: Option<String>,
        message: String,
    },
    Decode(String),
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ApiError::Transport(e) => write!(f, "{e}"),
            ApiError::Unauthorized(msg) => write!(f, "unauthorized: {msg}"),
            ApiError::ModelNotLoaded => write!(f, "model is not loaded"),
            ApiError::Http {
                status,
                code,
                message,
            } => {
                if let Some(code) = code {
                    write!(f, "HTTP {status} ({code}): {message}")
                } else {
                    write!(f, "HTTP {status}: {message}")
                }
            }
            ApiError::Decode(msg) => write!(f, "decode error: {msg}"),
        }
    }
}

impl std::error::Error for ApiError {}

impl From<TransportError> for ApiError {
    fn from(value: TransportError) -> Self {
        ApiError::Transport(value)
    }
}

#[derive(Debug, Deserialize)]
struct ServerListEnvelope {
    #[serde(default)]
    object: String,
    #[serde(default)]
    data: Vec<ServerListEntry>,
}

#[derive(Debug, Deserialize)]
struct ServerListEntry {
    #[serde(default)]
    id: String,
    #[serde(default)]
    cinder: ServerCinderBody,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct ServerCinderBody {
    registration: String,
    mode: String,
    fit_reason: Option<String>,
    zero_copy: bool,
    vision: bool,
    video: bool,
    audio: bool,
    audio_vlm: bool,
    tts: bool,
    status: EngineRuntimeStatus,
    prefix_cache: PrefixCacheStats,
    batch: BatchStats,
    kv_pool: KvPoolStats,
    kv_swap: KvSwapStats,
    moe_cache: MoeCacheStats,
    layer_split_pipeline: Option<LayerSplitPipelineStats>,
}

impl ServerCinderBody {
    fn into_server_status(self, model_id: String) -> ServerStatus {
        ServerStatus {
            model_id,
            registration: self.registration,
            mode: self.mode,
            fit_reason: self.fit_reason,
            zero_copy: self.zero_copy,
            vision: self.vision,
            video: self.video,
            audio: self.audio,
            audio_vlm: self.audio_vlm,
            tts: self.tts,
            status: self.status,
            prefix_cache: self.prefix_cache,
            batch: self.batch,
            kv_pool: self.kv_pool,
            kv_swap: self.kv_swap,
            moe_cache: self.moe_cache,
            layer_split_pipeline: self.layer_split_pipeline,
        }
    }
}

pub fn parse_status_auto(json: &str) -> Result<ParsedStatus, String> {
    let val: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("invalid /v1/status JSON: {e}"))?;
    if val.get("mode").and_then(|v| v.as_str()) == Some("router") {
        let router: RouterStatus =
            serde_json::from_value(val).map_err(|e| format!("invalid router status: {e}"))?;
        return Ok(ParsedStatus::Router(Box::new(router)));
    }
    if val.get("object").and_then(|v| v.as_str()) == Some("list") {
        let srv = parse_server_status_value(val)?;
        return Ok(ParsedStatus::Server(Box::new(srv)));
    }
    Err("unrecognized /v1/status payload (expected mode='router' or object='list')".to_string())
}

fn parse_server_status(json: &str) -> Result<ServerStatus, String> {
    let val: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("invalid server status JSON: {e}"))?;
    parse_server_status_value(val)
}

fn parse_server_status_value(val: serde_json::Value) -> Result<ServerStatus, String> {
    let env: ServerListEnvelope =
        serde_json::from_value(val).map_err(|e| format!("invalid server status: {e}"))?;
    if env.object != "list" {
        return Err(format!("expected object='list', got '{}'", env.object));
    }
    let first = env
        .data
        .into_iter()
        .next()
        .ok_or_else(|| "server /v1/status 'data' array is empty".to_string())?;
    Ok(first.cinder.into_server_status(first.id))
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelope {
    error: Option<ErrorDetail>,
}

#[derive(Debug, Deserialize)]
struct ErrorDetail {
    code: Option<String>,
    message: Option<String>,
}

/// Extracts `(code, message)` from a Cinder JSON error response, falling back to body snippet.
pub fn parse_api_error_body(body: &[u8]) -> (Option<String>, String) {
    let text = String::from_utf8_lossy(body);
    if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(&text) {
        if let Some(detail) = env.error {
            let msg = detail
                .message
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| text.trim().to_string());
            return (detail.code, msg);
        }
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        (None, "empty error response".to_string())
    } else {
        (None, trimmed.chars().take(240).collect())
    }
}

fn map_error_response(resp: &HttpResponse, child_proxy: bool) -> ApiError {
    let (code, message) = parse_api_error_body(&resp.body);
    if resp.status == 401 || resp.status == 403 {
        return ApiError::Unauthorized(message);
    }
    if child_proxy && resp.status == 409 {
        return ApiError::ModelNotLoaded;
    }
    ApiError::Http {
        status: resp.status,
        code,
        message,
    }
}

#[derive(Debug, Clone)]
pub struct CinderApiClient {
    http: HttpClient,
}

impl CinderApiClient {
    pub fn new(http: HttpClient) -> Self {
        Self { http }
    }

    pub fn endpoint(&self) -> &Endpoint {
        self.http.endpoint()
    }

    pub fn fetch_status(&self) -> Result<ParsedStatus, ApiError> {
        let resp = self.http.get("/v1/status", DEFAULT_READ_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, false));
        }
        let text = String::from_utf8(resp.body)
            .map_err(|_| ApiError::Decode("non-UTF-8 /v1/status response".to_string()))?;
        parse_status_auto(&text).map_err(ApiError::Decode)
    }

    pub fn fetch_metrics(&self) -> Result<String, ApiError> {
        let resp = self.http.get("/metrics", DEFAULT_READ_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, false));
        }
        String::from_utf8(resp.body)
            .map_err(|_| ApiError::Decode("non-UTF-8 /metrics response".to_string()))
    }

    pub fn fetch_slots(&self) -> Result<Vec<SlotInfo>, ApiError> {
        let resp = self.http.get("/slots", DEFAULT_READ_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, false));
        }
        serde_json::from_slice::<Vec<SlotInfo>>(&resp.body)
            .map_err(|e| ApiError::Decode(format!("invalid /slots JSON: {e}")))
    }

    pub fn fetch_child_status(&self, model: &str) -> Result<ServerStatus, ApiError> {
        let path = format!("/v1/status?model={}", percent_encode_query_value(model));
        let resp = self.http.get(&path, DEFAULT_READ_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, true));
        }
        let text = String::from_utf8(resp.body)
            .map_err(|_| ApiError::Decode("non-UTF-8 child /v1/status response".to_string()))?;
        parse_server_status(&text).map_err(ApiError::Decode)
    }

    pub fn fetch_child_metrics(&self, model: &str) -> Result<String, ApiError> {
        let path = format!("/metrics?model={}", percent_encode_query_value(model));
        let resp = self.http.get(&path, DEFAULT_READ_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, true));
        }
        String::from_utf8(resp.body)
            .map_err(|_| ApiError::Decode("non-UTF-8 child /metrics response".to_string()))
    }

    pub fn fetch_child_slots(&self, model: &str) -> Result<Vec<SlotInfo>, ApiError> {
        let path = format!("/slots?model={}", percent_encode_query_value(model));
        let resp = self.http.get(&path, DEFAULT_READ_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, true));
        }
        serde_json::from_slice::<Vec<SlotInfo>>(&resp.body)
            .map_err(|e| ApiError::Decode(format!("invalid child /slots JSON: {e}")))
    }

    pub fn load_model(&self, model: &str) -> Result<ActionOutcome, ApiError> {
        let body = serde_json::json!({ "model": model }).to_string();
        let resp = self
            .http
            .post_json("/v1/models/load", &body, Duration::from_secs(120))?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, false));
        }
        let v: serde_json::Value = serde_json::from_slice(&resp.body)
            .map_err(|e| ApiError::Decode(format!("invalid load response: {e}")))?;
        let status = v
            .get("status")
            .and_then(|s| s.as_str())
            .unwrap_or("ready")
            .to_string();
        let cold = v
            .get("cold_load")
            .and_then(|b| b.as_bool())
            .unwrap_or(false);
        let evicted = v.get("evicted").and_then(|n| n.as_u64()).unwrap_or(0);
        let summary = if cold {
            format!("Loaded {model} (cold load, {evicted} evicted)")
        } else {
            format!("Model {model} is {status}")
        };
        Ok(ActionOutcome { status, summary })
    }

    pub fn unload_model(&self, model: &str, force: bool) -> Result<ActionOutcome, ApiError> {
        let body = serde_json::json!({ "model": model, "force": force }).to_string();
        let resp = self
            .http
            .post_json("/v1/models/unload", &body, DEFAULT_ACTION_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, false));
        }
        let v: serde_json::Value = serde_json::from_slice(&resp.body)
            .map_err(|e| ApiError::Decode(format!("invalid unload response: {e}")))?;
        let status = v
            .get("status")
            .and_then(|s| s.as_str())
            .unwrap_or("unloaded")
            .to_string();
        Ok(ActionOutcome {
            summary: format!(
                "{} {model}",
                if force { "Force-unloaded" } else { "Unloaded" }
            ),
            status,
        })
    }

    pub fn release_memory(
        &self,
        scope: Option<&str>,
        include_pinned: bool,
    ) -> Result<ActionOutcome, ApiError> {
        let body = match scope {
            Some(device) => serde_json::json!({
                "device": device,
                "include_pinned": include_pinned
            })
            .to_string(),
            None => "{}".to_string(),
        };
        let resp = self
            .http
            .post_json("/v1/memory/release", &body, DEFAULT_ACTION_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, false));
        }
        let v: serde_json::Value = serde_json::from_slice(&resp.body)
            .map_err(|e| ApiError::Decode(format!("invalid release response: {e}")))?;
        let status = v
            .get("status")
            .and_then(|s| s.as_str())
            .unwrap_or("ok")
            .to_string();
        let summary = if let Some(released) = v.get("released").and_then(|r| r.as_array()) {
            let skipped_busy = v
                .get("skipped_busy")
                .and_then(|a| a.as_array())
                .map_or(0, Vec::len);
            let skipped_pinned = v
                .get("skipped_pinned")
                .and_then(|a| a.as_array())
                .map_or(0, Vec::len);
            format!(
                "Released {} model(s) (busy: {skipped_busy}, pinned: {skipped_pinned})",
                released.len()
            )
        } else {
            format!("Memory release: {status}")
        };
        Ok(ActionOutcome { status, summary })
    }

    pub fn reload_router(&self) -> Result<ActionOutcome, ApiError> {
        let resp = self
            .http
            .post_json("/v1/router/reload", "{}", DEFAULT_ACTION_TIMEOUT)?;
        if resp.status != 200 {
            return Err(map_error_response(&resp, false));
        }
        let v: serde_json::Value = serde_json::from_slice(&resp.body)
            .map_err(|e| ApiError::Decode(format!("invalid reload response: {e}")))?;
        let status = v
            .get("status")
            .and_then(|s| s.as_str())
            .unwrap_or("reloaded")
            .to_string();
        let configured = v
            .get("configured_models")
            .and_then(|n| n.as_u64())
            .unwrap_or(0);
        Ok(ActionOutcome {
            status,
            summary: format!("Router reloaded ({configured} configured models)"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn parses_router_status_payload() {
        let raw = r#"{
            "status": "ok",
            "mode": "router",
            "auto_policy": "lru",
            "keep_awake_active": true,
            "hardware": {
                "host_ram_bytes": 137438953472,
                "metal_budget_bytes": 103079215104,
                "metal_reserved_bytes": 21474836480,
                "pinned_metal_bytes": 4294967296,
                "hip_available": true,
                "hip_budget_bytes": 32212254720,
                "hip_reserved_bytes": 12884901888,
                "pinned_hip_bytes": 0,
                "loaded_count": 2,
                "max_loaded": 4,
                "daemon": {
                    "online": true,
                    "product_name": "AMD Radeon AI PRO R9700",
                    "pci_id": "1002:7551",
                    "gfx_target": "gfx1201",
                    "active_clients": 1,
                    "gpu_temp_c": 61.5,
                    "vram_used_bytes": 12884901888,
                    "vram_total_bytes": 34359738368,
                    "dart_used_bytes": 134217728,
                    "dart_pool_bytes": 2146435072
                }
            },
            "models": [
                {
                    "id": "qwen3-32b-q4",
                    "state": "ready",
                    "pinned": true,
                    "draining": false,
                    "active_requests": 2,
                    "port": 49152,
                    "pid": 1234,
                    "metal_reserved_bytes": 8589934592,
                    "hip_reserved_bytes": 12884901888,
                    "mode": "layer-split",
                    "context_length": 32768,
                    "idle_remaining_ms": 240000
                },
                {
                    "id": "whisper-large-v3",
                    "state": "unloaded",
                    "pinned": false,
                    "draining": false,
                    "active_requests": 0,
                    "port": 0,
                    "pid": 0,
                    "metal_reserved_bytes": 0,
                    "hip_reserved_bytes": 0,
                    "last_error": "previous timeout"
                }
            ]
        }"#;

        match parse_status_auto(raw).unwrap() {
            ParsedStatus::Router(rt) => {
                assert_eq!(rt.mode, "router");
                assert_eq!(rt.auto_policy, "lru");
                assert!(rt.keep_awake_active);
                assert!(rt.hardware.hip_available);
                assert_eq!(rt.hardware.loaded_count, 2);
                assert_eq!(rt.hardware.daemon.as_ref().unwrap().gfx_target, "gfx1201");
                assert_eq!(rt.models.len(), 2);
                assert_eq!(rt.models[0].id, "qwen3-32b-q4");
                assert_eq!(rt.models[0].idle_remaining_ms, Some(240000));
                assert_eq!(rt.models[1].last_error.as_deref(), Some("previous timeout"));
            }
            ParsedStatus::Server(_) => panic!("expected router"),
        }
    }

    #[test]
    fn parses_single_server_status_and_slots() {
        let raw = r#"{
            "object": "list",
            "data": [{
                "id": "gemma4-26b-mlx4",
                "cinder": {
                    "registration": "ready",
                    "mode": "single-metal",
                    "fit_reason": "fits in Metal budget",
                    "zero_copy": true,
                    "vision": true,
                    "audio": false,
                    "tts": false,
                    "status": {
                        "phase": "active",
                        "active_requests": 1,
                        "queued_requests": 2,
                        "keep_awake_active": true,
                        "watchdog_enabled": true,
                        "watchdog_timeout_sec": 30,
                        "watchdog_tripped": false,
                        "watchdog_trips_total": 0,
                        "watchdog_stall_ms": 0,
                        "watchdog_op": "decode"
                    },
                    "prefix_cache": { "entries": 4, "bytes": 1048576, "hits": 12, "misses": 3, "saved_tokens": 4096 },
                    "batch": { "batch_size": 2, "max_batch_size": 8, "decoding_slots": 1, "prefilling_slots": 1, "spec_mode_active": true },
                    "kv_pool": {
                        "block_size": 16, "total_blocks": 512, "initial_blocks": 256, "max_blocks": 1024,
                        "grow_count": 2, "used_blocks": 200, "warm_blocks": 100, "free_blocks": 212,
                        "kv_type_k": "q8_0", "kv_type_v": "q8_0"
                    },
                    "kv_swap": { "disk_enabled": true, "ram_entries": 3, "ram_bytes": 4194304, "disk_entries": 1, "disk_bytes": 8388608 },
                    "moe_cache": { "enabled": true, "cold_tier": "ram", "slots_per_layer": 8, "total_experts": 64, "n_cached_layers": 28, "hits": 90, "misses": 10, "hit_rate": 0.9 },
                    "layer_split_pipeline": { "enabled": true, "microbatch_steps": 40, "solo_attempts": 5, "solo_hits": 4, "solo_misses": 1, "solo_rollbacks": 0 }
                }
            }]
        }"#;

        match parse_status_auto(raw).unwrap() {
            ParsedStatus::Server(srv) => {
                assert_eq!(srv.model_id, "gemma4-26b-mlx4");
                assert_eq!(srv.mode, "single-metal");
                assert!(srv.zero_copy);
                assert!(srv.vision);
                assert_eq!(srv.status.phase, "active");
                assert_eq!(srv.kv_pool.grow_count, 2);
                assert_eq!(srv.kv_pool.kv_type_k, "q8_0");
                assert!(srv.moe_cache.enabled);
                assert_eq!(srv.layer_split_pipeline.unwrap().solo_hits, 4);
            }
            ParsedStatus::Router(_) => panic!("expected server"),
        }

        let slots_raw = r#"[
            {"id": 0, "is_processing": true, "n_ctx": 32768, "id_task": 42, "n_past": 1024, "n_decoded": 128, "has_snapshot": true, "snapshot_tokens": 512},
            {"id": 1, "is_processing": false, "n_ctx": 32768, "id_task": -1, "n_past": 0, "n_decoded": 0, "has_snapshot": false, "snapshot_tokens": 0}
        ]"#;
        let slots: Vec<SlotInfo> = serde_json::from_str(slots_raw).unwrap();
        assert_eq!(slots.len(), 2);
        assert!(slots[0].is_processing);
        assert_eq!(slots[0].n_decoded, 128);
        assert!(!slots[1].is_processing);
    }

    #[test]
    fn extracts_error_code_and_maps_409_and_401() {
        let err_json = br#"{"error": {"code": "model_busy", "message": "cannot unload while requests are active"}}"#;
        let (code, msg) = parse_api_error_body(err_json);
        assert_eq!(code.as_deref(), Some("model_busy"));
        assert_eq!(msg, "cannot unload while requests are active");

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for idx in 0..2 {
                let (mut conn, _) = listener.accept().unwrap();
                let mut buf = [0u8; 512];
                let _ = conn.read(&mut buf);
                let resp = if idx == 0 {
                    "HTTP/1.1 409 Conflict\r\nContent-Type: application/json\r\nContent-Length: 60\r\n\r\n{\"error\":{\"code\":\"model_not_loaded\",\"message\":\"not loaded\"}}"
                } else {
                    "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 55\r\n\r\n{\"error\":{\"code\":\"unauthorized\",\"message\":\"bad token\"}}"
                };
                conn.write_all(resp.as_bytes()).unwrap();
            }
        });

        let ep = Endpoint::parse(&format!("http://127.0.0.1:{}", addr.port())).unwrap();
        let client = CinderApiClient::new(HttpClient::new(ep, None).unwrap());
        assert_eq!(
            client.fetch_child_status("qwen3").unwrap_err(),
            ApiError::ModelNotLoaded
        );
        assert_eq!(
            client.fetch_status().unwrap_err(),
            ApiError::Unauthorized("bad token".to_string())
        );
        handle.join().unwrap();
    }
}
