use std::env;
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

const DEFAULT_SOCKET_PATH: &str = "/tmp/macrdnad.sock";
const MAX_STAT_STDOUT_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DaemonTelemetry {
    pub product_name: String,
    pub pci_id: String,
    pub gfx_target: String,
    pub gpu_temp_c: Option<f64>,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub dart_used_bytes: u64,
    pub dart_pool_bytes: u64,
    pub active_clients: u32,
    pub socket_path: String,
}

pub fn resolve_socket_path(
    cli_override: Option<&str>,
    macrdna_env: Option<&str>,
    cinder_env: Option<&str>,
) -> String {
    for candidate in [cli_override, macrdna_env, cinder_env]
        .into_iter()
        .flatten()
    {
        let trimmed = candidate.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    DEFAULT_SOCKET_PATH.to_string()
}

pub fn default_macrdna_socket(cli_override: Option<&str>) -> String {
    let macrdna_env = env::var("MACRDNA_SOCKET").ok();
    let cinder_env = env::var("CINDER_SOCKET").ok();
    resolve_socket_path(cli_override, macrdna_env.as_deref(), cinder_env.as_deref())
}

fn is_executable_file(path: &Path) -> bool {
    match fs::metadata(path) {
        Ok(meta) => meta.is_file() && (meta.permissions().mode() & 0o111) != 0,
        Err(_) => false,
    }
}

pub fn find_macrdna_stat() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(home) = env::var("MACRDNA_HOME") {
        let h = home.trim_end_matches('/');
        if !h.is_empty() {
            candidates.push(PathBuf::from(h).join("bin/macrdna-stat"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        let h = home.trim_end_matches('/');
        if !h.is_empty() {
            candidates.push(PathBuf::from(h).join(".local/macrdna/bin/macrdna-stat"));
        }
    }
    candidates.push(PathBuf::from("/opt/macrdna/bin/macrdna-stat"));
    candidates.push(PathBuf::from(
        "/opt/homebrew/opt/macrdna/libexec/bin/macrdna-stat",
    ));
    candidates.push(PathBuf::from(
        "/usr/local/opt/macrdna/libexec/bin/macrdna-stat",
    ));

    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            candidates.push(dir.join("macrdna-stat"));
        }
    }

    candidates.into_iter().find(|p| is_executable_file(p))
}

pub fn parse_macrdna_stat_json(json: &str, socket_path: &str) -> Result<DaemonTelemetry, String> {
    let val: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("invalid macrdna-stat JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "macrdna-stat output is not a JSON object".to_string())?;
    if obj.get("ok").and_then(serde_json::Value::as_bool) != Some(true) {
        return Err("macrdna-stat reported ok != true".to_string());
    }

    let product_name = obj
        .get("product_name")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let pci_id = obj
        .get("pci_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let gfx_target = obj
        .get("gfx_target")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let gpu_temp_c = obj
        .get("gpu_temp_c")
        .and_then(serde_json::Value::as_f64)
        .filter(|t| t.is_finite());

    let vram_used_raw = obj
        .get("vram_used_bytes")
        .and_then(serde_json::Value::as_u64);
    let vram_total_raw = obj
        .get("vram_total_bytes")
        .and_then(serde_json::Value::as_u64)
        .filter(|t| *t > 0);
    let (vram_used_bytes, vram_total_bytes) = match (vram_used_raw, vram_total_raw) {
        (Some(used), Some(total)) => (Some(used), Some(total)),
        _ => (None, None),
    };

    let dart_used_bytes = obj
        .get("dart_used_bytes")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let dart_pool_bytes = obj
        .get("dart_pool_bytes")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let active_clients = obj
        .get("active_clients")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0);

    Ok(DaemonTelemetry {
        product_name,
        pci_id,
        gfx_target,
        gpu_temp_c,
        vram_used_bytes,
        vram_total_bytes,
        dart_used_bytes,
        dart_pool_bytes,
        active_clients,
        socket_path: socket_path.to_string(),
    })
}

pub fn probe_macrdnad(socket_path: &str, timeout: Duration) -> Option<DaemonTelemetry> {
    let bin = find_macrdna_stat()?;
    let mut child = Command::new(bin)
        .args(["--socket", socket_path, "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    }?;

    if !status.success() {
        return None;
    }

    let stdout = child.stdout.take()?;
    let mut buf = Vec::new();
    let _ = stdout
        .take(MAX_STAT_STDOUT_BYTES as u64)
        .read_to_end(&mut buf);
    let text = String::from_utf8(buf).ok()?;
    parse_macrdna_stat_json(&text, socket_path).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_macrdna_stat_json() {
        let raw = r#"{
            "ok": true,
            "product_name": "AMD Radeon AI PRO R9700",
            "pci_id": "1002:7551",
            "gfx_target": "gfx1201",
            "gpu_temp_c": 58.5,
            "vram_used_bytes": 1073741824,
            "vram_total_bytes": 34359738368,
            "dart_used_bytes": 67108864,
            "dart_pool_bytes": 2146435072,
            "active_clients": 2
        }"#;

        let tel = parse_macrdna_stat_json(raw, "/tmp/macrdnad.sock").unwrap();
        assert_eq!(tel.product_name, "AMD Radeon AI PRO R9700");
        assert_eq!(tel.pci_id, "1002:7551");
        assert_eq!(tel.gfx_target, "gfx1201");
        assert_eq!(tel.gpu_temp_c, Some(58.5));
        assert_eq!(tel.vram_used_bytes, Some(1073741824));
        assert_eq!(tel.vram_total_bytes, Some(34359738368));
        assert_eq!(tel.dart_used_bytes, 67108864);
        assert_eq!(tel.dart_pool_bytes, 2146435072);
        assert_eq!(tel.active_clients, 2);
        assert_eq!(tel.socket_path, "/tmp/macrdnad.sock");
    }

    #[test]
    fn rejects_not_ok_or_malformed_macrdna_stat_json() {
        assert!(parse_macrdna_stat_json(r#"{"ok": false}"#, "/tmp/macrdnad.sock").is_err());
        assert!(parse_macrdna_stat_json("not json", "/tmp/macrdnad.sock").is_err());
    }

    #[test]
    fn resolves_socket_path_precedence() {
        assert_eq!(
            resolve_socket_path(
                Some("/tmp/cli.sock"),
                Some("/tmp/macrdna.sock"),
                Some("/tmp/cinder.sock"),
            ),
            "/tmp/cli.sock"
        );
        assert_eq!(
            resolve_socket_path(None, Some("/tmp/macrdna.sock"), Some("/tmp/cinder.sock")),
            "/tmp/macrdna.sock"
        );
        assert_eq!(
            resolve_socket_path(Some(""), None, Some("/tmp/cinder.sock")),
            "/tmp/cinder.sock"
        );
        assert_eq!(resolve_socket_path(None, None, None), "/tmp/macrdnad.sock");
    }
}
