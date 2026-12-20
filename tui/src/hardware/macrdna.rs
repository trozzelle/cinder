use std::env;
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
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

fn is_executable_file(path: &Path) -> bool {
    match fs::metadata(path) {
        Ok(meta) => meta.is_file() && (meta.permissions().mode() & 0o111) != 0,
        Err(_) => false,
    }
}

static MACRDNA_STAT_BIN: OnceLock<Option<PathBuf>> = OnceLock::new();

fn resolve_prefix_stat_cmd(program: &str, args: &[&str]) -> Option<PathBuf> {
    let out = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8(out.stdout).ok()?;
    let prefix = raw.trim().trim_end_matches('/');
    if prefix.is_empty() {
        return None;
    }
    Some(PathBuf::from(prefix).join("bin/macrdna-stat"))
}

fn resolve_macrdna_stat_with<FEnv, FPkg, FSdk>(
    env_get: FEnv,
    pkg_config_prefix: FPkg,
    macrdna_sdk_prefix: FSdk,
) -> Option<PathBuf>
where
    FEnv: Fn(&str) -> Option<std::ffi::OsString>,
    FPkg: FnOnce() -> Option<PathBuf>,
    FSdk: FnOnce() -> Option<PathBuf>,
{
    if let Some(bin) = env_get("CINDER_MACRDNA_STAT_BIN") {
        let p = PathBuf::from(bin);
        if !p.as_os_str().is_empty() && is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(home) = env_get("MACRDNA_HOME") {
        let h = home.to_string_lossy();
        let trimmed = h.trim_end_matches('/');
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed).join("bin/macrdna-stat");
            if is_executable_file(&p) {
                return Some(p);
            }
        }
    }
    if let Some(p) = pkg_config_prefix() {
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(p) = macrdna_sdk_prefix() {
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(home) = env_get("HOME") {
        let h = home.to_string_lossy();
        let trimmed = h.trim_end_matches('/');
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed).join(".local/macrdna/bin/macrdna-stat");
            if is_executable_file(&p) {
                return Some(p);
            }
        }
    }
    for fixed in [
        "/opt/macrdna/bin/macrdna-stat",
        "/opt/homebrew/opt/macrdna/libexec/bin/macrdna-stat",
        "/usr/local/opt/macrdna/libexec/bin/macrdna-stat",
    ] {
        let p = PathBuf::from(fixed);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    if let Some(path_var) = env_get("PATH") {
        for dir in env::split_paths(&path_var) {
            let p = dir.join("macrdna-stat");
            if is_executable_file(&p) {
                return Some(p);
            }
        }
    }
    None
}

pub fn find_macrdna_stat() -> Option<PathBuf> {
    MACRDNA_STAT_BIN
        .get_or_init(|| {
            resolve_macrdna_stat_with(
                |k| env::var_os(k),
                || resolve_prefix_stat_cmd("pkg-config", &["--variable=prefix", "macrdna-metal"]),
                || resolve_prefix_stat_cmd("macrdna", &["sdk", "prefix"]),
            )
        })
        .clone()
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

fn probe_macrdnad_cmd(
    mut cmd: Command,
    socket_path: &str,
    timeout: Duration,
) -> Option<DaemonTelemetry> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let stdout = child.stdout.take()?;
    let reader_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout
            .take(MAX_STAT_STDOUT_BYTES as u64)
            .read_to_end(&mut buf);
        buf
    });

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
    };

    let buf = reader_handle.join().ok()?;
    let status = status?;
    if !status.success() {
        return None;
    }

    let text = String::from_utf8(buf).ok()?;
    parse_macrdna_stat_json(&text, socket_path).ok()
}

pub fn probe_macrdnad(socket_path: &str, timeout: Duration) -> Option<DaemonTelemetry> {
    let bin = find_macrdna_stat()?;
    let mut cmd = Command::new(bin);
    cmd.args(["--socket", socket_path, "--json"]);
    probe_macrdnad_cmd(cmd, socket_path, timeout)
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

    #[test]
    fn large_stdout_over_32kib_drains_without_deadlock() {
        let mut cmd = Command::new("/usr/bin/awk");
        cmd.arg(
            r#"BEGIN { printf "{\"ok\":true,\"product_name\":\"R9700\",\"pad\":\""; for (i = 0; i < 40960; i++) printf "a"; printf "\"}" }"#,
        );
        let tel = probe_macrdnad_cmd(cmd, "/tmp/macrdnad.sock", Duration::from_secs(3))
            .expect("40 KiB stdout should drain concurrently without pipe deadlock");
        assert_eq!(tel.product_name, "R9700");
        assert_eq!(tel.socket_path, "/tmp/macrdnad.sock");
    }

    #[test]
    fn find_macrdna_stat_respects_sdk_lookup_precedence() {
        use std::ffi::OsString;
        let tmp = std::env::temp_dir().join(format!(
            "cinder-tui-macrdna-lookup-{}-{:?}",
            std::process::id(),
            thread::current().id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let bin_override = tmp.join("override-stat");
        let sdk_home = tmp.join("sdk-home");
        let sdk_bin = sdk_home.join("bin/macrdna-stat");
        let pkg_bin = tmp.join("pkg/bin/macrdna-stat");
        let mac_bin = tmp.join("mac/bin/macrdna-stat");
        let path_dir = tmp.join("path-bin");
        let path_bin = path_dir.join("macrdna-stat");

        for p in [&bin_override, &sdk_bin, &pkg_bin, &mac_bin, &path_bin] {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "#!/bin/sh\nexit 0\n").unwrap();
            let mut perms = fs::metadata(p).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(p, perms).unwrap();
        }

        // CINDER_MACRDNA_STAT_BIN wins first.
        let found = resolve_macrdna_stat_with(
            |k| match k {
                "CINDER_MACRDNA_STAT_BIN" => Some(OsString::from(&bin_override)),
                "MACRDNA_HOME" => Some(OsString::from(&sdk_home)),
                "PATH" => Some(OsString::from(&path_dir)),
                _ => None,
            },
            || Some(pkg_bin.clone()),
            || Some(mac_bin.clone()),
        );
        assert_eq!(found, Some(bin_override));

        // MACRDNA_HOME wins over pkg-config / macrdna sdk / PATH.
        let found = resolve_macrdna_stat_with(
            |k| match k {
                "MACRDNA_HOME" => Some(OsString::from(&sdk_home)),
                "PATH" => Some(OsString::from(&path_dir)),
                _ => None,
            },
            || Some(pkg_bin.clone()),
            || Some(mac_bin.clone()),
        );
        assert_eq!(found, Some(sdk_bin));

        // pkg-config wins over macrdna sdk / PATH.
        let found = resolve_macrdna_stat_with(
            |k| match k {
                "PATH" => Some(OsString::from(&path_dir)),
                _ => None,
            },
            || Some(pkg_bin.clone()),
            || Some(mac_bin.clone()),
        );
        assert_eq!(found, Some(pkg_bin));

        // macrdna sdk wins over PATH.
        let found = resolve_macrdna_stat_with(
            |k| match k {
                "PATH" => Some(OsString::from(&path_dir)),
                _ => None,
            },
            || None,
            || Some(mac_bin.clone()),
        );
        assert_eq!(found, Some(mac_bin));

        let _ = fs::remove_dir_all(&tmp);
    }
}
