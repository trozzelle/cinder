use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_cinder-tui")
}

fn read_request<S: Read>(stream: &mut S) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn write_http<S: Write>(stream: &mut S, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

#[test]
fn help_and_version_exit_zero() {
    let out1 = Command::new(bin_path()).arg("--help").output().unwrap();
    assert_eq!(out1.status.code(), Some(0));
    let s1 = String::from_utf8_lossy(&out1.stdout);
    assert!(s1.contains("cinder-tui"));
    assert!(s1.contains("top"));

    let out2 = Command::new(bin_path())
        .args(["top", "--help"])
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(0));
    let s2 = String::from_utf8_lossy(&out2.stdout);
    assert!(s2.contains("cinder top"));
    assert!(s2.contains("--hardware-only"));

    let out_unknown = Command::new(bin_path()).arg("bogus").output().unwrap();
    assert_eq!(out_unknown.status.code(), Some(2));
}

#[test]
fn hardware_only_once_and_json() {
    let out_once = Command::new(bin_path())
        .args(["top", "--once", "--hardware-only", "--ascii"])
        .output()
        .unwrap();
    assert_eq!(out_once.status.code(), Some(0));
    let txt = String::from_utf8_lossy(&out_once.stdout);
    assert!(txt.contains("Apple Silicon UMA"));
    assert!(txt.contains("LOCAL HW"));

    let out_json = Command::new(bin_path())
        .args(["top", "--json", "--hardware-only"])
        .output()
        .unwrap();
    assert_eq!(out_json.status.code(), Some(0));
    let v: serde_json::Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(v["mode"], "hardware-only");
    assert!(v["hardware"].get("uma").is_some());
    #[cfg(target_os = "macos")]
    assert!(v["hardware"]["uma"]["total_bytes"].as_u64().unwrap_or(0) > 0);
}

#[test]
fn mock_tcp_router_once_json_and_auth_failure() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut conn, _)) => {
                    let _ = conn.set_nonblocking(false);
                    let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
                    let req = read_request(&mut conn);
                    let first_line = req.lines().next().unwrap_or("");
                    let target = first_line.split_whitespace().nth(1).unwrap_or("/");
                    let auth_ok = req
                        .lines()
                        .any(|l| l.eq_ignore_ascii_case("authorization: Bearer secret"));
                    if !auth_ok {
                        write_http(
                            &mut conn,
                            "401 Unauthorized",
                            "application/json",
                            r#"{"error":{"code":"unauthorized","message":"invalid token"}}"#,
                        );
                        continue;
                    }
                    match target {
                        "/v1/status" => write_http(
                            &mut conn,
                            "200 OK",
                            "application/json",
                            r#"{
                                "status":"ok",
                                "mode":"router",
                                "auto_policy":"lru",
                                "keep_awake_active":true,
                                "hardware":{
                                    "host_ram_bytes":137438953472,
                                    "metal_budget_bytes":103079215104,
                                    "metal_reserved_bytes":8589934592,
                                    "pinned_metal_bytes":0,
                                    "hip_available":false,
                                    "hip_budget_bytes":0,
                                    "hip_reserved_bytes":0,
                                    "pinned_hip_bytes":0,
                                    "loaded_count":1,
                                    "max_loaded":4
                                },
                                "models":[
                                    {"id":"m1","state":"ready","pinned":false,"draining":false,"active_requests":1,"port":49152,"pid":1001,"metal_reserved_bytes":8589934592,"hip_reserved_bytes":0,"mode":"single-metal","context_length":32768}
                                ]
                            }"#,
                        ),
                        "/metrics" => write_http(
                            &mut conn,
                            "200 OK",
                            "text/plain",
                            "cinder_router_loaded_models 1\ncinder_router_cold_loads_total 2\n",
                        ),
                        "/v1/status?model=m1" => write_http(
                            &mut conn,
                            "200 OK",
                            "application/json",
                            r#"{
                                "object":"list",
                                "data":[{
                                    "id":"m1",
                                    "cinder":{
                                        "registration":"ready",
                                        "mode":"single-metal",
                                        "status":{"phase":"active","active_requests":1,"queued_requests":0},
                                        "kv_pool":{"block_size":16,"total_blocks":256,"used_blocks":64,"warm_blocks":32,"free_blocks":160,"kv_type_k":"q8_0","kv_type_v":"q8_0"}
                                    }
                                }]
                            }"#,
                        ),
                        "/metrics?model=m1" => write_http(
                            &mut conn,
                            "200 OK",
                            "text/plain",
                            "cinder_serve_requests_total 9\ncinder_serve_output_tokens_total 300\n",
                        ),
                        "/slots?model=m1" => write_http(
                            &mut conn,
                            "200 OK",
                            "application/json",
                            r#"[{"id":0,"is_processing":true,"n_ctx":32768,"id_task":5,"n_past":512,"n_decoded":64,"has_snapshot":false,"snapshot_tokens":0}]"#,
                        ),
                        _ => write_http(&mut conn, "404 Not Found", "application/json", "{}"),
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let url = format!("http://127.0.0.1:{port}");

    let out_once = Command::new(bin_path())
        .args([
            "top",
            "--url",
            &url,
            "--api-key",
            "secret",
            "--once",
            "--ascii",
        ])
        .output()
        .unwrap();
    assert_eq!(out_once.status.code(), Some(0));
    let txt = String::from_utf8_lossy(&out_once.stdout);
    assert!(txt.contains("ROUTER"));
    assert!(txt.contains("m1"));
    assert!(txt.contains("64/256"));

    let out_json = Command::new(bin_path())
        .args(["top", "--url", &url, "--api-key", "secret", "--json"])
        .output()
        .unwrap();
    assert_eq!(out_json.status.code(), Some(0));
    let v: serde_json::Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(v["connected"], true);
    assert_eq!(v["mode"], "router");
    assert_eq!(v["router"]["selected_model"], "m1");
    assert_eq!(v["router"]["child_status"]["kv_pool"]["used_blocks"], 64);
    assert_eq!(v["router"]["child_slots"][0]["n_decoded"], 64);
    assert!(!String::from_utf8_lossy(&out_json.stdout).contains("secret"));

    let out_bad_auth = Command::new(bin_path())
        .args([
            "top",
            "--url",
            &url,
            "--api-key",
            "wrong-secret-key",
            "--once",
        ])
        .output()
        .unwrap();
    assert_eq!(out_bad_auth.status.code(), Some(1));
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out_bad_auth.stdout),
        String::from_utf8_lossy(&out_bad_auth.stderr)
    );
    assert!(combined.contains("AUTH ERROR") || combined.contains("Auth failed"));
    assert!(!combined.contains("wrong-secret-key"));

    stop.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(format!("127.0.0.1:{port}"));
    handle.join().unwrap();
}

#[test]
fn unreachable_closed_port_exits_one() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let out = Command::new(bin_path())
        .args([
            "top",
            "--url",
            &format!("http://127.0.0.1:{port}"),
            "--once",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn mock_unix_socket_server_json() {
    let sock_path = std::env::temp_dir().join(format!(
        "cinder-tui-e2e-{}-{:?}.sock",
        std::process::id(),
        thread::current().id()
    ));
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut conn, _)) => {
                    let _ = conn.set_nonblocking(false);
                    let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
                    let req = read_request(&mut conn);
                    let target = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    match target {
                        "/v1/status" => write_http(
                            &mut conn,
                            "200 OK",
                            "application/json",
                            r#"{
                                "object":"list",
                                "data":[{
                                    "id":"unix-model",
                                    "cinder":{
                                        "registration":"ready",
                                        "mode":"single-metal",
                                        "status":{"phase":"idle","active_requests":0,"queued_requests":0},
                                        "kv_pool":{"block_size":16,"total_blocks":128,"used_blocks":16,"warm_blocks":0,"free_blocks":112}
                                    }
                                }]
                            }"#,
                        ),
                        "/metrics" => write_http(
                            &mut conn,
                            "200 OK",
                            "text/plain",
                            "cinder_serve_requests_total 3\n",
                        ),
                        "/slots" => write_http(
                            &mut conn,
                            "200 OK",
                            "application/json",
                            r#"[{"id":0,"is_processing":false,"n_ctx":8192,"id_task":-1,"n_past":0,"n_decoded":0,"has_snapshot":false,"snapshot_tokens":0}]"#,
                        ),
                        _ => write_http(&mut conn, "404 Not Found", "application/json", "{}"),
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let url = format!("unix:{}", sock_path.display());
    let out = Command::new(bin_path())
        .args(["top", "--url", &url, "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["connected"], true);
    assert_eq!(v["mode"], "server");
    assert_eq!(v["server"]["status"]["model_id"], "unix-model");
    assert_eq!(v["server"]["slots"][0]["n_ctx"], 8192);

    stop.store(true, Ordering::Relaxed);
    let _ = UnixStream::connect(&sock_path);
    handle.join().unwrap();
    let _ = std::fs::remove_file(&sock_path);
}
