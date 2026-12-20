use std::env;

use crate::client::transport::Endpoint;
use crate::hardware::macrdna::resolve_socket_path;

use super::state::ActiveTab;

pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:18080";
pub const DEFAULT_INTERVAL_MS: u64 = 1000;
pub const MIN_INTERVAL_MS: u64 = 200;
pub const MAX_INTERVAL_MS: u64 = 60_000;

pub trait EnvLookup {
    fn get(&self, key: &str) -> Option<String>;
}

pub struct ProcessEnv;

impl EnvLookup for ProcessEnv {
    fn get(&self, key: &str) -> Option<String> {
        env::var(key).ok()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopOptions {
    pub endpoint: Endpoint,
    pub api_key: Option<String>,
    pub socket_path: String,
    pub interval_ms: u64,
    pub initial_model: Option<String>,
    pub initial_tab: ActiveTab,
    pub once: bool,
    pub json: bool,
    pub hardware_only: bool,
    pub no_color: bool,
    pub ascii: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopCliAction {
    Run(TopOptions),
    ShowHelp,
    ShowVersion,
}

pub fn top_help_text() -> &'static str {
    "\
USAGE:
  cinder top [OPTIONS]

OPTIONS:
  --url <URL>               Target server or router URL
                            (http://host:port, unix:/path, http+unix://...)
                            [env: CINDER_BASE_URL, CINDER_URL, default: http://127.0.0.1:18080]
  --api-key <KEY>           Bearer token for authenticated listeners [env: CINDER_API_KEY]
  --socket <PATH>           macrdnad Unix socket path
                            [env: MACRDNA_SOCKET, CINDER_SOCKET, default: /tmp/macrdnad.sock]
  --interval <MS>           Poll interval in ms (200..=60000) [default: 1000]
  --model <ID>              Initially selected model ID (router mode)
  --tab <NAME>              Initial tab: overview | slots | hardware [default: overview]
  --once                    Render one snapshot to stdout and exit
  --json                    Emit one JSON telemetry snapshot to stdout (implies --once)
  --hardware-only           Show local Apple Silicon UMA & macrdnad telemetry only
  --no-color                Disable ANSI colors [env: NO_COLOR]
  --ascii                   Use ASCII-only borders, bars, and sparklines
  -h, --help                Print help information
  -V, --version             Print version information

KEYBINDINGS:
  1 / 2 / 3                 Switch tabs (Overview / Slots & KV / Hardware & Health)
  Tab / Shift-Tab           Cycle tabs
  j / k or Up / Down        Select model (router mode)
  l / u / U                 Load / unload / force-unload selected model (with confirmation)
  m / R                     Release memory / reload router config (with confirmation)
  Space / + / - / r         Pause polling / step interval / force refresh
  ? / q / Esc               Toggle help / quit
"
}

fn take_flag_value(args: &[String], idx: &mut usize, flag: &str) -> Result<Option<String>, String> {
    let arg = &args[*idx];
    if arg == flag {
        *idx += 1;
        if *idx >= args.len() {
            return Err(format!("missing value for {flag}"));
        }
        return Ok(Some(args[*idx].clone()));
    }
    if let Some(rest) = arg.strip_prefix(flag) {
        if let Some(val) = rest.strip_prefix('=') {
            return Ok(Some(val.to_string()));
        }
    }
    Ok(None)
}

pub fn parse_top_args(args: &[String], env: &dyn EnvLookup) -> Result<TopCliAction, String> {
    let mut url_raw = env
        .get("CINDER_BASE_URL")
        .filter(|s| !s.trim().is_empty())
        .or_else(|| env.get("CINDER_URL").filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
    let mut api_key = env.get("CINDER_API_KEY").filter(|s| !s.is_empty());
    let mut socket_override: Option<String> = None;
    let mut interval_ms = DEFAULT_INTERVAL_MS;
    let mut initial_model: Option<String> = None;
    let mut initial_tab = ActiveTab::Overview;
    let mut once = false;
    let mut json = false;
    let mut hardware_only = false;
    let mut no_color = env.get("NO_COLOR").is_some_and(|v| !v.is_empty());
    let mut ascii = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-h" | "--help" => return Ok(TopCliAction::ShowHelp),
            "-V" | "--version" => return Ok(TopCliAction::ShowVersion),
            "--once" => once = true,
            "--json" => {
                json = true;
                once = true;
            }
            "--hardware-only" => hardware_only = true,
            "--no-color" => no_color = true,
            "--ascii" => ascii = true,
            _ => {
                if let Some(val) = take_flag_value(args, &mut i, "--url")? {
                    url_raw = val;
                } else if let Some(val) = take_flag_value(args, &mut i, "--api-key")? {
                    api_key = if val.is_empty() { None } else { Some(val) };
                } else if let Some(val) = take_flag_value(args, &mut i, "--socket")? {
                    socket_override = Some(val);
                } else if let Some(val) = take_flag_value(args, &mut i, "--interval")? {
                    let parsed: u64 = val
                        .parse()
                        .map_err(|_| format!("invalid --interval '{val}' (expected integer ms)"))?;
                    if !(MIN_INTERVAL_MS..=MAX_INTERVAL_MS).contains(&parsed) {
                        return Err(format!(
                            "--interval must be between {MIN_INTERVAL_MS} and {MAX_INTERVAL_MS} ms"
                        ));
                    }
                    interval_ms = parsed;
                } else if let Some(val) = take_flag_value(args, &mut i, "--model")? {
                    if val.trim().is_empty() {
                        return Err("--model must not be empty".to_string());
                    }
                    initial_model = Some(val);
                } else if let Some(val) = take_flag_value(args, &mut i, "--tab")? {
                    initial_tab = match val.to_ascii_lowercase().as_str() {
                        "overview" => ActiveTab::Overview,
                        "slots" | "kv" => ActiveTab::Slots,
                        "hardware" | "health" => ActiveTab::Hardware,
                        _ => {
                            return Err(format!(
                                "invalid --tab '{val}' (expected overview, slots, or hardware)"
                            ))
                        }
                    };
                } else if arg.starts_with('-') {
                    return Err(format!("unknown option '{arg}' (see 'cinder top --help')"));
                } else {
                    return Err(format!(
                        "unexpected positional argument '{arg}' (see 'cinder top --help')"
                    ));
                }
            }
        }
        i += 1;
    }

    let endpoint = Endpoint::parse(&url_raw)?;
    if let Some(ref k) = api_key {
        if k.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err("API key contains invalid control characters".to_string());
        }
    }

    let macrdna_env = env.get("MACRDNA_SOCKET");
    let cinder_env = env.get("CINDER_SOCKET");
    let socket_path = resolve_socket_path(
        socket_override.as_deref(),
        macrdna_env.as_deref(),
        cinder_env.as_deref(),
    );

    Ok(TopCliAction::Run(TopOptions {
        endpoint,
        api_key,
        socket_path,
        interval_ms,
        initial_model,
        initial_tab,
        once,
        json,
        hardware_only,
        no_color,
        ascii,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    struct MapEnv(HashMap<&'static str, &'static str>);

    impl EnvLookup for MapEnv {
        fn get(&self, key: &str) -> Option<String> {
            self.0.get(key).map(|s| (*s).to_string())
        }
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parses_defaults_and_env_overrides() {
        let empty = MapEnv(HashMap::new());
        let TopCliAction::Run(opts) = parse_top_args(&[], &empty).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(
            opts.endpoint,
            Endpoint::Tcp {
                host: "127.0.0.1".to_string(),
                port: 18080,
                base_path: String::new(),
            }
        );

        let mut legacy_env = HashMap::new();
        legacy_env.insert("CINDER_URL", "http://127.0.0.1:19000");
        let TopCliAction::Run(opts_legacy) = parse_top_args(&[], &MapEnv(legacy_env)).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(
            opts_legacy.endpoint.display_label(),
            "http://127.0.0.1:19000"
        );
        assert_eq!(opts.interval_ms, 1000);
        assert_eq!(opts.initial_tab, ActiveTab::Overview);
        assert!(!opts.once);
        assert!(!opts.json);
        assert!(!opts.no_color);
        assert_eq!(opts.socket_path, "/tmp/macrdnad.sock");

        let mut env_map = HashMap::new();
        env_map.insert("CINDER_BASE_URL", "http://localhost:9090");
        env_map.insert("CINDER_API_KEY", "env-secret");
        env_map.insert("MACRDNA_SOCKET", "/tmp/custom-rdna.sock");
        env_map.insert("NO_COLOR", "1");
        let env = MapEnv(env_map);
        let TopCliAction::Run(opts2) = parse_top_args(&[], &env).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(opts2.endpoint.display_label(), "http://localhost:9090");
        assert_eq!(opts2.api_key.as_deref(), Some("env-secret"));
        assert_eq!(opts2.socket_path, "/tmp/custom-rdna.sock");
        assert!(opts2.no_color);
    }

    #[test]
    fn parses_flags_and_rejects_invalid_values() {
        let empty = MapEnv(HashMap::new());
        let TopCliAction::Run(opts) = parse_top_args(
            &s(&[
                "--url=unix:/tmp/cinder.sock",
                "--json",
                "--tab",
                "slots",
                "--interval",
                "500",
                "--model",
                "qwen3",
                "--ascii",
                "--hardware-only",
            ]),
            &empty,
        )
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(
            opts.endpoint,
            Endpoint::Unix {
                socket_path: PathBuf::from("/tmp/cinder.sock"),
                base_path: String::new(),
            }
        );
        assert!(opts.json);
        assert!(opts.once);
        assert!(opts.ascii);
        assert!(opts.hardware_only);
        assert_eq!(opts.initial_tab, ActiveTab::Slots);
        assert_eq!(opts.interval_ms, 500);
        assert_eq!(opts.initial_model.as_deref(), Some("qwen3"));

        assert!(parse_top_args(&s(&["--interval", "50"]), &empty).is_err());
        assert!(parse_top_args(&s(&["--interval", "70000"]), &empty).is_err());
        assert!(parse_top_args(&s(&["--tab", "bogus"]), &empty).is_err());
        assert!(parse_top_args(&s(&["--unknown"]), &empty).is_err());
        assert_eq!(
            parse_top_args(&s(&["--help"]), &empty).unwrap(),
            TopCliAction::ShowHelp
        );
        assert_eq!(
            parse_top_args(&s(&["--version"]), &empty).unwrap(),
            TopCliAction::ShowVersion
        );
    }
}
