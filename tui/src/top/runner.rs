use std::io::{self, Stdout};
use std::panic;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossterm::cursor::{Hide, Show};
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

use crate::client::api::{ActionOutcome, ApiError, CinderApiClient, ParsedStatus};
use crate::client::prom::{
    PromMetrics, RateTracker, RouterCounters, ServerCounters, ThroughputRates,
};
use crate::client::transport::HttpClient;
use crate::hardware::macrdna::probe_macrdnad;
use crate::hardware::uma::probe_uma;

use super::cli::{parse_top_args, top_help_text, ProcessEnv, TopCliAction, TopOptions};
use super::state::{ActionCommand, AppState, ConnectionState, LocalHardware, PollPayload};
use super::ui::{render, render_once_text, RenderOpts};

const MACRDNA_PROBE_TIMEOUT: Duration = Duration::from_millis(1000);
const MAX_BACKOFF_MS: u64 = 15_000;

fn next_disconnect_backoff_ms(prev_backoff: Option<u64>, interval_ms: u64) -> u64 {
    prev_backoff
        .map(|b| b.saturating_mul(2).min(MAX_BACKOFF_MS))
        .unwrap_or_else(|| interval_ms.max(1000))
}

struct TerminalGuard {
    active: bool,
}

impl TerminalGuard {
    fn enter() -> io::Result<(Self, Terminal<CrosstermBackend<Stdout>>)> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen, Hide) {
            let _ = disable_raw_mode();
            return Err(err);
        }
        let backend = CrosstermBackend::new(stdout);
        let terminal = match Terminal::new(backend) {
            Ok(t) => t,
            Err(err) => {
                let mut out = io::stdout();
                let _ = execute!(out, Show, LeaveAlternateScreen);
                let _ = disable_raw_mode();
                return Err(err);
            }
        };

        let prev_hook = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            restore_terminal_best_effort();
            prev_hook(info);
        }));

        Ok((Self { active: true }, terminal))
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if self.active {
            restore_terminal_best_effort();
            self.active = false;
        }
    }
}

fn restore_terminal_best_effort() {
    let mut stdout = io::stdout();
    let _ = execute!(stdout, Show, LeaveAlternateScreen);
    let _ = disable_raw_mode();
}

#[derive(Debug)]
struct PollWake {
    shutdown: bool,
    force_now: bool,
    paused: bool,
    interval_ms: u64,
    selected_model: Option<String>,
}

fn probe_local_hardware(opts: &TopOptions, skip_daemon: bool) -> LocalHardware {
    if !opts.hardware_only && !opts.endpoint.is_local() {
        return LocalHardware::default();
    }
    let uma = probe_uma();
    let daemon = if skip_daemon {
        None
    } else {
        probe_macrdnad(&opts.socket_path, MACRDNA_PROBE_TIMEOUT)
    };
    LocalHardware { uma, daemon }
}

fn choose_router_target_model<'a>(
    models: &'a [crate::client::api::RouterModelSlot],
    selected_model: Option<&str>,
    initial_model: Option<&str>,
) -> Option<&'a crate::client::api::RouterModelSlot> {
    if let Some(sel) = selected_model {
        if let Some(m) = models.iter().find(|m| m.id == sel) {
            return Some(m);
        }
    }
    if let Some(init) = initial_model {
        if let Some(m) = models.iter().find(|m| m.id == init) {
            return Some(m);
        }
    }
    models
        .iter()
        .find(|m| m.state.eq_ignore_ascii_case("ready"))
        .or_else(|| models.first())
}

fn poll_once(
    opts: &TopOptions,
    api: &CinderApiClient,
    rate_tracker: &mut RateTracker,
    selected_model: Option<&str>,
    retry_in_ms: u64,
) -> PollPayload {
    if opts.hardware_only {
        let hardware = probe_local_hardware(opts, false);
        return PollPayload::HardwareOnly { hardware };
    }

    match api.fetch_status() {
        Ok(ParsedStatus::Router(rt)) => {
            let router_metrics = api
                .fetch_metrics()
                .map(|txt| PromMetrics::parse(&txt).router)
                .unwrap_or_else(|_| RouterCounters::default());

            let router_has_daemon = rt.hardware.daemon.as_ref().is_some_and(|d| d.online);
            let target_model = choose_router_target_model(
                &rt.models,
                selected_model,
                opts.initial_model.as_deref(),
            );
            let polled_model_id = target_model.map(|m| m.id.clone());

            let mut selected_child_status = None;
            let mut selected_child_metrics = None;
            let mut selected_child_slots = None;
            let mut child_not_loaded = false;
            let mut rates = ThroughputRates::default();

            if let Some(model) = target_model {
                if model.state.eq_ignore_ascii_case("ready") {
                    match api.fetch_child_status(&model.id) {
                        Ok(child_srv) => {
                            let child_metrics = api
                                .fetch_child_metrics(&model.id)
                                .map(|txt| PromMetrics::parse(&txt).server)
                                .unwrap_or_else(|_| ServerCounters::default());
                            let child_slots = api.fetch_child_slots(&model.id).ok();
                            rates = rate_tracker.update(&model.id, &child_metrics, Instant::now());
                            selected_child_status = Some(Box::new(child_srv));
                            selected_child_metrics = Some(child_metrics);
                            selected_child_slots = child_slots;
                        }
                        Err(ApiError::ModelNotLoaded) => {
                            child_not_loaded = true;
                            rate_tracker.reset();
                        }
                        Err(_) => {
                            rate_tracker.reset();
                        }
                    }
                } else {
                    rate_tracker.reset();
                }
            } else {
                rate_tracker.reset();
            }

            let hardware = probe_local_hardware(opts, router_has_daemon);
            PollPayload::ConnectedRouter {
                status: rt,
                router_metrics,
                polled_model_id,
                selected_child_status,
                selected_child_metrics,
                selected_child_slots,
                child_not_loaded,
                rates,
                hardware,
            }
        }
        Ok(ParsedStatus::Server(srv)) => {
            let metrics = api
                .fetch_metrics()
                .map(|txt| PromMetrics::parse(&txt).server)
                .unwrap_or_else(|_| ServerCounters::default());
            let slots = api.fetch_slots().unwrap_or_default();
            let rates = rate_tracker.update(&srv.model_id, &metrics, Instant::now());
            let hardware = probe_local_hardware(opts, false);
            PollPayload::ConnectedServer {
                status: srv,
                metrics,
                slots,
                rates,
                hardware,
            }
        }
        Err(ApiError::Unauthorized(message)) => {
            rate_tracker.reset();
            let hardware = probe_local_hardware(opts, false);
            PollPayload::AuthFailed { message, hardware }
        }
        Err(err) => {
            rate_tracker.reset();
            let hardware = probe_local_hardware(opts, false);
            PollPayload::Disconnected {
                error: err.to_string(),
                retry_in_ms,
                hardware,
            }
        }
    }
}

fn execute_action(api: &CinderApiClient, cmd: &ActionCommand) -> Result<ActionOutcome, ApiError> {
    match cmd {
        ActionCommand::LoadModel { model } => api.load_model(model),
        ActionCommand::UnloadModel { model, force } => api.unload_model(model, *force),
        ActionCommand::ReleaseMemory {
            scope,
            include_pinned,
        } => api.release_memory(scope.as_deref(), *include_pinned),
        ActionCommand::ReloadRouter => api.reload_router(),
        ActionCommand::RefreshNow => Ok(ActionOutcome {
            status: "ok".to_string(),
            summary: "Refreshed".to_string(),
        }),
    }
}

fn run_once(opts: &TopOptions, api: CinderApiClient) -> i32 {
    let mut state = AppState::new(
        api.endpoint().display_label(),
        opts.socket_path.clone(),
        api.endpoint().is_local(),
        opts.initial_tab,
        opts.interval_ms,
        opts.initial_model.clone(),
        opts.hardware_only,
    );
    let mut tracker = RateTracker::new();
    let payload = poll_once(
        opts,
        &api,
        &mut tracker,
        opts.initial_model.as_deref(),
        opts.interval_ms.max(1000),
    );
    state.apply_poll_update(payload, Instant::now());

    if opts.json {
        match serde_json::to_string_pretty(&state.to_json_snapshot()) {
            Ok(out) => println!("{out}"),
            Err(err) => {
                eprintln!("cinder-tui: failed to serialize JSON snapshot: {err}");
                return 1;
            }
        }
    } else {
        let (width, height) = crossterm::terminal::size()
            .map(|(c, r)| (c.max(80), r.max(24)))
            .unwrap_or((100, 30));
        let rendered = render_once_text(
            &state,
            &RenderOpts {
                no_color: opts.no_color,
                ascii: opts.ascii,
            },
            width,
            height,
        );
        println!("{rendered}");
    }

    if matches!(
        state.connection,
        ConnectionState::Connected | ConnectionState::HardwareOnly
    ) {
        0
    } else {
        1
    }
}

fn run_interactive(opts: &TopOptions, api: CinderApiClient) -> i32 {
    let (guard, mut terminal) = match TerminalGuard::enter() {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("cinder-tui: failed to initialize terminal UI: {err}");
            return 1;
        }
    };

    let mut state = AppState::new(
        api.endpoint().display_label(),
        opts.socket_path.clone(),
        api.endpoint().is_local(),
        opts.initial_tab,
        opts.interval_ms,
        opts.initial_model.clone(),
        opts.hardware_only,
    );
    let render_opts = RenderOpts {
        no_color: opts.no_color,
        ascii: opts.ascii,
    };

    let poll_signal = Arc::new((
        Mutex::new(PollWake {
            shutdown: false,
            force_now: true,
            paused: false,
            interval_ms: opts.interval_ms,
            selected_model: opts.initial_model.clone(),
        }),
        Condvar::new(),
    ));

    let (poll_tx, poll_rx) = mpsc::channel::<PollPayload>();
    let (action_req_tx, action_req_rx) = mpsc::channel::<ActionCommand>();
    let (action_res_tx, action_res_rx) =
        mpsc::channel::<(ActionCommand, Result<ActionOutcome, ApiError>)>();

    let poll_opts = opts.clone();
    let poll_api = api.clone();
    let poll_sig_worker = Arc::clone(&poll_signal);
    let poller_handle = thread::spawn(move || {
        let mut tracker = RateTracker::new();
        let mut backoff_ms: Option<u64> = None;

        loop {
            let (selected_model, cur_interval_ms) = {
                let (lock, cvar) = &*poll_sig_worker;
                let mut wake = lock.lock().expect("poll mutex");
                loop {
                    if wake.shutdown {
                        return;
                    }
                    if wake.force_now {
                        wake.force_now = false;
                        break (wake.selected_model.clone(), wake.interval_ms);
                    }
                    let wait_ms = if wake.paused {
                        60_000
                    } else {
                        backoff_ms.unwrap_or(wake.interval_ms)
                    };
                    let (guard_w, timeout_res) = cvar
                        .wait_timeout(wake, Duration::from_millis(wait_ms))
                        .expect("poll condvar");
                    wake = guard_w;
                    if wake.shutdown {
                        return;
                    }
                    if wake.force_now {
                        wake.force_now = false;
                        break (wake.selected_model.clone(), wake.interval_ms);
                    }
                    if timeout_res.timed_out() && !wake.paused {
                        break (wake.selected_model.clone(), wake.interval_ms);
                    }
                }
            };

            let retry_ms = next_disconnect_backoff_ms(backoff_ms, cur_interval_ms);
            let payload = poll_once(
                &poll_opts,
                &poll_api,
                &mut tracker,
                selected_model.as_deref(),
                retry_ms,
            );
            match &payload {
                PollPayload::Disconnected { .. } => {
                    backoff_ms = Some(retry_ms);
                }
                _ => {
                    backoff_ms = None;
                }
            }
            if poll_tx.send(payload).is_err() {
                return;
            }
        }
    });

    let action_api = api;
    let action_poll_sig = Arc::clone(&poll_signal);
    let action_handle = thread::spawn(move || {
        while let Ok(cmd) = action_req_rx.recv() {
            let res = execute_action(&action_api, &cmd);
            if action_res_tx.send((cmd, res)).is_err() {
                break;
            }
            let (lock, cvar) = &*action_poll_sig;
            if let Ok(mut wake) = lock.lock() {
                wake.force_now = true;
                cvar.notify_all();
            }
        }
    });

    let mut poll_disconnected = false;
    let mut action_disconnected = false;

    while !state.should_quit {
        loop {
            match poll_rx.try_recv() {
                Ok(payload) => {
                    state.apply_poll_update(payload, Instant::now());
                    let (lock, _) = &*poll_signal;
                    if let Ok(mut wake) = lock.lock() {
                        wake.selected_model = state.selected_model_id().map(str::to_string);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    poll_disconnected = true;
                    break;
                }
            }
        }
        if poll_disconnected {
            break;
        }

        loop {
            match action_res_rx.try_recv() {
                Ok((cmd, res)) => {
                    state.apply_action_result(&cmd, res, Instant::now());
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    action_disconnected = true;
                    break;
                }
            }
        }
        if action_disconnected {
            break;
        }

        state.expire_toast(Instant::now());

        if let Err(err) = terminal.draw(|f| render(f, &state, &render_opts)) {
            drop(action_req_tx);
            let (lock, cvar) = &*poll_signal;
            if let Ok(mut wake) = lock.lock() {
                wake.shutdown = true;
                cvar.notify_all();
            }
            drop(terminal);
            drop(guard);
            eprintln!("cinder-tui: draw error: {err}");
            return 1;
        }

        match event::poll(Duration::from_millis(50)) {
            Ok(true) => match event::read() {
                Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => {
                    let prev_sel = state.selected_model_id().map(str::to_string);
                    let prev_paused = state.paused;
                    let prev_interval = state.interval_ms;

                    if let Some(cmd) = state.handle_key(key) {
                        match cmd {
                            ActionCommand::RefreshNow => {
                                let (lock, cvar) = &*poll_signal;
                                if let Ok(mut wake) = lock.lock() {
                                    wake.force_now = true;
                                    cvar.notify_all();
                                }
                            }
                            other => {
                                if action_req_tx.send(other).is_err() {
                                    action_disconnected = true;
                                    break;
                                }
                            }
                        }
                    }

                    let new_sel = state.selected_model_id().map(str::to_string);
                    let resumed_from_pause = prev_paused && !state.paused;
                    if new_sel != prev_sel
                        || state.paused != prev_paused
                        || state.interval_ms != prev_interval
                    {
                        let (lock, cvar) = &*poll_signal;
                        if let Ok(mut wake) = lock.lock() {
                            wake.selected_model = new_sel.clone();
                            wake.paused = state.paused;
                            wake.interval_ms = state.interval_ms;
                            if (new_sel != prev_sel || resumed_from_pause) && !state.paused {
                                wake.force_now = true;
                            }
                            cvar.notify_all();
                        }
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            },
            Ok(false) => {}
            Err(_) => break,
        }
    }

    drop(action_req_tx);
    {
        let (lock, cvar) = &*poll_signal;
        if let Ok(mut wake) = lock.lock() {
            wake.shutdown = true;
            cvar.notify_all();
        }
    }
    // Restore the user's terminal before waiting on blocking network polls, and do
    // not block process exit on a slow in-flight POST action unless it already ended.
    drop(terminal);
    drop(guard);

    let mut exit_code = if poll_disconnected || action_disconnected {
        1
    } else {
        0
    };
    if poller_handle.join().is_err() {
        eprintln!("cinder-tui: poller worker panicked");
        exit_code = 1;
    }
    if (action_disconnected || action_handle.is_finished()) && action_handle.join().is_err() {
        eprintln!("cinder-tui: action worker panicked");
        exit_code = 1;
    }
    exit_code
}

pub fn run(args: &[String]) -> i32 {
    let opts = match parse_top_args(args, &ProcessEnv) {
        Ok(TopCliAction::ShowHelp) => {
            print!("{}", top_help_text());
            return 0;
        }
        Ok(TopCliAction::ShowVersion) => {
            println!("cinder-tui {}", env!("CARGO_PKG_VERSION"));
            return 0;
        }
        Ok(TopCliAction::Run(opts)) => opts,
        Err(err) => {
            eprintln!("cinder top: {err}");
            return 2;
        }
    };

    let http = match HttpClient::new(opts.endpoint.clone(), opts.api_key.clone()) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("cinder top: {err}");
            return 2;
        }
    };
    let api = CinderApiClient::new(http);

    if opts.once {
        run_once(&opts, api)
    } else {
        run_interactive(&opts, api)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::api::RouterModelSlot;

    #[test]
    fn disconnect_backoff_scales_and_caps_at_15s() {
        // Sub-second interval starts disconnect backoff at 1000ms, then doubles to 15000ms.
        let r1 = next_disconnect_backoff_ms(None, 250);
        assert_eq!(r1, 1000);
        let r2 = next_disconnect_backoff_ms(Some(r1), 250);
        assert_eq!(r2, 2000);
        let r3 = next_disconnect_backoff_ms(Some(r2), 250);
        assert_eq!(r3, 4000);
        let r4 = next_disconnect_backoff_ms(Some(r3), 250);
        assert_eq!(r4, 8000);
        let r5 = next_disconnect_backoff_ms(Some(r4), 250);
        assert_eq!(r5, 15_000);
        let r6 = next_disconnect_backoff_ms(Some(r5), 250);
        assert_eq!(r6, 15_000);
    }

    #[test]
    fn choose_router_target_picks_first_ready_when_unselected() {
        let models = vec![
            RouterModelSlot {
                id: "cold".to_string(),
                state: "unloaded".to_string(),
                ..RouterModelSlot::default()
            },
            RouterModelSlot {
                id: "warm".to_string(),
                state: "ready".to_string(),
                ..RouterModelSlot::default()
            },
        ];
        assert_eq!(
            choose_router_target_model(&models, None, None).map(|m| m.id.as_str()),
            Some("warm")
        );
        assert_eq!(
            choose_router_target_model(&models, Some("cold"), None).map(|m| m.id.as_str()),
            Some("cold")
        );
    }

    #[test]
    fn poll_once_skips_child_endpoints_when_not_ready() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use crate::client::transport::Endpoint;
        use crate::top::state::ActiveTab;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let child_hits = Arc::new(AtomicUsize::new(0));
        let stop_srv = Arc::clone(&stop);
        let child_hits_srv = Arc::clone(&child_hits);

        let srv = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        let _ = conn.set_nonblocking(false);
                        let mut buf = [0u8; 1024];
                        let n = conn.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let target = req
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        if target.contains("/v1/models/") {
                            child_hits_srv.fetch_add(1, Ordering::Relaxed);
                        }
                        let (ct, body) = if target == "/v1/status" {
                            (
                                "application/json",
                                r#"{"status":"ok","mode":"router","auto_policy":"lru","models":[{"id":"m-loading","state":"loading"}]}"#,
                            )
                        } else {
                            ("text/plain", "")
                        };
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = conn.write_all(resp.as_bytes());
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let ep = Endpoint::parse(&format!("http://127.0.0.1:{port}")).unwrap();
        let opts = TopOptions {
            endpoint: ep.clone(),
            api_key: None,
            socket_path: "/tmp/nonexistent-cinder-test.sock".to_string(),
            interval_ms: 500,
            initial_model: None,
            initial_tab: ActiveTab::Overview,
            once: true,
            json: false,
            hardware_only: false,
            no_color: true,
            ascii: true,
        };
        let api = CinderApiClient::new(HttpClient::new(ep, None).unwrap());
        let mut tracker = RateTracker::new();
        let payload = poll_once(&opts, &api, &mut tracker, None, 1000);
        stop.store(true, Ordering::Relaxed);
        let _ = srv.join();

        assert_eq!(child_hits.load(Ordering::Relaxed), 0);
        match payload {
            PollPayload::ConnectedRouter {
                polled_model_id,
                selected_child_status,
                child_not_loaded,
                ..
            } => {
                assert_eq!(polled_model_id.as_deref(), Some("m-loading"));
                assert!(selected_child_status.is_none());
                assert!(!child_not_loaded);
            }
            other => panic!("expected ConnectedRouter, got {other:?}"),
        }
    }
}
