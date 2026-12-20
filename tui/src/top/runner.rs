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
const MAX_BACKOFF_MS: u64 = 10_000;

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
        .find(|m| m.state == "ready")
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

            let mut selected_child_status = None;
            let mut selected_child_metrics = None;
            let mut selected_child_slots = None;
            let mut child_not_loaded = false;
            let mut rates = ThroughputRates::default();

            if let Some(model) = target_model {
                if model.state == "unloaded" {
                    child_not_loaded = true;
                    rate_tracker.reset();
                } else {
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
                }
            } else {
                rate_tracker.reset();
            }

            let hardware = probe_local_hardware(opts, router_has_daemon);
            PollPayload::ConnectedRouter {
                status: rt,
                router_metrics,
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
        opts.interval_ms,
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
    let (mut guard, mut terminal) = match TerminalGuard::enter() {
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
        let mut backoff_ms = poll_opts.interval_ms.max(1000);

        loop {
            let (should_poll, selected_model) = {
                let (lock, cvar) = &*poll_sig_worker;
                let mut wake = lock.lock().expect("poll mutex");
                loop {
                    if wake.shutdown {
                        return;
                    }
                    if wake.force_now {
                        wake.force_now = false;
                        break (true, wake.selected_model.clone());
                    }
                    let wait_ms = if wake.paused {
                        60_000
                    } else if backoff_ms > wake.interval_ms {
                        backoff_ms
                    } else {
                        wake.interval_ms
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
                        break (true, wake.selected_model.clone());
                    }
                    if timeout_res.timed_out() && !wake.paused {
                        break (true, wake.selected_model.clone());
                    }
                }
            };

            if !should_poll {
                continue;
            }

            let next_backoff = (backoff_ms.saturating_mul(2)).min(MAX_BACKOFF_MS);
            let payload = poll_once(
                &poll_opts,
                &poll_api,
                &mut tracker,
                selected_model.as_deref(),
                backoff_ms,
            );
            match &payload {
                PollPayload::Disconnected { .. } => {
                    backoff_ms = next_backoff;
                }
                _ => {
                    backoff_ms = poll_opts.interval_ms.max(1000);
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

    while !state.should_quit {
        while let Ok(payload) = poll_rx.try_recv() {
            state.apply_poll_update(payload, Instant::now());
            let (lock, _) = &*poll_signal;
            if let Ok(mut wake) = lock.lock() {
                wake.selected_model = state.selected_model_id().map(str::to_string);
            }
        }

        while let Ok((cmd, res)) = action_res_rx.try_recv() {
            state.apply_action_result(&cmd, res, Instant::now());
        }

        state.expire_toast(Instant::now());

        if let Err(err) = terminal.draw(|f| render(f, &state, &render_opts)) {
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
                                let _ = action_req_tx.send(other);
                            }
                        }
                    }

                    let new_sel = state.selected_model_id().map(str::to_string);
                    if new_sel != prev_sel
                        || state.paused != prev_paused
                        || state.interval_ms != prev_interval
                    {
                        let (lock, cvar) = &*poll_signal;
                        if let Ok(mut wake) = lock.lock() {
                            wake.selected_model = new_sel.clone();
                            wake.paused = state.paused;
                            wake.interval_ms = state.interval_ms;
                            if new_sel != prev_sel && !state.paused {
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
    let _ = poller_handle.join();
    let _ = action_handle.join();

    guard.active = false;
    drop(terminal);
    restore_terminal_best_effort();
    0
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
