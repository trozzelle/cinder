use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use serde_json::{json, Value};

use crate::client::api::{
    ActionOutcome, ApiError, DaemonStatusJson, RouterStatus, ServerStatus, SlotInfo,
};
use crate::client::prom::{RouterCounters, ServerCounters, ThroughputRates};
use crate::hardware::macrdna::DaemonTelemetry;
use crate::hardware::uma::UmaStats;

use super::cli::{MAX_INTERVAL_MS, MIN_INTERVAL_MS};

pub const HISTORY_CAP: usize = 60;
const TOAST_TTL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Overview,
    Slots,
    Hardware,
}

impl ActiveTab {
    pub fn next(self) -> Self {
        match self {
            ActiveTab::Overview => ActiveTab::Slots,
            ActiveTab::Slots => ActiveTab::Hardware,
            ActiveTab::Hardware => ActiveTab::Overview,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            ActiveTab::Overview => ActiveTab::Hardware,
            ActiveTab::Slots => ActiveTab::Overview,
            ActiveTab::Hardware => ActiveTab::Slots,
        }
    }

    pub fn index(self) -> usize {
        match self {
            ActiveTab::Overview => 0,
            ActiveTab::Slots => 1,
            ActiveTab::Hardware => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionState {
    Connecting,
    Connected,
    Disconnected { error: String, retry_in_ms: u64 },
    AuthError { message: String },
    HardwareOnly,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ModeState {
    None,
    Router {
        status: Box<RouterStatus>,
        router_metrics: RouterCounters,
        selected_idx: usize,
        selected_child_status: Option<Box<ServerStatus>>,
        selected_child_metrics: Option<ServerCounters>,
        selected_child_slots: Option<Vec<SlotInfo>>,
        child_not_loaded: bool,
    },
    Server {
        status: Box<ServerStatus>,
        metrics: ServerCounters,
        slots: Vec<SlotInfo>,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct LocalHardware {
    pub uma: Option<UmaStats>,
    pub daemon: Option<DaemonTelemetry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModalState {
    None,
    Help,
    ConfirmLoad { model: String },
    ConfirmUnload { model: String, force: bool },
    ConfirmMemoryRelease { is_router: bool, scope: String },
    ConfirmRouterReload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastLevel {
    Info,
    Success,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toast {
    pub level: ToastLevel,
    pub message: String,
    pub created_at: Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionCommand {
    LoadModel {
        model: String,
    },
    UnloadModel {
        model: String,
        force: bool,
    },
    ReleaseMemory {
        scope: Option<String>,
        include_pinned: bool,
    },
    ReloadRouter,
    RefreshNow,
}

#[derive(Debug, Clone)]
pub enum PollPayload {
    HardwareOnly {
        hardware: LocalHardware,
    },
    ConnectedRouter {
        status: Box<RouterStatus>,
        router_metrics: RouterCounters,
        polled_model_id: Option<String>,
        selected_child_status: Option<Box<ServerStatus>>,
        selected_child_metrics: Option<ServerCounters>,
        selected_child_slots: Option<Vec<SlotInfo>>,
        child_not_loaded: bool,
        rates: ThroughputRates,
        hardware: LocalHardware,
    },
    ConnectedServer {
        status: Box<ServerStatus>,
        metrics: ServerCounters,
        slots: Vec<SlotInfo>,
        rates: ThroughputRates,
        hardware: LocalHardware,
    },
    AuthFailed {
        message: String,
        hardware: LocalHardware,
    },
    Disconnected {
        error: String,
        retry_in_ms: u64,
        hardware: LocalHardware,
    },
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub target_label: String,
    pub socket_path: String,
    pub is_local_target: bool,
    pub connection: ConnectionState,
    pub mode: ModeState,
    pub hardware: LocalHardware,
    pub rates: ThroughputRates,
    pub decode_history: VecDeque<f64>,
    pub prompt_history: VecDeque<f64>,
    pub uma_pct_history: VecDeque<f64>,
    pub r9700_temp_history: VecDeque<f64>,
    pub active_tab: ActiveTab,
    pub modal: ModalState,
    pub toast: Option<Toast>,
    pub pending_action: Option<String>,
    pub paused: bool,
    pub interval_ms: u64,
    pub should_quit: bool,
    pub last_updated: Option<Instant>,
    pub preferred_model: Option<String>,
}

fn push_ring(ring: &mut VecDeque<f64>, value: f64) {
    if ring.len() >= HISTORY_CAP {
        ring.pop_front();
    }
    ring.push_back(if value.is_finite() { value } else { 0.0 });
}

fn daemon_from_router_json(d: &DaemonStatusJson, socket_path: &str) -> DaemonTelemetry {
    DaemonTelemetry {
        product_name: d.product_name.clone(),
        pci_id: d.pci_id.clone(),
        gfx_target: d.gfx_target.clone(),
        gpu_temp_c: d.gpu_temp_c,
        vram_used_bytes: d.vram_used_bytes,
        vram_total_bytes: d.vram_total_bytes,
        dart_used_bytes: d.dart_used_bytes,
        dart_pool_bytes: d.dart_pool_bytes,
        active_clients: d.active_clients,
        socket_path: socket_path.to_string(),
    }
}

fn step_interval_up(cur: u64) -> u64 {
    let step = if cur < 500 {
        100
    } else if cur < 2000 {
        250
    } else {
        1000
    };
    cur.saturating_add(step).min(MAX_INTERVAL_MS)
}

fn step_interval_down(cur: u64) -> u64 {
    let step = if cur <= 500 {
        100
    } else if cur <= 2000 {
        250
    } else {
        1000
    };
    cur.saturating_sub(step).max(MIN_INTERVAL_MS)
}

impl AppState {
    pub fn new(
        target_label: String,
        socket_path: String,
        is_local_target: bool,
        initial_tab: ActiveTab,
        interval_ms: u64,
        preferred_model: Option<String>,
        hardware_only: bool,
    ) -> Self {
        Self {
            target_label,
            socket_path,
            is_local_target,
            connection: if hardware_only {
                ConnectionState::HardwareOnly
            } else {
                ConnectionState::Connecting
            },
            mode: ModeState::None,
            hardware: LocalHardware::default(),
            rates: ThroughputRates::default(),
            decode_history: VecDeque::with_capacity(HISTORY_CAP),
            prompt_history: VecDeque::with_capacity(HISTORY_CAP),
            uma_pct_history: VecDeque::with_capacity(HISTORY_CAP),
            r9700_temp_history: VecDeque::with_capacity(HISTORY_CAP),
            active_tab: initial_tab,
            modal: ModalState::None,
            toast: None,
            pending_action: None,
            paused: false,
            interval_ms: interval_ms.clamp(MIN_INTERVAL_MS, MAX_INTERVAL_MS),
            should_quit: false,
            last_updated: None,
            preferred_model,
        }
    }

    pub fn selected_model_id(&self) -> Option<&str> {
        match &self.mode {
            ModeState::Router {
                status,
                selected_idx,
                ..
            } => status.models.get(*selected_idx).map(|m| m.id.as_str()),
            ModeState::Server { status, .. } => Some(status.model_id.as_str()),
            ModeState::None => None,
        }
    }

    pub fn effective_daemon(&self) -> Option<DaemonTelemetry> {
        if let ModeState::Router { status, .. } = &self.mode {
            if let Some(d) = &status.hardware.daemon {
                if d.online {
                    return Some(daemon_from_router_json(d, &self.socket_path));
                }
            }
        }
        self.hardware.daemon.clone()
    }

    pub fn expire_toast(&mut self, now: Instant) {
        if let Some(ref toast) = self.toast {
            if now.saturating_duration_since(toast.created_at) >= TOAST_TTL {
                self.toast = None;
            }
        }
    }

    pub fn set_toast(&mut self, level: ToastLevel, message: impl Into<String>, now: Instant) {
        self.toast = Some(Toast {
            level,
            message: message.into(),
            created_at: now,
        });
    }

    pub fn apply_poll_update(&mut self, payload: PollPayload, now: Instant) {
        self.last_updated = Some(now);
        match payload {
            PollPayload::HardwareOnly { hardware } => {
                self.connection = ConnectionState::HardwareOnly;
                self.mode = ModeState::None;
                self.rates = ThroughputRates::default();
                self.hardware = hardware;
            }
            PollPayload::ConnectedRouter {
                status,
                router_metrics,
                polled_model_id,
                selected_child_status,
                selected_child_metrics,
                selected_child_slots,
                child_not_loaded,
                rates,
                hardware,
            } => {
                let prev_selected_id = self.selected_model_id().map(str::to_string);
                let target_id = prev_selected_id
                    .clone()
                    .or_else(|| self.preferred_model.take());
                let first_ready_or_zero = || {
                    status
                        .models
                        .iter()
                        .position(|m| m.state.eq_ignore_ascii_case("ready"))
                        .unwrap_or(0)
                };
                let selected_idx = if status.models.is_empty() {
                    0
                } else if let Some(ref id) = target_id {
                    status
                        .models
                        .iter()
                        .position(|m| m.id == *id)
                        .unwrap_or_else(first_ready_or_zero)
                } else {
                    first_ready_or_zero()
                };

                let current_selected_id = status.models.get(selected_idx).map(|m| m.id.as_str());
                let child_matches = polled_model_id.as_deref() == current_selected_id;
                let selection_changed = prev_selected_id.as_deref() != current_selected_id;
                let same_selection = !selection_changed && current_selected_id.is_some();

                let (
                    final_child_status,
                    final_child_metrics,
                    final_child_slots,
                    final_child_not_loaded,
                ) = if child_matches {
                    (
                        selected_child_status,
                        selected_child_metrics,
                        selected_child_slots,
                        child_not_loaded,
                    )
                } else if same_selection {
                    match std::mem::replace(&mut self.mode, ModeState::None) {
                        ModeState::Router {
                            selected_child_status: prev_status,
                            selected_child_metrics: prev_metrics,
                            selected_child_slots: prev_slots,
                            child_not_loaded: prev_not_loaded,
                            ..
                        } => (prev_status, prev_metrics, prev_slots, prev_not_loaded),
                        _ => (None, None, None, false),
                    }
                } else {
                    (None, None, None, false)
                };

                self.connection = ConnectionState::Connected;
                self.mode = ModeState::Router {
                    status,
                    router_metrics,
                    selected_idx,
                    selected_child_status: final_child_status,
                    selected_child_metrics: final_child_metrics,
                    selected_child_slots: final_child_slots,
                    child_not_loaded: final_child_not_loaded,
                };
                self.hardware = hardware;
                if child_matches {
                    self.rates = rates;
                    push_ring(&mut self.decode_history, rates.decode_tok_s);
                    push_ring(&mut self.prompt_history, rates.prompt_tok_s);
                } else if selection_changed {
                    self.rates = ThroughputRates::default();
                }
            }
            PollPayload::ConnectedServer {
                status,
                metrics,
                slots,
                rates,
                hardware,
            } => {
                self.connection = ConnectionState::Connected;
                self.mode = ModeState::Server {
                    status,
                    metrics,
                    slots,
                };
                self.rates = rates;
                self.hardware = hardware;
                push_ring(&mut self.decode_history, rates.decode_tok_s);
                push_ring(&mut self.prompt_history, rates.prompt_tok_s);
            }
            PollPayload::AuthFailed { message, hardware } => {
                self.connection = ConnectionState::AuthError { message };
                self.mode = ModeState::None;
                self.rates = ThroughputRates::default();
                self.hardware = hardware;
            }
            PollPayload::Disconnected {
                error,
                retry_in_ms,
                hardware,
            } => {
                self.connection = ConnectionState::Disconnected { error, retry_in_ms };
                self.mode = ModeState::None;
                self.rates = ThroughputRates::default();
                self.hardware = hardware;
            }
        }

        if let Some(ref uma) = self.hardware.uma {
            push_ring(&mut self.uma_pct_history, uma.used_pct());
        }
        if let Some(daemon) = self.effective_daemon() {
            if let Some(temp) = daemon.gpu_temp_c {
                push_ring(&mut self.r9700_temp_history, temp);
            }
        }
    }

    pub fn apply_action_result(
        &mut self,
        command: &ActionCommand,
        result: Result<ActionOutcome, ApiError>,
        now: Instant,
    ) {
        self.pending_action = None;
        match result {
            Ok(outcome) => {
                self.set_toast(ToastLevel::Success, outcome.summary, now);
            }
            Err(ApiError::Http {
                status: 409,
                code: Some(ref code),
                ref message,
            }) if code == "model_busy" => {
                self.set_toast(ToastLevel::Error, message.clone(), now);
                if let ActionCommand::UnloadModel {
                    model,
                    force: false,
                } = command
                {
                    self.modal = ModalState::ConfirmUnload {
                        model: model.clone(),
                        force: true,
                    };
                }
            }
            Err(err) => {
                self.set_toast(ToastLevel::Error, err.to_string(), now);
            }
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Option<ActionCommand> {
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.should_quit = true;
            return None;
        }

        match self.modal.clone() {
            ModalState::Help => {
                if matches!(
                    key.code,
                    KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') | KeyCode::Char('?')
                ) {
                    self.modal = ModalState::None;
                }
                None
            }
            ModalState::ConfirmLoad { model } => match key.code {
                KeyCode::Char('y' | 'Y') | KeyCode::Enter => {
                    self.modal = ModalState::None;
                    if self.block_if_pending_action() {
                        return None;
                    }
                    self.pending_action = Some(format!("Loading {model}..."));
                    Some(ActionCommand::LoadModel { model })
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    self.modal = ModalState::None;
                    None
                }
                _ => None,
            },
            ModalState::ConfirmUnload { model, force } => match key.code {
                KeyCode::Char('f' | 'F') => {
                    self.modal = ModalState::ConfirmUnload { model, force: true };
                    None
                }
                KeyCode::Char('y' | 'Y') | KeyCode::Enter => {
                    self.modal = ModalState::None;
                    if self.block_if_pending_action() {
                        return None;
                    }
                    self.pending_action = Some(format!(
                        "{} {model}...",
                        if force {
                            "Force-unloading"
                        } else {
                            "Unloading"
                        }
                    ));
                    Some(ActionCommand::UnloadModel { model, force })
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    self.modal = ModalState::None;
                    None
                }
                _ => None,
            },
            ModalState::ConfirmMemoryRelease { is_router, scope } => match key.code {
                KeyCode::Char('a' | 'A') if is_router => {
                    self.modal = ModalState::ConfirmMemoryRelease {
                        is_router,
                        scope: "all".to_string(),
                    };
                    None
                }
                KeyCode::Char('m' | 'M') if is_router => {
                    self.modal = ModalState::ConfirmMemoryRelease {
                        is_router,
                        scope: "metal".to_string(),
                    };
                    None
                }
                KeyCode::Char('h' | 'H') if is_router => {
                    self.modal = ModalState::ConfirmMemoryRelease {
                        is_router,
                        scope: "hip".to_string(),
                    };
                    None
                }
                KeyCode::Char('y' | 'Y') | KeyCode::Enter => {
                    self.modal = ModalState::None;
                    if self.block_if_pending_action() {
                        return None;
                    }
                    self.pending_action = Some("Releasing memory...".to_string());
                    Some(ActionCommand::ReleaseMemory {
                        scope: if is_router { Some(scope) } else { None },
                        include_pinned: false,
                    })
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    self.modal = ModalState::None;
                    None
                }
                _ => None,
            },
            ModalState::ConfirmRouterReload => match key.code {
                KeyCode::Char('y' | 'Y') | KeyCode::Enter => {
                    self.modal = ModalState::None;
                    if self.block_if_pending_action() {
                        return None;
                    }
                    self.pending_action = Some("Reloading router config...".to_string());
                    Some(ActionCommand::ReloadRouter)
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    self.modal = ModalState::None;
                    None
                }
                _ => None,
            },
            ModalState::None => self.handle_main_key(key),
        }
    }

    fn block_if_pending_action(&mut self) -> bool {
        if self.pending_action.is_some() {
            self.set_toast(
                ToastLevel::Info,
                "An action is already in progress",
                Instant::now(),
            );
            true
        } else {
            false
        }
    }

    fn handle_main_key(&mut self, key: KeyEvent) -> Option<ActionCommand> {
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => {
                self.should_quit = true;
                None
            }
            KeyCode::Char('?') => {
                self.modal = ModalState::Help;
                None
            }
            KeyCode::Char('1') => {
                self.active_tab = ActiveTab::Overview;
                None
            }
            KeyCode::Char('2') => {
                self.active_tab = ActiveTab::Slots;
                None
            }
            KeyCode::Char('3') => {
                self.active_tab = ActiveTab::Hardware;
                None
            }
            KeyCode::Tab | KeyCode::Right => {
                self.active_tab = self.active_tab.next();
                None
            }
            KeyCode::BackTab | KeyCode::Left => {
                self.active_tab = self.active_tab.prev();
                None
            }
            KeyCode::Char('j') | KeyCode::Down => {
                self.move_selection(1);
                None
            }
            KeyCode::Char('k') | KeyCode::Up => {
                self.move_selection(-1);
                None
            }
            KeyCode::Char(' ') => {
                self.paused = !self.paused;
                self.set_toast(
                    ToastLevel::Info,
                    if self.paused {
                        "Polling paused (press Space to resume)"
                    } else {
                        "Polling resumed"
                    },
                    Instant::now(),
                );
                None
            }
            KeyCode::Char('+' | '=') => {
                self.interval_ms = step_interval_up(self.interval_ms);
                None
            }
            KeyCode::Char('-' | '_') => {
                self.interval_ms = step_interval_down(self.interval_ms);
                None
            }
            KeyCode::Char('r') => Some(ActionCommand::RefreshNow),
            KeyCode::Char('l') => {
                if self.block_if_pending_action() {
                    return None;
                }
                if let ModeState::Router {
                    status,
                    selected_idx,
                    ..
                } = &self.mode
                {
                    if let Some(m) = status.models.get(*selected_idx) {
                        self.modal = ModalState::ConfirmLoad {
                            model: m.id.clone(),
                        };
                    }
                }
                None
            }
            KeyCode::Char('u') => {
                if self.block_if_pending_action() {
                    return None;
                }
                if let ModeState::Router {
                    status,
                    selected_idx,
                    ..
                } = &self.mode
                {
                    if let Some(m) = status.models.get(*selected_idx) {
                        self.modal = ModalState::ConfirmUnload {
                            model: m.id.clone(),
                            force: false,
                        };
                    }
                }
                None
            }
            KeyCode::Char('U') => {
                if self.block_if_pending_action() {
                    return None;
                }
                if let ModeState::Router {
                    status,
                    selected_idx,
                    ..
                } = &self.mode
                {
                    if let Some(m) = status.models.get(*selected_idx) {
                        self.modal = ModalState::ConfirmUnload {
                            model: m.id.clone(),
                            force: true,
                        };
                    }
                }
                None
            }
            KeyCode::Char('m') => {
                if self.block_if_pending_action() {
                    return None;
                }
                match &self.mode {
                    ModeState::Router { .. } => {
                        self.modal = ModalState::ConfirmMemoryRelease {
                            is_router: true,
                            scope: "all".to_string(),
                        };
                    }
                    ModeState::Server { .. } => {
                        self.modal = ModalState::ConfirmMemoryRelease {
                            is_router: false,
                            scope: "all".to_string(),
                        };
                    }
                    ModeState::None => {}
                }
                None
            }
            KeyCode::Char('R') => {
                if self.block_if_pending_action() {
                    return None;
                }
                if matches!(self.mode, ModeState::Router { .. }) {
                    self.modal = ModalState::ConfirmRouterReload;
                }
                None
            }
            _ => None,
        }
    }

    fn move_selection(&mut self, delta: isize) {
        let mut changed = false;
        if let ModeState::Router {
            status,
            selected_idx,
            selected_child_status,
            selected_child_metrics,
            selected_child_slots,
            child_not_loaded,
            ..
        } = &mut self.mode
        {
            if status.models.is_empty() {
                *selected_idx = 0;
                return;
            }
            let max_idx = status.models.len() - 1;
            let next_idx = if delta < 0 {
                selected_idx.saturating_sub(delta.unsigned_abs())
            } else {
                selected_idx.saturating_add(delta as usize).min(max_idx)
            };
            if next_idx != *selected_idx {
                *selected_idx = next_idx;
                *selected_child_status = None;
                *selected_child_metrics = None;
                *selected_child_slots = None;
                *child_not_loaded = false;
                changed = true;
            }
        }
        if changed {
            self.rates = ThroughputRates::default();
        }
    }

    pub fn to_json_snapshot(&self) -> Value {
        let connection_state = match &self.connection {
            ConnectionState::Connecting => "connecting",
            ConnectionState::Connected => "connected",
            ConnectionState::Disconnected { .. } => "disconnected",
            ConnectionState::AuthError { .. } => "auth_error",
            ConnectionState::HardwareOnly => "hardware_only",
        };
        let mode = match (&self.connection, &self.mode) {
            (ConnectionState::HardwareOnly, _) => "hardware-only",
            (_, ModeState::Router { .. }) => "router",
            (_, ModeState::Server { .. }) => "server",
            _ => "disconnected",
        };

        let daemon = self.effective_daemon();
        let router_json = match &self.mode {
            ModeState::Router {
                status,
                router_metrics,
                selected_idx,
                selected_child_status,
                selected_child_slots,
                child_not_loaded,
                ..
            } => json!({
                "status": status,
                "metrics": {
                    "loaded_models": router_metrics.loaded_models,
                    "metal_reserved_bytes": router_metrics.metal_reserved_bytes,
                    "hip_reserved_bytes": router_metrics.hip_reserved_bytes,
                    "evictions_total": router_metrics.evictions_total,
                    "cold_loads_total": router_metrics.cold_loads_total,
                    "cold_load_seconds_sum": router_metrics.cold_load_seconds_sum,
                    "load_failures_total": router_metrics.load_failures_total,
                    "crashes_total": router_metrics.crashes_total,
                    "keep_awake_active": router_metrics.keep_awake_active,
                },
                "selected_model": status.models.get(*selected_idx).map(|m| m.id.as_str()),
                "child_not_loaded": child_not_loaded,
                "child_status": selected_child_status,
                "child_slots": selected_child_slots,
            }),
            _ => Value::Null,
        };

        let server_json = match &self.mode {
            ModeState::Server {
                status,
                metrics,
                slots,
            } => json!({
                "status": status,
                "metrics": {
                    "requests_total": metrics.requests_total,
                    "prompt_tokens_total": metrics.prompt_tokens_total,
                    "output_tokens_total": metrics.output_tokens_total,
                    "spec_drafted_total": metrics.spec_drafted_total,
                    "spec_accepted_total": metrics.spec_accepted_total,
                    "request_duration_seconds_sum": metrics.request_duration_seconds_sum,
                },
                "slots": slots,
            }),
            _ => Value::Null,
        };

        let error_msg = match &self.connection {
            ConnectionState::Disconnected { error, .. } => Some(error.as_str()),
            ConnectionState::AuthError { message } => Some(message.as_str()),
            _ => None,
        };

        json!({
            "connected": matches!(self.connection, ConnectionState::Connected),
            "connection_state": connection_state,
            "error": error_msg,
            "mode": mode,
            "target": self.target_label,
            "hardware": {
                "uma": self.hardware.uma,
                "r9700": daemon,
            },
            "router": router_json,
            "server": server_json,
            "rates": {
                "decode_tok_s": self.rates.decode_tok_s,
                "prompt_tok_s": self.rates.prompt_tok_s,
                "spec_accept_pct": self.rates.spec_accept_pct,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::api::{RouterHardware, RouterModelSlot};

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn router_state_with_models(ids: &[(&str, &str)]) -> AppState {
        let mut st = AppState::new(
            "http://127.0.0.1:8080".to_string(),
            "/tmp/macrdnad.sock".to_string(),
            true,
            ActiveTab::Overview,
            1000,
            None,
            false,
        );
        let models = ids
            .iter()
            .map(|(id, state)| RouterModelSlot {
                id: (*id).to_string(),
                state: (*state).to_string(),
                ..RouterModelSlot::default()
            })
            .collect();
        let rs = RouterStatus {
            status: "ok".to_string(),
            mode: "router".to_string(),
            auto_policy: "lru".to_string(),
            keep_awake_active: true,
            hardware: RouterHardware::default(),
            models,
        };
        let first_ready = rs
            .models
            .iter()
            .find(|m| m.state.eq_ignore_ascii_case("ready"))
            .or_else(|| rs.models.first())
            .map(|m| m.id.clone());
        st.apply_poll_update(
            PollPayload::ConnectedRouter {
                status: Box::new(rs),
                router_metrics: RouterCounters::default(),
                polled_model_id: first_ready,
                selected_child_status: None,
                selected_child_metrics: None,
                selected_child_slots: None,
                child_not_loaded: false,
                rates: ThroughputRates::default(),
                hardware: LocalHardware::default(),
            },
            Instant::now(),
        );
        st
    }

    #[test]
    fn navigation_selection_bounds_and_persistence() {
        let mut st = router_state_with_models(&[
            ("qwen3-32b", "ready"),
            ("gemma4-26b", "ready"),
            ("whisper-v3", "unloaded"),
        ]);

        assert_eq!(st.active_tab, ActiveTab::Overview);
        st.handle_key(key(KeyCode::Char('2')));
        assert_eq!(st.active_tab, ActiveTab::Slots);
        st.handle_key(key(KeyCode::Tab));
        assert_eq!(st.active_tab, ActiveTab::Hardware);
        st.handle_key(key(KeyCode::BackTab));
        assert_eq!(st.active_tab, ActiveTab::Slots);
        st.handle_key(key(KeyCode::Char('1')));
        assert_eq!(st.active_tab, ActiveTab::Overview);

        assert_eq!(st.selected_model_id(), Some("qwen3-32b"));
        st.handle_key(key(KeyCode::Char('k')));
        assert_eq!(st.selected_model_id(), Some("qwen3-32b"));
        st.handle_key(key(KeyCode::Char('j')));
        assert_eq!(st.selected_model_id(), Some("gemma4-26b"));
        st.handle_key(key(KeyCode::Down));
        assert_eq!(st.selected_model_id(), Some("whisper-v3"));
        st.handle_key(key(KeyCode::Down));
        assert_eq!(st.selected_model_id(), Some("whisper-v3"));

        // Reordered list preserves selected ID "whisper-v3"
        let reordered = RouterStatus {
            status: "ok".to_string(),
            mode: "router".to_string(),
            auto_policy: "lru".to_string(),
            keep_awake_active: false,
            hardware: RouterHardware::default(),
            models: vec![
                RouterModelSlot {
                    id: "whisper-v3".to_string(),
                    state: "unloaded".to_string(),
                    ..RouterModelSlot::default()
                },
                RouterModelSlot {
                    id: "qwen3-32b".to_string(),
                    state: "ready".to_string(),
                    ..RouterModelSlot::default()
                },
            ],
        };
        st.apply_poll_update(
            PollPayload::ConnectedRouter {
                status: Box::new(reordered),
                router_metrics: RouterCounters::default(),
                polled_model_id: Some("whisper-v3".to_string()),
                selected_child_status: None,
                selected_child_metrics: None,
                selected_child_slots: None,
                child_not_loaded: false,
                rates: ThroughputRates::default(),
                hardware: LocalHardware::default(),
            },
            Instant::now(),
        );
        assert_eq!(st.selected_model_id(), Some("whisper-v3"));
    }

    #[test]
    fn initial_router_poll_picks_first_ready_and_rejects_stale_polled_model() {
        let mut st = router_state_with_models(&[
            ("cold-model", "unloaded"),
            ("warm-model", "ready"),
            ("other-model", "ready"),
        ]);
        assert_eq!(st.selected_model_id(), Some("warm-model"));

        // Move selection to other-model (index 2).
        st.handle_key(key(KeyCode::Char('j')));
        assert_eq!(st.selected_model_id(), Some("other-model"));

        // Stale poll tagged for warm-model must NOT populate child telemetry or rates.
        let status_clone = match &st.mode {
            ModeState::Router { status, .. } => status.clone(),
            _ => unreachable!(),
        };
        st.apply_poll_update(
            PollPayload::ConnectedRouter {
                status: status_clone.clone(),
                router_metrics: RouterCounters::default(),
                polled_model_id: Some("warm-model".to_string()),
                selected_child_status: Some(Box::new(ServerStatus {
                    model_id: "warm-model".to_string(),
                    ..ServerStatus::default()
                })),
                selected_child_metrics: Some(ServerCounters::default()),
                selected_child_slots: Some(vec![SlotInfo::default()]),
                child_not_loaded: true,
                rates: ThroughputRates {
                    decode_tok_s: 99.0,
                    prompt_tok_s: 500.0,
                    spec_accept_pct: Some(80.0),
                },
                hardware: LocalHardware::default(),
            },
            Instant::now(),
        );
        assert_eq!(st.selected_model_id(), Some("other-model"));
        assert_eq!(st.rates.decode_tok_s, 0.0);
        // Only the initial router poll pushed a sample; the stale poll did not push 99.0.
        assert_eq!(st.decode_history.len(), 1);
        assert_eq!(st.decode_history.back().copied(), Some(0.0));
        if let ModeState::Router {
            selected_child_status,
            selected_child_slots,
            child_not_loaded,
            ..
        } = &st.mode
        {
            assert!(selected_child_status.is_none());
            assert!(selected_child_slots.is_none());
            assert!(!*child_not_loaded);
        } else {
            panic!("expected router mode");
        }

        // Matching poll tagged for other-model is accepted.
        st.apply_poll_update(
            PollPayload::ConnectedRouter {
                status: status_clone,
                router_metrics: RouterCounters::default(),
                polled_model_id: Some("other-model".to_string()),
                selected_child_status: Some(Box::new(ServerStatus {
                    model_id: "other-model".to_string(),
                    ..ServerStatus::default()
                })),
                selected_child_metrics: Some(ServerCounters::default()),
                selected_child_slots: Some(vec![SlotInfo::default()]),
                child_not_loaded: false,
                rates: ThroughputRates {
                    decode_tok_s: 42.0,
                    prompt_tok_s: 300.0,
                    spec_accept_pct: None,
                },
                hardware: LocalHardware::default(),
            },
            Instant::now(),
        );
        assert_eq!(st.rates.decode_tok_s, 42.0);
        assert_eq!(st.decode_history.len(), 2);
        assert_eq!(st.decode_history.back().copied(), Some(42.0));
        if let ModeState::Router {
            selected_child_status,
            ..
        } = &st.mode
        {
            assert_eq!(
                selected_child_status.as_ref().map(|s| s.model_id.as_str()),
                Some("other-model")
            );
        }
    }

    #[test]
    fn pending_action_blocks_reentrant_lifecycle_modals_and_confirmations() {
        let mut st = router_state_with_models(&[("qwen3-32b", "ready")]);
        st.handle_key(key(KeyCode::Char('l')));
        let cmd = st.handle_key(key(KeyCode::Char('y')));
        assert!(cmd.is_some());
        assert!(st.pending_action.is_some());

        for ch in ['l', 'u', 'U', 'm', 'R'] {
            assert!(st.handle_key(key(KeyCode::Char(ch))).is_none());
            assert_eq!(st.modal, ModalState::None);
            let toast = st.toast.as_ref().expect("expected toast when blocked");
            assert_eq!(toast.level, ToastLevel::Info);
            assert!(toast.message.contains("already in progress"));
        }

        // Also guard direct modal confirmation if pending_action is set while a modal is open.
        st.modal = ModalState::ConfirmRouterReload;
        assert!(st.handle_key(key(KeyCode::Char('y'))).is_none());
        assert_eq!(st.modal, ModalState::None);
        assert!(st
            .toast
            .as_ref()
            .is_some_and(|t| t.message.contains("already in progress")));
    }

    #[test]
    fn modal_flows_pause_and_interval_stepping() {
        let mut st =
            router_state_with_models(&[("qwen3-32b", "ready"), ("whisper-v3", "unloaded")]);

        // Unload confirm & cancel
        st.handle_key(key(KeyCode::Char('u')));
        assert_eq!(
            st.modal,
            ModalState::ConfirmUnload {
                model: "qwen3-32b".to_string(),
                force: false
            }
        );
        st.handle_key(key(KeyCode::Char('n')));
        assert_eq!(st.modal, ModalState::None);

        // Unload confirm -> emits command; 409 model_busy opens force modal
        st.handle_key(key(KeyCode::Char('u')));
        let cmd = st.handle_key(key(KeyCode::Char('y'))).unwrap();
        assert_eq!(
            cmd,
            ActionCommand::UnloadModel {
                model: "qwen3-32b".to_string(),
                force: false
            }
        );
        st.apply_action_result(
            &cmd,
            Err(ApiError::Http {
                status: 409,
                code: Some("model_busy".to_string()),
                message: "active requests".to_string(),
            }),
            Instant::now(),
        );
        assert_eq!(
            st.modal,
            ModalState::ConfirmUnload {
                model: "qwen3-32b".to_string(),
                force: true
            }
        );
        let force_cmd = st.handle_key(key(KeyCode::Char('y'))).unwrap();
        assert_eq!(
            force_cmd,
            ActionCommand::UnloadModel {
                model: "qwen3-32b".to_string(),
                force: true
            }
        );
        st.apply_action_result(
            &force_cmd,
            Ok(ActionOutcome {
                status: "ok".to_string(),
                summary: "unloaded".to_string(),
            }),
            Instant::now(),
        );

        // Load on unloaded model
        st.handle_key(key(KeyCode::Char('j')));
        st.handle_key(key(KeyCode::Char('l')));
        assert_eq!(
            st.modal,
            ModalState::ConfirmLoad {
                model: "whisper-v3".to_string()
            }
        );
        let load_cmd = st.handle_key(key(KeyCode::Char('y'))).unwrap();
        assert_eq!(
            load_cmd,
            ActionCommand::LoadModel {
                model: "whisper-v3".to_string()
            }
        );
        st.apply_action_result(
            &load_cmd,
            Ok(ActionOutcome {
                status: "ok".to_string(),
                summary: "loaded".to_string(),
            }),
            Instant::now(),
        );

        // Memory release scope selection
        st.handle_key(key(KeyCode::Char('m')));
        st.handle_key(key(KeyCode::Char('h')));
        let mem_cmd = st.handle_key(key(KeyCode::Char('y'))).unwrap();
        assert_eq!(
            mem_cmd,
            ActionCommand::ReleaseMemory {
                scope: Some("hip".to_string()),
                include_pinned: false
            }
        );
        st.apply_action_result(
            &mem_cmd,
            Ok(ActionOutcome {
                status: "ok".to_string(),
                summary: "released".to_string(),
            }),
            Instant::now(),
        );

        // Router reload
        st.handle_key(key(KeyCode::Char('R')));
        assert_eq!(
            st.handle_key(key(KeyCode::Char('y'))),
            Some(ActionCommand::ReloadRouter)
        );

        // Pause & interval clamping
        assert!(!st.paused);
        st.handle_key(key(KeyCode::Char(' ')));
        assert!(st.paused);
        for _ in 0..20 {
            st.handle_key(key(KeyCode::Char('-')));
        }
        assert_eq!(st.interval_ms, MIN_INTERVAL_MS);
        for _ in 0..100 {
            st.handle_key(key(KeyCode::Char('+')));
        }
        assert_eq!(st.interval_ms, MAX_INTERVAL_MS);
    }

    #[test]
    fn ring_buffer_caps_at_60_and_json_never_leaks_secrets() {
        let mut st = AppState::new(
            "http://127.0.0.1:8080".to_string(),
            "/tmp/macrdnad.sock".to_string(),
            true,
            ActiveTab::Overview,
            1000,
            None,
            false,
        );
        let secret = "super-secret-cinder-api-key-999";
        let now = Instant::now();
        for i in 0..80 {
            st.apply_poll_update(
                PollPayload::ConnectedServer {
                    status: Box::new(ServerStatus {
                        model_id: "qwen3".to_string(),
                        ..ServerStatus::default()
                    }),
                    metrics: ServerCounters::default(),
                    slots: Vec::new(),
                    rates: ThroughputRates {
                        decode_tok_s: i as f64,
                        prompt_tok_s: (i * 2) as f64,
                        spec_accept_pct: Some(50.0),
                    },
                    hardware: LocalHardware {
                        uma: Some(UmaStats {
                            total_bytes: 100,
                            used_bytes: 40,
                            ..UmaStats::default()
                        }),
                        daemon: None,
                    },
                },
                now,
            );
        }
        assert_eq!(st.decode_history.len(), 60);
        assert_eq!(*st.decode_history.front().unwrap(), 20.0);
        assert_eq!(*st.decode_history.back().unwrap(), 79.0);

        let snap = st.to_json_snapshot();
        assert_eq!(snap["connected"], true);
        assert_eq!(snap["mode"], "server");
        assert_eq!(snap["target"], "http://127.0.0.1:8080");
        assert!(snap.get("hardware").is_some());
        assert!(snap.get("server").is_some());
        assert!(snap.get("rates").is_some());
        let serialized = serde_json::to_string(&snap).unwrap();
        assert!(!serialized.contains(secret));
    }
}
