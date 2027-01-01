use ratatui::backend::TestBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::{bar, border};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Clear, Paragraph, Row, Sparkline, Table, TableState, Tabs, Wrap,
};
use ratatui::{Frame, Terminal};

use crate::client::api::{RouterModelSlot, RouterStatus, ServerStatus, SlotInfo};
use crate::client::prom::{RouterCounters, ServerCounters};
use crate::hardware::macrdna::DaemonTelemetry;
use crate::hardware::uma::UmaStats;

use super::state::{ActiveTab, AppState, ConnectionState, ModalState, ModeState, ToastLevel};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RenderOpts {
    pub no_color: bool,
    pub ascii: bool,
}

const ASCII_BORDER_SET: border::Set = border::Set {
    top_left: "+",
    top_right: "+",
    bottom_left: "+",
    bottom_right: "+",
    vertical_left: "|",
    vertical_right: "|",
    horizontal_top: "-",
    horizontal_bottom: "-",
};

const ASCII_BAR_SET: bar::Set = bar::Set {
    full: "#",
    seven_eighths: "*",
    three_quarters: "+",
    five_eighths: "=",
    half: "-",
    three_eighths: ":",
    one_quarter: ".",
    one_eighth: ".",
    empty: " ",
};

#[derive(Clone, Copy)]
struct Theme {
    no_color: bool,
    ascii: bool,
}

impl Theme {
    fn new(opts: &RenderOpts) -> Self {
        Self {
            no_color: opts.no_color,
            ascii: opts.ascii,
        }
    }

    fn block<'a>(&self, title: &'a str) -> Block<'a> {
        let mut b = Block::default()
            .borders(Borders::ALL)
            .border_style(self.border_style())
            .title(Span::styled(format!(" {title} "), self.title_style()));
        if self.ascii {
            b = b.border_set(ASCII_BORDER_SET);
        }
        b
    }

    fn bar_set(&self) -> bar::Set<'static> {
        if self.ascii {
            ASCII_BAR_SET
        } else {
            bar::NINE_LEVELS
        }
    }

    fn deg(&self) -> &'static str {
        if self.ascii {
            "C"
        } else {
            "\u{00b0}C"
        }
    }

    fn sep(&self) -> &'static str {
        if self.ascii {
            "|"
        } else {
            "\u{2502}"
        }
    }

    fn title_style(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        }
    }

    fn border_style(&self) -> Style {
        if self.no_color {
            Style::default()
        } else {
            Style::default().fg(Color::DarkGray)
        }
    }

    fn muted_style(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::DIM)
        } else {
            Style::default().fg(Color::DarkGray)
        }
    }

    fn ok_style(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD)
        }
    }

    fn warn_style(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        }
    }

    fn err_style(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED)
        } else {
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
        }
    }

    fn accent_style(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(Color::LightBlue)
                .add_modifier(Modifier::BOLD)
        }
    }

    fn selected_row_style(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
        } else {
            Style::default()
                .bg(Color::DarkGray)
                .fg(Color::White)
                .add_modifier(Modifier::BOLD)
        }
    }

    fn gauge_style(&self, pct: f64) -> Style {
        if self.no_color {
            Style::default()
        } else if pct >= 90.0 {
            Style::default().fg(Color::Red)
        } else if pct >= 75.0 {
            Style::default().fg(Color::Yellow)
        } else {
            Style::default().fg(Color::Green)
        }
    }
}

pub fn fmt_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let b = bytes as f64;
    if b >= TIB {
        format!("{:.2} TiB", b / TIB)
    } else if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn fmt_duration_ms(ms: u64) -> String {
    let secs = ms / 1000;
    if ms < 1000 {
        format!("{ms}ms")
    } else if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

pub fn fmt_ctx(n: u64) -> String {
    if n == 0 {
        "-".to_string()
    } else if n >= 1024 && n.is_multiple_of(1024) {
        format!("{}k", n / 1024)
    } else {
        format!("{n}")
    }
}

fn ascii_bar(pct: f64, width: usize, ascii: bool) -> String {
    let w = width.max(4);
    let clamped = pct.clamp(0.0, 100.0);
    let filled = ((clamped / 100.0) * w as f64).round() as usize;
    let filled = filled.min(w);
    let fill_ch = if ascii { '#' } else { '\u{2588}' };
    let empty_ch = if ascii { '-' } else { '\u{2591}' };
    let mut s = String::with_capacity(w + 2);
    s.push('[');
    for _ in 0..filled {
        s.push(fill_ch);
    }
    for _ in filled..w {
        s.push(empty_ch);
    }
    s.push(']');
    s
}

pub fn render(frame: &mut Frame, state: &AppState, opts: &RenderOpts) {
    let area = frame.area();
    let theme = Theme::new(opts);

    if area.width < 60 || area.height < 18 {
        let msg = format!(
            "Terminal too small ({}x{}).\nResize to at least 60x18.\nPress q to quit.",
            area.width, area.height
        );
        let p = Paragraph::new(msg)
            .block(theme.block("cinder top"))
            .wrap(Wrap { trim: true });
        frame.render_widget(p, area);
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(2),
        ])
        .split(area);

    render_header(frame, chunks[0], state, theme);

    match state.active_tab {
        ActiveTab::Overview => render_overview(frame, chunks[1], state, theme),
        ActiveTab::Slots => render_slots_tab(frame, chunks[1], state, theme),
        ActiveTab::Hardware => render_hardware_tab(frame, chunks[1], state, theme),
    }

    render_footer(frame, chunks[2], state, theme);

    if state.modal != ModalState::None {
        render_modal(frame, area, &state.modal, theme);
    }
}

pub fn render_once_text(state: &AppState, opts: &RenderOpts, width: u16, height: u16) -> String {
    let backend = TestBackend::new(width.max(20), height.max(10));
    let mut terminal = Terminal::new(backend).expect("TestBackend init");
    terminal
        .draw(|f| render(f, state, opts))
        .expect("TestBackend draw");
    let buf = terminal.backend().buffer();
    let mut lines = Vec::with_capacity(buf.area.height as usize);
    for y in 0..buf.area.height {
        let mut row = String::with_capacity(buf.area.width as usize);
        for x in 0..buf.area.width {
            row.push_str(buf[(x, y)].symbol());
        }
        lines.push(row.trim_end().to_string());
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

fn render_header(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(2)])
        .split(area);

    let mode_label = match (&state.connection, &state.mode) {
        (ConnectionState::HardwareOnly, _) => "HARDWARE-ONLY",
        (_, ModeState::Router { .. }) => "ROUTER",
        (_, ModeState::Server { .. }) => "SERVER",
        _ => "STANDBY",
    };

    let (conn_label, conn_style) = match &state.connection {
        ConnectionState::Connecting => ("CONNECTING", theme.warn_style()),
        ConnectionState::Connected => ("CONNECTED", theme.ok_style()),
        ConnectionState::Disconnected { .. } => ("RECONNECTING", theme.warn_style()),
        ConnectionState::AuthError { .. } => ("AUTH ERROR", theme.err_style()),
        ConnectionState::HardwareOnly => ("LOCAL HW", theme.accent_style()),
    };

    let mut spans = vec![
        Span::styled(" CINDER TOP ", theme.title_style()),
        Span::raw(" "),
        Span::styled(format!("[{mode_label}]"), theme.accent_style()),
        Span::raw(" "),
        Span::styled(format!("[{conn_label}]"), conn_style),
        Span::raw(format!(" {} ", state.target_label)),
        Span::styled(
            format!("({:.1}s)", state.interval_ms as f64 / 1000.0),
            theme.muted_style(),
        ),
    ];
    if state.paused {
        spans.push(Span::raw(" "));
        spans.push(Span::styled("[PAUSED]", theme.warn_style()));
    }
    if let Some(ref action) = state.pending_action {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(format!("[{action}]"), theme.warn_style()));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)), rows[0]);

    let titles = [
        Line::from("1 Overview"),
        Line::from("2 Slots & KV"),
        Line::from("3 Hardware & Health"),
    ];
    let mut tabs = Tabs::new(titles)
        .select(state.active_tab.index())
        .divider(format!(" {} ", theme.sep()))
        .highlight_style(theme.title_style())
        .style(theme.muted_style());
    let mut b = Block::default()
        .borders(Borders::BOTTOM)
        .border_style(theme.border_style());
    if theme.ascii {
        b = b.border_set(ASCII_BORDER_SET);
    }
    tabs = tabs.block(b);
    frame.render_widget(tabs, rows[1]);
}

fn render_footer(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    if let Some(ref toast) = state.toast {
        let style = match toast.level {
            ToastLevel::Info => theme.accent_style(),
            ToastLevel::Success => theme.ok_style(),
            ToastLevel::Error => theme.err_style(),
        };
        let line = Line::from(vec![
            Span::styled(" Status: ", style),
            Span::styled(toast.message.as_str(), style),
        ]);
        frame.render_widget(Paragraph::new(line), rows[0]);
    } else if let ConnectionState::Disconnected {
        error, retry_in_ms, ..
    } = &state.connection
    {
        let line = Line::from(vec![
            Span::styled(" Disconnected: ", theme.warn_style()),
            Span::raw(format!(
                "{error} (retry in {})",
                fmt_duration_ms(*retry_in_ms)
            )),
        ]);
        frame.render_widget(Paragraph::new(line), rows[0]);
    } else if let ConnectionState::AuthError { message } = &state.connection {
        let line = Line::from(vec![
            Span::styled(" Auth failed: ", theme.err_style()),
            Span::raw(format!("{message} (check --api-key / CINDER_API_KEY)")),
        ]);
        frame.render_widget(Paragraph::new(line), rows[0]);
    }

    let hints = match &state.mode {
        ModeState::Router { .. } => {
            " 1-3 Tabs | j/k Select | l Load | u Unload | U Force | m Mem | R Reload | Space Pause | +/- Rate | ? Help | q Quit"
        }
        ModeState::Server { .. } => {
            " 1-3 Tabs | m Release Mem | Space Pause | +/- Rate | r Refresh | ? Help | q Quit"
        }
        ModeState::None => " 1-3 Tabs | Space Pause | +/- Rate | r Refresh | ? Help | q Quit",
    };
    frame.render_widget(
        Paragraph::new(Span::styled(hints, theme.muted_style())),
        rows[1],
    );
}

fn render_hardware_pair(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);

    render_uma_card(frame, cols[0], state, theme);
    render_r9700_card(frame, cols[1], state, theme);
}

fn fit_bar_width(inner_width: u16, label: &str) -> usize {
    let used = label.chars().count().saturating_add(2);
    (inner_width as usize).saturating_sub(used).clamp(4, 20)
}

fn render_uma_card(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let block = theme.block("Apple Silicon UMA");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut lines = Vec::new();
    if let Some(ref uma) = state.hardware.uma {
        let pct = uma.used_pct();
        let label = format!(
            " {:>4.1}% ({}/{})",
            pct,
            fmt_bytes(uma.used_bytes),
            fmt_bytes(uma.total_bytes)
        );
        let bar_w = fit_bar_width(inner.width, &label);
        lines.push(Line::from(vec![
            Span::styled(ascii_bar(pct, bar_w, theme.ascii), theme.gauge_style(pct)),
            Span::raw(label),
        ]));
        lines.push(Line::from(format!(
            "W {}  A {}  Lim {}",
            fmt_bytes(uma.wired_bytes),
            fmt_bytes(uma.active_bytes),
            fmt_bytes(uma.metal_wired_limit_bytes)
        )));
    } else if let ModeState::Router { status, .. } = &state.mode {
        let hw = &status.hardware;
        let pct = if hw.metal_budget_bytes > 0 {
            (hw.metal_reserved_bytes as f64 / hw.metal_budget_bytes as f64) * 100.0
        } else {
            0.0
        };
        let label = format!(
            " Metal {}/{}",
            fmt_bytes(hw.metal_reserved_bytes),
            fmt_bytes(hw.metal_budget_bytes)
        );
        let bar_w = fit_bar_width(inner.width, &label);
        lines.push(Line::from(vec![
            Span::styled(ascii_bar(pct, bar_w, theme.ascii), theme.gauge_style(pct)),
            Span::raw(label),
        ]));
        lines.push(Line::from(format!(
            "Host RAM {}  Pin {}",
            fmt_bytes(hw.host_ram_bytes),
            fmt_bytes(hw.pinned_metal_bytes)
        )));
    } else if !state.is_local_target {
        lines.push(Line::from(Span::styled(
            "Remote target (local UMA probe skipped)",
            theme.muted_style(),
        )));
    } else {
        lines.push(Line::from(Span::styled(
            "Local UMA probe unavailable on this host",
            theme.muted_style(),
        )));
    }

    if let ModeState::Router { status, .. } = &state.mode {
        let hw = &status.hardware;
        lines.push(Line::from(format!(
            "Pool Metal: {}/{} (pin {})",
            fmt_bytes(hw.metal_reserved_bytes),
            fmt_bytes(hw.metal_budget_bytes),
            fmt_bytes(hw.pinned_metal_bytes)
        )));
    }

    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
}

fn render_r9700_card(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let title = match state.effective_daemon() {
        Some(d) if !d.gfx_target.is_empty() => format!("AMD R9700 eGPU ({})", d.gfx_target),
        Some(_) => "AMD R9700 eGPU (gfx1201)".to_string(),
        None => "AMD R9700 eGPU (macrdnad)".to_string(),
    };
    let block = theme.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut lines = Vec::new();
    if let Some(daemon) = state.effective_daemon() {
        let (vram_str, pct) = match (daemon.vram_used_bytes, daemon.vram_total_bytes) {
            (Some(used), Some(total)) if total > 0 => {
                let p = (used as f64 / total as f64) * 100.0;
                (format!("{}/{}", fmt_bytes(used), fmt_bytes(total)), p)
            }
            _ => ("VRAM n/a".to_string(), 0.0),
        };
        let temp_str = daemon
            .gpu_temp_c
            .map(|t| format!("{t:.1}{}", theme.deg()))
            .unwrap_or_else(|| "temp n/a".to_string());
        let label = format!(" {vram_str}  {temp_str}");
        let bar_w = fit_bar_width(inner.width, &label);
        lines.push(Line::from(vec![
            Span::styled(ascii_bar(pct, bar_w, theme.ascii), theme.gauge_style(pct)),
            Span::raw(label),
        ]));
        let dart_pct = if daemon.dart_pool_bytes > 0 {
            (daemon.dart_used_bytes as f64 / daemon.dart_pool_bytes as f64) * 100.0
        } else {
            0.0
        };
        lines.push(Line::from(format!(
            "DART {}/{} ({:.0}%)  Clients {}",
            fmt_bytes(daemon.dart_used_bytes),
            fmt_bytes(daemon.dart_pool_bytes),
            dart_pct,
            daemon.active_clients
        )));
    } else if let ModeState::Router { status, .. } = &state.mode {
        let hw = &status.hardware;
        if hw.hip_available {
            let pct = if hw.hip_budget_bytes > 0 {
                (hw.hip_reserved_bytes as f64 / hw.hip_budget_bytes as f64) * 100.0
            } else {
                0.0
            };
            let label = format!(
                " HIP {}/{}",
                fmt_bytes(hw.hip_reserved_bytes),
                fmt_bytes(hw.hip_budget_bytes)
            );
            let bar_w = fit_bar_width(inner.width, &label);
            lines.push(Line::from(vec![
                Span::styled(ascii_bar(pct, bar_w, theme.ascii), theme.gauge_style(pct)),
                Span::raw(label),
            ]));
        } else {
            lines.push(Line::from(Span::styled(
                "HIP / R9700 not attached",
                theme.muted_style(),
            )));
        }
    } else {
        lines.push(Line::from(Span::styled(
            format!("macrdnad offline ({})", state.socket_path),
            theme.muted_style(),
        )));
    }

    if let ModeState::Router { status, .. } = &state.mode {
        let hw = &status.hardware;
        if hw.hip_available {
            lines.push(Line::from(format!(
                "Pool HIP: {}/{} (pin {})",
                fmt_bytes(hw.hip_reserved_bytes),
                fmt_bytes(hw.hip_budget_bytes),
                fmt_bytes(hw.pinned_hip_bytes)
            )));
        }
    }

    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
}

fn render_overview(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5),
            Constraint::Min(6),
            Constraint::Length(6),
        ])
        .split(area);

    render_hardware_pair(frame, rows[0], state, theme);

    match (&state.connection, &state.mode) {
        (_, ModeState::Router { .. }) => {
            render_router_overview_mid(frame, rows[1], state, theme);
        }
        (_, ModeState::Server { status, .. }) => {
            render_server_overview_mid(frame, rows[1], status, theme);
        }
        (ConnectionState::Disconnected { error, retry_in_ms }, _) => {
            let p = Paragraph::new(vec![
                Line::from(Span::styled(
                    "Server unreachable - auto-reconnecting",
                    theme.warn_style(),
                )),
                Line::from(format!("Target: {}", state.target_label)),
                Line::from(format!("Reason: {error}")),
                Line::from(format!("Next retry: {}", fmt_duration_ms(*retry_in_ms))),
            ])
            .block(theme.block("Connection"))
            .wrap(Wrap { trim: true });
            frame.render_widget(p, rows[1]);
        }
        (ConnectionState::AuthError { message }, _) => {
            let p = Paragraph::new(vec![
                Line::from(Span::styled(
                    "Authentication failed (HTTP 401/403)",
                    theme.err_style(),
                )),
                Line::from(format!("Target: {}", state.target_label)),
                Line::from(format!("Detail: {message}")),
                Line::from("Pass --api-key <KEY> or set CINDER_API_KEY."),
            ])
            .block(theme.block("Authentication"))
            .wrap(Wrap { trim: true });
            frame.render_widget(p, rows[1]);
        }
        (ConnectionState::HardwareOnly, _) => {
            let p = Paragraph::new(vec![
                Line::from(Span::styled(
                    "Hardware-only mode active (server polling disabled).",
                    theme.accent_style(),
                )),
                Line::from(format!("macrdnad socket: {}", state.socket_path)),
                Line::from("Press [3] for detailed UMA and R9700 telemetry."),
            ])
            .block(theme.block("Local Hardware Monitor"))
            .wrap(Wrap { trim: true });
            frame.render_widget(p, rows[1]);
        }
        (ConnectionState::Connecting, _) | (ConnectionState::Connected, ModeState::None) => {
            let p = Paragraph::new(format!("Connecting to {}...", state.target_label))
                .block(theme.block("Connection"));
            frame.render_widget(p, rows[1]);
        }
    }

    render_throughput_footer(frame, rows[2], state, theme);
}

fn render_router_overview_mid(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let ModeState::Router {
        status,
        selected_idx,
        selected_child_status,
        child_not_loaded,
        ..
    } = &state.mode
    else {
        return;
    };

    let split = if area.height >= 10 {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(5), Constraint::Length(4)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(4), Constraint::Length(0)])
            .split(area)
    };

    let header_cells = [
        "Model",
        "State",
        "Mode",
        "Reqs",
        "Metal",
        "R9700",
        "Ctx",
        "Flags/Idle",
    ]
    .into_iter()
    .map(|h| Cell::from(h).style(theme.title_style()));
    let header = Row::new(header_cells).height(1);

    let table_rows = status.models.iter().enumerate().map(|(idx, m)| {
        let is_sel = idx == *selected_idx;
        let prefix = if is_sel { "> " } else { "  " };
        let state_style = match m.state.as_str() {
            "ready" => theme.ok_style(),
            "loading" | "unloading" => theme.warn_style(),
            "failed" => theme.err_style(),
            _ => theme.muted_style(),
        };
        let mut flags = Vec::new();
        if m.pinned {
            flags.push("pin".to_string());
        }
        if m.draining {
            flags.push("drain".to_string());
        }
        if let Some(ms) = m.idle_remaining_ms {
            flags.push(format!("ttl {}", fmt_duration_ms(ms)));
        }
        if m.last_error.is_some() {
            flags.push("err".to_string());
        }

        let row = Row::new(vec![
            Cell::from(format!("{prefix}{}", m.id)),
            Cell::from(Span::styled(m.state.as_str(), state_style)),
            Cell::from(m.mode.as_deref().unwrap_or("-")),
            Cell::from(m.active_requests.to_string()),
            Cell::from(fmt_bytes(m.metal_reserved_bytes)),
            Cell::from(fmt_bytes(m.hip_reserved_bytes)),
            Cell::from(m.context_length.map(fmt_ctx).unwrap_or_else(|| "-".into())),
            Cell::from(if flags.is_empty() {
                "-".to_string()
            } else {
                flags.join(",")
            }),
        ]);
        if is_sel {
            row.style(theme.selected_row_style())
        } else {
            row
        }
    });

    let widths = [
        Constraint::Min(18),
        Constraint::Length(9),
        Constraint::Length(12),
        Constraint::Length(5),
        Constraint::Length(9),
        Constraint::Length(9),
        Constraint::Length(6),
        Constraint::Length(14),
    ];

    let title = format!(
        "Models ({}/{} loaded, policy: {})",
        status.hardware.loaded_count, status.hardware.max_loaded, status.auto_policy
    );
    let table = Table::new(table_rows, widths)
        .header(header)
        .block(theme.block(&title));
    let selected = if status.models.is_empty() {
        None
    } else {
        Some((*selected_idx).min(status.models.len() - 1))
    };
    let mut table_state = TableState::default().with_selected(selected);
    frame.render_stateful_widget(table, split[0], &mut table_state);

    if split[1].height > 0 {
        let sel_title = status
            .models
            .get(*selected_idx)
            .map(|m| format!("Selected: {}", m.id))
            .unwrap_or_else(|| "Selected Model".to_string());
        let sel_lines = if let Some(child) = selected_child_status {
            child_summary_lines(child, theme)
        } else if let Some(m) = status.models.get(*selected_idx) {
            router_model_unavailable_lines(m, *child_not_loaded, false, theme)
        } else {
            vec![Line::from("No models configured in router")]
        };
        let p = Paragraph::new(sel_lines)
            .block(theme.block(&sel_title))
            .wrap(Wrap { trim: true });
        frame.render_widget(p, split[1]);
    }
}

fn router_model_unavailable_lines(
    m: &RouterModelSlot,
    child_not_loaded: bool,
    for_slots_tab: bool,
    theme: Theme,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let state_lower = m.state.to_ascii_lowercase();
    let has_err = m.last_error.as_deref().is_some_and(|e| !e.is_empty());

    if child_not_loaded || state_lower == "unloaded" {
        if for_slots_tab {
            lines.push(Line::from(Span::styled(
                format!("Model '{}' is currently Unloaded.", m.id),
                theme.warn_style(),
            )));
            if let Some(ref err) = m.last_error.as_deref().filter(|e| !e.is_empty()) {
                lines.push(Line::from(Span::styled(
                    format!("Last error: {err}"),
                    theme.err_style(),
                )));
            }
            lines.push(Line::from(
                "Press [l] to load it, or [j]/[k] on Tab 1 to select a Ready model.",
            ));
        } else {
            if let Some(ref err) = m.last_error.as_deref().filter(|e| !e.is_empty()) {
                lines.push(Line::from(Span::styled(
                    format!("Last error: {err}"),
                    theme.err_style(),
                )));
            }
            lines.push(Line::from(Span::styled(
                "Model is unloaded. Press [l] to cold-load it into the pool.",
                theme.muted_style(),
            )));
        }
        return lines;
    }

    if state_lower == "loading" {
        if for_slots_tab {
            lines.push(Line::from(Span::styled(
                format!("Model '{}' is Loading...", m.id),
                theme.warn_style(),
            )));
            lines.push(Line::from(
                "Slots and KV pool telemetry will appear once the model is ready.",
            ));
        } else {
            lines.push(Line::from(Span::styled(
                "Loading... (cold-loading model into pool)",
                theme.warn_style(),
            )));
        }
    } else if state_lower == "unloading" {
        if for_slots_tab {
            lines.push(Line::from(Span::styled(
                format!("Model '{}' is Unloading...", m.id),
                theme.warn_style(),
            )));
            lines.push(Line::from("Engine is draining and releasing model memory."));
        } else {
            lines.push(Line::from(Span::styled(
                "Unloading... (draining and releasing model)",
                theme.warn_style(),
            )));
        }
    } else if has_err {
        if for_slots_tab {
            lines.push(Line::from(Span::styled(
                format!("Model '{}' state: {}", m.id, m.state),
                theme.err_style(),
            )));
        }
    } else if for_slots_tab {
        lines.push(Line::from(Span::styled(
            format!(
                "Model '{}' is {} (awaiting child telemetry).",
                m.id, m.state
            ),
            theme.muted_style(),
        )));
    } else {
        lines.push(Line::from(Span::styled(
            format!("State: {} (awaiting child telemetry)", m.state),
            theme.muted_style(),
        )));
    }

    if let Some(ref err) = m.last_error.as_deref().filter(|e| !e.is_empty()) {
        lines.push(Line::from(Span::styled(
            format!("Last error: {err}"),
            theme.err_style(),
        )));
    }
    lines
}

fn child_summary_lines(srv: &ServerStatus, theme: Theme) -> Vec<Line<'static>> {
    let mut caps = Vec::new();
    if srv.zero_copy {
        caps.push("zero-copy");
    }
    if srv.vision {
        caps.push("vision");
    }
    if srv.audio {
        caps.push("audio");
    }
    if srv.tts {
        caps.push("tts");
    }
    if srv.batch.spec_mode_active {
        caps.push("spec");
    }
    let cap_str = if caps.is_empty() {
        "text".to_string()
    } else {
        caps.join(",")
    };
    let kv_pct = if srv.kv_pool.total_blocks > 0 {
        (srv.kv_pool.used_blocks as f64 / srv.kv_pool.total_blocks as f64) * 100.0
    } else {
        0.0
    };
    vec![
        Line::from(vec![
            Span::raw(format!("Mode: {}  Phase: ", srv.mode)),
            Span::styled(
                srv.status.phase.clone(),
                if srv.status.phase == "active" {
                    theme.ok_style()
                } else {
                    theme.accent_style()
                },
            ),
            Span::raw(format!(
                "  Reqs: {}/q{}  Batch: {}/{}  Caps: {}",
                srv.status.active_requests,
                srv.status.queued_requests,
                srv.batch.batch_size,
                srv.batch.max_batch_size,
                cap_str
            )),
        ]),
        Line::from(format!(
            "KV: {}/{} blk ({:.0}%)  Prefix hits: {} ({} tok)  Watchdog: {}",
            srv.kv_pool.used_blocks,
            srv.kv_pool.total_blocks,
            kv_pct,
            srv.prefix_cache.hits,
            srv.prefix_cache.saved_tokens,
            if srv.status.watchdog_tripped {
                "TRIPPED"
            } else if srv.status.watchdog_enabled {
                "ok"
            } else {
                "off"
            }
        )),
    ]
}

fn render_server_overview_mid(frame: &mut Frame, area: Rect, srv: &ServerStatus, theme: Theme) {
    let mut lines = vec![Line::from(vec![
        Span::styled(format!("Model: {}  ", srv.model_id), theme.title_style()),
        Span::raw(format!("Reg: {}", srv.registration)),
    ])];
    lines.extend(child_summary_lines(srv, theme));
    if let Some(ref reason) = srv.fit_reason {
        lines.push(Line::from(format!("Fit: {reason}")));
    }
    if srv.moe_cache.enabled {
        lines.push(Line::from(format!(
            "MoE Cache: tier={} slots/layer={} hit_rate={:.1}% cold_evals={}",
            srv.moe_cache.cold_tier,
            srv.moe_cache.slots_per_layer,
            srv.moe_cache.hit_rate * 100.0,
            srv.moe_cache.cpu_cold_evals
        )));
    }
    let p = Paragraph::new(lines)
        .block(theme.block("Inference Engine"))
        .wrap(Wrap { trim: true });
    frame.render_widget(p, area);
}

fn render_throughput_footer(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(34),
            Constraint::Percentage(34),
            Constraint::Percentage(32),
        ])
        .split(area);

    let decode_data: Vec<u64> = state
        .decode_history
        .iter()
        .map(|v| (*v * 10.0).round().max(0.0) as u64)
        .collect();
    let decode_title = format!("Decode {:.1} tok/s", state.rates.decode_tok_s);
    let decode_spark = Sparkline::default()
        .block(theme.block(&decode_title))
        .data(&decode_data)
        .bar_set(theme.bar_set())
        .style(if theme.no_color {
            Style::default()
        } else {
            Style::default().fg(Color::Green)
        });
    frame.render_widget(decode_spark, cols[0]);

    let prompt_data: Vec<u64> = state
        .prompt_history
        .iter()
        .map(|v| (*v * 10.0).round().max(0.0) as u64)
        .collect();
    let prompt_title = format!("Prompt {:.1} tok/s", state.rates.prompt_tok_s);
    let prompt_spark = Sparkline::default()
        .block(theme.block(&prompt_title))
        .data(&prompt_data)
        .bar_set(theme.bar_set())
        .style(if theme.no_color {
            Style::default()
        } else {
            Style::default().fg(Color::Cyan)
        });
    frame.render_widget(prompt_spark, cols[1]);

    let active_srv: Option<&ServerStatus> = match &state.mode {
        ModeState::Server { status, .. } => Some(status),
        ModeState::Router {
            selected_child_status,
            ..
        } => selected_child_status.as_deref(),
        ModeState::None => None,
    };

    let spec_str = state
        .rates
        .spec_accept_pct
        .map(|p| format!("{p:.1}%"))
        .unwrap_or_else(|| "-".to_string());

    let summary_lines = if let Some(srv) = active_srv {
        vec![
            Line::from(format!("Spec accept: {spec_str}")),
            Line::from(format!(
                "KV: {}/{} (warm {})",
                srv.kv_pool.used_blocks, srv.kv_pool.total_blocks, srv.kv_pool.warm_blocks
            )),
            Line::from(format!(
                "Swap: RAM {} / Disk {}",
                fmt_bytes(srv.kv_swap.ram_bytes),
                fmt_bytes(srv.kv_swap.disk_bytes)
            )),
            Line::from(format!(
                "Prefix: {} hits ({} tok)",
                srv.prefix_cache.hits, srv.prefix_cache.saved_tokens
            )),
        ]
    } else {
        vec![
            Line::from(format!("Spec accept: {spec_str}")),
            Line::from("KV / Swap / Prefix: -"),
        ]
    };

    frame.render_widget(
        Paragraph::new(summary_lines)
            .block(theme.block("KV / Swap / Spec"))
            .wrap(Wrap { trim: true }),
        cols[2],
    );
}

fn render_slots_tab(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let (srv, slots, router_unavailable): (
        Option<&ServerStatus>,
        &[SlotInfo],
        Option<(&RouterModelSlot, bool)>,
    ) = match &state.mode {
        ModeState::Server { status, slots, .. } => (Some(status), slots.as_slice(), None),
        ModeState::Router {
            status,
            selected_idx,
            selected_child_status,
            selected_child_slots,
            child_not_loaded,
            ..
        } => {
            if let Some(child) = selected_child_status.as_deref() {
                if *child_not_loaded {
                    (
                        None,
                        &[],
                        status.models.get(*selected_idx).map(|m| (m, true)),
                    )
                } else {
                    (
                        Some(child),
                        selected_child_slots.as_deref().unwrap_or(&[]),
                        None,
                    )
                }
            } else {
                (
                    None,
                    &[],
                    status
                        .models
                        .get(*selected_idx)
                        .map(|m| (m, *child_not_loaded)),
                )
            }
        }
        ModeState::None => (None, &[], None),
    };

    if let Some((model, child_not_loaded)) = router_unavailable {
        let lines = router_model_unavailable_lines(model, child_not_loaded, true, theme);
        let p = Paragraph::new(lines)
            .block(theme.block("Slots & KV"))
            .wrap(Wrap { trim: true });
        frame.render_widget(p, area);
        return;
    }

    let Some(srv) = srv else {
        let p = Paragraph::new("No active engine telemetry available.")
            .block(theme.block("Slots & KV"));
        frame.render_widget(p, area);
        return;
    };

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(6), Constraint::Length(8)])
        .split(area);

    let header = Row::new(
        [
            "Slot", "State", "Task", "Prompt", "Decoded", "Ctx", "Fill", "Snapshot",
        ]
        .into_iter()
        .map(|h| Cell::from(h).style(theme.title_style())),
    );
    let slot_rows: Vec<Row> = if slots.is_empty() {
        vec![Row::new(vec![
            Cell::from("-"),
            Cell::from("no slots"),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
        ])]
    } else {
        slots
            .iter()
            .map(|sl| {
                let st = if sl.is_processing { "PROC" } else { "IDLE" };
                let st_style = if sl.is_processing {
                    theme.ok_style()
                } else {
                    theme.muted_style()
                };
                let pct = if sl.n_ctx > 0 {
                    ((sl.n_past + sl.n_decoded) as f64 / sl.n_ctx as f64) * 100.0
                } else {
                    0.0
                };
                let snap = if sl.has_snapshot {
                    format!("{} tok", sl.snapshot_tokens)
                } else {
                    "-".to_string()
                };
                Row::new(vec![
                    Cell::from(sl.id.to_string()),
                    Cell::from(Span::styled(st, st_style)),
                    Cell::from(sl.id_task.to_string()),
                    Cell::from(sl.n_past.to_string()),
                    Cell::from(sl.n_decoded.to_string()),
                    Cell::from(fmt_ctx(sl.n_ctx)),
                    Cell::from(format!("{} {:>3.0}%", ascii_bar(pct, 8, theme.ascii), pct)),
                    Cell::from(snap),
                ])
            })
            .collect()
    };

    let widths = [
        Constraint::Length(5),
        Constraint::Length(6),
        Constraint::Length(7),
        Constraint::Length(8),
        Constraint::Length(8),
        Constraint::Length(7),
        Constraint::Length(15),
        Constraint::Min(9),
    ];
    let slot_title = format!("Active Slots ({})", srv.model_id);
    let slot_table = Table::new(slot_rows, widths)
        .header(header)
        .block(theme.block(&slot_title));
    frame.render_widget(slot_table, rows[0]);

    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[1]);

    let kv = &srv.kv_pool;
    let pc = &srv.prefix_cache;
    let kv_lines = vec![
        Line::from(format!(
            "Blocks: used={} warm={} free={} total={} (blk={})",
            kv.used_blocks, kv.warm_blocks, kv.free_blocks, kv.total_blocks, kv.block_size
        )),
        Line::from(format!(
            "Growth: init={} max={} grows={} evict={} preempt={}",
            kv.initial_blocks, kv.max_blocks, kv.grow_count, kv.block_evictions, kv.preemptions
        )),
        Line::from(format!(
            "Types: K={} V={}  State={}/{}",
            kv.kv_type_k, kv.kv_type_v, kv.state_format, kv.cached_state_format
        )),
        Line::from(format!(
            "Prefix: entries={} ({}) hits={} misses={} saved={} tok",
            pc.entries,
            fmt_bytes(pc.bytes),
            pc.hits,
            pc.misses,
            pc.saved_tokens
        )),
        Line::from(format!(
            "Prefix Disk: {} entries={} ({}) hits={}",
            if pc.disk_enabled { "on" } else { "off" },
            pc.disk_entries,
            fmt_bytes(pc.disk_bytes),
            pc.disk_hits
        )),
    ];
    frame.render_widget(
        Paragraph::new(kv_lines)
            .block(theme.block("KV Pool & Prefix Cache"))
            .wrap(Wrap { trim: true }),
        bottom[0],
    );

    let sw = &srv.kv_swap;
    let mc = &srv.moe_cache;
    let mut tier_lines = vec![
        Line::from(format!(
            "KV Swap: disk={} RAM={} ({}) Disk={} ({})",
            if sw.disk_enabled { "on" } else { "off" },
            sw.ram_entries,
            fmt_bytes(sw.ram_bytes),
            sw.disk_entries,
            fmt_bytes(sw.disk_bytes)
        )),
        Line::from(format!(
            "Swap IO: spills={} restores={} prefetch={} err={}",
            sw.disk_spills, sw.disk_restores, sw.prefetch_hits, sw.errors
        )),
        Line::from(format!(
            "MoE Cache: {} tier={} slots/L={} experts={} layers={}",
            if mc.enabled { "on" } else { "off" },
            mc.cold_tier,
            mc.slots_per_layer,
            mc.total_experts,
            mc.n_cached_layers
        )),
        Line::from(format!(
            "MoE Stats: hit={:.1}% ({}/{}) evict={} cold={} waves={}",
            mc.hit_rate * 100.0,
            mc.hits,
            mc.misses,
            mc.evictions,
            mc.cpu_cold_evals,
            mc.waves_total
        )),
    ];
    if let Some(ref lp) = srv.layer_split_pipeline {
        tier_lines.push(Line::from(format!(
            "Pipeline: {} mb={} solo hit/miss/rb={}/{}/{}",
            if lp.enabled { "on" } else { "off" },
            lp.microbatch_steps,
            lp.solo_hits,
            lp.solo_misses,
            lp.solo_rollbacks
        )));
    }
    frame.render_widget(
        Paragraph::new(tier_lines)
            .block(theme.block("NVMe Swap, MoE & Pipeline"))
            .wrap(Wrap { trim: true }),
        bottom[1],
    );
}

fn render_hardware_tab(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(7)])
        .split(area);

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[0]);

    render_uma_detail_panel(
        frame,
        top[0],
        state.hardware.uma.as_ref(),
        &state.uma_pct_history,
        theme,
    );
    render_r9700_detail_panel(
        frame,
        top[1],
        state.effective_daemon().as_ref(),
        &state.socket_path,
        &state.r9700_temp_history,
        theme,
    );

    render_health_counters(frame, rows[1], state, theme);
}

fn render_uma_detail_panel(
    frame: &mut Frame,
    area: Rect,
    uma: Option<&UmaStats>,
    history: &std::collections::VecDeque<f64>,
    theme: Theme,
) {
    let block = theme.block("Apple Silicon Unified Memory");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let split = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(3)])
        .split(inner);

    let lines = if let Some(u) = uma {
        vec![
            Line::from(format!(
                "Total: {}   Used: {} ({:.1}%)",
                fmt_bytes(u.total_bytes),
                fmt_bytes(u.used_bytes),
                u.used_pct()
            )),
            Line::from(format!(
                "Wired: {}   Active: {}",
                fmt_bytes(u.wired_bytes),
                fmt_bytes(u.active_bytes)
            )),
            Line::from(format!(
                "Compressed: {}   Inactive: {}",
                fmt_bytes(u.compressed_bytes),
                fmt_bytes(u.inactive_bytes)
            )),
            Line::from(format!(
                "Free: {}   Metal Wired Limit: {}",
                fmt_bytes(u.free_bytes),
                fmt_bytes(u.metal_wired_limit_bytes)
            )),
        ]
    } else {
        vec![Line::from(Span::styled(
            "macOS UMA sysctl/Mach stats unavailable",
            theme.muted_style(),
        ))]
    };
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), split[0]);

    let spark_data: Vec<u64> = history.iter().map(|v| v.round().max(0.0) as u64).collect();
    let spark = Sparkline::default()
        .data(&spark_data)
        .max(100)
        .bar_set(theme.bar_set())
        .style(if theme.no_color {
            Style::default()
        } else {
            Style::default().fg(Color::Cyan)
        });
    frame.render_widget(spark, split[1]);
}

fn render_r9700_detail_panel(
    frame: &mut Frame,
    area: Rect,
    daemon: Option<&DaemonTelemetry>,
    socket_path: &str,
    temp_history: &std::collections::VecDeque<f64>,
    theme: Theme,
) {
    let block = theme.block("AMD Radeon AI PRO R9700 (macrdnad)");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let split = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(3)])
        .split(inner);

    let lines = if let Some(d) = daemon {
        let vram = match (d.vram_used_bytes, d.vram_total_bytes) {
            (Some(u), Some(t)) => format!("{} / {}", fmt_bytes(u), fmt_bytes(t)),
            _ => "n/a".to_string(),
        };
        let temp = d
            .gpu_temp_c
            .map(|t| format!("{t:.1}{}", theme.deg()))
            .unwrap_or_else(|| "n/a".to_string());
        vec![
            Line::from(format!(
                "GPU: {} ({}, {})",
                if d.product_name.is_empty() {
                    "R9700"
                } else {
                    &d.product_name
                },
                if d.pci_id.is_empty() {
                    "1002:7551"
                } else {
                    &d.pci_id
                },
                if d.gfx_target.is_empty() {
                    "gfx1201"
                } else {
                    &d.gfx_target
                }
            )),
            Line::from(format!("VRAM: {vram}   Temp: {temp}")),
            Line::from(format!(
                "DART IOVA: {} / {}   Clients: {}",
                fmt_bytes(d.dart_used_bytes),
                fmt_bytes(d.dart_pool_bytes),
                d.active_clients
            )),
            Line::from(format!("Socket: {}", d.socket_path)),
        ]
    } else {
        vec![
            Line::from(Span::styled("macrdnad not reachable", theme.muted_style())),
            Line::from(format!("Socket: {socket_path}")),
        ]
    };
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), split[0]);

    let spark_data: Vec<u64> = temp_history
        .iter()
        .map(|v| v.round().max(0.0) as u64)
        .collect();
    let spark = Sparkline::default()
        .data(&spark_data)
        .max(105)
        .bar_set(theme.bar_set())
        .style(if theme.no_color {
            Style::default()
        } else {
            Style::default().fg(Color::Yellow)
        });
    frame.render_widget(spark, split[1]);
}

fn render_health_counters(frame: &mut Frame, area: Rect, state: &AppState, theme: Theme) {
    let lines = match &state.mode {
        ModeState::Router {
            status,
            router_metrics,
            selected_child_status,
            selected_child_metrics,
            ..
        } => router_health_lines(
            status,
            router_metrics,
            selected_child_status.as_deref(),
            selected_child_metrics.as_ref(),
        ),
        ModeState::Server {
            status, metrics, ..
        } => server_health_lines(status, metrics),
        ModeState::None => vec![Line::from(Span::styled(
            "Server health counters unavailable (not connected).",
            theme.muted_style(),
        ))],
    };

    frame.render_widget(
        Paragraph::new(lines)
            .block(theme.block("Health, Watchdog & Counters"))
            .wrap(Wrap { trim: true }),
        area,
    );
}

fn router_health_lines(
    rt: &RouterStatus,
    rm: &RouterCounters,
    child: Option<&ServerStatus>,
    cm: Option<&ServerCounters>,
) -> Vec<Line<'static>> {
    let mut lines = vec![
        Line::from(format!(
            "Router: policy={} keep_awake={} loaded={}/{} Metal={}/{} (pin {}) HIP={}/{} (pin {})",
            rt.auto_policy,
            rt.keep_awake_active,
            rt.hardware.loaded_count,
            rt.hardware.max_loaded,
            fmt_bytes(rt.hardware.metal_reserved_bytes),
            fmt_bytes(rt.hardware.metal_budget_bytes),
            fmt_bytes(rt.hardware.pinned_metal_bytes),
            fmt_bytes(rt.hardware.hip_reserved_bytes),
            fmt_bytes(rt.hardware.hip_budget_bytes),
            fmt_bytes(rt.hardware.pinned_hip_bytes),
        )),
        Line::from(format!(
            "Pool Counters: cold_loads={} ({:.1}s) evictions={} load_failures={} crashes={}",
            rm.cold_loads_total,
            rm.cold_load_seconds_sum,
            rm.evictions_total,
            rm.load_failures_total,
            rm.crashes_total,
        )),
    ];
    if let Some(c) = child {
        lines.extend(server_health_lines(
            c,
            cm.unwrap_or(&ServerCounters::default()),
        ));
    }
    lines
}

fn server_health_lines(srv: &ServerStatus, m: &ServerCounters) -> Vec<Line<'static>> {
    vec![
        Line::from(format!(
            "Watchdog ({}): enabled={} timeout={}s tripped={} trips={} stall={}ms op={}",
            srv.model_id,
            srv.status.watchdog_enabled,
            srv.status.watchdog_timeout_sec,
            srv.status.watchdog_tripped,
            srv.status.watchdog_trips_total,
            srv.status.watchdog_stall_ms,
            if srv.status.watchdog_op.is_empty() {
                "-"
            } else {
                &srv.status.watchdog_op
            }
        )),
        Line::from(format!(
            "Requests: total={} prompt_tok={} output_tok={} dur_sum={:.1}s keep_awake={}",
            m.requests_total,
            m.prompt_tokens_total,
            m.output_tokens_total,
            m.request_duration_seconds_sum,
            srv.status.keep_awake_active,
        )),
    ]
}

fn centered_rect(width_pct: u16, height: u16, area: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Fill(1),
            Constraint::Length(height.min(area.height)),
            Constraint::Fill(1),
        ])
        .split(area);
    let horiz = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Fill(1),
            Constraint::Percentage(width_pct),
            Constraint::Fill(1),
        ])
        .split(vert[1]);
    horiz[1]
}

fn render_modal(frame: &mut Frame, area: Rect, modal: &ModalState, theme: Theme) {
    let (title, height, lines): (&str, u16, Vec<Line>) = match modal {
        ModalState::None => return,
        ModalState::Help => (
            "Help - Keybindings",
            12,
            vec![
                Line::from("1 / 2 / 3        Switch Overview / Slots & KV / Hardware"),
                Line::from("Tab / Shift-Tab  Cycle tabs"),
                Line::from("j / k, Up / Down Select model in router table"),
                Line::from("l / u / U        Load / unload / force-unload model"),
                Line::from("m / R            Release memory / reload router config"),
                Line::from("Space / + / -    Pause polling / adjust interval"),
                Line::from("r / ? / q        Force refresh / toggle help / quit"),
                Line::from(""),
                Line::from(Span::styled(
                    "Press Esc, Enter, ?, or q to close",
                    theme.muted_style(),
                )),
            ],
        ),
        ModalState::ConfirmLoad { model } => (
            "Confirm Model Load",
            7,
            vec![
                Line::from(format!("Cold-load model '{model}'?")),
                Line::from("This may evict idle unpinned models if memory is tight."),
                Line::from(""),
                Line::from(Span::styled(
                    "[y/Enter] Load    [n/Esc] Cancel",
                    theme.accent_style(),
                )),
            ],
        ),
        ModalState::ConfirmUnload { model, force } => (
            if *force {
                "Confirm FORCE Model Unload"
            } else {
                "Confirm Model Unload"
            },
            7,
            vec![
                Line::from(format!("Unload model '{model}' (force={force})?")),
                Line::from(if *force {
                    "WARNING: Force unload terminates active in-flight requests."
                } else {
                    "Returns 409 model_busy if requests are active."
                }),
                Line::from(""),
                Line::from(Span::styled(
                    "[y/Enter] Confirm    [f] Force=true    [n/Esc] Cancel",
                    if *force {
                        theme.err_style()
                    } else {
                        theme.warn_style()
                    },
                )),
            ],
        ),
        ModalState::ConfirmMemoryRelease { is_router, scope } => (
            "Confirm Memory Release",
            8,
            if *is_router {
                vec![
                    Line::from(format!("Release router idle memory (scope: {scope})?")),
                    Line::from("Select scope: [a] all   [m] metal   [h] hip"),
                    Line::from(""),
                    Line::from(Span::styled(
                        "[y/Enter] Release    [n/Esc] Cancel",
                        theme.warn_style(),
                    )),
                ]
            } else {
                vec![
                    Line::from("Release idle engine memory and KV buffers?"),
                    Line::from("Active requests are never interrupted."),
                    Line::from(""),
                    Line::from(Span::styled(
                        "[y/Enter] Release    [n/Esc] Cancel",
                        theme.warn_style(),
                    )),
                ]
            },
        ),
        ModalState::ConfirmRouterReload => (
            "Confirm Router Reload",
            7,
            vec![
                Line::from("Reload router configuration from disk (POST /v1/router/reload)?"),
                Line::from("Running models stay loaded unless removed/changed."),
                Line::from(""),
                Line::from(Span::styled(
                    "[y/Enter] Reload    [n/Esc] Cancel",
                    theme.warn_style(),
                )),
            ],
        ),
    };

    let popup = centered_rect(72, height, area);
    frame.render_widget(Clear, popup);
    let p = Paragraph::new(lines)
        .block(theme.block(title))
        .wrap(Wrap { trim: true });
    frame.render_widget(p, popup);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    use crate::client::api::{
        BatchStats, DaemonStatusJson, EngineRuntimeStatus, KvPoolStats, KvSwapStats,
        LayerSplitPipelineStats, MoeCacheStats, PrefixCacheStats, RouterHardware, RouterModelSlot,
    };
    use crate::client::prom::ThroughputRates;
    use crate::top::state::{LocalHardware, PollPayload};

    fn sample_uma() -> UmaStats {
        let gib = 1024_u64 * 1024 * 1024;
        UmaStats {
            total_bytes: 128 * gib,
            wired_bytes: 16 * gib,
            active_bytes: 24 * gib,
            inactive_bytes: 8 * gib,
            compressed_bytes: 4 * gib,
            free_bytes: 76 * gib,
            used_bytes: 44 * gib,
            metal_wired_limit_bytes: 96 * gib,
        }
    }

    fn sample_daemon() -> DaemonTelemetry {
        let gib = 1024_u64 * 1024 * 1024;
        DaemonTelemetry {
            product_name: "AMD Radeon AI PRO R9700".to_string(),
            pci_id: "1002:7551".to_string(),
            gfx_target: "gfx1201".to_string(),
            gpu_temp_c: Some(59.5),
            vram_used_bytes: Some(12 * gib),
            vram_total_bytes: Some(32 * gib),
            dart_used_bytes: 256 * 1024 * 1024,
            dart_pool_bytes: 2047 * 1024 * 1024,
            active_clients: 1,
            socket_path: "/tmp/macrdnad.sock".to_string(),
        }
    }

    fn sample_server_status(id: &str) -> ServerStatus {
        ServerStatus {
            model_id: id.to_string(),
            registration: "ready".to_string(),
            mode: "layer-split".to_string(),
            fit_reason: Some("dual-GPU balanced".to_string()),
            zero_copy: true,
            vision: true,
            video: false,
            audio: false,
            audio_vlm: false,
            tts: false,
            status: EngineRuntimeStatus {
                phase: "active".to_string(),
                active_requests: 1,
                queued_requests: 0,
                keep_awake_active: true,
                watchdog_enabled: true,
                watchdog_timeout_sec: 30,
                watchdog_tripped: false,
                watchdog_trips_total: 0,
                watchdog_stall_ms: 0,
                watchdog_op: "decode".to_string(),
            },
            prefix_cache: PrefixCacheStats {
                entries: 3,
                bytes: 2 * 1024 * 1024,
                hits: 14,
                misses: 2,
                saved_tokens: 4096,
                disk_enabled: true,
                disk_entries: 1,
                disk_bytes: 8 * 1024 * 1024,
                disk_hits: 1,
                ..PrefixCacheStats::default()
            },
            batch: BatchStats {
                batch_size: 2,
                max_batch_size: 8,
                decoding_slots: 1,
                prefilling_slots: 1,
                spec_mode_active: true,
            },
            kv_pool: KvPoolStats {
                block_size: 16,
                total_blocks: 512,
                initial_blocks: 256,
                max_blocks: 1024,
                grow_count: 2,
                used_blocks: 200,
                warm_blocks: 100,
                free_blocks: 212,
                kv_type_k: "q8_0".to_string(),
                kv_type_v: "q8_0".to_string(),
                state_format: "f16".to_string(),
                cached_state_format: "q8_0".to_string(),
                ..KvPoolStats::default()
            },
            kv_swap: KvSwapStats {
                disk_enabled: true,
                ram_entries: 2,
                ram_bytes: 4 * 1024 * 1024,
                disk_entries: 1,
                disk_bytes: 8 * 1024 * 1024,
                ..KvSwapStats::default()
            },
            moe_cache: MoeCacheStats {
                enabled: true,
                cold_tier: "ram".to_string(),
                slots_per_layer: 8,
                total_experts: 64,
                n_cached_layers: 28,
                hit_rate: 0.875,
                hits: 70,
                misses: 10,
                ..MoeCacheStats::default()
            },
            layer_split_pipeline: Some(LayerSplitPipelineStats {
                enabled: true,
                microbatch_steps: 24,
                solo_attempts: 4,
                solo_hits: 3,
                solo_misses: 1,
                solo_rollbacks: 0,
            }),
        }
    }

    fn sample_router_state() -> AppState {
        let mut st = AppState::new(
            "http://127.0.0.1:8080".to_string(),
            "/tmp/macrdnad.sock".to_string(),
            true,
            ActiveTab::Overview,
            1000,
            None,
            false,
        );
        let rs = RouterStatus {
            status: "ok".to_string(),
            mode: "router".to_string(),
            auto_policy: "lru".to_string(),
            keep_awake_active: true,
            hardware: RouterHardware {
                host_ram_bytes: 128 * 1024 * 1024 * 1024,
                metal_budget_bytes: 96 * 1024 * 1024 * 1024,
                metal_reserved_bytes: 20 * 1024 * 1024 * 1024,
                pinned_metal_bytes: 4 * 1024 * 1024 * 1024,
                hip_available: true,
                hip_budget_bytes: 30 * 1024 * 1024 * 1024,
                hip_reserved_bytes: 12 * 1024 * 1024 * 1024,
                pinned_hip_bytes: 0,
                loaded_count: 2,
                max_loaded: 4,
                daemon: Some(DaemonStatusJson {
                    online: true,
                    product_name: "AMD Radeon AI PRO R9700".to_string(),
                    pci_id: "1002:7551".to_string(),
                    gfx_target: "gfx1201".to_string(),
                    active_clients: 1,
                    gpu_temp_c: Some(61.5),
                    vram_used_bytes: Some(12 * 1024 * 1024 * 1024),
                    vram_total_bytes: Some(32 * 1024 * 1024 * 1024),
                    dart_used_bytes: 256 * 1024 * 1024,
                    dart_pool_bytes: 2047 * 1024 * 1024,
                }),
            },
            models: vec![
                RouterModelSlot {
                    id: "qwen3-32b-q4".to_string(),
                    state: "ready".to_string(),
                    pinned: true,
                    active_requests: 1,
                    mode: Some("layer-split".to_string()),
                    context_length: Some(32768),
                    metal_reserved_bytes: 12 * 1024 * 1024 * 1024,
                    hip_reserved_bytes: 12 * 1024 * 1024 * 1024,
                    ..RouterModelSlot::default()
                },
                RouterModelSlot {
                    id: "gemma4-26b-mlx4".to_string(),
                    state: "ready".to_string(),
                    mode: Some("single-metal".to_string()),
                    context_length: Some(16384),
                    metal_reserved_bytes: 8 * 1024 * 1024 * 1024,
                    idle_remaining_ms: Some(180_000),
                    ..RouterModelSlot::default()
                },
                RouterModelSlot {
                    id: "whisper-large-v3".to_string(),
                    state: "unloaded".to_string(),
                    ..RouterModelSlot::default()
                },
            ],
        };
        st.apply_poll_update(
            PollPayload::ConnectedRouter {
                status: Box::new(rs),
                router_metrics: RouterCounters {
                    loaded_models: 2,
                    cold_loads_total: 4,
                    evictions_total: 1,
                    ..RouterCounters::default()
                },
                polled_model_id: Some("qwen3-32b-q4".to_string()),
                selected_child_status: Some(Box::new(sample_server_status("qwen3-32b-q4"))),
                selected_child_metrics: Some(ServerCounters::default()),
                selected_child_slots: Some(vec![SlotInfo {
                    id: 0,
                    is_processing: true,
                    n_ctx: 32768,
                    id_task: 7,
                    n_past: 1024,
                    n_decoded: 128,
                    has_snapshot: true,
                    snapshot_tokens: 512,
                }]),
                child_not_loaded: false,
                rates: ThroughputRates {
                    decode_tok_s: 42.5,
                    prompt_tok_s: 820.0,
                    spec_accept_pct: Some(72.0),
                },
                hardware: LocalHardware {
                    uma: Some(sample_uma()),
                    daemon: None,
                },
            },
            Instant::now(),
        );
        st
    }

    #[test]
    fn renders_router_overview_100x30() {
        let st = sample_router_state();
        let text = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(text.contains("ROUTER"));
        assert!(text.contains("CONNECTED"));
        assert!(text.contains("Apple Silicon UMA"));
        assert!(text.contains("AMD R9700 eGPU"));
        assert!(text.contains("qwen3-32b-q4"));
        assert!(text.contains("gemma4-26b-mlx4"));
        assert!(text.contains("whisper-large-v3"));
        assert!(text.contains("Decode 42.5 tok/s"));
    }

    #[test]
    fn renders_single_server_overview_100x30() {
        let mut st = AppState::new(
            "http://127.0.0.1:8080".to_string(),
            "/tmp/macrdnad.sock".to_string(),
            true,
            ActiveTab::Overview,
            1000,
            None,
            false,
        );
        st.apply_poll_update(
            PollPayload::ConnectedServer {
                status: Box::new(sample_server_status("gemma4-26b-mlx4")),
                metrics: ServerCounters::default(),
                slots: Vec::new(),
                rates: ThroughputRates {
                    decode_tok_s: 55.0,
                    prompt_tok_s: 1200.0,
                    spec_accept_pct: None,
                },
                hardware: LocalHardware {
                    uma: Some(sample_uma()),
                    daemon: Some(sample_daemon()),
                },
            },
            Instant::now(),
        );
        let text = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(text.contains("SERVER"));
        assert!(text.contains("gemma4-26b-mlx4"));
        assert!(text.contains("layer-split"));
        assert!(text.contains("active"));
    }

    #[test]
    fn renders_slots_and_unloaded_prompt() {
        let mut st = sample_router_state();
        st.active_tab = ActiveTab::Slots;
        let text = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(text.contains("Active Slots (qwen3-32b-q4)"));
        assert!(text.contains("PROC"));
        assert!(text.contains("grow"));
        assert!(text.contains("q8_0"));
        assert!(text.contains("87.5%"));

        // Unloaded child case
        if let ModeState::Router {
            selected_child_status,
            child_not_loaded,
            ..
        } = &mut st.mode
        {
            *selected_child_status = None;
            *child_not_loaded = true;
        }
        let unloaded_text = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(unloaded_text.contains("currently Unloaded"));
    }

    #[test]
    fn renders_hardware_tab_100x30() {
        let mut st = sample_router_state();
        st.active_tab = ActiveTab::Hardware;
        let text = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(text.contains("Apple Silicon Unified Memory"));
        assert!(text.contains("1002:7551"));
        assert!(text.contains("gfx1201"));
        assert!(text.contains("Watchdog"));
        assert!(text.contains("cold_loads="));
    }

    #[test]
    fn renders_disconnected_auth_error_and_hardware_only() {
        let mut st = AppState::new(
            "http://127.0.0.1:8080".to_string(),
            "/tmp/macrdnad.sock".to_string(),
            true,
            ActiveTab::Overview,
            1000,
            None,
            false,
        );
        st.apply_poll_update(
            PollPayload::Disconnected {
                error: "connection refused".to_string(),
                retry_in_ms: 2000,
                hardware: LocalHardware {
                    uma: Some(sample_uma()),
                    daemon: Some(sample_daemon()),
                },
            },
            Instant::now(),
        );
        let disc = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(disc.contains("RECONNECTING"));
        assert!(disc.contains("Apple Silicon UMA"));

        st.apply_poll_update(
            PollPayload::AuthFailed {
                message: "invalid bearer token".to_string(),
                hardware: LocalHardware::default(),
            },
            Instant::now(),
        );
        let auth = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(auth.contains("AUTH ERROR"));

        st.apply_poll_update(
            PollPayload::HardwareOnly {
                hardware: LocalHardware {
                    uma: Some(sample_uma()),
                    daemon: Some(sample_daemon()),
                },
            },
            Instant::now(),
        );
        let hw = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(hw.contains("LOCAL HW"));
        assert!(hw.contains("Hardware-only mode active"));
    }

    #[test]
    fn handles_narrow_50x14_and_compact_80x24() {
        let st = sample_router_state();
        let narrow = render_once_text(&st, &RenderOpts::default(), 50, 14);
        assert!(narrow.contains("Terminal too small"));

        let compact = render_once_text(&st, &RenderOpts::default(), 80, 24);
        assert!(compact.contains("ROUTER"));
        assert!(compact.contains("qwen3-32b-q4"));
    }

    #[test]
    fn renders_modal_and_strict_ascii_no_color() {
        let mut st = sample_router_state();
        st.modal = ModalState::ConfirmUnload {
            model: "qwen3-32b-q4".to_string(),
            force: false,
        };
        let opts = RenderOpts {
            no_color: true,
            ascii: true,
        };
        let text = render_once_text(&st, &opts, 100, 30);
        assert!(text.contains("Confirm Model Unload"));
        assert!(text.contains("qwen3-32b-q4"));
        assert!(
            text.is_ascii(),
            "expected strict ASCII output, got:\n{text}"
        );
    }

    #[test]
    fn router_models_table_scrolls_to_selected_row_at_80x24() {
        let mut st = AppState::new(
            "http://127.0.0.1:8080".to_string(),
            "/tmp/macrdnad.sock".to_string(),
            true,
            ActiveTab::Overview,
            1000,
            Some("model-09".to_string()),
            false,
        );
        let models: Vec<RouterModelSlot> = (0..10)
            .map(|i| RouterModelSlot {
                id: format!("model-{i:02}"),
                state: if i == 0 || i == 9 {
                    "ready".to_string()
                } else {
                    "unloaded".to_string()
                },
                ..RouterModelSlot::default()
            })
            .collect();
        let rs = RouterStatus {
            status: "ok".to_string(),
            mode: "router".to_string(),
            auto_policy: "lru".to_string(),
            hardware: RouterHardware::default(),
            models,
            ..RouterStatus::default()
        };
        st.apply_poll_update(
            PollPayload::ConnectedRouter {
                status: Box::new(rs),
                router_metrics: RouterCounters::default(),
                polled_model_id: Some("model-09".to_string()),
                selected_child_status: Some(Box::new(sample_server_status("model-09"))),
                selected_child_metrics: Some(ServerCounters::default()),
                selected_child_slots: Some(Vec::new()),
                child_not_loaded: false,
                rates: ThroughputRates::default(),
                hardware: LocalHardware::default(),
            },
            Instant::now(),
        );

        let text = render_once_text(&st, &RenderOpts::default(), 80, 24);
        assert!(
            text.contains("> model-09"),
            "expected scrolled table to display selected row model-09:\n{text}"
        );
    }

    #[test]
    fn renders_loading_unloading_and_last_error_in_overview_and_slots() {
        let mut st = AppState::new(
            "http://127.0.0.1:8080".to_string(),
            "/tmp/macrdnad.sock".to_string(),
            true,
            ActiveTab::Overview,
            1000,
            None,
            false,
        );
        let rs = RouterStatus {
            status: "ok".to_string(),
            mode: "router".to_string(),
            auto_policy: "lru".to_string(),
            hardware: RouterHardware::default(),
            models: vec![
                RouterModelSlot {
                    id: "loading-model".to_string(),
                    state: "loading".to_string(),
                    ..RouterModelSlot::default()
                },
                RouterModelSlot {
                    id: "failed-model".to_string(),
                    state: "unloaded".to_string(),
                    last_error: Some("insufficient Metal memory".to_string()),
                    ..RouterModelSlot::default()
                },
            ],
            ..RouterStatus::default()
        };
        st.apply_poll_update(
            PollPayload::ConnectedRouter {
                status: Box::new(rs),
                router_metrics: RouterCounters::default(),
                polled_model_id: Some("loading-model".to_string()),
                selected_child_status: None,
                selected_child_metrics: None,
                selected_child_slots: None,
                child_not_loaded: false,
                rates: ThroughputRates::default(),
                hardware: LocalHardware::default(),
            },
            Instant::now(),
        );

        let ov_loading = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(ov_loading.contains("Loading..."));
        st.active_tab = ActiveTab::Slots;
        let sl_loading = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(sl_loading.contains("is Loading..."));

        // Move to failed/unloaded model with last_error.
        st.active_tab = ActiveTab::Overview;
        st.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Char('j'),
            crossterm::event::KeyModifiers::NONE,
        ));
        let ov_err = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(ov_err.contains("Last error: insufficient Metal memory"));
        st.active_tab = ActiveTab::Slots;
        let sl_err = render_once_text(&st, &RenderOpts::default(), 100, 30);
        assert!(sl_err.contains("Last error: insufficient Metal memory"));
    }
}
