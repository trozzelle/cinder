import * as Switch from '@radix-ui/react-switch';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Pause,
  Play,
  Trash2,
  X,
} from 'lucide-react';
import { Fragment, useEffect, useMemo, useRef, useState } from 'react';
import { Badge, type BadgeTone } from '../../design-system/Badge';
import { Button } from '../../design-system/Button';
import { Card } from '../../design-system/Card';
import { ConfirmDialog } from '../../design-system/ConfirmDialog';
import { useAuthStore } from '../../stores/auth';
import { filterLogRecords, useLogsStore } from '../../stores/logs';
import { useTelemetryStore } from '../../stores/telemetry';
import {
  AuthRequiredError,
  type CinderTransport,
  type LogLevel,
  type LogRecord,
} from '../../transport/types';

export interface LogsConsoleProps {
  transport: CinderTransport;
}

type PendingVerboseToggle = 'log_prompts' | 'full_logging' | null;

const LEVEL_OPTIONS: ReadonlyArray<{ value: LogLevel; label: string }> = [
  { value: 'error', label: 'Error' },
  { value: 'warn', label: 'Warn' },
  { value: 'info', label: 'Info' },
  { value: 'debug', label: 'Debug' },
];

function levelBadgeTone(level: LogLevel): BadgeTone {
  switch (level) {
    case 'error':
      return 'red';
    case 'warn':
      return 'amber';
    case 'info':
      return 'blue';
    case 'debug':
      return 'neutral';
  }
}

function formatLogTime(ts: string): string {
  const isoMatch = /T(\d{2}:\d{2}:\d{2}(?:\.\d{3})?)/.exec(ts);
  if (isoMatch?.[1]) {
    return isoMatch[1].length === 8 ? `${isoMatch[1]}.000` : isoMatch[1];
  }
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toISOString().slice(11, 23);
}

function formatFieldSummary(rec: LogRecord): string {
  const parts: string[] = [];
  if (rec.model) parts.push(`model=${rec.model}`);
  if (rec.fields) {
    for (const [k, v] of Object.entries(rec.fields)) {
      parts.push(`${k}=${String(v)}`);
    }
  }
  return parts.join(' ');
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard?.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable in restricted contexts
    }
  }

  return (
    <Button
      variant="ghost"
      size="xs"
      onClick={() => void handleCopy()}
      aria-label={label}
    >
      {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
      <span>{copied ? 'Copied' : 'Copy'}</span>
    </Button>
  );
}

export function LogsConsole({ transport }: LogsConsoleProps) {
  const authRequired = useAuthStore((s) => s.authRequired);
  const logging = useTelemetryStore((s) => s.logging);
  const serverMode = useTelemetryStore((s) => s.serverMode);
  const models = useTelemetryStore((s) => s.models);
  const routerModels = useTelemetryStore((s) => s.routerStatus?.models ?? null);

  const records = useLogsStore((s) => s.records);
  const streaming = useLogsStore((s) => s.streaming);
  const paused = useLogsStore((s) => s.paused);
  const error = useLogsStore((s) => s.error);
  const levelFilter = useLogsStore((s) => s.levelFilter);
  const componentFilter = useLogsStore((s) => s.componentFilter);
  const sourceModel = useLogsStore((s) => s.sourceModel);
  const searchQuery = useLogsStore((s) => s.searchQuery);
  const autoScroll = useLogsStore((s) => s.autoScroll);
  const configBusy = useLogsStore((s) => s.configBusy);

  const pushRecords = useLogsStore((s) => s.pushRecords);
  const startStream = useLogsStore((s) => s.startStream);
  const stopStream = useLogsStore((s) => s.stopStream);
  const togglePause = useLogsStore((s) => s.togglePause);
  const clear = useLogsStore((s) => s.clear);
  const setFilters = useLogsStore((s) => s.setFilters);
  const setAutoScroll = useLogsStore((s) => s.setAutoScroll);
  const updateLogConfig = useLogsStore((s) => s.updateLogConfig);

  const [pendingEnable, setPendingEnable] = useState<PendingVerboseToggle>(null);
  const [expandedRows, setExpandedRows] = useState<Record<string, boolean>>({});
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (paused || authRequired) {
      stopStream();
      return;
    }
    startStream(transport);
    return () => {
      stopStream();
    };
  }, [transport, paused, authRequired, sourceModel, startStream, stopStream]);

  useEffect(() => {
    const q = searchQuery.trim();
    if (!q || authRequired) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      void transport
        .getLogs({
          model: sourceModel.trim() || undefined,
          q,
          limit: 200,
        })
        .then((res) => {
          if (!cancelled && res.records.length > 0) {
            pushRecords(res.records);
          }
        })
        .catch((err) => {
          if (!cancelled && err instanceof AuthRequiredError) {
            useAuthStore.getState().requireAuth(err.message);
          }
        });
    }, 100);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [transport, authRequired, sourceModel, searchQuery, pushRecords]);

  const filteredRecords = useMemo(
    () => filterLogRecords(records, { levelFilter, componentFilter, searchQuery }),
    [records, levelFilter, componentFilter, searchQuery]
  );

  useEffect(() => {
    if (!autoScroll || !scrollContainerRef.current) return;
    scrollContainerRef.current.scrollTop = scrollContainerRef.current.scrollHeight;
  }, [autoScroll, filteredRecords.length]);

  const sourceModelChoices = useMemo(() => {
    if (serverMode !== 'router') return [];
    const seen = new Set<string>();
    const list: string[] = [];
    for (const m of routerModels ?? []) {
      if (m.id && !seen.has(m.id)) {
        seen.add(m.id);
        list.push(m.id);
      }
    }
    for (const m of models) {
      const canonicalId = m.custom_from ?? m.parent ?? m.profile_of ?? m.alias_of ?? m.id;
      if (canonicalId && !seen.has(canonicalId)) {
        seen.add(canonicalId);
        list.push(canonicalId);
      }
    }
    return list;
  }, [serverMode, routerModels, models]);

  useEffect(() => {
    if (
      serverMode === 'router' &&
      sourceModel &&
      sourceModelChoices.length > 0 &&
      !sourceModelChoices.includes(sourceModel)
    ) {
      setFilters({ sourceModel: '' });
    }
  }, [serverMode, sourceModel, sourceModelChoices, setFilters]);

  const componentChoices = useMemo(() => {
    const set = new Set<string>();
    for (const rec of records) {
      if (rec.component) set.add(rec.component);
    }
    if (componentFilter.trim()) set.add(componentFilter.trim());
    return Array.from(set).sort();
  }, [records, componentFilter]);

  const verboseCaptureActive = Boolean(logging?.full_logging || logging?.log_prompts);
  const fullLoggingLocked = Boolean(logging?.full_logging);
  const fullLoggingLockTitle =
    'Effective level (debug) and prompt capture are locked on while Full Logging is enabled. Disable Full Logging first to change.';

  const connectionBadge = (() => {
    if (paused) return { tone: 'amber' as BadgeTone, label: 'Paused' };
    if (authRequired) return { tone: 'amber' as BadgeTone, label: 'Auth required' };
    if (error) return { tone: 'red' as BadgeTone, label: error };
    if (streaming) return { tone: 'green' as BadgeTone, label: 'Live' };
    return { tone: 'neutral' as BadgeTone, label: 'Connecting' };
  })();

  function handleToggleLogPrompts(next: boolean) {
    if (next) {
      setPendingEnable('log_prompts');
      return;
    }
    void updateLogConfig(transport, { log_prompts: false });
  }

  function handleToggleFullLogging(next: boolean) {
    if (next) {
      setPendingEnable('full_logging');
      return;
    }
    void updateLogConfig(transport, { full_logging: false });
  }

  async function confirmPendingVerbose() {
    const target = pendingEnable;
    if (!target) return;
    setPendingEnable(null);
    if (target === 'full_logging') {
      await updateLogConfig(transport, { full_logging: true });
    } else {
      await updateLogConfig(transport, { log_prompts: true });
    }
  }

  function toggleRowExpand(rowKey: string) {
    setExpandedRows((prev) => ({ ...prev, [rowKey]: !prev[rowKey] }));
  }

  return (
    <div className="space-y-4">
      {verboseCaptureActive && (
        <div
          role="alert"
          data-testid="verbose-logging-banner"
          className={`flex flex-wrap items-center justify-between gap-3 rounded-[10px] border px-4 py-3 ${
            logging?.full_logging
              ? 'border-[var(--status-red)]/50 bg-[var(--status-red-bg)] text-[var(--status-red)]'
              : 'border-[var(--status-amber)]/50 bg-[var(--status-amber-bg)] text-[var(--status-amber)]'
          }`}
        >
          <div className="flex min-w-0 items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div className="space-y-0.5 text-[12px]">
              <div className="font-semibold">
                {logging?.full_logging
                  ? 'Full Verbose Logging Active — Untruncated Prompts & Outputs Recorded'
                  : 'Prompt Logging Active — Full Prompt Inputs Recorded'}
              </div>
              <p className="opacity-90">
                {logging?.full_logging
                  ? 'Verbose debug logging plus untruncated prompt inputs and model outputs are currently being recorded. Do not leave enabled with sensitive data.'
                  : 'Full prompt inputs are currently being recorded to logs. Disable when handling sensitive data.'}
              </p>
            </div>
          </div>
          <Button
            variant="danger"
            size="sm"
            disabled={configBusy}
            onClick={() =>
              void updateLogConfig(transport, {
                log_prompts: false,
                full_logging: false,
              })
            }
          >
            Disable Verbose Capture
          </Button>
        </div>
      )}

      {/* Runtime Logging Controls */}
      <Card
        title="Runtime Logging Controls"
        subtitle="Adjust server log verbosity and payload capture live without restarting."
        actions={
          logging ? (
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge tone="neutral">format: {logging.format}</Badge>
              {logging.file_enabled && <Badge tone="neutral">file sink</Badge>}
              {logging.os_log && <Badge tone="neutral">os_log</Badge>}
            </div>
          ) : null
        }
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-2 text-[12px]">
              <span className="font-medium text-[var(--text-secondary)]">Runtime Level</span>
              <select
                aria-label="Runtime log level"
                disabled={configBusy || fullLoggingLocked}
                title={fullLoggingLocked ? fullLoggingLockTitle : undefined}
                value={logging?.level ?? 'info'}
                onChange={(e) =>
                  void updateLogConfig(transport, { level: e.target.value as LogLevel })
                }
                className="rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-[12px] text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none disabled:cursor-not-allowed disabled:opacity-50"
              >
                {LEVEL_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <div className="flex items-center gap-2 text-[12px]">
              <span
                id="log-prompts-label"
                className="font-medium text-[var(--text-primary)]"
              >
                Log Prompts
              </span>
              <Switch.Root
                aria-label="Log Prompts"
                checked={Boolean(logging?.log_prompts)}
                disabled={configBusy || fullLoggingLocked}
                title={fullLoggingLocked ? fullLoggingLockTitle : undefined}
                onCheckedChange={handleToggleLogPrompts}
                className="relative h-5 w-9 cursor-pointer rounded-full bg-[var(--border-strong)] transition-colors disabled:cursor-not-allowed disabled:opacity-50 data-[state=checked]:bg-[var(--status-amber)]"
              >
                <Switch.Thumb className="block h-4 w-4 translate-x-0.5 rounded-full bg-white transition-transform data-[state=checked]:translate-x-4.5" />
              </Switch.Root>
            </div>

            <div className="flex items-center gap-2 text-[12px]">
              <span
                id="full-logging-label"
                className="font-medium text-[var(--text-primary)]"
              >
                Full Logging
              </span>
              <Switch.Root
                aria-label="Full Logging"
                checked={Boolean(logging?.full_logging)}
                disabled={configBusy}
                onCheckedChange={handleToggleFullLogging}
                className="relative h-5 w-9 cursor-pointer rounded-full bg-[var(--border-strong)] transition-colors disabled:opacity-50 data-[state=checked]:bg-[var(--status-red)]"
              >
                <Switch.Thumb className="block h-4 w-4 translate-x-0.5 rounded-full bg-white transition-transform data-[state=checked]:translate-x-4.5" />
              </Switch.Root>
            </div>
          </div>

          <div className="text-[11px] text-[var(--text-muted)]">
            {logging?.full_logging
              ? 'Effective level forced to debug while Full Logging is enabled.'
              : 'Prompts and outputs are omitted by default.'}
          </div>
        </div>
      </Card>

      {/* Filter & Stream Toolbar + Tabular Log Stream */}
      <Card padded={false}>
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-3.5 py-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Log source"
              value={sourceModel}
              onChange={(e) => setFilters({ sourceModel: e.target.value })}
              className="rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-[12px] text-[var(--text-primary)]"
            >
              <option value="">{serverMode === 'router' ? 'Router' : 'Server'}</option>
              {sourceModelChoices.map((id) => (
                <option key={id} value={id}>
                  {id}
                </option>
              ))}
            </select>

            <select
              aria-label="Level filter"
              value={levelFilter}
              onChange={(e) => setFilters({ levelFilter: e.target.value as LogLevel })}
              className="rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-[12px] text-[var(--text-primary)]"
            >
              <option value="debug">Debug+</option>
              <option value="info">Info+</option>
              <option value="warn">Warn+</option>
              <option value="error">Error</option>
            </select>

            <select
              aria-label="Component filter"
              value={componentFilter}
              onChange={(e) => setFilters({ componentFilter: e.target.value })}
              className="rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-[12px] text-[var(--text-primary)]"
            >
              <option value="">All components</option>
              {componentChoices.map((comp) => (
                <option key={comp} value={comp}>
                  {comp}
                </option>
              ))}
            </select>

            <div className="relative flex items-center">
              <input
                type="text"
                aria-label="Search logs"
                value={searchQuery}
                onChange={(e) => setFilters({ searchQuery: e.target.value })}
                placeholder="Search message, component, or request_id…"
                className="w-60 rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] py-1 pr-7 pl-2.5 font-mono text-[11.5px] text-[var(--text-primary)] placeholder:font-sans placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
              />
              {searchQuery && (
                <button
                  type="button"
                  aria-label="Clear search"
                  onClick={() => setFilters({ searchQuery: '' })}
                  className="absolute right-1.5 cursor-pointer rounded p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={connectionBadge.tone}>{connectionBadge.label}</Badge>

            <Button variant="secondary" size="xs" onClick={togglePause}>
              {paused ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
              <span>{paused ? 'Resume' : 'Pause'}</span>
            </Button>

            <label className="flex cursor-pointer items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)] select-none">
              <input
                type="checkbox"
                checked={autoScroll}
                onChange={(e) => setAutoScroll(e.target.checked)}
                className="accent-[var(--accent-primary)]"
              />
              <span>Auto-scroll</span>
            </label>

            <Button variant="ghost" size="xs" onClick={clear}>
              <Trash2 className="h-3 w-3" />
              <span>Clear</span>
            </Button>
          </div>
        </div>

        <div
          ref={scrollContainerRef}
          data-testid="logs-stream-container"
          className="max-h-[520px] overflow-auto font-mono text-[11.5px]"
        >
          {filteredRecords.length === 0 ? (
            <div className="px-4 py-10 text-center font-sans text-[12px] text-[var(--text-muted)]">
              {records.length === 0
                ? 'Waiting for structured log records…'
                : 'No log records match the current filters.'}
            </div>
          ) : (
            <table className="w-full border-collapse text-left">
              <tbody>
                {filteredRecords.map((rec) => {
                  const rowKey = `${rec.seq}:${rec.ts}`;
                  const expanded = Boolean(expandedRows[rowKey]);
                  const hasDetails = Boolean(
                    rec.fields || rec.input_payload || rec.output_payload || rec.model
                  );
                  const fieldSummary = formatFieldSummary(rec);
                  return (
                    <Fragment key={rowKey}>
                      <tr
                        data-testid={`log-row-${rec.seq}`}
                        onClick={() => toggleRowExpand(rowKey)}
                        className={`cursor-pointer border-b border-[var(--border-hairline)] transition-colors hover:bg-[var(--bg-hover)] ${
                          expanded ? 'bg-[var(--bg-subtle)]/70' : ''
                        }`}
                      >
                        <td className="w-5 py-1.5 pl-3 text-[var(--text-muted)]">
                          {hasDetails ? (
                            expanded ? (
                              <ChevronDown className="h-3 w-3" />
                            ) : (
                              <ChevronRight className="h-3 w-3" />
                            )
                          ) : null}
                        </td>
                        <td className="py-1.5 pr-2 whitespace-nowrap text-[var(--text-muted)] tabular-nums">
                          {formatLogTime(rec.ts)}
                        </td>
                        <td className="py-1.5 pr-2 whitespace-nowrap">
                          <Badge tone={levelBadgeTone(rec.level)} className="font-mono text-[10px]">
                            {rec.level.toUpperCase()}
                          </Badge>
                        </td>
                        <td className="py-1.5 pr-2 whitespace-nowrap text-[var(--text-secondary)]">
                          [{rec.component}]
                        </td>
                        <td className="py-1.5 pr-2 text-[var(--text-primary)]">
                          <div className="flex flex-wrap items-center gap-2">
                            <span>{rec.msg}</span>
                            {rec.request_id && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setFilters({ searchQuery: rec.request_id! });
                                }}
                                title="Filter logs to this request_id"
                                className="cursor-pointer rounded bg-[var(--status-blue-bg)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--status-blue)] hover:opacity-85"
                              >
                                {rec.request_id}
                              </button>
                            )}
                            {fieldSummary && (
                              <span className="text-[10.5px] text-[var(--text-muted)]">
                                {fieldSummary}
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                      {expanded && (
                        <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50">
                          <td colSpan={5} className="px-6 py-3">
                            <div className="space-y-2.5">
                              {rec.fields && (
                                <div>
                                  <div className="mb-1 flex items-center justify-between font-sans text-[10.5px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
                                    <span>Structured Fields</span>
                                    <CopyButton
                                      text={JSON.stringify(rec.fields, null, 2)}
                                      label="Copy structured fields"
                                    />
                                  </div>
                                  <pre className="overflow-x-auto rounded-[7px] border border-[var(--code-border)] bg-[var(--code-bg)] p-2 text-[11px] text-[var(--text-secondary)]">
                                    {JSON.stringify(rec.fields, null, 2)}
                                  </pre>
                                </div>
                              )}
                              {rec.input_payload && (
                                <div>
                                  <div className="mb-1 flex items-center justify-between font-sans text-[10.5px] font-semibold tracking-wider text-[var(--status-amber)] uppercase">
                                    <span>input_payload</span>
                                    <CopyButton
                                      text={rec.input_payload}
                                      label="Copy input payload"
                                    />
                                  </div>
                                  <pre className="max-h-48 overflow-auto rounded-[7px] border border-[var(--code-border)] bg-[var(--code-bg)] p-2 whitespace-pre-wrap text-[11px] text-[var(--text-primary)]">
                                    {rec.input_payload}
                                  </pre>
                                </div>
                              )}
                              {rec.output_payload && (
                                <div>
                                  <div className="mb-1 flex items-center justify-between font-sans text-[10.5px] font-semibold tracking-wider text-[var(--status-red)] uppercase">
                                    <span>output_payload</span>
                                    <CopyButton
                                      text={rec.output_payload}
                                      label="Copy output payload"
                                    />
                                  </div>
                                  <pre className="max-h-48 overflow-auto rounded-[7px] border border-[var(--code-border)] bg-[var(--code-bg)] p-2 whitespace-pre-wrap text-[11px] text-[var(--text-primary)]">
                                    {rec.output_payload}
                                  </pre>
                                </div>
                              )}
                              {!rec.fields && !rec.input_payload && !rec.output_payload && (
                                <div className="font-sans text-[11.5px] text-[var(--text-muted)]">
                                  No additional fields or payload captures on this record.
                                </div>
                              )}
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </Card>

      <ConfirmDialog
        open={pendingEnable !== null}
        onOpenChange={(open) => {
          if (!open) setPendingEnable(null);
        }}
        danger={true}
        size="lg"
        busy={configBusy}
        icon={<AlertTriangle className="h-5 w-5 shrink-0 text-[var(--status-red)]" />}
        title={
          pendingEnable === 'full_logging'
            ? 'Enable Full Verbose Logging?'
            : 'Enable Prompt Input Logging?'
        }
        description={
          pendingEnable === 'full_logging'
            ? 'Enabling --full-logging switches runtime severity to debug and records UNTRUNCATED prompt inputs and model outputs.'
            : 'Enabling --log-prompts records full prompt inputs into the in-memory log ring and configured log sinks.'
        }
        confirmLabel={
          pendingEnable === 'full_logging' ? 'Enable Full Logging' : 'Enable Log Prompts'
        }
        extraContent={
          <div className="rounded-[8px] border border-[var(--status-red)]/40 bg-[var(--status-red-bg)] p-3 text-[12px] text-[var(--status-red)]">
            <div className="flex items-center gap-1.5 font-semibold">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>Sensitive Data Warning</span>
            </div>
            <p className="mt-1 leading-relaxed">
              <code>--log-prompts</code> records full prompt inputs, and{' '}
              <code>--full-logging</code> enables verbose debug logging plus UNTRUNCATED inputs and
              outputs. Do not enable or leave active when processing sensitive data.
            </p>
          </div>
        }
        onConfirm={confirmPendingVerbose}
      />
    </div>
  );
}
