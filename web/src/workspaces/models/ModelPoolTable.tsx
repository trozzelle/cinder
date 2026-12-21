import { RefreshCw, Search, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Badge, type BadgeTone } from '../../design-system/Badge';
import { Button } from '../../design-system/Button';
import { Card } from '../../design-system/Card';
import { ConfirmDialog } from '../../design-system/ConfirmDialog';
import { formatGiB } from '../../lib/format';
import { useTelemetryStore } from '../../stores/telemetry';
import { useUiStore } from '../../stores/ui';
import { ModelBusyError, type CinderTransport } from '../../transport/types';

export interface ModelPoolTableProps {
  transport: CinderTransport;
}

interface PoolRow {
  id: string;
  state: string;
  mode: string;
  metalBytes: number;
  hipBytes: number;
  contextLength: number;
  pinned: boolean;
  activeRequests: number;
}

function isResidentState(state: string): boolean {
  return state === 'ready' || state === 'idle' || state === 'active';
}

function badgeToneForState(state: string): BadgeTone {
  if (isResidentState(state)) return 'green';
  if (state === 'loading' || state === 'starting') return 'amber';
  if (state === 'error' || state === 'failed') return 'red';
  return 'neutral';
}

type PendingAction =
  | { kind: 'load'; modelId: string }
  | { kind: 'unload'; modelId: string; force: boolean }
  | { kind: 'reload' }
  | null;

export function ModelPoolTable({ transport }: ModelPoolTableProps) {
  const serverMode = useTelemetryStore((s) => s.serverMode);
  const routerModels = useTelemetryStore((s) => s.routerStatus?.models ?? null);
  const models = useTelemetryStore((s) => s.models);
  const pollOnce = useTelemetryStore((s) => s.pollOnce);
  const pushToast = useUiStore((s) => s.pushToast);

  const [search, setSearch] = useState('');
  const [stateFilter, setStateFilter] = useState<'all' | 'ready' | 'unloaded'>('all');
  const [releaseDevice, setReleaseDevice] = useState<'all' | 'metal' | 'hip'>('all');
  const [pending, setPending] = useState<PendingAction>(null);
  const [busy, setBusy] = useState(false);

  const rows = useMemo<PoolRow[]>(() => {
    if (routerModels && routerModels.length > 0) {
      return routerModels.map((m) => ({
        id: m.id,
        state: m.state,
        mode: m.mode ?? 'auto',
        metalBytes: m.metal_reserved_bytes,
        hipBytes: m.hip_reserved_bytes,
        contextLength: m.context_length ?? 0,
        pinned: m.pinned,
        activeRequests: m.active_requests,
      }));
    }
    return models.map((m) => ({
      id: m.id,
      state: m.state ?? (m.loaded ? 'ready' : 'unloaded'),
      mode: m.mode ?? 'auto',
      metalBytes: m.estimated_metal_bytes ?? 0,
      hipBytes: m.estimated_hip_bytes ?? 0,
      contextLength: m.context_length ?? m.max_model_len ?? 0,
      pinned: m.pinned ?? false,
      activeRequests: 0,
    }));
  }, [models, routerModels]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return rows.filter((r) => {
      if (q && !r.id.toLowerCase().includes(q)) return false;
      if (stateFilter === 'ready' && !isResidentState(r.state)) return false;
      if (stateFilter === 'unloaded' && r.state !== 'unloaded') return false;
      return true;
    });
  }, [rows, search, stateFilter]);

  async function executePending() {
    if (!pending) return;
    setBusy(true);
    try {
      if (pending.kind === 'load') {
        const res = await transport.loadModel(pending.modelId);
        pushToast(res.summary, 'success');
        setPending(null);
      } else if (pending.kind === 'unload') {
        const res = await transport.unloadModel(pending.modelId, pending.force);
        pushToast(res.summary, 'success');
        setPending(null);
      } else if (pending.kind === 'reload') {
        const res = await transport.reloadRouter();
        pushToast(res.summary, 'success');
        setPending(null);
      }
      await pollOnce(transport);
    } catch (err) {
      if (
        err instanceof ModelBusyError &&
        pending.kind === 'unload' &&
        !pending.force
      ) {
        setPending({ kind: 'unload', modelId: pending.modelId, force: true });
        return;
      }
      pushToast(err instanceof Error ? err.message : 'Action failed', 'error');
      setPending(null);
    } finally {
      setBusy(false);
    }
  }

  async function handleReleaseIdle() {
    setBusy(true);
    try {
      const res = await transport.releaseMemory(releaseDevice, false);
      pushToast(res.summary, 'success');
      await pollOnce(transport);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Memory release failed', 'error');
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Card
        title="Model Pool"
        subtitle={`${rows.length} model(s) registered`}
        actions={
          <div className="flex flex-wrap items-center gap-1.5">
            <select
              aria-label="Release device scope"
              value={releaseDevice}
              onChange={(e) => setReleaseDevice(e.target.value as 'all' | 'metal' | 'hip')}
              className="h-7 rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 text-[11.5px]"
            >
              <option value="all">all</option>
              <option value="metal">metal</option>
              <option value="hip">hip</option>
            </select>
            <Button
              variant="secondary"
              size="sm"
              disabled={busy}
              onClick={() => void handleReleaseIdle()}
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Release Idle</span>
            </Button>
            {serverMode === 'router' && (
              <Button
                variant="secondary"
                size="sm"
                disabled={busy}
                onClick={() => setPending({ kind: 'reload' })}
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Reload Config</span>
              </Button>
            )}
          </div>
        }
        padded={false}
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-3.5 py-2.5">
          <div className="relative min-w-[200px] flex-1 max-w-xs">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter models…"
              className="w-full rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] py-1 pr-2.5 pl-8 text-[12px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
            />
          </div>
          <div className="flex items-center gap-1 rounded-[7px] bg-[var(--bg-subtle)] p-0.5 text-[11.5px]">
            {(['all', 'ready', 'unloaded'] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setStateFilter(f)}
                className={`cursor-pointer rounded-[5px] px-2.5 py-0.5 capitalize ${
                  stateFilter === f
                    ? 'bg-[var(--bg-surface)] font-medium text-[var(--text-primary)] shadow-2xs'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[11px] font-semibold text-[var(--text-muted)] uppercase">
                <th className="px-3.5 py-2">Model</th>
                <th className="px-3.5 py-2">State</th>
                <th className="px-3.5 py-2">Placement</th>
                <th className="px-3.5 py-2">Metal</th>
                <th className="px-3.5 py-2">R9700</th>
                <th className="px-3.5 py-2">Context</th>
                <th className="px-3.5 py-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-3.5 py-5 text-center text-[var(--text-muted)]">
                    No matching models
                  </td>
                </tr>
              ) : (
                filtered.map((row) => (
                  <tr key={row.id} className="hover:bg-[var(--bg-subtle)]/50">
                    <td className="px-3.5 py-2.5 font-medium text-[var(--text-primary)]">
                      <div>{row.id}</div>
                      {row.pinned && (
                        <span className="text-[10.5px] text-[var(--accent-primary)]">pinned</span>
                      )}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <Badge tone={badgeToneForState(row.state)}>{row.state}</Badge>
                    </td>
                    <td className="px-3.5 py-2.5 font-mono text-[11.5px] text-[var(--text-secondary)]">
                      {row.mode}
                    </td>
                    <td className="px-3.5 py-2.5 font-mono text-[11.5px] tabular-nums">
                      {row.metalBytes > 0 ? formatGiB(row.metalBytes) : '—'}
                    </td>
                    <td className="px-3.5 py-2.5 font-mono text-[11.5px] tabular-nums">
                      {row.hipBytes > 0 ? formatGiB(row.hipBytes) : '—'}
                    </td>
                    <td className="px-3.5 py-2.5 font-mono text-[11.5px] tabular-nums">
                      {row.contextLength > 0 ? row.contextLength.toLocaleString() : '—'}
                    </td>
                    <td className="px-3.5 py-2.5 text-right">
                      {serverMode !== 'router' ? (
                        <span className="text-[11px] text-[var(--text-muted)]">Router only</span>
                      ) : isResidentState(row.state) || row.state === 'loading' ? (
                        <Button
                          variant="secondary"
                          size="xs"
                          aria-label={`Unload ${row.id}`}
                          onClick={() =>
                            setPending({ kind: 'unload', modelId: row.id, force: false })
                          }
                        >
                          Unload
                        </Button>
                      ) : (
                        <Button
                          variant="primary"
                          size="xs"
                          aria-label={`Load ${row.id}`}
                          onClick={() => setPending({ kind: 'load', modelId: row.id })}
                        >
                          Load
                        </Button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Card>

      <ConfirmDialog
        open={pending !== null}
        onOpenChange={(open) => {
          if (!open) setPending(null);
        }}
        title={
          pending?.kind === 'load'
            ? `Load ${pending.modelId}?`
            : pending?.kind === 'unload'
              ? pending.force
                ? `Force Unload ${pending.modelId}?`
                : `Unload ${pending.modelId}?`
              : 'Reload Router Configuration?'
        }
        description={
          pending?.kind === 'load'
            ? `Allocate Metal / R9700 memory and start ${pending.modelId}.`
            : pending?.kind === 'unload'
              ? pending.force
                ? `${pending.modelId} has active in-flight requests (409 model_busy). Force unloading will cancel active requests.`
                : `Gracefully drain and unload ${pending.modelId}.`
              : 'Re-read router.toml and reconcile configured models without dropping healthy slots.'
        }
        confirmLabel={
          pending?.kind === 'unload' && pending.force ? 'Force Unload' : 'Confirm'
        }
        danger={pending?.kind === 'unload'}
        busy={busy}
        onConfirm={executePending}
      />
    </>
  );
}
