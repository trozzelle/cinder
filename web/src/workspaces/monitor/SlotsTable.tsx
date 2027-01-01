import { Badge } from '../../design-system/Badge';
import { Card } from '../../design-system/Card';
import { useTelemetryStore } from '../../stores/telemetry';
import type { CinderTransport } from '../../transport/types';

export interface SlotsTableProps {
  transport: CinderTransport;
}

export function SlotsTable({ transport }: SlotsTableProps) {
  const serverMode = useTelemetryStore((s) => s.serverMode);
  const routerModels = useTelemetryStore((s) => s.routerStatus?.models ?? null);
  const selectedModelId = useTelemetryStore((s) => s.selectedModelId);
  const childSlots = useTelemetryStore((s) => s.childSlots);
  const setSelectedModelId = useTelemetryStore((s) => s.setSelectedModelId);

  const readyModels = (routerModels ?? []).filter((m) => m.state === 'ready');

  const selector =
    serverMode === 'router' && readyModels.length > 0 ? (
      <select
        aria-label="Observer model"
        value={selectedModelId ?? ''}
        onChange={(e) => setSelectedModelId(e.target.value || null, transport)}
        className="rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-[11.5px] text-[var(--text-primary)]"
      >
        {readyModels.map((m) => (
          <option key={m.id} value={m.id}>
            {m.id}
          </option>
        ))}
      </select>
    ) : null;

  return (
    <Card title="Inference Slots" subtitle={selectedModelId ?? undefined} actions={selector} padded={false}>
      {childSlots.length === 0 ? (
        <div className="p-4 text-[12px] text-[var(--text-muted)]">
          No slot telemetry available for the selected model.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[11px] font-semibold text-[var(--text-muted)] uppercase">
                <th className="px-3.5 py-2">Slot</th>
                <th className="px-3.5 py-2">State</th>
                <th className="px-3.5 py-2">Task</th>
                <th className="px-3.5 py-2">Context</th>
                <th className="px-3.5 py-2">Decoded</th>
                <th className="px-3.5 py-2">Snapshot</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)] font-mono text-[11.5px] tabular-nums">
              {childSlots.map((slot) => (
                <tr key={slot.id} className="hover:bg-[var(--bg-subtle)]/50">
                  <td className="px-3.5 py-2 font-semibold">{slot.id}</td>
                  <td className="px-3.5 py-2">
                    <Badge tone={slot.is_processing ? 'green' : 'neutral'}>
                      {slot.is_processing ? 'Processing' : 'Idle'}
                    </Badge>
                  </td>
                  <td className="px-3.5 py-2">{slot.id_task >= 0 ? `#${slot.id_task}` : '—'}</td>
                  <td className="px-3.5 py-2">
                    {slot.n_past} / {slot.n_ctx}
                  </td>
                  <td className="px-3.5 py-2">{slot.n_decoded}</td>
                  <td className="px-3.5 py-2">
                    {slot.has_snapshot ? `${slot.snapshot_tokens} tok` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
