import { Download, X } from 'lucide-react';
import { useState, type FormEvent } from 'react';
import { Button } from '../../design-system/Button';
import { Card } from '../../design-system/Card';
import { MeterBar } from '../../design-system/MeterBar';
import { formatBytes } from '../../lib/format';
import { usePullStore } from '../../stores/pull';
import { useTelemetryStore } from '../../stores/telemetry';
import type { CinderTransport } from '../../transport/types';

export interface PullModelBarProps {
  transport: CinderTransport;
}

export function PullModelBar({ transport }: PullModelBarProps) {
  const serverMode = useTelemetryStore((s) => s.serverMode);
  const pulling = usePullStore((s) => s.pulling);
  const repo = usePullStore((s) => s.repo);
  const progress = usePullStore((s) => s.progress);
  const error = usePullStore((s) => s.error);
  const startPull = usePullStore((s) => s.startPull);
  const cancelPull = usePullStore((s) => s.cancelPull);

  const [repoInput, setRepoInput] = useState(() => usePullStore.getState().repo);

  if (serverMode !== 'router') {
    return null;
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const target = repoInput.trim();
    if (!target || pulling) return;
    void startPull(target, transport);
  }

  const displayedRepo = pulling ? repo : repoInput;
  const pct =
    progress?.total && progress.total > 0 && progress.completed != null
      ? Math.round((100 * progress.completed) / progress.total)
      : progress?.status === 'success'
        ? 100
        : 0;

  return (
    <Card title="Pull Model from Hugging Face" subtitle="Streams /api/pull NDJSON progress directly into Cinder cache">
      <form onSubmit={handleSubmit} className="flex flex-wrap items-center gap-2">
        <input
          type="text"
          value={displayedRepo}
          onChange={(e) => setRepoInput(e.target.value)}
          disabled={pulling}
          placeholder="org/model (e.g. mlx-community/Qwen3-8B-4bit)"
          className="min-w-[260px] flex-1 rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-[12.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
        />
        {pulling ? (
          <Button variant="danger" size="md" type="button" onClick={cancelPull}>
            <X className="h-3.5 w-3.5" />
            <span>Cancel</span>
          </Button>
        ) : (
          <Button type="submit" variant="primary" size="md" disabled={!repoInput.trim()}>
            <Download className="h-3.5 w-3.5" />
            <span>Pull</span>
          </Button>
        )}
      </form>

      {progress && (
        <div className="mt-3">
          <MeterBar
            label={pulling && repo ? `${repo}: ${progress.status}` : progress.status}
            valueLabel={
              progress.total
                ? `${pct}% (${formatBytes(progress.completed)} / ${formatBytes(progress.total)})`
                : `${pct}%`
            }
            pct={pct}
            tone={progress.status === 'success' ? 'green' : 'accent'}
          />
        </div>
      )}

      {error && !pulling && (
        <div className="mt-2 rounded-[7px] bg-[var(--status-red-bg)] px-3 py-1.5 text-[11.5px] text-[var(--status-red)]">
          {error}
        </div>
      )}
    </Card>
  );
}
