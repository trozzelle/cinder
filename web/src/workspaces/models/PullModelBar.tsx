import { Download, X } from 'lucide-react';
import { useRef, useState, type FormEvent } from 'react';
import { Button } from '../../design-system/Button';
import { Card } from '../../design-system/Card';
import { MeterBar } from '../../design-system/MeterBar';
import { formatBytes } from '../../lib/format';
import { useTelemetryStore } from '../../stores/telemetry';
import { useUiStore } from '../../stores/ui';
import type { CinderTransport, PullProgressEvent } from '../../transport/types';

export interface PullModelBarProps {
  transport: CinderTransport;
}

export function PullModelBar({ transport }: PullModelBarProps) {
  const pushToast = useUiStore((s) => s.pushToast);
  const pollOnce = useTelemetryStore((s) => s.pollOnce);

  const [repoInput, setRepoInput] = useState('');
  const [pulling, setPulling] = useState(false);
  const [progress, setProgress] = useState<PullProgressEvent | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const target = repoInput.trim();
    if (!target || pulling) return;

    const ac = new AbortController();
    abortRef.current = ac;
    setPulling(true);
    setProgress({ status: 'starting' });

    try {
      await transport.pullModel(target, {
        signal: ac.signal,
        onProgress: (ev) => setProgress(ev),
      });
      pushToast(`Pulled ${target}`, 'success');
      await pollOnce(transport);
    } catch (err) {
      if (!ac.signal.aborted) {
        pushToast(err instanceof Error ? err.message : 'Model pull failed', 'error');
      } else {
        pushToast(`Cancelled pull for ${target}`, 'info');
      }
    } finally {
      abortRef.current = null;
      setPulling(false);
    }
  }

  function handleCancel() {
    abortRef.current?.abort();
  }

  const pct =
    progress?.total && progress.total > 0 && progress.completed != null
      ? Math.round((100 * progress.completed) / progress.total)
      : progress?.status === 'success'
        ? 100
        : 0;

  return (
    <Card title="Pull Model from Hugging Face" subtitle="Streams /api/pull NDJSON progress directly into Cinder cache">
      <form onSubmit={(e) => void handleSubmit(e)} className="flex flex-wrap items-center gap-2">
        <input
          type="text"
          value={repoInput}
          onChange={(e) => setRepoInput(e.target.value)}
          disabled={pulling}
          placeholder="org/model (e.g. mlx-community/Qwen3-8B-4bit)"
          className="min-w-[260px] flex-1 rounded-[7px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-[12.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
        />
        {pulling ? (
          <Button variant="danger" size="md" onClick={handleCancel}>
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
            label={progress.status}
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
    </Card>
  );
}
