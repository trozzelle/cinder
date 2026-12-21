import { useTelemetryStore } from '../../stores/telemetry';
import type { CinderTransport } from '../../transport/types';
import { LorasAndOverlaysPanel } from './LorasAndOverlaysPanel';
import { ModelPoolTable } from './ModelPoolTable';
import { PullModelBar } from './PullModelBar';

export interface ModelsWorkspaceProps {
  transport: CinderTransport;
}

export function ModelsWorkspace({ transport }: ModelsWorkspaceProps) {
  const serverMode = useTelemetryStore((s) => s.serverMode);

  return (
    <div className="flex-1 overflow-y-auto px-5 py-5">
      <div className="mx-auto max-w-6xl space-y-4">
        <div>
          <h1 className="text-[16px] font-semibold tracking-tight text-[var(--text-primary)]">
            Models
          </h1>
          <p className="text-[12px] text-[var(--text-muted)]">
            Pull Hugging Face models, manage loaded Metal / R9700 pool slots, and configure LoRAs & custom overlays.
          </p>
        </div>

        {serverMode !== 'router' && (
          <div
            data-testid="single-server-models-notice"
            className="rounded-[10px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 px-4 py-3 text-[12px] text-[var(--text-secondary)]"
          >
            Single-server mode active. Multi-model pool lifecycle and Hugging Face pull require{' '}
            <code className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--text-primary)]">
              cinder serve --router
            </code>
            . Idle memory release and runtime LoRA inspection remain available.
          </div>
        )}

        <PullModelBar transport={transport} />

        <ModelPoolTable transport={transport} />

        <LorasAndOverlaysPanel transport={transport} />
      </div>
    </div>
  );
}
