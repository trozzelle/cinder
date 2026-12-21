import type { CinderTransport } from '../../transport/types';
import { LorasAndOverlaysPanel } from './LorasAndOverlaysPanel';
import { ModelPoolTable } from './ModelPoolTable';
import { PullModelBar } from './PullModelBar';

export interface ModelsWorkspaceProps {
  transport: CinderTransport;
}

export function ModelsWorkspace({ transport }: ModelsWorkspaceProps) {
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

        <PullModelBar transport={transport} />

        <ModelPoolTable transport={transport} />

        <LorasAndOverlaysPanel transport={transport} />
      </div>
    </div>
  );
}
