import { Card } from '../../design-system/Card';
import { FabricTopology } from '../../shell/FabricTopology';
import type { CinderTransport } from '../../transport/types';
import { EngineSubsystemsGrid } from './EngineSubsystemsGrid';
import { LiveChartsGrid } from './LiveChartsGrid';
import { SlotsTable } from './SlotsTable';

export interface MonitorWorkspaceProps {
  transport: CinderTransport;
}

export function MonitorWorkspace({ transport }: MonitorWorkspaceProps) {
  return (
    <div className="flex-1 overflow-y-auto px-5 py-5">
      <div className="mx-auto max-w-6xl space-y-4">
        <div>
          <h1 className="text-[16px] font-semibold tracking-tight text-[var(--text-primary)]">
            Monitor
          </h1>
          <p className="text-[12px] text-[var(--text-muted)]">
            Live heterogeneous Apple Silicon Metal 4 ⇄ Thunderbolt 5 ⇄ AMD R9700 telemetry and engine internals.
          </p>
        </div>

        <Card>
          <FabricTopology />
        </Card>

        <LiveChartsGrid />

        <EngineSubsystemsGrid />

        <SlotsTable transport={transport} />
      </div>
    </div>
  );
}
