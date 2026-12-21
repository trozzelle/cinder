import { Card } from '../../design-system/Card';
import { SegmentedControl, type SegmentedOption } from '../../design-system/SegmentedControl';
import { FabricTopology } from '../../shell/FabricTopology';
import { useTelemetryStore } from '../../stores/telemetry';
import { useUiStore, type MonitorTab } from '../../stores/ui';
import type { CinderTransport } from '../../transport/types';
import { EngineSubsystemsGrid } from './EngineSubsystemsGrid';
import { LiveChartsGrid } from './LiveChartsGrid';
import { LogsConsole } from './LogsConsole';
import { SlotsTable } from './SlotsTable';

export interface MonitorWorkspaceProps {
  transport: CinderTransport;
}

export function MonitorWorkspace({ transport }: MonitorWorkspaceProps) {
  const monitorTab = useUiStore((s) => s.monitorTab);
  const setMonitorTab = useUiStore((s) => s.setMonitorTab);
  const logging = useTelemetryStore((s) => s.logging);

  const logsDot: 'red' | 'amber' | null = logging?.full_logging
    ? 'red'
    : logging?.log_prompts
      ? 'amber'
      : null;

  const tabs: ReadonlyArray<SegmentedOption<MonitorTab>> = [
    { value: 'overview', label: 'Overview' },
    { value: 'logs', label: 'Logs', dotTone: logsDot },
  ];

  return (
    <div className="flex-1 overflow-y-auto px-5 py-5">
      <div className="mx-auto max-w-6xl space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-[16px] font-semibold tracking-tight text-[var(--text-primary)]">
              Monitor
            </h1>
            <p className="text-[12px] text-[var(--text-muted)]">
              Live heterogeneous Apple Silicon Metal ⇄ external GPU telemetry, engine internals, and structured logs.
            </p>
          </div>
          <SegmentedControl
            ariaLabel="Monitor section"
            options={tabs}
            value={monitorTab}
            onChange={setMonitorTab}
          />
        </div>

        {monitorTab === 'overview' ? (
          <>
            <Card>
              <FabricTopology />
            </Card>

            <LiveChartsGrid />

            <EngineSubsystemsGrid />

            <SlotsTable transport={transport} />
          </>
        ) : (
          <LogsConsole transport={transport} />
        )}
      </div>
    </div>
  );
}
