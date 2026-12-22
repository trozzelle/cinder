import { X } from 'lucide-react';
import { Button } from '../design-system/Button';
import { SparklineCanvas } from '../design-system/SparklineCanvas';
import { useTelemetryStore } from '../stores/telemetry';
import { useUiStore } from '../stores/ui';
import { FabricTopology } from './FabricTopology';

export function ExpandableFabricDrawer() {
  const open = useUiStore((s) => s.fabricDrawerOpen);
  const setOpen = useUiStore((s) => s.setFabricDrawerOpen);

  const decodeHistory = useTelemetryStore((s) => s.decodeHistory);
  const umaHistory = useTelemetryStore((s) => s.umaHistory);

  if (!open) return null;

  return (
    <div
      data-testid="fabric-drawer"
      className="shrink-0 border-t border-[var(--border-strong)] bg-[var(--bg-elevated)] px-4 py-3 shadow-[var(--shadow-popover)]"
    >
      <div className="mx-auto max-w-6xl space-y-3">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 flex-1">
            <FabricTopology compact />
          </div>
          <Button
            variant="ghost"
            size="xs"
            aria-label="Close fabric drawer"
            onClick={() => setOpen(false)}
          >
            <X className="h-3.5 w-3.5" />
          </Button>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
            <SparklineCanvas
              label="Decode Throughput"
              values={decodeHistory}
              color="#ea580c"
              unit=" tok/s"
              height={46}
            />
          </div>
          <div className="rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
            <SparklineCanvas
              label="Host UMA Pressure"
              values={umaHistory}
              color="#2563eb"
              maxValue={100}
              unit="%"
              height={46}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
