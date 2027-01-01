import { ChevronDown, ChevronUp } from 'lucide-react';
import { formatGiB, formatTokS } from '../lib/format';
import { useTelemetryStore } from '../stores/telemetry';
import { useUiStore } from '../stores/ui';

export function BottomHardwareStrip() {
  const fabricDrawerOpen = useUiStore((s) => s.fabricDrawerOpen);
  const toggleFabricDrawer = useUiStore((s) => s.toggleFabricDrawer);

  const serverMode = useTelemetryStore((s) => s.serverMode);
  const routerStatus = useTelemetryStore((s) => s.routerStatus);
  const childStatus = useTelemetryStore((s) => s.childStatus);
  const decodeTokS = useTelemetryStore((s) => s.rates.decodeTokS);

  const hw = routerStatus?.hardware;
  const daemon = hw?.daemon;
  const umaUsed = hw?.uma_used_bytes ?? childStatus?.hardware?.uma_used_bytes;
  const umaTotal =
    hw?.uma_total_bytes ?? hw?.host_ram_bytes ?? childStatus?.hardware?.uma_total_bytes;

  const isExternalGpu = (gpu?: string) => gpu === 'hip' || gpu === 'cuda';
  const egpuAvailable =
    serverMode === 'router'
      ? Boolean(hw?.hip_available)
      : Boolean(
          childStatus?.placement &&
            (isExternalGpu(childStatus.placement.first_gpu) ||
              isExternalGpu(childStatus.placement.second_gpu))
        );

  const kvTotal = childStatus?.kv_pool.total_blocks ?? 0;
  const kvUsed = childStatus?.kv_pool.used_blocks ?? 0;
  const kvPct = kvTotal > 0 ? Math.round((100 * kvUsed) / kvTotal) : 0;

  return (
    <footer
      data-testid="bottom-hardware-strip"
      className="flex h-[28px] shrink-0 items-center justify-between gap-3 border-t border-[var(--border-hairline)] bg-[var(--bg-sidebar)] px-3 font-mono text-[11px] text-[var(--text-secondary)] tabular-nums"
    >
      <div className="flex min-w-0 items-center gap-4 overflow-x-auto whitespace-nowrap">
        <span>
          <strong className="font-semibold text-[var(--text-muted)]">UMA</strong>{' '}
          {umaTotal ? `${formatGiB(umaUsed)}/${formatGiB(umaTotal)}` : '—'}
        </span>

        {egpuAvailable ? (
          <>
            <span title={daemon?.product_name || 'External GPU'}>
              <strong className="font-semibold text-[var(--text-muted)]">eGPU</strong>{' '}
              {formatGiB(daemon?.vram_used_bytes ?? hw?.hip_reserved_bytes)}
              {daemon?.gpu_temp_c != null ? ` · ${daemon.gpu_temp_c.toFixed(0)}°C` : ''}
            </span>
            <span className="hidden sm:inline">
              <strong className="font-semibold text-[var(--text-muted)]">DART</strong>{' '}
              {daemon
                ? `${formatGiB(daemon.dart_used_bytes)}/${formatGiB(daemon.dart_pool_bytes)}`
                : '—'}
            </span>
          </>
        ) : (
          <span>
            <strong className="font-semibold text-[var(--text-muted)]">Compute</strong> Metal
          </span>
        )}

        <span>
          <strong className="font-semibold text-[var(--text-muted)]">tok/s</strong>{' '}
          {formatTokS(decodeTokS)}
        </span>

        <span>
          <strong className="font-semibold text-[var(--text-muted)]">KV</strong> {kvPct}%
        </span>
      </div>

      <button
        type="button"
        onClick={toggleFabricDrawer}
        aria-expanded={fabricDrawerOpen}
        className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 font-sans text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
      >
        {fabricDrawerOpen ? (
          <ChevronDown className="h-3 w-3" />
        ) : (
          <ChevronUp className="h-3 w-3" />
        )}
        <span>Expand Fabric</span>
      </button>
    </footer>
  );
}
