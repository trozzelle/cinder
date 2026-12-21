import { ArrowLeftRight, Cpu, HardDrive, Layers } from 'lucide-react';
import { Badge } from '../design-system/Badge';
import { formatGiB } from '../lib/format';
import { useTelemetryStore } from '../stores/telemetry';

export interface FabricTopologyProps {
  compact?: boolean;
}

export function FabricTopology({ compact = false }: FabricTopologyProps) {
  const serverMode = useTelemetryStore((s) => s.serverMode);
  const routerStatus = useTelemetryStore((s) => s.routerStatus);
  const childStatus = useTelemetryStore((s) => s.childStatus);

  const hw = routerStatus?.hardware;
  const daemon = hw?.daemon ?? null;
  const placement = childStatus?.placement;

  const hipAvailable =
    serverMode === 'router'
      ? Boolean(hw?.hip_available)
      : Boolean(
          placement &&
            (placement.first_gpu === 'hip' || placement.second_gpu === 'hip')
        );

  const umaTotal = hw?.uma_total_bytes ?? hw?.host_ram_bytes ?? childStatus?.hardware?.uma_total_bytes;
  const umaUsed = hw?.uma_used_bytes ?? hw?.metal_reserved_bytes ?? childStatus?.hardware?.uma_used_bytes;
  const umaLimit = hw?.metal_wired_limit_bytes ?? hw?.metal_budget_bytes ?? childStatus?.hardware?.metal_wired_limit_bytes;

  let metalLayers = 'All layers';
  let hipLayers = 'Idle';
  const mode = childStatus?.mode;
  if (placement && placement.n_layers > 0) {
    const { split_layer, n_layers, first_gpu, second_gpu } = placement;
    if (!hipAvailable) {
      metalLayers =
        first_gpu === 'cpu' && second_gpu === 'cpu' ? 'CPU' : `L0..L${n_layers - 1}`;
      hipLayers = 'Idle';
    } else if (split_layer > 0 && split_layer < n_layers) {
      if (first_gpu === 'hip') {
        hipLayers = `L0..L${split_layer - 1}`;
        metalLayers = second_gpu === 'metal' ? `L${split_layer}..L${n_layers - 1}` : 'Idle';
      } else if (first_gpu === 'metal') {
        metalLayers = `L0..L${split_layer - 1}`;
        hipLayers = second_gpu === 'hip' ? `L${split_layer}..L${n_layers - 1}` : 'Idle';
      } else {
        metalLayers = `L0..L${split_layer - 1}`;
        hipLayers = second_gpu === 'hip' ? `L${split_layer}..L${n_layers - 1}` : 'Idle';
      }
    } else if (split_layer === 0) {
      if (first_gpu === 'hip' && second_gpu === 'hip') {
        hipLayers = `L0..L${n_layers - 1}`;
        metalLayers = 'Idle';
      } else if (first_gpu === 'metal' && second_gpu === 'metal') {
        metalLayers = `L0..L${n_layers - 1}`;
        hipLayers = 'Idle';
      } else if (first_gpu === 'cpu' && second_gpu === 'cpu') {
        metalLayers = 'CPU';
        hipLayers = 'Idle';
      } else if (first_gpu !== second_gpu) {
        if (mode === 'expert-split' || mode === 'expert_split') {
          metalLayers = `Shared / Cold (${n_layers}L)`;
          hipLayers = `Hot Experts (${n_layers}L)`;
        } else if (mode === 'prefill-decode' || mode === 'prefill_decode') {
          metalLayers = first_gpu === 'metal' ? `Prefill (${n_layers}L)` : `Decode (${n_layers}L)`;
          hipLayers = first_gpu === 'hip' ? `Prefill (${n_layers}L)` : `Decode (${n_layers}L)`;
        } else if (mode === 'prefill-accel' || mode === 'prefill_accel') {
          metalLayers = `Decode (${n_layers}L)`;
          hipLayers = `Prefill Accel (${n_layers}L)`;
        } else if (mode === 'speculative') {
          metalLayers = first_gpu === 'metal' ? `Target (${n_layers}L)` : 'Draft';
          hipLayers = first_gpu === 'hip' ? `Target (${n_layers}L)` : 'Draft';
        } else {
          const activeLabel = mode ? `${mode} (${n_layers}L)` : `Active (${n_layers}L)`;
          metalLayers = first_gpu === 'metal' || second_gpu === 'metal' ? activeLabel : 'Idle';
          hipLayers = first_gpu === 'hip' || second_gpu === 'hip' ? activeLabel : 'Idle';
        }
      } else {
        metalLayers = `L0..L${n_layers - 1}`;
      }
    } else {
      metalLayers = `L0..L${n_layers - 1}`;
    }
  }

  return (
    <div className="space-y-2.5" data-testid="fabric-topology">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-[12px] font-semibold text-[var(--text-primary)]">
            Heterogeneous Compute Fabric
          </span>
          <Badge tone={hipAvailable ? 'accent' : 'blue'}>
            {hipAvailable ? 'Metal 4 ⇄ TB5 ⇄ R9700' : 'Metal 4 Single-Node'}
          </Badge>
          {childStatus?.mode && (
            <Badge tone="neutral">{childStatus.mode}</Badge>
          )}
        </div>
        {childStatus && (
          <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
            {childStatus.model_id} · {childStatus.zero_copy ? 'Zero-Copy UMA' : 'Staged'}
          </span>
        )}
      </div>

      <div
        className={`grid gap-3 ${
          hipAvailable ? 'grid-cols-1 md:grid-cols-[1fr_auto_1fr]' : 'grid-cols-1'
        } items-stretch`}
      >
        {/* Apple Silicon Metal 4 Node */}
        <div className="rounded-[9px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
              <Cpu className="h-3.5 w-3.5 text-[var(--status-blue)]" />
              Apple Silicon · Metal 4
            </div>
            <Badge tone="blue">{metalLayers}</Badge>
          </div>
          <dl className={`mt-2 grid ${compact ? 'grid-cols-2' : 'grid-cols-3'} gap-2 text-[11px]`}>
            <div>
              <dt className="text-[var(--text-muted)]">UMA Used</dt>
              <dd className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
                {formatGiB(umaUsed)} / {formatGiB(umaTotal)}
              </dd>
            </div>
            <div>
              <dt className="text-[var(--text-muted)]">Metal Reserved</dt>
              <dd className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
                {formatGiB(hw?.metal_reserved_bytes)}
              </dd>
            </div>
            {!compact && (
              <div>
                <dt className="text-[var(--text-muted)]">Wired Limit</dt>
                <dd className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
                  {formatGiB(umaLimit)}
                </dd>
              </div>
            )}
          </dl>
        </div>

        {/* Thunderbolt 5 Link + AMD R9700 Node */}
        {hipAvailable && (
          <>
            <div className="flex flex-col items-center justify-center gap-1 rounded-[9px] border border-dashed border-[var(--border-strong)] px-3 py-2 text-center">
              <ArrowLeftRight className="h-4 w-4 text-[var(--accent-primary)]" />
              <span className="text-[11px] font-semibold text-[var(--text-primary)]">
                TB5 80 Gb/s
              </span>
              <span className="font-mono text-[10.5px] text-[var(--text-muted)] tabular-nums">
                DART {formatGiB(daemon?.dart_used_bytes)} / {formatGiB(daemon?.dart_pool_bytes)}
              </span>
            </div>

            <div className="rounded-[9px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 p-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
                  <HardDrive className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                  {daemon?.product_name || 'AMD Radeon AI PRO R9700'}
                </div>
                <Badge tone="accent">{hipLayers}</Badge>
              </div>
              <dl className={`mt-2 grid ${compact ? 'grid-cols-2' : 'grid-cols-3'} gap-2 text-[11px]`}>
                <div>
                  <dt className="text-[var(--text-muted)]">VRAM</dt>
                  <dd className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
                    {formatGiB(daemon?.vram_used_bytes ?? hw?.hip_reserved_bytes)} /{' '}
                    {formatGiB(daemon?.vram_total_bytes ?? hw?.hip_budget_bytes)}
                  </dd>
                </div>
                <div>
                  <dt className="text-[var(--text-muted)]">Temp</dt>
                  <dd className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
                    {daemon?.gpu_temp_c != null ? `${daemon.gpu_temp_c.toFixed(0)} °C` : '—'}
                  </dd>
                </div>
                {!compact && (
                  <div>
                    <dt className="text-[var(--text-muted)]">Target</dt>
                    <dd className="flex items-center gap-1 font-mono font-medium text-[var(--text-primary)]">
                      <Layers className="h-3 w-3 text-[var(--text-muted)]" />
                      {daemon?.gfx_target || 'gfx1201'}
                    </dd>
                  </div>
                )}
              </dl>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
