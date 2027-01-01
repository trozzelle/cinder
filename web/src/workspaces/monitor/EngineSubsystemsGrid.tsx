import { Badge } from '../../design-system/Badge';
import { Card } from '../../design-system/Card';
import { MeterBar } from '../../design-system/MeterBar';
import { formatBytes } from '../../lib/format';
import { useTelemetryStore } from '../../stores/telemetry';

export function EngineSubsystemsGrid() {
  const childStatus = useTelemetryStore((s) => s.childStatus);
  const routerKeepAwake = useTelemetryStore((s) => s.routerStatus?.keep_awake_active);

  if (!childStatus) {
    return (
      <Card title="Engine Subsystems">
        <div className="text-[12px] text-[var(--text-muted)]">
          Select a ready model to inspect KV Pool, Prefix Cache, MoE Cache, and Watchdog telemetry.
        </div>
      </Card>
    );
  }

  const kv = childStatus.kv_pool;
  const kvPct = kv.total_blocks > 0 ? (100 * kv.used_blocks) / kv.total_blocks : 0;
  const swap = childStatus.kv_swap;
  const moe = childStatus.moe_cache;
  const prefix = childStatus.prefix_cache;
  const prefixTotal = prefix.hits + prefix.misses;
  const prefixHitPct = prefixTotal > 0 ? (100 * prefix.hits) / prefixTotal : 0;
  const pipe = childStatus.layer_split_pipeline;
  const rt = childStatus.status;

  return (
    <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
      {/* KV Pool */}
      <Card
        title="KV Pool"
        subtitle={`${kv.kv_type_k}/${kv.kv_type_v} · ${kv.state_format}`}
        actions={<Badge tone="neutral">blk {kv.block_size}</Badge>}
      >
        <div className="space-y-2">
          <MeterBar
            label="Active Blocks"
            valueLabel={`${kv.used_blocks} / ${kv.total_blocks}`}
            pct={kvPct}
            tone={kvPct > 85 ? 'red' : 'accent'}
          />
          <dl className="grid grid-cols-3 gap-2 pt-1 text-[11px]">
            <div>
              <dt className="text-[var(--text-muted)]">Warm</dt>
              <dd className="font-mono font-medium tabular-nums">{kv.warm_blocks}</dd>
            </div>
            <div>
              <dt className="text-[var(--text-muted)]">Shared Hits</dt>
              <dd className="font-mono font-medium tabular-nums">{kv.shared_block_hits}</dd>
            </div>
            <div>
              <dt className="text-[var(--text-muted)]">Grows / Evict</dt>
              <dd className="font-mono font-medium tabular-nums">
                {kv.grow_count} / {kv.block_evictions}
              </dd>
            </div>
          </dl>
        </div>
      </Card>

      {/* NVMe KV Swap */}
      <Card
        title="KV Swap"
        actions={
          <Badge tone={swap.disk_enabled ? 'green' : 'neutral'}>
            {swap.disk_enabled ? 'NVMe On' : 'RAM Only'}
          </Badge>
        }
      >
        <dl className="grid grid-cols-2 gap-2 text-[11.5px]">
          <div>
            <dt className="text-[var(--text-muted)]">RAM Cache</dt>
            <dd className="font-mono font-medium tabular-nums">
              {swap.ram_entries} · {formatBytes(swap.ram_bytes)}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">NVMe Disk</dt>
            <dd className="font-mono font-medium tabular-nums">
              {swap.disk_entries} · {formatBytes(swap.disk_bytes)}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Spills / Restores</dt>
            <dd className="font-mono font-medium tabular-nums">
              {swap.disk_spills} / {swap.disk_restores}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Prefetch Hits</dt>
            <dd className="font-mono font-medium tabular-nums">{swap.prefetch_hits}</dd>
          </div>
        </dl>
      </Card>

      {/* MoE Expert Cache */}
      <Card
        title="MoE Expert Cache"
        actions={
          <Badge tone={moe.enabled ? 'blue' : 'neutral'}>
            {moe.enabled ? moe.cold_tier.toUpperCase() : 'Off'}
          </Badge>
        }
      >
        <div className="space-y-2">
          <MeterBar
            label="Expert Cache Hit Rate"
            valueLabel={moe.enabled ? `${(moe.hit_rate * 100).toFixed(1)}%` : '—'}
            pct={moe.enabled ? moe.hit_rate * 100 : 0}
            tone="blue"
          />
          <dl className="grid grid-cols-3 gap-2 pt-1 text-[11px]">
            <div>
              <dt className="text-[var(--text-muted)]">Cache VRAM</dt>
              <dd className="font-mono font-medium tabular-nums">
                {formatBytes(moe.cache_vram_bytes)}
              </dd>
            </div>
            <div>
              <dt className="text-[var(--text-muted)]">CPU Cold</dt>
              <dd className="font-mono font-medium tabular-nums">{moe.cpu_cold_evals}</dd>
            </div>
            <div>
              <dt className="text-[var(--text-muted)]">Waves</dt>
              <dd className="font-mono font-medium tabular-nums">{moe.waves_total}</dd>
            </div>
          </dl>
        </div>
      </Card>

      {/* Prefix Cache */}
      <Card
        title="Prefix Cache"
        actions={
          <Badge tone={prefix.disk_enabled ? 'green' : 'neutral'}>
            {prefix.disk_enabled ? 'Disk + RAM' : 'In-Memory'}
          </Badge>
        }
      >
        <div className="space-y-2">
          <MeterBar
            label="Prefix Hit Ratio"
            valueLabel={`${prefix.hits} / ${prefixTotal}`}
            pct={prefixHitPct}
            tone="green"
          />
          <dl className="grid grid-cols-3 gap-2 pt-1 text-[11px]">
            <div>
              <dt className="text-[var(--text-muted)]">Entries</dt>
              <dd className="font-mono font-medium tabular-nums">{prefix.entries}</dd>
            </div>
            <div>
              <dt className="text-[var(--text-muted)]">Memory</dt>
              <dd className="font-mono font-medium tabular-nums">
                {formatBytes(prefix.bytes)}
              </dd>
            </div>
            <div>
              <dt className="text-[var(--text-muted)]">Saved Tok</dt>
              <dd className="font-mono font-medium tabular-nums">{prefix.saved_tokens}</dd>
            </div>
          </dl>
        </div>
      </Card>

      {/* LayerSplit Pipeline */}
      <Card
        title="LayerSplit Pipeline"
        actions={
          <Badge tone={pipe?.enabled ? 'accent' : 'neutral'}>
            {pipe?.enabled ? 'Pipelined' : 'Inactive'}
          </Badge>
        }
      >
        <dl className="grid grid-cols-2 gap-2 text-[11.5px]">
          <div>
            <dt className="text-[var(--text-muted)]">Microbatches</dt>
            <dd className="font-mono font-medium tabular-nums">
              {pipe?.microbatch_steps ?? 0}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Solo Hits / Attempts</dt>
            <dd className="font-mono font-medium tabular-nums">
              {pipe ? `${pipe.solo_hits} / ${pipe.solo_attempts}` : '—'}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Solo Misses</dt>
            <dd className="font-mono font-medium tabular-nums">{pipe?.solo_misses ?? 0}</dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Rollbacks</dt>
            <dd className="font-mono font-medium tabular-nums">{pipe?.solo_rollbacks ?? 0}</dd>
          </div>
        </dl>
      </Card>

      {/* Keep-Awake & Hung-GPU Watchdog */}
      <Card
        title="Keep-Awake & Watchdog"
        actions={
          <Badge tone={rt.watchdog_tripped ? 'red' : rt.watchdog_enabled ? 'green' : 'neutral'}>
            {rt.watchdog_tripped ? 'TRIPPED' : rt.watchdog_enabled ? 'Armed' : 'Off'}
          </Badge>
        }
      >
        <dl className="grid grid-cols-2 gap-2 text-[11.5px]">
          <div>
            <dt className="text-[var(--text-muted)]">Keep-Awake</dt>
            <dd className="font-mono font-medium">
              {rt.keep_awake_active || routerKeepAwake ? 'Active' : 'Idle'}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Timeout</dt>
            <dd className="font-mono font-medium tabular-nums">
              {rt.watchdog_timeout_sec}s
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Stall / Trips</dt>
            <dd className="font-mono font-medium tabular-nums">
              {rt.watchdog_stall_ms} ms / {rt.watchdog_trips_total}
            </dd>
          </div>
          <div>
            <dt className="text-[var(--text-muted)]">Active / Queued</dt>
            <dd className="font-mono font-medium tabular-nums">
              {rt.active_requests} / {rt.queued_requests}
            </dd>
          </div>
        </dl>
      </Card>
    </div>
  );
}
