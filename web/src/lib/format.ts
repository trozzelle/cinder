export function formatBytes(bytes: number | undefined | null, decimals = 1): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes === 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const value = bytes / 1024 ** i;
  const fixed = i === 0 ? 0 : decimals;
  return `${value.toFixed(fixed)} ${units[i]}`;
}

export function formatGiB(bytes: number | undefined | null, decimals = 1): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '—';
  return `${(bytes / 1024 ** 3).toFixed(decimals)} GB`;
}

export function formatPct(ratioOrPct: number | undefined | null, isRatio = false): string {
  if (ratioOrPct == null || !Number.isFinite(ratioOrPct)) return '—';
  const pct = isRatio ? ratioOrPct * 100 : ratioOrPct;
  return `${Math.max(0, Math.min(100, pct)).toFixed(0)}%`;
}

export function formatTokS(value: number | undefined | null): string {
  if (value == null || !Number.isFinite(value)) return '0.0';
  return value >= 100 ? value.toFixed(0) : value.toFixed(1);
}

export function formatMs(ms: number | undefined | null): string {
  if (ms == null || !Number.isFinite(ms)) return '—';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}
