export interface MeterBarProps {
  label: string;
  valueLabel?: string;
  pct: number;
  tone?: 'accent' | 'green' | 'amber' | 'red' | 'blue';
}

const BAR_COLORS = {
  accent: 'bg-[var(--accent-primary)]',
  green: 'bg-[var(--status-green)]',
  amber: 'bg-[var(--status-amber)]',
  red: 'bg-[var(--status-red)]',
  blue: 'bg-[var(--status-blue)]',
};

export function MeterBar({ label, valueLabel, pct, tone = 'accent' }: MeterBarProps) {
  const clamped = Math.max(0, Math.min(100, Number.isFinite(pct) ? pct : 0));
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2 text-[11.5px]">
        <span className="truncate text-[var(--text-secondary)]">{label}</span>
        <span className="shrink-0 font-mono text-[11px] text-[var(--text-primary)] tabular-nums">
          {valueLabel ?? `${clamped.toFixed(0)}%`}
        </span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
        <div
          className={`h-full rounded-full transition-[width] duration-200 ${BAR_COLORS[tone]}`}
          style={{ width: `${clamped}%` }}
        />
      </div>
    </div>
  );
}
