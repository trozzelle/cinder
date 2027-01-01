export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  dotTone?: 'amber' | 'red' | null;
}

export interface SegmentedControlProps<T extends string> {
  options: readonly SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  ariaLabel: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
}: SegmentedControlProps<T>) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className="inline-flex items-center rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-[6px] px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
              active
                ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-2xs'
                : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
          >
            <span>{opt.label}</span>
            {opt.dotTone && (
              <span
                aria-hidden="true"
                className={`h-1.5 w-1.5 rounded-full ${
                  opt.dotTone === 'red' ? 'bg-[var(--status-red)]' : 'bg-[var(--status-amber)]'
                }`}
              />
            )}
          </button>
        );
      })}
    </div>
  );
}
