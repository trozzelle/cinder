import type { ReactNode } from 'react';

export type BadgeTone = 'neutral' | 'green' | 'amber' | 'red' | 'blue' | 'accent';

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] border-[var(--border-hairline)]',
  green: 'bg-[var(--status-green-bg)] text-[var(--status-green)] border-transparent',
  amber: 'bg-[var(--status-amber-bg)] text-[var(--status-amber)] border-transparent',
  red: 'bg-[var(--status-red-bg)] text-[var(--status-red)] border-transparent',
  blue: 'bg-[var(--status-blue-bg)] text-[var(--status-blue)] border-transparent',
  accent: 'bg-[var(--accent-soft)] text-[var(--accent-primary)] border-transparent',
};

export interface BadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  className?: string;
}

export function Badge({ tone = 'neutral', children, className = '' }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-tight tabular-nums ${TONE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}
