import { X } from 'lucide-react';
import { useUiStore } from '../stores/ui';

const TONE_CLASSES = {
  info: 'border-[var(--border-strong)] bg-[var(--bg-elevated)] text-[var(--text-primary)]',
  success: 'border-[var(--status-green)]/40 bg-[var(--bg-elevated)] text-[var(--status-green)]',
  warning: 'border-[var(--status-amber)]/40 bg-[var(--bg-elevated)] text-[var(--status-amber)]',
  error: 'border-[var(--status-red)]/40 bg-[var(--bg-elevated)] text-[var(--status-red)]',
};

export function ToastHost() {
  const toasts = useUiStore((s) => s.toasts);
  const dismissToast = useUiStore((s) => s.dismissToast);

  if (toasts.length === 0) return null;

  return (
    <div
      aria-live="polite"
      className="fixed right-4 bottom-10 z-50 flex max-w-sm flex-col gap-2"
    >
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`flex max-w-full items-start justify-between gap-3 overflow-hidden rounded-[9px] border px-3 py-2 text-[12px] font-medium shadow-[var(--shadow-popover)] ${TONE_CLASSES[t.tone]}`}
        >
          <span className="min-w-0 flex-1 break-words [overflow-wrap:anywhere]">{t.title}</span>
          <button
            type="button"
            aria-label="Dismiss notification"
            onClick={() => dismissToast(t.id)}
            className="mt-0.5 shrink-0 cursor-pointer opacity-70 hover:opacity-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
}
