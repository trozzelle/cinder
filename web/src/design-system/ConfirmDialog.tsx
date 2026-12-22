import * as Dialog from '@radix-ui/react-dialog';
import type { ReactNode } from 'react';
import { Button } from './Button';

export interface ConfirmDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  size?: 'md' | 'lg';
  icon?: ReactNode;
  extraContent?: ReactNode;
  onConfirm: () => void | Promise<void>;
}

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  danger = false,
  busy = false,
  size = 'md',
  icon,
  extraContent,
  onConfirm,
}: ConfirmDialogProps) {
  const widthClass = size === 'lg' ? 'w-[min(94vw,540px)]' : 'w-[min(92vw,420px)]';
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[1px]" />
        <Dialog.Content
          aria-describedby={undefined}
          className={`fixed top-1/2 left-1/2 z-50 ${widthClass} -translate-x-1/2 -translate-y-1/2 rounded-[12px] border ${
            danger ? 'border-[var(--status-red)]/50' : 'border-[var(--border-strong)]'
          } bg-[var(--bg-elevated)] p-5 shadow-[var(--shadow-popover)]`}
        >
          <Dialog.Title className="flex items-center gap-2 text-[14.5px] font-semibold text-[var(--text-primary)]">
            {icon}
            <span>{title}</span>
          </Dialog.Title>
          <p className="mt-1.5 text-[12.5px] leading-relaxed text-[var(--text-secondary)]">
            {description}
          </p>
          {extraContent && <div className="mt-3">{extraContent}</div>}
          <div className="mt-5 flex justify-end gap-2">
            <Dialog.Close asChild>
              <Button variant="secondary" size="sm" disabled={busy}>
                {cancelLabel}
              </Button>
            </Dialog.Close>
            <Button
              variant={danger ? 'danger' : 'primary'}
              size="sm"
              disabled={busy}
              onClick={() => void onConfirm()}
            >
              {busy ? 'Working…' : confirmLabel}
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
