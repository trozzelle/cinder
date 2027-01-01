import * as Dialog from '@radix-ui/react-dialog';
import { KeyRound } from 'lucide-react';
import { useState, type FormEvent } from 'react';
import { Button } from '../design-system/Button';
import { useAuthStore } from '../stores/auth';
import { useTelemetryStore } from '../stores/telemetry';
import type { CinderTransport } from '../transport/types';

export interface AuthGateProps {
  transport: CinderTransport;
}

export function AuthGate({ transport }: AuthGateProps) {
  const authRequired = useAuthStore((s) => s.authRequired);
  const authError = useAuthStore((s) => s.authError);
  const verifying = useAuthStore((s) => s.verifying);
  const unlockWithKey = useAuthStore((s) => s.unlockWithKey);
  const pollOnce = useTelemetryStore((s) => s.pollOnce);

  const [keyInput, setKeyInput] = useState('');
  const [remember, setRemember] = useState(false);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const ok = await unlockWithKey(keyInput, remember, transport);
    if (ok) {
      setKeyInput('');
      await pollOnce(transport);
    }
  }

  return (
    <Dialog.Root open={authRequired}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/45 backdrop-blur-[2px]" />
        <Dialog.Content
          aria-describedby={undefined}
          onEscapeKeyDown={(e) => e.preventDefault()}
          onPointerDownOutside={(e) => e.preventDefault()}
          className="fixed top-1/2 left-1/2 z-50 w-[min(92vw,420px)] -translate-x-1/2 -translate-y-1/2 rounded-[12px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-6 shadow-[var(--shadow-popover)]"
        >
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-[8px] bg-[var(--accent-soft)] text-[var(--accent-primary)]">
              <KeyRound className="h-4 w-4" />
            </div>
            <div>
              <Dialog.Title className="text-[15px] font-semibold text-[var(--text-primary)]">
                Unlock Cinder API
              </Dialog.Title>
              <p className="text-[12px] text-[var(--text-muted)]">
                This server requires a Bearer API key for telemetry and inference.
              </p>
            </div>
          </div>

          <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-3">
            <div>
              <label
                htmlFor="cinder-api-key-input"
                className="mb-1 block text-[12px] font-medium text-[var(--text-secondary)]"
              >
                API Key
              </label>
              <input
                id="cinder-api-key-input"
                type="password"
                autoFocus
                value={keyInput}
                onChange={(e) => setKeyInput(e.target.value)}
                placeholder="Enter --api-key token"
                className="w-full rounded-[8px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-primary)] focus:outline-none"
              />
            </div>

            <label className="flex cursor-pointer items-center gap-2 text-[12px] text-[var(--text-secondary)]">
              <input
                type="checkbox"
                checked={remember}
                onChange={(e) => setRemember(e.target.checked)}
                className="rounded border-[var(--border-strong)]"
              />
              <span>Keep in browser tab sessionStorage (memory-only when unchecked)</span>
            </label>

            {authError && (
              <div className="rounded-[7px] bg-[var(--status-red-bg)] px-3 py-2 text-[12px] text-[var(--status-red)]">
                {authError}
              </div>
            )}

            <div className="flex justify-end pt-1">
              <Button type="submit" variant="primary" size="md" disabled={verifying}>
                {verifying ? 'Verifying…' : 'Unlock'}
              </Button>
            </div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
