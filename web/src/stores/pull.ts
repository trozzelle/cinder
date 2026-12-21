import { create } from 'zustand';
import type { CinderTransport, PullProgressEvent } from '../transport/types';
import { getTransport } from './runtime';
import { useTelemetryStore } from './telemetry';
import { useUiStore } from './ui';

export interface PullState {
  pulling: boolean;
  repo: string;
  progress: PullProgressEvent | null;
  error: string | null;
  abortController: AbortController | null;
  startPull: (repo: string, transport?: CinderTransport) => Promise<void>;
  cancelPull: () => void;
  reset: () => void;
}

export const usePullStore = create<PullState>((set, get) => ({
  pulling: false,
  repo: '',
  progress: null,
  error: null,
  abortController: null,

  async startPull(repo, transportOverride) {
    const target = repo.trim();
    if (!target || get().pulling) return;

    const ac = new AbortController();
    set({
      pulling: true,
      repo: target,
      progress: { status: 'starting' },
      error: null,
      abortController: ac,
    });

    const transport = transportOverride ?? getTransport();
    try {
      await transport.pullModel(target, {
        signal: ac.signal,
        onProgress: (ev) => {
          if (get().abortController === ac) {
            set({ progress: ev });
          }
        },
      });
      useUiStore.getState().pushToast(`Pulled ${target}`, 'success');
      if (get().abortController === ac) {
        set({ pulling: false, abortController: null, error: null });
      }
      await useTelemetryStore.getState().pollOnce(transport);
    } catch (err) {
      const aborted =
        ac.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError');
      if (aborted) {
        useUiStore.getState().pushToast(`Cancelled pull for ${target}`, 'info');
        if (get().abortController === ac) {
          set({ pulling: false, abortController: null, error: null });
        }
      } else {
        const msg = err instanceof Error ? err.message : 'Model pull failed';
        useUiStore.getState().pushToast(msg, 'error');
        if (get().abortController === ac) {
          set({ pulling: false, abortController: null, error: msg });
        }
      }
    }
  },

  cancelPull() {
    get().abortController?.abort();
  },

  reset() {
    get().abortController?.abort();
    set({
      pulling: false,
      repo: '',
      progress: null,
      error: null,
      abortController: null,
    });
  },
}));
