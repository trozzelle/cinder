import { create } from 'zustand';
import { AuthRequiredError, type CinderTransport } from '../transport/types';
import { getTransport } from './runtime';

const SESSION_KEY = 'cinder.webui.apiKey.v1';

function readSessionKey(): string | null {
  try {
    return typeof window !== 'undefined' ? window.sessionStorage?.getItem(SESSION_KEY) ?? null : null;
  } catch {
    return null;
  }
}

function writeSessionKey(key: string | null): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) return;
    if (key) {
      window.sessionStorage.setItem(SESSION_KEY, key);
    } else {
      window.sessionStorage.removeItem(SESSION_KEY);
    }
  } catch {
    // Ignore storage errors
  }
}

export interface AuthState {
  apiKey: string | null;
  rememberSession: boolean;
  authRequired: boolean;
  authError: string | null;
  verifying: boolean;
  setApiKey: (key: string, rememberSession?: boolean) => void;
  clearApiKey: () => void;
  requireAuth: (error?: string) => void;
  unlockWithKey: (
    key: string,
    rememberSession: boolean,
    transport?: CinderTransport
  ) => Promise<boolean>;
  reset: () => void;
}

const initialKey = readSessionKey();

export const useAuthStore = create<AuthState>((set) => ({
  apiKey: initialKey,
  rememberSession: Boolean(initialKey),
  authRequired: false,
  authError: null,
  verifying: false,

  setApiKey(key, rememberSession = false) {
    const trimmed = key.trim() || null;
    writeSessionKey(rememberSession ? trimmed : null);
    set({
      apiKey: trimmed,
      rememberSession,
      authRequired: false,
      authError: null,
    });
  },

  clearApiKey() {
    writeSessionKey(null);
    set({ apiKey: null, rememberSession: false });
  },

  requireAuth(error) {
    writeSessionKey(null);
    set({
      apiKey: null,
      rememberSession: false,
      authRequired: true,
      authError: error ?? null,
    });
  },

  async unlockWithKey(key, rememberSession, transportOverride) {
    const trimmed = key.trim();
    if (!trimmed) {
      set({ authError: 'Enter an API key to unlock.' });
      return false;
    }
    set({ verifying: true, authError: null, apiKey: trimmed, rememberSession });
    const transport = transportOverride ?? getTransport();
    try {
      await transport.getStatus();
      writeSessionKey(rememberSession ? trimmed : null);
      set({
        apiKey: trimmed,
        rememberSession,
        authRequired: false,
        authError: null,
        verifying: false,
      });
      return true;
    } catch (err) {
      writeSessionKey(null);
      const message =
        err instanceof AuthRequiredError
          ? 'Invalid API key. Check your --api-key value and try again.'
          : err instanceof Error
            ? err.message
            : 'Unable to verify API key';
      set({
        apiKey: null,
        rememberSession: false,
        authRequired: true,
        authError: message,
        verifying: false,
      });
      return false;
    }
  },

  reset() {
    writeSessionKey(null);
    set({
      apiKey: null,
      rememberSession: false,
      authRequired: false,
      authError: null,
      verifying: false,
    });
  },
}));
