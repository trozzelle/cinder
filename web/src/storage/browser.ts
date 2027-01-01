import type { StorageAdapter, Thread, UiPreferences } from './types';

const DB_NAME = 'cinder-webui-v1';
const DB_VERSION = 1;
const THREAD_STORE = 'threads';
const PREFS_KEY = 'cinder.webui.prefs.v1';

export const DEFAULT_UI_PREFERENCES: UiPreferences = {
  theme: 'light',
  inspectorOpen: false,
  sidebarCollapsed: false,
  pollIntervalMs: 1500,
  systemPrompt: '',
  samplerPreset: {
    temperature: 0.7,
    topP: 0.9,
    topK: 40,
    minP: 0.05,
    repeatPenalty: 1.05,
    maxTokens: 2048,
    seed: null,
    thinkingEnabled: true,
    thinkingBudgetTokens: 1024,
    logprobsEnabled: true,
    topLogprobs: 5,
    selectedLora: null,
    structuredMode: 'off',
    jsonSchemaText: '{\n  "type": "object",\n  "properties": {\n    "answer": { "type": "string" }\n  },\n  "required": ["answer"]\n}',
    gbnfText: 'root ::= "{" ws "\\"answer\\"" ws ":" ws string ws "}"\nstring ::= "\\"" [^"\\\\]* "\\""\nws ::= [ \\t\\n]*',
  },
};

function openThreadDb(): Promise<IDBDatabase | null> {
  if (typeof globalThis.indexedDB === 'undefined') {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const req = globalThis.indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(THREAD_STORE)) {
          db.createObjectStore(THREAD_STORE, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function runTx<T>(
  db: IDBDatabase,
  mode: IDBTransactionMode,
  op: (store: IDBObjectStore) => IDBRequest<T>
): Promise<T> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(THREAD_STORE, mode);
    const store = tx.objectStore(THREAD_STORE);
    const req = op(store);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB operation failed'));
  });
}

export class BrowserStorageAdapter implements StorageAdapter {
  private readonly memoryThreads = new Map<string, Thread>();
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private memoryPrefs: UiPreferences | null = null;

  private getDb(): Promise<IDBDatabase | null> {
    if (!this.dbPromise) {
      this.dbPromise = openThreadDb();
    }
    return this.dbPromise;
  }

  async listThreads(): Promise<Thread[]> {
    const db = await this.getDb();
    if (!db) {
      return Array.from(this.memoryThreads.values()).sort((a, b) => b.updatedAt - a.updatedAt);
    }
    const items = await runTx(db, 'readonly', (store) => store.getAll() as IDBRequest<Thread[]>);
    return items.sort((a, b) => b.updatedAt - a.updatedAt);
  }

  async getThread(id: string): Promise<Thread | null> {
    const db = await this.getDb();
    if (!db) {
      return this.memoryThreads.get(id) ?? null;
    }
    const found = await runTx(db, 'readonly', (store) => store.get(id) as IDBRequest<Thread | undefined>);
    return found ?? null;
  }

  async saveThread(thread: Thread): Promise<void> {
    const copy = structuredClone(thread);
    const db = await this.getDb();
    if (!db) {
      this.memoryThreads.set(copy.id, copy);
      return;
    }
    await runTx(db, 'readwrite', (store) => store.put(copy));
  }

  async deleteThread(id: string): Promise<void> {
    const db = await this.getDb();
    if (!db) {
      this.memoryThreads.delete(id);
      return;
    }
    await runTx(db, 'readwrite', (store) => store.delete(id));
  }

  loadPreferences(): UiPreferences {
    try {
      const raw = globalThis.localStorage?.getItem(PREFS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<UiPreferences>;
        return {
          ...DEFAULT_UI_PREFERENCES,
          ...parsed,
          samplerPreset: {
            ...DEFAULT_UI_PREFERENCES.samplerPreset,
            ...(parsed.samplerPreset ?? {}),
          },
        };
      }
    } catch {
      // Ignore storage failures
    }
    return this.memoryPrefs ?? DEFAULT_UI_PREFERENCES;
  }

  savePreferences(prefs: UiPreferences): void {
    this.memoryPrefs = prefs;
    try {
      globalThis.localStorage?.setItem(PREFS_KEY, JSON.stringify(prefs));
    } catch {
      // Ignore quota / unavailable localStorage
    }
  }
}

export function createBrowserStorageAdapter(): StorageAdapter {
  return new BrowserStorageAdapter();
}
