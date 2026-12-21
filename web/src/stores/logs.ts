import { create } from 'zustand';
import {
  ApiError,
  AuthRequiredError,
  type CinderTransport,
  type LogConfigUpdatePayload,
  type LogLevel,
  type LogRecord,
} from '../transport/types';
import { useAuthStore } from './auth';
import { getTransport } from './runtime';
import { useTelemetryStore } from './telemetry';
import { useUiStore } from './ui';

export const DEFAULT_MAX_LOG_RECORDS = 1000;
const BASE_RECONNECT_MS = 1000;
const MAX_RECONNECT_MS = 15000;

export const LOG_LEVEL_RANK: Record<LogLevel, number> = {
  error: 0,
  warn: 1,
  info: 2,
  debug: 3,
};

export interface LogsFilterPatch {
  levelFilter?: LogLevel;
  componentFilter?: string;
  sourceModel?: string;
  searchQuery?: string;
}

export function filterLogRecords(
  records: readonly LogRecord[],
  filters: {
    levelFilter: LogLevel;
    componentFilter: string;
    searchQuery: string;
  }
): LogRecord[] {
  const maxRank = LOG_LEVEL_RANK[filters.levelFilter] ?? LOG_LEVEL_RANK.debug;
  const comp = filters.componentFilter.trim();
  const q = filters.searchQuery.trim().toLowerCase();

  return records.filter((rec) => {
    const rank = LOG_LEVEL_RANK[rec.level] ?? LOG_LEVEL_RANK.info;
    if (rank > maxRank) return false;
    if (comp && rec.component !== comp) return false;
    if (q) {
      const hit =
        rec.msg.toLowerCase().includes(q) ||
        rec.component.toLowerCase().includes(q) ||
        (rec.request_id?.toLowerCase().includes(q) ?? false) ||
        (rec.model?.toLowerCase().includes(q) ?? false);
      if (!hit) return false;
    }
    return true;
  });
}

interface MergeResult {
  records: LogRecord[];
  epochReset: boolean;
}

function mergeLogRecord(
  records: LogRecord[],
  rec: LogRecord,
  maxRecords: number
): MergeResult {
  const existing = records.find((r) => r.seq === rec.seq);
  if (existing) {
    if (existing.ts === rec.ts && existing.msg === rec.msg) {
      return { records, epochReset: false };
    }
    // Same sequence number with a different timestamp or message indicates a
    // process/log respawn epoch reset.
    return { records: [rec], epochReset: true };
  }
  let next: LogRecord[];
  if (records.length === 0 || rec.seq > records[records.length - 1]!.seq) {
    next = [...records, rec];
  } else {
    next = [...records, rec].sort((a, b) => a.seq - b.seq);
  }
  if (next.length > maxRecords) {
    next = next.slice(next.length - maxRecords);
  }
  return { records: next, epochReset: false };
}

export interface LogsState {
  maxRecords: number;
  records: LogRecord[];
  streaming: boolean;
  paused: boolean;
  error: string | null;
  lastSeq: number;
  levelFilter: LogLevel;
  componentFilter: string;
  sourceModel: string;
  searchQuery: string;
  autoScroll: boolean;
  configBusy: boolean;

  pushRecord: (rec: LogRecord) => void;
  pushRecords: (recs: LogRecord[]) => void;
  startStream: (transport?: CinderTransport) => void;
  stopStream: () => void;
  togglePause: () => void;
  clear: () => void;
  setFilters: (patch: LogsFilterPatch) => void;
  setAutoScroll: (autoScroll: boolean) => void;
  updateLogConfig: (
    transport: CinderTransport | undefined,
    payload: LogConfigUpdatePayload
  ) => Promise<void>;
  reset: () => void;
}

let activeAbortController: AbortController | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let streamGeneration = 0;
let lastStreamFilterKey: string | null = null;
let lastTailStartSeq = 0;

function clearReconnectTimer(): void {
  if (reconnectTimer !== null) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

function currentStreamKey(s: Pick<LogsState, 'sourceModel'>): string {
  return s.sourceModel.trim();
}

export const useLogsStore = create<LogsState>((set, get) => ({
  maxRecords: DEFAULT_MAX_LOG_RECORDS,
  records: [],
  streaming: false,
  paused: false,
  error: null,
  lastSeq: 0,
  levelFilter: 'debug',
  componentFilter: '',
  sourceModel: '',
  searchQuery: '',
  autoScroll: true,
  configBusy: false,

  pushRecord(rec) {
    set((s) => {
      const merged = mergeLogRecord(s.records, rec, s.maxRecords);
      if (merged.epochReset) {
        lastTailStartSeq = rec.seq;
        return {
          records: merged.records,
          lastSeq: rec.seq,
        };
      }
      return {
        records: merged.records,
        lastSeq: Math.max(s.lastSeq, rec.seq),
      };
    });
  },

  pushRecords(recs) {
    if (recs.length === 0) return;
    set((s) => {
      let next = s.records;
      let maxSeq = s.lastSeq;
      for (const rec of recs) {
        const merged = mergeLogRecord(next, rec, s.maxRecords);
        next = merged.records;
        if (merged.epochReset) {
          maxSeq = rec.seq;
          lastTailStartSeq = rec.seq;
        } else if (rec.seq > maxSeq) {
          maxSeq = rec.seq;
        }
      }
      return { records: next, lastSeq: maxSeq };
    });
  },

  startStream(transportOverride) {
    clearReconnectTimer();
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }

    const gen = ++streamGeneration;
    if (get().paused || useAuthStore.getState().authRequired) {
      set({ streaming: false });
      return;
    }

    const transport = transportOverride ?? getTransport();
    let attempt = 0;
    let isReconnect = false;

    const connect = async () => {
      if (gen !== streamGeneration) return;
      if (get().paused || useAuthStore.getState().authRequired) {
        set({ streaming: false });
        return;
      }

      const state = get();
      const streamKey = currentStreamKey(state);
      const sameStream = lastStreamFilterKey === streamKey;
      if (!sameStream) {
        lastTailStartSeq = 0;
      }
      lastStreamFilterKey = streamKey;

      const controller = new AbortController();
      activeAbortController = controller;
      set({ streaming: true, error: null });

      // Only send Last-Event-ID on automatic reconnect retries within an active
      // stream session so fresh mounts/unpauses always receive a respawned
      // child's seq=1..M tail instead of filtering it out behind a stale cursor.
      const lastEventId =
        isReconnect && sameStream && state.lastSeq > 0 ? state.lastSeq : undefined;
      let streamSeq = 0;
      let firstRecordInConn = true;

      try {
        await transport.streamLogs(
          {
            level: 'debug',
            model: state.sourceModel.trim() || undefined,
            limit: 200,
          },
          {
            onRecord: (rec) => {
              if (gen !== streamGeneration || controller.signal.aborted) return;
              attempt = 0;
              const isFirst = firstRecordInConn;
              const prevStreamSeq = streamSeq;
              firstRecordInConn = false;
              streamSeq = rec.seq;

              set((s) => {
                const liveRegression = !isFirst && rec.seq <= prevStreamSeq;
                const freshTailRegression =
                  isFirst &&
                  lastEventId === undefined &&
                  s.records.length > 0 &&
                  ((lastTailStartSeq > 0 && rec.seq < lastTailStartSeq) ||
                    rec.seq < s.records[0]!.seq);
                const reconnectRegression =
                  isFirst && lastEventId !== undefined && rec.seq <= s.lastSeq;

                if (liveRegression || freshTailRegression || reconnectRegression) {
                  lastTailStartSeq = rec.seq;
                  return { records: [rec], lastSeq: rec.seq };
                }

                const merged = mergeLogRecord(s.records, rec, s.maxRecords);
                if (merged.epochReset) {
                  lastTailStartSeq = rec.seq;
                  return { records: merged.records, lastSeq: rec.seq };
                }

                if (isFirst && lastEventId === undefined && rec.seq > lastTailStartSeq) {
                  lastTailStartSeq = rec.seq;
                }
                return {
                  records: merged.records,
                  lastSeq: Math.max(s.lastSeq, rec.seq),
                };
              });
            },
            onError: (err) => {
              if (gen !== streamGeneration || controller.signal.aborted) return;
              set({ error: err.message });
            },
          },
          controller.signal,
          lastEventId
        );

        if (gen !== streamGeneration || controller.signal.aborted) {
          return;
        }
        set({ streaming: false });
        if (!get().paused && !useAuthStore.getState().authRequired) {
          isReconnect = true;
          const delay = Math.min(MAX_RECONNECT_MS, BASE_RECONNECT_MS * 2 ** Math.min(attempt, 4));
          attempt += 1;
          clearReconnectTimer();
          reconnectTimer = setTimeout(() => {
            void connect();
          }, delay);
        }
      } catch (err) {
        if (gen !== streamGeneration || controller.signal.aborted) {
          return;
        }
        if (err instanceof AuthRequiredError) {
          useAuthStore.getState().requireAuth(err.message);
          set({ streaming: false, error: err.message });
          return;
        }
        if (err instanceof ApiError && err.status === 404) {
          set({ streaming: false, error: err.message });
          return;
        }
        const message = err instanceof Error ? err.message : 'Log stream disconnected';
        set({ streaming: false, error: message });
        if (!get().paused && !useAuthStore.getState().authRequired) {
          isReconnect = true;
          const delay = Math.min(MAX_RECONNECT_MS, BASE_RECONNECT_MS * 2 ** Math.min(attempt, 4));
          attempt += 1;
          clearReconnectTimer();
          reconnectTimer = setTimeout(() => {
            void connect();
          }, delay);
        }
      } finally {
        if (activeAbortController === controller) {
          activeAbortController = null;
        }
      }
    };

    void connect();
  },

  stopStream() {
    streamGeneration += 1;
    clearReconnectTimer();
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    set({ streaming: false });
  },

  togglePause() {
    const nextPaused = !get().paused;
    if (nextPaused) {
      get().stopStream();
    }
    set({ paused: nextPaused });
  },

  clear() {
    lastTailStartSeq = 0;
    set({ records: [], lastSeq: 0, error: null });
  },

  setFilters(patch) {
    set((s) => {
      const sourceChanged =
        patch.sourceModel !== undefined && patch.sourceModel !== s.sourceModel;
      if (sourceChanged) {
        lastTailStartSeq = 0;
      }
      return {
        levelFilter: patch.levelFilter ?? s.levelFilter,
        componentFilter: patch.componentFilter ?? s.componentFilter,
        sourceModel: patch.sourceModel ?? s.sourceModel,
        searchQuery: patch.searchQuery ?? s.searchQuery,
        ...(sourceChanged ? { records: [], lastSeq: 0 } : {}),
      };
    });
  },

  setAutoScroll(autoScroll) {
    set({ autoScroll });
  },

  async updateLogConfig(transportOverride, payload) {
    const transport = transportOverride ?? getTransport();
    set({ configBusy: true });
    try {
      const res = await transport.updateLogsConfig(payload);
      await useTelemetryStore.getState().pollOnce(transport);
      if (res.warning && res.warning.trim()) {
        useUiStore.getState().pushToast(res.warning, 'warning');
      } else {
        useUiStore.getState().pushToast('Logging configuration updated', 'success');
      }
    } catch (err) {
      if (err instanceof AuthRequiredError) {
        useAuthStore.getState().requireAuth(err.message);
      } else {
        const msg = err instanceof Error ? err.message : 'Failed to update logging config';
        useUiStore.getState().pushToast(msg, 'error');
      }
    } finally {
      set({ configBusy: false });
    }
  },

  reset() {
    streamGeneration += 1;
    clearReconnectTimer();
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    lastStreamFilterKey = null;
    lastTailStartSeq = 0;
    set({
      maxRecords: DEFAULT_MAX_LOG_RECORDS,
      records: [],
      streaming: false,
      paused: false,
      error: null,
      lastSeq: 0,
      levelFilter: 'debug',
      componentFilter: '',
      sourceModel: '',
      searchQuery: '',
      autoScroll: true,
      configBusy: false,
    });
  },
}));
