import { create } from 'zustand';
import {
  parsePrometheusMetrics,
  RateTracker,
  type PromMetrics,
  type TelemetryRates,
} from '../transport/prometheus';
import {
  AuthRequiredError,
  type CinderTransport,
  type LoraInfo,
  type ModelEntry,
  type RouterStatus,
  type ServerStatus,
  type SlotInfo,
} from '../transport/types';
import { useAuthStore } from './auth';
import { getTransport } from './runtime';

const MAX_HISTORY = 60;
const BASE_INTERVAL_MS = 1500;
const MAX_BACKOFF_MS = 15000;

function pushRing(buf: number[], value: number): number[] {
  if (!Number.isFinite(value)) return buf;
  const next = buf.length >= MAX_HISTORY ? buf.slice(buf.length - (MAX_HISTORY - 1)) : buf.slice();
  next.push(value);
  return next;
}

export type ConnectionState = 'connecting' | 'connected' | 'reconnecting' | 'auth_required';

export interface TelemetryState {
  connectionState: ConnectionState;
  serverMode: 'router' | 'single';
  routerStatus: RouterStatus | null;
  selectedModelId: string | null;
  childStatus: ServerStatus | null;
  childSlots: SlotInfo[];
  models: ModelEntry[];
  loras: LoraInfo[];
  promMetrics: PromMetrics | null;
  rates: TelemetryRates;
  decodeHistory: number[];
  promptHistory: number[];
  umaHistory: number[];
  tempHistory: number[];
  paused: boolean;
  intervalMs: number;
  consecutiveFailures: number;
  lastUpdatedAt: number | null;
  lastError: string | null;
  pollOnce: (transport?: CinderTransport) => Promise<void>;
  startPolling: (transport?: CinderTransport) => () => void;
  setSelectedModelId: (modelId: string | null, transport?: CinderTransport) => void;
  setPaused: (paused: boolean) => void;
  setIntervalMs: (ms: number) => void;
  reset: () => void;
}

let rateTracker = new RateTracker();
let pollInFlight = false;

export const useTelemetryStore = create<TelemetryState>((set, get) => ({
  connectionState: 'connecting',
  serverMode: 'single',
  routerStatus: null,
  selectedModelId: null,
  childStatus: null,
  childSlots: [],
  models: [],
  loras: [],
  promMetrics: null,
  rates: { decodeTokS: 0, promptTokS: 0, specAcceptPct: null },
  decodeHistory: [],
  promptHistory: [],
  umaHistory: [],
  tempHistory: [],
  paused: false,
  intervalMs: BASE_INTERVAL_MS,
  consecutiveFailures: 0,
  lastUpdatedAt: null,
  lastError: null,

  async pollOnce(transportOverride) {
    if (pollInFlight) return;
    pollInFlight = true;
    const transport = transportOverride ?? getTransport();
    try {
      const parsed = await transport.getStatus();
      const modelsRes = await transport.getModels().catch(() => get().models);
      const nowMs = Date.now();

      if (parsed.kind === 'router') {
        const router = parsed.router;
        const prevSelected = get().selectedModelId;
        const hasPrev = prevSelected && router.models.some((m) => m.id === prevSelected);
        const firstReady = router.models.find((m) => m.state === 'ready')?.id;
        const targetId = hasPrev ? prevSelected : (firstReady ?? router.models[0]?.id ?? null);
        const targetSlot = targetId ? router.models.find((m) => m.id === targetId) : undefined;
        const isReady = targetSlot?.state === 'ready';

        let childStatus: ServerStatus | null = isReady ? get().childStatus : null;
        let childSlots: SlotInfo[] = isReady ? get().childSlots : [];
        let loras: LoraInfo[] = isReady ? get().loras : [];
        let metricsText = '';

        if (isReady && targetId) {
          const [csRes, mRes, slRes, lrRes] = await Promise.allSettled([
            transport.getModelStatus(targetId),
            transport.getMetrics(targetId),
            transport.getSlots(targetId),
            transport.getLoras(targetId),
          ]);
          if (csRes.status === 'fulfilled') {
            childStatus = csRes.value;
          } else if (csRes.reason instanceof AuthRequiredError) {
            throw csRes.reason;
          } else {
            childStatus = null;
          }
          if (mRes.status === 'fulfilled') metricsText = mRes.value;
          if (slRes.status === 'fulfilled') childSlots = slRes.value;
          if (lrRes.status === 'fulfilled') loras = lrRes.value;
        } else {
          metricsText = await transport.getMetrics().catch(() => '');
        }

        const parsedProm = metricsText ? parsePrometheusMetrics(metricsText) : null;
        const rates = parsedProm
          ? rateTracker.sample(nowMs, parsedProm, targetId ?? 'router')
          : { decodeTokS: 0, promptTokS: 0, specAcceptPct: null };

        const hw = router.hardware;
        const umaTotal = hw.uma_total_bytes ?? hw.host_ram_bytes;
        const umaUsed = hw.uma_used_bytes ?? hw.metal_reserved_bytes;
        const umaPct = umaTotal > 0 ? Math.min(100, Math.max(0, (100 * umaUsed) / umaTotal)) : 0;
        const tempC = hw.daemon?.gpu_temp_c;

        set((s) => ({
          connectionState: 'connected',
          serverMode: 'router',
          routerStatus: router,
          selectedModelId: targetId,
          childStatus,
          childSlots,
          models: modelsRes,
          loras,
          promMetrics: parsedProm,
          rates,
          decodeHistory: pushRing(s.decodeHistory, rates.decodeTokS),
          promptHistory: pushRing(s.promptHistory, rates.promptTokS),
          umaHistory: pushRing(s.umaHistory, umaPct),
          tempHistory:
            tempC != null && Number.isFinite(tempC)
              ? pushRing(s.tempHistory, tempC)
              : s.tempHistory,
          consecutiveFailures: 0,
          lastUpdatedAt: nowMs,
          lastError: null,
        }));
      } else {
        const srv = parsed.server;
        const [mRes, slRes, lrRes] = await Promise.allSettled([
          transport.getMetrics(),
          transport.getSlots(),
          transport.getLoras(),
        ]);
        const metricsText = mRes.status === 'fulfilled' ? mRes.value : '';
        const childSlots = slRes.status === 'fulfilled' ? slRes.value : [];
        const loras = lrRes.status === 'fulfilled' ? lrRes.value : [];
        const parsedProm = metricsText ? parsePrometheusMetrics(metricsText) : null;
        const rates = parsedProm
          ? rateTracker.sample(nowMs, parsedProm, srv.model_id)
          : { decodeTokS: 0, promptTokS: 0, specAcceptPct: null };

        const hw = srv.hardware;
        const umaPct =
          hw?.uma_total_bytes && hw.uma_total_bytes > 0 && hw.uma_used_bytes != null
            ? Math.min(100, Math.max(0, (100 * hw.uma_used_bytes) / hw.uma_total_bytes))
            : srv.kv_pool.total_blocks > 0
              ? Math.min(100, (100 * srv.kv_pool.used_blocks) / srv.kv_pool.total_blocks)
              : 0;

        set((s) => ({
          connectionState: 'connected',
          serverMode: 'single',
          routerStatus: null,
          selectedModelId: srv.model_id,
          childStatus: srv,
          childSlots,
          models:
            modelsRes.length > 0
              ? modelsRes
              : [
                  {
                    id: srv.model_id,
                    object: 'model',
                    owned_by: 'cinder',
                    loaded: true,
                    state: srv.status.phase,
                    mode: srv.mode,
                    vision: srv.vision,
                    video: srv.video,
                    audio: srv.audio,
                    audio_vlm: srv.audio_vlm,
                    tts: srv.tts,
                  },
                ],
          loras,
          promMetrics: parsedProm,
          rates,
          decodeHistory: pushRing(s.decodeHistory, rates.decodeTokS),
          promptHistory: pushRing(s.promptHistory, rates.promptTokS),
          umaHistory: pushRing(s.umaHistory, umaPct),
          consecutiveFailures: 0,
          lastUpdatedAt: nowMs,
          lastError: null,
        }));
      }
    } catch (err) {
      if (err instanceof AuthRequiredError) {
        useAuthStore.getState().requireAuth(err.message);
        set({
          connectionState: 'auth_required',
          lastError: err.message,
        });
      } else {
        const message = err instanceof Error ? err.message : 'Telemetry fetch failed';
        set((s) => ({
          connectionState: 'reconnecting',
          consecutiveFailures: s.consecutiveFailures + 1,
          lastError: message,
        }));
      }
    } finally {
      pollInFlight = false;
    }
  },

  startPolling(transportOverride) {
    let stopped = false;
    let timerId: number | null = null;

    const clearTimer = () => {
      if (timerId !== null && typeof window !== 'undefined') {
        window.clearTimeout(timerId);
        timerId = null;
      }
    };

    const scheduleNext = () => {
      clearTimer();
      if (stopped || typeof window === 'undefined') return;
      if (typeof document !== 'undefined' && document.hidden) return;
      if (get().paused) return;

      const failures = get().consecutiveFailures;
      const base = Math.max(1000, get().intervalMs);
      const delay =
        failures > 0 ? Math.min(MAX_BACKOFF_MS, 1000 * 2 ** Math.min(failures - 1, 4)) : base;
      timerId = window.setTimeout(() => {
        void runCycle();
      }, delay);
    };

    const runCycle = async () => {
      if (stopped) return;
      if (typeof document !== 'undefined' && document.hidden) {
        set({ paused: true });
        return;
      }
      await get().pollOnce(transportOverride);
      scheduleNext();
    };

    const handleVisibility = () => {
      if (typeof document === 'undefined') return;
      if (document.hidden) {
        clearTimer();
        set({ paused: true });
      } else {
        set({ paused: false });
        void runCycle();
      }
    };

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleVisibility);
      if (document.hidden) {
        set({ paused: true });
      } else {
        void runCycle();
      }
    } else {
      void runCycle();
    }

    return () => {
      stopped = true;
      clearTimer();
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleVisibility);
      }
    };
  },

  setSelectedModelId(selectedModelId, transportOverride) {
    set({ selectedModelId });
    void get().pollOnce(transportOverride);
  },

  setPaused(paused) {
    set({ paused });
  },

  setIntervalMs(intervalMs) {
    set({ intervalMs: Math.max(500, intervalMs) });
  },

  reset() {
    rateTracker = new RateTracker();
    pollInFlight = false;
    set({
      connectionState: 'connecting',
      serverMode: 'single',
      routerStatus: null,
      selectedModelId: null,
      childStatus: null,
      childSlots: [],
      models: [],
      loras: [],
      promMetrics: null,
      rates: { decodeTokS: 0, promptTokS: 0, specAcceptPct: null },
      decodeHistory: [],
      promptHistory: [],
      umaHistory: [],
      tempHistory: [],
      paused: false,
      intervalMs: BASE_INTERVAL_MS,
      consecutiveFailures: 0,
      lastUpdatedAt: null,
      lastError: null,
    });
  },
}));
