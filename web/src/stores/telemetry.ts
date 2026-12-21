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
  type LoggingStatusState,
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

function synthesizeRouterLoras(modelsRes: ModelEntry[], targetId: string | null): LoraInfo[] {
  if (!targetId) return [];
  const seen = new Set<string>();
  const names: string[] = [];

  for (const m of modelsRes) {
    if (m.parent === targetId && m.lora && !seen.has(m.lora)) {
      seen.add(m.lora);
      names.push(m.lora);
    }
  }

  const baseModel = modelsRes.find((m) => m.id === targetId);
  if (Array.isArray(baseModel?.loras)) {
    for (const name of baseModel.loras) {
      if (typeof name === 'string' && name && !seen.has(name)) {
        seen.add(name);
        names.push(name);
      }
    }
  }

  return names.map((name, idx) => ({
    id: idx + 1,
    name,
    path: '',
    format: 'router',
    default_scale: 1.0,
    default_active: false,
    rank_max: 0,
    target_count: 0,
    memory_bytes: 0,
    draining: false,
  }));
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
  logging: LoggingStatusState | null;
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
let activePollPromise: Promise<void> | null = null;

export const useTelemetryStore = create<TelemetryState>((set, get) => ({
  connectionState: 'connecting',
  serverMode: 'single',
  routerStatus: null,
  selectedModelId: null,
  childStatus: null,
  childSlots: [],
  models: [],
  loras: [],
  logging: null,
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

  pollOnce(transportOverride) {
    if (activePollPromise) return activePollPromise;
    const transport = transportOverride ?? getTransport();
    const run = (async () => {
      try {
        const parsed = await transport.getStatus();
      const modelsRes = await transport.getModels().catch(() => get().models);
      const nowMs = Date.now();

      if (parsed.kind === 'router') {
        const router = parsed.router;
        const prevSelected = get().selectedModelId;
        const hasPrev = Boolean(
          prevSelected &&
            (router.models.some((m) => m.id === prevSelected) ||
              modelsRes.some((m) => m.id === prevSelected))
        );
        const firstReady = router.models.find((m) => m.state === 'ready')?.id;
        const selectedId = hasPrev
          ? prevSelected!
          : (firstReady ?? router.models[0]?.id ?? null);
        const selectedEntry = selectedId
          ? modelsRes.find((m) => m.id === selectedId)
          : undefined;
        const slotId =
          selectedId && router.models.some((m) => m.id === selectedId)
            ? selectedId
            : (selectedEntry?.parent ??
              selectedEntry?.profile_of ??
              selectedEntry?.alias_of ??
              selectedId);
        const targetSlot = slotId ? router.models.find((m) => m.id === slotId) : undefined;
        const isReady = targetSlot?.state === 'ready';

        let childStatus: ServerStatus | null = isReady ? get().childStatus : null;
        let childSlots: SlotInfo[] = isReady ? get().childSlots : [];
        const loras = synthesizeRouterLoras(modelsRes, slotId);
        let metricsText = '';

        if (isReady && slotId) {
          const [csRes, mRes, slRes] = await Promise.allSettled([
            transport.getModelStatus(slotId),
            transport.getMetrics(slotId),
            transport.getSlots(slotId),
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
        } else {
          metricsText = await transport.getMetrics().catch(() => '');
        }

        const parsedProm = metricsText ? parsePrometheusMetrics(metricsText) : null;
        const rates = parsedProm
          ? rateTracker.sample(nowMs, parsedProm, slotId ?? 'router')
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
          selectedModelId: selectedId,
          childStatus,
          childSlots,
          models: modelsRes,
          loras,
          logging: router.logging ?? null,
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

        const isLoaded =
          srv.status.phase === 'idle' ||
          srv.status.phase === 'active' ||
          srv.status.phase === 'ready';
        const normalizedModels: ModelEntry[] =
          modelsRes.length > 0
            ? modelsRes.map((m) => ({
                ...m,
                loaded: isLoaded,
                state: srv.status.phase,
                mode: m.mode ?? srv.mode,
                vision: m.vision ?? srv.vision,
                video: m.video ?? srv.video,
                audio: m.audio ?? srv.audio,
                audio_vlm: m.audio_vlm ?? srv.audio_vlm,
                tts: m.tts ?? srv.tts,
              }))
            : [
                {
                  id: srv.model_id,
                  object: 'model',
                  owned_by: 'cinder',
                  loaded: isLoaded,
                  state: srv.status.phase,
                  mode: srv.mode,
                  vision: srv.vision,
                  video: srv.video,
                  audio: srv.audio,
                  audio_vlm: srv.audio_vlm,
                  tts: srv.tts,
                },
              ];

        const prevSelected = get().selectedModelId;
        const hasPrev = Boolean(
          prevSelected && normalizedModels.some((m) => m.id === prevSelected)
        );
        const nextSelectedId = hasPrev ? prevSelected! : srv.model_id;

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
          selectedModelId: nextSelectedId,
          childStatus: srv,
          childSlots,
          models: normalizedModels,
          loras,
          logging: srv.logging ?? null,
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
      activePollPromise = null;
    }
    })();
    activePollPromise = run;
    return run;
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
      if (useAuthStore.getState().authRequired) {
        scheduleNext();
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
    activePollPromise = null;
    set({
      connectionState: 'connecting',
      serverMode: 'single',
      routerStatus: null,
      selectedModelId: null,
      childStatus: null,
      childSlots: [],
      models: [],
      loras: [],
      logging: null,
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
