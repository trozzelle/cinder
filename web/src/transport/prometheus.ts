export interface ServerCounters {
  requestsTotal: number;
  promptTokensTotal: number;
  outputTokensTotal: number;
  specDraftedTotal: number;
  specAcceptedTotal: number;
  requestDurationSecondsSum: number;
}

export interface RouterCounters {
  loadedModels: number;
  metalReservedBytes: number;
  hipReservedBytes: number;
  evictionsTotal: number;
  coldLoadsTotal: number;
  coldLoadSecondsSum: number;
  loadFailuresTotal: number;
  crashesTotal: number;
  keepAwakeActive: boolean;
}

export interface PromMetrics {
  server: ServerCounters;
  router: RouterCounters;
}

export interface TelemetryRates {
  decodeTokS: number;
  promptTokS: number;
  specAcceptPct: number | null;
}

function emptyPromMetrics(): PromMetrics {
  return {
    server: {
      requestsTotal: 0,
      promptTokensTotal: 0,
      outputTokensTotal: 0,
      specDraftedTotal: 0,
      specAcceptedTotal: 0,
      requestDurationSecondsSum: 0,
    },
    router: {
      loadedModels: 0,
      metalReservedBytes: 0,
      hipReservedBytes: 0,
      evictionsTotal: 0,
      coldLoadsTotal: 0,
      coldLoadSecondsSum: 0,
      loadFailuresTotal: 0,
      crashesTotal: 0,
      keepAwakeActive: false,
    },
  };
}

function splitMetricAndValue(line: string): [string, string] | null {
  const braceStart = line.indexOf('{');
  if (braceStart >= 0) {
    const braceEnd = line.indexOf('}', braceStart);
    if (braceEnd < 0) return null;
    const metricPart = line.slice(0, braceEnd + 1).trim();
    const rest = line.slice(braceEnd + 1).trim();
    const valStr = rest.split(/\s+/)[0];
    return valStr ? [metricPart, valStr] : null;
  }
  const parts = line.split(/\s+/);
  if (parts.length < 2 || !parts[0] || !parts[1]) return null;
  return [parts[0], parts[1]];
}

function splitNameAndLabels(metric: string): [string, string] {
  const idx = metric.indexOf('{');
  if (idx < 0) return [metric, ''];
  return [metric.slice(0, idx).trim(), metric.slice(idx + 1, -1)];
}

function labelsContain(labels: string, key: string, expected: string): boolean {
  const dq = `${key}="${expected}"`;
  const sq = `${key}='${expected}'`;
  return labels.split(',').some((part) => {
    const p = part.trim();
    return p === dq || p === sq;
  });
}

export function parsePrometheusMetrics(text: string): PromMetrics {
  const out = emptyPromMetrics();
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const pair = splitMetricAndValue(line);
    if (!pair) continue;
    const [metricPart, valStr] = pair;
    const [name, labels] = splitNameAndLabels(metricPart);
    const val = Number(valStr);
    if (!Number.isFinite(val)) continue;
    const valU64 = val >= 0 ? Math.round(val) : 0;

    switch (name) {
      case 'cinder_serve_requests_total':
        out.server.requestsTotal = valU64;
        break;
      case 'cinder_serve_prompt_tokens_total':
        out.server.promptTokensTotal = valU64;
        break;
      case 'cinder_serve_output_tokens_total':
        out.server.outputTokensTotal = valU64;
        break;
      case 'cinder_serve_spec_drafted_total':
        out.server.specDraftedTotal = valU64;
        break;
      case 'cinder_serve_spec_accepted_total':
        out.server.specAcceptedTotal = valU64;
        break;
      case 'cinder_serve_request_duration_seconds_sum':
        out.server.requestDurationSecondsSum = Math.max(0, val);
        break;
      case 'cinder_router_loaded_models':
        out.router.loadedModels = valU64;
        break;
      case 'cinder_router_reserved_bytes':
        if (labelsContain(labels, 'device', 'metal')) {
          out.router.metalReservedBytes = valU64;
        } else if (labelsContain(labels, 'device', 'hip')) {
          out.router.hipReservedBytes = valU64;
        }
        break;
      case 'cinder_router_evictions_total':
        out.router.evictionsTotal = valU64;
        break;
      case 'cinder_router_cold_loads_total':
        out.router.coldLoadsTotal = valU64;
        break;
      case 'cinder_router_cold_load_seconds_sum':
        out.router.coldLoadSecondsSum = Math.max(0, val);
        break;
      case 'cinder_router_load_failures_total':
        out.router.loadFailuresTotal = valU64;
        break;
      case 'cinder_router_crashes_total':
        out.router.crashesTotal = valU64;
        break;
      case 'cinder_router_keep_awake_active':
        out.router.keepAwakeActive = valU64 !== 0;
        break;
      default:
        break;
    }
  }
  return out;
}

interface PrevSample {
  identity: string;
  atMs: number;
  counters: ServerCounters;
}

export class RateTracker {
  private prev: PrevSample | null = null;

  reset(): void {
    this.prev = null;
  }

  sample(nowMs: number, metrics: PromMetrics, identity = ''): TelemetryRates {
    const c = metrics.server;
    const specFallback =
      c.specDraftedTotal > 0
        ? Math.min(100, Math.max(0, (100 * c.specAcceptedTotal) / c.specDraftedTotal))
        : null;

    let rates: TelemetryRates = {
      decodeTokS: 0,
      promptTokS: 0,
      specAcceptPct: specFallback,
    };

    const prev = this.prev;
    if (
      prev &&
      prev.identity === identity &&
      nowMs > prev.atMs &&
      c.outputTokensTotal >= prev.counters.outputTokensTotal &&
      c.promptTokensTotal >= prev.counters.promptTokensTotal &&
      c.specDraftedTotal >= prev.counters.specDraftedTotal &&
      c.specAcceptedTotal >= prev.counters.specAcceptedTotal
    ) {
      const dtSec = (nowMs - prev.atMs) / 1000;
      const dOut = c.outputTokensTotal - prev.counters.outputTokensTotal;
      const dPrompt = c.promptTokensTotal - prev.counters.promptTokensTotal;
      const dDraft = c.specDraftedTotal - prev.counters.specDraftedTotal;
      const dAccept = c.specAcceptedTotal - prev.counters.specAcceptedTotal;

      rates = {
        decodeTokS: dtSec > 0 ? dOut / dtSec : 0,
        promptTokS: dtSec > 0 ? dPrompt / dtSec : 0,
        specAcceptPct:
          dDraft > 0
            ? Math.min(100, Math.max(0, (100 * dAccept) / dDraft))
            : specFallback,
      };
    }

    this.prev = {
      identity,
      atMs: nowMs,
      counters: { ...c },
    };

    return rates;
  }
}
