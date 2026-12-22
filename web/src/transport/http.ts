import { createNdjsonParser } from './ndjson';
import { createSseParser } from './sse';
import {
  ApiError,
  AuthRequiredError,
  ModelBusyError,
  type ActionResult,
  type ChatCompletionRequestPayload,
  type ChatUsage,
  type CinderTransport,
  type CompletionRequestPayload,
  type CreateOllamaModelRequest,
  type LogprobToken,
  type LoraInfo,
  type ModelEntry,
  type ParsedStatus,
  type PullProgressEvent,
  type RouterStatus,
  type ServerStatus,
  type SlotInfo,
  type SseDelta,
  type SseStreamSummary,
  type ToolCall,
} from './types';

export interface HttpCinderTransportOptions {
  baseUrl?: string;
  getApiKey?: () => string | null;
  fetchImpl?: typeof fetch;
}

interface RawErrorEnvelope {
  error?: {
    code?: string;
    message?: string;
  } | string;
}

interface RawServerListEnvelope {
  object?: string;
  data?: Array<{
    id?: string;
    cinder?: Omit<ServerStatus, 'model_id'>;
  }>;
  hardware?: ServerStatus['hardware'];
}

function appendModelQuery(path: string, modelId?: string): string {
  if (!modelId) return path;
  const sep = path.includes('?') ? '&' : '?';
  return `${path}${sep}model=${encodeURIComponent(modelId)}`;
}

async function parseApiError(res: Response): Promise<ApiError> {
  const text = await res.text().catch(() => '');
  let code: string | undefined;
  let message = text.trim() || `HTTP ${res.status}`;
  if (text) {
    try {
      const parsed = JSON.parse(text) as RawErrorEnvelope;
      if (typeof parsed.error === 'string') {
        message = parsed.error;
      } else if (parsed.error && typeof parsed.error === 'object') {
        code = parsed.error.code;
        if (parsed.error.message) message = parsed.error.message;
      }
    } catch {
      // Fall back to trimmed plain text
    }
  }
  if (res.status === 401 || res.status === 403) {
    return new AuthRequiredError(message, code ?? 'unauthorized');
  }
  if (res.status === 409 && code === 'model_busy') {
    return new ModelBusyError(message, code);
  }
  return new ApiError(res.status, message, code);
}

function normalizeServerStatus(raw: RawServerListEnvelope): ServerStatus {
  const first = raw.data?.[0];
  if (!first?.cinder) {
    throw new ApiError(500, 'Malformed /v1/status server payload');
  }
  return {
    ...first.cinder,
    model_id: first.id ?? 'default',
    hardware: first.cinder.hardware ?? raw.hardware,
  };
}

export class HttpCinderTransport implements CinderTransport {
  private readonly baseUrl: string;
  private readonly getApiKey: () => string | null;
  private readonly fetchImpl: typeof fetch;

  constructor(opts: HttpCinderTransportOptions = {}) {
    this.baseUrl = (opts.baseUrl ?? '').replace(/\/+$/, '');
    this.getApiKey = opts.getApiKey ?? (() => null);
    this.fetchImpl = opts.fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
  }

  private buildHeaders(extra?: Record<string, string>): Record<string, string> {
    const headers: Record<string, string> = { ...extra };
    const key = this.getApiKey()?.trim();
    if (key) {
      headers['Authorization'] = `Bearer ${key}`;
    }
    return headers;
  }

  private async request(path: string, init: RequestInit = {}): Promise<Response> {
    const url = `${this.baseUrl}${path}`;
    const headers = this.buildHeaders(init.headers as Record<string, string> | undefined);
    const res = await this.fetchImpl(url, { ...init, headers });
    if (!res.ok) {
      throw await parseApiError(res);
    }
    return res;
  }

  async getStatus(): Promise<ParsedStatus> {
    const res = await this.request('/v1/status');
    const json = (await res.json()) as Record<string, unknown>;
    if (json['mode'] === 'router') {
      return { kind: 'router', router: json as unknown as RouterStatus };
    }
    if (json['object'] === 'list') {
      return {
        kind: 'server',
        server: normalizeServerStatus(json as unknown as RawServerListEnvelope),
      };
    }
    throw new ApiError(500, 'Unrecognized /v1/status payload');
  }

  async getModelStatus(modelId: string): Promise<ServerStatus> {
    const res = await this.request(appendModelQuery('/v1/status', modelId));
    const json = (await res.json()) as RawServerListEnvelope;
    return normalizeServerStatus(json);
  }

  async getMetrics(modelId?: string): Promise<string> {
    const res = await this.request(appendModelQuery('/metrics', modelId));
    return res.text();
  }

  async getSlots(modelId?: string): Promise<SlotInfo[]> {
    const res = await this.request(appendModelQuery('/slots', modelId));
    const json = (await res.json()) as SlotInfo[] | { slots?: SlotInfo[] };
    return Array.isArray(json) ? json : (json.slots ?? []);
  }

  async getModels(): Promise<ModelEntry[]> {
    const res = await this.request('/v1/models');
    const json = (await res.json()) as { data?: ModelEntry[] };
    return json.data ?? [];
  }

  async getLoras(modelId?: string): Promise<LoraInfo[]> {
    const res = await this.request(appendModelQuery('/v1/loras', modelId));
    const json = (await res.json()) as { data?: LoraInfo[] };
    return json.data ?? [];
  }

  private async streamSseEndpoint(
    path: string,
    payload: ChatCompletionRequestPayload | CompletionRequestPayload,
    opts: {
      signal?: AbortSignal;
      initialInThink?: boolean;
      onDelta: (delta: SseDelta) => void;
    }
  ): Promise<SseStreamSummary> {
    const startedAt = performance.now();
    let ttftMs: number | undefined;
    let content = '';
    let reasoningContent = '';
    let finishReason: string | null = null;
    let usage: ChatUsage | undefined;
    const logprobs: LogprobToken[] = [];
    const rawEvents: unknown[] = [];
    const toolMap = new Map<number, ToolCall>();

    const res = await this.request(path, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify({
        ...payload,
        stream: true,
        stream_options: payload.stream_options ?? { include_usage: true },
      }),
      signal: opts.signal,
    });

    const reader = res.body?.getReader();
    if (!reader) {
      throw new ApiError(500, 'Streaming response body unavailable');
    }

    let parseError: Error | null = null;
    const parser = createSseParser(
      {
        onRawEvent: (raw) => {
          if (rawEvents.length < 128) rawEvents.push(raw);
        },
        onDelta: (delta) => {
          if (
            ttftMs === undefined &&
            ((delta.content && delta.content.length > 0) ||
              (delta.reasoningContent && delta.reasoningContent.length > 0))
          ) {
            ttftMs = Math.max(0, performance.now() - startedAt);
          }
          if (delta.content) content += delta.content;
          if (delta.reasoningContent) reasoningContent += delta.reasoningContent;
          if (delta.logprobs) logprobs.push(...delta.logprobs);
          if (delta.finishReason !== undefined) finishReason = delta.finishReason;
          if (delta.usage) usage = delta.usage;
          if (delta.toolCalls) {
            for (const tc of delta.toolCalls) {
              const existing = toolMap.get(tc.index) ?? {
                id: tc.id ?? `call_${tc.index}`,
                type: 'function' as const,
                function: { name: '', arguments: '' },
              };
              if (tc.id) existing.id = tc.id;
              if (tc.name) existing.function.name += tc.name;
              if (tc.argumentsChunk) existing.function.arguments += tc.argumentsChunk;
              toolMap.set(tc.index, existing);
            }
          }
          opts.onDelta(delta);
        },
        onDone: () => {},
        onError: (err) => {
          parseError = err;
        },
      },
      { initialInThink: opts.initialInThink }
    );

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) parser.feedBytes(value);
        if (parseError) throw parseError;
      }
      parser.end();
      if (parseError) throw parseError;
    } finally {
      reader.releaseLock();
    }

    const totalMs = Math.max(0, performance.now() - startedAt);
    const toolCalls = Array.from(toolMap.entries())
      .sort(([a], [b]) => a - b)
      .map(([, v]) => v);

    return {
      content,
      reasoningContent,
      toolCalls,
      logprobs,
      finishReason,
      usage,
      ttftMs,
      totalMs,
      rawEvents,
    };
  }

  async streamChat(
    req: ChatCompletionRequestPayload,
    opts: {
      signal?: AbortSignal;
      onDelta: (delta: SseDelta) => void;
    }
  ): Promise<SseStreamSummary> {
    return this.streamSseEndpoint('/v1/chat/completions', req, opts);
  }

  async streamCompletion(
    req: CompletionRequestPayload,
    opts: {
      signal?: AbortSignal;
      initialInThink?: boolean;
      onDelta: (delta: SseDelta) => void;
    }
  ): Promise<SseStreamSummary> {
    return this.streamSseEndpoint('/v1/completions', req, opts);
  }

  async loadModel(model: string): Promise<ActionResult> {
    const res = await this.request('/v1/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    });
    const raw = (await res.json()) as { status?: string };
    return {
      status: raw.status ?? 'loaded',
      summary: `Loaded ${model}`,
      raw,
    };
  }

  async unloadModel(model: string, force = false): Promise<ActionResult> {
    const res = await this.request('/v1/models/unload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, force }),
    });
    const raw = (await res.json()) as { status?: string };
    return {
      status: raw.status ?? 'unloaded',
      summary: `${force ? 'Force-unloaded' : 'Unloaded'} ${model}`,
      raw,
    };
  }

  async releaseMemory(
    device: 'all' | 'metal' | 'hip' = 'all',
    includePinned = false
  ): Promise<ActionResult> {
    const res = await this.request('/v1/memory/release', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ device, include_pinned: includePinned }),
    });
    const raw = (await res.json()) as {
      status?: string;
      released?: unknown[];
      skipped_busy?: unknown[];
      skipped_pinned?: unknown[];
    };
    const releasedCount = Array.isArray(raw.released) ? raw.released.length : null;
    return {
      status: raw.status ?? 'ok',
      summary:
        releasedCount !== null
          ? `Released ${releasedCount} model(s) on ${device}`
          : `Memory release (${device}): ${raw.status ?? 'ok'}`,
      raw,
    };
  }

  async reloadRouter(): Promise<ActionResult> {
    const res = await this.request('/v1/router/reload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    const raw = (await res.json()) as { status?: string; configured_models?: number };
    return {
      status: raw.status ?? 'reloaded',
      summary: `Router reloaded (${raw.configured_models ?? 0} configured models)`,
      raw,
    };
  }

  async pullModel(
    model: string,
    opts: {
      signal?: AbortSignal;
      onProgress: (ev: PullProgressEvent) => void;
    }
  ): Promise<void> {
    const res = await this.request('/api/pull', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, stream: true }),
      signal: opts.signal,
    });
    const reader = res.body?.getReader();
    if (!reader) {
      throw new ApiError(500, 'Pull stream body unavailable');
    }
    let streamError: Error | null = null;
    const parser = createNdjsonParser({
      onEvent: (ev) => {
        if (ev.error) {
          streamError = new ApiError(500, ev.error);
        }
        opts.onProgress(ev);
      },
      onError: (err) => {
        streamError = err;
      },
    });
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) parser.feedBytes(value);
        if (streamError) throw streamError;
      }
      parser.end();
      if (streamError) throw streamError;
    } finally {
      reader.releaseLock();
    }
  }

  async createOllamaModel(req: CreateOllamaModelRequest): Promise<ActionResult> {
    const res = await this.request('/api/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...req, stream: false }),
    });
    const raw = (await res.json().catch(() => ({}))) as { status?: string };
    return {
      status: raw.status ?? 'success',
      summary: `Created overlay ${req.model} from ${req.from}`,
      raw,
    };
  }

  async deleteOllamaModel(model: string): Promise<ActionResult> {
    const res = await this.request('/api/delete', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    });
    const raw = (await res.json().catch(() => ({}))) as unknown;
    return {
      status: 'deleted',
      summary: `Deleted ${model}`,
      raw,
    };
  }
}
