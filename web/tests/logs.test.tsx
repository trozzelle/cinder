import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { TopBar } from '../src/shell/TopBar';
import { createBrowserStorageAdapter } from '../src/storage/browser';
import { useAuthStore } from '../src/stores/auth';
import { useChatStore } from '../src/stores/chat';
import { filterLogRecords, useLogsStore } from '../src/stores/logs';
import { useTelemetryStore } from '../src/stores/telemetry';
import { useUiStore } from '../src/stores/ui';
import { HttpCinderTransport } from '../src/transport/http';
import {
  ApiError,
  AuthRequiredError,
  type CinderTransport,
  type LogConfigUpdatePayload,
  type LoggingStatusState,
  type LogRecord,
} from '../src/transport/types';
import { RawView } from '../src/workspaces/chat/RawView';
import { LogsConsole } from '../src/workspaces/monitor/LogsConsole';

function makeLoggingTransport(opts: {
  initialLogging?: LoggingStatusState;
  records?: LogRecord[];
} = {}) {
  let currentLogging: LoggingStatusState = opts.initialLogging ?? {
    level: 'info',
    format: 'text',
    log_prompts: false,
    full_logging: false,
    os_log: false,
    file_enabled: false,
  };
  const records: LogRecord[] = opts.records ?? [
    {
      seq: 1,
      ts: '2026-12-21T12:00:00.123Z',
      level: 'info',
      component: 'router',
      msg: 'POST /v1/chat/completions 200',
      request_id: 'req_abc123',
      model: 'qwen3-32b',
      fields: { status: 200, completion_tokens: 16 },
      input_payload: '[{"role":"user","content":"Secret test prompt"}]',
      output_payload: 'Secret test output',
    },
    {
      seq: 2,
      ts: '2026-12-21T12:00:01.456Z',
      level: 'warn',
      component: 'scheduler',
      msg: 'KV cache pressure high',
      fields: { used_pct: 91 },
    },
  ];

  const transport: CinderTransport = {
    getStatus: vi.fn(async () => ({
      kind: 'router' as const,
      router: {
        status: 'ok',
        mode: 'router' as const,
        auto_policy: 'lru',
        keep_awake_active: false,
        hardware: {
          host_ram_bytes: 128 * 1024 ** 3,
          metal_budget_bytes: 96 * 1024 ** 3,
          metal_reserved_bytes: 16 * 1024 ** 3,
          pinned_metal_bytes: 0,
          hip_available: false,
          hip_budget_bytes: 0,
          hip_reserved_bytes: 0,
          pinned_hip_bytes: 0,
          loaded_count: 1,
          max_loaded: 4,
        },
        models: [
          {
            id: 'qwen3-32b',
            state: 'ready',
            pinned: false,
            draining: false,
            active_requests: 0,
            port: 18081,
            pid: 1001,
            metal_reserved_bytes: 16 * 1024 ** 3,
            hip_reserved_bytes: 0,
            mode: 'metal',
          },
        ],
        logging: { ...currentLogging },
      },
    })),
    getModelStatus: vi.fn(),
    getMetrics: vi.fn().mockResolvedValue(''),
    getSlots: vi.fn().mockResolvedValue([]),
    getModels: vi.fn().mockResolvedValue([
      { id: 'qwen3-32b', object: 'model', owned_by: 'cinder', loaded: true, state: 'ready' },
    ]),
    getLoras: vi.fn().mockResolvedValue([]),
    streamChat: vi.fn(),
    streamCompletion: vi.fn(),
    loadModel: vi.fn(),
    unloadModel: vi.fn(),
    releaseMemory: vi.fn(),
    reloadRouter: vi.fn(),
    pullModel: vi.fn(),
    createOllamaModel: vi.fn(),
    deleteOllamaModel: vi.fn(),
    getLogs: vi.fn(async () => ({
      records,
      next_seq: records[records.length - 1]?.seq ?? 0,
      config: { ...currentLogging },
    })),
    streamLogs: vi.fn(async (_opts, handlers, signal) => {
      for (const rec of records) {
        if (signal?.aborted) return;
        handlers.onRecord(rec);
      }
      await new Promise<void>((resolve) => {
        if (signal?.aborted) return resolve();
        signal?.addEventListener('abort', () => resolve(), { once: true });
      });
    }),
    updateLogsConfig: vi.fn(async (payload: LogConfigUpdatePayload) => {
      const nextFull = payload.full_logging ?? currentLogging.full_logging;
      const nextPrompts = (payload.log_prompts ?? currentLogging.log_prompts) || nextFull;
      currentLogging = {
        ...currentLogging,
        level: nextFull ? 'debug' : (payload.level ?? currentLogging.level),
        log_prompts: nextPrompts,
        full_logging: nextFull,
      };
      const warning = nextFull
        ? 'WARNING: --full-logging is ENABLED — verbose debug logs plus UNTRUNCATED inputs and outputs are being recorded.'
        : nextPrompts
          ? 'WARNING: --log-prompts is ENABLED — full prompt inputs are being recorded.'
          : '';
      return { status: 'ok', config: { ...currentLogging }, warning };
    }),
  };

  return transport;
}

describe('HttpCinderTransport logging & X-Request-Id', () => {
  it('supports getLogs, streamLogs SSE parsing/auth/429/abort, updateLogsConfig, and captures X-Request-Id', async () => {
    const encoder = new TextEncoder();
    const fetchMock = vi.fn<typeof fetch>();

    // 1. getLogs
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          records: [
            { seq: 5, ts: '2026-12-21T00:00:00.000Z', level: 'info', component: 'http', msg: 'ok' },
          ],
          next_seq: 5,
          config: {
            level: 'info',
            format: 'text',
            log_prompts: false,
            full_logging: false,
            os_log: false,
            file_enabled: false,
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );

    // 2. streamLogs SSE with keepalive comment and event: log
    const sseLogsStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            ': keepalive\n\nid: 7\nevent: log\ndata: {"seq":7,"ts":"2026-12-21T00:00:01.000Z","level":"warn","component":"log","msg":"audit warn"}\n\n'
          )
        );
        controller.close();
      },
    });
    fetchMock.mockResolvedValueOnce(
      new Response(sseLogsStream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
    );

    // 3. streamLogs 401 -> AuthRequiredError
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ error: { code: 'unauthorized', message: 'bad token' } }), {
        status: 401,
      })
    );

    // 4. streamLogs 429 -> ApiError(429)
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: { code: 'too_many_log_streams', message: 'too many concurrent log streams (max 8)' },
        }),
        { status: 429 }
      )
    );

    // 5. updateLogsConfig
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          status: 'ok',
          config: {
            level: 'debug',
            format: 'text',
            log_prompts: true,
            full_logging: true,
            os_log: false,
            file_enabled: false,
          },
          warning: 'WARNING: --full-logging is ENABLED',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );

    // 6. streamChat X-Request-Id capture
    const chatStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode('data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        );
        controller.close();
      },
    });
    fetchMock.mockResolvedValueOnce(
      new Response(chatStream, {
        status: 200,
        headers: {
          'Content-Type': 'text/event-stream',
          'X-Request-Id': 'req_chat_999',
        },
      })
    );

    const transport = new HttpCinderTransport({
      getApiKey: () => 'tok-1',
      fetchImpl: fetchMock,
    });

    const listRes = await transport.getLogs({
      after: 2,
      limit: 50,
      level: 'warn',
      component: 'http',
      model: 'qwen3-32b',
      q: 'req_1',
    });
    expect(listRes.next_seq).toBe(5);
    expect(fetchMock.mock.calls[0]?.[0]).toBe(
      '/v1/logs?after=2&limit=50&level=warn&component=http&model=qwen3-32b&q=req_1'
    );

    const streamed: LogRecord[] = [];
    await transport.streamLogs(
      { level: 'debug' },
      { onRecord: (r) => streamed.push(r) },
      undefined,
      6
    );
    expect(streamed).toHaveLength(1);
    expect(streamed[0]?.seq).toBe(7);
    const streamInit = fetchMock.mock.calls[1]?.[1];
    expect((streamInit?.headers as Record<string, string>)['Last-Event-ID']).toBe('6');
    expect((streamInit?.headers as Record<string, string>)['Authorization']).toBe('Bearer tok-1');

    await expect(
      transport.streamLogs({}, { onRecord: () => {} })
    ).rejects.toBeInstanceOf(AuthRequiredError);

    try {
      await transport.streamLogs({}, { onRecord: () => {} });
      expect.unreachable('expected 429 error');
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).status).toBe(429);
    }

    const cfgRes = await transport.updateLogsConfig({ full_logging: true });
    expect(cfgRes.config.full_logging).toBe(true);
    expect(cfgRes.warning).toContain('full-logging');

    const chatSummary = await transport.streamChat(
      { model: 'qwen3-32b', messages: [{ role: 'user', content: 'hi' }], stream: true },
      { onDelta: () => {} }
    );
    expect(chatSummary.requestId).toBe('req_chat_999');

    // Aborted before start exits cleanly
    const ac = new AbortController();
    ac.abort();
    await expect(
      transport.streamLogs({}, { onRecord: () => {} }, ac.signal)
    ).resolves.toBeUndefined();
  });
});

describe('useLogsStore & Monitor Logs UI', () => {
  beforeEach(() => {
    useAuthStore.getState().reset();
    useTelemetryStore.getState().reset();
    useLogsStore.getState().reset();
    useUiStore.getState().reset(createBrowserStorageAdapter());
    useChatStore.getState().resetForTests(createBrowserStorageAdapter());
  });

  it('maintains bounded ring of 1000 records, deduplicates by seq, filters, and supports request_id jump', () => {
    const store = useLogsStore.getState();
    for (let i = 1; i <= 1005; i++) {
      store.pushRecord({
        seq: i,
        ts: '2026-12-21T00:00:00.000Z',
        level: i % 2 === 0 ? 'warn' : 'info',
        component: i === 1004 ? 'scheduler' : 'router',
        msg: `event ${i}`,
        request_id: i === 1004 ? 'req_jump_77' : undefined,
      });
    }
    // Exact same-epoch duplicate seq 1005 is ignored
    store.pushRecord({
      seq: 1005,
      ts: '2026-12-21T00:00:00.000Z',
      level: 'info',
      component: 'router',
      msg: 'event 1005',
    });

    const state = useLogsStore.getState();
    expect(state.records).toHaveLength(1000);
    expect(state.records[0]?.seq).toBe(6);
    expect(state.records[999]?.seq).toBe(1005);
    expect(state.lastSeq).toBe(1005);

    const filtered = filterLogRecords(state.records, {
      levelFilter: 'warn',
      componentFilter: 'scheduler',
      searchQuery: 'req_jump_77',
    });
    expect(filtered).toHaveLength(1);
    expect(filtered[0]?.seq).toBe(1004);

    useUiStore.getState().openLogsForRequest('req_jump_77');
    expect(useUiStore.getState().activeWorkspace).toBe('monitor');
    expect(useUiStore.getState().monitorTab).toBe('logs');
    expect(useLogsStore.getState().searchQuery).toBe('req_jump_77');
  });

  it('renders TopBar verbose logging warning badge and navigates to Monitor Logs on click', async () => {
    const user = userEvent.setup();
    const transport = makeLoggingTransport({
      initialLogging: {
        level: 'info',
        format: 'text',
        log_prompts: true,
        full_logging: false,
        os_log: false,
        file_enabled: false,
      },
    });
    await useTelemetryStore.getState().pollOnce(transport);

    const { rerender } = render(<TopBar transport={transport} />);
    const badge = screen.getByTestId('verbose-logging-badge');
    expect(badge).toHaveTextContent('LOGGING PROMPTS');

    await user.click(badge);
    expect(useUiStore.getState().activeWorkspace).toBe('monitor');
    expect(useUiStore.getState().monitorTab).toBe('logs');

    act(() => {
      useTelemetryStore.setState({
        logging: {
          level: 'debug',
          format: 'text',
          log_prompts: true,
          full_logging: true,
          os_log: false,
          file_enabled: false,
        },
      });
    });
    rerender(<TopBar transport={transport} />);
    expect(screen.getByTestId('verbose-logging-badge')).toHaveTextContent('FULL LOGGING');
  });

  it('guards Full Logging and Log Prompts behind warning ConfirmDialog, supports one-click disable, and expands payloads', async () => {
    const user = userEvent.setup();
    const transport = makeLoggingTransport();
    await useTelemetryStore.getState().pollOnce(transport);

    render(<LogsConsole transport={transport} />);

    // Live SSE records populate and expand payload blocks on row click
    await waitFor(() => {
      expect(screen.getByText('POST /v1/chat/completions 200')).toBeInTheDocument();
    });
    await user.click(screen.getByTestId('log-row-1'));
    expect(screen.getByText('input_payload')).toBeInTheDocument();
    expect(screen.getByText(/Secret test prompt/)).toBeInTheDocument();
    expect(screen.getByText('output_payload')).toBeInTheDocument();
    expect(screen.getByText(/Secret test output/)).toBeInTheDocument();

    // Turning Full Logging ON opens warning dialog before calling updateLogsConfig
    await user.click(screen.getByRole('switch', { name: 'Full Logging' }));
    expect(screen.getByText('Enable Full Verbose Logging?')).toBeInTheDocument();
    expect(screen.getByText(/Sensitive Data Warning/i)).toBeInTheDocument();
    expect(transport.updateLogsConfig).not.toHaveBeenCalled();

    // Cancelling leaves it off
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(transport.updateLogsConfig).not.toHaveBeenCalled();

    // Confirming enables full_logging and shows active warning banner + one-click disable
    await user.click(screen.getByRole('switch', { name: 'Full Logging' }));
    await user.click(screen.getByRole('button', { name: 'Enable Full Logging' }));

    await waitFor(() => {
      expect(transport.updateLogsConfig).toHaveBeenCalledWith({ full_logging: true });
      expect(screen.getByTestId('verbose-logging-banner')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Disable Verbose Capture' }));
    await waitFor(() => {
      expect(transport.updateLogsConfig).toHaveBeenCalledWith({
        log_prompts: false,
        full_logging: false,
      });
      expect(screen.queryByTestId('verbose-logging-banner')).not.toBeInTheDocument();
    });
  });

  it('jumps from Chat RawView X-Request-Id to Monitor Logs filtered by that request_id', async () => {
    const user = userEvent.setup();
    const store = useChatStore.getState();
    const thread = store.createThread('qwen3-32b');
    const u1 = store.appendMessage(thread.id, {
      parentId: null,
      role: 'user',
      content: 'Check logs',
    });
    const a1 = store.appendMessage(thread.id, {
      parentId: u1.id,
      role: 'assistant',
      content: 'Done',
      requestId: 'req_trace_42',
    });

    render(<RawView threadId={thread.id} node={a1} />);
    expect(screen.getByText('X-Request-Id: req_trace_42')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'View in Logs' }));
    expect(useUiStore.getState().activeWorkspace).toBe('monitor');
    expect(useUiStore.getState().monitorTab).toBe('logs');
    expect(useLogsStore.getState().searchQuery).toBe('req_trace_42');
  });

  it('handles child respawn seq resets across live streaming and stopStream/startStream remounts', async () => {
    const seenLastEventIds: Array<number | undefined> = [];
    let emitOnActive: ((rec: LogRecord) => void) | null = null;
    let callIdx = 0;

    const transport = makeLoggingTransport();
    transport.streamLogs = vi.fn(async (_opts, handlers, signal, lastEventId) => {
      seenLastEventIds.push(lastEventId);
      const thisCall = callIdx++;
      if (thisCall === 0) {
        for (let seq = 1; seq <= 5; seq += 1) {
          handlers.onRecord({
            seq,
            ts: `2026-12-21T12:00:0${seq}.000Z`,
            level: 'info',
            component: 'server',
            msg: `epoch1-${seq}`,
          });
        }
        emitOnActive = handlers.onRecord;
        await new Promise<void>((resolve) => {
          if (signal?.aborted) return resolve();
          signal?.addEventListener('abort', () => resolve(), { once: true });
        });
      } else {
        for (let seq = 1; seq <= 3; seq += 1) {
          handlers.onRecord({
            seq,
            ts: `2026-12-21T12:05:0${seq}.000Z`,
            level: 'info',
            component: 'server',
            msg: `epoch3-${seq}`,
          });
        }
        await new Promise<void>((resolve) => {
          if (signal?.aborted) return resolve();
          signal?.addEventListener('abort', () => resolve(), { once: true });
        });
      }
    });

    useLogsStore.getState().setFilters({ sourceModel: 'qwen3-32b' });
    useLogsStore.getState().startStream(transport);

    await waitFor(() => {
      expect(useLogsStore.getState().records).toHaveLength(5);
    });
    expect(seenLastEventIds[0]).toBeUndefined();
    expect(useLogsStore.getState().lastSeq).toBe(5);

    // Live respawn on the same active stream (seq resets to 1..2)
    act(() => {
      emitOnActive?.({
        seq: 1,
        ts: '2026-12-21T12:02:01.000Z',
        level: 'info',
        component: 'server',
        msg: 'epoch2-1',
      });
      emitOnActive?.({
        seq: 2,
        ts: '2026-12-21T12:02:02.000Z',
        level: 'info',
        component: 'server',
        msg: 'epoch2-2',
      });
    });

    expect(useLogsStore.getState().records.map((r) => r.msg)).toEqual(['epoch2-1', 'epoch2-2']);
    expect(useLogsStore.getState().lastSeq).toBe(2);

    // Unmount/remount while child respawns again -> fresh startStream omits Last-Event-ID
    useLogsStore.getState().stopStream();
    useLogsStore.getState().startStream(transport);

    await waitFor(() => {
      expect(useLogsStore.getState().records.map((r) => r.msg)).toEqual([
        'epoch3-1',
        'epoch3-2',
        'epoch3-3',
      ]);
    });
    expect(seenLastEventIds[1]).toBeUndefined();
    expect(useLogsStore.getState().lastSeq).toBe(3);

    useLogsStore.getState().stopStream();
  });

  it('normalizes Log source choices to canonical router slots and stops retrying on HTTP 404', async () => {
    const transport = makeLoggingTransport();
    transport.getModels = vi.fn().mockResolvedValue([
      { id: 'qwen3-32b', object: 'model', owned_by: 'cinder', loaded: true, state: 'ready' },
      {
        id: 'my-custom-overlay',
        object: 'model',
        owned_by: 'ollama',
        custom_from: 'qwen3-32b',
      },
      {
        id: 'qwen3-32b:coding-lora',
        object: 'model',
        owned_by: 'cinder',
        parent: 'qwen3-32b',
      },
      {
        id: 'qwen3-32b:fast',
        object: 'model',
        owned_by: 'cinder',
        profile_of: 'qwen3-32b',
      },
      {
        id: 'qwen-alias',
        object: 'model',
        owned_by: 'cinder',
        alias_of: 'qwen3-32b',
      },
    ]);
    await useTelemetryStore.getState().pollOnce(transport);

    const { unmount } = render(<LogsConsole transport={transport} />);
    const sourceSelect = screen.getByRole('combobox', { name: 'Log source' });
    const optionValues = Array.from(sourceSelect.querySelectorAll('option')).map(
      (opt) => (opt as HTMLOptionElement).value
    );
    expect(optionValues).toEqual(['', 'qwen3-32b']);
    unmount();

    // HTTP 404 ApiError stops reconnect retries immediately
    vi.useFakeTimers();
    try {
      const stream404 = vi
        .fn()
        .mockRejectedValue(new ApiError(404, 'model_not_found', 'model_not_found'));
      const t404 = makeLoggingTransport();
      t404.streamLogs = stream404;

      useLogsStore.getState().stopStream();
      useLogsStore.getState().startStream(t404);
      await vi.advanceTimersByTimeAsync(5000);

      expect(stream404).toHaveBeenCalledTimes(1);
      expect(useLogsStore.getState().streaming).toBe(false);
      expect(useLogsStore.getState().error).toBe('model_not_found');
    } finally {
      vi.useRealTimers();
    }
  });

  it('pauses stream and search backfill while authRequired is true and resumes on AuthGate unlock', async () => {
    const transport = makeLoggingTransport();
    await useTelemetryStore.getState().pollOnce(transport);
    useAuthStore.getState().requireAuth('API key required');
    useLogsStore.getState().setFilters({ searchQuery: 'req_abc123' });

    render(<LogsConsole transport={transport} />);

    // Wait past search debounce — neither streamLogs nor getLogs should fire while locked
    await new Promise((resolve) => setTimeout(resolve, 160));
    expect(transport.streamLogs).not.toHaveBeenCalled();
    expect(transport.getLogs).not.toHaveBeenCalled();
    expect(screen.getByText('Auth required')).toBeInTheDocument();

    // Unlock AuthGate -> LogsConsole automatically resumes streaming and search backfill
    act(() => {
      useAuthStore.setState({ authRequired: false, authError: null });
    });

    await waitFor(() => {
      expect(transport.streamLogs).toHaveBeenCalledTimes(1);
      expect(transport.getLogs).toHaveBeenCalledTimes(1);
      expect(screen.getByText('POST /v1/chat/completions 200')).toBeInTheDocument();
    });
  });

  it('locks Runtime Level and Log Prompts controls while Full Logging is active', async () => {
    const transport = makeLoggingTransport({
      initialLogging: {
        level: 'debug',
        format: 'text',
        log_prompts: true,
        full_logging: true,
        os_log: false,
        file_enabled: false,
      },
    });
    await useTelemetryStore.getState().pollOnce(transport);

    render(<LogsConsole transport={transport} />);

    const levelSelect = screen.getByRole('combobox', { name: 'Runtime log level' });
    const promptsSwitch = screen.getByRole('switch', { name: 'Log Prompts' });
    const fullSwitch = screen.getByRole('switch', { name: 'Full Logging' });
    const disableBtn = screen.getByRole('button', { name: 'Disable Verbose Capture' });

    expect(levelSelect).toBeDisabled();
    expect(promptsSwitch).toBeDisabled();
    expect(fullSwitch).not.toBeDisabled();
    expect(disableBtn).not.toBeDisabled();
    expect(levelSelect).toHaveAttribute('title', expect.stringContaining('Full Logging'));
    expect(promptsSwitch).toHaveAttribute('title', expect.stringContaining('Full Logging'));
  });
});
