import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createBrowserStorageAdapter } from '../src/storage/browser';
import { useAuthStore } from '../src/stores/auth';
import { useChatStore } from '../src/stores/chat';
import { useTelemetryStore } from '../src/stores/telemetry';
import { useUiStore } from '../src/stores/ui';
import type { ChatCompletionRequestPayload, CinderTransport } from '../src/transport/types';
import { ChatWorkspace } from '../src/workspaces/chat/ChatWorkspace';

function makeChatTransport(opts: {
  vision?: boolean;
  audio?: boolean;
  audioVlm?: boolean;
  streamImpl?: CinderTransport['streamChat'];
  streamCompletionImpl?: CinderTransport['streamCompletion'];
} = {}): CinderTransport {
  const vision = opts.vision ?? false;
  const audio = opts.audio ?? false;
  const audioVlm = opts.audioVlm ?? audio;
  return {
    getStatus: vi.fn().mockResolvedValue({
      kind: 'server',
      server: {
        model_id: 'qwen3-32b',
        registration: 'single',
        mode: 'metal',
        zero_copy: true,
        vision,
        video: false,
        audio,
        audio_vlm: audioVlm,
        tts: false,
        status: {
          phase: 'ready',
          active_requests: 0,
          queued_requests: 0,
          keep_awake_active: false,
          watchdog_enabled: false,
          watchdog_timeout_sec: 30,
          watchdog_tripped: false,
          watchdog_trips_total: 0,
          watchdog_stall_ms: 0,
          watchdog_op: '',
        },
        prefix_cache: {
          entries: 2,
          bytes: 2048,
          hits: 4,
          misses: 1,
          saved_tokens: 120,
          disk_enabled: false,
          disk_entries: 0,
          disk_bytes: 0,
          disk_hits: 0,
          disk_writes: 0,
          disk_bytes_written: 0,
          disk_evictions: 0,
        },
        batch: {
          batch_size: 1,
          max_batch_size: 4,
          decoding_slots: 0,
          prefilling_slots: 0,
          spec_mode_active: true,
        },
        kv_pool: {
          block_size: 16,
          total_blocks: 100,
          initial_blocks: 100,
          max_blocks: 100,
          grow_count: 0,
          used_blocks: 10,
          warm_blocks: 0,
          free_blocks: 90,
          shared_block_hits: 2,
          block_evictions: 0,
          preemptions: 0,
          kv_type_k: 'q8_0',
          kv_type_v: 'q8_0',
          state_format: 'paged',
          cached_state_format: 'paged',
        },
        kv_swap: {
          disk_enabled: false,
          ram_entries: 0,
          ram_bytes: 0,
          disk_entries: 0,
          disk_bytes: 0,
          disk_spills: 0,
          disk_restores: 0,
          disk_bytes_written: 0,
          disk_bytes_read: 0,
          prefetch_hits: 0,
          errors: 0,
        },
        moe_cache: {
          enabled: false,
          cold_tier: 'cpu',
          slots_per_layer: 0,
          total_experts: 0,
          n_cached_layers: 0,
          cache_vram_bytes: 0,
          hits: 0,
          misses: 0,
          hit_rate: 0,
          evictions: 0,
          cpu_cold_evals: 0,
          stream_bytes: 0,
          waves_total: 0,
        },
      },
    }),
    getModelStatus: vi.fn(),
    getMetrics: vi.fn().mockResolvedValue(''),
    getSlots: vi.fn().mockResolvedValue([]),
    getModels: vi.fn().mockResolvedValue([]),
    getLoras: vi.fn().mockResolvedValue([
      {
        id: 1,
        name: 'coder-lora',
        path: '/tmp/coder.safetensors',
        format: 'peft',
        default_scale: 1,
        default_active: false,
        rank_max: 16,
        target_count: 8,
        memory_bytes: 64 * 1024 ** 2,
        draining: false,
      },
    ]),
    streamChat:
      opts.streamImpl ??
      vi.fn(async (req: ChatCompletionRequestPayload, { onDelta }) => {
        onDelta({
          reasoningContent: 'Checking local code',
        });
        onDelta({
          content: 'Here is a snippet:\n```ts\nconst x = 1;\n```',
          logprobs: [
            {
              token: 'Here',
              logprob: -0.08,
              top_logprobs: [
                { token: 'Here', logprob: -0.08 },
                { token: 'Below', logprob: -1.9 },
              ],
            },
            {
              token: ' is',
              logprob: -0.12,
              top_logprobs: [{ token: ' is', logprob: -0.12 }],
            },
          ],
        });
        return {
          content: 'Here is a snippet:\n```ts\nconst x = 1;\n```',
          reasoningContent: 'Checking local code',
          toolCalls: [],
          logprobs: [
            {
              token: 'Here',
              logprob: -0.08,
              top_logprobs: [
                { token: 'Here', logprob: -0.08 },
                { token: 'Below', logprob: -1.9 },
              ],
            },
            {
              token: ' is',
              logprob: -0.12,
              top_logprobs: [{ token: ' is', logprob: -0.12 }],
            },
          ],
          finishReason: 'stop',
          usage: { prompt_tokens: 12, completion_tokens: 8, total_tokens: 20 },
          ttftMs: 42,
          totalMs: 160,
          rawEvents: [{ id: 'chunk-1', reqModel: req.model }],
        };
      }),
    streamCompletion:
      opts.streamCompletionImpl ??
      vi.fn(async (_req, { onDelta }) => {
        onDelta({ content: ' continued.' });
        return {
          content: ' continued.',
          reasoningContent: '',
          toolCalls: [],
          logprobs: [],
          finishReason: 'stop',
          totalMs: 40,
          rawEvents: [],
        };
      }),
    loadModel: vi.fn(),
    unloadModel: vi.fn(),
    releaseMemory: vi.fn(),
    reloadRouter: vi.fn(),
    pullModel: vi.fn(),
    createOllamaModel: vi.fn(),
    deleteOllamaModel: vi.fn(),
    getLogs: vi.fn().mockResolvedValue({
      records: [],
      next_seq: 0,
      config: { level: 'info', format: 'text', log_prompts: false, full_logging: false, os_log: false, file_enabled: false },
    }),
    streamLogs: vi.fn().mockResolvedValue(undefined),
    updateLogsConfig: vi.fn().mockResolvedValue({
      status: 'ok',
      config: { level: 'info', format: 'text', log_prompts: false, full_logging: false, os_log: false, file_enabled: false },
      warning: '',
    }),
  };
}

describe('ChatWorkspace', () => {
  beforeEach(() => {
    useAuthStore.getState().reset();
    useTelemetryStore.getState().reset();
    useUiStore.getState().reset(createBrowserStorageAdapter());
    useChatStore.getState().resetForTests(createBrowserStorageAdapter());
  });

  it('streams thinking traces and fenced code blocks with copy button, and supports Stop cancellation', async () => {
    const user = userEvent.setup();
    let resolvePending: () => void = () => {};
    const cancelSpy = vi.fn();

    const transport = makeChatTransport({
      streamImpl: vi.fn(async (_req, { signal, onDelta }) => {
        signal?.addEventListener('abort', cancelSpy);
        onDelta({ reasoningContent: 'Thinking deeply' });
        onDelta({ content: 'Partial\n```ts\nconst a = 1;\n```' });
        await new Promise<void>((res) => {
          resolvePending = res;
          signal?.addEventListener('abort', () => res());
        });
        return {
          content: 'Partial\n```ts\nconst a = 1;\n```',
          reasoningContent: 'Thinking deeply',
          toolCalls: [],
          logprobs: [],
          finishReason: 'stop',
          ttftMs: 25,
          totalMs: 100,
          rawEvents: [],
        };
      }),
    });

    await useTelemetryStore.getState().pollOnce(transport);
    render(<ChatWorkspace transport={transport} />);

    const input = screen.getByPlaceholderText(/Message Cinder/i);
    await user.type(input, 'Write TypeScript{enter}');

    await waitFor(() => {
      expect(screen.getByText('Thinking')).toBeInTheDocument();
      expect(screen.getByText('Thinking deeply')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Stop/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Stop/i }));
    expect(cancelSpy).toHaveBeenCalled();
    resolvePending();

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Copy code/i })).toBeInTheDocument();
    });
  });

  it('renders Logprobs token popover with top-5 alternatives and forks branch 2 / 2, and renders Raw view', async () => {
    const user = userEvent.setup();
    const transport = makeChatTransport();
    await useTelemetryStore.getState().pollOnce(transport);

    render(<ChatWorkspace transport={transport} />);
    await user.type(screen.getByPlaceholderText(/Message Cinder/i), 'Hello{enter}');

    await waitFor(() => {
      expect(screen.getByText(/Here is a snippet/i)).toBeInTheDocument();
    });

    act(() => {
      useUiStore.getState().setChatViewMode('logprobs');
    });

    const tokenBtn = await screen.findByRole('button', { name: 'Here' });
    await user.click(tokenBtn);

    const altBtn = await screen.findByRole('button', { name: /Below/i });
    await user.click(altBtn);

    await waitFor(() => {
      expect(screen.getByText('2 / 2')).toBeInTheDocument();
      expect(transport.streamCompletion).toHaveBeenCalledTimes(1);
    });

    act(() => {
      useUiStore.getState().setChatViewMode('raw');
    });

    expect(screen.getByText(/TTFT/i)).toBeInTheDocument();
    expect(screen.getByText(/tok\/s/i)).toBeInTheDocument();
  });

  it('passes Inspector structured constraints and gates multimodal attachments by model capability', async () => {
    const user = userEvent.setup();
    const streamSpy = vi.fn(makeChatTransport().streamChat);
    const transportNoCap = makeChatTransport({ vision: false, audio: false, streamImpl: streamSpy });
    await useTelemetryStore.getState().pollOnce(transportNoCap);

    const { rerender } = render(<ChatWorkspace transport={transportNoCap} />);
    const attachBtnDisabled = screen.getByRole('button', { name: /Attach/i });
    expect(attachBtnDisabled).toBeDisabled();

    // Open Inspector and select JSON Schema mode
    act(() => {
      useUiStore.getState().setInspectorOpen(true);
    });
    expect(screen.getByText(/Structured Output/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'JSON Schema' }));

    await user.type(screen.getByPlaceholderText(/Message Cinder/i), 'Return JSON{enter}');
    await waitFor(() => {
      expect(streamSpy).toHaveBeenCalled();
    });
    const lastReq = streamSpy.mock.calls[0]![0];
    expect(lastReq.logprobs).toBe(true);
    expect(lastReq.top_logprobs).toBe(5);
    expect(lastReq.response_format?.type).toBe('json_schema');

    // audio=true without audio_vlm=true must keep Attach disabled
    const transportAsrOnly = makeChatTransport({ vision: false, audio: true, audioVlm: false });
    await act(async () => {
      await useTelemetryStore.getState().pollOnce(transportAsrOnly);
    });
    rerender(<ChatWorkspace transport={transportAsrOnly} />);
    expect(screen.getByRole('button', { name: /Attach/i })).toBeDisabled();

    // audio_vlm=true unlocks attachments
    const transportAudioVlm = makeChatTransport({ vision: false, audio: false, audioVlm: true });
    await act(async () => {
      await useTelemetryStore.getState().pollOnce(transportAudioVlm);
    });
    rerender(<ChatWorkspace transport={transportAudioVlm} />);
    expect(screen.getByRole('button', { name: /Attach/i })).not.toBeDisabled();
  });

  it('renders untagged single-line fenced code blocks with copy button and without nested <pre>', async () => {
    const transport = makeChatTransport({
      streamImpl: vi.fn(async (_req, { onDelta }) => {
        const md = 'Before\n\n```\necho hello\n```\n\nInline `ok`';
        onDelta({ content: md });
        return {
          content: md,
          reasoningContent: '',
          toolCalls: [],
          logprobs: [],
          finishReason: 'stop',
          totalMs: 20,
          rawEvents: [],
        };
      }),
    });
    await useTelemetryStore.getState().pollOnce(transport);

    const { container } = render(<ChatWorkspace transport={transport} />);
    const user = userEvent.setup();
    await user.type(screen.getByPlaceholderText(/Message Cinder/i), 'Show code{enter}');

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Copy code/i })).toBeInTheDocument();
    });
    expect(screen.getByText('echo hello')).toBeInTheDocument();
    expect(screen.getByText('ok').tagName).toBe('CODE');
    expect(container.querySelectorAll('pre pre')).toHaveLength(0);
  });
});
