import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createBrowserStorageAdapter } from '../src/storage/browser';
import { useAuthStore } from '../src/stores/auth';
import { buildContinuationPrompt, resolveAudioFormat, useChatStore } from '../src/stores/chat';
import { usePullStore } from '../src/stores/pull';
import { useTelemetryStore } from '../src/stores/telemetry';
import { AuthRequiredError, type CinderTransport } from '../src/transport/types';

function makeMockTransport(overrides: Partial<CinderTransport> = {}): CinderTransport {
  return {
    getStatus: vi.fn().mockResolvedValue({
      kind: 'router',
      router: {
        status: 'ok',
        mode: 'router',
        auto_policy: 'lru',
        keep_awake_active: true,
        hardware: {
          host_ram_bytes: 128 * 1024 ** 3,
          uma_total_bytes: 128 * 1024 ** 3,
          uma_used_bytes: 48 * 1024 ** 3,
          metal_budget_bytes: 96 * 1024 ** 3,
          metal_reserved_bytes: 16 * 1024 ** 3,
          pinned_metal_bytes: 0,
          hip_available: true,
          hip_budget_bytes: 32 * 1024 ** 3,
          hip_reserved_bytes: 12 * 1024 ** 3,
          pinned_hip_bytes: 0,
          loaded_count: 1,
          max_loaded: 4,
          daemon: {
            online: true,
            product_name: 'AMD Radeon AI PRO R9700',
            pci_id: '1002:7551',
            gfx_target: 'gfx1201',
            active_clients: 1,
            gpu_temp_c: 58,
            vram_used_bytes: 12 * 1024 ** 3,
            vram_total_bytes: 32 * 1024 ** 3,
            dart_used_bytes: 128 * 1024 ** 2,
            dart_pool_bytes: 2047 * 1024 ** 2,
          },
        },
        models: [
          {
            id: 'qwen3-32b',
            state: 'ready',
            pinned: true,
            draining: false,
            active_requests: 0,
            port: 18081,
            pid: 4242,
            metal_reserved_bytes: 16 * 1024 ** 3,
            hip_reserved_bytes: 12 * 1024 ** 3,
            mode: 'layer_split',
            context_length: 32768,
          },
        ],
      },
    }),
    getModelStatus: vi.fn().mockResolvedValue({
      model_id: 'qwen3-32b',
      registration: 'router',
      mode: 'layer_split',
      zero_copy: true,
      vision: true,
      video: false,
      audio: false,
      audio_vlm: false,
      tts: false,
      placement: { split_layer: 20, n_layers: 40, first_gpu: 'metal', second_gpu: 'hip' },
      status: {
        phase: 'ready',
        active_requests: 0,
        queued_requests: 0,
        keep_awake_active: true,
        watchdog_enabled: true,
        watchdog_timeout_sec: 30,
        watchdog_tripped: false,
        watchdog_trips_total: 0,
        watchdog_stall_ms: 0,
        watchdog_op: '',
      },
      prefix_cache: {
        entries: 4,
        bytes: 1024,
        hits: 8,
        misses: 2,
        saved_tokens: 400,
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
        max_batch_size: 8,
        decoding_slots: 0,
        prefilling_slots: 0,
        spec_mode_active: false,
      },
      kv_pool: {
        block_size: 16,
        total_blocks: 1000,
        initial_blocks: 500,
        max_blocks: 2000,
        grow_count: 0,
        used_blocks: 250,
        warm_blocks: 50,
        free_blocks: 700,
        shared_block_hits: 10,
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
    }),
    getMetrics: vi.fn().mockResolvedValue('cinder_serve_output_tokens_total 100\n'),
    getSlots: vi.fn().mockResolvedValue([]),
    getModels: vi.fn().mockResolvedValue([{ id: 'qwen3-32b', object: 'model', owned_by: 'cinder', loaded: true }]),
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
    ...overrides,
  };
}

describe('useChatStore conversation tree & token forking', () => {
  beforeEach(() => {
    useChatStore.getState().resetForTests(createBrowserStorageAdapter());
  });

  it('supports sibling branching, downstream history preservation, and forkFromTokenAlternative', () => {
    const store = useChatStore.getState();
    const thread = store.createThread('qwen3-32b');

    const u1 = store.appendMessage(thread.id, {
      parentId: null,
      role: 'user',
      content: 'Say hello',
    });
    const a1 = store.appendMessage(thread.id, {
      parentId: u1.id,
      role: 'assistant',
      content: 'Hello world!',
      logprobs: [
        {
          token: 'Hello',
          logprob: -0.1,
          top_logprobs: [
            { token: 'Hello', logprob: -0.1 },
            { token: 'Hi', logprob: -1.4 },
          ],
        },
        {
          token: ' world',
          logprob: -0.2,
          top_logprobs: [
            { token: ' world', logprob: -0.2 },
            { token: ' Cinder', logprob: -0.9 },
          ],
        },
        {
          token: '!',
          logprob: -0.05,
          top_logprobs: [{ token: '!', logprob: -0.05 }],
        },
      ],
    });
    const u2 = store.appendMessage(thread.id, {
      parentId: a1.id,
      role: 'user',
      content: 'Follow-up on branch 1',
    });

    const fork = useChatStore.getState().forkFromTokenAlternative(thread.id, a1.id, 1, ' Cinder');
    const updatedThread = useChatStore.getState().threads.find((t) => t.id === thread.id)!;

    expect(updatedThread.activeLeafId).toBe(fork.newNodeId);
    const forkedNode = updatedThread.nodes[fork.newNodeId]!;
    expect(forkedNode.content).toBe('Hello Cinder');
    expect(forkedNode.parentId).toBe(u1.id);

    const sib = useChatStore.getState().getSiblingInfo(updatedThread, fork.newNodeId);
    expect(sib.total).toBe(2);
    expect(sib.index).toBe(1);

    // Stepping back to branch 1 restores downstream u2 automatically
    useChatStore.getState().selectSibling(thread.id, fork.newNodeId, -1);
    const afterStepBack = useChatStore.getState().threads.find((t) => t.id === thread.id)!;
    expect(afterStepBack.activeLeafId).toBe(u2.id);

    // Stepping forward restores branch 2
    useChatStore.getState().selectSibling(thread.id, a1.id, 1);
    const afterStepForward = useChatStore.getState().threads.find((t) => t.id === thread.id)!;
    expect(afterStepForward.activeLeafId).toBe(fork.newNodeId);
  });

  it('sends chat_template_kwargs.enable_thinking and thinking_token_budget, and handles audio formats', async () => {
    const streamChat = vi.fn().mockResolvedValue({
      content: 'ok',
      reasoningContent: '',
      toolCalls: [],
      logprobs: [],
      finishReason: 'stop',
      totalMs: 10,
      rawEvents: [],
    });
    const transport = makeMockTransport({ streamChat });
    useChatStore.getState().updateSampler({ thinkingEnabled: true, thinkingBudgetTokens: 2048 });
    await useChatStore.getState().sendPrompt('Check audio', [
      { id: 'a1', kind: 'audio', name: 'clip.flac', mimeType: 'audio/flac', sizeBytes: 10, dataUrl: 'data:audio/flac;base64,QQ==' },
      { id: 'a2', kind: 'audio', name: 'voice.m4a', mimeType: 'audio/mp4', sizeBytes: 10, dataUrl: 'data:audio/mp4;base64,QQ==' },
      { id: 'a3', kind: 'audio', name: 'note.ogg', mimeType: 'audio/ogg', sizeBytes: 10, dataUrl: 'data:audio/ogg;base64,QQ==' },
    ], transport);

    const payload = streamChat.mock.calls[0]![0];
    expect(payload.chat_template_kwargs).toEqual({ enable_thinking: true });
    expect(payload.thinking_token_budget).toBe(2048);
    expect((payload as unknown as Record<string, unknown>)['enable_thinking']).toBeUndefined();
    expect((payload as unknown as Record<string, unknown>)['thinking_budget_tokens']).toBeUndefined();

    const userMsg = payload.messages[payload.messages.length - 1]!;
    expect(Array.isArray(userMsg.content)).toBe(true);
    const audioParts = (userMsg.content as Array<{ type: string; input_audio?: { format: string } }>).filter(
      (p) => p.type === 'input_audio'
    );
    expect(audioParts.map((p) => p.input_audio?.format)).toEqual(['flac', 'm4a', 'ogg']);
    expect(resolveAudioFormat('audio/wav', 'x.bin')).toBe('wav');
    expect(resolveAudioFormat('audio/mpeg', 'x.mp3')).toBe('mp3');

    useChatStore.getState().updateSampler({ thinkingEnabled: false, thinkingBudgetTokens: 2048 });
    await useChatStore.getState().sendPrompt('No think', [], transport);
    const payload2 = streamChat.mock.calls[1]![0];
    expect(payload2.chat_template_kwargs).toEqual({ enable_thinking: false });
    expect(payload2.thinking_token_budget).toBe(0);
  });

  it('splits <think> in forkFromTokenAlternative and continues via /v1/completions with initialInThink', async () => {
    const store = useChatStore.getState();
    const thread = store.createThread('qwen3-32b');
    const u1 = store.appendMessage(thread.id, { parentId: null, role: 'user', content: 'Solve 2+2' });
    const a1 = store.appendMessage(thread.id, {
      parentId: u1.id,
      role: 'assistant',
      content: '4',
      reasoningContent: 'calc',
      logprobs: [
        { token: '<think>', logprob: -0.01, top_logprobs: [{ token: '<think>', logprob: -0.01 }] },
        { token: 'step', logprob: -0.1, top_logprobs: [{ token: 'step', logprob: -0.1 }, { token: 'plan', logprob: -1.1 }] },
        { token: '</think>', logprob: -0.01, top_logprobs: [{ token: '</think>', logprob: -0.01 }] },
        { token: '4', logprob: -0.01, top_logprobs: [{ token: '4', logprob: -0.01 }] },
      ],
    });

    const streamCompletion = vi.fn(async (_req, opts) => {
      expect(opts.initialInThink).toBe(true);
      opts.onDelta({ reasoningContent: ' carefully' });
      opts.onDelta({ content: '4' });
      return {
        content: '4',
        reasoningContent: ' carefully',
        toolCalls: [],
        logprobs: [{ token: '4', logprob: -0.01, top_logprobs: [{ token: '4', logprob: -0.01 }] }],
        finishReason: 'stop',
        totalMs: 25,
        rawEvents: [],
      };
    });
    const streamChat = vi.fn();
    const transport = makeMockTransport({ streamCompletion, streamChat });

    await useChatStore.getState().forkAndContinueTokenAlternative(thread.id, a1.id, 1, 'plan', transport);
    expect(streamChat).not.toHaveBeenCalled();
    expect(streamCompletion).toHaveBeenCalledTimes(1);
    const req = streamCompletion.mock.calls[0]![0];
    expect(req.prompt).toBe(buildContinuationPrompt([u1], '<think>plan', ''));
    expect(req.logprobs).toBe(5);
    expect(req.stop).toEqual(['\nUser:', '\nAssistant:']);

    const updated = useChatStore.getState().threads.find((t) => t.id === thread.id)!;
    const forkedNode = updated.nodes[updated.activeLeafId!]!;
    expect(forkedNode.reasoningContent).toBe('plan carefully');
    expect(forkedNode.content).toBe('4');
    expect(forkedNode.content).not.toContain('<think>');
  });

  it('preserves streaming error text on empty buffer and aborts prior streams on new actions or deleteThread', async () => {
    const storage = createBrowserStorageAdapter();
    const saveSpy = vi.spyOn(storage, 'saveThread');
    useChatStore.getState().resetForTests(storage);

    const errTransport = makeMockTransport({
      streamChat: vi.fn().mockRejectedValue(new Error('backend exploded')),
    });
    await useChatStore.getState().sendPrompt('Trigger error', [], errTransport);

    const thread = useChatStore.getState().threads[0]!;
    const assistant = thread.nodes[thread.activeLeafId!]!;
    expect(assistant.content).toBe('[Error: backend exploded]');
    expect(saveSpy).toHaveBeenCalled();
    const lastSaved = saveSpy.mock.calls[saveSpy.mock.calls.length - 1]![0];
    expect(lastSaved.nodes[assistant.id]?.content).toBe('[Error: backend exploded]');

    // Prior stream abort when starting a new sendPrompt and when deleting active thread
    const signals: AbortSignal[] = [];
    const abortableTransport = makeMockTransport({
      streamChat: vi.fn((_req, { signal }) => {
        if (signal) signals.push(signal);
        return new Promise<import('../src/transport/types').SseStreamSummary>((_resolve, reject) => {
          signal?.addEventListener(
            'abort',
            () => {
              const abortErr = new Error('Aborted');
              abortErr.name = 'AbortError';
              reject(abortErr);
            },
            { once: true },
          );
        });
      }),
    });

    const firstDone = useChatStore.getState().sendPrompt('First stream', [], abortableTransport);
    expect(signals).toHaveLength(1);
    expect(signals[0]!.aborted).toBe(false);

    const secondDone = useChatStore.getState().sendPrompt('Second stream', [], abortableTransport);
    expect(signals[0]!.aborted).toBe(true);
    expect(signals).toHaveLength(2);
    expect(signals[1]!.aborted).toBe(false);

    const activeId = useChatStore.getState().activeThreadId!;
    await useChatStore.getState().deleteThread(activeId);
    await Promise.all([firstDone, secondDone]);
    expect(signals[1]!.aborted).toBe(true);
    expect(useChatStore.getState().threads.find((t) => t.id === activeId)).toBeUndefined();
    const persisted = await storage.listThreads();
    expect(persisted.find((t) => t.id === activeId)).toBeUndefined();
  });
});

describe('useTelemetryStore polling, visibility pause & auth handling', () => {
  beforeEach(() => {
    useAuthStore.getState().reset();
    useTelemetryStore.getState().reset();
  });

  it('detects router vs single mode and bounds ring buffers to 60 samples', async () => {
    const transport = makeMockTransport();
    await useTelemetryStore.getState().pollOnce(transport);
    const st = useTelemetryStore.getState();
    expect(st.serverMode).toBe('router');
    expect(st.connectionState).toBe('connected');
    expect(st.selectedModelId).toBe('qwen3-32b');
    expect(st.umaHistory.length).toBe(1);
    expect(st.tempHistory.length).toBe(1);

    for (let i = 0; i < 70; i++) {
      await useTelemetryStore.getState().pollOnce(transport);
    }
    expect(useTelemetryStore.getState().umaHistory.length).toBe(60);
    expect(useTelemetryStore.getState().decodeHistory.length).toBe(60);
  });

  it('synthesizes router LoRAs from /v1/models without calling /v1/loras, and normalizes single-server models', async () => {
    const routerTransport = makeMockTransport({
      getModels: vi.fn().mockResolvedValue([
        { id: 'qwen3-32b', object: 'model', owned_by: 'cinder', loras: ['lor-b'] },
        { id: 'qwen3-32b:lor-a', object: 'model', owned_by: 'cinder', parent: 'qwen3-32b', lora: 'lor-a' },
        { id: 'qwen3-32b:lor-b', object: 'model', owned_by: 'cinder', parent: 'qwen3-32b', lora: 'lor-b' },
      ]),
    });

    useTelemetryStore.getState().setSelectedModelId('qwen3-32b:lor-a', routerTransport);
    await useTelemetryStore.getState().pollOnce(routerTransport);
    expect(routerTransport.getLoras).not.toHaveBeenCalled();
    expect(useTelemetryStore.getState().loras.map((l) => l.name)).toEqual(['lor-a', 'lor-b']);
    expect(useTelemetryStore.getState().selectedModelId).toBe('qwen3-32b:lor-a');

    // Single-server mode enriches models from status and calls getLoras
    useTelemetryStore.getState().reset();
    const singleTransport = makeMockTransport({
      getStatus: vi.fn().mockResolvedValue({
        kind: 'server',
        server: {
          model_id: 'qwen3-32b',
          registration: 'single',
          mode: 'metal',
          zero_copy: true,
          vision: true,
          video: false,
          audio: false,
          audio_vlm: true,
          tts: false,
          status: {
            phase: 'idle',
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
          prefix_cache: { entries: 0, bytes: 0, hits: 0, misses: 0, saved_tokens: 0, disk_enabled: false, disk_entries: 0, disk_bytes: 0, disk_hits: 0, disk_writes: 0, disk_bytes_written: 0, disk_evictions: 0 },
          batch: { batch_size: 1, max_batch_size: 4, decoding_slots: 0, prefilling_slots: 0, spec_mode_active: false },
          kv_pool: { block_size: 16, total_blocks: 100, initial_blocks: 100, max_blocks: 100, grow_count: 0, used_blocks: 10, warm_blocks: 0, free_blocks: 90, shared_block_hits: 0, block_evictions: 0, preemptions: 0, kv_type_k: 'q8_0', kv_type_v: 'q8_0', state_format: 'paged', cached_state_format: 'paged' },
          kv_swap: { disk_enabled: false, ram_entries: 0, ram_bytes: 0, disk_entries: 0, disk_bytes: 0, disk_spills: 0, disk_restores: 0, disk_bytes_written: 0, disk_bytes_read: 0, prefetch_hits: 0, errors: 0 },
          moe_cache: { enabled: false, cold_tier: 'cpu', slots_per_layer: 0, total_experts: 0, n_cached_layers: 0, cache_vram_bytes: 0, hits: 0, misses: 0, hit_rate: 0, evictions: 0, cpu_cold_evals: 0, stream_bytes: 0, waves_total: 0 },
        },
      }),
      getModels: vi.fn().mockResolvedValue([
        { id: 'qwen3-32b', object: 'model', owned_by: 'cinder' },
        { id: 'qwen3-32b:coder', object: 'model', owned_by: 'cinder', parent: 'qwen3-32b', lora: 'coder' },
      ]),
      getLoras: vi.fn().mockResolvedValue([
        { id: 1, name: 'coder', path: '/tmp/c.safetensors', format: 'peft', default_scale: 1, default_active: false, rank_max: 8, target_count: 4, memory_bytes: 1024, draining: false },
      ]),
    });

    useTelemetryStore.setState({ selectedModelId: 'qwen3-32b:coder' });
    await useTelemetryStore.getState().pollOnce(singleTransport);
    const singleState = useTelemetryStore.getState();
    expect(singleState.serverMode).toBe('single');
    expect(singleState.selectedModelId).toBe('qwen3-32b:coder');
    expect(singleState.models[0]?.loaded).toBe(true);
    expect(singleState.models[0]?.state).toBe('idle');
    expect(singleState.models[0]?.audio_vlm).toBe(true);
    expect(singleTransport.getLoras).toHaveBeenCalledTimes(1);
    expect(singleState.loras).toHaveLength(1);
  });

  it('pauses polling when document.hidden is true or authRequired is true, and purges stale keys on 401', async () => {
    useAuthStore.getState().setApiKey('stale-key', true);
    const authTransport = makeMockTransport({
      getStatus: vi.fn().mockRejectedValue(new AuthRequiredError('API key required')),
    });
    await useTelemetryStore.getState().pollOnce(authTransport);
    expect(useTelemetryStore.getState().connectionState).toBe('auth_required');
    expect(useAuthStore.getState().authRequired).toBe(true);
    expect(useAuthStore.getState().apiKey).toBeNull();
    expect(useAuthStore.getState().rememberSession).toBe(false);

    // Failed unlockWithKey must not restore prior apiKey
    const unlocked = await useAuthStore.getState().unlockWithKey('bad-key', true, authTransport);
    expect(unlocked).toBe(false);
    expect(useAuthStore.getState().apiKey).toBeNull();
    expect(useAuthStore.getState().authRequired).toBe(true);

    // Polling skips pollOnce while authRequired is true
    const lockedPollTransport = makeMockTransport();
    const stopLocked = useTelemetryStore.getState().startPolling(lockedPollTransport);
    expect(lockedPollTransport.getStatus).not.toHaveBeenCalled();
    stopLocked();

    // Verify visibilitychange pause sets paused state and skips timer polls when hidden
    const normalTransport = makeMockTransport();
    useAuthStore.getState().reset();
    useTelemetryStore.getState().reset();

    Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
    const stop = useTelemetryStore.getState().startPolling(normalTransport);
    document.dispatchEvent(new Event('visibilitychange'));
    expect(useTelemetryStore.getState().paused).toBe(true);
    stop();
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => false });
  });
});

describe('usePullStore persistence', () => {
  beforeEach(() => {
    usePullStore.getState().reset();
    useTelemetryStore.getState().reset();
  });

  it('persists pull progress and supports cancellation across callers', async () => {
    let abortSignal: AbortSignal | undefined;
    const transport = makeMockTransport({
      pullModel: vi.fn((_model, { signal, onProgress }) => {
        abortSignal = signal;
        onProgress({ status: 'downloading', completed: 25, total: 100 });
        return new Promise<void>((_resolve, reject) => {
          signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        });
      }),
    });

    const pullPromise = usePullStore.getState().startPull('Qwen/Qwen3-8B', transport);
    expect(usePullStore.getState().pulling).toBe(true);
    expect(usePullStore.getState().repo).toBe('Qwen/Qwen3-8B');
    expect(usePullStore.getState().progress).toEqual({
      status: 'downloading',
      completed: 25,
      total: 100,
    });

    usePullStore.getState().cancelPull();
    await pullPromise;
    expect(abortSignal?.aborted).toBe(true);
    expect(usePullStore.getState().pulling).toBe(false);
  });
});
