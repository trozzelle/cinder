import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createBrowserStorageAdapter } from '../src/storage/browser';
import { useAuthStore } from '../src/stores/auth';
import { useChatStore } from '../src/stores/chat';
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
    loadModel: vi.fn(),
    unloadModel: vi.fn(),
    releaseMemory: vi.fn(),
    reloadRouter: vi.fn(),
    pullModel: vi.fn(),
    createOllamaModel: vi.fn(),
    deleteOllamaModel: vi.fn(),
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

  it('pauses polling when document.hidden is true and triggers authRequired on 401', async () => {
    const authTransport = makeMockTransport({
      getStatus: vi.fn().mockRejectedValue(new AuthRequiredError('API key required')),
    });
    await useTelemetryStore.getState().pollOnce(authTransport);
    expect(useTelemetryStore.getState().connectionState).toBe('auth_required');
    expect(useAuthStore.getState().authRequired).toBe(true);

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
