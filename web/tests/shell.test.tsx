import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppShell } from '../src/shell/AppShell';
import { createBrowserStorageAdapter } from '../src/storage/browser';
import { useAuthStore } from '../src/stores/auth';
import { useChatStore } from '../src/stores/chat';
import { useTelemetryStore } from '../src/stores/telemetry';
import { useUiStore } from '../src/stores/ui';
import { AuthRequiredError, type CinderTransport } from '../src/transport/types';

function makeShellTransport(authorized = true): CinderTransport {
  return {
    getStatus: vi.fn().mockImplementation(async () => {
      if (!authorized && !useAuthStore.getState().apiKey) {
        throw new AuthRequiredError('API key required');
      }
      return {
        kind: 'router',
        router: {
          status: 'ok',
          mode: 'router',
          auto_policy: 'lru',
          keep_awake_active: false,
          hardware: {
            host_ram_bytes: 128 * 1024 ** 3,
            uma_total_bytes: 128 * 1024 ** 3,
            uma_used_bytes: 40 * 1024 ** 3,
            metal_budget_bytes: 96 * 1024 ** 3,
            metal_reserved_bytes: 12 * 1024 ** 3,
            pinned_metal_bytes: 0,
            hip_available: true,
            hip_budget_bytes: 32 * 1024 ** 3,
            hip_reserved_bytes: 10 * 1024 ** 3,
            pinned_hip_bytes: 0,
            loaded_count: 1,
            max_loaded: 4,
            daemon: {
              online: true,
              product_name: 'AMD Radeon AI PRO R9700',
              pci_id: '1002:7551',
              gfx_target: 'gfx1201',
              active_clients: 1,
              gpu_temp_c: 55,
              vram_used_bytes: 10 * 1024 ** 3,
              vram_total_bytes: 32 * 1024 ** 3,
              dart_used_bytes: 64 * 1024 ** 2,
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
              pid: 101,
              metal_reserved_bytes: 12 * 1024 ** 3,
              hip_reserved_bytes: 10 * 1024 ** 3,
              mode: 'layer_split',
              context_length: 32768,
            },
          ],
        },
      };
    }),
    getModelStatus: vi.fn().mockResolvedValue({
      model_id: 'qwen3-32b',
      registration: 'router',
      mode: 'layer_split',
      zero_copy: true,
      vision: false,
      video: false,
      audio: false,
      audio_vlm: false,
      tts: false,
      placement: { split_layer: 16, n_layers: 32, first_gpu: 'metal', second_gpu: 'hip' },
      status: {
        phase: 'ready',
        active_requests: 0,
        queued_requests: 0,
        keep_awake_active: false,
        watchdog_enabled: true,
        watchdog_timeout_sec: 30,
        watchdog_tripped: false,
        watchdog_trips_total: 0,
        watchdog_stall_ms: 0,
        watchdog_op: '',
      },
      prefix_cache: {
        entries: 0,
        bytes: 0,
        hits: 0,
        misses: 0,
        saved_tokens: 0,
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
        total_blocks: 100,
        initial_blocks: 100,
        max_blocks: 200,
        grow_count: 0,
        used_blocks: 25,
        warm_blocks: 0,
        free_blocks: 75,
        shared_block_hits: 0,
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
    getMetrics: vi.fn().mockResolvedValue(''),
    getSlots: vi.fn().mockResolvedValue([]),
    getModels: vi.fn().mockResolvedValue([{ id: 'qwen3-32b', object: 'model', owned_by: 'cinder', loaded: true }]),
    getLoras: vi.fn().mockResolvedValue([]),
    streamChat: vi.fn(),
    streamCompletion: vi.fn(),
    loadModel: vi.fn(),
    unloadModel: vi.fn(),
    releaseMemory: vi.fn().mockResolvedValue({ status: 'ok', summary: 'Released 0 models' }),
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

describe('AppShell A1.5 layout and interactions', () => {
  beforeEach(() => {
    useAuthStore.getState().reset();
    useTelemetryStore.getState().reset();
    useUiStore.getState().reset(createBrowserStorageAdapter());
    useChatStore.getState().resetForTests(createBrowserStorageAdapter());
    document.documentElement.dataset.theme = 'light';
  });

  it('renders TopBar, LeftSidebar, BottomHardwareStrip, theme toggle, segmented control, and fabric drawer', async () => {
    const user = userEvent.setup();
    const transport = makeShellTransport(true);
    await useTelemetryStore.getState().pollOnce(transport);

    render(
      <AppShell transport={transport}>
        <div data-testid="workspace-outlet">Workspace Body</div>
      </AppShell>
    );

    expect(screen.getByText('Cinder')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Chat/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Monitor/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Models/i })).toBeInTheDocument();
    expect(screen.getByText('Loaded Pool')).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Logprobs' })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Raw' })).toBeInTheDocument();
    expect(useUiStore.getState().inspectorOpen).toBe(false);

    // Light/Dark toggle updates document.documentElement.dataset.theme
    await user.click(screen.getByRole('button', { name: /Toggle theme/i }));
    expect(document.documentElement.dataset.theme).toBe('dark');

    // Bottom strip Expand Fabric opens slide-up drawer
    await user.click(screen.getByRole('button', { name: /Expand Fabric/i }));
    expect(screen.getByText(/Heterogeneous Compute Fabric/i)).toBeInTheDocument();

    // Switching to Monitor hides Chat | Logprobs | Raw segmented control
    await user.click(screen.getByRole('button', { name: /^Monitor/i }));
    expect(screen.queryByRole('tab', { name: 'Logprobs' })).not.toBeInTheDocument();
  });

  it('opens AuthGate when authRequired is true and unlocks cleanly with API key', async () => {
    const user = userEvent.setup();
    const transport = makeShellTransport(false);
    await useTelemetryStore.getState().pollOnce(transport);

    render(
      <AppShell transport={transport}>
        <div>Protected</div>
      </AppShell>
    );

    expect(screen.getByText(/Unlock Cinder API/i)).toBeInTheDocument();
    const input = screen.getByLabelText(/API Key/i);
    await user.type(input, 'valid-token');
    await user.click(screen.getByRole('button', { name: /Unlock/i }));

    await waitFor(() => {
      expect(useAuthStore.getState().authRequired).toBe(false);
      expect(useAuthStore.getState().apiKey).toBe('valid-token');
    });
  });

  it('treats idle and active single-server states as green resident models in TopBar', async () => {
    const base = makeShellTransport(true);
    const singleIdleTransport: CinderTransport = {
      ...base,
      getStatus: vi.fn().mockResolvedValue({
        kind: 'server',
        server: {
          model_id: 'qwen3-32b',
          registration: 'single',
          mode: 'metal',
          zero_copy: true,
          vision: false,
          video: false,
          audio: false,
          audio_vlm: false,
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
      getModels: vi.fn().mockResolvedValue([{ id: 'qwen3-32b', object: 'model', owned_by: 'cinder' }]),
    };

    await useTelemetryStore.getState().pollOnce(singleIdleTransport);
    render(
      <AppShell transport={singleIdleTransport}>
        <div>Single Server</div>
      </AppShell>
    );

    const pill = screen.getByTestId('model-pill');
    const dot = pill.querySelector('span.rounded-full');
    expect(dot?.className).toContain('--status-green');
  });

  it('wraps long unbreakable error messages inside ToastHost without clipping dismiss button', async () => {
    const user = userEvent.setup();
    const transport = makeShellTransport(true);
    await useTelemetryStore.getState().pollOnce(transport);

    const longMsg =
      "cannot inspect model 'Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB': unsupported unquantized dtype on 'model.language_model.layers.1.ple.ple_embedding.layer_multipliers'";
    useUiStore.getState().pushToast(longMsg, 'error');

    render(
      <AppShell transport={transport}>
        <div>Body</div>
      </AppShell>
    );

    const text = screen.getByText(longMsg);
    expect(text.className).toContain('[overflow-wrap:anywhere]');
    expect(text.className).toContain('min-w-0');
    const dismiss = screen.getByRole('button', { name: 'Dismiss notification' });
    expect(dismiss.className).toContain('shrink-0');

    await user.click(dismiss);
    expect(screen.queryByText(longMsg)).not.toBeInTheDocument();
  });
});
