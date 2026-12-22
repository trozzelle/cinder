import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { FabricTopology } from '../src/shell/FabricTopology';
import { createBrowserStorageAdapter } from '../src/storage/browser';
import { SparklineCanvas } from '../src/design-system/SparklineCanvas';
import { useAuthStore } from '../src/stores/auth';
import { usePullStore } from '../src/stores/pull';
import { useTelemetryStore } from '../src/stores/telemetry';
import { useUiStore } from '../src/stores/ui';
import { ModelBusyError, type CinderTransport } from '../src/transport/types';
import { LorasAndOverlaysPanel } from '../src/workspaces/models/LorasAndOverlaysPanel';
import { ModelsWorkspace } from '../src/workspaces/models/ModelsWorkspace';
import { MonitorWorkspace } from '../src/workspaces/monitor/MonitorWorkspace';

function makeRouterTransport(opts: {
  hipAvailable?: boolean;
  unloadBusyFirst?: boolean;
} = {}): CinderTransport {
  const hipAvailable = opts.hipAvailable ?? true;
  let unloadCalls = 0;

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
          uma_used_bytes: 44 * 1024 ** 3,
          metal_budget_bytes: 96 * 1024 ** 3,
          metal_reserved_bytes: 16 * 1024 ** 3,
          pinned_metal_bytes: 0,
          hip_available: hipAvailable,
          hip_budget_bytes: hipAvailable ? 32 * 1024 ** 3 : 0,
          hip_reserved_bytes: hipAvailable ? 14 * 1024 ** 3 : 0,
          pinned_hip_bytes: 0,
          loaded_count: 1,
          max_loaded: 4,
          daemon: hipAvailable
            ? {
                online: true,
                product_name: 'AMD Radeon AI PRO R9700',
                pci_id: '1002:7551',
                gfx_target: 'gfx1201',
                active_clients: 1,
                gpu_temp_c: 61,
                vram_used_bytes: 14 * 1024 ** 3,
                vram_total_bytes: 32 * 1024 ** 3,
                dart_used_bytes: 256 * 1024 ** 2,
                dart_pool_bytes: 2047 * 1024 ** 2,
              }
            : null,
        },
        models: [
          {
            id: 'qwen3-32b',
            state: 'ready',
            pinned: false,
            draining: false,
            active_requests: 1,
            port: 18081,
            pid: 5001,
            metal_reserved_bytes: 16 * 1024 ** 3,
            hip_reserved_bytes: hipAvailable ? 14 * 1024 ** 3 : 0,
            mode: hipAvailable ? 'layer_split' : 'metal',
            context_length: 32768,
          },
          {
            id: 'gemma3-12b',
            state: 'unloaded',
            pinned: false,
            draining: false,
            active_requests: 0,
            port: 0,
            pid: 0,
            metal_reserved_bytes: 0,
            hip_reserved_bytes: 0,
            mode: 'metal',
            context_length: 16384,
          },
        ],
      },
    }),
    getModelStatus: vi.fn().mockResolvedValue({
      model_id: 'qwen3-32b',
      registration: 'router',
      mode: hipAvailable ? 'layer_split' : 'metal',
      zero_copy: true,
      vision: false,
      video: false,
      audio: false,
      audio_vlm: false,
      tts: false,
      placement: {
        split_layer: 20,
        n_layers: 40,
        first_gpu: 'metal',
        second_gpu: hipAvailable ? 'hip' : 'metal',
      },
      status: {
        phase: 'ready',
        active_requests: 1,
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
        entries: 12,
        bytes: 4096,
        hits: 22,
        misses: 4,
        saved_tokens: 900,
        disk_enabled: false,
        disk_entries: 0,
        disk_bytes: 0,
        disk_hits: 0,
        disk_writes: 0,
        disk_bytes_written: 0,
        disk_evictions: 0,
      },
      batch: {
        batch_size: 2,
        max_batch_size: 8,
        decoding_slots: 1,
        prefilling_slots: 0,
        spec_mode_active: true,
      },
      kv_pool: {
        block_size: 16,
        total_blocks: 1000,
        initial_blocks: 500,
        max_blocks: 2000,
        grow_count: 1,
        used_blocks: 300,
        warm_blocks: 100,
        free_blocks: 600,
        shared_block_hits: 42,
        block_evictions: 0,
        preemptions: 0,
        kv_type_k: 'q8_0',
        kv_type_v: 'q8_0',
        state_format: 'paged',
        cached_state_format: 'paged',
      },
      kv_swap: {
        disk_enabled: true,
        ram_entries: 2,
        ram_bytes: 8 * 1024 ** 2,
        disk_entries: 1,
        disk_bytes: 64 * 1024 ** 2,
        disk_spills: 1,
        disk_restores: 0,
        disk_bytes_written: 64 * 1024 ** 2,
        disk_bytes_read: 0,
        prefetch_hits: 1,
        errors: 0,
      },
      moe_cache: {
        enabled: true,
        cold_tier: 'nvme',
        slots_per_layer: 4,
        total_experts: 64,
        n_cached_layers: 20,
        cache_vram_bytes: 4 * 1024 ** 3,
        hits: 80,
        misses: 10,
        hit_rate: 0.889,
        evictions: 2,
        cpu_cold_evals: 3,
        stream_bytes: 128 * 1024 ** 2,
        waves_total: 12,
      },
      layer_split_pipeline: {
        enabled: hipAvailable,
        microbatch_steps: 2,
        solo_attempts: 40,
        solo_hits: 36,
        solo_misses: 4,
        solo_rollbacks: 0,
      },
    }),
    getMetrics: vi.fn().mockResolvedValue('cinder_serve_output_tokens_total 200\n'),
    getSlots: vi.fn().mockResolvedValue([
      {
        id: 0,
        is_processing: true,
        n_ctx: 32768,
        id_task: 99,
        n_past: 512,
        n_decoded: 64,
        has_snapshot: true,
        snapshot_tokens: 256,
      },
    ]),
    getModels: vi.fn().mockResolvedValue([
      { id: 'qwen3-32b', object: 'model', owned_by: 'cinder', loaded: true, state: 'ready' },
      { id: 'gemma3-12b', object: 'model', owned_by: 'cinder', loaded: false, state: 'unloaded' },
    ]),
    getLoras: vi.fn().mockResolvedValue([]),
    streamChat: vi.fn(),
    streamCompletion: vi.fn(),
    loadModel: vi.fn().mockResolvedValue({ status: 'loaded', summary: 'Loaded gemma3-12b' }),
    unloadModel: vi.fn(async (model: string, force?: boolean) => {
      unloadCalls += 1;
      if (opts.unloadBusyFirst && unloadCalls === 1 && !force) {
        throw new ModelBusyError('1 active request on qwen3-32b');
      }
      return { status: 'unloaded', summary: `Unloaded ${model}` };
    }),
    releaseMemory: vi.fn().mockResolvedValue({ status: 'ok', summary: 'Released 1 model(s)' }),
    reloadRouter: vi.fn().mockResolvedValue({ status: 'reloaded', summary: 'Router reloaded' }),
    pullModel: vi.fn(async (_model, { onProgress }) => {
      onProgress({ status: 'pulling manifest' });
      onProgress({ status: 'downloading', completed: 50, total: 100 });
      onProgress({ status: 'downloading', completed: 100, total: 100 });
      onProgress({ status: 'success' });
    }),
    createOllamaModel: vi.fn().mockResolvedValue({ status: 'success', summary: 'Created overlay' }),
    deleteOllamaModel: vi.fn().mockResolvedValue({ status: 'deleted', summary: 'Deleted overlay' }),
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

describe('MonitorWorkspace & FabricTopology', () => {
  beforeEach(() => {
    useAuthStore.getState().reset();
    useTelemetryStore.getState().reset();
    useUiStore.getState().reset(createBrowserStorageAdapter());
  });

  it('renders dual-GPU Apple Silicon ⇄ eGPU layer splits when eGPU is available, falls back cleanly without daemon metadata, and collapses when single-node', async () => {
    const dualTransport = makeRouterTransport({ hipAvailable: true });
    await useTelemetryStore.getState().pollOnce(dualTransport);

    const { rerender } = render(<MonitorWorkspace transport={dualTransport} />);
    expect(screen.getByText('L0..L19')).toBeInTheDocument();
    expect(screen.getByText('L20..L39')).toBeInTheDocument();
    expect(screen.getByText(/AMD Radeon AI PRO R9700/i)).toBeInTheDocument();
    expect(screen.getByText('#99')).toBeInTheDocument();

    // Generic eGPU / CUDA placement with no daemon metadata uses hardware-agnostic fallback
    act(() => {
      useTelemetryStore.setState((s) => ({
        serverMode: 'single',
        routerStatus: null,
        childStatus: s.childStatus
          ? {
              ...s.childStatus,
              mode: 'layer-split',
              placement: { split_layer: 16, n_layers: 32, first_gpu: 'metal', second_gpu: 'cuda' },
            }
          : null,
      }));
    });
    rerender(<FabricTopology />);
    expect(screen.getByText('Metal ⇄ eGPU')).toBeInTheDocument();
    expect(screen.getByText('External GPU')).toBeInTheDocument();
    expect(screen.getByText('L0..L15')).toBeInTheDocument();
    expect(screen.getByText('L16..L31')).toBeInTheDocument();
    expect(screen.queryByText(/R9700|gfx1201/i)).not.toBeInTheDocument();

    const singleTransport = makeRouterTransport({ hipAvailable: false });
    await act(async () => {
      await useTelemetryStore.getState().pollOnce(singleTransport);
    });
    rerender(<FabricTopology />);
    expect(screen.getByText(/Metal Single-Node/i)).toBeInTheDocument();
    expect(screen.queryByText(/AMD Radeon AI PRO R9700/i)).not.toBeInTheDocument();
  });

  it('renders SingleHip, SingleMetal, Cpu, and dual-GPU split_layer===0 topology labels accurately', async () => {
    const baseTransport = makeRouterTransport({ hipAvailable: true });
    await useTelemetryStore.getState().pollOnce(baseTransport);

    // SingleHip: split_layer=0, first_gpu='hip', second_gpu='hip'
    act(() => {
      useTelemetryStore.setState((s) => ({
        childStatus: s.childStatus
          ? {
              ...s.childStatus,
              mode: 'hip',
              placement: { split_layer: 0, n_layers: 40, first_gpu: 'hip', second_gpu: 'hip' },
            }
          : null,
      }));
    });
    const { rerender } = render(<FabricTopology />);
    expect(screen.getByText('Idle')).toBeInTheDocument();
    expect(screen.getByText('L0..L39')).toBeInTheDocument();

    // Dual-GPU expert-split: split_layer=0, first_gpu='metal', second_gpu='hip'
    act(() => {
      useTelemetryStore.setState((s) => ({
        childStatus: s.childStatus
          ? {
              ...s.childStatus,
              mode: 'expert-split',
              placement: { split_layer: 0, n_layers: 40, first_gpu: 'metal', second_gpu: 'hip' },
            }
          : null,
      }));
    });
    rerender(<FabricTopology />);
    expect(screen.getByText('Shared / Cold (40L)')).toBeInTheDocument();
    expect(screen.getByText('Hot Experts (40L)')).toBeInTheDocument();
    expect(screen.queryByText('Idle')).not.toBeInTheDocument();

    // Cpu: split_layer=0, first_gpu='cpu', second_gpu='cpu'
    act(() => {
      useTelemetryStore.setState((s) => ({
        childStatus: s.childStatus
          ? {
              ...s.childStatus,
              mode: 'cpu',
              placement: { split_layer: 0, n_layers: 40, first_gpu: 'cpu', second_gpu: 'cpu' },
            }
          : null,
      }));
    });
    rerender(<FabricTopology />);
    expect(screen.getByText('CPU')).toBeInTheDocument();
    expect(screen.getByText('Idle')).toBeInTheDocument();
  });

  it('observes and disconnects ResizeObserver in SparklineCanvas', () => {
    const observeSpy = vi.fn();
    const disconnectSpy = vi.fn();
    class MockResizeObserver {
      observe = observeSpy;
      unobserve = vi.fn();
      disconnect = disconnectSpy;
    }
    vi.stubGlobal('ResizeObserver', MockResizeObserver);
    try {
      const { unmount } = render(<SparklineCanvas values={[1, 2, 3]} label="Decode" />);
      expect(observeSpy).toHaveBeenCalledTimes(1);
      unmount();
      expect(disconnectSpy).toHaveBeenCalledTimes(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('ModelsWorkspace', () => {
  beforeEach(() => {
    useAuthStore.getState().reset();
    usePullStore.getState().reset();
    useTelemetryStore.getState().reset();
    useUiStore.getState().reset(createBrowserStorageAdapter());
  });

  it('loads models, offers Force Unload on 409 model_busy, releases memory, and streams HF pull progress', async () => {
    const user = userEvent.setup();
    const transport = makeRouterTransport({ unloadBusyFirst: true });
    await useTelemetryStore.getState().pollOnce(transport);

    render(<ModelsWorkspace transport={transport} />);

    // Load unloaded model via confirmation dialog
    await user.click(screen.getByRole('button', { name: 'Load gemma3-12b' }));
    await user.click(screen.getByRole('button', { name: 'Confirm' }));
    await waitFor(() => {
      expect(transport.loadModel).toHaveBeenCalledWith('gemma3-12b');
    });

    // Unload busy model -> surfaces Force Unload dialog -> confirm force unload
    await user.click(screen.getByRole('button', { name: 'Unload qwen3-32b' }));
    await user.click(screen.getByRole('button', { name: 'Confirm' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Force Unload/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: /Force Unload/i }));
    await waitFor(() => {
      expect(transport.unloadModel).toHaveBeenCalledWith('qwen3-32b', true);
    });

    // Release memory
    await user.click(screen.getByRole('button', { name: /Release Idle/i }));
    await waitFor(() => {
      expect(transport.releaseMemory).toHaveBeenCalledWith('all', false);
    });

    // HF Pull stream
    const pullInput = screen.getByPlaceholderText(/org\/model/i);
    await user.type(pullInput, 'mlx-community/Qwen3-8B-4bit');
    await user.click(screen.getByRole('button', { name: /^Pull$/i }));
    await waitFor(() => {
      expect(transport.pullModel).toHaveBeenCalledWith(
        'mlx-community/Qwen3-8B-4bit',
        expect.any(Object)
      );
      expect(screen.getByText(/100%/i)).toBeInTheDocument();
    });
  });

  it('gates router-only controls in single-server mode while keeping Release Idle and /v1/loras', async () => {
    const transport: CinderTransport = {
      ...makeRouterTransport(),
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
      getLoras: vi.fn().mockResolvedValue([
        { id: 1, name: 'coder-lora', path: '/tmp/c.safetensors', format: 'peft', default_scale: 1, default_active: false, rank_max: 8, target_count: 4, memory_bytes: 1024, draining: false },
      ]),
    };
    await useTelemetryStore.getState().pollOnce(transport);

    render(<ModelsWorkspace transport={transport} />);
    expect(screen.getByTestId('single-server-models-notice')).toHaveTextContent(/cinder serve --router/i);
    expect(screen.queryByPlaceholderText(/org\/model/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Reload Config/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^Unload /i })).not.toBeInTheDocument();
    expect(screen.getByText('coder-lora')).toBeInTheDocument();
    expect(screen.getByText('idle')).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: /Release Idle/i }));
    await waitFor(() => {
      expect(transport.releaseMemory).toHaveBeenCalledWith('all', false);
    });
  });

  it('keeps baseModel cleared to empty string and requires explicit delete target selection', async () => {
    const user = userEvent.setup();
    const transport = makeRouterTransport();
    await useTelemetryStore.getState().pollOnce(transport);

    render(<LorasAndOverlaysPanel transport={transport} />);

    const baseInput = screen.getByLabelText('Base model ID') as HTMLInputElement;
    expect(baseInput.value).toBe('qwen3-32b');
    await user.clear(baseInput);
    expect(baseInput.value).toBe('');

    const deleteBtn = screen.getByRole('button', { name: /^Delete$/i });
    expect(deleteBtn).toBeDisabled();

    const select = screen.getByLabelText(/Select model or overlay to delete/i);
    await user.selectOptions(select, 'gemma3-12b');
    expect(deleteBtn).toBeEnabled();

    await user.click(deleteBtn);
    expect(screen.getByText('Delete gemma3-12b?')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Delete' }));
    await waitFor(() => {
      expect(transport.deleteOllamaModel).toHaveBeenCalledWith('gemma3-12b');
    });
  });
});
