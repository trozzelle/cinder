export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;
  readonly requestId?: string;

  constructor(status: number, message: string, code?: string, requestId?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export class AuthRequiredError extends ApiError {
  constructor(message = 'Authentication required', code = 'unauthorized', requestId?: string) {
    super(401, message, code, requestId);
    this.name = 'AuthRequiredError';
  }
}

export class ModelBusyError extends ApiError {
  constructor(message = 'Model has active requests', code = 'model_busy') {
    super(409, message, code);
    this.name = 'ModelBusyError';
  }
}

export interface HostUmaTelemetry {
  uma_total_bytes?: number;
  uma_used_bytes?: number;
  uma_wired_bytes?: number;
  uma_active_bytes?: number;
  uma_free_bytes?: number;
  metal_wired_limit_bytes?: number;
}

export interface DaemonStatusJson {
  online: boolean;
  product_name: string;
  pci_id: string;
  gfx_target: string;
  active_clients: number;
  gpu_temp_c?: number;
  vram_used_bytes?: number;
  vram_total_bytes?: number;
  dart_used_bytes: number;
  dart_pool_bytes: number;
}

export interface RouterHardware extends HostUmaTelemetry {
  host_ram_bytes: number;
  metal_budget_bytes: number;
  metal_reserved_bytes: number;
  pinned_metal_bytes: number;
  hip_available: boolean;
  hip_budget_bytes: number;
  hip_reserved_bytes: number;
  pinned_hip_bytes: number;
  loaded_count: number;
  max_loaded: number;
  daemon?: DaemonStatusJson | null;
}

export interface RouterModelSlot {
  id: string;
  state: string;
  pinned: boolean;
  draining: boolean;
  active_requests: number;
  port: number;
  pid: number;
  metal_reserved_bytes: number;
  hip_reserved_bytes: number;
  mode?: string;
  context_length?: number;
  reason?: string;
  idle_remaining_ms?: number;
  last_error?: string;
}

export type LogLevel = 'error' | 'warn' | 'info' | 'debug';

export interface LoggingStatusState {
  level: LogLevel;
  configured_level?: LogLevel;
  format: 'text' | 'json';
  log_prompts: boolean;
  full_logging: boolean;
  os_log: boolean;
  file_enabled: boolean;
}

export interface LogRecord {
  seq: number;
  ts: string;
  level: LogLevel;
  component: string;
  msg: string;
  request_id?: string;
  model?: string;
  fields?: Record<string, string | number | boolean>;
  input_payload?: string;
  output_payload?: string;
}

export interface LogsResponse {
  records: LogRecord[];
  next_seq: number;
  config: LoggingStatusState;
}

export interface LogsQueryOptions {
  after?: number;
  limit?: number;
  level?: LogLevel;
  component?: string;
  model?: string;
  q?: string;
}

export interface LogConfigUpdatePayload {
  level?: LogLevel;
  log_prompts?: boolean;
  full_logging?: boolean;
}

export interface LogConfigUpdateResponse {
  status: string;
  config: LoggingStatusState;
  warning?: string;
}

export interface RouterStatus {
  status: string;
  mode: 'router';
  auto_policy: string;
  keep_awake_active: boolean;
  hardware: RouterHardware;
  models: RouterModelSlot[];
  logging?: LoggingStatusState;
}

export interface PlacementInfo {
  split_layer: number;
  n_layers: number;
  first_gpu: string;
  second_gpu: string;
}

export interface EngineRuntimeStatus {
  phase: string;
  active_requests: number;
  queued_requests: number;
  keep_awake_active: boolean;
  watchdog_enabled: boolean;
  watchdog_timeout_sec: number;
  watchdog_tripped: boolean;
  watchdog_trips_total: number;
  watchdog_stall_ms: number;
  watchdog_op: string;
}

export interface PrefixCacheStats {
  entries: number;
  bytes: number;
  hits: number;
  misses: number;
  saved_tokens: number;
  disk_enabled: boolean;
  disk_entries: number;
  disk_bytes: number;
  disk_hits: number;
  disk_writes: number;
  disk_bytes_written: number;
  disk_evictions: number;
}

export interface BatchStats {
  batch_size: number;
  max_batch_size: number;
  decoding_slots: number;
  prefilling_slots: number;
  spec_mode_active: boolean;
}

export interface KvPoolStats {
  block_size: number;
  total_blocks: number;
  initial_blocks: number;
  max_blocks: number;
  grow_count: number;
  used_blocks: number;
  warm_blocks: number;
  free_blocks: number;
  shared_block_hits: number;
  block_evictions: number;
  preemptions: number;
  kv_type_k: string;
  kv_type_v: string;
  state_format: string;
  cached_state_format: string;
}

export interface KvSwapStats {
  disk_enabled: boolean;
  ram_entries: number;
  ram_bytes: number;
  disk_entries: number;
  disk_bytes: number;
  disk_spills: number;
  disk_restores: number;
  disk_bytes_written: number;
  disk_bytes_read: number;
  prefetch_hits: number;
  errors: number;
}

export interface MoeCacheStats {
  enabled: boolean;
  cold_tier: string;
  slots_per_layer: number;
  total_experts: number;
  n_cached_layers: number;
  cache_vram_bytes: number;
  hits: number;
  misses: number;
  hit_rate: number;
  evictions: number;
  cpu_cold_evals: number;
  stream_bytes: number;
  waves_total: number;
}

export interface LayerSplitPipelineStats {
  enabled: boolean;
  microbatch_steps: number;
  solo_attempts: number;
  solo_hits: number;
  solo_misses: number;
  solo_rollbacks: number;
}

export interface ServerStatus {
  model_id: string;
  registration: string;
  mode: string;
  fit_reason?: string;
  zero_copy: boolean;
  vision: boolean;
  video: boolean;
  audio: boolean;
  audio_vlm: boolean;
  tts: boolean;
  placement?: PlacementInfo;
  hardware?: HostUmaTelemetry;
  status: EngineRuntimeStatus;
  prefix_cache: PrefixCacheStats;
  batch: BatchStats;
  kv_pool: KvPoolStats;
  kv_swap: KvSwapStats;
  moe_cache: MoeCacheStats;
  layer_split_pipeline?: LayerSplitPipelineStats;
  logging?: LoggingStatusState;
}

export type ParsedStatus =
  | { kind: 'router'; router: RouterStatus }
  | { kind: 'server'; server: ServerStatus };

export interface SlotInfo {
  id: number;
  is_processing: boolean;
  n_ctx: number;
  id_task: number;
  n_past: number;
  n_decoded: number;
  has_snapshot: boolean;
  snapshot_tokens: number;
}

export interface ModelEntry {
  id: string;
  object: string;
  owned_by: string;
  loaded?: boolean;
  state?: string;
  pinned?: boolean;
  mode?: string;
  context_length?: number;
  max_model_len?: number;
  estimated_metal_bytes?: number;
  estimated_hip_bytes?: number;
  vision?: boolean;
  video?: boolean;
  audio?: boolean;
  audio_vlm?: boolean;
  tts?: boolean;
  parent?: string;
  lora?: string;
  loras?: string[];
  aliases?: string[];
  profiles?: string[];
  custom_from?: string;
  profile_of?: string;
  alias_of?: string;
}

export interface LoraInfo {
  id: number;
  name: string;
  path: string;
  format: string;
  default_scale: number;
  default_active: boolean;
  rank_max: number;
  target_count: number;
  memory_bytes: number;
  draining: boolean;
}

export interface TopLogprobEntry {
  token: string;
  logprob: number;
  bytes?: number[];
}

export interface LogprobToken {
  token: string;
  logprob: number;
  bytes?: number[];
  top_logprobs: TopLogprobEntry[];
}

export interface ToolCall {
  id: string;
  type: 'function';
  function: {
    name: string;
    arguments: string;
  };
}

export interface ToolCallDelta {
  index: number;
  id?: string;
  type?: string;
  name?: string;
  argumentsChunk?: string;
}

export interface ChatUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface SseDelta {
  content?: string;
  reasoningContent?: string;
  toolCalls?: ToolCallDelta[];
  logprobs?: LogprobToken[];
  finishReason?: string | null;
  usage?: ChatUsage;
}

export interface SseStreamSummary {
  content: string;
  reasoningContent: string;
  toolCalls: ToolCall[];
  logprobs: LogprobToken[];
  finishReason: string | null;
  usage?: ChatUsage;
  ttftMs?: number;
  totalMs: number;
  rawEvents: unknown[];
  requestId?: string;
}

export type ChatContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string } }
  | { type: 'input_audio'; input_audio: { data: string; format: string } }
  | { type: 'file'; file: { filename: string; file_data: string } };

export interface ChatWireMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | ChatContentPart[];
}

export interface ChatCompletionRequestPayload {
  model: string;
  messages: ChatWireMessage[];
  stream: boolean;
  stream_options?: { include_usage: boolean };
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  repeat_penalty?: number;
  max_tokens?: number;
  seed?: number;
  logprobs?: boolean;
  top_logprobs?: number;
  chat_template_kwargs?: { enable_thinking?: boolean };
  thinking_token_budget?: number;
  adapters?: Array<{ name: string; scale?: number }>;
  response_format?:
    | { type: 'text' }
    | { type: 'json_object' }
    | { type: 'json_schema'; json_schema: { name: string; strict?: boolean; schema: Record<string, unknown> } };
  grammar?: string;
}

export interface CompletionRequestPayload {
  model: string;
  prompt: string;
  stream: boolean;
  stream_options?: { include_usage: boolean };
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  repeat_penalty?: number;
  max_tokens?: number;
  seed?: number;
  logprobs?: number;
  stop?: string[];
  adapters?: Array<{ name: string; scale?: number }>;
  grammar?: string;
}

export interface ActionResult {
  status: string;
  summary: string;
  raw?: unknown;
}

export interface PullProgressEvent {
  status: string;
  digest?: string;
  total?: number;
  completed?: number;
  error?: string;
}

export interface CreateOllamaModelRequest {
  model: string;
  from: string;
  system?: string;
  parameters?: Record<string, unknown>;
  adapters?: string[];
}

export interface CinderTransport {
  getStatus(): Promise<ParsedStatus>;
  getModelStatus(modelId: string): Promise<ServerStatus>;
  getMetrics(modelId?: string): Promise<string>;
  getSlots(modelId?: string): Promise<SlotInfo[]>;
  getModels(): Promise<ModelEntry[]>;
  getLoras(modelId?: string): Promise<LoraInfo[]>;
  streamChat(
    req: ChatCompletionRequestPayload,
    opts: {
      signal?: AbortSignal;
      onDelta: (delta: SseDelta) => void;
    }
  ): Promise<SseStreamSummary>;
  streamCompletion(
    req: CompletionRequestPayload,
    opts: {
      signal?: AbortSignal;
      initialInThink?: boolean;
      onDelta: (delta: SseDelta) => void;
    }
  ): Promise<SseStreamSummary>;
  loadModel(model: string): Promise<ActionResult>;
  unloadModel(model: string, force?: boolean): Promise<ActionResult>;
  releaseMemory(device?: 'all' | 'metal' | 'hip', includePinned?: boolean): Promise<ActionResult>;
  reloadRouter(): Promise<ActionResult>;
  pullModel(
    model: string,
    opts: {
      signal?: AbortSignal;
      onProgress: (ev: PullProgressEvent) => void;
    }
  ): Promise<void>;
  createOllamaModel(req: CreateOllamaModelRequest): Promise<ActionResult>;
  deleteOllamaModel(model: string): Promise<ActionResult>;
  getLogs(opts?: LogsQueryOptions): Promise<LogsResponse>;
  streamLogs(
    opts: LogsQueryOptions,
    handlers: {
      onRecord: (rec: LogRecord) => void;
      onError?: (err: Error) => void;
    },
    signal?: AbortSignal,
    lastEventId?: number
  ): Promise<void>;
  updateLogsConfig(payload: LogConfigUpdatePayload): Promise<LogConfigUpdateResponse>;
}
