import type { LogprobToken, ToolCall } from '../transport/types';

export type AttachmentKind = 'image' | 'pdf' | 'audio';

export interface Attachment {
  id: string;
  kind: AttachmentKind;
  name: string;
  mimeType: string;
  sizeBytes: number;
  dataUrl: string;
}

export interface MessageMetrics {
  ttftMs?: number;
  totalMs?: number;
  tokPerSec?: number;
  promptTokens?: number;
  completionTokens?: number;
}

export interface MessageNode {
  id: string;
  parentId: string | null;
  childrenIds: string[];
  role: 'user' | 'assistant' | 'system';
  content: string;
  reasoningContent: string;
  toolCalls: ToolCall[];
  logprobs?: LogprobToken[];
  attachments?: Attachment[];
  modelId?: string;
  requestId?: string;
  createdAt: number;
  rawRequest?: unknown;
  rawResponse?: unknown;
  metrics?: MessageMetrics;
}

export interface Thread {
  id: string;
  title: string;
  modelId: string;
  createdAt: number;
  updatedAt: number;
  rootNodeIds: string[];
  nodes: Record<string, MessageNode>;
  activeLeafId: string | null;
}

export type StructuredOutputMode = 'off' | 'json_schema' | 'gbnf';

export interface SamplerSettings {
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  repeatPenalty: number;
  maxTokens: number;
  seed: number | null;
  thinkingEnabled: boolean;
  thinkingBudgetTokens: number;
  logprobsEnabled: boolean;
  topLogprobs: number;
  selectedLora: string | null;
  structuredMode: StructuredOutputMode;
  jsonSchemaText: string;
  gbnfText: string;
}

export interface UiPreferences {
  theme: 'light' | 'dark';
  inspectorOpen: boolean;
  sidebarCollapsed: boolean;
  pollIntervalMs: number;
  systemPrompt: string;
  samplerPreset: SamplerSettings;
}

export interface StorageAdapter {
  listThreads(): Promise<Thread[]>;
  getThread(id: string): Promise<Thread | null>;
  saveThread(thread: Thread): Promise<void>;
  deleteThread(id: string): Promise<void>;
  loadPreferences(): UiPreferences;
  savePreferences(prefs: UiPreferences): void;
}
