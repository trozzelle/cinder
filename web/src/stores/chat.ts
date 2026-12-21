import { create } from 'zustand';
import { DEFAULT_UI_PREFERENCES } from '../storage/browser';
import type {
  Attachment,
  MessageNode,
  SamplerSettings,
  StorageAdapter,
  Thread,
} from '../storage/types';
import {
  AuthRequiredError,
  type ChatCompletionRequestPayload,
  type ChatContentPart,
  type ChatWireMessage,
  type CinderTransport,
  type LogprobToken,
  type ToolCall,
} from '../transport/types';
import { useAuthStore } from './auth';
import { getStorage, getTransport } from './runtime';
import { useTelemetryStore } from './telemetry';
import { useUiStore } from './ui';

let idCounter = 0;
function makeId(prefix: string): string {
  idCounter += 1;
  return `${prefix}-${Date.now().toString(36)}-${idCounter.toString(36)}`;
}

function resolveDeepestLeaf(thread: Thread, startNodeId: string): string {
  let cursor = startNodeId;
  while (true) {
    const node = thread.nodes[cursor];
    if (!node || node.childrenIds.length === 0) return cursor;
    cursor = node.childrenIds[node.childrenIds.length - 1]!;
  }
}

export function getThreadActivePath(thread: Thread | null): MessageNode[] {
  if (!thread || !thread.activeLeafId) return [];
  const path: MessageNode[] = [];
  let cursor: string | null = thread.activeLeafId;
  const seen = new Set<string>();
  while (cursor && !seen.has(cursor)) {
    seen.add(cursor);
    const node: MessageNode | undefined = thread.nodes[cursor];
    if (!node) break;
    path.push(node);
    cursor = node.parentId;
  }
  return path.reverse();
}

export interface SiblingInfo {
  index: number;
  total: number;
  siblingIds: string[];
}

export function computeSiblingInfo(thread: Thread, nodeId: string): SiblingInfo {
  const node = thread.nodes[nodeId];
  if (!node) return { index: 0, total: 1, siblingIds: [nodeId] };
  const siblings = node.parentId
    ? (thread.nodes[node.parentId]?.childrenIds ?? [nodeId])
    : thread.rootNodeIds;
  const idx = Math.max(0, siblings.indexOf(nodeId));
  return { index: idx, total: siblings.length, siblingIds: siblings };
}

function buildWireMessages(
  pathNodes: MessageNode[],
  systemPrompt: string
): ChatWireMessage[] {
  const out: ChatWireMessage[] = [];
  const sys = systemPrompt.trim();
  if (sys) {
    out.push({ role: 'system', content: sys });
  }
  for (const node of pathNodes) {
    if (node.attachments && node.attachments.length > 0 && node.role === 'user') {
      const parts: ChatContentPart[] = [];
      if (node.content.trim()) {
        parts.push({ type: 'text', text: node.content });
      }
      for (const att of node.attachments) {
        if (att.kind === 'image') {
          parts.push({ type: 'image_url', image_url: { url: att.dataUrl } });
        } else if (att.kind === 'audio') {
          const comma = att.dataUrl.indexOf(',');
          const b64 = comma >= 0 ? att.dataUrl.slice(comma + 1) : att.dataUrl;
          const fmt = att.mimeType.includes('wav') ? 'wav' : 'mp3';
          parts.push({ type: 'input_audio', input_audio: { data: b64, format: fmt } });
        } else {
          parts.push({
            type: 'file',
            file: { filename: att.name, file_data: att.dataUrl },
          });
        }
      }
      out.push({ role: 'user', content: parts });
    } else {
      out.push({ role: node.role, content: node.content });
    }
  }
  return out;
}

export interface StreamingDraft {
  active: boolean;
  threadId: string | null;
  nodeId: string | null;
  content: string;
  reasoningContent: string;
  toolCalls: ToolCall[];
  logprobs: LogprobToken[];
}

export interface ChatState {
  threads: Thread[];
  activeThreadId: string | null;
  draftText: string;
  pendingAttachments: Attachment[];
  systemPrompt: string;
  sampler: SamplerSettings;
  streaming: StreamingDraft;
  abortController: AbortController | null;

  initFromStorage: (storage?: StorageAdapter) => Promise<void>;
  createThread: (modelId?: string) => Thread;
  selectThread: (threadId: string) => void;
  deleteThread: (threadId: string) => Promise<void>;
  setDraftText: (text: string) => void;
  addPendingAttachment: (att: Attachment) => void;
  removePendingAttachment: (id: string) => void;
  clearPendingAttachments: () => void;
  setSystemPrompt: (prompt: string) => void;
  updateSampler: (patch: Partial<SamplerSettings>) => void;
  appendMessage: (
    threadId: string,
    msg: {
      parentId: string | null;
      role: 'user' | 'assistant' | 'system';
      content: string;
      reasoningContent?: string;
      toolCalls?: ToolCall[];
      logprobs?: LogprobToken[];
      attachments?: Attachment[];
      modelId?: string;
      rawRequest?: unknown;
      rawResponse?: unknown;
      metrics?: MessageNode['metrics'];
    }
  ) => MessageNode;
  getSiblingInfo: (thread: Thread, nodeId: string) => SiblingInfo;
  selectSibling: (threadId: string, nodeId: string, delta: number) => void;
  forkFromTokenAlternative: (
    threadId: string,
    nodeId: string,
    tokenIndex: number,
    altToken: string
  ) => { prefix: string; parentId: string | null; newNodeId: string };
  forkAndContinueTokenAlternative: (
    threadId: string,
    nodeId: string,
    tokenIndex: number,
    altToken: string,
    transport?: CinderTransport
  ) => Promise<void>;
  sendPrompt: (
    content: string,
    attachments?: Attachment[],
    transport?: CinderTransport
  ) => Promise<void>;
  regenerateAssistant: (
    threadId: string,
    assistantNodeId: string,
    transport?: CinderTransport
  ) => Promise<void>;
  stopStreaming: () => void;
  resetForTests: (storage?: StorageAdapter) => void;
}

const emptyStreaming = (): StreamingDraft => ({
  active: false,
  threadId: null,
  nodeId: null,
  content: '',
  reasoningContent: '',
  toolCalls: [],
  logprobs: [],
});

let activeStorage: StorageAdapter | null = null;

function storageRef(): StorageAdapter {
  return activeStorage ?? getStorage();
}

function savePrefsPatch(systemPrompt: string, sampler: SamplerSettings): void {
  const st = storageRef();
  const prev = st.loadPreferences();
  st.savePreferences({
    ...prev,
    systemPrompt,
    samplerPreset: sampler,
  });
}

function buildPayload(
  modelId: string,
  wireMessages: ChatWireMessage[],
  systemPrompt: string,
  sampler: SamplerSettings
): { payload: ChatCompletionRequestPayload; error?: string } {
  const payload: ChatCompletionRequestPayload = {
    model: modelId,
    messages: wireMessages,
    stream: true,
    stream_options: { include_usage: true },
    temperature: sampler.temperature,
    top_p: sampler.topP,
    top_k: sampler.topK,
    min_p: sampler.minP,
    repeat_penalty: sampler.repeatPenalty,
    max_tokens: sampler.maxTokens,
    enable_thinking: sampler.thinkingEnabled,
    thinking_budget_tokens: sampler.thinkingEnabled ? sampler.thinkingBudgetTokens : 0,
    logprobs: sampler.logprobsEnabled,
    top_logprobs: sampler.logprobsEnabled ? sampler.topLogprobs : undefined,
  };
  if (sampler.seed !== null && Number.isFinite(sampler.seed)) {
    payload.seed = sampler.seed;
  }
  if (sampler.selectedLora) {
    payload.adapters = [{ name: sampler.selectedLora, scale: 1.0 }];
  }
  if (sampler.structuredMode === 'json_schema') {
    try {
      const schema = JSON.parse(sampler.jsonSchemaText) as Record<string, unknown>;
      payload.response_format = {
        type: 'json_schema',
        json_schema: { name: 'output', strict: true, schema },
      };
    } catch {
      return { payload, error: 'Invalid JSON Schema in Inspector' };
    }
  } else if (sampler.structuredMode === 'gbnf') {
    if (!sampler.gbnfText.trim()) {
      return { payload, error: 'GBNF grammar cannot be empty' };
    }
    payload.grammar = sampler.gbnfText;
  }
  void systemPrompt;
  return { payload };
}

export const useChatStore = create<ChatState>((set, get) => {
  async function runCompletionOnAssistantNode(
    threadId: string,
    assistantNodeId: string,
    wireMessages: ChatWireMessage[],
    modelId: string,
    seedPrefix: string,
    transportOverride?: CinderTransport
  ): Promise<void> {
    const transport = transportOverride ?? getTransport();
    const { systemPrompt, sampler } = get();
    const built = buildPayload(modelId, wireMessages, systemPrompt, sampler);
    if (built.error) {
      useUiStore.getState().pushToast(built.error, 'error');
      return;
    }

    const abortController = new AbortController();
    let bufContent = seedPrefix;
    let bufReasoning = '';
    const bufLogprobs: LogprobToken[] = [];
    const bufTools = new Map<number, ToolCall>();
    let rafId: number | null = null;

    const flushStreamingToState = () => {
      rafId = null;
      const toolCalls = Array.from(bufTools.entries())
        .sort(([a], [b]) => a - b)
        .map(([, v]) => v);
      set((s) => {
        const nextThreads = s.threads.map((t) => {
          if (t.id !== threadId) return t;
          const prevNode = t.nodes[assistantNodeId];
          if (!prevNode) return t;
          return {
            ...t,
            updatedAt: Date.now(),
            nodes: {
              ...t.nodes,
              [assistantNodeId]: {
                ...prevNode,
                content: bufContent,
                reasoningContent: bufReasoning,
                toolCalls,
                logprobs: bufLogprobs.length > 0 ? [...bufLogprobs] : prevNode.logprobs,
              },
            },
          };
        });
        return {
          threads: nextThreads,
          streaming: {
            active: true,
            threadId,
            nodeId: assistantNodeId,
            content: bufContent,
            reasoningContent: bufReasoning,
            toolCalls,
            logprobs: [...bufLogprobs],
          },
        };
      });
    };

    const scheduleFlush = () => {
      if (typeof requestAnimationFrame === 'function') {
        if (rafId === null) {
          rafId = requestAnimationFrame(flushStreamingToState);
        }
      } else {
        flushStreamingToState();
      }
    };

    set({
      abortController,
      streaming: {
        active: true,
        threadId,
        nodeId: assistantNodeId,
        content: seedPrefix,
        reasoningContent: '',
        toolCalls: [],
        logprobs: [],
      },
    });

    try {
      const summary = await transport.streamChat(built.payload, {
        signal: abortController.signal,
        onDelta(delta) {
          if (delta.content) bufContent += delta.content;
          if (delta.reasoningContent) bufReasoning += delta.reasoningContent;
          if (delta.logprobs) bufLogprobs.push(...delta.logprobs);
          if (delta.toolCalls) {
            for (const tc of delta.toolCalls) {
              const cur = bufTools.get(tc.index) ?? {
                id: tc.id ?? `call_${tc.index}`,
                type: 'function' as const,
                function: { name: '', arguments: '' },
              };
              if (tc.id) cur.id = tc.id;
              if (tc.name) cur.function.name += tc.name;
              if (tc.argumentsChunk) cur.function.arguments += tc.argumentsChunk;
              bufTools.set(tc.index, cur);
            }
          }
          scheduleFlush();
        },
      });

      if (rafId !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(rafId);
        rafId = null;
      }

      const finalContent = seedPrefix + summary.content;
      const finalReasoning = summary.reasoningContent;
      const finalTools = summary.toolCalls;
      const finalLogprobs =
        summary.logprobs.length > 0
          ? [...(get().threads.find((t) => t.id === threadId)?.nodes[assistantNodeId]?.logprobs ?? []), ...summary.logprobs]
          : get().threads.find((t) => t.id === threadId)?.nodes[assistantNodeId]?.logprobs;
      const completionTokens = summary.usage?.completion_tokens ?? finalLogprobs?.length ?? 0;
      const tokPerSec =
        summary.totalMs > 0 && completionTokens > 0
          ? completionTokens / (summary.totalMs / 1000)
          : undefined;

      set((s) => ({
        abortController: null,
        streaming: emptyStreaming(),
        threads: s.threads.map((t) => {
          if (t.id !== threadId) return t;
          const prevNode = t.nodes[assistantNodeId];
          if (!prevNode) return t;
          const updated: Thread = {
            ...t,
            updatedAt: Date.now(),
            nodes: {
              ...t.nodes,
              [assistantNodeId]: {
                ...prevNode,
                content: finalContent,
                reasoningContent: finalReasoning,
                toolCalls: finalTools,
                logprobs: finalLogprobs,
                rawRequest: built.payload,
                rawResponse: {
                  finish_reason: summary.finishReason,
                  usage: summary.usage,
                  events: summary.rawEvents,
                },
                metrics: {
                  ttftMs: summary.ttftMs,
                  totalMs: summary.totalMs,
                  tokPerSec,
                  promptTokens: summary.usage?.prompt_tokens,
                  completionTokens: summary.usage?.completion_tokens,
                },
              },
            },
          };
          void storageRef().saveThread(updated);
          return updated;
        }),
      }));
    } catch (err) {
      if (rafId !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(rafId);
      }
      const aborted =
        abortController.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError');
      if (err instanceof AuthRequiredError) {
        useAuthStore.getState().requireAuth(err.message);
      } else if (!aborted) {
        const msg = err instanceof Error ? err.message : 'Streaming failed';
        useUiStore.getState().pushToast(msg, 'error');
        set((s) => ({
          threads: s.threads.map((t) => {
            if (t.id !== threadId) return t;
            const prevNode = t.nodes[assistantNodeId];
            if (!prevNode) return t;
            return {
              ...t,
              nodes: {
                ...t.nodes,
                [assistantNodeId]: {
                  ...prevNode,
                  content: bufContent || `[Error: ${msg}]`,
                  reasoningContent: bufReasoning,
                },
              },
            };
          }),
        }));
      }
      flushStreamingToState();
      set({ abortController: null, streaming: emptyStreaming() });
      const finalThread = get().threads.find((t) => t.id === threadId);
      if (finalThread) void storageRef().saveThread(finalThread);
    }
  }

  return {
    threads: [],
    activeThreadId: null,
    draftText: '',
    pendingAttachments: [],
    systemPrompt: DEFAULT_UI_PREFERENCES.systemPrompt,
    sampler: { ...DEFAULT_UI_PREFERENCES.samplerPreset },
    streaming: emptyStreaming(),
    abortController: null,

    async initFromStorage(storageOverride) {
      if (storageOverride) activeStorage = storageOverride;
      const st = storageRef();
      const prefs = st.loadPreferences();
      const threads = await st.listThreads();
      set({
        threads,
        activeThreadId: threads[0]?.id ?? null,
        systemPrompt: prefs.systemPrompt,
        sampler: prefs.samplerPreset,
      });
    },

    createThread(modelId) {
      const selected =
        modelId ?? useTelemetryStore.getState().selectedModelId ?? 'default';
      const now = Date.now();
      const thread: Thread = {
        id: makeId('thread'),
        title: 'New Chat',
        modelId: selected,
        createdAt: now,
        updatedAt: now,
        rootNodeIds: [],
        nodes: {},
        activeLeafId: null,
      };
      set((s) => ({
        threads: [thread, ...s.threads],
        activeThreadId: thread.id,
      }));
      void storageRef().saveThread(thread);
      return thread;
    },

    selectThread(threadId) {
      set({ activeThreadId: threadId });
    },

    async deleteThread(threadId) {
      await storageRef().deleteThread(threadId);
      set((s) => {
        const remaining = s.threads.filter((t) => t.id !== threadId);
        return {
          threads: remaining,
          activeThreadId:
            s.activeThreadId === threadId ? (remaining[0]?.id ?? null) : s.activeThreadId,
        };
      });
    },

    setDraftText(draftText) {
      set({ draftText });
    },

    addPendingAttachment(att) {
      set((s) => ({ pendingAttachments: [...s.pendingAttachments, att] }));
    },

    removePendingAttachment(id) {
      set((s) => ({
        pendingAttachments: s.pendingAttachments.filter((a) => a.id !== id),
      }));
    },

    clearPendingAttachments() {
      set({ pendingAttachments: [] });
    },

    setSystemPrompt(systemPrompt) {
      savePrefsPatch(systemPrompt, get().sampler);
      set({ systemPrompt });
    },

    updateSampler(patch) {
      const next = { ...get().sampler, ...patch };
      savePrefsPatch(get().systemPrompt, next);
      set({ sampler: next });
    },

    appendMessage(threadId, msg) {
      const id = makeId('msg');
      const node: MessageNode = {
        id,
        parentId: msg.parentId,
        childrenIds: [],
        role: msg.role,
        content: msg.content,
        reasoningContent: msg.reasoningContent ?? '',
        toolCalls: msg.toolCalls ?? [],
        logprobs: msg.logprobs,
        attachments: msg.attachments,
        modelId: msg.modelId,
        createdAt: Date.now(),
        rawRequest: msg.rawRequest,
        rawResponse: msg.rawResponse,
        metrics: msg.metrics,
      };

      set((s) => ({
        threads: s.threads.map((t) => {
          if (t.id !== threadId) return t;
          const nextNodes: Record<string, MessageNode> = { ...t.nodes, [id]: node };
          let nextRoots = t.rootNodeIds;
          if (msg.parentId && nextNodes[msg.parentId]) {
            const parent = nextNodes[msg.parentId]!;
            nextNodes[msg.parentId] = {
              ...parent,
              childrenIds: [...parent.childrenIds, id],
            };
          } else if (msg.parentId === null) {
            nextRoots = [...t.rootNodeIds, id];
          }
          const shouldTitle =
            t.title === 'New Chat' && msg.role === 'user' && msg.content.trim().length > 0;
          const nextTitle = shouldTitle
            ? msg.content.trim().slice(0, 44) + (msg.content.trim().length > 44 ? '…' : '')
            : t.title;
          const updated: Thread = {
            ...t,
            title: nextTitle,
            updatedAt: Date.now(),
            rootNodeIds: nextRoots,
            nodes: nextNodes,
            activeLeafId: id,
          };
          void storageRef().saveThread(updated);
          return updated;
        }),
      }));

      return node;
    },

    getSiblingInfo(thread, nodeId) {
      return computeSiblingInfo(thread, nodeId);
    },

    selectSibling(threadId, nodeId, delta) {
      set((s) => ({
        threads: s.threads.map((t) => {
          if (t.id !== threadId) return t;
          const info = computeSiblingInfo(t, nodeId);
          if (info.total <= 1) return t;
          const targetIdx =
            (info.index + delta + info.total * 100) % info.total;
          const targetId = info.siblingIds[targetIdx];
          if (!targetId) return t;
          const newLeaf = resolveDeepestLeaf(t, targetId);
          const updated = { ...t, activeLeafId: newLeaf };
          void storageRef().saveThread(updated);
          return updated;
        }),
      }));
    },

    forkFromTokenAlternative(threadId, nodeId, tokenIndex, altToken) {
      const thread = get().threads.find((t) => t.id === threadId);
      const node = thread?.nodes[nodeId];
      if (!thread || !node) {
        throw new Error(`Message ${nodeId} not found in thread ${threadId}`);
      }
      const lpPrefix = node.logprobs ? node.logprobs.slice(0, Math.max(0, tokenIndex)) : [];
      const prefixText = lpPrefix.map((t) => t.token).join('');
      const seededContent = prefixText + altToken;
      const altCandidate = node.logprobs?.[tokenIndex]?.top_logprobs.find(
        (t) => t.token === altToken
      );
      const seededLogprobs: LogprobToken[] = [
        ...lpPrefix,
        {
          token: altToken,
          logprob: altCandidate?.logprob ?? 0,
          top_logprobs: node.logprobs?.[tokenIndex]?.top_logprobs ?? [],
        },
      ];
      const created = get().appendMessage(threadId, {
        parentId: node.parentId,
        role: 'assistant',
        content: seededContent,
        logprobs: seededLogprobs,
        modelId: node.modelId,
      });
      return {
        prefix: seededContent,
        parentId: node.parentId,
        newNodeId: created.id,
      };
    },

    async forkAndContinueTokenAlternative(
      threadId,
      nodeId,
      tokenIndex,
      altToken,
      transportOverride
    ) {
      const fork = get().forkFromTokenAlternative(threadId, nodeId, tokenIndex, altToken);
      const thread = get().threads.find((t) => t.id === threadId);
      if (!thread) return;
      const path = getThreadActivePath(thread);
      const modelId =
        useTelemetryStore.getState().selectedModelId ?? thread.modelId ?? 'default';
      const wireMessages = buildWireMessages(path, get().systemPrompt);
      await runCompletionOnAssistantNode(
        threadId,
        fork.newNodeId,
        wireMessages,
        modelId,
        fork.prefix,
        transportOverride
      );
    },

    async sendPrompt(content, attachments = [], transportOverride) {
      const trimmed = content.trim();
      if (!trimmed && attachments.length === 0) return;

      const modelId =
        useTelemetryStore.getState().selectedModelId ?? 'default';
      let threadId = get().activeThreadId;
      if (!threadId || !get().threads.some((t) => t.id === threadId)) {
        threadId = get().createThread(modelId).id;
      }
      const currentThread = get().threads.find((t) => t.id === threadId)!;
      const parentId = currentThread.activeLeafId;

      const userNode = get().appendMessage(threadId, {
        parentId,
        role: 'user',
        content: trimmed,
        attachments: attachments.length > 0 ? attachments : undefined,
        modelId,
      });
      set({ draftText: '', pendingAttachments: [] });

      const updatedThread = get().threads.find((t) => t.id === threadId)!;
      const historyNodes = getThreadActivePath(updatedThread);
      const wireMessages = buildWireMessages(historyNodes, get().systemPrompt);

      const assistantNode = get().appendMessage(threadId, {
        parentId: userNode.id,
        role: 'assistant',
        content: '',
        modelId,
      });

      await runCompletionOnAssistantNode(
        threadId,
        assistantNode.id,
        wireMessages,
        modelId,
        '',
        transportOverride
      );
    },

    async regenerateAssistant(threadId, assistantNodeId, transportOverride) {
      const thread = get().threads.find((t) => t.id === threadId);
      const target = thread?.nodes[assistantNodeId];
      if (!thread || !target) return;

      const modelId =
        useTelemetryStore.getState().selectedModelId ?? thread.modelId ?? 'default';

      // Build history up to target.parentId
      const history: MessageNode[] = [];
      let cur = target.parentId;
      while (cur) {
        const n = thread.nodes[cur];
        if (!n) break;
        history.push(n);
        cur = n.parentId;
      }
      history.reverse();

      const newAssistant = get().appendMessage(threadId, {
        parentId: target.parentId,
        role: 'assistant',
        content: '',
        modelId,
      });
      const wireMessages = buildWireMessages(history, get().systemPrompt);
      await runCompletionOnAssistantNode(
        threadId,
        newAssistant.id,
        wireMessages,
        modelId,
        '',
        transportOverride
      );
    },

    stopStreaming() {
      get().abortController?.abort();
    },

    resetForTests(storageOverride) {
      if (storageOverride) activeStorage = storageOverride;
      get().abortController?.abort();
      idCounter = 0;
      set({
        threads: [],
        activeThreadId: null,
        draftText: '',
        pendingAttachments: [],
        systemPrompt: DEFAULT_UI_PREFERENCES.systemPrompt,
        sampler: { ...DEFAULT_UI_PREFERENCES.samplerPreset },
        streaming: emptyStreaming(),
        abortController: null,
      });
    },
  };
});
