import {
  Activity,
  AudioLines,
  Boxes,
  Compass,
  MessageSquare,
  Plus,
  Trash2,
} from 'lucide-react';
import { useState } from 'react';
import { Badge, type BadgeTone } from '../design-system/Badge';
import { Button } from '../design-system/Button';
import { formatGiB } from '../lib/format';
import { useChatStore } from '../stores/chat';
import { useTelemetryStore } from '../stores/telemetry';
import { useUiStore } from '../stores/ui';
import type { CinderTransport } from '../transport/types';
import { WORKSPACE_REGISTRY, type WorkspaceId } from '../workspaces/registry';

export interface LeftSidebarProps {
  transport: CinderTransport;
}

function workspaceIcon(id: string) {
  switch (id) {
    case 'chat':
      return <MessageSquare className="h-3.5 w-3.5" />;
    case 'monitor':
      return <Activity className="h-3.5 w-3.5" />;
    case 'models':
      return <Boxes className="h-3.5 w-3.5" />;
    case 'scope':
      return <Compass className="h-3.5 w-3.5" />;
    default:
      return <AudioLines className="h-3.5 w-3.5" />;
  }
}

function slotTone(state: string): BadgeTone {
  if (state === 'ready' || state === 'idle' || state === 'active') return 'green';
  if (state === 'loading' || state === 'starting') return 'amber';
  return 'neutral';
}

export function LeftSidebar({ transport }: LeftSidebarProps) {
  const sidebarCollapsed = useUiStore((s) => s.sidebarCollapsed);
  const activeWorkspace = useUiStore((s) => s.activeWorkspace);
  const setActiveWorkspace = useUiStore((s) => s.setActiveWorkspace);
  const pushToast = useUiStore((s) => s.pushToast);

  const threads = useChatStore((s) => s.threads);
  const activeThreadId = useChatStore((s) => s.activeThreadId);
  const createThread = useChatStore((s) => s.createThread);
  const selectThread = useChatStore((s) => s.selectThread);
  const deleteThread = useChatStore((s) => s.deleteThread);

  const routerModels = useTelemetryStore((s) => s.routerStatus?.models ?? null);
  const childStatus = useTelemetryStore((s) => s.childStatus);
  const selectedModelId = useTelemetryStore((s) => s.selectedModelId);
  const setSelectedModelId = useTelemetryStore((s) => s.setSelectedModelId);
  const pollOnce = useTelemetryStore((s) => s.pollOnce);

  const [releasing, setReleasing] = useState(false);

  if (sidebarCollapsed) {
    return null;
  }

  const residentPool =
    routerModels && routerModels.length > 0
      ? routerModels.filter((m) => m.state === 'ready' || m.state === 'loading')
      : childStatus
        ? [
            {
              id: childStatus.model_id,
              state: childStatus.status.phase,
              pinned: false,
              metal_reserved_bytes: 0,
              hip_reserved_bytes: 0,
            },
          ]
        : [];

  async function handleReleaseIdle() {
    setReleasing(true);
    try {
      const res = await transport.releaseMemory('all', false);
      pushToast(res.summary, 'success');
      await pollOnce(transport);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Memory release failed', 'error');
    } finally {
      setReleasing(false);
    }
  }

  return (
    <aside
      data-testid="left-sidebar"
      className="flex w-[204px] shrink-0 flex-col border-r border-[var(--border-hairline)] bg-[var(--bg-sidebar)] select-none"
    >
      {/* Workspace Nav */}
      <nav aria-label="Workspaces" className="space-y-0.5 p-2">
        {WORKSPACE_REGISTRY.map((ws) => {
          const active = activeWorkspace === ws.id;
          if (ws.comingSoon) {
            return (
              <div
                key={ws.id}
                aria-disabled="true"
                className="flex items-center justify-between rounded-[7px] px-2.5 py-1.5 text-[12.5px] text-[var(--text-muted)] opacity-60"
              >
                <span className="flex items-center gap-2">
                  {workspaceIcon(ws.id)}
                  <span>{ws.label}</span>
                </span>
                {ws.waveLabel && (
                  <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[9.5px] font-medium">
                    {ws.waveLabel}
                  </span>
                )}
              </div>
            );
          }
          return (
            <button
              key={ws.id}
              type="button"
              onClick={() => setActiveWorkspace(ws.id as WorkspaceId)}
              aria-current={active ? 'page' : undefined}
              className={`flex w-full cursor-pointer items-center justify-between rounded-[7px] px-2.5 py-1.5 text-[12.5px] font-medium transition-colors ${
                active
                  ? 'bg-[var(--bg-active)] text-[var(--text-primary)]'
                  : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]'
              }`}
            >
              <span className="flex items-center gap-2">
                {workspaceIcon(ws.id)}
                <span>{ws.label}</span>
              </span>
              {ws.shortcut && (
                <span className="font-mono text-[10px] text-[var(--text-muted)]">
                  {ws.shortcut}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Threads List */}
      <div className="flex min-h-0 flex-1 flex-col border-t border-[var(--border-hairline)]">
        <div className="flex items-center justify-between px-3 py-2">
          <span className="text-[10.5px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
            Threads
          </span>
          <Button
            variant="ghost"
            size="xs"
            onClick={() => {
              createThread();
              setActiveWorkspace('chat');
            }}
            aria-label="New thread"
          >
            <Plus className="h-3 w-3" />
            <span>New</span>
          </Button>
        </div>

        <div className="flex-1 space-y-0.5 overflow-y-auto px-2 pb-2">
          {threads.length === 0 ? (
            <div className="px-2 py-2 text-[11.5px] text-[var(--text-muted)]">
              No conversations yet
            </div>
          ) : (
            threads.map((thread) => {
              const active = thread.id === activeThreadId;
              return (
                <div
                  key={thread.id}
                  className={`group flex items-center justify-between gap-1 rounded-[7px] px-2 py-1.5 text-[12px] transition-colors ${
                    active
                      ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-2xs'
                      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      selectThread(thread.id);
                      setActiveWorkspace('chat');
                    }}
                    className="min-w-0 flex-1 cursor-pointer truncate text-left"
                    title={thread.title}
                  >
                    {thread.title}
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${thread.title}`}
                    onClick={() => void deleteThread(thread.id)}
                    className="cursor-pointer rounded p-0.5 text-[var(--text-muted)] opacity-0 transition-opacity group-hover:opacity-100 hover:text-[var(--status-red)]"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Pinned Bottom Loaded Pool Widget */}
      <div className="border-t border-[var(--border-hairline)] p-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-[10.5px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
            Loaded Pool
          </span>
          <Button
            variant="ghost"
            size="xs"
            disabled={releasing}
            onClick={() => void handleReleaseIdle()}
          >
            {releasing ? '…' : 'Release'}
          </Button>
        </div>

        <div className="max-h-32 space-y-1 overflow-y-auto">
          {residentPool.length === 0 ? (
            <div className="rounded-[7px] bg-[var(--bg-subtle)] px-2 py-1.5 text-[11px] text-[var(--text-muted)]">
              No resident models
            </div>
          ) : (
            residentPool.map((m) => {
              const isSelected = m.id === selectedModelId;
              const memTotal = (m.metal_reserved_bytes ?? 0) + (m.hip_reserved_bytes ?? 0);
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedModelId(m.id, transport)}
                  className={`flex w-full cursor-pointer items-center justify-between gap-1.5 rounded-[7px] border px-2 py-1 text-left transition-colors ${
                    isSelected
                      ? 'border-[var(--accent-primary)]/40 bg-[var(--bg-surface)]'
                      : 'border-transparent bg-[var(--bg-subtle)]/70 hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="truncate text-[11.5px] font-medium text-[var(--text-primary)]">
                      {m.id}
                    </div>
                    <div className="font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
                      {memTotal > 0 ? formatGiB(memTotal) : m.state}
                      {m.pinned ? ' · pin' : ''}
                    </div>
                  </div>
                  <Badge tone={slotTone(m.state)}>{m.state}</Badge>
                </button>
              );
            })
          )}
        </div>
      </div>
    </aside>
  );
}
