import { useEffect, useRef } from 'react';
import { getThreadActivePath, useChatStore } from '../../stores/chat';
import { useUiStore } from '../../stores/ui';
import type { CinderTransport } from '../../transport/types';
import { LogprobsView } from './LogprobsView';
import { MessageCard } from './MessageCard';
import { RawView } from './RawView';

export interface MessageStreamProps {
  transport: CinderTransport;
}

export function MessageStream({ transport }: MessageStreamProps) {
  const threads = useChatStore((s) => s.threads);
  const activeThreadId = useChatStore((s) => s.activeThreadId);
  const streamingActive = useChatStore((s) => s.streaming.active);
  const streamingNodeId = useChatStore((s) => s.streaming.nodeId);
  const chatViewMode = useUiStore((s) => s.chatViewMode);

  const activeThread = threads.find((t) => t.id === activeThreadId) ?? null;
  const pathNodes = getThreadActivePath(activeThread);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView?.({ block: 'end' });
  }, [pathNodes.length, streamingActive]);

  if (!activeThread || pathNodes.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center px-6 py-12">
        <div className="max-w-md space-y-2 text-center">
          <div className="text-[20px] font-semibold tracking-tight text-[var(--text-primary)]">
            <span className="text-[var(--accent-primary)]">◆</span> Cinder Workbench
          </div>
          <p className="text-[13px] text-[var(--text-secondary)]">
            Local heterogeneous inference across Apple Silicon Metal and external GPUs.
            Send a prompt below, inspect token logprobs, or branch any turn.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6">
      <div className="mx-auto max-w-3xl space-y-5">
        {pathNodes.map((node) => {
          const isNodeStreaming = streamingActive && streamingNodeId === node.id;
          if (chatViewMode === 'logprobs') {
            return (
              <LogprobsView
                key={node.id}
                threadId={activeThread.id}
                node={node}
                transport={transport}
              />
            );
          }
          if (chatViewMode === 'raw') {
            return <RawView key={node.id} threadId={activeThread.id} node={node} />;
          }
          return (
            <MessageCard
              key={node.id}
              threadId={activeThread.id}
              node={node}
              isStreaming={isNodeStreaming}
              transport={transport}
            />
          );
        })}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
