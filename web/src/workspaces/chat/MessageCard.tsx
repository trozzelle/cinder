import {
  Brain,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Copy,
  RotateCcw,
  Wrench,
} from 'lucide-react';
import { memo, useState, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Badge } from '../../design-system/Badge';
import { formatMs, formatTokS } from '../../lib/format';
import type { MessageNode } from '../../storage/types';
import { computeSiblingInfo, useChatStore } from '../../stores/chat';
import type { CinderTransport } from '../../transport/types';
import { highlightCodeBlock } from './markdown';

export interface BranchStepperProps {
  threadId: string;
  nodeId: string;
}

export function BranchStepper({ threadId, nodeId }: BranchStepperProps) {
  const thread = useChatStore((s) => s.threads.find((t) => t.id === threadId));
  const selectSibling = useChatStore((s) => s.selectSibling);
  if (!thread) return null;
  const info = computeSiblingInfo(thread, nodeId);
  if (info.total <= 1) return null;

  return (
    <div className="inline-flex items-center gap-0.5 rounded-[6px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1 py-0.5 font-mono text-[10.5px] text-[var(--text-secondary)] tabular-nums">
      <button
        type="button"
        aria-label="Previous branch"
        onClick={() => selectSibling(threadId, nodeId, -1)}
        className="cursor-pointer rounded p-0.5 hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
      >
        <ChevronLeft className="h-3 w-3" />
      </button>
      <span className="px-1">
        {info.index + 1} / {info.total}
      </span>
      <button
        type="button"
        aria-label="Next branch"
        onClick={() => selectSibling(threadId, nodeId, 1)}
        className="cursor-pointer rounded p-0.5 hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
      >
        <ChevronRight className="h-3 w-3" />
      </button>
    </div>
  );
}

function CodeBlock({
  className,
  children,
}: {
  className?: string;
  children?: ReactNode;
}) {
  const [copied, setCopied] = useState(false);
  const rawChildren = String(children ?? '');
  const isInline = !className && !rawChildren.includes('\n');
  const raw = rawChildren.replace(/\n$/, '');
  const langMatch = /language-([^\s]+)/.exec(className ?? '');
  const language = langMatch?.[1];

  if (isInline) {
    return (
      <code className="rounded bg-[var(--bg-subtle)] px-1 py-0.5 font-mono text-[12px] text-[var(--text-primary)]">
        {children}
      </code>
    );
  }

  const highlighted = highlightCodeBlock(raw, language);

  function handleCopy() {
    void navigator.clipboard?.writeText(raw);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="my-2 overflow-hidden rounded-[8px] border border-[var(--code-border)] bg-[var(--code-bg)]">
      <div className="flex items-center justify-between border-b border-[var(--code-border)] px-3 py-1 text-[11px] text-[var(--text-muted)]">
        <span className="font-mono uppercase">{language ?? 'text'}</span>
        <button
          type="button"
          aria-label="Copy code"
          onClick={handleCopy}
          className="inline-flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[11px] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          {copied ? <Check className="h-3 w-3 text-[var(--status-green)]" /> : <Copy className="h-3 w-3" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="overflow-x-auto p-3 text-[12.5px] leading-relaxed">
        <code
          className="hljs font-mono"
          dangerouslySetInnerHTML={{ __html: highlighted }}
        />
      </pre>
    </div>
  );
}

export interface MessageCardProps {
  threadId: string;
  node: MessageNode;
  isStreaming: boolean;
  transport: CinderTransport;
}

export const MessageCard = memo(function MessageCard({
  threadId,
  node,
  isStreaming,
  transport,
}: MessageCardProps) {
  const [thinkOpen, setThinkOpen] = useState(isStreaming);
  const [copiedMsg, setCopiedMsg] = useState(false);
  const regenerateAssistant = useChatStore((s) => s.regenerateAssistant);

  if (node.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] space-y-2 rounded-[12px] border border-[var(--border-hairline)] bg-[var(--bg-sidebar)] px-4 py-2.5 text-[13.5px] text-[var(--text-primary)]">
          {node.attachments && node.attachments.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {node.attachments.map((att) =>
                att.kind === 'image' ? (
                  <img
                    key={att.id}
                    src={att.dataUrl}
                    alt={att.name}
                    className="h-20 w-20 rounded-[6px] border border-[var(--border-hairline)] object-cover"
                  />
                ) : (
                  <Badge key={att.id} tone="neutral">
                    {att.kind.toUpperCase()}: {att.name}
                  </Badge>
                )
              )}
            </div>
          )}
          <div className="whitespace-pre-wrap">{node.content}</div>
          <div className="flex justify-end">
            <BranchStepper threadId={threadId} nodeId={node.id} />
          </div>
        </div>
      </div>
    );
  }

  function handleCopyMessage() {
    void navigator.clipboard?.writeText(node.content);
    setCopiedMsg(true);
    window.setTimeout(() => setCopiedMsg(false), 1500);
  }

  return (
    <article className="space-y-2.5 border-b border-[var(--border-hairline)]/60 pb-5 last:border-b-0">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold text-[var(--accent-primary)]">◆</span>
          <span className="text-[12px] font-semibold text-[var(--text-primary)]">
            {node.modelId ?? 'Assistant'}
          </span>
          {isStreaming && <Badge tone="accent">Streaming</Badge>}
        </div>
        <BranchStepper threadId={threadId} nodeId={node.id} />
      </div>

      {node.reasoningContent && (
        <div className="rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70">
          <button
            type="button"
            onClick={() => setThinkOpen((o) => !o)}
            aria-expanded={thinkOpen}
            className="flex w-full cursor-pointer items-center justify-between px-3 py-1.5 text-[11.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <span className="flex items-center gap-1.5">
              <Brain className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
              <span>Thinking</span>
            </span>
            {thinkOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
          </button>
          {thinkOpen && (
            <div className="border-t border-[var(--border-hairline)] px-3 py-2 font-mono text-[11.5px] leading-relaxed whitespace-pre-wrap text-[var(--text-secondary)]">
              {node.reasoningContent}
            </div>
          )}
        </div>
      )}

      {node.toolCalls.length > 0 && (
        <div className="space-y-1.5">
          {node.toolCalls.map((tc) => (
            <div
              key={tc.id}
              className="rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5 text-[12px]"
            >
              <div className="flex items-center gap-1.5 font-mono font-semibold text-[var(--text-primary)]">
                <Wrench className="h-3.5 w-3.5 text-[var(--status-blue)]" />
                <span>{tc.function.name || 'tool_call'}</span>
              </div>
              <pre className="mt-1 overflow-x-auto font-mono text-[11px] text-[var(--text-secondary)]">
                {tc.function.arguments}
              </pre>
            </div>
          ))}
        </div>
      )}

      <div className="prose-sm max-w-none space-y-2 text-[13.5px] leading-relaxed text-[var(--text-primary)]">
        {node.content ? (
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              pre: ({ children }) => <>{children}</>,
              code: ({ className, children }) => (
                <CodeBlock className={className}>{children}</CodeBlock>
              ),
              p: ({ children }) => <p className="my-1.5 leading-relaxed">{children}</p>,
              ul: ({ children }) => <ul className="my-1.5 list-disc pl-5">{children}</ul>,
              ol: ({ children }) => <ol className="my-1.5 list-decimal pl-5">{children}</ol>,
              a: ({ href, children }) => (
                <a
                  href={href}
                  target="_blank"
                  rel="noreferrer"
                  className="text-[var(--accent-primary)] underline"
                >
                  {children}
                </a>
              ),
            }}
          >
            {node.content}
          </ReactMarkdown>
        ) : isStreaming ? (
          <span className="inline-block h-4 w-1.5 animate-pulse bg-[var(--accent-primary)] align-middle" />
        ) : null}
      </div>

      {!isStreaming && (
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-[var(--text-muted)]">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={handleCopyMessage}
              className="inline-flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            >
              {copiedMsg ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
              <span>{copiedMsg ? 'Copied' : 'Copy'}</span>
            </button>
            <button
              type="button"
              onClick={() => void regenerateAssistant(threadId, node.id, transport)}
              className="inline-flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            >
              <RotateCcw className="h-3 w-3" />
              <span>Regenerate</span>
            </button>
          </div>
          {node.metrics && (
            <span className="font-mono tabular-nums">
              {node.metrics.ttftMs != null ? `TTFT ${formatMs(node.metrics.ttftMs)} · ` : ''}
              {node.metrics.tokPerSec != null ? `${formatTokS(node.metrics.tokPerSec)} tok/s` : ''}
            </span>
          )}
        </div>
      )}
    </article>
  );
});
