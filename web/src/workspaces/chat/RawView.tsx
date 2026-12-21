import { Badge } from '../../design-system/Badge';
import { Button } from '../../design-system/Button';
import { formatMs, formatTokS } from '../../lib/format';
import type { MessageNode } from '../../storage/types';
import { useUiStore } from '../../stores/ui';
import { BranchStepper } from './MessageCard';

export interface RawViewProps {
  threadId: string;
  node: MessageNode;
}

export function RawView({ threadId, node }: RawViewProps) {
  const openLogsForRequest = useUiStore((s) => s.openLogsForRequest);

  if (node.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-[12px] border border-[var(--border-hairline)] bg-[var(--bg-sidebar)] px-4 py-2 font-mono text-[12px] text-[var(--text-secondary)]">
          user: {node.content}
        </div>
      </div>
    );
  }

  return (
    <article className="space-y-3 rounded-[10px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="neutral">TTFT {formatMs(node.metrics?.ttftMs)}</Badge>
          <Badge tone="neutral">Total {formatMs(node.metrics?.totalMs)}</Badge>
          <Badge tone="accent">{formatTokS(node.metrics?.tokPerSec)} tok/s</Badge>
          {node.metrics?.promptTokens != null && (
            <Badge tone="neutral">Prompt {node.metrics.promptTokens}</Badge>
          )}
          {node.metrics?.completionTokens != null && (
            <Badge tone="neutral">Completion {node.metrics.completionTokens}</Badge>
          )}
          {node.requestId && (
            <div className="inline-flex items-center gap-1.5">
              <Badge tone="blue" className="font-mono">
                X-Request-Id: {node.requestId}
              </Badge>
              <Button
                variant="secondary"
                size="xs"
                onClick={() => openLogsForRequest(node.requestId!)}
              >
                View in Logs
              </Button>
            </div>
          )}
        </div>
        <BranchStepper threadId={threadId} nodeId={node.id} />
      </div>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div>
          <div className="mb-1 text-[11px] font-semibold text-[var(--text-muted)] uppercase">
            Request Payload
          </div>
          <pre className="max-h-64 overflow-auto rounded-[8px] border border-[var(--code-border)] bg-[var(--code-bg)] p-2.5 font-mono text-[11px] text-[var(--text-secondary)]">
            {JSON.stringify(node.rawRequest ?? { role: node.role, content: node.content }, null, 2)}
          </pre>
        </div>
        <div>
          <div className="mb-1 text-[11px] font-semibold text-[var(--text-muted)] uppercase">
            Response Envelope
          </div>
          <pre className="max-h-64 overflow-auto rounded-[8px] border border-[var(--code-border)] bg-[var(--code-bg)] p-2.5 font-mono text-[11px] text-[var(--text-secondary)]">
            {JSON.stringify(
              node.rawResponse ?? {
                content: node.content,
                reasoning_content: node.reasoningContent,
                tool_calls: node.toolCalls,
              },
              null,
              2
            )}
          </pre>
        </div>
      </div>
    </article>
  );
}
