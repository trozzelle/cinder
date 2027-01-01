import * as Popover from '@radix-ui/react-popover';
import { GitFork } from 'lucide-react';
import { useState } from 'react';
import type { MessageNode } from '../../storage/types';
import { useChatStore } from '../../stores/chat';
import type { CinderTransport } from '../../transport/types';
import { BranchStepper } from './MessageCard';

function probTintClass(logprob: number): string {
  const p = Math.exp(logprob);
  if (p >= 0.75) {
    return 'bg-[var(--status-green-bg)] text-[var(--text-primary)] hover:ring-1 hover:ring-[var(--status-green)]';
  }
  if (p >= 0.35) {
    return 'bg-[var(--status-amber-bg)] text-[var(--text-primary)] hover:ring-1 hover:ring-[var(--status-amber)]';
  }
  return 'bg-[var(--status-red-bg)] text-[var(--text-primary)] hover:ring-1 hover:ring-[var(--status-red)]';
}

export interface LogprobsViewProps {
  threadId: string;
  node: MessageNode;
  transport: CinderTransport;
}

export function LogprobsView({ threadId, node, transport }: LogprobsViewProps) {
  const forkAndContinueTokenAlternative = useChatStore(
    (s) => s.forkAndContinueTokenAlternative
  );
  const [openIndex, setOpenIndex] = useState<number | null>(null);

  if (node.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-[12px] border border-[var(--border-hairline)] bg-[var(--bg-sidebar)] px-4 py-2.5 text-[13px] text-[var(--text-primary)]">
          {node.content}
        </div>
      </div>
    );
  }

  const tokens = node.logprobs ?? [];

  return (
    <article className="space-y-2.5 border-b border-[var(--border-hairline)]/60 pb-5 last:border-b-0">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-[12px]">
          <span className="font-semibold text-[var(--accent-primary)]">◆</span>
          <span className="font-semibold text-[var(--text-primary)]">
            {node.modelId ?? 'Assistant'}
          </span>
          <span className="text-[11px] text-[var(--text-muted)]">
            Click any token to inspect top-5 alternatives & fork
          </span>
        </div>
        <BranchStepper threadId={threadId} nodeId={node.id} />
      </div>

      {tokens.length === 0 ? (
        <div className="rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 text-[12px] text-[var(--text-muted)]">
          No token logprobs captured on this turn. Enable Logprobs in Inspector and send a prompt.
        </div>
      ) : (
        <div className="flex flex-wrap items-baseline gap-0.5 rounded-[10px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 font-mono text-[13px] leading-relaxed">
          {tokens.map((tok, idx) => {
            const prob = Math.exp(tok.logprob) * 100;
            const visibleLabel = tok.token.trim() ? tok.token : '·';
            const alts =
              tok.top_logprobs.length > 0
                ? tok.top_logprobs
                : [{ token: tok.token, logprob: tok.logprob }];

            return (
              <Popover.Root
                key={`${node.id}-tok-${idx}`}
                open={openIndex === idx}
                onOpenChange={(open) => setOpenIndex(open ? idx : null)}
              >
                <Popover.Trigger asChild>
                  <button
                    type="button"
                    aria-label={tok.token.trim() ? tok.token.trim() : `space-${idx}`}
                    title={`${prob.toFixed(1)}% (logprob ${tok.logprob.toFixed(2)})`}
                    className={`cursor-pointer rounded-[4px] px-1 py-0.5 transition-shadow ${probTintClass(tok.logprob)}`}
                  >
                    {visibleLabel}
                  </button>
                </Popover.Trigger>
                <Popover.Portal>
                  <Popover.Content
                    align="start"
                    sideOffset={6}
                    className="z-50 w-64 rounded-[10px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-2 shadow-[var(--shadow-popover)]"
                  >
                    <div className="mb-1.5 flex items-center justify-between px-1 text-[10.5px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
                      <span>Top Alternatives</span>
                      <span className="inline-flex items-center gap-1">
                        <GitFork className="h-3 w-3" />
                        Fork
                      </span>
                    </div>
                    <div className="space-y-1">
                      {alts.slice(0, 5).map((alt, aIdx) => {
                        const altProb = Math.exp(alt.logprob) * 100;
                        const isChosen = alt.token === tok.token;
                        return (
                          <button
                            key={`${alt.token}-${aIdx}`}
                            type="button"
                            onClick={() => {
                              setOpenIndex(null);
                              void forkAndContinueTokenAlternative(
                                threadId,
                                node.id,
                                idx,
                                alt.token,
                                transport
                              );
                            }}
                            className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-[6px] px-2 py-1 text-left font-mono text-[12px] transition-colors ${
                              isChosen
                                ? 'bg-[var(--accent-soft)] text-[var(--text-primary)]'
                                : 'hover:bg-[var(--bg-hover)] text-[var(--text-primary)]'
                            }`}
                          >
                            <span className="truncate">
                              {alt.token === '' ? '""' : JSON.stringify(alt.token).slice(1, -1)}
                            </span>
                            <span className="shrink-0 text-[11px] text-[var(--text-secondary)] tabular-nums">
                              {altProb.toFixed(1)}% ({alt.logprob.toFixed(2)})
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </Popover.Content>
                </Popover.Portal>
              </Popover.Root>
            );
          })}
        </div>
      )}
    </article>
  );
}
