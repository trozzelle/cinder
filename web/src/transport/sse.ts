import type { ChatUsage, LogprobToken, SseDelta, ToolCallDelta, TopLogprobEntry } from './types';

export interface SseParserHandlers {
  onDelta: (delta: SseDelta) => void;
  onDone: () => void;
  onError: (err: Error) => void;
  onRawEvent?: (raw: unknown) => void;
}

export interface SseParserOptions {
  initialInThink?: boolean;
}

const OPEN_TAG = '<think>';
const CLOSE_TAG = '</think>';

function trailingPrefixLength(text: string, tag: string): number {
  const maxCheck = Math.min(text.length, tag.length - 1);
  for (let len = maxCheck; len > 0; len--) {
    if (text.endsWith(tag.slice(0, len))) {
      return len;
    }
  }
  return 0;
}

interface RawSseChunk {
  choices?: Array<{
    delta?: {
      content?: string | null;
      reasoning_content?: string | null;
      tool_calls?: Array<{
        index?: number;
        id?: string;
        type?: string;
        function?: { name?: string; arguments?: string };
      }>;
    };
    text?: string | null;
    logprobs?: {
      content?: LogprobToken[] | null;
      tokens?: string[];
      token_logprobs?: Array<number | null>;
      top_logprobs?: Array<Record<string, number> | null>;
    } | null;
    finish_reason?: string | null;
  }>;
  usage?: ChatUsage;
  error?: { message?: string };
}

export interface SseParser {
  feedBytes(chunk: Uint8Array): void;
  feedText(text: string): void;
  end(): void;
}

export function createSseParser(
  handlers: SseParserHandlers,
  options?: SseParserOptions
): SseParser {
  const decoder = new TextDecoder('utf-8', { fatal: false });
  let lineBuffer = '';
  let dataLines: string[] = [];
  let doneEmitted = false;
  let inThink = Boolean(options?.initialInThink);
  let thinkPending = '';

  function splitThinkText(chunk: string): { content: string; reasoning: string } {
    let input = thinkPending + chunk;
    thinkPending = '';
    let content = '';
    let reasoning = '';

    while (input.length > 0) {
      if (!inThink) {
        const idx = input.indexOf(OPEN_TAG);
        if (idx >= 0) {
          content += input.slice(0, idx);
          input = input.slice(idx + OPEN_TAG.length);
          inThink = true;
        } else {
          const keep = trailingPrefixLength(input, OPEN_TAG);
          content += input.slice(0, input.length - keep);
          thinkPending = input.slice(input.length - keep);
          input = '';
        }
      } else {
        const idx = input.indexOf(CLOSE_TAG);
        if (idx >= 0) {
          reasoning += input.slice(0, idx);
          input = input.slice(idx + CLOSE_TAG.length);
          inThink = false;
        } else {
          const keep = trailingPrefixLength(input, CLOSE_TAG);
          reasoning += input.slice(0, input.length - keep);
          thinkPending = input.slice(input.length - keep);
          input = '';
        }
      }
    }
    return { content, reasoning };
  }

  function flushThinkPending(): void {
    if (!thinkPending) return;
    const rem = thinkPending;
    thinkPending = '';
    if (inThink) {
      handlers.onDelta({ reasoningContent: rem });
    } else {
      handlers.onDelta({ content: rem });
    }
  }

  function flushEvent(): void {
    if (dataLines.length === 0) return;
    const payload = dataLines.join('\n').trim();
    dataLines = [];
    if (!payload) return;

    if (payload === '[DONE]') {
      flushThinkPending();
      if (!doneEmitted) {
        doneEmitted = true;
        handlers.onDone();
      }
      return;
    }

    let parsed: RawSseChunk;
    try {
      parsed = JSON.parse(payload) as RawSseChunk;
    } catch (err) {
      handlers.onError(err instanceof Error ? err : new Error('Invalid SSE JSON payload'));
      return;
    }

    handlers.onRawEvent?.(parsed);

    if (parsed.error?.message) {
      handlers.onError(new Error(parsed.error.message));
      return;
    }

    const choice = parsed.choices?.[0];
    const out: SseDelta = {};
    let hasFields = false;

    if (choice?.delta) {
      if (typeof choice.delta.reasoning_content === 'string' && choice.delta.reasoning_content.length > 0) {
        out.reasoningContent = (out.reasoningContent ?? '') + choice.delta.reasoning_content;
        hasFields = true;
      }
      if (typeof choice.delta.content === 'string' && choice.delta.content.length > 0) {
        const split = splitThinkText(choice.delta.content);
        if (split.reasoning.length > 0) {
          out.reasoningContent = (out.reasoningContent ?? '') + split.reasoning;
          hasFields = true;
        }
        if (split.content.length > 0) {
          out.content = (out.content ?? '') + split.content;
          hasFields = true;
        }
      }
      if (Array.isArray(choice.delta.tool_calls) && choice.delta.tool_calls.length > 0) {
        const mapped: ToolCallDelta[] = choice.delta.tool_calls.map((tc) => ({
          index: tc.index ?? 0,
          id: tc.id,
          type: tc.type,
          name: tc.function?.name,
          argumentsChunk: tc.function?.arguments,
        }));
        out.toolCalls = mapped;
        hasFields = true;
      }
    } else if (typeof choice?.text === 'string' && choice.text.length > 0) {
      const split = splitThinkText(choice.text);
      if (split.reasoning.length > 0) {
        out.reasoningContent = (out.reasoningContent ?? '') + split.reasoning;
        hasFields = true;
      }
      if (split.content.length > 0) {
        out.content = (out.content ?? '') + split.content;
        hasFields = true;
      }
    }

    if (Array.isArray(choice?.logprobs?.content) && choice.logprobs.content.length > 0) {
      out.logprobs = choice.logprobs.content;
      hasFields = true;
    } else if (Array.isArray(choice?.logprobs?.tokens) && choice.logprobs.tokens.length > 0) {
      const tokens = choice.logprobs.tokens;
      const tokenLps = choice.logprobs.token_logprobs ?? [];
      const topLps = choice.logprobs.top_logprobs ?? [];
      const converted: LogprobToken[] = tokens.map((tok, i) => {
        const lp = typeof tokenLps[i] === 'number' ? tokenLps[i]! : 0;
        const rawTop = topLps[i];
        const topEntries: TopLogprobEntry[] =
          rawTop && typeof rawTop === 'object'
            ? Object.entries(rawTop)
                .map(([token, logprob]) => ({
                  token,
                  logprob: typeof logprob === 'number' ? logprob : 0,
                }))
                .sort((a, b) => b.logprob - a.logprob)
            : [{ token: tok, logprob: lp }];
        return {
          token: tok,
          logprob: lp,
          top_logprobs: topEntries,
        };
      });
      if (converted.length > 0) {
        out.logprobs = converted;
        hasFields = true;
      }
    }

    if (choice && 'finish_reason' in choice && choice.finish_reason != null) {
      if (thinkPending) {
        if (inThink) {
          out.reasoningContent = (out.reasoningContent ?? '') + thinkPending;
        } else {
          out.content = (out.content ?? '') + thinkPending;
        }
        thinkPending = '';
      }
      out.finishReason = choice.finish_reason;
      hasFields = true;
    }

    if (parsed.usage) {
      out.usage = parsed.usage;
      hasFields = true;
    }

    if (hasFields) {
      handlers.onDelta(out);
    }
  }

  function processLines(text: string): void {
    lineBuffer += text;
    let nlIdx = lineBuffer.indexOf('\n');
    while (nlIdx >= 0) {
      let line = lineBuffer.slice(0, nlIdx);
      lineBuffer = lineBuffer.slice(nlIdx + 1);
      if (line.endsWith('\r')) line = line.slice(0, -1);

      if (line === '') {
        flushEvent();
      } else if (line.startsWith('data:')) {
        const val = line.slice(5);
        dataLines.push(val.startsWith(' ') ? val.slice(1) : val);
      }
      nlIdx = lineBuffer.indexOf('\n');
    }
  }

  return {
    feedBytes(chunk: Uint8Array) {
      const decoded = decoder.decode(chunk, { stream: true });
      if (decoded.length > 0) processLines(decoded);
    },
    feedText(text: string) {
      if (text.length > 0) processLines(text);
    },
    end() {
      const tail = decoder.decode();
      if (tail.length > 0) processLines(tail);
      if (lineBuffer.length > 0) {
        processLines('\n');
      }
      flushEvent();
      flushThinkPending();
      if (!doneEmitted) {
        doneEmitted = true;
        handlers.onDone();
      }
    },
  };
}
