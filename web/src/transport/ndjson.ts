import type { PullProgressEvent } from './types';

export interface NdjsonParserHandlers {
  onEvent: (event: PullProgressEvent) => void;
  onError: (err: Error) => void;
}

export interface NdjsonParser {
  feedBytes(chunk: Uint8Array): void;
  end(): void;
}

export function createNdjsonParser(handlers: NdjsonParserHandlers): NdjsonParser {
  const decoder = new TextDecoder('utf-8', { fatal: false });
  let buffer = '';

  function processText(text: string): void {
    buffer += text;
    let nlIdx = buffer.indexOf('\n');
    while (nlIdx >= 0) {
      const line = buffer.slice(0, nlIdx).trim();
      buffer = buffer.slice(nlIdx + 1);
      if (line.length > 0) {
        try {
          const parsed = JSON.parse(line) as PullProgressEvent;
          handlers.onEvent(parsed);
        } catch (err) {
          handlers.onError(err instanceof Error ? err : new Error('Invalid NDJSON line'));
        }
      }
      nlIdx = buffer.indexOf('\n');
    }
  }

  return {
    feedBytes(chunk: Uint8Array) {
      const text = decoder.decode(chunk, { stream: true });
      if (text.length > 0) processText(text);
    },
    end() {
      const tail = decoder.decode();
      if (tail.length > 0) processText(tail);
      const rem = buffer.trim();
      buffer = '';
      if (rem.length > 0) {
        try {
          handlers.onEvent(JSON.parse(rem) as PullProgressEvent);
        } catch (err) {
          handlers.onError(err instanceof Error ? err : new Error('Invalid trailing NDJSON line'));
        }
      }
    },
  };
}
