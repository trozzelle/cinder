import { describe, expect, it, vi } from 'vitest';
import { createNdjsonParser } from '../src/transport/ndjson';
import { parsePrometheusMetrics, RateTracker } from '../src/transport/prometheus';
import { createSseParser } from '../src/transport/sse';
import { HttpCinderTransport } from '../src/transport/http';
import { AuthRequiredError, ModelBusyError, type SseDelta } from '../src/transport/types';

describe('createSseParser', () => {
  it('handles split UTF-8 bytes, split data lines, reasoning_content, <think> fallback, tool calls, logprobs, and [DONE]', () => {
    const deltas: SseDelta[] = [];
    let doneCount = 0;
    const errors: Error[] = [];

    const parser = createSseParser({
      onDelta: (d) => deltas.push(d),
      onDone: () => {
        doneCount += 1;
      },
      onError: (e) => errors.push(e),
    });

    const encoder = new TextEncoder();
    const payload = [
      'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"<thi"}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"nk>hidden thought</think>Hello 🚀"}}]}\n\n',
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n',
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.ts\\"}"}}]}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"!"},"logprobs":{"content":[{"token":"!","logprob":-0.05,"top_logprobs":[{"token":"!","logprob":-0.05},{"token":".","logprob":-3.1}]}]},"finish_reason":"stop"}]}\n\n',
      'data: [DONE]\n\n',
    ].join('');

    const bytes = encoder.encode(payload);
    // Find the 4-byte emoji 🚀 inside the byte stream and split right across it,
    // plus split mid-JSON line to stress incremental buffering.
    const rocketBytes = encoder.encode('🚀');
    const rocketIdx = bytes.findIndex((_, i) =>
      rocketBytes.every((b, j) => bytes[i + j] === b)
    );
    expect(rocketIdx).toBeGreaterThan(0);

    parser.feedBytes(bytes.slice(0, 25));
    parser.feedBytes(bytes.slice(25, rocketIdx + 2));
    parser.feedBytes(bytes.slice(rocketIdx + 2, rocketIdx + 12));
    parser.feedBytes(bytes.slice(rocketIdx + 12));
    parser.end();

    expect(errors).toEqual([]);
    expect(doneCount).toBe(1);

    const reasoning = deltas.map((d) => d.reasoningContent ?? '').join('');
    const content = deltas.map((d) => d.content ?? '').join('');
    expect(reasoning).toBe('step 1hidden thought');
    expect(content).toBe('Hello 🚀!');

    const toolArgs = deltas
      .flatMap((d) => d.toolCalls ?? [])
      .map((tc) => tc.argumentsChunk ?? '')
      .join('');
    expect(toolArgs).toBe('{"path":"a.ts"}');

    const lp = deltas.flatMap((d) => d.logprobs ?? []);
    expect(lp).toHaveLength(1);
    expect(lp[0]?.token).toBe('!');
    expect(lp[0]?.top_logprobs).toHaveLength(2);
  });

  it('parses legacy /v1/completions chunks with initialInThink and top_logprobs dict, and flushes thinkPending in-order on finish_reason', () => {
    const deltas: SseDelta[] = [];
    const errors: Error[] = [];
    const parser = createSseParser(
      {
        onDelta: (d) => deltas.push(d),
        onDone: () => {},
        onError: (e) => errors.push(e),
      },
      { initialInThink: true }
    );

    parser.feedText(
      [
        'data: {"choices":[{"text":" more thinking</think>Answer<","logprobs":{"tokens":["Answer"],"token_logprobs":[-0.1],"top_logprobs":[{"Answer":-0.1,"Reply":-1.2}]},"finish_reason":null}]}\n\n',
        'data: {"choices":[{"text":"","finish_reason":"stop"}]}\n\n',
        'data: [DONE]\n\n',
      ].join('')
    );
    parser.end();

    expect(errors).toEqual([]);
    expect(deltas[0]?.reasoningContent).toBe(' more thinking');
    expect(deltas[0]?.content).toBe('Answer');
    expect(deltas[0]?.logprobs?.[0]?.top_logprobs[0]).toEqual({ token: 'Answer', logprob: -0.1 });
    expect(deltas[0]?.logprobs?.[0]?.top_logprobs[1]).toEqual({ token: 'Reply', logprob: -1.2 });
    // thinkPending "<" must be flushed inside the finish_reason delta in-order, not before it
    expect(deltas[1]).toEqual({ content: '<', finishReason: 'stop' });
    expect(deltas).toHaveLength(2);

    // Also verify inThink=true flushes thinkPending into reasoningContent on finish_reason
    const thinkDeltas: SseDelta[] = [];
    const thinkParser = createSseParser(
      {
        onDelta: (d) => thinkDeltas.push(d),
        onDone: () => {},
        onError: () => {},
      },
      { initialInThink: true }
    );
    thinkParser.feedText('data: {"choices":[{"delta":{"content":"partial</"},"finish_reason":"length"}]}\n\n');
    thinkParser.end();
    expect(thinkDeltas[0]).toEqual({ reasoningContent: 'partial</', finishReason: 'length' });
  });
});

describe('createNdjsonParser', () => {
  it('parses partial and multi-object NDJSON chunks for /api/pull', () => {
    const events: Array<{ status: string; completed?: number; total?: number }> = [];
    const errors: Error[] = [];
    const parser = createNdjsonParser({
      onEvent: (ev) => events.push(ev),
      onError: (e) => errors.push(e),
    });

    const enc = new TextEncoder();
    parser.feedBytes(enc.encode('{"status":"pulling manifest"}\n{"status":"downloading","comp'));
    parser.feedBytes(enc.encode('leted":512,"total":1024}\n{"status":"success"}\n'));
    parser.end();

    expect(errors).toEqual([]);
    expect(events).toEqual([
      { status: 'pulling manifest' },
      { status: 'downloading', completed: 512, total: 1024 },
      { status: 'success' },
    ]);
  });
});

describe('parsePrometheusMetrics & RateTracker', () => {
  it('parses exposition counters and computes reset-safe rates', () => {
    const prom1 = parsePrometheusMetrics(`
# HELP cinder_serve_requests_total Total requests
cinder_serve_requests_total 10
cinder_serve_prompt_tokens_total 100
cinder_serve_output_tokens_total 20
cinder_serve_spec_drafted_total 10
cinder_serve_spec_accepted_total 8
cinder_router_reserved_bytes{device="metal"} 4096
cinder_router_reserved_bytes{device="hip"} 8192
`);
    expect(prom1.router.metalReservedBytes).toBe(4096);
    expect(prom1.router.hipReservedBytes).toBe(8192);

    const tracker = new RateTracker();
    const r0 = tracker.sample(1000, prom1, 'model-a');
    expect(r0.decodeTokS).toBe(0);
    expect(r0.promptTokS).toBe(0);
    expect(r0.specAcceptPct).toBeCloseTo(80);

    const prom2 = parsePrometheusMetrics(`
cinder_serve_prompt_tokens_total 2100
cinder_serve_output_tokens_total 160
cinder_serve_spec_drafted_total 50
cinder_serve_spec_accepted_total 38
`);
    const r1 = tracker.sample(3000, prom2, 'model-a');
    expect(r1.decodeTokS).toBeCloseTo(70);
    expect(r1.promptTokS).toBeCloseTo(1000);
    expect(r1.specAcceptPct).toBeCloseTo(75);

    // Counter reset (server restart / reload) must not produce negative rates
    const promReset = parsePrometheusMetrics(`
cinder_serve_prompt_tokens_total 10
cinder_serve_output_tokens_total 5
`);
    const r2 = tracker.sample(4000, promReset, 'model-a');
    expect(r2.decodeTokS).toBe(0);
    expect(r2.promptTokS).toBe(0);
  });
});

describe('HttpCinderTransport', () => {
  it('attaches Bearer auth, routes ?model=<id>, and maps 401/409 errors', async () => {
    const fetchMock = vi.fn<typeof fetch>();
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify([{ id: 0, is_processing: false, n_ctx: 8192, id_task: -1, n_past: 0, n_decoded: 0, has_snapshot: false, snapshot_tokens: 0 }]), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ error: { code: 'unauthorized', message: 'bad token' } }), {
        status: 401,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ error: { code: 'model_busy', message: '1 active request' } }), {
        status: 409,
        headers: { 'Content-Type': 'application/json' },
      })
    );

    const transport = new HttpCinderTransport({
      getApiKey: () => 'secret-123',
      fetchImpl: fetchMock,
    });

    const slots = await transport.getSlots('qwen3/coder:latest');
    expect(slots).toHaveLength(1);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe('/slots?model=qwen3%2Fcoder%3Alatest');
    expect((init?.headers as Record<string, string>)['Authorization']).toBe('Bearer secret-123');

    await expect(transport.getModels()).rejects.toBeInstanceOf(AuthRequiredError);
    await expect(transport.unloadModel('qwen3-32b', false)).rejects.toBeInstanceOf(ModelBusyError);
  });

  it('streams POST /v1/completions with initialInThink and converts completion logprobs', async () => {
    const encoder = new TextEncoder();
    const sseBody = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'data: {"choices":[{"text":" step 2</think>Final","logprobs":{"tokens":["Final"],"token_logprobs":[-0.02],"top_logprobs":[{"Final":-0.02,"End":-2.5}]},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
          )
        );
        controller.close();
      },
    });
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValueOnce(
      new Response(sseBody, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
    );

    const transport = new HttpCinderTransport({ fetchImpl: fetchMock });
    const deltas: SseDelta[] = [];
    const summary = await transport.streamCompletion(
      {
        model: 'qwen3-32b',
        prompt: 'User: hi\nAssistant: <think>step 1',
        stream: true,
        logprobs: 5,
        stop: ['\nUser:', '\nAssistant:'],
      },
      { initialInThink: true, onDelta: (d) => deltas.push(d) }
    );

    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe('/v1/completions');
    expect(JSON.parse(String(init?.body))).toMatchObject({
      model: 'qwen3-32b',
      stream: true,
      logprobs: 5,
      stop: ['\nUser:', '\nAssistant:'],
    });
    expect(summary.reasoningContent).toBe(' step 2');
    expect(summary.content).toBe('Final');
    expect(summary.logprobs).toHaveLength(1);
    expect(summary.logprobs[0]?.token).toBe('Final');
  });
});
