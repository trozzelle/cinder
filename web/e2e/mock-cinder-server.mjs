import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, '../dist');

const CSP =
  "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; " +
  "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; " +
  "object-src 'none'; frame-ancestors 'none'; base-uri 'self'";

const MIME_MAP = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

function parseArgs(argv) {
  let port = 0;
  let apiKey = '';
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--port' && argv[i + 1]) {
      port = Number(argv[++i]);
    } else if (argv[i] === '--api-key' && argv[i + 1]) {
      apiKey = argv[++i];
    }
  }
  return { port, apiKey };
}

function isApiPath(pathname) {
  return (
    pathname === '/v1' ||
    pathname.startsWith('/v1/') ||
    pathname.startsWith('/api/') ||
    pathname.startsWith('/scope/') ||
    pathname === '/slots' ||
    pathname.startsWith('/slots/') ||
    pathname === '/metrics' ||
    pathname === '/health' ||
    pathname === '/tokenize' ||
    pathname === '/detokenize' ||
    pathname === '/rerank'
  );
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const text = Buffer.concat(chunks).toString('utf8');
      if (!text.trim()) return resolve({});
      try {
        resolve(JSON.parse(text));
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function serveStatic(req, res, pathname) {
  let relPath = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
  if (relPath.includes('..') || relPath.includes('\\')) {
    sendJson(res, 400, { error: { code: 'bad_path', message: 'invalid path' } });
    return;
  }

  let fullPath = path.join(DIST_DIR, relPath);
  if (!fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
    relPath = 'index.html';
    fullPath = path.join(DIST_DIR, 'index.html');
  }

  if (!fs.existsSync(fullPath)) {
    sendJson(res, 404, { error: { code: 'not_found', message: 'dist missing' } });
    return;
  }

  const ext = path.extname(fullPath).toLowerCase();
  const contentType = MIME_MAP[ext] ?? 'application/octet-stream';
  const acceptGzip = /\bgzip\b/i.test(String(req.headers['accept-encoding'] ?? ''));
  const gzPath = `${fullPath}.gz`;
  const useGzip = acceptGzip && fs.existsSync(gzPath);
  const diskPath = useGzip ? gzPath : fullPath;
  const buf = fs.readFileSync(diskPath);
  const etag = `"${crypto.createHash('sha1').update(buf).digest('hex').slice(0, 12)}-${useGzip ? 'gz' : 'raw'}"`;

  if (req.headers['if-none-match'] === etag) {
    res.writeHead(304, { ETag: etag });
    res.end();
    return;
  }

  const headers = {
    'Content-Type': contentType,
    ETag: etag,
    'Cache-Control': pathname.startsWith('/assets/')
      ? 'public, max-age=31536000, immutable'
      : 'no-cache',
  };
  if (useGzip) {
    headers['Content-Encoding'] = 'gzip';
    headers['Vary'] = 'Accept-Encoding';
  }
  if (ext === '.html') {
    headers['Content-Security-Policy'] = CSP;
  }

  res.writeHead(200, headers);
  if (req.method === 'HEAD') {
    res.end();
  } else {
    res.end(buf);
  }
}

export function startMockServer({ port = 0, apiKey = '' } = {}) {
  let outputTokens = 120;
  let promptTokens = 400;
  const modelStates = new Map([
    [
      'qwen3-32b-q4',
      {
        id: 'qwen3-32b-q4',
        state: 'ready',
        pinned: true,
        draining: false,
        active_requests: 0,
        port: 18081,
        pid: 4100,
        metal_reserved_bytes: 16 * 1024 ** 3,
        hip_reserved_bytes: 14 * 1024 ** 3,
        mode: 'layer_split',
        context_length: 32768,
      },
    ],
    [
      'gemma3-12b-q4',
      {
        id: 'gemma3-12b-q4',
        state: 'unloaded',
        pinned: false,
        draining: false,
        active_requests: 0,
        port: 0,
        pid: 0,
        metal_reserved_bytes: 0,
        hip_reserved_bytes: 0,
        mode: 'metal',
        context_length: 16384,
      },
    ],
  ]);

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    const pathname = url.pathname;

    if (!isApiPath(pathname) && (req.method === 'GET' || req.method === 'HEAD')) {
      serveStatic(req, res, pathname);
      return;
    }

    if (pathname === '/health') {
      sendJson(res, 200, { status: 'ok' });
      return;
    }

    if (apiKey) {
      const auth = String(req.headers['authorization'] ?? '');
      if (auth !== `Bearer ${apiKey}`) {
        sendJson(res, 401, {
          error: { code: 'unauthorized', message: 'Invalid or missing Bearer token' },
        });
        return;
      }
    }

    if (pathname === '/v1/status' && req.method === 'GET') {
      const targetModel = url.searchParams.get('model');
      if (targetModel) {
        const slot = modelStates.get(targetModel);
        if (!slot || slot.state !== 'ready') {
          sendJson(res, 409, { error: { code: 'model_not_loaded', message: 'not loaded' } });
          return;
        }
        sendJson(res, 200, {
          object: 'list',
          data: [
            {
              id: targetModel,
              cinder: {
                registration: 'router',
                mode: slot.mode ?? 'layer_split',
                zero_copy: true,
                vision: true,
                video: false,
                audio: false,
                audio_vlm: false,
                tts: false,
                placement: {
                  split_layer: 20,
                  n_layers: 40,
                  first_gpu: 'metal',
                  second_gpu: 'hip',
                },
                status: {
                  phase: 'ready',
                  active_requests: 0,
                  queued_requests: 0,
                  keep_awake_active: true,
                  watchdog_enabled: true,
                  watchdog_timeout_sec: 30,
                  watchdog_tripped: false,
                  watchdog_trips_total: 0,
                  watchdog_stall_ms: 0,
                  watchdog_op: '',
                },
                prefix_cache: {
                  entries: 5,
                  bytes: 8192,
                  hits: 14,
                  misses: 2,
                  saved_tokens: 512,
                  disk_enabled: false,
                  disk_entries: 0,
                  disk_bytes: 0,
                  disk_hits: 0,
                  disk_writes: 0,
                  disk_bytes_written: 0,
                  disk_evictions: 0,
                },
                batch: {
                  batch_size: 1,
                  max_batch_size: 8,
                  decoding_slots: 0,
                  prefilling_slots: 0,
                  spec_mode_active: true,
                },
                kv_pool: {
                  block_size: 16,
                  total_blocks: 1024,
                  initial_blocks: 512,
                  max_blocks: 2048,
                  grow_count: 0,
                  used_blocks: 256,
                  warm_blocks: 64,
                  free_blocks: 704,
                  shared_block_hits: 18,
                  block_evictions: 0,
                  preemptions: 0,
                  kv_type_k: 'q8_0',
                  kv_type_v: 'q8_0',
                  state_format: 'paged',
                  cached_state_format: 'paged',
                },
                kv_swap: {
                  disk_enabled: false,
                  ram_entries: 0,
                  ram_bytes: 0,
                  disk_entries: 0,
                  disk_bytes: 0,
                  disk_spills: 0,
                  disk_restores: 0,
                  disk_bytes_written: 0,
                  disk_bytes_read: 0,
                  prefetch_hits: 0,
                  errors: 0,
                },
                moe_cache: {
                  enabled: false,
                  cold_tier: 'cpu',
                  slots_per_layer: 0,
                  total_experts: 0,
                  n_cached_layers: 0,
                  cache_vram_bytes: 0,
                  hits: 0,
                  misses: 0,
                  hit_rate: 0,
                  evictions: 0,
                  cpu_cold_evals: 0,
                  stream_bytes: 0,
                  waves_total: 0,
                },
                layer_split_pipeline: {
                  enabled: true,
                  microbatch_steps: 2,
                  solo_attempts: 20,
                  solo_hits: 18,
                  solo_misses: 2,
                  solo_rollbacks: 0,
                },
              },
            },
          ],
        });
        return;
      }

      const models = Array.from(modelStates.values());
      const loadedCount = models.filter((m) => m.state === 'ready').length;
      sendJson(res, 200, {
        status: 'ok',
        mode: 'router',
        auto_policy: 'lru',
        keep_awake_active: true,
        hardware: {
          host_ram_bytes: 128 * 1024 ** 3,
          uma_total_bytes: 128 * 1024 ** 3,
          uma_used_bytes: 46 * 1024 ** 3,
          uma_wired_bytes: 32 * 1024 ** 3,
          uma_active_bytes: 12 * 1024 ** 3,
          uma_free_bytes: 82 * 1024 ** 3,
          metal_wired_limit_bytes: 96 * 1024 ** 3,
          metal_budget_bytes: 96 * 1024 ** 3,
          metal_reserved_bytes: 16 * 1024 ** 3,
          pinned_metal_bytes: 16 * 1024 ** 3,
          hip_available: true,
          hip_budget_bytes: 32 * 1024 ** 3,
          hip_reserved_bytes: 14 * 1024 ** 3,
          pinned_hip_bytes: 14 * 1024 ** 3,
          loaded_count: loadedCount,
          max_loaded: 4,
          daemon: {
            online: true,
            product_name: 'AMD Radeon AI PRO R9700',
            pci_id: '1002:7551',
            gfx_target: 'gfx1201',
            active_clients: 1,
            gpu_temp_c: 59,
            vram_used_bytes: 14 * 1024 ** 3,
            vram_total_bytes: 32 * 1024 ** 3,
            dart_used_bytes: 192 * 1024 ** 2,
            dart_pool_bytes: 2047 * 1024 ** 2,
          },
        },
        models,
      });
      return;
    }

    if (pathname === '/metrics' && req.method === 'GET') {
      outputTokens += 35;
      promptTokens += 60;
      const body = [
        `cinder_serve_requests_total 12`,
        `cinder_serve_prompt_tokens_total ${promptTokens}`,
        `cinder_serve_output_tokens_total ${outputTokens}`,
        `cinder_serve_spec_drafted_total 100`,
        `cinder_serve_spec_accepted_total 78`,
      ].join('\n');
      res.writeHead(200, { 'Content-Type': 'text/plain; version=0.0.4' });
      res.end(body);
      return;
    }

    if (pathname === '/slots' && req.method === 'GET') {
      sendJson(res, 200, [
        {
          id: 0,
          is_processing: true,
          n_ctx: 32768,
          id_task: 7,
          n_past: 320,
          n_decoded: 48,
          has_snapshot: true,
          snapshot_tokens: 128,
        },
        {
          id: 1,
          is_processing: false,
          n_ctx: 32768,
          id_task: -1,
          n_past: 0,
          n_decoded: 0,
          has_snapshot: false,
          snapshot_tokens: 0,
        },
      ]);
      return;
    }

    if (pathname === '/v1/models' && req.method === 'GET') {
      const data = Array.from(modelStates.values()).map((m) => ({
        id: m.id,
        object: 'model',
        owned_by: 'cinder',
        loaded: m.state === 'ready',
        state: m.state,
        pinned: m.pinned,
        mode: m.mode,
        context_length: m.context_length,
        estimated_metal_bytes: m.metal_reserved_bytes,
        estimated_hip_bytes: m.hip_reserved_bytes,
        vision: true,
      }));
      sendJson(res, 200, { object: 'list', data });
      return;
    }

    if (pathname === '/v1/loras' && req.method === 'GET') {
      sendJson(res, 200, {
        object: 'list',
        data: [
          {
            id: 1,
            name: 'cinder-coder',
            path: '/models/loras/cinder-coder.safetensors',
            format: 'peft',
            default_scale: 1.0,
            default_active: false,
            rank_max: 16,
            target_count: 12,
            memory_bytes: 96 * 1024 ** 2,
            draining: false,
          },
        ],
      });
      return;
    }

    if (pathname === '/v1/chat/completions' && req.method === 'POST') {
      const body = await readJsonBody(req);
      const msgs = Array.isArray(body.messages) ? body.messages : [];
      const last = msgs[msgs.length - 1];
      const isPrefillContinue = last && last.role === 'assistant';

      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      });

      const writeChunk = (obj) => {
        res.write(`data: ${JSON.stringify(obj)}\n\n`);
      };

      if (isPrefillContinue) {
        writeChunk({
          choices: [
            {
              delta: { content: ' continued smoothly.' },
              logprobs: {
                content: [
                  {
                    token: ' continued',
                    logprob: -0.1,
                    top_logprobs: [{ token: ' continued', logprob: -0.1 }],
                  },
                ],
              },
              finish_reason: null,
            },
          ],
        });
      } else {
        writeChunk({
          choices: [
            {
              delta: { content: '<think>Verifying Metal + R9700 route.</think>' },
              finish_reason: null,
            },
          ],
        });
        writeChunk({
          choices: [
            {
              delta: { content: 'Hello from Cinder.' },
              logprobs: {
                content: [
                  {
                    token: 'Hello',
                    logprob: -0.09,
                    top_logprobs: [
                      { token: 'Hello', logprob: -0.09 },
                      { token: 'Greetings', logprob: -1.65 },
                    ],
                  },
                  {
                    token: ' from',
                    logprob: -0.05,
                    top_logprobs: [{ token: ' from', logprob: -0.05 }],
                  },
                  {
                    token: ' Cinder.',
                    logprob: -0.02,
                    top_logprobs: [{ token: ' Cinder.', logprob: -0.02 }],
                  },
                ],
              },
              finish_reason: null,
            },
          ],
        });
      }

      writeChunk({
        choices: [{ delta: {}, finish_reason: 'stop' }],
        usage: { prompt_tokens: 18, completion_tokens: 8, total_tokens: 26 },
      });
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }

    if (pathname === '/v1/completions' && req.method === 'POST') {
      const body = await readJsonBody(req);
      const prompt = typeof body.prompt === 'string' ? body.prompt : '';
      const lastOpen = prompt.lastIndexOf('<think>');
      const lastClose = prompt.lastIndexOf('</think>');
      const insideThink = lastOpen >= 0 && lastOpen > lastClose;

      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      });

      const writeChunk = (obj) => {
        res.write(`data: ${JSON.stringify(obj)}\n\n`);
      };

      if (insideThink) {
        writeChunk({
          id: 'cmpl-1',
          object: 'text_completion',
          choices: [
            {
              index: 0,
              text: ' done thinking.</think>',
              finish_reason: null,
            },
          ],
        });
      }

      writeChunk({
        id: 'cmpl-1',
        object: 'text_completion',
        choices: [
          {
            index: 0,
            text: ' continued smoothly.',
            logprobs: {
              tokens: [' continued', ' smoothly.'],
              token_logprobs: [-0.1, -0.05],
              top_logprobs: [
                { ' continued': -0.1, ' onwards': -1.5 },
                { ' smoothly.': -0.05, ' cleanly.': -2.1 },
              ],
            },
            finish_reason: null,
          },
        ],
      });

      writeChunk({
        id: 'cmpl-1',
        object: 'text_completion',
        choices: [{ index: 0, text: '', finish_reason: 'stop' }],
        usage: { prompt_tokens: 20, completion_tokens: 2, total_tokens: 22 },
      });
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }

    if (pathname === '/v1/models/load' && req.method === 'POST') {
      const body = await readJsonBody(req);
      const slot = modelStates.get(body.model);
      if (slot) {
        slot.state = 'ready';
        slot.metal_reserved_bytes = 8 * 1024 ** 3;
      }
      sendJson(res, 200, { status: 'loaded', model: body.model });
      return;
    }

    if (pathname === '/v1/models/unload' && req.method === 'POST') {
      const body = await readJsonBody(req);
      const slot = modelStates.get(body.model);
      if (slot) {
        slot.state = 'unloaded';
        slot.metal_reserved_bytes = 0;
        slot.hip_reserved_bytes = 0;
      }
      sendJson(res, 200, { status: 'unloaded', model: body.model });
      return;
    }

    if (pathname === '/v1/memory/release' && req.method === 'POST') {
      sendJson(res, 200, { status: 'ok', released: [], skipped_busy: [], skipped_pinned: [] });
      return;
    }

    if (pathname === '/v1/router/reload' && req.method === 'POST') {
      sendJson(res, 200, { status: 'reloaded', configured_models: modelStates.size });
      return;
    }

    if (pathname === '/api/pull' && req.method === 'POST') {
      const body = await readJsonBody(req);
      res.writeHead(200, { 'Content-Type': 'application/x-ndjson' });
      res.write(`${JSON.stringify({ status: `pulling ${body.model}` })}\n`);
      res.write(`${JSON.stringify({ status: 'downloading', completed: 500, total: 1000 })}\n`);
      res.write(`${JSON.stringify({ status: 'downloading', completed: 1000, total: 1000 })}\n`);
      res.write(`${JSON.stringify({ status: 'success' })}\n`);
      res.end();
      return;
    }

    if (pathname === '/api/create' && req.method === 'POST') {
      sendJson(res, 200, { status: 'success' });
      return;
    }

    if (pathname === '/api/delete' && req.method === 'DELETE') {
      sendJson(res, 200, {});
      return;
    }

    sendJson(res, 404, { error: { code: 'not_found', message: `Unknown route ${pathname}` } });
  });

  return new Promise((resolve) => {
    server.listen(port, '127.0.0.1', () => {
      const addr = server.address();
      const actualPort = typeof addr === 'object' && addr ? addr.port : port;
      resolve({
        server,
        url: `http://127.0.0.1:${actualPort}`,
        close: () =>
          new Promise((res) => {
            server.close(() => res());
            server.closeAllConnections?.();
          }),
      });
    });
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { port, apiKey } = parseArgs(process.argv.slice(2));
  const inst = await startMockServer({ port, apiKey });
  console.log(`LISTENING ${inst.url}`);
}
