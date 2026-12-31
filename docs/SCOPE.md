# Cinder Scope — Mechanistic Interpretability & Activation Steering

Cinder Scope is the built-in mechanistic interpretability, live telemetry, and activation-intervention subsystem of `cinder-serve` and `cinder-infer`. It provides real-time logit-lens and Jacobian-lens (J-lens) decoding, MoE expert routing analytics, counterfactual PLE/Engram n-gram lookup scoring, multi-clause activation steering, single-token causal edits, and native zero-Python offline fitting and calibration powered by C++20 and macOS `Accelerate` FP64 linear algebra.

## Architecture Overview

Cinder Scope comprises four tightly integrated native components across `src/scope/`, `src/server/`, and `src/cli/`:

- **Live Telemetry & HTTP/SSE Router (`ScopeServer` & `ScopeLiveHub`):** Embedded inside `cinder-serve`, exposing the loopback-only `/scope/api/*` HTTP and Server-Sent Events (SSE) API, attaching per-request `ScopePlan` capture/intervention hooks across `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses`, and fanning out token-level telemetry to CLI clients or optional companion UIs such as `omp-metalscope`.
- **Persistent Store (`ScopeStore`):** SQLite3 WAL database (`scope.sqlite3`) paired with a bounded async writer thread (`64` pending trace limit), binary MoE expert routing slabs, Accelerate `dsyevr_` spectral 2D expert grids, checkpoint aliasing (`linked_to`), atomic artifact storage, and a read-only `~/.metalscope/` importer.
- **Native Fitting & Calibration (`scope_fit`, `scope_jobs`):** Zero-Python C++20 solvers backed by macOS `Accelerate` (`cblas_sgemv`, FP64 Cholesky `dpotrf_`/`dpotrs_`) for constant-memory J-lens ridge regression (`resume.gram.bin` checkpoints, disjoint train/held-out evaluation, automatic `edit_band` selection), contrastive concept vector harvesting, reader-layer log-odds sweeps, generation edge probing, and `GrammarConstraint`-graded multi-turn calibration (`calibration.json` v4 + `chats.json`).
- **Unified CLI (`cinder scope`):** Native `cinder scope` subcommands (`status`, `switch`, `traces`, `experts`, `import`, `concept`, `jlens`, `jobs`) supporting asynchronous background dispatch, `--wait` progress polling, `--standalone` ephemeral servers, `--json` output, and cooperative `SIGINT`/`SIGTERM` cancellation.

---

## Quick Start

### 1. Start or Switch a Model Server

Start `cinder-serve` directly or switch the managed Scope server to a cached model:

```sh
# Start serving on default loopback address (http://127.0.0.1:18080)
cinder serve <model> --mode single-metal

# Or switch the managed Scope server to a model and wait for /health 200 OK
cinder scope switch <model> --mode single-metal --ctx 4096
```

To use a custom storage root for `cinder-serve` or `cinder scope` commands, export `CINDER_SCOPE_DIR` (defaults to `~/.cache/cinder/scope`):

```sh
export CINDER_SCOPE_DIR="$HOME/.cache/cinder/scope"
```

### 2. Inspect Status

```sh
cinder scope status
cinder scope status --json
```

### 3. Import Existing `~/.metalscope/` Artifacts (Optional)

Import pre-fitted J-lenses (`jlens.safetensors` / `lens.safetensors`) and concept vectors (`vectors.safetensors`, `profile.json`, `calibration.json`, `chats.json`, `corpus.json`) read-only into `ScopeStore`:

```sh
cinder scope import ~/.metalscope --model <model>
# If the model has not yet been served/registered in ScopeStore, pass dimensions explicitly:
cinder scope import ~/.metalscope --model <model> --layers 32 --d-model 4096
```

### 4. Train a J-Lens and Learn/Steer a Concept

```sh
# Fit a Jacobian lens over 12 windows of the default corpus (waiting for completion)
cinder scope jlens learn --windows 12 --wait

# Learn and auto-calibrate a steering concept
cinder scope concept learn concise "Respond concisely and directly." --wait

# Enable steering on the served model and send a steered + traced chat request
curl -s http://127.0.0.1:18080/scope/api/steer \
  -H 'Content-Type: application/json' -d '{"enabled": true}'

curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Scope-Trace: 1' \
  -H 'X-Scope-Steer: concise@0.5/16' \
  -d '{"messages":[{"role":"user","content":"Explain how hash tables handle collisions."}]}'
```

### 5. Single-Shot CLI Inference with Steering (`cinder-infer`)

`cinder-infer` (or `cinder infer`) supports direct Scope intervention flags:

- `--steer <spec>` — Apply an `X-Scope-Steer` specification (e.g., `concept@0.4/24`).
- `--scope-dir <path>` — Override Scope store directory (default: `$CINDER_SCOPE_DIR` or `~/.cache/cinder/scope`).
- `--scope-model <id>` — Model/checkpoint ID in `ScopeStore` used to resolve `--steer` vectors (default: model filename).
- `--disable-lookup` — Disable PLE/Engram n-gram lookup layers during inference.

---

## Live Telemetry & Intervention Headers (`X-Scope-*`)

All four inference adapters (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses`) inspect the following request headers (also listed in `Access-Control-Allow-Headers` for browser/dock clients):

| Header | Description |
| :--- | :--- |
| `X-Scope-Trace` | Any value other than empty, `"0"`, `"false"`, or `"off"` (case-insensitive) enables live telemetry capture, SSE event emission, and SQLite trace persistence (replies are capped at `16,384` tokens for trace storage). |
| `X-Scope-Trace-Client` | Client identifier routing live SSE frames to subscribers connected with `?client=<id>` and isolating session-scoped MoE expert statistics (`against: "session"`). |
| `X-Scope-Steer` | Residual-stream steering specification applied at every sequence position across the specified layer(s). |
| `X-Scope-Edit` | Single-token causal intervention replaying a saved trace prefix and applying a steer at the edit boundary. |

`X-Scope-Steer` and `X-Scope-Edit` are **loopback-only** (non-loopback peers receive `403 Forbidden`) and require steering to be enabled for the served model via `POST /scope/api/steer` (`{"enabled": true}`), otherwise returning `403 Forbidden`.

### `X-Scope-Steer` Syntax

Clauses are joined with `+` (up to `8` clauses per request):

- **Concept or word addition:** `<name>@<dose>/<layer>` (or CLI shorthand `<name>@<dose> L<layer>`). Scales the stored unit direction for `layer_<layer>` by `dose * layer_norms[layer]` (when `layer_norms` is present) or raw `dose`, and adds it to the hidden residual stream at `<layer>`.
- **Matched random control:** `random~<name>@<dose>/<layer>`. Generates a deterministic unit-norm Gaussian direction seeded from `(name, layer, d_model)` and adds it with the same norm scaling as `<name>`.
- **Orthonormal subspace removal:** `remove~<name>/<lo>-<hi>` (or `remove~<name>/<layer>` for a single layer). Projects out the stored vectors across layers `[lo, hi]` using a double-pass Modified Gram-Schmidt orthonormal basis (FP64 internal precision; collinear vectors with norm `< 1e-6` are dropped).

Names must match `[A-Za-z0-9._-]+`, length `1..128`, and not `.` or `..`. Multiple clauses targeting the same layer are merged into a single `SteerOp` (additive vectors summed, removal vectors orthonormalized together).

### `X-Scope-Edit` Syntax

```text
<rid>@<at> <steer>
```

- `<rid>`: Base `trace_id` or `rid` previously persisted in `ScopeStore` for the currently served model.
- `<at>`: Non-negative token index into `base_trace.reply_tokens` (`0 <= at <= reply_tokens.size()`).
- `<steer>`: One or more valid `X-Scope-Steer` clauses.

`ScopeServer` constructs `prompt_ids = base_trace.prompt_tokens + base_trace.reply_tokens[0..at)` (validating vocabulary bounds, `context_len`, `--kv-pool-tokens`, and any request `GrammarConstraint`), primes chat/tool parsers with `reply_prefix`, and attaches the `<steer>` intervention with `only_at_pos = prompt_ids.size() - 1` so the perturbation hits exclusively the boundary token. `X-Scope-Edit` can be combined with `X-Scope-Steer` in the same request; clauses are sorted by layer and `steer_label` records both.

### Prefix & KV Cache Isolation

`ScopePlan::isolates_prefix_cache()` returns `true` whenever `steer_signature != 0` or any intervention (`steer_ops` or `disable_lookup`) is active. `compute_steer_signature()` computes a deterministic 64-bit FNV-1a digest over all `SteerOp` layers, `only_at_pos`, `remove_basis`, `add_vec`, and `disable_lookup` (guaranteed non-zero when an intervention is active, `0` when unsteered).

Requests with `isolates_prefix_cache() == true` bypass both host-RAM `PrefixCache` and in-VRAM copy-on-write KV block restoration/commits in `scheduler_exec.cpp`, preventing steered activations or lookup-disabled counterfactual passes from polluting subsequent unsteered requests.

---

## `/scope/api/*` HTTP & SSE Reference

All `/scope/api/*` endpoints enforce loopback-only access (`403 Forbidden` for non-loopback peers), return `503 Service Unavailable` when the server is loading or shutting down, and return JSON errors as `{"detail": "<message>"}`.

### Live & Status

#### `GET /scope/api/status`
Returns server identity, capabilities, active request count, and chat/edit metadata.
- **200 OK:**
  ```json
  {
    "engine": "cinder",
    "version": "0.1.0",
    "caps": ["lookup", "edit_at"],
    "active": 0,
    "models": [{ "name": "<model_alias>" }],
    "chat": {
      "<model_alias>": {
        "reasoning": true,
        "thinking_format": "qwen",
        "tested": true,
        "edit": true
      }
    }
  }
  ```
  - `caps` includes `"lookup"` when the model has PLE/Engram n-gram lookup layers and `"edit_at"` when the active J-lens has an `edit_band`.
  - `thinking_format` is `"qwen"`, `"deepseek"`, or `null`.

#### `GET /scope/api/live`
Opens a chunked Server-Sent Events (`text/event-stream; charset=utf-8`) stream for a client ID.
- **Query params:**
  - `client` (string, default `""`): Matches `X-Scope-Trace-Client`.
  - `experts` (truthy; any non-empty value except `0`/`false`/`off`/`no`, case-insensitive): Include `experts`, `expert_w`, `expert_k` on subscriber `token` frames (MoE routing capture is always active on traced MoE requests regardless of SSE subscribers).
  - `lens` (truthy): Include top-10 `lens10` (and `lens10_logit` when J-lens is active) alongside top-1 `lens` (and `lens_by` / `lens_logit`) on `token` events when `/scope/api/lens/layers` has `step >= 0` (connecting with `?lens=1` does not activate `kScopeCaptureLens` when `step == -1`).
  - `writes` (truthy): Include `writes`, `write_k`, `shares`, `reads`, `read_k` on `token` events and dynamically activate `kScopeCaptureWrites` on traced requests for that client.
- **Limits & keepalive:** Up to `16` concurrent subscribers (`503` when full); bounded queue of `512` frames per subscriber (drops non-lifecycle frames first under backpressure); `: ping\n\n` keepalive every `15000 ms`.
- **SSE `data:` JSON event types:**
  - `start`: `{"type":"start","rid":"cinder-1","model":"...","edit":{"of":"...","at":12}}` (`edit` omitted unless `X-Scope-Edit` is active)
  - `prefill`: `{"type":"prefill","rid":"cinder-1","read":128}`
  - `token`: `{"type":"token","rid":"cinder-1","i":0,"id":123,"text":"...","p":0.82,"entropy":0.64,"alts":[["...",0.05]],"n_layers":32,"lens":[[0,45,"the"]],"lens10":{"l":[...],"k":10,"i":[...],"w":[...],"c":[...],"p":[...]},"lens_by":"jlens","lens_logit":[...],"lens10_logit":{...},"experts":[...],"expert_w":[...],"expert_k":8,"writes":[...],"write_k":1,"shares":[...],"reads":[...],"read_k":1}`
    - `lens10` probability bytes `p` encode `clamp(round(-ln(prob) * 20), 0, 254)` (`255` = absent).
  - `capped`: `{"type":"capped","rid":"cinder-1","tokens":16384}` (emitted if trace storage hits the token cap)
  - `end`: `{"type":"end","rid":"cinder-1","n_tokens":42,"trace_id":"cinder-1"}`
  - `lookup`: `{"type":"lookup","ask":"...","reading":0,"done":0.5,"next":0.75,"elapsed":1.2,"expect":2.4}` (progress frames during `/scope/api/lookup`; `reading` `0` = lookup on, `1` = lookup off)

### Traces

#### `GET /scope/api/traces/:id/routing`
Reads the packed MoE expert routing slice from the trace's binary slab (`traces/<sanitized_trace_id>_<fnv1a_64_hex(trace_id)>.routing.bin`).
- **Query params:** `last` (integer `1..16384`, default `512`) — trailing reply tokens to return.
- **200 OK:** `{"start": 0, "n": 128, "L": 32, "k": 8, "ids": "<base64>", "w": "<base64>"}`
  - `ids`: Base64-encoded little-endian `uint16_t[n * L * k]` expert IDs.
  - `w`: Base64-encoded `uint8_t[n * L * k]` normalized routing shares (`0..255`).
  - Dense models or empty routing return zero counts and empty strings.
- **Errors:** `400` invalid `last`, `404` trace or slab not found, `503` store unavailable.
- **Note:** Other `/scope/api/traces/*` HTTP paths return `501 Not Implemented`; trace listing, inspection, and deletion are provided by `cinder scope traces` directly against `ScopeStore`.

### Experts

#### `GET /scope/api/experts/grid`
Returns the 2D spectral layout mapping experts to grid cells for a given MoE layer.
- **Query params:** `layer` (required non-negative integer `< n_moe_layers`), `model` (optional; defaults to served model).
- **200 OK:**
  ```json
  {
    "cols": 32,
    "rows": 4,
    "pos": [0, 15, ...],
    "num_experts": 128,
    "n_layers": 32,
    "sample_tokens": 1024
  }
  ```
  - For non-MoE models (`n_experts == 0`), returns `cols: 32`, `sample_tokens: 0`, and `null` for `rows`/`pos`/`num_experts`/`n_layers`.
  - Grid width is `32` columns when `num_experts > 32` (or `ceil(sqrt(num_experts))` for `<= 32`), automatically recomputed via `Accelerate` `dsyevr_` over expert co-occurrence positive pointwise mutual information (PPMI) after `16` tokens and at subsequent `2x` token doublings.

#### `GET /scope/api/experts/specialists`
Returns top specialist tokens (ranked by lift) for every active expert on a layer.
- **Query params:** `layer` (required), `model` (optional), `client` (optional; selects `"session"` tally instead of global `"tally"`).
- **200 OK:** `{"against": "tally" | "session" | null, "experts": [{"e": 0, "top": ["tok1", ...]}]}`
  - Evidence floor: `8` tokens globally (`client` empty) or `4` tokens per session (`client` set); up to `5` top tokens per expert.

#### `GET /scope/api/experts/expert`
Returns detailed token-lift and co-occurring expert statistics for a single expert.
- **Query params:** `layer` (required), `e` or `expert` (required non-negative integer `< n_experts`), `model` (optional), `client` (optional).
- **200 OK:**
  ```json
  {
    "tokens": 1200,
    "against": "tally",
    "ranked": 64,
    "e": 12,
    "n": 340,
    "share": 0.035,
    "rank": 3,
    "top": [["function", 4.82, 19]],
    "overlaps": [{"e": 7, "lift": 2.41, "co": 42, "top": ["return"]}]
  }
  ```
  - Returns up to `12` top tokens and up to `8` co-occurring overlap experts (`rank` is `null` if the expert is below the evidence floor).

### Lenses & Model Linking

#### `GET /scope/api/lens`
Lists installed J-lenses compatible with `(n_layers, d_model)` and shows the active lens.
- **Query params:** `model` (optional).
- **200 OK:**
  ```json
  {
    "model": "<model>",
    "installed": true,
    "path": ".../lenses/<name>",
    "lenses_dir": ".../lenses",
    "source": "cinder-learned",
    "hf_model": null,
    "n_prompts": 8,
    "layers": 32,
    "candidates": [
      {"name": "...", "in_use": true, "why": "cinder-learned", "n_prompts": 8, "hit10": 0.81, "logit": false},
      {"name": "logit", "in_use": false, "why": "raw logit lens", "n_prompts": 0, "hit10": null, "logit": true}
    ]
  }
  ```

#### `GET /scope/api/lens/layers` and `POST /scope/api/lens/layers`
Inspects or updates the active lens layer schedule (`small` = up to 8 layers, `medium` = up to 16 layers, `large` = all layers; `step = -1` disables live lens capture).
- **`GET` query params:** `model` (optional).
- **`POST` body:** `{"step": <-1..max_step>, "model"?: "<model>"}`.
- **200 OK:**
  ```json
  {
    "model": "<model>",
    "at": 0,
    "steps": [
      {"name": "small", "n": 8, "layers": [0, 4, 9, ...], "tps": 42.5, "replies": 4},
      {"name": "medium", "n": 16, "layers": [...], "tps": null, "replies": 0},
      {"name": "large", "n": 32, "layers": [...], "tps": null, "replies": 0}
    ],
    "edit_band": [16, 23]
  }
  ```
  - `edit_band` is included when the active J-lens defines one; `tps`/`replies` summarize up to the `10` most recent timed traces per step.

#### `POST /scope/api/lens/use`
Switches the active lens on the served (or stored) model and persists the choice in SQLite.
- **Body:** `{"name": "logit" | "jlens" | "<lens_name>", "model"?: "<model>"}`.
  - `"logit"` reverts to raw logit-lens projection (`active_jlens = nullptr`).
  - `"jlens"` activates the highest-`hit10` compatible J-lens installed for the model (`404` if none).
- **200 OK:** `{"model": "<model>", "lens": "<chosen>", "was": "<previous>", "live": "<chosen>" | null}`.

#### `GET /scope/api/model/link` and `POST /scope/api/model/link`
Inspects or configures checkpoint aliasing (`linked_to`) so quantized or derived variants share concepts and J-lenses with a compatible canonical checkpoint.
- **`GET` query params:** `model` (optional). Returns `{"model", "linked", "checkpoint", "own", "shape": {"n_layers", "width"}, "candidates": [{"name", "concepts", "lenses"}]}`.
- **`POST` body:** `{"checkpoint": "<target_model_or_empty_to_unlink>", "model"?: "<model>"}`.
  - Linking (`checkpoint != ""`) returns `409 Conflict` if the model is already linked or already owns concepts/lenses, `404` if target is missing, or `400` on shape mismatch. Automatically reloads the active J-lens if the model is currently served.
  - **200 OK:** `{"model": "<model>", "checkpoint": "<canonical>", "concepts": N, "lenses": M, "note"?: "..."}`.

### Steering, Concepts, Words & Lookup

#### `GET /scope/api/concepts`
Lists all concepts for the model's canonical checkpoint.
- **Query params:** `model` (optional).
- **200 OK:** `{"model", "steer_enabled": bool, "norms_note": string|null, "concepts": [{"name", "title", "description", "model", "reader", "generation", "steer", "calibration", "texts", "error"?}], "library": []}`.

#### `GET /scope/api/steering`
Returns steering calibration summaries for the checkpoint.
- **Query params:** `model` or `served` (optional).
- **200 OK:** `{"checkpoint": "<canon>", "concepts": [{"name", "title", "description", "chat": {"layer", "turns", "default_dose", "good", "plain", "strengths"}, "chat_stale": bool, "error"?}]}`.

#### `GET /scope/api/steering/:name/chats`
Returns saved calibration conversations (`chats.json`) for a concept.
- **Query params:** `model` (optional), `dose` (optional string key, e.g., `"0.5"` — returns just `by_dose[dose]` if present).
- **200 OK:** Full `chats.json` object (or dose slice), `400` invalid name, `404` missing chats.

#### `POST /scope/api/steer`
Persists whether `X-Scope-Steer` and `X-Scope-Edit` are enabled for the model.
- **Body:** `{"enabled": bool, "model"?: "<model>"}`.
- **200 OK:** `{"model": "<model>", "steer_enabled": bool}`.

#### `POST /scope/api/steer/words`
Synthesizes residual-space word steering vectors across the active J-lens `edit_band` from `lm_head` rows (`v_l = normalize(J_l^T * (output_norm_w * lm_head_row))`) and stores them under `words/<name>/`.
- **Body:** `{"name": "<steer_name>", "words": ["word1", ...], "ids"?: [123, ...], "model"?: "<model>"}`.
  - Requires the active served model (`503` otherwise) and an active J-lens with an `edit_band` (`400` otherwise).
  - Returns `409 Conflict` if a concept with `<name>` already exists.
- **200 OK:** `{"name": "<name>", "model": "<model>", "band": [lo, hi], "cut": ["<multi_token_word>", ...]}`.

#### `POST /scope/api/concept/delete`
Deletes a concept directory (`concepts/<name>`) safely (refusing symlinks or nested subdirectories with `403`).
- **Body:** `{"name": "<concept_name>", "model"?: "<model>"}`.
- **200 OK:** `{"definition": false, "checkpoint": "<canon>"}`.

#### `POST /scope/api/lookup`
Computes (and caches in `lookup_cache`) counterfactual PLE/Engram n-gram log-probabilities across a stored trace by running `score_sequence` twice on the idle engine: once normally (`reading: 0`) and once with `disable_lookup = true` (`reading: 1`).
- **Body:** `{"trace": "<trace_id>", "client"?: "<client_id>", "ask"?: "<ask_id>", "again"?: bool, "stop"?: bool}`.
  - `stop: true` cancels any matching in-flight lookup by `trace` or `ask` and returns `200 {"stopped": bool}`.
  - `again: true` joins an existing in-flight lookup for the trace (`404` if none is running and not cached).
  - Concurrent callers for the same `trace` coalesce onto the single active `LookupRun`.
- **200 OK:**
  ```json
  {
    "trace": "<trace_id>",
    "ngram": 3,
    "ids": [42, ...],
    "lp_on": [-0.31, ...],
    "lp_off": [-1.84, ...],
    "top_ids_on": [[42, ...]],
    "top_lp_on": [[-0.31, ...]],
    "top_ids_off": [[99, ...]],
    "top_lp_off": [[-0.95, ...]],
    "vocab": {"42": "Paris", "99": "Lyon"}
  }
  ```
- **Errors:** `400` non-PLE model / different model / empty tokens, `404` missing trace, `409` cancelled, `503` server busy/paused/insufficient KV capacity.

### Background Jobs

#### `GET /scope/api/concept/learn` and `POST /scope/api/concept/learn`
Plans or starts a single-flight concept learning job (`kind: "learn"`).
- **`GET` query params:** `name` (required), `model` (optional), `corpus` (optional path). Returns `{"name", "source": "corpus"|"own"|"write", "texts": string|null, "description": string, "taken": string|null, "notes": []}`.
- **`POST` body:** `{"name": "<name>", "description"?: "<text>", "corpus"?: "<path>", "model"?: "<model>", "origin"?: "pi"|"cli"}`.
- **202 Accepted:** `{"job": "<job_id>", "kind": "learn", "name": "<name>"}`.
- **Errors:** `400` invalid name or model mismatch, `409` another job is already running or a word vector with `<name>` already exists.

#### `POST /scope/api/concept/calibrate`
Starts multi-turn dose calibration (`kind: "calibrate"`) for an existing concept.
- **Body:** `{"name": "<name>", "model"?: "<model>", "origin"?: "pi"|"cli"}`.
- **202 Accepted:** `{"job": "<job_id>", "kind": "calibrate", "name": "<name>"}`.
- **Errors:** `404` concept vectors not found, `409` another job is already running.

#### `GET /scope/api/lens/learn` and `POST /scope/api/lens/learn`
Plans or starts a single-flight J-lens ridge-fitting job (`kind: "lens-learn"`).
- **`GET` query params:** `model` (optional), `source` (optional `.txt` or dir), `until` (`HH:MM`), `windows` (`>= 0`), `window_tokens` (`> 0`, default `2048`). Returns `{"model", "until", "windows", "estimate": {"d_model", "layers", "min_per_window", "overhead_min"}, "windows_estimate", "source", "kind": "default"|"txt"|"dir", "resume": <windows_done>, "lens": "<lens_name>"}`.
- **`POST` body:** `{"model"?: "<model>", "source"?: "<path>", "until"?: "HH:MM", "windows"?: uint, "window_tokens"?: uint, "stride"?: uint, "fresh"?: bool, "origin"?: "pi"|"cli"}`. Requires either `windows > 0` or `until`.
- **202 Accepted:** `{"job": "<job_id>", "kind": "lens-learn"}`.

#### `GET /scope/api/jobs`
Returns the latest job's full `LearnState` and up to the `10` most recent `JobBrief` summaries (oldest-first).
- **200 OK:** `{"latest": <LearnState | null>, "jobs": [<JobBrief>, ...]}`.

#### `POST /scope/api/jobs/:id/cancel`
Requests cooperative cancellation of an active job (`{"ok": true, "job": "<id>", "cancelled": bool}`).

#### `POST /scope/api/jobs/:id/seen`
Marks a job as seen (`seen: true`) in SQLite (`{"ok": true, "job": "<id>"}`).

---

## `cinder scope` CLI Reference

All HTTP-backed `cinder scope` commands target `$CINDER_URL` or `http://127.0.0.1:18080` unless `--url <URL>` is specified, and refuse non-loopback hosts (`127.0.0.1`, `localhost`, `::1` only).

### `cinder scope status`
```text
cinder scope status [--url URL] [--json]
```
Inspects locally cached models and queries `/scope/api/status` (falling back to `/v1/models`).

### `cinder scope switch`
```text
cinder scope switch <MODEL> [--url URL] [--mode MODE] [--ctx N] [--timeout SECS]
```
Stops any managed `com.cinder.serve` LaunchAgent or previously spawned Scope `cinder-serve` (`serving.json`), launches `cinder-serve` for `<MODEL>`, and polls `/health` until `200 OK` (default timeout `120s`). Fails if an unmanaged server already occupies the target port.

### `cinder scope traces`
```text
cinder scope traces [list [--model M] [--limit N] [--json] | show <id> [--json] | rm <id>]
```
Operates directly on `ScopeStore` (`$CINDER_SCOPE_DIR` / `~/.cache/cinder/scope`) — works offline without a running server. `list` defaults to `--limit 50`; `show` prints prompt/reply counts, MoE geometry, `lens_step`, `decode_tps`, `steer_label`, `edit_of`/`edit_at`, and `routing_file`; `rm` removes the SQLite row and associated binary routing slab.

### `cinder scope experts`
```text
cinder scope experts specialists (--layer L | <L>) [--model M] [--client C] [--url URL] [--json]
cinder scope experts expert (<L> <E> | --layer L <E>) [--model M] [--client C] [--url URL] [--json]
cinder scope experts grid (<L> | --layer L) [--model M] [--url URL] [--json]
```
Queries `/scope/api/experts/{specialists,expert,grid}` on the running server.

### `cinder scope import`
```text
cinder scope import <metalscope_dir> --model <MODEL> [--layers L] [--d-model D] [--json]
```
Imports J-lenses and concepts read-only from `<metalscope_dir>` (e.g. `~/.metalscope`) into `ScopeStore` (`depth <= 5` traversal, strict shape checks). If `<MODEL>` is not yet registered in `ScopeStore`, pass `--layers` and `--d-model`.

### `cinder scope concept`
```text
cinder scope concept list [--model M] [--url U] [--json]
cinder scope concept learn <NAME> [<DESC>] [--corpus PATH] [--model M] [--url U] [--wait] [--standalone] [--mode MODE] [--ctx N] [--json]
cinder scope concept calibrate <NAME> [--model M] [--url U] [--wait] [--standalone] [--mode MODE] [--ctx N] [--json]
cinder scope concept delete <NAME> [--model M] [--url U] [--json]
```
- `list` falls back to reading `ScopeStore` locally when `--url` is omitted and no server is reachable (requires `--model`).
- `learn` and `calibrate` return immediately after HTTP `202` unless `--wait` or `--standalone` is set.

### `cinder scope jlens`
```text
cinder scope jlens status [--model M] [--url U] [--json]
cinder scope jlens use <NAME|logit|jlens> [--model M] [--url U] [--json]
cinder scope jlens learn [PATH] <--windows N | --until HH:MM> [--window-tokens N] [--stride N] [--fresh] [--model M] [--url U] [--wait] [--standalone] [--mode MODE] [--ctx N] [--json]
```
`learn` requires either `--windows N` or `--until HH:MM` (24-hour local deadline, wrapping to the next day if already past).

### `cinder scope jobs`
```text
cinder scope jobs [list | cancel [JOB_ID]] [--url U] [--json]
```
Lists active and recent jobs from `/scope/api/jobs`, or cancels `JOB_ID` (defaults to the currently running `latest` job when omitted).

### `--wait`, `--standalone`, and Signal Handling

- **`--wait`:** Polls `/scope/api/jobs` using an adaptive ramp (`0, 50, 100, 250, 500 ms`), printing `[pct%] phase: step` lines until `outcome` becomes `"done"`, `"failed"`, or `"interrupted"`. Returns exit code `0` on `"done"` and `1` otherwise.
- **`--standalone`:** Cannot be combined with `--url`, and requires `--model <MODEL>`. Optionally accepts `--mode <MODE>` and `--ctx <N>`. Probes `macrdnad` via `macrdna-stat --json` if the mode requires HIP, binds an ephemeral loopback port (`127.0.0.1:0`), spawns a private `cinder-serve` process group pointing `CINDER_SCOPE_DIR` at the active Scope state directory, waits for `/health`, submits the job, waits for completion (implicitly enabling wait behavior), and terminates the ephemeral server cleanly on exit.
- **`SIGINT` / `SIGTERM`:** During `--wait` against an external server, sending `SIGINT` or `SIGTERM` dispatches `POST /scope/api/jobs/:id/cancel` and exits with `128 + sig`. In `--standalone` mode, the signal tears down the ephemeral `cinder-serve` process group (`SIGTERM` followed by `SIGKILL` fallback) and exits with `128 + sig`.

---

## Offline Jobs Architecture & Wire Contracts

`ScopeJobManager` enforces **single-flight** execution (`409 Conflict` if a job is already running) and persists every step transition into the SQLite `jobs` table. On server startup (`bind_engine`), `ScopeStore::recover_stale_jobs()` checks any row with `outcome = ""`; if its recorded `pid` is no longer alive (or matches the restarted process), the job is marked `outcome = "interrupted"`.

### `LearnState` and `JobBrief` Wire Schemas

`GET /scope/api/jobs` exposes:
- **`latest` (`LearnState`):**
  - Core fields: `kind` (`"learn" | "calibrate" | "lens-learn"`), `job`, `name`, `phase`, `progress` (`0.0..1.0`), `started`, `updated`, `eta` (epoch seconds or `null`), `warning`, `outcome` (`null` while running, else `"done" | "failed" | "interrupted"`), `error`, `seen`, `origin` (`"pi" | "cli"`), `window` (`"cinder"`), `pid`.
  - `steps`: array of `{"label", "status" ("pending"|"running"|"done"|"failed"|"skipped"), "summary", "detail", "n", "total", "started", "ended"}`.
  - `result`: job-specific outcome object (or `null`).
  - `learn`-specific fields: `description`, `supplied`, `corpus: {"stored": bool, "source": "corpus"|"own"|"write"}`.
  - `lens-learn`-specific fields: `source`, `fit: {"lens", "windows", "hit10"?, "logit_hit10"?}`.
- **`jobs` (`JobBrief[]`):** `job`, `kind`, `name`, `started`, `outcome`, `phase`, plus optional `steerable`, `calibration` (`default_dose`, `good`, `turns`), or `fit` (`lens`, `windows`, `hit10`, `logit_hit10`).

### Exclusive Engine Lease (`503` Pause) vs. Concurrent Chat

Offline jobs interact with live serving in two distinct modes:

1. **Exclusive Engine Lease (`ExclusiveLeaseRunner` / `run_exclusive_lease_task`):** Used by `jlens learn` (window harvesting + ridge evaluation) and `concept learn` (activation harvesting + reader-layer sweep). Once admitted, the server drains all queued generation/embedding/lookup requests, holds `engine_` exclusively, and rejects incoming requests on `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, `/v1/responses`, and `/scope/api/lookup` with **`503 Service Unavailable`** and the job's pause reason (e.g., `"cinder scope jlens learn is fitting ..."` or `"cinder scope concept learn '...' is measuring the model"`).
2. **Non-Exclusive Batched Generation (`InternalGenerateFn` / `run_internal_generate`):** Used by `concept learn` during corpus synthesis, generation edge probing, and calibration, as well as standalone `concept calibrate`. These stages submit `GenerateRequest` items through the server's normal batched queue (`queue_`), allowing external chat traffic to run concurrently with calibration.

### J-Lens Ridge Fitting & `resume.gram.bin`

1. **Corpus & Disjoint Split:** `load_corpus_train_heldout_windows` tokenizes either the bundled prose/code/dialogue corpus (`"default"`), a `.txt` file (`"txt"`), or a directory of `.txt`/`.md`/`.jsonl` files (`"dir"`), computes a deterministic 64-bit FNV-1a `corpus_hash`, and reserves a strictly disjoint tail slice for held-out evaluation before slicing `window_tokens`-sized training windows.
2. **Constant-Memory FP64 Gram Accumulation:** For each `(train_window, stride_phase)` pass, `DualGpuEngine::harvest_hidden_sequence` streams hidden states `[n_tokens, n_depth, d_model]` into `JlensGramAccumulator`, accumulating $G_l = \sum X_l^\top X_l$ and $C_l = \sum X_l^\top Y$ in FP64.
3. **Resumable Binary Checkpoints (`resume.gram.bin`):** After each window, `JlensGramAccumulator` writes an atomic binary checkpoint with header magic `"CJSG"` (version `1`), `n_layers`, `d_model`, `windows_done`, `corpus_hash`, `total_tokens`, and an FNV-1a `payload_fnv1a` checksum over `gram_` and `cross_`. Re-running `jlens learn` without `--fresh` resumes from the completed window count whenever `(n_layers, d_model, corpus_hash)` match.
4. **Accelerate Cholesky Ridge Solve & Edit-Band Selection:** `solve_ridge` solves $(G_l + \lambda I) J_l^\top = C_l$ via `dpotrf_` / `dpotrs_` (with `Accelerate`, escalating trace-scaled $\lambda$ across up to `7` attempts if near-singular), writes `jlens.safetensors` (`J_<l>`) + `meta.json`, evaluates held-out `hit10` vs. raw logit lens (and vs. previous active lens if present), and selects the contiguous middle-late `edit_band` (~25% of depth) maximizing held-out `hit@10`. Upon completion, `ScopeServer` automatically activates the newly fitted J-lens if `logit` was active (or updates the preferred lens).

### Concept Learning, Calibration & Name-Collision Guard

- **Name-Collision Guard:** Concepts (`checkpoints/<ckpt>/concepts/<name>`) and synthesized word vectors (`checkpoints/<ckpt>/words/<name>`) share a single steering namespace. `start_concept_learn` and `save_concept_artifacts` return `-EEXIST` (`409 Conflict`) if `words/<name>` exists, and `save_word_vectors` returns `-EEXIST` (`409 Conflict`) if `concepts/<name>` exists.
- **5-Step `concept learn` Pipeline:**
  1. `corpus`: Load `--corpus` (JSON `{"pairs": [{"prompt","positive","neutral"}]}` or directory with `corpus.json` / `positive.txt`+`neutral.txt`), stored `concepts/<name>/corpus.json`, or synthesize `6` contrastive pairs via `synthesize_concept_corpus`.
  2. `harvest`: Teacher-forced hidden harvesting over positive vs. neutral answers (`vectors.safetensors` containing unit-norm `layer_<l>` difference-of-means vectors and `layer_norms`).
  3. `reader sweep`: Sweeps candidate layers with `score_sequence` to find the layer with the largest positive-vs-neutral log-odds shift; halts early (`steerable: false`) if no measurable shift exists.
  4. `edge probe`: Runs greedy rollouts across ascending dose ladder `{0.25, 0.5, 1.0, 1.5, 2.0, 3.0}` to locate the highest coherent dose (`edge`) before repetition/collapse.
  5. `calibrate`: Runs `3` standardized 2-turn conversations (`6` turns per dose) at plain (`0.0`) and `{0.25, 0.5, 0.75, 1.0} * edge`, flags runaway replies (`>= 2x` plain length beyond 64 chars or degenerate loops), blind-grades non-runaway replies using a `GrammarConstraint` JSON schema (`{"style":0..3,"coherence":0..3,"useful":bool}`), selects `default_dose` (requiring `style >= 2 && coherence >= 2 && useful`), and atomically writes `calibration.json` (`version: 4`), `chats.json` (with `by_dose`), and `profile.json`.

---

## Multi-GPU & Model-Family Support

Cinder Scope integrates symmetrically across all `DualGpuEngine` execution modes (`single-metal`, `single-hip`, `single-cpu`, `single-cuda`, `layer-split`, `expert-split`, `prefill-decode`, `prefill-accel`, and `speculative`) and all supported model families:

- **Multi-GPU Modes:**
  - In `layer-split` and `prefill-accel`, `ScopeStepCapture` captures are collected independently on primary and secondary backends and merged via `merge_split_step_captures()`; `head_backend_for_step()` routes `collapse_hc_hidden()` and `project_hidden_to_logits()` to the owning tail/decode backend.
  - `score_sequence()` and `harvest_hidden_sequence()` run across all `ExecMode`s (for `speculative` and `prefill-decode`, the primary backend evaluates the full layer range; for `prefill-accel`, the secondary decode backend evaluates `[0, n_layers)`).
- **Dense & MoE Models:** Dense models (`llama`, `qwen2`, `qwen3`, `qwen35`) capture token stats, writes/reads, and lens snapshots; MoE models (`qwen35moe`, `qwen4exp`, `deepseek2`, `glm5_next`, `inkling2_loop`) additionally capture per-layer top-$K$ expert IDs and normalized shares into live `token` events, binary routing slabs, and SQLite expert tables.
- **4-Stream `mHC` (`qwen4exp`, `glm5_next`):** `hc_mult > 1` applies identical orthonormal removals and additive shifts to all `hc_mult` residual streams (`[hc_mult, d_model]`), and `collapse_hc_hidden()` collapses `residual_dim()` to `d_model` before J-lens transformation and logit projection.
- **Looped Depth Visits (`inkling2_loop`):** Scope depth indexes depth visits `0 .. n_visits(n_layers) - 1` across `ScopeModelRecord.n_layers`, `LensStepSpec`, `ScopeStepCapture`, J-lens matrices, and `layer-split` segment merges.
- **`PLE` / Engram Counterfactual Lookup:** Models where `ModelConfig::has_ple()` is true advertise `"lookup"` in `/scope/api/status` `caps`, support `--disable-lookup` in `cinder-infer`, and power two-pass on/off scoring via `POST /scope/api/lookup`.

---

## Storage Layout & Security Invariants

### Directory Layout

By default, Scope stores all state under `$CINDER_SCOPE_DIR` or `~/.cache/cinder/scope` (falling back to UID-scoped `/tmp/cinder-scope-<uid>` created with mode `0700` only if `HOME` is unset):

```text
$CINDER_SCOPE_DIR/
├── scope.sqlite3                         # SQLite WAL database (models, traces, token_totals, expert_*, lookup_cache, jobs)
├── scope.sqlite3-wal / -shm
├── serving.json                          # PID/model/URL written by `cinder scope switch`
├── cinder-serve.log                      # Log for `cinder scope switch`
├── cinder-serve-standalone-<pid>.log     # Log for ephemeral `--standalone` runs (unlinked on exit)
├── traces/
│   └── <sanitized_trace_id>_<fnv1a_64_hex(trace_id)>.routing.bin  # Little-endian uint16_t[n*L*k] ids + uint8_t[n*L*k] shares
└── checkpoints/
    └── <sanitized_checkpoint>/
        ├── lenses/<lens_name>/
        │   ├── jlens.safetensors
        │   ├── meta.json
        │   └── resume.gram.bin           # Atomic FP64 Gram checkpoint ("CJSG" v1)
        ├── concepts/<concept_name>/
        │   ├── vectors.safetensors
        │   ├── profile.json
        │   ├── corpus.json
        │   ├── calibration.json          # Schema version 4
        │   └── chats.json
        └── words/<word_name>/
            ├── vectors.safetensors
            └── word.json
```

### Security & Integrity Invariants

- **Loopback & Browser-Origin Enforcement:** `ScopeServer` checks `getpeername()` on every `/scope/api/*` request and every `X-Scope-Steer`/`X-Scope-Edit` inference request, rejecting non-loopback peers (anything outside `AF_UNIX`, `127.0.0.0/8`, `::1`, or IPv4-mapped `::ffff:127.0.0.0/8`) with `403 Forbidden`. All `/scope/*` routes (including `OPTIONS` preflight) are strictly isolated from `--cors-origin` / `$CINDER_CORS_ORIGIN` and enforce loopback `Host` validation (mitigating DNS rebinding), loopback `Origin` validation (when present), `Sec-Fetch-Site: cross-site` rejection, and duplicate `Host`/`Origin`/`Sec-Fetch-Site` header rejection (`400 Bad Request`). `cinder scope` CLI commands likewise reject non-loopback `--url` / `$CINDER_URL` targets.
- **No-Symlink & Shared-Temp Path Guards:** `ScopeStore` normalizes `root_dir`, rejects direct shared temp roots (`/tmp`, `/private/tmp`, `/var/tmp`, `/private/var/tmp`) with `-EACCES`, validates every directory component under shared temp roots via `open(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` + `fstat` + `fchmod(fd, 0700)`, and verifies `scope.sqlite3`, `scope.sqlite3-wal`, and `scope.sqlite3-shm` are regular files (and owned by the current UID when under shared temp roots) before opening. Path chains for trace routing slabs, concept artifacts, word vectors, and learned J-lenses are checked with `lstat` / `symlink_status`, and `delete_concept()` refuses to delete symlinks or nested subdirectories (`403 Forbidden`).
- **Strict Name & Relative-Path Validation:** Concept, word, and learned-lens names must satisfy `is_valid_steer_name()` (`[A-Za-z0-9._-]`, `1..128` characters, never `.` or `..`); `/scope/api/lens/use` enforces `is_safe_lens_name()`; routing slab reads/deletes require `is_safe_routing_rel()` (`traces/<single_filename>`).
- **Atomic File Commits:** Routing slabs, `jlens.safetensors`, `vectors.safetensors`, `resume.gram.bin`, `serving.json`, and JSON metadata files are written to `.tmp` staging files and committed via `fs::rename` (with `.tmp` cleanup on failure).
