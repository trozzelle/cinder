# Security Policy

## Supported Versions

Cinder is currently in pre-1.0 development. Security fixes are applied to the `main` branch and the latest tagged release (`0.2.x`).

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately using **GitHub Security Advisories** (**Security** → **Advisories** → **Report a vulnerability** on this repository).

Please include:

- A clear description of the issue and potential impact.
- Reproduction steps, proof-of-concept request/command, or affected file/function.
- macOS version, Apple Silicon model, and whether an R9700 eGPU / `macrdna` is involved.

We aim to acknowledge reports within 72 hours and coordinate a fix and advisory before public disclosure.

## Security Model & Hardening Boundaries

Cinder runs entirely in userspace with macOS **System Integrity Protection (SIP) enabled**. Understanding its trust boundaries helps you deploy it safely:

### 1. External `macrdna` Daemon Boundary
- Cinder does not ship or manage the AMD RDNA driver or `macrdnad` daemon directly; all PCIe transport, `TinyGPU.app` verification, lockfile hardening, and `macrdnad` Unix-socket peer authentication (`getpeereid()`, `0600` socket) live in [`trozzelle/macrdna`](https://github.com/trozzelle/macrdna).
- Cinder communicates with `macrdnad` indirectly via `macrdna-stat --socket <sock> --json` and `libamdhip64.dylib` using `$MACRDNA_SOCKET` (falling back to legacy `$CINDER_SOCKET`, then `/tmp/macrdnad.sock`). On shared multi-user macOS hosts, configure `MACRDNA_SOCKET` inside a user-private `0700` directory (for example `$HOME/.cache/macrdna/macrdnad.sock`) so another local account cannot pre-occupy `/tmp/macrdnad.sock`.

### 2. `cinder-serve` & Multi-Model Router (`cinder serve --router`)
- **Loopback default:** Both `cinder-serve` and `cinder serve --router` listen on `127.0.0.1:18080` by default.
- **API key authentication:** Enable `--api-key <secret>` or export `CINDER_API_KEY` (preferred, so secrets do not appear in `ps` process listings) whenever exposing `cinder-serve` or the router beyond loopback. Requests must present a matching key via `Authorization: Bearer <key>` or `X-Api-Key: <key>` (verified in constant time); `/health` and CORS `OPTIONS` preflights remain public. Both servers log a startup warning if `--host` is non-loopback without an API key configured.
- **Browser-origin & DNS rebinding protection:** Wildcard CORS (`*`) is disabled by default. Only loopback browser origins are allowed unless explicitly configured via `--cors-origin` / `$CINDER_CORS_ORIGIN`. Loopback listeners reject non-loopback `Host` headers (mitigating DNS rebinding), block cross-origin/cross-site browser `POST` requests without explicit CORS opt-in, cap request bodies at 64 MiB (in both `cinder-serve` and `cinder serve --router` to accommodate base64 images and PDFs), and reject duplicate `Host`, `Origin`, `Sec-Fetch-Site`, `Authorization`, `X-Api-Key`, or `Content-Length` headers (`400 Bad Request`). Ollama `/api/*` routes enforce the same API key, CORS, and DNS-rebinding policy as `/v1/*`.
- **Router subprocess & config isolation:** Each supervised `cinder-serve` child binds exclusively to `127.0.0.1:0` in its own process group (`setpgid`), authenticates with a fresh per-child random bearer token passed via `CINDER_API_KEY` (never exposed to external clients, with `CINDER_CORS_ORIGIN` scrubbed from child environments), publishes its ephemeral port through an atomic `0600` `--port-file` inside a `0700` runtime directory, and opens log files with `O_NOFOLLOW`. `router.toml` enforces a 1 MiB input cap, bounded dotted-key nesting (`<= 16`), NUL/control-character rejection, and blocks router-owned or placement flags in `extra_args`.
- **Persistent SSD prefix cache (opt-in):** Disabled by default (`--prefix-cache-disk-mb 0`). When enabled, `.cpx` files store exact prompt and generated token IDs alongside KV/recurrent model state under `~/.cache/cinder/prefix-cache` (or `$CINDER_PREFIX_CACHE_DIR` / `--prefix-cache-dir`), so treat that directory as sensitive as the prompts themselves. Directories are created `0700` and files `0600`; paths are opened with `O_NOFOLLOW` (symlinks are rejected), and directory and file owner UID is verified before use. Files that fail integrity checks are purged. To disable, leave `--prefix-cache-disk-mb` at `0` (or omit `prefix_cache_disk_mb` in `router.toml`, or set `prefix_cache_disk = false` on individual models); to purge, stop the server and run `rm -rf ~/.cache/cinder/prefix-cache`.
- **Multimodal vision & remote URL ingestion:** Remote `http(s)://` image URLs are disabled by default; enabling `--allow-image-urls` (or `allow_image_urls = true` in `router.toml`) resolves target hosts and blocks private, loopback, and link-local IP addresses (SSRF guard, re-checked across at most 5 redirects). Decoded images and rasterized PDF pages are capped at 64 megapixels aggregate per request, and CLI `--image` / `/image` files are limited to 32 MiB.

### 3. Cinder Scope (`/scope/api/*` & `X-Scope-*`)
- **Strict loopback & origin isolation:** `/scope/api/*`, `X-Scope-Steer`, and `X-Scope-Edit` require a loopback peer (`getpeername()`), loopback `Host`, loopback `Origin` (when present), and non-`cross-site` `Sec-Fetch-Site`, and are always isolated from `--cors-origin`.
- **Storage hardening:** Scope state defaults to `~/.cache/cinder/scope` (falling back to UID-scoped `/tmp/cinder-scope-<uid>` created `0700` when `$HOME` is unset). Shared temp roots (`/tmp`, `/private/tmp`, `/var/tmp`, `/private/var/tmp`) are rejected outright; directory chains under shared temp paths are verified with `O_NOFOLLOW | O_DIRECTORY` + `fstat` + `fchmod(fd, 0700)`; and `scope.sqlite3`, `scope.sqlite3-wal`, and `scope.sqlite3-shm` are verified as regular files (and owned by the current UID when under shared temp roots) before opening.

### 4. Operational Note on `TinyGPU.app`
- Never modify, re-sign, or fork `TinyGPU.app`, and never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` kernel panic risk). Restarting `macrdnad` via `macrdna` is safe.
