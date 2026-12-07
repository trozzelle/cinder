# Security Policy

## Supported Versions

Cinder is currently in pre-1.0 development. Security fixes are applied to the `main` branch and the latest tagged release (`0.1.x`).

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately using **GitHub Security Advisories** (**Security** → **Advisories** → **Report a vulnerability** on this repository).

Please include:

- A clear description of the issue and potential impact.
- Reproduction steps, proof-of-concept request/command, or affected file/function.
- macOS version, Apple Silicon model, and whether an R9700 eGPU / `cinderd` is involved.

We aim to acknowledge reports within 72 hours and coordinate a fix and advisory before public disclosure.

## Security Model & Hardening Boundaries

Cinder runs entirely in userspace with macOS **System Integrity Protection (SIP) enabled**. Understanding its trust boundaries helps you deploy it safely:

### 1. `cinderd` Userspace GPU Daemon
- **Single-GPU lockfile:** `cinderd` acquires an exclusive `flock` on `$CINDER_LOCK_PATH` (default `~/.cache/cinder/cinderd.lock` inside a `0700` directory, falling back to `/tmp/cinderd-<uid>.lock`) using `O_CLOEXEC | O_NOFOLLOW` and verifying regular-file + `st_nlink == 1` + `geteuid()` ownership before opening the hardware bridge.
- **Client socket authentication:** `cinderd` creates its Unix domain socket (default `/tmp/cinderd.sock`) under a serialized `umask(0077)` (`0600`), refuses to unlink non-sockets or sockets owned by another UID, enforces same-UID peer authentication via `getpeereid()` on every accepted connection, and caps concurrent clients (`CINDERD_MAX_CONNS = 128`).
- **Multi-user macOS hosts:** On shared multi-user systems, set `CINDER_SOCKET` to a path inside a user-private `0700` directory (for example `$HOME/.cache/cinder/cinderd.sock`) so another local account cannot pre-occupy `/tmp/cinderd.sock`.

### 2. `cinder-serve` HTTP / SSE Inference Server
- **Loopback default:** `cinder-serve` listens on `127.0.0.1:18080` by default.
- **API key authentication:** Enable `--api-key <secret>` or export `CINDER_API_KEY` (preferred, so secrets do not appear in `ps` process listings) whenever exposing `cinder-serve` beyond loopback. Requests must present a matching key via `Authorization: Bearer <key>` or `X-Api-Key: <key>` (verified in constant time); `/health` and CORS `OPTIONS` preflights remain public. `cinder-serve` logs a startup warning if `--host` is non-loopback without an API key configured.
- **Browser-origin & DNS rebinding protection:** Wildcard CORS (`*`) is disabled by default. Only loopback browser origins are allowed unless explicitly configured via `--cors-origin` / `$CINDER_CORS_ORIGIN`. Loopback listeners reject non-loopback `Host` headers (mitigating DNS rebinding), block cross-origin/cross-site browser `POST` requests without explicit CORS opt-in, and reject duplicate `Host`, `Origin`, or `Sec-Fetch-Site` headers (`400 Bad Request`).

### 3. Cinder Scope (`/scope/api/*` & `X-Scope-*`)
- **Strict loopback & origin isolation:** `/scope/api/*`, `X-Scope-Steer`, and `X-Scope-Edit` require a loopback peer (`getpeername()`), loopback `Host`, loopback `Origin` (when present), and non-`cross-site` `Sec-Fetch-Site`, and are always isolated from `--cors-origin`.
- **Storage hardening:** Scope state defaults to `~/.cache/cinder/scope` (falling back to UID-scoped `/tmp/cinder-scope-<uid>` created `0700` when `$HOME` is unset). Shared temp roots (`/tmp`, `/private/tmp`, `/var/tmp`, `/private/var/tmp`) are rejected outright; directory chains under shared temp paths are verified with `O_NOFOLLOW | O_DIRECTORY` + `fstat` + `fchmod(fd, 0700)`; and `scope.sqlite3`, `scope.sqlite3-wal`, and `scope.sqlite3-shm` are verified as regular files (and owned by the current UID when under shared temp roots) before opening.

### 4. Unmodified Apple-Signed `TinyGPU.app` Transport
- Cinder never modifies, re-signs, or forks `TinyGPU.app`. `./install.sh` verifies both a pinned SHA-256 digest of `TinyGPU.zip` and Apple's code signature (`codesign --verify --deep --strict` + `TeamIdentifier=9YG3G8543N`) prior to installation.
- **Operational note:** Never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` kernel panic risk). Restarting `cinderd` is safe.
