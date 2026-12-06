#!/usr/bin/env bash
#
# scripts/cinder-service.sh — repo-local helper; `cinder service` is the primary
# user-facing command. Installs and manage macOS launchd LaunchAgents for:
#   - com.cinder.cinderd     (zero-SIP AMD RDNA 4 userspace GPU daemon)
#   - com.cinder.loom-serve  (optional local loom-serve HTTP inference server)
#   - com.cinder.dock-agent  (optional Negent Dockr ESP32 telemetry publisher;
#                             installed only when --dock-host is given)

set -euo pipefail
shopt -u patsub_replacement 2>/dev/null || true
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AGENTS_DIR="$HOME/Library/LaunchAgents"
LOGS_DIR="$HOME/Library/Logs/Cinder"
UID_NUM="$(id -u)"

LABEL_CINDERD="com.cinder.cinderd"
LABEL_LOOM="com.cinder.loom-serve"
LABEL_DOCK="com.cinder.dock-agent"
SERVICES_UP=("$LABEL_CINDERD" "$LABEL_LOOM" "$LABEL_DOCK")
SERVICES_DOWN=("$LABEL_DOCK" "$LABEL_LOOM" "$LABEL_CINDERD")

SOCK="${CINDER_SOCKET:-/tmp/cinderd.sock}"
SLABS="8"
MAX_SLABS="16"
SLAB_MIB="64"

ENABLE_LOOM=1
LOOM_MODEL=""
LOOM_PRESET="chat-r9700"
LOOM_LISTEN="127.0.0.1:18080"
LOOM_POOL_BACKING="fixed"
LOOM_SPIN_NS="4294967295"

ENABLE_DOCK=0
DOCK_HOST=""
DOCK_FALLBACK_HOST=""
DOCK_INTERVAL="2"
DOCK_VOLUME=""

usage() {
  cat <<EOF
Usage: $0 <command> [options]

Commands:
  install    Write LaunchAgent plists and bootstrap services
  uninstall  Bootout and remove Cinder LaunchAgent plists
  start      Start installed Cinder LaunchAgents
  stop       Stop installed Cinder LaunchAgents
  restart    Restart installed Cinder LaunchAgents
  status     Show launchd status, cinder-stat summary, and loom-serve health
  logs       Tail recent logs from $LOGS_DIR

Install options:
  --socket PATH              cinderd Unix socket (default: $SOCK)
  --slabs N                  Initial DART slabs (default: $SLABS)
  --max-slabs M              Max dynamic DART slabs (default: $MAX_SLABS)
  --slab-mib S               Slab size in MiB (default: $SLAB_MIB)
  --model PATH               Model card directory for loom-serve
  --preset NAME              loom-serve preset (default: $LOOM_PRESET)
  --listen ADDR              loom-serve listen host:port (default: $LOOM_LISTEN)
  --no-loom                  Install cinderd without com.cinder.loom-serve
  --dock-host URL            Primary Negent Dockr URL; installs com.cinder.dock-agent
                             (omitted by default: no dock-agent)
  --dock-fallback-host URL   Fallback Negent Dockr URL (e.g. http://192.0.2.10)
  --dock-interval SEC        Telemetry push interval (default: $DOCK_INTERVAL)
  --dock-volume PATH         Specific /Volumes/<name> mount to report
  --no-dock                  Do not install com.cinder.dock-agent (default)
EOF
}

die() { printf 'cinder-service: error: %s\n' "$*" >&2; exit 1; }

require_arg() {
  local opt="$1"
  local argc="$2"
  [[ "$argc" -ge 2 ]] || die "$opt requires a value"
}

find_python3() {
  local cand
  for cand in "${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin/python3}" /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      printf '%s' "$cand"
      return 0
    fi
  done
  if cand="$(command -v python3 2>/dev/null)" && [[ -x "$cand" ]]; then
    printf '%s' "$cand"
    return 0
  fi
  return 1
}

listen_to_client_url() {
  local listen="$1"
  case "$listen" in
    0.0.0.0:*) printf 'http://127.0.0.1:%s' "${listen#0.0.0.0:}" ;;
    '[::]:'*)  printf 'http://127.0.0.1:%s' "${listen#"[::]:"}" ;;
    :*)        printf 'http://127.0.0.1:%s' "${listen#:}" ;;
    *)         printf 'http://%s' "$listen" ;;
  esac
}

xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"
  s="${s//</&lt;}"
  s="${s//>/&gt;}"
  printf '%s' "$s"
}

plist_path() { printf '%s/%s.plist' "$AGENTS_DIR" "$1"; }

bootout_label() {
  local label="$1"
  local plist i
  plist="$(plist_path "$label")"
  launchctl bootout "gui/$UID_NUM/$label" 2>/dev/null || true
  if [[ -f "$plist" ]]; then
    launchctl bootout "gui/$UID_NUM" "$plist" 2>/dev/null || true
  fi
  for ((i = 0; i < 60; i++)); do
    if ! launchctl print "gui/$UID_NUM/$label" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  echo "cinder-service: warning: $label still loaded after 30s" >&2
}

remove_label() {
  bootout_label "$1"
  rm -f "$(plist_path "$1")"
}

bootstrap_label() {
  local label="$1"
  local plist
  plist="$(plist_path "$label")"
  [[ -f "$plist" ]] || return 0
  bootout_label "$label"
  launchctl bootstrap "gui/$UID_NUM" "$plist"
}

# write_plist <label> <process_type> <exit_timeout> <log_path> [KEY=VAL ...] -- <arg0> [arg1 ...]
write_plist() {
  local label="$1"
  local process_type="$2"
  local exit_timeout="$3"
  local log_path="$4"
  shift 4

  local env_pairs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    env_pairs+=("$1")
    shift
  done
  [[ "${1:-}" == "--" ]] || die "write_plist: missing -- separator"
  shift

  local plist arg pair k v
  plist="$(plist_path "$label")"

  {
    cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$(xml_escape "$label")</string>
	<key>ProgramArguments</key>
	<array>
EOF
    for arg in "$@"; do
      printf '\t\t<string>%s</string>\n' "$(xml_escape "$arg")"
    done
    cat <<EOF
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>$(xml_escape "${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")</string>
EOF
    if [[ ${#env_pairs[@]} -gt 0 ]]; then
      for pair in "${env_pairs[@]}"; do
        k="${pair%%=*}"
        v="${pair#*=}"
        printf '\t\t<key>%s</key>\n\t\t<string>%s</string>\n' "$(xml_escape "$k")" "$(xml_escape "$v")"
      done
    fi
    cat <<EOF
	</dict>
	<key>WorkingDirectory</key>
	<string>$(xml_escape "$ROOT")</string>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
	<key>ThrottleInterval</key>
	<integer>10</integer>
EOF
    if [[ -n "$exit_timeout" ]]; then
      printf '\t<key>ExitTimeOut</key>\n\t<integer>%s</integer>\n' "$(xml_escape "$exit_timeout")"
    fi
    cat <<EOF
	<key>ProcessType</key>
	<string>$(xml_escape "$process_type")</string>
	<key>StandardOutPath</key>
	<string>$(xml_escape "$log_path")</string>
	<key>StandardErrorPath</key>
	<string>$(xml_escape "$log_path")</string>
</dict>
</plist>
EOF
  } >"$plist"
}

cmd="${1:-}"
if [[ -z "$cmd" || "$cmd" == "-h" || "$cmd" == "--help" ]]; then
  usage
  exit 0
fi
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --socket) require_arg "$1" $#; SOCK="$2"; shift 2 ;;
    --slabs) require_arg "$1" $#; SLABS="$2"; shift 2 ;;
    --max-slabs) require_arg "$1" $#; MAX_SLABS="$2"; shift 2 ;;
    --slab-mib) require_arg "$1" $#; SLAB_MIB="$2"; shift 2 ;;
    --model) require_arg "$1" $#; LOOM_MODEL="$2"; shift 2 ;;
    --preset) require_arg "$1" $#; LOOM_PRESET="$2"; shift 2 ;;
    --listen) require_arg "$1" $#; LOOM_LISTEN="$2"; shift 2 ;;
    --no-loom) ENABLE_LOOM=0; shift ;;
    --dock-host) require_arg "$1" $#; DOCK_HOST="$2"; ENABLE_DOCK=1; shift 2 ;;
    --dock-fallback-host) require_arg "$1" $#; DOCK_FALLBACK_HOST="$2"; shift 2 ;;
    --dock-interval) require_arg "$1" $#; DOCK_INTERVAL="$2"; shift 2 ;;
    --dock-volume) require_arg "$1" $#; DOCK_VOLUME="$2"; shift 2 ;;
    --no-dock) ENABLE_DOCK=0; shift ;;
    *) die "unknown option: $1" ;;
  esac
done

case "$cmd" in
  install)
    [[ -x "$ROOT/build/cinderd" ]] || die "$ROOT/build/cinderd not built (run: make cinderd cinder-stat)"
    [[ -x "$ROOT/build/cinder-stat" ]] || die "$ROOT/build/cinder-stat not built (run: make cinder-stat)"
    if (( ENABLE_LOOM )); then
      [[ -n "$LOOM_MODEL" ]] || die "--model PATH is required unless --no-loom is set"
      [[ -d "$LOOM_MODEL" ]] || die "--model directory does not exist: $LOOM_MODEL"
      LOOM_MODEL="$(cd "$LOOM_MODEL" && pwd)"
      [[ -x "$ROOT/third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve/loom-serve" ]] ||
        die "loom-serve not built (run: make loom-serve)"
    fi
    DOCK_PYTHON=""
    if (( ENABLE_DOCK )); then
      [[ -f "$ROOT/tools/cinder_dock_agent.py" ]] || die "missing $ROOT/tools/cinder_dock_agent.py"
      DOCK_PYTHON="$(find_python3)" || die "python3 not found (required for com.cinder.dock-agent)"
    fi

    mkdir -p "$AGENTS_DIR" "$LOGS_DIR"

    for lbl in "${SERVICES_DOWN[@]}"; do
      bootout_label "$lbl"
    done

    cinderd_env=()
    if [[ -n "${CINDER_TINYGPU_APP:-}" ]]; then
      cinderd_env+=("CINDER_TINYGPU_APP=$CINDER_TINYGPU_APP")
    fi
    write_plist "$LABEL_CINDERD" "Interactive" "30" "$LOGS_DIR/cinderd.log" \
      ${cinderd_env[@]+"${cinderd_env[@]}"} -- \
      "$ROOT/build/cinderd" \
      --socket "$SOCK" \
      --slabs "$SLABS" \
      --max-slabs "$MAX_SLABS" \
      --slab-mib "$SLAB_MIB"
    echo "Wrote $(plist_path "$LABEL_CINDERD")"
    bootstrap_label "$LABEL_CINDERD"

    if (( ENABLE_LOOM )); then
      write_plist "$LABEL_LOOM" "Interactive" "30" "$LOGS_DIR/loom-serve.log" \
        "CINDER_SOCKET=$SOCK" -- \
        "$ROOT/scripts/run-loom-serve.sh" \
        "--model=$LOOM_MODEL" \
        "--preset=$LOOM_PRESET" \
        "--device=amdgpu://?completion_spin_ns=${LOOM_SPIN_NS}" \
        "--pool_backing=$LOOM_POOL_BACKING" \
        "--listen=$LOOM_LISTEN"
      echo "Wrote $(plist_path "$LABEL_LOOM")"
      bootstrap_label "$LABEL_LOOM"
    else
      remove_label "$LABEL_LOOM"
    fi

    if (( ENABLE_DOCK )); then
      dock_loom_url=""
      if (( ENABLE_LOOM )); then
        dock_loom_url="$(listen_to_client_url "$LOOM_LISTEN")"
      fi
      dock_args=(
        "$DOCK_PYTHON"
        "$ROOT/tools/cinder_dock_agent.py"
        --host "$DOCK_HOST"
      )
      if [[ -n "$DOCK_FALLBACK_HOST" ]]; then
        dock_args+=(--fallback-host "$DOCK_FALLBACK_HOST")
      fi
      if [[ -n "$DOCK_VOLUME" ]]; then
        dock_args+=(--volume "$DOCK_VOLUME")
      fi
      dock_args+=(
        --socket "$SOCK"
        --cinder-stat "$ROOT/build/cinder-stat"
        --loom-url "$dock_loom_url"
        --interval "$DOCK_INTERVAL"
      )
      write_plist "$LABEL_DOCK" "Background" "10" "$LOGS_DIR/dock-agent.log" \
        "PYTHONUNBUFFERED=1" -- "${dock_args[@]}"
      echo "Wrote $(plist_path "$LABEL_DOCK")"
      bootstrap_label "$LABEL_DOCK"
    else
      remove_label "$LABEL_DOCK"
    fi
    ;;

  uninstall)
    for lbl in "${SERVICES_DOWN[@]}"; do
      remove_label "$lbl"
      echo "Removed $lbl"
    done
    ;;

  start)
    for lbl in "${SERVICES_UP[@]}"; do
      if [[ -f "$(plist_path "$lbl")" ]]; then
        bootstrap_label "$lbl"
        echo "Started $lbl"
      fi
    done
    ;;

  stop)
    for lbl in "${SERVICES_DOWN[@]}"; do
      bootout_label "$lbl"
      echo "Stopped $lbl"
    done
    ;;

  restart)
    for lbl in "${SERVICES_DOWN[@]}"; do
      bootout_label "$lbl"
    done
    sleep 1
    for lbl in "${SERVICES_UP[@]}"; do
      if [[ -f "$(plist_path "$lbl")" ]]; then
        bootstrap_label "$lbl"
        echo "Restarted $lbl"
      fi
    done
    ;;

  status)
    echo "=== launchd services ==="
    for lbl in "${SERVICES_UP[@]}"; do
      if print_out="$(launchctl print "gui/$UID_NUM/$lbl" 2>/dev/null)"; then
        pid="$(awk '/pid = / && !done {print $3; done=1}' <<<"$print_out")"
        state="$(awk '/state = / && !done {print $3; done=1}' <<<"$print_out")"
        printf '  %-24s state=%-10s pid=%s\n' "$lbl" "${state:-unknown}" "${pid:--}"
      elif [[ -f "$(plist_path "$lbl")" ]]; then
        printf '  %-24s installed (stopped)\n' "$lbl"
      else
        printf '  %-24s not installed\n' "$lbl"
      fi
    done
    echo "=== cinder-stat ==="
    if [[ -x "$ROOT/build/cinder-stat" ]]; then
      "$ROOT/build/cinder-stat" --socket "$SOCK" || true
    fi
    if [[ ! -f "$(plist_path "$LABEL_LOOM")" ]]; then
      echo "=== loom-serve ==="
      echo "  not installed"
    else
      loom_listen="$LOOM_LISTEN"
      installed_listen="$(sed -n 's|.*<string>--listen=\(.*\)</string>.*|\1|p' "$(plist_path "$LABEL_LOOM")" | head -n 1)"
      [[ -z "$installed_listen" ]] || loom_listen="$installed_listen"
      loom_url="$(listen_to_client_url "$loom_listen")"
      echo "=== loom-serve ($loom_url) ==="
      if loom_json="$(curl -fsS -m 2 "${loom_url}/v1/status" 2>/dev/null)"; then
        if pybin="$(find_python3)"; then
          printf '%s\n' "$loom_json" | "$pybin" -c '
import json, sys
try:
    d = json.load(sys.stdin)
    ms = d.get("data", [])
    if not isinstance(ms, list):
        raise TypeError("unexpected data field")
    summary = [
        (
            m.get("id"),
            (m.get("loom") or {}).get("registration"),
            ((m.get("loom") or {}).get("status") or {}).get("phase"),
        )
        for m in ms
        if isinstance(m, dict)
    ]
    print("  ready models:", summary)
except (ValueError, KeyError, TypeError, AttributeError):
    print("  unexpected response")
'
        else
          echo "  reachable (python3 unavailable to parse JSON)"
        fi
      else
        echo "  unreachable"
      fi
    fi
    ;;

  logs)
    tail -n 40 "$LOGS_DIR"/*.log 2>/dev/null || echo "No logs in $LOGS_DIR yet"
    ;;

  *)
    usage
    exit 2
    ;;
esac
