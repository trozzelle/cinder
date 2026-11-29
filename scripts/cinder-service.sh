#!/usr/bin/env bash
#
# scripts/cinder-service.sh — install and manage macOS launchd LaunchAgents for:
#   - com.cinder.cinderd     (zero-SIP AMD RDNA 4 userspace GPU daemon)
#   - com.cinder.loom-serve  (optional local loom-serve HTTP inference server)
#   - com.cinder.dock-agent  (optional Negent Dockr ESP32 telemetry publisher)

set -euo pipefail
export PATH="/opt/homebrew/bin:$PATH"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AGENTS_DIR="$HOME/Library/LaunchAgents"
LOGS_DIR="$HOME/Library/Logs/Cinder"
UID_NUM="$(id -u)"

LABEL_CINDERD="com.cinder.cinderd"
LABEL_LOOM="com.cinder.loom-serve"
LABEL_DOCK="com.cinder.dock-agent"

SOCK="/tmp/cinderd.sock"
SLABS="8"
MAX_SLABS="16"
SLAB_MIB="64"

ENABLE_LOOM=1
LOOM_MODEL=""
LOOM_PRESET="chat-r9700"
LOOM_LISTEN="127.0.0.1:18080"
LOOM_POOL_BACKING="fixed"
LOOM_SPIN_NS="4294967295"

ENABLE_DOCK=1
DOCK_HOST="http://negent-dockr.local"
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
  --dock-host URL            Primary Negent Dockr URL (default: $DOCK_HOST)
  --dock-fallback-host URL   Fallback Negent Dockr URL (e.g. http://192.168.0.182)
  --dock-interval SEC        Telemetry push interval (default: $DOCK_INTERVAL)
  --dock-volume PATH         Specific /Volumes/<name> mount to report
  --no-dock                  Do not install com.cinder.dock-agent
EOF
}

die() { printf 'cinder-service: error: %s\n' "$*" >&2; exit 1; }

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
  local plist
  plist="$(plist_path "$label")"
  launchctl bootout "gui/$UID_NUM/$label" 2>/dev/null || true
  if [[ -f "$plist" ]]; then
    launchctl bootout "gui/$UID_NUM" "$plist" 2>/dev/null || true
  fi
}

bootstrap_label() {
  local label="$1"
  local plist
  plist="$(plist_path "$label")"
  [[ -f "$plist" ]] || return 0
  bootout_label "$label"
  launchctl bootstrap "gui/$UID_NUM" "$plist"
  launchctl kickstart -k "gui/$UID_NUM/$label" 2>/dev/null || true
}

write_cinderd_plist() {
  local plist
  plist="$(plist_path "$LABEL_CINDERD")"
  cat >"$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$(xml_escape "$LABEL_CINDERD")</string>
	<key>ProgramArguments</key>
	<array>
		<string>$(xml_escape "$ROOT/build/cinderd")</string>
		<string>--socket</string>
		<string>$(xml_escape "$SOCK")</string>
		<string>--slabs</string>
		<string>$(xml_escape "$SLABS")</string>
		<string>--max-slabs</string>
		<string>$(xml_escape "$MAX_SLABS")</string>
		<string>--slab-mib</string>
		<string>$(xml_escape "$SLAB_MIB")</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
	</dict>
	<key>WorkingDirectory</key>
	<string>$(xml_escape "$ROOT")</string>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>ExitTimeOut</key>
	<integer>30</integer>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>StandardOutPath</key>
	<string>$(xml_escape "$LOGS_DIR/cinderd.log")</string>
	<key>StandardErrorPath</key>
	<string>$(xml_escape "$LOGS_DIR/cinderd.log")</string>
</dict>
</plist>
EOF
}

write_loom_plist() {
  local plist
  plist="$(plist_path "$LABEL_LOOM")"
  local dev_uri="amdgpu://?completion_spin_ns=${LOOM_SPIN_NS}"
  cat >"$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$(xml_escape "$LABEL_LOOM")</string>
	<key>ProgramArguments</key>
	<array>
		<string>$(xml_escape "$ROOT/scripts/run-loom-serve.sh")</string>
		<string>--model=$(xml_escape "$LOOM_MODEL")</string>
		<string>--preset=$(xml_escape "$LOOM_PRESET")</string>
		<string>--device=$(xml_escape "$dev_uri")</string>
		<string>--pool_backing=$(xml_escape "$LOOM_POOL_BACKING")</string>
		<string>--listen=$(xml_escape "$LOOM_LISTEN")</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>CINDER_SOCKET</key>
		<string>$(xml_escape "$SOCK")</string>
		<key>PATH</key>
		<string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
	</dict>
	<key>WorkingDirectory</key>
	<string>$(xml_escape "$ROOT")</string>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>ExitTimeOut</key>
	<integer>30</integer>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>StandardOutPath</key>
	<string>$(xml_escape "$LOGS_DIR/loom-serve.log")</string>
	<key>StandardErrorPath</key>
	<string>$(xml_escape "$LOGS_DIR/loom-serve.log")</string>
</dict>
</plist>
EOF
}

write_dock_plist() {
  local plist
  plist="$(plist_path "$LABEL_DOCK")"
  local pybin
  pybin="$(command -v python3)"
  local extra_args=""
  if [[ -n "$DOCK_FALLBACK_HOST" ]]; then
    extra_args+=$'\t\t<string>--fallback-host</string>\n\t\t<string>'"$(xml_escape "$DOCK_FALLBACK_HOST")"$'</string>\n'
  fi
  if [[ -n "$DOCK_VOLUME" ]]; then
    extra_args+=$'\t\t<string>--volume</string>\n\t\t<string>'"$(xml_escape "$DOCK_VOLUME")"$'</string>\n'
  fi
  local loom_url="http://${LOOM_LISTEN}"
  cat >"$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$(xml_escape "$LABEL_DOCK")</string>
	<key>ProgramArguments</key>
	<array>
		<string>$(xml_escape "$pybin")</string>
		<string>$(xml_escape "$ROOT/tools/cinder_dock_agent.py")</string>
		<string>--host</string>
		<string>$(xml_escape "$DOCK_HOST")</string>
${extra_args}		<string>--socket</string>
		<string>$(xml_escape "$SOCK")</string>
		<string>--cinder-stat</string>
		<string>$(xml_escape "$ROOT/build/cinder-stat")</string>
		<string>--loom-url</string>
		<string>$(xml_escape "$loom_url")</string>
		<string>--interval</string>
		<string>$(xml_escape "$DOCK_INTERVAL")</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
		<key>PYTHONUNBUFFERED</key>
		<string>1</string>
	</dict>
	<key>WorkingDirectory</key>
	<string>$(xml_escape "$ROOT")</string>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>ProcessType</key>
	<string>Background</string>
	<key>StandardOutPath</key>
	<string>$(xml_escape "$LOGS_DIR/dock-agent.log")</string>
	<key>StandardErrorPath</key>
	<string>$(xml_escape "$LOGS_DIR/dock-agent.log")</string>
</dict>
</plist>
EOF
}

cmd="${1:-}"
if [[ -z "$cmd" || "$cmd" == "-h" || "$cmd" == "--help" ]]; then
  usage
  exit 0
fi
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --socket) SOCK="$2"; shift 2 ;;
    --slabs) SLABS="$2"; shift 2 ;;
    --max-slabs) MAX_SLABS="$2"; shift 2 ;;
    --slab-mib) SLAB_MIB="$2"; shift 2 ;;
    --model) LOOM_MODEL="$2"; shift 2 ;;
    --preset) LOOM_PRESET="$2"; shift 2 ;;
    --listen) LOOM_LISTEN="$2"; shift 2 ;;
    --no-loom) ENABLE_LOOM=0; shift ;;
    --dock-host) DOCK_HOST="$2"; shift 2 ;;
    --dock-fallback-host) DOCK_FALLBACK_HOST="$2"; shift 2 ;;
    --dock-interval) DOCK_INTERVAL="$2"; shift 2 ;;
    --dock-volume) DOCK_VOLUME="$2"; shift 2 ;;
    --no-dock) ENABLE_DOCK=0; shift ;;
    *) die "unknown option: $1" ;;
  esac
done

case "$cmd" in
  install)
    [[ -x "$ROOT/build/cinderd" ]] || die "$ROOT/build/cinderd not built (run: make cinderd cinder-stat)"
    [[ -x "$ROOT/build/cinder-stat" ]] || die "$ROOT/build/cinder-stat not built (run: make cinder-stat)"
    mkdir -p "$AGENTS_DIR" "$LOGS_DIR"

    write_cinderd_plist
    echo "Wrote $(plist_path "$LABEL_CINDERD")"
    bootstrap_label "$LABEL_CINDERD"

    if (( ENABLE_LOOM )); then
      [[ -n "$LOOM_MODEL" ]] || die "--model PATH is required unless --no-loom is set"
      [[ -x "$ROOT/third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve/loom-serve" ]] ||
        die "loom-serve not built (run: make loom-serve)"
      write_loom_plist
      echo "Wrote $(plist_path "$LABEL_LOOM")"
      bootstrap_label "$LABEL_LOOM"
    else
      bootout_label "$LABEL_LOOM"
      rm -f "$(plist_path "$LABEL_LOOM")"
    fi

    if (( ENABLE_DOCK )); then
      [[ -f "$ROOT/tools/cinder_dock_agent.py" ]] || die "missing $ROOT/tools/cinder_dock_agent.py"
      write_dock_plist
      echo "Wrote $(plist_path "$LABEL_DOCK")"
      bootstrap_label "$LABEL_DOCK"
    else
      bootout_label "$LABEL_DOCK"
      rm -f "$(plist_path "$LABEL_DOCK")"
    fi
    ;;

  uninstall)
    for lbl in "$LABEL_DOCK" "$LABEL_LOOM" "$LABEL_CINDERD"; do
      bootout_label "$lbl"
      rm -f "$(plist_path "$lbl")"
      echo "Removed $lbl"
    done
    ;;

  start)
    for lbl in "$LABEL_CINDERD" "$LABEL_LOOM" "$LABEL_DOCK"; do
      if [[ -f "$(plist_path "$lbl")" ]]; then
        bootstrap_label "$lbl"
        echo "Started $lbl"
      fi
    done
    ;;

  stop)
    for lbl in "$LABEL_DOCK" "$LABEL_LOOM" "$LABEL_CINDERD"; do
      bootout_label "$lbl"
      echo "Stopped $lbl"
    done
    ;;

  restart)
    for lbl in "$LABEL_DOCK" "$LABEL_LOOM" "$LABEL_CINDERD"; do
      bootout_label "$lbl"
    done
    sleep 1
    for lbl in "$LABEL_CINDERD" "$LABEL_LOOM" "$LABEL_DOCK"; do
      if [[ -f "$(plist_path "$lbl")" ]]; then
        bootstrap_label "$lbl"
        echo "Restarted $lbl"
      fi
    done
    ;;

  status)
    echo "=== launchd services ==="
    for lbl in "$LABEL_CINDERD" "$LABEL_LOOM" "$LABEL_DOCK"; do
      if launchctl print "gui/$UID_NUM/$lbl" >/tmp/cinder_svc_print.$$ 2>/dev/null; then
        pid="$(awk '/pid = / {print $3; exit}' /tmp/cinder_svc_print.$$)"
        state="$(awk '/state = / {print $3; exit}' /tmp/cinder_svc_print.$$)"
        printf '  %-24s state=%-10s pid=%s\n' "$lbl" "${state:-unknown}" "${pid:--}"
      elif [[ -f "$(plist_path "$lbl")" ]]; then
        printf '  %-24s installed (stopped)\n' "$lbl"
      else
        printf '  %-24s not installed\n' "$lbl"
      fi
      rm -f /tmp/cinder_svc_print.$$
    done
    echo "=== cinder-stat ==="
    if [[ -x "$ROOT/build/cinder-stat" ]]; then
      "$ROOT/build/cinder-stat" --socket "$SOCK" || true
    fi
    echo "=== loom-serve ($LOOM_LISTEN) ==="
    if curl -sS -m 2 "http://${LOOM_LISTEN}/v1/status" >/tmp/cinder_loom_st.$$ 2>/dev/null; then
      python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); ms=d.get("data",[]); print("  ready models:", [(m.get("id"), m.get("loom",{}).get("registration"), m.get("loom",{}).get("status",{}).get("phase")) for m in ms])' /tmp/cinder_loom_st.$$
    else
      echo "  unreachable"
    fi
    rm -f /tmp/cinder_loom_st.$$
    ;;

  logs)
    tail -n 40 "$LOGS_DIR"/*.log 2>/dev/null || echo "No logs in $LOGS_DIR yet"
    ;;

  *)
    usage
    exit 2
    ;;
esac
