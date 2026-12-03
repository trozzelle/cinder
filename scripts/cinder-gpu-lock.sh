#!/usr/bin/env bash
# Cinder: scripts/cinder-gpu-lock.sh
#
# Serialize live GPU test / verification runs across concurrent worktrees or
# sessions on a single host without external dependencies (macOS has no flock).
#
# Usage:
#   scripts/cinder-gpu-lock.sh [--lock PATH] [--timeout SEC] [--poll SEC] [--] <cmd> [args...]
#
# Environment:
#   CINDER_GPU_LOCK   Override default lock directory (/tmp/cinder-gpu-test.lock)
#
# Exit codes:
#   <cmd exit code>   When the command ran under the lock
#   124               Timed out waiting for the lock
#   2                 Invalid CLI usage

set -euo pipefail

LOCK_DIR="${CINDER_GPU_LOCK:-/tmp/cinder-gpu-test.lock}"
TIMEOUT_SEC=0
POLL_SEC=0.25

usage() {
	cat >&2 <<'EOF'
Usage: cinder-gpu-lock.sh [--lock PATH] [--timeout SEC] [--poll SEC] [--] <command> [args...]
EOF
	exit 2
}

is_nonneg_int() {
	[[ "$1" =~ ^[0-9]+$ ]]
}

is_pos_num() {
	[[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v v="$1" 'BEGIN { exit !(v > 0) }'
}

while [[ $# -gt 0 ]]; do
	case "$1" in
	--lock)
		[[ $# -ge 2 && -n "$2" ]] || usage
		LOCK_DIR="$2"
		shift 2
		;;
	--timeout)
		[[ $# -ge 2 ]] && is_nonneg_int "$2" || usage
		TIMEOUT_SEC="$2"
		shift 2
		;;
	--poll)
		[[ $# -ge 2 ]] && is_pos_num "$2" || usage
		POLL_SEC="$2"
		shift 2
		;;
	-h|--help)
		usage
		;;
	--)
		shift
		break
		;;
	-*)
		echo "cinder-gpu-lock: unknown option: $1" >&2
		usage
		;;
	*)
		break
		;;
	esac
done

[[ $# -ge 1 ]] || usage

# Reject dangerous lock paths (empty, root, or trailing slash).
LOCK_DIR="${LOCK_DIR%/}"
if [[ -z "$LOCK_DIR" || "$LOCK_DIR" == "/" ]]; then
	echo "cinder-gpu-lock: invalid lock path" >&2
	exit 2
fi
LOCK_PARENT="$(dirname "$LOCK_DIR")"
if [[ ! -d "$LOCK_PARENT" ]]; then
	echo "cinder-gpu-lock: lock parent directory does not exist: ${LOCK_PARENT}" >&2
	exit 2
fi

OWNED=0
CMD_PID=""

release_lock() {
	if [[ "$OWNED" -eq 1 ]]; then
		OWNED=0
		rm -rf "$LOCK_DIR" 2>/dev/null || true
	fi
}

on_signal() {
	local sig="$1"
	if [[ -n "$CMD_PID" ]]; then
		kill -"$sig" "$CMD_PID" 2>/dev/null || true
		wait "$CMD_PID" 2>/dev/null || true
	fi
	release_lock
	if [[ "$sig" == "INT" ]]; then
		exit 130
	fi
	exit 143
}

trap release_lock EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM

write_owner() {
	local tmp="${LOCK_DIR}/.owner.$$"
	{
		printf 'pid=%s\n' "$$"
		printf 'started=%s\n' "$(date +%s)"
		printf 'cmd=%s\n' "$1"
	} > "$tmp"
	mv -f "$tmp" "${LOCK_DIR}/owner"
}

is_pid_alive() {
	local p="$1"
	if kill -0 "$p" 2>/dev/null; then
		return 0
	fi
	if ps -p "$p" >/dev/null 2>&1; then
		return 0
	fi
	return 1
}

try_reap_stale() {
	local owner_file="${LOCK_DIR}/owner"
	if [[ -f "$owner_file" ]]; then
		local pid=""
		pid="$(sed -n 's/^pid=//p' "$owner_file" 2>/dev/null | head -n 1 || true)"
		if [[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 0 ]]; then
			if is_pid_alive "$pid"; then
				return 1
			fi
			# move the lock dir aside before deleting so we never remove a freshly
			# re-acquired lock.
			local pid2=""
			pid2="$(sed -n 's/^pid=//p' "$owner_file" 2>/dev/null | head -n 1 || true)"
			if [[ "$pid2" == "$pid" ]]; then
				local stale="${LOCK_DIR}.stale.$$"
				if mv "$LOCK_DIR" "$stale" 2>/dev/null; then
					rm -rf "$stale" 2>/dev/null || true
					return 0
				fi
			fi
		fi
		return 1
	fi

	# Lock dir exists without an owner file: only reap if it has been orphaned
	# for at least 3 seconds (avoids racing a fresh mkdir + mv owner).
	if [[ -d "$LOCK_DIR" ]]; then
		local mtime="" now=""
		mtime="$(stat -f %m "$LOCK_DIR" 2>/dev/null || stat -c %Y "$LOCK_DIR" 2>/dev/null || true)"
		now="$(date +%s)"
		if [[ "$mtime" =~ ^[0-9]+$ && $((now - mtime)) -ge 3 && ! -f "$owner_file" ]]; then
			local stale="${LOCK_DIR}.stale.$$"
			if mv "$LOCK_DIR" "$stale" 2>/dev/null; then
				rm -rf "$stale" 2>/dev/null || true
				return 0
			fi
		fi
	fi
	return 1
}

START_TS="$(date +%s)"
WARNED=0

while true; do
	if mkdir "$LOCK_DIR" 2>/dev/null; then
		OWNED=1
		write_owner "$1"
		break
	fi

	if try_reap_stale; then
		continue
	fi

	if [[ "$TIMEOUT_SEC" -gt 0 ]]; then
		NOW_TS="$(date +%s)"
		if [[ $((NOW_TS - START_TS)) -ge "$TIMEOUT_SEC" ]]; then
			echo "cinder-gpu-lock: timed out after ${TIMEOUT_SEC}s waiting for ${LOCK_DIR}" >&2
			exit 124
		fi
	fi

	if [[ "$WARNED" -eq 0 ]]; then
		OWNER_INFO=""
		if [[ -f "${LOCK_DIR}/owner" ]]; then
			OWNER_INFO="$(tr '\n' ' ' < "${LOCK_DIR}/owner" 2>/dev/null || true)"
		fi
		echo "cinder-gpu-lock: waiting for ${LOCK_DIR} (${OWNER_INFO:-busy})" >&2
		WARNED=1
	fi
	sleep "$POLL_SEC"
done

set +e
"$@" &
CMD_PID=$!
wait "$CMD_PID"
RC=$?
CMD_PID=""
set -e

release_lock
exit "$RC"
