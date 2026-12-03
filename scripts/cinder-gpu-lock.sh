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
#   CINDER_GPU_LOCK   Override default lock path (/tmp/cinder-gpu-test.lock; created and
#                     removed by this script — do not point at an existing data directory)
#
# Exit codes:
#   <cmd exit code>   When the command ran under the lock
#   124               Timed out waiting for the lock
#   2                 Invalid CLI usage or non-lock directory at lock path

set -euo pipefail

LOCK_DIR="${CINDER_GPU_LOCK:-/tmp/cinder-gpu-test.lock}"
TIMEOUT_SEC=0
POLL_SEC=0.25

usage() {
	cat >&2 <<'EOF'
Usage: cinder-gpu-lock.sh [--lock PATH] [--timeout SEC] [--poll SEC] [--] <command> [args...]
  --lock PATH   Path of the lock directory to create (default: /tmp/cinder-gpu-test.lock)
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
		TIMEOUT_SEC=$((10#$2))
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

# Reject dangerous or non-existent parent lock paths.
while [[ "$LOCK_DIR" == */ && "$LOCK_DIR" != "/" ]]; do
	LOCK_DIR="${LOCK_DIR%/}"
done
LOCK_BASE="$(basename "$LOCK_DIR")"
if [[ -z "$LOCK_DIR" || "$LOCK_DIR" == "/" || "$LOCK_BASE" == "." || "$LOCK_BASE" == ".." ]]; then
	echo "cinder-gpu-lock: invalid lock path: ${LOCK_DIR}" >&2
	exit 2
fi
LOCK_PARENT="$(dirname "$LOCK_DIR")"
if [[ ! -d "$LOCK_PARENT" ]]; then
	echo "cinder-gpu-lock: lock parent directory does not exist: ${LOCK_PARENT}" >&2
	exit 2
fi
if [[ ! -w "$LOCK_PARENT" ]]; then
	echo "cinder-gpu-lock: lock parent directory is not writable: ${LOCK_PARENT}" >&2
	exit 2
fi
if [[ -e "$LOCK_DIR" && ! -d "$LOCK_DIR" ]]; then
	echo "cinder-gpu-lock: lock path exists and is not a directory: ${LOCK_DIR}" >&2
	exit 2
fi

REAP_DIR="${LOCK_DIR}.reap"
OWNED=0
REAP_OWNED=0
CMD_PID=""

release_reap() {
	if [[ "$REAP_OWNED" -eq 1 ]]; then
		REAP_OWNED=0
		rmdir "$REAP_DIR" 2>/dev/null || true
	fi
}

release_lock() {
	release_reap
	if [[ "$OWNED" -eq 1 ]]; then
		OWNED=0
		rm -f "${LOCK_DIR}/owner" "${LOCK_DIR}/.owner.$$" 2>/dev/null || true
		rmdir "$LOCK_DIR" 2>/dev/null || true
	fi
}

collect_signal_targets() {
	local cmd_pid="$1"
	local self_pid="$$"
	ps -axo pid=,ppid=,pgid= 2>/dev/null | awk -v self="$self_pid" -v cmd="$cmd_pid" '
		{
			p = $1 + 0
			pp[p] = $2 + 0
			pg[p] = $3 + 0
			pids[++n] = p
			if (pp[p] == self && p != cmd) {
				helper[p] = 1
			}
		}
		function is_under(pid, root,    cur, steps) {
			cur = pid
			steps = 0
			while (cur > 1 && steps < 128) {
				if (cur == root) return 1
				if (!(cur in pp)) break
				cur = pp[cur]
				steps++
			}
			return 0
		}
		function is_helper(pid,    cur, steps) {
			cur = pid
			steps = 0
			while (cur > 1 && steps < 128) {
				if (cur in helper) return 1
				if (!(cur in pp)) break
				cur = pp[cur]
				steps++
			}
			return 0
		}
		END {
			self_leader = (self in pg && pg[self] == self) ? 1 : 0
			for (i = 1; i <= n; i++) {
				p = pids[i]
				if (p == self || is_helper(p)) continue
				if (is_under(p, cmd)) {
					print p
				} else if (self_leader && pg[p] == self) {
					print p
				}
			}
		}
	' || true
}

is_pid_non_zombie() {
	local p="$1"
	local stat_val=""
	if ! kill -0 "$p" 2>/dev/null; then
		return 1
	fi
	stat_val="$(ps -o stat= -p "$p" 2>/dev/null | tr -d '[:space:]' || true)"
	[[ -n "$stat_val" && "$stat_val" != Z* ]]
}

stop_command_tree() {
	local cmd_pid="$1"
	local -a targets=()
	local p=""

	while IFS= read -r p; do
		[[ "$p" =~ ^[0-9]+$ ]] && targets+=("$p")
	done < <(collect_signal_targets "$cmd_pid")

	# Ensure the direct child is always tracked even if ps missed it.
	local found_cmd=0
	for p in "${targets[@]+"${targets[@]}"}"; do
		if [[ "$p" == "$cmd_pid" ]]; then
			found_cmd=1
			break
		fi
	done
	if [[ "$found_cmd" -eq 0 ]]; then
		targets+=("$cmd_pid")
	fi

	# Signal descendants first so an intermediate shell cannot exit on SIGTERM
	# and orphan grandchildren before we terminate them.
	for p in "${targets[@]+"${targets[@]}"}"; do
		if [[ "$p" != "$cmd_pid" ]]; then
			kill -TERM "$p" 2>/dev/null || true
		fi
	done
	kill -TERM "$cmd_pid" 2>/dev/null || true

	# Wait with bounded timeout for the child and every descendant to exit,
	# sweeping any late-spawned descendants in the process tree/group.
	local i=0
	local any_alive=0
	while [[ "$i" -lt 25 ]]; do
		if [[ -n "$cmd_pid" ]] && ! is_pid_non_zombie "$cmd_pid"; then
			wait "$cmd_pid" 2>/dev/null || true
		fi
		while IFS= read -r p; do
			[[ "$p" =~ ^[0-9]+$ ]] || continue
			local known=0
			local cur=""
			for cur in "${targets[@]+"${targets[@]}"}"; do
				if [[ "$cur" == "$p" ]]; then
					known=1
					break
				fi
			done
			if [[ "$known" -eq 0 ]]; then
				targets+=("$p")
				kill -TERM "$p" 2>/dev/null || true
			fi
		done < <(collect_signal_targets "$cmd_pid")

		any_alive=0
		for p in "${targets[@]+"${targets[@]}"}"; do
			if kill -0 "$p" 2>/dev/null; then
				any_alive=1
				break
			fi
		done
		if [[ "$any_alive" -eq 0 ]]; then
			break
		fi
		sleep 0.05
		i=$((i + 1))
	done

	# SIGKILL fallback if any process ignored SIGTERM or failed to unwind in time.
	if [[ "$any_alive" -eq 1 ]]; then
		for p in "${targets[@]+"${targets[@]}"}"; do
			kill -KILL "$p" 2>/dev/null || true
		done
		wait "$cmd_pid" 2>/dev/null || true
		local j=0
		while [[ "$j" -lt 10 ]]; do
			any_alive=0
			for p in "${targets[@]+"${targets[@]}"}"; do
				if kill -0 "$p" 2>/dev/null; then
					any_alive=1
					break
				fi
			done
			[[ "$any_alive" -eq 0 ]] && break
			sleep 0.05
			j=$((j + 1))
		done
	else
		wait "$cmd_pid" 2>/dev/null || true
	fi
}

on_signal() {
	local sig="$1"
	if [[ -n "$CMD_PID" ]]; then
		stop_command_tree "$CMD_PID"
		CMD_PID=""
	fi
	release_lock
	# Re-raise the signal so calling shells/loops observe signal termination
	# (WIFSIGNALED) instead of continuing after a normal exit 130/143.
	trap - "$sig" EXIT
	kill -"$sig" "$$" 2>/dev/null || true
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

dir_mtime() {
	stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || true
}

# Serialize stale-lock inspection/reaping via ${LOCK_DIR}.reap so concurrent
# waiters cannot remove a freshly re-acquired lock. Never uses rm -rf on the
# lock directory: only known owner metadata files are unlinked and rmdir is
# used so any non-empty user directory is left untouched.
try_reap_stale() {
	if ! mkdir "$REAP_DIR" 2>/dev/null; then
		# If a previous reaper was SIGKILL'd, allow removing an empty .reap dir after 15s.
		if [[ -d "$REAP_DIR" ]]; then
			local rmtime="" rnow=""
			rmtime="$(dir_mtime "$REAP_DIR")"
			rnow="$(date +%s)"
			if [[ "$rmtime" =~ ^[0-9]+$ && $((rnow - rmtime)) -ge 15 ]]; then
				rmdir "$REAP_DIR" 2>/dev/null || true
			fi
		fi
		return 1
	fi
	REAP_OWNED=1

	local owner_file="${LOCK_DIR}/owner"
	if [[ -f "$owner_file" ]]; then
		local pid="" pid_confirm=""
		pid="$(sed -n 's/^pid=//p' "$owner_file" 2>/dev/null | head -n 1 || true)"
		if [[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 0 ]]; then
			if is_pid_alive "$pid"; then
				release_reap
				return 1
			fi
			# Re-read owner AFTER confirming $pid is dead: if the prior holder exited
			# cleanly and a new holder already re-acquired LOCK_DIR, owner is either
			# absent or names the new PID, so we must not touch it.
			pid_confirm="$(sed -n 's/^pid=//p' "$owner_file" 2>/dev/null | head -n 1 || true)"
			if [[ "$pid_confirm" != "$pid" ]]; then
				release_reap
				return 1
			fi
			rm -f "$owner_file" "${LOCK_DIR}"/.owner.* 2>/dev/null || true
			if rmdir "$LOCK_DIR" 2>/dev/null; then
				release_reap
				return 0
			fi
		fi
		release_reap
		return 1
	fi

	if [[ -d "$LOCK_DIR" ]]; then
		local mtime="" now=""
		mtime="$(dir_mtime "$LOCK_DIR")"
		now="$(date +%s)"
		if [[ "$mtime" =~ ^[0-9]+$ && $((now - mtime)) -ge 3 && ! -f "$owner_file" ]]; then
			# Remove only temp owner files created by a crashed acquirer, then rmdir.
			rm -f "${LOCK_DIR}"/.owner.* 2>/dev/null || true
			if rmdir "$LOCK_DIR" 2>/dev/null; then
				release_reap
				return 0
			fi
			# Directory is still non-empty and has no owner marker: refuse to touch it.
			if [[ -d "$LOCK_DIR" && ! -f "$owner_file" ]]; then
				release_reap
				echo "cinder-gpu-lock: refusing to use non-empty directory without owner file: ${LOCK_DIR}" >&2
				exit 2
			fi
		fi
	fi

	release_reap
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
# Non-interactive bash starts background children with SIGINT and SIGQUIT
# ignored, which grandchildren inherit (causing terminal Ctrl-C to miss them).
# Reset INT/QUIT to DEFAULT via perl before exec so the wrapped process tree
# behaves like a normal foreground command.
if command -v perl >/dev/null 2>&1; then
	perl -e '$SIG{INT} = $SIG{QUIT} = "DEFAULT"; exec { $ARGV[0] } @ARGV or do { print STDERR "cinder-gpu-lock: $ARGV[0]: $!\n"; exit 127 }' -- "$@" <&0 &
else
	"$@" <&0 &
fi
CMD_PID=$!
wait "$CMD_PID"
RC=$?
CMD_PID=""
set -e

release_lock
exit "$RC"
