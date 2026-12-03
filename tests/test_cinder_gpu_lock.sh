#!/usr/bin/env bash
# Offline unit tests for scripts/cinder-gpu-lock.sh

set -euo pipefail

LOCK_SH="scripts/cinder-gpu-lock.sh"
TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cinder_gpu_lock_test.XXXXXX")"
BG_PIDS=()

cleanup() {
	if [[ ${#BG_PIDS[@]} -gt 0 ]]; then
		local p
		for p in "${BG_PIDS[@]}"; do
			kill -TERM "$p" 2>/dev/null || true
		done
		for p in "${BG_PIDS[@]}"; do
			wait "$p" 2>/dev/null || true
		done
	fi
	rm -rf "$TMP_ROOT"
}
trap cleanup EXIT

fail() {
	echo "[FAIL] $*" >&2
	exit 1
}

wait_for_owner() {
	local lock_dir="$1"
	local i=0
	while [[ ! -f "${lock_dir}/owner" ]]; do
		i=$((i + 1))
		if [[ "$i" -ge 100 ]]; then
			fail "timed out waiting for ${lock_dir}/owner"
		fi
		sleep 0.05
	done
}

echo "=== test_cinder_gpu_lock ==="

# 1. Basic execution, stdin forwarding, exit code preservation, and cleanup
LOCK1="${TMP_ROOT}/lock1"
OUT="$(printf 'hello-stdin\n' | "$BASH" "$LOCK_SH" --lock "$LOCK1" --timeout 08 -- cat)"
[[ "$OUT" == "hello-stdin" ]] || fail "stdin forwarding mismatch: '$OUT'"
[[ ! -e "$LOCK1" ]] || fail "lock directory not removed after clean exit"
set +e
"$BASH" "$LOCK_SH" --lock "$LOCK1" -- "$BASH" -c 'exit 42'
RC=$?
set -e
[[ "$RC" -eq 42 ]] || fail "expected exit code 42, got $RC"
[[ ! -e "$LOCK1" ]] || fail "lock directory not removed after non-zero exit"
echo "  [PASS] basic execution, stdin forwarding, exit-code propagation, and cleanup"

# 2. Mutual exclusion between two concurrent processes (deterministic owner-file sync)
LOCK2="${TMP_ROOT}/lock2"
LOG2="${TMP_ROOT}/trace.log"
"$BASH" "$LOCK_SH" --lock "$LOCK2" --poll 0.05 -- "$BASH" -c "echo A_START >> '$LOG2'; sleep 0.4; echo A_END >> '$LOG2'" &
PID_A=$!
BG_PIDS+=("$PID_A")
wait_for_owner "$LOCK2"
"$BASH" "$LOCK_SH" --lock "$LOCK2" --poll 0.05 -- "$BASH" -c "echo B_START >> '$LOG2'; echo B_END >> '$LOG2'" &
PID_B=$!
BG_PIDS+=("$PID_B")
wait "$PID_A"
wait "$PID_B"

EXPECTED=$'A_START\nA_END\nB_START\nB_END'
ACTUAL="$(cat "$LOG2")"
[[ "$ACTUAL" == "$EXPECTED" ]] || fail "mutual exclusion violated:\n$ACTUAL"
[[ ! -e "$LOCK2" ]] || fail "lock2 left behind"
echo "  [PASS] mutual exclusion serializes overlapping runs"

# 3. Timeout (including leading-zero base-10 value) while held by live process
LOCK3="${TMP_ROOT}/lock3"
"$BASH" "$LOCK_SH" --lock "$LOCK3" --poll 0.05 -- sleep 3 &
PID_HOLD=$!
BG_PIDS+=("$PID_HOLD")
wait_for_owner "$LOCK3"
set +e
"$BASH" "$LOCK_SH" --lock "$LOCK3" --timeout 01 --poll 0.05 -- echo should-not-run 2>/dev/null
RC=$?
set -e
kill -TERM "$PID_HOLD" 2>/dev/null || true
wait "$PID_HOLD" 2>/dev/null || true
[[ "$RC" -eq 124 ]] || fail "expected timeout rc=124, got $RC"
[[ ! -e "$LOCK3" ]] || fail "lock3 left behind"
echo "  [PASS] leading-zero timeout returns 124 without disturbing live holder"

# 4. Stale lock recovery with guaranteed-dead PID + concurrent waiters serialized
LOCK4="${TMP_ROOT}/lock4"
"$BASH" -c 'exit 0' &
DEAD_PID=$!
wait "$DEAD_PID"
mkdir -p "$LOCK4"
printf 'pid=%s\nstarted=1\ncmd=dead\n' "$DEAD_PID" > "${LOCK4}/owner"
LOG4="${TMP_ROOT}/stale_race.log"
"$BASH" "$LOCK_SH" --lock "$LOCK4" --poll 0.05 -- "$BASH" -c "echo S1_IN >> '$LOG4'; sleep 0.3; echo S1_OUT >> '$LOG4'" &
PID_S1=$!
BG_PIDS+=("$PID_S1")
"$BASH" "$LOCK_SH" --lock "$LOCK4" --poll 0.05 -- "$BASH" -c "echo S2_IN >> '$LOG4'; sleep 0.3; echo S2_OUT >> '$LOG4'" &
PID_S2=$!
BG_PIDS+=("$PID_S2")
wait "$PID_S1"
wait "$PID_S2"
TRACE4="$(cat "$LOG4")"
if [[ "$TRACE4" != $'S1_IN\nS1_OUT\nS2_IN\nS2_OUT' && "$TRACE4" != $'S2_IN\nS2_OUT\nS1_IN\nS1_OUT' ]]; then
	fail "stale-lock concurrent waiters overlapped:\n$TRACE4"
fi
[[ ! -e "$LOCK4" ]] || fail "lock4 left behind"
[[ ! -e "${LOCK4}.reap" ]] || fail "lock4.reap left behind"
echo "  [PASS] stale lock recovery and concurrent waiter serialization"

# 5. SIGINT and SIGTERM promptly stop the wrapped child and release the lock
# (Reset SIGINT to SIG_DFL via python3 when backgrounding the wrapper in this
# non-interactive test script so it mirrors foreground terminal invocation.)
for sig_case in "INT:130" "TERM:143"; do
	SIG_NAME="${sig_case%%:*}"
	SIG_RC="${sig_case##*:}"
	LOCK_SIG="${TMP_ROOT}/lock_${SIG_NAME}"
	if [[ "$SIG_NAME" == "INT" ]]; then
		python3 -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
			"$BASH" "$LOCK_SH" --lock "$LOCK_SIG" --poll 0.05 -- sleep 10 &
	else
		"$BASH" "$LOCK_SH" --lock "$LOCK_SIG" --poll 0.05 -- sleep 10 &
	fi
	PID_SIG=$!
	BG_PIDS+=("$PID_SIG")
	wait_for_owner "$LOCK_SIG"
	T0="$(date +%s)"
	kill -"$SIG_NAME" "$PID_SIG" 2>/dev/null || true
	set +e
	wait "$PID_SIG"
	RC=$?
	set -e
	T1="$(date +%s)"
	[[ "$RC" -eq "$SIG_RC" ]] || fail "expected rc=${SIG_RC} on SIG${SIG_NAME}, got ${RC}"
	[[ $((T1 - T0)) -le 3 ]] || fail "SIG${SIG_NAME} did not stop child promptly (took $((T1 - T0))s)"
	[[ ! -e "$LOCK_SIG" ]] || fail "${LOCK_SIG} leaked on SIG${SIG_NAME}"
done
echo "  [PASS] SIGINT (130) and SIGTERM (143) stop child promptly and clean up lock"

# 6. Non-empty user directory passed as lock path is preserved intact and rejected (exit 2)
USER_DIR="${TMP_ROOT}/userdata"
mkdir -p "$USER_DIR"
printf 'important\n' > "${USER_DIR}/keep.txt"
touch -t 202001010000 "$USER_DIR"
set +e
"$BASH" "$LOCK_SH" --lock "$USER_DIR" --poll 0.05 -- echo never 2>/dev/null
RC=$?
set -e
[[ "$RC" -eq 2 ]] || fail "expected exit 2 for non-empty non-lock directory, got $RC"
[[ -f "${USER_DIR}/keep.txt" ]] || fail "user file inside non-lock directory was deleted!"
[[ "$(cat "${USER_DIR}/keep.txt")" == "important" ]] || fail "user file content corrupted"
echo "  [PASS] non-empty non-lock directory preserved and rejected (exit 2)"

# 7. Missing parent directory fails fast with exit 2
set +e
"$BASH" "$LOCK_SH" --lock "${TMP_ROOT}/no_such_dir/lock" -- echo never 2>/dev/null
RC=$?
set -e
[[ "$RC" -eq 2 ]] || fail "expected exit code 2 for missing lock parent, got $RC"
echo "  [PASS] missing lock parent directory rejected"

echo "=== ALL test_cinder_gpu_lock PASSED ==="
