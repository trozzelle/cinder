#!/usr/bin/env bash
# Offline unit tests for scripts/cinder-gpu-lock.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_SH="$ROOT/scripts/cinder-gpu-lock.sh"
TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cinder_gpu_lock_test.XXXXXX")"
RO_DIR=""

cleanup() {
	local pids=""
	pids="$(jobs -p 2>/dev/null || true)"
	if [[ -n "$pids" ]]; then
		kill -TERM $pids 2>/dev/null || true
		wait $pids 2>/dev/null || true
	fi
	if [[ -n "$RO_DIR" && -d "$RO_DIR" ]]; then
		chmod 0755 "$RO_DIR" 2>/dev/null || true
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
OUT="$(printf 'hello-stdin\n' | "$BASH" "$LOCK_SH" --lock "$LOCK1" -- cat)"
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
wait_for_owner "$LOCK2"
"$BASH" "$LOCK_SH" --lock "$LOCK2" --poll 0.05 -- "$BASH" -c "echo B_START >> '$LOG2'; echo B_END >> '$LOG2'" &
PID_B=$!
wait "$PID_A"
wait "$PID_B"
EXPECTED=$'A_START\nA_END\nB_START\nB_END'
ACTUAL="$(cat "$LOG2")"
[[ "$ACTUAL" == "$EXPECTED" ]] || fail "mutual exclusion violated:\n$ACTUAL"
[[ ! -e "$LOCK2" ]] || fail "lock2 left behind"
echo "  [PASS] mutual exclusion serializes overlapping runs"

# 3. Timeout (including contended leading-zero base-10 value 09) while held by live process
LOCK3="${TMP_ROOT}/lock3"
"$BASH" "$LOCK_SH" --lock "$LOCK3" --poll 0.05 -- sleep 3 &
PID_HOLD=$!
wait_for_owner "$LOCK3"
set +e
"$BASH" "$LOCK_SH" --lock "$LOCK3" --timeout 01 --poll 0.05 -- echo should-not-run 2>/dev/null
RC=$?
set -e
kill -TERM "$PID_HOLD" 2>/dev/null || true
wait "$PID_HOLD" 2>/dev/null || true
[[ "$RC" -eq 124 ]] || fail "expected timeout rc=124, got $RC"
[[ ! -e "$LOCK3" ]] || fail "lock3 left behind"

"$BASH" "$LOCK_SH" --lock "$LOCK3" --poll 0.05 -- sleep 0.4 &
PID_HOLD2=$!
wait_for_owner "$LOCK3"
ERR3="${TMP_ROOT}/timeout09.err"
set +e
"$BASH" "$LOCK_SH" --lock "$LOCK3" --timeout 09 --poll 0.05 -- true 2>"$ERR3"
RC=$?
set -e
wait "$PID_HOLD2"
[[ "$RC" -eq 0 ]] || fail "expected rc=0 for contended --timeout 09, got $RC"
if grep -q "value too great for base" "$ERR3"; then
	fail "octal parsing error on --timeout 09: $(cat "$ERR3")"
fi
[[ ! -e "$LOCK3" ]] || fail "lock3 left behind after --timeout 09"
echo "  [PASS] timeout (124) and contended leading-zero base-10 (--timeout 09)"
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
"$BASH" "$LOCK_SH" --lock "$LOCK4" --poll 0.05 -- "$BASH" -c "echo S2_IN >> '$LOG4'; sleep 0.3; echo S2_OUT >> '$LOG4'" &
PID_S2=$!
wait "$PID_S1"
wait "$PID_S2"
TRACE4="$(cat "$LOG4")"
if [[ "$TRACE4" != $'S1_IN\nS1_OUT\nS2_IN\nS2_OUT' && "$TRACE4" != $'S2_IN\nS2_OUT\nS1_IN\nS1_OUT' ]]; then
	fail "stale-lock concurrent waiters overlapped:\n$TRACE4"
fi
[[ ! -e "$LOCK4" ]] || fail "lock4 left behind"
[[ ! -e "${LOCK4}.reap" ]] || fail "lock4.reap left behind"
echo "  [PASS] stale lock recovery and concurrent waiter serialization"

# 5. SIGINT and SIGTERM stop the wrapped child (and process-group grandchildren),
# abort calling loops on Ctrl-C, and release the lock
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

# 5b. Process-group Ctrl-C stops grandchildren of a wrapped shell before lock release
LOCK_PG="${TMP_ROOT}/lock_pg"
GC_PID_FILE="${TMP_ROOT}/grandchild.pid"
python3 -c 'import os, signal, sys; os.setpgrp(); signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
	"$BASH" "$LOCK_SH" --lock "$LOCK_PG" --poll 0.05 -- \
	"$BASH" -c "python3 -c 'import os, time; open(\"${GC_PID_FILE}\", \"w\").write(str(os.getpid())); time.sleep(10)' 2>/dev/null; :" &
PID_PG=$!
i=0
while [[ ! -s "$GC_PID_FILE" ]]; do
	i=$((i + 1))
	[[ "$i" -lt 100 ]] || fail "timed out waiting for grandchild PID"
	sleep 0.05
done
GC_PID="$(cat "$GC_PID_FILE")"
T0="$(date +%s)"
kill -INT -"$PID_PG" 2>/dev/null || true
set +e
wait "$PID_PG"
RC=$?
set -e
T1="$(date +%s)"
[[ "$RC" -eq 130 ]] || fail "expected rc=130 on process-group SIGINT, got ${RC}"
[[ $((T1 - T0)) -le 3 ]] || fail "process-group SIGINT did not stop promptly (took $((T1 - T0))s)"
[[ ! -e "$LOCK_PG" ]] || fail "${LOCK_PG} leaked on process-group SIGINT"
if kill -0 "$GC_PID" 2>/dev/null; then
	kill -TERM "$GC_PID" 2>/dev/null || true
	fail "grandchild PID ${GC_PID} survived Ctrl-C after lock release"
fi

# 5c. Calling loop stops on Ctrl-C because wrapper re-raises SIGINT
LOCK_LOOP="${TMP_ROOT}/lock_loop"
LOOP_LOG="${TMP_ROOT}/loop.log"
python3 -c 'import os, signal, sys; os.setpgrp(); signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
	"$BASH" -c "for i in 1 2 3; do \"\$1\" \"\$2\" --lock \"\$3\" --poll 0.05 -- sleep 10; echo ITER_\$i >> \"\$4\"; done" \
	_ "$BASH" "$LOCK_SH" "$LOCK_LOOP" "$LOOP_LOG" &
PID_LOOP=$!
wait_for_owner "$LOCK_LOOP"
kill -INT -"$PID_LOOP" 2>/dev/null || true
set +e
wait "$PID_LOOP"
RC=$?
set -e
[[ "$RC" -eq 130 ]] || fail "expected rc=130 for calling loop on SIGINT, got ${RC}"
[[ ! -s "$LOOP_LOG" ]] || fail "calling loop continued after Ctrl-C: $(cat "$LOOP_LOG")"
[[ ! -e "$LOCK_LOOP" ]] || fail "${LOCK_LOOP} leaked on loop SIGINT"
echo "  [PASS] SIGINT (130) and SIGTERM (143) stop process tree, abort loops, and clean up lock"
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

# 7. Missing or unwritable parent directory fails fast with exit 2
set +e
"$BASH" "$LOCK_SH" --lock "${TMP_ROOT}/no_such_dir/lock" -- echo never 2>/dev/null
RC=$?
set -e
[[ "$RC" -eq 2 ]] || fail "expected exit code 2 for missing lock parent, got $RC"
if [[ "$(id -u)" -ne 0 ]]; then
	RO_DIR="${TMP_ROOT}/readonly_parent"
	mkdir -p "$RO_DIR"
	chmod 0555 "$RO_DIR"
	set +e
	"$BASH" "$LOCK_SH" --lock "${RO_DIR}/lock" -- echo never 2>/dev/null
	RC=$?
	set -e
	chmod 0755 "$RO_DIR"
	[[ "$RC" -eq 2 ]] || fail "expected exit code 2 for unwritable lock parent, got $RC"
fi
echo "  [PASS] missing and unwritable lock parent directories rejected"
echo "=== ALL test_cinder_gpu_lock PASSED ==="
