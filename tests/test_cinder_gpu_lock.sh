#!/usr/bin/env bash
# Offline unit tests for scripts/cinder-gpu-lock.sh

set -euo pipefail

LOCK_SH="scripts/cinder-gpu-lock.sh"
TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cinder_gpu_lock_test.XXXXXX")"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT

fail() {
	echo "[FAIL] $*" >&2
	exit 1
}

echo "=== test_cinder_gpu_lock ==="

# 1. Basic execution + exit code preservation + cleanup
LOCK1="${TMP_ROOT}/lock1"
OUT="$(bash "$LOCK_SH" --lock "$LOCK1" -- echo "hello-lock")"
[[ "$OUT" == "hello-lock" ]] || fail "basic output mismatch: '$OUT'"
[[ ! -e "$LOCK1" ]] || fail "lock directory not removed after clean exit"

set +e
bash "$LOCK_SH" --lock "$LOCK1" -- bash -c 'exit 42'
RC=$?
set -e
[[ "$RC" -eq 42 ]] || fail "expected exit code 42, got $RC"
[[ ! -e "$LOCK1" ]] || fail "lock directory not removed after non-zero exit"
echo "  [PASS] basic execution, exit-code propagation, and cleanup"

# 2. Mutual exclusion between two concurrent processes
LOCK2="${TMP_ROOT}/lock2"
LOG2="${TMP_ROOT}/trace.log"
bash "$LOCK_SH" --lock "$LOCK2" --poll 0.05 -- bash -c "echo A_START >> '$LOG2'; sleep 0.4; echo A_END >> '$LOG2'" &
PID_A=$!
sleep 0.1
bash "$LOCK_SH" --lock "$LOCK2" --poll 0.05 -- bash -c "echo B_START >> '$LOG2'; echo B_END >> '$LOG2'" &
PID_B=$!
wait "$PID_A"
wait "$PID_B"

EXPECTED=$'A_START\nA_END\nB_START\nB_END'
ACTUAL="$(cat "$LOG2")"
[[ "$ACTUAL" == "$EXPECTED" ]] || fail "mutual exclusion violated:\n$ACTUAL"
[[ ! -e "$LOCK2" ]] || fail "lock2 left behind"
echo "  [PASS] mutual exclusion serializes overlapping runs"

# 3. Timeout while held by live process
LOCK3="${TMP_ROOT}/lock3"
bash "$LOCK_SH" --lock "$LOCK3" --poll 0.05 -- sleep 2 &
PID_HOLD=$!
sleep 0.15
set +e
bash "$LOCK_SH" --lock "$LOCK3" --timeout 1 --poll 0.05 -- echo should-not-run 2>/dev/null
RC=$?
set -e
wait "$PID_HOLD"
[[ "$RC" -eq 124 ]] || fail "expected timeout rc=124, got $RC"
[[ ! -e "$LOCK3" ]] || fail "lock3 left behind"
echo "  [PASS] timeout returns 124 without disturbing live holder"

# 4. Stale lock recovery (dead PID in owner file)
LOCK4="${TMP_ROOT}/lock4"
mkdir -p "$LOCK4"
printf 'pid=999999\nstarted=1\ncmd=dead\n' > "${LOCK4}/owner"
OUT4="$(bash "$LOCK_SH" --lock "$LOCK4" --poll 0.05 -- echo recovered)"
[[ "$OUT4" == "recovered" ]] || fail "stale lock not recovered: '$OUT4'"
[[ ! -e "$LOCK4" ]] || fail "lock4 left behind"
echo "  [PASS] stale lock recovery"

# 5. Signal cleanup (SIGTERM releases lock)
LOCK5="${TMP_ROOT}/lock5"
bash "$LOCK_SH" --lock "$LOCK5" --poll 0.05 -- sleep 10 &
PID_SIG=$!
sleep 0.15
[[ -d "$LOCK5" ]] || fail "lock5 was not created"
kill -TERM "$PID_SIG" 2>/dev/null || true
set +e
wait "$PID_SIG"
RC=$?
set -e
[[ "$RC" -ne 0 ]] || fail "expected non-zero rc on SIGTERM"
[[ ! -e "$LOCK5" ]] || fail "lock5 leaked on SIGTERM"
echo "  [PASS] SIGTERM cleans up lock"

# 6. Missing parent directory fails fast with exit 2
set +e
bash "$LOCK_SH" --lock "${TMP_ROOT}/no_such_dir/lock" -- echo never 2>/dev/null
RC=$?
set -e
[[ "$RC" -eq 2 ]] || fail "expected exit code 2 for missing lock parent, got $RC"
echo "  [PASS] missing lock parent directory rejected"

echo "=== ALL test_cinder_gpu_lock PASSED ==="
