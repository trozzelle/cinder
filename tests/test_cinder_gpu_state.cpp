/*
 * Cinder CLI unit tests: tests/test_cinder_gpu_state.cpp
 *
 * Offline, zero-GPU verification of the multi-device GPU scheduler state
 * machine: device spec parsing, strict FIFO head-of-line reservation, pause
 * isolation, dead-PID reaping, LaunchAgent auto-yield/drain-restore
 * predicates, history pruning, JSON round-trip, and atomic state-file I/O.
 */

#include "cli/cinder_gpu_state.h"
#include "json.h"

#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace {

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string("/tmp/cinder_gpustate_test_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.empty() || path == "/" ||
	    path.rfind("/tmp/cinder_gpustate_test_", 0u) != 0u) {
		return;
	}
	std::string cmd = "rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

GpuJobRecord make_queued_job(GpuSchedState &st,
			     uint32_t devices,
			     int64_t pid,
			     bool yield_services = true,
			     GpuJobMode mode = GpuJobMode::Sync,
			     const char *label = "")
{
	GpuJobRecord j;
	j.id             = allocate_next_gpu_job_id(st);
	j.devices        = devices;
	j.mode           = mode;
	j.status         = GpuJobStatus::Queued;
	j.label          = label;
	j.cwd            = "/tmp";
	j.argv           = {"/bin/echo", "hi"};
	j.worker_pid     = pid;
	j.yield_services = yield_services;
	j.enqueued_at    = 1000;
	return j;
}

void test_device_spec_and_job_id()
{
	uint32_t mask = 0u;
	std::string err;

	assert(parse_gpu_device_spec("metal", mask, err) == 0 && mask == kGpuDevMetal);
	assert(parse_gpu_device_spec("R9700", mask, err) == 0 && mask == kGpuDevR9700);
	assert(parse_gpu_device_spec("CUDA", mask, err) == 0 && mask == kGpuDevCuda);
	assert(parse_gpu_device_spec("both", mask, err) == 0 && mask == kGpuDevBoth);
	assert(parse_gpu_device_spec("ALL", mask, err) == 0 && mask == kGpuDevAll);
	assert(parse_gpu_device_spec(" metal , r9700 ", mask, err) == 0 && mask == kGpuDevBoth);
	assert(parse_gpu_device_spec("metal,cuda", mask, err) == 0 && mask == (kGpuDevMetal | kGpuDevCuda));
	assert(parse_gpu_device_spec("metal,metal", mask, err) == 0 && mask == kGpuDevMetal);

	assert(parse_gpu_device_spec("", mask, err) == -EINVAL && !err.empty());
	assert(parse_gpu_device_spec("metal,", mask, err) == -EINVAL);
	assert(parse_gpu_device_spec(",r9700", mask, err) == -EINVAL);
	assert(parse_gpu_device_spec("tpu", mask, err) == -EINVAL);
	assert(parse_gpu_device_spec("metal,vulkan", mask, err) == -EINVAL);

	assert(format_gpu_device_mask(0u) == "none");
	assert(format_gpu_device_mask(kGpuDevMetal) == "metal");
	assert(format_gpu_device_mask(kGpuDevR9700) == "r9700");
	assert(format_gpu_device_mask(kGpuDevCuda) == "cuda");
	assert(format_gpu_device_mask(kGpuDevBoth) == "metal,r9700");
	assert(format_gpu_device_mask(kGpuDevMetal | kGpuDevCuda) == "metal,cuda");
	assert(format_gpu_device_mask(kGpuDevAll) == "metal,r9700,cuda");
	assert(is_valid_gpu_job_id("job_0001"));
	assert(is_valid_gpu_job_id("job_1"));
	assert(is_valid_gpu_job_id("job_1234567890123456"));
	assert(!is_valid_gpu_job_id(""));
	assert(!is_valid_gpu_job_id("job_"));
	assert(!is_valid_gpu_job_id("job_abc"));
	assert(!is_valid_gpu_job_id("job_0001/../../etc"));
	assert(!is_valid_gpu_job_id("../job_0001"));
	assert(!is_valid_gpu_job_id("job_12345678901234567")); /* 17 digits */

	std::printf("  [PASS] device_spec_and_job_id\n");
}

void test_parallel_single_device_acquisition()
{
	GpuSchedState st;
	auto j1 = make_queued_job(st, kGpuDevMetal, 101);
	auto j2 = make_queued_job(st, kGpuDevR9700, 102);
	auto j3 = make_queued_job(st, kGpuDevMetal, 103);
	st.queue.push_back(j1);
	st.queue.push_back(j2);
	st.queue.push_back(j3);

	/* Both single-GPU jobs acquire concurrently on disjoint devices. */
	assert(try_acquire_gpu_job(st, j1.id, 1010));
	assert(try_acquire_gpu_job(st, j2.id, 1011));
	assert(!try_acquire_gpu_job(st, j3.id, 1012));

	assert(active_gpu_device_mask(st) == kGpuDevBoth);
	assert(st.active.size() == 2u);
	assert(st.queue.size() == 1u);

	auto snap = compute_gpu_reservations(st);
	assert(snap.leased_mask == kGpuDevBoth);
	assert(snap.reserved_mask == 0u);
	assert(snap.metal_active_id == j1.id);
	assert(snap.r9700_active_id == j2.id);

	/* Completing j1 frees metal so j3 can acquire while j2 still holds r9700. */
	assert(complete_gpu_job(st, j1.id, GpuJobStatus::Succeeded, 0, "", 1020));
	assert(active_gpu_device_mask(st) == kGpuDevR9700);
	assert(try_acquire_gpu_job(st, j3.id, 1021));
	assert(active_gpu_device_mask(st) == kGpuDevBoth);
	assert(st.history.size() == 1u);
	assert(st.history[0].id == j1.id);
	assert(st.history[0].status == GpuJobStatus::Succeeded);

	std::printf("  [PASS] parallel_single_device_acquisition\n");
}

void test_strict_fifo_both_reservation()
{
	GpuSchedState st;
	auto j_r9700 = make_queued_job(st, kGpuDevR9700, 201);
	auto j_both  = make_queued_job(st, kGpuDevBoth,  202);
	auto j_metal = make_queued_job(st, kGpuDevMetal, 203);
	st.queue.push_back(j_r9700);
	st.queue.push_back(j_both);
	st.queue.push_back(j_metal);

	/* j_r9700 acquires R9700. */
	assert(try_acquire_gpu_job(st, j_r9700.id, 1100));
	assert(active_gpu_device_mask(st) == kGpuDevR9700);

	/* j_both cannot acquire yet (R9700 busy), AND reserves Metal so j_metal cannot starve it. */
	auto snap = compute_gpu_reservations(st);
	assert(snap.leased_mask == kGpuDevR9700);
	assert(snap.reserved_mask == kGpuDevMetal);
	assert(snap.metal_reserved_by == j_both.id);
	assert(snap.r9700_reserved_by.empty());

	assert(!try_acquire_gpu_job(st, j_both.id, 1101));
	assert(!try_acquire_gpu_job(st, j_metal.id, 1102));

	/* Once j_r9700 finishes, j_both atomically acquires both GPUs; j_metal stays blocked. */
	assert(complete_gpu_job(st, j_r9700.id, GpuJobStatus::Succeeded, 0, "", 1110));
	assert(!try_acquire_gpu_job(st, j_metal.id, 1111));
	assert(try_acquire_gpu_job(st, j_both.id, 1112));
	assert(active_gpu_device_mask(st) == kGpuDevBoth);
	assert(!try_acquire_gpu_job(st, j_metal.id, 1113));

	/* After j_both completes, j_metal acquires. */
	assert(complete_gpu_job(st, j_both.id, GpuJobStatus::Succeeded, 0, "", 1120));
	assert(try_acquire_gpu_job(st, j_metal.id, 1121));
	assert(active_gpu_device_mask(st) == kGpuDevMetal);

	std::printf("  [PASS] strict_fifo_both_reservation\n");
}

void test_pause_isolation()
{
	GpuSchedState st;
	st.r9700_pause.paused    = true;
	st.r9700_pause.reason    = "maintenance";
	st.r9700_pause.paused_at = 1200;

	auto j_both  = make_queued_job(st, kGpuDevBoth,  301);
	auto j_r9700 = make_queued_job(st, kGpuDevR9700, 302);
	auto j_metal = make_queued_job(st, kGpuDevMetal, 303);
	st.queue.push_back(j_both);
	st.queue.push_back(j_r9700);
	st.queue.push_back(j_metal);

	/* Paused R9700 blocks j_both and j_r9700, and j_both does NOT reserve Metal. */
	auto snap = compute_gpu_reservations(st);
	assert(snap.paused_mask == kGpuDevR9700);
	assert(snap.metal_reserved_by == j_metal.id);
	assert(!try_acquire_gpu_job(st, j_both.id, 1201));
	assert(!try_acquire_gpu_job(st, j_r9700.id, 1202));
	assert(try_acquire_gpu_job(st, j_metal.id, 1203));
	assert(active_gpu_device_mask(st) == kGpuDevMetal);

	/* Unpausing R9700 allows j_both to reserve R9700 (blocking j_r9700 behind it). */
	st.r9700_pause.paused = false;
	snap = compute_gpu_reservations(st);
	assert(snap.paused_mask == 0u);
	assert(snap.reserved_mask == kGpuDevR9700);
	assert(snap.r9700_reserved_by == j_both.id);
	assert(!try_acquire_gpu_job(st, j_r9700.id, 1204));
	assert(!try_acquire_gpu_job(st, j_both.id, 1205)); /* metal still busy */

	/* Once j_metal finishes, j_both acquires both atomically. */
	assert(complete_gpu_job(st, j_metal.id, GpuJobStatus::Succeeded, 0, "", 1210));
	assert(try_acquire_gpu_job(st, j_both.id, 1211));
	assert(active_gpu_device_mask(st) == kGpuDevBoth);

	std::printf("  [PASS] pause_isolation\n");
}

void test_dead_pid_reaping()
{
	GpuSchedState st;
	auto j_active_dead  = make_queued_job(st, kGpuDevMetal, 401);
	auto j_active_alive = make_queued_job(st, kGpuDevR9700, 402);
	auto j_queue_dead   = make_queued_job(st, kGpuDevMetal, 403);
	auto j_queue_alive  = make_queued_job(st, kGpuDevBoth,  404);
	st.queue.push_back(j_active_dead);
	st.queue.push_back(j_active_alive);
	st.queue.push_back(j_queue_dead);
	st.queue.push_back(j_queue_alive);

	assert(try_acquire_gpu_job(st, j_active_dead.id, 1300));
	assert(try_acquire_gpu_job(st, j_active_alive.id, 1301));
	st.yield_state.transition_pid = 405; /* dead transition owner */

	std::set<int64_t> alive = {402, 404};
	auto is_alive = [&](int64_t pid) { return alive.count(pid) > 0u; };

	assert(reap_dead_gpu_entries(st, is_alive, 1350));
	assert(st.active.size() == 1u && st.active[0].id == j_active_alive.id);
	assert(st.queue.size() == 1u && st.queue[0].id == j_queue_alive.id);
	assert(st.yield_state.transition_pid == 0);
	assert(st.history.size() == 2u);

	const GpuJobRecord *dead_act = find_gpu_job(st, j_active_dead.id);
	assert(dead_act != nullptr);
	assert(dead_act->status == GpuJobStatus::Failed);
	assert(dead_act->exit_code == -1);
	assert(dead_act->finished_at == 1350);

	const GpuJobRecord *dead_q = find_gpu_job(st, j_queue_dead.id);
	assert(dead_q != nullptr);
	assert(dead_q->status == GpuJobStatus::Cancelled);
	assert(dead_q->exit_code == -1);
	assert(dead_q->finished_at == 1350);

	/* Second pass with no new dead PIDs is a no-op. */
	assert(!reap_dead_gpu_entries(st, is_alive, 1360));

	/* Dead worker with LIVE child_pgid MUST retain GPU lease until group exits. */
	GpuSchedState st_orphan;
	auto j_orph = make_queued_job(st_orphan, kGpuDevR9700, 9001);
	st_orphan.queue.push_back(j_orph);
	assert(try_acquire_gpu_job(st_orphan, j_orph.id, 1370));
	st_orphan.active[0].child_pgid = 9002;

	std::set<int64_t> alive_orph = {-9002}; /* worker 9001 dead, group -9002 alive */
	auto is_alive_orph = [&](int64_t pid) { return alive_orph.count(pid) > 0u; };
	assert(reap_dead_gpu_entries(st_orphan, is_alive_orph, 1375));
	assert(st_orphan.active.size() == 1u);
	assert(active_gpu_device_mask(st_orphan) == kGpuDevR9700);
	assert(!st_orphan.active[0].error.empty());

	/* Once child_pgid group exits, reaper moves job to history and clears child_pgid. */
	alive_orph.clear();
	assert(reap_dead_gpu_entries(st_orphan, is_alive_orph, 1380));
	assert(st_orphan.active.empty());
	assert(st_orphan.history.size() == 1u);
	assert(st_orphan.history[0].status == GpuJobStatus::Failed);
	assert(st_orphan.history[0].child_pgid == 0);

	std::printf("  [PASS] dead_pid_reaping\n");
}

void test_auto_yield_and_drain_restore_predicates()
{
	GpuSchedState st;
	assert(!should_yield_r9700_services(st));
	assert(!should_restore_r9700_services(st));

	/* Metal-only jobs never trigger R9700 yield. */
	auto j_m = make_queued_job(st, kGpuDevMetal, 501, /*yield=*/true);
	st.queue.push_back(j_m);
	assert(try_acquire_gpu_job(st, j_m.id, 1400));
	assert(!should_yield_r9700_services(st));
	assert(complete_gpu_job(st, j_m.id, GpuJobStatus::Succeeded, 0, "", 1405));

	/* Burst of two R9700 yielding jobs. */
	auto j_r1 = make_queued_job(st, kGpuDevR9700, 502, /*yield=*/true);
	auto j_r2 = make_queued_job(st, kGpuDevR9700, 503, /*yield=*/true);
	st.queue.push_back(j_r1);
	st.queue.push_back(j_r2);
	assert(try_acquire_gpu_job(st, j_r1.id, 1410));

	assert(should_yield_r9700_services(st));
	assert(record_yielded_service_label(st, "com.cinder.loom-serve"));
	assert(!record_yielded_service_label(st, "com.cinder.loom-serve")); /* dedup */
	assert(!record_yielded_service_label(st, ""));
	assert(!should_restore_r9700_services(st));

	/* Completing j_r1 while j_r2 is still queued MUST NOT trigger restore mid-burst. */
	assert(complete_gpu_job(st, j_r1.id, GpuJobStatus::Succeeded, 0, "", 1420));
	assert(!should_restore_r9700_services(st));

	/* Completing j_r2 drains the R9700 queue -> restore now allowed. */
	assert(try_acquire_gpu_job(st, j_r2.id, 1421));
	assert(!should_restore_r9700_services(st));
	assert(complete_gpu_job(st, j_r2.id, GpuJobStatus::Succeeded, 0, "", 1430));
	assert(should_restore_r9700_services(st));

	/* --no-yield active R9700 job does not force yield, but blocks restore if already yielded. */
	auto j_ny = make_queued_job(st, kGpuDevR9700, 504, /*yield=*/false);
	st.queue.push_back(j_ny);
	assert(try_acquire_gpu_job(st, j_ny.id, 1440));
	assert(!should_yield_r9700_services(st));
	assert(!should_restore_r9700_services(st));
	assert(complete_gpu_job(st, j_ny.id, GpuJobStatus::Succeeded, 0, "", 1450));
	assert(should_restore_r9700_services(st));

	/* paused_hold (pause r9700 --stop-services) keeps services yielded until resume. */
	st.yield_state.paused_hold = true;
	assert(should_yield_r9700_services(st));
	assert(!should_restore_r9700_services(st));
	st.yield_state.paused_hold = false;
	assert(should_restore_r9700_services(st));

	/* Paused queued R9700 job without paused_hold does NOT block restore. */
	st.r9700_pause.paused = true;
	auto j_paused = make_queued_job(st, kGpuDevR9700, 505, /*yield=*/true);
	st.queue.push_back(j_paused);
	assert(should_restore_r9700_services(st));
	assert(cancel_queued_gpu_job(st, j_paused.id, 1460));
	assert(st.queue.empty());

	std::printf("  [PASS] auto_yield_and_drain_restore_predicates\n");
}

void test_history_pruning()
{
	GpuSchedState st;
	std::vector<std::string> pruned;

	for (size_t i = 0u; i < kGpuMaxHistoryJobs + 5u; ++i) {
		auto j = make_queued_job(st, kGpuDevMetal, 600 + static_cast<int64_t>(i));
		st.queue.push_back(j);
		assert(try_acquire_gpu_job(st, j.id, 1500 + static_cast<int64_t>(i)));
		assert(complete_gpu_job(st, j.id, GpuJobStatus::Succeeded, 0, "",
					1600 + static_cast<int64_t>(i), &pruned));
	}

	assert(st.history.size() == kGpuMaxHistoryJobs);
	assert(pruned.size() == 5u);
	assert(pruned[0] == "job_0001");
	assert(pruned[1] == "job_0002");
	assert(pruned[4] == "job_0005");
	assert(st.history.front().id == "job_0006");
	assert(st.history.back().id == "job_0055");

	std::printf("  [PASS] history_pruning\n");
}

void test_json_roundtrip_and_atomic_persistence()
{
	const std::string root = make_temp_dir("persist");
	const std::string state_dir = root + "/nested/gpu_state";
	std::string err;

	assert(ensure_safe_gpu_state_dir(state_dir, err) == 0);
	struct stat st_dir {};
	assert(::lstat(state_dir.c_str(), &st_dir) == 0);
	assert(S_ISDIR(st_dir.st_mode));
	assert((st_dir.st_mode & 0777) == 0700);
	assert(::lstat((state_dir + "/jobs").c_str(), &st_dir) == 0);
	assert((st_dir.st_mode & 0777) == 0700);

	/* Overly broad permissions get tightened to 0700. */
	assert(::chmod(state_dir.c_str(), 0755) == 0);
	assert(ensure_safe_gpu_state_dir(state_dir, err) == 0);
	assert(::lstat(state_dir.c_str(), &st_dir) == 0);
	assert((st_dir.st_mode & 0777) == 0700);

	/* Loading nonexistent state.json returns empty default state. */
	const std::string state_file = state_dir + "/state.json";
	GpuSchedState loaded;
	assert(load_gpu_sched_state_file(state_file, loaded, err) == 0);
	assert(loaded.next_job_id == 1u);
	assert(loaded.active.empty() && loaded.queue.empty() && loaded.history.empty());

	/* Populate rich state and persist atomically. */
	GpuSchedState orig;
	orig.metal_pause.paused    = true;
	orig.metal_pause.reason    = "thermal check";
	orig.metal_pause.paused_at = 1700;
	auto ja = make_queued_job(orig, kGpuDevR9700, 701, true, GpuJobMode::Async, "bench");
	ja.child_pgid = 7010;
	ja.log_path   = state_dir + "/jobs/job_0001.log";
	ja.argv       = {"/usr/bin/env", "FOO=bar", "echo", "hello world"};
	orig.queue.push_back(ja);
	assert(try_acquire_gpu_job(orig, ja.id, 1710));

	auto jq = make_queued_job(orig, kGpuDevBoth, 702, false, GpuJobMode::Sync, "dual");
	jq.cancel_requested = true;
	orig.queue.push_back(jq);

	auto jh = make_queued_job(orig, kGpuDevMetal, 703, true, GpuJobMode::Sync, "done");
	jh.status      = GpuJobStatus::Failed;
	jh.exit_code   = 42;
	jh.finished_at = 1720;
	jh.error       = "non-zero exit";
	orig.history.push_back(jh);

	record_yielded_service_label(orig, "com.cinder.loom-serve");
	record_yielded_service_label(orig, "com.cinder.serve");
	orig.yield_state.paused_hold    = true;
	orig.yield_state.transition_pid = 799;

	assert(save_gpu_sched_state_file_atomic(state_file, orig, err) == 0);

	struct stat st_file {};
	assert(::lstat(state_file.c_str(), &st_file) == 0);
	assert((st_file.st_mode & 0777) == 0600);

	assert(load_gpu_sched_state_file(state_file, loaded, err) == 0);
	assert(loaded.next_job_id == orig.next_job_id);
	assert(loaded.metal_pause.paused == true);
	assert(loaded.metal_pause.reason == "thermal check");
	assert(loaded.metal_pause.paused_at == 1700);
	assert(loaded.r9700_pause.paused == false);
	assert(loaded.active.size() == 1u);
	assert(loaded.active[0].id == ja.id);
	assert(loaded.active[0].mode == GpuJobMode::Async);
	assert(loaded.active[0].status == GpuJobStatus::Running);
	assert(loaded.active[0].child_pgid == 7010);
	assert(loaded.active[0].argv == ja.argv);
	assert(loaded.active[0].log_path == ja.log_path);
	assert(loaded.queue.size() == 1u);
	assert(loaded.queue[0].id == jq.id);
	assert(loaded.queue[0].devices == kGpuDevBoth);
	assert(loaded.queue[0].yield_services == false);
	assert(loaded.queue[0].cancel_requested == true);
	assert(loaded.history.size() == 1u);
	assert(loaded.history[0].exit_code == 42);
	assert(loaded.history[0].error == "non-zero exit");
	assert(loaded.yield_state.yielded_labels.size() == 2u);
	assert(loaded.yield_state.paused_hold == true);
	assert(loaded.yield_state.transition_pid == 799);

	/* Reject invalid schema_version / invalid job id / bad device_mask. */
	JsonValue bad_ver = gpu_sched_state_to_json(orig);
	bad_ver["schema_version"] = 99;
	assert(gpu_sched_state_from_json(bad_ver, loaded, err) == -EINVAL);

	JsonValue bad_job = gpu_job_to_json(ja);
	bad_job["id"] = "../escape";
	GpuJobRecord dummy;
	assert(gpu_job_from_json(bad_job, dummy, err) == -EINVAL);

	JsonValue bad_mask = gpu_job_to_json(ja);
	bad_mask["device_mask"] = 0x10;
	assert(gpu_job_from_json(bad_mask, dummy, err) == -EINVAL);

	/* Reject out-of-range / non-integer PIDs and PGIDs. */
	for (const char *field : {"worker_pid", "child_pgid"}) {
		for (int64_t bad_v : {int64_t(1), int64_t(-1), int64_t(2147483648LL), int64_t(4294967297LL)}) {
			JsonValue bj = gpu_job_to_json(ja);
			bj[field] = bad_v;
			assert(gpu_job_from_json(bj, dummy, err) == -EINVAL);
		}
		JsonValue bj_flt = gpu_job_to_json(ja);
		bj_flt[field] = 1.5;
		assert(gpu_job_from_json(bj_flt, dummy, err) == -EINVAL);
	}
	{
		JsonValue bad_tp = gpu_sched_state_to_json(orig);
		bad_tp["yield_state"]["transition_pid"] = 1;
		assert(gpu_sched_state_from_json(bad_tp, loaded, err) == -EINVAL);
	}

	/* Reject duplicate job IDs, next_job_id <= max_id, next_job_id > ceiling, and list-status mismatches. */
	{
		JsonValue dup = gpu_sched_state_to_json(orig);
		dup["history"].push_back(gpu_job_to_json(jh)); /* duplicate jh.id */
		assert(gpu_sched_state_from_json(dup, loaded, err) == -EINVAL);
	}
	{
		JsonValue low_next = gpu_sched_state_to_json(orig);
		low_next["next_job_id"] = 2; /* <= existing job_0003 */
		assert(gpu_sched_state_from_json(low_next, loaded, err) == -EINVAL);
	}
	{
		JsonValue huge_next = gpu_sched_state_to_json(orig);
		huge_next["next_job_id"] = static_cast<int64_t>(kGpuMaxJobId + 1u);
		assert(gpu_sched_state_from_json(huge_next, loaded, err) == -EINVAL);
	}
	{
		GpuSchedState cap_st;
		cap_st.next_job_id = kGpuMaxJobId + 1u;
		assert(allocate_next_gpu_job_id(cap_st).empty());
	}
	{
		JsonValue bad_act = gpu_sched_state_to_json(orig);
		bad_act["active"].as_array()[0]["status"] = "queued";
		assert(gpu_sched_state_from_json(bad_act, loaded, err) == -EINVAL);
	}
	{
		JsonValue bad_q = gpu_sched_state_to_json(orig);
		bad_q["queue"].as_array()[0]["status"] = "running";
		assert(gpu_sched_state_from_json(bad_q, loaded, err) == -EINVAL);
	}
	{
		JsonValue bad_h = gpu_sched_state_to_json(orig);
		bad_h["history"].as_array()[0]["status"] = "running";
		assert(gpu_sched_state_from_json(bad_h, loaded, err) == -EINVAL);
	}

	/* Reject symlink state dir, symlink jobs dir, regular-file state dir, symlink state.json. */
	const std::string real_target = root + "/real_target";
	assert(::mkdir(real_target.c_str(), 0700) == 0);
	const std::string link_dir = root + "/symlink_state";
	assert(::symlink(real_target.c_str(), link_dir.c_str()) == 0);
	assert(ensure_safe_gpu_state_dir(link_dir, err) == -EPERM);

	const std::string bad_jobs_parent = root + "/bad_jobs_parent";
	assert(::mkdir(bad_jobs_parent.c_str(), 0700) == 0);
	assert(::symlink(real_target.c_str(), (bad_jobs_parent + "/jobs").c_str()) == 0);
	assert(ensure_safe_gpu_state_dir(bad_jobs_parent, err) == -EPERM);

	const std::string reg_file = root + "/not_a_dir";
	{
		std::ofstream ofs(reg_file);
		ofs << "x";
	}
	assert(ensure_safe_gpu_state_dir(reg_file, err) == -ENOTDIR);

	const std::string link_state = root + "/link_state.json";
	assert(::symlink(state_file.c_str(), link_state.c_str()) == 0);
	assert(load_gpu_sched_state_file(link_state, loaded, err) == -ELOOP);

	const std::string corrupt_state = root + "/corrupt_state.json";
	{
		std::ofstream ofs(corrupt_state);
		ofs << "{not valid json";
	}
	assert(load_gpu_sched_state_file(corrupt_state, loaded, err) == -EINVAL);

	/* Reject empty (0-byte) truncated state.json and group-writable state.json. */
	const std::string empty_state = root + "/empty_state.json";
	{
		std::ofstream ofs(empty_state);
	}
	assert(load_gpu_sched_state_file(empty_state, loaded, err) == -EINVAL);

	const std::string writable_state = root + "/writable_state.json";
	assert(save_gpu_sched_state_file_atomic(writable_state, orig, err) == 0);
	assert(::chmod(writable_state.c_str(), 0620) == 0);
	assert(load_gpu_sched_state_file(writable_state, loaded, err) == -EPERM);

	/* Stale temp file collision (EEXIST) recovers cleanly via sequence retry. */
	const std::string retry_state = root + "/retry_state.json";
	for (int k = 0; k < 8; ++k) {
		const std::string stale = retry_state + ".tmp." +
			std::to_string(static_cast<unsigned long>(::getpid())) + "." +
			std::to_string(k);
		std::ofstream ofs(stale);
		ofs << "stale";
	}
	assert(save_gpu_sched_state_file_atomic(retry_state, orig, err) == 0);
	assert(load_gpu_sched_state_file(retry_state, loaded, err) == 0);

	rm_rf(root);
	std::printf("  [PASS] json_roundtrip_and_atomic_persistence\n");
}

void test_cuda_device_scheduling_and_legacy_json()
{
	GpuSchedState st;

	/* 1. Metal and CUDA single-device jobs run in parallel. */
	auto jm = make_queued_job(st, kGpuDevMetal, 1001, false, GpuJobMode::Sync, "metal-1");
	auto jc = make_queued_job(st, kGpuDevCuda,  1002, true,  GpuJobMode::Sync, "cuda-1");
	st.queue.push_back(jm);
	st.queue.push_back(jc);
	assert(try_acquire_gpu_job(st, jm.id, 100));
	assert(try_acquire_gpu_job(st, jc.id, 101));
	assert(active_gpu_device_mask(st) == (kGpuDevMetal | kGpuDevCuda));
	assert(should_yield_r9700_services(st));
	record_yielded_service_label(st, "com.cinder.serve");
	assert(!should_restore_r9700_services(st));

	auto snap = compute_gpu_reservations(st);
	assert(snap.metal_active_id == jm.id);
	assert(snap.cuda_active_id == jc.id);

	/* 2. Queued CUDA job prevents service restore after active CUDA job completes. */
	auto jc2 = make_queued_job(st, kGpuDevCuda, 1003, true, GpuJobMode::Sync, "cuda-2");
	st.queue.push_back(jc2);
	assert(complete_gpu_job(st, jc.id, GpuJobStatus::Succeeded, 0, "", 110, nullptr));
	assert(!should_restore_r9700_services(st));

	/* 3. Pausing CUDA blocks CUDA without blocking R9700; restores services when no unpaused external job waits. */
	st.cuda_pause.paused = true;
	st.cuda_pause.reason = "maintenance";
	assert((paused_gpu_device_mask(st) & kGpuDevCuda) != 0u);
	assert(!try_acquire_gpu_job(st, jc2.id, 120));
	assert(should_restore_r9700_services(st));

	auto jr = make_queued_job(st, kGpuDevR9700, 1004, false, GpuJobMode::Sync, "r9700-1");
	st.queue.push_back(jr);
	assert(try_acquire_gpu_job(st, jr.id, 121));

	/* 4. Unpaused FIFO reservation for metal,cuda holds free CUDA when unpaused. */
	st.cuda_pause.paused = false;
	assert(complete_gpu_job(st, jm.id, GpuJobStatus::Succeeded, 0, "", 130, nullptr));
	assert(cancel_queued_gpu_job(st, jc2.id, 131, nullptr));
	auto jmc = make_queued_job(st, kGpuDevMetal | kGpuDevCuda, 1005, true, GpuJobMode::Sync, "metal-cuda");
	st.queue.push_back(jmc);
	snap = compute_gpu_reservations(st);
	assert(snap.cuda_reserved_by == jmc.id);
	assert(snap.metal_reserved_by == jmc.id);

	/* 5. Legacy state.json without pauses.cuda loads cleanly. */
	std::string err;
	JsonValue legacy_root = JsonValue::make_object();
	legacy_root["schema_version"] = 1;
	legacy_root["next_job_id"]    = 2;
	JsonValue pauses = JsonValue::make_object();
	JsonValue mp = JsonValue::make_object();
	mp["paused"] = false;
	pauses["metal"] = mp;
	pauses["r9700"] = mp;
	legacy_root["pauses"] = std::move(pauses);
	GpuSchedState loaded;
	assert(gpu_sched_state_from_json(legacy_root, loaded, err) == 0);
	assert(!loaded.cuda_pause.paused);

	/* 6. Round-trip with cuda_pause set preserves it. */
	st.cuda_pause.paused = true;
	st.cuda_pause.reason = "bench";
	st.cuda_pause.paused_at = 999;
	JsonValue encoded = gpu_sched_state_to_json(st);
	GpuSchedState decoded;
	assert(gpu_sched_state_from_json(encoded, decoded, err) == 0);
	assert(decoded.cuda_pause.paused && decoded.cuda_pause.reason == "bench" &&
	       decoded.cuda_pause.paused_at == 999);

	std::printf("  [PASS] cuda_device_scheduling_and_legacy_json\n");
}

} /* namespace */

int main()
{
	std::printf("Running Cinder GPU scheduler state tests...\n");
	test_device_spec_and_job_id();
	test_parallel_single_device_acquisition();
	test_strict_fifo_both_reservation();
	test_pause_isolation();
	test_dead_pid_reaping();
	test_auto_yield_and_drain_restore_predicates();
	test_history_pruning();
	test_json_roundtrip_and_atomic_persistence();
	test_cuda_device_scheduling_and_legacy_json();
	std::printf("All Cinder GPU scheduler state tests passed.\n");
	return 0;
}
