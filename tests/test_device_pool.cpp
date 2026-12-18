/*
 * Cinder CLI unit tests: tests/test_device_pool.cpp
 *
 * Deterministic, zero-GPU tests for src/cli/cinder_device_pool.{h,cpp}:
 *   - the pool state machine (concurrent metal + hip residency, device-scoped LRU eviction,
 *     pinning and spill-over, load coalescing, busy waits, idle reaping, crash recovery,
 *     memory release, hot reload, shutdown) driven by a fake clock and a fake child launcher
 *   - cinder-serve argument construction
 *   - the production POSIX child operations against a real process (this test binary re-executes
 *     itself as a stub `cinder-serve`): process group, per-child bearer token, scrubbed router
 *     environment, port-file + public /health + authenticated /v1/models readiness, symlink-safe
 *     logs, SIGTERM -> SIGKILL escalation, crash detection, cancellation
 */
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router_config.h"
#include "json.h"
#include "lora.h"
#include "model_fit.h"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mach-o/dyld.h>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <set>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace {

#define CHECK(cond)                                                                         \
	do {                                                                                \
		if (!(cond)) {                                                              \
			std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
			std::abort();                                                       \
		}                                                                           \
	} while (0)

#define CHECK_STR(actual, expected)                                                         \
	do {                                                                                \
		const std::string a_ = (actual);                                            \
		const std::string e_ = (expected);                                          \
		if (a_ != e_) {                                                             \
			std::fprintf(stderr,                                                \
				     "%s:%d: CHECK_STR failed: %s\n  actual:   %s\n  expected: %s\n", \
				     __FILE__, __LINE__, #actual, a_.c_str(), e_.c_str()); \
			std::abort();                                                       \
		}                                                                           \
	} while (0)

#define CHECK_CONTAINS(haystack, needle)                                                    \
	do {                                                                                \
		const std::string h_ = (haystack);                                          \
		const std::string n_ = (needle);                                            \
		if (h_.find(n_) == std::string::npos) {                                     \
			std::fprintf(stderr,                                                \
				     "%s:%d: CHECK_CONTAINS failed\n  text:   %s\n  needle: %s\n", \
				     __FILE__, __LINE__, h_.c_str(), n_.c_str());           \
			std::abort();                                                       \
		}                                                                           \
	} while (0)

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kMiB = 1024ull * 1024ull;

template <typename Pred>
bool wait_for(Pred pred, int timeout_ms = 5000)
{
	const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (!pred()) {
		if (std::chrono::steady_clock::now() > end)
			return false;
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	return true;
}

/* ---- fake cluster -------------------------------------------------------------------------- */

HardwareProfile make_mac64_r9700()
{
	HardwareProfile hw;
	hw.host_ram_bytes          = 64ull * kGiB;
	hw.metal_working_set_bytes = 48ull * kGiB; /* 90% -> 43.2 GiB budget */
	hw.hip_available           = true;
	hw.hip_vram_total_bytes    = 32ull * kGiB; /* 87.5% * 0.9 -> ~23.5 GiB usable */
	hw.hip_vram_free_bytes     = 31ull * kGiB;
	hw.hip_dart_pool_bytes     = 2047ull * kMiB;
	return hw;
}

/* A dense model whose placement bytes equal its weights exactly (no KV, state or overhead), so
 * reservations in these tests are plain arithmetic. 12.5% of the weights sit outside the layers. */
ModelFootprint make_footprint(uint64_t weight_bytes, uint32_t layers = 32u)
{
	ModelFootprint fp;
	fp.arch                   = ArchKind::Qwen3;
	fp.weight_format_label    = "test";
	fp.n_layers               = layers;
	fp.max_model_context      = 32768u;
	fp.total_weight_bytes     = weight_bytes;
	fp.shared_trunk_bytes     = weight_bytes;
	fp.per_layer_bytes.assign(layers, weight_bytes / 8u * 7u / layers);
	return fp;
}

struct FakeCluster {
	std::mutex                            mu;
	std::atomic<int64_t>                  clock{1000000};
	HardwareProfile                       hw = make_mac64_r9700();
	std::map<std::string, ModelFootprint> footprints; /* by model path */
	std::vector<std::string>              events;     /* "spawn:<id>", "stop:<id>" in call order */
	std::map<pid_t, std::string>          live;       /* pid -> model id */
	std::map<pid_t, std::string>          tokens;     /* pid -> token handed to the child */
	std::map<pid_t, std::string>          modes;      /* pid -> chosen mode name */
	std::map<pid_t, std::vector<std::string>> args; /* pid -> cinder-serve arguments it was launched with */
	std::set<pid_t>                       dead;       /* crashed: is_alive() == false */
	std::set<std::string>                 fail_spawn; /* model ids whose spawn fails */
	std::function<void(const std::string &)> spawn_gate; /* runs inside spawn, without `mu` held */
	std::function<void(const std::string &)> inspect_gate; /* runs inside inspect_model (model path), without `mu` */
	std::function<void()>                 on_cancel;
	bool                                  report_pid_on_failure = false;
	pid_t                                 next_pid  = 4000;
	uint16_t                              next_port = 31000;
	int                                   spawn_calls = 0;
	int                                   stop_calls  = 0;
	int                                   inspect_calls = 0;
	int                                   probe_calls = 0;

	ChildProcessOps ops()
	{
		ChildProcessOps o;
		o.spawn_and_wait_ready = [this](const RouterModelConfig &m, const FitPlan &plan, const std::string &token,
						uint16_t &port, pid_t &pid, std::string &err) {
			{
				std::lock_guard<std::mutex> lk(mu);
				events.push_back("spawn:" + m.id);
				++spawn_calls;
			}
			if (spawn_gate)
				spawn_gate(m.id);
			std::lock_guard<std::mutex> lk(mu);
			const pid_t new_pid = next_pid++;
			if (fail_spawn.count(m.id) != 0u) {
				err = "boom: " + m.id + " exited during startup";
				if (report_pid_on_failure) {
					live[new_pid] = m.id;
					pid           = new_pid;
				}
				return -EIO;
			}
			live[new_pid]   = m.id;
			tokens[new_pid] = token;
			modes[new_pid]  = fit_exec_mode_name(plan.chosen_mode);
			args[new_pid]   = build_child_serve_args(m, plan, "/run/" + child_runtime_stem(m.id) + ".port");
			port            = next_port++;
			pid             = new_pid;
			return 0;
		};
		o.stop_and_reap = [this](pid_t pid) {
			std::lock_guard<std::mutex> lk(mu);
			auto it = live.find(pid);
			events.push_back("stop:" + (it != live.end() ? it->second : std::string("?")));
			++stop_calls;
			if (it != live.end())
				live.erase(it);
			dead.erase(pid);
		};
		o.is_alive = [this](pid_t pid) {
			std::lock_guard<std::mutex> lk(mu);
			return live.count(pid) != 0u && dead.count(pid) == 0u;
		};
		o.probe_hardware = [this]() {
			std::lock_guard<std::mutex> lk(mu);
			++probe_calls;
			return hw;
		};
		o.inspect_model = [this](const std::string &path, KvCacheType, KvCacheType, ModelFootprint &out,
					 std::string *err) {
			if (inspect_gate)
				inspect_gate(path);
			std::lock_guard<std::mutex> lk(mu);
			++inspect_calls;
			auto it = footprints.find(path);
			if (it == footprints.end()) {
				if (err)
					*err = "cannot open " + path;
				return -ENOENT;
			}
			out = it->second;
			return 0;
		};
		o.now_ms        = [this]() { return clock.load(); };
		o.cancel_spawns = [this]() {
			if (on_cancel)
				on_cancel();
		};
		return o;
	}

	void advance(int64_t ms) { clock += ms; }
	int  spawns() { std::lock_guard<std::mutex> lk(mu); return spawn_calls; }
	int  stops() { std::lock_guard<std::mutex> lk(mu); return stop_calls; }
	int  live_count() { std::lock_guard<std::mutex> lk(mu); return static_cast<int>(live.size()); }
	void crash(pid_t pid) { std::lock_guard<std::mutex> lk(mu); dead.insert(pid); }
	std::vector<std::string> event_log() { std::lock_guard<std::mutex> lk(mu); return events; }
	std::vector<std::string> args_of(pid_t pid) { std::lock_guard<std::mutex> lk(mu); return args[pid]; }
	int event_index(const std::string &event)
	{
		std::lock_guard<std::mutex> lk(mu);
		for (size_t i = 0u; i < events.size(); ++i) {
			if (events[i] == event)
				return static_cast<int>(i);
		}
		return -1;
	}
	int count_events(const std::string &event)
	{
		std::lock_guard<std::mutex> lk(mu);
		int n = 0;
		for (const auto &e : events)
			n += (e == event) ? 1 : 0;
		return n;
	}
};

/* mode: "auto" | "metal" | "hip" | "cpu" | "layer-split" | "expert-split" | "prefill-decode" */
RouterModelConfig make_model(FakeCluster &c, const std::string &id, uint64_t weight_bytes, const std::string &mode,
			     bool pin = false, std::optional<uint32_t> ttl = std::nullopt)
{
	RouterModelConfig m;
	m.id         = id;
	m.model      = id;
	m.model_path = "mem://" + id;
	if (mode == "auto") {
		m.mode_auto = true;
	} else {
		m.mode_auto = false;
		if (mode == "metal")               m.mode = FitExecMode::SingleMetal;
		else if (mode == "hip")            m.mode = FitExecMode::SingleHip;
		else if (mode == "cpu")            m.mode = FitExecMode::SingleCpu;
		else if (mode == "layer-split")    m.mode = FitExecMode::LayerSplit;
		else if (mode == "expert-split")   m.mode = FitExecMode::ExpertSplit;
		else if (mode == "prefill-decode") m.mode = FitExecMode::PrefillDecode;
		else if (mode == "prefill-accel")
			m.mode = FitExecMode::PrefillAccel;
		else CHECK(!"unknown test mode");
	}
	m.pin          = pin;
	m.idle_ttl_sec = ttl;
	c.footprints[m.model_path] = make_footprint(weight_bytes);
	return m;
}

RouterConfig make_config(std::vector<RouterModelConfig> models, uint32_t max_loaded = 8u, uint32_t idle_ttl = 600u)
{
	RouterConfig cfg;
	cfg.max_loaded   = max_loaded;
	cfg.idle_ttl_sec = idle_ttl;
	cfg.models       = std::move(models);
	return cfg;
}

void init_ok(DevicePoolManager &pool, const RouterConfig &cfg)
{
	std::string err;
	if (pool.init(cfg, &err) != 0) {
		std::fprintf(stderr, "init failed: %s\n", err.c_str());
		std::abort();
	}
}

const SlotStatus &slot_of(const PoolStatusSnapshot &snap, const std::string &id)
{
	for (const auto &s : snap.slots) {
		if (s.id == id)
			return s;
	}
	std::fprintf(stderr, "snapshot has no slot '%s'\n", id.c_str());
	std::abort();
}

bool has_slot(const PoolStatusSnapshot &snap, const std::string &id)
{
	for (const auto &s : snap.slots) {
		if (s.id == id)
			return true;
	}
	return false;
}

/* Value following `flag` in a cinder-serve argument list, or "<absent>". */
std::string flag_value(const std::vector<std::string> &args, const std::string &flag)
{
	for (size_t i = 0u; i + 1u < args.size(); ++i) {
		if (args[i] == flag)
			return args[i + 1u];
	}
	return "<absent>";
}

/* Parks the thread that calls block() until release(); wait_entered() returns once one has. */
struct Gate {
	std::mutex              mu;
	std::condition_variable cv;
	bool                    entered  = false;
	bool                    released = false;

	void block()
	{
		std::unique_lock<std::mutex> lk(mu);
		entered = true;
		cv.notify_all();
		cv.wait(lk, [&] { return released; });
	}
	void wait_entered()
	{
		std::unique_lock<std::mutex> lk(mu);
		cv.wait(lk, [&] { return entered; });
	}
	void release()
	{
		{
			std::lock_guard<std::mutex> lk(mu);
			released = true;
		}
		cv.notify_all();
	}
};

/* ---- scenarios ----------------------------------------------------------------------------- */

void test_concurrent_multi_device_hosting()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "small-metal", 4 * kGiB, "metal"),
				   make_model(c, "coder-hip", 20 * kGiB, "hip")}));

	AcquireResult a = pool.acquire("small-metal", 1000u);
	AcquireResult b = pool.acquire("coder-hip", 1000u);
	CHECK(a.ok() && a.cold_load && b.ok() && b.cold_load);
	CHECK(a.plan.chosen_mode == FitExecMode::SingleMetal && b.plan.chosen_mode == FitExecMode::SingleHip);
	CHECK(a.lease.valid() && b.lease.valid());
	CHECK(a.lease.pid() != b.lease.pid() && a.lease.port() != b.lease.port());
	CHECK(a.lease.child_token().size() == 64u && a.lease.child_token() != b.lease.child_token());
	CHECK_STR(c.tokens[a.lease.pid()], a.lease.child_token()); /* the child got the same token the lease holds */

	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "small-metal").state == SlotState::Ready);
	CHECK(slot_of(snap, "coder-hip").state == SlotState::Ready);
	CHECK(snap.metal_reserved_bytes == 4 * kGiB && snap.hip_reserved_bytes == 20 * kGiB);
	CHECK(slot_of(snap, "small-metal").metal_reserved_bytes == 4 * kGiB);
	CHECK(slot_of(snap, "small-metal").hip_reserved_bytes == 0u);
	CHECK(slot_of(snap, "coder-hip").hip_reserved_bytes == 20 * kGiB);
	CHECK(snap.metal_budget_bytes == fit_resolve_metal_budget_bytes(0.0f, c.hw.metal_working_set_bytes));
	CHECK(snap.hip_budget_bytes == fit_resolve_hip_usable_bytes(0.0f, c.hw.hip_vram_total_bytes));
	CHECK(snap.loaded_count == 2u && snap.evictions_total == 0u && snap.cold_loads_total == 2u);
	CHECK(c.spawns() == 2 && c.stops() == 0);

	/* A second request for a Ready model is a hot hit: same child, no spawn. */
	AcquireResult a2 = pool.acquire("small-metal", 0u);
	CHECK(a2.ok() && !a2.cold_load);
	CHECK(a2.lease.port() == a.lease.port() && a2.lease.pid() == a.lease.pid());
	CHECK_STR(a2.lease.child_token(), a.lease.child_token());
	CHECK(c.spawns() == 2);
	CHECK(slot_of(pool.snapshot(), "small-metal").active_requests == 2u);
	a2.lease.release();
	a2.lease.release(); /* idempotent */
	CHECK(slot_of(pool.snapshot(), "small-metal").active_requests == 1u);

	std::printf("  [PASS] concurrent metal + hip residency, hot hits, per-child tokens\n");
}

void test_device_scoped_lru_eviction()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "small-metal", 4 * kGiB, "metal"),
				   make_model(c, "coder-hip", 20 * kGiB, "hip"),
				   make_model(c, "coder2-hip", 20 * kGiB, "hip")}));
	{
		AcquireResult a = pool.acquire("small-metal", 1000u);
		c.advance(1000);
		AcquireResult b = pool.acquire("coder-hip", 1000u);
		CHECK(a.ok() && b.ok());
	} /* both leases released: idle */

	c.advance(1000);
	AcquireResult r = pool.acquire("coder2-hip", 1000u);
	CHECK(r.ok() && r.cold_load && r.evicted == 1u);

	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "coder-hip").state == SlotState::Unloaded);
	CHECK(slot_of(snap, "coder-hip").hip_reserved_bytes == 0u);
	CHECK(slot_of(snap, "coder2-hip").state == SlotState::Ready);
	CHECK(slot_of(snap, "small-metal").state == SlotState::Ready); /* the metal pool was not touched */
	CHECK(snap.metal_reserved_bytes == 4 * kGiB && snap.hip_reserved_bytes == 20 * kGiB);
	CHECK(snap.evictions_total == 1u);
	CHECK(c.count_events("stop:small-metal") == 0);

	/* The victim is reaped strictly before the incoming child is spawned. */
	const int stop_idx  = c.event_index("stop:coder-hip");
	const int spawn_idx = c.event_index("spawn:coder2-hip");
	CHECK(stop_idx >= 0 && spawn_idx >= 0 && stop_idx < spawn_idx);

	std::printf("  [PASS] device-scoped LRU eviction leaves the other device untouched; reap precedes spawn\n");
}

void test_lru_order_follows_last_use()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "hip-a", 10 * kGiB, "hip"), make_model(c, "hip-b", 10 * kGiB, "hip"),
				   make_model(c, "hip-c", 10 * kGiB, "hip")}));
	{ auto x = pool.acquire("hip-a", 0u); CHECK(x.ok()); }
	c.advance(1000);
	{ auto x = pool.acquire("hip-b", 0u); CHECK(x.ok()); }
	c.advance(1000);
	{ auto x = pool.acquire("hip-a", 0u); CHECK(x.ok() && !x.cold_load); } /* touch a: now b is the oldest */
	c.advance(1000);

	AcquireResult r = pool.acquire("hip-c", 0u);
	CHECK(r.ok() && r.evicted == 1u);
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "hip-b").state == SlotState::Unloaded);
	CHECK(slot_of(snap, "hip-a").state == SlotState::Ready && slot_of(snap, "hip-c").state == SlotState::Ready);

	std::printf("  [PASS] LRU victim is the least recently used model, including hot-hit touches\n");
}

void test_unified_eviction_across_both_pools()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "mid-metal", 36 * kGiB, "metal"),
				   make_model(c, "small-metal", 4 * kGiB, "metal"),
				   make_model(c, "coder-hip", 20 * kGiB, "hip"),
				   make_model(c, "big-split", 30 * kGiB, "layer-split")}));
	for (const char *id : {"mid-metal", "small-metal", "coder-hip"}) {
		{ auto l = pool.acquire(id, 0u); CHECK(l.ok()); }
		c.advance(1000);
	}
	PoolStatusSnapshot before = pool.snapshot();
	CHECK(before.metal_reserved_bytes == 40 * kGiB && before.hip_reserved_bytes == 20 * kGiB);

	/* A layer split needs ~23 GiB of R9700 and ~7 GiB of Metal; both devices are short. */
	AcquireResult r = pool.acquire("big-split", 0u);
	CHECK(r.ok());
	CHECK(r.plan.chosen_mode == FitExecMode::LayerSplit && r.plan.metal_bytes > 0u && r.plan.hip_bytes > 0u);

	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "coder-hip").state == SlotState::Unloaded);   /* HIP was short: LRU holder evicted */
	CHECK(slot_of(snap, "mid-metal").state == SlotState::Unloaded);   /* Metal was short: oldest holder evicted */
	CHECK(slot_of(snap, "small-metal").state == SlotState::Ready);    /* ... and no more than needed */
	CHECK(slot_of(snap, "big-split").state == SlotState::Ready);
	CHECK(slot_of(snap, "big-split").metal_reserved_bytes == r.plan.metal_bytes);
	CHECK(slot_of(snap, "big-split").hip_reserved_bytes == r.plan.hip_bytes);
	CHECK(snap.metal_reserved_bytes == 4 * kGiB + r.plan.metal_bytes);
	CHECK(snap.hip_reserved_bytes == r.plan.hip_bytes);
	CHECK(r.evicted == 2u && snap.evictions_total == 2u);
	const int spawn_idx = c.event_index("spawn:big-split");
	CHECK(c.event_index("stop:coder-hip") < spawn_idx && c.event_index("stop:mid-metal") < spawn_idx);

	std::printf("  [PASS] unified (layer-split) load evicts idle models from whichever pool is short\n");
}

void test_explicit_split_reservations()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	/* Layer split with the GPUs reversed (by default the R9700 comes first) and a fixed split layer. */
	RouterModelConfig layers = make_model(c, "rev-layers", 30 * kGiB, "layer-split");
	layers.first_gpu   = FitGpuChoice::Metal;
	layers.second_gpu  = FitGpuChoice::Hip;
	layers.split_layer = 8u;
	/* Expert split with the GPUs reversed (by default Metal hosts the trunk) and a fixed ratio. */
	RouterModelConfig experts = make_model(c, "rev-experts", 20 * kGiB, "expert-split");
	experts.first_gpu    = FitGpuChoice::Hip;
	experts.second_gpu   = FitGpuChoice::Metal;
	experts.expert_ratio = 0.25;
	ModelFootprint moe      = make_footprint(20 * kGiB);
	moe.is_moe              = true;
	moe.n_experts           = 8u;
	moe.shared_trunk_bytes  = 4 * kGiB;
	moe.routed_expert_bytes = 16 * kGiB;
	c.footprints[experts.model_path] = moe;
	init_ok(pool, make_config({layers, experts}));

	/* make_footprint(): 32 equal layers hold 7/8 of the weights, the embedding goes with the first
	 * GPU and the head with the second. Metal: embedding + layers 0..7; R9700: layers 8..31 + head. */
	AcquireResult l = pool.acquire("rev-layers", 0u);
	CHECK(l.ok() && l.plan.chosen_mode == FitExecMode::LayerSplit);
	const uint64_t     layer = 30 * kGiB / 8u * 7u / 32u;
	const uint64_t     edge  = (30 * kGiB - 32u * layer) / 2u;
	PoolStatusSnapshot snap  = pool.snapshot();
	CHECK(slot_of(snap, "rev-layers").metal_reserved_bytes == edge + 8u * layer);
	CHECK(slot_of(snap, "rev-layers").hip_reserved_bytes == edge + 24u * layer);
	/* ... which is exactly the layout the child is launched with. */
	std::vector<std::string> args = c.args_of(l.lease.pid());
	CHECK_STR(flag_value(args, "--mode"), "layer-split");
	CHECK_STR(flag_value(args, "--first-gpu"), "metal");
	CHECK_STR(flag_value(args, "--second-gpu"), "hip");
	CHECK_STR(flag_value(args, "--split-layer"), "8");
	l.lease.release();

	/* The R9700 hosts the 4 GiB trunk + 6 of the 8 experts, Metal the other 2 experts. */
	AcquireResult e = pool.acquire("rev-experts", 0u);
	CHECK(e.ok() && e.plan.chosen_mode == FitExecMode::ExpertSplit);
	snap = pool.snapshot();
	CHECK(slot_of(snap, "rev-experts").hip_reserved_bytes == 16 * kGiB);
	CHECK(slot_of(snap, "rev-experts").metal_reserved_bytes == 4 * kGiB);
	args = c.args_of(e.lease.pid());
	CHECK_STR(flag_value(args, "--first-gpu"), "hip");
	CHECK_STR(flag_value(args, "--second-gpu"), "metal");
	CHECK_STR(flag_value(args, "--expert-ratio"), "0.25");

	e.lease.release();

	/* Explicit prefill-accel reserves full model on Metal + partial [0, K) on R9700 and forwards flags. */
	{
		FakeCluster c_pa;
		DevicePoolManager pool_pa(c_pa.ops());
		RouterModelConfig pa = make_model(c_pa, "big-pa", 30 * kGiB, "prefill-accel");
		pa.prefill_gpu = FitGpuChoice::Hip;
		pa.decode_gpu = FitGpuChoice::Metal;
		pa.pd_min_prompt_tokens = 512u;
		init_ok(pool_pa, make_config({pa}));
		AcquireResult r = pool_pa.acquire("big-pa", 0u);
		CHECK(r.ok() && r.plan.chosen_mode == FitExecMode::PrefillAccel);
		CHECK(r.plan.split_layer > 0u && r.plan.split_layer < 32u);
		PoolStatusSnapshot ps = pool_pa.snapshot();
		CHECK(slot_of(ps, "big-pa").metal_reserved_bytes >= 30 * kGiB);
		CHECK(slot_of(ps, "big-pa").hip_reserved_bytes > 0u);
		std::vector<std::string> pa_args = c_pa.args_of(r.lease.pid());
		CHECK_STR(flag_value(pa_args, "--mode"), "prefill-accel");
		CHECK_STR(flag_value(pa_args, "--split-layer"), std::to_string(r.plan.split_layer));
		CHECK_STR(flag_value(pa_args, "--prefill-gpu"), "hip");
		CHECK_STR(flag_value(pa_args, "--decode-gpu"), "metal");
		CHECK_STR(flag_value(pa_args, "--pd-min-prompt-tokens"), "512");
	}
	std::printf("  [PASS] explicit split GPUs / split layer / expert ratio: reservations match the launched layout\n");
}

void test_pin_protection_and_spillover()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "coder-hip", 20 * kGiB, "hip", /*pin=*/true),
				   make_model(c, "helper-auto", 8 * kGiB, "auto"),
				   make_model(c, "other-hip", 20 * kGiB, "hip")}));

	/* init() preloaded the pinned model. */
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "coder-hip").state == SlotState::Ready && slot_of(snap, "coder-hip").pinned);
	CHECK(snap.pinned_hip_bytes == 20 * kGiB && snap.pinned_metal_bytes == 0u);
	CHECK(c.spawns() == 1);

	/* An unpinned auto model spills to Metal instead of evicting (or failing against) the pinned one. */
	AcquireResult h = pool.acquire("helper-auto", 0u);
	CHECK(h.ok() && h.plan.chosen_mode == FitExecMode::SingleMetal);
	CHECK(h.plan.metal_bytes == 8 * kGiB && h.plan.hip_bytes == 0u);
	CHECK(c.count_events("stop:coder-hip") == 0);

	/* An explicit single-hip model cannot fit beside the pinned one: fail fast, evict nothing. */
	AcquireResult o = pool.acquire("other-hip", 2000u);
	CHECK(o.error == AcquireError::ModelTooLarge);
	CHECK_CONTAINS(o.message, "single-hip");
	CHECK(!o.lease.valid());
	CHECK(c.spawns() == 2 && c.stops() == 0);
	CHECK(slot_of(pool.snapshot(), "coder-hip").state == SlotState::Ready);

	/* Pinned models are never idle-reaped or evicted, however stale. */
	h.lease.release();
	c.advance(10'000'000);
	pool.reap_idle_now();
	snap = pool.snapshot();
	CHECK(slot_of(snap, "coder-hip").state == SlotState::Ready);
	CHECK(slot_of(snap, "helper-auto").state == SlotState::Unloaded); /* unpinned: reaped */

	std::printf("  [PASS] pin = true: spill-over to Metal, fail-fast for explicit hip, never evicted or reaped\n");
}

void test_startup_pin_overflow()
{
	/* Two pinned explicit single-hip models cannot share the R9700. */
	{
		FakeCluster       c;
		DevicePoolManager pool(c.ops());
		std::string       err;
		const RouterConfig cfg = make_config({make_model(c, "coder-hip", 20 * kGiB, "hip", true),
						      make_model(c, "coder2-hip", 20 * kGiB, "hip", true)});
		CHECK(pool.init(cfg, &err) == -ENOMEM);
		CHECK_CONTAINS(err, "pinned models do not fit");
		CHECK_CONTAINS(err, "hip: pinned_bytes=" + std::to_string(40 * kGiB));
		CHECK_CONTAINS(err, "> budget_bytes=" + std::to_string(fit_resolve_hip_usable_bytes(0.0f, c.hw.hip_vram_total_bytes)));
		CHECK_CONTAINS(err, "coder-hip=" + std::to_string(20 * kGiB));
		CHECK_CONTAINS(err, "coder2-hip=" + std::to_string(20 * kGiB));
		CHECK(c.spawns() == 0 && c.stops() == 0 && c.live_count() == 0); /* validated before anything starts */
		CHECK(pool.acquire("coder-hip", 0u).error == AcquireError::NotFound); /* the failed init left nothing registered */
	}
	/* A pinned model that cannot be placed anywhere. */
	{
		FakeCluster       c;
		DevicePoolManager pool(c.ops());
		std::string       err;
		CHECK(pool.init(make_config({make_model(c, "huge", 100 * kGiB, "auto", true)}), &err) == -ENOMEM);
		CHECK_CONTAINS(err, "pinned model 'huge' cannot be placed on this hardware");
		CHECK(c.spawns() == 0);
	}
	/* More pins than max_loaded. */
	{
		FakeCluster       c;
		DevicePoolManager pool(c.ops());
		std::string       err;
		CHECK(pool.init(make_config({make_model(c, "a", kGiB, "metal", true), make_model(c, "b", kGiB, "metal", true)},
					    /*max_loaded=*/1u), &err) == -ENOMEM);
		CHECK_CONTAINS(err, "2 pinned models exceed max_loaded (1)");
		CHECK(c.spawns() == 0);
	}
	/* Pins that fit are all preloaded, explicit placements planned before auto ones. */
	{
		FakeCluster       c;
		DevicePoolManager pool(c.ops());
		init_ok(pool, make_config({make_model(c, "auto-pin", 8 * kGiB, "auto", true),
					   make_model(c, "hip-pin", 20 * kGiB, "hip", true)}));
		PoolStatusSnapshot snap = pool.snapshot();
		CHECK(slot_of(snap, "hip-pin").plan.chosen_mode == FitExecMode::SingleHip);
		CHECK(slot_of(snap, "auto-pin").plan.chosen_mode == FitExecMode::SingleMetal); /* spilled around hip-pin */
		CHECK(c.spawns() == 2 && c.event_index("spawn:hip-pin") < c.event_index("spawn:auto-pin"));
	}
	/* A pinned child that fails to start aborts init and takes the earlier ones down with it. */
	{
		FakeCluster       c;
		DevicePoolManager pool(c.ops());
		std::string       err;
		c.fail_spawn.insert("second");
		CHECK(pool.init(make_config({make_model(c, "first", kGiB, "metal", true),
					     make_model(c, "second", kGiB, "metal", true)}), &err) == -EIO);
		CHECK_CONTAINS(err, "pinned model 'second' failed to start");
		CHECK_CONTAINS(err, "boom: second exited during startup");
		CHECK(c.live_count() == 0 && c.stops() == 1); /* zero leaked children */
	}
	/* Initialization errors. */
	{
		FakeCluster       c;
		DevicePoolManager pool(c.ops());
		std::string       err;
		RouterConfig      dup = make_config({make_model(c, "a", kGiB, "metal"), make_model(c, "a", kGiB, "metal")});
		CHECK(pool.init(dup, &err) == -EINVAL);
		CHECK_CONTAINS(err, "duplicate model id 'a'");
		RouterConfig      pending = make_config({make_model(c, "p", kGiB, "metal", true)});
		pending.models[0].pending_pull = true;
		CHECK(pool.init(pending, &err) == -ENOENT);
		CHECK_CONTAINS(err, "pinned model 'p' is not cached yet");
		init_ok(pool, make_config({make_model(c, "ok", kGiB, "metal")}));
		CHECK(pool.init(make_config({}), &err) == -EALREADY);
		ChildProcessOps broken = c.ops();
		broken.spawn_and_wait_ready = nullptr;
		DevicePoolManager bad(broken);
		CHECK(bad.init(make_config({}), &err) == -EINVAL);
		CHECK_CONTAINS(err, "incomplete ChildProcessOps");
	}

	std::printf("  [PASS] startup pin validation: exact byte breakdown, no children leaked, preload order\n");
}

void test_load_coalescing()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "coder-hip", 20 * kGiB, "hip")}));

	std::mutex              gate_mu;
	std::condition_variable gate_cv;
	bool                    entered  = false;
	bool                    released = false;
	c.spawn_gate = [&](const std::string &) {
		std::unique_lock<std::mutex> lk(gate_mu);
		entered = true;
		gate_cv.notify_all();
		gate_cv.wait(lk, [&] { return released; });
	};

	AcquireResult r1;
	AcquireResult r2;
	std::thread   t1([&] { r1 = pool.acquire("coder-hip", 10000u); });
	{
		std::unique_lock<std::mutex> lk(gate_mu);
		gate_cv.wait(lk, [&] { return entered; });
	}
	std::thread t2([&] { r2 = pool.acquire("coder-hip", 10000u); });
	std::this_thread::sleep_for(std::chrono::milliseconds(60)); /* let t2 queue behind the load */
	CHECK(slot_of(pool.snapshot(), "coder-hip").state == SlotState::Loading);
	CHECK(c.spawns() == 1);
	{
		std::lock_guard<std::mutex> lk(gate_mu);
		released = true;
	}
	gate_cv.notify_all();
	t1.join();
	t2.join();

	CHECK(r1.ok() && r2.ok());
	CHECK((r1.cold_load ? 1 : 0) + (r2.cold_load ? 1 : 0) == 1); /* exactly one caller started the child */
	CHECK(c.spawns() == 1);                                      /* ... and only one child exists */
	CHECK(r1.lease.port() == r2.lease.port() && r1.lease.pid() == r2.lease.pid());
	CHECK_STR(r1.lease.child_token(), r2.lease.child_token());
	CHECK(slot_of(pool.snapshot(), "coder-hip").active_requests == 2u);

	std::printf("  [PASS] concurrent cold requests coalesce onto a single spawn\n");
}

void test_inspection_waiters()
{
	/* Requests queued behind a checkpoint inspection keep their own deadline, notice the model being
	 * dropped or the router shutting down, and never touch a slot that may be gone when they wake. */
	FakeCluster        c;
	DevicePoolManager  pool(c.ops());
	const RouterConfig cfg = make_config({make_model(c, "slow", 4 * kGiB, "metal"), make_model(c, "other", kGiB, "metal")});
	init_ok(pool, cfg);
	Gate gate;
	c.inspect_gate = [&](const std::string &path) {
		if (path == "mem://slow")
			gate.block();
	};
	AcquireResult first;
	std::thread   inspector([&] { first = pool.acquire("slow", 30000u); });
	gate.wait_entered();

	std::atomic<bool> timed_done{false};
	AcquireResult     timed;
	std::thread       t1([&] {
		timed      = pool.acquire("slow", 100u);
		timed_done = true;
	});
	CHECK(wait_for([&] { return timed_done.load(); }, 3000)); /* the 100 ms deadline holds */
	t1.join();
	CHECK(timed.error == AcquireError::Busy);
	CHECK_CONTAINS(timed.message, "inspected");

	std::atomic<bool> dropped_done{false};
	AcquireResult     dropped;
	std::thread       t2([&] {
		dropped      = pool.acquire("slow", 30000u);
		dropped_done = true;
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(50)); /* let it queue behind the inspection */
	RouterConfig without = cfg;
	without.models.erase(without.models.begin());
	std::string err;
	CHECK(pool.reload_config(without, &err) == 0);
	CHECK(wait_for([&] { return dropped_done.load(); }, 3000)); /* woken by the reload, not the inspection */
	t2.join();
	CHECK(dropped.error == AcquireError::NotFound);

	gate.release();
	inspector.join();
	CHECK(first.error == AcquireError::NotFound); /* dropped while its header was being read */
	pool.reap_idle_now();
	CHECK(!has_slot(pool.snapshot(), "slow")); /* erased once the inspection let go of it */
	CHECK(c.spawns() == 0);

	/* shutdown_all() wakes requests queued behind an inspection. */
	FakeCluster       c2;
	DevicePoolManager pool2(c2.ops());
	init_ok(pool2, make_config({make_model(c2, "slow", 4 * kGiB, "metal")}));
	Gate gate2;
	c2.inspect_gate = [&](const std::string &) { gate2.block(); };
	AcquireResult first2;
	std::thread   inspector2([&] { first2 = pool2.acquire("slow", 30000u); });
	gate2.wait_entered();
	std::atomic<bool> waiter_done{false};
	AcquireResult     waiter;
	std::thread       t3([&] {
		waiter      = pool2.acquire("slow", 30000u);
		waiter_done = true;
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	pool2.shutdown_all();
	CHECK(wait_for([&] { return waiter_done.load(); }, 3000));
	t3.join();
	CHECK(waiter.error == AcquireError::ShuttingDown);
	gate2.release();
	inspector2.join();
	CHECK(first2.error == AcquireError::ShuttingDown);

	std::printf("  [PASS] requests queued behind an inspection: own deadline, model dropped, shutdown\n");
}

void test_busy_wait_and_timeout()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "coder-hip", 20 * kGiB, "hip"),
				   make_model(c, "coder2-hip", 20 * kGiB, "hip")}));

	AcquireResult holder = pool.acquire("coder-hip", 1000u);
	CHECK(holder.ok());

	/* The only way to make room is to evict a model that is serving a request: wait, then give up. */
	const auto    t0 = std::chrono::steady_clock::now();
	AcquireResult busy = pool.acquire("coder2-hip", 150u);
	const auto    waited = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
	CHECK(busy.error == AcquireError::Busy);
	CHECK(waited.count() >= 120);
	CHECK(!busy.lease.valid());
	CHECK(c.spawns() == 1 && c.stops() == 0);
	CHECK(slot_of(pool.snapshot(), "coder-hip").state == SlotState::Ready);
	CHECK(slot_of(pool.snapshot(), "coder-hip").active_requests == 1u);
	CHECK(pool.acquire("coder2-hip", 0u).error == AcquireError::Busy); /* no waiting at all */

	/* The lease is returned before the deadline: the waiter evicts the now-idle model and loads. */
	AcquireResult waiter;
	std::thread   t([&] { waiter = pool.acquire("coder2-hip", 10000u); });
	std::this_thread::sleep_for(std::chrono::milliseconds(80));
	CHECK(c.spawns() == 1); /* still waiting */
	holder.lease.release();
	t.join();
	CHECK(waiter.ok() && waiter.cold_load && waiter.evicted == 1u);
	CHECK(c.event_index("stop:coder-hip") < c.event_index("spawn:coder2-hip"));
	CHECK(slot_of(pool.snapshot(), "coder-hip").state == SlotState::Unloaded);

	std::printf("  [PASS] busy models: waiters time out with Busy, or proceed once the lease is returned\n");
}

void test_model_too_large_and_errors()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	RouterConfig      cfg = make_config({make_model(c, "huge", 100 * kGiB, "auto"),
					     make_model(c, "ghost", kGiB, "metal"),
					     make_model(c, "uncached", kGiB, "metal")});
	cfg.models[2].pending_pull = true;
	cfg.models[2].model_path.clear();
	c.footprints.erase("mem://ghost");
	init_ok(pool, cfg);

	AcquireResult huge = pool.acquire("huge", 1000u);
	CHECK(huge.error == AcquireError::ModelTooLarge && !huge.message.empty());
	CHECK(!huge.plan.fits && !huge.plan.reason.empty());
	CHECK(c.spawns() == 0);
	CHECK(pool.snapshot().evictions_total == 0u);

	AcquireResult missing = pool.acquire("nope", 1000u);
	CHECK(missing.error == AcquireError::NotFound);
	CHECK_CONTAINS(missing.message, "nope");

	AcquireResult ghost = pool.acquire("ghost", 1000u); /* checkpoint cannot be inspected */
	CHECK(ghost.error == AcquireError::LoadFailed);
	CHECK_CONTAINS(ghost.message, "cannot open mem://ghost");
	CHECK(c.spawns() == 0);

	AcquireResult uncached = pool.acquire("uncached", 1000u);
	CHECK(uncached.error == AcquireError::LoadFailed);
	CHECK_CONTAINS(uncached.message, "not cached yet");

	CHECK_STR(acquire_error_name(AcquireError::NotFound), "model_not_found");
	CHECK_STR(acquire_error_name(AcquireError::ModelTooLarge), "model_too_large");
	CHECK_STR(acquire_error_name(AcquireError::Busy), "models_busy");
	CHECK_STR(acquire_error_name(AcquireError::LoadFailed), "model_server_failed");
	CHECK_STR(acquire_error_name(AcquireError::ShuttingDown), "shutting_down");
	CHECK_STR(slot_state_name(SlotState::Unloading), "unloading");

	std::printf("  [PASS] ModelTooLarge / NotFound / LoadFailed paths report the reason and spawn nothing\n");
}

void test_max_loaded_slots()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "a", kGiB, "metal"), make_model(c, "b", kGiB, "metal"),
				   make_model(c, "c", kGiB, "hip")}, /*max_loaded=*/2u));
	{ auto x = pool.acquire("a", 0u); CHECK(x.ok()); }
	c.advance(1000);
	{ auto x = pool.acquire("b", 0u); CHECK(x.ok()); }
	c.advance(1000);

	/* Memory is plentiful, but only two children may exist: the LRU one goes, whatever its device. */
	AcquireResult r = pool.acquire("c", 0u);
	CHECK(r.ok() && r.evicted == 1u);
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "a").state == SlotState::Unloaded);
	CHECK(slot_of(snap, "b").state == SlotState::Ready && slot_of(snap, "c").state == SlotState::Ready);
	CHECK(snap.loaded_count == 2u && snap.max_loaded == 2u);
	r.lease.release();

	/* A pinned model keeps its slot; the other is evicted instead. */
	FakeCluster       c2;
	DevicePoolManager pool2(c2.ops());
	init_ok(pool2, make_config({make_model(c2, "pinned", kGiB, "metal", true), make_model(c2, "x", kGiB, "metal"),
				    make_model(c2, "y", kGiB, "metal")}, /*max_loaded=*/2u));
	{ auto l = pool2.acquire("x", 0u); CHECK(l.ok()); }
	AcquireResult y = pool2.acquire("y", 0u);
	CHECK(y.ok() && y.evicted == 1u);
	CHECK(slot_of(pool2.snapshot(), "pinned").state == SlotState::Ready);
	CHECK(slot_of(pool2.snapshot(), "x").state == SlotState::Unloaded);

	/* Every slot pinned: nothing can ever make room. */
	FakeCluster       c3;
	DevicePoolManager pool3(c3.ops());
	init_ok(pool3, make_config({make_model(c3, "p", kGiB, "metal", true), make_model(c3, "q", kGiB, "metal")},
				   /*max_loaded=*/1u));
	AcquireResult q = pool3.acquire("q", 1000u);
	CHECK(q.error == AcquireError::ModelTooLarge);
	CHECK_CONTAINS(q.message, "max_loaded");

	std::printf("  [PASS] max_loaded: LRU eviction across devices, pinned slots protected\n");
}

void test_keep_alive_overrides()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "a", kGiB, "metal"), make_model(c, "b", kGiB, "metal"),
				   make_model(c, "pinned", kGiB, "metal", /*pin=*/true),
				   make_model(c, "never", kGiB, "metal", false, 0u)},
				  /*max_loaded=*/8u, /*idle_ttl=*/60u));
	auto state_of = [&](const char *id) { return slot_of(pool.snapshot(), id).state; };

	CHECK(pool.set_slot_keep_alive("nope", 5) == -ENOENT);
	CHECK(pool.set_slot_keep_alive("a", 5) == 0); /* Unloaded: no-op */
	CHECK(slot_of(pool.snapshot(), "a").effective_idle_ttl_ms == 60'000);

	{
		auto l = pool.acquire("a", 0u);
		CHECK(l.ok());
		CHECK(slot_of(pool.snapshot(), "a").idle_remaining_ms == 60'000);
		CHECK(pool.set_slot_keep_alive("a", 5) == 0);
		SlotStatus st = slot_of(pool.snapshot(), "a");
		CHECK(st.effective_idle_ttl_ms == 5'000);
		l.lease.release();
		c.advance(4'000);
		CHECK(slot_of(pool.snapshot(), "a").idle_remaining_ms == 1'000);
		pool.reap_idle_now();
		CHECK(state_of("a") == SlotState::Ready);
		c.advance(2'000);
		pool.reap_idle_now();
		CHECK(state_of("a") == SlotState::Unloaded);
	}

	/* Indefinite override beats the default TTL. */
	{
		auto l = pool.acquire("a", 0u);
		CHECK(l.ok());
		CHECK(pool.set_slot_keep_alive("a", -1) == 0);
		l.lease.release();
		c.advance(600'000);
		pool.reap_idle_now();
		SlotStatus st = slot_of(pool.snapshot(), "a");
		CHECK(st.state == SlotState::Ready && st.effective_idle_ttl_ms < 0 && st.idle_remaining_ms == -1);
	}

	/* 0 on an idle slot unloads immediately; the override does not outlive the child. */
	CHECK(pool.set_slot_keep_alive("a", 0) == 0);
	CHECK(state_of("a") == SlotState::Unloaded);
	{
		auto l = pool.acquire("a", 0u);
		CHECK(l.ok());
		SlotStatus st = slot_of(pool.snapshot(), "a");
		CHECK(st.effective_idle_ttl_ms == 60'000);
	}

	/* 0 while a lease is held: unloads when the lease drops. */
	{
		auto l = pool.acquire("b", 0u);
		CHECK(l.ok());
		CHECK(pool.set_slot_keep_alive("b", 0) == 0);
		CHECK(state_of("b") == SlotState::Ready);
		CHECK(slot_of(pool.snapshot(), "b").effective_idle_ttl_ms == 0);
		l.lease.release();
		CHECK(state_of("b") == SlotState::Unloaded);
	}

	/* Pinned slots ignore overrides; ttl=0 config slots report no deadline. */
	{
		auto p = pool.acquire("pinned", 0u);
		CHECK(p.ok());
		CHECK(pool.set_slot_keep_alive("pinned", 0) == 0);
		SlotStatus st = slot_of(pool.snapshot(), "pinned");
		CHECK(st.state == SlotState::Ready && st.effective_idle_ttl_ms < 0 && st.idle_remaining_ms == -1);
		auto n = pool.acquire("never", 0u);
		CHECK(n.ok());
		SlotStatus ns = slot_of(pool.snapshot(), "never");
		CHECK(ns.effective_idle_ttl_ms < 0 && ns.idle_remaining_ms == -1);
	}

	std::printf("  [PASS] keep_alive overrides: finite / indefinite / immediate unload, pinned exempt, reset on unload\n");
}

void test_idle_reaper_ttl()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "idle-a", kGiB, "metal"),
				   make_model(c, "pinned", kGiB, "metal", /*pin=*/true),
				   make_model(c, "busy", kGiB, "metal"),
				   make_model(c, "never", kGiB, "metal", false, 0u),
				   make_model(c, "short", kGiB, "metal", false, 10u)},
				  /*max_loaded=*/8u, /*idle_ttl=*/60u));
	AcquireResult busy = pool.acquire("busy", 0u);
	CHECK(busy.ok());
	for (const char *id : {"idle-a", "never", "short"}) {
		auto l = pool.acquire(id, 0u);
		CHECK(l.ok());
	}
	auto state_of = [&](const char *id) { return slot_of(pool.snapshot(), id).state; };

	c.advance(5'000);
	pool.reap_idle_now();
	CHECK(state_of("short") == SlotState::Ready); /* 5 s < 10 s */

	c.advance(6'000); /* 11 s idle */
	pool.reap_idle_now();
	CHECK(state_of("short") == SlotState::Unloaded);
	CHECK(state_of("idle-a") == SlotState::Ready); /* default TTL is 60 s */
	CHECK(c.stops() == 1);

	c.advance(50'000); /* 61 s idle */
	pool.reap_idle_now();
	CHECK(state_of("idle-a") == SlotState::Unloaded);
	CHECK(state_of("pinned") == SlotState::Ready); /* pinned never expires */
	CHECK(state_of("busy") == SlotState::Ready);   /* an active request keeps it alive */
	CHECK(state_of("never") == SlotState::Ready);  /* idle_ttl = 0 means never */
	CHECK(c.stops() == 2);

	/* Finishing the request restarts the idle clock instead of reaping the model at once. */
	busy.lease.release();
	pool.reap_idle_now();
	CHECK(state_of("busy") == SlotState::Ready);
	c.advance(59'000);
	pool.reap_idle_now();
	CHECK(state_of("busy") == SlotState::Ready);
	c.advance(2'000);
	pool.reap_idle_now();
	CHECK(state_of("busy") == SlotState::Unloaded);
	CHECK(state_of("pinned") == SlotState::Ready && state_of("never") == SlotState::Ready);
	CHECK(pool.snapshot().evictions_total == 0u); /* TTL reaps are not pressure evictions */

	/* A reaped model simply loads again on the next request. */
	AcquireResult again = pool.acquire("short", 0u);
	CHECK(again.ok() && again.cold_load);

	std::printf("  [PASS] idle reaper: per-model TTL, pinned / active / ttl=0 exempt, clock restarts on release\n");
}

void test_background_idle_reaper()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "idle", kGiB, "metal", false, 1u),
				   make_model(c, "pinned", kGiB, "metal", /*pin=*/true, 1u),
				   make_model(c, "busy", kGiB, "metal", false, 1u)}));
	{
		auto l = pool.acquire("idle", 0u);
		CHECK(l.ok());
	}
	AcquireResult busy = pool.acquire("busy", 0u);
	CHECK(busy.ok());

	pool.start_idle_reaper(10u);
	pool.start_idle_reaper(10u); /* a second start is a no-op */
	std::this_thread::sleep_for(std::chrono::milliseconds(60));
	CHECK(slot_of(pool.snapshot(), "idle").state == SlotState::Ready); /* the fake clock has not moved */

	c.advance(2000);
	CHECK(wait_for([&] { return slot_of(pool.snapshot(), "idle").state == SlotState::Unloaded; }));
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "pinned").state == SlotState::Ready && slot_of(snap, "busy").state == SlotState::Ready);
	CHECK(c.stops() == 1);

	/* shutdown_all() interrupts a long wait promptly and joins the thread. */
	FakeCluster       c2;
	DevicePoolManager slow(c2.ops());
	init_ok(slow, make_config({make_model(c2, "a", kGiB, "metal", true)}));
	slow.start_idle_reaper(60000u);
	const auto t0 = std::chrono::steady_clock::now();
	slow.shutdown_all();
	const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
	CHECK(took.count() < 2000 && c2.live_count() == 0);
	slow.start_idle_reaper(10u); /* ignored once shut down (the destructor would terminate on a stray thread) */

	std::printf("  [PASS] background idle reaper: periodic reaping, idempotent start, prompt shutdown\n");
}

void test_crash_recovery()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "coder-hip", 20 * kGiB, "hip")}));

	AcquireResult first = pool.acquire("coder-hip", 0u);
	CHECK(first.ok());
	const pid_t p1 = first.lease.pid();
	c.crash(p1);

	pool.mark_child_crashed("coder-hip", p1);
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "coder-hip").state == SlotState::Unloaded);
	CHECK(snap.hip_reserved_bytes == 0u && snap.loaded_count == 0u && snap.crashes_total == 1u);
	CHECK(c.stops() == 1 && c.live_count() == 0); /* the dead child was reaped */
	pool.mark_child_crashed("coder-hip", p1);     /* a second report for the same pid is a no-op */
	CHECK(c.stops() == 1);

	AcquireResult second = pool.acquire("coder-hip", 0u);
	CHECK(second.ok() && second.cold_load);
	CHECK(second.lease.pid() != p1 && second.lease.child_token() != first.lease.child_token());
	CHECK(c.spawns() == 2);

	/* The late release of the old generation's lease must not disturb the new child's accounting. */
	first.lease.release();
	CHECK(slot_of(pool.snapshot(), "coder-hip").active_requests == 1u);
	/* A stale crash report (old pid) is ignored. */
	pool.mark_child_crashed("coder-hip", p1);
	CHECK(slot_of(pool.snapshot(), "coder-hip").state == SlotState::Ready && c.stops() == 1);
	pool.mark_child_crashed("unknown-model", p1); /* unknown ids are ignored too */

	/* A child that dies while idle is noticed by the next acquire(), which respawns it. */
	second.lease.release();
	c.crash(second.lease.pid());
	AcquireResult third = pool.acquire("coder-hip", 0u);
	CHECK(third.ok() && third.cold_load && third.lease.pid() != second.lease.pid());
	CHECK(pool.snapshot().crashes_total == 2u && c.spawns() == 3 && c.live_count() == 1);

	std::printf("  [PASS] crash recovery: reap + free bytes, respawn on demand, stale leases / reports ignored\n");
}

void test_release_memory_scopes()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "metal-small", 2 * kGiB, "metal"),
				   make_model(c, "hip-idle", 5 * kGiB, "hip"),
				   make_model(c, "hip-pinned", 5 * kGiB, "hip", /*pin=*/true),
				   make_model(c, "hip-busy", 5 * kGiB, "hip"),
				   make_model(c, "split-idle", 3 * kGiB, "prefill-decode")}));
	AcquireResult busy = pool.acquire("hip-busy", 0u);
	CHECK(busy.ok());
	for (const char *id : {"metal-small", "hip-idle", "split-idle"}) {
		auto l = pool.acquire(id, 0u);
		CHECK(l.ok());
	}
	CHECK(slot_of(pool.snapshot(), "split-idle").metal_reserved_bytes == 3 * kGiB);
	CHECK(slot_of(pool.snapshot(), "split-idle").hip_reserved_bytes == 3 * kGiB);

	ReleaseReport rep = pool.release_memory("hip", false);
	CHECK(rep.error.empty());
	CHECK((rep.released == std::vector<std::string>{"hip-idle", "split-idle"}));
	CHECK((rep.skipped_busy == std::vector<std::string>{"hip-busy"}));
	CHECK((rep.skipped_pinned == std::vector<std::string>{"hip-pinned"}));
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "metal-small").state == SlotState::Ready); /* metal-only children stay warm */
	CHECK(slot_of(snap, "hip-idle").state == SlotState::Unloaded);
	CHECK(slot_of(snap, "split-idle").state == SlotState::Unloaded && snap.metal_reserved_bytes == 2 * kGiB);
	CHECK(slot_of(snap, "hip-pinned").state == SlotState::Ready && slot_of(snap, "hip-busy").state == SlotState::Ready);
	CHECK(c.stops() == 2);

	rep = pool.release_memory("metal", false);
	CHECK((rep.released == std::vector<std::string>{"metal-small"}) && rep.skipped_busy.empty() && rep.skipped_pinned.empty());

	rep = pool.release_memory("all", true);
	CHECK((rep.released == std::vector<std::string>{"hip-pinned"}));
	CHECK((rep.skipped_busy == std::vector<std::string>{"hip-busy"}));
	snap = pool.snapshot();
	CHECK(slot_of(snap, "hip-busy").state == SlotState::Ready && snap.loaded_count == 1u);

	rep = pool.release_memory("gpu", false);
	CHECK(!rep.error.empty() && rep.released.empty());

	busy.lease.release();
	rep = pool.release_memory("all", false);
	CHECK((rep.released == std::vector<std::string>{"hip-busy"}));
	CHECK(c.live_count() == 0);

	std::printf("  [PASS] release_memory: device scopes, released / skipped_busy / skipped_pinned reporting\n");
}

void test_load_failure_handling()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "flaky", 4 * kGiB, "metal"), make_model(c, "other", 4 * kGiB, "metal")}));

	c.fail_spawn.insert("flaky");
	AcquireResult r = pool.acquire("flaky", 0u);
	CHECK(r.error == AcquireError::LoadFailed);
	CHECK_CONTAINS(r.message, "boom: flaky exited during startup");
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(slot_of(snap, "flaky").state == SlotState::Unloaded);
	CHECK(snap.metal_reserved_bytes == 0u && snap.loaded_count == 0u && snap.load_failures_total == 1u);
	CHECK_CONTAINS(slot_of(snap, "flaky").last_error, "boom: flaky");

	/* A failed load does not wedge the slot: the next request retries and can succeed. */
	c.fail_spawn.clear();
	AcquireResult retry = pool.acquire("flaky", 0u);
	CHECK(retry.ok() && retry.cold_load && c.spawns() == 2);
	retry.lease.release();
	pool.unload_model("flaky", false);

	/* A child reported alongside an error is reaped by the pool (nothing may leak). */
	c.fail_spawn.insert("flaky");
	c.report_pid_on_failure = true;
	CHECK(pool.acquire("flaky", 0u).error == AcquireError::LoadFailed);
	CHECK(c.live_count() == 0);
	c.report_pid_on_failure = false;
	c.fail_spawn.clear();

	/* Requests queued behind a load that fails share its failure instead of re-running it. */
	std::mutex              gate_mu;
	std::condition_variable gate_cv;
	bool                    entered = false, released = false;
	c.spawn_gate = [&](const std::string &) {
		std::unique_lock<std::mutex> lk(gate_mu);
		entered = true;
		gate_cv.notify_all();
		gate_cv.wait(lk, [&] { return released; });
	};
	c.fail_spawn.insert("other");
	const int     spawns_before = c.spawns();
	AcquireResult w1, w2;
	std::thread   t1([&] { w1 = pool.acquire("other", 10000u); });
	{
		std::unique_lock<std::mutex> lk(gate_mu);
		gate_cv.wait(lk, [&] { return entered; });
	}
	std::thread t2([&] { w2 = pool.acquire("other", 10000u); });
	std::this_thread::sleep_for(std::chrono::milliseconds(60));
	{
		std::lock_guard<std::mutex> lk(gate_mu);
		released = true;
	}
	gate_cv.notify_all();
	t1.join();
	t2.join();
	CHECK(w1.error == AcquireError::LoadFailed && w2.error == AcquireError::LoadFailed);
	CHECK(c.spawns() == spawns_before + 1);

	std::printf("  [PASS] load failures: reservation released, reason reported, retry works, waiters share the failure\n");
}

void test_unload_model()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "a", 4 * kGiB, "metal"), make_model(c, "pinned", kGiB, "metal", true)}));
	std::string err;

	CHECK(pool.unload_model("nope", false, &err) == -ENOENT);
	CHECK(pool.unload_model("a", false, &err) == 0); /* unloading an unloaded model is a no-op */
	CHECK(c.stops() == 0);

	AcquireResult l = pool.acquire("a", 0u);
	CHECK(l.ok());
	CHECK(pool.unload_model("a", false, &err) == -EBUSY);
	CHECK_CONTAINS(err, "1 active request");
	CHECK(slot_of(pool.snapshot(), "a").state == SlotState::Ready);

	CHECK(pool.unload_model("a", true, &err) == 0); /* force stops it under the lease */
	CHECK(slot_of(pool.snapshot(), "a").state == SlotState::Unloaded && c.stops() == 1);
	l.lease.release(); /* stale lease: harmless */
	AcquireResult l2 = pool.acquire("a", 0u);
	CHECK(l2.ok() && l2.cold_load && slot_of(pool.snapshot(), "a").active_requests == 1u);
	l2.lease.release();

	CHECK(pool.unload_model("a", false, &err) == 0);
	CHECK(slot_of(pool.snapshot(), "a").state == SlotState::Unloaded);
	/* An explicit unload may stop a pinned model; the pin only guards against eviction and reaping. */
	CHECK(pool.unload_model("pinned", false, &err) == 0);
	CHECK(slot_of(pool.snapshot(), "pinned").state == SlotState::Unloaded);

	/* A model that is still loading cannot be unloaded. */
	std::mutex              gate_mu;
	std::condition_variable gate_cv;
	bool                    entered = false, released = false;
	c.spawn_gate = [&](const std::string &) {
		std::unique_lock<std::mutex> lk(gate_mu);
		entered = true;
		gate_cv.notify_all();
		gate_cv.wait(lk, [&] { return released; });
	};
	AcquireResult loading;
	std::thread   t([&] { loading = pool.acquire("a", 10000u); });
	{
		std::unique_lock<std::mutex> lk(gate_mu);
		gate_cv.wait(lk, [&] { return entered; });
	}
	CHECK(pool.unload_model("a", true, &err) == -EBUSY);
	CHECK_CONTAINS(err, "loading");
	{
		std::lock_guard<std::mutex> lk(gate_mu);
		released = true;
	}
	gate_cv.notify_all();
	t.join();
	CHECK(loading.ok());

	std::printf("  [PASS] unload_model: idle / busy / force / unknown / loading / pinned\n");
}

void test_shutdown()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	init_ok(pool, make_config({make_model(c, "a", 4 * kGiB, "metal"), make_model(c, "b", 20 * kGiB, "hip"),
				   make_model(c, "c", 20 * kGiB, "hip")}));
	AcquireResult a = pool.acquire("a", 0u);
	AcquireResult b = pool.acquire("b", 0u);
	CHECK(a.ok() && b.ok());

	/* A waiter blocked behind busy capacity wakes up with ShuttingDown. */
	AcquireResult waiter;
	std::thread   t([&] { waiter = pool.acquire("c", 30000u); });
	std::this_thread::sleep_for(std::chrono::milliseconds(60));
	int cancels = 0;
	c.on_cancel = [&] { ++cancels; };
	pool.shutdown_all(); /* stops every child, including ones with active leases */
	t.join();
	CHECK(waiter.error == AcquireError::ShuttingDown);
	CHECK(c.live_count() == 0 && c.stops() == 2 && cancels == 1);
	CHECK(pool.acquire("a", 0u).error == AcquireError::ShuttingDown);
	pool.shutdown_all(); /* idempotent */
	CHECK(c.stops() == 2 && cancels == 1);
	a.lease.release(); /* leases outliving the shutdown are harmless */
	b.lease.release();

	/* Shutdown waits for a load in flight, then stops the child it produced. */
	FakeCluster       c2;
	DevicePoolManager pool2(c2.ops());
	init_ok(pool2, make_config({make_model(c2, "slow", 4 * kGiB, "metal")}));
	std::mutex              gate_mu;
	std::condition_variable gate_cv;
	bool                    entered = false, released = false;
	c2.spawn_gate = [&](const std::string &) {
		std::unique_lock<std::mutex> lk(gate_mu);
		entered = true;
		gate_cv.notify_all();
		gate_cv.wait(lk, [&] { return released; });
	};
	c2.on_cancel = [&] { /* production ops abort the wait here */
		std::lock_guard<std::mutex> lk(gate_mu);
		released = true;
		gate_cv.notify_all();
	};
	AcquireResult loading;
	std::thread   loader([&] { loading = pool2.acquire("slow", 30000u); });
	{
		std::unique_lock<std::mutex> lk(gate_mu);
		gate_cv.wait(lk, [&] { return entered; });
	}
	pool2.shutdown_all();
	loader.join();
	CHECK(loading.error == AcquireError::ShuttingDown);
	CHECK(c2.live_count() == 0); /* the child that finished starting during shutdown was reaped */

	/* The destructor shuts down too. */
	FakeCluster c3;
	{
		DevicePoolManager pool3(c3.ops());
		init_ok(pool3, make_config({make_model(c3, "x", kGiB, "metal", true)}));
		CHECK(c3.live_count() == 1);
	}
	CHECK(c3.live_count() == 0);

	std::printf("  [PASS] shutdown_all: wakes waiters, waits out loads, reaps every child, idempotent\n");
}

void test_reload_config()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	RouterConfig      cfg = make_config({make_model(c, "a", 2 * kGiB, "metal"), make_model(c, "b", 2 * kGiB, "metal")},
					    8u, 600u);
	init_ok(pool, cfg);
	{ auto l = pool.acquire("a", 0u); CHECK(l.ok()); }
	{ auto l = pool.acquire("b", 0u); CHECK(l.ok()); }
	CHECK(c.probe_calls == 1);

	/* Drop idle `b` (stopped immediately), re-tune `a` (short TTL, pinned) and add `c`. */
	RouterConfig next = cfg;
	next.models.erase(next.models.begin() + 1);
	next.models[0].idle_ttl_sec = 5u;
	next.models[0].pin          = true;
	next.models.push_back(make_model(c, "c", 2 * kGiB, "metal"));
	next.max_loaded = 3u;
	std::string err;
	CHECK(pool.reload_config(next, &err) == 0);
	CHECK(c.probe_calls == 2);
	PoolStatusSnapshot snap = pool.snapshot();
	CHECK(!has_slot(snap, "b") && c.count_events("stop:b") == 1);
	CHECK(slot_of(snap, "a").state == SlotState::Ready && slot_of(snap, "a").pinned);
	CHECK(has_slot(snap, "c") && slot_of(snap, "c").state == SlotState::Unloaded);
	CHECK(snap.max_loaded == 3u);
	CHECK(pool.acquire("b", 0u).error == AcquireError::NotFound);
	{ auto l = pool.acquire("c", 0u); CHECK(l.ok()); }
	c.advance(10'000);
	pool.reap_idle_now();
	snap = pool.snapshot();
	CHECK(slot_of(snap, "a").state == SlotState::Ready); /* pinned now: its 5 s TTL no longer applies */
	CHECK(slot_of(snap, "c").state == SlotState::Ready); /* default TTL (600 s) */

	/* An invalid new configuration is rejected atomically; the old one keeps running. */
	RouterConfig bad = next;
	bad.models.push_back(make_model(c, "hip1", 20 * kGiB, "hip", true));
	bad.models.push_back(make_model(c, "hip2", 20 * kGiB, "hip", true));
	bad.models[0].pin = false;
	CHECK(pool.reload_config(bad, &err) == -ENOMEM);
	CHECK_CONTAINS(err, "pinned_bytes");
	snap = pool.snapshot();
	CHECK(!has_slot(snap, "hip1") && slot_of(snap, "a").pinned);

	/* A model dropped while it is serving a request drains: no new requests, stopped once idle. */
	AcquireResult busy = pool.acquire("c", 0u);
	CHECK(busy.ok());
	RouterConfig drop = next;
	drop.models.pop_back();
	CHECK(pool.reload_config(drop, &err) == 0);
	snap = pool.snapshot();
	CHECK(has_slot(snap, "c") && slot_of(snap, "c").draining && slot_of(snap, "c").state == SlotState::Ready);
	CHECK(pool.acquire("c", 0u).error == AcquireError::NotFound);
	busy.lease.release();
	pool.reap_idle_now();
	CHECK(!has_slot(pool.snapshot(), "c") && c.count_events("stop:c") == 1);

	/* Re-adding a draining model revives it in place. */
	RouterConfig revive = cfg; /* a, b */
	CHECK(pool.reload_config(revive, &err) == 0);
	CHECK(has_slot(pool.snapshot(), "b") && !slot_of(pool.snapshot(), "a").pinned);

	/* Not running: reload is refused. */
	pool.shutdown_all();
	CHECK(pool.reload_config(cfg, &err) == -EINVAL);

	std::printf("  [PASS] reload_config: atomic pin validation, in-place retune, drain on removal\n");
}

void test_reload_respects_live_pins()
{
	FakeCluster       c;
	DevicePoolManager pool(c.ops());
	/* The auto pin lands on the R9700 at startup, while the R9700 is empty. */
	const RouterConfig cfg = make_config({make_model(c, "auto-pin", 20 * kGiB, "auto", /*pin=*/true)});
	init_ok(pool, cfg);
	CHECK(slot_of(pool.snapshot(), "auto-pin").hip_reserved_bytes == 20 * kGiB);

	/* Planned from scratch the explicit hip pin would go first and auto-pin would spill to Metal -
	 * but auto-pin keeps running on the R9700, so that layout could never load. */
	RouterConfig next = cfg;
	next.models.push_back(make_model(c, "hip-pin", 20 * kGiB, "hip", /*pin=*/true));
	std::string err;
	CHECK(pool.reload_config(next, &err) == -ENOMEM);
	CHECK_CONTAINS(err, "hip: pinned_bytes=" + std::to_string(40 * kGiB));
	CHECK_CONTAINS(err, "auto-pin=" + std::to_string(20 * kGiB) + " (hip)");
	CHECK(pool.acquire("hip-pin", 0u).error == AcquireError::NotFound); /* the old configuration stays */

	/* Once auto-pin is no longer resident the same file is accepted, and that layout loads. */
	CHECK(pool.unload_model("auto-pin", false, &err) == 0);
	CHECK(pool.reload_config(next, &err) == 0);
	AcquireResult h = pool.acquire("hip-pin", 0u);
	AcquireResult a = pool.acquire("auto-pin", 0u);
	CHECK(h.ok() && h.plan.chosen_mode == FitExecMode::SingleHip);
	CHECK(a.ok() && a.plan.chosen_mode == FitExecMode::SingleMetal);

	std::printf("  [PASS] reload_config validates new pins against the live reservations of resident pins\n");
}

void test_lease_generations_survive_readd()
{
	/* Lease generations are pool-wide: a lease from a model's earlier child never matches the slot
	 * that replaces it after the model is dropped from the config and added back. */
	FakeCluster        c;
	DevicePoolManager  pool(c.ops());
	const RouterConfig with_x    = make_config({make_model(c, "x", kGiB, "metal"), make_model(c, "y", kGiB, "metal")});
	RouterConfig       without_x = with_x;
	without_x.models.erase(without_x.models.begin());
	init_ok(pool, with_x);
	std::string err;

	AcquireResult stale = pool.acquire("x", 0u);
	CHECK(stale.ok());
	CHECK(pool.unload_model("x", /*force=*/true, &err) == 0); /* the lease now outlives its child */
	CHECK(pool.reload_config(without_x, &err) == 0);
	CHECK(!has_slot(pool.snapshot(), "x"));
	CHECK(pool.reload_config(with_x, &err) == 0);
	AcquireResult fresh = pool.acquire("x", 0u);
	CHECK(fresh.ok() && fresh.cold_load);
	stale.lease.release();
	CHECK(slot_of(pool.snapshot(), "x").active_requests == 1u); /* `fresh` keeps its claim */

	std::printf("  [PASS] stale leases from a dropped and re-added model are ignored\n");
}

void test_child_args()
{
	RouterModelConfig m;
	m.id                = "qwen";
	m.model_path        = "/models/qwen.gguf";
	m.kv_type_k         = KvCacheType::Q8_0;
	m.max_batch_size    = 2u;
	m.prefix_cache_mb   = 256u;
	m.prefix_cache_slots = 3u;
	m.draft_model_path  = "/models/draft.gguf";
	m.draft_mode        = "external";
	m.draft_tokens      = 6u;
	m.matmul_path       = "wmma";
	m.reasoning_format  = "deepseek";
	m.default_enable_thinking = false;
	m.hip_vram_budget_gb = 20.0;
	m.metal_vram_budget_gb = 30.5;
	m.prefill_gpu       = FitGpuChoice::Hip;
	m.decode_gpu        = FitGpuChoice::Metal;
	m.extra_args        = {"--no-hip-graph", "--prefill-chunk", "256"};

	FitPlan plan;
	plan.chosen_mode          = FitExecMode::LayerSplit;
	plan.first_gpu            = FitGpuChoice::Hip;
	plan.second_gpu           = FitGpuChoice::Metal;
	plan.split_layer          = 20u;
	plan.resolved_context_len = 8192u;

	const std::vector<std::string> expected_layer = {"--model",
	                                                 "/models/qwen.gguf",
	                                                 "--model-alias",
	                                                 "qwen",
	                                                 "--host",
	                                                 "127.0.0.1",
	                                                 "--port",
	                                                 "0",
	                                                 "--port-file",
	                                                 "/run/qwen.port",
	                                                 "--mode",
	                                                 "layer-split",
	                                                 "--first-gpu",
	                                                 "hip",
	                                                 "--second-gpu",
	                                                 "metal",
	                                                 "--split-layer",
	                                                 "20",
	                                                 "--context-len",
	                                                 "8192",
	                                                 "--max-batch-size",
	                                                 "2",
	                                                 "--gpu-watchdog-exit",
	                                                 "--kv-type-k",
	                                                 "q8_0",
	                                                 "--prefix-cache-mb",
	                                                 "256",
	                                                 "--prefix-cache-slots",
	                                                 "3",
	                                                 "--prefill-gpu",
	                                                 "hip",
	                                                 "--decode-gpu",
	                                                 "metal",
	                                                 "--draft-model",
	                                                 "/models/draft.gguf",
	                                                 "--draft-mode",
	                                                 "external",
	                                                 "--draft-tokens",
	                                                 "6",
	                                                 "--matmul-path",
	                                                 "wmma",
	                                                 "--reasoning-format",
	                                                 "deepseek",
	                                                 "--default-enable-thinking",
	                                                 "false",
	                                                 "--hip-vram-budget-gb",
	                                                 "20",
	                                                 "--metal-vram-budget-gb",
	                                                 "30.5",
	                                                 "--no-keep-awake",
	                                                 "--no-hip-graph",
	                                                 "--prefill-chunk",
	                                                 "256"};
	CHECK(build_child_serve_args(m, plan, "/run/qwen.port") == expected_layer);

	/* The child gets the plan's layout and nothing else: split settings from the config reach it
	 * only through the planner (which honors explicit ones), so no model - auto-placed ones
	 * included - is launched with a layout that was not reserved. Single-device modes carry no
	 * gpu / split flags. */
	RouterModelConfig tuned;
	tuned.id           = "t";
	tuned.model_path   = "/m";
	tuned.split_layer  = 12u;
	tuned.first_gpu    = FitGpuChoice::Metal;
	tuned.second_gpu   = FitGpuChoice::Metal;
	tuned.expert_ratio = 0.5;
	const std::vector<std::string> a = build_child_serve_args(tuned, plan, "/p");
	CHECK_STR(flag_value(a, "--split-layer"), "20");
	CHECK_STR(flag_value(a, "--first-gpu"), "hip");
	CHECK_STR(flag_value(a, "--second-gpu"), "metal");

	FitPlan single;
	single.chosen_mode          = FitExecMode::SingleHip;
	single.resolved_context_len = 4096u;
	const std::vector<std::string> s = build_child_serve_args(tuned, single, "/p");
	CHECK_STR(flag_value(s, "--mode"), "single-hip");
	CHECK_STR(flag_value(s, "--first-gpu"), "<absent>");
	CHECK_STR(flag_value(s, "--split-layer"), "<absent>");
	CHECK_STR(flag_value(s, "--expert-ratio"), "<absent>");
	CHECK_STR(flag_value(s, "--context-len"), "4096");

	FitPlan experts;
	experts.chosen_mode          = FitExecMode::ExpertSplit;
	experts.first_gpu            = FitGpuChoice::Metal;
	experts.second_gpu           = FitGpuChoice::Hip;
	experts.expert_ratio         = 0.75f;
	experts.resolved_context_len = 2048u;
	const std::vector<std::string> x = build_child_serve_args(tuned, experts, "/p");
	CHECK_STR(flag_value(x, "--expert-ratio"), "0.75");
	CHECK_STR(flag_value(x, "--first-gpu"), "metal");
	CHECK_STR(flag_value(x, "--second-gpu"), "hip");
	CHECK_STR(flag_value(x, "--split-layer"), "<absent>");

	/* ISQ --weights forwarding: emitted for active schemes/auto, omitted for empty or "none". */
	RouterModelConfig isq_m = tuned;
	isq_m.weights = "mlx4";
	CHECK_STR(flag_value(build_child_serve_args(isq_m, single, "/p"), "--weights"), "mlx4");
	isq_m.weights = "auto";
	CHECK_STR(flag_value(build_child_serve_args(isq_m, single, "/p"), "--weights"), "auto");
	isq_m.weights = "none";
	CHECK_STR(flag_value(build_child_serve_args(isq_m, single, "/p"), "--weights"), "<absent>");
	isq_m.weights.clear();
	CHECK_STR(flag_value(build_child_serve_args(isq_m, single, "/p"), "--weights"), "<absent>");

	/* The router never leaks the external key or CORS settings to a child and never asks it to
	 * choose its own placement. */
	for (const auto &arg : expected_layer) {
		CHECK(arg != "--api-key" && arg != "--cors-origin" && arg != "--idle-release" && arg != "auto");
	}

	std::printf("  [PASS] build_child_serve_args: explicit placement flags, router-owned flags, overrides\n");
}

void test_child_args_gpu_watchdog()
{
	FitPlan plan;
	plan.chosen_mode = FitExecMode::SingleMetal;
	plan.resolved_context_len = 4096u;
	auto count_flag = [](const std::vector<std::string> &args, const char *flag) {
		return std::count(args.begin(), args.end(), flag);
	};

	RouterModelConfig m;
	m.id = "qwen";
	m.model_path = "/models/qwen.gguf";

	/* Unset: the engine's default timeout applies, and the child exits on a trip so the router respawns it. */
	{
		const auto a = build_child_serve_args(m, plan, "/p");
		CHECK_STR(flag_value(a, "--gpu-watchdog-sec"), "<absent>");
		CHECK(count_flag(a, "--gpu-watchdog-exit") == 1);
		CHECK(count_flag(a, "--no-gpu-watchdog-exit") == 0);
	}
	/* A configured timeout is forwarded verbatim, still with exit-on-trip. */
	m.gpu_watchdog_sec = 45u;
	{
		const auto a = build_child_serve_args(m, plan, "/p");
		CHECK_STR(flag_value(a, "--gpu-watchdog-sec"), "45");
		CHECK(count_flag(a, "--gpu-watchdog-exit") == 1);
	}
	/* 0 disables the watchdog: forwarded as 0 and no exit flag. */
	m.gpu_watchdog_sec = 0u;
	{
		const auto a = build_child_serve_args(m, plan, "/p");
		CHECK_STR(flag_value(a, "--gpu-watchdog-sec"), "0");
		CHECK(count_flag(a, "--gpu-watchdog-exit") == 0);
	}

	std::printf("  [PASS] build_child_serve_args: --gpu-watchdog-sec forwarding and "
	            "--gpu-watchdog-exit default\n");
}

void test_child_args_disk_prefix_cache()
{
	FitPlan plan;
	plan.chosen_mode          = FitExecMode::SingleMetal;
	plan.resolved_context_len = 4096u;
	auto has_flag = [](const std::vector<std::string> &args, const char *flag) {
		return std::find(args.begin(), args.end(), flag) != args.end();
	};
	auto has_any_disk_flag = [&](const std::vector<std::string> &args) {
		return has_flag(args, "--prefix-cache-disk-mb") || has_flag(args, "--prefix-cache-dir") ||
		       has_flag(args, "--prefix-cache-disk-writes-gb") || has_flag(args, "--cache-history-spacing");
	};

	RouterModelConfig m;
	m.id         = "qwen";
	m.model_path = "/models/qwen.gguf";

	/* Unset: no flag reaches the child. */
	CHECK(!has_any_disk_flag(build_child_serve_args(m, plan, "/p")));

	/* Explicit zero opts out: the companion knobs are not forwarded either. */
	m.prefix_cache_disk_mb          = 0u;
	m.prefix_cache_dir              = "/ssd/cinder";
	m.prefix_cache_disk_writes_gb   = 10u;
	m.cache_history_spacing         = 256u;
	CHECK(!has_any_disk_flag(build_child_serve_args(m, plan, "/p")));

	/* Enabled with every knob set. */
	m.prefix_cache_disk_mb = 4096u;
	const std::vector<std::string> full = build_child_serve_args(m, plan, "/p");
	CHECK_STR(flag_value(full, "--prefix-cache-disk-mb"), "4096");
	CHECK_STR(flag_value(full, "--prefix-cache-dir"), "/ssd/cinder");
	CHECK_STR(flag_value(full, "--prefix-cache-disk-writes-gb"), "10");
	CHECK_STR(flag_value(full, "--cache-history-spacing"), "256");

	/* Unlimited writes and keep-all spacing are explicit zeros, still forwarded. */
	m.prefix_cache_disk_writes_gb = 0u;
	m.cache_history_spacing       = 0u;
	const std::vector<std::string> zeros = build_child_serve_args(m, plan, "/p");
	CHECK_STR(flag_value(zeros, "--prefix-cache-disk-writes-gb"), "0");
	CHECK_STR(flag_value(zeros, "--cache-history-spacing"), "0");

	/* Only the cap: the engine defaults (directory, wear cap, spacing) apply. */
	RouterModelConfig bare;
	bare.id                   = "b";
	bare.model_path           = "/m";
	bare.prefix_cache_disk_mb = 1024u;
	const std::vector<std::string> only_cap = build_child_serve_args(bare, plan, "/p");
	CHECK_STR(flag_value(only_cap, "--prefix-cache-disk-mb"), "1024");
	CHECK(!has_flag(only_cap, "--prefix-cache-dir") && !has_flag(only_cap, "--prefix-cache-disk-writes-gb") &&
	      !has_flag(only_cap, "--cache-history-spacing"));

	std::printf("  [PASS] build_child_serve_args: SSD prefix cache flags only when enabled\n");
}

void test_auto_isq_cache_invalidation()
{
	FakeCluster fc;
	fc.hw.hip_available = false;
	fc.hw.metal_working_set_bytes = 40ull * kGiB; /* 90% = 36 GiB Metal budget */
	fc.footprints["/models/pin.gguf"] = make_footprint(24ull * kGiB);
	fc.footprints["/models/auto.gguf"] = make_footprint(20ull * kGiB);

	int isq_inspect_calls = 0;
	ChildProcessOps ops = fc.ops();
	ops.inspect_model_isq = [&](const RouterModelConfig &m, const HardwareProfile &hw,
	                            AutoPolicy, uint64_t locked_metal, uint64_t, uint64_t,
	                            ModelFootprint &out, std::string &out_resolved,
	                            std::string *) -> int {
		++isq_inspect_calls;
		const uint64_t budget = fit_resolve_metal_budget_bytes(
			static_cast<float>(m.metal_vram_budget_gb.value_or(0.0)),
			hw.metal_working_set_bytes);
		const uint64_t avail = budget > locked_metal ? (budget - locked_metal) : 0u;
		if (20ull * kGiB <= avail) {
			out = make_footprint(20ull * kGiB);
			out_resolved = "none";
		} else {
			out = make_footprint(8ull * kGiB);
			out_resolved = "mlx4";
		}
		return 0;
	};

	RouterConfig cfg;
	cfg.auto_policy = AutoPolicy::MetalOnly;
	cfg.max_loaded = 4u;
	{
		RouterModelConfig m;
		m.id = "auto_m";
		m.model = "/models/auto.gguf";
		m.model_path = "/models/auto.gguf";
		m.weights = "auto";
		cfg.models.push_back(m);
	}

	DevicePoolManager pool(ops);
	std::string err;
	CHECK(pool.init(cfg, &err) == 0);

	/* 1. No pinned models: 20 GiB fits in 36 GiB -> resolves to "none", no --weights flag. */
	{
		auto r = pool.acquire("auto_m", 1000u);
		CHECK(r.ok());
		CHECK(isq_inspect_calls == 1);
		CHECK_STR(flag_value(fc.args[r.lease.pid()], "--weights"), "<absent>");
	}
	CHECK(pool.unload_model("auto_m", false, &err) == 0);

	/* 2. Config reload lowering metal_vram_budget_gb on auto_m MUST invalidate its cached
	 *    20 GiB footprint even though model_path/kv_type/weights did not change. */
	cfg.models[0].metal_vram_budget_gb = 12.0;
	CHECK(pool.reload_config(cfg, &err) == 0);
	{
		auto r = pool.acquire("auto_m", 1000u);
		CHECK(r.ok());
		CHECK(isq_inspect_calls == 2);
		CHECK(r.plan.metal_bytes == 8ull * kGiB);
		CHECK_STR(flag_value(fc.args[r.lease.pid()], "--weights"), "mlx4");
	}
	CHECK(pool.unload_model("auto_m", false, &err) == 0);

	/* 3. Restore budget and add a 24 GiB pinned model; acquire auto_m first (none, 20 GiB),
	 *    unload it, then load pin_m (24 GiB locked) WITHOUT another reload: re-acquiring
	 *    auto_m MUST detect pinned_locked() changed and downgrade to "mlx4" (8 GiB). */
	cfg.models[0].metal_vram_budget_gb.reset();
	{
		RouterModelConfig p;
		p.id = "pin_m";
		p.model = "/models/pin.gguf";
		p.model_path = "/models/pin.gguf";
		p.pin = true;
		cfg.models.push_back(p);
	}
	CHECK(pool.reload_config(cfg, &err) == 0);
	{
		auto r = pool.acquire("auto_m", 1000u);
		CHECK(r.ok());
		CHECK(isq_inspect_calls == 3);
		CHECK(r.plan.metal_bytes == 20ull * kGiB);
	}
	CHECK(pool.unload_model("auto_m", false, &err) == 0);
	{
		auto rp = pool.acquire("pin_m", 1000u);
		CHECK(rp.ok());
	}
	{
		auto r = pool.acquire("auto_m", 1000u);
		CHECK(r.ok());
		CHECK(isq_inspect_calls == 4);
		CHECK(r.plan.metal_bytes == 8ull * kGiB);
		CHECK_STR(flag_value(fc.args[r.lease.pid()], "--weights"), "mlx4");
	}
	CHECK(pool.unload_model("auto_m", false, &err) == 0);

	/* 4. Unloading the pinned model changes pinned_locked() back to 0 without a reload:
	 *    re-acquiring auto_m MUST detect the change and upgrade back to "none" (20 GiB). */
	CHECK(pool.unload_model("pin_m", true, &err) == 0);
	{
		auto r = pool.acquire("auto_m", 1000u);
		CHECK(r.ok());
		CHECK(isq_inspect_calls == 5);
		CHECK(r.plan.metal_bytes == 20ull * kGiB);
		CHECK_STR(flag_value(fc.args[r.lease.pid()], "--weights"), "<absent>");
	}

	pool.shutdown_all();
	std::printf(
		"  [PASS] auto-ISQ footprint invalidation on reload and pin reservation changes\n");
}

void test_runtime_files()
{
	/* A sanitized prefix of the id plus a hash of the exact id: ids that differ only in case (which
	 * APFS folds together), sanitize alike or share a long prefix still get their own files. */
	const std::string plain = child_runtime_stem("coder-hip");
	CHECK(plain.rfind("coder-hip-", 0u) == 0u && plain.size() == std::string("coder-hip-").size() + 16u);
	CHECK(child_runtime_stem("qwen3.5_4b").rfind("qwen3.5_4b-", 0u) == 0u);
	auto folded = [](std::string s) {
		for (char &ch : s)
			ch = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
		return s;
	};
	CHECK(folded(child_runtime_stem("Qwen")) != folded(child_runtime_stem("qwen")));
	const std::string slash = child_runtime_stem("owner/repo:Q4_K_M");
	CHECK(slash.rfind("owner_repo_Q4_K_M-", 0u) == 0u && slash.size() == std::string("owner_repo_Q4_K_M-").size() + 16u);
	CHECK(child_runtime_stem("a/b") != child_runtime_stem("a_b"));
	CHECK(child_runtime_stem("a/b") == child_runtime_stem("a/b"));
	CHECK(child_runtime_stem("a:b") != child_runtime_stem("a/b"));
	CHECK(child_runtime_stem(std::string(256u, 'x')).size() <= 80u);
	CHECK(child_runtime_stem(std::string(256u, 'x')) != child_runtime_stem(std::string(255u, 'x') + "y"));
	const std::string dotted = child_runtime_stem(".hidden");
	CHECK(dotted.front() != '.');

	char tmpl[] = "/tmp/cinder_pool_test_XXXXXX";
	CHECK(::mkdtemp(tmpl) != nullptr);
	const std::string dir = tmpl;
	CHECK(read_child_log_tail(dir, "nothing").empty());
	{
		std::ofstream log(dir + "/" + child_runtime_stem("m") + ".log");
		for (int i = 1; i <= 500; ++i)
			log << "line" << i << "\n";
	}
	const std::string tail = read_child_log_tail(dir, "m", 40u);
	CHECK(tail.size() <= 40u && tail.size() > 10u);
	CHECK(tail.size() >= 7u && tail.compare(tail.size() - 7u, 7u, "line500") == 0); /* trailing newline trimmed */
	CHECK(tail.rfind("line", 0u) == 0u);                                           /* no torn first line */
	CHECK_STR(read_child_log_tail(dir, "m", 1u << 20).substr(0u, 6u), "line1\n");
	const std::string cmd = "rm -rf '" + dir + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;

	std::printf("  [PASS] runtime file naming and stderr tail\n");
}

/* ---- production POSIX ops against a real child process ------------------------------------- */

volatile sig_atomic_t g_stub_stop = 0;
void stub_on_term(int) { g_stub_stop = 1; }

/* Behaves like cinder-serve as far as the router is concerned: binds 127.0.0.1:0, publishes the
 * port atomically, answers the public GET /health (200 once "loaded", 503 before) and GET
 * /v1/models (200 with the bearer token from $CINDER_API_KEY, 401 without), logs the
 * $CINDER_CORS_ORIGIN it was given and exits on SIGTERM. Test hooks arrive as extra_args. */
int run_stub_serve(int argc, char **argv)
{
	std::string port_file;
	long        health_delay_ms = 0;
	bool        ignore_term = false, fail_start = false, never_ready = false, foreign_key = false;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--port-file" && i + 1 < argc)
			port_file = argv[++i];
		else if (a == "--stub-health-delay-ms" && i + 1 < argc)
			health_delay_ms = std::atol(argv[++i]);
		else if (a == "--stub-ignore-sigterm")
			ignore_term = true;
		else if (a == "--stub-fail-start")
			fail_start = true;
		else if (a == "--stub-never-ready")
			never_ready = true;
		else if (a == "--stub-foreign-key") /* a listener that holds some other key */
			foreign_key = true;
	}
	const char *key = foreign_key ? "someone-else" : std::getenv("CINDER_API_KEY");
	if (fail_start) {
		std::fprintf(stderr, "boom: cannot open weights\n");
		return 3;
	}
	const char *cors = std::getenv("CINDER_CORS_ORIGIN");
	std::fprintf(stderr, "stub cors origin: %s\n", cors ? cors : "(unset)");
	std::signal(SIGPIPE, SIG_IGN);
	std::signal(SIGTERM, ignore_term ? SIG_IGN : stub_on_term);
	/* Die with the test binary: an aborted or killed test must not leave a listening process
	 * behind, whatever the SIGTERM disposition (the parent becomes launchd, pid 1). */
	const pid_t parent = ::getppid();

	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	int       one = 1;
	::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port        = 0;
	if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(fd, 8) != 0)
		return 4;
	socklen_t alen = sizeof(addr);
	::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &alen);
	const unsigned port = ntohs(addr.sin_port);
	if (!port_file.empty()) {
		const std::string tmp = port_file + ".tmp";
		{
			std::ofstream out(tmp);
			out << port << "\n";
		}
		::rename(tmp.c_str(), port_file.c_str());
	}
	std::fprintf(stderr, "stub listening on %u\n", port);

	const auto start = std::chrono::steady_clock::now();
	while (!g_stub_stop && ::getppid() == parent) {
		pollfd pfd{fd, POLLIN, 0};
		if (::poll(&pfd, 1, 50) <= 0)
			continue;
		const int cfd = ::accept(fd, nullptr, nullptr);
		if (cfd < 0)
			continue;
		char    buf[4096];
		ssize_t n = ::read(cfd, buf, sizeof(buf) - 1u);
		const std::string req(buf, n > 0 ? static_cast<size_t>(n) : 0u);
		const std::string path    = req.rfind("GET ", 0u) == 0u ? req.substr(4u, req.find(' ', 4u) - 4u) : "";
		const bool        auth_ok = key && req.find(std::string("Authorization: Bearer ") + key + "\r\n") != std::string::npos;
		const long elapsed = static_cast<long>(std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - start).count());
		int         code = 404;
		const char *body = "{\"error\":\"not found\"}";
		if (path == "/health") { /* public, as in cinder-serve */
			const bool loading = never_ready || elapsed < health_delay_ms;
			code               = loading ? 503 : 200;
			body               = loading ? "{\"status\":\"loading\"}" : "{\"status\":\"ok\"}";
		} else if (path == "/v1/models") {
			code = auth_ok ? 200 : 401;
			body = auth_ok ? "{\"object\":\"list\",\"data\":[]}" : "{\"error\":\"unauthorized\"}";
		}
		const std::string resp = "HTTP/1.1 " + std::to_string(code) + " X\r\nContent-Type: application/json\r\n" +
					 "Content-Length: " + std::to_string(std::strlen(body)) +
					 "\r\nConnection: close\r\n\r\n" + body;
		ssize_t w = ::write(cfd, resp.data(), resp.size());
		(void)w;
		::close(cfd);
	}
	if (!port_file.empty())
		::unlink(port_file.c_str());
	return 0;
}

std::string self_exe_path()
{
	char     buf[4096];
	uint32_t size = sizeof(buf);
	CHECK(_NSGetExecutablePath(buf, &size) == 0);
	char *real = ::realpath(buf, nullptr);
	CHECK(real != nullptr);
	std::string out = real;
	std::free(real);
	return out;
}

bool no_children_left()
{
	int  st = 0;
	pid_t w = ::waitpid(-1, &st, WNOHANG);
	return w < 0 && errno == ECHILD; /* neither live children nor unreaped zombies */
}

/* GET `path` on the stub, with `token` as bearer token unless it is empty. */
bool http_status_is(uint16_t port, const std::string &path, const std::string &token, int expected)
{
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port        = htons(port);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return false;
	}
	const std::string req = "GET " + path + " HTTP/1.1\r\nHost: x\r\n" +
				(token.empty() ? std::string() : "Authorization: Bearer " + token + "\r\n") + "\r\n";
	ssize_t           w   = ::write(fd, req.data(), req.size());
	(void)w;
	char    buf[256];
	ssize_t n = ::read(fd, buf, sizeof(buf) - 1u);
	::close(fd);
	return n > 12 && std::string(buf, static_cast<size_t>(n)).rfind("HTTP/1.1 " + std::to_string(expected), 0u) == 0u;
}

void test_posix_child_ops()
{
	char tmpl[] = "/tmp/cinder_pool_test_XXXXXX";
	CHECK(::mkdtemp(tmpl) != nullptr);
	char *real_tmp = ::realpath(tmpl, nullptr);
	CHECK(real_tmp != nullptr);
	const std::string root = real_tmp;
	std::free(real_tmp);
	const std::string libexec = root + "/libexec";
	CHECK(::mkdir(libexec.c_str(), 0755) == 0);
	CHECK(::symlink(self_exe_path().c_str(), (libexec + "/cinder-serve").c_str()) == 0);

	InstallPaths paths;
	paths.mode        = LayoutMode::Installed;
	paths.root        = root;
	paths.libexec_dir = libexec;
	const std::string runtime = root + "/run";

	RouterModelConfig m;
	m.id         = "stub/model";
	m.model_path = "/unused";
	FitPlan plan;
	plan.chosen_mode          = FitExecMode::SingleMetal;
	plan.metal_bytes          = kGiB;
	plan.resolved_context_len = 2048u;
	const std::string port_file = runtime + "/" + child_runtime_stem(m.id) + ".port";

	PosixChildOptions popts;
	popts.stop_grace_ms      = 300u;
	popts.startup_timeout_ms = 20000u;
	ChildProcessOps ops = make_posix_child_ops(paths, runtime, popts);
	CHECK(ops.spawn_and_wait_ready && ops.stop_and_reap && ops.is_alive && ops.probe_hardware &&
	      ops.inspect_model && ops.now_ms && ops.cancel_spawns);
	::setenv("CINDER_API_KEY", "parent-secret", 1);               /* must not reach the child ... */
	::setenv("CINDER_CORS_ORIGIN", "https://evil.example", 1); /* ... nor the router's CORS policy */

	/* ---- readiness, token, process group, port file, clean stop ---- */
	{
		RouterModelConfig slow = m;
		slow.extra_args = {"--stub-health-delay-ms", "400"};
		uint16_t    port = 0;
		pid_t       pid  = 0;
		std::string err;
		const auto  t0 = std::chrono::steady_clock::now();
		CHECK(ops.spawn_and_wait_ready(slow, plan, "tok-0123456789abcdef", port, pid, err) == 0);
		const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
		CHECK(took.count() >= 300); /* /health answered 503 first; the spawn waited for 200 */
		CHECK(port != 0u && pid > 0);
		CHECK(::getpgid(pid) == pid); /* own process group */
		CHECK(ops.is_alive(pid));
		CHECK(::access(port_file.c_str(), F_OK) == 0);
		CHECK(http_status_is(port, "/health", "", 200));                          /* public, like cinder-serve */
		CHECK(http_status_is(port, "/v1/models", "tok-0123456789abcdef", 200)); /* the child was handed our token ... */
		CHECK(http_status_is(port, "/v1/models", "parent-secret", 401));        /* ... and not the parent's key */
		CHECK(http_status_is(port, "/v1/models", "wrong", 401));
		CHECK_CONTAINS(read_child_log_tail(runtime, m.id), "stub cors origin: (unset)");
		ops.stop_and_reap(pid);
		CHECK(!ops.is_alive(pid));
		CHECK(::kill(pid, 0) != 0 && errno == ESRCH); /* gone and reaped */
		CHECK(::access(port_file.c_str(), F_OK) != 0); /* port file removed */
	}

	/* ---- the log is never opened through a symlink: nothing elsewhere is clobbered or read back ---- */
	{
		const std::string log_path = runtime + "/" + child_runtime_stem(m.id) + ".log";
		const std::string victim   = root + "/victim.txt";
		{
			std::ofstream v(victim);
			v << "precious\n";
		}
		::unlink(log_path.c_str());
		CHECK(::symlink(victim.c_str(), log_path.c_str()) == 0);
		CHECK(read_child_log_tail(runtime, m.id).empty());
		uint16_t    port = 0;
		pid_t       pid  = 0;
		std::string err;
		CHECK(ops.spawn_and_wait_ready(m, plan, "tok-link", port, pid, err) == -ELOOP);
		CHECK(pid == 0 && port == 0u);
		CHECK_CONTAINS(err, "cannot open " + log_path);
		std::ifstream in(victim);
		std::string   content;
		std::getline(in, content, '\0');
		CHECK_STR(content, "precious\n");
		::unlink(log_path.c_str());
	}

	/* ---- a crashed (SIGKILLed) child is detected without being reaped, then reaped on stop ---- */
	{
		uint16_t    port = 0;
		pid_t       pid  = 0;
		std::string err;
		CHECK(ops.spawn_and_wait_ready(m, plan, "tok-crash", port, pid, err) == 0);
		CHECK(::kill(pid, SIGKILL) == 0);
		CHECK(wait_for([&] { return !ops.is_alive(pid); }, 3000));
		CHECK(::kill(pid, 0) == 0); /* still a zombie: is_alive() must not have reaped it */
		ops.stop_and_reap(pid);
		CHECK(::kill(pid, 0) != 0 && errno == ESRCH);
	}

	/* ---- SIGTERM ignored: SIGKILL after the grace period ---- */
	{
		RouterModelConfig stubborn = m;
		stubborn.extra_args = {"--stub-ignore-sigterm"};
		uint16_t    port = 0;
		pid_t       pid  = 0;
		std::string err;
		CHECK(ops.spawn_and_wait_ready(stubborn, plan, "tok-stubborn", port, pid, err) == 0);
		const auto t0 = std::chrono::steady_clock::now();
		ops.stop_and_reap(pid);
		const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
		CHECK(took.count() >= 250 && took.count() < 5000);
		CHECK(::kill(pid, 0) != 0 && errno == ESRCH);
	}

	/* ---- startup failure: exit status and stderr tail surface in the error ---- */
	{
		RouterModelConfig bad = m;
		bad.extra_args = {"--stub-fail-start"};
		uint16_t    port = 7;
		pid_t       pid  = 7;
		std::string err;
		CHECK(ops.spawn_and_wait_ready(bad, plan, "tok-fail", port, pid, err) != 0);
		CHECK(pid == 0 && port == 0u);
		CHECK_CONTAINS(err, "exited with code 3");
		CHECK_CONTAINS(err, "boom: cannot open weights");
		CHECK_CONTAINS(read_child_log_tail(runtime, m.id), "boom: cannot open weights");
		CHECK(::access(port_file.c_str(), F_OK) != 0);
	}

	/* ---- a listener that rejects our token is never taken for the child: fail at once ---- */
	{
		RouterModelConfig foreign = m;
		foreign.extra_args = {"--stub-foreign-key"};
		uint16_t    port = 7;
		pid_t       pid  = 7;
		std::string err;
		const auto  t0 = std::chrono::steady_clock::now();
		CHECK(ops.spawn_and_wait_ready(foreign, plan, "tok-foreign", port, pid, err) == -EACCES);
		const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
		CHECK(took.count() < 5000); /* not after the 20 s startup timeout */
		CHECK(pid == 0 && port == 0u);
		CHECK_CONTAINS(err, "rejected the router's API key");
		CHECK(::access(port_file.c_str(), F_OK) != 0);
	}

	/* ---- readiness timeout: the child is killed and reaped ---- */
	{
		PosixChildOptions quick = popts;
		quick.startup_timeout_ms = 700u;
		ChildProcessOps quick_ops = make_posix_child_ops(paths, runtime, quick);
		RouterModelConfig never = m;
		never.extra_args = {"--stub-never-ready"};
		uint16_t    port = 0;
		pid_t       pid  = 0;
		std::string err;
		const auto  t0 = std::chrono::steady_clock::now();
		CHECK(quick_ops.spawn_and_wait_ready(never, plan, "tok-never", port, pid, err) == -ETIMEDOUT);
		const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
		CHECK(took.count() >= 600 && took.count() < 8000);
		CHECK(pid == 0);
		CHECK_CONTAINS(err, "timed out");
		CHECK_CONTAINS(err, "stub listening");
	}

	/* ---- missing binary ---- */
	{
		InstallPaths empty = paths;
		empty.libexec_dir  = root + "/no-such-libexec";
		ChildProcessOps no_bin = make_posix_child_ops(empty, runtime, popts);
		uint16_t    port = 0;
		pid_t       pid  = 0;
		std::string err;
		CHECK(no_bin.spawn_and_wait_ready(m, plan, "tok", port, pid, err) == -ENOENT);
		CHECK_CONTAINS(err, "cinder-serve executable not found at " + empty.libexec_dir + "/cinder-serve");
	}

	/* ---- cancellation aborts a spawn that is still waiting, and sticks ---- */
	{
		RouterModelConfig never = m;
		never.extra_args = {"--stub-never-ready"};
		uint16_t    port = 0;
		pid_t       pid  = 0;
		std::string err;
		int         rc = 0;
		std::thread t([&] { rc = ops.spawn_and_wait_ready(never, plan, "tok-cancel", port, pid, err); });
		std::this_thread::sleep_for(std::chrono::milliseconds(300));
		const auto t0 = std::chrono::steady_clock::now();
		ops.cancel_spawns();
		t.join();
		const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
		CHECK(rc == -ECANCELED && took.count() < 4000 && pid == 0);
		uint16_t    port2 = 0;
		pid_t       pid2  = 0;
		std::string err2;
		CHECK(ops.spawn_and_wait_ready(m, plan, "tok", port2, pid2, err2) == -ECANCELED);
	}

	/* No child of this process survived any of the cases above (no leaks, no zombies). */
	CHECK(no_children_left());
	::unsetenv("CINDER_API_KEY");
	::unsetenv("CINDER_CORS_ORIGIN");
	const std::string cmd = "rm -rf '" + root + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;

	std::printf("  [PASS] POSIX child ops: pgroup, token + scrubbed env, port file + /health + /v1/models, "
		    "symlink-safe log, SIGKILL escalation, crash, cancel\n");
}

void test_lora_per_layer_footprint_and_auto_isq()
{
	char tmpl[] = "/tmp/cinder_pool_lora_XXXXXX";
	CHECK(::mkdtemp(tmpl) != nullptr);
	const std::string root = tmpl;
	const std::string lora_dir = root + "/lora";
	const std::string model_dir = root + "/model";
	CHECK(::mkdir(lora_dir.c_str(), 0755) == 0);
	CHECK(::mkdir(model_dir.c_str(), 0755) == 0);

	struct TensorSpec {
		std::string name;
		std::string dtype;
		std::vector<uint64_t> shape;
		size_t nbytes;
	};
	auto write_sf = [](const std::string &path, const std::vector<TensorSpec> &specs) {
		JsonValue hdr = JsonValue::make_object();
		size_t off = 0u;
		for (const auto &t : specs) {
			JsonValue e = JsonValue::make_object();
			e["dtype"] = t.dtype;
			JsonValue sh = JsonValue::make_array();
			for (uint64_t d : t.shape)
				sh.push_back(static_cast<int64_t>(d));
			e["shape"] = std::move(sh);
			JsonValue offs = JsonValue::make_array();
			offs.push_back(static_cast<int64_t>(off));
			offs.push_back(static_cast<int64_t>(off + t.nbytes));
			e["data_offsets"] = std::move(offs);
			hdr[t.name] = std::move(e);
			off += t.nbytes;
		}
		std::string hs = json_stringify(hdr);
		while ((hs.size() % 8u) != 0u)
			hs.push_back(' ');
		std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
		const uint64_t hlen = hs.size();
		ofs.write(reinterpret_cast<const char *>(&hlen), 8);
		ofs.write(hs.data(), static_cast<std::streamsize>(hs.size()));
		std::vector<uint8_t> zeros(off, 0u);
		if (!zeros.empty())
			ofs.write(reinterpret_cast<const char *>(zeros.data()),
			          static_cast<std::streamsize>(zeros.size()));
	};

	/* LoRA: layer 0 has rank=256, dim=512 (2 * 256 * 512 * 2 = 524,288 B FP16),
	 * non-layer lm_head has rank=128, dim=512 (2 * 128 * 512 * 2 = 262,144 B FP16). */
	{
		std::ofstream ac(lora_dir + "/adapter_config.json",
		                 std::ios::binary | std::ios::trunc);
		ac << R"({"peft_type":"LORA","r":256,"lora_alpha":256,"rank_pattern":{"lm_head":128},"alpha_pattern":{"lm_head":128}})";
	}
	const uint64_t layer0_lora_bytes = 2ull * 256ull * 512ull * sizeof(uint16_t);
	const uint64_t head_lora_bytes = 2ull * 128ull * 512ull * sizeof(uint16_t);
	write_sf(lora_dir + "/adapter_model.safetensors",
	         {{"model.layers.0.self_attn.q_proj.lora_A.weight",
	           "F32",
	           {256, 512},
	           256ull * 512ull * 4ull},
	          {"model.layers.0.self_attn.q_proj.lora_B.weight",
	           "F32",
	           {512, 256},
	           512ull * 256ull * 4ull},
	          {"lm_head.lora_A.weight", "F32", {128, 512}, 128ull * 512ull * 4ull},
	          {"lm_head.lora_B.weight", "F32", {512, 128}, 512ull * 128ull * 4ull}});

	/* 1. Per-layer LoRA attribution on LayerSplit (split_layer = 2 of 4). */
	{
		FakeCluster fc;
		const uint64_t base_w = 24ull * kGiB;
		fc.footprints["/models/base.gguf"] = make_footprint(base_w, /*layers=*/4u);

		auto make_ls_cfg = [&](const std::vector<std::string> &loras) {
			RouterModelConfig m;
			m.id = "ls";
			m.model = "/models/base.gguf";
			m.model_path = "/models/base.gguf";
			m.mode_auto = false;
			m.mode = FitExecMode::LayerSplit;
			m.first_gpu = FitGpuChoice::Metal;
			m.second_gpu = FitGpuChoice::Hip;
			m.split_layer = 2u;
			m.loras = loras;
			RouterConfig cfg;
			cfg.models.push_back(m);
			return cfg;
		};

		DevicePoolManager pool_base(fc.ops());
		std::string err;
		CHECK(pool_base.init(make_ls_cfg({}), &err) == 0);
		auto r_base = pool_base.acquire("ls", 0u);
		CHECK(r_base.ok());
		const uint64_t m_base = r_base.plan.metal_bytes;
		const uint64_t h_base = r_base.plan.hip_bytes;
		r_base.lease.release();
		pool_base.shutdown_all();

		DevicePoolManager pool_lora(fc.ops());
		CHECK(pool_lora.init(make_ls_cfg({"peft=" + lora_dir + ":1"}), &err) == 0);
		auto r_lora = pool_lora.acquire("ls", 0u);
		CHECK(r_lora.ok());
		/* Layer 0 LoRA goes 100% to Metal (first GPU); lm_head splits 50/50 as non-layer. */
		CHECK(r_lora.plan.metal_bytes == m_base + layer0_lora_bytes + head_lora_bytes / 2u);
		CHECK(r_lora.plan.hip_bytes == h_base + head_lora_bytes / 2u);
		r_lora.lease.release();
		pool_lora.shutdown_all();
	}

	/* 2. weights="auto" accounts for m.loras during inspect_model_isq. */
	{
		{
			std::ofstream cfg_f(model_dir + "/config.json",
			                    std::ios::binary | std::ios::trunc);
			cfg_f << R"({"model_type":"qwen3","vocab_size":512,"num_hidden_layers":2,"hidden_size":512,"intermediate_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"tie_word_embeddings":false})";
		}
		std::vector<TensorSpec> bts = {
			{"model.embed_tokens.weight", "F32", {512, 512}, 512ull * 512ull * 4ull},
			{"model.norm.weight", "F32", {512}, 512ull * 4ull},
			{"lm_head.weight", "F32", {512, 512}, 512ull * 512ull * 4ull},
		};
		for (int l = 0; l < 2; ++l) {
			const std::string p = "model.layers." + std::to_string(l) + ".";
			bts.push_back({p + "input_layernorm.weight", "F32", {512}, 512ull * 4ull});
			bts.push_back({p + "post_attention_layernorm.weight",
			               "F32",
			               {512},
			               512ull * 4ull});
			bts.push_back({p + "self_attn.q_norm.weight", "F32", {128}, 128ull * 4ull});
			bts.push_back({p + "self_attn.k_norm.weight", "F32", {128}, 128ull * 4ull});
			bts.push_back({p + "self_attn.q_proj.weight",
			               "F32",
			               {512, 512},
			               512ull * 512ull * 4ull});
			bts.push_back({p + "self_attn.k_proj.weight",
			               "F32",
			               {256, 512},
			               256ull * 512ull * 4ull});
			bts.push_back({p + "self_attn.v_proj.weight",
			               "F32",
			               {256, 512},
			               256ull * 512ull * 4ull});
			bts.push_back({p + "self_attn.o_proj.weight",
			               "F32",
			               {512, 512},
			               512ull * 512ull * 4ull});
			bts.push_back({p + "mlp.gate_proj.weight",
			               "F32",
			               {1024, 512},
			               1024ull * 512ull * 4ull});
			bts.push_back({p + "mlp.up_proj.weight",
			               "F32",
			               {1024, 512},
			               1024ull * 512ull * 4ull});
			bts.push_back({p + "mlp.down_proj.weight",
			               "F32",
			               {512, 1024},
			               512ull * 1024ull * 4ull});
		}
		write_sf(model_dir + "/model.safetensors", bts);

		/* Also write a larger 8 MiB LoRA so it pushes base F32 over budget while Q8_0 fits. */
		const std::string big_lora_dir = root + "/big_lora";
		CHECK(::mkdir(big_lora_dir.c_str(), 0755) == 0);
		{
			std::ofstream ac(big_lora_dir + "/adapter_config.json",
			                 std::ios::binary | std::ios::trunc);
			ac << R"({"peft_type":"LORA","r":2048,"lora_alpha":2048})";
		}
		write_sf(big_lora_dir + "/adapter_model.safetensors",
		         {{"model.layers.0.self_attn.q_proj.lora_A.weight",
		           "F32",
		           {2048, 512},
		           2048ull * 512ull * 4ull},
		          {"model.layers.0.self_attn.q_proj.lora_B.weight",
		           "F32",
		           {512, 2048},
		           512ull * 2048ull * 4ull}});

		const ChildProcessOps pops = make_posix_child_ops(InstallPaths{}, root);
		ModelFootprint base_fp;
		std::string err;
		CHECK(pops.inspect_model(model_dir, KvCacheType::F16, KvCacheType::F16, base_fp,
		                         &err) == 0);
		/* Base model: ~32 MiB F32 + 520 MiB overhead + tiny KV (~560 MiB).
		 * LoRA adds 8 MiB FP16. Size Metal budget to fit base F32 alone, but require
		 * ISQ once the 8 MiB LoRA is added! */
		const uint64_t need_base = base_fp.total_weight_bytes +
		                           base_fp.runtime_overhead_bytes +
		                           base_fp.kv_bytes_per_token * 512ull + 2ull * kMiB;
		HardwareProfile tight_hw;
		tight_hw.hip_available = false;
		/* fit_resolve_metal_budget_bytes takes 90% of metal_working_set_bytes. */
		tight_hw.metal_working_set_bytes = (need_base * 10ull) / 9ull + 1024ull;

		RouterModelConfig m;
		m.id = "auto-lora";
		m.model = model_dir;
		m.model_path = model_dir;
		m.mode_auto = false;
		m.mode = FitExecMode::SingleMetal;
		m.context_len = 512u;
		m.max_batch_size = 1u;
		m.weights = "auto";

		ModelFootprint fp_no_lora;
		std::string resolved_no_lora;
		CHECK(pops.inspect_model_isq(m, tight_hw, AutoPolicy::MetalOnly, 0u, 0u, 0u,
		                             fp_no_lora, resolved_no_lora, &err) == 0);
		CHECK_STR(resolved_no_lora, "none");

		m.loras = {"big=" + big_lora_dir + ":1"};
		ModelFootprint fp_with_lora;
		std::string resolved_with_lora;
		CHECK(pops.inspect_model_isq(m, tight_hw, AutoPolicy::MetalOnly, 0u, 0u, 0u,
		                             fp_with_lora, resolved_with_lora, &err) == 0);
		CHECK(resolved_with_lora != "none");
		/* After adding LoRA footprint, plan_model_fit MUST fit cleanly. */
		const uint64_t lora_bytes = 2ull * 2048ull * 512ull * sizeof(uint16_t);
		fp_with_lora.total_weight_bytes += lora_bytes;
		fp_with_lora.shared_trunk_bytes += lora_bytes;
		fp_with_lora.per_layer_bytes[0] += lora_bytes;
		FitRequest freq;
		freq.requested_context_len = m.context_len;
		freq.max_batch_size = m.max_batch_size.value_or(1u);
		freq.mode_explicit = true;
		freq.explicit_mode = FitExecMode::SingleMetal;
		freq.policy = AutoPolicy::MetalOnly;
		CHECK(plan_model_fit(fp_with_lora, tight_hw, freq).fits);
	}

	const std::string cmd = "rm -rf '" + root + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
	std::printf(
		"  [PASS] per-layer LoRA footprint attribution and weights=auto LoRA accounting\n");
}

void test_cuda_and_multi_egpu_pool()
{
	/* 1. CUDA-only eGPU host: hip-first and cuda-first both place onto cuda:0 and forward
	 *    --mode single-cuda + --cuda-vram-budget-gb. */
	{
		FakeCluster fc;
		fc.hw = HardwareProfile{};
		fc.hw.host_ram_bytes = 64ull * kGiB;
		fc.hw.metal_working_set_bytes = 48ull * kGiB;
		fc.hw.cuda_available = true;
		fc.hw.cuda_vram_total_bytes = 24ull * kGiB;
		fc.hw.cuda_vram_free_bytes = 23ull * kGiB;
		fc.footprints["/m/a.gguf"] = make_footprint(8ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::CudaFirst;
		RouterModelConfig m;
		m.id = "a";
		m.model = "/m/a.gguf";
		m.model_path = "/m/a.gguf";
		m.context_len = 4096u;
		m.cuda_vram_budget_gb = 20.0;
		cfg.models.push_back(m);

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		AcquireResult r = pool.acquire("a", 1000u);
		CHECK(r.ok());
		CHECK(r.plan.chosen_mode == FitExecMode::SingleCuda);
		CHECK_STR(r.plan.first_device_id, "cuda:0");

		const PoolStatusSnapshot st = pool.snapshot();
		CHECK(st.cuda_budget_bytes > 0u);
		CHECK(st.cuda_reserved_bytes == 8ull * kGiB);
		CHECK(st.hip_reserved_bytes == 0u);
		CHECK(st.metal_reserved_bytes == 0u);
		CHECK(st.devices.size() == 2u); /* metal + cuda:0 */

		/* Check forwarded child args */
		const std::vector<std::string> argv = fc.args_of(r.lease.pid());
		bool saw_mode = false, saw_budget = false;
		for (size_t i = 0; i + 1 < argv.size(); ++i) {
			if (argv[i] == "--mode" && argv[i + 1] == "single-cuda")
				saw_mode = true;
			if (argv[i] == "--cuda-vram-budget-gb" && argv[i + 1] == "20")
				saw_budget = true;
		}
		CHECK(saw_mode && saw_budget);
		r.lease.release();
		pool.shutdown_all();
	}

	/* 2. Single-eGPU gate: with experimental_multi_egpu = false on a 2-eGPU host (hip:0 +
	 *    cuda:0), only the first active eGPU is exposed and scheduled. */
	{
		FakeCluster fc;
		fc.hw = HardwareProfile{};
		fc.hw.host_ram_bytes = 64ull * kGiB;
		fc.hw.metal_working_set_bytes = 48ull * kGiB;
		fc.hw.hip_available = true;
		fc.hw.hip_vram_total_bytes = 32ull * kGiB;
		fc.hw.hip_vram_free_bytes = 31ull * kGiB;
		fc.hw.cuda_available = true;
		fc.hw.cuda_vram_total_bytes = 24ull * kGiB;
		fc.hw.cuda_vram_free_bytes = 23ull * kGiB;
		ExternalGpuInfo hip0;
		hip0.id = "hip:0";
		hip0.kind = FitGpuChoice::Hip;
		hip0.device_index = 0u;
		hip0.online = true;
		hip0.vram_total_bytes = 32ull * kGiB;
		hip0.vram_free_bytes = 31ull * kGiB;
		ExternalGpuInfo cuda0;
		cuda0.id = "cuda:0";
		cuda0.kind = FitGpuChoice::Cuda;
		cuda0.device_index = 0u;
		cuda0.online = true;
		cuda0.vram_total_bytes = 24ull * kGiB;
		cuda0.vram_free_bytes = 23ull * kGiB;
		fc.hw.external_gpus = {hip0, cuda0};

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.experimental_multi_egpu = false;

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		const PoolStatusSnapshot st = pool.snapshot();
		uint32_t online_egpus = 0u;
		bool hip0_online = false;
		bool cuda0_offline = false;
		for (const auto &d : st.devices) {
			if (d.id == "hip:0")
				hip0_online = d.online && d.budget_bytes > 0u;
			if (d.id == "cuda:0")
				cuda0_offline = !d.online && d.budget_bytes == 0u;
			if (d.id != "metal" && d.online)
				++online_egpus;
		}
		CHECK(online_egpus == 1u);
		CHECK(hip0_online && cuda0_offline);
		CHECK(st.cuda_budget_bytes == 0u);
		pool.shutdown_all();
	}

	/* 3. Multi-eGPU concurrent residency & device-scoped LRU eviction + targeted release
	 *    under experimental_multi_egpu = true (metal + hip:0 + hip:1 + cuda:0). */
	{
		FakeCluster fc;
		fc.hw = HardwareProfile{};
		fc.hw.host_ram_bytes = 64ull * kGiB;
		fc.hw.metal_working_set_bytes = 48ull * kGiB;
		ExternalGpuInfo hip0;
		hip0.id = "hip:0";
		hip0.kind = FitGpuChoice::Hip;
		hip0.device_index = 0u;
		hip0.online = true;
		hip0.vram_total_bytes = 32ull * kGiB;
		hip0.vram_free_bytes = 31ull * kGiB;
		ExternalGpuInfo hip1;
		hip1.id = "hip:1";
		hip1.kind = FitGpuChoice::Hip;
		hip1.device_index = 1u;
		hip1.online = true;
		hip1.vram_total_bytes = 16ull * kGiB; /* ~12.6 GiB usable */
		hip1.vram_free_bytes = 15ull * kGiB;
		ExternalGpuInfo cuda0;
		cuda0.id = "cuda:0";
		cuda0.kind = FitGpuChoice::Cuda;
		cuda0.device_index = 0u;
		cuda0.online = true;
		cuda0.vram_total_bytes = 24ull * kGiB;
		cuda0.vram_free_bytes = 23ull * kGiB;
		fc.hw.external_gpus = {hip0, hip1, cuda0};

		fc.footprints["/m/h0.gguf"] = make_footprint(8ull * kGiB);
		fc.footprints["/m/h1a.gguf"] = make_footprint(8ull * kGiB);
		fc.footprints["/m/h1b.gguf"] = make_footprint(8ull * kGiB);
		fc.footprints["/m/c0.gguf"] = make_footprint(8ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.experimental_multi_egpu = true;
		cfg.max_loaded = 8u;
		auto add_m = [&](const char *id, const char *path, const char *dev) {
			RouterModelConfig m;
			m.id = id;
			m.model = path;
			m.model_path = path;
			m.context_len = 4096u;
			m.device = dev;
			cfg.models.push_back(m);
		};
		add_m("h0", "/m/h0.gguf", "hip:0");
		add_m("h1a", "/m/h1a.gguf", "hip:1");
		add_m("h1b", "/m/h1b.gguf", "hip:1");
		add_m("c0", "/m/c0.gguf", "cuda:0");

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);

		AcquireResult r0 = pool.acquire("h0", 1000u);
		CHECK(r0.ok() && r0.plan.first_device_id == "hip:0");
		r0.lease.release();

		AcquireResult r1 = pool.acquire("h1a", 1000u);
		CHECK(r1.ok() && r1.plan.first_device_id == "hip:1");
		r1.lease.release();

		AcquireResult r2 = pool.acquire("c0", 1000u);
		CHECK(r2.ok() && r2.plan.chosen_mode == FitExecMode::SingleCuda &&
		      r2.plan.first_device_id == "cuda:0");
		r2.lease.release();

		/* Loading h1b onto hip:1 (~12.6 GiB budget) evicts ONLY h1a on hip:1; h0 on hip:0
		 * and c0 on cuda:0 stay resident. */
		AcquireResult r3 = pool.acquire("h1b", 1000u);
		CHECK(r3.ok() && r3.plan.first_device_id == "hip:1");
		r3.lease.release();

		const PoolStatusSnapshot st = pool.snapshot();
		CHECK(st.loaded_count == 3u);
		CHECK(st.hip_reserved_bytes == 16ull * kGiB);
		CHECK(st.cuda_reserved_bytes == 8ull * kGiB);
		bool h0_ready = false, h1a_unloaded = false, h1b_ready = false, c0_ready = false;
		for (const auto &s : st.slots) {
			if (s.id == "h0")
				h0_ready = (s.state == SlotState::Ready);
			if (s.id == "h1a")
				h1a_unloaded = (s.state == SlotState::Unloaded);
			if (s.id == "h1b")
				h1b_ready = (s.state == SlotState::Ready);
			if (s.id == "c0")
				c0_ready = (s.state == SlotState::Ready);
		}
		CHECK(h0_ready && h1a_unloaded && h1b_ready && c0_ready);

		/* Targeted release_memory("cuda") releases only c0. */
		const ReleaseReport rep_cuda = pool.release_memory("cuda", false);
		CHECK(rep_cuda.error.empty());
		CHECK(rep_cuda.released.size() == 1u && rep_cuda.released[0] == "c0");

		/* Targeted release_memory("hip:1") releases only h1b, keeping h0 on hip:0. */
		const ReleaseReport rep_h1 = pool.release_memory("hip:1", false);
		CHECK(rep_h1.error.empty());
		CHECK(rep_h1.released.size() == 1u && rep_h1.released[0] == "h1b");
		CHECK(pool.snapshot().loaded_count == 1u);

		/* Invalid scope rejected with non-empty error. */
		const ReleaseReport rep_bad = pool.release_memory("gpu:0", false);
		CHECK(!rep_bad.error.empty());

		pool.shutdown_all();
	}

	auto make_egpu = [](const char *id, FitGpuChoice kind, uint32_t idx, uint64_t vram) {
		ExternalGpuInfo g;
		g.id = id;
		g.kind = kind;
		g.device_index = idx;
		g.online = true;
		g.vram_total_bytes = vram;
		g.vram_free_bytes = vram > kGiB ? (vram - kGiB) : vram;
		return g;
	};

	/* 4. Multi-eGPU headroom spreading + policy preference: CudaFirst prefers cuda:0 over
	 * hip:0 even when hip:0 has larger free headroom, while spreading across cuda:0 & cuda:1. */
	{
		FakeCluster fc;
		fc.hw.metal_working_set_bytes = 4ull * kGiB;
		fc.hw.hip_available = false;
		fc.hw.cuda_available = false;
		fc.hw.external_gpus = {
			make_egpu("hip:0", FitGpuChoice::Hip, 0u, 32ull * kGiB),
			make_egpu("cuda:0", FitGpuChoice::Cuda, 0u, 16ull * kGiB),
			make_egpu("cuda:1", FitGpuChoice::Cuda, 1u, 16ull * kGiB),
		};
		fc.footprints["/m/a.gguf"] = make_footprint(10ull * kGiB);
		fc.footprints["/m/b.gguf"] = make_footprint(10ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::CudaFirst;
		cfg.experimental_multi_egpu = true;
		cfg.max_loaded = 4u;
		RouterModelConfig ma;
		ma.id = "a";
		ma.model = "/m/a.gguf";
		ma.model_path = "/m/a.gguf";
		ma.context_len = 4096u;
		RouterModelConfig mb = ma;
		mb.id = "b";
		mb.model = "/m/b.gguf";
		mb.model_path = "/m/b.gguf";
		cfg.models = {ma, mb};

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		AcquireResult ra = pool.acquire("a", 1000u);
		CHECK(ra.ok() && ra.plan.chosen_mode == FitExecMode::SingleCuda &&
		      ra.plan.first_device_id == "cuda:0");
		AcquireResult rb = pool.acquire("b", 1000u);
		CHECK(rb.ok() && rb.plan.chosen_mode == FitExecMode::SingleCuda &&
		      rb.plan.first_device_id == "cuda:1");
		ra.lease.release();
		rb.lease.release();
		pool.shutdown_all();
	}

	/* 5. [[devices]] filtering before single-eGPU gate + vram_budget_gb clamping in auto
	 * placement, validate_pins(), and child launch args. */
	{
		FakeCluster fc;
		fc.hw.metal_working_set_bytes = 4ull * kGiB;
		fc.hw.hip_available = false;
		fc.hw.cuda_available = false;
		fc.hw.external_gpus = {
			make_egpu("hip:0", FitGpuChoice::Hip, 0u, 32ull * kGiB),
			make_egpu("cuda:1", FitGpuChoice::Cuda, 1u, 32ull * kGiB),
		};
		fc.footprints["/m/med.gguf"] = make_footprint(8ull * kGiB);
		fc.footprints["/m/big.gguf"] = make_footprint(16ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst; /* hip:0 disabled -> cuda:1 survives gate */
		cfg.experimental_multi_egpu = false;
		cfg.max_loaded = 4u;
		RouterDeviceConfig d_hip;
		d_hip.id = "hip:0";
		d_hip.kind = FitGpuChoice::Hip;
		d_hip.enabled = false;
		RouterDeviceConfig d_cuda;
		d_cuda.id = "cuda:1";
		d_cuda.kind = FitGpuChoice::Cuda;
		d_cuda.enabled = true;
		d_cuda.vram_budget_gb = 12.0;
		cfg.devices = {d_hip, d_cuda};

		RouterModelConfig m_ok;
		m_ok.id = "med";
		m_ok.model = "/m/med.gguf";
		m_ok.model_path = "/m/med.gguf";
		m_ok.context_len = 4096u;
		m_ok.cuda_vram_budget_gb = 20.0; /* clamped to min(20, 12) = 12 */
		m_ok.pin = true;
		cfg.models = {m_ok};

		std::optional<double> spawned_cuda_cap;
		ChildProcessOps ops = fc.ops();
		auto base_spawn = ops.spawn_and_wait_ready;
		ops.spawn_and_wait_ready = [&](const RouterModelConfig &m, const FitPlan &plan,
		                               const std::string &tok, uint16_t &port, pid_t &pid,
		                               std::string &serr) {
			spawned_cuda_cap = m.cuda_vram_budget_gb;
			return base_spawn(m, plan, tok, port, pid, serr);
		};

		DevicePoolManager pool(ops);
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		CHECK(spawned_cuda_cap.has_value() && *spawned_cuda_cap == 12.0);

		/* Adding a 16 GiB pinned model fails validate_pins() against the 12 GiB device cap. */
		RouterConfig bad_cfg = cfg;
		RouterModelConfig m_big = m_ok;
		m_big.id = "big";
		m_big.model = "/m/big.gguf";
		m_big.model_path = "/m/big.gguf";
		bad_cfg.models = {m_big};
		CHECK(pool.reload_config(bad_cfg, &err) == -ENOMEM);

		pool.shutdown_all();
	}

	/* 6. validate_pins() multi-eGPU spreading & non-zero index + failed reload_config() does
	 * not mutate update_device_config(). */
	{
		FakeCluster fc;
		fc.hw.metal_working_set_bytes = 4ull * kGiB;
		fc.hw.hip_available = false;
		fc.hw.cuda_available = false;
		fc.hw.external_gpus = {
			make_egpu("cuda:0", FitGpuChoice::Cuda, 0u, 16ull * kGiB),
			make_egpu("cuda:1", FitGpuChoice::Cuda, 1u, 16ull * kGiB),
		};
		fc.footprints["/m/p1.gguf"] = make_footprint(10ull * kGiB);
		fc.footprints["/m/p2.gguf"] = make_footprint(10ull * kGiB);
		fc.footprints["/m/p3.gguf"] = make_footprint(10ull * kGiB);

		std::vector<RouterDeviceConfig> committed_devs;
		ChildProcessOps ops = fc.ops();
		ops.update_device_config = [&](const std::vector<RouterDeviceConfig> &devs,
		                               AutoPolicy, bool) { committed_devs = devs; };

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::CudaFirst;
		cfg.experimental_multi_egpu = true;
		cfg.max_loaded = 4u;
		RouterDeviceConfig d0;
		d0.id = "cuda:0";
		d0.kind = FitGpuChoice::Cuda;
		RouterDeviceConfig d1;
		d1.id = "cuda:1";
		d1.kind = FitGpuChoice::Cuda;
		cfg.devices = {d0, d1};
		auto mk_pin = [](const char *id, const char *p) {
			RouterModelConfig m;
			m.id = id;
			m.model = p;
			m.model_path = p;
			m.context_len = 4096u;
			m.pin = true;
			return m;
		};
		cfg.models = {mk_pin("p1", "/m/p1.gguf"), mk_pin("p2", "/m/p2.gguf")};

		DevicePoolManager pool(ops);
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		CHECK(committed_devs.size() == 2u);

		/* Failed reload (3 x 10 GiB pins do not fit 2 x 16 GiB) must NOT mutate committed_devs. */
		RouterConfig bad = cfg;
		bad.devices.push_back(RouterDeviceConfig{"hip:0", FitGpuChoice::Hip,
		                                         "/tmp/unvalidated.sock", std::nullopt,
		                                         true, 0});
		bad.models.push_back(mk_pin("p3", "/m/p3.gguf"));
		CHECK(pool.reload_config(bad, &err) == -ENOMEM);
		CHECK(committed_devs.size() == 2u);

		pool.shutdown_all();
	}

	/* 7. Auto-ISQ invalidates cached weights="auto" footprint when pinned CUDA bytes change. */
	{
		FakeCluster fc;
		fc.hw.metal_working_set_bytes = 4ull * kGiB;
		fc.hw.hip_available = false;
		fc.hw.cuda_available = false;
		fc.hw.external_gpus = {make_egpu("cuda:0", FitGpuChoice::Cuda, 0u, 24ull * kGiB)};
		fc.footprints["/m/pin_c.gguf"] = make_footprint(10ull * kGiB);
		fc.footprints["/m/auto_c.gguf"] = make_footprint(8ull * kGiB);

		std::vector<uint64_t> seen_locked_cuda;
		ChildProcessOps ops = fc.ops();
		ops.inspect_model_isq = [&](const RouterModelConfig &, const HardwareProfile &,
		                            AutoPolicy, uint64_t, uint64_t, uint64_t locked_cuda,
		                            ModelFootprint &out, std::string &out_resolved,
		                            std::string *) -> int {
			seen_locked_cuda.push_back(locked_cuda);
			out = make_footprint(locked_cuda > 0u ? 4ull * kGiB : 8ull * kGiB);
			out_resolved = (locked_cuda > 0u) ? "q4_0" : "none";
			return 0;
		};

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::CudaFirst;
		cfg.max_loaded = 4u;
		RouterModelConfig pin_m;
		pin_m.id = "pin-c";
		pin_m.model = "/m/pin_c.gguf";
		pin_m.model_path = "/m/pin_c.gguf";
		pin_m.context_len = 4096u;
		pin_m.pin = false;
		RouterModelConfig auto_m;
		auto_m.id = "auto-c";
		auto_m.model = "/m/auto_c.gguf";
		auto_m.model_path = "/m/auto_c.gguf";
		auto_m.context_len = 4096u;
		auto_m.weights = "auto";
		cfg.models = {pin_m, auto_m};

		DevicePoolManager pool(ops);
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		{
			AcquireResult r = pool.acquire("auto-c", 1000u);
			CHECK(r.ok());
		}
		CHECK(seen_locked_cuda.size() == 1u && seen_locked_cuda[0] == 0u);
		CHECK(pool.unload_model("auto-c", true) == 0);

		/* Pin pin-c on cuda:0 and load it; next acquire of auto-c must re-inspect with
		 * locked_cuda > 0. */
		RouterConfig cfg2 = cfg;
		cfg2.models[0].pin = true;
		CHECK(pool.reload_config(cfg2, &err) == 0);
		{
			AcquireResult rp = pool.acquire("pin-c", 1000u);
			CHECK(rp.ok());
		}
		{
			AcquireResult r2 = pool.acquire("auto-c", 1000u);
			CHECK(r2.ok());
		}
		CHECK(seen_locked_cuda.size() == 2u && seen_locked_cuda[1] > 0u);
		pool.shutdown_all();
	}

	/* 8. resolve_child_cuda_visible_devices maps logical index through parent list. */
	CHECK_STR(resolve_child_cuda_visible_devices(0u, nullptr), "0");
	CHECK_STR(resolve_child_cuda_visible_devices(1u, ""), "1");
	CHECK_STR(resolve_child_cuda_visible_devices(1u, "2,5,7"), "5");
	CHECK_STR(resolve_child_cuda_visible_devices(0u, " GPU-aaa , GPU-bbb "), "GPU-aaa");
	CHECK_STR(resolve_child_cuda_visible_devices(1u, " GPU-aaa , GPU-bbb "), "GPU-bbb");

	std::printf("  [PASS] CUDA single-GPU placement, multi-eGPU gate, per-device LRU eviction, "
	            "and scoped release_memory\n");
}

void test_egpu_hotplug_disconnect_and_metal_failover()
{
	/* Scenarios 1-4: 1-probe transient glitch debounce, 2-probe disconnect, crash-reactive
	 * 1-probe disconnect, AcquireError::DeviceOffline on explicit eGPU, and lazy Metal
	 * failover for unpinned auto models. */
	{
		FakeCluster fc;
		fc.hw = make_mac64_r9700();
		fc.footprints["/m/auto.gguf"] = make_footprint(8ull * kGiB);
		fc.footprints["/m/hiponly.gguf"] = make_footprint(8ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.max_loaded = 8u;
		cfg.egpu_health_interval_sec = 0u;

		RouterModelConfig m_auto;
		m_auto.id = "auto-m";
		m_auto.model = "/m/auto.gguf";
		m_auto.model_path = "/m/auto.gguf";
		m_auto.context_len = 4096u;
		cfg.models.push_back(m_auto);

		RouterModelConfig m_hip;
		m_hip.id = "hip-only";
		m_hip.model = "/m/hiponly.gguf";
		m_hip.model_path = "/m/hiponly.gguf";
		m_hip.mode_auto = false;
		m_hip.mode = FitExecMode::SingleHip;
		m_hip.context_len = 4096u;
		cfg.models.push_back(m_hip);

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);

		/* Load both onto hip:0. */
		AcquireResult ra = pool.acquire("auto-m", 1000u);
		CHECK(ra.ok() && ra.plan.chosen_mode == FitExecMode::SingleHip);
		const pid_t auto_hip_pid = ra.lease.pid();
		ra.lease.release();

		AcquireResult rh = pool.acquire("hip-only", 1000u);
		CHECK(rh.ok() && rh.plan.chosen_mode == FitExecMode::SingleHip);
		rh.lease.release();

		/* Scenario 1: single transient probe glitch must be debounced (no disconnect,
		 * children remain Ready). */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			fc.hw.external_gpus.clear();
		}
		pool.probe_devices_now();
		PoolStatusSnapshot st = pool.snapshot();
		CHECK(st.egpu_disconnects_total == 0u);
		CHECK(st.loaded_count == 2u);
		CHECK(fc.live_count() == 2);

		/* Healthy probe resets consecutive failure count; another single glitch still
		 * does not trip offline. */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw = make_mac64_r9700();
		}
		pool.probe_devices_now();
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			fc.hw.external_gpus.clear();
		}
		pool.probe_devices_now();
		CHECK(pool.snapshot().egpu_disconnects_total == 0u);
		CHECK(fc.live_count() == 2);

		/* Scenario 2: 2nd consecutive failed probe trips hip:0 offline & reaps both HIP
		 * children. */
		pool.probe_devices_now();
		st = pool.snapshot();
		CHECK(st.egpu_disconnects_total == 1u);
		CHECK(st.loaded_count == 0u);
		CHECK(fc.live_count() == 0);
		CHECK(st.hip_budget_bytes == 0u);

		/* Scenario 3: explicit single-hip model returns AcquireError::DeviceOffline. */
		const int spawns_before = fc.spawns();
		AcquireResult rh_off = pool.acquire("hip-only", 1000u);
		CHECK(rh_off.error == AcquireError::DeviceOffline);
		CHECK_STR(acquire_error_name(rh_off.error), "device_offline");
		CHECK(fc.spawns() == spawns_before);

		/* Scenario 4: unpinned auto model lazily fails over to SingleMetal on next
		 * acquire and increments egpu_failovers_total. */
		AcquireResult ra_metal = pool.acquire("auto-m", 1000u);
		CHECK(ra_metal.ok());
		CHECK(ra_metal.plan.chosen_mode == FitExecMode::SingleMetal);
		CHECK(ra_metal.lease.pid() != auto_hip_pid);
		ra_metal.lease.release();
		st = pool.snapshot();
		CHECK(st.egpu_failovers_total == 1u);

		/* Reconnect hip:0 -> increments egpu_reconnects_total, keeps running Metal child
		 * intact, and lets hip-only load again. */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw = make_mac64_r9700();
		}
		pool.probe_devices_now();
		st = pool.snapshot();
		CHECK(st.egpu_reconnects_total == 1u);
		CHECK(st.loaded_count == 1u); /* auto-m stayed on Metal without eviction */
		AcquireResult rh_back = pool.acquire("hip-only", 1000u);
		CHECK(rh_back.ok() && rh_back.plan.chosen_mode == FitExecMode::SingleHip);
		const pid_t hip_pid2 = rh_back.lease.pid();
		rh_back.lease.release();

		/* Crash-reactive 1-probe disconnect: unplug + mark_child_crashed trips hip:0
		 * offline on a single probe! */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			fc.hw.external_gpus.clear();
		}
		fc.crash(hip_pid2);
		pool.mark_child_crashed("hip-only", hip_pid2);
		st = pool.snapshot();
		CHECK(st.egpu_disconnects_total == 2u);
		CHECK(st.hip_budget_bytes == 0u);

		pool.shutdown_all();
	}

	/* Scenario 5: Pinned auto models eagerly respawn onto Metal on disconnect while
	 * oversized pinned auto models degrade gracefully without evicting existing Metal pins. */
	{
		FakeCluster fc;
		fc.hw = make_mac64_r9700(); /* Metal budget 43.2 GiB, HIP budget ~23.5 GiB */
		fc.footprints["/m/pin_metal.gguf"] = make_footprint(34ull * kGiB);
		fc.footprints["/m/pin_small.gguf"] = make_footprint(6ull * kGiB);
		fc.footprints["/m/pin_big.gguf"] = make_footprint(12ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.max_loaded = 8u;
		cfg.egpu_health_interval_sec = 0u;

		RouterModelConfig pm;
		pm.id = "pin-metal";
		pm.model = "/m/pin_metal.gguf";
		pm.model_path = "/m/pin_metal.gguf";
		pm.mode_auto = false;
		pm.mode = FitExecMode::SingleMetal;
		pm.pin = true;
		pm.context_len = 4096u;

		RouterModelConfig ps;
		ps.id = "pin-small";
		ps.model = "/m/pin_small.gguf";
		ps.model_path = "/m/pin_small.gguf";
		ps.pin = true;
		ps.context_len = 4096u;

		RouterModelConfig pb;
		pb.id = "pin-big";
		pb.model = "/m/pin_big.gguf";
		pb.model_path = "/m/pin_big.gguf";
		pb.pin = true;
		pb.context_len = 4096u;

		cfg.models = {pm, ps, pb};

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		PoolStatusSnapshot st = pool.snapshot();
		CHECK(st.loaded_count == 3u);
		CHECK(st.metal_reserved_bytes == 34ull * kGiB);
		CHECK(st.hip_reserved_bytes == 18ull * kGiB);

		/* Unplug hip:0 (2 probes). pin-small (6 GiB) fits beside pin-metal (34 GiB) in
		 * 43.2 GiB Metal budget and eagerly respawns; pin-big (12 GiB) does not fit and
		 * degrades cleanly to Unloaded without evicting pin-metal! */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			fc.hw.external_gpus.clear();
		}
		pool.probe_devices_now();
		pool.probe_devices_now();
		st = pool.snapshot();
		CHECK(st.egpu_disconnects_total == 1u);
		CHECK(st.egpu_failovers_total == 1u);
		CHECK(st.loaded_count == 2u);
		CHECK(st.metal_reserved_bytes == 40ull * kGiB);
		bool pm_ready = false, ps_metal = false, pb_unloaded = false;
		for (const auto &s : st.slots) {
			if (s.id == "pin-metal")
				pm_ready = (s.state == SlotState::Ready);
			if (s.id == "pin-small")
				ps_metal = (s.state == SlotState::Ready &&
				            s.plan.chosen_mode == FitExecMode::SingleMetal);
			if (s.id == "pin-big")
				pb_unloaded = (s.state == SlotState::Unloaded);
		}
		CHECK(pm_ready && ps_metal && pb_unloaded);
		pool.shutdown_all();
	}

	/* Scenario 6: Cold-start with eGPU unplugged -> hot-plug reconnect preserves running
	 * Metal child and makes hip:0 available to subsequent cold loads. */
	{
		FakeCluster fc;
		fc.hw = HardwareProfile{};
		fc.hw.host_ram_bytes = 64ull * kGiB;
		fc.hw.metal_working_set_bytes = 48ull * kGiB;
		fc.hw.hip_available = false;
		fc.footprints["/m/a.gguf"] = make_footprint(6ull * kGiB);
		fc.footprints["/m/b.gguf"] = make_footprint(6ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.max_loaded = 8u;
		cfg.egpu_health_interval_sec = 0u;
		RouterModelConfig ma;
		ma.id = "a";
		ma.model = "/m/a.gguf";
		ma.model_path = "/m/a.gguf";
		ma.context_len = 4096u;
		RouterModelConfig mb = ma;
		mb.id = "b";
		mb.model = "/m/b.gguf";
		mb.model_path = "/m/b.gguf";
		cfg.models = {ma, mb};

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);

		AcquireResult ra = pool.acquire("a", 1000u);
		CHECK(ra.ok() && ra.plan.chosen_mode == FitExecMode::SingleMetal);
		const pid_t a_pid = ra.lease.pid();
		ra.lease.release();

		/* Hot-plug R9700. */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw = make_mac64_r9700();
		}
		pool.probe_devices_now();
		PoolStatusSnapshot st = pool.snapshot();
		CHECK(st.egpu_reconnects_total == 1u);
		CHECK(st.loaded_count == 1u);
		CHECK(st.slots[0].pid == a_pid); /* running Metal child NOT evicted */

		/* Subsequent cold load uses the newly hot-plugged hip:0. */
		AcquireResult rb = pool.acquire("b", 1000u);
		CHECK(rb.ok() && rb.plan.chosen_mode == FitExecMode::SingleHip &&
		      rb.plan.first_device_id == "hip:0");
		rb.lease.release();

		pool.shutdown_all();
	}

	/* Scenario 7: Partial split overrides in explicit_required_offline_device_locked()
	 * match model_fit defaults (LayerSplit/PrefillDecode/PrefillAccel default Hip/Metal;
	 * ExpertSplit defaults Metal/Hip). */
	{
		FakeCluster fc;
		fc.hw = make_mac64_r9700();
		fc.footprints["/m/s.gguf"] = make_footprint(6ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.max_loaded = 8u;
		cfg.egpu_health_interval_sec = 0u;
		auto mk = [](const char *id, FitExecMode mode, std::optional<FitGpuChoice> g1,
		             std::optional<FitGpuChoice> g2, bool is_pd = false) {
			RouterModelConfig m;
			m.id = id;
			m.model = "/m/s.gguf";
			m.model_path = "/m/s.gguf";
			m.context_len = 4096u;
			m.mode_auto = false;
			m.mode = mode;
			if (is_pd) {
				m.prefill_gpu = g1;
				m.decode_gpu = g2;
			} else {
				m.first_gpu = g1;
				m.second_gpu = g2;
			}
			return m;
		};
		/* LayerSplit default = (Hip, Metal):
		 *  - second_gpu=Metal still requires first=Hip -> DeviceOffline when hip offline
		 *  - first_gpu=Metal -> (Metal, Metal), NOT DeviceOffline when hip offline */
		cfg.models = {
			mk("ls-sec-metal", FitExecMode::LayerSplit, std::nullopt,
		           FitGpuChoice::Metal),
			mk("ls-first-metal", FitExecMode::LayerSplit, FitGpuChoice::Metal,
		           std::nullopt),
			/* ExpertSplit default = (Metal, Hip):
			 *  - first_gpu=Metal still requires second=Hip -> DeviceOffline
			 *  - second_gpu=Metal -> (Metal, Metal), NOT DeviceOffline */
			mk("es-first-metal", FitExecMode::ExpertSplit, FitGpuChoice::Metal,
		           std::nullopt),
			mk("es-sec-metal", FitExecMode::ExpertSplit, std::nullopt,
		           FitGpuChoice::Metal),
			/* PrefillDecode default = (Hip, Metal):
			 *  - decode_gpu=Metal still requires prefill=Hip -> DeviceOffline
			 *  - prefill_gpu=Metal -> (Metal, Metal), NOT DeviceOffline */
			mk("pd-dec-metal", FitExecMode::PrefillDecode, std::nullopt,
		           FitGpuChoice::Metal, true),
			mk("pd-pre-metal", FitExecMode::PrefillDecode, FitGpuChoice::Metal,
		           std::nullopt, true),
		};

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			fc.hw.external_gpus.clear();
		}
		pool.probe_devices_now();
		pool.probe_devices_now();

		CHECK(pool.acquire("ls-sec-metal", 100u).error == AcquireError::DeviceOffline);
		CHECK(pool.acquire("ls-first-metal", 100u).error != AcquireError::DeviceOffline);
		CHECK(pool.acquire("es-first-metal", 100u).error == AcquireError::DeviceOffline);
		CHECK(pool.acquire("es-sec-metal", 100u).error != AcquireError::DeviceOffline);
		CHECK(pool.acquire("pd-dec-metal", 100u).error == AcquireError::DeviceOffline);
		CHECK(pool.acquire("pd-pre-metal", 100u).error != AcquireError::DeviceOffline);
		pool.shutdown_all();
	}

	/* Scenario 8: Crash-reactive pinned auto failover (mark_child_crashed) AND idle child
	 * death in acquire() both trigger single-probe failover to Metal. */
	{
		FakeCluster fc;
		fc.hw = make_mac64_r9700();
		fc.footprints["/m/p.gguf"] = make_footprint(6ull * kGiB);
		fc.footprints["/m/u.gguf"] = make_footprint(6ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.max_loaded = 8u;
		cfg.egpu_health_interval_sec = 0u;
		RouterModelConfig mp;
		mp.id = "pin-auto";
		mp.model = "/m/p.gguf";
		mp.model_path = "/m/p.gguf";
		mp.context_len = 4096u;
		mp.pin = true;
		RouterModelConfig mu_m;
		mu_m.id = "unpin-auto";
		mu_m.model = "/m/u.gguf";
		mu_m.model_path = "/m/u.gguf";
		mu_m.context_len = 4096u;
		cfg.models = {mp, mu_m};

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		PoolStatusSnapshot st = pool.snapshot();
		pid_t pin_pid = 0;
		for (const auto &s : st.slots) {
			if (s.id == "pin-auto") {
				CHECK(s.plan.chosen_mode == FitExecMode::SingleHip);
				pin_pid = s.pid;
			}
		}
		CHECK(pin_pid > 0);

		/* Disconnect hip:0 and report crash of pinned auto model -> single reactive probe
		 * trips hip:0 offline and eagerly fails pin-auto over to SingleMetal! */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			fc.hw.external_gpus.clear();
		}
		pool.mark_child_crashed("pin-auto", pin_pid);
		st = pool.snapshot();
		CHECK(st.egpu_disconnects_total == 1u);
		CHECK(st.egpu_failovers_total == 1u);
		bool pin_on_metal = false;
		for (const auto &s : st.slots) {
			if (s.id == "pin-auto" && s.state == SlotState::Ready &&
			    s.plan.chosen_mode == FitExecMode::SingleMetal)
				pin_on_metal = true;
		}
		CHECK(pin_on_metal);

		/* Reconnect hip:0, load unpin-auto on hip:0, kill child while idle, unplug hip:0,
		 * and acquire() -> detects dead idle eGPU child, probes reactively, fails over to Metal. */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw = make_mac64_r9700();
		}
		pool.probe_devices_now();
		pid_t u_pid = 0;
		{
			AcquireResult ru = pool.acquire("unpin-auto", 1000u);
			CHECK(ru.ok() && ru.plan.chosen_mode == FitExecMode::SingleHip);
			u_pid = ru.lease.pid();
		}
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.dead.insert(u_pid);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			fc.hw.external_gpus.clear();
		}
		{
			AcquireResult ru2 = pool.acquire("unpin-auto", 1000u);
			CHECK(ru2.ok() && ru2.plan.chosen_mode == FitExecMode::SingleMetal);
		}
		st = pool.snapshot();
		CHECK(st.egpu_disconnects_total == 2u);
		CHECK(st.egpu_failovers_total == 2u);
		pool.shutdown_all();
	}

	/* Scenario 9: Single-eGPU gate during 1-probe debounce + auto-ISQ invalidation on
	 * hot-plug transitions + mid-spawn disconnect reaping. */
	{
		FakeCluster fc;
		fc.hw = make_mac64_r9700();
		fc.footprints["/m/a.gguf"] = make_footprint(6ull * kGiB);

		std::atomic<int> isq_calls{0};
		std::atomic<bool> disconnect_during_spawn{false};
		DevicePoolManager *pool_ptr = nullptr;
		ChildProcessOps ops = fc.ops();
		ops.inspect_model_isq = [&](const RouterModelConfig &, const HardwareProfile &,
		                            AutoPolicy, uint64_t, uint64_t, uint64_t,
		                            ModelFootprint &out, std::string &out_res,
		                            std::string *) -> int {
			++isq_calls;
			out = make_footprint(6ull * kGiB);
			out_res = "none";
			return 0;
		};
		auto base_spawn = ops.spawn_and_wait_ready;
		ops.spawn_and_wait_ready = [&](const RouterModelConfig &m, const FitPlan &plan,
		                               const std::string &tok, uint16_t &port, pid_t &pid,
		                               std::string &serr) {
			const int rc = base_spawn(m, plan, tok, port, pid, serr);
			if (disconnect_during_spawn.exchange(false) && pool_ptr) {
				{
					std::lock_guard<std::mutex> lk(fc.mu);
					fc.hw.hip_available = false;
					fc.hw.hip_vram_total_bytes = 0u;
					fc.hw.hip_vram_free_bytes = 0u;
					fc.hw.external_gpus.clear();
				}
				pool_ptr->probe_devices_now();
				pool_ptr->probe_devices_now();
			}
			return rc;
		};

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.experimental_multi_egpu = false;
		cfg.max_loaded = 4u;
		cfg.egpu_health_interval_sec = 0u;
		RouterModelConfig ma;
		ma.id = "a";
		ma.model = "/m/a.gguf";
		ma.model_path = "/m/a.gguf";
		ma.context_len = 4096u;
		ma.weights = "auto";
		cfg.models = {ma};

		DevicePoolManager pool(ops);
		pool_ptr = &pool;
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);

		/* Single-eGPU gate during 1-probe debounce: swap hip:0 -> cuda:0 on probe 1.
		 * hip:0 is debounced-online, so cuda:0 must NOT become online simultaneously! */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.hip_available = false;
			fc.hw.hip_vram_total_bytes = 0u;
			fc.hw.hip_vram_free_bytes = 0u;
			ExternalGpuInfo cuda0;
			cuda0.id = "cuda:0";
			cuda0.kind = FitGpuChoice::Cuda;
			cuda0.device_index = 0u;
			cuda0.online = true;
			cuda0.vram_total_bytes = 24ull * kGiB;
			cuda0.vram_free_bytes = 23ull * kGiB;
			fc.hw.external_gpus = {cuda0};
		}
		pool.probe_devices_now();
		{
			const PoolStatusSnapshot st = pool.snapshot();
			uint32_t online_egpus = 0u;
			for (const auto &d : st.devices) {
				if (d.id != "metal" && d.online)
					++online_egpus;
			}
			CHECK(online_egpus == 1u);
		}
		/* Probe 2 trips hip:0 offline and promotes cuda:0 (still only 1 online eGPU). */
		pool.probe_devices_now();
		{
			const PoolStatusSnapshot st = pool.snapshot();
			uint32_t online_egpus = 0u;
			bool cuda_online = false;
			for (const auto &d : st.devices) {
				if (d.id != "metal" && d.online) {
					++online_egpus;
					if (d.id == "cuda:0")
						cuda_online = true;
				}
			}
			CHECK(online_egpus == 1u && cuda_online);
		}

		/* Restore hip:0 only and test mid-spawn disconnect reaping + Metal failover +
		 * auto-ISQ re-inspection. */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw = make_mac64_r9700();
		}
		pool.probe_devices_now();
		pool.probe_devices_now();
		disconnect_during_spawn.store(true);
		const int isq_before = isq_calls.load();
		{
			AcquireResult ra = pool.acquire("a", 1000u);
			/* Spawn on hip:0 finished after hip:0 went offline -> reaped and retried
			 * onto SingleMetal, AND weights="auto" re-inspected! */
			CHECK(ra.ok() && ra.plan.chosen_mode == FitExecMode::SingleMetal);
		}
		CHECK(isq_calls.load() >= isq_before + 2);
		pool.shutdown_all();
	}

	/* Scenario 10: reaper_loop periodic health probing + immediate wakeup when reload_config()
	 * tightens egpu_health_interval. */
	{
		FakeCluster fc;
		fc.hw = make_mac64_r9700();
		fc.footprints["/m/a.gguf"] = make_footprint(6ull * kGiB);

		std::atomic<int> probes{0};
		ChildProcessOps ops = fc.ops();
		auto base_probe = ops.probe_hardware;
		ops.probe_hardware = [&]() {
			++probes;
			return base_probe();
		};
		ops.now_ms = []() {
			return std::chrono::duration_cast<std::chrono::milliseconds>(
				       std::chrono::steady_clock::now().time_since_epoch())
			        .count();
		};

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst;
		cfg.max_loaded = 4u;
		cfg.egpu_health_interval_sec = 60u;
		RouterModelConfig ma;
		ma.id = "a";
		ma.model = "/m/a.gguf";
		ma.model_path = "/m/a.gguf";
		ma.context_len = 4096u;
		cfg.models = {ma};

		DevicePoolManager pool(ops);
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		pool.start_idle_reaper(60000u); /* long idle interval so only reload wakeup fires */

		/* Tighten egpu_health_interval to 1s via reload_config() -> reaper wakes up
		 * promptly instead of sleeping 60s, and runs a health probe within ~1.5s. */
		RouterConfig cfg2 = cfg;
		cfg2.egpu_health_interval_sec = 1u;
		const int probes_before_reload = probes.load();
		CHECK(pool.reload_config(cfg2, &err) == 0);
		const int probes_after_reload = probes.load();
		CHECK(probes_after_reload > probes_before_reload);

		bool probed_by_reaper = false;
		for (int i = 0; i < 40; ++i) {
			if (probes.load() > probes_after_reload) {
				probed_by_reaper = true;
				break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
		}
		CHECK(probed_by_reaper);
		pool.shutdown_all();
	}

	/* Scenario 11: Attaching a second eGPU while an eGPU is already active under
	 * !experimental_multi_egpu preserves the active eGPU (zero disconnects/reaps), AND
	 * when the reaper thread is running, crash-reactive pinned failover is offloaded to
	 * the reaper instead of blocking mark_child_crashed(). */
	{
		FakeCluster fc;
		fc.hw = HardwareProfile{};
		fc.hw.host_ram_bytes = 64ull * kGiB;
		fc.hw.metal_working_set_bytes = 48ull * kGiB;
		ExternalGpuInfo cuda0;
		cuda0.id = "cuda:0";
		cuda0.kind = FitGpuChoice::Cuda;
		cuda0.device_index = 0u;
		cuda0.online = true;
		cuda0.vram_total_bytes = 24ull * kGiB;
		cuda0.vram_free_bytes = 23ull * kGiB;
		fc.hw.external_gpus = {cuda0};
		fc.footprints["/m/c.gguf"] = make_footprint(6ull * kGiB);

		RouterConfig cfg;
		cfg.auto_policy = AutoPolicy::HipFirst; /* prefers HIP, but cuda:0 starts active */
		cfg.experimental_multi_egpu = false;
		cfg.max_loaded = 4u;
		cfg.egpu_health_interval_sec = 0u;
		RouterModelConfig mc;
		mc.id = "c";
		mc.model = "/m/c.gguf";
		mc.model_path = "/m/c.gguf";
		mc.context_len = 4096u;
		mc.pin = true;
		cfg.models = {mc};

		DevicePoolManager pool(fc.ops());
		std::string err;
		CHECK(pool.init(cfg, &err) == 0);
		PoolStatusSnapshot st = pool.snapshot();
		CHECK(st.slots[0].state == SlotState::Ready &&
		      st.slots[0].plan.chosen_mode == FitExecMode::SingleCuda);
		const pid_t cuda_pid = st.slots[0].pid;

		/* Attach hip:0 while cuda:0 is active under HipFirst + !experimental_multi_egpu.
		 * Multiple health probes must keep cuda:0 online and NOT disconnect or reap it! */
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			ExternalGpuInfo hip0;
			hip0.id = "hip:0";
			hip0.kind = FitGpuChoice::Hip;
			hip0.device_index = 0u;
			hip0.online = true;
			hip0.vram_total_bytes = 32ull * kGiB;
			hip0.vram_free_bytes = 31ull * kGiB;
			fc.hw.external_gpus = {hip0, cuda0};
		}
		pool.probe_devices_now();
		pool.probe_devices_now();
		pool.probe_devices_now();
		st = pool.snapshot();
		CHECK(st.egpu_disconnects_total == 0u);
		CHECK(st.slots[0].state == SlotState::Ready && st.slots[0].pid == cuda_pid);
		bool hip_online = false, cuda_online = false;
		for (const auto &d : st.devices) {
			if (d.id == "hip:0")
				hip_online = d.online;
			if (d.id == "cuda:0")
				cuda_online = d.online;
		}
		CHECK(cuda_online && !hip_online);

		/* Start reaper thread, unplug both eGPUs, crash cuda child -> mark_child_crashed
		 * offloads pinned failover to reaper thread which respawns onto SingleMetal. */
		pool.start_idle_reaper(60000u);
		{
			std::lock_guard<std::mutex> lk(fc.mu);
			fc.hw.external_gpus.clear();
			fc.hw.hip_available = false;
			fc.hw.cuda_available = false;
			fc.dead.insert(cuda_pid);
		}
		pool.mark_child_crashed("c", cuda_pid);
		bool failed_over = false;
		for (int i = 0; i < 40; ++i) {
			st = pool.snapshot();
			if (st.egpu_failovers_total == 1u &&
			    st.slots[0].state == SlotState::Ready &&
			    st.slots[0].plan.chosen_mode == FitExecMode::SingleMetal) {
				failed_over = true;
				break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(25));
		}
		CHECK(failed_over);
		pool.shutdown_all();
	}

	std::printf(
		"  [PASS] eGPU hot-plug disconnect debounce, crash-reactive probe, DeviceOffline, "
		"Metal failover, and lazy reconnect\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	/* The production ops exec "<libexec>/cinder-serve"; the POSIX test points that at this binary. */
	const char *slash = std::strrchr(argv[0], '/');
	if (std::strcmp(slash ? slash + 1 : argv[0], "cinder-serve") == 0)
		return run_stub_serve(argc, argv);

	std::printf("test_device_pool\n");
	test_concurrent_multi_device_hosting();
	test_device_scoped_lru_eviction();
	test_lru_order_follows_last_use();
	test_unified_eviction_across_both_pools();
	test_explicit_split_reservations();
	test_pin_protection_and_spillover();
	test_startup_pin_overflow();
	test_load_coalescing();
	test_inspection_waiters();
	test_busy_wait_and_timeout();
	test_model_too_large_and_errors();
	test_max_loaded_slots();
	test_idle_reaper_ttl();
	test_keep_alive_overrides();
	test_background_idle_reaper();
	test_crash_recovery();
	test_release_memory_scopes();
	test_load_failure_handling();
	test_unload_model();
	test_shutdown();
	test_reload_config();
	test_reload_respects_live_pins();
	test_lease_generations_survive_readd();
	test_child_args();
	test_child_args_gpu_watchdog();
	test_child_args_disk_prefix_cache();
	test_auto_isq_cache_invalidation();
	test_runtime_files();
	test_posix_child_ops();
	test_lora_per_layer_footprint_and_auto_isq();
	test_cuda_and_multi_egpu_pool();
	test_egpu_hotplug_disconnect_and_metal_failover();
	std::printf("[PASS] test_device_pool: device-aware pool, eviction, pinning, TTL, crash recovery, POSIX child ops\n");
	return 0;
}
