/*
 * Cinder CLI: src/cli/device_pool/device_pool_lifecycle.cpp
 *
 * Unloading, memory release, crash recovery, idle reaper, config reload, snapshot, and shutdown.
 */
#include "cli/cinder_device_pool.h"
#include "cli/device_pool/internal/device_pool_internal.h"
#include "base/log.h"
#include "cli/cinder_router_config.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <thread>
#include <utility>
#include <vector>

namespace cinder::cli
{

using namespace device_pool_internal;

int DevicePoolManager::unload_model(const std::string &model_id, bool force, std::string *err)
{
	auto fail = [&](int rc, std::string msg) {
		if (err)
			*err = std::move(msg);
		return rc;
	};
	std::unique_lock<std::mutex> lk(mu_);
	for (;;) {
		Slot *s = find_locked(model_id);
		if (!s)
			return fail(-ENOENT, "unknown model '" + model_id + "'");
		switch (s->state) {
		case SlotState::Unloaded:
			return 0;
		case SlotState::Unloading:
			cv_.wait(lk); /* someone else is stopping it: wait for that to finish */
			continue;
		case SlotState::Loading:
			return fail(-EBUSY, "model '" + model_id + "' is loading");
		case SlotState::Ready:
			if (s->active > 0u && !force) {
				return fail(-EBUSY, "model '" + model_id + "' has " +
				                            std::to_string(s->active) +
				                            " active request(s); retry later or "
				                            "force the unload");
			}
			reap_locked(lk, {begin_unload_locked(*s)});
			return 0;
		}
	}
}

ReleaseReport DevicePoolManager::release_memory(std::string_view device_scope, bool include_pinned)
{
	ReleaseReport rep;
	const bool all = device_scope == "all";
	const bool metal = device_scope == "metal";
	const bool hip = device_scope == "hip";
	if (!all && !metal && !hip) {
		rep.error = "device must be one of all, metal, hip";
		return rep;
	}

	std::unique_lock<std::mutex> lk(mu_);
	std::vector<Victim> victims;
	for (auto &s : slots_) {
		const bool on_device =
			all ? s->state != SlotState::Unloaded
			    : ((metal && s->metal_reserved > 0u) || (hip && s->hip_reserved > 0u));
		if (!on_device || s->state == SlotState::Unloading ||
		    s->state == SlotState::Unloaded) {
			continue;
		}
		if (s->cfg.pin && !include_pinned) {
			rep.skipped_pinned.push_back(s->cfg.id);
		} else if (s->state == SlotState::Loading || s->active > 0u) {
			rep.skipped_busy.push_back(s->cfg.id);
		} else {
			victims.push_back(begin_unload_locked(*s));
			rep.released.push_back(s->cfg.id);
		}
	}
	reap_locked(lk, victims);
	erase_drained_locked();
	return rep;
}

void DevicePoolManager::mark_child_crashed(const std::string &model_id, pid_t failed_pid)
{
	std::unique_lock<std::mutex> lk(mu_);
	Slot *s = find_locked(model_id);
	if (!s || s->state != SlotState::Ready || (failed_pid > 0 && s->pid != failed_pid))
		return; /* unknown model, already handled, or a report about an earlier child */
	++crashes_total_;
	s->keep_alive_override_ms.reset();
	reap_locked(lk, {begin_unload_locked(*s)});
	erase_drained_locked();
}

void DevicePoolManager::reap_idle_now()
{
	std::unique_lock<std::mutex> lk(mu_);
	if (shutting_down_)
		return;
	const int64_t now = ops_.now_ms();
	std::vector<Victim> expired;
	for (auto &s : slots_) {
		if (s->state != SlotState::Ready || s->active > 0u)
			continue;
		bool expire = s->removed; /* dropped from the config: stop as soon as it is idle */
		if (!expire && !s->cfg.pin) {
			if (s->keep_alive_override_ms.has_value()) {
				const int64_t ov = *s->keep_alive_override_ms;
				expire = ov == 0 || (ov > 0 && (now - s->last_used_ms) >= ov);
			} else {
				const uint32_t ttl = idle_ttl_locked(*s);
				expire = ttl > 0u && (now - s->last_used_ms) >=
				                             static_cast<int64_t>(ttl) * 1000;
			}
		}
		if (expire)
			expired.push_back(begin_unload_locked(*s));
	}
	reap_locked(lk, expired);
	erase_drained_locked();
}

int DevicePoolManager::reload_config(const RouterConfig &cfg, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	std::vector<PinReservation> live;
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (!initialized_ || shutting_down_)
			return fail(-EINVAL, "pool is not running");
		live = live_pins_locked(
			cfg); /* retained pins keep running with what they hold now */
	}
	std::set<std::string> ids;
	for (const auto &m : cfg.models) {
		if (!ids.insert(m.id).second)
			return fail(-EINVAL, "duplicate model id '" + m.id + "'");
	}
	const HardwareProfile hw = ops_.probe_hardware();
	if (int rc = validate_pins(cfg, hw, live, err))
		return rc; /* keep the old configuration */
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (!initialized_ || shutting_down_)
			return fail(-EINVAL, "pool is not running");
		apply_config_locked(cfg, hw);
		erase_drained_locked();
		cv_.notify_all(); /* waiters re-evaluate: dropped models, new limits and pins */
	}
	reap_idle_now(); /* stops models that were dropped and are idle */
	return 0;
}

void DevicePoolManager::set_runtime_log_overrides(std::optional<log::LogLevel> level,
                                                  std::optional<bool> log_prompts,
                                                  std::optional<bool> full_logging)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (level.has_value())
		runtime_log_overrides_.level = level;
	if (log_prompts.has_value())
		runtime_log_overrides_.log_prompts = log_prompts;
	if (full_logging.has_value())
		runtime_log_overrides_.full_logging = full_logging;
	if (runtime_log_overrides_.full_logging.value_or(false))
		runtime_log_overrides_.log_prompts = true;
	runtime_log_overrides_.format = log::LogFormat::Json;
	if (ops_.update_log_options)
		ops_.update_log_options(runtime_log_overrides_);
}

log::LogConfigOverrides DevicePoolManager::runtime_log_overrides() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return runtime_log_overrides_;
}

PoolStatusSnapshot DevicePoolManager::snapshot() const
{
	std::lock_guard<std::mutex> lk(mu_);
	PoolStatusSnapshot snap;
	snap.hardware = hw_;
	snap.metal_budget_bytes = fit_resolve_metal_budget_bytes(0.0f, hw_.metal_working_set_bytes);
	snap.hip_budget_bytes =
		hw_.hip_available ? fit_resolve_hip_usable_bytes(0.0f, hw_.hip_vram_total_bytes)
				  : 0u;
	used_locked(snap.metal_reserved_bytes, snap.hip_reserved_bytes, snap.loaded_count);
	pinned_locked(snap.pinned_metal_bytes, snap.pinned_hip_bytes);
	snap.max_loaded = max_loaded_;
	snap.evictions_total = evictions_total_;
	snap.cold_loads_total = cold_loads_total_;
	snap.load_failures_total = load_failures_total_;
	snap.crashes_total = crashes_total_;
	snap.cold_load_seconds_sum = cold_load_seconds_sum_;
	const int64_t now_ms = ops_.now_ms();
	for (const auto &s : slots_) {
		SlotStatus st;
		st.id = s->cfg.id;
		st.state = s->state;
		st.pinned = s->cfg.pin;
		st.draining = s->removed;
		st.active_requests = s->active;
		st.port = s->port;
		st.pid = s->pid;
		st.last_used_ms = s->last_used_ms;
		st.metal_reserved_bytes = s->metal_reserved;
		st.hip_reserved_bytes = s->hip_reserved;
		st.plan_valid = s->plan_valid;
		st.plan = s->plan;
		st.last_error = s->last_error;
		if (s->cfg.pin) {
			st.effective_idle_ttl_ms = -1;
		} else if (s->keep_alive_override_ms.has_value()) {
			st.effective_idle_ttl_ms = *s->keep_alive_override_ms;
		} else {
			const uint32_t ttl = idle_ttl_locked(*s);
			st.effective_idle_ttl_ms = ttl > 0u ? static_cast<int64_t>(ttl) * 1000 : -1;
		}
		if (s->state == SlotState::Ready && st.effective_idle_ttl_ms >= 0) {
			const int64_t elapsed = s->active > 0u ? 0 : now_ms - s->last_used_ms;
			st.idle_remaining_ms =
				std::max<int64_t>(0, st.effective_idle_ttl_ms - elapsed);
		}
		snap.slots.push_back(std::move(st));
	}
	return snap;
}

void DevicePoolManager::start_idle_reaper(uint32_t interval_ms)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (reaper_.joinable() || shutting_down_ || !initialized_)
		return;
	const uint32_t every = interval_ms > 0u ? interval_ms : 5000u;
	reaper_ = std::thread([this, every] { reaper_loop(every); });
}

void DevicePoolManager::reaper_loop(uint32_t interval_ms)
{
	std::unique_lock<std::mutex> lk(mu_);
	while (!shutting_down_) {
		reaper_cv_.wait_for(lk, std::chrono::milliseconds(interval_ms),
		                    [&] { return shutting_down_; });
		if (shutting_down_)
			break;
		lk.unlock();
		reap_idle_now();
		lk.lock();
	}
}

void DevicePoolManager::shutdown_all()
{
	std::unique_lock<std::mutex> lk(mu_);
	const bool first = !shutting_down_;
	shutting_down_ = true;
	cv_.notify_all();
	reaper_cv_.notify_all();
	std::thread reaper =
		std::move(reaper_); /* joined outside the mutex: the reaper may be waiting for it */
	lk.unlock();
	if (first && ops_.cancel_spawns)
		ops_.cancel_spawns(); /* let spawns that are still waiting for a child give up */
	if (reaper.joinable())
		reaper.join();
	lk.lock();
	cv_.wait(lk, [&] {
		for (const auto &s : slots_) {
			if (s->state == SlotState::Loading || s->state == SlotState::Unloading)
				return false;
		}
		return true;
	});
	std::vector<Victim> running;
	for (auto &s : slots_) {
		if (s->state == SlotState::Ready)
			running.push_back(begin_unload_locked(*s));
	}
	reap_locked(lk, running);
}

} /* namespace cinder::cli */
