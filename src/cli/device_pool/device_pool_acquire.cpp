/*
 * Cinder CLI: src/cli/device_pool/device_pool_acquire.cpp
 *
 * Footprint inspection, LRU eviction + child acquisition, lease release, and keep-alive overrides.
 */
#include "cli/cinder_device_pool.h"
#include "cli/device_pool/internal/device_pool_internal.h"
#include "cli/cinder_router_config.h"
#include "fit/calibration.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>
#include "core/kv_types.h"

namespace cinder::cli
{

using namespace device_pool_internal;

/*
 * Read the checkpoint header of `slot` with the mutex released; the caller made sure no other
 * thread is inspecting it. `inspecting` keeps erase_drained_locked() away from the slot meanwhile,
 * so it is still alive when the mutex is retaken.
 */
int DevicePoolManager::inspect_footprint_locked(std::unique_lock<std::mutex> &lk, Slot &slot,
                                                std::string *err)
{
	slot.inspecting = true;
	const RouterModelConfig m = slot.cfg;
	const HardwareProfile hw = hw_;
	const AutoPolicy pol = policy_;
	uint64_t pinned_metal = 0u;
	uint64_t pinned_hip = 0u;
	pinned_locked(pinned_metal, pinned_hip);
	const KvCacheType kv_k = m.kv_type_k.value_or(KvCacheType::F16);
	const KvCacheType kv_v = m.kv_type_v.value_or(KvCacheType::F16);
	const uint64_t epoch = slot.footprint_epoch;
	const std::string mmproj = m.vision_gpu == "disabled" ? std::string() : m.mmproj_path;
	lk.unlock();
	ModelFootprint fp;
	std::string ierr;
	std::string resolved_w;
	int rc = 0;
	if (ops_.inspect_model_isq && !m.weights.empty() && m.weights != "none") {
		rc = ops_.inspect_model_isq(m, hw, pol, pinned_metal, pinned_hip, fp, resolved_w,
		                            &ierr);
	} else {
		rc = ops_.inspect_model(m.model_path, kv_k, kv_v, fp, &ierr);
	}
	if (rc == 0)
		apply_router_state_format(m, fp);
	const uint64_t base_weight_bytes = fp.total_weight_bytes;
	if (rc == 0)
		rc = apply_router_mmproj_footprint(mmproj, fp, &ierr);
	if (rc == 0 && !m.loras.empty())
		rc = apply_loras_footprint(m.loras, fp, &ierr);
	bool d2_sized = false;
	bool d2_kv_paged = false;
	uint64_t d2_bytes = 0u;
	uint64_t d2_kv_bytes = 0u;
	uint32_t d2_verify_rows = 0u;
	if (rc == 0) {
		rc = inspect_router_drafter(m, kv_k, kv_v, ops_.inspect_model_isq != nullptr,
		                            d2_sized, d2_bytes, d2_kv_bytes, d2_kv_paged, &ierr,
		                            &d2_verify_rows);
	}
	lk.lock();
	slot.inspecting = false;
	if (rc == 0 && slot.footprint_epoch == epoch) {
		slot.footprint = std::move(fp);
		slot.base_model_weight_bytes = base_weight_bytes;
		slot.spec_draft_sized = d2_sized;
		slot.spec_draft_kv_paged = d2_kv_paged;
		slot.spec_draft_fixed_bytes = d2_bytes;
		slot.spec_draft_kv_bytes = d2_kv_bytes;
		slot.spec_verify_rows = d2_verify_rows;
		slot.resolved_weights = std::move(resolved_w);
		slot.inspected_pinned_metal = pinned_metal;
		slot.inspected_pinned_hip = pinned_hip;
		slot.footprint_valid = true;
	}
	cv_.notify_all(); /* requests queued behind this inspection */
	if (rc != 0 && err) {
		*err = "cannot inspect model '" + slot.cfg.id +
		       "': " + (ierr.empty() ? std::string(std::strerror(-rc)) : ierr);
	}
	return rc;
}

AcquireResult DevicePoolManager::acquire(const std::string &model_id, uint32_t wait_timeout_ms)
{
	AcquireResult res;
	auto fail = [&](AcquireError e, std::string msg) {
		res.error = e;
		res.message = std::move(msg);
		return std::move(res);
	};

	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_timeout_ms);
	bool timed_out = false;
	bool waited_on_load = false;
	uint64_t waited_gen = 0u;

	std::unique_lock<std::mutex> lk(mu_);
	for (;;) {
		if (shutting_down_)
			return fail(AcquireError::ShuttingDown, "router is shutting down");
		Slot *s = find_locked(model_id);
		if (!s || s->removed)
			return fail(AcquireError::NotFound, "unknown model '" + model_id + "'");

		if (s->state == SlotState::Ready) {
			if (!ops_.is_alive(
				    s->pid)) { /* it died while idle: reap it and start a fresh one below */
				++crashes_total_;
				reap_locked(lk, {begin_unload_locked(*s)});
				continue;
			}
			++s->active;
			s->last_used_ms = ops_.now_ms();
			res.error = AcquireError::Ok;
			res.plan = s->plan;
			res.lease = SlotLease(this, s->cfg.id, s->port, s->pid, s->token, s->gen);
			return res;
		}
		if (s->state == SlotState::Loading || s->state == SlotState::Unloading) {
			const bool loading = s->state == SlotState::Loading;
			if (loading) {
				waited_on_load = true;
				waited_gen = s->gen;
			}
			if (timed_out) {
				return fail(
					AcquireError::Busy,
					"timed out waiting for model '" + model_id + "' to " +
						(loading ? "finish loading" : "finish unloading"));
			}
			if (cv_.wait_until(lk, deadline) == std::cv_status::timeout)
				timed_out = true;
			continue;
		}

		/* ---- Unloaded: plan, make room, load ---- */
		if (waited_on_load && s->has_load_failure && s->load_failed_gen == waited_gen)
			return fail(
				AcquireError::LoadFailed,
				s->last_error); /* share the failure of the load we queued behind */
		waited_on_load = false;
		if (s->cfg.pending_pull || s->cfg.model_path.empty()) {
			return fail(AcquireError::LoadFailed,
			            "model '" + model_id +
			                    "' is not cached yet (waiting for auto-pull)");
		}
		if (s->footprint_valid && s->cfg.weights == "auto") {
			uint64_t cur_pm = 0u;
			uint64_t cur_ph = 0u;
			pinned_locked(cur_pm, cur_ph);
			if (cur_pm != s->inspected_pinned_metal ||
			    cur_ph != s->inspected_pinned_hip) {
				s->footprint_valid = false;
				s->resolved_weights.clear();
				++s->footprint_epoch;
			}
		}
		if (!s->footprint_valid) {
			if (s->inspecting) { /* another request is reading this checkpoint's header */
				if (timed_out) {
					return fail(AcquireError::Busy,
					            "timed out waiting for model '" + model_id +
					                    "' to be inspected");
				}
				if (cv_.wait_until(lk, deadline) == std::cv_status::timeout)
					timed_out = true;
				continue; /* `s` may be gone by now: look the model up again */
			}
			std::string ierr;
			if (inspect_footprint_locked(lk, *s, &ierr) != 0)
				return fail(AcquireError::LoadFailed, ierr);
			continue; /* the mutex was released while inspecting: re-evaluate everything */
		}

		const CalibrationProfile *cprof =
			has_calibration_profile_ ? &calibration_profile_ : nullptr;
		const CalibrationMatchResult *cmatch =
			has_calibration_profile_ ? &calibration_match_ : nullptr;
		const uint32_t auto_cap =
			resolve_router_extra_overrides(s->cfg).prefill_chunk_auto_cap;
		const FitPlan plan = plan_router_model_fit(
			s->footprint, hw_, make_fit_request_locked(*s), s->cfg.model_path,
			s->base_model_weight_bytes, cprof, cmatch, auto_cap);
		s->plan = plan;
		s->plan_valid = true;
		res.plan = plan;
		if (!plan.fits)
			return fail(AcquireError::ModelTooLarge, plan.reason);

		uint64_t used_metal = 0u;
		uint64_t used_hip = 0u;
		uint32_t loaded = 0u;
		used_locked(used_metal, used_hip, loaded);
		uint64_t need_metal = plan.metal_bytes > 0u ? sat_sub(used_metal + plan.metal_bytes,
		                                                      plan.metal_budget_bytes)
		                                            : 0u;
		uint64_t need_hip = plan.hip_bytes > 0u ? sat_sub(used_hip + plan.hip_bytes,
		                                                  plan.hip_budget_bytes)
		                                        : 0u;
		uint32_t need_slots =
			max_loaded_ > 0u ? static_cast<uint32_t>(sat_sub(loaded + 1u, max_loaded_))
					 : 0u;

		/* Victims: idle, unpinned, Ready models, least recently used first. Device deficits are
		 * served first (only models holding bytes on a short device qualify), then slot deficits. */
		std::vector<Slot *> candidates;
		for (auto &c : slots_) {
			if (c.get() != s && c->state == SlotState::Ready && c->active == 0u &&
			    !c->cfg.pin) {
				candidates.push_back(c.get());
			}
		}
		std::stable_sort(candidates.begin(), candidates.end(),
		                 [](const Slot *a, const Slot *b) {
					 return a->last_used_ms < b->last_used_ms;
				 });
		std::vector<Slot *> victims;
		uint64_t rem_metal = need_metal;
		uint64_t rem_hip = need_hip;
		uint32_t rem_slots = need_slots;
		auto take = [&](Slot *c) {
			victims.push_back(c);
			rem_metal = sat_sub(rem_metal, c->metal_reserved);
			rem_hip = sat_sub(rem_hip, c->hip_reserved);
			rem_slots = rem_slots > 0u ? rem_slots - 1u : 0u;
		};
		for (Slot *c : candidates) {
			if (rem_metal == 0u && rem_hip == 0u)
				break;
			if ((rem_metal > 0u && c->metal_reserved > 0u) ||
			    (rem_hip > 0u && c->hip_reserved > 0u)) {
				take(c);
			}
		}
		for (Slot *c : candidates) {
			if (rem_slots == 0u)
				break;
			if (std::find(victims.begin(), victims.end(), c) == victims.end())
				take(c);
		}

		if (rem_metal > 0u || rem_hip > 0u || rem_slots > 0u) {
			/* Not enough reclaimable memory right now. Busy children, loads and unloads in flight
			 * may free it; pinned models never will. */
			bool can_wait = false;
			for (auto &c : slots_) {
				if (c.get() == s)
					continue;
				const bool relevant = (rem_metal > 0u && c->metal_reserved > 0u) ||
				                      (rem_hip > 0u && c->hip_reserved > 0u) ||
				                      rem_slots > 0u;
				if (!relevant)
					continue;
				if (c->state == SlotState::Unloading ||
				    ((c->state == SlotState::Loading ||
				      (c->state == SlotState::Ready && c->active > 0u)) &&
				     !c->cfg.pin)) {
					can_wait = true;
				}
			}
			if (can_wait) {
				if (timed_out) {
					return fail(AcquireError::Busy,
					            "timed out after " +
					                    std::to_string(wait_timeout_ms) +
					                    " ms waiting for busy models to free "
					                    "device memory");
				}
				if (cv_.wait_until(lk, deadline) == std::cv_status::timeout)
					timed_out = true;
				continue;
			}
			uint64_t pinned_metal = 0u;
			uint64_t pinned_hip = 0u;
			pinned_locked(pinned_metal, pinned_hip);
			std::string why = "'" + model_id + "' cannot be loaded because";
			if (rem_slots > 0u) {
				why += " max_loaded (" + std::to_string(max_loaded_) +
				       ") children are resident and none can be evicted;";
			}
			if (rem_metal > 0u) {
				why += " metal is short by " + std::to_string(rem_metal) +
				       " bytes (pinned models hold " +
				       std::to_string(pinned_metal) + ");";
			}
			if (rem_hip > 0u) {
				why += " hip is short by " + std::to_string(rem_hip) +
				       " bytes (pinned models hold " + std::to_string(pinned_hip) +
				       ");";
			}
			why.pop_back();
			return fail(AcquireError::ModelTooLarge, why);
		}

		/* ---- commit: reserve for this model and mark the victims before releasing the mutex ---- */
		std::vector<Victim> victim_refs;
		for (Slot *v : victims)
			victim_refs.push_back(begin_unload_locked(*v));
		evictions_total_ += victims.size();
		s->gen = ++next_lease_gen_;
		s->state = SlotState::Loading;
		s->metal_reserved = plan.metal_bytes;
		s->hip_reserved = plan.hip_bytes;
		s->active = 1u;
		s->pid = 0;
		s->port = 0u;
		s->has_load_failure = false;
		s->last_error.clear();
		const uint64_t my_gen = s->gen;
		RouterModelConfig cfg_copy = s->cfg;
		if (!s->resolved_weights.empty())
			cfg_copy.weights = s->resolved_weights;
		res.evicted = static_cast<uint32_t>(victims.size());

		reap_locked(lk, victim_refs); /* every victim is gone before the new child starts */
		if (shutting_down_) {
			s->state = SlotState::Unloaded;
			s->metal_reserved = 0u;
			s->hip_reserved = 0u;
			s->active = 0u;
			cv_.notify_all();
			return fail(AcquireError::ShuttingDown, "router is shutting down");
		}

		const std::string token = random_hex_token(32u);
		lk.unlock();
		const int64_t t0 = ops_.now_ms();
		uint16_t port = 0u;
		pid_t pid = 0;
		std::string serr;
		int rc = ops_.spawn_and_wait_ready(cfg_copy, plan, token, port, pid, serr);
		const int64_t t1 = ops_.now_ms();
		if (rc != 0 && pid > 0) {
			ops_.stop_and_reap(pid); /* a failed spawn must not leak a child */
			pid = 0;
		}
		if (rc == 0 && (pid <= 0 || port == 0u)) {
			if (pid > 0)
				ops_.stop_and_reap(pid);
			pid = 0;
			rc = -EPROTO;
			serr = "cinder-serve reported ready without a pid and port";
		}
		lk.lock();

		if (rc != 0) {
			s->state = SlotState::Unloaded;
			s->metal_reserved = 0u;
			s->hip_reserved = 0u;
			s->active = 0u;
			s->keep_alive_override_ms.reset();
			s->has_load_failure = true;
			s->load_failed_gen = my_gen;
			s->last_error = serr.empty()
			                        ? std::string("cinder-serve failed to start: ") +
			                                  std::strerror(-rc)
			                        : serr;
			++load_failures_total_;
			cv_.notify_all();
			return fail(AcquireError::LoadFailed, s->last_error);
		}
		if (shutting_down_) { /* the router began shutting down while this child was starting */
			s->pid = pid;
			reap_locked(lk, {begin_unload_locked(*s)});
			return fail(AcquireError::ShuttingDown, "router is shutting down");
		}

		s->state = SlotState::Ready;
		s->child_gen = my_gen;
		s->observers = 0u;
		s->port = port;
		s->pid = pid;
		s->token = token;
		s->last_used_ms = ops_.now_ms();
		++cold_loads_total_;
		if (t1 > t0)
			cold_load_seconds_sum_ += static_cast<double>(t1 - t0) / 1000.0;
		cv_.notify_all();
		res.error = AcquireError::Ok;
		res.cold_load = true;
		res.lease = SlotLease(this, s->cfg.id, port, pid, token, my_gen);
		return res;
	}
}

AcquireResult DevicePoolManager::acquire_observer(const std::string &model_id)
{
	AcquireResult res;
	std::unique_lock<std::mutex> lk(mu_);
	if (shutting_down_) {
		res.error = AcquireError::ShuttingDown;
		res.message = "router is shutting down";
		return res;
	}
	Slot *s = find_locked(model_id);
	if (!s || s->removed) {
		res.error = AcquireError::NotFound;
		res.message = "unknown model '" + model_id + "'";
		return res;
	}
	if (s->state != SlotState::Ready) {
		res.error = AcquireError::NotLoaded;
		res.message = "model '" + model_id + "' is " + slot_state_name(s->state);
		return res;
	}
	++s->observers;
	res.error = AcquireError::Ok;
	res.plan = s->plan;
	res.lease = SlotLease(this, s->cfg.id, s->port, s->pid, s->token, s->child_gen,
	                      /*observer=*/true);
	return res;
}

void DevicePoolManager::release_lease(const std::string &model_id, uint64_t generation)
{
	std::unique_lock<std::mutex> lk(mu_);
	Slot *s = find_locked(model_id);
	if (!s || s->gen != generation || s->state != SlotState::Ready || s->active == 0u)
		return; /* the child this lease belonged to is already gone */
	--s->active;
	s->last_used_ms = ops_.now_ms(); /* idle time counts from the end of the last request */
	cv_.notify_all();
	if (!shutting_down_ && s->active == 0u && s->state == SlotState::Ready && !s->cfg.pin &&
	    s->keep_alive_override_ms.has_value() && *s->keep_alive_override_ms == 0) {
		reap_locked(lk, {begin_unload_locked(*s)});
		erase_drained_locked();
	}
}

void DevicePoolManager::release_observer_lease(const std::string &model_id, uint64_t child_gen)
{
	std::unique_lock<std::mutex> lk(mu_);
	Slot *s = find_locked(model_id);
	if (!s || s->child_gen != child_gen || s->observers == 0u)
		return;
	--s->observers;
	cv_.notify_all();
}

int DevicePoolManager::set_slot_keep_alive(const std::string &model_id, int64_t keep_alive_sec,
                                           uint64_t expected_generation)
{
	std::unique_lock<std::mutex> lk(mu_);
	Slot *s = find_locked(model_id);
	if (!s)
		return -ENOENT;
	if (s->cfg.pin || s->state != SlotState::Ready)
		return 0;
	if (expected_generation != 0u && s->gen != expected_generation)
		return 0;
	if (keep_alive_sec < 0) {
		s->keep_alive_override_ms = -1;
	} else if (keep_alive_sec > 0) {
		s->keep_alive_override_ms = keep_alive_sec * 1000ll;
		s->last_used_ms = ops_.now_ms();
	} else {
		s->keep_alive_override_ms = 0;
		if (s->state == SlotState::Ready && s->active == 0u) {
			reap_locked(lk, {begin_unload_locked(*s)});
			erase_drained_locked();
		}
	}
	return 0;
}

} /* namespace cinder::cli */
