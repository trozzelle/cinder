/*
 * Cinder CLI: src/cli/device_pool/device_pool_manager.cpp
 *
 * SlotLease, DevicePoolManager initialization, pin validation, and locked bookkeeping helpers.
 */
#include "cli/cinder_device_pool.h"
#include "cli/device_pool/internal/device_pool_internal.h"
#include "base/log.h"
#include "cli/cinder_router_config.h"
#include "fit/calibration.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>
#include "core/kv_types.h"

namespace cinder::cli
{

using namespace device_pool_internal;

const char *slot_state_name(SlotState s)
{
	switch (s) {
	case SlotState::Unloaded:
		return "unloaded";
	case SlotState::Loading:
		return "loading";
	case SlotState::Ready:
		return "ready";
	case SlotState::Unloading:
		return "unloading";
	}
	return "unloaded";
}

const char *acquire_error_name(AcquireError e)
{
	switch (e) {
	case AcquireError::Ok:
		return "ok";
	case AcquireError::NotFound:
		return "model_not_found";
	case AcquireError::ModelTooLarge:
		return "model_too_large";
	case AcquireError::Busy:
		return "models_busy";
	case AcquireError::LoadFailed:
		return "model_server_failed";
	case AcquireError::ShuttingDown:
		return "shutting_down";
	case AcquireError::NotLoaded:
		return "model_not_loaded";
	}
	return "model_server_failed";
}

/* ---- SlotLease ------------------------------------------------------------------------------ */

SlotLease::SlotLease(DevicePoolManager *pool, std::string model_id, uint16_t port, pid_t pid,
                     std::string token, uint64_t generation, bool observer)
    : pool_(pool), model_id_(std::move(model_id)), port_(port), pid_(pid),
      child_token_(std::move(token)), generation_(generation), observer_(observer)
{
}

SlotLease::SlotLease(SlotLease &&other) noexcept
    : pool_(other.pool_), model_id_(std::move(other.model_id_)), port_(other.port_),
      pid_(other.pid_), child_token_(std::move(other.child_token_)), generation_(other.generation_),
      observer_(other.observer_)
{
	other.pool_ = nullptr;
	other.observer_ = false;
}

SlotLease &SlotLease::operator=(SlotLease &&other) noexcept
{
	if (this != &other) {
		release();
		pool_ = other.pool_;
		model_id_ = std::move(other.model_id_);
		port_ = other.port_;
		pid_ = other.pid_;
		child_token_ = std::move(other.child_token_);
		generation_ = other.generation_;
		observer_ = other.observer_;
		other.pool_ = nullptr;
		other.observer_ = false;
	}
	return *this;
}

void SlotLease::release()
{
	if (!pool_)
		return;
	DevicePoolManager *pool = pool_;
	const bool obs = observer_;
	pool_ = nullptr;
	observer_ = false;
	if (obs)
		pool->release_observer_lease(model_id_, generation_);
	else
		pool->release_lease(model_id_, generation_);
}

/* ---- DevicePoolManager ----------------------------------------------------------------------- */

DevicePoolManager::DevicePoolManager(ChildProcessOps ops) : ops_(std::move(ops))
{
	if (!ops_.now_ms)
		ops_.now_ms = steady_now_ms;
	if (!ops_.is_alive)
		ops_.is_alive = [](pid_t) { return true; };
}

DevicePoolManager::~DevicePoolManager()
{
	shutdown_all();
}

DevicePoolManager::Slot *DevicePoolManager::find_locked(const std::string &id) const
{
	auto it = by_id_.find(id);
	return it == by_id_.end() ? nullptr : it->second;
}

void DevicePoolManager::used_locked(uint64_t &metal, uint64_t &hip, uint32_t &loaded) const
{
	metal = 0u;
	hip = 0u;
	loaded = 0u;
	for (const auto &s : slots_) {
		if (s->state == SlotState::Unloaded)
			continue;
		metal += s->metal_reserved;
		hip += s->hip_reserved;
		++loaded;
	}
}

void DevicePoolManager::pinned_locked(uint64_t &metal, uint64_t &hip) const
{
	metal = 0u;
	hip = 0u;
	for (const auto &s : slots_) {
		if (s->cfg.pin &&
		    (s->state == SlotState::Loading || s->state == SlotState::Ready)) {
			metal += s->metal_reserved;
			hip += s->hip_reserved;
		}
	}
}

FitRequest DevicePoolManager::make_fit_request_locked(const Slot &slot) const
{
	uint64_t pinned_metal = 0u;
	uint64_t pinned_hip = 0u;
	pinned_locked(pinned_metal, pinned_hip);
	return make_fit_request(slot.cfg, slot.footprint, policy_, pinned_metal, pinned_hip,
	                        slot.spec_draft_sized, slot.spec_draft_fixed_bytes,
	                        slot.spec_draft_kv_bytes, calibrated_hip_split_ratio_,
	                        calibrated_fit_hint_, auto_disagg_, slot.spec_verify_rows,
	                        slot.spec_draft_kv_paged);
}

uint32_t DevicePoolManager::idle_ttl_locked(const Slot &slot) const
{
	return slot.cfg.idle_ttl_sec.value_or(default_idle_ttl_sec_);
}

/* Ready -> Unloading. The child's memory stays reserved until reap_locked() finishes the stop. */
DevicePoolManager::Victim DevicePoolManager::begin_unload_locked(Slot &slot)
{
	Victim v;
	v.slot = &slot;
	v.pid = slot.pid;
	slot.state = SlotState::Unloading;
	slot.gen = ++next_lease_gen_; /* outstanding leases belong to the dying child */
	slot.active = 0u;
	slot.keep_alive_override_ms.reset();
	return v;
}

/* Stops every victim without holding the mutex, then marks them Unloaded and wakes waiters. */
void DevicePoolManager::reap_locked(std::unique_lock<std::mutex> &lk,
                                    const std::vector<Victim> &victims)
{
	if (victims.empty())
		return;
	auto any_observers = [&]() {
		for (const Victim &v : victims) {
			if (v.slot && v.slot->observers > 0u)
				return true;
		}
		return false;
	};
	if (any_observers()) {
		const auto deadline =
			std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
		cv_.wait_until(lk, deadline, [&]() { return !any_observers(); });
	}
	lk.unlock();
	for (const Victim &v : victims) {
		if (v.pid > 0)
			ops_.stop_and_reap(v.pid);
	}
	lk.lock();
	for (const Victim &v : victims) {
		Slot &s = *v.slot;
		s.state = SlotState::Unloaded;
		s.metal_reserved = 0u;
		s.hip_reserved = 0u;
		s.pid = 0;
		s.port = 0u;
		s.token.clear();
		s.active = 0u;
		s.observers = 0u;
		s.child_gen = 0u;
	}
	cv_.notify_all();
}

void DevicePoolManager::erase_drained_locked()
{
	for (auto it = slots_.begin(); it != slots_.end();) {
		Slot &s = **it;
		if (s.removed && s.state == SlotState::Unloaded && !s.inspecting) {
			by_id_.erase(s.cfg.id);
			it = slots_.erase(it);
		} else {
			++it;
		}
	}
}

void DevicePoolManager::apply_config_locked(const RouterConfig &cfg, const HardwareProfile &hw)
{
	hw_ = hw;
	policy_ = cfg.auto_policy;
	auto_disagg_ = cfg.auto_disagg;
	max_loaded_ = cfg.max_loaded;
	default_idle_ttl_sec_ = cfg.idle_ttl_sec;
	const RouterCalibratedFitHints cal_hints = resolve_router_calibrated_hints(cfg, hw);
	calibrated_hip_split_ratio_ = cal_hints.hip_split_ratio;
	calibrated_fit_hint_ = cal_hints.fit_hint;
	has_calibration_profile_ = cal_hints.has_profile;
	calibration_profile_ = cal_hints.profile;
	calibration_match_ = cal_hints.match;
	if (ops_.update_calibration_options)
		ops_.update_calibration_options(cfg.calibration_path, cfg.no_calibration);
	if (cfg.log.level.has_value())
		runtime_log_overrides_.level = cfg.log.level;
	if (cfg.log.log_prompts.has_value())
		runtime_log_overrides_.log_prompts = cfg.log.log_prompts;
	if (cfg.log.full_logging.has_value())
		runtime_log_overrides_.full_logging = cfg.log.full_logging;
	runtime_log_overrides_.format = log::LogFormat::Json;
	if (ops_.update_log_options)
		ops_.update_log_options(runtime_log_overrides_);

	std::vector<std::unique_ptr<Slot>> next;
	next.reserve(cfg.models.size() + slots_.size());
	for (const RouterModelConfig &m : cfg.models) {
		std::unique_ptr<Slot> slot;
		auto it = by_id_.find(m.id);
		if (it != by_id_.end()) {
			auto pos = std::find_if(slots_.begin(), slots_.end(),
			                        [&](const std::unique_ptr<Slot> &p) {
							return p.get() == it->second;
						});
			slot = std::move(*pos);
			const RouterModelConfig &old = slot->cfg;
			if (old.model_path != m.model_path || old.kv_type_k != m.kv_type_k ||
			    old.kv_type_v != m.kv_type_v || old.weights != m.weights ||
			    old.loras != m.loras || old.mmproj_path != m.mmproj_path ||
			    old.vision_gpu != m.vision_gpu ||
			    old.dflash2_model_path != m.dflash2_model_path ||
			    old.eagle3_model_path != m.eagle3_model_path ||
			    old.draft_model_path != m.draft_model_path ||
			    old.mtp_model_path != m.mtp_model_path ||
			    old.first_gpu != m.first_gpu || old.second_gpu != m.second_gpu ||
			    old.matmul_path != m.matmul_path || old.draft_mode != m.draft_mode ||
			    old.draft_tokens != m.draft_tokens ||
			    old.context_len != m.context_len || old.extra_args != m.extra_args ||
			    m.weights == "auto") {
				slot->footprint_valid = false;
				slot->spec_draft_sized = false;
				slot->spec_draft_kv_paged = false;
				slot->spec_draft_fixed_bytes = 0u;
				slot->spec_draft_kv_bytes = 0u;
				slot->spec_verify_rows = 0u;
				slot->resolved_weights.clear();
				slot->inspected_pinned_metal = 0u;
				slot->inspected_pinned_hip = 0u;
				++slot->footprint_epoch;
			}
			slot->cfg = m;
			slot->removed = false;
		} else {
			slot = std::make_unique<Slot>();
			slot->cfg = m;
		}
		next.push_back(std::move(slot));
	}
	for (auto &leftover : slots_) { /* dropped from the config: drain, then erase */
		if (leftover) {
			leftover->removed = true;
			next.push_back(std::move(leftover));
		}
	}
	slots_ = std::move(next);
	by_id_.clear();
	for (auto &s : slots_)
		by_id_[s->cfg.id] = s.get();
}

/* Pinned models of `cfg` that are resident right now: they keep their live reservations. */
std::vector<DevicePoolManager::PinReservation>
DevicePoolManager::live_pins_locked(const RouterConfig &cfg) const
{
	std::vector<PinReservation> live;
	for (const RouterModelConfig &m : cfg.models) {
		const Slot *s = m.pin ? find_locked(m.id) : nullptr;
		if (s && (s->state == SlotState::Loading || s->state == SlotState::Ready))
			live.push_back({m.id, s->metal_reserved, s->hip_reserved});
	}
	return live;
}

/*
 * Plan the pinned models one after another against the hardware (explicit placements first) and
 * explain exactly which device overflows when they cannot all be resident. Pins in `live` are
 * resident already: they hold their live reservations, whatever a fresh plan would pick, and the
 * other pins are planned around them.
 */
int DevicePoolManager::validate_pins(const RouterConfig &cfg, const HardwareProfile &hw,
                                     const std::vector<PinReservation> &live,
                                     std::string *err) const
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	const auto pinned = pinned_in_plan_order(cfg);
	if (pinned.empty())
		return 0;
	if (cfg.max_loaded > 0u && pinned.size() > cfg.max_loaded) {
		std::string names;
		for (const auto *m : pinned)
			names += (names.empty() ? "" : ", ") + m->id;
		return fail(-ENOMEM, std::to_string(pinned.size()) +
		                             " pinned models exceed max_loaded (" +
		                             std::to_string(cfg.max_loaded) + "): " + names);
	}

	std::vector<PinReservation> placed = live;
	uint64_t locked_metal = 0u;
	uint64_t locked_hip = 0u;
	for (const PinReservation &p : live) {
		locked_metal += p.metal;
		locked_hip += p.hip;
	}
	const RouterCalibratedFitHints cal_hints = resolve_router_calibrated_hints(cfg, hw);
	const float cal_split = cal_hints.hip_split_ratio;
	for (const RouterModelConfig *m : pinned) {
		if (std::any_of(live.begin(), live.end(),
		                [&](const PinReservation &p) { return p.id == m->id; })) {
			continue;
		}
		if (m->pending_pull || m->model_path.empty()) {
			return fail(-ENOENT, "pinned model '" + m->id +
			                             "' is not cached yet (waiting for auto-pull)");
		}
		ModelFootprint fp;
		std::string ierr;
		std::string resolved_w;
		int irc = 0;
		if (ops_.inspect_model_isq && !m->weights.empty() && m->weights != "none") {
			irc = ops_.inspect_model_isq(*m, hw, cfg.auto_policy, locked_metal,
			                             locked_hip, fp, resolved_w, &ierr);
		} else {
			irc = ops_.inspect_model(
				m->model_path, m->kv_type_k.value_or(KvCacheType::F16),
				m->kv_type_v.value_or(KvCacheType::F16), fp, &ierr);
		}
		if (irc != 0)
			return fail(irc, "cannot inspect pinned model '" + m->id + "': " + ierr);
		apply_router_state_format(*m, fp);
		const uint64_t base_weight_bytes = fp.total_weight_bytes;
		if (m->vision_gpu != "disabled") {
			const int mrc = apply_router_mmproj_footprint(m->mmproj_path, fp, &ierr);
			if (mrc != 0) {
				return fail(mrc, "cannot inspect mmproj of pinned model '" + m->id +
				                         "': " + ierr);
			}
		}
		if (!m->loras.empty()) {
			const int lrc = apply_loras_footprint(m->loras, fp, &ierr);
			if (lrc != 0) {
				return fail(lrc, "cannot inspect loras of pinned model '" + m->id +
				                         "': " + ierr);
			}
		}
		bool d2_sized = false;
		bool d2_kv_paged = false;
		uint64_t d2_bytes = 0u;
		uint64_t d2_kv_bytes = 0u;
		uint32_t d2_verify_rows = 0u;
		const int drc = inspect_router_drafter(
			*m, m->kv_type_k.value_or(KvCacheType::F16),
			m->kv_type_v.value_or(KvCacheType::F16), ops_.inspect_model_isq != nullptr,
			d2_sized, d2_bytes, d2_kv_bytes, d2_kv_paged, &ierr, &d2_verify_rows);
		if (drc != 0) {
			return fail(drc, "cannot inspect drafter of pinned model '" + m->id +
			                         "': " + ierr);
		}

		const uint32_t auto_cap = resolve_router_extra_overrides(*m).prefill_chunk_auto_cap;
		const FitRequest req = make_fit_request(
			*m, fp, cfg.auto_policy, locked_metal, locked_hip, d2_sized, d2_bytes,
			d2_kv_bytes, cal_split, cal_hints.fit_hint, cfg.auto_disagg, d2_verify_rows,
			d2_kv_paged);
		const CalibrationProfile *cprof =
			cal_hints.has_profile ? &cal_hints.profile : nullptr;
		const CalibrationMatchResult *cmatch =
			cal_hints.has_profile ? &cal_hints.match : nullptr;
		const FitPlan plan = plan_router_model_fit(
			fp, hw, req, m->model_path, base_weight_bytes, cprof, cmatch, auto_cap);
		if (plan.fits) {
			locked_metal += plan.metal_bytes;
			locked_hip += plan.hip_bytes;
			placed.push_back({m->id, plan.metal_bytes, plan.hip_bytes});
			continue;
		}

		/* Would it fit alone? That separates "too big for this machine" from "pins collide". */
		const FitPlan alone = plan_router_model_fit(
			fp, hw,
			make_fit_request(*m, fp, cfg.auto_policy, 0u, 0u, d2_sized, d2_bytes,
		                         d2_kv_bytes, cal_split, cal_hints.fit_hint,
		                         cfg.auto_disagg, d2_verify_rows, d2_kv_paged),
			m->model_path, base_weight_bytes, cprof, cmatch, auto_cap);
		if (!alone.fits) {
			return fail(-ENOMEM,
			            "pinned model '" + m->id +
			                    "' cannot be placed on this hardware: " + alone.reason);
		}
		std::vector<std::string> overflow;
		if (alone.metal_bytes > 0u &&
		    locked_metal + alone.metal_bytes > alone.metal_budget_bytes) {
			overflow.push_back(
				"metal: pinned_bytes=" +
				std::to_string(locked_metal + alone.metal_bytes) +
				" > budget_bytes=" + std::to_string(alone.metal_budget_bytes));
		}
		if (alone.hip_bytes > 0u && locked_hip + alone.hip_bytes > alone.hip_budget_bytes) {
			overflow.push_back(
				"hip: pinned_bytes=" +
				std::to_string(locked_hip + alone.hip_bytes) +
				" > budget_bytes=" + std::to_string(alone.hip_budget_bytes));
		}
		placed.push_back({m->id, alone.metal_bytes, alone.hip_bytes});
		std::string msg = "pinned models do not fit: ";
		if (overflow.empty()) {
			msg += plan.reason;
		} else {
			for (size_t i = 0u; i < overflow.size(); ++i)
				msg += (i ? "; " : "") + overflow[i];
		}
		msg += " (pinned models: ";
		for (size_t i = 0u; i < placed.size(); ++i) {
			msg += (i ? ", " : "") + placed[i].id + "=" +
			       std::to_string(placed[i].metal + placed[i].hip) + " (" +
			       device_names(placed[i].metal > 0u, placed[i].hip > 0u) + ")";
		}
		msg += ")";
		return fail(-ENOMEM, msg);
	}
	return 0;
}

int DevicePoolManager::init(const RouterConfig &cfg, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	if (!ops_.spawn_and_wait_ready || !ops_.stop_and_reap || !ops_.probe_hardware ||
	    !ops_.inspect_model) {
		return fail(-EINVAL,
		            "incomplete ChildProcessOps (spawn_and_wait_ready, stop_and_reap, "
		            "probe_hardware and inspect_model are required)");
	}
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (shutting_down_)
			return fail(-EINVAL, "pool is shut down");
		if (initialized_)
			return fail(-EALREADY, "pool is already initialized");
	}
	std::set<std::string> ids;
	for (const auto &m : cfg.models) {
		if (!ids.insert(m.id).second)
			return fail(-EINVAL, "duplicate model id '" + m.id + "'");
	}

	const HardwareProfile hw = ops_.probe_hardware();
	if (int rc = validate_pins(cfg, hw, {}, err))
		return rc; /* nothing has been started */
	{
		std::lock_guard<std::mutex> lk(mu_);
		apply_config_locked(cfg, hw);
		initialized_ = true;
	}

	const uint64_t wait_ms = std::min<uint64_t>(
		static_cast<uint64_t>(cfg.load_wait_timeout_sec) * 1000u, UINT32_MAX);
	for (const RouterModelConfig *m : pinned_in_plan_order(cfg)) {
		AcquireResult r = acquire(m->id, static_cast<uint32_t>(wait_ms));
		if (r.ok())
			continue; /* the lease is dropped at once: pinned models stay resident without clients */
		const int rc = r.error == AcquireError::ModelTooLarge ? -ENOMEM : -EIO;
		std::unique_lock<std::mutex> lk(mu_);
		std::vector<Victim> running;
		for (auto &s : slots_) {
			if (s->state == SlotState::Ready)
				running.push_back(begin_unload_locked(*s));
		}
		reap_locked(lk, running);
		slots_.clear();
		by_id_.clear();
		initialized_ = false;
		return fail(rc, "pinned model '" + m->id + "' failed to start: " + r.message);
	}
	return 0;
}

} /* namespace cinder::cli */
