/*
 * Cinder Scope: engine/scope_jobs.h
 *
 * Single-flight native C++ job manager for `/concept learn`, `/concept calibrate`,
 * and `/jlens learn` with SQLite persistence, PID crash recovery, cooperative
 * cancellation, and exact omp-metalscope LearnState / JobBrief wire schemas.
 */
#ifndef CINDER_ENGINE_SCOPE_JOBS_H
#define CINDER_ENGINE_SCOPE_JOBS_H

#include "base/json.h"
#include "scope/scope_fit.h"
#include "scope/store/scope_store.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cinder {
class DualGpuEngine;
}

namespace cinder::scope {

using ExclusiveLeaseRunner =
    std::function<int(const std::string &pause_reason,
		      std::function<int(DualGpuEngine &, std::string *)> fn,
		      std::atomic<bool> *cancel_flag,
		      std::string *err)>;

struct ConceptLearnRequest {
	std::string name;
	std::string description;
	std::string model;
	std::string corpus_path;
	std::string origin = "pi"; /* "pi" | "cli" */
};

struct ConceptCalibrateRequest {
	std::string name;
	std::string model;
	std::string origin = "pi";
};

struct LensLearnRequest {
	std::string model;
	std::string source_path; /* optional .txt or dir; empty => default corpus */
	std::string until_hhmm;  /* optional "HH:MM" 24-hour local deadline */
	uint32_t    windows       = 0u; /* 0 => derive from until_hhmm or default */
	uint32_t    window_tokens = 2048u;
	uint32_t    stride        = 1u;
	bool        fresh         = false;
	std::string origin        = "pi";
};

class ScopeJobManager {
public:
	ScopeJobManager();
	~ScopeJobManager();

	ScopeJobManager(const ScopeJobManager &)            = delete;
	ScopeJobManager &operator=(const ScopeJobManager &) = delete;

	void bind(DualGpuEngine *engine,
		  std::shared_ptr<ScopeStore> store,
		  std::string model_name,
		  ExclusiveLeaseRunner exclusive_runner,
		  InternalGenerateFn generate_runner,
		  std::function<void()> on_lens_updated = nullptr);

	/* Cancel any active job and join the worker thread before engine teardown. */
	void unbind();

	/* Wait for the currently running job (if any) to finish (used in tests and CLI --wait). */
	void wait_idle();

	/* Planning queries (GET /scope/api/concept/learn, GET /scope/api/lens/learn). */
	int plan_concept_learn(const std::string &name,
			       const std::string &model,
			       const std::string &corpus_path,
			       JsonValue &plan_out,
			       std::string *err = nullptr) const;

	int plan_lens_learn(const std::string &model,
			    const std::string &source_path,
			    const std::string &until_hhmm,
			    uint32_t windows,
			    uint32_t window_tokens,
			    JsonValue &plan_out,
			    std::string *err = nullptr) const;

	/* Job launch (returns 0 on start, -EEXIST on overlap -> 409, -EINVAL -> 400, -ENOENT -> 404). */
	int start_concept_learn(const ConceptLearnRequest &req,
				std::string &job_id_out,
				std::string *err = nullptr);

	int start_concept_calibrate(const ConceptCalibrateRequest &req,
				    std::string &job_id_out,
				    std::string *err = nullptr);

	int start_lens_learn(const LensLearnRequest &req,
			     std::string &job_id_out,
			     std::string *err = nullptr);

	/* Status, cancel, and seen (GET /scope/api/jobs, POST /scope/api/jobs/:id/{cancel,seen}). */
	JsonValue get_jobs_json() const;
	int       cancel_job(const std::string &job_id, bool &cancelled_out, std::string *err = nullptr);
	int       mark_seen(const std::string &job_id, std::string *err = nullptr);

	bool has_active_job() const;

private:
	struct StepState {
		std::string label;
		std::string status = "pending"; /* pending | running | done | failed | skipped */
		std::string summary;
		std::string detail;
		int64_t     n       = -1;
		int64_t     total   = -1;
		double      started = 0.0;
		double      ended   = 0.0;
	};

	struct ActiveJob {
		std::string            job_id;
		std::string            kind;
		std::string            name;
		std::string            model_id;
		std::string            origin;
		std::string            phase;
		double                 progress = 0.0;
		double                 started  = 0.0;
		double                 updated  = 0.0;
		double                 eta      = -1.0;
		std::string            warning;
		std::string            outcome; /* empty while running */
		std::string            error;
		bool                   seen = false;
		std::string            description;
		std::string            supplied;
		std::string            corpus_source;
		bool                   corpus_stored = false;
		std::string            source_path;
		std::string            fit_lens;
		uint32_t               fit_windows = 0u;
		float                  fit_hit10   = -1.0f;
		float                  fit_logit   = -1.0f;
		std::vector<StepState> steps;
		JsonValue              result = JsonValue(nullptr);
		std::atomic<bool>      cancel_flag{false};
	};

	JsonValue serialize_job_state_locked(const ActiveJob &j) const;
	void      persist_job_locked(const ActiveJob &j);
	void      update_step(const std::shared_ptr<ActiveJob> &job,
			      size_t idx,
			      const std::string &status,
			      const std::string &summary        = "",
			      const std::string &detail         = "",
			      int64_t n                         = -1,
			      int64_t total                     = -1,
			      double progress_override          = -1.0,
			      const std::string &phase_override = "");
	void      finish_job(const std::shared_ptr<ActiveJob> &job,
			     const std::string &outcome,
			     const std::string &err_msg,
			     JsonValue result_obj);
	void      join_finished_worker_locked(std::unique_lock<std::mutex> &lk);
	int       validate_target_model_locked(const std::string &req_model,
					       std::string &target_model_out,
					       std::string *err) const;
	void run_concept_learn_worker(std::shared_ptr<ActiveJob> job,
				      ConceptLearnRequest req,
				      DualGpuEngine *eng,
				      std::shared_ptr<ScopeStore> store,
				      ExclusiveLeaseRunner excl,
				      InternalGenerateFn gen_fn);
	void run_concept_calibrate_worker(std::shared_ptr<ActiveJob> job,
					  ConceptCalibrateRequest req,
					  DualGpuEngine *eng,
					  std::shared_ptr<ScopeStore> store,
					  InternalGenerateFn gen_fn);
	void run_lens_learn_worker(std::shared_ptr<ActiveJob> job,
				   LensLearnRequest req,
				   DualGpuEngine *eng,
				   std::shared_ptr<ScopeStore> store,
				   ExclusiveLeaseRunner excl,
				   std::function<void()> on_lens_updated);

	mutable std::mutex              mu_;
	mutable std::condition_variable idle_cv_;
	DualGpuEngine                  *engine_ = nullptr;
	std::shared_ptr<ScopeStore>     store_;
	std::string                     model_name_;
	ExclusiveLeaseRunner            exclusive_runner_;
	InternalGenerateFn              generate_runner_;
	std::function<void()>           on_lens_updated_;

	std::shared_ptr<ActiveJob>      active_;
	std::thread                     worker_;
	bool                            worker_done_    = true;
	bool                            worker_joining_ = false;
	bool                            unbinding_      = false;
};

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_JOBS_H */
