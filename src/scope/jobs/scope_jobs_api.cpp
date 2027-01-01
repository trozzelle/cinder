/*
 * Cinder Scope: scope/jobs/scope_jobs_api.cpp
 *
 * Planning, launch, status query, cancel, and mark-seen methods for ScopeJobManager.
 */
#include "scope/jobs/internal/scope_jobs_internal.h"

#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_steer.h"

#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <utility>
#include <vector>

namespace cinder::scope
{

namespace
{
namespace fs = std::filesystem;
} /* namespace */

int ScopeJobManager::plan_concept_learn(const std::string &name, const std::string &model,
                                        const std::string &corpus_path, JsonValue &plan_out,
                                        std::string *err) const
{
	if (!is_valid_steer_name(name)) {
		jobs_detail::set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::shared_ptr<ScopeStore> store;
	std::string target_model;
	{
		std::lock_guard<std::mutex> lk(mu_);
		int mrc = validate_target_model_locked(model, target_model, err);
		if (mrc != 0)
			return mrc;
		store = store_;
	}

	std::string source = "write";
	std::string texts;
	std::string saved_desc;
	std::string taken;
	JsonValue notes = JsonValue::make_array();

	if (store->has_word_vectors(target_model, name))
		taken = "a word steer with the same name already exists";

	const std::string cdir_s = store->checkpoint_dir(target_model);
	if (!corpus_path.empty()) {
		ConceptCorpus cc;
		std::string cerr;
		if (load_concept_corpus(corpus_path, cc, &cerr) != 0) {
			if (taken.empty())
				taken = cerr.empty() ? "invalid --corpus path" : cerr;
		} else {
			source = "corpus";
			texts = std::to_string(cc.pairs.size()) + " contrastive pairs from " +
			        corpus_path;
			saved_desc = cc.description;
		}
	} else if (!cdir_s.empty()) {
		const fs::path stored_corpus = fs::path(cdir_s) / "concepts" / name / "corpus.json";
		std::error_code ec;
		if (fs::is_regular_file(stored_corpus, ec)) {
			ConceptCorpus cc;
			if (load_concept_corpus(stored_corpus.string(), cc) == 0) {
				source = "own";
				texts = cc.author_note.empty() ? (std::to_string(cc.pairs.size()) +
				                                  " stored contrastive pairs")
				                               : cc.author_note;
				saved_desc = cc.description;
			}
		}
		const fs::path stored_profile =
			fs::path(cdir_s) / "concepts" / name / "profile.json";
		if (saved_desc.empty() && fs::is_regular_file(stored_profile, ec)) {
			std::ifstream ifs(stored_profile);
			std::ostringstream ss;
			ss << ifs.rdbuf();
			JsonValue pj;
			if (json_parse(ss.str(), pj) == 0 && pj.is_object()) {
				if (const JsonValue *dv = pj.find("description");
				    dv && dv->is_string())
					saved_desc = dv->as_string();
			}
		}
	}

	plan_out = JsonValue::make_object();
	plan_out["name"] = JsonValue(name);
	plan_out["source"] = JsonValue(source);
	plan_out["texts"] = texts.empty() ? JsonValue(nullptr) : JsonValue(texts);
	plan_out["description"] = JsonValue(saved_desc);
	plan_out["taken"] = taken.empty() ? JsonValue(nullptr) : JsonValue(taken);
	plan_out["notes"] = std::move(notes);
	return 0;
}

int ScopeJobManager::plan_lens_learn(const std::string &model, const std::string &source_path,
                                     const std::string &until_hhmm, uint32_t windows,
                                     uint32_t window_tokens, JsonValue &plan_out,
                                     std::string *err) const
{
	DualGpuEngine *eng = nullptr;
	std::shared_ptr<ScopeStore> store;
	std::string target_model;
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (!engine_) {
			jobs_detail::set_err(err, "engine unavailable");
			return -ENODEV;
		}
		int mrc = validate_target_model_locked(model, target_model, err);
		if (mrc != 0)
			return mrc;
		eng = engine_;
		store = store_;
	}
	if (!until_hhmm.empty()) {
		int h = 0, m = 0;
		if (!jobs_detail::parse_hhmm(until_hhmm, h, m)) {
			jobs_detail::set_err(err, "invalid 'until' time (expected HH:MM)");
			return -EINVAL;
		}
	}

	const uint32_t eff_win_toks = std::max<uint32_t>(
		8u, std::min<uint32_t>(
			    window_tokens > 0u ? window_tokens : 2048u,
			    std::min(eng->options().context_len, eng->effective_kv_seq_limit())));
	std::vector<std::vector<int32_t>> train_wins;
	std::vector<std::vector<int32_t>> heldout_wins;
	std::string kind;
	uint64_t chash = 0u;
	int rc = load_corpus_train_heldout_windows(source_path, eng->tokenizer(), eff_win_toks,
	                                           train_wins, heldout_wins, kind, chash, err);
	if (rc != 0)
		return rc;

	const ModelConfig &cfg = eng->config();
	const uint32_t n_depth =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t d_model = cfg.d_model;
	const std::string lens_name = jobs_detail::sanitize_lens_slug(target_model) + "-learned-" +
	                              jobs_detail::today_yyyymmdd();
	const std::string cdir_s = store->checkpoint_dir(target_model);

	uint32_t resume_windows = 0u;
	if (!cdir_s.empty()) {
		const fs::path ckpt_p = fs::path(cdir_s) / "lenses" / lens_name / "resume.gram.bin";
		(void)JlensGramAccumulator::peek_checkpoint_windows(ckpt_p.string(), n_depth,
		                                                    d_model, chash, resume_windows);
	}

	const double min_per_win = std::max(
		0.1, (static_cast<double>(eff_win_toks) * static_cast<double>(n_depth)) / 40000.0);
	const double overhead_min = 0.25;
	const int64_t max_train = static_cast<int64_t>(train_wins.size());
	int64_t win_est = static_cast<int64_t>(windows);
	if (win_est <= 0 && !until_hhmm.empty()) {
		const double dl = jobs_detail::deadline_epoch_for_hhmm(until_hhmm);
		const double rem =
			std::max(0.0, (dl - jobs_detail::now_epoch_f64()) / 60.0 - overhead_min);
		win_est = std::max<int64_t>(1, static_cast<int64_t>(rem / min_per_win));
	}
	if (win_est <= 0)
		win_est = std::min<int64_t>(max_train, 8);
	else
		win_est = std::min<int64_t>(win_est, max_train);
	JsonValue est = JsonValue::make_object();
	est["d_model"] = JsonValue(static_cast<int64_t>(d_model));
	est["layers"] = JsonValue(static_cast<int64_t>(n_depth));
	est["min_per_window"] = JsonValue(min_per_win);
	est["overhead_min"] = JsonValue(overhead_min);

	plan_out = JsonValue::make_object();
	plan_out["model"] = JsonValue(target_model);
	plan_out["until"] = until_hhmm.empty() ? JsonValue(nullptr) : JsonValue(until_hhmm);
	plan_out["windows"] =
		(windows > 0u) ? JsonValue(static_cast<int64_t>(windows)) : JsonValue(nullptr);
	plan_out["estimate"] = std::move(est);
	plan_out["windows_estimate"] = JsonValue(win_est);
	plan_out["source"] = source_path.empty() ? JsonValue(nullptr) : JsonValue(source_path);
	plan_out["kind"] = JsonValue(kind);
	plan_out["resume"] = JsonValue(static_cast<int64_t>(resume_windows));
	plan_out["lens"] = JsonValue(lens_name);
	return 0;
}

int ScopeJobManager::start_concept_learn(const ConceptLearnRequest &req, std::string &job_id_out,
                                         std::string *err)
{
	if (!is_valid_steer_name(req.name)) {
		jobs_detail::set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::unique_lock<std::mutex> lk(mu_);
	if (unbinding_) {
		jobs_detail::set_err(err, "scope job runner is shutting down");
		return -ENODEV;
	}
	join_finished_worker_locked(lk);
	if (unbinding_ || !engine_ || !store_ || !store_->is_open() || !exclusive_runner_ ||
	    !generate_runner_) {
		jobs_detail::set_err(err, "scope job runner is not bound");
		return -ENODEV;
	}
	if (active_ && active_->outcome.empty()) {
		jobs_detail::set_err(err,
		                     "another scope job is already running: " + active_->job_id);
		return -EEXIST;
	}
	std::string target_model;
	int mrc = validate_target_model_locked(req.model, target_model, err);
	if (mrc != 0)
		return mrc;
	if (store_->has_word_vectors(target_model, req.name)) {
		jobs_detail::set_err(err,
		                     "a word steer with the same name already exists: " + req.name);
		return -EEXIST;
	}

	const double now = jobs_detail::now_epoch_f64();
	auto job = std::make_shared<ActiveJob>();
	job->job_id = jobs_detail::make_unique_job_id(now);
	job->kind = "learn";
	job->name = req.name;
	job->model_id = target_model;
	job->origin = req.origin.empty() ? "pi" : req.origin;
	job->phase = "corpus";
	job->updated = now;
	job->description = req.description;
	job->supplied = req.corpus_path;
	job->steps = {
		{"corpus", "pending", "", "", -1, -1, 0.0, 0.0},
		{"harvest", "pending", "", "", -1, -1, 0.0, 0.0},
		{"reader sweep", "pending", "", "", -1, -1, 0.0, 0.0},
		{"edge probe", "pending", "", "", -1, -1, 0.0, 0.0},
		{"calibrate", "pending", "", "", -1, -1, 0.0, 0.0},
	};
	persist_job_locked(*job);

	active_ = job;
	worker_done_ = false;
	job_id_out = job->job_id;
	worker_ = std::thread(&ScopeJobManager::run_concept_learn_worker, this, job, req, engine_,
	                      store_, exclusive_runner_, generate_runner_);
	return 0;
}

int ScopeJobManager::start_concept_calibrate(const ConceptCalibrateRequest &req,
                                             std::string &job_id_out, std::string *err)
{
	if (!is_valid_steer_name(req.name)) {
		jobs_detail::set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::unique_lock<std::mutex> lk(mu_);
	if (unbinding_) {
		jobs_detail::set_err(err, "scope job runner is shutting down");
		return -ENODEV;
	}
	join_finished_worker_locked(lk);
	if (unbinding_ || !engine_ || !store_ || !store_->is_open() || !generate_runner_) {
		jobs_detail::set_err(err, "scope job runner is not bound");
		return -ENODEV;
	}
	if (active_ && active_->outcome.empty()) {
		jobs_detail::set_err(err,
		                     "another scope job is already running: " + active_->job_id);
		return -EEXIST;
	}
	std::string target_model;
	int mrc = validate_target_model_locked(req.model, target_model, err);
	if (mrc != 0)
		return mrc;
	std::map<std::string, ScopeTensor> probe_vecs;
	bool is_word = false;
	if (store_->load_steer_vectors(target_model, req.name, probe_vecs, is_word) != 0 ||
	    is_word) {
		jobs_detail::set_err(err, "concept vectors not found: " + req.name);
		return -ENOENT;
	}

	const double now = jobs_detail::now_epoch_f64();
	auto job = std::make_shared<ActiveJob>();
	job->job_id = jobs_detail::make_unique_job_id(now);
	job->kind = "calibrate";
	job->name = req.name;
	job->model_id = target_model;
	job->origin = req.origin.empty() ? "pi" : req.origin;
	job->phase = "calibrate";
	job->started = now;
	job->updated = now;
	job->steps = {
		{"calibrate", "pending", "", "", -1, -1, 0.0, 0.0},
	};
	persist_job_locked(*job);

	active_ = job;
	worker_done_ = false;
	job_id_out = job->job_id;
	worker_ = std::thread(&ScopeJobManager::run_concept_calibrate_worker, this, job, req,
	                      engine_, store_, generate_runner_);
	return 0;
}

int ScopeJobManager::start_lens_learn(const LensLearnRequest &req, std::string &job_id_out,
                                      std::string *err)
{
	if (!req.until_hhmm.empty()) {
		int h = 0, m = 0;
		if (!jobs_detail::parse_hhmm(req.until_hhmm, h, m)) {
			jobs_detail::set_err(err, "invalid 'until' time (expected HH:MM)");
			return -EINVAL;
		}
	}
	if (req.windows == 0u && req.until_hhmm.empty()) {
		jobs_detail::set_err(err, "either 'windows' (> 0) or 'until' (HH:MM) is required");
		return -EINVAL;
	}

	std::unique_lock<std::mutex> lk(mu_);
	if (unbinding_) {
		jobs_detail::set_err(err, "scope job runner is shutting down");
		return -ENODEV;
	}
	join_finished_worker_locked(lk);
	if (unbinding_ || !engine_ || !store_ || !store_->is_open() || !exclusive_runner_) {
		jobs_detail::set_err(err, "scope job runner is not bound");
		return -ENODEV;
	}
	if (active_ && active_->outcome.empty()) {
		jobs_detail::set_err(err,
		                     "another scope job is already running: " + active_->job_id);
		return -EEXIST;
	}
	std::string target_model;
	int mrc = validate_target_model_locked(req.model, target_model, err);
	if (mrc != 0)
		return mrc;

	const double now = jobs_detail::now_epoch_f64();
	auto job = std::make_shared<ActiveJob>();
	job->job_id = jobs_detail::make_unique_job_id(now);
	job->kind = "lens-learn";
	job->name = target_model;
	job->model_id = target_model;
	job->origin = req.origin.empty() ? "pi" : req.origin;
	job->phase = "corpus";
	job->started = now;
	job->updated = now;
	job->source_path = req.source_path;
	job->steps = {
		{"corpus", "pending", "", "", -1, -1, 0.0, 0.0},
		{"fit windows", "pending", "", "", -1, -1, 0.0, 0.0},
		{"held-out eval", "pending", "", "", -1, -1, 0.0, 0.0},
	};
	persist_job_locked(*job);

	active_ = job;
	worker_done_ = false;
	job_id_out = job->job_id;
	worker_ = std::thread(&ScopeJobManager::run_lens_learn_worker, this, job, req, engine_,
	                      store_, exclusive_runner_, on_lens_updated_);
	return 0;
}

JsonValue ScopeJobManager::get_jobs_json() const
{
	std::lock_guard<std::mutex> lk(mu_);
	JsonValue root = JsonValue::make_object();
	JsonValue arr = JsonValue::make_array();
	JsonValue latest(nullptr);

	if (store_ && store_->is_open()) {
		const auto recs = store_->list_recent_jobs(10u);
		for (const auto &r : recs)
			arr.push_back(jobs_detail::make_job_brief(r));
		if (!recs.empty()) {
			JsonValue lj;
			if (json_parse(recs.back().state_json, lj) == 0 && lj.is_object())
				latest = std::move(lj);
		}
	}
	if (active_ && active_->outcome.empty())
		latest = serialize_job_state_locked(*active_);

	root["latest"] = std::move(latest);
	root["jobs"] = std::move(arr);
	return root;
}

int ScopeJobManager::cancel_job(const std::string &job_id, bool &cancelled_out, std::string *err)
{
	cancelled_out = false;
	std::lock_guard<std::mutex> lk(mu_);
	if (!active_ || (!job_id.empty() && active_->job_id != job_id)) {
		if (!job_id.empty() && store_ && store_->is_open()) {
			ScopeJobRecord rec;
			if (store_->get_job(job_id, rec) != 0) {
				jobs_detail::set_err(err, "job not found: " + job_id);
				return -ENOENT;
			}
			return 0; /* already finished */
		}
		return 0;
	}
	if (active_->outcome.empty()) {
		active_->cancel_flag.store(true, std::memory_order_relaxed);
		cancelled_out = true;
	}
	return 0;
}

int ScopeJobManager::mark_seen(const std::string &job_id, std::string *err)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (active_ && active_->job_id == job_id)
		active_->seen = true;
	if (!store_ || !store_->is_open()) {
		jobs_detail::set_err(err, "scope store unavailable");
		return -ENODEV;
	}
	return store_->mark_job_seen(job_id, err);
}

} /* namespace cinder::scope */
