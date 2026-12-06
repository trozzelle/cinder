/*
 * Cinder Scope: engine/scope_jobs.cpp
 *
 * Native single-flight offline job manager for `/concept learn`,
 * `/concept calibrate`, and `/jlens learn`.
 */
#include "scope_jobs.h"

#include "scheduler.h"
#include "scope_steer.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace cinder::scope {

namespace {

namespace fs = std::filesystem;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

double now_epoch_f64()
{
	const auto now = std::chrono::system_clock::now().time_since_epoch();
	return std::chrono::duration<double>(now).count();
}

std::string make_unique_job_id(double now)
{
	static std::atomic<uint64_t> g_job_seq{1u};
	const uint64_t               seq = g_job_seq.fetch_add(1u, std::memory_order_relaxed);
	return "job-" + std::to_string(static_cast<int64_t>(now)) + "-" +
	       std::to_string(static_cast<int64_t>(::getpid())) + "-" + std::to_string(seq);
}

std::string today_yyyymmdd()
{
	const std::time_t t = std::time(nullptr);
	struct std::tm    lt {};
	localtime_r(&t, &lt);
	char buf[16];
	std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
		      lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday);
	return std::string(buf);
}

bool parse_hhmm(const std::string &hhmm, int &hour_out, int &min_out)
{
	if (hhmm.size() < 4u || hhmm.size() > 5u)
		return false;
	const size_t colon = hhmm.find(':');
	if (colon == std::string::npos || colon == 0u || colon + 1u >= hhmm.size())
		return false;
	int h = 0, m = 0;
	for (size_t i = 0u; i < colon; ++i) {
		if (hhmm[i] < '0' || hhmm[i] > '9')
			return false;
		h = h * 10 + (hhmm[i] - '0');
	}
	for (size_t i = colon + 1u; i < hhmm.size(); ++i) {
		if (hhmm[i] < '0' || hhmm[i] > '9')
			return false;
		m = m * 10 + (hhmm[i] - '0');
	}
	if (h < 0 || h > 23 || m < 0 || m > 59)
		return false;
	hour_out = h;
	min_out  = m;
	return true;
}

/* Compute next epoch deadline matching local HH:MM (today if future, else tomorrow). */
double deadline_epoch_for_hhmm(const std::string &hhmm)
{
	int h = 0, m = 0;
	if (!parse_hhmm(hhmm, h, m))
		return -1.0;
	const std::time_t now_t = std::time(nullptr);
	struct std::tm    lt {};
	localtime_r(&now_t, &lt);
	lt.tm_hour = h;
	lt.tm_min  = m;
	lt.tm_sec  = 0;
	std::time_t target = std::mktime(&lt);
	if (target <= now_t)
		target += 24 * 3600;
	return static_cast<double>(target);
}

std::string sanitize_lens_slug(const std::string &model_name)
{
	std::string out;
	out.reserve(model_name.size());
	for (char c : model_name) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
				(c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
		out.push_back(ok ? c : '-');
	}
	if (out.empty())
		out = "model";
	return out;
}

JsonValue make_job_brief(const ScopeJobRecord &rec)
{
	JsonValue b   = JsonValue::make_object();
	b["job"]      = JsonValue(rec.job_id);
	b["kind"]     = JsonValue(rec.kind);
	b["name"]     = JsonValue(rec.name);
	b["started"]  = JsonValue(static_cast<double>(rec.started_at));
	b["outcome"]  = rec.outcome.empty() ? JsonValue(nullptr) : JsonValue(rec.outcome);

	JsonValue st;
	if (json_parse(rec.state_json, st) == 0 && st.is_object()) {
		if (const JsonValue *ph = st.find("phase"); ph && ph->is_string())
			b["phase"] = *ph;
		if (const JsonValue *res = st.find("result"); res && res->is_object()) {
			if (const JsonValue *sv = res->find("steerable"); sv && sv->is_bool())
				b["steerable"] = *sv;
			if (const JsonValue *cv = res->find("calibration"); cv && cv->is_object()) {
				JsonValue cal = JsonValue::make_object();
				for (const char *k : {"default_dose", "good", "turns"}) {
					if (const JsonValue *v = cv->find(k))
						cal[k] = *v;
				}
				b["calibration"] = std::move(cal);
			}
			if (rec.kind == "lens-learn") {
				JsonValue fit = JsonValue::make_object();
				if (const JsonValue *lv = res->find("lens"))
					fit["lens"] = *lv;
				if (const JsonValue *wv = res->find("windows"))
					fit["windows"] = *wv;
				if (const JsonValue *ho = res->find("heldout"); ho && ho->is_object()) {
					if (const JsonValue *h10 = ho->find("hit10"))
						fit["hit10"] = *h10;
					if (const JsonValue *lh10 = ho->find("logit_hit10"))
						fit["logit_hit10"] = *lh10;
				}
				b["fit"] = std::move(fit);
			}
		} else if (rec.kind == "lens-learn") {
			if (const JsonValue *fv = st.find("fit"); fv && fv->is_object())
				b["fit"] = *fv;
		}
	}
	return b;
}

} /* namespace */

ScopeJobManager::ScopeJobManager() = default;

ScopeJobManager::~ScopeJobManager()
{
	unbind();
}

void ScopeJobManager::bind(DualGpuEngine *engine,
			   std::shared_ptr<ScopeStore> store,
			   std::string model_name,
			   ExclusiveLeaseRunner exclusive_runner,
			   InternalGenerateFn generate_runner,
			   std::function<void()> on_lens_updated)
{
	unbind();
	if (store && store->is_open())
		(void)store->recover_stale_jobs(static_cast<int64_t>(::getpid()));

	std::lock_guard<std::mutex> lk(mu_);
	engine_           = engine;
	store_            = std::move(store);
	model_name_       = std::move(model_name);
	exclusive_runner_ = std::move(exclusive_runner);
	generate_runner_  = std::move(generate_runner);
	on_lens_updated_  = std::move(on_lens_updated);
}

void ScopeJobManager::unbind()
{
	std::thread to_join;
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (active_)
			active_->cancel_flag.store(true, std::memory_order_relaxed);
		if (worker_.joinable())
			to_join = std::move(worker_);
	}
	if (to_join.joinable())
		to_join.join();
	std::lock_guard<std::mutex> lk(mu_);
	active_.reset();
	worker_done_      = true;
	engine_           = nullptr;
	store_.reset();
	model_name_.clear();
	exclusive_runner_ = nullptr;
	generate_runner_  = nullptr;
	on_lens_updated_  = nullptr;
}

void ScopeJobManager::wait_idle()
{
	std::thread to_join;
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (worker_.joinable())
			to_join = std::move(worker_);
	}
	if (to_join.joinable())
		to_join.join();
	std::lock_guard<std::mutex> lk(mu_);
	worker_done_ = true;
}

bool ScopeJobManager::has_active_job() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return active_ != nullptr && active_->outcome.empty();
}

void ScopeJobManager::join_finished_worker_locked()
{
	if (worker_.joinable() && worker_done_)
		worker_.join();
}

JsonValue ScopeJobManager::serialize_job_state_locked(const ActiveJob &j) const
{
	JsonValue root    = JsonValue::make_object();
	root["kind"]      = JsonValue(j.kind);
	root["job"]       = JsonValue(j.job_id);
	root["name"]      = JsonValue(j.name);
	root["phase"]     = JsonValue(j.phase);
	root["progress"]  = JsonValue(j.progress);
	root["started"]   = JsonValue(j.started);
	root["updated"]   = JsonValue(j.updated);
	root["eta"]       = (j.eta >= 0.0) ? JsonValue(j.eta) : JsonValue(nullptr);
	root["warning"]   = j.warning.empty() ? JsonValue(nullptr) : JsonValue(j.warning);
	root["outcome"]   = j.outcome.empty() ? JsonValue(nullptr) : JsonValue(j.outcome);
	root["error"]     = j.error.empty() ? JsonValue(nullptr) : JsonValue(j.error);
	root["seen"]      = JsonValue(j.seen);
	root["origin"]    = JsonValue(j.origin.empty() ? "pi" : j.origin);
	root["window"]    = JsonValue(std::string("cinder"));
	root["pid"]       = JsonValue(static_cast<int64_t>(::getpid()));

	if (j.kind == "learn") {
		if (!j.description.empty())
			root["description"] = JsonValue(j.description);
		if (!j.supplied.empty())
			root["supplied"] = JsonValue(j.supplied);
		if (!j.corpus_source.empty()) {
			JsonValue c  = JsonValue::make_object();
			c["stored"]  = JsonValue(j.corpus_stored);
			c["source"]  = JsonValue(j.corpus_source);
			root["corpus"] = std::move(c);
		}
	}
	if (j.kind == "lens-learn") {
		root["source"] = j.source_path.empty() ? JsonValue(nullptr) : JsonValue(j.source_path);
		if (!j.fit_lens.empty()) {
			JsonValue f  = JsonValue::make_object();
			f["lens"]    = JsonValue(j.fit_lens);
			f["windows"] = JsonValue(static_cast<int64_t>(j.fit_windows));
			if (j.fit_hit10 >= 0.0f)
				f["hit10"] = JsonValue(static_cast<double>(j.fit_hit10));
			if (j.fit_logit >= 0.0f)
				f["logit_hit10"] = JsonValue(static_cast<double>(j.fit_logit));
			root["fit"] = std::move(f);
		} else {
			root["fit"] = JsonValue(nullptr);
		}
	}

	JsonValue steps_arr = JsonValue::make_array();
	for (const auto &s : j.steps) {
		JsonValue sj  = JsonValue::make_object();
		sj["label"]   = JsonValue(s.label);
		sj["status"]  = JsonValue(s.status);
		sj["summary"] = s.summary.empty() ? JsonValue(nullptr) : JsonValue(s.summary);
		sj["detail"]  = s.detail.empty() ? JsonValue(nullptr) : JsonValue(s.detail);
		sj["n"]       = (s.n >= 0) ? JsonValue(s.n) : JsonValue(nullptr);
		sj["total"]   = (s.total >= 0) ? JsonValue(s.total) : JsonValue(nullptr);
		sj["started"] = (s.started > 0.0) ? JsonValue(s.started) : JsonValue(nullptr);
		sj["ended"]   = (s.ended > 0.0) ? JsonValue(s.ended) : JsonValue(nullptr);
		steps_arr.push_back(std::move(sj));
	}
	root["steps"]  = std::move(steps_arr);
	root["result"] = j.result;
	return root;
}

void ScopeJobManager::persist_job_locked(const ActiveJob &j)
{
	if (!store_ || !store_->is_open())
		return;
	ScopeJobRecord rec;
	rec.job_id      = j.job_id;
	rec.kind        = j.kind;
	rec.name        = j.name;
	rec.model_id    = j.model_id;
	rec.origin      = j.origin;
	rec.state_json  = json_stringify(serialize_job_state_locked(j));
	rec.started_at  = static_cast<int64_t>(j.started);
	rec.updated_at  = static_cast<int64_t>(j.updated);
	rec.finished_at = j.outcome.empty() ? 0 : static_cast<int64_t>(j.updated);
	rec.outcome     = j.outcome;
	(void)store_->upsert_job(rec);
}

void ScopeJobManager::update_step(const std::shared_ptr<ActiveJob> &job,
				  size_t idx,
				  const std::string &status,
				  const std::string &summary,
				  const std::string &detail,
				  int64_t n,
				  int64_t total,
				  double progress_override)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!job || idx >= job->steps.size())
		return;
	const double now = now_epoch_f64();
	auto        &s   = job->steps[idx];
	if (status == "running" && s.started <= 0.0)
		s.started = now;
	if ((status == "done" || status == "failed" || status == "skipped") && s.ended <= 0.0)
		s.ended = now;
	s.status = status;
	if (!summary.empty())
		s.summary = summary;
	s.detail = detail;
	s.n      = n;
	s.total  = total;

	job->phase   = s.label;
	job->updated = now;
	if (progress_override >= 0.0) {
		job->progress = std::clamp(progress_override, 0.0, 1.0);
	} else if (!job->steps.empty()) {
		double done_f = 0.0;
		for (const auto &st : job->steps) {
			if (st.status == "done" || st.status == "skipped")
				done_f += 1.0;
			else if (st.status == "running" && st.total > 0 && st.n >= 0)
				done_f += std::clamp(static_cast<double>(st.n) / static_cast<double>(st.total), 0.0, 1.0);
		}
		job->progress = std::clamp(done_f / static_cast<double>(job->steps.size()), 0.0, 1.0);
	}
	if (job->progress > 0.05 && job->progress < 1.0) {
		const double elapsed = std::max(0.0, now - job->started);
		job->eta             = elapsed * (1.0 - job->progress) / job->progress;
	}
	persist_job_locked(*job);
}

void ScopeJobManager::finish_job(const std::shared_ptr<ActiveJob> &job,
				 const std::string &outcome,
				 const std::string &err_msg,
				 JsonValue result_obj)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!job)
		return;
	const double now = now_epoch_f64();
	job->outcome     = outcome;
	job->error       = err_msg;
	job->result      = std::move(result_obj);
	job->updated     = now;
	job->eta         = 0.0;
	if (outcome == "done") {
		job->phase    = "done";
		job->progress = 1.0;
	} else {
		job->phase = outcome;
		for (auto &s : job->steps) {
			if (s.status == "running") {
				s.status = "failed";
				s.ended  = now;
				if (!err_msg.empty() && s.summary.empty())
					s.summary = err_msg;
			}
		}
	}
	persist_job_locked(*job);
	worker_done_ = true;
}

int ScopeJobManager::plan_concept_learn(const std::string &name,
					const std::string &model,
					const std::string &corpus_path,
					JsonValue &plan_out,
					std::string *err) const
{
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::shared_ptr<ScopeStore> store;
	std::string                 target_model;
	{
		std::lock_guard<std::mutex> lk(mu_);
		store        = store_;
		target_model = model.empty() ? model_name_ : model;
	}
	if (!store || !store->is_open()) {
		set_err(err, "scope store unavailable");
		return -ENODEV;
	}

	std::string source = "write";
	std::string texts;
	std::string saved_desc;
	std::string taken;
	JsonValue   notes = JsonValue::make_array();

	const std::string cdir_s = store->checkpoint_dir(target_model);
	if (!corpus_path.empty()) {
		ConceptCorpus cc;
		std::string   cerr;
		if (load_concept_corpus(corpus_path, cc, &cerr) != 0) {
			taken = cerr.empty() ? "invalid --corpus path" : cerr;
		} else {
			source     = "corpus";
			texts      = std::to_string(cc.pairs.size()) + " contrastive pairs from " + corpus_path;
			saved_desc = cc.description;
		}
	} else if (!cdir_s.empty()) {
		const fs::path stored_corpus = fs::path(cdir_s) / "concepts" / name / "corpus.json";
		std::error_code ec;
		if (fs::is_regular_file(stored_corpus, ec)) {
			ConceptCorpus cc;
			if (load_concept_corpus(stored_corpus.string(), cc) == 0) {
				source     = "own";
				texts      = cc.author_note.empty()
						     ? (std::to_string(cc.pairs.size()) + " stored contrastive pairs")
						     : cc.author_note;
				saved_desc = cc.description;
			}
		}
		const fs::path stored_profile = fs::path(cdir_s) / "concepts" / name / "profile.json";
		if (saved_desc.empty() && fs::is_regular_file(stored_profile, ec)) {
			std::ifstream ifs(stored_profile);
			std::ostringstream ss;
			ss << ifs.rdbuf();
			JsonValue pj;
			if (json_parse(ss.str(), pj) == 0 && pj.is_object()) {
				if (const JsonValue *dv = pj.find("description"); dv && dv->is_string())
					saved_desc = dv->as_string();
			}
		}
	}

	plan_out                = JsonValue::make_object();
	plan_out["name"]        = JsonValue(name);
	plan_out["source"]      = JsonValue(source);
	plan_out["texts"]       = texts.empty() ? JsonValue(nullptr) : JsonValue(texts);
	plan_out["description"] = JsonValue(saved_desc);
	plan_out["taken"]       = taken.empty() ? JsonValue(nullptr) : JsonValue(taken);
	plan_out["notes"]       = std::move(notes);
	return 0;
}

int ScopeJobManager::plan_lens_learn(const std::string &model,
				     const std::string &source_path,
				     const std::string &until_hhmm,
				     uint32_t windows,
				     uint32_t window_tokens,
				     JsonValue &plan_out,
				     std::string *err) const
{
	DualGpuEngine              *eng = nullptr;
	std::shared_ptr<ScopeStore> store;
	std::string                 target_model;
	{
		std::lock_guard<std::mutex> lk(mu_);
		eng          = engine_;
		store        = store_;
		target_model = model.empty() ? model_name_ : model;
	}
	if (!eng || !store || !store->is_open()) {
		set_err(err, "engine or scope store unavailable");
		return -ENODEV;
	}
	if (!until_hhmm.empty()) {
		int h = 0, m = 0;
		if (!parse_hhmm(until_hhmm, h, m)) {
			set_err(err, "invalid 'until' time (expected HH:MM)");
			return -EINVAL;
		}
	}

	const uint32_t eff_win_toks = std::max<uint32_t>(16u, std::min<uint32_t>(
	    window_tokens > 0u ? window_tokens : 2048u,
	    std::min(eng->options().context_len, eng->effective_kv_seq_limit())));
	std::vector<std::vector<int32_t>> wins;
	std::string                       kind;
	uint64_t                          chash = 0u;
	int rc = load_corpus_windows(source_path, eng->tokenizer(), eff_win_toks, 0u, wins, kind, chash, err);
	if (rc != 0)
		return rc;

	const ModelConfig &cfg     = eng->config();
	const uint32_t     n_depth = cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t     d_model = cfg.d_model;
	const std::string  lens_name = sanitize_lens_slug(target_model) + "-learned-" + today_yyyymmdd();
	const std::string  cdir_s    = store->checkpoint_dir(target_model);

	uint32_t resume_windows = 0u;
	if (!cdir_s.empty()) {
		const fs::path ckpt_p = fs::path(cdir_s) / "lenses" / lens_name / "resume.gram.bin";
		(void)JlensGramAccumulator::peek_checkpoint_windows(ckpt_p.string(), n_depth, d_model, chash, resume_windows);
	}

	const double min_per_win  = std::max(0.1, (static_cast<double>(eff_win_toks) * static_cast<double>(n_depth)) / 40000.0);
	const double overhead_min = 0.25;
	int64_t      win_est      = static_cast<int64_t>(windows);
	if (win_est <= 0 && !until_hhmm.empty()) {
		const double dl  = deadline_epoch_for_hhmm(until_hhmm);
		const double rem = std::max(0.0, (dl - now_epoch_f64()) / 60.0 - overhead_min);
		win_est          = std::max<int64_t>(1, static_cast<int64_t>(rem / min_per_win));
	}
	if (win_est <= 0)
		win_est = static_cast<int64_t>(std::min<size_t>(wins.size(), 8u));

	JsonValue est       = JsonValue::make_object();
	est["d_model"]      = JsonValue(static_cast<int64_t>(d_model));
	est["layers"]       = JsonValue(static_cast<int64_t>(n_depth));
	est["min_per_window"] = JsonValue(min_per_win);
	est["overhead_min"] = JsonValue(overhead_min);

	plan_out                     = JsonValue::make_object();
	plan_out["model"]            = JsonValue(target_model);
	plan_out["until"]            = until_hhmm.empty() ? JsonValue(nullptr) : JsonValue(until_hhmm);
	plan_out["windows"]          = (windows > 0u) ? JsonValue(static_cast<int64_t>(windows)) : JsonValue(nullptr);
	plan_out["estimate"]         = std::move(est);
	plan_out["windows_estimate"] = JsonValue(win_est);
	plan_out["source"]           = source_path.empty() ? JsonValue(nullptr) : JsonValue(source_path);
	plan_out["kind"]             = JsonValue(kind);
	plan_out["resume"]           = JsonValue(static_cast<int64_t>(resume_windows));
	plan_out["lens"]             = JsonValue(lens_name);
	return 0;
}

int ScopeJobManager::start_concept_learn(const ConceptLearnRequest &req,
					 std::string &job_id_out,
					 std::string *err)
{
	if (!is_valid_steer_name(req.name)) {
		set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::lock_guard<std::mutex> lk(mu_);
	join_finished_worker_locked();
	if (active_ && active_->outcome.empty()) {
		set_err(err, "another scope job is already running: " + active_->job_id);
		return -EEXIST;
	}
	if (!engine_ || !store_ || !store_->is_open() || !exclusive_runner_ || !generate_runner_) {
		set_err(err, "scope job runner is not bound");
		return -ENODEV;
	}

	const double now = now_epoch_f64();
	auto         job = std::make_shared<ActiveJob>();
	job->job_id      = make_unique_job_id(now);
	job->kind        = "learn";
	job->name        = req.name;
	job->model_id    = req.model.empty() ? model_name_ : req.model;
	job->origin      = req.origin.empty() ? "pi" : req.origin;
	job->phase       = "corpus";
	job->started     = now;
	job->updated     = now;
	job->description = req.description;
	job->supplied    = req.corpus_path;
	job->steps       = {
	    {"corpus", "pending", "", "", -1, -1, 0.0, 0.0},
	    {"harvest", "pending", "", "", -1, -1, 0.0, 0.0},
	    {"reader sweep", "pending", "", "", -1, -1, 0.0, 0.0},
	    {"edge probe", "pending", "", "", -1, -1, 0.0, 0.0},
	    {"calibrate", "pending", "", "", -1, -1, 0.0, 0.0},
	};
	persist_job_locked(*job);

	active_      = job;
	worker_done_ = false;
	job_id_out   = job->job_id;
	worker_      = std::thread(&ScopeJobManager::run_concept_learn_worker, this,
				   job, req, engine_, store_, exclusive_runner_, generate_runner_);
	return 0;
}

int ScopeJobManager::start_concept_calibrate(const ConceptCalibrateRequest &req,
					     std::string &job_id_out,
					     std::string *err)
{
	if (!is_valid_steer_name(req.name)) {
		set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::lock_guard<std::mutex> lk(mu_);
	join_finished_worker_locked();
	if (active_ && active_->outcome.empty()) {
		set_err(err, "another scope job is already running: " + active_->job_id);
		return -EEXIST;
	}
	if (!engine_ || !store_ || !store_->is_open() || !generate_runner_) {
		set_err(err, "scope job runner is not bound");
		return -ENODEV;
	}
	const std::string target_model = req.model.empty() ? model_name_ : req.model;
	std::map<std::string, ScopeTensor> probe_vecs;
	bool                               is_word = false;
	if (store_->load_steer_vectors(target_model, req.name, probe_vecs, is_word) != 0 || is_word) {
		set_err(err, "concept vectors not found: " + req.name);
		return -ENOENT;
	}

	const double now = now_epoch_f64();
	auto         job = std::make_shared<ActiveJob>();
	job->job_id      = make_unique_job_id(now);
	job->kind        = "calibrate";
	job->name        = req.name;
	job->model_id    = target_model;
	job->origin      = req.origin.empty() ? "pi" : req.origin;
	job->phase       = "calibrate";
	job->started     = now;
	job->updated     = now;
	job->steps       = {
	    {"calibrate", "pending", "", "", -1, -1, 0.0, 0.0},
	};
	persist_job_locked(*job);

	active_      = job;
	worker_done_ = false;
	job_id_out   = job->job_id;
	worker_      = std::thread(&ScopeJobManager::run_concept_calibrate_worker, this,
				   job, req, engine_, store_, generate_runner_);
	return 0;
}

int ScopeJobManager::start_lens_learn(const LensLearnRequest &req,
				      std::string &job_id_out,
				      std::string *err)
{
	if (!req.until_hhmm.empty()) {
		int h = 0, m = 0;
		if (!parse_hhmm(req.until_hhmm, h, m)) {
			set_err(err, "invalid 'until' time (expected HH:MM)");
			return -EINVAL;
		}
	}
	if (req.windows == 0u && req.until_hhmm.empty()) {
		set_err(err, "either 'windows' (> 0) or 'until' (HH:MM) is required");
		return -EINVAL;
	}

	std::lock_guard<std::mutex> lk(mu_);
	join_finished_worker_locked();
	if (active_ && active_->outcome.empty()) {
		set_err(err, "another scope job is already running: " + active_->job_id);
		return -EEXIST;
	}
	if (!engine_ || !store_ || !store_->is_open() || !exclusive_runner_) {
		set_err(err, "scope job runner is not bound");
		return -ENODEV;
	}

	const double now = now_epoch_f64();
	auto         job = std::make_shared<ActiveJob>();
	job->job_id      = make_unique_job_id(now);
	job->kind        = "lens-learn";
	job->name        = req.model.empty() ? model_name_ : req.model;
	job->model_id    = job->name;
	job->origin      = req.origin.empty() ? "pi" : req.origin;
	job->phase       = "corpus";
	job->started     = now;
	job->updated     = now;
	job->source_path = req.source_path;
	job->steps       = {
	    {"corpus", "pending", "", "", -1, -1, 0.0, 0.0},
	    {"fit windows", "pending", "", "", -1, -1, 0.0, 0.0},
	    {"held-out eval", "pending", "", "", -1, -1, 0.0, 0.0},
	};
	persist_job_locked(*job);

	active_      = job;
	worker_done_ = false;
	job_id_out   = job->job_id;
	worker_      = std::thread(&ScopeJobManager::run_lens_learn_worker, this,
				   job, req, engine_, store_, exclusive_runner_, on_lens_updated_);
	return 0;
}

JsonValue ScopeJobManager::get_jobs_json() const
{
	std::lock_guard<std::mutex> lk(mu_);
	JsonValue                   root = JsonValue::make_object();
	JsonValue                   arr  = JsonValue::make_array();
	JsonValue                   latest(nullptr);

	if (store_ && store_->is_open()) {
		const auto recs = store_->list_recent_jobs(10u);
		for (const auto &r : recs)
			arr.push_back(make_job_brief(r));
		if (!recs.empty()) {
			JsonValue lj;
			if (json_parse(recs.back().state_json, lj) == 0 && lj.is_object())
				latest = std::move(lj);
		}
	}
	if (active_ && active_->outcome.empty())
		latest = serialize_job_state_locked(*active_);

	root["latest"] = std::move(latest);
	root["jobs"]   = std::move(arr);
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
				set_err(err, "job not found: " + job_id);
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
		set_err(err, "scope store unavailable");
		return -ENODEV;
	}
	return store_->mark_job_seen(job_id, err);
}

/* -------------------------------------------------------------------------- */
/* Background Job Workers                                                     */
/* -------------------------------------------------------------------------- */

void ScopeJobManager::run_concept_learn_worker(std::shared_ptr<ActiveJob> job,
					       ConceptLearnRequest req,
					       DualGpuEngine *eng,
					       std::shared_ptr<ScopeStore> store,
					       ExclusiveLeaseRunner excl,
					       InternalGenerateFn gen_fn)
{
	std::string err;
	const std::string target_model = job->model_id;

	/* Step 0: Load or synthesize contrastive corpus */
	update_step(job, 0u, "running", "", "loading contrastive corpus");
	ConceptCorpus corpus;
	std::string   corpus_source = "write";
	bool          corpus_stored = false;
	int           rc            = 0;

	if (!req.corpus_path.empty()) {
		rc            = load_concept_corpus(req.corpus_path, corpus, &err);
		corpus_source = "corpus";
		if (corpus.description.empty())
			corpus.description = req.description;
	} else {
		const std::string cdir_s = store->checkpoint_dir(target_model);
		const fs::path    stored = cdir_s.empty() ? fs::path{} : (fs::path(cdir_s) / "concepts" / req.name / "corpus.json");
		std::error_code   ec;
		if (!stored.empty() && fs::is_regular_file(stored, ec)) {
			rc            = load_concept_corpus(stored.string(), corpus, &err);
			corpus_source = "own";
			corpus_stored = true;
			if (corpus.description.empty())
				corpus.description = req.description;
		} else {
			if (req.description.empty()) {
				finish_job(job, "failed", "description is required to synthesize corpus", JsonValue(nullptr));
				return;
			}
			rc            = synthesize_concept_corpus(*eng, req.name, req.description, 6u,
								  gen_fn, corpus, &job->cancel_flag, &err);
			corpus_source = "write";
		}
	}
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
			   err.empty() ? "corpus preparation failed" : err, JsonValue(nullptr));
		return;
	}
	{
		std::lock_guard<std::mutex> lk(mu_);
		job->corpus_source = corpus_source;
		job->corpus_stored = corpus_stored;
		if (job->description.empty())
			job->description = corpus.description;
	}
	update_step(job, 0u, "done", std::to_string(corpus.pairs.size()) + " pairs (" + corpus_source + ")");

	/* Step 1 & 2: Exclusive engine lease for hidden harvesting + reader-layer sweep */
	std::map<std::string, ScopeTensor> vectors;
	ConceptReaderSweepResult           sweep;
	const std::string                  pause_msg = "cinder scope concept learn '" + req.name + "' is measuring the model";

	update_step(job, 1u, "running", "", "harvesting residual activations");
	rc = excl(
	    pause_msg,
	    [&](DualGpuEngine &e, std::string *rerr) -> int {
		    int hrc = harvest_concept_vectors(
			e, corpus.pairs, vectors, &job->cancel_flag,
			[&](uint32_t d, uint32_t tot) {
				update_step(job, 1u, "running", "", "harvesting pairs",
					    static_cast<int64_t>(d), static_cast<int64_t>(tot));
			},
			rerr);
		    if (hrc != 0)
			    return hrc;
		    update_step(job, 1u, "done", std::to_string(vectors.size()) + " tensors");

		    update_step(job, 2u, "running", "", "sweeping candidate layers");
		    int src = sweep_concept_reader_layer(
			e, vectors, corpus.pairs, sweep, &job->cancel_flag,
			[&](uint32_t d, uint32_t tot) {
				update_step(job, 2u, "running", "", "scoring layers",
					    static_cast<int64_t>(d), static_cast<int64_t>(tot));
			},
			rerr);
		    return src;
	    },
	    &job->cancel_flag, &err);

	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
			   err.empty() ? "concept harvest/sweep failed" : err, JsonValue(nullptr));
		return;
	}

	if (!sweep.steerable) {
		update_step(job, 2u, "done", "not steerable");
		update_step(job, 3u, "skipped", "stopped early");
		update_step(job, 4u, "skipped", "stopped early");
		JsonValue res    = JsonValue::make_object();
		res["steerable"] = JsonValue(false);
		res["reason"]    = JsonValue(sweep.reason);
		res["steer"]     = JsonValue(nullptr);
		finish_job(job, "done", "", std::move(res));
		return;
	}

	update_step(job, 2u, "done", "layer " + std::to_string(sweep.layer));

	/* Step 3: Generation edge ladder (non-exclusive chat requests) */
	update_step(job, 3u, "running", "", "probing generation edge");
	float edge = 1.0f;
	rc = probe_concept_generation_edge(
	    *eng, vectors, sweep.layer, gen_fn, edge, &job->cancel_flag,
	    [&](uint32_t d, uint32_t tot) {
		    update_step(job, 3u, "running", "", "testing dose ladder",
				static_cast<int64_t>(d), static_cast<int64_t>(tot));
	    },
	    &err);
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
			   err.empty() ? "edge probe failed" : err, JsonValue(nullptr));
		return;
	}
	char ebuf[32];
	std::snprintf(ebuf, sizeof(ebuf), "edge %.2f", static_cast<double>(edge));
	update_step(job, 3u, "done", ebuf);

	/* Save learned vectors, profile.json, and corpus.json before calibration */
	auto build_profile_json = [&](const ConceptCalibrationResult *cal) -> std::string {
		JsonValue p      = JsonValue::make_object();
		p["name"]        = JsonValue(req.name);
		p["title"]       = JsonValue(req.name);
		p["description"] = JsonValue(corpus.description);
		p["texts"]       = JsonValue(corpus.author_note);

		JsonValue r    = JsonValue::make_object();
		r["layer"]     = JsonValue(static_cast<int64_t>(sweep.layer));
		r["strength"]  = JsonValue(static_cast<double>(sweep.strength));
		r["concept"]   = JsonValue(static_cast<double>(sweep.concept_score));
		r["control"]   = JsonValue(static_cast<double>(sweep.control_score));
		p["reader"]    = std::move(r);
		JsonValue g     = JsonValue::make_object();
		g["edge"]       = JsonValue(static_cast<double>(edge));
		p["generation"] = std::move(g);

		if (cal) {
			JsonValue s   = JsonValue::make_object();
			s["layer"]    = JsonValue(static_cast<int64_t>(cal->layer));
			s["strength"] = JsonValue(static_cast<double>(cal->default_dose));
			s["basis"]    = JsonValue(std::string("chat"));
			p["steer"]    = std::move(s);
		}
		return json_stringify(p);
	};

	const std::string corpus_str = serialize_concept_corpus_json(corpus);
	rc = store->save_concept_artifacts(target_model, req.name, vectors,
					   build_profile_json(nullptr), corpus_str, &err);
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to save concept artifacts" : err, JsonValue(nullptr));
		return;
	}

	/* Step 4: Auto-calibrate */
	update_step(job, 4u, "running", "", "calibrating chat doses");
	ConceptCalibrationResult cal;
	rc = run_concept_calibration(
	    *eng, req.name, corpus.description, vectors, sweep.layer, edge, gen_fn, cal, &job->cancel_flag,
	    [&](uint32_t d, uint32_t tot) {
		    update_step(job, 4u, "running", "", "grading turns",
				static_cast<int64_t>(d), static_cast<int64_t>(tot));
	    },
	    &err);
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
			   err.empty() ? "concept calibration failed" : err, JsonValue(nullptr));
		return;
	}

	rc = store->save_concept_calibration(target_model, req.name, cal.calibration_json, cal.chats_json, &err);
	if (rc == 0)
		rc = store->save_concept_artifacts(target_model, req.name, {}, build_profile_json(&cal), "", &err);
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to save calibration" : err, JsonValue(nullptr));
		return;
	}

	char cbuf[64];
	std::snprintf(cbuf, sizeof(cbuf), "dose %.2f (%u/%u good)",
		      static_cast<double>(cal.default_dose), cal.good, cal.turns);
	update_step(job, 4u, "done", cbuf);

	JsonValue cal_j;
	(void)json_parse(cal.calibration_json, cal_j);
	JsonValue steer_j   = JsonValue::make_object();
	steer_j["layer"]    = JsonValue(static_cast<int64_t>(cal.layer));
	steer_j["strength"] = JsonValue(static_cast<double>(cal.default_dose));
	steer_j["basis"]    = JsonValue(std::string("chat"));

	JsonValue res      = JsonValue::make_object();
	res["steerable"]   = JsonValue(true);
	res["reason"]      = JsonValue(nullptr);
	res["calibration"] = std::move(cal_j);
	res["steer"]       = std::move(steer_j);
	finish_job(job, "done", "", std::move(res));
}

void ScopeJobManager::run_concept_calibrate_worker(std::shared_ptr<ActiveJob> job,
						   ConceptCalibrateRequest req,
						   DualGpuEngine *eng,
						   std::shared_ptr<ScopeStore> store,
						   InternalGenerateFn gen_fn)
{
	std::string                        err;
	const std::string                  target_model = job->model_id;
	std::map<std::string, ScopeTensor> vectors;
	bool                               is_word = false;
	if (store->load_steer_vectors(target_model, req.name, vectors, is_word, &err) != 0 || is_word) {
		finish_job(job, "failed", err.empty() ? "concept vectors not found" : err, JsonValue(nullptr));
		return;
	}

	/* Read existing profile.json for layer, edge, and description */
	uint32_t    layer = 0u;
	float       edge  = 1.0f;
	std::string desc;
	JsonValue   prof_obj = JsonValue::make_object();
	{
		const std::string cdir_s = store->checkpoint_dir(target_model);
		if (!cdir_s.empty()) {
			std::ifstream ifs(fs::path(cdir_s) / "concepts" / req.name / "profile.json");
			if (ifs) {
				std::ostringstream ss;
				ss << ifs.rdbuf();
				if (json_parse(ss.str(), prof_obj) == 0 && prof_obj.is_object()) {
					if (const JsonValue *dv = prof_obj.find("description"); dv && dv->is_string())
						desc = dv->as_string();
					if (const JsonValue *rv = prof_obj.find("reader"); rv && rv->is_object()) {
						const JsonValue *lv = rv->find("layer");
						if (!lv || !lv->is_number())
							lv = rv->find("best_layer");
						if (lv && lv->is_number() && lv->as_int() >= 0)
							layer = static_cast<uint32_t>(lv->as_int());
					}
					if (const JsonValue *gv = prof_obj.find("generation"); gv && gv->is_object()) {
						if (const JsonValue *ev = gv->find("edge"); ev && ev->is_number())
							edge = static_cast<float>(ev->as_double());
					}
				}
			}
		}
	}
	const ModelConfig &cfg     = eng->config();
	const uint32_t     n_depth = cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	if (layer >= n_depth)
		layer = n_depth / 2u;

	update_step(job, 0u, "running", "", "grading turns");
	ConceptCalibrationResult cal;
	int rc = run_concept_calibration(
	    *eng, req.name, desc, vectors, layer, edge, gen_fn, cal, &job->cancel_flag,
	    [&](uint32_t d, uint32_t tot) {
		    update_step(job, 0u, "running", "", "grading turns",
				static_cast<int64_t>(d), static_cast<int64_t>(tot));
	    },
	    &err);
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
			   err.empty() ? "concept calibration failed" : err, JsonValue(nullptr));
		return;
	}

	rc = store->save_concept_calibration(target_model, req.name, cal.calibration_json, cal.chats_json, &err);
	if (rc == 0) {
		JsonValue s   = JsonValue::make_object();
		s["layer"]    = JsonValue(static_cast<int64_t>(cal.layer));
		s["strength"] = JsonValue(static_cast<double>(cal.default_dose));
		s["basis"]    = JsonValue(std::string("chat"));
		prof_obj["steer"] = std::move(s);
		rc = store->save_concept_artifacts(target_model, req.name, {}, json_stringify(prof_obj), "", &err);
	}
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to save calibration" : err, JsonValue(nullptr));
		return;
	}

	char cbuf[64];
	std::snprintf(cbuf, sizeof(cbuf), "dose %.2f (%u/%u good)",
		      static_cast<double>(cal.default_dose), cal.good, cal.turns);
	update_step(job, 0u, "done", cbuf);

	JsonValue cal_j;
	(void)json_parse(cal.calibration_json, cal_j);
	JsonValue res      = JsonValue::make_object();
	res["calibration"] = std::move(cal_j);
	finish_job(job, "done", "", std::move(res));
}

void ScopeJobManager::run_lens_learn_worker(std::shared_ptr<ActiveJob> job,
					    LensLearnRequest req,
					    DualGpuEngine *eng,
					    std::shared_ptr<ScopeStore> store,
					    ExclusiveLeaseRunner excl,
					    std::function<void()> on_lens_updated)
{
	std::string        err;
	const std::string  target_model = job->model_id;
	const ModelConfig &cfg          = eng->config();
	const uint32_t     n_depth      = cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t     d_model      = cfg.d_model;
	const uint32_t     ctx_lim      = std::min(eng->options().context_len, eng->effective_kv_seq_limit());
	const uint32_t     win_toks     = std::max<uint32_t>(8u, std::min<uint32_t>(
	    req.window_tokens > 0u ? req.window_tokens : 2048u, ctx_lim));
	const uint32_t     stride       = std::max<uint32_t>(1u, req.stride);

	/* Step 0: Load corpus windows + reserve 1 held-out window */
	update_step(job, 0u, "running", "", "tokenizing corpus windows");
	std::vector<std::vector<int32_t>> all_wins;
	std::string                       kind;
	uint64_t                          chash = 0u;
	int rc = load_corpus_windows(req.source_path, eng->tokenizer(), win_toks, 0u, all_wins, kind, chash, &err);
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to load corpus" : err, JsonValue(nullptr));
		return;
	}

	std::vector<std::vector<int32_t>> heldout_wins;
	std::vector<std::vector<int32_t>> train_wins;
	if (all_wins.size() >= 2u) {
		heldout_wins.push_back(all_wins.back());
		train_wins.assign(all_wins.begin(), all_wins.end() - 1);
	} else {
		heldout_wins = all_wins;
		train_wins   = all_wins;
	}

	const std::string lens_name  = sanitize_lens_slug(target_model) + "-learned-" + today_yyyymmdd();
	const std::string cdir_s     = store->checkpoint_dir(target_model);
	const fs::path    lens_dir   = cdir_s.empty() ? fs::path{} : (fs::path(cdir_s) / "lenses" / lens_name);
	const fs::path    ckpt_path  = lens_dir.empty() ? fs::path{} : (lens_dir / "resume.gram.bin");
	const double      deadline   = req.until_hhmm.empty() ? -1.0 : deadline_epoch_for_hhmm(req.until_hhmm);
	const uint32_t    target_win = (req.windows > 0u) ? req.windows : static_cast<uint32_t>(std::max<size_t>(1u, train_wins.size()));

	JlensGramAccumulator acc;
	uint32_t             windows_done = 0u;
	if (!req.fresh && !ckpt_path.empty()) {
		uint32_t resumed = 0u;
		if (acc.load_checkpoint(ckpt_path.string(), n_depth, d_model, chash, resumed) == 0)
			windows_done = resumed;
	}
	if (!acc.initialized()) {
		rc = acc.init(n_depth, d_model, chash);
		if (rc != 0) {
			finish_job(job, "failed", "failed to initialize JlensGramAccumulator", JsonValue(nullptr));
			return;
		}
	}
	update_step(job, 0u, "done", std::to_string(train_wins.size()) + " train / 1 held-out (" + kind + ")");

	/* Step 1 & 2: Exclusive engine lease to stream windows, solve Cholesky ridge, and evaluate held-out hit@10 */
	std::map<std::string, ScopeTensor> fitted_tensors;
	JlensEvalMetrics                   eval_m;
	bool                               saved_any    = false;
	bool                               was_canceled = false;
	const std::string                  pause_msg    = "cinder scope jlens learn is fitting " + lens_name;
	const std::shared_ptr<const LoadedJlens> prev_lens = eng->active_jlens();

	update_step(job, 1u, "running", "", "harvesting windows",
		    static_cast<int64_t>(windows_done), static_cast<int64_t>(target_win));

	rc = excl(
	    pause_msg,
	    [&](DualGpuEngine &e, std::string *rerr) -> int {
		    const uint32_t total_goal = std::max(windows_done + 1u, target_win);
		    for (uint32_t w = windows_done; w < total_goal; ++w) {
			    if (job->cancel_flag.load(std::memory_order_relaxed)) {
				    was_canceled = true;
				    break;
			    }
			    if (deadline > 0.0 && now_epoch_f64() >= deadline)
				    break;

			    const auto &win = train_wins[w % train_wins.size()];
			    std::vector<float> batch_h;
			    std::vector<float> batch_y;
			    uint32_t           n_toks = 0u;

			    DualGpuEngine::HarvestHiddenOptions hopts;
			    hopts.harvest_start_pos = 0u;
			    hopts.stride            = stride;
			    hopts.need_logits       = false;
			    hopts.cancel_flag       = &job->cancel_flag;

			    int hrc = e.harvest_hidden_sequence(
				win, hopts,
				[&](uint32_t, int32_t, const float *h_ld, const float *) -> bool {
					const size_t ld = static_cast<size_t>(n_depth) * d_model;
					batch_h.insert(batch_h.end(), h_ld, h_ld + ld);
					const float *y_last = h_ld + static_cast<size_t>(n_depth - 1u) * d_model;
					batch_y.insert(batch_y.end(), y_last, y_last + d_model);
					n_toks++;
					return true;
				},
				rerr);
			    if (hrc == -ECANCELED) {
				    was_canceled = true;
				    break;
			    }
			    if (hrc != 0)
				    return hrc;
			    if (n_toks == 0u)
				    continue;

			    int arc = acc.add_batch(batch_h.data(), batch_y.data(), n_toks, rerr);
			    if (arc != 0)
				    return arc;
			    windows_done = w + 1u;

			    int src = acc.solve_ridge(1e-2, fitted_tensors, rerr);
			    if (src != 0)
				    return src;

			    /* Evaluate held-out hit@10 and commit atomic lens + resume checkpoint after each window */
			    int erc = evaluate_jlens_hit10(e, fitted_tensors, heldout_wins,
							   prev_lens.get(), stride, eval_m, &job->cancel_flag, rerr);
			    if (erc == -ECANCELED) {
				    was_canceled = true;
				    break;
			    }
			    if (erc != 0)
				    return erc;

			    JsonValue meta      = JsonValue::make_object();
			    meta["name"]        = JsonValue(lens_name);
			    meta["source"]      = JsonValue(std::string("cinder-learned"));
			    meta["learned_for"] = JsonValue(target_model);
			    meta["fitted"]      = JsonValue(today_yyyymmdd());
			    meta["n_prompts"]   = JsonValue(static_cast<int64_t>(windows_done));
			    meta["hit10"]       = JsonValue(static_cast<double>(eval_m.hit10));
			    meta["logit_hit10"] = JsonValue(static_cast<double>(eval_m.logit_hit10));
			    if (eval_m.has_compared) {
				    JsonValue cmp  = JsonValue::make_object();
				    cmp["lens"]    = JsonValue(eval_m.compared_lens);
				    cmp["hit10"]   = JsonValue(static_cast<double>(eval_m.compared_hit10));
				    meta["compared"] = std::move(cmp);
			    }
			    JsonValue eb = JsonValue::make_array();
			    eb.push_back(JsonValue(static_cast<int64_t>(eval_m.edit_band_lo)));
			    eb.push_back(JsonValue(static_cast<int64_t>(eval_m.edit_band_hi)));
			    meta["edit_band"] = std::move(eb);

			    int wrc = store->save_learned_lens(target_model, lens_name, fitted_tensors,
							       json_stringify(meta), rerr);
			    if (wrc != 0)
				    return wrc;
			    saved_any = true;
			    if (!ckpt_path.empty())
				    (void)acc.save_checkpoint(ckpt_path.string(), windows_done);

			    {
				    std::lock_guard<std::mutex> lk(mu_);
				    job->fit_lens    = lens_name;
				    job->fit_windows = windows_done;
				    job->fit_hit10   = eval_m.hit10;
				    job->fit_logit   = eval_m.logit_hit10;
			    }
			    char wsum[96];
			    std::snprintf(wsum, sizeof(wsum), "window %u/%u (hit@10 %.3f vs logit %.3f)",
					  windows_done, total_goal,
					  static_cast<double>(eval_m.hit10),
					  static_cast<double>(eval_m.logit_hit10));
			    update_step(job, 1u, "running", wsum, wsum,
					static_cast<int64_t>(windows_done), static_cast<int64_t>(total_goal));
		    }
		    return 0;
	    },
	    &job->cancel_flag, &err);

	if (rc != 0 && !(rc == -ECANCELED && saved_any)) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
			   err.empty() ? "jlens learn failed" : err, JsonValue(nullptr));
		return;
	}

	if (saved_any && on_lens_updated)
		on_lens_updated();

	update_step(job, 1u, "done", std::to_string(windows_done) + " windows");
	char esum[96];
	std::snprintf(esum, sizeof(esum), "hit@10 %.3f vs logit %.3f",
		      static_cast<double>(eval_m.hit10), static_cast<double>(eval_m.logit_hit10));
	update_step(job, 2u, saved_any ? "done" : "skipped", saved_any ? esum : "no windows finished");

	JsonValue res    = JsonValue::make_object();
	res["lens"]      = JsonValue(lens_name);
	res["windows"]   = JsonValue(static_cast<int64_t>(windows_done));
	if (saved_any) {
		JsonValue ho      = JsonValue::make_object();
		ho["hit10"]       = JsonValue(static_cast<double>(eval_m.hit10));
		ho["logit_hit10"] = JsonValue(static_cast<double>(eval_m.logit_hit10));
		res["heldout"]    = std::move(ho);
	} else {
		res["heldout"] = JsonValue(nullptr);
	}
	finish_job(job, was_canceled ? "interrupted" : "done",
		   was_canceled ? "cancelled by user (completed windows preserved)" : "",
		   std::move(res));
}

} /* namespace cinder::scope */
