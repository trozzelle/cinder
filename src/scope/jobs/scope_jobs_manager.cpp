/*
 * Cinder Scope: scope/jobs/scope_jobs_manager.cpp
 *
 * ScopeJobManager lifecycle, SQLite job state persistence, step tracking, and
 * shared jobs_detail helpers.
 */
#include "scope/jobs/internal/scope_jobs_internal.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <unistd.h>

namespace cinder::scope
{

namespace
{

namespace fs = std::filesystem;

uint64_t fnv1a_slug_hash(const std::string &s)
{
	uint64_t h = 14695981039346656037ull;
	for (unsigned char c : s) {
		h ^= static_cast<uint64_t>(c);
		h *= 1099511628211ull;
	}
	return h;
}

} /* namespace */

namespace jobs_detail
{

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
	const uint64_t seq = g_job_seq.fetch_add(1u, std::memory_order_relaxed);
	return "job-" + std::to_string(static_cast<int64_t>(now)) + "-" +
	       std::to_string(static_cast<int64_t>(::getpid())) + "-" + std::to_string(seq);
}

std::string today_yyyymmdd()
{
	const std::time_t t = std::time(nullptr);
	struct std::tm lt{};
	localtime_r(&t, &lt);
	char buf[16];
	std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", lt.tm_year + 1900, lt.tm_mon + 1,
	              lt.tm_mday);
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
	min_out = m;
	return true;
}

/* Compute next epoch deadline matching local HH:MM (today if future, else tomorrow). */
double deadline_epoch_for_hhmm(const std::string &hhmm)
{
	int h = 0, m = 0;
	if (!parse_hhmm(hhmm, h, m))
		return -1.0;
	const std::time_t now_t = std::time(nullptr);
	struct std::tm lt{};
	localtime_r(&now_t, &lt);
	lt.tm_hour = h;
	lt.tm_min = m;
	lt.tm_sec = 0;
	std::time_t target = std::mktime(&lt);
	if (target <= now_t)
		target += 24 * 3600;
	return static_cast<double>(target);
}

std::string sanitize_lens_slug(const std::string &model_name)
{
	std::string base = model_name;
	const bool is_path =
		(base.find('/') != std::string::npos || base.find('\\') != std::string::npos);
	if (is_path) {
		std::string trimmed = base;
		while (trimmed.size() > 1u && (trimmed.back() == '/' || trimmed.back() == '\\'))
			trimmed.pop_back();
		std::string fname = fs::path(trimmed).filename().string();
		if (fname.size() > 5u && fname.compare(fname.size() - 5u, 5u, ".gguf") == 0)
			fname.resize(fname.size() - 5u);
		if (!fname.empty())
			base = std::move(fname);
	}

	std::string out;
	out.reserve(base.size());
	for (char c : base) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		                (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
		const char mapped = ok ? c : '-';
		if (mapped == '-' && !out.empty() && out.back() == '-')
			continue;
		out.push_back(mapped);
	}
	auto is_leading_ok = [](char c) -> bool {
		return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
		       c == '_';
	};
	size_t lead = 0u;
	while (lead < out.size() && !is_leading_ok(out[lead]))
		lead++;
	if (lead > 0u)
		out.erase(0u, lead);
	while (!out.empty() && (out.back() == '-' || out.back() == '.'))
		out.pop_back();
	if (out.empty())
		out = "model";

	/* Reserve space for "-learned-YYYY-MM-DD" (19 chars) inside 128-char steer/lens name limit. */
	constexpr size_t kMaxSlug = 96u;
	const bool need_hash = is_path || out.size() > kMaxSlug;
	if (need_hash) {
		char hbuf[16];
		std::snprintf(hbuf, sizeof(hbuf), "-%08x",
		              static_cast<unsigned>(fnv1a_slug_hash(model_name) & 0xffffffffu));
		const size_t keep = std::min(out.size(), kMaxSlug - 9u);
		out.resize(keep);
		while (!out.empty() && (out.back() == '-' || out.back() == '.'))
			out.pop_back();
		if (out.empty())
			out = "model";
		out += hbuf;
	}
	return out;
}

JsonValue make_job_brief(const ScopeJobRecord &rec)
{
	JsonValue b = JsonValue::make_object();
	b["job"] = JsonValue(rec.job_id);
	b["kind"] = JsonValue(rec.kind);
	b["name"] = JsonValue(rec.name);
	b["started"] = JsonValue(static_cast<double>(rec.started_at));
	b["outcome"] = rec.outcome.empty() ? JsonValue(nullptr) : JsonValue(rec.outcome);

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
				if (const JsonValue *ho = res->find("heldout");
				    ho && ho->is_object()) {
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

} /* namespace jobs_detail */

ScopeJobManager::ScopeJobManager() = default;

ScopeJobManager::~ScopeJobManager()
{
	unbind();
}

void ScopeJobManager::bind(DualGpuEngine *engine, std::shared_ptr<ScopeStore> store,
                           std::string model_name, ExclusiveLeaseRunner exclusive_runner,
                           InternalGenerateFn generate_runner,
                           std::function<void()> on_lens_updated)
{
	unbind();
	if (store && store->is_open())
		(void)store->recover_stale_jobs(static_cast<int64_t>(::getpid()));

	std::lock_guard<std::mutex> lk(mu_);
	engine_ = engine;
	store_ = std::move(store);
	model_name_ = std::move(model_name);
	exclusive_runner_ = std::move(exclusive_runner);
	generate_runner_ = std::move(generate_runner);
	on_lens_updated_ = std::move(on_lens_updated);
}

void ScopeJobManager::unbind()
{
	std::unique_lock<std::mutex> lk(mu_);
	while (unbinding_)
		idle_cv_.wait(lk);
	unbinding_ = true;
	for (;;) {
		if (active_)
			active_->cancel_flag.store(true, std::memory_order_relaxed);
		if (worker_joining_) {
			idle_cv_.wait(lk);
			continue;
		}
		if (!worker_.joinable())
			break;
		std::thread to_join = std::move(worker_);
		worker_joining_ = true;
		lk.unlock();
		to_join.join();
		lk.lock();
		worker_joining_ = false;
		worker_done_ = true;
		idle_cv_.notify_all();
	}
	active_.reset();
	worker_done_ = true;
	engine_ = nullptr;
	store_.reset();
	model_name_.clear();
	exclusive_runner_ = nullptr;
	generate_runner_ = nullptr;
	on_lens_updated_ = nullptr;
	unbinding_ = false;
	idle_cv_.notify_all();
}

void ScopeJobManager::wait_idle()
{
	std::unique_lock<std::mutex> lk(mu_);
	for (;;) {
		if (worker_joining_) {
			idle_cv_.wait(lk);
			continue;
		}
		if (!worker_.joinable())
			break;
		std::thread to_join = std::move(worker_);
		worker_joining_ = true;
		lk.unlock();
		to_join.join();
		lk.lock();
		worker_joining_ = false;
		if (!worker_.joinable())
			worker_done_ = true;
		idle_cv_.notify_all();
		break;
	}
}

bool ScopeJobManager::has_active_job() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return active_ != nullptr && active_->outcome.empty();
}

void ScopeJobManager::join_finished_worker_locked(std::unique_lock<std::mutex> &lk)
{
	for (;;) {
		if (worker_joining_) {
			idle_cv_.wait(lk);
			continue;
		}
		if (worker_.joinable() && worker_done_) {
			std::thread to_join = std::move(worker_);
			worker_joining_ = true;
			lk.unlock();
			to_join.join();
			lk.lock();
			worker_joining_ = false;
			idle_cv_.notify_all();
			continue;
		}
		break;
	}
}

int ScopeJobManager::validate_target_model_locked(const std::string &req_model,
                                                  std::string &target_model_out,
                                                  std::string *err) const
{
	if (!store_ || !store_->is_open() || model_name_.empty()) {
		jobs_detail::set_err(err, "scope job runner is not bound");
		return -ENODEV;
	}
	if (!req_model.empty() && req_model != model_name_) {
		jobs_detail::set_err(err, "model '" + req_model +
		                                  "' does not match served model '" + model_name_ +
		                                  "'");
		return -EINVAL;
	}
	target_model_out = model_name_;
	ScopeModelRecord mrec;
	if (store_->get_model(target_model_out, mrec) != 0) {
		jobs_detail::set_err(err, "unknown model: " + target_model_out);
		return -ENOENT;
	}
	return 0;
}
JsonValue ScopeJobManager::serialize_job_state_locked(const ActiveJob &j) const
{
	JsonValue root = JsonValue::make_object();
	root["kind"] = JsonValue(j.kind);
	root["job"] = JsonValue(j.job_id);
	root["name"] = JsonValue(j.name);
	root["phase"] = JsonValue(j.phase);
	root["progress"] = JsonValue(j.progress);
	root["started"] = JsonValue(j.started);
	root["updated"] = JsonValue(j.updated);
	root["eta"] = (j.eta > 0.0) ? JsonValue(j.eta) : JsonValue(nullptr);
	root["warning"] = j.warning.empty() ? JsonValue(nullptr) : JsonValue(j.warning);
	root["outcome"] = j.outcome.empty() ? JsonValue(nullptr) : JsonValue(j.outcome);
	root["error"] = j.error.empty() ? JsonValue(nullptr) : JsonValue(j.error);
	root["seen"] = JsonValue(j.seen);
	root["origin"] = JsonValue(j.origin.empty() ? "pi" : j.origin);
	root["window"] = JsonValue(std::string("cinder"));
	root["pid"] = JsonValue(static_cast<int64_t>(::getpid()));

	if (j.kind == "learn") {
		if (!j.description.empty())
			root["description"] = JsonValue(j.description);
		if (!j.supplied.empty())
			root["supplied"] = JsonValue(j.supplied);
		if (!j.corpus_source.empty()) {
			JsonValue c = JsonValue::make_object();
			c["stored"] = JsonValue(j.corpus_stored);
			c["source"] = JsonValue(j.corpus_source);
			root["corpus"] = std::move(c);
		}
	}
	if (j.kind == "lens-learn") {
		root["source"] =
			j.source_path.empty() ? JsonValue(nullptr) : JsonValue(j.source_path);
		if (!j.fit_lens.empty()) {
			JsonValue f = JsonValue::make_object();
			f["lens"] = JsonValue(j.fit_lens);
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
		JsonValue sj = JsonValue::make_object();
		sj["label"] = JsonValue(s.label);
		sj["status"] = JsonValue(s.status);
		sj["summary"] = s.summary.empty() ? JsonValue(nullptr) : JsonValue(s.summary);
		sj["detail"] = s.detail.empty() ? JsonValue(nullptr) : JsonValue(s.detail);
		sj["n"] = (s.n >= 0) ? JsonValue(s.n) : JsonValue(nullptr);
		sj["total"] = (s.total >= 0) ? JsonValue(s.total) : JsonValue(nullptr);
		sj["started"] = (s.started > 0.0) ? JsonValue(s.started) : JsonValue(nullptr);
		sj["ended"] = (s.ended > 0.0) ? JsonValue(s.ended) : JsonValue(nullptr);
		steps_arr.push_back(std::move(sj));
	}
	root["steps"] = std::move(steps_arr);
	root["result"] = j.result;
	return root;
}

void ScopeJobManager::persist_job_locked(const ActiveJob &j)
{
	if (!store_ || !store_->is_open())
		return;
	ScopeJobRecord rec;
	rec.job_id = j.job_id;
	rec.kind = j.kind;
	rec.name = j.name;
	rec.model_id = j.model_id;
	rec.origin = j.origin;
	rec.state_json = json_stringify(serialize_job_state_locked(j));
	rec.started_at = static_cast<int64_t>(j.started);
	rec.updated_at = static_cast<int64_t>(j.updated);
	rec.finished_at = j.outcome.empty() ? 0 : static_cast<int64_t>(j.updated);
	rec.outcome = j.outcome;
	(void)store_->upsert_job(rec);
}

void ScopeJobManager::update_step(const std::shared_ptr<ActiveJob> &job, size_t idx,
                                  const std::string &status, const std::string &summary,
                                  const std::string &detail, int64_t n, int64_t total,
                                  double progress_override, const std::string &phase_override)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!job || idx >= job->steps.size())
		return;
	const double now = jobs_detail::now_epoch_f64();
	auto &s = job->steps[idx];
	if (status == "running" && s.started <= 0.0)
		s.started = now;
	if ((status == "done" || status == "failed" || status == "skipped") && s.ended <= 0.0)
		s.ended = now;
	s.status = status;
	if (!summary.empty())
		s.summary = summary;
	s.detail = detail;
	s.n = n;
	s.total = total;

	job->phase = phase_override.empty() ? s.label : phase_override;
	job->updated = now;
	if (progress_override >= 0.0) {
		job->progress = std::clamp(progress_override, 0.0, 1.0);
	} else if (!job->steps.empty()) {
		double done_f = 0.0;
		for (const auto &st : job->steps) {
			if (st.status == "done" || st.status == "skipped")
				done_f += 1.0;
			else if (st.status == "running" && st.total > 0 && st.n >= 0)
				done_f += std::clamp(static_cast<double>(st.n) /
				                             static_cast<double>(st.total),
				                     0.0, 1.0);
		}
		job->progress =
			std::clamp(done_f / static_cast<double>(job->steps.size()), 0.0, 1.0);
	}
	if (job->progress > 0.02 && job->progress < 0.999) {
		const double elapsed = std::max(0.0, now - job->started);
		if (elapsed > 0.1)
			job->eta = now + elapsed * (1.0 - job->progress) / job->progress;
		else
			job->eta = -1.0;
	} else {
		job->eta = -1.0;
	}
	persist_job_locked(*job);
}

void ScopeJobManager::finish_job(const std::shared_ptr<ActiveJob> &job, const std::string &outcome,
                                 const std::string &err_msg, JsonValue result_obj)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!job)
		return;
	const double now = jobs_detail::now_epoch_f64();
	job->outcome = outcome;
	job->error = err_msg;
	job->result = std::move(result_obj);
	job->updated = now;
	job->eta = -1.0;
	if (outcome == "done") {
		job->phase = "done";
		job->progress = 1.0;
	} else {
		job->phase = outcome;
		for (auto &s : job->steps) {
			if (s.status == "running") {
				s.status = "failed";
				s.ended = now;
				if (!err_msg.empty() && s.summary.empty())
					s.summary = err_msg;
			}
		}
	}
	persist_job_locked(*job);
	if (active_ == job)
		worker_done_ = true;
	idle_cv_.notify_all();
}

} /* namespace cinder::scope */
