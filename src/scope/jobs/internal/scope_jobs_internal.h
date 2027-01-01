/*
 * Cinder Scope: scope/jobs/internal/scope_jobs_internal.h
 *
 * Internal helper declarations shared across split src/scope/jobs/ translation
 * units. Never include from public headers.
 */
#ifndef CINDER_SCOPE_JOBS_INTERNAL_H
#define CINDER_SCOPE_JOBS_INTERNAL_H

#include "base/json.h"
#include "scope/scope_jobs.h"

#include <string>

namespace cinder::scope::jobs_detail
{

void set_err(std::string *err, const std::string &msg);
double now_epoch_f64();
std::string make_unique_job_id(double now);
std::string today_yyyymmdd();
bool parse_hhmm(const std::string &hhmm, int &hour_out, int &min_out);
double deadline_epoch_for_hhmm(const std::string &hhmm);
std::string sanitize_lens_slug(const std::string &model_name);
JsonValue make_job_brief(const ScopeJobRecord &rec);

} /* namespace cinder::scope::jobs_detail */

#endif /* CINDER_SCOPE_JOBS_INTERNAL_H */
