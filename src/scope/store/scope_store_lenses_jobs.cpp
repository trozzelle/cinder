/*
 * Cinder Scope: scope/store/scope_store_lenses_jobs.cpp
 *
 * J-lens candidate enumeration, read-only ~/.metalscope/ importer,
 * learned J-lens persistence, lookup cache, and offline job ledger.
 */
#include "scope/store/scope_store.h"

#include "scope/store/internal/scope_store_internal.h"
#include "scope/store/scope_lens.h"
#include "base/json.h"
#include "core/scope_types.h"

#include <sqlite3.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/types.h>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cinder::scope
{

namespace fs = std::filesystem;

namespace
{

using store_detail::col_text;

ScopeJobRecord read_job_row(sqlite3_stmt *st)
{
	ScopeJobRecord r;
	r.job_id = col_text(st, 0);
	r.kind = col_text(st, 1);
	r.name = col_text(st, 2);
	r.model_id = col_text(st, 3);
	r.origin = col_text(st, 4);
	r.state_json = col_text(st, 5);
	r.started_at = sqlite3_column_int64(st, 6);
	r.updated_at = sqlite3_column_int64(st, 7);
	r.finished_at = sqlite3_column_int64(st, 8);
	r.outcome = col_text(st, 9);
	return r;
}

} /* namespace */

using store_detail::col_text;
using store_detail::col_u32_clamped;
using store_detail::ensure_non_symlink_dir_chain;
using store_detail::now_epoch_sec;
using store_detail::parse_concept_layer_key;
using store_detail::sanitize_component;
using store_detail::set_err;
using store_detail::SqlStmt;
using store_detail::write_text_file_atomic;

std::vector<LensCandidateInfo> ScopeStore::list_lenses(const std::string &model_or_ckpt,
                                                       uint32_t n_layers, uint32_t d_model) const
{
	std::vector<LensCandidateInfo> out;
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty())
			return out;
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty())
		return out;

	const fs::path lenses_dir =
		fs::path(root) / "checkpoints" / sanitize_component(canon) / "lenses";
	std::error_code ec;
	if (!fs::exists(lenses_dir, ec) || !fs::is_directory(lenses_dir, ec))
		return out;

	for (const auto &ent : fs::directory_iterator(lenses_dir, ec)) {
		if (ec || !ent.is_directory())
			continue;
		const fs::path dir = ent.path();
		if (!fs::exists(dir / "jlens.safetensors", ec) &&
		    !fs::exists(dir / "lens.safetensors", ec))
			continue;
		LensCandidateInfo info;
		info.name = dir.filename().string();
		info.dir = dir.string();

		if (n_layers > 0u && d_model > 0u) {
			LoadedJlens jl;
			if (jl.load_from_dir(dir.string(), n_layers, d_model) != 0)
				continue;
			info.name = jl.name;
			info.source = jl.source;
			info.hf_model = jl.hf_model;
			info.n_prompts = jl.n_prompts;
			info.hit10 = jl.hit10;
			info.fitted_layers = jl.fitted_layer_count();
			info.has_edit_band = jl.has_edit_band;
			info.edit_band_lo = jl.edit_band_lo;
			info.edit_band_hi = jl.edit_band_hi;
		} else {
			const fs::path mp = dir / "meta.json";
			if (fs::exists(mp, ec)) {
				std::ifstream mfs(mp);
				std::ostringstream ss;
				ss << mfs.rdbuf();
				JsonValue mj;
				if (json_parse(ss.str(), mj) == 0 && mj.is_object()) {
					if (const auto *v = mj.find("name");
					    v && v->is_string() && !v->as_string().empty())
						info.name = v->as_string();
					if (const auto *v = mj.find("source"); v && v->is_string())
						info.source = v->as_string();
					if (const auto *v = mj.find("hf_model");
					    v && v->is_string())
						info.hf_model = v->as_string();
					if (const auto *v = mj.find("n_prompts");
					    v && v->is_number() && v->as_int() >= 0)
						info.n_prompts = static_cast<uint32_t>(v->as_int());
					if (const auto *v = mj.find("hit10"); v && v->is_number())
						info.hit10 = static_cast<float>(v->as_double());
				}
			}
		}
		out.push_back(std::move(info));
	}

	std::sort(out.begin(), out.end(),
	          [](const LensCandidateInfo &a, const LensCandidateInfo &b) {
			  if (a.hit10 != b.hit10)
				  return a.hit10 > b.hit10;
			  return a.name < b.name;
		  });
	return out;
}

std::string ScopeStore::lenses_dir_for_model(const std::string &model_or_ckpt) const
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (root_dir_.empty())
		return "";
	const std::string canon = resolve_canonical_locked(model_or_ckpt);
	if (canon.empty())
		return "";
	return (fs::path(root_dir_) / "checkpoints" / sanitize_component(canon) / "lenses")
	        .string();
}

int ScopeStore::import_from_metalscope(const std::string &metalscope_home,
                                       const std::string &target_model_or_ckpt,
                                       uint32_t expected_n_layers, uint32_t expected_d_model,
                                       MetalscopeImportReport &report, std::string *err)
{
	report = MetalscopeImportReport{};
	if (metalscope_home.empty() || target_model_or_ckpt.empty() || expected_n_layers == 0u ||
	    expected_d_model == 0u) {
		set_err(err, "invalid import arguments");
		return -EINVAL;
	}

	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(target_model_or_ckpt);
	}

	const fs::path src_root(metalscope_home);
	std::error_code ec;
	if (!fs::exists(src_root, ec) || !fs::is_directory(src_root, ec)) {
		set_err(err, "metalscope home directory does not exist: " + metalscope_home);
		return -ENOENT;
	}

	const fs::path ckpt_base = fs::path(root) / "checkpoints" / sanitize_component(canon);
	fs::create_directories(ckpt_base / "lenses", ec);
	fs::create_directories(ckpt_base / "concepts", ec);

	/* Read-only bounded traversal (depth <= 5) of metalscope_home */
	std::vector<fs::path> lens_dirs;
	std::vector<fs::path> concept_dirs;
	for (auto it = fs::recursive_directory_iterator(
		     src_root, fs::directory_options::skip_permission_denied, ec);
	     !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
		if (it.depth() > 5) {
			it.disable_recursion_pending();
			continue;
		}
		if (!it->is_regular_file(ec))
			continue;
		const std::string fname = it->path().filename().string();
		if (fname == "jlens.safetensors" || fname == "lens.safetensors")
			lens_dirs.push_back(it->path().parent_path());
		else if (fname == "vectors.safetensors")
			concept_dirs.push_back(it->path().parent_path());
	}

	auto copy_if_present = [](const fs::path &src, const fs::path &dst) -> bool {
		std::error_code cec;
		if (!fs::exists(src, cec))
			return true;
		fs::copy_file(src, dst, fs::copy_options::overwrite_existing, cec);
		return !cec;
	};

	std::unordered_set<std::string> seen_lens;
	for (const fs::path &ldir : lens_dirs) {
		if (!seen_lens.insert(ldir.string()).second)
			continue;
		LoadedJlens jl;
		std::string lerr;
		if (jl.load_from_dir(ldir.string(), expected_n_layers, expected_d_model, &lerr) !=
		    0) {
			report.skipped++;
			report.warnings.push_back("skipped lens " + ldir.string() + ": " + lerr);
			continue;
		}
		const std::string safe_name =
			sanitize_component(jl.name.empty() ? ldir.filename().string() : jl.name);
		const fs::path dst_dir = ckpt_base / "lenses" / safe_name;
		fs::create_directories(dst_dir, ec);
		const fs::path src_st = fs::exists(ldir / "jlens.safetensors", ec)
		                                ? (ldir / "jlens.safetensors")
		                                : (ldir / "lens.safetensors");
		if (!copy_if_present(src_st, dst_dir / "jlens.safetensors") ||
		    !copy_if_present(ldir / "meta.json", dst_dir / "meta.json")) {
			report.skipped++;
			report.warnings.push_back("failed to copy lens " + ldir.string());
			continue;
		}
		report.lenses_imported++;
	}

	std::unordered_set<std::string> seen_concepts;
	for (const fs::path &cdir : concept_dirs) {
		if (!seen_concepts.insert(cdir.string()).second)
			continue;
		std::map<std::string, ScopeTensor> tensors;
		std::string terr;
		if (read_scope_safetensors((cdir / "vectors.safetensors").string(), tensors,
		                           &terr) != 0) {
			report.skipped++;
			report.warnings.push_back("skipped concept " + cdir.string() + ": " + terr);
			continue;
		}
		uint32_t valid_layers = 0u;
		bool shape_ok = true;
		for (const auto &[k, t] : tensors) {
			if (k == "layer_norms") {
				if (t.shape.size() != 1u || t.shape[0] != expected_n_layers) {
					shape_ok = false;
					break;
				}
				continue;
			}
			uint32_t l = 0u;
			if (parse_concept_layer_key(k, l)) {
				if (l >= expected_n_layers || t.shape.size() != 1u ||
				    t.shape[0] != expected_d_model) {
					shape_ok = false;
					break;
				}
				valid_layers++;
			}
		}
		if (!shape_ok || valid_layers == 0u) {
			report.skipped++;
			report.warnings.push_back("skipped concept " + cdir.string() +
			                          ": shape mismatch");
			continue;
		}
		const std::string safe_name = sanitize_component(cdir.filename().string());
		const fs::path dst_dir = ckpt_base / "concepts" / safe_name;
		fs::create_directories(dst_dir, ec);
		bool ok = copy_if_present(cdir / "vectors.safetensors",
		                          dst_dir / "vectors.safetensors");
		for (const char *jf :
		     {"profile.json", "calibration.json", "chats.json", "corpus.json"})
			ok = ok && copy_if_present(cdir / jf, dst_dir / jf);
		if (!ok) {
			report.skipped++;
			report.warnings.push_back("failed to copy concept " + cdir.string());
			continue;
		}
		report.concepts_imported++;
	}

	return 0;
}

int ScopeStore::save_learned_lens(const std::string &model_or_ckpt, const std::string &lens_name,
                                  const std::map<std::string, ScopeTensor> &tensors,
                                  const std::string &meta_json, std::string *err)
{
	if (!is_valid_steer_name(lens_name)) {
		set_err(err, "invalid lens name");
		return -EINVAL;
	}
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	if (!ensure_non_symlink_dir_chain(fs::path(root),
	                                  {"checkpoints", safe_ckpt, "lenses", lens_name})) {
		set_err(err, "failed to create safe lens directory");
		return -EIO;
	}
	const fs::path ldir = fs::path(root) / "checkpoints" / safe_ckpt / "lenses" / lens_name;
	std::error_code ec;
	const fs::path jtmp = ldir / "jlens.safetensors.tmp";
	const fs::path jdst = ldir / "jlens.safetensors";
	int rc = write_scope_safetensors(jtmp.string(), tensors, err);
	if (rc != 0)
		return rc;
	fs::rename(jtmp, jdst, ec);
	if (ec) {
		(void)fs::remove(jtmp, ec);
		set_err(err, "failed to commit jlens.safetensors");
		return -EIO;
	}
	if (!meta_json.empty()) {
		rc = write_text_file_atomic(ldir / "meta.json", meta_json, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

std::vector<LensStepTiming> ScopeStore::recent_lens_timings(const std::string &model_id,
                                                            uint32_t window) const
{
	std::vector<LensStepTiming> out;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || model_id.empty())
		return out;

	SqlStmt st;
	if (st.prepare(db_, "SELECT lens_step, decode_tps FROM traces "
	                    "WHERE model_id=?1 AND decode_tps > 0.0 AND lens_step >= -1 "
	                    "ORDER BY created_at DESC LIMIT ?2;") != 0)
		return out;
	sqlite3_bind_text(st.get(), 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 2, std::max<uint32_t>(1u, window) * 4u);

	struct Acc {
		double sum_tps = 0.0;
		uint32_t cnt = 0u;
	};
	std::map<int32_t, Acc> by_step;
	while (sqlite3_step(st.get()) == SQLITE_ROW) {
		const int32_t step = sqlite3_column_int(st.get(), 0);
		const double tps = sqlite3_column_double(st.get(), 1);
		auto &a = by_step[step];
		if (a.cnt < window) {
			a.sum_tps += tps;
			a.cnt++;
		}
	}
	for (const auto &[step, a] : by_step) {
		if (a.cnt > 0u)
			out.push_back(LensStepTiming{step, a.sum_tps / static_cast<double>(a.cnt),
			                             a.cnt});
	}
	return out;
}

int ScopeStore::get_lookup_cache(const std::string &trace_id, uint32_t &ngram_out,
                                 std::string &payload_json_out) const
{
	ngram_out = 0u;
	payload_json_out.clear();
	if (trace_id.empty())
		return -EINVAL;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;

	SqlStmt st;
	if (st.prepare(db_,
	               "SELECT ngram, payload_json FROM lookup_cache WHERE trace_id=?1 LIMIT 1;") !=
	    0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, trace_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_ROW)
		return -ENOENT;
	ngram_out = col_u32_clamped(st.get(), 0);
	payload_json_out = col_text(st.get(), 1);
	return 0;
}

int ScopeStore::put_lookup_cache(const std::string &trace_id, uint32_t ngram,
                                 const std::string &payload_json)
{
	if (trace_id.empty() || payload_json.empty())
		return -EINVAL;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;

	SqlStmt st;
	if (st.prepare(db_,
	               "INSERT INTO lookup_cache(trace_id, ngram, payload_json, created_at) "
	               "VALUES(?1, ?2, ?3, ?4) "
	               "ON CONFLICT(trace_id) DO UPDATE SET ngram=excluded.ngram, "
	               "payload_json=excluded.payload_json, created_at=excluded.created_at;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, trace_id.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 2, static_cast<int64_t>(ngram));
	sqlite3_bind_text(st.get(), 3, payload_json.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 4, now_epoch_sec());
	return (sqlite3_step(st.get()) == SQLITE_DONE) ? 0 : -EIO;
}

int ScopeStore::upsert_job(const ScopeJobRecord &rec, std::string *err)
{
	if (rec.job_id.empty() || rec.kind.empty()) {
		set_err(err, "job_id and kind are required");
		return -EINVAL;
	}
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_) {
		set_err(err, "scope store is not open");
		return -EINVAL;
	}
	const int64_t now = now_epoch_sec();
	const int64_t started = rec.started_at > 0 ? rec.started_at : now;
	const int64_t updated = rec.updated_at > 0 ? rec.updated_at : now;
	SqlStmt st;
	if (st.prepare(db_,
	               "INSERT INTO jobs(job_id, kind, name, model_id, origin, state_json, "
	               "started_at, updated_at, finished_at, outcome) "
	               "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) "
	               "ON CONFLICT(job_id) DO UPDATE SET kind=excluded.kind, name=excluded.name, "
	               "model_id=excluded.model_id, origin=excluded.origin, "
	               "state_json=excluded.state_json, "
	               "updated_at=excluded.updated_at, finished_at=excluded.finished_at, "
	               "outcome=excluded.outcome;") != 0) {
		set_err(err, "failed to prepare jobs upsert");
		return -EIO;
	}
	sqlite3_bind_text(st.get(), 1, rec.job_id.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_text(st.get(), 2, rec.kind.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_text(st.get(), 3, rec.name.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_text(st.get(), 4, rec.model_id.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_text(st.get(), 5, rec.origin.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_text(st.get(), 6, rec.state_json.empty() ? "{}" : rec.state_json.c_str(), -1,
	                  SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 7, started);
	sqlite3_bind_int64(st.get(), 8, updated);
	sqlite3_bind_int64(st.get(), 9, rec.finished_at);
	sqlite3_bind_text(st.get(), 10, rec.outcome.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_DONE) {
		set_err(err, "failed to persist job row");
		return -EIO;
	}
	return 0;
}

int ScopeStore::get_job(const std::string &job_id, ScopeJobRecord &out) const
{
	out = ScopeJobRecord{};
	if (job_id.empty())
		return -EINVAL;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;
	SqlStmt st;
	if (st.prepare(db_, "SELECT job_id, kind, name, model_id, origin, state_json, "
	                    "started_at, updated_at, finished_at, outcome "
	                    "FROM jobs WHERE job_id=?1 LIMIT 1;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, job_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_ROW)
		return -ENOENT;
	out = read_job_row(st.get());
	return 0;
}

std::vector<ScopeJobRecord> ScopeStore::list_recent_jobs(uint32_t limit) const
{
	std::vector<ScopeJobRecord> out;
	if (limit == 0u)
		return out;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return out;
	SqlStmt st;
	if (st.prepare(db_, "SELECT job_id, kind, name, model_id, origin, state_json, "
	                    "started_at, updated_at, finished_at, outcome "
	                    "FROM jobs ORDER BY started_at DESC, rowid DESC LIMIT ?1;") != 0)
		return out;
	sqlite3_bind_int64(st.get(), 1, static_cast<int64_t>(limit));
	while (sqlite3_step(st.get()) == SQLITE_ROW)
		out.push_back(read_job_row(st.get()));
	/* omp-metalscope expects `jobs` oldest-first of the last N. */
	std::reverse(out.begin(), out.end());
	return out;
}

int ScopeStore::mark_job_seen(const std::string &job_id, std::string *err)
{
	if (job_id.empty()) {
		set_err(err, "job_id is required");
		return -EINVAL;
	}
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_) {
		set_err(err, "scope store is not open");
		return -EINVAL;
	}
	SqlStmt sel;
	if (sel.prepare(db_, "SELECT state_json FROM jobs WHERE job_id=?1 LIMIT 1;") != 0) {
		set_err(err, "failed to prepare job lookup");
		return -EIO;
	}
	sqlite3_bind_text(sel.get(), 1, job_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(sel.get()) != SQLITE_ROW) {
		set_err(err, "job not found: " + job_id);
		return -ENOENT;
	}
	const std::string raw = col_text(sel.get(), 0);
	JsonValue st_obj;
	if (json_parse(raw, st_obj) != 0 || !st_obj.is_object())
		st_obj = JsonValue::make_object();
	st_obj["seen"] = JsonValue(true);
	const std::string updated_json = json_stringify(st_obj);

	SqlStmt upd;
	if (upd.prepare(db_, "UPDATE jobs SET state_json=?1, updated_at=?2 WHERE job_id=?3;") !=
	    0) {
		set_err(err, "failed to prepare job seen update");
		return -EIO;
	}
	sqlite3_bind_text(upd.get(), 1, updated_json.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(upd.get(), 2, now_epoch_sec());
	sqlite3_bind_text(upd.get(), 3, job_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(upd.get()) != SQLITE_DONE) {
		set_err(err, "failed to mark job seen");
		return -EIO;
	}
	return 0;
}

int ScopeStore::recover_stale_jobs(int64_t self_pid, std::string *err)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_) {
		set_err(err, "scope store is not open");
		return -EINVAL;
	}
	std::vector<std::pair<std::string, std::string>> running;
	{
		SqlStmt sel;
		if (sel.prepare(db_, "SELECT job_id, state_json FROM jobs WHERE outcome='';") !=
		    0) {
			set_err(err, "failed to query running jobs");
			return -EIO;
		}
		while (sqlite3_step(sel.get()) == SQLITE_ROW)
			running.emplace_back(col_text(sel.get(), 0), col_text(sel.get(), 1));
	}
	const int64_t now = now_epoch_sec();
	for (const auto &[jid, raw] : running) {
		JsonValue st_obj;
		if (json_parse(raw, st_obj) != 0 || !st_obj.is_object())
			st_obj = JsonValue::make_object();
		int64_t owner_pid = 0;
		if (const JsonValue *pv = st_obj.find("pid"); pv && pv->is_int())
			owner_pid = pv->as_int();
		bool alive = false;
		if (owner_pid > 0 && owner_pid != self_pid) {
			if (::kill(static_cast<pid_t>(owner_pid), 0) == 0 || errno == EPERM)
				alive = true;
		}
		if (alive)
			continue;
		st_obj["outcome"] = JsonValue(std::string("interrupted"));
		st_obj["phase"] = JsonValue(std::string("interrupted"));
		st_obj["error"] =
			JsonValue(std::string("interrupted by server restart or process exit"));
		st_obj["updated"] = JsonValue(static_cast<double>(now));
		const std::string patched = json_stringify(st_obj);
		SqlStmt upd;
		if (upd.prepare(db_,
		                "UPDATE jobs SET state_json=?1, updated_at=?2, finished_at=?2, "
		                "outcome='interrupted' WHERE job_id=?3;") == 0) {
			sqlite3_bind_text(upd.get(), 1, patched.c_str(), -1, SQLITE_TRANSIENT);
			sqlite3_bind_int64(upd.get(), 2, now);
			sqlite3_bind_text(upd.get(), 3, jid.c_str(), -1, SQLITE_TRANSIENT);
			(void)sqlite3_step(upd.get());
		}
	}
	return 0;
}

} /* namespace cinder::scope */
