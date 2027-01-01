/*
 * Cinder Scope: scope/store/scope_store_models.cpp
 *
 * Shared ScopeStore path/filesystem/atomic-IO helpers, model registry CRUD,
 * checkpoint linking, and active lens / steering flags.
 */
#include "scope/store/scope_store.h"

#include "scope/store/internal/scope_store_internal.h"

#include <sqlite3.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace cinder::scope
{

namespace fs = std::filesystem;

namespace store_detail
{

std::string sanitize_component(const std::string &raw)
{
	std::string out;
	out.reserve(raw.size());
	for (unsigned char c : raw) {
		if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
		    c == '-' || c == '_' || c == '.') {
			out.push_back(static_cast<char>(c));
		} else {
			out.push_back('_');
		}
	}
	while (!out.empty() && out.front() == '.')
		out.erase(out.begin());
	if (out.empty() || out == "." || out == "..")
		out = "default";
	return out;
}

std::string fnv1a_64_hex(const std::string &s)
{
	uint64_t h = 14695981039346656037ULL;
	for (unsigned char c : s) {
		h ^= static_cast<uint64_t>(c);
		h *= 1099511628211ULL;
	}
	char buf[17];
	std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
	return std::string(buf, 16u);
}

bool is_safe_routing_rel(const std::string &rel)
{
	constexpr const char kPrefix[] = "traces/";
	constexpr size_t kPrefixLen = sizeof(kPrefix) - 1u;
	if (rel.size() <= kPrefixLen || rel.compare(0u, kPrefixLen, kPrefix) != 0)
		return false;
	const std::string name = rel.substr(kPrefixLen);
	if (name.empty() || name == "." || name == "..")
		return false;
	for (char c : name) {
		if (c == '/' || c == '\\' || c == '\0')
			return false;
	}
	return true;
}

ScopeModelRecord hydrate_model_row(sqlite3_stmt *st)
{
	ScopeModelRecord r;
	r.model_id = col_text(st, 0);
	r.checkpoint_id = col_text(st, 1);
	r.n_layers = col_u32_clamped(st, 2);
	r.d_model = col_u32_clamped(st, 3);
	r.n_experts = col_u32_clamped(st, 4);
	r.top_k = col_u32_clamped(st, 5);
	r.hc_mult = std::max<uint32_t>(1u, col_u32_clamped(st, 6));
	r.has_ple = sqlite3_column_int(st, 7) != 0;
	r.linked_to = col_text(st, 8);
	r.active_lens = col_text(st, 9);
	r.active_lens_step = sqlite3_column_int(st, 10);
	r.steer_enabled = sqlite3_column_int(st, 11) != 0;
	r.updated_at = sqlite3_column_int64(st, 12);
	return r;
}

bool parse_concept_layer_key(const std::string &key, uint32_t &layer_out)
{
	if (key.size() <= 6u || key.compare(0u, 6u, "layer_") != 0)
		return false;
	uint64_t acc = 0u;
	for (size_t i = 6u; i < key.size(); i++) {
		const char c = key[i];
		if (c < '0' || c > '9')
			return false;
		acc = acc * 10u + static_cast<uint64_t>(c - '0');
		if (acc > 100000u)
			return false;
	}
	layer_out = static_cast<uint32_t>(acc);
	return true;
}

int write_routing_slab_atomic(const fs::path &path, const std::vector<uint16_t> &ids,
                              const std::vector<uint8_t> &shares, std::string *err)
{
	const fs::path tmp = fs::path(path.string() + ".tmp");
	std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
	if (!ofs) {
		set_err(err, "failed to open routing slab temp file: " + tmp.string());
		return -errno;
	}
	if (!ids.empty()) {
		/* Explicitly emit little-endian u16 values */
		std::vector<uint8_t> le_ids(ids.size() * 2u);
		for (size_t i = 0u; i < ids.size(); i++) {
			le_ids[2u * i] = static_cast<uint8_t>(ids[i] & 0xFFu);
			le_ids[2u * i + 1u] = static_cast<uint8_t>((ids[i] >> 8) & 0xFFu);
		}
		ofs.write(reinterpret_cast<const char *>(le_ids.data()),
		          static_cast<std::streamsize>(le_ids.size()));
	}
	if (!shares.empty()) {
		ofs.write(reinterpret_cast<const char *>(shares.data()),
		          static_cast<std::streamsize>(shares.size()));
	}
	ofs.flush();
	if (!ofs.good()) {
		ofs.close();
		std::error_code ec;
		fs::remove(tmp, ec);
		set_err(err, "failed to write routing slab: " + path.string());
		return -EIO;
	}
	ofs.close();
	std::error_code ec;
	fs::rename(tmp, path, ec);
	if (ec) {
		fs::remove(tmp, ec);
		set_err(err, "failed to rename routing slab into place: " + path.string());
		return -EIO;
	}
	return 0;
}

bool read_small_text_file(const fs::path &p, std::string &out)
{
	out.clear();
	std::error_code ec;
	if (!fs::exists(p, ec) || ec || fs::is_symlink(p, ec) || ec ||
	    !fs::is_regular_file(p, ec) || ec)
		return false;
	std::ifstream ifs(p, std::ios::binary);
	if (!ifs)
		return false;
	std::ostringstream oss;
	oss << ifs.rdbuf();
	if (ifs.bad())
		return false;
	out = oss.str();
	return true;
}

bool is_non_symlink_dir(const fs::path &p)
{
	std::error_code ec;
	if (fs::is_symlink(p, ec) || ec)
		return false;
	return fs::is_directory(p, ec) && !ec;
}

bool path_chain_has_no_symlink(const fs::path &root, const std::vector<std::string> &parts)
{
	fs::path cur = root;
	for (const std::string &part : parts) {
		cur /= part;
		std::error_code ec;
		const fs::file_status st = fs::symlink_status(cur, ec);
		if (ec)
			return false;
		if (st.type() == fs::file_type::symlink)
			return false;
	}
	return true;
}

bool ensure_non_symlink_dir_chain(const fs::path &root, const std::vector<std::string> &parts)
{
	fs::path cur = root;
	for (const std::string &part : parts) {
		cur /= part;
		std::error_code ec;
		const fs::file_status st = fs::symlink_status(cur, ec);
		if (ec) {
			if (ec == std::errc::no_such_file_or_directory) {
				if (!fs::create_directory(cur, ec) && ec)
					return false;
				const fs::file_status st2 = fs::symlink_status(cur, ec);
				if (ec || st2.type() != fs::file_type::directory)
					return false;
			} else {
				return false;
			}
		} else if (st.type() == fs::file_type::symlink ||
		           st.type() != fs::file_type::directory) {
			return false;
		}
	}
	return true;
}

int write_text_file_atomic(const fs::path &dst, const std::string &content, std::string *err)
{
	std::error_code ec;
	const fs::path tmp = dst.string() + ".tmp";
	{
		std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
		if (!ofs) {
			set_err(err, "failed to open " + tmp.string());
			return -EIO;
		}
		ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
		if (!ofs.good()) {
			set_err(err, "failed to flush " + tmp.string());
			return -EIO;
		}
	}
	fs::rename(tmp, dst, ec);
	if (ec) {
		(void)fs::remove(tmp, ec);
		set_err(err, "failed to commit " + dst.string());
		return -EIO;
	}
	return 0;
}

} /* namespace store_detail */

using store_detail::col_text;
using store_detail::exec_sql;
using store_detail::hydrate_model_row;
using store_detail::now_epoch_sec;
using store_detail::sanitize_component;
using store_detail::set_err;
using store_detail::SqlStmt;

std::string ScopeStore::resolve_canonical_locked(const std::string &model_or_ckpt_id) const
{
	if (!db_ || model_or_ckpt_id.empty())
		return model_or_ckpt_id;

	SqlStmt st;
	if (st.prepare(db_, "SELECT checkpoint_id, linked_to FROM models WHERE model_id=?1 OR "
	                    "checkpoint_id=?1 LIMIT 1;") != 0)
		return model_or_ckpt_id;
	sqlite3_bind_text(st.get(), 1, model_or_ckpt_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) == SQLITE_ROW) {
		const std::string ckpt = col_text(st.get(), 0);
		const std::string linked = col_text(st.get(), 1);
		if (!linked.empty())
			return linked;
		if (!ckpt.empty())
			return ckpt;
	}
	return model_or_ckpt_id;
}

std::string ScopeStore::resolve_canonical_checkpoint(const std::string &model_or_ckpt_id) const
{
	std::lock_guard<std::mutex> lk(db_mu_);
	return resolve_canonical_locked(model_or_ckpt_id);
}

int ScopeStore::upsert_model(const ScopeModelRecord &rec, std::string *err)
{
	if (rec.model_id.empty()) {
		set_err(err, "model_id cannot be empty");
		return -EINVAL;
	}
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;

	const std::string ckpt = rec.checkpoint_id.empty() ? rec.model_id : rec.checkpoint_id;
	const int64_t ts = rec.updated_at > 0 ? rec.updated_at : now_epoch_sec();

	SqlStmt st;
	int rc = st.prepare(
		db_,
		"INSERT INTO models(model_id, checkpoint_id, n_layers, d_model, n_experts, top_k, "
		"hc_mult, has_ple, linked_to, active_lens, active_lens_step, steer_enabled, "
		"updated_at) "
		"VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13) "
		"ON CONFLICT(model_id) DO UPDATE SET "
		"checkpoint_id=excluded.checkpoint_id, n_layers=excluded.n_layers, "
		"d_model=excluded.d_model, "
		"n_experts=excluded.n_experts, top_k=excluded.top_k, hc_mult=excluded.hc_mult, "
		"has_ple=excluded.has_ple, updated_at=excluded.updated_at;",
		err);
	if (rc != 0)
		return rc;

	sqlite3_bind_text(st.get(), 1, rec.model_id.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_text(st.get(), 2, ckpt.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 3, rec.n_layers);
	sqlite3_bind_int64(st.get(), 4, rec.d_model);
	sqlite3_bind_int64(st.get(), 5, rec.n_experts);
	sqlite3_bind_int64(st.get(), 6, rec.top_k);
	sqlite3_bind_int64(st.get(), 7, std::max<uint32_t>(1u, rec.hc_mult));
	sqlite3_bind_int(st.get(), 8, rec.has_ple ? 1 : 0);
	sqlite3_bind_text(st.get(), 9, rec.linked_to.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_text(st.get(), 10, rec.active_lens.empty() ? "logit" : rec.active_lens.c_str(),
	                  -1, SQLITE_TRANSIENT);
	sqlite3_bind_int(st.get(), 11, rec.active_lens_step);
	sqlite3_bind_int(st.get(), 12, rec.steer_enabled ? 1 : 0);
	sqlite3_bind_int64(st.get(), 13, ts);

	if (sqlite3_step(st.get()) != SQLITE_DONE) {
		set_err(err, std::string("upsert_model failed: ") + sqlite3_errmsg(db_));
		return -EIO;
	}
	return 0;
}

int ScopeStore::get_model(const std::string &model_id, ScopeModelRecord &out) const
{
	out = ScopeModelRecord{};
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || model_id.empty())
		return -EINVAL;

	SqlStmt st;
	if (st.prepare(db_, "SELECT model_id, checkpoint_id, n_layers, d_model, n_experts, top_k, "
	                    "hc_mult, has_ple, "
	                    "linked_to, active_lens, active_lens_step, steer_enabled, updated_at "
	                    "FROM models WHERE model_id=?1;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_ROW)
		return -ENOENT;

	out = hydrate_model_row(st.get());
	return 0;
}

int ScopeStore::set_model_link(const std::string &model_id, const std::string &target_model_or_ckpt,
                               std::string *err)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || model_id.empty())
		return -EINVAL;

	int rc = exec_sql(db_, "BEGIN IMMEDIATE;", err);
	if (rc != 0)
		return rc;
	auto rollback = [&]() { (void)exec_sql(db_, "ROLLBACK;"); };

	SqlStmt q_self;
	if (q_self.prepare(db_,
	                   "SELECT checkpoint_id, n_layers, d_model FROM models WHERE model_id=?1;",
	                   err) != 0) {
		rollback();
		return -EIO;
	}
	sqlite3_bind_text(q_self.get(), 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(q_self.get()) != SQLITE_ROW) {
		rollback();
		set_err(err, "model not registered: " + model_id);
		return -ENOENT;
	}
	const std::string self_ckpt = col_text(q_self.get(), 0);
	const int64_t self_layers = sqlite3_column_int64(q_self.get(), 1);
	const int64_t self_d = sqlite3_column_int64(q_self.get(), 2);
	q_self.reset_finalize();

	std::string resolved_target;
	if (!target_model_or_ckpt.empty()) {
		SqlStmt q_tgt;
		if (q_tgt.prepare(db_,
		                  "SELECT checkpoint_id, linked_to, n_layers, d_model "
		                  "FROM models WHERE model_id=?1 OR checkpoint_id=?1 LIMIT 1;",
		                  err) != 0) {
			rollback();
			return -EIO;
		}
		sqlite3_bind_text(q_tgt.get(), 1, target_model_or_ckpt.c_str(), -1,
		                  SQLITE_TRANSIENT);
		if (sqlite3_step(q_tgt.get()) != SQLITE_ROW) {
			rollback();
			set_err(err, "link target model not found: " + target_model_or_ckpt);
			return -ENOENT;
		}
		const std::string tgt_ckpt = col_text(q_tgt.get(), 0);
		const std::string tgt_linked = col_text(q_tgt.get(), 1);
		const int64_t tgt_layers = sqlite3_column_int64(q_tgt.get(), 2);
		const int64_t tgt_d = sqlite3_column_int64(q_tgt.get(), 3);
		if (tgt_layers != self_layers || tgt_d != self_d) {
			rollback();
			set_err(err, "link target shape mismatch (n_layers, d_model)");
			return -EINVAL;
		}
		resolved_target = tgt_linked.empty() ? tgt_ckpt : tgt_linked;
		if (resolved_target == self_ckpt)
			resolved_target.clear();
	}

	const int64_t ts = now_epoch_sec();
	{
		SqlStmt upd;
		if (upd.prepare(db_,
		                "UPDATE models SET linked_to=?1, updated_at=?2 WHERE model_id=?3;",
		                err) != 0) {
			rollback();
			return -EIO;
		}
		sqlite3_bind_text(upd.get(), 1, resolved_target.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(upd.get(), 2, ts);
		sqlite3_bind_text(upd.get(), 3, model_id.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(upd.get()) != SQLITE_DONE) {
			rollback();
			set_err(err,
			        std::string("failed to update model link: ") + sqlite3_errmsg(db_));
			return -EIO;
		}
	}

	/* Re-point any followers previously linked to self_ckpt so links stay flat (<= 1 hop) and acyclic. */
	if (!resolved_target.empty() && !self_ckpt.empty()) {
		SqlStmt repoint;
		if (repoint.prepare(
			    db_,
			    "UPDATE models "
			    "SET linked_to = CASE WHEN checkpoint_id=?1 THEN '' ELSE ?1 END, "
			    "    updated_at = ?2 "
			    "WHERE linked_to=?3;",
			    err) != 0) {
			rollback();
			return -EIO;
		}
		sqlite3_bind_text(repoint.get(), 1, resolved_target.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(repoint.get(), 2, ts);
		sqlite3_bind_text(repoint.get(), 3, self_ckpt.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(repoint.get()) != SQLITE_DONE) {
			rollback();
			set_err(err, std::string("failed to repoint linked followers: ") +
			                     sqlite3_errmsg(db_));
			return -EIO;
		}
	}

	rc = exec_sql(db_, "COMMIT;", err);
	if (rc != 0) {
		rollback();
		return rc;
	}
	return 0;
}

std::vector<ScopeModelRecord> ScopeStore::list_link_candidates(const std::string &model_id) const
{
	std::vector<ScopeModelRecord> out;
	ScopeModelRecord self;
	if (get_model(model_id, self) != 0)
		return out;

	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return out;
	SqlStmt st;
	if (st.prepare(db_, "SELECT model_id, checkpoint_id, n_layers, d_model, n_experts, top_k, "
	                    "hc_mult, has_ple, "
	                    "linked_to, active_lens, active_lens_step, steer_enabled, updated_at "
	                    "FROM models WHERE model_id!=?1 AND n_layers=?2 AND d_model=?3 "
	                    "ORDER BY updated_at DESC;") != 0)
		return out;
	sqlite3_bind_text(st.get(), 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 2, self.n_layers);
	sqlite3_bind_int64(st.get(), 3, self.d_model);
	while (sqlite3_step(st.get()) == SQLITE_ROW) {
		out.push_back(hydrate_model_row(st.get()));
	}
	return out;
}

int ScopeStore::set_active_lens(const std::string &model_id, const std::string &lens_name,
                                int32_t lens_step)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || model_id.empty())
		return -EINVAL;
	SqlStmt st;
	if (st.prepare(db_, "UPDATE models SET active_lens=?1, active_lens_step=?2, updated_at=?3 "
	                    "WHERE model_id=?4;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, lens_name.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int(st.get(), 2, lens_step);
	sqlite3_bind_int64(st.get(), 3, now_epoch_sec());
	sqlite3_bind_text(st.get(), 4, model_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_DONE)
		return -EIO;
	return sqlite3_changes(db_) > 0 ? 0 : -ENOENT;
}

int ScopeStore::set_steer_enabled(const std::string &model_id, bool enabled)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || model_id.empty())
		return -EINVAL;
	SqlStmt st;
	if (st.prepare(db_,
	               "UPDATE models SET steer_enabled=?1, updated_at=?2 WHERE model_id=?3;") != 0)
		return -EIO;
	sqlite3_bind_int(st.get(), 1, enabled ? 1 : 0);
	sqlite3_bind_int64(st.get(), 2, now_epoch_sec());
	sqlite3_bind_text(st.get(), 3, model_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_DONE)
		return -EIO;
	return sqlite3_changes(db_) > 0 ? 0 : -ENOENT;
}

std::string ScopeStore::checkpoint_dir(const std::string &model_or_ckpt) const
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (root_dir_.empty())
		return "";
	const std::string canon = resolve_canonical_locked(model_or_ckpt);
	if (canon.empty())
		return "";
	return (fs::path(root_dir_) / "checkpoints" / sanitize_component(canon)).string();
}

} /* namespace cinder::scope */
