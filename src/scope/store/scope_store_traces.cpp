/*
 * Cinder Scope: scope/store/scope_store_traces.cpp
 *
 * Trace persistence, binary MoE routing slabs, trace queries/deletion,
 * and recent lens decode-tps timings.
 */
#include "scope/store/scope_store.h"

#include "scope/store/internal/scope_store_internal.h"
#include "base/json.h"

#include <sqlite3.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace cinder::scope
{

namespace fs = std::filesystem;

using store_detail::checked_mul_size;
using store_detail::col_i32_blob;
using store_detail::col_text;
using store_detail::col_u32_clamped;
using store_detail::exec_sql;
using store_detail::fnv1a_64_hex;
using store_detail::is_safe_routing_rel;
using store_detail::kGridMinSampleTokens;
using store_detail::kTopTokenExpertRank;
using store_detail::now_epoch_sec;
using store_detail::sanitize_component;
using store_detail::set_err;
using store_detail::SqlStmt;
using store_detail::write_routing_slab_atomic;

bool ScopeStore::enqueue_trace(ScopeTraceWrite trace)
{
	std::lock_guard<std::mutex> lk(q_mu_);
	if (writer_stop_ || !writer_thread_.joinable() || write_q_.size() >= kMaxPendingWrites)
		return false;
	write_q_.push_back(std::move(trace));
	q_cv_.notify_one();
	return true;
}

int ScopeStore::write_trace_sync(const ScopeTraceWrite &trace, std::string *err)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_) {
		set_err(err, "scope store is not open");
		return -EINVAL;
	}
	return persist_trace_locked(trace, err);
}

int ScopeStore::persist_trace_locked(const ScopeTraceWrite &trace, std::string *err)
{
	if (!db_ || trace.trace_id.empty()) {
		set_err(err, "invalid trace write");
		return -EINVAL;
	}

	const std::string raw_ckpt =
		trace.checkpoint_id.empty() ? trace.model_id : trace.checkpoint_id;
	const std::string canon_ckpt = resolve_canonical_locked(raw_ckpt);
	const uint32_t reply_count = static_cast<uint32_t>(trace.reply_tokens.size());
	size_t per_tok = 0u;
	size_t expected_entries = 0u;
	const bool has_routing =
		(trace.n_moe_layers > 0u && trace.expert_k > 0u && reply_count > 0u &&
	         checked_mul_size(static_cast<size_t>(trace.n_moe_layers),
	                          static_cast<size_t>(trace.expert_k), per_tok) &&
	         checked_mul_size(static_cast<size_t>(reply_count), per_tok, expected_entries) &&
	         trace.routing_ids.size() == expected_entries &&
	         trace.routing_shares.size() == expected_entries);

	std::string routing_rel;
	fs::path routing_full_path;
	if (has_routing) {
		const std::string safe_id = sanitize_component(trace.trace_id);
		routing_rel =
			"traces/" + safe_id + "_" + fnv1a_64_hex(trace.trace_id) + ".routing.bin";
		routing_full_path = fs::path(root_dir_) / routing_rel;
	}

	int rc = exec_sql(db_, "BEGIN IMMEDIATE;", err);
	if (rc != 0)
		return rc;

	bool slab_written = false;
	auto rollback = [&]() {
		(void)exec_sql(db_, "ROLLBACK;");
		if (slab_written) {
			std::error_code ec;
			fs::remove(routing_full_path, ec);
			slab_written = false;
		}
	};

	{
		SqlStmt ins;
		rc = ins.prepare(
			db_,
			"INSERT INTO traces("
			"trace_id, rid, client_id, model_id, checkpoint_id, created_at, "
			"prompt_tokens, reply_tokens, reply_count, capped_at, steer_label, "
			"edit_of, edit_at, routing_file, n_moe_layers, expert_k, lens_step, "
			"decode_tps) "
			"VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18);",
			err);
		if (rc != 0) {
			rollback();
			return rc;
		}
		const std::string rid = trace.rid.empty() ? trace.trace_id : trace.rid;
		sqlite3_bind_text(ins.get(), 1, trace.trace_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(ins.get(), 2, rid.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(ins.get(), 3, trace.client_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(ins.get(), 4, trace.model_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(ins.get(), 5, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(ins.get(), 6, now_epoch_sec());
		if (!trace.prompt_tokens.empty()) {
			sqlite3_bind_blob(
				ins.get(), 7, trace.prompt_tokens.data(),
				static_cast<int>(trace.prompt_tokens.size() * sizeof(int32_t)),
				SQLITE_TRANSIENT);
		} else {
			sqlite3_bind_null(ins.get(), 7);
		}
		if (!trace.reply_tokens.empty()) {
			sqlite3_bind_blob(
				ins.get(), 8, trace.reply_tokens.data(),
				static_cast<int>(trace.reply_tokens.size() * sizeof(int32_t)),
				SQLITE_TRANSIENT);
		} else {
			sqlite3_bind_null(ins.get(), 8);
		}
		sqlite3_bind_int64(ins.get(), 9, reply_count);
		sqlite3_bind_int(ins.get(), 10, trace.capped_at);
		sqlite3_bind_text(ins.get(), 11, trace.steer_label.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(ins.get(), 12, trace.edit_of.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int(ins.get(), 13, trace.edit_at);
		sqlite3_bind_text(ins.get(), 14, routing_rel.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(ins.get(), 15, trace.n_moe_layers);
		sqlite3_bind_int64(ins.get(), 16, trace.expert_k);
		sqlite3_bind_int(ins.get(), 17, trace.lens_step);
		sqlite3_bind_double(ins.get(), 18, trace.decode_tps);

		const int step_rc = sqlite3_step(ins.get());
		if (step_rc != SQLITE_DONE) {
			const int base_rc = step_rc & 0xFF;
			const std::string msg = sqlite3_errmsg(db_);
			rollback();
			if (base_rc == SQLITE_CONSTRAINT) {
				set_err(err, "duplicate trace_id or rid: " + trace.trace_id);
				return -EEXIST;
			}
			set_err(err, std::string("failed to insert trace: ") + msg);
			return -EIO;
		}
	}

	if (has_routing) {
		rc = write_routing_slab_atomic(routing_full_path, trace.routing_ids,
		                               trace.routing_shares, err);
		if (rc != 0) {
			rollback();
			return rc;
		}
		slab_written = true;
	}
	uint32_t max_expert_seen = 0u;
	if (has_routing) {
		std::vector<std::string> sessions;
		sessions.emplace_back(""); /* global tally */
		if (!trace.client_id.empty())
			sessions.push_back(trace.client_id);

		/* Aggregate deltas in memory first so SQLite updates are minimal and fast. */
		struct ExpDelta {
			uint64_t n_tokens = 0u;
			double weight_sum = 0.0;
		};
		std::map<int32_t, uint64_t> tok_deltas;
		std::map<std::pair<uint32_t, uint32_t>, ExpDelta> exp_deltas;
		std::map<std::tuple<uint32_t, uint32_t, int32_t>, uint64_t> exp_tok_deltas;
		std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint64_t> cooccur_deltas;

		std::vector<std::pair<uint32_t, uint8_t>> active;
		active.reserve(trace.expert_k);

		for (uint32_t t = 0u; t < reply_count; t++) {
			const int32_t tid = trace.reply_tokens[t];
			tok_deltas[tid]++;
			for (uint32_t l = 0u; l < trace.n_moe_layers; l++) {
				active.clear();
				const size_t base =
					(static_cast<size_t>(t) * trace.n_moe_layers + l) *
					trace.expert_k;
				for (uint32_t k = 0u; k < trace.expert_k; k++) {
					const uint8_t w = trace.routing_shares[base + k];
					if (w == 0u)
						continue;
					const uint32_t eid = trace.routing_ids[base + k];
					max_expert_seen = std::max(max_expert_seen, eid);
					active.emplace_back(eid, w);
				}
				if (active.empty())
					continue;
				std::sort(active.begin(), active.end(),
				          [](const auto &a, const auto &b) {
						  return a.second != b.second ? a.second > b.second
					                                      : a.first < b.first;
					  });
				for (size_t i = 0u; i < active.size(); i++) {
					auto &ed = exp_deltas[{l, active[i].first}];
					ed.n_tokens++;
					ed.weight_sum +=
						static_cast<double>(active[i].second) / 255.0;
					if (i < kTopTokenExpertRank)
						exp_tok_deltas[{l, active[i].first, tid}]++;
					for (size_t j = i + 1u; j < active.size(); j++) {
						const uint32_t e1 =
							std::min(active[i].first, active[j].first);
						const uint32_t e2 =
							std::max(active[i].first, active[j].first);
						if (e1 != e2)
							cooccur_deltas[{l, e1, e2}]++;
					}
				}
			}
		}

		SqlStmt st_tok, st_exp, st_etok, st_co;
		if (st_tok.prepare(
			    db_,
			    "INSERT INTO token_totals(checkpoint_id, session_id, token_id, count) "
			    "VALUES(?1,?2,?3,?4) "
			    "ON CONFLICT(checkpoint_id, session_id, token_id) DO UPDATE SET "
			    "count=count+excluded.count;",
			    err) != 0 ||
		    st_exp.prepare(db_,
		                   "INSERT INTO expert_totals(checkpoint_id, session_id, layer, "
		                   "expert_id, n_tokens, weight_sum) "
		                   "VALUES(?1,?2,?3,?4,?5,?6) "
		                   "ON CONFLICT(checkpoint_id, session_id, layer, expert_id) DO "
		                   "UPDATE SET "
		                   "n_tokens=n_tokens+excluded.n_tokens, "
		                   "weight_sum=weight_sum+excluded.weight_sum;",
		                   err) != 0 ||
		    st_etok.prepare(db_,
		                    "INSERT INTO expert_tokens(checkpoint_id, session_id, layer, "
		                    "expert_id, token_id, count) "
		                    "VALUES(?1,?2,?3,?4,?5,?6) "
		                    "ON CONFLICT(checkpoint_id, session_id, layer, expert_id, "
		                    "token_id) DO UPDATE SET "
		                    "count=count+excluded.count;",
		                    err) != 0 ||
		    st_co.prepare(
			    db_,
			    "INSERT INTO expert_cooccur(checkpoint_id, session_id, layer, e1, e2, "
			    "count) "
			    "VALUES(?1,?2,?3,?4,?5,?6) "
			    "ON CONFLICT(checkpoint_id, session_id, layer, e1, e2) DO UPDATE SET "
			    "count=count+excluded.count;",
			    err) != 0) {
			rollback();
			return -EIO;
		}

		for (const auto &sess : sessions) {
			for (const auto &[tid, cnt] : tok_deltas) {
				st_tok.reset();
				sqlite3_bind_text(st_tok.get(), 1, canon_ckpt.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_text(st_tok.get(), 2, sess.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_int(st_tok.get(), 3, tid);
				sqlite3_bind_int64(st_tok.get(), 4, static_cast<int64_t>(cnt));
				if (sqlite3_step(st_tok.get()) != SQLITE_DONE) {
					rollback();
					return -EIO;
				}
			}
			for (const auto &[key, ed] : exp_deltas) {
				st_exp.reset();
				sqlite3_bind_text(st_exp.get(), 1, canon_ckpt.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_text(st_exp.get(), 2, sess.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_int64(st_exp.get(), 3, key.first);
				sqlite3_bind_int64(st_exp.get(), 4, key.second);
				sqlite3_bind_int64(st_exp.get(), 5,
				                   static_cast<int64_t>(ed.n_tokens));
				sqlite3_bind_double(st_exp.get(), 6, ed.weight_sum);
				if (sqlite3_step(st_exp.get()) != SQLITE_DONE) {
					rollback();
					return -EIO;
				}
			}
			for (const auto &[key, cnt] : exp_tok_deltas) {
				st_etok.reset();
				sqlite3_bind_text(st_etok.get(), 1, canon_ckpt.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_text(st_etok.get(), 2, sess.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_int64(st_etok.get(), 3, std::get<0>(key));
				sqlite3_bind_int64(st_etok.get(), 4, std::get<1>(key));
				sqlite3_bind_int(st_etok.get(), 5, std::get<2>(key));
				sqlite3_bind_int64(st_etok.get(), 6, static_cast<int64_t>(cnt));
				if (sqlite3_step(st_etok.get()) != SQLITE_DONE) {
					rollback();
					return -EIO;
				}
			}
			for (const auto &[key, cnt] : cooccur_deltas) {
				st_co.reset();
				sqlite3_bind_text(st_co.get(), 1, canon_ckpt.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_text(st_co.get(), 2, sess.c_str(), -1,
				                  SQLITE_TRANSIENT);
				sqlite3_bind_int64(st_co.get(), 3, std::get<0>(key));
				sqlite3_bind_int64(st_co.get(), 4, std::get<1>(key));
				sqlite3_bind_int64(st_co.get(), 5, std::get<2>(key));
				sqlite3_bind_int64(st_co.get(), 6, static_cast<int64_t>(cnt));
				if (sqlite3_step(st_co.get()) != SQLITE_DONE) {
					rollback();
					return -EIO;
				}
			}
		}
	}

	rc = exec_sql(db_, "COMMIT;", err);
	if (rc != 0) {
		rollback();
		return rc;
	}

	/* Auto-recompute 2D expert grids once total tokens cross doubling thresholds. */
	if (has_routing) {
		uint32_t num_experts = max_expert_seen + 1u;
		SqlStmt qm;
		if (qm.prepare(db_, "SELECT n_experts FROM models WHERE checkpoint_id=?1 OR "
		                    "model_id=?2 LIMIT 1;") == 0) {
			sqlite3_bind_text(qm.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
			sqlite3_bind_text(qm.get(), 2, trace.model_id.c_str(), -1,
			                  SQLITE_TRANSIENT);
			if (sqlite3_step(qm.get()) == SQLITE_ROW) {
				const uint32_t model_e = col_u32_clamped(qm.get(), 0);
				if (model_e > num_experts)
					num_experts = model_e;
			}
		}

		SqlStmt qtot, qgrid;
		if (qtot.prepare(db_, "SELECT COALESCE(SUM(count), 0) FROM token_totals WHERE "
		                      "checkpoint_id=?1 AND session_id='';") == 0 &&
		    qgrid.prepare(db_, "SELECT sample_tokens, pos_json FROM expert_grids WHERE "
		                       "checkpoint_id=?1 AND layer=?2;") == 0) {
			sqlite3_bind_text(qtot.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
			uint64_t total_toks = 0u;
			if (sqlite3_step(qtot.get()) == SQLITE_ROW)
				total_toks = static_cast<uint64_t>(
					std::max<int64_t>(0, sqlite3_column_int64(qtot.get(), 0)));
			if (total_toks >= kGridMinSampleTokens) {
				std::vector<uint32_t> layers_to_update;
				for (uint32_t l = 0u; l < trace.n_moe_layers; l++) {
					qgrid.reset();
					sqlite3_bind_text(qgrid.get(), 1, canon_ckpt.c_str(), -1,
					                  SQLITE_TRANSIENT);
					sqlite3_bind_int64(qgrid.get(), 2, l);
					uint64_t prev_sample = 0u;
					size_t prev_experts = 0u;
					if (sqlite3_step(qgrid.get()) == SQLITE_ROW) {
						prev_sample =
							static_cast<uint64_t>(std::max<int64_t>(
								0, sqlite3_column_int64(qgrid.get(),
						                                        0)));
						JsonValue pj;
						if (json_parse(col_text(qgrid.get(), 1), pj) == 0 &&
						    pj.is_array())
							prev_experts = pj.as_array().size();
					}
					if (prev_sample == 0u || total_toks >= prev_sample * 2u ||
					    prev_experts != num_experts) {
						layers_to_update.push_back(l);
					}
				}
				if (!layers_to_update.empty() &&
				    exec_sql(db_, "BEGIN IMMEDIATE;") == 0) {
					bool grid_ok = true;
					for (uint32_t l : layers_to_update) {
						ExpertGridResult ignored;
						if (recompute_expert_grid_locked(
							    canon_ckpt, l, num_experts, ignored,
							    nullptr) != 0) {
							grid_ok = false;
							break;
						}
					}
					if (!grid_ok || exec_sql(db_, "COMMIT;") != 0)
						(void)exec_sql(db_, "ROLLBACK;");
				}
			}
		}
	}

	return 0;
}

int ScopeStore::get_trace(const std::string &trace_id_or_rid, ScopeTraceRecord &out) const
{
	out = ScopeTraceRecord{};
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || trace_id_or_rid.empty())
		return -EINVAL;

	SqlStmt st;
	if (st.prepare(
		    db_,
		    "SELECT trace_id, rid, client_id, model_id, checkpoint_id, created_at, "
		    "prompt_tokens, reply_tokens, reply_count, capped_at, steer_label, "
		    "edit_of, edit_at, routing_file, n_moe_layers, expert_k, lens_step, decode_tps "
		    "FROM traces WHERE trace_id=?1 OR rid=?1 LIMIT 1;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, trace_id_or_rid.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_ROW)
		return -ENOENT;

	out.trace_id = col_text(st.get(), 0);
	out.rid = col_text(st.get(), 1);
	out.client_id = col_text(st.get(), 2);
	out.model_id = col_text(st.get(), 3);
	out.checkpoint_id = col_text(st.get(), 4);
	out.created_at = sqlite3_column_int64(st.get(), 5);
	out.prompt_tokens = col_i32_blob(st.get(), 6);
	out.reply_tokens = col_i32_blob(st.get(), 7);
	out.reply_count = col_u32_clamped(st.get(), 8);
	out.capped_at = sqlite3_column_int(st.get(), 9);
	out.steer_label = col_text(st.get(), 10);
	out.edit_of = col_text(st.get(), 11);
	out.edit_at = sqlite3_column_int(st.get(), 12);
	out.routing_file = col_text(st.get(), 13);
	out.n_moe_layers = col_u32_clamped(st.get(), 14);
	out.expert_k = col_u32_clamped(st.get(), 15);
	out.prompt_count = static_cast<uint32_t>(out.prompt_tokens.size());
	out.lens_step = sqlite3_column_int(st.get(), 16);
	out.decode_tps = sqlite3_column_double(st.get(), 17);
	return 0;
}

std::vector<ScopeTraceRecord> ScopeStore::list_traces(const std::string &model_id,
                                                      uint32_t limit) const
{
	std::vector<ScopeTraceRecord> out;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return out;

	SqlStmt st;
	const char *sql =
		model_id.empty()
			? "SELECT trace_id, rid, client_id, model_id, checkpoint_id, created_at, "
			  "reply_count, capped_at, steer_label, edit_of, edit_at, routing_file, "
			  "n_moe_layers, expert_k, lens_step, decode_tps, "
			  "COALESCE(LENGTH(prompt_tokens), 0) / 4 "
			  "FROM traces ORDER BY created_at DESC LIMIT ?1;"
			: "SELECT trace_id, rid, client_id, model_id, checkpoint_id, created_at, "
			  "reply_count, capped_at, steer_label, edit_of, edit_at, routing_file, "
			  "n_moe_layers, expert_k, lens_step, decode_tps, "
			  "COALESCE(LENGTH(prompt_tokens), 0) / 4 "
			  "FROM traces WHERE model_id=?1 ORDER BY created_at DESC LIMIT ?2;";
	if (st.prepare(db_, sql) != 0)
		return out;
	if (model_id.empty()) {
		sqlite3_bind_int64(st.get(), 1, std::max<uint32_t>(1u, limit));
	} else {
		sqlite3_bind_text(st.get(), 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 2, std::max<uint32_t>(1u, limit));
	}
	while (sqlite3_step(st.get()) == SQLITE_ROW) {
		ScopeTraceRecord r;
		r.trace_id = col_text(st.get(), 0);
		r.rid = col_text(st.get(), 1);
		r.client_id = col_text(st.get(), 2);
		r.model_id = col_text(st.get(), 3);
		r.checkpoint_id = col_text(st.get(), 4);
		r.created_at = sqlite3_column_int64(st.get(), 5);
		r.reply_count = col_u32_clamped(st.get(), 6);
		r.capped_at = sqlite3_column_int(st.get(), 7);
		r.steer_label = col_text(st.get(), 8);
		r.edit_of = col_text(st.get(), 9);
		r.edit_at = sqlite3_column_int(st.get(), 10);
		r.routing_file = col_text(st.get(), 11);
		r.n_moe_layers = col_u32_clamped(st.get(), 12);
		r.expert_k = col_u32_clamped(st.get(), 13);
		r.lens_step = sqlite3_column_int(st.get(), 14);
		r.decode_tps = sqlite3_column_double(st.get(), 15);
		r.prompt_count = col_u32_clamped(st.get(), 16);
		out.push_back(std::move(r));
	}
	return out;
}

int ScopeStore::delete_trace(const std::string &trace_id_or_rid, std::string *err)
{
	if (trace_id_or_rid.empty()) {
		set_err(err, "trace id is empty");
		return -EINVAL;
	}
	std::string root;
	std::string trace_id;
	std::string routing_file;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (!db_) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		SqlStmt sel;
		if (sel.prepare(db_,
		                "SELECT trace_id, routing_file FROM traces WHERE trace_id=?1 OR "
		                "rid=?1 LIMIT 1;",
		                err) != 0)
			return -EIO;
		sqlite3_bind_text(sel.get(), 1, trace_id_or_rid.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(sel.get()) != SQLITE_ROW) {
			set_err(err, "trace not found: " + trace_id_or_rid);
			return -ENOENT;
		}
		trace_id = col_text(sel.get(), 0);
		routing_file = col_text(sel.get(), 1);
		root = root_dir_;

		SqlStmt del;
		if (del.prepare(db_, "DELETE FROM traces WHERE trace_id=?1;", err) != 0)
			return -EIO;
		sqlite3_bind_text(del.get(), 1, trace_id.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(del.get()) != SQLITE_DONE) {
			set_err(err, std::string("failed to delete trace: ") + sqlite3_errmsg(db_));
			return -EIO;
		}
		if (sqlite3_changes(db_) == 0) {
			set_err(err, "trace not found: " + trace_id_or_rid);
			return -ENOENT;
		}
	}

	if (!root.empty() && !routing_file.empty() && is_safe_routing_rel(routing_file)) {
		const fs::path traces_dir = fs::path(root) / "traces";
		const fs::path full_path = fs::path(root) / routing_file;
		std::error_code ec;
		const bool dir_sym = fs::is_symlink(traces_dir, ec);
		if (!ec && !dir_sym) {
			const bool file_sym = fs::is_symlink(full_path, ec);
			if (!ec && !file_sym)
				(void)fs::remove(full_path, ec);
		}
	}
	return 0;
}

int ScopeStore::read_trace_routing(const std::string &trace_id_or_rid, uint32_t max_tokens,
                                   TraceRoutingSlice &out) const
{
	out = TraceRoutingSlice{};
	std::string root;
	std::string routing_file;
	uint32_t reply_count = 0u;
	uint32_t n_moe_layers = 0u;
	uint32_t expert_k = 0u;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (!db_ || trace_id_or_rid.empty())
			return -EINVAL;
		SqlStmt st;
		if (st.prepare(db_, "SELECT reply_count, routing_file, n_moe_layers, expert_k "
		                    "FROM traces WHERE trace_id=?1 OR rid=?1 LIMIT 1;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, trace_id_or_rid.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(st.get()) != SQLITE_ROW)
			return -ENOENT;
		reply_count = col_u32_clamped(st.get(), 0);
		routing_file = col_text(st.get(), 1);
		n_moe_layers = col_u32_clamped(st.get(), 2);
		expert_k = col_u32_clamped(st.get(), 3);
		root = root_dir_;
	}

	if (routing_file.empty() || n_moe_layers == 0u || expert_k == 0u || reply_count == 0u)
		return -ENOENT;
	if (root.empty() || !is_safe_routing_rel(routing_file))
		return -EINVAL;

	size_t per_tok = 0u;
	size_t total_entries = 0u;
	size_t ids_total_sz = 0u;
	size_t expected_sz = 0u;
	if (!checked_mul_size(static_cast<size_t>(n_moe_layers), static_cast<size_t>(expert_k),
	                      per_tok) ||
	    !checked_mul_size(static_cast<size_t>(reply_count), per_tok, total_entries) ||
	    !checked_mul_size(total_entries, 2u, ids_total_sz) ||
	    !checked_mul_size(total_entries, 3u, expected_sz) ||
	    expected_sz > static_cast<size_t>(std::numeric_limits<std::streamoff>::max()))
		return -EINVAL;

	const fs::path full_path = fs::path(root) / routing_file;
	std::error_code ec;
	if (fs::is_symlink(full_path, ec))
		return -EINVAL;

	std::ifstream ifs(full_path, std::ios::binary | std::ios::ate);
	if (!ifs)
		return -ENOENT;

	const std::streamoff fsz = ifs.tellg();
	if (fsz < 0 || static_cast<size_t>(fsz) != expected_sz)
		return -EINVAL;

	const uint32_t want_n =
		(max_tokens == 0u || max_tokens >= reply_count) ? reply_count : max_tokens;
	const uint32_t start = reply_count - want_n;
	const size_t slice_entries = static_cast<size_t>(want_n) * per_tok;
	const size_t start_entries = static_cast<size_t>(start) * per_tok;

	std::vector<uint8_t> raw_ids(slice_entries * 2u);
	std::vector<uint8_t> raw_shares(slice_entries);

	ifs.seekg(static_cast<std::streamoff>(start_entries * 2u), std::ios::beg);
	if (!ifs.read(reinterpret_cast<char *>(raw_ids.data()),
	              static_cast<std::streamsize>(raw_ids.size())))
		return -EIO;
	ifs.seekg(static_cast<std::streamoff>(ids_total_sz + start_entries), std::ios::beg);
	if (!ifs.read(reinterpret_cast<char *>(raw_shares.data()),
	              static_cast<std::streamsize>(raw_shares.size())))
		return -EIO;

	out.start = start;
	out.n = want_n;
	out.L = n_moe_layers;
	out.k = expert_k;
	out.ids.resize(slice_entries);
	for (size_t i = 0u; i < slice_entries; i++) {
		out.ids[i] =
			static_cast<uint16_t>(raw_ids[2u * i]) |
			static_cast<uint16_t>(static_cast<uint16_t>(raw_ids[2u * i + 1u]) << 8);
	}
	out.shares = std::move(raw_shares);
	return 0;
}

} /* namespace cinder::scope */
