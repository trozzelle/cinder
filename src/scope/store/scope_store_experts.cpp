/*
 * Cinder Scope: scope/store/scope_store_experts.cpp
 *
 * MoE expert specialist/detail lift analytics and Accelerate spectral
 * 2D co-occurrence grid layout computation and caching.
 */
#include "scope/store/scope_store.h"

#include "scope/store/internal/scope_store_internal.h"
#include "base/json.h"

#include <sqlite3.h>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder::scope
{

namespace
{

using store_detail::col_text;
using store_detail::col_u32_clamped;
using store_detail::kDefaultMinTokensAll;
using store_detail::kDefaultMinTokensSession;
using store_detail::kMaxDetailOverlaps;
using store_detail::kMaxDetailTopTokens;
using store_detail::kMaxSpecialistTopTokens;
using store_detail::now_epoch_sec;
using store_detail::set_err;
using store_detail::SqlStmt;

bool compute_spectral_2d_coords(uint32_t E, const std::vector<double> &sim, std::vector<double> &cx,
                                std::vector<double> &cy)
{
	cx.assign(E, 0.0);
	cy.assign(E, 0.0);
	if (E < 3u || sim.size() != static_cast<size_t>(E) * E)
		return false;

	bool any_nonzero = false;
	for (double v : sim) {
		if (v > 0.0) {
			any_nonzero = true;
			break;
		}
	}
	if (!any_nonzero)
		return false;

#ifdef __APPLE__
	std::vector<double> a = sim; /* symmetric: row-major == col-major */
	char jobz = 'V';
	char range = 'I';
	char uplo = 'U';
	__LAPACK_int n = static_cast<__LAPACK_int>(E);
	__LAPACK_int lda = n;
	double vl = 0.0, vu = 0.0;
	__LAPACK_int il = n - 1; /* 2nd largest eigenvalue (1-based) */
	__LAPACK_int iu = n;     /* largest eigenvalue */
	double abstol = 1e-10;
	__LAPACK_int m = 0;
	std::vector<double> w(E, 0.0);
	std::vector<double> z(static_cast<size_t>(E) * 2u, 0.0);
	__LAPACK_int ldz = n;
	std::vector<__LAPACK_int> isuppz(static_cast<size_t>(2u) * E, 0);

	double work_q = 0.0;
	__LAPACK_int iwork_q = 0;
	__LAPACK_int lwork = -1;
	__LAPACK_int liwork = -1;
	__LAPACK_int info = 0;

	dsyevr_(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(),
	        z.data(), &ldz, isuppz.data(), &work_q, &lwork, &iwork_q, &liwork, &info);
	if (info != 0)
		return false;

	lwork = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(work_q));
	liwork = std::max<__LAPACK_int>(1, iwork_q);
	std::vector<double> work(static_cast<size_t>(lwork), 0.0);
	std::vector<__LAPACK_int> iwork(static_cast<size_t>(liwork), 0);

	dsyevr_(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(),
	        z.data(), &ldz, isuppz.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
	if (info != 0 || m < 2)
		return false;

	/* z column 1 is largest eigenvector, column 0 is 2nd largest. */
	for (uint32_t e = 0u; e < E; e++) {
		cx[e] = z[static_cast<size_t>(E) + e];
		cy[e] = z[e];
	}
	return true;
#else
	return false;
#endif
}

std::vector<uint32_t> assign_grid_cells(uint32_t E, uint32_t cols, uint32_t rows,
                                        const std::vector<double> &cx,
                                        const std::vector<double> &cy,
                                        const std::vector<uint64_t> &activity)
{
	std::vector<uint32_t> pos(E, 0u);
	if (E == 0u || cols == 0u || rows == 0u)
		return pos;

	double min_x = cx[0], max_x = cx[0];
	double min_y = cy[0], max_y = cy[0];
	for (uint32_t e = 1u; e < E; e++) {
		min_x = std::min(min_x, cx[e]);
		max_x = std::max(max_x, cx[e]);
		min_y = std::min(min_y, cy[e]);
		max_y = std::max(max_y, cy[e]);
	}
	const double span_x = (max_x > min_x) ? (max_x - min_x) : 1.0;
	const double span_y = (max_y > min_y) ? (max_y - min_y) : 1.0;

	std::vector<uint32_t> order(E);
	std::iota(order.begin(), order.end(), 0u);
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
		if (activity[a] != activity[b])
			return activity[a] > activity[b];
		return a < b;
	});

	const size_t n_cells = static_cast<size_t>(cols) * rows;
	std::vector<uint8_t> used(n_cells, 0u);
	for (uint32_t e : order) {
		const double tx = ((cx[e] - min_x) / span_x) *
		                  static_cast<double>(cols > 1u ? (cols - 1u) : 0u);
		const double ty = ((cy[e] - min_y) / span_y) *
		                  static_cast<double>(rows > 1u ? (rows - 1u) : 0u);
		uint32_t best_cell = 0u;
		double best_d2 = std::numeric_limits<double>::infinity();
		for (uint32_t r = 0u; r < rows; r++) {
			for (uint32_t c = 0u; c < cols; c++) {
				const uint32_t cell = r * cols + c;
				if (used[cell])
					continue;
				const double dx = static_cast<double>(c) - tx;
				const double dy = static_cast<double>(r) - ty;
				const double d2 = dx * dx + dy * dy;
				if (d2 < best_d2) {
					best_d2 = d2;
					best_cell = cell;
				}
			}
		}
		used[best_cell] = 1u;
		pos[e] = best_cell;
	}
	return pos;
}

} /* namespace */

int ScopeStore::query_expert_specialists(const std::string &checkpoint_or_model,
                                         const std::string &session_id, uint32_t layer,
                                         const std::function<std::string(int32_t)> &decode_tok,
                                         ExpertSpecialistsResult &out, uint32_t min_tokens) const
{
	out = ExpertSpecialistsResult{};
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;

	const std::string canon = resolve_canonical_locked(checkpoint_or_model);
	const uint32_t floor_n =
		(min_tokens > 0u)
			? min_tokens
			: (session_id.empty() ? kDefaultMinTokensAll : kDefaultMinTokensSession);

	/* Total tokens & per-token background probabilities */
	std::unordered_map<int32_t, uint64_t> tok_total;
	uint64_t grand_tokens = 0u;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT token_id, count FROM token_totals WHERE "
		                    "checkpoint_id=?1 AND session_id=?2;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const int32_t tid = sqlite3_column_int(st.get(), 0);
			const uint64_t c = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			tok_total[tid] = c;
			grand_tokens += c;
		}
	}
	if (grand_tokens < floor_n) {
		out.against.clear();
		return 0;
	}
	out.against = session_id.empty() ? "tally" : "session";

	/* Per-expert token totals on this layer */
	std::map<uint32_t, uint64_t> exp_n;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT expert_id, n_tokens FROM expert_totals "
		                    "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3 AND "
		                    "n_tokens>=?4;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		sqlite3_bind_int64(st.get(), 4, floor_n);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t eid =
				static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint64_t n = static_cast<uint64_t>(sqlite3_column_int64(st.get(), 1));
			exp_n[eid] = n;
		}
	}
	if (exp_n.empty())
		return 0;

	/* Expert-token counts for lift = (c / n_e) / (tot_t / grand_tokens) */
	struct TokScore {
		int32_t tid;
		double lift;
		uint64_t cnt;
	};
	std::map<uint32_t, std::vector<TokScore>> by_exp;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT expert_id, token_id, count FROM expert_tokens "
		                    "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t eid =
				static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			auto eit = exp_n.find(eid);
			if (eit == exp_n.end())
				continue;
			const int32_t tid = sqlite3_column_int(st.get(), 1);
			const uint64_t c = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 2)));
			auto tit = tok_total.find(tid);
			if (tit == tok_total.end() || tit->second == 0u || c == 0u)
				continue;
			const double p_t_given_e =
				static_cast<double>(c) / static_cast<double>(eit->second);
			const double p_t = static_cast<double>(tit->second) /
			                   static_cast<double>(grand_tokens);
			const double lift = p_t_given_e / p_t;
			by_exp[eid].push_back(TokScore{tid, lift, c});
		}
	}

	for (const auto &[eid, n_e] : exp_n) {
		(void)n_e;
		ExpertSpecialistEntry entry;
		entry.e = eid;
		auto it = by_exp.find(eid);
		if (it != by_exp.end()) {
			auto &vec = it->second;
			std::sort(vec.begin(), vec.end(), [](const TokScore &a, const TokScore &b) {
				if (a.lift != b.lift)
					return a.lift > b.lift;
				return a.cnt != b.cnt ? a.cnt > b.cnt : a.tid < b.tid;
			});
			const size_t lim = std::min<size_t>(vec.size(), kMaxSpecialistTopTokens);
			for (size_t i = 0u; i < lim; i++) {
				entry.top.push_back(decode_tok
				                            ? decode_tok(vec[i].tid)
				                            : ("#" + std::to_string(vec[i].tid)));
			}
		}
		out.experts.push_back(std::move(entry));
	}
	return 0;
}

int ScopeStore::query_expert_detail(const std::string &checkpoint_or_model,
                                    const std::string &session_id, uint32_t layer,
                                    uint32_t expert_id,
                                    const std::function<std::string(int32_t)> &decode_tok,
                                    ExpertDetailResult &out, uint32_t min_tokens) const
{
	out = ExpertDetailResult{};
	out.e = expert_id;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;

	const std::string canon = resolve_canonical_locked(checkpoint_or_model);
	const uint32_t floor_n =
		(min_tokens > 0u)
			? min_tokens
			: (session_id.empty() ? kDefaultMinTokensAll : kDefaultMinTokensSession);

	std::unordered_map<int32_t, uint64_t> tok_total;
	uint64_t grand_tokens = 0u;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT token_id, count FROM token_totals WHERE "
		                    "checkpoint_id=?1 AND session_id=?2;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const int32_t tid = sqlite3_column_int(st.get(), 0);
			const uint64_t c = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			tok_total[tid] = c;
			grand_tokens += c;
		}
	}
	out.tokens = grand_tokens;
	if (grand_tokens == 0u)
		return 0;
	out.against = (grand_tokens >= floor_n) ? (session_id.empty() ? "tally" : "session") : "";

	std::vector<std::pair<uint32_t, uint64_t>> all_exps;
	std::unordered_map<uint32_t, uint64_t> exp_n;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT expert_id, n_tokens FROM expert_totals "
		                    "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t eid =
				static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint64_t n = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			all_exps.emplace_back(eid, n);
			exp_n[eid] = n;
		}
	}
	std::sort(all_exps.begin(), all_exps.end(), [](const auto &a, const auto &b) {
		return a.second != b.second ? a.second > b.second : a.first < b.first;
	});

	uint32_t ranked = 0u;
	for (const auto &[eid, n] : all_exps) {
		if (n >= floor_n) {
			ranked++;
			if (eid == expert_id)
				out.rank = static_cast<int32_t>(ranked);
		}
	}
	out.ranked = ranked;

	auto self_it = exp_n.find(expert_id);
	if (self_it == exp_n.end() || self_it->second == 0u)
		return 0;
	out.n = self_it->second;
	out.share = static_cast<double>(out.n) / static_cast<double>(grand_tokens);

	auto load_top_tokens = [&](uint32_t eid, uint64_t n_e,
	                           size_t max_k) -> std::vector<ExpertTopToken> {
		std::vector<ExpertTopToken> res;
		if (n_e == 0u)
			return res;
		SqlStmt st;
		if (st.prepare(db_, "SELECT token_id, count FROM expert_tokens "
		                    "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3 AND "
		                    "expert_id=?4;") != 0)
			return res;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		sqlite3_bind_int64(st.get(), 4, eid);
		struct Raw {
			int32_t tid;
			double lift;
			uint64_t cnt;
		};
		std::vector<Raw> rows;
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const int32_t tid = sqlite3_column_int(st.get(), 0);
			const uint64_t c = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			auto tit = tok_total.find(tid);
			if (tit == tok_total.end() || tit->second == 0u || c == 0u)
				continue;
			const double lift = (static_cast<double>(c) / static_cast<double>(n_e)) /
			                    (static_cast<double>(tit->second) /
			                     static_cast<double>(grand_tokens));
			rows.push_back(Raw{tid, lift, c});
		}
		std::sort(rows.begin(), rows.end(), [](const Raw &a, const Raw &b) {
			return a.lift != b.lift ? a.lift > b.lift
			                        : (a.cnt != b.cnt ? a.cnt > b.cnt : a.tid < b.tid);
		});
		const size_t lim = std::min(rows.size(), max_k);
		res.reserve(lim);
		for (size_t i = 0u; i < lim; i++) {
			const std::string text = decode_tok ? decode_tok(rows[i].tid)
			                                    : ("#" + std::to_string(rows[i].tid));
			res.push_back(ExpertTopToken{text, rows[i].lift, rows[i].cnt});
		}
		return res;
	};

	out.top = load_top_tokens(expert_id, out.n, kMaxDetailTopTokens);

	/* Co-occurrence overlaps */
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT CASE WHEN e1=?4 THEN e2 ELSE e1 END AS other, count "
		                    "FROM expert_cooccur "
		                    "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3 AND "
		                    "(e1=?4 OR e2=?4);") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		sqlite3_bind_int64(st.get(), 4, expert_id);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t other =
				static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint64_t co = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			auto oit = exp_n.find(other);
			if (oit == exp_n.end() || oit->second == 0u || co == 0u)
				continue;
			const double p_co =
				static_cast<double>(co) / static_cast<double>(grand_tokens);
			const double p_self =
				static_cast<double>(out.n) / static_cast<double>(grand_tokens);
			const double p_oth = static_cast<double>(oit->second) /
			                     static_cast<double>(grand_tokens);
			const double lift = p_co / std::max(p_self * p_oth, 1e-12);
			out.overlaps.push_back(ExpertOverlapEntry{other, lift, co, {}});
		}
	}
	std::sort(out.overlaps.begin(), out.overlaps.end(),
	          [](const ExpertOverlapEntry &a, const ExpertOverlapEntry &b) {
			  return a.lift != b.lift ? a.lift > b.lift
		                                  : (a.co != b.co ? a.co > b.co : a.e < b.e);
		  });
	if (out.overlaps.size() > kMaxDetailOverlaps)
		out.overlaps.resize(kMaxDetailOverlaps);
	for (auto &ov : out.overlaps) {
		const auto tops = load_top_tokens(ov.e, exp_n[ov.e], 3u);
		for (const auto &tt : tops)
			ov.top.push_back(tt.text);
	}
	return 0;
}

int ScopeStore::recompute_expert_grid_locked(const std::string &canon_ckpt, uint32_t layer,
                                             uint32_t num_experts, ExpertGridResult &out,
                                             std::string *err)
{
	out = ExpertGridResult{};
	if (!db_ || canon_ckpt.empty() || num_experts == 0u)
		return -EINVAL;

	uint64_t total_tokens = 0u;
	{
		SqlStmt st;
		if (st.prepare(db_,
		               "SELECT COALESCE(SUM(count), 0) FROM token_totals WHERE "
		               "checkpoint_id=?1 AND session_id='';",
		               err) != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(st.get()) == SQLITE_ROW)
			total_tokens = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 0)));
	}

	std::vector<uint64_t> exp_n(num_experts, 0u);
	{
		SqlStmt st;
		if (st.prepare(db_,
		               "SELECT expert_id, n_tokens FROM expert_totals "
		               "WHERE checkpoint_id=?1 AND session_id='' AND layer=?2;",
		               err) != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 2, layer);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t eid =
				static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			if (eid < num_experts)
				exp_n[eid] = static_cast<uint64_t>(
					std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
		}
	}

	/* Build symmetric E x E positive PMI similarity matrix */
	std::vector<double> sim(static_cast<size_t>(num_experts) * num_experts, 0.0);
	if (total_tokens > 0u) {
		SqlStmt st;
		if (st.prepare(db_,
		               "SELECT e1, e2, count FROM expert_cooccur "
		               "WHERE checkpoint_id=?1 AND session_id='' AND layer=?2;",
		               err) != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 2, layer);
		const double inv_tot = 1.0 / static_cast<double>(total_tokens);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t e1 =
				static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint32_t e2 =
				static_cast<uint32_t>(sqlite3_column_int64(st.get(), 1));
			const uint64_t co = static_cast<uint64_t>(
				std::max<int64_t>(0, sqlite3_column_int64(st.get(), 2)));
			if (e1 >= num_experts || e2 >= num_experts || e1 == e2 || co == 0u ||
			    exp_n[e1] == 0u || exp_n[e2] == 0u)
				continue;
			const double p_co = static_cast<double>(co) * inv_tot;
			const double p1 = static_cast<double>(exp_n[e1]) * inv_tot;
			const double p2 = static_cast<double>(exp_n[e2]) * inv_tot;
			const double pmi =
				std::log(std::max(p_co / std::max(p1 * p2, 1e-12), 1e-12));
			const double ppmi = std::max(0.0, pmi);
			sim[static_cast<size_t>(e1) * num_experts + e2] = ppmi;
			sim[static_cast<size_t>(e2) * num_experts + e1] = ppmi;
		}
	}

	const uint32_t cols =
		(num_experts <= 32u)
			? std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(std::sqrt(
							 static_cast<double>(num_experts)))))
			: 32u;
	const uint32_t rows = std::max<uint32_t>(1u, (num_experts + cols - 1u) / cols);

	std::vector<double> cx, cy;
	std::vector<uint32_t> pos;
	if (compute_spectral_2d_coords(num_experts, sim, cx, cy)) {
		pos = assign_grid_cells(num_experts, cols, rows, cx, cy, exp_n);
	} else {
		pos.resize(num_experts);
		std::iota(pos.begin(), pos.end(), 0u);
	}

	JsonValue pos_j = JsonValue::make_array();
	for (uint32_t cell : pos)
		pos_j.push_back(JsonValue(static_cast<int64_t>(cell)));
	const std::string pos_json = json_stringify(pos_j);

	SqlStmt ins;
	if (ins.prepare(db_,
	                "INSERT INTO expert_grids(checkpoint_id, layer, cols, rows, pos_json, "
	                "sample_tokens, updated_at) "
	                "VALUES(?1,?2,?3,?4,?5,?6,?7) "
	                "ON CONFLICT(checkpoint_id, layer) DO UPDATE SET "
	                "cols=excluded.cols, rows=excluded.rows, pos_json=excluded.pos_json, "
	                "sample_tokens=excluded.sample_tokens, updated_at=excluded.updated_at;",
	                err) != 0)
		return -EIO;
	sqlite3_bind_text(ins.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(ins.get(), 2, layer);
	sqlite3_bind_int64(ins.get(), 3, cols);
	sqlite3_bind_int64(ins.get(), 4, rows);
	sqlite3_bind_text(ins.get(), 5, pos_json.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(ins.get(), 6, static_cast<int64_t>(total_tokens));
	sqlite3_bind_int64(ins.get(), 7, now_epoch_sec());
	if (sqlite3_step(ins.get()) != SQLITE_DONE) {
		set_err(err, std::string("failed to persist expert grid: ") + sqlite3_errmsg(db_));
		return -EIO;
	}

	out.cols = cols;
	out.rows = rows;
	out.pos = std::move(pos);
	out.num_experts = num_experts;
	out.sample_tokens = total_tokens;
	return 0;
}

int ScopeStore::recompute_expert_grid(const std::string &checkpoint_or_model, uint32_t layer,
                                      uint32_t num_experts, ExpertGridResult &out, std::string *err)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	const std::string canon = resolve_canonical_locked(checkpoint_or_model);
	return recompute_expert_grid_locked(canon, layer, num_experts, out, err);
}

int ScopeStore::get_expert_grid(const std::string &checkpoint_or_model, uint32_t layer,
                                uint32_t num_experts, uint32_t n_layers,
                                ExpertGridResult &out) const
{
	out = ExpertGridResult{};
	out.num_experts = num_experts;
	out.n_layers = n_layers;

	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;
	const std::string canon = resolve_canonical_locked(checkpoint_or_model);

	SqlStmt st;
	if (st.prepare(db_, "SELECT cols, rows, pos_json, sample_tokens FROM expert_grids "
	                    "WHERE checkpoint_id=?1 AND layer=?2;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 2, layer);
	if (sqlite3_step(st.get()) == SQLITE_ROW) {
		const uint32_t cached_cols = col_u32_clamped(st.get(), 0);
		const uint32_t cached_rows = col_u32_clamped(st.get(), 1);
		const std::string pos_json = col_text(st.get(), 2);
		const uint64_t cached_samples = static_cast<uint64_t>(
			std::max<int64_t>(0, sqlite3_column_int64(st.get(), 3)));
		JsonValue pj;
		if (json_parse(pos_json, pj) == 0 && pj.is_array()) {
			const auto &arr = pj.as_array();
			if (num_experts == 0u || arr.size() == num_experts) {
				out.cols = cached_cols;
				out.rows = cached_rows;
				out.sample_tokens = cached_samples;
				out.pos.reserve(arr.size());
				for (const auto &v : arr)
					out.pos.push_back(static_cast<uint32_t>(
						std::max<int64_t>(0, v.as_int())));
				if (out.num_experts == 0u)
					out.num_experts = static_cast<uint32_t>(out.pos.size());
				return 0;
			}
		}
	}

	/* Fallback deterministic number-order grid when no cached layout exists yet. */
	if (num_experts > 0u) {
		out.cols = (num_experts <= 32u)
		                   ? std::max<uint32_t>(1u,
		                                        static_cast<uint32_t>(std::ceil(std::sqrt(
								static_cast<double>(num_experts)))))
		                   : 32u;
		out.rows = std::max<uint32_t>(1u, (num_experts + out.cols - 1u) / out.cols);
		out.pos.resize(num_experts);
		std::iota(out.pos.begin(), out.pos.end(), 0u);
	}
	return 0;
}

} /* namespace cinder::scope */
