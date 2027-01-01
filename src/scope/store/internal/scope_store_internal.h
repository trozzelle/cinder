/*
 * Cinder Scope: scope/store/internal/scope_store_internal.h
 *
 * Private shared helpers and SQLite statement wrapper for src/scope/store/.
 * Never include outside src/scope/store/.
 */
#ifndef CINDER_SCOPE_STORE_INTERNAL_H
#define CINDER_SCOPE_STORE_INTERNAL_H

#include "scope/store/scope_store.h"

#include <sqlite3.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace cinder::scope::store_detail
{

inline constexpr uint32_t kDefaultMinTokensAll = 8u;
inline constexpr uint32_t kDefaultMinTokensSession = 4u;
inline constexpr uint32_t kTopTokenExpertRank = 3u;
inline constexpr uint32_t kMaxSpecialistTopTokens = 5u;
inline constexpr uint32_t kMaxDetailTopTokens = 12u;
inline constexpr uint32_t kMaxDetailOverlaps = 8u;
inline constexpr uint64_t kGridMinSampleTokens = 16u;

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline int64_t now_epoch_sec()
{
	return std::chrono::duration_cast<std::chrono::seconds>(
		       std::chrono::system_clock::now().time_since_epoch())
	        .count();
}

class SqlStmt
{
public:
	SqlStmt() = default;
	~SqlStmt()
	{
		reset_finalize();
	}

	SqlStmt(const SqlStmt &) = delete;
	SqlStmt &operator=(const SqlStmt &) = delete;

	int prepare(sqlite3 *db, const char *sql, std::string *err = nullptr)
	{
		reset_finalize();
		const int rc = sqlite3_prepare_v2(db, sql, -1, &stmt_, nullptr);
		if (rc != SQLITE_OK) {
			set_err(err, std::string("sqlite prepare failed: ") + sqlite3_errmsg(db));
			stmt_ = nullptr;
			return -EIO;
		}
		return 0;
	}

	sqlite3_stmt *get() const
	{
		return stmt_;
	}

	void reset()
	{
		if (stmt_) {
			sqlite3_reset(stmt_);
			sqlite3_clear_bindings(stmt_);
		}
	}

	void reset_finalize()
	{
		if (stmt_) {
			sqlite3_finalize(stmt_);
			stmt_ = nullptr;
		}
	}

private:
	sqlite3_stmt *stmt_ = nullptr;
};

inline int exec_sql(sqlite3 *db, const char *sql, std::string *err = nullptr)
{
	char *errmsg = nullptr;
	const int rc = sqlite3_exec(db, sql, nullptr, nullptr, &errmsg);
	if (rc != SQLITE_OK) {
		set_err(err, std::string("sqlite exec failed: ") +
		                     (errmsg ? errmsg : sqlite3_errmsg(db)));
		if (errmsg)
			sqlite3_free(errmsg);
		return -EIO;
	}
	return 0;
}

inline std::string col_text(sqlite3_stmt *st, int col)
{
	const unsigned char *p = sqlite3_column_text(st, col);
	const int n = sqlite3_column_bytes(st, col);
	if (!p || n <= 0)
		return {};
	return std::string(reinterpret_cast<const char *>(p), static_cast<size_t>(n));
}

inline std::vector<int32_t> col_i32_blob(sqlite3_stmt *st, int col)
{
	const void *p = sqlite3_column_blob(st, col);
	const int n = sqlite3_column_bytes(st, col);
	if (!p || n <= 0 || (n % static_cast<int>(sizeof(int32_t))) != 0)
		return {};
	const size_t cnt = static_cast<size_t>(n) / sizeof(int32_t);
	std::vector<int32_t> out(cnt);
	std::memcpy(out.data(), p, static_cast<size_t>(n));
	return out;
}

inline uint32_t col_u32_clamped(sqlite3_stmt *st, int col)
{
	const int64_t v = sqlite3_column_int64(st, col);
	if (v <= 0)
		return 0u;
	if (v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
		return std::numeric_limits<uint32_t>::max();
	return static_cast<uint32_t>(v);
}

inline bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	if (a != 0u && b > std::numeric_limits<size_t>::max() / a)
		return false;
	out = a * b;
	return true;
}

std::string sanitize_component(const std::string &raw);
std::string fnv1a_64_hex(const std::string &s);
bool is_safe_routing_rel(const std::string &rel);
ScopeModelRecord hydrate_model_row(sqlite3_stmt *st);
bool parse_concept_layer_key(const std::string &key, uint32_t &layer_out);
int write_routing_slab_atomic(const std::filesystem::path &path, const std::vector<uint16_t> &ids,
                              const std::vector<uint8_t> &shares, std::string *err);
bool read_small_text_file(const std::filesystem::path &p, std::string &out);
bool is_non_symlink_dir(const std::filesystem::path &p);
bool path_chain_has_no_symlink(const std::filesystem::path &root,
                               const std::vector<std::string> &parts);
bool ensure_non_symlink_dir_chain(const std::filesystem::path &root,
                                  const std::vector<std::string> &parts);
int write_text_file_atomic(const std::filesystem::path &dst, const std::string &content,
                           std::string *err);

} /* namespace cinder::scope::store_detail */

#endif /* CINDER_SCOPE_STORE_INTERNAL_H */
