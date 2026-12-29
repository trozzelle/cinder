/*
 * Cinder Scope: engine/scope_store.cpp
 *
 * Native SQLite3 WAL persistence, bounded background writer, binary routing
 * slabs, expert tally/lift analytics, Accelerate spectral 2D expert grids,
 * checkpoint linking, and read-only ~/.metalscope/ artifact importer.
 */
#include "scope/store/scope_store.h"

#include "base/json.h"
#include "scope/store/scope_lens.h"

#include <sqlite3.h>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <signal.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder::scope {

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kDefaultMinTokensAll     = 8u;
constexpr uint32_t kDefaultMinTokensSession = 4u;
constexpr uint32_t kTopTokenExpertRank      = 3u;
constexpr uint32_t kMaxSpecialistTopTokens  = 5u;
constexpr uint32_t kMaxDetailTopTokens      = 12u;
constexpr uint32_t kMaxDetailOverlaps       = 8u;
constexpr uint64_t kGridMinSampleTokens     = 16u;

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

int64_t now_epoch_sec()
{
	return std::chrono::duration_cast<std::chrono::seconds>(
		       std::chrono::system_clock::now().time_since_epoch())
		.count();
}

std::string sanitize_component(const std::string &raw)
{
	std::string out;
	out.reserve(raw.size());
	for (unsigned char c : raw) {
		if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		    (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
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

class SqlStmt {
public:
	SqlStmt() = default;
	~SqlStmt() { reset_finalize(); }

	SqlStmt(const SqlStmt &)            = delete;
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

	sqlite3_stmt *get() const { return stmt_; }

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

int exec_sql(sqlite3 *db, const char *sql, std::string *err = nullptr)
{
	char *errmsg = nullptr;
	const int rc = sqlite3_exec(db, sql, nullptr, nullptr, &errmsg);
	if (rc != SQLITE_OK) {
		set_err(err, std::string("sqlite exec failed: ") + (errmsg ? errmsg : sqlite3_errmsg(db)));
		if (errmsg)
			sqlite3_free(errmsg);
		return -EIO;
	}
	return 0;
}

std::string col_text(sqlite3_stmt *st, int col)
{
	const unsigned char *p = sqlite3_column_text(st, col);
	const int n            = sqlite3_column_bytes(st, col);
	if (!p || n <= 0)
		return {};
	return std::string(reinterpret_cast<const char *>(p), static_cast<size_t>(n));
}

std::vector<int32_t> col_i32_blob(sqlite3_stmt *st, int col)
{
	const void *p = sqlite3_column_blob(st, col);
	const int n   = sqlite3_column_bytes(st, col);
	if (!p || n <= 0 || (n % static_cast<int>(sizeof(int32_t))) != 0)
		return {};
	const size_t cnt = static_cast<size_t>(n) / sizeof(int32_t);
	std::vector<int32_t> out(cnt);
	std::memcpy(out.data(), p, static_cast<size_t>(n));
	return out;
}

uint32_t col_u32_clamped(sqlite3_stmt *st, int col)
{
	const int64_t v = sqlite3_column_int64(st, col);
	if (v <= 0)
		return 0u;
	if (v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
		return std::numeric_limits<uint32_t>::max();
	return static_cast<uint32_t>(v);
}

bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	if (a != 0u && b > std::numeric_limits<size_t>::max() / a)
		return false;
	out = a * b;
	return true;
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
	constexpr size_t kPrefixLen    = sizeof(kPrefix) - 1u;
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
	r.model_id         = col_text(st, 0);
	r.checkpoint_id    = col_text(st, 1);
	r.n_layers         = col_u32_clamped(st, 2);
	r.d_model          = col_u32_clamped(st, 3);
	r.n_experts        = col_u32_clamped(st, 4);
	r.top_k            = col_u32_clamped(st, 5);
	r.hc_mult          = std::max<uint32_t>(1u, col_u32_clamped(st, 6));
	r.has_ple          = sqlite3_column_int(st, 7) != 0;
	r.linked_to        = col_text(st, 8);
	r.active_lens      = col_text(st, 9);
	r.active_lens_step = sqlite3_column_int(st, 10);
	r.steer_enabled    = sqlite3_column_int(st, 11) != 0;
	r.updated_at       = sqlite3_column_int64(st, 12);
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

int write_routing_slab_atomic(const fs::path &path,
			      const std::vector<uint16_t> &ids,
			      const std::vector<uint8_t> &shares,
			      std::string *err)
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
			le_ids[2u * i]      = static_cast<uint8_t>(ids[i] & 0xFFu);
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

bool compute_spectral_2d_coords(uint32_t E,
				const std::vector<double> &sim,
				std::vector<double> &cx,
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

	dsyevr_(&jobz, &range, &uplo, &n, a.data(), &lda,
		&vl, &vu, &il, &iu, &abstol, &m, w.data(), z.data(), &ldz,
		isuppz.data(), &work_q, &lwork, &iwork_q, &liwork, &info);
	if (info != 0)
		return false;

	lwork  = std::max<__LAPACK_int>(1, static_cast<__LAPACK_int>(work_q));
	liwork = std::max<__LAPACK_int>(1, iwork_q);
	std::vector<double> work(static_cast<size_t>(lwork), 0.0);
	std::vector<__LAPACK_int> iwork(static_cast<size_t>(liwork), 0);

	dsyevr_(&jobz, &range, &uplo, &n, a.data(), &lda,
		&vl, &vu, &il, &iu, &abstol, &m, w.data(), z.data(), &ldz,
		isuppz.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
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

std::vector<uint32_t> assign_grid_cells(uint32_t E,
					uint32_t cols,
					uint32_t rows,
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
		const double tx = ((cx[e] - min_x) / span_x) * static_cast<double>(cols > 1u ? (cols - 1u) : 0u);
		const double ty = ((cy[e] - min_y) / span_y) * static_cast<double>(rows > 1u ? (rows - 1u) : 0u);
		uint32_t best_cell = 0u;
		double best_d2     = std::numeric_limits<double>::infinity();
		for (uint32_t r = 0u; r < rows; r++) {
			for (uint32_t c = 0u; c < cols; c++) {
				const uint32_t cell = r * cols + c;
				if (used[cell])
					continue;
				const double dx = static_cast<double>(c) - tx;
				const double dy = static_cast<double>(r) - ty;
				const double d2 = dx * dx + dy * dy;
				if (d2 < best_d2) {
					best_d2   = d2;
					best_cell = cell;
				}
			}
		}
		used[best_cell] = 1u;
		pos[e]          = best_cell;
	}
	return pos;
}

static constexpr const char kSchemaSql[] = R"SQL(
CREATE TABLE IF NOT EXISTS models (
	model_id         TEXT PRIMARY KEY,
	checkpoint_id    TEXT NOT NULL,
	n_layers         INTEGER NOT NULL DEFAULT 0,
	d_model          INTEGER NOT NULL DEFAULT 0,
	n_experts        INTEGER NOT NULL DEFAULT 0,
	top_k            INTEGER NOT NULL DEFAULT 0,
	hc_mult          INTEGER NOT NULL DEFAULT 1,
	has_ple          INTEGER NOT NULL DEFAULT 0,
	linked_to        TEXT NOT NULL DEFAULT '',
	active_lens      TEXT NOT NULL DEFAULT 'logit',
	active_lens_step INTEGER NOT NULL DEFAULT 0,
	steer_enabled    INTEGER NOT NULL DEFAULT 0,
	updated_at       INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS traces (
	trace_id      TEXT PRIMARY KEY,
	rid           TEXT UNIQUE,
	client_id     TEXT NOT NULL DEFAULT '',
	model_id      TEXT NOT NULL DEFAULT '',
	checkpoint_id TEXT NOT NULL DEFAULT '',
	created_at    INTEGER NOT NULL DEFAULT 0,
	prompt_tokens BLOB,
	reply_tokens  BLOB,
	reply_count   INTEGER NOT NULL DEFAULT 0,
	capped_at     INTEGER NOT NULL DEFAULT 0,
	steer_label   TEXT NOT NULL DEFAULT '',
	edit_of       TEXT NOT NULL DEFAULT '',
	edit_at       INTEGER NOT NULL DEFAULT -1,
	routing_file  TEXT NOT NULL DEFAULT '',
	n_moe_layers  INTEGER NOT NULL DEFAULT 0,
	expert_k      INTEGER NOT NULL DEFAULT 0,
	lens_step     INTEGER NOT NULL DEFAULT -1,
	decode_tps    REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_traces_model_created ON traces(model_id, created_at DESC);

CREATE TABLE IF NOT EXISTS expert_totals (
	checkpoint_id TEXT NOT NULL,
	session_id    TEXT NOT NULL,
	layer         INTEGER NOT NULL,
	expert_id     INTEGER NOT NULL,
	n_tokens      INTEGER NOT NULL DEFAULT 0,
	weight_sum    REAL NOT NULL DEFAULT 0.0,
	PRIMARY KEY (checkpoint_id, session_id, layer, expert_id)
);

CREATE TABLE IF NOT EXISTS expert_tokens (
	checkpoint_id TEXT NOT NULL,
	session_id    TEXT NOT NULL,
	layer         INTEGER NOT NULL,
	expert_id     INTEGER NOT NULL,
	token_id      INTEGER NOT NULL,
	count         INTEGER NOT NULL DEFAULT 0,
	PRIMARY KEY (checkpoint_id, session_id, layer, expert_id, token_id)
);

CREATE TABLE IF NOT EXISTS token_totals (
	checkpoint_id TEXT NOT NULL,
	session_id    TEXT NOT NULL,
	token_id      INTEGER NOT NULL,
	count         INTEGER NOT NULL DEFAULT 0,
	PRIMARY KEY (checkpoint_id, session_id, token_id)
);

CREATE TABLE IF NOT EXISTS expert_cooccur (
	checkpoint_id TEXT NOT NULL,
	session_id    TEXT NOT NULL,
	layer         INTEGER NOT NULL,
	e1            INTEGER NOT NULL,
	e2            INTEGER NOT NULL,
	count         INTEGER NOT NULL DEFAULT 0,
	PRIMARY KEY (checkpoint_id, session_id, layer, e1, e2)
);

CREATE TABLE IF NOT EXISTS expert_grids (
	checkpoint_id TEXT NOT NULL,
	layer         INTEGER NOT NULL,
	cols          INTEGER NOT NULL,
	rows          INTEGER NOT NULL,
	pos_json      TEXT NOT NULL,
	sample_tokens INTEGER NOT NULL DEFAULT 0,
	updated_at    INTEGER NOT NULL DEFAULT 0,
	PRIMARY KEY (checkpoint_id, layer)
);

CREATE TABLE IF NOT EXISTS lookup_cache (
	trace_id     TEXT PRIMARY KEY,
	ngram        INTEGER NOT NULL DEFAULT 0,
	payload_json TEXT NOT NULL,
	created_at   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS jobs (
	job_id      TEXT PRIMARY KEY,
	kind        TEXT NOT NULL,
	name        TEXT NOT NULL DEFAULT '',
	model_id    TEXT NOT NULL DEFAULT '',
	origin      TEXT NOT NULL DEFAULT '',
	state_json  TEXT NOT NULL DEFAULT '{}',
	started_at  INTEGER NOT NULL DEFAULT 0,
	updated_at  INTEGER NOT NULL DEFAULT 0,
	finished_at INTEGER NOT NULL DEFAULT 0,
	outcome     TEXT NOT NULL DEFAULT ''
);
)SQL";

int normalize_scope_root(const std::string &raw, std::string &out, std::string *err)
{
	std::error_code ec;
	fs::path abs_p = fs::absolute(fs::path(raw), ec);
	if (ec) {
		set_err(err, "failed to resolve scope directory path '" + raw + "': " + ec.message());
		return -EINVAL;
	}
	std::string norm = abs_p.lexically_normal().string();
	while (norm.size() > 1u && norm.back() == '/')
		norm.pop_back();
	while (norm.size() >= 2u && norm[0] == '/' && norm[1] == '/')
		norm.erase(norm.begin());
	if (norm.empty()) {
		set_err(err, "scope store root directory is empty");
		return -EINVAL;
	}
	out = std::move(norm);
	return 0;
}

size_t shared_tmp_prefix_len(const std::string &p)
{
	static constexpr const char *kPrefixes[] = {
		"/private/var/tmp",
		"/private/tmp",
		"/var/tmp",
		"/tmp",
	};
	for (const char *pfx : kPrefixes) {
		const size_t n = std::strlen(pfx);
		if (p == pfx || (p.size() > n && p.compare(0u, n, pfx) == 0 && p[n] == '/'))
			return n;
	}
	return 0u;
}

int open_nofollow_dir_fd(const std::string &path, int &fd_out, std::string *err)
{
	fd_out = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (fd_out >= 0)
		return 0;
	const int e = errno;
	if (e == ENOENT)
		return -ENOENT;
	if (e == ELOOP) {
		set_err(err, "refusing to use symlink for scope directory: " + path);
		return -EACCES;
	}
	if (e == ENOTDIR) {
		struct stat st{};
		if (::lstat(path.c_str(), &st) == 0 && S_ISLNK(st.st_mode)) {
			set_err(err, "refusing to use symlink for scope directory: " + path);
			return -EACCES;
		}
		set_err(err, "scope directory path is not a directory: " + path);
		return -ENOTDIR;
	}
	set_err(err, "failed to open scope directory '" + path + "': " + std::strerror(e));
	return -e;
}

int ensure_safe_scope_dir_single(const std::string &path, bool shared_tmp, std::string *err)
{
	int fd = -1;
	int orc = open_nofollow_dir_fd(path, fd, err);
	if (orc == -ENOENT) {
		if (shared_tmp) {
			if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
				const int e = errno;
				set_err(err, "failed to create scope directory '" + path + "': " + std::strerror(e));
				return -e;
			}
		} else {
			std::error_code ec;
			fs::create_directories(path, ec);
			if (ec) {
				set_err(err, "failed to create scope directory '" + path + "': " + ec.message());
				return -EIO;
			}
		}
		orc = open_nofollow_dir_fd(path, fd, err);
	}
	if (orc != 0)
		return orc;

	struct stat st{};
	if (::fstat(fd, &st) != 0) {
		const int e = errno;
		::close(fd);
		set_err(err, "failed to stat scope directory '" + path + "': " + std::strerror(e));
		return -e;
	}
	if (!S_ISDIR(st.st_mode)) {
		::close(fd);
		set_err(err, "scope directory path is not a directory: " + path);
		return -ENOTDIR;
	}
	if (shared_tmp) {
		if (st.st_uid != ::geteuid()) {
			::close(fd);
			set_err(err, "scope directory in shared /tmp is not owned by current user: " + path);
			return -EACCES;
		}
		if ((st.st_mode & 0077) != 0) {
			if (::fchmod(fd, 0700) != 0) {
				const int e = errno;
				::close(fd);
				set_err(err, "failed to tighten permissions on scope directory '" + path + "': " +
						     std::strerror(e));
				return -e;
			}
		}
	}
	::close(fd);
	return 0;
}

int ensure_safe_scope_root(const std::string &clean_root, bool &shared_tmp_out, std::string *err)
{
	const size_t tmp_prefix = shared_tmp_prefix_len(clean_root);
	shared_tmp_out = (tmp_prefix > 0u);
	if (!shared_tmp_out)
		return ensure_safe_scope_dir_single(clean_root, false, err);
	if (clean_root.size() == tmp_prefix) {
		set_err(err, "refusing to use shared temp root directly as scope directory: " + clean_root);
		return -EACCES;
	}
	/* Validate/create every component below the shared temp root so no intermediate symlink can hijack it. */
	size_t pos = tmp_prefix + 1u;
	while (pos <= clean_root.size()) {
		size_t slash = clean_root.find('/', pos);
		std::string comp = (slash == std::string::npos) ? clean_root : clean_root.substr(0u, slash);
		if (comp.size() > tmp_prefix + 1u) {
			int rc = ensure_safe_scope_dir_single(comp, true, err);
			if (rc != 0)
				return rc;
		}
		if (slash == std::string::npos)
			break;
		pos = slash + 1u;
	}
	return 0;
}
} /* namespace */

std::string default_scope_dir()
{
	if (const char *env = std::getenv("CINDER_SCOPE_DIR"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		return (fs::path(home) / ".cache" / "cinder" / "scope").string();
	return "/tmp/cinder-scope-" + std::to_string(static_cast<unsigned long>(::geteuid()));
}

std::string base64_encode(const uint8_t *data, size_t len)
{
	static constexpr char kTab[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	if (!data || len == 0u)
		return {};
	std::string out;
	out.reserve(((len + 2u) / 3u) * 4u);
	size_t i = 0u;
	while (i + 3u <= len) {
		const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
				   (static_cast<uint32_t>(data[i + 1u]) << 8) |
				   static_cast<uint32_t>(data[i + 2u]);
		out.push_back(kTab[(v >> 18) & 0x3Fu]);
		out.push_back(kTab[(v >> 12) & 0x3Fu]);
		out.push_back(kTab[(v >> 6) & 0x3Fu]);
		out.push_back(kTab[v & 0x3Fu]);
		i += 3u;
	}
	const size_t rem = len - i;
	if (rem == 1u) {
		const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
		out.push_back(kTab[(v >> 18) & 0x3Fu]);
		out.push_back(kTab[(v >> 12) & 0x3Fu]);
		out.push_back('=');
		out.push_back('=');
	} else if (rem == 2u) {
		const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
				   (static_cast<uint32_t>(data[i + 1u]) << 8);
		out.push_back(kTab[(v >> 18) & 0x3Fu]);
		out.push_back(kTab[(v >> 12) & 0x3Fu]);
		out.push_back(kTab[(v >> 6) & 0x3Fu]);
		out.push_back('=');
	}
	return out;
}

ScopeStore::~ScopeStore()
{
	close();
}

int ScopeStore::open(const std::string &root_dir, std::string *err)
{
	close();
	if (root_dir.empty()) {
		set_err(err, "scope store root directory is empty");
		return -EINVAL;
	}

	std::string clean_root;
	if (int rc = normalize_scope_root(root_dir, clean_root, err); rc != 0)
		return rc;
	bool shared_tmp = false;
	if (int rc = ensure_safe_scope_root(clean_root, shared_tmp, err); rc != 0)
		return rc;
	if (int rc = ensure_safe_scope_dir_single((fs::path(clean_root) / "traces").string(), shared_tmp, err); rc != 0)
		return rc;
	if (int rc = ensure_safe_scope_dir_single((fs::path(clean_root) / "checkpoints").string(), shared_tmp, err);
	    rc != 0)
		return rc;

	const fs::path db_path = fs::path(clean_root) / "scope.sqlite3";
	for (const char *db_file : {"scope.sqlite3", "scope.sqlite3-wal", "scope.sqlite3-shm"}) {
		const fs::path fpath = fs::path(clean_root) / db_file;
		struct stat db_st{};
		if (::lstat(fpath.c_str(), &db_st) == 0) {
			if (S_ISLNK(db_st.st_mode) || !S_ISREG(db_st.st_mode)) {
				set_err(err, std::string("refusing to open non-regular ") + db_file + ": " +
						     fpath.string());
				return -EACCES;
			}
			if (shared_tmp && db_st.st_uid != ::geteuid()) {
				set_err(err, std::string(db_file) + " in shared temp dir is not owned by current user: " +
						     fpath.string());
				return -EACCES;
			}
		} else if (errno != ENOENT) {
			const int e = errno;
			set_err(err, std::string("failed to stat ") + db_file + ": " + std::strerror(e));
			return -e;
		}
	}
	sqlite3 *db = nullptr;
	const int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
	if (sqlite3_open_v2(db_path.c_str(), &db, flags, nullptr) != SQLITE_OK) {
		set_err(err, std::string("failed to open scope.sqlite3: ") +
				     (db ? sqlite3_errmsg(db) : "out of memory"));
		if (db)
			sqlite3_close(db);
		return -EIO;
	}

	int rc = exec_sql(db, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;", err);
	if (rc == 0)
		rc = exec_sql(db, kSchemaSql, err);
	if (rc != 0) {
		sqlite3_close(db);
		return rc;
	}

	{
		std::lock_guard<std::mutex> lk(db_mu_);
		root_dir_ = clean_root;
		db_       = db;
	}
	{
		std::lock_guard<std::mutex> qlk(q_mu_);
		writer_stop_ = false;
		writer_busy_ = false;
		write_q_.clear();
	}
	writer_thread_ = std::thread(&ScopeStore::writer_loop, this);
	return 0;
}

void ScopeStore::close()
{
	if (writer_thread_.joinable()) {
		{
			std::lock_guard<std::mutex> lk(q_mu_);
			writer_stop_ = true;
		}
		q_cv_.notify_all();
		writer_thread_.join();
	}
	std::lock_guard<std::mutex> lk(db_mu_);
	if (db_) {
		sqlite3_close(db_);
		db_ = nullptr;
	}
	root_dir_.clear();
}

bool ScopeStore::is_open() const
{
	std::lock_guard<std::mutex> lk(db_mu_);
	return db_ != nullptr;
}

std::string ScopeStore::root_dir() const
{
	std::lock_guard<std::mutex> lk(db_mu_);
	return root_dir_;
}

void ScopeStore::flush()
{
	std::unique_lock<std::mutex> lk(q_mu_);
	q_drained_cv_.wait(lk, [&]() { return write_q_.empty() && !writer_busy_; });
}

void ScopeStore::writer_loop()
{
	for (;;) {
		ScopeTraceWrite item;
		{
			std::unique_lock<std::mutex> lk(q_mu_);
			q_cv_.wait(lk, [&]() { return !write_q_.empty() || writer_stop_; });
			if (write_q_.empty()) {
				writer_busy_ = false;
				q_drained_cv_.notify_all();
				if (writer_stop_)
					return;
				continue;
			}
			item = std::move(write_q_.front());
			write_q_.pop_front();
			writer_busy_ = true;
		}

		{
			std::lock_guard<std::mutex> dlk(db_mu_);
			if (db_) {
				std::string ignored;
				(void)persist_trace_locked(item, &ignored);
			}
		}

		{
			std::lock_guard<std::mutex> lk(q_mu_);
			writer_busy_ = false;
			if (write_q_.empty())
				q_drained_cv_.notify_all();
		}
	}
}

std::string ScopeStore::resolve_canonical_locked(const std::string &model_or_ckpt_id) const
{
	if (!db_ || model_or_ckpt_id.empty())
		return model_or_ckpt_id;

	SqlStmt st;
	if (st.prepare(db_, "SELECT checkpoint_id, linked_to FROM models WHERE model_id=?1 OR checkpoint_id=?1 LIMIT 1;") != 0)
		return model_or_ckpt_id;
	sqlite3_bind_text(st.get(), 1, model_or_ckpt_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) == SQLITE_ROW) {
		const std::string ckpt   = col_text(st.get(), 0);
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
	const int64_t ts       = rec.updated_at > 0 ? rec.updated_at : now_epoch_sec();

	SqlStmt st;
	int rc = st.prepare(db_,
			    "INSERT INTO models(model_id, checkpoint_id, n_layers, d_model, n_experts, top_k, "
			    "hc_mult, has_ple, linked_to, active_lens, active_lens_step, steer_enabled, updated_at) "
			    "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13) "
			    "ON CONFLICT(model_id) DO UPDATE SET "
			    "checkpoint_id=excluded.checkpoint_id, n_layers=excluded.n_layers, d_model=excluded.d_model, "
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
	sqlite3_bind_text(st.get(), 10, rec.active_lens.empty() ? "logit" : rec.active_lens.c_str(), -1, SQLITE_TRANSIENT);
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
	if (st.prepare(db_,
		       "SELECT model_id, checkpoint_id, n_layers, d_model, n_experts, top_k, hc_mult, has_ple, "
		       "linked_to, active_lens, active_lens_step, steer_enabled, updated_at "
		       "FROM models WHERE model_id=?1;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_ROW)
		return -ENOENT;

	out = hydrate_model_row(st.get());
	return 0;
}

int ScopeStore::set_model_link(const std::string &model_id,
			       const std::string &target_model_or_ckpt,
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
	if (q_self.prepare(db_, "SELECT checkpoint_id, n_layers, d_model FROM models WHERE model_id=?1;", err) != 0) {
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
	const int64_t self_layers   = sqlite3_column_int64(q_self.get(), 1);
	const int64_t self_d        = sqlite3_column_int64(q_self.get(), 2);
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
		sqlite3_bind_text(q_tgt.get(), 1, target_model_or_ckpt.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(q_tgt.get()) != SQLITE_ROW) {
			rollback();
			set_err(err, "link target model not found: " + target_model_or_ckpt);
			return -ENOENT;
		}
		const std::string tgt_ckpt   = col_text(q_tgt.get(), 0);
		const std::string tgt_linked = col_text(q_tgt.get(), 1);
		const int64_t tgt_layers     = sqlite3_column_int64(q_tgt.get(), 2);
		const int64_t tgt_d          = sqlite3_column_int64(q_tgt.get(), 3);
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
		if (upd.prepare(db_, "UPDATE models SET linked_to=?1, updated_at=?2 WHERE model_id=?3;", err) != 0) {
			rollback();
			return -EIO;
		}
		sqlite3_bind_text(upd.get(), 1, resolved_target.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(upd.get(), 2, ts);
		sqlite3_bind_text(upd.get(), 3, model_id.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(upd.get()) != SQLITE_DONE) {
			rollback();
			set_err(err, std::string("failed to update model link: ") + sqlite3_errmsg(db_));
			return -EIO;
		}
	}

	/* Re-point any followers previously linked to self_ckpt so links stay flat (<= 1 hop) and acyclic. */
	if (!resolved_target.empty() && !self_ckpt.empty()) {
		SqlStmt repoint;
		if (repoint.prepare(db_,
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
			set_err(err, std::string("failed to repoint linked followers: ") + sqlite3_errmsg(db_));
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
	if (st.prepare(db_,
		       "SELECT model_id, checkpoint_id, n_layers, d_model, n_experts, top_k, hc_mult, has_ple, "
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

int ScopeStore::set_active_lens(const std::string &model_id,
				const std::string &lens_name,
				int32_t lens_step)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || model_id.empty())
		return -EINVAL;
	SqlStmt st;
	if (st.prepare(db_, "UPDATE models SET active_lens=?1, active_lens_step=?2, updated_at=?3 WHERE model_id=?4;") != 0)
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
	if (st.prepare(db_, "UPDATE models SET steer_enabled=?1, updated_at=?2 WHERE model_id=?3;") != 0)
		return -EIO;
	sqlite3_bind_int(st.get(), 1, enabled ? 1 : 0);
	sqlite3_bind_int64(st.get(), 2, now_epoch_sec());
	sqlite3_bind_text(st.get(), 3, model_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_DONE)
		return -EIO;
	return sqlite3_changes(db_) > 0 ? 0 : -ENOENT;
}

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

	const std::string raw_ckpt = trace.checkpoint_id.empty() ? trace.model_id : trace.checkpoint_id;
	const std::string canon_ckpt = resolve_canonical_locked(raw_ckpt);
	const uint32_t reply_count = static_cast<uint32_t>(trace.reply_tokens.size());
	size_t per_tok          = 0u;
	size_t expected_entries = 0u;
	const bool has_routing  = (trace.n_moe_layers > 0u && trace.expert_k > 0u && reply_count > 0u &&
				   checked_mul_size(static_cast<size_t>(trace.n_moe_layers),
						    static_cast<size_t>(trace.expert_k), per_tok) &&
				   checked_mul_size(static_cast<size_t>(reply_count), per_tok, expected_entries) &&
				   trace.routing_ids.size() == expected_entries &&
				   trace.routing_shares.size() == expected_entries);

	std::string routing_rel;
	fs::path routing_full_path;
	if (has_routing) {
		const std::string safe_id = sanitize_component(trace.trace_id);
		routing_rel = "traces/" + safe_id + "_" + fnv1a_64_hex(trace.trace_id) + ".routing.bin";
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
		rc = ins.prepare(db_,
				 "INSERT INTO traces("
				 "trace_id, rid, client_id, model_id, checkpoint_id, created_at, "
				 "prompt_tokens, reply_tokens, reply_count, capped_at, steer_label, "
				 "edit_of, edit_at, routing_file, n_moe_layers, expert_k, lens_step, decode_tps) "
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
			sqlite3_bind_blob(ins.get(), 7, trace.prompt_tokens.data(),
					  static_cast<int>(trace.prompt_tokens.size() * sizeof(int32_t)),
					  SQLITE_TRANSIENT);
		} else {
			sqlite3_bind_null(ins.get(), 7);
		}
		if (!trace.reply_tokens.empty()) {
			sqlite3_bind_blob(ins.get(), 8, trace.reply_tokens.data(),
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
		rc = write_routing_slab_atomic(routing_full_path, trace.routing_ids, trace.routing_shares, err);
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
			uint64_t n_tokens   = 0u;
			double   weight_sum = 0.0;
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
				const size_t base = (static_cast<size_t>(t) * trace.n_moe_layers + l) * trace.expert_k;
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
						  return a.second != b.second ? a.second > b.second : a.first < b.first;
					  });
				for (size_t i = 0u; i < active.size(); i++) {
					auto &ed = exp_deltas[{l, active[i].first}];
					ed.n_tokens++;
					ed.weight_sum += static_cast<double>(active[i].second) / 255.0;
					if (i < kTopTokenExpertRank)
						exp_tok_deltas[{l, active[i].first, tid}]++;
					for (size_t j = i + 1u; j < active.size(); j++) {
						const uint32_t e1 = std::min(active[i].first, active[j].first);
						const uint32_t e2 = std::max(active[i].first, active[j].first);
						if (e1 != e2)
							cooccur_deltas[{l, e1, e2}]++;
					}
				}
			}
		}

		SqlStmt st_tok, st_exp, st_etok, st_co;
		if (st_tok.prepare(db_,
				   "INSERT INTO token_totals(checkpoint_id, session_id, token_id, count) "
				   "VALUES(?1,?2,?3,?4) "
				   "ON CONFLICT(checkpoint_id, session_id, token_id) DO UPDATE SET count=count+excluded.count;",
				   err) != 0 ||
		    st_exp.prepare(db_,
				   "INSERT INTO expert_totals(checkpoint_id, session_id, layer, expert_id, n_tokens, weight_sum) "
				   "VALUES(?1,?2,?3,?4,?5,?6) "
				   "ON CONFLICT(checkpoint_id, session_id, layer, expert_id) DO UPDATE SET "
				   "n_tokens=n_tokens+excluded.n_tokens, weight_sum=weight_sum+excluded.weight_sum;",
				   err) != 0 ||
		    st_etok.prepare(db_,
				    "INSERT INTO expert_tokens(checkpoint_id, session_id, layer, expert_id, token_id, count) "
				    "VALUES(?1,?2,?3,?4,?5,?6) "
				    "ON CONFLICT(checkpoint_id, session_id, layer, expert_id, token_id) DO UPDATE SET "
				    "count=count+excluded.count;",
				    err) != 0 ||
		    st_co.prepare(db_,
				  "INSERT INTO expert_cooccur(checkpoint_id, session_id, layer, e1, e2, count) "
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
				sqlite3_bind_text(st_tok.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
				sqlite3_bind_text(st_tok.get(), 2, sess.c_str(), -1, SQLITE_TRANSIENT);
				sqlite3_bind_int(st_tok.get(), 3, tid);
				sqlite3_bind_int64(st_tok.get(), 4, static_cast<int64_t>(cnt));
				if (sqlite3_step(st_tok.get()) != SQLITE_DONE) {
					rollback();
					return -EIO;
				}
			}
			for (const auto &[key, ed] : exp_deltas) {
				st_exp.reset();
				sqlite3_bind_text(st_exp.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
				sqlite3_bind_text(st_exp.get(), 2, sess.c_str(), -1, SQLITE_TRANSIENT);
				sqlite3_bind_int64(st_exp.get(), 3, key.first);
				sqlite3_bind_int64(st_exp.get(), 4, key.second);
				sqlite3_bind_int64(st_exp.get(), 5, static_cast<int64_t>(ed.n_tokens));
				sqlite3_bind_double(st_exp.get(), 6, ed.weight_sum);
				if (sqlite3_step(st_exp.get()) != SQLITE_DONE) {
					rollback();
					return -EIO;
				}
			}
			for (const auto &[key, cnt] : exp_tok_deltas) {
				st_etok.reset();
				sqlite3_bind_text(st_etok.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
				sqlite3_bind_text(st_etok.get(), 2, sess.c_str(), -1, SQLITE_TRANSIENT);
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
				sqlite3_bind_text(st_co.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
				sqlite3_bind_text(st_co.get(), 2, sess.c_str(), -1, SQLITE_TRANSIENT);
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
		if (qm.prepare(db_, "SELECT n_experts FROM models WHERE checkpoint_id=?1 OR model_id=?2 LIMIT 1;") == 0) {
			sqlite3_bind_text(qm.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
			sqlite3_bind_text(qm.get(), 2, trace.model_id.c_str(), -1, SQLITE_TRANSIENT);
			if (sqlite3_step(qm.get()) == SQLITE_ROW) {
				const uint32_t model_e = col_u32_clamped(qm.get(), 0);
				if (model_e > num_experts)
					num_experts = model_e;
			}
		}

		SqlStmt qtot, qgrid;
		if (qtot.prepare(db_, "SELECT COALESCE(SUM(count), 0) FROM token_totals WHERE checkpoint_id=?1 AND session_id='';") == 0 &&
		    qgrid.prepare(db_, "SELECT sample_tokens, pos_json FROM expert_grids WHERE checkpoint_id=?1 AND layer=?2;") == 0) {
			sqlite3_bind_text(qtot.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
			uint64_t total_toks = 0u;
			if (sqlite3_step(qtot.get()) == SQLITE_ROW)
				total_toks = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(qtot.get(), 0)));
			if (total_toks >= kGridMinSampleTokens) {
				std::vector<uint32_t> layers_to_update;
				for (uint32_t l = 0u; l < trace.n_moe_layers; l++) {
					qgrid.reset();
					sqlite3_bind_text(qgrid.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
					sqlite3_bind_int64(qgrid.get(), 2, l);
					uint64_t prev_sample  = 0u;
					size_t   prev_experts = 0u;
					if (sqlite3_step(qgrid.get()) == SQLITE_ROW) {
						prev_sample = static_cast<uint64_t>(
							std::max<int64_t>(0, sqlite3_column_int64(qgrid.get(), 0)));
						JsonValue pj;
						if (json_parse(col_text(qgrid.get(), 1), pj) == 0 && pj.is_array())
							prev_experts = pj.as_array().size();
					}
					if (prev_sample == 0u || total_toks >= prev_sample * 2u ||
					    prev_experts != num_experts) {
						layers_to_update.push_back(l);
					}
				}
				if (!layers_to_update.empty() && exec_sql(db_, "BEGIN IMMEDIATE;") == 0) {
					bool grid_ok = true;
					for (uint32_t l : layers_to_update) {
						ExpertGridResult ignored;
						if (recompute_expert_grid_locked(canon_ckpt, l, num_experts, ignored, nullptr) != 0) {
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
	if (st.prepare(db_,
		       "SELECT trace_id, rid, client_id, model_id, checkpoint_id, created_at, "
		       "prompt_tokens, reply_tokens, reply_count, capped_at, steer_label, "
		       "edit_of, edit_at, routing_file, n_moe_layers, expert_k, lens_step, decode_tps "
		       "FROM traces WHERE trace_id=?1 OR rid=?1 LIMIT 1;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, trace_id_or_rid.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_ROW)
		return -ENOENT;

	out.trace_id      = col_text(st.get(), 0);
	out.rid           = col_text(st.get(), 1);
	out.client_id     = col_text(st.get(), 2);
	out.model_id      = col_text(st.get(), 3);
	out.checkpoint_id = col_text(st.get(), 4);
	out.created_at    = sqlite3_column_int64(st.get(), 5);
	out.prompt_tokens = col_i32_blob(st.get(), 6);
	out.reply_tokens  = col_i32_blob(st.get(), 7);
	out.reply_count   = col_u32_clamped(st.get(), 8);
	out.capped_at     = sqlite3_column_int(st.get(), 9);
	out.steer_label   = col_text(st.get(), 10);
	out.edit_of       = col_text(st.get(), 11);
	out.edit_at       = sqlite3_column_int(st.get(), 12);
	out.routing_file  = col_text(st.get(), 13);
	out.n_moe_layers  = col_u32_clamped(st.get(), 14);
	out.expert_k      = col_u32_clamped(st.get(), 15);
	out.prompt_count  = static_cast<uint32_t>(out.prompt_tokens.size());
	out.lens_step     = sqlite3_column_int(st.get(), 16);
	out.decode_tps    = sqlite3_column_double(st.get(), 17);
	return 0;
}

std::vector<ScopeTraceRecord> ScopeStore::list_traces(const std::string &model_id, uint32_t limit) const
{
	std::vector<ScopeTraceRecord> out;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return out;

	SqlStmt st;
	const char *sql = model_id.empty()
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
		r.trace_id      = col_text(st.get(), 0);
		r.rid           = col_text(st.get(), 1);
		r.client_id     = col_text(st.get(), 2);
		r.model_id      = col_text(st.get(), 3);
		r.checkpoint_id = col_text(st.get(), 4);
		r.created_at    = sqlite3_column_int64(st.get(), 5);
		r.reply_count   = col_u32_clamped(st.get(), 6);
		r.capped_at     = sqlite3_column_int(st.get(), 7);
		r.steer_label   = col_text(st.get(), 8);
		r.edit_of       = col_text(st.get(), 9);
		r.edit_at       = sqlite3_column_int(st.get(), 10);
		r.routing_file  = col_text(st.get(), 11);
		r.n_moe_layers  = col_u32_clamped(st.get(), 12);
		r.expert_k      = col_u32_clamped(st.get(), 13);
		r.lens_step     = sqlite3_column_int(st.get(), 14);
		r.decode_tps    = sqlite3_column_double(st.get(), 15);
		r.prompt_count  = col_u32_clamped(st.get(), 16);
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
				"SELECT trace_id, routing_file FROM traces WHERE trace_id=?1 OR rid=?1 LIMIT 1;",
				err) != 0)
			return -EIO;
		sqlite3_bind_text(sel.get(), 1, trace_id_or_rid.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(sel.get()) != SQLITE_ROW) {
			set_err(err, "trace not found: " + trace_id_or_rid);
			return -ENOENT;
		}
		trace_id     = col_text(sel.get(), 0);
		routing_file = col_text(sel.get(), 1);
		root         = root_dir_;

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
		const fs::path full_path  = fs::path(root) / routing_file;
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

int ScopeStore::read_trace_routing(const std::string &trace_id_or_rid,
				   uint32_t max_tokens,
				   TraceRoutingSlice &out) const
{
	out = TraceRoutingSlice{};
	std::string root;
	std::string routing_file;
	uint32_t reply_count  = 0u;
	uint32_t n_moe_layers = 0u;
	uint32_t expert_k     = 0u;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (!db_ || trace_id_or_rid.empty())
			return -EINVAL;
		SqlStmt st;
		if (st.prepare(db_,
			       "SELECT reply_count, routing_file, n_moe_layers, expert_k "
			       "FROM traces WHERE trace_id=?1 OR rid=?1 LIMIT 1;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, trace_id_or_rid.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(st.get()) != SQLITE_ROW)
			return -ENOENT;
		reply_count  = col_u32_clamped(st.get(), 0);
		routing_file = col_text(st.get(), 1);
		n_moe_layers = col_u32_clamped(st.get(), 2);
		expert_k     = col_u32_clamped(st.get(), 3);
		root         = root_dir_;
	}

	if (routing_file.empty() || n_moe_layers == 0u || expert_k == 0u || reply_count == 0u)
		return -ENOENT;
	if (root.empty() || !is_safe_routing_rel(routing_file))
		return -EINVAL;

	size_t per_tok       = 0u;
	size_t total_entries = 0u;
	size_t ids_total_sz  = 0u;
	size_t expected_sz   = 0u;
	if (!checked_mul_size(static_cast<size_t>(n_moe_layers), static_cast<size_t>(expert_k), per_tok) ||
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

	const uint32_t want_n = (max_tokens == 0u || max_tokens >= reply_count)
					? reply_count
					: max_tokens;
	const uint32_t start       = reply_count - want_n;
	const size_t slice_entries = static_cast<size_t>(want_n) * per_tok;
	const size_t start_entries = static_cast<size_t>(start) * per_tok;

	std::vector<uint8_t> raw_ids(slice_entries * 2u);
	std::vector<uint8_t> raw_shares(slice_entries);

	ifs.seekg(static_cast<std::streamoff>(start_entries * 2u), std::ios::beg);
	if (!ifs.read(reinterpret_cast<char *>(raw_ids.data()), static_cast<std::streamsize>(raw_ids.size())))
		return -EIO;
	ifs.seekg(static_cast<std::streamoff>(ids_total_sz + start_entries), std::ios::beg);
	if (!ifs.read(reinterpret_cast<char *>(raw_shares.data()), static_cast<std::streamsize>(raw_shares.size())))
		return -EIO;

	out.start = start;
	out.n     = want_n;
	out.L     = n_moe_layers;
	out.k     = expert_k;
	out.ids.resize(slice_entries);
	for (size_t i = 0u; i < slice_entries; i++) {
		out.ids[i] = static_cast<uint16_t>(raw_ids[2u * i]) |
			     static_cast<uint16_t>(static_cast<uint16_t>(raw_ids[2u * i + 1u]) << 8);
	}
	out.shares = std::move(raw_shares);
	return 0;
}

std::vector<LensStepTiming> ScopeStore::recent_lens_timings(const std::string &model_id, uint32_t window) const
{
	std::vector<LensStepTiming> out;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_ || model_id.empty())
		return out;

	SqlStmt st;
	if (st.prepare(db_,
		       "SELECT lens_step, decode_tps FROM traces "
		       "WHERE model_id=?1 AND decode_tps > 0.0 AND lens_step >= -1 "
		       "ORDER BY created_at DESC LIMIT ?2;") != 0)
		return out;
	sqlite3_bind_text(st.get(), 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 2, std::max<uint32_t>(1u, window) * 4u);

	struct Acc {
		double   sum_tps = 0.0;
		uint32_t cnt     = 0u;
	};
	std::map<int32_t, Acc> by_step;
	while (sqlite3_step(st.get()) == SQLITE_ROW) {
		const int32_t step = sqlite3_column_int(st.get(), 0);
		const double  tps  = sqlite3_column_double(st.get(), 1);
		auto &a = by_step[step];
		if (a.cnt < window) {
			a.sum_tps += tps;
			a.cnt++;
		}
	}
	for (const auto &[step, a] : by_step) {
		if (a.cnt > 0u)
			out.push_back(LensStepTiming{step, a.sum_tps / static_cast<double>(a.cnt), a.cnt});
	}
	return out;
}

int ScopeStore::query_expert_specialists(const std::string &checkpoint_or_model,
					 const std::string &session_id,
					 uint32_t layer,
					 const std::function<std::string(int32_t)> &decode_tok,
					 ExpertSpecialistsResult &out,
					 uint32_t min_tokens) const
{
	out = ExpertSpecialistsResult{};
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;

	const std::string canon = resolve_canonical_locked(checkpoint_or_model);
	const uint32_t floor_n  = (min_tokens > 0u)
					  ? min_tokens
					  : (session_id.empty() ? kDefaultMinTokensAll : kDefaultMinTokensSession);

	/* Total tokens & per-token background probabilities */
	std::unordered_map<int32_t, uint64_t> tok_total;
	uint64_t grand_tokens = 0u;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT token_id, count FROM token_totals WHERE checkpoint_id=?1 AND session_id=?2;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const int32_t tid = sqlite3_column_int(st.get(), 0);
			const uint64_t c  = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			tok_total[tid] = c;
			grand_tokens  += c;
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
		if (st.prepare(db_,
			       "SELECT expert_id, n_tokens FROM expert_totals "
			       "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3 AND n_tokens>=?4;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		sqlite3_bind_int64(st.get(), 4, floor_n);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t eid = static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint64_t n   = static_cast<uint64_t>(sqlite3_column_int64(st.get(), 1));
			exp_n[eid] = n;
		}
	}
	if (exp_n.empty())
		return 0;

	/* Expert-token counts for lift = (c / n_e) / (tot_t / grand_tokens) */
	struct TokScore {
		int32_t  tid;
		double   lift;
		uint64_t cnt;
	};
	std::map<uint32_t, std::vector<TokScore>> by_exp;
	{
		SqlStmt st;
		if (st.prepare(db_,
			       "SELECT expert_id, token_id, count FROM expert_tokens "
			       "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t eid = static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			auto eit = exp_n.find(eid);
			if (eit == exp_n.end())
				continue;
			const int32_t tid = sqlite3_column_int(st.get(), 1);
			const uint64_t c  = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 2)));
			auto tit = tok_total.find(tid);
			if (tit == tok_total.end() || tit->second == 0u || c == 0u)
				continue;
			const double p_t_given_e = static_cast<double>(c) / static_cast<double>(eit->second);
			const double p_t         = static_cast<double>(tit->second) / static_cast<double>(grand_tokens);
			const double lift        = p_t_given_e / p_t;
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
				entry.top.push_back(decode_tok ? decode_tok(vec[i].tid)
							       : ("#" + std::to_string(vec[i].tid)));
			}
		}
		out.experts.push_back(std::move(entry));
	}
	return 0;
}

int ScopeStore::query_expert_detail(const std::string &checkpoint_or_model,
				    const std::string &session_id,
				    uint32_t layer,
				    uint32_t expert_id,
				    const std::function<std::string(int32_t)> &decode_tok,
				    ExpertDetailResult &out,
				    uint32_t min_tokens) const
{
	out   = ExpertDetailResult{};
	out.e = expert_id;
	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;

	const std::string canon = resolve_canonical_locked(checkpoint_or_model);
	const uint32_t floor_n  = (min_tokens > 0u)
					  ? min_tokens
					  : (session_id.empty() ? kDefaultMinTokensAll : kDefaultMinTokensSession);

	std::unordered_map<int32_t, uint64_t> tok_total;
	uint64_t grand_tokens = 0u;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT token_id, count FROM token_totals WHERE checkpoint_id=?1 AND session_id=?2;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const int32_t tid = sqlite3_column_int(st.get(), 0);
			const uint64_t c  = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			tok_total[tid] = c;
			grand_tokens  += c;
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
		if (st.prepare(db_,
			       "SELECT expert_id, n_tokens FROM expert_totals "
			       "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3;") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t eid = static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint64_t n   = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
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
	out.n     = self_it->second;
	out.share = static_cast<double>(out.n) / static_cast<double>(grand_tokens);

	auto load_top_tokens = [&](uint32_t eid, uint64_t n_e, size_t max_k) -> std::vector<ExpertTopToken> {
		std::vector<ExpertTopToken> res;
		if (n_e == 0u)
			return res;
		SqlStmt st;
		if (st.prepare(db_,
			       "SELECT token_id, count FROM expert_tokens "
			       "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3 AND expert_id=?4;") != 0)
			return res;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		sqlite3_bind_int64(st.get(), 4, eid);
		struct Raw {
			int32_t  tid;
			double   lift;
			uint64_t cnt;
		};
		std::vector<Raw> rows;
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const int32_t tid = sqlite3_column_int(st.get(), 0);
			const uint64_t c  = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			auto tit = tok_total.find(tid);
			if (tit == tok_total.end() || tit->second == 0u || c == 0u)
				continue;
			const double lift = (static_cast<double>(c) / static_cast<double>(n_e)) /
					    (static_cast<double>(tit->second) / static_cast<double>(grand_tokens));
			rows.push_back(Raw{tid, lift, c});
		}
		std::sort(rows.begin(), rows.end(), [](const Raw &a, const Raw &b) {
			return a.lift != b.lift ? a.lift > b.lift : (a.cnt != b.cnt ? a.cnt > b.cnt : a.tid < b.tid);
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
		if (st.prepare(db_,
			       "SELECT CASE WHEN e1=?4 THEN e2 ELSE e1 END AS other, count "
			       "FROM expert_cooccur "
			       "WHERE checkpoint_id=?1 AND session_id=?2 AND layer=?3 AND (e1=?4 OR e2=?4);") != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_text(st.get(), 2, session_id.c_str(), -1, SQLITE_TRANSIENT);
		sqlite3_bind_int64(st.get(), 3, layer);
		sqlite3_bind_int64(st.get(), 4, expert_id);
		while (sqlite3_step(st.get()) == SQLITE_ROW) {
			const uint32_t other = static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint64_t co    = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
			auto oit = exp_n.find(other);
			if (oit == exp_n.end() || oit->second == 0u || co == 0u)
				continue;
			const double p_co   = static_cast<double>(co) / static_cast<double>(grand_tokens);
			const double p_self = static_cast<double>(out.n) / static_cast<double>(grand_tokens);
			const double p_oth  = static_cast<double>(oit->second) / static_cast<double>(grand_tokens);
			const double lift   = p_co / std::max(p_self * p_oth, 1e-12);
			out.overlaps.push_back(ExpertOverlapEntry{other, lift, co, {}});
		}
	}
	std::sort(out.overlaps.begin(), out.overlaps.end(),
		  [](const ExpertOverlapEntry &a, const ExpertOverlapEntry &b) {
			  return a.lift != b.lift ? a.lift > b.lift : (a.co != b.co ? a.co > b.co : a.e < b.e);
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

int ScopeStore::recompute_expert_grid_locked(const std::string &canon_ckpt,
					     uint32_t layer,
					     uint32_t num_experts,
					     ExpertGridResult &out,
					     std::string *err)
{
	out = ExpertGridResult{};
	if (!db_ || canon_ckpt.empty() || num_experts == 0u)
		return -EINVAL;

	uint64_t total_tokens = 0u;
	{
		SqlStmt st;
		if (st.prepare(db_, "SELECT COALESCE(SUM(count), 0) FROM token_totals WHERE checkpoint_id=?1 AND session_id='';", err) != 0)
			return -EIO;
		sqlite3_bind_text(st.get(), 1, canon_ckpt.c_str(), -1, SQLITE_TRANSIENT);
		if (sqlite3_step(st.get()) == SQLITE_ROW)
			total_tokens = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 0)));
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
			const uint32_t eid = static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			if (eid < num_experts)
				exp_n[eid] = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 1)));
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
			const uint32_t e1 = static_cast<uint32_t>(sqlite3_column_int64(st.get(), 0));
			const uint32_t e2 = static_cast<uint32_t>(sqlite3_column_int64(st.get(), 1));
			const uint64_t co = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 2)));
			if (e1 >= num_experts || e2 >= num_experts || e1 == e2 || co == 0u ||
			    exp_n[e1] == 0u || exp_n[e2] == 0u)
				continue;
			const double p_co = static_cast<double>(co) * inv_tot;
			const double p1   = static_cast<double>(exp_n[e1]) * inv_tot;
			const double p2   = static_cast<double>(exp_n[e2]) * inv_tot;
			const double pmi  = std::log(std::max(p_co / std::max(p1 * p2, 1e-12), 1e-12));
			const double ppmi = std::max(0.0, pmi);
			sim[static_cast<size_t>(e1) * num_experts + e2] = ppmi;
			sim[static_cast<size_t>(e2) * num_experts + e1] = ppmi;
		}
	}

	const uint32_t cols = (num_experts <= 32u)
				      ? std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(num_experts)))))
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
			"INSERT INTO expert_grids(checkpoint_id, layer, cols, rows, pos_json, sample_tokens, updated_at) "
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

	out.cols          = cols;
	out.rows          = rows;
	out.pos           = std::move(pos);
	out.num_experts   = num_experts;
	out.sample_tokens = total_tokens;
	return 0;
}

int ScopeStore::recompute_expert_grid(const std::string &checkpoint_or_model,
				      uint32_t layer,
				      uint32_t num_experts,
				      ExpertGridResult &out,
				      std::string *err)
{
	std::lock_guard<std::mutex> lk(db_mu_);
	const std::string canon = resolve_canonical_locked(checkpoint_or_model);
	return recompute_expert_grid_locked(canon, layer, num_experts, out, err);
}

int ScopeStore::get_expert_grid(const std::string &checkpoint_or_model,
				uint32_t layer,
				uint32_t num_experts,
				uint32_t n_layers,
				ExpertGridResult &out) const
{
	out             = ExpertGridResult{};
	out.num_experts = num_experts;
	out.n_layers    = n_layers;

	std::lock_guard<std::mutex> lk(db_mu_);
	if (!db_)
		return -EINVAL;
	const std::string canon = resolve_canonical_locked(checkpoint_or_model);

	SqlStmt st;
	if (st.prepare(db_,
		       "SELECT cols, rows, pos_json, sample_tokens FROM expert_grids "
		       "WHERE checkpoint_id=?1 AND layer=?2;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, canon.c_str(), -1, SQLITE_TRANSIENT);
	sqlite3_bind_int64(st.get(), 2, layer);
	if (sqlite3_step(st.get()) == SQLITE_ROW) {
		const uint32_t cached_cols      = col_u32_clamped(st.get(), 0);
		const uint32_t cached_rows      = col_u32_clamped(st.get(), 1);
		const std::string pos_json      = col_text(st.get(), 2);
		const uint64_t cached_samples   = static_cast<uint64_t>(
			std::max<int64_t>(0, sqlite3_column_int64(st.get(), 3)));
		JsonValue pj;
		if (json_parse(pos_json, pj) == 0 && pj.is_array()) {
			const auto &arr = pj.as_array();
			if (num_experts == 0u || arr.size() == num_experts) {
				out.cols          = cached_cols;
				out.rows          = cached_rows;
				out.sample_tokens = cached_samples;
				out.pos.reserve(arr.size());
				for (const auto &v : arr)
					out.pos.push_back(static_cast<uint32_t>(std::max<int64_t>(0, v.as_int())));
				if (out.num_experts == 0u)
					out.num_experts = static_cast<uint32_t>(out.pos.size());
				return 0;
			}
		}
	}

	/* Fallback deterministic number-order grid when no cached layout exists yet. */
	if (num_experts > 0u) {
		out.cols = (num_experts <= 32u)
				   ? std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(num_experts)))))
				   : 32u;
		out.rows = std::max<uint32_t>(1u, (num_experts + out.cols - 1u) / out.cols);
		out.pos.resize(num_experts);
		std::iota(out.pos.begin(), out.pos.end(), 0u);
	}
	return 0;
}

std::vector<LensCandidateInfo> ScopeStore::list_lenses(const std::string &model_or_ckpt,
						       uint32_t n_layers,
						       uint32_t d_model) const
{
	std::vector<LensCandidateInfo> out;
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty())
			return out;
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty())
		return out;

	const fs::path lenses_dir = fs::path(root) / "checkpoints" / sanitize_component(canon) / "lenses";
	std::error_code ec;
	if (!fs::exists(lenses_dir, ec) || !fs::is_directory(lenses_dir, ec))
		return out;

	for (const auto &ent : fs::directory_iterator(lenses_dir, ec)) {
		if (ec || !ent.is_directory())
			continue;
		const fs::path dir = ent.path();
		if (!fs::exists(dir / "jlens.safetensors", ec) && !fs::exists(dir / "lens.safetensors", ec))
			continue;
		LensCandidateInfo info;
		info.name = dir.filename().string();
		info.dir  = dir.string();

		if (n_layers > 0u && d_model > 0u) {
			LoadedJlens jl;
			if (jl.load_from_dir(dir.string(), n_layers, d_model) != 0)
				continue;
			info.name          = jl.name;
			info.source        = jl.source;
			info.hf_model      = jl.hf_model;
			info.n_prompts     = jl.n_prompts;
			info.hit10         = jl.hit10;
			info.fitted_layers = jl.fitted_layer_count();
			info.has_edit_band = jl.has_edit_band;
			info.edit_band_lo  = jl.edit_band_lo;
			info.edit_band_hi  = jl.edit_band_hi;
		} else {
			const fs::path mp = dir / "meta.json";
			if (fs::exists(mp, ec)) {
				std::ifstream mfs(mp);
				std::ostringstream ss;
				ss << mfs.rdbuf();
				JsonValue mj;
				if (json_parse(ss.str(), mj) == 0 && mj.is_object()) {
					if (const auto *v = mj.find("name"); v && v->is_string() && !v->as_string().empty())
						info.name = v->as_string();
					if (const auto *v = mj.find("source"); v && v->is_string())
						info.source = v->as_string();
					if (const auto *v = mj.find("hf_model"); v && v->is_string())
						info.hf_model = v->as_string();
					if (const auto *v = mj.find("n_prompts"); v && v->is_number() && v->as_int() >= 0)
						info.n_prompts = static_cast<uint32_t>(v->as_int());
					if (const auto *v = mj.find("hit10"); v && v->is_number())
						info.hit10 = static_cast<float>(v->as_double());
				}
			}
		}
		out.push_back(std::move(info));
	}

	std::sort(out.begin(), out.end(), [](const LensCandidateInfo &a, const LensCandidateInfo &b) {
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
	return (fs::path(root_dir_) / "checkpoints" / sanitize_component(canon) / "lenses").string();
}

uint32_t ScopeStore::count_concepts(const std::string &model_or_ckpt) const
{
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty())
			return 0u;
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty())
		return 0u;
	const fs::path cdir = fs::path(root) / "checkpoints" / sanitize_component(canon) / "concepts";
	std::error_code ec;
	if (!fs::exists(cdir, ec) || !fs::is_directory(cdir, ec))
		return 0u;
	uint32_t count = 0u;
	for (const auto &ent : fs::directory_iterator(cdir, ec)) {
		if (ec || !ent.is_directory())
			continue;
		const fs::path dir = ent.path();
		if (fs::exists(dir / "vectors.safetensors", ec) || fs::exists(dir / "profile.json", ec))
			count++;
	}
	return count;
}

int ScopeStore::import_from_metalscope(const std::string &metalscope_home,
				       const std::string &target_model_or_ckpt,
				       uint32_t expected_n_layers,
				       uint32_t expected_d_model,
				       MetalscopeImportReport &report,
				       std::string *err)
{
	report = MetalscopeImportReport{};
	if (metalscope_home.empty() || target_model_or_ckpt.empty() ||
	    expected_n_layers == 0u || expected_d_model == 0u) {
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
		root  = root_dir_;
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
		if (jl.load_from_dir(ldir.string(), expected_n_layers, expected_d_model, &lerr) != 0) {
			report.skipped++;
			report.warnings.push_back("skipped lens " + ldir.string() + ": " + lerr);
			continue;
		}
		const std::string safe_name = sanitize_component(jl.name.empty() ? ldir.filename().string() : jl.name);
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
		if (read_scope_safetensors((cdir / "vectors.safetensors").string(), tensors, &terr) != 0) {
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
				if (l >= expected_n_layers || t.shape.size() != 1u || t.shape[0] != expected_d_model) {
					shape_ok = false;
					break;
				}
				valid_layers++;
			}
		}
		if (!shape_ok || valid_layers == 0u) {
			report.skipped++;
			report.warnings.push_back("skipped concept " + cdir.string() + ": shape mismatch");
			continue;
		}
		const std::string safe_name = sanitize_component(cdir.filename().string());
		const fs::path dst_dir = ckpt_base / "concepts" / safe_name;
		fs::create_directories(dst_dir, ec);
		bool ok = copy_if_present(cdir / "vectors.safetensors", dst_dir / "vectors.safetensors");
		for (const char *jf : {"profile.json", "calibration.json", "chats.json", "corpus.json"})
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

namespace {

bool read_small_text_file(const fs::path &p, std::string &out)
{
	out.clear();
	std::error_code ec;
	if (!fs::exists(p, ec) || ec || fs::is_symlink(p, ec) || ec || !fs::is_regular_file(p, ec) || ec)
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
		std::error_code       ec;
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
		} else if (st.type() == fs::file_type::symlink || st.type() != fs::file_type::directory) {
			return false;
		}
	}
	return true;
}

} /* anonymous namespace */

std::vector<ScopeConceptSummary> ScopeStore::list_concepts(const std::string &model_or_ckpt,
							   bool *missing_norms_out) const
{
	if (missing_norms_out)
		*missing_norms_out = false;
	std::vector<ScopeConceptSummary> out;
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty())
			return out;
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty())
		return out;

	const fs::path cdir = fs::path(root) / "checkpoints" / sanitize_component(canon) / "concepts";
	if (!is_non_symlink_dir(cdir))
		return out;

	std::error_code ec;
	for (const auto &ent : fs::directory_iterator(cdir, ec)) {
		if (ec)
			break;
		if (ent.is_symlink(ec) || ec || !ent.is_directory(ec) || ec)
			continue;
		const fs::path    dir  = ent.path();
		const std::string name = dir.filename().string();
		if (!is_valid_steer_name(name))
			continue;
		const fs::path vec_path  = dir / "vectors.safetensors";
		const fs::path prof_path = dir / "profile.json";
		const bool     has_vec   = fs::exists(vec_path, ec) && !ec && !fs::is_symlink(vec_path, ec);
		const bool     has_prof  = fs::exists(prof_path, ec) && !ec && !fs::is_symlink(prof_path, ec);
		if (!has_vec && !has_prof)
			continue;

		ScopeConceptSummary s;
		s.name        = name;
		s.title       = name;
		s.model       = canon;
		s.has_vectors = has_vec;

		if (has_prof && read_small_text_file(prof_path, s.profile_json)) {
			JsonValue pj;
			std::string perr;
			if (json_parse(s.profile_json, pj, &perr) == 0 && pj.is_object()) {
				if (const JsonValue *v = pj.find("title"); v && v->is_string() && !v->as_string().empty())
					s.title = v->as_string();
				if (const JsonValue *v = pj.find("description"); v && v->is_string())
					s.description = v->as_string();
				if (const JsonValue *v = pj.find("model"); v && v->is_string() && !v->as_string().empty())
					s.model = v->as_string();
				if (const JsonValue *v = pj.find("texts"); v && v->is_string())
					s.texts = v->as_string();
				if (const JsonValue *v = pj.find("error"); v && v->is_string())
					s.error = v->as_string();
			} else {
				s.error = perr.empty() ? "invalid profile.json" : perr;
			}
		}

		(void)read_small_text_file(dir / "calibration.json", s.calibration_json);
		(void)read_small_text_file(dir / "chats.json", s.chats_json);

		if (has_vec) {
			std::map<std::string, ScopeTensor> tensors;
			std::string                        terr;
			if (read_scope_safetensors(vec_path.string(), tensors, &terr) == 0) {
				s.has_layer_norms = (tensors.find("layer_norms") != tensors.end());
				if (!s.has_layer_norms && missing_norms_out)
					*missing_norms_out = true;
			} else if (s.error.empty()) {
				s.error = terr.empty() ? "invalid vectors.safetensors" : terr;
			}
		}

		out.push_back(std::move(s));
	}

	std::sort(out.begin(), out.end(),
		  [](const ScopeConceptSummary &a, const ScopeConceptSummary &b) { return a.name < b.name; });
	return out;
}

int ScopeStore::get_concept_chats_json(const std::string &model_or_ckpt,
				       const std::string &name,
				       std::string &chats_json_out,
				       std::string *err) const
{
	chats_json_out.clear();
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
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
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	if (!path_chain_has_no_symlink(fs::path(root), {"checkpoints", safe_ckpt, "concepts", name, "chats.json"})) {
		set_err(err, "no saved calibration chats for concept: " + name);
		return -ENOENT;
	}
	const fs::path chats_path = fs::path(root) / "checkpoints" / safe_ckpt /
				    "concepts" / name / "chats.json";
	if (!read_small_text_file(chats_path, chats_json_out)) {
		set_err(err, "no saved calibration chats for concept: " + name);
		return -ENOENT;
	}
	return 0;
}

int ScopeStore::delete_concept(const std::string &model_or_ckpt,
			       const std::string &name,
			       std::string *canonical_ckpt_out,
			       std::string *err)
{
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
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
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	if (canonical_ckpt_out)
		*canonical_ckpt_out = canon;

	const std::string safe_ckpt = sanitize_component(canon);
	if (!path_chain_has_no_symlink(fs::path(root), {"checkpoints", safe_ckpt, "concepts", name})) {
		set_err(err, "concept not found: " + name);
		return -ENOENT;
	}
	const fs::path target = fs::path(root) / "checkpoints" / safe_ckpt / "concepts" / name;
	if (!is_non_symlink_dir(target)) {
		set_err(err, "concept not found: " + name);
		return -ENOENT;
	}

	/* Remove only regular files inside target (refuse symlinks or nested subdirectories). */
	std::error_code       ec;
	std::vector<fs::path> files_to_remove;
	for (const auto &ent : fs::directory_iterator(target, ec)) {
		if (ec) {
			set_err(err, "failed to enumerate concept directory: " + ec.message());
			return -EIO;
		}
		const fs::file_status st = ent.symlink_status(ec);
		if (ec || st.type() == fs::file_type::symlink || st.type() != fs::file_type::regular) {
			set_err(err, "refusing to delete non-regular entry inside concept directory");
			return -EPERM;
		}
		files_to_remove.push_back(ent.path());
	}
	for (const fs::path &fp : files_to_remove) {
		(void)fs::remove(fp, ec);
		if (ec) {
			set_err(err, "failed to delete concept file: " + ec.message());
			return -EIO;
		}
	}
	(void)fs::remove(target, ec);
	if (ec) {
		set_err(err, "failed to delete concept directory: " + ec.message());
		return -EIO;
	}
	return 0;
}

int ScopeStore::save_word_vectors(const std::string &model_or_ckpt,
				  const std::string &name,
				  const std::string &word,
				  int32_t token_id,
				  uint32_t band_lo,
				  uint32_t band_hi,
				  const std::map<std::string, ScopeTensor> &tensors,
				  std::string *err)
{
	if (!is_valid_steer_name(name) || tensors.empty()) {
		set_err(err, "invalid word vector name or empty tensors");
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
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}

	const std::string safe_ckpt         = sanitize_component(canon);
	const fs::path    ckpt_dir          = fs::path(root) / "checkpoints" / safe_ckpt;
	const fs::path    concept_collision = ckpt_dir / "concepts" / name;
	std::error_code   ec;
	const fs::file_status col_st = fs::symlink_status(concept_collision, ec);
	if (!ec && col_st.type() != fs::file_type::not_found) {
		set_err(err, "concept '" + name + "' already exists for this checkpoint");
		return -EEXIST;
	}

	if (!ensure_non_symlink_dir_chain(fs::path(root), {"checkpoints", safe_ckpt, "words", name})) {
		set_err(err, "failed to create safe word vector directory");
		return -EIO;
	}
	const fs::path word_dir = ckpt_dir / "words" / name;

	const fs::path vec_tmp  = word_dir / "vectors.safetensors.tmp";
	const fs::path vec_dst  = word_dir / "vectors.safetensors";
	int rc = write_scope_safetensors(vec_tmp.string(), tensors, err);
	if (rc != 0)
		return rc;
	fs::rename(vec_tmp, vec_dst, ec);
	if (ec) {
		(void)fs::remove(vec_tmp, ec);
		set_err(err, "failed to commit word vectors.safetensors");
		return -EIO;
	}

	JsonValue meta = JsonValue::make_object();
	meta["name"]     = name;
	meta["source"]   = "words";
	meta["word"]     = word;
	meta["token_id"] = static_cast<int64_t>(token_id);
	meta["model"]    = canon;
	JsonValue band   = JsonValue::make_array();
	band.push_back(JsonValue(static_cast<int64_t>(band_lo)));
	band.push_back(JsonValue(static_cast<int64_t>(band_hi)));
	meta["band"] = std::move(band);

	const fs::path meta_tmp = word_dir / "word.json.tmp";
	const fs::path meta_dst = word_dir / "word.json";
	{
		std::ofstream ofs(meta_tmp, std::ios::binary | std::ios::trunc);
		if (!ofs) {
			set_err(err, "failed to write word.json");
			return -EIO;
		}
		ofs << json_stringify(meta);
		if (!ofs.good()) {
			set_err(err, "failed to flush word.json");
			return -EIO;
		}
	}
	fs::rename(meta_tmp, meta_dst, ec);
	if (ec) {
		(void)fs::remove(meta_tmp, ec);
		set_err(err, "failed to commit word.json");
		return -EIO;
	}
	return 0;
}

int ScopeStore::load_steer_vectors(const std::string &model_or_ckpt,
				   const std::string &name,
				   std::map<std::string, ScopeTensor> &out_tensors,
				   bool &is_word_vector_out,
				   std::string *err) const
{
	out_tensors.clear();
	is_word_vector_out = false;
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid steer vector name");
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
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}

	const std::string safe_ckpt    = sanitize_component(canon);
	const fs::path    ckpt_dir     = fs::path(root) / "checkpoints" / safe_ckpt;
	const fs::path    concept_vecs = ckpt_dir / "concepts" / name / "vectors.safetensors";
	const fs::path    word_vecs    = ckpt_dir / "words" / name / "vectors.safetensors";
	if (path_chain_has_no_symlink(fs::path(root), {"checkpoints", safe_ckpt, "concepts", name, "vectors.safetensors"})) {
		is_word_vector_out = false;
		return read_scope_safetensors(concept_vecs.string(), out_tensors, err);
	}
	if (path_chain_has_no_symlink(fs::path(root), {"checkpoints", safe_ckpt, "words", name, "vectors.safetensors"})) {
		is_word_vector_out = true;
		return read_scope_safetensors(word_vecs.string(), out_tensors, err);
	}
	set_err(err, "steer vector not found: " + name);
	return -ENOENT;
}

int ScopeStore::get_lookup_cache(const std::string &trace_id,
				 uint32_t &ngram_out,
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
	if (st.prepare(db_, "SELECT ngram, payload_json FROM lookup_cache WHERE trace_id=?1 LIMIT 1;") != 0)
		return -EIO;
	sqlite3_bind_text(st.get(), 1, trace_id.c_str(), -1, SQLITE_TRANSIENT);
	if (sqlite3_step(st.get()) != SQLITE_ROW)
		return -ENOENT;
	ngram_out        = col_u32_clamped(st.get(), 0);
	payload_json_out = col_text(st.get(), 1);
	return 0;
}

int ScopeStore::put_lookup_cache(const std::string &trace_id,
				 uint32_t ngram,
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

static int write_text_file_atomic(const fs::path &dst, const std::string &content, std::string *err)
{
	std::error_code ec;
	const fs::path  tmp = dst.string() + ".tmp";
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
	const int64_t now     = now_epoch_sec();
	const int64_t started = rec.started_at > 0 ? rec.started_at : now;
	const int64_t updated = rec.updated_at > 0 ? rec.updated_at : now;
	SqlStmt       st;
	if (st.prepare(db_,
		       "INSERT INTO jobs(job_id, kind, name, model_id, origin, state_json, "
		       "started_at, updated_at, finished_at, outcome) "
		       "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) "
		       "ON CONFLICT(job_id) DO UPDATE SET kind=excluded.kind, name=excluded.name, "
		       "model_id=excluded.model_id, origin=excluded.origin, state_json=excluded.state_json, "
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
	sqlite3_bind_text(st.get(), 6, rec.state_json.empty() ? "{}" : rec.state_json.c_str(), -1, SQLITE_TRANSIENT);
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

static ScopeJobRecord read_job_row(sqlite3_stmt *st)
{
	ScopeJobRecord r;
	r.job_id      = col_text(st, 0);
	r.kind        = col_text(st, 1);
	r.name        = col_text(st, 2);
	r.model_id    = col_text(st, 3);
	r.origin      = col_text(st, 4);
	r.state_json  = col_text(st, 5);
	r.started_at  = sqlite3_column_int64(st, 6);
	r.updated_at  = sqlite3_column_int64(st, 7);
	r.finished_at = sqlite3_column_int64(st, 8);
	r.outcome     = col_text(st, 9);
	return r;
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
	if (st.prepare(db_,
		       "SELECT job_id, kind, name, model_id, origin, state_json, "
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
	if (st.prepare(db_,
		       "SELECT job_id, kind, name, model_id, origin, state_json, "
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
	JsonValue         st_obj;
	if (json_parse(raw, st_obj) != 0 || !st_obj.is_object())
		st_obj = JsonValue::make_object();
	st_obj["seen"] = JsonValue(true);
	const std::string updated_json = json_stringify(st_obj);

	SqlStmt upd;
	if (upd.prepare(db_, "UPDATE jobs SET state_json=?1, updated_at=?2 WHERE job_id=?3;") != 0) {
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
		if (sel.prepare(db_, "SELECT job_id, state_json FROM jobs WHERE outcome='';") != 0) {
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
		st_obj["phase"]   = JsonValue(std::string("interrupted"));
		st_obj["error"]   = JsonValue(std::string("interrupted by server restart or process exit"));
		st_obj["updated"] = JsonValue(static_cast<double>(now));
		const std::string patched = json_stringify(st_obj);
		SqlStmt           upd;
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

bool ScopeStore::has_word_vectors(const std::string &model_or_ckpt, const std::string &name) const
{
	if (!is_valid_steer_name(name))
		return false;
	const std::string cdir_s = checkpoint_dir(model_or_ckpt);
	if (cdir_s.empty())
		return false;
	std::error_code ec;
	return fs::exists(fs::path(cdir_s) / "words" / name, ec);
}

int ScopeStore::save_concept_artifacts(const std::string &model_or_ckpt,
				       const std::string &name,
				       const std::map<std::string, ScopeTensor> &vectors,
				       const std::string &profile_json,
				       const std::string &corpus_json,
				       std::string *err)
{
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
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
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	{
		std::error_code wec;
		if (fs::exists(fs::path(root) / "checkpoints" / safe_ckpt / "words" / name, wec)) {
			set_err(err, "a word steer with the same name already exists: " + name);
			return -EEXIST;
		}
	}
	if (!ensure_non_symlink_dir_chain(fs::path(root), {"checkpoints", safe_ckpt, "concepts", name})) {
		set_err(err, "failed to create safe concept directory");
		return -EIO;
	}
	const fs::path  cdir = fs::path(root) / "checkpoints" / safe_ckpt / "concepts" / name;
	std::error_code ec;
	if (!vectors.empty()) {
		const fs::path vtmp = cdir / "vectors.safetensors.tmp";
		const fs::path vdst = cdir / "vectors.safetensors";
		int rc = write_scope_safetensors(vtmp.string(), vectors, err);
		if (rc != 0)
			return rc;
		fs::rename(vtmp, vdst, ec);
		if (ec) {
			(void)fs::remove(vtmp, ec);
			set_err(err, "failed to commit concept vectors.safetensors");
			return -EIO;
		}
	}
	if (!profile_json.empty()) {
		int rc = write_text_file_atomic(cdir / "profile.json", profile_json, err);
		if (rc != 0)
			return rc;
	}
	if (!corpus_json.empty()) {
		int rc = write_text_file_atomic(cdir / "corpus.json", corpus_json, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int ScopeStore::save_concept_calibration(const std::string &model_or_ckpt,
					 const std::string &name,
					 const std::string &calibration_json,
					 const std::string &chats_json,
					 std::string *err)
{
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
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
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	if (!ensure_non_symlink_dir_chain(fs::path(root), {"checkpoints", safe_ckpt, "concepts", name})) {
		set_err(err, "failed to create safe concept directory");
		return -EIO;
	}
	const fs::path cdir = fs::path(root) / "checkpoints" / safe_ckpt / "concepts" / name;
	if (!calibration_json.empty()) {
		int rc = write_text_file_atomic(cdir / "calibration.json", calibration_json, err);
		if (rc != 0)
			return rc;
	}
	if (!chats_json.empty()) {
		int rc = write_text_file_atomic(cdir / "chats.json", chats_json, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int ScopeStore::save_learned_lens(const std::string &model_or_ckpt,
				  const std::string &lens_name,
				  const std::map<std::string, ScopeTensor> &tensors,
				  const std::string &meta_json,
				  std::string *err)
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
		root  = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	if (!ensure_non_symlink_dir_chain(fs::path(root), {"checkpoints", safe_ckpt, "lenses", lens_name})) {
		set_err(err, "failed to create safe lens directory");
		return -EIO;
	}
	const fs::path  ldir = fs::path(root) / "checkpoints" / safe_ckpt / "lenses" / lens_name;
	std::error_code ec;
	const fs::path  jtmp = ldir / "jlens.safetensors.tmp";
	const fs::path  jdst = ldir / "jlens.safetensors";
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

} /* namespace cinder::scope */
