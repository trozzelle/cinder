/*
 * Cinder Scope: scope/store/scope_store.cpp
 *
 * SQLite3 WAL schema, root directory safety validation, store open/close
 * lifecycle, bounded background writer, and base64/path utilities.
 */
#include "scope/store/scope_store.h"

#include "scope/store/internal/scope_store_internal.h"

#include <sqlite3.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>

namespace cinder::scope
{

namespace
{

namespace fs = std::filesystem;
using store_detail::exec_sql;
using store_detail::set_err;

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
		set_err(err,
		        "failed to resolve scope directory path '" + raw + "': " + ec.message());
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
				set_err(err, "failed to create scope directory '" + path +
				                     "': " + std::strerror(e));
				return -e;
			}
		} else {
			std::error_code ec;
			fs::create_directories(path, ec);
			if (ec) {
				set_err(err, "failed to create scope directory '" + path +
				                     "': " + ec.message());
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
			set_err(err,
			        "scope directory in shared /tmp is not owned by current user: " +
			                path);
			return -EACCES;
		}
		if ((st.st_mode & 0077) != 0) {
			if (::fchmod(fd, 0700) != 0) {
				const int e = errno;
				::close(fd);
				set_err(err, "failed to tighten permissions on scope directory '" +
				                     path + "': " + std::strerror(e));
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
		set_err(err, "refusing to use shared temp root directly as scope directory: " +
		                     clean_root);
		return -EACCES;
	}
	/* Validate/create every component below the shared temp root so no intermediate symlink can hijack it. */
	size_t pos = tmp_prefix + 1u;
	while (pos <= clean_root.size()) {
		size_t slash = clean_root.find('/', pos);
		std::string comp =
			(slash == std::string::npos) ? clean_root : clean_root.substr(0u, slash);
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
	if (int rc = ensure_safe_scope_dir_single((fs::path(clean_root) / "traces").string(),
	                                          shared_tmp, err);
	    rc != 0)
		return rc;
	if (int rc = ensure_safe_scope_dir_single((fs::path(clean_root) / "checkpoints").string(),
	                                          shared_tmp, err);
	    rc != 0)
		return rc;

	const fs::path db_path = fs::path(clean_root) / "scope.sqlite3";
	for (const char *db_file : {"scope.sqlite3", "scope.sqlite3-wal", "scope.sqlite3-shm"}) {
		const fs::path fpath = fs::path(clean_root) / db_file;
		struct stat db_st{};
		if (::lstat(fpath.c_str(), &db_st) == 0) {
			if (S_ISLNK(db_st.st_mode) || !S_ISREG(db_st.st_mode)) {
				set_err(err, std::string("refusing to open non-regular ") +
				                     db_file + ": " + fpath.string());
				return -EACCES;
			}
			if (shared_tmp && db_st.st_uid != ::geteuid()) {
				set_err(err, std::string(db_file) +
				                     " in shared temp dir is not owned by current "
				                     "user: " +
				                     fpath.string());
				return -EACCES;
			}
		} else if (errno != ENOENT) {
			const int e = errno;
			set_err(err,
			        std::string("failed to stat ") + db_file + ": " + std::strerror(e));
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

	int rc = exec_sql(
		db, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;",
		err);
	if (rc == 0)
		rc = exec_sql(db, kSchemaSql, err);
	if (rc != 0) {
		sqlite3_close(db);
		return rc;
	}

	{
		std::lock_guard<std::mutex> lk(db_mu_);
		root_dir_ = clean_root;
		db_ = db;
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

} /* namespace cinder::scope */
