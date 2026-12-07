/*
 * Cinder CLI: src/cli/cinder_gpu_state.cpp
 *
 * Implementation of the multi-device GPU scheduler state machine, JSON codec,
 * strict FIFO reservation/acquisition rules, dead-PID reaping, managed
 * service auto-yield predicates, and atomic state-file persistence.
 */

#include "cli/cinder_gpu_state.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <unordered_set>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

constexpr size_t kMaxStateFileBytes = 16u * 1024u * 1024u;
std::atomic<uint64_t> g_tmp_seq{0u};

std::string trim_ascii(std::string_view s)
{
	size_t b = 0u;
	while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b])))
		++b;
	size_t e = s.size();
	while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u])))
		--e;
	return std::string(s.substr(b, e - b));
}

std::string to_lower_ascii(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
		out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	return out;
}

bool parse_mode(std::string_view s, GpuJobMode &out)
{
	if (s == "sync") {
		out = GpuJobMode::Sync;
		return true;
	}
	if (s == "async") {
		out = GpuJobMode::Async;
		return true;
	}
	return false;
}

bool parse_status(std::string_view s, GpuJobStatus &out)
{
	if (s == "queued") {
		out = GpuJobStatus::Queued;
		return true;
	}
	if (s == "running") {
		out = GpuJobStatus::Running;
		return true;
	}
	if (s == "succeeded") {
		out = GpuJobStatus::Succeeded;
		return true;
	}
	if (s == "failed") {
		out = GpuJobStatus::Failed;
		return true;
	}
	if (s == "cancelled") {
		out = GpuJobStatus::Cancelled;
		return true;
	}
	return false;
}

JsonValue pause_to_json(const GpuDevicePause &p)
{
	JsonValue o = JsonValue::make_object();
	o["paused"]    = p.paused;
	o["reason"]    = p.reason;
	o["paused_at"] = p.paused_at;
	return o;
}

int pause_from_json(const JsonValue &v, GpuDevicePause &out, std::string &err)
{
	if (!v.is_object()) {
		err = "pause entry must be a JSON object";
		return -EINVAL;
	}
	out = GpuDevicePause{};
	if (const JsonValue *f = v.find("paused"); f && f->is_bool())
		out.paused = f->as_bool();
	if (const JsonValue *f = v.find("reason"); f && f->is_string())
		out.reason = f->as_string();
	if (const JsonValue *f = v.find("paused_at"); f && f->is_number())
		out.paused_at = f->as_int();
	return 0;
}

int ensure_parent_dirs(const std::string &path, std::string &err)
{
	size_t slash = path.find_last_of('/');
	if (slash == std::string::npos || slash == 0u)
		return 0;
	std::string parent = path.substr(0u, slash);
	struct stat st {};
	if (::stat(parent.c_str(), &st) == 0) {
		if (!S_ISDIR(st.st_mode)) {
			err = "parent path is not a directory: " + parent;
			return -ENOTDIR;
		}
		return 0;
	}
	if (errno != ENOENT) {
		err = "stat failed on '" + parent + "': " + std::strerror(errno);
		return -errno;
	}
	if (int rc = ensure_parent_dirs(parent, err); rc != 0)
		return rc;
	if (::mkdir(parent.c_str(), 0700) != 0 && errno != EEXIST) {
		err = "mkdir failed on '" + parent + "': " + std::strerror(errno);
		return -errno;
	}
	return 0;
}

int ensure_single_safe_dir(const std::string &path, std::string &err)
{
	int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0 && errno == ENOENT) {
		if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
			err = "mkdir failed on '" + path + "': " + std::strerror(errno);
			return -errno;
		}
		fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	}
	if (fd < 0) {
		int e = errno;
		if (e == ELOOP) {
			err = "refusing symlink state directory: " + path;
			return -EPERM;
		}
		if (e == ENOTDIR) {
			/* Distinguish symlink-to-file from non-directory regular file. */
			struct stat lst {};
			if (::lstat(path.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) {
				err = "refusing symlink state directory: " + path;
				return -EPERM;
			}
			err = "state path exists and is not a directory: " + path;
			return -ENOTDIR;
		}
		err = "open directory failed on '" + path + "': " + std::strerror(e);
		return -e;
	}

	struct stat st {};
	if (::fstat(fd, &st) != 0) {
		int e = errno;
		::close(fd);
		err = "fstat failed on '" + path + "': " + std::strerror(e);
		return -e;
	}
	if (!S_ISDIR(st.st_mode)) {
		::close(fd);
		err = "state path exists and is not a directory: " + path;
		return -ENOTDIR;
	}
	if (st.st_uid != ::geteuid()) {
		::close(fd);
		err = "state directory is not owned by current user: " + path;
		return -EACCES;
	}
	if ((st.st_mode & 0077) != 0) {
		if (::fchmod(fd, 0700) != 0) {
			int e = errno;
			::close(fd);
			err = "fchmod 0700 failed on '" + path + "': " + std::strerror(e);
			return -e;
		}
	}
	::close(fd);
	return 0;
}

int parse_pid_field(const JsonValue &obj,
		    const char *key,
		    int64_t &dst,
		    const std::string &ctx,
		    std::string &err)
{
	const JsonValue *f = obj.find(key);
	if (!f)
		return 0;
	if (!f->is_int()) {
		err = std::string("non-integer ") + key + " in " + ctx;
		return -EINVAL;
	}
	const int64_t v = f->as_int();
	if (v != 0 && (v < 2 || v > static_cast<int64_t>(INT32_MAX))) {
		err = std::string("out-of-range ") + key + " in " + ctx;
		return -EINVAL;
	}
	dst = v;
	return 0;
}

bool parse_job_id_number(std::string_view id, uint64_t &out)
{
	if (!is_valid_gpu_job_id(id))
		return false;
	uint64_t v = 0u;
	for (size_t i = 4u; i < id.size(); ++i)
		v = v * 10u + static_cast<uint64_t>(id[i] - '0');
	out = v;
	return true;
}

void fsync_parent_dir(const std::string &file_path)
{
	size_t slash = file_path.find_last_of('/');
	std::string dir = (slash == std::string::npos) ? "." : (slash == 0u ? "/" : file_path.substr(0u, slash));
	int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (dfd >= 0) {
		(void)::fsync(dfd);
		::close(dfd);
	}
}

} /* namespace */

int parse_gpu_device_spec(std::string_view spec, uint32_t &out_mask, std::string &err)
{
	out_mask = 0u;
	err.clear();
	if (spec.empty()) {
		err = "empty GPU device specifier (expected metal, r9700, cuda, both, or all)";
		return -EINVAL;
	}

	uint32_t mask = 0u;
	size_t pos = 0u;
	while (pos <= spec.size()) {
		size_t comma = spec.find(',', pos);
		std::string_view part = (comma == std::string_view::npos)
			? spec.substr(pos)
			: spec.substr(pos, comma - pos);
		std::string tok = to_lower_ascii(trim_ascii(part));
		if (tok.empty()) {
			err = "empty token in GPU device specifier '" + std::string(spec) + "'";
			return -EINVAL;
		}
		if (tok == "metal") {
			mask |= kGpuDevMetal;
		} else if (tok == "r9700") {
			mask |= kGpuDevR9700;
		} else if (tok == "cuda") {
			mask |= kGpuDevCuda;
		} else if (tok == "both") {
			mask |= kGpuDevBoth;
		} else if (tok == "all") {
			mask |= kGpuDevAll;
		} else {
			err = "unknown GPU device '" + tok + "' (expected metal, r9700, cuda, both, or all)";
			return -EINVAL;
		}
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}

	if (mask == 0u) {
		err = "no GPU devices selected";
		return -EINVAL;
	}
	out_mask = mask;
	return 0;
}

std::string format_gpu_device_mask(uint32_t mask)
{
	std::string out;
	auto append = [&](const char *name) {
		if (!out.empty())
			out.push_back(',');
		out.append(name);
	};
	if ((mask & kGpuDevMetal) != 0u)
		append("metal");
	if ((mask & kGpuDevR9700) != 0u)
		append("r9700");
	if ((mask & kGpuDevCuda) != 0u)
		append("cuda");
	return out.empty() ? std::string("none") : out;
}

bool is_valid_gpu_job_id(std::string_view id)
{
	constexpr std::string_view kPrefix = "job_";
	if (id.size() <= kPrefix.size() || id.size() > kPrefix.size() + 16u)
		return false;
	if (id.substr(0u, kPrefix.size()) != kPrefix)
		return false;
	for (size_t i = kPrefix.size(); i < id.size(); ++i) {
		if (!std::isdigit(static_cast<unsigned char>(id[i])))
			return false;
	}
	return true;
}

const char *gpu_job_mode_name(GpuJobMode mode)
{
	switch (mode) {
	case GpuJobMode::Sync:  return "sync";
	case GpuJobMode::Async: return "async";
	}
	return "sync";
}

const char *gpu_job_status_name(GpuJobStatus status)
{
	switch (status) {
	case GpuJobStatus::Queued:    return "queued";
	case GpuJobStatus::Running:   return "running";
	case GpuJobStatus::Succeeded: return "succeeded";
	case GpuJobStatus::Failed:    return "failed";
	case GpuJobStatus::Cancelled: return "cancelled";
	}
	return "failed";
}

bool gpu_job_status_is_terminal(GpuJobStatus status)
{
	return status == GpuJobStatus::Succeeded ||
	       status == GpuJobStatus::Failed ||
	       status == GpuJobStatus::Cancelled;
}

JsonValue gpu_job_to_json(const GpuJobRecord &job)
{
	JsonValue o = JsonValue::make_object();
	o["id"]               = job.id;
	o["devices"]          = format_gpu_device_mask(job.devices);
	o["device_mask"]      = static_cast<uint32_t>(job.devices);
	o["mode"]             = gpu_job_mode_name(job.mode);
	o["status"]           = gpu_job_status_name(job.status);
	o["label"]            = job.label;
	o["cwd"]              = job.cwd;
	JsonValue argv = JsonValue::make_array();
	for (const auto &a : job.argv)
		argv.push_back(a);
	o["argv"]             = std::move(argv);
	o["worker_pid"]       = job.worker_pid;
	o["child_pgid"]       = job.child_pgid;
	o["yield_services"]   = job.yield_services;
	o["cancel_requested"] = job.cancel_requested;
	o["enqueued_at"]      = job.enqueued_at;
	o["started_at"]       = job.started_at;
	o["finished_at"]      = job.finished_at;
	o["exit_code"]        = static_cast<int32_t>(job.exit_code);
	o["log_path"]         = job.log_path;
	o["error"]            = job.error;
	return o;
}

int gpu_job_from_json(const JsonValue &v, GpuJobRecord &out, std::string &err)
{
	if (!v.is_object()) {
		err = "job entry must be a JSON object";
		return -EINVAL;
	}
	out = GpuJobRecord{};

	const JsonValue *id_v = v.find("id");
	if (!id_v || !id_v->is_string() || !is_valid_gpu_job_id(id_v->as_string())) {
		err = "invalid or missing job id";
		return -EINVAL;
	}
	out.id = id_v->as_string();

	if (const JsonValue *dm = v.find("device_mask"); dm && dm->is_number()) {
		int64_t raw = dm->as_int(-1);
		if (raw <= 0 || (static_cast<uint64_t>(raw) & ~static_cast<uint64_t>(kGpuDevAll)) != 0u) {
			err = "invalid device_mask in job " + out.id;
			return -EINVAL;
		}
		out.devices = static_cast<uint32_t>(raw);
	} else if (const JsonValue *ds = v.find("devices"); ds && ds->is_string()) {
		if (int rc = parse_gpu_device_spec(ds->as_string(), out.devices, err); rc != 0)
			return rc;
	} else {
		err = "missing devices in job " + out.id;
		return -EINVAL;
	}

	if (const JsonValue *mv = v.find("mode"); mv && mv->is_string()) {
		if (!parse_mode(mv->as_string(), out.mode)) {
			err = "invalid mode in job " + out.id;
			return -EINVAL;
		}
	}
	if (const JsonValue *sv = v.find("status"); sv && sv->is_string()) {
		if (!parse_status(sv->as_string(), out.status)) {
			err = "invalid status in job " + out.id;
			return -EINVAL;
		}
	}
	if (const JsonValue *f = v.find("label"); f && f->is_string())
		out.label = f->as_string();
	if (const JsonValue *f = v.find("cwd"); f && f->is_string())
		out.cwd = f->as_string();
	if (const JsonValue *f = v.find("argv"); f && f->is_array()) {
		for (const auto &a : f->as_array()) {
			if (!a.is_string()) {
				err = "non-string argv element in job " + out.id;
				return -EINVAL;
			}
			out.argv.push_back(a.as_string());
		}
	}
	if (int rc = parse_pid_field(v, "worker_pid", out.worker_pid, "job " + out.id, err); rc != 0)
		return rc;
	if (int rc = parse_pid_field(v, "child_pgid", out.child_pgid, "job " + out.id, err); rc != 0)
		return rc;
	if (const JsonValue *f = v.find("yield_services"); f && f->is_bool())
		out.yield_services = f->as_bool();
	if (const JsonValue *f = v.find("cancel_requested"); f && f->is_bool())
		out.cancel_requested = f->as_bool();
	if (const JsonValue *f = v.find("enqueued_at"); f && f->is_number())
		out.enqueued_at = f->as_int();
	if (const JsonValue *f = v.find("started_at"); f && f->is_number())
		out.started_at = f->as_int();
	if (const JsonValue *f = v.find("finished_at"); f && f->is_number())
		out.finished_at = f->as_int();
	if (const JsonValue *f = v.find("exit_code"); f && f->is_number())
		out.exit_code = static_cast<int>(f->as_int());
	if (const JsonValue *f = v.find("log_path"); f && f->is_string())
		out.log_path = f->as_string();
	if (const JsonValue *f = v.find("error"); f && f->is_string())
		out.error = f->as_string();
	return 0;
}

JsonValue gpu_sched_state_to_json(const GpuSchedState &state)
{
	JsonValue root = JsonValue::make_object();
	root["schema_version"] = 1;
	const uint64_t safe_next = (state.next_job_id >= 1u && state.next_job_id <= kGpuMaxJobId)
		? state.next_job_id
		: 1u;
	root["next_job_id"]    = static_cast<int64_t>(safe_next);

	JsonValue pauses = JsonValue::make_object();
	pauses["metal"] = pause_to_json(state.metal_pause);
	pauses["r9700"] = pause_to_json(state.r9700_pause);
	pauses["cuda"]  = pause_to_json(state.cuda_pause);
	root["pauses"] = std::move(pauses);

	JsonValue active = JsonValue::make_array();
	for (const auto &j : state.active)
		active.push_back(gpu_job_to_json(j));
	root["active"] = std::move(active);

	JsonValue queue = JsonValue::make_array();
	for (const auto &j : state.queue)
		queue.push_back(gpu_job_to_json(j));
	root["queue"] = std::move(queue);

	JsonValue history = JsonValue::make_array();
	for (const auto &j : state.history)
		history.push_back(gpu_job_to_json(j));
	root["history"] = std::move(history);

	JsonValue ys = JsonValue::make_object();
	JsonValue labels = JsonValue::make_array();
	for (const auto &l : state.yield_state.yielded_labels)
		labels.push_back(l);
	ys["yielded_labels"] = std::move(labels);
	ys["paused_hold"]    = state.yield_state.paused_hold;
	ys["transition_pid"] = state.yield_state.transition_pid;
	root["yield_state"]  = std::move(ys);
	return root;
}

int gpu_sched_state_from_json(const JsonValue &v, GpuSchedState &out, std::string &err)
{
	if (!v.is_object()) {
		err = "scheduler state root must be a JSON object";
		return -EINVAL;
	}
	out = GpuSchedState{};

	if (const JsonValue *sv = v.find("schema_version")) {
		if (!sv->is_int() || sv->as_int() != 1) {
			err = "unsupported scheduler state schema_version";
			return -EINVAL;
		}
	}
	if (const JsonValue *nid = v.find("next_job_id")) {
		if (!nid->is_int()) {
			err = "next_job_id must be an integer";
			return -EINVAL;
		}
		const int64_t n = nid->as_int();
		if (n < 1 || static_cast<uint64_t>(n) > kGpuMaxJobId) {
			err = "next_job_id out of valid range";
			return -EINVAL;
		}
		out.next_job_id = static_cast<uint64_t>(n);
	}

	if (const JsonValue *pauses = v.find("pauses")) {
		if (!pauses->is_object()) {
			err = "pauses must be a JSON object";
			return -EINVAL;
		}
		if (const JsonValue *m = pauses->find("metal")) {
			if (int rc = pause_from_json(*m, out.metal_pause, err); rc != 0)
				return rc;
		}
		if (const JsonValue *r = pauses->find("r9700")) {
			if (int rc = pause_from_json(*r, out.r9700_pause, err); rc != 0)
				return rc;
		}
		if (const JsonValue *c = pauses->find("cuda")) {
			if (int rc = pause_from_json(*c, out.cuda_pause, err); rc != 0)
				return rc;
		}
	}

	std::unordered_set<std::string> seen_ids;
	uint64_t max_existing_id = 0u;

	auto load_jobs = [&](const char *key,
			     std::vector<GpuJobRecord> &dst,
			     auto status_ok) -> int {
		const JsonValue *arr = v.find(key);
		if (!arr)
			return 0;
		if (!arr->is_array()) {
			err = std::string(key) + " must be a JSON array";
			return -EINVAL;
		}
		dst.reserve(arr->as_array().size());
		for (const auto &elem : arr->as_array()) {
			GpuJobRecord rec;
			if (int rc = gpu_job_from_json(elem, rec, err); rc != 0)
				return rc;
			if (!status_ok(rec.status)) {
				err = "job " + rec.id + " has invalid status '" +
				      gpu_job_status_name(rec.status) + "' for list '" + key + "'";
				return -EINVAL;
			}
			if (!seen_ids.insert(rec.id).second) {
				err = "duplicate job id '" + rec.id + "' in scheduler state";
				return -EINVAL;
			}
			uint64_t num = 0u;
			if (parse_job_id_number(rec.id, num) && num > max_existing_id)
				max_existing_id = num;
			dst.push_back(std::move(rec));
		}
		return 0;
	};

	if (int rc = load_jobs("active", out.active,
			       [](GpuJobStatus s) { return s == GpuJobStatus::Running; });
	    rc != 0) {
		return rc;
	}
	if (int rc = load_jobs("queue", out.queue,
			       [](GpuJobStatus s) { return s == GpuJobStatus::Queued; });
	    rc != 0) {
		return rc;
	}
	if (int rc = load_jobs("history", out.history,
			       [](GpuJobStatus s) { return gpu_job_status_is_terminal(s); });
	    rc != 0) {
		return rc;
	}

	if (max_existing_id > 0u && out.next_job_id <= max_existing_id) {
		err = "next_job_id must be greater than highest existing job id";
		return -EINVAL;
	}

	if (const JsonValue *ys = v.find("yield_state")) {
		if (!ys->is_object()) {
			err = "yield_state must be a JSON object";
			return -EINVAL;
		}
		if (const JsonValue *lbls = ys->find("yielded_labels")) {
			if (!lbls->is_array()) {
				err = "yield_state.yielded_labels must be an array";
				return -EINVAL;
			}
			for (const auto &l : lbls->as_array()) {
				if (l.is_string() && !l.as_string().empty())
					record_yielded_service_label(out, l.as_string());
			}
		}
		if (const JsonValue *ph = ys->find("paused_hold"); ph && ph->is_bool())
			out.yield_state.paused_hold = ph->as_bool();
		if (int rc = parse_pid_field(*ys, "transition_pid", out.yield_state.transition_pid,
					     "yield_state", err);
		    rc != 0) {
			return rc;
		}
	}
	return 0;
}

std::string allocate_next_gpu_job_id(GpuSchedState &state)
{
	if (state.next_job_id == 0u)
		state.next_job_id = 1u;
	if (state.next_job_id > kGpuMaxJobId)
		return {};
	char buf[32];
	std::snprintf(buf, sizeof(buf), "job_%04llu",
		      static_cast<unsigned long long>(state.next_job_id));
	++state.next_job_id;
	return std::string(buf);
}

uint32_t active_gpu_device_mask(const GpuSchedState &state)
{
	uint32_t mask = 0u;
	for (const auto &j : state.active)
		mask |= j.devices;
	return mask;
}

uint32_t paused_gpu_device_mask(const GpuSchedState &state)
{
	uint32_t mask = 0u;
	if (state.metal_pause.paused)
		mask |= kGpuDevMetal;
	if (state.r9700_pause.paused)
		mask |= kGpuDevR9700;
	if (state.cuda_pause.paused)
		mask |= kGpuDevCuda;
	return mask;
}

GpuJobRecord *find_gpu_job(GpuSchedState &state, std::string_view job_id)
{
	for (auto &j : state.active) {
		if (j.id == job_id)
			return &j;
	}
	for (auto &j : state.queue) {
		if (j.id == job_id)
			return &j;
	}
	for (auto &j : state.history) {
		if (j.id == job_id)
			return &j;
	}
	return nullptr;
}

const GpuJobRecord *find_gpu_job(const GpuSchedState &state, std::string_view job_id)
{
	for (const auto &j : state.active) {
		if (j.id == job_id)
			return &j;
	}
	for (const auto &j : state.queue) {
		if (j.id == job_id)
			return &j;
	}
	for (const auto &j : state.history) {
		if (j.id == job_id)
			return &j;
	}
	return nullptr;
}

bool reap_dead_gpu_entries(GpuSchedState &state,
			   const GpuPidAliveFn &is_alive,
			   int64_t now_sec,
			   std::vector<std::string> *pruned_ids)
{
	bool changed = false;

	std::vector<GpuJobRecord> live_active;
	live_active.reserve(state.active.size());
	for (auto &j : state.active) {
		const bool worker_alive = (j.worker_pid <= 0) || is_alive(j.worker_pid);
		const bool group_alive  = (j.child_pgid > 1) && is_alive(-j.child_pgid);
		if (!worker_alive && !group_alive) {
			j.status      = GpuJobStatus::Failed;
			j.exit_code   = -1;
			j.finished_at = now_sec;
			j.child_pgid  = 0;
			if (j.error.empty())
				j.error = "worker process died unexpectedly";
			state.history.push_back(std::move(j));
			changed = true;
		} else {
			if (!worker_alive && group_alive && j.error.empty()) {
				j.error = "worker died while child process group still active";
				changed = true;
			}
			live_active.push_back(std::move(j));
		}
	}
	state.active = std::move(live_active);

	std::vector<GpuJobRecord> live_queue;
	live_queue.reserve(state.queue.size());
	for (auto &j : state.queue) {
		if (j.worker_pid > 0 && !is_alive(j.worker_pid)) {
			j.status      = GpuJobStatus::Cancelled;
			j.exit_code   = -1;
			j.finished_at = now_sec;
			j.child_pgid  = 0;
			if (j.error.empty())
				j.error = "waiter process exited";
			state.history.push_back(std::move(j));
			changed = true;
		} else {
			live_queue.push_back(std::move(j));
		}
	}
	state.queue = std::move(live_queue);

	if (state.yield_state.transition_pid > 0 &&
	    !is_alive(state.yield_state.transition_pid)) {
		state.yield_state.transition_pid = 0;
		changed = true;
	}

	if (changed)
		prune_gpu_history(state, kGpuMaxHistoryJobs, pruned_ids);
	return changed;
}

GpuReservationSnapshot compute_gpu_reservations(const GpuSchedState &state)
{
	GpuReservationSnapshot snap;
	snap.leased_mask = active_gpu_device_mask(state);
	snap.paused_mask = paused_gpu_device_mask(state);

	for (const auto &j : state.active) {
		if ((j.devices & kGpuDevMetal) != 0u && snap.metal_active_id.empty())
			snap.metal_active_id = j.id;
		if ((j.devices & kGpuDevR9700) != 0u && snap.r9700_active_id.empty())
			snap.r9700_active_id = j.id;
		if ((j.devices & kGpuDevCuda) != 0u && snap.cuda_active_id.empty())
			snap.cuda_active_id = j.id;
	}

	/* Walk FIFO queue; any unpaused waiter reserves its requested free devices
	 * so later jobs cannot jump ahead and starve a multi-GPU waiter. */
	for (const auto &j : state.queue) {
		if ((j.devices & snap.paused_mask) != 0u)
			continue;
		if ((j.devices & kGpuDevMetal) != 0u &&
		    (snap.leased_mask & kGpuDevMetal) == 0u &&
		    (snap.reserved_mask & kGpuDevMetal) == 0u) {
			snap.reserved_mask |= kGpuDevMetal;
			snap.metal_reserved_by = j.id;
		}
		if ((j.devices & kGpuDevR9700) != 0u &&
		    (snap.leased_mask & kGpuDevR9700) == 0u &&
		    (snap.reserved_mask & kGpuDevR9700) == 0u) {
			snap.reserved_mask |= kGpuDevR9700;
			snap.r9700_reserved_by = j.id;
		}
		if ((j.devices & kGpuDevCuda) != 0u &&
		    (snap.leased_mask & kGpuDevCuda) == 0u &&
		    (snap.reserved_mask & kGpuDevCuda) == 0u) {
			snap.reserved_mask |= kGpuDevCuda;
			snap.cuda_reserved_by = j.id;
		}
	}
	return snap;
}

bool try_acquire_gpu_job(GpuSchedState &state,
			 std::string_view job_id,
			 int64_t now_sec)
{
	const uint32_t leased = active_gpu_device_mask(state);
	const uint32_t paused = paused_gpu_device_mask(state);
	uint32_t reserved_before = 0u;

	for (size_t i = 0u; i < state.queue.size(); ++i) {
		const auto &j = state.queue[i];
		if ((j.devices & paused) != 0u) {
			if (j.id == job_id)
				return false;
			continue;
		}

		if (j.id == job_id) {
			if ((j.devices & (leased | reserved_before)) != 0u)
				return false;
			GpuJobRecord acquired = std::move(state.queue[i]);
			state.queue.erase(state.queue.begin() + static_cast<std::ptrdiff_t>(i));
			acquired.status     = GpuJobStatus::Running;
			acquired.started_at = now_sec;
			state.active.push_back(std::move(acquired));
			return true;
		}

		/* Earlier unpaused job reserves all of its requested devices. */
		reserved_before |= j.devices;
	}
	return false;
}

bool complete_gpu_job(GpuSchedState &state,
		      std::string_view job_id,
		      GpuJobStatus final_status,
		      int exit_code,
		      std::string error,
		      int64_t now_sec,
		      std::vector<std::string> *pruned_ids)
{
	if (!gpu_job_status_is_terminal(final_status))
		final_status = GpuJobStatus::Failed;

	for (size_t i = 0u; i < state.active.size(); ++i) {
		if (state.active[i].id != job_id)
			continue;
		GpuJobRecord done = std::move(state.active[i]);
		state.active.erase(state.active.begin() + static_cast<std::ptrdiff_t>(i));
		done.status      = final_status;
		done.exit_code   = exit_code;
		done.finished_at = now_sec;
		done.child_pgid  = 0;
		if (!error.empty())
			done.error = std::move(error);
		state.history.push_back(std::move(done));
		prune_gpu_history(state, kGpuMaxHistoryJobs, pruned_ids);
		return true;
	}
	return false;
}

bool cancel_queued_gpu_job(GpuSchedState &state,
			   std::string_view job_id,
			   int64_t now_sec,
			   std::vector<std::string> *pruned_ids)
{
	for (size_t i = 0u; i < state.queue.size(); ++i) {
		if (state.queue[i].id != job_id)
			continue;
		GpuJobRecord done = std::move(state.queue[i]);
		state.queue.erase(state.queue.begin() + static_cast<std::ptrdiff_t>(i));
		done.status           = GpuJobStatus::Cancelled;
		done.cancel_requested = true;
		done.finished_at      = now_sec;
		done.exit_code        = 130;
		if (done.error.empty())
			done.error = "cancelled while queued";
		state.history.push_back(std::move(done));
		prune_gpu_history(state, kGpuMaxHistoryJobs, pruned_ids);
		return true;
	}
	return false;
}

bool should_yield_r9700_services(const GpuSchedState &state)
{
	if (state.yield_state.paused_hold)
		return true;
	for (const auto &j : state.active) {
		if ((j.devices & kGpuDevExternal) != 0u && j.yield_services)
			return true;
	}
	return false;
}

bool should_restore_r9700_services(const GpuSchedState &state)
{
	if (state.yield_state.yielded_labels.empty())
		return false;
	if (state.yield_state.paused_hold)
		return false;
	for (const auto &j : state.active) {
		if ((j.devices & kGpuDevExternal) != 0u)
			return false;
	}
	const uint32_t paused = paused_gpu_device_mask(state);
	for (const auto &j : state.queue) {
		if ((j.devices & kGpuDevExternal) != 0u &&
		    j.yield_services &&
		    (j.devices & paused) == 0u) {
			return false;
		}
	}
	return true;
}

bool record_yielded_service_label(GpuSchedState &state, std::string_view label)
{
	if (label.empty())
		return false;
	for (const auto &existing : state.yield_state.yielded_labels) {
		if (existing == label)
			return false;
	}
	state.yield_state.yielded_labels.emplace_back(label);
	return true;
}

void prune_gpu_history(GpuSchedState &state,
		       size_t max_keep,
		       std::vector<std::string> *pruned_ids)
{
	if (state.history.size() <= max_keep)
		return;
	const size_t drop = state.history.size() - max_keep;
	if (pruned_ids) {
		for (size_t i = 0u; i < drop; ++i)
			pruned_ids->push_back(state.history[i].id);
	}
	state.history.erase(state.history.begin(),
			    state.history.begin() + static_cast<std::ptrdiff_t>(drop));
}

int ensure_safe_gpu_state_dir(const std::string &dir, std::string &err)
{
	err.clear();
	std::string clean = dir;
	while (clean.size() > 1u && clean.back() == '/')
		clean.pop_back();
	if (clean.empty() || clean == "/") {
		err = "invalid GPU scheduler state directory";
		return -EINVAL;
	}
	if (int rc = ensure_parent_dirs(clean, err); rc != 0)
		return rc;
	if (int rc = ensure_single_safe_dir(clean, err); rc != 0)
		return rc;
	if (int rc = ensure_single_safe_dir(clean + "/jobs", err); rc != 0)
		return rc;
	return 0;
}

int load_gpu_sched_state_file(const std::string &path, GpuSchedState &out, std::string &err)
{
	err.clear();
	out = GpuSchedState{};

	int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0) {
		if (errno == ENOENT)
			return 0;
		err = "open failed on '" + path + "': " + std::strerror(errno);
		return -errno;
	}

	struct stat st {};
	if (::fstat(fd, &st) != 0) {
		int e = errno;
		::close(fd);
		err = "fstat failed on '" + path + "': " + std::strerror(e);
		return -e;
	}
	if (!S_ISREG(st.st_mode)) {
		::close(fd);
		err = "state file is not a regular file: " + path;
		return -EINVAL;
	}
	if (st.st_uid != ::geteuid()) {
		::close(fd);
		err = "state file is not owned by current user: " + path;
		return -EACCES;
	}
	if ((st.st_mode & 0022) != 0) {
		::close(fd);
		err = "refusing group/world-writable state file: " + path;
		return -EPERM;
	}
	if (static_cast<uint64_t>(st.st_size) > kMaxStateFileBytes) {
		::close(fd);
		err = "state file exceeds maximum size: " + path;
		return -EFBIG;
	}

	std::string content;
	content.reserve(static_cast<size_t>(st.st_size));
	char buf[4096];
	while (true) {
		ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n > 0) {
			if (content.size() + static_cast<size_t>(n) > kMaxStateFileBytes) {
				::close(fd);
				err = "state file exceeds maximum size: " + path;
				return -EFBIG;
			}
			content.append(buf, static_cast<size_t>(n));
		} else if (n == 0) {
			break;
		} else if (errno != EINTR) {
			int e = errno;
			::close(fd);
			err = "read failed on '" + path + "': " + std::strerror(e);
			return -e;
		}
	}
	::close(fd);

	if (content.empty()) {
		err = "state file is empty or truncated: " + path;
		return -EINVAL;
	}
	JsonValue root;
	std::string jerr;
	if (int rc = json_parse(content, root, &jerr); rc != 0) {
		err = "failed to parse scheduler state JSON: " + jerr;
		return rc;
	}
	return gpu_sched_state_from_json(root, out, err);
}

int save_gpu_sched_state_file_atomic(const std::string &path,
				     const GpuSchedState &state,
				     std::string &err)
{
	err.clear();
	const std::string payload = json_stringify(gpu_sched_state_to_json(state)) + "\n";
	std::string tmp;
	int fd = -1;
	for (int attempt = 0; attempt < 64; ++attempt) {
		const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
		tmp = path + ".tmp." +
			std::to_string(static_cast<unsigned long>(::getpid())) + "." +
			std::to_string(static_cast<unsigned long long>(seq));
		fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
		if (fd >= 0)
			break;
		if (errno != EEXIST) {
			err = "open temp state file '" + tmp + "' failed: " + std::strerror(errno);
			return -errno;
		}
	}
	if (fd < 0) {
		err = "exhausted temp state file retries for '" + path + "'";
		return -EEXIST;
	}

	size_t written = 0u;
	while (written < payload.size()) {
		ssize_t n = ::write(fd, payload.data() + written, payload.size() - written);
		if (n > 0) {
			written += static_cast<size_t>(n);
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			int e = errno;
			::close(fd);
			::unlink(tmp.c_str());
			err = std::string("write temp state file failed: ") + std::strerror(e);
			return -e;
		}
	}

	int sync_rc = 0;
#ifdef F_FULLFSYNC
	sync_rc = ::fcntl(fd, F_FULLFSYNC);
	if (sync_rc != 0 && (errno == ENOTSUP || errno == EINVAL))
		sync_rc = ::fsync(fd);
#else
	sync_rc = ::fsync(fd);
#endif
	if (sync_rc != 0) {
		int e = errno;
		::close(fd);
		::unlink(tmp.c_str());
		err = std::string("fsync temp state file failed: ") + std::strerror(e);
		return -e;
	}
	if (::close(fd) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		err = std::string("close temp state file failed: ") + std::strerror(e);
		return -e;
	}
	if (::rename(tmp.c_str(), path.c_str()) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		err = "rename temp state file to '" + path + "' failed: " + std::strerror(e);
		return -e;
	}
	fsync_parent_dir(path);
	return 0;
}

} /* namespace cinder::cli */
