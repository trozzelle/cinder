/* Cinder CLI: src/cli/cinder_ollama_store.cpp */
#include "cli/cinder_ollama_store.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder::cli {

namespace {

constexpr const char *kManifestName = ".cinder-ollama-models.json";

void set_err(std::string *err, std::string msg)
{
	if (err)
		*err = std::move(msg);
}

bool name_char_ok(char c)
{
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
	       c == '_' || c == ':' || c == '-';
}

JsonValue str_array(const std::vector<std::string> &v)
{
	JsonValue a = JsonValue::make_array();
	for (const auto &s : v)
		a.push_back(JsonValue(s));
	return a;
}

JsonValue to_json(const CustomOllamaModel &m)
{
	JsonValue o = JsonValue::make_object();
	o["name"]          = m.name;
	o["from"]          = m.from;
	o["created_at"]    = m.created_at;
	o["modified_at"]   = m.modified_at;
	o["system_prompt"] = m.system_prompt;
	o["template"]      = m.template_text;
	o["adapters"]      = str_array(m.adapters);
	const RouterProfile &p = m.profile;
	JsonValue pr = JsonValue::make_object();
	if (p.enable_thinking)
		pr["enable_thinking"] = *p.enable_thinking;
	if (p.temperature)
		pr["temperature"] = *p.temperature;
	if (p.top_p)
		pr["top_p"] = *p.top_p;
	if (p.top_k)
		pr["top_k"] = *p.top_k;
	if (p.min_p)
		pr["min_p"] = *p.min_p;
	if (p.typical_p)
		pr["typical_p"] = *p.typical_p;
	if (p.repeat_penalty)
		pr["repeat_penalty"] = *p.repeat_penalty;
	if (p.repeat_last_n)
		pr["repeat_last_n"] = *p.repeat_last_n;
	if (p.max_tokens)
		pr["max_tokens"] = *p.max_tokens;
	if (p.presence_penalty)
		pr["presence_penalty"] = *p.presence_penalty;
	if (p.frequency_penalty)
		pr["frequency_penalty"] = *p.frequency_penalty;
	if (p.thinking_token_budget)
		pr["thinking_token_budget"] = *p.thinking_token_budget;
	if (!p.reasoning_effort.empty())
		pr["reasoning_effort"] = p.reasoning_effort;
	o["profile"] = std::move(pr);
	return o;
}

std::string get_str(const JsonValue &o, const char *key)
{
	const JsonValue *v = o.find(key);
	return v && v->is_string() ? v->as_string() : std::string();
}

bool from_json(const JsonValue &o, CustomOllamaModel &m)
{
	if (!o.is_object())
		return false;
	m.name          = get_str(o, "name");
	m.from          = get_str(o, "from");
	m.created_at    = get_str(o, "created_at");
	m.modified_at   = get_str(o, "modified_at");
	m.system_prompt = get_str(o, "system_prompt");
	m.template_text = get_str(o, "template");
	if (!is_valid_custom_ollama_model_name(m.name) || m.from.empty())
		return false;
	if (const JsonValue *a = o.find("adapters"); a && a->is_array())
		for (const auto &e : a->as_array())
			if (e.is_string())
				m.adapters.push_back(e.as_string());
	RouterProfile &p = m.profile;
	p.name          = m.name;
	p.system_prompt = m.system_prompt;
	const JsonValue *pr = o.find("profile");
	if (!pr || !pr->is_object())
		return true;
	auto num = [&](const char *k) -> const JsonValue * {
		const JsonValue *v = pr->find(k);
		return v && v->is_number() ? v : nullptr;
	};
	if (const JsonValue *v = pr->find("enable_thinking"); v && v->is_bool())
		p.enable_thinking = v->as_bool();
	if (auto *v = num("temperature"))
		p.temperature = v->as_double();
	if (auto *v = num("top_p"))
		p.top_p = v->as_double();
	if (auto *v = num("top_k"))
		p.top_k = static_cast<uint32_t>(v->as_int());
	if (auto *v = num("min_p"))
		p.min_p = v->as_double();
	if (auto *v = num("typical_p"))
		p.typical_p = v->as_double();
	if (auto *v = num("repeat_penalty"))
		p.repeat_penalty = v->as_double();
	if (auto *v = num("repeat_last_n"))
		p.repeat_last_n = static_cast<int32_t>(v->as_int());
	if (auto *v = num("max_tokens"))
		p.max_tokens = static_cast<uint32_t>(v->as_int());
	if (auto *v = num("presence_penalty"))
		p.presence_penalty = v->as_double();
	if (auto *v = num("frequency_penalty"))
		p.frequency_penalty = v->as_double();
	if (auto *v = num("thinking_token_budget"))
		p.thinking_token_budget = static_cast<int32_t>(v->as_int());
	p.reasoning_effort = get_str(*pr, "reasoning_effort");
	return true;
}

bool write_all(int fd, const char *data, size_t n)
{
	while (n > 0) {
		ssize_t w = ::write(fd, data, n);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		data += w;
		n -= static_cast<size_t>(w);
	}
	return true;
}

} /* namespace */

bool is_valid_custom_ollama_model_name(std::string_view name)
{
	if (name.empty() || name.size() > 128)
		return false;
	if (name.front() == '-' || name.front() == '.')
		return false;
	size_t colons = 0;
	for (char c : name) {
		if (!name_char_ok(c))
			return false;
		if (c == ':')
			++colons;
	}
	if (colons > 1 || name.find("..") != std::string_view::npos)
		return false;
	if (colons == 1) {
		size_t p = name.find(':');
		if (p == 0 || p + 1 == name.size())
			return false;
	}
	return true;
}

void apply_ollama_options_to_profile(const OllamaOptions &opts, const std::optional<bool> &enable_thinking,
				     const std::string &reasoning_effort, RouterProfile &dst)
{
	if (opts.temperature >= 0.0f)
		dst.temperature = opts.temperature;
	if (opts.top_p >= 0.0f)
		dst.top_p = opts.top_p;
	if (opts.top_k >= 0)
		dst.top_k = static_cast<uint32_t>(opts.top_k);
	if (opts.min_p >= 0.0f)
		dst.min_p = opts.min_p;
	if (opts.typical_p >= 0.0f)
		dst.typical_p = opts.typical_p;
	if (opts.repeat_penalty >= 0.0f)
		dst.repeat_penalty = opts.repeat_penalty;
	if (opts.repeat_last_n != -2)
		dst.repeat_last_n = opts.repeat_last_n;
	if (opts.num_predict > 0)
		dst.max_tokens = static_cast<uint32_t>(opts.num_predict > 0xffffffffLL ? 0xffffffffLL : opts.num_predict);
	if (opts.presence_penalty != 0.0f)
		dst.presence_penalty = opts.presence_penalty;
	if (opts.frequency_penalty != 0.0f)
		dst.frequency_penalty = opts.frequency_penalty;
	if (enable_thinking)
		dst.enable_thinking = enable_thinking;
	if (!reasoning_effort.empty())
		dst.reasoning_effort = reasoning_effort;
}

OllamaModelStore::OllamaModelStore(std::string models_dir)
	: models_dir_(std::move(models_dir))
{
	while (models_dir_.size() > 1 && models_dir_.back() == '/')
		models_dir_.pop_back();
	manifest_path_ = models_dir_ + "/" + kManifestName;
}

int OllamaModelStore::load(std::string *err)
{
	std::lock_guard<std::mutex> lk(mu_);
	struct stat st;
	if (::lstat(models_dir_.c_str(), &st) == 0) {
		if (S_ISLNK(st.st_mode)) {
			set_err(err, "models directory is a symlink: " + models_dir_);
			return -ELOOP;
		}
	} else if (errno == ENOENT) {
		models_.clear();
		return 0;
	} else {
		int e = errno;
		set_err(err, "stat " + models_dir_ + ": " + std::strerror(e));
		return -e;
	}
	if (::lstat(manifest_path_.c_str(), &st) != 0) {
		if (errno == ENOENT) {
			models_.clear();
			return 0;
		}
		int e = errno;
		set_err(err, "stat " + manifest_path_ + ": " + std::strerror(e));
		return -e;
	}
	if (S_ISLNK(st.st_mode)) {
		set_err(err, "manifest is a symlink: " + manifest_path_);
		return -ELOOP;
	}
	if (!S_ISREG(st.st_mode)) {
		set_err(err, "manifest is not a regular file: " + manifest_path_);
		return -EINVAL;
	}
	int fd = ::open(manifest_path_.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0) {
		int e = errno;
		set_err(err, "open " + manifest_path_ + ": " + std::strerror(e));
		return -e;
	}
	std::string data;
	char        buf[8192];
	for (;;) {
		ssize_t r = ::read(fd, buf, sizeof(buf));
		if (r < 0) {
			if (errno == EINTR)
				continue;
			int e = errno;
			::close(fd);
			set_err(err, "read " + manifest_path_ + ": " + std::strerror(e));
			return -e;
		}
		if (r == 0)
			break;
		data.append(buf, static_cast<size_t>(r));
	}
	::close(fd);

	JsonValue root;
	std::string perr;
	if (json_parse(data, root, &perr) != 0 || !root.is_object()) {
		set_err(err, "invalid manifest " + manifest_path_ + (perr.empty() ? "" : ": " + perr));
		return -EINVAL;
	}
	const JsonValue *ver = root.find("version");
	if (!ver || !ver->is_number() || ver->as_int() != 1) {
		set_err(err, "unsupported manifest version in " + manifest_path_);
		return -EINVAL;
	}
	const JsonValue *arr = root.find("models");
	if (!arr || !arr->is_array()) {
		set_err(err, "manifest missing models array: " + manifest_path_);
		return -EINVAL;
	}
	std::map<std::string, CustomOllamaModel> next;
	for (const auto &e : arr->as_array()) {
		CustomOllamaModel m;
		if (!from_json(e, m)) {
			set_err(err, "invalid model entry in " + manifest_path_);
			return -EINVAL;
		}
		std::string key = m.name;
		next[key]       = std::move(m);
	}
	models_ = std::move(next);
	return 0;
}

int OllamaModelStore::save_locked(std::string *err) const
{
	struct stat st;
	if (::lstat(models_dir_.c_str(), &st) == 0) {
		if (S_ISLNK(st.st_mode)) {
			set_err(err, "models directory is a symlink: " + models_dir_);
			return -ELOOP;
		}
		if (!S_ISDIR(st.st_mode)) {
			set_err(err, "models path is not a directory: " + models_dir_);
			return -ENOTDIR;
		}
	} else if (errno == ENOENT) {
		if (::mkdir(models_dir_.c_str(), 0700) != 0 && errno != EEXIST) {
			int e = errno;
			set_err(err, "mkdir " + models_dir_ + ": " + std::strerror(e));
			return -e;
		}
		if (::lstat(models_dir_.c_str(), &st) != 0 || S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode)) {
			set_err(err, "models directory is not a plain directory: " + models_dir_);
			return -ELOOP;
		}
	} else {
		int e = errno;
		set_err(err, "stat " + models_dir_ + ": " + std::strerror(e));
		return -e;
	}
	if (::lstat(manifest_path_.c_str(), &st) == 0 && S_ISLNK(st.st_mode)) {
		set_err(err, "manifest is a symlink: " + manifest_path_);
		return -ELOOP;
	}

	JsonValue root = JsonValue::make_object();
	root["version"] = static_cast<int32_t>(1);
	JsonValue arr   = JsonValue::make_array();
	for (const auto &kv : models_) /* std::map: sorted by name */
		arr.push_back(to_json(kv.second));
	root["models"] = std::move(arr);
	std::string out = json_stringify(root);
	out.push_back('\n');

	static std::atomic<unsigned> counter{0};
	std::string tmp = manifest_path_ + ".tmp." + std::to_string(::getpid()) + "." +
			  std::to_string(counter.fetch_add(1));
	int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (fd < 0) {
		int e = errno;
		set_err(err, "open " + tmp + ": " + std::strerror(e));
		return -e;
	}
	if (!write_all(fd, out.data(), out.size())) {
		int e = errno;
		::close(fd);
		::unlink(tmp.c_str());
		set_err(err, "write " + tmp + ": " + std::strerror(e));
		return -e;
	}
	if (::fsync(fd) != 0) {
		int e = errno;
		::close(fd);
		::unlink(tmp.c_str());
		set_err(err, "fsync " + tmp + ": " + std::strerror(e));
		return -e;
	}
	if (::close(fd) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		set_err(err, "close " + tmp + ": " + std::strerror(e));
		return -e;
	}
	if (::rename(tmp.c_str(), manifest_path_.c_str()) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		set_err(err, "rename " + tmp + ": " + std::strerror(e));
		return -e;
	}
	return 0;
}

int OllamaModelStore::save(std::string *err) const
{
	std::lock_guard<std::mutex> lk(mu_);
	return save_locked(err);
}

std::vector<CustomOllamaModel> OllamaModelStore::list() const
{
	std::lock_guard<std::mutex> lk(mu_);
	std::vector<CustomOllamaModel> out;
	out.reserve(models_.size());
	for (const auto &kv : models_)
		out.push_back(kv.second);
	return out;
}

std::optional<CustomOllamaModel> OllamaModelStore::find(std::string_view name) const
{
	std::lock_guard<std::mutex> lk(mu_);
	auto it = models_.find(std::string(name));
	if (it == models_.end())
		return std::nullopt;
	return it->second;
}

int OllamaModelStore::upsert(CustomOllamaModel model, std::string *err)
{
	if (!is_valid_custom_ollama_model_name(model.name)) {
		set_err(err, "invalid model name: " + model.name);
		return -EINVAL;
	}
	if (model.from.empty()) {
		set_err(err, "model 'from' must not be empty");
		return -EINVAL;
	}
	model.profile.name          = model.name;
	model.profile.system_prompt = model.system_prompt;
	std::lock_guard<std::mutex> lk(mu_);
	std::string                 key = model.name;
	auto                        it  = models_.find(key);
	std::optional<CustomOllamaModel> prev;
	if (it != models_.end())
		prev = std::move(it->second);
	models_[key] = std::move(model);
	int rc = save_locked(err);
	if (rc != 0) {
		if (prev)
			models_[key] = std::move(*prev);
		else
			models_.erase(key);
	}
	return rc;
}

int OllamaModelStore::erase(std::string_view name, bool *out_removed, std::string *err)
{
	std::lock_guard<std::mutex> lk(mu_);
	auto it = models_.find(std::string(name));
	if (it == models_.end()) {
		if (out_removed)
			*out_removed = false;
		return 0;
	}
	CustomOllamaModel prev = std::move(it->second);
	models_.erase(it);
	int rc = save_locked(err);
	if (rc != 0) {
		std::string key = prev.name;
		models_[key]    = std::move(prev);
		if (out_removed)
			*out_removed = false;
		return rc;
	}
	if (out_removed)
		*out_removed = true;
	return 0;
}

std::vector<std::string> OllamaModelStore::dependents_of(std::string_view base_id) const
{
	std::lock_guard<std::mutex> lk(mu_);
	std::vector<std::string> out;
	for (const auto &kv : models_)
		if (kv.second.from == base_id)
			out.push_back(kv.first);
	return out;
}

} /* namespace cinder::cli */
