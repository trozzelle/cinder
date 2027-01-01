/*
 * Cinder: formats/fitq/fitq_open.cpp
 *
 * FitqStore lifecycle (close, destructor), directory candidate discovery,
 * sidecar loading, ModelConfig/PLE reconciliation, and open() pipeline.
 */

#include "base/json.h"
#include "core/model_config.h"
#include "formats/fitq/internal/fitq_store_internal.h"
#include "formats/fitq_store.h"
#include "formats/hf_config.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder
{

using fitq_detail::ends_with;
using fitq_detail::kMaxFitqHeaderBytes;
using fitq_detail::set_err;

namespace fitq_detail
{

/* Read a regular sidecar file (symlinks followed, e.g. Hugging Face cache snapshots) with bounded size. */
int read_fitq_sidecar_file(const std::string &path, uint64_t max_bytes, bool &exists_out,
                           std::string &out, std::string *err)
{
	exists_out = false;
	out.clear();
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0) {
		const int e = errno;
		if (e == ENOENT)
			return 0;
		set_err(err, "failed to open FITQ sidecar file: " + path);
		return -e;
	}
	exists_out = true;
	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
		::close(fd);
		set_err(err, "FITQ sidecar is not a regular file: " + path);
		return -EINVAL;
	}
	if (static_cast<uint64_t>(st.st_size) > max_bytes) {
		::close(fd);
		set_err(err, "FITQ sidecar exceeds size limit: " + path);
		return -EINVAL;
	}
	const size_t total = static_cast<size_t>(st.st_size);
	out.assign(total, '\0');
	size_t off = 0u;
	while (off < total) {
		const ssize_t n = ::read(fd, out.data() + off, total - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			out.clear();
			set_err(err, "failed to read FITQ sidecar file: " + path);
			return -EIO;
		}
		if (n == 0)
			break;
		off += static_cast<size_t>(n);
	}
	::close(fd);
	out.resize(off);
	return 0;
}

} /* namespace fitq_detail */

FitqStore::~FitqStore()
{
	close();
}

void FitqStore::close()
{
	if (mapped_ && mapped_ != MAP_FAILED && file_size_ > 0u)
		munmap(mapped_, file_size_);
	if (fd_ >= 0)
		::close(fd_);
	fd_ = -1;
	mapped_ = nullptr;
	file_size_ = 0u;
	header_sig_data_ = nullptr;
	header_sig_nbytes_ = 0u;
	dir_path_.clear();
	cfg_ = ModelConfig{};
	config_json_ = JsonValue{};
	has_vision_ = false;
	has_source_files_ = false;
	payload_verified_ = false;
	source_files_.clear();
	recipes_.clear();
	recipe_index_.clear();
}

std::vector<std::string> FitqStore::folder_candidates(const std::string &dir_path)
{
	std::vector<std::string> found;
	DIR *d = opendir(dir_path.c_str());
	if (!d)
		return found;
	struct dirent *ent = nullptr;
	while ((ent = readdir(d)) != nullptr) {
		const std::string name(ent->d_name);
		/* Dotfiles include AppleDouble `._x.fitq` resource forks written on exFAT/SMB volumes. */
		if (name.empty() || name[0] == '.' || !ends_with(name, ".fitq"))
			continue;
		std::string full = hf_join_path(dir_path, name);
		struct stat est{};
		if (stat(full.c_str(), &est) != 0 || !S_ISREG(est.st_mode))
			continue;
		const int fd = ::open(full.c_str(), O_RDONLY);
		if (fd < 0)
			continue;
		char magic[4] = {};
		const ssize_t n = ::read(fd, magic, sizeof(magic));
		::close(fd);
		if (n == 4 && std::memcmp(magic, "FITQ", 4) == 0)
			found.push_back(std::move(full));
	}
	closedir(d);
	return found;
}

int FitqStore::load_model_config(OpenCtx &ctx, std::string *err)
{
	/* ---- 4. Parse ModelConfig from config.json (or embedded meta.model.config) ---- */
	std::string cfg_raw;
	bool cfg_exists = false;
	const std::string cfg_path = hf_join_path(dir_path_, "config.json");
	const auto cfg_sf = source_files_.find("config.json");
	const uint64_t cfg_cap =
		(cfg_sf != source_files_.end())
	                ? std::min<uint64_t>(cfg_sf->second.bytes, kMaxFitqHeaderBytes)
	                : kMaxFitqHeaderBytes;
	int rrc = fitq_detail::read_fitq_sidecar_file(cfg_path, cfg_cap, cfg_exists, cfg_raw, err);
	if (rrc != 0)
		return rrc;
	if (cfg_exists) {
		if (has_source_files_ && cfg_sf == source_files_.end()) {
			set_err(err, "unlisted config.json present in FITQ folder with "
			             "meta.source_files");
			return -EINVAL;
		}
		int rc = verify_source_file_if_listed("config.json", cfg_raw, err);
		if (rc != 0)
			return rc;
		JsonValue cfg_json;
		JsonParseOptions cfg_opts{};
		cfg_opts.allow_nonfinite = true;
		if (json_parse(cfg_raw, cfg_json, err, cfg_opts) != 0 || !cfg_json.is_object()) {
			if (err && err->empty())
				set_err(err, "invalid config.json in " + dir_path_);
			return -EINVAL;
		}
		config_json_ = cfg_json;
		return hf_parse_model_config_json(cfg_json, cfg_, err);
	}
	if (!has_source_files_) {
		const JsonValue *m_v = ctx.meta_v->find("model");
		const JsonValue *mc_v = (m_v && m_v->is_object()) ? m_v->find("config") : nullptr;
		if (!mc_v || !mc_v->is_object()) {
			set_err(err, "missing config.json and meta.model.config in standalone FITQ "
			             "file");
			return -ENOENT;
		}
		config_json_ = *mc_v;
		return hf_parse_model_config_json(*mc_v, cfg_, err);
	}
	set_err(err, "missing config.json in FITQ folder " + dir_path_);
	return -ENOENT;
}

int FitqStore::reconcile_config_and_ple(OpenCtx &ctx, std::string *err)
{
	hf_reconcile_model_config([this](const std::string &name) { return find_tensor(name); },
	                          cfg_);

	auto validate_and_flatten_ple_map = [&](const auto &by_layer, auto &dst_vec,
	                                        const char *label) -> int {
		if (by_layer.empty())
			return 0;
		if (cfg_.ple_layers.size() != by_layer.size()) {
			set_err(err, std::string("PLE ") + label + " layer count mismatch");
			return -EINVAL;
		}
		dst_vec.clear();
		size_t per_layer_len = 0u;
		for (uint32_t pl : cfg_.ple_layers) {
			auto it = by_layer.find(pl);
			if (it == by_layer.end() || it->second.empty()) {
				set_err(err, std::string("PLE ") + label + " missing layer " +
				                     std::to_string(pl));
				return -EINVAL;
			}
			if (per_layer_len == 0u)
				per_layer_len = it->second.size();
			else if (it->second.size() != per_layer_len) {
				set_err(err, std::string("PLE ") + label +
				                     " inconsistent per-layer length");
				return -EINVAL;
			}
			dst_vec.insert(dst_vec.end(), it->second.begin(), it->second.end());
		}
		return 0;
	};
	if (int rc = validate_and_flatten_ple_map(ctx.ple_mult_by_layer, cfg_.ple_layer_multipliers,
	                                          "layer_multipliers");
	    rc != 0)
		return rc;
	if (int rc = validate_and_flatten_ple_map(ctx.ple_off_by_layer, cfg_.ple_head_offsets,
	                                          "head_offsets");
	    rc != 0)
		return rc;
	if (int rc = validate_and_flatten_ple_map(ctx.ple_vsz_by_layer, cfg_.ple_head_vocab_sizes,
	                                          "head_vocab_sizes");
	    rc != 0)
		return rc;
	return 0;
}

int FitqStore::open(const std::string &path, std::string *err, ModelStoreOpenMode mode)
{
	close();
	struct OpenGuard {
		FitqStore *self;
		bool armed = true;
		~OpenGuard()
		{
			if (armed)
				self->close();
		}
	} guard{this};

	OpenCtx ctx{};
	ctx.verify_payload = (mode != ModelStoreOpenMode::Metadata);
	int rc = open_and_map(path, ctx, err);
	if (rc == 0)
		rc = parse_and_verify_header(ctx, err);
	if (rc == 0)
		rc = verify_payload_parts(ctx, err);
	if (rc == 0)
		rc = load_model_config(ctx, err);
	if (rc == 0)
		rc = index_signs_records(ctx, err);
	if (rc == 0)
		rc = parse_tensor_records(ctx, err);
	if (rc == 0)
		rc = stack_expert_recipes(ctx, err);
	if (rc == 0)
		rc = reconcile_config_and_ple(ctx, err);
	if (rc != 0)
		return rc;
	payload_verified_ = ctx.verify_payload;
	if (!payload_verified_) {
		/* Unverified payload: expose shapes and plane sizes only. */
		for (TensorRecipe &rec : recipes_) {
			rec.view.data = nullptr;
			rec.view.bundle.materialized = false;
			for (WeightPlane &pl : rec.view.bundle.planes)
				pl.data = nullptr;
		}
	}
	guard.armed = false;
	return 0;
}

} /* namespace cinder */
