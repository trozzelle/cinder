/*
 * Cinder: engine/safetensors_hf.cpp
 *
 * Shared mmap-backed .safetensors shard reader composing engine/hf_config.{h,cpp}
 * for HuggingFace config.json parsing, tokenizer loading, and canonical tensor-name
 * mapping.
 */

#include "safetensors_hf.h"
#include "encoder_model.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <set>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {
namespace {

constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ull * 1024ull * 1024ull;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() &&
	       s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool is_safe_relative_filename(const std::string &name)
{
	if (name.empty() || name[0] == '/')
		return false;
	if (name.find("..") != std::string::npos)
		return false;
	return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

} /* namespace */

SafetensorsHfArchive::~SafetensorsHfArchive()
{
	close();
}

void SafetensorsHfArchive::close()
{
	for (ShardMapping &s : shards_) {
		if (s.mapped && s.mapped != MAP_FAILED && s.size > 0u)
			munmap(s.mapped, s.size);
		if (s.fd >= 0)
			::close(s.fd);
	}
	shards_.clear();
	total_file_size_ = 0u;
	dir_path_.clear();
	config_json_ = JsonValue();
	cfg_ = ModelConfig{};
	raw_tensors_.clear();
}

void SafetensorsHfArchive::for_each_fingerprint_source(
	const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const
{
	for (const auto &kv : raw_tensors_) {
		const SafetensorsRawTensor &rt = kv.second;
		if (rt.data && rt.nbytes > 0u)
			fn(rt.raw_name, rt.data, rt.nbytes);
	}
}

int SafetensorsHfArchive::open_shard(const std::string &file_path, std::string *err,
                                     const std::string &name_prefix)
{
	int fd = ::open(file_path.c_str(), O_RDONLY);
	if (fd < 0) {
		set_err(err, "failed to open safetensors shard " + file_path);
		return -errno;
	}
	struct stat st{};
	if (fstat(fd, &st) != 0) {
		int e = errno ? errno : EINVAL;
		::close(fd);
		set_err(err, "failed to stat safetensors shard " + file_path);
		return -e;
	}
	if (!S_ISREG(st.st_mode) || st.st_size < 16) {
		::close(fd);
		set_err(err, "invalid or truncated safetensors shard " + file_path);
		return -EINVAL;
	}
	size_t fsize = static_cast<size_t>(st.st_size);
	void *p = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
	if (p == MAP_FAILED) {
		int e = errno ? errno : ENOMEM;
		::close(fd);
		set_err(err, "mmap failed for " + file_path);
		return -e;
	}
	uint8_t *base = static_cast<uint8_t *>(p);
	shards_.push_back(ShardMapping{fd, base, fsize});
	total_file_size_ += fsize;

	uint64_t header_len = 0;
	std::memcpy(&header_len, base, sizeof(header_len));
	if (header_len == 0u || header_len > kMaxSafetensorsHeaderBytes ||
	    8u + header_len > fsize) {
		set_err(err, "invalid safetensors header length in " + file_path);
		return -EINVAL;
	}

	JsonValue hdr;
	std::string_view hdr_sv(reinterpret_cast<const char *>(base + 8u),
				static_cast<size_t>(header_len));
	int rc = json_parse(hdr_sv, hdr, err);
	if (rc != 0 || !hdr.is_object()) {
		if (err && err->empty())
			set_err(err, "corrupt safetensors JSON header in " + file_path);
		return -EINVAL;
	}

	const uint64_t data_base = 8u + header_len;
	const uint64_t data_max  = fsize - data_base;

	for (const auto &kv : hdr.as_object()) {
		if (kv.first == "__metadata__")
			continue;
		if (!kv.second.is_object()) {
			set_err(err, "invalid tensor entry '" + kv.first + "' in " + file_path);
			return -EINVAL;
		}
		const JsonValue *dtv  = kv.second.find("dtype");
		const JsonValue *shv  = kv.second.find("shape");
		const JsonValue *offv = kv.second.find("data_offsets");
		if (!dtv || !dtv->is_string() || !shv || !shv->is_array() ||
		    !offv || !offv->is_array() || offv->as_array().size() != 2u) {
			set_err(err, "malformed tensor descriptor '" + kv.first + "'");
			return -EINVAL;
		}

		PlaneDtype dt = PlaneDtype::Unknown;
		const std::string &dts = dtv->as_string();
		if (dts == "F32")          dt = PlaneDtype::F32;
		else if (dts == "F16")     dt = PlaneDtype::F16;
		else if (dts == "BF16")    dt = PlaneDtype::BF16;
		else if (dts == "U32")     dt = PlaneDtype::U32;
		else if (dts == "I32")     dt = PlaneDtype::I32;
		else if (dts == "U8")      dt = PlaneDtype::U8;
		else if (dts == "F8_E4M3") dt = PlaneDtype::F8E4M3;
		else if (dts == "I16")     dt = PlaneDtype::I16;
		else if (dts == "I64")     dt = PlaneDtype::I64;
		else if (dts == "BOOL")    dt = PlaneDtype::Bool;
		else if (dts == "F8_E5M2") {
			set_err(err, "unsupported safetensors dtype F8_E5M2 on '" + kv.first + "'");
			return -ENOTSUP;
		}

		const JsonValue &off0_v = offv->as_array()[0];
		const JsonValue &off1_v = offv->as_array()[1];
		if (!off0_v.is_int() || !off1_v.is_int()) {
			set_err(err, "non-integer data_offsets in tensor '" + kv.first + "'");
			return -EINVAL;
		}
		int64_t off0 = off0_v.as_int(-1);
		int64_t off1 = off1_v.as_int(-1);
		if (off0 < 0 || off1 < off0 || static_cast<uint64_t>(off1) > data_max) {
			set_err(err, "tensor '" + kv.first + "' offsets out of bounds");
			return -EINVAL;
		}

		std::string reg_name = kv.first;
		if (!name_prefix.empty()) {
			if (reg_name == "linear.weight" || reg_name == "weight")
				reg_name = name_prefix + "weight";
			else if (reg_name == "linear.bias" || reg_name == "bias")
				reg_name = name_prefix + "bias";
			else
				reg_name = name_prefix + reg_name;
		}
		SafetensorsRawTensor rt;
		rt.raw_name = reg_name;
		rt.dtype    = dt;
		uint64_t nelem = 1u;
		for (const JsonValue &d : shv->as_array()) {
			if (!d.is_int()) {
				set_err(err, "non-integer dimension in tensor '" + kv.first + "'");
				return -EINVAL;
			}
			int64_t dv = d.as_int(-1);
			if (dv < 0) {
				set_err(err, "negative dimension in tensor '" + kv.first + "'");
				return -EINVAL;
			}
			rt.shape.push_back(static_cast<uint64_t>(dv));
			if (!checked_mul_u64(nelem, static_cast<uint64_t>(dv), nelem)) {
				set_err(err, "element count overflow in tensor '" + kv.first + "'");
				return -EINVAL;
			}
		}
		rt.nbytes = static_cast<size_t>(off1 - off0);
		rt.data   = base + data_base + static_cast<size_t>(off0);

		size_t eb = plane_dtype_bytes(dt);
		if (eb > 0u) {
			uint64_t expected_bytes = 0u;
			if (!checked_mul_u64(nelem, static_cast<uint64_t>(eb), expected_bytes) ||
			    expected_bytes != static_cast<uint64_t>(rt.nbytes)) {
				set_err(err, "byte size mismatch for tensor '" + kv.first + "'");
				return -EINVAL;
			}
		}
		raw_tensors_[reg_name] = std::move(rt);
	}

	return 0;
}

int SafetensorsHfArchive::build_config_from_json(std::string *err)
{
	int rc = hf_parse_model_config_json(config_json_, cfg_, err);
	if (rc != 0)
		return rc;
	return hf_parse_orpheus_sidecars(dir_path_, cfg_, err);
}

int SafetensorsHfArchive::open(const std::string &path, std::string *err)
{
	return open_impl(path, true, true, err);
}

int SafetensorsHfArchive::open_raw(const std::string &path, std::string *err)
{
	return open_impl(path, false, true, err);
}

int SafetensorsHfArchive::open_weights_only(const std::string &path, std::string *err)
{
	return open_impl(path, false, false, err);
}

int SafetensorsHfArchive::open_impl(const std::string &path, bool parse_model_config,
                                    bool require_config_json, std::string *err)
{
	close();

	struct stat st{};
	if (stat(path.c_str(), &st) != 0) {
		set_err(err, "cannot stat safetensors model path: " + path);
		return -errno;
	}

	std::vector<std::string> shard_paths;
	if (S_ISDIR(st.st_mode)) {
		dir_path_ = path;
		std::string idx_path = hf_join_path(dir_path_, "model.safetensors.index.json");
		std::string idx_raw;
		if (hf_read_file_string(idx_path, idx_raw)) {
			JsonValue idx;
			if (json_parse(idx_raw, idx, err) != 0 || !idx.is_object())
				return -EINVAL;
			const JsonValue *wm = idx.find("weight_map");
			if (!wm || !wm->is_object()) {
				set_err(err, "model.safetensors.index.json missing weight_map");
				return -EINVAL;
			}
			std::set<std::string> unique_files;
			for (const auto &kv : wm->as_object()) {
				if (!kv.second.is_string())
					continue;
				const std::string &fname = kv.second.as_string();
				if (!is_safe_relative_filename(fname)) {
					set_err(err, "unsafe shard filename in index: " + fname);
					return -EINVAL;
				}
				unique_files.insert(fname);
			}
			for (const std::string &fname : unique_files)
				shard_paths.push_back(hf_join_path(dir_path_, fname));
		} else {
			std::string single = hf_join_path(dir_path_, "model.safetensors");
			struct stat sst{};
			if (stat(single.c_str(), &sst) == 0 && S_ISREG(sst.st_mode)) {
				shard_paths.push_back(single);
			} else {
				DIR *d = opendir(dir_path_.c_str());
				if (!d) {
					set_err(err, "failed to list directory: " + dir_path_);
					return -errno;
				}
				struct dirent *ent = nullptr;
				while ((ent = readdir(d)) != nullptr) {
					std::string name(ent->d_name);
					if (ends_with(name, ".safetensors"))
						shard_paths.push_back(hf_join_path(dir_path_, name));
				}
				closedir(d);
				std::sort(shard_paths.begin(), shard_paths.end());
			}
		}
	} else {
		dir_path_ = hf_parent_dir(path);
		shard_paths.push_back(path);
	}

	if (shard_paths.empty()) {
		set_err(err, "no .safetensors files found in " + path);
		return -ENOENT;
	}

	int rc = 0;
	if (require_config_json) {
		std::string cfg_raw;
		std::string cfg_path = hf_join_path(dir_path_, "config.json");
		if (!hf_read_file_string(cfg_path, cfg_raw)) {
			set_err(err, "missing config.json in " + dir_path_);
			return -ENOENT;
		}
		JsonParseOptions cfg_opts{};
		cfg_opts.allow_nonfinite = true;
		rc = json_parse(cfg_raw, config_json_, err, cfg_opts);
		if (rc != 0 || !config_json_.is_object()) {
			if (err && err->empty())
				set_err(err, "invalid config.json");
			close();
			return -EINVAL;
		}
		if (parse_model_config) {
			rc = build_config_from_json(err);
			if (rc != 0) {
				close();
				return rc;
			}
		}
	}

	for (const std::string &sp : shard_paths) {
		rc = open_shard(sp, err);
		if (rc != 0) {
			close();
			return rc;
		}
	}

	if (parse_model_config && cfg_.arch == ArchKind::Kokoro && !dir_path_.empty())
		cfg_.kokoro.model_dir = dir_path_;

	if (parse_model_config && !dir_path_.empty()) {
		std::vector<StDenseModuleFile> dense_files;
		encoder_discover_st_modules(dir_path_, cfg_, &dense_files);
		for (const StDenseModuleFile &df : dense_files) {
			const std::string full_path = hf_join_path(dir_path_, df.rel_path);
			const std::string pfx = "st_dense." + std::to_string(df.index) + ".";
			rc = open_shard(full_path, err, pfx);
			if (rc != 0) {
				close();
				return rc;
			}
		}
	}

	return 0;
}

int SafetensorsHfArchive::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "SafetensorsHfArchive is not open");
		return -EINVAL;
	}
	return hf_load_tokenizer_from_dir(dir_path_, tok, err);
}

} /* namespace cinder */
