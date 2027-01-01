/*
 * Cinder: engine/safetensors_hf.cpp
 *
 * Shared mmap-backed .safetensors shard reader composing engine/hf_config.{h,cpp}
 * for HuggingFace config.json parsing, tokenizer loading, and canonical tensor-name
 * mapping.
 */

#include "formats/safetensors_hf.h"
#include "formats/encoder_model.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>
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

bool starts_with(const std::string &s, const std::string &pre)
{
	return s.size() >= pre.size() && s.compare(0u, pre.size(), pre) == 0;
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

bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

float read_scalar_f32(const uint8_t *p, PlaneDtype dt, size_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, p + idx * 4u, 4u);
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(p + idx * 2u));
	if (dt == PlaneDtype::BF16)
		return bf16_to_f32(read_u16_le(p + idx * 2u));
	return 0.0f;
}

bool is_1d_ssm_cast_tensor(const std::string &canon)
{
	return ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight") ||
	       ends_with(canon, ".ssm_d") || ends_with(canon, ".ssm_conv1d.bias") ||
	       ends_with(canon, ".shortconv.conv.bias");
}

int set_f32_1d_view(const SafetensorsTensorEntry &entry, const std::string &canon,
                    SfCommonTransform kind, const char *label, SfCommonTransform &out_kind,
                    TensorView &out_tv, std::string *err)
{
	if (entry.shape.size() != 1u) {
		set_err(err,
		        std::string("unexpected ") + label + " rank on '" + entry.raw_name + "'");
		return -EINVAL;
	}
	uint64_t nb = 0u;
	if (!checked_mul_u64(entry.shape[0], 4u, nb) ||
	    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		set_err(err,
		        std::string(label) + " byte size overflow on '" + entry.raw_name + "'");
		return -EINVAL;
	}
	out_kind = kind;
	out_tv = TensorView{};
	out_tv.name = canon;
	out_tv.type = GgmlType::F32;
	out_tv.ndims = 1u;
	out_tv.dims[0] = entry.shape[0];
	out_tv.nbytes = static_cast<size_t>(nb);
	out_tv.data = entry.data;
	return 0;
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
		rt.dtype = dt;
		rt.raw_dtype = dts;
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

	if (parse_model_config) {
		rc = sf_extract_ple_metadata(*this, cfg_, err);
		if (rc != 0) {
			close();
			return rc;
		}
	}

	return 0;
}

int SafetensorsHfArchive::resolve_tokenizer_source(TokenizerSource &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "SafetensorsHfArchive is not open");
		return -EINVAL;
	}
	out = TokenizerSource{TokenizerSource::Kind::HfDir, nullptr, dir_path_};
	return 0;
}

int sf_apply_f32_transform(const SafetensorsHfArchive &archive, const SafetensorsTensorEntry &entry,
                           SfCommonTransform kind, std::vector<uint8_t> &out, std::string *err)
{
	(void)archive;
	if (kind != SfCommonTransform::NormAddOneF32 && kind != SfCommonTransform::NegExpF32 &&
	    kind != SfCommonTransform::CastF32) {
		set_err(err, "invalid F32 transform kind on '" + entry.raw_name + "'");
		return -EINVAL;
	}
	if (!plane_dtype_is_float(entry.dtype)) {
		set_err(err,
		        "unsupported non-float dtype for transform on '" + entry.raw_name + "'");
		return -EINVAL;
	}
	const size_t eb = plane_dtype_bytes(entry.dtype);
	if (eb == 0u || (entry.nbytes % eb) != 0u) {
		set_err(err,
		        "misaligned tensor byte size for transform on '" + entry.raw_name + "'");
		return -EINVAL;
	}
	if (entry.nbytes > 0u && !entry.data) {
		set_err(err, "null tensor data pointer for transform on '" + entry.raw_name + "'");
		return -EINVAL;
	}
	const size_t n = entry.nbytes / eb;
	size_t out_bytes = 0u;
	if (!checked_mul_size(n, sizeof(float), out_bytes)) {
		set_err(err, "transformed byte size overflow on '" + entry.raw_name + "'");
		return -EINVAL;
	}
	out.resize(out_bytes);
	for (size_t i = 0u; i < n; i++) {
		float v = read_scalar_f32(entry.data, entry.dtype, i);
		if (kind == SfCommonTransform::NormAddOneF32)
			v += 1.0f;
		else if (kind == SfCommonTransform::NegExpF32)
			v = -std::exp(v);
		std::memcpy(out.data() + i * sizeof(float), &v, sizeof(float));
	}
	return 0;
}

int sf_materialize_direct(const SafetensorsHfArchive &archive, const SafetensorsTensorEntry &entry,
                          const TensorView &tv, std::vector<uint8_t> &out, std::string *err)
{
	(void)archive;
	if (entry.nbytes > 0u && !entry.data) {
		set_err(err, "null tensor data pointer for direct materialization on '" +
		                     entry.raw_name + "'");
		return -EINVAL;
	}
	if (tv.nbytes != entry.nbytes) {
		set_err(err, "byte size mismatch for direct materialization on '" + entry.raw_name +
		                     "'");
		return -EINVAL;
	}
	if (tv.type != GgmlType::Unknown) {
		const bool dtype_match =
			(tv.type == GgmlType::F32 && entry.dtype == PlaneDtype::F32) ||
			(tv.type == GgmlType::F16 && entry.dtype == PlaneDtype::F16) ||
			(tv.type == GgmlType::BF16 && entry.dtype == PlaneDtype::BF16);
		if (!dtype_match) {
			set_err(err, "dtype mismatch for direct materialization on '" +
			                     entry.raw_name + "'");
			return -EINVAL;
		}
	}
	out.resize(entry.nbytes);
	if (entry.nbytes > 0u)
		std::memcpy(out.data(), entry.data, entry.nbytes);
	return 0;
}

bool sf_is_ple_metadata_canonical(const std::string &canon)
{
	return ends_with(canon, ".ple_layer_multipliers") ||
	       ends_with(canon, ".ple_head_offsets") || ends_with(canon, ".ple_head_vocab_sizes");
}

int sf_extract_ple_metadata(const SafetensorsHfArchive &archive, ModelConfig &cfg, std::string *err)
{
	constexpr uint64_t kMaxPleConstElems = 65536u;
	constexpr uint64_t kU32Max = std::numeric_limits<uint32_t>::max();

	std::map<uint32_t, std::vector<uint64_t>> ple_mult_by_layer;
	std::map<uint32_t, std::vector<uint32_t>> ple_off_by_layer;
	std::map<uint32_t, std::vector<uint32_t>> ple_vsz_by_layer;

	for (const auto &kv : archive.raw_tensors()) {
		const std::string &rname = kv.first;
		if (!ends_with(rname, ".layer_multipliers") &&
		    !ends_with(rname, ".ngram_heads_offsets") &&
		    !ends_with(rname, ".ngram_heads_vocab_sizes")) {
			continue;
		}
		std::string canon;
		if (!hf_map_to_canonical(hf_strip_prefix(rname), cfg, canon))
			continue;

		const bool is_ple_mult = ends_with(canon, ".ple_layer_multipliers");
		const bool is_ple_off = ends_with(canon, ".ple_head_offsets");
		const bool is_ple_vsz = ends_with(canon, ".ple_head_vocab_sizes");
		if (!is_ple_mult && !is_ple_off && !is_ple_vsz)
			continue;

		const SafetensorsRawTensor &rt = kv.second;
		const std::string dt_str =
			!rt.raw_dtype.empty()
				? rt.raw_dtype
				: (rt.dtype == PlaneDtype::I64
		                           ? "I64"
		                           : (rt.dtype == PlaneDtype::I32
		                                      ? "I32"
		                                      : (rt.dtype == PlaneDtype::U32 ? "U32"
		                                                                     : "")));
		size_t elem_bytes = 0u;
		if (dt_str == "I64" || dt_str == "U64")
			elem_bytes = 8u;
		else if (dt_str == "I32" || dt_str == "U32")
			elem_bytes = 4u;

		if (rt.shape.size() != 1u || rt.shape[0] == 0u || rt.shape[0] > kMaxPleConstElems ||
		    elem_bytes == 0u || !rt.data ||
		    rt.nbytes != static_cast<size_t>(rt.shape[0]) * elem_bytes) {
			set_err(err, "invalid PLE metadata tensor '" + rname + "'");
			return -EINVAL;
		}

		uint32_t pl_layer = 0u;
		bool layer_ok = false;
		if (starts_with(canon, "blk.")) {
			const size_t dot = canon.find('.', 4u);
			if (dot != std::string::npos && dot > 4u) {
				const size_t dlen = dot - 4u;
				if (!(dlen > 1u && canon[4u] == '0')) {
					uint64_t lv = 0u;
					layer_ok = true;
					for (size_t i = 4u; i < dot; i++) {
						const char c = canon[i];
						if (c < '0' || c > '9') {
							layer_ok = false;
							break;
						}
						lv = lv * 10u + static_cast<uint64_t>(c - '0');
						if (lv >= cfg.n_layers) {
							layer_ok = false;
							break;
						}
					}
					if (layer_ok)
						pl_layer = static_cast<uint32_t>(lv);
				}
			}
		}
		if (!layer_ok) {
			set_err(err,
			        "invalid or out-of-range PLE metadata layer in '" + rname + "'");
			return -EINVAL;
		}

		const size_t cnt = static_cast<size_t>(rt.shape[0]);
		auto read_u64_elem = [&](size_t idx, uint64_t &out_v) -> bool {
			if (dt_str == "I64") {
				int64_t v = 0;
				std::memcpy(&v, rt.data + idx * 8u, 8u);
				if (v < 0)
					return false;
				out_v = static_cast<uint64_t>(v);
				return true;
			}
			if (dt_str == "U64") {
				std::memcpy(&out_v, rt.data + idx * 8u, 8u);
				return true;
			}
			if (dt_str == "I32") {
				int32_t v = 0;
				std::memcpy(&v, rt.data + idx * 4u, 4u);
				if (v < 0)
					return false;
				out_v = static_cast<uint64_t>(v);
				return true;
			}
			uint32_t v = 0u;
			std::memcpy(&v, rt.data + idx * 4u, 4u);
			out_v = static_cast<uint64_t>(v);
			return true;
		};

		if (is_ple_mult) {
			std::vector<uint64_t> vals(cnt);
			for (size_t i = 0u; i < cnt; i++) {
				if (!read_u64_elem(i, vals[i])) {
					set_err(err, "negative PLE multiplier in '" + rname + "'");
					return -EINVAL;
				}
			}
			if (!ple_mult_by_layer.emplace(pl_layer, std::move(vals)).second) {
				set_err(err,
				        "duplicate PLE multiplier metadata in '" + rname + "'");
				return -EINVAL;
			}
		} else {
			std::vector<uint32_t> vals(cnt);
			for (size_t i = 0u; i < cnt; i++) {
				uint64_t v = 0u;
				if (!read_u64_elem(i, v) || v > kU32Max ||
				    (is_ple_vsz && v == 0u)) {
					set_err(err, "invalid PLE head metadata constant in '" +
					                     rname + "'");
					return -EINVAL;
				}
				vals[i] = static_cast<uint32_t>(v);
			}
			auto &dst_map = is_ple_off ? ple_off_by_layer : ple_vsz_by_layer;
			if (!dst_map.emplace(pl_layer, std::move(vals)).second) {
				set_err(err, "duplicate PLE head metadata in '" + rname + "'");
				return -EINVAL;
			}
		}
	}

	std::vector<uint32_t> expected_layers = cfg.ple_layers;
	if (expected_layers.empty()) {
		if (!ple_mult_by_layer.empty()) {
			for (const auto &kv : ple_mult_by_layer)
				expected_layers.push_back(kv.first);
		} else if (!ple_off_by_layer.empty()) {
			for (const auto &kv : ple_off_by_layer)
				expected_layers.push_back(kv.first);
		} else if (!ple_vsz_by_layer.empty()) {
			for (const auto &kv : ple_vsz_by_layer)
				expected_layers.push_back(kv.first);
		}
	}

	auto validate_and_flatten = [&](const auto &by_layer, auto &dst_vec,
	                                const char *label) -> int {
		if (by_layer.empty())
			return 0;
		if (expected_layers.size() != by_layer.size()) {
			set_err(err, std::string("PLE ") + label + " layer count mismatch");
			return -EINVAL;
		}
		dst_vec.clear();
		size_t per_layer_len = 0u;
		for (uint32_t pl : expected_layers) {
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

	if (int rc = validate_and_flatten(ple_mult_by_layer, cfg.ple_layer_multipliers,
	                                  "layer_multipliers");
	    rc != 0)
		return rc;
	if (int rc = validate_and_flatten(ple_off_by_layer, cfg.ple_head_offsets, "head_offsets");
	    rc != 0)
		return rc;
	if (int rc = validate_and_flatten(ple_vsz_by_layer, cfg.ple_head_vocab_sizes,
	                                  "head_vocab_sizes");
	    rc != 0)
		return rc;
	return 0;
}

int sf_classify_common_unquantized_tensor(const ModelConfig &cfg, const std::string &canon,
                                          const SafetensorsTensorEntry &entry,
                                          SfCommonTransform &out_kind, TensorView &out_tv,
                                          std::string *err)
{
	const bool is_ssm_a = ends_with(canon, ".ssm_a");
	const bool is_conv1d = ends_with(canon, ".ssm_conv1d.weight") ||
	                       ends_with(canon, ".shortconv.conv.weight");
	const bool is_zero_norm = hf_is_zero_centered_norm(cfg.arch, canon);
	const bool is_ssm_1d = is_1d_ssm_cast_tensor(canon);

	if ((is_ssm_a || is_conv1d || is_zero_norm || is_ssm_1d) &&
	    !plane_dtype_is_float(entry.dtype)) {
		set_err(err, "unsupported non-float dtype on transformed tensor '" +
		                     entry.raw_name + "'");
		return -EINVAL;
	}

	if (is_ssm_a) {
		return set_f32_1d_view(entry, canon, SfCommonTransform::NegExpF32, "ssm_a",
		                       out_kind, out_tv, err);
	}
	if (is_conv1d) {
		if (entry.shape.size() < 2u || entry.shape.size() > 3u) {
			set_err(err, "unexpected conv1d shape on '" + entry.raw_name + "'");
			return -EINVAL;
		}
		const uint64_t C = entry.shape[0];
		uint64_t K = 0u;
		if (entry.shape.size() == 3u) {
			if (entry.shape[1] == 1u) {
				K = entry.shape[2];
			} else if (entry.shape[2] == 1u) {
				K = entry.shape[1];
			} else {
				set_err(err, "3D conv1d weight must have a singleton dim on '" +
				                     entry.raw_name + "'");
				return -EINVAL;
			}
		} else {
			K = entry.shape[1];
		}
		uint64_t kc = 0u, nb = 0u;
		if (!checked_mul_u64(K, C, kc) || !checked_mul_u64(kc, 4u, nb) ||
		    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
			set_err(err, "conv1d byte size overflow on '" + entry.raw_name + "'");
			return -EINVAL;
		}
		out_kind = SfCommonTransform::CastF32;
		out_tv = TensorView{};
		out_tv.name = canon;
		out_tv.type = GgmlType::F32;
		out_tv.ndims = 2u;
		out_tv.dims[0] = K;
		out_tv.dims[1] = C;
		out_tv.nbytes = static_cast<size_t>(nb);
		out_tv.data = entry.data;
		return 0;
	}
	if (is_zero_norm) {
		return set_f32_1d_view(entry, canon, SfCommonTransform::NormAddOneF32, "RMSNorm",
		                       out_kind, out_tv, err);
	}
	if (is_ssm_1d) {
		return set_f32_1d_view(entry, canon, SfCommonTransform::CastF32, "1D SSM tensor",
		                       out_kind, out_tv, err);
	}

	GgmlType gt = GgmlType::Unknown;
	if (entry.dtype == PlaneDtype::F32)
		gt = GgmlType::F32;
	else if (entry.dtype == PlaneDtype::F16)
		gt = GgmlType::F16;
	else if (entry.dtype == PlaneDtype::BF16)
		gt = GgmlType::BF16;
	else {
		set_err(err, "unsupported unquantized dtype on '" + entry.raw_name + "'");
		return -ENOTSUP;
	}

	out_kind = SfCommonTransform::Direct;
	out_tv = TensorView{};
	out_tv.name = canon;
	out_tv.type = gt;
	if (canon == "vision.patch_embed.weight" && entry.shape.size() > 2u) {
		/* Conv patch kernel [out, in, (t,) kh, kw] -> 2D [in_flat, out]. */
		uint64_t in_flat = 1u;
		for (size_t i = 1u; i < entry.shape.size(); i++) {
			if (!checked_mul_u64(in_flat, entry.shape[i], in_flat)) {
				set_err(err, "vision.patch_embed.weight dim overflow on '" +
				                     entry.raw_name + "'");
				return -EINVAL;
			}
		}
		out_tv.ndims = 2u;
		out_tv.dims[0] = in_flat;
		out_tv.dims[1] = entry.shape[0];
	} else if (canon == "vision.pos_embed.weight" && entry.shape.size() == 3u) {
		uint64_t rows = 0u;
		if (!checked_mul_u64(entry.shape[0], entry.shape[1], rows)) {
			set_err(err,
			        "vision.pos_embed.weight dim overflow on '" + entry.raw_name + "'");
			return -EINVAL;
		}
		out_tv.ndims = 2u;
		out_tv.dims[0] = entry.shape[2];
		out_tv.dims[1] = rows;
	} else if (entry.shape.empty() && entry.nbytes > 0u) {
		out_tv.ndims = 1u;
		out_tv.dims[0] = 1u;
	} else {
		out_tv.ndims = static_cast<uint32_t>(std::min<size_t>(entry.shape.size(), 4u));
		for (uint32_t i = 0u; i < out_tv.ndims; i++)
			out_tv.dims[i] = entry.shape[out_tv.ndims - 1u - i];
	}
	out_tv.data = entry.data;
	out_tv.nbytes = entry.nbytes;
	out_tv.bundle = weight_bundle_from_tensor_view(out_tv);
	return 0;
}

int sf_concat_stacked_experts_bytes(const std::vector<std::vector<uint8_t>> &slices,
                                    std::vector<uint8_t> &out, std::string *err)
{
	if (slices.empty()) {
		out.clear();
		set_err(err, "empty stacked expert slice list");
		return -EINVAL;
	}
	size_t total = 0u;
	bool aliased = false;
	for (const auto &s : slices) {
		if (&s == &out)
			aliased = true;
		if (__builtin_add_overflow(total, s.size(), &total)) {
			set_err(err, "stacked expert byte size overflow");
			return -EINVAL;
		}
	}
	if (aliased) {
		std::vector<uint8_t> buf;
		buf.reserve(total);
		for (const auto &s : slices) {
			if (!s.empty())
				buf.insert(buf.end(), s.begin(), s.end());
		}
		out = std::move(buf);
		return 0;
	}
	out.clear();
	out.reserve(total);
	for (const auto &s : slices) {
		if (!s.empty())
			out.insert(out.end(), s.begin(), s.end());
	}
	return 0;
}

int sf_materialize_stacked_experts_direct(uint32_t n_experts, uint32_t n_planes,
                                          const size_t *expert_plane_bytes,
                                          const SfExpertPlaneWriter &writer,
                                          std::vector<std::vector<uint8_t>> &out_planes,
                                          std::string *err,
                                          const SfExpertPlaneAllocator &plane_allocator)
{
	out_planes.clear();
	if (n_experts == 0u || n_planes == 0u || n_planes > kMaxWeightPlanes ||
	    !expert_plane_bytes || !writer) {
		set_err(err, "invalid arguments for direct stacked expert materialization");
		return -EINVAL;
	}

	const size_t max_vec_bytes = std::vector<uint8_t>{}.max_size();
	size_t total_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < n_planes; ++p) {
		if (!checked_mul_size(static_cast<size_t>(n_experts), expert_plane_bytes[p],
		                      total_bytes[p]) ||
		    total_bytes[p] > max_vec_bytes) {
			set_err(err, "stacked expert plane byte size overflow");
			return -EOVERFLOW;
		}
	}

	try {
		out_planes.resize(n_planes);
		for (uint32_t p = 0u; p < n_planes; ++p) {
			if (total_bytes[p] > 0u) {
				if (plane_allocator)
					plane_allocator(out_planes[p], total_bytes[p]);
				else
					out_planes[p].resize(total_bytes[p]);
			}
		}
	} catch (const std::length_error &) {
		out_planes.clear();
		set_err(err, "stacked expert plane byte size overflow");
		return -EOVERFLOW;
	} catch (const std::bad_alloc &) {
		out_planes.clear();
		if (err) {
			try {
				err->assign("out of memory");
			} catch (...) {
			}
		}
		return -ENOMEM;
	}

	for (uint32_t e = 0u; e < n_experts; ++e) {
		for (uint32_t p = 0u; p < n_planes; ++p) {
			const size_t stride = expert_plane_bytes[p];
			size_t offset = 0u;
			if (!checked_mul_size(static_cast<size_t>(e), stride, offset) ||
			    offset > out_planes[p].size() ||
			    stride > out_planes[p].size() - offset) {
				out_planes.clear();
				set_err(err, "stacked expert plane offset out of bounds");
				return -EOVERFLOW;
			}
			uint8_t *dst = (stride > 0u) ? (out_planes[p].data() + offset) : nullptr;
			const int rc = writer(e, p, dst, stride, err);
			if (rc != 0) {
				out_planes.clear();
				return rc;
			}
		}
	}
	return 0;
}

int sf_materialize_stacked_expert_bundle(const WeightBundle &stacked_bundle, size_t n_experts,
                                         const SfExpertBundleMaterializer &materialize_expert,
                                         std::vector<std::vector<uint8_t>> &plane_scratch,
                                         WeightBundle &out, std::string *err)
{
	const WeightBundle stacked_meta = stacked_bundle;
	plane_scratch.clear();
	out = WeightBundle{};
	out.materialized = false;
	if (n_experts == 0u ||
	    n_experts > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
	    !materialize_expert) {
		set_err(err, "invalid stacked expert bundle arguments");
		return -EINVAL;
	}
	const uint32_t np = stacked_meta.n_planes;
	if (np == 0u || np > kMaxWeightPlanes) {
		set_err(err, "invalid stacked expert plane count");
		return -EINVAL;
	}

	size_t expert_plane_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < np; ++p) {
		const uint64_t stride = stacked_meta.planes[p].expert_stride;
		if (stride > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
			set_err(err, "stacked expert plane stride overflow");
			return -EOVERFLOW;
		}
		expert_plane_bytes[p] = static_cast<size_t>(stride);
	}

	uint32_t cached_expert = std::numeric_limits<uint32_t>::max();
	std::vector<std::vector<uint8_t>> one_scratch;
	WeightBundle cached_eb{};
	const int rc = sf_materialize_stacked_experts_direct(
		static_cast<uint32_t>(n_experts), np, expert_plane_bytes,
		[&](uint32_t expert_idx, uint32_t plane_idx, uint8_t *dst, size_t expected_bytes,
	            std::string *werr) -> int {
			if (expert_idx != cached_expert) {
				const int mrc = materialize_expert(expert_idx, one_scratch,
			                                           cached_eb, werr);
				if (mrc != 0)
					return mrc;
				if (cached_eb.n_planes != np) {
					set_err(werr,
				                "expert plane count mismatch in stacked experts");
					return -EINVAL;
				}
				cached_expert = expert_idx;
			}
			if (cached_eb.planes[plane_idx].nbytes != expected_bytes) {
				set_err(werr, "expert plane byte size mismatch in stacked experts");
				return -EINVAL;
			}
			if (expected_bytes > 0u) {
				if (!cached_eb.planes[plane_idx].data || !dst) {
					set_err(werr, "null expert plane data in stacked experts");
					return -EINVAL;
				}
				std::memcpy(dst, cached_eb.planes[plane_idx].data, expected_bytes);
			}
			return 0;
		},
		plane_scratch, err);
	if (rc != 0)
		return rc;

	out = stacked_meta;
	out.materialized = true;
	for (uint32_t p = 0u; p < np; ++p) {
		out.planes[p].data = plane_scratch[p].data();
		out.planes[p].nbytes = plane_scratch[p].size();
	}
	return 0;
}

SafetensorsRecipeStore::~SafetensorsRecipeStore()
{
	archive_.close();
}

void SafetensorsRecipeStore::close()
{
	archive_.close();
	recipes_.clear();
	recipe_index_.clear();
	has_vision_ = false;
	on_close();
}

int SafetensorsRecipeStore::open(const std::string &path, std::string *err)
{
	close();
	int rc = archive_.open(path, err);
	if (rc != 0)
		return rc;
	rc = build_canonical_recipes(err);
	if (rc != 0) {
		close();
		return rc;
	}
	hf_reconcile_model_config([this](const std::string &name) { return find_tensor(name); },
	                          archive_.mutable_config());
	/* Re-validate and re-flatten PLE metadata against the reconciled cfg.ple_layers. */
	rc = sf_extract_ple_metadata(archive_, archive_.mutable_config(), err);
	if (rc != 0) {
		close();
		return rc;
	}
	return 0;
}

const TensorView *SafetensorsRecipeStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void SafetensorsRecipeStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const Recipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int SafetensorsRecipeStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, std::string(store_name()) + " is not open");
		return -EINVAL;
	}
	out = archive_.config();
	return 0;
}

int SafetensorsRecipeStore::resolve_tokenizer_source(TokenizerSource &out, std::string *err) const
{
	return archive_.resolve_tokenizer_source(out, err);
}

int SafetensorsRecipeStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, std::string(store_name()) + " is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "model store does not contain a vision encoder");
		return -ENOTSUP;
	}
	const int rc =
		hf_parse_vision_config(archive_.dir_path(), archive_.config_json(), out, err);
	if (rc == 0)
		on_vision_config_parsed(out);
	return rc;
}

int SafetensorsRecipeStore::add_recipe(Recipe rec, std::string *err)
{
	if (recipe_index_.count(rec.view.name) != 0u) {
		set_err(err, "duplicate canonical tensor '" + rec.view.name + "'");
		return -EINVAL;
	}
	recipe_index_[rec.view.name] = recipes_.size();
	recipes_.push_back(std::move(rec));
	return 0;
}

int SafetensorsRecipeStore::assemble_common_stacked_experts(
	const std::map<SfExpertKey, std::map<uint32_t, Recipe>> &per_expert_map, std::string *err)
{
	for (const auto &ekv : per_expert_map) {
		const SfExpertKey &ek = ekv.first;
		const auto &emap = ekv.second;
		if (emap.empty())
			continue;
		const uint32_t E = static_cast<uint32_t>(emap.size());
		const Recipe &first = emap.begin()->second;
		const std::string canon =
			"blk." + std::to_string(ek.layer) + ".ffn_" + ek.base_name + "_exps.weight";

		if (first.view.ndims != 2u || first.view.dims[0] == 0u ||
		    first.view.dims[1] == 0u) {
			set_err(err, "invalid 2D expert shape for " + canon);
			return -EINVAL;
		}

		size_t stacked_bytes = 0u;
		if (!checked_mul_size(first.view.nbytes, static_cast<size_t>(E), stacked_bytes)) {
			set_err(err, "stacked expert byte size overflow for " + canon);
			return -EINVAL;
		}

		Recipe stacked;
		stacked.is_custom = false;
		stacked.common = SfCommonTransform::StackedExperts;
		stacked.view.name = canon;
		stacked.view.format = first.view.format;
		stacked.view.type = first.view.type;
		stacked.view.ndims = 3u;
		stacked.view.dims[0] = first.view.dims[0];
		stacked.view.dims[1] = first.view.dims[1];
		stacked.view.dims[2] = E;
		stacked.view.dims[3] = 1u;
		stacked.view.nbytes = stacked_bytes;
		stacked.view.data = nullptr;
		stacked.view.bundle = first.view.bundle;
		stacked.view.bundle.materialized = false;
		for (uint32_t p = 0u; p < stacked.view.bundle.n_planes; p++) {
			size_t plane_total = 0u;
			if (!checked_mul_size(first.view.bundle.planes[p].nbytes,
			                      static_cast<size_t>(E), plane_total)) {
				set_err(err, "stacked expert plane byte overflow for " + canon);
				return -EINVAL;
			}
			stacked.view.bundle.planes[p].data = nullptr;
			stacked.view.bundle.planes[p].nbytes = plane_total;
			stacked.view.bundle.planes[p].expert_stride =
				static_cast<uint64_t>(first.view.bundle.planes[p].nbytes);
		}

		stacked.expert_recipes.reserve(E);
		for (uint32_t e = 0u; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err,
				        "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			const TensorView &ev = it->second.view;
			if (ev.ndims != 2u || ev.dims[0] != first.view.dims[0] ||
			    ev.dims[1] != first.view.dims[1] || ev.format != first.view.format ||
			    ev.type != first.view.type || ev.nbytes != first.view.nbytes ||
			    ev.bundle.n_planes != first.view.bundle.n_planes ||
			    ev.bundle.bits != first.view.bundle.bits ||
			    ev.bundle.group_size != first.view.bundle.group_size ||
			    ev.bundle.format_flags != first.view.bundle.format_flags) {
				set_err(err, "heterogeneous expert quant/shape inside " + canon);
				return -EINVAL;
			}
			for (uint32_t p = 0u; p < ev.bundle.n_planes; p++) {
				if (ev.bundle.planes[p].dtype !=
				            first.view.bundle.planes[p].dtype ||
				    ev.bundle.planes[p].layout !=
				            first.view.bundle.planes[p].layout ||
				    ev.bundle.planes[p].tile_r !=
				            first.view.bundle.planes[p].tile_r ||
				    ev.bundle.planes[p].tile_k !=
				            first.view.bundle.planes[p].tile_k ||
				    ev.bundle.planes[p].tile_row_phase !=
				            first.view.bundle.planes[p].tile_row_phase ||
				    ev.bundle.planes[p].row_bytes !=
				            first.view.bundle.planes[p].row_bytes ||
				    ev.bundle.planes[p].nbytes !=
				            first.view.bundle.planes[p].nbytes) {
					set_err(err, "heterogeneous expert plane layout/dtype/size "
					             "inside " +
					                     canon);
					return -EINVAL;
				}
			}
			stacked.expert_recipes.push_back(it->second);
		}
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon +
			                     "' (conflicting native 3D and per-expert 2D experts)");
			return -EINVAL;
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}
	return 0;
}

int SafetensorsRecipeStore::materialize_custom_bundle(
	const Recipe &rec, std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	std::string *err) const
{
	plane_scratch.clear();
	out = rec.view.bundle;
	if (out.n_planes == 0u || out.n_planes > kMaxWeightPlanes) {
		set_err(err, "invalid custom WeightBundle plane count on '" + rec.view.name + "'");
		return -EINVAL;
	}
	return 0;
}

int SafetensorsRecipeStore::materialize_custom_expert_slice(
	const Recipe &rec, uint32_t expert_id, std::vector<std::vector<uint8_t>> &plane_scratch,
	WeightBundle &out, std::string *err) const
{
	return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out, err);
}

int SafetensorsRecipeStore::materialize_recipe(const Recipe &rec, std::vector<uint8_t> &scratch,
                                               const uint8_t **out_ptr, size_t *out_nbytes,
                                               std::string *err) const
{
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	if (rec.is_custom || rec.view.bundle.n_planes > 1u ||
	    !weight_format_supports_1d_materialize(rec.view.format)) {
		set_err(err, "multi-plane tensor '" + rec.view.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	switch (rec.common) {
	case SfCommonTransform::Direct:
		if (rec.primary.nbytes > 0u && !rec.primary.data) {
			set_err(err, "null tensor data pointer for direct materialization on '" +
			                     rec.primary.raw_name + "'");
			return -EINVAL;
		}
		if (rec.view.nbytes != rec.primary.nbytes) {
			set_err(err, "byte size mismatch for direct materialization on '" +
			                     rec.primary.raw_name + "'");
			return -EINVAL;
		}
		*out_ptr = rec.primary.data;
		*out_nbytes = rec.primary.nbytes;
		return 0;

	case SfCommonTransform::NormAddOneF32:
	case SfCommonTransform::NegExpF32:
	case SfCommonTransform::CastF32: {
		int rc = sf_apply_f32_transform(archive_, rec.primary, rec.common, scratch, err);
		if (rc != 0)
			return rc;
		*out_ptr = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}

	case SfCommonTransform::StackedExperts: {
		std::vector<std::vector<uint8_t>> slices;
		slices.reserve(rec.expert_recipes.size());
		for (const Recipe &er : rec.expert_recipes) {
			if (er.is_custom) {
				set_err(err, "multi-plane stacked expert tensor '" + rec.view.name +
				                     "' requires materialize_bundle() (no 1D "
				                     "repacking)");
				return -ENOTSUP;
			}
			std::vector<uint8_t> slice;
			int rc = (er.common == SfCommonTransform::Direct)
			                 ? sf_materialize_direct(archive_, er.primary, er.view,
			                                         slice, err)
			                 : sf_apply_f32_transform(archive_, er.primary, er.common,
			                                          slice, err);
			if (rc != 0)
				return rc;
			slices.push_back(std::move(slice));
		}
		int rc = sf_concat_stacked_experts_bytes(slices, scratch, err);
		if (rc != 0)
			return rc;
		*out_ptr = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}
	}
	return -EINVAL;
}

int SafetensorsRecipeStore::materialize_recipe_bundle(
	const Recipe &rec, std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	std::string *err) const
{
	plane_scratch.clear();
	if (rec.is_custom)
		return materialize_custom_bundle(rec, plane_scratch, out, err);
	switch (rec.common) {
	case SfCommonTransform::Direct:
		out = rec.view.bundle;
		if (out.n_planes == 0u)
			out = weight_bundle_from_tensor_view(rec.view);
		return 0;

	case SfCommonTransform::NormAddOneF32:
	case SfCommonTransform::NegExpF32:
	case SfCommonTransform::CastF32: {
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nbytes = 0u;
		int rc = materialize_recipe(rec, sc, &ptr, &nbytes, err);
		if (rc != 0)
			return rc;
		plane_scratch.push_back(std::move(sc));
		TensorView mv = rec.view;
		mv.data = plane_scratch[0].data();
		mv.nbytes = nbytes;
		mv.bundle = WeightBundle{};
		out = weight_bundle_from_tensor_view(mv);
		if (out.n_planes == 0u) {
			out.format = mv.format;
			out.ggml_type = mv.type;
			out.materialized = (mv.data != nullptr);
			out.n_planes = 1u;
			out.planes[0].data = mv.data;
			out.planes[0].nbytes = mv.nbytes;
			out.planes[0].dtype = PlaneDtype::RawBlock;
		}
		return 0;
	}

	case SfCommonTransform::StackedExperts:
		return sf_materialize_stacked_expert_bundle(
			rec.view.bundle, rec.expert_recipes.size(),
			[&](uint32_t expert_idx, std::vector<std::vector<uint8_t>> &scratch,
		            WeightBundle &eb, std::string *werr) -> int {
				int rc = materialize_recipe_bundle(rec.expert_recipes[expert_idx],
			                                           scratch, eb, werr);
				if (rc != 0)
					return rc;
				return on_stacked_expert_bundle(rec, expert_idx, scratch, eb, werr);
			},
			plane_scratch, out, err);
	}
	return -EINVAL;
}

int SafetensorsRecipeStore::materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
                                               const uint8_t **out_ptr, size_t *out_nbytes,
                                               std::string *err) const
{
	/* Fail fast before touching/reserving scratch for any multi-plane or custom-format tensor. */
	if (tv.bundle.n_planes > 1u || !weight_format_supports_1d_materialize(tv.format)) {
		set_err(err, "multi-plane tensor '" + tv.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, std::string("tensor not found in ") + store_name() + ": " + tv.name);
		return -ENOENT;
	}
	const Recipe &rec = recipes_[it->second];
	if (rec.is_custom || rec.view.bundle.n_planes > 1u ||
	    !weight_format_supports_1d_materialize(rec.view.format)) {
		set_err(err, "multi-plane tensor '" + rec.view.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	return materialize_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int SafetensorsRecipeStore::materialize_bundle(const TensorView &tv,
                                               std::vector<std::vector<uint8_t>> &plane_scratch,
                                               WeightBundle &out, std::string *err) const
{
	auto it = recipe_index_.find(tv.name);
	plane_scratch.clear();
	if (it == recipe_index_.end()) {
		set_err(err, std::string("tensor not found in ") + store_name() + ": " + tv.name);
		return -ENOENT;
	}
	const Recipe &rec = recipes_[it->second];
	if (!tensor_view_shape_matches(tv, rec.view))
		return -EINVAL;
	if (rec.is_custom || rec.common == SfCommonTransform::StackedExperts)
		return materialize_recipe_bundle(rec, plane_scratch, out, err);
	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int SafetensorsRecipeStore::materialize_expert_slice(
	const TensorView &tv, uint32_t expert_id, std::vector<std::vector<uint8_t>> &plane_scratch,
	WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, std::string("tensor not found in ") + store_name() + ": " + tv.name);
		return -ENOENT;
	}
	const Recipe &rec = recipes_[it->second];
	if (rec.is_custom)
		return materialize_custom_expert_slice(rec, expert_id, plane_scratch, out, err);
	if (rec.common == SfCommonTransform::StackedExperts) {
		if (expert_id >= rec.expert_recipes.size())
			return -EINVAL;
		int rc = materialize_recipe_bundle(rec.expert_recipes[expert_id], plane_scratch,
		                                   out, err);
		if (rc != 0)
			return rc;
		rc = on_stacked_expert_bundle(rec, expert_id, plane_scratch, out, err);
		if (rc != 0) {
			plane_scratch.clear();
			out = WeightBundle{};
			return rc;
		}
		const uint32_t np = rec.view.bundle.n_planes;
		if (out.n_planes != np) {
			plane_scratch.clear();
			out = WeightBundle{};
			return -EINVAL;
		}
		for (uint32_t p = 0u; p < np; p++)
			out.planes[p].expert_stride = rec.view.bundle.planes[p].expert_stride;
		out.materialized = true;
		return 0;
	}
	return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out, err);
}

} /* namespace cinder */
