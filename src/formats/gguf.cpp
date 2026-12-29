/*
 * Cinder Stage 2b.1 / 2b.2: engine/gguf.cpp
 *
 * Zero-dependency, mmap-backed single- and multi-shard GGUF v2/v3 reader and
 * ModelConfig parser for Llama, Qwen2, Qwen3, Qwen3.5/3.6 (dense + MoE),
 * Qwen3.8-Flash-Next (qwen4exp), Inkling 2, and DeepSeek-family MLA (deepseek2)
 * checkpoints.
 */
#include "formats/gguf.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"
#include "core/mla_model.h"
#include "core/rope_math.h"
#include "formats/encoder_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; /* "GGUF" little-endian */
constexpr size_t   kMinHeaderBytes = 24;     /* magic + version + n_tensors + n_kv */
constexpr int      kMaxArrayDepth = 8;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

class BufReader {
public:
	BufReader(const uint8_t *base, size_t size)
		: base_(base), size_(size), pos_(0) {}

	size_t pos() const { return pos_; }
	size_t remaining() const { return size_ - pos_; }

	bool read_bytes(void *dst, size_t n)
	{
		if (n > remaining())
			return false;
		if (n > 0)
			std::memcpy(dst, base_ + pos_, n);
		pos_ += n;
		return true;
	}

	template <typename T>
	bool read_pod(T &out)
	{
		return read_bytes(&out, sizeof(T));
	}

	bool read_string(std::string &out)
	{
		uint64_t len = 0;
		if (!read_pod(len))
			return false;
		if (len > remaining())
			return false;
		out.assign(reinterpret_cast<const char *>(base_ + pos_),
			   static_cast<size_t>(len));
		pos_ += static_cast<size_t>(len);
		return true;
	}

	bool skip(size_t n)
	{
		if (n > remaining())
			return false;
		pos_ += n;
		return true;
	}

private:
	const uint8_t *base_;
	size_t         size_;
	size_t         pos_;
};

bool is_valid_val_type(uint32_t raw)
{
	return raw <= static_cast<uint32_t>(GgufValType::Float64);
}

size_t min_elem_bytes(GgufValType t)
{
	switch (t) {
	case GgufValType::Uint8:
	case GgufValType::Int8:
	case GgufValType::Bool:    return 1;
	case GgufValType::Uint16:
	case GgufValType::Int16:   return 2;
	case GgufValType::Uint32:
	case GgufValType::Int32:
	case GgufValType::Float32: return 4;
	case GgufValType::Uint64:
	case GgufValType::Int64:
	case GgufValType::Float64:
	case GgufValType::String:  return 8;
	case GgufValType::Array:   return 12;
	}
	return 1;
}

int skip_value(BufReader &r, GgufValType t, int depth, std::string *err)
{
	if (depth > kMaxArrayDepth) {
		set_err(err, "GGUF nested array exceeds maximum depth");
		return -EINVAL;
	}

	switch (t) {
	case GgufValType::Uint8:
	case GgufValType::Int8:
	case GgufValType::Bool:
		return r.skip(1) ? 0 : -EOVERFLOW;
	case GgufValType::Uint16:
	case GgufValType::Int16:
		return r.skip(2) ? 0 : -EOVERFLOW;
	case GgufValType::Uint32:
	case GgufValType::Int32:
	case GgufValType::Float32:
		return r.skip(4) ? 0 : -EOVERFLOW;
	case GgufValType::Uint64:
	case GgufValType::Int64:
	case GgufValType::Float64:
		return r.skip(8) ? 0 : -EOVERFLOW;
	case GgufValType::String: {
		uint64_t len = 0;
		if (!r.read_pod(len) || len > r.remaining())
			return -EOVERFLOW;
		return r.skip(static_cast<size_t>(len)) ? 0 : -EOVERFLOW;
	}
	case GgufValType::Array: {
		uint32_t raw_elem = 0;
		uint64_t count = 0;
		if (!r.read_pod(raw_elem) || !r.read_pod(count))
			return -EOVERFLOW;
		if (!is_valid_val_type(raw_elem)) {
			set_err(err, "GGUF nested array has invalid element type " +
				     std::to_string(raw_elem));
			return -EINVAL;
		}
		auto elem_t = static_cast<GgufValType>(raw_elem);
		size_t min_sz = min_elem_bytes(elem_t);
		if (count > r.remaining() / min_sz) {
			set_err(err, "GGUF nested array count exceeds remaining file bytes");
			return -EOVERFLOW;
		}
		for (uint64_t i = 0; i < count; i++) {
			int rc = skip_value(r, elem_t, depth + 1, err);
			if (rc != 0)
				return rc;
		}
		return 0;
	}
	}
	return -EINVAL;
}

int read_meta_value(BufReader &r, GgufValType t, GgufMetaEntry &entry, std::string *err)
{
	entry = GgufMetaEntry{};
	entry.type = t;
	switch (t) {
	case GgufValType::Uint8: {
		uint8_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		entry.i64 = v;
		return 0;
	}
	case GgufValType::Int8: {
		int8_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Uint16: {
		uint16_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		entry.i64 = v;
		return 0;
	}
	case GgufValType::Int16: {
		int16_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Uint32: {
		uint32_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		entry.i64 = v;
		return 0;
	}
	case GgufValType::Int32: {
		int32_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Float32: {
		float v = 0.0f;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.f64 = static_cast<double>(v);
		return 0;
	}
	case GgufValType::Bool: {
		uint8_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.b = (v != 0);
		entry.u64 = entry.b ? 1u : 0u;
		entry.i64 = entry.b ? 1 : 0;
		return 0;
	}
	case GgufValType::String:
		return r.read_string(entry.str) ? 0 : -EOVERFLOW;
	case GgufValType::Uint64: {
		uint64_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
			entry.i64 = static_cast<int64_t>(v);
		return 0;
	}
	case GgufValType::Int64: {
		int64_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Float64: {
		double v = 0.0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.f64 = v;
		return 0;
	}
	case GgufValType::Array: {
		uint32_t raw_elem = 0;
		uint64_t count = 0;
		if (!r.read_pod(raw_elem) || !r.read_pod(count))
			return -EOVERFLOW;
		if (!is_valid_val_type(raw_elem)) {
			set_err(err, "GGUF array has invalid element type " +
				     std::to_string(raw_elem));
			return -EINVAL;
		}
		auto elem_t = static_cast<GgufValType>(raw_elem);
		entry.elem_type = elem_t;
		size_t min_sz = min_elem_bytes(elem_t);
		if (count > r.remaining() / min_sz) {
			set_err(err, "GGUF array count exceeds remaining file bytes");
			return -EOVERFLOW;
		}
		size_t n = static_cast<size_t>(count);
		switch (elem_t) {
		case GgufValType::String:
			entry.str_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				if (!r.read_string(entry.str_arr[i]))
					return -EOVERFLOW;
			}
			return 0;
		case GgufValType::Uint8:
		case GgufValType::Bool:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint8_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Uint16:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint16_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Uint32:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint32_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Uint64:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint64_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int8:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int8_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int16:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int16_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int32:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int32_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int64:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int64_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Float32:
			entry.f64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				float v = 0.0f;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.f64_arr[i] = static_cast<double>(v);
			}
			return 0;
		case GgufValType::Float64:
			entry.f64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				double v = 0.0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.f64_arr[i] = v;
			}
			return 0;
		case GgufValType::Array:
			for (size_t i = 0; i < n; i++) {
				int rc = skip_value(r, elem_t, 1, err);
				if (rc != 0)
					return rc;
			}
			return 0;
		}
	}
	}
	return -EINVAL;
}

GgmlType decode_ggml_type(uint32_t raw)
{
	switch (raw) {
	case 0:  return GgmlType::F32;
	case 1:  return GgmlType::F16;
	case 2:  return GgmlType::Q4_0;
	case 3:  return GgmlType::Q4_1;
	case 6:  return GgmlType::Q5_0;
	case 7:  return GgmlType::Q5_1;
	case 8:  return GgmlType::Q8_0;
	case 10: return GgmlType::Q2_K;
	case 11: return GgmlType::Q3_K;
	case 12: return GgmlType::Q4_K;
	case 13: return GgmlType::Q5_K;
	case 14: return GgmlType::Q6_K;
	case 16: return GgmlType::IQ2_XXS;
	case 17: return GgmlType::IQ2_XS;
	case 18: return GgmlType::IQ3_XXS;
	case 19: return GgmlType::IQ1_S;
	case 20: return GgmlType::IQ4_NL;
	case 21: return GgmlType::IQ3_S;
	case 22: return GgmlType::IQ2_S;
	case 23: return GgmlType::IQ4_XS;
	case 29: return GgmlType::IQ1_M;
	case 30: return GgmlType::BF16;
	case 34: return GgmlType::TQ1_0;
	case 35: return GgmlType::TQ2_0;
	case 39: return GgmlType::MXFP4;
	case 40: return GgmlType::NVFP4;
	default: return GgmlType::Unknown;
	}
}

/* Fallback block/type sizes for extra upstream GGML types so open() can still
 * bounds-check unused auxiliary tensors while parse_model_config() enforces
 * ggml_type_supported() on all consumed model tensors. */
bool raw_ggml_row_nbytes(uint32_t raw, uint64_t ne0, size_t &out_bytes)
{
	if (ne0 == 0)
		return false;
	uint32_t bs = 0;
	size_t ts = 0;

	GgmlType known = decode_ggml_type(raw);
	if (known != GgmlType::Unknown) {
		bs = ggml_block_size(known);
		ts = ggml_type_size(known);
	} else {
		switch (raw) {
		case 9:  bs = 32;  ts = 36;  break; /* Q8_1 */
		case 15: bs = 256; ts = 292; break; /* Q8_K */
		case 24: bs = 1;   ts = 1;   break; /* I8 */
		case 25: bs = 1;   ts = 2;   break; /* I16 */
		case 26: bs = 1;   ts = 4;   break; /* I32 */
		case 27: bs = 1;   ts = 8;   break; /* I64 */
		case 28: bs = 1;   ts = 8;   break; /* F64 */
		default: return false;
		}
	}

	if (bs == 0 || ts == 0 || (ne0 % bs) != 0)
		return false;

	uint64_t blocks = ne0 / bs;
	uint64_t bytes = 0;
	if (__builtin_mul_overflow(blocks, static_cast<uint64_t>(ts), &bytes))
		return false;
	if (bytes > std::numeric_limits<size_t>::max())
		return false;

	out_bytes = static_cast<size_t>(bytes);
	return true;
}

bool align_up_checked(size_t value, size_t alignment, size_t &out)
{
	if (alignment == 0 || (alignment & (alignment - 1)) != 0)
		return false;
	size_t mask = alignment - 1;
	if (value > std::numeric_limits<size_t>::max() - mask)
		return false;
	out = (value + mask) & ~mask;
	return true;
}

struct ShardPathInfo {
	std::string prefix;
	std::string suffix_after_idx;
	uint32_t    shard_idx_1based = 0;
	uint32_t    shard_total      = 0;
	size_t      idx_width        = 5;
};

bool parse_u32_digits(const std::string &s, size_t start, size_t end, uint32_t &out)
{
	if (start >= end)
		return false;
	uint64_t val = 0;
	for (size_t i = start; i < end; i++) {
		char c = s[i];
		if (c < '0' || c > '9')
			return false;
		val = val * 10u + static_cast<uint64_t>(c - '0');
		if (val > std::numeric_limits<uint32_t>::max())
			return false;
	}
	out = static_cast<uint32_t>(val);
	return true;
}

/* Parse standard GGUF multi-shard naming: <prefix>-XXXXX-of-YYYYY.gguf */
bool parse_shard_path(const std::string &path, ShardPathInfo &info)
{
	const std::string ext = ".gguf";
	const std::string sep = "-of-";
	if (path.size() <= ext.size() + sep.size() + 3)
		return false;
	if (path.compare(path.size() - ext.size(), ext.size(), ext) != 0)
		return false;

	size_t total_end = path.size() - ext.size();
	size_t total_start = total_end;
	while (total_start > 0 && path[total_start - 1] >= '0' && path[total_start - 1] <= '9')
		total_start--;
	if (total_start == total_end)
		return false;

	if (total_start < sep.size() + 2)
		return false;
	size_t sep_pos = total_start - sep.size();
	if (path.compare(sep_pos, sep.size(), sep) != 0)
		return false;

	size_t idx_end = sep_pos;
	size_t idx_start = idx_end;
	while (idx_start > 0 && path[idx_start - 1] >= '0' && path[idx_start - 1] <= '9')
		idx_start--;
	if (idx_start == idx_end || idx_start == 0 || path[idx_start - 1] != '-')
		return false;

	uint32_t shard_idx = 0;
	uint32_t shard_total = 0;
	if (!parse_u32_digits(path, idx_start, idx_end, shard_idx) ||
	    !parse_u32_digits(path, total_start, total_end, shard_total))
		return false;
	if (shard_idx == 0 || shard_total == 0 || shard_idx > shard_total)
		return false;

	info.prefix = path.substr(0, idx_start - 1);
	info.suffix_after_idx = path.substr(sep_pos);
	info.shard_idx_1based = shard_idx;
	info.shard_total = shard_total;
	info.idx_width = idx_end - idx_start;
	return true;
}

std::string make_shard_path(const ShardPathInfo &info, uint32_t idx_1based)
{
	char buf[32];
	int width = static_cast<int>(std::min<size_t>(info.idx_width, 16u));
	std::snprintf(buf, sizeof(buf), "%0*u", width, idx_1based);
	return info.prefix + "-" + buf + info.suffix_after_idx;
}

bool meta_entry_to_u32(const GgufMetaEntry &e, uint32_t &out)
{
	switch (e.type) {
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
		if (e.u64 > std::numeric_limits<uint32_t>::max())
			return false;
		out = static_cast<uint32_t>(e.u64);
		return true;
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		if (e.i64 < 0 ||
		    static_cast<uint64_t>(e.i64) > std::numeric_limits<uint32_t>::max())
			return false;
		out = static_cast<uint32_t>(e.i64);
		return true;
	default:
		return false;
	}
}

bool is_model_tensor_name(const std::string &name, uint32_t total_blocks)
{
	if (name == "token_embd.weight" || name == "position_embd.weight" ||
	    name == "token_type_embd.weight" || name == "token_types.weight" ||
	    name == "token_embd_norm.weight" || name == "token_embd_norm.bias" ||
	    name == "output_norm.weight" || name == "output_norm.bias" || name == "output.weight" ||
	    name == "cls.weight" || name == "cls.bias" || name == "cls.pooler.weight" ||
	    name == "cls.pooler.bias" || name == "cls.norm.weight" || name == "cls.norm.bias" ||
	    name == "cls.output.weight" || name == "cls.output.bias" || name == "dense_2.weight" ||
	    name == "dense_2.bias" || name == "dense_3.weight" || name == "dense_3.bias" ||
	    name == "output_hc_norm.weight" || name == "output_hc_down.weight" ||
	    name == "output_hc_up.weight" || name == "hc_head_norm.weight" ||
	    name == "hc_head_down.weight" || name == "hc_head_up.weight" ||
	    name == "per_layer_token_embd.weight" || name == "per_layer_tok_embd.weight" ||
	    name == "per_layer_model_proj.weight" || name == "per_layer_proj_norm.weight" ||
	    name == "altup_proj.weight" || name == "altup_unembd_proj.weight" ||
	    name == "rope_freqs.weight")
		return true;

	if (name.rfind("blk.", 0) == 0) {
		size_t dot = name.find('.', 4);
		if (dot != std::string::npos && dot > 4) {
			uint64_t layer = 0;
			bool ok = true;
			for (size_t i = 4; i < dot; i++) {
				char c = name[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				layer = layer * 10 + static_cast<uint64_t>(c - '0');
				if (layer >= total_blocks) {
					ok = false;
					break;
				}
			}
			if (ok)
				return true;
		}
	}
	return false;
}

} /* namespace */

GgufFile::~GgufFile()
{
	close();
}

void GgufFile::close()
{
	for (ShardMapping &s : shards_) {
		if (s.mapped != nullptr)
			::munmap(s.mapped, s.size);
		if (s.fd >= 0)
			::close(s.fd);
	}
	shards_.clear();
	total_file_size_ = 0;
	version_ = 0;
	alignment_ = 32;
	meta_.clear();
	meta_order_.clear();
	tensors_.clear();
	raw_tensors_.clear();
	tensor_index_.clear();
	scale_companion_index_.clear();
	has_vision_weights_ = false;
}

int GgufFile::open_single_shard(const std::string &path,
				bool load_metadata,
				std::string *err)
{
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0) {
		int e = errno ? errno : EIO;
		set_err(err, "failed to open GGUF file '" + path + "': " + std::strerror(e));
		return -e;
	}

	struct stat st {};
	if (::fstat(fd, &st) < 0) {
		int e = errno ? errno : EIO;
		::close(fd);
		set_err(err, "fstat failed on '" + path + "': " + std::strerror(e));
		return -e;
	}

	if (!S_ISREG(st.st_mode)) {
		::close(fd);
		set_err(err, "GGUF path is not a regular file: " + path);
		return -EINVAL;
	}

	if (st.st_size < static_cast<off_t>(kMinHeaderBytes)) {
		::close(fd);
		set_err(err, "GGUF file too small for header (" +
			     std::to_string(st.st_size) + " bytes)");
		return -EINVAL;
	}

	size_t fsize = static_cast<size_t>(st.st_size);
	if (fsize > std::numeric_limits<size_t>::max() - total_file_size_) {
		::close(fd);
		set_err(err, "GGUF total mapped size overflow on '" + path + "'");
		return -EOVERFLOW;
	}

	void *ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
	if (ptr == MAP_FAILED) {
		int e = errno ? errno : ENOMEM;
		::close(fd);
		set_err(err, "mmap failed on '" + path + "': " + std::strerror(e));
		return -e;
	}

	uint8_t *mapped = static_cast<uint8_t *>(ptr);
	shards_.push_back(ShardMapping{fd, mapped, fsize});
	total_file_size_ += fsize;

	BufReader r(mapped, fsize);

	uint32_t magic = 0;
	uint32_t ver = 0;
	uint64_t n_tensors = 0;
	uint64_t n_kv = 0;
	if (!r.read_pod(magic) || !r.read_pod(ver) ||
	    !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
		set_err(err, "truncated GGUF header in '" + path + "'");
		return -EOVERFLOW;
	}

	if (magic != kGgufMagic) {
		set_err(err, "invalid GGUF magic (expected 0x46554747 'GGUF')");
		return -EINVAL;
	}
	if (ver != 2u && ver != 3u) {
		set_err(err, "unsupported GGUF version " + std::to_string(ver) +
			     " (expected 2 or 3)");
		return -EINVAL;
	}
	if (load_metadata) {
		version_ = ver;
	}

	if (n_kv > r.remaining() / 12) {
		set_err(err, "GGUF KV count exceeds file bounds");
		return -EOVERFLOW;
	}
	if (n_tensors > r.remaining() / 24) {
		set_err(err, "GGUF tensor count exceeds file bounds");
		return -EOVERFLOW;
	}

	size_t shard_align = 32;
	if (load_metadata) {
		const size_t cap = static_cast<size_t>(std::min<uint64_t>(n_kv, 65536ull));
		meta_.reserve(cap);
		meta_order_.reserve(cap);
	}
	for (uint64_t i = 0; i < n_kv; i++) {
		std::string key;
		uint32_t raw_type = 0;
		if (!r.read_string(key) || !r.read_pod(raw_type)) {
			set_err(err, "truncated GGUF metadata entry " + std::to_string(i));
			return -EOVERFLOW;
		}
		if (!is_valid_val_type(raw_type)) {
			set_err(err, "invalid GGUF metadata value type " +
				     std::to_string(raw_type) + " for key '" + key + "'");
			return -EINVAL;
		}

		auto vt = static_cast<GgufValType>(raw_type);
		if (load_metadata || key == "general.alignment") {
			GgufMetaEntry entry;
			int rc = read_meta_value(r, vt, entry, err);
			if (rc != 0) {
				if (err && err->empty()) {
					set_err(err, "truncated GGUF metadata value for key '" + key + "'");
				}
				return rc;
			}
			if (key == "general.alignment") {
				uint32_t align_u32 = 0;
				if (!meta_entry_to_u32(entry, align_u32) ||
				    align_u32 == 0 || (align_u32 & (align_u32 - 1)) != 0) {
					set_err(err, "invalid general.alignment (must be power of two >= 1)");
					return -EINVAL;
				}
				shard_align = static_cast<size_t>(align_u32);
			}
			if (load_metadata) {
				auto it = meta_.find(key);
				if (it == meta_.end()) {
					meta_order_.push_back(key);
					meta_.emplace(std::move(key), std::move(entry));
				} else {
					it->second = std::move(entry);
				}
			}
		} else {
			int rc = skip_value(r, vt, 0, err);
			if (rc != 0) {
				if (err && err->empty()) {
					set_err(err, "truncated GGUF metadata value for key '" + key + "'");
				}
				return rc;
			}
		}
	}

	if (load_metadata) {
		alignment_ = shard_align;
	}

	struct PendingTensor {
		TensorView view;
		GgufRawTensorDesc raw;
		uint64_t rel_offset = 0;
	};
	std::vector<PendingTensor> pending;
	pending.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 65536ull)));

	for (uint64_t i = 0; i < n_tensors; i++) {
		PendingTensor pt;
		uint32_t ndims = 0;
		if (!r.read_string(pt.view.name) || !r.read_pod(ndims)) {
			set_err(err, "truncated GGUF tensor header " + std::to_string(i));
			return -EOVERFLOW;
		}
		if (ndims == 0 || ndims > 4) {
			set_err(err, "invalid tensor ndims " + std::to_string(ndims) +
				     " for '" + pt.view.name + "'");
			return -EINVAL;
		}
		pt.view.ndims = ndims;
		pt.raw.raw_ndims = ndims;
		for (uint32_t d = 0; d < 4; d++) {
			pt.view.dims[d] = 1;
			pt.raw.raw_dims[d] = 1;
		}
		for (uint32_t d = 0; d < ndims; d++) {
			if (!r.read_pod(pt.view.dims[d])) {
				set_err(err, "truncated GGUF tensor dims for '" + pt.view.name + "'");
				return -EOVERFLOW;
			}
			if (pt.view.dims[d] == 0) {
				set_err(err, "zero tensor dimension in '" + pt.view.name + "'");
				return -EINVAL;
			}
			pt.raw.raw_dims[d] = pt.view.dims[d];
		}

		uint32_t raw_type = 0;
		if (!r.read_pod(raw_type) || !r.read_pod(pt.rel_offset)) {
			set_err(err, "truncated GGUF tensor type/offset for '" + pt.view.name + "'");
			return -EOVERFLOW;
		}
		pt.raw.raw_type = raw_type;
		pt.view.type = decode_ggml_type(raw_type);

		size_t row_bytes = 0;
		if (!raw_ggml_row_nbytes(raw_type, pt.view.dims[0], row_bytes)) {
			set_err(err, "invalid GGML type " + std::to_string(raw_type) +
				     " or row width " + std::to_string(pt.view.dims[0]) +
				     " for tensor '" + pt.view.name + "'");
			return -EINVAL;
		}

		uint64_t n_rows = 1;
		for (uint32_t d = 1; d < ndims; d++) {
			if (__builtin_mul_overflow(n_rows, pt.view.dims[d], &n_rows)) {
				set_err(err, "tensor row count overflow for '" + pt.view.name + "'");
				return -EOVERFLOW;
			}
		}

		uint64_t total_bytes = 0;
		if (__builtin_mul_overflow(static_cast<uint64_t>(row_bytes), n_rows, &total_bytes) ||
		    total_bytes > std::numeric_limits<size_t>::max()) {
			set_err(err, "tensor byte size overflow for '" + pt.view.name + "'");
			return -EOVERFLOW;
		}
		pt.view.nbytes = static_cast<size_t>(total_bytes);

		pending.push_back(std::move(pt));
	}

	if (pending.empty())
		return 0;

	size_t tensor_data_base = 0;
	if (!align_up_checked(r.pos(), shard_align, tensor_data_base)) {
		set_err(err, "tensor data alignment overflow");
		return -EOVERFLOW;
	}
	if (tensor_data_base > fsize) {
		set_err(err, "GGUF tensor data base exceeds file size");
		return -EOVERFLOW;
	}

	tensors_.reserve(tensors_.size() + pending.size());
	raw_tensors_.reserve(raw_tensors_.size() + pending.size());
	tensor_index_.reserve(tensor_index_.size() + pending.size());

	for (size_t i = 0; i < pending.size(); i++) {
		PendingTensor &pt = pending[i];
		if (pt.rel_offset > static_cast<uint64_t>(fsize - tensor_data_base)) {
			set_err(err, "tensor '" + pt.view.name + "' offset exceeds file size");
			return -EOVERFLOW;
		}
		if ((pt.rel_offset % static_cast<uint64_t>(shard_align)) != 0) {
			set_err(err, "tensor '" + pt.view.name + "' offset is not aligned to general.alignment");
			return -EINVAL;
		}
		size_t abs_off = tensor_data_base + static_cast<size_t>(pt.rel_offset);
		if (pt.view.nbytes > fsize - abs_off) {
			set_err(err, "tensor '" + pt.view.name + "' data range exceeds file size");
			return -EOVERFLOW;
		}
		pt.view.data = mapped + abs_off;

		auto [it, inserted] = tensor_index_.emplace(pt.view.name, tensors_.size());
		if (!inserted) {
			set_err(err, "duplicate GGUF tensor name '" + pt.view.name + "'");
			return -EINVAL;
		}
		raw_tensors_.push_back(pt.raw);
		tensors_.push_back(std::move(pt.view));
	}

	return 0;
}

int GgufFile::open(const std::string &path, std::string *err)
{
	close();

	int rc = open_single_shard(path, /*load_metadata=*/true, err);
	if (rc != 0) {
		close();
		return rc;
	}

	ShardPathInfo shard_info;
	bool has_shard_name = parse_shard_path(path, shard_info);

	uint32_t split_count = 0;
	bool has_split_count = get_u32("split.count", split_count);
	if (!has_split_count && has_shard_name && shard_info.shard_total > 1u) {
		split_count = shard_info.shard_total;
	}

	if (split_count <= 1u) {
		register_vision_aliases();
		rc = link_scale_companions(err);
		if (rc != 0)
			close();
		return rc;
	}

	if (!has_shard_name) {
		set_err(err, "multi-shard GGUF (split.count=" + std::to_string(split_count) +
			     ") requires '*-XXXXX-of-YYYYY.gguf' shard naming: " + path);
		close();
		return -EINVAL;
	}

	if (has_split_count && shard_info.shard_total != split_count) {
		set_err(err, "multi-shard GGUF split.count (" + std::to_string(split_count) +
			     ") disagrees with filename shard total (" +
			     std::to_string(shard_info.shard_total) + ")");
		close();
		return -EINVAL;
	}

	uint32_t split_no = 0;
	bool has_split_no = get_u32("split.no", split_no);
	if (has_split_no && split_no >= split_count) {
		set_err(err, "invalid split.no (" + std::to_string(split_no) +
			     ") for split.count (" + std::to_string(split_count) + ")");
		close();
		return -EINVAL;
	}

	/* If caller opened shard k > 1, reload starting from shard 1 for full metadata. */
	if ((has_split_no && split_no != 0u) || shard_info.shard_idx_1based != 1u) {
		std::string shard1_path = make_shard_path(shard_info, 1u);
		close();
		rc = open_single_shard(shard1_path, /*load_metadata=*/true, err);
		if (rc != 0) {
			close();
			return rc;
		}
		uint32_t shard1_count = 0;
		if (get_u32("split.count", shard1_count) && shard1_count != split_count) {
			set_err(err, "shard 1 split.count (" + std::to_string(shard1_count) +
				     ") disagrees with split.count (" +
				     std::to_string(split_count) + ")");
			close();
			return -EINVAL;
		}
	}

	for (uint32_t s = 2u; s <= split_count; s++) {
		std::string sibling = make_shard_path(shard_info, s);
		rc = open_single_shard(sibling, /*load_metadata=*/false, err);
		if (rc != 0) {
			close();
			return rc;
		}
	}

	uint32_t expected_tensors = 0;
	if (get_u32("split.tensors.count", expected_tensors) && expected_tensors > 0u) {
		if (tensors_.size() != static_cast<size_t>(expected_tensors)) {
			set_err(err, "merged tensor count (" + std::to_string(tensors_.size()) +
				     ") does not match split.tensors.count (" +
				     std::to_string(expected_tensors) + ")");
			close();
			return -EINVAL;
		}
	}

	register_vision_aliases();
	rc = link_scale_companions(err);
	if (rc != 0) {
		close();
		return rc;
	}
	return 0;
}

namespace {

bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool is_ple_embd_weight_name(const std::string &name)
{
	return name == "per_layer_token_embd.weight" ||
	       name == "per_layer_tok_embd.weight";
}

bool is_ple_embd_scale_name(const std::string &name)
{
	return name == "per_layer_token_embd.scale" ||
	       name == "per_layer_tok_embd.scale";
}

bool is_inkling2_owned_expert_weight(const std::string &name)
{
	return name.rfind("blk.", 0) == 0 &&
	       (ends_with(name, ".ffn_gate_up_exps.weight") ||
		ends_with(name, ".ffn_down_exps.weight"));
}

bool is_gemma4_owned_router_weight(const std::string &name)
{
	return name.rfind("blk.", 0) == 0 && (ends_with(name, ".ffn_gate_inp.weight") ||
	                                      ends_with(name, ".ffn_down_exps.weight"));
}

int decode_gguf_scale_values(const TensorView &stv,
			     uint64_t expected_experts,
			     bool is_3d,
			     bool require_positive,
			     std::vector<float> &out_vals,
			     std::string *err)
{
	if (stv.type != GgmlType::F32 &&
	    stv.type != GgmlType::F16 &&
	    stv.type != GgmlType::BF16) {
		set_err(err, "unsupported dtype for companion scale tensor '" + stv.name + "'");
		return -ENOTSUP;
	}
	const uint64_t ne = stv.nelements();
	const bool shape_ok = is_3d ? (ne == 1u || ne == expected_experts) : (ne == 1u);
	if (!shape_ok || ne == 0u || !stv.data) {
		set_err(err, "invalid shape for companion scale tensor '" + stv.name + "'");
		return -EINVAL;
	}
	out_vals.resize(static_cast<size_t>(ne));
	dequantize_row(stv.type, stv.data, ne, out_vals.data());
	for (float v : out_vals) {
		if (!std::isfinite(v) || (require_positive && !(v > 0.0f))) {
			set_err(err, "invalid value in companion scale tensor '" + stv.name + "'");
			return -EINVAL;
		}
	}
	return 0;
}

} /* namespace */

int GgufFile::link_scale_companions(std::string *err)
{
	scale_companion_index_.clear();
	std::string arch;
	get_string("general.architecture", arch);
	const bool is_inkling2 = (arch == "inkling2_loop");
	const bool is_gemma4 = (arch == "gemma4");

	std::vector<float> vals;
	for (TensorView &tv : tensors_) {
		if (tv.ndims != 2u && tv.ndims != 3u)
			continue;
		if (!ends_with(tv.name, ".weight") || is_ple_embd_weight_name(tv.name))
			continue;
		const std::string stem = tv.name.substr(0, tv.name.size() - 7u);
		const bool is_3d = (tv.ndims == 3u);
		const uint64_t exp_count = is_3d ? tv.dims[2] : 1u;

		/* Validate optional <stem>.input_scale (calibration scalar, unused by FP32/FP16 activations). */
		auto it_in = tensor_index_.find(stem + ".input_scale");
		if (it_in != tensor_index_.end()) {
			int rc = decode_gguf_scale_values(tensors_[it_in->second], exp_count, is_3d,
							  /*require_positive=*/true, vals, err);
			if (rc != 0)
				return rc;
		}

		auto it_sc = tensor_index_.find(stem + ".scale");
		if (it_sc == tensor_index_.end())
			continue;

		/* Gemma 4 owns ffn_gate_inp.scale (router.scale [d_model]) and
		 * ffn_down_exps.scale (router.per_expert_scale [n_experts]) as model tensors. */
		if (is_gemma4 && is_gemma4_owned_router_weight(tv.name))
			continue;

		const TensorView &stv = tensors_[it_sc->second];
		int rc = decode_gguf_scale_values(stv, exp_count, is_3d,
						  /*require_positive=*/false, vals, err);
		if (rc != 0)
			return rc;

		/* Inkling 2 owns ffn_gate_up_exps.scale and ffn_down_exps.scale separately. */
		if (is_inkling2 && is_inkling2_owned_expert_weight(tv.name)) {
			if (stv.nelements() != exp_count) {
				set_err(err, "invalid shape for Inkling 2 expert scale tensor '" + stv.name + "'");
				return -EINVAL;
			}
			continue;
		}

		WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (wb.n_planes != 1u) {
			set_err(err, "cannot attach companion scale to '" + tv.name + "'");
			return -EINVAL;
		}
		wb.n_planes     = 2u;
		wb.format_flags = kGgmlFlagHasGlobalScale;
		wb.planes[1]    = WeightPlane{};
		wb.planes[1].dtype          = PlaneDtype::F32;
		wb.planes[1].layout         = PlaneLayout::InputVec;
		wb.planes[1].row_bytes      = 0u;
		wb.planes[1].nbytes         = static_cast<size_t>(stv.nelements() * 4u);
		wb.planes[1].expert_stride  = (is_3d && stv.nelements() == exp_count) ? 4u : 0u;
		wb.planes[1].tile_r         = 1u;
		wb.planes[1].tile_k         = 1u;
		wb.planes[1].tile_row_phase = 0u;
		if (stv.type == GgmlType::F32) {
			wb.planes[1].data = stv.data;
			wb.materialized   = true;
		} else {
			wb.planes[1].data = nullptr;
			wb.materialized   = false;
			scale_companion_index_[tv.name] = it_sc->second;
		}
		tv.bundle = wb;
	}
	return 0;
}

const GgufMetaEntry *GgufFile::find_meta(const std::string &key) const
{
	auto it = meta_.find(key);
	return it != meta_.end() ? &it->second : nullptr;
}

void GgufFile::for_each_meta(
	const std::function<void(const std::string &, const GgufMetaEntry &)> &fn) const
{
	if (!fn)
		return;
	for (const std::string &key : meta_order_) {
		auto it = meta_.find(key);
		if (it != meta_.end())
			fn(it->first, it->second);
	}
}

bool GgufFile::get_string(const std::string &key, std::string &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::String)
		return false;
	out = e->str;
	return true;
}

bool GgufFile::get_u32(const std::string &key, uint32_t &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e)
		return false;
	switch (e->type) {
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
		if (e->u64 > std::numeric_limits<uint32_t>::max())
			return false;
		out = static_cast<uint32_t>(e->u64);
		return true;
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		if (e->i64 < 0 ||
		    static_cast<uint64_t>(e->i64) > std::numeric_limits<uint32_t>::max())
			return false;
		out = static_cast<uint32_t>(e->i64);
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_i32(const std::string &key, int32_t &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e)
		return false;
	switch (e->type) {
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		if (e->i64 < std::numeric_limits<int32_t>::min() ||
		    e->i64 > std::numeric_limits<int32_t>::max())
			return false;
		out = static_cast<int32_t>(e->i64);
		return true;
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
		if (e->u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
			return false;
		out = static_cast<int32_t>(e->u64);
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_f32(const std::string &key, float &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e)
		return false;
	if (e->type == GgufValType::Float32 || e->type == GgufValType::Float64) {
		out = static_cast<float>(e->f64);
		return true;
	}
	return false;
}

bool GgufFile::get_bool(const std::string &key, bool &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Bool)
		return false;
	out = e->b;
	return true;
}

bool GgufFile::get_string_array(const std::string &key, std::vector<std::string> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array || e->elem_type != GgufValType::String)
		return false;
	out = e->str_arr;
	return true;
}

bool GgufFile::get_f32_array(const std::string &key, std::vector<float> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;
	if (e->elem_type != GgufValType::Float32 && e->elem_type != GgufValType::Float64)
		return false;
	out.resize(e->f64_arr.size());
	for (size_t i = 0; i < e->f64_arr.size(); i++)
		out[i] = static_cast<float>(e->f64_arr[i]);
	return true;
}

bool GgufFile::get_i32_array(const std::string &key, std::vector<int32_t> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;

	switch (e->elem_type) {
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		out.resize(e->i64_arr.size());
		for (size_t i = 0; i < e->i64_arr.size(); i++) {
			if (e->i64_arr[i] < std::numeric_limits<int32_t>::min() ||
			    e->i64_arr[i] > std::numeric_limits<int32_t>::max()) {
				out.clear();
				return false;
			}
			out[i] = static_cast<int32_t>(e->i64_arr[i]);
		}
		return true;
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
	case GgufValType::Bool:
		out.resize(e->u64_arr.size());
		for (size_t i = 0; i < e->u64_arr.size(); i++) {
			if (e->u64_arr[i] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
				out.clear();
				return false;
			}
			out[i] = static_cast<int32_t>(e->u64_arr[i]);
		}
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_u32_array(const std::string &key, std::vector<uint32_t> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;

	switch (e->elem_type) {
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
	case GgufValType::Bool:
		out.resize(e->u64_arr.size());
		for (size_t i = 0; i < e->u64_arr.size(); i++) {
			if (e->u64_arr[i] > std::numeric_limits<uint32_t>::max()) {
				out.clear();
				return false;
			}
			out[i] = static_cast<uint32_t>(e->u64_arr[i]);
		}
		return true;
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		out.resize(e->i64_arr.size());
		for (size_t i = 0; i < e->i64_arr.size(); i++) {
			if (e->i64_arr[i] < 0 ||
			    static_cast<uint64_t>(e->i64_arr[i]) > std::numeric_limits<uint32_t>::max()) {
				out.clear();
				return false;
			}
			out[i] = static_cast<uint32_t>(e->i64_arr[i]);
		}
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_u64_array(const std::string &key, std::vector<uint64_t> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;

	switch (e->elem_type) {
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
	case GgufValType::Bool:
		out = e->u64_arr;
		return true;
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		out.resize(e->i64_arr.size());
		for (size_t i = 0; i < e->i64_arr.size(); i++) {
			if (e->i64_arr[i] < 0) {
				out.clear();
				return false;
			}
			out[i] = static_cast<uint64_t>(e->i64_arr[i]);
		}
		return true;
	default:
		return false;
	}
}

const TensorView *GgufFile::find_tensor(const std::string &name) const
{
	auto it = tensor_index_.find(name);
	if (it == tensor_index_.end())
		return nullptr;
	return &tensors_[it->second];
}

void GgufFile::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorView &tv : tensors_)
		fn(tv.name, tv);
}

const GgufRawTensorDesc *GgufFile::raw_tensor_desc(size_t idx) const
{
	return (idx < raw_tensors_.size()) ? &raw_tensors_[idx] : nullptr;
}

/*
 * Inkling 2 (inkling2_loop) looped-transformer hyperparameters. Mirrors the
 * reference loader validation: uniform attention geometry, a loop core that
 * starts and ends on attention-residual block boundaries, and a padded
 * vocabulary that covers the tokenizer.
 */
static int parse_inkling2_params(const GgufFile &g,
				 const std::string &p,
				 ModelConfig &out,
				 std::string *err)
{
	Inkling2Params &ik = out.inkling2;
	auto req_u32 = [&](const char *key, uint32_t &dst) -> bool {
		if (g.get_u32(p + key, dst) && dst > 0u)
			return true;
		set_err(err, "missing or zero '" + p + key + "'");
		return false;
	};
	auto req_f32 = [&](const char *key, float &dst, bool allow_zero) -> bool {
		if (g.get_f32(p + key, dst) && std::isfinite(dst) &&
		    (allow_zero ? dst >= 0.0f : dst > 0.0f))
			return true;
		set_err(err, "missing or invalid '" + p + key + "'");
		return false;
	};

	if (!req_u32("vocab_size_unpadded", out.vocab_size) ||
	    !req_u32("loop.start", ik.loop_start) ||
	    !req_u32("loop.end", ik.loop_end) ||
	    !req_u32("loop.count", ik.loop_passes) ||
	    !req_u32("loop.gate_rank", ik.loop_gate_rank) ||
	    !req_u32("attn_res.block_size", ik.attn_res_block) ||
	    !req_u32("attention.sliding_window", ik.sliding_window) ||
	    !req_u32("attention.relative_length", ik.rel_dim) ||
	    !req_u32("attention.relative_extent", ik.rel_extent) ||
	    !req_u32("attention.log_scale_floor", ik.log_scale_floor) ||
	    !req_u32("shortconv.l_cache", ik.shortconv_kernel) ||
	    !req_f32("attention.qk_clip", ik.qk_clip, false) ||
	    !req_f32("attention.relative_clip", ik.rel_clip, false) ||
	    !req_f32("attention.log_scale_alpha", ik.log_scale_alpha, true) ||
	    !req_f32("activation.situ_beta", ik.situ_beta, false) ||
	    !req_f32("activation.situ_linear_beta", ik.situ_linear_beta, false))
		return -EINVAL;

	ik.final_logit_softcap = 0.0f;
	if (g.find_meta(p + "final_logit_softcapping") &&
	    !req_f32("final_logit_softcapping", ik.final_logit_softcap, true))
		return -EINVAL;

	bool varying = false;
	if (g.get_bool(p + "loop.varying", varying) && varying) {
		set_err(err, "inkling2_loop: variable loop passes are not supported");
		return -ENOTSUP;
	}

	ik.vocab_padded = out.vocab_size;
	g.get_u32(p + "vocab_size", ik.vocab_padded);
	if (const TensorView *emb = g.find_tensor("token_embd.weight");
	    emb && emb->ndims >= 2 && emb->dims[1] <= std::numeric_limits<uint32_t>::max())
		ik.vocab_padded = static_cast<uint32_t>(emb->dims[1]);
	if (out.vocab_size > ik.vocab_padded) {
		set_err(err, "inkling2_loop: unpadded vocabulary exceeds the embedding rows");
		return -EINVAL;
	}

	std::vector<uint32_t> pattern;
	if (!g.get_u32_array(p + "attention.sliding_window_pattern", pattern) ||
	    pattern.size() != out.n_layers) {
		set_err(err, "inkling2_loop: '" + p +
			     "attention.sliding_window_pattern' must list every layer");
		return -EINVAL;
	}
	ik.swa_layers.assign(pattern.size(), 0u);
	for (size_t i = 0; i < pattern.size(); i++)
		ik.swa_layers[i] = pattern[i] != 0u ? 1u : 0u;

	const uint32_t blk = ik.attn_res_block;
	if (ik.loop_passes < 2u || ik.loop_start >= ik.loop_end ||
	    ik.loop_end > out.n_layers || (ik.loop_start % blk) != 0u ||
	    (ik.loop_end % blk) != 0u) {
		set_err(err, "inkling2_loop: invalid loop core [" + std::to_string(ik.loop_start) +
			     ", " + std::to_string(ik.loop_end) + ") x " +
			     std::to_string(ik.loop_passes) + " for block size " + std::to_string(blk));
		return -EINVAL;
	}
	{
		/* Bound the visit schedule like block_count (per-visit KV/conv state). */
		const uint64_t visits = static_cast<uint64_t>(out.n_layers) +
					static_cast<uint64_t>(ik.loop_passes - 1u) *
						(ik.loop_end - ik.loop_start);
		if (visits > 4096u) {
			set_err(err, "inkling2_loop: loop schedule exceeds 4096 layer visits");
			return -EINVAL;
		}
	}
	if (ik.shortconv_kernel < 2u || ik.shortconv_kernel > 64u) {
		set_err(err, "inkling2_loop: short-convolution kernel must be in [2, 64]");
		return -EINVAL;
	}
	if (out.n_mtp_layers != 0u) {
		set_err(err, "inkling2_loop: nextn MTP blocks are not supported");
		return -ENOTSUP;
	}

	/* Attention geometry must be uniform across layers and both layer kinds. */
	std::vector<uint32_t> heads;
	std::vector<uint32_t> kv_heads;
	if (g.get_u32_array(p + "attention.head_count", heads)) {
		for (uint32_t h : heads) {
			if (h != out.n_heads) {
				set_err(err, "inkling2_loop: per-layer head counts must be uniform");
				return -ENOTSUP;
			}
		}
	}
	if (g.get_u32_array(p + "attention.head_count_kv", kv_heads)) {
		for (uint32_t h : kv_heads) {
			if (h != out.n_kv_heads) {
				set_err(err, "inkling2_loop: per-layer KV head counts must be uniform");
				return -ENOTSUP;
			}
		}
	}
	uint32_t v_len = out.head_dim;
	uint32_t k_swa = out.head_dim;
	uint32_t v_swa = out.head_dim;
	g.get_u32(p + "attention.value_length", v_len);
	g.get_u32(p + "attention.key_length_swa", k_swa);
	g.get_u32(p + "attention.value_length_swa", v_swa);
	if (v_len != out.head_dim || k_swa != out.head_dim || v_swa != out.head_dim) {
		set_err(err, "inkling2_loop: key/value head sizes must match across layer kinds");
		return -ENOTSUP;
	}
	if (!out.is_moe() || out.n_experts_used == 0u || out.d_ff_expert == 0u) {
		set_err(err, "inkling2_loop: incomplete MoE dimensions");
		return -EINVAL;
	}

	out.rotary_dim = 0u; /* no RoPE: positions enter through the relative bias */
	out.rope_theta = 0.0f;
	out.layer_kinds.assign(out.n_layers, LayerKind::FullAttention);
	out.has_attn_output_gate = true;
	return 0;
}

/*
 * DeepSeek-family `deepseek2` metadata (MLA ranks and per-head sizes, YaRN, noaux_tc / softmax
 * routing). The raw keys are gathered here; mla_apply_gguf_meta() owns their interpretation so
 * the GGUF and HF front ends agree on the resulting ModelConfig.
 */
static int parse_deepseek_mla_params(const GgufFile &g,
				     const std::string &p,
				     uint32_t first_moe_layer,
				     ModelConfig &out,
				     std::string *err)
{
	MlaGgufMeta meta;
	g.get_u32(p + "attention.q_lora_rank", meta.q_lora_rank);
	g.get_u32(p + "attention.kv_lora_rank", meta.kv_lora_rank);
	g.get_u32(p + "attention.key_length", meta.key_length);
	g.get_u32(p + "attention.value_length", meta.value_length);
	g.get_u32(p + "attention.key_length_mla", meta.key_length_mla);
	g.get_u32(p + "attention.value_length_mla", meta.value_length_mla);
	if (!g.get_u32(p + "rope.dimension_count", meta.rope_dim)) {
		set_err(err, "missing '" + p + "rope.dimension_count'");
		return -EINVAL;
	}

	std::string scaling_type;
	if (g.get_string(p + "rope.scaling.type", scaling_type)) {
		if (scaling_type == "yarn") {
			meta.rope_scaling_yarn = true;
		} else if (!scaling_type.empty() && scaling_type != "none") {
			set_err(err, "unsupported '" + p + "rope.scaling.type' '" + scaling_type +
				     "' for MLA (only yarn is implemented)");
			return -ENOTSUP;
		}
	}
	g.get_f32(p + "rope.scaling.factor", meta.rope_scaling_factor);
	g.get_u32(p + "rope.scaling.original_context_length", meta.rope_orig_ctx);
	g.get_f32(p + "rope.scaling.yarn_log_multiplier", meta.yarn_log_mul);
	g.get_f32(p + "rope.scaling.yarn_beta_fast", meta.yarn_beta_fast);
	g.get_f32(p + "rope.scaling.yarn_beta_slow", meta.yarn_beta_slow);
	if (!std::isfinite(meta.rope_scaling_factor) || !std::isfinite(meta.yarn_log_mul) ||
	    !std::isfinite(meta.yarn_beta_fast) || !std::isfinite(meta.yarn_beta_slow)) {
		set_err(err, "non-finite YaRN metadata under '" + p + "rope.scaling.*'");
		return -EINVAL;
	}

	g.get_u32(p + "leading_dense_block_count", meta.leading_dense_blocks);
	g.get_u32(p + "expert_shared_count", meta.expert_shared_count);
	g.get_u32(p + "expert_group_count", meta.expert_group_count);
	g.get_u32(p + "expert_group_used_count", meta.expert_group_used);
	g.get_u32(p + "expert_gating_func", meta.expert_gating_func);
	g.get_f32(p + "expert_weights_scale", meta.expert_weights_scale);
	g.get_bool(p + "expert_weights_norm", meta.expert_weights_norm);
	if (!std::isfinite(meta.expert_weights_scale)) {
		set_err(err, "non-finite '" + p + "expert_weights_scale'");
		return -EINVAL;
	}
	meta.has_router_bias =
		g.find_tensor("blk." + std::to_string(first_moe_layer) + ".exp_probs_b.bias") != nullptr;
	return mla_apply_gguf_meta(meta, out, err);
}

int GgufFile::parse_model_config(ModelConfig &out, std::string *err) const
{
	out = ModelConfig{};

	if (!is_open()) {
		set_err(err, "GgufFile is not open");
		return -EINVAL;
	}

	if (!get_string("general.architecture", out.arch_name)) {
		set_err(err, "missing required metadata key 'general.architecture'");
		return -EINVAL;
	}

	if (out.arch_name == "llama") {
		out.arch = ArchKind::Llama;
	} else if (out.arch_name == "qwen2") {
		out.arch = ArchKind::Qwen2;
	} else if (out.arch_name == "qwen3" || out.arch_name == "qwen3moe") {
		out.arch = ArchKind::Qwen3;
	} else if (out.arch_name == "qwen35") {
		out.arch = ArchKind::Qwen35;
	} else if (out.arch_name == "qwen35moe") {
		out.arch = ArchKind::Qwen35Moe;
	} else if (out.arch_name == "qwen4exp") {
		out.arch = ArchKind::Qwen4Exp;
	} else if (out.arch_name == "inkling2_loop") {
		out.arch = ArchKind::Inkling2Loop;
	} else if (out.arch_name == "deepseek2") {
		out.arch = ArchKind::DeepSeekMla;
	} else if (out.arch_name == "mistral3" || out.arch_name == "ministral" ||
	           out.arch_name == "ministral3") {
		out.arch = ArchKind::Mistral;
	} else if (out.arch_name == "bert") {
		out.arch = ArchKind::Bert;
	} else if (out.arch_name == "modern-bert" || out.arch_name == "modernbert") {
		out.arch = ArchKind::ModernBert;
	} else if (out.arch_name == "gemma-embedding") {
		out.arch = ArchKind::Gemma3;
	} else if (out.arch_name == "gemma" || out.arch_name == "gemma2" ||
	           out.arch_name == "gemma3") {
		bool causal = true;
		if (out.arch_name == "gemma3")
			get_bool(out.arch_name + ".attention.causal", causal);
		out.arch = causal ? ArchKind::Gemma : ArchKind::Gemma3;
	} else if (out.arch_name == "phi3") {
		out.arch = ArchKind::Phi3;
	} else if (out.arch_name == "gpt-oss") {
		out.arch = ArchKind::GptOss;
	} else if (out.arch_name == "llama4") {
		out.arch = ArchKind::Llama4;
	} else if (out.arch_name == "gemma4") {
		out.arch = ArchKind::Gemma4;
	} else if (out.arch_name == "gemma3n") {
		out.arch = ArchKind::Gemma3n;
	} else if (out.arch_name == "minimax-m2") {
		out.arch = ArchKind::MiniMaxM2;
	} else if (out.arch_name == "command-r" || out.arch_name == "cohere2") {
		out.arch = ArchKind::Cohere;
	} else if (out.arch_name == "nemotron_h" || out.arch_name == "nemotron_h_moe") {
		out.arch = ArchKind::NemotronH;
	} else if (out.arch_name == "lfm2" || out.arch_name == "lfm2moe") {
		out.arch = ArchKind::Lfm2;
	} else if (out.arch_name == "granitehybrid") {
		out.arch = ArchKind::GraniteHybrid;
	} else if (out.arch_name == "bamba") {
		out.arch = ArchKind::Bamba;
	} else {
		set_err(err, "unsupported general.architecture '" + out.arch_name + "'");
		return -ENOTSUP;
	}

	const std::string p = out.arch_name + ".";
	const bool is_hybrid_arch = (out.arch == ArchKind::Qwen35 ||
				     out.arch == ArchKind::Qwen35Moe ||
				     out.arch == ArchKind::Qwen4Exp);
	const bool is_mamba2_hybrid_arch =
		(out.arch == ArchKind::NemotronH || out.arch == ArchKind::GraniteHybrid ||
	         out.arch == ArchKind::Bamba);
	const bool is_shortconv_hybrid_arch = (out.arch == ArchKind::Lfm2);

	constexpr uint32_t kMaxLayers = 4096u;
	auto get_u32_or_first = [&](const std::string &key, uint32_t &dst) -> bool {
		if (get_u32(key, dst))
			return true;
		std::vector<uint32_t> arr;
		if (get_u32_array(key, arr) && !arr.empty()) {
			for (uint32_t v : arr) {
				if (v > 0u) {
					dst = v;
					return true;
				}
			}
			dst = arr[0];
			return true;
		}
		return false;
	};

	uint32_t block_count = 0;
	if (!get_u32(p + "block_count", block_count) || block_count == 0 ||
	    block_count > kMaxLayers) {
		set_err(err, "missing, zero, or excessive '" + p + "block_count'");
		return -EINVAL;
	}

	out.n_mtp_layers = 0;
	get_u32(p + "nextn_predict_layers", out.n_mtp_layers);
	constexpr uint32_t kMaxMtpLayers = 64u;
	if (out.n_mtp_layers > kMaxMtpLayers) {
		set_err(err, "excessive '" + p + "nextn_predict_layers' (" +
			     std::to_string(out.n_mtp_layers) + ")");
		return -EINVAL;
	}
	out.n_layers = block_count;
	if (out.n_mtp_layers > 0u) {
		auto has_nextn_block = [&](uint32_t idx) -> bool {
			std::string prefix = "blk." + std::to_string(idx) + ".nextn.";
			if (find_tensor(prefix + "eh_proj.weight") != nullptr)
				return true;
			for (const TensorView &tv : tensors_) {
				if (tv.name.rfind(prefix, 0) == 0)
					return true;
			}
			return false;
		};

		if (out.n_mtp_layers < block_count &&
		    has_nextn_block(block_count - out.n_mtp_layers)) {
			out.n_layers = block_count - out.n_mtp_layers;
		} else if (has_nextn_block(block_count)) {
			out.n_layers = block_count;
		}
		/* Nemotron-H trailing NextN MTP blocks are ignored in causal-LM trunk mode. */
		if (out.arch == ArchKind::NemotronH)
			out.n_mtp_layers = 0u;
	}

	if (!get_u32(p + "embedding_length", out.d_model)) {
		if (const TensorView *emb = find_tensor("token_embd.weight");
		    emb && emb->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.d_model = static_cast<uint32_t>(emb->dims[0]);
		}
	}

	if (!get_u32_or_first(p + "feed_forward_length", out.d_ff)) {
		if (const TensorView *gate = find_tensor("blk.0.ffn_gate.weight");
		    gate && gate->ndims >= 2 &&
		    gate->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff = static_cast<uint32_t>(gate->dims[1]);
		} else if (const TensorView *up = find_tensor("blk.0.ffn_up.weight");
		           up && up->ndims >= 2 &&
		           up->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff = static_cast<uint32_t>(up->dims[1]);
		} else if (const TensorView *gu = find_tensor("blk.0.ffn_gate_up.weight");
		           gu && gu->ndims >= 2 && (gu->dims[1] % 2u) == 0u &&
		           (gu->dims[1] / 2u) <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff = static_cast<uint32_t>(gu->dims[1] / 2u);
		}
	}

	/* MoE fields (qwen3moe / qwen35moe / qwen4exp / mixtral / deepseek2) */
	get_u32(p + "expert_count", out.n_experts);
	get_u32(p + "expert_used_count", out.n_experts_used);

	/* Models with leading dense layers keep expert shapes on the first MoE layer. */
	uint32_t first_moe_layer = 0u;
	if (!get_u32(p + "leading_dense_block_count", first_moe_layer) && out.n_experts > 0u) {
		for (uint32_t l = 0u; l < out.n_layers; l++) {
			const std::string cand = "blk." + std::to_string(l) + ".";
			if (find_tensor(cand + "ffn_gate_exps.weight") != nullptr ||
			    find_tensor(cand + "ffn_gate_up_exps.weight") != nullptr ||
			    find_tensor(cand + "ffn_down_exps.weight") != nullptr) {
				first_moe_layer = l;
				break;
			}
		}
	}
	const std::string moe_blk = "blk." + std::to_string(first_moe_layer) + ".";
	if (!get_u32_or_first(p + "expert_feed_forward_length", out.d_ff_expert)) {
		if (const TensorView *exp_gate = find_tensor(moe_blk + "ffn_gate_exps.weight");
		    exp_gate && exp_gate->ndims >= 2 &&
		    exp_gate->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_expert = static_cast<uint32_t>(exp_gate->dims[1]);
		} else if (const TensorView *exp_gu = find_tensor(moe_blk + "ffn_gate_up_exps.weight");
			   exp_gu && exp_gu->ndims >= 2 && (exp_gu->dims[1] % 2u) == 0u &&
			   (exp_gu->dims[1] / 2u) <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_expert = static_cast<uint32_t>(exp_gu->dims[1] / 2u);
		} else if (const TensorView *exp_down = find_tensor(moe_blk + "ffn_down_exps.weight");
			   exp_down && exp_down->ndims >= 2 &&
			   exp_down->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_expert = static_cast<uint32_t>(exp_down->dims[0]);
		}
		if (out.n_experts > 0u && out.d_ff_expert == 0u && out.d_ff > 0u)
			out.d_ff_expert = out.d_ff;
	}

	const TensorView *shexp_gate = find_tensor(moe_blk + "ffn_gate_shexp.weight");
	if (!get_u32_or_first(p + "expert_shared_feed_forward_length", out.d_ff_shared)) {
		if (shexp_gate && shexp_gate->ndims >= 2 &&
		    shexp_gate->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_shared = static_cast<uint32_t>(shexp_gate->dims[1]);
		} else if (const TensorView *shexp_down = find_tensor(moe_blk + "ffn_down_shexp.weight");
			   shexp_down && shexp_down->ndims >= 2 &&
			   shexp_down->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_shared = static_cast<uint32_t>(shexp_down->dims[0]);
		}
	}
	out.has_shared_expert = (shexp_gate != nullptr ||
	                         find_tensor(moe_blk + "ffn_down_shexp.weight") != nullptr);

	out.expert_weights_scale = 1.0f;
	get_f32(p + "expert_weights_scale", out.expert_weights_scale);
	out.expert_weights_norm = true;
	get_bool(p + "expert_weights_norm", out.expert_weights_norm);

	if (out.d_ff == 0 && out.is_moe()) {
		out.d_ff = (out.d_ff_shared > 0u) ? out.d_ff_shared : out.d_ff_expert;
	}

	get_u32_or_first(p + "attention.head_count", out.n_heads);
	if (!get_u32_or_first(p + "attention.head_count_kv", out.n_kv_heads))
		out.n_kv_heads = out.n_heads;

	out.max_seq_len = 4096;
	get_u32(p + "context_length", out.max_seq_len);

	out.rms_eps = (out.arch == ArchKind::Bert)
	                      ? 1e-12f
	                      : ((out.arch == ArchKind::Cohere || out.arch == ArchKind::Lfm2 ||
	                          out.arch == ArchKind::NemotronH || out.arch == ArchKind::Bamba)
	                                 ? 1e-5f
	                                 : 1e-6f);
	if (!get_f32(p + "attention.layer_norm_rms_epsilon", out.rms_eps))
		get_f32(p + "attention.layer_norm_epsilon", out.rms_eps);
	if (!std::isfinite(out.rms_eps) || out.rms_eps <= 0.0f) {
		set_err(err, "invalid non-positive or non-finite '" + p +
			     "attention.layer_norm_rms_epsilon'");
		return -EINVAL;
	}

	out.rope_theta =
		(out.arch == ArchKind::MiniMaxM2)
			? 5000000.0f
			: (out.arch == ArchKind::Lfm2
	                           ? 1000000.0f
	                           : ((out.arch == ArchKind::Cohere && out.arch_name != "cohere2")
	                                      ? 500000.0f
	                                      : 10000.0f));
	get_f32(p + "rope.freq_base", out.rope_theta);
	if (!std::isfinite(out.rope_theta) || out.rope_theta <= 0.0f) {
		set_err(err, "invalid non-positive or non-finite '" + p + "rope.freq_base'");
		return -EINVAL;
	}

	if (!get_u32(p + "attention.key_length", out.head_dim)) {
		if (!get_u32(p + "attention.value_length", out.head_dim)) {
			if (out.n_heads > 0)
				out.head_dim = out.d_model / out.n_heads;
		}
	}

	if (!get_u32(p + "rope.dimension_count", out.rotary_dim))
		out.rotary_dim = out.head_dim;

	{
		std::vector<uint32_t> secs;
		bool have = get_u32_array(p + "rope.dimension_sections", secs);
		if (!have) {
			std::vector<int32_t> isecs;
			if (get_i32_array(p + "rope.dimension_sections", isecs)) {
				secs.clear();
				have = true;
				for (int32_t sv : isecs) {
					if (sv < 0) {
						have = false;
						break;
					}
					secs.push_back(static_cast<uint32_t>(sv));
				}
			}
		}
		if (have && secs.size() >= 3u) {
			const uint64_t sum = static_cast<uint64_t>(secs[0]) + secs[1] + secs[2];
			if (sum > 0u && sum <= static_cast<uint64_t>(out.rotary_dim / 2u)) {
				out.mrope.enabled = true;
				out.mrope.section[0] = secs[0];
				out.mrope.section[1] = secs[1];
				out.mrope.section[2] = secs[2];
				bool il = false;
				if (get_bool(p + "rope.mrope_interleaved", il))
					out.mrope.interleaved = il;
				else
					out.mrope.interleaved = is_hybrid_arch;
			}
		}
		int32_t tid = 0;
		if (get_i32("tokenizer.ggml.image_token_id", tid) ||
		    get_i32(p + "image_token_id", tid))
			out.image_token_id = tid;
	}

	/*
	 * llama.cpp writes `granitehybrid` (covering Granite 4.0 Hybrid and Bamba) with
	 * LLAMA_ROPE_TYPE_NORM (interleaved pairs, Q/K pre-permuted by convert_hf_to_gguf.py),
	 * whereas `lfm2`/`lfm2moe` uses LLAMA_ROPE_TYPE_NEOX.
	 */
	out.rope_neox = (out.arch == ArchKind::Qwen2 || out.arch == ArchKind::Qwen3 ||
	                 out.arch == ArchKind::Qwen35 || out.arch == ArchKind::Qwen35Moe ||
	                 out.arch == ArchKind::Qwen4Exp || out.arch == ArchKind::Gemma ||
	                 out.arch == ArchKind::ModernBert || out.arch == ArchKind::Gemma3 ||
	                 out.arch == ArchKind::Phi3 || out.arch == ArchKind::GptOss ||
	                 out.arch == ArchKind::Gemma4 || out.arch == ArchKind::Gemma3n ||
	                 out.arch == ArchKind::MiniMaxM2 || out.arch == ArchKind::Lfm2);

	if (const TensorView *emb = find_tensor("token_embd.weight");
	    emb && emb->ndims >= 2 &&
	    emb->dims[1] <= std::numeric_limits<uint32_t>::max()) {
		out.vocab_size = static_cast<uint32_t>(emb->dims[1]);
	} else if (const GgufMetaEntry *toks = find_meta("tokenizer.ggml.tokens");
		   toks && toks->type == GgufValType::Array &&
		   toks->elem_type == GgufValType::String) {
		out.vocab_size = static_cast<uint32_t>(toks->str_arr.size());
	} else {
		get_u32(p + "vocab_size", out.vocab_size);
	}

	const bool has_output_weight = (find_tensor("output.weight") != nullptr);
	out.tied_embeddings = !has_output_weight;

	/* Classify per-layer attention kind and inspect attention weight shapes. */
	out.full_attention_interval = is_hybrid_arch ? 4u : 1u;
	get_u32(p + "full_attention_interval", out.full_attention_interval);
	if (out.full_attention_interval == 0) {
		set_err(err, "invalid zero '" + p + "full_attention_interval'");
		return -EINVAL;
	}

	std::vector<uint32_t> recurrent_layers;
	bool has_recurrent_arr = get_u32_array(p + "attention.recurrent_layers", recurrent_layers);

	std::vector<uint32_t> kvh_arr_all;
	const bool has_kvh_arr = get_u32_array(p + "attention.head_count_kv", kvh_arr_all);
	std::vector<uint32_t> ff_arr_all;
	const bool has_ff_arr = get_u32_array(p + "feed_forward_length", ff_arr_all);

	out.layer_kinds.resize(out.n_layers, LayerKind::FullAttention);
	bool has_linear = false;
	uint32_t first_linear_layer = 0;
	bool has_mamba2 = false;
	uint32_t first_mamba2_layer = 0;

	for (uint32_t l = 0; l < out.n_layers; l++) {
		std::string blk = "blk." + std::to_string(l) + ".";
		LayerKind kind = LayerKind::FullAttention;

		if (out.arch == ArchKind::NemotronH) {
			if (find_tensor(blk + "ssm_in.weight") != nullptr) {
				kind = LayerKind::Mamba2;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr ||
			           find_tensor(blk + "attn_qkv.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else if (find_tensor(blk + "ffn_gate_inp.weight") != nullptr) {
				kind = LayerKind::MoeOnly;
			} else if (find_tensor(blk + "ffn_up.weight") != nullptr ||
			           find_tensor(blk + "ffn_down.weight") != nullptr) {
				kind = LayerKind::MlpOnly;
			} else if (has_kvh_arr && l < kvh_arr_all.size() && has_ff_arr &&
			           l < ff_arr_all.size()) {
				if (kvh_arr_all[l] == 0u && ff_arr_all[l] == 0u)
					kind = LayerKind::Mamba2;
				else if (ff_arr_all[l] == 0u)
					kind = LayerKind::FullAttention;
				else
					kind = (out.n_experts > 0u) ? LayerKind::MoeOnly
					                            : LayerKind::MlpOnly;
			}
		} else if (is_mamba2_hybrid_arch) {
			if (find_tensor(blk + "ssm_in.weight") != nullptr) {
				kind = LayerKind::Mamba2;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr ||
			           find_tensor(blk + "attn_qkv.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else if (has_kvh_arr && l < kvh_arr_all.size()) {
				kind = (kvh_arr_all[l] == 0u) ? LayerKind::Mamba2
				                              : LayerKind::FullAttention;
			}
		} else if (is_shortconv_hybrid_arch) {
			if (find_tensor(blk + "shortconv.in_proj.weight") != nullptr) {
				kind = LayerKind::ShortConv;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr ||
			           find_tensor(blk + "attn_qkv.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else if (has_kvh_arr && l < kvh_arr_all.size()) {
				kind = (kvh_arr_all[l] == 0u) ? LayerKind::ShortConv
				                              : LayerKind::FullAttention;
			}
		} else if (has_recurrent_arr && l < recurrent_layers.size()) {
			kind = (recurrent_layers[l] != 0u)
				? LayerKind::LinearAttention
				: LayerKind::FullAttention;
		} else if (is_hybrid_arch) {
			if (find_tensor(blk + "ssm_conv1d.weight") != nullptr) {
				kind = LayerKind::LinearAttention;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else {
				kind = (((l + 1) % out.full_attention_interval) == 0)
					? LayerKind::FullAttention
					: LayerKind::LinearAttention;
			}
		}

		out.layer_kinds[l] = kind;
		if (kind == LayerKind::LinearAttention && !has_linear) {
			has_linear = true;
			first_linear_layer = l;
		}
		if (kind == LayerKind::Mamba2 && !has_mamba2) {
			has_mamba2 = true;
			first_mamba2_layer = l;
		}

		if (find_tensor(blk + "attn_q.bias") != nullptr ||
		    find_tensor(blk + "attn_qkv.bias") != nullptr)
			out.has_qkv_bias = true;
		if (find_tensor(blk + "attn_q_norm.weight") != nullptr)
			out.has_qk_norm = true;

		if (kind == LayerKind::FullAttention && out.arch != ArchKind::Gemma4 &&
		    out.arch != ArchKind::Gemma3n) {
			const TensorView *wq = find_tensor(blk + "attn_q.weight");
			if (wq && wq->ndims >= 2 && out.n_heads > 0 && out.head_dim > 0) {
				uint64_t expected_q = static_cast<uint64_t>(out.n_heads) * out.head_dim;
				if (wq->dims[1] == 2ull * expected_q)
					out.has_attn_output_gate = true;
			}
		}
	}

	/* Parse Qwen3.5 / Qwen3.6 / Qwen3.8 Gated DeltaNet SSM fields with tensor fallback. */
	out.ssm_gate_sigmoid = (out.arch == ArchKind::Qwen4Exp);
	if (is_hybrid_arch || has_linear) {
		std::string lin_blk = "blk." + std::to_string(first_linear_layer) + ".";
		const TensorView *conv_w = has_linear ? find_tensor(lin_blk + "ssm_conv1d.weight") : nullptr;
		const TensorView *qkv_w  = has_linear ? find_tensor(lin_blk + "attn_qkv.weight") : nullptr;
		const TensorView *gate_w = has_linear ? find_tensor(lin_blk + "attn_gate.weight") : nullptr;
		const TensorView *out_w  = has_linear ? find_tensor(lin_blk + "ssm_out.weight") : nullptr;
		const TensorView *ssm_a  = has_linear ? find_tensor(lin_blk + "ssm_a") : nullptr;

		out.ssm_conv_kernel = 4;
		if (!get_u32(p + "ssm.conv_kernel", out.ssm_conv_kernel) && conv_w) {
			if (conv_w->dims[0] > std::numeric_limits<uint32_t>::max()) {
				set_err(err, "ssm_conv1d.weight dims[0] overflows uint32_t");
				return -EOVERFLOW;
			}
			out.ssm_conv_kernel = static_cast<uint32_t>(conv_w->dims[0]);
		}

		get_u32(p + "ssm.state_size", out.ssm_key_dim);
		get_u32(p + "ssm.group_count", out.ssm_key_heads);
		get_u32(p + "ssm.time_step_rank", out.ssm_val_heads);
		get_u32(p + "ssm.inner_size", out.ssm_inner_dim);

		if (out.ssm_val_heads == 0 && ssm_a &&
		    ssm_a->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.ssm_val_heads = static_cast<uint32_t>(ssm_a->dims[0]);
		}

		if (out.ssm_inner_dim == 0) {
			if (out_w && out_w->dims[0] <= std::numeric_limits<uint32_t>::max())
				out.ssm_inner_dim = static_cast<uint32_t>(out_w->dims[0]);
			else if (gate_w && gate_w->ndims >= 2 &&
				 gate_w->dims[1] <= std::numeric_limits<uint32_t>::max())
				out.ssm_inner_dim = static_cast<uint32_t>(gate_w->dims[1]);
		}

		uint32_t qkv_from_tensor = 0;
		if (qkv_w && qkv_w->ndims >= 2 &&
		    qkv_w->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			qkv_from_tensor = static_cast<uint32_t>(qkv_w->dims[1]);
		} else if (conv_w && conv_w->ndims >= 2 &&
			   conv_w->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			qkv_from_tensor = static_cast<uint32_t>(conv_w->dims[1]);
		}

		if (out.ssm_val_heads > 0 && out.ssm_inner_dim > 0)
			out.ssm_val_dim = out.ssm_inner_dim / out.ssm_val_heads;

		if (qkv_from_tensor > out.ssm_inner_dim) {
			const uint64_t qk_total = static_cast<uint64_t>(qkv_from_tensor - out.ssm_inner_dim);
			if (out.ssm_key_dim == 0 && out.ssm_key_heads > 0) {
				const uint64_t denom = 2ull * static_cast<uint64_t>(out.ssm_key_heads);
				if ((qk_total % denom) == 0) {
					const uint64_t q = qk_total / denom;
					if (q <= std::numeric_limits<uint32_t>::max())
						out.ssm_key_dim = static_cast<uint32_t>(q);
				}
			} else if (out.ssm_key_heads == 0 && out.ssm_key_dim > 0) {
				const uint64_t denom = 2ull * static_cast<uint64_t>(out.ssm_key_dim);
				if ((qk_total % denom) == 0) {
					const uint64_t q = qk_total / denom;
					if (q <= std::numeric_limits<uint32_t>::max())
						out.ssm_key_heads = static_cast<uint32_t>(q);
				}
			} else if (out.ssm_key_heads == 0 && out.ssm_key_dim == 0 &&
				   out.ssm_val_dim > 0) {
				const uint64_t denom = 2ull * static_cast<uint64_t>(out.ssm_val_dim);
				if ((qk_total % denom) == 0) {
					const uint64_t q = qk_total / denom;
					if (q <= std::numeric_limits<uint32_t>::max()) {
						out.ssm_key_dim = out.ssm_val_dim;
						out.ssm_key_heads = static_cast<uint32_t>(q);
					}
				}
			}
		}

		uint64_t kh_kd = 0;
		uint64_t qkv_calc = 0;
		if (__builtin_mul_overflow(static_cast<uint64_t>(out.ssm_key_heads),
					   static_cast<uint64_t>(out.ssm_key_dim), &kh_kd) ||
		    __builtin_mul_overflow(2ull, kh_kd, &qkv_calc) ||
		    __builtin_add_overflow(qkv_calc, static_cast<uint64_t>(out.ssm_inner_dim), &qkv_calc) ||
		    qkv_calc > std::numeric_limits<uint32_t>::max()) {
			set_err(err, "computed ssm_qkv_dim overflows uint32_t");
			return -EOVERFLOW;
		}
		out.ssm_qkv_dim = static_cast<uint32_t>(qkv_calc);
		if (out.ssm_qkv_dim == 0 && qkv_from_tensor > 0)
			out.ssm_qkv_dim = qkv_from_tensor;

		if (qkv_from_tensor > 0 && out.ssm_qkv_dim != qkv_from_tensor) {
			set_err(err, "ssm_qkv_dim (" + std::to_string(out.ssm_qkv_dim) +
				     ") does not match linear-attention tensor dim (" +
				     std::to_string(qkv_from_tensor) + ")");
			return -EINVAL;
		}
		if (ssm_a && out.ssm_val_heads > 0 && ssm_a->nelements() != out.ssm_val_heads) {
			set_err(err, "ssm_val_heads (" + std::to_string(out.ssm_val_heads) +
			                     ") does not match ssm_a element count (" +
			                     std::to_string(ssm_a->nelements()) + ")");
			return -EINVAL;
		}
	}

	/* Parse Mamba-2 SSM geometry (Nemotron-H, Granite 4.0 Hybrid, Bamba). */
	if (has_mamba2) {
		const std::string m2_blk = "blk." + std::to_string(first_mamba2_layer) + ".";
		const TensorView *conv_w = find_tensor(m2_blk + "ssm_conv1d.weight");
		const TensorView *out_w = find_tensor(m2_blk + "ssm_out.weight");
		const TensorView *ssm_a = find_tensor(m2_blk + "ssm_a");
		const TensorView *snorm = find_tensor(m2_blk + "ssm_norm.weight");

		out.ssm_conv_kernel = 4u;
		if (!get_u32(p + "ssm.conv_kernel", out.ssm_conv_kernel) && conv_w &&
		    conv_w->dims[0] <= std::numeric_limits<uint32_t>::max())
			out.ssm_conv_kernel = static_cast<uint32_t>(conv_w->dims[0]);

		get_u32(p + "ssm.state_size", out.ssm_key_dim);
		get_u32(p + "ssm.group_count", out.ssm_key_heads);
		get_u32(p + "ssm.time_step_rank", out.ssm_val_heads);
		get_u32(p + "ssm.inner_size", out.ssm_inner_dim);
		get_f32(p + "ssm.norm_epsilon", out.ssm_norm_eps);

		if (out.ssm_val_heads == 0u && ssm_a &&
		    ssm_a->nelements() <= std::numeric_limits<uint32_t>::max())
			out.ssm_val_heads = static_cast<uint32_t>(ssm_a->nelements());
		if (out.ssm_inner_dim == 0u && out_w &&
		    out_w->dims[0] <= std::numeric_limits<uint32_t>::max())
			out.ssm_inner_dim = static_cast<uint32_t>(out_w->dims[0]);
		if (out.ssm_key_heads == 0u)
			out.ssm_key_heads = 1u;
		if (out.ssm_val_heads > 0u && out.ssm_inner_dim > 0u)
			out.ssm_val_dim = out.ssm_inner_dim / out.ssm_val_heads;

		uint64_t kh_kd = 0u;
		uint64_t conv64 = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(out.ssm_key_heads),
		                           static_cast<uint64_t>(out.ssm_key_dim), &kh_kd) ||
		    __builtin_mul_overflow(2ull, kh_kd, &conv64) ||
		    __builtin_add_overflow(conv64, static_cast<uint64_t>(out.ssm_inner_dim),
		                           &conv64) ||
		    conv64 > std::numeric_limits<uint32_t>::max()) {
			set_err(err, "computed Mamba-2 conv_dim overflows uint32_t");
			return -EOVERFLOW;
		}
		out.ssm_qkv_dim = static_cast<uint32_t>(conv64);

		if (snorm && snorm->ndims >= 2u && snorm->dims[1] > 0u &&
		    snorm->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.ssm_norm_groups = static_cast<uint32_t>(snorm->dims[1]);
		} else {
			out.ssm_norm_groups =
				(out.arch == ArchKind::NemotronH) ? out.ssm_key_heads : 1u;
		}

		if (out.ssm_val_heads == 0u || out.ssm_val_dim == 0u || out.ssm_key_dim == 0u ||
		    out.ssm_key_heads == 0u || out.ssm_conv_kernel == 0u ||
		    (out.ssm_val_heads % out.ssm_key_heads) != 0u ||
		    static_cast<uint64_t>(out.ssm_val_heads) * out.ssm_val_dim !=
		            out.ssm_inner_dim) {
			set_err(err, "invalid or incomplete Mamba-2 SSM dimensions in GGUF");
			return -EINVAL;
		}
	}

	/* Low-rank Hyper-Connections (qwen4exp mHC) */
	out.hc_mult = 1u;
	get_u32(p + "hyper_connection.count", out.hc_mult);
	if (!get_u32(p + "hyper_connection.low_rank", out.hc_low_rank)) {
		if (const TensorView *hc_down = find_tensor("blk.0.hc_attn_down.weight");
		    hc_down && hc_down->ndims >= 2 &&
		    hc_down->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.hc_low_rank = static_cast<uint32_t>(hc_down->dims[1]);
		}
	}

	/* Sparse Indexer Attention (qwen4exp QSA) */
	get_u32(p + "attention.indexer.head_count", out.indexer_n_heads);
	get_u32(p + "attention.indexer.key_length", out.indexer_head_dim);
	get_u32(p + "attention.indexer.top_k", out.indexer_top_k);
	if (get_u32_array(p + "attention.compress_ratios", out.compress_ratios)) {
		for (uint32_t ratio : out.compress_ratios) {
			if (ratio > 0u) {
				out.indexer_kpool = ratio;
				break;
			}
		}
	}

	/* Per-Layer N-Gram Hash Embeddings (qwen4exp PLE) */
	if (out.arch != ArchKind::Gemma4 && out.arch != ArchKind::Gemma3n &&
	    get_u32_array(p + "ple.layers", out.ple_layers) && !out.ple_layers.empty()) {
		get_u32(p + "ple.ngram_size", out.ple_ngram_size);
		get_u32(p + "ple.heads_per_ngram", out.ple_heads_per_ngram);
		constexpr uint32_t kMaxPleNgram = 64u;
		constexpr uint32_t kMaxPleHeadsPerNgram = 256u;
		constexpr uint32_t kMaxPleConvKernel = 64u;
		if (out.ple_ngram_size > kMaxPleNgram ||
		    out.ple_heads_per_ngram > kMaxPleHeadsPerNgram) {
			set_err(err, "excessive PLE ngram_size/heads_per_ngram");
			return -EINVAL;
		}
		if (out.ple_ngram_size > 1u && out.ple_heads_per_ngram > 0u) {
			uint32_t n_heads_tmp = 0u;
			if (__builtin_mul_overflow(out.ple_ngram_size - 1u,
						   out.ple_heads_per_ngram, &n_heads_tmp)) {
				set_err(err, "PLE head count overflow");
				return -EINVAL;
			}
			out.ple_n_heads = n_heads_tmp;
		}
		get_u32(p + "embedding_length_per_layer_input", out.ple_head_dim);
		get_u32(p + "ple.conv_kernel", out.ple_conv_kernel);
		if (out.ple_conv_kernel > kMaxPleConvKernel) {
			set_err(err, "excessive PLE conv_kernel (" +
				     std::to_string(out.ple_conv_kernel) + ")");
			return -EINVAL;
		}
		get_i32(p + "ple.eos_token_id", out.ple_eos_token_id);
		if (!get_i32(p + "ple.image_token_id", out.ple_image_token_id)) {
			out.ple_image_token_id = out.ple_eos_token_id;
		}
		get_u64_array(p + "ple.layer_multipliers", out.ple_layer_multipliers);
		get_u32_array(p + "ple.head_offsets", out.ple_head_offsets);
		get_u32_array(p + "ple.head_vocab_sizes", out.ple_head_vocab_sizes);
	}

	if (out.is_inkling2()) {
		const int irc = parse_inkling2_params(*this, p, out, err);
		if (irc != 0)
			return irc;
	}

	if (out.is_deepseek_mla()) {
		const int mrc = parse_deepseek_mla_params(*this, p, first_moe_layer, out, err);
		if (mrc != 0)
			return mrc;
	}

	/* Configure bidirectional encoder / embedding / reranker GGUF metadata */
	if (out.arch == ArchKind::Bert || out.arch == ArchKind::ModernBert ||
	    out.arch == ArchKind::Gemma3) {
		EncoderParams &enc = out.encoder;
		bool causal = false;
		if (get_bool(p + "attention.causal", causal) && causal) {
			set_err(err, "causal mode is not supported for encoder architecture '" +
			                     out.arch_name + "'");
			return -ENOTSUP;
		}
		enc.bidirectional = true;
		enc.task = ModelTask::Embedding;
		enc.normalize_embeddings = true;
		if (out.arch == ArchKind::Bert) {
			/* llama.cpp exports XLM-RoBERTa under general.architecture="bert" with a pre-sliced
			 * position_embd table (offset 0) and a SentencePiece/T5 tokenizer with <s> CLS token. */
			std::string tok_model;
			get_string("tokenizer.ggml.model", tok_model);
			bool has_s_cls = false;
			if (const GgufMetaEntry *toks = find_meta("tokenizer.ggml.tokens");
			    toks && toks->type == GgufValType::Array &&
			    toks->elem_type == GgufValType::String) {
				uint32_t cid = 0u;
				if (get_u32("tokenizer.ggml.bos_token_id", cid) &&
				    cid < toks->str_arr.size() && toks->str_arr[cid] == "<s>")
					has_s_cls = true;
				if (get_u32("tokenizer.ggml.cls_token_id", cid) &&
				    cid < toks->str_arr.size() && toks->str_arr[cid] == "<s>")
					has_s_cls = true;
			}
			const bool is_roberta =
				(tok_model != "bert" && !tok_model.empty()) || has_s_cls;
			enc.use_layer_norm = true;
			enc.norm_has_bias = true;
			enc.post_norm = true;
			enc.ffn_act = FfnActivation::GeluExact;
			enc.use_rope = false;
			enc.has_pos_embd = (find_tensor("position_embd.weight") != nullptr);
			enc.has_token_type_embd =
				(find_tensor("token_type_embd.weight") != nullptr ||
			         find_tensor("token_types.weight") != nullptr);
			enc.has_embd_norm = (find_tensor("token_embd_norm.weight") != nullptr);
			enc.is_roberta_framing = is_roberta;
			enc.pos_embd_offset =
				0u; /* llama.cpp pre-slices padding rows out of position_embd */
			enc.default_pool = EmbedPoolMode::Cls;
			out.rotary_dim = 0u;
			if (const TensorView *pe = find_tensor("position_embd.weight");
			    pe && pe->ndims >= 2u)
				enc.max_pos_embeddings = static_cast<uint32_t>(pe->dims[1]);
			const TensorView *tt = find_tensor("token_type_embd.weight");
			if (!tt)
				tt = find_tensor("token_types.weight");
			if (tt && tt->ndims >= 2u)
				enc.type_vocab_size = static_cast<uint32_t>(tt->dims[1]);
		} else if (out.arch == ArchKind::ModernBert) {
			enc.use_layer_norm = true;
			enc.norm_has_bias = false;
			enc.post_norm = false;
			enc.skip_layer0_attn_norm =
				(find_tensor("blk.0.attn_norm.weight") == nullptr);
			enc.ffn_act = FfnActivation::GeGluExact;
			enc.use_rope = true;
			enc.has_embd_norm = (find_tensor("token_embd_norm.weight") != nullptr);
			enc.swa_inclusive_half = true;
			enc.default_pool = EmbedPoolMode::Mean;
			if (!get_f32(p + "rope.freq_base_swa", out.rope_theta_local))
				get_f32(p + "rope.freq_base_local", out.rope_theta_local);
			if (out.rope_theta_local <= 0.0f)
				out.rope_theta_local = 10000.0f;
		} else if (out.arch == ArchKind::Gemma3) {
			enc.use_layer_norm = false;
			enc.norm_has_bias = false;
			enc.post_norm = false;
			enc.has_post_sublayer_norm = true;
			enc.ffn_act = FfnActivation::GeGluTanh;
			enc.use_rope = true;
			enc.swa_inclusive_half = true; /* symmetric |q - k| <= sliding_window / 2 */
			enc.embed_scale = std::sqrt(static_cast<float>(out.d_model));
			enc.default_pool = EmbedPoolMode::Mean;
			if (!get_f32(p + "rope.freq_base_swa", out.rope_theta_local))
				get_f32(p + "rope.freq_base_local", out.rope_theta_local);
			if (out.rope_theta_local <= 0.0f)
				out.rope_theta_local = 10000.0f;
		}
		uint32_t pool_t = 0u;
		if (get_u32(p + "pooling_type", pool_t)) {
			if (pool_t == 1u)
				enc.default_pool = EmbedPoolMode::Mean;
			else if (pool_t == 2u)
				enc.default_pool = EmbedPoolMode::Cls;
			else if (pool_t == 3u)
				enc.default_pool = EmbedPoolMode::LastToken;
		}
		/* Discover llama.cpp GGUF SentenceTransformers Dense layers (dense_2 / dense_3). */
		enc.st_dense_layers.clear();
		for (uint32_t d_idx : {2u, 3u}) {
			const std::string p_d = "dense_" + std::to_string(d_idx) + ".";
			const TensorView *dw = find_tensor(p_d + "weight");
			if (dw && dw->ndims >= 2u &&
			    dw->dims[0] <= std::numeric_limits<uint32_t>::max() &&
			    dw->dims[1] <= std::numeric_limits<uint32_t>::max()) {
				StDenseLayerSpec spec{};
				spec.in_features = static_cast<uint32_t>(dw->dims[0]);
				spec.out_features = static_cast<uint32_t>(dw->dims[1]);
				spec.has_bias = (find_tensor(p_d + "bias") != nullptr);
				spec.activation = StDenseActivation::Identity;
				enc.st_dense_layers.push_back(spec);
			}
		}
		const TensorView *cls_out_explicit = find_tensor("cls.output.weight");
		const TensorView *cls_base = find_tensor("cls.weight");
		const TensorView *cls_out = cls_out_explicit ? cls_out_explicit : cls_base;
		/* llama.cpp GGUF cross-encoders store the dense/pooler layer in cls.weight and out_proj in cls.output.weight. */
		const bool has_cls_pooler = (find_tensor("cls.pooler.weight") != nullptr) ||
		                            (cls_out_explicit != nullptr && cls_base != nullptr);
		const uint32_t cls_labels =
			(cls_out && cls_out->ndims >= 2u &&
		         cls_out->dims[1] <= std::numeric_limits<uint32_t>::max())
				? static_cast<uint32_t>(cls_out->dims[1])
				: 0u;
		encoder_reconcile_post_load(out, has_output_weight, has_cls_pooler,
		                            find_tensor("cls.norm.weight") != nullptr,
		                            cls_out != nullptr, cls_labels,
		                            find_tensor("position_embd.weight") != nullptr,
		                            enc.has_token_type_embd, enc.has_embd_norm);
		if (!has_output_weight)
			out.tied_embeddings = false;
	} else {
		uint32_t pool_t = 0u;
		if (get_u32(p + "pooling_type", pool_t) && pool_t > 0u) {
			if (pool_t == 4u) {
				/* llama.cpp LLAMA_POOLING_TYPE_RANK on causal models (e.g. Qwen3-Reranker). */
				if (!has_output_weight &&
				    find_tensor("cls.output.weight") != nullptr) {
					set_err(err, "causal GGUF RANK head (cls.output.weight "
					             "without lm_head) is not supported");
					return -ENOTSUP;
				}
				out.encoder.task = ModelTask::CausalRerank;
			} else {
				out.encoder.task = ModelTask::Embedding;
				if (pool_t == 1u)
					out.encoder.default_pool = EmbedPoolMode::Mean;
				else if (pool_t == 2u)
					out.encoder.default_pool = EmbedPoolMode::Cls;
				else if (pool_t == 3u) {
					out.encoder.default_pool = EmbedPoolMode::LastToken;
					if (out.arch == ArchKind::Qwen3)
						out.encoder.append_eos_for_embed = true;
				}
				if (!has_output_weight)
					out.tied_embeddings = false;
			}
		}
	}

	/* Validate core dimensions (Inkling 2 has no RoPE, and NoPE MLA no rotary branch: rotary_dim == 0). */
	if (out.vocab_size == 0 || out.d_model == 0 || (!out.is_moe() && out.d_ff == 0) ||
	    out.n_heads == 0 || out.n_kv_heads == 0 || out.head_dim == 0 ||
	    (out.rotary_dim == 0 && !out.is_inkling2() && !out.is_deepseek_mla() &&
	     out.encoder.use_rope) ||
	    out.max_seq_len == 0) {
		set_err(err, "one or more required model dimensions are zero");
		return -EINVAL;
	}
	if ((out.n_heads % out.n_kv_heads) != 0) {
		set_err(err, "n_heads (" + std::to_string(out.n_heads) +
			     ") is not divisible by n_kv_heads (" +
			     std::to_string(out.n_kv_heads) + ")");
		return -EINVAL;
	}
	if (out.rotary_dim > out.head_dim || (out.rotary_dim % 2) != 0) {
		set_err(err, "invalid rotary_dim (" + std::to_string(out.rotary_dim) +
			     ") for head_dim (" + std::to_string(out.head_dim) + ")");
		return -EINVAL;
	}

	if (out.is_moe() || out.arch == ArchKind::Qwen35Moe || out.arch == ArchKind::Qwen4Exp) {
		if (out.n_experts == 0 || out.n_experts_used == 0 ||
		    out.n_experts_used > out.n_experts || out.d_ff_expert == 0) {
			set_err(err, "incomplete or inconsistent MoE dimensions");
			return -EINVAL;
		}
	}

	constexpr uint32_t kMaxHcMult = 64u;
	uint32_t res_dim_check = 0u;
	if (out.hc_mult == 0 || out.hc_mult > kMaxHcMult ||
	    (out.arch == ArchKind::Qwen4Exp && out.hc_mult <= 1u) ||
	    __builtin_mul_overflow(out.d_model, out.hc_mult, &res_dim_check)) {
		set_err(err, "invalid hyper_connection.count (" +
			     std::to_string(out.hc_mult) + ") for architecture '" +
			     out.arch_name + "'");
		return -EINVAL;
	}

	if (!out.ple_layers.empty() && (out.ple_n_heads == 0 || out.ple_head_dim == 0)) {
		set_err(err, "incomplete PLE configuration (ple.ngram_size / ple.heads_per_ngram / embedding_length_per_layer_input)");
		return -EINVAL;
	}

	/* Generalized per-layer Sliding Window Attention (non-Inkling2, non-MLA) */
	if (!out.is_inkling2() && !out.uses_mla()) {
		std::vector<uint32_t> swa_arr;
		if (get_u32_array(p + "attention.sliding_window", swa_arr)) {
			if (swa_arr.size() != out.n_layers) {
				set_err(err, "'" + p +
				                     "attention.sliding_window' array length must "
				                     "match block_count");
				return -EINVAL;
			}
			out.layer_sliding_windows = std::move(swa_arr);
			uint32_t max_w = 0u;
			for (uint32_t w : out.layer_sliding_windows)
				max_w = std::max(max_w, w);
			out.sliding_window = max_w;
		} else {
			get_u32(p + "attention.sliding_window", out.sliding_window);
		}

		if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
			std::vector<uint32_t> pat;
			uint32_t period = 0u;
			if (get_u32_array(p + "attention.sliding_window_pattern", pat)) {
				if (pat.size() != out.n_layers) {
					set_err(err, "'" + p +
					                     "attention.sliding_window_pattern' "
					                     "array length must match block_count");
					return -EINVAL;
				}
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_sliding_windows[l] =
						(pat[l] != 0u) ? out.sliding_window : 0u;
			} else if ((get_u32(p + "attention.sliding_window_pattern", period) ||
			            get_u32(p + "attention.global_attn_every_n_layers", period)) &&
			           period > 0u) {
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					const bool is_full = out.is_modernbert()
					                             ? ((l % period) == 0u)
					                             : (((l + 1u) % period) == 0u);
					out.layer_sliding_windows[l] =
						is_full ? 0u : out.sliding_window;
				}
			} else if (out.is_gemma3()) {
				/* llama.cpp gemma-embedding uses implicit 6-layer SWA pattern (5 local + 1 global). */
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					const bool is_full = (((l + 1u) % 6u) == 0u);
					out.layer_sliding_windows[l] =
						is_full ? 0u : out.sliding_window;
				}
			} else if (out.is_modernbert()) {
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					const bool is_full = ((l % 3u) == 0u);
					out.layer_sliding_windows[l] =
						is_full ? 0u : out.sliding_window;
				}
			} else if (out.arch == ArchKind::Gemma4) {
				/* Gemma 4 default: 5:1 SWA:full with the last layer forced full. */
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					const bool is_full =
						(((l + 1u) % 6u) == 0u) || (l + 1u == out.n_layers);
					out.layer_sliding_windows[l] =
						is_full ? 0u : out.sliding_window;
				}
			} else if (out.arch == ArchKind::Gemma3n) {
				/* Gemma 3n default: 4:1 SWA:full ((l + 1) % 5 == 0 -> full). */
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					const bool is_full = (((l + 1u) % 5u) == 0u);
					out.layer_sliding_windows[l] =
						is_full ? 0u : out.sliding_window;
				}
			}
		}

		if (out.arch == ArchKind::Phi3 && out.layer_sliding_windows.empty() &&
		    out.max_seq_len > 0u && out.sliding_window >= out.max_seq_len) {
			/* Phi-3.5 / Phi-4-mini ship sentinel sliding_window >= max_seq_len for full attention. */
			out.sliding_window = 0u;
		}
		if (out.arch == ArchKind::GptOss) {
			out.has_attn_sinks = true;
			out.moe_softmax_after_topk = true;
			out.moe_router_bias_pre_gate = true;
			out.moe_gate_up_interleaved =
				(find_tensor(moe_blk + "ffn_gate_up_exps.weight") != nullptr);

			out.ffn_act = FfnActivation::GptOssSwiGlu;
			out.swiglu_limit = 7.0f;
			out.swiglu_alpha = 1.702f;
			out.swiglu_up_bias = 1.0f;
			if (get_f32(p + "swiglu_limit", out.swiglu_limit) ||
			    get_f32(p + "expert_swiglu_limit", out.swiglu_limit)) {
				if (!std::isfinite(out.swiglu_limit) || out.swiglu_limit < 0.0f) {
					set_err(err, "invalid negative or non-finite '" + p +
					                     "swiglu_limit'");
					return -EINVAL;
				}
			}
			if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
				out.layer_sliding_windows.assign(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_sliding_windows[l] =
						((l & 1u) == 0u) ? out.sliding_window : 0u;
			}
		}
		if (out.arch == ArchKind::Llama4) {
			out.swa_is_chunked = true;
			out.moe_router_sigmoid = true;
			out.moe_scale_input = true;
			out.norm_topk_prob = false;
			out.expert_weights_norm = false;
			get_bool(p + "expert_weights_norm", out.expert_weights_norm);
			out.norm_topk_prob = out.expert_weights_norm;

			/* iRoPE: explicit attention.rope_pattern / rope.no_rope_layers, or no_rope_layer_step (default 4). */
			std::vector<uint32_t> nr_arr;
			const bool has_rope_pat =
				get_u32_array(p + "attention.rope_pattern", nr_arr) ||
				get_u32_array(p + "rope.no_rope_layers", nr_arr);
			if (has_rope_pat) {
				if (nr_arr.size() != out.n_layers) {
					set_err(err, "Llama 4 RoPE layer mask length does not "
					             "match block_count in GGUF");
					return -EINVAL;
				}
				out.layer_use_rope.resize(out.n_layers, 1u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_use_rope[l] = (nr_arr[l] != 0u) ? 1u : 0u;
			} else {
				uint32_t nr_step = 4u;
				get_u32(p + "no_rope_layer_step", nr_step);
				if (nr_step > 0u) {
					out.layer_use_rope.resize(out.n_layers, 1u);
					for (uint32_t l = 0u; l < out.n_layers; l++)
						out.layer_use_rope[l] =
							(((l + 1u) % nr_step) == 0u) ? 0u : 1u;
				}
			}

			/* Chunked local attention applies to RoPE layers; NoPE layers stay full causal. */
			const bool has_sw_meta =
				(find_meta(p + "attention.sliding_window") != nullptr);
			uint32_t chunk_sz = out.sliding_window;
			if (!get_u32(p + "attention.chunk_size", chunk_sz) && !has_sw_meta &&
			    chunk_sz == 0u)
				chunk_sz = 8192u;
			out.sliding_window = chunk_sz;
			out.layer_sliding_windows.assign(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_sliding_windows[l] =
					out.layer_uses_rope(l) ? chunk_sz : 0u;

			/* Upstream GGUF omits use_qk_norm; Maverick 17B-128E disables QK-norm, Scout enables it. */
			bool use_qkn = (out.n_experts != 128u);
			if (!get_bool(p + "use_qk_norm", use_qkn))
				get_bool(p + "attention.use_qk_norm", use_qkn);
			out.qk_norm_weightless = use_qkn;

			bool use_temp = true;
			get_bool(p + "attention.use_temperature_tuning", use_temp);
			float fl_scale = 8192.0f;
			float a_scale = 0.1f;
			get_f32(p + "attention.floor_scale", fl_scale);
			get_f32(p + "attention.temperature_scale", a_scale);
			if (!std::isfinite(fl_scale) || fl_scale <= 0.0f ||
			    !std::isfinite(a_scale) || a_scale < 0.0f) {
				set_err(err, "invalid Llama 4 attention temperature tuning "
				             "parameters in GGUF");
				return -EINVAL;
			}
			if (use_temp && a_scale > 0.0f) {
				out.attn_temp_scale = a_scale;
				out.attn_temp_floor_scale = fl_scale;
				out.attn_temp_pos_offset = 1.0f;
				out.attn_temp_nope_only = true;
			}

			if (out.n_experts > 0u) {
				bool any_router_tensor = false;
				out.layer_is_moe.assign(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (find_tensor("blk." + std::to_string(l) +
					                ".ffn_gate_inp.weight") != nullptr) {
						out.layer_is_moe[l] = 1u;
						any_router_tensor = true;
					}
				}
				if (!any_router_tensor) {
					uint32_t step = 1u;
					if (get_u32(p + "interleave_moe_layer_step", step)) {
						if (step == 0u) {
							set_err(err,
							        "invalid llama4."
							        "interleave_moe_layer_step == 0");
							return -EINVAL;
						}
						for (uint32_t l = 0u; l < out.n_layers; l++) {
							if (((l + 1u) % step) == 0u)
								out.layer_is_moe[l] = 1u;
						}
					} else {
						for (uint32_t l = first_moe_layer; l < out.n_layers;
						     l++)
							out.layer_is_moe[l] = 1u;
					}
				}
			}
		}

		/* Generalized RoPE scaling (Linear / Llama 3 / YaRN / LongRoPE) */

		std::string rs_type;
		const bool has_rs_type = get_string(p + "rope.scaling.type", rs_type) &&
		                         !rs_type.empty() && rs_type != "none";
		const TensorView *tv_rf_short = find_tensor("rope_factors_short.weight");
		const TensorView *tv_rf_long = find_tensor("rope_factors_long.weight");
		const bool has_rope_factor_tensors =
			(tv_rf_short != nullptr || tv_rf_long != nullptr);
		if (has_rs_type || has_rope_factor_tensors) {
			if (has_rs_type) {
				if (rs_type == "linear") {
					out.rope_scaling.type = RopeScalingType::Linear;
				} else if (rs_type == "yarn") {
					out.rope_scaling.type = RopeScalingType::Yarn;
				} else if (rs_type == "llama3") {
					out.rope_scaling.type = RopeScalingType::Llama3;
				} else if (rs_type == "longrope" || rs_type == "su") {
					out.rope_scaling.type = RopeScalingType::LongRope;
				} else if (rs_type == "proportional") {
					out.rope_scaling.type = RopeScalingType::Proportional;
				} else {
					set_err(err, "unsupported '" + p + "rope.scaling.type' '" +
					                     rs_type + "'");
					return -ENOTSUP;
				}
			} else {
				out.rope_scaling.type = RopeScalingType::LongRope;
			}
			get_f32(p + "rope.scaling.factor", out.rope_scaling.factor);
			get_u32(p + "rope.scaling.original_context_length",
			        out.rope_scaling.orig_ctx);
			get_f32(p + "rope.scaling.yarn_beta_fast", out.rope_scaling.beta_fast);
			get_f32(p + "rope.scaling.yarn_beta_slow", out.rope_scaling.beta_slow);
			float yarn_log_mul = 0.0f;
			if (get_f32(p + "rope.scaling.yarn_log_multiplier", yarn_log_mul) &&
			    yarn_log_mul > 0.0f)
				out.rope_scaling.mscale_all_dim = yarn_log_mul;
			if (!get_f32(p + "rope.scaling.attn_factor",
			             out.rope_scaling.attention_factor)) {
				get_f32(p + "rope.scaling.attention_factor",
				        out.rope_scaling.attention_factor);
			}
			get_f32(p + "rope.scaling.low_freq_factor",
			        out.rope_scaling.low_freq_factor);
			get_f32(p + "rope.scaling.high_freq_factor",
			        out.rope_scaling.high_freq_factor);

			if (out.rope_scaling.type == RopeScalingType::LongRope) {
				out.rope_scaling.longrope_max_pos = out.max_seq_len;
				if (out.rope_scaling.orig_ctx == 0u)
					out.rope_scaling.orig_ctx = out.max_seq_len;
				auto load_rf_vec = [&](const TensorView *tv,
				                       std::vector<float> &dst) -> int {
					if (!tv)
						return 0;
					if (tv->ndims == 0u || tv->nelements() == 0u ||
					    tv->nelements() > 65536u) {
						set_err(err, "invalid rope_factors tensor shape: " +
						                     tv->name);
						return -EINVAL;
					}
					std::vector<uint8_t> scratch;
					const uint8_t *ptr = nullptr;
					size_t nbytes = 0u;
					int mrc = materialize_tensor(*tv, scratch, &ptr, &nbytes,
					                             err);
					if (mrc != 0)
						return mrc;
					const size_t n = static_cast<size_t>(tv->nelements());
					dst.resize(n);
					if (tv->type == GgmlType::F32 &&
					    nbytes >= n * sizeof(float)) {
						std::memcpy(dst.data(), ptr, n * sizeof(float));
					} else if (tv->type == GgmlType::F16 &&
					           nbytes >= n * sizeof(uint16_t)) {
						for (size_t i = 0u; i < n; i++)
							dst[i] = f16_to_f32(
								read_u16_le(ptr + i * 2u));
					} else if (tv->type == GgmlType::BF16 &&
					           nbytes >= n * sizeof(uint16_t)) {
						for (size_t i = 0u; i < n; i++)
							dst[i] = bf16_to_f32(
								read_u16_le(ptr + i * 2u));
					} else {
						set_err(err,
						        "unsupported rope_factors tensor dtype: " +
						                tv->name);
						return -EINVAL;
					}
					return 0;
				};
				if (int lrc = load_rf_vec(tv_rf_short,
				                          out.rope_scaling.short_factors);
				    lrc != 0)
					return lrc;
				if (int lrc =
				            load_rf_vec(tv_rf_long, out.rope_scaling.long_factors);
				    lrc != 0)
					return lrc;
			}

			const uint32_t rdim = (out.rotary_dim > 0u) ? out.rotary_dim : out.head_dim;
			std::vector<float> tmp_inv;
			float tmp_ms = 1.0f;
			if (rdim >= 2u &&
			    compute_rope_inv_freq(rdim, out.rope_theta, out.rope_scaling, tmp_inv,
			                          tmp_ms) != 0) {
				set_err(err, "invalid '" + p + "rope.scaling.*' parameters");
				return -EINVAL;
			}
		}
		if (out.arch != ArchKind::Llama4) {
			float temp_scale = 0.0f;
			if (get_f32(p + "attention.temperature_scale", temp_scale)) {
				if (!std::isfinite(temp_scale) || temp_scale < 0.0f) {
					set_err(err,
					        "invalid '" + p + "attention.temperature_scale'");
					return -EINVAL;
				}
				if (temp_scale > 0.0f) {
					float fl_scale = 8192.0f;
					if (!get_f32(p + "attention.floor_scale", fl_scale) &&
					    !get_f32(p + "attention.temperature_length",
					             fl_scale)) {
						uint32_t orig_ctx = 0u;
						if (get_u32(p + "rope.scaling.original_context_"
						                "length",
						            orig_ctx) &&
						    orig_ctx > 0u)
							fl_scale = static_cast<float>(orig_ctx);
					}
					if (!std::isfinite(fl_scale) || fl_scale <= 0.0f) {
						set_err(err, "invalid attention temperature "
						             "floor_scale in GGUF");
						return -EINVAL;
					}
					out.attn_temp_scale = temp_scale;
					out.attn_temp_floor_scale = fl_scale;
					out.attn_temp_pos_offset = 0.0f;
					out.attn_temp_nope_only = false;
				}
			}
		}

		if (out.arch == ArchKind::Gemma) {
			out.embed_scale = std::sqrt(static_cast<float>(out.d_model));
			out.ffn_act = FfnActivation::GeGluTanh;
			const bool has_gemma_post_norms =
				(find_tensor("blk.0.attn_post_norm.weight") != nullptr ||
			         find_tensor("blk.0.post_attention_norm.weight") != nullptr) &&
				(find_tensor("blk.0.ffn_post_norm.weight") != nullptr ||
			         find_tensor("blk.0.post_ffw_norm.weight") != nullptr);
			out.has_post_norms = (out.arch_name != "gemma") || has_gemma_post_norms;

			if (get_f32(p + "attn_logit_softcapping", out.attn_logit_softcap)) {
				if (!std::isfinite(out.attn_logit_softcap) ||
				    out.attn_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite '" + p +
					                     "attn_logit_softcapping'");
					return -EINVAL;
				}
			}
			if (get_f32(p + "final_logit_softcapping", out.final_logit_softcap)) {
				if (!std::isfinite(out.final_logit_softcap) ||
				    out.final_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite '" + p +
					                     "final_logit_softcapping'");
					return -EINVAL;
				}
			}
			if (get_f32(p + "rope.freq_base_swa", out.rope_theta_local)) {
				if (!std::isfinite(out.rope_theta_local) ||
				    out.rope_theta_local < 0.0f) {
					set_err(err, "invalid negative or non-finite '" + p +
					                     "rope.freq_base_swa'");
					return -EINVAL;
				}
			}

			if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
				if (out.arch_name == "gemma2") {
					out.layer_sliding_windows.resize(out.n_layers, 0u);
					for (uint32_t l = 0u; l < out.n_layers; l++)
						out.layer_sliding_windows[l] =
							((l & 1u) == 0u) ? out.sliding_window : 0u;
				} else if (out.arch_name == "gemma3") {
					out.layer_sliding_windows.resize(out.n_layers, 0u);
					for (uint32_t l = 0u; l < out.n_layers; l++)
						out.layer_sliding_windows[l] =
							(((l + 1u) % 6u) == 0u)
								? 0u
								: out.sliding_window;
				}
			}
			if (out.arch_name == "gemma3" && out.has_any_swa() &&
			    out.rope_theta_local == 0.0f)
				out.rope_theta_local = 10000.0f;

			float explicit_scale = 0.0f;
			float qpas = 0.0f;
			if (get_f32(p + "attention.scale", explicit_scale)) {
				if (!std::isfinite(explicit_scale) || explicit_scale <= 0.0f) {
					set_err(err, "invalid non-positive or non-finite '" + p +
					                     "attention.scale'");
					return -EINVAL;
				}
				out.attn_scale_override = explicit_scale;
			} else if (get_f32(p + "attention.query_pre_attn_scalar", qpas)) {
				if (!std::isfinite(qpas) || qpas <= 0.0f) {
					set_err(err, "invalid non-positive or non-finite '" + p +
					                     "attention.query_pre_attn_scalar'");
					return -EINVAL;
				}
				out.attn_scale_override = 1.0f / std::sqrt(qpas);
			} else if (out.arch_name == "gemma2" && out.d_model == 4608u &&
			           out.n_heads == 32u && out.head_dim == 128u) {
				out.attn_scale_override = 1.0f / std::sqrt(144.0f);
			} else if (out.arch_name == "gemma3" && out.d_model == 5376u &&
			           out.n_heads == 32u && out.head_dim == 128u) {
				out.attn_scale_override = 1.0f / std::sqrt(168.0f);
			}
		}

		if (out.arch == ArchKind::MiniMaxM2) {
			out.qk_norm_full_dim = true;
			out.has_qk_norm = true;
			out.moe_router_sigmoid = true;
			out.has_router_bias = true;
			out.n_group = 1u;
			out.topk_group = 1u;
			uint32_t gating_func = 2u;
			if (get_u32(p + "expert_gating_func", gating_func)) {
				if (gating_func == 1u) {
					if (find_tensor(moe_blk + "exp_probs_b.bias") != nullptr) {
						set_err(err,
						        "softmax expert_gating_func cannot "
						        "carry an exp_probs_b correction bias");
						return -EINVAL;
					}
					out.moe_router_sigmoid = false;
					out.has_router_bias = false;
				} else if (gating_func == 2u) {
					out.moe_router_sigmoid = true;
				} else {
					set_err(err, "unsupported '" + p + "expert_gating_func' (" +
					                     std::to_string(gating_func) + ")");
					return -ENOTSUP;
				}
			}
			if (!std::isfinite(out.expert_weights_scale) ||
			    out.expert_weights_scale <= 0.0f) {
				set_err(err, "invalid non-positive or non-finite '" + p +
				                     "expert_weights_scale'");
				return -EINVAL;
			}
			out.norm_topk_prob = out.expert_weights_norm;
			out.routed_scaling_factor = out.expert_weights_scale;
		}

		if (out.arch == ArchKind::Cohere) {
			out.use_layer_norm = true;
			out.parallel_attn_ffn = true;
			out.tied_embeddings = (find_tensor("output.weight") == nullptr);
			if (get_f32(p + "logit_scale", out.logit_scale)) {
				if (!std::isfinite(out.logit_scale) || out.logit_scale <= 0.0f) {
					set_err(err, "invalid non-positive or non-finite '" + p +
					                     "logit_scale'");
					return -EINVAL;
				}
			}
			if (find_tensor("blk.0.attn_q_norm.weight") != nullptr) {
				out.has_qk_norm = true;
				out.qk_norm_per_head_layernorm = true;
			}
			if (out.arch_name == "cohere2") {
				if (out.sliding_window == 0u &&
				    find_meta(p + "attention.sliding_window") == nullptr)
					out.sliding_window = 4096u;
				if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
					std::vector<uint32_t> pat;
					uint32_t period = 4u;
					if (get_u32_array(p + "attention.sliding_window_pattern",
					                  pat)) {
						if (pat.size() != out.n_layers) {
							set_err(err,
							        "'" + p +
							                "attention.sliding_window_"
							                "pattern' array length "
							                "must match block_count");
							return -EINVAL;
						}
						out.layer_sliding_windows.resize(out.n_layers, 0u);
						for (uint32_t l = 0u; l < out.n_layers; l++)
							out.layer_sliding_windows[l] =
								(pat[l] != 0u) ? out.sliding_window
									       : 0u;
					} else {
						if (get_u32(p + "attention.sliding_window_pattern",
						            period) &&
						    period == 0u) {
							set_err(err,
							        "invalid zero '" + p +
							                "attention.sliding_window_"
							                "pattern'");
							return -EINVAL;
						}
						out.layer_sliding_windows.resize(out.n_layers, 0u);
						for (uint32_t l = 0u; l < out.n_layers; l++) {
							const bool is_full =
								(((l + 1u) % period) == 0u);
							out.layer_sliding_windows[l] =
								is_full ? 0u : out.sliding_window;
						}
					}
				}
				out.layer_use_rope.resize(out.n_layers, 1u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_use_rope[l] = out.is_swa_layer(l) ? 1u : 0u;
			}
		}

		if (out.arch == ArchKind::NemotronH) {
			out.single_sublayer_blocks = true;
			out.ffn_act = FfnActivation::ReLU2;
			out.moe_ffn_act = FfnActivation::ReLU2;
			out.layer_use_rope.assign(out.n_layers, 0u);
			get_u32(p + "moe_latent_size", out.moe_latent_size);

			if (has_ff_arr && ff_arr_all.size() >= out.n_layers) {
				uint32_t max_ff = 0u;
				bool varies = false;
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (ff_arr_all[l] > 0u) {
						if (max_ff == 0u)
							max_ff = ff_arr_all[l];
						else if (ff_arr_all[l] != max_ff)
							varies = true;
						if (ff_arr_all[l] > max_ff)
							max_ff = ff_arr_all[l];
					}
				}
				if (max_ff > 0u)
					out.d_ff = max_ff;
				if (varies) {
					out.layer_d_ff.assign(ff_arr_all.begin(),
					                      ff_arr_all.begin() + out.n_layers);
				}
			}

			if (out.n_experts > 0u) {
				out.layer_is_moe.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_is_moe[l] =
						(out.layer_kinds[l] == LayerKind::MoeOnly) ? 1u
											   : 0u;
				out.moe_router_sigmoid = true;
				out.has_router_bias =
					(find_tensor(moe_blk + "exp_probs_b.bias") != nullptr);
				out.n_group = 1u;
				out.topk_group = 1u;
				get_u32(p + "expert_group_count", out.n_group);
				get_u32(p + "expert_group_used_count", out.topk_group);
				if (out.n_group == 0u)
					out.n_group = 1u;
				if (out.topk_group == 0u)
					out.topk_group = out.n_group;
				out.norm_topk_prob = out.expert_weights_norm;
				out.routed_scaling_factor = out.expert_weights_scale;
			}
		}

		if (out.arch == ArchKind::Lfm2) {
			out.shortconv_l_cache = 3u;
			get_u32(p + "shortconv.l_cache", out.shortconv_l_cache);
			if (out.shortconv_l_cache == 0u) {
				set_err(err, "invalid zero '" + p + "shortconv.l_cache'");
				return -EINVAL;
			}
			if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_sliding_windows[l] =
						(out.layer_kinds[l] == LayerKind::FullAttention)
							? out.sliding_window
							: 0u;
			}
			if (out.n_experts > 0u) {
				out.first_k_dense_replace = first_moe_layer;
				out.layer_is_moe.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_is_moe[l] = (l >= first_moe_layer) ? 1u : 0u;
				out.moe_router_sigmoid = true;
				out.has_router_bias =
					(find_tensor(moe_blk + "exp_probs_b.bias") != nullptr);
				out.n_group = 1u;
				out.topk_group = 1u;
				out.norm_topk_prob = out.expert_weights_norm;
				out.routed_scaling_factor = out.expert_weights_scale;
			}
		}

		if (out.arch == ArchKind::GraniteHybrid) {
			bool rope_finetuned = true;
			get_bool(p + "rope.scaling.finetuned", rope_finetuned);
			if (!rope_finetuned)
				out.layer_use_rope.assign(out.n_layers, 0u);

			if (get_f32(p + "embedding_scale", out.embed_scale) &&
			    (!std::isfinite(out.embed_scale) || out.embed_scale <= 0.0f)) {
				set_err(err, "invalid '" + p + "embedding_scale'");
				return -EINVAL;
			}
			if (get_f32(p + "residual_scale", out.residual_scale) &&
			    !std::isfinite(out.residual_scale)) {
				set_err(err, "invalid '" + p + "residual_scale'");
				return -EINVAL;
			}
			float attn_sc = 0.0f;
			if (get_f32(p + "attention.scale", attn_sc)) {
				if (!std::isfinite(attn_sc) || attn_sc <= 0.0f) {
					set_err(err, "invalid '" + p + "attention.scale'");
					return -EINVAL;
				}
				out.attn_scale_override = attn_sc;
			}
			/* Granite GGUF stores logit_scale as a DIVISOR (matching HF logits_scaling). */
			float logit_div = 0.0f;
			if (get_f32(p + "logit_scale", logit_div)) {
				if (!std::isfinite(logit_div) || logit_div <= 0.0f) {
					set_err(err, "invalid '" + p + "logit_scale'");
					return -EINVAL;
				}
				out.logit_scale = 1.0f / logit_div;
			}
			if (out.n_experts > 0u) {
				out.moe_softmax_after_topk = true;
				out.norm_topk_prob = true;
				out.expert_weights_norm = true;
				out.routed_scaling_factor = out.expert_weights_scale;
			}
		}

		if (out.arch == ArchKind::Gemma4) {
			out.embed_scale = std::sqrt(static_cast<float>(out.d_model));
			out.ffn_act = FfnActivation::GeGluTanh;
			out.has_post_norms = true;
			out.has_qk_norm = true;
			out.has_v_norm_weightless = true;
			out.attn_scale_override = 1.0f;

			if (get_f32(p + "final_logit_softcapping", out.final_logit_softcap)) {
				if (!std::isfinite(out.final_logit_softcap) ||
				    out.final_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite '" + p +
					                     "final_logit_softcapping'");
					return -EINVAL;
				}
			}
			if (get_f32(p + "rope.freq_base_swa", out.rope_theta_local)) {
				if (!std::isfinite(out.rope_theta_local) ||
				    out.rope_theta_local < 0.0f) {
					set_err(err, "invalid negative or non-finite '" + p +
					                     "rope.freq_base_swa'");
					return -EINVAL;
				}
			}
			if (out.has_any_swa() && out.rope_theta_local == 0.0f)
				out.rope_theta_local = 10000.0f;

			/* Cross-layer KV sharing (trailing shared_kv_layers reuse last unshared layer of same type). */
			uint32_t shared_kv_layers = 0u;
			get_u32(p + "attention.shared_kv_layers", shared_kv_layers);
			if (shared_kv_layers >= out.n_layers) {
				set_err(err, "invalid '" + p +
				                     "attention.shared_kv_layers' >= block_count");
				return -EINVAL;
			}
			if (shared_kv_layers > 0u) {
				const uint32_t first_shared = out.n_layers - shared_kv_layers;
				int32_t last_swa = -1;
				int32_t last_full = -1;
				for (uint32_t l = 0u; l < first_shared; l++) {
					if (out.is_swa_layer(l))
						last_swa = static_cast<int32_t>(l);
					else
						last_full = static_cast<int32_t>(l);
				}
				out.layer_kv_source.assign(out.n_layers, -1);
				for (uint32_t l = first_shared; l < out.n_layers; l++) {
					const int32_t src =
						out.is_swa_layer(l) ? last_swa : last_full;
					if (src < 0) {
						set_err(err,
						        "Gemma 4 shared KV layer " +
						                std::to_string(l) +
						                " has no preceding unshared layer "
						                "of matching attention type");
						return -EINVAL;
					}
					out.layer_kv_source[l] = src;
				}
			}

			/* Heterogeneous per-layer head_dim (global key_length vs SWA key_length_swa). */
			const uint32_t global_hd = out.head_dim;
			uint32_t swa_hd = global_hd;
			if (!get_u32(p + "attention.key_length_swa", swa_hd))
				get_u32(p + "attention.value_length_swa", swa_hd);
			if (swa_hd == 0u || (swa_hd & 1u) != 0u || global_hd == 0u ||
			    (global_hd & 1u) != 0u) {
				set_err(err, "invalid Gemma 4 key_length / key_length_swa in GGUF");
				return -EINVAL;
			}
			if (swa_hd != global_hd && out.has_any_swa()) {
				out.layer_head_dims.resize(out.n_layers, global_hd);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_head_dims[l] =
						out.is_swa_layer(l) ? swa_hd : global_hd;
			}

			/* Per-layer n_kv_heads (optional array, e.g. global k_eq_v narrower than SWA). */
			std::vector<uint32_t> kvh_arr;
			if (get_u32_array(p + "attention.head_count_kv", kvh_arr)) {
				if (kvh_arr.size() != out.n_layers) {
					set_err(err, "'" + p +
					                     "attention.head_count_kv' array "
					                     "length must match block_count");
					return -EINVAL;
				}
				bool varies = false;
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (kvh_arr[l] == 0u && !out.layer_owns_kv(l)) {
						const uint32_t src = static_cast<uint32_t>(
							out.kv_source_layer(l));
						kvh_arr[l] = kvh_arr[src];
					}
					if (kvh_arr[l] == 0u || (out.n_heads % kvh_arr[l]) != 0u) {
						set_err(err,
						        "invalid Gemma 4 per-layer head_count_kv");
						return -EINVAL;
					}
					if (kvh_arr[l] != kvh_arr[0])
						varies = true;
				}
				if (varies) {
					out.n_kv_heads = kvh_arr[0];
					out.layer_n_kv_heads = std::move(kvh_arr);
				}
			}

			/* Validate shared layers match their producer's (head_dim, n_kv_heads). */
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				const int32_t src = out.kv_source_layer(l);
				if (src >= 0) {
					const uint32_t u = static_cast<uint32_t>(src);
					if (out.head_dim_for_layer(l) !=
					            out.head_dim_for_layer(u) ||
					    out.n_kv_heads_for_layer(l) !=
					            out.n_kv_heads_for_layer(u)) {
						set_err(err, "Gemma 4 shared KV layer geometry "
						             "mismatches producer layer");
						return -EINVAL;
					}
				}
			}

			/* Per-layer d_ff (double-wide MLP on shared KV layers). */
			std::vector<uint32_t> dff_arr;
			if (get_u32_array(p + "feed_forward_length", dff_arr)) {
				if (dff_arr.size() != out.n_layers) {
					set_err(err, "'" + p +
					                     "feed_forward_length' array length "
					                     "must match block_count");
					return -EINVAL;
				}
				bool varies = false;
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (dff_arr[l] == 0u) {
						set_err(err,
						        "invalid zero Gemma 4 feed_forward_length");
						return -EINVAL;
					}
					if (dff_arr[l] != dff_arr[0])
						varies = true;
				}
				if (varies) {
					out.d_ff = dff_arr[0];
					out.layer_d_ff = std::move(dff_arr);
				}
			}

			/* Proportional global RoPE (via rope_freqs.weight tensor or partial rotary count). */
			const TensorView *tv_rf = find_tensor("rope_freqs.weight");
			if (!tv_rf) {
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (!out.is_swa_layer(l) && out.layer_owns_kv(l)) {
						tv_rf = find_tensor("blk." + std::to_string(l) +
						                    ".rope_freqs.weight");
						if (tv_rf)
							break;
					}
				}
			}
			if (tv_rf) {
				if (tv_rf->ndims == 0u ||
				    tv_rf->nelements() != static_cast<uint64_t>(global_hd / 2u)) {
					set_err(err, "invalid Gemma 4 rope_freqs.weight shape: " +
					                     tv_rf->name);
					return -EINVAL;
				}
				std::vector<uint8_t> rf_scratch;
				const uint8_t *rf_ptr = nullptr;
				size_t rf_bytes = 0u;
				if (int mrc = materialize_tensor(*tv_rf, rf_scratch, &rf_ptr,
				                                 &rf_bytes, err);
				    mrc != 0)
					return mrc;
				const size_t n = static_cast<size_t>(tv_rf->nelements());
				out.rope_scaling.rope_freqs_factors.resize(n);
				if (tv_rf->type == GgmlType::F32 && rf_bytes >= n * sizeof(float)) {
					std::memcpy(out.rope_scaling.rope_freqs_factors.data(),
					            rf_ptr, n * sizeof(float));
				} else if (tv_rf->type == GgmlType::F16 &&
				           rf_bytes >= n * sizeof(uint16_t)) {
					for (size_t i = 0u; i < n; i++)
						out.rope_scaling.rope_freqs_factors[i] =
							f16_to_f32(read_u16_le(rf_ptr + i * 2u));
				} else if (tv_rf->type == GgmlType::BF16 &&
				           rf_bytes >= n * sizeof(uint16_t)) {
					for (size_t i = 0u; i < n; i++)
						out.rope_scaling.rope_freqs_factors[i] =
							bf16_to_f32(read_u16_le(rf_ptr + i * 2u));
				} else {
					set_err(err, "unsupported Gemma 4 rope_freqs.weight dtype");
					return -EINVAL;
				}
				out.rope_scaling.type = RopeScalingType::Proportional;
				out.rotary_dim = global_hd;
			} else {
				float prf = 1.0f;
				bool has_prf = get_f32(p + "rope.partial_rotary_factor", prf);
				if (!has_prf && out.rotary_dim > 0u && out.rotary_dim < global_hd) {
					prf = static_cast<float>(out.rotary_dim) /
					      static_cast<float>(global_hd);
					has_prf = true;
				}
				if (has_prf && prf < 1.0f) {
					out.rope_scaling.type = RopeScalingType::Proportional;
					out.rope_scaling.partial_rotary_factor = prf;
					out.rotary_dim = global_hd;
				}
			}
			if (out.rope_scaling.type == RopeScalingType::Proportional) {
				std::vector<float> tmp_inv;
				float tmp_ms = 1.0f;
				if (compute_rope_inv_freq(out.rotary_dim, out.rope_theta,
				                          out.rope_scaling, tmp_inv, tmp_ms) != 0) {
					set_err(err, "invalid Gemma 4 proportional RoPE parameters "
					             "in GGUF");
					return -EINVAL;
				}
			}

			/* attention_k_eq_v: explicit metadata or inferred from absent attn_v.weight on first global unshared layer. */
			if (!get_bool(p + "attention.k_eq_v", out.attention_k_eq_v)) {
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (!out.is_swa_layer(l) && out.layer_owns_kv(l)) {
						const std::string blk =
							"blk." + std::to_string(l) + ".";
						if (find_tensor(blk + "attn_k.weight") != nullptr &&
						    find_tensor(blk + "attn_v.weight") == nullptr)
							out.attention_k_eq_v = true;
						break;
					}
				}
			}

			out.has_layer_scalar =
				(find_tensor("blk.0.layer_output_scale.weight") != nullptr ||
			         find_tensor("blk.0.out_scale.weight") != nullptr);

			/* Parallel Dense GeGLU + Routed GeGLU MoE (26B-A4B). */
			if (out.n_experts > 0u) {
				out.moe_parallel_dense = true;
				out.moe_router_rms_scale = true;
				out.moe_ffn_act = FfnActivation::GeGluTanh;
				out.norm_topk_prob = true;
				out.expert_weights_norm = true;
				out.routed_scaling_factor = 1.0f;
			}

			/* Stateless token PLE (E2B / E4B). */
			uint32_t ple_dim = 0u;
			get_u32(p + "embedding_length_per_layer_input", ple_dim);
			if (ple_dim > 0u) {
				out.gemma4_ple_dim = ple_dim;
				if (const TensorView *pt =
				            find_tensor("per_layer_token_embd.weight")) {
					if (pt->ndims == 2u &&
					    pt->dims[1] <= std::numeric_limits<uint32_t>::max()) {
						out.gemma4_ple_vocab_size =
							static_cast<uint32_t>(pt->dims[1]);
					} else if (pt->ndims == 3u &&
					           pt->dims[2] <=
					                   std::numeric_limits<uint32_t>::max()) {
						out.gemma4_ple_vocab_size =
							static_cast<uint32_t>(pt->dims[2]);
					}
				}
				if (out.gemma4_ple_vocab_size == 0u)
					out.gemma4_ple_vocab_size = out.vocab_size;
			}
		}

		if (out.arch == ArchKind::Gemma3n) {
			out.embed_scale = std::sqrt(static_cast<float>(out.d_model));
			out.ffn_act = FfnActivation::GeGluTanh;
			out.has_post_norms = true;
			out.has_qk_norm = true;
			out.has_v_norm_weightless = true;
			out.has_layer_scalar = false;
			out.attn_scale_override = 1.0f;
			out.final_logit_softcap = 30.0f;

			if (get_f32(p + "final_logit_softcapping", out.final_logit_softcap)) {
				if (!std::isfinite(out.final_logit_softcap) ||
				    out.final_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite '" + p +
					                     "final_logit_softcapping'");
					return -EINVAL;
				}
			}
			if (!get_f32(p + "rope.freq_base_swa", out.rope_theta_local))
				get_f32(p + "rope.freq_base_local", out.rope_theta_local);
			if (out.rope_theta_local < 0.0f || !std::isfinite(out.rope_theta_local)) {
				set_err(err, "invalid '" + p + "rope.freq_base_swa'");
				return -EINVAL;
			}
			if (out.has_any_swa() && out.rope_theta_local == 0.0f)
				out.rope_theta_local = 10000.0f;

			/* Cross-layer KV sharing (trailing shared_kv_layers reuse last unshared layer of same type). */
			uint32_t shared_kv_layers = 0u;
			get_u32(p + "attention.shared_kv_layers", shared_kv_layers);
			if (shared_kv_layers >= out.n_layers) {
				set_err(err, "invalid '" + p +
				                     "attention.shared_kv_layers' >= block_count");
				return -EINVAL;
			}
			if (shared_kv_layers > 0u) {
				const uint32_t first_shared = out.n_layers - shared_kv_layers;
				int32_t last_swa = -1;
				int32_t last_full = -1;
				for (uint32_t l = 0u; l < first_shared; l++) {
					if (out.is_swa_layer(l))
						last_swa = static_cast<int32_t>(l);
					else
						last_full = static_cast<int32_t>(l);
				}
				out.layer_kv_source.assign(out.n_layers, -1);
				for (uint32_t l = first_shared; l < out.n_layers; l++) {
					const int32_t src =
						out.is_swa_layer(l) ? last_swa : last_full;
					if (src < 0) {
						set_err(err,
						        "Gemma 3n shared KV layer " +
						                std::to_string(l) +
						                " has no preceding unshared layer "
						                "of matching attention type");
						return -EINVAL;
					}
					out.layer_kv_source[l] = src;
				}
			}

			/* MatFormer per-layer feed_forward_length array. */
			std::vector<uint32_t> dff_arr;
			if (get_u32_array(p + "feed_forward_length", dff_arr)) {
				if (dff_arr.size() != out.n_layers) {
					set_err(err, "'" + p +
					                     "feed_forward_length' array length "
					                     "must match block_count");
					return -EINVAL;
				}
				uint32_t max_dff = 0u;
				bool varies = false;
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (dff_arr[l] == 0u) {
						set_err(err, "invalid zero Gemma 3n "
						             "feed_forward_length");
						return -EINVAL;
					}
					if (dff_arr[l] != dff_arr[0])
						varies = true;
					if (dff_arr[l] > max_dff)
						max_dff = dff_arr[l];
				}
				if (varies) {
					out.d_ff = max_dff;
					out.layer_d_ff = std::move(dff_arr);
				}
			}

			/* AltUp & Laurel geometry. */
			out.altup_num_inputs = 4u;
			get_u32(p + "altup.num_inputs", out.altup_num_inputs);
			out.altup_active_idx = 0u;
			get_u32(p + "altup.active_idx", out.altup_active_idx);
			if (out.altup_num_inputs < 2u ||
			    out.altup_num_inputs > ModelConfig::kMaxAltUpInputs ||
			    out.altup_active_idx >= out.altup_num_inputs) {
				set_err(err,
				        "invalid Gemma 3n altup.num_inputs / altup.active_idx");
				return -EINVAL;
			}
			uint32_t res_dim_check = 0u;
			if (__builtin_mul_overflow(out.d_model, out.altup_num_inputs,
			                           &res_dim_check)) {
				set_err(err, "Gemma 3n altup residual_dim overflow");
				return -EINVAL;
			}
			out.altup_correct_scale =
				(find_tensor("blk.0.altup_correct_scale.weight") != nullptr ||
			         find_tensor("blk.0.altup_correct_scale") != nullptr);

			out.laurel_rank = 0u;
			if (!get_u32(p + "laurel_rank", out.laurel_rank)) {
				if (const TensorView *ll = find_tensor("blk.0.laurel_l.weight");
				    ll && ll->ndims >= 2u &&
				    ll->dims[1] <= std::numeric_limits<uint32_t>::max()) {
					out.laurel_rank = static_cast<uint32_t>(ll->dims[1]);
				}
			}

			/* Gaussian Top-K activation sparsity scale (Phi^{-1}(s); -inf => dense). */
			std::vector<float> sp_arr;
			if (get_f32_array(p + "activation_sparsity_scale", sp_arr)) {
				if (sp_arr.size() != out.n_layers) {
					set_err(err, "'" + p +
					                     "activation_sparsity_scale' array "
					                     "length must match block_count");
					return -EINVAL;
				}
				out.layer_activation_sparsity_std_mul.assign(
					out.n_layers, -std::numeric_limits<float>::infinity());
				for (uint32_t l = 0u; l < out.n_layers; l++) {
					if (std::isnan(sp_arr[l])) {
						set_err(err, "NaN in '" + p +
						                     "activation_sparsity_scale'");
						return -EINVAL;
					}
					if (std::isfinite(sp_arr[l]))
						out.layer_activation_sparsity_std_mul[l] =
							sp_arr[l];
				}
			}

			/* Stateless token PLE (E2B / E4B). */
			uint32_t ple_dim = 0u;
			get_u32(p + "embedding_length_per_layer_input", ple_dim);
			if (ple_dim > 0u) {
				out.gemma4_ple_dim = ple_dim;
				if (const TensorView *pt =
				            find_tensor("per_layer_token_embd.weight")) {
					if (pt->ndims == 2u &&
					    pt->dims[1] <= std::numeric_limits<uint32_t>::max()) {
						out.gemma4_ple_vocab_size =
							static_cast<uint32_t>(pt->dims[1]);
					} else if (pt->ndims == 3u &&
					           pt->dims[2] <=
					                   std::numeric_limits<uint32_t>::max()) {
						out.gemma4_ple_vocab_size =
							static_cast<uint32_t>(pt->dims[2]);
					}
				}
				if (out.gemma4_ple_vocab_size == 0u)
					out.gemma4_ple_vocab_size = out.vocab_size;
			}
		}
	}

	if (has_linear) {
		const uint64_t expect_inner =
			static_cast<uint64_t>(out.ssm_val_heads) * static_cast<uint64_t>(out.ssm_val_dim);
		uint64_t kh_kd = 0;
		uint64_t expect_qkv = 0;
		const bool qkv_overflow =
			__builtin_mul_overflow(static_cast<uint64_t>(out.ssm_key_heads),
					       static_cast<uint64_t>(out.ssm_key_dim), &kh_kd) ||
			__builtin_mul_overflow(2ull, kh_kd, &expect_qkv) ||
			__builtin_add_overflow(expect_qkv, expect_inner, &expect_qkv);
		if (out.ssm_conv_kernel == 0 || out.ssm_key_heads == 0 ||
		    out.ssm_val_heads == 0 || out.ssm_key_dim == 0 ||
		    out.ssm_val_dim == 0 || out.ssm_inner_dim == 0 ||
		    qkv_overflow ||
		    static_cast<uint64_t>(out.ssm_inner_dim) != expect_inner ||
		    static_cast<uint64_t>(out.ssm_qkv_dim) != expect_qkv) {
			set_err(err, "incomplete or inconsistent Qwen3.5 SSM dimensions");
			return -EINVAL;
		}
	}

	/* Verify every model tensor uses a supported GgmlType. */
	uint32_t total_blocks = 0u;
	if (__builtin_add_overflow(out.n_layers, out.n_mtp_layers, &total_blocks)) {
		set_err(err, "block count + MTP layer count overflow");
		return -EINVAL;
	}
	for (const TensorView &tv : tensors_) {
		if (ends_with(tv.name, ".scale") || ends_with(tv.name, ".input_scale")) {
			if (!is_ple_embd_scale_name(tv.name)) {
				const size_t suf_len = ends_with(tv.name, ".input_scale") ? 12u : 6u;
				const std::string wname = tv.name.substr(0, tv.name.size() - suf_len) + ".weight";
				auto it_w = tensor_index_.find(wname);
				if (it_w == tensor_index_.end() ||
				    is_ple_embd_weight_name(wname) ||
				    (tensors_[it_w->second].ndims != 2u &&
				     tensors_[it_w->second].ndims != 3u)) {
					set_err(err, "unhandled companion scale tensor '" + tv.name +
						     "' without matching 2D/3D weight '" + wname + "'");
					return -ENOTSUP;
				}
			}
		}
		if (!is_model_tensor_name(tv.name, total_blocks))
			continue;
		if (!ggml_type_supported(tv.type)) {
			set_err(err, "unsupported GGML quant type for model tensor '" +
				     tv.name + "'");
			return -ENOTSUP;
		}
	}

	if (out.arch == ArchKind::Llama && out.vocab_size >= 156938u && out.vocab_size <= 156960u) {
		if (const GgufMetaEntry *toks = find_meta("tokenizer.ggml.tokens");
		    toks && toks->type == GgufValType::Array &&
		    toks->elem_type == GgufValType::String &&
		    toks->str_arr.size() > static_cast<size_t>(kOrpheusFirstAudioMarkerId) &&
		    toks->str_arr[static_cast<size_t>(kOrpheusStartOfSpeechId)] ==
		            "<custom_token_1>" &&
		    toks->str_arr[static_cast<size_t>(kOrpheusFirstAudioMarkerId)] ==
		            "<custom_token_10>") {
			out.arch = ArchKind::OrpheusTts;
			out.arch_name = "orpheus_tts";
			out.encoder.task = ModelTask::TextToSpeech;
			out.orpheus = OrpheusTtsConfig{};
			out.orpheus.has_custom_token_markers = true;
		}
	}

	return 0;
}

int GgufFile::resolve_tokenizer_source(TokenizerSource &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "GGUF file is not open");
		return -EINVAL;
	}
	out = TokenizerSource{TokenizerSource::Kind::Gguf, this, {}};
	return 0;
}

int GgufFile::materialize_tensor(const TensorView &tv,
				 std::vector<uint8_t> & /*scratch*/,
				 const uint8_t **out_ptr,
				 size_t *out_nbytes,
				 std::string *err) const
{
	if (tv.bundle.n_planes > 1u) {
		set_err(err, "multi-plane GGUF tensor '" + tv.name +
			     "' requires materialize_bundle()");
		return -ENOTSUP;
	}
	if (!tv.data || tv.nbytes == 0u || !out_ptr || !out_nbytes) {
		set_err(err, "invalid tensor view in GgufFile::materialize_tensor");
		return -EINVAL;
	}
	*out_ptr = tv.data;
	*out_nbytes = tv.nbytes;
	return 0;
}

int GgufFile::materialize_bundle(const TensorView &tv,
				 std::vector<std::vector<uint8_t>> &plane_scratch,
				 WeightBundle &out,
				 std::string *err) const
{
	plane_scratch.clear();
	if (tv.bundle.n_planes == 0u) {
		if (!tv.data || tv.nbytes == 0u) {
			set_err(err, "invalid tensor view in GgufFile::materialize_bundle");
			return -EINVAL;
		}
		out = weight_bundle_from_tensor_view(tv);
		if (out.n_planes == 0u) {
			out.format           = tv.format;
			out.ggml_type        = tv.type;
			out.materialized     = true;
			out.n_planes         = 1u;
			out.planes[0].data   = tv.data;
			out.planes[0].nbytes = tv.nbytes;
			out.planes[0].dtype  = PlaneDtype::RawBlock;
		}
		return 0;
	}
	if (tv.bundle.materialized) {
		out = tv.bundle;
		return 0;
	}
	if (tv.bundle.n_planes == 2u && ggml_has_global_scale(tv.bundle.format_flags)) {
		auto it = scale_companion_index_.find(tv.name);
		if (it == scale_companion_index_.end() || it->second >= tensors_.size()) {
			set_err(err, "missing companion scale source for '" + tv.name + "'");
			return -ENOENT;
		}
		const TensorView &stv = tensors_[it->second];
		const uint64_t ne = stv.nelements();
		std::vector<uint8_t> buf(static_cast<size_t>(ne * 4u));
		dequantize_row(stv.type, stv.data, ne, reinterpret_cast<float *>(buf.data()));
		plane_scratch.push_back(std::move(buf));
		out = tv.bundle;
		out.planes[1].data   = plane_scratch[0].data();
		out.planes[1].nbytes = plane_scratch[0].size();
		out.materialized     = true;
		return 0;
	}
	set_err(err, "unsupported unmaterialized GGUF bundle '" + tv.name + "'");
	return -EINVAL;
}

void GgufFile::register_vision_aliases()
{
	has_vision_weights_ = false;
	std::string arch;
	get_string("general.architecture", arch);
	bool vision_like = (arch == "clip");
	if (!vision_like) {
		for (const TensorView &tv : tensors_) {
			if (tv.name.compare(0, 2, "v.") == 0 || tv.name.compare(0, 3, "mm.") == 0) {
				vision_like = true;
				break;
			}
		}
	}
	if (!vision_like)
		return;

	auto has = [&](const std::string &n) { return tensor_index_.find(n) != tensor_index_.end(); };
	auto alias = [&](const std::string &from, const std::string &to) {
		auto it = tensor_index_.find(from);
		if (it == tensor_index_.end() || tensor_index_.find(to) != tensor_index_.end())
			return;
		tensor_index_.emplace(to, it->second);
	};
	auto alias_wb = [&](const std::string &from, const std::string &to) {
		alias(from + ".weight", to + ".weight");
		alias(from + ".bias", to + ".bias");
	};

	/* Conv3d/Conv2d patch kernels: GGUF dims [kw, kh, in_c, out_c] -> row-major [out_c, in_flat]. */
	for (const char *n : {"v.patch_embd.weight", "v.patch_embd.weight.1"}) {
		auto it = tensor_index_.find(n);
		if (it == tensor_index_.end())
			continue;
		TensorView &tv = tensors_[it->second];
		if (tv.ndims == 4u) {
			tv.dims[0] = tv.dims[0] * tv.dims[1] * tv.dims[2];
			tv.dims[1] = tv.dims[3];
			tv.dims[2] = 1u;
			tv.dims[3] = 1u;
			tv.ndims = 2u;
		}
	}

	alias("v.patch_embd.weight", "vision.patch_embed.weight");
	alias("v.patch_embd.weight.1", "vision.patch_embed.weight.1");
	alias("v.patch_embd.bias", "vision.patch_embed.bias");
	alias("v.position_embd.weight", "vision.pos_embed.weight");
	alias("v.class_embd", "vision.class_embed.weight");
	alias("v.std_bias", "vision.std_bias");
	alias("v.std_scale", "vision.std_scale");
	alias_wb("v.pre_ln", "vision.pre_ln");
	alias_wb("v.post_ln", "vision.post_ln");

	auto alias_clip = [&](const std::string &from, const std::string &to) {
		for (const char *cs : {".input_min", ".input_max", ".output_min", ".output_max"})
			alias(from + cs, to + cs);
	};

	for (uint32_t l = 0; l < 4096u; l++) {
		const std::string src = "v.blk." + std::to_string(l);
		if (!has(src + ".ln1.weight") && !has(src + ".attn_out.weight") &&
		    !has(src + ".ffn_up.weight"))
			break;
		const std::string dst = "vision.blk." + std::to_string(l);
		alias_wb(src + ".ln1", dst + ".ln1");
		alias_wb(src + ".ln2", dst + ".ln2");
		alias_wb(src + ".attn_post_norm", dst + ".post_attn_ln");
		alias_wb(src + ".ffn_post_norm", dst + ".post_ffn_ln");
		alias_wb(src + ".attn_q_norm", dst + ".attn_q_norm");
		alias_wb(src + ".attn_k_norm", dst + ".attn_k_norm");
		for (const char *a : {"attn_qkv", "attn_q", "attn_k", "attn_v", "attn_out"}) {
			alias_wb(src + "." + a, dst + "." + a);
			alias_clip(src + "." + a, dst + "." + a);
		}
		const bool gated = has(src + ".ffn_gate.weight");
		alias_wb(src + ".ffn_up", dst + (gated ? ".mlp_up" : ".mlp_fc1"));
		alias_clip(src + ".ffn_up", dst + (gated ? ".mlp_up" : ".mlp_fc1"));
		alias_wb(src + ".ffn_gate", dst + ".mlp_gate");
		alias_clip(src + ".ffn_gate", dst + ".mlp_gate");
		alias_wb(src + ".ffn_down", dst + ".mlp_fc2");
		alias_clip(src + ".ffn_down", dst + ".mlp_fc2");
	}

	/* Projector / merger. */
	if (has("mm.0.weight")) {
		alias_wb("mm.0", "vision.merger.fc1");
		if (has("mm.2.weight"))
			alias_wb("mm.2", "vision.merger.fc2");
		else
			alias_wb("mm.1", "vision.merger.fc2");
	} else if (has("mm.1.weight") && has("mm.2.weight")) {
		alias_wb("mm.1", "vision.merger.fc1");
		alias_wb("mm.2", "vision.merger.fc2");
	}
	alias_wb("mm.a", "vision.merger.fc1");
	alias_wb("mm.b", "vision.merger.fc2");
	alias("mm.patch_merger.weight", "vision.merger.patch_merger.weight");
	alias("mm.soft_emb_norm.weight", "vision.merger.soft_emb_norm.weight");
	alias("mm.input_projection.weight", "vision.merger.input_proj.weight");
	alias_wb("mm.norm", "vision.merger.norm");
	alias_wb("mm.input_norm", "vision.merger.norm");

	std::string proj;
	if (!get_string("clip.projector_type", proj) || proj.empty())
		get_string("clip.vision.projector_type", proj);
	if (proj == "gemma3" || proj == "gemma3n")
		alias("mm.0.weight", "vision.merger.input_proj.weight");
	if (proj == "llama4") {
		alias("mm.model.mlp.1.weight", "vision.adapter.fc1.weight");
		alias("mm.model.mlp.2.weight", "vision.adapter.fc2.weight");
		alias("mm.model.fc.weight", "vision.merger.fc1.weight");
	}
	if (proj.compare(0, 4, "qwen") == 0)
		alias_wb("v.post_ln", "vision.merger.norm");

	for (uint32_t i = 0; i < 64u; i++) {
		const std::string src = "v.deepstack." + std::to_string(i);
		const std::string dst = "vision.deepstack." + std::to_string(i);
		for (const char *a : {"norm", "fc1", "fc2"})
			alias_wb(src + "." + a, dst + "." + a);
	}

	has_vision_weights_ = has("vision.patch_embed.weight");
}

bool GgufFile::has_vision_weights() const
{
	return is_open() && has_vision_weights_;
}

int GgufFile::parse_vision_config(VisionConfig &out, std::string *err) const
{
	out = VisionConfig{};
	if (!is_open()) {
		set_err(err, "GgufFile is not open");
		return -EINVAL;
	}
	std::string arch;
	get_string("general.architecture", arch);
	if (arch != "clip" && !has_vision_weights_) {
		set_err(err, "GGUF has no vision encoder (general.architecture is not 'clip')");
		return -ENOTSUP;
	}
	bool has_enc = has_vision_weights_;
	get_bool("clip.has_vision_encoder", has_enc);
	if (!has_enc) {
		set_err(err, "clip.has_vision_encoder is false");
		return -ENOTSUP;
	}

	std::string proj;
	if (!get_string("clip.projector_type", proj) || proj.empty())
		get_string("clip.vision.projector_type", proj);
	if (proj.empty())
		proj = "mlp";
	if (proj == "qwen3vl" || proj == "qwen35vl" || proj == "qwen25vl" || proj == "qwen2vl" ||
	    proj == "qwen3vl_merger" || proj == "qwen2vl_merger") {
		out.arch = VisionArch::Qwen3Vl;
		out.norm_kind = VisionNormKind::LayerNorm;
		out.act_kind = VisionActKind::GeluTanh;
		out.pos_embed_kind = VisionPosEmbedKind::Learned2DBilinear;
		out.projector_kind = VisionProjectorKind::QwenSpatialMerger;
		out.temporal_patch_size = 2u;
		out.spatial_merge_size = 2u;
		out.min_pixels = 65536u;
		out.max_pixels = 16777216u;
		out.rope_theta = 10000.0f;
	} else if (proj == "pixtral") {
		out.arch = VisionArch::Pixtral;
		out.norm_kind = VisionNormKind::RmsNorm;
		out.act_kind = VisionActKind::SiluGated;
		out.pos_embed_kind = VisionPosEmbedKind::None;
		out.projector_kind = VisionProjectorKind::PixtralMergerMlp;
		out.vision_rope_interleaved = true;
		out.rope_theta = 10000.0f;
	} else if (proj == "gemma3" || proj == "gemma3n" || proj == "siglip" || proj == "mlp") {
		out.arch = VisionArch::SigLip;
		out.norm_kind = VisionNormKind::LayerNorm;
		out.act_kind = VisionActKind::GeluTanh;
		out.pos_embed_kind = VisionPosEmbedKind::Learned2DBicubic;
		out.projector_kind = (proj == "gemma3" || proj == "gemma3n")
					     ? VisionProjectorKind::SigLipAvgPoolRms
					     : VisionProjectorKind::Mlp2LayerGelu;
		if (out.projector_kind == VisionProjectorKind::SigLipAvgPoolRms) {
			out.mm_tokens_per_image = 256u;
			out.soft_emb_norm_offset_applied = true;
			out.use_bilinear_resize = true;
		}
	} else if (proj == "gemma4v") {
		out.arch = VisionArch::Gemma4;
		out.norm_kind = VisionNormKind::RmsNorm;
		out.act_kind = VisionActKind::GeluTanhGated;
		out.pos_embed_kind = VisionPosEmbedKind::Learned2DAxialSum;
		out.projector_kind = VisionProjectorKind::Gemma4PoolRmsProj;
		out.has_4_norms = true;
		out.has_qk_norm = true;
		out.has_v_norm_weightless = true;
		out.has_qkv_bias = false;
		out.has_mlp_bias = false;
		out.has_patch_bias = false;
		out.use_bidir_image_attn_swa = true;
		out.patch_size = 16u;
		out.pooling_kernel_size = 3u;
		out.spatial_merge_size = 3u;
		out.default_output_length = 280u;
		out.rope_theta = 100.0f;
		out.norm_eps = 1e-6f;
		out.attn_scale_override = 1.0f;
		out.image_mean[0] = out.image_mean[1] = out.image_mean[2] = 0.0f;
		out.image_std[0] = out.image_std[1] = out.image_std[2] = 1.0f;
	} else if (proj == "llama4") {
		out.arch = VisionArch::Llama4;
		out.norm_kind = VisionNormKind::LayerNorm;
		out.act_kind = VisionActKind::GeluExact;
		out.pos_embed_kind = VisionPosEmbedKind::LearnedFixed1D;
		out.projector_kind = VisionProjectorKind::Llama4PixelShuffleProj;
		out.has_pre_norm = true;
		out.has_post_norm = true;
		out.has_qkv_bias = true;
		out.has_mlp_bias = true;
		out.has_patch_bias = false;
		out.has_cls_token_end = true;
		out.use_bilinear_resize = true;
		out.patch_size = 14u;
		out.image_size = 336u;
		out.spatial_merge_size = 2u;
		out.max_tiles = 16u;
		out.rope_theta = 10000.0f;
		out.norm_eps = 1e-5f;
	} else {
		set_err(err, "unsupported clip.projector_type '" + proj + "'");
		return -ENOTSUP;
	}

	const std::string v = "clip.vision.";
	get_u32(v + "block_count", out.depth);
	get_u32(v + "embedding_length", out.hidden_size);
	get_u32(v + "feed_forward_length", out.intermediate_size);
	get_u32(v + "projection_dim", out.out_hidden_size);
	get_u32(v + "attention.head_count", out.num_heads);
	get_f32(v + "attention.layer_norm_epsilon", out.norm_eps);
	get_u32(v + "patch_size", out.patch_size);
	get_u32(v + "image_size", out.image_size);
	get_u32(v + "num_channels", out.in_channels);
	get_f32(v + "rope_theta", out.rope_theta);
	get_u32(v + "spatial_merge_size", out.spatial_merge_size);
	{
		uint32_t psf = 0u;
		if (get_u32("clip.vision.projector.scale_factor", psf) ||
		    get_u32("clip.vision.projection_scale_factor", psf) ||
		    get_u32("clip.vision.proj_scale_factor", psf)) {
			if (psf > 0u) {
				out.spatial_merge_size = psf;
				if (out.arch == VisionArch::Gemma4)
					out.pooling_kernel_size = psf;
			}
		}
	}
	get_u32("clip.vision.mm_tokens_per_image", out.mm_tokens_per_image);
	if (out.arch == VisionArch::Gemma4 && out.mm_tokens_per_image > 0u)
		out.default_output_length = out.mm_tokens_per_image;
	{
		uint32_t px = 0u;
		if ((get_u32(v + "image_min_pixels", px) || get_u32(v + "min_pixels", px)) && px > 0u)
			out.min_pixels = px;
		px = 0u;
		if ((get_u32(v + "image_max_pixels", px) || get_u32(v + "max_pixels", px)) && px > 0u)
			out.max_pixels = px;
		get_i32(v + "image_break_token_id", out.image_break_token_id);
		get_i32(v + "image_end_token_id", out.image_end_token_id);
	}
	std::vector<float> arr;
	if (get_f32_array(v + "image_mean", arr) && arr.size() >= 3u)
		for (int c = 0; c < 3; c++)
			out.image_mean[c] = arr[c];
	if (get_f32_array(v + "image_std", arr) && arr.size() >= 3u)
		for (int c = 0; c < 3; c++)
			out.image_std[c] = arr[c];

	std::vector<uint32_t> ds;
	if (get_u32_array(v + "is_deepstack_layers", ds)) {
		for (size_t i = 0; i < ds.size(); i++)
			if (ds[i] != 0u)
				out.deepstack_visual_indexes.push_back(static_cast<uint32_t>(i));
	}

	if (const TensorView *pe = find_tensor("vision.pos_embed.weight");
	    pe && pe->ndims >= 2u && pe->dims[1] <= std::numeric_limits<uint32_t>::max())
		out.num_position_embeddings = static_cast<uint32_t>(pe->dims[1]);

	if (out.arch == VisionArch::Pixtral && find_tensor("vision.merger.patch_merger.weight")) {
		out.has_spatial_patch_merger = true;
		if (out.spatial_merge_size < 2u)
			out.spatial_merge_size = 2u;
	}

	if (out.arch == VisionArch::Gemma4) {
		out.standardize = find_tensor("vision.std_bias") != nullptr &&
		                  find_tensor("vision.std_scale") != nullptr;
		out.use_clipped_linears =
			find_tensor("vision.blk.0.attn_q.input_min") != nullptr ||
			find_tensor("vision.blk.0.attn_q.output_min") != nullptr ||
			find_tensor("vision.blk.0.mlp_gate.input_min") != nullptr;
	}
	out.has_pre_norm = find_tensor("vision.pre_ln.weight") != nullptr;
	out.has_post_norm = (out.arch == VisionArch::SigLip || out.arch == VisionArch::Llama4) &&
	                    find_tensor("vision.post_ln.weight") != nullptr;
	out.has_patch_bias = find_tensor("vision.patch_embed.bias") != nullptr;
	out.has_qkv_bias = find_tensor("vision.blk.0.attn_qkv.bias") != nullptr ||
			   find_tensor("vision.blk.0.attn_q.bias") != nullptr;
	out.has_mlp_bias = find_tensor("vision.blk.0.mlp_fc1.bias") != nullptr ||
			   find_tensor("vision.blk.0.mlp_up.bias") != nullptr;

	if (!out.valid()) {
		set_err(err, "incomplete or invalid clip.vision.* metadata");
		out = VisionConfig{};
		return -EINVAL;
	}
	return 0;
}

} /* namespace cinder */
