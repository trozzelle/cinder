/*
 * Cinder Stage 2b.1: engine/gguf.cpp
 *
 * Zero-dependency, mmap-backed GGUF v2/v3 reader and ModelConfig parser for
 * Llama, Qwen2, Qwen3, and Qwen3.5/3.6 hybrid Gated DeltaNet checkpoints.
 */
#include "gguf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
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
	case 8:  return GgmlType::Q8_0;
	case 12: return GgmlType::Q4_K;
	case 13: return GgmlType::Q5_K;
	case 14: return GgmlType::Q6_K;
	case 30: return GgmlType::BF16;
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
		case 3:  bs = 32;  ts = 20;  break; /* Q4_1 */
		case 6:  bs = 32;  ts = 22;  break; /* Q5_0 */
		case 7:  bs = 32;  ts = 24;  break; /* Q5_1 */
		case 9:  bs = 32;  ts = 36;  break; /* Q8_1 */
		case 10: bs = 256; ts = 84;  break; /* Q2_K */
		case 11: bs = 256; ts = 110; break; /* Q3_K */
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

bool is_model_tensor_name(const std::string &name, uint32_t n_layers)
{
	if (name == "token_embd.weight" ||
	    name == "output_norm.weight" ||
	    name == "output.weight")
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
				if (layer >= n_layers) {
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
	if (mapped_ != nullptr) {
		::munmap(mapped_, file_size_);
		mapped_ = nullptr;
	}
	if (fd_ >= 0) {
		::close(fd_);
		fd_ = -1;
	}
	file_size_ = 0;
	version_ = 0;
	alignment_ = 32;
	meta_.clear();
	tensors_.clear();
	tensor_index_.clear();
}

int GgufFile::open(const std::string &path, std::string *err)
{
	close();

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
	void *ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
	if (ptr == MAP_FAILED) {
		int e = errno ? errno : ENOMEM;
		::close(fd);
		set_err(err, "mmap failed on '" + path + "': " + std::strerror(e));
		return -e;
	}

	fd_ = fd;
	mapped_ = static_cast<uint8_t *>(ptr);
	file_size_ = fsize;

	BufReader r(mapped_, file_size_);

	uint32_t magic = 0;
	uint32_t ver = 0;
	uint64_t n_tensors = 0;
	uint64_t n_kv = 0;
	if (!r.read_pod(magic) || !r.read_pod(ver) ||
	    !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
		set_err(err, "truncated GGUF header");
		close();
		return -EOVERFLOW;
	}

	if (magic != kGgufMagic) {
		set_err(err, "invalid GGUF magic (expected 0x46554747 'GGUF')");
		close();
		return -EINVAL;
	}
	if (ver != 2u && ver != 3u) {
		set_err(err, "unsupported GGUF version " + std::to_string(ver) +
			     " (expected 2 or 3)");
		close();
		return -EINVAL;
	}
	version_ = ver;

	if (n_kv > r.remaining() / 12) {
		set_err(err, "GGUF KV count exceeds file bounds");
		close();
		return -EOVERFLOW;
	}
	if (n_tensors > r.remaining() / 24) {
		set_err(err, "GGUF tensor count exceeds file bounds");
		close();
		return -EOVERFLOW;
	}

	meta_.reserve(static_cast<size_t>(std::min<uint64_t>(n_kv, 65536ull)));
	for (uint64_t i = 0; i < n_kv; i++) {
		std::string key;
		uint32_t raw_type = 0;
		if (!r.read_string(key) || !r.read_pod(raw_type)) {
			set_err(err, "truncated GGUF metadata entry " + std::to_string(i));
			close();
			return -EOVERFLOW;
		}
		if (!is_valid_val_type(raw_type)) {
			set_err(err, "invalid GGUF metadata value type " +
				     std::to_string(raw_type) + " for key '" + key + "'");
			close();
			return -EINVAL;
		}

		GgufMetaEntry entry;
		int rc = read_meta_value(r, static_cast<GgufValType>(raw_type), entry, err);
		if (rc != 0) {
			if (err && err->empty()) {
				set_err(err, "truncated GGUF metadata value for key '" + key + "'");
			}
			close();
			return rc;
		}
		meta_[std::move(key)] = std::move(entry);
	}

	uint32_t align_u32 = 32;
	if (find_meta("general.alignment") != nullptr) {
		if (!get_u32("general.alignment", align_u32) ||
		    align_u32 == 0 || (align_u32 & (align_u32 - 1)) != 0) {
			set_err(err, "invalid general.alignment (must be power of two >= 1)");
			close();
			return -EINVAL;
		}
	}
	alignment_ = static_cast<size_t>(align_u32);

	struct PendingTensor {
		TensorView view;
		uint64_t   rel_offset = 0;
	};
	std::vector<PendingTensor> pending;
	pending.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 65536ull)));

	for (uint64_t i = 0; i < n_tensors; i++) {
		PendingTensor pt;
		uint32_t ndims = 0;
		if (!r.read_string(pt.view.name) || !r.read_pod(ndims)) {
			set_err(err, "truncated GGUF tensor header " + std::to_string(i));
			close();
			return -EOVERFLOW;
		}
		if (ndims == 0 || ndims > 4) {
			set_err(err, "invalid tensor ndims " + std::to_string(ndims) +
				     " for '" + pt.view.name + "'");
			close();
			return -EINVAL;
		}
		pt.view.ndims = ndims;
		for (uint32_t d = 0; d < 4; d++)
			pt.view.dims[d] = 1;
		for (uint32_t d = 0; d < ndims; d++) {
			if (!r.read_pod(pt.view.dims[d])) {
				set_err(err, "truncated GGUF tensor dims for '" + pt.view.name + "'");
				close();
				return -EOVERFLOW;
			}
			if (pt.view.dims[d] == 0) {
				set_err(err, "zero tensor dimension in '" + pt.view.name + "'");
				close();
				return -EINVAL;
			}
		}

		uint32_t raw_type = 0;
		if (!r.read_pod(raw_type) || !r.read_pod(pt.rel_offset)) {
			set_err(err, "truncated GGUF tensor type/offset for '" + pt.view.name + "'");
			close();
			return -EOVERFLOW;
		}
		pt.view.type = decode_ggml_type(raw_type);

		size_t row_bytes = 0;
		if (!raw_ggml_row_nbytes(raw_type, pt.view.dims[0], row_bytes)) {
			set_err(err, "invalid GGML type " + std::to_string(raw_type) +
				     " or row width " + std::to_string(pt.view.dims[0]) +
				     " for tensor '" + pt.view.name + "'");
			close();
			return -EINVAL;
		}

		uint64_t n_rows = 1;
		for (uint32_t d = 1; d < ndims; d++) {
			if (__builtin_mul_overflow(n_rows, pt.view.dims[d], &n_rows)) {
				set_err(err, "tensor row count overflow for '" + pt.view.name + "'");
				close();
				return -EOVERFLOW;
			}
		}

		uint64_t total_bytes = 0;
		if (__builtin_mul_overflow(static_cast<uint64_t>(row_bytes), n_rows, &total_bytes) ||
		    total_bytes > std::numeric_limits<size_t>::max()) {
			set_err(err, "tensor byte size overflow for '" + pt.view.name + "'");
			close();
			return -EOVERFLOW;
		}
		pt.view.nbytes = static_cast<size_t>(total_bytes);

		pending.push_back(std::move(pt));
	}

	size_t tensor_data_base = 0;
	if (!align_up_checked(r.pos(), alignment_, tensor_data_base)) {
		set_err(err, "tensor data alignment overflow");
		close();
		return -EOVERFLOW;
	}
	if (!pending.empty() && tensor_data_base > file_size_) {
		set_err(err, "GGUF tensor data base exceeds file size");
		close();
		return -EOVERFLOW;
	}

	tensors_.reserve(pending.size());
	tensor_index_.reserve(pending.size());

	for (size_t i = 0; i < pending.size(); i++) {
		PendingTensor &pt = pending[i];
		if (pt.rel_offset > static_cast<uint64_t>(file_size_ - tensor_data_base)) {
			set_err(err, "tensor '" + pt.view.name + "' offset exceeds file size");
			close();
			return -EOVERFLOW;
		}
		if ((pt.rel_offset % static_cast<uint64_t>(alignment_)) != 0) {
			set_err(err, "tensor '" + pt.view.name + "' offset is not aligned to general.alignment");
			close();
			return -EINVAL;
		}
		size_t abs_off = tensor_data_base + static_cast<size_t>(pt.rel_offset);
		if (pt.view.nbytes > file_size_ - abs_off) {
			set_err(err, "tensor '" + pt.view.name + "' data range exceeds file size");
			close();
			return -EOVERFLOW;
		}
		pt.view.data = mapped_ + abs_off;

		auto [it, inserted] = tensor_index_.emplace(pt.view.name, tensors_.size());
		if (!inserted) {
			set_err(err, "duplicate GGUF tensor name '" + pt.view.name + "'");
			close();
			return -EINVAL;
		}
		tensors_.push_back(std::move(pt.view));
	}

	return 0;
}

const GgufMetaEntry *GgufFile::find_meta(const std::string &key) const
{
	auto it = meta_.find(key);
	return it != meta_.end() ? &it->second : nullptr;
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
			    e->i64_arr[i] > std::numeric_limits<int32_t>::max())
				return false;
			out[i] = static_cast<int32_t>(e->i64_arr[i]);
		}
		return true;
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
		out.resize(e->u64_arr.size());
		for (size_t i = 0; i < e->u64_arr.size(); i++) {
			if (e->u64_arr[i] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
				return false;
			out[i] = static_cast<int32_t>(e->u64_arr[i]);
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
	} else if (out.arch_name == "qwen3") {
		out.arch = ArchKind::Qwen3;
	} else if (out.arch_name == "qwen35") {
		out.arch = ArchKind::Qwen35;
	} else {
		set_err(err, "unsupported general.architecture '" + out.arch_name + "'");
		return -ENOTSUP;
	}

	const std::string p = out.arch_name + ".";

	constexpr uint32_t kMaxLayers = 4096u;
	if (!get_u32(p + "block_count", out.n_layers) || out.n_layers == 0 ||
	    out.n_layers > kMaxLayers) {
		set_err(err, "missing, zero, or excessive '" + p + "block_count'");
		return -EINVAL;
	}

	if (!get_u32(p + "embedding_length", out.d_model)) {
		if (const TensorView *emb = find_tensor("token_embd.weight");
		    emb && emb->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.d_model = static_cast<uint32_t>(emb->dims[0]);
		}
	}

	if (!get_u32(p + "feed_forward_length", out.d_ff)) {
		if (const TensorView *gate = find_tensor("blk.0.ffn_gate.weight");
		    gate && gate->ndims >= 2 &&
		    gate->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff = static_cast<uint32_t>(gate->dims[1]);
		}
	}

	get_u32(p + "attention.head_count", out.n_heads);
	if (!get_u32(p + "attention.head_count_kv", out.n_kv_heads))
		out.n_kv_heads = out.n_heads;

	out.max_seq_len = 4096;
	get_u32(p + "context_length", out.max_seq_len);

	out.rms_eps = 1e-6f;
	get_f32(p + "attention.layer_norm_rms_epsilon", out.rms_eps);
	if (!std::isfinite(out.rms_eps) || out.rms_eps <= 0.0f) {
		set_err(err, "invalid non-positive or non-finite '" + p +
			     "attention.layer_norm_rms_epsilon'");
		return -EINVAL;
	}

	out.rope_theta = 10000.0f;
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

	out.rope_neox = (out.arch == ArchKind::Qwen2 ||
			 out.arch == ArchKind::Qwen3 ||
			 out.arch == ArchKind::Qwen35);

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

	out.tied_embeddings = (find_tensor("output.weight") == nullptr);

	/* Classify per-layer attention kind and inspect attention weight shapes. */
	out.full_attention_interval = (out.arch == ArchKind::Qwen35) ? 4u : 1u;
	get_u32(p + "full_attention_interval", out.full_attention_interval);
	if (out.full_attention_interval == 0) {
		set_err(err, "invalid zero '" + p + "full_attention_interval'");
		return -EINVAL;
	}

	out.layer_kinds.resize(out.n_layers, LayerKind::FullAttention);
	bool has_linear = false;
	uint32_t first_linear_layer = 0;

	for (uint32_t l = 0; l < out.n_layers; l++) {
		std::string blk = "blk." + std::to_string(l) + ".";
		LayerKind kind = LayerKind::FullAttention;

		if (out.arch == ArchKind::Qwen35) {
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

		if (find_tensor(blk + "attn_q.bias") != nullptr)
			out.has_qkv_bias = true;
		if (find_tensor(blk + "attn_q_norm.weight") != nullptr)
			out.has_qk_norm = true;

		if (kind == LayerKind::FullAttention) {
			const TensorView *wq = find_tensor(blk + "attn_q.weight");
			if (wq && wq->ndims >= 2 && out.n_heads > 0 && out.head_dim > 0) {
				uint64_t expected_q = static_cast<uint64_t>(out.n_heads) * out.head_dim;
				if (wq->dims[1] == 2ull * expected_q)
					out.has_attn_output_gate = true;
			}
		}
	}

	/* Parse Qwen3.5 Gated DeltaNet SSM fields with tensor-shape cross-check/fallback. */
	if (out.arch == ArchKind::Qwen35 || has_linear) {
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
		if (ssm_a && out.ssm_val_heads > 0 && ssm_a->dims[0] != out.ssm_val_heads) {
			set_err(err, "ssm_val_heads (" + std::to_string(out.ssm_val_heads) +
				     ") does not match ssm_a dim (" +
				     std::to_string(ssm_a->dims[0]) + ")");
			return -EINVAL;
		}
	}

	/* Validate core dimensions. */
	if (out.vocab_size == 0 || out.d_model == 0 || out.d_ff == 0 ||
	    out.n_heads == 0 || out.n_kv_heads == 0 || out.head_dim == 0 ||
	    out.rotary_dim == 0 || out.max_seq_len == 0) {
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
	for (const TensorView &tv : tensors_) {
		if (!is_model_tensor_name(tv.name, out.n_layers))
			continue;
		if (!ggml_type_supported(tv.type)) {
			set_err(err, "unsupported GGML quant type for model tensor '" +
				     tv.name + "'");
			return -ENOTSUP;
		}
	}

	return 0;
}

} /* namespace cinder */
