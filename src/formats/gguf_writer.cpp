/*
 * Cinder: engine/gguf_writer.cpp
 *
 * Streaming GGUF v3 serializer for metadata KVs, tensor headers, and aligned
 * tensor payloads with atomic rename and destructor cleanup on failure.
 */
#include "formats/gguf_writer.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

namespace cinder
{

namespace
{

constexpr uint32_t kGgufMagic = 0x46554747u; /* "GGUF" little-endian */
constexpr uint32_t kGgufVersion = 3u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

template <typename T> void append_pod(std::vector<uint8_t> &dst, const T &v)
{
	const auto *p = reinterpret_cast<const uint8_t *>(&v);
	dst.insert(dst.end(), p, p + sizeof(T));
}

void append_u32(std::vector<uint8_t> &dst, uint32_t v)
{
	const uint8_t buf[4] = {
		static_cast<uint8_t>(v & 0xFFu),
		static_cast<uint8_t>((v >> 8) & 0xFFu),
		static_cast<uint8_t>((v >> 16) & 0xFFu),
		static_cast<uint8_t>((v >> 24) & 0xFFu),
	};
	dst.insert(dst.end(), buf, buf + 4);
}

void append_u64(std::vector<uint8_t> &dst, uint64_t v)
{
	const uint8_t buf[8] = {
		static_cast<uint8_t>(v & 0xFFu),         static_cast<uint8_t>((v >> 8) & 0xFFu),
		static_cast<uint8_t>((v >> 16) & 0xFFu), static_cast<uint8_t>((v >> 24) & 0xFFu),
		static_cast<uint8_t>((v >> 32) & 0xFFu), static_cast<uint8_t>((v >> 40) & 0xFFu),
		static_cast<uint8_t>((v >> 48) & 0xFFu), static_cast<uint8_t>((v >> 56) & 0xFFu),
	};
	dst.insert(dst.end(), buf, buf + 8);
}

void append_str(std::vector<uint8_t> &dst, const std::string &s)
{
	append_u64(dst, static_cast<uint64_t>(s.size()));
	dst.insert(dst.end(), s.begin(), s.end());
}

bool is_valid_val_type(uint32_t raw)
{
	return raw <= static_cast<uint32_t>(GgufValType::Float64);
}

int append_meta_value(std::vector<uint8_t> &dst, const std::string &key, const GgufMetaEntry &entry,
                      std::string *err)
{
	const uint32_t raw_t = static_cast<uint32_t>(entry.type);
	if (!is_valid_val_type(raw_t)) {
		set_err(err, "invalid GGUF metadata value type for key '" + key + "'");
		return -EINVAL;
	}
	append_u32(dst, raw_t);

	switch (entry.type) {
	case GgufValType::Uint8: {
		const uint8_t v = static_cast<uint8_t>(entry.u64);
		append_pod(dst, v);
		return 0;
	}
	case GgufValType::Int8: {
		const int8_t v = static_cast<int8_t>(entry.i64);
		append_pod(dst, v);
		return 0;
	}
	case GgufValType::Uint16: {
		const uint16_t v = static_cast<uint16_t>(entry.u64);
		append_pod(dst, v);
		return 0;
	}
	case GgufValType::Int16: {
		const int16_t v = static_cast<int16_t>(entry.i64);
		append_pod(dst, v);
		return 0;
	}
	case GgufValType::Uint32: {
		const uint32_t v = static_cast<uint32_t>(entry.u64);
		append_u32(dst, v);
		return 0;
	}
	case GgufValType::Int32: {
		const int32_t v = static_cast<int32_t>(entry.i64);
		append_pod(dst, v);
		return 0;
	}
	case GgufValType::Float32: {
		const float v = static_cast<float>(entry.f64);
		append_pod(dst, v);
		return 0;
	}
	case GgufValType::Bool: {
		const uint8_t v = entry.b ? 1u : 0u;
		append_pod(dst, v);
		return 0;
	}
	case GgufValType::String:
		append_str(dst, entry.str);
		return 0;
	case GgufValType::Uint64:
		append_u64(dst, entry.u64);
		return 0;
	case GgufValType::Int64:
		append_pod(dst, entry.i64);
		return 0;
	case GgufValType::Float64:
		append_pod(dst, entry.f64);
		return 0;
	case GgufValType::Array: {
		const uint32_t raw_elem = static_cast<uint32_t>(entry.elem_type);
		if (!is_valid_val_type(raw_elem)) {
			set_err(err, "invalid GGUF array element type for key '" + key + "'");
			return -EINVAL;
		}
		if (entry.elem_type == GgufValType::Array) {
			set_err(err, "nested GGUF arrays are not supported for key '" + key + "'");
			return -ENOTSUP;
		}
		append_u32(dst, raw_elem);

		switch (entry.elem_type) {
		case GgufValType::String:
			append_u64(dst, static_cast<uint64_t>(entry.str_arr.size()));
			for (const std::string &s : entry.str_arr)
				append_str(dst, s);
			return 0;
		case GgufValType::Uint8:
		case GgufValType::Bool:
			append_u64(dst, static_cast<uint64_t>(entry.u64_arr.size()));
			for (uint64_t v : entry.u64_arr) {
				const uint8_t b = (entry.elem_type == GgufValType::Bool)
				                          ? (v != 0u ? 1u : 0u)
				                          : static_cast<uint8_t>(v);
				append_pod(dst, b);
			}
			return 0;
		case GgufValType::Uint16:
			append_u64(dst, static_cast<uint64_t>(entry.u64_arr.size()));
			for (uint64_t v : entry.u64_arr) {
				const uint16_t val = static_cast<uint16_t>(v);
				append_pod(dst, val);
			}
			return 0;
		case GgufValType::Uint32:
			append_u64(dst, static_cast<uint64_t>(entry.u64_arr.size()));
			for (uint64_t v : entry.u64_arr)
				append_u32(dst, static_cast<uint32_t>(v));
			return 0;
		case GgufValType::Uint64:
			append_u64(dst, static_cast<uint64_t>(entry.u64_arr.size()));
			for (uint64_t v : entry.u64_arr)
				append_u64(dst, v);
			return 0;
		case GgufValType::Int8:
			append_u64(dst, static_cast<uint64_t>(entry.i64_arr.size()));
			for (int64_t v : entry.i64_arr) {
				const int8_t val = static_cast<int8_t>(v);
				append_pod(dst, val);
			}
			return 0;
		case GgufValType::Int16:
			append_u64(dst, static_cast<uint64_t>(entry.i64_arr.size()));
			for (int64_t v : entry.i64_arr) {
				const int16_t val = static_cast<int16_t>(v);
				append_pod(dst, val);
			}
			return 0;
		case GgufValType::Int32:
			append_u64(dst, static_cast<uint64_t>(entry.i64_arr.size()));
			for (int64_t v : entry.i64_arr) {
				const int32_t val = static_cast<int32_t>(v);
				append_pod(dst, val);
			}
			return 0;
		case GgufValType::Int64:
			append_u64(dst, static_cast<uint64_t>(entry.i64_arr.size()));
			for (int64_t v : entry.i64_arr)
				append_pod(dst, v);
			return 0;
		case GgufValType::Float32:
			append_u64(dst, static_cast<uint64_t>(entry.f64_arr.size()));
			for (double v : entry.f64_arr) {
				const float val = static_cast<float>(v);
				append_pod(dst, val);
			}
			return 0;
		case GgufValType::Float64:
			append_u64(dst, static_cast<uint64_t>(entry.f64_arr.size()));
			for (double v : entry.f64_arr)
				append_pod(dst, v);
			return 0;
		case GgufValType::Array:
			return -ENOTSUP;
		}
		return -EINVAL;
	}
	}
	return -EINVAL;
}

int write_all(int fd, const void *data, size_t nbytes, std::string *err)
{
	const auto *ptr = static_cast<const uint8_t *>(data);
	size_t off = 0u;
	while (off < nbytes) {
		const ssize_t w = ::write(fd, ptr + off, nbytes - off);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno ? errno : EIO;
			set_err(err, std::string("write failed: ") + std::strerror(e));
			return -e;
		}
		if (w == 0) {
			set_err(err, "short write (0 bytes)");
			return -EIO;
		}
		off += static_cast<size_t>(w);
	}
	return 0;
}

int write_zero_pad(int fd, uint64_t nbytes, std::string *err)
{
	if (nbytes == 0u)
		return 0;
	static constexpr std::array<uint8_t, 4096> kZeros{};
	uint64_t rem = nbytes;
	while (rem > 0u) {
		const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, kZeros.size()));
		const int rc = write_all(fd, kZeros.data(), chunk, err);
		if (rc != 0)
			return rc;
		rem -= chunk;
	}
	return 0;
}

struct GgmlRawPair {
	GgmlType type;
	uint32_t raw;
};

constexpr GgmlRawPair kGgmlRawMap[] = {
	{GgmlType::F32, 0u},      {GgmlType::F16, 1u},     {GgmlType::Q4_0, 2u},
	{GgmlType::Q4_1, 3u},     {GgmlType::Q5_0, 6u},    {GgmlType::Q5_1, 7u},
	{GgmlType::Q8_0, 8u},     {GgmlType::Q2_K, 10u},   {GgmlType::Q3_K, 11u},
	{GgmlType::Q4_K, 12u},    {GgmlType::Q5_K, 13u},   {GgmlType::Q6_K, 14u},
	{GgmlType::IQ2_XXS, 16u}, {GgmlType::IQ2_XS, 17u}, {GgmlType::IQ3_XXS, 18u},
	{GgmlType::IQ1_S, 19u},   {GgmlType::IQ4_NL, 20u}, {GgmlType::IQ3_S, 21u},
	{GgmlType::IQ2_S, 22u},   {GgmlType::IQ4_XS, 23u}, {GgmlType::IQ1_M, 29u},
	{GgmlType::BF16, 30u},    {GgmlType::TQ1_0, 34u},  {GgmlType::TQ2_0, 35u},
	{GgmlType::MXFP4, 39u},   {GgmlType::NVFP4, 40u},
};

bool gguf_raw_type_geometry(uint32_t raw_type, uint32_t &bs, size_t &ts)
{
	for (const GgmlRawPair &p : kGgmlRawMap) {
		if (p.raw == raw_type) {
			bs = ggml_block_size(p.type);
			ts = ggml_type_size(p.type);
			return bs != 0u && ts != 0u;
		}
	}
	switch (raw_type) {
	case 9u:
		bs = 32u;
		ts = 36u;
		return true; /* Q8_1 */
	case 15u:
		bs = 256u;
		ts = 292u;
		return true; /* Q8_K */
	case 24u:
		bs = 1u;
		ts = 1u;
		return true; /* I8 */
	case 25u:
		bs = 1u;
		ts = 2u;
		return true; /* I16 */
	case 26u:
		bs = 1u;
		ts = 4u;
		return true; /* I32 */
	case 27u:
		bs = 1u;
		ts = 8u;
		return true; /* I64 */
	case 28u:
		bs = 1u;
		ts = 8u;
		return true; /* F64 */
	default:
		return false;
	}
}

} /* namespace */

uint32_t ggml_type_to_gguf_raw(GgmlType type)
{
	for (const GgmlRawPair &p : kGgmlRawMap) {
		if (p.type == type)
			return p.raw;
	}
	return UINT32_MAX;
}

GgufWriter::~GgufWriter()
{
	if (fd_ >= 0) {
		::close(fd_);
		fd_ = -1;
	}
	if (!tmp_path_.empty() && !finished_) {
		::unlink(tmp_path_.c_str());
		tmp_path_.clear();
	}
}

void GgufWriter::set_meta(const std::string &key, const GgufMetaEntry &entry)
{
	if (begun_)
		return;
	auto it = meta_map_.find(key);
	if (it == meta_map_.end()) {
		meta_order_.push_back(key);
		meta_map_.emplace(key, entry);
	} else {
		it->second = entry;
	}
}

void GgufWriter::set_u32(const std::string &key, uint32_t v)
{
	GgufMetaEntry entry;
	entry.type = GgufValType::Uint32;
	entry.u64 = v;
	entry.i64 = static_cast<int64_t>(v);
	set_meta(key, entry);
}

void GgufWriter::set_string(const std::string &key, const std::string &v)
{
	GgufMetaEntry entry;
	entry.type = GgufValType::String;
	entry.str = v;
	set_meta(key, entry);
}

int GgufWriter::add_tensor(const std::string &name, const std::vector<uint64_t> &dims,
                           GgmlType type, uint64_t nbytes, std::string *err)
{
	return add_tensor_raw(name, dims, ggml_type_to_gguf_raw(type), nbytes, err);
}

int GgufWriter::add_tensor_raw(const std::string &name, const std::vector<uint64_t> &dims,
                               uint32_t raw_type, uint64_t nbytes, std::string *err)
{
	if (begun_) {
		set_err(err, "cannot add tensor after begin_file()");
		return -EINVAL;
	}
	if (name.empty()) {
		set_err(err, "empty GGUF tensor name");
		return -EINVAL;
	}
	if (tensor_names_.find(name) != tensor_names_.end()) {
		set_err(err, "duplicate GGUF tensor name '" + name + "'");
		return -EEXIST;
	}
	if (dims.empty() || dims.size() > 4u) {
		set_err(err, "invalid tensor ndims for '" + name + "' (expected 1..4)");
		return -EINVAL;
	}
	for (uint64_t d : dims) {
		if (d == 0u) {
			set_err(err, "zero tensor dimension in '" + name + "'");
			return -EINVAL;
		}
	}

	uint32_t bs = 0u;
	size_t ts = 0u;
	if (!gguf_raw_type_geometry(raw_type, bs, ts)) {
		set_err(err, "unsupported GGML type " + std::to_string(raw_type) +
		                     " for GGUF tensor '" + name + "'");
		return -ENOTSUP;
	}
	if (bs == 0u || ts == 0u || (dims[0] % static_cast<uint64_t>(bs)) != 0u) {
		set_err(err, "invalid row width " + std::to_string(dims[0]) + " for GGUF tensor '" +
		                     name + "'");
		return -EINVAL;
	}

	const uint64_t blocks = dims[0] / static_cast<uint64_t>(bs);
	uint64_t row_bytes_u64 = 0u;
	if (__builtin_mul_overflow(blocks, static_cast<uint64_t>(ts), &row_bytes_u64)) {
		set_err(err, "tensor row byte count overflow for '" + name + "'");
		return -EOVERFLOW;
	}

	uint64_t n_rows = 1u;
	for (size_t i = 1u; i < dims.size(); i++) {
		if (__builtin_mul_overflow(n_rows, dims[i], &n_rows)) {
			set_err(err, "tensor row count overflow for '" + name + "'");
			return -EOVERFLOW;
		}
	}

	uint64_t expected_nbytes = 0u;
	if (__builtin_mul_overflow(row_bytes_u64, n_rows, &expected_nbytes)) {
		set_err(err, "tensor byte count overflow for '" + name + "'");
		return -EOVERFLOW;
	}
	if (nbytes != expected_nbytes) {
		set_err(err, "tensor byte size mismatch for '" + name + "' (expected " +
		                     std::to_string(expected_nbytes) + ", got " +
		                     std::to_string(nbytes) + ")");
		return -EINVAL;
	}

	PendingTensor pt;
	pt.name = name;
	pt.dims = dims;
	pt.raw_type = raw_type;
	pt.nbytes = nbytes;

	tensor_names_.insert(name);
	tensors_.push_back(std::move(pt));
	return 0;
}

int GgufWriter::begin_file(const std::string &out_path, uint64_t alignment, std::string *err)
{
	if (begun_) {
		set_err(err, "GgufWriter::begin_file() already called");
		return -EINVAL;
	}
	if (out_path.empty()) {
		set_err(err, "empty output GGUF path");
		return -EINVAL;
	}
	if (alignment == 0u || (alignment & (alignment - 1u)) != 0u ||
	    alignment > std::numeric_limits<uint32_t>::max()) {
		set_err(err, "invalid GGUF alignment (must be power of two in [1, 2^31])");
		return -EINVAL;
	}

	if (alignment != 32u || meta_map_.find("general.alignment") != meta_map_.end()) {
		set_u32("general.alignment", static_cast<uint32_t>(alignment));
	}

	const uint64_t mask = alignment - 1u;
	uint64_t rel_cursor = 0u;
	for (PendingTensor &t : tensors_) {
		t.rel_offset = rel_cursor;
		uint64_t end = 0u;
		if (__builtin_add_overflow(rel_cursor, t.nbytes, &end) ||
		    end > std::numeric_limits<uint64_t>::max() - mask) {
			set_err(err, "tensor data offset overflow for '" + t.name + "'");
			return -EOVERFLOW;
		}
		rel_cursor = (end + mask) & ~mask;
	}

	std::vector<uint8_t> hdr;
	hdr.reserve(4096u);
	append_u32(hdr, kGgufMagic);
	append_u32(hdr, kGgufVersion);
	append_u64(hdr, static_cast<uint64_t>(tensors_.size()));
	append_u64(hdr, static_cast<uint64_t>(meta_order_.size()));

	for (const std::string &key : meta_order_) {
		auto it = meta_map_.find(key);
		if (it == meta_map_.end())
			continue;
		append_str(hdr, key);
		const int rc = append_meta_value(hdr, key, it->second, err);
		if (rc != 0)
			return rc;
	}

	for (const PendingTensor &t : tensors_) {
		append_str(hdr, t.name);
		append_u32(hdr, static_cast<uint32_t>(t.dims.size()));
		for (uint64_t d : t.dims)
			append_u64(hdr, d);
		append_u32(hdr, t.raw_type);
		append_u64(hdr, t.rel_offset);
	}

	if (!tensors_.empty()) {
		const size_t rem = hdr.size() % static_cast<size_t>(alignment);
		if (rem != 0u)
			hdr.resize(hdr.size() + static_cast<size_t>(alignment) - rem, 0u);
	}

	const std::string tmp = out_path + ".tmp." + std::to_string(::getpid());
	const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
	if (fd < 0) {
		const int e = errno ? errno : EIO;
		set_err(err, "failed to open temp GGUF '" + tmp + "': " + std::strerror(e));
		return -e;
	}

	const int wrc = write_all(fd, hdr.data(), hdr.size(), err);
	if (wrc != 0) {
		::close(fd);
		::unlink(tmp.c_str());
		return wrc;
	}

	out_path_ = out_path;
	tmp_path_ = tmp;
	alignment_ = alignment;
	fd_ = fd;
	begun_ = true;
	finished_ = false;
	cur_tensor_idx_ = 0u;
	cur_tensor_written_ = 0u;
	return 0;
}

int GgufWriter::write_tensor_bytes(const void *data, size_t nbytes, std::string *err)
{
	if (!begun_ || finished_ || fd_ < 0) {
		set_err(err, "GgufWriter is not open for tensor streaming");
		return -EINVAL;
	}
	if (cur_tensor_idx_ >= tensors_.size()) {
		set_err(err, "no pending tensor to write");
		return -EINVAL;
	}
	if (nbytes == 0u)
		return 0;
	if (!data) {
		set_err(err, "null data pointer passed to write_tensor_bytes()");
		return -EINVAL;
	}

	const PendingTensor &t = tensors_[cur_tensor_idx_];
	if (static_cast<uint64_t>(nbytes) > t.nbytes - cur_tensor_written_) {
		set_err(err, "write exceeds declared byte size for tensor '" + t.name + "'");
		return -EINVAL;
	}

	const int rc = write_all(fd_, data, nbytes, err);
	if (rc != 0)
		return rc;
	cur_tensor_written_ += static_cast<uint64_t>(nbytes);
	return 0;
}

int GgufWriter::finish_tensor(std::string *err)
{
	if (!begun_ || finished_ || fd_ < 0) {
		set_err(err, "GgufWriter is not open for tensor streaming");
		return -EINVAL;
	}
	if (cur_tensor_idx_ >= tensors_.size()) {
		set_err(err, "no active tensor to finish");
		return -EINVAL;
	}

	const PendingTensor &t = tensors_[cur_tensor_idx_];
	if (cur_tensor_written_ != t.nbytes) {
		set_err(err, "incomplete tensor payload for '" + t.name + "' (wrote " +
		                     std::to_string(cur_tensor_written_) + " of " +
		                     std::to_string(t.nbytes) + " bytes)");
		return -EINVAL;
	}

	const uint64_t rem = cur_tensor_written_ % alignment_;
	if (rem != 0u) {
		const int rc = write_zero_pad(fd_, alignment_ - rem, err);
		if (rc != 0)
			return rc;
	}

	cur_tensor_idx_++;
	cur_tensor_written_ = 0u;
	return 0;
}

int GgufWriter::finish(std::string *err)
{
	if (!begun_ || finished_ || fd_ < 0) {
		set_err(err, "GgufWriter is not active");
		return -EINVAL;
	}
	if (cur_tensor_idx_ != tensors_.size()) {
		set_err(err, "cannot finish GGUF: wrote " + std::to_string(cur_tensor_idx_) +
		                     " of " + std::to_string(tensors_.size()) + " tensors");
		return -EINVAL;
	}

	const int fd = fd_;
	fd_ = -1;
	if (::close(fd) != 0) {
		const int e = errno ? errno : EIO;
		set_err(err, "close failed on temp GGUF '" + tmp_path_ + "': " + std::strerror(e));
		::unlink(tmp_path_.c_str());
		tmp_path_.clear();
		return -e;
	}

	if (::rename(tmp_path_.c_str(), out_path_.c_str()) != 0) {
		const int e = errno ? errno : EIO;
		set_err(err, "rename failed '" + tmp_path_ + "' -> '" + out_path_ +
		                     "': " + std::strerror(e));
		::unlink(tmp_path_.c_str());
		tmp_path_.clear();
		return -e;
	}

	finished_ = true;
	tmp_path_.clear();
	return 0;
}

} /* namespace cinder */
