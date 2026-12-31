/*
 * Cinder: formats/gguf/shards.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "quant/quant_format.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder
{
using namespace cinder::gguf_detail;

namespace gguf_detail
{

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

} /* namespace gguf_detail */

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

int GgufFile::open_single_shard(const std::string &path, bool load_metadata, std::string *err)
{
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0) {
		int e = errno ? errno : EIO;
		set_err(err, "failed to open GGUF file '" + path + "': " + std::strerror(e));
		return -e;
	}

	struct stat st{};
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
		set_err(err, "GGUF file too small for header (" + std::to_string(st.st_size) +
		                     " bytes)");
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
	if (!r.read_pod(magic) || !r.read_pod(ver) || !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
		set_err(err, "truncated GGUF header in '" + path + "'");
		return -EOVERFLOW;
	}

	if (magic != kGgufMagic) {
		set_err(err, "invalid GGUF magic (expected 0x46554747 'GGUF')");
		return -EINVAL;
	}
	if (ver != 2u && ver != 3u) {
		set_err(err,
		        "unsupported GGUF version " + std::to_string(ver) + " (expected 2 or 3)");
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
					set_err(err, "truncated GGUF metadata value for key '" +
					                     key + "'");
				}
				return rc;
			}
			if (key == "general.alignment") {
				uint32_t align_u32 = 0;
				if (!meta_entry_to_u32(entry, align_u32) || align_u32 == 0 ||
				    (align_u32 & (align_u32 - 1)) != 0) {
					set_err(err, "invalid general.alignment (must be power of "
					             "two >= 1)");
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
					set_err(err, "truncated GGUF metadata value for key '" +
					                     key + "'");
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
			set_err(err, "invalid tensor ndims " + std::to_string(ndims) + " for '" +
			                     pt.view.name + "'");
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
				set_err(err,
				        "truncated GGUF tensor dims for '" + pt.view.name + "'");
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
			set_err(err,
			        "truncated GGUF tensor type/offset for '" + pt.view.name + "'");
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
				set_err(err,
				        "tensor row count overflow for '" + pt.view.name + "'");
				return -EOVERFLOW;
			}
		}

		uint64_t total_bytes = 0;
		if (__builtin_mul_overflow(static_cast<uint64_t>(row_bytes), n_rows,
		                           &total_bytes) ||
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
			set_err(err, "tensor '" + pt.view.name +
			                     "' offset is not aligned to general.alignment");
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

} /* namespace cinder */
