/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_boundary.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cinder
{
namespace inkling2_hip_detail
{

/*
 * Zero-copy / host-staged Inkling2BoundaryState transport for visit-aware layer-split:
 * serializes Inkling2BoundaryHeader + x + blk[0..nb) + optional prelude_x
 * + optional (bank[0..n_bank) + bank_out), matching Inkling2CpuBackend byte-for-byte.
 */
int Inkling2HipBackend::write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                               uint32_t n_tokens, bool wire_f32)
{
	if (!model_loaded_ || !shared || n_tokens == 0u || experts_only_ || schedule_.empty())
		return -EINVAL;
	if (n_tokens > n_hidden_ || depth_n_tokens_ != n_tokens || !s_.base)
		return -EINVAL;
	/* An open expert-split visit has run the attention half of a visit the cursor does not yet include. */
	if (split_visit_ != 0xFFFFFFFFu)
		return -EINVAL;
	if ((byte_offset & 3u) != 0u)
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	Inkling2BoundaryHeader hdr{};
	hdr.magic = kInkling2BoundaryMagic;
	hdr.version = kInkling2BoundaryVersion;
	hdr.n_tokens = n_tokens;
	hdr.d_model = cfg_.d_model;
	hdr.nb = depth_cur_.nb;
	hdr.n_bank = depth_cur_.has_bank ? depth_cur_.n_bank : 0u;
	hdr.has_prelude_x = depth_cur_.has_prelude_x ? 1u : 0u;
	hdr.has_bank = depth_cur_.has_bank ? 1u : 0u;
	hdr.wire_f32 = wire_f32 ? 1u : 0u;
	hdr.visit_idx = depth_visit_idx_;

	const size_t total_bytes = inkling2_boundary_state_bytes(
		hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank, depth_cur_.has_prelude_x,
		depth_cur_.has_bank, wire_f32);
	if (total_bytes == 0u || byte_offset > info.size || total_bytes > info.size - byte_offset)
		return -EINVAL;

	const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t tensor_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	size_t cur_off = byte_offset + sizeof(hdr);

	std::memcpy(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset, &hdr, sizeof(hdr));

	auto emit = [&](const float *dev_ptr) -> int {
		int erc = enqueue_export_f32_to_shared(const_cast<float *>(dev_ptr), nd, info,
		                                       cur_off, wire_f32);
		cur_off += tensor_bytes;
		return erc;
	};

	rc = emit(s_.x);
	for (uint32_t b = 0u; rc == 0 && b < hdr.nb; b++)
		rc = emit(s_.blocks + static_cast<size_t>(b) * blk_stride());
	if (rc == 0 && depth_cur_.has_prelude_x)
		rc = emit(s_.prelude_x);
	if (rc == 0 && depth_cur_.has_bank) {
		for (uint32_t b = 0u; rc == 0 && b < hdr.n_bank; b++)
			rc = emit(s_.bank + static_cast<size_t>(b) * blk_stride());
		if (rc == 0)
			rc = emit(s_.bank_out);
	}
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	return sync();
}

int Inkling2HipBackend::read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                                uint32_t n_tokens, bool wire_f32)
{
	if (!model_loaded_ || !shared || n_tokens == 0u || experts_only_ || schedule_.empty())
		return -EINVAL;
	if ((byte_offset & 3u) != 0u)
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;
	if (byte_offset > info.size || sizeof(Inkling2BoundaryHeader) > info.size - byte_offset)
		return -EINVAL;

	Inkling2BoundaryHeader hdr{};
	std::memcpy(&hdr, static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset, sizeof(hdr));
	if (hdr.magic != kInkling2BoundaryMagic || hdr.version != kInkling2BoundaryVersion ||
	    hdr.n_tokens != n_tokens || hdr.d_model != cfg_.d_model ||
	    hdr.wire_f32 != (wire_f32 ? 1u : 0u) || hdr.has_prelude_x > 1u || hdr.has_bank > 1u ||
	    hdr.visit_idx > static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;

	const bool has_prelude_x = (hdr.has_prelude_x != 0u);
	const bool has_bank = (hdr.has_bank != 0u);

	/* The packet carries exactly the state a backend holds before the visit it names. */
	uint32_t exp_nb = 0u, exp_n_bank = 0u;
	bool exp_has_prelude_x = false, exp_has_bank = false;
	if (inkling2_expected_boundary_shape(cfg_, hdr.visit_idx, exp_nb, exp_n_bank,
	                                     exp_has_prelude_x, exp_has_bank) != 0)
		return -EINVAL;
	if (hdr.nb != exp_nb || hdr.n_bank != exp_n_bank || has_prelude_x != exp_has_prelude_x ||
	    has_bank != exp_has_bank)
		return -EINVAL;
	const size_t total_bytes = inkling2_boundary_state_bytes(
		hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank, has_prelude_x, has_bank, wire_f32);
	if (total_bytes == 0u || total_bytes > info.size - byte_offset)
		return -EINVAL;

	rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t tensor_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	size_t cur_off = byte_offset + sizeof(hdr);

	auto recv = [&](float *dev_ptr) -> int {
		int irc = enqueue_import_f32_from_shared(info, cur_off, dev_ptr, nd, wire_f32);
		cur_off += tensor_bytes;
		return irc;
	};

	rc = recv(s_.x);
	for (uint32_t b = 0u; rc == 0 && b < hdr.nb; b++)
		rc = recv(s_.blocks + static_cast<size_t>(b) * blk_stride());
	if (rc == 0 && has_prelude_x)
		rc = recv(s_.prelude_x);
	if (rc == 0 && has_bank) {
		for (uint32_t b = 0u; rc == 0 && b < hdr.n_bank; b++)
			rc = recv(s_.bank + static_cast<size_t>(b) * blk_stride());
		if (rc == 0)
			rc = recv(s_.bank_out);
	}
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	rc = sync();
	if (rc != 0)
		return rc;

	n_hidden_ = n_tokens;
	depth_visit_idx_ = hdr.visit_idx;
	depth_n_tokens_ = n_tokens;
	depth_cur_.nb = hdr.nb;
	depth_cur_.n_bank = hdr.n_bank;
	depth_cur_.has_prelude_x = has_prelude_x;
	depth_cur_.has_bank = has_bank;
	final_blocks_ = (hdr.visit_idx == static_cast<uint32_t>(schedule_.size())) ? hdr.nb : 0u;
	clear_split_state();
	return 0;
}

/* ------------------------------------------------------------------ */
/* Shared-slab wire conversion helpers                                */
/* ------------------------------------------------------------------ */

int Inkling2HipBackend::enqueue_export_f32_to_shared(float *src_f32, size_t n_elems,
                                                     const struct macrdna_metal_buf_info &info,
                                                     size_t byte_offset, bool wire_f32)
{
	if (n_elems > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	if (byte_offset > info.size || n_bytes > info.size - byte_offset)
		return -EINVAL;
	if (wire_f32 && (byte_offset & 3u) != 0u)
		return -EINVAL;
	if (!wire_f32 && (byte_offset & 1u) != 0u)
		return -EINVAL;

	if (info.r9700_gpuva != 0u) {
		if (wire_f32) {
			void *dst_dev = reinterpret_cast<void *>(
				static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
			return memcpy_async(dst_dev, src_f32, n_bytes, kHipMemcpyDeviceToDevice);
		}
		auto *dst_base =
			reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(info.r9700_gpuva));
		return launch(fn_pack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock,
		              static_cast<const float *>(src_f32), dst_base,
		              static_cast<uint64_t>(byte_offset >> 1),
		              static_cast<uint32_t>(n_elems));
	}

	if (!info.cpu_ptr)
		return -EIO;
	uint8_t *dst_host = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;
	if (wire_f32)
		return memcpy_async(dst_host, src_f32, n_bytes, kHipMemcpyDeviceToHost);

	int rc = ensure_wire_f16_buf(n_bytes);
	if (rc != 0)
		return rc;
	rc = launch(fn_pack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock,
	            static_cast<const float *>(src_f32), static_cast<uint16_t *>(wire_f16_buf_),
	            static_cast<uint64_t>(0u), static_cast<uint32_t>(n_elems));
	if (rc != 0)
		return rc;
	return memcpy_async(dst_host, wire_f16_buf_, n_bytes, kHipMemcpyDeviceToHost);
}

int Inkling2HipBackend::enqueue_import_f32_from_shared(const struct macrdna_metal_buf_info &info,
                                                       size_t byte_offset, float *dst_f32,
                                                       size_t n_elems, bool wire_f32)
{
	if (n_elems > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	if (byte_offset > info.size || n_bytes > info.size - byte_offset)
		return -EINVAL;
	if (wire_f32 && (byte_offset & 3u) != 0u)
		return -EINVAL;
	if (!wire_f32 && (byte_offset & 1u) != 0u)
		return -EINVAL;

	if (info.r9700_gpuva != 0u) {
		if (wire_f32) {
			const void *src_dev = reinterpret_cast<const void *>(
				static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
			return memcpy_async(dst_f32, src_dev, n_bytes, kHipMemcpyDeviceToDevice);
		}
		const auto *src_base = reinterpret_cast<const uint16_t *>(
			static_cast<uintptr_t>(info.r9700_gpuva));
		return launch(fn_unpack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock, src_base,
		              dst_f32, static_cast<uint64_t>(byte_offset >> 1),
		              static_cast<uint32_t>(n_elems));
	}

	if (!info.cpu_ptr)
		return -EIO;
	const uint8_t *src_host = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
	if (wire_f32)
		return memcpy_async(dst_f32, src_host, n_bytes, kHipMemcpyHostToDevice);

	int rc = ensure_wire_f16_buf(n_bytes);
	if (rc != 0)
		return rc;
	rc = memcpy_async(wire_f16_buf_, src_host, n_bytes, kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	return launch(fn_unpack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock,
	              static_cast<const uint16_t *>(wire_f16_buf_), dst_f32,
	              static_cast<uint64_t>(0u), static_cast<uint32_t>(n_elems));
}

/* ------------------------------------------------------------------ */
/* Visit-range, depth-state, and split-MoE helpers                    */
/* ------------------------------------------------------------------ */

bool Inkling2HipBackend::owns_full_stack() const
{
	return !experts_only_ && layer_start_ == 0u && layer_end_ == cfg_.n_layers;
}

void Inkling2HipBackend::clear_split_state()
{
	split_visit_ = 0xFFFFFFFFu;
	split_n_tokens_ = 0u;
	split_batched_ = false;
	split_local_ready_ = false;
	split_slot_id_ = 0u;
	split_pos_ = 0u;
	split_depth_cur_ = HipDepthCursor{};
	split_batch_items_.clear();
	split_pre_hidden_.clear();
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
