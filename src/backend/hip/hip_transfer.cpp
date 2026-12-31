/*
 * Cinder: backend/hip/hip_transfer.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "core/kv_types.h"

namespace cinder::hip_internal
{

int HipBackend::write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                       uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u || cfg_.d_model == 0u)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || !hidden_buf_)
		return -EINVAL;

	const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
	return export_f32_buf_to_shared(hidden_buf_, n_elems, shared, byte_offset, wire_f32);
}
int HipBackend::read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                        uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u || cfg_.d_model == 0u)
		return -EINVAL;

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
	rc = import_f32_buf_from_shared(shared, byte_offset, hidden_buf_, n_elems, wire_f32);
	if (rc == 0) {
		h_nextn_tokens_ = 0u;
		last_hidden_tokens_ = n_tokens;
	}
	return rc;
}
size_t HipBackend::layer_state_bytes(uint32_t layer, uint32_t n_tokens) const
{
	return state_coord_.layer_state_bytes(cfg_, layer, n_tokens);
}
int HipBackend::export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
                                        uint32_t n_tokens, macrdna_metal_buf_t *shared,
                                        size_t byte_offset)
{
	return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens, shared,
	                                         byte_offset, true, *this);
}
int HipBackend::import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
                                        uint32_t n_tokens, macrdna_metal_buf_t *shared,
                                        size_t byte_offset)
{
	return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens, shared,
	                                         byte_offset, false, *this);
}
int HipBackend::capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len,
                                            uint32_t mtp_seq_len, StateSnapshot &out)
{
	const int rc =
		state_coord_.capture_state_snapshot_slot(slot_id, seq_len, mtp_seq_len, out, *this);
	if (rc == 0)
		out.mrope_delta = slot_mrope_delta(slot_id);
	return rc;
}
int HipBackend::restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
                                            uint32_t restore_seq_len, uint32_t skip_kv_blocks)
{
	const int rc = state_coord_.restore_state_snapshot_slot(slot_id, snap, restore_seq_len,
	                                                        skip_kv_blocks, *this);
	if (rc == 0)
		set_slot_mrope_delta(slot_id, snap.mrope_delta);
	return rc;
}
int HipBackend::restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
                                                   uint32_t restore_seq_len,
                                                   uint32_t skip_kv_blocks)
{
	const int rc = state_coord_.restore_state_snapshot_prefix_slot(
		slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
	if (rc == 0)
		set_slot_mrope_delta(slot_id, snap.mrope_delta);
	return rc;
}
/* ------------------------------------------------------------------ */
/* Async copy & wire transfer helpers                                 */
/* ------------------------------------------------------------------ */

int HipBackend::enqueue_export_f32_to_shared(void *src_f32, size_t n_elems,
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
		void *dst_base = reinterpret_cast<void *>(static_cast<uintptr_t>(info.r9700_gpuva));
		return launch_pack_f16(src_f32, dst_base, static_cast<uint64_t>(byte_offset >> 1),
		                       static_cast<uint32_t>(n_elems));
	}

	if (!info.cpu_ptr)
		return -EIO;
	void *dst_host = ptr_add_bytes(info.cpu_ptr, byte_offset);
	if (wire_f32)
		return memcpy_async(dst_host, src_f32, n_bytes, kHipMemcpyDeviceToHost);

	int rc = ensure_wire_f16_buf(n_bytes);
	if (rc != 0)
		return rc;
	rc = launch_pack_f16(src_f32, wire_f16_buf_, 0u, static_cast<uint32_t>(n_elems));
	if (rc != 0)
		return rc;
	rc = memcpy_async(dst_host, wire_f16_buf_, n_bytes, kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	return 0;
}
int HipBackend::enqueue_import_f32_from_shared(const struct macrdna_metal_buf_info &info,
                                               size_t byte_offset, void *dst_f32, size_t n_elems,
                                               bool wire_f32)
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
			void *src_dev = reinterpret_cast<void *>(
				static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
			return memcpy_async(dst_f32, src_dev, n_bytes, kHipMemcpyDeviceToDevice);
		}
		void *src_base = reinterpret_cast<void *>(static_cast<uintptr_t>(info.r9700_gpuva));
		return launch_unpack_f16(src_base, dst_f32, static_cast<uint64_t>(byte_offset >> 1),
		                         static_cast<uint32_t>(n_elems));
	}

	if (!info.cpu_ptr)
		return -EIO;
	const void *src_host = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
	if (wire_f32)
		return memcpy_async(dst_f32, src_host, n_bytes, kHipMemcpyHostToDevice);

	int rc = ensure_wire_f16_buf(n_bytes);
	if (rc != 0)
		return rc;
	rc = memcpy_async(wire_f16_buf_, src_host, n_bytes, kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	rc = launch_unpack_f16(wire_f16_buf_, dst_f32, 0u, static_cast<uint32_t>(n_elems));
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	return 0;
}
int HipBackend::export_f32_buf_to_shared(void *src_f32, size_t n_elems, macrdna_metal_buf_t *shared,
                                         size_t byte_offset, bool wire_f32)
{
	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0)
		return rc;
	rc = enqueue_export_f32_to_shared(src_f32, n_elems, info, byte_offset, wire_f32);
	if (rc != 0)
		return rc;
	return sync();
}
int HipBackend::import_f32_buf_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                           void *dst_f32, size_t n_elems, bool wire_f32)
{
	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0)
		return rc;
	rc = enqueue_import_f32_from_shared(info, byte_offset, dst_f32, n_elems, wire_f32);
	if (rc != 0)
		return rc;
	return sync();
}
int HipBackend::copy_vram_and_shared(void *vram_ptr, const struct macrdna_metal_buf_info &info,
                                     size_t shared_offset, size_t bytes, bool is_export)
{
	if (bytes == 0u)
		return 0;
	if (info.r9700_gpuva != 0u) {
		void *shared_dev = reinterpret_cast<void *>(
			static_cast<uintptr_t>(info.r9700_gpuva + shared_offset));
		return is_export
		               ? memcpy_async(shared_dev, vram_ptr, bytes, kHipMemcpyDeviceToDevice)
		               : memcpy_async(vram_ptr, shared_dev, bytes,
		                              kHipMemcpyDeviceToDevice);
	}
	if (!info.cpu_ptr)
		return -EIO;
	void *shared_host = ptr_add_bytes(info.cpu_ptr, shared_offset);
	return is_export ? memcpy_async(shared_host, vram_ptr, bytes, kHipMemcpyDeviceToHost)
	                 : memcpy_async(vram_ptr, shared_host, bytes, kHipMemcpyHostToDevice);
}
int HipBackend::transfer_batch(const StateTransferBatch &batch)
{
	int rc = bind_thread();
	if (rc != 0)
		return rc;
	if (batch.is_read) {
		rc = sync();
		if (rc != 0)
			return rc;
	}
	if (batch.ops.empty())
		return sync();

	/* Outer-scoped staging buffers keep async DMA host pointers alive until final sync(). */
	struct ReadStage {
		size_t op_idx = 0u;
		std::vector<uint8_t> k_stage;
		std::vector<uint8_t> v_stage;
	};
	std::vector<ReadStage> read_stages;
	std::vector<std::vector<uint8_t>> write_stages;
	read_stages.reserve(batch.ops.size());
	write_stages.reserve(batch.ops.size() * 2u);

	auto fail_drain = [&](int err_rc) -> int {
		(void)sync();
		return err_rc;
	};

	/* Physical block of the op's b_rel-th block: a SWA ring layer addresses its per-slot ring directly. */
	auto phys_of = [&batch](const StateTransferOp &o, uint32_t b_rel) -> uint32_t {
		if (o.is_swa_ring)
			return o.slot_id * o.ring_blocks +
			       ((o.block_start + b_rel) % o.ring_blocks);
		return batch.phys_blocks[o.phys_offset + b_rel];
	};

	for (size_t oi = 0u; oi < batch.ops.size(); oi++) {
		const auto &op = batch.ops[oi];
		if (op.kind == StateTransferKind::KvRange) {
			if (op.n_tokens == 0u)
				continue;
			if (op.layer_idx >= states_.size())
				return fail_drain(-EINVAL);
			const uint32_t nkvh =
				(op.n_kv_heads > 0u) ? op.n_kv_heads : batch.n_kv_heads;
			const size_t k_rb =
				(op.k_row_bytes > 0u) ? op.k_row_bytes : batch.k_row_bytes;
			const size_t v_rb =
				(op.k_row_bytes > 0u) ? op.v_row_bytes : batch.v_row_bytes;
			const size_t k_blk_bytes = static_cast<size_t>(nkvh) * kKvBlockSize * k_rb;
			const size_t v_blk_bytes = static_cast<size_t>(nkvh) * kKvBlockSize * v_rb;
			auto &st = states_[op.layer_idx];
			/* A latent (MLA) cache has no V pool (v_rb == 0): only its K rows move. */
			if (!st.k_pool || (v_rb > 0u && !st.v_pool))
				return fail_drain(-EINVAL);
			if (op.is_swa_ring &&
			    (op.ring_blocks == 0u || op.ring_blocks != st.ring_blocks))
				return fail_drain(-EINVAL);

			if (batch.is_read) {
				read_stages.emplace_back();
				auto &rs = read_stages.back();
				rs.op_idx = oi;
				rs.k_stage.resize(static_cast<size_t>(op.block_count) *
				                  k_blk_bytes);
				rs.v_stage.resize(static_cast<size_t>(op.block_count) *
				                  v_blk_bytes);
				for (uint32_t b_rel = 0u; b_rel < op.block_count; b_rel++) {
					const uint32_t phys = phys_of(op, b_rel);
					rc = memcpy_async(
						rs.k_stage.data() +
							static_cast<size_t>(b_rel) * k_blk_bytes,
						ptr_add_bytes(st.k_pool, static_cast<size_t>(phys) *
					                                         k_blk_bytes),
						k_blk_bytes, kHipMemcpyDeviceToHost);
					if (rc != 0)
						return fail_drain(rc);
					if (v_rb > 0u) {
						rc = memcpy_async(
							rs.v_stage.data() +
								static_cast<size_t>(b_rel) *
									v_blk_bytes,
							ptr_add_bytes(st.v_pool,
						                      static_cast<size_t>(phys) *
						                              v_blk_bytes),
							v_blk_bytes, kHipMemcpyDeviceToHost);
						if (rc != 0)
							return fail_drain(rc);
					}
				}
			} else {
				write_stages.emplace_back(
					static_cast<size_t>(op.block_count) * k_blk_bytes, 0u);
				auto &k_stage = write_stages.back();
				write_stages.emplace_back(
					static_cast<size_t>(op.block_count) * v_blk_bytes, 0u);
				auto &v_stage = write_stages.back();
				pack_kv_range_to_stage(batch, op, k_stage.data(), v_stage.data());

				for (uint32_t b_rel = 0u; b_rel < op.block_count; b_rel++) {
					const uint32_t b = op.block_start + b_rel;
					const uint32_t phys = phys_of(op, b_rel);
					const uint32_t blk_tok0 = b << kKvBlockShift;
					const uint32_t lo = (op.pos_start > blk_tok0)
					                            ? (op.pos_start - blk_tok0)
					                            : 0u;
					const uint32_t hi = std::min<uint32_t>(
						kKvBlockSize,
						(op.pos_start + op.n_tokens) - blk_tok0);
					if (op.whole_blocks || (lo == 0u && hi == kKvBlockSize)) {
						rc = memcpy_async(
							ptr_add_bytes(st.k_pool,
						                      static_cast<size_t>(phys) *
						                              k_blk_bytes),
							k_stage.data() +
								static_cast<size_t>(b_rel) *
									k_blk_bytes,
							k_blk_bytes, kHipMemcpyHostToDevice);
						if (rc != 0)
							return fail_drain(rc);
						if (v_rb > 0u) {
							rc = memcpy_async(
								ptr_add_bytes(
									st.v_pool,
									static_cast<size_t>(phys) *
										v_blk_bytes),
								v_stage.data() +
									static_cast<size_t>(b_rel) *
										v_blk_bytes,
								v_blk_bytes,
								kHipMemcpyHostToDevice);
							if (rc != 0)
								return fail_drain(rc);
						}
					} else {
						const size_t span = static_cast<size_t>(hi - lo);
						for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
							const uint64_t k_dev = kv_pool_row_offset(
								phys, kvh, lo, nkvh, k_rb);
							const uint64_t k_src = kv_pool_row_offset(
								b_rel, kvh, lo, nkvh, k_rb);
							rc = memcpy_async(
								ptr_add_bytes(
									st.k_pool,
									static_cast<size_t>(k_dev)),
								k_stage.data() + k_src, span * k_rb,
								kHipMemcpyHostToDevice);
							if (rc != 0)
								return fail_drain(rc);
							if (v_rb > 0u) {
								const uint64_t v_dev =
									kv_pool_row_offset(
										phys, kvh, lo, nkvh,
										v_rb);
								const uint64_t v_src =
									kv_pool_row_offset(
										b_rel, kvh, lo,
										nkvh, v_rb);
								rc = memcpy_async(
									ptr_add_bytes(
										st.v_pool,
										static_cast<size_t>(
											v_dev)),
									v_stage.data() + v_src,
									span * v_rb,
									kHipMemcpyHostToDevice);
								if (rc != 0)
									return fail_drain(rc);
							}
						}
					}
				}
			}
		} else if (op.kind == StateTransferKind::AuxSlice) {
			if (op.bytes == 0u)
				continue;
			void *dev_ptr = nullptr;
			if (op.aux_kind == StateAuxKind::MtpK) {
				dev_ptr = mtp_state_.k_cache;
			} else if (op.aux_kind == StateAuxKind::MtpV) {
				dev_ptr = mtp_state_.v_cache;
			} else if (op.aux_kind == StateAuxKind::MtpDsaIdx) {
				dev_ptr = mtp_state_.dsa_idx;
				if (!batch.is_read && !mtp_state_.dsa_pooled.empty())
					mtp_state_.dsa_pooled[0] =
						0u; /* rewritten rows: the pooled keys are rebuilt on demand */
			} else {
				if (op.layer_idx >= states_.size())
					return fail_drain(-EINVAL);
				auto &st = states_[op.layer_idx];
				switch (op.aux_kind) {
				case StateAuxKind::QsaIdxK:
					dev_ptr = slot_ptr(st.idx_k_raw, op.slot_id,
					                   st.idx_k_raw_bytes);
					break;
				case StateAuxKind::ConvState:
					dev_ptr =
						slot_ptr(st.conv_state, op.slot_id, st.conv_bytes);
					break;
				case StateAuxKind::DeltaS:
					dev_ptr = slot_ptr(st.delta_s, op.slot_id, st.s_bytes);
					break;
				case StateAuxKind::PleConv:
					dev_ptr = slot_ptr(st.ple_conv_state, op.slot_id,
					                   st.ple_conv_bytes);
					break;
				case StateAuxKind::DsaIdx:
					dev_ptr =
						slot_ptr(st.dsa_idx, op.slot_id, st.dsa_idx_bytes);
					if (!batch.is_read && op.slot_id < st.dsa_pooled.size())
						st.dsa_pooled[op.slot_id] =
							0u; /* rewritten rows: the pooled keys are rebuilt on demand */
					break;
				default:
					return fail_drain(-EINVAL);
				}
			}
			if (!dev_ptr)
				return fail_drain(-EINVAL);
			void *vram_slice = ptr_add_bytes(dev_ptr, op.dev_byte_offset);
			if (op.shared_info) {
				rc = copy_vram_and_shared(vram_slice, *op.shared_info,
				                          op.shared_byte_offset, op.bytes,
				                          batch.is_read);
			} else {
				if (!op.host_ptr)
					return fail_drain(-EIO);
				rc = batch.is_read ? memcpy_async(op.host_ptr, vram_slice, op.bytes,
				                                  kHipMemcpyDeviceToHost)
				                   : memcpy_async(vram_slice, op.host_ptr, op.bytes,
				                                  kHipMemcpyHostToDevice);
			}
			if (rc != 0)
				return fail_drain(rc);
		} else if (op.kind == StateTransferKind::QsaRepool) {
			if (op.layer_idx >= layers_.size() || op.layer_idx >= states_.size())
				return fail_drain(-EINVAL);
			if (op.pool_end > op.pool_start) {
				rc = run_qsa_pool_range(layers_[op.layer_idx],
				                        states_[op.layer_idx], op.pool_start,
				                        op.pool_end, op.slot_id);
				if (rc != 0)
					return fail_drain(rc);
			}
		}
	}

	rc = sync();
	if (rc != 0)
		return rc;

	for (const auto &rs : read_stages) {
		unpack_kv_stage_to_host(batch, batch.ops[rs.op_idx], rs.k_stage.data(),
		                        rs.v_stage.data());
	}
	return 0;
}

} /* namespace cinder::hip_internal */
