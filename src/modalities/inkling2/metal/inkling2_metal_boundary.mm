/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_boundary.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "quant/ggml_dequant.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cinder
{
namespace inkling2_metal_detail
{

void write_floats_wire(uint8_t *dst, const float *src, size_t n, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n * sizeof(float));
		return;
	}
	for (size_t i = 0u; i < n; i++) {
		const uint16_t h = f32_to_f16(src[i]);
		std::memcpy(dst + i * sizeof(uint16_t), &h, sizeof(uint16_t));
	}
}

void read_floats_wire(const uint8_t *src, float *dst, size_t n, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n * sizeof(float));
		return;
	}
	for (size_t i = 0u; i < n; i++) {
		uint16_t h = 0u;
		std::memcpy(&h, src + i * sizeof(uint16_t), sizeof(uint16_t));
		dst[i] = f16_to_f32(h);
	}
}

/* Weights of one physical layer. */

/*
 * Zero-copy Inkling2BoundaryState transport for visit-aware layer-split:
 * byte-identical to Inkling2CpuBackend (Inkling2BoundaryHeader + x + blk[0..nb) +
 * optional prelude_x + optional (bank[0..n_bank) + bank_out)).
 */
int Inkling2MetalBackend::write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                                 uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u || experts_only_ || schedule_.empty())
		return -EINVAL;
	if ((byte_offset & 3u) != 0u)
		return -EINVAL;
	if (n_tokens > n_hidden_ || depth_.n_tokens != n_tokens || scratch_.cap < n_tokens)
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
	hdr.nb = depth_.nb;
	hdr.n_bank = depth_.has_bank ? depth_.n_bank : 0u;
	hdr.has_prelude_x = depth_.has_prelude_x ? 1u : 0u;
	hdr.has_bank = depth_.has_bank ? 1u : 0u;
	hdr.wire_f32 = wire_f32 ? 1u : 0u;
	hdr.visit_idx = depth_.visit_idx;

	const size_t total_bytes =
		inkling2_boundary_state_bytes(hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank,
	                                      depth_.has_prelude_x, depth_.has_bank, wire_f32);
	if (total_bytes == 0u || byte_offset > info.size || total_bytes > info.size - byte_offset)
		return -EINVAL;

	rc = sync();
	if (rc != 0)
		return rc;

	const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t elem_bytes = wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t tensor_bytes = nd * elem_bytes;
	const size_t stride = block_stride();
	uint8_t *p = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;

	std::memcpy(p, &hdr, sizeof(hdr));
	p += sizeof(hdr);

	const auto *h_ptr = static_cast<const float *>([scratch_.hidden contents]);
	write_floats_wire(p, h_ptr, nd, wire_f32);
	p += tensor_bytes;

	const auto *blk_ptr = static_cast<const float *>([scratch_.blk contents]);
	for (uint32_t b = 0u; b < hdr.nb; b++) {
		write_floats_wire(p, blk_ptr + static_cast<size_t>(b) * stride, nd, wire_f32);
		p += tensor_bytes;
	}
	if (depth_.has_prelude_x) {
		const auto *pre_ptr = static_cast<const float *>([scratch_.prelude_x contents]);
		write_floats_wire(p, pre_ptr, nd, wire_f32);
		p += tensor_bytes;
	}
	if (depth_.has_bank) {
		const auto *bank_ptr = static_cast<const float *>([scratch_.bank contents]);
		for (uint32_t b = 0u; b < hdr.n_bank; b++) {
			write_floats_wire(p, bank_ptr + static_cast<size_t>(b) * stride, nd,
			                  wire_f32);
			p += tensor_bytes;
		}
		const auto *bo_ptr = static_cast<const float *>([scratch_.bank_out contents]);
		write_floats_wire(p, bo_ptr, nd, wire_f32);
		p += tensor_bytes;
	}
	return 0;
}

int Inkling2MetalBackend::read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                                  uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u || experts_only_ || schedule_.empty())
		return -EINVAL;
	if ((byte_offset & 3u) != 0u)
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;
	if (byte_offset > info.size || sizeof(Inkling2BoundaryHeader) > info.size - byte_offset)
		return -EINVAL;

	const uint8_t *p = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
	Inkling2BoundaryHeader hdr{};
	std::memcpy(&hdr, p, sizeof(hdr));
	p += sizeof(hdr);

	if (hdr.magic != kInkling2BoundaryMagic || hdr.version != kInkling2BoundaryVersion ||
	    hdr.n_tokens != n_tokens || hdr.d_model != cfg_.d_model ||
	    hdr.wire_f32 != (wire_f32 ? 1u : 0u) || hdr.has_prelude_x > 1u || hdr.has_bank > 1u ||
	    hdr.visit_idx > static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;

	const bool has_prelude_x = (hdr.has_prelude_x != 0u);
	const bool has_bank = (hdr.has_bank != 0u);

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
	rc = sync();
	if (rc != 0)
		return rc;

	const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t elem_bytes = wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t tensor_bytes = nd * elem_bytes;
	const size_t stride = block_stride();

	auto *h_ptr = static_cast<float *>([scratch_.hidden contents]);
	read_floats_wire(p, h_ptr, nd, wire_f32);
	p += tensor_bytes;

	auto *blk_ptr = static_cast<float *>([scratch_.blk contents]);
	for (uint32_t b = 0u; b < hdr.nb; b++) {
		read_floats_wire(p, blk_ptr + static_cast<size_t>(b) * stride, nd, wire_f32);
		p += tensor_bytes;
	}
	if (has_prelude_x) {
		auto *pre_ptr = static_cast<float *>([scratch_.prelude_x contents]);
		read_floats_wire(p, pre_ptr, nd, wire_f32);
		p += tensor_bytes;
	}
	if (has_bank) {
		auto *bank_ptr = static_cast<float *>([scratch_.bank contents]);
		for (uint32_t b = 0u; b < hdr.n_bank; b++) {
			read_floats_wire(p, bank_ptr + static_cast<size_t>(b) * stride, nd,
			                 wire_f32);
			p += tensor_bytes;
		}
		auto *bo_ptr = static_cast<float *>([scratch_.bank_out contents]);
		read_floats_wire(p, bo_ptr, nd, wire_f32);
		p += tensor_bytes;
	}

	n_hidden_ = n_tokens;
	depth_.visit_idx = hdr.visit_idx;
	depth_.n_tokens = n_tokens;
	depth_.nb = hdr.nb;
	depth_.n_bank = hdr.n_bank;
	depth_.has_prelude_x = has_prelude_x;
	depth_.has_bank = has_bank;
	clear_split_state();
	return 0;
}

int Inkling2MetalBackend::run_moe_experts_from_shared(uint32_t visit, uint32_t n_tokens,
                                                      macrdna_metal_buf_t *shared, size_t in_offset,
                                                      size_t route_offset, size_t out_offset,
                                                      bool wire_f32)
{
	clear_split_state();
	if (!shared || n_tokens == 0u || schedule_.empty() ||
	    visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const uint32_t d = cfg_.d_model;
	const uint32_t top_k = cfg_.n_experts_used;
	const size_t nd = static_cast<size_t>(n_tokens) * d;
	const size_t io_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) + route_entries * (sizeof(int32_t) + sizeof(float));

	if (in_offset > info.size || io_bytes > info.size - in_offset || out_offset > info.size ||
	    io_bytes > info.size - out_offset || route_offset > info.size ||
	    route_bytes > info.size - route_offset)
		return -EINVAL;
	if ((route_offset & 3u) != 0u)
		return -EINVAL;
	if (wire_f32 && ((in_offset & 3u) != 0u || (out_offset & 3u) != 0u))
		return -EINVAL;
	if (!wire_f32 && ((in_offset & 1u) != 0u || (out_offset & 1u) != 0u))
		return -EINVAL;

	auto *base = static_cast<uint8_t *>(info.cpu_ptr);
	MoeRouteHeader hdr{};
	std::memcpy(&hdr, base + route_offset, sizeof(hdr));
	if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
		return -EINVAL;

	rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc != 0)
		return rc;

	const LayerGpu &lw = layers_[phys];
	const uint8_t *rp = base + route_offset + sizeof(hdr);
	auto *dst_ids = static_cast<int32_t *>([scratch_.expert_ids contents]);
	auto *dst_wts = static_cast<float *>([scratch_.expert_weights contents]);
	std::memcpy(dst_ids, rp, route_entries * sizeof(int32_t));
	rp += route_entries * sizeof(int32_t);
	std::memcpy(dst_wts, rp, route_entries * sizeof(float));
	for (size_t i = 0u; i < route_entries; i++) {
		const int32_t eid = dst_ids[i];
		if (eid >= 0 && static_cast<size_t>(eid) < lw.host_down_scale.size())
			dst_wts[i] *= lw.host_down_scale[static_cast<size_t>(eid)];
	}

	id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
	if (shared_mtl == nil)
		read_floats_wire(base + in_offset,
		                 static_cast<float *>([scratch_.split_ffn_in contents]), nd,
		                 wire_f32);

	@autoreleasepool {
		rt_.residency().commit_if_dirty();
		id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		if (wire_f32 && shared_mtl != nil) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:shared_mtl
				     sourceOffset:static_cast<NSUInteger>(in_offset)
					 toBuffer:scratch_.split_ffn_in
				destinationOffset:0u
					     size:static_cast<NSUInteger>(io_bytes)];
			[blit endEncoding];
		}

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (!wire_f32 && shared_mtl != nil) {
			CastWireParams cp{};
			cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
			cp.count = static_cast<uint32_t>(nd);
			cp.pad = 0u;
			[enc setComputePipelineState:pso_unpack_f16_];
			[enc setBuffer:shared_mtl offset:0 atIndex:0];
			[enc setBuffer:scratch_.split_ffn_in offset:0 atIndex:1];
			[enc setBytes:&cp length:sizeof(cp) atIndex:2];
			dispatch_1d(enc, pso_unpack_f16_, cp.count);
		}

		encode_moe_experts(enc, lw, scratch_.split_ffn_in, n_tokens,
		                   scratch_.split_local_out);

		if (!wire_f32 && shared_mtl != nil) {
			CastWireParams cp{};
			cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
			cp.count = static_cast<uint32_t>(nd);
			cp.pad = 0u;
			[enc setComputePipelineState:pso_pack_f16_];
			[enc setBuffer:scratch_.split_local_out offset:0 atIndex:0];
			[enc setBuffer:shared_mtl offset:0 atIndex:1];
			[enc setBytes:&cp length:sizeof(cp) atIndex:2];
			dispatch_1d(enc, pso_pack_f16_, cp.count);
		}

		[enc endEncoding];
		if (enc_err_ != 0) {
			rc = enc_err_;
			enc_err_ = 0;
			return rc;
		}

		if (wire_f32 && shared_mtl != nil) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:scratch_.split_local_out
				     sourceOffset:0u
					 toBuffer:shared_mtl
				destinationOffset:static_cast<NSUInteger>(out_offset)
					     size:static_cast<NSUInteger>(io_bytes)];
			[blit endEncoding];
		}

		rc = commit_and_wait(cb);
		if (rc != 0)
			return rc;
	}
	if (shared_mtl == nil)
		write_floats_wire(base + out_offset,
		                  static_cast<const float *>([scratch_.split_local_out contents]),
		                  nd, wire_f32);
	return 0;
}

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
