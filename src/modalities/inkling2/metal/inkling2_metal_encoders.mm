/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_encoders.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "core/moe_grouping.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cinder
{
namespace inkling2_metal_detail
{

namespace
{

void copy_cropped_logits(const float *src, float *dst, uint32_t n_rows, uint32_t vocab,
                         uint32_t stride)
{
	if (stride == vocab) {
		std::memcpy(dst, src, f32_bytes(static_cast<size_t>(n_rows) * vocab));
		return;
	}
	const size_t row_bytes = f32_bytes(vocab);
	for (uint32_t row = 0u; row < n_rows; row++) {
		std::memcpy(dst + static_cast<size_t>(row) * vocab,
		            src + static_cast<size_t>(row) * stride, row_bytes);
	}
}

} /* namespace */

int Inkling2MetalBackend::embed_tokens(const int32_t *token_ids, uint32_t n_tokens)
{
	if (schedule_.empty() || !has_embed_ || experts_only_ || !token_ids || n_tokens == 0u)
		return -EINVAL;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (token_ids[t] < 0 || static_cast<uint32_t>(token_ids[t]) >= cfg_.vocab_size)
			return -EINVAL;
	}
	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	const uint32_t d = cfg_.d_model;
	@autoreleasepool {
		rt_.residency().commit_if_dirty();
		id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
		id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
		if (enc == nil)
			return -ENOMEM;
		id<MTLBuffer> ids_buf = nil;
		if (n_tokens > kInlineIdLimit) {
			ids_buf =
				[rt_.device() newBufferWithBytes:token_ids
							  length:static_cast<NSUInteger>(n_tokens) *
								 sizeof(int32_t)
							 options:MTLResourceStorageModeShared];
			if (ids_buf == nil) {
				[enc endEncoding];
				return -ENOMEM;
			}
		}
		rc = quant_reg_.encode_embed(enc, token_embd_, ids_buf == nil ? token_ids : nullptr,
		                             ids_buf, scratch_.hidden, n_tokens, d);
		if (ids_buf != nil)
			[ids_buf release]; /* the command buffer retains it until completion */
		if (rc == 0)
			encode_rmsnorm(enc, at(scratch_.hidden), embd_norm_w_, at(scratch_.hidden),
			               n_tokens, d, cfg_.rms_eps);
		[enc endEncoding];
		if (rc != 0 || enc_err_ != 0) {
			rc = rc != 0 ? rc : enc_err_;
			enc_err_ = 0;
			return rc;
		}
		[cb commit];
		track_cb(cb);
	}
	n_hidden_ = n_tokens;
	depth_.clear();
	depth_.visit_idx = 0u;
	depth_.n_tokens = n_tokens;
	clear_split_state();
	return 0;
}

int Inkling2MetalBackend::final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
                                                 float *logits_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!logits_out || n_tokens == 0u || n_tokens > n_hidden_ || n_tokens > depth_.n_tokens ||
	    depth_.visit_idx != static_cast<uint32_t>(schedule_.size()) || depth_.nb == 0u ||
	    !lm_head_.valid())
		return -EINVAL;
	const uint32_t first = last_token_only ? n_tokens - 1u : 0u;
	const uint32_t n_out = last_token_only ? 1u : n_tokens;
	const uint32_t vocab = cfg_.vocab_size;
	const uint32_t stride = lm_head_.R;
	if (vocab == 0u || stride < vocab ||
	    static_cast<uint64_t>(n_out) * stride > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const size_t logits_bytes = f32_bytes(static_cast<size_t>(n_out) * stride);
	int rc = ensure_logits(logits_bytes);
	if (rc != 0)
		return rc;

	@autoreleasepool {
		rt_.residency().commit_if_dirty();
		id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
		id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
		if (enc == nil)
			return -ENOMEM;

		encode_depth_head(enc, first, n_out);
		mm(enc, at(scratch_.head_h), n_out, lm_head_, logits_buf_);
		const float cap = cfg_.inkling2.final_logit_softcap;
		if (cap > 0.0f) {
			Ink2SoftcapParams sp{};
			sp.count = n_out * stride;
			sp.cap = cap;
			[enc setComputePipelineState:pso_softcap_];
			[enc setBuffer:logits_buf_ offset:0 atIndex:0];
			[enc setBytes:&sp length:sizeof(sp) atIndex:1];
			dispatch_1d(enc, pso_softcap_, sp.count);
		}
		[enc endEncoding];
		if (enc_err_ != 0) {
			rc = enc_err_;
			enc_err_ = 0;
			return rc;
		}
		rc = commit_and_wait(cb);
		if (rc == 0) {
			copy_cropped_logits(static_cast<const float *>([logits_buf_ contents]),
			                    logits_out, n_out, vocab, stride);
		}
	}
	return rc;
}

/* Embedding rows: depth head and output norm of every token, before lm_head and the logit softcap. */
int Inkling2MetalBackend::extract_last_hidden(uint32_t n_tokens, float *out_hidden)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!out_hidden || n_tokens == 0u || n_tokens > n_hidden_ || n_tokens > depth_.n_tokens ||
	    depth_.visit_idx != static_cast<uint32_t>(schedule_.size()) || depth_.nb == 0u)
		return -EINVAL;

	int rc = 0;
	@autoreleasepool {
		rt_.residency().commit_if_dirty();
		id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
		id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
		if (enc == nil)
			return -ENOMEM;

		encode_depth_head(enc, 0u, n_tokens);
		[enc endEncoding];
		if (enc_err_ != 0) {
			rc = enc_err_;
			enc_err_ = 0;
			return rc;
		}
		rc = commit_and_wait(cb);
		if (rc == 0)
			std::memcpy(out_hidden, [scratch_.head_h contents],
			            f32_bytes(static_cast<size_t>(n_tokens) * cfg_.d_model));
	}
	return rc;
}

int Inkling2MetalBackend::collapse_hc_hidden(const float *res_rows, uint32_t n_rows,
                                             float *d_model_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!res_rows || !d_model_out || n_rows == 0u)
		return -EINVAL;
	std::memcpy(d_model_out, res_rows,
	            static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
	return 0;
}

int Inkling2MetalBackend::project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
                                                   float *logits_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!d_model_rows || !logits_out || n_rows == 0u || !lm_head_.valid() ||
	    output_norm_w_ == nil)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t vocab = cfg_.vocab_size;
	const uint32_t stride = lm_head_.R;
	const uint32_t chunk_cap = std::min<uint32_t>(n_rows, 64u);
	if (d == 0u || vocab == 0u || stride < vocab ||
	    static_cast<uint64_t>(chunk_cap) * stride > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const float cap = cfg_.inkling2.final_logit_softcap;
	int rc = 0;
	@autoreleasepool {
		id<MTLBuffer> in_buf = alloc_buf(f32_bytes(static_cast<size_t>(chunk_cap) * d));
		id<MTLBuffer> norm_buf = alloc_buf(f32_bytes(static_cast<size_t>(chunk_cap) * d));
		id<MTLBuffer> out_buf =
			alloc_buf(f32_bytes(static_cast<size_t>(chunk_cap) * stride));
		if (in_buf == nil || norm_buf == nil || out_buf == nil) {
			release_buf(in_buf);
			release_buf(norm_buf);
			release_buf(out_buf);
			return -ENOMEM;
		}
		for (uint32_t row0 = 0u; row0 < n_rows && rc == 0; row0 += chunk_cap) {
			const uint32_t m = std::min(chunk_cap, n_rows - row0);
			std::memcpy([in_buf contents], d_model_rows + static_cast<size_t>(row0) * d,
			            f32_bytes(static_cast<size_t>(m) * d));
			rt_.residency().commit_if_dirty();
			id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
			id<MTLComputeCommandEncoder> enc =
				(cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil) {
				rc = -ENOMEM;
				break;
			}
			encode_rmsnorm(enc, at(in_buf), output_norm_w_, at(norm_buf), m, d,
			               cfg_.rms_eps);
			mm(enc, at(norm_buf), m, lm_head_, out_buf);
			if (cap > 0.0f) {
				Ink2SoftcapParams sp{};
				sp.count = m * stride;
				sp.cap = cap;
				[enc setComputePipelineState:pso_softcap_];
				[enc setBuffer:out_buf offset:0 atIndex:0];
				[enc setBytes:&sp length:sizeof(sp) atIndex:1];
				dispatch_1d(enc, pso_softcap_, sp.count);
			}
			[enc endEncoding];
			if (enc_err_ != 0) {
				rc = enc_err_;
				enc_err_ = 0;
				break;
			}
			rc = commit_and_wait(cb);
			if (rc == 0) {
				copy_cropped_logits(static_cast<const float *>([out_buf contents]),
				                    logits_out + static_cast<size_t>(row0) * vocab,
				                    m, vocab, stride);
			}
		}
		release_buf(in_buf);
		release_buf(norm_buf);
		release_buf(out_buf);
	}
	return rc;
}

/* Depth mix of the final residual stream with every block state, then the output norm, into scratch_.head_h. */
void Inkling2MetalBackend::encode_depth_head(id<MTLComputeCommandEncoder> enc, uint32_t first,
                                             uint32_t n_out)
{
	encode_mix(enc, at(scratch_.blk), block_stride(), depth_.nb, at(scratch_.hidden), first,
	           n_out, at(output_res_query_), 1u, nil, at(scratch_.head_h));
	encode_rmsnorm(enc, at(scratch_.head_h), output_norm_w_, at(scratch_.head_h), n_out,
	               cfg_.d_model, cfg_.rms_eps);
}

void Inkling2MetalBackend::dispatch_1d(id<MTLComputeCommandEncoder> enc,
                                       id<MTLComputePipelineState> pso, uint32_t count)
{
	if (count == 0u)
		return;
	NSUInteger tg = std::min<NSUInteger>(
		256u, std::max<NSUInteger>(1u, [pso maxTotalThreadsPerThreadgroup]));
	tg = std::min<NSUInteger>(tg, count);
	[enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

size_t Inkling2MetalBackend::block_stride() const
{
	return static_cast<size_t>(scratch_.cap) * cfg_.d_model;
}

void Inkling2MetalBackend::encode_copy(id<MTLComputeCommandEncoder> enc, Ref src, Ref dst,
                                       size_t count)
{
	if (count == 0u)
		return;
	ElemParams p{static_cast<uint32_t>(count)};
	[enc setComputePipelineState:pso_copy_];
	[enc setBuffer:src.b offset:src.off atIndex:0];
	[enc setBuffer:dst.b offset:dst.off atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	dispatch_1d(enc, pso_copy_, p.count);
}

/* Coalesced copy of n_blocks strided [count] slices in a single dispatch. */
void Inkling2MetalBackend::encode_copy_bank(id<MTLComputeCommandEncoder> enc, Ref src,
                                            size_t src_stride, Ref dst, size_t dst_stride,
                                            size_t count, uint32_t n_blocks)
{
	if (count == 0u || n_blocks == 0u)
		return;
	Ink2CopyBankParams p{};
	p.src_stride = static_cast<uint64_t>(src_stride);
	p.dst_stride = static_cast<uint64_t>(dst_stride);
	p.count = static_cast<uint32_t>(count);
	p.n_blocks = n_blocks;
	[enc setComputePipelineState:pso_copy_bank_];
	[enc setBuffer:src.b offset:src.off atIndex:0];
	[enc setBuffer:dst.b offset:dst.off atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	NSUInteger tg = std::min<NSUInteger>(
		256u, std::max<NSUInteger>(1u, [pso_copy_bank_ maxTotalThreadsPerThreadgroup]));
	tg = std::min<NSUInteger>(tg, p.count);
	[enc dispatchThreads:MTLSizeMake(p.count, n_blocks, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

void Inkling2MetalBackend::encode_zero(id<MTLComputeCommandEncoder> enc, Ref dst, size_t count)
{
	if (count == 0u)
		return;
	ElemParams p{static_cast<uint32_t>(count)};
	[enc setComputePipelineState:pso_zero_f32_];
	[enc setBuffer:dst.b offset:dst.off atIndex:0];
	[enc setBytes:&p length:sizeof(p) atIndex:1];
	dispatch_1d(enc, pso_zero_f32_, p.count);
}

/* out = rmsnorm(x) * w[w_off ...] row by row; x and out may alias. */
void Inkling2MetalBackend::encode_rmsnorm(id<MTLComputeCommandEncoder> enc, Ref x, id<MTLBuffer> w,
                                          Ref out, uint32_t n_rows, uint32_t dim, float eps,
                                          size_t w_off)
{
	if (n_rows == 0u || dim == 0u)
		return;
	RmsNormParams p{};
	p.n_rows = n_rows;
	p.dim = dim;
	p.eps = eps;
	p.x_elem_offset = 0u;
	[enc setComputePipelineState:pso_rmsnorm_];
	[enc setBuffer:x.b offset:x.off atIndex:0];
	[enc setBuffer:w offset:w_off atIndex:1];
	[enc setBuffer:out.b offset:out.off atIndex:2];
	[enc setBytes:&p length:sizeof(p) atIndex:3];
	[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(dim <= 128u ? 128u : 256u, 1u, 1u)];
}

void Inkling2MetalBackend::encode_add(id<MTLComputeCommandEncoder> enc, Ref h, Ref delta,
                                      size_t count)
{
	ElemParams p{static_cast<uint32_t>(count)};
	[enc setComputePipelineState:pso_add_res_];
	[enc setBuffer:h.b offset:h.off atIndex:0];
	[enc setBuffer:delta.b offset:delta.off atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	dispatch_1d(enc, pso_add_res_, p.count);
}

void Inkling2MetalBackend::mm(id<MTLComputeCommandEncoder> enc, Ref x, uint32_t n,
                              const MetalWeight &w, id<MTLBuffer> y)
{
	const int rc =
		quant_reg_.encode_matmul(enc, x.b, x.off, n, w, nil, dummy_buf_, y, matmul_path_);
	if (rc != 0)
		note_error(rc, "encode_matmul");
}

/*
 * Depth mix of `nb` block states (slot stride `slot_stride` elements, starting at
 * `blocks`) plus norm(cur) for tokens [tok_off, tok_off + n): out[qi][t], optionally
 * RMS-normalized with norm_w[qi] (norm_w nil: raw mix).
 */
void Inkling2MetalBackend::encode_mix(id<MTLComputeCommandEncoder> enc, Ref blocks,
                                      size_t slot_stride, uint32_t nb, Ref cur, uint32_t tok_off,
                                      uint32_t n, Ref queries, uint32_t nq, id<MTLBuffer> norm_w,
                                      Ref out)
{
	const uint32_t d = cfg_.d_model;
	Ink2MixParams p{};
	p.slot_stride = slot_stride;
	p.d = d;
	p.n = n;
	p.tok_off = tok_off;
	p.nb = nb;
	p.nq = nq;
	p.fuse_norm = (norm_w != nil) ? 1u : 0u;
	p.mix_eps = kMixNormEps;
	p.norm_eps = cfg_.rms_eps;
	p.scale = 1.0f / std::sqrt(static_cast<float>(d));
	[enc setComputePipelineState:pso_mix_];
	[enc setBuffer:blocks.b offset:blocks.off atIndex:0];
	[enc setBuffer:cur.b offset:cur.off atIndex:1];
	[enc setBuffer:queries.b offset:queries.off atIndex:2];
	[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf_) offset:0 atIndex:3];
	[enc setBuffer:out.b offset:out.off atIndex:4];
	[enc setBytes:&p length:sizeof(p) atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake(nq, n, 1u)
		threadsPerThreadgroup:MTLSizeMake(kMixThreads, 1u, 1u)];
}

/*
 * nj message controllers starting at controller index `ctrl0`. Controller j reads the
 * pre-control input cur + j * cur_stride and its message msgs[ctrl0 + j], and writes the
 * RMS-normalized controlled input (norm_w[j]) to out[j].
 */
void Inkling2MetalBackend::encode_controllers(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw,
                                              uint32_t ctrl0, uint32_t nj, uint32_t n, Ref cur,
                                              size_t cur_stride_elems, id<MTLBuffer> norm_w,
                                              Ref out)
{
	const uint32_t d = cfg_.d_model;
	const size_t nd = static_cast<size_t>(n) * d;
	Ink2CtrlParams p{};
	p.d = d;
	p.n = n;
	p.nj = nj;
	p.cur_stride = static_cast<uint32_t>(cur_stride_elems);
	p.msg_stride = static_cast<uint32_t>(nd);
	p.eps = kMixNormEps;
	[enc setComputePipelineState:pso_ctrl_concat_];
	[enc setBuffer:cur.b offset:cur.off atIndex:0];
	[enc setBuffer:scratch_.msgs offset:f32_bytes(ctrl0 * nd) atIndex:1];
	[enc setBuffer:scratch_.ctrl_g offset:0 atIndex:2];
	[enc setBytes:&p length:sizeof(p) atIndex:3];
	[enc dispatchThreadgroups:MTLSizeMake(n, nj, 1u)
		threadsPerThreadgroup:MTLSizeMake(kMixThreads, 1u, 1u)];

	for (uint32_t j = 0u; j < nj; j++) {
		const uint32_t c = ctrl0 + j;
		mm(enc, at(scratch_.ctrl_g, f32_bytes(static_cast<size_t>(j) * 2u * nd)), n,
		   lw.ctrl_down[c], scratch_.ctrl_low[j]);
		mm(enc, at(scratch_.ctrl_low[j]), n, lw.ctrl_gain[c], scratch_.ctrl_gain[j]);
		mm(enc, at(scratch_.ctrl_low[j]), n, lw.ctrl_forget[c], scratch_.ctrl_forget[j]);

		Ink2CtrlParams ap = p;
		ap.nj = 1u;
		ap.eps =
			cfg_.rms_eps; /* the fused output norm stands in for norm_rows() after control() */
		[enc setComputePipelineState:pso_ctrl_apply_];
		[enc setBuffer:cur.b offset:cur.off + f32_bytes(j * cur_stride_elems) atIndex:0];
		[enc setBuffer:scratch_.msgs offset:f32_bytes(c * nd) atIndex:1];
		[enc setBuffer:scratch_.ctrl_gain[j] offset:0 atIndex:2];
		[enc setBuffer:scratch_.ctrl_forget[j] offset:0 atIndex:3];
		[enc setBuffer:norm_w offset:f32_bytes(static_cast<size_t>(j) * d) atIndex:4];
		[enc setBuffer:out.b offset:out.off + f32_bytes(j * nd) atIndex:5];
		[enc setBytes:&ap length:sizeof(ap) atIndex:6];
		[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(kMixThreads, 1u, 1u)];
	}
}

void Inkling2MetalBackend::encode_conv(id<MTLComputeCommandEncoder> enc, Ref x, uint32_t channels,
                                       uint32_t n, id<MTLBuffer> w, Ref hist, Ref dyn,
                                       uint32_t dyn_heads)
{
	const uint32_t K = cfg_.inkling2.shortconv_kernel;
	Ink2ConvParams p{};
	p.C = channels;
	p.n = n;
	p.K = K;
	p.x_stride = channels;
	p.dyn_heads = dyn_heads;
	p.dyn_stride = dyn_heads * K;
	p.norm = 1.0f / std::sqrt(static_cast<float>((dyn_heads != 0u ? 2u : 1u) * K + 1u));
	[enc setComputePipelineState:pso_conv_];
	[enc setBuffer:x.b offset:x.off atIndex:0];
	[enc setBuffer:w offset:0 atIndex:1];
	[enc setBuffer:hist.b offset:hist.off atIndex:2];
	[enc setBuffer:(dyn.b != nil ? dyn.b : dummy_buf_) offset:dyn.off atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];
	[enc dispatchThreads:MTLSizeMake(channels, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64u, channels), 1u, 1u)];
}

void Inkling2MetalBackend::encode_router(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw,
                                         uint32_t n, bool fold_down_scale)
{
	Ink2RouterParams rp{};
	rp.n = n;
	rp.n_experts = cfg_.n_experts;
	rp.top_k = cfg_.n_experts_used;
	rp.norm_weights = cfg_.expert_weights_norm ? 1u : 0u;
	rp.weights_scale = cfg_.expert_weights_scale;
	rp.norm_eps = kRouterNormEps;
	[enc setComputePipelineState:pso_router_];
	[enc setBuffer:scratch_.router_logits offset:0 atIndex:0];
	[enc setBuffer:lw.router_bias offset:0 atIndex:1];
	[enc setBuffer:(fold_down_scale ? lw.down_scale : ones_exp_) offset:0 atIndex:2];
	[enc setBuffer:scratch_.expert_ids offset:0 atIndex:3];
	[enc setBuffer:scratch_.expert_weights offset:0 atIndex:4];
	[enc setBytes:&rp length:sizeof(rp) atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake(ceil_div(n, 4u), 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

/*
 * Token-grouped SiTU MoE prefill for n_tokens >= kMoeGroupMinTokens when
 * matmul_path != Scalar. Uses zero-sync moe_group_tokens -> moe_gather_sorted_x ->
 * encode_moe_grouped_gate_up_situ -> encode_moe_grouped_down ->
 * moe_ungroup_weighted_reduce. expert_weights already holds down_scale-folded weights.
 */
bool Inkling2MetalBackend::encode_moe_grouped_experts(id<MTLComputeCommandEncoder> enc,
                                                      const LayerGpu &lw, id<MTLBuffer> x_buf,
                                                      uint32_t n_tokens, id<MTLBuffer> out_buf)
{
	const MatmulPath path = active_matmul_path();
	const uint32_t n_local = exp_end_ - exp_start_;
	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d_ff = cfg_.d_ff_expert;
	const uint32_t d_model = cfg_.d_model;
	if (n_tokens < kMoeGroupMinTokens || path == MatmulPath::Scalar || top_k == 0u ||
	    n_local == 0u || n_local > METAL_MOE_GROUP_MAX_LOCAL_EXPERTS ||
	    n_local > scratch_.moe_group_experts_cap || scratch_.moe_sorted_x == nil ||
	    n_tokens > scratch_.cap)
		return false;
	if (!quant_reg_.supports_grouped_moe_situ(lw.gate_up.format) ||
	    !quant_reg_.supports_grouped_moe(lw.down.format))
		return false;

	const uint32_t tile_m =
		(path == MatmulPath::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
	const uint32_t n_rows = n_tokens * top_k;
	const Inkling2Params &ik = cfg_.inkling2;

	MetalMoeGroupParams gp{};
	gp.n_tokens = n_tokens;
	gp.top_k = top_k;
	gp.exp_start = exp_start_;
	gp.exp_end = exp_end_;
	gp.tile_m = tile_m;
	gp.gate_up_cols = d_ff;
	gp.down_cols = d_model;
	gp.col_tile = METAL_MATMUL_BN;
	[enc setComputePipelineState:pso_moe_group_];
	[enc setBuffer:scratch_.expert_ids offset:0 atIndex:0];
	[enc setBuffer:scratch_.moe_expert_offsets offset:0 atIndex:1];
	[enc setBuffer:scratch_.moe_tile_offsets offset:0 atIndex:2];
	[enc setBuffer:scratch_.moe_sorted_idx offset:0 atIndex:3];
	[enc setBuffer:scratch_.moe_tok_slot offset:0 atIndex:4];
	[enc setBuffer:scratch_.moe_tile_map offset:0 atIndex:5];
	[enc setBuffer:scratch_.moe_indirect offset:0 atIndex:6];
	[enc setBytes:&gp length:sizeof(gp) atIndex:7];
	[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

	MetalMoeGatherParams ga{};
	ga.d_model = d_model;
	ga.n_local = n_local;
	ga.max_rows = n_rows;
	[enc setComputePipelineState:pso_moe_gather_];
	[enc setBuffer:x_buf offset:0 atIndex:0];
	[enc setBuffer:scratch_.moe_sorted_idx offset:0 atIndex:1];
	[enc setBuffer:scratch_.moe_expert_offsets offset:0 atIndex:2];
	[enc setBuffer:scratch_.moe_sorted_x offset:0 atIndex:3];
	[enc setBytes:&ga length:sizeof(ga) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake(ceil_div(d_model, 256u), n_rows, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

	/* sorted_act reuses moe_act; sorted_out reuses moe_sorted_x (dead after gate/up). */
	int rc = quant_reg_.encode_moe_grouped_gate_up_situ(
		enc, scratch_.moe_sorted_x, lw.gate_up, lw.gate_up_scale, scratch_.moe_tile_map,
		scratch_.moe_indirect, scratch_.moe_act, d_model, d_ff, exp_start_, ik.situ_beta,
		ik.situ_linear_beta, path);
	if (rc == -ENOTSUP)
		return false;
	if (rc == 0) {
		rc = quant_reg_.encode_moe_grouped_down(
			enc, scratch_.moe_act, lw.down, scratch_.moe_tile_map,
			scratch_.moe_indirect, scratch_.moe_sorted_x, d_ff, d_model, path, n_rows);
		if (rc == -ENOTSUP)
			return false;
	}
	if (rc != 0) {
		note_error(rc, "encode_moe_grouped_situ");
		return true;
	}

	MetalMoeUngroupParams ug{};
	ug.n_tokens = n_tokens;
	ug.top_k = top_k;
	ug.d_model = d_model;
	[enc setComputePipelineState:pso_moe_ungroup_];
	[enc setBuffer:scratch_.moe_sorted_x offset:0 atIndex:0];
	[enc setBuffer:scratch_.moe_tok_slot offset:0 atIndex:1];
	[enc setBuffer:scratch_.expert_weights offset:0 atIndex:2];
	[enc setBuffer:out_buf offset:0 atIndex:3];
	[enc setBytes:&ug length:sizeof(ug) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake(ceil_div(d_model, 256u), n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	return true;
}

/* Dispatches local routed experts [exp_start_, exp_end_) over x_buf -> out_buf. */
void Inkling2MetalBackend::encode_moe_experts(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw,
                                              id<MTLBuffer> x_buf, uint32_t n_tokens,
                                              id<MTLBuffer> out_buf)
{
	const uint32_t d = cfg_.d_model;
	if (exp_start_ >= exp_end_) {
		encode_zero(enc, at(out_buf), static_cast<size_t>(n_tokens) * d);
		return;
	}
	if (encode_moe_grouped_experts(enc, lw, x_buf, n_tokens, out_buf))
		return;
	const Inkling2Params &ik = cfg_.inkling2;
	int rc = quant_reg_.encode_moe_gate_up_situ(
		enc, x_buf, lw.gate_up, lw.gate_up_scale, scratch_.expert_ids, scratch_.moe_act,
		n_tokens, cfg_.n_experts_used, d, cfg_.d_ff_expert, exp_start_, exp_end_,
		ik.situ_beta, ik.situ_linear_beta);
	if (rc != 0)
		note_error(rc, "encode_moe_gate_up_situ");
	rc = quant_reg_.encode_moe_down(
		enc, scratch_.moe_act, lw.down, scratch_.expert_ids, scratch_.expert_weights,
		out_buf, n_tokens, cfg_.n_experts_used, cfg_.d_ff_expert, d, exp_start_, exp_end_);
	if (rc != 0)
		note_error(rc, "encode_moe_down");
}

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
