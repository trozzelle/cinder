/*
 * Cinder: engine/kernels/metal_ops.metal
 *
 * Apple Silicon Metal 4 MSL compute kernels matching the exact numerical
 * contract of CpuRefBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5/3.6 MoE (qwen35moe: top-K routed experts + gated shared expert + expert-split)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC + QSA sparse indexer + PLE + GDN sigmoid + MoE + MTP)
 *   - Modular quantization kernel modules:
 *       quant_ggml.metal (1-plane GGML blocks: F32..IQ4_NL, BF16)
 *       quant_mlx.metal  (zero-copy 3-plane MLX Affine: Q4/Q8_G{32,64,128})
 *       quant_fp8.metal  (zero-copy 2-plane FP8 E4M3FN: Tiled2D/OutputVec/InputVec)
 *       quant_exl3.metal (zero-copy 3-plane native EXL3 trellis + Hadamard: decode GEMV, 32x128 MMA, MoE)
 *       quant_fp4.metal  (zero-copy 2-4 plane native FP4 E2M1: NVFP4 block-16 & OCP MXFP4 block-32)
 *   - Inkling 2 (inkling2_loop) architecture kernels: inkling2_ops.metal
 */

#include <metal_stdlib>
using namespace metal;

#include "metal_params.h"
#include "metal_common.metal"
#include "metal_mma.metal"
#include "quant_ggml.metal"
#include "quant_mlx.metal"
#include "quant_fp8.metal"
#include "quant_exl3.metal"
#include "quant_fp4.metal"
#include "inkling2_ops.metal"

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1) threadgroups, <= 256 threads per threadgroup       */
/* -------------------------------------------------------------------------- */

inline float tg_inv_rms(float ss,
			uint dim,
			float eps,
			uint sg,
			uint lane,
			uint n_sg,
			threadgroup float *tg_sum)
{
	ss = simd_sum(ss);
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(dim) + eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return tg_sum[0];
}

kernel void rmsnorm(device const float    *x   [[buffer(0)]],
		    device const float    *w   [[buffer(1)]],
		    device float          *out [[buffer(2)]],
		    constant RmsNormParams &p  [[buffer(3)]],
		    uint tgid                  [[threadgroup_position_in_grid]],
		    uint tid                   [[thread_index_in_threadgroup]],
		    uint tg_size               [[threads_per_threadgroup]],
		    uint sg                    [[simdgroup_index_in_threadgroup]],
		    uint lane                  [[thread_index_in_simdgroup]],
		    uint n_sg                  [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;

	device const float *xr = x + ulong(p.x_elem_offset) + ulong(tgid) * ulong(p.dim);
	device float *yr = out + ulong(tgid) * ulong(p.dim);

	float ss = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size) {
		float v = xr[i];
		ss = fma(v, v, ss);
	}

	threadgroup float tg_sum[32];
	const float inv = tg_inv_rms(ss, p.dim, p.eps, sg, lane, n_sg, tg_sum);
	for (uint i = tid; i < p.dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

/*
 * add_rmsnorm: fused residual add + RMSNorm.
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   hidden[row + i] += proj[row + i];
 *   x_norm[row + i]  = hidden[row + i] * inv_rms * w[i].
 */
kernel void add_rmsnorm(device float          *hidden [[buffer(0)]],
			device const float    *proj   [[buffer(1)]],
			device const float    *w      [[buffer(2)]],
			device float          *x_norm [[buffer(3)]],
			constant RmsNormParams &p     [[buffer(4)]],
			uint tgid                     [[threadgroup_position_in_grid]],
			uint tid                      [[thread_index_in_threadgroup]],
			uint tg_size                  [[threads_per_threadgroup]],
			uint sg                       [[simdgroup_index_in_threadgroup]],
			uint lane                     [[thread_index_in_simdgroup]],
			uint n_sg                     [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;

	const ulong off = ulong(p.x_elem_offset) + ulong(tgid) * ulong(p.dim);
	device float *hr = hidden + off;
	device const float *pr = proj + off;
	device float *xr = x_norm + ulong(tgid) * ulong(p.dim);

	float ss = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size) {
		const float v = hr[i] + pr[i];
		hr[i] = v;
		ss = fma(v, v, ss);
	}

	threadgroup float tg_sum[32];
	const float inv = tg_inv_rms(ss, p.dim, p.eps, sg, lane, n_sg, tg_sum);
	for (uint i = tid; i < p.dim; i += tg_size)
		xr[i] = hr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

kernel void split_q_gate(device const float       *q_raw    [[buffer(0)]],
			 device float             *q_out    [[buffer(1)]],
			 device float             *gate_out [[buffer(2)]],
			 constant SplitQGateParams &p       [[buffer(3)]],
			 uint gid                           [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.n_heads * p.head_dim;
	if (gid >= total)
		return;

	const uint hd = p.head_dim;
	const uint head_idx = gid / hd;
	const uint d = gid % hd;
	const ulong src_base = ulong(head_idx) * ulong(2u * hd);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + hd + d];
}

inline void rope_apply_pair(device float       *vec,
			    uint                t,
			    uint                h,
			    uint                i,
			    uint                pos_t,
			    constant RopeParams &p)
{
	const uint half_r = p.rotary_dim >> 1;
	const float freq = 1.0f / pow(p.rope_theta, 2.0f * float(i) / float(p.rotary_dim));
	const float ang  = float(pos_t) * freq;
	const float c    = cos(ang);
	const float s    = sin(ang);

	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
	const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
	const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

kernel void rope_apply(device float       *vec [[buffer(0)]],
		       constant RopeParams &p  [[buffer(1)]],
		       uint gid                [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;
	rope_apply_pair(vec, t, h, i, p.pos + t, p);
}

kernel void rope_apply_batched(device float        *vec       [[buffer(0)]],
			       constant uint       *positions [[buffer(1)]],
			       constant RopeParams &p         [[buffer(2)]],
			       uint gid                       [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;
	rope_apply_pair(vec, t, h, i, positions[t], p);
}

struct QkNormRopeParams {
	uint  n_tokens;
	uint  n_heads;
	uint  n_kv_heads;
	uint  head_dim;
	uint  rotary_dim;
	uint  pos_base;
	float rope_theta;
	uint  rope_neox;
	uint  has_output_gate;
	uint  has_q_norm;
	uint  has_k_norm;
	float rms_eps;
};

inline void qk_norm_rope_impl(device const float        *q_in,
			      device float              *q_out,
			      device float              *gate_out,
			      device float              *k_buf,
			      device const float        *q_norm_w,
			      device const float        *k_norm_w,
			      constant QkNormRopeParams &p,
			      uint                       h,
			      uint                       t,
			      uint                       pos_t,
			      uint                       tid,
			      uint                       tg_size,
			      uint                       sg,
			      uint                       lane,
			      uint                       n_sg,
			      threadgroup float         *smem,
			      threadgroup float         *tg_sum)
{
	const uint hd = p.head_dim;
	const bool is_q = (h < p.n_heads);
	const bool has_gate = is_q && (p.has_output_gate != 0u);
	const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);

	const uint local_h = is_q ? h : (h - p.n_heads);
	const uint n_h_buf = is_q ? p.n_heads : p.n_kv_heads;
	const ulong dst_base = (ulong(t) * ulong(n_h_buf) + ulong(local_h)) * ulong(hd);

	float ss = 0.0f;
	if (is_q) {
		const ulong src_base = has_gate ? (dst_base * 2ul) : dst_base;
		for (uint i = tid; i < hd; i += tg_size) {
			const float v = q_in[src_base + i];
			smem[i] = v;
			if (has_gate)
				gate_out[dst_base + i] = q_in[src_base + hd + i];
			if (do_norm)
				ss = fma(v, v, ss);
		}
	} else {
		for (uint i = tid; i < hd; i += tg_size) {
			const float v = k_buf[dst_base + i];
			smem[i] = v;
			if (do_norm)
				ss = fma(v, v, ss);
		}
	}

	if (do_norm) {
		const float inv = tg_inv_rms(ss, hd, p.rms_eps, sg, lane, n_sg, tg_sum);
		device const float *nw = is_q ? q_norm_w : k_norm_w;
		for (uint i = tid; i < hd; i += tg_size)
			smem[i] = smem[i] * inv * nw[i];
	}

	if (p.rotary_dim >= 2u) {
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint half_r = p.rotary_dim >> 1;
		for (uint i = tid; i < half_r; i += tg_size) {
			const float freq = 1.0f / pow(p.rope_theta, 2.0f * float(i) / float(p.rotary_dim));
			const float ang  = float(pos_t) * freq;
			const float c    = cos(ang);
			const float s    = sin(ang);
			const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
			const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);
			const float x0   = smem[idx0];
			const float x1   = smem[idx1];
			smem[idx0] = x0 * c - x1 * s;
			smem[idx1] = x0 * s + x1 * c;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	device float *out_ptr = is_q ? (q_out + dst_base) : (k_buf + dst_base);
	for (uint i = tid; i < hd; i += tg_size)
		out_ptr[i] = smem[i];
}

kernel void qk_norm_rope(device const float        *q_in     [[buffer(0)]],
			 device float              *q_out    [[buffer(1)]],
			 device float              *gate_out [[buffer(2)]],
			 device float              *k_buf    [[buffer(3)]],
			 device const float        *q_norm_w [[buffer(4)]],
			 device const float        *k_norm_w [[buffer(5)]],
			 constant QkNormRopeParams &p        [[buffer(6)]],
			 uint2 tgid                          [[threadgroup_position_in_grid]],
			 uint tid                            [[thread_index_in_threadgroup]],
			 uint2 tg_size2                      [[threads_per_threadgroup]],
			 uint sg                             [[simdgroup_index_in_threadgroup]],
			 uint lane                           [[thread_index_in_simdgroup]],
			 uint n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (t >= p.n_tokens || h >= p.n_heads + p.n_kv_heads)
		return;
	threadgroup float smem[256];
	threadgroup float tg_sum[32];
	qk_norm_rope_impl(q_in, q_out, gate_out, k_buf, q_norm_w, k_norm_w, p,
			  h, t, p.pos_base + t, tid, tg_size2.x, sg, lane, n_sg, smem, tg_sum);
}

kernel void qk_norm_rope_batched(device const float        *q_in      [[buffer(0)]],
				 device float              *q_out     [[buffer(1)]],
				 device float              *gate_out  [[buffer(2)]],
				 device float              *k_buf     [[buffer(3)]],
				 device const float        *q_norm_w  [[buffer(4)]],
				 device const float        *k_norm_w  [[buffer(5)]],
				 constant uint             *positions [[buffer(6)]],
				 constant QkNormRopeParams &p         [[buffer(7)]],
				 uint2 tgid                           [[threadgroup_position_in_grid]],
				 uint tid                             [[thread_index_in_threadgroup]],
				 uint2 tg_size2                       [[threads_per_threadgroup]],
				 uint sg                              [[simdgroup_index_in_threadgroup]],
				 uint lane                            [[thread_index_in_simdgroup]],
				 uint n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (t >= p.n_tokens || h >= p.n_heads + p.n_kv_heads)
		return;
	threadgroup float smem[256];
	threadgroup float tg_sum[32];
	qk_norm_rope_impl(q_in, q_out, gate_out, k_buf, q_norm_w, k_norm_w, p,
			  h, t, positions[t], tid, tg_size2.x, sg, lane, n_sg, smem, tg_sum);
}

kernel void kv_cache_write(device const float    *k_in    [[buffer(0)]],
			   device const float    *v_in    [[buffer(1)]],
			   device half           *k_cache [[buffer(2)]],
			   device half           *v_cache [[buffer(3)]],
			   constant KvWriteParams &p      [[buffer(4)]],
			   uint gid                       [[thread_position_in_grid]])
{
	const uint stride = p.n_kv_heads * p.head_dim;
	const uint total  = p.n_tokens * stride;
	if (gid >= total)
		return;

	const uint t   = gid / stride;
	const uint rem = gid % stride;
	const ulong dst = ulong(p.pos + t) * ulong(stride) + ulong(rem);
	k_cache[dst] = half(k_in[gid]);
	v_cache[dst] = half(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 4b. Stage 2b.4 Paged KV (F16 / Q8_0 / Q4_0) writes                          */
/*     The row codecs (KV_TYPE_*, kv_pool_row_offset, kv_pack_group32,        */
/*     kv_load_elem) live in metal_common.metal and are shared with the       */
/*     Inkling 2 kernels.                                                     */
/* -------------------------------------------------------------------------- */

kernel void kv_cache_write_paged(device const float          *k_in         [[buffer(0)]],
				 device const float          *v_in         [[buffer(1)]],
				 device uchar                *k_pool       [[buffer(2)]],
				 device uchar                *v_pool       [[buffer(3)]],
				 device const uint           *block_tables [[buffer(4)]],
				 constant uint               *slot_ids     [[buffer(5)]],
				 constant uint               *positions    [[buffer(6)]],
				 constant KvWritePagedParams &p            [[buffer(7)]],
				 uint gid                                  [[thread_position_in_grid]])
{
	if (p.use_group32 != 0u) {
		const uint n_groups = p.head_dim >> 5;
		const uint stride_g = p.n_kv_heads * n_groups;
		const uint total    = p.n_tokens * stride_g;
		if (gid >= total)
			return;

		const uint tok = gid / stride_g;
		const uint rem = gid % stride_g;
		const uint kvh = rem / n_groups;
		const uint grp = rem % n_groups;
		const uint sid = (p.is_batched != 0u) ? slot_ids[tok] : p.slot_id;
		const uint pos = (p.is_batched != 0u) ? positions[tok] : (p.pos_base + tok);
		const uint phys = block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(pos >> 4)];
		const uint off_in_blk = pos & 15u;

		const ulong src_off = (ulong(tok) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim) +
				      ulong(grp) * 32ul;
		const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
		const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
		const ulong k_gstride = (p.kv_type_k == KV_TYPE_F16) ? 64ul
					: ((p.kv_type_k == KV_TYPE_Q8_0) ? 34ul : 18ul);
		const ulong v_gstride = (p.kv_type_v == KV_TYPE_F16) ? 64ul
					: ((p.kv_type_v == KV_TYPE_Q8_0) ? 34ul : 18ul);

		kv_pack_group32(p.kv_type_k, k_in + src_off, k_pool + k_row_off + ulong(grp) * k_gstride);
		kv_pack_group32(p.kv_type_v, v_in + src_off, v_pool + v_row_off + ulong(grp) * v_gstride);
		return;
	}

	/* F16-only element-per-thread fallback for head_dim % 32 != 0 */
	const uint stride_e = p.n_kv_heads * p.head_dim;
	const uint total    = p.n_tokens * stride_e;
	if (gid >= total)
		return;

	const uint tok = gid / stride_e;
	const uint rem = gid % stride_e;
	const uint kvh = rem / p.head_dim;
	const uint d   = rem % p.head_dim;
	const uint sid = (p.is_batched != 0u) ? slot_ids[tok] : p.slot_id;
	const uint pos = (p.is_batched != 0u) ? positions[tok] : (p.pos_base + tok);
	const uint phys = block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(pos >> 4)];
	const uint off_in_blk = pos & 15u;

	const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
	const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
	((device half *)(k_pool + k_row_off))[d] = half(k_in[gid]);
	((device half *)(v_pool + v_row_off))[d] = half(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1) threadgroups, 128 threads (4 simdgroups)   */
/*    Dynamic threadgroup(0): 4 * head_dim * sizeof(float)                    */
/* -------------------------------------------------------------------------- */

inline void gqa_attention_core(device const float *q,
			       device const half  *k_slot,
			       device const half  *v_slot,
			       device const float *gate,
			       device float       *out,
			       threadgroup float  *tg_o,
			       threadgroup float  *tg_m,
			       threadgroup float  *tg_l,
			       uint h,
			       uint t,
			       uint seq_len,
			       uint n_heads,
			       uint n_kv_heads,
			       uint hd,
			       uint has_output_gate,
			       float scale,
			       uint tid,
			       uint tg_size,
			       uint sg,
			       uint lane,
			       uint n_sg)
{
	const uint gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base    = (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(hd);
	const ulong kv_stride = ulong(n_kv_heads) * ulong(hd);
	const ulong kvh_off   = ulong(kvh) * ulong(hd);
	device const float *qh = q + q_base;

	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint s = sg; s < seq_len; s += n_sg) {
		device const half *ks = k_slot + ulong(s) * kv_stride + kvh_off;
		device const half *vs = v_slot + ulong(s) * kv_stride + kvh_off;

		float d_acc = 0.0f;
		for (uint i = lane; i < hd; i += 32u)
			d_acc = fma(qh[i], float(ks[i]), d_acc);
		const float sc = simd_sum(d_acc) * scale;

		const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
		const float w     = exp(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = fma(w, float(vs[i]), my_o[i] * alpha);
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

kernel void gqa_attention(device const float *q       [[buffer(0)]],
			  device const half  *k_cache [[buffer(1)]],
			  device const half  *v_cache [[buffer(2)]],
			  device const float *gate    [[buffer(3)]],
			  device float       *out     [[buffer(4)]],
			  constant AttnParams &p      [[buffer(5)]],
			  threadgroup float  *tg_o    [[threadgroup(0)]],
			  uint2 tgid                  [[threadgroup_position_in_grid]],
			  uint  tid                   [[thread_index_in_threadgroup]],
			  uint2 tg_size2              [[threads_per_threadgroup]],
			  uint  sg                    [[simdgroup_index_in_threadgroup]],
			  uint  lane                  [[thread_index_in_simdgroup]],
			  uint  n_sg                  [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_attention_core(q, k_cache, v_cache, gate, out, tg_o, tg_m, tg_l,
			   h, t, p.pos + t + 1u, p.n_heads, p.n_kv_heads, p.head_dim,
			   p.has_output_gate, p.scale, tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

/* -------------------------------------------------------------------------- */
/* 5b. Stage 2b.4 Paged GQA Attention & 2-Pass Split-K FlashDecoding          */
/* -------------------------------------------------------------------------- */

inline void gqa_paged_block_range_accum(device const float   *qh,
					device const uchar   *k_pool,
					device const uchar   *v_pool,
					device const uint    *bt,
					threadgroup float    *tg_o,
					threadgroup float    *tg_m,
					threadgroup float    *tg_l,
					uint                  kvh,
					uint                  seq_len,
					uint                  b0,
					uint                  b1,
					uint                  n_kv_heads,
					uint                  hd,
					uint                  kv_type_k,
					uint                  kv_type_v,
					uint                  k_row_bytes,
					uint                  v_row_bytes,
					float                 scale,
					uint                  sg,
					uint                  lane,
					uint                  n_sg)
{
	threadgroup float *my_o = tg_o + sg * hd;
	float m_sg = 0.0f;
	float l_sg = 0.0f;
	const ulong k_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(k_row_bytes);
	const ulong v_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(v_row_bytes);

	if (hd <= 256u && (hd & 3u) == 0u) {
		const uint d0 = lane * 4u;
		const uint d1 = 128u + lane * 4u;
		const bool has0 = (d0 < hd);
		const bool has1 = (d1 < hd);
		float4 q_reg[2];
		float4 o_reg[2];
		q_reg[0] = has0 ? *(device const float4 *)(qh + d0) : float4(0.0f);
		q_reg[1] = has1 ? *(device const float4 *)(qh + d1) : float4(0.0f);
		o_reg[0] = float4(0.0f);
		o_reg[1] = float4(0.0f);

		for (uint b = b0; b < b1; b++) {
			const uint phys = bt[b];
			const uint blk_start = b << 4;
			const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
			const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
			device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
			device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

			for (uint off = sg; off < blk_len; off += n_sg) {
				device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
				device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

				float d_acc = 0.0f;
				if (kv_type_k == KV_TYPE_F16) {
					if (has0) {
						const float4 k0 = float4(*(device const half4 *)(ks + ulong(d0) * 2ul));
						d_acc = fma(q_reg[0].x, k0.x, fma(q_reg[0].y, k0.y, fma(q_reg[0].z, k0.z, fma(q_reg[0].w, k0.w, d_acc))));
					}
					if (has1) {
						const float4 k1 = float4(*(device const half4 *)(ks + ulong(d1) * 2ul));
						d_acc = fma(q_reg[1].x, k1.x, fma(q_reg[1].y, k1.y, fma(q_reg[1].z, k1.z, fma(q_reg[1].w, k1.w, d_acc))));
					}
				} else if (kv_type_k == KV_TYPE_Q8_0) {
					if (has0) {
						const float4 k0 = kv_load4(KV_TYPE_Q8_0, ks, d0);
						d_acc = fma(q_reg[0].x, k0.x, fma(q_reg[0].y, k0.y, fma(q_reg[0].z, k0.z, fma(q_reg[0].w, k0.w, d_acc))));
					}
					if (has1) {
						const float4 k1 = kv_load4(KV_TYPE_Q8_0, ks, d1);
						d_acc = fma(q_reg[1].x, k1.x, fma(q_reg[1].y, k1.y, fma(q_reg[1].z, k1.z, fma(q_reg[1].w, k1.w, d_acc))));
					}
				} else {
					if (has0) {
						const float4 k0 = kv_load4(KV_TYPE_Q4_0, ks, d0);
						d_acc = fma(q_reg[0].x, k0.x, fma(q_reg[0].y, k0.y, fma(q_reg[0].z, k0.z, fma(q_reg[0].w, k0.w, d_acc))));
					}
					if (has1) {
						const float4 k1 = kv_load4(KV_TYPE_Q4_0, ks, d1);
						d_acc = fma(q_reg[1].x, k1.x, fma(q_reg[1].y, k1.y, fma(q_reg[1].z, k1.z, fma(q_reg[1].w, k1.w, d_acc))));
					}
				}
				const float sc = simd_sum(d_acc) * scale;

				const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
				const float w     = exp(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				if (kv_type_v == KV_TYPE_F16) {
					if (has0)
						o_reg[0] = fma(float4(w), float4(*(device const half4 *)(vs + ulong(d0) * 2ul)), o_reg[0] * alpha);
					if (has1)
						o_reg[1] = fma(float4(w), float4(*(device const half4 *)(vs + ulong(d1) * 2ul)), o_reg[1] * alpha);
				} else if (kv_type_v == KV_TYPE_Q8_0) {
					if (has0)
						o_reg[0] = fma(float4(w), kv_load4(KV_TYPE_Q8_0, vs, d0), o_reg[0] * alpha);
					if (has1)
						o_reg[1] = fma(float4(w), kv_load4(KV_TYPE_Q8_0, vs, d1), o_reg[1] * alpha);
				} else {
					if (has0)
						o_reg[0] = fma(float4(w), kv_load4(KV_TYPE_Q4_0, vs, d0), o_reg[0] * alpha);
					if (has1)
						o_reg[1] = fma(float4(w), kv_load4(KV_TYPE_Q4_0, vs, d1), o_reg[1] * alpha);
				}
			}
		}

		if (has0) {
			my_o[d0 + 0u] = o_reg[0].x;
			my_o[d0 + 1u] = o_reg[0].y;
			my_o[d0 + 2u] = o_reg[0].z;
			my_o[d0 + 3u] = o_reg[0].w;
		}
		if (has1) {
			my_o[d1 + 0u] = o_reg[1].x;
			my_o[d1 + 1u] = o_reg[1].y;
			my_o[d1 + 2u] = o_reg[1].z;
			my_o[d1 + 3u] = o_reg[1].w;
		}
	} else if (hd <= 256u) {
		float q_reg[8];
		float o_reg[8];
		#pragma unroll
		for (uint k = 0u; k < 8u; k++) {
			const uint i = lane + k * 32u;
			q_reg[k] = (i < hd) ? qh[i] : 0.0f;
			o_reg[k] = 0.0f;
		}

		for (uint b = b0; b < b1; b++) {
			const uint phys = bt[b];
			const uint blk_start = b << 4;
			const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
			const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
			device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
			device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

			for (uint off = sg; off < blk_len; off += n_sg) {
				device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
				device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

				float d_acc = 0.0f;
				if (kv_type_k == KV_TYPE_F16) {
					device const half *kh = (device const half *)ks;
					#pragma unroll
					for (uint k = 0u; k < 8u; k++) {
						const uint i = lane + k * 32u;
						if (i < hd)
							d_acc = fma(q_reg[k], float(kh[i]), d_acc);
					}
				} else {
					#pragma unroll
					for (uint k = 0u; k < 8u; k++) {
						const uint i = lane + k * 32u;
						if (i < hd)
							d_acc = fma(q_reg[k], kv_load_elem(kv_type_k, ks, i), d_acc);
					}
				}
				const float sc = simd_sum(d_acc) * scale;

				const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
				const float w     = exp(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				if (kv_type_v == KV_TYPE_F16) {
					device const half *vh = (device const half *)vs;
					#pragma unroll
					for (uint k = 0u; k < 8u; k++) {
						const uint i = lane + k * 32u;
						if (i < hd)
							o_reg[k] = fma(w, float(vh[i]), o_reg[k] * alpha);
					}
				} else {
					#pragma unroll
					for (uint k = 0u; k < 8u; k++) {
						const uint i = lane + k * 32u;
						if (i < hd)
							o_reg[k] = fma(w, kv_load_elem(kv_type_v, vs, i), o_reg[k] * alpha);
					}
				}
			}
		}

		#pragma unroll
		for (uint k = 0u; k < 8u; k++) {
			const uint i = lane + k * 32u;
			if (i < hd)
				my_o[i] = o_reg[k];
		}
	} else {
		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = 0.0f;

		for (uint b = b0; b < b1; b++) {
			const uint phys = bt[b];
			const uint blk_start = b << 4;
			const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
			const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
			device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
			device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

			for (uint off = sg; off < blk_len; off += n_sg) {
				device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
				device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

				float d_acc = 0.0f;
				if (kv_type_k == KV_TYPE_F16) {
					device const half *kh = (device const half *)ks;
					for (uint i = lane; i < hd; i += 32u)
						d_acc = fma(qh[i], float(kh[i]), d_acc);
				} else if (kv_type_k == KV_TYPE_Q8_0) {
					for (uint i = lane; i < hd; i += 32u)
						d_acc = fma(qh[i], kv_load_elem(KV_TYPE_Q8_0, ks, i), d_acc);
				} else {
					for (uint i = lane; i < hd; i += 32u)
						d_acc = fma(qh[i], kv_load_elem(KV_TYPE_Q4_0, ks, i), d_acc);
				}
				const float sc = simd_sum(d_acc) * scale;

				const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
				const float w     = exp(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				if (kv_type_v == KV_TYPE_F16) {
					device const half *vh = (device const half *)vs;
					for (uint i = lane; i < hd; i += 32u)
						my_o[i] = fma(w, float(vh[i]), my_o[i] * alpha);
				} else if (kv_type_v == KV_TYPE_Q8_0) {
					for (uint i = lane; i < hd; i += 32u)
						my_o[i] = fma(w, kv_load_elem(KV_TYPE_Q8_0, vs, i), my_o[i] * alpha);
				} else {
					for (uint i = lane; i < hd; i += 32u)
						my_o[i] = fma(w, kv_load_elem(KV_TYPE_Q4_0, vs, i), my_o[i] * alpha);
				}
			}
		}
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gqa_attention_paged(device const float      *q            [[buffer(0)]],
				device const uchar      *k_pool       [[buffer(1)]],
				device const uchar      *v_pool       [[buffer(2)]],
				device const float      *gate         [[buffer(3)]],
				device float            *out          [[buffer(4)]],
				device const uint       *block_tables [[buffer(5)]],
				constant uint           *slot_ids     [[buffer(6)]],
				constant uint           *positions    [[buffer(7)]],
				constant AttnPagedParams &p           [[buffer(8)]],
				threadgroup float       *tg_o         [[threadgroup(0)]],
				uint2 tgid                            [[threadgroup_position_in_grid]],
				uint  tid                             [[thread_index_in_threadgroup]],
				uint2 tg_size2                        [[threads_per_threadgroup]],
				uint  sg                              [[simdgroup_index_in_threadgroup]],
				uint  lane                            [[thread_index_in_simdgroup]],
				uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint hd        = p.head_dim;
	const uint sid       = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len   = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint total_blks = (seq_len + 15u) >> 4;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_paged_block_range_accum(qh, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
				    kvh, seq_len, 0u, total_blks,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale,
				    sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			const float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (p.has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + ulong(i)]);
		out[q_base + ulong(i)] = val;
	}
}

kernel void gqa_attention_paged_splitk(device const float      *q            [[buffer(0)]],
				       device const uchar      *k_pool       [[buffer(1)]],
				       device const uchar      *v_pool       [[buffer(2)]],
				       device const uint       *block_tables [[buffer(3)]],
				       constant uint           *slot_ids     [[buffer(4)]],
				       constant uint           *positions    [[buffer(5)]],
				       device float            *o_out        [[buffer(6)]],
				       device float2           *ml_out       [[buffer(7)]],
				       constant AttnPagedParams &p           [[buffer(8)]],
				       threadgroup float       *tg_o         [[threadgroup(0)]],
				       uint3 tgid                            [[threadgroup_position_in_grid]],
				       uint  tid                             [[thread_index_in_threadgroup]],
				       uint3 tg_size3                        [[threads_per_threadgroup]],
				       uint  sg                              [[simdgroup_index_in_threadgroup]],
				       uint  lane                            [[thread_index_in_simdgroup]],
				       uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h     = tgid.x;
	const uint t     = tgid.y;
	const uint split = tgid.z;
	if (h >= p.n_heads || t >= p.n_items || split >= p.n_splits)
		return;

	const uint sid     = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint total_blks     = (seq_len + 15u) >> 4;
	const uint blks_per_split = (total_blks + p.n_splits - 1u) / p.n_splits;
	const uint b0             = split * blks_per_split;
	const ulong split_idx     = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) + ulong(split);

	if (b0 >= total_blks) {
		if (tid == 0u)
			ml_out[split_idx] = float2(-INFINITY, 0.0f);
		return;
	}

	const uint b1        = min(total_blks, b0 + blks_per_split);
	const uint tg_size   = tg_size3.x * tg_size3.y * tg_size3.z;
	const uint hd        = p.head_dim;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_paged_block_range_accum(qh, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
				    kvh, seq_len, b0, b1,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale,
				    sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			const float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}

	if (tid == 0u)
		ml_out[split_idx] = float2(have_m ? m_global : -INFINITY, l_global);

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	device float *o_dst = o_out + split_idx * ulong(hd);
	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

kernel void gqa_splitk_reduce(device const float             *o_in  [[buffer(0)]],
			      device const float2            *ml_in [[buffer(1)]],
			      device const float             *gate  [[buffer(2)]],
			      device float                   *out   [[buffer(3)]],
			      constant AttnSplitKReduceParams &p    [[buffer(4)]],
			      uint2 tgid                            [[threadgroup_position_in_grid]],
			      uint  tid                             [[thread_index_in_threadgroup]],
			      uint2 tg_size2                        [[threads_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items || p.n_splits == 0u || p.n_splits > 32u)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint n_splits  = p.n_splits;
	const uint hd        = p.head_dim;
	const ulong head_idx = ulong(t) * ulong(p.n_heads) + ulong(h);
	const ulong ml_base  = head_idx * ulong(n_splits);

	threadgroup float2 sh_ml[32];
	if (tid < n_splits)
		sh_ml[tid] = ml_in[ml_base + ulong(tid)];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint s = 0u; s < n_splits; s++) {
		if (sh_ml[s].y > 0.0f) {
			m_global = have_m ? max(m_global, sh_ml[s].x) : sh_ml[s].x;
			have_m = true;
		}
	}

	float w_s[32];
	float l_sum = 0.0f;
	for (uint s = 0u; s < n_splits; s++) {
		if (sh_ml[s].y > 0.0f) {
			const float w = sh_ml[s].y * exp(sh_ml[s].x - m_global);
			w_s[s] = w;
			l_sum += w;
		} else {
			w_s[s] = 0.0f;
		}
	}
	const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	const ulong q_base = head_idx * ulong(hd);

	for (uint d = tid; d < hd; d += tg_size) {
		float acc = 0.0f;
		for (uint s = 0u; s < n_splits; s++) {
			if (w_s[s] > 0.0f) {
				const ulong o_off = (ml_base + ulong(s)) * ulong(hd) + ulong(d);
				acc = fma(o_in[o_off], w_s[s], acc);
			}
		}
		float val = acc * inv_l;
		if (p.has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + ulong(d)]);
		out[q_base + ulong(d)] = val;
	}
}

template <uint G_MAX, bool HAS_HI>
inline void gqa_paged_block_range_accum_gqa(device const float   *q,
					    device const uchar   *k_pool,
					    device const uchar   *v_pool,
					    device const uint    *bt,
					    threadgroup float    *tg_o,
					    threadgroup float     tg_m[4][8],
					    threadgroup float     tg_l[4][8],
					    uint                  kvh,
					    uint                  h0,
					    uint                  g_count,
					    uint                  seq_len,
					    uint                  b0,
					    uint                  b1,
					    uint                  n_heads,
					    uint                  n_kv_heads,
					    uint                  hd,
					    uint                  kv_type_k,
					    uint                  kv_type_v,
					    uint                  k_row_bytes,
					    uint                  v_row_bytes,
					    float                 scale,
					    uint                  t,
					    uint                  sg,
					    uint                  lane,
					    uint                  n_sg)
{
	const uint d0   = lane * 4u;
	const uint d1   = 128u + lane * 4u;
	const bool has0 = (d0 < hd);
	const bool has1 = HAS_HI && (d1 < hd);

	float4 q0[G_MAX];
	float4 q1[HAS_HI ? G_MAX : 1u];
	float4 o0[G_MAX];
	float4 o1[HAS_HI ? G_MAX : 1u];
	float  m_sg[G_MAX];
	float  l_sg[G_MAX];

	#pragma unroll
	for (uint g = 0u; g < G_MAX; g++) {
		o0[g] = float4(0.0f);
		if (HAS_HI)
			o1[g] = float4(0.0f);
		m_sg[g] = 0.0f;
		l_sg[g] = 0.0f;
		if (g < g_count) {
			const ulong q_base_g = (ulong(t) * ulong(n_heads) + ulong(h0 + g)) * ulong(hd);
			device const float *qg = q + q_base_g;
			q0[g] = has0 ? *(device const float4 *)(qg + d0) : float4(0.0f);
			if (HAS_HI)
				q1[g] = has1 ? *(device const float4 *)(qg + d1) : float4(0.0f);
		} else {
			q0[g] = float4(0.0f);
			if (HAS_HI)
				q1[g] = float4(0.0f);
		}
	}

	const ulong k_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(k_row_bytes);
	const ulong v_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(v_row_bytes);

	for (uint b = b0; b < b1; b++) {
		const uint phys = bt[b];
		const uint blk_start = b << 4;
		const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
		const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
		device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
		device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

		for (uint off = sg; off < blk_len; off += n_sg) {
			device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
			device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

			float4 k0 = float4(0.0f);
			float4 k1 = float4(0.0f);
			if (kv_type_k == KV_TYPE_F16) {
				if (has0)
					k0 = float4(*(device const half4 *)(ks + ulong(d0) * 2ul));
				if (HAS_HI && has1)
					k1 = float4(*(device const half4 *)(ks + ulong(d1) * 2ul));
			} else if (kv_type_k == KV_TYPE_Q8_0) {
				if (has0)
					k0 = kv_load4(KV_TYPE_Q8_0, ks, d0);
				if (HAS_HI && has1)
					k1 = kv_load4(KV_TYPE_Q8_0, ks, d1);
			} else {
				if (has0)
					k0 = kv_load4(KV_TYPE_Q4_0, ks, d0);
				if (HAS_HI && has1)
					k1 = kv_load4(KV_TYPE_Q4_0, ks, d1);
			}

			float alpha[G_MAX];
			float w[G_MAX];
			#pragma unroll
			for (uint g = 0u; g < G_MAX; g++) {
				if (g < g_count) {
					float d_acc = fma(q0[g].x, k0.x, fma(q0[g].y, k0.y, fma(q0[g].z, k0.z, fma(q0[g].w, k0.w, 0.0f))));
					if (HAS_HI)
						d_acc = fma(q1[g].x, k1.x, fma(q1[g].y, k1.y, fma(q1[g].z, k1.z, fma(q1[g].w, k1.w, d_acc))));
					const float sc    = simd_sum(d_acc) * scale;
					const float m_new = (l_sg[g] > 0.0f) ? max(m_sg[g], sc) : sc;
					alpha[g] = (l_sg[g] > 0.0f) ? exp(m_sg[g] - m_new) : 0.0f;
					w[g]     = exp(sc - m_new);
					l_sg[g]  = l_sg[g] * alpha[g] + w[g];
					m_sg[g]  = m_new;
				} else {
					alpha[g] = 0.0f;
					w[g]     = 0.0f;
				}
			}

			float4 v0 = float4(0.0f);
			float4 v1 = float4(0.0f);
			if (kv_type_v == KV_TYPE_F16) {
				if (has0)
					v0 = float4(*(device const half4 *)(vs + ulong(d0) * 2ul));
				if (HAS_HI && has1)
					v1 = float4(*(device const half4 *)(vs + ulong(d1) * 2ul));
			} else if (kv_type_v == KV_TYPE_Q8_0) {
				if (has0)
					v0 = kv_load4(KV_TYPE_Q8_0, vs, d0);
				if (HAS_HI && has1)
					v1 = kv_load4(KV_TYPE_Q8_0, vs, d1);
			} else {
				if (has0)
					v0 = kv_load4(KV_TYPE_Q4_0, vs, d0);
				if (HAS_HI && has1)
					v1 = kv_load4(KV_TYPE_Q4_0, vs, d1);
			}

			#pragma unroll
			for (uint g = 0u; g < G_MAX; g++) {
				if (g < g_count) {
					o0[g] = fma(float4(w[g]), v0, o0[g] * alpha[g]);
					if (HAS_HI)
						o1[g] = fma(float4(w[g]), v1, o1[g] * alpha[g]);
				}
			}
		}
	}

	#pragma unroll
	for (uint g = 0u; g < G_MAX; g++) {
		if (g < g_count) {
			threadgroup float *my_o = tg_o + (g * n_sg + sg) * hd;
			if (has0) {
				my_o[d0 + 0u] = o0[g].x;
				my_o[d0 + 1u] = o0[g].y;
				my_o[d0 + 2u] = o0[g].z;
				my_o[d0 + 3u] = o0[g].w;
			}
			if (HAS_HI && has1) {
				my_o[d1 + 0u] = o1[g].x;
				my_o[d1 + 1u] = o1[g].y;
				my_o[d1 + 2u] = o1[g].z;
				my_o[d1 + 3u] = o1[g].w;
			}
			if (lane == 0u) {
				tg_m[g][sg] = m_sg[g];
				tg_l[g][sg] = l_sg[g];
			}
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gqa_attention_paged_gqa(device const float      *q            [[buffer(0)]],
				    device const uchar      *k_pool       [[buffer(1)]],
				    device const uchar      *v_pool       [[buffer(2)]],
				    device const float      *gate         [[buffer(3)]],
				    device float            *out          [[buffer(4)]],
				    device const uint       *block_tables [[buffer(5)]],
				    constant uint           *slot_ids     [[buffer(6)]],
				    constant uint           *positions    [[buffer(7)]],
				    constant AttnPagedParams &p           [[buffer(8)]],
				    threadgroup float       *tg_o         [[threadgroup(0)]],
				    uint2 tgid                            [[threadgroup_position_in_grid]],
				    uint  tid                             [[thread_index_in_threadgroup]],
				    uint2 tg_size2                        [[threads_per_threadgroup]],
				    uint  sg                              [[simdgroup_index_in_threadgroup]],
				    uint  lane                            [[thread_index_in_simdgroup]],
				    uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint hd = p.head_dim;
	const uint t  = tgid.y;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint g_tile    = (hd <= 128u) ? 4u : 2u;
	const uint g_per_kv  = (gqa_ratio + g_tile - 1u) / g_tile;
	const uint kvh       = tgid.x / g_per_kv;
	const uint g_grp     = tgid.x % g_per_kv;
	if (kvh >= p.n_kv_heads || t >= p.n_items)
		return;

	const uint g_base  = g_grp * g_tile;
	const uint h0      = kvh * gqa_ratio + g_base;
	if (h0 >= p.n_heads || g_base >= gqa_ratio)
		return;
	const uint g_count = min(g_tile, min(gqa_ratio - g_base, p.n_heads - h0));

	const uint tg_size    = tg_size2.x * tg_size2.y;
	const uint sid        = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len    = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint total_blks = (seq_len + 15u) >> 4;
	device const uint *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	threadgroup float tg_m[4][8];
	threadgroup float tg_l[4][8];
	if (hd <= 128u) {
		gqa_paged_block_range_accum_gqa<4u, false>(q, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
							   kvh, h0, g_count, seq_len, 0u, total_blks,
							   p.n_heads, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
							   p.k_row_bytes, p.v_row_bytes, p.scale, t, sg, lane, n_sg);
	} else {
		gqa_paged_block_range_accum_gqa<2u, true>(q, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
							  kvh, h0, g_count, seq_len, 0u, total_blks,
							  p.n_heads, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
							  p.k_row_bytes, p.v_row_bytes, p.scale, t, sg, lane, n_sg);
	}

	for (uint g = 0u; g < g_count; g++) {
		bool  have_m   = false;
		float m_global = 0.0f;
		for (uint k = 0u; k < n_sg; k++) {
			if (tg_l[g][k] > 0.0f) {
				m_global = have_m ? max(m_global, tg_m[g][k]) : tg_m[g][k];
				have_m = true;
			}
		}

		float l_global = 0.0f;
		float sg_scale[8];
		for (uint k = 0u; k < n_sg; k++) {
			if (tg_l[g][k] > 0.0f) {
				const float w = exp(tg_m[g][k] - m_global);
				sg_scale[k] = w;
				l_global += tg_l[g][k] * w;
			} else {
				sg_scale[k] = 0.0f;
			}
		}
		const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
		const ulong q_base_g = (ulong(t) * ulong(p.n_heads) + ulong(h0 + g)) * ulong(hd);

		for (uint i = tid; i < hd; i += tg_size) {
			float acc = 0.0f;
			for (uint k = 0u; k < n_sg; k++)
				acc = fma(tg_o[(g * n_sg + k) * hd + i], sg_scale[k], acc);
			float val = acc * inv_l;
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base_g + ulong(i)]);
			out[q_base_g + ulong(i)] = val;
		}
	}
}

kernel void gqa_attention_paged_gqa_splitk(device const float      *q            [[buffer(0)]],
					   device const uchar      *k_pool       [[buffer(1)]],
					   device const uchar      *v_pool       [[buffer(2)]],
					   device const uint       *block_tables [[buffer(3)]],
					   constant uint           *slot_ids     [[buffer(4)]],
					   constant uint           *positions    [[buffer(5)]],
					   device float            *o_out        [[buffer(6)]],
					   device float2           *ml_out       [[buffer(7)]],
					   constant AttnPagedParams &p           [[buffer(8)]],
					   threadgroup float       *tg_o         [[threadgroup(0)]],
					   uint3 tgid                            [[threadgroup_position_in_grid]],
					   uint  tid                             [[thread_index_in_threadgroup]],
					   uint3 tg_size3                        [[threads_per_threadgroup]],
					   uint  sg                              [[simdgroup_index_in_threadgroup]],
					   uint  lane                            [[thread_index_in_simdgroup]],
					   uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint hd        = p.head_dim;
	const uint t         = tgid.y;
	const uint split     = tgid.z;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint g_tile    = (hd <= 128u) ? 4u : 2u;
	const uint g_per_kv  = (gqa_ratio + g_tile - 1u) / g_tile;
	const uint kvh       = tgid.x / g_per_kv;
	const uint g_grp     = tgid.x % g_per_kv;
	if (kvh >= p.n_kv_heads || t >= p.n_items || split >= p.n_splits)
		return;

	const uint g_base  = g_grp * g_tile;
	const uint h0      = kvh * gqa_ratio + g_base;
	if (h0 >= p.n_heads || g_base >= gqa_ratio)
		return;
	const uint g_count = min(g_tile, min(gqa_ratio - g_base, p.n_heads - h0));

	const uint sid            = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len        = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint total_blks     = (seq_len + 15u) >> 4;
	const uint blks_per_split = (total_blks + p.n_splits - 1u) / p.n_splits;
	const uint b0             = split * blks_per_split;

	if (b0 >= total_blks) {
		if (tid < g_count) {
			const ulong split_idx = (ulong(t) * ulong(p.n_heads) + ulong(h0 + tid)) * ulong(p.n_splits) + ulong(split);
			ml_out[split_idx] = float2(-INFINITY, 0.0f);
		}
		return;
	}

	const uint b1      = min(total_blks, b0 + blks_per_split);
	const uint tg_size = tg_size3.x * tg_size3.y * tg_size3.z;
	device const uint *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	threadgroup float tg_m[4][8];
	threadgroup float tg_l[4][8];
	if (hd <= 128u) {
		gqa_paged_block_range_accum_gqa<4u, false>(q, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
							   kvh, h0, g_count, seq_len, b0, b1,
							   p.n_heads, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
							   p.k_row_bytes, p.v_row_bytes, p.scale, t, sg, lane, n_sg);
	} else {
		gqa_paged_block_range_accum_gqa<2u, true>(q, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
							  kvh, h0, g_count, seq_len, b0, b1,
							  p.n_heads, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
							  p.k_row_bytes, p.v_row_bytes, p.scale, t, sg, lane, n_sg);
	}

	for (uint g = 0u; g < g_count; g++) {
		bool  have_m   = false;
		float m_global = -INFINITY;
		for (uint k = 0u; k < n_sg; k++) {
			if (tg_l[g][k] > 0.0f) {
				m_global = have_m ? max(m_global, tg_m[g][k]) : tg_m[g][k];
				have_m = true;
			}
		}

		float l_global = 0.0f;
		float sg_scale[8];
		for (uint k = 0u; k < n_sg; k++) {
			if (tg_l[g][k] > 0.0f) {
				const float w = exp(tg_m[g][k] - m_global);
				sg_scale[k] = w;
				l_global += tg_l[g][k] * w;
			} else {
				sg_scale[k] = 0.0f;
			}
		}

		const ulong split_idx = (ulong(t) * ulong(p.n_heads) + ulong(h0 + g)) * ulong(p.n_splits) + ulong(split);
		if (tid == 0u)
			ml_out[split_idx] = float2(have_m ? m_global : -INFINITY, l_global);

		const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
		device float *o_dst = o_out + split_idx * ulong(hd);
		for (uint i = tid; i < hd; i += tg_size) {
			float acc = 0.0f;
			for (uint k = 0u; k < n_sg; k++)
				acc = fma(tg_o[(g * n_sg + k) * hd + i], sg_scale[k], acc);
			o_dst[i] = acc * inv_l;
		}
	}
}


#include "metal_flash_attn.metal"
#include "mla_ops.metal"
#include "glm5_ops.metal"

/* -------------------------------------------------------------------------- */
/* 6 & 7. swiglu_mul, add_residual, zero_f32, concat_2d                       */
/* -------------------------------------------------------------------------- */

kernel void swiglu_mul(device const float *gate [[buffer(0)]],
		       device const float *up   [[buffer(1)]],
		       device float       *out  [[buffer(2)]],
		       constant ElemParams &p   [[buffer(3)]],
		       uint gid                 [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

kernel void add_residual(device float       *h [[buffer(0)]],
			 device const float *x [[buffer(1)]],
			 constant ElemParams &p [[buffer(2)]],
			 uint gid               [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	h[gid] += x[gid];
}

kernel void zero_f32(device float       *dst [[buffer(0)]],
		     constant ElemParams &p  [[buffer(1)]],
		     uint gid                [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = 0.0f;
}

kernel void concat_2d(device const float      *a   [[buffer(0)]],
		      device const float      *b   [[buffer(1)]],
		      device float            *out [[buffer(2)]],
		      constant Concat2dParams &p   [[buffer(3)]],
		      uint gid                     [[thread_position_in_grid]])
{
	const uint row_w = p.dim_a + p.dim_b;
	const uint total = p.n_tokens * row_w;
	if (gid >= total)
		return;
	const uint t = gid / row_w;
	const uint c = gid % row_w;
	if (c < p.dim_a)
		out[gid] = a[ulong(t) * ulong(p.dim_a) + ulong(c)];
	else
		out[gid] = b[ulong(t) * ulong(p.dim_b) + ulong(c - p.dim_a)];
}

/* -------------------------------------------------------------------------- */
/* 8. Gated DeltaNet: Conv1d + Recurrence + History                           */
/* -------------------------------------------------------------------------- */

inline float deltanet_conv1d_step_general(device float       *cs,
					  device const float *wc,
					  float               x_cur,
					  uint                conv_hist)
{
	if (conv_hist == 0u)
		return silu_f32(x_cur * wc[0]);
	float acc = 0.0f;
	for (uint m = 0u; m < conv_hist; m++)
		acc = fma(cs[m], wc[m], acc);
	acc = fma(x_cur, wc[conv_hist], acc);
	for (uint m = 0u; m + 1u < conv_hist; m++)
		cs[m] = cs[m + 1u];
	cs[conv_hist - 1u] = x_cur;
	return silu_f32(acc);
}

kernel void deltanet_conv1d_silu(device const float  *qkv_in     [[buffer(0)]],
				 device const float  *conv_w     [[buffer(1)]],
				 device float        *conv_state [[buffer(2)]],
				 device float        *qkv_out    [[buffer(3)]],
				 constant Conv1dParams &p        [[buffer(4)]],
				 device float        *hist_conv  [[buffer(5)]],
				 uint c                          [[thread_position_in_grid]])
{
	if (c >= p.qkv_dim)
		return;

	const uint conv_k    = p.conv_k;
	const uint conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.qkv_dim) * ulong(conv_hist);
	device const float *wc = conv_w + ulong(c) * ulong(conv_k);

	if (conv_k == 4u) {
		device float *cs = conv_state + ulong(c) * 3ul;
		float s0 = cs[0];
		float s1 = cs[1];
		float s2 = cs[2];
		const float w0 = wc[0];
		const float w1 = wc[1];
		const float w2 = wc[2];
		const float w3 = wc[3];

		for (uint t = 0u; t < p.n_tokens; t++) {
			const ulong idx = ulong(t) * ulong(p.qkv_dim) + ulong(c);
			const float x_cur = qkv_in[idx];
			const float acc = fma(x_cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * 3ul;
				hs[0] = s0;
				hs[1] = s1;
				hs[2] = s2;
			}
		}
		cs[0] = s0;
		cs[1] = s1;
		cs[2] = s2;
		return;
	}

	device float *cs = conv_state + ulong(c) * ulong(conv_hist);
	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx = ulong(t) * ulong(p.qkv_dim) + ulong(c);
		qkv_out[idx] = deltanet_conv1d_step_general(cs, wc, qkv_in[idx], conv_hist);
		if (conv_hist > 0u) {
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * ulong(conv_hist);
				for (uint m = 0u; m < conv_hist; m++)
					hs[m] = cs[m];
			}
		}
	}
}

kernel void deltanet_conv1d_silu_batched(device const float    *qkv_in     [[buffer(0)]],
					 device const float    *conv_w     [[buffer(1)]],
					 device float          *conv_state [[buffer(2)]],
					 device float          *qkv_out    [[buffer(3)]],
					 constant Conv1dParams &p          [[buffer(4)]],
					 constant uint         *slot_ids   [[buffer(5)]],
					 uint2 gid                         [[thread_position_in_grid]])
{
	const uint c = gid.x;
	const uint t = gid.y;
	if (c >= p.qkv_dim || t >= p.n_tokens)
		return;

	const uint conv_k      = p.conv_k;
	const uint conv_hist   = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.qkv_dim) * ulong(conv_hist);
	const ulong slot_base  = ulong(slot_ids[t]) * slot_stride;
	device const float *wc = conv_w + ulong(c) * ulong(conv_k);
	const ulong idx        = ulong(t) * ulong(p.qkv_dim) + ulong(c);
	const float x_cur      = qkv_in[idx];

	if (conv_k == 4u) {
		device float *cs = conv_state + slot_base + ulong(c) * 3ul;
		const float s0 = cs[0];
		const float s1 = cs[1];
		const float s2 = cs[2];
		const float acc = fma(x_cur, wc[3], fma(s2, wc[2], fma(s1, wc[1], s0 * wc[0])));
		cs[0] = s1;
		cs[1] = s2;
		cs[2] = x_cur;
		qkv_out[idx] = silu_f32(acc);
		return;
	}

	device float *cs = conv_state + slot_base + ulong(c) * ulong(conv_hist);
	qkv_out[idx] = deltanet_conv1d_step_general(cs, wc, x_cur, conv_hist);
}

template <uint K_CNT, bool RECORD_HISTORY>
inline float deltanet_reg_tile_fixed(device const float *vh_in,
				     device float       *delta_s_head,
				     device float       *hist_s_head,
				     threadgroup float  *q_sh,
				     threadgroup float  *k_sh,
				     threadgroup float  *y_sh,
				     threadgroup float   tg_pred[4][128],
				     threadgroup float   tg_y[4][128],
				     uint                v_dim,
				     float               decay,
				     float               beta,
				     bool                rec,
				     uint                tid)
{
	const uint active = 4u * v_dim;
	const bool is_act = (tid < active);
	const uint k_part = is_act ? (tid / v_dim) : 0u;
	const uint j      = is_act ? (tid % v_dim) : 0u;
	const uint k0     = k_part * K_CNT;
	const ulong vd    = ulong(v_dim);
	device float *scol = delta_s_head + ulong(j);
	device float *hcol = (RECORD_HISTORY && rec) ? (hist_s_head + ulong(j)) : scol;

	float s_reg[K_CNT];
	float pred_part = 0.0f;
	if (is_act) {
		#pragma unroll
		for (uint m = 0u; m < K_CNT; m++) {
			const float sv = scol[ulong(k0 + m) * vd];
			s_reg[m] = sv;
			pred_part = fma(sv, k_sh[k0 + m], pred_part);
		}
		tg_pred[k_part][j] = pred_part;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	float y_part = 0.0f;
	if (is_act) {
		const float pred_raw = tg_pred[0][j] + tg_pred[1][j] + tg_pred[2][j] + tg_pred[3][j];
		const float pred     = pred_raw * decay;
		const float delta    = beta * (vh_in[j] - pred);
		#pragma unroll
		for (uint m = 0u; m < K_CNT; m++) {
			const uint  ki = k0 + m;
			const ulong oi = ulong(ki) * vd;
			const float sn = fma(s_reg[m], decay, k_sh[ki] * delta);
			scol[oi] = sn;
			if (RECORD_HISTORY && rec)
				hcol[oi] = sn;
			y_part = fma(sn, q_sh[ki], y_part);
		}
		tg_y[k_part][j] = y_part;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	float y_ss = 0.0f;
	if (tid < v_dim) {
		const float y_val = tg_y[0][tid] + tg_y[1][tid] + tg_y[2][tid] + tg_y[3][tid];
		y_sh[tid] = y_val;
		y_ss = fma(y_val, y_val, y_ss);
	}
	return y_ss;
}

template <bool RECORD_HISTORY>
inline void deltanet_recurrence_step(device const float      *qkv_conv,
				     device const float      *z_all,
				     device const float      *a_all,
				     device const float      *b_all,
				     device const float      *ssm_dt_bias,
				     device const float      *ssm_a,
				     device const float      *ssm_norm_w,
				     device float            *delta_s_head,
				     device float            *y_out,
				     device float            *hist_s_head,
				     constant DeltaNetParams &p,
				     threadgroup float       *tg_mem,
				     threadgroup float       *tg_red0,
				     threadgroup float       *tg_red1,
				     threadgroup float        tg_pred[4][128],
				     threadgroup float        tg_y[4][128],
				     uint vh,
				     uint t,
				     bool rec,
				     uint tid,
				     uint tg_size,
				     uint sg,
				     uint lane,
				     uint n_sg)
{
	threadgroup float *q_sh = tg_mem;
	threadgroup float *k_sh = tg_mem + p.k_dim;
	threadgroup float *y_sh = tg_mem + 2u * p.k_dim;

	const uint qk_total = p.k_heads * p.k_dim;
	const uint kh_rep   = (p.k_heads > 0u && p.v_heads >= p.k_heads) ? (p.v_heads / p.k_heads) : 1u;
	const uint kh       = (p.k_heads > 0u)
		? ((p.v_head_interleaved != 0u) ? ((vh / kh_rep) % p.k_heads) : (vh % p.k_heads))
		: 0u;
	const float q_scale = rsqrt(float(p.k_dim));
	const uint k_dim4   = p.k_dim & ~3u;

	device const float *qkv_t = qkv_conv + ulong(t) * ulong(p.qkv_dim);
	device const float *qh_in = qkv_t + ulong(kh) * ulong(p.k_dim);
	device const float *kh_in = qkv_t + ulong(qk_total) + ulong(kh) * ulong(p.k_dim);
	device const float *vh_in = qkv_t + ulong(2u * qk_total) + ulong(vh) * ulong(p.v_dim);

	/* 1. Cooperatively load and L2-normalize Q[kh] and K[kh] */
	float q_ss = 0.0f;
	float k_ss = 0.0f;
	for (uint i = tid; i < p.k_dim; i += tg_size) {
		const float qv = qh_in[i];
		const float kv = kh_in[i];
		q_sh[i] = qv;
		k_sh[i] = kv;
		q_ss = fma(qv, qv, q_ss);
		k_ss = fma(kv, kv, k_ss);
	}
	q_ss = simd_sum(q_ss);
	k_ss = simd_sum(k_ss);
	if (lane == 0u) {
		tg_red0[sg] = q_ss;
		tg_red1[sg] = k_ss;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vq = (lane < n_sg) ? tg_red0[lane] : 0.0f;
		float vk = (lane < n_sg) ? tg_red1[lane] : 0.0f;
		vq = simd_sum(vq);
		vk = simd_sum(vk);
		if (lane == 0u) {
			tg_red0[0] = q_scale * rsqrt(vq + 1e-6f);
			tg_red1[0] = rsqrt(vk + 1e-6f);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float q_inv = tg_red0[0];
	const float k_inv = tg_red1[0];
	for (uint i = tid; i < p.k_dim; i += tg_size) {
		q_sh[i] *= q_inv;
		k_sh[i] *= k_inv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 2. Per-head decay and beta scalars */
	const float a_in  = a_all[ulong(t) * ulong(p.v_heads) + ulong(vh)] + ssm_dt_bias[vh];
	const float sp    = softplus_f32(a_in);
	const float decay = exp(ssm_a[vh] * sp);
	const float beta  = sigmoid_f32(b_all[ulong(t) * ulong(p.v_heads) + ulong(vh)]);

	/* 3. State decay, prediction, rank-1 delta update, Q readout, optional history ring */
	float y_ss = 0.0f;
	if (p.k_dim == 128u && p.v_dim <= 128u && tg_size >= 4u * p.v_dim) {
		y_ss = deltanet_reg_tile_fixed<32u, RECORD_HISTORY>(
			vh_in, delta_s_head, hist_s_head, q_sh, k_sh, y_sh, tg_pred, tg_y,
			p.v_dim, decay, beta, rec, tid);
	} else if (p.k_dim == 64u && p.v_dim <= 128u && tg_size >= 4u * p.v_dim) {
		y_ss = deltanet_reg_tile_fixed<16u, RECORD_HISTORY>(
			vh_in, delta_s_head, hist_s_head, q_sh, k_sh, y_sh, tg_pred, tg_y,
			p.v_dim, decay, beta, rec, tid);
	} else if (p.k_dim <= 128u && p.v_dim <= 128u && tg_size >= 4u * p.v_dim) {
		const uint active = 4u * p.v_dim;
		const bool is_act = (tid < active);
		const uint k_per  = (p.k_dim + 3u) >> 2;
		const uint k_part = is_act ? (tid / p.v_dim) : 0u;
		const uint j      = is_act ? (tid % p.v_dim) : 0u;
		const uint k0     = k_part * k_per;
		const uint k1     = min(p.k_dim, k0 + k_per);
		const uint k_cnt  = (is_act && k1 > k0) ? (k1 - k0) : 0u;
		const ulong vd    = ulong(p.v_dim);
		device float *scol = delta_s_head + ulong(j);
		device float *hcol = (RECORD_HISTORY && rec) ? (hist_s_head + ulong(j)) : scol;

		float s_reg[32];
		float pred_part = 0.0f;
		for (uint m = 0u; m < k_cnt; m++) {
			const float sv = scol[ulong(k0 + m) * vd];
			s_reg[m] = sv;
			pred_part = fma(sv, k_sh[k0 + m], pred_part);
		}
		if (is_act)
			tg_pred[k_part][j] = pred_part;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		float y_part = 0.0f;
		if (is_act) {
			const float pred_raw = tg_pred[0][j] + tg_pred[1][j] + tg_pred[2][j] + tg_pred[3][j];
			const float pred     = pred_raw * decay;
			const float delta    = beta * (vh_in[j] - pred);
			for (uint m = 0u; m < k_cnt; m++) {
				const uint  ki = k0 + m;
				const ulong oi = ulong(ki) * vd;
				const float sn = fma(s_reg[m], decay, k_sh[ki] * delta);
				scol[oi] = sn;
				if (RECORD_HISTORY && rec)
					hcol[oi] = sn;
				y_part = fma(sn, q_sh[ki], y_part);
			}
			tg_y[k_part][j] = y_part;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (tid < p.v_dim) {
			const float y_val = tg_y[0][tid] + tg_y[1][tid] + tg_y[2][tid] + tg_y[3][tid];
			y_sh[tid] = y_val;
			y_ss = fma(y_val, y_val, y_ss);
		}
	} else {
		const ulong vd = ulong(p.v_dim);
		for (uint j = tid; j < p.v_dim; j += tg_size) {
			device float *scol = delta_s_head + ulong(j);
			float pred_raw = 0.0f;
			uint i = 0u;
			for (; i < k_dim4; i += 4u) {
				pred_raw = fma(scol[ulong(i + 0u) * vd], k_sh[i + 0u], pred_raw);
				pred_raw = fma(scol[ulong(i + 1u) * vd], k_sh[i + 1u], pred_raw);
				pred_raw = fma(scol[ulong(i + 2u) * vd], k_sh[i + 2u], pred_raw);
				pred_raw = fma(scol[ulong(i + 3u) * vd], k_sh[i + 3u], pred_raw);
			}
			for (; i < p.k_dim; i++)
				pred_raw = fma(scol[ulong(i) * vd], k_sh[i], pred_raw);

			const float pred  = pred_raw * decay;
			const float delta = beta * (vh_in[j] - pred);
			float y_val = 0.0f;
			device float *hcol = (RECORD_HISTORY && rec) ? (hist_s_head + ulong(j)) : scol;

			i = 0u;
			for (; i < k_dim4; i += 4u) {
				const ulong o0 = ulong(i + 0u) * vd;
				const ulong o1 = ulong(i + 1u) * vd;
				const ulong o2 = ulong(i + 2u) * vd;
				const ulong o3 = ulong(i + 3u) * vd;
				const float sn0 = fma(scol[o0], decay, k_sh[i + 0u] * delta);
				const float sn1 = fma(scol[o1], decay, k_sh[i + 1u] * delta);
				const float sn2 = fma(scol[o2], decay, k_sh[i + 2u] * delta);
				const float sn3 = fma(scol[o3], decay, k_sh[i + 3u] * delta);
				scol[o0] = sn0; scol[o1] = sn1; scol[o2] = sn2; scol[o3] = sn3;
				if (RECORD_HISTORY && rec) {
					hcol[o0] = sn0; hcol[o1] = sn1; hcol[o2] = sn2; hcol[o3] = sn3;
				}
				y_val = fma(sn0, q_sh[i + 0u], y_val);
				y_val = fma(sn1, q_sh[i + 1u], y_val);
				y_val = fma(sn2, q_sh[i + 2u], y_val);
				y_val = fma(sn3, q_sh[i + 3u], y_val);
			}
			for (; i < p.k_dim; i++) {
				const ulong oi = ulong(i) * vd;
				const float sn = fma(scol[oi], decay, k_sh[i] * delta);
				scol[oi] = sn;
				if (RECORD_HISTORY && rec)
					hcol[oi] = sn;
				y_val = fma(sn, q_sh[i], y_val);
			}
			y_sh[j] = y_val;
			y_ss = fma(y_val, y_val, y_ss);
		}
	}

	/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) or Sigmoid(z) gating */
	y_ss = simd_sum(y_ss);
	if (lane == 0u)
		tg_red0[sg] = y_ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vy = (lane < n_sg) ? tg_red0[lane] : 0.0f;
		vy = simd_sum(vy);
		if (lane == 0u)
			tg_red0[0] = rsqrt(vy / float(p.v_dim) + p.rms_eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float y_inv = tg_red0[0];
	const ulong out_base = ulong(t) * ulong(p.inner_dim) + ulong(vh) * ulong(p.v_dim);
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		const float z_val = z_all[out_base + j];
		const float g_val = (p.gate_sigmoid != 0u) ? sigmoid_f32(z_val) : silu_f32(z_val);
		y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * g_val;
	}
}

kernel void deltanet_recurrence_norm(device const float    *qkv_conv    [[buffer(0)]],
				     device const float    *z_all       [[buffer(1)]],
				     device const float    *a_all       [[buffer(2)]],
				     device const float    *b_all       [[buffer(3)]],
				     device const float    *ssm_dt_bias [[buffer(4)]],
				     device const float    *ssm_a       [[buffer(5)]],
				     device const float    *ssm_norm_w  [[buffer(6)]],
				     device float          *delta_s     [[buffer(7)]],
				     device float          *y_out       [[buffer(8)]],
				     constant DeltaNetParams &p         [[buffer(9)]],
				     device float          *hist_s      [[buffer(10)]],
				     threadgroup float     *tg_mem      [[threadgroup(0)]],
				     uint vh                            [[threadgroup_position_in_grid]],
				     uint tid                           [[thread_index_in_threadgroup]],
				     uint tg_size                       [[threads_per_threadgroup]],
				     uint sg                            [[simdgroup_index_in_threadgroup]],
				     uint lane                          [[thread_index_in_simdgroup]],
				     uint n_sg                          [[simdgroups_per_threadgroup]])
{
	if (vh >= p.v_heads)
		return;

	threadgroup float tg_red0[32];
	threadgroup float tg_red1[32];
	threadgroup float tg_pred[4][128];
	threadgroup float tg_y[4][128];

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong s_base      = ulong(vh) * head_s_size;
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	device float *delta_s_head = delta_s + s_base;

	for (uint t = 0u; t < p.n_tokens; t++) {
		const uint slot = p.hist_slot_offset + t;
		const bool rec  = (p.record_history != 0u && slot < p.max_hist_slots);
		device float *hist_s_head = rec ? (hist_s + ulong(slot) * slot_s_size + s_base) : delta_s_head;
		deltanet_recurrence_step<true>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					       delta_s_head, y_out, hist_s_head, p,
					       tg_mem, tg_red0, tg_red1, tg_pred, tg_y, vh, t, rec,
					       tid, tg_size, sg, lane, n_sg);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

kernel void deltanet_recurrence_norm_batched(device const float      *qkv_conv    [[buffer(0)]],
					     device const float      *z_all       [[buffer(1)]],
					     device const float      *a_all       [[buffer(2)]],
					     device const float      *b_all       [[buffer(3)]],
					     device const float      *ssm_dt_bias [[buffer(4)]],
					     device const float      *ssm_a       [[buffer(5)]],
					     device const float      *ssm_norm_w  [[buffer(6)]],
					     device float            *delta_s     [[buffer(7)]],
					     device float            *y_out       [[buffer(8)]],
					     constant DeltaNetParams &p           [[buffer(9)]],
					     constant uint           *slot_ids    [[buffer(10)]],
					     threadgroup float       *tg_mem      [[threadgroup(0)]],
					     uint2 tgid                           [[threadgroup_position_in_grid]],
					     uint  tid                            [[thread_index_in_threadgroup]],
					     uint2 tg_size2                       [[threads_per_threadgroup]],
					     uint  sg                             [[simdgroup_index_in_threadgroup]],
					     uint  lane                           [[thread_index_in_simdgroup]],
					     uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint vh = tgid.x;
	const uint t  = tgid.y;
	if (vh >= p.v_heads || t >= p.n_tokens)
		return;

	threadgroup float tg_red0[32];
	threadgroup float tg_red1[32];
	threadgroup float tg_pred[4][128];
	threadgroup float tg_y[4][128];

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	device float *delta_s_head = delta_s + ulong(slot_ids[t]) * slot_s_size + ulong(vh) * head_s_size;

	deltanet_recurrence_step<false>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					delta_s_head, y_out, delta_s_head, p,
					tg_mem, tg_red0, tg_red1, tg_pred, tg_y, vh, t, false,
					tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

#include "metal_deltanet_chunk.metal"

/* -------------------------------------------------------------------------- */
/* 9. Zero-copy wire conversion directly against shared Stage 2a MTLBuffer    */
/* -------------------------------------------------------------------------- */

kernel void pack_fp32_to_fp16(device const float    *src [[buffer(0)]],
			      device half           *dst [[buffer(1)]],
			      constant CastWireParams &p [[buffer(2)]],
			      uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[p.half_offset + ulong(gid)] = half(src[gid]);
}

kernel void unpack_fp16_to_fp32(device const half     *src [[buffer(0)]],
				device float          *dst [[buffer(1)]],
				constant CastWireParams &p [[buffer(2)]],
				uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = float(src[p.half_offset + ulong(gid)]);
}

kernel void add_fp16_to_fp32(device const half     *src [[buffer(0)]],
			     device float          *dst [[buffer(1)]],
			     constant CastWireParams &p [[buffer(2)]],
			     uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] += float(src[p.half_offset + ulong(gid)]);
}

/* -------------------------------------------------------------------------- */
/* 10. MoE Kernels (qwen35moe & qwen4exp + heterogeneous expert-split)        */
/* -------------------------------------------------------------------------- */

/*
 * moe_router_topk:
 *   Grid: (n_tokens, 1, 1) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): n_experts * sizeof(float)
 */
kernel void moe_router_topk(device const float       *logits          [[buffer(0)]],
			    device int               *expert_ids      [[buffer(1)]],
			    device float             *expert_weights  [[buffer(2)]],
			    constant MoeRouterParams &p               [[buffer(3)]],
			    threadgroup float        *tg_probs        [[threadgroup(0)]],
			    uint t                                    [[threadgroup_position_in_grid]],
			    uint tid                                  [[thread_index_in_threadgroup]],
			    uint tg_size                              [[threads_per_threadgroup]],
			    uint sg                                   [[simdgroup_index_in_threadgroup]],
			    uint lane                                 [[thread_index_in_simdgroup]],
			    uint n_sg                                 [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	device const float *row = logits + ulong(t) * ulong(p.n_experts);
	threadgroup float tg_red[32];
	threadgroup float tg_red2[32];

	/* 1. Parallel max */
	float lmax = -INFINITY;
	for (uint e = tid; e < p.n_experts; e += tg_size)
		lmax = max(lmax, row[e]);
	lmax = simd_max(lmax);
	if (lane == 0u)
		tg_red[sg] = lmax;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red[lane] : -INFINITY;
		v = simd_max(v);
		if (lane == 0u)
			tg_red[0] = v;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float max_v = tg_red[0];

	/* 2. Parallel exp + sum */
	float lsum = 0.0f;
	for (uint e = tid; e < p.n_experts; e += tg_size) {
		const float ev = exp(row[e] - max_v);
		tg_probs[e] = ev;
		lsum += ev;
	}
	lsum = simd_sum(lsum);
	if (lane == 0u)
		tg_red2[sg] = lsum;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red2[lane] : 0.0f;
		v = simd_sum(v);
		if (lane == 0u)
			tg_red2[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float inv_sum = tg_red2[0];

	for (uint e = tid; e < p.n_experts; e += tg_size)
		tg_probs[e] *= inv_sum;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 3. Deterministic top-K selection (tie-break: smaller expert index) */
	if (sg == 0u) {
		const ulong out_base = ulong(t) * ulong(p.top_k);
		float w_sum = 0.0f;

		for (uint k = 0u; k < p.top_k; k++) {
			float best_v = -INFINITY;
			uint  best_e = 0xFFFFFFFFu;
			for (uint e = lane; e < p.n_experts; e += 32u) {
				const float pv = tg_probs[e];
				if (pv > best_v || (pv == best_v && e < best_e)) {
					best_v = pv;
					best_e = e;
				}
			}
			/* Simdgroup reduction preserving deterministic smaller-index tie-break */
			for (ushort delta = 16u; delta > 0u; delta >>= 1) {
				const float ov = simd_shuffle_down(best_v, delta);
				const uint  oe = simd_shuffle_down(best_e, delta);
				if (ov > best_v || (ov == best_v && oe < best_e)) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < p.n_experts) {
					tg_probs[best_e] = -INFINITY;
					expert_ids[out_base + k] = int(best_e);
					expert_weights[out_base + k] = best_v;
					w_sum += best_v;
				} else {
					expert_ids[out_base + k] = 0;
					expert_weights[out_base + k] = 0.0f;
				}
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}

		if (lane == 0u) {
			const float scale = (p.norm_weights != 0u && w_sum > 0.0f)
					    ? (p.weights_scale / w_sum)
					    : p.weights_scale;
			for (uint k = 0u; k < p.top_k; k++)
				expert_weights[out_base + k] *= scale;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 10b. Token-grouped MoE prefill (format-agnostic; zero device atomics)       */
/*                                                                            */
/*   moe_group_tokens          (1 TG, 256 threads, n_local <= 512)             */
/*     counting-sorts every (token, k-slot) routed to a local expert in        */
/*     [exp_start, exp_end) with threadgroup-memory atomics only:              */
/*       expert_offsets[0 .. n_local]   exclusive prefix sum of per-expert rows */
/*       tile_offsets[0 .. n_local]     exclusive prefix sum of ceil(rows / tile_m) */
/*       sorted_tok_idx[s]              source token of sorted row s           */
/*       tok_slot_to_sorted[t * top_k + k]  sorted row, or 0xFFFFFFFF if the   */
/*                                      slot is routed outside the local range */
/*       tile_map[0 .. tile_count)      MetalMoeTileDesc per grouped GEMM tile */
/*       indirect_args                  {ceil(d_ff_exp / BN), tile_count, 1} for */
/*                                      gate_up and {ceil(d_model / BN), tile_count, 1} */
/*                                      for down (MTLDispatchThreadgroupsIndirectArguments) */
/*     The order of rows inside one expert is the threadgroup-atomic arrival   */
/*     order; every consumer is row-independent and moe_ungroup_weighted_reduce */
/*     sums k = 0 .. top_k - 1 in fixed order, so results are deterministic.   */
/* -------------------------------------------------------------------------- */

constant uint MOE_GROUP_THREADS     = 256u;
constant uint MOE_GROUP_MAX_EXPERTS = METAL_MOE_GROUP_MAX_LOCAL_EXPERTS;
constant uint MOE_INVALID_SORTED    = 0xFFFFFFFFu;

kernel void moe_group_tokens(device const int         *expert_ids         [[buffer(0)]],
			     device uint              *expert_offsets     [[buffer(1)]],
			     device uint              *tile_offsets       [[buffer(2)]],
			     device uint              *sorted_tok_idx     [[buffer(3)]],
			     device uint              *tok_slot_to_sorted [[buffer(4)]],
			     device MetalMoeTileDesc  *tile_map           [[buffer(5)]],
			     device uint              *indirect_args      [[buffer(6)]],
			     constant MetalMoeGroupParams &p              [[buffer(7)]],
			     uint tid                                     [[thread_index_in_threadgroup]],
			     uint sg                                      [[simdgroup_index_in_threadgroup]],
			     uint lane                                    [[thread_index_in_simdgroup]])
{
	threadgroup atomic_uint cursor[MOE_GROUP_MAX_EXPERTS];
	threadgroup uint        eoff[MOE_GROUP_MAX_EXPERTS + 1u];
	threadgroup uint        toff[MOE_GROUP_MAX_EXPERTS + 1u];
	threadgroup uint        sg_cnt[MOE_GROUP_THREADS / 32u];
	threadgroup uint        sg_tile[MOE_GROUP_THREADS / 32u];

	const uint n_local = p.exp_end - p.exp_start;
	const uint n_slots = p.n_tokens * p.top_k;
	const uint tile_m  = p.tile_m;

	/* 1. per-expert histogram (threadgroup atomics) */
	for (uint e = tid; e < n_local; e += MOE_GROUP_THREADS)
		atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int eid = expert_ids[s];
		if (eid >= 0 && uint(eid) >= p.exp_start && uint(eid) < p.exp_end)
			atomic_fetch_add_explicit(&cursor[uint(eid) - p.exp_start], 1u,
						  memory_order_relaxed);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 2. exclusive prefix sums of rows and tiles (2 experts per thread) */
	const uint e0 = 2u * tid;
	const uint e1 = e0 + 1u;
	const uint c0 = (e0 < n_local) ? atomic_load_explicit(&cursor[e0], memory_order_relaxed) : 0u;
	const uint c1 = (e1 < n_local) ? atomic_load_explicit(&cursor[e1], memory_order_relaxed) : 0u;
	const uint t0 = (c0 + tile_m - 1u) / tile_m;
	const uint t1 = (c1 + tile_m - 1u) / tile_m;
	const uint pair_c = c0 + c1;
	const uint pair_t = t0 + t1;
	const uint inc_c  = simd_prefix_inclusive_sum(pair_c);
	const uint inc_t  = simd_prefix_inclusive_sum(pair_t);
	if (lane == 31u) {
		sg_cnt[sg]  = inc_c;
		sg_tile[sg] = inc_t;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	uint base_c = 0u, base_t = 0u, total_c = 0u, total_t = 0u;
	#pragma unroll
	for (uint s = 0u; s < MOE_GROUP_THREADS / 32u; s++) {
		if (s < sg) {
			base_c += sg_cnt[s];
			base_t += sg_tile[s];
		}
		total_c += sg_cnt[s];
		total_t += sg_tile[s];
	}
	const uint ex_c = base_c + inc_c - pair_c;
	const uint ex_t = base_t + inc_t - pair_t;
	if (e0 < n_local) {
		eoff[e0] = ex_c;
		toff[e0] = ex_t;
	}
	if (e1 < n_local) {
		eoff[e1] = ex_c + c0;
		toff[e1] = ex_t + t0;
	}
	if (tid == 0u) {
		eoff[n_local] = total_c;
		toff[n_local] = total_t;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint tile_count = toff[n_local];
	for (uint e = tid; e <= n_local; e += MOE_GROUP_THREADS) {
		expert_offsets[e] = eoff[e];
		tile_offsets[e]   = toff[e];
	}
	if (tid == 0u) {
		indirect_args[0] = (p.gate_up_cols + p.col_tile - 1u) / p.col_tile;
		indirect_args[1] = tile_count;
		indirect_args[2] = 1u;
		indirect_args[3] = 0u;
		indirect_args[4] = (p.down_cols + p.col_tile - 1u) / p.col_tile;
		indirect_args[5] = tile_count;
		indirect_args[6] = 1u;
		indirect_args[7] = 0u;
	}

	/* 3. tile map: tile g belongs to the last expert whose first tile is <= g */
	for (uint g = tid; g < tile_count; g += MOE_GROUP_THREADS) {
		uint lo = 0u, hi = n_local;
		while (hi - lo > 1u) {
			const uint mid = (lo + hi) >> 1;
			if (toff[mid] <= g)
				lo = mid;
			else
				hi = mid;
		}
		const uint rows_before = (g - toff[lo]) * tile_m;
		MetalMoeTileDesc td;
		td.local_exp = lo;
		td.m_start   = eoff[lo] + rows_before;
		td.m_len     = min(tile_m, eoff[lo + 1u] - eoff[lo] - rows_before);
		td.pad       = 0u;
		tile_map[g]  = td;
	}

	/* 4. scatter: cursors restart at each expert's first sorted row */
	for (uint e = tid; e < n_local; e += MOE_GROUP_THREADS)
		atomic_store_explicit(&cursor[e], eoff[e], memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int eid = expert_ids[s];
		if (eid >= 0 && uint(eid) >= p.exp_start && uint(eid) < p.exp_end) {
			const uint pos = atomic_fetch_add_explicit(&cursor[uint(eid) - p.exp_start], 1u,
								   memory_order_relaxed);
			sorted_tok_idx[pos]    = s / p.top_k;
			tok_slot_to_sorted[s]  = pos;
		} else {
			tok_slot_to_sorted[s]  = MOE_INVALID_SORTED;
		}
	}
}

/*
 * moe_gather_sorted_x:
 *   Grid: (ceil(d_model / 256), n_tokens * top_k, 1) TGs, 256 threads
 *   sorted_x[s, c] = x[sorted_tok_idx[s], c] for s < total_routed (read from the
 *   device-side expert_offsets[n_local], so no CPU readback is needed).
 */
kernel void moe_gather_sorted_x(device const float          *x               [[buffer(0)]],
				device const uint           *sorted_tok_idx  [[buffer(1)]],
				device const uint           *expert_offsets  [[buffer(2)]],
				device float                *sorted_x        [[buffer(3)]],
				constant MetalMoeGatherParams &p             [[buffer(4)]],
				uint2 tgid                                   [[threadgroup_position_in_grid]],
				uint  tid                                    [[thread_index_in_threadgroup]])
{
	const uint s   = tgid.y;
	const uint col = tgid.x * 256u + tid;
	if (s >= p.max_rows || col >= p.d_model || s >= expert_offsets[p.n_local])
		return;
	const uint tok = sorted_tok_idx[s];
	sorted_x[ulong(s) * ulong(p.d_model) + ulong(col)] =
		x[ulong(tok) * ulong(p.d_model) + ulong(col)];
}

/*
 * moe_ungroup_weighted_reduce:
 *   Grid: (ceil(d_model / 256), n_tokens, 1) TGs, 256 threads
 *   out[t, c] = sum_{k = 0 .. top_k - 1} expert_weights[t * top_k + k] *
 *               sorted_out[tok_slot_to_sorted[t * top_k + k], c]
 *   Fixed ascending-k order, slots routed outside the local range skipped; a
 *   token with no local expert writes 0. No atomics.
 */
kernel void moe_ungroup_weighted_reduce(device const float            *sorted_out         [[buffer(0)]],
					device const uint             *tok_slot_to_sorted [[buffer(1)]],
					device const float            *expert_weights     [[buffer(2)]],
					device float                  *out                [[buffer(3)]],
					constant MetalMoeUngroupParams &p                 [[buffer(4)]],
					uint2 tgid                                        [[threadgroup_position_in_grid]],
					uint  tid                                         [[thread_index_in_threadgroup]])
{
	const uint t   = tgid.y;
	const uint col = tgid.x * 256u + tid;
	if (t >= p.n_tokens || col >= p.d_model)
		return;
	float acc = 0.0f;
	for (uint k = 0u; k < p.top_k; k++) {
		const uint slot = t * p.top_k + k;
		const uint s    = tok_slot_to_sorted[slot];
		if (s == MOE_INVALID_SORTED)
			continue;
		acc = fma(sorted_out[ulong(s) * ulong(p.d_model) + ulong(col)], expert_weights[slot], acc);
	}
	out[ulong(t) * ulong(p.d_model) + ulong(col)] = acc;
}


/*
 * shared_expert_gate_add:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   g = has_gate ? sigmoid(dot(x_norm[t], gate_w)) : 1.0f
 *   moe_out[t, d] += g * shexp_out[t, d]
 */
inline float shexp_compute_gate(device const float *x_norm,
				device const float *gate_w,
				ulong base,
				uint d_model,
				uint has_gate,
				uint tid,
				uint tg_size,
				uint sg,
				uint lane,
				uint n_sg,
				threadgroup float *tg_red)
{
	if (has_gate == 0u)
		return 1.0f;
	float d_acc = 0.0f;
	for (uint i = tid; i < d_model; i += tg_size)
		d_acc = fma(x_norm[base + i], gate_w[i], d_acc);
	d_acc = simd_sum(d_acc);
	if (lane == 0u)
		tg_red[sg] = d_acc;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
		v = simd_sum(v);
		if (lane == 0u)
			tg_red[0] = sigmoid_f32(v);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return tg_red[0];
}

kernel void shared_expert_gate_add(device const float           *x_norm    [[buffer(0)]],
				   device const float           *gate_w    [[buffer(1)]],
				   device const float           *shexp_out [[buffer(2)]],
				   device float                 *moe_out   [[buffer(3)]],
				   constant SharedExpGateParams &p         [[buffer(4)]],
				   uint t                                  [[threadgroup_position_in_grid]],
				   uint tid                                [[thread_index_in_threadgroup]],
				   uint tg_size                            [[threads_per_threadgroup]],
				   uint sg                                 [[simdgroup_index_in_threadgroup]],
				   uint lane                               [[thread_index_in_simdgroup]],
				   uint n_sg                               [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	threadgroup float tg_red[32];
	const ulong base = ulong(t) * ulong(p.d_model);
	const float g = shexp_compute_gate(x_norm, gate_w, base, p.d_model, p.has_gate,
					   tid, tg_size, sg, lane, n_sg, tg_red);

	for (uint i = tid; i < p.d_model; i += tg_size)
		moe_out[base + i] = fma(g, shexp_out[base + i], moe_out[base + i]);
}

/*
 * shexp_gate_add_res:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   g = has_gate ? sigmoid(dot(x_norm[t], gate_w)) : 1.0f
 *   hidden[t, d] += moe_out[t, d] + g * shexp_out[t, d]
 */
kernel void shexp_gate_add_res(device const float           *x_norm    [[buffer(0)]],
			       device const float           *gate_w    [[buffer(1)]],
			       device const float           *shexp_out [[buffer(2)]],
			       device const float           *moe_out   [[buffer(3)]],
			       device float                 *hidden    [[buffer(4)]],
			       constant SharedExpGateParams &p         [[buffer(5)]],
			       uint t                                  [[threadgroup_position_in_grid]],
			       uint tid                                [[thread_index_in_threadgroup]],
			       uint tg_size                            [[threads_per_threadgroup]],
			       uint sg                                 [[simdgroup_index_in_threadgroup]],
			       uint lane                               [[thread_index_in_simdgroup]],
			       uint n_sg                               [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	threadgroup float tg_red[32];
	const ulong base = ulong(t) * ulong(p.d_model);
	const float g = shexp_compute_gate(x_norm, gate_w, base, p.d_model, p.has_gate,
					   tid, tg_size, sg, lane, n_sg, tg_red);

	for (uint i = tid; i < p.d_model; i += tg_size)
		hidden[base + i] += fma(g, shexp_out[base + i], moe_out[base + i]);
}

/* -------------------------------------------------------------------------- */
/* 11. Qwen4Exp mHC (Low-Rank Hyper-Connections) Kernels                      */
/* -------------------------------------------------------------------------- */

kernel void mhc_broadcast_embed(device const float         *emb    [[buffer(0)]],
				device float               *res_hc [[buffer(1)]],
				constant MhcBroadcastParams &p     [[buffer(2)]],
				uint gid                           [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;
	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	res_hc[gid] = emb[ulong(t) * ulong(p.d_model) + ulong(d)];
}

/*
 * mhc_rmsnorm: per-stream RMSNorm with stream-specific weight w_norm [hc_mult, d_model]
 *   Grid: (n_tokens * hc_mult, 1, 1) TGs, <= 256 threads
 */
kernel void mhc_rmsnorm(device const float       *res_hc [[buffer(0)]],
			device const float       *w_norm [[buffer(1)]],
			device float             *xn     [[buffer(2)]],
			constant MhcRmsNormParams &p     [[buffer(3)]],
			uint row                         [[threadgroup_position_in_grid]],
			uint tid                         [[thread_index_in_threadgroup]],
			uint tg_size                     [[threads_per_threadgroup]],
			uint sg                          [[simdgroup_index_in_threadgroup]],
			uint lane                        [[thread_index_in_simdgroup]],
			uint n_sg                        [[simdgroups_per_threadgroup]])
{
	const uint n_rows = p.n_tokens * p.hc_mult;
	if (row >= n_rows)
		return;

	const uint c = row % p.hc_mult;
	device const float *xr = res_hc + ulong(p.x_elem_offset) + ulong(row) * ulong(p.d_model);
	device const float *wr = w_norm + ulong(c) * ulong(p.d_model);
	device float       *yr = xn + ulong(row) * ulong(p.d_model);

	float ss = 0.0f;
	for (uint i = tid; i < p.d_model; i += tg_size) {
		const float v = xr[i];
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	threadgroup float tg_sum[32];
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(p.d_model) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = tg_sum[0];
	for (uint i = tid; i < p.d_model; i += tg_size)
		yr[i] = xr[i] * inv * wr[i];
}

/*
 * mhc_split_scale_silu:
 *   If is_fused != 0: reads fused [n_tokens, low_rank + hc_mult], writes:
 *     lo[t, i]     = silu(fused[t, i] / hc_mult)
 *     inject[t, c] = fused[t, low_rank + c] / hc_mult
 *   If is_fused == 0: in-place scales lo by 1/hc_mult + silu, and if has_inject != 0
 *     scales inject by 1/hc_mult.
 */
kernel void mhc_split_scale_silu(device const float         *fused  [[buffer(0)]],
				 device float               *lo     [[buffer(1)]],
				 device float               *inject [[buffer(2)]],
				 constant MhcScaleSiluParams &p     [[buffer(3)]],
				 uint gid                           [[thread_position_in_grid]])
{
	const float inv_hc = 1.0f / float(p.hc_mult);
	if (p.is_fused != 0u) {
		const uint row_w = p.low_rank + p.hc_mult;
		const uint total = p.n_tokens * row_w;
		if (gid >= total)
			return;
		const uint t = gid / row_w;
		const uint c = gid % row_w;
		const float v = fused[gid] * inv_hc;
		if (c < p.low_rank)
			lo[ulong(t) * ulong(p.low_rank) + ulong(c)] = silu_f32(v);
		else if (p.has_inject != 0u)
			inject[ulong(t) * ulong(p.hc_mult) + ulong(c - p.low_rank)] = v;
	} else {
		const uint n_lo = p.n_tokens * p.low_rank;
		const uint n_in = (p.has_inject != 0u) ? (p.n_tokens * p.hc_mult) : 0u;
		if (gid < n_lo)
			lo[gid] = silu_f32(lo[gid] * inv_hc);
		else if (gid < n_lo + n_in)
			inject[gid - n_lo] *= inv_hc;
	}
}

/*
 * mhc_mix_gated:
 *   mixed[t, d] = (1 / hc_mult) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])
 */
kernel void mhc_mix_gated(device const float        *xn    [[buffer(0)]],
			  device const float        *gate  [[buffer(1)]],
			  device float              *mixed [[buffer(2)]],
			  constant MhcMixGatedParams &p    [[buffer(3)]],
			  uint gid                         [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.d_model;
	if (gid >= total)
		return;

	const uint t = gid / p.d_model;
	const uint d = gid % p.d_model;
	const ulong t_base = ulong(t) * ulong(p.hc_mult) * ulong(p.d_model) + ulong(d);
	float acc = 0.0f;
	for (uint c = 0u; c < p.hc_mult; c++) {
		const ulong idx = t_base + ulong(c) * ulong(p.d_model);
		acc = fma(xn[idx], sigmoid_f32(gate[idx]), acc);
	}
	mixed[gid] = acc / float(p.hc_mult);
}

/*
 * mhc_post_combine:
 *   res_hc[t, c, d] += (2.0f * sigmoid(inject[t, c])) * block_out[t, d]
 */
kernel void mhc_post_combine(device float             *res_hc    [[buffer(0)]],
			     device const float       *block_out [[buffer(1)]],
			     device const float       *inject    [[buffer(2)]],
			     constant MhcCombineParams &p        [[buffer(3)]],
			     uint gid                            [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;

	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	const float scale = 2.0f * sigmoid_f32(inject[tc]);
	res_hc[gid] = fma(scale, block_out[ulong(t) * ulong(p.d_model) + ulong(d)], res_hc[gid]);
}

kernel void mhc_mean_collapse(device const float        *res_hc [[buffer(0)]],
			      device float              *out    [[buffer(1)]],
			      constant MhcBroadcastParams &p    [[buffer(2)]],
			      uint gid                          [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.d_model;
	if (gid >= total)
		return;
	const uint t = gid / p.d_model;
	const uint d = gid % p.d_model;
	const ulong base = ulong(t) * ulong(p.hc_mult) * ulong(p.d_model) + ulong(d);
	float acc = 0.0f;
	for (uint c = 0u; c < p.hc_mult; c++)
		acc += res_hc[base + ulong(c) * ulong(p.d_model)];
	out[gid] = acc / float(p.hc_mult);
}

/* -------------------------------------------------------------------------- */
/* 12. Qwen4Exp QSA (Sparse Indexer Attention) Kernels                        */
/* -------------------------------------------------------------------------- */

kernel void qsa_write_raw_k(device const float       *k_idx     [[buffer(0)]],
			    device float             *idx_k_raw [[buffer(1)]],
			    constant QsaWriteRawParams &p       [[buffer(2)]],
			    uint gid                            [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.idx_dim;
	if (gid >= total)
		return;
	const uint t = gid / p.idx_dim;
	const uint d = gid % p.idx_dim;
	idx_k_raw[ulong(p.pos + t) * ulong(p.idx_dim) + ulong(d)] = k_idx[gid];
}

/*
 * qsa_pool_keys:
 *   Grid: (n_blocks, 1, 1) TGs, 128 threads
 *   Dynamic threadgroup(0): idx_dim * sizeof(float)
 *   For each block b = b_start + bi:
 *     mean_k = mean_{m=0..kpool-1} idx_k_raw[b*kpool + m]
 *     optional RMSNorm(mean_k, index_k_norm)
 *     NeoX RoPE at position (b * kpool)
 *     write to idx_k_pool[b]
 */
kernel void qsa_pool_keys(device const float    *idx_k_raw  [[buffer(0)]],
			  device const float    *k_norm_w   [[buffer(1)]],
			  device float          *idx_k_pool [[buffer(2)]],
			  constant QsaPoolParams &p         [[buffer(3)]],
			  threadgroup float     *k_sh       [[threadgroup(0)]],
			  uint bi                           [[threadgroup_position_in_grid]],
			  uint tid                          [[thread_index_in_threadgroup]],
			  uint tg_size                      [[threads_per_threadgroup]],
			  uint sg                           [[simdgroup_index_in_threadgroup]],
			  uint lane                         [[thread_index_in_simdgroup]],
			  uint n_sg                         [[simdgroups_per_threadgroup]])
{
	if (bi >= p.n_blocks)
		return;

	const uint b = p.b_start + bi;
	const ulong raw_base = ulong(b) * ulong(p.kpool) * ulong(p.idx_dim);
	const float inv_kp   = 1.0f / float(p.kpool);

	float ss = 0.0f;
	for (uint d = tid; d < p.idx_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint m = 0u; m < p.kpool; m++)
			acc += idx_k_raw[raw_base + ulong(m) * ulong(p.idx_dim) + ulong(d)];
		const float mv = acc * inv_kp;
		k_sh[d] = mv;
		ss = fma(mv, mv, ss);
	}

	if (p.has_norm != 0u) {
		ss = simd_sum(ss);
		threadgroup float tg_red[32];
		if (lane == 0u)
			tg_red[sg] = ss;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (sg == 0u) {
			float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
			v = simd_sum(v);
			if (lane == 0u)
				tg_red[0] = rsqrt(v / float(p.idx_dim) + p.eps);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const float inv = tg_red[0];
		for (uint d = tid; d < p.idx_dim; d += tg_size)
			k_sh[d] = k_sh[d] * inv * k_norm_w[d];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* NeoX RoPE at position b * kpool */
	const uint half_r = p.idx_rdim >> 1;
	const float pos_f = float(b * p.kpool);
	for (uint i = tid; i < half_r; i += tg_size) {
		const float freq = 1.0f / pow(p.rope_theta, 2.0f * float(i) / float(p.idx_rdim));
		const float ang  = pos_f * freq;
		const float c    = cos(ang);
		const float s    = sin(ang);
		const float x0   = k_sh[i];
		const float x1   = k_sh[i + half_r];
		k_sh[i]          = x0 * c - x1 * s;
		k_sh[i + half_r] = x0 * s + x1 * c;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	device float *dst = idx_k_pool + ulong(b) * ulong(p.idx_dim);
	for (uint d = tid; d < p.idx_dim; d += tg_size)
		dst[d] = k_sh[d];
}

/*
 * qsa_select_blocks:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   Scores all completed blocks b < (pos + t + 1) / kpool:
 *     score[b] = scale * sum_h max(0, dot(q_idx[t, h], idx_k_pool[b]))
 *   Selects top (indexer_top_k / kpool) block indices into sel_blocks[t, :].
 *   When seq_len <= indexer_top_k, writes sel_counts[t] = 0xFFFFFFFFu (dense sentinel).
 */
kernel void qsa_select_blocks(device const float      *q_idx      [[buffer(0)]],
			      device const float      *idx_k_pool [[buffer(1)]],
			      device float            *scores_buf [[buffer(2)]],
			      device uint             *sel_blocks [[buffer(3)]],
			      device uint             *sel_counts [[buffer(4)]],
			      constant QsaSelectParams &p         [[buffer(5)]],
			      uint t                              [[threadgroup_position_in_grid]],
			      uint tid                            [[thread_index_in_threadgroup]],
			      uint tg_size                        [[threads_per_threadgroup]],
			      uint sg                             [[simdgroup_index_in_threadgroup]],
			      uint lane                           [[thread_index_in_simdgroup]])
{
	if (t >= p.n_tokens)
		return;

	const uint seq_len = p.pos + t + 1u;
	if (seq_len <= p.top_k_tok) {
		if (tid == 0u)
			sel_counts[t] = 0xFFFFFFFFu;
		return;
	}

	const uint n_full_blocks = seq_len / p.kpool;
	const uint k_sel = min(p.n_select_blocks, n_full_blocks);
	device float *sc_row = scores_buf + ulong(t) * ulong(p.max_blocks);
	device const float *qt = q_idx + ulong(t) * ulong(p.idx_n_heads) * ulong(p.idx_dim);

	/* 1. Compute block scores in parallel over completed blocks */
	for (uint b = tid; b < n_full_blocks; b += tg_size) {
		device const float *kb = idx_k_pool + ulong(b) * ulong(p.idx_dim);
		float s_sum = 0.0f;
		for (uint h = 0u; h < p.idx_n_heads; h++) {
			device const float *qh = qt + ulong(h) * ulong(p.idx_dim);
			float d_acc = 0.0f;
			for (uint d = 0u; d < p.idx_dim; d++)
				d_acc = fma(qh[d], kb[d], d_acc);
			if (d_acc > 0.0f)
				s_sum += d_acc;
		}
		sc_row[b] = s_sum * p.scale;
	}
	threadgroup_barrier(mem_flags::mem_device);

	/* 2. Select top k_sel blocks (deterministic tie-break by smaller block id) */
	if (sg == 0u) {
		device uint *dst = sel_blocks + ulong(t) * ulong(p.n_select_blocks);
		for (uint k = 0u; k < k_sel; k++) {
			float best_v = -INFINITY;
			uint  best_b = 0xFFFFFFFFu;
			for (uint b = lane; b < n_full_blocks; b += 32u) {
				const float v = sc_row[b];
				if (v > best_v || (v == best_v && b < best_b)) {
					best_v = v;
					best_b = b;
				}
			}
			for (ushort delta = 16u; delta > 0u; delta >>= 1) {
				const float ov = simd_shuffle_down(best_v, delta);
				const uint  ob = simd_shuffle_down(best_b, delta);
				if (ov > best_v || (ov == best_v && ob < best_b)) {
					best_v = ov;
					best_b = ob;
				}
			}
			if (lane == 0u) {
				if (best_b < n_full_blocks) {
					sc_row[best_b] = -INFINITY;
					dst[k] = best_b;
				} else {
					dst[k] = 0u;
				}
			}
			simdgroup_barrier(mem_flags::mem_device);
		}
		if (lane == 0u)
			sel_counts[t] = k_sel;
	}
}

/*
 * gqa_attention_sparse:
 *   Grid: (n_heads, n_tokens, 1) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): 4 * head_dim * sizeof(float)
 */
kernel void gqa_attention_sparse(device const float          *q            [[buffer(0)]],
				 device const uchar          *k_pool       [[buffer(1)]],
				 device const uchar          *v_pool       [[buffer(2)]],
				 device const float          *gate         [[buffer(3)]],
				 device const uint           *sel_blocks   [[buffer(4)]],
				 device const uint           *sel_counts   [[buffer(5)]],
				 device const uint           *block_tables [[buffer(6)]],
				 device float                *out          [[buffer(7)]],
				 constant QsaSparseAttnParams &p           [[buffer(8)]],
				 threadgroup float           *tg_o         [[threadgroup(0)]],
				 uint2 tgid                                [[threadgroup_position_in_grid]],
				 uint  tid                                 [[thread_index_in_threadgroup]],
				 uint2 tg_size2                            [[threads_per_threadgroup]],
				 uint  sg                                  [[simdgroup_index_in_threadgroup]],
				 uint  lane                                [[thread_index_in_simdgroup]],
				 uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint hd        = p.head_dim;
	const uint seq_len   = p.pos + t + 1u;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);

	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	const uint k_sel         = sel_counts[t];
	const bool is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint n_full_blocks = seq_len / p.kpool;
	const uint tail_start    = n_full_blocks * p.kpool;
	const uint tail_len      = seq_len - tail_start;
	const uint sel_toks      = is_dense ? seq_len : (k_sel * p.kpool);
	const uint total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	device const uint *my_blocks = sel_blocks + ulong(t) * ulong(p.max_select_blocks);

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint u = sg; u < total_attend; u += n_sg) {
		uint s = u;
		if (!is_dense) {
			if (u < sel_toks)
				s = my_blocks[u / p.kpool] * p.kpool + (u % p.kpool);
			else
				s = tail_start + (u - sel_toks);
		}
		const uint phys = bt[s >> 4];
		const uint off_in_blk = s & 15u;
		device const uchar *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
		device const uchar *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);

		float d_acc = 0.0f;
		for (uint i = lane; i < hd; i += 32u)
			d_acc = fma(qh[i], kv_load_elem(p.kv_type_k, ks, i), d_acc);
		const float sc = simd_sum(d_acc) * p.scale;

		const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
		const float w     = exp(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = fma(w, kv_load_elem(p.kv_type_v, vs, i), my_o[i] * alpha);
	}

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (p.has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 13. Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) Kernels                */
/* -------------------------------------------------------------------------- */

/*
 * ple_gate_value:
 *   Grid: (hc_mult * n_groups, n_tokens, 1) TGs, <= 256 threads
 *   Grouped RMSNorm on ple_key & hidden -> signed-sqrt sigmoid gate -> ple_value * gate
 */
kernel void ple_gate_value(device const float         *ple_key   [[buffer(0)]],
			   device const float         *ple_val   [[buffer(1)]],
			   device const float         *hidden    [[buffer(2)]],
			   device const float         *k_norm_w  [[buffer(3)]],
			   device const float         *h_norm_w  [[buffer(4)]],
			   device float               *gated_out [[buffer(5)]],
			   constant PleGateValueParams &p        [[buffer(6)]],
			   uint2 tgid                            [[threadgroup_position_in_grid]],
			   uint  tid                             [[thread_index_in_threadgroup]],
			   uint2 tg_size2                        [[threads_per_threadgroup]],
			   uint  sg                              [[simdgroup_index_in_threadgroup]],
			   uint  lane                            [[thread_index_in_simdgroup]],
			   uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint cg = tgid.x;
	const uint t  = tgid.y;
	if (cg >= p.hc_mult * p.n_groups || t >= p.n_tokens)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint c         = cg / p.n_groups;
	const uint g         = cg % p.n_groups;
	const uint group_dim = p.d_model / p.n_groups;
	const uint key_c     = (p.key_streams > 1u) ? c : 0u;

	const ulong g_off = ulong(g) * ulong(group_dim);
	device const float *kv = ple_key + (ulong(t) * ulong(p.key_streams) + ulong(key_c)) * ulong(p.d_model) + g_off;
	device const float *hv = hidden  + (ulong(t) * ulong(p.hc_mult)     + ulong(c))     * ulong(p.d_model) + g_off;
	device const float *vv = ple_val +  ulong(t) * ulong(p.d_model) + g_off;
	device float       *dv = gated_out + (ulong(t) * ulong(p.hc_mult) + ulong(c)) * ulong(p.d_model) + g_off;

	threadgroup float tg_k[32];
	threadgroup float tg_h[32];
	threadgroup float tg_dot[32];

	float k_ss = 0.0f;
	float h_ss = 0.0f;
	for (uint i = tid; i < group_dim; i += tg_size) {
		const float kf = kv[i];
		const float hf = hv[i];
		k_ss = fma(kf, kf, k_ss);
		h_ss = fma(hf, hf, h_ss);
	}
	k_ss = simd_sum(k_ss);
	h_ss = simd_sum(h_ss);
	if (lane == 0u) {
		tg_k[sg] = k_ss;
		tg_h[sg] = h_ss;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vk = (lane < n_sg) ? tg_k[lane] : 0.0f;
		float vh = (lane < n_sg) ? tg_h[lane] : 0.0f;
		vk = simd_sum(vk);
		vh = simd_sum(vh);
		if (lane == 0u) {
			tg_k[0] = rsqrt(vk / float(group_dim) + p.eps);
			tg_h[0] = rsqrt(vh / float(group_dim) + p.eps);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float k_inv = tg_k[0];
	const float h_inv = tg_h[0];
	const ulong kn_base = (p.k_norm_per_stream != 0u ? ulong(c) * ulong(p.d_model) : 0ul) + g_off;
	const ulong hn_base = (p.h_norm_per_stream != 0u ? ulong(c) * ulong(p.d_model) : 0ul) + g_off;

	float dot_kh = 0.0f;
	for (uint i = tid; i < group_dim; i += tg_size) {
		float kn = kv[i] * k_inv;
		float hn = hv[i] * h_inv;
		if (p.has_k_norm != 0u)
			kn *= k_norm_w[kn_base + i];
		if (p.has_h_norm != 0u)
			hn *= h_norm_w[hn_base + i];
		dot_kh = fma(kn, hn, dot_kh);
	}
	dot_kh = simd_sum(dot_kh);
	if (lane == 0u)
		tg_dot[sg] = dot_kh;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vd = (lane < n_sg) ? tg_dot[lane] : 0.0f;
		vd = simd_sum(vd);
		if (lane == 0u) {
			const float z = vd * rsqrt(float(group_dim));
			const float sgn = (z > 0.0f) ? 1.0f : ((z < 0.0f) ? -1.0f : 0.0f);
			tg_dot[0] = sigmoid_f32(sgn * sqrt(max(fabs(z), 1e-6f)));
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float gate = tg_dot[0];
	for (uint i = tid; i < group_dim; i += tg_size)
		dv[i] = vv[i] * gate;
}

/*
 * ple_dilated_conv1d_silu:
 *   Grid: 1D over ch in [0, channels)
 *   Dilated causal depthwise conv1d (dilation = ple_ngram_size) with rolling
 *   ple_conv_state [channels, (conv_k - 1) * dilation] + optional hist_ple_conv[slot].
 */
kernel void ple_dilated_conv1d_silu(device const float    *x_in          [[buffer(0)]],
				    device const float    *conv_w        [[buffer(1)]],
				    device float          *conv_state    [[buffer(2)]],
				    device float          *x_out         [[buffer(3)]],
				    constant PleConvParams &p            [[buffer(4)]],
				    device float          *hist_ple_conv [[buffer(5)]],
				    uint ch                              [[thread_position_in_grid]])
{
	if (ch >= p.channels)
		return;

	const uint conv_k   = p.conv_k;
	const uint dil      = (p.dilation > 0u) ? p.dilation : 1u;
	const uint hist_len = (conv_k > 1u) ? ((conv_k - 1u) * dil) : 0u;
	const ulong slot_stride = ulong(p.channels) * ulong(hist_len);
	device const float *wc = conv_w + ulong(ch) * ulong(conv_k);
	device float       *cs = conv_state + ulong(ch) * ulong(hist_len);

	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx   = ulong(t) * ulong(p.channels) + ulong(ch);
		const float x_cur = x_in[idx];
		float acc = 0.0f;
		if (hist_len > 0u) {
			for (uint m = 0u; m + 1u < conv_k; m++)
				acc = fma(cs[m * dil], wc[m], acc);
			acc = fma(x_cur, wc[conv_k - 1u], acc);
			for (uint i = 0u; i + 1u < hist_len; i++)
				cs[i] = cs[i + 1u];
			cs[hist_len - 1u] = x_cur;
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_ple_conv + ulong(slot) * slot_stride + ulong(ch) * ulong(hist_len);
				for (uint i = 0u; i < hist_len; i++)
					hs[i] = cs[i];
			}
		} else {
			acc = x_cur * wc[0];
		}
		x_out[idx] = silu_f32(acc);
	}
}

kernel void ple_add_residual(device float         *hidden   [[buffer(0)]],
			     device const float   *gated    [[buffer(1)]],
			     device const float   *conv_out [[buffer(2)]],
			     constant PleAddParams &p       [[buffer(3)]],
			     uint gid                       [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;

	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	const ulong c_idx = (p.conv_streams > 1u)
			    ? ulong(gid)
			    : (ulong(t) * ulong(p.d_model) + ulong(d));
	hidden[gid] += gated[gid] + conv_out[c_idx];
}

/* -------------------------------------------------------------------------- */
/* Cinder Scope residual-stream activation steering                           */
/*   Grid: (hc_mult, 1, 1) threadgroups of 256 threads per token row.         */
/*   steer_buf packs remove_basis[0..n_remove-1] then optional add_vec.       */
/* -------------------------------------------------------------------------- */

kernel void scope_steer_apply_row(device float              *hidden    [[buffer(0)]],
				  device const float        *steer_buf [[buffer(1)]],
				  constant ScopeSteerParams &p         [[buffer(2)]],
				  uint tgid                            [[threadgroup_position_in_grid]],
				  uint tid                             [[thread_index_in_threadgroup]],
				  uint tg_size                         [[threads_per_threadgroup]],
				  uint sg                              [[simdgroup_index_in_threadgroup]],
				  uint lane                            [[thread_index_in_simdgroup]],
				  uint n_sg                            [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.hc_mult || p.d_model == 0u)
		return;

	device float *row = hidden + (ulong(p.row_offset) * ulong(p.hc_mult) + ulong(tgid)) * ulong(p.d_model);
	threadgroup float tg_sum[32];

	for (uint k = 0u; k < p.n_remove; k++) {
		device const float *u = steer_buf + ulong(k) * ulong(p.d_model);
		float acc = 0.0f;
		for (uint i = tid; i < p.d_model; i += tg_size)
			acc = fma(row[i], u[i], acc);

		acc = simd_sum(acc);
		if (lane == 0u)
			tg_sum[sg] = acc;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
			val = simd_sum(val);
			if (lane == 0u)
				tg_sum[0] = val;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		const float proj = tg_sum[0];
		for (uint i = tid; i < p.d_model; i += tg_size)
			row[i] -= proj * u[i];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (p.has_add != 0u) {
		device const float *add_vec = steer_buf + ulong(p.n_remove) * ulong(p.d_model);
		for (uint i = tid; i < p.d_model; i += tg_size)
			row[i] += add_vec[i];
	}
}

/* -------------------------------------------------------------------------- */
/* GPU token sampling (Ring 1): 2-stage exact greedy / top-k + top-p sampler  */
/*   Pass 1: grid (64, out_tokens, 1), tg (256, 1, 1)                         */
/*   Pass 2: grid (1,  out_tokens, 1), tg (64,  1, 1)                         */
/* -------------------------------------------------------------------------- */

struct GpuSampleSpec {
	float temperature;
	uint  top_k;
	float top_p;
	float u;
};

struct GpuSampleParams {
	uint vocab_size;
	uint out_tokens;
	uint pad0;
	uint pad1;
};

constant uint kGpuSampleBlocks     = 64u;
constant uint kGpuSampleMaxTopK    = 64u;
constant uint kGpuSampleInvalidIdx = 0xFFFFFFFFu;

/* Bitwise IEEE-754 predicates remain exact when Metal fast-math is enabled. */
inline bool gs_isnan(float v)
{
	return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool gs_isfinite(float v)
{
	return (as_type<uint>(v) & 0x7FFFFFFFu) < 0x7F800000u;
}

inline bool gs_is_pos_inf(float v)
{
	return as_type<uint>(v) == 0x7F800000u;
}

inline void gs_tg_argmax(float l_val,
			 uint  l_idx,
			 uint  sg,
			 uint  lane,
			 uint  n_sg,
			 threadgroup float *tg_val,
			 threadgroup uint  *tg_idx,
			 thread float &out_val,
			 thread uint  &out_idx)
{
	const float sg_val = simd_max(l_val);
	const uint  sg_idx = simd_min((l_idx != kGpuSampleInvalidIdx && l_val == sg_val)
					      ? l_idx : kGpuSampleInvalidIdx);
	if (lane == 0u) {
		tg_val[sg] = sg_val;
		tg_idx[sg] = sg_idx;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const float v  = (lane < n_sg) ? tg_val[lane] : -INFINITY;
		const uint  i  = (lane < n_sg) ? tg_idx[lane] : kGpuSampleInvalidIdx;
		const float gv = simd_max(v);
		const uint  gi = simd_min((i != kGpuSampleInvalidIdx && v == gv)
						  ? i : kGpuSampleInvalidIdx);
		if (lane == 0u) {
			tg_val[0] = gv;
			tg_idx[0] = gi;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	out_val = tg_val[0];
	out_idx = tg_idx[0];
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float gs_tg_max(float l_val,
		       uint  sg,
		       uint  lane,
		       uint  n_sg,
		       threadgroup float *tg_buf)
{
	const float sg_v = simd_max(l_val);
	if (lane == 0u)
		tg_buf[sg] = sg_v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const float v  = (lane < n_sg) ? tg_buf[lane] : -INFINITY;
		const float gv = simd_max(v);
		if (lane == 0u)
			tg_buf[0] = gv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float res = tg_buf[0];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return res;
}

inline float gs_tg_sum_f32(float l_val,
			   uint  sg,
			   uint  lane,
			   uint  n_sg,
			   threadgroup float *tg_buf)
{
	const float sg_v = simd_sum(l_val);
	if (lane == 0u)
		tg_buf[sg] = sg_v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const float v  = (lane < n_sg) ? tg_buf[lane] : 0.0f;
		const float gv = simd_sum(v);
		if (lane == 0u)
			tg_buf[0] = gv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float res = tg_buf[0];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return res;
}

inline uint gs_tg_sum_u32(uint l_val,
			  uint sg,
			  uint lane,
			  uint n_sg,
			  threadgroup uint *tg_buf)
{
	const uint sg_v = simd_sum(l_val);
	if (lane == 0u)
		tg_buf[sg] = sg_v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const uint v  = (lane < n_sg) ? tg_buf[lane] : 0u;
		const uint gv = simd_sum(v);
		if (lane == 0u)
			tg_buf[0] = gv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const uint res = tg_buf[0];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return res;
}

kernel void gpu_sample_pass1(device const float         *logits   [[buffer(0)]],
			     device const GpuSampleSpec *specs    [[buffer(1)]],
			     device float               *blk_max  [[buffer(2)]],
			     device float               *blk_sum  [[buffer(3)]],
			     device float               *blk_vals [[buffer(4)]],
			     device uint                *blk_ids  [[buffer(5)]],
			     constant GpuSampleParams   &p        [[buffer(6)]],
			     uint2 tgid                           [[threadgroup_position_in_grid]],
			     uint tid                             [[thread_index_in_threadgroup]],
			     uint2 tg_size2                       [[threads_per_threadgroup]],
			     uint sg                              [[simdgroup_index_in_threadgroup]],
			     uint lane                            [[thread_index_in_simdgroup]],
			     uint n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint tg_size = tg_size2.x;
	const uint b       = tgid.x;
	const uint row     = tgid.y;
	if (b >= kGpuSampleBlocks || row >= p.out_tokens)
		return;

	const uint V = p.vocab_size;
	const GpuSampleSpec spec = specs[row];
	const bool greedy = !(gs_isfinite(spec.temperature) && spec.temperature > 0.0f);

	const uint block_size = (V + kGpuSampleBlocks - 1u) / kGpuSampleBlocks;
	const uint start      = min(b * block_size, V);
	const uint end        = min(start + block_size, V);
	device const float *row_logits = logits + ulong(row) * ulong(V);
	const ulong blk_off  = ulong(row) * ulong(kGpuSampleBlocks) + ulong(b);
	const ulong cand_off = blk_off * ulong(kGpuSampleMaxTopK);

	threadgroup float tg_val[32];
	threadgroup uint  tg_idx[32];

	if (greedy) {
		float l_val = -INFINITY;
		uint  l_idx = kGpuSampleInvalidIdx;
		for (uint i = start + tid; i < end; i += tg_size) {
			const float v = row_logits[i];
			if (gs_isnan(v))
				continue;
			if (l_idx == kGpuSampleInvalidIdx || v > l_val) {
				l_val = v;
				l_idx = i;
			}
		}
		float b_val = -INFINITY;
		uint  b_idx = kGpuSampleInvalidIdx;
		gs_tg_argmax(l_val, l_idx, sg, lane, n_sg, tg_val, tg_idx, b_val, b_idx);
		if (tid == 0u) {
			blk_vals[cand_off] = b_val;
			blk_ids[cand_off]  = b_idx;
		}
		return;
	}

	const uint k_cap = min(V, max(1u, min(spec.top_k, kGpuSampleMaxTopK)));

	float t_max        = -INFINITY;
	bool  t_has_finite = false;
	uint  t_pos_inf    = 0u;
	for (uint i = start + tid; i < end; i += tg_size) {
		const float v = row_logits[i];
		if (gs_is_pos_inf(v)) {
			t_pos_inf++;
		} else if (gs_isfinite(v)) {
			if (!t_has_finite || v > t_max) {
				t_max        = v;
				t_has_finite = true;
			}
		}
	}
	const uint  b_pos_inf = gs_tg_sum_u32(t_pos_inf, sg, lane, n_sg, tg_idx);
	const float b_max     = gs_tg_max(t_max, sg, lane, n_sg, tg_val);
	const float inv_t     = precise::divide(1.0f, spec.temperature);

	if (b_pos_inf > 0u) {
		if (tid == 0u) {
			blk_max[blk_off] = INFINITY;
			blk_sum[blk_off] = float(b_pos_inf);
		}
	} else if (!gs_isfinite(b_max)) {
		if (tid == 0u) {
			blk_max[blk_off] = -INFINITY;
			blk_sum[blk_off] = 0.0f;
		}
	} else {
		float t_sum = 0.0f;
		for (uint i = start + tid; i < end; i += tg_size) {
			const float v = row_logits[i];
			if (gs_isfinite(v)) {
				const float e = precise::exp((v - b_max) * inv_t);
				if (gs_isfinite(e) && e > 0.0f)
					t_sum += e;
			}
		}
		const float b_sum = gs_tg_sum_f32(t_sum, sg, lane, n_sg, tg_val);
		if (tid == 0u) {
			blk_max[blk_off] = b_max;
			blk_sum[blk_off] = b_sum;
		}
	}

	float prev_val = INFINITY;
	uint  prev_idx = kGpuSampleInvalidIdx;
	for (uint r = 0u; r < k_cap; r++) {
		float l_val = -INFINITY;
		uint  l_idx = kGpuSampleInvalidIdx;
		for (uint i = start + tid; i < end; i += tg_size) {
			const float v = row_logits[i];
			if (gs_isnan(v))
				continue;
			if (r > 0u && (v > prev_val || (v == prev_val && i <= prev_idx)))
				continue;
			if (l_idx == kGpuSampleInvalidIdx || v > l_val) {
				l_val = v;
				l_idx = i;
			}
		}
		float b_val = -INFINITY;
		uint  b_idx = kGpuSampleInvalidIdx;
		gs_tg_argmax(l_val, l_idx, sg, lane, n_sg, tg_val, tg_idx, b_val, b_idx);
		if (b_idx == kGpuSampleInvalidIdx) {
			if (tid == 0u) {
				for (uint rr = r; rr < k_cap; rr++) {
					blk_vals[cand_off + rr] = -INFINITY;
					blk_ids[cand_off + rr]  = kGpuSampleInvalidIdx;
				}
			}
			break;
		}
		if (tid == 0u) {
			blk_vals[cand_off + r] = b_val;
			blk_ids[cand_off + r]  = b_idx;
		}
		prev_val = b_val;
		prev_idx = b_idx;
	}
}

kernel void gpu_sample_pass2(device const GpuSampleSpec *specs      [[buffer(0)]],
			     device const float         *blk_max    [[buffer(1)]],
			     device const float         *blk_sum    [[buffer(2)]],
			     device const float         *blk_vals   [[buffer(3)]],
			     device const uint          *blk_ids    [[buffer(4)]],
			     device int                 *out_tokens [[buffer(5)]],
			     constant GpuSampleParams   &p          [[buffer(6)]],
			     uint2 tgid                             [[threadgroup_position_in_grid]],
			     uint tid                               [[thread_index_in_threadgroup]],
			     uint sg                                [[simdgroup_index_in_threadgroup]],
			     uint lane                              [[thread_index_in_simdgroup]],
			     uint n_sg                              [[simdgroups_per_threadgroup]])
{
	const uint row = tgid.y;
	if (row >= p.out_tokens || tid >= kGpuSampleBlocks)
		return;

	const uint V = p.vocab_size;
	const GpuSampleSpec spec = specs[row];
	const bool greedy = !(gs_isfinite(spec.temperature) && spec.temperature > 0.0f);
	const ulong blk_base     = ulong(row) * ulong(kGpuSampleBlocks);
	const ulong my_cand_base = (blk_base + ulong(tid)) * ulong(kGpuSampleMaxTopK);

	threadgroup float tg_val[32];
	threadgroup uint  tg_idx[32];

	if (greedy || V == 0u) {
		const float l_val = (V > 0u) ? blk_vals[my_cand_base] : -INFINITY;
		const uint  l_idx = (V > 0u) ? blk_ids[my_cand_base]  : kGpuSampleInvalidIdx;
		float g_val = -INFINITY;
		uint  g_idx = kGpuSampleInvalidIdx;
		gs_tg_argmax(l_val, l_idx, sg, lane, n_sg, tg_val, tg_idx, g_val, g_idx);
		if (tid == 0u)
			out_tokens[row] = (g_idx == kGpuSampleInvalidIdx) ? 0 : int(g_idx);
		return;
	}

	const float bm = blk_max[blk_base + ulong(tid)];
	const float bs = blk_sum[blk_base + ulong(tid)];
	const float g_max = gs_tg_max(bm, sg, lane, n_sg, tg_val);

	if (!gs_isfinite(g_max) && !gs_is_pos_inf(g_max)) {
		const float l_val = blk_vals[my_cand_base];
		const uint  l_idx = blk_ids[my_cand_base];
		float g_val = -INFINITY;
		uint  g_idx = kGpuSampleInvalidIdx;
		gs_tg_argmax(l_val, l_idx, sg, lane, n_sg, tg_val, tg_idx, g_val, g_idx);
		if (tid == 0u)
			out_tokens[row] = (g_idx == kGpuSampleInvalidIdx) ? 0 : int(g_idx);
		return;
	}

	const float inv_t = precise::divide(1.0f, spec.temperature);
	float contrib = 0.0f;
	if (gs_is_pos_inf(g_max))
		contrib = gs_is_pos_inf(bm) ? bs : 0.0f;
	else if (gs_isfinite(bm))
		contrib = bs * precise::exp((bm - g_max) * inv_t);
	const float g_sum = gs_tg_sum_f32(contrib, sg, lane, n_sg, tg_val);

	const uint k_cap = min(V, max(1u, min(spec.top_k, kGpuSampleMaxTopK)));
	threadgroup float tg_top_vals[64];
	threadgroup uint  tg_top_ids[64];

	uint  cursor  = 0u;
	float cur_val = blk_vals[my_cand_base];
	uint  cur_idx = blk_ids[my_cand_base];
	uint  found_k = 0u;

	for (uint r = 0u; r < k_cap; r++) {
		float best_val = -INFINITY;
		uint  best_idx = kGpuSampleInvalidIdx;
		gs_tg_argmax(cur_val, cur_idx, sg, lane, n_sg, tg_val, tg_idx, best_val, best_idx);
		if (best_idx == kGpuSampleInvalidIdx)
			break;
		if (tid == 0u) {
			tg_top_vals[r] = best_val;
			tg_top_ids[r]  = best_idx;
		}
		found_k = r + 1u;
		if (cur_idx == best_idx) {
			cursor++;
			if (cursor < k_cap) {
				cur_val = blk_vals[my_cand_base + ulong(cursor)];
				cur_idx = blk_ids[my_cand_base + ulong(cursor)];
			} else {
				cur_val = -INFINITY;
				cur_idx = kGpuSampleInvalidIdx;
			}
		}
	}

	if (tid != 0u)
		return;

	if (!(g_sum > 0.0f) || !gs_isfinite(g_sum) || found_k == 0u) {
		out_tokens[row] = (found_k > 0u && tg_top_ids[0] != kGpuSampleInvalidIdx)
					  ? int(tg_top_ids[0]) : 0;
		return;
	}

	float p_arr[64];
	const float inv_sum = precise::divide(1.0f, g_sum);
	const bool  has_inf = gs_is_pos_inf(g_max);
	for (uint r = 0u; r < found_k; r++) {
		if (has_inf) {
			p_arr[r] = gs_is_pos_inf(tg_top_vals[r]) ? inv_sum : 0.0f;
		} else {
			const float v = tg_top_vals[r];
			float e = 0.0f;
			if (gs_isfinite(v)) {
				e = precise::exp((v - g_max) * inv_t);
				if (!gs_isfinite(e) || !(e > 0.0f))
					e = 0.0f;
			}
			p_arr[r] = e * inv_sum;
		}
	}

	uint keep = found_k;
	if (gs_isfinite(spec.top_p) && spec.top_p > 0.0f && spec.top_p < 1.0f && keep > 1u) {
		float cum = 0.0f;
		uint new_keep = 0u;
		for (uint r = 0u; r < keep; r++) {
			cum += p_arr[r];
			new_keep = r + 1u;
			if (cum >= spec.top_p)
				break;
		}
		keep = max(1u, new_keep);
	}

	float norm_sum = 0.0f;
	for (uint r = 0u; r < keep; r++)
		norm_sum += p_arr[r];
	if (!(norm_sum > 0.0f) || !gs_isfinite(norm_sum)) {
		out_tokens[row] = int(tg_top_ids[0]);
		return;
	}

	for (uint i = 1u; i < keep; i++) {
		const float key_p  = p_arr[i];
		const uint  key_id = tg_top_ids[i];
		uint j = i;
		while (j > 0u && tg_top_ids[j - 1u] > key_id) {
			p_arr[j]      = p_arr[j - 1u];
			tg_top_ids[j] = tg_top_ids[j - 1u];
			j--;
		}
		p_arr[j]      = key_p;
		tg_top_ids[j] = key_id;
	}

	const float inv_norm = precise::divide(1.0f, norm_sum);
	float cum = 0.0f;
	int last_nonzero = int(tg_top_ids[0]);
	int chosen = last_nonzero;
	bool picked = false;
	for (uint r = 0u; r < keep; r++) {
		const float pr = p_arr[r] * inv_norm;
		if (pr > 0.0f) {
			last_nonzero = int(tg_top_ids[r]);
			cum += pr;
			if (spec.u < cum) {
				chosen = last_nonzero;
				picked = true;
				break;
			}
		}
	}
	out_tokens[row] = picked ? chosen : last_nonzero;
}
