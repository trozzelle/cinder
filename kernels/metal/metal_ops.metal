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
 *       quant_fitq.metal (zero-copy 2-4 plane native FITQ v1.0: t2..t6, plain8, int8row, packedrow)
 *       quant_awq_gptq.metal (zero-copy 2-4 plane native AutoAWQ gemm/gemv & AutoGPTQ/GPTQModel 4/8-bit)
 *   - Inkling 2 (inkling2_loop) architecture kernels: inkling2_ops.metal
 */

#include <metal_stdlib>
using namespace metal;

#include "shared/metal_params.h"
#include "metal/core/metal_common.metal"
#include "metal/core/metal_mma.metal"
#include "metal/quant/quant_ggml.metal"
#include "metal/quant/quant_mlx.metal"
#include "metal/quant/quant_fp8.metal"
#include "metal/quant/quant_exl3.metal"
#include "metal/quant/quant_fp4.metal"
#include "metal/quant/quant_fitq.metal"
#include "metal/quant/quant_awq_gptq.metal"
#include "metal/modalities/inkling2_ops.metal"
#include "metal/models/lora_ops.metal"
#include "metal/models/head_screen_ops.metal"
#include "metal/models/dflash2_ops.metal"
#include "metal/models/eagle3_ops.metal"

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1) threadgroups, <= 256 threads per threadgroup       */
/* -------------------------------------------------------------------------- */

inline float rmsnorm_row_inv(device const float *xr,
			     uint                dim,
			     float               eps,
			     threadgroup float  *tg_sum,
			     uint                tid,
			     uint                tg_size,
			     uint                sg,
			     uint                lane,
			     uint                n_sg)
{
	float ss = 0.0f;
	for (uint i = tid; i < dim; i += tg_size) {
		const float v = xr[i];
		ss = fma(v, v, ss);
	}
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
	threadgroup float tg_sum[32];
	const float inv = rmsnorm_row_inv(xr, p.dim, p.eps, tg_sum, tid, tg_size, sg, lane, n_sg);
	for (uint i = tid; i < p.dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

kernel void rmsnorm_unit(device const float    *x   [[buffer(0)]],
			 device float          *out [[buffer(1)]],
			 constant RmsNormParams &p  [[buffer(2)]],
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
	threadgroup float tg_sum[32];
	const float inv = rmsnorm_row_inv(xr, p.dim, p.eps, tg_sum, tid, tg_size, sg, lane, n_sg);
	for (uint i = tid; i < p.dim; i += tg_size)
		yr[i] = xr[i] * inv;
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

kernel void split_qkv_rows(device const float      *qkv [[buffer(0)]],
			   device float            *q   [[buffer(1)]],
			   device float            *k   [[buffer(2)]],
			   device float            *v   [[buffer(3)]],
			   constant SplitQkvParams &p   [[buffer(4)]],
			   uint gid                     [[thread_position_in_grid]])
{
	const uint row_dim = p.q_dim + 2u * p.kv_dim;
	const ulong total  = ulong(p.n_tokens) * ulong(row_dim);
	if (ulong(gid) >= total)
		return;

	const uint t = gid / row_dim;
	const uint c = gid - t * row_dim;
	if (c < p.q_dim) {
		q[ulong(t) * ulong(p.q_dim) + ulong(c)] = qkv[gid];
	} else if (c < p.q_dim + p.kv_dim) {
		k[ulong(t) * ulong(p.kv_dim) + ulong(c - p.q_dim)] = qkv[gid];
	} else {
		v[ulong(t) * ulong(p.kv_dim) + ulong(c - p.q_dim - p.kv_dim)] = qkv[gid];
	}
}

kernel void split_pair_rows(device const float       *ab  [[buffer(0)]],
			    device float             *a   [[buffer(1)]],
			    device float             *b   [[buffer(2)]],
			    constant SplitPairParams &p   [[buffer(3)]],
			    uint gid                      [[thread_position_in_grid]])
{
	const uint row_dim = p.a_dim + p.b_dim;
	const ulong total  = ulong(p.n_tokens) * ulong(row_dim);
	if (ulong(gid) >= total)
		return;

	const uint t = gid / row_dim;
	const uint c = gid - t * row_dim;
	if (c < p.a_dim) {
		a[ulong(t) * ulong(p.a_dim) + ulong(c)] = ab[gid];
	} else {
		b[ulong(t) * ulong(p.b_dim) + ulong(c - p.a_dim)] = ab[gid];
	}
}

inline void rope_apply_pair(device float       *vec,
			    uint                t,
			    uint                h,
			    uint                i,
			    uint                pos_t,
			    device const float *inv_freq,
			    constant RopeParams &p)
{
	const uint half_r = p.rotary_dim >> 1;
	const float ang  = float(pos_t) * inv_freq[i];
	const float c    = cos(ang) * p.mscale;
	const float s    = sin(ang) * p.mscale;

	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
	const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
	const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

kernel void rope_apply(device float       *vec      [[buffer(0)]],
		       device const float *inv_freq [[buffer(1)]],
		       constant RopeParams &p       [[buffer(2)]],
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
	rope_apply_pair(vec, t, h, i, p.pos + t, inv_freq, p);
}

kernel void rope_apply_batched(device float        *vec       [[buffer(0)]],
			       constant uint       *positions [[buffer(1)]],
			       device const float  *inv_freq  [[buffer(2)]],
			       constant RopeParams &p         [[buffer(3)]],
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
	rope_apply_pair(vec, t, h, i, positions[t], inv_freq, p);
}

/*
 * rope_apply_mrope: 3D multimodal RoPE for an explicit prefill chunk. Rotary pair i of token t
 * is rotated by pos_3d[t * 3 + axis_lut[i]] (axis 0 = T, 1 = H, 2 = W), clamped to >= 0, with
 * the same inv_freq table, mscale and NeoX / interleaved pairing as rope_apply (and CpuRefBackend).
 */
kernel void rope_apply_mrope(device float          *vec      [[buffer(0)]],
			     device const float    *inv_freq [[buffer(1)]],
			     device const int      *pos_3d   [[buffer(2)]],
			     device const uchar    *axis_lut [[buffer(3)]],
			     constant RopeMropeParams &p     [[buffer(4)]],
			     uint gid                        [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total  = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;

	const int   pos = max(0, pos_3d[ulong(t) * 3ul + ulong(axis_lut[i])]);
	const float ang = float(pos) * inv_freq[i];
	const float c   = cos(ang) * p.mscale;
	const float s   = sin(ang) * p.mscale;

	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
	const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
	const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

/*
 * q_attn_temp_scale: position-dependent Q temperature scaling (Llama 4 NoPE / Mistral 3):
 *   tau(pos) = 1.0 + attn_temp_scale * log1p(floor((pos + attn_temp_pos_offset) / attn_temp_floor_scale))
 */
kernel void q_attn_temp_scale(device float             *q         [[buffer(0)]],
			      constant uint            *positions [[buffer(1)]],
			      constant QAttnTempParams &p         [[buffer(2)]],
			      uint gid                            [[thread_position_in_grid]])
{
	const uint  row_dim = p.n_heads * p.head_dim;
	const ulong total   = ulong(p.n_tokens) * ulong(row_dim);
	if (ulong(gid) >= total || p.attn_temp_scale <= 0.0f || p.attn_temp_floor_scale <= 0.0f)
		return;

	const uint  t      = gid / row_dim;
	const uint  pos    = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);
	const float bucket = floor((float(pos) + p.attn_temp_pos_offset) / p.attn_temp_floor_scale);
	const float mult   = 1.0f + p.attn_temp_scale * log(1.0f + bucket);
	q[gid] *= mult;
}

/*
 * inject_hidden_rows / add_hidden_rows: row r of emb [n_rows, d_model] overwrites (or is added
 * to) hidden row row_indices[r], broadcast across all hc_mult residual streams. Row indices must
 * be unique; out-of-chunk rows are skipped.
 */
kernel void inject_hidden_rows(device float            *hidden      [[buffer(0)]],
			       device const uint       *row_indices [[buffer(1)]],
			       device const float      *emb         [[buffer(2)]],
			       constant InjectRowsParams &p         [[buffer(3)]],
			       uint gid                             [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_rows) * ulong(p.hc_mult) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const uint  d   = gid % p.d_model;
	const uint  rc  = gid / p.d_model;
	const uint  c   = rc % p.hc_mult;
	const uint  r   = rc / p.hc_mult;
	const uint  row = row_indices[r];
	if (row >= p.n_tokens)
		return;
	const ulong dst = (ulong(row) * ulong(p.hc_mult) + ulong(c)) * ulong(p.d_model) + ulong(d);
	hidden[dst] = emb[ulong(r) * ulong(p.d_model) + ulong(d)];
}

kernel void add_hidden_rows(device float            *hidden      [[buffer(0)]],
			    device const uint       *row_indices [[buffer(1)]],
			    device const float      *emb         [[buffer(2)]],
			    constant InjectRowsParams &p         [[buffer(3)]],
			    uint gid                             [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_rows) * ulong(p.hc_mult) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const uint  d   = gid % p.d_model;
	const uint  rc  = gid / p.d_model;
	const uint  c   = rc % p.hc_mult;
	const uint  r   = rc / p.hc_mult;
	const uint  row = row_indices[r];
	if (row >= p.n_tokens)
		return;
	const ulong dst = (ulong(row) * ulong(p.hc_mult) + ulong(c)) * ulong(p.d_model) + ulong(d);
	hidden[dst] += emb[ulong(r) * ulong(p.d_model) + ulong(d)];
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
		const uint blk = pos >> 4;
		const uint phys = (p.ring_blocks > 0u)
					  ? (sid * p.ring_blocks + (blk % p.ring_blocks))
					  : block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(blk)];
		const uint off_in_blk = pos & 15u;

		const ulong src_off = (ulong(tok) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim) +
				      ulong(grp) * 32ul;
		const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
		const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
		const ulong k_gstride = ulong(kv_group_bytes(p.kv_type_k));
		const ulong v_gstride = ulong(kv_group_bytes(p.kv_type_v));

		kv_pack_group32(p.kv_type_k, k_in + src_off, k_pool + k_row_off + ulong(grp) * k_gstride);
		kv_pack_group32(p.kv_type_v, v_in + src_off, v_pool + v_row_off + ulong(grp) * v_gstride);
		return;
	}

	/* Element-per-thread path (F16, BF16, F8_E4M3) for any head_dim > 0 */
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
	const uint blk = pos >> 4;
	const uint phys = (p.ring_blocks > 0u)
				  ? (sid * p.ring_blocks + (blk % p.ring_blocks))
				  : block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(blk)];
	const uint off_in_blk = pos & 15u;

	const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
	const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
	const float kv = k_in[gid];
	if (p.kv_type_k == KV_TYPE_F16)
		((device half *)(k_pool + k_row_off))[d] = half(kv);
	else if (p.kv_type_k == KV_TYPE_BF16)
		((device ushort *)(k_pool + k_row_off))[d] = f32_to_bf16_bits(kv);
	else
		(k_pool + k_row_off)[d] = kv_f32_to_fp8_e4m3fn(kv);

	const float vv = v_in[gid];
	if (p.kv_type_v == KV_TYPE_F16)
		((device half *)(v_pool + v_row_off))[d] = half(vv);
	else if (p.kv_type_v == KV_TYPE_BF16)
		((device ushort *)(v_pool + v_row_off))[d] = f32_to_bf16_bits(vv);
	else
		(v_pool + v_row_off)[d] = kv_f32_to_fp8_e4m3fn(vv);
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
					uint                  min_pos,
					uint                  sid,
					uint                  ring_blocks,
					uint                  n_kv_heads,
					uint                  hd,
					uint                  kv_type_k,
					uint                  kv_type_v,
					uint                  k_row_bytes,
					uint                  v_row_bytes,
					float                 scale,
					float                 softcap,
					uint                  sg,
					uint                  lane,
					uint                  n_sg)
{
	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	const ulong k_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(k_row_bytes);
	const ulong v_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(v_row_bytes);
	const bool  rot_k        = kv_type_is_rotated(kv_type_k);

	if (hd <= 512u) {
		const uint n_vec     = (hd + 31u) >> 5;
		const bool aligned32 = ((hd & 31u) == 0u);
		float q_reg[16];
		for (uint j = 0u; j < n_vec; j++) {
			const uint idx = lane + (j << 5);
			float qv = (aligned32 || idx < hd) ? qh[idx] : 0.0f;
			if (rot_k)
				qv = kv_rht32_forward_wave(qv, lane);
			q_reg[j] = qv;
		}
		for (uint b = b0; b < b1; b++) {
			const uint phys = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : bt[b];
			const uint blk_start = b << 4;
			const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
			const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
			device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
			device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

			for (uint off = sg; off < blk_len; off += n_sg) {
				if (blk_start + off < min_pos)
					continue;
				device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
				device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

				float d_acc = 0.0f;
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fma(q_reg[j], kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
				float sc = simd_sum(d_acc) * scale;
				if (softcap > 0.0f)
					sc = softcap * tanh(clamp(sc / softcap, -15.0f, 15.0f));

				const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
				const float w     = exp(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						my_o[idx] = fma(w, kv_load_elem(kv_type_v, vs, idx), my_o[idx] * alpha);
				}
			}
		}
	} else {
		for (uint b = b0; b < b1; b++) {
			const uint phys = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : bt[b];
			const uint blk_start = b << 4;
			const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
			const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
			device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
			device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

			for (uint off = sg; off < blk_len; off += n_sg) {
				if (blk_start + off < min_pos)
					continue;
				device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
				device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

				float d_acc = 0.0f;
				for (uint i = lane; i < hd; i += 32u) {
					float qv = qh[i];
					if (rot_k)
						qv = kv_rht32_forward_wave(qv, lane);
					d_acc = fma(qv, kv_load_elem(kv_type_k, ks, i), d_acc);
				}
				float sc = simd_sum(d_acc) * scale;
				if (softcap > 0.0f)
					sc = softcap * tanh(clamp(sc / softcap, -15.0f, 15.0f));

				const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
				const float w     = exp(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				for (uint i = lane; i < hd; i += 32u)
					my_o[i] = fma(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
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
				device const float      *sinks        [[buffer(9)]],
				device const uint       *bidir_max_k  [[buffer(10)]],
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
	const uint q_pos     = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);
	const uint max_k_pos = (p.has_bidir_mask != 0u && p.is_batched == 0u)
				       ? min(max(bidir_max_k[t], q_pos), p.pos_base + p.n_items - 1u)
				       : q_pos;
	const uint seq_len   = max_k_pos + 1u;
	const uint total_blks = (seq_len + 15u) >> 4;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	const uint min_pos = swa_min_key_pos_metal(q_pos, p.sliding_window, p.swa_is_chunked);
	const uint b_first = min_pos >> 4;

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_paged_block_range_accum(qh, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
				    kvh, seq_len, b_first, total_blks, min_pos, sid, p.ring_blocks,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale, p.attn_logit_softcap,
				    sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}
	const bool  has_sink = (p.has_attn_sinks != 0u);
	const float sink_val = has_sink ? sinks[h] : 0.0f;
	if (has_sink) {
		m_global = have_m ? max(m_global, sink_val) : sink_val;
		have_m = true;
	}

	float l_global = has_sink ? exp(sink_val - m_global) : 0.0f;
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

	if (kv_type_is_rotated(p.kv_type_v)) {
		const uint n_grp = hd >> 5;
		for (uint g = sg; g < n_grp; g += n_sg) {
			const uint i = (g << 5) + lane;
			float acc = 0.0f;
			for (uint k = 0u; k < n_sg; k++)
				acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
			float val = kv_rht32_inverse_wave(acc * inv_l, lane);
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + ulong(i)]);
			out[q_base + ulong(i)] = val;
		}
	} else {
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
				       device const uint       *bidir_max_k  [[buffer(9)]],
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

	const uint sid       = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint q_pos     = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);
	const uint max_k_pos = (p.has_bidir_mask != 0u && p.is_batched == 0u)
				       ? min(max(bidir_max_k[t], q_pos), p.pos_base + p.n_items - 1u)
				       : q_pos;
	const uint seq_len        = max_k_pos + 1u;
	const uint total_blks     = (seq_len + 15u) >> 4;
	const uint min_pos        = swa_min_key_pos_metal(q_pos, p.sliding_window, p.swa_is_chunked);
	const uint b_first        = min_pos >> 4;
	const uint n_active       = total_blks - b_first;
	const uint blks_per_split = (n_active + p.n_splits - 1u) / p.n_splits;
	const uint b0             = b_first + split * blks_per_split;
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
				    kvh, seq_len, b0, b1, min_pos, sid, p.ring_blocks,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale, p.attn_logit_softcap,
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
			      device const float             *sinks [[buffer(5)]],
			      uint2 tgid                            [[threadgroup_position_in_grid]],
			      uint  tid                             [[thread_index_in_threadgroup]],
			      uint2 tg_size2                        [[threads_per_threadgroup]],
			      uint  sg                              [[simdgroup_index_in_threadgroup]],
			      uint  lane                            [[thread_index_in_simdgroup]],
			      uint  n_sg                            [[simdgroups_per_threadgroup]])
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
	const bool  has_sink = (p.has_attn_sinks != 0u);
	const float sink_val = has_sink ? sinks[h] : 0.0f;
	if (has_sink) {
		m_global = have_m ? max(m_global, sink_val) : sink_val;
		have_m = true;
	}

	float w_s[32];
	float l_sum = has_sink ? exp(sink_val - m_global) : 0.0f;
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

	if (kv_type_is_rotated(p.kv_type_v)) {
		const uint n_grp = hd >> 5;
		for (uint g = sg; g < n_grp; g += n_sg) {
			const uint d = (g << 5) + lane;
			float acc = 0.0f;
			for (uint s = 0u; s < n_splits; s++) {
				if (w_s[s] > 0.0f) {
					const ulong o_off = (ml_base + ulong(s)) * ulong(hd) + ulong(d);
					acc = fma(o_in[o_off], w_s[s], acc);
				}
			}
			float val = kv_rht32_inverse_wave(acc * inv_l, lane);
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + ulong(d)]);
			out[q_base + ulong(d)] = val;
		}
	} else {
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
}

#include "metal/attn/metal_flash_attn.metal"
#include "metal/models/mla_ops.metal"
#include "metal/models/glm5_ops.metal"
#include "metal/models/encoder_ops.metal"
#include "metal/modalities/vision_ops.metal"
#include "metal/modalities/whisper_ops.metal"
#include "metal/modalities/tts_ops.metal"
#include "metal/modalities/tts_extra_ops.metal"
#include "metal/modalities/audio_vlm_ops.metal"
#include "metal/modalities/parakeet_ops.metal"
#include "metal/models/mamba2_ops.metal"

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

kernel void vec_scale(device float *x [[buffer(0)]],
		      constant ScaleParams &p [[buffer(1)]],
		      uint gid [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	x[gid] *= p.scale;
}

inline float gelu_tanh_f32(float g)
{
	/* tanh saturates to +-1 in fp32 well before |x| = 15; the clamp keeps fast-math tanh from overflowing. */
	const float t = clamp(0.7978845608f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
	return 0.5f * g * (1.0f + tanh(t));
}

kernel void geglu_mul(device const float *gate [[buffer(0)]],
		      device const float *up   [[buffer(1)]],
		      device float       *out  [[buffer(2)]],
		      constant ElemParams &p   [[buffer(3)]],
		      uint gid                 [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	out[gid] = gelu_tanh_f32(gate[gid]) * up[gid];
}

#include "metal/models/gemma3n_ops.metal"

kernel void logit_softcap(device float *x [[buffer(0)]],
			  constant ScaleParams &p [[buffer(1)]],
			  uint gid [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	x[gid] = p.scale * tanh(clamp(x[gid] / p.scale, -15.0f, 15.0f));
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

kernel void copy_f32(device const float *src [[buffer(0)]],
		     device float       *dst [[buffer(1)]],
		     constant ElemParams &p  [[buffer(2)]],
		     uint gid                [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = src[gid];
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

template <bool RECORD_HISTORY>
inline void deltanet_recurrence_step(device const float      *qkv_conv,
				     device const float      *z_all,
				     device const float      *a_all,
				     device const float      *b_all,
				     device const float      *ssm_dt_bias,
				     device const float      *ssm_a,
				     device const float      *ssm_norm_w,
				     device uchar            *delta_s,
				     ulong                    delta_s_head_elem,
				     device float            *y_out,
				     device uchar            *hist_s,
				     ulong                    hist_s_head_elem,
				     constant DeltaNetParams &p,
				     threadgroup float       *tg_mem,
				     threadgroup float       *tg_red0,
				     threadgroup float       *tg_red1,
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
	const ulong vd = ulong(p.v_dim);
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		const ulong s_col_elem = delta_s_head_elem + ulong(j);
		float pred_raw = 0.0f;
		uint i = 0u;
		for (; i < k_dim4; i += 4u) {
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 0u) * vd, p.state_is_bf16), k_sh[i + 0u], pred_raw);
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 1u) * vd, p.state_is_bf16), k_sh[i + 1u], pred_raw);
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 2u) * vd, p.state_is_bf16), k_sh[i + 2u], pred_raw);
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 3u) * vd, p.state_is_bf16), k_sh[i + 3u], pred_raw);
		}
		for (; i < p.k_dim; i++)
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i) * vd, p.state_is_bf16), k_sh[i], pred_raw);

		const float pred  = pred_raw * decay;
		const float delta = beta * (vh_in[j] - pred);
		float y_val = 0.0f;
		const ulong h_col_elem = (RECORD_HISTORY && rec) ? (hist_s_head_elem + ulong(j)) : 0ul;

		i = 0u;
		for (; i < k_dim4; i += 4u) {
			const ulong o0 = ulong(i + 0u) * vd;
			const ulong o1 = ulong(i + 1u) * vd;
			const ulong o2 = ulong(i + 2u) * vd;
			const ulong o3 = ulong(i + 3u) * vd;
			const float sn0 = fma(state_load_f32(delta_s, s_col_elem + o0, p.state_is_bf16), decay, k_sh[i + 0u] * delta);
			const float sn1 = fma(state_load_f32(delta_s, s_col_elem + o1, p.state_is_bf16), decay, k_sh[i + 1u] * delta);
			const float sn2 = fma(state_load_f32(delta_s, s_col_elem + o2, p.state_is_bf16), decay, k_sh[i + 2u] * delta);
			const float sn3 = fma(state_load_f32(delta_s, s_col_elem + o3, p.state_is_bf16), decay, k_sh[i + 3u] * delta);
			state_store_f32(delta_s, s_col_elem + o0, sn0, p.state_is_bf16);
			state_store_f32(delta_s, s_col_elem + o1, sn1, p.state_is_bf16);
			state_store_f32(delta_s, s_col_elem + o2, sn2, p.state_is_bf16);
			state_store_f32(delta_s, s_col_elem + o3, sn3, p.state_is_bf16);
			if (RECORD_HISTORY && rec) {
				state_store_f32(hist_s, h_col_elem + o0, sn0, p.state_is_bf16);
				state_store_f32(hist_s, h_col_elem + o1, sn1, p.state_is_bf16);
				state_store_f32(hist_s, h_col_elem + o2, sn2, p.state_is_bf16);
				state_store_f32(hist_s, h_col_elem + o3, sn3, p.state_is_bf16);
			}
			y_val = fma(sn0, q_sh[i + 0u], y_val);
			y_val = fma(sn1, q_sh[i + 1u], y_val);
			y_val = fma(sn2, q_sh[i + 2u], y_val);
			y_val = fma(sn3, q_sh[i + 3u], y_val);
		}
		for (; i < p.k_dim; i++) {
			const ulong oi = ulong(i) * vd;
			const float sn = fma(state_load_f32(delta_s, s_col_elem + oi, p.state_is_bf16), decay, k_sh[i] * delta);
			state_store_f32(delta_s, s_col_elem + oi, sn, p.state_is_bf16);
			if (RECORD_HISTORY && rec)
				state_store_f32(hist_s, h_col_elem + oi, sn, p.state_is_bf16);
			y_val = fma(sn, q_sh[i], y_val);
		}
		y_sh[j] = y_val;
		y_ss = fma(y_val, y_val, y_ss);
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
				     device uchar          *delta_s     [[buffer(7)]],
				     device float          *y_out       [[buffer(8)]],
				     constant DeltaNetParams &p         [[buffer(9)]],
				     device uchar          *hist_s      [[buffer(10)]],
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

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong s_base      = ulong(vh) * head_s_size;
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	for (uint t = 0u; t < p.n_tokens; t++) {
		const uint slot = p.hist_slot_offset + t;
		const bool rec  = (p.record_history != 0u && slot < p.max_hist_slots);
		const ulong hist_s_head_elem = rec ? (ulong(slot) * slot_s_size + s_base) : s_base;
		deltanet_recurrence_step<true>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					       delta_s, s_base, y_out, rec ? hist_s : delta_s, hist_s_head_elem, p,
					       tg_mem, tg_red0, tg_red1, vh, t, rec,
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
					     device uchar            *delta_s     [[buffer(7)]],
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

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	const ulong s_head_elem = ulong(slot_ids[t]) * slot_s_size + ulong(vh) * head_s_size;

	deltanet_recurrence_step<false>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					delta_s, s_head_elem, y_out, delta_s, s_head_elem, p,
					tg_mem, tg_red0, tg_red1, vh, t, false,
					tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

#include "metal/attn/metal_deltanet_chunk.metal"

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
kernel void moe_router_topk(device const float       *logits           [[buffer(0)]],
			    device int               *expert_ids       [[buffer(1)]],
			    device float             *expert_weights   [[buffer(2)]],
			    constant MoeRouterParams &p                [[buffer(3)]],
			    device const float       *per_expert_scale [[buffer(4)]],
			    threadgroup float        *tg_probs         [[threadgroup(0)]],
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
	threadgroup uchar  *tg_picked = (threadgroup uchar *)(tg_probs + p.n_experts);
	threadgroup float tg_red[32];
	threadgroup float tg_red2[32];

	for (uint e = tid; e < p.n_experts; e += tg_size)
		tg_picked[e] = 0u;

	const bool raw_topk = (p.softmax_after_topk != 0u) || (p.sigmoid != 0u);
	if (raw_topk) {
		for (uint e = tid; e < p.n_experts; e += tg_size)
			tg_probs[e] = row[e];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	} else {
		/* 1. Parallel max */
		float lmax = -INFINITY;
		for (uint e = tid; e < p.n_experts; e += tg_size) {
			const float rv = row[e];
			if (!isnan(rv))
				lmax = max(lmax, rv);
		}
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
	}

	/* 3. Deterministic top-K selection (tie-break: smaller expert index, -INFINITY/NAN safe) */
	if (sg == 0u) {
		const ulong out_base = ulong(t) * ulong(p.top_k);
		float w_sum = 0.0f;

		for (uint k = 0u; k < p.top_k; k++) {
			float best_v = -INFINITY;
			uint  best_e = 0xFFFFFFFFu;
			for (uint e = lane; e < p.n_experts; e += 32u) {
				if (tg_picked[e] != 0u)
					continue;
				const float pv = tg_probs[e];
				const bool better =
					(best_e == 0xFFFFFFFFu) ||
					(!isnan(pv) && (isnan(best_v) || pv > best_v ||
							(pv == best_v && e < best_e))) ||
					(isnan(pv) && isnan(best_v) && e < best_e);
				if (better) {
					best_v = pv;
					best_e = e;
				}
			}
			/* Simdgroup reduction preserving deterministic smaller-index tie-break */
			for (ushort delta = 16u; delta > 0u; delta >>= 1) {
				const float ov = simd_shuffle_down(best_v, delta);
				const uint  oe = simd_shuffle_down(best_e, delta);
				const bool better =
					(oe != 0xFFFFFFFFu) &&
					((best_e == 0xFFFFFFFFu) ||
					 (!isnan(ov) && (isnan(best_v) || ov > best_v ||
							 (ov == best_v && oe < best_e))) ||
					 (isnan(ov) && isnan(best_v) && oe < best_e));
				if (better) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < p.n_experts) {
					tg_picked[best_e] = 1u;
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
			if (p.sigmoid != 0u) {
				const uint n_valid = min(p.top_k, p.n_experts);
				float top_sum = 0.0f;
				for (uint k = 0u; k < n_valid; k++) {
					const float ew = sigmoid_f32(expert_weights[out_base + k]);
					expert_weights[out_base + k] = ew;
					top_sum += ew;
				}
				const float scale = (p.norm_weights != 0u && top_sum > 0.0f)
						    ? (p.weights_scale / top_sum)
						    : p.weights_scale;
				for (uint k = 0u; k < n_valid; k++)
					expert_weights[out_base + k] *= scale;
			} else if (p.softmax_after_topk != 0u) {
				float max_k = -INFINITY;
				for (uint k = 0u; k < p.top_k; k++)
					max_k = max(max_k, expert_weights[out_base + k]);
				float sum_k = 0.0f;
				for (uint k = 0u; k < p.top_k; k++) {
					const float ew = exp(expert_weights[out_base + k] - max_k);
					expert_weights[out_base + k] = ew;
					sum_k += ew;
				}
				const float inv_k =
					(sum_k > 0.0f) ? (p.weights_scale / sum_k) : 0.0f;
				for (uint k = 0u; k < p.top_k; k++)
					expert_weights[out_base + k] *= inv_k;
			} else {
				const float scale = (p.norm_weights != 0u && w_sum > 0.0f)
						    ? (p.weights_scale / w_sum)
						    : p.weights_scale;
				for (uint k = 0u; k < p.top_k; k++)
					expert_weights[out_base + k] *= scale;
			}
			if (p.has_per_expert_scale != 0u) {
				const uint n_valid =
					(p.sigmoid != 0u) ? min(p.top_k, p.n_experts) : p.top_k;
				for (uint k = 0u; k < n_valid; k++) {
					const int eid = expert_ids[out_base + k];
					if (eid >= 0 && uint(eid) < p.n_experts)
						expert_weights[out_base + k] *=
							per_expert_scale[uint(eid)];
				}
			}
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
 * moe_ungroup_weighted_reduce_bias:
 *   Same as moe_ungroup_weighted_reduce, adding down_bias[le, col] BEFORE weighting by w_k.
 */
kernel void moe_ungroup_weighted_reduce_bias(device const float         *sorted_out         [[buffer(0)]],
					     device const uint          *tok_slot_to_sorted [[buffer(1)]],
					     device const float         *expert_weights     [[buffer(2)]],
					     device const int           *expert_ids         [[buffer(3)]],
					     device const float         *down_bias          [[buffer(4)]],
					     device float               *out                [[buffer(5)]],
					     constant MoeDownBiasParams &p                  [[buffer(6)]],
					     uint2 tgid                                     [[threadgroup_position_in_grid]],
					     uint  tid                                      [[thread_index_in_threadgroup]])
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
		const int eid = expert_ids[slot];
		float val = sorted_out[ulong(s) * ulong(p.d_model) + ulong(col)];
		if (eid >= 0 && uint(eid) >= p.exp_start && uint(eid) < p.exp_end) {
			const uint le = uint(eid) - p.exp_start;
			val += down_bias[ulong(le) * ulong(p.d_model) + ulong(col)];
		}
		acc = fma(val, expert_weights[slot], acc);
	}
	out[ulong(t) * ulong(p.d_model) + ulong(col)] = acc;
}

kernel void moe_repeat_x_topk(device const float        *x     [[buffer(0)]],
			      device float              *x_rep [[buffer(1)]],
			      constant MoeRepeatXParams &p     [[buffer(2)]],
			      uint2 tgid                       [[threadgroup_position_in_grid]],
			      uint  tid                        [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 256u + tid;
	const uint tk  = tgid.y;
	if (col >= p.d_model || tk >= p.n_tokens * p.top_k)
		return;
	const uint t = tk / p.top_k;
	x_rep[ulong(tk) * ulong(p.d_model) + ulong(col)] =
		x[ulong(t) * ulong(p.d_model) + ulong(col)];
}

kernel void moe_scatter_sorted_weights(device const uint  *tok_slot_to_sorted [[buffer(0)]],
				       device const float *expert_weights     [[buffer(1)]],
				       device float       *sorted_weights     [[buffer(2)]],
				       constant uint      &n_slots            [[buffer(3)]],
				       uint gid                               [[thread_position_in_grid]])
{
	if (gid >= n_slots)
		return;
	const uint s = tok_slot_to_sorted[gid];
	if (s != MOE_INVALID_SORTED)
		sorted_weights[s] = expert_weights[gid];
}

kernel void moe_set_indirect_gu_args(device const uint *src_indirect [[buffer(0)]],
				     device uint       *dst_indirect [[buffer(1)]],
				     constant uint     &cols         [[buffer(2)]],
				     uint tid                        [[thread_position_in_grid]])
{
	if (tid == 0u) {
		dst_indirect[4] = (cols + 63u) / 64u;
		dst_indirect[5] = src_indirect[1];
		dst_indirect[6] = 1u;
		dst_indirect[7] = 0u;
	}
}

inline float gpt_oss_swiglu_metal(float g, float u, float limit, float alpha, float up_bias)
{
	const float g_c = (limit > 0.0f) ? min(g, limit) : g;
	const float u_c = (limit > 0.0f) ? clamp(u, -limit, limit) : u;
	const float sig = 1.0f / (1.0f + exp(-alpha * g_c));
	return (g_c * sig) * (u_c + up_bias);
}

inline void moe_apply_bias_and_act_row(device const float             *raw_gu,
				       device const float             *gu_bias,
				       device const float             *g_bias,
				       device const float             *u_bias,
				       device float                   *out_act,
				       device const float             *row_weights,
				       constant MoeGptOssSwiGluParams &p,
				       ulong                           row,
				       uint                            le,
				       uint                            col)
{
	const ulong act_idx = row * ulong(p.d_ff_exp) + ulong(col);
	const float in_scale = (p.scale_input != 0u) ? row_weights[row] : 1.0f;
	float g, u;
	if (p.is_fused != 0u) {
		const ulong row_off = row * ulong(2u * p.d_ff_exp);
		if (p.is_interleaved != 0u) {
			const ulong gi = 2ul * ulong(col);
			g = raw_gu[row_off + gi] * in_scale;
			u = raw_gu[row_off + gi + 1ul] * in_scale;
			if (p.has_gu_bias != 0u) {
				const ulong b_off = ulong(le) * ulong(2u * p.d_ff_exp);
				g += gu_bias[b_off + gi];
				u += gu_bias[b_off + gi + 1ul];
			}
		} else {
			g = raw_gu[row_off + ulong(col)] * in_scale;
			u = raw_gu[row_off + ulong(p.d_ff_exp) + ulong(col)] * in_scale;
			if (p.has_gu_bias != 0u) {
				const ulong b_off = ulong(le) * ulong(2u * p.d_ff_exp);
				g += gu_bias[b_off + ulong(col)];
				u += gu_bias[b_off + ulong(p.d_ff_exp) + ulong(col)];
			}
		}
	} else {
		g = out_act[act_idx] * in_scale;
		u = raw_gu[act_idx] * in_scale;
		if (p.has_g_bias != 0u)
			g += g_bias[ulong(le) * ulong(p.d_ff_exp) + ulong(col)];
		if (p.has_u_bias != 0u)
			u += u_bias[ulong(le) * ulong(p.d_ff_exp) + ulong(col)];
	}

	if (p.use_gptoss_act != 0u) {
		out_act[act_idx] = gpt_oss_swiglu_metal(g, u, p.limit, p.alpha, p.up_bias);
	} else {
		if (p.limit > 0.0f) {
			g = min(g, p.limit);
			u = clamp(u, -p.limit, p.limit);
		}
		out_act[act_idx] =
			(p.use_geglu_tanh != 0u) ? (gelu_tanh_f32(g) * u) : (silu_f32(g) * u);
	}
}

kernel void moe_gptoss_swiglu_decode(device const float             *raw_gu      [[buffer(0)]],
				     device const float             *gu_bias     [[buffer(1)]],
				     device const float             *g_bias      [[buffer(2)]],
				     device const float             *u_bias      [[buffer(3)]],
				     device const int               *expert_ids  [[buffer(4)]],
				     device float                   *out_act     [[buffer(5)]],
				     constant MoeGptOssSwiGluParams &p           [[buffer(6)]],
				     device const float             *row_weights [[buffer(7)]],
				     uint2 tgid                                  [[threadgroup_position_in_grid]],
				     uint  tid                                   [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 256u + tid;
	const uint row = tgid.y;
	if (col >= p.d_ff_exp || row >= p.n_rows)
		return;
	const int eid = expert_ids[row];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;
	const uint le = uint(eid) - p.exp_start;
	moe_apply_bias_and_act_row(raw_gu, gu_bias, g_bias, u_bias, out_act, row_weights, p,
				   ulong(row), le, col);
}

kernel void moe_gptoss_swiglu_grouped(device const float             *raw_gu      [[buffer(0)]],
				      device const float             *gu_bias     [[buffer(1)]],
				      device const float             *g_bias      [[buffer(2)]],
				      device const float             *u_bias      [[buffer(3)]],
				      device const MetalMoeTileDesc  *tile_map    [[buffer(4)]],
				      device float                   *out_act     [[buffer(5)]],
				      constant MoeGptOssSwiGluParams &p           [[buffer(6)]],
				      device const float             *row_weights [[buffer(7)]],
				      uint2 tgid                                  [[threadgroup_position_in_grid]],
				      uint  tid                                   [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 64u + tid;
	if (col >= p.d_ff_exp)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	for (uint m = 0u; m < td.m_len; m++) {
		moe_apply_bias_and_act_row(raw_gu, gu_bias, g_bias, u_bias, out_act, row_weights, p,
					   ulong(td.m_start + m), td.local_exp, col);
	}
}

kernel void moe_add_weighted_down_bias(device const float         *down_bias      [[buffer(0)]],
				       device const int           *expert_ids     [[buffer(1)]],
				       device const float         *expert_weights [[buffer(2)]],
				       device float               *out_buf        [[buffer(3)]],
				       constant MoeDownBiasParams &p              [[buffer(4)]],
				       uint2 tgid                                 [[threadgroup_position_in_grid]],
				       uint  tid                                  [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 256u + tid;
	const uint t   = tgid.y;
	if (col >= p.d_model || t >= p.n_tokens)
		return;
	float acc = 0.0f;
	for (uint k = 0u; k < p.top_k; k++) {
		const uint slot = t * p.top_k + k;
		const int  eid  = expert_ids[slot];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const uint le = uint(eid) - p.exp_start;
		acc = fma(down_bias[ulong(le) * ulong(p.d_model) + ulong(col)],
			  expert_weights[slot], acc);
	}
	out_buf[ulong(t) * ulong(p.d_model) + ulong(col)] += acc;
}


/*
 * shared_expert_gate_add:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   g = has_gate ? sigmoid(dot(x_norm[t], gate_w)) : 1.0f
 *   moe_out[t, d] += g * shexp_out[t, d]
 */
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
	float g = 1.0f;

	if (p.has_gate != 0u) {
		float d_acc = 0.0f;
		for (uint i = tid; i < p.d_model; i += tg_size)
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
		g = tg_red[0];
	}

	for (uint i = tid; i < p.d_model; i += tg_size)
		moe_out[base + i] = fma(g, shexp_out[base + i], moe_out[base + i]);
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
			      uint lane                           [[thread_index_in_simdgroup]],
			      uint n_sg                           [[simdgroups_per_threadgroup]])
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
	device uint *dst = sel_blocks + ulong(t) * ulong(p.n_select_blocks);
	if (k_sel == 0u) {
		if (tid == 0u)
			sel_counts[t] = 0u;
		return;
	}
	if (k_sel == n_full_blocks) {
		for (uint b = tid; b < n_full_blocks; b += tg_size)
			dst[b] = b;
		if (tid == 0u)
			sel_counts[t] = k_sel;
		return;
	}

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
		const float sc = s_sum * p.scale;
		sc_row[b] = isnan(sc) ? -INFINITY : ((sc == 0.0f) ? 0.0f : sc);
	}
	threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

	/* 2. 4-pass 256-bin radix select of the k_sel-th largest score (deterministic tie-break by smaller block id) */
	threadgroup atomic_uint hist[CINDER_SELECT_RADIX_BINS];
	threadgroup uint pick[2];
	threadgroup uint tot[32];
	uint prefix = 0u;
	uint mask   = 0u;
	uint k_rem  = k_sel;
	for (uint pass = 0u; pass < 4u; pass++) {
		const uint shift = 24u - 8u * pass;
		for (uint i = tid; i < CINDER_SELECT_RADIX_BINS; i += tg_size)
			atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint b = tid; b < n_full_blocks; b += tg_size) {
			const uint key = cinder_ordered_float_key(sc_row[b]);
			if ((key & mask) == prefix)
				atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (tid == 0u) {
			uint cum = 0u;
			uint dig = 0u;
			for (int dg = int(CINDER_SELECT_RADIX_BINS) - 1; dg >= 0; dg--) {
				const uint c = atomic_load_explicit(&hist[dg], memory_order_relaxed);
				if (cum + c >= k_rem) {
					dig = uint(dg);
					break;
				}
				cum += c;
			}
			pick[0] = dig;
			pick[1] = k_rem - cum;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		prefix |= pick[0] << shift;
		mask   |= 0xFFu << shift;
		k_rem   = pick[1];
	}

	/* 3. Ascending-order compaction: all blocks strictly above threshold + first k_rem equal blocks */
	uint eq_before  = 0u;
	uint sel_before = 0u;
	for (uint base = 0u; base < n_full_blocks; base += tg_size) {
		const uint b     = base + tid;
		const bool valid = b < n_full_blocks;
		const uint key   = valid ? cinder_ordered_float_key(sc_row[b]) : 0u;
		const bool is_gt = valid && key > prefix;
		const bool is_eq = valid && key == prefix;
		uint eq_total = 0u;
		const uint eq_ex = cinder_tg_excl_scan(is_eq ? 1u : 0u, tot, sg, lane, n_sg, eq_total);
		const bool take  = is_gt || (is_eq && (eq_before + eq_ex) < k_rem);
		uint sel_total = 0u;
		const uint sel_ex = cinder_tg_excl_scan(take ? 1u : 0u, tot, sg, lane, n_sg, sel_total);
		if (take)
			dst[sel_before + sel_ex] = b;
		eq_before  += eq_total;
		sel_before += sel_total;
	}
	if (tid == 0u)
		sel_counts[t] = k_sel;
}

/* Map logical attended index u into its physical KV sequence position s. */
inline uint qsa_sparse_token_pos(uint               u,
				 bool               is_dense,
				 uint               sel_toks,
				 uint               tail_start,
				 device const uint *my_blocks,
				 uint               kpool,
				 bool               kpool_pow2,
				 uint               kpool_shift,
				 uint               kpool_mask)
{
	if (is_dense)
		return u;
	if (u < sel_toks) {
		const uint b = kpool_pow2 ? (u >> kpool_shift) : (u / kpool);
		const uint r = kpool_pow2 ? (u & kpool_mask) : (u % kpool);
		return (kpool_pow2 ? (my_blocks[b] << kpool_shift) : (my_blocks[b] * kpool)) + r;
	}
	return tail_start + (u - sel_toks);
}

/*
 * Shared sparse-GQA online-softmax accumulator over attended positions [u0, u1).
 * Keeps Q and O in registers for head_dim <= 256 (zero TG-mem traffic per token)
 * and avoids integer division when kpool is a power of two.
 */
inline void gqa_sparse_range_accum(device const float *qh,
				   device const uchar *k_pool,
				   device const uchar *v_pool,
				   device const uint  *my_blocks,
				   device const uint  *bt,
				   threadgroup float  *tg_o,
				   threadgroup float  *tg_m,
				   threadgroup float  *tg_l,
				   bool                is_dense,
				   uint                kpool,
				   uint                sel_toks,
				   uint                tail_start,
				   uint                u0,
				   uint                u1,
				   uint                kvh,
				   uint                n_kv_heads,
				   uint                hd,
				   uint                kv_type_k,
				   uint                kv_type_v,
				   uint                k_row_bytes,
				   uint                v_row_bytes,
				   float               scale,
				   uint                sg,
				   uint                lane,
				   uint                n_sg)
{
	const bool kpool_pow2  = (kpool > 0u) && ((kpool & (kpool - 1u)) == 0u);
	const uint kpool_shift = kpool_pow2 ? ctz(kpool) : 0u;
	const uint kpool_mask  = kpool - 1u;

	threadgroup float *my_o = tg_o + sg * hd;
	float m_sg = 0.0f;
	float l_sg = 0.0f;

	const bool rot_k = kv_type_is_rotated(kv_type_k);
	if (hd <= 256u) {
		const uint n_vec = (hd + 31u) >> 5;
		const bool aligned32 = ((hd & 31u) == 0u);
		float q_reg[8];
		float o_reg[8];
		for (uint j = 0u; j < n_vec; j++) {
			const uint idx = lane + (j << 5);
			float qv = (aligned32 || idx < hd) ? qh[idx] : 0.0f;
			if (rot_k)
				qv = kv_rht32_forward_wave(qv, lane);
			q_reg[j] = qv;
			o_reg[j] = 0.0f;
		}
		const bool f16_k = (kv_type_k == KV_TYPE_F16);
		const bool f16_v = (kv_type_v == KV_TYPE_F16);

		for (uint u = u0 + sg; u < u1; u += n_sg) {
			const uint s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
							    kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint phys       = bt[s >> 4];
			const uint off_in_blk = s & 15u;
			device const uchar *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			device const uchar *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			if (f16_k) {
				device const half *kh = (device const half *)ks;
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fma(q_reg[j], float(kh[idx]), d_acc);
				}
			} else {
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fma(q_reg[j], kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
			}
			const float sc = simd_sum(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
			const float w     = exp(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			if (f16_v) {
				device const half *vh = (device const half *)vs;
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fma(w, float(vh[idx]), o_reg[j] * alpha);
				}
			} else {
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fma(w, kv_load_elem(kv_type_v, vs, idx), o_reg[j] * alpha);
				}
			}
		}

		for (uint j = 0u; j < n_vec; j++) {
			const uint idx = lane + (j << 5);
			if (aligned32 || idx < hd)
				my_o[idx] = o_reg[j];
		}
	} else {
		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = 0.0f;

		for (uint u = u0 + sg; u < u1; u += n_sg) {
			const uint s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
							    kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint phys       = bt[s >> 4];
			const uint off_in_blk = s & 15u;
			device const uchar *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			device const uchar *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			for (uint i = lane; i < hd; i += 32u) {
				float qv = qh[i];
				if (rot_k)
					qv = kv_rht32_forward_wave(qv, lane);
				d_acc = fma(qv, kv_load_elem(kv_type_k, ks, i), d_acc);
			}
			const float sc = simd_sum(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
			const float w     = exp(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint i = lane; i < hd; i += 32u)
				my_o[i] = fma(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
		}
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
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

	const uint k_sel         = sel_counts[t];
	const bool is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint n_full_blocks = seq_len / p.kpool;
	const uint tail_start    = n_full_blocks * p.kpool;
	const uint tail_len      = seq_len - tail_start;
	const uint sel_toks      = is_dense ? seq_len : (k_sel * p.kpool);
	const uint total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	device const uint *my_blocks = sel_blocks + ulong(t) * ulong(p.max_select_blocks);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, bt, tg_o, tg_m, tg_l,
			       is_dense, p.kpool, sel_toks, tail_start, 0u, total_attend,
			       kvh, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
			       p.k_row_bytes, p.v_row_bytes, p.scale, sg, lane, n_sg);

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

	if (kv_type_is_rotated(p.kv_type_v)) {
		const uint n_grp = hd >> 5;
		for (uint g = sg; g < n_grp; g += n_sg) {
			const uint i = (g << 5) + lane;
			float acc = 0.0f;
			for (uint k = 0u; k < n_sg; k++)
				acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
			float val = kv_rht32_inverse_wave(acc * inv_l, lane);
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + i]);
			out[q_base + i] = val;
		}
	} else {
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
}

/*
 * gqa_attention_sparse_splitk:
 *   Pass 1 of Split-K sparse GQA decode; pairs with gqa_splitk_reduce.
 *   Grid: (n_heads, n_tokens, n_splits) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): 4 * head_dim * sizeof(float)
 */
kernel void gqa_attention_sparse_splitk(device const float          *q            [[buffer(0)]],
					device const uchar          *k_pool       [[buffer(1)]],
					device const uchar          *v_pool       [[buffer(2)]],
					device const uint           *sel_blocks   [[buffer(3)]],
					device const uint           *sel_counts   [[buffer(4)]],
					device const uint           *block_tables [[buffer(5)]],
					device float                *o_out        [[buffer(6)]],
					device float2               *ml_out       [[buffer(7)]],
					constant QsaSparseAttnParams &p           [[buffer(8)]],
					threadgroup float           *tg_o         [[threadgroup(0)]],
					uint3 tgid                                [[threadgroup_position_in_grid]],
					uint  tid                                 [[thread_index_in_threadgroup]],
					uint3 tg_size3                            [[threads_per_threadgroup]],
					uint  sg                                  [[simdgroup_index_in_threadgroup]],
					uint  lane                                [[thread_index_in_simdgroup]],
					uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint h     = tgid.x;
	const uint t     = tgid.y;
	const uint split = tgid.z;
	if (h >= p.n_heads || t >= p.n_tokens || p.n_splits == 0u || p.n_splits > 32u || split >= p.n_splits)
		return;

	const uint seq_len       = p.pos + t + 1u;
	const uint k_sel         = sel_counts[t];
	const bool is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint n_full_blocks = seq_len / p.kpool;
	const uint tail_start    = n_full_blocks * p.kpool;
	const uint tail_len      = seq_len - tail_start;
	const uint sel_toks      = is_dense ? seq_len : (k_sel * p.kpool);
	const uint total_attend  = is_dense ? seq_len : (sel_toks + tail_len);

	const uint toks_per_split = (total_attend + p.n_splits - 1u) / p.n_splits;
	const uint u0             = split * toks_per_split;
	const ulong split_idx     = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) + ulong(split);

	if (u0 >= total_attend) {
		if (tid == 0u)
			ml_out[split_idx] = float2(-INFINITY, 0.0f);
		return;
	}

	const uint u1        = min(total_attend, u0 + toks_per_split);
	const uint tg_size   = tg_size3.x * tg_size3.y * tg_size3.z;
	const uint hd        = p.head_dim;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh        = q + q_base;
	device const uint  *bt        = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);
	device const uint  *my_blocks = sel_blocks + ulong(t) * ulong(p.max_select_blocks);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, bt, tg_o, tg_m, tg_l,
			       is_dense, p.kpool, sel_toks, tail_start, u0, u1,
			       kvh, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
			       p.k_row_bytes, p.v_row_bytes, p.scale, sg, lane, n_sg);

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
