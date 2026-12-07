/*
 * Cinder Stage 2b.1 / 2b.2: engine/kernels/r9700_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 device kernels
 * matching the exact numerical contract of CpuRefBackend and MetalBackend:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5/3.6 MoE (qwen35moe: routed top-K + sigmoid-gated shared expert + MTP)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC 4-stream + QSA sparse indexer + PLE + Q5_1 MoE + MTP)
 *   - Inkling 2 (inkling2_loop: looped core, depth residuals, relative-bias/sink attention): inkling2_ops.hip
 *   - DeepSeek-family MLA (deepseek2: DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2): compressed [c_kv | k_pe] paged
 *       latent KV, absorbed Split-K decode, decompressed asymmetric-head flash prefill and noaux_tc MoE routing:
 *       mla_ops.hip (its matrix multiplications go through the quant registry like every other layer)
 *   - Modular quantization kernels:
 *       * quant_ggml.hip: 12 GGML block types (F32..BF16, IQ4_NL, NVFP4) + Inkling 2 SiTU gate-up
 *       * quant_mlx.hip:  native zero-copy 3-plane MLX Affine Q4/Q8 G32/G64/G128
 *       * quant_fp8.hip:  native zero-copy 2-plane FP8 E4M3FN (Tiled2D/OutputVec/InputVec)
 *       * quant_fp4.hip:  native zero-copy 2-4 plane FP4 E2M1 (NVFP4 block-16 & MXFP4 block-32)
 *       * quant_exl3.hip: native zero-copy 3-plane ExLlamaV3 trellis + Hadamard (3inst/mcg/mul1)
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *   - HIP Graph decode replay: rope_apply_ind, kv_cache_write_paged_ind, gqa_attention_paged_ind and
 *       gqa_attention_paged_splitk_ind (plus the ink2_*_ind kernels of inkling2_ops.hip) read the
 *       decoded token's position / KV rows / slot from a device-resident uint32_t d_step_args[4]
 *       (DecodeStepArgs, engine/hip_graph_cache.h) instead of launch scalars, so one captured launch
 *       sequence stays valid at every position.
 *
 * Compiled offline to HSACO:
 *   scripts/cinder-hipcc.sh --genco --offload-arch=gfx1201 -O3 -Iengine/kernels \
 *       engine/kernels/r9700_ops.hip -o build/engine/r9700_ops.hsaco
 *
 * Hardware invariants:
 *   - Wave32 reductions exclusively via __shfl_down / __shfl (width 32); Hadamard butterflies via
 *     wave32_shfl_xor / wave32_fwht_128 (hip_common.hip).
 *   - Zero system-scope PCIe atomics on host-mapped TB5 memory.
 *   - All kernels are extern "C" with plain scalar/pointer arguments for
 *     portable hipModuleGetFunction / hipModuleLaunchKernel ABI.
 */

#include "hip_common.hip"
#include "quant_ggml.hip"
#include "quant_mlx.hip"
#include "quant_fp8.hip"
#include "quant_fp4.hip"
#include "quant_exl3.hip"
#include "inkling2_ops.hip"

/* The paged KV layout (KV_TYPE_*, KV_BLOCK_SIZE / KV_BLOCK_SHIFT, kv_pool_row_offset) and the F16 / Q8_0 / Q4_0 row
 * codecs (kv_pack_group32, kv_load_elem) live in hip_common.hip, shared with inkling2_ops.hip. */

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1), Block: (128 or 256, 1, 1) (4 or 8 wave32 warps)   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void rmsnorm(const float *x,
				   const float *w,
				   float       *out,
				   uint32_t     n_rows,
				   uint32_t     dim,
				   float        eps,
				   uint32_t     x_elem_offset)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_rows)
		return;

	const float *xr = x + static_cast<uint64_t>(x_elem_offset) +
			  static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);
	float *yr = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += tg_size) {
		const float v = xr[i];
		ss = fmaf(v, v, ss);
	}

	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(dim) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

/*
 * add_rmsnorm: fused residual add + RMSNorm.
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void add_rmsnorm(float       *hidden,
							      const float *proj,
							      const float *w,
							      float       *x_norm,
							      uint32_t     n_tokens,
							      uint32_t     dim,
							      float        eps)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	const uint64_t row = static_cast<uint64_t>(t) * static_cast<uint64_t>(dim);
	float         *hr  = hidden + row;
	const float   *pr  = proj + row;
	float         *xr  = x_norm + row;

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += tg_size) {
		const float v = hr[i] + pr[i];
		hr[i] = v;
		ss = fmaf(v, v, ss);
	}

	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(dim) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < dim; i += tg_size)
		xr[i] = hr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void split_q_gate(const float *q_raw,
					float       *q_out,
					float       *gate_out,
					uint32_t     n_tokens,
					uint32_t     n_heads,
					uint32_t     head_dim)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * n_heads * head_dim;
	if (gid >= total)
		return;

	const uint32_t head_idx = gid / head_dim;
	const uint32_t d        = gid % head_dim;
	const uint64_t src_base = static_cast<uint64_t>(head_idx) * static_cast<uint64_t>(2u * head_dim);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + head_dim + d];
}

__device__ __forceinline__ void rope_apply_pair(float   *vec,
						uint32_t t,
						uint32_t h,
						uint32_t i,
						uint32_t pos,
						uint32_t n_heads,
						uint32_t head_dim,
						uint32_t rotary_dim,
						float    rope_theta,
						uint32_t rope_neox)
{
	const uint32_t half_r = rotary_dim >> 1;
	const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
	const float ang  = static_cast<float>(pos) * freq;
	const float c    = cosf(ang);
	const float s    = sinf(ang);

	const uint64_t base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
			       static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t idx0 = (rope_neox != 0u) ? i : (2u * i);
	const uint32_t idx1 = (rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

__device__ __forceinline__ void rope_apply_impl(float   *vec,
						uint32_t n_tokens,
						uint32_t n_heads,
						uint32_t head_dim,
						uint32_t rotary_dim,
						uint32_t pos,
						float    rope_theta,
						uint32_t rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_tokens * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	rope_apply_pair(vec, t, h, i, pos + t, n_heads, head_dim, rotary_dim, rope_theta, rope_neox);
}

extern "C" __global__ __launch_bounds__(256) void rope_apply(float   *vec,
				      uint32_t n_tokens,
				      uint32_t n_heads,
				      uint32_t head_dim,
				      uint32_t rotary_dim,
				      uint32_t pos,
				      float    rope_theta,
				      uint32_t rope_neox)
{
	rope_apply_impl(vec, n_tokens, n_heads, head_dim, rotary_dim, pos, rope_theta, rope_neox);
}

/* rope_apply_ind: rope_apply for a HIP Graph decode replay. The position is read from
 * d_step_args[DECODE_STEP_ARG_POS] (device-resident DecodeStepArgs) instead of a launch scalar. */
extern "C" __global__ __launch_bounds__(256) void rope_apply_ind(float          *vec,
					  const uint32_t *d_step_args,
					  uint32_t        n_tokens,
					  uint32_t        n_heads,
					  uint32_t        head_dim,
					  uint32_t        rotary_dim,
					  float           rope_theta,
					  uint32_t        rope_neox)
{
	rope_apply_impl(vec, n_tokens, n_heads, head_dim, rotary_dim, d_step_args[DECODE_STEP_ARG_POS],
			rope_theta, rope_neox);
}

extern "C" __global__ __launch_bounds__(256) void rope_apply_batched(float          *vec,
					      const uint32_t *positions,
					      uint32_t        n_items,
					      uint32_t        n_heads,
					      uint32_t        head_dim,
					      uint32_t        rotary_dim,
					      float           rope_theta,
					      uint32_t        rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_items * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	rope_apply_pair(vec, t, h, i, positions[t], n_heads, head_dim, rotary_dim, rope_theta, rope_neox);
}

/*
 * qk_norm_rope_impl: fused optional Q/gate split, optional per-head Q/K RMSNorm, and NeoX/interleaved RoPE.
 *   Grid: (nh + nkvh, n_tokens, 1), Block: (128 or 256, 1, 1), Shared: hd * sizeof(float)
 */
__device__ __forceinline__ void qk_norm_rope_impl(const float *q_raw,
						  float       *q_out,
						  float       *gate_out,
						  float       *k_buf,
						  const float *q_norm_w,
						  const float *k_norm_w,
						  uint32_t     n_tokens,
						  uint32_t     nh,
						  uint32_t     nkvh,
						  uint32_t     hd,
						  uint32_t     rot_dim,
						  uint32_t     pos,
						  uint32_t     has_output_gate,
						  uint32_t     has_q_norm,
						  uint32_t     has_k_norm,
						  uint32_t     rope_neox,
						  float        eps,
						  float        rope_theta)
{
	const uint32_t hk = blockIdx.x;
	const uint32_t t  = blockIdx.y;
	if (hk >= nh + nkvh || t >= n_tokens || hd == 0u)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const bool     is_k = (hk >= nh);
	const uint32_t h    = is_k ? (hk - nh) : hk;

	extern __shared__ float sh_vec[];
	__shared__ float sh_sum[32];

	const float *src      = nullptr;
	float       *dst      = nullptr;
	float       *gate_dst = nullptr;
	const float *norm_w   = nullptr;
	bool         do_norm  = false;

	if (!is_k) {
		const uint64_t q_base   = (static_cast<uint64_t>(t) * static_cast<uint64_t>(nh) +
					   static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
		const uint64_t src_base = (has_output_gate != 0u)
						  ? ((static_cast<uint64_t>(t) * static_cast<uint64_t>(nh) +
						      static_cast<uint64_t>(h)) * static_cast<uint64_t>(2u * hd))
						  : q_base;
		src      = q_raw + src_base;
		dst      = q_out + q_base;
		gate_dst = (has_output_gate != 0u) ? (gate_out + q_base) : nullptr;
		do_norm  = (has_q_norm != 0u);
		norm_w   = q_norm_w;
	} else {
		const uint64_t k_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(nkvh) +
					 static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
		src     = k_buf + k_base;
		dst     = k_buf + k_base;
		do_norm = (has_k_norm != 0u);
		norm_w  = k_norm_w;
	}

	float ss = 0.0f;
	for (uint32_t d = tid; d < hd; d += tg_size) {
		const float v = src[d];
		sh_vec[d] = v;
		if (gate_dst != nullptr)
			gate_dst[d] = src[hd + d];
		if (do_norm)
			ss = fmaf(v, v, ss);
	}

	if (do_norm) {
		ss = wave32_sum(ss);
		if (lane == 0u)
			sh_sum[warp] = ss;
		__syncthreads();

		if (warp == 0u) {
			float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
			val = wave32_sum(val);
			if (lane == 0u)
				sh_sum[0] = rsqrtf(val / static_cast<float>(hd) + eps);
		}
		__syncthreads();

		const float inv = sh_sum[0];
		for (uint32_t d = tid; d < hd; d += tg_size)
			sh_vec[d] = sh_vec[d] * inv * norm_w[d];
	}
	__syncthreads();

	const uint32_t eff_rdim = (rot_dim <= hd) ? rot_dim : hd;
	const uint32_t half_r   = (eff_rdim >= 2u) ? (eff_rdim >> 1) : 0u;
	if (half_r > 0u) {
		for (uint32_t i = tid; i < half_r; i += tg_size) {
			const float freq = 1.0f / powf(rope_theta,
						       2.0f * static_cast<float>(i) / static_cast<float>(eff_rdim));
			const float ang  = static_cast<float>(pos) * freq;
			const float c    = cosf(ang);
			const float s    = sinf(ang);

			const uint32_t idx0 = (rope_neox != 0u) ? i : (2u * i);
			const uint32_t idx1 = (rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

			const float x0 = sh_vec[idx0];
			const float x1 = sh_vec[idx1];
			sh_vec[idx0] = x0 * c - x1 * s;
			sh_vec[idx1] = x0 * s + x1 * c;
		}
		__syncthreads();
	}

	for (uint32_t d = tid; d < hd; d += tg_size)
		dst[d] = sh_vec[d];
}

extern "C" __global__ __launch_bounds__(256) void qk_norm_rope(const float *q_raw,
								float       *q_out,
								float       *gate_out,
								float       *k_buf,
								const float *q_norm_w,
								const float *k_norm_w,
								uint32_t     n_tokens,
								uint32_t     nh,
								uint32_t     nkvh,
								uint32_t     hd,
								uint32_t     rot_dim,
								uint32_t     pos_base,
								uint32_t     has_output_gate,
								uint32_t     has_q_norm,
								uint32_t     has_k_norm,
								uint32_t     rope_neox,
								float        eps,
								float        rope_theta)
{
	qk_norm_rope_impl(q_raw, q_out, gate_out, k_buf, q_norm_w, k_norm_w,
			  n_tokens, nh, nkvh, hd, rot_dim, pos_base + blockIdx.y,
			  has_output_gate, has_q_norm, has_k_norm, rope_neox, eps, rope_theta);
}

extern "C" __global__ __launch_bounds__(256) void qk_norm_rope_ind(const float    *q_raw,
								    float          *q_out,
								    float          *gate_out,
								    float          *k_buf,
								    const float    *q_norm_w,
								    const float    *k_norm_w,
								    uint32_t        n_tokens,
								    uint32_t        nh,
								    uint32_t        nkvh,
								    uint32_t        hd,
								    uint32_t        rot_dim,
								    const uint32_t *d_step_args,
								    uint32_t        has_output_gate,
								    uint32_t        has_q_norm,
								    uint32_t        has_k_norm,
								    uint32_t        rope_neox,
								    float           eps,
								    float           rope_theta)
{
	qk_norm_rope_impl(q_raw, q_out, gate_out, k_buf, q_norm_w, k_norm_w,
			  n_tokens, nh, nkvh, hd, rot_dim, d_step_args[DECODE_STEP_ARG_POS] + blockIdx.y,
			  has_output_gate, has_q_norm, has_k_norm, rope_neox, eps, rope_theta);
}

extern "C" __global__ __launch_bounds__(256) void qk_norm_rope_batched(const float    *q_raw,
									float          *q_out,
									float          *gate_out,
									float          *k_buf,
									const float    *q_norm_w,
									const float    *k_norm_w,
									uint32_t        n_tokens,
									uint32_t        nh,
									uint32_t        nkvh,
									uint32_t        hd,
									uint32_t        rot_dim,
									const uint32_t *positions,
									uint32_t        has_output_gate,
									uint32_t        has_q_norm,
									uint32_t        has_k_norm,
									uint32_t        rope_neox,
									float           eps,
									float           rope_theta)
{
	const uint32_t t = blockIdx.y;
	if (t >= n_tokens)
		return;
	qk_norm_rope_impl(q_raw, q_out, gate_out, k_buf, q_norm_w, k_norm_w,
			  n_tokens, nh, nkvh, hd, rot_dim, positions[t],
			  has_output_gate, has_q_norm, has_k_norm, rope_neox, eps, rope_theta);
}

extern "C" __global__ __launch_bounds__(256) void kv_cache_write(const float *k_in,
					  const float *v_in,
					  uint16_t    *k_cache,
					  uint16_t    *v_cache,
					  uint32_t     n_tokens,
					  uint32_t     n_kv_heads,
					  uint32_t     head_dim,
					  uint32_t     pos)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t stride = n_kv_heads * head_dim;
	const uint32_t total  = n_tokens * stride;
	if (gid >= total)
		return;

	const uint32_t t   = gid / stride;
	const uint32_t rem = gid % stride;
	const uint64_t dst = static_cast<uint64_t>(pos + t) * static_cast<uint64_t>(stride) +
			     static_cast<uint64_t>(rem);
	k_cache[dst] = f32_to_f16_bits(k_in[gid]);
	v_cache[dst] = f32_to_f16_bits(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)       */
/*    Dynamic shared memory: 4 * head_dim * sizeof(float)                     */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void gqa_attention_head(const float    *q,
						   const uint16_t *k_cache_slot,
						   const uint16_t *v_cache_slot,
						   const float    *gate,
						   float          *out,
						   float          *sh_o,
						   float          *sh_m,
						   float          *sh_l,
						   uint32_t        h,
						   uint32_t        t,
						   uint32_t        seq_len,
						   uint32_t        n_heads,
						   uint32_t        n_kv_heads,
						   uint32_t        head_dim,
						   uint32_t        has_output_gate,
						   float           scale)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t hd        = head_dim;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const uint64_t kv_stride = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(hd);
	const uint64_t kvh_off   = static_cast<uint64_t>(kvh) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;

	float *my_o = sh_o + warp * hd;
	for (uint32_t i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint32_t s = warp; s < seq_len; s += n_warps) {
		const uint16_t *ks = k_cache_slot + static_cast<uint64_t>(s) * kv_stride + kvh_off;
		const uint16_t *vs = v_cache_slot + static_cast<uint64_t>(s) * kv_stride + kvh_off;

		float dot = 0.0f;
		for (uint32_t i = lane; i < hd; i += 32u)
			dot = fmaf(qh[i], f16_bits_to_f32(ks[i]), dot);
		const float sc = wave32_sum_all(dot) * scale;

		const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
		const float w     = expf(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = fmaf(w, f16_bits_to_f32(vs[i]), my_o[i] * alpha);
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention(const float    *q,
					 const uint16_t *k_cache,
					 const uint16_t *v_cache,
					 const float    *gate,
					 float          *out,
					 uint32_t        n_tokens,
					 uint32_t        n_heads,
					 uint32_t        n_kv_heads,
					 uint32_t        head_dim,
					 uint32_t        pos,
					 uint32_t        has_output_gate,
					 float           scale)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_tokens)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[8];
	__shared__ float sh_l[8];

	gqa_attention_head(q, k_cache, v_cache, gate, out, sh_o, sh_m, sh_l,
			   h, t, pos + t + 1u, n_heads, n_kv_heads, head_dim,
			   has_output_gate, scale);
}

/* -------------------------------------------------------------------------- */
/* 5b. Stage 2b.4 Paged KV Write, Paged GQA & Adaptive Split-K FlashDecoding  */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void kv_cache_write_paged_impl(
	const float    *k_in,
	const float    *v_in,
	uint8_t        *k_pool,
	uint8_t        *v_pool,
	const uint32_t *block_tables,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_tokens,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        is_batched,
	uint32_t        use_group32)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
			     static_cast<uint64_t>(threadIdx.x);

	if (use_group32 != 0u) {
		const uint32_t n_groups = head_dim >> 5;
		const uint64_t stride_g = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(n_groups);
		const uint64_t total    = static_cast<uint64_t>(n_tokens) * stride_g;
		if (gid >= total)
			return;

		const uint32_t tok = static_cast<uint32_t>(gid / stride_g);
		const uint32_t rem = static_cast<uint32_t>(gid % stride_g);
		const uint32_t kvh = rem / n_groups;
		const uint32_t grp = rem % n_groups;

		const uint32_t sid  = (is_batched != 0u) ? slot_ids[tok] : slot_id;
		const uint32_t pos  = (is_batched != 0u) ? positions[tok] : (pos_base + tok);
		const uint32_t phys = block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) +
						   static_cast<uint64_t>(pos >> KV_BLOCK_SHIFT)];
		const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

		const uint64_t src_off = (static_cast<uint64_t>(tok) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh)) * static_cast<uint64_t>(head_dim) +
					 static_cast<uint64_t>(grp) * 32ull;
		const uint64_t k_grp_bytes = (kv_type_k == KV_TYPE_F16) ? 64ull
					     : ((kv_type_k == KV_TYPE_Q8_0) ? 34ull : 18ull);
		const uint64_t v_grp_bytes = (kv_type_v == KV_TYPE_F16) ? 64ull
					     : ((kv_type_v == KV_TYPE_Q8_0) ? 34ull : 18ull);

		const uint64_t k_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes) +
				       static_cast<uint64_t>(grp) * k_grp_bytes;
		const uint64_t v_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes) +
				       static_cast<uint64_t>(grp) * v_grp_bytes;

		kv_pack_group32(kv_type_k, k_in + src_off, k_pool + k_dst);
		kv_pack_group32(kv_type_v, v_in + src_off, v_pool + v_dst);
		return;
	}

	/* F16-only element-per-thread fallback when head_dim % 32 != 0 */
	const uint64_t stride = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(head_dim);
	const uint64_t total  = static_cast<uint64_t>(n_tokens) * stride;
	if (gid >= total)
		return;

	const uint32_t tok = static_cast<uint32_t>(gid / stride);
	const uint32_t rem = static_cast<uint32_t>(gid % stride);
	const uint32_t kvh = rem / head_dim;
	const uint32_t d   = rem % head_dim;

	const uint32_t sid  = (is_batched != 0u) ? slot_ids[tok] : slot_id;
	const uint32_t pos  = (is_batched != 0u) ? positions[tok] : (pos_base + tok);
	const uint32_t phys = block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) +
					   static_cast<uint64_t>(pos >> KV_BLOCK_SHIFT)];
	const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

	const uint64_t k_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes) +
			       static_cast<uint64_t>(d) * 2ull;
	const uint64_t v_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes) +
			       static_cast<uint64_t>(d) * 2ull;
	write_u16_le(k_pool + k_dst, f32_to_f16_bits(k_in[gid]));
	write_u16_le(v_pool + v_dst, f32_to_f16_bits(v_in[gid]));
}

extern "C" __global__ __launch_bounds__(256) void kv_cache_write_paged(
	const float    *k_in,
	const float    *v_in,
	uint8_t        *k_pool,
	uint8_t        *v_pool,
	const uint32_t *block_tables,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_tokens,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        is_batched,
	uint32_t        use_group32)
{
	kv_cache_write_paged_impl(k_in, v_in, k_pool, v_pool, block_tables, slot_ids, positions, n_tokens,
				  n_kv_heads, head_dim, slot_id, pos_base, max_blocks_per_slot, kv_type_k,
				  kv_type_v, k_row_bytes, v_row_bytes, is_batched, use_group32);
}

/* kv_cache_write_paged_ind: kv_cache_write_paged for a HIP Graph decode replay. The slot and the first
 * position come from d_step_args[DECODE_STEP_ARG_SLOT / DECODE_STEP_ARG_POS]; token t of the chunk lands
 * at position pos + t of that slot (single sequence, never batched). */
extern "C" __global__ __launch_bounds__(256) void kv_cache_write_paged_ind(
	const float    *k_in,
	const float    *v_in,
	uint8_t        *k_pool,
	uint8_t        *v_pool,
	const uint32_t *block_tables,
	const uint32_t *d_step_args,
	uint32_t        n_tokens,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        use_group32)
{
	kv_cache_write_paged_impl(k_in, v_in, k_pool, v_pool, block_tables, nullptr, nullptr, n_tokens,
				  n_kv_heads, head_dim, d_step_args[DECODE_STEP_ARG_SLOT],
				  d_step_args[DECODE_STEP_ARG_POS], max_blocks_per_slot, kv_type_k, kv_type_v,
				  k_row_bytes, v_row_bytes, 0u, use_group32);
}

/* Shared block-range online-softmax core across 4 Wave32 warps (blockDim.x == 128).
 * Resolves phys_blk once per 16-token logical block and reduces partial (m, l, O)
 * across the 4 waves in LDS (4 * hd + 16 floats). */
__device__ __forceinline__ void gqa_load_kv_vec4(uint32_t       kv_type,
						 const uint8_t *row,
						 uint32_t       d,
						 bool           f16_aligned,
						 float         &v0,
						 float         &v1,
						 float         &v2,
						 float         &v3)
{
	if (kv_type == KV_TYPE_F16) {
		if (f16_aligned) {
			const uint2 pk = *reinterpret_cast<const uint2 *>(row + static_cast<uint64_t>(d) * 2ull);
			v0 = f16_bits_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu));
			v1 = f16_bits_to_f32(static_cast<uint16_t>(pk.x >> 16));
			v2 = f16_bits_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu));
			v3 = f16_bits_to_f32(static_cast<uint16_t>(pk.y >> 16));
		} else {
			const uint8_t *p = row + static_cast<uint64_t>(d) * 2ull;
			v0 = read_f16_le(p + 0u);
			v1 = read_f16_le(p + 2u);
			v2 = read_f16_le(p + 4u);
			v3 = read_f16_le(p + 6u);
		}
		return;
	}
	const uint32_t grp = d >> 5;
	const uint32_t j   = d & 31u;
	if (kv_type == KV_TYPE_Q8_0) {
		const uint8_t *blk = row + static_cast<uint64_t>(grp) * 34ull;
		const float    sc  = read_f16_le(blk);
		v0 = sc * static_cast<float>(static_cast<int8_t>(blk[2u + j + 0u]));
		v1 = sc * static_cast<float>(static_cast<int8_t>(blk[2u + j + 1u]));
		v2 = sc * static_cast<float>(static_cast<int8_t>(blk[2u + j + 2u]));
		v3 = sc * static_cast<float>(static_cast<int8_t>(blk[2u + j + 3u]));
		return;
	}
	if (kv_type == KV_TYPE_Q4_0) {
		const uint8_t *blk = row + static_cast<uint64_t>(grp) * 18ull;
		const float    sc  = read_f16_le(blk);
		const uint32_t jb  = 2u + (j & 15u);
		const bool     hi  = (j >= 16u);
		const uint8_t  b0  = blk[jb + 0u];
		const uint8_t  b1  = blk[jb + 1u];
		const uint8_t  b2  = blk[jb + 2u];
		const uint8_t  b3  = blk[jb + 3u];
		v0 = sc * static_cast<float>(static_cast<int32_t>(hi ? (b0 >> 4) : (b0 & 0x0Fu)) - 8);
		v1 = sc * static_cast<float>(static_cast<int32_t>(hi ? (b1 >> 4) : (b1 & 0x0Fu)) - 8);
		v2 = sc * static_cast<float>(static_cast<int32_t>(hi ? (b2 >> 4) : (b2 & 0x0Fu)) - 8);
		v3 = sc * static_cast<float>(static_cast<int32_t>(hi ? (b3 >> 4) : (b3 & 0x0Fu)) - 8);
		return;
	}
	v0 = 0.0f;
	v1 = 0.0f;
	v2 = 0.0f;
	v3 = 0.0f;
}

template <uint32_t KV_TYPE>
__device__ __forceinline__ float gqa_dot_vec4(const float   q_reg[8],
					      const uint8_t *ks,
					      uint32_t       lane,
					      uint32_t       head_dim,
					      bool           f16_aligned)
{
	float dot = 0.0f;
#pragma unroll
	for (uint32_t r = 0u; r < 2u; r++) {
		const uint32_t d = (lane + r * 32u) * 4u;
		if (d < head_dim) {
			float k0, k1, k2, k3;
			gqa_load_kv_vec4(KV_TYPE, ks, d, f16_aligned, k0, k1, k2, k3);
			const uint32_t base = r * 4u;
			dot = fmaf(q_reg[base + 0u], k0, dot);
			dot = fmaf(q_reg[base + 1u], k1, dot);
			dot = fmaf(q_reg[base + 2u], k2, dot);
			dot = fmaf(q_reg[base + 3u], k3, dot);
		}
	}
	return dot;
}

template <uint32_t KV_TYPE>
__device__ __forceinline__ void gqa_accum_vec4(float          o_reg[8],
					       const uint8_t *vs,
					       uint32_t       lane,
					       uint32_t       head_dim,
					       bool           f16_aligned,
					       float          w,
					       float          alpha)
{
#pragma unroll
	for (uint32_t r = 0u; r < 2u; r++) {
		const uint32_t d = (lane + r * 32u) * 4u;
		if (d < head_dim) {
			float v0, v1, v2, v3;
			gqa_load_kv_vec4(KV_TYPE, vs, d, f16_aligned, v0, v1, v2, v3);
			const uint32_t base = r * 4u;
			o_reg[base + 0u] = fmaf(w, v0, o_reg[base + 0u] * alpha);
			o_reg[base + 1u] = fmaf(w, v1, o_reg[base + 1u] * alpha);
			o_reg[base + 2u] = fmaf(w, v2, o_reg[base + 2u] * alpha);
			o_reg[base + 3u] = fmaf(w, v3, o_reg[base + 3u] * alpha);
		}
	}
}

template <uint32_t KV_TYPE>
__device__ __forceinline__ float gqa_dot_reg_scalar(const float   q_reg[8],
						    const uint8_t *ks,
						    uint32_t       lane,
						    uint32_t       head_dim)
{
	float dot = 0.0f;
#pragma unroll
	for (uint32_t r = 0u; r < 8u; r++) {
		const uint32_t i = lane + r * 32u;
		if (i < head_dim)
			dot = fmaf(q_reg[r], kv_load_elem(KV_TYPE, ks, i), dot);
	}
	return dot;
}

template <uint32_t KV_TYPE>
__device__ __forceinline__ void gqa_accum_reg_scalar(float          o_reg[8],
						     const uint8_t *vs,
						     uint32_t       lane,
						     uint32_t       head_dim,
						     float          w,
						     float          alpha)
{
#pragma unroll
	for (uint32_t r = 0u; r < 8u; r++) {
		const uint32_t i = lane + r * 32u;
		if (i < head_dim)
			o_reg[r] = fmaf(w, kv_load_elem(KV_TYPE, vs, i), o_reg[r] * alpha);
	}
}

__device__ __forceinline__ void gqa_paged_block_range(const float    *qh,
						      const uint8_t  *k_pool,
						      const uint8_t  *v_pool,
						      const uint32_t *slot_bt,
						      float          *sh_o,
						      float          *sh_m,
						      float          *sh_l,
						      uint32_t        kvh,
						      uint32_t        n_kv_heads,
						      uint32_t        head_dim,
						      uint32_t        seq_len,
						      uint32_t        b0,
						      uint32_t        b1,
						      uint32_t        kv_type_k,
						      uint32_t        kv_type_v,
						      uint32_t        k_row_bytes,
						      uint32_t        v_row_bytes,
						      float           scale,
						      bool           &have_m_out,
						      float          &m_global_out,
						      float          &l_global_out,
						      float           sg_scale_out[4])
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	float *my_o = sh_o + warp * head_dim;
	float  m_sg = -INFINITY;
	float  l_sg = 0.0f;

	const uint64_t k_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(k_row_bytes);
	const uint64_t v_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(v_row_bytes);

	if (head_dim <= 256u) {
		float q_reg[8];
		float o_reg[8];
#pragma unroll
		for (uint32_t r = 0u; r < 8u; r++) {
			q_reg[r] = 0.0f;
			o_reg[r] = 0.0f;
		}

		if ((head_dim & 3u) == 0u) {
			const bool k_f16_aligned = ((reinterpret_cast<uintptr_t>(k_pool) & 7u) == 0u) &&
						   ((k_row_bytes & 7u) == 0u);
			const bool v_f16_aligned = ((reinterpret_cast<uintptr_t>(v_pool) & 7u) == 0u) &&
						   ((v_row_bytes & 7u) == 0u);
#pragma unroll
			for (uint32_t r = 0u; r < 2u; r++) {
				const uint32_t d = (lane + r * 32u) * 4u;
				if (d < head_dim) {
					const uint32_t base = r * 4u;
					q_reg[base + 0u] = qh[d + 0u];
					q_reg[base + 1u] = qh[d + 1u];
					q_reg[base + 2u] = qh[d + 2u];
					q_reg[base + 3u] = qh[d + 3u];
				}
			}

			for (uint32_t b = b0; b < b1; b++) {
				const uint32_t phys     = slot_bt[b];
				const uint32_t tok_base = b << KV_BLOCK_SHIFT;
				const uint32_t rem      = seq_len - tok_base;
				const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

				const uint64_t kvh_blk = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
							 static_cast<uint64_t>(kvh);
				const uint8_t *k_blk = k_pool + kvh_blk * k_blk_stride;
				const uint8_t *v_blk = v_pool + kvh_blk * v_blk_stride;

				for (uint32_t off = warp; off < blk_len; off += n_warps) {
					const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
					const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

					float dot = 0.0f;
					if (kv_type_k == KV_TYPE_F16)
						dot = gqa_dot_vec4<KV_TYPE_F16>(q_reg, ks, lane, head_dim, k_f16_aligned);
					else if (kv_type_k == KV_TYPE_Q8_0)
						dot = gqa_dot_vec4<KV_TYPE_Q8_0>(q_reg, ks, lane, head_dim, false);
					else if (kv_type_k == KV_TYPE_Q4_0)
						dot = gqa_dot_vec4<KV_TYPE_Q4_0>(q_reg, ks, lane, head_dim, false);
					const float sc = warp_sum_32(dot) * scale;

					const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
					const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
					const float w     = expf(sc - m_new);

					l_sg = l_sg * alpha + w;
					m_sg = m_new;

					if (kv_type_v == KV_TYPE_F16) {
						gqa_accum_vec4<KV_TYPE_F16>(o_reg, vs, lane, head_dim, v_f16_aligned, w, alpha);
					} else if (kv_type_v == KV_TYPE_Q8_0) {
						gqa_accum_vec4<KV_TYPE_Q8_0>(o_reg, vs, lane, head_dim, false, w, alpha);
					} else if (kv_type_v == KV_TYPE_Q4_0) {
						gqa_accum_vec4<KV_TYPE_Q4_0>(o_reg, vs, lane, head_dim, false, w, alpha);
					} else {
#pragma unroll
						for (uint32_t r = 0u; r < 8u; r++)
							o_reg[r] *= alpha;
					}
				}
			}

#pragma unroll
			for (uint32_t r = 0u; r < 2u; r++) {
				const uint32_t d = (lane + r * 32u) * 4u;
				if (d < head_dim) {
					const uint32_t base = r * 4u;
					my_o[d + 0u] = o_reg[base + 0u];
					my_o[d + 1u] = o_reg[base + 1u];
					my_o[d + 2u] = o_reg[base + 2u];
					my_o[d + 3u] = o_reg[base + 3u];
				}
			}
		} else {
#pragma unroll
			for (uint32_t r = 0u; r < 8u; r++) {
				const uint32_t i = lane + r * 32u;
				if (i < head_dim)
					q_reg[r] = qh[i];
			}

			for (uint32_t b = b0; b < b1; b++) {
				const uint32_t phys     = slot_bt[b];
				const uint32_t tok_base = b << KV_BLOCK_SHIFT;
				const uint32_t rem      = seq_len - tok_base;
				const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

				const uint64_t kvh_blk = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
							 static_cast<uint64_t>(kvh);
				const uint8_t *k_blk = k_pool + kvh_blk * k_blk_stride;
				const uint8_t *v_blk = v_pool + kvh_blk * v_blk_stride;

				for (uint32_t off = warp; off < blk_len; off += n_warps) {
					const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
					const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

					float dot = 0.0f;
					if (kv_type_k == KV_TYPE_F16)
						dot = gqa_dot_reg_scalar<KV_TYPE_F16>(q_reg, ks, lane, head_dim);
					else if (kv_type_k == KV_TYPE_Q8_0)
						dot = gqa_dot_reg_scalar<KV_TYPE_Q8_0>(q_reg, ks, lane, head_dim);
					else if (kv_type_k == KV_TYPE_Q4_0)
						dot = gqa_dot_reg_scalar<KV_TYPE_Q4_0>(q_reg, ks, lane, head_dim);
					const float sc = warp_sum_32(dot) * scale;

					const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
					const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
					const float w     = expf(sc - m_new);

					l_sg = l_sg * alpha + w;
					m_sg = m_new;

					if (kv_type_v == KV_TYPE_F16) {
						gqa_accum_reg_scalar<KV_TYPE_F16>(o_reg, vs, lane, head_dim, w, alpha);
					} else if (kv_type_v == KV_TYPE_Q8_0) {
						gqa_accum_reg_scalar<KV_TYPE_Q8_0>(o_reg, vs, lane, head_dim, w, alpha);
					} else if (kv_type_v == KV_TYPE_Q4_0) {
						gqa_accum_reg_scalar<KV_TYPE_Q4_0>(o_reg, vs, lane, head_dim, w, alpha);
					} else {
#pragma unroll
						for (uint32_t r = 0u; r < 8u; r++)
							o_reg[r] *= alpha;
					}
				}
			}

#pragma unroll
			for (uint32_t r = 0u; r < 8u; r++) {
				const uint32_t i = lane + r * 32u;
				if (i < head_dim)
					my_o[i] = o_reg[r];
			}
		}
	} else {
		for (uint32_t i = lane; i < head_dim; i += 32u)
			my_o[i] = 0.0f;

		for (uint32_t b = b0; b < b1; b++) {
			const uint32_t phys     = slot_bt[b];
			const uint32_t tok_base = b << KV_BLOCK_SHIFT;
			const uint32_t rem      = seq_len - tok_base;
			const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

			const uint64_t kvh_blk = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
						 static_cast<uint64_t>(kvh);
			const uint8_t *k_blk = k_pool + kvh_blk * k_blk_stride;
			const uint8_t *v_blk = v_pool + kvh_blk * v_blk_stride;

			for (uint32_t off = warp; off < blk_len; off += n_warps) {
				const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
				const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

				float dot = 0.0f;
				if (kv_type_k == KV_TYPE_F16) {
					for (uint32_t i = lane; i < head_dim; i += 32u)
						dot = fmaf(qh[i], kv_load_elem(KV_TYPE_F16, ks, i), dot);
				} else if (kv_type_k == KV_TYPE_Q8_0) {
					for (uint32_t i = lane; i < head_dim; i += 32u)
						dot = fmaf(qh[i], kv_load_elem(KV_TYPE_Q8_0, ks, i), dot);
				} else if (kv_type_k == KV_TYPE_Q4_0) {
					for (uint32_t i = lane; i < head_dim; i += 32u)
						dot = fmaf(qh[i], kv_load_elem(KV_TYPE_Q4_0, ks, i), dot);
				}
				const float sc = warp_sum_32(dot) * scale;

				const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
				const float w     = expf(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				if (kv_type_v == KV_TYPE_F16) {
					for (uint32_t i = lane; i < head_dim; i += 32u)
						my_o[i] = fmaf(w, kv_load_elem(KV_TYPE_F16, vs, i), my_o[i] * alpha);
				} else if (kv_type_v == KV_TYPE_Q8_0) {
					for (uint32_t i = lane; i < head_dim; i += 32u)
						my_o[i] = fmaf(w, kv_load_elem(KV_TYPE_Q8_0, vs, i), my_o[i] * alpha);
				} else if (kv_type_v == KV_TYPE_Q4_0) {
					for (uint32_t i = lane; i < head_dim; i += 32u)
						my_o[i] = fmaf(w, kv_load_elem(KV_TYPE_Q4_0, vs, i), my_o[i] * alpha);
				} else {
					for (uint32_t i = lane; i < head_dim; i += 32u)
						my_o[i] *= alpha;
				}
			}
		}
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	for (uint32_t k = 0u; k < 4u; k++) {
		if (k < n_warps && sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale_out[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale_out[k] = 0.0f;
		}
	}

	have_m_out   = have_m;
	m_global_out = m_global;
	l_global_out = l_global;
}

/* One (head h, item t) of paged GQA attention over the first seq_len cached rows of slot sid. sh_o is the
 * 4 * head_dim float LDS partial buffer; sh_m / sh_l hold 4 floats each. Shared by the launch-scalar kernel and
 * the DecodeStepArgs (_ind) kernel. */
__device__ __forceinline__ void gqa_attention_paged_head(const float    *q,
							 const uint8_t  *k_pool,
							 const uint8_t  *v_pool,
							 const uint32_t *block_tables,
							 const float    *gate,
							 float          *out,
							 float          *sh_o,
							 float          *sh_m,
							 float          *sh_l,
							 uint32_t        h,
							 uint32_t        t,
							 uint32_t        sid,
							 uint32_t        seq_len,
							 uint32_t        n_heads,
							 uint32_t        n_kv_heads,
							 uint32_t        head_dim,
							 uint32_t        max_blocks_per_slot,
							 uint32_t        kv_type_k,
							 uint32_t        kv_type_v,
							 uint32_t        k_row_bytes,
							 uint32_t        v_row_bytes,
							 uint32_t        has_output_gate,
							 float           scale)
{
	const uint32_t tid        = threadIdx.x;
	const uint32_t tg_size    = blockDim.x;
	const uint32_t n_warps    = tg_size >> 5;
	const uint32_t gqa_ratio  = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh        = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
	const uint32_t total_blks = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;

	const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	bool  have_m   = false;
	float m_global = -INFINITY;
	float l_global = 0.0f;
	float sg_scale[4];

	gqa_paged_block_range(q + q_base, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
			      kvh, n_kv_heads, head_dim, seq_len, 0u, total_blks,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale,
			      have_m, m_global, l_global, sg_scale);

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	for (uint32_t i = tid; i < head_dim; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * head_dim + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	uint32_t        is_batched,
	float           scale)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	gqa_attention_paged_head(q, k_pool, v_pool, block_tables, gate, out, sh_o, sh_m, sh_l, h, t, sid,
				 seq_len, n_heads, n_kv_heads, head_dim, max_blocks_per_slot, kv_type_k,
				 kv_type_v, k_row_bytes, v_row_bytes, has_output_gate, scale);
}

/* gqa_attention_paged_ind: gqa_attention_paged for a HIP Graph decode replay (single sequence). The slot and
 * the visible KV rows come from d_step_args[DECODE_STEP_ARG_SLOT / DECODE_STEP_ARG_N_KV]; item t attends to
 * n_kv + t rows. Same grid, block and dynamic LDS (4 * head_dim floats). */
extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_ind(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	const uint32_t *d_step_args,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	float           scale)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	gqa_attention_paged_head(q, k_pool, v_pool, block_tables, gate, out, sh_o, sh_m, sh_l, h, t,
				 d_step_args[DECODE_STEP_ARG_SLOT], d_step_args[DECODE_STEP_ARG_N_KV] + t,
				 n_heads, n_kv_heads, head_dim, max_blocks_per_slot, kv_type_k, kv_type_v,
				 k_row_bytes, v_row_bytes, has_output_gate, scale);
}

/* One (head h, item t, split) partial of paged split-K attention over the first seq_len cached rows of slot sid;
 * writes the normalized partial output and its (m, l) pair for gqa_splitk_reduce. sh_o / sh_m / sh_l as in
 * gqa_attention_paged_head. Shared by the launch-scalar kernel and the DecodeStepArgs (_ind) kernel. */
__device__ __forceinline__ void gqa_attention_paged_splitk_head(const float    *q,
								const uint8_t  *k_pool,
								const uint8_t  *v_pool,
								const uint32_t *block_tables,
								float          *splitk_o,
								float          *splitk_ml,
								float          *sh_o,
								float          *sh_m,
								float          *sh_l,
								uint32_t        h,
								uint32_t        t,
								uint32_t        split,
								uint32_t        sid,
								uint32_t        seq_len,
								uint32_t        n_heads,
								uint32_t        n_kv_heads,
								uint32_t        head_dim,
								uint32_t        max_blocks_per_slot,
								uint32_t        kv_type_k,
								uint32_t        kv_type_v,
								uint32_t        k_row_bytes,
								uint32_t        v_row_bytes,
								uint32_t        n_splits,
								float           scale)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t total_blks     = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;
	const uint32_t blks_per_split = (total_blks + n_splits - 1u) / n_splits;
	const uint32_t b0             = split * blks_per_split;
	const uint32_t b1             = (b0 + blks_per_split < total_blks) ? (b0 + blks_per_split) : total_blks;

	const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits) +
				static_cast<uint64_t>(split);

	if (b0 >= total_blks) {
		if (tid == 0u) {
			splitk_ml[ml_idx * 2ull]       = -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	bool  have_m   = false;
	float m_global = -INFINITY;
	float l_global = 0.0f;
	float sg_scale[4];

	gqa_paged_block_range(q + q_base, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
			      kvh, n_kv_heads, head_dim, seq_len, b0, b1,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale,
			      have_m, m_global, l_global, sg_scale);

	if (tid == 0u) {
		splitk_ml[ml_idx * 2ull]        = have_m ? m_global : -INFINITY;
		splitk_ml[ml_idx * 2ull + 1ull] = l_global;
	}

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	float *o_dst = splitk_o + ml_idx * static_cast<uint64_t>(head_dim);
	for (uint32_t i = tid; i < head_dim; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * head_dim + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	float          *splitk_o,
	float          *splitk_ml,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        is_batched,
	uint32_t        n_splits,
	float           scale)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 32u || split >= n_splits)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	gqa_attention_paged_splitk_head(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml, sh_o, sh_m, sh_l,
					h, t, split, sid, seq_len, n_heads, n_kv_heads, head_dim,
					max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					n_splits, scale);
}

/* gqa_attention_paged_splitk_ind: gqa_attention_paged_splitk for a HIP Graph decode replay (single sequence).
 * The slot and the visible KV rows come from d_step_args[DECODE_STEP_ARG_SLOT / DECODE_STEP_ARG_N_KV]; the
 * split count is fixed by the recording (it sets the grid), splits past the last block write an empty
 * (m = -inf, l = 0) pair that gqa_splitk_reduce skips. Same block and dynamic LDS (4 * head_dim floats). */
extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk_ind(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	float          *splitk_o,
	float          *splitk_ml,
	const uint32_t *d_step_args,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        n_splits,
	float           scale)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 32u || split >= n_splits)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	gqa_attention_paged_splitk_head(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml, sh_o, sh_m, sh_l,
					h, t, split, d_step_args[DECODE_STEP_ARG_SLOT],
					d_step_args[DECODE_STEP_ARG_N_KV] + t, n_heads, n_kv_heads, head_dim,
					max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					n_splits, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_splitk_reduce(
	const float *splitk_o,
	const float *splitk_ml,
	const float *gate,
	float       *out,
	uint32_t     n_items,
	uint32_t     n_heads,
	uint32_t     head_dim,
	uint32_t     n_splits,
	uint32_t     has_output_gate)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 32u)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t ns      = n_splits;

	__shared__ float sh_m[32];
	__shared__ float sh_l[32];
	__shared__ float sh_w[32];

	const uint64_t ml_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				  static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits);

	if (tid < ns) {
		sh_m[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull];
		sh_l[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull + 1ull];
	}
	__syncthreads();

	if (tid == 0u) {
		bool  have_m   = false;
		float m_global = -INFINITY;
		for (uint32_t s = 0u; s < ns; s++) {
			if (sh_l[s] > 0.0f) {
				m_global = have_m ? fmaxf(m_global, sh_m[s]) : sh_m[s];
				have_m = true;
			}
		}
		float l_sum = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			if (sh_l[s] > 0.0f) {
				const float w = sh_l[s] * expf(sh_m[s] - m_global);
				sh_w[s] = w;
				l_sum += w;
			} else {
				sh_w[s] = 0.0f;
			}
		}
		sh_l[0] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	}
	__syncthreads();

	const float inv_l = sh_l[0];
	const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);

	for (uint32_t d = tid; d < head_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			const float w = sh_w[s];
			if (w > 0.0f) {
				const uint64_t o_idx = (ml_base + static_cast<uint64_t>(s)) *
						       static_cast<uint64_t>(head_dim) +
						       static_cast<uint64_t>(d);
				acc = fmaf(splitk_o[o_idx], w, acc);
			}
		}
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + d]);
		out[q_base + d] = val;
	}
}

/* Stage 1B: tiled paged FlashAttention prefill; consumes KV_TYPE_*, KV_BLOCK_SIZE, kv_pool_row_offset, kv_load_elem above. */
#include "hip_flash_attn.hip"

/* DeepSeek-family MLA: compressed-KV commit / gather, absorbed Split-K decode, decompressed flash prefill and
 * noaux_tc MoE routing; consumes the paged-KV helpers above and the FlashAttention constants / helpers just included. */
#include "mla_ops.hip"

/* GLM-5.3-Flash (ArchKind::Glm5Next): generalized mHC, Kimi Delta Attention, DeepSeek Sparse Attention indexer + sparse
 * absorbed decode, clamped-SwiGLU expert helpers; consumes the MLA constants and latent row addressing just included. */
#include "glm5_ops.hip"

/* -------------------------------------------------------------------------- */
/* 6 & 7. Elementwise helpers: swiglu_mul, add_residual, zero_f32, concat_2d  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void swiglu_mul(const float *gate,
				      const float *up,
				      float       *out,
				      uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

extern "C" __global__ __launch_bounds__(256) void add_residual(float       *h,
					const float *x,
					uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	h[gid] += x[gid];
}

extern "C" __global__ __launch_bounds__(256) void zero_f32(float   *dst,
				    uint32_t count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] = 0.0f;
}

extern "C" __global__ __launch_bounds__(256) void concat_2d(const float *a,
				     const float *b,
				     float       *out,
				     uint32_t     n_tokens,
				     uint32_t     dim_a,
				     uint32_t     dim_b)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t row_w = dim_a + dim_b;
	const uint32_t total = n_tokens * row_w;
	if (gid >= total)
		return;
	const uint32_t t = gid / row_w;
	const uint32_t c = gid % row_w;
	if (c < dim_a)
		out[gid] = a[static_cast<uint64_t>(t) * static_cast<uint64_t>(dim_a) + static_cast<uint64_t>(c)];
	else
		out[gid] = b[static_cast<uint64_t>(t) * static_cast<uint64_t>(dim_b) + static_cast<uint64_t>(c - dim_a)];
}

/* -------------------------------------------------------------------------- */
/* 8. Gated DeltaNet: Conv1d + Recurrence + History                           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void deltanet_conv1d_silu(const float *qkv_in,
						const float *conv_w,
						float       *conv_state,
						float       *qkv_out,
						float       *hist_conv,
						uint32_t     n_tokens,
						uint32_t     qkv_dim,
						uint32_t     conv_k,
						uint32_t     record_history,
						uint32_t     max_hist_slots,
						uint32_t     hist_slot_offset)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= qkv_dim)
		return;

	const uint32_t conv_hist   = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_stride = static_cast<uint64_t>(qkv_dim) * static_cast<uint64_t>(conv_hist);
	const float   *wc          = conv_w + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_k);

	if (conv_k == 4u) {
		float *cs = conv_state + static_cast<uint64_t>(c) * 3ull;
		float s0 = cs[0];
		float s1 = cs[1];
		float s2 = cs[2];
		const float w0 = wc[0];
		const float w1 = wc[1];
		const float w2 = wc[2];
		const float w3 = wc[3];

		for (uint32_t t = 0u; t < n_tokens; t++) {
			const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
					     static_cast<uint64_t>(c);
			const float x_cur = qkv_in[idx];
			const float acc = fmaf(x_cur, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(c) * 3ull;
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

	float *cs = conv_state + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
				     static_cast<uint64_t>(c);
		const float x_cur = qkv_in[idx];
		float acc = 0.0f;
		if (conv_hist > 0u) {
			for (uint32_t m = 0u; m < conv_hist; m++)
				acc = fmaf(cs[m], wc[m], acc);
			acc = fmaf(x_cur, wc[conv_hist], acc);
			for (uint32_t m = 0u; m + 1u < conv_hist; m++)
				cs[m] = cs[m + 1u];
			cs[conv_hist - 1u] = x_cur;
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
				for (uint32_t m = 0u; m < conv_hist; m++)
					hs[m] = cs[m];
			}
		} else {
			acc = x_cur * wc[0];
		}
		qkv_out[idx] = silu_f32(acc);
	}
}

extern "C" __global__ __launch_bounds__(256) void deltanet_conv1d_silu_batched(const float    *qkv_in,
							const float    *conv_w,
							float          *conv_state,
							float          *qkv_out,
							const uint32_t *slot_ids,
							uint32_t        n_items,
							uint32_t        qkv_dim,
							uint32_t        conv_k)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_items * qkv_dim;
	if (gid >= total)
		return;

	const uint32_t t         = gid / qkv_dim;
	const uint32_t c         = gid % qkv_dim;
	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_off  = static_cast<uint64_t>(slot_ids[t]) *
				   static_cast<uint64_t>(qkv_dim) * static_cast<uint64_t>(conv_hist);
	const float   *wc        = conv_w + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_k);
	const float    x_cur     = qkv_in[gid];

	if (conv_k == 4u) {
		float *cs = conv_state + slot_off + static_cast<uint64_t>(c) * 3ull;
		const float s0 = cs[0];
		const float s1 = cs[1];
		const float s2 = cs[2];
		const float acc = fmaf(x_cur, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], s0 * wc[0])));
		cs[0] = s1;
		cs[1] = s2;
		cs[2] = x_cur;
		qkv_out[gid] = silu_f32(acc);
		return;
	}

	float acc = 0.0f;
	if (conv_hist > 0u) {
		float *cs = conv_state + slot_off + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
		for (uint32_t m = 0u; m < conv_hist; m++)
			acc = fmaf(cs[m], wc[m], acc);
		acc = fmaf(x_cur, wc[conv_hist], acc);
		for (uint32_t m = 0u; m + 1u < conv_hist; m++)
			cs[m] = cs[m + 1u];
		cs[conv_hist - 1u] = x_cur;
	} else {
		acc = x_cur * wc[0];
	}
	qkv_out[gid] = silu_f32(acc);
}

template <bool kSupportHistory>
__device__ __forceinline__ void deltanet_recurrence_norm_step(const float *qkv_conv,
							      const float *z_all,
							      const float *a_all,
							      const float *b_all,
							      const float *ssm_dt_bias,
							      const float *ssm_a,
							      const float *ssm_norm_w,
							      float       *delta_s_head,
							      float       *y_out,
							      float       *hist_s_head,
							      float       *q_sh,
							      float       *k_sh,
							      float       *y_sh,
							      float       *sh_red0,
							      float       *sh_red1,
							      float       *sh_pred,
							      float       *sh_y,
							      uint32_t     t,
							      uint32_t     vh,
							      uint32_t     kh,
							      uint32_t     qkv_dim,
							      uint32_t     inner_dim,
							      uint32_t     qk_total,
							      uint32_t     v_heads,
							      uint32_t     k_dim,
							      uint32_t     v_dim,
							      float        q_scale,
							      float        rms_eps,
							      uint32_t     gate_sigmoid,
							      bool         rec)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;
	const uint32_t k_dim4  = k_dim & ~3u;

	const float *qkv_t = qkv_conv + static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim);
	const float *qh_in = qkv_t + static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
	const float *kh_in = qkv_t + static_cast<uint64_t>(qk_total) +
			     static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
	const float *vh_in = qkv_t + static_cast<uint64_t>(2u * qk_total) +
			     static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);

	/* 1. Cooperatively load and L2-normalize Q[kh] and K[kh] */
	float q_ss = 0.0f;
	float k_ss = 0.0f;
	for (uint32_t i = tid; i < k_dim; i += tg_size) {
		const float qv = qh_in[i];
		const float kv = kh_in[i];
		q_sh[i] = qv;
		k_sh[i] = kv;
		q_ss = fmaf(qv, qv, q_ss);
		k_ss = fmaf(kv, kv, k_ss);
	}
	q_ss = wave32_sum(q_ss);
	k_ss = wave32_sum(k_ss);
	if (lane == 0u) {
		sh_red0[warp] = q_ss;
		sh_red1[warp] = k_ss;
	}
	__syncthreads();

	if (warp == 0u) {
		float vq = (lane < n_warps) ? sh_red0[lane] : 0.0f;
		float vk = (lane < n_warps) ? sh_red1[lane] : 0.0f;
		vq = wave32_sum(vq);
		vk = wave32_sum(vk);
		if (lane == 0u) {
			sh_red0[0] = q_scale * rsqrtf(vq + 1e-6f);
			sh_red1[0] = rsqrtf(vk + 1e-6f);
		}
	}
	__syncthreads();

	const float q_inv = sh_red0[0];
	const float k_inv = sh_red1[0];
	for (uint32_t i = tid; i < k_dim; i += tg_size) {
		q_sh[i] *= q_inv;
		k_sh[i] *= k_inv;
	}
	__syncthreads();

	/* 2. Per-head decay and beta scalars */
	const float a_in  = a_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
				  static_cast<uint64_t>(vh)] + ssm_dt_bias[vh];
	const float sp    = softplus_f32(a_in);
	const float decay = expf(ssm_a[vh] * sp);
	const float beta  = sigmoid_f32(b_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
					      static_cast<uint64_t>(vh)]);

	/* 3. State decay, prediction, rank-1 delta update, Q readout, optional history ring */
	float y_ss = 0.0f;
	const uint64_t vd = static_cast<uint64_t>(v_dim);
	if (k_dim > 0u && v_dim > 0u && k_dim <= 128u && v_dim <= 128u && tg_size >= 4u * v_dim) {
		/* Fast path: split k_dim across 4 partitions, hold each thread's <= 32 state elements
		 * in VGPRs across prediction + delta update + Q readout (single S read + single S write). */
		const uint32_t k_part  = tid / v_dim;
		const uint32_t j       = tid - k_part * v_dim;
		const bool     active  = (k_part < 4u);
		const uint32_t k_chunk = (k_dim + 3u) >> 2;
		const uint32_t k0_raw  = k_part * k_chunk;
		const uint32_t k0      = (k0_raw < k_dim) ? k0_raw : k_dim;
		const uint32_t k1      = (k0 + k_chunk < k_dim) ? (k0 + k_chunk) : k_dim;

		float s_reg[32];
		if (active) {
			const float *scol = delta_s_head + static_cast<uint64_t>(j);
			float pred_part = 0.0f;
			for (uint32_t i = k0, idx = 0u; i < k1; i++, idx++) {
				const float sv = scol[static_cast<uint64_t>(i) * vd];
				s_reg[idx] = sv;
				pred_part  = fmaf(sv, k_sh[i], pred_part);
			}
			sh_pred[k_part * v_dim + j] = pred_part;
		}
		__syncthreads();

		if (active) {
			const float pred_raw = sh_pred[j] +
					       sh_pred[v_dim + j] +
					       sh_pred[2u * v_dim + j] +
					       sh_pred[3u * v_dim + j];
			const float pred     = pred_raw * decay;
			const float delta    = beta * (vh_in[j] - pred);

			float *scol = delta_s_head + static_cast<uint64_t>(j);
			float *hcol = (kSupportHistory && rec) ? (hist_s_head + static_cast<uint64_t>(j)) : scol;
			float  y_part = 0.0f;
			for (uint32_t i = k0, idx = 0u; i < k1; i++, idx++) {
				const float sn = fmaf(s_reg[idx], decay, k_sh[i] * delta);
				scol[static_cast<uint64_t>(i) * vd] = sn;
				if (kSupportHistory && rec)
					hcol[static_cast<uint64_t>(i) * vd] = sn;
				y_part = fmaf(sn, q_sh[i], y_part);
			}
			sh_y[k_part * v_dim + j] = y_part;
		}
		__syncthreads();

		if (tid < v_dim) {
			const float y_val = sh_y[tid] +
					    sh_y[v_dim + tid] +
					    sh_y[2u * v_dim + tid] +
					    sh_y[3u * v_dim + tid];
			y_sh[tid] = y_val;
			y_ss      = y_val * y_val;
		}
	} else {
		for (uint32_t j = tid; j < v_dim; j += tg_size) {
			float *scol = delta_s_head + static_cast<uint64_t>(j);
			float pred_raw = 0.0f;
			uint32_t i = 0u;
			for (; i < k_dim4; i += 4u) {
				pred_raw = fmaf(scol[static_cast<uint64_t>(i + 0u) * vd], k_sh[i + 0u], pred_raw);
				pred_raw = fmaf(scol[static_cast<uint64_t>(i + 1u) * vd], k_sh[i + 1u], pred_raw);
				pred_raw = fmaf(scol[static_cast<uint64_t>(i + 2u) * vd], k_sh[i + 2u], pred_raw);
				pred_raw = fmaf(scol[static_cast<uint64_t>(i + 3u) * vd], k_sh[i + 3u], pred_raw);
			}
			for (; i < k_dim; i++)
				pred_raw = fmaf(scol[static_cast<uint64_t>(i) * vd], k_sh[i], pred_raw);

			const float pred  = pred_raw * decay;
			const float delta = beta * (vh_in[j] - pred);
			float y_val = 0.0f;
			float *hcol = (kSupportHistory && rec) ? (hist_s_head + static_cast<uint64_t>(j)) : scol;

			i = 0u;
			for (; i < k_dim4; i += 4u) {
				const uint64_t o0 = static_cast<uint64_t>(i + 0u) * vd;
				const uint64_t o1 = static_cast<uint64_t>(i + 1u) * vd;
				const uint64_t o2 = static_cast<uint64_t>(i + 2u) * vd;
				const uint64_t o3 = static_cast<uint64_t>(i + 3u) * vd;
				const float sn0 = fmaf(scol[o0], decay, k_sh[i + 0u] * delta);
				const float sn1 = fmaf(scol[o1], decay, k_sh[i + 1u] * delta);
				const float sn2 = fmaf(scol[o2], decay, k_sh[i + 2u] * delta);
				const float sn3 = fmaf(scol[o3], decay, k_sh[i + 3u] * delta);
				scol[o0] = sn0; scol[o1] = sn1; scol[o2] = sn2; scol[o3] = sn3;
				if (kSupportHistory && rec) {
					hcol[o0] = sn0; hcol[o1] = sn1; hcol[o2] = sn2; hcol[o3] = sn3;
				}
				y_val = fmaf(sn0, q_sh[i + 0u], y_val);
				y_val = fmaf(sn1, q_sh[i + 1u], y_val);
				y_val = fmaf(sn2, q_sh[i + 2u], y_val);
				y_val = fmaf(sn3, q_sh[i + 3u], y_val);
			}
			for (; i < k_dim; i++) {
				const uint64_t oi = static_cast<uint64_t>(i) * vd;
				const float sn = fmaf(scol[oi], decay, k_sh[i] * delta);
				scol[oi] = sn;
				if (kSupportHistory && rec)
					hcol[oi] = sn;
				y_val = fmaf(sn, q_sh[i], y_val);
			}
			y_sh[j] = y_val;
			y_ss = fmaf(y_val, y_val, y_ss);
		}
	}
	/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) or Sigmoid(z) gating */
	y_ss = wave32_sum(y_ss);
	if (lane == 0u)
		sh_red0[warp] = y_ss;
	__syncthreads();

	if (warp == 0u) {
		float vy = (lane < n_warps) ? sh_red0[lane] : 0.0f;
		vy = wave32_sum(vy);
		if (lane == 0u)
			sh_red0[0] = rsqrtf(vy / static_cast<float>(v_dim) + rms_eps);
	}
	__syncthreads();

	const float y_inv = sh_red0[0];
	const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(inner_dim) +
				  static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		const float z_val = z_all[out_base + j];
		const float g_val = (gate_sigmoid != 0u) ? sigmoid_f32(z_val) : silu_f32(z_val);
		y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * g_val;
	}
}

/* Dynamic LDS layout (sh_mem):
 *   [0 .. k_dim)                       q_sh
 *   [k_dim .. 2*k_dim)                 k_sh
 *   [2*k_dim .. 2*k_dim + v_dim)       y_sh
 * When the 4-partition fast path is active (k_dim <= 128 && v_dim <= 128 && blockDim.x >= 4*v_dim),
 * the host also appends 8*v_dim floats for sh_pred[4][v_dim] and sh_y[4][v_dim]. */
extern "C" __global__ __launch_bounds__(512) void deltanet_recurrence_norm(const float *qkv_conv,
						    const float *z_all,
						    const float *a_all,
						    const float *b_all,
						    const float *ssm_dt_bias,
						    const float *ssm_a,
						    const float *ssm_norm_w,
						    float       *delta_s,
						    float       *y_out,
						    float       *hist_s,
						    uint32_t     n_tokens,
						    uint32_t     qkv_dim,
						    uint32_t     inner_dim,
						    uint32_t     k_heads,
						    uint32_t     v_heads,
						    uint32_t     k_dim,
						    uint32_t     v_dim,
						    float        rms_eps,
						    uint32_t     gate_sigmoid,
						    uint32_t     record_history,
						    uint32_t     max_hist_slots,
						    uint32_t     hist_slot_offset,
						    uint32_t     v_head_interleaved)
{
	const uint32_t vh = blockIdx.x;
	if (vh >= v_heads)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh    = sh_mem + 2u * k_dim;
	float *sh_pred = y_sh + v_dim;
	float *sh_y    = sh_pred + 4u * v_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];
	const uint32_t qk_total    = k_heads * k_dim;
	const uint32_t kh_rep      = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
	const uint32_t kh          = (k_heads > 0u)
		? ((v_head_interleaved != 0u) ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
		: 0u;
	const float    q_scale     = rsqrtf(static_cast<float>(k_dim));
	const uint64_t head_s_size = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim);
	const uint64_t s_base      = static_cast<uint64_t>(vh) * head_s_size;
	const uint64_t slot_s_size = static_cast<uint64_t>(v_heads) * head_s_size;

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t slot = hist_slot_offset + t;
		const bool rec = (record_history != 0u && slot < max_hist_slots);
		float *hist_s_head = rec ? (hist_s + static_cast<uint64_t>(slot) * slot_s_size + s_base)
					 : nullptr;

		deltanet_recurrence_norm_step<true>(
			qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
			delta_s + s_base, y_out, hist_s_head, q_sh, k_sh, y_sh, sh_red0, sh_red1,
			sh_pred, sh_y, t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
			q_scale, rms_eps, gate_sigmoid, rec);
		__syncthreads();
	}
}

extern "C" __global__ __launch_bounds__(512) void deltanet_recurrence_norm_batched(const float    *qkv_conv,
							    const float    *z_all,
							    const float    *a_all,
							    const float    *b_all,
							    const float    *ssm_dt_bias,
							    const float    *ssm_a,
							    const float    *ssm_norm_w,
							    float          *delta_s,
							    float          *y_out,
							    const uint32_t *slot_ids,
							    uint32_t        n_items,
							    uint32_t        qkv_dim,
							    uint32_t        inner_dim,
							    uint32_t        k_heads,
							    uint32_t        v_heads,
							    uint32_t        k_dim,
							    uint32_t        v_dim,
							    float           rms_eps,
							    uint32_t        gate_sigmoid,
							    uint32_t        v_head_interleaved)
{
	const uint32_t vh = blockIdx.x;
	const uint32_t t  = blockIdx.y;
	if (vh >= v_heads || t >= n_items)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh    = sh_mem + 2u * k_dim;
	float *sh_pred = y_sh + v_dim;
	float *sh_y    = sh_pred + 4u * v_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];
	const uint32_t qk_total    = k_heads * k_dim;
	const uint32_t kh_rep      = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
	const uint32_t kh          = (k_heads > 0u)
		? ((v_head_interleaved != 0u) ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
		: 0u;
	const float    q_scale     = rsqrtf(static_cast<float>(k_dim));
	const uint64_t head_s_size = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim);
	const uint64_t slot_s_size = static_cast<uint64_t>(v_heads) * head_s_size;
	const uint64_t s_base      = static_cast<uint64_t>(slot_ids[t]) * slot_s_size +
				     static_cast<uint64_t>(vh) * head_s_size;

	deltanet_recurrence_norm_step<false>(
		qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
		delta_s + s_base, y_out, nullptr, q_sh, k_sh, y_sh, sh_red0, sh_red1,
		sh_pred, sh_y, t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
		q_scale, rms_eps, gate_sigmoid, false);
}

/* Stage 1B: chunked WY DeltaNet prefill (2-stage on-chip state); self-contained on hip_common.hip. */
#include "hip_deltanet_chunk.hip"

/* -------------------------------------------------------------------------- */
/* 9. Zero-copy wire conversion directly against shared Stage 2a r9700_gpuva  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void pack_fp32_to_fp16(const float *src,
					     uint16_t    *dst,
					     uint64_t     half_offset,
					     uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[half_offset + static_cast<uint64_t>(gid)] = f32_to_f16_bits(src[gid]);
}

extern "C" __global__ __launch_bounds__(256) void unpack_fp16_to_fp32(const uint16_t *src,
					       float          *dst,
					       uint64_t        half_offset,
					       uint32_t        count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] = f16_bits_to_f32(src[half_offset + static_cast<uint64_t>(gid)]);
}

extern "C" __global__ __launch_bounds__(256) void add_fp16_to_fp32(const uint16_t *src,
					    float          *dst,
					    uint64_t        half_offset,
					    uint32_t        count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] += f16_bits_to_f32(src[half_offset + static_cast<uint64_t>(gid)]);
}

/* -------------------------------------------------------------------------- */
/* 10. MoE Kernels (qwen35moe & qwen4exp + heterogeneous expert-split)        */
/* -------------------------------------------------------------------------- */

/*
 * moe_router_topk:
 *   Grid: (n_tokens, 1, 1), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: n_experts * sizeof(float)
 */
extern "C" __global__ __launch_bounds__(128) void moe_router_topk(const float *logits,
					   int32_t     *expert_ids,
					   float       *expert_weights,
					   uint32_t     n_tokens,
					   uint32_t     n_experts,
					   uint32_t     top_k,
					   uint32_t     norm_weights,
					   float        weights_scale)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	extern __shared__ float sh_probs[];
	__shared__ float sh_red[32];
	__shared__ float sh_red2[32];

	const float *row = logits + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_experts);

	/* 1. Parallel max */
	float lmax = -INFINITY;
	for (uint32_t e = tid; e < n_experts; e += tg_size)
		lmax = fmaxf(lmax, row[e]);
	lmax = wave32_max(lmax);
	if (lane == 0u)
		sh_red[warp] = lmax;
	__syncthreads();

	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : -INFINITY;
		v = wave32_max(v);
		if (lane == 0u)
			sh_red[0] = v;
	}
	__syncthreads();
	const float max_v = sh_red[0];

	/* 2. Parallel exp + sum */
	float lsum = 0.0f;
	for (uint32_t e = tid; e < n_experts; e += tg_size) {
		const float ev = expf(row[e] - max_v);
		sh_probs[e] = ev;
		lsum += ev;
	}
	lsum = wave32_sum(lsum);
	if (lane == 0u)
		sh_red2[warp] = lsum;
	__syncthreads();

	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red2[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red2[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
	}
	__syncthreads();
	const float inv_sum = sh_red2[0];

	for (uint32_t e = tid; e < n_experts; e += tg_size)
		sh_probs[e] *= inv_sum;
	__syncthreads();

	/* 3. Deterministic top-K selection (tie-break: smaller expert index) */
	if (warp == 0u) {
		const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k);
		float w_sum = 0.0f;

		for (uint32_t k = 0u; k < top_k; k++) {
			float    best_v = -INFINITY;
			uint32_t best_e = 0xFFFFFFFFu;
			for (uint32_t e = lane; e < n_experts; e += 32u) {
				const float pv = sh_probs[e];
				if (pv > best_v || (pv == best_v && e < best_e)) {
					best_v = pv;
					best_e = e;
				}
			}
			for (uint32_t delta = 16u; delta > 0u; delta >>= 1) {
				const float    ov = __shfl_down(best_v, delta, 32);
				const uint32_t oe = __shfl_down(best_e, delta, 32);
				if (ov > best_v || (ov == best_v && oe < best_e)) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < n_experts) {
					sh_probs[best_e] = -INFINITY;
					expert_ids[out_base + k] = static_cast<int32_t>(best_e);
					expert_weights[out_base + k] = best_v;
					w_sum += best_v;
				} else {
					expert_ids[out_base + k] = 0;
					expert_weights[out_base + k] = 0.0f;
				}
			}
			__threadfence_block();
		}

		if (lane == 0u) {
			const float scale = (norm_weights != 0u && w_sum > 0.0f)
					    ? (weights_scale / w_sum)
					    : weights_scale;
			for (uint32_t k = 0u; k < top_k; k++)
				expert_weights[out_base + k] *= scale;
		}
	}
}

/*
 * shared_expert_gate_weight: sigmoid(dot(x_norm[t], gate_w)) for blockIdx.x = token t.
 */
__device__ __forceinline__ float shared_expert_gate_weight(const float *x_norm,
							   const float *gate_w,
							   uint64_t     base,
							   uint32_t     d_model,
							   uint32_t     has_gate)
{
	if (has_gate == 0u)
		return 1.0f;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	__shared__ float sh_red[32];
	float d_acc = 0.0f;
	for (uint32_t i = tid; i < d_model; i += tg_size)
		d_acc = fmaf(x_norm[base + i], gate_w[i], d_acc);
	d_acc = wave32_sum(d_acc);
	if (lane == 0u)
		sh_red[warp] = d_acc;
	__syncthreads();

	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = sigmoid_f32(v);
	}
	__syncthreads();
	return sh_red[0];
}

/*
 * shared_expert_gate_add:
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add(const float *x_norm,
						  const float *gate_w,
						  const float *shexp_out,
						  float       *moe_out,
						  uint32_t     n_tokens,
						  uint32_t     d_model,
						  uint32_t     has_gate)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;

	if (t >= n_tokens)
		return;

	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const float    g    = shared_expert_gate_weight(x_norm, gate_w, base, d_model, has_gate);

	for (uint32_t i = tid; i < d_model; i += tg_size)
		moe_out[base + i] = fmaf(g, shexp_out[base + i], moe_out[base + i]);
}

/*
 * shared_expert_gate_add_res:
 *   Fused shared_expert_gate_add + add_residual into hidden.
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add_res(const float *x_norm,
							      const float *gate_w,
							      const float *shexp_out,
							      const float *moe_out,
							      float       *hidden,
							      uint32_t     n_tokens,
							      uint32_t     d_model,
							      uint32_t     has_gate)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;

	if (t >= n_tokens)
		return;

	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const float    g    = shared_expert_gate_weight(x_norm, gate_w, base, d_model, has_gate);

	for (uint32_t i = tid; i < d_model; i += tg_size)
		hidden[base + i] += fmaf(g, shexp_out[base + i], moe_out[base + i]);
}

/* -------------------------------------------------------------------------- */
/* 10b. Token-grouped MoE prefill (format-agnostic, zero-sync, atomic-free)   */
/* -------------------------------------------------------------------------- */

/*
 * Prefill groups the (token, top-k slot) routing pairs by local expert so the
 * per-format grouped GEMM kernels (quant_<fmt>.hip) run one 64-row matrix-core
 * tile per (expert, 64 rows) instead of one GEMV per slot. Everything stays in
 * VRAM on one stream: tile_count[0] is produced on device and the grouped GEMM
 * kernels launch with grid.y = moe_max_group_tiles(...) and exit when
 * blockIdx.y >= tile_count[0], so there is no host readback. All atomics are
 * workgroup-scope LDS atomics (ds_add); there are no global or PCIe atomics.
 */

static constexpr uint32_t MOE_GROUP_MAX_LOCAL    = 512u;
static constexpr uint32_t MOE_GROUP_THREADS      = 256u;
static constexpr uint32_t MOE_INVALID_SORTED_IDX = 0xFFFFFFFFu;

/* Workgroup-scope LDS atomic add returning the previous value. */
__device__ __forceinline__ uint32_t lds_atomic_add_u32(uint32_t *lds_addr, uint32_t v)
{
	return __hip_atomic_fetch_add(lds_addr, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}

/*
 * moe_group_tokens: counting-sort the n_tokens * top_k routing pairs by local expert.
 *   Grid: (1, 1, 1), Block: (256, 1, 1); supports n_local = exp_end - exp_start <= 512.
 *   Outputs (all VRAM):
 *     expert_offsets[0 .. n_local]      exclusive prefix sum of per-expert counts
 *     sorted_tok_idx[0 .. total)        source token of each sorted row
 *     tok_slot_to_sorted[0 .. T)        sorted row of each (token, slot) or MOE_INVALID_SORTED_IDX
 *     tile_map[0 .. tile_count[0])      one HipMoeTile per (expert, 64-row chunk), expert order
 *     tile_count[0]                     number of tiles
 *   Rows of one expert are contiguous; their order inside an expert is unspecified (LDS
 *   cursor scatter) and never affects results: every GEMM output row depends only on its own
 *   input row, and moe_ungroup_weighted_reduce accumulates slots in fixed k order.
 */
extern "C" __global__ __launch_bounds__(256) void moe_group_tokens(const int32_t *expert_ids,
								   uint32_t      *expert_offsets,
								   uint32_t      *sorted_tok_idx,
								   uint32_t      *tok_slot_to_sorted,
								   HipMoeTile    *tile_map,
								   uint32_t      *tile_count,
								   uint32_t       n_tokens,
								   uint32_t       top_k,
								   uint32_t       exp_start,
								   uint32_t       exp_end)
{
	__shared__ uint32_t sh_count[MOE_GROUP_MAX_LOCAL];
	__shared__ uint32_t sh_cursor[MOE_GROUP_MAX_LOCAL];
	__shared__ uint32_t sh_toff[MOE_GROUP_MAX_LOCAL];
	__shared__ uint32_t sh_scan_c[MOE_GROUP_THREADS];
	__shared__ uint32_t sh_scan_t[MOE_GROUP_THREADS];

	const uint32_t tid     = threadIdx.x;
	const uint32_t n_local = (exp_end > exp_start) ? (exp_end - exp_start) : 0u;
	const uint32_t n_slots = n_tokens * top_k;

	if (n_local == 0u || n_local > MOE_GROUP_MAX_LOCAL) {
		if (tid == 0u) {
			tile_count[0] = 0u;
			if (n_local == 0u)
				expert_offsets[0] = 0u;
		}
		return;
	}

	/* 1. Per-expert histogram (LDS atomics). */
	for (uint32_t e = tid; e < n_local; e += MOE_GROUP_THREADS)
		sh_count[e] = 0u;
	__syncthreads();

	for (uint32_t s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int32_t eid = expert_ids[s];
		if (eid >= static_cast<int32_t>(exp_start) && eid < static_cast<int32_t>(exp_end))
			(void)lds_atomic_add_u32(&sh_count[static_cast<uint32_t>(eid) - exp_start], 1u);
	}
	__syncthreads();

	/* 2. Exclusive prefix sums of row counts and tile counts (2 experts per thread). */
	const uint32_t e0     = 2u * tid;
	const uint32_t e1     = e0 + 1u;
	const uint32_t c0     = (e0 < n_local) ? sh_count[e0] : 0u;
	const uint32_t c1     = (e1 < n_local) ? sh_count[e1] : 0u;
	const uint32_t t0     = (c0 + WMMA_BM - 1u) / WMMA_BM;
	const uint32_t t1     = (c1 + WMMA_BM - 1u) / WMMA_BM;
	const uint32_t psum_c = c0 + c1;
	const uint32_t psum_t = t0 + t1;
	sh_scan_c[tid]        = psum_c;
	sh_scan_t[tid]        = psum_t;
	for (uint32_t off = 1u; off < MOE_GROUP_THREADS; off <<= 1) {
		__syncthreads();
		const uint32_t vc = (tid >= off) ? sh_scan_c[tid - off] : 0u;
		const uint32_t vt = (tid >= off) ? sh_scan_t[tid - off] : 0u;
		__syncthreads();
		sh_scan_c[tid] += vc;
		sh_scan_t[tid] += vt;
	}
	__syncthreads();

	const uint32_t excl_c = sh_scan_c[tid] - psum_c;
	const uint32_t excl_t = sh_scan_t[tid] - psum_t;
	if (e0 < n_local) {
		expert_offsets[e0] = excl_c;
		sh_cursor[e0]      = excl_c;
		sh_toff[e0]        = excl_t;
	}
	if (e1 < n_local) {
		expert_offsets[e1] = excl_c + c0;
		sh_cursor[e1]      = excl_c + c0;
		sh_toff[e1]        = excl_t + t0;
	}
	if (tid == MOE_GROUP_THREADS - 1u) {
		expert_offsets[n_local] = sh_scan_c[tid];
		tile_count[0]           = sh_scan_t[tid];
	}
	__syncthreads();

	/* 3. Scatter (token, slot) pairs to their expert's rows via LDS cursors. */
	for (uint32_t s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int32_t eid = expert_ids[s];
		if (eid >= static_cast<int32_t>(exp_start) && eid < static_cast<int32_t>(exp_end)) {
			const uint32_t pos = lds_atomic_add_u32(&sh_cursor[static_cast<uint32_t>(eid) - exp_start], 1u);
			sorted_tok_idx[pos]   = s / top_k;
			tok_slot_to_sorted[s] = pos;
		} else {
			tok_slot_to_sorted[s] = MOE_INVALID_SORTED_IDX;
		}
	}
	__syncthreads();

	/* 4. Emit one tile per 64-row chunk of every non-empty expert (cursor == offset + count now). */
	for (uint32_t e = tid; e < n_local; e += MOE_GROUP_THREADS) {
		const uint32_t cnt    = sh_count[e];
		const uint32_t base   = sh_cursor[e] - cnt;
		const uint32_t n_t    = (cnt + WMMA_BM - 1u) / WMMA_BM;
		const uint32_t t_base = sh_toff[e];
		for (uint32_t j = 0u; j < n_t; j++) {
			const uint32_t rem = cnt - j * WMMA_BM;
			HipMoeTile     t;
			t.local_exp       = e;
			t.m_start         = base + j * WMMA_BM;
			t.m_len           = (rem < WMMA_BM) ? rem : WMMA_BM;
			t.pad             = 0u;
			tile_map[t_base + j] = t;
		}
	}
}

/*
 * moe_gather_sorted_x: sorted_x[s, :] = x[sorted_tok_idx[s], :] for s < expert_offsets[n_local].
 *   Grid: (n_tokens * top_k, 1, 1), Block: (256, 1, 1); surplus blocks exit on device.
 */
extern "C" __global__ __launch_bounds__(256) void moe_gather_sorted_x(const float    *x,
								      const uint32_t *sorted_tok_idx,
								      const uint32_t *expert_offsets,
								      float          *sorted_x,
								      uint32_t        n_local,
								      uint32_t        d_model)
{
	const uint32_t s = blockIdx.x;
	if (s >= expert_offsets[n_local])
		return;

	const float *src = x + static_cast<uint64_t>(sorted_tok_idx[s]) * static_cast<uint64_t>(d_model);
	float       *dst = sorted_x + static_cast<uint64_t>(s) * static_cast<uint64_t>(d_model);
	if ((d_model & 3u) == 0u) {
		const uint32_t n4 = d_model >> 2;
		for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x)
			reinterpret_cast<float4 *>(dst)[i] = reinterpret_cast<const float4 *>(src)[i];
	} else {
		for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x)
			dst[i] = src[i];
	}
}

/*
 * moe_ungroup_weighted_reduce: out[t, col] = sum_{k = 0 .. top_k - 1} w[t, k] * sorted_out[row(t, k), col]
 * over slots whose expert is local (tok_slot_to_sorted != MOE_INVALID_SORTED_IDX), in fixed ascending
 * k order. Deterministic, atomic-free; tokens without local slots write zeros.
 *   Grid: (ceil(d_model / 256), n_tokens, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void moe_ungroup_weighted_reduce(const float    *sorted_out,
									      const uint32_t *tok_slot_to_sorted,
									      const float    *expert_weights,
									      float          *out,
									      uint32_t        n_tokens,
									      uint32_t        d_model,
									      uint32_t        top_k)
{
	const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t t   = blockIdx.y;
	if (col >= d_model || t >= n_tokens)
		return;

	float acc = 0.0f;
	for (uint32_t k = 0u; k < top_k; k++) {
		const uint64_t tk = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k) + static_cast<uint64_t>(k);
		const uint32_t s  = tok_slot_to_sorted[tk];
		if (s == MOE_INVALID_SORTED_IDX)
			continue;
		acc = fmaf(sorted_out[static_cast<uint64_t>(s) * static_cast<uint64_t>(d_model) + col],
			   expert_weights[tk], acc);
	}
	out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + col] = acc;
}

/* -------------------------------------------------------------------------- */
/* 11. Qwen4Exp mHC (Low-Rank Hyper-Connections) Kernels                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void mhc_broadcast_embed(const float *emb,
					       float       *res_hc,
					       uint32_t     n_tokens,
					       uint32_t     hc_mult,
					       uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;
	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	res_hc[gid] = emb[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d)];
}

extern "C" __global__ __launch_bounds__(256) void mhc_rmsnorm(const float *res_hc,
				       const float *w_norm,
				       float       *xn,
				       uint32_t     n_tokens,
				       uint32_t     hc_mult,
				       uint32_t     d_model,
				       float        eps,
				       uint32_t     x_elem_offset)
{
	const uint32_t row     = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (row >= n_tokens * hc_mult)
		return;

	const uint32_t c = row % hc_mult;
	const float *xr = res_hc + static_cast<uint64_t>(x_elem_offset) +
			  static_cast<uint64_t>(row) * static_cast<uint64_t>(d_model);
	const float *wr = w_norm + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model);
	float       *yr = xn + static_cast<uint64_t>(row) * static_cast<uint64_t>(d_model);

	float ss = 0.0f;
	for (uint32_t i = tid; i < d_model; i += tg_size) {
		const float v = xr[i];
		ss = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(d_model) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < d_model; i += tg_size)
		yr[i] = xr[i] * inv * wr[i];
}

extern "C" __global__ __launch_bounds__(256) void mhc_split_scale_silu(const float *fused,
						float       *lo,
						float       *inject,
						uint32_t     n_tokens,
						uint32_t     low_rank,
						uint32_t     hc_mult,
						uint32_t     is_fused,
						uint32_t     has_inject)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	const float inv_hc = 1.0f / static_cast<float>(hc_mult);
	if (is_fused != 0u) {
		const uint32_t row_w = low_rank + hc_mult;
		const uint32_t total = n_tokens * row_w;
		if (gid >= total)
			return;
		const uint32_t t = gid / row_w;
		const uint32_t c = gid % row_w;
		const float v = fused[gid] * inv_hc;
		if (c < low_rank)
			lo[static_cast<uint64_t>(t) * low_rank + c] = silu_f32(v);
		else if (has_inject != 0u)
			inject[static_cast<uint64_t>(t) * hc_mult + (c - low_rank)] = v;
	} else {
		const uint32_t n_lo = n_tokens * low_rank;
		const uint32_t n_in = (has_inject != 0u) ? (n_tokens * hc_mult) : 0u;
		if (gid < n_lo)
			lo[gid] = silu_f32(lo[gid] * inv_hc);
		else if (gid < n_lo + n_in)
			inject[gid - n_lo] *= inv_hc;
	}
}

extern "C" __global__ __launch_bounds__(256) void mhc_mix_gated(const float *xn,
					 const float *gate,
					 float       *mixed,
					 uint32_t     n_tokens,
					 uint32_t     hc_mult,
					 uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * d_model;
	if (gid >= total)
		return;

	const uint32_t t = gid / d_model;
	const uint32_t d = gid % d_model;
	const uint64_t t_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) *
				static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d);
	float acc = 0.0f;
	for (uint32_t c = 0u; c < hc_mult; c++) {
		const uint64_t idx = t_base + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model);
		acc = fmaf(xn[idx], sigmoid_f32(gate[idx]), acc);
	}
	mixed[gid] = acc / static_cast<float>(hc_mult);
}

extern "C" __global__ __launch_bounds__(256) void mhc_post_combine(float       *res_hc,
					    const float *block_out,
					    const float *inject,
					    uint32_t     n_tokens,
					    uint32_t     hc_mult,
					    uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;

	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	const float scale = 2.0f * sigmoid_f32(inject[tc]);
	res_hc[gid] = fmaf(scale, block_out[static_cast<uint64_t>(t) * d_model + d], res_hc[gid]);
}

extern "C" __global__ __launch_bounds__(256) void mhc_mean_collapse(const float *res_hc,
					     float       *out,
					     uint32_t     n_tokens,
					     uint32_t     hc_mult,
					     uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * d_model;
	if (gid >= total)
		return;
	const uint32_t t = gid / d_model;
	const uint32_t d = gid % d_model;
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) *
			      static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d);
	float acc = 0.0f;
	for (uint32_t c = 0u; c < hc_mult; c++)
		acc += res_hc[base + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model)];
	out[gid] = acc / static_cast<float>(hc_mult);
}

/* -------------------------------------------------------------------------- */
/* 12. Qwen4Exp QSA (Sparse Indexer Attention) Kernels                        */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void qsa_write_raw_k(const float *k_idx,
					   float       *idx_k_raw,
					   uint32_t     n_tokens,
					   uint32_t     idx_dim,
					   uint32_t     pos)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * idx_dim;
	if (gid >= total)
		return;
	const uint32_t t = gid / idx_dim;
	const uint32_t d = gid % idx_dim;
	idx_k_raw[static_cast<uint64_t>(pos + t) * static_cast<uint64_t>(idx_dim) + d] = k_idx[gid];
}

/*
 * qsa_pool_keys:
 *   Grid: (n_blocks, 1, 1), Block: (128, 1, 1)
 *   Dynamic shared memory: idx_dim * sizeof(float)
 */
extern "C" __global__ __launch_bounds__(256) void qsa_pool_keys(const float *idx_k_raw,
					 const float *k_norm_w,
					 float       *idx_k_pool,
					 uint32_t     b_start,
					 uint32_t     n_blocks,
					 uint32_t     kpool,
					 uint32_t     idx_dim,
					 uint32_t     idx_rdim,
					 uint32_t     has_norm,
					 float        eps,
					 float        rope_theta)
{
	const uint32_t bi      = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (bi >= n_blocks)
		return;

	extern __shared__ float k_sh[];
	__shared__ float sh_red[32];

	const uint32_t b = b_start + bi;
	const uint64_t raw_base = static_cast<uint64_t>(b) * static_cast<uint64_t>(kpool) *
				  static_cast<uint64_t>(idx_dim);
	const float inv_kp = 1.0f / static_cast<float>(kpool);

	float ss = 0.0f;
	for (uint32_t d = tid; d < idx_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint32_t m = 0u; m < kpool; m++)
			acc += idx_k_raw[raw_base + static_cast<uint64_t>(m) * idx_dim + d];
		const float mv = acc * inv_kp;
		k_sh[d] = mv;
		ss = fmaf(mv, mv, ss);
	}

	if (has_norm != 0u) {
		ss = wave32_sum(ss);
		if (lane == 0u)
			sh_red[warp] = ss;
		__syncthreads();
		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = rsqrtf(v / static_cast<float>(idx_dim) + eps);
		}
		__syncthreads();
		const float inv = sh_red[0];
		for (uint32_t d = tid; d < idx_dim; d += tg_size)
			k_sh[d] = k_sh[d] * inv * k_norm_w[d];
	}
	__syncthreads();

	/* NeoX RoPE at position b * kpool */
	const uint32_t half_r = idx_rdim >> 1;
	const float pos_f = static_cast<float>(b * kpool);
	for (uint32_t i = tid; i < half_r; i += tg_size) {
		const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(idx_rdim));
		const float ang  = pos_f * freq;
		const float c    = cosf(ang);
		const float s    = sinf(ang);
		const float x0   = k_sh[i];
		const float x1   = k_sh[i + half_r];
		k_sh[i]          = x0 * c - x1 * s;
		k_sh[i + half_r] = x0 * s + x1 * c;
	}
	__syncthreads();

	float *dst = idx_k_pool + static_cast<uint64_t>(b) * static_cast<uint64_t>(idx_dim);
	for (uint32_t d = tid; d < idx_dim; d += tg_size)
		dst[d] = k_sh[d];
}

/*
 * qsa_select_blocks:
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void qsa_select_blocks(const float *q_idx,
					     const float *idx_k_pool,
					     float       *scores_buf,
					     uint32_t    *sel_blocks,
					     uint32_t    *sel_counts,
					     uint32_t     n_tokens,
					     uint32_t     pos,
					     uint32_t     idx_n_heads,
					     uint32_t     idx_dim,
					     uint32_t     kpool,
					     uint32_t     top_k_tok,
					     uint32_t     n_select_blocks,
					     uint32_t     max_blocks,
					     float        scale)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;

	if (t >= n_tokens)
		return;

	const uint32_t seq_len = pos + t + 1u;
	if (seq_len <= top_k_tok) {
		if (tid == 0u)
			sel_counts[t] = 0xFFFFFFFFu;
		return;
	}

	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t k_sel = (n_select_blocks < n_full_blocks) ? n_select_blocks : n_full_blocks;
	float       *sc_row = scores_buf + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_blocks);
	const float *qt     = q_idx + static_cast<uint64_t>(t) * static_cast<uint64_t>(idx_n_heads) *
			      static_cast<uint64_t>(idx_dim);

	for (uint32_t b = tid; b < n_full_blocks; b += tg_size) {
		const float *kb = idx_k_pool + static_cast<uint64_t>(b) * static_cast<uint64_t>(idx_dim);
		float s_sum = 0.0f;
		for (uint32_t h = 0u; h < idx_n_heads; h++) {
			const float *qh = qt + static_cast<uint64_t>(h) * static_cast<uint64_t>(idx_dim);
			float d_acc = 0.0f;
			for (uint32_t d = 0u; d < idx_dim; d++)
				d_acc = fmaf(qh[d], kb[d], d_acc);
			if (d_acc > 0.0f)
				s_sum += d_acc;
		}
		sc_row[b] = s_sum * scale;
	}
	__syncthreads();

	if (warp == 0u) {
		uint32_t *dst = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_select_blocks);
		for (uint32_t k = 0u; k < k_sel; k++) {
			float    best_v = -INFINITY;
			uint32_t best_b = 0xFFFFFFFFu;
			for (uint32_t b = lane; b < n_full_blocks; b += 32u) {
				const float v = sc_row[b];
				if (v > best_v || (v == best_v && b < best_b)) {
					best_v = v;
					best_b = b;
				}
			}
			for (uint32_t delta = 16u; delta > 0u; delta >>= 1) {
				const float    ov = __shfl_down(best_v, delta, 32);
				const uint32_t ob = __shfl_down(best_b, delta, 32);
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
			__threadfence_block();
		}
		if (lane == 0u)
			sel_counts[t] = k_sel;
	}
}

/*
 * gqa_attention_sparse:
 *   Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: 4 * head_dim * sizeof(float)
 */
extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse(const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const float    *gate,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *out,
						uint32_t        n_tokens,
						uint32_t        n_heads,
						uint32_t        n_kv_heads,
						uint32_t        head_dim,
						uint32_t        slot_id,
						uint32_t        pos,
						uint32_t        max_blocks_per_slot,
						uint32_t        kv_type_k,
						uint32_t        kv_type_v,
						uint32_t        k_row_bytes,
						uint32_t        v_row_bytes,
						uint32_t        has_output_gate,
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						float           scale)
{
	const uint32_t h       = blockIdx.x;
	const uint32_t t       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (h >= n_heads || t >= n_tokens)
		return;

	extern __shared__ float sh_o[];

	const uint32_t hd        = head_dim;
	const uint32_t seq_len   = pos + t + 1u;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);

	float *my_o = sh_o + warp * hd;
	for (uint32_t i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	const uint32_t k_sel         = sel_counts[t];
	const bool     is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t tail_start    = n_full_blocks * kpool;
	const uint32_t tail_len      = seq_len - tail_start;
	const uint32_t sel_toks      = is_dense ? seq_len : (k_sel * kpool);
	const uint32_t total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	const uint32_t *my_blocks    = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_select_blocks);

	float m_sg = -INFINITY;
	float l_sg = 0.0f;

	for (uint32_t u = warp; u < total_attend; u += n_warps) {
		uint32_t s = u;
		if (!is_dense) {
			if (u < sel_toks)
				s = my_blocks[u / kpool] * kpool + (u % kpool);
			else
				s = tail_start + (u - sel_toks);
		}
		const uint32_t phys = slot_bt[s >> KV_BLOCK_SHIFT];
		const uint32_t off_in_blk = s & (KV_BLOCK_SIZE - 1u);
		const uint8_t *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
		const uint8_t *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

		float d_acc = 0.0f;
		for (uint32_t i = lane; i < hd; i += 32u)
			d_acc = fmaf(qh[i], kv_load_elem(kv_type_k, ks, i), d_acc);
		const float sc = warp_sum_32(d_acc) * scale;

		const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
		const float w     = expf(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = fmaf(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
	}

	__shared__ float sh_m[4];
	__shared__ float sh_l[4];
	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[4];
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 13. Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) Kernels                */
/* -------------------------------------------------------------------------- */

/*
 * ple_gate_value:
 *   Grid: (hc_mult * n_groups, n_tokens, 1), Block: (<= 256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void ple_gate_value(const float *ple_key,
					  const float *ple_val,
					  const float *hidden,
					  const float *k_norm_w,
					  const float *h_norm_w,
					  float       *gated_out,
					  uint32_t     n_tokens,
					  uint32_t     hc_mult,
					  uint32_t     d_model,
					  uint32_t     n_groups,
					  uint32_t     key_streams,
					  uint32_t     has_k_norm,
					  uint32_t     has_h_norm,
					  uint32_t     k_norm_per_stream,
					  uint32_t     h_norm_per_stream,
					  float        eps)
{
	const uint32_t cg      = blockIdx.x;
	const uint32_t t       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (cg >= hc_mult * n_groups || t >= n_tokens)
		return;

	const uint32_t c         = cg / n_groups;
	const uint32_t g         = cg % n_groups;
	const uint32_t group_dim = d_model / n_groups;
	const uint32_t key_c     = (key_streams > 1u) ? c : 0u;

	const uint64_t g_off = static_cast<uint64_t>(g) * static_cast<uint64_t>(group_dim);
	const float *kv = ple_key + (static_cast<uint64_t>(t) * key_streams + key_c) * d_model + g_off;
	const float *hv = hidden  + (static_cast<uint64_t>(t) * hc_mult     + c)     * d_model + g_off;
	const float *vv = ple_val +  static_cast<uint64_t>(t) * d_model + g_off;
	float       *dv = gated_out + (static_cast<uint64_t>(t) * hc_mult   + c)     * d_model + g_off;

	__shared__ float sh_k[32];
	__shared__ float sh_h[32];
	__shared__ float sh_dot[32];

	float k_ss = 0.0f;
	float h_ss = 0.0f;
	for (uint32_t i = tid; i < group_dim; i += tg_size) {
		const float kf = kv[i];
		const float hf = hv[i];
		k_ss = fmaf(kf, kf, k_ss);
		h_ss = fmaf(hf, hf, h_ss);
	}
	k_ss = wave32_sum(k_ss);
	h_ss = wave32_sum(h_ss);
	if (lane == 0u) {
		sh_k[warp] = k_ss;
		sh_h[warp] = h_ss;
	}
	__syncthreads();

	if (warp == 0u) {
		float vk = (lane < n_warps) ? sh_k[lane] : 0.0f;
		float vh = (lane < n_warps) ? sh_h[lane] : 0.0f;
		vk = wave32_sum(vk);
		vh = wave32_sum(vh);
		if (lane == 0u) {
			sh_k[0] = rsqrtf(vk / static_cast<float>(group_dim) + eps);
			sh_h[0] = rsqrtf(vh / static_cast<float>(group_dim) + eps);
		}
	}
	__syncthreads();

	const float k_inv = sh_k[0];
	const float h_inv = sh_h[0];
	const uint64_t kn_base = (k_norm_per_stream != 0u ? static_cast<uint64_t>(c) * d_model : 0ull) + g_off;
	const uint64_t hn_base = (h_norm_per_stream != 0u ? static_cast<uint64_t>(c) * d_model : 0ull) + g_off;

	float dot_kh = 0.0f;
	for (uint32_t i = tid; i < group_dim; i += tg_size) {
		float kn = kv[i] * k_inv;
		float hn = hv[i] * h_inv;
		if (has_k_norm != 0u)
			kn *= k_norm_w[kn_base + i];
		if (has_h_norm != 0u)
			hn *= h_norm_w[hn_base + i];
		dot_kh = fmaf(kn, hn, dot_kh);
	}
	dot_kh = wave32_sum(dot_kh);
	if (lane == 0u)
		sh_dot[warp] = dot_kh;
	__syncthreads();

	if (warp == 0u) {
		float vd = (lane < n_warps) ? sh_dot[lane] : 0.0f;
		vd = wave32_sum(vd);
		if (lane == 0u) {
			const float z = vd * rsqrtf(static_cast<float>(group_dim));
			const float sgn = (z > 0.0f) ? 1.0f : ((z < 0.0f) ? -1.0f : 0.0f);
			sh_dot[0] = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(z), 1e-6f)));
		}
	}
	__syncthreads();

	const float gate = sh_dot[0];
	for (uint32_t i = tid; i < group_dim; i += tg_size)
		dv[i] = vv[i] * gate;
}

extern "C" __global__ __launch_bounds__(256) void ple_dilated_conv1d_silu(const float *x_in,
						   const float *conv_w,
						   float       *conv_state,
						   float       *x_out,
						   float       *hist_ple_conv,
						   uint32_t     n_tokens,
						   uint32_t     channels,
						   uint32_t     conv_k,
						   uint32_t     dilation,
						   uint32_t     record_history,
						   uint32_t     max_hist_slots,
						   uint32_t     hist_slot_offset)
{
	const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
	if (ch >= channels)
		return;

	const uint32_t dil         = (dilation > 0u) ? dilation : 1u;
	const uint32_t hist_len    = (conv_k > 1u) ? ((conv_k - 1u) * dil) : 0u;
	const uint64_t slot_stride = static_cast<uint64_t>(channels) * static_cast<uint64_t>(hist_len);
	const float   *wc          = conv_w + static_cast<uint64_t>(ch) * static_cast<uint64_t>(conv_k);
	float         *cs          = conv_state + static_cast<uint64_t>(ch) * static_cast<uint64_t>(hist_len);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint64_t idx   = static_cast<uint64_t>(t) * static_cast<uint64_t>(channels) + ch;
		const float    x_cur = x_in[idx];
		float acc = 0.0f;
		if (hist_len > 0u) {
			for (uint32_t m = 0u; m + 1u < conv_k; m++)
				acc = fmaf(cs[m * dil], wc[m], acc);
			acc = fmaf(x_cur, wc[conv_k - 1u], acc);
			for (uint32_t i = 0u; i + 1u < hist_len; i++)
				cs[i] = cs[i + 1u];
			cs[hist_len - 1u] = x_cur;
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_ple_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(ch) * static_cast<uint64_t>(hist_len);
				for (uint32_t i = 0u; i < hist_len; i++)
					hs[i] = cs[i];
			}
		} else {
			acc = x_cur * wc[0];
		}
		x_out[idx] = silu_f32(acc);
	}
}

extern "C" __global__ __launch_bounds__(256) void ple_add_residual(float       *hidden,
					    const float *gated,
					    const float *conv_out,
					    uint32_t     n_tokens,
					    uint32_t     hc_mult,
					    uint32_t     d_model,
					    uint32_t     conv_streams)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;

	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	const uint64_t c_idx = (conv_streams > 1u)
			       ? static_cast<uint64_t>(gid)
			       : (static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + d);
	hidden[gid] += gated[gid] + conv_out[c_idx];
}

/* -------------------------------------------------------------------------- */
/* Cinder Scope: scope_steer_apply_row                                        */
/*   Applies orthonormal projection removal (k < n_remove) and optional       */
/*   additive shift to every stream s in [0, hc_mult) of token `row_offset`.  */
/*   Grid: (hc_mult, 1, 1), Block: (256, 1, 1)                                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void scope_steer_apply_row(
	float       *hidden,
	const float *remove_basis,
	const float *add_vec,
	uint32_t     d_model,
	uint32_t     hc_mult,
	uint32_t     n_remove,
	uint32_t     has_add,
	uint32_t     row_offset)
{
	const uint32_t s       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (s >= hc_mult || d_model == 0u)
		return;

	float *row = hidden +
		     (static_cast<uint64_t>(row_offset) * static_cast<uint64_t>(hc_mult) +
		      static_cast<uint64_t>(s)) *
			     static_cast<uint64_t>(d_model);

	__shared__ float sh_sum[32];

	for (uint32_t k = 0u; k < n_remove; k++) {
		const float *u = remove_basis + static_cast<uint64_t>(k) * static_cast<uint64_t>(d_model);
		float acc = 0.0f;
		for (uint32_t i = tid; i < d_model; i += tg_size)
			acc = fmaf(row[i], u[i], acc);
		acc = wave32_sum(acc);
		if (lane == 0u)
			sh_sum[warp] = acc;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_sum[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_sum[0] = v;
		}
		__syncthreads();

		const float proj = sh_sum[0];
		for (uint32_t i = tid; i < d_model; i += tg_size)
			row[i] = fmaf(-proj, u[i], row[i]);
		__syncthreads();
	}

	if (has_add != 0u) {
		for (uint32_t i = tid; i < d_model; i += tg_size)
			row[i] += add_vec[i];
	}
}

/* -------------------------------------------------------------------------- */
/* Ring 1: On-Device Token Sampling (gpu_sample_pass1 / gpu_sample_pass2)     */
/* -------------------------------------------------------------------------- */

struct GpuSampleSpecDev {
	float    temperature;
	uint32_t top_k;
	float    top_p;
	float    u;
};
static_assert(sizeof(GpuSampleSpecDev) == 16u, "GpuSampleSpecDev must match 16-byte GpuSampleSpec");

static constexpr uint32_t GPU_SAMPLE_BLOCKS   = 64u;
static constexpr uint32_t GPU_SAMPLE_MAX_TOPK = 64u;
static constexpr uint32_t GPU_SAMPLE_INVALID  = 0xFFFFFFFFu;

__device__ __forceinline__ bool gpu_sample_is_better(float a_val, uint32_t a_id,
						     float b_val, uint32_t b_id)
{
	if (a_id == GPU_SAMPLE_INVALID)
		return false;
	if (b_id == GPU_SAMPLE_INVALID)
		return true;
	if (a_val != b_val)
		return a_val > b_val;
	return a_id < b_id;
}

extern "C" __global__ __launch_bounds__(256) void gpu_sample_pass1(
	const float            *logits,
	const GpuSampleSpecDev *specs,
	float                  *blk_max,
	float                  *blk_sum,
	float                  *blk_vals,
	uint32_t               *blk_ids,
	uint32_t                vocab_size,
	uint32_t                out_tokens)
{
	const uint32_t b   = blockIdx.x;
	const uint32_t r   = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (r >= out_tokens || b >= GPU_SAMPLE_BLOCKS)
		return;

	const uint64_t blk_slot = static_cast<uint64_t>(r) * GPU_SAMPLE_BLOCKS + b;
	const uint64_t out_base = blk_slot * GPU_SAMPLE_MAX_TOPK;

	if (vocab_size == 0u) {
		if (tid == 0u) {
			blk_max[blk_slot]  = -INFINITY;
			blk_sum[blk_slot]  = 0.0f;
			blk_vals[out_base] = -INFINITY;
			blk_ids[out_base]  = GPU_SAMPLE_INVALID;
		}
		return;
	}

	const GpuSampleSpecDev spec        = specs[r];
	const bool             is_greedy   = !(isfinite(spec.temperature) && spec.temperature > 0.0f);
	const float           *row_logits  = logits + static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab_size);
	const uint32_t         stride_grid = GPU_SAMPLE_BLOCKS * 256u;

	__shared__ float    sh_val[256];
	__shared__ uint32_t sh_id[256];
	__shared__ uint32_t sh_picked_id[GPU_SAMPLE_MAX_TOPK];

	if (is_greedy) {
		float    best_v  = -INFINITY;
		uint32_t best_id = GPU_SAMPLE_INVALID;
		for (uint32_t i = b * 256u + tid; i < vocab_size; i += stride_grid) {
			const float v = row_logits[i];
			if (isnan(v))
				continue;
			if (best_id == GPU_SAMPLE_INVALID || v > best_v) {
				best_v  = v;
				best_id = i;
			}
		}
		sh_val[tid] = best_v;
		sh_id[tid]  = best_id;
		__syncthreads();

		for (uint32_t s = 128u; s > 0u; s >>= 1) {
			if (tid < s) {
				if (gpu_sample_is_better(sh_val[tid + s], sh_id[tid + s],
							 sh_val[tid], sh_id[tid])) {
					sh_val[tid] = sh_val[tid + s];
					sh_id[tid]  = sh_id[tid + s];
				}
			}
			__syncthreads();
		}
		if (tid == 0u) {
			blk_vals[out_base] = sh_val[0];
			blk_ids[out_base]  = sh_id[0];
		}
		return;
	}

	uint32_t k_cap = spec.top_k;
	if (k_cap < 1u)
		k_cap = 1u;
	if (k_cap > GPU_SAMPLE_MAX_TOPK)
		k_cap = GPU_SAMPLE_MAX_TOPK;
	if (k_cap > vocab_size)
		k_cap = vocab_size;

	/* 1. Per-block finite max (or +inf if any +inf exists; -inf if none). */
	float t_max       = -INFINITY;
	bool  t_has_fin   = false;
	bool  t_has_pinf  = false;
	for (uint32_t i = b * 256u + tid; i < vocab_size; i += stride_grid) {
		const float v = row_logits[i];
		if (isinf(v) && v > 0.0f) {
			t_has_pinf = true;
		} else if (isfinite(v)) {
			if (!t_has_fin || v > t_max) {
				t_max     = v;
				t_has_fin = true;
			}
		}
	}
	if (t_has_pinf)
		t_max = INFINITY;
	sh_val[tid] = t_max;
	__syncthreads();

	for (uint32_t s = 128u; s > 0u; s >>= 1) {
		if (tid < s)
			sh_val[tid] = fmaxf(sh_val[tid], sh_val[tid + s]);
		__syncthreads();
	}
	const float b_max = sh_val[0];

	/* 2. Per-block exp-sum relative to b_max (or +inf count). */
	float t_sum = 0.0f;
	if (isinf(b_max) && b_max > 0.0f) {
		for (uint32_t i = b * 256u + tid; i < vocab_size; i += stride_grid) {
			const float v = row_logits[i];
			if (isinf(v) && v > 0.0f)
				t_sum += 1.0f;
		}
	} else if (isfinite(b_max)) {
		const float inv_t = 1.0f / spec.temperature;
		for (uint32_t i = b * 256u + tid; i < vocab_size; i += stride_grid) {
			const float v = row_logits[i];
			if (isfinite(v)) {
				const float e = expf((v - b_max) * inv_t);
				if (isfinite(e) && e > 0.0f)
					t_sum += e;
			}
		}
	}
	sh_val[tid] = t_sum;
	__syncthreads();

	for (uint32_t s = 128u; s > 0u; s >>= 1) {
		if (tid < s)
			sh_val[tid] += sh_val[tid + s];
		__syncthreads();
	}
	if (tid == 0u) {
		blk_max[blk_slot] = b_max;
		blk_sum[blk_slot] = sh_val[0];
	}

	/* 3. Iterative masked block-argmax for top k_cap candidates in block b. */
	uint64_t picked_mask = 0ull;
	for (uint32_t m = 0u; m < k_cap; m++) {
		float    cand_v  = -INFINITY;
		uint32_t cand_id = GPU_SAMPLE_INVALID;
		uint32_t step    = 0u;
		for (uint32_t i = b * 256u + tid; i < vocab_size; i += stride_grid, step++) {
			if (step < 64u) {
				if ((picked_mask & (1ull << step)) != 0ull)
					continue;
			} else {
				bool seen = false;
				for (uint32_t p = 0u; p < m; p++) {
					if (sh_picked_id[p] == i) {
						seen = true;
						break;
					}
				}
				if (seen)
					continue;
			}
			const float v = row_logits[i];
			if (isnan(v))
				continue;
			if (cand_id == GPU_SAMPLE_INVALID || v > cand_v) {
				cand_v  = v;
				cand_id = i;
			}
		}
		sh_val[tid] = cand_v;
		sh_id[tid]  = cand_id;
		__syncthreads();

		for (uint32_t s = 128u; s > 0u; s >>= 1) {
			if (tid < s) {
				if (gpu_sample_is_better(sh_val[tid + s], sh_id[tid + s],
							 sh_val[tid], sh_id[tid])) {
					sh_val[tid] = sh_val[tid + s];
					sh_id[tid]  = sh_id[tid + s];
				}
			}
			__syncthreads();
		}

		if (tid == 0u)
			sh_picked_id[m] = sh_id[0];
		__syncthreads();

		const uint32_t win_id = sh_picked_id[m];
		if (win_id == GPU_SAMPLE_INVALID) {
			if (tid == 0u) {
				for (uint32_t mm = m; mm < k_cap; mm++) {
					blk_vals[out_base + mm] = -INFINITY;
					blk_ids[out_base + mm]  = GPU_SAMPLE_INVALID;
				}
			}
			break;
		}
		if (tid == 0u) {
			blk_vals[out_base + m] = sh_val[0];
			blk_ids[out_base + m]  = win_id;
		}
		if ((win_id & (stride_grid - 1u)) == (b * 256u + tid)) {
			const uint32_t win_step = win_id >> 14;
			if (win_step < 64u)
				picked_mask |= (1ull << win_step);
		}
		__syncthreads();
	}
}

extern "C" __global__ __launch_bounds__(64) void gpu_sample_pass2(
	const GpuSampleSpecDev *specs,
	const float            *blk_max,
	const float            *blk_sum,
	const float            *blk_vals,
	const uint32_t         *blk_ids,
	int32_t                *out_tokens,
	uint32_t                vocab_size,
	uint32_t                n_out_tokens)
{
	const uint32_t r = blockIdx.y;
	const uint32_t b = threadIdx.x;
	if (r >= n_out_tokens || b >= GPU_SAMPLE_BLOCKS)
		return;

	if (vocab_size == 0u) {
		if (b == 0u)
			out_tokens[r] = 0;
		return;
	}

	const GpuSampleSpecDev spec     = specs[r];
	const bool             is_greedy = !(isfinite(spec.temperature) && spec.temperature > 0.0f);
	const uint64_t         blk_slot = static_cast<uint64_t>(r) * GPU_SAMPLE_BLOCKS + b;
	const uint64_t         in_base  = blk_slot * GPU_SAMPLE_MAX_TOPK;

	__shared__ float    sh_max[GPU_SAMPLE_BLOCKS];
	__shared__ float    sh_sum[GPU_SAMPLE_BLOCKS];
	__shared__ float    sh_mval[GPU_SAMPLE_BLOCKS];
	__shared__ uint32_t sh_mid[GPU_SAMPLE_BLOCKS];
	__shared__ uint32_t sh_msrc[GPU_SAMPLE_BLOCKS];
	__shared__ float    top_w[GPU_SAMPLE_MAX_TOPK];
	__shared__ uint32_t top_id[GPU_SAMPLE_MAX_TOPK];
	__shared__ uint32_t sh_keep_count;

	float g_max = -INFINITY;
	float g_sum = 0.0f;
	bool  fallback_greedy = is_greedy;

	if (!is_greedy) {
		const float my_max = blk_max[blk_slot];
		const float my_sum = blk_sum[blk_slot];
		sh_max[b] = my_max;
		__syncthreads();

		for (uint32_t s = 32u; s > 0u; s >>= 1) {
			if (b < s)
				sh_max[b] = fmaxf(sh_max[b], sh_max[b + s]);
			__syncthreads();
		}
		g_max = sh_max[0];

		float contrib = 0.0f;
		if (isinf(g_max) && g_max > 0.0f) {
			if (isinf(my_max) && my_max > 0.0f)
				contrib = my_sum;
		} else if (isfinite(g_max) && isfinite(my_max) && my_sum > 0.0f) {
			contrib = my_sum * expf((my_max - g_max) / spec.temperature);
		}
		sh_sum[b] = contrib;
		__syncthreads();

		for (uint32_t s = 32u; s > 0u; s >>= 1) {
			if (b < s)
				sh_sum[b] += sh_sum[b + s];
			__syncthreads();
		}
		g_sum = sh_sum[0];
		if (!(g_sum > 0.0f) || !isfinite(g_sum))
			fallback_greedy = true;
	}

	if (fallback_greedy) {
		sh_mval[b] = blk_vals[in_base];
		sh_mid[b]  = blk_ids[in_base];
		__syncthreads();

		for (uint32_t s = 32u; s > 0u; s >>= 1) {
			if (b < s) {
				if (gpu_sample_is_better(sh_mval[b + s], sh_mid[b + s],
							 sh_mval[b], sh_mid[b])) {
					sh_mval[b] = sh_mval[b + s];
					sh_mid[b]  = sh_mid[b + s];
				}
			}
			__syncthreads();
		}
		if (b == 0u)
			out_tokens[r] = (sh_mid[0] == GPU_SAMPLE_INVALID) ? 0 : static_cast<int32_t>(sh_mid[0]);
		return;
	}

	uint32_t k_cap = spec.top_k;
	if (k_cap < 1u)
		k_cap = 1u;
	if (k_cap > GPU_SAMPLE_MAX_TOPK)
		k_cap = GPU_SAMPLE_MAX_TOPK;
	if (k_cap > vocab_size)
		k_cap = vocab_size;

	const float inv_g_sum    = 1.0f / g_sum;
	const float inv_t        = 1.0f / spec.temperature;
	const bool  pos_inf_mode = isinf(g_max) && g_max > 0.0f;

	uint32_t ptr     = 0u;
	float    cur_val = blk_vals[in_base];
	uint32_t cur_id  = blk_ids[in_base];
	if (b == 0u)
		sh_keep_count = 0u;
	__syncthreads();

	/* Exact 64-way k-merge across per-block sorted candidate lists. */
	for (uint32_t m = 0u; m < k_cap; m++) {
		sh_mval[b] = cur_val;
		sh_mid[b]  = cur_id;
		sh_msrc[b] = b;
		__syncthreads();

		for (uint32_t s = 32u; s > 0u; s >>= 1) {
			if (b < s) {
				if (gpu_sample_is_better(sh_mval[b + s], sh_mid[b + s],
							 sh_mval[b], sh_mid[b])) {
					sh_mval[b] = sh_mval[b + s];
					sh_mid[b]  = sh_mid[b + s];
					sh_msrc[b] = sh_msrc[b + s];
				}
			}
			__syncthreads();
		}

		const uint32_t win_id  = sh_mid[0];
		const uint32_t win_src = sh_msrc[0];
		if (win_id == GPU_SAMPLE_INVALID)
			break;

		if (b == 0u) {
			const float win_val = sh_mval[0];
			float w = 0.0f;
			if (pos_inf_mode) {
				w = (isinf(win_val) && win_val > 0.0f) ? 1.0f : 0.0f;
			} else if (isfinite(win_val)) {
				const float e = expf((win_val - g_max) * inv_t);
				if (isfinite(e) && e > 0.0f)
					w = e;
			}
			top_w[m]      = w * inv_g_sum;
			top_id[m]     = win_id;
			sh_keep_count = m + 1u;
		}
		if (b == win_src) {
			ptr++;
			if (ptr < k_cap) {
				cur_val = blk_vals[in_base + ptr];
				cur_id  = blk_ids[in_base + ptr];
			} else {
				cur_val = -INFINITY;
				cur_id  = GPU_SAMPLE_INVALID;
			}
		}
		__syncthreads();
	}

	if (b != 0u)
		return;

	uint32_t keep = sh_keep_count;
	if (keep == 0u) {
		out_tokens[r] = 0;
		return;
	}

	/* top_p nucleus cutoff against pre-top-k softmax mass. */
	if (isfinite(spec.top_p) && spec.top_p > 0.0f && spec.top_p < 1.0f && keep > 1u) {
		float    cum      = 0.0f;
		uint32_t new_keep = 0u;
		for (uint32_t i = 0u; i < keep; i++) {
			cum += top_w[i];
			new_keep = i + 1u;
			if (cum >= spec.top_p)
				break;
		}
		keep = (new_keep > 1u) ? new_keep : 1u;
	}

	float norm_sum = 0.0f;
	for (uint32_t i = 0u; i < keep; i++)
		norm_sum += top_w[i];
	if (!(norm_sum > 0.0f) || !isfinite(norm_sum)) {
		out_tokens[r] = static_cast<int32_t>(top_id[0]);
		return;
	}

	/* Ascending-ID insertion sort over surviving candidates. */
	for (uint32_t i = 1u; i < keep; i++) {
		const float    w_key  = top_w[i];
		const uint32_t id_key = top_id[i];
		uint32_t       j      = i;
		while (j > 0u && top_id[j - 1u] > id_key) {
			top_w[j]  = top_w[j - 1u];
			top_id[j] = top_id[j - 1u];
			j--;
		}
		top_w[j]  = w_key;
		top_id[j] = id_key;
	}

	/* spec.u CDF draw. */
	const float inv_norm     = 1.0f / norm_sum;
	float       cum          = 0.0f;
	int32_t     last_nonzero = static_cast<int32_t>(top_id[0]);
	int32_t     chosen       = last_nonzero;
	bool        picked       = false;
	for (uint32_t i = 0u; i < keep; i++) {
		const float p = top_w[i] * inv_norm;
		if (p > 0.0f) {
			last_nonzero = static_cast<int32_t>(top_id[i]);
			cum += p;
			if (spec.u < cum) {
				chosen = last_nonzero;
				picked = true;
				break;
			}
		}
	}
	out_tokens[r] = picked ? chosen : last_nonzero;
}
