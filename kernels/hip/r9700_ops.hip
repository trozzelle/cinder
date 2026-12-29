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
 *       * quant_fitq.hip: native zero-copy 2-4 plane FITQ v1.0 (packed/plain8/int8row/packedrow)
 *       * quant_awq_gptq.hip: native zero-copy 2-4 plane AutoAWQ & AutoGPTQ/GPTQModel
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *   - HIP Graph decode replay: rope_apply_ind, kv_cache_write_paged_ind, gqa_attention_paged_ind and
 *       gqa_attention_paged_splitk_ind (plus the ink2_*_ind kernels of inkling2_ops.hip) read the
 *       decoded token's position / KV rows / slot from a device-resident uint32_t d_step_args[5]
 *       (DecodeStepArgs, engine/hip_graph_cache.h) instead of launch scalars, so one captured launch
 *       sequence stays valid at every position.
 *
 * Compiled offline to HSACO:
 *   macrdna hipcc --genco --offload-arch=gfx1201 -O3 -Iengine/kernels \
 *       engine/kernels/r9700_ops.hip -o build/engine/r9700_ops.hsaco
 *
 * Hardware invariants:
 *   - Wave32 reductions exclusively via __shfl_down / __shfl (width 32); Hadamard butterflies via
 *     wave32_shfl_xor / wave32_fwht_128 (hip_common.hip).
 *   - Zero system-scope PCIe atomics on host-mapped TB5 memory.
 *   - All kernels are extern "C" with plain scalar/pointer arguments for
 *     portable hipModuleGetFunction / hipModuleLaunchKernel ABI.
 */

#include "hip/core/hip_common.hip"
#include "hip/quant/quant_ggml.hip"
#include "hip/quant/quant_mlx.hip"
#include "hip/quant/quant_fp8.hip"
#include "hip/quant/quant_fp4.hip"
#include "hip/quant/quant_exl3.hip"
#include "hip/quant/quant_fitq.hip"
#include "hip/quant/quant_awq_gptq.hip"
#include "hip/modalities/inkling2_ops.hip"
#include "hip/models/encoder_ops.hip"
#include "hip/modalities/vision_ops.hip"
#include "hip/modalities/whisper_ops.hip"
#include "hip/modalities/tts_ops.hip"
#include "hip/modalities/tts_extra_ops.hip"
#include "hip/modalities/audio_vlm_ops.hip"
#include "hip/modalities/parakeet_ops.hip"
#include "hip/models/lora_ops.hip"
#include "hip/models/eagle3_ops.hip"
#include "hip/models/mamba2_ops.hip"
#include "hip/models/gemma3n_ops.hip"


/* Fifth DecodeStepArgs word (inkling2_ops.hip documents words 0..3): the RoPE position of the decoded token,
 * max(0, pos + mrope_delta). It differs from DECODE_STEP_ARG_POS (the KV row) only for VLM slots whose decode
 * RoPE is offset by a 3D MRoPE delta; KV writes and attention keep reading DECODE_STEP_ARG_POS / _N_KV. */
static constexpr uint32_t DECODE_STEP_ARG_ROPE_POS = 4u;

/* The paged KV layout (KV_TYPE_*, KV_BLOCK_SIZE / KV_BLOCK_SHIFT, kv_pool_row_offset) and the F16 / Q8_0 / Q4_0 row
 * codecs (kv_pack_group32, kv_load_elem) live in hip_common.hip, shared with inkling2_ops.hip. */

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1), Block: (128 or 256, 1, 1) (4 or 8 wave32 warps)   */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void rmsnorm_scaled_impl(const float *x,
						    const float *w,
						    float       *out,
						    uint32_t     n_rows,
						    uint32_t     dim,
						    float        eps,
						    uint32_t     x_elem_offset,
						    float        scale)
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

	const float inv = sh_sum[0] * scale;
	if (w != nullptr) {
		for (uint32_t i = tid; i < dim; i += tg_size)
			yr[i] = xr[i] * inv * w[i];
	} else {
		for (uint32_t i = tid; i < dim; i += tg_size)
			yr[i] = xr[i] * inv;
	}
}

extern "C" __global__ __launch_bounds__(256) void rmsnorm(const float *x,
				   const float *w,
				   float       *out,
				   uint32_t     n_rows,
				   uint32_t     dim,
				   float        eps,
				   uint32_t     x_elem_offset)
{
	rmsnorm_scaled_impl(x, w, out, n_rows, dim, eps, x_elem_offset, 1.0f);
}

/* Unit RMSNorm * scalar scale * optional vector weight w (Gemma4TextRouter: scale = 1 / sqrt(d_model)). */
extern "C" __global__ __launch_bounds__(256) void rmsnorm_unit_scale(const float *x,
					      const float *w,
					      float       *out,
					      uint32_t     n_rows,
					      uint32_t     dim,
					      float        eps,
					      float        scale)
{
	rmsnorm_scaled_impl(x, w, out, n_rows, dim, eps, 0u, scale);
}

extern "C" __global__ __launch_bounds__(256) void add_residual_rmsnorm(float       *h,
								       const float *delta,
								       const float *w,
								       float       *out,
								       uint32_t     n_rows,
								       uint32_t     dim,
								       float        eps)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_rows)
		return;

	const uint64_t row_off = static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);
	float         *hr      = h + row_off;
	const float   *dr      = delta + row_off;
	float         *yr      = out + row_off;

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += tg_size) {
		const float v = hr[i] + dr[i];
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
		yr[i] = hr[i] * inv * w[i];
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

/* split_qkv_rows: split fused [n_tokens, q_dim + 2 * kv_dim] rows into separate q, k, v buffers. */
extern "C" __global__ __launch_bounds__(256) void split_qkv_rows(const float *qkv,
								  float       *q,
								  float       *k,
								  float       *v,
								  uint32_t     n_tokens,
								  uint32_t     q_dim,
								  uint32_t     kv_dim)
{
	const uint64_t gid     = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t qkv_dim = static_cast<uint64_t>(q_dim) + 2ull * static_cast<uint64_t>(kv_dim);
	const uint64_t total   = static_cast<uint64_t>(n_tokens) * qkv_dim;
	if (gid >= total)
		return;
	const uint64_t t   = gid / qkv_dim;
	const uint64_t col = gid - t * qkv_dim;
	const float    val = qkv[gid];
	if (col < q_dim) {
		q[t * static_cast<uint64_t>(q_dim) + col] = val;
	} else if (col < static_cast<uint64_t>(q_dim) + static_cast<uint64_t>(kv_dim)) {
		k[t * static_cast<uint64_t>(kv_dim) + (col - q_dim)] = val;
	} else {
		v[t * static_cast<uint64_t>(kv_dim) + (col - q_dim - kv_dim)] = val;
	}
}

/* split_pair_rows: split fused [n_tokens, a_dim + b_dim] rows into separate a and b buffers. */
extern "C" __global__ __launch_bounds__(256) void split_pair_rows(const float *ab,
								   float       *a,
								   float       *b,
								   uint32_t     n_tokens,
								   uint32_t     a_dim,
								   uint32_t     b_dim)
{
	const uint64_t gid     = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t row_dim = static_cast<uint64_t>(a_dim) + static_cast<uint64_t>(b_dim);
	const uint64_t total   = static_cast<uint64_t>(n_tokens) * row_dim;
	if (gid >= total)
		return;
	const uint64_t t   = gid / row_dim;
	const uint64_t col = gid - t * row_dim;
	const float    val = ab[gid];
	if (col < a_dim) {
		a[t * static_cast<uint64_t>(a_dim) + col] = val;
	} else {
		b[t * static_cast<uint64_t>(b_dim) + (col - a_dim)] = val;
	}
}

__device__ __forceinline__ void rope_apply_pair(float   *vec,
						uint32_t t,
						uint32_t h,
						uint32_t i,
						uint32_t pos,
						uint32_t n_heads,
						uint32_t head_dim,
						uint32_t rotary_dim,
						const float *inv_freq,
						float    mscale,
						uint32_t rope_neox)
{
	const uint32_t half_r = rotary_dim >> 1;
	const float ang = static_cast<float>(pos) * inv_freq[i];
	const float c   = cosf(ang) * mscale;
	const float s   = sinf(ang) * mscale;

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
						const float *inv_freq,
						float    mscale,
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

	rope_apply_pair(vec, t, h, i, pos + t, n_heads, head_dim, rotary_dim, inv_freq, mscale, rope_neox);
}

extern "C" __global__ __launch_bounds__(256) void rope_apply(float   *vec,
				      uint32_t n_tokens,
				      uint32_t n_heads,
				      uint32_t head_dim,
				      uint32_t rotary_dim,
				      uint32_t pos,
				      const float *inv_freq,
						float    mscale,
				      uint32_t rope_neox)
{
	rope_apply_impl(vec, n_tokens, n_heads, head_dim, rotary_dim, pos, inv_freq, mscale, rope_neox);
}

/* rope_apply_ind: rope_apply for a HIP Graph decode replay. The RoPE position is read from
 * d_step_args[DECODE_STEP_ARG_ROPE_POS] (device-resident DecodeStepArgs) instead of a launch scalar;
 * KV writes of the same step keep reading d_step_args[DECODE_STEP_ARG_POS]. */
extern "C" __global__ __launch_bounds__(256) void rope_apply_ind(float          *vec,
					  const uint32_t *d_step_args,
					  uint32_t        n_tokens,
					  uint32_t        n_heads,
					  uint32_t        head_dim,
					  uint32_t        rotary_dim,
					  const float    *inv_freq,
					  float           mscale,
					  uint32_t        rope_neox)
{
	rope_apply_impl(vec, n_tokens, n_heads, head_dim, rotary_dim, d_step_args[DECODE_STEP_ARG_ROPE_POS],
			inv_freq, mscale, rope_neox);
}

/* rope_apply_mrope: 3D MRoPE prefill rotation. pos3 is [n_tokens, 3] = (t, h, w) per token; rotary pair i uses
 * coordinate axis_lut[i] (vision_build_mrope_axis_lut). Negative coordinates clamp to 0. */
extern "C" __global__ __launch_bounds__(256) void rope_apply_mrope(float         *vec,
								   const int32_t *pos3,
								   const uint8_t *axis_lut,
								   uint32_t       n_tokens,
								   uint32_t       n_heads,
								   uint32_t       head_dim,
								   uint32_t       rotary_dim,
								   const float   *inv_freq,
								   float          mscale,
								   uint32_t       rope_neox)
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

	const int32_t p = pos3[static_cast<uint64_t>(t) * 3u + axis_lut[i]];
	rope_apply_pair(vec, t, h, i, static_cast<uint32_t>(p > 0 ? p : 0), n_heads, head_dim, rotary_dim,
			inv_freq, mscale, rope_neox);
}

/* inject_hidden_rows: hidden[rows[r]][c * d + i] = emb[r * d + i] for every residual stream c < hc (the visual
 * embedding is broadcast across hc_mult streams). Row indices must be unique. Thread per (r, c, i). */
extern "C" __global__ __launch_bounds__(256) void inject_hidden_rows(float          *hidden,
								     const uint32_t *rows,
								     const float    *emb,
								     uint32_t        n_rows,
								     uint32_t        d,
								     uint32_t        hc)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * hc * d;
	if (gid >= total)
		return;
	const uint32_t i = static_cast<uint32_t>(gid % d);
	const uint64_t q = gid / d;
	const uint32_t c = static_cast<uint32_t>(q % hc);
	const uint32_t r = static_cast<uint32_t>(q / hc);
	hidden[(static_cast<uint64_t>(rows[r]) * hc + c) * d + i] = emb[static_cast<uint64_t>(r) * d + i];
}

/* add_hidden_rows: as inject_hidden_rows but accumulating (Qwen3-VL DeepStack residual). */
extern "C" __global__ __launch_bounds__(256) void add_hidden_rows(float          *hidden,
								  const uint32_t *rows,
								  const float    *emb,
								  uint32_t        n_rows,
								  uint32_t        d,
								  uint32_t        hc)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * hc * d;
	if (gid >= total)
		return;
	const uint32_t i = static_cast<uint32_t>(gid % d);
	const uint64_t q = gid / d;
	const uint32_t c = static_cast<uint32_t>(q % hc);
	const uint32_t r = static_cast<uint32_t>(q / hc);
	hidden[(static_cast<uint64_t>(rows[r]) * hc + c) * d + i] += emb[static_cast<uint64_t>(r) * d + i];
}

extern "C" __global__ __launch_bounds__(256) void rope_apply_batched(float          *vec,
					      const uint32_t *positions,
					      uint32_t        n_items,
					      uint32_t        n_heads,
					      uint32_t        head_dim,
					      uint32_t        rotary_dim,
					      const float    *inv_freq,
					  float           mscale,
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

	rope_apply_pair(vec, t, h, i, positions[t], n_heads, head_dim, rotary_dim, inv_freq, mscale, rope_neox);
}

/* Position-dependent Q temperature scaling (Llama 4 NoPE layers & Mistral 3):
 *   tau(pos) = 1.0 + attn_temp_scale * log1p(floor((pos + attn_temp_pos_offset) / attn_temp_floor_scale)) */
__device__ __forceinline__ float attn_temp_multiplier_dev(uint32_t pos,
							  float    attn_temp_scale,
							  float    attn_temp_floor_scale,
							  float    attn_temp_pos_offset)
{
	if (attn_temp_scale <= 0.0f || attn_temp_floor_scale <= 0.0f)
		return 1.0f;
	const float bucket =
		floorf((static_cast<float>(pos) + attn_temp_pos_offset) / attn_temp_floor_scale);
	return 1.0f + attn_temp_scale * log1pf(bucket);
}

extern "C" __global__ __launch_bounds__(256) void q_temp_scale(float          *q,
								const uint32_t *positions,
								uint32_t        n_tokens,
								uint32_t        n_heads,
								uint32_t        head_dim,
								uint32_t        pos_base,
								uint32_t        is_batched,
								float           attn_temp_scale,
								float           attn_temp_floor_scale,
								float           attn_temp_pos_offset)
{
	const uint64_t gid       = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t row_elems = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
	const uint64_t total     = static_cast<uint64_t>(n_tokens) * row_elems;
	if (gid >= total)
		return;
	const uint32_t t = static_cast<uint32_t>(gid / row_elems);
	const uint32_t p = (is_batched != 0u) ? positions[t] : (pos_base + t);
	q[gid] *= attn_temp_multiplier_dev(p, attn_temp_scale, attn_temp_floor_scale,
					   attn_temp_pos_offset);
}

extern "C" __global__ __launch_bounds__(256) void q_temp_scale_ind(float          *q,
								    const uint32_t *d_step_args,
								    uint32_t        n_tokens,
								    uint32_t        n_heads,
								    uint32_t        head_dim,
								    float           attn_temp_scale,
								    float           attn_temp_floor_scale,
								    float           attn_temp_pos_offset)
{
	const uint64_t gid       = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t row_elems = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
	const uint64_t total     = static_cast<uint64_t>(n_tokens) * row_elems;
	if (gid >= total)
		return;
	const uint32_t t = static_cast<uint32_t>(gid / row_elems);
	const uint32_t p = d_step_args[DECODE_STEP_ARG_POS] + t;
	q[gid] *= attn_temp_multiplier_dev(p, attn_temp_scale, attn_temp_floor_scale,
					   attn_temp_pos_offset);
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
__device__ __forceinline__ void kv_store_scalar_elem(uint32_t kv_type,
						      uint8_t *row,
						      uint32_t d,
						      float    v)
{
	if (kv_type == KV_TYPE_F16) {
		write_u16_le(row + static_cast<uint64_t>(d) * 2ull, f32_to_f16_bits(v));
		return;
	}
	if (kv_type == KV_TYPE_BF16) {
		write_u16_le(row + static_cast<uint64_t>(d) * 2ull, f32_to_bf16_bits(v));
		return;
	}
	if (kv_type == KV_TYPE_F8_E4M3)
		row[d] = kv_f32_to_fp8_e4m3fn(v);
}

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
	uint32_t        use_group32,
	uint32_t        ring_blocks)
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
		const uint32_t blk  = pos >> KV_BLOCK_SHIFT;
		const uint32_t phys = (ring_blocks > 0u)
					      ? (sid * ring_blocks + (blk % ring_blocks))
					      : block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) + blk];
		const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

		const uint64_t src_off = (static_cast<uint64_t>(tok) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh)) * static_cast<uint64_t>(head_dim) +
					 static_cast<uint64_t>(grp) * 32ull;
		const uint64_t k_grp_bytes = static_cast<uint64_t>(kv_group_bytes(kv_type_k));
		const uint64_t v_grp_bytes = static_cast<uint64_t>(kv_group_bytes(kv_type_v));
		const uint64_t k_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes) +
				       static_cast<uint64_t>(grp) * k_grp_bytes;
		const uint64_t v_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes) +
				       static_cast<uint64_t>(grp) * v_grp_bytes;

		kv_pack_group32(kv_type_k, k_in + src_off, k_pool + k_dst);
		kv_pack_group32(kv_type_v, v_in + src_off, v_pool + v_dst);
		return;
	}

	/* Element-per-thread path for non-group32 formats (F16, BF16, F8_E4M3) */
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
	const uint32_t blk  = pos >> KV_BLOCK_SHIFT;
	const uint32_t phys = (ring_blocks > 0u)
				      ? (sid * ring_blocks + (blk % ring_blocks))
				      : block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) + blk];
	const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

	uint8_t *k_row = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
	uint8_t *v_row = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);
	kv_store_scalar_elem(kv_type_k, k_row, d, k_in[gid]);
	kv_store_scalar_elem(kv_type_v, v_row, d, v_in[gid]);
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
	uint32_t        use_group32,
	uint32_t        ring_blocks)
{
	kv_cache_write_paged_impl(k_in, v_in, k_pool, v_pool, block_tables, slot_ids, positions, n_tokens,
				  n_kv_heads, head_dim, slot_id, pos_base, max_blocks_per_slot, kv_type_k,
				  kv_type_v, k_row_bytes, v_row_bytes, is_batched, use_group32, ring_blocks);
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
	uint32_t        use_group32,
	uint32_t        ring_blocks)
{
	kv_cache_write_paged_impl(k_in, v_in, k_pool, v_pool, block_tables, nullptr, nullptr, n_tokens,
				  n_kv_heads, head_dim, d_step_args[DECODE_STEP_ARG_SLOT],
				  d_step_args[DECODE_STEP_ARG_POS], max_blocks_per_slot, kv_type_k, kv_type_v,
				  k_row_bytes, v_row_bytes, 0u, use_group32, ring_blocks);
}

/* Vectorized paged KV row loaders for standard head dimensions (hd = 32 * E, E in {2, 4, 8}).
 * F16 maps lane l -> contiguous elements [l*E .. l*E + E - 1] via aligned 32/64/128-bit loads.
 * Q8_0 and Q4_0 map lane l -> strided elements j*32 + l with uniform 2-byte scale broadcast
 * and coalesced 32-lane byte loads across each 32-element group. */
static constexpr uint32_t KV_TYPE_MIXED = 0xFFu;

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_f16(const uint8_t *row, float dst[E], uint32_t lane);

template <>
__device__ __forceinline__ void kv_load_vec_f16<2u>(const uint8_t *row, float dst[2], uint32_t lane)
{
	const uint32_t w = reinterpret_cast<const uint32_t *>(row)[lane];
	dst[0] = f16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
	dst[1] = f16_bits_to_f32(static_cast<uint16_t>(w >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_f16<4u>(const uint8_t *row, float dst[4], uint32_t lane)
{
	const uint2 w = reinterpret_cast<const uint2 *>(row)[lane];
	dst[0] = f16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = f16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = f16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = f16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_f16<8u>(const uint8_t *row, float dst[8], uint32_t lane)
{
	const uint4 w = reinterpret_cast<const uint4 *>(row)[lane];
	dst[0] = f16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = f16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = f16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = f16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
	dst[4] = f16_bits_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
	dst[5] = f16_bits_to_f32(static_cast<uint16_t>(w.z >> 16));
	dst[6] = f16_bits_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
	dst[7] = f16_bits_to_f32(static_cast<uint16_t>(w.w >> 16));
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_q8(const uint8_t *row, float dst[E], uint32_t lane)
{
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk = row + static_cast<uint64_t>(g) * 34ull;
		const float    sc  = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const int32_t  q   = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
		dst[g]             = sc * static_cast<float>(q);
	}
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_q4(const uint8_t *row, float dst[E], uint32_t lane)
{
	const uint32_t byte_idx = 2u + (lane & 15u);
	const bool     hi       = (lane >= 16u);
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk = row + static_cast<uint64_t>(g) * 18ull;
		const float    sc  = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const uint8_t  b   = blk[byte_idx];
		const uint32_t nib = hi ? (b >> 4) : (b & 0x0Fu);
		dst[g]             = sc * static_cast<float>(static_cast<int32_t>(nib) - 8);
	}
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_bf16(const uint8_t *row, float dst[E], uint32_t lane);

template <>
__device__ __forceinline__ void kv_load_vec_bf16<2u>(const uint8_t *row, float dst[2], uint32_t lane)
{
	const uint32_t w = reinterpret_cast<const uint32_t *>(row)[lane];
	dst[0] = bf16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
	dst[1] = bf16_bits_to_f32(static_cast<uint16_t>(w >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_bf16<4u>(const uint8_t *row, float dst[4], uint32_t lane)
{
	const uint2 w = reinterpret_cast<const uint2 *>(row)[lane];
	dst[0] = bf16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = bf16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = bf16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = bf16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_bf16<8u>(const uint8_t *row, float dst[8], uint32_t lane)
{
	const uint4 w = reinterpret_cast<const uint4 *>(row)[lane];
	dst[0] = bf16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = bf16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = bf16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = bf16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
	dst[4] = bf16_bits_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
	dst[5] = bf16_bits_to_f32(static_cast<uint16_t>(w.z >> 16));
	dst[6] = bf16_bits_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
	dst[7] = bf16_bits_to_f32(static_cast<uint16_t>(w.w >> 16));
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_f8(const uint8_t *row, float dst[E], uint32_t lane);

template <>
__device__ __forceinline__ void kv_load_vec_f8<2u>(const uint8_t *row, float dst[2], uint32_t lane)
{
	const uint16_t w = reinterpret_cast<const uint16_t *>(row)[lane];
	dst[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w & 0xFFu));
	dst[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w >> 8));
}

template <>
__device__ __forceinline__ void kv_load_vec_f8<4u>(const uint8_t *row, float dst[4], uint32_t lane)
{
	const uint32_t w = reinterpret_cast<const uint32_t *>(row)[lane];
	dst[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w & 0xFFu));
	dst[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu));
	dst[2] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu));
	dst[3] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w >> 24));
}

template <>
__device__ __forceinline__ void kv_load_vec_f8<8u>(const uint8_t *row, float dst[8], uint32_t lane)
{
	const uint2 w = reinterpret_cast<const uint2 *>(row)[lane];
	dst[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.x & 0xFFu));
	dst[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.x >> 8) & 0xFFu));
	dst[2] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.x >> 16) & 0xFFu));
	dst[3] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.x >> 24));
	dst[4] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.y & 0xFFu));
	dst[5] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.y >> 8) & 0xFFu));
	dst[6] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.y >> 16) & 0xFFu));
	dst[7] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.y >> 24));
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_tq4(const uint8_t *row, float dst[E], uint32_t lane)
{
	const uint32_t byte_idx = 2u + (lane & 15u);
	const bool     hi       = (lane >= 16u);
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk = row + static_cast<uint64_t>(g) * 18ull;
		const float    sc  = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const uint8_t  b   = blk[byte_idx];
		const uint32_t nib = hi ? (b >> 4) : (b & 0x0Fu);
		dst[g]             = sc * kv_tq4_centroid(nib);
	}
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_tq3(const uint8_t *row, float dst[E], uint32_t lane)
{
	const uint32_t bit    = lane * 3u;
	const uint32_t bi     = bit >> 3;
	const uint32_t sh     = bit & 7u;
	const bool     has_hi = (bi + 1u < 12u);
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk  = row + static_cast<uint64_t>(g) * 14ull;
		const float    sc   = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const uint8_t *qs   = blk + 2u;
		const uint32_t pair = static_cast<uint32_t>(qs[bi]) |
				      (has_hi ? (static_cast<uint32_t>(qs[bi + 1u]) << 8) : 0u);
		dst[g]              = sc * kv_tq3_centroid((pair >> sh) & 7u);
	}
}

template <uint32_t E, uint32_t KV_T>
__device__ __forceinline__ void kv_load_vec_t(uint32_t rt_kv_type, const uint8_t *row, float dst[E], uint32_t lane)
{
	if constexpr (KV_T == KV_TYPE_F16) {
		(void)rt_kv_type;
		kv_load_vec_f16<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_BF16) {
		(void)rt_kv_type;
		kv_load_vec_bf16<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_F8_E4M3) {
		(void)rt_kv_type;
		kv_load_vec_f8<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_Q8_0) {
		(void)rt_kv_type;
		kv_load_vec_q8<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_Q4_0) {
		(void)rt_kv_type;
		kv_load_vec_q4<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_TQ4) {
		(void)rt_kv_type;
		kv_load_vec_tq4<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_TQ3) {
		(void)rt_kv_type;
		kv_load_vec_tq3<E>(row, dst, lane);
	} else {
		if (rt_kv_type == KV_TYPE_F16) {
			kv_load_vec_f16<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_BF16) {
			kv_load_vec_bf16<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_F8_E4M3) {
			kv_load_vec_f8<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_Q8_0) {
			kv_load_vec_q8<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_Q4_0) {
			kv_load_vec_q4<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_TQ4) {
			kv_load_vec_tq4<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_TQ3) {
			kv_load_vec_tq3<E>(row, dst, lane);
		} else {
#pragma unroll
			for (uint32_t j = 0u; j < E; j++)
				dst[j] = 0.0f;
		}
	}
}

template <uint32_t E>
__device__ __forceinline__ void q_load_vec(const float *qh, float dst[E], uint32_t kv_type_k, float sc, uint32_t lane)
{
	if (!kv_type_uses_group32(kv_type_k)) {
		if constexpr (E == 2u) {
			const float2 v = reinterpret_cast<const float2 *>(qh)[lane];
			dst[0] = v.x * sc;
			dst[1] = v.y * sc;
		} else if constexpr (E == 4u) {
			const float4 v = reinterpret_cast<const float4 *>(qh)[lane];
			dst[0] = v.x * sc;
			dst[1] = v.y * sc;
			dst[2] = v.z * sc;
			dst[3] = v.w * sc;
		} else {
			const float4 v0 = reinterpret_cast<const float4 *>(qh)[lane * 2u];
			const float4 v1 = reinterpret_cast<const float4 *>(qh)[lane * 2u + 1u];
			dst[0] = v0.x * sc;
			dst[1] = v0.y * sc;
			dst[2] = v0.z * sc;
			dst[3] = v0.w * sc;
			dst[4] = v1.x * sc;
			dst[5] = v1.y * sc;
			dst[6] = v1.z * sc;
			dst[7] = v1.w * sc;
		}
	} else {
		const bool rot = kv_type_is_rotated(kv_type_k);
#pragma unroll
		for (uint32_t j = 0u; j < E; j++) {
			float v = qh[j * 32u + lane] * sc;
			if (rot)
				v = kv_rht32_forward_wave(v, lane);
			dst[j] = v;
		}
	}
}

template <uint32_t E, uint32_t KV_K, uint32_t KV_V>
__device__ __forceinline__ void gqa_paged_block_range_vec(const float    *qh,
							  const uint8_t  *k_pool,
							  const uint8_t  *v_pool,
							  const uint32_t *slot_bt,
							  float          *sh_o,
							  float          *sh_m,
							  float          *sh_l,
							  uint32_t        kvh,
							  uint32_t        n_kv_heads,
							  uint32_t        seq_len,
							  uint32_t        b0,
							  uint32_t        b1,
							  uint32_t        min_pos,
							  uint32_t        sid,
							  uint32_t        ring_blocks,
							  uint32_t        kv_type_k,
							  uint32_t        kv_type_v,
							  uint32_t        k_row_bytes,
							  uint32_t        v_row_bytes,
							  float           scale,
							  float           attn_logit_softcap,
							  bool           &have_m_out,
							  float          &m_global_out,
							  float          &l_global_out,
							  float           sg_scale_out[4])
{
	constexpr uint32_t HD     = 32u * E;
	constexpr float    kLog2E = 1.4426950408889634f;
	constexpr float    kLn2   = 0.6931471805599453f;

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	float q_reg[E];
	float o_reg[E];
	q_load_vec<E>(qh, q_reg, kv_type_k, scale * kLog2E, lane);
#pragma unroll
	for (uint32_t j = 0u; j < E; j++)
		o_reg[j] = 0.0f;

	float m_sg = -INFINITY;
	float l_sg = 0.0f;

	const uint64_t k_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(k_row_bytes);
	const uint64_t v_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(v_row_bytes);

	for (uint32_t b = b0; b < b1; b++) {
		const uint32_t phys     = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : slot_bt[b];
		const uint32_t tok_base = b << KV_BLOCK_SHIFT;
		const uint32_t rem      = seq_len - tok_base;
		const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

		const uint64_t kvh_blk  = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh);
		const uint8_t *k_blk    = k_pool + kvh_blk * k_blk_stride;
		const uint8_t *v_blk    = v_pool + kvh_blk * v_blk_stride;

		for (uint32_t off = warp; off < blk_len; off += n_warps) {
			if (tok_base + off < min_pos)
				continue;
			const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
			const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

			float kv[E];
			kv_load_vec_t<E, KV_K>(kv_type_k, ks, kv, lane);

			float dot = 0.0f;
#pragma unroll
			for (uint32_t j = 0u; j < E; j++)
				dot = fmaf(q_reg[j], kv[j], dot);
			float sc = warp_sum_32(dot);
			if (attn_logit_softcap > 0.0f)
				sc = (attn_logit_softcap * kLog2E) * tanhf((sc * kLn2) / attn_logit_softcap);

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp2f(m_sg - m_new) : 0.0f;
			const float w     = exp2f(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			kv_load_vec_t<E, KV_V>(kv_type_v, vs, kv, lane);
#pragma unroll
			for (uint32_t j = 0u; j < E; j++)
				o_reg[j] = fmaf(w, kv[j], o_reg[j] * alpha);
		}
	}

	const bool v_is_contig = !kv_type_uses_group32((KV_V == KV_TYPE_MIXED) ? kv_type_v : KV_V);
	float     *my_o        = sh_o + warp * HD;
#pragma unroll
	for (uint32_t j = 0u; j < E; j++) {
		const uint32_t d = v_is_contig ? (lane * E + j) : (j * 32u + lane);
		my_o[d]          = o_reg[j];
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
			have_m   = true;
		}
	}

	float l_global = 0.0f;
	for (uint32_t k = 0u; k < 4u; k++) {
		if (k < n_warps && sh_l[k] > 0.0f) {
			const float w   = exp2f(sh_m[k] - m_global);
			sg_scale_out[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale_out[k] = 0.0f;
		}
	}

	have_m_out   = have_m;
	m_global_out = have_m ? (m_global * kLn2) : -INFINITY;
	l_global_out = l_global;
}

template <uint32_t E>
__device__ __forceinline__ void gqa_paged_block_range_vec_dispatch(const float    *qh,
								   const uint8_t  *k_pool,
								   const uint8_t  *v_pool,
								   const uint32_t *slot_bt,
								   float          *sh_o,
								   float          *sh_m,
								   float          *sh_l,
								   uint32_t        kvh,
								   uint32_t        n_kv_heads,
								   uint32_t        seq_len,
								   uint32_t        b0,
								   uint32_t        b1,
								   uint32_t        min_pos,
								   uint32_t        sid,
								   uint32_t        ring_blocks,
								   uint32_t        kv_type_k,
								   uint32_t        kv_type_v,
								   uint32_t        k_row_bytes,
								   uint32_t        v_row_bytes,
								   float           scale,
								   float           attn_logit_softcap,
								   bool           &have_m_out,
								   float          &m_global_out,
								   float          &l_global_out,
								   float           sg_scale_out[4])
{
	if (kv_type_k == KV_TYPE_F16 && kv_type_v == KV_TYPE_F16) {
		gqa_paged_block_range_vec<E, KV_TYPE_F16, KV_TYPE_F16>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_BF16 && kv_type_v == KV_TYPE_BF16) {
		gqa_paged_block_range_vec<E, KV_TYPE_BF16, KV_TYPE_BF16>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_F8_E4M3 && kv_type_v == KV_TYPE_F8_E4M3) {
		gqa_paged_block_range_vec<E, KV_TYPE_F8_E4M3, KV_TYPE_F8_E4M3>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_Q8_0 && kv_type_v == KV_TYPE_Q8_0) {
		gqa_paged_block_range_vec<E, KV_TYPE_Q8_0, KV_TYPE_Q8_0>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_Q4_0 && kv_type_v == KV_TYPE_Q4_0) {
		gqa_paged_block_range_vec<E, KV_TYPE_Q4_0, KV_TYPE_Q4_0>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_TQ4 && kv_type_v == KV_TYPE_TQ4) {
		gqa_paged_block_range_vec<E, KV_TYPE_TQ4, KV_TYPE_TQ4>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_TQ3 && kv_type_v == KV_TYPE_TQ3) {
		gqa_paged_block_range_vec<E, KV_TYPE_TQ3, KV_TYPE_TQ3>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else {
		gqa_paged_block_range_vec<E, KV_TYPE_MIXED, KV_TYPE_MIXED>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	}
}

/* Shared block-range online-softmax core across 4 Wave32 warps (blockDim.x == 128).
 * Resolves phys_blk once per 16-token logical block and reduces partial (m, l, O)
 * across the 4 waves in LDS (4 * hd + 16 floats). */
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
						      uint32_t        min_pos,
						      uint32_t        sid,
						      uint32_t        ring_blocks,
						      uint32_t        kv_type_k,
						      uint32_t        kv_type_v,
						      uint32_t        k_row_bytes,
						      uint32_t        v_row_bytes,
						      float           scale,
						      float           attn_logit_softcap,
						      bool           &have_m_out,
						      float          &m_global_out,
						      float          &l_global_out,
						      float           sg_scale_out[4])
{
	if (head_dim == 128u) {
		gqa_paged_block_range_vec_dispatch<4u>(qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
						       kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks, kv_type_k,
						       kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
						       have_m_out, m_global_out, l_global_out,
						       sg_scale_out);
		return;
	}
	if (head_dim == 256u) {
		gqa_paged_block_range_vec_dispatch<8u>(qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
						       kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks, kv_type_k,
						       kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
						       have_m_out, m_global_out, l_global_out,
						       sg_scale_out);
		return;
	}
	if (head_dim == 64u) {
		gqa_paged_block_range_vec_dispatch<2u>(qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
						       kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks, kv_type_k,
						       kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
						       have_m_out, m_global_out, l_global_out,
						       sg_scale_out);
		return;
	}

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	const bool     rot_k = kv_type_is_rotated(kv_type_k) && ((head_dim & 31u) == 0u);
	const uint32_t n_grp = head_dim >> 5;
	float          q_rot[16];
	if (rot_k && n_grp <= 16u) {
		for (uint32_t g = 0u; g < n_grp; g++)
			q_rot[g] = kv_rht32_forward_wave(qh[(g << 5) + lane], lane);
	}

	float *my_o = sh_o + warp * head_dim;
	for (uint32_t i = lane; i < head_dim; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = -INFINITY;
	float l_sg = 0.0f;

	const uint64_t k_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(k_row_bytes);
	const uint64_t v_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(v_row_bytes);

	for (uint32_t b = b0; b < b1; b++) {
		const uint32_t phys     = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : slot_bt[b];
		const uint32_t tok_base = b << KV_BLOCK_SHIFT;
		const uint32_t rem      = seq_len - tok_base;
		const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

		const uint64_t kvh_blk  = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh);
		const uint8_t *k_blk    = k_pool + kvh_blk * k_blk_stride;
		const uint8_t *v_blk    = v_pool + kvh_blk * v_blk_stride;

		for (uint32_t off = warp; off < blk_len; off += n_warps) {
			if (tok_base + off < min_pos)
				continue;
			const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
			const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

			float dot = 0.0f;
			if (rot_k) {
				for (uint32_t g = 0u; g < n_grp; g++) {
					const uint32_t idx = (g << 5) + lane;
					const float    qv  = (n_grp <= 16u) ? q_rot[g]
									    : kv_rht32_forward_wave(qh[idx], lane);
					dot = fmaf(qv, kv_load_elem(kv_type_k, ks, idx), dot);
				}
			} else {
				for (uint32_t i = lane; i < head_dim; i += 32u)
					dot = fmaf(qh[i], kv_load_elem(kv_type_k, ks, i), dot);
			}
			float sc = warp_sum_32(dot) * scale;
			if (attn_logit_softcap > 0.0f)
				sc = attn_logit_softcap * tanhf(sc / attn_logit_softcap);

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint32_t i = lane; i < head_dim; i += 32u)
				my_o[i] = fmaf(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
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

__device__ __forceinline__ uint32_t swa_min_key_pos_seq(uint32_t seq_len,
							uint32_t sliding_window,
							uint32_t swa_is_chunked)
{
	if (sliding_window == 0u || seq_len == 0u)
		return 0u;
	if (swa_is_chunked != 0u)
		return ((seq_len - 1u) / sliding_window) * sliding_window;
	return (seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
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
							 uint32_t        q_seq_len,
							 uint32_t        n_heads,
							 uint32_t        n_kv_heads,
							 uint32_t        head_dim,
							 uint32_t        max_blocks_per_slot,
							 uint32_t        kv_type_k,
							 uint32_t        kv_type_v,
							 uint32_t        k_row_bytes,
							 uint32_t        v_row_bytes,
							 uint32_t        has_output_gate,
							 float           scale,
							 float           attn_logit_softcap,
							 uint32_t        sliding_window,
							 uint32_t        ring_blocks,
							 const float    *sinks,
							 uint32_t        has_sinks,
							 uint32_t        swa_is_chunked)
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

	const uint32_t min_pos = swa_min_key_pos_seq(q_seq_len, sliding_window, swa_is_chunked);
	const uint32_t b_first = min_pos >> KV_BLOCK_SHIFT;

	gqa_paged_block_range(q + q_base, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
			      kvh, n_kv_heads, head_dim, seq_len, b_first, total_blks, min_pos, sid, ring_blocks,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
			      have_m, m_global, l_global, sg_scale);

	const uint32_t lane  = tid & 31u;
	const bool     rot_v = kv_type_is_rotated(kv_type_v) && ((head_dim & 31u) == 0u);
	float o_scale = 0.0f;
	if (has_sinks != 0u) {
		if (have_m) {
			const float s_h   = sinks[h];
			const float m_new = fmaxf(m_global, s_h);
			const float alpha = expf(m_global - m_new);
			const float l_new = l_global * alpha + expf(s_h - m_new);
			o_scale = (l_new > 0.0f) ? (alpha / l_new) : 0.0f;
		}
	} else {
		o_scale = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	}
	for (uint32_t i = tid; i < head_dim; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * head_dim + i], sg_scale[k], acc);
		float val = acc * o_scale;
		if (rot_v)
			val = kv_rht32_inverse_wave(val, lane);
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
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	const float    *sinks,
	uint32_t        has_sinks,
	uint32_t        swa_is_chunked,
	const uint32_t *bidir_max_k)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid       = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t q_seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);
	uint32_t       seq_len   = q_seq_len;
	if (is_batched == 0u && sliding_window > 0u && bidir_max_k != nullptr) {
		uint32_t       mk         = bidir_max_k[t];
		const uint32_t causal_pos = pos_base + t;
		const uint32_t chunk_end  = pos_base + n_items - 1u;
		if (mk < causal_pos)
			mk = causal_pos;
		if (mk > chunk_end)
			mk = chunk_end;
		seq_len = mk + 1u;
	}

	gqa_attention_paged_head(q, k_pool, v_pool, block_tables, gate, out, sh_o, sh_m, sh_l, h, t, sid,
				 seq_len, q_seq_len, n_heads, n_kv_heads, head_dim, max_blocks_per_slot,
				 kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, has_output_gate, scale,
				 attn_logit_softcap, sliding_window, ring_blocks, sinks, has_sinks,
				 swa_is_chunked);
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
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	const float    *sinks,
	uint32_t        has_sinks,
	uint32_t        swa_is_chunked)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t seq_len = d_step_args[DECODE_STEP_ARG_N_KV] + t;
	gqa_attention_paged_head(q, k_pool, v_pool, block_tables, gate, out, sh_o, sh_m, sh_l, h, t,
				 d_step_args[DECODE_STEP_ARG_SLOT], seq_len, seq_len,
				 n_heads, n_kv_heads, head_dim, max_blocks_per_slot, kv_type_k, kv_type_v,
				 k_row_bytes, v_row_bytes, has_output_gate, scale, attn_logit_softcap, sliding_window, ring_blocks,
				 sinks, has_sinks, swa_is_chunked);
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
								float           scale,
								float           attn_logit_softcap,
								uint32_t        sliding_window,
								uint32_t        ring_blocks,
								uint32_t        swa_is_chunked)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t total_blks     = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;
	const uint32_t min_pos        = swa_min_key_pos_seq(seq_len, sliding_window, swa_is_chunked);
	const uint32_t b_first        = min_pos >> KV_BLOCK_SHIFT;
	const uint32_t n_active       = total_blks - b_first;
	const uint32_t blks_per_split = (n_active + n_splits - 1u) / n_splits;
	const uint32_t b0             = b_first + split * blks_per_split;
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
			      kvh, n_kv_heads, head_dim, seq_len, b0, b1, min_pos, sid, ring_blocks,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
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
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	uint32_t        swa_is_chunked)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	gqa_attention_paged_splitk_head(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml, sh_o, sh_m, sh_l,
					h, t, split, sid, seq_len, n_heads, n_kv_heads, head_dim,
					max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					n_splits, scale, attn_logit_softcap, sliding_window, ring_blocks, swa_is_chunked);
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
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	uint32_t        swa_is_chunked)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	gqa_attention_paged_splitk_head(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml, sh_o, sh_m, sh_l,
					h, t, split, d_step_args[DECODE_STEP_ARG_SLOT],
					d_step_args[DECODE_STEP_ARG_N_KV] + t, n_heads, n_kv_heads, head_dim,
					max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					n_splits, scale, attn_logit_softcap, sliding_window, ring_blocks, swa_is_chunked);
}

/*
 * GQA-grouped Split-K FlashDecoding: one 128-thread workgroup handles one (head_group, item, split)
 * of group_sz in [2..4] query heads sharing the same KV head (head_dim in {64, 128, 256}), loading
 * each K and V row once from VRAM and reusing it across the head group in registers. Capping
 * group_sz <= 4 keeps register pressure low for high SM occupancy while covering every GQA ratio
 * divisible by 2, 3, or 4 (e.g. gqa_ratio=4 -> 1 group/kvh, gqa_ratio=8 -> 2 groups/kvh).
 * Dynamic LDS: 4 * head_dim * sizeof(float) bytes (reused for sh_q then sh_o).
 * Emits the exact same splitk_o / splitk_ml layout consumed by gqa_splitk_reduce.
 */
__device__ __forceinline__ uint32_t gqa_group_size_dev(uint32_t gqa_ratio)
{
	if (gqa_ratio <= 4u)
		return gqa_ratio;
	if ((gqa_ratio % 4u) == 0u)
		return 4u;
	if ((gqa_ratio % 3u) == 0u)
		return 3u;
	if ((gqa_ratio % 2u) == 0u)
		return 2u;
	return 1u;
}

template <uint32_t E, uint32_t MAX_GQ, uint32_t KV_K, uint32_t KV_V>
__device__ __forceinline__ void gqa_paged_splitk_gqa_core(const float    *q,
							  const uint8_t  *k_pool,
							  const uint8_t  *v_pool,
							  const uint32_t *slot_bt,
							  float          *splitk_o,
							  float          *splitk_ml,
							  float          *sh_buf,
							  float          *sh_m,
							  float          *sh_l,
							  uint32_t        kvh,
							  uint32_t        h0,
							  uint32_t        gqa_ratio,
							  uint32_t        t,
							  uint32_t        split,
							  uint32_t        seq_len,
							  uint32_t        n_heads,
							  uint32_t        n_kv_heads,
							  uint32_t        b0,
							  uint32_t        b1,
							  uint32_t        min_pos,
							  uint32_t        sid,
							  uint32_t        ring_blocks,
							  uint32_t        kv_type_k,
							  uint32_t        kv_type_v,
							  uint32_t        k_row_bytes,
							  uint32_t        v_row_bytes,
							  uint32_t        n_splits,
							  float           scale,
							  float           attn_logit_softcap)
{
	constexpr uint32_t HD     = 32u * E;
	constexpr float    kLog2E = 1.4426950408889634f;
	constexpr float    kLn2   = 0.6931471805599453f;

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	/* Stage all gqa_ratio scaled Q rows into bank-conflict-free sh_q[(g*E + j)*32 + lane]. */
	const float scale_log2 = scale * kLog2E;
	for (uint32_t g = warp; g < gqa_ratio; g += n_warps) {
		const uint64_t q_off = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
					static_cast<uint64_t>(h0 + g)) * static_cast<uint64_t>(HD);
		float q_tmp[E];
		q_load_vec<E>(q + q_off, q_tmp, kv_type_k, scale_log2, lane);
#pragma unroll
		for (uint32_t j = 0u; j < E; j++)
			sh_buf[(g * E + j) * 32u + lane] = q_tmp[j];
	}
	__syncthreads();

	float m_sg[MAX_GQ];
	float l_sg[MAX_GQ];
	float o_reg[MAX_GQ][E];
#pragma unroll
	for (uint32_t g = 0u; g < MAX_GQ; g++) {
		m_sg[g] = -INFINITY;
		l_sg[g] = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < E; j++)
			o_reg[g][j] = 0.0f;
	}

	const uint64_t k_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(k_row_bytes);
	const uint64_t v_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(v_row_bytes);

	for (uint32_t b = b0; b < b1; b++) {
		const uint32_t phys     = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : slot_bt[b];
		const uint32_t tok_base = b << KV_BLOCK_SHIFT;
		const uint32_t rem      = seq_len - tok_base;
		const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

		const uint64_t kvh_blk  = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh);
		const uint8_t *k_blk    = k_pool + kvh_blk * k_blk_stride;
		const uint8_t *v_blk    = v_pool + kvh_blk * v_blk_stride;

		for (uint32_t off = warp; off < blk_len; off += n_warps) {
			if (tok_base + off < min_pos)
				continue;
			const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
			const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

			float kv[E];
			kv_load_vec_t<E, KV_K>(kv_type_k, ks, kv, lane);

			float a_g[MAX_GQ];
			float w_g[MAX_GQ];
#pragma unroll
			for (uint32_t g = 0u; g < MAX_GQ; g++) {
				if (g >= gqa_ratio)
					break;
				float dot = 0.0f;
#pragma unroll
				for (uint32_t j = 0u; j < E; j++)
					dot = fmaf(sh_buf[(g * E + j) * 32u + lane], kv[j], dot);
				float sc = warp_sum_32(dot);
				if (attn_logit_softcap > 0.0f)
					sc = (attn_logit_softcap * kLog2E) * tanhf((sc * kLn2) / attn_logit_softcap);
				const float m_new = (l_sg[g] > 0.0f) ? fmaxf(m_sg[g], sc) : sc;
				const float alpha = (l_sg[g] > 0.0f) ? exp2f(m_sg[g] - m_new) : 0.0f;
				const float w     = exp2f(sc - m_new);
				l_sg[g]           = l_sg[g] * alpha + w;
				m_sg[g]           = m_new;
				a_g[g]            = alpha;
				w_g[g]            = w;
			}

			kv_load_vec_t<E, KV_V>(kv_type_v, vs, kv, lane);
#pragma unroll
			for (uint32_t g = 0u; g < MAX_GQ; g++) {
				if (g >= gqa_ratio)
					break;
				const float alpha = a_g[g];
				const float w     = w_g[g];
#pragma unroll
				for (uint32_t j = 0u; j < E; j++)
					o_reg[g][j] = fmaf(w, kv[j], o_reg[g][j] * alpha);
			}
		}
	}

	/* Finish all sh_q reads before reusing sh_buf as 4 * HD partial reduction buffer sh_o. */
	__syncthreads();

	const bool v_is_contig = !kv_type_uses_group32((KV_V == KV_TYPE_MIXED) ? kv_type_v : KV_V);
	float     *my_o        = sh_buf + warp * HD;

#pragma unroll
	for (uint32_t g = 0u; g < MAX_GQ; g++) {
		if (g >= gqa_ratio)
			break;
#pragma unroll
		for (uint32_t j = 0u; j < E; j++) {
			const uint32_t d = v_is_contig ? (lane * E + j) : (j * 32u + lane);
			my_o[d]          = o_reg[g][j];
		}
		if (lane == 0u) {
			sh_m[warp] = m_sg[g];
			sh_l[warp] = l_sg[g];
		}
		__syncthreads();

		bool  have_m   = false;
		float m_global = -INFINITY;
		for (uint32_t k = 0u; k < n_warps; k++) {
			if (sh_l[k] > 0.0f) {
				m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
				have_m   = true;
			}
		}

		float l_global = 0.0f;
		float sg_scale[4];
		for (uint32_t k = 0u; k < 4u; k++) {
			if (k < n_warps && sh_l[k] > 0.0f) {
				const float w = exp2f(sh_m[k] - m_global);
				sg_scale[k]   = w;
				l_global += sh_l[k] * w;
			} else {
				sg_scale[k] = 0.0f;
			}
		}

		const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
					 static_cast<uint64_t>(h0 + g)) * static_cast<uint64_t>(n_splits) +
					static_cast<uint64_t>(split);
		if (tid == 0u) {
			splitk_ml[ml_idx * 2ull]        = have_m ? (m_global * kLn2) : -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = l_global;
		}

		const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
		float      *o_dst = splitk_o + ml_idx * static_cast<uint64_t>(HD);
		for (uint32_t i = tid; i < HD; i += blockDim.x) {
			float acc = 0.0f;
			for (uint32_t k = 0u; k < n_warps; k++)
				acc = fmaf(sh_buf[k * HD + i], sg_scale[k], acc);
			o_dst[i] = acc * inv_l;
		}

		if (g + 1u < gqa_ratio)
			__syncthreads();
	}
}

template <uint32_t E, uint32_t MAX_GQ>
__device__ __forceinline__ void gqa_paged_splitk_gqa_dispatch_kv(const float    *q,
								 const uint8_t  *k_pool,
								 const uint8_t  *v_pool,
								 const uint32_t *slot_bt,
								 float          *splitk_o,
								 float          *splitk_ml,
								 float          *sh_buf,
								 float          *sh_m,
								 float          *sh_l,
								 uint32_t        kvh,
								 uint32_t        h0,
								 uint32_t        group_sz,
								 uint32_t        t,
								 uint32_t        split,
								 uint32_t        seq_len,
								 uint32_t        n_heads,
								 uint32_t        n_kv_heads,
								 uint32_t        b0,
								 uint32_t        b1,
								 uint32_t        min_pos,
								 uint32_t        sid,
								 uint32_t        ring_blocks,
								 uint32_t        kv_type_k,
								 uint32_t        kv_type_v,
								 uint32_t        k_row_bytes,
								 uint32_t        v_row_bytes,
								 uint32_t        n_splits,
								 float           scale,
								 float           attn_logit_softcap)
{
	if (kv_type_k == KV_TYPE_F16 && kv_type_v == KV_TYPE_F16) {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_F16, KV_TYPE_F16>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (kv_type_k == KV_TYPE_Q8_0 && kv_type_v == KV_TYPE_Q8_0) {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_Q8_0, KV_TYPE_Q8_0>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (kv_type_k == KV_TYPE_Q4_0 && kv_type_v == KV_TYPE_Q4_0) {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_Q4_0, KV_TYPE_Q4_0>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_MIXED, KV_TYPE_MIXED>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	}
}

__device__ __forceinline__ void gqa_attention_paged_splitk_gqa_impl(const float    *q,
								    const uint8_t  *k_pool,
								    const uint8_t  *v_pool,
								    const uint32_t *block_tables,
								    float          *splitk_o,
								    float          *splitk_ml,
								    float          *sh_buf,
								    float          *sh_m,
								    float          *sh_l,
								    uint32_t        grp,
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
								    float           scale,
								    float           attn_logit_softcap,
								    uint32_t        sliding_window,
								    uint32_t        ring_blocks,
								    uint32_t        swa_is_chunked)
{
	if (n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u)
		return;
	const uint32_t gqa_ratio = n_heads / n_kv_heads;
	const uint32_t group_sz  = gqa_group_size_dev(gqa_ratio);
	if (group_sz < 2u || group_sz > 4u)
		return;
	const uint32_t h0 = grp * group_sz;
	if (h0 + group_sz > n_heads)
		return;
	const uint32_t kvh = h0 / gqa_ratio;

	const uint32_t total_blks     = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;
	const uint32_t min_pos        = swa_min_key_pos_seq(seq_len, sliding_window, swa_is_chunked);
	const uint32_t b_first        = min_pos >> KV_BLOCK_SHIFT;
	const uint32_t n_active       = total_blks - b_first;
	const uint32_t blks_per_split = (n_active + n_splits - 1u) / n_splits;
	const uint32_t b0             = b_first + split * blks_per_split;
	const uint32_t b1             = (b0 + blks_per_split < total_blks) ? (b0 + blks_per_split) : total_blks;

	if (b0 >= total_blks) {
		const uint32_t tid = threadIdx.x;
		if (tid < group_sz) {
			const uint32_t h      = h0 + tid;
			const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
						 static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits) +
						static_cast<uint64_t>(split);
			splitk_ml[ml_idx * 2ull]        = -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	if (head_dim == 128u) {
		gqa_paged_splitk_gqa_dispatch_kv<4u, 4u>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (head_dim == 256u) {
		gqa_paged_splitk_gqa_dispatch_kv<8u, 4u>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (head_dim == 64u) {
		gqa_paged_splitk_gqa_dispatch_kv<2u, 4u>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk_gqa(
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
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	uint32_t        swa_is_chunked)
{
	const uint32_t grp   = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_buf[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	gqa_attention_paged_splitk_gqa_impl(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml,
					    sh_buf, sh_m, sh_l, grp, t, split, sid, seq_len,
					    n_heads, n_kv_heads, head_dim, max_blocks_per_slot,
					    kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					    n_splits, scale, attn_logit_softcap, sliding_window, ring_blocks,
					    swa_is_chunked);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk_gqa_ind(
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
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	uint32_t        swa_is_chunked)
{
	const uint32_t grp   = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_buf[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	gqa_attention_paged_splitk_gqa_impl(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml,
					    sh_buf, sh_m, sh_l, grp, t, split,
					    d_step_args[DECODE_STEP_ARG_SLOT],
					    d_step_args[DECODE_STEP_ARG_N_KV] + t, n_heads,
					    n_kv_heads, head_dim, max_blocks_per_slot, kv_type_k,
					    kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap, sliding_window,
					    ring_blocks, swa_is_chunked);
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
	uint32_t     has_output_gate,
	uint32_t     kv_type_v,
	const float *sinks,
	uint32_t     has_sinks)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 64u)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t lane    = tid & 31u;
	const uint32_t tg_size = blockDim.x;
	const uint32_t ns      = n_splits;

	__shared__ float sh_m[64];
	__shared__ float sh_l[64];
	__shared__ float sh_w[64];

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
		if (has_sinks != 0u && have_m) {
			const float s_h   = sinks[h];
			const float m_new = fmaxf(m_global, s_h);
			const float alpha = expf(m_global - m_new);
			for (uint32_t s = 0u; s < ns; s++)
				sh_w[s] *= alpha;
			l_sum = l_sum * alpha + expf(s_h - m_new);
		}
		sh_l[0] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	}
	__syncthreads();

	const float inv_l = sh_l[0];
	const bool  rot_v = kv_type_is_rotated(kv_type_v) && ((head_dim & 31u) == 0u);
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
		if (rot_v)
			val = kv_rht32_inverse_wave(val, lane);
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + d]);
		out[q_base + d] = val;
	}
}

/* Stage 1B: tiled paged FlashAttention prefill; consumes KV_TYPE_*, KV_BLOCK_SIZE, kv_pool_row_offset, kv_load_elem above. */
#include "hip/attn/hip_flash_attn.hip"

/* DeepSeek-family MLA: compressed-KV commit / gather, absorbed Split-K decode, decompressed flash prefill and
 * noaux_tc MoE routing; consumes the paged-KV helpers above and the FlashAttention constants / helpers just included. */
#include "hip/models/mla_ops.hip"

/* GLM-5.3-Flash (ArchKind::Glm5Next): generalized mHC, Kimi Delta Attention, DeepSeek Sparse Attention indexer + sparse
 * absorbed decode, clamped-SwiGLU expert helpers; consumes the MLA constants and latent row addressing just included. */
#include "hip/models/glm5_ops.hip"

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

__device__ __forceinline__ float gpt_oss_swiglu_dev(float g,
						    float u,
						    float limit,
						    float alpha,
						    float up_bias)
{
	if (limit > 0.0f) {
		if (g > limit)
			g = limit;
		if (u > limit)
			u = limit;
		else if (u < -limit)
			u = -limit;
	}
	const float sig = 1.0f / (1.0f + expf(-alpha * g));
	return (g * sig) * (u + up_bias);
}

extern "C" __global__ __launch_bounds__(256) void gpt_oss_swiglu(const float *gate,
								  const float *up,
								  float       *out,
								  uint32_t     count,
								  float        limit,
								  float        alpha,
								  float        up_bias)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = gpt_oss_swiglu_dev(gate[gid], up[gid], limit, alpha, up_bias);
}

extern "C" __global__ __launch_bounds__(256) void gpt_oss_swiglu_fused(const float *gu,
									float       *out,
									uint32_t     n_rows,
									uint32_t     d_ff,
									float        limit,
									float        alpha,
									float        up_bias,
									uint32_t     interleaved)
{
	const uint32_t r = blockIdx.y;
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= n_rows || i >= d_ff)
		return;
	const float *row = gu + static_cast<uint64_t>(r) * 2ull * static_cast<uint64_t>(d_ff);
	const float  g   = (interleaved != 0u) ? row[2u * i] : row[i];
	const float  u   = (interleaved != 0u) ? row[2u * i + 1u] : row[d_ff + i];
	out[static_cast<uint64_t>(r) * d_ff + i] =
		gpt_oss_swiglu_dev(g, u, limit, alpha, up_bias);
}

__device__ __forceinline__ float gelu_tanh_dev(float x)
{
	const float inner = 0.7978845608028654f * fmaf(0.044715f * x, x * x, x);
	return 0.5f * x * (1.0f + tanhf(inner));
}

/* Gemma GeGLU: out = gelu_tanh(gate) * up. */
extern "C" __global__ __launch_bounds__(256) void geglu_mul(const float *gate,
				     const float *up,
				     float       *out,
				     uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = gelu_tanh_dev(gate[gid]) * up[gid];
}

/* Gemma 4 token PLE: gate[t, j] = gelu_tanh(gate[t, j]) * ple[t, local_idx, j]. */
extern "C" __global__ __launch_bounds__(256) void gelu_tanh_mul(float       *gate,
					 const float *ple,
					 uint32_t     n_tokens,
					 uint32_t     ple_dim,
					 uint32_t     n_local,
					 uint32_t     local_idx)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(ple_dim);
	if (gid >= total)
		return;
	const uint64_t t   = gid / ple_dim;
	const uint64_t j   = gid - t * ple_dim;
	const uint64_t pid = (t * static_cast<uint64_t>(n_local) + local_idx) *
			     static_cast<uint64_t>(ple_dim) + j;
	gate[gid] = gelu_tanh_dev(gate[gid]) * ple[pid];
}

/* In-place x[i] *= scale (Gemma embedding scale). */
extern "C" __global__ __launch_bounds__(256) void vec_scale(float *x, uint64_t count, float scale)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	x[gid] *= scale;
}

/* In-place x[i] = cap * tanh(x[i] / cap) (Gemma final logit soft-cap). */
extern "C" __global__ __launch_bounds__(256) void logit_softcap(float *x, uint64_t count, float cap)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	x[gid] = cap * tanhf(x[gid] / cap);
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
							      uint8_t     *delta_s_head,
							      float       *y_out,
							      uint8_t     *hist_s_head,
							      float       *q_sh,
							      float       *k_sh,
							      float       *y_sh,
							      float       *sh_red0,
							      float       *sh_red1,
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
							      bool         rec,
							      uint32_t     state_is_bf16)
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
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		const uint64_t j_off    = static_cast<uint64_t>(j);
		float          pred_raw = 0.0f;
		uint32_t       i        = 0u;
		for (; i < k_dim4; i += 4u) {
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 0u) * vd + j_off, state_is_bf16),
					k_sh[i + 0u], pred_raw);
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 1u) * vd + j_off, state_is_bf16),
					k_sh[i + 1u], pred_raw);
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 2u) * vd + j_off, state_is_bf16),
					k_sh[i + 2u], pred_raw);
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 3u) * vd + j_off, state_is_bf16),
					k_sh[i + 3u], pred_raw);
		}
		for (; i < k_dim; i++)
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i) * vd + j_off, state_is_bf16),
					k_sh[i], pred_raw);

		const float pred  = pred_raw * decay;
		const float delta = beta * (vh_in[j] - pred);
		float       y_val = 0.0f;

		i = 0u;
		for (; i < k_dim4; i += 4u) {
			const uint64_t o0  = static_cast<uint64_t>(i + 0u) * vd + j_off;
			const uint64_t o1  = static_cast<uint64_t>(i + 1u) * vd + j_off;
			const uint64_t o2  = static_cast<uint64_t>(i + 2u) * vd + j_off;
			const uint64_t o3  = static_cast<uint64_t>(i + 3u) * vd + j_off;
			const float    sn0 = fmaf(state_load_f32(delta_s_head, o0, state_is_bf16), decay, k_sh[i + 0u] * delta);
			const float    sn1 = fmaf(state_load_f32(delta_s_head, o1, state_is_bf16), decay, k_sh[i + 1u] * delta);
			const float    sn2 = fmaf(state_load_f32(delta_s_head, o2, state_is_bf16), decay, k_sh[i + 2u] * delta);
			const float    sn3 = fmaf(state_load_f32(delta_s_head, o3, state_is_bf16), decay, k_sh[i + 3u] * delta);
			state_store_f32(delta_s_head, o0, sn0, state_is_bf16);
			state_store_f32(delta_s_head, o1, sn1, state_is_bf16);
			state_store_f32(delta_s_head, o2, sn2, state_is_bf16);
			state_store_f32(delta_s_head, o3, sn3, state_is_bf16);
			if (kSupportHistory && rec) {
				state_store_f32(hist_s_head, o0, sn0, state_is_bf16);
				state_store_f32(hist_s_head, o1, sn1, state_is_bf16);
				state_store_f32(hist_s_head, o2, sn2, state_is_bf16);
				state_store_f32(hist_s_head, o3, sn3, state_is_bf16);
			}
			y_val = fmaf(sn0, q_sh[i + 0u], y_val);
			y_val = fmaf(sn1, q_sh[i + 1u], y_val);
			y_val = fmaf(sn2, q_sh[i + 2u], y_val);
			y_val = fmaf(sn3, q_sh[i + 3u], y_val);
		}
		for (; i < k_dim; i++) {
			const uint64_t oi = static_cast<uint64_t>(i) * vd + j_off;
			const float    sn = fmaf(state_load_f32(delta_s_head, oi, state_is_bf16), decay, k_sh[i] * delta);
			state_store_f32(delta_s_head, oi, sn, state_is_bf16);
			if (kSupportHistory && rec)
				state_store_f32(hist_s_head, oi, sn, state_is_bf16);
			y_val = fmaf(sn, q_sh[i], y_val);
		}
		y_sh[j] = y_val;
		y_ss = fmaf(y_val, y_val, y_ss);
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

extern "C" __global__ __launch_bounds__(128) void deltanet_recurrence_norm(const float *qkv_conv,
						    const float *z_all,
						    const float *a_all,
						    const float *b_all,
						    const float *ssm_dt_bias,
						    const float *ssm_a,
						    const float *ssm_norm_w,
						    uint8_t     *delta_s,
						    float       *y_out,
						    uint8_t     *hist_s,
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
						    uint32_t     v_head_interleaved,
						    uint32_t     state_is_bf16)
{
	const uint32_t vh = blockIdx.x;
	if (vh >= v_heads)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh = sh_mem + 2u * k_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];

	const uint32_t qk_total     = k_heads * k_dim;
	const uint32_t kh_rep       = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
	const uint32_t kh           = (k_heads > 0u)
		? ((v_head_interleaved != 0u) ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
		: 0u;
	const float    q_scale      = rsqrtf(static_cast<float>(k_dim));
	const uint64_t elem_bytes   = (state_is_bf16 != 0u) ? 2ull : 4ull;
	const uint64_t head_s_bytes = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim) * elem_bytes;
	const uint64_t slot_s_bytes = static_cast<uint64_t>(v_heads) * head_s_bytes;

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t slot = hist_slot_offset + t;
		const bool rec = (record_history != 0u && slot < max_hist_slots);
		uint8_t *hist_s_head = rec ? (hist_s + static_cast<uint64_t>(slot) * slot_s_bytes +
					      static_cast<uint64_t>(vh) * head_s_bytes)
					   : nullptr;

		deltanet_recurrence_norm_step<true>(
			qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
			delta_s + static_cast<uint64_t>(vh) * head_s_bytes, y_out, hist_s_head,
			q_sh, k_sh, y_sh, sh_red0, sh_red1,
			t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
			q_scale, rms_eps, gate_sigmoid, rec, state_is_bf16);
		__syncthreads();
	}
}

extern "C" __global__ __launch_bounds__(128) void deltanet_recurrence_norm_batched(const float    *qkv_conv,
							    const float    *z_all,
							    const float    *a_all,
							    const float    *b_all,
							    const float    *ssm_dt_bias,
							    const float    *ssm_a,
							    const float    *ssm_norm_w,
							    uint8_t        *delta_s,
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
							    uint32_t        v_head_interleaved,
							    uint32_t        state_is_bf16)
{
	const uint32_t vh = blockIdx.x;
	const uint32_t t  = blockIdx.y;
	if (vh >= v_heads || t >= n_items)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh = sh_mem + 2u * k_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];

	const uint32_t qk_total     = k_heads * k_dim;
	const uint32_t kh_rep       = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
	const uint32_t kh           = (k_heads > 0u)
		? ((v_head_interleaved != 0u) ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
		: 0u;
	const float    q_scale      = rsqrtf(static_cast<float>(k_dim));
	const uint64_t elem_bytes   = (state_is_bf16 != 0u) ? 2ull : 4ull;
	const uint64_t head_s_bytes = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim) * elem_bytes;
	const uint64_t slot_s_bytes = static_cast<uint64_t>(v_heads) * head_s_bytes;
	const uint64_t s_base_bytes = static_cast<uint64_t>(slot_ids[t]) * slot_s_bytes +
				      static_cast<uint64_t>(vh) * head_s_bytes;

	deltanet_recurrence_norm_step<false>(
		qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
		delta_s + s_base_bytes, y_out, nullptr, q_sh, k_sh, y_sh, sh_red0, sh_red1,
		t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
		q_scale, rms_eps, gate_sigmoid, false, state_is_bf16);
}

/* Stage 1B: chunked WY DeltaNet prefill (2-stage on-chip state); self-contained on hip_common.hip. */
#include "hip/attn/hip_deltanet_chunk.hip"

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
					   float        weights_scale,
					   uint32_t     softmax_after_topk,
					   uint32_t     sigmoid,
					   const float *per_expert_scale)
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

	if (sigmoid != 0u || softmax_after_topk != 0u) {
		for (uint32_t e = tid; e < n_experts; e += tg_size)
			sh_probs[e] = row[e];
		__syncthreads();
	} else {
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
	}

	/* 3. Deterministic top-K selection (tie-break: smaller expert index) */
	if (warp == 0u) {
		const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k);
		float w_sum = 0.0f;

		for (uint32_t k = 0u; k < top_k; k++) {
			float    best_v = -INFINITY;
			uint32_t best_e = 0xFFFFFFFFu;
			for (uint32_t e = lane; e < n_experts; e += 32u) {
				const float pv = sh_probs[e];
				if (isnan(pv))
					continue;
				if (best_e == 0xFFFFFFFFu || pv > best_v ||
				    (pv == best_v && e < best_e)) {
					best_v = pv;
					best_e = e;
				}
			}
			for (uint32_t delta = 16u; delta > 0u; delta >>= 1) {
				const float    ov = gpu_shfl_down(best_v, static_cast<int>(delta));
				const uint32_t oe = gpu_shfl_down(best_e, static_cast<int>(delta));
				if (oe != 0xFFFFFFFFu &&
				    (best_e == 0xFFFFFFFFu || ov > best_v ||
				     (ov == best_v && oe < best_e))) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < n_experts) {
					sh_probs[best_e] = NAN;
					expert_ids[out_base + k] = static_cast<int32_t>(best_e);
					expert_weights[out_base + k] = best_v;
					w_sum += best_v;
				} else {
					expert_ids[out_base + k] = 0;
					expert_weights[out_base + k] =
						(sigmoid != 0u || softmax_after_topk != 0u) ? -INFINITY : 0.0f;
				}
			}
			__threadfence_block();
		}

		if (lane == 0u) {
			if (sigmoid != 0u) {
				float top_sum = 0.0f;
				for (uint32_t k = 0u; k < top_k; k++) {
					const float sv = sigmoid_f32(expert_weights[out_base + k]);
					expert_weights[out_base + k] = sv;
					top_sum += sv;
				}
				const float scale = (norm_weights != 0u && top_sum > 0.0f)
						    ? (weights_scale / top_sum)
						    : weights_scale;
				for (uint32_t k = 0u; k < top_k; k++)
					expert_weights[out_base + k] *= scale;
			} else if (softmax_after_topk != 0u) {
				float max_k = -INFINITY;
				for (uint32_t k = 0u; k < top_k; k++) {
					if (expert_weights[out_base + k] > max_k)
						max_k = expert_weights[out_base + k];
				}
				float sum_k = 0.0f;
				if (max_k > -INFINITY) {
					for (uint32_t k = 0u; k < top_k; k++) {
						const float ev = expf(expert_weights[out_base + k] - max_k);
						expert_weights[out_base + k] = ev;
						sum_k += ev;
					}
				} else {
					for (uint32_t k = 0u; k < top_k; k++)
						expert_weights[out_base + k] = 0.0f;
				}
				const float scale = (sum_k > 0.0f) ? (weights_scale / sum_k) : 0.0f;
				for (uint32_t k = 0u; k < top_k; k++)
					expert_weights[out_base + k] *= scale;
			} else {
				const float scale = (norm_weights != 0u && w_sum > 0.0f)
						    ? (weights_scale / w_sum)
						    : weights_scale;
				for (uint32_t k = 0u; k < top_k; k++)
					expert_weights[out_base + k] *= scale;
			}
			if (per_expert_scale != nullptr) {
				for (uint32_t k = 0u; k < top_k; k++) {
					const int32_t eid = expert_ids[out_base + k];
					if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts)
						expert_weights[out_base + k] *= per_expert_scale[eid];
				}
			}
		}
	}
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
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	__shared__ float sh_red[32];
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	float g = 1.0f;

	if (has_gate != 0u) {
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
		g = sh_red[0];
	}

	for (uint32_t i = tid; i < d_model; i += tg_size)
		moe_out[base + i] = fmaf(g, shexp_out[base + i], moe_out[base + i]);
}

extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add_residual(const float *x_norm,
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
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	__shared__ float sh_red[32];
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	float g = 1.0f;

	if (has_gate != 0u) {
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
		g = sh_red[0];
	}

	for (uint32_t i = tid; i < d_model; i += tg_size)
		hidden[base + i] += fmaf(g, shexp_out[base + i], moe_out[base + i]);
}

extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add_residual_rmsnorm(float       *x_norm,
											  const float *gate_w,
											  const float *shexp_out,
											  const float *moe_out,
											  float       *hidden,
											  const float *next_norm_w,
											  uint32_t     n_tokens,
											  uint32_t     d_model,
											  uint32_t     has_gate,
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

	__shared__ float sh_red[32];
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	float g = 1.0f;

	if (has_gate != 0u) {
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
		g = sh_red[0];
	}

	float ss = 0.0f;
	for (uint32_t i = tid; i < d_model; i += tg_size) {
		const float h = hidden[base + i] + fmaf(g, shexp_out[base + i], moe_out[base + i]);
		hidden[base + i] = h;
		ss = fmaf(h, h, ss);
	}
	ss = wave32_sum(ss);
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_red[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_red[0] = rsqrtf(val / static_cast<float>(d_model) + eps);
	}
	__syncthreads();

	const float inv = sh_red[0];
	for (uint32_t i = tid; i < d_model; i += tg_size)
		x_norm[base + i] = hidden[base + i] * inv * next_norm_w[i];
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
#ifdef __CUDACC__
	return atomicAdd_block(lds_addr, v);
#else
	return __hip_atomic_fetch_add(lds_addr, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#endif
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

/*
 * moe_scatter_sorted_weights: sorted_weights[tok_slot_to_sorted[s]] = expert_weights[s].
 * Grid: (ceil(n_slots / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_scatter_sorted_weights(
	const uint32_t *tok_slot_to_sorted,
	const float    *expert_weights,
	float          *sorted_weights,
	uint32_t        n_slots)
{
	const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
	if (s >= n_slots)
		return;
	const uint32_t pos = tok_slot_to_sorted[s];
	if (pos != MOE_INVALID_SORTED_IDX)
		sorted_weights[pos] = expert_weights[s];
}

/*
 * moe_scale_x_slots: scaled_x[s, i] = x[s / top_k, i] * weights[s] for s < n_tokens * top_k.
 *   Grid: (ceil(n_tokens * top_k * d_model / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_scale_x_slots(const float *x,
								     const float *weights,
								     float       *scaled_x,
								     uint32_t     n_tokens,
								     uint32_t     d_model,
								     uint32_t     top_k)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) *
			       static_cast<uint64_t>(d_model);
	if (gid >= total)
		return;
	const uint64_t s = gid / d_model;
	const uint32_t i = static_cast<uint32_t>(gid - s * d_model);
	const uint64_t t = s / top_k;
	scaled_x[gid] = x[t * d_model + i] * weights[s];
}

/*
 * moe_sum_slots: out[t, i] = sum_{k = 0 .. top_k - 1} slot_out[(t * top_k + k) * d_model + i].
 *   Grid: (ceil(n_tokens * d_model / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_sum_slots(const float *slot_out,
								 float       *out,
								 uint32_t     n_tokens,
								 uint32_t     d_model,
								 uint32_t     top_k)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(d_model);
	if (gid >= total)
		return;
	const uint64_t t = gid / d_model;
	const uint32_t i = static_cast<uint32_t>(gid - t * d_model);
	float acc = 0.0f;
	for (uint32_t k = 0u; k < top_k; k++)
		acc += slot_out[(t * top_k + k) * d_model + i];
	out[gid] = acc;
}

/*
 * moe_scale_rows: rows[r, i] *= weights[r] for r < active_rows, where active_rows is
 * (expert_offsets != nullptr) ? expert_offsets[n_local] : n_rows.
 *   Grid: (ceil(n_rows * row_dim / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_scale_rows(float          *rows,
								  const float    *weights,
								  const uint32_t *expert_offsets,
								  uint32_t        n_local,
								  uint32_t        n_rows,
								  uint32_t        row_dim)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint32_t active_rows = (expert_offsets != nullptr) ? expert_offsets[n_local] : n_rows;
	const uint64_t total = static_cast<uint64_t>(active_rows) * static_cast<uint64_t>(row_dim);
	if (gid >= total)
		return;
	const uint32_t r = static_cast<uint32_t>(gid / row_dim);
	rows[gid] *= weights[r];
}

/*
 * moe_combine_i32_to_f32: converts L3-resident fixed-point int32 accumulator acc_vram[t, col]
 * into out[t, col], adds the rare overflow-log entries of that column (int64 fixed-point spills and
 * unscaled floats for NaN / +-Inf / out-of-range values, which propagate to out) and zeroes acc_vram
 * in place for the next layer. If more than kHipMoeOvfCap spills were requested the log is incomplete and every
 * output of the combine is NaN. ovf_count is reset by moe_reset_ovf_count once every block has read it.
 * The int64 spills sum exactly in any order; the float entries are summed in double, which keeps the
 * result independent of the (atomic-claim) slot order for all but extreme magnitude spreads.
 * Grid: (ceil(d_model / 256), n_tokens, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_combine_i32_to_f32(
	int32_t              *acc_vram,
	const HipMoeOvfEntry *ovf_log,
	uint32_t             *ovf_count,
	float                *out,
	uint32_t              n_tokens,
	uint32_t              d_model)
{
	const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t t   = blockIdx.y;
	if (col >= d_model || t >= n_tokens)
		return;

	const uint32_t off      = t * d_model + col;
	int64_t        sum      = static_cast<int64_t>(acc_vram[off]);
	double         fp_extra = 0.0;
	acc_vram[off]           = 0;

	const uint32_t n_ovf = ovf_count[0];
	if (__builtin_expect(n_ovf != 0u, 0)) {
		/* Spills past the cap were dropped by hip_moe_acc_add_i32_agent: poison the whole combine rather than emit finite garbage. */
		if (n_ovf > kHipMoeOvfCap) {
			out[off] = __int_as_float(0x7fc00000);
			return;
		}
		for (uint32_t i = 0u; i < n_ovf; i++) {
			if (ovf_log[i].off == off) {
				sum      += ovf_log[i].val;
				fp_extra += static_cast<double>(ovf_log[i].fp_val);
			}
		}
	}
	out[off] = static_cast<float>(static_cast<double>(sum) * kHipMoeAccInv + fp_extra);
}

/* Reset ovf_count[0] = 0 after moe_combine_i32_to_f32 finishes reading it across all blocks. */
extern "C" __global__ __launch_bounds__(32) void moe_reset_ovf_count(uint32_t *ovf_count)
{
	if (threadIdx.x == 0u && blockIdx.x == 0u)
		ovf_count[0] = 0u;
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

static __device__ __forceinline__ void qsa_write_raw_k_impl(const float *k_idx,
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

extern "C" __global__ __launch_bounds__(256) void qsa_write_raw_k(const float *k_idx,
					   float       *idx_k_raw,
					   uint32_t     n_tokens,
					   uint32_t     idx_dim,
					   uint32_t     pos)
{
	qsa_write_raw_k_impl(k_idx, idx_k_raw, n_tokens, idx_dim, pos);
}

extern "C" __global__ __launch_bounds__(256) void qsa_write_raw_k_ind(const float    *k_idx,
					       float          *idx_k_raw,
					       const uint32_t *d_step_args,
					       uint32_t        n_tokens,
					       uint32_t        idx_dim)
{
	qsa_write_raw_k_impl(k_idx, idx_k_raw, n_tokens, idx_dim, d_step_args[DECODE_STEP_ARG_POS]);
}

/*
 * qsa_pool_keys:
 *   Grid: (n_blocks, 1, 1), Block: (128, 1, 1)
 *   Dynamic shared memory: idx_dim * sizeof(float)
 */
static __device__ __forceinline__ void qsa_pool_keys_impl(const float *idx_k_raw,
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
	qsa_pool_keys_impl(idx_k_raw, k_norm_w, idx_k_pool, b_start, n_blocks, kpool,
			   idx_dim, idx_rdim, has_norm, eps, rope_theta);
}

/*
 * qsa_pool_keys_ind:
 *   Single-token HIP Graph decode replay wrapper (Grid: (1, 1, 1)). Pools the newly completed
 *   block pos / kpool on the 1-in-kpool step where (pos + 1) % kpool == 0; no-op otherwise.
 */
extern "C" __global__ __launch_bounds__(256) void qsa_pool_keys_ind(const float    *idx_k_raw,
					     const float    *k_norm_w,
					     float          *idx_k_pool,
					     const uint32_t *d_step_args,
					     uint32_t        kpool,
					     uint32_t        idx_dim,
					     uint32_t        idx_rdim,
					     uint32_t        has_norm,
					     float           eps,
					     float           rope_theta)
{
	const uint32_t pos = d_step_args[DECODE_STEP_ARG_POS];
	if (kpool == 0u || ((pos + 1u) % kpool) != 0u)
		return;
	qsa_pool_keys_impl(idx_k_raw, k_norm_w, idx_k_pool, pos / kpool, 1u, kpool,
			   idx_dim, idx_rdim, has_norm, eps, rope_theta);
}

/*
 * qsa_select_blocks:
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
static __device__ __forceinline__ void qsa_select_blocks_impl(const float *q_idx,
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
	uint32_t *dst = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_select_blocks);
	if (k_sel == 0u) {
		if (tid == 0u)
			sel_counts[t] = 0u;
		return;
	}
	if (k_sel == n_full_blocks) {
		for (uint32_t b = tid; b < n_full_blocks; b += tg_size)
			dst[b] = b;
		if (tid == 0u)
			sel_counts[t] = k_sel;
		return;
	}

	float       *sc_row = scores_buf + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_blocks);
	const float *qt     = q_idx + static_cast<uint64_t>(t) * static_cast<uint64_t>(idx_n_heads) *
			      static_cast<uint64_t>(idx_dim);

	/* 1. Compute block scores in parallel */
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
		const float sc = s_sum * scale;
		sc_row[b] = (sc == 0.0f) ? 0.0f : sc;
	}
	__syncthreads();

	/* 2. 4-pass 256-bin LDS radix select of the k_sel-th largest score */
	__shared__ uint32_t sh_hist[CINDER_SELECT_RADIX_BINS];
	__shared__ uint32_t sh_warp_tot[8];
	__shared__ uint32_t sh_pick[2];
	uint32_t prefix = 0u;
	uint32_t mask   = 0u;
	uint32_t k_rem  = k_sel;
	for (uint32_t pass = 0u; pass < 4u; pass++) {
		const uint32_t shift = 24u - 8u * pass;
		for (uint32_t i = tid; i < CINDER_SELECT_RADIX_BINS; i += tg_size)
			sh_hist[i] = 0u;
		__syncthreads();
		for (uint32_t b = tid; b < n_full_blocks; b += tg_size) {
			const uint32_t key = cinder_ordered_float_key(sc_row[b]);
			if ((key & mask) == prefix)
				atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
		}
		__syncthreads();
		if (tid == 0u) {
			uint32_t cum = 0u;
			uint32_t dig = 0u;
			for (int dg = static_cast<int>(CINDER_SELECT_RADIX_BINS) - 1; dg >= 0; dg--) {
				const uint32_t c = sh_hist[dg];
				if (cum + c >= k_rem) {
					dig = static_cast<uint32_t>(dg);
					break;
				}
				cum += c;
			}
			sh_pick[0] = dig;
			sh_pick[1] = k_rem - cum;
		}
		__syncthreads();
		prefix |= sh_pick[0] << shift;
		mask   |= 0xFFu << shift;
		k_rem   = sh_pick[1];
	}

	/* 3. Ascending-order compaction via wave32 ballot + 8-warp LDS scan (4 barriers/chunk) */
	const uint32_t wave    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_waves = tg_size >> 5;
	uint32_t eq_before  = 0u;
	uint32_t sel_before = 0u;
	for (uint32_t base = 0u; base < n_full_blocks; base += tg_size) {
		const uint32_t b     = base + tid;
		const bool     valid = b < n_full_blocks;
		const uint32_t key   = valid ? cinder_ordered_float_key(sc_row[b]) : 0u;
		const bool     is_gt = valid && key > prefix;
		const bool     is_eq = valid && key == prefix;

		uint32_t       eq_total = 0u;
		const uint32_t eq_ex    = cinder_tg_excl_scan_bit(is_eq, sh_warp_tot, wave, lane, n_waves, eq_total);

		const bool     take      = is_gt || (is_eq && (eq_before + eq_ex) < k_rem);
		uint32_t       sel_total = 0u;
		const uint32_t sel_ex    = cinder_tg_excl_scan_bit(take, sh_warp_tot, wave, lane, n_waves, sel_total);

		if (take)
			dst[sel_before + sel_ex] = b;
		eq_before  += eq_total;
		sel_before += sel_total;
	}
	if (tid == 0u)
		sel_counts[t] = k_sel;
}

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
	qsa_select_blocks_impl(q_idx, idx_k_pool, scores_buf, sel_blocks, sel_counts,
			       n_tokens, pos, idx_n_heads, idx_dim, kpool,
			       top_k_tok, n_select_blocks, max_blocks, scale);
}

extern "C" __global__ __launch_bounds__(256) void qsa_select_blocks_ind(const float    *q_idx,
						 const float    *idx_k_pool,
						 float          *scores_buf,
						 uint32_t       *sel_blocks,
						 uint32_t       *sel_counts,
						 const uint32_t *d_step_args,
						 uint32_t        n_tokens,
						 uint32_t        idx_n_heads,
						 uint32_t        idx_dim,
						 uint32_t        kpool,
						 uint32_t        top_k_tok,
						 uint32_t        n_select_blocks,
						 uint32_t        max_blocks,
						 float           scale)
{
	qsa_select_blocks_impl(q_idx, idx_k_pool, scores_buf, sel_blocks, sel_counts,
			       n_tokens, d_step_args[DECODE_STEP_ARG_POS], idx_n_heads, idx_dim, kpool,
			       top_k_tok, n_select_blocks, max_blocks, scale);
}

/* Map logical attended index u into its physical KV sequence position s. */
static __device__ __forceinline__ uint32_t qsa_sparse_token_pos(uint32_t        u,
								bool            is_dense,
								uint32_t        sel_toks,
								uint32_t        tail_start,
								const uint32_t *my_blocks,
								uint32_t        kpool,
								bool            kpool_pow2,
								uint32_t        kpool_shift,
								uint32_t        kpool_mask)
{
	if (is_dense)
		return u;
	if (u < sel_toks) {
		const uint32_t b = kpool_pow2 ? (u >> kpool_shift) : (u / kpool);
		const uint32_t r = kpool_pow2 ? (u & kpool_mask) : (u % kpool);
		return (kpool_pow2 ? (my_blocks[b] << kpool_shift) : (my_blocks[b] * kpool)) + r;
	}
	return tail_start + (u - sel_toks);
}

/*
 * Shared sparse-GQA online-softmax accumulator over attended positions [u0, u1).
 * Keeps Q and O in VGPRs for head_dim <= 256 (zero LDS traffic per token)
 * and avoids integer division when kpool is a power of two.
 */
static __device__ __forceinline__ void gqa_sparse_range_accum(const float    *qh,
							      const uint8_t  *k_pool,
							      const uint8_t  *v_pool,
							      const uint32_t *my_blocks,
							      const uint32_t *slot_bt,
							      float          *sh_o,
							      float          *sh_m,
							      float          *sh_l,
							      bool            is_dense,
							      uint32_t        kpool,
							      uint32_t        sel_toks,
							      uint32_t        tail_start,
							      uint32_t        u0,
							      uint32_t        u1,
							      uint32_t        kvh,
							      uint32_t        n_kv_heads,
							      uint32_t        hd,
							      uint32_t        kv_type_k,
							      uint32_t        kv_type_v,
							      uint32_t        k_row_bytes,
							      uint32_t        v_row_bytes,
							      float           scale,
							      uint32_t        warp,
							      uint32_t        lane,
							      uint32_t        n_warps)
{
	const bool     kpool_pow2  = (kpool > 0u) && ((kpool & (kpool - 1u)) == 0u);
	const uint32_t kpool_shift = kpool_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int>(kpool)) - 1) : 0u;
	const uint32_t kpool_mask  = kpool - 1u;

	float *my_o = sh_o + warp * hd;
	float  m_sg = -INFINITY;
	float  l_sg = 0.0f;

	if (hd <= 256u) {
		const uint32_t n_vec     = (hd + 31u) >> 5;
		const bool     aligned32 = ((hd & 31u) == 0u);
		float q_reg[8];
		float o_reg[8];
		for (uint32_t j = 0u; j < n_vec; j++) {
			const uint32_t idx = lane + (j << 5);
			q_reg[j] = (aligned32 || idx < hd) ? qh[idx] : 0.0f;
			o_reg[j] = 0.0f;
		}
		if (kv_type_is_rotated(kv_type_k) && aligned32) {
			for (uint32_t j = 0u; j < n_vec; j++)
				q_reg[j] = kv_rht32_forward_wave(q_reg[j], lane);
		}
		const bool f16_k = (kv_type_k == KV_TYPE_F16);
		const bool f16_v = (kv_type_v == KV_TYPE_F16);

		for (uint32_t u = u0 + warp; u < u1; u += n_warps) {
			const uint32_t s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
								kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint32_t phys       = slot_bt[s >> KV_BLOCK_SHIFT];
			const uint32_t off_in_blk = s & (KV_BLOCK_SIZE - 1u);
			const uint8_t *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			const uint8_t *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			if (f16_k) {
				const gpu_f16 *kh = reinterpret_cast<const gpu_f16 *>(ks);
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fmaf(q_reg[j], gpu_f16_to_f32(kh[idx]), d_acc);
				}
			} else {
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fmaf(q_reg[j], kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
			}
			const float sc = warp_sum_32(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			if (f16_v) {
				const gpu_f16 *vh = reinterpret_cast<const gpu_f16 *>(vs);
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fmaf(w, gpu_f16_to_f32(vh[idx]), o_reg[j] * alpha);
				}
			} else {
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fmaf(w, kv_load_elem(kv_type_v, vs, idx), o_reg[j] * alpha);
				}
			}
		}

		for (uint32_t j = 0u; j < n_vec; j++) {
			const uint32_t idx = lane + (j << 5);
			if (aligned32 || idx < hd)
				my_o[idx] = o_reg[j];
		}
	} else {
		const bool     rot_k = kv_type_is_rotated(kv_type_k) && ((hd & 31u) == 0u);
		const uint32_t n_grp = hd >> 5;
		float          q_rot[16];
		if (rot_k && n_grp <= 16u) {
			for (uint32_t g = 0u; g < n_grp; g++)
				q_rot[g] = kv_rht32_forward_wave(qh[(g << 5) + lane], lane);
		}
		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = 0.0f;

		for (uint32_t u = u0 + warp; u < u1; u += n_warps) {
			const uint32_t s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
								kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint32_t phys       = slot_bt[s >> KV_BLOCK_SHIFT];
			const uint32_t off_in_blk = s & (KV_BLOCK_SIZE - 1u);
			const uint8_t *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			const uint8_t *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			if (rot_k) {
				for (uint32_t g = 0u; g < n_grp; g++) {
					const uint32_t idx = (g << 5) + lane;
					const float    qv  = (n_grp <= 16u) ? q_rot[g]
									    : kv_rht32_forward_wave(qh[idx], lane);
					d_acc = fmaf(qv, kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
			} else {
				for (uint32_t i = lane; i < hd; i += 32u)
					d_acc = fmaf(qh[i], kv_load_elem(kv_type_k, ks, i), d_acc);
			}
			const float sc = warp_sum_32(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint32_t i = lane; i < hd; i += 32u)
				my_o[i] = fmaf(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
		}
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

}

/*
 * gqa_attention_sparse:
 *   Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: 4 * head_dim * sizeof(float)
 */
static __device__ __forceinline__ void gqa_attention_sparse_impl(const float    *q,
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

	extern __shared__ float sh_sparse_o[];

	const uint32_t hd        = head_dim;
	const uint32_t seq_len   = pos + t + 1u;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);

	const uint32_t k_sel         = sel_counts[t];
	const bool     is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t tail_start    = n_full_blocks * kpool;
	const uint32_t tail_len      = seq_len - tail_start;
	const uint32_t sel_toks      = is_dense ? seq_len : (k_sel * kpool);
	const uint32_t total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	const uint32_t *my_blocks    = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_select_blocks);

	__shared__ float sh_m[4];
	__shared__ float sh_l[4];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, slot_bt, sh_sparse_o, sh_m, sh_l,
			       is_dense, kpool, sel_toks, tail_start, 0u, total_attend,
			       kvh, n_kv_heads, hd, kv_type_k, kv_type_v,
			       k_row_bytes, v_row_bytes, scale, warp, lane, n_warps);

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
	const bool rot_v = kv_type_is_rotated(kv_type_v) && ((hd & 31u) == 0u);
	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_sparse_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (rot_v)
			val = kv_rht32_inverse_wave(val, lane);
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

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
	gqa_attention_sparse_impl(q, k_pool, v_pool, block_tables, gate, sel_blocks, sel_counts, out,
				  n_tokens, n_heads, n_kv_heads, head_dim, slot_id, pos,
				  max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
				  has_output_gate, kpool, max_select_blocks, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse_ind(const float    *q,
						    const uint8_t  *k_pool,
						    const uint8_t  *v_pool,
						    const uint32_t *block_tables,
						    const float    *gate,
						    const uint32_t *sel_blocks,
						    const uint32_t *sel_counts,
						    float          *out,
						    const uint32_t *d_step_args,
						    uint32_t        n_tokens,
						    uint32_t        n_heads,
						    uint32_t        n_kv_heads,
						    uint32_t        head_dim,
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
	gqa_attention_sparse_impl(q, k_pool, v_pool, block_tables, gate, sel_blocks, sel_counts, out,
				  n_tokens, n_heads, n_kv_heads, head_dim,
				  d_step_args[DECODE_STEP_ARG_SLOT], d_step_args[DECODE_STEP_ARG_POS],
				  max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
				  has_output_gate, kpool, max_select_blocks, scale);
}

/*
 * gqa_attention_sparse_splitk:
 *   Pass 1 of Split-K sparse GQA decode; pairs with gqa_splitk_reduce.
 *   Grid: (n_heads, n_tokens, n_splits), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: 4 * head_dim * sizeof(float)
 */
static __device__ __forceinline__ void gqa_attention_sparse_splitk_impl(
						const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *splitk_o,
						float          *splitk_ml,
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
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						uint32_t        n_splits,
						float           scale)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_tokens || n_splits == 0u || n_splits > 32u || split >= n_splits)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t seq_len       = pos + t + 1u;
	const uint32_t k_sel         = sel_counts[t];
	const bool     is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t tail_start    = n_full_blocks * kpool;
	const uint32_t tail_len      = seq_len - tail_start;
	const uint32_t sel_toks      = is_dense ? seq_len : (k_sel * kpool);
	const uint32_t total_attend  = is_dense ? seq_len : (sel_toks + tail_len);

	const uint32_t toks_per_split = (total_attend + n_splits - 1u) / n_splits;
	const uint32_t u0             = split * toks_per_split;
	const uint64_t split_idx      = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
					 static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits) +
					static_cast<uint64_t>(split);

	if (u0 >= total_attend) {
		if (tid == 0u) {
			splitk_ml[split_idx * 2ull]       = -INFINITY;
			splitk_ml[split_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t u1        = (u0 + toks_per_split < total_attend) ? (u0 + toks_per_split) : total_attend;
	const uint32_t hd        = head_dim;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);
	const uint32_t *my_blocks = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_select_blocks);

	extern __shared__ float sh_sparse_sk_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, slot_bt, sh_sparse_sk_o, sh_m, sh_l,
			       is_dense, kpool, sel_toks, tail_start, u0, u1,
			       kvh, n_kv_heads, hd, kv_type_k, kv_type_v,
			       k_row_bytes, v_row_bytes, scale, warp, lane, n_warps);

	bool  have_m   = false;
	float m_global = -INFINITY;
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

	if (tid == 0u) {
		splitk_ml[split_idx * 2ull]       = have_m ? m_global : -INFINITY;
		splitk_ml[split_idx * 2ull + 1ull] = l_global;
	}

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	float *o_dst = splitk_o + split_idx * static_cast<uint64_t>(hd);
	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_sparse_sk_o[k * hd + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse_splitk(
						const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *splitk_o,
						float          *splitk_ml,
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
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						uint32_t        n_splits,
						float           scale)
{
	gqa_attention_sparse_splitk_impl(q, k_pool, v_pool, block_tables, sel_blocks, sel_counts,
					 splitk_o, splitk_ml, n_tokens, n_heads, n_kv_heads, head_dim,
					 slot_id, pos, max_blocks_per_slot, kv_type_k, kv_type_v,
					 k_row_bytes, v_row_bytes, kpool, max_select_blocks, n_splits, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse_splitk_ind(
						const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *splitk_o,
						float          *splitk_ml,
						const uint32_t *d_step_args,
						uint32_t        n_tokens,
						uint32_t        n_heads,
						uint32_t        n_kv_heads,
						uint32_t        head_dim,
						uint32_t        max_blocks_per_slot,
						uint32_t        kv_type_k,
						uint32_t        kv_type_v,
						uint32_t        k_row_bytes,
						uint32_t        v_row_bytes,
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						uint32_t        n_splits,
						float           scale)
{
	gqa_attention_sparse_splitk_impl(q, k_pool, v_pool, block_tables, sel_blocks, sel_counts,
					 splitk_o, splitk_ml, n_tokens, n_heads, n_kv_heads, head_dim,
					 d_step_args[DECODE_STEP_ARG_SLOT], d_step_args[DECODE_STEP_ARG_POS],
					 max_blocks_per_slot, kv_type_k, kv_type_v,
					 k_row_bytes, v_row_bytes, kpool, max_select_blocks, n_splits, scale);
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

/*
 * Diagnostic single-warp 16x16x16 Tensor Core / WMMA lane-map probe:
 * computes C[16x16] = A[16x16] * B[16x16]^T (A, B, C row-major FP32).
 * Launch: grid (1, 1, 1), block (32, 1, 1).
 */
extern "C" __global__ __launch_bounds__(32) void wmma_lane_probe_f16(const float *A,
								     const float *B,
								     float       *C)
{
	__shared__ gpu_f16 sh_A[16u * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ gpu_f16 sh_B[16u * WMMA_LDS] __attribute__((aligned(16)));

	const uint32_t lane = threadIdx.x & 31u;
	for (uint32_t idx = lane; idx < 16u * 16u; idx += 32u) {
		const uint32_t r = idx >> 4;
		const uint32_t k = idx & 15u;
		sh_A[r * WMMA_LDS + k] = gpu_f16_from_f32(A[idx]);
		sh_B[r * WMMA_LDS + k] = gpu_f16_from_f32(B[idx]);
	}
	__syncthreads();

	const f16x8 a = wmma_load_a_16x16<f16x8>(sh_A, WMMA_LDS, 0u, 0u, lane);
	const f16x8 b = wmma_load_b_16x16<f16x8>(sh_B, WMMA_LDS, 0u, 0u, lane);
	f32x8       c = wmma_zero_acc();
	c             = wmma_step(a, b, c);
	wmma_store_c_16x16(C, 16u, 0u, 0u, 16u, 16u, nullptr, c, lane);
}

/* -------------------------------------------------------------------------- */
/* HeadScreen: 2-stage exact LM head pruning + compact top-k + 2b drafter     */
/*   All reductions use Wave32 shuffles and LDS (ZERO PCIe / global atomics). */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ uint32_t hs_f32_to_ordered_u32(float f)
{
	const uint32_t u    = __float_as_uint(f);
	const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
	return u ^ mask;
}

__device__ __forceinline__ float hs_ordered_u32_to_f32(uint32_t u)
{
	const uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
	return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ void hs_eval_4b_xnorm(const float    *xm,
						 const uint32_t *codes4,
						 const uint16_t *scales4,
						 uint32_t        V,
						 uint32_t        n_groups,
						 uint32_t        j,
						 bool            active,
						 float          *sh_x,
						 float          *sh_red,
						 float          &out_hat4,
						 float          &out_xnorm)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	float acc4     = 0.0f;
	float xnorm_sq = 0.0f;

	for (uint32_t g = 0u; g < n_groups; g++) {
		const float xv = xm[static_cast<uint64_t>(g) * 128ull + tid];
		sh_x[tid]      = xv;
		xnorm_sq       = fmaf(xv, xv, xnorm_sq);
		__syncthreads();

		if (active) {
			const float sc = f16_bits_to_f32(
				scales4[static_cast<uint64_t>(g) * static_cast<uint64_t>(V) + j]);
			const uint64_t cbase = static_cast<uint64_t>(g) * 16ull;
			float g_acc = 0.0f;
			for (uint32_t u = 0u; u < 16u; u++) {
				const uint32_t word = codes4[(cbase + u) * static_cast<uint64_t>(V) + j];
				const uint32_t kb   = u << 3;
#pragma unroll
				for (uint32_t n = 0u; n < 8u; n++) {
					const float q = static_cast<float>((word >> (n * 4u)) & 0xFu) - 7.5f;
					g_acc         = fmaf(sh_x[kb + n], q, g_acc);
				}
			}
			acc4 = fmaf(sc, g_acc, acc4);
		}
		__syncthreads();
	}

	float xn_w = wave32_sum(xnorm_sq);
	if (lane == 0u)
		sh_red[warp] = xn_w;
	__syncthreads();
	if (warp == 0u) {
		float tot = wave32_sum((lane < 4u) ? sh_red[lane] : 0.0f);
		if (lane == 0u)
			sh_red[4] = sqrtf(tot);
	}
	__syncthreads();
	out_hat4  = acc4;
	out_xnorm = sh_red[4];
}

extern "C" __global__ __launch_bounds__(128) void head_screen_4b(
	const float    *X,
	const uint32_t *codes4,
	const uint16_t *scales4,
	const float    *enorm4,
	float          *bmax,
	float          *bub4,
	uint32_t        V,
	uint32_t        K)
{
	const uint32_t b        = blockIdx.x;
	const uint32_t m        = blockIdx.y;
	const uint32_t tid      = threadIdx.x;
	const uint32_t warp     = tid >> 5;
	const uint32_t lane     = tid & 31u;
	const uint32_t j        = (b << 7) + tid;
	const bool     active   = (j < V);
	const uint32_t n_groups = K >> 7;
	const float   *xm       = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);

	__shared__ float sh_x[128];
	__shared__ float sh_red[8];

	float yhat4 = 0.0f;
	float xnorm = 0.0f;
	hs_eval_4b_xnorm(xm, codes4, scales4, V, n_groups, j, active, sh_x, sh_red, yhat4, xnorm);

	float my_hat = -INFINITY;
	float my_ub  = -INFINITY;
	if (active) {
		my_hat = yhat4;
		my_ub  = yhat4 + ((xnorm > 0.0f) ? xnorm * enorm4[j] : 0.0f) + 1e-5f;
	}

	const float wm = wave32_max(my_hat);
	const float wu = wave32_max(my_ub);
	if (lane == 0u) {
		sh_red[warp]      = wm;
		sh_red[4u + warp] = wu;
	}
	__syncthreads();
	if (warp == 0u) {
		const float gm = wave32_max((lane < 4u) ? sh_red[lane] : -INFINITY);
		const float gu = wave32_max((lane < 4u) ? sh_red[4u + lane] : -INFINITY);
		if (lane == 0u) {
			const uint64_t idx = static_cast<uint64_t>(m) * static_cast<uint64_t>(gridDim.x) + b;
			bmax[idx]          = gm;
			bub4[idx]          = gu;
		}
	}
}

extern "C" __global__ __launch_bounds__(256) void head_screen_mark_topk(
	const float *bmax,
	uint8_t     *hot_flags,
	uint32_t    *hot_block_ids,
	uint32_t    *hot_counts,
	uint32_t     B,
	uint32_t     H)
{
	const uint32_t m       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	uint8_t       *m_flags = hot_flags + static_cast<uint64_t>(m) * static_cast<uint64_t>(B);
	const float   *m_bmax  = bmax + static_cast<uint64_t>(m) * static_cast<uint64_t>(B);
	uint32_t      *m_ids   = hot_block_ids + static_cast<uint64_t>(m) * static_cast<uint64_t>(H);

	for (uint32_t b = tid; b < B; b += blockDim.x)
		m_flags[b] = 0u;
	__syncthreads();

	__shared__ float    sh_v[8];
	__shared__ uint32_t sh_i[8];
	__shared__ uint32_t sh_sel;

	const uint32_t keep        = (H < B) ? H : B;
	uint32_t       valid_count = 0u;
	for (uint32_t iter = 0u; iter < keep; iter++) {
		float    best_v = -INFINITY;
		uint32_t best_b = 0xFFFFFFFFu;
		for (uint32_t b = tid; b < B; b += blockDim.x) {
			if (m_flags[b] == 0u) {
				const float v = m_bmax[b];
				if (v > best_v || (v == best_v && b < best_b)) {
					best_v = v;
					best_b = b;
				}
			}
		}
		wave32_argmax_lowidx(best_v, best_b);
		if (lane == 0u) {
			sh_v[warp] = best_v;
			sh_i[warp] = best_b;
		}
		__syncthreads();

		if (warp == 0u) {
			float    gv = (lane < n_warps) ? sh_v[lane] : -INFINITY;
			uint32_t gi = (lane < n_warps) ? sh_i[lane] : 0xFFFFFFFFu;
			wave32_argmax_lowidx(gv, gi);
			if (lane == 0u) {
				sh_sel = gi;
				if (gi < B) {
					m_flags[gi] = 1u;
					m_ids[iter] = gi;
				}
			}
		}
		__syncthreads();
		/* Every remaining block score is NaN: nothing further is selectable. */
		if (sh_sel >= B)
			break;
		valid_count++;
	}

	if (tid == 0u)
		hot_counts[m] = valid_count;
}

extern "C" __global__ __launch_bounds__(128) void head_screen_refine_2b(
	const float    *X,
	const uint32_t *codes4,
	const uint16_t *scales4,
	const uint32_t *codes2,
	const uint16_t *scales2,
	const float    *enorm6,
	const float    *bub4,
	const uint8_t  *hot_flags,
	const float    *hot_logits,
	const uint32_t *hot_counts,
	uint8_t        *surv_flags,
	uint32_t        V,
	uint32_t        K,
	uint32_t        B,
	uint32_t        H,
	uint32_t        top_k)
{
	const uint32_t b     = blockIdx.x;
	const uint32_t m     = blockIdx.y;
	const uint32_t tid   = threadIdx.x;
	const uint32_t warp  = tid >> 5;
	const uint32_t lane  = tid & 31u;
	const uint64_t b_idx = static_cast<uint64_t>(m) * static_cast<uint64_t>(B) + b;

	if (b >= B)
		return;
	if (hot_flags[b_idx] != 0u) {
		if (tid == 0u)
			surv_flags[b_idx] = 0u;
		return;
	}

	__shared__ float    sh_x[128];
	__shared__ float    sh_red[8];
	__shared__ uint32_t sh_cnt[4];
	__shared__ float    sh_kth;

	const uint32_t n_hot     = hot_counts[m] * 128u;
	const float   *m_hot     = hot_logits + static_cast<uint64_t>(m) * static_cast<uint64_t>(H) * 128ull;

	if (top_k <= 1u) {
		float mx = -INFINITY;
		for (uint32_t i = tid; i < n_hot; i += 128u) {
			const float v = m_hot[i];
			if (v == v && v > mx)
				mx = v;
		}
		const float wm = wave32_max(mx);
		if (lane == 0u)
			sh_red[warp] = wm;
		__syncthreads();
		if (warp == 0u) {
			const float gm = wave32_max((lane < 4u) ? sh_red[lane] : -INFINITY);
			if (lane == 0u)
				sh_kth = gm;
		}
		__syncthreads();
	} else {
		uint32_t local_valid = 0u;
		for (uint32_t i = tid; i < n_hot; i += 128u) {
			const float v = m_hot[i];
			if (v == v && v > -INFINITY)
				local_valid++;
		}
		uint32_t wv = wave32_sum(local_valid);
		if (lane == 0u)
			sh_cnt[warp] = wv;
		__syncthreads();
		if (warp == 0u) {
			uint32_t tv = wave32_sum((lane < 4u) ? sh_cnt[lane] : 0u);
			if (lane == 0u)
				sh_cnt[0] = tv;
		}
		__syncthreads();
		const uint32_t total_valid = sh_cnt[0];

		if (total_valid < top_k) {
			if (tid == 0u)
				sh_kth = -INFINITY;
			__syncthreads();
		} else {
			uint32_t cur = 0u;
			for (int bit = 31; bit >= 0; --bit) {
				const uint32_t cand = cur | (1u << static_cast<uint32_t>(bit));
				uint32_t c = 0u;
				for (uint32_t i = tid; i < n_hot; i += 128u) {
					const float v = m_hot[i];
					if (v == v && v > -INFINITY && hs_f32_to_ordered_u32(v) >= cand)
						c++;
				}
				uint32_t wc = wave32_sum(c);
				if (lane == 0u)
					sh_cnt[warp] = wc;
				__syncthreads();
				if (warp == 0u) {
					uint32_t tc = wave32_sum((lane < 4u) ? sh_cnt[lane] : 0u);
					if (lane == 0u)
						sh_cnt[0] = tc;
				}
				__syncthreads();
				if (sh_cnt[0] >= top_k)
					cur = cand;
			}
			if (tid == 0u)
				sh_kth = hs_ordered_u32_to_f32(cur);
			__syncthreads();
		}
	}

	const float kth_best = sh_kth;
	if (bub4[b_idx] < kth_best) {
		if (tid == 0u)
			surv_flags[b_idx] = 0u;
		return;
	}

	const uint32_t j        = (b << 7) + tid;
	const bool     active   = (j < V);
	const uint32_t n_groups = K >> 7;
	const float   *xm       = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);
	float          acc6     = 0.0f;
	float          xnorm_sq = 0.0f;

	for (uint32_t g = 0u; g < n_groups; g++) {
		const float xv = xm[static_cast<uint64_t>(g) * 128ull + tid];
		sh_x[tid]      = xv;
		xnorm_sq       = fmaf(xv, xv, xnorm_sq);
		__syncthreads();

		if (active) {
			const uint64_t V64 = static_cast<uint64_t>(V);
			const uint64_t g64 = static_cast<uint64_t>(g);
			const float    s4  = f16_bits_to_f32(scales4[g64 * V64 + j]);
			const float    s2  = f16_bits_to_f32(scales2[g64 * V64 + j]);
			const uint64_t c4b = g64 * 16ull;
			const uint64_t c2b = g64 * 8ull;
			float          g4  = 0.0f;
			float          g2  = 0.0f;

			for (uint32_t u = 0u; u < 16u; u++) {
				const uint32_t w4 = codes4[(c4b + u) * V64 + j];
				const uint32_t kb = u << 3;
#pragma unroll
				for (uint32_t n = 0u; n < 8u; n++) {
					const float q = static_cast<float>((w4 >> (n * 4u)) & 0xFu) - 7.5f;
					g4            = fmaf(sh_x[kb + n], q, g4);
				}
			}
			for (uint32_t u = 0u; u < 8u; u++) {
				const uint32_t w2 = codes2[(c2b + u) * V64 + j];
				const uint32_t kb = u << 4;
#pragma unroll
				for (uint32_t n = 0u; n < 16u; n++) {
					const float q = static_cast<float>((w2 >> (n * 2u)) & 0x3u) - 1.5f;
					g2            = fmaf(sh_x[kb + n], q, g2);
				}
			}
			acc6 = fmaf(s4, g4, fmaf(s2, g2, acc6));
		}
		__syncthreads();
	}

	float xn_w = wave32_sum(xnorm_sq);
	if (lane == 0u)
		sh_red[warp] = xn_w;
	__syncthreads();
	if (warp == 0u) {
		float tot = wave32_sum((lane < 4u) ? sh_red[lane] : 0.0f);
		if (lane == 0u)
			sh_red[4] = sqrtf(tot);
	}
	__syncthreads();
	const float xnorm = sh_red[4];

	float my_ub = -INFINITY;
	if (active)
		my_ub = acc6 + ((xnorm > 0.0f) ? xnorm * enorm6[j] : 0.0f) + 1e-5f;

	const float wu = wave32_max(my_ub);
	if (lane == 0u)
		sh_red[warp] = wu;
	__syncthreads();
	if (warp == 0u) {
		const float gu = wave32_max((lane < 4u) ? sh_red[lane] : -INFINITY);
		if (lane == 0u)
			surv_flags[b_idx] = (gu >= kth_best) ? 1u : 0u;
	}
}

template <typename Visitor>
__device__ __forceinline__ void hs_visit_candidates(
	const float    *m_logits,
	const float    *m_hot,
	const uint32_t *m_hot_ids,
	uint32_t        n_hot_blocks,
	const uint8_t  *m_surv_flags,
	uint32_t        V,
	uint32_t        B,
	uint32_t       *sh_act_b,
	uint32_t       *sh_act_cnt,
	Visitor         visit)
{
	const uint32_t tid        = threadIdx.x;
	const uint32_t n_hot_elem = n_hot_blocks * 128u;
	for (uint32_t idx = tid; idx < n_hot_elem; idx += 256u) {
		const uint32_t tok = m_hot_ids[idx >> 7] * 128u + (idx & 127u);
		if (tok < V)
			visit(tok, m_hot[idx]);
	}

	for (uint32_t b0 = 0u; b0 < B; b0 += 128u) {
		if (tid == 0u)
			*sh_act_cnt = 0u;
		__syncthreads();

		if (tid < 128u) {
			const uint32_t b = b0 + tid;
			if (b < B && m_surv_flags[b] != 0u) {
				const uint32_t slot = lds_atomic_add_u32(sh_act_cnt, 1u);
				sh_act_b[slot]      = b;
			}
		}
		__syncthreads();

		const uint32_t act = *sh_act_cnt;
		for (uint32_t p = (tid >> 7); p < act; p += 2u) {
			const uint32_t tok = (sh_act_b[p] << 7) + (tid & 127u);
			if (tok < V)
				visit(tok, m_logits[tok]);
		}
		__syncthreads();
	}
}

extern "C" __global__ __launch_bounds__(256) void head_screen_gather_topk(
	const float    *logits_full,
	const float    *hot_logits,
	const uint32_t *hot_block_ids,
	const uint32_t *hot_counts,
	const uint8_t  *surv_flags,
	uint32_t       *out_rows_u32,
	uint32_t        V,
	uint32_t        B,
	uint32_t        H,
	uint32_t        top_k)
{
	const uint32_t m       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = 8u;

	/* Matches CompactLogitRow: count (1 u32) + ids[256] (256 u32) + logits[256] (256 u32). */
	constexpr uint32_t kRowStrideU32 = 1u + 256u + 256u;
	uint32_t          *dst_u32       = out_rows_u32 + static_cast<uint64_t>(m) * kRowStrideU32;
	int32_t           *dst_ids       = reinterpret_cast<int32_t *>(dst_u32 + 1u);
	float             *dst_logits    = reinterpret_cast<float *>(dst_u32 + 1u + 256u);

	const float    *m_logits     = logits_full + static_cast<uint64_t>(m) * static_cast<uint64_t>(V);
	const float    *m_hot        = hot_logits + static_cast<uint64_t>(m) * static_cast<uint64_t>(H) * 128ull;
	const uint32_t *m_hot_ids    = hot_block_ids + static_cast<uint64_t>(m) * static_cast<uint64_t>(H);
	const uint32_t  n_hot_blocks = hot_counts[m];
	const uint8_t  *m_surv_flags = surv_flags + static_cast<uint64_t>(m) * static_cast<uint64_t>(B);

	__shared__ uint32_t sh_act_b[128];
	__shared__ uint32_t sh_act_cnt;
	__shared__ float    sh_wmax[8];
	__shared__ uint32_t sh_widx[8];
	__shared__ uint32_t sh_u32[8];
	__shared__ int32_t  sh_ids[256];
	__shared__ float    sh_vals[256];
	__shared__ uint32_t sh_cnt;

	if (top_k <= 1u) {
		float    best_v = -INFINITY;
		uint32_t best_t = 0xFFFFFFFFu;
		hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
				    V, B, sh_act_b, &sh_act_cnt,
				    [&](uint32_t tok, float v) {
					    if (v == v && (v > best_v || (v == best_v && tok < best_t))) {
						    best_v = v;
						    best_t = tok;
					    }
				    });
		wave32_argmax_lowidx(best_v, best_t);
		if (lane == 0u) {
			sh_wmax[warp] = best_v;
			sh_widx[warp] = best_t;
		}
		__syncthreads();
		if (warp == 0u) {
			float    gv = (lane < n_warps) ? sh_wmax[lane] : -INFINITY;
			uint32_t gt = (lane < n_warps) ? sh_widx[lane] : 0xFFFFFFFFu;
			wave32_argmax_lowidx(gv, gt);
			if (lane == 0u) {
				sh_vals[0] = (gt < V) ? gv : -INFINITY;
				sh_ids[0]  = (gt < V) ? static_cast<int32_t>(gt) : -1;
				sh_cnt     = (gt < V) ? 1u : 0u;
			}
		}
		__syncthreads();
		const uint32_t keep = sh_cnt;
		if (tid == 0u)
			dst_u32[0] = keep;
		dst_ids[tid]    = (tid < keep) ? sh_ids[tid] : -1;
		dst_logits[tid] = (tid < keep) ? sh_vals[tid] : -INFINITY;
		return;
	}

	const uint32_t want_k = (top_k < 256u) ? top_k : 256u;
	uint32_t local_valid = 0u;
	hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    V, B, sh_act_b, &sh_act_cnt,
			    [&](uint32_t /*tok*/, float v) {
				    if (v == v)
					    local_valid++;
			    });
	uint32_t wv = wave32_sum(local_valid);
	if (lane == 0u)
		sh_u32[warp] = wv;
	__syncthreads();
	if (warp == 0u) {
		uint32_t tv = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
		if (lane == 0u)
			sh_cnt = tv;
	}
	__syncthreads();
	const uint32_t total_valid = sh_cnt;
	const uint32_t keep        = (want_k < total_valid) ? want_k : total_valid;

	if (keep == 0u) {
		if (tid == 0u)
			dst_u32[0] = 0u;
		dst_ids[tid]    = -1;
		dst_logits[tid] = -INFINITY;
		return;
	}

	uint32_t cur = 0u;
	for (int bit = 31; bit >= 0; --bit) {
		const uint32_t cand = cur | (1u << static_cast<uint32_t>(bit));
		uint32_t       c    = 0u;
		hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
				    V, B, sh_act_b, &sh_act_cnt,
				    [&](uint32_t /*tok*/, float v) {
					    if (v == v && hs_f32_to_ordered_u32(v) >= cand)
						    c++;
				    });
		uint32_t wc = wave32_sum(c);
		if (lane == 0u)
			sh_u32[warp] = wc;
		__syncthreads();
		if (warp == 0u) {
			uint32_t tc = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
			if (lane == 0u)
				sh_cnt = tc;
		}
		__syncthreads();
		if (sh_cnt >= keep)
			cur = cand;
	}
	const float kth_val = hs_ordered_u32_to_f32(cur);

	uint32_t l_gt = 0u;
	uint32_t l_eq = 0u;
	hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    V, B, sh_act_b, &sh_act_cnt,
			    [&](uint32_t /*tok*/, float v) {
				    /* Branchless: the if/else-if form is merged into a select between &l_gt and &l_eq, which spills both to scratch. */
				    l_gt += static_cast<uint32_t>(v > kth_val);
				    l_eq += static_cast<uint32_t>(v == kth_val);
			    });
	{
		uint32_t wg = wave32_sum(l_gt);
		uint32_t we = wave32_sum(l_eq);
		if (lane == 0u) {
			sh_widx[warp] = wg;
			sh_u32[warp]  = we;
		}
		__syncthreads();
		if (warp == 0u) {
			uint32_t tg = wave32_sum((lane < n_warps) ? sh_widx[lane] : 0u);
			uint32_t te = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
			if (lane == 0u) {
				sh_widx[0] = tg;
				sh_u32[0]  = te;
			}
		}
		__syncthreads();
	}
	const uint32_t gt_total = sh_widx[0];
	const uint32_t eq_total = sh_u32[0];
	const uint32_t eq_quota = (keep > gt_total) ? (keep - gt_total) : 0u;

	uint32_t eq_max_id = V;
	if (eq_total > eq_quota) {
		uint32_t lo = 0u;
		uint32_t hi = V;
		for (uint32_t step = 0u; step < 24u && lo < hi; step++) {
			const uint32_t mid = lo + ((hi - lo) >> 1);
			uint32_t c_le = 0u;
			hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
					    V, B, sh_act_b, &sh_act_cnt,
					    [&](uint32_t tok, float v) {
						    if (v == v && v == kth_val && tok <= mid)
							    c_le++;
					    });
			uint32_t wc = wave32_sum(c_le);
			if (lane == 0u)
				sh_u32[warp] = wc;
			__syncthreads();
			if (warp == 0u) {
				uint32_t tc = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
				if (lane == 0u)
					sh_cnt = tc;
			}
			__syncthreads();
			if (sh_cnt >= eq_quota)
				hi = mid;
			else
				lo = mid + 1u;
		}
		eq_max_id = lo;
	}

	sh_ids[tid]  = 0x7FFFFFFF;
	sh_vals[tid] = -INFINITY;
	if (tid == 0u)
		sh_cnt = 0u;
	__syncthreads();

	hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    V, B, sh_act_b, &sh_act_cnt,
			    [&](uint32_t tok, float v) {
				    if (v == v && (v > kth_val ||
						   (v == kth_val && eq_quota > 0u && tok <= eq_max_id))) {
					    const uint32_t pos = lds_atomic_add_u32(&sh_cnt, 1u);
					    if (pos < 256u) {
						    sh_ids[pos]  = static_cast<int32_t>(tok);
						    sh_vals[pos] = v;
					    }
				    }
			    });
	__syncthreads();

	for (uint32_t k = 2u; k <= 256u; k <<= 1) {
		for (uint32_t j = (k >> 1); j > 0u; j >>= 1) {
			const uint32_t ixj = tid ^ j;
			if (ixj > tid) {
				const float   va = sh_vals[tid];
				const int32_t ia = sh_ids[tid];
				const float   vb = sh_vals[ixj];
				const int32_t ib = sh_ids[ixj];
				const bool a_better = (va > vb) ||
						      (va == vb &&
						       static_cast<uint32_t>(ia) < static_cast<uint32_t>(ib));
				const bool want_a_first = ((tid & k) == 0u);
				if (want_a_first ? !a_better : a_better) {
					sh_vals[tid] = vb;
					sh_ids[tid]  = ib;
					sh_vals[ixj] = va;
					sh_ids[ixj]  = ia;
				}
			}
			__syncthreads();
		}
	}

	if (tid == 0u)
		dst_u32[0] = keep;
	dst_ids[tid]    = (tid < keep) ? sh_ids[tid] : -1;
	dst_logits[tid] = (tid < keep) ? sh_vals[tid] : -INFINITY;
}

extern "C" __global__ __launch_bounds__(128) void head_screen_draft_2b(
	const float    *X,
	const uint32_t *codes2,
	const uint16_t *scales2,
	float          *logits_out,
	uint32_t        V,
	uint32_t        K)
{
	const uint32_t b        = blockIdx.x;
	const uint32_t m        = blockIdx.y;
	const uint32_t tid      = threadIdx.x;
	const uint32_t j        = (b << 7) + tid;
	const bool     active   = (j < V);
	const uint32_t n_groups = K >> 7;
	const float   *xm       = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);

	__shared__ float sh_x[128];
	float            acc2 = 0.0f;

	for (uint32_t g = 0u; g < n_groups; g++) {
		sh_x[tid] = xm[static_cast<uint64_t>(g) * 128ull + tid];
		__syncthreads();

		if (active) {
			const uint64_t V64 = static_cast<uint64_t>(V);
			const uint64_t g64 = static_cast<uint64_t>(g);
			const float    s2  = f16_bits_to_f32(scales2[g64 * V64 + j]);
			const uint64_t c2b = g64 * 8ull;
			float          g2  = 0.0f;
			for (uint32_t u = 0u; u < 8u; u++) {
				const uint32_t w2 = codes2[(c2b + u) * V64 + j];
				const uint32_t kb = u << 4;
#pragma unroll
				for (uint32_t n = 0u; n < 16u; n++) {
					const float q = static_cast<float>((w2 >> (n * 2u)) & 0x3u) - 1.5f;
					g2            = fmaf(sh_x[kb + n], q, g2);
				}
			}
			acc2 = fmaf(s2, g2, acc2);
		}
		__syncthreads();
	}

	if (active)
		logits_out[static_cast<uint64_t>(m) * static_cast<uint64_t>(V) + j] = acc2;
}

/* -------------------------------------------------------------------------- */
/* DFlash2 block-diffusion drafter (CPU reference: engine/dflash2_model.cpp)   */
/*                                                                            */
/*   dflash2_capture_tap       one d_model-wide row block (a target layer's    */
/*                             residual, or an mHC trunk's hc_attn readout)    */
/*                             -> one tap column block of the                  */
/*                             [n_tokens, n_taps * d] tap staging buffer       */
/*   dflash2_head_norm_rope    per-head optional RMSNorm + NeoX RoPE (Q, K)    */
/*   dflash2_ring_store        scatter context K / V rows into the KV ring     */
/*   dflash2_causal_conv       one side of the linear DFlashGroupedConv        */
/*   dflash2_sw_gqa_attn       sliding-window GQA over the ring plus the       */
/*                             draft block (bidirectional, or rows [0, b])     */
/*   dflash2_selector_topk     per-position top-K of the raw backbone logits   */
/*   dflash2_selector_greedy   anchor-seeded greedy bilinear candidate walk    */
/*                                                                            */
/* Wave32 reductions only, no atomics. The host (HipBackend::load_dflash2_     */
/* drafter) rejects checkpoints beyond the compile-time limits below.          */
/* -------------------------------------------------------------------------- */

constexpr uint32_t kDflash2MaxTopK = 32u;

/*
 * Tap column block of one target layer: taps[t][col_offset + c] = hidden[t][c] for a d_model-wide [n_tokens, d_model] source.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_capture_tap(const float *hidden,
								      float       *taps,
								      uint32_t     n_tokens,
								      uint32_t     d_model,
								      uint32_t     row_stride,
								      uint32_t     col_offset)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * d_model;
	if (gid >= total)
		return;
	const uint64_t t = gid / d_model;
	const uint64_t c = gid - t * d_model;
	taps[t * row_stride + col_offset + c] = hidden[gid];
}

/*
 * x[row][head][:] = rope_neox(rmsnorm(x[row][head][:], norm_w), pos0 + row), in place.
 * norm_w may be null (no per-head norm). Grid: (n_heads, n_rows, 1), Block: (128, 1, 1); head_dim <= 256, even.
 */
extern "C" __global__ __launch_bounds__(128) void dflash2_head_norm_rope(float       *x,
									  const float *norm_w,
									  uint32_t     n_heads,
									  uint32_t     head_dim,
									  float        eps,
									  uint32_t     pos0,
									  float        rope_theta)
{
	const uint32_t head    = blockIdx.x;
	const uint32_t row     = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	float *v = x + (static_cast<uint64_t>(row) * n_heads + head) * head_dim;

	__shared__ float sh_v[256];
	__shared__ float sh_red[4];

	float ss = 0.0f;
	for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
		const float e = v[i];
		sh_v[i]       = e;
		ss            = fmaf(e, e, ss);
	}
	if (norm_w) {
		ss = wave32_sum(ss);
		if (lane == 0u)
			sh_red[warp] = ss;
		__syncthreads();
		float total = 0.0f;
		for (uint32_t w = 0u; w < n_warps; w++)
			total += sh_red[w];
		const float inv = 1.0f / sqrtf(total / static_cast<float>(head_dim) + eps);
		for (uint32_t i = tid; i < head_dim; i += blockDim.x)
			sh_v[i] = sh_v[i] * inv * norm_w[i];
	}
	__syncthreads();

	const uint32_t half = head_dim >> 1;
	const float    fpos = static_cast<float>(pos0 + row);
	for (uint32_t i = tid; i < half; i += blockDim.x) {
		const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
		const float ang  = fpos * freq;
		const float c    = cosf(ang);
		const float s    = sinf(ang);
		const float x0   = sh_v[i];
		const float x1   = sh_v[i + half];
		v[i]             = x0 * c - x1 * s;
		v[i + half]      = x0 * s + x1 * c;
	}
}

/* Scatter n_rows K / V rows (already RoPE'd) into the ring: absolute position p lives in slot p % kv_cap. */
extern "C" __global__ __launch_bounds__(256) void dflash2_ring_store(const float *k_src,
								     const float *v_src,
								     float       *ring_k,
								     float       *ring_v,
								     uint32_t     n_rows,
								     uint32_t     kv_dim,
								     uint32_t     first_pos,
								     uint32_t     kv_cap)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * kv_dim;
	if (gid >= total)
		return;
	const uint32_t row  = static_cast<uint32_t>(gid / kv_dim);
	const uint32_t col  = static_cast<uint32_t>(gid - static_cast<uint64_t>(row) * kv_dim);
	const uint64_t slot = static_cast<uint64_t>((first_pos + row) % kv_cap);
	const uint64_t dst  = slot * kv_dim + col;
	ring_k[dst]         = k_src[gid];
	ring_v[dst]         = v_src[gid];
}

/*
 * One side of the linear DFlashGroupedConv of the draft block rows (dflash2_conv_apply in dflash2_model.cpp):
 *   out[t][c] = sum_{k = 0 .. min(taps - 1, t)} (base[side][k][c] + coeffs[t][side][k][c / group_size]) * src[t - k][c]
 * coeffs is the [block_rows, 2 * taps * n_groups] projection of the sublayer input (layout [side][tap][group] per
 * row), base the [2, taps, hidden] F32 base kernel; side 0 filters the sublayer input, side 1 its output. Taps never
 * cross the block start. Grid: (ceil(hidden / 256), block_rows, 1), Block: (256, 1, 1). Out-of-place: src != out.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_causal_conv(const float *src,
								      const float *coeffs,
								      const float *base,
								      float       *out,
								      uint32_t     hidden,
								      uint32_t     group_size,
								      uint32_t     taps,
								      uint32_t     side)
{
	const uint32_t t = blockIdx.y;
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= hidden)
		return;
	const uint64_t n_groups = (static_cast<uint64_t>(hidden) + group_size - 1u) / group_size;
	const uint64_t g        = c / group_size;
	const float   *cf       = coeffs + static_cast<uint64_t>(t) * 2ull * taps * n_groups +
				  static_cast<uint64_t>(side) * taps * n_groups + g;
	const float   *bs       = base + static_cast<uint64_t>(side) * taps * hidden + c;

	float acc = 0.0f;
	for (uint32_t k = 0u; k < taps && k <= t; k++) {
		const float kernel = bs[static_cast<uint64_t>(k) * hidden] + cf[static_cast<uint64_t>(k) * n_groups];
		acc                = fmaf(kernel, src[static_cast<uint64_t>(t - k) * hidden + c], acc);
	}
	out[static_cast<uint64_t>(t) * hidden + c] = acc;
}

/*
 * Sliding-window GQA of one draft-block row b and head: keys are the ring rows of absolute positions
 * [win_start, win_start + win_len) followed by the block rows (not cached): all block_rows of them (bidirectional) or,
 * with is_causal != 0, only the rows [0, b]. Grid: (n_head, block_rows, 1), Block: (256, 1, 1); head_dim <= 256,
 * Dynamic shared memory holds (win_len + block_rows) floats for the attention scores.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_sw_gqa_attn(const float *q,
								     const float *k_blk,
								     const float *v_blk,
								     const float *ring_k,
								     const float *ring_v,
								     float       *out,
								     uint32_t     block_rows,
								     uint32_t     n_head,
								     uint32_t     n_kv,
								     uint32_t     head_dim,
								     uint32_t     win_start,
								     uint32_t     win_len,
								     uint32_t     kv_cap,
								     uint32_t     sliding_window,
								     uint32_t     is_causal)
{
	const uint32_t head    = blockIdx.x;
	const uint32_t b       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t kh      = head / (n_head / n_kv);
	const uint32_t q_dim   = n_head * head_dim;
	const uint32_t kv_dim  = n_kv * head_dim;
	const uint32_t ctx_end = win_len + b + 1u;
	const uint32_t ctx_skip = (sliding_window > 0u && ctx_end > sliding_window)
					  ? min(win_len, ctx_end - sliding_window)
					  : 0u;
	const uint32_t row_win_start = win_start + ctx_skip;
	const uint32_t row_win_len   = win_len - ctx_skip;
	const uint32_t total   = row_win_len + ((is_causal != 0u) ? (b + 1u) : block_rows);

	__shared__ float sh_q[256];
	__shared__ float sh_red[32];
	extern __shared__ float sh_scores[];
	const float *qh = q + static_cast<uint64_t>(b) * q_dim + static_cast<uint64_t>(head) * head_dim;
	for (uint32_t d = tid; d < head_dim; d += blockDim.x)
		sh_q[d] = qh[d];
	__syncthreads();

	/* Scores: one wave per key, lanes stride the head dimension. */
	const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
	for (uint32_t idx = warp; idx < total; idx += n_warps) {
		const float *kp = (idx < row_win_len)
					  ? ring_k + static_cast<uint64_t>((row_win_start + idx) % kv_cap) * kv_dim
					  : k_blk + static_cast<uint64_t>(idx - row_win_len) * kv_dim;
		kp += static_cast<uint64_t>(kh) * head_dim;
		float dot = 0.0f;
		for (uint32_t d = lane; d < head_dim; d += 32u)
			dot = fmaf(sh_q[d], kp[d], dot);
		dot = wave32_sum(dot);
		if (lane == 0u)
			sh_scores[idx] = dot * scale;
	}
	__syncthreads();

	float m = -INFINITY;
	for (uint32_t idx = tid; idx < total; idx += blockDim.x)
		m = fmaxf(m, sh_scores[idx]);
	m = wave32_max(m);
	if (lane == 0u)
		sh_red[warp] = m;
	__syncthreads();
	float mx = sh_red[0];
	for (uint32_t w = 1u; w < n_warps; w++)
		mx = fmaxf(mx, sh_red[w]);

	float s = 0.0f;
	for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
		const float e = expf(sh_scores[idx] - mx);
		sh_scores[idx] = e;
		s += e;
	}
	s = wave32_sum(s);
	if (lane == 0u)
		sh_red[16u + warp] = s;
	__syncthreads();
	float denom = 0.0f;
	for (uint32_t w = 0u; w < n_warps; w++)
		denom += sh_red[16u + w];
	const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

	if (tid < head_dim) {
		float acc = 0.0f;
		for (uint32_t idx = 0u; idx < total; idx++) {
			const float *vp = (idx < row_win_len)
						  ? ring_v + static_cast<uint64_t>((row_win_start + idx) % kv_cap) * kv_dim
						  : v_blk + static_cast<uint64_t>(idx - row_win_len) * kv_dim;
			acc = fmaf(sh_scores[idx], vp[static_cast<uint64_t>(kh) * head_dim + tid], acc);
		}
		out[static_cast<uint64_t>(b) * q_dim + static_cast<uint64_t>(head) * head_dim + tid] = acc * inv;
	}
}

/*
 * Per draft position: the K best tokens of the raw backbone logits by (logit descending, id ascending), written with
 * their logit as the unary score. out_tokens[p] receives the best one (the plain argmax draft when no selector runs).
 * Grid: (n_draft, 1, 1), Block: (256, 1, 1); K <= kDflash2MaxTopK <= V.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_selector_topk(const float *logits,
									 int32_t     *topk_ids,
									 float       *topk_unary,
									 int32_t     *out_tokens,
									 uint32_t     V,
									 uint32_t     K)
{
	const uint32_t p       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const float   *row     = logits + static_cast<uint64_t>(p) * V;

	__shared__ float    sh_f[8];
	__shared__ uint32_t sh_i[8];
	__shared__ uint32_t sh_nf[8];
	__shared__ float    sh_prev_v;
	__shared__ uint32_t sh_prev_i;
	__shared__ uint32_t sh_row_nf;

	if (tid == 0u) {
		sh_prev_v = INFINITY;
		sh_prev_i = 0u;
		sh_row_nf = 0u;
	}
	__syncthreads();

	for (uint32_t k = 0u; k < K; k++) {
		const float    prev_v   = sh_prev_v;
		const uint32_t prev_i   = sh_prev_i;
		float          best_v   = -INFINITY;
		uint32_t       best_i   = 0xFFFFFFFFu;
		uint32_t       local_nf = 0u;
		for (uint32_t v = tid; v < V; v += blockDim.x) {
			const float lg = row[v];
			if (k == 0u && !isfinite(lg))
				local_nf = 1u;
			/* strictly after the previous winner in (logit descending, id ascending) order */
			const bool after = (k == 0u) || (lg < prev_v) || (lg == prev_v && v > prev_i);
			if (after && isfinite(lg) && (lg > best_v || (lg == best_v && v < best_i))) {
				best_v = lg;
				best_i = v;
			}
		}
		wave32_argmax_lowidx(best_v, best_i);
		if (k == 0u) {
			const float nf_sum = wave32_sum(static_cast<float>(local_nf));
			if (lane == 0u)
				sh_nf[warp] = (nf_sum > 0.0f) ? 1u : 0u;
		}
		if (lane == 0u) {
			sh_f[warp] = best_v;
			sh_i[warp] = best_i;
		}
		__syncthreads();
		if (tid == 0u) {
			if (k == 0u) {
				uint32_t any_nf = 0u;
				for (uint32_t w = 0u; w < n_warps; w++)
					any_nf |= sh_nf[w];
				sh_row_nf = any_nf;
			}
			float    bv = sh_f[0];
			uint32_t bi = sh_i[0];
			for (uint32_t w = 1u; w < n_warps; w++) {
				if (sh_f[w] > bv || (sh_f[w] == bv && sh_i[w] < bi)) {
					bv = sh_f[w];
					bi = sh_i[w];
				}
			}
			const bool bad_row = (sh_row_nf != 0u) || (k == 0u && bi == 0xFFFFFFFFu);
			if (bad_row) {
				topk_ids[static_cast<uint64_t>(p) * K + k]   = (k == 0u) ? -1 : 0;
				topk_unary[static_cast<uint64_t>(p) * K + k] = -INFINITY;
				if (k == 0u)
					out_tokens[p] = -1;
				sh_prev_v = -INFINITY;
				sh_prev_i = 0u;
			} else {
				if (bi == 0xFFFFFFFFu) {
					bi = 0u;
					bv = -INFINITY;
				}
				topk_ids[static_cast<uint64_t>(p) * K + k]   = static_cast<int32_t>(bi);
				topk_unary[static_cast<uint64_t>(p) * K + k] = bv;
				if (k == 0u)
					out_tokens[p] = static_cast<int32_t>(bi);
				sh_prev_v = bv;
				sh_prev_i = bi;
			}
		}
		__syncthreads();
	}
}

/* sum_r pred_cb[pred_tok][r] * hp[r] * succ_cb[succ_tok][r]; every lane of the wave calls it, lane 0 holds the sum */
__device__ __forceinline__ float dflash2_bilinear(const uint16_t *pred_cb,
						  const uint16_t *succ_cb,
						  const float    *hp,
						  uint32_t        pred_tok,
						  uint32_t        succ_tok,
						  uint32_t        R,
						  uint32_t        lane)
{
	const uint16_t *pr  = pred_cb + static_cast<uint64_t>(pred_tok) * R;
	const uint16_t *su  = succ_cb + static_cast<uint64_t>(succ_tok) * R;
	float           acc = 0.0f;
	for (uint32_t r = lane; r < R; r += 32u)
		acc += f16_bits_to_f32(pr[r]) * hp[r] * f16_bits_to_f32(su[r]);
	return wave32_sum(acc);
}

/*
 * Candidate selector (CandidateSelector.greedy_path): the walk is seeded with pred = anchor_token; at draft position p
 * the candidate j maximising unary[p][j] + bilinear(pred, id[p][j]) wins (the lowest j on ties), becomes out_tokens[p]
 * and the predecessor of position p + 1. Single workgroup. Grid: (1, 1, 1), Block: (256, 1, 1); K <= kDflash2MaxTopK.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_selector_greedy(const int32_t  *topk_ids,
									   const float    *topk_unary,
									   const float    *proj_h,
									   const uint16_t *pred_cb,
									   const uint16_t *succ_cb,
									   int32_t        *out_tokens,
									   int32_t         anchor_token,
									   uint32_t        n_draft,
									   uint32_t        K,
									   uint32_t        R)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	__shared__ float    sh_score[kDflash2MaxTopK];
	__shared__ uint32_t sh_pred;

	if (tid == 0u)
		sh_pred = static_cast<uint32_t>(anchor_token);
	__syncthreads();

	for (uint32_t p = 0u; p < n_draft; p++) {
		const float   *hp   = proj_h + static_cast<uint64_t>(p) * R;
		const int32_t *ids  = topk_ids + static_cast<uint64_t>(p) * K;
		if (ids[0] < 0) {
			if (tid == 0u)
				out_tokens[p] = -1;
			__syncthreads();
			continue;
		}
		const uint32_t pred = sh_pred;
		for (uint32_t j = warp; j < K; j += n_warps) {
			const float sc = dflash2_bilinear(pred_cb, succ_cb, hp, pred, static_cast<uint32_t>(ids[j]), R, lane);
			if (lane == 0u)
				sh_score[j] = topk_unary[static_cast<uint64_t>(p) * K + j] + sc;
		}
		__syncthreads();
		if (tid == 0u) {
			uint32_t best_j = 0u;
			float    best_s = -INFINITY;
			for (uint32_t j = 0u; j < K; j++) {
				if (sh_score[j] > best_s) {
					best_s = sh_score[j];
					best_j = j;
				}
			}
			const int32_t tok = ids[best_j];
			out_tokens[p]     = tok;
			sh_pred           = static_cast<uint32_t>(tok);
		}
		__syncthreads();
	}
}
