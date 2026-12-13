/*
 * Cinder: engine/kernels/vision_ops.hip
 *
 * R9700 (gfx1201, Wave32) kernels of the multimodal ViT encoder (engine/vision_hip.cpp), included by
 * r9700_ops.hip. Every kernel is atomic-free (no global or PCIe-visible atomics), keeps its state in
 * registers / LDS only (no scratch, .private_segment_fixed_size == 0) and is bounds-safe for arbitrary
 * row counts, so a Qwen3-VL grid such as 14 x 18 = 252 patches needs no padding:
 *
 *   vision_gemm_f16          C[M, N] = A[M, K] (FP32) x B[N, K]^T (FP16 weights) (+ bias[N]); the shared
 *                            64 x 64 x 32 WMMA driver of hip_wmma.hip; both operands are staged as FP16
 *                            (the FP32 activations are converted on load) with FP32 accumulation
 *   vision_layernorm         per-row LayerNorm (optional weight / bias)
 *   vision_rmsnorm           per-row RMSNorm (optional weight, optional Gemma `1 + weight`)
 *   vision_rope_2d           2D rotary embedding of the Q and K slices of a fused [N, 3 * D] QKV buffer;
 *                            the per-pair inverse-frequency table (Qwen3-VL or Pixtral convention) is built
 *                            on the host exactly like CpuVisionBackend and the (h, w) coordinates select
 *                            the angle: pairs [0, hd/4) rotate by h, pairs [hd/4, hd/2) by w
 *   vision_flash_attn_bidir  bidirectional multi-head attention inside contiguous frame segments, tiled
 *                            online softmax (Br = 16 query rows x Bc = 32 keys per step), no N x N buffer
 *   vision_gelu_tanh / vision_gelu_exact / vision_swiglu / vision_add_residual
 *   vision_avg_pool_2d       k x k average pool of a [grid_t * gh * gw, D] token grid
 *   vision_unfold_merge      Pixtral torch.unfold spatial-merge gather ([.., D * m^2], channel d * m^2 + kh * m + kw)
 */
#ifndef CINDER_VISION_OPS_HIP
#define CINDER_VISION_OPS_HIP

#include "hip_common.hip"
#include "hip_wmma.hip"

static constexpr uint32_t VIS_BR     = 16u;  /* query rows per attention block */
static constexpr uint32_t VIS_BC     = 32u;  /* keys per attention tile */
static constexpr uint32_t VIS_MAX_HD = 128u; /* attention head_dim bound (validated by the host) */

/* -------------------------------------------------------------------------- */
/* GEMM: FP32 activations x FP16 weights                                       */
/* -------------------------------------------------------------------------- */

/* 16 consecutive u16 elements at p, of which `avail` are valid; the rest read as 0. */
__device__ __forceinline__ void vis_ld_u16x16(const uint16_t *p, uint32_t avail, uint32_t (&pk)[8])
{
	if (avail >= 16u && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
		const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p);
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++)
			pk[j] = p32[j];
	} else {
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++) {
			const uint32_t lo = (2u * j < avail) ? p[2u * j] : 0u;
			const uint32_t hi = (2u * j + 1u < avail) ? p[2u * j + 1u] : 0u;
			pk[j]             = lo | (hi << 16);
		}
	}
}

/*
 * C[M, N] = A[M, K] x B[N, K]^T (+ bias[N]). A is FP32 [M, K], B holds FP16 bits [N, K] (one weight row
 * per output column), C is FP32 [M, N]. Grid: (ceil(N / 64), ceil(M / 64)), block 128.
 */
extern "C" __global__ __launch_bounds__(128) void vision_gemm_f16(const float    *A,
								  const uint16_t *B,
								  const float    *bias,
								  float          *C,
								  uint32_t        M,
								  uint32_t        N,
								  uint32_t        K,
								  uint32_t        has_bias)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= N || m0 >= M)
		return;
	const uint32_t rows_valid = (M - m0 < WMMA_BM) ? (M - m0) : WMMA_BM;
	hip_wmma_gemm_block<gpu_f16>(A + static_cast<uint64_t>(m0) * K, rows_valid, K,
				     C + static_cast<uint64_t>(m0) * N, N, bias, has_bias, n0, N,
				     [&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
					     const uint32_t row = tid >> 1;
					     const uint32_t kh  = tid & 1u;
					     gpu_f16       *dst = sh_B + row * WMMA_LDS + kh * 16u;
					     const uint32_t n   = n0 + row;
					     const uint32_t kb  = k0 + kh * 16u;
					     if (n >= N || kb >= K) {
						     wmma_zero16<gpu_f16>(dst);
						     return;
					     }
					     uint32_t pk[8];
					     vis_ld_u16x16(B + static_cast<uint64_t>(n) * K + kb, K - kb, pk);
					     wmma_store_pk16<gpu_f16>(dst, pk);
				     });
}

/* -------------------------------------------------------------------------- */
/* Norms                                                                       */
/* -------------------------------------------------------------------------- */

/* Sum over the 256 threads of a block; every thread receives the total. sh holds 8 floats. */
__device__ __forceinline__ float vis_block_sum256(float v, float *sh)
{
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t wave = threadIdx.x >> 5;
	v = warp_sum_32(v);
	__syncthreads();
	if (lane == 0u)
		sh[wave] = v;
	__syncthreads();
	float t = 0.0f;
#pragma unroll
	for (uint32_t w = 0u; w < 8u; w++)
		t += sh[w];
	return t;
}

/* out[r] = (x[r] - mean) / sqrt(var + eps) * w + b. w / b may be null. In place (out == x) is safe. Grid: rows. */
extern "C" __global__ __launch_bounds__(256) void vision_layernorm(const float *x,
								   const float *w,
								   const float *b,
								   float       *out,
								   uint32_t     rows,
								   uint32_t     dim,
								   float        eps)
{
	__shared__ float sh[8];
	const uint32_t   r = blockIdx.x;
	if (r >= rows)
		return;
	const float *xi = x + static_cast<uint64_t>(r) * dim;
	float       *yo = out + static_cast<uint64_t>(r) * dim;

	float s = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += 256u)
		s += xi[i];
	const float mean = vis_block_sum256(s, sh) / static_cast<float>(dim);

	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
		const float d = xi[i] - mean;
		ss += d * d;
	}
	const float inv = 1.0f / sqrtf(vis_block_sum256(ss, sh) / static_cast<float>(dim) + eps);

	for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
		float v = (xi[i] - mean) * inv;
		if (w != nullptr)
			v *= w[i];
		if (b != nullptr)
			v += b[i];
		yo[i] = v;
	}
}

/* out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * (add_one ? 1 + w : w). w may be null (scale 1). In place is safe. */
extern "C" __global__ __launch_bounds__(256) void vision_rmsnorm(const float *x,
								 const float *w,
								 float       *out,
								 uint32_t     rows,
								 uint32_t     dim,
								 float        eps,
								 uint32_t     add_one)
{
	__shared__ float sh[8];
	const uint32_t   r = blockIdx.x;
	if (r >= rows)
		return;
	const float *xi = x + static_cast<uint64_t>(r) * dim;
	float       *yo = out + static_cast<uint64_t>(r) * dim;

	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += 256u)
		ss += xi[i] * xi[i];
	const float inv = 1.0f / sqrtf(vis_block_sum256(ss, sh) / static_cast<float>(dim) + eps);

	for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
		float wi = 1.0f;
		if (w != nullptr)
			wi = (add_one != 0u) ? (1.0f + w[i]) : w[i];
		yo[i] = xi[i] * inv * wi;
	}
}

/* -------------------------------------------------------------------------- */
/* 2D RoPE                                                                     */
/* -------------------------------------------------------------------------- */

/*
 * qkv is [N, 3 * D] (Q | K | V per token, D = heads * hd); rotates Q and K in place. Pair i rotates the
 * elements (i, i + hd/2) of a head by angle pos * inv_freq[i], with pos = h_idx[t] for i < hd/4 and
 * w_idx[t] otherwise. inv_freq[hd/2] encodes the architecture's frequency layout. Thread per
 * (token, Q|K, head, pair).
 */
extern "C" __global__ __launch_bounds__(256) void vision_rope_2d(float          *qkv,
								 const uint32_t *h_idx,
								 const uint32_t *w_idx,
								 const float    *inv_freq,
								 uint32_t        n_tokens,
								 uint32_t        dim,
								 uint32_t        heads,
								 uint32_t        head_dim)
{
	const uint32_t half  = head_dim >> 1;
	const uint32_t quart = half >> 1;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * 2u * heads * half;
	if (gid >= total)
		return;
	const uint32_t i    = static_cast<uint32_t>(gid % half);
	uint64_t       rest = gid / half;
	const uint32_t h    = static_cast<uint32_t>(rest % heads);
	rest /= heads;
	const uint32_t part = static_cast<uint32_t>(rest & 1u);
	const uint32_t t    = static_cast<uint32_t>(rest >> 1);

	const float pos = static_cast<float>((i < quart) ? h_idx[t] : w_idx[t]);
	const float ang = pos * inv_freq[i];
	const float c   = cosf(ang);
	const float s   = sinf(ang);
	float      *v   = qkv + static_cast<uint64_t>(t) * 3u * dim + static_cast<uint64_t>(part) * dim +
			static_cast<uint64_t>(h) * head_dim;
	const float a = v[i];
	const float b = v[i + half];
	v[i]          = a * c - b * s;
	v[i + half]   = b * c + a * s;
}

/* -------------------------------------------------------------------------- */
/* Bidirectional flash attention                                               */
/* -------------------------------------------------------------------------- */

/*
 * ctx[N, D] = softmax(Q K^T * scale) V per head, where token qi attends to every key of its own
 * contiguous segment of seg_len tokens (one frame). qkv is [N, 3 * D]. Online softmax over key tiles of
 * VIS_BC = 32; one block owns VIS_BR = 16 query rows of one head: 16 threads per row, each thread owns
 * two scores per tile and up to 8 output channels. Requires hd <= VIS_MAX_HD. N is a multiple of
 * seg_len. Grid: (ceil(N / 16), heads), block 256.
 */
extern "C" __global__ __launch_bounds__(256) void vision_flash_attn_bidir(const float *qkv,
									  float       *ctx,
									  uint32_t     n_tokens,
									  uint32_t     seg_len,
									  uint32_t     heads,
									  uint32_t     hd,
									  float        scale)
{
	__shared__ float sh_q[VIS_BR * VIS_MAX_HD];
	__shared__ float sh_k[VIS_BC * VIS_MAX_HD];
	__shared__ float sh_v[VIS_BC * VIS_MAX_HD];
	__shared__ float sh_p[VIS_BR * VIS_BC];

	const uint32_t tid  = threadIdx.x;
	const uint32_t row  = tid >> 4;
	const uint32_t sub  = tid & 15u;
	const uint32_t q0   = blockIdx.x * VIS_BR;
	const uint32_t head = blockIdx.y;
	const uint32_t D    = heads * hd;
	const uint64_t ld   = 3ull * D;

	for (uint32_t idx = tid; idx < VIS_BR * hd; idx += 256u) {
		const uint32_t r  = idx / hd;
		const uint32_t c  = idx - r * hd;
		const uint32_t qi = q0 + r;
		sh_q[idx] = (qi < n_tokens) ? qkv[static_cast<uint64_t>(qi) * ld + static_cast<uint64_t>(head) * hd + c]
					    : 0.0f;
	}

	const uint32_t qi        = q0 + row;
	const bool     valid_row = qi < n_tokens;
	const uint32_t seg_b     = valid_row ? (qi / seg_len) * seg_len : 0u;
	const uint32_t seg_e     = seg_b + seg_len;
	const uint32_t first     = (q0 / seg_len) * seg_len;
	const uint32_t last_q    = (q0 + VIS_BR - 1u < n_tokens) ? (q0 + VIS_BR - 1u) : (n_tokens - 1u);
	const uint32_t end       = (last_q / seg_len + 1u) * seg_len;

	float m_run = -1e30f;
	float l_run = 0.0f;
	float o[8];
#pragma unroll
	for (uint32_t i = 0u; i < 8u; i++)
		o[i] = 0.0f;

	for (uint32_t k0 = first; k0 < end; k0 += VIS_BC) {
		__syncthreads(); /* previous tile fully consumed (and sh_q staged on the first pass) */
		for (uint32_t idx = tid; idx < VIS_BC * hd; idx += 256u) {
			const uint32_t j  = idx / hd;
			const uint32_t c  = idx - j * hd;
			const uint32_t kj = k0 + j;
			float kv = 0.0f, vv = 0.0f;
			if (kj < end) {
				const float *base = qkv + static_cast<uint64_t>(kj) * ld + static_cast<uint64_t>(head) * hd + c;
				kv = base[D];
				vv = base[2u * D];
			}
			sh_k[idx] = kv;
			sh_v[idx] = vv;
		}
		__syncthreads();

		float s[2];
		float m_blk = -1e30f;
#pragma unroll
		for (uint32_t jj = 0u; jj < 2u; jj++) {
			const uint32_t j   = sub + 16u * jj;
			const uint32_t key = k0 + j;
			float          acc = 0.0f;
			const float   *qr  = sh_q + row * hd;
			const float   *kr  = sh_k + j * hd;
			for (uint32_t c = 0u; c < hd; c++)
				acc += qr[c] * kr[c];
			const bool ok = valid_row && key < end && key >= seg_b && key < seg_e;
			s[jj]         = ok ? acc * scale : -1e30f;
			m_blk         = fmaxf(m_blk, s[jj]);
		}
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 8));
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 4));
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 2));
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 1));
		const float m_new = fmaxf(m_run, m_blk);
		const float alpha = expf(m_run - m_new);

		float l_blk = 0.0f;
#pragma unroll
		for (uint32_t jj = 0u; jj < 2u; jj++) {
			const uint32_t j   = sub + 16u * jj;
			const uint32_t key = k0 + j;
			const bool     ok  = valid_row && key < end && key >= seg_b && key < seg_e;
			const float    p   = ok ? expf(s[jj] - m_new) : 0.0f;
			sh_p[row * VIS_BC + j] = p;
			l_blk += p;
		}
		l_blk += gpu_shfl_xor(l_blk, 8);
		l_blk += gpu_shfl_xor(l_blk, 4);
		l_blk += gpu_shfl_xor(l_blk, 2);
		l_blk += gpu_shfl_xor(l_blk, 1);
		l_run = l_run * alpha + l_blk;
		m_run = m_new;
		__syncthreads();

#pragma unroll
		for (uint32_t i = 0u; i < 8u; i++) {
			const uint32_t d = sub + 16u * i;
			if (d < hd) {
				float acc = o[i] * alpha;
				for (uint32_t j = 0u; j < VIS_BC; j++)
					acc += sh_p[row * VIS_BC + j] * sh_v[j * hd + d];
				o[i] = acc;
			}
		}
	}

	if (valid_row) {
		const float inv = 1.0f / l_run;
#pragma unroll
		for (uint32_t i = 0u; i < 8u; i++) {
			const uint32_t d = sub + 16u * i;
			if (d < hd)
				ctx[static_cast<uint64_t>(qi) * D + static_cast<uint64_t>(head) * hd + d] = o[i] * inv;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Element-wise kernels                                                        */
/* -------------------------------------------------------------------------- */

/* x[i] = gelu_pytorch_tanh(x[i]). */
extern "C" __global__ __launch_bounds__(256) void vision_gelu_tanh(float *x, uint64_t n)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= n)
		return;
	const float v = x[gid];
	x[gid]        = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

/* x[i] = 0.5 * x * (1 + erf(x / sqrt(2))). */
extern "C" __global__ __launch_bounds__(256) void vision_gelu_exact(float *x, uint64_t n)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= n)
		return;
	const float v = x[gid];
	x[gid]        = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
}

/* out[i] = silu(gate[i]) * up[i]. In place on gate (out == gate) is safe. */
extern "C" __global__ __launch_bounds__(256) void vision_swiglu(const float *gate,
								const float *up,
								float       *out,
								uint64_t     n)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= n)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

/* x[i] += y[i]. */
extern "C" __global__ __launch_bounds__(256) void vision_add_residual(float *x, const float *y, uint64_t n)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= n)
		return;
	x[gid] += y[gid];
}

/*
 * out[((t * oh + ph) * ow + pw) * D + d] = mean over the k x k window of in[(t * gh * gw + (ph * k + kh) * gw +
 * pw * k + kw) * D + d]; oh = gh / k, ow = gw / k. Thread per output element.
 */
extern "C" __global__ __launch_bounds__(256) void vision_avg_pool_2d(const float *in,
								     float       *out,
								     uint32_t     grid_t,
								     uint32_t     gh,
								     uint32_t     gw,
								     uint32_t     k,
								     uint32_t     dim)
{
	const uint32_t oh    = gh / k;
	const uint32_t ow    = gw / k;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(grid_t) * oh * ow * dim;
	if (gid >= total)
		return;
	const uint32_t d    = static_cast<uint32_t>(gid % dim);
	uint64_t       rest = gid / dim;
	const uint32_t pw   = static_cast<uint32_t>(rest % ow);
	rest /= ow;
	const uint32_t ph = static_cast<uint32_t>(rest % oh);
	const uint32_t t  = static_cast<uint32_t>(rest / oh);

	float acc = 0.0f;
	for (uint32_t kh = 0u; kh < k; kh++)
		for (uint32_t kw = 0u; kw < k; kw++)
			acc += in[((static_cast<uint64_t>(t) * gh + ph * k + kh) * gw + pw * k + kw) * dim + d];
	out[gid] = acc * (1.0f / static_cast<float>(k * k));
}

/*
 * Pixtral spatial merge gather: out[((t * mh + bh) * mw + bw) * (D * m^2) + d * m^2 + kh * m + kw] =
 * in[(t * gh * gw + (bh * m + kh) * gw + bw * m + kw) * D + d], mh = gh / m, mw = gw / m (the channel order
 * of torch.nn.functional.unfold). Thread per output element.
 */
extern "C" __global__ __launch_bounds__(256) void vision_unfold_merge(const float *in,
								      float       *out,
								      uint32_t     grid_t,
								      uint32_t     gh,
								      uint32_t     gw,
								      uint32_t     m,
								      uint32_t     dim)
{
	const uint32_t mm    = m * m;
	const uint32_t mh    = gh / m;
	const uint32_t mw    = gw / m;
	const uint64_t row_w = static_cast<uint64_t>(mm) * dim;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(grid_t) * mh * mw * row_w;
	if (gid >= total)
		return;
	const uint32_t c    = static_cast<uint32_t>(gid % row_w);
	uint64_t       rest = gid / row_w;
	const uint32_t bw   = static_cast<uint32_t>(rest % mw);
	rest /= mw;
	const uint32_t bh = static_cast<uint32_t>(rest % mh);
	const uint32_t t  = static_cast<uint32_t>(rest / mh);
	const uint32_t d  = c / mm;
	const uint32_t kk = c - d * mm;
	const uint32_t kh = kk / m;
	const uint32_t kw = kk - kh * m;
	out[gid] = in[((static_cast<uint64_t>(t) * gh + bh * m + kh) * gw + bw * m + kw) * dim + d];
}

#endif /* CINDER_VISION_OPS_HIP */
