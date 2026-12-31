/*
 * Cinder: kernels/metal/core/metal_elementwise.metal
 *
 * Elementwise activations, residual/copy/concat, and zero-copy FP16 wire conversion kernels.
 */
#ifndef CINDER_ENGINE_METAL_ELEMENTWISE_METAL
#define CINDER_ENGINE_METAL_ELEMENTWISE_METAL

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

#endif /* CINDER_ENGINE_METAL_ELEMENTWISE_METAL */
