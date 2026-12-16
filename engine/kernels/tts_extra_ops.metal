/*
 * Cinder: engine/kernels/tts_extra_ops.metal
 *
 * Apple Silicon Metal 4 MSL compute kernels for:
 *   - SNAC 24 kHz neural audio codec decoder (MetalSnacDecoderBackend):
 *       snac_rvq_lookup_f32, snac_repeat_add_f32, snac_conv1d_f32,
 *       snac_conv_transpose1d_f32, snac_snake1d_f32, snac_noise_block_f32,
 *       snac_tanh_f32
 *   - Kokoro-82M TTS acoustic/vocoder pipeline (MetalKokoroBackend):
 *       kokoro_bert_embed_f32, kokoro_layernorm_tc_f32, kokoro_layernorm_ct_f32,
 *       kokoro_bert_mha_f32, kokoro_token_embed_ct_f32, kokoro_leaky_relu_f32,
 *       kokoro_concat_style_f32, kokoro_bilstm_step_f32, kokoro_adaln_ct_f32,
 *       kokoro_adain1d_f32, kokoro_align_gather_f32, kokoro_upsample_nearest2_f32,
 *       kokoro_scale_add_f32, kokoro_copy_offset_f32, kokoro_sinegen_phase_f32,
 *       kokoro_sinegen_f32, kokoro_stft_reflect_f32, kokoro_reflect_pad1_left_f32,
 *       kokoro_add_prefix_f32, kokoro_istft_overlap_add_f32, kokoro_gelu_new_f32
 *
 * Included by metal_ops.metal after tts_ops.metal; reuses metal_common.metal and
 * tts_ops.metal primitives with zero atomics.
 */
#ifndef CINDER_METAL_TTS_EXTRA_OPS_METAL
#define CINDER_METAL_TTS_EXTRA_OPS_METAL

constant float TTS_EXTRA_PI       = 3.14159265358979323846f;
constant uint  TTS_EXTRA_LSTM_TG  = 256u;
constant uint  TTS_EXTRA_LSTM_MAX = 1024u;
constant uint  TTS_EXTRA_HARMONICS = 9u;

struct SnacRvqLookupParams {
	uint n_codes;
	uint cb_dim;
	uint cb_size;
	uint pad0;
};

struct SnacRepeatAddParams {
	uint channels;
	uint src_len;
	uint dst_len;
	uint repeat;
	uint zero_dst;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct SnacConv1dParams {
	uint in_len;
	uint out_len;
	uint out_channels;
	uint in_per_group;
	uint kernel_size;
	uint stride;
	uint dilation;
	uint groups;
	uint pad;
	uint has_bias;
	uint pad0;
	uint pad1;
};

struct SnacConvTranspose1dParams {
	uint in_len;
	uint out_len;
	uint in_channels;
	uint out_channels_pg;
	uint kernel_size;
	uint stride;
	uint pad;
	uint groups;
	uint has_bias;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct SnacSnake1dParams {
	uint  channels;
	uint  len;
	float eps;
	uint  pad0;
};

struct SnacNoiseParams {
	uint channels;
	uint len;
	uint pad0;
	uint pad1;
};

struct KokoroEmbedParams {
	uint n_tokens;
	uint dim;
	uint pad0;
	uint pad1;
};

struct KokoroLayerNormParams {
	uint  len;
	uint  channels;
	float eps;
	uint  pad0;
};

struct KokoroMhaParams {
	uint  n_tokens;
	uint  n_heads;
	uint  head_dim;
	float scale;
};

struct KokoroLeakyReluParams {
	uint  count;
	float neg_slope;
	uint  pad0;
	uint  pad1;
};

struct KokoroConcatStyleParams {
	uint channels;
	uint style_dim;
	uint len;
	uint pad0;
};

struct KokoroBiLstmParams {
	uint len;
	uint hidden_dim;
	uint pad0;
	uint pad1;
};

struct KokoroAdaParams {
	uint  channels;
	uint  len;
	float eps;
	uint  pad0;
};

struct KokoroAlignParams {
	uint channels;
	uint src_len;
	uint dst_len;
	uint pad0;
};

struct KokoroUpsampleParams {
	uint channels;
	uint in_len;
	uint out_len;
	uint pad0;
};

struct KokoroScaleAddParams {
	uint  count;
	float scale_src;
	float scale_dst;
	uint  pad0;
};

struct KokoroCopyOffsetParams {
	uint count;
	uint dst_offset;
	uint pad0;
	uint pad1;
};

struct KokoroSineGenParams {
	uint t_f0;
	uint upp;
	uint sample_rate;
	uint has_noise;
};

struct KokoroStftParams {
	uint n_samples;
	uint n_fft;
	uint hop;
	uint out_frames;
};

struct KokoroReflectPadParams {
	uint channels;
	uint in_len;
	uint out_len;
	uint pad0;
};

struct KokoroAddPrefixParams {
	uint channels;
	uint dst_len;
	uint src_len;
	uint t_add;
};

struct KokoroIstftParams {
	uint n_frames;
	uint n_fft;
	uint hop;
	uint out_len;
};

inline float tts_extra_tanh_f32(float x)
{
	if (x > 20.0f)
		return 1.0f;
	if (x < -20.0f)
		return -1.0f;
	return precise::tanh(x);
}

inline void tts_extra_two_sum(float a, float b, thread float &s, thread float &e)
{
	s = a + b;
	const float v = s - a;
	e = (a - (s - v)) + (b - v);
}

inline void tts_extra_two_prod(float a, float b, thread float &p, thread float &e)
{
	p = a * b;
	e = fma(a, b, -p);
}

/* -------------------------------------------------------------------------- */
/* SNAC 24 kHz + Shared Symmetric Conv1d / ConvTranspose1d / Snake1d          */
/* -------------------------------------------------------------------------- */

kernel void snac_rvq_lookup_f32(device const int             *codes    [[buffer(0)]],
				device const float           *codebook [[buffer(1)]],
				device float                 *out_ct   [[buffer(2)]],
				constant SnacRvqLookupParams &p        [[buffer(3)]],
				uint gid                               [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_codes) * ulong(p.cb_dim);
	if (ulong(gid) >= total)
		return;
	const uint c   = gid / p.n_codes;
	const uint t   = gid % p.n_codes;
	const int  idx = codes[t];
	if (idx < 0 || uint(idx) >= p.cb_size)
		return;
	out_ct[gid] = codebook[ulong(idx) * ulong(p.cb_dim) + ulong(c)];
}

kernel void snac_repeat_add_f32(device const float           *src [[buffer(0)]],
				device float                 *dst [[buffer(1)]],
				constant SnacRepeatAddParams &p   [[buffer(2)]],
				uint2 gid                         [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.dst_len || c >= p.channels)
		return;
	const float v = src[ulong(c) * ulong(p.src_len) + ulong(t / p.repeat)];
	const ulong d_idx = ulong(c) * ulong(p.dst_len) + ulong(t);
	dst[d_idx] = (p.zero_dst != 0u) ? v : (dst[d_idx] + v);
}

kernel void snac_conv1d_f32(device const float        *in  [[buffer(0)]],
			    device const float        *w   [[buffer(1)]],
			    device const float        *b   [[buffer(2)]],
			    device float              *out [[buffer(3)]],
			    constant SnacConv1dParams &p   [[buffer(4)]],
			    uint2 gid                      [[thread_position_in_grid]])
{
	const uint to = gid.x;
	const uint oc = gid.y;
	if (to >= p.out_len || oc >= p.out_channels)
		return;

	const uint out_per_grp = p.out_channels / p.groups;
	const uint g           = oc / out_per_grp;
	const uint ic_base     = g * p.in_per_group;

	float acc = (p.has_bias != 0u) ? b[oc] : 0.0f;
	device const float *wo = w + ulong(oc) * ulong(p.in_per_group) * ulong(p.kernel_size);
	const int t_start = int(to * p.stride) - int(p.pad);

	for (uint ic = 0u; ic < p.in_per_group; ic++) {
		device const float *xin = in + ulong(ic_base + ic) * ulong(p.in_len);
		device const float *wic = wo + ulong(ic) * ulong(p.kernel_size);
		for (uint k = 0u; k < p.kernel_size; k++) {
			const int ti = t_start + int(k * p.dilation);
			if (ti >= 0 && ti < int(p.in_len))
				acc = fma(xin[ti], wic[k], acc);
		}
	}
	out[ulong(oc) * ulong(p.out_len) + ulong(to)] = acc;
}

kernel void snac_conv_transpose1d_f32(device const float                 *in  [[buffer(0)]],
				      device const float                 *w   [[buffer(1)]],
				      device const float                 *b   [[buffer(2)]],
				      device float                       *out [[buffer(3)]],
				      constant SnacConvTranspose1dParams &p   [[buffer(4)]],
				      uint2 gid                               [[thread_position_in_grid]])
{
	const uint to         = gid.x;
	const uint oc_global  = gid.y;
	const uint total_outc = p.out_channels_pg * p.groups;
	if (to >= p.out_len || oc_global >= total_outc)
		return;

	const uint in_per_grp = p.in_channels / p.groups;
	const uint g          = oc_global / p.out_channels_pg;
	const uint oc         = oc_global % p.out_channels_pg;
	const uint ic_base    = g * in_per_grp;

	float acc = (p.has_bias != 0u) ? b[oc_global] : 0.0f;
	const uint s_sum = to + p.pad;
	const uint k0    = s_sum % p.stride;

	for (uint k = k0; k < p.kernel_size; k += p.stride) {
		if (s_sum < k)
			break;
		const uint ti = (s_sum - k) / p.stride;
		if (ti >= p.in_len)
			continue;
		for (uint ic_l = 0u; ic_l < in_per_grp; ic_l++) {
			const uint  ic = ic_base + ic_l;
			const float xv = in[ulong(ic) * ulong(p.in_len) + ulong(ti)];
			const float wv = w[(ulong(ic) * ulong(p.out_channels_pg) + ulong(oc)) *
					   ulong(p.kernel_size) + ulong(k)];
			acc = fma(xv, wv, acc);
		}
	}
	out[ulong(oc_global) * ulong(p.out_len) + ulong(to)] = acc;
}

kernel void snac_snake1d_f32(device const float        *in    [[buffer(0)]],
			     device const float        *alpha [[buffer(1)]],
			     device float              *out   [[buffer(2)]],
			     constant SnacSnake1dParams &p    [[buffer(3)]],
			     uint2 gid                        [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.len || c >= p.channels)
		return;

	const float a     = alpha[c];
	const float inv_a = (fabs(a) > 1.0e-9f) ? (1.0f / (a + p.eps)) : 0.0f;
	const ulong idx   = ulong(c) * ulong(p.len) + ulong(t);
	const float x     = in[idx];
	const float s     = precise::sin(a * x);
	out[idx]          = fma(s * s, inv_a, x);
}

kernel void snac_noise_block_f32(device const float      *noise_scale [[buffer(0)]],
				 device const float      *eps         [[buffer(1)]],
				 device float            *x           [[buffer(2)]],
				 constant SnacNoiseParams &p          [[buffer(3)]],
				 uint2 gid                            [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.len || c >= p.channels)
		return;
	const ulong idx = ulong(c) * ulong(p.len) + ulong(t);
	x[idx] = fma(eps[t], noise_scale[idx], x[idx]);
}

kernel void snac_tanh_f32(device const float   *in  [[buffer(0)]],
			  device float         *out [[buffer(1)]],
			  constant TtsElemParams &p [[buffer(2)]],
			  uint gid                  [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	out[gid] = tts_extra_tanh_f32(in[gid]);
}

/* -------------------------------------------------------------------------- */
/* Kokoro-82M kernels                                                         */
/* -------------------------------------------------------------------------- */

/* ALBERT hidden_act gelu_new: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))). */
kernel void kokoro_gelu_new_f32(device float          *data [[buffer(0)]],
				constant TtsElemParams &p   [[buffer(1)]],
				uint gid                    [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	const float x = data[gid];
	data[gid] = 0.5f * x * (1.0f + tts_extra_tanh_f32(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

kernel void kokoro_bert_embed_f32(device const int         *input_ids   [[buffer(0)]],
				  device const float       *word_emb    [[buffer(1)]],
				  device const float       *pos_emb     [[buffer(2)]],
				  device const float       *toktype_emb [[buffer(3)]],
				  device float             *out_tc      [[buffer(4)]],
				  constant KokoroEmbedParams &p         [[buffer(5)]],
				  uint gid                              [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_tokens) * ulong(p.dim);
	if (ulong(gid) >= total)
		return;
	const uint t   = gid / p.dim;
	const uint d   = gid % p.dim;
	const uint tok = uint(input_ids[t]);
	out_tc[gid]    = word_emb[ulong(tok) * ulong(p.dim) + ulong(d)] +
			 pos_emb[ulong(t) * ulong(p.dim) + ulong(d)] + toktype_emb[d];
}

kernel void kokoro_layernorm_tc_f32(device const float            *in_tc  [[buffer(0)]],
				    device const float            *w      [[buffer(1)]],
				    device const float            *b      [[buffer(2)]],
				    device float                  *out_tc [[buffer(3)]],
				    constant KokoroLayerNormParams &p     [[buffer(4)]],
				    uint t                                [[threadgroup_position_in_grid]],
				    uint tid                              [[thread_index_in_threadgroup]],
				    uint sg                               [[simdgroup_index_in_threadgroup]],
				    uint lane                             [[thread_index_in_simdgroup]],
				    uint n_sg                             [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (t >= p.len)
		return;

	const uint C = p.channels;
	device const float *xr = in_tc + ulong(t) * ulong(C);
	device float       *yr = out_tc + ulong(t) * ulong(C);

	float sum = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG)
		sum += xr[c];
	const float mean = tts_tg_sum(sum, red, sg, lane, n_sg) / float(C);

	float var_acc = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG) {
		const float d = xr[c] - mean;
		var_acc = fma(d, d, var_acc);
	}
	const float var = tts_tg_sum(var_acc, red, sg, lane, n_sg) / float(C);
	const float inv = rsqrt(var + p.eps);

	for (uint c = tid; c < C; c += TTS_NORM_TG)
		yr[c] = fma((xr[c] - mean) * inv, w[c], b[c]);
}

kernel void kokoro_layernorm_ct_f32(device const float            *in_ct  [[buffer(0)]],
				    device const float            *w      [[buffer(1)]],
				    device const float            *b      [[buffer(2)]],
				    device float                  *out_ct [[buffer(3)]],
				    constant KokoroLayerNormParams &p     [[buffer(4)]],
				    uint t                                [[threadgroup_position_in_grid]],
				    uint tid                              [[thread_index_in_threadgroup]],
				    uint sg                               [[simdgroup_index_in_threadgroup]],
				    uint lane                             [[thread_index_in_simdgroup]],
				    uint n_sg                             [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (t >= p.len)
		return;

	const uint C = p.channels;
	const uint T = p.len;

	float sum = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG)
		sum += in_ct[ulong(c) * ulong(T) + ulong(t)];
	const float mean = tts_tg_sum(sum, red, sg, lane, n_sg) / float(C);

	float var_acc = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG) {
		const float d = in_ct[ulong(c) * ulong(T) + ulong(t)] - mean;
		var_acc = fma(d, d, var_acc);
	}
	const float var = tts_tg_sum(var_acc, red, sg, lane, n_sg) / float(C);
	const float inv = rsqrt(var + p.eps);

	for (uint c = tid; c < C; c += TTS_NORM_TG) {
		const ulong idx = ulong(c) * ulong(T) + ulong(t);
		out_ct[idx] = fma((in_ct[idx] - mean) * inv, w[c], b[c]);
	}
}

kernel void kokoro_bert_mha_f32(device const float      *q   [[buffer(0)]],
				device const float      *k   [[buffer(1)]],
				device const float      *v   [[buffer(2)]],
				device float            *out [[buffer(3)]],
				constant KokoroMhaParams &p  [[buffer(4)]],
				uint2 tgid                   [[threadgroup_position_in_grid]],
				uint  tid                    [[thread_index_in_threadgroup]],
				uint  sg                     [[simdgroup_index_in_threadgroup]],
				uint  lane                   [[thread_index_in_simdgroup]],
				uint  n_sg                   [[simdgroups_per_threadgroup]])
{
	const uint head = tgid.x;
	const uint qrow = tgid.y;
	if (head >= p.n_heads || qrow >= p.n_tokens)
		return;

	const uint  D      = p.head_dim;
	const ulong stride = ulong(p.n_heads) * ulong(D);

	threadgroup float q_sh[TTS_ATTN_MAX_HD];
	threadgroup float p_sh[TTS_ATTN_TG];
	threadgroup float red[32];

	device const float *qh = q + ulong(qrow) * stride + ulong(head) * ulong(D);
	device float       *oh = out + ulong(qrow) * stride + ulong(head) * ulong(D);
	for (uint i = tid; i < D; i += TTS_ATTN_TG)
		q_sh[i] = qh[i];

	float acc[TTS_ATTN_ACC];
	for (uint a = 0u; a < TTS_ATTN_ACC; a++)
		acc[a] = 0.0f;
	float run_max = -1.0e30f;
	float run_sum = 0.0f;

	for (uint t0 = 0u; t0 < p.n_tokens; t0 += TTS_ATTN_TG) {
		threadgroup_barrier(mem_flags::mem_threadgroup);

		float s = -1.0e30f;
		const uint kt = t0 + tid;
		if (kt < p.n_tokens) {
			device const float *kr = k + ulong(kt) * stride + ulong(head) * ulong(D);
			float dot = 0.0f;
			for (uint i = 0u; i < D; i++)
				dot = fma(q_sh[i], kr[i], dot);
			s = dot * p.scale;
		}

		const float tile_max = tts_tg_max(s, red, sg, lane, n_sg);
		const float new_max  = (t0 == 0u) ? tile_max : max(run_max, tile_max);
		const float corr     = (t0 == 0u) ? 0.0f : precise::exp(run_max - new_max);
		const float pj       = (kt < p.n_tokens) ? precise::exp(s - new_max) : 0.0f;
		p_sh[tid] = pj;
		const float tile_sum = tts_tg_sum(pj, red, sg, lane, n_sg);
		run_sum = run_sum * corr + tile_sum;
		run_max = new_max;

		const uint n_valid = min(TTS_ATTN_TG, p.n_tokens - t0);
		for (uint a = 0u; a < TTS_ATTN_ACC; a++) {
			const uint d = tid + a * TTS_ATTN_TG;
			if (d >= D)
				continue;
			float o = acc[a] * corr;
			for (uint j = 0u; j < n_valid; j++)
				o = fma(p_sh[j], v[ulong(t0 + j) * stride + ulong(head) * ulong(D) + d], o);
			acc[a] = o;
		}
	}

	const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
	for (uint a = 0u; a < TTS_ATTN_ACC; a++) {
		const uint d = tid + a * TTS_ATTN_TG;
		if (d < D)
			oh[d] = acc[a] * inv;
	}
}

kernel void kokoro_token_embed_ct_f32(device const int         *input_ids [[buffer(0)]],
				      device const float       *emb       [[buffer(1)]],
				      device float             *out_ct    [[buffer(2)]],
				      constant KokoroEmbedParams &p       [[buffer(3)]],
				      uint2 gid                           [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.n_tokens || c >= p.dim)
		return;
	const uint tok = uint(input_ids[t]);
	out_ct[ulong(c) * ulong(p.n_tokens) + ulong(t)] = emb[ulong(tok) * ulong(p.dim) + ulong(c)];
}

kernel void kokoro_leaky_relu_f32(device float                 *data [[buffer(0)]],
				  constant KokoroLeakyReluParams &p  [[buffer(1)]],
				  uint gid                           [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	const float v = data[gid];
	if (v < 0.0f)
		data[gid] = v * p.neg_slope;
}

kernel void kokoro_concat_style_f32(device const float            *in_ct  [[buffer(0)]],
				    device const float            *style  [[buffer(1)]],
				    device float                  *out_ct [[buffer(2)]],
				    constant KokoroConcatStyleParams &p   [[buffer(3)]],
				    uint2 gid                             [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.len || c >= p.channels + p.style_dim)
		return;
	const float v = (c < p.channels) ? in_ct[ulong(c) * ulong(p.len) + ulong(t)]
					 : style[c - p.channels];
	out_ct[ulong(c) * ulong(p.len) + ulong(t)] = v;
}

/*
 * BiLSTM recurrence over T steps (with x_gates = in_tc @ W_ih^T + bias precomputed).
 * Grid: (2, 1, 1) threadgroups of 256 threads: tgid.x == 0 forward, 1 backward.
 */
kernel void kokoro_bilstm_step_f32(device const float       *x_gates_fwd [[buffer(0)]],
				   device const float       *w_hh_fwd    [[buffer(1)]],
				   device const float       *x_gates_bwd [[buffer(2)]],
				   device const float       *w_hh_bwd    [[buffer(3)]],
				   device float             *out_ct      [[buffer(4)]],
				   constant KokoroBiLstmParams &p        [[buffer(5)]],
				   uint tgid                             [[threadgroup_position_in_grid]],
				   uint tid                              [[thread_index_in_threadgroup]])
{
	if (tgid >= 2u || p.hidden_dim == 0u || p.hidden_dim > TTS_EXTRA_LSTM_MAX)
		return;

	const bool reverse = (tgid == 1u);
	device const float *x_gates = reverse ? x_gates_bwd : x_gates_fwd;
	device const float *w_hh    = reverse ? w_hh_bwd : w_hh_fwd;
	const uint H       = p.hidden_dim;
	const uint g4      = 4u * H;
	const uint dir_off = reverse ? H : 0u;

	threadgroup float sh_h[TTS_EXTRA_LSTM_MAX];
	for (uint j = tid; j < H; j += TTS_EXTRA_LSTM_TG)
		sh_h[j] = 0.0f;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	float c_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
	float h_next[4] = {0.0f, 0.0f, 0.0f, 0.0f};

	for (uint step = 0u; step < p.len; step++) {
		const uint t = reverse ? (p.len - 1u - step) : step;
		device const float *xg = x_gates + ulong(t) * ulong(g4);

		for (uint k = 0u; k < 4u; k++) {
			const uint j = tid + k * TTS_EXTRA_LSTM_TG;
			if (j < H) {
				float gi = xg[j];
				float gf = xg[H + j];
				float gg = xg[2u * H + j];
				float go = xg[3u * H + j];

				device const float *wi = w_hh + ulong(j) * ulong(H);
				device const float *wf = w_hh + ulong(H + j) * ulong(H);
				device const float *wg = w_hh + ulong(2u * H + j) * ulong(H);
				device const float *wo = w_hh + ulong(3u * H + j) * ulong(H);

				for (uint m = 0u; m < H; m++) {
					const float hm = sh_h[m];
					gi = fma(wi[m], hm, gi);
					gf = fma(wf[m], hm, gf);
					gg = fma(wg[m], hm, gg);
					go = fma(wo[m], hm, go);
				}

				const float ig = sigmoid_f32(gi);
				const float fg = sigmoid_f32(gf);
				const float gv = tts_extra_tanh_f32(gg);
				const float og = sigmoid_f32(go);
				c_reg[k]       = fma(fg, c_reg[k], ig * gv);
				const float ht = og * tts_extra_tanh_f32(c_reg[k]);
				h_next[k]      = ht;
				out_ct[ulong(dir_off + j) * ulong(p.len) + ulong(t)] = ht;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint k = 0u; k < 4u; k++) {
			const uint j = tid + k * TTS_EXTRA_LSTM_TG;
			if (j < H)
				sh_h[j] = h_next[k];
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

/* AdaLayerNorm across C per time step t on [C, T] */
kernel void kokoro_adaln_ct_f32(device const float     *in_ct  [[buffer(0)]],
				device const float     *gb     [[buffer(1)]],
				device float           *out_ct [[buffer(2)]],
				constant KokoroAdaParams &p    [[buffer(3)]],
				uint t                         [[threadgroup_position_in_grid]],
				uint tid                       [[thread_index_in_threadgroup]],
				uint sg                        [[simdgroup_index_in_threadgroup]],
				uint lane                      [[thread_index_in_simdgroup]],
				uint n_sg                      [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (t >= p.len)
		return;

	const uint C = p.channels;
	const uint T = p.len;

	float sum = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG)
		sum += in_ct[ulong(c) * ulong(T) + ulong(t)];
	const float mean = tts_tg_sum(sum, red, sg, lane, n_sg) / float(C);

	float var_acc = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG) {
		const float d = in_ct[ulong(c) * ulong(T) + ulong(t)] - mean;
		var_acc = fma(d, d, var_acc);
	}
	const float var = tts_tg_sum(var_acc, red, sg, lane, n_sg) / float(C);
	const float inv = rsqrt(var + p.eps);

	for (uint c = tid; c < C; c += TTS_NORM_TG) {
		const ulong idx = ulong(c) * ulong(T) + ulong(t);
		const float n   = (in_ct[idx] - mean) * inv;
		out_ct[idx]     = fma(1.0f + gb[c], n, gb[C + c]);
	}
}

/* AdaIN1d across T per channel c on [C, T] */
kernel void kokoro_adain1d_f32(device const float     *in_ct  [[buffer(0)]],
			       device const float     *gb     [[buffer(1)]],
			       device float           *out_ct [[buffer(2)]],
			       constant KokoroAdaParams &p    [[buffer(3)]],
			       uint c                         [[threadgroup_position_in_grid]],
			       uint tid                       [[thread_index_in_threadgroup]],
			       uint sg                        [[simdgroup_index_in_threadgroup]],
			       uint lane                      [[thread_index_in_simdgroup]],
			       uint n_sg                      [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (c >= p.channels)
		return;

	const uint T = p.len;
	device const float *xr = in_ct + ulong(c) * ulong(T);
	device float       *yr = out_ct + ulong(c) * ulong(T);

	const float x0        = (T > 0u) ? xr[0] : 0.0f;
	float       sum_diff  = 0.0f;
	for (uint t = tid; t < T; t += TTS_NORM_TG)
		sum_diff += (xr[t] - x0);
	const float mean_diff = tts_tg_sum(sum_diff, red, sg, lane, n_sg) / float(T);

	float var_acc = 0.0f;
	for (uint t = tid; t < T; t += TTS_NORM_TG) {
		const float d = (xr[t] - x0) - mean_diff;
		var_acc = fma(d, d, var_acc);
	}
	const float var = tts_tg_sum(var_acc, red, sg, lane, n_sg) / float(T);
	const float inv = rsqrt(var + p.eps);
	const float g   = 1.0f + gb[c];
	const float b   = gb[p.channels + c];

	for (uint t = tid; t < T; t += TTS_NORM_TG) {
		const float d = (xr[t] - x0) - mean_diff;
		yr[t]         = fma(g, d * inv, b);
	}
}

kernel void kokoro_align_gather_f32(device const float       *d_enc     [[buffer(0)]],
				    device const float       *t_en      [[buffer(1)]],
				    device const uint        *align_map [[buffer(2)]],
				    device float             *en_aln    [[buffer(3)]],
				    device float             *asr_aln   [[buffer(4)]],
				    constant KokoroAlignParams &p       [[buffer(5)]],
				    uint2 gid                           [[thread_position_in_grid]])
{
	const uint u = gid.x;
	const uint c = gid.y;
	if (u >= p.dst_len || c >= p.channels)
		return;
	const uint  t       = align_map[u];
	const ulong src_idx = ulong(c) * ulong(p.src_len) + ulong(t);
	const ulong dst_idx = ulong(c) * ulong(p.dst_len) + ulong(u);
	en_aln[dst_idx]     = d_enc[src_idx];
	asr_aln[dst_idx]    = t_en[src_idx];
}

kernel void kokoro_upsample_nearest2_f32(device const float          *in_ct  [[buffer(0)]],
					 device float                *out_ct [[buffer(1)]],
					 constant KokoroUpsampleParams &p    [[buffer(2)]],
					 uint2 gid                           [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.out_len || c >= p.channels)
		return;
	out_ct[ulong(c) * ulong(p.out_len) + ulong(t)] =
		in_ct[ulong(c) * ulong(p.in_len) + ulong(t >> 1)];
}

kernel void kokoro_scale_add_f32(device const float          *src [[buffer(0)]],
				 device float                *dst [[buffer(1)]],
				 constant KokoroScaleAddParams &p [[buffer(2)]],
				 uint gid                         [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = dst[gid] * p.scale_dst + src[gid] * p.scale_src;
}

kernel void kokoro_copy_offset_f32(device const float            *src [[buffer(0)]],
				   device float                  *dst [[buffer(1)]],
				   constant KokoroCopyOffsetParams &p [[buffer(2)]],
				   uint gid                           [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[ulong(p.dst_offset) + ulong(gid)] = src[gid];
}

kernel void kokoro_sinegen_phase_f32(device const float         *f0_curve    [[buffer(0)]],
				     device float2              *phase_start [[buffer(1)]],
				     constant KokoroSineGenParams &p         [[buffer(2)]],
				     uint tid                                [[thread_index_in_threadgroup]])
{
	if (tid >= TTS_EXTRA_HARMONICS)
		return;

	const float h_mul = float(tid + 1u) / float(p.sample_rate);
	float hi = 0.0f;
	float lo = 0.0f;
	for (uint u = 0u; u < p.t_f0; u++) {
		phase_start[ulong(u) * ulong(TTS_EXTRA_HARMONICS) + ulong(tid)] = float2(hi, lo);
		const float inc      = f0_curve[u] * h_mul;
		const float inc_frac = inc - floor(inc);
		float p_hi, p_lo, s_hi, s_lo;
		tts_extra_two_prod(float(p.upp), inc_frac, p_hi, p_lo);
		tts_extra_two_sum(hi, p_hi, s_hi, s_lo);
		s_lo += lo + p_lo;
		tts_extra_two_sum(s_hi, s_lo, hi, lo);
		hi -= floor(hi);
	}
}

kernel void kokoro_sinegen_f32(device const float         *f0_curve    [[buffer(0)]],
			       device const float2        *phase_start [[buffer(1)]],
			       device const float         *noise_raw   [[buffer(2)]],
			       device const float         *src_w       [[buffer(3)]],
			       device const float         *src_b       [[buffer(4)]],
			       device float               *sine_merged [[buffer(5)]],
			       constant KokoroSineGenParams &p         [[buffer(6)]],
			       uint gid                                [[thread_position_in_grid]])
{
	const ulong l_audio = ulong(p.t_f0) * ulong(p.upp);
	if (ulong(gid) >= l_audio)
		return;

	const uint  u      = gid / p.upp;
	const uint  sub    = (gid % p.upp) + 1u;
	const float f0v    = f0_curve[u];
	const bool  voiced = (f0v > 10.0f);
	const float n_amp  = voiced ? 0.003f : (0.1f / 3.0f);

	float acc = src_b[0];
	for (uint h = 0u; h < TTS_EXTRA_HARMONICS; h++) {
		float hv = 0.0f;
		if (voiced) {
			const float  inc      = f0v * float(h + 1u) / float(p.sample_rate);
			const float  inc_frac = inc - floor(inc);
			const float2 ps = phase_start[ulong(u) * ulong(TTS_EXTRA_HARMONICS) + ulong(h)];
			float p_hi, p_lo, s_hi, s_lo;
			tts_extra_two_prod(float(sub), inc_frac, p_hi, p_lo);
			tts_extra_two_sum(ps.x, p_hi, s_hi, s_lo);
			const float phase      = s_hi + (s_lo + ps.y + p_lo);
			const float frac_phase = phase - floor(phase);
			hv = 0.1f * precise::sin(2.0f * TTS_EXTRA_PI * frac_phase);
		}
		if (p.has_noise != 0u)
			hv += n_amp * noise_raw[ulong(gid) * ulong(TTS_EXTRA_HARMONICS) + ulong(h)];
		acc = fma(src_w[h], hv, acc);
	}
	sine_merged[gid] = tts_extra_tanh_f32(acc);
}

kernel void kokoro_stft_reflect_f32(device const float      *y       [[buffer(0)]],
				    device const float      *win_buf [[buffer(1)]],
				    device const int4       *twiddle [[buffer(2)]],
				    device float            *out_har [[buffer(3)]],
				    constant KokoroStftParams &p     [[buffer(4)]],
				    uint2 gid                        [[thread_position_in_grid]])
{
	const uint f       = gid.x;
	const uint k       = gid.y;
	const uint n_freqs = p.n_fft / 2u + 1u;
	if (f >= p.out_frames || k >= n_freqs)
		return;

	const uint pad = p.n_fft / 2u;
	int max_exp    = -1000;
	for (uint n = 0u; n < p.n_fft; n++) {
		const uint p_idx = f * p.hop + n;
		uint       s_idx = 0u;
		if (p.n_samples > 1u) {
			if (p_idx < pad) {
				s_idx = min(pad - p_idx, p.n_samples - 1u);
			} else if (p_idx < pad + p.n_samples) {
				s_idx = p_idx - pad;
			} else {
				const uint r = p_idx - (pad + p.n_samples);
				s_idx = p.n_samples - 1u - min(r + 1u, p.n_samples - 1u);
			}
		}
		const uint bits = as_type<uint>(y[s_idx] * win_buf[n]);
		const int  eb   = int((bits >> 23) & 0xFFu);
		if (eb != 0 && eb != 255)
			max_exp = max(max_exp, eb - 127);
	}

	float re = 0.0f;
	float im = 0.0f;
	if (max_exp > -1000) {
		const int x_base = (p.n_fft <= 63u) ? 6 : ((p.n_fft <= 1023u) ? 2 : 0);
		long ar_hi = 0L;
		long ar_lo = 0L;
		long ai_hi = 0L;
		long ai_lo = 0L;
		for (uint n = 0u; n < p.n_fft; n++) {
			const uint p_idx = f * p.hop + n;
			uint       s_idx = 0u;
			if (p.n_samples > 1u) {
				if (p_idx < pad) {
					s_idx = min(pad - p_idx, p.n_samples - 1u);
				} else if (p_idx < pad + p.n_samples) {
					s_idx = p_idx - pad;
				} else {
					const uint r = p_idx - (pad + p.n_samples);
					s_idx = p.n_samples - 1u - min(r + 1u, p.n_samples - 1u);
				}
			}
			const float xw   = y[s_idx] * win_buf[n];
			const uint  bits = as_type<uint>(xw);
			const int   eb   = int((bits >> 23) & 0xFFu);
			if (eb == 0 || eb == 255)
				continue;
			const int shift = x_base + (eb - 127) - max_exp;
			if (shift <= -32)
				continue;
			long m24 = long((bits & 0x7FFFFFu) | 0x800000u);
			if ((bits & 0x80000000u) != 0u)
				m24 = -m24;
			const long xq = (shift >= 0) ? (m24 << shift) : (m24 >> (-shift));
			const int4 tw = twiddle[ulong(k) * ulong(p.n_fft) + ulong(n)];
			ar_hi += xq * long(tw.x);
			ar_lo += xq * long(tw.y);
			ai_hi += xq * long(tw.z);
			ai_lo += xq * long(tw.w);
		}
		const long ar = ar_hi + (ar_lo >> 27);
		const long ai = ai_hi + (ai_lo >> 27);
		const int  sc = max_exp - (23 + x_base + 27);
		re            = ldexp(float(ar), sc);
		im            = ldexp(float(ai), sc);
	}
	const float mag = precise::sqrt(re * re + im * im + 1.0e-9f);
	const float ph  = atan2(im, re);
	out_har[ulong(k) * ulong(p.out_frames) + ulong(f)]           = mag;
	out_har[ulong(n_freqs + k) * ulong(p.out_frames) + ulong(f)] = ph;
}

kernel void kokoro_reflect_pad1_left_f32(device const float            *in_ct  [[buffer(0)]],
					 device float                  *out_ct [[buffer(1)]],
					 constant KokoroReflectPadParams &p    [[buffer(2)]],
					 uint2 gid                             [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.out_len || c >= p.channels)
		return;
	const uint src_t = (t == 0u) ? ((p.in_len > 1u) ? 1u : 0u) : (t - 1u);
	out_ct[ulong(c) * ulong(p.out_len) + ulong(t)] =
		in_ct[ulong(c) * ulong(p.in_len) + ulong(src_t)];
}

kernel void kokoro_add_prefix_f32(device const float           *src [[buffer(0)]],
				  device float                 *dst [[buffer(1)]],
				  constant KokoroAddPrefixParams &p [[buffer(2)]],
				  uint2 gid                         [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.t_add || c >= p.channels)
		return;
	dst[ulong(c) * ulong(p.dst_len) + ulong(t)] +=
		src[ulong(c) * ulong(p.src_len) + ulong(t)];
}

kernel void kokoro_istft_overlap_add_f32(device const float       *post_ct [[buffer(0)]],
					 device float             *out_pcm [[buffer(1)]],
					 constant KokoroIstftParams &p     [[buffer(2)]],
					 uint gid                          [[thread_position_in_grid]])
{
	if (gid >= p.out_len)
		return;

	const uint  pad     = p.n_fft / 2u;
	const uint  n_freqs = p.n_fft / 2u + 1u;
	const uint  idx     = gid + pad;
	const uint  f_min   = (idx < p.n_fft) ? 0u : ((idx - p.n_fft) / p.hop + 1u);
	const uint  f_max   = min(p.n_frames - 1u, idx / p.hop);
	const float hw      = 2.0f * TTS_EXTRA_PI / float(p.n_fft);

	float ola    = 0.0f;
	float win_sq = 0.0f;

	for (uint f = f_min; f <= f_max; f++) {
		const uint  n   = idx - f * p.hop;
		const float mag0 = precise::exp(clamp(post_ct[f], -20.0f, 10.0f));
		const float ph0  = precise::sin(post_ct[ulong(n_freqs) * ulong(p.n_frames) + ulong(f)]);
		float       sum  = mag0 * precise::cos(ph0);

		for (uint k = 1u; k + 1u < n_freqs; k++) {
			const float log_m = clamp(
				post_ct[ulong(k) * ulong(p.n_frames) + ulong(f)], -20.0f, 10.0f);
			const float mk  = precise::exp(log_m);
			const float pk  = precise::sin(
				post_ct[ulong(n_freqs + k) * ulong(p.n_frames) + ulong(f)]);
			const float ang = hw * float(k * n);
			const float re  = mk * precise::cos(pk);
			const float im  = mk * precise::sin(pk);
			sum += 2.0f * (re * precise::cos(ang) - im * precise::sin(ang));
		}

		const float mag_nyq = precise::exp(clamp(
			post_ct[ulong(n_freqs - 1u) * ulong(p.n_frames) + ulong(f)], -20.0f, 10.0f));
		const float ph_nyq = precise::sin(
			post_ct[ulong(2u * n_freqs - 1u) * ulong(p.n_frames) + ulong(f)]);
		const float nyq_re = mag_nyq * precise::cos(ph_nyq);
		sum += ((n & 1u) != 0u) ? -nyq_re : nyq_re;

		const float sample = sum / float(p.n_fft);
		const float w      = 0.5f * (1.0f - precise::cos(hw * float(n)));
		ola    = fma(sample, w, ola);
		win_sq = fma(w, w, win_sq);
	}

	const float v = (win_sq > 1.0e-11f) ? (ola / win_sq) : 0.0f;
	out_pcm[gid]  = clamp(v, -1.0f, 1.0f);
}

#endif /* CINDER_METAL_TTS_EXTRA_OPS_METAL */
