/*
 * Cinder: engine/kernels/quant_fitq.metal
 *
 * Native zero-copy 2-4 plane FITQ v1.0 (WeightFormat::Fitq) Metal kernels:
 *   - Normative 7-code SWAR decoder (t2, t2p5, t3 SyAv; t3p5, t4, t5, t6
 *     split-trellis Q2/Q3) + plain8 + int8row + packedrow.
 *   - Standalone power-of-2 Sylvester Hadamard input rotation (rot_in 1..4096)
 *     and in-threadgroup / epilogue output rotation (rot_out 1..128).
 *   - Metal 3.1 GEMV, 32x64 MMA (metal_mma.metal), embeddings (int8row /
 *     packedrow), and uniform + mixed-code MoE (gate_up SwiGLU & down reduce).
 *   - Shared tile loader exposed under CINDER_METAL4_COMPANION for
 *     metal4_quant_fitq.metal (Metal 4 MPP 64x64 matmul2d).
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_METAL
#define CINDER_ENGINE_QUANT_FITQ_METAL

constant uint FITQ_KIND_PACKED    = 0u;
constant uint FITQ_KIND_PLAIN8    = 1u;
constant uint FITQ_KIND_INT8ROW   = 2u;
constant uint FITQ_KIND_PACKEDROW = 3u;

constant uint FITQ_CODE_T2        = 1u;
constant uint FITQ_CODE_T2P5      = 2u;
constant uint FITQ_CODE_T3        = 3u;
constant uint FITQ_CODE_T3P5      = 4u;
constant uint FITQ_CODE_T4        = 5u;
constant uint FITQ_CODE_T5        = 6u;
constant uint FITQ_CODE_T6        = 7u;

constant uint FITQ_FLAG_MIXED_EXP = 1u << 15;

constant uint FITQ_SYAV_K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant uint FITQ_K0[4]     = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint FITQ_K1[4]     = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

/* 16-byte inline header at plane0 + local_exp * stride when FITQ_FLAG_MIXED_EXP is set. */
struct FitqDeviceExpertMeta {
	uint flags;
	uint unit_f32_bits;
	uint payload_bytes;
	uint w_words;
};

inline float fitq_centre_f32(uint code)
{
	switch (code) {
	case FITQ_CODE_T2:
	case FITQ_CODE_T2P5:
	case FITQ_CODE_T3:   return 32347.0f * (1.0f / 256.0f);
	case FITQ_CODE_T3P5: return 5376.0f  * (1.0f / 256.0f);
	case FITQ_CODE_T4:   return 7296.0f  * (1.0f / 256.0f);
	case FITQ_CODE_T5:   return 29312.0f * (1.0f / 256.0f);
	case FITQ_CODE_T6:   return 28800.0f * (1.0f / 256.0f);
	default:             return 0.0f;
	}
}

inline uint fitq_window_tile32(device const uint *w, uint nw, uint e)
{
	const uint B     = nw << 5;
	const uint start = (e >= 32u) ? (e - 32u) : (e + B - 32u);
	const uint wi    = start >> 5;
	const uint bo    = start & 31u;
	const uint a     = w[wi];
	if (bo == 0u)
		return a;
	const uint wn = (wi + 1u == nw) ? 0u : (wi + 1u);
	return (a << bo) | (w[wn] >> (32u - bo));
}

inline uint fitq_window_tile24(device const uint *w, uint nw, uint e)
{
	const uint B     = nw << 5;
	const uint start = (e >= 24u) ? (e - 24u) : (e + B - 24u);
	const uint wi    = start >> 5;
	const uint bo    = start & 31u;
	const uint a     = w[wi];
	if (bo <= 8u)
		return (a >> (8u - bo)) & 0xFFFFFFu;
	const uint wn = (wi + 1u == nw) ? 0u : (wi + 1u);
	return ((a << (bo - 8u)) | (w[wn] >> (40u - bo))) & 0xFFFFFFu;
}

inline uint fitq_fine_word(device const uint *wf, uint t, uint f_bits)
{
	if (f_bits == 2u)
		return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
	if (f_bits == 3u) {
		const uint g = t >> 3;
		const uint s = t & 7u;
		switch (s) {
		case 0u: return wf[3u * g + 0u] & 0x07070707u;
		case 1u: return (wf[3u * g + 0u] >> 3) & 0x07070707u;
		case 2u: return wf[3u * g + 1u] & 0x07070707u;
		case 3u: return (wf[3u * g + 1u] >> 3) & 0x07070707u;
		case 4u: return wf[3u * g + 2u] & 0x07070707u;
		case 5u: return (wf[3u * g + 2u] >> 3) & 0x07070707u;
		case 6u: return ((wf[3u * g + 0u] >> 6) & 0x03030303u) |
				((wf[3u * g + 1u] >> 4) & 0x04040404u);
		default: return ((wf[3u * g + 1u] >> 7) & 0x01010101u) |
				((wf[3u * g + 2u] >> 5) & 0x06060606u);
		}
	}
	const uint u = wf[t >> 1];
	return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
}

/* Decode 4 uint8 weights for step t in [0, 64) of one 16x16 FITQ tile (bit-exact to quant_fitq.cpp). */
inline uint fitq_decode_tile_step(device const uint *w, uint code, uint t)
{
	const uint ph = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const uint nw = (code == FITQ_CODE_T2) ? 16u : ((code == FITQ_CODE_T2P5) ? 20u : 24u);
		const uint x  = fitq_window_tile32(w, nw, (t + 1u) * kS);
		const uint r1 = x * FITQ_SYAV_K[ph];
		const uint y  = r1 & 0x87878787u;
		return (y + (y << 4)) + r1;
	}
	if (code == FITQ_CODE_T3P5) {
		const uint x  = fitq_window_tile24(w, 12u, (t + 1u) * 6u);
		const uint A  = x * FITQ_K0[ph];
		const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
		const uint fv = fitq_fine_word(w + 12u, t, 2u);
		return cv + (fv << 2);
	}
	const uint x  = fitq_window_tile32(w, 16u, (t + 1u) * 8u);
	const uint A  = x * FITQ_K0[ph];
	const uint B  = x * FITQ_K1[ph];
	const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
	if (code == FITQ_CODE_T4) {
		const uint fv = fitq_fine_word(w + 16u, t, 2u);
		return cv + (fv << 2);
	}
	if (code == FITQ_CODE_T5) {
		const uint fv = fitq_fine_word(w + 16u, t, 3u);
		return (cv << 2) + 7u * fv;
	}
	/* FITQ_CODE_T6 */
	const uint fv = fitq_fine_word(w + 16u, t, 4u);
	return (cv << 2) + 3u * fv;
}

/* General circular bit-window extractor for packedrow short tail rings (32*m values). */
inline uint fitq_ring_bit(device const uint *w, int B, int x)
{
	int m = x % B;
	if (m < 0)
		m += B;
	const uint ux = uint(m);
	return (w[ux >> 5] >> (31u - (ux & 31u))) & 1u;
}

inline uint fitq_ring_window(device const uint *w, int B, int e, uint L)
{
	uint s = 0u;
	for (uint i = 0u; i < L; i++)
		s = (s << 1) | fitq_ring_bit(w, B, e - int(L) + int(i));
	return s;
}

inline uint fitq_decode_ring_step(device const uint *w, uint code, uint nvals, uint t)
{
	const uint n_steps = nvals >> 2;
	const uint ph = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const int  B  = int(n_steps * kS);
		const uint x  = fitq_ring_window(w, B, int((t + 1u) * kS), 32u);
		const uint r1 = x * FITQ_SYAV_K[ph];
		const uint y  = r1 & 0x87878787u;
		return (y + (y << 4)) + r1;
	}
	const uint kS_c = (code == FITQ_CODE_T3P5) ? 6u : 8u;
	const uint L    = (code == FITQ_CODE_T3P5) ? 24u : 32u;
	const int  B_c  = int(n_steps * kS_c);
	const uint W_c  = (uint(B_c) + 31u) >> 5;
	const uint x    = fitq_ring_window(w, B_c, int((t + 1u) * kS_c), L);
	const uint A    = x * FITQ_K0[ph];
	if (code == FITQ_CODE_T3P5) {
		const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
		const uint fv = fitq_fine_word(w + W_c, t, 2u);
		return cv + (fv << 2);
	}
	const uint B  = x * FITQ_K1[ph];
	const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
	if (code == FITQ_CODE_T4)
		return cv + (fitq_fine_word(w + W_c, t, 2u) << 2);
	if (code == FITQ_CODE_T5)
		return (cv << 2) + 7u * fitq_fine_word(w + W_c, t, 3u);
	return (cv << 2) + 3u * fitq_fine_word(w + W_c, t, 4u);
}

/*
 * Shared B-tile loader for Metal 3.1 MMA (LD=36) and Metal 4 MPP (LD=32):
 * Decodes [n_valid <= 64 rows] x [32 K columns] of rotated-basis weights W_tilde
 * into sh_B[r * LD + c] (zero-padded OOB). Supports all 4 FITQ kinds.
 */
template <typename T, uint LD>
inline void fitq_load_b_tile(threadgroup T        *sh_B,
			     device const uchar   *W,
			     device const half    *s_row,
			     uint                  row_first,
			     uint                  n_valid,
			     uint                  k0,
			     uint                  K,
			     uint                  w_row_bytes,
			     uint                  kind,
			     uint                  code,
			     float                 unit_f32,
			     uint                  w_words,
			     uint                  tid)
{
	/* 128 threads cooperatively decode 64 rows x 8 groups of 4 cols = 512 4-element groups (4 groups/thread). */
	const float centre = (kind == FITQ_KIND_PACKED || kind == FITQ_KIND_PACKEDROW)
				     ? fitq_centre_f32(code)
				     : 128.0f;
	for (uint idx = tid; idx < 64u * 8u; idx += 128u) {
		const uint rr = idx >> 3;         /* 0..63 */
		const uint cg = idx & 7u;         /* 0..7 (each group = 4 cols) */
		const uint r  = row_first + rr;
		const uint c0 = cg * 4u;
		const uint k  = k0 + c0;
		if (rr >= n_valid || k >= K) {
			sh_B[rr * LD + c0 + 0u] = T(0.0f);
			sh_B[rr * LD + c0 + 1u] = T(0.0f);
			sh_B[rr * LD + c0 + 2u] = T(0.0f);
			sh_B[rr * LD + c0 + 3u] = T(0.0f);
			continue;
		}
		const float sr = float(s_row[r]);
		if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
			device const uchar *rp = W + ulong(r) * ulong(w_row_bytes) + ulong(k);
			sh_B[rr * LD + c0 + 0u] = (k + 0u < K) ? T(sr * float(int(rp[0]) - 128)) : T(0.0f);
			sh_B[rr * LD + c0 + 1u] = (k + 1u < K) ? T(sr * float(int(rp[1]) - 128)) : T(0.0f);
			sh_B[rr * LD + c0 + 2u] = (k + 2u < K) ? T(sr * float(int(rp[2]) - 128)) : T(0.0f);
			sh_B[rr * LD + c0 + 3u] = (k + 3u < K) ? T(sr * float(int(rp[3]) - 128)) : T(0.0f);
		} else if (kind == FITQ_KIND_PACKEDROW) {
			const uint piece_idx   = k >> 8;
			const uint in_piece    = k & 255u;
			const uint piece_start = piece_idx << 8;
			const uint piece_vals  = min(256u, K - piece_start);
			device const uint *wp  = (device const uint *)(W + ulong(r) * ulong(w_row_bytes)) +
						 ulong(piece_idx) * ulong(w_words);
			const uint step = in_piece >> 2;
			const uint qw   = (piece_vals == 256u)
						  ? fitq_decode_tile_step(wp, code, step)
						  : fitq_decode_ring_step(wp, code, piece_vals, step);
			sh_B[rr * LD + c0 + 0u] = T(((float(qw & 0xFFu)         - centre) * unit_f32) * sr);
			sh_B[rr * LD + c0 + 1u] = T(((float((qw >> 8) & 0xFFu)  - centre) * unit_f32) * sr);
			sh_B[rr * LD + c0 + 2u] = T(((float((qw >> 16) & 0xFFu) - centre) * unit_f32) * sr);
			sh_B[rr * LD + c0 + 3u] = T(((float((qw >> 24) & 0xFFu) - centre) * unit_f32) * sr);
		} else {
			const uint tr = r >> 4;
			const uint lr = r & 15u;
			const uint jt = k >> 4;
			const uint step = (lr << 2) | (cg & 3u);
			device const uint *tp = (device const uint *)(W + ulong(tr) * ulong(w_row_bytes) +
								      ulong(jt) * ulong(w_words) * 4ul);
			const uint qw = fitq_decode_tile_step(tp, code, step);
			const float q0 = float(qw & 0xFFu);
			const float q1 = float((qw >> 8) & 0xFFu);
			const float q2 = float((qw >> 16) & 0xFFu);
			const float q3 = float((qw >> 24) & 0xFFu);
			sh_B[rr * LD + c0 + 0u] = T(((q0 - centre) * unit_f32) * sr);
			sh_B[rr * LD + c0 + 1u] = T(((q1 - centre) * unit_f32) * sr);
			sh_B[rr * LD + c0 + 2u] = T(((q2 - centre) * unit_f32) * sr);
			sh_B[rr * LD + c0 + 3u] = T(((q3 - centre) * unit_f32) * sr);
		}
	}
}

#ifndef CINDER_METAL4_COMPANION

inline float fitq_sign_bit(device const uint *bits, uint idx)
{
	return ((bits[idx >> 5] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

/* In-threadgroup Sylvester FWHT over sh[0..blk-1] (blk power of 2 in 1..4096, tg_size threads). */
inline void fitq_tg_fwht(threadgroup float *sh, uint blk, uint tid, uint tg_size)
{
	if (blk <= 1u)
		return;
	for (uint h = 1u; h < blk; h <<= 1) {
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint half_blk = blk >> 1;
		for (uint p = tid; p < half_blk; p += tg_size) {
			const uint grp = p / h;
			const uint j   = p - grp * h;
			const uint i0  = grp * (h << 1) + j;
			const uint i1  = i0 + h;
			const float a  = sh[i0];
			const float b  = sh[i1];
			sh[i0] = a + b;
			sh[i1] = a - b;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float inv = rsqrt(float(blk));
	for (uint i = tid; i < blk; i += tg_size)
		sh[i] *= inv;
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

/* -------------------------------------------------------------------------- */
/* 1. Standalone input rotation pre-pass (rot_in in 1..4096)                  */
/*    Grid: (K / rot_in, n_tokens, 1), Threads: (256, 1, 1)                   */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_in(device const float            *X       [[buffer(0)]],
			   device const uint             *sign_in [[buffer(1)]],
			   device float                  *X_rot   [[buffer(2)]],
			   constant MetalFitqRotateInParams &p    [[buffer(3)]],
			   uint2 tgid                             [[threadgroup_position_in_grid]],
			   uint  tid                              [[thread_index_in_threadgroup]])
{
	const uint tok = tgid.y;
	const uint b0  = tgid.x * p.rot_in;
	if (tok >= p.n_tokens || b0 >= p.K)
		return;

	threadgroup float sh[4096];
	device const float *xrow = X + ulong(p.x_elem_offset) + ulong(tok) * ulong(p.K);
	device float       *orow = X_rot + ulong(tok) * ulong(p.K);

	for (uint i = tid; i < p.rot_in; i += 256u) {
		const uint k = b0 + i;
		float v = xrow[k];
		if (p.has_sign_in != 0u)
			v *= fitq_sign_bit(sign_in, k);
		sh[i] = v;
	}
	fitq_tg_fwht(sh, p.rot_in, tid, 256u);
	for (uint i = tid; i < p.rot_in; i += 256u)
		orow[b0 + i] = sh[i];
}

/* -------------------------------------------------------------------------- */
/* 2. In-place output inverse rotation epilogue (rot_out in 2..128)           */
/*    Grid: (R / rot_out, n_tokens, 1), Threads: (128, 1, 1)                  */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_out(device float                   *Y         [[buffer(0)]],
			    device const uint              *out_signs [[buffer(1)]],
			    device const float             *bias      [[buffer(2)]],
			    constant MetalFitqRotateOutParams &p      [[buffer(3)]],
			    uint2 tgid                                [[threadgroup_position_in_grid]],
			    uint  tid                                 [[thread_index_in_threadgroup]])
{
	const uint tok = tgid.y;
	const uint b0  = tgid.x * p.rot_out;
	if (tok >= p.n_tokens || b0 >= p.R)
		return;

	threadgroup float sh[128];
	device float *yrow = Y + ulong(p.y_elem_offset) + ulong(tok) * ulong(p.R);
	if (tid < p.rot_out)
		sh[tid] = yrow[b0 + tid];
	fitq_tg_fwht(sh, p.rot_out, tid, 128u);
	if (tid < p.rot_out) {
		const uint r = b0 + tid;
		float v = sh[tid] * fitq_sign_bit(out_signs, r);
		if (p.has_bias != 0u)
			v += bias[r];
		yrow[r] = v;
	}
}

/* -------------------------------------------------------------------------- */
/* 3. Unrotated embedding lookups: int8row (256 threads) & packedrow (64 th.) */
/*    Grid: (ceil(d_model / 256), n_tokens, 1)                                */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup_fitq_int8row(device const int             *token_ids [[buffer(0)]],
				      device const uchar           *W         [[buffer(1)]],
				      device const half            *scales    [[buffer(2)]],
				      device float                 *out       [[buffer(3)]],
				      constant MetalFitqEmbedParams &p        [[buffer(4)]],
				      uint2 tgid                              [[threadgroup_position_in_grid]],
				      uint  tid                               [[thread_index_in_threadgroup]])
{
	const uint tok = tgid.y;
	const uint col = tgid.x * 256u + tid;
	if (tok >= p.n_tokens || col >= p.d_model)
		return;
	const int id = token_ids[tok];
	if (id < 0 || uint(id) >= p.vocab_size) {
		out[ulong(tok) * ulong(p.d_model) + ulong(col)] = 0.0f;
		return;
	}
	const uint r = uint(id);
	const float sc = float(scales[r]);
	const uchar u  = W[ulong(r) * ulong(p.w_row_bytes) + ulong(col)];
	out[ulong(tok) * ulong(p.d_model) + ulong(col)] = sc * float(int(u) - 128);
}

kernel void embed_lookup_fitq_packedrow(device const int             *token_ids [[buffer(0)]],
					device const uint            *W         [[buffer(1)]],
					device const half            *scales    [[buffer(2)]],
					device float                 *out       [[buffer(3)]],
					constant MetalFitqEmbedParams &p        [[buffer(4)]],
					uint2 tgid                              [[threadgroup_position_in_grid]],
					uint  tid                               [[thread_index_in_threadgroup]])
{
	/* Each thread decodes 4 consecutive values (one step) of the row piece covering its cols. */
	const uint tok = tgid.y;
	const uint grp = tgid.x * 64u + tid; /* 4 values per thread */
	const uint col = grp * 4u;
	if (tok >= p.n_tokens || col >= p.d_model)
		return;
	const int id = token_ids[tok];
	device float *dst = out + ulong(tok) * ulong(p.d_model) + ulong(col);
	if (id < 0 || uint(id) >= p.vocab_size) {
		dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
		return;
	}
	const uint r = uint(id);
	const float sc = float(scales[r]);
	const float centre = fitq_centre_f32(p.code);
	const uint W_full = (p.code == FITQ_CODE_T2) ? 16u :
			    (p.code == FITQ_CODE_T2P5) ? 20u :
			    (p.code == FITQ_CODE_T3) ? 24u :
			    (p.code == FITQ_CODE_T3P5) ? 28u :
			    (p.code == FITQ_CODE_T4) ? 32u :
			    (p.code == FITQ_CODE_T5) ? 40u : 48u;
	const uint piece_idx = col >> 8;
	const uint in_piece  = col & 255u;
	const uint piece_start = piece_idx << 8;
	const uint piece_vals  = min(256u, p.d_model - piece_start);
	device const uint *wp  = W + ulong(r) * ulong(p.row_words) + ulong(piece_idx) * ulong(W_full);
	const uint step = in_piece >> 2;
	const uint qw = (piece_vals == 256u)
				? fitq_decode_tile_step(wp, p.code, step)
				: fitq_decode_ring_step(wp, p.code, piece_vals, step);
	dst[0] = ((float(qw & 0xFFu)         - centre) * p.unit_f32) * sc;
	dst[1] = ((float((qw >> 8) & 0xFFu)  - centre) * p.unit_f32) * sc;
	dst[2] = ((float((qw >> 16) & 0xFFu) - centre) * p.unit_f32) * sc;
	dst[3] = ((float((qw >> 24) & 0xFFu) - centre) * p.unit_f32) * sc;
}

/* -------------------------------------------------------------------------- */
/* 4. Decode / Scalar GEMV (in-TG R_out^-1 for rot_out in 1..128)             */
/*    Grid: (R / blk_rows, n_tokens, 1), Threads: (128, 1, 1)                 */
/*    blk_rows = max(4u, p.rot_out) when rot_out > 1, else 4u                 */
/* -------------------------------------------------------------------------- */

inline float fitq_dot_row_sg(device const uchar *W,
			     device const half  *s_row,
			     device const float *x_rot,
			     uint                row,
			     uint                K,
			     uint                w_row_bytes,
			     uint                kind,
			     uint                code,
			     float               unit_f32,
			     uint                w_words,
			     uint                lane)
{
	const float sr = float(s_row[row]);
	if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
		device const uchar *rp = W + ulong(row) * ulong(w_row_bytes);
		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint k = lane * 4u; k < K; k += 128u) {
			if (k + 3u < K) {
				const float x0 = x_rot[k + 0u];
				const float x1 = x_rot[k + 1u];
				const float x2 = x_rot[k + 2u];
				const float x3 = x_rot[k + 3u];
				acc_q += x0 * float(rp[k + 0u]) + x1 * float(rp[k + 1u]) +
					 x2 * float(rp[k + 2u]) + x3 * float(rp[k + 3u]);
				acc_x += x0 + x1 + x2 + x3;
			} else {
				for (uint kk = k; kk < K; kk++) {
					const float xk = x_rot[kk];
					acc_q += xk * float(rp[kk]);
					acc_x += xk;
				}
			}
		}
		acc_q = simd_sum(acc_q);
		acc_x = simd_sum(acc_x);
		return (acc_q - 128.0f * acc_x) * sr;
	}

	if (kind == FITQ_KIND_PACKEDROW) {
		device const uint *rw = (device const uint *)(W + ulong(row) * ulong(w_row_bytes));
		const uint total_steps = K >> 2;
		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint g = lane; g < total_steps; g += 32u) {
			const uint k           = g << 2;
			const uint piece_idx   = k >> 8;
			const uint in_piece    = k & 255u;
			const uint piece_start = piece_idx << 8;
			const uint piece_vals  = min(256u, K - piece_start);
			device const uint *wp  = rw + ulong(piece_idx) * ulong(w_words);
			const uint step = in_piece >> 2;
			const uint qw   = (piece_vals == 256u)
						  ? fitq_decode_tile_step(wp, code, step)
						  : fitq_decode_ring_step(wp, code, piece_vals, step);
			const float x0 = x_rot[k + 0u];
			const float x1 = x_rot[k + 1u];
			const float x2 = x_rot[k + 2u];
			const float x3 = x_rot[k + 3u];
			acc_q += x0 * float(qw & 0xFFu) +
				 x1 * float((qw >> 8) & 0xFFu) +
				 x2 * float((qw >> 16) & 0xFFu) +
				 x3 * float((qw >> 24) & 0xFFu);
			acc_x += x0 + x1 + x2 + x3;
		}
		acc_q = simd_sum(acc_q);
		acc_x = simd_sum(acc_x);
		const float centre = fitq_centre_f32(code);
		return ((acc_q - centre * acc_x) * unit_f32) * sr;
	}

	const uint tr = row >> 4;
	const uint lr = row & 15u;
	const uint n_ktiles = K >> 4;
	const uint total_steps = n_ktiles << 2;
	device const uchar *strip = W + ulong(tr) * ulong(w_row_bytes);
	float acc_q = 0.0f;
	float acc_x = 0.0f;
	for (uint g = lane; g < total_steps; g += 32u) {
		const uint jt   = g >> 2;
		const uint cg   = g & 3u;
		const uint step = (lr << 2) | cg;
		device const uint *tp = (device const uint *)(strip + ulong(jt) * ulong(w_words) * 4ul);
		const uint qw = fitq_decode_tile_step(tp, code, step);
		const uint k  = (jt << 4) + (cg << 2);
		const float x0 = x_rot[k + 0u];
		const float x1 = x_rot[k + 1u];
		const float x2 = x_rot[k + 2u];
		const float x3 = x_rot[k + 3u];
		acc_q += x0 * float(qw & 0xFFu) +
			 x1 * float((qw >> 8) & 0xFFu) +
			 x2 * float((qw >> 16) & 0xFFu) +
			 x3 * float((qw >> 24) & 0xFFu);
		acc_x += x0 + x1 + x2 + x3;
	}
	acc_q = simd_sum(acc_q);
	acc_x = simd_sum(acc_x);
	const float centre = fitq_centre_f32(code);
	return ((acc_q - centre * acc_x) * unit_f32) * sr;
}

kernel void matmul_fitq_gemv(device const float           *X_rot     [[buffer(0)]],
			     device const uchar           *W         [[buffer(1)]],
			     device const half            *s_row     [[buffer(2)]],
			     device const uint            *out_signs [[buffer(3)]],
			     device const float           *bias      [[buffer(4)]],
			     device float                 *Y         [[buffer(5)]],
			     constant MetalFitqMatmulParams &p       [[buffer(6)]],
			     uint2 tgid                              [[threadgroup_position_in_grid]],
			     uint  tid                               [[thread_index_in_threadgroup]],
			     uint  sg                                [[simdgroup_index_in_threadgroup]],
			     uint  lane                              [[thread_index_in_simdgroup]])
{
	const uint tok = tgid.y;
	if (tok >= p.n_tokens)
		return;
	const uint blk = (p.rot_out > 1u) ? p.rot_out : 4u;
	const uint b0  = tgid.x * blk;
	if (b0 >= p.R)
		return;

	device const float *xrow = X_rot + ulong(p.x_elem_offset) + ulong(tok) * ulong(p.K);
	device float       *yrow = Y + ulong(p.y_elem_offset) + ulong(tok) * ulong(p.R);
	if (p.rot_out <= 1u) {
		const uint r = b0 + sg;
		if (r >= p.R)
			return;
		float v = fitq_dot_row_sg(W, s_row, xrow, r, p.K, p.w_row_bytes,
					  p.kind, p.code, p.unit_f32, p.w_words, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				v += bias[r];
			yrow[r] = v;
		}
		return;
	}

	threadgroup float sh[128];
	for (uint rr = sg; rr < blk; rr += 4u) {
		const uint r = b0 + rr;
		const float v = (r < p.R)
			? fitq_dot_row_sg(W, s_row, xrow, r, p.K, p.w_row_bytes,
					  p.kind, p.code, p.unit_f32, p.w_words, lane)
			: 0.0f;
		if (lane == 0u)
			sh[rr] = v;
	}
	fitq_tg_fwht(sh, p.rot_out, tid, 128u);
	if (tid < p.rot_out) {
		const uint r = b0 + tid;
		if (r < p.R) {
			float v = sh[tid] * fitq_sign_bit(out_signs, r);
			if (p.has_bias != 0u)
				v += bias[r];
			yrow[r] = v;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 5. Metal 3.1 simdgroup_matrix prefill GEMM (reuses metal_mma.metal)        */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 32), 1), Threads: (128, 1, 1)      */
/* -------------------------------------------------------------------------- */

kernel void matmul_fitq_mma(device const float           *X_rot [[buffer(0)]],
			    device const uchar           *W     [[buffer(1)]],
			    device const half            *s_row [[buffer(2)]],
			    device const float           *bias  [[buffer(3)]],
			    device float                 *Y     [[buffer(4)]],
			    constant MetalFitqMatmulParams &p   [[buffer(5)]],
			    uint2 tgid                          [[threadgroup_position_in_grid]],
			    uint  tid                           [[thread_index_in_threadgroup]],
			    uint  sg                            [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_C[MMA_SMEM_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *X = X_rot + ulong(p.x_elem_offset);
	device float       *Y_out = Y + ulong(p.y_elem_offset);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, X, m0, k0, p.n_tokens, p.K, tid);
		fitq_load_b_tile<half, MMA_LD>(sh_B, W, s_row, n0, n_valid, k0, p.K,
					       p.w_row_bytes, p.kind, p.code, p.unit_f32, p.w_words, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	/* When rot_out > 1, bias is deferred to fitq_rotate_out epilogue. */
	const uint add_bias_now = (p.rot_out <= 1u) ? p.has_bias : 0u;
	metal_mma_epilogue_store(sh_C, Y_out, bias, add_bias_now, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}

/* -------------------------------------------------------------------------- */
/* 6. MoE per-(token, slot) input rotation pre-pass (uniform & mixed experts) */
/*    Grid: (max_blocks, n_tokens * top_k, 1), Threads: (256, 1, 1)           */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_in_moe(device const float              *X_in       [[buffer(0)]],
			       device const uchar              *W_exp      [[buffer(1)]],
			       device const uint               *sign_in    [[buffer(2)]],
			       device const int                *expert_ids [[buffer(3)]],
			       device float                    *X_rot      [[buffer(4)]],
			       constant MetalFitqMoeRotateParams &p        [[buffer(5)]],
			       uint2 tgid                                  [[threadgroup_position_in_grid]],
			       uint2 ntg                                   [[threadgroups_per_grid]],
			       uint  tid                                   [[thread_index_in_threadgroup]])
{
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	uint flags = p.base_flags;
	if (p.is_mixed != 0u) {
		device const FitqDeviceExpertMeta *em =
			(device const FitqDeviceExpertMeta *)(W_exp + ulong(local_exp) * p.w_exp_stride);
		flags = em->flags;
	}
	const uint rot_in = 1u << ((flags >> 6) & 0xFu);
	device const float *xrow = (p.input_is_per_slot != 0u)
		? (X_in + ulong(global_tk) * ulong(p.K))
		: (X_in + ulong(p.tok_offset + tok_local) * ulong(p.K));
	device float *orow = X_rot + ulong(p.out_elem_offset) + ulong(local_tk) * ulong(p.K);

	if (rot_in <= 1u) {
		if (tgid.x == 0u) {
			for (uint i = tid; i < p.K; i += 256u)
				orow[i] = xrow[i];
		}
		return;
	}

	const uint n_blocks = p.K / rot_in;
	device const uint *si = (device const uint *)((device const uchar *)sign_in +
						      ulong(local_exp) * p.si_exp_stride);
	threadgroup float sh[4096];
	for (uint blk_idx = tgid.x; blk_idx < n_blocks; blk_idx += ntg.x) {
		const uint b0 = blk_idx * rot_in;
		for (uint i = tid; i < rot_in; i += 256u) {
			const uint k = b0 + i;
			sh[i] = xrow[k] * fitq_sign_bit(si, k);
		}
		fitq_tg_fwht(sh, rot_in, tid, 256u);
		for (uint i = tid; i < rot_in; i += 256u)
			orow[b0 + i] = sh[i];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

/* -------------------------------------------------------------------------- */
/* 7. MoE gate+up SwiGLU (separate or fused_gate_up, uniform or mixed)        */
/*    Grid: (ceil(R / 128), n_tokens * top_k, 1), Threads: (128, 1, 1)        */
/* -------------------------------------------------------------------------- */

inline void fitq_resolve_expert(device const uchar *W_base,
				ulong               w_stride,
				uint                local_exp,
				uint                base_flags,
				uint                base_rb,
				uint                base_w_words,
				float               base_unit,
				uint                K,
				thread device const uchar *&out_w,
				thread uint               &out_kind,
				thread uint               &out_code,
				thread uint               &out_rot_out,
				thread uint               &out_rb,
				thread uint               &out_w_words,
				thread float              &out_unit)
{
	device const uchar *ebase = W_base + ulong(local_exp) * w_stride;
	if ((base_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
		device const FitqDeviceExpertMeta *em = (device const FitqDeviceExpertMeta *)ebase;
		const uint ef = em->flags;
		out_w       = ebase + 16ul;
		out_kind    = ef & 0x7u;
		out_code    = (ef >> 3) & 0x7u;
		out_rot_out = 1u << ((ef >> 10) & 0x7u);
		out_w_words = em->w_words;
		out_rb      = (out_kind == FITQ_KIND_PACKED) ? ((K >> 4) * out_w_words * 4u) : K;
		out_unit    = as_type<float>(em->unit_f32_bits);
	} else {
		out_w       = ebase;
		out_kind    = base_flags & 0x7u;
		out_code    = (base_flags >> 3) & 0x7u;
		out_rot_out = 1u << ((base_flags >> 10) & 0x7u);
		out_rb      = base_rb;
		out_w_words = base_w_words;
		out_unit    = base_unit;
	}
}

/* Apply in-TG had_{rot_out} + out_signs on sh[0..127] split into 128/rot_out sub-blocks. */
inline void fitq_tg_rot_out_128(threadgroup float *sh,
				device const uint *out_signs,
				uint               row_base,
				uint               total_rows,
				uint               rot_out,
				uint               tid)
{
	if (rot_out <= 1u)
		return;
	const uint sub_id  = tid / rot_out;
	const uint in_sub  = tid - sub_id * rot_out;
	const uint sub_off = sub_id * rot_out;
	for (uint h = 1u; h < rot_out; h <<= 1) {
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if ((in_sub & h) == 0u) {
			const float a = sh[sub_off + in_sub];
			const float b = sh[sub_off + in_sub + h];
			sh[sub_off + in_sub]     = a + b;
			sh[sub_off + in_sub + h] = a - b;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (row_base + tid < total_rows)
		sh[tid] = sh[tid] * rsqrt(float(rot_out)) * fitq_sign_bit(out_signs, row_base + tid);
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void moe_gate_up_swiglu_fitq(device const float          *X_rot      [[buffer(0)]],
				    device const uchar          *gate_w     [[buffer(1)]],
				    device const half           *gate_s     [[buffer(2)]],
				    device const uint           *gate_so    [[buffer(3)]],
				    device const uchar          *up_w       [[buffer(4)]],
				    device const half           *up_s       [[buffer(5)]],
				    device const uint           *up_so      [[buffer(6)]],
				    device const int            *expert_ids [[buffer(7)]],
				    device float                *moe_act    [[buffer(8)]],
				    constant MetalFitqMoeParams &p          [[buffer(9)]],
				    uint2 tgid                              [[threadgroup_position_in_grid]],
				    uint  tid                               [[thread_index_in_threadgroup]],
				    uint  sg                                [[simdgroup_index_in_threadgroup]],
				    uint  lane                              [[thread_index_in_simdgroup]])
{
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	const uint b0 = tgid.x * 128u;
	if (b0 >= p.R)
		return;

	device const float *xrow_g = X_rot + ulong(local_tk) * ulong(p.K);
	device const float *xrow_u = X_rot + ulong(p.up_x_elem_offset) + ulong(local_tk) * ulong(p.K);

	device const uchar *gw = nullptr;
	uint gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	float gunit = 1.0f;
	fitq_resolve_expert(gate_w, p.g_w_stride, local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    gw, gk, gc, gro, grb, gww, gunit);
	device const half *gs  = (device const half *)((device const uchar *)gate_s + ulong(local_exp) * p.g_s_stride);
	device const uint *gso = (device const uint *)((device const uchar *)gate_so + ulong(local_exp) * p.g_so_stride);

	device const uchar *uw = gw;
	uint uk = gk, uc = gc, uro = gro, urb = grb, uww = gww;
	float uunit = gunit;
	device const half *us  = gs;
	device const uint *uso = gso;
	if (p.fused_gate_up == 0u) {
		fitq_resolve_expert(up_w, p.u_w_stride, local_exp, p.u_flags,
				    p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K,
				    uw, uk, uc, uro, urb, uww, uunit);
		us  = (device const half *)((device const uchar *)up_s + ulong(local_exp) * p.u_s_stride);
		uso = (device const uint *)((device const uchar *)up_so + ulong(local_exp) * p.u_so_stride);
	}

	threadgroup float sh_g[128];
	threadgroup float sh_u[128];
	const uint up_row_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	const uint total_rows = (p.fused_gate_up != 0u) ? (2u * p.R) : p.R;
	const uint up_delta   = (uro > 1u) ? (up_row_off & (uro - 1u)) : 0u;

	if (up_delta == 0u) {
		for (uint rr = sg; rr < 128u; rr += 4u) {
			const uint r = b0 + rr;
			const float gv = (r < p.R)
				? fitq_dot_row_sg(gw, gs, xrow_g, r, p.K, grb, gk, gc, gunit, gww, lane)
				: 0.0f;
			const float uv = (r < p.R)
				? fitq_dot_row_sg(uw, us, xrow_u, up_row_off + r, p.K, urb, uk, uc, uunit, uww, lane)
				: 0.0f;
			if (lane == 0u) {
				sh_g[rr] = gv;
				sh_u[rr] = uv;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		fitq_tg_rot_out_128(sh_g, gso, b0, p.R, gro, tid);
		fitq_tg_rot_out_128(sh_u, uso, up_row_off + b0, total_rows, uro, tid);

		const uint r = b0 + tid;
		if (r < p.R)
			moe_act[ulong(global_tk) * ulong(p.R) + ulong(r)] = silu_f32(sh_g[tid]) * sh_u[tid];
		return;
	}

	/*
	 * Fused gate_up where rot_out crosses the gate/up boundary (R % rot_out != 0):
	 * compute aligned rot_out blocks from the full [2 * R, K] matrix so boundary
	 * Hadamard blocks receive all gate+up rows before splitting.
	 */
	for (uint rr = sg; rr < 128u; rr += 4u) {
		const uint r = b0 + rr;
		const float gv = (r < total_rows)
			? fitq_dot_row_sg(gw, gs, xrow_g, r, p.K, grb, gk, gc, gunit, gww, lane)
			: 0.0f;
		if (lane == 0u)
			sh_g[rr] = gv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	fitq_tg_rot_out_128(sh_g, gso, b0, total_rows, gro, tid);
	const float g_val = sh_g[tid];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint u_aligned = (up_row_off + b0) & ~(uro - 1u);
	for (uint rr = sg; rr < 128u; rr += 4u) {
		const uint r0 = u_aligned + rr;
		const uint r1 = u_aligned + 128u + rr;
		const float u0 = (r0 < total_rows)
			? fitq_dot_row_sg(uw, us, xrow_u, r0, p.K, urb, uk, uc, uunit, uww, lane)
			: 0.0f;
		const float u1 = (r1 < total_rows)
			? fitq_dot_row_sg(uw, us, xrow_u, r1, p.K, urb, uk, uc, uunit, uww, lane)
			: 0.0f;
		if (lane == 0u) {
			sh_g[rr] = u0;
			sh_u[rr] = u1;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	fitq_tg_rot_out_128(sh_g, uso, u_aligned, total_rows, uro, tid);
	fitq_tg_rot_out_128(sh_u, uso, u_aligned + 128u, total_rows, uro, tid);

	const uint u_idx = up_delta + tid;
	const float u_val = (u_idx < 128u) ? sh_g[u_idx] : sh_u[u_idx - 128u];
	const uint r = b0 + tid;
	if (r < p.R)
		moe_act[ulong(global_tk) * ulong(p.R) + ulong(r)] = silu_f32(g_val) * u_val;
}

/* -------------------------------------------------------------------------- */
/* 8. MoE down + atomic-free weighted reduction (uniform or mixed experts)    */
/*    Grid: (ceil(R / 128), n_tokens, 1), Threads: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

kernel void moe_down_weighted_reduce_fitq(device const float          *act_rot        [[buffer(0)]],
					  device const uchar          *down_w         [[buffer(1)]],
					  device const half           *down_s         [[buffer(2)]],
					  device const uint           *down_so        [[buffer(3)]],
					  device const int            *expert_ids     [[buffer(4)]],
					  device const float          *expert_weights [[buffer(5)]],
					  device float                *out_buf        [[buffer(6)]],
					  constant MetalFitqMoeParams &p              [[buffer(7)]],
					  uint2 tgid                                  [[threadgroup_position_in_grid]],
					  uint  tid                                   [[thread_index_in_threadgroup]],
					  uint  sg                                    [[simdgroup_index_in_threadgroup]],
					  uint  lane                                  [[thread_index_in_simdgroup]])
{
	const uint tok_local = tgid.y;
	if (tok_local >= p.n_tokens)
		return;
	const uint b0 = tgid.x * 128u;
	if (b0 >= p.R)
		return;

	threadgroup float sh[128];
	float accum = 0.0f;
	const uint tok_global = p.tok_offset + tok_local;

	for (uint slot = 0u; slot < p.top_k; slot++) {
		const uint global_tk = tok_global * p.top_k + slot;
		const int  exp_id    = expert_ids[global_tk];
		if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
			continue;
		const uint local_exp = uint(exp_id) - p.exp_start;
		const uint local_tk  = tok_local * p.top_k + slot;
		device const float *xrow = act_rot + ulong(local_tk) * ulong(p.K);

		device const uchar *dw = nullptr;
		uint dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
		float dunit = 1.0f;
		fitq_resolve_expert(down_w, p.g_w_stride, local_exp, p.g_flags,
				    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
				    dw, dk, dc, dro, drb, dww, dunit);
		device const half *ds  = (device const half *)((device const uchar *)down_s + ulong(local_exp) * p.g_s_stride);
		device const uint *dso = (device const uint *)((device const uchar *)down_so + ulong(local_exp) * p.g_so_stride);

		for (uint rr = sg; rr < 128u; rr += 4u) {
			const uint r = b0 + rr;
			const float v = (r < p.R)
				? fitq_dot_row_sg(dw, ds, xrow, r, p.K, drb, dk, dc, dunit, dww, lane)
				: 0.0f;
			if (lane == 0u)
				sh[rr] = v;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		fitq_tg_rot_out_128(sh, dso, b0, p.R, dro, tid);
		accum += expert_weights[global_tk] * sh[tid];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const uint r = b0 + tid;
	if (r < p.R)
		out_buf[ulong(tok_global) * ulong(p.R) + ulong(r)] = accum;
}

#endif /* !CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_FITQ_METAL */
