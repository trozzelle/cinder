/*
 * Cinder: engine/kernels/metal4_quant_exl3.metal
 *
 * Metal 4 MetalPerformancePrimitives matmul2d kernels for the 3-plane native EXL3 format
 * (trellis + Hadamard, see quant_exl3.metal for the math and the plane layout):
 *   matmul_exl3_mpp                        dense, 64 tokens x 128 columns per threadgroup
 *   moe_grouped_gate_up_swiglu_exl3_mpp    token-grouped MoE gate/up SwiGLU (separate or fused)
 *   moe_grouped_down_exl3_mpp              token-grouped MoE down
 *
 * Everything format specific (bitstream decode, codebooks, FWHT, activation rotation, strip
 * decoder, epilogue) is the shared helper set of quant_exl3.metal, compiled here under
 * CINDER_METAL4_COMPANION (only the helpers, not the Metal 3.1 kernels). The matrix-core part
 * is two cooperative 64 x 64 matmul2d accumulators (cT_L = columns 0..63, cT_R = 64..127) over
 * K = 32 sub-steps:
 *   sh_X[4][64][32]  FP16 rotated activations of one 128-wide K macro-step, one dense BK = 32
 *                    sub-tile per matmul2d A operand (rotated by exl3_fwht_128_simd)
 *   sh_B[64][32]     FP16 decoded W_q strip (exl3_decode_tile_strip_64)
 * = 20 KiB of threadgroup memory, aliased in the epilogue by two 32-row passes over an FP32
 * [32][128] tile (16 KiB) on which exl3_fwht_128_simd applies H_N before the * svh (+ bias)
 * store. Buffer bindings match the _mma kernels of the Metal 3.1 library; tiles are
 * [64 tokens x 128 columns] instead of [32 x 128].
 *
 * A grouped gate/up threadgroup cannot hold two 64-row activation sets, so it runs the same
 * driver twice: the gate half is stored into sorted_act, the up half then fuses
 * silu(gate) * up in place. Both calls map every (row, column) element to the same thread.
 */
#ifndef CINDER_ENGINE_METAL4_QUANT_EXL3_METAL
#define CINDER_ENGINE_METAL4_QUANT_EXL3_METAL

#include "metal/quant/quant_exl3.metal"

constant uint EXL3_MPP_A_TILE      = 64u * 32u; /* one BK = 32 activation sub-tile (halves) */
constant uint EXL3_MPP_SMEM_FLOATS = (4u * 64u * 32u + 64u * 32u) / 2u;

static_assert(EXL3_MPP_A_TILE == MPP_TILE_ELEMS && MPP_LD == 32u,
	      "EXL3 MPP sub-tiles must match the dense matmul2d tensor_inline tile geometry");
static_assert(EXL3_MPP_SMEM_FLOATS * 4u >= 32u * 128u * 4u,
	      "EXL3 MPP K-loop tiles must cover the FP32 [32][128] epilogue tile");

inline void exl3_mpp_gemm_block128(thread const Exl3Operand &op,
				   device const float       *X,
				   uint                      m0,
				   uint                      M,
				   uint                      K,
				   uint                      n0,
				   uint                      R,
				   device float             *Y,
				   device const float       *bias,
				   uint                      has_bias,
				   uint                      epi_mode,
				   threadgroup float        *sh_mem,
				   uint                      sg,
				   uint                      lane)
{
	using tile_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
	constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
		64, 64, 32, false, true, false,
		mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
	mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> mm;

	threadgroup half *sh_X = (threadgroup half *)sh_mem;
	threadgroup half *sh_B = sh_X + 4u * EXL3_MPP_A_TILE;
	tile_t tB(sh_B, extents<int32_t, 32, 64>());
	auto cT_L = mm.get_destination_cooperative_tensor<tile_t, tile_t, float>();
	auto cT_R = mm.get_destination_cooperative_tensor<tile_t, tile_t, float>();

	#pragma unroll
	for (uint16_t i = 0; i < cT_L.get_capacity(); ++i) {
		if (cT_L.is_valid_element(i))
			cT_L[i] = 0.0f;
	}
	#pragma unroll
	for (uint16_t i = 0; i < cT_R.get_capacity(); ++i) {
		if (cT_R.is_valid_element(i))
			cT_R[i] = 0.0f;
	}

	const uint nt0 = (op.col_off + n0) >> 4;
	const Exl3LaneDesc lane_desc = exl3_make_lane_desc(op.halves, lane);
	for (uint k0 = 0u; k0 < K; k0 += 128u) {
		float s[4];
		exl3_load_suh4(op.suh, op.suh_dtype, k0, lane, s);
		exl3_rotate_rows128<16u, EXL3_MPP_A_TILE, MPP_LD>(sh_X, X, m0, M, K, k0, s, sg, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint ks = 0u; ks < 4u; ks++) {
			const uint kt = (k0 >> 4) + 2u * ks;
			tile_t tA(sh_X + ks * EXL3_MPP_A_TILE, extents<int32_t, 32, 64>());
			exl3_decode_tile_strip_64<MPP_LD>(sh_B, op.trellis, kt, nt0, op.n_tiles_total,
							  op.halves, op.codebook, lane_desc, sg, lane);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			mm.run(tA, tB, cT_L);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			exl3_decode_tile_strip_64<MPP_LD>(sh_B, op.trellis, kt, nt0 + 4u, op.n_tiles_total,
							  op.halves, op.codebook, lane_desc, sg, lane);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			mm.run(tA, tB, cT_R);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}

	/* Two 32-row passes over one FP32 [32][128] tile that aliases sh_X / sh_B. */
	threadgroup float *sh_C = sh_mem;
	for (uint pass = 0u; pass < 2u; pass++) {
		threadgroup_barrier(mem_flags::mem_threadgroup);
		#pragma unroll
		for (uint16_t i = 0; i < cT_L.get_capacity(); ++i) {
			if (cT_L.is_valid_element(i)) {
				const auto idx = cT_L.get_multidimensional_index(i);
				const uint col = uint(idx[0]);
				const uint row = uint(idx[1]);
				if ((row >> 5) == pass)
					sh_C[(row & 31u) * 128u + col] = cT_L[i];
			}
		}
		#pragma unroll
		for (uint16_t i = 0; i < cT_R.get_capacity(); ++i) {
			if (cT_R.is_valid_element(i)) {
				const auto idx = cT_R.get_multidimensional_index(i);
				const uint col = 64u + uint(idx[0]);
				const uint row = uint(idx[1]);
				if ((row >> 5) == pass)
					sh_C[(row & 31u) * 128u + col] = cT_R[i];
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		exl3_epilogue_rows(sh_C, m0 + 32u * pass, M, n0, R, op, Y, bias, has_bias, epi_mode, sg, lane);
	}
}

/* Grid: (N_pad / 128, ceil(n_tokens / 64), 1) TGs, 128 threads. */
kernel void matmul_exl3_mpp(device const float            *X       [[buffer(0)]],
			    device const uchar            *trellis [[buffer(1)]],
			    device const uchar            *suh     [[buffer(2)]],
			    device const uchar            *svh     [[buffer(3)]],
			    device const float            *bias    [[buffer(4)]],
			    device float                  *Y       [[buffer(5)]],
			    constant MetalExl3MatmulParams &p      [[buffer(6)]],
			    uint2 tgid                             [[threadgroup_position_in_grid]],
			    uint  sg                               [[simdgroup_index_in_threadgroup]],
			    uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup float4 sh_mem4[EXL3_MPP_SMEM_FLOATS / 4u];
	const uint n0 = tgid.x * 128u;
	const uint m0 = tgid.y * MPP_BM;
	if (n0 >= p.N_pad || m0 >= p.n_tokens)
		return;
	const Exl3Operand op = exl3_make_operand(trellis, suh, svh, 0ul, 0ul, 0ul,
						 p.suh_dtype, p.svh_dtype,
						 exl3_resolve_halves(p.halves),
						 exl3_resolve_codebook(p.codebook),
						 p.N_pad >> 4, 0u);
	exl3_mpp_gemm_block128(op, X, m0, p.n_tokens, p.K, n0, p.R, Y, bias, p.has_bias,
			       EXL3_EPI_STORE, (threadgroup float *)sh_mem4, sg, lane);
}

/*
 * Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 64 rows of one local expert per
 * threadgroup). moe_group_tokens sizes the grid for 64-column tiles; EXL3 blocks are 128
 * columns wide, so the odd x threadgroups exit and the even ones cover 128 columns each. The
 * down weight rides in the gate_* fields of MetalExl3MoeGroupedParams.
 */
kernel void moe_grouped_gate_up_swiglu_exl3_mpp(
		device const float                *sorted_x   [[buffer(0)]],
		device const uchar                *gate_trel  [[buffer(1)]],
		device const uchar                *gate_suh   [[buffer(2)]],
		device const uchar                *gate_svh   [[buffer(3)]],
		device const uchar                *up_trel    [[buffer(4)]],
		device const uchar                *up_suh     [[buffer(5)]],
		device const uchar                *up_svh     [[buffer(6)]],
		device const MetalMoeTileDesc     *tile_map   [[buffer(7)]],
		device float                      *sorted_act [[buffer(8)]],
		constant MetalExl3MoeGroupedParams &p         [[buffer(9)]],
		uint2 tgid                                     [[threadgroup_position_in_grid]],
		uint  sg                                       [[simdgroup_index_in_threadgroup]],
		uint  lane                                     [[thread_index_in_simdgroup]])
{
	threadgroup float4 sh_mem4[EXL3_MPP_SMEM_FLOATS / 4u];
	if ((tgid.x & 1u) != 0u)
		return;
	const uint n0 = (tgid.x >> 1) * 128u;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	const ulong le      = ulong(td.local_exp);
	const uint  col_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	const uint  ntn     = p.N_pad >> 4;
	const Exl3Operand g = exl3_make_operand(gate_trel, gate_suh, gate_svh,
						le * p.gate_trel_stride, le * p.gate_suh_stride,
						le * p.gate_svh_stride, p.gate_suh_dtype, p.gate_svh_dtype,
						exl3_resolve_halves(p.gate_halves),
						exl3_resolve_codebook(p.gate_codebook), ntn, 0u);
	const Exl3Operand u = exl3_make_operand(up_trel, up_suh, up_svh,
						le * p.up_trel_stride, le * p.up_suh_stride,
						le * p.up_svh_stride, p.up_suh_dtype, p.up_svh_dtype,
						exl3_resolve_halves(p.up_halves),
						exl3_resolve_codebook(p.up_codebook), ntn, col_off);
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device float       *Yt = sorted_act + ulong(td.m_start) * ulong(p.R);
	threadgroup float  *sh_mem = (threadgroup float *)sh_mem4;

	exl3_mpp_gemm_block128(g, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_STORE,
			       sh_mem, sg, lane);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	exl3_mpp_gemm_block128(u, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_SWIGLU,
			       sh_mem, sg, lane);
}

kernel void moe_grouped_down_exl3_mpp(
		device const float                *sorted_act [[buffer(0)]],
		device const uchar                *down_trel  [[buffer(1)]],
		device const uchar                *down_suh   [[buffer(2)]],
		device const uchar                *down_svh   [[buffer(3)]],
		device const MetalMoeTileDesc     *tile_map   [[buffer(4)]],
		device float                      *sorted_out [[buffer(5)]],
		constant MetalExl3MoeGroupedParams &p         [[buffer(6)]],
		uint2 tgid                                     [[threadgroup_position_in_grid]],
		uint  sg                                       [[simdgroup_index_in_threadgroup]],
		uint  lane                                     [[thread_index_in_simdgroup]])
{
	threadgroup float4 sh_mem4[EXL3_MPP_SMEM_FLOATS / 4u];
	if ((tgid.x & 1u) != 0u)
		return;
	const uint n0 = (tgid.x >> 1) * 128u;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	const ulong le = ulong(td.local_exp);
	const Exl3Operand d = exl3_make_operand(down_trel, down_suh, down_svh,
						le * p.gate_trel_stride, le * p.gate_suh_stride,
						le * p.gate_svh_stride, p.gate_suh_dtype, p.gate_svh_dtype,
						exl3_resolve_halves(p.gate_halves),
						exl3_resolve_codebook(p.gate_codebook), p.N_pad >> 4, 0u);
	device const float *Xt = sorted_act + ulong(td.m_start) * ulong(p.K);
	device float       *Yt = sorted_out + ulong(td.m_start) * ulong(p.R);
	exl3_mpp_gemm_block128(d, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_STORE,
			       (threadgroup float *)sh_mem4, sg, lane);
}

#endif /* CINDER_ENGINE_METAL4_QUANT_EXL3_METAL */
