/*
 * Cinder: engine/quant_fitq.cpp
 *
 * Native FITQ v1.0 (WeightFormat::Fitq) CPU reference oracle:
 *   - Normative 7-code trellis decoder (t2, t2p5, t3 SyAv; t3p5, t4, t5, t6
 *     split-trellis Q2/Q3), bit-exact to FORMAT.md §6.6.
 *   - General power-of-2 Sylvester Hadamard transform (rot_in 1..4096, rot_out 1..128).
 *   - Strict WeightBundle validator, row/expert slicer (including mixed-expert
 *     FitqExpertMeta unwrapping), original-basis fp64->fp32 row dequantizer,
 *     and QuantCpuOps registry handler.
 *
 * The bit-stream and SWAR decoders are a modified port of the FITQ FORMAT.md §6.6 C99 reference
 * decoder, Copyright 2026 Morrowmake, Apache-2.0 (THIRD_PARTY_LICENSES.md §4, LICENSES/NOTICE-FITQ.txt).
 */

#include "quant/quant_fitq.h"
#include "quant/ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace cinder {
namespace {

constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

constexpr FitqCodeSpec kCodeSpecs[] = {
	{FitqCode::T2,   "t2",    4u, 32u,  8u, 16u, 32347, 0u, 0u, 0u, 0u, 0u},
	{FitqCode::T2p5, "t2p5",  5u, 32u, 10u, 20u, 32347, 0u, 0u, 0u, 0u, 0u},
	{FitqCode::T3,   "t3",    6u, 32u, 12u, 24u, 32347, 0u, 0u, 0u, 0u, 0u},
	{FitqCode::T3p5, "t3p5",  7u, 24u, 14u, 28u,  5376, 6u, 2u, 1u, 1u, 4u},
	{FitqCode::T4,   "t4",    8u, 32u, 16u, 32u,  7296, 8u, 2u, 0u, 1u, 4u},
	{FitqCode::T5,   "t5",   10u, 32u, 20u, 40u, 29312, 8u, 3u, 0u, 4u, 7u},
	{FitqCode::T6,   "t6",   12u, 32u, 24u, 48u, 28800, 8u, 4u, 0u, 4u, 3u},
};

/* -------------------------------------------------------------------------- */
/* Normative FITQ v1.0 bit-stream & SWAR decoders (FORMAT.md §6.6, Apache-2.0) */
/* -------------------------------------------------------------------------- */

inline uint32_t stream_bit(const uint32_t *w, int64_t B, int64_t x)
{
	x %= B;
	if (x < 0)
		x += B;
	const uint64_t ux = static_cast<uint64_t>(x);
	return (w[ux >> 5] >> (31u - (ux & 31u))) & 1u;
}

inline uint32_t window_bits(const uint32_t *w, int64_t B, int64_t e, uint32_t L)
{
	uint32_t s = 0u;
	for (uint32_t i = 0u; i < L; i++)
		s = (s << 1) | stream_bit(w, B, e - static_cast<int64_t>(L) + static_cast<int64_t>(i));
	return s;
}

inline uint32_t word_syav(uint32_t x, uint32_t t)
{
	const uint32_t r1 = x * kFitqSyavK[t & 3u];
	return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint32_t coarse_q2(uint32_t x, uint32_t phase)
{
	const uint32_t A = x * kFitqK0[phase & 3u];
	return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t coarse_q3(uint32_t x, uint32_t phase)
{
	const uint32_t A = x * kFitqK0[phase & 3u];
	const uint32_t B = x * kFitqK1[phase & 3u];
	return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t fine_word(const uint32_t *wf, uint32_t t, uint32_t f_bits)
{
	if (f_bits == 2u)
		return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
	if (f_bits == 3u) {
		const uint32_t g = t >> 3;
		const uint32_t s = t & 7u;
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
	if (f_bits == 4u) {
		const uint32_t u = wf[t >> 1];
		return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
	}
	return 0u;
}

inline uint32_t read_u32_plane(const uint8_t *base, uint64_t word_idx)
{
	return read_u32_le(base + word_idx * 4u);
}

inline double sign_bit_f64(const uint8_t *bits_base, uint64_t idx)
{
	const uint32_t w = read_u32_plane(bits_base, idx >> 5);
	return ((w >> (idx & 31u)) & 1u) ? -1.0 : 1.0;
}

/* Decode one rotated-basis row r (in [0, R)) of a non-mixed Packed or Plain8 bundle into fp32. */
void decode_rotated_row_f32(const WeightBundle &wb,
			    uint64_t row_idx,
			    uint64_t K,
			    float *dst)
{
	const FitqKind kind = fitq_kind_from_flags(wb.format_flags);
	const float s_row = f16_to_f32(read_u16_le(wb.planes[1].data + row_idx * 2u));

	if (kind == FitqKind::Plain8 || kind == FitqKind::Int8Row) {
		const uint8_t *row = wb.planes[0].data + row_idx * wb.planes[0].row_bytes;
		for (uint64_t c = 0u; c < K; c++)
			dst[c] = s_row * static_cast<float>(static_cast<int32_t>(row[c]) - 128);
		return;
	}

	const FitqCodeSpec *spec = fitq_code_spec(fitq_code_from_flags(wb.format_flags));
	if (!spec) {
		std::memset(dst, 0, static_cast<size_t>(K) * sizeof(float));
		return;
	}
	const float centre = static_cast<float>(spec->centre256) * (1.0f / 256.0f);
	const float unit   = fitq_unit_from_bits(fitq_meta0_unit_bits(wb.format_meta[0]));

	if (kind == FitqKind::PackedRow) {
		const uint32_t S = fitq_meta0_words(wb.format_meta[0]);
		const uint8_t *row_bytes_ptr = wb.planes[0].data + row_idx * wb.planes[0].row_bytes;
		uint32_t wbuf[48] = {};
		uint8_t  qbuf[256];
		uint64_t pos = 0u;
		uint32_t word_off = 0u;
		while (pos + 256u <= K) {
			for (uint32_t i = 0u; i < spec->W; i++)
				wbuf[i] = read_u32_plane(row_bytes_ptr, word_off + i);
			fitq_decode_ring(*spec, wbuf, 256u, qbuf);
			for (uint32_t i = 0u; i < 256u; i++)
				dst[pos + i] = ((static_cast<float>(qbuf[i]) - centre) * unit) * s_row;
			pos += 256u;
			word_off += spec->W;
		}
		if (pos < K) {
			const uint32_t rem = static_cast<uint32_t>(K - pos);
			if ((rem & 31u) != 0u || S < word_off) {
				std::memset(dst + pos, 0, static_cast<size_t>(rem) * sizeof(float));
				return;
			}
			const uint32_t tw = S - word_off;
			std::memset(wbuf, 0, sizeof(wbuf));
			for (uint32_t i = 0u; i < tw && i < 48u; i++)
				wbuf[i] = read_u32_plane(row_bytes_ptr, word_off + i);
			fitq_decode_ring(*spec, wbuf, rem, qbuf);
			for (uint32_t i = 0u; i < rem; i++)
				dst[pos + i] = ((static_cast<float>(qbuf[i]) - centre) * unit) * s_row;
		}
		return;
	}

	/* FitqKind::Packed: row-major 16x16 tiles */
	const uint64_t eff_row  = row_idx + wb.planes[0].tile_row_phase;
	const uint64_t tile_row = eff_row / kFitqTileDim;
	const uint32_t in_tile_r = static_cast<uint32_t>(eff_row % kFitqTileDim);
	const uint64_t n_ktiles = K / kFitqTileDim;
	const uint8_t *strip    = wb.planes[0].data + tile_row * wb.planes[0].row_bytes;
	uint32_t wbuf[48] = {};
	uint8_t  qbuf[256];
	for (uint64_t jt = 0u; jt < n_ktiles; jt++) {
		const uint8_t *tp = strip + jt * static_cast<uint64_t>(spec->W) * 4u;
		for (uint32_t i = 0u; i < spec->W; i++)
			wbuf[i] = read_u32_plane(tp, i);
		fitq_decode_tile(*spec, wbuf, qbuf);
		const uint8_t *qrow = qbuf + static_cast<size_t>(in_tile_r) * kFitqTileDim;
		float *out_seg = dst + jt * kFitqTileDim;
		for (uint32_t c = 0u; c < kFitqTileDim; c++)
			out_seg[c] = ((static_cast<float>(qrow[c]) - centre) * unit) * s_row;
	}
}

/*
 * Shared plane-1 (s_row), optional sign_in, optional out_signs, and materialized
 * non-null data checks used by both uniform and mixed-expert FITQ validation.
 */
int validate_fitq_aux_planes(const WeightBundle &wb,
			     uint32_t K,
			     uint32_t R,
			     uint32_t rot_out,
			     bool is_expert,
			     uint64_t n_exp_check)
{
	auto expert_total_ok = [&](uint64_t stride, size_t nbytes) -> bool {
		if (n_exp_check == 0u)
			return true;
		uint64_t total = 0u;
		return !__builtin_mul_overflow(n_exp_check, stride, &total) && total <= nbytes;
	};

	/* Plane 1: s_row / scale (fp16[R]) */
	const WeightPlane &p1 = wb.planes[1];
	uint64_t p1_expected = 0u;
	if (p1.dtype != PlaneDtype::F16 || p1.layout != PlaneLayout::OutputVec ||
	    p1.row_bytes != 2u || p1.tile_row_phase != 0u)
		return -EINVAL;
	if (weight_plane_byte_span(p1, R, is_expert, p1_expected) != 0)
		return -EINVAL;
	if (is_expert && (p1.expert_stride != p1_expected || !expert_total_ok(p1.expert_stride, p1.nbytes)))
		return -EINVAL;

	/* Optional sign_in plane */
	const uint32_t si_idx = fitq_sign_in_plane(wb.format_flags);
	if (si_idx < kMaxWeightPlanes) {
		const WeightPlane &ps = wb.planes[si_idx];
		const uint64_t need_bytes = ((static_cast<uint64_t>(K) + 31u) / 32u) * 4u;
		if (ps.dtype != PlaneDtype::U32 || ps.layout != PlaneLayout::InputVec ||
		    ps.row_bytes != 0u || ps.tile_row_phase != 0u || ps.nbytes < need_bytes)
			return -EINVAL;
		if (is_expert) {
			if (ps.expert_stride != 0u &&
			    (ps.expert_stride != need_bytes || !expert_total_ok(ps.expert_stride, ps.nbytes)))
				return -EINVAL;
		} else if (ps.nbytes != need_bytes) {
			return -EINVAL;
		}
	}

	/* Optional out_signs plane */
	const uint32_t so_idx = fitq_out_signs_plane(wb.format_flags);
	if (so_idx < kMaxWeightPlanes) {
		const WeightPlane &po = wb.planes[so_idx];
		if (po.dtype != PlaneDtype::U32)
			return -EINVAL;
		if (po.layout == PlaneLayout::Tiled2D) {
			if (po.tile_r != 32u || po.tile_k != 1u || po.row_bytes != 4u)
				return -EINVAL;
			if (is_expert) {
				if (po.tile_row_phase != 0u)
					return -EINVAL;
			} else {
				if (po.tile_row_phase >= 32u || (po.tile_row_phase % rot_out) != 0u)
					return -EINVAL;
			}
			const uint64_t need_bytes =
				((static_cast<uint64_t>(po.tile_row_phase) + R + 31u) / 32u) * 4u;
			uint64_t span = 0u;
			if (weight_plane_byte_span(po, R, is_expert, span) != 0 || span != need_bytes)
				return -EINVAL;
			if (is_expert &&
			    (po.expert_stride != need_bytes || !expert_total_ok(po.expert_stride, po.nbytes)))
				return -EINVAL;
		} else if (po.layout == PlaneLayout::OpaqueBlob) {
			if (po.tile_row_phase != 0u)
				return -EINVAL;
			const uint64_t need_bytes = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
			if (po.nbytes < need_bytes)
				return -EINVAL;
			if (is_expert) {
				if (po.expert_stride != need_bytes || !expert_total_ok(po.expert_stride, po.nbytes))
					return -EINVAL;
			} else if (po.nbytes != need_bytes) {
				return -EINVAL;
			}
		} else {
			return -EINVAL;
		}
	}

	if (wb.materialized) {
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			if (!wb.planes[p].data)
				return -EINVAL;
		}
	}
	return 0;
}

/* Validate one non-mixed FitqWeight geometry (single 2D matrix or uniform expert slice). */
int validate_uniform_planes(const WeightBundle &wb,
			    uint32_t K,
			    uint32_t R,
			    bool is_expert)
{
	if (!fitq_flags_valid(wb.format_flags) || fitq_is_mixed_expert(wb.format_flags))
		return -EINVAL;
	if (wb.format_meta[1] != 0u)
		return -EINVAL;

	const FitqKind kind        = fitq_kind_from_flags(wb.format_flags);
	const FitqCode code        = fitq_code_from_flags(wb.format_flags);
	const uint32_t rot_in      = fitq_rot_in(wb.format_flags);
	const uint32_t rot_out     = fitq_rot_out(wb.format_flags);
	const uint32_t exp_planes  = fitq_expected_n_planes(wb.format_flags);
	if (wb.n_planes != exp_planes)
		return -EINVAL;

	if (is_expert && (kind == FitqKind::Int8Row || kind == FitqKind::PackedRow))
		return -EINVAL;

	const uint32_t unit_bits = fitq_meta0_unit_bits(wb.format_meta[0]);
	const uint32_t meta_w    = fitq_meta0_words(wb.format_meta[0]);

	const WeightPlane &p0 = wb.planes[0];
	uint64_t p0_expected = 0u;
	if (p0.tile_row_phase != 0u)
		return -EINVAL;

	if (kind == FitqKind::Packed) {
		const FitqCodeSpec *spec = fitq_code_spec(code);
		if (!spec || !fitq_unit_bits_valid(unit_bits) || meta_w != spec->W)
			return -EINVAL;
		if (wb.bits != spec->bits_half / 2u)
			return -EINVAL;
		if ((K % kFitqTileDim) != 0u || (R % kFitqTileDim) != 0u)
			return -EINVAL;
		if ((K % rot_in) != 0u || (R % rot_out) != 0u)
			return -EINVAL;
		const uint64_t strip_bytes = static_cast<uint64_t>(K / kFitqTileDim) *
					     static_cast<uint64_t>(spec->W) * 4u;
		if (strip_bytes == 0u || strip_bytes > kU32Max)
			return -EINVAL;
		if (p0.dtype != PlaneDtype::U32 || p0.layout != PlaneLayout::Tiled2D ||
		    p0.tile_r != kFitqTileDim || p0.tile_k != kFitqTileDim ||
		    p0.row_bytes != static_cast<uint32_t>(strip_bytes))
			return -EINVAL;
		if (weight_plane_byte_span(p0, R, is_expert, p0_expected) != 0)
			return -EINVAL;
		if (is_expert && p0.expert_stride != p0_expected)
			return -EINVAL;
	} else if (kind == FitqKind::Plain8) {
		if (code != FitqCode::None || unit_bits != 0x3F800000u || meta_w != 0u || wb.bits != 8u)
			return -EINVAL;
		if ((K % kFitqTileDim) != 0u || (R % kFitqTileDim) != 0u)
			return -EINVAL;
		if ((K % rot_in) != 0u || (R % rot_out) != 0u)
			return -EINVAL;
		if (p0.dtype != PlaneDtype::U8 || p0.layout != PlaneLayout::RowMajor ||
		    p0.row_bytes != K)
			return -EINVAL;
		if (weight_plane_byte_span(p0, R, is_expert, p0_expected) != 0)
			return -EINVAL;
		if (is_expert && p0.expert_stride != p0_expected)
			return -EINVAL;
	} else if (kind == FitqKind::Int8Row) {
		if (code != FitqCode::None || unit_bits != 0x3F800000u || meta_w != 0u || wb.bits != 8u)
			return -EINVAL;
		if (p0.dtype != PlaneDtype::U8 || p0.layout != PlaneLayout::RowMajor ||
		    p0.row_bytes != K)
			return -EINVAL;
		if (weight_plane_byte_span(p0, R, false, p0_expected) != 0)
			return -EINVAL;
	} else {
		/* FitqKind::PackedRow */
		const FitqCodeSpec *spec = fitq_code_spec(code);
		if (!spec || !fitq_unit_bits_valid(unit_bits) || (K % 32u) != 0u)
			return -EINVAL;
		const uint32_t S = fitq_packedrow_row_words(*spec, K);
		if (S == 0u || meta_w != S || wb.bits != spec->bits_half / 2u)
			return -EINVAL;
		const uint64_t rb = static_cast<uint64_t>(S) * 4u;
		if (rb > kU32Max)
			return -EINVAL;
		if (p0.dtype != PlaneDtype::U32 || p0.layout != PlaneLayout::RowMajor ||
		    p0.row_bytes != static_cast<uint32_t>(rb))
			return -EINVAL;
		if (weight_plane_byte_span(p0, R, false, p0_expected) != 0)
			return -EINVAL;
	}

	return validate_fitq_aux_planes(wb, K, R, rot_out, is_expert, /*n_exp_check=*/0u);
}

int validate_mixed_expert_planes(const WeightBundle &wb, uint32_t K, uint32_t R)
{
	if (!fitq_flags_valid(wb.format_flags) || !fitq_is_mixed_expert(wb.format_flags))
		return -EINVAL;
	if (wb.format_meta[0] != 0u || wb.format_meta[1] != 0u)
		return -EINVAL;
	if ((K % kFitqTileDim) != 0u || (R % kFitqTileDim) != 0u)
		return -EINVAL;
	if (wb.n_planes != fitq_expected_n_planes(wb.format_flags))
		return -EINVAL;

	/* Plane 0: OpaqueBlob with uniform expert_stride >= sizeof(FitqExpertMeta) + min_payload */
	const WeightPlane &p0 = wb.planes[0];
	if (p0.dtype != PlaneDtype::U8 || p0.layout != PlaneLayout::OpaqueBlob ||
	    p0.tile_row_phase != 0u ||
	    p0.expert_stride <= sizeof(FitqExpertMeta) || (p0.expert_stride % 16u) != 0u ||
	    p0.nbytes < p0.expert_stride || (p0.nbytes % p0.expert_stride) != 0u)
		return -EINVAL;
	const uint64_t n_exp = p0.nbytes / p0.expert_stride;

	const int aux_rc = validate_fitq_aux_planes(wb, K, R, /*rot_out=*/1u, /*is_expert=*/true, n_exp);
	if (aux_rc != 0)
		return aux_rc;
	if (wb.materialized) {
		const uint64_t max_pay = p0.expert_stride - sizeof(FitqExpertMeta);
		for (uint64_t e = 0u; e < n_exp; e++) {
			FitqExpertMeta em{};
			std::memcpy(&em, p0.data + e * p0.expert_stride, sizeof(em));
			if (!fitq_flags_valid(em.flags) || fitq_is_mixed_expert(em.flags))
				return -EINVAL;
			const FitqKind ek = fitq_kind_from_flags(em.flags);
			if (ek != FitqKind::Packed && ek != FitqKind::Plain8)
				return -EINVAL;
			const uint32_t ri = fitq_rot_in(em.flags);
			const uint32_t ro = fitq_rot_out(em.flags);
			if ((K % ri) != 0u || (R % ro) != 0u)
				return -EINVAL;
			if (fitq_has_sign_in(em.flags) && !fitq_has_sign_in(wb.format_flags))
				return -EINVAL;
			if (fitq_has_out_signs(em.flags) && !fitq_has_out_signs(wb.format_flags))
				return -EINVAL;
			if (ek == FitqKind::Packed) {
				const FitqCodeSpec *spec = fitq_code_spec(fitq_code_from_flags(em.flags));
				if (!spec || !fitq_unit_bits_valid(em.unit_f32_bits) || em.w_words != spec->W)
					return -EINVAL;
				const uint64_t need = static_cast<uint64_t>(R / kFitqTileDim) *
						      static_cast<uint64_t>(K / kFitqTileDim) *
						      static_cast<uint64_t>(spec->W) * 4u;
				if (need != em.payload_bytes || need > max_pay)
					return -EINVAL;
			} else {
				if (em.unit_f32_bits != 0x3F800000u || em.w_words != 0u)
					return -EINVAL;
				const uint64_t need = static_cast<uint64_t>(R) * static_cast<uint64_t>(K);
				if (need != em.payload_bytes || need > max_pay)
					return -EINVAL;
			}
		}
	}
	return 0;
}

/* -------------------------------------------------------------------------- */
/* QuantCpuOps callbacks                                                       */
/* -------------------------------------------------------------------------- */

int fitq_validate_matrix(const TensorView &tv,
			 uint64_t expected_in,
			 uint64_t expected_out)
{
	if (tv.format != WeightFormat::Fitq || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 2u || tv.dims[0] != expected_in || tv.dims[1] != expected_out)
		return -EINVAL;
	if (expected_in == 0u || expected_out == 0u || expected_in > kU32Max || expected_out > kU32Max)
		return -EINVAL;
	return fitq_validate_bundle(tv.bundle,
				    static_cast<uint32_t>(expected_in),
				    static_cast<uint32_t>(expected_out),
				    false);
}

int fitq_validate_expert(const TensorView &tv,
			 uint64_t expected_in,
			 uint64_t expected_out,
			 uint64_t expected_experts)
{
	if (tv.format != WeightFormat::Fitq || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 3u || tv.dims[0] != expected_in ||
	    tv.dims[1] != expected_out || tv.dims[2] != expected_experts)
		return -EINVAL;
	if (expected_in == 0u || expected_out == 0u || expected_experts == 0u ||
	    expected_in > kU32Max || expected_out > kU32Max || expected_experts > kU32Max)
		return -EINVAL;

	int rc = fitq_validate_bundle(tv.bundle,
				      static_cast<uint32_t>(expected_in),
				      static_cast<uint32_t>(expected_out),
				      true);
	if (rc != 0)
		return rc;

	for (uint32_t p = 0u; p < tv.bundle.n_planes; p++) {
		uint64_t stride = 0u;
		size_t off = 0u, len = 0u;
		rc = weight_plane_expert_slice_span(tv.bundle.planes[p],
						    expected_out,
						    0u,
						    static_cast<uint32_t>(expected_experts),
						    stride, off, len);
		if (rc != 0 || len == 0u)
			return -EINVAL;
	}
	return 0;
}

int fitq_slice_rows(const TensorView &mat,
		    uint64_t row_off,
		    uint64_t n_rows,
		    TensorView &out)
{
	if (mat.format != WeightFormat::Fitq || !mat.bundle.materialized || mat.ndims != 2u)
		return -EINVAL;
	if (fitq_is_mixed_expert(mat.bundle.format_flags))
		return -EINVAL;
	const uint64_t K = mat.dims[0];
	const uint64_t R = mat.dims[1];
	if (K == 0u || R == 0u || K > kU32Max || R > kU32Max ||
	    n_rows == 0u || row_off > R || n_rows > R - row_off)
		return -EINVAL;
	if (fitq_validate_bundle(mat.bundle,
				 static_cast<uint32_t>(K),
				 static_cast<uint32_t>(R),
				 false) != 0)
		return -EINVAL;

	const FitqKind kind    = fitq_kind_from_flags(mat.bundle.format_flags);
	const uint32_t rot_out = fitq_rot_out(mat.bundle.format_flags);
	if (kind == FitqKind::Packed && ((row_off % kFitqTileDim) != 0u || (n_rows % kFitqTileDim) != 0u))
		return -EINVAL;
	if (kind == FitqKind::Plain8 && ((row_off % kFitqTileDim) != 0u || (n_rows % kFitqTileDim) != 0u))
		return -EINVAL;
	if (rot_out > 1u && ((row_off % rot_out) != 0u || (n_rows % rot_out) != 0u))
		return -EINVAL;

	TensorView res = mat;
	res.ndims   = 2u;
	res.dims[0] = K;
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle  = mat.bundle;

	for (uint32_t p = 0u; p < mat.bundle.n_planes; p++) {
		const WeightPlane &src_pl = mat.bundle.planes[p];
		WeightPlane &dst_pl       = res.bundle.planes[p];
		if (src_pl.layout == PlaneLayout::OpaqueBlob) {
			/* Full-range identity slice on an OpaqueBlob out_signs plane */
			if (row_off != 0u || n_rows != R)
				return -EINVAL;
			dst_pl.data   = src_pl.data;
			dst_pl.nbytes = src_pl.nbytes;
			continue;
		}
		size_t byte_off = 0u, byte_len = 0u;
		uint16_t row_phase = 0u;
		if (weight_plane_row_slice_span(src_pl, R, row_off, n_rows, byte_off, byte_len, &row_phase) != 0)
			return -EINVAL;
		dst_pl.data           = src_pl.data + byte_off;
		dst_pl.nbytes         = byte_len;
		dst_pl.expert_stride  = 0u;
		dst_pl.tile_row_phase = row_phase;
	}

	if (fitq_validate_bundle(res.bundle,
				 static_cast<uint32_t>(K),
				 static_cast<uint32_t>(n_rows),
				 false) != 0)
		return -EINVAL;
	res.data   = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int fitq_slice_expert(const TensorView &t3d,
		      uint32_t expert_idx,
		      uint64_t row_off,
		      uint64_t n_rows,
		      TensorView &out)
{
	if (t3d.format != WeightFormat::Fitq || !t3d.bundle.materialized || t3d.ndims != 3u)
		return -EINVAL;
	const uint64_t K = t3d.dims[0];
	const uint64_t R = t3d.dims[1];
	const uint64_t E = t3d.dims[2];
	if (expert_idx >= E)
		return -EINVAL;
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;
	if (fitq_validate_expert(t3d, K, R, E) != 0)
		return -EINVAL;

	TensorView exp2d{};
	exp2d.name    = t3d.name;
	exp2d.format  = WeightFormat::Fitq;
	exp2d.type    = GgmlType::Unknown;
	exp2d.ndims   = 2u;
	exp2d.dims[0] = K;
	exp2d.dims[1] = R;
	exp2d.dims[2] = 1u;
	exp2d.dims[3] = 1u;

	const WeightBundle &src_b = t3d.bundle;
	WeightBundle &dst_b       = exp2d.bundle;
	dst_b.format              = WeightFormat::Fitq;
	dst_b.ggml_type           = GgmlType::Unknown;
	dst_b.group_size          = 0u;
	dst_b.materialized        = true;

	if (!fitq_is_mixed_expert(src_b.format_flags)) {
		dst_b.n_planes       = src_b.n_planes;
		dst_b.bits           = src_b.bits;
		dst_b.format_flags   = src_b.format_flags;
		dst_b.format_meta[0] = src_b.format_meta[0];
		dst_b.format_meta[1] = src_b.format_meta[1];
		for (uint32_t p = 0u; p < src_b.n_planes; p++) {
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			if (weight_plane_expert_slice_span(src_b.planes[p], R, expert_idx, 1u,
							   stride, off, len) != 0)
				return -EINVAL;
			dst_b.planes[p]                = src_b.planes[p];
			dst_b.planes[p].data           = src_b.planes[p].data + off;
			dst_b.planes[p].nbytes         = len;
			dst_b.planes[p].expert_stride  = 0u;
			dst_b.planes[p].tile_row_phase = 0u;
		}
	} else {
		/* Unwrap per-expert FitqExpertMeta into a canonical 2D non-mixed WeightBundle */
		const uint8_t *e0_ptr = src_b.planes[0].data +
					static_cast<size_t>(expert_idx) * src_b.planes[0].expert_stride;
		FitqExpertMeta em{};
		std::memcpy(&em, e0_ptr, sizeof(em));

		const FitqKind ek = fitq_kind_from_flags(em.flags);
		dst_b.format_flags   = em.flags;
		dst_b.format_meta[0] = fitq_pack_meta0(em.unit_f32_bits, em.w_words);
		dst_b.format_meta[1] = 0u;
		dst_b.n_planes       = fitq_expected_n_planes(em.flags);

		/* Plane 0: unwrapped weights */
		WeightPlane &dp0 = dst_b.planes[0];
		dp0.data   = e0_ptr + sizeof(FitqExpertMeta);
		dp0.nbytes = em.payload_bytes;
		if (ek == FitqKind::Packed) {
			const FitqCodeSpec *spec = fitq_code_spec(fitq_code_from_flags(em.flags));
			if (!spec)
				return -EINVAL;
			dst_b.bits    = spec->bits_half / 2u;
			dp0.dtype     = PlaneDtype::U32;
			dp0.layout    = PlaneLayout::Tiled2D;
			dp0.tile_r    = kFitqTileDim;
			dp0.tile_k    = kFitqTileDim;
			dp0.row_bytes = static_cast<uint32_t>((K / kFitqTileDim) * spec->W * 4u);
		} else {
			dst_b.bits    = 8u;
			dp0.dtype     = PlaneDtype::U8;
			dp0.layout    = PlaneLayout::RowMajor;
			dp0.tile_r    = 1u;
			dp0.tile_k    = 1u;
			dp0.row_bytes = static_cast<uint32_t>(K);
		}

		/* Plane 1: s_row */
		{
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			if (weight_plane_expert_slice_span(src_b.planes[1], R, expert_idx, 1u,
							   stride, off, len) != 0)
				return -EINVAL;
			dst_b.planes[1]               = src_b.planes[1];
			dst_b.planes[1].data          = src_b.planes[1].data + off;
			dst_b.planes[1].nbytes        = len;
			dst_b.planes[1].expert_stride = 0u;
		}

		/* Optional sign_in */
		const uint32_t dst_si = fitq_sign_in_plane(em.flags);
		if (dst_si < kMaxWeightPlanes) {
			const uint32_t src_si = fitq_sign_in_plane(src_b.format_flags);
			if (src_si >= kMaxWeightPlanes)
				return -EINVAL;
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			if (weight_plane_expert_slice_span(src_b.planes[src_si], R, expert_idx, 1u,
							   stride, off, len) != 0)
				return -EINVAL;
			dst_b.planes[dst_si]               = src_b.planes[src_si];
			dst_b.planes[dst_si].data          = src_b.planes[src_si].data + off;
			dst_b.planes[dst_si].nbytes        = len;
			dst_b.planes[dst_si].expert_stride = 0u;
		}

		/* Optional out_signs */
		const uint32_t dst_so = fitq_out_signs_plane(em.flags);
		if (dst_so < kMaxWeightPlanes) {
			const uint32_t src_so = fitq_out_signs_plane(src_b.format_flags);
			if (src_so >= kMaxWeightPlanes)
				return -EINVAL;
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			if (weight_plane_expert_slice_span(src_b.planes[src_so], R, expert_idx, 1u,
							   stride, off, len) != 0)
				return -EINVAL;
			dst_b.planes[dst_so]               = src_b.planes[src_so];
			dst_b.planes[dst_so].data          = src_b.planes[src_so].data + off;
			dst_b.planes[dst_so].nbytes        = len;
			dst_b.planes[dst_so].expert_stride = 0u;
		}
	}

	exp2d.data   = dst_b.planes[0].data;
	exp2d.nbytes = dst_b.planes[0].nbytes;

	if (row_off == 0u && rows == R) {
		out = std::move(exp2d);
		return 0;
	}
	return fitq_slice_rows(exp2d, row_off, rows, out);
}

bool fitq_row_planes_bounds_ok(const WeightBundle &b, uint64_t row_idx, uint64_t ne0)
{
	if (!b.materialized || b.format != WeightFormat::Fitq || b.ggml_type != GgmlType::Unknown ||
	    ne0 == 0u || ne0 > kU32Max)
		return false;
	if (!fitq_flags_valid(b.format_flags) || fitq_is_mixed_expert(b.format_flags))
		return false;
	if (b.n_planes != fitq_expected_n_planes(b.format_flags))
		return false;
	for (uint32_t p = 0u; p < b.n_planes; p++) {
		if (!b.planes[p].data)
			return false;
	}

	const FitqKind kind    = fitq_kind_from_flags(b.format_flags);
	const FitqCode code    = fitq_code_from_flags(b.format_flags);
	const uint32_t rot_in  = fitq_rot_in(b.format_flags);
	const uint32_t rot_out = fitq_rot_out(b.format_flags);
	const uint64_t b0      = (row_idx / rot_out) * rot_out;
	const uint64_t last_r  = b0 + rot_out - 1u;

	/* Plane 1: s_row / scale */
	uint64_t p1_end = 0u;
	if (last_r == std::numeric_limits<uint64_t>::max() ||
	    b.planes[1].tile_row_phase != 0u ||
	    __builtin_mul_overflow(last_r + 1u, static_cast<uint64_t>(2u), &p1_end) ||
	    p1_end > b.planes[1].nbytes)
		return false;

	/* Plane 0: weights */
	const WeightPlane &p0 = b.planes[0];
	if (p0.tile_row_phase != 0u)
		return false;
	if (kind == FitqKind::Packed) {
		const FitqCodeSpec *spec = fitq_code_spec(code);
		if (!spec || !fitq_unit_bits_valid(fitq_meta0_unit_bits(b.format_meta[0])) ||
		    fitq_meta0_words(b.format_meta[0]) != spec->W)
			return false;
		if ((ne0 % kFitqTileDim) != 0u || (ne0 % rot_in) != 0u)
			return false;
		const uint64_t strip_b = (ne0 / kFitqTileDim) * static_cast<uint64_t>(spec->W) * 4u;
		if (strip_b == 0u || p0.row_bytes < strip_b)
			return false;
		const uint64_t last_tile_row = last_r / kFitqTileDim;
		uint64_t off = 0u, end = 0u;
		if (__builtin_mul_overflow(last_tile_row, static_cast<uint64_t>(p0.row_bytes), &off) ||
		    __builtin_add_overflow(off, strip_b, &end) || end > p0.nbytes)
			return false;
	} else if (kind == FitqKind::Plain8 || kind == FitqKind::Int8Row) {
		if (kind == FitqKind::Plain8 && ((ne0 % kFitqTileDim) != 0u || (ne0 % rot_in) != 0u))
			return false;
		if (p0.row_bytes < ne0)
			return false;
		uint64_t off = 0u, end = 0u;
		if (__builtin_mul_overflow(last_r, static_cast<uint64_t>(p0.row_bytes), &off) ||
		    __builtin_add_overflow(off, ne0, &end) || end > p0.nbytes)
			return false;
	} else {
		const FitqCodeSpec *spec = fitq_code_spec(code);
		if (!spec || !fitq_unit_bits_valid(fitq_meta0_unit_bits(b.format_meta[0])) ||
		    (ne0 % 32u) != 0u)
			return false;
		const uint32_t S = fitq_packedrow_row_words(*spec, static_cast<uint32_t>(ne0));
		if (S == 0u || fitq_meta0_words(b.format_meta[0]) != S)
			return false;
		const uint64_t rb = static_cast<uint64_t>(S) * 4u;
		if (p0.row_bytes < rb)
			return false;
		uint64_t off = 0u, end = 0u;
		if (__builtin_mul_overflow(last_r, static_cast<uint64_t>(p0.row_bytes), &off) ||
		    __builtin_add_overflow(off, rb, &end) || end > p0.nbytes)
			return false;
	}

	/* Optional sign_in */
	const uint32_t si_idx = fitq_sign_in_plane(b.format_flags);
	if (si_idx < kMaxWeightPlanes) {
		const uint64_t need_si = ((ne0 + 31u) / 32u) * 4u;
		if (b.planes[si_idx].nbytes < need_si)
			return false;
	}

	/* Optional out_signs */
	const uint32_t so_idx = fitq_out_signs_plane(b.format_flags);
	if (so_idx < kMaxWeightPlanes) {
		const uint64_t bit_idx = row_idx + b.planes[so_idx].tile_row_phase;
		const uint64_t word_end = ((bit_idx >> 5) + 1u) * 4u;
		if (word_end > b.planes[so_idx].nbytes)
			return false;
	}
	return true;
}

void fitq_dequant_row(const WeightBundle &b,
		      uint64_t row_idx,
		      uint64_t ne0,
		      float *out)
{
	if (!out || ne0 == 0u)
		return;
	if (!fitq_row_planes_bounds_ok(b, row_idx, ne0)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	const FitqKind kind = fitq_kind_from_flags(b.format_flags);
	if (kind == FitqKind::Int8Row || kind == FitqKind::PackedRow) {
		decode_rotated_row_f32(b, row_idx, ne0, out);
		return;
	}

	const uint32_t rot_in  = fitq_rot_in(b.format_flags);
	const uint32_t rot_out = fitq_rot_out(b.format_flags);
	if (rot_in == 1u && rot_out == 1u) {
		decode_rotated_row_f32(b, row_idx, ne0, out);
		return;
	}

	/*
	 * Original-basis row W[row_idx, :] computed in fp64 and rounded once to fp32
	 * per FORMAT.md §7.4:
	 *   W = diag(sigma_out) * H_{rot_out} * W_tilde * H_{rot_in} * diag(sigma_in)
	 */
	std::vector<double> acc(static_cast<size_t>(ne0), 0.0);
	std::vector<float>  tmp(static_cast<size_t>(ne0));

	if (rot_out == 1u) {
		decode_rotated_row_f32(b, row_idx, ne0, tmp.data());
		for (uint64_t j = 0u; j < ne0; j++)
			acc[j] = static_cast<double>(tmp[j]);
	} else {
		const uint64_t b0       = (row_idx / rot_out) * rot_out;
		const uint32_t r_local  = static_cast<uint32_t>(row_idx - b0);
		const double   inv_sqrt = 1.0 / std::sqrt(static_cast<double>(rot_out));
		for (uint32_t m = 0u; m < rot_out; m++) {
			decode_rotated_row_f32(b, b0 + m, ne0, tmp.data());
			const double h = (__builtin_popcount(r_local & m) & 1) ? -1.0 : 1.0;
			for (uint64_t j = 0u; j < ne0; j++)
				acc[j] += h * static_cast<double>(tmp[j]);
		}
		const uint32_t so_idx = fitq_out_signs_plane(b.format_flags);
		const double s_out =
			(so_idx < kMaxWeightPlanes)
				? sign_bit_f64(b.planes[so_idx].data,
					       row_idx + b.planes[so_idx].tile_row_phase)
				: 1.0;
		const double scale = s_out * inv_sqrt;
		for (uint64_t j = 0u; j < ne0; j++)
			acc[j] *= scale;
	}

	if (rot_in > 1u) {
		fitq_fwht_f64(acc.data(), ne0, rot_in);
		const uint32_t si_idx = fitq_sign_in_plane(b.format_flags);
		if (si_idx < kMaxWeightPlanes) {
			const uint8_t *si_ptr = b.planes[si_idx].data;
			for (uint64_t j = 0u; j < ne0; j++)
				acc[j] *= sign_bit_f64(si_ptr, j);
		}
	}

	for (uint64_t j = 0u; j < ne0; j++)
		out[j] = static_cast<float>(acc[j]);
}

float fitq_dot_row(const WeightBundle &b,
		   uint64_t row_idx,
		   const float *x,
		   uint64_t ne0)
{
	if (!x || !fitq_row_planes_bounds_ok(b, row_idx, ne0))
		return 0.0f;

	const FitqKind kind = fitq_kind_from_flags(b.format_flags);
	if (kind == FitqKind::Int8Row || kind == FitqKind::PackedRow) {
		std::vector<float> row(static_cast<size_t>(ne0));
		decode_rotated_row_f32(b, row_idx, ne0, row.data());
		double sum = 0.0;
		for (uint64_t j = 0u; j < ne0; j++)
			sum += static_cast<double>(row[j]) * static_cast<double>(x[j]);
		return static_cast<float>(sum);
	}

	const uint32_t rot_in  = fitq_rot_in(b.format_flags);
	const uint32_t rot_out = fitq_rot_out(b.format_flags);

	/* Compute x_tilde = H_{rot_in} (sigma_in * x) */
	std::vector<double> x_rot(static_cast<size_t>(ne0));
	if (rot_in > 1u) {
		const uint32_t si_idx = fitq_sign_in_plane(b.format_flags);
		const uint8_t *si_ptr = (si_idx < kMaxWeightPlanes) ? b.planes[si_idx].data : nullptr;
		for (uint64_t j = 0u; j < ne0; j++) {
			const double s = si_ptr ? sign_bit_f64(si_ptr, j) : 1.0;
			x_rot[j] = s * static_cast<double>(x[j]);
		}
		fitq_fwht_f64(x_rot.data(), ne0, rot_in);
	} else {
		for (uint64_t j = 0u; j < ne0; j++)
			x_rot[j] = static_cast<double>(x[j]);
	}

	std::vector<float> row(static_cast<size_t>(ne0));
	if (rot_out == 1u) {
		decode_rotated_row_f32(b, row_idx, ne0, row.data());
		double sum = 0.0;
		for (uint64_t j = 0u; j < ne0; j++)
			sum += static_cast<double>(row[j]) * x_rot[j];
		return static_cast<float>(sum);
	}

	const uint64_t b0      = (row_idx / rot_out) * rot_out;
	const uint32_t r_local = static_cast<uint32_t>(row_idx - b0);
	double total = 0.0;
	for (uint32_t m = 0u; m < rot_out; m++) {
		decode_rotated_row_f32(b, b0 + m, ne0, row.data());
		double dm = 0.0;
		for (uint64_t j = 0u; j < ne0; j++)
			dm += static_cast<double>(row[j]) * x_rot[j];
		const double h = (__builtin_popcount(r_local & m) & 1) ? -1.0 : 1.0;
		total += h * dm;
	}
	const uint32_t so_idx = fitq_out_signs_plane(b.format_flags);
	const double s_out =
		(so_idx < kMaxWeightPlanes)
			? sign_bit_f64(b.planes[so_idx].data,
				       row_idx + b.planes[so_idx].tile_row_phase)
			: 1.0;
	return static_cast<float>(total * (s_out / std::sqrt(static_cast<double>(rot_out))));
}

const QuantCpuOps kFitqCpuOps = {
	WeightFormat::Fitq,
	"fitq",
	&fitq_validate_matrix,
	&fitq_validate_expert,
	&fitq_slice_rows,
	&fitq_slice_expert,
	&fitq_dequant_row,
	&fitq_dot_row,
};

} /* namespace */

const FitqCodeSpec *fitq_code_spec(FitqCode code)
{
	for (const FitqCodeSpec &s : kCodeSpecs) {
		if (s.code == code)
			return &s;
	}
	return nullptr;
}

const FitqCodeSpec *fitq_code_spec_by_name(std::string_view name)
{
	for (const FitqCodeSpec &s : kCodeSpecs) {
		if (name == s.name)
			return &s;
	}
	return nullptr;
}

bool fitq_flags_valid(uint32_t flags)
{
	if ((flags & ~kFitqKnownFlagsMask) != 0u)
		return false;

	const uint32_t kind_raw = flags & kFitqKindMask;
	if (kind_raw > static_cast<uint32_t>(FitqKind::PackedRow))
		return false;

	const FitqKind kind        = static_cast<FitqKind>(kind_raw);
	const FitqCode code        = fitq_code_from_flags(flags);
	const uint32_t ri_log2     = fitq_rot_in_log2(flags);
	const uint32_t ro_log2     = fitq_rot_out_log2(flags);
	const bool     has_si      = fitq_has_sign_in(flags);
	const bool     has_so      = fitq_has_out_signs(flags);
	const bool     mixed       = fitq_is_mixed_expert(flags);

	if (ri_log2 > kFitqMaxRotInLog2 || ro_log2 > kFitqMaxRotOutLog2)
		return false;

	if (mixed) {
		return kind == FitqKind::Packed && code == FitqCode::None &&
		       ri_log2 == 0u && ro_log2 == 0u;
	}

	if (kind == FitqKind::Packed || kind == FitqKind::PackedRow) {
		if (!fitq_code_spec(code))
			return false;
	} else {
		if (code != FitqCode::None)
			return false;
	}

	if (kind == FitqKind::Int8Row || kind == FitqKind::PackedRow) {
		if (ri_log2 != 0u || ro_log2 != 0u || has_si || has_so)
			return false;
	} else {
		if (has_si != (ri_log2 > 0u) || has_so != (ro_log2 > 0u))
			return false;
	}
	return true;
}

uint32_t fitq_expected_n_planes(uint32_t flags)
{
	return 2u + (fitq_has_sign_in(flags) ? 1u : 0u) + (fitq_has_out_signs(flags) ? 1u : 0u);
}

uint32_t fitq_sign_in_plane(uint32_t flags)
{
	return fitq_has_sign_in(flags) ? 2u : kMaxWeightPlanes;
}

uint32_t fitq_out_signs_plane(uint32_t flags)
{
	if (!fitq_has_out_signs(flags))
		return kMaxWeightPlanes;
	return fitq_has_sign_in(flags) ? 3u : 2u;
}

uint32_t fitq_packedrow_row_words(const FitqCodeSpec &spec, uint32_t d)
{
	if (d == 0u || (d & 31u) != 0u)
		return 0u;
	const uint64_t full = (static_cast<uint64_t>(d) / 256u) * static_cast<uint64_t>(spec.W);
	const uint32_t rem  = d & 255u;
	uint64_t tail = 0u;
	if (rem > 0u) {
		const uint64_t n_steps = rem / 4u;
		tail = (n_steps * static_cast<uint64_t>(spec.kS) + 31u) / 32u;
	}
	const uint64_t total = full + tail;
	return (total > kU32Max) ? 0u : static_cast<uint32_t>(total);
}

int fitq_check_pad_bits(const FitqCodeSpec &spec, const uint32_t *w, uint32_t nvals)
{
	if (!w || nvals == 0u || (nvals & 31u) != 0u)
		return 3;
	const uint64_t n_steps = nvals / 4u;
	if (spec.f_bits != 0u) {
		const uint64_t B_c  = n_steps * spec.kS_c;
		const uint64_t W_c  = (B_c + 31u) / 32u;
		const uint32_t cpad = static_cast<uint32_t>(32u * W_c - B_c);
		return (cpad != 0u && (w[W_c - 1u] & ((1u << cpad) - 1u)) != 0u) ? 1 : 0;
	}
	const uint64_t B   = n_steps * spec.kS;
	const uint64_t nw  = (B + 31u) / 32u;
	const uint32_t pad = static_cast<uint32_t>(32u * nw - B);
	return (pad != 0u && (w[nw - 1u] & ((1u << pad) - 1u)) != 0u) ? 1 : 0;
}

void fitq_decode_ring(const FitqCodeSpec &spec, const uint32_t *w, uint32_t nvals, uint8_t *q_out)
{
	const uint32_t n_steps = nvals / 4u;
	if (spec.f_bits != 0u) {
		const int64_t B_c = static_cast<int64_t>(n_steps) * static_cast<int64_t>(spec.kS_c);
		const uint32_t W_c = static_cast<uint32_t>((B_c + 31) / 32);
		const uint32_t *wf = w + W_c;
		for (uint32_t t = 0u; t < n_steps; t++) {
			const uint32_t x  = window_bits(w, B_c, static_cast<int64_t>(t + 1u) * spec.kS_c, spec.L);
			const uint32_t cv = spec.is_q2 ? coarse_q2(x, t) : coarse_q3(x, t);
			const uint32_t fv = fine_word(wf, t, spec.f_bits);
			const uint32_t r  = spec.sc * cv + spec.delta * fv;
			q_out[4u * t + 0u] = static_cast<uint8_t>(r & 0xFFu);
			q_out[4u * t + 1u] = static_cast<uint8_t>((r >> 8) & 0xFFu);
			q_out[4u * t + 2u] = static_cast<uint8_t>((r >> 16) & 0xFFu);
			q_out[4u * t + 3u] = static_cast<uint8_t>((r >> 24) & 0xFFu);
		}
		return;
	}
	const int64_t B = static_cast<int64_t>(n_steps) * static_cast<int64_t>(spec.kS);
	for (uint32_t t = 0u; t < n_steps; t++) {
		const uint32_t x = window_bits(w, B, static_cast<int64_t>(t + 1u) * spec.kS, spec.L);
		const uint32_t r = word_syav(x, t);
		q_out[4u * t + 0u] = static_cast<uint8_t>(r & 0xFFu);
		q_out[4u * t + 1u] = static_cast<uint8_t>((r >> 8) & 0xFFu);
		q_out[4u * t + 2u] = static_cast<uint8_t>((r >> 16) & 0xFFu);
		q_out[4u * t + 3u] = static_cast<uint8_t>((r >> 24) & 0xFFu);
	}
}

void fitq_decode_tile(const FitqCodeSpec &spec, const uint32_t *w, uint8_t q_out[256])
{
	fitq_decode_ring(spec, w, 256u, q_out);
}

float fitq_unit_from_bits(uint32_t bits)
{
	float f = 0.0f;
	std::memcpy(&f, &bits, sizeof(f));
	return f;
}

bool fitq_unit_bits_valid(uint32_t bits)
{
	const float f = fitq_unit_from_bits(bits);
	return std::isfinite(f) && f > 0.0f;
}

namespace {

template <typename T>
void fwht_impl(T *v, uint64_t n, uint32_t block)
{
	if (!v || block <= 1u || (block & (block - 1u)) != 0u || (n % block) != 0u)
		return;
	const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(block)));
	for (uint64_t off = 0u; off < n; off += block) {
		T *p = v + off;
		for (uint32_t h = 1u; h < block; h <<= 1) {
			for (uint32_t i = 0u; i < block; i += (h << 1)) {
				for (uint32_t j = 0u; j < h; j++) {
					const T a = p[i + j];
					const T b = p[i + j + h];
					p[i + j]     = a + b;
					p[i + j + h] = a - b;
				}
			}
		}
		for (uint32_t i = 0u; i < block; i++)
			p[i] *= scale;
	}
}

template <typename T>
void apply_signs_impl(T *v, const uint32_t *sign_bits, uint64_t n)
{
	if (!v || !sign_bits)
		return;
	for (uint64_t i = 0u; i < n; i++) {
		if ((sign_bits[i >> 5] >> (i & 31u)) & 1u)
			v[i] = -v[i];
	}
}

} /* namespace */

void fitq_fwht(float *v, uint64_t n, uint32_t block)
{
	fwht_impl<float>(v, n, block);
}

void fitq_fwht_f64(double *v, uint64_t n, uint32_t block)
{
	fwht_impl<double>(v, n, block);
}

void fitq_apply_signs(float *v, const uint32_t *sign_bits, uint64_t n)
{
	apply_signs_impl<float>(v, sign_bits, n);
}

void fitq_apply_signs_f64(double *v, const uint32_t *sign_bits, uint64_t n)
{
	apply_signs_impl<double>(v, sign_bits, n);
}

int fitq_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (wb.format != WeightFormat::Fitq || wb.ggml_type != GgmlType::Unknown ||
	    wb.group_size != 0u || K == 0u || R == 0u)
		return -EINVAL;
	if (fitq_is_mixed_expert(wb.format_flags)) {
		if (!is_expert)
			return -EINVAL;
		return validate_mixed_expert_planes(wb, K, R);
	}
	return validate_uniform_planes(wb, K, R, is_expert);
}

void fitq_fill_geom(const WeightBundle &wb, uint32_t K, uint32_t R, FitqGeom &g)
{
	g = FitqGeom{};
	g.K        = K;
	g.R        = R;
	g.is_mixed = fitq_is_mixed_expert(wb.format_flags);
	g.si_plane = fitq_sign_in_plane(wb.format_flags);
	g.so_plane = fitq_out_signs_plane(wb.format_flags);
	if (g.so_plane < kMaxWeightPlanes)
		g.so_phase = wb.planes[g.so_plane].tile_row_phase;

	if (g.is_mixed) {
		g.kind     = FitqKind::Packed;
		g.code     = FitqCode::None;
		g.rot_in   = 1u;
		g.rot_out  = 1u;
		g.w_words  = 0u;
		g.unit_f32 = 1.0f;
		return;
	}

	g.kind    = fitq_kind_from_flags(wb.format_flags);
	g.code    = fitq_code_from_flags(wb.format_flags);
	g.rot_in  = fitq_rot_in(wb.format_flags);
	g.rot_out = fitq_rot_out(wb.format_flags);
	if (g.kind == FitqKind::Packed || g.kind == FitqKind::PackedRow) {
		const FitqCodeSpec *spec = fitq_code_spec(g.code);
		g.w_words   = spec ? spec->W : 0u;
		g.row_words = (g.kind == FitqKind::PackedRow) ? fitq_meta0_words(wb.format_meta[0]) : 0u;
		g.unit_f32  = fitq_unit_from_bits(fitq_meta0_unit_bits(wb.format_meta[0]));
	} else {
		g.w_words   = 0u;
		g.row_words = 0u;
		g.unit_f32  = 1.0f;
	}
}

uint32_t fitq_max_mixed_rot_in(uint32_t K)
{
	if (K == 0u)
		return 1u;
	/* Every mixed expert requires (K % rot_in) == 0 with rot_in <= 4096 a power of 2. */
	const uint32_t pow2_div = K & (~K + 1u);
	return (pow2_div < 4096u) ? pow2_div : 4096u;
}

void fitq_rotate_in_launch_cfg(bool is_mixed,
			       uint32_t rot_in,
			       uint32_t K,
			       uint32_t &out_threads,
			       uint32_t &out_sh_bytes,
			       uint32_t min_sh_bytes)
{
	const uint32_t eff_rot = is_mixed ? fitq_max_mixed_rot_in(K) : rot_in;
	if (eff_rot <= 128u) {
		out_threads  = is_mixed ? 256u : 32u;
		out_sh_bytes = min_sh_bytes;
	} else {
		out_threads  = is_mixed ? 256u : std::min<uint32_t>(256u, eff_rot / 4u);
		out_sh_bytes = eff_rot * static_cast<uint32_t>(sizeof(float));
	}
}

uint32_t fitq_moe_rotate_grid_x(const FitqGeom &g, uint32_t K)
{
	/* For mixed experts, use grid_x=1 (kernel loops over chunks/blocks per WG)
	 * to avoid wasting empty WGs when experts use rot_in == K. */
	if (g.is_mixed || g.rot_in <= 1u)
		return 1u;
	return (g.rot_in <= 128u) ? ((K + 127u) / 128u) : (K / g.rot_in);
}

uint32_t fitq_gemv_16row_threads(uint32_t K, uint32_t tgs_x, uint32_t tgs_y)
{
	return (K <= 512u && static_cast<uint64_t>(tgs_x) * tgs_y >= 256u) ? 32u : 128u;
}

uint32_t fitq_prefill_chunk_cap(uint32_t n_tokens, uint64_t max_toks, uint32_t align_tile)
{
	uint32_t chunk_cap = static_cast<uint32_t>(std::min<uint64_t>(n_tokens, max_toks));
	if (align_tile > 1u && chunk_cap < n_tokens && chunk_cap > align_tile)
		chunk_cap = (chunk_cap / align_tile) * align_tile;
	return chunk_cap;
}

FitqMoeGateUpPlan fitq_moe_gate_up_plan(const FitqGeom &gg,
					const FitqGeom &ug,
					bool fused_gate_up,
					bool same_si_buf)
{
	FitqMoeGateUpPlan plan{};
	plan.need_rot_in = (gg.is_mixed && gg.si_plane < kMaxWeightPlanes) ||
			   (ug.is_mixed && ug.si_plane < kMaxWeightPlanes) ||
			   gg.rot_in > 1u || ug.rot_in > 1u;
	plan.share_rot = fused_gate_up || !plan.need_rot_in;
	if (!plan.share_rot && !gg.is_mixed && !ug.is_mixed && gg.rot_in == ug.rot_in &&
	    gg.si_plane < kMaxWeightPlanes && ug.si_plane < kMaxWeightPlanes && same_si_buf)
		plan.share_rot = true;
	plan.fuse_swiglu = plan.share_rot && !gg.is_mixed && !ug.is_mixed &&
			   gg.rot_out <= 1u && ug.rot_out <= 1u;
	return plan;
}

const QuantCpuOps &fitq_cpu_ops()
{
	return kFitqCpuOps;
}

} /* namespace cinder */
