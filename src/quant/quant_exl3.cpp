/*
 * Cinder: engine/quant_exl3.cpp
 *
 * Native ExLlamaV3 (WeightFormat::Exl3) CPU reference oracle: circular tile
 * bitstream decoder, procedural codebooks (3inst / mcg / mul1), orthonormal
 * 128-point Sylvester Hadamard transform, bundle validator, 128-row block
 * dequantizer, and QuantCpuOps (zero-copy slicing, row dequant, row dot).
 *
 *   W = diag(suh) H_K W_q H_N diag(svh),  W in R^{K x N_pad}
 */

#include "quant/quant_exl3.h"
#include "quant/ggml_dequant.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>

namespace cinder {
namespace {

constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

bool mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

/* -------------------------------------------------------------------------- */
/* Exact double -> FP16 round-to-nearest-even                                  */
/* -------------------------------------------------------------------------- */

uint16_t f64_to_f16_rne(double d)
{
	uint64_t bits = 0u;
	std::memcpy(&bits, &d, sizeof(bits));
	const uint32_t sign = static_cast<uint32_t>((bits >> 48) & 0x8000u);
	const uint32_t ex   = static_cast<uint32_t>((bits >> 52) & 0x7FFu);
	const uint64_t mant = bits & ((uint64_t{1} << 52) - 1u);

	if (ex == 0x7FFu)
		return static_cast<uint16_t>(sign | (mant != 0u ? 0x7E00u : 0x7C00u));
	if (ex == 0u)
		return static_cast<uint16_t>(sign);

	const int32_t  e = static_cast<int32_t>(ex) - 1023;
	const uint64_t m = mant | (uint64_t{1} << 52); /* value = m * 2^(e - 52) */
	if (e > 16)
		return static_cast<uint16_t>(sign | 0x7C00u);

	const bool     normal = (e >= -14);
	const int32_t  shift  = normal ? 42 : (42 + (-14 - e));
	if (shift > 63)
		return static_cast<uint16_t>(sign);

	uint64_t q         = m >> shift;
	const uint64_t rem = m & ((uint64_t{1} << shift) - 1u);
	const uint64_t hlf = uint64_t{1} << (shift - 1);
	if (rem > hlf || (rem == hlf && (q & 1u) != 0u))
		q++;

	uint32_t res = 0u;
	if (normal) {
		/* q in [1024, 2048]; q == 2048 carries into the exponent. */
		res = (static_cast<uint32_t>(e + 15) << 10) + static_cast<uint32_t>(q - 1024u);
		if (res >= 0x7C00u)
			res = 0x7C00u;
	} else {
		res = static_cast<uint32_t>(q); /* q == 1024 becomes the smallest normal */
	}
	return static_cast<uint16_t>(sign | res);
}

/* -------------------------------------------------------------------------- */
/* Plane scalar access                                                         */
/* -------------------------------------------------------------------------- */

inline float read_float_plane(const uint8_t *base, PlaneDtype dt, uint64_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, base + idx * 4u, 4u);
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(base + idx * 2u));
	return bf16_to_f32(read_u16_le(base + idx * 2u));
}

inline void read_float_vec128(const uint8_t *base, PlaneDtype dt, uint64_t start, float *dst)
{
	for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
		dst[i] = read_float_plane(base, dt, start + i);
}

/* -------------------------------------------------------------------------- */
/* Bundle geometry                                                             */
/* -------------------------------------------------------------------------- */

struct Exl3Geom {
	uint32_t     halves = 0u;
	Exl3Codebook cb     = Exl3Codebook::Inst3;
	uint64_t     K      = 0u;
	uint64_t     n_pad  = 0u;
	uint64_t     tb     = 0u; /* trellis bytes per expert */
	uint64_t     suh_eb = 0u; /* suh element bytes */
	uint64_t     svh_eb = 0u; /* svh element bytes */
};

int geom_from_bundle(const WeightBundle &wb, uint64_t K, Exl3Geom &g)
{
	if (wb.format != WeightFormat::Exl3 || wb.ggml_type != GgmlType::Unknown ||
	    wb.n_planes != 3u || wb.group_size != kExl3HadamardDim)
		return -EINVAL;
	if (K == 0u || (K % kExl3HadamardDim) != 0u)
		return -EINVAL;

	if (wb.format_meta[0] == 0u || wb.format_meta[0] > 16u)
		return -EINVAL;
	const uint32_t halves = static_cast<uint32_t>(wb.format_meta[0]);
	Exl3Codebook cb = Exl3Codebook::Inst3;
	if (!exl3_codebook_from_flags(wb.format_flags, cb) || !exl3_halves_valid(halves, cb))
		return -EINVAL;
	const bool half_flag = (wb.format_flags & kExl3FlagHalfBit) != 0u;
	if (half_flag != ((halves & 1u) != 0u) || wb.bits != halves / 2u)
		return -EINVAL;

	const uint64_t n_pad = wb.format_meta[1];
	if (n_pad == 0u || (n_pad % kExl3HadamardDim) != 0u)
		return -EINVAL;
	const uint64_t tb = exl3_trellis_nbytes(K, n_pad, halves);
	if (tb == 0u || tb > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return -EINVAL;

	if (wb.planes[0].dtype != PlaneDtype::I16 ||
	    !plane_dtype_is_float(wb.planes[1].dtype) ||
	    !plane_dtype_is_float(wb.planes[2].dtype))
		return -EINVAL;

	g.halves = halves;
	g.cb     = cb;
	g.K      = K;
	g.n_pad  = n_pad;
	g.tb     = tb;
	g.suh_eb = plane_dtype_bytes(wb.planes[1].dtype);
	g.svh_eb = plane_dtype_bytes(wb.planes[2].dtype);
	return 0;
}

/* Readable view of a materialized bundle (single matrix / expert-sliced 2D). */
struct Exl3View {
	Exl3Geom       g;
	const uint8_t *trellis = nullptr;
	const uint8_t *suh     = nullptr;
	const uint8_t *svh     = nullptr;
	PlaneDtype     suh_dt  = PlaneDtype::F32;
	PlaneDtype     svh_dt  = PlaneDtype::F32;
};

bool planes_data_ok(const WeightBundle &wb)
{
	for (uint32_t p = 0u; p < 3u; p++) {
		if (!wb.planes[p].data)
			return false;
	}
	return true;
}

bool view_from_bundle(const WeightBundle &wb, uint64_t K, Exl3View &v)
{
	if (!wb.materialized || geom_from_bundle(wb, K, v.g) != 0 || !planes_data_ok(wb))
		return false;
	uint64_t suh_need = 0u, svh_need = 0u;
	if (!mul_u64(v.g.K, v.g.suh_eb, suh_need) || !mul_u64(v.g.n_pad, v.g.svh_eb, svh_need))
		return false;
	if (wb.planes[0].nbytes < v.g.tb || wb.planes[1].nbytes < suh_need ||
	    wb.planes[2].nbytes < svh_need)
		return false;
	v.trellis = wb.planes[0].data;
	v.suh     = wb.planes[1].data;
	v.svh     = wb.planes[2].data;
	v.suh_dt  = wb.planes[1].dtype;
	v.svh_dt  = wb.planes[2].dtype;
	return true;
}

uint16_t decode_state_bytes(const uint8_t *tile_bytes, uint32_t halves, uint32_t p)
{
	const uint32_t ring = 128u * halves;
	const uint32_t n32  = 4u * halves;
	const uint32_t q    = p + 1u;
	uint32_t end = 0u;
	if ((halves & 1u) == 0u) {
		end = q * (halves / 2u);
	} else {
		const uint32_t ka = (halves - 1u) / 2u;
		end = (q * (2u * ka + 1u) - (q & 1u)) / 2u;
	}
	const uint32_t start   = (end + ring - 16u) % ring;
	const uint32_t w_idx   = start >> 5;
	const uint32_t bit_off = start & 31u;
	const uint32_t w_next  = (w_idx + 1u == n32) ? 0u : (w_idx + 1u);

	const uint32_t a = static_cast<uint32_t>(read_u16_le(tile_bytes + 4u * w_idx)) |
			   (static_cast<uint32_t>(read_u16_le(tile_bytes + 4u * w_idx + 2u)) << 16);
	if (bit_off <= 16u)
		return static_cast<uint16_t>((a >> (16u - bit_off)) & 0xFFFFu);
	const uint32_t b = static_cast<uint32_t>(read_u16_le(tile_bytes + 4u * w_next)) |
			   (static_cast<uint32_t>(read_u16_le(tile_bytes + 4u * w_next + 2u)) << 16);
	return static_cast<uint16_t>(((a << (bit_off - 16u)) | (b >> (48u - bit_off))) & 0xFFFFu);
}

/* Decode one 16x16 tile into t[tk][tn] (FP32 codebook values). */
void decode_tile(const uint8_t *tile, uint32_t halves, Exl3Codebook cb, float t[16][16])
{
	for (uint32_t p = 0u; p < 256u; p++) {
		const uint32_t l  = p >> 3;
		const uint32_t j  = p & 7u;
		const uint32_t tk = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);
		const uint32_t tn = (l >> 2) + 8u * (j >> 2);
		t[tk][tn] = exl3_codebook_f32(decode_state_bytes(tile, halves, p), cb);
	}
}

inline const uint8_t *tile_ptr(const Exl3View &v, uint64_t kt, uint64_t nt)
{
	const uint64_t ntn = v.g.n_pad / kExl3TileDim;
	return v.trellis + (kt * ntn + nt) * static_cast<uint64_t>(exl3_tile_words_u16(v.g.halves)) * 2u;
}
inline float hadamard_scale()
{
	return 1.0f / std::sqrt(128.0f);
}

/* H_128[c, col] for all c (orthonormal Sylvester). */
void hadamard_column(uint32_t col, double *h)
{
	const double s = static_cast<double>(hadamard_scale());
	for (uint32_t c = 0u; c < kExl3HadamardDim; c++)
		h[c] = (__builtin_popcount(c & col) & 1) ? -s : s;
}

/* -------------------------------------------------------------------------- */
/* Validation                                                                  */
/* -------------------------------------------------------------------------- */

bool stride_ok(uint64_t stride, uint64_t per_expert, bool is_expert, bool allow_shared)
{
	if (stride == per_expert)
		return true;
	return stride == 0u && allow_shared && !is_expert;
}

int tv_bundle_checks(const TensorView &tv,
		     uint32_t ndims,
		     uint64_t K,
		     uint64_t R,
		     bool is_expert)
{
	if (tv.format != WeightFormat::Exl3 || tv.type != GgmlType::Unknown ||
	    tv.ndims != ndims || K == 0u || R == 0u || K > kU32Max || R > kU32Max ||
	    tv.dims[0] != K || tv.dims[1] != R)
		return -EINVAL;
	int rc = exl3_validate_bundle(tv.bundle, static_cast<uint32_t>(K),
				      static_cast<uint32_t>(R), is_expert);
	if (rc != 0)
		return rc;
	if (tv.bundle.materialized && !planes_data_ok(tv.bundle))
		return -EINVAL;
	return 0;
}

int exl3_validate_matrix_op(const TensorView &tv, uint64_t expected_in, uint64_t expected_out)
{
	if (expected_in == 0u || expected_out == 0u ||
	    tv.dims[0] != expected_in || tv.dims[1] != expected_out)
		return -EINVAL;
	return tv_bundle_checks(tv, 2u, expected_in, expected_out, false);
}

int exl3_validate_expert_op(const TensorView &tv,
			    uint64_t expected_in,
			    uint64_t expected_out,
			    uint64_t expected_experts)
{
	if (expected_experts == 0u || expected_experts > kU32Max ||
	    tv.ndims != 3u || tv.dims[2] != expected_experts)
		return -EINVAL;
	int rc = tv_bundle_checks(tv, 3u, expected_in, expected_out, true);
	if (rc != 0)
		return rc;

	const WeightBundle &wb = tv.bundle;
	Exl3Geom g;
	if (geom_from_bundle(wb, expected_in, g) != 0)
		return -EINVAL;
	const uint64_t E = expected_experts;
	uint64_t need = 0u;
	if (!mul_u64(E, g.tb, need) || need > wb.planes[0].nbytes)
		return -EINVAL;
	const uint64_t suh_stride = wb.planes[1].expert_stride;
	const uint64_t svh_stride = wb.planes[2].expert_stride;
	if (suh_stride != 0u) {
		if (!mul_u64(E, suh_stride, need) || need > wb.planes[1].nbytes)
			return -EINVAL;
	}
	if (!mul_u64(E, svh_stride, need) || need > wb.planes[2].nbytes)
		return -EINVAL;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Slicing                                                                     */
/* -------------------------------------------------------------------------- */

int exl3_slice_rows_op(const TensorView &mat,
		       uint64_t row_off,
		       uint64_t n_rows,
		       TensorView &out)
{
	if (mat.format != WeightFormat::Exl3 || mat.ndims != 2u)
		return -EINVAL;
	if (exl3_validate_matrix_op(mat, mat.dims[0], mat.dims[1]) != 0)
		return -EINVAL;
	const uint64_t R = mat.dims[1];
	if (n_rows == 0u || row_off > R || n_rows > R - row_off)
		return -EINVAL;
	if (row_off != 0u || n_rows != R)
		return -ENOTSUP;
	out = mat;
	return 0;
}

int exl3_slice_expert_op(const TensorView &t3d,
			 uint32_t expert_idx,
			 uint64_t row_off,
			 uint64_t n_rows,
			 TensorView &out)
{
	if (t3d.format != WeightFormat::Exl3 || t3d.ndims != 3u ||
	    !t3d.bundle.materialized || expert_idx >= t3d.dims[2])
		return -EINVAL;
	if (exl3_validate_expert_op(t3d, t3d.dims[0], t3d.dims[1], t3d.dims[2]) != 0)
		return -EINVAL;
	const uint64_t R = t3d.dims[1];
	if (row_off > R || n_rows > R - row_off)
		return -EINVAL;
	if (row_off != 0u || (n_rows != 0u && n_rows != R))
		return -ENOTSUP;

	Exl3Geom g;
	if (geom_from_bundle(t3d.bundle, t3d.dims[0], g) != 0)
		return -EINVAL;

	TensorView res{};
	res.name    = t3d.name;
	res.format  = WeightFormat::Exl3;
	res.type    = GgmlType::Unknown;
	res.ndims   = 2u;
	res.dims[0] = t3d.dims[0];
	res.dims[1] = R;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle  = t3d.bundle;
	res.bundle.materialized = true;

	const uint64_t e = expert_idx;
	for (uint32_t p = 0u; p < 3u; p++) {
		const WeightPlane &src = t3d.bundle.planes[p];
		WeightPlane       &dst = res.bundle.planes[p];
		uint64_t per = 0u;
		if (p == 0u)
			per = g.tb;
		else if (p == 1u)
			per = g.K * g.suh_eb;
		else
			per = g.n_pad * g.svh_eb;
		uint64_t off = 0u;
		if (!mul_u64(e, src.expert_stride, off) || off > src.nbytes ||
		    per > src.nbytes - off)
			return -EINVAL;
		dst.data          = src.data + off;
		dst.nbytes        = static_cast<size_t>(per);
		dst.expert_stride = src.expert_stride;
	}
	res.data   = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Row dequant / dot (stack only)                                              */
/* -------------------------------------------------------------------------- */

void exl3_dequant_row_op(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, float *out)
{
	if (!out || ne0 == 0u)
		return;
	Exl3View v;
	if (!view_from_bundle(b, ne0, v) || row_idx >= v.g.n_pad) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	const uint32_t col = static_cast<uint32_t>(row_idx & 127u);
	const uint64_t blk = row_idx >> 7;
	const float    sv  = read_float_plane(v.svh, v.svh_dt, row_idx);
	double hcol[128];
	hadamard_column(col, hcol);

	float  tile[16][16];
	float  suh[128];
	float  f[128];
	double acc[128];
	const uint64_t nk = ne0 / kExl3HadamardDim;
	for (uint64_t kc = 0u; kc < nk; kc++) {
		const uint64_t kbase = kc * kExl3HadamardDim;
		for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
			acc[i] = 0.0;
		for (uint32_t ktl = 0u; ktl < 8u; ktl++) {
			const uint64_t kt = kc * 8u + ktl;
			for (uint32_t ntl = 0u; ntl < 8u; ntl++) {
				decode_tile(tile_ptr(v, kt, blk * 8u + ntl), v.g.halves, v.g.cb, tile);
				for (uint32_t tk = 0u; tk < 16u; tk++) {
					double s = 0.0;
					for (uint32_t tn = 0u; tn < 16u; tn++)
						s += static_cast<double>(tile[tk][tn]) * hcol[ntl * 16u + tn];
					acc[ktl * 16u + tk] += s;
				}
			}
		}
		for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
			f[i] = static_cast<float>(acc[i]);
		exl3_fwht_128(f);
		read_float_vec128(v.suh, v.suh_dt, kbase, suh);
		for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
			out[kbase + i] = (f[i] * suh[i]) * sv;
	}
}

float exl3_dot_row_op(const WeightBundle &b, uint64_t row_idx, const float *x, uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	Exl3View v;
	if (!view_from_bundle(b, ne0, v) || row_idx >= v.g.n_pad)
		return 0.0f;
	const uint32_t col = static_cast<uint32_t>(row_idx & 127u);
	const uint64_t blk = row_idx >> 7;
	double hcol[128];
	hadamard_column(col, hcol);

	float  tile[16][16];
	float  suh[128];
	float  xr[128];
	double z[128];
	for (uint32_t c = 0u; c < kExl3HadamardDim; c++)
		z[c] = 0.0;
	const uint64_t nk = ne0 / kExl3HadamardDim;
	for (uint64_t kc = 0u; kc < nk; kc++) {
		const uint64_t kbase = kc * kExl3HadamardDim;
		read_float_vec128(v.suh, v.suh_dt, kbase, suh);
		for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
			xr[i] = x[kbase + i] * suh[i];
		exl3_fwht_128(xr);
		for (uint32_t ktl = 0u; ktl < 8u; ktl++) {
			const uint64_t kt = kc * 8u + ktl;
			for (uint32_t ntl = 0u; ntl < 8u; ntl++) {
				decode_tile(tile_ptr(v, kt, blk * 8u + ntl), v.g.halves, v.g.cb, tile);
				for (uint32_t tk = 0u; tk < 16u; tk++) {
					const double xv = static_cast<double>(xr[ktl * 16u + tk]);
					for (uint32_t tn = 0u; tn < 16u; tn++)
						z[ntl * 16u + tn] += xv * static_cast<double>(tile[tk][tn]);
				}
			}
		}
	}
	double sum = 0.0;
	for (uint32_t c = 0u; c < kExl3HadamardDim; c++)
		sum += hcol[c] * z[c];
	const double sv = static_cast<double>(read_float_plane(v.svh, v.svh_dt, row_idx));
	return static_cast<float>(sv * sum);
}

void exl3_plan_rows_op(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                       uint64_t n_rows, WeightSlicePlan &out)
{
	out = WeightSlicePlan{};
	out.status = SlicePlanStatus::HardError;
	out.err_code = -EINVAL;

	if (src.format != WeightFormat::Exl3 || src.ggml_type != GgmlType::Unknown || K == 0u ||
	    R == 0u || K > kU32Max || R > kU32Max || n_rows == 0u || row_off > R ||
	    n_rows > R - row_off)
		return;

	WeightBundle meta_parent = src;
	meta_parent.materialized = false;
	for (uint32_t p = 0u; p < meta_parent.n_planes && p < kMaxWeightPlanes; p++)
		meta_parent.planes[p].data = nullptr;
	if (exl3_validate_bundle(meta_parent, static_cast<uint32_t>(K), static_cast<uint32_t>(R),
	                         false) != 0)
		return;

	if (row_off != 0u || n_rows != R) {
		out.status = SlicePlanStatus::Unsliceable;
		out.err_code = -ENOTSUP;
		return;
	}

	WeightBundle dst = meta_parent;
	for (uint32_t p = 0u; p < dst.n_planes; p++) {
		out.spans[p] = {static_cast<uint8_t>(p), 0u, dst.planes[p].nbytes,
		                dst.planes[p].tile_row_phase};
		dst.planes[p].data = nullptr;
		dst.planes[p].expert_stride = 0u;
	}
	out.status = SlicePlanStatus::Ready;
	out.err_code = 0;
	out.K = K;
	out.R = n_rows;
	out.out_meta = dst;
}

const QuantCpuOps kExl3CpuOps = {
	WeightFormat::Exl3,
	"exl3",
	&exl3_validate_matrix_op,
	&exl3_validate_expert_op,
	&exl3_slice_rows_op,
	&exl3_slice_expert_op,
	&exl3_dequant_row_op,
	&exl3_dot_row_op,
	nullptr,
	&exl3_plan_rows_op,
};

} /* namespace */

/* -------------------------------------------------------------------------- */
/* Public helpers                                                              */
/* -------------------------------------------------------------------------- */

bool exl3_halves_valid(uint32_t halves, Exl3Codebook cb)
{
	if (halves >= 2u && halves <= 16u && (halves & 1u) == 0u)
		return cb == Exl3Codebook::Inst3 || cb == Exl3Codebook::Mcg ||
		       cb == Exl3Codebook::Mul1;
	if (halves == 3u || halves == 5u || halves == 7u)
		return cb == Exl3Codebook::Mul1;
	return false;
}

bool exl3_codebook_from_flags(uint32_t format_flags, Exl3Codebook &out)
{
	if ((format_flags & ~(kExl3CodebookMask | kExl3FlagHalfBit)) != 0u)
		return false;
	const uint32_t cb = format_flags & kExl3CodebookMask;
	if (cb > static_cast<uint32_t>(Exl3Codebook::Mul1))
		return false;
	out = static_cast<Exl3Codebook>(cb);
	return true;
}

uint32_t exl3_tile_words_u16(uint32_t halves)
{
	return 8u * halves;
}

uint64_t exl3_trellis_nbytes(uint64_t K, uint64_t N_pad, uint32_t halves)
{
	if (K == 0u || N_pad == 0u || halves == 0u ||
	    (K % kExl3TileDim) != 0u || (N_pad % kExl3TileDim) != 0u)
		return 0u;
	uint64_t tiles = 0u, bytes = 0u;
	if (!mul_u64(K / kExl3TileDim, N_pad / kExl3TileDim, tiles) ||
	    !mul_u64(tiles, static_cast<uint64_t>(exl3_tile_words_u16(halves)) * 2u, bytes))
		return 0u;
	return bytes;
}

uint16_t exl3_decode_state(const uint16_t *tile_u16, uint32_t halves, uint32_t p)
{
	return decode_state_bytes(reinterpret_cast<const uint8_t *>(tile_u16), halves, p);
}

uint16_t exl3_codebook_f16_bits(uint16_t s, Exl3Codebook cb)
{
	const uint32_t su = static_cast<uint32_t>(s);
	if (cb == Exl3Codebook::Mul1) {
		const uint32_t x = su * kExl3Mul1Mul;
		const uint32_t h = 1024u + (x & 0xFFu) + ((x >> 8) & 0xFFu) +
				   ((x >> 16) & 0xFFu) + (x >> 24);
		const double val = static_cast<double>(h) *
					   static_cast<double>(f16_to_f32(kExl3Mul1ScaleF16)) +
				   static_cast<double>(f16_to_f32(kExl3Mul1BiasF16));
		return f64_to_f16_rne(val);
	}
	uint32_t x = 0u;
	if (cb == Exl3Codebook::Mcg)
		x = su * kExl3McgMul;
	else
		x = su * kExl3Inst3Mul + kExl3Inst3Add;
	const uint32_t m = (x & kExl3Mask) ^ kExl3Flip;
	/* Sum of two FP16 values is exact in double; one RN-even rounding to FP16. */
	const double sum = static_cast<double>(f16_to_f32(static_cast<uint16_t>(m & 0xFFFFu))) +
			   static_cast<double>(f16_to_f32(static_cast<uint16_t>(m >> 16)));
	return f64_to_f16_rne(sum);
}

float exl3_codebook_f32(uint16_t s, Exl3Codebook cb)
{
	return f16_to_f32(exl3_codebook_f16_bits(s, cb));
}

void exl3_fwht_128(float *v)
{
	for (uint32_t h = 1u; h < kExl3HadamardDim; h <<= 1) {
		for (uint32_t i = 0u; i < kExl3HadamardDim; i += 2u * h) {
			for (uint32_t j = i; j < i + h; j++) {
				const float a = v[j];
				const float b = v[j + h];
				v[j]     = a + b;
				v[j + h] = a - b;
			}
		}
	}
	const float scale = hadamard_scale();
	for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
		v[i] *= scale;
}

int exl3_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	if (R == 0u)
		return -EINVAL;
	Exl3Geom g;
	int rc = geom_from_bundle(wb, K, g);
	if (rc != 0)
		return rc;
	if (g.n_pad < R || g.n_pad - R >= kExl3HadamardDim)
		return -EINVAL;

	const WeightPlane &p0 = wb.planes[0];
	if (p0.layout != PlaneLayout::OpaqueBlob || p0.tile_r != kExl3TileDim ||
	    p0.tile_k != kExl3TileDim || p0.row_bytes != 0u || p0.tile_row_phase != 0u ||
	    p0.nbytes < g.tb || !stride_ok(p0.expert_stride, g.tb, is_expert, true))
		return -EINVAL;

	const WeightPlane &p1 = wb.planes[1];
	const uint64_t suh_per = g.K * g.suh_eb;
	if (p1.layout != PlaneLayout::InputVec || p1.row_bytes != 0u ||
	    p1.nbytes < suh_per || !stride_ok(p1.expert_stride, suh_per, false, true))
		return -EINVAL;
	if (is_expert && p1.expert_stride != 0u && p1.expert_stride != suh_per)
		return -EINVAL;

	const WeightPlane &p2 = wb.planes[2];
	const uint64_t svh_per = g.n_pad * g.svh_eb;
	if (p2.nbytes < svh_per || p2.tile_row_phase != 0u ||
	    !stride_ok(p2.expert_stride, svh_per, is_expert, true))
		return -EINVAL;
	if (g.n_pad == R) {
		if (p2.layout != PlaneLayout::OutputVec || p2.tile_r != 1u || p2.tile_k != 1u ||
		    p2.row_bytes != g.svh_eb)
			return -EINVAL;
	} else {
		if (p2.layout != PlaneLayout::Tiled2D || p2.tile_r != kExl3HadamardDim ||
		    p2.tile_k != 1u || p2.row_bytes != kExl3HadamardDim * g.svh_eb)
			return -EINVAL;
	}
	return 0;
}

void exl3_dequant_block_128(const WeightBundle &wb,
			    uint64_t blk_n,
			    uint64_t K,
			    float *out_128_by_K)
{
	if (!out_128_by_K)
		return;
	float *out = out_128_by_K;
	const size_t out_n = static_cast<size_t>(kExl3HadamardDim) * static_cast<size_t>(K);
	Exl3View v;
	if (!view_from_bundle(wb, K, v) || blk_n >= v.g.n_pad / kExl3HadamardDim) {
		std::memset(out, 0, out_n * sizeof(float));
		return;
	}

	float svh[128];
	read_float_vec128(v.svh, v.svh_dt, blk_n * kExl3HadamardDim, svh);

	float tile[16][16];
	float suh[128];
	float col[128];
	const uint64_t nk = K / kExl3HadamardDim;
	for (uint64_t kc = 0u; kc < nk; kc++) {
		const uint64_t kbase = kc * kExl3HadamardDim;
		/* W_q chunk, transposed into out[c * K + k]. */
		for (uint32_t ktl = 0u; ktl < 8u; ktl++) {
			const uint64_t kt = kc * 8u + ktl;
			for (uint32_t ntl = 0u; ntl < 8u; ntl++) {
				decode_tile(tile_ptr(v, kt, blk_n * 8u + ntl), v.g.halves, v.g.cb, tile);
				for (uint32_t tn = 0u; tn < 16u; tn++) {
					float *dst = out + static_cast<size_t>(ntl * 16u + tn) * K +
						     kbase + ktl * 16u;
					for (uint32_t tk = 0u; tk < 16u; tk++)
						dst[tk] = tile[tk][tn];
				}
			}
		}
		/* H_N across the 128 output columns for every k of the chunk. */
		for (uint32_t i = 0u; i < kExl3HadamardDim; i++) {
			float *base = out + kbase + i;
			for (uint32_t c = 0u; c < kExl3HadamardDim; c++)
				col[c] = base[static_cast<size_t>(c) * K];
			exl3_fwht_128(col);
			for (uint32_t c = 0u; c < kExl3HadamardDim; c++)
				base[static_cast<size_t>(c) * K] = col[c];
		}
		/* H_K along the chunk, then suh[k] and svh[n]. */
		read_float_vec128(v.suh, v.suh_dt, kbase, suh);
		for (uint32_t c = 0u; c < kExl3HadamardDim; c++) {
			float *row = out + static_cast<size_t>(c) * K + kbase;
			exl3_fwht_128(row);
			for (uint32_t i = 0u; i < kExl3HadamardDim; i++)
				row[i] = (row[i] * suh[i]) * svh[c];
		}
	}
}

const QuantCpuOps &exl3_cpu_ops()
{
	return kExl3CpuOps;
}

} /* namespace cinder */
