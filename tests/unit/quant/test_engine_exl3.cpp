/*
 * Cinder: tests/test_engine_exl3.cpp
 *
 * Offline unit test suite for native ExLlamaV3 (WeightFormat::Exl3) zero-copy
 * weight format:
 *   1. All 27 valid codebook x width combinations (bit-exact uint16_t parity
 *      against an independent bit-by-bit reference decoder + half-bit rejections).
 *   2. Exact 128x128 Sylvester Hadamard block dequantization, row dequant, dot
 *      product, and load_weight_f32 against an independent double-precision
 *      diag(suh) * H_K * W_q * H_N * diag(svh) reference (incl. padded R < N_pad).
 *   3. Exl3SafetensorsStore & open_model_store() detection (config.json and
 *      fallback quantization_config.json), zero-copy mmap verification,
 *      total_nbytes(), materialize_tensor() -ENOTSUP fast-fail, legacy packed
 *      su/sv unpacking, and padded lm_head Tiled2D(128,1) svh span.
 *   4. Negative validation & slicing rejections.
 *   5. End-to-end CpuRefBackend forward-pass parity on synthetic 1-layer dense
 *      Qwen3 and 1-layer qwen35moe (FullAttention) EXL3 checkpoints vs F32.
 */
#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/lora.h"
#include "formats/model_store.h"
#include "quant/quant_exl3.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_exl3_test_" + tag + "_" + std::to_string(getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path);
	}
	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
	TempDir(TempDir &&) = delete;
	TempDir &operator=(TempDir &&) = delete;
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_safetensors_file(const fs::path &path, const std::vector<SfTensor> &tensors)
{
	std::ostringstream oss;
	oss << '{';
	size_t off = 0u;
	for (size_t i = 0u; i < tensors.size(); i++) {
		const auto &t = tensors[i];
		if (i > 0u)
			oss << ',';
		oss << '"' << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
		for (size_t d = 0u; d < t.shape.size(); d++) {
			if (d > 0u)
				oss << ',';
			oss << t.shape[d];
		}
		oss << "],\"data_offsets\":[" << off << ',' << (off + t.bytes.size()) << "]}";
		off += t.bytes.size();
	}
	oss << '}';

	std::string hstr = oss.str();
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');

	std::ofstream f(path, std::ios::binary);
	uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors) {
		if (!t.bytes.empty()) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
		}
	}
}

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

const char *plane_dtype_sf_str(PlaneDtype dt)
{
	if (dt == PlaneDtype::F32)  return "F32";
	if (dt == PlaneDtype::F16)  return "F16";
	return "BF16";
}

std::vector<uint8_t> encode_float_vec(const std::vector<float> &vals,
				      PlaneDtype dt,
				      std::vector<double> *roundtrip_f64 = nullptr)
{
	std::vector<uint8_t> out;
	if (roundtrip_f64)
		roundtrip_f64->resize(vals.size());

	if (dt == PlaneDtype::F32) {
		out.resize(vals.size() * 4u);
		std::memcpy(out.data(), vals.data(), out.size());
		if (roundtrip_f64) {
			for (size_t i = 0u; i < vals.size(); i++)
				(*roundtrip_f64)[i] = static_cast<double>(vals[i]);
		}
	} else if (dt == PlaneDtype::BF16) {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			const uint16_t h = f32_to_bf16(vals[i]);
			write_u16_le(out.data() + i * 2u, h);
			if (roundtrip_f64)
				(*roundtrip_f64)[i] = static_cast<double>(bf16_to_f32(h));
		}
	} else {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			const uint16_t h = f32_to_f16(vals[i]);
			write_u16_le(out.data() + i * 2u, h);
			if (roundtrip_f64)
				(*roundtrip_f64)[i] = static_cast<double>(f16_to_f32(h));
		}
	}
	return out;
}

void add_float_sf_tensor(std::vector<SfTensor> &list,
			 const std::string &name,
			 const std::vector<uint64_t> &shape,
			 const std::vector<float> &vals,
			 PlaneDtype dt)
{
	SfTensor t;
	t.name  = name;
	t.dtype = plane_dtype_sf_str(dt);
	t.shape = shape;
	t.bytes = encode_float_vec(vals, dt, nullptr);
	list.push_back(std::move(t));
}

/* ========================================================================= */
/* Independent Bit-by-Bit Bitstream, Codebook, and FP64 Hadamard References  */
/* ========================================================================= */

uint16_t ref_decode_state_bit_by_bit(const uint16_t *tile_u16,
				     uint32_t halves,
				     uint32_t p)
{
	const uint32_t n32  = 4u * halves;
	const uint32_t ring = 128u * halves;

	std::vector<uint8_t> bit_ring(ring, 0u);
	for (uint32_t wi = 0u; wi < n32; wi++) {
		const uint32_t w32 = static_cast<uint32_t>(tile_u16[2u * wi]) |
				     (static_cast<uint32_t>(tile_u16[2u * wi + 1u]) << 16);
		for (uint32_t b = 0u; b < 32u; b++)
			bit_ring[wi * 32u + b] = static_cast<uint8_t>((w32 >> (31u - b)) & 1u);
	}

	uint32_t end_bit = 0u;
	if ((halves & 1u) == 0u) {
		end_bit = (p + 1u) * (halves / 2u);
	} else {
		const uint32_t ka = (halves - 1u) / 2u;
		end_bit = ((p + 1u) * (2u * ka + 1u) - ((p + 1u) & 1u)) / 2u;
	}

	const uint32_t start_bit = (end_bit + ring - 16u) % ring;
	uint16_t s = 0u;
	for (uint32_t k = 0u; k < 16u; k++) {
		s = static_cast<uint16_t>((s << 1) | bit_ring[(start_bit + k) % ring]);
	}
	return s;
}

uint16_t ref_codebook_f16_bits(uint16_t s, Exl3Codebook cb)
{
	if (cb == Exl3Codebook::Inst3) {
		const uint32_t x = static_cast<uint32_t>(s) * 89226354u + 64248484u;
		const uint32_t m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
		const float sum  = f16_to_f32(static_cast<uint16_t>(m & 0xFFFFu)) +
				   f16_to_f32(static_cast<uint16_t>(m >> 16));
		return f32_to_f16(sum);
	}
	if (cb == Exl3Codebook::Mcg) {
		const uint32_t x = static_cast<uint32_t>(s) * 0xCBAC1FEDu;
		const uint32_t m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
		const float sum  = f16_to_f32(static_cast<uint16_t>(m & 0xFFFFu)) +
				   f16_to_f32(static_cast<uint16_t>(m >> 16));
		return f32_to_f16(sum);
	}
	const uint32_t x = static_cast<uint32_t>(s) * 0x83DCD12Du;
	const uint32_t h = 1024u + (x & 0xFFu) + ((x >> 8) & 0xFFu) +
			   ((x >> 16) & 0xFFu) + (x >> 24);
	const float val = static_cast<float>(h) * f16_to_f32(0x1EEEu) +
			  f16_to_f32(0xC931u);
	return f32_to_f16(val);
}

uint32_t popcnt_u32(uint32_t x)
{
	uint32_t c = 0u;
	while (x != 0u) {
		c += (x & 1u);
		x >>= 1;
	}
	return c;
}

const std::vector<double> &get_h128_matrix_f64()
{
	static const std::vector<double> H = []() {
		std::vector<double> m(128u * 128u);
		const double inv_sqrt = 1.0 / std::sqrt(128.0);
		for (uint32_t i = 0u; i < 128u; i++) {
			for (uint32_t j = 0u; j < 128u; j++) {
				const double sgn = (popcnt_u32(i & j) & 1u) ? -1.0 : 1.0;
				m[i * 128u + j] = sgn * inv_sqrt;
			}
		}
		return m;
	}();
	return H;
}

/*
 * Independent double-precision reference of:
 *   W[K, N_pad] = diag(suh) * H_K * W_q * H_N * diag(svh)
 * returned in Cinder row-major [R, K] layout (row r = output r, col k = input k).
 */
std::vector<float> ref_dequant_exl3_matrix_f64(const uint16_t *trellis_u16,
					       uint64_t K,
					       uint64_t N_pad,
					       uint64_t R,
					       uint32_t halves,
					       Exl3Codebook cb,
					       const std::vector<double> &suh_f64,
					       const std::vector<double> &svh_f64)
{
	const uint64_t kt_total = K / 16u;
	const uint64_t nt_total = N_pad / 16u;
	const uint64_t w16      = 8u * static_cast<uint64_t>(halves);

	/* 1. Unpack W_q[K, N_pad] using independent bit-by-bit decoder + codebook */
	std::vector<double> wq(static_cast<size_t>(K * N_pad), 0.0);
	for (uint64_t kt = 0u; kt < kt_total; kt++) {
		for (uint64_t nt = 0u; nt < nt_total; nt++) {
			const uint16_t *tile = trellis_u16 + (kt * nt_total + nt) * w16;
			for (uint32_t p = 0u; p < 256u; p++) {
				const uint32_t l  = p >> 3;
				const uint32_t j  = p & 7u;
				const uint32_t tk = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);
				const uint32_t tn = (l >> 2) + 8u * (j >> 2);
				const uint16_t s  = ref_decode_state_bit_by_bit(tile, halves, p);
				const uint16_t h  = ref_codebook_f16_bits(s, cb);
				wq[static_cast<size_t>((kt * 16u + tk) * N_pad + (nt * 16u + tn))] =
					static_cast<double>(f16_to_f32(h));
			}
		}
	}

	/* 2. Apply H_128 on both sides of each 128x128 block and scale by suh/svh */
	const auto &H = get_h128_matrix_f64();
	std::vector<float> out(static_cast<size_t>(R * K), 0.0f);
	std::vector<double> tmp(128u * 128u, 0.0);

	for (uint64_t k0 = 0u; k0 < K; k0 += 128u) {
		for (uint64_t n0 = 0u; n0 < N_pad; n0 += 128u) {
			/* tmp = H_128 * W_q_block */
			for (uint32_t i = 0u; i < 128u; i++) {
				for (uint32_t j = 0u; j < 128u; j++) {
					double acc = 0.0;
					for (uint32_t m = 0u; m < 128u; m++) {
						acc += H[i * 128u + m] *
						       wq[static_cast<size_t>((k0 + m) * N_pad + (n0 + j))];
					}
					tmp[i * 128u + j] = acc;
				}
			}
			/* U = tmp * H_128, then scale and transpose to [R, K] */
			for (uint32_t r = 0u; r < 128u; r++) {
				const uint64_t gr = n0 + r;
				if (gr >= R)
					continue;
				const double sv = svh_f64[static_cast<size_t>(gr)];
				for (uint32_t k = 0u; k < 128u; k++) {
					double acc = 0.0;
					for (uint32_t m = 0u; m < 128u; m++)
						acc += tmp[k * 128u + m] * H[m * 128u + r];
					const uint64_t gk = k0 + k;
					out[static_cast<size_t>(gr * K + gk)] =
						static_cast<float>(suh_f64[static_cast<size_t>(gk)] * acc * sv);
				}
			}
		}
	}
	return out;
}

struct Exl3SyntheticMatrix {
	uint64_t             K = 0u;
	uint64_t             N_pad = 0u;
	uint64_t             R = 0u;
	uint32_t             halves = 0u;
	Exl3Codebook         cb = Exl3Codebook::Inst3;
	PlaneDtype           suh_dt = PlaneDtype::F16;
	PlaneDtype           svh_dt = PlaneDtype::F16;
	std::vector<uint16_t> trellis_u16;
	std::vector<uint8_t>  suh_bytes;
	std::vector<uint8_t>  svh_bytes;
	std::vector<double>   suh_f64;
	std::vector<double>   svh_f64;
	TensorView            tv{};

	void init(uint64_t in_k,
		  uint64_t in_n_pad,
		  uint64_t in_r,
		  uint32_t in_halves,
		  Exl3Codebook in_cb,
		  PlaneDtype in_suh_dt,
		  PlaneDtype in_svh_dt,
		  std::mt19937 &rng,
		  float scale_mag = 0.25f)
	{
		K      = in_k;
		N_pad  = in_n_pad;
		R      = in_r;
		halves = in_halves;
		cb     = in_cb;
		suh_dt = in_suh_dt;
		svh_dt = in_svh_dt;

		const uint64_t n_u16 = exl3_trellis_nbytes(K, N_pad, halves) / 2u;
		trellis_u16.resize(static_cast<size_t>(n_u16));
		std::uniform_int_distribution<uint32_t> u16dist(0u, 0xFFFFu);
		for (uint16_t &w : trellis_u16)
			w = static_cast<uint16_t>(u16dist(rng));

		std::uniform_real_distribution<float> sdist(0.5f * scale_mag, scale_mag);
		std::uniform_int_distribution<uint32_t> sgndist(0u, 1u);
		std::vector<float> suh_raw(static_cast<size_t>(K));
		std::vector<float> svh_raw(static_cast<size_t>(N_pad));
		for (float &v : suh_raw)
			v = (sgndist(rng) ? -1.0f : 1.0f) * sdist(rng);
		for (float &v : svh_raw)
			v = (sgndist(rng) ? -1.0f : 1.0f) * sdist(rng);

		suh_bytes = encode_float_vec(suh_raw, suh_dt, &suh_f64);
		svh_bytes = encode_float_vec(svh_raw, svh_dt, &svh_f64);

		tv = TensorView{};
		tv.name        = "test.exl3.weight";
		tv.format      = WeightFormat::Exl3;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 2u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = 1u;
		tv.dims[3]     = 1u;
		tv.data        = reinterpret_cast<const uint8_t *>(trellis_u16.data());
		tv.nbytes      = trellis_u16.size() * 2u;

		tv.bundle.format         = WeightFormat::Exl3;
		tv.bundle.ggml_type      = GgmlType::Unknown;
		tv.bundle.n_planes       = 3u;
		tv.bundle.group_size     = kExl3HadamardDim;
		tv.bundle.bits           = halves / 2u;
		tv.bundle.format_flags   = static_cast<uint32_t>(cb) |
					   ((halves & 1u) ? kExl3FlagHalfBit : 0u);
		tv.bundle.format_meta[0] = halves;
		tv.bundle.format_meta[1] = static_cast<uint32_t>(N_pad);
		tv.bundle.materialized   = true;

		const uint64_t trellis_nb = trellis_u16.size() * 2u;
		const size_t   suh_eb     = plane_dtype_bytes(suh_dt);
		const size_t   svh_eb     = plane_dtype_bytes(svh_dt);

		tv.bundle.planes[0] = WeightPlane{
			reinterpret_cast<const uint8_t *>(trellis_u16.data()),
			trellis_nb,
			0u,
			trellis_nb,
			PlaneDtype::I16,
			PlaneLayout::OpaqueBlob,
			static_cast<uint16_t>(kExl3TileDim),
			static_cast<uint16_t>(kExl3TileDim),
			0u
		};
		tv.bundle.planes[1] = WeightPlane{
			suh_bytes.data(),
			suh_bytes.size(),
			0u,
			K * suh_eb,
			suh_dt,
			PlaneLayout::InputVec,
			1u,
			1u,
			0u
		};
		if (N_pad == R) {
			tv.bundle.planes[2] = WeightPlane{
				svh_bytes.data(),
				svh_bytes.size(),
				static_cast<uint32_t>(svh_eb),
				R * svh_eb,
				svh_dt,
				PlaneLayout::OutputVec,
				1u,
				1u,
				0u
			};
		} else {
			tv.bundle.planes[2] = WeightPlane{
				svh_bytes.data(),
				svh_bytes.size(),
				static_cast<uint32_t>(kExl3HadamardDim * svh_eb),
				N_pad * svh_eb,
				svh_dt,
				PlaneLayout::Tiled2D,
				static_cast<uint16_t>(kExl3HadamardDim),
				1u,
				0u
			};
		}
	}
};

/*
 * Helper to append an EXL3 tensor group (.trellis, .suh, .svh, optional .mcg/.mul1)
 * to `exl3_list` and optionally append its exact FP64-dequantized F32 [R, K] matrix
 * to `ref_list`.
 */
void add_exl3_projection(std::vector<SfTensor> &exl3_list,
			 std::vector<SfTensor> *ref_list,
			 const std::string &stem,
			 uint64_t R,
			 uint64_t K,
			 uint64_t N_pad,
			 uint32_t halves,
			 Exl3Codebook cb,
			 PlaneDtype suh_dt,
			 PlaneDtype svh_dt,
			 std::mt19937 &rng,
			 float scale_mag = 0.2f)
{
	Exl3SyntheticMatrix m;
	m.init(K, N_pad, R, halves, cb, suh_dt, svh_dt, rng, scale_mag);

	SfTensor tt;
	tt.name  = stem + ".trellis";
	tt.dtype = "I16";
	tt.shape = {K / 16u, N_pad / 16u, 8u * static_cast<uint64_t>(halves)};
	tt.bytes.resize(m.trellis_u16.size() * 2u);
	for (size_t i = 0u; i < m.trellis_u16.size(); i++)
		write_u16_le(tt.bytes.data() + i * 2u, m.trellis_u16[i]);
	exl3_list.push_back(std::move(tt));

	SfTensor suh;
	suh.name  = stem + ".suh";
	suh.dtype = plane_dtype_sf_str(suh_dt);
	suh.shape = {K};
	suh.bytes = m.suh_bytes;
	exl3_list.push_back(std::move(suh));

	SfTensor svh;
	svh.name  = stem + ".svh";
	svh.dtype = plane_dtype_sf_str(svh_dt);
	svh.shape = {N_pad};
	svh.bytes = m.svh_bytes;
	exl3_list.push_back(std::move(svh));

	if (cb == Exl3Codebook::Mcg) {
		SfTensor mk;
		mk.name  = stem + ".mcg";
		mk.dtype = "F16";
		mk.shape = {0u};
		exl3_list.push_back(std::move(mk));
	} else if (cb == Exl3Codebook::Mul1) {
		SfTensor mk;
		mk.name  = stem + ".mul1";
		mk.dtype = "F16";
		mk.shape = {0u};
		exl3_list.push_back(std::move(mk));
	}

	if (ref_list) {
		std::vector<float> deq = ref_dequant_exl3_matrix_f64(
			m.trellis_u16.data(), K, N_pad, R, halves, cb, m.suh_f64, m.svh_f64);
		add_float_sf_tensor(*ref_list, stem + ".weight", {R, K}, deq, PlaneDtype::F32);
	}
}

uint32_t argmax_f32(const std::vector<float> &v)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < static_cast<uint32_t>(v.size()); i++) {
		if (v[i] > v[best])
			best = i;
	}
	return best;
}

/* ========================================================================= */
/* Test 1: All 27 Valid Codebook x Width Combinations (0 ULP Bit-Exact)      */
/* ========================================================================= */

void test_exl3_codebooks_and_bitstream_all_27()
{
	CHECK(static_cast<uint32_t>(WeightFormat::Exl3) == 3u,
	      "WeightFormat::Exl3 must equal 3");
	CHECK(static_cast<uint8_t>(PlaneDtype::I16) == 9u,
	      "PlaneDtype::I16 must equal 9");
	CHECK(plane_dtype_bytes(PlaneDtype::I16) == 2u,
	      "plane_dtype_bytes(I16) must be 2");
	CHECK(!plane_dtype_is_float(PlaneDtype::I16),
	      "plane_dtype_is_float(I16) must be false");

	/* Half-bit validation rules */
	const uint32_t even_halves[] = {2u, 4u, 6u, 8u, 10u, 12u, 14u, 16u};
	const uint32_t odd_halves[]  = {3u, 5u, 7u};
	const uint32_t bad_halves[]  = {0u, 1u, 9u, 11u, 13u, 15u, 17u, 18u, 32u};
	const Exl3Codebook cbs[3]    = {Exl3Codebook::Inst3, Exl3Codebook::Mcg, Exl3Codebook::Mul1};

	for (Exl3Codebook cb : cbs) {
		for (uint32_t h : even_halves) {
			CHECK(exl3_halves_valid(h, cb), "even halves 2..16 must be valid for all codebooks");
			CHECK(exl3_tile_words_u16(h) == 8u * h, "exl3_tile_words_u16 == 8 * halves");
		}
		for (uint32_t h : odd_halves) {
			const bool want = (cb == Exl3Codebook::Mul1);
			CHECK(exl3_halves_valid(h, cb) == want,
			      "odd halves {3,5,7} valid ONLY for Mul1 (rejected for Inst3/Mcg)");
		}
		for (uint32_t h : bad_halves) {
			CHECK(!exl3_halves_valid(h, cb), "invalid halves must be rejected");
		}
	}

	/* Codebook flag decoding */
	Exl3Codebook out_cb = Exl3Codebook::Inst3;
	CHECK(exl3_codebook_from_flags(0u, out_cb) && out_cb == Exl3Codebook::Inst3, "flag 0 -> Inst3");
	CHECK(exl3_codebook_from_flags(1u, out_cb) && out_cb == Exl3Codebook::Mcg, "flag 1 -> Mcg");
	CHECK(exl3_codebook_from_flags(2u | kExl3FlagHalfBit, out_cb) && out_cb == Exl3Codebook::Mul1,
	      "flag 2|HalfBit -> Mul1");
	CHECK(!exl3_codebook_from_flags(3u, out_cb), "reserved codebook flag 3 rejected");

	/* Exhaustive 65536-state 0-ULP codebook verification for all 3 codebooks */
	for (Exl3Codebook cb : cbs) {
		for (uint32_t s = 0u; s < 65536u; s++) {
			const uint16_t su16 = static_cast<uint16_t>(s);
			const uint16_t got  = exl3_codebook_f16_bits(su16, cb);
			const uint16_t ref  = ref_codebook_f16_bits(su16, cb);
			CHECK(got == ref, "exl3_codebook_f16_bits must be 0-ULP bit-exact across all 65536 states");
			CHECK(exl3_codebook_f32(su16, cb) == f16_to_f32(ref),
			      "exl3_codebook_f32 must equal f16_to_f32(ref)");
		}
	}

	/* All 27 valid (codebook, halves) combinations: bitstream + codebook 0-ULP check */
	std::mt19937 rng(20261202u);
	std::uniform_int_distribution<uint32_t> u16dist(0u, 0xFFFFu);
	int combos_tested = 0;

	for (Exl3Codebook cb : cbs) {
		std::vector<uint32_t> widths(std::begin(even_halves), std::end(even_halves));
		if (cb == Exl3Codebook::Mul1)
			widths.insert(widths.end(), std::begin(odd_halves), std::end(odd_halves));

		for (uint32_t halves : widths) {
			combos_tested++;
			const uint32_t n_words = exl3_tile_words_u16(halves);
			for (int trial = 0; trial < 4; trial++) {
				std::vector<uint16_t> tile(n_words, 0u);
				if (trial == 0) {
					std::fill(tile.begin(), tile.end(), static_cast<uint16_t>(0x0000u));
				} else if (trial == 1) {
					std::fill(tile.begin(), tile.end(), static_cast<uint16_t>(0xFFFFu));
				} else {
					for (uint16_t &w : tile)
						w = static_cast<uint16_t>(u16dist(rng));
				}

				for (uint32_t p = 0u; p < 256u; p++) {
					const uint16_t s_got = exl3_decode_state(tile.data(), halves, p);
					const uint16_t s_ref = ref_decode_state_bit_by_bit(tile.data(), halves, p);
					CHECK(s_got == s_ref, "exl3_decode_state must match bit-by-bit reference");

					const uint16_t h_got = exl3_codebook_f16_bits(s_got, cb);
					const uint16_t h_ref = ref_codebook_f16_bits(s_ref, cb);
					CHECK(h_got == h_ref, "codebook uint16_t output must be 0-ULP identical");
				}
			}
		}
	}
	CHECK(combos_tested == 27, "must test all 27 valid codebook x width combinations");

	std::printf("[PASS] exl3_codebooks_and_bitstream_all_27 (27 combos + 3x65536 states 0-ULP)\n");
}

/* ========================================================================= */
/* Test 2: Exact 128x128 Hadamard Block Dequant & CPU QuantCpuOps Oracle     */
/* ========================================================================= */

void test_exl3_hadamard_block_and_cpu_ops()
{
	const QuantCpuOps *ops = find_quant_cpu_ops(WeightFormat::Exl3);
	CHECK(ops != nullptr && ops->format == WeightFormat::Exl3,
	      "find_quant_cpu_ops(WeightFormat::Exl3) must return built-in handler");
	CHECK(register_quant_cpu_ops(&exl3_cpu_ops()) == -EEXIST,
	      "duplicate registration of WeightFormat::Exl3 must return -EEXIST");

	/* Verify exl3_fwht_128 against explicit H_128 matrix in double precision */
	std::mt19937 rng(424242u);
	std::uniform_real_distribution<float> vdist(-2.0f, 2.0f);
	float v[128], orig[128];
	for (int i = 0; i < 128; i++) {
		v[i] = vdist(rng);
		orig[i] = v[i];
	}
	exl3_fwht_128(v);
	const auto &H = get_h128_matrix_f64();
	float max_fwht_err = 0.0f;
	for (int i = 0; i < 128; i++) {
		double ref = 0.0;
		for (int j = 0; j < 128; j++)
			ref += H[static_cast<size_t>(i) * 128u + static_cast<size_t>(j)] *
			       static_cast<double>(orig[j]);
		max_fwht_err = std::max(max_fwht_err, std::fabs(v[i] - static_cast<float>(ref)));
	}
	CHECK(max_fwht_err < 1e-5f, "exl3_fwht_128 must match explicit H_128 matrix");
	exl3_fwht_128(v);
	float max_inv_err = 0.0f;
	for (int i = 0; i < 128; i++)
		max_inv_err = std::max(max_inv_err, std::fabs(v[i] - orig[i]));
	CHECK(max_inv_err < 1e-5f, "exl3_fwht_128 must be self-inverse (H^2 = I)");

	struct BlockCase {
		uint64_t     K;
		uint64_t     N_pad;
		uint64_t     R;
		uint32_t     halves;
		Exl3Codebook cb;
		PlaneDtype   suh_dt;
		PlaneDtype   svh_dt;
	};
	const BlockCase cases[] = {
		{128u, 128u, 128u, 4u, Exl3Codebook::Inst3, PlaneDtype::F16,  PlaneDtype::F16},
		{256u, 256u, 256u, 8u, Exl3Codebook::Mcg,   PlaneDtype::BF16, PlaneDtype::F32},
		{256u, 256u, 200u, 5u, Exl3Codebook::Mul1,  PlaneDtype::F32,  PlaneDtype::F16},
		{128u, 256u, 200u, 3u, Exl3Codebook::Mul1,  PlaneDtype::F16,  PlaneDtype::BF16},
	};

	float worst_blk = 0.0f, worst_full = 0.0f, worst_row = 0.0f, worst_dot = 0.0f;

	for (const BlockCase &c : cases) {
		Exl3SyntheticMatrix m;
		m.init(c.K, c.N_pad, c.R, c.halves, c.cb, c.suh_dt, c.svh_dt, rng, 0.5f);

		CHECK(exl3_validate_bundle(m.tv.bundle, static_cast<uint32_t>(c.K),
					   static_cast<uint32_t>(c.R), false) == 0,
		      "exl3_validate_bundle must accept valid matrix");
		CHECK(validate_weight_matrix(&m.tv, c.K, c.R) == 0,
		      "validate_weight_matrix must accept valid EXL3 matrix");

		const std::vector<float> ref = ref_dequant_exl3_matrix_f64(
			m.trellis_u16.data(), c.K, c.N_pad, c.R, c.halves, c.cb,
			m.suh_f64, m.svh_f64);

		/* 1. exl3_dequant_block_128 */
		std::vector<float> blk(static_cast<size_t>(128u * c.K), 0.0f);
		for (uint64_t bn = 0u; bn < c.N_pad / 128u; bn++) {
			exl3_dequant_block_128(m.tv.bundle, bn, c.K, blk.data());
			for (uint64_t lr = 0u; lr < 128u; lr++) {
				const uint64_t gr = bn * 128u + lr;
				if (gr >= c.R)
					continue;
				for (uint64_t k = 0u; k < c.K; k++) {
					const float err = std::fabs(
						blk[static_cast<size_t>(lr * c.K + k)] -
						ref[static_cast<size_t>(gr * c.K + k)]);
					worst_blk = std::max(worst_blk, err);
				}
			}
		}
		CHECK(worst_blk < 2e-4f, "exl3_dequant_block_128 must match FP64 reference");

		/* 2. load_weight_f32 */
		std::vector<float> full;
		CHECK(load_weight_f32(&m.tv, full) == 0 &&
		      full.size() == static_cast<size_t>(c.R * c.K),
		      "load_weight_f32 must succeed and return R * K floats");
		for (size_t i = 0u; i < full.size(); i++)
			worst_full = std::max(worst_full, std::fabs(full[i] - ref[i]));
		CHECK(worst_full < 2e-4f, "load_weight_f32 must match FP64 reference");

		/* 3. dequant_weight_row and dot_weight_row */
		std::vector<float> x(static_cast<size_t>(c.K));
		for (float &xv : x)
			xv = vdist(rng);

		std::vector<float> row_out(static_cast<size_t>(c.K), 0.0f);
		for (uint64_t r = 0u; r < c.R; r++) {
			dequant_weight_row(m.tv.bundle, r, c.K, row_out.data());
			double dot_ref = 0.0;
			for (uint64_t k = 0u; k < c.K; k++) {
				const float rv = ref[static_cast<size_t>(r * c.K + k)];
				worst_row = std::max(worst_row, std::fabs(row_out[static_cast<size_t>(k)] - rv));
				dot_ref += static_cast<double>(rv) * static_cast<double>(x[static_cast<size_t>(k)]);
			}
			const float dot_got = dot_weight_row(m.tv.bundle, r, x.data(), c.K);
			worst_dot = std::max(worst_dot, std::fabs(dot_got - static_cast<float>(dot_ref)));
		}
		CHECK(worst_row < 2e-4f, "dequant_weight_row must match FP64 reference");
		CHECK(worst_dot < 5e-4f, "dot_weight_row must match FP64 reference");
	}

	std::printf("[PASS] exl3_hadamard_block_and_cpu_ops (blk=%.2e, full=%.2e, row=%.2e, dot=%.2e)\n",
		    worst_blk, worst_full, worst_row, worst_dot);
}

/* ========================================================================= */
/* Test 3: Store Detection, Zero-Copy, Legacy su/sv, and Padded lm_head      */
/* ========================================================================= */

void test_exl3_store_detection_and_materialization()
{
	std::mt19937 rng(303030u);

	/* 3a. Detection via config.json, zero-copy mmap, total_nbytes, materialize_tensor -ENOTSUP */
	{
		TempDir td("store_config_json");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"tie_word_embeddings":false,"quantization_config":{"quant_method":"exl3","version":1}})");

		std::vector<SfTensor> ts, ref_ts;
		add_float_sf_tensor(ts, "model.embed_tokens.weight", {128u, 128u},
				    std::vector<float>(128u * 128u, 0.05f), PlaneDtype::BF16);
		add_exl3_projection(ts, &ref_ts, "model.layers.0.self_attn.q_proj",
				    128u, 128u, 128u, 8u, Exl3Codebook::Mcg,
				    PlaneDtype::F16, PlaneDtype::F16, rng);
		add_exl3_projection(ts, &ref_ts, "model.layers.0.mlp.gate_proj",
				    128u, 128u, 128u, 5u, Exl3Codebook::Mul1,
				    PlaneDtype::BF16, PlaneDtype::F32, rng);
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		const TensorView *vq = store->find_tensor("blk.0.attn_q.weight");
		CHECK(vq != nullptr && vq->format == WeightFormat::Exl3 &&
		      vq->type == GgmlType::Unknown,
		      "q_proj must load as WeightFormat::Exl3 + GgmlType::Unknown");

		/* total_nbytes == trellis + suh + svh */
		const uint64_t exp_total = exl3_trellis_nbytes(128u, 128u, 8u) +
					   128u * 2u + 128u * 2u;
		CHECK(vq->total_nbytes() == exp_total,
		      "total_nbytes() must equal trellis + suh + svh");

		/* Zero-copy materialize_bundle leaves plane_scratch empty */
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(*vq, psc, wb, &err) == 0, err.c_str());
		CHECK(psc.empty(), "modern EXL3 materialize_bundle must be zero-copy (plane_scratch empty)");
		CHECK(wb.format == WeightFormat::Exl3 && wb.n_planes == 3u &&
		      wb.materialized && wb.planes[0].data != nullptr &&
		      wb.planes[1].data != nullptr && wb.planes[2].data != nullptr,
		      "zero-copy EXL3 bundle must have 3 valid mmap pointers");

		/* materialize_tensor() fails fast with -ENOTSUP before reserving scratch */
		std::vector<uint8_t> sc;
		const uint8_t *raw_ptr = nullptr;
		size_t raw_nb = 0u;
		CHECK(store->materialize_tensor(*vq, sc, &raw_ptr, &raw_nb, &err) == -ENOTSUP,
		      "materialize_tensor on WeightFormat::Exl3 must return -ENOTSUP");
		CHECK(sc.empty() && sc.capacity() == 0u,
		      "materialize_tensor must not reserve scratch before returning -ENOTSUP");

		/* Verify loaded weights match independent reference */
		std::vector<float> got_f32;
		CHECK(load_weight_f32(vq, got_f32) == 0, "load_weight_f32 on store EXL3 tensor");
		std::vector<float> exp_f32(ref_ts[0].bytes.size() / 4u);
		std::memcpy(exp_f32.data(), ref_ts[0].bytes.data(), ref_ts[0].bytes.size());
		float max_diff = 0.0f;
		for (size_t i = 0u; i < got_f32.size(); i++)
			max_diff = std::max(max_diff, std::fabs(got_f32[i] - exp_f32[i]));
		CHECK(max_diff < 2e-4f, "store EXL3 q_proj dequant must match reference");
	}

	/* 3b. Detection via fallback quantization_config.json when config.json has none */
	{
		TempDir td("store_fallback_qcfg_json");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32})");
		write_text(td.path / "quantization_config.json",
			R"({"quant_method":"exl3","bits":4})");

		std::vector<SfTensor> ts;
		add_exl3_projection(ts, nullptr, "model.layers.0.self_attn.q_proj",
				    128u, 128u, 128u, 8u, Exl3Codebook::Inst3,
				    PlaneDtype::F16, PlaneDtype::F16, rng);
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *vq = store->find_tensor("blk.0.attn_q.weight");
		CHECK(vq != nullptr && vq->format == WeightFormat::Exl3,
		      "fallback quantization_config.json must route to Exl3SafetensorsStore");
	}

	/* 3c. Legacy packed-sign su/sv unpacking (trellis stays zero-copy mmap) */
	{
		TempDir td("store_legacy_su_sv");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"quantization_config":{"quant_method":"exl3"}})");

		const uint64_t K = 128u, N_pad = 128u;
		const uint32_t halves = 6u;
		const uint64_t n_u16 = exl3_trellis_nbytes(K, N_pad, halves) / 2u;
		std::vector<uint16_t> trellis(static_cast<size_t>(n_u16));
		std::uniform_int_distribution<uint32_t> u16dist(0u, 0xFFFFu);
		for (uint16_t &w : trellis)
			w = static_cast<uint16_t>(u16dist(rng));

		std::vector<uint16_t> su_packed(static_cast<size_t>(K / 16u));
		std::vector<uint16_t> sv_packed(static_cast<size_t>(N_pad / 16u));
		std::vector<double> su_f64(static_cast<size_t>(K));
		std::vector<double> sv_f64(static_cast<size_t>(N_pad));
		for (size_t i = 0u; i < su_packed.size(); i++) {
			su_packed[i] = static_cast<uint16_t>(u16dist(rng));
			for (uint32_t b = 0u; b < 16u; b++)
				su_f64[i * 16u + b] = ((su_packed[i] >> b) & 1u) ? -1.0 : 1.0;
		}
		for (size_t i = 0u; i < sv_packed.size(); i++) {
			sv_packed[i] = static_cast<uint16_t>(u16dist(rng));
			for (uint32_t b = 0u; b < 16u; b++)
				sv_f64[i * 16u + b] = ((sv_packed[i] >> b) & 1u) ? -1.0 : 1.0;
		}

		std::vector<SfTensor> ts;
		SfTensor tt{"model.layers.0.self_attn.q_proj.trellis", "I16",
			    {K / 16u, N_pad / 16u, 8u * halves},
			    std::vector<uint8_t>(trellis.size() * 2u)};
		for (size_t i = 0u; i < trellis.size(); i++)
			write_u16_le(tt.bytes.data() + i * 2u, trellis[i]);
		ts.push_back(std::move(tt));

		SfTensor su{"model.layers.0.self_attn.q_proj.su", "I16", {K / 16u},
			    std::vector<uint8_t>(su_packed.size() * 2u)};
		for (size_t i = 0u; i < su_packed.size(); i++)
			write_u16_le(su.bytes.data() + i * 2u, su_packed[i]);
		ts.push_back(std::move(su));

		SfTensor sv{"model.layers.0.self_attn.q_proj.sv", "I16", {N_pad / 16u},
			    std::vector<uint8_t>(sv_packed.size() * 2u)};
		for (size_t i = 0u; i < sv_packed.size(); i++)
			write_u16_le(sv.bytes.data() + i * 2u, sv_packed[i]);
		ts.push_back(std::move(sv));

		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		const TensorView *vq = store->find_tensor("blk.0.attn_q.weight");
		CHECK(vq != nullptr && vq->format == WeightFormat::Exl3,
		      "legacy su/sv tensor must open as WeightFormat::Exl3");

		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(*vq, psc, wb, &err) == 0, err.c_str());
		CHECK(wb.planes[0].data == vq->bundle.planes[0].data && wb.planes[0].data != nullptr,
		      "legacy su/sv must keep trellis plane zero-copy mmap");
		CHECK(wb.planes[1].dtype == PlaneDtype::F16 && wb.planes[2].dtype == PlaneDtype::F16,
		      "legacy su/sv must unpack into F16 scale planes");
		CHECK(wb.planes[1].nbytes == K * 2u && wb.planes[2].nbytes == N_pad * 2u,
		      "unpacked legacy su/sv byte lengths");

		TensorView mat_tv = *vq;
		mat_tv.bundle = wb;
		std::vector<float> got_f32;
		CHECK(load_weight_f32(&mat_tv, got_f32) == 0, "load_weight_f32 legacy su/sv");
		const std::vector<float> exp_f32 = ref_dequant_exl3_matrix_f64(
			trellis.data(), K, N_pad, N_pad, halves, Exl3Codebook::Inst3,
			su_f64, sv_f64);
		float max_diff = 0.0f;
		for (size_t i = 0u; i < got_f32.size(); i++)
			max_diff = std::max(max_diff, std::fabs(got_f32[i] - exp_f32[i]));
		CHECK(max_diff < 2e-4f, "legacy su/sv unpacked dequant must match FP64 reference");
	}

	/* 3d. Padded lm_head (R=200, N_pad=256 -> Tiled2D(128,1) svh with span == 256*2) */
	{
		TempDir td("store_padded_lm_head");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","vocab_size":200,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"tie_word_embeddings":false,"quantization_config":{"quant_method":"exl3"}})");

		std::vector<SfTensor> ts, ref_ts;
		add_exl3_projection(ts, &ref_ts, "lm_head", 200u, 128u, 256u, 8u,
				    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng);
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		const TensorView *vh = store->find_tensor("output.weight");
		CHECK(vh != nullptr && vh->format == WeightFormat::Exl3,
		      "padded lm_head must map to output.weight");
		CHECK(vh->dims[0] == 128u && vh->dims[1] == 200u &&
		      vh->bundle.format_meta[1] == 256u,
		      "padded lm_head dims=[128, 200], format_meta[1]=256");
		CHECK(vh->bundle.planes[2].layout == PlaneLayout::Tiled2D &&
		      vh->bundle.planes[2].tile_r == 128u &&
		      vh->bundle.planes[2].tile_k == 1u &&
		      vh->bundle.planes[2].tile_row_phase == 0u,
		      "padded lm_head svh must use Tiled2D(128, 1, phase=0)");

		uint64_t svh_span = 0u;
		CHECK(weight_plane_byte_span(vh->bundle.planes[2], 200u, false, svh_span) == 0 &&
		      svh_span == 256u * 2u,
		      "padded lm_head svh weight_plane_byte_span(200) must equal 256 * 2");
		CHECK(validate_weight_matrix(vh, 128u, 200u) == 0,
		      "padded lm_head must pass validate_weight_matrix(128, 200)");
	}

	std::printf("[PASS] exl3_store_detection_and_materialization\n");
}

/* ========================================================================= */
/* Test 4: Negative Rejections & Row Slicing Semantics                       */
/* ========================================================================= */

void test_exl3_negative_rejections()
{
	const int fails_before = g_fails;
	std::mt19937 rng(404040u);
	const std::string base_cfg =
		R"({"model_type":"qwen3","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"quantization_config":{"quant_method":"exl3"}})";
	const std::string moe_cfg =
		R"({"model_type":"qwen3_5_moe","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"num_experts":2,"num_experts_per_tok":1,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"exl3"}})";

	auto check_open_rc = [](const std::string &tag,
				const std::string &cfg,
				const std::vector<SfTensor> &ts,
				int expected_rc) {
		TempDir td("neg_" + tag);
		write_text(td.path / "config.json", cfg);
		write_safetensors_file(td.path / "model.safetensors", ts);
		std::unique_ptr<ModelStore> store;
		std::string err;
		int rc = open_model_store(td.path.string(), store, &err);
		if (rc != expected_rc) {
			std::fprintf(stderr, "[FAIL] neg_%s: expected rc=%d, got rc=%d (%s)\n",
				     tag.c_str(), expected_rc, rc, err.c_str());
			g_fails++;
		}
	};

	/* 1. Conflicting .mcg + .mul1 -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		add_exl3_projection(ts, nullptr, "model.layers.0.self_attn.q_proj",
				    128u, 128u, 128u, 8u, Exl3Codebook::Mcg,
				    PlaneDtype::F16, PlaneDtype::F16, rng);
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.mul1", "F16", {0u}, {}});
		check_open_rc("conflict_mcg_mul1", base_cfg, ts, -EINVAL);
	}

	/* 2. Conflicting suh + su -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		add_exl3_projection(ts, nullptr, "model.layers.0.self_attn.q_proj",
				    128u, 128u, 128u, 8u, Exl3Codebook::Mcg,
				    PlaneDtype::F16, PlaneDtype::F16, rng);
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.su", "I16", {8u},
				      std::vector<uint8_t>(16u, 0u)});
		check_open_rc("conflict_suh_su", base_cfg, ts, -EINVAL);
	}

	/* 3. Non-128 K (K=64) -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.trellis", "I16",
				      {4u, 8u, 64u}, std::vector<uint8_t>(4u * 8u * 64u * 2u, 0u)});
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.suh", "F16",
				      {64u}, std::vector<uint8_t>(64u * 2u, 0u)});
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.svh", "F16",
				      {128u}, std::vector<uint8_t>(128u * 2u, 0u)});
		check_open_rc("non128_k", base_cfg, ts, -EINVAL);
	}

	/* 4. Non-128 N_pad (N_pad=64) -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.trellis", "I16",
				      {8u, 4u, 64u}, std::vector<uint8_t>(8u * 4u * 64u * 2u, 0u)});
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.suh", "F16",
				      {128u}, std::vector<uint8_t>(128u * 2u, 0u)});
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.svh", "F16",
				      {64u}, std::vector<uint8_t>(64u * 2u, 0u)});
		check_open_rc("non128_npad", base_cfg, ts, -EINVAL);
	}

	/* 5. Half-bit mcg (halves=5 + .mcg) -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.trellis", "I16",
				      {8u, 8u, 40u}, std::vector<uint8_t>(8u * 8u * 40u * 2u, 0u)});
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.suh", "F16",
				      {128u}, std::vector<uint8_t>(128u * 2u, 0u)});
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.svh", "F16",
				      {128u}, std::vector<uint8_t>(128u * 2u, 0u)});
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.mcg", "F16", {0u}, {}});
		check_open_rc("halfbit_mcg", base_cfg, ts, -EINVAL);
	}

	/* 6. Mixed-width MoE experts -> -ENOTSUP */
	{
		std::vector<SfTensor> ts;
		add_exl3_projection(ts, nullptr, "model.layers.0.mlp.experts.0.gate_proj",
				    128u, 128u, 128u, 8u, Exl3Codebook::Mcg,
				    PlaneDtype::F16, PlaneDtype::F16, rng);
		add_exl3_projection(ts, nullptr, "model.layers.0.mlp.experts.1.gate_proj",
				    128u, 128u, 128u, 6u, Exl3Codebook::Mcg,
				    PlaneDtype::F16, PlaneDtype::F16, rng);
		check_open_rc("mixed_width_moe", moe_cfg, ts, -ENOTSUP);
	}

	/* 7. Partial row slice via slice_weight_rows -> -ENOTSUP; identity slice succeeds */
	{
		Exl3SyntheticMatrix m;
		m.init(128u, 128u, 128u, 8u, Exl3Codebook::Mcg,
		       PlaneDtype::F16, PlaneDtype::F16, rng);
		TensorView sliced{};
		CHECK(slice_weight_rows(m.tv, 0u, 64u, sliced) == -ENOTSUP,
		      "partial row slice (0, 64) on EXL3 must return -ENOTSUP");
		CHECK(slice_weight_rows(m.tv, 64u, 64u, sliced) == -ENOTSUP,
		      "partial row slice (64, 64) on EXL3 must return -ENOTSUP");
		CHECK(slice_weight_rows(m.tv, 0u, 128u, sliced) == 0 &&
		      validate_weight_matrix(&sliced, 128u, 128u) == 0,
		      "identity row slice (0, R) on EXL3 must succeed");
	}

	if (g_fails == fails_before)
		std::printf("[PASS] exl3_negative_rejections\n");
}

/* ========================================================================= */
/* Test 5: End-to-End CpuRefBackend Forward-Pass Parity (Dense + Qwen3.5MoE) */
/* ========================================================================= */

void test_exl3_cpu_e2e_dense_parity()
{
	const uint32_t V = 128u, D = 128u, FF = 128u, NH = 4u, NKV = 4u, HD = 32u;
	TempDir td_exl3("e2e_dense_exl3");
	TempDir td_ref("e2e_dense_ref");
	std::mt19937 rng(505051u);

	const std::string cfg_exl3 =
		R"({"model_type":"qwen3","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false,"quantization_config":{"quant_method":"exl3","version":1}})";
	const std::string cfg_ref =
		R"({"model_type":"qwen3","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false})";

	write_text(td_exl3.path / "config.json", cfg_exl3);
	write_text(td_ref.path / "config.json", cfg_ref);

	std::vector<SfTensor> exl3_ts, ref_ts;
	auto add_shared = [&](const std::string &name,
			      const std::vector<uint64_t> &shape,
			      const std::vector<float> &vals) {
		add_float_sf_tensor(exl3_ts, name, shape, vals, PlaneDtype::BF16);
		add_float_sf_tensor(ref_ts, name, shape, vals, PlaneDtype::BF16);
	};

	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb_vals(V * D);
	for (float &v : emb_vals) v = edist(rng);
	add_shared("model.embed_tokens.weight", {V, D}, emb_vals);
	add_shared("model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared("model.layers.0.input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared("model.layers.0.post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared("model.layers.0.self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_shared("model.layers.0.self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));

	/* Mixed 4bpw mcg + 2.5bpw mul1 + 3bpw 3inst */
	add_exl3_projection(exl3_ts, &ref_ts, "model.layers.0.self_attn.q_proj",
			    NH * HD, D, NH * HD, 8u, Exl3Codebook::Mcg,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.15f);
	add_exl3_projection(exl3_ts, &ref_ts, "model.layers.0.self_attn.k_proj",
			    NKV * HD, D, NKV * HD, 8u, Exl3Codebook::Mcg,
			    PlaneDtype::BF16, PlaneDtype::F16, rng, 0.15f);
	add_exl3_projection(exl3_ts, &ref_ts, "model.layers.0.self_attn.v_proj",
			    NKV * HD, D, NKV * HD, 8u, Exl3Codebook::Mcg,
			    PlaneDtype::F16, PlaneDtype::F32, rng, 0.15f);
	add_exl3_projection(exl3_ts, &ref_ts, "model.layers.0.self_attn.o_proj",
			    D, NH * HD, D, 5u, Exl3Codebook::Mul1,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.15f);
	add_exl3_projection(exl3_ts, &ref_ts, "model.layers.0.mlp.gate_proj",
			    FF, D, FF, 5u, Exl3Codebook::Mul1,
			    PlaneDtype::F16, PlaneDtype::BF16, rng, 0.15f);
	add_exl3_projection(exl3_ts, &ref_ts, "model.layers.0.mlp.up_proj",
			    FF, D, FF, 5u, Exl3Codebook::Mul1,
			    PlaneDtype::F32, PlaneDtype::F16, rng, 0.15f);
	add_exl3_projection(exl3_ts, &ref_ts, "model.layers.0.mlp.down_proj",
			    D, FF, D, 8u, Exl3Codebook::Mcg,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.15f);
	add_exl3_projection(exl3_ts, &ref_ts, "lm_head",
			    V, D, V, 6u, Exl3Codebook::Inst3,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.25f);

	write_safetensors_file(td_exl3.path / "model.safetensors", exl3_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_exl3, s_ref;
	std::string err;
	CHECK(open_model_store(td_exl3.path.string(), s_exl3, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	ModelConfig cfg_e, cfg_r;
	CHECK(s_exl3->parse_model_config(cfg_e, &err) == 0, err.c_str());
	CHECK(s_ref->parse_model_config(cfg_r, &err) == 0, err.c_str());

	auto cpu_exl3 = create_cpu_backend();
	auto cpu_ref  = create_cpu_backend();
	CHECK(cpu_exl3->load_model(*s_exl3, cfg_e, 0u, 1u, true, true) == 0, "cpu_exl3 load dense");
	CHECK(cpu_ref->load_model(*s_ref, cfg_r, 0u, 1u, true, true) == 0, "cpu_ref load dense");
	CHECK(cpu_exl3->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state dense");

	/* Prefill 4 tokens */
	const int32_t prefill_toks[4] = {1, 17, 42, 99};
	std::vector<float> logits_exl3(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_exl3->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_exl3->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_exl3->final_norm_and_lm_head(4u, true, logits_exl3.data()) == 0,
	      "cpu_exl3 dense prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, logits_ref.data()) == 0,
	      "cpu_ref dense prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_exl3[i]) && std::isfinite(logits_ref[i]),
		      "dense EXL3 prefill logits must be finite");
		max_prefill_diff = std::max(max_prefill_diff, std::fabs(logits_exl3[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-3f, "dense EXL3 prefill max_abs must be < 1e-3");
	CHECK(argmax_f32(logits_exl3) == argmax_f32(logits_ref),
	      "dense EXL3 prefill argmax must match F32 reference");

	/* Decode 1 token at pos = 4 */
	const int32_t dec_tok = 11;
	CHECK(cpu_exl3->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_exl3->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_exl3->final_norm_and_lm_head(1u, true, logits_exl3.data()) == 0,
	      "cpu_exl3 dense decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref dense decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_exl3[i]) && std::isfinite(logits_ref[i]),
		      "dense EXL3 decode logits must be finite");
		max_decode_diff = std::max(max_decode_diff, std::fabs(logits_exl3[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-3f, "dense EXL3 decode max_abs must be < 1e-3");
	CHECK(argmax_f32(logits_exl3) == argmax_f32(logits_ref),
	      "dense EXL3 decode argmax must match F32 reference");

	std::printf("[PASS] exl3_cpu_e2e_dense_parity (prefill=%.3e, decode=%.3e)\n",
		    max_prefill_diff, max_decode_diff);
}

void test_exl3_cpu_e2e_qwen35_moe_parity()
{
	const uint32_t V = 128u, D = 128u, NH = 4u, NKV = 4u, HD = 32u;
	const uint32_t NE = 4u, DFF_E = 128u, DFF_S = 128u;
	TempDir td_exl3("e2e_q35moe_exl3");
	TempDir td_ref("e2e_q35moe_ref");
	std::mt19937 rng(505052u);

	const std::string tc_json =
		R"({"model_type":"qwen3_5_moe_text","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"full_attention_interval":1,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"layer_types":["full_attention"]})";
	const std::string cfg_exl3 =
		std::string(R"({"model_type":"qwen3_5_moe","text_config":)") + tc_json +
		R"(,"quantization_config":{"quant_method":"exl3","version":1}})";
	const std::string cfg_ref =
		std::string(R"({"model_type":"qwen3_5_moe","text_config":)") + tc_json + "}";

	write_text(td_exl3.path / "config.json", cfg_exl3);
	write_text(td_ref.path / "config.json", cfg_ref);

	std::vector<SfTensor> exl3_ts, ref_ts;
	auto add_shared = [&](const std::string &name,
			      const std::vector<uint64_t> &shape,
			      const std::vector<float> &vals) {
		add_float_sf_tensor(exl3_ts, name, shape, vals, PlaneDtype::BF16);
		add_float_sf_tensor(ref_ts, name, shape, vals, PlaneDtype::BF16);
	};

	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb_vals(V * D);
	for (float &v : emb_vals) v = edist(rng);
	add_shared("language_model.model.embed_tokens.weight", {V, D}, emb_vals);
	/* Zero-centered HF Qwen3.5 norms */
	add_shared("language_model.model.norm.weight", {D}, std::vector<float>(D, 0.05f));

	const std::string p0 = "language_model.model.layers.0.";
	add_shared(p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f));
	add_shared(p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.05f));
	add_shared(p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_shared(p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));

	/* FullAttention (gated Q: 2 * NH * HD = 256) */
	add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.q_proj",
			    2u * NH * HD, D, 2u * NH * HD, 8u, Exl3Codebook::Mcg,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
	add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.k_proj",
			    NKV * HD, D, NKV * HD, 8u, Exl3Codebook::Mcg,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
	add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.v_proj",
			    NKV * HD, D, NKV * HD, 8u, Exl3Codebook::Mcg,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
	add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.o_proj",
			    D, NH * HD, D, 5u, Exl3Codebook::Mul1,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);

	/* Router gate + 4 per-expert EXL3 routed experts */
	std::vector<float> gate_w(NE * D);
	for (float &v : gate_w) v = edist(rng);
	add_shared(p0 + "mlp.gate.weight", {NE, D}, gate_w);

	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
		add_exl3_projection(exl3_ts, &ref_ts, ep + "gate_proj",
				    DFF_E, D, DFF_E, 6u, Exl3Codebook::Mcg,
				    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(exl3_ts, &ref_ts, ep + "up_proj",
				    DFF_E, D, DFF_E, 6u, Exl3Codebook::Mcg,
				    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(exl3_ts, &ref_ts, ep + "down_proj",
				    D, DFF_E, D, 5u, Exl3Codebook::Mul1,
				    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
	}

	/* Shared expert */
	add_shared(p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.02f));
	add_exl3_projection(exl3_ts, &ref_ts, p0 + "mlp.shared_expert.gate_proj",
			    DFF_S, D, DFF_S, 8u, Exl3Codebook::Inst3,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
	add_exl3_projection(exl3_ts, &ref_ts, p0 + "mlp.shared_expert.up_proj",
			    DFF_S, D, DFF_S, 8u, Exl3Codebook::Inst3,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);
	add_exl3_projection(exl3_ts, &ref_ts, p0 + "mlp.shared_expert.down_proj",
			    D, DFF_S, D, 8u, Exl3Codebook::Inst3,
			    PlaneDtype::F16, PlaneDtype::F16, rng, 0.12f);

	write_safetensors_file(td_exl3.path / "model.safetensors", exl3_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_exl3, s_ref;
	std::string err;
	CHECK(open_model_store(td_exl3.path.string(), s_exl3, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	ModelConfig cfg_e, cfg_r;
	CHECK(s_exl3->parse_model_config(cfg_e, &err) == 0, err.c_str());
	CHECK(s_ref->parse_model_config(cfg_r, &err) == 0, err.c_str());
	CHECK(cfg_e.arch == ArchKind::Qwen35Moe && cfg_e.tied_embeddings,
	      "Qwen35Moe config must parse with tied_embeddings");
	CHECK(cfg_e.ssm_v_head_interleaved && cfg_r.ssm_v_head_interleaved,
	      "HF safetensors Qwen35Moe must use interleaved DeltaNet value-to-key head mapping");

	auto cpu_exl3 = create_cpu_backend();
	auto cpu_ref  = create_cpu_backend();
	CHECK(cpu_exl3->load_model(*s_exl3, cfg_e, 0u, 1u, true, true) == 0, "cpu_exl3 load qwen35moe");
	CHECK(cpu_ref->load_model(*s_ref, cfg_r, 0u, 1u, true, true) == 0, "cpu_ref load qwen35moe");
	CHECK(cpu_exl3->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state qwen35moe");

	const int32_t prefill_toks[4] = {3, 19, 51, 88};
	std::vector<float> logits_exl3(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_exl3->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_exl3->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_exl3->final_norm_and_lm_head(4u, true, logits_exl3.data()) == 0,
	      "cpu_exl3 qwen35moe prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, logits_ref.data()) == 0,
	      "cpu_ref qwen35moe prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_exl3[i]) && std::isfinite(logits_ref[i]),
		      "qwen35moe EXL3 prefill logits must be finite");
		max_prefill_diff = std::max(max_prefill_diff, std::fabs(logits_exl3[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-3f, "qwen35moe EXL3 prefill max_abs must be < 1e-3");
	CHECK(argmax_f32(logits_exl3) == argmax_f32(logits_ref),
	      "qwen35moe EXL3 prefill argmax must match F32 reference");

	const int32_t dec_tok = 23;
	CHECK(cpu_exl3->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_exl3->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_exl3->final_norm_and_lm_head(1u, true, logits_exl3.data()) == 0,
	      "cpu_exl3 qwen35moe decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref qwen35moe decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_exl3[i]) && std::isfinite(logits_ref[i]),
		      "qwen35moe EXL3 decode logits must be finite");
		max_decode_diff = std::max(max_decode_diff, std::fabs(logits_exl3[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-3f, "qwen35moe EXL3 decode max_abs must be < 1e-3");
	CHECK(argmax_f32(logits_exl3) == argmax_f32(logits_ref),
	      "qwen35moe EXL3 decode argmax must match F32 reference");

	std::printf("[PASS] exl3_cpu_e2e_qwen35_moe_parity (prefill=%.3e, decode=%.3e)\n",
		    max_prefill_diff, max_decode_diff);
}

void test_exl3_golden_tile_and_extra_paths()
{
	/* M3: Independent golden 16x16 4bpw mcg tile verified against ExLlamaV3 reference */
	static constexpr uint16_t kGoldenTile[64] = {
		0x7b50u,0x8714u,0x9fd0u,0x1d2eu,0xbb0fu,0xdd8bu,0xd14bu,0x8e1du,
		0x9ec6u,0xeb5cu,0xac31u,0x7a7du,0x1ae6u,0x0c50u,0x97d1u,0x2f91u,
		0xba37u,0x3b91u,0xb912u,0x0b22u,0xc091u,0xd921u,0xa8acu,0x4383u,
		0xbf7au,0x13a7u,0x9c91u,0x2b6bu,0xfd70u,0xf1fbu,0x972au,0xbac3u,
		0x8c27u,0x404bu,0x8d95u,0x3b14u,0x176au,0x4133u,0x78dau,0xd189u,
		0x017du,0xc31bu,0x0b36u,0xe9d9u,0x8e6au,0xb99fu,0xb8b6u,0x1e44u,
		0xcf49u,0xe527u,0x9901u,0xb4a0u,0x7835u,0xa0d2u,0x6b0au,0xa16bu,
		0xa508u,0x8d68u,0x0043u,0x4888u,0xc85du,0x2cf1u,0x0e21u,0x7496u,
	};
	uint16_t decoded[16][16]{};
	for (uint32_t p = 0u; p < 256u; p++) {
		const uint32_t l  = p >> 3;
		const uint32_t j  = p & 7u;
		const uint32_t tk = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);
		const uint32_t tn = (l >> 2) + 8u * (j >> 2);
		decoded[tk][tn] = exl3_codebook_f16_bits(exl3_decode_state(kGoldenTile, 8u, p),
							 Exl3Codebook::Mcg);
	}
	CHECK(decoded[0][0] == 0x396fu && decoded[0][1] == 0x3caeu &&
	      decoded[0][2] == 0x3dbfu && decoded[0][3] == 0x3c32u,
	      "golden 4bpw mcg tile row 0 bits must match ExLlamaV3");
	CHECK(decoded[7][8] == 0xbd07u && decoded[7][9] == 0xb144u &&
	      decoded[7][10] == 0xb26eu && decoded[7][11] == 0x3807u,
	      "golden 4bpw mcg tile row 7 bits must match ExLlamaV3");
	CHECK(decoded[15][12] == 0x3decu && decoded[15][13] == 0xb5d3u &&
	      decoded[15][14] == 0xbc28u && decoded[15][15] == 0x3712u,
	      "golden 4bpw mcg tile row 15 bits must match ExLlamaV3");

	/* M2 + M4: 4D pre-stacked trellis with shared [K] suh (expert_stride == 0),
	 * odd-offset mmap tensor ahead of the EXL3 group, direct slice_weight_expert_2d,
	 * 3D load_weight_f32, and legacy su/sv inside per-expert stacked MoE. */
	std::mt19937 rng(20261202u);
	{
		TempDir td("exl3_4d_shared_odd");
		write_text(td.path / "config.json",
			   R"({"model_type":"qwen3_5_moe","vocab_size":128,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"num_experts":2,"num_experts_per_tok":1,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"exl3"}})");
		std::vector<SfTensor> ts;
		/* 1-byte U8 tensor forces every subsequent tensor to start at an odd byte offset */
		ts.push_back(SfTensor{"unused_pad_byte", "U8", {1u}, {0xA5u}});

		const uint32_t E = 2u, K = 128u, R = 128u, halves = 6u;
		const size_t e_words = static_cast<size_t>(K / 16u) * (R / 16u) * exl3_tile_words_u16(halves);
		std::vector<uint16_t> trel_4d(E * e_words);
		for (auto &w : trel_4d)
			w = static_cast<uint16_t>(rng());
		std::vector<float> suh_shared(K), svh_2d(E * R);
		for (uint32_t i = 0u; i < K; i++)
			suh_shared[i] = (i & 1u) ? -0.75f : 1.25f;
		for (uint32_t i = 0u; i < E * R; i++)
			svh_2d[i] = ((i % 3u) == 0u) ? -0.5f : 0.875f;

		std::vector<uint8_t> trel_bytes(trel_4d.size() * 2u);
		std::memcpy(trel_bytes.data(), trel_4d.data(), trel_bytes.size());
		ts.push_back(SfTensor{"model.layers.0.mlp.switch_mlp.gate_proj.trellis", "I16",
				      {E, K / 16u, R / 16u, exl3_tile_words_u16(halves)}, std::move(trel_bytes)});
		add_float_sf_tensor(ts, "model.layers.0.mlp.switch_mlp.gate_proj.suh",
				    {K}, suh_shared, PlaneDtype::F16);
		add_float_sf_tensor(ts, "model.layers.0.mlp.switch_mlp.gate_proj.svh",
				    {E, R}, svh_2d, PlaneDtype::F16);
		ts.push_back(SfTensor{"model.layers.0.mlp.switch_mlp.gate_proj.mcg", "I32", {}, {0u, 0u, 0u, 0u}});

		/* Also add per-expert 2D stacked group using legacy packed-sign su/sv */
		for (uint32_t e = 0u; e < E; e++) {
			std::vector<uint16_t> et(e_words);
			for (auto &w : et)
				w = static_cast<uint16_t>(rng());
			std::vector<uint8_t> etb(et.size() * 2u);
			std::memcpy(etb.data(), et.data(), etb.size());
			std::vector<uint16_t> su_bits(K / 16u, static_cast<uint16_t>(0xA55Au ^ (e * 0x1111u)));
			std::vector<uint16_t> sv_bits(R / 16u, static_cast<uint16_t>(0x3C3Cu ^ (e * 0x2222u)));
			std::vector<uint8_t> sub(su_bits.size() * 2u), svb(sv_bits.size() * 2u);
			std::memcpy(sub.data(), su_bits.data(), sub.size());
			std::memcpy(svb.data(), sv_bits.data(), svb.size());
			const std::string pfx = "model.layers.0.mlp.experts." + std::to_string(e) + ".up_proj";
			ts.push_back(SfTensor{pfx + ".trellis", "I16",
					      {K / 16u, R / 16u, exl3_tile_words_u16(halves)}, std::move(etb)});
			ts.push_back(SfTensor{pfx + ".su", "I16", {K / 16u}, std::move(sub)});
			ts.push_back(SfTensor{pfx + ".sv", "I16", {R / 16u}, std::move(svb)});
			ts.push_back(SfTensor{pfx + ".mcg", "I32", {}, {0u, 0u, 0u, 0u}});

			/* Also add per-expert 2D stacked group with modern F32 suh/svh (verifies non-F16 sign vectors in materialize_expert_slice) */
			std::vector<uint16_t> dt(e_words);
			for (auto &w : dt)
				w = static_cast<uint16_t>(rng());
			std::vector<uint8_t> dtb(dt.size() * 2u);
			std::memcpy(dtb.data(), dt.data(), dtb.size());
			std::vector<float> suh_f32(K), svh_f32(R);
			for (uint32_t i = 0u; i < K; i++)
				suh_f32[i] = ((i + e) & 1u) ? -1.0f : 1.0f;
			for (uint32_t i = 0u; i < R; i++)
				svh_f32[i] = ((i + e) % 3u == 0u) ? -0.5f : 0.75f;
			const std::string dpfx =
				"model.layers.0.mlp.experts." + std::to_string(e) + ".down_proj";
			ts.push_back(SfTensor{dpfx + ".trellis",
			                      "I16",
			                      {K / 16u, R / 16u, exl3_tile_words_u16(halves)},
			                      std::move(dtb)});
			add_float_sf_tensor(ts, dpfx + ".suh", {K}, suh_f32, PlaneDtype::F32);
			add_float_sf_tensor(ts, dpfx + ".svh", {R}, svh_f32, PlaneDtype::F32);
			ts.push_back(SfTensor{dpfx + ".mcg", "I32", {}, {0u, 0u, 0u, 0u}});
		}

		write_safetensors_file(td.path / "model.safetensors", ts);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0 && store != nullptr,
		      "open 4D shared-suh + odd-offset + legacy stacked EXL3 store");

		const TensorView *g4d = store->find_tensor("blk.0.ffn_gate_exps.weight");
		CHECK(g4d != nullptr && g4d->format == WeightFormat::Exl3 && g4d->ndims == 3u,
		      "4D pre-stacked switch_mlp gate_exps must resolve");
		CHECK(g4d->bundle.planes[1].expert_stride == 0u,
		      "shared [K] suh must have expert_stride == 0");
		CHECK((reinterpret_cast<uintptr_t>(g4d->bundle.planes[0].data) & 1u) == 1u,
		      "odd-offset mmap trellis pointer must be exercised");
		CHECK(validate_weight_expert(g4d, K, R, E) == 0,
		      "validate_weight_expert must accept odd-offset 4D shared-suh bundle");

		std::vector<std::vector<uint8_t>> pscratch;
		WeightBundle wb4d{};
		CHECK(store->materialize_bundle(*g4d, pscratch, wb4d, &err) == 0,
		      "materialize_bundle 4D shared-suh");
		CHECK(pscratch.empty(), "modern 4D pre-stacked bundle must be zero-copy");

		/* Direct slice_weight_expert_2d + 3D load_weight_f32 parity */
		TensorView mat4d = *g4d;
		mat4d.bundle = wb4d;
		std::vector<float> full_f32;
		CHECK(load_weight_f32(&mat4d, full_f32) == 0 && full_f32.size() == size_t(E) * R * K,
		      "load_weight_f32 must decode 3D EXL3 expert tensor");
		for (uint32_t e = 0u; e < E; e++) {
			TensorView ex{};
			CHECK(slice_weight_expert_2d(mat4d, e, 0u, R, ex) == 0,
			      "slice_weight_expert_2d on shared-suh 4D bundle");
			CHECK(ex.bundle.planes[1].data == wb4d.planes[1].data,
			      "shared suh slice must reuse same plane pointer");
			std::vector<float> row(K);
			dequant_weight_row(ex.bundle, 17u, K, row.data());
			const float *ref_row = full_f32.data() + (size_t(e) * R + 17u) * K;
			float md = 0.0f;
			for (uint32_t k = 0u; k < K; k++)
				md = std::max(md, std::fabs(row[k] - ref_row[k]));
			CHECK(md < 1e-6f, "slice_weight_expert_2d row must match 3D load_weight_f32");
		}

		/* Verify materialize_expert_slice byte-for-byte parity on 4D shared-suh, legacy per-expert, and F32 suh/svh per-expert */
		const TensorView *u_leg_sl = store->find_tensor("blk.0.ffn_up_exps.weight");
		const TensorView *d_f32_sl = store->find_tensor("blk.0.ffn_down_exps.weight");
		CHECK(u_leg_sl != nullptr && d_f32_sl != nullptr,
		      "expected legacy up_exps and F32 down_exps");
		for (const TensorView *tv_chk : {g4d, u_leg_sl, d_f32_sl}) {
			std::vector<std::vector<uint8_t>> full_sc;
			WeightBundle full_wb{};
			CHECK(store->materialize_bundle(*tv_chk, full_sc, full_wb, &err) == 0,
			      "EXL3 full materialize_bundle for slice parity");
			for (uint32_t e = 0u; e < E; e++) {
				std::vector<std::vector<uint8_t>> sl_sc;
				WeightBundle sl_wb{};
				CHECK(store->materialize_expert_slice(*tv_chk, e, sl_sc, sl_wb,
				                                      &err) == 0,
				      "EXL3 materialize_expert_slice must succeed (incl. F32 "
				      "suh/svh)");
				CHECK(sl_wb.n_planes == full_wb.n_planes,
				      "EXL3 slice n_planes match");
				if (tv_chk == d_f32_sl)
					CHECK(sl_sc.empty(), "EXL3 modern F32 suh/svh expert slice "
					                     "must be zero-copy");
				for (uint32_t p = 0u; p < full_wb.n_planes; p++) {
					uint64_t exp_stride = 0u;
					size_t off = 0u, len = 0u;
					CHECK(weight_plane_expert_slice_span(
						      full_wb.planes[p], tv_chk->dims[1], e, 1u,
						      exp_stride, off, len) == 0,
					      "EXL3 expert slice span");
					CHECK(sl_wb.planes[p].nbytes == len &&
					              std::memcmp(sl_wb.planes[p].data,
					                          full_wb.planes[p].data + off,
					                          len) == 0,
					      "EXL3 materialize_expert_slice plane bytes match "
					      "materialize_bundle");
				}
			}
		}
		TensorView bad_partial{};
		CHECK(slice_weight_expert_2d(mat4d, 0u, 0u, 64u, bad_partial) == -ENOTSUP,
		      "partial row slice on EXL3 expert must return -ENOTSUP");

		/* Legacy su/sv per-expert stacked group */
		const TensorView *u_leg = store->find_tensor("blk.0.ffn_up_exps.weight");
		CHECK(u_leg != nullptr && u_leg->format == WeightFormat::Exl3 &&
		      !u_leg->bundle.materialized,
		      "legacy stacked per-expert up_exps must resolve");
		std::vector<std::vector<uint8_t>> leg_scratch;
		WeightBundle wb_leg{};
		CHECK(store->materialize_bundle(*u_leg, leg_scratch, wb_leg, &err) == 0 &&
		      wb_leg.materialized,
		      "materialize_bundle legacy per-expert stacked group");
		TensorView mat_leg = *u_leg;
		mat_leg.bundle = wb_leg;
		std::vector<float> leg_f32;
		CHECK(load_weight_f32(&mat_leg, leg_f32) == 0 && leg_f32.size() == size_t(E) * R * K,
		      "load_weight_f32 on legacy stacked EXL3 experts");
	}

	std::printf("[PASS] exl3_golden_tile_and_extra_paths (ExLlamaV3 4bpw mcg + 4D shared-suh + odd-offset + legacy stacked)\n");
}

void test_exl3_qwen4_ple_metadata()
{
	TempDir tmp("exl3_qwen4_ple");
	write_text(tmp.path / "config.json", R"({
		"architectures": ["Qwen4MoeForConditionalGeneration"],
		"model_type": "qwen4_moe",
		"quantization_config": { "quant_method": "exl3", "codebook": "mcg", "bits": 3 },
		"text_config": {
			"model_type": "qwen4_moe_text",
			"hidden_size": 128,
			"num_hidden_layers": 2,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 32,
			"vocab_size": 128,
			"num_experts": 2,
			"num_experts_per_tok": 1,
			"moe_intermediate_size": 128,
			"ple_layer_ids": [2],
			"ple_embed_dim": 128,
			"heads_per_ngram": 2,
			"ngram_size": 3
		}
	})");

	std::vector<SfTensor> tensors;
	auto push_i64 = [&](const std::string &name, const std::vector<int64_t> &vals) {
		SfTensor t;
		t.name = name;
		t.dtype = "I64";
		t.shape = {vals.size()};
		t.bytes.resize(vals.size() * 8u);
		for (size_t i = 0u; i < vals.size(); ++i)
			std::memcpy(t.bytes.data() + i * 8u, &vals[i], 8u);
		tensors.push_back(std::move(t));
	};

	/* Minimal EXL3 mcg tensor (128x128, 3bpw -> halves=6 -> W16=48) */
	{
		const uint32_t K = 128u, N = 128u, halves = 6u;
		SfTensor tr;
		tr.name = "model.language_model.layers.1.ple.value_proj.trellis";
		tr.dtype = "I16";
		tr.shape = {K / 16u, N / 16u, 8u * halves};
		tr.bytes.assign(exl3_trellis_nbytes(K, N, halves), 0u);
		tensors.push_back(std::move(tr));

		add_float_sf_tensor(tensors, "model.language_model.layers.1.ple.value_proj.suh",
		                    {K}, std::vector<float>(K, 1.0f), PlaneDtype::F16);
		add_float_sf_tensor(tensors, "model.language_model.layers.1.ple.value_proj.svh",
		                    {N}, std::vector<float>(N, 1.0f), PlaneDtype::F16);

		SfTensor mcg;
		mcg.name = "model.language_model.layers.1.ple.value_proj.mcg";
		mcg.dtype = "I32";
		mcg.shape = {};
		mcg.bytes.assign(4u, 0u);
		tensors.push_back(std::move(mcg));
	}

	/* Qwen4 PLE I64 metadata constants + BF16 n-gram shard */
	push_i64("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", {13, 37, 71});
	push_i64("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
	         {0, 64, 128, 192});
	push_i64("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
	         {64, 64, 64, 64});
	add_float_sf_tensor(
		tensors,
		"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
		{16u, 32u}, std::vector<float>(16u * 32u, 0.25f), PlaneDtype::BF16);

	write_safetensors_file(tmp.path / "model.safetensors", tensors);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(tmp.path.string(), store, &err) == 0 && store != nullptr,
	      "open_model_store must succeed on Qwen4 EXL3 checkpoint with I64 PLE metadata");
	if (store) {
		ModelConfig cfg{};
		CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config Qwen4 EXL3");
		CHECK(cfg.arch == ArchKind::Qwen4Exp, "Qwen4 EXL3 arch must be Qwen4Exp");
		CHECK(cfg.ple_layer_multipliers == (std::vector<uint64_t>{13u, 37u, 71u}),
		      "Qwen4 EXL3 ple_layer_multipliers must populate from I64 tensor");
		CHECK(cfg.ple_head_offsets == (std::vector<uint32_t>{0u, 64u, 128u, 192u}),
		      "Qwen4 EXL3 ple_head_offsets must populate from I64 tensor");
		CHECK(cfg.ple_head_vocab_sizes == (std::vector<uint32_t>{64u, 64u, 64u, 64u}),
		      "Qwen4 EXL3 ple_head_vocab_sizes must populate from I64 tensor");
		CHECK(store->find_tensor("blk.1.ple_value.weight") != nullptr,
		      "EXL3 ple_value.weight must resolve");
		CHECK(store->find_tensor("per_layer_token_embd.shard.0.weight") != nullptr,
		      "BF16 PLE shard_0 must resolve");
		CHECK(store->find_tensor("blk.1.ple_layer_multipliers") == nullptr,
		      "PLE I64 metadata tensor must not emit a weight recipe");
	}

	/* Out-of-order ple_layer_ids ([2, 1] -> layers 1, 0) must re-flatten in reconciled
	 * ascending cfg.ple_layers order ({0, 1}) after hf_reconcile_model_config. */
	{
		TempDir tmp2("exl3_qwen4_ple_reorder");
		write_text(tmp2.path / "config.json", R"({
			"architectures": ["Qwen4MoeForConditionalGeneration"],
			"model_type": "qwen4_moe",
			"quantization_config": { "quant_method": "exl3", "codebook": "mcg", "bits": 3 },
			"text_config": {
				"model_type": "qwen4_moe_text",
				"hidden_size": 128,
				"num_hidden_layers": 2,
				"num_attention_heads": 4,
				"num_key_value_heads": 2,
				"head_dim": 32,
				"vocab_size": 128,
				"num_experts": 2,
				"num_experts_per_tok": 1,
				"moe_intermediate_size": 128,
				"ple_layer_ids": [2, 1],
				"ple_embed_dim": 128,
				"heads_per_ngram": 2,
				"ngram_size": 3
			}
		})");

		std::vector<SfTensor> t2;
		auto push_i64_2 = [&](const std::string &name, const std::vector<int64_t> &vals) {
			SfTensor t;
			t.name = name;
			t.dtype = "I64";
			t.shape = {vals.size()};
			t.bytes.resize(vals.size() * 8u);
			for (size_t i = 0u; i < vals.size(); ++i)
				std::memcpy(t.bytes.data() + i * 8u, &vals[i], 8u);
			t2.push_back(std::move(t));
		};
		auto push_exl3_key = [&](uint32_t layer) {
			const uint32_t K = 128u, N = 128u, halves = 6u;
			const std::string stem = "model.language_model.layers." +
			                         std::to_string(layer) + ".ple.key_proj";
			SfTensor tr;
			tr.name = stem + ".trellis";
			tr.dtype = "I16";
			tr.shape = {K / 16u, N / 16u, 8u * halves};
			tr.bytes.assign(exl3_trellis_nbytes(K, N, halves), 0u);
			t2.push_back(std::move(tr));
			add_float_sf_tensor(t2, stem + ".suh", {K}, std::vector<float>(K, 1.0f),
			                    PlaneDtype::F16);
			add_float_sf_tensor(t2, stem + ".svh", {N}, std::vector<float>(N, 1.0f),
			                    PlaneDtype::F16);
			SfTensor mcg;
			mcg.name = stem + ".mcg";
			mcg.dtype = "I32";
			mcg.shape = {};
			mcg.bytes.assign(4u, 0u);
			t2.push_back(std::move(mcg));
		};

		push_exl3_key(0u);
		push_exl3_key(1u);
		push_i64_2("model.language_model.layers.0.ple.ple_embedding.layer_multipliers",
		           {10, 20, 30});
		push_i64_2("model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
		           {40, 50, 60});
		push_i64_2("model.language_model.layers.0.ple.ple_embedding.ngram_heads_offsets",
		           {0, 10});
		push_i64_2("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
		           {100, 110});
		push_i64_2(
			"model.language_model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes",
			{10, 20});
		push_i64_2(
			"model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
			{30, 40});
		write_safetensors_file(tmp2.path / "model.safetensors", t2);

		std::unique_ptr<ModelStore> store2;
		std::string err2;
		CHECK(open_model_store(tmp2.path.string(), store2, &err2) == 0 && store2 != nullptr,
		      "open_model_store must succeed with out-of-order ple_layer_ids");
		if (store2) {
			ModelConfig cfg2{};
			CHECK(store2->parse_model_config(cfg2, &err2) == 0,
			      "parse_model_config reordered Qwen4 EXL3");
			CHECK(cfg2.ple_layers == (std::vector<uint32_t>{0u, 1u}),
			      "reconciled ple_layers must be ascending {0, 1}");
			CHECK(cfg2.ple_layer_multipliers ==
			              (std::vector<uint64_t>{10u, 20u, 30u, 40u, 50u, 60u}),
			      "ple_layer_multipliers must match reconciled ascending ple_layers");
			CHECK(cfg2.ple_head_offsets == (std::vector<uint32_t>{0u, 10u, 100u, 110u}),
			      "ple_head_offsets must match reconciled ascending ple_layers");
			CHECK(cfg2.ple_head_vocab_sizes ==
			              (std::vector<uint32_t>{10u, 20u, 30u, 40u}),
			      "ple_head_vocab_sizes must match reconciled ascending ple_layers");
		}
	}
	std::printf("[PASS] exl3_qwen4_ple_metadata\n");
}

void test_exl3_cpu_e2e_fused_pairs_parity()
{
	/* 2-layer hybrid MoE checkpoint exercising all 4 non-row-sliceable fused-pair EXL3
	 * projections on CPU against an F32 reference:
	 *   Layer 0 (full_attention + QSA): fused self_attn.indexer.index_qk_proj + fused shared_mlp.input_linear
	 *   Layer 1 (linear_attention):     fused linear_attn.in_proj_qkvz + fused linear_attn.in_proj_ba */
	const uint32_t V = 128u, D = 128u, NH = 4u, NKV = 4u, HD = 32u;
	const uint32_t NE = 4u, DFF_E = 128u, DFF_S = 128u;
	const uint32_t IDX_NH = 2u, IDX_HD = 128u;
	const uint32_t SSM_KH = 2u, SSM_KD = 64u, SSM_VH = 64u, SSM_VD = 4u;
	const uint32_t SSM_INNER = SSM_VH * SSM_VD;                /* 256 */
	const uint32_t SSM_QKV = 2u * SSM_KH * SSM_KD + SSM_INNER; /* 512 */
	TempDir td_exl3("e2e_fused_pairs_exl3");
	TempDir td_ref("e2e_fused_pairs_ref");
	std::mt19937 rng(505059u);

	const std::string tc_json =
		R"({"model_type":"qwen3_5_moe_text","vocab_size":128,"num_hidden_layers":2,"hidden_size":128,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"full_attention_interval":2,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":8,"indexer_compress_ratio":2,"linear_num_key_heads":2,"linear_key_head_dim":64,"linear_num_value_heads":64,"linear_value_head_dim":4,"linear_conv_kernel_dim":4,"layer_types":["full_attention","linear_attention"]})";
	const std::string cfg_exl3 =
		std::string(R"({"model_type":"qwen3_5_moe","text_config":)") + tc_json +
		R"(,"quantization_config":{"quant_method":"exl3","version":1}})";
	const std::string cfg_ref =
		std::string(R"({"model_type":"qwen3_5_moe","text_config":)") + tc_json + "}";

	write_text(td_exl3.path / "config.json", cfg_exl3);
	write_text(td_ref.path / "config.json", cfg_ref);

	std::vector<SfTensor> exl3_ts, ref_ts;
	auto add_shared = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                      const std::vector<float> &vals) {
		add_float_sf_tensor(exl3_ts, name, shape, vals, PlaneDtype::BF16);
		add_float_sf_tensor(ref_ts, name, shape, vals, PlaneDtype::BF16);
	};

	std::uniform_real_distribution<float> edist(-0.25f, 0.25f);
	std::vector<float> emb_vals(V * D);
	for (float &v : emb_vals)
		v = edist(rng);
	add_shared("language_model.model.embed_tokens.weight", {V, D}, emb_vals);
	add_shared("language_model.model.norm.weight", {D}, std::vector<float>(D, 0.05f));

	auto add_moe_layer = [&](const std::string &p) {
		std::vector<float> gate_w(NE * D);
		for (float &v : gate_w)
			v = edist(rng);
		add_shared(p + "mlp.gate.weight", {NE, D}, gate_w);
		for (uint32_t e = 0u; e < NE; e++) {
			const std::string pe = p + "mlp.experts." + std::to_string(e) + ".";
			add_exl3_projection(exl3_ts, &ref_ts, pe + "gate_proj", DFF_E, D, DFF_E, 6u,
			                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16,
			                    rng, 0.1f);
			add_exl3_projection(exl3_ts, &ref_ts, pe + "up_proj", DFF_E, D, DFF_E, 6u,
			                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16,
			                    rng, 0.1f);
			add_exl3_projection(exl3_ts, &ref_ts, pe + "down_proj", D, DFF_E, D, 6u,
			                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16,
			                    rng, 0.1f);
		}
		/* Fused shared_mlp.input_linear (ffn_gate_up_shexp.weight) */
		add_exl3_projection(exl3_ts, &ref_ts, p + "shared_mlp.input_linear", 2u * DFF_S, D,
		                    2u * DFF_S, 8u, Exl3Codebook::Mcg, PlaneDtype::F16,
		                    PlaneDtype::F16, rng, 0.1f);
		add_exl3_projection(exl3_ts, &ref_ts, p + "shared_mlp.output_linear", D, DFF_S, D,
		                    8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng,
		                    0.1f);
		std::vector<float> shg(D);
		for (float &v : shg)
			v = edist(rng);
		add_shared(p + "mlp.shared_expert_gate.weight", {1u, D}, shg);
	};

	/* Layer 0: FullAttention + fused QSA index_qk_proj + fused shared_gate_up */
	{
		const std::string p0 = "language_model.model.layers.0.";
		add_shared(p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f));
		add_shared(p0 + "post_attention_layernorm.weight", {D},
		           std::vector<float>(D, -0.05f));
		add_shared(p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
		add_shared(p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
		add_shared(p0 + "self_attn.indexer.q_layernorm.weight", {IDX_HD},
		           std::vector<float>(IDX_HD, 0.05f));
		add_shared(p0 + "self_attn.indexer.k_layernorm.weight", {IDX_HD},
		           std::vector<float>(IDX_HD, 0.05f));
		add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.q_proj", 2u * NH * HD, D,
		                    2u * NH * HD, 8u, Exl3Codebook::Mcg, PlaneDtype::F16,
		                    PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.k_proj", NKV * HD, D,
		                    NKV * HD, 8u, Exl3Codebook::Mcg, PlaneDtype::F16,
		                    PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.v_proj", NKV * HD, D,
		                    NKV * HD, 8u, Exl3Codebook::Mcg, PlaneDtype::F16,
		                    PlaneDtype::F16, rng, 0.12f);
		add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.o_proj", D, NH * HD, D, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng,
		                    0.12f);
		add_exl3_projection(exl3_ts, &ref_ts, p0 + "self_attn.indexer.index_qk_proj",
		                    IDX_NH * IDX_HD + IDX_HD, D, IDX_NH * IDX_HD + IDX_HD, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng,
		                    0.12f);
		add_moe_layer(p0);
	}

	/* Layer 1: LinearAttention with fused in_proj_qkvz + fused in_proj_ba + fused shared_gate_up */
	{
		const std::string p1 = "language_model.model.layers.1.";
		add_shared(p1 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f));
		add_shared(p1 + "post_attention_layernorm.weight", {D},
		           std::vector<float>(D, -0.05f));
		add_exl3_projection(exl3_ts, &ref_ts, p1 + "linear_attn.in_proj_qkvz",
		                    SSM_QKV + SSM_INNER, D, SSM_QKV + SSM_INNER, 8u,
		                    Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng, 0.1f);
		add_exl3_projection(exl3_ts, &ref_ts, p1 + "linear_attn.in_proj_ba", 2u * SSM_VH, D,
		                    2u * SSM_VH, 8u, Exl3Codebook::Mcg, PlaneDtype::F16,
		                    PlaneDtype::F16, rng, 0.1f);
		add_exl3_projection(exl3_ts, &ref_ts, p1 + "linear_attn.out_proj", D, SSM_INNER, D,
		                    8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16, rng,
		                    0.1f);
		add_shared(p1 + "linear_attn.A_log", {SSM_VH}, std::vector<float>(SSM_VH, -0.5f));
		add_shared(p1 + "linear_attn.dt_bias", {SSM_VH}, std::vector<float>(SSM_VH, 0.1f));
		add_shared(p1 + "linear_attn.norm.weight", {SSM_VD},
		           std::vector<float>(SSM_VD, 1.0f));
		std::vector<float> conv_w(SSM_QKV * 4u);
		for (float &v : conv_w)
			v = edist(rng) * 0.25f;
		add_shared(p1 + "linear_attn.conv1d.weight", {SSM_QKV, 1u, 4u}, conv_w);
		add_moe_layer(p1);
	}

	write_safetensors_file(td_exl3.path / "model.safetensors", exl3_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> st_exl3, st_ref;
	std::string err;
	CHECK(open_model_store(td_exl3.path.string(), st_exl3, &err) == 0 && st_exl3 != nullptr,
	      "open fused-pair EXL3 store");
	CHECK(open_model_store(td_ref.path.string(), st_ref, &err) == 0 && st_ref != nullptr,
	      "open fused-pair F32 ref store");

	ModelConfig cfg_e{}, cfg_r{};
	CHECK(st_exl3->parse_model_config(cfg_e, &err) == 0 &&
	              st_ref->parse_model_config(cfg_r, &err) == 0,
	      "parse fused-pair configs");

	auto cpu_exl3 = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_exl3 != nullptr && cpu_ref != nullptr, "create CPU backends");
	CHECK(cpu_exl3->load_model(*st_exl3, cfg_e, 0u, 2u, true, true) == 0,
	      "cpu_exl3 load_model with all 4 fused EXL3 pair weights");
	CHECK(cpu_ref->load_model(*st_ref, cfg_r, 0u, 2u, true, true) == 0,
	      "cpu_ref load_model with fused F32 pair weights");

	KvPoolConfig kv_cfg{};
	kv_cfg.max_seq_len = 64u;
	kv_cfg.kv_pool_tokens = 64u;
	kv_cfg.max_slots = 1u;
	CHECK(cpu_exl3->alloc_state_paged(kv_cfg) == 0 && cpu_ref->alloc_state_paged(kv_cfg) == 0,
	      "alloc_state_paged for QSA + linear_attn");

	/* 12-token prefill (> indexer_budget=8 so QSA sparse attention executes) + 1-token decode */
	const int32_t prefill_toks[12] = {1, 5, 19, 42, 7, 13, 29, 64, 3, 18, 55, 11};
	std::vector<float> logits_exl3(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_exl3->embed_tokens(prefill_toks, 12u) == 0 &&
	              cpu_exl3->run_layer_range(0u, 2u, 0u, 12u) == 0 &&
	              cpu_exl3->final_norm_and_lm_head(12u, true, logits_exl3.data()) == 0,
	      "cpu_exl3 fused-pairs prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 12u) == 0 &&
	              cpu_ref->run_layer_range(0u, 2u, 0u, 12u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(12u, true, logits_ref.data()) == 0,
	      "cpu_ref fused-pairs prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_exl3[i]) && std::isfinite(logits_ref[i]),
		      "fused-pairs prefill logits must be finite");
		max_prefill_diff =
			std::max(max_prefill_diff, std::fabs(logits_exl3[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-3f, "fused-pairs EXL3 prefill max_abs must be < 1e-3");
	CHECK(argmax_f32(logits_exl3) == argmax_f32(logits_ref),
	      "fused-pairs EXL3 prefill argmax must match F32 reference");

	const int32_t dec_tok = 23;
	CHECK(cpu_exl3->embed_tokens(&dec_tok, 1u) == 0 &&
	              cpu_exl3->run_layer_range(0u, 2u, 12u, 1u) == 0 &&
	              cpu_exl3->final_norm_and_lm_head(1u, true, logits_exl3.data()) == 0,
	      "cpu_exl3 fused-pairs decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	              cpu_ref->run_layer_range(0u, 2u, 12u, 1u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref fused-pairs decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_exl3[i]) && std::isfinite(logits_ref[i]),
		      "fused-pairs decode logits must be finite");
		max_decode_diff =
			std::max(max_decode_diff, std::fabs(logits_exl3[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-3f, "fused-pairs EXL3 decode max_abs must be < 1e-3");
	CHECK(argmax_f32(logits_exl3) == argmax_f32(logits_ref),
	      "fused-pairs EXL3 decode argmax must match F32 reference");

	/* LoRA parity on layer 1 fused attn_qkvz (EXL3) vs split attn_qkv + attn_gate (F32). */
	{
		const std::vector<float> base_decode_exl3 = logits_exl3;
		auto make_lt = [&](const std::string &canon, uint32_t out_d) {
			LoraTensor lt{};
			lt.key = lora_slot_key_from_canonical(canon);
			lt.canonical_name = canon;
			lt.in_dim = D;
			lt.out_dim = out_d;
			lt.rank = 4u;
			lt.base_scale = 2.0f;
			std::uniform_real_distribution<float> ldist(-0.35f, 0.35f);
			lt.a_f16.resize(static_cast<size_t>(lt.rank) * D);
			lt.b_f16.resize(static_cast<size_t>(out_d) * lt.rank);
			for (uint16_t &h : lt.a_f16)
				h = f32_to_f16(ldist(rng));
			for (uint16_t &h : lt.b_f16)
				h = f32_to_f16(ldist(rng));
			return lt;
		};
		LoraAdapter ad;
		ad.name = "fused_qkvz_lora";
		ad.tensors.push_back(make_lt("blk.1.attn_qkv.weight", SSM_QKV));
		ad.tensors.push_back(make_lt("blk.1.attn_gate.weight", SSM_INNER));

		std::string lerr;
		CHECK(cpu_exl3->lora_capability()->load_lora_adapter(1u, ad, &lerr) == 0,
		      lerr.c_str());
		CHECK(cpu_ref->lora_capability()->load_lora_adapter(1u, ad, &lerr) == 0,
		      lerr.c_str());
		const ActiveLoraBinding bind{1u, 1.0f};
		CHECK(cpu_exl3->lora_capability()->set_active_loras(&bind, 1u) == 0 &&
		              cpu_ref->lora_capability()->set_active_loras(&bind, 1u) == 0,
		      "activate AttnQkv + AttnGate LoRA on fused attn_qkvz and split F32");

		CHECK(cpu_exl3->alloc_state_paged(kv_cfg) == 0 &&
		              cpu_ref->alloc_state_paged(kv_cfg) == 0,
		      "reset paged state for LoRA fused-qkvz parity");
		CHECK(cpu_exl3->embed_tokens(prefill_toks, 12u) == 0 &&
		              cpu_exl3->run_layer_range(0u, 2u, 0u, 12u) == 0 &&
		              cpu_exl3->final_norm_and_lm_head(12u, true, logits_exl3.data()) == 0,
		      "cpu_exl3 LoRA prefill");
		CHECK(cpu_ref->embed_tokens(prefill_toks, 12u) == 0 &&
		              cpu_ref->run_layer_range(0u, 2u, 0u, 12u) == 0 &&
		              cpu_ref->final_norm_and_lm_head(12u, true, logits_ref.data()) == 0,
		      "cpu_ref LoRA prefill");
		CHECK(cpu_exl3->embed_tokens(&dec_tok, 1u) == 0 &&
		              cpu_exl3->run_layer_range(0u, 2u, 12u, 1u) == 0 &&
		              cpu_exl3->final_norm_and_lm_head(1u, true, logits_exl3.data()) == 0,
		      "cpu_exl3 LoRA decode");
		CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
		              cpu_ref->run_layer_range(0u, 2u, 12u, 1u) == 0 &&
		              cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
		      "cpu_ref LoRA decode");

		float lora_diff = 0.0f;
		float lora_shift = 0.0f;
		for (uint32_t i = 0u; i < V; i++) {
			CHECK(std::isfinite(logits_exl3[i]) && std::isfinite(logits_ref[i]),
			      "LoRA fused-qkvz logits must be finite");
			lora_diff = std::max(lora_diff, std::fabs(logits_exl3[i] - logits_ref[i]));
			lora_shift = std::max(lora_shift,
			                      std::fabs(logits_exl3[i] - base_decode_exl3[i]));
		}
		CHECK(lora_shift > 1e-3f,
		      "AttnQkv + AttnGate LoRA on fused attn_qkvz must shift logits");
		CHECK(lora_diff < 1e-3f,
		      "fused EXL3 attn_qkvz LoRA logits must match split F32 LoRA reference");
		CHECK(argmax_f32(logits_exl3) == argmax_f32(logits_ref),
		      "fused EXL3 attn_qkvz LoRA argmax must match F32 reference");
	}

	std::printf("[PASS] exl3_cpu_e2e_fused_pairs_parity (qsa.idx_qk + shared_gate_up + qkvz + "
	            "ba + qkvz-LoRA: prefill=%.3e, decode=%.3e)\n",
	            max_prefill_diff, max_decode_diff);
}

} /* namespace */

int main()
{
	test_exl3_codebooks_and_bitstream_all_27();
	test_exl3_hadamard_block_and_cpu_ops();
	test_exl3_store_detection_and_materialization();
	test_exl3_negative_rejections();
	test_exl3_cpu_e2e_dense_parity();
	test_exl3_cpu_e2e_qwen35_moe_parity();
	test_exl3_golden_tile_and_extra_paths();
	test_exl3_qwen4_ple_metadata();
	test_exl3_cpu_e2e_fused_pairs_parity();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_exl3: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_exl3: ALL TESTS PASSED\n");
	return 0;
}
