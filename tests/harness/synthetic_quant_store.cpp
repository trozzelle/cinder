/*
 * Cinder: tests/harness/synthetic_quant_store.cpp
 *
 * Deterministic native-bitstream WeightBundle synthesis for all 7 built-in
 * WeightFormats + key sub-variants, exact DecodedF32OracleStore generation,
 * and lazy recipe-backed scratch poisoning.
 */

#include "harness/synthetic_quant_store.h"

#include "quant/ggml_dequant.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_encode.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_fp4.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <random>

namespace cinder::test_matrix
{

namespace
{

uint32_t f32_bits(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	return u;
}

WeightPlane mk_plane(size_t nb, uint32_t rb, uint64_t es, PlaneDtype dt, PlaneLayout lay,
                     uint16_t tr = 1u, uint16_t tk = 1u)
{
	return WeightPlane{nullptr, nb, rb, es, dt, lay, tr, tk, 0u};
}

void bind_record_ptrs(SynthTensorRecord &rec, bool lazy_poison_mode)
{
	WeightBundle &wb = rec.view.bundle;
	wb.materialized = !lazy_poison_mode;
	for (uint32_t p = 0u; p < wb.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].data = lazy_poison_mode ? nullptr : rec.planes[p].data();
	rec.view.data = (lazy_poison_mode || rec.planes.empty()) ? nullptr : rec.planes[0].data();
	rec.view.nbytes = rec.planes.empty() ? 0u : rec.planes[0].size();
}

void append_bytes(std::vector<uint8_t> &dst, const void *src, size_t n)
{
	const size_t off = dst.size();
	dst.resize(off + n);
	if (n > 0u)
		std::memcpy(dst.data() + off, src, n);
}

void fill_f16_uniform(std::vector<uint8_t> &buf, std::mt19937 &rng, float lo, float hi,
                      bool random_sign)
{
	std::uniform_real_distribution<float> d(lo, hi);
	for (size_t i = 0u; i + 1u < buf.size(); i += 2u) {
		float v = d(rng);
		if (random_sign && (rng() & 1u))
			v = -v;
		const uint16_t h = f32_to_f16(v);
		std::memcpy(buf.data() + i, &h, 2u);
	}
}

void init_bundle_meta(TensorView &tv, WeightFormat fmt, GgmlType gt, uint32_t bits, uint32_t gs,
                      uint32_t flags, uint32_t np)
{
	tv.format = fmt;
	tv.type = gt;
	tv.bundle.format = fmt;
	tv.bundle.ggml_type = gt;
	tv.bundle.bits = bits;
	tv.bundle.group_size = gs;
	tv.bundle.format_flags = flags;
	tv.bundle.n_planes = np;
}

} /* namespace */

const char *synth_variant_name(SynthQuantVariant v)
{
	static constexpr const char *kNames[] = {
		"GgmlF32",          "GgmlQ8_0", "GgmlF32Scaled", "MlxAffine4", "Fp8Tiled128",
		"Fp8OutputVec",     "Exl3Mcg",  "Fp4Mxfp4",      "Fp4Nvfp4",   "AwqGemm",
		"AwqGemv",          "GptqGidx", "FitqInt8Row",   "FitqPacked", "FitqPackedRotOut64",
		"FitqMixedExperts",
	};
	const size_t idx = static_cast<size_t>(v);
	return (idx < sizeof(kNames) / sizeof(kNames[0])) ? kNames[idx] : "Unknown";
}

WeightFormat synth_variant_format(SynthQuantVariant v)
{
	switch (v) {
	case SynthQuantVariant::GgmlF32:
	case SynthQuantVariant::GgmlQ8_0:
	case SynthQuantVariant::GgmlF32Scaled:
		return WeightFormat::GgmlBlock;
	case SynthQuantVariant::MlxAffine4:
		return WeightFormat::MlxAffine;
	case SynthQuantVariant::Fp8Tiled128:
	case SynthQuantVariant::Fp8OutputVec:
		return WeightFormat::Fp8Block2D;
	case SynthQuantVariant::Exl3Mcg:
		return WeightFormat::Exl3;
	case SynthQuantVariant::Fp4Mxfp4:
	case SynthQuantVariant::Fp4Nvfp4:
		return WeightFormat::Fp4;
	case SynthQuantVariant::AwqGemm:
	case SynthQuantVariant::AwqGemv:
	case SynthQuantVariant::GptqGidx:
		return WeightFormat::AwqGptq;
	case SynthQuantVariant::FitqInt8Row:
	case SynthQuantVariant::FitqPacked:
	case SynthQuantVariant::FitqPackedRotOut64:
	case SynthQuantVariant::FitqMixedExperts:
		return WeightFormat::Fitq;
	}
	return WeightFormat::GgmlBlock;
}

std::vector<float> det_f32_vec(size_t n, uint32_t seed, float scale)
{
	std::vector<float> out(n);
	uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) << 17);
	for (size_t i = 0u; i < n; i++) {
		st ^= st >> 12;
		st ^= st << 25;
		st ^= st >> 27;
		const uint64_t r = st * 2685821657736338717ULL;
		const float u = static_cast<float>((r >> 40) & 0xFFFFFFu) / 16777216.0f;
		out[i] = (u * 2.0f - 1.0f) * scale;
	}
	return out;
}

std::vector<float> det_pos_f32_vec(size_t n, uint32_t seed, float lo, float hi)
{
	std::vector<float> out = det_f32_vec(n, seed, 1.0f);
	for (float &x : out)
		x = lo + (x * 0.5f + 0.5f) * (hi - lo);
	return out;
}

SyntheticQuantStore::SyntheticQuantStore(ModelConfig cfg, bool lazy_poison_mode)
    : cfg_(std::move(cfg)), lazy_poison_mode_(lazy_poison_mode)
{
}

void SyntheticQuantStore::store_record(SynthTensorRecord rec)
{
	bind_record_ptrs(rec, lazy_poison_mode_);
	const std::string name = rec.view.name;
	if (records_.find(name) == records_.end())
		order_.push_back(name);
	records_[name] = std::make_unique<SynthTensorRecord>(std::move(rec));
}

void SyntheticQuantStore::add_f32(const std::string &name, std::vector<uint64_t> dims,
                                  const std::vector<float> &vals)
{
	SynthTensorRecord rec{};
	rec.planes.resize(1u);
	rec.planes[0].resize(vals.size() * sizeof(float));
	if (!vals.empty())
		std::memcpy(rec.planes[0].data(), vals.data(), rec.planes[0].size());

	TensorView &tv = rec.view;
	tv.name = name;
	tv.ndims = static_cast<uint32_t>(dims.size());
	for (size_t i = 0u; i < dims.size() && i < 4u; i++)
		tv.dims[i] = dims[i];
	init_bundle_meta(tv, WeightFormat::GgmlBlock, GgmlType::F32, 0u, 0u, 0u, 1u);
	const uint32_t rb = (dims.size() >= 1u) ? static_cast<uint32_t>(dims[0] * 4u) : 0u;
	const uint64_t es = (dims.size() == 3u) ? (dims[0] * dims[1] * 4u) : 0u;
	tv.bundle.planes[0] =
		mk_plane(rec.planes[0].size(), rb, es, PlaneDtype::RawBlock, PlaneLayout::RowMajor);
	store_record(std::move(rec));
}

void SyntheticQuantStore::build_bundle_into(SynthTensorRecord &rec, uint32_t K, uint32_t R,
                                            uint32_t E, bool is_3d, SynthQuantVariant variant,
                                            uint32_t seed, float scale)
{
	const uint32_t n_exp = is_3d ? E : 1u;
	std::mt19937 rng(seed);
	TensorView &tv = rec.view;
	tv.ndims = is_3d ? 3u : 2u;
	tv.dims[0] = K;
	tv.dims[1] = R;
	tv.dims[2] = is_3d ? E : 1u;
	tv.dims[3] = 1u;
	WeightBundle &wb = tv.bundle;
	wb = WeightBundle{};

	switch (variant) {
	case SynthQuantVariant::GgmlF32:
	case SynthQuantVariant::GgmlF32Scaled: {
		const bool scaled = (variant == SynthQuantVariant::GgmlF32Scaled);
		const std::vector<float> w =
			det_f32_vec(static_cast<size_t>(n_exp) * R * K, seed, scale);
		rec.planes.resize(scaled ? 2u : 1u);
		rec.planes[0].resize(w.size() * sizeof(float));
		std::memcpy(rec.planes[0].data(), w.data(), rec.planes[0].size());
		init_bundle_meta(tv, WeightFormat::GgmlBlock, GgmlType::F32, 0u, 0u,
		                 scaled ? kGgmlFlagHasGlobalScale : 0u, scaled ? 2u : 1u);
		wb.planes[0] = mk_plane(rec.planes[0].size(), K * 4u,
		                        is_3d ? (static_cast<uint64_t>(R) * K * 4u) : 0u,
		                        PlaneDtype::RawBlock, PlaneLayout::RowMajor);
		if (scaled) {
			rec.planes[1].resize(static_cast<size_t>(n_exp) * 4u);
			for (uint32_t e = 0u; e < n_exp; e++) {
				const float sc = 0.85f + 0.1f * static_cast<float>(e);
				std::memcpy(rec.planes[1].data() + static_cast<size_t>(e) * 4u, &sc,
				            4u);
			}
			wb.planes[1] = mk_plane(rec.planes[1].size(), 0u, is_3d ? 4u : 0u,
			                        PlaneDtype::F32, PlaneLayout::InputVec);
		}
		break;
	}
	case SynthQuantVariant::GgmlQ8_0: {
		const size_t rb = ggml_row_nbytes(GgmlType::Q8_0, K);
		const std::vector<float> w =
			det_f32_vec(static_cast<size_t>(n_exp) * R * K, seed, scale);
		rec.planes.resize(1u);
		rec.planes[0].resize(static_cast<size_t>(n_exp) * R * rb);
		for (size_t row = 0u; row < static_cast<size_t>(n_exp) * R; row++) {
			const int rc = quant_encode_row_ggml(GgmlType::Q8_0, w.data() + row * K, K,
			                                     rec.planes[0].data() + row * rb);
			assert(rc == 0);
			(void)rc;
		}
		init_bundle_meta(tv, WeightFormat::GgmlBlock, GgmlType::Q8_0, 0u, 0u, 0u, 1u);
		wb.planes[0] = mk_plane(rec.planes[0].size(), static_cast<uint32_t>(rb),
		                        is_3d ? (static_cast<uint64_t>(R) * rb) : 0u,
		                        PlaneDtype::RawBlock, PlaneLayout::RowMajor);
		break;
	}
	case SynthQuantVariant::MlxAffine4: {
		const uint32_t gs = 64u;
		const size_t w_rb = (K / 32u) * 16u;
		const size_t sb_rb = (K / gs) * 2u;
		const std::vector<float> w =
			det_f32_vec(static_cast<size_t>(n_exp) * R * K, seed, scale);
		rec.planes.resize(3u);
		rec.planes[0].resize(static_cast<size_t>(n_exp) * R * w_rb);
		rec.planes[1].resize(static_cast<size_t>(n_exp) * R * sb_rb);
		rec.planes[2].resize(static_cast<size_t>(n_exp) * R * sb_rb);
		for (size_t row = 0u; row < static_cast<size_t>(n_exp) * R; row++) {
			quant_encode_row_mlx_affine(w.data() + row * K, K, 4u, gs,
			                            rec.planes[0].data() + row * w_rb,
			                            rec.planes[1].data() + row * sb_rb,
			                            rec.planes[2].data() + row * sb_rb);
		}
		init_bundle_meta(tv, WeightFormat::MlxAffine, GgmlType::Unknown, 4u, gs, 0u, 3u);
		wb.planes[0] = mk_plane(rec.planes[0].size(), static_cast<uint32_t>(w_rb),
		                        is_3d ? (static_cast<uint64_t>(R) * w_rb) : 0u,
		                        PlaneDtype::U32, PlaneLayout::RowMajor);
		for (uint32_t p = 1u; p < 3u; p++) {
			wb.planes[p] = mk_plane(rec.planes[p].size(), static_cast<uint32_t>(sb_rb),
			                        is_3d ? (static_cast<uint64_t>(R) * sb_rb) : 0u,
			                        PlaneDtype::F16, PlaneLayout::RowMajor);
		}
		break;
	}
	case SynthQuantVariant::Fp8Tiled128:
	case SynthQuantVariant::Fp8OutputVec: {
		const bool tiled = (variant == SynthQuantVariant::Fp8Tiled128);
		const uint32_t s_cols = tiled ? ((K + 127u) / 128u) : 1u;
		const uint32_t s_rows = tiled ? ((R + 127u) / 128u) : R;
		rec.planes.resize(2u);
		for (uint32_t e = 0u; e < n_exp; e++) {
			const std::vector<float> we =
				det_f32_vec(static_cast<size_t>(R) * K, seed + e * 97u, scale);
			std::vector<uint8_t> qe(static_cast<size_t>(R) * K);
			std::vector<float> se(static_cast<size_t>(s_rows) * s_cols);
			quant_encode_matrix_fp8_block2d(we.data(), R, K, tiled ? 128u : 1u,
			                                tiled ? 128u : K, 1u, qe.data(), se.data());
			append_bytes(rec.planes[0], qe.data(), qe.size());
			append_bytes(rec.planes[1], se.data(), se.size() * sizeof(float));
		}
		init_bundle_meta(tv, WeightFormat::Fp8Block2D, GgmlType::Unknown, 8u, 0u, 0u, 2u);
		wb.planes[0] = mk_plane(rec.planes[0].size(), K,
		                        is_3d ? (static_cast<uint64_t>(R) * K) : 0u,
		                        PlaneDtype::F8E4M3, PlaneLayout::RowMajor);
		wb.planes[1] = mk_plane(rec.planes[1].size(), s_cols * 4u,
		                        is_3d ? (static_cast<uint64_t>(s_rows) * s_cols * 4u) : 0u,
		                        PlaneDtype::F32,
		                        tiled ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec,
		                        tiled ? 128u : 1u, tiled ? 128u : 1u);
		break;
	}
	case SynthQuantVariant::Exl3Mcg: {
		const uint32_t halves = 8u;
		const uint64_t n_pad = ((static_cast<uint64_t>(R) + 127u) / 128u) * 128u;
		const uint64_t t_per = exl3_trellis_nbytes(K, n_pad, halves);
		const uint64_t suh_per = static_cast<uint64_t>(K) * 2u;
		const uint64_t svh_per = n_pad * 2u;
		rec.planes.resize(3u);
		rec.planes[0].resize(static_cast<size_t>(t_per * n_exp));
		rec.planes[1].resize(static_cast<size_t>(suh_per * n_exp));
		rec.planes[2].resize(static_cast<size_t>(svh_per * n_exp));
		for (uint8_t &b : rec.planes[0])
			b = static_cast<uint8_t>(rng() & 0xFFu);
		fill_f16_uniform(rec.planes[1], rng, 0.35f, 0.35f + scale, true);
		fill_f16_uniform(rec.planes[2], rng, 0.25f, 0.25f + scale, true);
		init_bundle_meta(tv, WeightFormat::Exl3, GgmlType::Unknown, halves / 2u,
		                 kExl3HadamardDim, static_cast<uint32_t>(Exl3Codebook::Mcg), 3u);
		wb.format_meta[0] = halves;
		wb.format_meta[1] = n_pad;
		wb.planes[0] = mk_plane(rec.planes[0].size(), 0u, is_3d ? t_per : 0u,
		                        PlaneDtype::I16, PlaneLayout::OpaqueBlob, 16u, 16u);
		wb.planes[1] = mk_plane(rec.planes[1].size(), 0u, is_3d ? suh_per : 0u,
		                        PlaneDtype::F16, PlaneLayout::InputVec);
		const bool pt = (n_pad > R);
		wb.planes[2] = mk_plane(
			rec.planes[2].size(), pt ? 256u : 2u, is_3d ? svh_per : 0u, PlaneDtype::F16,
			pt ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec, pt ? 128u : 1u, 1u);
		break;
	}
	case SynthQuantVariant::Fp4Mxfp4:
	case SynthQuantVariant::Fp4Nvfp4: {
		const bool nv = (variant == SynthQuantVariant::Fp4Nvfp4);
		const uint32_t gs = nv ? 16u : 32u;
		const uint32_t sc_rb = K / gs;
		rec.planes.resize(nv ? 3u : 2u);
		rec.planes[0].resize(static_cast<size_t>(n_exp) * R * (K / 2u));
		for (uint8_t &b : rec.planes[0])
			b = static_cast<uint8_t>(rng() & 0xFFu);
		rec.planes[1].assign(static_cast<size_t>(n_exp) * R * sc_rb, nv ? 0x38u : 0x7Bu);
		if (nv) {
			rec.planes[2].resize(static_cast<size_t>(n_exp) * 4u);
			for (uint32_t e = 0u; e < n_exp; e++) {
				const float gsc = scale * (0.8f + 0.1f * static_cast<float>(e));
				std::memcpy(rec.planes[2].data() + static_cast<size_t>(e) * 4u,
				            &gsc, 4u);
			}
		}
		init_bundle_meta(tv, WeightFormat::Fp4, GgmlType::Unknown, 4u, gs,
		                 nv ? kFp4FlagHasGlobalScale : kFp4FlagMxfp4, nv ? 3u : 2u);
		wb.planes[0] = mk_plane(rec.planes[0].size(), K / 2u,
		                        is_3d ? (static_cast<uint64_t>(R) * (K / 2u)) : 0u,
		                        PlaneDtype::U8, PlaneLayout::RowMajor);
		wb.planes[1] = mk_plane(rec.planes[1].size(), sc_rb,
		                        is_3d ? (static_cast<uint64_t>(R) * sc_rb) : 0u,
		                        nv ? PlaneDtype::F8E4M3 : PlaneDtype::U8,
		                        PlaneLayout::Tiled2D, 1u, static_cast<uint16_t>(gs));
		if (nv) {
			wb.planes[2] = mk_plane(rec.planes[2].size(), 0u, is_3d ? 4u : 0u,
			                        PlaneDtype::F32, PlaneLayout::InputVec);
		}
		break;
	}
	case SynthQuantVariant::AwqGemm:
	case SynthQuantVariant::AwqGemv:
	case SynthQuantVariant::GptqGidx: {
		const bool is_gemv = (variant == SynthQuantVariant::AwqGemv);
		const bool is_gptq = (variant == SynthQuantVariant::GptqGidx);
		const uint32_t gs = (is_gemv && (K % 128u) == 0u) ? 16u : 32u;
		const uint32_t ng = K / gs;
		const bool has_qz = !is_gemv || ((ng % 8u) == 0u);
		const uint32_t flags =
			(is_gemv ? kAwqGptqKindAwqGemv
		                 : (is_gptq ? kAwqGptqKindGptq : kAwqGptqKindAwqGemm)) |
			(has_qz ? kAwqGptqFlagHasQzeros : 0u) |
			(is_gptq ? kAwqGptqFlagHasGIdx : 0u);
		const uint32_t np = awq_gptq_expected_n_planes(flags);
		rec.planes.resize(np);
		const uint64_t p0_es =
			is_gemv ? (static_cast<uint64_t>(R) * (K / 8u) * 4u)
				: (is_gptq ? (static_cast<uint64_t>(K / 8u) * R * 4u)
		                           : (static_cast<uint64_t>(K) * (R / 8u) * 4u));
		const uint64_t p1_es = static_cast<uint64_t>(R) * ng * 2u;
		const uint64_t p2_es =
			has_qz ? (is_gemv ? (static_cast<uint64_t>(R) * (ng / 8u) * 4u)
		                          : (static_cast<uint64_t>(ng) * (R / 8u) * 4u))
			       : 0u;
		rec.planes[0].resize(static_cast<size_t>(p0_es * n_exp));
		rec.planes[1].resize(static_cast<size_t>(p1_es * n_exp));
		for (uint8_t &b : rec.planes[0])
			b = static_cast<uint8_t>(rng() & 0xFFu);
		fill_f16_uniform(rec.planes[1], rng, 0.25f * scale, scale, false);
		if (has_qz)
			rec.planes[2].assign(static_cast<size_t>(p2_es * n_exp), 0x77u);
		if (is_gptq) {
			const uint32_t gp = has_qz ? 3u : 2u;
			const uint64_t gi_es = static_cast<uint64_t>(K) * 4u;
			rec.planes[gp].resize(static_cast<size_t>(gi_es * n_exp));
			for (uint32_t e = 0u; e < n_exp; e++) {
				for (uint32_t k = 0u; k < K; k++) {
					const int32_t g = static_cast<int32_t>((k + 5u + e) % ng);
					std::memcpy(rec.planes[gp].data() +
					                    static_cast<size_t>(e) * gi_es +
					                    static_cast<size_t>(k) * 4u,
					            &g, 4u);
				}
			}
		}
		init_bundle_meta(tv, WeightFormat::AwqGptq, GgmlType::Unknown, 4u, gs, flags, np);
		wb.format_meta[0] = is_gemv ? 0u : R;
		const PlaneLayout lay = is_gemv ? PlaneLayout::RowMajor : PlaneLayout::OpaqueBlob;
		wb.planes[0] = mk_plane(rec.planes[0].size(), is_gemv ? ((K / 8u) * 4u) : 0u,
		                        is_3d ? p0_es : 0u, PlaneDtype::I32, lay);
		wb.planes[1] = mk_plane(rec.planes[1].size(), is_gemv ? (ng * 2u) : 0u,
		                        is_3d ? p1_es : 0u, PlaneDtype::F16, lay);
		if (has_qz) {
			wb.planes[2] =
				mk_plane(rec.planes[2].size(), is_gemv ? ((ng / 8u) * 4u) : 0u,
			                 is_3d ? p2_es : 0u, PlaneDtype::I32, lay);
		}
		if (is_gptq) {
			const uint32_t gp = has_qz ? 3u : 2u;
			wb.planes[gp] = mk_plane(rec.planes[gp].size(), 0u,
			                         is_3d ? (static_cast<uint64_t>(K) * 4u) : 0u,
			                         PlaneDtype::I32, PlaneLayout::InputVec);
		}
		break;
	}
	case SynthQuantVariant::FitqInt8Row: {
		const std::vector<float> w =
			det_f32_vec(static_cast<size_t>(n_exp) * R * K, seed, scale);
		rec.planes.resize(2u);
		rec.planes[0].resize(static_cast<size_t>(n_exp) * R * K);
		rec.planes[1].resize(static_cast<size_t>(n_exp) * R * 2u);
		for (size_t row = 0u; row < static_cast<size_t>(n_exp) * R; row++) {
			float amax = 0.0f;
			for (uint32_t c = 0u; c < K; c++)
				amax = std::max(amax, std::fabs(w[row * K + c]));
			const uint16_t h = f32_to_f16((amax > 1e-6f) ? (amax / 127.0f) : 1e-4f);
			std::memcpy(rec.planes[1].data() + row * 2u, &h, 2u);
			const float inv = 1.0f / f16_to_f32(h);
			for (uint32_t c = 0u; c < K; c++) {
				const int q = std::clamp(
					static_cast<int>(std::lrintf(w[row * K + c] * inv)), -127,
					127);
				rec.planes[0][row * K + c] = static_cast<uint8_t>(q + 128);
			}
		}
		const uint32_t fl = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u,
		                                    false, false, false);
		init_bundle_meta(tv, WeightFormat::Fitq, GgmlType::Unknown, 8u, 0u, fl, 2u);
		wb.format_meta[0] = fitq_pack_meta0(0x3F800000u, 0u);
		wb.planes[0] = mk_plane(rec.planes[0].size(), K,
		                        is_3d ? (static_cast<uint64_t>(R) * K) : 0u, PlaneDtype::U8,
		                        PlaneLayout::RowMajor);
		wb.planes[1] = mk_plane(rec.planes[1].size(), 2u,
		                        is_3d ? (static_cast<uint64_t>(R) * 2u) : 0u,
		                        PlaneDtype::F16, PlaneLayout::OutputVec);
		break;
	}
	case SynthQuantVariant::FitqPacked:
	case SynthQuantVariant::FitqPackedRotOut64: {
		const uint32_t ro_l2 = (variant == SynthQuantVariant::FitqPackedRotOut64) ? 6u : 0u;
		const bool has_os = (ro_l2 > 0u);
		const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
		const uint32_t W = sp ? sp->W : 32u;
		const uint32_t rb = (K / kFitqTileDim) * W * 4u;
		const uint64_t w_es = static_cast<uint64_t>(R / kFitqTileDim) * rb;
		const uint64_t s_es = static_cast<uint64_t>(R) * 2u;
		const uint64_t os_es = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
		rec.planes.resize(has_os ? 3u : 2u);
		rec.planes[0].resize(static_cast<size_t>(w_es * n_exp));
		rec.planes[1].resize(static_cast<size_t>(s_es * n_exp));
		for (uint8_t &b : rec.planes[0])
			b = static_cast<uint8_t>(rng() & 0xFFu);
		fill_f16_uniform(rec.planes[1], rng, 0.4f * scale, 1.2f * scale, false);
		if (has_os) {
			rec.planes[2].resize(static_cast<size_t>(os_es * n_exp));
			for (uint8_t &b : rec.planes[2])
				b = static_cast<uint8_t>(rng() & 0xFFu);
		}
		const uint32_t fl = fitq_pack_flags(FitqKind::Packed, FitqCode::T4, 0u, ro_l2,
		                                    false, has_os, false);
		init_bundle_meta(tv, WeightFormat::Fitq, GgmlType::Unknown,
		                 sp ? (sp->bits_half / 2u) : 4u, 0u, fl, has_os ? 3u : 2u);
		wb.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), W);
		wb.planes[0] =
			mk_plane(rec.planes[0].size(), rb, is_3d ? w_es : 0u, PlaneDtype::U32,
		                 PlaneLayout::Tiled2D, kFitqTileDim, kFitqTileDim);
		wb.planes[1] = mk_plane(rec.planes[1].size(), 2u, is_3d ? s_es : 0u,
		                        PlaneDtype::F16, PlaneLayout::OutputVec);
		if (has_os) {
			wb.planes[2] = mk_plane(rec.planes[2].size(), 4u, is_3d ? os_es : 0u,
			                        PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u);
		}
		break;
	}
	case SynthQuantVariant::FitqMixedExperts: {
		assert(is_3d);
		const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
		const uint32_t W = sp ? sp->W : 32u;
		const uint64_t pk_pay =
			static_cast<uint64_t>(R / kFitqTileDim) * (K / kFitqTileDim) * W * 4u;
		const uint64_t pl_pay = static_cast<uint64_t>(R) * K;
		const uint64_t p0_es =
			((sizeof(FitqExpertMeta) + std::max(pk_pay, pl_pay) + 15u) / 16u) * 16u;
		const uint64_t s_es = static_cast<uint64_t>(R) * 2u;
		const uint64_t os_es = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
		rec.planes.resize(3u);
		rec.planes[0].assign(static_cast<size_t>(p0_es * n_exp), 0u);
		rec.planes[1].resize(static_cast<size_t>(s_es * n_exp));
		rec.planes[2].resize(static_cast<size_t>(os_es * n_exp));
		fill_f16_uniform(rec.planes[1], rng, 0.4f * scale, 1.2f * scale, false);
		for (uint8_t &b : rec.planes[2])
			b = static_cast<uint8_t>(rng() & 0xFFu);
		for (uint32_t e = 0u; e < n_exp; e++) {
			uint8_t *slot = rec.planes[0].data() + static_cast<size_t>(e) * p0_es;
			FitqExpertMeta em{};
			if ((e & 1u) == 0u) {
				const uint32_t rl = ((R % 64u) == 0u) ? 6u : 0u;
				em.flags = fitq_pack_flags(FitqKind::Packed, FitqCode::T4, 0u, rl,
				                           false, rl > 0u, false);
				em.unit_f32_bits = f32_bits(0.5f);
				em.w_words = W;
				em.payload_bytes = static_cast<uint32_t>(pk_pay);
			} else {
				em.flags = fitq_pack_flags(FitqKind::Plain8, FitqCode::None, 0u, 0u,
				                           false, false, false);
				em.unit_f32_bits = 0x3F800000u;
				em.w_words = 0u;
				em.payload_bytes = static_cast<uint32_t>(pl_pay);
			}
			std::memcpy(slot, &em, sizeof(em));
			for (uint32_t i = 0u; i < em.payload_bytes; i++)
				slot[sizeof(FitqExpertMeta) + i] =
					static_cast<uint8_t>(rng() & 0xFFu);
		}
		const uint32_t fl = fitq_pack_flags(FitqKind::Packed, FitqCode::None, 0u, 0u, false,
		                                    true, true);
		init_bundle_meta(tv, WeightFormat::Fitq, GgmlType::Unknown, 0u, 0u, fl, 3u);
		wb.planes[0] = mk_plane(rec.planes[0].size(), 0u, p0_es, PlaneDtype::U8,
		                        PlaneLayout::OpaqueBlob);
		wb.planes[1] = mk_plane(rec.planes[1].size(), 2u, s_es, PlaneDtype::F16,
		                        PlaneLayout::OutputVec);
		wb.planes[2] = mk_plane(rec.planes[2].size(), 4u, os_es, PlaneDtype::U32,
		                        PlaneLayout::Tiled2D, 32u, 1u);
		break;
	}
	}
	tv.nbytes = rec.planes[0].size();
}

void SyntheticQuantStore::add_quant_2d(const std::string &name, uint32_t K, uint32_t R,
                                       SynthQuantVariant variant, uint32_t seed, float scale)
{
	SynthTensorRecord rec{};
	rec.view.name = name;
	build_bundle_into(rec, K, R, 1u, false, variant, seed, scale);
	store_record(std::move(rec));
}

void SyntheticQuantStore::add_quant_3d(const std::string &name, uint32_t K, uint32_t R, uint32_t E,
                                       SynthQuantVariant variant, uint32_t seed, float scale)
{
	SynthTensorRecord rec{};
	rec.view.name = name;
	build_bundle_into(rec, K, R, E, true, variant, seed, scale);
	store_record(std::move(rec));
}

void SyntheticQuantStore::add_raw_fitq_packed_2d(const std::string &name, uint32_t K, uint32_t R,
                                                 uint32_t ro_log2, uint32_t seed)
{
	SynthTensorRecord rec{};
	rec.view.name = name;
	build_bundle_into(rec, K, R, 1u, false,
	                  (ro_log2 > 0u) ? SynthQuantVariant::FitqPackedRotOut64
	                                 : SynthQuantVariant::FitqPacked,
	                  seed, 0.08f);
	if (ro_log2 > 0u) {
		rec.view.bundle.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::T4, 0u,
		                                               ro_log2, false, true, false);
	}
	store_record(std::move(rec));
}

std::unique_ptr<SyntheticQuantStore> SyntheticQuantStore::make_decoded_f32_oracle() const
{
	auto oracle = std::make_unique<SyntheticQuantStore>(cfg_, false);
	for (const std::string &name : order_) {
		const SynthTensorRecord &src = *records_.at(name);
		const TensorView &tv = src.view;
		if (tv.format == WeightFormat::GgmlBlock && tv.type == GgmlType::F32 &&
		    tv.bundle.n_planes == 1u && tv.bundle.format_flags == 0u) {
			std::vector<float> vals(src.planes[0].size() / sizeof(float));
			if (!vals.empty())
				std::memcpy(vals.data(), src.planes[0].data(),
				            src.planes[0].size());
			oracle->add_f32(name, std::vector<uint64_t>(tv.dims, tv.dims + tv.ndims),
			                vals);
			continue;
		}
		const uint32_t K = static_cast<uint32_t>(tv.dims[0]);
		const uint32_t R = static_cast<uint32_t>(tv.dims[1]);
		if (tv.ndims == 2u) {
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			const int rc = materialize_bundle(tv, psc, wb, nullptr);
			assert(rc == 0);
			(void)rc;
			std::vector<float> out(static_cast<size_t>(R) * K);
			for (uint32_t r = 0u; r < R; r++)
				dequant_weight_row(wb, r, K,
				                   out.data() + static_cast<size_t>(r) * K);
			oracle->add_f32(name, {K, R}, out);
		} else if (tv.ndims == 3u) {
			const uint32_t E = static_cast<uint32_t>(tv.dims[2]);
			std::vector<float> out(static_cast<size_t>(E) * R * K);
			for (uint32_t e = 0u; e < E; e++) {
				std::vector<std::vector<uint8_t>> psc;
				WeightBundle st_1e{}, comp_2d{};
				const int rc1 =
					materialize_expert_slice(tv, e, psc, st_1e, nullptr);
				const int rc2 = unwrap_expert_compute_bundle(st_1e, K, R, comp_2d);
				assert(rc1 == 0 && rc2 == 0);
				(void)rc1;
				(void)rc2;
				for (uint32_t r = 0u; r < R; r++) {
					dequant_weight_row(
						comp_2d, r, K,
						out.data() + (static_cast<size_t>(e) * R + r) * K);
				}
			}
			oracle->add_f32(name, {K, R, E}, out);
		}
	}
	return oracle;
}

const TensorView *SyntheticQuantStore::find_tensor(const std::string &name) const
{
	auto it = records_.find(name);
	return (it == records_.end()) ? nullptr : &it->second->view;
}

void SyntheticQuantStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	for (const std::string &name : order_)
		fn(name, records_.at(name)->view);
}

int SyntheticQuantStore::materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
                                            const uint8_t **out_ptr, size_t *out_nbytes,
                                            std::string *err) const
{
	auto it = records_.find(tv.name);
	if (it == records_.end())
		return -ENOENT;
	const SynthTensorRecord &rec = *it->second;
	if (rec.view.bundle.n_planes != 1u || rec.view.format != WeightFormat::GgmlBlock) {
		if (err)
			*err = "multi-plane tensor requires materialize_bundle()";
		return -ENOTSUP;
	}
	if (!tensor_view_shape_matches(tv, rec.view))
		return -EINVAL;
	if (lazy_poison_mode_) {
		if (!scratch.empty())
			std::memset(scratch.data(), 0xCD, scratch.size());
		scratch = rec.planes[0];
		*out_ptr = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}
	*out_ptr = rec.planes[0].data();
	*out_nbytes = rec.planes[0].size();
	return 0;
}

int SyntheticQuantStore::materialize_bundle(const TensorView &tv,
                                            std::vector<std::vector<uint8_t>> &plane_scratch,
                                            WeightBundle &out, std::string *err) const
{
	auto it = records_.find(tv.name);
	if (it == records_.end())
		return -ENOENT;
	const SynthTensorRecord &rec = *it->second;
	if (!tensor_view_shape_matches(tv, rec.view)) {
		if (err)
			*err = "pre-sliced TensorView passed to materialize_bundle()";
		return -EINVAL;
	}
	out = rec.view.bundle;
	out.materialized = true;
	if (lazy_poison_mode_) {
		for (auto &buf : plane_scratch) {
			if (!buf.empty())
				std::memset(buf.data(), 0xCD, buf.size());
		}
		plane_scratch.resize(out.n_planes);
		for (uint32_t p = 0u; p < out.n_planes; p++) {
			plane_scratch[p] = rec.planes[p];
			out.planes[p].data = plane_scratch[p].data();
			out.planes[p].nbytes = plane_scratch[p].size();
		}
		return 0;
	}
	for (uint32_t p = 0u; p < out.n_planes; p++) {
		out.planes[p].data = rec.planes[p].data();
		out.planes[p].nbytes = rec.planes[p].size();
	}
	return 0;
}

int SyntheticQuantStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                                  std::vector<std::vector<uint8_t>> &plane_scratch,
                                                  WeightBundle &out, std::string *err) const
{
	auto it = records_.find(tv.name);
	if (it == records_.end())
		return -ENOENT;
	const SynthTensorRecord &rec = *it->second;
	if (!tensor_view_shape_matches(tv, rec.view) || rec.view.ndims != 3u ||
	    expert_id >= rec.view.dims[2]) {
		if (err)
			*err = "invalid expert slice request";
		return -EINVAL;
	}
	out = rec.view.bundle;
	out.materialized = true;
	if (lazy_poison_mode_) {
		for (auto &buf : plane_scratch) {
			if (!buf.empty())
				std::memset(buf.data(), 0xCD, buf.size());
		}
		plane_scratch.resize(out.n_planes);
	}
	for (uint32_t p = 0u; p < out.n_planes; p++) {
		uint64_t stride = 0u;
		size_t off = 0u, len = 0u;
		if (weight_plane_expert_slice_span(rec.view.bundle.planes[p], rec.view.dims[1],
		                                   expert_id, 1u, stride, off, len) != 0 ||
		    off + len > rec.planes[p].size())
			return -EINVAL;
		if (lazy_poison_mode_) {
			plane_scratch[p].assign(rec.planes[p].data() + off,
			                        rec.planes[p].data() + off + len);
			out.planes[p].data = plane_scratch[p].data();
		} else {
			out.planes[p].data = rec.planes[p].data() + off;
		}
		out.planes[p].nbytes = len;
	}
	return 0;
}

} /* namespace cinder::test_matrix */
