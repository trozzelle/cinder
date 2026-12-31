/*
 * Cinder: tests/test_engine_metal_quant.mm
 *
 * Unit tests for MetalQuantRegistry:
 *   1. Offline: register_ops(), validate_bundle(), PlaneLayout::RowMajor enforcement on
 *      GgmlBlock & MlxAffine, native Exl3 bundle validation and its -ENOTSUP embedding guard,
 *      custom Tiled2D + InputVec + OutputVec registration, and MetalWeight balanced
 *      retain/release.
 *   2. Live Metal parity (when a device and the engine metallibs are present) of the
 *      low-bit GGUF super-block types Q2_K, Q3_K, IQ3_XXS, IQ3_S and IQ4_XS against the CPU
 *      quant handler on every kernel family: embed_lookup, dense GEMV / GEMM (scalar, Metal
 *      3.1 simdgroup_matrix, Metal 4 MPP), MoE decode (SwiGLU, SiTU, weighted down reduce,
 *      mixed gate/up types) and token-grouped MoE prefill (SwiGLU, SiTU, down).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach-o/dyld.h>

#include "quant/ggml_dequant.h"
#include "shared/metal_params.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "core/moe_grouping.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "quant/quant_fitq.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct CustomMetalState {
	int init_calls    = 0;
	int release_calls = 0;
};

int custom_init(void *raw, id<MTLDevice>, id<MTLLibrary>, id<MTLLibrary>)
{
	auto *st = static_cast<CustomMetalState *>(raw);
	st->init_calls++;
	return 0;
}

void custom_release(void *raw)
{
	auto *st = static_cast<CustomMetalState *>(raw);
	st->release_calls++;
}

int custom_validate(const cinder::WeightBundle &wb, uint32_t K, uint32_t R, bool)
{
	if (wb.n_planes != 3u || K == 0u || R == 0u)
		return -EINVAL;
	if (wb.planes[0].layout != cinder::PlaneLayout::Tiled2D || wb.planes[0].tile_r != 16u ||
	    wb.planes[1].layout != cinder::PlaneLayout::InputVec ||
	    wb.planes[2].layout != cinder::PlaneLayout::OutputVec)
		return -EINVAL;
	return 0;
}

bool custom_supports_weight(const void *, const cinder::MetalWeight &w)
{
	return w.n_planes == 3u &&
	       w.plane_layouts[0] == cinder::PlaneLayout::Tiled2D &&
	       w.plane_layouts[1] == cinder::PlaneLayout::InputVec &&
	       w.plane_layouts[2] == cinder::PlaneLayout::OutputVec &&
	       w.format_flags == 0x7u && w.format_meta[0] == 0xBEEFull;
}

bool custom_supports_expert(const void *, const cinder::MetalExpertWeight &w)
{
	return w.n_planes == 3u &&
	       w.plane_layouts[0] == cinder::PlaneLayout::Tiled2D &&
	       w.plane_layouts[1] == cinder::PlaneLayout::InputVec &&
	       w.plane_layouts[2] == cinder::PlaneLayout::OutputVec;
}

int custom_embed(const void *, id<MTLComputeCommandEncoder>, const cinder::MetalWeight &,
		 const int32_t *, id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t)
{
	return 0;
}

int custom_matmul(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>, size_t, uint32_t,
		  const cinder::MetalWeight &, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>,
		  cinder::MatmulPath)
{
	return 0;
}

int custom_moe_gu(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
		  const cinder::MetalExpertWeight &, const cinder::MetalExpertWeight &, bool,
		  id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t, uint32_t, uint32_t,
		  uint32_t, uint32_t)
{
	return 0;
}

int custom_moe_dn(const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
		  const cinder::MetalExpertWeight &, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>,
		  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
{
	return 0;
}

} /* namespace */

/* -------------------------------------------------------------------------- */
/* Live Metal parity: Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS                       */
/*                                                                            */
/* Oracle: the CPU quant handler (dequant_weight_row) followed by a double     */
/* precision product. The scalar / GEMV kernels accumulate in FP32; the        */
/* simdgroup_matrix and MPP kernels stage both operands through half.          */
/* -------------------------------------------------------------------------- */

namespace {

using namespace cinder;
namespace fs = std::filesystem;

#define REQUIRE_T(cond, sp, msg)                                                                   \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s: %s\n", __FILE__, __LINE__,         \
				     (sp).name, (msg));                                            \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

constexpr uint32_t kNoScale      = 0xFFFFFFFFu;
constexpr uint32_t kSentinelBits = 0x7FC0BEEFu;
constexpr uint32_t kSentinelTail = 64u;
constexpr float    kTargetRms    = 0.06f; /* RMS of the generated dequantized weights */

constexpr double kScalarMaxAbs = 1e-4;
constexpr double kScalarRelL2  = 1e-5;
constexpr double kMcRelL2      = 2e-3;
constexpr double kMcAtol       = 2e-2;
constexpr double kMcRtol       = 1e-2;
constexpr double kDecodeMaxAbs = 1e-6; /* embed_lookup: FP32 decode of the CPU handler's formulas */

struct QuantSpec {
	GgmlType    type;
	const char *name;
	uint32_t    scale_off[2]; /* byte offsets of the fp16 super-block scales (kNoScale: unused) */
};

const QuantSpec kLowBitSpecs[] = {
	{GgmlType::Q2_K,    "Q2_K",    {80u, 82u}},      /* d, dmin */
	{GgmlType::Q3_K,    "Q3_K",    {108u, kNoScale}},
	{GgmlType::IQ3_XXS, "IQ3_XXS", {0u, kNoScale}},
	{GgmlType::IQ3_S,   "IQ3_S",   {0u, kNoScale}},
	{GgmlType::IQ4_XS,  "IQ4_XS",  {0u, kNoScale}},
	{GgmlType::Q4_1,    "Q4_1",    {0u, 2u}},        /* d, m */
	{GgmlType::IQ2_XXS, "IQ2_XXS", {0u, kNoScale}},
	{GgmlType::IQ2_XS,  "IQ2_XS",  {0u, kNoScale}},
	{GgmlType::IQ1_S,   "IQ1_S",   {0u, kNoScale}},
	{GgmlType::IQ2_S,   "IQ2_S",   {0u, kNoScale}},
	{GgmlType::IQ1_M,   "IQ1_M",   {kNoScale, kNoScale}}, /* split d in scales[0..3] */
	{GgmlType::TQ1_0,   "TQ1_0",   {52u, kNoScale}},
	{GgmlType::TQ2_0,   "TQ2_0",   {64u, kNoScale}},
	{GgmlType::MXFP4,   "MXFP4",   {kNoScale, kNoScale}}, /* E8M0 at byte 0 */
};

struct Err {
	double max_abs    = 0.0;
	double rel_l2     = 0.0;
	bool   mc_elem_ok = true;
	bool   finite     = true;
};

Err compare(const float *got, const float *ref, size_t n)
{
	Err e;
	double num = 0.0, den = 0.0;
	for (size_t i = 0u; i < n; i++) {
		if (!std::isfinite(got[i])) {
			e.finite = false;
			continue;
		}
		const double r     = static_cast<double>(ref[i]);
		const double d     = static_cast<double>(got[i]) - r;
		const double d_abs = std::fabs(d);
		e.max_abs = std::max(e.max_abs, d_abs);
		if (d_abs > kMcAtol + kMcRtol * std::fabs(r))
			e.mc_elem_ok = false;
		num += d * d;
		den += r * r;
	}
	e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
	return e;
}

bool within(const Err &e, bool matrix_core)
{
	if (!e.finite)
		return false;
	return matrix_core ? (e.rel_l2 <= kMcRelL2 && e.mc_elem_ok)
			   : (e.max_abs <= kScalarMaxAbs && e.rel_l2 <= kScalarRelL2);
}

template <typename F>
bool gpu_run(id<MTLCommandQueue> queue, F &&encode, int *rc_out = nullptr)
{
	id<MTLCommandBuffer> cb          = [queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	const int rc = encode(enc);
	[enc endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (rc_out)
		*rc_out = rc;
	return rc == 0 && [cb status] == MTLCommandBufferStatusCompleted;
}

id<MTLBuffer> new_buf(id<MTLDevice> dev, const void *data, size_t bytes)
{
	return data ? [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]
		    : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

void fill_sentinel(id<MTLBuffer> buf)
{
	uint32_t *p    = static_cast<uint32_t *>([buf contents]);
	const size_t n = static_cast<size_t>([buf length]) / sizeof(uint32_t);
	for (size_t i = 0u; i < n; i++)
		p[i] = kSentinelBits;
}

bool is_sentinel(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u == kSentinelBits;
}

/* True when the first n floats were all written (finite) and every float after them is untouched. */
bool written_exactly(id<MTLBuffer> buf, size_t n)
{
	const float *p     = static_cast<const float *>([buf contents]);
	const size_t total = static_cast<size_t>([buf length]) / sizeof(float);
	for (size_t i = 0u; i < n; i++) {
		if (!std::isfinite(p[i]) || is_sentinel(p[i]))
			return false;
	}
	for (size_t i = n; i < total; i++) {
		if (!is_sentinel(p[i]))
			return false;
	}
	return true;
}

std::vector<float> random_floats(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> u(-scale, scale);
	std::vector<float> v(n);
	for (float &x : v)
		x = u(rng);
	return v;
}

double dot_ref(const float *a, const float *b, uint32_t n)
{
	double s = 0.0;
	for (uint32_t i = 0u; i < n; i++)
		s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
	return s;
}

float silu_ref(float v)
{
	return static_cast<float>(static_cast<double>(v) / (1.0 + std::exp(-static_cast<double>(v))));
}

float situ_ref(float g, float u, float beta, float lbeta)
{
	const double gate = static_cast<double>(beta) * std::tanh(static_cast<double>(g) / beta) /
			    (1.0 + std::exp(-static_cast<double>(g)));
	const double lin  = static_cast<double>(lbeta) * std::tanh(static_cast<double>(u) / lbeta);
	return static_cast<float>(gate * lin);
}

/* Host copy of a quantized matrix / expert stack plus its CPU-dequantized reference. */
struct HostQuant {
	const QuantSpec     *spec = nullptr;
	uint32_t             K = 0u, R = 0u, E = 1u;
	size_t               row_bytes = 0u;
	std::vector<uint8_t> bytes; /* [E][R][row_bytes] */
	std::vector<float>   dq;    /* [E][R][K] dequantized by the CPU handler */

	size_t expert_stride() const { return static_cast<size_t>(R) * row_bytes; }

	WeightBundle bundle(uint32_t expert) const
	{
		WeightBundle wb{};
		wb.format              = WeightFormat::GgmlBlock;
		wb.ggml_type           = spec->type;
		wb.n_planes            = 1u;
		wb.planes[0].data      = bytes.data() + static_cast<size_t>(expert) * expert_stride();
		wb.planes[0].nbytes    = expert_stride();
		wb.planes[0].row_bytes = static_cast<uint32_t>(row_bytes);
		wb.planes[0].dtype     = PlaneDtype::RawBlock;
		wb.planes[0].layout    = PlaneLayout::RowMajor;
		return wb;
	}

	void dequantize_all()
	{
		dq.assign(static_cast<size_t>(E) * R * K, 0.0f);
		for (uint32_t e = 0u; e < E; e++) {
			const WeightBundle wb = bundle(e);
			for (uint32_t r = 0u; r < R; r++)
				dequant_weight_row(wb, r, K, dq.data() + (static_cast<size_t>(e) * R + r) * K);
		}
	}

	/* Writes every super-block's fp16 scale fields: `base`, optionally jittered and sign-flipped. */
	void set_scales(float base, std::mt19937 &rng, bool jitter)
	{
		std::uniform_real_distribution<float> mag(0.5f, 1.5f);
		const size_t blk      = ggml_type_size(spec->type);
		const size_t n_blocks = bytes.size() / blk;
		if (spec->type == GgmlType::MXFP4) {
			for (size_t b = 0u; b < n_blocks; b++) {
				float v = base;
				if (jitter)
					v *= mag(rng);
				const float av = std::max(std::fabs(v), 1e-6f);
				int e = static_cast<int>(std::lround(std::log2(2.0f * av))) + 127;
				e = std::clamp(e, 110, 140);
				bytes[b * blk] = static_cast<uint8_t>(e);
			}
			return;
		}
		if (spec->type == GgmlType::IQ1_M) {
			for (size_t b = 0u; b < n_blocks; b++) {
				float v = base;
				if (jitter) {
					v *= mag(rng);
					if ((rng() & 3u) == 0u)
						v = -v;
				}
				const uint16_t d16 = f32_to_f16(v);
				uint8_t *scp = bytes.data() + b * blk + 48u;
				for (uint32_t i = 0u; i < 4u; i++) {
					uint16_t sw = static_cast<uint16_t>(scp[2u * i]) |
						      (static_cast<uint16_t>(scp[2u * i + 1u]) << 8);
					sw = static_cast<uint16_t>((sw & 0x0FFFu) |
								   (((d16 >> (4u * i)) & 0x000Fu) << 12));
					write_u16_le(scp + 2u * i, sw);
				}
			}
			return;
		}
		for (size_t b = 0u; b < n_blocks; b++) {
			for (const uint32_t off : spec->scale_off) {
				if (off == kNoScale)
					continue;
				float v = base;
				if (jitter) {
					v *= mag(rng);
					if ((rng() & 3u) == 0u)
						v = -v;
				}
				write_u16_le(bytes.data() + b * blk + off, f32_to_f16(v));
			}
		}
	}

	/* Random quant payloads (every code path of the format), scales calibrated to kTargetRms. */
	void init(const QuantSpec &sp, uint32_t k, uint32_t r, uint32_t experts, std::mt19937 &rng)
	{
		spec      = &sp;
		K         = k;
		R         = r;
		E         = experts;
		row_bytes = ggml_row_nbytes(sp.type, k);
		bytes.resize(static_cast<size_t>(E) * R * row_bytes);
		for (uint8_t &b : bytes)
			b = static_cast<uint8_t>(rng() & 0xFFu);
		set_scales(1.0f, rng, false);
		dequantize_all();
		double ss = 0.0;
		for (const float v : dq)
			ss += static_cast<double>(v) * static_cast<double>(v);
		const double rms = std::sqrt(ss / static_cast<double>(dq.size()));
		set_scales(kTargetRms / static_cast<float>(rms), rng, true);
		dequantize_all();
	}

	const float *row(uint32_t r, uint32_t e = 0u) const
	{
		return dq.data() + (static_cast<size_t>(e) * R + r) * K;
	}

	MetalWeight to_weight(id<MTLDevice> dev) const
	{
		MetalWeight w;
		w.format           = WeightFormat::GgmlBlock;
		w.type             = spec->type;
		w.n_planes         = 1u;
		w.K                = K;
		w.R                = R;
		w.row_bytes[0]     = static_cast<uint32_t>(row_bytes);
		w.plane_dtypes[0]  = PlaneDtype::RawBlock;
		w.plane_layouts[0] = PlaneLayout::RowMajor;
		w.plane_bytes[0]   = expert_stride();
		w.bufs[0]          = new_buf(dev, bytes.data(), expert_stride());
		return w;
	}

	/* Experts [first, first + count) as one expert stack. */
	MetalExpertWeight to_experts(id<MTLDevice> dev, uint32_t first, uint32_t count) const
	{
		MetalExpertWeight w;
		w.format           = WeightFormat::GgmlBlock;
		w.type             = spec->type;
		w.n_planes         = 1u;
		w.K                = K;
		w.R                = R;
		w.n_experts        = count;
		w.row_bytes[0]     = static_cast<uint32_t>(row_bytes);
		w.plane_dtypes[0]  = PlaneDtype::RawBlock;
		w.plane_layouts[0] = PlaneLayout::RowMajor;
		w.plane_bytes[0]   = expert_stride() * count;
		w.expert_stride[0] = expert_stride();
		w.bufs[0]          = new_buf(dev, bytes.data() + static_cast<size_t>(first) * expert_stride(),
					     expert_stride() * count);
		return w;
	}
};

struct ParityEnv {
	id<MTLDevice>             dev      = nil;
	id<MTLCommandQueue>       queue    = nil;
	const MetalQuantRegistry *reg      = nullptr;
	bool                      have_mpp = false;
};

/* y[t][r] = bias[r] + sum_k x[t][k] * w[r][k]  (w: R rows of K). */
std::vector<float> ref_matmul(const float *x, uint32_t n, const float *w, uint32_t R, uint32_t K,
			      const float *bias)
{
	std::vector<float> y(static_cast<size_t>(n) * R);
	for (uint32_t t = 0u; t < n; t++) {
		for (uint32_t r = 0u; r < R; r++) {
			const double v = dot_ref(x + static_cast<size_t>(t) * K, w + static_cast<size_t>(r) * K, K);
			y[static_cast<size_t>(t) * R + r] = static_cast<float>(v + (bias ? bias[r] : 0.0f));
		}
	}
	return y;
}

/* ---------------------------------- embed ---------------------------------- */

void test_embed(const ParityEnv &env, const QuantSpec &sp)
{
	std::mt19937 rng(0xE3B0u + static_cast<uint32_t>(sp.type));
	/* 10 super-blocks per row: more than the 8 simdgroups of a threadgroup, so each strides over blocks */
	const uint32_t K = 2560u, V = 48u, n = 24u;
	HostQuant h;
	h.init(sp, K, V, 1u, rng);
	MetalWeight w = h.to_weight(env.dev);
	REQUIRE_T(env.reg->supports_weight(w), sp, "embedding weight is supported");

	std::vector<int32_t> ids(n);
	for (int32_t &id : ids)
		id = static_cast<int32_t>(rng() % V);
	ids.front() = 0;
	ids.back()  = static_cast<int32_t>(V - 1u);
	std::vector<float> ref(static_cast<size_t>(n) * K);
	for (uint32_t t = 0u; t < n; t++)
		std::memcpy(ref.data() + static_cast<size_t>(t) * K, h.row(static_cast<uint32_t>(ids[t])),
			    K * sizeof(float));

	id<MTLBuffer> ids_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
	id<MTLBuffer> out     = new_buf(env.dev, nullptr, (ref.size() + kSentinelTail) * sizeof(float));
	for (int from_buffer = 0; from_buffer < 2; from_buffer++) {
		fill_sentinel(out);
		int rc = -1;
		const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
			return env.reg->encode_embed(enc, w, from_buffer ? nullptr : ids.data(),
						     from_buffer ? ids_buf : nil, out, n, K);
		}, &rc);
		REQUIRE_T(ok && rc == 0, sp, "embed_lookup completed");
		REQUIRE_T(written_exactly(out, ref.size()), sp, "embed_lookup wrote exactly its output rows");
		const Err e = compare(static_cast<const float *>([out contents]), ref.data(), ref.size());
		REQUIRE_T(e.finite && e.max_abs <= kDecodeMaxAbs, sp,
			  "embed_lookup matches the CPU dequantization");
	}
	[ids_buf release];
	[out release];
	w.release();
	std::printf("[PASS] low-bit GGML %-7s embed_lookup (inline + buffer token ids)\n", sp.name);
}

/*
 * IQ3_XXS / IQ3_S rows built so that every codebook entry (256 / 512 grid indices) and every
 * sign pattern (128 ksigns indices / 256 explicit sign bytes) is decoded: a wrong or missing
 * constant-table entry changes at least one embedded element by far more than the tolerance.
 */
void test_embed_codebook_sweep(const ParityEnv &env, const QuantSpec &sp)
{
	const uint32_t K = 256u, R = 16u;
	HostQuant h;
	h.spec      = &sp;
	h.K         = K;
	h.R         = R;
	h.E         = 1u;
	h.row_bytes = ggml_row_nbytes(sp.type, K);
	h.bytes.assign(static_cast<size_t>(R) * h.row_bytes, 0u);
	for (uint32_t r = 0u; r < R; r++) {
		uint8_t *blk = h.bytes.data() + static_cast<size_t>(r) * h.row_bytes;
		write_u16_le(blk, f32_to_f16(0.01f * (1.0f + 0.1f * static_cast<float>(r))));
		if (sp.type == GgmlType::IQ3_XXS) {
			for (uint32_t j = 0u; j < 64u; j++)
				blk[2u + j] = static_cast<uint8_t>((r * 64u + j) & 255u);
			for (uint32_t s = 0u; s < 8u; s++) {
				uint32_t aux = ((r + s) & 15u) << 28;
				for (uint32_t l = 0u; l < 4u; l++)
					aux |= ((r * 32u + s * 4u + l) & 127u) << (7u * l);
				for (uint32_t b = 0u; b < 4u; b++)
					blk[66u + 4u * s + b] = static_cast<uint8_t>(aux >> (8u * b));
			}
		} else {
			for (uint32_t j = 0u; j < 64u; j++) {
				const uint32_t idx9 = (r * 64u + j) & 511u;
				blk[2u + j] = static_cast<uint8_t>(idx9 & 255u);
				blk[66u + (j >> 3)] = static_cast<uint8_t>(blk[66u + (j >> 3)] |
									   ((idx9 >> 8) << (j & 7u)));
			}
			for (uint32_t j = 0u; j < 32u; j++)
				blk[74u + j] = static_cast<uint8_t>((r * 32u + j) & 255u);
			for (uint32_t i = 0u; i < 4u; i++)
				blk[106u + i] = static_cast<uint8_t>(((2u * r + i) & 15u) |
								     (((2u * r + i + 5u) & 15u) << 4));
		}
	}
	h.dequantize_all();

	MetalWeight w = h.to_weight(env.dev);
	REQUIRE_T(env.reg->supports_weight(w), sp, "codebook sweep weight is supported");
	int32_t ids[R];
	for (uint32_t r = 0u; r < R; r++)
		ids[r] = static_cast<int32_t>(r);
	id<MTLBuffer> out = new_buf(env.dev, nullptr, (static_cast<size_t>(R) * K + kSentinelTail) * sizeof(float));
	fill_sentinel(out);
	int rc = -1;
	const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
		return env.reg->encode_embed(enc, w, ids, nil, out, R, K);
	}, &rc);
	REQUIRE_T(ok && rc == 0, sp, "codebook sweep embed completed");
	REQUIRE_T(written_exactly(out, static_cast<size_t>(R) * K), sp, "codebook sweep wrote exact bounds");
	const Err e = compare(static_cast<const float *>([out contents]), h.dq.data(), h.dq.size());
	REQUIRE_T(e.finite && e.max_abs <= kDecodeMaxAbs, sp,
		  "every codebook / sign entry decodes like the CPU handler");
	[out release];
	w.release();
	std::printf("[PASS] low-bit GGML %-7s embed_lookup (full codebook + sign sweep)\n", sp.name);
}

/* ------------------------- dense GEMV / GEMM parity ------------------------- */

void test_dense(const ParityEnv &env, const QuantSpec &sp)
{
	struct Shape { uint32_t K, R; };
	std::vector<Shape> shapes = {{256u, 70u}, {512u, 131u}, {768u, 195u}};
	if (ggml_block_size(sp.type) == 32u)
		shapes.push_back({160u, 70u}); /* nb = 5: exercises < 4-block tail loops */
	struct Run { uint32_t n; MatmulPath path; bool mc; };
	std::vector<Run> runs = {
		{ 1u, MatmulPath::Auto,   false}, /* GEMV */
		{ 5u, MatmulPath::Auto,   false}, /* scalar 4-token tiles with a 1-token tail */
		{ 7u, MatmulPath::Scalar, false},
		{16u, MatmulPath::Scalar, false}, /* explicit Scalar above kWmmaMinTokens */
		{ 8u, MatmulPath::Wmma,   true }, /* simdgroup_matrix: partial M tile */
		{32u, MatmulPath::Wmma,   true }, /* exact M tile */
		{65u, MatmulPath::Wmma,   true }, /* multi-tile + tail */
		{65u, MatmulPath::Auto,   true },
	};
	if (env.have_mpp) {
		runs.push_back({  8u, MatmulPath::Mpp, true});
		runs.push_back({ 64u, MatmulPath::Mpp, true});
		runs.push_back({129u, MatmulPath::Mpp, true});
	}

	std::mt19937 rng(0xD3E5u + static_cast<uint32_t>(sp.type));
	id<MTLBuffer> dummy = new_buf(env.dev, nullptr, 64u);
	double worst_scalar = 0.0, worst_mc = 0.0;
	for (const Shape &sh : shapes) {
		HostQuant h;
		h.init(sp, sh.K, sh.R, 1u, rng);
		MetalWeight w = h.to_weight(env.dev);
		REQUIRE_T(env.reg->supports_weight(w), sp, "dense weight is supported");

		const uint32_t max_tok = env.have_mpp ? 129u : 65u;
		const std::vector<float> x    = random_floats(rng, static_cast<size_t>(max_tok + 2u) * sh.K, 1.0f);
		const std::vector<float> bias = random_floats(rng, sh.R, 1.0f);
		id<MTLBuffer> x_buf = new_buf(env.dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> b_buf = new_buf(env.dev, bias.data(), bias.size() * sizeof(float));
		id<MTLBuffer> y_buf = new_buf(env.dev, nullptr,
					      (static_cast<size_t>(max_tok) * sh.R + kSentinelTail) * sizeof(float));
		for (const Run &run : runs) {
			for (int with_bias = 0; with_bias < 2; with_bias++) {
				const uint32_t x_row0 = with_bias ? 1u : 0u; /* non-zero x_byte_offset */
				const size_t n_out    = static_cast<size_t>(run.n) * sh.R;
				fill_sentinel(y_buf);
				int rc = -1;
				const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
					return env.reg->encode_matmul(enc, x_buf,
								      static_cast<size_t>(x_row0) * sh.K * sizeof(float),
								      run.n, w, with_bias ? b_buf : nil, dummy,
								      y_buf, run.path);
				}, &rc);
				REQUIRE_T(ok && rc == 0, sp, "matmul completed");
				REQUIRE_T(written_exactly(y_buf, n_out), sp, "matmul wrote exactly its output bounds");
				const std::vector<float> ref = ref_matmul(x.data() + static_cast<size_t>(x_row0) * sh.K, run.n,
									  h.dq.data(), sh.R, sh.K,
									  with_bias ? bias.data() : nullptr);
				const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(), n_out);
				double &worst = run.mc ? worst_mc : worst_scalar;
				worst = std::max(worst, e.max_abs);
				if (!within(e, run.mc))
					std::fprintf(stderr, "  %s dense K=%u R=%u n=%u path=%s bias=%d: max_abs=%.3e rel_l2=%.3e\n",
						     sp.name, sh.K, sh.R, run.n, matmul_path_name(run.path), with_bias,
						     e.max_abs, e.rel_l2);
				REQUIRE_T(within(e, run.mc), sp, "matmul matches the CPU dequantization");
			}
		}
		[x_buf release];
		[b_buf release];
		[y_buf release];
		w.release();
	}
	[dummy release];
	std::printf("[PASS] low-bit GGML %-7s dense GEMV/GEMM (scalar, MMA%s, Auto; scalar=%.3e, mc=%.3e)\n",
		    sp.name, env.have_mpp ? ", MPP" : "", worst_scalar, worst_mc);
}

/* ------------------------------- MoE decode ------------------------------- */

void test_moe_decode(const ParityEnv &env, const QuantSpec &sp)
{
	std::mt19937 rng(0xDEC0u + static_cast<uint32_t>(sp.type));
	const uint32_t K = 512u, DFF = 256u, E = 4u, exp_start = 1u, exp_end = 3u;
	const uint32_t n_tokens = 3u, top_k = 2u, n_local = exp_end - exp_start;
	const float beta = 4.0f, lbeta = 25.0f;
	/* Token 0: {0 (remote), 1}; token 1: {2, 1}; token 2: {0, 3} (nothing local). */
	const std::vector<int32_t> ids = {0, 1, 2, 1, 0, 3};
	const std::vector<float>   wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};
	const std::vector<float>   x   = random_floats(rng, static_cast<size_t>(n_tokens) * K, 1.0f);
	std::vector<float> gscale(E);
	for (float &s : gscale)
		s = 0.7f + 0.6f * static_cast<float>(rng() & 255u) / 255.0f;

	HostQuant hg, hu, hgu, hd;
	hg.init(sp, K, DFF, E, rng);
	hu.init(sp, K, DFF, E, rng);
	hgu.init(sp, K, 2u * DFF, E, rng);
	hd.init(sp, DFF, K, E, rng);
	MetalExpertWeight mg   = hg.to_experts(env.dev, exp_start, n_local);
	MetalExpertWeight mu   = hu.to_experts(env.dev, exp_start, n_local);
	MetalExpertWeight mgu  = hgu.to_experts(env.dev, exp_start, n_local);
	MetalExpertWeight md   = hd.to_experts(env.dev, exp_start, n_local);
	MetalExpertWeight none{};
	REQUIRE_T(env.reg->supports_expert_weight(mg) && env.reg->supports_expert_weight(mgu) &&
		  env.reg->supports_expert_weight(md), sp, "MoE decode expert weights are supported");

	id<MTLBuffer> x_buf   = new_buf(env.dev, x.data(), x.size() * sizeof(float));
	id<MTLBuffer> eid_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
	id<MTLBuffer> ew_buf  = new_buf(env.dev, wts.data(), wts.size() * sizeof(float));
	id<MTLBuffer> gs_buf  = new_buf(env.dev, gscale.data(), gscale.size() * sizeof(float));
	const size_t n_act = static_cast<size_t>(n_tokens) * top_k * DFF;
	const size_t n_out = static_cast<size_t>(n_tokens) * K;
	id<MTLBuffer> act_buf = new_buf(env.dev, nullptr, (n_act + kSentinelTail) * sizeof(float));
	id<MTLBuffer> out_buf = new_buf(env.dev, nullptr, (n_out + kSentinelTail) * sizeof(float));

	enum Mode { kSeparate, kFused, kSitu };
	const char *const mode_names[] = {"separate SwiGLU", "fused SwiGLU", "fused SiTU"};
	for (const Mode mode : {kSeparate, kFused, kSitu}) {
		std::memset([act_buf contents], 0, [act_buf length]);
		fill_sentinel(out_buf);
		int rc1 = -1, rc2 = -1;
		const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
			if (mode == kSitu) {
				rc1 = env.reg->encode_moe_gate_up_situ(enc, x_buf, mgu, gs_buf, eid_buf, act_buf,
								       n_tokens, top_k, K, DFF, exp_start, exp_end,
								       beta, lbeta);
			} else {
				rc1 = env.reg->encode_moe_gate_up(enc, x_buf, mode == kFused ? mgu : mg,
								  mode == kFused ? none : mu, mode == kFused,
								  eid_buf, act_buf, n_tokens, top_k, K, DFF,
								  exp_start, exp_end);
			}
			rc2 = env.reg->encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf, n_tokens,
						       top_k, DFF, K, exp_start, exp_end);
			return (rc1 == 0 && rc2 == 0) ? 0 : -1;
		});
		REQUIRE_T(ok && rc1 == 0 && rc2 == 0, sp, "MoE decode completed");
		REQUIRE_T(written_exactly(out_buf, n_out), sp, "moe_down wrote exact bounds (zeroing remote tokens)");
		const float *got_act = static_cast<const float *>([act_buf contents]);
		for (size_t i = n_act; i < n_act + kSentinelTail; i++)
			REQUIRE_T(got_act[i] == 0.0f, sp, "moe_gate_up wrote past its bounds");

		std::vector<float> ref_act(n_act, 0.0f), ref_out(n_out, 0.0f);
		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const int32_t eid = ids[tk];
			if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
				continue;
			const uint32_t e  = static_cast<uint32_t>(eid);
			const float *xt   = x.data() + static_cast<size_t>(tk / top_k) * K;
			float *act        = ref_act.data() + static_cast<size_t>(tk) * DFF;
			for (uint32_t r = 0u; r < DFF; r++) {
				const HostQuant &gsrc = (mode == kSeparate) ? hg : hgu;
				const float *urow     = (mode == kSeparate) ? hu.row(r, e) : hgu.row(DFF + r, e);
				const float g = static_cast<float>(dot_ref(gsrc.row(r, e), xt, K));
				const float u = static_cast<float>(dot_ref(urow, xt, K));
				act[r] = (mode == kSitu) ? situ_ref(g * gscale[e], u * gscale[e], beta, lbeta)
							 : silu_ref(g) * u;
			}
			for (uint32_t r = 0u; r < K; r++)
				ref_out[static_cast<size_t>(tk / top_k) * K + r] +=
					wts[tk] * static_cast<float>(dot_ref(hd.row(r, e), act, DFF));
		}
		const Err ea = compare(got_act, ref_act.data(), n_act);
		const Err eo = compare(static_cast<const float *>([out_buf contents]), ref_out.data(), n_out);
		if (!within(ea, false) || !within(eo, false))
			std::fprintf(stderr, "  %s MoE decode %s: act(%.3e/%.3e) out(%.3e/%.3e)\n", sp.name,
				     mode_names[mode], ea.max_abs, ea.rel_l2, eo.max_abs, eo.rel_l2);
		REQUIRE_T(within(ea, false), sp, "moe_gate_up activations match the CPU dequantization");
		REQUIRE_T(within(eo, false), sp, "moe_down_weighted_reduce matches the CPU dequantization");
	}
	[x_buf release];
	[eid_buf release];
	[ew_buf release];
	[gs_buf release];
	[act_buf release];
	[out_buf release];
	mg.release();
	mu.release();
	mgu.release();
	md.release();
	std::printf("[PASS] low-bit GGML %-7s MoE decode (separate + fused SwiGLU, SiTU, weighted down reduce)\n",
		    sp.name);
}

/*
 * Gate and up experts of different quant types take the generic per-token kernel, whose type
 * switch must know every low-bit format as gate and as up: a cyclic pairing covers each of the
 * five types in both roles.
 */
void test_moe_mixed_types(const ParityEnv &env)
{
	const uint32_t K = 512u, DFF = 128u, E = 3u, n_tokens = 2u, top_k = 2u;
	const std::vector<int32_t> ids = {0, 2, 1, 2};
	const size_t n_specs = sizeof(kLowBitSpecs) / sizeof(kLowBitSpecs[0]);
	std::mt19937 rng(0x41F0u);
	const std::vector<float> x = random_floats(rng, static_cast<size_t>(n_tokens) * K, 1.0f);
	id<MTLBuffer> x_buf   = new_buf(env.dev, x.data(), x.size() * sizeof(float));
	id<MTLBuffer> eid_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
	const size_t n_act    = static_cast<size_t>(n_tokens) * top_k * DFF;
	id<MTLBuffer> act_buf = new_buf(env.dev, nullptr, (n_act + kSentinelTail) * sizeof(float));
	for (size_t i = 0u; i < n_specs; i++) {
		const QuantSpec &gs = kLowBitSpecs[i];
		const QuantSpec &us = kLowBitSpecs[(i + 1u) % n_specs];
		HostQuant hg, hu;
		hg.init(gs, K, DFF, E, rng);
		hu.init(us, K, DFF, E, rng);
		MetalExpertWeight mg = hg.to_experts(env.dev, 0u, E);
		MetalExpertWeight mu = hu.to_experts(env.dev, 0u, E);
		REQUIRE_T(env.reg->supports_expert_weight(mg) && env.reg->supports_expert_weight(mu), gs,
			  "mixed-type expert weights are supported");
		std::memset([act_buf contents], 0, [act_buf length]);
		int rc = -1;
		const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
			return env.reg->encode_moe_gate_up(enc, x_buf, mg, mu, false, eid_buf, act_buf, n_tokens,
							   top_k, K, DFF, 0u, E);
		}, &rc);
		REQUIRE_T(ok && rc == 0, gs, "mixed-type MoE gate/up completed");
		std::vector<float> ref_act(n_act, 0.0f);
		for (uint32_t tk = 0u; tk < n_tokens * top_k; tk++) {
			const uint32_t e = static_cast<uint32_t>(ids[tk]);
			const float *xt  = x.data() + static_cast<size_t>(tk / top_k) * K;
			for (uint32_t r = 0u; r < DFF; r++) {
				const float g = static_cast<float>(dot_ref(hg.row(r, e), xt, K));
				const float u = static_cast<float>(dot_ref(hu.row(r, e), xt, K));
				ref_act[static_cast<size_t>(tk) * DFF + r] = silu_ref(g) * u;
			}
		}
		const float *got_act = static_cast<const float *>([act_buf contents]);
		const Err ea = compare(got_act, ref_act.data(), n_act);
		if (!within(ea, false))
			std::fprintf(stderr, "  gate %s + up %s: act(%.3e/%.3e)\n", gs.name, us.name, ea.max_abs,
				     ea.rel_l2);
		REQUIRE_T(within(ea, false), gs, "mixed gate/up activations match the CPU dequantization");
		mg.release();
		mu.release();
		std::printf("[PASS] low-bit GGML mixed MoE gate %-7s + up %-7s (generic per-token kernel)\n",
			    gs.name, us.name);
	}
	[x_buf release];
	[eid_buf release];
	[act_buf release];
}

/* ----------------------- token-grouped MoE prefill GEMMs ----------------------- */

struct GroupedPath {
	MatmulPath path;
	uint32_t   tile_m;
};

std::vector<GroupedPath> grouped_paths(bool have_mpp)
{
	std::vector<GroupedPath> paths = {{MatmulPath::Wmma, METAL_MATMUL_BM_MMA}};
	if (have_mpp)
		paths.push_back({MatmulPath::Mpp, METAL_MATMUL_BM_MPP});
	return paths;
}

/* Gate/up GEMMs of the grouped prefill: separate + fused SwiGLU and fused SiTU. */
void test_moe_grouped_gate_up(const ParityEnv &env, const QuantSpec &sp)
{
	struct Shape { uint32_t K, d_ff; };
	const Shape shapes[] = {{512u, 256u}, {256u, 100u}}; /* second: d_ff not a multiple of 64 */
	const uint32_t E = 6u, exp_start = 1u, exp_end = 4u, n_tokens = 240u, top_k = 2u;
	const uint32_t n_local = exp_end - exp_start;
	const float beta = 4.0f, lbeta = 25.0f;
	std::mt19937 rng(0x6A00u + static_cast<uint32_t>(sp.type));
	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	for (int32_t &id : ids)
		id = static_cast<int32_t>(rng() % E);
	std::vector<float> gscale(E);
	for (float &s : gscale)
		s = 0.7f + 0.6f * static_cast<float>(rng() & 255u) / 255.0f;
	id<MTLBuffer> gs_buf = new_buf(env.dev, gscale.data(), gscale.size() * sizeof(float));

	MoeGroupCpuResult g0;
	REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end, METAL_MATMUL_BM_MMA, g0) == 0,
		  sp, "host grouping oracle");
	const uint32_t rows = g0.total_routed;

	double worst = 0.0;
	for (const Shape &sh : shapes) {
		const std::vector<float> x = random_floats(rng, static_cast<size_t>(n_tokens) * sh.K, 1.0f);
		std::vector<float> sx(static_cast<size_t>(rows) * sh.K);
		for (uint32_t i = 0u; i < rows; i++)
			std::memcpy(sx.data() + static_cast<size_t>(i) * sh.K,
				    x.data() + static_cast<size_t>(g0.sorted_tok_idx[i]) * sh.K, sh.K * sizeof(float));
		HostQuant hg, hu, hgu;
		hg.init(sp, sh.K, sh.d_ff, E, rng);
		hu.init(sp, sh.K, sh.d_ff, E, rng);
		hgu.init(sp, sh.K, 2u * sh.d_ff, E, rng);
		MetalExpertWeight mg  = hg.to_experts(env.dev, exp_start, n_local);
		MetalExpertWeight mu  = hu.to_experts(env.dev, exp_start, n_local);
		MetalExpertWeight mgu = hgu.to_experts(env.dev, exp_start, n_local);
		MetalExpertWeight none{};
		REQUIRE_T(env.reg->supports_expert_weight(mg) && env.reg->supports_expert_weight(mgu), sp,
			  "grouped gate/up expert weights are supported");

		enum Mode { kSeparate, kFused, kSitu };
		const char *const mode_names[] = {"separate SwiGLU", "fused SwiGLU", "fused SiTU"};
		for (const Mode mode : {kSeparate, kFused, kSitu}) {
			const size_t n_act = static_cast<size_t>(rows) * sh.d_ff;
			std::vector<float> ref(n_act);
			for (uint32_t le = 0u; le < n_local; le++) {
				const uint32_t e = exp_start + le;
				for (uint32_t i = g0.expert_offsets[le]; i < g0.expert_offsets[le + 1u]; i++) {
					const float *xi = sx.data() + static_cast<size_t>(i) * sh.K;
					for (uint32_t c = 0u; c < sh.d_ff; c++) {
						const float *grow = (mode == kSeparate) ? hg.row(c, e) : hgu.row(c, e);
						const float *urow = (mode == kSeparate) ? hu.row(c, e) : hgu.row(sh.d_ff + c, e);
						const float g = static_cast<float>(dot_ref(grow, xi, sh.K));
						const float u = static_cast<float>(dot_ref(urow, xi, sh.K));
						ref[static_cast<size_t>(i) * sh.d_ff + c] =
							(mode == kSitu) ? situ_ref(g * gscale[e], u * gscale[e], beta, lbeta)
									: silu_ref(g) * u;
					}
				}
			}
			for (const GroupedPath &gp : grouped_paths(env.have_mpp)) {
				MoeGroupCpuResult g;
				REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end, gp.tile_m, g) == 0,
					  sp, "host grouping oracle");
				REQUIRE_T(g.tile_map.size() > n_local, sp, "multi-tile experts are exercised");
				std::vector<MetalMoeTileDesc> tiles(g.tile_map.size());
				std::memcpy(tiles.data(), g.tile_map.data(), tiles.size() * sizeof(MetalMoeTileDesc));
				MetalMoeIndirectArgs ia{};
				ia.gate_up[0] = (sh.d_ff + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
				ia.gate_up[1] = static_cast<uint32_t>(tiles.size());
				ia.gate_up[2] = 1u;
				id<MTLBuffer> sx_buf  = new_buf(env.dev, sx.data(), sx.size() * sizeof(float));
				id<MTLBuffer> tm_buf  = new_buf(env.dev, tiles.data(), tiles.size() * sizeof(MetalMoeTileDesc));
				id<MTLBuffer> ia_buf  = new_buf(env.dev, &ia, sizeof(ia));
				id<MTLBuffer> act_buf = new_buf(env.dev, nullptr, (n_act + kSentinelTail) * sizeof(float));
				fill_sentinel(act_buf);
				int rc_scalar = 0, rc = -1;
				const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
					if (mode == kSitu)
						rc = env.reg->encode_moe_grouped_gate_up_situ(enc, sx_buf, mgu, gs_buf, tm_buf,
											     ia_buf, act_buf, sh.K, sh.d_ff,
											     exp_start, beta, lbeta, gp.path);
					else
						rc = env.reg->encode_moe_grouped_gate_up(enc, sx_buf,
											 mode == kFused ? mgu : mg,
											 mode == kFused ? none : mu,
											 mode == kFused, tm_buf, ia_buf, act_buf,
											 sh.K, sh.d_ff, gp.path);
					return rc;
				}, &rc_scalar);
				REQUIRE_T(ok && rc == 0, sp, "grouped gate/up completed");
				REQUIRE_T(written_exactly(act_buf, n_act), sp, "grouped gate/up wrote exact bounds");
				const Err e = compare(static_cast<const float *>([act_buf contents]), ref.data(), n_act);
				worst = std::max(worst, e.max_abs);
				if (!within(e, true))
					std::fprintf(stderr, "  %s grouped %s %s K=%u d_ff=%u: max_abs=%.3e rel_l2=%.3e\n", sp.name,
						     matmul_path_name(gp.path), mode_names[mode], sh.K, sh.d_ff, e.max_abs,
						     e.rel_l2);
				REQUIRE_T(within(e, true), sp, "grouped gate/up matches the CPU dequantization");
				[sx_buf release];
				[tm_buf release];
				[ia_buf release];
				[act_buf release];
			}
		}
		mg.release();
		mu.release();
		mgu.release();
	}
	[gs_buf release];
	std::printf("[PASS] low-bit GGML %-7s grouped MoE gate/up (SwiGLU separate + fused, SiTU; MMA%s; worst=%.3e)\n",
		    sp.name, env.have_mpp ? " + MPP" : "", worst);
}

/* Down GEMM of the grouped prefill (unweighted per-row output). */
void test_moe_grouped_down(const ParityEnv &env, const QuantSpec &sp)
{
	struct Shape { uint32_t K, R; };
	const Shape shapes[] = {{256u, 512u}, {512u, 131u}}; /* second: R not a multiple of 64 */
	const uint32_t E = 6u, exp_start = 1u, exp_end = 4u, n_tokens = 240u, top_k = 2u;
	const uint32_t n_local = exp_end - exp_start;
	std::mt19937 rng(0x6D00u + static_cast<uint32_t>(sp.type));
	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	for (int32_t &id : ids)
		id = static_cast<int32_t>(rng() % E);
	MoeGroupCpuResult g0;
	REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end, METAL_MATMUL_BM_MMA, g0) == 0,
		  sp, "host grouping oracle");
	const uint32_t rows = g0.total_routed;

	double worst = 0.0;
	for (const Shape &sh : shapes) {
		HostQuant hd;
		hd.init(sp, sh.K, sh.R, E, rng);
		MetalExpertWeight md = hd.to_experts(env.dev, exp_start, n_local);
		REQUIRE_T(env.reg->supports_expert_weight(md), sp, "grouped down expert weights are supported");
		const std::vector<float> act = random_floats(rng, static_cast<size_t>(rows) * sh.K, 1.0f);
		const size_t n_out = static_cast<size_t>(rows) * sh.R;
		std::vector<float> ref(n_out);
		for (uint32_t le = 0u; le < n_local; le++) {
			for (uint32_t i = g0.expert_offsets[le]; i < g0.expert_offsets[le + 1u]; i++)
				for (uint32_t r = 0u; r < sh.R; r++)
					ref[static_cast<size_t>(i) * sh.R + r] = static_cast<float>(
						dot_ref(hd.row(r, exp_start + le), act.data() + static_cast<size_t>(i) * sh.K, sh.K));
		}
		for (const GroupedPath &gp : grouped_paths(env.have_mpp)) {
			MoeGroupCpuResult g;
			REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end, gp.tile_m, g) == 0,
				  sp, "host grouping oracle");
			REQUIRE_T(g.tile_map.size() > n_local, sp, "multi-tile experts are exercised");
			std::vector<MetalMoeTileDesc> tiles(g.tile_map.size());
			std::memcpy(tiles.data(), g.tile_map.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			MetalMoeIndirectArgs ia{};
			ia.down[0] = (sh.R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
			ia.down[1] = static_cast<uint32_t>(tiles.size());
			ia.down[2] = 1u;
			id<MTLBuffer> act_buf = new_buf(env.dev, act.data(), act.size() * sizeof(float));
			id<MTLBuffer> tm_buf  = new_buf(env.dev, tiles.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			id<MTLBuffer> ia_buf  = new_buf(env.dev, &ia, sizeof(ia));
			id<MTLBuffer> out_buf = new_buf(env.dev, nullptr, (n_out + kSentinelTail) * sizeof(float));
			fill_sentinel(out_buf);
			int rc = -1;
			const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
				return env.reg->encode_moe_grouped_down(enc, act_buf, md, tm_buf, ia_buf, out_buf, sh.K,
									sh.R, gp.path);
			}, &rc);
			REQUIRE_T(ok && rc == 0, sp, "grouped down completed");
			REQUIRE_T(written_exactly(out_buf, n_out), sp, "grouped down wrote exact bounds");
			const Err e = compare(static_cast<const float *>([out_buf contents]), ref.data(), n_out);
			worst = std::max(worst, e.max_abs);
			if (!within(e, true))
				std::fprintf(stderr, "  %s grouped down %s K=%u R=%u: max_abs=%.3e rel_l2=%.3e\n", sp.name,
					     matmul_path_name(gp.path), sh.K, sh.R, e.max_abs, e.rel_l2);
			REQUIRE_T(within(e, true), sp, "grouped down matches the CPU dequantization");
			[act_buf release];
			[tm_buf release];
			[ia_buf release];
			[out_buf release];
		}
		md.release();
	}
	std::printf("[PASS] low-bit GGML %-7s grouped MoE down (MMA%s; worst=%.3e)\n", sp.name,
		    env.have_mpp ? " + MPP" : "", worst);
}

MetalWeight attach_global_scale_2d(id<MTLDevice> dev, MetalWeight w, float gs)
{
	w.format_flags       = kGgmlFlagHasGlobalScale;
	w.n_planes           = 2u;
	w.plane_dtypes[1]    = PlaneDtype::F32;
	w.plane_layouts[1]   = PlaneLayout::InputVec;
	w.row_bytes[1]       = 0u;
	w.plane_bytes[1]     = sizeof(float);
	w.tile_row_phase[1]  = 0u;
	w.bufs[1]            = new_buf(dev, &gs, sizeof(float));
	return w;
}

MetalExpertWeight attach_global_scale_3d(id<MTLDevice> dev,
					 MetalExpertWeight w,
					 const float *scales,
					 bool per_expert)
{
	w.format_flags     = kGgmlFlagHasGlobalScale;
	w.n_planes         = 2u;
	w.plane_dtypes[1]  = PlaneDtype::F32;
	w.plane_layouts[1] = PlaneLayout::InputVec;
	w.row_bytes[1]     = 0u;
	w.expert_stride[1] = per_expert ? sizeof(float) : 0u;
	w.plane_bytes[1]   = per_expert ? static_cast<size_t>(w.n_experts) * sizeof(float) : sizeof(float);
	w.bufs[1]          = (w.n_experts > 0u) ? new_buf(dev, scales, w.plane_bytes[1]) : nil;
	return w;
}

void test_global_scale_parity(const ParityEnv &env)
{
	const QuantSpec &sp_blk = kLowBitSpecs[5];  /* Q4_1 */
	const QuantSpec &sp_sup = kLowBitSpecs[10]; /* IQ1_M */
	const QuantSpec &sp_mx  = kLowBitSpecs[13]; /* MXFP4 */
	std::mt19937 rng(0x65CA1E01u);

	/* 1. embed_lookup with 2-plane global scale */
	{
		const uint32_t K = 512u, V = 16u, n = 8u;
		const float gs = 1.25e-4f;
		HostQuant h;
		h.init(sp_blk, K, V, 1u, rng);
		MetalWeight w = attach_global_scale_2d(env.dev, h.to_weight(env.dev), gs);
		REQUIRE_T(env.reg->supports_weight(w), sp_blk, "2-plane embed weight is supported");
		std::vector<int32_t> ids = {0, 3, 7, 15, 2, 9, 11, 1};
		std::vector<float> ref(static_cast<size_t>(n) * K);
		for (uint32_t t = 0u; t < n; t++) {
			const float *row = h.row(static_cast<uint32_t>(ids[t]));
			for (uint32_t k = 0u; k < K; k++)
				ref[static_cast<size_t>(t) * K + k] = row[k] * gs;
		}
		id<MTLBuffer> ids_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
		id<MTLBuffer> out     = new_buf(env.dev, nullptr, (ref.size() + kSentinelTail) * sizeof(float));
		fill_sentinel(out);
		int rc = -1;
		const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
			return env.reg->encode_embed(enc, w, nullptr, ids_buf, out, n, K);
		}, &rc);
		REQUIRE_T(ok && rc == 0, sp_blk, "2-plane embed_lookup completed");
		REQUIRE_T(written_exactly(out, ref.size()), sp_blk, "2-plane embed_lookup bounds");
		const Err e = compare(static_cast<const float *>([out contents]), ref.data(), ref.size());
		REQUIRE_T(e.finite && e.max_abs <= kDecodeMaxAbs, sp_blk, "2-plane embed_lookup matches CPU");
		[ids_buf release];
		[out release];
		w.release();
	}

	/* 2. Dense GEMV/GEMM (Scalar, MMA, MPP) with small global scale (1e-5f, would underflow half if pre-scaled) + unscaled bias */
	id<MTLBuffer> dummy = new_buf(env.dev, nullptr, 64u);
	for (const QuantSpec *sp : {&sp_blk, &sp_sup, &sp_mx}) {
		const uint32_t K = 512u, R = 131u;
		const float gs = 1.5e-5f;
		HostQuant h;
		h.init(*sp, K, R, 1u, rng);
		MetalWeight w = attach_global_scale_2d(env.dev, h.to_weight(env.dev), gs);
		REQUIRE_T(env.reg->supports_weight(w), *sp, "2-plane dense weight is supported");

		std::vector<float> scaled_dq(h.dq.size());
		for (size_t i = 0u; i < scaled_dq.size(); i++)
			scaled_dq[i] = h.dq[i] * gs;

		const uint32_t max_tok = env.have_mpp ? 65u : 33u;
		const std::vector<float> x    = random_floats(rng, static_cast<size_t>(max_tok) * K, 1.0f);
		const std::vector<float> bias = random_floats(rng, R, 0.25f);
		id<MTLBuffer> x_buf = new_buf(env.dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> b_buf = new_buf(env.dev, bias.data(), bias.size() * sizeof(float));
		id<MTLBuffer> y_buf = new_buf(env.dev, nullptr, (static_cast<size_t>(max_tok) * R + kSentinelTail) * sizeof(float));

		struct GsRun { uint32_t n; MatmulPath path; bool mc; };
		std::vector<GsRun> runs = {
			{ 1u, MatmulPath::Scalar, false},
			{ 5u, MatmulPath::Scalar, false},
			{ 8u, MatmulPath::Wmma,   true },
			{32u, MatmulPath::Wmma,   true },
		};
		if (env.have_mpp) {
			runs.push_back({ 8u, MatmulPath::Mpp, true});
			runs.push_back({65u, MatmulPath::Mpp, true});
		}
		for (const GsRun &run : runs) {
			for (int with_bias = 0; with_bias < 2; with_bias++) {
				const size_t n_out = static_cast<size_t>(run.n) * R;
				fill_sentinel(y_buf);
				int rc = -1;
				const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
					return env.reg->encode_matmul(enc, x_buf, 0u, run.n, w,
								      with_bias ? b_buf : nil, dummy, y_buf, run.path);
				}, &rc);
				REQUIRE_T(ok && rc == 0, *sp, "2-plane matmul completed");
				REQUIRE_T(written_exactly(y_buf, n_out), *sp, "2-plane matmul bounds");
				const std::vector<float> ref = ref_matmul(x.data(), run.n, scaled_dq.data(), R, K,
									  with_bias ? bias.data() : nullptr);
				const Err e = compare(static_cast<const float *>([y_buf contents]), ref.data(), n_out);
				if (!within(e, run.mc))
					std::fprintf(stderr, "  2-plane %s n=%u path=%s bias=%d: max_abs=%.3e rel_l2=%.3e\n",
						     sp->name, run.n, matmul_path_name(run.path), with_bias, e.max_abs, e.rel_l2);
				REQUIRE_T(within(e, run.mc), *sp, "2-plane matmul matches CPU");
			}
		}
		[x_buf release];
		[b_buf release];
		[y_buf release];
		w.release();
	}
	[dummy release];

	/* 3. MoE decode + grouped prefill with shared & per-expert 2-plane global scale */
	{
		const uint32_t K = 256u, DFF = 128u, E = 5u, exp_start = 1u, exp_end = 4u;
		const uint32_t n_local = exp_end - exp_start;
		const uint32_t n_tokens = 160u, top_k = 2u;
		const float beta = 4.0f, lbeta = 25.0f;

		std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
		std::vector<float>   wts(static_cast<size_t>(n_tokens) * top_k);
		for (size_t i = 0u; i < ids.size(); i++) {
			ids[i] = static_cast<int32_t>((i * 3u + 1u) % E);
			wts[i] = 0.25f + 0.5f * static_cast<float>(rng() & 255u) / 255.0f;
		}
		const std::vector<float> x = random_floats(rng, static_cast<size_t>(n_tokens) * K, 1.0f);
		std::vector<float> situ_scale(E);
		for (float &s : situ_scale)
			s = 0.8f + 0.4f * static_cast<float>(rng() & 255u) / 255.0f;

		const float g_scales[E]  = {1.1e-4f, 2.3e-4f, 3.7e-4f, 1.9e-4f, 2.9e-4f}; /* per-expert */
		const float u_scale_shared = 4.1e-4f;                                        /* shared */
		const float gu_scales[E] = {3.0e-4f, 1.7e-4f, 4.5e-4f, 2.8e-4f, 1.3e-4f}; /* per-expert */
		const float d_scales[E]  = {2.2e-4f, 3.1e-4f, 1.6e-4f, 4.4e-4f, 2.7e-4f}; /* per-expert */

		HostQuant hg, hu, hgu, hd;
		hg.init(sp_blk, K, DFF, E, rng);
		hu.init(sp_mx, K, DFF, E, rng);
		hgu.init(sp_sup, K, 2u * DFF, E, rng);
		hd.init(sp_blk, DFF, K, E, rng);

		/* Separate MoE: gate=Q4_1 (per-expert gs), up=MXFP4 (shared gs) -> exercises generic + grouped veto */
		MetalExpertWeight mg = attach_global_scale_3d(env.dev, hg.to_experts(env.dev, exp_start, n_local),
							      g_scales + exp_start, true);
		MetalExpertWeight mu = attach_global_scale_3d(env.dev, hu.to_experts(env.dev, exp_start, n_local),
							      &u_scale_shared, false);
		/* Same-type separate MoE for grouped gate_up: gate & up both Q4_1 with per-expert + shared gs */
		HostQuant hu_same;
		hu_same.init(sp_blk, K, DFF, E, rng);
		MetalExpertWeight mu_same = attach_global_scale_3d(env.dev, hu_same.to_experts(env.dev, exp_start, n_local),
								   &u_scale_shared, false);
		/* Fused SwiGLU & SiTU: IQ1_M with per-expert gs */
		MetalExpertWeight mgu = attach_global_scale_3d(env.dev, hgu.to_experts(env.dev, exp_start, n_local),
							       gu_scales + exp_start, true);
		/* Down: Q4_1 with per-expert gs */
		MetalExpertWeight md = attach_global_scale_3d(env.dev, hd.to_experts(env.dev, exp_start, n_local),
							      d_scales + exp_start, true);
		/* Unscaled up expert for mixed scaled/unscaled decode test */
		MetalExpertWeight mu_noscale = hu.to_experts(env.dev, exp_start, n_local);
		MetalExpertWeight none{};

		REQUIRE_T(env.reg->supports_expert_weight(mg) && env.reg->supports_expert_weight(mu) &&
			  env.reg->supports_expert_weight(mgu) && env.reg->supports_expert_weight(md),
			  sp_blk, "2-plane expert weights supported");

		id<MTLBuffer> x_buf   = new_buf(env.dev, x.data(), x.size() * sizeof(float));
		id<MTLBuffer> eid_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
		id<MTLBuffer> ew_buf  = new_buf(env.dev, wts.data(), wts.size() * sizeof(float));
		id<MTLBuffer> ss_buf  = new_buf(env.dev, situ_scale.data(), situ_scale.size() * sizeof(float));
		const uint32_t dec_tok = 4u;
		const size_t n_act_dec = static_cast<size_t>(dec_tok) * top_k * DFF;
		const size_t n_out_dec = static_cast<size_t>(dec_tok) * K;
		id<MTLBuffer> act_buf = new_buf(env.dev, nullptr, (n_act_dec + kSentinelTail) * sizeof(float));
		id<MTLBuffer> out_buf = new_buf(env.dev, nullptr, (n_out_dec + kSentinelTail) * sizeof(float));

		/* Decode: generic mixed (scaled+unscaled, scaled+shared), separate same-type, fused SwiGLU, fused SiTU, down */
		for (int mode = 0; mode < 5; mode++) {
			std::memset([act_buf contents], 0, [act_buf length]);
			fill_sentinel(out_buf);
			int rc1 = -1, rc2 = -1, rc_run = -1;
			const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
				if (mode == 0) {
					rc1 = env.reg->encode_moe_gate_up(enc, x_buf, mg, mu_noscale, false, eid_buf,
									  act_buf, dec_tok, top_k, K, DFF, exp_start, exp_end);
				} else if (mode == 1) {
					rc1 = env.reg->encode_moe_gate_up(enc, x_buf, mg, mu, false, eid_buf,
									  act_buf, dec_tok, top_k, K, DFF, exp_start, exp_end);
				} else if (mode == 2) {
					rc1 = env.reg->encode_moe_gate_up(enc, x_buf, mg, mu_same, false, eid_buf,
									  act_buf, dec_tok, top_k, K, DFF, exp_start, exp_end);
				} else if (mode == 3) {
					rc1 = env.reg->encode_moe_gate_up(enc, x_buf, mgu, none, true, eid_buf,
									  act_buf, dec_tok, top_k, K, DFF, exp_start, exp_end);
				} else {
					rc1 = env.reg->encode_moe_gate_up_situ(enc, x_buf, mgu, ss_buf, eid_buf,
									       act_buf, dec_tok, top_k, K, DFF,
									       exp_start, exp_end, beta, lbeta);
				}
				if (rc1 != 0)
					return rc1;
				rc2 = env.reg->encode_moe_down(enc, act_buf, md, eid_buf, ew_buf, out_buf,
							       dec_tok, top_k, DFF, K, exp_start, exp_end);
				return rc2;
			}, &rc_run);
			REQUIRE_T(ok && rc_run == 0 && rc1 == 0 && rc2 == 0, sp_blk, "2-plane MoE decode completed");
			std::vector<float> ref_act(n_act_dec, 0.0f);
			std::vector<float> ref_out(n_out_dec, 0.0f);
			for (uint32_t tk = 0u; tk < dec_tok * top_k; tk++) {
				const int32_t eid = ids[tk];
				if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
					continue;
				const uint32_t e = static_cast<uint32_t>(eid);
				const float *xt = x.data() + static_cast<size_t>(tk / top_k) * K;
				float *act = ref_act.data() + static_cast<size_t>(tk) * DFF;
				for (uint32_t r = 0u; r < DFF; r++) {
					const float *grow = (mode <= 2) ? hg.row(r, e) : hgu.row(r, e);
					const float *urow = (mode <= 1) ? hu.row(r, e)
							  : (mode == 2) ? hu_same.row(r, e)
									: hgu.row(DFF + r, e);
					const float gs = (mode <= 2) ? g_scales[e] : gu_scales[e];
					const float us = (mode == 0) ? 1.0f
							 : (mode <= 2) ? u_scale_shared
								       : gu_scales[e];
					const float g = static_cast<float>(dot_ref(grow, xt, K)) * gs;
					const float u = static_cast<float>(dot_ref(urow, xt, K)) * us;
					act[r] = (mode == 4) ? situ_ref(g * situ_scale[e], u * situ_scale[e], beta, lbeta)
							     : silu_ref(g) * u;
				}
				for (uint32_t r = 0u; r < K; r++)
					ref_out[static_cast<size_t>(tk / top_k) * K + r] +=
						wts[tk] * (static_cast<float>(dot_ref(hd.row(r, e), act, DFF)) * d_scales[e]);
			}
			const Err ea = compare(static_cast<const float *>([act_buf contents]), ref_act.data(), n_act_dec);
			const Err eo = compare(static_cast<const float *>([out_buf contents]), ref_out.data(), n_out_dec);
			REQUIRE_T(within(ea, false) && within(eo, false), sp_blk, "2-plane MoE decode matches CPU");
		}

		/* Grouped MoE prefill (MMA + MPP): separate SwiGLU, fused SwiGLU, fused SiTU, down */
		for (const GroupedPath &gp : grouped_paths(env.have_mpp)) {
			MoeGroupCpuResult g;
			REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end, gp.tile_m, g) == 0,
				  sp_blk, "2-plane grouped host oracle");
			const uint32_t rows = g.total_routed;
			std::vector<float> sx(static_cast<size_t>(rows) * K);
			for (uint32_t le = 0u; le < n_local; le++) {
				for (uint32_t i = g.expert_offsets[le]; i < g.expert_offsets[le + 1u]; i++) {
					const uint32_t orig_t = g.sorted_tok_idx[i] / top_k;
					std::memcpy(sx.data() + static_cast<size_t>(i) * K,
						    x.data() + static_cast<size_t>(orig_t) * K, K * sizeof(float));
				}
			}
			std::vector<MetalMoeTileDesc> tiles(g.tile_map.size());
			std::memcpy(tiles.data(), g.tile_map.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			MetalMoeIndirectArgs ia{};
			ia.gate_up[0] = (DFF + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
			ia.gate_up[1] = static_cast<uint32_t>(tiles.size());
			ia.gate_up[2] = 1u;
			ia.down[0]    = (K + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
			ia.down[1]    = static_cast<uint32_t>(tiles.size());
			ia.down[2]    = 1u;

			id<MTLBuffer> sx_buf   = new_buf(env.dev, sx.data(), sx.size() * sizeof(float));
			id<MTLBuffer> tm_buf   = new_buf(env.dev, tiles.data(), tiles.size() * sizeof(MetalMoeTileDesc));
			id<MTLBuffer> ia_buf   = new_buf(env.dev, &ia, sizeof(ia));
			id<MTLBuffer> gact_buf = new_buf(env.dev, nullptr, (static_cast<size_t>(rows) * DFF + kSentinelTail) * sizeof(float));
			id<MTLBuffer> gout_buf = new_buf(env.dev, nullptr, (static_cast<size_t>(rows) * K + kSentinelTail) * sizeof(float));

			for (int mode = 0; mode < 3; mode++) {
				fill_sentinel(gact_buf);
				int rc = -1;
				const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
					if (mode == 2)
						return env.reg->encode_moe_grouped_gate_up_situ(
							enc, sx_buf, mgu, ss_buf, tm_buf, ia_buf, gact_buf,
							K, DFF, exp_start, beta, lbeta, gp.path);
					return env.reg->encode_moe_grouped_gate_up(
						enc, sx_buf, mode == 1 ? mgu : mg, mode == 1 ? none : mu_same,
						mode == 1, tm_buf, ia_buf, gact_buf, K, DFF, gp.path);
				}, &rc);
				REQUIRE_T(ok && rc == 0, sp_blk, "2-plane grouped gate_up completed");
				std::vector<float> ref_gact(static_cast<size_t>(rows) * DFF);
				for (uint32_t le = 0u; le < n_local; le++) {
					const uint32_t e = exp_start + le;
					for (uint32_t i = g.expert_offsets[le]; i < g.expert_offsets[le + 1u]; i++) {
						const float *xi = sx.data() + static_cast<size_t>(i) * K;
						for (uint32_t c = 0u; c < DFF; c++) {
							const float *grow = (mode == 0) ? hg.row(c, e) : hgu.row(c, e);
							const float *urow = (mode == 0) ? hu_same.row(c, e) : hgu.row(DFF + c, e);
							const float gs = (mode == 0) ? g_scales[e] : gu_scales[e];
							const float us = (mode == 0) ? u_scale_shared : gu_scales[e];
							const float gv = static_cast<float>(dot_ref(grow, xi, K)) * gs;
							const float uv = static_cast<float>(dot_ref(urow, xi, K)) * us;
							ref_gact[static_cast<size_t>(i) * DFF + c] =
								(mode == 2) ? situ_ref(gv * situ_scale[e], uv * situ_scale[e], beta, lbeta)
									    : silu_ref(gv) * uv;
						}
					}
				}
				const Err e_gu = compare(static_cast<const float *>([gact_buf contents]),
							 ref_gact.data(), ref_gact.size());
				REQUIRE_T(within(e_gu, true), sp_blk, "2-plane grouped gate_up matches CPU");

				if (mode == 0) {
					const std::vector<float> act_dn =
						random_floats(rng, static_cast<size_t>(rows) * DFF, 1.0f);
					id<MTLBuffer> act_dn_buf =
						new_buf(env.dev, act_dn.data(), act_dn.size() * sizeof(float));
					fill_sentinel(gout_buf);
					int rc_dn = -1;
					const bool ok_dn = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
						return env.reg->encode_moe_grouped_down(enc, act_dn_buf, md, tm_buf, ia_buf,
											  gout_buf, DFF, K, gp.path);
					}, &rc_dn);
					REQUIRE_T(ok_dn && rc_dn == 0, sp_blk, "2-plane grouped down completed");
					std::vector<float> ref_gout(static_cast<size_t>(rows) * K);
					for (uint32_t le = 0u; le < n_local; le++) {
						const uint32_t e = exp_start + le;
						for (uint32_t i = g.expert_offsets[le]; i < g.expert_offsets[le + 1u]; i++) {
							const float *ai = act_dn.data() + static_cast<size_t>(i) * DFF;
							for (uint32_t c = 0u; c < K; c++)
								ref_gout[static_cast<size_t>(i) * K + c] =
									static_cast<float>(dot_ref(hd.row(c, e), ai, DFF)) * d_scales[e];
						}
					}
					const Err e_dn = compare(static_cast<const float *>([gout_buf contents]),
								 ref_gout.data(), ref_gout.size());
					REQUIRE_T(within(e_dn, true), sp_blk, "2-plane grouped down matches CPU");
					[act_dn_buf release];
				}
			}
			/* Mixed-type grouped veto and zero-expert / nil-scale guard */
			{
				int rc_veto = 0;
				gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
					return env.reg->encode_moe_grouped_gate_up(
						enc, sx_buf, mg, mu, false, tm_buf, ia_buf, gact_buf,
						K, DFF, gp.path);
				}, &rc_veto);
				REQUIRE_T(rc_veto == -ENOTSUP, sp_blk, "2-plane mixed-type grouped gate_up returns -ENOTSUP");

				MetalExpertWeight bad_gu = mg;
				bad_gu.n_experts = 0u;
				bad_gu.bufs[1]   = nil;
				int rc_bad_gu = 0;
				gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
					return env.reg->encode_moe_grouped_gate_up(
						enc, sx_buf, bad_gu, mu_same, false, tm_buf, ia_buf, gact_buf,
						K, DFF, gp.path);
				}, &rc_bad_gu);
				REQUIRE_T(rc_bad_gu == -EINVAL, sp_blk, "grouped gate_up rejects n_experts == 0 / nil scale plane");

				MetalExpertWeight bad_dn = md;
				bad_dn.n_experts = 0u;
				bad_dn.bufs[1]   = nil;
				int rc_bad_dn = 0;
				gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
					return env.reg->encode_moe_grouped_down(
						enc, gact_buf, bad_dn, tm_buf, ia_buf, gout_buf,
						DFF, K, gp.path);
				}, &rc_bad_dn);
				REQUIRE_T(rc_bad_dn == -EINVAL, sp_blk, "grouped down rejects n_experts == 0 / nil scale plane");
			}
			[sx_buf release];
			[tm_buf release];
			[ia_buf release];
			[gact_buf release];
			[gout_buf release];
		}

		[x_buf release];
		[eid_buf release];
		[ew_buf release];
		[ss_buf release];
		[act_buf release];
		[out_buf release];
		mg.release();
		mu.release();
		mu_same.release();
		mu_noscale.release();
		mgu.release();
		md.release();
	}

	std::printf("[PASS] GGML 2-plane global scale parity (embed, dense Scalar/MMA%s, MoE decode + grouped shared/per-expert)\n",
		    env.have_mpp ? "/MPP" : "");
}

/* ----------------------- Sparse-block GEMV (matmul_blocks) ----------------------- */

void test_matmul_blocks_parity(const ParityEnv &env)
{
	/* 1. Registry capability & -ENOTSUP / -EINVAL guards */
	CHECK(env.reg->supports_matmul_blocks(WeightFormat::GgmlBlock),
	      "GgmlBlock supports_matmul_blocks");
	CHECK(env.reg->supports_matmul_blocks(WeightFormat::MlxAffine),
	      "MlxAffine supports_matmul_blocks");
	CHECK(env.reg->supports_matmul_blocks(WeightFormat::Fp8Block2D),
	      "Fp8Block2D supports_matmul_blocks");
	CHECK(env.reg->supports_matmul_blocks(WeightFormat::Fp4),
	      "Fp4 supports_matmul_blocks");
	CHECK(!env.reg->supports_matmul_blocks(WeightFormat::Exl3),
	      "Exl3 does not support matmul_blocks");
	CHECK(!env.reg->supports_matmul_blocks(WeightFormat::Fitq),
	      "Fitq does not support matmul_blocks");
	CHECK(!env.reg->supports_matmul_blocks(WeightFormat::AwqGptq),
	      "AwqGptq does not support matmul_blocks");
	CHECK(!env.reg->supports_matmul_blocks(WeightFormat::Unknown),
	      "Unknown does not support matmul_blocks");

	id<MTLBuffer> dummy = new_buf(env.dev, nullptr, 64u);
	for (const WeightFormat unsup :
	     {WeightFormat::Exl3, WeightFormat::Fitq, WeightFormat::AwqGptq, WeightFormat::Unknown}) {
		MetalWeight uw{};
		uw.format = unsup;
		uw.K      = 256u;
		uw.R      = 128u;
		const int rc = env.reg->encode_matmul_blocks(
			nil, dummy, 1u, uw, dummy, dummy, 128u, 1u, dummy, dummy, dummy, 1u, true);
		CHECK(rc == -ENOTSUP, "encode_matmul_blocks returns -ENOTSUP for unsupported format");
	}

	const uint32_t K        = 256u;
	const uint32_t R        = 300u; /* non-multiple of 128: block 2 has 44 valid rows */
	const uint32_t n_blocks = (R + 127u) / 128u;
	const uint32_t n_tokens = 3u;
	const uint32_t max_hot  = 3u;

	std::mt19937 rng(0xB10CBu);
	const std::vector<float> x = random_floats(rng, static_cast<size_t>(n_tokens) * K, 1.0f);
	id<MTLBuffer> x_buf = new_buf(env.dev, x.data(), x.size() * sizeof(float));

	const std::vector<uint8_t> block_flags = {
		1u, 0u, 1u, /* token 0: blocks 0 and 2 */
		0u, 1u, 0u, /* token 1: block 1 */
		0u, 0u, 0u, /* token 2: none */
	};
	const std::vector<uint32_t> block_ids = {
		2u, 0u, 0u, /* token 0: partial block 2 + block 0 */
		1u, 0u, 0u, /* token 1: block 1 */
		0u, 0u, 0u, /* token 2: unused */
	};
	const std::vector<uint32_t> block_counts = {2u, 1u, 0u};

	id<MTLBuffer> flags_buf = new_buf(env.dev, block_flags.data(), block_flags.size());
	id<MTLBuffer> ids_buf   = new_buf(env.dev, block_ids.data(), block_ids.size() * sizeof(uint32_t));
	id<MTLBuffer> cnt_buf   = new_buf(env.dev, block_counts.data(), block_counts.size() * sizeof(uint32_t));

	const uint32_t y_stride_ids   = max_hot * 128u;
	const uint32_t y_stride_flags = R;
	id<MTLBuffer> y_ids_buf   = new_buf(env.dev, nullptr,
					    (static_cast<size_t>(n_tokens) * y_stride_ids + kSentinelTail) * sizeof(float));
	id<MTLBuffer> y_flags_buf = new_buf(env.dev, nullptr,
					    (static_cast<size_t>(n_tokens) * y_stride_flags + kSentinelTail) * sizeof(float));

	auto verify_weight = [&](const char *label, const MetalWeight &w, const std::vector<float> &dq) {
		CHECK(env.reg->supports_weight(w), label);

		/* Invalid argument checks (use_ids=true missing ids/counts/max_hot, use_ids=false missing flags/n_blocks) */
		{
			int rc_bad = 0;
			gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
				return env.reg->encode_matmul_blocks(
					enc, x_buf, n_tokens, w, dummy, y_ids_buf, y_stride_ids,
					n_blocks, nil, nil, cnt_buf, max_hot, true);
			}, &rc_bad);
			CHECK(rc_bad == -EINVAL, "use_ids=true rejects nil block_ids");

			rc_bad = 0;
			gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
				return env.reg->encode_matmul_blocks(
					enc, x_buf, n_tokens, w, dummy, y_ids_buf, y_stride_ids,
					n_blocks, nil, ids_buf, cnt_buf, 0u, true);
			}, &rc_bad);
			CHECK(rc_bad == -EINVAL, "use_ids=true rejects max_hot_blocks == 0");

			rc_bad = 0;
			gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
				return env.reg->encode_matmul_blocks(
					enc, x_buf, n_tokens, w, dummy, y_flags_buf, y_stride_flags,
					n_blocks, nil, nil, nil, 0u, false);
			}, &rc_bad);
			CHECK(rc_bad == -EINVAL, "use_ids=false rejects nil block_flags");

			rc_bad = 0;
			gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
				return env.reg->encode_matmul_blocks(
					enc, x_buf, n_tokens, w, dummy, y_flags_buf, y_stride_flags,
					0u, flags_buf, nil, nil, 0u, false);
			}, &rc_bad);
			CHECK(rc_bad == -EINVAL, "use_ids=false rejects n_blocks == 0");
		}

		/* Mode A: use_ids = true */
		fill_sentinel(y_ids_buf);
		int rc_ids = -1;
		const bool ok_ids = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
			return env.reg->encode_matmul_blocks(
				enc, x_buf, n_tokens, w, dummy, y_ids_buf, y_stride_ids,
				n_blocks, nil, ids_buf, cnt_buf, max_hot, true);
		}, &rc_ids);
		CHECK(ok_ids && rc_ids == 0, label);

		const float *got_ids = static_cast<const float *>([y_ids_buf contents]);
		std::vector<float> active_got, active_ref;
		bool oob_neg_inf_ok = true;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t slot = 0u; slot < max_hot; slot++) {
				for (uint32_t row_in_blk = 0u; row_in_blk < 128u; row_in_blk++) {
					const size_t idx = static_cast<size_t>(t) * y_stride_ids +
							   static_cast<size_t>(slot) * 128u + row_in_blk;
					const uint32_t blk = block_ids[static_cast<size_t>(t) * max_hot + slot];
					const uint32_t r   = blk * 128u + row_in_blk;
					if (slot >= block_counts[t] || r >= R) {
						if (!(std::isinf(got_ids[idx]) && got_ids[idx] < 0.0f))
							oob_neg_inf_ok = false;
					} else {
						active_got.push_back(got_ids[idx]);
						active_ref.push_back(static_cast<float>(dot_ref(
							dq.data() + static_cast<size_t>(r) * K,
							x.data() + static_cast<size_t>(t) * K, K)));
					}
				}
			}
		}
		CHECK(oob_neg_inf_ok, "use_ids=true writes -INFINITY for inactive slots and r >= R");
		bool ids_tail_ok = true;
		for (size_t i = static_cast<size_t>(n_tokens) * y_stride_ids;
		     i < static_cast<size_t>(n_tokens) * y_stride_ids + kSentinelTail; i++) {
			if (!is_sentinel(got_ids[i]))
				ids_tail_ok = false;
		}
		CHECK(ids_tail_ok, "use_ids=true leaves tail sentinel untouched");
		const Err e_ids = compare(active_got.data(), active_ref.data(), active_got.size());
		if (!within(e_ids, false))
			std::fprintf(stderr, "  matmul_blocks (%s, use_ids=true): max_abs=%.3e rel_l2=%.3e\n",
				     label, e_ids.max_abs, e_ids.rel_l2);
		CHECK(within(e_ids, false), "use_ids=true active rows match CPU oracle");

		/* Mode B: use_ids = false */
		fill_sentinel(y_flags_buf);
		int rc_flg = -1;
		const bool ok_flg = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
			return env.reg->encode_matmul_blocks(
				enc, x_buf, n_tokens, w, dummy, y_flags_buf, y_stride_flags,
				n_blocks, flags_buf, nil, nil, 0u, false);
		}, &rc_flg);
		CHECK(ok_flg && rc_flg == 0, label);

		const float *got_flg = static_cast<const float *>([y_flags_buf contents]);
		active_got.clear();
		active_ref.clear();
		bool skip_untouched = true;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t r = 0u; r < R; r++) {
				const uint32_t blk = r / 128u;
				const size_t idx   = static_cast<size_t>(t) * y_stride_flags + r;
				if (block_flags[static_cast<size_t>(t) * n_blocks + blk] == 0u) {
					if (!is_sentinel(got_flg[idx]))
						skip_untouched = false;
				} else {
					if (!std::isfinite(got_flg[idx]) || is_sentinel(got_flg[idx]))
						skip_untouched = false;
					active_got.push_back(got_flg[idx]);
					active_ref.push_back(static_cast<float>(dot_ref(
						dq.data() + static_cast<size_t>(r) * K,
						x.data() + static_cast<size_t>(t) * K, K)));
				}
			}
		}
		CHECK(skip_untouched, "use_ids=false skips inactive blocks without touching output");
		bool flg_tail_ok = true;
		for (size_t i = static_cast<size_t>(n_tokens) * y_stride_flags;
		     i < static_cast<size_t>(n_tokens) * y_stride_flags + kSentinelTail; i++) {
			if (!is_sentinel(got_flg[i]))
				flg_tail_ok = false;
		}
		CHECK(flg_tail_ok, "use_ids=false leaves tail sentinel untouched");
		const Err e_flg = compare(active_got.data(), active_ref.data(), active_got.size());
		if (!within(e_flg, false))
			std::fprintf(stderr, "  matmul_blocks (%s, use_ids=false): max_abs=%.3e rel_l2=%.3e\n",
				     label, e_flg.max_abs, e_flg.rel_l2);
		CHECK(within(e_flg, false), "use_ids=false active rows match CPU oracle");
	};

	/* 2. GGML: F16, Q8_0, Q4_K */
	{
		const std::vector<float> f16_src = random_floats(rng, static_cast<size_t>(R) * K, 0.1f);
		std::vector<uint8_t> f16_bytes(static_cast<size_t>(R) * K * sizeof(uint16_t));
		for (size_t i = 0u; i < f16_src.size(); i++)
			write_u16_le(f16_bytes.data() + i * 2u, f32_to_f16(f16_src[i]));
		WeightBundle wb{};
		wb.format              = WeightFormat::GgmlBlock;
		wb.ggml_type           = GgmlType::F16;
		wb.n_planes            = 1u;
		wb.planes[0].data      = f16_bytes.data();
		wb.planes[0].nbytes    = f16_bytes.size();
		wb.planes[0].row_bytes = static_cast<uint32_t>(K * sizeof(uint16_t));
		wb.planes[0].dtype     = PlaneDtype::RawBlock;
		wb.planes[0].layout    = PlaneLayout::RowMajor;
		std::vector<float> dq(static_cast<size_t>(R) * K);
		for (uint32_t r = 0u; r < R; r++)
			dequant_weight_row(wb, r, K, dq.data() + static_cast<size_t>(r) * K);
		MetalWeight w{};
		w.format           = WeightFormat::GgmlBlock;
		w.type             = GgmlType::F16;
		w.n_planes         = 1u;
		w.K                = K;
		w.R                = R;
		w.row_bytes[0]     = wb.planes[0].row_bytes;
		w.plane_dtypes[0]  = PlaneDtype::RawBlock;
		w.plane_layouts[0] = PlaneLayout::RowMajor;
		w.plane_bytes[0]   = f16_bytes.size();
		w.bufs[0]          = new_buf(env.dev, f16_bytes.data(), f16_bytes.size());
		verify_weight("GGML F16", w, dq);
		w.release();

		const QuantSpec q_specs[] = {
			{GgmlType::Q8_0, "GGML Q8_0", {0u, kNoScale}},
			{GgmlType::Q4_K, "GGML Q4_K", {0u, 2u}},
		};
		for (const QuantSpec &sp : q_specs) {
			HostQuant h;
			h.init(sp, K, R, 1u, rng);
			MetalWeight qw = h.to_weight(env.dev);
			verify_weight(sp.name, qw, h.dq);
			qw.release();
		}
	}

	/* 3. MLX Affine: 4-bit & 8-bit g64 */
	{
		const struct {
			uint32_t   bits;
			PlaneDtype sdt;
			PlaneDtype bdt;
			const char *label;
		} mlx_cases[] = {
			{4u, PlaneDtype::F16,  PlaneDtype::F16, "MLX 4-bit g64"},
			{8u, PlaneDtype::BF16, PlaneDtype::F32, "MLX 8-bit g64"},
		};
		auto write_mlx = [](uint8_t *dst, size_t idx, PlaneDtype dt, float v) {
			if (dt == PlaneDtype::F32)
				std::memcpy(dst + idx * 4u, &v, 4u);
			else if (dt == PlaneDtype::F16)
				write_u16_le(dst + idx * 2u, f32_to_f16(v));
			else
				write_u16_le(dst + idx * 2u, f32_to_bf16(v));
		};
		for (const auto &mc : mlx_cases) {
			const uint32_t gs = 64u;
			uint64_t w_cols = 0u;
			(void)mlx_affine_row_words(K, mc.bits, w_cols);
			const size_t w_rb  = static_cast<size_t>(w_cols) * sizeof(uint32_t);
			const uint32_t ng  = K / gs;
			const size_t s_rb  = static_cast<size_t>(ng) * plane_dtype_bytes(mc.sdt);
			const size_t b_rb  = static_cast<size_t>(ng) * plane_dtype_bytes(mc.bdt);
			std::vector<uint32_t> w_words(static_cast<size_t>(R) * static_cast<size_t>(w_cols));
			for (uint32_t &wv : w_words)
				wv = static_cast<uint32_t>(rng());
			std::vector<uint8_t> s_bytes(static_cast<size_t>(R) * s_rb);
			std::vector<uint8_t> b_bytes(static_cast<size_t>(R) * b_rb);
			const uint32_t qmax = (1u << mc.bits) - 1u;
			const double qstd   = std::sqrt(
				(static_cast<double>(qmax + 1u) * (qmax + 1u) - 1.0) / 12.0);
			const float base_sc = static_cast<float>(kTargetRms / qstd);
			std::uniform_real_distribution<float> mag(0.5f, 1.5f);
			for (size_t g = 0u; g < static_cast<size_t>(R) * ng; g++) {
				const float sc = base_sc * mag(rng);
				const float bi = -sc * 0.5f * static_cast<float>(qmax);
				write_mlx(s_bytes.data(), g, mc.sdt, sc);
				write_mlx(b_bytes.data(), g, mc.bdt, bi);
			}
			WeightBundle wb{};
			wb.format     = WeightFormat::MlxAffine;
			wb.ggml_type  = GgmlType::Unknown;
			wb.n_planes   = 3u;
			wb.bits       = mc.bits;
			wb.group_size = gs;
			wb.planes[0]  = WeightPlane{reinterpret_cast<const uint8_t *>(w_words.data()),
						    static_cast<size_t>(R) * w_rb,
						    static_cast<uint32_t>(w_rb), 0u,
						    PlaneDtype::U32, PlaneLayout::RowMajor};
			wb.planes[1]  = WeightPlane{s_bytes.data(), static_cast<size_t>(R) * s_rb,
						    static_cast<uint32_t>(s_rb), 0u,
						    mc.sdt, PlaneLayout::RowMajor};
			wb.planes[2]  = WeightPlane{b_bytes.data(), static_cast<size_t>(R) * b_rb,
						    static_cast<uint32_t>(b_rb), 0u,
						    mc.bdt, PlaneLayout::RowMajor};
			std::vector<float> dq(static_cast<size_t>(R) * K);
			for (uint32_t r = 0u; r < R; r++)
				dequant_weight_row(wb, r, K, dq.data() + static_cast<size_t>(r) * K);

			MetalWeight mw{};
			mw.format           = WeightFormat::MlxAffine;
			mw.type             = GgmlType::Unknown;
			mw.n_planes         = 3u;
			mw.bits             = mc.bits;
			mw.group_size       = gs;
			mw.K                = K;
			mw.R                = R;
			mw.row_bytes[0]     = static_cast<uint32_t>(w_rb);
			mw.row_bytes[1]     = static_cast<uint32_t>(s_rb);
			mw.row_bytes[2]     = static_cast<uint32_t>(b_rb);
			mw.plane_dtypes[0]  = PlaneDtype::U32;
			mw.plane_dtypes[1]  = mc.sdt;
			mw.plane_dtypes[2]  = mc.bdt;
			mw.plane_layouts[0] = PlaneLayout::RowMajor;
			mw.plane_layouts[1] = PlaneLayout::RowMajor;
			mw.plane_layouts[2] = PlaneLayout::RowMajor;
			mw.plane_bytes[0]   = static_cast<size_t>(R) * w_rb;
			mw.plane_bytes[1]   = static_cast<size_t>(R) * s_rb;
			mw.plane_bytes[2]   = static_cast<size_t>(R) * b_rb;
			mw.bufs[0]          = new_buf(env.dev, w_words.data(), mw.plane_bytes[0]);
			mw.bufs[1]          = new_buf(env.dev, s_bytes.data(), mw.plane_bytes[1]);
			mw.bufs[2]          = new_buf(env.dev, b_bytes.data(), mw.plane_bytes[2]);
			verify_weight(mc.label, mw, dq);
			mw.release();
		}
	}

	/* 4. FP8 Block2D (Tiled2D) */
	{
		const uint16_t tile_r = 128u, tile_k = 128u;
		const uint32_t sr     = (R + tile_r - 1u) / tile_r;
		const uint32_t sk     = (K + tile_k - 1u) / tile_k;
		std::vector<uint8_t> w_fp8(static_cast<size_t>(R) * K);
		std::uniform_int_distribution<uint32_t> fp8_dist(0u, 126u);
		for (uint8_t &b : w_fp8) {
			const uint8_t mag = static_cast<uint8_t>(fp8_dist(rng));
			b = ((rng() & 1u) != 0u) ? static_cast<uint8_t>(mag | 0x80u) : mag;
		}
		std::vector<float> s_f32(static_cast<size_t>(sr) * sk);
		std::uniform_real_distribution<float> s_dist(0.01f, 0.05f);
		for (float &s : s_f32)
			s = s_dist(rng);

		WeightBundle wb{};
		wb.format     = WeightFormat::Fp8Block2D;
		wb.ggml_type  = GgmlType::Unknown;
		wb.n_planes   = 2u;
		wb.bits       = 8u;
		wb.planes[0]  = WeightPlane{w_fp8.data(), w_fp8.size(), K, 0u,
					    PlaneDtype::F8E4M3, PlaneLayout::RowMajor};
		wb.planes[1]  = WeightPlane{reinterpret_cast<const uint8_t *>(s_f32.data()),
					    s_f32.size() * sizeof(float),
					    sk * static_cast<uint32_t>(sizeof(float)), 0u,
					    PlaneDtype::F32, PlaneLayout::Tiled2D, tile_r, tile_k, 0u};
		std::vector<float> dq(static_cast<size_t>(R) * K);
		for (uint32_t r = 0u; r < R; r++)
			dequant_weight_row(wb, r, K, dq.data() + static_cast<size_t>(r) * K);

		MetalWeight fw{};
		fw.format           = WeightFormat::Fp8Block2D;
		fw.type             = GgmlType::Unknown;
		fw.n_planes         = 2u;
		fw.bits             = 8u;
		fw.K                = K;
		fw.R                = R;
		fw.row_bytes[0]     = K;
		fw.row_bytes[1]     = sk * static_cast<uint32_t>(sizeof(float));
		fw.plane_dtypes[0]  = PlaneDtype::F8E4M3;
		fw.plane_dtypes[1]  = PlaneDtype::F32;
		fw.plane_layouts[0] = PlaneLayout::RowMajor;
		fw.plane_layouts[1] = PlaneLayout::Tiled2D;
		fw.tile_r[1]        = tile_r;
		fw.tile_k[1]        = tile_k;
		fw.plane_bytes[0]   = w_fp8.size();
		fw.plane_bytes[1]   = s_f32.size() * sizeof(float);
		fw.bufs[0]          = new_buf(env.dev, w_fp8.data(), fw.plane_bytes[0]);
		fw.bufs[1]          = new_buf(env.dev, s_f32.data(), fw.plane_bytes[1]);
		verify_weight("FP8 Tiled2D", fw, dq);
		fw.release();
	}

	/* 5. FP4: NVFP4 (block-16 + global scale) & MXFP4 (block-32) */
	{
		struct Fp4Case {
			bool        is_mx;
			const char *label;
		};
		const Fp4Case cases[] = {
			{false, "FP4 NVFP4"},
			{true,  "FP4 MXFP4"},
		};
		for (const auto &fc : cases) {
			const uint32_t gs   = fc.is_mx ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
			const uint32_t w_rb = K / 2u;
			const uint32_t s_rb = K / gs;
			std::vector<uint8_t> w_nib(static_cast<size_t>(R) * w_rb);
			for (uint8_t &b : w_nib)
				b = static_cast<uint8_t>(rng() & 0xFFu);
			std::vector<uint8_t> s_blk(static_cast<size_t>(R) * s_rb);
			std::uniform_int_distribution<uint32_t> nv_dist(0x08u, 0x3Fu);
			std::uniform_int_distribution<uint32_t> mx_dist(120u, 125u);
			for (uint8_t &s : s_blk)
				s = static_cast<uint8_t>(fc.is_mx ? mx_dist(rng) : nv_dist(rng));
			const float gscale = 0.25f;

			WeightBundle wb{};
			wb.format       = WeightFormat::Fp4;
			wb.ggml_type    = GgmlType::Unknown;
			wb.n_planes     = fc.is_mx ? 2u : 3u;
			wb.bits         = 4u;
			wb.group_size   = gs;
			wb.format_flags = fc.is_mx ? kFp4FlagMxfp4 : kFp4FlagHasGlobalScale;
			wb.planes[0]    = WeightPlane{w_nib.data(), w_nib.size(), w_rb, 0u,
						      PlaneDtype::U8, PlaneLayout::RowMajor};
			wb.planes[1]    = WeightPlane{s_blk.data(), s_blk.size(), s_rb, 0u,
						      fc.is_mx ? PlaneDtype::U8 : PlaneDtype::F8E4M3,
						      PlaneLayout::Tiled2D, 1u,
						      static_cast<uint16_t>(gs), 0u};
			if (!fc.is_mx) {
				wb.planes[2] = WeightPlane{reinterpret_cast<const uint8_t *>(&gscale),
							   sizeof(gscale), 0u, 0u,
							   PlaneDtype::F32, PlaneLayout::InputVec};
			}
			std::vector<float> dq(static_cast<size_t>(R) * K);
			for (uint32_t r = 0u; r < R; r++)
				dequant_weight_row(wb, r, K, dq.data() + static_cast<size_t>(r) * K);

			MetalWeight fw{};
			fw.format           = WeightFormat::Fp4;
			fw.type             = GgmlType::Unknown;
			fw.n_planes         = wb.n_planes;
			fw.bits             = 4u;
			fw.group_size       = gs;
			fw.format_flags     = wb.format_flags;
			fw.K                = K;
			fw.R                = R;
			fw.row_bytes[0]     = w_rb;
			fw.row_bytes[1]     = s_rb;
			fw.plane_dtypes[0]  = PlaneDtype::U8;
			fw.plane_dtypes[1]  = wb.planes[1].dtype;
			fw.plane_layouts[0] = PlaneLayout::RowMajor;
			fw.plane_layouts[1] = PlaneLayout::Tiled2D;
			fw.tile_r[1]        = 1u;
			fw.tile_k[1]        = static_cast<uint16_t>(gs);
			fw.plane_bytes[0]   = w_nib.size();
			fw.plane_bytes[1]   = s_blk.size();
			fw.bufs[0]          = new_buf(env.dev, w_nib.data(), fw.plane_bytes[0]);
			fw.bufs[1]          = new_buf(env.dev, s_blk.data(), fw.plane_bytes[1]);
			if (!fc.is_mx) {
				fw.plane_dtypes[2]  = PlaneDtype::F32;
				fw.plane_layouts[2] = PlaneLayout::InputVec;
				fw.plane_bytes[2]   = sizeof(gscale);
				fw.bufs[2]          = new_buf(env.dev, &gscale, sizeof(gscale));
			}
			verify_weight(fc.label, fw, dq);
			fw.release();
		}
	}

	[x_buf release];
	[flags_buf release];
	[ids_buf release];
	[cnt_buf release];
	[y_ids_buf release];
	[y_flags_buf release];
	[dummy release];
	std::printf("[PASS] matmul_blocks parity (GGML F16/Q8_0/Q4_K, MLX 4/8-bit g64, FP8 Tiled2D, FP4 NVFP4/MXFP4; use_ids=true/false + -ENOTSUP)\n");
}

/* ------------------------------- library setup ------------------------------- */

std::string executable_dir()
{
	char buf[4096];
	uint32_t sz = sizeof(buf);
	if (_NSGetExecutablePath(buf, &sz) != 0)
		return std::string();
	std::error_code ec;
	const fs::path p = fs::weakly_canonical(fs::path(buf), ec);
	return ec ? std::string() : p.parent_path().string();
}

id<MTLLibrary> load_first_metallib(id<MTLDevice> dev, const std::vector<std::string> &candidates)
{
	for (const std::string &path : candidates) {
		if (access(path.c_str(), R_OK) != 0)
			continue;
		NSURL *url   = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
		if (lib != nil)
			return lib;
		std::fprintf(stderr, "metallib '%s' failed to load: %s\n", path.c_str(),
			     err != nil ? [[err localizedDescription] UTF8String] : "unknown error");
	}
	return nil;
}

id<MTLLibrary> load_metal31_library(id<MTLDevice> dev)
{
	std::vector<std::string> candidates;
	const char *env = std::getenv("CINDER_METAL_KERNELS_PATH");
	if (env && fs::path(env).extension() == ".metallib")
		candidates.emplace_back(env);
	const std::string exe = executable_dir();
	if (!exe.empty()) {
		candidates.push_back(exe + "/engine/metal_ops.metallib");
		candidates.push_back(exe + "/../engine/metal_ops.metallib");
		candidates.push_back(exe + "/metal_ops.metallib");
	}
	candidates.emplace_back("build/engine/metal_ops.metallib");
	return load_first_metallib(dev, candidates);
}

/* Metal 4 companion library: macOS 26+ on an Apple10-class GPU only. */
id<MTLLibrary> load_metal4_library(id<MTLDevice> dev)
{
#if defined(__MAC_26_0)
	if (@available(macOS 26.0, *)) {
		if (![dev supportsFamily:MTLGPUFamilyApple10])
			return nil;
	} else {
		return nil;
	}
#else
	(void)dev;
	return nil;
#endif
	std::vector<std::string> candidates;
	const char *env = std::getenv("CINDER_METAL4_METALLIB");
	if (env && env[0] != '\0')
		candidates.emplace_back(env);
	const std::string exe = executable_dir();
	if (!exe.empty()) {
		candidates.push_back(exe + "/engine/metal4_ops.metallib");
		candidates.push_back(exe + "/../engine/metal4_ops.metallib");
		candidates.push_back(exe + "/metal4_ops.metallib");
	}
	candidates.emplace_back("build/engine/metal4_ops.metallib");
	return load_first_metallib(dev, candidates);
}

void run_low_bit_parity(id<MTLDevice> dev)
{
	id<MTLLibrary> lib31 = load_metal31_library(dev);
	if (lib31 == nil) {
		std::printf("[SKIP] low-bit GGML Metal parity: build/engine/metal_ops.metallib not found "
			    "(needs the Xcode metal toolchain: make build/engine/metal_ops.metallib)\n");
		return;
	}
	id<MTLLibrary> lib4 = load_metal4_library(dev);
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	{
		MetalQuantRegistry reg;
		const int rc = reg.init_pipelines(dev, lib31, lib4);
		if (queue == nil || rc != 0) {
			std::fprintf(stderr, "FAIL: low-bit GGML Metal parity: init_pipelines rc=%d\n", rc);
			g_fails++;
		} else {
			std::printf("low-bit GGML Metal parity: device '%s', Metal 4 MPP %s\n", [[dev name] UTF8String],
				    reg.has_metal4_mpp() ? "available" : "unavailable (MPP cases skipped)");
			const ParityEnv env{dev, queue, &reg, reg.has_metal4_mpp()};
			for (const QuantSpec &sp : kLowBitSpecs) {
				test_embed(env, sp);
				if (sp.type == GgmlType::IQ3_XXS || sp.type == GgmlType::IQ3_S)
					test_embed_codebook_sweep(env, sp);
				test_dense(env, sp);
				test_moe_decode(env, sp);
				test_moe_grouped_gate_up(env, sp);
				test_moe_grouped_down(env, sp);
			}
			test_moe_mixed_types(env);
			test_global_scale_parity(env);
			/* Live Metal parity for MLX Affine across all 18 (bits, group_size) variants */
			auto run_mlx_parity = [&]() {
				struct MlxQuantSpec {
					uint32_t   bits;
					uint32_t   gs;
					PlaneDtype scale_dt;
					PlaneDtype bias_dt;
					char       name[32];
				};
				auto write_mlx_scalar = [](uint8_t *dst, size_t idx, PlaneDtype dt, float v) {
					if (dt == PlaneDtype::F32) {
						std::memcpy(dst + idx * 4u, &v, 4u);
					} else if (dt == PlaneDtype::F16) {
						write_u16_le(dst + idx * 2u, f32_to_f16(v));
					} else {
						write_u16_le(dst + idx * 2u, f32_to_bf16(v));
					}
				};
				struct HostMlxQuant {
					const MlxQuantSpec     *spec = nullptr;
					uint32_t                K = 0u, R = 0u, E = 1u;
					size_t                  w_rb = 0u, s_rb = 0u, b_rb = 0u;
					std::vector<uint32_t>   w_words;
					std::vector<uint8_t>    s_bytes;
					std::vector<uint8_t>    b_bytes;
					std::vector<float>      dq;

					size_t exp_stride_0() const { return static_cast<size_t>(R) * w_rb; }
					size_t exp_stride_1() const { return static_cast<size_t>(R) * s_rb; }
					size_t exp_stride_2() const { return static_cast<size_t>(R) * b_rb; }

					WeightBundle bundle(uint32_t expert) const
					{
						WeightBundle wb{};
						wb.format     = WeightFormat::MlxAffine;
						wb.ggml_type  = GgmlType::Unknown;
						wb.n_planes   = 3u;
						wb.bits       = spec->bits;
						wb.group_size = spec->gs;
						wb.planes[0] = WeightPlane{
							reinterpret_cast<const uint8_t *>(w_words.data()) +
								static_cast<size_t>(expert) * exp_stride_0(),
							exp_stride_0(), static_cast<uint32_t>(w_rb), exp_stride_0(),
							PlaneDtype::U32, PlaneLayout::RowMajor};
						wb.planes[1] = WeightPlane{
							s_bytes.data() + static_cast<size_t>(expert) * exp_stride_1(),
							exp_stride_1(), static_cast<uint32_t>(s_rb), exp_stride_1(),
							spec->scale_dt, PlaneLayout::RowMajor};
						wb.planes[2] = WeightPlane{
							b_bytes.data() + static_cast<size_t>(expert) * exp_stride_2(),
							exp_stride_2(), static_cast<uint32_t>(b_rb), exp_stride_2(),
							spec->bias_dt, PlaneLayout::RowMajor};
						return wb;
					}

					void init(const MlxQuantSpec &sp, uint32_t k, uint32_t r, uint32_t experts,
						  std::mt19937 &rng,
						  const decltype(write_mlx_scalar) &wr)
					{
						spec = &sp;
						K    = k;
						R    = r;
						E    = experts;
						uint64_t w_cols = 0u;
						(void)mlx_affine_row_words(K, sp.bits, w_cols);
						w_rb = static_cast<size_t>(w_cols) * sizeof(uint32_t);
						const uint32_t n_grp = K / sp.gs;
						s_rb = static_cast<size_t>(n_grp) * plane_dtype_bytes(sp.scale_dt);
						b_rb = static_cast<size_t>(n_grp) * plane_dtype_bytes(sp.bias_dt);

						w_words.resize(static_cast<size_t>(E) * R * static_cast<size_t>(w_cols));
						for (uint32_t &w : w_words)
							w = static_cast<uint32_t>(rng());
						s_bytes.resize(static_cast<size_t>(E) * R * s_rb);
						b_bytes.resize(static_cast<size_t>(E) * R * b_rb);

						const uint32_t qmax = (1u << sp.bits) - 1u;
						const double qstd = std::sqrt(
							(static_cast<double>(qmax + 1u) * (qmax + 1u) - 1.0) / 12.0);
						const float base_sc = static_cast<float>(kTargetRms / qstd);
						std::uniform_real_distribution<float> mag(0.5f, 1.5f);
						std::uniform_real_distribution<float> bj(-0.01f, 0.01f);
						const size_t tot_g = static_cast<size_t>(E) * R * n_grp;
						for (size_t g = 0u; g < tot_g; g++) {
							float sc = base_sc * mag(rng);
							if ((rng() & 3u) == 0u)
								sc = -sc;
							const float bi = -sc * 0.5f * static_cast<float>(qmax) + bj(rng);
							wr(s_bytes.data(), g, sp.scale_dt, sc);
							wr(b_bytes.data(), g, sp.bias_dt, bi);
						}
						dq.assign(static_cast<size_t>(E) * R * K, 0.0f);
						for (uint32_t e = 0u; e < E; e++) {
							const WeightBundle wb = bundle(e);
							for (uint32_t row_i = 0u; row_i < R; row_i++)
								dequant_weight_row(wb, row_i, K,
										   dq.data() +
											   (static_cast<size_t>(e) * R + row_i) * K);
						}
					}

					const float *row(uint32_t r, uint32_t e = 0u) const
					{
						return dq.data() + (static_cast<size_t>(e) * R + r) * K;
					}

					MetalWeight to_weight(id<MTLDevice> d) const
					{
						MetalWeight w;
						w.format           = WeightFormat::MlxAffine;
						w.type             = GgmlType::Unknown;
						w.n_planes         = 3u;
						w.bits             = spec->bits;
						w.group_size       = spec->gs;
						w.K                = K;
						w.R                = R;
						w.row_bytes[0]     = static_cast<uint32_t>(w_rb);
						w.row_bytes[1]     = static_cast<uint32_t>(s_rb);
						w.row_bytes[2]     = static_cast<uint32_t>(b_rb);
						w.plane_dtypes[0]  = PlaneDtype::U32;
						w.plane_dtypes[1]  = spec->scale_dt;
						w.plane_dtypes[2]  = spec->bias_dt;
						w.plane_layouts[0] = PlaneLayout::RowMajor;
						w.plane_layouts[1] = PlaneLayout::RowMajor;
						w.plane_layouts[2] = PlaneLayout::RowMajor;
						w.plane_bytes[0]   = exp_stride_0();
						w.plane_bytes[1]   = exp_stride_1();
						w.plane_bytes[2]   = exp_stride_2();
						w.bufs[0]          = new_buf(d, w_words.data(), exp_stride_0());
						w.bufs[1]          = new_buf(d, s_bytes.data(), exp_stride_1());
						w.bufs[2]          = new_buf(d, b_bytes.data(), exp_stride_2());
						return w;
					}

					MetalExpertWeight to_experts(id<MTLDevice> d, uint32_t first, uint32_t count) const
					{
						MetalExpertWeight w;
						w.format           = WeightFormat::MlxAffine;
						w.type             = GgmlType::Unknown;
						w.n_planes         = 3u;
						w.bits             = spec->bits;
						w.group_size       = spec->gs;
						w.K                = K;
						w.R                = R;
						w.n_experts        = count;
						w.row_bytes[0]     = static_cast<uint32_t>(w_rb);
						w.row_bytes[1]     = static_cast<uint32_t>(s_rb);
						w.row_bytes[2]     = static_cast<uint32_t>(b_rb);
						w.plane_dtypes[0]  = PlaneDtype::U32;
						w.plane_dtypes[1]  = spec->scale_dt;
						w.plane_dtypes[2]  = spec->bias_dt;
						w.plane_layouts[0] = PlaneLayout::RowMajor;
						w.plane_layouts[1] = PlaneLayout::RowMajor;
						w.plane_layouts[2] = PlaneLayout::RowMajor;
						w.expert_stride[0] = exp_stride_0();
						w.expert_stride[1] = exp_stride_1();
						w.expert_stride[2] = exp_stride_2();
						w.plane_bytes[0]   = exp_stride_0() * count;
						w.plane_bytes[1]   = exp_stride_1() * count;
						w.plane_bytes[2]   = exp_stride_2() * count;
						w.bufs[0]          = new_buf(
							d,
							reinterpret_cast<const uint8_t *>(w_words.data()) +
								static_cast<size_t>(first) * exp_stride_0(),
							exp_stride_0() * count);
						w.bufs[1]          = new_buf(
							d, s_bytes.data() + static_cast<size_t>(first) * exp_stride_1(),
							exp_stride_1() * count);
						w.bufs[2]          = new_buf(
							d, b_bytes.data() + static_cast<size_t>(first) * exp_stride_2(),
							exp_stride_2() * count);
						return w;
					}
				};

				auto within_mlx = [&](const Err &e, bool mc) {
					return e.finite && e.max_abs < 2e-3 && within(e, mc);
				};

				const uint32_t kBits[6]   = {2u, 3u, 4u, 5u, 6u, 8u};
				const uint32_t kGs[3]     = {32u, 64u, 128u};
				const PlaneDtype kDts[3]  = {PlaneDtype::F16, PlaneDtype::BF16, PlaneDtype::F32};
				const char *kDtNames[3]   = {"F16", "BF16", "F32"};
				double worst_scalar = 0.0, worst_mc = 0.0;

				for (uint32_t bi = 0u; bi < 6u; bi++) {
					for (uint32_t gi = 0u; gi < 3u; gi++) {
						const uint32_t idx = bi * 3u + gi;
						const uint32_t si  = (idx / 3u) % 3u;
						const uint32_t bdi = idx % 3u;
						MlxQuantSpec sp{};
						sp.bits     = kBits[bi];
						sp.gs       = kGs[gi];
						sp.scale_dt = kDts[si];
						sp.bias_dt  = kDts[bdi];
						std::snprintf(sp.name, sizeof(sp.name), "q%u_g%u_%s_%s",
							      sp.bits, sp.gs, kDtNames[si], kDtNames[bdi]);
						std::mt19937 rng(0xA1F0u + idx * 97u);

						/* 1. embed_lookup_mlx (inline + buffer token IDs) */
						{
							const uint32_t K = 256u, V = 24u, n = 12u;
							HostMlxQuant h;
							h.init(sp, K, V, 1u, rng, write_mlx_scalar);
							MetalWeight w = h.to_weight(env.dev);
							REQUIRE_T(env.reg->supports_weight(w), sp, "MLX embed weight supported");
							std::vector<int32_t> ids(n);
							for (int32_t &id : ids)
								id = static_cast<int32_t>(rng() % V);
							std::vector<float> ref(static_cast<size_t>(n) * K);
							for (uint32_t t = 0u; t < n; t++)
								std::memcpy(ref.data() + static_cast<size_t>(t) * K,
									    h.row(static_cast<uint32_t>(ids[t])),
									    K * sizeof(float));
							id<MTLBuffer> ids_buf = new_buf(env.dev, ids.data(),
											ids.size() * sizeof(int32_t));
							id<MTLBuffer> out     = new_buf(
								env.dev, nullptr, (ref.size() + kSentinelTail) * sizeof(float));
							for (int fb = 0; fb < 2; fb++) {
								fill_sentinel(out);
								int rc = -1;
								const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
									return env.reg->encode_embed(
										enc, w, fb ? nullptr : ids.data(),
										fb ? ids_buf : nil, out, n, K);
								}, &rc);
								REQUIRE_T(ok && rc == 0, sp, "MLX embed completed");
								REQUIRE_T(written_exactly(out, ref.size()), sp,
									  "MLX embed wrote exact bounds");
								const Err e = compare(static_cast<const float *>([out contents]),
										      ref.data(), ref.size());
								REQUIRE_T(e.finite && e.max_abs <= kDecodeMaxAbs, sp,
									  "MLX embed matches CPU");
							}
							[ids_buf release];
							[out release];
							w.release();
						}

						/* 2. Dense matmul: nt=1 scalar, nt=4 scalar, nt=48 Wmma & Mpp */
						{
							struct Shape { uint32_t K, R; };
							const Shape shapes[] = {{256u, 70u}, {384u, 131u}};
							struct Run { uint32_t n; MatmulPath path; bool mc; };
							std::vector<Run> runs = {
								{ 1u, MatmulPath::Scalar, false},
								{ 4u, MatmulPath::Scalar, false},
								{48u, MatmulPath::Wmma,   true },
							};
							if (env.have_mpp)
								runs.push_back({48u, MatmulPath::Mpp, true});
							id<MTLBuffer> dummy = new_buf(env.dev, nullptr, 64u);
							for (const Shape &sh : shapes) {
								HostMlxQuant h;
								h.init(sp, sh.K, sh.R, 1u, rng, write_mlx_scalar);
								MetalWeight w = h.to_weight(env.dev);
								REQUIRE_T(env.reg->supports_weight(w), sp, "MLX dense supported");
								const std::vector<float> x = random_floats(
									rng, static_cast<size_t>(48u + 1u) * sh.K, 1.0f);
								const std::vector<float> bias = random_floats(rng, sh.R, 1.0f);
								id<MTLBuffer> x_buf = new_buf(env.dev, x.data(),
											      x.size() * sizeof(float));
								id<MTLBuffer> b_buf = new_buf(env.dev, bias.data(),
											      bias.size() * sizeof(float));
								id<MTLBuffer> y_buf = new_buf(
									env.dev, nullptr,
									(static_cast<size_t>(48u) * sh.R + kSentinelTail) * sizeof(float));
								for (const Run &run : runs) {
									for (int wb = 0; wb < 2; wb++) {
										const uint32_t x_row0 = wb ? 1u : 0u;
										const size_t n_out    = static_cast<size_t>(run.n) * sh.R;
										fill_sentinel(y_buf);
										int rc = -1;
										const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
											return env.reg->encode_matmul(
												enc, x_buf,
												static_cast<size_t>(x_row0) * sh.K * sizeof(float),
												run.n, w, wb ? b_buf : nil, dummy, y_buf, run.path);
										}, &rc);
										REQUIRE_T(ok && rc == 0, sp, "MLX matmul completed");
										REQUIRE_T(written_exactly(y_buf, n_out), sp,
											  "MLX matmul wrote exact bounds");
										const std::vector<float> ref = ref_matmul(
											x.data() + static_cast<size_t>(x_row0) * sh.K,
											run.n, h.dq.data(), sh.R, sh.K,
											wb ? bias.data() : nullptr);
										const Err e = compare(
											static_cast<const float *>([y_buf contents]),
											ref.data(), n_out);
										double &worst = run.mc ? worst_mc : worst_scalar;
										worst = std::max(worst, e.max_abs);
										if (!within_mlx(e, run.mc))
											std::fprintf(stderr,
												     "  %s matmul n=%u path=%s bias=%d: max_abs=%.3e rel_l2=%.3e\n",
												     sp.name, run.n, matmul_path_name(run.path),
												     wb, e.max_abs, e.rel_l2);
										REQUIRE_T(within_mlx(e, run.mc), sp, "MLX matmul matches CPU");
									}
								}
								[x_buf release];
								[b_buf release];
								[y_buf release];
								w.release();
							}
							[dummy release];
						}

						/* 3. Per-token MoE gate_up (separate + fused) & moe_down */
						{
							const uint32_t K = 256u, DFF = 128u, E = 4u, exp_start = 1u, exp_end = 3u;
							const uint32_t n_tokens = 3u, top_k = 2u, n_local = exp_end - exp_start;
							const std::vector<int32_t> ids = {0, 1, 2, 1, 0, 3};
							const std::vector<float>   wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};
							const std::vector<float>   x   = random_floats(
								rng, static_cast<size_t>(n_tokens) * K, 1.0f);
							HostMlxQuant hg, hu, hgu, hd;
							hg.init(sp, K, DFF, E, rng, write_mlx_scalar);
							hu.init(sp, K, DFF, E, rng, write_mlx_scalar);
							hgu.init(sp, K, 2u * DFF, E, rng, write_mlx_scalar);
							hd.init(sp, DFF, K, E, rng, write_mlx_scalar);
							MetalExpertWeight mg  = hg.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight mu  = hu.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight mgu = hgu.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight md  = hd.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight none{};
							REQUIRE_T(env.reg->supports_expert_weight(mg) &&
								  env.reg->supports_expert_weight(mu) &&
								  env.reg->supports_expert_weight(mgu) &&
								  env.reg->supports_expert_weight(md),
								  sp, "MLX expert weights supported");
							id<MTLBuffer> x_buf   = new_buf(env.dev, x.data(), x.size() * sizeof(float));
							id<MTLBuffer> eid_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
							id<MTLBuffer> ew_buf  = new_buf(env.dev, wts.data(), wts.size() * sizeof(float));
							const size_t n_act    = static_cast<size_t>(n_tokens) * top_k * DFF;
							const size_t n_out    = static_cast<size_t>(n_tokens) * K;
							id<MTLBuffer> act_buf = new_buf(env.dev, nullptr,
											(n_act + kSentinelTail) * sizeof(float));
							id<MTLBuffer> out_buf = new_buf(env.dev, nullptr,
											(n_out + kSentinelTail) * sizeof(float));
							for (int fused = 0; fused < 2; fused++) {
								std::memset([act_buf contents], 0, [act_buf length]);
								fill_sentinel(out_buf);
								int rc_gu = -1, rc_dn = -1;
								const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
									rc_gu = env.reg->encode_moe_gate_up(
										enc, x_buf, fused ? mgu : mg, fused ? none : mu,
										fused != 0, eid_buf, act_buf, n_tokens, top_k,
										K, DFF, exp_start, exp_end);
									if (rc_gu != 0)
										return rc_gu;
									rc_dn = env.reg->encode_moe_down(
										enc, act_buf, md, eid_buf, ew_buf, out_buf,
										n_tokens, top_k, DFF, K, exp_start, exp_end);
									return rc_dn;
								}, nullptr);
								REQUIRE_T(ok && rc_gu == 0 && rc_dn == 0, sp, "MLX MoE decode completed");
								REQUIRE_T(written_exactly(out_buf, n_out), sp, "MLX MoE down exact bounds");
								std::vector<float> ref_act(n_act, 0.0f);
								std::vector<float> ref_out(n_out, 0.0f);
								for (uint32_t t = 0u; t < n_tokens; t++) {
									const float *xt = x.data() + static_cast<size_t>(t) * K;
									for (uint32_t s = 0u; s < top_k; s++) {
										const uint32_t tk = t * top_k + s;
										const int32_t eid = ids[tk];
										if (eid < static_cast<int32_t>(exp_start) ||
										    eid >= static_cast<int32_t>(exp_end))
											continue;
										const uint32_t e = static_cast<uint32_t>(eid);
										for (uint32_t r = 0u; r < DFF; r++) {
											const float *gr = fused ? hgu.row(r, e) : hg.row(r, e);
											const float *ur = fused ? hgu.row(DFF + r, e) : hu.row(r, e);
											const float g = static_cast<float>(dot_ref(gr, xt, K));
											const float u = static_cast<float>(dot_ref(ur, xt, K));
											ref_act[static_cast<size_t>(tk) * DFF + r] = silu_ref(g) * u;
										}
										for (uint32_t r = 0u; r < K; r++) {
											const float dv = static_cast<float>(dot_ref(
												hd.row(r, e),
												ref_act.data() + static_cast<size_t>(tk) * DFF,
												DFF));
											ref_out[static_cast<size_t>(t) * K + r] += wts[tk] * dv;
										}
									}
								}
								const Err eo = compare(static_cast<const float *>([out_buf contents]),
										       ref_out.data(), n_out);
								worst_scalar = std::max(worst_scalar, eo.max_abs);
								REQUIRE_T(within_mlx(eo, false), sp, "MLX MoE decode matches CPU");
							}
							[x_buf release];
							[eid_buf release];
							[ew_buf release];
							[act_buf release];
							[out_buf release];
							mg.release();
							mu.release();
							mgu.release();
							md.release();
						}

						/* 4. Grouped MoE gate_up & down (Wmma & Mpp) */
						{
							const uint32_t E = 4u, exp_start = 1u, exp_end = 3u;
							const uint32_t n_tokens = 160u, top_k = 2u, n_local = exp_end - exp_start;
							const uint32_t K = 256u, d_ff = 128u, R = 260u;
							std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
							for (int32_t &id : ids)
								id = static_cast<int32_t>(rng() % E);
							HostMlxQuant hg, hu, hgu, hd;
							hg.init(sp, K, d_ff, E, rng, write_mlx_scalar);
							hu.init(sp, K, d_ff, E, rng, write_mlx_scalar);
							hgu.init(sp, K, 2u * d_ff, E, rng, write_mlx_scalar);
							hd.init(sp, d_ff, R, E, rng, write_mlx_scalar);
							MetalExpertWeight mg  = hg.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight mu  = hu.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight mgu = hgu.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight md  = hd.to_experts(env.dev, exp_start, n_local);
							MetalExpertWeight none{};
							REQUIRE_T(env.reg->supports_grouped_moe_layer(mg, mu, false, md, n_tokens * top_k),
								  sp, "MLX grouped MoE supported");
							MoeGroupCpuResult g0;
							REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end,
										       METAL_MATMUL_BM_MMA, g0) == 0,
								  sp, "grouped tokens oracle");
							const uint32_t rows = g0.total_routed;
							const std::vector<float> sx  = random_floats(rng, static_cast<size_t>(rows) * K, 1.0f);
							const std::vector<float> act = random_floats(rng, static_cast<size_t>(rows) * d_ff, 1.0f);
							const size_t n_act = static_cast<size_t>(rows) * d_ff;
							const size_t n_out = static_cast<size_t>(rows) * R;
							std::vector<float> ref_sep(n_act, 0.0f), ref_fus(n_act, 0.0f), ref_dn(n_out, 0.0f);
							for (uint32_t le = 0u; le < n_local; le++) {
								const uint32_t e = exp_start + le;
								for (uint32_t i = g0.expert_offsets[le]; i < g0.expert_offsets[le + 1u]; i++) {
									const float *xi = sx.data() + static_cast<size_t>(i) * K;
									for (uint32_t c = 0u; c < d_ff; c++) {
										const float gs_v = static_cast<float>(dot_ref(hg.row(c, e), xi, K));
										const float us_v = static_cast<float>(dot_ref(hu.row(c, e), xi, K));
										ref_sep[static_cast<size_t>(i) * d_ff + c] = silu_ref(gs_v) * us_v;
										const float gf_v = static_cast<float>(dot_ref(hgu.row(c, e), xi, K));
										const float uf_v = static_cast<float>(dot_ref(hgu.row(d_ff + c, e), xi, K));
										ref_fus[static_cast<size_t>(i) * d_ff + c] = silu_ref(gf_v) * uf_v;
									}
									const float *ai = act.data() + static_cast<size_t>(i) * d_ff;
									for (uint32_t c = 0u; c < R; c++)
										ref_dn[static_cast<size_t>(i) * R + c] =
											static_cast<float>(dot_ref(hd.row(c, e), ai, d_ff));
								}
							}
							for (const GroupedPath &gp : grouped_paths(env.have_mpp)) {
								MoeGroupCpuResult g;
								REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, exp_start, exp_end,
											       gp.tile_m, g) == 0,
									  sp, "grouped tokens per-path oracle");
								std::vector<MetalMoeTileDesc> tiles(g.tile_map.size());
								std::memcpy(tiles.data(), g.tile_map.data(),
									    tiles.size() * sizeof(MetalMoeTileDesc));
								MetalMoeIndirectArgs ia{};
								ia.gate_up[0] = (d_ff + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
								ia.gate_up[1] = static_cast<uint32_t>(tiles.size());
								ia.gate_up[2] = 1u;
								ia.down[0]    = (R + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
								ia.down[1]    = static_cast<uint32_t>(tiles.size());
								ia.down[2]    = 1u;
								id<MTLBuffer> sx_buf  = new_buf(env.dev, sx.data(), sx.size() * sizeof(float));
								id<MTLBuffer> ai_buf  = new_buf(env.dev, act.data(), act.size() * sizeof(float));
								id<MTLBuffer> tm_buf  = new_buf(env.dev, tiles.data(),
												tiles.size() * sizeof(MetalMoeTileDesc));
								id<MTLBuffer> ia_buf  = new_buf(env.dev, &ia, sizeof(ia));
								id<MTLBuffer> act_buf = new_buf(env.dev, nullptr,
												(n_act + kSentinelTail) * sizeof(float));
								id<MTLBuffer> out_buf = new_buf(env.dev, nullptr,
												(n_out + kSentinelTail) * sizeof(float));
								for (int fused = 0; fused < 2; fused++) {
									fill_sentinel(act_buf);
									int rc = -1;
									const bool ok = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
										return env.reg->encode_moe_grouped_gate_up(
											enc, sx_buf, fused ? mgu : mg, fused ? none : mu,
											fused != 0, tm_buf, ia_buf, act_buf, K, d_ff,
											gp.path);
									}, &rc);
									REQUIRE_T(ok && rc == 0, sp, "MLX grouped gate_up completed");
									REQUIRE_T(written_exactly(act_buf, n_act), sp,
										  "MLX grouped gate_up exact bounds");
									const Err ea = compare(static_cast<const float *>([act_buf contents]),
											       fused ? ref_fus.data() : ref_sep.data(), n_act);
									worst_mc = std::max(worst_mc, ea.max_abs);
									REQUIRE_T(within_mlx(ea, true), sp, "MLX grouped gate_up matches CPU");
								}
								fill_sentinel(out_buf);
								int rc_dn = -1;
								const bool ok_dn = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
									return env.reg->encode_moe_grouped_down(
										enc, ai_buf, md, tm_buf, ia_buf, out_buf, d_ff, R, gp.path);
								}, &rc_dn);
								REQUIRE_T(ok_dn && rc_dn == 0, sp, "MLX grouped down completed");
								REQUIRE_T(written_exactly(out_buf, n_out), sp,
									  "MLX grouped down exact bounds");
								const Err ed = compare(static_cast<const float *>([out_buf contents]),
										       ref_dn.data(), n_out);
								worst_mc = std::max(worst_mc, ed.max_abs);
								REQUIRE_T(within_mlx(ed, true), sp, "MLX grouped down matches CPU");
								[sx_buf release];
								[ai_buf release];
								[tm_buf release];
								[ia_buf release];
								[act_buf release];
								[out_buf release];
							}
							mg.release();
							mu.release();
							mgu.release();
							md.release();
						}
					}
				}
				std::printf("[PASS] MLX Affine 18 variants ({2,3,4,5,6,8}-bit x {32,64,128}, F16/BF16/F32) "
					    "embed/dense/MoE/grouped parity (scalar=%.3e, mc=%.3e)\n",
					    worst_scalar, worst_mc);

				/* 5. Mixed-precision MoE: same bits + different gs vs different bits */
				{
					const uint32_t K = 256u, d_ff = 128u, E = 2u;
					const uint32_t n_tokens = 96u, top_k = 1u;
					std::mt19937 rng(0x5A1Eu);
					std::vector<int32_t> ids(n_tokens);
					for (uint32_t t = 0u; t < n_tokens; t++)
						ids[t] = static_cast<int32_t>(t % E);
					const std::vector<float> x = random_floats(rng, static_cast<size_t>(n_tokens) * K, 1.0f);

					/* 5a. Same bits, different group_size (gate=32, up=128) across all 6 bit widths */
					for (uint32_t bits : kBits) {
						MlxQuantSpec gs_sp{bits, 32u, PlaneDtype::F16, PlaneDtype::BF16, "same_bits_g32"};
						MlxQuantSpec us_sp{bits, 128u, PlaneDtype::BF16, PlaneDtype::F32, "same_bits_g128"};
						MlxQuantSpec ds_sp{bits, 64u, PlaneDtype::F16, PlaneDtype::F16, "same_bits_g64"};
						HostMlxQuant hg, hu, hd;
						hg.init(gs_sp, K, d_ff, E, rng, write_mlx_scalar);
						hu.init(us_sp, K, d_ff, E, rng, write_mlx_scalar);
						hd.init(ds_sp, d_ff, K, E, rng, write_mlx_scalar);
						MetalExpertWeight mg = hg.to_experts(env.dev, 0u, E);
						MetalExpertWeight mu = hu.to_experts(env.dev, 0u, E);
						MetalExpertWeight md = hd.to_experts(env.dev, 0u, E);
						REQUIRE_T(env.reg->supports_grouped_moe_layer(mg, mu, false, md, n_tokens),
							  gs_sp, "same-bits diff-gs must be accepted by grouped MoE");

						/* Per-token gate_up */
						id<MTLBuffer> x_buf   = new_buf(env.dev, x.data(), x.size() * sizeof(float));
						id<MTLBuffer> eid_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
						const size_t n_act    = static_cast<size_t>(n_tokens) * d_ff;
						id<MTLBuffer> act_buf = new_buf(env.dev, nullptr,
										(n_act + kSentinelTail) * sizeof(float));
						fill_sentinel(act_buf);
						int rc_pt = -1;
						const bool ok_pt = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
							return env.reg->encode_moe_gate_up(enc, x_buf, mg, mu, false, eid_buf, act_buf,
											   n_tokens, top_k, K, d_ff, 0u, E);
						}, &rc_pt);
						REQUIRE_T(ok_pt && rc_pt == 0, gs_sp, "same-bits diff-gs per-token gate_up");
						std::vector<float> ref_pt(n_act, 0.0f);
						for (uint32_t t = 0u; t < n_tokens; t++) {
							const uint32_t e = static_cast<uint32_t>(ids[t]);
							const float *xt  = x.data() + static_cast<size_t>(t) * K;
							for (uint32_t r = 0u; r < d_ff; r++) {
								const float gv = static_cast<float>(dot_ref(hg.row(r, e), xt, K));
								const float uv = static_cast<float>(dot_ref(hu.row(r, e), xt, K));
								ref_pt[static_cast<size_t>(t) * d_ff + r] = silu_ref(gv) * uv;
							}
						}
						const Err e_pt = compare(static_cast<const float *>([act_buf contents]),
									 ref_pt.data(), n_act);
						REQUIRE_T(within_mlx(e_pt, false), gs_sp, "same-bits diff-gs per-token matches CPU");

						/* Grouped gate_up across Wmma & Mpp */
						for (const GroupedPath &gp : grouped_paths(env.have_mpp)) {
							MoeGroupCpuResult g;
							REQUIRE_T(moe_group_tokens_cpu(ids.data(), n_tokens, top_k, 0u, E, gp.tile_m, g) == 0,
								  gs_sp, "same-bits diff-gs grouping");
							std::vector<MetalMoeTileDesc> tiles(g.tile_map.size());
							std::memcpy(tiles.data(), g.tile_map.data(),
								    tiles.size() * sizeof(MetalMoeTileDesc));
							std::vector<float> sx(static_cast<size_t>(g.total_routed) * K);
							std::vector<float> ref_grp(static_cast<size_t>(g.total_routed) * d_ff);
							for (uint32_t le = 0u; le < E; le++) {
								for (uint32_t i = g.expert_offsets[le]; i < g.expert_offsets[le + 1u]; i++) {
									const uint32_t orig_t = g.sorted_tok_idx[i];
									const float *xt       = x.data() + static_cast<size_t>(orig_t) * K;
									std::memcpy(sx.data() + static_cast<size_t>(i) * K, xt,
										    K * sizeof(float));
									for (uint32_t c = 0u; c < d_ff; c++) {
										const float gv = static_cast<float>(dot_ref(hg.row(c, le), xt, K));
										const float uv = static_cast<float>(dot_ref(hu.row(c, le), xt, K));
										ref_grp[static_cast<size_t>(i) * d_ff + c] = silu_ref(gv) * uv;
									}
								}
							}
							MetalMoeIndirectArgs ia{};
							ia.gate_up[0] = (d_ff + METAL_MATMUL_BN - 1u) / METAL_MATMUL_BN;
							ia.gate_up[1] = static_cast<uint32_t>(tiles.size());
							ia.gate_up[2] = 1u;
							id<MTLBuffer> sx_buf = new_buf(env.dev, sx.data(), sx.size() * sizeof(float));
							id<MTLBuffer> tm_buf = new_buf(env.dev, tiles.data(),
										       tiles.size() * sizeof(MetalMoeTileDesc));
							id<MTLBuffer> ia_buf = new_buf(env.dev, &ia, sizeof(ia));
							fill_sentinel(act_buf);
							int rc_g = -1;
							const bool ok_g = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
								return env.reg->encode_moe_grouped_gate_up(
									enc, sx_buf, mg, mu, false, tm_buf, ia_buf, act_buf,
									K, d_ff, gp.path);
							}, &rc_g);
							REQUIRE_T(ok_g && rc_g == 0, gs_sp, "same-bits diff-gs grouped gate_up");
							const Err e_g = compare(static_cast<const float *>([act_buf contents]),
										ref_grp.data(), ref_grp.size());
							REQUIRE_T(within_mlx(e_g, true), gs_sp, "same-bits diff-gs grouped matches CPU");
							[sx_buf release];
							[tm_buf release];
							[ia_buf release];
						}
						[x_buf release];
						[eid_buf release];
						[act_buf release];
						mg.release();
						mu.release();
						md.release();
					}

					/* 5b. Different bits: generic per-token succeeds, grouped MoE vetoes with -ENOTSUP */
					const struct { uint32_t gb, gg, ub, ug; } kDiffPairs[] = {
						{2u, 64u, 5u, 32u},
						{3u, 128u, 6u, 64u},
						{8u, 32u, 4u, 128u},
					};
					for (const auto &dp : kDiffPairs) {
						MlxQuantSpec gs_sp{dp.gb, dp.gg, PlaneDtype::F16, PlaneDtype::BF16, "diff_bits_g"};
						MlxQuantSpec us_sp{dp.ub, dp.ug, PlaneDtype::F32, PlaneDtype::F16, "diff_bits_u"};
						HostMlxQuant hg, hu;
						hg.init(gs_sp, K, d_ff, E, rng, write_mlx_scalar);
						hu.init(us_sp, K, d_ff, E, rng, write_mlx_scalar);
						MetalExpertWeight mg = hg.to_experts(env.dev, 0u, E);
						MetalExpertWeight mu = hu.to_experts(env.dev, 0u, E);
						REQUIRE_T(!env.reg->supports_grouped_moe_layer(mg, mu, false, mg, n_tokens),
							  gs_sp, "diff-bits must veto grouped MoE");
						id<MTLBuffer> x_buf   = new_buf(env.dev, x.data(), x.size() * sizeof(float));
						id<MTLBuffer> eid_buf = new_buf(env.dev, ids.data(), ids.size() * sizeof(int32_t));
						id<MTLBuffer> tm_buf  = new_buf(env.dev, nullptr, sizeof(MetalMoeTileDesc));
						id<MTLBuffer> ia_buf  = new_buf(env.dev, nullptr, sizeof(MetalMoeIndirectArgs));
						const size_t n_act    = static_cast<size_t>(n_tokens) * d_ff;
						id<MTLBuffer> act_buf = new_buf(env.dev, nullptr,
										(n_act + kSentinelTail) * sizeof(float));
						int rc_veto = 0;
						gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
							return env.reg->encode_moe_grouped_gate_up(
								enc, x_buf, mg, mu, false, tm_buf, ia_buf, act_buf,
								K, d_ff, MatmulPath::Wmma);
						}, &rc_veto);
						REQUIRE_T(rc_veto == -ENOTSUP, gs_sp, "diff-bits grouped gate_up returns -ENOTSUP");
						fill_sentinel(act_buf);
						int rc_gen = -1;
						const bool ok_gen = gpu_run(env.queue, [&](id<MTLComputeCommandEncoder> enc) {
							return env.reg->encode_moe_gate_up(enc, x_buf, mg, mu, false, eid_buf,
											   act_buf, n_tokens, top_k, K, d_ff, 0u, E);
						}, &rc_gen);
						REQUIRE_T(ok_gen && rc_gen == 0, gs_sp, "diff-bits generic per-token gate_up");
						std::vector<float> ref_gen(n_act, 0.0f);
						for (uint32_t t = 0u; t < n_tokens; t++) {
							const uint32_t e = static_cast<uint32_t>(ids[t]);
							const float *xt  = x.data() + static_cast<size_t>(t) * K;
							for (uint32_t r = 0u; r < d_ff; r++) {
								const float gv = static_cast<float>(dot_ref(hg.row(r, e), xt, K));
								const float uv = static_cast<float>(dot_ref(hu.row(r, e), xt, K));
								ref_gen[static_cast<size_t>(t) * d_ff + r] = silu_ref(gv) * uv;
							}
						}
						const Err e_gen = compare(static_cast<const float *>([act_buf contents]),
									  ref_gen.data(), n_act);
						REQUIRE_T(within_mlx(e_gen, false), gs_sp, "diff-bits generic matches CPU");
						[x_buf release];
						[eid_buf release];
						[tm_buf release];
						[ia_buf release];
						[act_buf release];
						mg.release();
						mu.release();
					}

					/* 5c. Negative live supports_weight / supports_expert_weight rejections */
					{
						MlxQuantSpec valid_sp{5u, 64u, PlaneDtype::F16, PlaneDtype::F16, "neg_base"};
						HostMlxQuant h;
						h.init(valid_sp, 128u, 16u, 1u, rng, write_mlx_scalar);
						MetalWeight w_bad = h.to_weight(env.dev);
						REQUIRE_T(env.reg->supports_weight(w_bad), valid_sp, "baseline valid MLX weight");
						w_bad.bits = 7u;
						REQUIRE_T(!env.reg->supports_weight(w_bad), valid_sp, "rejects bits=7");
						w_bad.bits = 5u;
						w_bad.group_size = 16u;
						REQUIRE_T(!env.reg->supports_weight(w_bad), valid_sp, "rejects gs=16");
						w_bad.group_size = 64u;
						w_bad.row_bytes[0] -= 4u;
						REQUIRE_T(!env.reg->supports_weight(w_bad), valid_sp, "rejects short row_bytes[0]");
						w_bad.release();
					}
				}
				std::printf("[PASS] MLX Affine mixed-precision MoE (same-bits diff-gs grouped, "
					    "diff-bits generic + veto, negative checks)\n");
			};
			run_mlx_parity();
			test_matmul_blocks_parity(env);
		}
	}
	if (queue != nil)
		[queue release];
	if (lib4 != nil)
		[lib4 release];
	[lib31 release];
}

} /* namespace */

int main()
{
	using namespace cinder;

	@autoreleasepool {
		/* 1. Built-in GgmlBlock and MlxAffine validate_bundle() & RowMajor enforcement */
		MetalQuantRegistry reg;

		WeightBundle wb_gg{};
		wb_gg.format              = WeightFormat::GgmlBlock;
		wb_gg.ggml_type           = GgmlType::Q4_0;
		wb_gg.n_planes            = 1u;
		wb_gg.planes[0].row_bytes = 72u; /* K=128 Q4_0 */
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == 0, "valid GGML bundle");
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, true) == 0, "valid GGML expert bundle");

		wb_gg.planes[0].layout = PlaneLayout::Tiled2D;
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == -EINVAL,
		      "GGML rejects Tiled2D layout");
		wb_gg.planes[0].layout = PlaneLayout::RowMajor;
		wb_gg.ggml_type        = GgmlType::Unknown;
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == -ENOTSUP,
		      "GGML rejects Unknown GgmlType");

		/* Q2_K / Q3_K / IQ3_XXS / IQ3_S / IQ4_XS: 256-element super-block rows */
		for (const QuantSpec &sp : kLowBitSpecs) {
			WeightBundle wb_lb{};
			wb_lb.format              = WeightFormat::GgmlBlock;
			wb_lb.ggml_type           = sp.type;
			wb_lb.n_planes            = 1u;
			wb_lb.planes[0].row_bytes = static_cast<uint32_t>(ggml_row_nbytes(sp.type, 512u));
			CHECK(reg.validate_bundle(wb_lb, 512u, 16u, false) == 0, sp.name);
			CHECK(reg.validate_bundle(wb_lb, 512u, 16u, true) == 0, sp.name);
			const uint32_t bad_k = static_cast<uint32_t>(512u - ggml_block_size(sp.type) / 2u);
			CHECK(reg.validate_bundle(wb_lb, bad_k, 16u, false) == -EINVAL,
			      "GGML rejects K not divisible by block size");
			wb_lb.planes[0].row_bytes -= 1u;
			CHECK(reg.validate_bundle(wb_lb, 512u, 16u, false) == -EINVAL,
			      "low-bit GGML rejects a row_bytes shorter than the K/256 super-blocks");
		}

		/* 2-plane global scale validation (2D + 3D shared/per-expert + negative guards) */
		{
			WeightBundle wb_gs{};
			wb_gs.format                  = WeightFormat::GgmlBlock;
			wb_gs.ggml_type               = GgmlType::Q4_1;
			wb_gs.n_planes                = 2u;
			wb_gs.format_flags            = kGgmlFlagHasGlobalScale;
			wb_gs.materialized            = false;
			wb_gs.planes[0].dtype         = PlaneDtype::RawBlock;
			wb_gs.planes[0].layout        = PlaneLayout::RowMajor;
			wb_gs.planes[0].row_bytes     = static_cast<uint32_t>(ggml_row_nbytes(GgmlType::Q4_1, 256u));
			wb_gs.planes[1].dtype         = PlaneDtype::F32;
			wb_gs.planes[1].layout        = PlaneLayout::InputVec;
			wb_gs.planes[1].row_bytes     = 0u;
			wb_gs.planes[1].nbytes        = 4u;
			wb_gs.planes[1].expert_stride = 0u;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == 0, "valid 2D 2-plane GgmlBlock");
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, true) == 0, "valid 3D shared 2-plane GgmlBlock");
			wb_gs.planes[1].expert_stride = 4u;
			wb_gs.planes[1].nbytes        = 16u;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, true) == 0, "valid 3D per-expert 2-plane GgmlBlock");
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL, "2D rejects non-zero scale expert_stride");
			wb_gs.planes[1].expert_stride = 0u;
			wb_gs.planes[1].nbytes        = 8u;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL, "2D rejects scale nbytes != 4");
			wb_gs.planes[1].nbytes        = 4u;
			wb_gs.planes[1].dtype         = PlaneDtype::F16;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL, "rejects non-F32 scale plane");
			wb_gs.planes[1].dtype         = PlaneDtype::F32;
			wb_gs.planes[1].layout        = PlaneLayout::RowMajor;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL, "rejects non-InputVec scale plane");
			wb_gs.planes[1].layout        = PlaneLayout::InputVec;
			wb_gs.n_planes                = 1u;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL, "kGgmlFlagHasGlobalScale requires 2 planes");
			wb_gs.n_planes                = 2u;
			wb_gs.format_flags            = 0u;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL, "flag=0 requires 1 plane");
			wb_gs.format_flags            = kGgmlFlagHasGlobalScale | (1u << 7);
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL, "rejects unknown format_flags");
			wb_gs.format_flags            = kGgmlFlagHasGlobalScale;
			wb_gs.materialized            = true;
			wb_gs.planes[1].data          = nullptr;
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL,
			      "materialized 2-plane rejects null scale data");
			const float valid_scale = 0.25f;
			wb_gs.planes[1].data    = reinterpret_cast<const uint8_t *>(&valid_scale);
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == 0,
			      "materialized 2-plane accepts finite scale");
			const float nan_scale = std::numeric_limits<float>::quiet_NaN();
			wb_gs.planes[1].data  = reinterpret_cast<const uint8_t *>(&nan_scale);
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, false) == -EINVAL,
			      "materialized 2-plane rejects NaN scale");
			const float exp_scales[4] = {1.0f, 2.0f, std::numeric_limits<float>::infinity(), 4.0f};
			wb_gs.planes[1].expert_stride = 4u;
			wb_gs.planes[1].nbytes        = sizeof(exp_scales);
			wb_gs.planes[1].data          = reinterpret_cast<const uint8_t *>(exp_scales);
			CHECK(reg.validate_bundle(wb_gs, 256u, 16u, true) == -EINVAL,
			      "materialized 3D per-expert rejects Inf scale");
		}

		/* Validate all 18 MLX Affine (bits, group_size) variants + negative rejections */
		for (uint32_t bits : {2u, 3u, 4u, 5u, 6u, 8u}) {
			for (uint32_t gs : {32u, 64u, 128u}) {
				uint64_t w_words = 0u;
				CHECK(mlx_affine_row_words(256u, bits, w_words), "mlx_affine_row_words");
				WeightBundle wb_v{};
				wb_v.format              = WeightFormat::MlxAffine;
				wb_v.n_planes            = 3u;
				wb_v.bits                = bits;
				wb_v.group_size          = gs;
				wb_v.planes[0].dtype     = PlaneDtype::U32;
				wb_v.planes[0].row_bytes = static_cast<uint32_t>(w_words * 4u);
				wb_v.planes[1].dtype     = PlaneDtype::F16;
				wb_v.planes[1].row_bytes = (256u / gs) * 2u;
				wb_v.planes[2].dtype     = PlaneDtype::BF16;
				wb_v.planes[2].row_bytes = (256u / gs) * 2u;
				CHECK(reg.validate_bundle(wb_v, 256u, 16u, false) == 0, "valid MLX bundle");
				CHECK(reg.validate_bundle(wb_v, 256u, 16u, true) == 0, "valid MLX expert bundle");
			}
		}

		WeightBundle wb_mlx{};
		wb_mlx.format              = WeightFormat::MlxAffine;
		wb_mlx.n_planes            = 3u;
		wb_mlx.bits                = 4u;
		wb_mlx.group_size          = 64u;
		wb_mlx.planes[0].dtype     = PlaneDtype::U32;  wb_mlx.planes[0].row_bytes = 64u;
		wb_mlx.planes[1].dtype     = PlaneDtype::F16;  wb_mlx.planes[1].row_bytes = 4u;
		wb_mlx.planes[2].dtype     = PlaneDtype::BF16; wb_mlx.planes[2].row_bytes = 4u;

		wb_mlx.planes[1].layout = PlaneLayout::InputVec;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL,
		      "MLX rejects InputVec layout");
		wb_mlx.planes[1].layout    = PlaneLayout::RowMajor;
		wb_mlx.planes[1].row_bytes = 3u; /* unaligned for F16 */
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL,
		      "MLX rejects unaligned F16 scale row_bytes");
		wb_mlx.planes[1].row_bytes = 4u;
		wb_mlx.planes[0].row_bytes = 60u; /* shorter than (128 >> 5) * 4 * 4 = 64 */
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL,
		      "MLX rejects short weight row_bytes");
		wb_mlx.planes[0].row_bytes = 64u;
		CHECK(reg.validate_bundle(wb_mlx, 96u, 16u, false) == -EINVAL,
		      "MLX rejects K not divisible by group_size");
		wb_mlx.bits                = 1u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP,
		      "MLX rejects unsupported bits=1");
		wb_mlx.bits                = 7u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP,
		      "MLX rejects unsupported bits=7");
		wb_mlx.bits                = 5u;
		wb_mlx.group_size          = 16u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP,
		      "MLX rejects unsupported group_size=16");
		wb_mlx.group_size          = 256u;
		CHECK(reg.validate_bundle(wb_mlx, 256u, 16u, false) == -ENOTSUP,
		      "MLX rejects unsupported group_size=256");
		/* Built-in Fp8Block2D validate_bundle() & tile_row_phase guards */
		WeightBundle wb_fp8{};
		wb_fp8.format                  = WeightFormat::Fp8Block2D;
		wb_fp8.ggml_type               = GgmlType::Unknown;
		wb_fp8.n_planes                = 2u;
		wb_fp8.bits                    = 8u;
		wb_fp8.planes[0].dtype         = PlaneDtype::F8E4M3;
		wb_fp8.planes[0].layout        = PlaneLayout::RowMajor;
		wb_fp8.planes[0].row_bytes     = 195u;
		wb_fp8.planes[1].dtype         = PlaneDtype::BF16;
		wb_fp8.planes[1].layout        = PlaneLayout::Tiled2D;
		wb_fp8.planes[1].tile_r        = 64u;
		wb_fp8.planes[1].tile_k        = 64u;
		wb_fp8.planes[1].row_bytes     = 4u * 2u; /* ceil(195/64) = 4, BF16 = 2B */
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, false) == 0, "valid FP8 Tiled2D bundle");
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, true) == 0, "valid FP8 Tiled2D expert bundle");
		wb_fp8.planes[1].tile_row_phase = 6u;
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, false) == 0,
		      "FP8 matrix accepts valid tile_row_phase < tile_r");
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, true) == -EINVAL,
		      "FP8 expert rejects non-zero tile_row_phase");
		wb_fp8.planes[1].tile_row_phase = 64u;
		CHECK(reg.validate_bundle(wb_fp8, 195u, 131u, false) == -EINVAL,
		      "FP8 rejects tile_row_phase >= tile_r");
		wb_fp8.planes[1].tile_row_phase = 0u;
		wb_gg.ggml_type                 = GgmlType::Q4_0;
		wb_gg.planes[0].tile_row_phase  = 1u;
		CHECK(reg.validate_bundle(wb_gg, 128u, 16u, false) == -EINVAL,
		      "GGML rejects non-zero tile_row_phase");
		wb_mlx.bits                     = 4u;
		wb_mlx.group_size               = 64u;
		wb_mlx.planes[1].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL,
		      "MLX rejects non-zero tile_row_phase");

		/* Built-in Exl3 (native trellis + Hadamard, 3 planes): validate_bundle() and embedding guard */
		CHECK(reg.find_ops(WeightFormat::Exl3) != nullptr, "Exl3 registered as a built-in Metal handler");
		WeightBundle wb_exl3{};
		wb_exl3.format               = WeightFormat::Exl3;
		wb_exl3.ggml_type            = GgmlType::Unknown;
		wb_exl3.n_planes             = 3u;
		wb_exl3.bits                 = 4u;
		wb_exl3.group_size           = kExl3HadamardDim;
		wb_exl3.format_flags         = static_cast<uint32_t>(Exl3Codebook::Mcg);
		wb_exl3.format_meta[0]       = 8u;   /* halves (4.0 bpw) */
		wb_exl3.format_meta[1]       = 256u; /* N_pad */
		wb_exl3.planes[0].dtype      = PlaneDtype::I16;
		wb_exl3.planes[0].layout     = PlaneLayout::OpaqueBlob;
		wb_exl3.planes[0].tile_r     = 16u;
		wb_exl3.planes[0].tile_k     = 16u;
		wb_exl3.planes[0].nbytes     = static_cast<size_t>(exl3_trellis_nbytes(256u, 256u, 8u));
		wb_exl3.planes[0].expert_stride = wb_exl3.planes[0].nbytes;
		wb_exl3.planes[1].dtype      = PlaneDtype::F16;
		wb_exl3.planes[1].layout     = PlaneLayout::InputVec;
		wb_exl3.planes[1].nbytes     = 256u * 2u;
		wb_exl3.planes[1].expert_stride = 0u; /* shared suh */
		wb_exl3.planes[2].dtype      = PlaneDtype::F16;
		wb_exl3.planes[2].layout     = PlaneLayout::OutputVec;
		wb_exl3.planes[2].row_bytes  = 2u;
		wb_exl3.planes[2].nbytes     = 256u * 2u;
		wb_exl3.planes[2].expert_stride = 256u * 2u;
		CHECK(reg.validate_bundle(wb_exl3, 256u, 256u, false) == 0, "valid EXL3 bundle");
		CHECK(reg.validate_bundle(wb_exl3, 256u, 256u, true) == 0, "valid EXL3 expert bundle (shared suh)");

		WeightBundle wb_exl3_pad = wb_exl3; /* R = 200 < N_pad = 256: svh becomes Tiled2D(128, 1) */
		wb_exl3_pad.planes[2].layout    = PlaneLayout::Tiled2D;
		wb_exl3_pad.planes[2].tile_r    = 128u;
		wb_exl3_pad.planes[2].tile_k    = 1u;
		wb_exl3_pad.planes[2].row_bytes = 128u * 2u;
		CHECK(reg.validate_bundle(wb_exl3_pad, 256u, 200u, false) == 0, "valid padded EXL3 bundle");
		CHECK(reg.validate_bundle(wb_exl3_pad, 256u, 256u, false) == -EINVAL,
		      "Tiled2D svh requires N_pad > R");
		CHECK(reg.validate_bundle(wb_exl3_pad, 256u, 100u, false) == -EINVAL,
		      "EXL3 rejects N_pad - R >= 128");

		WeightBundle bad_exl3 = wb_exl3;
		bad_exl3.n_planes = 2u;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects n_planes != 3");
		bad_exl3 = wb_exl3;
		bad_exl3.ggml_type = GgmlType::F32;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-Unknown GgmlType");
		bad_exl3 = wb_exl3;
		bad_exl3.format_meta[0]  = 5u; /* half-bit width is mul1-only */
		bad_exl3.bits            = 2u;
		bad_exl3.format_flags   |= kExl3FlagHalfBit;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL,
		      "EXL3 rejects half-bit widths with the mcg codebook");
		bad_exl3 = wb_exl3;
		bad_exl3.format_meta[1] = 200u;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 200u, false) == -EINVAL, "EXL3 rejects N_pad % 128 != 0");
		CHECK(reg.validate_bundle(wb_exl3, 192u, 256u, false) == -EINVAL, "EXL3 rejects K % 128 != 0");
		bad_exl3 = wb_exl3;
		bad_exl3.planes[0].dtype = PlaneDtype::U8;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-I16 trellis");
		bad_exl3 = wb_exl3;
		bad_exl3.planes[0].layout = PlaneLayout::RowMajor;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-OpaqueBlob trellis");
		bad_exl3 = wb_exl3;
		bad_exl3.planes[1].layout = PlaneLayout::OutputVec;
		CHECK(reg.validate_bundle(bad_exl3, 256u, 256u, false) == -EINVAL, "EXL3 rejects non-InputVec suh");

		MetalWeight emb_exl3{};
		emb_exl3.format   = WeightFormat::Exl3;
		emb_exl3.n_planes = 3u;
		const int32_t emb_tok = 0;
		CHECK(reg.encode_embed(nil, emb_exl3, &emb_tok, nil, nil, 1u, 256u) == -ENOTSUP,
		      "EXL3 encode_embed must be -ENOTSUP (embeddings stay GgmlBlock)");

		/* Built-in Fp4 (NVFP4 & MXFP4): registration, validate_bundle(), and embedding guard */
		CHECK(reg.find_ops(WeightFormat::Fp4) != nullptr, "Fp4 registered as a built-in Metal handler");
		WeightBundle wb_fp4{};
		wb_fp4.format                  = WeightFormat::Fp4;
		wb_fp4.ggml_type               = GgmlType::Unknown;
		wb_fp4.n_planes                = 3u;
		wb_fp4.bits                    = 4u;
		wb_fp4.group_size              = kFp4Nvfp4GroupSize;
		wb_fp4.format_flags            = kFp4FlagHasGlobalScale;
		wb_fp4.materialized            = false;
		wb_fp4.planes[0].dtype         = PlaneDtype::U8;
		wb_fp4.planes[0].layout        = PlaneLayout::RowMajor;
		wb_fp4.planes[0].row_bytes     = 32u;
		wb_fp4.planes[0].nbytes        = 32u * 16u;
		wb_fp4.planes[0].expert_stride = 32u * 16u;
		wb_fp4.planes[1].dtype         = PlaneDtype::F8E4M3;
		wb_fp4.planes[1].layout        = PlaneLayout::Tiled2D;
		wb_fp4.planes[1].tile_r        = 1u;
		wb_fp4.planes[1].tile_k        = 16u;
		wb_fp4.planes[1].row_bytes     = 4u;
		wb_fp4.planes[1].nbytes        = 4u * 16u;
		wb_fp4.planes[1].expert_stride = 4u * 16u;
		wb_fp4.planes[2].dtype         = PlaneDtype::F32;
		wb_fp4.planes[2].layout        = PlaneLayout::InputVec;
		wb_fp4.planes[2].row_bytes     = 4u;
		wb_fp4.planes[2].nbytes        = 4u;
		wb_fp4.planes[2].expert_stride = 0u;
		CHECK(reg.validate_bundle(wb_fp4, 64u, 16u, false) == 0, "valid NVFP4 bundle");
		CHECK(reg.validate_bundle(wb_fp4, 64u, 16u, true) == 0, "valid NVFP4 expert bundle");
		CHECK(reg.validate_bundle(wb_fp4, 56u, 16u, false) == -EINVAL, "NVFP4 rejects K % 16 != 0");
		MetalWeight emb_fp4{};
		emb_fp4.format   = WeightFormat::Fp4;
		emb_fp4.n_planes = 2u;
		CHECK(reg.encode_embed(nil, emb_fp4, &emb_tok, nil, nil, 1u, 64u) == -EINVAL,
		      "FP4 encode_embed rejects uninitialized/nil encoder with -EINVAL");

		/* Built-in Fitq (native 2-4 plane FITQ v1.0): registration & validate_bundle() */
		CHECK(reg.find_ops(WeightFormat::Fitq) != nullptr, "Fitq registered as a built-in Metal handler");
		{
			const FitqCodeSpec *t4 = fitq_code_spec(FitqCode::T4);
			CHECK(t4 != nullptr, "FITQ T4 spec available");
			WeightBundle wb_fitq{};
			wb_fitq.format                  = WeightFormat::Fitq;
			wb_fitq.ggml_type               = GgmlType::Unknown;
			wb_fitq.n_planes                = 4u;
			wb_fitq.bits                    = 4u;
			wb_fitq.materialized            = false;
			wb_fitq.format_flags            = fitq_pack_flags(FitqKind::Packed, FitqCode::T4,
									  /*rot_in_log2=*/4u, /*rot_out_log2=*/4u,
									  /*has_sign_in=*/true, /*has_out_signs=*/true);
			wb_fitq.format_meta[0]          = fitq_pack_meta0(0x3D800000u, t4->W);
			wb_fitq.planes[0].dtype         = PlaneDtype::U32;
			wb_fitq.planes[0].layout        = PlaneLayout::Tiled2D;
			wb_fitq.planes[0].tile_r        = kFitqTileDim;
			wb_fitq.planes[0].tile_k        = kFitqTileDim;
			wb_fitq.planes[0].row_bytes     = 4u * t4->W * 4u; /* K=64 -> 4 tiles */
			wb_fitq.planes[0].nbytes        = 2u * wb_fitq.planes[0].row_bytes; /* R=32 -> 2 tile rows */
			wb_fitq.planes[0].expert_stride = wb_fitq.planes[0].nbytes;
			wb_fitq.planes[1].dtype         = PlaneDtype::F16;
			wb_fitq.planes[1].layout        = PlaneLayout::OutputVec;
			wb_fitq.planes[1].row_bytes     = 2u;
			wb_fitq.planes[1].nbytes        = 32u * 2u;
			wb_fitq.planes[1].expert_stride = 32u * 2u;
			wb_fitq.planes[2].dtype         = PlaneDtype::U32;
			wb_fitq.planes[2].layout        = PlaneLayout::InputVec;
			wb_fitq.planes[2].row_bytes     = 0u;
			wb_fitq.planes[2].nbytes        = 8u; /* ceil(64/32) * 4 */
			wb_fitq.planes[2].expert_stride = 0u; /* shared sign_in */
			wb_fitq.planes[3].dtype         = PlaneDtype::U32;
			wb_fitq.planes[3].layout        = PlaneLayout::Tiled2D;
			wb_fitq.planes[3].tile_r        = 32u;
			wb_fitq.planes[3].tile_k        = 1u;
			wb_fitq.planes[3].row_bytes     = 4u;
			wb_fitq.planes[3].nbytes        = 4u; /* ceil(32/32) * 4 */
			wb_fitq.planes[3].expert_stride = 4u;
			CHECK(reg.validate_bundle(wb_fitq, 64u, 32u, false) == 0, "valid FITQ 4-plane bundle");
			CHECK(reg.validate_bundle(wb_fitq, 64u, 32u, true) == 0, "valid FITQ 4-plane expert bundle");
			CHECK(reg.validate_bundle(wb_fitq, 48u, 32u, false) == -EINVAL,
			      "FITQ rejects mismatched strip row_bytes");
			wb_fitq.planes[2].layout = PlaneLayout::RowMajor;
			CHECK(reg.validate_bundle(wb_fitq, 64u, 32u, false) == -EINVAL,
			      "FITQ rejects non-InputVec sign_in plane");
		}

		/* Built-in AwqGptq: registration, validate_bundle(), and embedding guard */
		CHECK(reg.find_ops(WeightFormat::AwqGptq) != nullptr,
		      "AwqGptq registered as a built-in Metal handler");
		{
			WeightBundle wb_ag{};
			wb_ag.format = WeightFormat::AwqGptq;
			wb_ag.ggml_type = GgmlType::Unknown;
			wb_ag.n_planes = 3u;
			wb_ag.bits = 4u;
			wb_ag.group_size = 32u;
			wb_ag.format_flags = kAwqGptqKindAwqGemm | kAwqGptqFlagHasQzeros;
			wb_ag.format_meta[0] = 32u;
			wb_ag.format_meta[1] = 0u;
			wb_ag.materialized = false;
			wb_ag.planes[0].dtype = PlaneDtype::I32;
			wb_ag.planes[0].layout = PlaneLayout::OpaqueBlob;
			wb_ag.planes[0].nbytes = 64u * 4u * 4u;
			wb_ag.planes[0].expert_stride = wb_ag.planes[0].nbytes;
			wb_ag.planes[1].dtype = PlaneDtype::F16;
			wb_ag.planes[1].layout = PlaneLayout::OpaqueBlob;
			wb_ag.planes[1].nbytes = 2u * 32u * 2u;
			wb_ag.planes[1].expert_stride = wb_ag.planes[1].nbytes;
			wb_ag.planes[2].dtype = PlaneDtype::I32;
			wb_ag.planes[2].layout = PlaneLayout::OpaqueBlob;
			wb_ag.planes[2].nbytes = 2u * 4u * 4u;
			wb_ag.planes[2].expert_stride = wb_ag.planes[2].nbytes;
			CHECK(reg.validate_bundle(wb_ag, 64u, 32u, false) == 0,
			      "valid AwqGptq 3-plane bundle");
			CHECK(reg.validate_bundle(wb_ag, 64u, 32u, true) == 0,
			      "valid AwqGptq 3-plane expert bundle");

			WeightBundle bad_ag = wb_ag;
			bad_ag.format_meta[0] = 16u;
			CHECK(reg.validate_bundle(bad_ag, 64u, 32u, false) == -EINVAL,
			      "AwqGptq rejects mismatched format_meta[0]");
			bad_ag = wb_ag;
			bad_ag.planes[1].dtype = PlaneDtype::I32;
			CHECK(reg.validate_bundle(bad_ag, 64u, 32u, false) == -EINVAL,
			      "AwqGptq rejects non-float scale dtype");

			WeightBundle wb_gemv{};
			wb_gemv.format = WeightFormat::AwqGptq;
			wb_gemv.ggml_type = GgmlType::Unknown;
			wb_gemv.n_planes = 2u;
			wb_gemv.bits = 4u;
			wb_gemv.group_size = 32u;
			wb_gemv.format_flags = kAwqGptqKindAwqGemv;
			wb_gemv.format_meta[0] = 0u;
			wb_gemv.format_meta[1] = 0u;
			wb_gemv.materialized = false;
			wb_gemv.planes[0].dtype = PlaneDtype::I32;
			wb_gemv.planes[0].layout = PlaneLayout::RowMajor;
			wb_gemv.planes[0].row_bytes = (64u / 8u) * 4u;
			wb_gemv.planes[0].nbytes = 32u * wb_gemv.planes[0].row_bytes;
			wb_gemv.planes[1].dtype = PlaneDtype::F16;
			wb_gemv.planes[1].layout = PlaneLayout::RowMajor;
			wb_gemv.planes[1].row_bytes = 2u * 2u;
			wb_gemv.planes[1].nbytes = 32u * wb_gemv.planes[1].row_bytes;
			CHECK(reg.validate_bundle(wb_gemv, 64u, 32u, false) == 0,
			      "valid AwqGemv bundle requires format_meta[0] == 0");
			wb_gemv.format_meta[0] = 32u;
			CHECK(reg.validate_bundle(wb_gemv, 64u, 32u, false) == -EINVAL,
			      "AwqGemv rejects non-zero format_meta[0]");

			MetalWeight emb_ag{};
			emb_ag.format = WeightFormat::AwqGptq;
			emb_ag.n_planes = 3u;
			const int32_t emb_tok_ag = 0;
			CHECK(reg.encode_embed(nil, emb_ag, &emb_tok_ag, nil, nil, 1u, 64u) ==
			              -ENOTSUP,
			      "AwqGptq encode_embed must be -ENOTSUP");
		}

		/* 2. register_ops() validation, duplicate rejection, and custom Tiled2D+aux dispatch */
		CustomMetalState cst{};
		{
			MetalQuantRegistry reg2;
			MetalQuantOps empty_ops{};
			CHECK(reg2.register_ops(empty_ops, &cst) == -EINVAL, "empty ops rejected");

			const auto kCustomFmt = static_cast<WeightFormat>(98u);
			MetalQuantOps ops{};
			ops.format                 = kCustomFmt;
			ops.name                   = "custom_tiled_aux_metal";
			ops.init_pipelines         = &custom_init;
			ops.release_pipelines      = &custom_release;
			ops.validate_bundle        = &custom_validate;
			ops.supports_weight        = &custom_supports_weight;
			ops.supports_expert_weight = &custom_supports_expert;
			ops.encode_embed           = &custom_embed;
			ops.encode_matmul          = &custom_matmul;
			ops.encode_moe_gate_up     = &custom_moe_gu;
			ops.encode_moe_down        = &custom_moe_dn;

			CHECK(reg2.register_ops(ops, &cst) == 0, "register custom MetalQuantOps");
			CHECK(reg2.register_ops(ops, &cst) == -EEXIST, "duplicate format rejected");
			CHECK(reg2.find_ops(kCustomFmt) != nullptr, "find_ops returns custom format");

			WeightBundle wb_exl{};
			wb_exl.format              = kCustomFmt;
			wb_exl.n_planes            = 3u;
			wb_exl.bits                = 4u;
			wb_exl.format_flags        = 0x7u;
			wb_exl.format_meta[0]      = 0xBEEFull;
			wb_exl.planes[0].layout    = PlaneLayout::Tiled2D;
			wb_exl.planes[0].tile_r    = 16u;
			wb_exl.planes[0].tile_k    = 16u;
			wb_exl.planes[0].row_bytes = 256u;
			wb_exl.planes[1].layout    = PlaneLayout::InputVec;
			wb_exl.planes[2].layout    = PlaneLayout::OutputVec;
			wb_exl.planes[2].row_bytes = 2u;
			CHECK(reg2.validate_bundle(wb_exl, 128u, 64u, false) == 0,
			      "custom Tiled2D+InputVec+OutputVec validates");
			wb_exl.planes[1].layout = PlaneLayout::RowMajor;
			CHECK(reg2.validate_bundle(wb_exl, 128u, 64u, false) == -EINVAL,
			      "custom validator rejects mismatched layout");

			MetalWeight mw{};
			mw.format           = kCustomFmt;
			mw.n_planes         = 3u;
			mw.format_flags     = 0x7u;
			mw.format_meta[0]   = 0xBEEFull;
			mw.plane_layouts[0] = PlaneLayout::Tiled2D;
			mw.plane_layouts[1] = PlaneLayout::InputVec;
			mw.plane_layouts[2] = PlaneLayout::OutputVec;
			CHECK(reg2.supports_weight(mw), "custom supports_weight passes");

			/* Verify MetalQuantRegistry::supports_grouped_moe_layer routing, default-true, and veto forwarding */
			{
				const auto kGrpFmtNull = static_cast<WeightFormat>(97u);
				const auto kGrpFmtVeto = static_cast<WeightFormat>(96u);
				static uint32_t s_seen_rows = 0u;
				static bool     s_veto_allow = true;
				auto dummy_grouped_gu = [](const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
							   const MetalExpertWeight &, const MetalExpertWeight &, bool,
							   id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t,
							   uint32_t, MatmulPath, uint32_t) -> int { return 0; };
				auto dummy_grouped_dn = [](const void *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
							   const MetalExpertWeight &, id<MTLBuffer>, id<MTLBuffer>,
							   id<MTLBuffer>, uint32_t, uint32_t, MatmulPath, uint32_t) -> int { return 0; };

				MetalQuantOps g_null = ops;
				g_null.format                   = kGrpFmtNull;
				g_null.name                     = "custom_grp_default";
				g_null.encode_moe_grouped_gate_up = dummy_grouped_gu;
				g_null.encode_moe_grouped_down    = dummy_grouped_dn;
				g_null.supports_grouped_moe_layer = nullptr;
				CHECK(reg2.register_ops(g_null, &cst) == 0, "register grouped default-true ops");

				MetalQuantOps g_veto = g_null;
				g_veto.format = kGrpFmtVeto;
				g_veto.name   = "custom_grp_veto";
				g_veto.supports_grouped_moe_layer = [](const void *, const MetalExpertWeight &,
								       const MetalExpertWeight &, bool,
								       const MetalExpertWeight &,
								       uint32_t max_rows) -> bool {
					s_seen_rows = max_rows;
					return s_veto_allow;
				};
				CHECK(reg2.register_ops(g_veto, &cst) == 0, "register grouped veto ops");

				MetalExpertWeight ew_null{}, ew_veto{}, ew_unreg{};
				ew_null.format  = kGrpFmtNull;
				ew_veto.format  = kGrpFmtVeto;
				ew_unreg.format = static_cast<WeightFormat>(250u);

				CHECK(reg2.supports_grouped_moe_layer(ew_null, ew_null, false, ew_null, 32u),
				      "null supports_grouped_moe_layer callback defaults to true");
				CHECK(!reg2.supports_grouped_moe_layer(ew_unreg, ew_unreg, false, ew_unreg, 32u),
				      "unregistered format returns false for supports_grouped_moe_layer");
				CHECK(!reg2.supports_grouped_moe_layer(ew_null, ew_veto, false, ew_null, 32u),
				      "mismatched gate/up format returns false for supports_grouped_moe_layer");
				CHECK(!reg2.supports_grouped_moe_layer(ew_null, ew_null, true, ew_veto, 32u),
				      "mismatched gate/down format returns false for supports_grouped_moe_layer");
				s_seen_rows = 0u;
				s_veto_allow = true;
				CHECK(reg2.supports_grouped_moe_layer(ew_veto, ew_veto, true, ew_veto, 77u) &&
				      s_seen_rows == 77u,
				      "custom supports_grouped_moe_layer forwards max_sorted_rows");
				s_veto_allow = false;
				CHECK(!reg2.supports_grouped_moe_layer(ew_veto, ew_veto, true, ew_veto, 99u) &&
				      s_seen_rows == 99u,
				      "custom supports_grouped_moe_layer veto returns false");
			}

			/* Verify -ENOSPC when filling remaining slots (built-ins use 7 of 16, plus 3 custom above) */
			for (uint32_t slot = 0u; slot < 6u; slot++) {
				MetalQuantOps extra = ops;
				extra.format = static_cast<WeightFormat>(100u + slot);
				CHECK(reg2.register_ops(extra, &cst) == 0, "register up to kMaxEntries");
			}
			MetalQuantOps overflow_ops = ops;
			overflow_ops.format = static_cast<WeightFormat>(200u);
			CHECK(reg2.register_ops(overflow_ops, &cst) == -ENOSPC, "overflow returns -ENOSPC");
		}
		/* Destructor invokes release_pipelines() for all 9 custom entries registered in reg2 */
		CHECK(cst.release_calls == 9,
		      "destructor calls release_pipelines on registered ops");

		/* 3. Balanced retain/release on MetalWeight shared InputVec buffer (when Metal device exists) */
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if (dev != nil) {
			id<MTLBuffer> shared = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
			CHECK(shared != nil, "MTLBuffer allocation");
			if (shared != nil) {
				MetalWeight a{}, b{};
				a.format = b.format = static_cast<WeightFormat>(98u);
				a.n_planes = b.n_planes = 1u;
				a.plane_layouts[0] = b.plane_layouts[0] = PlaneLayout::InputVec;
				a.bufs[0] = shared;          /* transfers +1 from newBufferWithLength */
				b.bufs[0] = [shared retain]; /* balanced +1 for split-row share */
				a.release();
				b.release();
				CHECK(a.bufs[0] == nil && b.bufs[0] == nil && a.n_planes == 0u && b.n_planes == 0u,
				      "shared InputVec MetalWeight release clears cleanly");
			}
			run_low_bit_parity(dev);
			[dev release];
		}
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_metal_quant: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("[PASS] metal_quant_registry (validate_bundle, RowMajor guards, EXL3 bundle + embed guard, register_ops, Tiled2D/aux, shared retain/release)\n");
	std::printf("test_engine_metal_quant: ALL TESTS PASSED\n");
	return 0;
}
