/*
 * Cinder: tests/test_engine_fp4.cpp
 *
 * Offline unit test suite for native FP4 E2M1 weight format contracts
 * (WeightFormat::Fp4, NVFP4 block-16 F8E4M3 + F32 weight_scale_2 + optional
 * validated input_scale, and OCP MXFP4 block-32 U8 E8M0), exact scalar
 * decoders, CPU QuantCpuOps reference oracle, Fp4SafetensorsStore multi-shard
 * loader, open_model_store() routing, negative rejections, and end-to-end
 * CpuRefBackend prefill + decode parity against equivalent F32 models.
 */
#include "backend.h"
#include "fp4_safetensors.h"
#include "ggml_dequant.h"
#include "json.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_format.h"
#include "quant_fp4.h"
#include "safetensors_hf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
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

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_safetensors_file(const fs::path &path, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const auto &t : tensors) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
		off += t.bytes.size();
	}
	std::string hstr = json_stringify(hdr);
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');

	std::ofstream f(path, std::ios::binary);
	uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors) {
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
			static_cast<std::streamsize>(t.bytes.size()));
	}
}

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_multishard_checkpoint(const fs::path &dir,
				 const std::vector<SfTensor> &all_tensors)
{
	std::vector<SfTensor> shard0, shard1;
	for (size_t i = 0u; i < all_tensors.size(); i++) {
		if ((i & 1u) == 0u)
			shard0.push_back(all_tensors[i]);
		else
			shard1.push_back(all_tensors[i]);
	}
	if (shard1.empty()) {
		write_safetensors_file(dir / "model.safetensors", shard0);
		return;
	}
	const std::string f0 = "model-00001-of-00002.safetensors";
	const std::string f1 = "model-00002-of-00002.safetensors";
	write_safetensors_file(dir / f0, shard0);
	write_safetensors_file(dir / f1, shard1);

	JsonValue wmap = JsonValue::make_object();
	for (const auto &t : shard0)
		wmap[t.name] = f0;
	for (const auto &t : shard1)
		wmap[t.name] = f1;
	JsonValue idx = JsonValue::make_object();
	idx["weight_map"] = std::move(wmap);
	write_text(dir / "model.safetensors.index.json", json_stringify(idx));
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_fp4_test_" + tag + "_" + std::to_string(getpid()));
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

std::vector<uint8_t> encode_f32(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(float));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

std::vector<uint8_t> encode_bf16(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		uint16_t h = f32_to_bf16(vals[i]);
		std::memcpy(out.data() + i * 2u, &h, 2u);
	}
	return out;
}

void add_float_sf_tensor(std::vector<SfTensor> &list,
			 const std::string &name,
			 const std::vector<uint64_t> &shape,
			 const std::vector<float> &vals,
			 const std::string &dtype = "BF16")
{
	SfTensor t;
	t.name  = name;
	t.dtype = dtype;
	t.shape = shape;
	t.bytes = (dtype == "F32") ? encode_f32(vals) : encode_bf16(vals);
	list.push_back(std::move(t));
}

/* Random modest positive finite FP8 E4M3FN scale (range ~0.015625 .. 1.875) */
uint8_t random_nvfp4_scale(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(0x08u, 0x3Fu);
	return static_cast<uint8_t>(dist(rng));
}

/* Random modest E8M0 scale exponent (range 2^-7 .. 2^-2 -> exponents 120..125) */
uint8_t random_mxfp4_scale(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(120u, 125u);
	return static_cast<uint8_t>(dist(rng));
}

uint8_t random_fp4_byte(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(0u, 255u);
	return static_cast<uint8_t>(dist(rng));
}

struct Fp4SyntheticMatrix {
	uint64_t             K = 0u;
	uint64_t             R = 0u;
	bool                 is_mxfp4 = false;
	bool                 has_global = false;
	bool                 has_input = false;
	PlaneLayout          scalar_layout = PlaneLayout::InputVec;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<uint8_t> g_bytes;
	std::vector<uint8_t> i_bytes;
	float                gscale = 1.0f;
	float                iscale = 1.0f;
	TensorView           tv{};

	void init(uint64_t in_k, uint64_t out_r, bool mxfp4,
		  bool with_global, bool with_input,
		  PlaneLayout sc_layout, std::mt19937 &rng)
	{
		K             = in_k;
		R             = out_r;
		is_mxfp4      = mxfp4;
		has_global    = with_global;
		has_input     = with_input;
		scalar_layout = sc_layout;

		const uint32_t gs = mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
		const uint64_t w_rb = K / 2u;
		const uint64_t s_rb = K / gs;

		w_bytes.resize(static_cast<size_t>(R * w_rb));
		for (uint8_t &b : w_bytes)
			b = random_fp4_byte(rng);

		s_bytes.resize(static_cast<size_t>(R * s_rb));
		for (uint8_t &b : s_bytes)
			b = mxfp4 ? random_mxfp4_scale(rng) : random_nvfp4_scale(rng);

		std::uniform_real_distribution<float> fdist(0.05f, 1.75f);
		gscale = with_global ? fdist(rng) : 1.0f;
		iscale = with_input  ? fdist(rng) : 1.0f;
		g_bytes = encode_f32({gscale});
		i_bytes = encode_f32({iscale});

		uint32_t flags = 0u;
		if (mxfp4)       flags |= kFp4FlagMxfp4;
		if (with_global) flags |= kFp4FlagHasGlobalScale;
		if (with_input)  flags |= kFp4FlagHasInputScale;

		tv = TensorView{};
		tv.name        = "test.fp4.weight";
		tv.format      = WeightFormat::Fp4;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 2u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = 1u;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();

		tv.bundle.format       = WeightFormat::Fp4;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = fp4_expected_n_planes(flags);
		tv.bundle.bits         = 4u;
		tv.bundle.group_size   = gs;
		tv.bundle.format_flags = flags;
		tv.bundle.materialized = true;

		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), static_cast<uint32_t>(w_rb),
			static_cast<uint64_t>(w_bytes.size()),
			PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), static_cast<uint32_t>(s_rb),
			static_cast<uint64_t>(s_bytes.size()),
			mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3,
			PlaneLayout::Tiled2D, 1u, static_cast<uint16_t>(gs), 0u
		};
		if (with_global) {
			tv.bundle.planes[fp4_global_scale_plane(flags)] = WeightPlane{
				g_bytes.data(), g_bytes.size(), 4u, 0u,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
		if (with_input) {
			tv.bundle.planes[fp4_input_scale_plane(flags)] = WeightPlane{
				i_bytes.data(), i_bytes.size(), 4u, 0u,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
	}

	float ref_elem(uint64_t r, uint64_t k) const
	{
		const uint32_t gs = is_mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
		const uint8_t byte = w_bytes[static_cast<size_t>(r * (K / 2u) + (k / 2u))];
		const uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
		const float   w    = fp4_e2m1_decode(nib);
		const uint8_t sb   = s_bytes[static_cast<size_t>(r * (K / gs) + (k / gs))];
		const float   sc   = is_mxfp4 ? fp4_e8m0_to_f32(sb)
					      : (fp4_f8e4m3_to_f32(sb) * gscale);
		return w * sc;
	}
};

struct Fp4SyntheticExpert {
	uint64_t             K = 0u;
	uint64_t             R = 0u;
	uint64_t             E = 0u;
	bool                 is_mxfp4 = false;
	bool                 has_global = false;
	bool                 has_input = false;
	bool                 shared_scalars = false;
	PlaneLayout          scalar_layout = PlaneLayout::InputVec;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<uint8_t> g_bytes;
	std::vector<uint8_t> i_bytes;
	std::vector<float>   gscales;
	std::vector<float>   iscales;
	TensorView           tv{};

	void init(uint64_t in_k, uint64_t out_r, uint64_t n_exp, bool mxfp4,
		  bool with_global, bool with_input, bool shared,
		  PlaneLayout sc_layout, std::mt19937 &rng)
	{
		K              = in_k;
		R              = out_r;
		E              = n_exp;
		is_mxfp4       = mxfp4;
		has_global     = with_global;
		has_input      = with_input;
		shared_scalars = shared;
		scalar_layout  = sc_layout;

		const uint32_t gs   = mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
		const uint64_t w_rb = K / 2u;
		const uint64_t s_rb = K / gs;

		w_bytes.resize(static_cast<size_t>(E * R * w_rb));
		for (uint8_t &b : w_bytes)
			b = random_fp4_byte(rng);
		s_bytes.resize(static_cast<size_t>(E * R * s_rb));
		for (uint8_t &b : s_bytes)
			b = mxfp4 ? random_mxfp4_scale(rng) : random_nvfp4_scale(rng);

		std::uniform_real_distribution<float> fdist(0.05f, 1.75f);
		const size_t n_sc = shared ? 1u : static_cast<size_t>(E);
		gscales.resize(n_sc);
		iscales.resize(n_sc);
		for (size_t i = 0u; i < n_sc; i++) {
			gscales[i] = with_global ? fdist(rng) : 1.0f;
			iscales[i] = with_input  ? fdist(rng) : 1.0f;
		}
		g_bytes = encode_f32(gscales);
		i_bytes = encode_f32(iscales);

		uint32_t flags = 0u;
		if (mxfp4)       flags |= kFp4FlagMxfp4;
		if (with_global) flags |= kFp4FlagHasGlobalScale;
		if (with_input)  flags |= kFp4FlagHasInputScale;

		tv = TensorView{};
		tv.name        = "test.fp4.exps.weight";
		tv.format      = WeightFormat::Fp4;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 3u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = E;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();

		tv.bundle.format       = WeightFormat::Fp4;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = fp4_expected_n_planes(flags);
		tv.bundle.bits         = 4u;
		tv.bundle.group_size   = gs;
		tv.bundle.format_flags = flags;
		tv.bundle.materialized = true;

		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), static_cast<uint32_t>(w_rb),
			R * w_rb, PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), static_cast<uint32_t>(s_rb),
			R * s_rb, mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3,
			PlaneLayout::Tiled2D, 1u, static_cast<uint16_t>(gs), 0u
		};
		const uint64_t sc_stride = shared ? 0u : sizeof(float);
		if (with_global) {
			tv.bundle.planes[fp4_global_scale_plane(flags)] = WeightPlane{
				g_bytes.data(), g_bytes.size(), 4u, sc_stride,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
		if (with_input) {
			tv.bundle.planes[fp4_input_scale_plane(flags)] = WeightPlane{
				i_bytes.data(), i_bytes.size(), 4u, sc_stride,
				PlaneDtype::F32, sc_layout, 1u, 1u, 0u
			};
		}
	}

	float ref_elem(uint64_t e, uint64_t r, uint64_t k) const
	{
		const uint32_t gs = is_mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
		const uint8_t byte = w_bytes[static_cast<size_t>((e * R + r) * (K / 2u) + (k / 2u))];
		const uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
		const float   w    = fp4_e2m1_decode(nib);
		const uint8_t sb   = s_bytes[static_cast<size_t>((e * R + r) * (K / gs) + (k / gs))];
		const float   gs2  = has_global ? (shared_scalars ? gscales[0] : gscales[static_cast<size_t>(e)]) : 1.0f;
		const float   sc   = is_mxfp4 ? fp4_e8m0_to_f32(sb)
					      : (fp4_f8e4m3_to_f32(sb) * gs2);
		return w * sc;
	}
};

void test_fp4_scalar_decoders()
{
	/* 1. Exact 16-entry E2M1 LUT */
	const float expected_e2m1[16] = {
		 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
		-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
	};
	for (uint32_t i = 0u; i < 16u; i++) {
		const float v = fp4_e2m1_decode(static_cast<uint8_t>(i));
		CHECK(v == expected_e2m1[i], "E2M1 value mismatch");
		CHECK(std::signbit(v) == (i >= 8u), "E2M1 signbit mismatch (including -0.0f)");
	}
	/* High nibble bits masked off */
	CHECK(fp4_e2m1_decode(0xF7u) == 6.0f && fp4_e2m1_decode(0x3Fu) == -6.0f,
	      "fp4_e2m1_decode masks low 4 bits");

	/* 2. Exact 256-entry OCP FP8 E4M3FN */
	for (uint32_t i = 0u; i < 256u; i++) {
		const uint8_t b = static_cast<uint8_t>(i);
		const float v = fp4_f8e4m3_to_f32(b);
		const float ref = fp8_e4m3fn_to_f32(b);
		if ((b & 0x7Fu) == 0x7Fu) {
			CHECK(std::isnan(v) && std::isnan(ref), "E4M3FN 0x7F/0xFF must be NaN");
		} else {
			CHECK(v == ref && std::signbit(v) == std::signbit(ref),
			      "fp4_f8e4m3_to_f32 must match fp8_e4m3fn_to_f32 bit-for-bit");
		}
	}
	CHECK(fp4_f8e4m3_to_f32(0x01u) == 0.001953125f, "E4M3FN smallest subnormal 2^-9");
	CHECK(fp4_f8e4m3_to_f32(0x38u) == 1.0f, "E4M3FN 1.0f");
	CHECK(fp4_f8e4m3_to_f32(0x7Eu) == 448.0f, "E4M3FN max 448.0f");

	/* 3. Exact 256-entry OCP MX E8M0 */
	CHECK(fp4_e8m0_to_f32(0u) == std::ldexp(1.0f, -127), "E8M0 e=0 must decode to 2^-127 (FP32 subnormal)");
	CHECK(!std::signbit(fp4_e8m0_to_f32(0u)) && fp4_e8m0_to_f32(0u) > 0.0f, "E8M0 e=0 positive");
	for (uint32_t e = 1u; e <= 254u; e++) {
		const float v = fp4_e8m0_to_f32(static_cast<uint8_t>(e));
		const float expected = std::ldexp(1.0f, static_cast<int>(e) - 127);
		CHECK(v == expected && std::isfinite(v) && v > 0.0f, "E8M0 e=1..254 must decode to 2^(e-127)");
	}
	CHECK(fp4_e8m0_to_f32(127u) == 1.0f, "E8M0 e=127 == 1.0f");
	CHECK(fp4_e8m0_to_f32(128u) == 2.0f, "E8M0 e=128 == 2.0f");
	CHECK(fp4_e8m0_to_f32(0xFFu) == 0.0f, "E8M0 0xFF NaN guard returns 0.0f");

	std::printf("[PASS] fp4_scalar_decoders\n");
}

void test_fp4_validation_and_registry()
{
	CHECK(static_cast<uint32_t>(WeightFormat::Fp4) == 4u, "WeightFormat::Fp4 must equal 4");
	const QuantCpuOps *ops = find_quant_cpu_ops(WeightFormat::Fp4);
	CHECK(ops != nullptr && ops->format == WeightFormat::Fp4,
	      "find_quant_cpu_ops(Fp4) must return built-in handler");
	CHECK(register_quant_cpu_ops(ops) == -EEXIST,
	      "register_quant_cpu_ops must reject duplicate built-in Fp4 with -EEXIST");

	std::mt19937 rng(1234u);

	/* Positive 2D NVFP4 (2, 3, 4 planes; InputVec and OpaqueBlob) and MXFP4 (2 planes) */
	struct MatCfg { bool mxfp4; bool g; bool i; PlaneLayout lay; uint64_t K; uint64_t R; };
	const MatCfg mcfgs[] = {
		{false, false, false, PlaneLayout::InputVec,   48u, 17u},
		{false, true,  false, PlaneLayout::InputVec,   64u, 23u},
		{false, true,  true,  PlaneLayout::InputVec,   80u, 19u},
		{false, false, true,  PlaneLayout::InputVec,   32u, 11u},
		{false, true,  true,  PlaneLayout::OpaqueBlob, 64u, 13u},
		{true,  false, false, PlaneLayout::InputVec,   96u, 29u},
	};
	for (const MatCfg &c : mcfgs) {
		Fp4SyntheticMatrix m;
		m.init(c.K, c.R, c.mxfp4, c.g, c.i, c.lay, rng);
		CHECK(validate_weight_matrix(&m.tv, c.K, c.R) == 0, "valid 2D FP4 matrix must pass");
		uint64_t exp_bytes = m.w_bytes.size() + m.s_bytes.size() +
				     (c.g ? 4u : 0u) + (c.i ? 4u : 0u);
		CHECK(m.tv.total_nbytes() == exp_bytes, "total_nbytes() must sum all FP4 planes");

		/* Unmaterialized descriptor passes validation */
		TensorView unmat = m.tv;
		unmat.data = nullptr;
		unmat.bundle.materialized = false;
		for (uint32_t p = 0u; p < unmat.bundle.n_planes; p++)
			unmat.bundle.planes[p].data = nullptr;
		CHECK(validate_weight_matrix(&unmat, c.K, c.R) == 0, "unmaterialized 2D FP4 passes");
	}

	/* Positive 3D expert validation (shared & per-expert InputVec/OpaqueBlob, NVFP4 & MXFP4) */
	struct ExpCfg { bool mxfp4; bool g; bool i; bool shared; PlaneLayout lay; };
	const ExpCfg ecfgs[] = {
		{false, true,  false, true,  PlaneLayout::InputVec},
		{false, true,  true,  false, PlaneLayout::InputVec},
		{false, true,  true,  true,  PlaneLayout::OpaqueBlob},
		{false, true,  false, false, PlaneLayout::OpaqueBlob},
		{true,  false, false, false, PlaneLayout::InputVec},
	};
	for (const ExpCfg &c : ecfgs) {
		Fp4SyntheticExpert ex;
		ex.init(64u, 24u, 3u, c.mxfp4, c.g, c.i, c.shared, c.lay, rng);
		CHECK(validate_weight_expert(&ex.tv, 64u, 24u, 3u) == 0, "valid 3D FP4 expert passes");
		CHECK(fp4_validate_bundle(ex.tv.bundle, 64u, 24u, true, 0u) == 0,
		      "fp4_validate_bundle(expected_experts=0) passes for valid 3D expert");
	}

	/* Negative validation cases */
	Fp4SyntheticMatrix nv;
	nv.init(64u, 16u, false, true, true, PlaneLayout::InputVec, rng);
	{
		TensorView bad = nv.tv;
		bad.type = GgmlType::NVFP4;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "non-Unknown tv.type rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.ggml_type = GgmlType::NVFP4;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "non-Unknown bundle.ggml_type rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.bits = 8u;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "bits != 4 rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.group_size = 32u;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "NVFP4 group_size != 16 rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.format_flags |= (1u << 10);
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "unknown format_flags rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.n_planes = 3u;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "mismatched n_planes rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.planes[1].dtype = PlaneDtype::U8;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "NVFP4 U8 block scale rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.planes[1].layout = PlaneLayout::RowMajor;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "non-Tiled2D block scale rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.planes[1].tile_r = 2u;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "tile_r != 1 rejected");
	}
	{
		TensorView bad = nv.tv;
		bad.bundle.planes[0].nbytes -= 1u;
		CHECK(validate_weight_matrix(&bad, 64u, 16u) == -EINVAL, "truncated plane 0 rejected");
	}
	{
		/* Non-positive / NaN / Inf weight_scale_2 and input_scale rejected */
		const float bad_vals[4] = {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
					   std::numeric_limits<float>::infinity()};
		for (float bv : bad_vals) {
			std::vector<uint8_t> bbuf = encode_f32({bv});
			TensorView bad_g = nv.tv;
			bad_g.bundle.planes[2].data = bbuf.data();
			CHECK(validate_weight_matrix(&bad_g, 64u, 16u) == -EINVAL,
			      "invalid weight_scale_2 rejected");
			TensorView bad_i = nv.tv;
			bad_i.bundle.planes[3].data = bbuf.data();
			CHECK(validate_weight_matrix(&bad_i, 64u, 16u) == -EINVAL,
			      "invalid input_scale rejected");
		}
	}
	{
		/* Unaligned K for NVFP4 (K=24) and MXFP4 (K=16) rejected */
		CHECK(fp4_validate_bundle(nv.tv.bundle, 24u, 16u, false, 1u) == -EINVAL,
		      "NVFP4 K % 16 != 0 rejected");
		Fp4SyntheticMatrix mx;
		mx.init(64u, 16u, true, false, false, PlaneLayout::InputVec, rng);
		CHECK(fp4_validate_bundle(mx.tv.bundle, 16u, 16u, false, 1u) == -EINVAL,
		      "MXFP4 K % 32 != 0 rejected");

		/* MXFP4 + global/input scale flag rejected */
		WeightBundle bad_mx = mx.tv.bundle;
		bad_mx.format_flags |= kFp4FlagHasGlobalScale;
		bad_mx.n_planes = 3u;
		CHECK(fp4_validate_bundle(bad_mx, 64u, 16u, false, 1u) == -EINVAL,
		      "MXFP4 with HasGlobalScale rejected");

		/* MXFP4 E8M0 0xFF NaN scale byte rejected */
		mx.s_bytes[5] = 0xFFu;
		CHECK(validate_weight_matrix(&mx.tv, 64u, 16u) == -EINVAL,
		      "MXFP4 E8M0 0xFF NaN scale byte rejected");

		/* NVFP4 FP8 E4M3FN 0x7F and 0xFF NaN weight_scale bytes rejected */
		for (uint8_t nan_b : {uint8_t{0x7Fu}, uint8_t{0xFFu}}) {
			Fp4SyntheticMatrix nv_nan;
			nv_nan.init(64u, 16u, false, true, false, PlaneLayout::InputVec, rng);
			nv_nan.s_bytes[7] = nan_b;
			CHECK(validate_weight_matrix(&nv_nan.tv, 64u, 16u) == -EINVAL,
			      "NVFP4 E4M3FN 0x7F/0xFF NaN weight_scale rejected in 2D");

			Fp4SyntheticExpert ex_nan;
			ex_nan.init(64u, 16u, 3u, false, true, false, false, PlaneLayout::InputVec, rng);
			ex_nan.s_bytes[ex_nan.s_bytes.size() - 1u] = nan_b;
			CHECK(validate_weight_expert(&ex_nan.tv, 64u, 16u, 3u) == -EINVAL,
			      "NVFP4 E4M3FN 0x7F/0xFF NaN weight_scale rejected in 3D expert");
		}
	}
	{
		/* 3D expert bad expert_stride rejected */
		Fp4SyntheticExpert ex;
		ex.init(64u, 16u, 3u, false, true, false, false, PlaneLayout::InputVec, rng);
		TensorView bad = ex.tv;
		bad.bundle.planes[2].expert_stride = 2u;
		CHECK(validate_weight_expert(&bad, 64u, 16u, 3u) == -EINVAL,
		      "bad scalar expert_stride rejected");
		bad = ex.tv;
		bad.bundle.planes[2].nbytes = 8u; /* only 2 experts instead of 3 */
		CHECK(validate_weight_expert(&bad, 64u, 16u, 3u) == -EINVAL,
		      "truncated per-expert weight_scale_2 rejected");
	}

	std::printf("[PASS] fp4_validation_and_registry\n");
}

void test_fp4_dequant_dot_block_and_slicing()
{
	std::mt19937 rng(20261203u);

	/* 1. 2D NVFP4 (2/3/4 planes) & MXFP4 (incl. E8M0 e=0 subnormal) exact dequant, block, dot, slice */
	struct Case2D { bool mxfp4; bool g; bool i; uint64_t K; uint64_t R; };
	const Case2D cases2d[] = {
		{false, false, false, 64u, 20u},
		{false, true,  false, 80u, 25u},
		{false, true,  true,  96u, 27u},
		{true,  false, false, 96u, 23u},
	};
	for (const Case2D &c : cases2d) {
		Fp4SyntheticMatrix m;
		m.init(c.K, c.R, c.mxfp4, c.g, c.i, PlaneLayout::InputVec, rng);
		if (c.mxfp4)
			m.s_bytes[0] = 0u; /* Exercise E8M0 e=0 -> 2^-127 subnormal */

		const uint32_t gs = c.mxfp4 ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
		std::vector<float> x(static_cast<size_t>(c.K));
		std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
		for (float &v : x) v = xdist(rng);

		std::vector<float> full_f32;
		CHECK(load_weight_f32(&m.tv, full_f32) == 0 &&
		      full_f32.size() == static_cast<size_t>(c.R * c.K),
		      "load_weight_f32 on 2D FP4");

		std::vector<float> row_out(static_cast<size_t>(c.K), 0.0f);
		std::vector<float> blk_out(gs, 0.0f);
		for (uint64_t r = 0u; r < c.R; r++) {
			dequant_weight_row(m.tv.bundle, r, c.K, row_out.data());
			double ref_dot = 0.0;
			for (uint64_t k = 0u; k < c.K; k++) {
				const float ref = m.ref_elem(r, k);
				CHECK(row_out[static_cast<size_t>(k)] == ref,
				      "dequant_weight_row bit-exact match");
				CHECK(full_f32[static_cast<size_t>(r * c.K + k)] == ref,
				      "load_weight_f32 bit-exact match");
				ref_dot += static_cast<double>(ref) *
					   static_cast<double>(x[static_cast<size_t>(k)]);
			}
			for (uint64_t b = 0u; b < c.K / gs; b++) {
				fp4_dequant_block(m.tv.bundle, r, b, c.K, blk_out.data());
				for (uint32_t j = 0u; j < gs; j++) {
					CHECK(blk_out[j] == m.ref_elem(r, b * gs + j),
					      "fp4_dequant_block bit-exact match");
				}
			}
			const float got_dot = dot_weight_row(m.tv.bundle, r, x.data(), c.K);
			const float tol = 1e-4f * std::max(1.0f, static_cast<float>(std::fabs(ref_dot)));
			CHECK(std::fabs(got_dot - static_cast<float>(ref_dot)) <= tol,
			      "dot_weight_row matches double-precision reference");
		}

		/* Verify input_scale does NOT change dequantized weights or dot product */
		if (c.i) {
			std::vector<uint8_t> alt_i = encode_f32({m.iscale * 17.5f});
			WeightBundle wb_alt = m.tv.bundle;
			wb_alt.planes[fp4_input_scale_plane(wb_alt.format_flags)].data = alt_i.data();
			std::vector<float> row_alt(static_cast<size_t>(c.K));
			dequant_weight_row(wb_alt, 0u, c.K, row_alt.data());
			dequant_weight_row(m.tv.bundle, 0u, c.K, row_out.data());
			CHECK(row_alt == row_out, "input_scale must NOT distort dequantized weights");
			CHECK(dot_weight_row(wb_alt, 0u, x.data(), c.K) ==
			      dot_weight_row(m.tv.bundle, 0u, x.data(), c.K),
			      "input_scale must NOT distort dot_weight_row");
		}

		/* Row slicing + chained aliased row slicing */
		TensorView sub1{};
		CHECK(slice_weight_rows(m.tv, 5u, 11u, sub1) == 0 &&
		      validate_weight_matrix(&sub1, c.K, 11u) == 0,
		      "slice_weight_rows on FP4");
		for (uint64_t r = 0u; r < 11u; r++) {
			dequant_weight_row(sub1.bundle, r, c.K, row_out.data());
			for (uint64_t k = 0u; k < c.K; k++)
				CHECK(row_out[static_cast<size_t>(k)] == m.ref_elem(5u + r, k),
				      "sliced FP4 dequant match");
			CHECK(dot_weight_row(sub1.bundle, r, x.data(), c.K) ==
			      dot_weight_row(m.tv.bundle, 5u + r, x.data(), c.K),
			      "sliced FP4 dot match");
		}
		TensorView sub2 = sub1;
		CHECK(slice_weight_rows(sub2, 3u, 5u, sub2) == 0 &&
		      validate_weight_matrix(&sub2, c.K, 5u) == 0,
		      "chained aliased slice_weight_rows on FP4");
		for (uint64_t r = 0u; r < 5u; r++) {
			CHECK(dot_weight_row(sub2.bundle, r, x.data(), c.K) ==
			      dot_weight_row(m.tv.bundle, 8u + r, x.data(), c.K),
			      "chained sliced FP4 dot match");
		}
	}

	/* OpaqueBlob scalar plane rejects row-slicing with -ENOTSUP (ADR 0002) */
	{
		Fp4SyntheticMatrix ob;
		ob.init(64u, 16u, false, true, false, PlaneLayout::OpaqueBlob, rng);
		TensorView dummy{};
		CHECK(slice_weight_rows(ob.tv, 0u, 8u, dummy) == -ENOTSUP,
		      "OpaqueBlob scalar plane row-slice returns -ENOTSUP");
	}

	/* 2. 3D experts: load_weight_f32 + slice_weight_expert_2d (shared & per-expert, InputVec & OpaqueBlob) */
	struct Case3D { bool mxfp4; bool g; bool i; bool shared; PlaneLayout lay; };
	const Case3D cases3d[] = {
		{false, true,  false, true,  PlaneLayout::InputVec},
		{false, true,  true,  false, PlaneLayout::InputVec},
		{false, true,  false, true,  PlaneLayout::OpaqueBlob},
		{false, true,  true,  false, PlaneLayout::OpaqueBlob},
		{true,  false, false, false, PlaneLayout::InputVec},
	};
	for (const Case3D &c : cases3d) {
		const uint64_t K = 64u, R = 20u, E = 3u;
		Fp4SyntheticExpert ex;
		ex.init(K, R, E, c.mxfp4, c.g, c.i, c.shared, c.lay, rng);

		std::vector<float> x(static_cast<size_t>(K));
		std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
		for (float &v : x) v = xdist(rng);

		std::vector<float> all_f32;
		CHECK(load_weight_f32(&ex.tv, all_f32) == 0 &&
		      all_f32.size() == static_cast<size_t>(E * R * K),
		      "load_weight_f32 on 3D FP4 expert");

		std::vector<float> row_out(static_cast<size_t>(K), 0.0f);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint64_t r = 0u; r < R; r++) {
				for (uint64_t k = 0u; k < K; k++) {
					CHECK(all_f32[static_cast<size_t>((e * R + r) * K + k)] ==
					      ex.ref_elem(e, r, k),
					      "3D FP4 load_weight_f32 matches per-expert ref");
				}
			}

			/* Full expert slice works for both InputVec and OpaqueBlob */
			TensorView e_full{};
			CHECK(slice_weight_expert_2d(ex.tv, e, 0u, 0u, e_full) == 0 &&
			      validate_weight_matrix(&e_full, K, R) == 0,
			      "slice_weight_expert_2d full expert");
			for (uint64_t r = 0u; r < R; r++) {
				dequant_weight_row(e_full.bundle, r, K, row_out.data());
				for (uint64_t k = 0u; k < K; k++)
					CHECK(row_out[static_cast<size_t>(k)] == ex.ref_elem(e, r, k),
					      "full expert slice dequant match");
			}

			/* Sub-row fused gate/up slice on InputVec (and -ENOTSUP on OpaqueBlob) */
			TensorView e_up = ex.tv;
			int rc = slice_weight_expert_2d(e_up, e, 10u, 10u, e_up);
			if (c.lay == PlaneLayout::OpaqueBlob && (c.g || c.i)) {
				CHECK(rc == -ENOTSUP, "sub-row expert slice on OpaqueBlob returns -ENOTSUP");
			} else {
				CHECK(rc == 0 && validate_weight_matrix(&e_up, K, 10u) == 0,
				      "aliased sub-row slice_weight_expert_2d");
				for (uint64_t r = 0u; r < 10u; r++) {
					CHECK(dot_weight_row(e_up.bundle, r, x.data(), K) ==
					      dot_weight_row(e_full.bundle, 10u + r, x.data(), K),
					      "sub-row expert slice dot match");
				}
			}
		}

		/* OOB expert / row checks */
		TensorView dummy{};
		CHECK(slice_weight_expert_2d(ex.tv, static_cast<uint32_t>(E), 0u, 0u, dummy) == -EINVAL,
		      "OOB expert_idx rejected");
	}

	/* OOB dequant_row / dot_row / dequant_block safety */
	{
		Fp4SyntheticMatrix m;
		m.init(32u, 4u, false, true, false, PlaneLayout::InputVec, rng);
		std::vector<float> out(32u, 42.0f), blk(16u, 42.0f), x(32u, 1.0f);
		dequant_weight_row(m.tv.bundle, 4u, 32u, out.data());
		for (float v : out)
			CHECK(v == 0.0f, "OOB dequant_weight_row zero-fills");
		fp4_dequant_block(m.tv.bundle, 0u, 2u, 32u, blk.data());
		for (float v : blk)
			CHECK(v == 0.0f, "OOB fp4_dequant_block zero-fills");
		CHECK(dot_weight_row(m.tv.bundle, 4u, x.data(), 32u) == 0.0f,
		      "OOB dot_weight_row returns 0.0f");
	}

	std::printf("[PASS] fp4_dequant_dot_block_and_slicing\n");
}

void add_nvfp4_2d(std::vector<SfTensor> &fp4_list,
		  std::vector<SfTensor> *ref_list,
		  const std::string &stem,
		  uint64_t R,
		  uint64_t K,
		  bool with_global,
		  bool with_input,
		  std::mt19937 &rng,
		  float gscale_lo = 0.05f,
		  float gscale_hi = 0.25f)
{
	const uint64_t K_half = K / 2u;
	const uint64_t Sk     = K / kFp4Nvfp4GroupSize;
	std::vector<uint8_t> w_bytes(static_cast<size_t>(R * K_half));
	std::vector<uint8_t> s_bytes(static_cast<size_t>(R * Sk));
	for (uint8_t &b : w_bytes) b = random_fp4_byte(rng);
	for (uint8_t &b : s_bytes) b = random_nvfp4_scale(rng);

	std::uniform_real_distribution<float> gdist(gscale_lo, gscale_hi);
	const float gscale = with_global ? gdist(rng) : 1.0f;
	const float iscale = with_input  ? gdist(rng) : 1.0f;

	fp4_list.push_back(SfTensor{stem + ".weight", "U8", {R, K_half}, w_bytes});
	fp4_list.push_back(SfTensor{stem + ".weight_scale", "F8_E4M3", {R, Sk}, s_bytes});
	if (with_global)
		fp4_list.push_back(SfTensor{stem + ".weight_scale_2", "F32", {1u}, encode_f32({gscale})});
	if (with_input)
		fp4_list.push_back(SfTensor{stem + ".input_scale", "F32", {1u}, encode_f32({iscale})});

	if (ref_list) {
		std::vector<float> deq(static_cast<size_t>(R * K));
		for (uint64_t r = 0u; r < R; r++) {
			for (uint64_t k = 0u; k < K; k++) {
				const uint8_t byte = w_bytes[static_cast<size_t>(r * K_half + (k / 2u))];
				const uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
				const float   sc   = fp4_f8e4m3_to_f32(s_bytes[static_cast<size_t>(r * Sk + (k / 16u))]) * gscale;
				deq[static_cast<size_t>(r * K + k)] = fp4_e2m1_decode(nib) * sc;
			}
		}
		add_float_sf_tensor(*ref_list, stem + ".weight", {R, K}, deq, "F32");
	}
}

void add_nvfp4_3d(std::vector<SfTensor> &fp4_list,
		  std::vector<SfTensor> *ref_list,
		  const std::string &stem,
		  uint64_t E,
		  uint64_t R,
		  uint64_t K,
		  bool per_expert_global,
		  bool with_input,
		  std::mt19937 &rng)
{
	const uint64_t K_half = K / 2u;
	const uint64_t Sk     = K / kFp4Nvfp4GroupSize;
	std::vector<uint8_t> w_bytes(static_cast<size_t>(E * R * K_half));
	std::vector<uint8_t> s_bytes(static_cast<size_t>(E * R * Sk));
	for (uint8_t &b : w_bytes) b = random_fp4_byte(rng);
	for (uint8_t &b : s_bytes) b = random_nvfp4_scale(rng);

	std::uniform_real_distribution<float> gdist(0.05f, 0.25f);
	std::vector<float> gscales(per_expert_global ? static_cast<size_t>(E) : 1u);
	for (float &v : gscales) v = gdist(rng);

	fp4_list.push_back(SfTensor{stem + ".weight", "U8", {E, R, K_half}, w_bytes});
	fp4_list.push_back(SfTensor{stem + ".weight_scale", "F8_E4M3", {E, R, Sk}, s_bytes});
	fp4_list.push_back(SfTensor{stem + ".weight_scale_2", "F32",
				    per_expert_global ? std::vector<uint64_t>{E} : std::vector<uint64_t>{1u},
				    encode_f32(gscales)});
	if (with_input) {
		std::vector<float> iscales(per_expert_global ? static_cast<size_t>(E) : 1u);
		for (float &v : iscales) v = gdist(rng);
		fp4_list.push_back(SfTensor{stem + ".input_scale", "F32",
					    per_expert_global ? std::vector<uint64_t>{E} : std::vector<uint64_t>{1u},
					    encode_f32(iscales)});
	}

	if (ref_list) {
		std::vector<float> deq(static_cast<size_t>(E * R * K));
		for (uint64_t e = 0u; e < E; e++) {
			const float gscale = per_expert_global ? gscales[static_cast<size_t>(e)] : gscales[0];
			for (uint64_t r = 0u; r < R; r++) {
				for (uint64_t k = 0u; k < K; k++) {
					const uint8_t byte = w_bytes[static_cast<size_t>((e * R + r) * K_half + (k / 2u))];
					const uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
					const float   sc   = fp4_f8e4m3_to_f32(s_bytes[static_cast<size_t>((e * R + r) * Sk + (k / 16u))]) * gscale;
					deq[static_cast<size_t>((e * R + r) * K + k)] = fp4_e2m1_decode(nib) * sc;
				}
			}
		}
		add_float_sf_tensor(*ref_list, stem + ".weight", {E, R, K}, deq, "F32");
	}
}

void add_mxfp4_2d(std::vector<SfTensor> &fp4_list,
		  std::vector<SfTensor> *ref_list,
		  const std::string &stem,
		  uint64_t R,
		  uint64_t K,
		  bool use_blocks_3d,
		  std::mt19937 &rng)
{
	const uint64_t K_half = K / 2u;
	const uint64_t G      = K / kFp4Mxfp4GroupSize;
	std::vector<uint8_t> w_bytes(static_cast<size_t>(R * K_half));
	std::vector<uint8_t> s_bytes(static_cast<size_t>(R * G));
	for (uint8_t &b : w_bytes) b = random_fp4_byte(rng);
	for (uint8_t &b : s_bytes) b = random_mxfp4_scale(rng);

	if (use_blocks_3d) {
		fp4_list.push_back(SfTensor{stem + ".blocks", "U8", {R, G, 16u}, w_bytes});
		fp4_list.push_back(SfTensor{stem + ".scales", "U8", {R, G}, s_bytes});
	} else {
		fp4_list.push_back(SfTensor{stem + ".weight", "U8", {R, K_half}, w_bytes});
		fp4_list.push_back(SfTensor{stem + ".weight_scale", "U8", {R, G}, s_bytes});
	}

	if (ref_list) {
		std::vector<float> deq(static_cast<size_t>(R * K));
		for (uint64_t r = 0u; r < R; r++) {
			for (uint64_t k = 0u; k < K; k++) {
				const uint8_t byte = w_bytes[static_cast<size_t>(r * K_half + (k / 2u))];
				const uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
				const float   sc   = fp4_e8m0_to_f32(s_bytes[static_cast<size_t>(r * G + (k / 32u))]);
				deq[static_cast<size_t>(r * K + k)] = fp4_e2m1_decode(nib) * sc;
			}
		}
		add_float_sf_tensor(*ref_list, stem + ".weight", {R, K}, deq, "F32");
	}
}

void add_mxfp4_3d(std::vector<SfTensor> &fp4_list,
		  std::vector<SfTensor> *ref_list,
		  const std::string &stem,
		  uint64_t E,
		  uint64_t R,
		  uint64_t K,
		  bool use_blocks_4d,
		  std::mt19937 &rng)
{
	const uint64_t K_half = K / 2u;
	const uint64_t G      = K / kFp4Mxfp4GroupSize;
	std::vector<uint8_t> w_bytes(static_cast<size_t>(E * R * K_half));
	std::vector<uint8_t> s_bytes(static_cast<size_t>(E * R * G));
	for (uint8_t &b : w_bytes) b = random_fp4_byte(rng);
	for (uint8_t &b : s_bytes) b = random_mxfp4_scale(rng);

	if (use_blocks_4d) {
		fp4_list.push_back(SfTensor{stem + ".blocks", "U8", {E, R, G, 16u}, w_bytes});
		fp4_list.push_back(SfTensor{stem + ".scales", "U8", {E, R, G}, s_bytes});
	} else {
		fp4_list.push_back(SfTensor{stem + ".weight", "U8", {E, R, K_half}, w_bytes});
		fp4_list.push_back(SfTensor{stem + ".weight_scale", "U8", {E, R, G}, s_bytes});
	}

	if (ref_list) {
		std::vector<float> deq(static_cast<size_t>(E * R * K));
		for (uint64_t e = 0u; e < E; e++) {
			for (uint64_t r = 0u; r < R; r++) {
				for (uint64_t k = 0u; k < K; k++) {
					const uint8_t byte = w_bytes[static_cast<size_t>((e * R + r) * K_half + (k / 2u))];
					const uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
					const float   sc   = fp4_e8m0_to_f32(s_bytes[static_cast<size_t>((e * R + r) * G + (k / 32u))]);
					deq[static_cast<size_t>((e * R + r) * K + k)] = fp4_e2m1_decode(nib) * sc;
				}
			}
		}
		add_float_sf_tensor(*ref_list, stem + ".weight", {E, R, K}, deq, "F32");
	}
}

void test_fp4_store_multishard_and_variants()
{
	std::mt19937 rng(7777u);

	/* 1. Multi-shard ModelOpt NVFP4 (quant_algo="NVFP4" & "FP4", standalone quantization_config.json)
	 *    with 2/3/4-plane dense, native 3D MoE, stacked per-expert 2D MoE, and BF16 passthrough. */
	for (int variant = 0; variant < 3; variant++) {
		TempDir td("store_nvfp4_v" + std::to_string(variant));
		if (variant == 0) {
			write_text(td.path / "config.json",
				R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":2,"hidden_size":64,"intermediate_size":64,"moe_intermediate_size":48,"num_experts":3,"num_experts_per_tok":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16}})");
		} else if (variant == 1) {
			write_text(td.path / "config.json",
				R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":2,"hidden_size":64,"intermediate_size":64,"moe_intermediate_size":48,"num_experts":3,"num_experts_per_tok":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"nvfp4"}})");
		} else {
			/* Standalone quantization_config.json with modelopt quant_algo="FP4" */
			write_text(td.path / "config.json",
				R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":2,"hidden_size":64,"intermediate_size":64,"moe_intermediate_size":48,"num_experts":3,"num_experts_per_tok":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1})");
			write_text(td.path / "quantization_config.json",
				R"({"quant_method":"modelopt","quant_algo":"FP4","group_size":16})");
		}

		std::vector<SfTensor> ts, ref_ts;
		add_float_sf_tensor(ts, "model.embed_tokens.weight", {32u, 64u},
				    std::vector<float>(32u * 64u, 0.25f), "BF16");
		add_float_sf_tensor(ts, "vision_tower.patch.weight", {16u},
				    std::vector<float>(16u, 1.0f), "BF16");

		/* Dense 4-plane (weight_scale_2 + input_scale), 3-plane (weight_scale_2), 2-plane */
		add_nvfp4_2d(ts, &ref_ts, "model.layers.0.self_attn.q_proj", 64u, 64u, true, true, rng);
		add_nvfp4_2d(ts, &ref_ts, "model.layers.0.self_attn.k_proj", 32u, 64u, true, false, rng);
		add_nvfp4_2d(ts, &ref_ts, "model.layers.0.self_attn.v_proj", 32u, 64u, false, false, rng);

		/* Native 3D MoE experts: per-expert weight_scale_2 + input_scale, and shared scalar */
		add_nvfp4_3d(ts, &ref_ts, "model.layers.0.mlp.switch_mlp.gate_proj", 3u, 48u, 64u, true, true, rng);
		add_nvfp4_3d(ts, &ref_ts, "model.layers.0.mlp.switch_mlp.up_proj", 3u, 48u, 64u, false, false, rng);

		/* Stacked per-expert 2D experts.{0..2}.* */
		std::vector<std::vector<float>> exp_refs(3u);
		for (uint32_t e = 0u; e < 3u; e++) {
			std::vector<SfTensor> tmp;
			add_nvfp4_2d(ts, &tmp,
				     "model.layers.1.mlp.experts." + std::to_string(e) + ".down_proj",
				     64u, 48u, true, true, rng);
			exp_refs[e].resize(64u * 48u);
			std::memcpy(exp_refs[e].data(), tmp[0].bytes.data(), tmp[0].bytes.size());
		}

		write_multishard_checkpoint(td.path, ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		CHECK(store && store->is_open() && store->shard_count() == 2u,
		      "multi-shard NVFP4 store must open 2 shards");

		/* Check dense 4-plane / 3-plane / 2-plane zero-copy materialize_bundle + materialize_tensor -ENOTSUP */
		const char *dnames[3] = {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"};
		const uint32_t exp_np[3] = {4u, 3u, 2u};
		const uint64_t exp_r[3]  = {64u, 32u, 32u};
		for (int i = 0; i < 3; i++) {
			const TensorView *tv = store->find_tensor(dnames[i]);
			CHECK(tv && tv->format == WeightFormat::Fp4 && tv->type == GgmlType::Unknown,
			      "NVFP4 dense view metadata");
			CHECK(tv->bundle.n_planes == exp_np[i] && tv->bundle.group_size == 16u,
			      "NVFP4 plane count & group_size");
			CHECK(validate_weight_matrix(tv, 64u, exp_r[i]) == 0, "NVFP4 dense validates");

			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(store->materialize_bundle(*tv, psc, wb, &err) == 0 && psc.empty(),
			      "NVFP4 dense materialize_bundle is zero-copy");

			std::vector<float> got_f32;
			CHECK(load_weight_f32(tv, got_f32) == 0, "NVFP4 load_weight_f32");
			std::vector<float> exp_f32(ref_ts[static_cast<size_t>(i)].bytes.size() / 4u);
			std::memcpy(exp_f32.data(), ref_ts[static_cast<size_t>(i)].bytes.data(),
				    ref_ts[static_cast<size_t>(i)].bytes.size());
			CHECK(got_f32 == exp_f32, "NVFP4 dense dequant bit-exact match");

			std::vector<uint8_t> sc;
			const uint8_t *ptr = nullptr;
			size_t nb = 0u;
			CHECK(store->materialize_tensor(*tv, sc, &ptr, &nb, &err) == -ENOTSUP &&
			      sc.empty() && sc.capacity() == 0u,
			      "materialize_tensor on NVFP4 returns -ENOTSUP without touching scratch");
		}

		/* Native 3D experts */
		const TensorView *g0 = store->find_tensor("blk.0.ffn_gate_exps.weight");
		const TensorView *u0 = store->find_tensor("blk.0.ffn_up_exps.weight");
		CHECK(g0 && validate_weight_expert(g0, 64u, 48u, 3u) == 0 &&
		      g0->bundle.n_planes == 4u && g0->bundle.planes[2].expert_stride == 4u,
		      "native 3D NVFP4 per-expert scale");
		CHECK(u0 && validate_weight_expert(u0, 64u, 48u, 3u) == 0 &&
		      u0->bundle.n_planes == 3u && u0->bundle.planes[2].expert_stride == 0u,
		      "native 3D NVFP4 shared scale");
		{
			std::vector<float> got_g, got_u;
			CHECK(load_weight_f32(g0, got_g) == 0 && load_weight_f32(u0, got_u) == 0,
			      "native 3D NVFP4 load_weight_f32");
			std::vector<float> exp_g(ref_ts[3].bytes.size() / 4u), exp_u(ref_ts[4].bytes.size() / 4u);
			std::memcpy(exp_g.data(), ref_ts[3].bytes.data(), ref_ts[3].bytes.size());
			std::memcpy(exp_u.data(), ref_ts[4].bytes.data(), ref_ts[4].bytes.size());
			CHECK(got_g == exp_g && got_u == exp_u, "native 3D NVFP4 dequant bit-exact match");
		}

		/* Stacked per-expert 2D experts.{0..2}.* */
		const TensorView *d1 = store->find_tensor("blk.1.ffn_down_exps.weight");
		CHECK(d1 && !d1->bundle.materialized && d1->data == nullptr,
		      "stacked NVFP4 experts descriptor is unmaterialized");
		CHECK(validate_weight_expert(d1, 48u, 64u, 3u) == 0,
		      "unmaterialized stacked NVFP4 experts descriptor validates");
		{
			std::vector<uint8_t> sc;
			const uint8_t *ptr = nullptr;
			size_t nb = 0u;
			CHECK(store->materialize_tensor(*d1, sc, &ptr, &nb, &err) == -ENOTSUP &&
			      sc.empty() && sc.capacity() == 0u,
			      "materialize_tensor on stacked NVFP4 experts fails fast before scratch");

			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(store->materialize_bundle(*d1, psc, wb, &err) == 0 &&
			      psc.size() == 4u && wb.materialized && wb.n_planes == 4u,
			      "stacked NVFP4 materialize_bundle produces 4 contiguous planes");
			TensorView mv = *d1;
			mv.bundle = wb;
			mv.data   = wb.planes[0].data;
			mv.nbytes = wb.planes[0].nbytes;
			CHECK(validate_weight_expert(&mv, 48u, 64u, 3u) == 0, "materialized stacked validates");

			std::vector<float> got_all;
			CHECK(load_weight_f32(&mv, got_all) == 0, "stacked NVFP4 load_weight_f32");
			for (uint32_t e = 0u; e < 3u; e++) {
				for (size_t j = 0u; j < 64u * 48u; j++) {
					CHECK(got_all[e * 64u * 48u + j] == exp_refs[e][j],
					      "stacked NVFP4 expert dequant matches per-expert ref");
				}
			}
		}
	}

	/* 2. Multi-shard OCP MXFP4: .blocks [R, K/32, 16] + .scales, .weight [R, K/2] + .weight_scale,
	 *    native 4D [E, R, K/32, 16] fused gate_up_proj + native 3D [E, R, K/2] down_proj. */
	{
		TempDir td("store_mxfp4_multishard");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"moe_intermediate_size":32,"num_experts":3,"num_experts_per_tok":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"mxfp4","group_size":32}})");

		std::vector<SfTensor> ts, ref_ts;
		add_mxfp4_2d(ts, &ref_ts, "model.layers.0.self_attn.q_proj", 64u, 64u, true, rng);
		add_mxfp4_2d(ts, &ref_ts, "model.layers.0.self_attn.k_proj", 32u, 64u, false, rng);
		add_mxfp4_3d(ts, &ref_ts, "model.layers.0.mlp.experts.gate_up_proj", 3u, 64u, 64u, true, rng);
		add_mxfp4_3d(ts, &ref_ts, "model.layers.0.mlp.switch_mlp.down_proj", 3u, 64u, 32u, false, rng);

		write_multishard_checkpoint(td.path, ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		CHECK(store && store->is_open() && store->shard_count() == 2u,
		      "multi-shard MXFP4 store opens 2 shards");

		const TensorView *q  = store->find_tensor("blk.0.attn_q.weight");
		const TensorView *k  = store->find_tensor("blk.0.attn_k.weight");
		const TensorView *gu = store->find_tensor("blk.0.ffn_gate_up_exps.weight");
		const TensorView *dn = store->find_tensor("blk.0.ffn_down_exps.weight");
		CHECK(q && validate_weight_matrix(q, 64u, 64u) == 0 &&
		      fp4_is_mxfp4(q->bundle.format_flags) && q->bundle.n_planes == 2u,
		      "MXFP4 3D-packed [R, K/32, 16] .blocks/.scales dense matrix");
		CHECK(k && validate_weight_matrix(k, 64u, 32u) == 0 &&
		      fp4_is_mxfp4(k->bundle.format_flags) && k->bundle.n_planes == 2u,
		      "MXFP4 2D [R, K/2] .weight/.weight_scale dense matrix");
		CHECK(gu && validate_weight_expert(gu, 64u, 64u, 3u) == 0,
		      "MXFP4 4D [E, R, K/32, 16] fused gate_up_proj experts");
		CHECK(dn && validate_weight_expert(dn, 32u, 64u, 3u) == 0,
		      "MXFP4 3D [E, R, K/2] down_proj experts");

		const TensorView *tvs[4] = {q, k, gu, dn};
		for (int i = 0; i < 4; i++) {
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(store->materialize_bundle(*tvs[i], psc, wb, &err) == 0 && psc.empty(),
			      "MXFP4 materialize_bundle is zero-copy");
			std::vector<float> got_f32;
			CHECK(load_weight_f32(tvs[i], got_f32) == 0, "MXFP4 load_weight_f32");
			std::vector<float> exp_f32(ref_ts[static_cast<size_t>(i)].bytes.size() / 4u);
			std::memcpy(exp_f32.data(), ref_ts[static_cast<size_t>(i)].bytes.data(),
				    ref_ts[static_cast<size_t>(i)].bytes.size());
			CHECK(got_f32 == exp_f32, "MXFP4 dequant bit-exact match");
		}
	}

	/* 3. MXFP4 _blocks / _scales suffix pairing (2D dense + 4D fused MoE experts) */
	{
		TempDir td("store_mxfp4_underscore_suffix");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"moe_intermediate_size":32,"num_experts":2,"num_experts_per_tok":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"mxfp4","group_size":32}})");

		std::vector<SfTensor> ts, ref_ts;
		add_mxfp4_2d(ts, &ref_ts, "model.layers.0.mlp.gate_proj", 32u, 64u, true, rng);
		ts[0].name = "model.layers.0.mlp.gate_proj_blocks";
		ts[1].name = "model.layers.0.mlp.gate_proj_scales";
		add_mxfp4_3d(ts, &ref_ts, "model.layers.0.mlp.experts.gate_up_proj", 2u, 64u, 64u, true, rng);
		ts[2].name = "model.layers.0.mlp.experts.gate_up_proj_blocks";
		ts[3].name = "model.layers.0.mlp.experts.gate_up_proj_scales";
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *g  = store->find_tensor("blk.0.ffn_gate.weight");
		const TensorView *gu = store->find_tensor("blk.0.ffn_gate_up_exps.weight");
		CHECK(g && validate_weight_matrix(g, 64u, 32u) == 0, "_blocks/_scales 2D validates");
		CHECK(gu && validate_weight_expert(gu, 64u, 64u, 2u) == 0, "_blocks/_scales 4D validates");
		std::vector<float> got_g, got_gu;
		CHECK(load_weight_f32(g, got_g) == 0 && load_weight_f32(gu, got_gu) == 0,
		      "_blocks/_scales load_weight_f32");
		std::vector<float> exp_g(ref_ts[0].bytes.size() / 4u), exp_gu(ref_ts[1].bytes.size() / 4u);
		std::memcpy(exp_g.data(), ref_ts[0].bytes.data(), ref_ts[0].bytes.size());
		std::memcpy(exp_gu.data(), ref_ts[1].bytes.data(), ref_ts[1].bytes.size());
		CHECK(got_g == exp_g && got_gu == exp_gu, "_blocks/_scales dequant bit-exact match");
	}

	/* 4. text_config.quantization_config routing + nested quantization.quant_algo/group_size with outer null */
	{
		TempDir td("store_text_config_nested_qcfg");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","quantization_config":{"modules_to_not_convert":["visual"]},"text_config":{"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"quantization_config":{"quant_method":"modelopt","group_size":null,"quantization":{"quant_algo":"NVFP4","group_size":16}}}})");
		std::vector<SfTensor> ts, ref_ts;
		add_nvfp4_2d(ts, &ref_ts, "model.layers.0.self_attn.q_proj", 32u, 64u, true, true, rng);
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *q = store->find_tensor("blk.0.attn_q.weight");
		CHECK(q && q->format == WeightFormat::Fp4 && validate_weight_matrix(q, 64u, 32u) == 0,
		      "text_config + nested quantization.quant_algo/group_size with outer null loads cleanly");
	}

	std::printf("[PASS] fp4_store_multishard_and_variants\n");
}

void test_fp4_store_negative_cases()
{
	std::mt19937 rng(8888u);

	auto check_open_rc = [&](const std::string &tag,
				 const std::string &cfg_json,
				 const std::vector<SfTensor> &ts,
				 int expected_rc) {
		TempDir td("neg_" + tag);
		write_text(td.path / "config.json", cfg_json);
		write_safetensors_file(td.path / "model.safetensors", ts);
		std::unique_ptr<ModelStore> store;
		std::string err;
		int rc = open_model_store(td.path.string(), store, &err);
		CHECK(rc == expected_rc, ("unexpected rc for " + tag + ": " + err).c_str());
	};

	const std::vector<SfTensor> minimal_bf16 = [&]() {
		std::vector<SfTensor> v;
		add_float_sf_tensor(v, "model.norm.weight", {32u}, std::vector<float>(32u, 1.0f), "BF16");
		return v;
	}();

	/* 1. Unsupported modelopt quant_algo -> -ENOTSUP */
	check_open_rc("modelopt_awq",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"modelopt","quant_algo":"W4A16_AWQ"}})",
		minimal_bf16, -ENOTSUP);
	check_open_rc("modelopt_fp8",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"modelopt","quant_algo":"FP8"}})",
		minimal_bf16, -ENOTSUP);
	check_open_rc("modelopt_missing_algo",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"modelopt"}})",
		minimal_bf16, -ENOTSUP);

	/* 2. Wrong group_size in quantization_config (incl. outer null + nested invalid group_size) -> -EINVAL */
	check_open_rc("nvfp4_bad_gs",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"nvfp4","group_size":32}})",
		minimal_bf16, -EINVAL);
	check_open_rc("mxfp4_bad_gs",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"mxfp4","group_size":16}})",
		minimal_bf16, -EINVAL);
	check_open_rc("modelopt_outer_null_nested_bad_gs",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"modelopt","group_size":null,"quantization":{"quant_algo":"NVFP4","group_size":32}}})",
		minimal_bf16, -EINVAL);

	const std::string nv_cfg =
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}})";
	const std::string mx_cfg =
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"quantization_config":{"quant_method":"mxfp4"}})";

	/* 3. Unaligned K (K=24 for NVFP4, K=16 for MXFP4) -> -EINVAL */
	{
		SfTensor w{"model.layers.0.self_attn.q_proj.weight", "U8", {16u, 12u}, std::vector<uint8_t>(16u * 12u, 0u)};
		SfTensor s{"model.layers.0.self_attn.q_proj.weight_scale", "F8_E4M3", {16u, 1u}, std::vector<uint8_t>(16u, 0x38u)};
		check_open_rc("nvfp4_unaligned_k", nv_cfg, {w, s}, -EINVAL);
	}
	{
		SfTensor w{"model.layers.0.self_attn.q_proj.weight", "U8", {16u, 8u}, std::vector<uint8_t>(16u * 8u, 0u)};
		SfTensor s{"model.layers.0.self_attn.q_proj.weight_scale", "U8", {16u, 1u}, std::vector<uint8_t>(16u, 127u)};
		check_open_rc("mxfp4_unaligned_k", mx_cfg, {w, s}, -EINVAL);
	}

	/* 4. Missing companion scale tensor -> -EINVAL */
	{
		SfTensor w{"model.layers.0.self_attn.q_proj.weight", "U8", {16u, 32u}, std::vector<uint8_t>(16u * 32u, 0u)};
		check_open_rc("nvfp4_missing_scale", nv_cfg, {w}, -EINVAL);
		check_open_rc("mxfp4_missing_scale", mx_cfg, {w}, -EINVAL);
	}

	/* 5. Mismatched scale shape & wrong scale dtype -> -EINVAL */
	{
		SfTensor w{"model.layers.0.self_attn.q_proj.weight", "U8", {16u, 32u}, std::vector<uint8_t>(16u * 32u, 0u)};
		SfTensor s_bad_sh{"model.layers.0.self_attn.q_proj.weight_scale", "F8_E4M3", {16u, 3u}, std::vector<uint8_t>(16u * 3u, 0x38u)};
		check_open_rc("nvfp4_bad_scale_shape", nv_cfg, {w, s_bad_sh}, -EINVAL);

		SfTensor s_bad_dt{"model.layers.0.self_attn.q_proj.weight_scale", "U8", {16u, 4u}, std::vector<uint8_t>(16u * 4u, 127u)};
		check_open_rc("nvfp4_bad_scale_dtype", nv_cfg, {w, s_bad_dt}, -EINVAL);

		SfTensor s_mx_dt{"model.layers.0.self_attn.q_proj.scales", "F8_E4M3", {16u, 2u}, std::vector<uint8_t>(16u * 2u, 0x38u)};
		check_open_rc("mxfp4_bad_scale_dtype", mx_cfg, {w, s_mx_dt}, -EINVAL);
	}

	/* 6. Negative / zero / NaN / Inf weight_scale_2 and input_scale -> -EINVAL */
	{
		const float bad_vals[4] = {0.0f, -0.5f, std::numeric_limits<float>::quiet_NaN(),
					   std::numeric_limits<float>::infinity()};
		for (int i = 0; i < 4; i++) {
			std::vector<SfTensor> ts_g;
			add_nvfp4_2d(ts_g, nullptr, "model.layers.0.self_attn.q_proj", 16u, 64u, false, false, rng);
			ts_g.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight_scale_2", "F32", {1u}, encode_f32({bad_vals[i]})});
			check_open_rc("nvfp4_bad_s2_" + std::to_string(i), nv_cfg, ts_g, -EINVAL);

			std::vector<SfTensor> ts_i;
			add_nvfp4_2d(ts_i, nullptr, "model.layers.0.self_attn.q_proj", 16u, 64u, true, false, rng);
			ts_i.push_back(SfTensor{"model.layers.0.self_attn.q_proj.input_scale", "F32", {1u}, encode_f32({bad_vals[i]})});
			check_open_rc("nvfp4_bad_in_" + std::to_string(i), nv_cfg, ts_i, -EINVAL);
		}
	}

	/* 7. MXFP4 E8M0 0xFF NaN scale & NVFP4 E4M3FN 0x7F/0xFF NaN scale -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		add_mxfp4_2d(ts, nullptr, "model.layers.0.self_attn.q_proj", 16u, 64u, true, rng);
		ts[1].bytes[3] = 0xFFu;
		check_open_rc("mxfp4_nan_e8m0", mx_cfg, ts, -EINVAL);

		for (uint8_t nan_b : {uint8_t{0x7Fu}, uint8_t{0xFFu}}) {
			std::vector<SfTensor> nv_ts;
			add_nvfp4_2d(nv_ts, nullptr, "model.layers.0.self_attn.q_proj", 16u, 64u, true, false, rng);
			nv_ts[1].bytes[4] = nan_b;
			check_open_rc("nvfp4_nan_f8_" + std::to_string(nan_b), nv_cfg, nv_ts, -EINVAL);
		}
	}

	/* 7b. Non-U8 .blocks / _blocks tensors must be rejected with -EINVAL (never float Direct) */
	{
		std::vector<SfTensor> ts_dot;
		add_float_sf_tensor(ts_dot, "model.layers.0.self_attn.q_proj.blocks", {16u, 64u},
				    std::vector<float>(16u * 64u, 0.25f), "BF16");
		check_open_rc("non_u8_dot_blocks", mx_cfg, ts_dot, -EINVAL);

		std::vector<SfTensor> ts_us;
		add_float_sf_tensor(ts_us, "model.layers.0.self_attn.q_proj_blocks", {16u, 64u},
				    std::vector<float>(16u * 64u, 0.25f), "F32");
		check_open_rc("non_u8_underscore_blocks", mx_cfg, ts_us, -EINVAL);
	}

	/* 8. Ambiguous .scales + .weight_scale or .blocks + .weight -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		add_mxfp4_2d(ts, nullptr, "model.layers.0.self_attn.q_proj", 16u, 64u, true, rng);
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight_scale", "U8", {16u, 2u},
				      std::vector<uint8_t>(32u, 127u)});
		check_open_rc("mxfp4_dual_scales", mx_cfg, ts, -EINVAL);
	}

	/* 9. Heterogeneous stacked experts (one with input_scale, one without) -> -EINVAL */
	{
		const std::string moe_cfg =
			R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"moe_intermediate_size":32,"num_experts":2,"num_experts_per_tok":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"nvfp4"}})";
		std::vector<SfTensor> ts;
		add_nvfp4_2d(ts, nullptr, "model.layers.0.mlp.experts.0.gate_proj", 32u, 64u, true, true, rng);
		add_nvfp4_2d(ts, nullptr, "model.layers.0.mlp.experts.1.gate_proj", 32u, 64u, true, false, rng);
		check_open_rc("nvfp4_hetero_experts", moe_cfg, ts, -EINVAL);
	}

	/* 10. materialize_bundle / materialize_tensor on unknown tensor -> -ENOENT */
	{
		TempDir td("neg_enoent");
		write_text(td.path / "config.json", nv_cfg);
		write_safetensors_file(td.path / "model.safetensors", minimal_bf16);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		TensorView missing{};
		missing.name   = "blk.99.missing.weight";
		missing.format = WeightFormat::GgmlBlock;
		missing.type   = GgmlType::BF16;

		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(missing, psc, wb, &err) == -ENOENT,
		      "materialize_bundle unknown tensor returns -ENOENT");
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		CHECK(store->materialize_tensor(missing, sc, &ptr, &nb, &err) == -ENOENT,
		      "materialize_tensor unknown tensor returns -ENOENT");
	}

	std::printf("[PASS] fp4_store_negative_cases\n");
}

void test_fp4_cpu_e2e_dense_nvfp4_parity()
{
	/* Multi-shard 2-layer dense Qwen3.5 (layer 0 LinearAttention, layer 1 FullAttention)
	 * quantized as ModelOpt NVFP4 (with weight_scale_2 + input_scale) vs F32 reference. */
	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */

	TempDir td_fp4("e2e_dense_nvfp4");
	TempDir td_ref("e2e_dense_nvfp4_ref");
	std::mt19937 rng(202611u);

	auto make_cfg = [&](bool with_fp4) {
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"]              = "qwen3_5";
		cfg["vocab_size"]              = static_cast<int64_t>(V);
		cfg["num_hidden_layers"]       = static_cast<int64_t>(L);
		cfg["hidden_size"]             = static_cast<int64_t>(D);
		cfg["intermediate_size"]       = static_cast<int64_t>(FF);
		cfg["num_attention_heads"]     = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"]     = static_cast<int64_t>(NKV);
		cfg["head_dim"]                = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"]            = 1e-6;
		cfg["rope_theta"]              = 10000.0;
		cfg["tie_word_embeddings"]     = false;
		cfg["full_attention_interval"] = 2;
		cfg["linear_conv_kernel_dim"]  = 4;
		cfg["linear_num_key_heads"]    = static_cast<int64_t>(SKH);
		cfg["linear_num_value_heads"]  = static_cast<int64_t>(SVH);
		cfg["linear_key_head_dim"]     = static_cast<int64_t>(SKD);
		cfg["linear_value_head_dim"]   = static_cast<int64_t>(SVD);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		lt.push_back("full_attention");
		cfg["layer_types"] = std::move(lt);
		if (with_fp4) {
			JsonValue qcfg = JsonValue::make_object();
			qcfg["quant_method"] = "modelopt";
			qcfg["quant_algo"]   = "NVFP4";
			qcfg["group_size"]   = 16;
			cfg["quantization_config"] = std::move(qcfg);
		}
		return json_stringify(cfg);
	};

	write_text(td_fp4.path / "config.json", make_cfg(true));
	write_text(td_ref.path / "config.json", make_cfg(false));

	std::vector<SfTensor> fp4_ts, ref_ts;
	auto add_shared = [&](const std::string &name,
			      const std::vector<uint64_t> &shape,
			      const std::vector<float> &vals,
			      const std::string &dt = "BF16") {
		add_float_sf_tensor(fp4_ts, name, shape, vals, dt);
		add_float_sf_tensor(ref_ts, name, shape, vals, dt);
	};

	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb(V * D), head(V * D);
	for (float &v : emb) v = edist(rng);
	for (float &v : head) v = edist(rng);
	add_shared("model.embed_tokens.weight", {V, D}, emb);
	add_shared("model.norm.weight", {D}, std::vector<float>(D, 0.05f));
	add_shared("lm_head.weight", {V, D}, head);

	/* Layer 0: LinearAttention + dense NVFP4 MLP */
	{
		const std::string p = "model.layers.0.";
		add_shared(p + "input_layernorm.weight", {D}, std::vector<float>(D, 0.02f));
		add_shared(p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.02f));
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "linear_attn.in_proj_qkv", SQKV, D, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "linear_attn.in_proj_z", SINN, D, true, false, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "linear_attn.in_proj_a", SVH, D, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "linear_attn.in_proj_b", SVH, D, true, false, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "linear_attn.out_proj", D, SINN, true, true, rng);
		add_shared(p + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f));
		add_shared(p + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
		add_shared(p + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f));
		add_shared(p + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f));
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "mlp.gate_proj", FF, D, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "mlp.up_proj", FF, D, true, false, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "mlp.down_proj", D, FF, true, true, rng);
	}
	/* Layer 1: FullAttention (gated Q) + dense NVFP4 MLP */
	{
		const std::string p = "model.layers.1.";
		add_shared(p + "input_layernorm.weight", {D}, std::vector<float>(D, 0.03f));
		add_shared(p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.01f));
		add_shared(p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
		add_shared(p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "self_attn.q_proj", 2u * NH * HD, D, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "self_attn.k_proj", NKV * HD, D, true, false, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "self_attn.v_proj", NKV * HD, D, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "self_attn.o_proj", D, NH * HD, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "mlp.gate_proj", FF, D, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "mlp.up_proj", FF, D, true, true, rng);
		add_nvfp4_2d(fp4_ts, &ref_ts, p + "mlp.down_proj", D, FF, true, false, rng);
	}

	write_multishard_checkpoint(td_fp4.path, fp4_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_fp4, s_ref;
	std::string err;
	CHECK(open_model_store(td_fp4.path.string(), s_fp4, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	ModelConfig cfg_fp4, cfg_ref;
	CHECK(s_fp4->parse_model_config(cfg_fp4, &err) == 0 &&
	      s_ref->parse_model_config(cfg_ref, &err) == 0, "parse configs");

	auto cpu_fp4 = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fp4->load_model(*s_fp4, cfg_fp4, 0u, L, true, true) == 0, "cpu_fp4 load dense");
	CHECK(cpu_ref->load_model(*s_ref, cfg_ref, 0u, L, true, true) == 0, "cpu_ref load dense");
	CHECK(cpu_fp4->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state");

	const int32_t prefill_toks[4] = {1, 7, 13, 29};
	std::vector<float> logits_fp4(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_fp4->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_fp4->run_layer_range(0u, L, 0u, 4u) == 0 &&
	      cpu_fp4->final_norm_and_lm_head(4u, true, logits_fp4.data()) == 0,
	      "cpu_fp4 dense prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, L, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, logits_ref.data()) == 0,
	      "cpu_ref dense prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp4[i]) && std::isfinite(logits_ref[i]),
		      "dense NVFP4 prefill logits finite");
		max_prefill_diff = std::max(max_prefill_diff, std::fabs(logits_fp4[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-4f, "dense NVFP4 prefill logit diff < 1e-4");

	const int32_t dec_tok = 5;
	CHECK(cpu_fp4->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_fp4->run_layer_range(0u, L, 4u, 1u) == 0 &&
	      cpu_fp4->final_norm_and_lm_head(1u, true, logits_fp4.data()) == 0,
	      "cpu_fp4 dense decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, L, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref dense decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp4[i]) && std::isfinite(logits_ref[i]),
		      "dense NVFP4 decode logits finite");
		max_decode_diff = std::max(max_decode_diff, std::fabs(logits_fp4[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-4f, "dense NVFP4 decode logit diff < 1e-4");

	std::printf("[PASS] fp4_cpu_e2e_dense_nvfp4_parity (prefill=%.3e, decode=%.3e)\n",
		    max_prefill_diff, max_decode_diff);
}

void test_fp4_cpu_e2e_qwen35_moe_parity(bool use_mxfp4)
{
	/* Synthetic 1-layer Qwen3.5 MoE checkpoint (LinearAttention + routed FP4 experts +
	 * shared FP4 expert) for both ModelOpt NVFP4 (per-expert 2D stacked) and OCP MXFP4
	 * (native 4D .blocks/.scales) vs exact dequantized F32 equivalent. */
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */
	const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;

	const std::string tag = use_mxfp4 ? "mxfp4" : "nvfp4";
	TempDir td_fp4("e2e_moe_" + tag);
	TempDir td_ref("e2e_moe_" + tag + "_ref");
	std::mt19937 rng(use_mxfp4 ? 202613u : 202612u);

	auto make_cfg = [&](bool with_fp4) {
		JsonValue tc = JsonValue::make_object();
		tc["model_type"]                      = "qwen3_5_moe_text";
		tc["vocab_size"]                      = static_cast<int64_t>(V);
		tc["num_hidden_layers"]               = 1;
		tc["hidden_size"]                     = static_cast<int64_t>(D);
		tc["num_attention_heads"]             = static_cast<int64_t>(NH);
		tc["num_key_value_heads"]             = static_cast<int64_t>(NKV);
		tc["head_dim"]                        = static_cast<int64_t>(HD);
		tc["rms_norm_eps"]                    = 1e-6;
		tc["tie_word_embeddings"]             = true;
		tc["full_attention_interval"]         = 4;
		tc["linear_conv_kernel_dim"]          = 4;
		tc["linear_num_key_heads"]            = static_cast<int64_t>(SKH);
		tc["linear_num_value_heads"]          = static_cast<int64_t>(SVH);
		tc["linear_key_head_dim"]             = static_cast<int64_t>(SKD);
		tc["linear_value_head_dim"]           = static_cast<int64_t>(SVD);
		tc["num_experts"]                     = static_cast<int64_t>(NE);
		tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
		tc["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
		tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		tc["layer_types"] = std::move(lt);

		JsonValue root = JsonValue::make_object();
		root["model_type"]  = "qwen3_5_moe";
		root["text_config"] = std::move(tc);
		if (with_fp4) {
			JsonValue qcfg = JsonValue::make_object();
			if (use_mxfp4) {
				qcfg["quant_method"] = "mxfp4";
				qcfg["group_size"]   = 32;
			} else {
				qcfg["quant_method"] = "modelopt";
				qcfg["quant_algo"]   = "NVFP4";
				qcfg["group_size"]   = 16;
			}
			root["quantization_config"] = std::move(qcfg);
		}
		return json_stringify(root);
	};

	write_text(td_fp4.path / "config.json", make_cfg(true));
	write_text(td_ref.path / "config.json", make_cfg(false));

	std::vector<SfTensor> fp4_ts, ref_ts;
	auto add_shared = [&](const std::string &name,
			      const std::vector<uint64_t> &shape,
			      const std::vector<float> &vals,
			      const std::string &dt = "BF16") {
		add_float_sf_tensor(fp4_ts, name, shape, vals, dt);
		add_float_sf_tensor(ref_ts, name, shape, vals, dt);
	};

	auto add_lin = [&](const std::string &stem, uint64_t R, uint64_t K) {
		if (use_mxfp4)
			add_mxfp4_2d(fp4_ts, &ref_ts, stem, R, K, true, rng);
		else
			add_nvfp4_2d(fp4_ts, &ref_ts, stem, R, K, true, true, rng);
	};

	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb_vals(V * D);
	for (float &v : emb_vals) v = edist(rng);
	add_shared("language_model.model.embed_tokens.weight", {V, D}, emb_vals);
	add_shared("language_model.model.norm.weight", {D}, std::vector<float>(D, 0.1f));

	const std::string p0 = "language_model.model.layers.0.";
	add_shared(p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f));
	add_shared(p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.05f));

	add_lin(p0 + "linear_attn.in_proj_qkv", SQKV, D);
	add_lin(p0 + "linear_attn.in_proj_z", SINN, D);
	add_lin(p0 + "linear_attn.in_proj_a", SVH, D);
	add_lin(p0 + "linear_attn.in_proj_b", SVH, D);
	add_lin(p0 + "linear_attn.out_proj", D, SINN);
	add_shared(p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f));
	add_shared(p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
	add_shared(p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f));
	add_shared(p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f));

	std::vector<float> gate_w(NE * D);
	for (float &v : gate_w) v = edist(rng);
	add_shared(p0 + "mlp.gate.weight", {NE, D}, gate_w);

	if (use_mxfp4) {
		/* Native 4D .blocks/.scales stacked switch_mlp experts */
		add_mxfp4_3d(fp4_ts, &ref_ts, p0 + "mlp.switch_mlp.gate_proj", NE, DFF_E, D, true, rng);
		add_mxfp4_3d(fp4_ts, &ref_ts, p0 + "mlp.switch_mlp.up_proj", NE, DFF_E, D, true, rng);
		add_mxfp4_3d(fp4_ts, &ref_ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E, true, rng);
	} else {
		/* Per-expert 2D experts.{e}.* stacked into 3D with per-expert weight_scale_2 + input_scale */
		for (uint32_t e = 0u; e < NE; e++) {
			const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
			add_nvfp4_2d(fp4_ts, &ref_ts, ep + "gate_proj", DFF_E, D, true, true, rng);
			add_nvfp4_2d(fp4_ts, &ref_ts, ep + "up_proj", DFF_E, D, true, true, rng);
			add_nvfp4_2d(fp4_ts, &ref_ts, ep + "down_proj", D, DFF_E, true, true, rng);
		}
	}

	add_shared(p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.02f));
	add_lin(p0 + "mlp.shared_expert.gate_proj", DFF_S, D);
	add_lin(p0 + "mlp.shared_expert.up_proj", DFF_S, D);
	add_lin(p0 + "mlp.shared_expert.down_proj", D, DFF_S);

	write_multishard_checkpoint(td_fp4.path, fp4_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_fp4, s_ref;
	std::string err;
	CHECK(open_model_store(td_fp4.path.string(), s_fp4, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	ModelConfig cfg_fp4, cfg_ref;
	CHECK(s_fp4->parse_model_config(cfg_fp4, &err) == 0 &&
	      s_ref->parse_model_config(cfg_ref, &err) == 0, "parse MoE configs");

	auto cpu_fp4 = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fp4->load_model(*s_fp4, cfg_fp4, 0u, 1u, true, true) == 0, "cpu_fp4 load moe");
	CHECK(cpu_ref->load_model(*s_ref, cfg_ref, 0u, 1u, true, true) == 0, "cpu_ref load moe");
	CHECK(cpu_fp4->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state moe");

	const int32_t prefill_toks[4] = {2, 6, 10, 14};
	std::vector<float> logits_fp4(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_fp4->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_fp4->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_fp4->final_norm_and_lm_head(4u, true, logits_fp4.data()) == 0,
	      "cpu_fp4 moe prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, logits_ref.data()) == 0,
	      "cpu_ref moe prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp4[i]) && std::isfinite(logits_ref[i]),
		      "MoE FP4 prefill logits finite");
		max_prefill_diff = std::max(max_prefill_diff, std::fabs(logits_fp4[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-4f, "MoE FP4 prefill logit diff < 1e-4");

	const int32_t dec_tok = 9;
	CHECK(cpu_fp4->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_fp4->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_fp4->final_norm_and_lm_head(1u, true, logits_fp4.data()) == 0,
	      "cpu_fp4 moe decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref moe decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp4[i]) && std::isfinite(logits_ref[i]),
		      "MoE FP4 decode logits finite");
		max_decode_diff = std::max(max_decode_diff, std::fabs(logits_fp4[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-4f, "MoE FP4 decode logit diff < 1e-4");

	std::printf("[PASS] fp4_cpu_e2e_qwen35_moe_%s_parity (prefill=%.3e, decode=%.3e)\n",
		    tag.c_str(), max_prefill_diff, max_decode_diff);
}

} /* namespace */

int main()
{
	test_fp4_scalar_decoders();
	test_fp4_validation_and_registry();
	test_fp4_dequant_dot_block_and_slicing();
	test_fp4_store_multishard_and_variants();
	test_fp4_store_negative_cases();
	test_fp4_cpu_e2e_dense_nvfp4_parity();
	test_fp4_cpu_e2e_qwen35_moe_parity(/*use_mxfp4=*/false);
	test_fp4_cpu_e2e_qwen35_moe_parity(/*use_mxfp4=*/true);

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fp4: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fp4: ALL TESTS PASSED\n");
	return 0;
}
