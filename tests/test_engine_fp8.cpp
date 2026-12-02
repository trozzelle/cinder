/*
 * Cinder: tests/test_engine_fp8.cpp
 *
 * Offline unit test suite for native FP8 E4M3FN 2D block-scaled weight format
 * contracts (PlaneDtype::F8E4M3, WeightFormat::Fp8Block2D, phased Tiled2D
 * spans), SafetensorsHfArchive FP8 dtype handling, and CPU QuantCpuOps oracle.
 */
#include "ggml_dequant.h"
#include "json.h"
#include "model_config.h"
#include "quant_format.h"
#include "safetensors_hf.h"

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

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_fp8_test_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir() { fs::remove_all(path); }
};

void test_fp8_contract_enums_and_phased_spans()
{
	/* Enum values and PlaneDtype metadata */
	CHECK(static_cast<uint32_t>(WeightFormat::Fp8Block2D) == 2u,
	      "WeightFormat::Fp8Block2D must equal 2");
	CHECK(static_cast<uint8_t>(PlaneDtype::F8E4M3) == 8u,
	      "PlaneDtype::F8E4M3 must equal 8");
	CHECK(plane_dtype_bytes(PlaneDtype::F8E4M3) == 1u,
	      "plane_dtype_bytes(F8E4M3) must be 1");
	CHECK(!plane_dtype_is_float(PlaneDtype::F8E4M3),
	      "plane_dtype_is_float(F8E4M3) must be false");

	WeightPlane def_pl{};
	CHECK(def_pl.tile_row_phase == 0u, "WeightPlane::tile_row_phase must default to 0");

	/* Tiled2D strict vs phased slicing and chained phased slicing */
	std::vector<uint8_t> buf(4u * 16u, 0x5Au); /* 4 tile rows x 16 bytes, tile_r = 16 -> 64 rows */
	WeightPlane p_tiled{};
	p_tiled.data           = buf.data();
	p_tiled.nbytes         = buf.size();
	p_tiled.row_bytes      = 16u;
	p_tiled.dtype          = PlaneDtype::F32;
	p_tiled.layout         = PlaneLayout::Tiled2D;
	p_tiled.tile_r         = 16u;
	p_tiled.tile_k         = 16u;
	p_tiled.tile_row_phase = 0u;

	size_t off = 999u, len = 999u;
	/* Strict default (out_row_phase == nullptr) must preserve -EINVAL on unaligned offset */
	CHECK(weight_plane_row_slice_span(p_tiled, 64u, 8u, 16u, off, len) == -EINVAL,
	      "strict Tiled2D row slice rejects unaligned row_off");
	CHECK(weight_plane_row_slice_span(p_tiled, 64u, 16u, 20u, off, len) == -EINVAL,
	      "strict Tiled2D row slice rejects non-tail unaligned n_rows");

	/* Phased slicing allows arbitrary row_off and n_rows */
	uint16_t phase = 0xFFFFu;
	CHECK(weight_plane_row_slice_span(p_tiled, 64u, 8u, 16u, off, len, &phase) == 0 &&
	      off == 0u && len == 32u && phase == 8u,
	      "phased Tiled2D slice (row_off=8, n_rows=16, tile_r=16) -> off=0, len=32, phase=8");

	/* Strict call rejects non-zero input tile_row_phase */
	WeightPlane p_sub = p_tiled;
	p_sub.data           = buf.data() + off;
	p_sub.nbytes         = len;
	p_sub.tile_row_phase = phase;
	CHECK(weight_plane_row_slice_span(p_sub, 16u, 0u, 16u, off, len) == -EINVAL,
	      "strict Tiled2D slice must reject non-zero input tile_row_phase");

	/* Chained phased slice: phase=8, row_off=10, n_rows=6 -> abs_off=18, tile_off=1, phase=2, tile_cnt=1 */
	uint16_t phase2 = 0xFFFFu;
	CHECK(weight_plane_row_slice_span(p_sub, 16u, 10u, 6u, off, len, &phase2) == 0 &&
	      off == 16u && len == 16u && phase2 == 2u,
	      "chained phased Tiled2D slice -> off=16, len=16, phase=2");

	/* weight_plane_byte_span accounts for tile_row_phase and rejects invalid phase */
	uint64_t span = 0u;
	CHECK(weight_plane_byte_span(p_sub, 16u, false, span) == 0 && span == 32u,
	      "weight_plane_byte_span(phase=8, tile_r=16, rows=16) == 2 * row_bytes");
	CHECK(weight_plane_byte_span(p_sub, 8u, false, span) == 0 && span == 16u,
	      "weight_plane_byte_span(phase=8, tile_r=16, rows=8) == 1 * row_bytes");
	CHECK(weight_plane_byte_span(p_sub, 9u, false, span) == 0 && span == 32u,
	      "weight_plane_byte_span(phase=8, tile_r=16, rows=9) == 2 * row_bytes");
	CHECK(weight_plane_byte_span(p_sub, 25u, false, span) == -EINVAL,
	      "weight_plane_byte_span(phase=8, tile_r=16, rows=25) exceeds nbytes=32");

	WeightPlane p_bad_phase = p_tiled;
	p_bad_phase.tile_row_phase = 16u; /* == tile_r */
	CHECK(weight_plane_byte_span(p_bad_phase, 16u, false, span) == -EINVAL,
	      "weight_plane_byte_span rejects tile_row_phase >= tile_r");
	CHECK(weight_plane_row_slice_span(p_bad_phase, 64u, 0u, 16u, off, len, &phase) == -EINVAL,
	      "phased weight_plane_row_slice_span rejects tile_row_phase >= tile_r");

	/* Overflow guard on eff_rows / abs_off */
	CHECK(weight_plane_byte_span(p_sub, UINT64_MAX, false, span) == -EINVAL,
	      "weight_plane_byte_span rejects eff_rows overflow");

	/* Non-Tiled2D layouts with out_row_phase != nullptr zero *out_row_phase */
	std::vector<uint8_t> raw(64u * 4u, 0u);
	WeightPlane p_rm{raw.data(), raw.size(), 4u, 0u, PlaneDtype::F32, PlaneLayout::RowMajor, 1u, 1u, 0u};
	phase = 7u;
	CHECK(weight_plane_row_slice_span(p_rm, 64u, 4u, 8u, off, len, &phase) == 0 &&
	      off == 16u && len == 32u && phase == 0u,
	      "RowMajor phased slice zeros out_row_phase");
	WeightPlane p_ov{raw.data(), raw.size(), 4u, 0u, PlaneDtype::F32, PlaneLayout::OutputVec, 1u, 1u, 0u};
	phase = 7u;
	CHECK(weight_plane_row_slice_span(p_ov, 64u, 4u, 8u, off, len, &phase) == 0 &&
	      off == 16u && len == 32u && phase == 0u,
	      "OutputVec phased slice zeros out_row_phase");
	WeightPlane p_iv{raw.data(), 4u, 0u, 0u, PlaneDtype::F32, PlaneLayout::InputVec, 1u, 1u, 0u};
	phase = 7u;
	CHECK(weight_plane_row_slice_span(p_iv, 64u, 4u, 8u, off, len, &phase) == 0 &&
	      off == 0u && len == 4u && phase == 0u,
	      "InputVec phased slice zeros out_row_phase");
	WeightPlane p_ob{raw.data(), 16u, 0u, 0u, PlaneDtype::U8, PlaneLayout::OpaqueBlob, 1u, 1u, 0u};
	phase = 7u;
	CHECK(weight_plane_row_slice_span(p_ob, 64u, 0u, 8u, off, len, &phase) == -ENOTSUP &&
	      phase == 0u,
	      "OpaqueBlob phased slice returns -ENOTSUP and zeros out_row_phase");

	std::printf("[PASS] fp8_contract_enums_and_phased_spans\n");
}

void test_safetensors_archive_fp8_dtypes()
{
	const std::string min_cfg =
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32})";

	/* 1. F8_E4M3 tensor opens cleanly with PlaneDtype::F8E4M3 and exact byte length R*K */
	{
		TempDir td("sf_f8e4m3");
		write_text(td.path / "config.json", min_cfg);
		SfTensor wt;
		wt.name  = "model.layers.0.self_attn.q_proj.weight";
		wt.dtype = "F8_E4M3";
		wt.shape = {16u, 32u};
		wt.bytes.resize(16u * 32u);
		for (size_t i = 0u; i < wt.bytes.size(); i++)
			wt.bytes[i] = static_cast<uint8_t>(i & 0x7Eu);
		write_safetensors_file(td.path / "model.safetensors", {wt});

		SafetensorsHfArchive arc;
		std::string err;
		CHECK(arc.open(td.path.string(), &err) == 0, err.c_str());
		auto it = arc.raw_tensors().find(wt.name);
		CHECK(it != arc.raw_tensors().end(), "F8_E4M3 tensor must be indexed");
		CHECK(it->second.dtype == PlaneDtype::F8E4M3, "F8_E4M3 must map to PlaneDtype::F8E4M3");
		CHECK(it->second.nbytes == 16u * 32u, "F8_E4M3 nbytes must equal R * K");
		CHECK(it->second.data != nullptr &&
		      std::memcmp(it->second.data, wt.bytes.data(), wt.bytes.size()) == 0,
		      "F8_E4M3 bytes must match mmap payload");
	}

	/* 2. F8_E4M3 byte-size mismatch fails with -EINVAL */
	{
		TempDir td("sf_f8e4m3_badlen");
		write_text(td.path / "config.json", min_cfg);
		SfTensor wt;
		wt.name  = "model.layers.0.self_attn.q_proj.weight";
		wt.dtype = "F8_E4M3";
		wt.shape = {16u, 32u};
		wt.bytes.resize(16u * 32u - 1u, 0u);
		write_safetensors_file(td.path / "model.safetensors", {wt});

		SafetensorsHfArchive arc;
		std::string err;
		CHECK(arc.open(td.path.string(), &err) == -EINVAL,
		      "F8_E4M3 byte size mismatch must fail with -EINVAL");
	}

	/* 3. F8_E5M2 is explicitly rejected with -ENOTSUP */
	{
		TempDir td("sf_f8e5m2");
		write_text(td.path / "config.json", min_cfg);
		SfTensor wt;
		wt.name  = "model.layers.0.self_attn.q_proj.weight";
		wt.dtype = "F8_E5M2";
		wt.shape = {16u, 32u};
		wt.bytes.resize(16u * 32u, 0u);
		write_safetensors_file(td.path / "model.safetensors", {wt});

		SafetensorsHfArchive arc;
		std::string err;
		int rc = arc.open(td.path.string(), &err);
		CHECK(rc == -ENOTSUP, "F8_E5M2 must be rejected with -ENOTSUP");
		CHECK(!err.empty() && err.find("F8_E5M2") != std::string::npos,
		      "F8_E5M2 error message must mention F8_E5M2");
	}

	std::printf("[PASS] safetensors_archive_fp8_dtypes\n");
}

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t f32_to_f16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	const uint32_t sign = (u >> 16) & 0x8000u;
	const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
	const uint32_t mant = (u >> 13) & 0x03FFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

std::vector<uint8_t> encode_scales(const std::vector<float> &vals, PlaneDtype dt,
				   std::vector<float> &roundtrip_f32)
{
	std::vector<uint8_t> out;
	roundtrip_f32.resize(vals.size());
	if (dt == PlaneDtype::F32) {
		out.resize(vals.size() * 4u);
		std::memcpy(out.data(), vals.data(), out.size());
		roundtrip_f32 = vals;
	} else if (dt == PlaneDtype::BF16) {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			uint16_t h = f32_to_bf16(vals[i]);
			std::memcpy(out.data() + i * 2u, &h, 2u);
			roundtrip_f32[i] = bf16_to_f32(h);
		}
	} else {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			uint16_t h = f32_to_f16(vals[i]);
			std::memcpy(out.data() + i * 2u, &h, 2u);
			roundtrip_f32[i] = f16_to_f32(h);
		}
	}
	return out;
}

uint8_t random_finite_fp8(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(0u, 255u);
	for (;;) {
		uint8_t b = static_cast<uint8_t>(dist(rng));
		if ((b & 0x7Fu) != 0x7Fu)
			return b;
	}
}

struct Fp8SyntheticMatrix {
	uint64_t             K = 0u;
	uint64_t             R = 0u;
	uint16_t             tile_r = 1u;
	uint16_t             tile_k = 1u;
	PlaneLayout          scale_layout = PlaneLayout::Tiled2D;
	PlaneDtype           scale_dtype  = PlaneDtype::F32;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<float>   s_f32;
	uint64_t             sr = 1u;
	uint64_t             sk = 1u;
	TensorView           tv{};

	void init(uint64_t in_k, uint64_t out_r, PlaneLayout slayout, PlaneDtype sdt,
		  uint16_t tr, uint16_t tk, std::mt19937 &rng)
	{
		K            = in_k;
		R            = out_r;
		tile_r       = tr;
		tile_k       = tk;
		scale_layout = slayout;
		scale_dtype  = sdt;

		w_bytes.resize(static_cast<size_t>(R * K));
		for (uint8_t &b : w_bytes)
			b = random_finite_fp8(rng);

		const size_t elem = plane_dtype_bytes(sdt);
		std::uniform_real_distribution<float> sdist(0.05f, 1.5f);
		std::vector<float> raw_s;
		uint32_t s_row_bytes = 0u;
		if (slayout == PlaneLayout::InputVec) {
			sr = 1u;
			sk = 1u;
			raw_s.push_back(sdist(rng));
			s_row_bytes = static_cast<uint32_t>(elem);
		} else if (slayout == PlaneLayout::OutputVec) {
			sr = R;
			sk = 1u;
			raw_s.resize(static_cast<size_t>(R));
			for (float &v : raw_s) v = sdist(rng);
			s_row_bytes = static_cast<uint32_t>(elem);
		} else {
			sr = (R + tr - 1u) / tr;
			sk = (K + tk - 1u) / tk;
			raw_s.resize(static_cast<size_t>(sr * sk));
			for (float &v : raw_s) v = sdist(rng);
			s_row_bytes = static_cast<uint32_t>(sk * elem);
		}
		s_bytes = encode_scales(raw_s, sdt, s_f32);

		tv = TensorView{};
		tv.name        = "test.fp8.weight";
		tv.format      = WeightFormat::Fp8Block2D;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 2u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = 1u;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();
		tv.bundle.format       = WeightFormat::Fp8Block2D;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = 2u;
		tv.bundle.bits         = 8u;
		tv.bundle.group_size   = (slayout == PlaneLayout::Tiled2D) ? tk : 0u;
		tv.bundle.materialized = true;
		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), static_cast<uint32_t>(K),
			static_cast<uint64_t>(w_bytes.size()),
			PlaneDtype::F8E4M3, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), s_row_bytes,
			(slayout == PlaneLayout::InputVec) ? 0u : static_cast<uint64_t>(s_bytes.size()),
			sdt, slayout,
			(slayout == PlaneLayout::Tiled2D) ? tr : static_cast<uint16_t>(1u),
			(slayout == PlaneLayout::Tiled2D) ? tk : static_cast<uint16_t>(1u),
			0u
		};
	}

	float ref_elem(uint64_t r, uint64_t k) const
	{
		float w = fp8_e4m3fn_to_f32(w_bytes[static_cast<size_t>(r * K + k)]);
		float s = 1.0f;
		if (scale_layout == PlaneLayout::InputVec)
			s = s_f32[0];
		else if (scale_layout == PlaneLayout::OutputVec)
			s = s_f32[static_cast<size_t>(r)];
		else
			s = s_f32[static_cast<size_t>((r / tile_r) * sk + (k / tile_k))];
		return w * s;
	}
};

struct Fp8SyntheticExpert {
	uint64_t             K = 0u;
	uint64_t             R = 0u;
	uint64_t             E = 0u;
	uint16_t             tile_r = 1u;
	uint16_t             tile_k = 1u;
	PlaneLayout          scale_layout = PlaneLayout::Tiled2D;
	PlaneDtype           scale_dtype  = PlaneDtype::F32;
	bool                 shared_scale = false;
	std::vector<uint8_t> w_bytes;
	std::vector<uint8_t> s_bytes;
	std::vector<float>   s_f32;
	uint64_t             sr = 1u;
	uint64_t             sk = 1u;
	TensorView           tv{};

	void init(uint64_t in_k, uint64_t out_r, uint64_t n_exp,
		  PlaneLayout slayout, PlaneDtype sdt,
		  uint16_t tr, uint16_t tk, bool shared, std::mt19937 &rng)
	{
		K            = in_k;
		R            = out_r;
		E            = n_exp;
		tile_r       = tr;
		tile_k       = tk;
		scale_layout = slayout;
		scale_dtype  = sdt;
		shared_scale = shared;

		w_bytes.resize(static_cast<size_t>(E * R * K));
		for (uint8_t &b : w_bytes)
			b = random_finite_fp8(rng);

		const size_t elem = plane_dtype_bytes(sdt);
		std::uniform_real_distribution<float> sdist(0.05f, 1.5f);
		std::vector<float> raw_s;
		uint32_t s_row_bytes = 0u;
		uint64_t s_exp_stride = 0u;

		if (slayout == PlaneLayout::InputVec) {
			sr = 1u;
			sk = 1u;
			const uint64_t count = shared ? 1u : E;
			raw_s.resize(static_cast<size_t>(count));
			for (float &v : raw_s) v = sdist(rng);
			s_row_bytes  = static_cast<uint32_t>(elem);
			s_exp_stride = shared ? 0u : static_cast<uint64_t>(elem);
		} else if (slayout == PlaneLayout::OutputVec) {
			sr = R;
			sk = 1u;
			raw_s.resize(static_cast<size_t>(E * R));
			for (float &v : raw_s) v = sdist(rng);
			s_row_bytes  = static_cast<uint32_t>(elem);
			s_exp_stride = R * elem;
		} else {
			sr = (R + tr - 1u) / tr;
			sk = (K + tk - 1u) / tk;
			raw_s.resize(static_cast<size_t>(E * sr * sk));
			for (float &v : raw_s) v = sdist(rng);
			s_row_bytes  = static_cast<uint32_t>(sk * elem);
			s_exp_stride = sr * sk * elem;
		}
		s_bytes = encode_scales(raw_s, sdt, s_f32);

		tv = TensorView{};
		tv.name        = "test.fp8.exps.weight";
		tv.format      = WeightFormat::Fp8Block2D;
		tv.type        = GgmlType::Unknown;
		tv.ndims       = 3u;
		tv.dims[0]     = K;
		tv.dims[1]     = R;
		tv.dims[2]     = E;
		tv.dims[3]     = 1u;
		tv.data        = w_bytes.data();
		tv.nbytes      = w_bytes.size();
		tv.bundle.format       = WeightFormat::Fp8Block2D;
		tv.bundle.ggml_type    = GgmlType::Unknown;
		tv.bundle.n_planes     = 2u;
		tv.bundle.bits         = 8u;
		tv.bundle.group_size   = (slayout == PlaneLayout::Tiled2D) ? tk : 0u;
		tv.bundle.materialized = true;
		tv.bundle.planes[0] = WeightPlane{
			w_bytes.data(), w_bytes.size(), static_cast<uint32_t>(K),
			R * K, PlaneDtype::F8E4M3, PlaneLayout::RowMajor, 1u, 1u, 0u
		};
		tv.bundle.planes[1] = WeightPlane{
			s_bytes.data(), s_bytes.size(), s_row_bytes,
			s_exp_stride, sdt, slayout,
			(slayout == PlaneLayout::Tiled2D) ? tr : static_cast<uint16_t>(1u),
			(slayout == PlaneLayout::Tiled2D) ? tk : static_cast<uint16_t>(1u),
			0u
		};
	}

	float ref_elem(uint64_t e, uint64_t r, uint64_t k) const
	{
		float w = fp8_e4m3fn_to_f32(w_bytes[static_cast<size_t>((e * R + r) * K + k)]);
		float s = 1.0f;
		if (scale_layout == PlaneLayout::InputVec)
			s = shared_scale ? s_f32[0] : s_f32[static_cast<size_t>(e)];
		else if (scale_layout == PlaneLayout::OutputVec)
			s = s_f32[static_cast<size_t>(e * R + r)];
		else
			s = s_f32[static_cast<size_t>((e * sr + (r / tile_r)) * sk + (k / tile_k))];
		return w * s;
	}
};

void test_fp8_e4m3fn_all_256_values()
{
	for (uint32_t i = 0u; i < 256u; i++) {
		const uint8_t b = static_cast<uint8_t>(i);
		const float   v = fp8_e4m3fn_to_f32(b);
		const bool    neg = (b & 0x80u) != 0u;
		const uint32_t e  = (b >> 3) & 0x0Fu;
		const uint32_t m  = b & 0x07u;

		CHECK(!std::isinf(v), "FP8 E4M3FN has no infinities");
		if (e == 15u && m == 7u) {
			CHECK(std::isnan(v), "0x7F and 0xFF must decode to NaN");
			continue;
		}
		CHECK(!std::isnan(v), "only 0x7F and 0xFF may decode to NaN");
		CHECK(std::signbit(v) == neg, "FP8 E4M3FN signbit must match bit 7");

		float expected = 0.0f;
		if (e == 0u) {
			expected = static_cast<float>(m) * (1.0f / 512.0f);
		} else {
			expected = std::ldexp(1.0f + static_cast<float>(m) / 8.0f,
					      static_cast<int>(e) - 7);
		}
		if (neg)
			expected = -expected;
		CHECK(v == expected, "FP8 E4M3FN decoded value must be bit-exact");
	}

	/* Spot checks for key landmark values */
	CHECK(fp8_e4m3fn_to_f32(0x00u) == 0.0f && !std::signbit(fp8_e4m3fn_to_f32(0x00u)), "+0.0f");
	CHECK(fp8_e4m3fn_to_f32(0x80u) == 0.0f && std::signbit(fp8_e4m3fn_to_f32(0x80u)), "-0.0f");
	CHECK(fp8_e4m3fn_to_f32(0x01u) == 0.001953125f, "0x01 == 2^-9");
	CHECK(fp8_e4m3fn_to_f32(0x81u) == -0.001953125f, "0x81 == -2^-9");
	CHECK(fp8_e4m3fn_to_f32(0x08u) == 0.015625f, "0x08 == 2^-6");
	CHECK(fp8_e4m3fn_to_f32(0x38u) == 1.0f, "0x38 == 1.0f");
	CHECK(fp8_e4m3fn_to_f32(0xB8u) == -1.0f, "0xB8 == -1.0f");
	CHECK(fp8_e4m3fn_to_f32(0x7Eu) == 448.0f, "0x7E == 448.0f");
	CHECK(fp8_e4m3fn_to_f32(0xFEu) == -448.0f, "0xFE == -448.0f");
	CHECK(std::isnan(fp8_e4m3fn_to_f32(0x7Fu)), "0x7F == NaN");
	CHECK(std::isnan(fp8_e4m3fn_to_f32(0xFFu)), "0xFF == NaN");

	std::printf("[PASS] fp8_e4m3fn_all_256_values\n");
}

void test_fp8_quant_cpu_ops_validation_and_registry()
{
	const QuantCpuOps *ops = find_quant_cpu_ops(WeightFormat::Fp8Block2D);
	CHECK(ops != nullptr && ops->format == WeightFormat::Fp8Block2D,
	      "find_quant_cpu_ops(Fp8Block2D) must return built-in handler");
	CHECK(register_quant_cpu_ops(ops) == -EEXIST,
	      "register_quant_cpu_ops must reject duplicate built-in Fp8Block2D with -EEXIST");

	std::mt19937 rng(12345u);
	const PlaneLayout layouts[] = {PlaneLayout::Tiled2D, PlaneLayout::OutputVec, PlaneLayout::InputVec};
	const PlaneDtype  dtypes[]  = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};

	/* Positive 2D validation across all 3 layouts x 3 float dtypes (incl. tail-padded R=130, K=192) */
	for (PlaneLayout lay : layouts) {
		for (PlaneDtype dt : dtypes) {
			Fp8SyntheticMatrix m;
			m.init(192u, 130u, lay, dt, 64u, 64u, rng);
			CHECK(validate_weight_matrix(&m.tv, 192u, 130u) == 0,
			      "valid 2D Fp8Block2D matrix must pass validation");
			CHECK(m.tv.total_nbytes() ==
			      static_cast<uint64_t>(m.w_bytes.size()) + static_cast<uint64_t>(m.s_bytes.size()),
			      "total_nbytes() must sum weight and scale planes");

			/* Unmaterialized descriptor with null data passes validation */
			TensorView unmat = m.tv;
			unmat.data = nullptr;
			unmat.bundle.materialized = false;
			unmat.bundle.planes[0].data = nullptr;
			unmat.bundle.planes[1].data = nullptr;
			CHECK(validate_weight_matrix(&unmat, 192u, 130u) == 0,
			      "unmaterialized 2D Fp8Block2D descriptor must pass validation");
		}
	}

	/* Positive 3D expert validation across all 3 layouts x 3 float dtypes + shared InputVec */
	for (PlaneLayout lay : layouts) {
		for (PlaneDtype dt : dtypes) {
			Fp8SyntheticExpert ex;
			ex.init(130u, 70u, 3u, lay, dt, 64u, 64u, false, rng);
			CHECK(validate_weight_expert(&ex.tv, 130u, 70u, 3u) == 0,
			      "valid 3D Fp8Block2D expert must pass validation");
		}
	}
	{
		Fp8SyntheticExpert ex_shared;
		ex_shared.init(64u, 32u, 4u, PlaneLayout::InputVec, PlaneDtype::BF16, 1u, 1u, true, rng);
		CHECK(validate_weight_expert(&ex_shared.tv, 64u, 32u, 4u) == 0,
		      "3D Fp8Block2D expert with shared expert_stride==0 InputVec scale must pass");
	}

	/* Negative validation cases (2D) */
	Fp8SyntheticMatrix base;
	base.init(192u, 130u, PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, rng);
	{
		TensorView bad = base.tv;
		bad.type = GgmlType::F32;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "non-Unknown tv.type rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.ggml_type = GgmlType::BF16;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "non-Unknown bundle.ggml_type rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.n_planes = 3u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "n_planes != 2 rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.bits = 4u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "bits != 8 rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[0].dtype = PlaneDtype::U8;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "plane 0 non-F8E4M3 rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[0].layout = PlaneLayout::Tiled2D;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "plane 0 non-RowMajor rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[0].row_bytes = 191u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "plane 0 bad row_bytes rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[0].nbytes -= 1u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "plane 0 truncated nbytes rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[1].dtype = PlaneDtype::F8E4M3;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "non-float scale dtype rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[1].layout = PlaneLayout::OpaqueBlob;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "OpaqueBlob scale layout rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[1].layout = PlaneLayout::RowMajor;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "RowMajor scale layout rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[1].row_bytes += 4u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "Tiled2D bad scale row_bytes rejected");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[1].tile_row_phase = 64u; /* == tile_r */
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL, "tile_row_phase >= tile_r rejected");
	}
	{
		/* Valid non-zero tile_row_phase=63 requires ceil((63+130)/64) = 4 tile rows, but base only has 3 */
		TensorView bad = base.tv;
		bad.bundle.planes[1].tile_row_phase = 63u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL,
		      "tile_row_phase pushing tile_rows beyond nbytes rejected");
		/* With tile_row_phase=60, ceil((60+130)/64) = ceil(190/64) = 3 tile rows -> fits! */
		bad.bundle.planes[1].tile_row_phase = 60u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == 0,
		      "valid non-zero tile_row_phase fitting nbytes accepted");
	}
	{
		TensorView bad = base.tv;
		bad.bundle.planes[1].data = nullptr;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL,
		      "materialized bundle with null scale data rejected");
	}

	/* Negative validation cases (3D experts) */
	{
		Fp8SyntheticExpert ex;
		ex.init(64u, 32u, 3u, PlaneLayout::Tiled2D, PlaneDtype::F32, 16u, 16u, false, rng);
		TensorView bad = ex.tv;
		bad.bundle.planes[1].tile_row_phase = 1u;
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with non-zero tile_row_phase rejected");

		bad = ex.tv;
		bad.bundle.planes[1].expert_stride = 4u; /* smaller than one expert's 2x4x4=32 B */
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with under-sized Tiled2D expert_stride rejected");

		Fp8SyntheticExpert ex_iv;
		ex_iv.init(64u, 32u, 3u, PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, false, rng);
		bad = ex_iv.tv;
		bad.bundle.planes[1].expert_stride = 2u; /* smaller than sizeof(F32)==4 */
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with InputVec expert_stride < elem_bytes rejected");
	}

	std::printf("[PASS] fp8_quant_cpu_ops_validation_and_registry\n");
}

void test_fp8_dequant_dot_load_and_slicing()
{
	std::mt19937 rng(20261202u);
	const PlaneLayout layouts[] = {PlaneLayout::Tiled2D, PlaneLayout::OutputVec, PlaneLayout::InputVec};
	const PlaneDtype  dtypes[]  = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};

	/* 1. 2D dequant_weight_row, dot_weight_row, load_weight_f32 across all layouts x dtypes */
	for (PlaneLayout lay : layouts) {
		for (PlaneDtype dt : dtypes) {
			/* Non-multiple K=195, R=45 with tile_r=16, tile_k=64 exercises partial tiles on both axes */
			const uint64_t K = 195u;
			const uint64_t R = 45u;
			Fp8SyntheticMatrix m;
			m.init(K, R, lay, dt, 16u, 64u, rng);
			CHECK(validate_weight_matrix(&m.tv, K, R) == 0, "valid non-multiple FP8 matrix");

			std::vector<float> x(static_cast<size_t>(K));
			std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
			for (float &v : x) v = xdist(rng);

			std::vector<float> full_f32;
			CHECK(load_weight_f32(&m.tv, full_f32) == 0 &&
			      full_f32.size() == static_cast<size_t>(R * K),
			      "load_weight_f32 on 2D Fp8Block2D");

			std::vector<float> row_out(static_cast<size_t>(K), 0.0f);
			for (uint64_t r = 0u; r < R; r++) {
				dequant_weight_row(m.tv.bundle, r, K, row_out.data());
				double ref_dot = 0.0;
				for (uint64_t k = 0u; k < K; k++) {
					const float ref = m.ref_elem(r, k);
					CHECK(row_out[static_cast<size_t>(k)] == ref,
					      "dequant_weight_row must match reference bit-for-bit");
					CHECK(full_f32[static_cast<size_t>(r * K + k)] == ref,
					      "load_weight_f32 must match reference bit-for-bit");
					ref_dot += static_cast<double>(ref) * static_cast<double>(x[static_cast<size_t>(k)]);
				}
				const float got_dot = dot_weight_row(m.tv.bundle, r, x.data(), K);
				const float tol = 1e-4f * std::max(1.0f, static_cast<float>(std::fabs(ref_dot)));
				CHECK(std::fabs(got_dot - static_cast<float>(ref_dot)) <= tol,
				      "dot_weight_row must match double-precision reference");
			}

			/* Aligned row slice: row_off=16, n_rows=16 */
			TensorView sub_aligned{};
			CHECK(slice_weight_rows(m.tv, 16u, 16u, sub_aligned) == 0 &&
			      validate_weight_matrix(&sub_aligned, K, 16u) == 0 &&
			      sub_aligned.bundle.planes[1].tile_row_phase == 0u,
			      "aligned slice_weight_rows");
			for (uint64_t r = 0u; r < 16u; r++) {
				dequant_weight_row(sub_aligned.bundle, r, K, row_out.data());
				for (uint64_t k = 0u; k < K; k++) {
					CHECK(row_out[static_cast<size_t>(k)] == m.ref_elem(16u + r, k),
					      "aligned sliced dequant must match source");
				}
				CHECK(dot_weight_row(sub_aligned.bundle, r, x.data(), K) ==
				      dot_weight_row(m.tv.bundle, 16u + r, x.data(), K),
				      "aligned sliced dot_weight_row must match source identically");
			}

			/* Unaligned row slice: row_off=7, n_rows=19 -> tile_row_phase=7 for Tiled2D */
			TensorView sub_unaligned{};
			CHECK(slice_weight_rows(m.tv, 7u, 19u, sub_unaligned) == 0 &&
			      validate_weight_matrix(&sub_unaligned, K, 19u) == 0,
			      "unaligned slice_weight_rows");
			const uint16_t exp_phase = (lay == PlaneLayout::Tiled2D) ? 7u : 0u;
			CHECK(sub_unaligned.bundle.planes[1].tile_row_phase == exp_phase,
			      "unaligned slice_weight_rows sets expected tile_row_phase");
			for (uint64_t r = 0u; r < 19u; r++) {
				dequant_weight_row(sub_unaligned.bundle, r, K, row_out.data());
				for (uint64_t k = 0u; k < K; k++) {
					CHECK(row_out[static_cast<size_t>(k)] == m.ref_elem(7u + r, k),
					      "unaligned sliced dequant must match source");
				}
				CHECK(dot_weight_row(sub_unaligned.bundle, r, x.data(), K) ==
				      dot_weight_row(m.tv.bundle, 7u + r, x.data(), K),
				      "unaligned sliced dot_weight_row must match source identically");
			}

			/* Chained unaligned slice on the phased slice (row_off=11, n_rows=6 -> original rows 18..23) */
			TensorView sub_chained = sub_unaligned;
			CHECK(slice_weight_rows(sub_chained, 11u, 6u, sub_chained) == 0 &&
			      validate_weight_matrix(&sub_chained, K, 6u) == 0,
			      "chained aliased slice_weight_rows");
			const uint16_t exp_phase2 = (lay == PlaneLayout::Tiled2D) ? 2u : 0u;
			CHECK(sub_chained.bundle.planes[1].tile_row_phase == exp_phase2,
			      "chained slice_weight_rows computes updated tile_row_phase");
			for (uint64_t r = 0u; r < 6u; r++) {
				dequant_weight_row(sub_chained.bundle, r, K, row_out.data());
				for (uint64_t k = 0u; k < K; k++) {
					CHECK(row_out[static_cast<size_t>(k)] == m.ref_elem(18u + r, k),
					      "chained sliced dequant must match original source");
				}
				CHECK(dot_weight_row(sub_chained.bundle, r, x.data(), K) ==
				      dot_weight_row(m.tv.bundle, 18u + r, x.data(), K),
				      "chained sliced dot_weight_row must match original source identically");
			}
		}
	}

	/* 2. 3D experts: load_weight_f32 + slice_weight_expert_2d (full, aligned, unaligned fused, shared InputVec) */
	struct ExpCase {
		PlaneLayout lay;
		PlaneDtype  dt;
		bool        shared;
	};
	const ExpCase exp_cases[] = {
		{PlaneLayout::Tiled2D,   PlaneDtype::F32,  false},
		{PlaneLayout::Tiled2D,   PlaneDtype::BF16, false},
		{PlaneLayout::Tiled2D,   PlaneDtype::F16,  false},
		{PlaneLayout::OutputVec, PlaneDtype::BF16, false},
		{PlaneLayout::InputVec,  PlaneDtype::F32,  false},
		{PlaneLayout::InputVec,  PlaneDtype::F16,  true},
	};
	for (const ExpCase &ec : exp_cases) {
		const uint64_t K = 70u;
		const uint64_t R = 20u; /* non-multiple of tile_r=8; fused split at row 10 -> phase 2 */
		const uint64_t E = 3u;
		Fp8SyntheticExpert ex;
		ex.init(K, R, E, ec.lay, ec.dt, 8u, 32u, ec.shared, rng);
		CHECK(validate_weight_expert(&ex.tv, K, R, E) == 0, "valid 3D FP8 expert");

		std::vector<float> x(static_cast<size_t>(K));
		std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
		for (float &v : x) v = xdist(rng);

		std::vector<float> all_f32;
		CHECK(load_weight_f32(&ex.tv, all_f32) == 0 &&
		      all_f32.size() == static_cast<size_t>(E * R * K),
		      "load_weight_f32 on 3D Fp8Block2D expert");

		std::vector<float> row_out(static_cast<size_t>(K), 0.0f);
		for (uint32_t e = 0u; e < E; e++) {
			/* Verify load_weight_f32 matches every expert/row/col */
			for (uint64_t r = 0u; r < R; r++) {
				for (uint64_t k = 0u; k < K; k++) {
					CHECK(all_f32[static_cast<size_t>((e * R + r) * K + k)] == ex.ref_elem(e, r, k),
					      "3D load_weight_f32 must respect expert boundaries");
				}
			}

			/* Full expert slice (n_rows == 0) */
			TensorView e_full{};
			CHECK(slice_weight_expert_2d(ex.tv, e, 0u, 0u, e_full) == 0 &&
			      validate_weight_matrix(&e_full, K, R) == 0,
			      "slice_weight_expert_2d full expert");
			for (uint64_t r = 0u; r < R; r++) {
				dequant_weight_row(e_full.bundle, r, K, row_out.data());
				for (uint64_t k = 0u; k < K; k++) {
					CHECK(row_out[static_cast<size_t>(k)] == ex.ref_elem(e, r, k),
					      "full expert slice dequant matches ref");
				}
			}

			/* Unaligned fused second-half slice (row_off=10, n_rows=10, aliased in-place) */
			TensorView e_up = ex.tv;
			CHECK(slice_weight_expert_2d(e_up, e, 10u, 10u, e_up) == 0 &&
			      validate_weight_matrix(&e_up, K, 10u) == 0,
			      "aliased unaligned slice_weight_expert_2d");
			const uint16_t exp_phase = (ec.lay == PlaneLayout::Tiled2D) ? 2u : 0u;
			CHECK(e_up.bundle.planes[1].tile_row_phase == exp_phase,
			      "unaligned expert slice sets expected tile_row_phase");
			for (uint64_t r = 0u; r < 10u; r++) {
				dequant_weight_row(e_up.bundle, r, K, row_out.data());
				for (uint64_t k = 0u; k < K; k++) {
					CHECK(row_out[static_cast<size_t>(k)] == ex.ref_elem(e, 10u + r, k),
					      "unaligned expert slice dequant matches ref");
				}
				CHECK(dot_weight_row(e_up.bundle, r, x.data(), K) ==
				      dot_weight_row(e_full.bundle, 10u + r, x.data(), K),
				      "unaligned expert slice dot matches full expert identically");
			}
		}

		/* OOB expert_idx & unmaterialized expert rejected */
		TensorView dummy{};
		CHECK(slice_weight_expert_2d(ex.tv, static_cast<uint32_t>(E), 0u, 0u, dummy) == -EINVAL,
		      "OOB expert_idx rejected");
		TensorView unmat = ex.tv;
		unmat.bundle.materialized = false;
		CHECK(slice_weight_expert_2d(unmat, 0u, 0u, 0u, dummy) == -EINVAL,
		      "unmaterialized expert slice rejected");
	}

	/* 3. Bounds safety: OOB row_idx zero-fills dequant_weight_row and returns 0.0f for dot_weight_row */
	{
		Fp8SyntheticMatrix m;
		m.init(32u, 4u, PlaneLayout::Tiled2D, PlaneDtype::F32, 2u, 16u, rng);
		std::vector<float> out(32u, 123.0f);
		std::vector<float> x(32u, 1.0f);
		dequant_weight_row(m.tv.bundle, 4u, 32u, out.data());
		for (float v : out)
			CHECK(v == 0.0f, "OOB dequant_weight_row must zero-fill");
		CHECK(dot_weight_row(m.tv.bundle, 4u, x.data(), 32u) == 0.0f,
		      "OOB dot_weight_row must return 0.0f");
	}

	std::printf("[PASS] fp8_dequant_dot_load_and_slicing\n");
}

} /* namespace */

int main()
{
	test_fp8_contract_enums_and_phased_spans();
	test_safetensors_archive_fp8_dtypes();
	test_fp8_e4m3fn_all_256_values();
	test_fp8_quant_cpu_ops_validation_and_registry();
	test_fp8_dequant_dot_load_and_slicing();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fp8: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fp8: ALL TESTS PASSED\n");
	return 0;
}
