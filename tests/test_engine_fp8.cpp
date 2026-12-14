/*
 * Cinder: tests/test_engine_fp8.cpp
 *
 * Offline unit test suite for native FP8 E4M3FN 2D block-scaled weight format
 * contracts (PlaneDtype::F8E4M3, WeightFormat::Fp8Block2D, phased Tiled2D
 * spans), SafetensorsHfArchive FP8 dtype handling, CPU QuantCpuOps oracle,
 * Fp8SafetensorsStore loader, open_model_store() routing, and end-to-end
 * CpuRefBackend forward-pass parity (dense + Qwen3.5 MoE).
 */
#include "backend.h"
#include "fp8_safetensors.h"
#include "ggml_dequant.h"
#include "json.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_format.h"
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

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_fp8_test_" + tag + "_" + std::to_string(getpid()));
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
	CHECK(weight_plane_byte_span(p_sub, 16u, /*is_expert=*/true, span) == -EINVAL,
	      "weight_plane_byte_span rejects non-zero tile_row_phase when is_expert=true");
	CHECK(weight_plane_byte_span(p_tiled, 16u, /*is_expert=*/true, span) == 0 && span == 16u,
	      "weight_plane_byte_span accepts zero tile_row_phase when is_expert=true");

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
	{
		/* Non-zero tile_row_phase on plane 0 rejected */
		TensorView bad = base.tv;
		bad.bundle.planes[0].tile_row_phase = 1u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL,
		      "plane 0 non-zero tile_row_phase rejected");
	}
	{
		/* Tiled2D with tile_r == 0 or tile_k == 0 rejected */
		TensorView bad = base.tv;
		bad.bundle.planes[1].tile_r = 0u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL,
		      "Tiled2D tile_r == 0 rejected");
		bad = base.tv;
		bad.bundle.planes[1].tile_k = 0u;
		CHECK(validate_weight_matrix(&bad, 192u, 130u) == -EINVAL,
		      "Tiled2D tile_k == 0 rejected");
	}
	{
		/* OutputVec bad row_bytes and non-zero tile_row_phase rejected */
		Fp8SyntheticMatrix ov;
		ov.init(64u, 32u, PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, rng);
		TensorView bad = ov.tv;
		bad.bundle.planes[1].row_bytes = 2u; /* != sizeof(F32) */
		CHECK(validate_weight_matrix(&bad, 64u, 32u) == -EINVAL,
		      "OutputVec bad row_bytes rejected");
		bad = ov.tv;
		bad.bundle.planes[1].tile_row_phase = 1u;
		CHECK(validate_weight_matrix(&bad, 64u, 32u) == -EINVAL,
		      "OutputVec non-zero tile_row_phase rejected");
	}
	{
		/* InputVec non-zero tile_row_phase rejected */
		Fp8SyntheticMatrix iv;
		iv.init(64u, 32u, PlaneLayout::InputVec, PlaneDtype::BF16, 1u, 1u, rng);
		TensorView bad = iv.tv;
		bad.bundle.planes[1].tile_row_phase = 1u;
		CHECK(validate_weight_matrix(&bad, 64u, 32u) == -EINVAL,
		      "InputVec non-zero tile_row_phase rejected");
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
		bad.bundle.planes[0].tile_row_phase = 1u;
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert plane 0 with non-zero tile_row_phase rejected");

		bad = ex.tv;
		bad.bundle.planes[1].expert_stride = 4u; /* smaller than one expert's 2x4x4=32 B */
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with under-sized Tiled2D expert_stride rejected");

		bad = ex.tv;
		bad.bundle.planes[0].nbytes -= 1u;
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with under-sized plane 0 nbytes rejected");

		bad = ex.tv;
		bad.bundle.planes[1].nbytes -= 1u;
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with under-sized Tiled2D plane 1 nbytes rejected");

		Fp8SyntheticExpert ex_ov;
		ex_ov.init(64u, 32u, 3u, PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, false, rng);
		bad = ex_ov.tv;
		bad.bundle.planes[1].nbytes -= 2u;
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with under-sized OutputVec plane 1 nbytes rejected");

		Fp8SyntheticExpert ex_iv;
		ex_iv.init(64u, 32u, 3u, PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, false, rng);
		bad = ex_iv.tv;
		bad.bundle.planes[1].expert_stride = 2u; /* smaller than sizeof(F32)==4 */
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with InputVec expert_stride < elem_bytes rejected");

		bad = ex_iv.tv;
		bad.bundle.planes[1].nbytes -= 1u;
		CHECK(validate_weight_expert(&bad, 64u, 32u, 3u) == -EINVAL,
		      "3D expert with under-sized InputVec plane 1 nbytes rejected");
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

	/* 3. Bounds safety: OOB row_idx, slice_weight_rows OOB/n_rows==0, load_weight_f32 negative cases */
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

		TensorView dummy{};
		CHECK(slice_weight_rows(m.tv, 0u, 0u, dummy) == -EINVAL,
		      "slice_weight_rows with n_rows == 0 rejected");
		CHECK(slice_weight_rows(m.tv, 5u, 1u, dummy) == -EINVAL,
		      "slice_weight_rows with row_off > R rejected");
		CHECK(slice_weight_rows(m.tv, 3u, 2u, dummy) == -EINVAL,
		      "slice_weight_rows with row_off + n_rows > R rejected");

		std::vector<float> f32_out;
		TensorView bad_1d = m.tv;
		bad_1d.ndims = 1u;
		bad_1d.dims[1] = 1u;
		CHECK(load_weight_f32(&bad_1d, f32_out) == -EINVAL,
		      "load_weight_f32 on 1D Fp8Block2D rejected");

		TensorView unmat = m.tv;
		unmat.bundle.materialized = false;
		CHECK(load_weight_f32(&unmat, f32_out) == -EINVAL,
		      "load_weight_f32 on unmaterialized Fp8Block2D rejected");
	}

	std::printf("[PASS] fp8_dequant_dot_load_and_slicing\n");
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
	PlaneDtype dt = PlaneDtype::BF16;
	if (dtype == "F32") dt = PlaneDtype::F32;
	else if (dtype == "F16") dt = PlaneDtype::F16;
	std::vector<float> rt;
	t.bytes = encode_scales(vals, dt, rt);
	list.push_back(std::move(t));
}

const char *plane_dtype_sf_str(PlaneDtype dt)
{
	if (dt == PlaneDtype::F32)  return "F32";
	if (dt == PlaneDtype::F16)  return "F16";
	return "BF16";
}

/*
 * Helper to generate an FP8 E4M3 weight + scale tensor pair in `fp8_list` AND
 * optionally append its exact dequantized F32 equivalent to `ref_list`.
 */
void add_fp8_pair_2d(std::vector<SfTensor> &fp8_list,
		     std::vector<SfTensor> *ref_list,
		     const std::string &stem,
		     uint64_t R,
		     uint64_t K,
		     PlaneLayout s_layout,
		     PlaneDtype s_dtype,
		     uint16_t tile_r,
		     uint16_t tile_k,
		     const std::string &scale_suffix,
		     const std::vector<uint64_t> &explicit_scale_shape,
		     std::mt19937 &rng,
		     float scale_lo = 0.01f,
		     float scale_hi = 0.08f)
{
	std::vector<uint8_t> w_bytes(static_cast<size_t>(R * K));
	for (uint8_t &b : w_bytes) {
		/* Keep magnitudes modest for well-conditioned forward passes */
		std::uniform_int_distribution<uint32_t> mag(0u, 0x4Fu);
		std::uniform_int_distribution<uint32_t> sgn(0u, 1u);
		b = static_cast<uint8_t>(mag(rng) | (sgn(rng) << 7));
	}

	uint64_t sr = 1u, sk = 1u;
	std::vector<uint64_t> s_shape = explicit_scale_shape;
	if (s_layout == PlaneLayout::InputVec) {
		sr = 1u; sk = 1u;
		if (s_shape.empty() && explicit_scale_shape.empty()) {
			/* Caller may intentionally pass empty {} for 0D scalar */
		}
	} else if (s_layout == PlaneLayout::OutputVec) {
		sr = R; sk = 1u;
		if (s_shape.empty())
			s_shape = {R, 1u};
	} else {
		sr = (R + tile_r - 1u) / tile_r;
		sk = (K + tile_k - 1u) / tile_k;
		if (s_shape.empty())
			s_shape = {sr, sk};
	}

	std::uniform_real_distribution<float> sdist(scale_lo, scale_hi);
	std::vector<float> raw_s(static_cast<size_t>(sr * sk));
	for (float &v : raw_s)
		v = sdist(rng);
	std::vector<float> s_f32;
	std::vector<uint8_t> s_bytes = encode_scales(raw_s, s_dtype, s_f32);

	SfTensor wt;
	wt.name  = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {R, K};
	wt.bytes = w_bytes;
	fp8_list.push_back(std::move(wt));

	SfTensor st;
	st.name  = stem + scale_suffix;
	st.dtype = plane_dtype_sf_str(s_dtype);
	st.shape = s_shape;
	st.bytes = std::move(s_bytes);
	fp8_list.push_back(std::move(st));

	if (ref_list) {
		std::vector<float> deq(static_cast<size_t>(R * K));
		for (uint64_t r = 0u; r < R; r++) {
			for (uint64_t k = 0u; k < K; k++) {
				float w = fp8_e4m3fn_to_f32(w_bytes[static_cast<size_t>(r * K + k)]);
				float s = 1.0f;
				if (s_layout == PlaneLayout::InputVec)
					s = s_f32[0];
				else if (s_layout == PlaneLayout::OutputVec)
					s = s_f32[static_cast<size_t>(r)];
				else
					s = s_f32[static_cast<size_t>((r / tile_r) * sk + (k / tile_k))];
				deq[static_cast<size_t>(r * K + k)] = w * s;
			}
		}
		add_float_sf_tensor(*ref_list, stem + ".weight", {R, K}, deq, "F32");
	}
}

void add_fp8_pair_3d(std::vector<SfTensor> &fp8_list,
		     std::vector<SfTensor> *ref_list,
		     const std::string &stem,
		     uint64_t E,
		     uint64_t R,
		     uint64_t K,
		     PlaneLayout s_layout,
		     PlaneDtype s_dtype,
		     uint16_t tile_r,
		     uint16_t tile_k,
		     bool shared_input_scale,
		     const std::string &scale_suffix,
		     const std::vector<uint64_t> &s_shape,
		     std::mt19937 &rng,
		     float scale_lo = 0.01f,
		     float scale_hi = 0.08f)
{
	std::vector<uint8_t> w_bytes(static_cast<size_t>(E * R * K));
	for (uint8_t &b : w_bytes) {
		std::uniform_int_distribution<uint32_t> mag(0u, 0x4Fu);
		std::uniform_int_distribution<uint32_t> sgn(0u, 1u);
		b = static_cast<uint8_t>(mag(rng) | (sgn(rng) << 7));
	}

	uint64_t sr = 1u, sk = 1u, n_s = 1u;
	if (s_layout == PlaneLayout::InputVec) {
		n_s = shared_input_scale ? 1u : E;
	} else if (s_layout == PlaneLayout::OutputVec) {
		sr = R; sk = 1u; n_s = E * R;
	} else {
		sr = (R + tile_r - 1u) / tile_r;
		sk = (K + tile_k - 1u) / tile_k;
		n_s = E * sr * sk;
	}

	std::uniform_real_distribution<float> sdist(scale_lo, scale_hi);
	std::vector<float> raw_s(static_cast<size_t>(n_s));
	for (float &v : raw_s)
		v = sdist(rng);
	std::vector<float> s_f32;
	std::vector<uint8_t> s_bytes = encode_scales(raw_s, s_dtype, s_f32);

	SfTensor wt;
	wt.name  = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {E, R, K};
	wt.bytes = w_bytes;
	fp8_list.push_back(std::move(wt));

	SfTensor st;
	st.name  = stem + scale_suffix;
	st.dtype = plane_dtype_sf_str(s_dtype);
	st.shape = s_shape;
	st.bytes = std::move(s_bytes);
	fp8_list.push_back(std::move(st));

	if (ref_list) {
		std::vector<float> deq(static_cast<size_t>(E * R * K));
		for (uint64_t e = 0u; e < E; e++) {
			for (uint64_t r = 0u; r < R; r++) {
				for (uint64_t k = 0u; k < K; k++) {
					float w = fp8_e4m3fn_to_f32(w_bytes[static_cast<size_t>((e * R + r) * K + k)]);
					float s = 1.0f;
					if (s_layout == PlaneLayout::InputVec)
						s = shared_input_scale ? s_f32[0] : s_f32[static_cast<size_t>(e)];
					else if (s_layout == PlaneLayout::OutputVec)
						s = s_f32[static_cast<size_t>(e * R + r)];
					else
						s = s_f32[static_cast<size_t>((e * sr + (r / tile_r)) * sk + (k / tile_k))];
					deq[static_cast<size_t>((e * R + r) * K + k)] = w * s;
				}
			}
		}
		add_float_sf_tensor(*ref_list, stem + ".weight", {E, R, K}, deq, "F32");
	}
}

void test_fp8_store_2d_layouts_and_routing()
{
	std::mt19937 rng(7777u);

	/* 1. 2D block-scaled weight_scale_inv: [128,128] + tail-padded [130,192] with [64,64] across F32/BF16/F16,
	 *    plus static activation_scheme with input_scale/activation_scale ignored, mixed BF16 passthrough,
	 *    and open_model_store() auto-routing for both directory and single .safetensors file. */
	{
		TempDir td("store_2d_tiled");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":192,"intermediate_size":130,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"quantization_config":{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"static","weight_block_size":[64,64]}})");

		std::vector<SfTensor> fp8_ts, ref_ts;
		add_float_sf_tensor(fp8_ts, "model.embed_tokens.weight", {32u, 192u},
				    std::vector<float>(32u * 192u, 0.25f), "BF16");
		add_float_sf_tensor(fp8_ts, "model.norm.weight", {192u},
				    std::vector<float>(192u, 1.0f), "BF16");
		add_float_sf_tensor(fp8_ts, "lm_head.weight", {32u, 192u},
				    std::vector<float>(32u * 192u, -0.125f), "BF16");
		/* Vision key should be ignored cleanly */
		add_float_sf_tensor(fp8_ts, "vision_tower.patch_embed.weight", {16u},
				    std::vector<float>(16u, 0.5f), "BF16");

		/* Tail-padded [130, 192] -> Sr=3, Sk=3 across F32, BF16, F16 */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.mlp.gate_proj", 130u, 192u,
				PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.mlp.up_proj", 130u, 192u,
				PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.mlp.down_proj", 192u, 130u,
				PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 64u, ".weight_scale_inv", {}, rng);
		/* Exact [128, 128] -> Sr=2, Sk=2 + auxiliary input_scale & activation_scale ignored */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.self_attn.q_proj", 128u, 128u,
				PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_float_sf_tensor(fp8_ts, "model.layers.0.self_attn.q_proj.input_scale", {1u}, {0.5f}, "F32");
		add_float_sf_tensor(fp8_ts, "model.layers.0.self_attn.q_proj.activation_scale", {}, {0.25f}, "F32");

		write_safetensors_file(td.path / "model.safetensors", fp8_ts);

		/* Route via directory AND via direct .safetensors path */
		for (int mode = 0; mode < 2; mode++) {
			std::string open_path = (mode == 0) ? td.path.string()
							    : (td.path / "model.safetensors").string();
			std::unique_ptr<ModelStore> store;
			std::string err;
			CHECK(open_model_store(open_path, store, &err) == 0, err.c_str());
			CHECK(store && store->is_open(), "open_model_store must open FP8 store");

			/* Verify BF16 passthrough */
			const TensorView *emb = store->find_tensor("token_embd.weight");
			CHECK(emb && emb->format == WeightFormat::GgmlBlock && emb->type == GgmlType::BF16,
			      "unquantized BF16 embed_tokens passthrough");

			/* Verify Tiled2D tail-padded bundles and zero-copy materialize_bundle() */
			const char *names[3] = {"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"};
			const PlaneDtype dts[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};
			const uint64_t ks[3] = {192u, 192u, 130u};
			const uint64_t rs[3] = {130u, 130u, 192u};
			for (int i = 0; i < 3; i++) {
				const TensorView *tv = store->find_tensor(names[i]);
				CHECK(tv != nullptr, "FP8 canonical tensor must exist");
				CHECK(tv->format == WeightFormat::Fp8Block2D && tv->type == GgmlType::Unknown,
				      "FP8 tensor must use WeightFormat::Fp8Block2D + GgmlType::Unknown");
				CHECK(validate_weight_matrix(tv, ks[i], rs[i]) == 0,
				      "FP8 loaded tensor must pass validate_weight_matrix");
				CHECK(tv->bundle.planes[1].layout == PlaneLayout::Tiled2D &&
				      tv->bundle.planes[1].dtype == dts[i] &&
				      tv->bundle.planes[1].tile_r == 64u &&
				      tv->bundle.planes[1].tile_k == 64u &&
				      tv->bundle.group_size == 64u,
				      "Tiled2D metadata must match config weight_block_size");

				std::vector<std::vector<uint8_t>> pscratch;
				WeightBundle wb{};
				CHECK(store->materialize_bundle(*tv, pscratch, wb, &err) == 0, err.c_str());
				CHECK(pscratch.empty(), "2D FP8 materialize_bundle must be zero-copy");
				CHECK(wb.planes[0].data == tv->bundle.planes[0].data &&
				      wb.planes[1].data == tv->bundle.planes[1].data,
				      "zero-copy pointers must match mmap view");

				/* Exact dequant parity against ref_ts[i] */
				std::vector<float> got_f32;
				CHECK(load_weight_f32(tv, got_f32) == 0, "load_weight_f32 on store tensor");
				std::vector<float> exp_f32(ref_ts[static_cast<size_t>(i)].bytes.size() / 4u);
				std::memcpy(exp_f32.data(), ref_ts[static_cast<size_t>(i)].bytes.data(),
					    ref_ts[static_cast<size_t>(i)].bytes.size());
				CHECK(got_f32 == exp_f32, "store dequantized FP8 tensor must match reference bit-for-bit");

				/* materialize_tensor() must fail fast with -ENOTSUP before touching scratch */
				std::vector<uint8_t> scratch;
				const uint8_t *ptr = nullptr;
				size_t nb = 0u;
				int rc = store->materialize_tensor(*tv, scratch, &ptr, &nb, &err);
				CHECK(rc == -ENOTSUP && scratch.empty() && scratch.capacity() == 0u,
				      "materialize_tensor on Fp8Block2D must return -ENOTSUP without touching scratch");
			}
		}
	}

	/* 2. Per-channel weight_scale ([R], [R,1]), per-tensor weight_scale ([], [1], [1,1]),
	 *    inferred Tiled2D without weight_block_size, and nested text_config quantization_config. */
	{
		TempDir td("store_2d_variants");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","text_config":{"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"quantization_config":{"quant_method":"fp8","activation_scheme":"dynamic"}}})");

		std::vector<SfTensor> fp8_ts, ref_ts;
		/* [R] -> OutputVec */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.self_attn.q_proj", 64u, 64u,
				PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {64u}, rng);
		/* [R, 1] -> OutputVec */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.self_attn.k_proj", 32u, 64u,
				PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, ".weight_scale", {32u, 1u}, rng);
		/* [] -> InputVec */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.self_attn.v_proj", 32u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {}, rng);
		/* [1] -> InputVec */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.self_attn.o_proj", 64u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, ".weight_scale", {1u}, rng);
		/* [1, 1] -> InputVec */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.mlp.gate_proj", 64u, 64u,
				PlaneLayout::InputVec, PlaneDtype::BF16, 1u, 1u, ".weight_scale", {1u, 1u}, rng);
		/* Inferred Tiled2D [2, 4] on [64, 64] -> tile_r=32, tile_k=16 */
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.mlp.up_proj", 64u, 64u,
				PlaneLayout::Tiled2D, PlaneDtype::F32, 32u, 16u, ".weight_scale_inv", {2u, 4u}, rng);

		write_safetensors_file(td.path / "model.safetensors", fp8_ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		const char *names[6] = {
			"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
			"blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"
		};
		const PlaneLayout exp_lay[6] = {
			PlaneLayout::OutputVec, PlaneLayout::OutputVec, PlaneLayout::InputVec,
			PlaneLayout::InputVec, PlaneLayout::InputVec, PlaneLayout::Tiled2D
		};
		const uint64_t exp_r[6] = {64u, 32u, 32u, 64u, 64u, 64u};

		for (int i = 0; i < 6; i++) {
			const TensorView *tv = store->find_tensor(names[i]);
			CHECK(tv && validate_weight_matrix(tv, 64u, exp_r[i]) == 0, "variant tensor valid");
			CHECK(tv->bundle.planes[1].layout == exp_lay[i], "variant scale layout matches");
			if (i == 5) {
				CHECK(tv->bundle.planes[1].tile_r == 32u &&
				      tv->bundle.planes[1].tile_k == 16u &&
				      tv->bundle.group_size == 16u,
				      "inferred Tiled2D tile_r/tile_k/group_size");
			} else {
				CHECK(tv->bundle.group_size == 0u, "non-Tiled2D group_size == 0");
			}
			std::vector<float> got_f32;
			CHECK(load_weight_f32(tv, got_f32) == 0, "load_weight_f32 variant");
			std::vector<float> exp_f32(ref_ts[static_cast<size_t>(i)].bytes.size() / 4u);
			std::memcpy(exp_f32.data(), ref_ts[static_cast<size_t>(i)].bytes.data(),
				    ref_ts[static_cast<size_t>(i)].bytes.size());
			CHECK(got_f32 == exp_f32, "variant dequant matches ref bit-for-bit");
		}
	}

	/* 2b. Root quantization_config without quant_method must fall through to
	 *     text_config.quantization_config carrying quant_method="fp8" + weight_block_size=[64,64]. */
	{
		TempDir td("store_qcfg_precedence_pos");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3","quantization_config":{"modules_to_not_convert":["visual"]},"text_config":{"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":192,"intermediate_size":130,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"quantization_config":{"quant_method":"fp8","weight_block_size":[64,64]}}})");

		std::vector<SfTensor> fp8_ts, ref_ts;
		add_fp8_pair_2d(fp8_ts, &ref_ts, "model.layers.0.mlp.gate_proj", 130u, 192u,
				PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, ".weight_scale_inv", {}, rng);
		write_safetensors_file(td.path / "model.safetensors", fp8_ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *tv = store->find_tensor("blk.0.ffn_gate.weight");
		CHECK(tv != nullptr && validate_weight_matrix(tv, 192u, 130u) == 0,
		      "text_config quantization_config tensor must validate");
		CHECK(tv->bundle.planes[1].layout == PlaneLayout::Tiled2D &&
		      tv->bundle.planes[1].tile_r == 64u &&
		      tv->bundle.planes[1].tile_k == 64u &&
		      tv->bundle.group_size == 64u,
		      "text_config weight_block_size=[64,64] must be parsed despite root quantization_config without quant_method");
	}

	/* 3. Qwen3.5 transforms: NormAddOneF32, NegExpF32, CastF32 on conv1d/dt_bias/ssm_norm */
	{
		TempDir td("store_q35_transforms");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3_5","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"full_attention_interval":4,"linear_conv_kernel_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":16,"linear_value_head_dim":16,"quantization_config":{"quant_method":"fp8"}})");
		std::vector<SfTensor> ts;
		add_float_sf_tensor(ts, "model.norm.weight", {32u}, std::vector<float>(32u, 0.25f), "BF16");
		add_float_sf_tensor(ts, "model.layers.0.input_layernorm.weight", {32u}, std::vector<float>(32u, -0.5f), "BF16");
		add_float_sf_tensor(ts, "model.layers.0.linear_attn.A_log", {2u}, {-1.0f, 0.0f}, "F32");
		add_float_sf_tensor(ts, "model.layers.0.linear_attn.conv1d.weight", {64u, 1u, 4u},
				    std::vector<float>(64u * 4u, 0.5f), "BF16");
		add_float_sf_tensor(ts, "model.layers.0.linear_attn.dt_bias", {2u}, {0.25f, -0.25f}, "BF16");
		add_float_sf_tensor(ts, "model.layers.0.linear_attn.norm.weight", {16u},
				    std::vector<float>(16u, 1.5f), "BF16");
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		std::vector<uint8_t> sc;
		const uint8_t *p = nullptr;
		size_t nb = 0u;
		const TensorView *onorm = store->find_tensor("output_norm.weight");
		CHECK(onorm && store->materialize_tensor(*onorm, sc, &p, &nb) == 0 && nb == 32u * 4u,
		      "NormAddOneF32 output_norm");
		float v = 0.0f;
		std::memcpy(&v, p, 4u);
		CHECK(std::fabs(v - 1.25f) < 1e-5f, "output_norm must add +1.0f");

		const TensorView *inorm = store->find_tensor("blk.0.attn_norm.weight");
		CHECK(inorm && store->materialize_tensor(*inorm, sc, &p, &nb) == 0, "NormAddOneF32 attn_norm");
		std::memcpy(&v, p, 4u);
		CHECK(std::fabs(v - 0.5f) < 1e-5f, "attn_norm must add +1.0f");

		const TensorView *ssma = store->find_tensor("blk.0.ssm_a");
		CHECK(ssma && store->materialize_tensor(*ssma, sc, &p, &nb) == 0, "NegExpF32 ssm_a");
		float a[2] = {};
		std::memcpy(a, p, 8u);
		CHECK(std::fabs(a[0] - (-std::exp(-1.0f))) < 1e-5f && std::fabs(a[1] - (-1.0f)) < 1e-5f,
		      "ssm_a must materialize as -exp(A_log)");

		const TensorView *conv = store->find_tensor("blk.0.ssm_conv1d.weight");
		CHECK(conv && conv->ndims == 2u && conv->dims[0] == 4u && conv->dims[1] == 64u &&
		      store->materialize_tensor(*conv, sc, &p, &nb) == 0 && nb == 64u * 4u * 4u,
		      "CastF32 ssm_conv1d.weight");

		/* 1-plane materialize_bundle delegates to ModelStore::materialize_bundle */
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(*onorm, psc, wb) == 0 && wb.n_planes == 1u &&
		      wb.planes[0].nbytes == 32u * 4u && psc.size() == 1u,
		      "1-plane transformed tensor materialize_bundle");
	}

	/* 4. Native 3D MoE experts (Tiled2D, OutputVec, per-expert InputVec, shared InputVec)
	 *    + Stacked per-expert 2D experts.{e}.* (Tiled2D, OutputVec, per-expert InputVec). */
	{
		TempDir td("store_moe_3d_and_stacked");
		write_text(td.path / "config.json",
			R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":2,"hidden_size":64,"intermediate_size":64,"moe_intermediate_size":48,"shared_expert_intermediate_size":32,"num_experts":3,"num_experts_per_tok":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"fp8","fmt":"e4m3"}})");

		std::vector<SfTensor> fp8_ts, ref_ts;
		/* Layer 0: native 3D switch_mlp exercising Tiled2D [E,Sr,Sk], OutputVec [E,R,1], and shared InputVec [1] */
		add_fp8_pair_3d(fp8_ts, &ref_ts, "model.layers.0.mlp.switch_mlp.gate_proj", 3u, 48u, 64u,
				PlaneLayout::Tiled2D, PlaneDtype::F32, 16u, 32u, false, ".weight_scale_inv", {3u, 3u, 2u}, rng);
		add_fp8_pair_3d(fp8_ts, &ref_ts, "model.layers.0.mlp.switch_mlp.up_proj", 3u, 48u, 64u,
				PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, false, ".weight_scale", {3u, 48u, 1u}, rng);
		add_fp8_pair_3d(fp8_ts, &ref_ts, "model.layers.0.mlp.switch_mlp.down_proj", 3u, 64u, 48u,
				PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, true, ".weight_scale", {1u}, rng);

		/* Layer 1: stacked per-expert 2D experts.{e}.* exercising Tiled2D, OutputVec, and per-expert InputVec */
		std::vector<std::vector<float>> exp_gate_ref(3u), exp_up_ref(3u), exp_down_ref(3u);
		for (uint32_t e = 0u; e < 3u; e++) {
			std::string ep = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
			std::vector<SfTensor> tmp_ref;
			add_fp8_pair_2d(fp8_ts, &tmp_ref, ep + "gate_proj", 48u, 64u,
					PlaneLayout::Tiled2D, PlaneDtype::BF16, 16u, 32u, ".weight_scale_inv", {3u, 2u}, rng);
			add_fp8_pair_2d(fp8_ts, &tmp_ref, ep + "up_proj", 48u, 64u,
					PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {48u}, rng);
			add_fp8_pair_2d(fp8_ts, &tmp_ref, ep + "down_proj", 64u, 48u,
					PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, ".weight_scale", {1u}, rng);
			exp_gate_ref[e].resize(48u * 64u);
			std::memcpy(exp_gate_ref[e].data(), tmp_ref[0].bytes.data(), tmp_ref[0].bytes.size());
			exp_up_ref[e].resize(48u * 64u);
			std::memcpy(exp_up_ref[e].data(), tmp_ref[1].bytes.data(), tmp_ref[1].bytes.size());
			exp_down_ref[e].resize(64u * 48u);
			std::memcpy(exp_down_ref[e].data(), tmp_ref[2].bytes.data(), tmp_ref[2].bytes.size());
		}

		write_safetensors_file(td.path / "model.safetensors", fp8_ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		/* Verify Layer 0 native 3D zero-copy bundles */
		const TensorView *g0 = store->find_tensor("blk.0.ffn_gate_exps.weight");
		const TensorView *u0 = store->find_tensor("blk.0.ffn_up_exps.weight");
		const TensorView *d0 = store->find_tensor("blk.0.ffn_down_exps.weight");
		CHECK(g0 && validate_weight_expert(g0, 64u, 48u, 3u) == 0 &&
		      g0->bundle.planes[1].layout == PlaneLayout::Tiled2D &&
		      g0->bundle.planes[1].expert_stride == 3u * 2u * 4u,
		      "native 3D Tiled2D expert bundle");
		CHECK(u0 && validate_weight_expert(u0, 64u, 48u, 3u) == 0 &&
		      u0->bundle.planes[1].layout == PlaneLayout::OutputVec &&
		      u0->bundle.planes[1].expert_stride == 48u * 2u,
		      "native 3D OutputVec expert bundle");
		CHECK(d0 && validate_weight_expert(d0, 48u, 64u, 3u) == 0 &&
		      d0->bundle.planes[1].layout == PlaneLayout::InputVec &&
		      d0->bundle.planes[1].expert_stride == 0u,
		      "native 3D shared InputVec expert bundle");

		const TensorView *l0_tvs[3] = {g0, u0, d0};
		for (int i = 0; i < 3; i++) {
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(store->materialize_bundle(*l0_tvs[i], psc, wb, &err) == 0 && psc.empty(),
			      "native 3D materialize_bundle is zero-copy");
			std::vector<float> got_f32;
			CHECK(load_weight_f32(l0_tvs[i], got_f32) == 0, "native 3D load_weight_f32");
			std::vector<float> exp_f32(ref_ts[static_cast<size_t>(i)].bytes.size() / 4u);
			std::memcpy(exp_f32.data(), ref_ts[static_cast<size_t>(i)].bytes.data(),
				    ref_ts[static_cast<size_t>(i)].bytes.size());
			CHECK(got_f32 == exp_f32, "native 3D dequant matches reference bit-for-bit");
		}

		/* Also verify native 3D per-expert InputVec ([E] and [E,1,1]) */
		{
			TempDir td_pe("store_3d_per_exp_iv");
			write_text(td_pe.path / "config.json",
				R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"moe_intermediate_size":16,"num_experts":3,"num_experts_per_tok":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"full_attention_interval":1,"quantization_config":{"quant_method":"fp8"}})");
			std::vector<SfTensor> pe_ts, pe_ref;
			add_fp8_pair_3d(pe_ts, &pe_ref, "model.layers.0.mlp.switch_mlp.gate_proj", 3u, 16u, 32u,
					PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, false, ".weight_scale", {3u}, rng);
			add_fp8_pair_3d(pe_ts, &pe_ref, "model.layers.0.mlp.switch_mlp.up_proj", 3u, 16u, 32u,
					PlaneLayout::InputVec, PlaneDtype::BF16, 1u, 1u, false, ".weight_scale", {3u, 1u, 1u}, rng);
			write_safetensors_file(td_pe.path / "model.safetensors", pe_ts);

			std::unique_ptr<ModelStore> s_pe;
			CHECK(open_model_store(td_pe.path.string(), s_pe, &err) == 0, err.c_str());
			const TensorView *pg = s_pe->find_tensor("blk.0.ffn_gate_exps.weight");
			const TensorView *pu = s_pe->find_tensor("blk.0.ffn_up_exps.weight");
			CHECK(pg && validate_weight_expert(pg, 32u, 16u, 3u) == 0 &&
			      pg->bundle.planes[1].layout == PlaneLayout::InputVec &&
			      pg->bundle.planes[1].expert_stride == 4u,
			      "native 3D [E] per-expert InputVec stride == 4");
			CHECK(pu && validate_weight_expert(pu, 32u, 16u, 3u) == 0 &&
			      pu->bundle.planes[1].layout == PlaneLayout::InputVec &&
			      pu->bundle.planes[1].expert_stride == 2u,
			      "native 3D [E,1,1] per-expert InputVec stride == 2");
			std::vector<float> got_pg, got_pu;
			CHECK(load_weight_f32(pg, got_pg) == 0 && load_weight_f32(pu, got_pu) == 0,
			      "load_weight_f32 per-expert InputVec");
			std::vector<float> exp_pg(pe_ref[0].bytes.size() / 4u), exp_pu(pe_ref[1].bytes.size() / 4u);
			std::memcpy(exp_pg.data(), pe_ref[0].bytes.data(), pe_ref[0].bytes.size());
			std::memcpy(exp_pu.data(), pe_ref[1].bytes.data(), pe_ref[1].bytes.size());
			CHECK(got_pg == exp_pg && got_pu == exp_pu, "per-expert InputVec dequant matches ref");
		}

		/* Verify Layer 1 stacked per-expert 2D assembly + materialize_bundle() */
		const TensorView *l1_tvs[3] = {
			store->find_tensor("blk.1.ffn_gate_exps.weight"),
			store->find_tensor("blk.1.ffn_up_exps.weight"),
			store->find_tensor("blk.1.ffn_down_exps.weight")
		};
		const uint64_t l1_k[3] = {64u, 64u, 48u};
		const uint64_t l1_r[3] = {48u, 48u, 64u};
		const std::vector<std::vector<float>> *l1_refs[3] = {&exp_gate_ref, &exp_up_ref, &exp_down_ref};
		for (int i = 0; i < 3; i++) {
			const TensorView *tv = l1_tvs[i];
			CHECK(tv != nullptr && !tv->bundle.materialized && tv->data == nullptr,
			      "stacked expert view is unmaterialized descriptor");
			CHECK(validate_weight_expert(tv, l1_k[i], l1_r[i], 3u) == 0,
			      "unmaterialized stacked expert descriptor passes validation");

			/* materialize_tensor must fail fast with -ENOTSUP before touching scratch */
			std::vector<uint8_t> sc;
			const uint8_t *ptr = nullptr;
			size_t nb = 0u;
			CHECK(store->materialize_tensor(*tv, sc, &ptr, &nb) == -ENOTSUP &&
			      sc.empty() && sc.capacity() == 0u,
			      "materialize_tensor on stacked FP8 experts returns -ENOTSUP without touching scratch");

			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			CHECK(store->materialize_bundle(*tv, psc, wb, &err) == 0, err.c_str());
			CHECK(psc.size() == 2u && wb.materialized && wb.n_planes == 2u,
			      "stacked FP8 materialize_bundle produces 2 contiguous planes");

			TensorView mat_tv = *tv;
			mat_tv.bundle = wb;
			mat_tv.data   = wb.planes[0].data;
			mat_tv.nbytes = wb.planes[0].nbytes;
			CHECK(validate_weight_expert(&mat_tv, l1_k[i], l1_r[i], 3u) == 0,
			      "materialized stacked expert passes validation");

			std::vector<float> got_all;
			CHECK(load_weight_f32(&mat_tv, got_all) == 0, "load_weight_f32 stacked experts");
			const size_t per_e = static_cast<size_t>(l1_r[i] * l1_k[i]);
			for (uint32_t e = 0u; e < 3u; e++) {
				for (size_t j = 0u; j < per_e; j++) {
					CHECK(got_all[e * per_e + j] == (*l1_refs[i])[e][j],
					      "stacked expert dequant must match per-expert ref bit-for-bit");
				}
			}
		}
	}

	std::printf("[PASS] fp8_store_2d_layouts_and_routing\n");
}

void test_fp8_store_negative_cases()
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

	/* 1. Unsupported quant_method: compressed-tensors (without config_groups), exl2 -> -ENOTSUP */
	check_open_rc("qmethod_compressed_tensors",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"compressed-tensors"}})",
		minimal_bf16, -ENOTSUP);
	check_open_rc(
		"qmethod_exl2",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"exl2"}})",
		minimal_bf16, -ENOTSUP);

	/* 2. fmt != "e4m3" -> -ENOTSUP */
	check_open_rc("fmt_e5m2",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","fmt":"e5m2"}})",
		minimal_bf16, -ENOTSUP);

	/* 3. unknown activation_scheme -> -ENOTSUP */
	check_open_rc("act_scheme_unknown",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","activation_scheme":"foo"}})",
		minimal_bf16, -ENOTSUP);

	/* 4. invalid weight_block_size -> -EINVAL */
	check_open_rc("wbs_zero",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","weight_block_size":[0,64]}})",
		minimal_bf16, -EINVAL);
	check_open_rc("wbs_len1",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","weight_block_size":[64]}})",
		minimal_bf16, -EINVAL);
	check_open_rc("wbs_too_large",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","weight_block_size":[65536,64]}})",
		minimal_bf16, -EINVAL);
	check_open_rc("wbs_non_int",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","weight_block_size":["64",64]}})",
		minimal_bf16, -EINVAL);
	check_open_rc("wbs_float",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","weight_block_size":[64.5,64]}})",
		minimal_bf16, -EINVAL);
	check_open_rc("wbs_negative",
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","weight_block_size":[-1,64]}})",
		minimal_bf16, -EINVAL);

	/* 4b. Root quantization_config without quant_method must not mask text_config fmt="e5m2" -> -ENOTSUP */
	check_open_rc("qcfg_precedence_root_no_method_text_e5m2",
		R"({"model_type":"qwen3","quantization_config":{"modules_to_not_convert":["visual"]},"text_config":{"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":32,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"quantization_config":{"quant_method":"fp8","fmt":"e5m2"}}})",
		minimal_bf16, -ENOTSUP);

	const std::string fp8_cfg =
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"quantization_config":{"quant_method":"fp8"}})";
	const std::string fp8_cfg_64 =
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"quantization_config":{"quant_method":"fp8","weight_block_size":[64,64]}})";

	/* 5. Missing scale tensor -> -EINVAL */
	{
		SfTensor wt{"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {64u, 64u}, std::vector<uint8_t>(64u * 64u, 0x38u)};
		check_open_rc("missing_scale", fp8_cfg, {wt}, -EINVAL);
	}

	/* 6. Dual weight_scale_inv + weight_scale -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		add_fp8_pair_2d(ts, nullptr, "model.layers.0.self_attn.q_proj", 64u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale_inv", {1u}, rng);
		add_float_sf_tensor(ts, "model.layers.0.self_attn.q_proj.weight_scale", {1u}, {1.0f}, "F32");
		check_open_rc("dual_scale", fp8_cfg, ts, -EINVAL);
	}

	/* 7. Non-float scale dtype -> -EINVAL */
	{
		SfTensor wt{"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {64u, 64u}, std::vector<uint8_t>(64u * 64u, 0x38u)};
		SfTensor st{"model.layers.0.self_attn.q_proj.weight_scale", "U8", {1u}, {1u}};
		check_open_rc("non_float_scale", fp8_cfg, {wt, st}, -EINVAL);
	}

	/* 8. Mismatched scale shape (configured [64,64] vs [3,2], and [R,1] when bk < K) -> -EINVAL */
	{
		SfTensor wt{"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {128u, 128u}, std::vector<uint8_t>(128u * 128u, 0x38u)};
		std::vector<SfTensor> ts1 = {wt};
		add_float_sf_tensor(ts1, "model.layers.0.self_attn.q_proj.weight_scale_inv", {3u, 2u}, std::vector<float>(6u, 1.0f), "F32");
		check_open_rc("mismatch_tiled_shape", fp8_cfg_64, ts1, -EINVAL);

		std::vector<SfTensor> ts2 = {wt};
		add_float_sf_tensor(ts2, "model.layers.0.self_attn.q_proj.weight_scale", {128u, 1u}, std::vector<float>(128u, 1.0f), "F32");
		check_open_rc("mismatch_outputvec_with_wbs", fp8_cfg_64, ts2, -EINVAL);

		/* weight_block_size=[1, 64] with R=64, K=128 and scale [64, 1] -> -EINVAL (bk < K) */
		const std::string fp8_cfg_1_64 =
			R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"quantization_config":{"quant_method":"fp8","weight_block_size":[1,64]}})";
		SfTensor wt_1_64{"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {64u, 128u}, std::vector<uint8_t>(64u * 128u, 0x38u)};
		std::vector<SfTensor> ts_1_64 = {wt_1_64};
		add_float_sf_tensor(ts_1_64, "model.layers.0.self_attn.q_proj.weight_scale", {64u, 1u}, std::vector<float>(64u, 1.0f), "F32");
		check_open_rc("mismatch_outputvec_wbs_1_64_k128", fp8_cfg_1_64, ts_1_64, -EINVAL);

		/* weight_block_size=[64, 64] with R=128, K=64 and scale [128, 1] -> -EINVAL (br != 1) */
		SfTensor wt_64_64{"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {128u, 64u}, std::vector<uint8_t>(128u * 64u, 0x38u)};
		std::vector<SfTensor> ts_64_64 = {wt_64_64};
		add_float_sf_tensor(ts_64_64, "model.layers.0.self_attn.q_proj.weight_scale", {128u, 1u}, std::vector<float>(128u, 1.0f), "F32");
		check_open_rc("mismatch_outputvec_wbs_64_64_r128_k64", fp8_cfg_64, ts_64_64, -EINVAL);

		/* Without weight_block_size, non-divisible [3, 2] on [64, 64] must fail */
		SfTensor wt3{"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {64u, 64u}, std::vector<uint8_t>(64u * 64u, 0x38u)};
		std::vector<SfTensor> ts3 = {wt3};
		add_float_sf_tensor(ts3, "model.layers.0.self_attn.q_proj.weight_scale_inv", {3u, 2u}, std::vector<float>(6u, 1.0f), "F32");
		check_open_rc("non_divisible_inferred_tiled", fp8_cfg, ts3, -EINVAL);
	}

	/* 9. Heterogeneous stacked per-expert scale dtypes -> -EINVAL */
	const std::string moe_cfg =
		R"({"model_type":"qwen3_5_moe","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"moe_intermediate_size":32,"num_experts":2,"num_experts_per_tok":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"full_attention_interval":1,"quantization_config":{"quant_method":"fp8"}})";
	{
		std::vector<SfTensor> ts;
		add_fp8_pair_2d(ts, nullptr, "model.layers.0.mlp.experts.0.gate_proj", 32u, 64u,
				PlaneLayout::Tiled2D, PlaneDtype::F32, 16u, 32u, ".weight_scale_inv", {2u, 2u}, rng);
		add_fp8_pair_2d(ts, nullptr, "model.layers.0.mlp.experts.1.gate_proj", 32u, 64u,
				PlaneLayout::Tiled2D, PlaneDtype::BF16, 16u, 32u, ".weight_scale_inv", {2u, 2u}, rng);
		check_open_rc("hetero_stacked_experts", moe_cfg, ts, -EINVAL);
	}

	/* 10. Duplicate canonical key (regular tensor) -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		add_fp8_pair_2d(ts, nullptr, "model.layers.0.self_attn.q_proj", 64u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		add_fp8_pair_2d(ts, nullptr, "language_model.model.layers.0.self_attn.q_proj", 64u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		check_open_rc("dup_canonical_key", fp8_cfg, ts, -EINVAL);
	}

	/* 11. Duplicate per-expert index & conflicting native 3D + per-expert 2D experts -> -EINVAL */
	{
		std::vector<SfTensor> ts_dup_exp;
		add_fp8_pair_2d(ts_dup_exp, nullptr, "model.layers.0.mlp.experts.0.gate_proj", 32u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		add_fp8_pair_2d(ts_dup_exp, nullptr, "language_model.model.layers.0.mlp.experts.0.gate_proj", 32u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		check_open_rc("dup_expert_idx", moe_cfg, ts_dup_exp, -EINVAL);

		std::vector<SfTensor> ts_conflict;
		add_fp8_pair_3d(ts_conflict, nullptr, "model.layers.0.mlp.switch_mlp.gate_proj", 2u, 32u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, true, ".weight_scale", {1u}, rng);
		add_fp8_pair_2d(ts_conflict, nullptr, "model.layers.0.mlp.experts.0.gate_proj", 32u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		check_open_rc("conflict_3d_and_2d_experts", moe_cfg, ts_conflict, -EINVAL);
	}

	/* 12. Non-.weight F8_E4M3 tensor (.bias) -> -EINVAL */
	{
		SfTensor bt{"model.layers.0.self_attn.q_proj.bias", "F8_E4M3", {64u}, std::vector<uint8_t>(64u, 0x38u)};
		check_open_rc("fp8_non_weight_bias", fp8_cfg, {bt}, -EINVAL);
	}

	/* 13. Non-contiguous StackedExperts indices (missing expert 1) -> -EINVAL */
	{
		std::vector<SfTensor> ts;
		add_fp8_pair_2d(ts, nullptr, "model.layers.0.mlp.experts.0.gate_proj", 32u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		add_fp8_pair_2d(ts, nullptr, "model.layers.0.mlp.experts.2.gate_proj", 32u, 64u,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		check_open_rc("non_contiguous_experts", moe_cfg, ts, -EINVAL);
	}

	/* 14. Mismatched 3D FP8 scale shape -> -EINVAL */
	{
		SfTensor wt{"model.layers.0.mlp.switch_mlp.gate_proj.weight", "F8_E4M3", {2u, 32u, 64u},
			    std::vector<uint8_t>(2u * 32u * 64u, 0x38u)};
		std::vector<SfTensor> ts_bad_tile = {wt};
		add_float_sf_tensor(ts_bad_tile, "model.layers.0.mlp.switch_mlp.gate_proj.weight_scale_inv",
				    {2u, 3u, 2u}, std::vector<float>(12u, 1.0f), "F32");
		check_open_rc("mismatch_3d_scale_tile", moe_cfg, ts_bad_tile, -EINVAL);

		std::vector<SfTensor> ts_bad_e = {wt};
		add_float_sf_tensor(ts_bad_e, "model.layers.0.mlp.switch_mlp.gate_proj.weight_scale_inv",
				    {3u, 2u, 2u}, std::vector<float>(12u, 1.0f), "F32");
		check_open_rc("mismatch_3d_scale_e", moe_cfg, ts_bad_e, -EINVAL);
	}

	/* 15. materialize_bundle() and materialize_tensor() on unknown tensor name -> -ENOENT */
	{
		TempDir td("neg_enoent");
		write_text(td.path / "config.json", fp8_cfg);
		write_safetensors_file(td.path / "model.safetensors", minimal_bf16);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

		TensorView missing{};
		missing.name   = "blk.99.does_not_exist.weight";
		missing.format = WeightFormat::GgmlBlock;
		missing.type   = GgmlType::BF16;

		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(missing, psc, wb, &err) == -ENOENT,
		      "materialize_bundle on unknown tensor must return -ENOENT");

		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		CHECK(store->materialize_tensor(missing, sc, &ptr, &nb, &err) == -ENOENT,
		      "materialize_tensor on unknown tensor must return -ENOENT");
	}

	std::printf("[PASS] fp8_store_negative_cases\n");
}

void test_fp8_cpu_e2e_dense_parity()
{
	/* Synthetic 2-layer dense Qwen3 FP8 checkpoint vs exact dequantized F32 reference.
	 * Uses FF=96 with weight_block_size=[64, 64] to exercise tail-padded 2D tiles end-to-end. */
	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	TempDir td_fp8("e2e_dense_fp8");
	TempDir td_ref("e2e_dense_ref");
	std::mt19937 rng(202601u);

	auto make_cfg = [&](bool with_fp8) {
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"]          = "qwen3";
		cfg["vocab_size"]          = static_cast<int64_t>(V);
		cfg["num_hidden_layers"]   = static_cast<int64_t>(L);
		cfg["hidden_size"]         = static_cast<int64_t>(D);
		cfg["intermediate_size"]   = static_cast<int64_t>(FF);
		cfg["num_attention_heads"] = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
		cfg["head_dim"]            = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"]        = 1e-6;
		cfg["rope_theta"]          = 10000.0;
		cfg["tie_word_embeddings"] = false;
		if (with_fp8) {
			JsonValue wbs = JsonValue::make_array();
			wbs.push_back(64);
			wbs.push_back(64);
			JsonValue qcfg = JsonValue::make_object();
			qcfg["quant_method"]      = "fp8";
			qcfg["fmt"]               = "e4m3";
			qcfg["activation_scheme"] = "dynamic";
			qcfg["weight_block_size"] = std::move(wbs);
			cfg["quantization_config"] = std::move(qcfg);
		}
		return json_stringify(cfg);
	};

	write_text(td_fp8.path / "config.json", make_cfg(true));
	write_text(td_ref.path / "config.json", make_cfg(false));

	std::vector<SfTensor> fp8_ts, ref_ts;
	auto add_shared_bf16 = [&](const std::string &name,
				   const std::vector<uint64_t> &shape,
				   const std::vector<float> &vals) {
		add_float_sf_tensor(fp8_ts, name, shape, vals, "BF16");
		add_float_sf_tensor(ref_ts, name, shape, vals, "BF16");
	};

	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb_vals(V * D), head_vals(V * D);
	for (float &v : emb_vals) v = edist(rng);
	for (float &v : head_vals) v = edist(rng);
	add_shared_bf16("model.embed_tokens.weight", {V, D}, emb_vals);
	add_shared_bf16("model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared_bf16("lm_head.weight", {V, D}, head_vals);

	for (uint32_t l = 0u; l < L; l++) {
		std::string p = "model.layers." + std::to_string(l) + ".";
		add_shared_bf16(p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_shared_bf16(p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_shared_bf16(p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_shared_bf16(p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));

		PlaneDtype sdt = (l == 0u) ? PlaneDtype::F32 : PlaneDtype::BF16;
		add_fp8_pair_2d(fp8_ts, &ref_ts, p + "self_attn.q_proj", NH * HD, D,
				PlaneLayout::Tiled2D, sdt, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, p + "self_attn.k_proj", NKV * HD, D,
				PlaneLayout::Tiled2D, sdt, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, p + "self_attn.v_proj", NKV * HD, D,
				PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, p + "self_attn.o_proj", D, NH * HD,
				PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, p + "mlp.gate_proj", FF, D,
				PlaneLayout::Tiled2D, sdt, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, p + "mlp.up_proj", FF, D,
				PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 64u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, p + "mlp.down_proj", D, FF,
				PlaneLayout::Tiled2D, sdt, 64u, 64u, ".weight_scale_inv", {}, rng);
	}

	write_safetensors_file(td_fp8.path / "model.safetensors", fp8_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_fp8, s_ref;
	std::string err;
	CHECK(open_model_store(td_fp8.path.string(), s_fp8, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	ModelConfig cfg_fp8, cfg_ref;
	CHECK(s_fp8->parse_model_config(cfg_fp8, &err) == 0, err.c_str());
	CHECK(s_ref->parse_model_config(cfg_ref, &err) == 0, err.c_str());

	auto cpu_fp8 = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fp8->load_model(*s_fp8, cfg_fp8, 0u, L, true, true) == 0, "cpu_fp8 load dense");
	CHECK(cpu_ref->load_model(*s_ref, cfg_ref, 0u, L, true, true) == 0, "cpu_ref load dense");
	CHECK(cpu_fp8->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state dense");

	/* Prefill n_tokens = 4 */
	const int32_t prefill_toks[4] = {1, 7, 13, 29};
	std::vector<float> logits_fp8(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_fp8->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_fp8->run_layer_range(0u, L, 0u, 4u) == 0 &&
	      cpu_fp8->final_norm_and_lm_head(4u, true, logits_fp8.data()) == 0,
	      "cpu_fp8 dense prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, L, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, logits_ref.data()) == 0,
	      "cpu_ref dense prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp8[i]) && std::isfinite(logits_ref[i]),
		      "dense FP8 prefill logits must be finite");
		max_prefill_diff = std::max(max_prefill_diff, std::fabs(logits_fp8[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-4f, "dense FP8 prefill logit diff must be < 1e-4");

	/* Decode n_tokens = 1 at pos = 4 */
	const int32_t dec_tok = 5;
	CHECK(cpu_fp8->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_fp8->run_layer_range(0u, L, 4u, 1u) == 0 &&
	      cpu_fp8->final_norm_and_lm_head(1u, true, logits_fp8.data()) == 0,
	      "cpu_fp8 dense decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, L, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref dense decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp8[i]) && std::isfinite(logits_ref[i]),
		      "dense FP8 decode logits must be finite");
		max_decode_diff = std::max(max_decode_diff, std::fabs(logits_fp8[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-4f, "dense FP8 decode logit diff must be < 1e-4");

	std::printf("[PASS] fp8_cpu_e2e_dense_parity (prefill=%.3e, decode=%.3e)\n",
		    max_prefill_diff, max_decode_diff);
}

void test_fp8_cpu_e2e_qwen35_moe_parity()
{
	/* Synthetic 1-layer Qwen3.5 MoE FP8 checkpoint (LinearAttention + routed FP8 experts +
	 * shared FP8 expert + zero-centered NormAddOneF32 norms) vs dequantized F32 equivalent. */
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */
	const uint32_t NE = 4u, NK = 2u, DFF_E = 48u, DFF_S = 48u;

	TempDir td_fp8("e2e_q35moe_fp8");
	TempDir td_ref("e2e_q35moe_ref");
	std::mt19937 rng(202602u);

	auto make_cfg = [&](bool with_fp8) {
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
		if (with_fp8) {
			JsonValue wbs = JsonValue::make_array();
			wbs.push_back(32);
			wbs.push_back(32);
			JsonValue qcfg = JsonValue::make_object();
			qcfg["quant_method"]      = "fp8";
			qcfg["fmt"]               = "e4m3";
			qcfg["activation_scheme"] = "dynamic";
			qcfg["weight_block_size"] = std::move(wbs);
			root["quantization_config"] = std::move(qcfg);
		}
		return json_stringify(root);
	};

	write_text(td_fp8.path / "config.json", make_cfg(true));
	write_text(td_ref.path / "config.json", make_cfg(false));

	std::vector<SfTensor> fp8_ts, ref_ts;
	auto add_shared_float = [&](const std::string &name,
				    const std::vector<uint64_t> &shape,
				    const std::vector<float> &vals,
				    const std::string &dt = "BF16") {
		add_float_sf_tensor(fp8_ts, name, shape, vals, dt);
		add_float_sf_tensor(ref_ts, name, shape, vals, dt);
	};

	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb_vals(V * D);
	for (float &v : emb_vals) v = edist(rng);
	add_shared_float("language_model.model.embed_tokens.weight", {V, D}, emb_vals, "BF16");
	/* Zero-centered HF Qwen3.5 norms: raw 0.1 -> NormAddOneF32 -> 1.1 */
	add_shared_float("language_model.model.norm.weight", {D}, std::vector<float>(D, 0.1f), "BF16");

	const std::string p0 = "language_model.model.layers.0.";
	add_shared_float(p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f), "BF16");
	add_shared_float(p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.05f), "BF16");

	/* LinearAttention FP8 projections + float SSM parameters */
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "linear_attn.in_proj_qkv", SQKV, D,
			PlaneLayout::Tiled2D, PlaneDtype::F32, 32u, 32u, ".weight_scale_inv", {}, rng);
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "linear_attn.in_proj_z", SINN, D,
			PlaneLayout::Tiled2D, PlaneDtype::BF16, 32u, 32u, ".weight_scale_inv", {}, rng);
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "linear_attn.in_proj_a", SVH, D,
			PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "linear_attn.in_proj_b", SVH, D,
			PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale", {1u}, rng);
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "linear_attn.out_proj", D, SINN,
			PlaneLayout::Tiled2D, PlaneDtype::F16, 32u, 32u, ".weight_scale_inv", {}, rng);
	add_shared_float(p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
			 std::vector<float>(SQKV * 4u, 0.1f), "BF16");
	add_shared_float(p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
	add_shared_float(p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
	add_shared_float(p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f), "BF16");

	/* Router gate (unquantized BF16) + stacked per-expert FP8 routed experts */
	std::vector<float> gate_w(NE * D);
	for (float &v : gate_w) v = edist(rng);
	add_shared_float(p0 + "mlp.gate.weight", {NE, D}, gate_w, "BF16");

	for (uint32_t e = 0u; e < NE; e++) {
		std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
		add_fp8_pair_2d(fp8_ts, &ref_ts, ep + "gate_proj", DFF_E, D,
				PlaneLayout::Tiled2D, PlaneDtype::F32, 32u, 32u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, ep + "up_proj", DFF_E, D,
				PlaneLayout::Tiled2D, PlaneDtype::BF16, 32u, 32u, ".weight_scale_inv", {}, rng);
		add_fp8_pair_2d(fp8_ts, &ref_ts, ep + "down_proj", D, DFF_E,
				PlaneLayout::Tiled2D, PlaneDtype::F16, 32u, 32u, ".weight_scale_inv", {}, rng);
	}

	/* Shared expert: unquantized gate + FP8 projections */
	add_shared_float(p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.02f), "BF16");
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D,
			PlaneLayout::Tiled2D, PlaneDtype::F32, 32u, 32u, ".weight_scale_inv", {}, rng);
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D,
			PlaneLayout::Tiled2D, PlaneDtype::BF16, 32u, 32u, ".weight_scale_inv", {}, rng);
	add_fp8_pair_2d(fp8_ts, &ref_ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S,
			PlaneLayout::Tiled2D, PlaneDtype::F32, 32u, 32u, ".weight_scale_inv", {}, rng);

	write_safetensors_file(td_fp8.path / "model.safetensors", fp8_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_fp8, s_ref;
	std::string err;
	CHECK(open_model_store(td_fp8.path.string(), s_fp8, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	ModelConfig cfg_fp8, cfg_ref;
	CHECK(s_fp8->parse_model_config(cfg_fp8, &err) == 0, err.c_str());
	CHECK(s_ref->parse_model_config(cfg_ref, &err) == 0, err.c_str());
	CHECK(cfg_fp8.arch == ArchKind::Qwen35Moe && cfg_fp8.tied_embeddings, "Qwen35Moe config");

	auto cpu_fp8 = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fp8->load_model(*s_fp8, cfg_fp8, 0u, 1u, true, true) == 0, "cpu_fp8 load qwen35moe");
	CHECK(cpu_ref->load_model(*s_ref, cfg_ref, 0u, 1u, true, true) == 0, "cpu_ref load qwen35moe");
	CHECK(cpu_fp8->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state qwen35moe");

	const int32_t prefill_toks[4] = {2, 6, 10, 14};
	std::vector<float> logits_fp8(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_fp8->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_fp8->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_fp8->final_norm_and_lm_head(4u, true, logits_fp8.data()) == 0,
	      "cpu_fp8 qwen35moe prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, logits_ref.data()) == 0,
	      "cpu_ref qwen35moe prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp8[i]) && std::isfinite(logits_ref[i]),
		      "Qwen3.5 MoE FP8 prefill logits must be finite");
		max_prefill_diff = std::max(max_prefill_diff, std::fabs(logits_fp8[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-4f, "Qwen3.5 MoE FP8 prefill logit diff must be < 1e-4");

	const int32_t dec_tok = 9;
	CHECK(cpu_fp8->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_fp8->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_fp8->final_norm_and_lm_head(1u, true, logits_fp8.data()) == 0,
	      "cpu_fp8 qwen35moe decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref qwen35moe decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fp8[i]) && std::isfinite(logits_ref[i]),
		      "Qwen3.5 MoE FP8 decode logits must be finite");
		max_decode_diff = std::max(max_decode_diff, std::fabs(logits_fp8[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-4f, "Qwen3.5 MoE FP8 decode logit diff must be < 1e-4");

	std::printf("[PASS] fp8_cpu_e2e_qwen35_moe_parity (prefill=%.3e, decode=%.3e)\n",
		    max_prefill_diff, max_decode_diff);
}

void test_fp8_e8m0_scales()
{
	CHECK(plane_dtype_bytes(PlaneDtype::E8M0) == 1u, "E8M0 byte width == 1");
	CHECK(!plane_dtype_is_float(PlaneDtype::E8M0), "E8M0 is not float");
	CHECK(plane_dtype_is_fp8_scale(PlaneDtype::E8M0), "E8M0 is valid FP8 scale dtype");
	CHECK(plane_dtype_is_fp8_scale(PlaneDtype::F32) &&
	              plane_dtype_is_fp8_scale(PlaneDtype::F16) &&
	              plane_dtype_is_fp8_scale(PlaneDtype::BF16),
	      "float dtypes remain valid FP8 scale dtypes");

	uint32_t sub_bits = 0u;
	float sub_val = e8m0_to_f32(0x00u);
	std::memcpy(&sub_bits, &sub_val, sizeof(sub_bits));
	CHECK(sub_bits == 0x00400000u, "e8m0(0x00) == 2^-127 subnormal");
	CHECK(e8m0_to_f32(0x7Eu) == 0.5f, "e8m0(0x7E) == 0.5");
	CHECK(e8m0_to_f32(0x7Fu) == 1.0f, "e8m0(0x7F) == 1.0");
	CHECK(e8m0_to_f32(0x80u) == 2.0f, "e8m0(0x80) == 2.0");
	CHECK(e8m0_to_f32(0x79u) == (1.0f / 64.0f), "e8m0(0x79) == 1/64");
	CHECK(e8m0_to_f32(0xFFu) == 0.0f, "e8m0(0xFF) NaN guard == 0.0");

	/* 2D [R=4, K=64] MXFP8 Tiled2D(tile_r=1, tile_k=32) */
	const uint32_t R = 4u, K = 64u, gs = 32u;
	std::vector<uint8_t> w_bytes(R * K);
	static constexpr uint8_t kSamples[8] = {0x00u, 0x60u, 0x68u, 0x6cu,
	                                        0x70u, 0x74u, 0x78u, 0x7cu};
	for (uint32_t r = 0u; r < R; r++) {
		for (uint32_t k = 0u; k < K; k++)
			w_bytes[r * K + k] = kSamples[(r + k) & 7u] ^ ((k & 8u) ? 0x80u : 0x00u);
	}
	std::vector<uint8_t> s_bytes = {0x79u, 0x7Fu, 0x7Eu, 0x80u, 0x7Du, 0x7Bu, 0x00u, 0x7Au};
	/* Row 3 block 0 uses 0x00 scale -> set weights to 0x00 for clean exact zero check */
	for (uint32_t k = 0u; k < gs; k++)
		w_bytes[3u * K + k] = 0x00u;

	TensorView tv{};
	tv.name = "test.mxfp8.weight";
	tv.format = WeightFormat::Fp8Block2D;
	tv.type = GgmlType::Unknown;
	tv.ndims = 2u;
	tv.dims[0] = K;
	tv.dims[1] = R;
	tv.data = w_bytes.data();
	tv.nbytes = w_bytes.size();
	tv.bundle.format = WeightFormat::Fp8Block2D;
	tv.bundle.ggml_type = GgmlType::Unknown;
	tv.bundle.n_planes = 2u;
	tv.bundle.bits = 8u;
	tv.bundle.group_size = gs;
	tv.bundle.materialized = true;
	tv.bundle.planes[0] = WeightPlane{w_bytes.data(),
	                                  w_bytes.size(),
	                                  K,
	                                  w_bytes.size(),
	                                  PlaneDtype::F8E4M3,
	                                  PlaneLayout::RowMajor,
	                                  1u,
	                                  1u,
	                                  0u};
	tv.bundle.planes[1] = WeightPlane{s_bytes.data(),
	                                  s_bytes.size(),
	                                  K / gs,
	                                  s_bytes.size(),
	                                  PlaneDtype::E8M0,
	                                  PlaneLayout::Tiled2D,
	                                  1u,
	                                  static_cast<uint16_t>(gs),
	                                  0u};

	CHECK(validate_weight_matrix(&tv, K, R) == 0, "validate_weight_matrix E8M0");

	std::vector<float> x(K);
	for (uint32_t k = 0u; k < K; k++)
		x[k] = static_cast<float>(static_cast<int>(k) - 31) * 0.125f;

	std::vector<float> dq(K, 0.0f);
	for (uint32_t r = 0u; r < R; r++) {
		dequant_weight_row(tv.bundle, r, K, dq.data());
		float ref_dot = 0.0f;
		for (uint32_t k = 0u; k < K; k++) {
			const float exp_v = fp8_e4m3fn_to_f32(w_bytes[r * K + k]) *
			                    e8m0_to_f32(s_bytes[r * (K / gs) + (k / gs)]);
			CHECK(dq[k] == exp_v, "E8M0 dequant_weight_row bit-exact");
			ref_dot += x[k] * exp_v;
		}
		const float got_dot = dot_weight_row(tv.bundle, r, x.data(), K);
		CHECK(std::fabs(got_dot - ref_dot) < 1e-4f, "E8M0 dot_weight_row parity");
	}

	/* Row slice + load_weight_f32 */
	TensorView sliced{};
	CHECK(slice_weight_rows(tv, 1u, 2u, sliced) == 0, "slice_weight_rows E8M0");
	CHECK(validate_weight_matrix(&sliced, K, 2u) == 0, "sliced E8M0 valid");
	std::vector<float> full_f32, sliced_f32;
	CHECK(load_weight_f32(&tv, full_f32) == 0 && load_weight_f32(&sliced, sliced_f32) == 0,
	      "load_weight_f32 E8M0");
	CHECK(sliced_f32.size() == 2u * K, "sliced E8M0 size");
	for (size_t i = 0u; i < sliced_f32.size(); i++)
		CHECK(sliced_f32[i] == full_f32[K + i], "sliced E8M0 values match");

	/* 2D NaN scale rejection */
	s_bytes[5] = 0xFFu;
	CHECK(validate_weight_matrix(&tv, K, R) == -EINVAL, "2D E8M0 0xFF rejected");
	s_bytes[5] = 0x7Bu;

	/* 3D [E=2, R=4, K=64] expert validation, slicing, and NaN rejection in expert 1 */
	const uint32_t E = 2u;
	std::vector<uint8_t> ew(E * R * K), es(E * R * (K / gs));
	std::memcpy(ew.data(), w_bytes.data(), w_bytes.size());
	std::memcpy(ew.data() + w_bytes.size(), w_bytes.data(), w_bytes.size());
	std::memcpy(es.data(), s_bytes.data(), s_bytes.size());
	std::memcpy(es.data() + s_bytes.size(), s_bytes.data(), s_bytes.size());
	es[s_bytes.size()] = 0x81u; /* distinct scale for expert 1 row 0 block 0 */

	TensorView tev{};
	tev.name = "test.mxfp8.exps";
	tev.format = WeightFormat::Fp8Block2D;
	tev.type = GgmlType::Unknown;
	tev.ndims = 3u;
	tev.dims[0] = K;
	tev.dims[1] = R;
	tev.dims[2] = E;
	tev.data = ew.data();
	tev.nbytes = ew.size();
	tev.bundle.format = WeightFormat::Fp8Block2D;
	tev.bundle.ggml_type = GgmlType::Unknown;
	tev.bundle.n_planes = 2u;
	tev.bundle.bits = 8u;
	tev.bundle.group_size = gs;
	tev.bundle.materialized = true;
	tev.bundle.planes[0] = WeightPlane{
		ew.data(), ew.size(), K, w_bytes.size(), PlaneDtype::F8E4M3, PlaneLayout::RowMajor,
		1u,        1u,        0u};
	tev.bundle.planes[1] = WeightPlane{es.data(),
	                                   es.size(),
	                                   K / gs,
	                                   s_bytes.size(),
	                                   PlaneDtype::E8M0,
	                                   PlaneLayout::Tiled2D,
	                                   1u,
	                                   static_cast<uint16_t>(gs),
	                                   0u};

	CHECK(validate_weight_expert(&tev, K, R, E) == 0, "validate_weight_expert E8M0");
	TensorView e1{};
	CHECK(slice_weight_expert_2d(tev, 1u, 0u, R, e1) == 0, "slice_weight_expert_2d E8M0");
	dequant_weight_row(e1.bundle, 0u, K, dq.data());
	CHECK(dq[1] == fp8_e4m3fn_to_f32(w_bytes[1]) * e8m0_to_f32(0x81u), "expert 1 E8M0 scale");

	es[s_bytes.size() + 3u] = 0xFFu;
	CHECK(validate_weight_expert(&tev, K, R, E) == -EINVAL,
	      "3D E8M0 0xFF in expert 1 rejected");

	std::printf("[PASS] fp8_e8m0_scales\n");
}

void test_fbgemm_fp8_store_and_cpu_parity()
{
	/* Synthetic 2-layer dense Qwen3 fbgemm_fp8 checkpoint (OutputVec F32 per-row .weight_scale
	 * with [R, 1] and [R] shapes, modules_to_not_convert unquantized o_proj, activation_scale_ub)
	 * plus 3D MoE OutputVec F32 per-row scale and negative activation_scale_ub validation. */
	const uint32_t V = 64u, D = 64u, FF = 96u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	TempDir td_fb("fbgemm_fp8_dense");
	TempDir td_ref("fbgemm_fp8_ref");
	std::mt19937 rng(20261213u);

	auto make_cfg = [&](bool with_fbgemm, JsonValue *ub_override = nullptr) {
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "qwen3";
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["num_hidden_layers"] = static_cast<int64_t>(L);
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["intermediate_size"] = static_cast<int64_t>(FF);
		cfg["num_attention_heads"] = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
		cfg["head_dim"] = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"] = 1e-6;
		cfg["rope_theta"] = 10000.0;
		cfg["tie_word_embeddings"] = false;
		if (with_fbgemm) {
			JsonValue qcfg = JsonValue::make_object();
			qcfg["quant_method"] = "fbgemm_fp8";
			if (ub_override)
				qcfg["activation_scale_ub"] = *ub_override;
			else
				qcfg["activation_scale_ub"] = 1200.0;
			JsonValue skip = JsonValue::make_array();
			skip.push_back("lm_head");
			skip.push_back("model.layers.0.self_attn.o_proj");
			qcfg["modules_to_not_convert"] = std::move(skip);
			cfg["quantization_config"] = std::move(qcfg);
		}
		return json_stringify(cfg);
	};

	write_text(td_fb.path / "config.json", make_cfg(true));
	write_text(td_ref.path / "config.json", make_cfg(false));

	std::vector<SfTensor> fb_ts, ref_ts;
	auto add_shared_bf16 = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                           const std::vector<float> &vals) {
		add_float_sf_tensor(fb_ts, name, shape, vals, "BF16");
		add_float_sf_tensor(ref_ts, name, shape, vals, "BF16");
	};

	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb_vals(V * D), head_vals(V * D);
	for (float &v : emb_vals)
		v = edist(rng);
	for (float &v : head_vals)
		v = edist(rng);
	add_shared_bf16("model.embed_tokens.weight", {V, D}, emb_vals);
	add_shared_bf16("model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared_bf16("lm_head.weight", {V, D}, head_vals);

	for (uint32_t l = 0u; l < L; l++) {
		std::string p = "model.layers." + std::to_string(l) + ".";
		add_shared_bf16(p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_shared_bf16(p + "post_attention_layernorm.weight", {D},
		                std::vector<float>(D, 1.0f));
		add_shared_bf16(p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_shared_bf16(p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));

		/* Mix [R, 1] and 1D [R] F32 .weight_scale shapes */
		add_fp8_pair_2d(fb_ts, &ref_ts, p + "self_attn.q_proj", NH * HD, D,
		                PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale",
		                {NH * HD, 1u}, rng);
		add_fp8_pair_2d(fb_ts, &ref_ts, p + "self_attn.k_proj", NKV * HD, D,
		                PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale",
		                {NKV * HD}, rng);
		add_fp8_pair_2d(fb_ts, &ref_ts, p + "self_attn.v_proj", NKV * HD, D,
		                PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, ".weight_scale",
		                {NKV * HD, 1u}, rng);
		if (l == 0u) {
			/* Unquantized module listed in modules_to_not_convert */
			std::vector<float> o_vals(D * NH * HD);
			for (float &v : o_vals)
				v = edist(rng);
			add_shared_bf16(p + "self_attn.o_proj.weight", {D, NH * HD}, o_vals);
		} else {
			add_fp8_pair_2d(fb_ts, &ref_ts, p + "self_attn.o_proj", D, NH * HD,
			                PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u,
			                ".weight_scale", {D, 1u}, rng);
		}
		add_fp8_pair_2d(fb_ts, &ref_ts, p + "mlp.gate_proj", FF, D, PlaneLayout::OutputVec,
		                PlaneDtype::F32, 1u, 1u, ".weight_scale", {FF, 1u}, rng);
		add_fp8_pair_2d(fb_ts, &ref_ts, p + "mlp.up_proj", FF, D, PlaneLayout::OutputVec,
		                PlaneDtype::F32, 1u, 1u, ".weight_scale", {FF}, rng);
		add_fp8_pair_2d(fb_ts, &ref_ts, p + "mlp.down_proj", D, FF, PlaneLayout::OutputVec,
		                PlaneDtype::F32, 1u, 1u, ".weight_scale", {D, 1u}, rng);
	}

	write_safetensors_file(td_fb.path / "model.safetensors", fb_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_fb, s_ref;
	std::string err;
	CHECK(open_model_store(td_fb.path.string(), s_fb, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	/* Verify native OutputVec F32 plane layout and unquantized passthrough */
	const TensorView *tv_q0 = s_fb->find_tensor("blk.0.attn_q.weight");
	CHECK(tv_q0 != nullptr && tv_q0->format == WeightFormat::Fp8Block2D &&
	              tv_q0->bundle.n_planes == 2u &&
	              tv_q0->bundle.planes[1].layout == PlaneLayout::OutputVec &&
	              tv_q0->bundle.planes[1].dtype == PlaneDtype::F32,
	      "fbgemm_fp8 q_proj must expose OutputVec F32 scale plane");
	const TensorView *tv_o0 = s_fb->find_tensor("blk.0.attn_output.weight");
	CHECK(tv_o0 != nullptr && tv_o0->format == WeightFormat::GgmlBlock &&
	              tv_o0->type == GgmlType::BF16,
	      "fbgemm_fp8 unquantized module must pass through as BF16");

	ModelConfig cfg_fb, cfg_ref;
	CHECK(s_fb->parse_model_config(cfg_fb, &err) == 0, err.c_str());
	CHECK(s_ref->parse_model_config(cfg_ref, &err) == 0, err.c_str());

	auto cpu_fb = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fb->load_model(*s_fb, cfg_fb, 0u, L, true, true) == 0, "cpu_fb load fbgemm_fp8");
	CHECK(cpu_ref->load_model(*s_ref, cfg_ref, 0u, L, true, true) == 0,
	      "cpu_ref load fbgemm_fp8");
	CHECK(cpu_fb->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0,
	      "alloc_state fbgemm_fp8");

	const int32_t prefill_toks[4] = {2, 9, 17, 33};
	std::vector<float> logits_fb(V, 0.0f), logits_ref(V, 0.0f);
	CHECK(cpu_fb->embed_tokens(prefill_toks, 4u) == 0 &&
	              cpu_fb->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_fb->final_norm_and_lm_head(4u, true, logits_fb.data()) == 0,
	      "cpu_fb prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	              cpu_ref->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(4u, true, logits_ref.data()) == 0,
	      "cpu_ref prefill");

	float max_prefill_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fb[i]) && std::isfinite(logits_ref[i]),
		      "fbgemm_fp8 prefill logits must be finite");
		max_prefill_diff =
			std::max(max_prefill_diff, std::fabs(logits_fb[i] - logits_ref[i]));
	}
	CHECK(max_prefill_diff < 1e-4f, "fbgemm_fp8 prefill logit diff must be < 1e-4");

	const int32_t dec_tok = 11;
	CHECK(cpu_fb->embed_tokens(&dec_tok, 1u) == 0 &&
	              cpu_fb->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_fb->final_norm_and_lm_head(1u, true, logits_fb.data()) == 0,
	      "cpu_fb decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	              cpu_ref->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(1u, true, logits_ref.data()) == 0,
	      "cpu_ref decode");

	float max_decode_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(logits_fb[i]) && std::isfinite(logits_ref[i]),
		      "fbgemm_fp8 decode logits must be finite");
		max_decode_diff =
			std::max(max_decode_diff, std::fabs(logits_fb[i] - logits_ref[i]));
	}
	CHECK(max_decode_diff < 1e-4f, "fbgemm_fp8 decode logit diff must be < 1e-4");

	/* 3D MoE fbgemm_fp8 checkpoint with [E, R, 1] F32 .weight_scale */
	{
		TempDir td_moe("fbgemm_fp8_moe");
		JsonValue mcfg = JsonValue::make_object();
		mcfg["model_type"] = "qwen3_moe";
		mcfg["vocab_size"] = 32;
		mcfg["num_hidden_layers"] = 1;
		mcfg["hidden_size"] = 64;
		mcfg["intermediate_size"] = 64;
		mcfg["moe_intermediate_size"] = 32;
		mcfg["num_experts"] = 2;
		mcfg["num_experts_per_tok"] = 1;
		mcfg["num_attention_heads"] = 4;
		mcfg["num_key_value_heads"] = 2;
		mcfg["head_dim"] = 16;
		JsonValue mq = JsonValue::make_object();
		mq["quant_method"] = "fbgemm_fp8";
		mq["activation_scale_ub"] = 1200.0;
		mcfg["quantization_config"] = std::move(mq);
		write_text(td_moe.path / "config.json", json_stringify(mcfg));

		std::vector<SfTensor> mts;
		add_fp8_pair_3d(mts, nullptr, "model.layers.0.mlp.switch_mlp.gate_proj", 2u, 32u,
		                64u, PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, false,
		                ".weight_scale", {2u, 32u, 1u}, rng);
		write_safetensors_file(td_moe.path / "model.safetensors", mts);

		std::unique_ptr<ModelStore> smoe;
		CHECK(open_model_store(td_moe.path.string(), smoe, &err) == 0, err.c_str());
		const TensorView *tv_exp = smoe->find_tensor("blk.0.ffn_gate_exps.weight");
		CHECK(tv_exp != nullptr && validate_weight_expert(tv_exp, 64u, 32u, 2u) == 0 &&
		              tv_exp->bundle.planes[1].layout == PlaneLayout::OutputVec &&
		              tv_exp->bundle.planes[1].dtype == PlaneDtype::F32,
		      "3D MoE fbgemm_fp8 OutputVec F32 scale valid");
	}

	/* Negative tests: invalid activation_scale_ub (<= 0 or non-numeric) -> -EINVAL */
	{
		std::vector<SfTensor> min_ts;
		add_float_sf_tensor(min_ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f),
		                    "BF16");
		JsonValue bad_vals[] = {
			JsonValue(0.0),
			JsonValue(-10.0),
			JsonValue("1200"),
			JsonValue(true),
		};
		for (size_t i = 0u; i < sizeof(bad_vals) / sizeof(bad_vals[0]); i++) {
			TempDir td_bad("fbgemm_fp8_bad_ub_" + std::to_string(i));
			write_text(td_bad.path / "config.json", make_cfg(true, &bad_vals[i]));
			write_safetensors_file(td_bad.path / "model.safetensors", min_ts);
			std::unique_ptr<ModelStore> sbad;
			std::string berr;
			CHECK(open_model_store(td_bad.path.string(), sbad, &berr) == -EINVAL,
			      "invalid fbgemm_fp8 activation_scale_ub must return -EINVAL");
		}
	}

	std::printf(
		"[PASS] fbgemm_fp8_store_and_cpu_parity (prefill_diff=%.2e, decode_diff=%.2e)\n",
		max_prefill_diff, max_decode_diff);
}

} /* namespace */

int main()
{
	test_fp8_contract_enums_and_phased_spans();
	test_safetensors_archive_fp8_dtypes();
	test_fp8_e4m3fn_all_256_values();
	test_fp8_quant_cpu_ops_validation_and_registry();
	test_fp8_dequant_dot_load_and_slicing();
	test_fp8_store_2d_layouts_and_routing();
	test_fp8_store_negative_cases();
	test_fp8_cpu_e2e_dense_parity();
	test_fp8_cpu_e2e_qwen35_moe_parity();
	test_fp8_e8m0_scales();
	test_fbgemm_fp8_store_and_cpu_parity();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fp8: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fp8: ALL TESTS PASSED\n");
	return 0;
}
