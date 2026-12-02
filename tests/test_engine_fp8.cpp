/*
 * Cinder: tests/test_engine_fp8.cpp
 *
 * Offline unit test suite for native FP8 E4M3FN 2D block-scaled weight format
 * contracts (PlaneDtype::F8E4M3, WeightFormat::Fp8Block2D, phased Tiled2D
 * spans), SafetensorsHfArchive FP8 dtype handling, and CPU QuantCpuOps oracle.
 */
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

} /* namespace */

int main()
{
	test_fp8_contract_enums_and_phased_spans();
	test_safetensors_archive_fp8_dtypes();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fp8: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fp8: ALL TESTS PASSED\n");
	return 0;
}
