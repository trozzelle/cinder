/*
 * Unit & CPU end-to-end tests for WeightFormat::AwqGptq (AutoAWQ gemm/gemv and
 * AutoGPTQ/GPTQModel 4-bit & 8-bit, gptq/gptq_v2, sym/asym, desc_act false/true).
 */

#include "awq_gptq_safetensors.h"
#include "backend.h"
#include "ggml_dequant.h"
#include "json.h"
#include "model_store.h"
#include "quant_awq_gptq.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_test_awq_gptq_" + tag + "_" + std::to_string(getpid()) + "_" +
		        std::to_string(seq++));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
	ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_safetensors_file(const fs::path &p, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
	for (const SfTensor &t : tensors) {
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

	uint64_t hlen = static_cast<uint64_t>(hstr.size());
	std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
	ofs.write(reinterpret_cast<const char *>(&hlen), 8);
	ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const SfTensor &t : tensors) {
		if (!t.bytes.empty())
			ofs.write(reinterpret_cast<const char *>(t.bytes.data()),
			          static_cast<std::streamsize>(t.bytes.size()));
	}
}

uint16_t f32_to_f16_bits(float f)
{
	uint32_t x = 0u;
	std::memcpy(&x, &f, 4u);
	uint32_t s = (x >> 16) & 0x8000u;
	int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t m = x & 0x7FFFFFu;
	if (e <= 0)
		return static_cast<uint16_t>(s);
	if (e >= 31)
		return static_cast<uint16_t>(s | 0x7C00u);
	return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

uint16_t f32_to_bf16_bits(float f)
{
	uint32_t x = 0u;
	std::memcpy(&x, &f, 4u);
	return static_cast<uint16_t>((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
}

std::vector<uint8_t> encode_floats(const std::vector<float> &vals, PlaneDtype dt,
                                   std::vector<float> &out_rt)
{
	out_rt.resize(vals.size());
	std::vector<uint8_t> bytes;
	if (dt == PlaneDtype::F32) {
		bytes.resize(vals.size() * 4u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		out_rt = vals;
		return bytes;
	}
	bytes.resize(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); i++) {
		uint16_t h = (dt == PlaneDtype::F16) ? f32_to_f16_bits(vals[i])
		                                     : f32_to_bf16_bits(vals[i]);
		bytes[2u * i] = static_cast<uint8_t>(h & 0xFFu);
		bytes[2u * i + 1u] = static_cast<uint8_t>((h >> 8) & 0xFFu);
		out_rt[i] = (dt == PlaneDtype::F16) ? f16_to_f32(h) : bf16_to_f32(h);
	}
	return bytes;
}

std::vector<uint8_t> encode_i32s(const std::vector<int32_t> &vals)
{
	std::vector<uint8_t> bytes(vals.size() * 4u);
	if (!vals.empty())
		std::memcpy(bytes.data(), vals.data(), bytes.size());
	return bytes;
}

const char *plane_dtype_sf(PlaneDtype dt)
{
	if (dt == PlaneDtype::F32)
		return "F32";
	if (dt == PlaneDtype::F16)
		return "F16";
	return "BF16";
}

void add_float_tensor(std::vector<SfTensor> &list, const std::string &name,
                      const std::vector<uint64_t> &shape, const std::vector<float> &vals,
                      PlaneDtype dt = PlaneDtype::BF16)
{
	std::vector<float> rt;
	SfTensor t;
	t.name = name;
	t.dtype = plane_dtype_sf(dt);
	t.shape = shape;
	t.bytes = encode_floats(vals, dt, rt);
	list.push_back(std::move(t));
}

/* AutoAWQ forward packing order_map = [0, 2, 4, 6, 1, 3, 5, 7] */
constexpr uint32_t kAwqForwardOrder[8] = {0u, 2u, 4u, 6u, 1u, 3u, 5u, 7u};

/*
 * Generate a synthetic 2D (or 3D E-expert) AWQ/GPTQ tensor group and its exact
 * dequantized FP32 reference matrix [E, R, K].
 */
struct PackedLayer {
	SfTensor qweight;
	SfTensor scales;
	bool has_qzeros = false;
	SfTensor qzeros;
	bool has_g_idx = false;
	SfTensor g_idx;
	std::vector<float> ref_f32; /* [E * R * K] row-major */
};

PackedLayer build_packed_layer(const std::string &stem, uint32_t kind, uint32_t bits, uint32_t gs,
                               bool has_qzeros, bool zero_plus_one, bool emit_g_idx,
                               bool permute_g_idx, PlaneDtype scale_dt, uint32_t E, uint32_t R,
                               uint32_t K, std::mt19937 &rng, bool force_z_raw_max = false)
{
	const bool is_3d = (E > 1u);
	const uint32_t ng = K / gs;
	const uint32_t pack = 32u / bits;
	const uint32_t mask = (1u << bits) - 1u;
	const uint32_t z_sym = 1u << (bits - 1u);

	PackedLayer out;
	out.has_qzeros = has_qzeros;
	out.has_g_idx = emit_g_idx;
	out.ref_f32.assign(static_cast<size_t>(E) * R * K, 0.0f);

	std::uniform_int_distribution<uint32_t> qdist(0u, mask);
	std::uniform_real_distribution<float> sdist(0.005f, 0.04f);

	/* Generate per-expert logical q[e, r, k], z_raw[e, r, g], scale[e, r, g], g_idx[e, k] */
	std::vector<uint32_t> q_vals(static_cast<size_t>(E) * R * K);
	std::vector<uint32_t> z_raw(static_cast<size_t>(E) * R * ng, z_sym);
	std::vector<float> s_raw(static_cast<size_t>(E) * R * ng);
	std::vector<int32_t> g_vals(static_cast<size_t>(E) * K, 0);

	for (uint32_t e = 0u; e < E; e++) {
		for (uint32_t k = 0u; k < K; k++)
			g_vals[static_cast<size_t>(e) * K + k] = static_cast<int32_t>(k / gs);
		if (emit_g_idx && permute_g_idx && ng > 1u) {
			/* Deterministic non-sequential permutation of channel-to-group mapping */
			auto beg = g_vals.begin() +
			           static_cast<std::ptrdiff_t>(static_cast<size_t>(e) * K);
			std::shuffle(beg, beg + static_cast<std::ptrdiff_t>(K), rng);
			/* Ensure strictly non-sequential even if shuffle hits identity */
			if (g_vals[static_cast<size_t>(e) * K] == 0 &&
			    g_vals[static_cast<size_t>(e) * K + K - 1u] ==
			            static_cast<int32_t>(ng - 1u)) {
				std::swap(g_vals[static_cast<size_t>(e) * K],
				          g_vals[static_cast<size_t>(e) * K + K - 1u]);
			}
		}
		for (uint32_t r = 0u; r < R; r++) {
			for (uint32_t k = 0u; k < K; k++)
				q_vals[(static_cast<size_t>(e) * R + r) * K + k] = qdist(rng);
			for (uint32_t g = 0u; g < ng; g++) {
				const size_t idx = (static_cast<size_t>(e) * R + r) * ng + g;
				s_raw[idx] = sdist(rng);
				if (has_qzeros) {
					z_raw[idx] = qdist(rng);
					if (force_z_raw_max && e == 0u && r == 0u && g == 0u)
						z_raw[idx] =
							mask; /* exercises 15 -> 16 on GPTQ v1 */
				}
			}
		}
	}

	/* Encode scales in exact target layout and round-trip them through scale_dt */
	std::vector<float> s_layout_raw;
	std::vector<float> s_layout_rt;
	if (kind == kAwqGptqKindAwqGemv) {
		/* [E, R, ng] */
		s_layout_raw = s_raw;
		out.scales.shape =
			is_3d ? std::vector<uint64_t>{E, R, ng} : std::vector<uint64_t>{R, ng};
	} else {
		/* [E, ng, R] */
		s_layout_raw.resize(static_cast<size_t>(E) * ng * R);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t g = 0u; g < ng; g++) {
				for (uint32_t r = 0u; r < R; r++) {
					s_layout_raw[(static_cast<size_t>(e) * ng + g) * R + r] =
						s_raw[(static_cast<size_t>(e) * R + r) * ng + g];
				}
			}
		}
		out.scales.shape =
			is_3d ? std::vector<uint64_t>{E, ng, R} : std::vector<uint64_t>{ng, R};
	}
	out.scales.name = stem + ".scales";
	out.scales.dtype = plane_dtype_sf(scale_dt);
	out.scales.bytes = encode_floats(s_layout_raw, scale_dt, s_layout_rt);

	auto get_rt_scale = [&](uint32_t e, uint32_t r, uint32_t g) -> float {
		if (kind == kAwqGptqKindAwqGemv)
			return s_layout_rt[(static_cast<size_t>(e) * R + r) * ng + g];
		return s_layout_rt[(static_cast<size_t>(e) * ng + g) * R + r];
	};

	/* Compute exact reference FP32 weights */
	for (uint32_t e = 0u; e < E; e++) {
		for (uint32_t r = 0u; r < R; r++) {
			for (uint32_t k = 0u; k < K; k++) {
				const uint32_t q = q_vals[(static_cast<size_t>(e) * R + r) * K + k];
				const uint32_t g = static_cast<uint32_t>(
					g_vals[static_cast<size_t>(e) * K + k]);
				uint32_t z = z_sym;
				if (has_qzeros) {
					const uint32_t zr =
						z_raw[(static_cast<size_t>(e) * R + r) * ng + g];
					z = zero_plus_one ? (zr + 1u) : zr;
				}
				const float sc = get_rt_scale(e, r, g);
				out.ref_f32[(static_cast<size_t>(e) * R + r) * K + k] =
					(static_cast<float>(q) - static_cast<float>(z)) * sc;
			}
		}
	}

	/* Pack qweight and optional qzeros in exact upstream format */
	out.qweight.name = stem + ".qweight";
	out.qweight.dtype = "I32";
	out.qzeros.name = stem + ".qzeros";
	out.qzeros.dtype = "I32";

	if (kind == kAwqGptqKindAwqGemm) {
		const uint32_t r8 = R / 8u;
		std::vector<int32_t> qw(static_cast<size_t>(E) * K * r8, 0);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t k = 0u; k < K; k++) {
				for (uint32_t col = 0u; col < r8; col++) {
					uint32_t word = 0u;
					for (uint32_t i = 0u; i < 8u; i++) {
						const uint32_t r = col * 8u + kAwqForwardOrder[i];
						const uint32_t q =
							q_vals[(static_cast<size_t>(e) * R + r) *
						                       K +
						               k] &
							0xFu;
						word |= q << (i * 4u);
					}
					qw[(static_cast<size_t>(e) * K + k) * r8 + col] =
						static_cast<int32_t>(word);
				}
			}
		}
		out.qweight.shape =
			is_3d ? std::vector<uint64_t>{E, K, r8} : std::vector<uint64_t>{K, r8};
		out.qweight.bytes = encode_i32s(qw);

		if (has_qzeros) {
			std::vector<int32_t> qz(static_cast<size_t>(E) * ng * r8, 0);
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t g = 0u; g < ng; g++) {
					for (uint32_t col = 0u; col < r8; col++) {
						uint32_t word = 0u;
						for (uint32_t i = 0u; i < 8u; i++) {
							const uint32_t r =
								col * 8u + kAwqForwardOrder[i];
							const uint32_t z =
								z_raw[(static_cast<size_t>(e) * R +
							               r) * ng +
							              g] &
								0xFu;
							word |= z << (i * 4u);
						}
						qz[(static_cast<size_t>(e) * ng + g) * r8 + col] =
							static_cast<int32_t>(word);
					}
				}
			}
			out.qzeros.shape = is_3d ? std::vector<uint64_t>{E, ng, r8}
			                         : std::vector<uint64_t>{ng, r8};
			out.qzeros.bytes = encode_i32s(qz);
		}
	} else if (kind == kAwqGptqKindAwqGemv) {
		const uint32_t k8 = K / 8u;
		std::vector<int32_t> qw(static_cast<size_t>(E) * R * k8, 0);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t r = 0u; r < R; r++) {
				for (uint32_t col = 0u; col < k8; col++) {
					uint32_t word = 0u;
					for (uint32_t i = 0u; i < 8u; i++) {
						const uint32_t q =
							q_vals[(static_cast<size_t>(e) * R + r) *
						                       K +
						               col * 8u + i] &
							0xFu;
						word |= q << (i * 4u);
					}
					qw[(static_cast<size_t>(e) * R + r) * k8 + col] =
						static_cast<int32_t>(word);
				}
			}
		}
		out.qweight.shape =
			is_3d ? std::vector<uint64_t>{E, R, k8} : std::vector<uint64_t>{R, k8};
		out.qweight.bytes = encode_i32s(qw);

		if (has_qzeros) {
			const uint32_t ng8 = ng / 8u;
			std::vector<int32_t> qz(static_cast<size_t>(E) * R * ng8, 0);
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t r = 0u; r < R; r++) {
					for (uint32_t col = 0u; col < ng8; col++) {
						uint32_t word = 0u;
						for (uint32_t i = 0u; i < 8u; i++) {
							const uint32_t z =
								z_raw[(static_cast<size_t>(e) * R +
							               r) * ng +
							              col * 8u + i] &
								0xFu;
							word |= z << (i * 4u);
						}
						qz[(static_cast<size_t>(e) * R + r) * ng8 + col] =
							static_cast<int32_t>(word);
					}
				}
			}
			out.qzeros.shape = is_3d ? std::vector<uint64_t>{E, R, ng8}
			                         : std::vector<uint64_t>{R, ng8};
			out.qzeros.bytes = encode_i32s(qz);
		}
	} else {
		/* Gptq */
		const uint32_t kp = K / pack;
		std::vector<int32_t> qw(static_cast<size_t>(E) * kp * R, 0);
		for (uint32_t e = 0u; e < E; e++) {
			for (uint32_t kb = 0u; kb < kp; kb++) {
				for (uint32_t r = 0u; r < R; r++) {
					uint32_t word = 0u;
					for (uint32_t i = 0u; i < pack; i++) {
						const uint32_t q =
							q_vals[(static_cast<size_t>(e) * R + r) *
						                       K +
						               kb * pack + i] &
							mask;
						word |= q << (i * bits);
					}
					qw[(static_cast<size_t>(e) * kp + kb) * R + r] =
						static_cast<int32_t>(word);
				}
			}
		}
		out.qweight.shape =
			is_3d ? std::vector<uint64_t>{E, kp, R} : std::vector<uint64_t>{kp, R};
		out.qweight.bytes = encode_i32s(qw);

		if (has_qzeros) {
			const uint32_t rp = R / pack;
			std::vector<int32_t> qz(static_cast<size_t>(E) * ng * rp, 0);
			for (uint32_t e = 0u; e < E; e++) {
				for (uint32_t g = 0u; g < ng; g++) {
					for (uint32_t rb = 0u; rb < rp; rb++) {
						uint32_t word = 0u;
						for (uint32_t i = 0u; i < pack; i++) {
							const uint32_t z =
								z_raw[(static_cast<size_t>(e) * R +
							               rb * pack + i) *
							                      ng +
							              g] &
								mask;
							word |= z << (i * bits);
						}
						qz[(static_cast<size_t>(e) * ng + g) * rp + rb] =
							static_cast<int32_t>(word);
					}
				}
			}
			out.qzeros.shape = is_3d ? std::vector<uint64_t>{E, ng, rp}
			                         : std::vector<uint64_t>{ng, rp};
			out.qzeros.bytes = encode_i32s(qz);
		}
	}

	if (emit_g_idx) {
		out.g_idx.name = stem + ".g_idx";
		out.g_idx.dtype = "I32";
		out.g_idx.shape = is_3d ? std::vector<uint64_t>{E, K} : std::vector<uint64_t>{K};
		out.g_idx.bytes = encode_i32s(g_vals);
	}

	return out;
}

void push_packed_layer(std::vector<SfTensor> &dst, std::vector<SfTensor> *ref_dst,
                       const std::string &stem, const PackedLayer &pl, uint32_t E, uint32_t R,
                       uint32_t K)
{
	dst.push_back(pl.qweight);
	dst.push_back(pl.scales);
	if (pl.has_qzeros)
		dst.push_back(pl.qzeros);
	if (pl.has_g_idx)
		dst.push_back(pl.g_idx);
	if (ref_dst) {
		std::vector<uint64_t> sh =
			(E > 1u) ? std::vector<uint64_t>{E, R, K} : std::vector<uint64_t>{R, K};
		add_float_tensor(*ref_dst, stem + ".weight", sh, pl.ref_f32, PlaneDtype::F32);
	}
}

void test_cpu_oracle_all_variants_and_slicing()
{
	/* Verify built-in registry guard */
	const QuantCpuOps *ops = find_quant_cpu_ops(WeightFormat::AwqGptq);
	CHECK(ops != nullptr && ops == &awq_gptq_cpu_ops(),
	      "find_quant_cpu_ops(AwqGptq) must return built-in handler");
	CHECK(register_quant_cpu_ops(ops) == -EEXIST,
	      "register_quant_cpu_ops must reject built-in AwqGptq with -EEXIST");

	std::mt19937 rng(424242u);

	struct VariantCase {
		const char *label;
		uint32_t kind;
		uint32_t bits;
		uint32_t gs;
		bool has_qz;
		bool z_plus_1;
		bool has_gidx;
		PlaneDtype sc_dt;
		uint32_t R;
		uint32_t K;
		bool force_z_max;
	};
	const VariantCase cases[] = {
		{"awq_gemm_f16_asym", kAwqGptqKindAwqGemm, 4u, 32u, true, false, false,
	         PlaneDtype::F16, 24u, 64u, false},
		{"awq_gemm_bf16_sym", kAwqGptqKindAwqGemm, 4u, 64u, false, false, false,
	         PlaneDtype::BF16, 16u, 128u, false},
		{"awq_gemv_f16_asym", kAwqGptqKindAwqGemv, 4u, 16u, true, false, false,
	         PlaneDtype::F16, 20u, 128u, false},
		{"awq_gemv_f32_sym", kAwqGptqKindAwqGemv, 4u, 32u, false, false, false,
	         PlaneDtype::F32, 12u, 64u, false},
		{"gptq4_v1_asym_z15to16", kAwqGptqKindGptq, 4u, 32u, true, true, false,
	         PlaneDtype::F16, 24u, 64u, true},
		{"gptq4_v1_desc_act", kAwqGptqKindGptq, 4u, 16u, true, true, true, PlaneDtype::BF16,
	         16u, 64u, false},
		{"gptq4_v2_asym", kAwqGptqKindGptq, 4u, 32u, true, false, false, PlaneDtype::F32,
	         16u, 64u, true},
		{"gptq4_sym_no_qzeros", kAwqGptqKindGptq, 4u, 32u, false, false, true,
	         PlaneDtype::F16, 14u, 64u, false},
		{"gptq8_v1_gs32", kAwqGptqKindGptq, 8u, 32u, true, true, false, PlaneDtype::F16,
	         12u, 64u, true},
		{"gptq8_v2_gs_full", kAwqGptqKindGptq, 8u, 64u, true, false, false,
	         PlaneDtype::BF16, 12u, 64u, false},
		{"gptq8_sym_desc_act", kAwqGptqKindGptq, 8u, 16u, false, false, true,
	         PlaneDtype::F32, 10u, 64u, false},
	};

	for (const VariantCase &vc : cases) {
		PackedLayer pl = build_packed_layer("test", vc.kind, vc.bits, vc.gs, vc.has_qz,
		                                    vc.z_plus_1, vc.has_gidx, vc.has_gidx, vc.sc_dt,
		                                    1u, vc.R, vc.K, rng, vc.force_z_max);
		uint32_t flags = vc.kind;
		if (vc.has_qz)
			flags |= kAwqGptqFlagHasQzeros;
		if (vc.z_plus_1)
			flags |= kAwqGptqFlagZeroPlusOne;
		if (vc.has_gidx)
			flags |= kAwqGptqFlagHasGIdx;

		const PlaneLayout lay = (vc.kind == kAwqGptqKindAwqGemv) ? PlaneLayout::RowMajor
		                                                         : PlaneLayout::OpaqueBlob;
		const uint32_t p0_rb =
			(lay == PlaneLayout::RowMajor)
				? static_cast<uint32_t>(pl.qweight.bytes.size() / vc.R)
				: 0u;
		const uint32_t p1_rb =
			(lay == PlaneLayout::RowMajor)
				? static_cast<uint32_t>(pl.scales.bytes.size() / vc.R)
				: 0u;
		const uint32_t p2_rb =
			(vc.has_qz && lay == PlaneLayout::RowMajor)
				? static_cast<uint32_t>(pl.qzeros.bytes.size() / vc.R)
				: 0u;

		TensorView tv{};
		tv.name = vc.label;
		tv.format = WeightFormat::AwqGptq;
		tv.type = GgmlType::Unknown;
		tv.ndims = 2u;
		tv.dims[0] = vc.K;
		tv.dims[1] = vc.R;
		tv.data = pl.qweight.bytes.data();
		tv.nbytes = pl.qweight.bytes.size();

		WeightBundle &wb = tv.bundle;
		wb.format = WeightFormat::AwqGptq;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = awq_gptq_expected_n_planes(flags);
		wb.bits = vc.bits;
		wb.group_size = vc.gs;
		wb.format_flags = flags;
		wb.format_meta[0] = (vc.kind == kAwqGptqKindAwqGemv) ? 0u : vc.R;
		wb.materialized = true;
		wb.planes[0] = WeightPlane{pl.qweight.bytes.data(),
		                           pl.qweight.bytes.size(),
		                           p0_rb,
		                           pl.qweight.bytes.size(),
		                           PlaneDtype::I32,
		                           lay,
		                           1u,
		                           1u,
		                           0u};
		wb.planes[1] = WeightPlane{pl.scales.bytes.data(),
		                           pl.scales.bytes.size(),
		                           p1_rb,
		                           pl.scales.bytes.size(),
		                           vc.sc_dt,
		                           lay,
		                           1u,
		                           1u,
		                           0u};
		if (vc.has_qz) {
			wb.planes[2] = WeightPlane{pl.qzeros.bytes.data(),
			                           pl.qzeros.bytes.size(),
			                           p2_rb,
			                           pl.qzeros.bytes.size(),
			                           PlaneDtype::I32,
			                           lay,
			                           1u,
			                           1u,
			                           0u};
		}
		if (vc.has_gidx) {
			wb.planes[awq_gptq_g_idx_plane(flags)] = WeightPlane{pl.g_idx.bytes.data(),
			                                                     pl.g_idx.bytes.size(),
			                                                     0u,
			                                                     pl.g_idx.bytes.size(),
			                                                     PlaneDtype::I32,
			                                                     PlaneLayout::InputVec,
			                                                     1u,
			                                                     1u,
			                                                     0u};
		}

		CHECK(validate_weight_matrix(&tv, vc.K, vc.R) == 0, vc.label);

		std::vector<float> x(vc.K);
		std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
		for (float &v : x)
			v = xdist(rng);

		std::vector<float> full_f32;
		CHECK(load_weight_f32(&tv, full_f32) == 0 &&
		              full_f32.size() == static_cast<size_t>(vc.R) * vc.K,
		      "load_weight_f32 AwqGptq");

		std::vector<float> row_out(vc.K, 0.0f);
		for (uint32_t r = 0u; r < vc.R; r++) {
			dequant_weight_row(tv.bundle, r, vc.K, row_out.data());
			double ref_dot = 0.0;
			for (uint32_t k = 0u; k < vc.K; k++) {
				const float ref = pl.ref_f32[static_cast<size_t>(r) * vc.K + k];
				CHECK(row_out[k] == ref, "dequant_weight_row bit-exact");
				CHECK(full_f32[static_cast<size_t>(r) * vc.K + k] == ref,
				      "load_weight_f32 bit-exact");
				ref_dot += static_cast<double>(ref) * static_cast<double>(x[k]);
			}
			const float got_dot = dot_weight_row(tv.bundle, r, x.data(), vc.K);
			const float tol =
				1e-5f * std::max(1.0f, static_cast<float>(std::fabs(ref_dot)));
			CHECK(std::fabs(got_dot - static_cast<float>(ref_dot)) <= tol,
			      "dot_weight_row matches double-precision ref");
		}

		/* Row slicing: identity succeeds for all; partial succeeds for AwqGemv, -ENOTSUP for AwqGemm/Gptq */
		TensorView sub{};
		CHECK(slice_weight_rows(tv, 0u, vc.R, sub) == 0 &&
		              validate_weight_matrix(&sub, vc.K, vc.R) == 0,
		      "identity slice_weight_rows succeeds");
		const int partial_rc = slice_weight_rows(tv, 2u, 4u, sub);
		if (vc.kind == kAwqGptqKindAwqGemv) {
			CHECK(partial_rc == 0 && validate_weight_matrix(&sub, vc.K, 4u) == 0,
			      "AwqGemv partial slice_weight_rows succeeds");
			for (uint32_t r = 0u; r < 4u; r++) {
				dequant_weight_row(sub.bundle, r, vc.K, row_out.data());
				for (uint32_t k = 0u; k < vc.K; k++) {
					CHECK(row_out[k] == pl.ref_f32[static_cast<size_t>(2u + r) *
					                                       vc.K +
					                               k],
					      "AwqGemv sliced row bit-exact");
				}
			}
		} else {
			CHECK(partial_rc == -ENOTSUP,
			      "AwqGemm/Gptq partial slice_weight_rows returns -ENOTSUP");
		}

		/* OOB row_idx safety */
		std::vector<float> oob_out(vc.K, 99.0f);
		dequant_weight_row(tv.bundle, vc.R, vc.K, oob_out.data());
		for (float v : oob_out)
			CHECK(v == 0.0f, "OOB dequant_weight_row zero-fills");
		CHECK(dot_weight_row(tv.bundle, vc.R, x.data(), vc.K) == 0.0f,
		      "OOB dot_weight_row returns 0.0f");

		/* Corrupt format_meta[0] and OOB g_idx rejected by validate_weight_matrix */
		TensorView bad_meta = tv;
		bad_meta.bundle.format_meta[0] =
			(vc.kind == kAwqGptqKindAwqGemv) ? vc.R : (vc.R + 1u);
		CHECK(validate_weight_matrix(&bad_meta, vc.K, vc.R) == -EINVAL,
		      "mismatched format_meta[0] rejected");

		/* For RowMajor AwqGemv, verify format-agnostic row slicing (leaving format_meta untouched) validates cleanly */
		if (vc.kind == kAwqGptqKindAwqGemv) {
			WeightBundle agnostic = tv.bundle;
			for (uint32_t p = 0u; p < agnostic.n_planes; p++) {
				size_t off = 0u, len = 0u;
				CHECK(weight_plane_row_slice_span(tv.bundle.planes[p], vc.R, 2u, 4u,
				                                  off, len) == 0,
				      "weight_plane_row_slice_span AwqGemv");
				agnostic.planes[p].data = tv.bundle.planes[p].data + off;
				agnostic.planes[p].nbytes = len;
			}
			CHECK(awq_gptq_validate_bundle(agnostic, vc.K, 4u, false, 1u) == 0,
			      "format-agnostic AwqGemv row slice validates cleanly with "
			      "format_meta[0]==0");
		}

		if (vc.has_gidx) {
			std::vector<uint8_t> bad_gi = pl.g_idx.bytes;
			int32_t oob = static_cast<int32_t>(vc.K / vc.gs);
			std::memcpy(bad_gi.data(), &oob, 4u);
			TensorView bad_tv = tv;
			bad_tv.bundle.planes[awq_gptq_g_idx_plane(flags)].data = bad_gi.data();
			CHECK(validate_weight_matrix(&bad_tv, vc.K, vc.R) == -EINVAL,
			      "OOB g_idx (>= ng) rejected");
			oob = -1;
			std::memcpy(bad_gi.data(), &oob, 4u);
			CHECK(validate_weight_matrix(&bad_tv, vc.K, vc.R) == -EINVAL,
			      "negative g_idx (< 0) rejected");
		}
	}

	std::printf("[PASS] awq_gptq_cpu_oracle_all_variants_and_slicing\n");
}

void run_dense_e2e_parity(const std::string &tag, const JsonValue &qcfg,
                          bool use_standalone_quantize_config, uint32_t kind, uint32_t bits,
                          uint32_t gs, bool has_qzeros, bool zero_plus_one, bool emit_g_idx,
                          bool permute_g_idx, PlaneDtype scale_dt)
{
	const uint32_t V = 64u, D = 64u, FF = 64u, NH = 4u, NKV = 2u, HD = 16u, L = 2u;
	TempDir td_q("e2e_" + tag);
	TempDir td_ref("e2e_ref_" + tag);
	std::mt19937 rng(20261214u + kind * 100u + bits * 10u + (permute_g_idx ? 1u : 0u));

	auto make_base_cfg = [&]() {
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
		return cfg;
	};

	JsonValue cfg_q = make_base_cfg();
	if (use_standalone_quantize_config) {
		write_text(td_q.path / "config.json", json_stringify(cfg_q));
		write_text(td_q.path / "quantize_config.json", json_stringify(qcfg));
	} else {
		cfg_q["quantization_config"] = qcfg;
		write_text(td_q.path / "config.json", json_stringify(cfg_q));
	}
	write_text(td_ref.path / "config.json", json_stringify(make_base_cfg()));

	std::vector<SfTensor> q_ts, ref_ts;
	auto add_shared = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                      const std::vector<float> &vals) {
		add_float_tensor(q_ts, name, shape, vals, PlaneDtype::BF16);
		add_float_tensor(ref_ts, name, shape, vals, PlaneDtype::BF16);
	};

	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb_vals(V * D), head_vals(V * D);
	for (float &v : emb_vals)
		v = edist(rng);
	for (float &v : head_vals)
		v = edist(rng);
	add_shared("model.embed_tokens.weight", {V, D}, emb_vals);
	add_shared("model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared("lm_head.weight", {V, D}, head_vals);

	for (uint32_t l = 0u; l < L; l++) {
		std::string p = "model.layers." + std::to_string(l) + ".";
		add_shared(p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_shared(p + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_shared(p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_shared(p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));

		auto emit_proj = [&](const std::string &sub, uint32_t R, uint32_t K) {
			PackedLayer pl = build_packed_layer(p + sub, kind, bits, gs, has_qzeros,
			                                    zero_plus_one, emit_g_idx,
			                                    permute_g_idx, scale_dt, 1u, R, K, rng,
			                                    /*force_z_raw_max=*/(l == 0u));
			push_packed_layer(q_ts, &ref_ts, p + sub, pl, 1u, R, K);
		};
		emit_proj("self_attn.q_proj", NH * HD, D);
		emit_proj("self_attn.k_proj", NKV * HD, D);
		emit_proj("self_attn.v_proj", NKV * HD, D);
		emit_proj("self_attn.o_proj", D, NH * HD);
		emit_proj("mlp.gate_proj", FF, D);
		emit_proj("mlp.up_proj", FF, D);
		emit_proj("mlp.down_proj", D, FF);
	}

	write_safetensors_file(td_q.path / "model.safetensors", q_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_q, s_ref;
	std::string err;
	CHECK(open_model_store(td_q.path.string(), s_q, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	const TensorView *tv_q0 = s_q->find_tensor("blk.0.attn_q.weight");
	CHECK(tv_q0 != nullptr && tv_q0->format == WeightFormat::AwqGptq,
	      "loaded quantized projection must have WeightFormat::AwqGptq");

	/* Verify sequential g_idx auto-elision */
	if (emit_g_idx && !permute_g_idx) {
		CHECK(!awq_gptq_has_g_idx(tv_q0->bundle.format_flags),
		      "sequential g_idx must be auto-elided");
	}
	if (emit_g_idx && permute_g_idx && (D / gs) > 1u) {
		CHECK(awq_gptq_has_g_idx(tv_q0->bundle.format_flags),
		      "non-sequential g_idx must set kAwqGptqFlagHasGIdx");
	}

	/* Verify fail-fast -ENOTSUP in materialize_tensor() before reserving scratch */
	{
		std::vector<uint8_t> scratch;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		std::string merr;
		CHECK(s_q->materialize_tensor(*tv_q0, scratch, &ptr, &nb, &merr) == -ENOTSUP,
		      "materialize_tensor on AwqGptq must return -ENOTSUP");
		CHECK(scratch.capacity() == 0u,
		      "materialize_tensor must not reserve scratch on -ENOTSUP");
	}

	/* Verify zero-copy materialize_bundle() */
	{
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(s_q->materialize_bundle(*tv_q0, psc, wb, &err) == 0, err.c_str());
		CHECK(psc.empty() && wb.planes[0].data == tv_q0->bundle.planes[0].data,
		      "2D AwqGptq materialize_bundle must be zero-copy");
	}

	ModelConfig cfg_m, cfg_r;
	CHECK(s_q->parse_model_config(cfg_m, &err) == 0, err.c_str());
	CHECK(s_ref->parse_model_config(cfg_r, &err) == 0, err.c_str());

	auto cpu_q = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_q->load_model(*s_q, cfg_m, 0u, L, true, true) == 0, "cpu_q load");
	CHECK(cpu_ref->load_model(*s_ref, cfg_r, 0u, L, true, true) == 0, "cpu_ref load");
	CHECK(cpu_q->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state");

	const int32_t prefill[4] = {1, 5, 19, 41};
	std::vector<float> lq(V, 0.0f), lr(V, 0.0f);
	CHECK(cpu_q->embed_tokens(prefill, 4u) == 0 && cpu_q->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_q->final_norm_and_lm_head(4u, true, lq.data()) == 0,
	      "cpu_q prefill");
	CHECK(cpu_ref->embed_tokens(prefill, 4u) == 0 &&
	              cpu_ref->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(4u, true, lr.data()) == 0,
	      "cpu_ref prefill");

	float max_p = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(lq[i]) && std::isfinite(lr[i]), "prefill logits finite");
		max_p = std::max(max_p, std::fabs(lq[i] - lr[i]));
	}
	CHECK(max_p < 1e-4f, "prefill logit diff < 1e-4");

	const int32_t dec = 7;
	CHECK(cpu_q->embed_tokens(&dec, 1u) == 0 && cpu_q->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_q->final_norm_and_lm_head(1u, true, lq.data()) == 0,
	      "cpu_q decode");
	CHECK(cpu_ref->embed_tokens(&dec, 1u) == 0 &&
	              cpu_ref->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(1u, true, lr.data()) == 0,
	      "cpu_ref decode");

	float max_d = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(lq[i]) && std::isfinite(lr[i]), "decode logits finite");
		max_d = std::max(max_d, std::fabs(lq[i] - lr[i]));
	}
	CHECK(max_d < 1e-4f, "decode logit diff < 1e-4");

	std::printf("[PASS] e2e_%s (prefill=%.2e, decode=%.2e)\n", tag.c_str(), max_p, max_d);
}

void test_dense_e2e_all_modes()
{
	/* 1. AWQ GEMM (4-bit, F16 scales, asymmetric qzeros) */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "awq";
		q["bits"] = 4;
		q["group_size"] = 32;
		q["zero_point"] = true;
		q["version"] = "gemm";
		run_dense_e2e_parity("awq_gemm", q, false, kAwqGptqKindAwqGemm, 4u, 32u, true,
		                     false, false, false, PlaneDtype::F16);
	}
	/* 2. AWQ GEMV (4-bit, BF16 scales, group_size=8 so ng=8 divisible by 8) */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "awq";
		q["bits"] = 4;
		q["group_size"] = 8;
		q["zero_point"] = true;
		q["version"] = "gemv";
		run_dense_e2e_parity("awq_gemv", q, false, kAwqGptqKindAwqGemv, 4u, 8u, true, false,
		                     false, false, PlaneDtype::BF16);
	}
	/* 3. GPTQ 4-bit v1, desc_act=true (permuted g_idx), standalone legacy quantize_config.json without quant_method */
	{
		JsonValue q = JsonValue::make_object();
		q["bits"] = 4;
		q["group_size"] = 16;
		q["sym"] = false;
		q["desc_act"] = true;
		q["checkpoint_format"] = "gptq";
		run_dense_e2e_parity("gptq4_v1_desc_act_standalone", q, true, kAwqGptqKindGptq, 4u,
		                     16u, true, true, true, true, PlaneDtype::F16);
	}
	/* 4. GPTQ 4-bit v1 with sequential g_idx -> auto-elided */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "gptq";
		q["bits"] = 4;
		q["group_size"] = 32;
		q["sym"] = false;
		q["desc_act"] = false;
		q["checkpoint_format"] = "gptq";
		run_dense_e2e_parity("gptq4_v1_seq_gidx_elided", q, false, kAwqGptqKindGptq, 4u,
		                     32u, true, true, true, false, PlaneDtype::F16);
	}
	/* 5. GPTQ 8-bit gptq_v2, group_size=-1 (full-row), symmetric without qzeros */
	{
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "gptq";
		q["bits"] = 8;
		q["group_size"] = -1;
		q["sym"] = true;
		q["desc_act"] = false;
		q["checkpoint_format"] = "gptq_v2";
		run_dense_e2e_parity("gptq8_v2_sym_gs_neg1", q, false, kAwqGptqKindGptq, 8u, 64u,
		                     false, false, false, false, PlaneDtype::F32);
	}
}

void test_moe_3d_and_stacked_experts()
{
	/* Test both native 3D switch_mlp experts and per-expert experts.{e}.* StackedExperts
	 * (including mixed sequential-elided + permuted g_idx across experts) end-to-end on CPU. */
	const uint32_t V = 32u, D = 64u, FF = 32u, E = 3u, NH = 4u, NKV = 2u, HD = 16u;
	std::mt19937 rng(991122u);

	TempDir td_q("moe_stacked_gptq");
	TempDir td_ref("moe_stacked_ref");

	auto make_cfg = [&](bool with_gptq) {
		JsonValue c = JsonValue::make_object();
		c["model_type"] = "qwen3_moe";
		c["vocab_size"] = static_cast<int64_t>(V);
		c["num_hidden_layers"] = 1;
		c["hidden_size"] = static_cast<int64_t>(D);
		c["intermediate_size"] = static_cast<int64_t>(FF);
		c["moe_intermediate_size"] = static_cast<int64_t>(FF);
		c["num_experts"] = static_cast<int64_t>(E);
		c["num_experts_per_tok"] = 2;
		c["num_attention_heads"] = static_cast<int64_t>(NH);
		c["num_key_value_heads"] = static_cast<int64_t>(NKV);
		c["head_dim"] = static_cast<int64_t>(HD);
		c["rms_norm_eps"] = 1e-6;
		c["rope_theta"] = 10000.0;
		c["tie_word_embeddings"] = false;
		if (with_gptq) {
			JsonValue q = JsonValue::make_object();
			q["quant_method"] = "gptq";
			q["bits"] = 4;
			q["group_size"] = 16;
			q["sym"] = false;
			q["desc_act"] = true;
			q["checkpoint_format"] = "gptq_v2";
			c["quantization_config"] = std::move(q);
		}
		return json_stringify(c);
	};

	write_text(td_q.path / "config.json", make_cfg(true));
	write_text(td_ref.path / "config.json", make_cfg(false));

	std::vector<SfTensor> q_ts, ref_ts;
	auto add_shared = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                      const std::vector<float> &vals) {
		add_float_tensor(q_ts, name, shape, vals, PlaneDtype::BF16);
		add_float_tensor(ref_ts, name, shape, vals, PlaneDtype::BF16);
	};

	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb(V * D), head(V * D), router(E * D);
	for (float &v : emb)
		v = edist(rng);
	for (float &v : head)
		v = edist(rng);
	for (float &v : router)
		v = edist(rng);
	add_shared("model.embed_tokens.weight", {V, D}, emb);
	add_shared("model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared("lm_head.weight", {V, D}, head);
	add_shared("model.layers.0.input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_shared("model.layers.0.post_attention_layernorm.weight", {D},
	           std::vector<float>(D, 1.0f));
	add_shared("model.layers.0.self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_shared("model.layers.0.self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_shared("model.layers.0.mlp.gate.weight", {E, D}, router);

	auto emit2d = [&](const std::string &stem, uint32_t R, uint32_t K, bool perm) {
		PackedLayer pl = build_packed_layer(stem, kAwqGptqKindGptq, 4u, 16u, true, false,
		                                    true, perm, PlaneDtype::F16, 1u, R, K, rng);
		push_packed_layer(q_ts, &ref_ts, stem, pl, 1u, R, K);
	};
	emit2d("model.layers.0.self_attn.q_proj", NH * HD, D, true);
	emit2d("model.layers.0.self_attn.k_proj", NKV * HD, D, false);
	emit2d("model.layers.0.self_attn.v_proj", NKV * HD, D, true);
	emit2d("model.layers.0.self_attn.o_proj", D, NH * HD, false);

	/* Per-expert experts.{e}.* with expert 0 sequential (elided) and experts 1..2 permuted */
	for (uint32_t e = 0u; e < E; e++) {
		const std::string ep = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
		const bool perm = (e > 0u);
		emit2d(ep + "gate_proj", FF, D, perm);
		emit2d(ep + "up_proj", FF, D, perm);
		emit2d(ep + "down_proj", D, FF, perm);
	}

	write_safetensors_file(td_q.path / "model.safetensors", q_ts);
	write_safetensors_file(td_ref.path / "model.safetensors", ref_ts);

	std::unique_ptr<ModelStore> s_q, s_ref;
	std::string err;
	CHECK(open_model_store(td_q.path.string(), s_q, &err) == 0, err.c_str());
	CHECK(open_model_store(td_ref.path.string(), s_ref, &err) == 0, err.c_str());

	const TensorView *tv_gexp = s_q->find_tensor("blk.0.ffn_gate_exps.weight");
	CHECK(tv_gexp != nullptr && tv_gexp->ndims == 3u && tv_gexp->dims[2] == E &&
	              tv_gexp->format == WeightFormat::AwqGptq &&
	              awq_gptq_has_g_idx(tv_gexp->bundle.format_flags),
	      "stacked experts must preserve g_idx across mixed sequential/permuted experts");

	ModelConfig cfg_m, cfg_r;
	CHECK(s_q->parse_model_config(cfg_m, &err) == 0 &&
	              s_ref->parse_model_config(cfg_r, &err) == 0,
	      "parse moe config");

	auto cpu_q = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_q->load_model(*s_q, cfg_m, 0u, 1u, true, true) == 0, "cpu_q load moe");
	CHECK(cpu_ref->load_model(*s_ref, cfg_r, 0u, 1u, true, true) == 0, "cpu_ref load moe");
	CHECK(cpu_q->alloc_state(16u) == 0 && cpu_ref->alloc_state(16u) == 0, "alloc moe");

	const int32_t toks[3] = {1, 8, 15};
	std::vector<float> lq(V, 0.0f), lr(V, 0.0f);
	CHECK(cpu_q->embed_tokens(toks, 3u) == 0 && cpu_q->run_layer_range(0u, 1u, 0u, 3u) == 0 &&
	              cpu_q->final_norm_and_lm_head(3u, true, lq.data()) == 0,
	      "cpu_q moe prefill");
	CHECK(cpu_ref->embed_tokens(toks, 3u) == 0 &&
	              cpu_ref->run_layer_range(0u, 1u, 0u, 3u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(3u, true, lr.data()) == 0,
	      "cpu_ref moe prefill");

	float max_diff = 0.0f;
	for (uint32_t i = 0u; i < V; i++)
		max_diff = std::max(max_diff, std::fabs(lq[i] - lr[i]));
	CHECK(max_diff < 1e-4f, "stacked MoE GPTQ prefill parity < 1e-4");

	/* Native 3D AWQ GEMM switch_mlp tensor validation & slicing */
	{
		TempDir td3("moe_3d_awq");
		JsonValue c = JsonValue::make_object();
		c["model_type"] = "qwen3_moe";
		c["vocab_size"] = 32;
		c["num_hidden_layers"] = 1;
		c["hidden_size"] = 64;
		c["intermediate_size"] = 32;
		c["moe_intermediate_size"] = 32;
		c["num_experts"] = 2;
		c["num_experts_per_tok"] = 1;
		c["num_attention_heads"] = 4;
		c["num_key_value_heads"] = 2;
		c["head_dim"] = 16;
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "awq";
		q["bits"] = 4;
		q["group_size"] = 32;
		q["zero_point"] = true;
		q["version"] = "gemm";
		c["quantization_config"] = std::move(q);
		write_text(td3.path / "config.json", json_stringify(c));

		std::vector<SfTensor> ts;
		PackedLayer pl3 = build_packed_layer(
			"model.layers.0.mlp.switch_mlp.gate_proj", kAwqGptqKindAwqGemm, 4u, 32u,
			true, false, false, false, PlaneDtype::F16, 2u, 32u, 64u, rng);
		push_packed_layer(ts, nullptr, "model.layers.0.mlp.switch_mlp.gate_proj", pl3, 2u,
		                  32u, 64u);
		write_safetensors_file(td3.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> s3;
		CHECK(open_model_store(td3.path.string(), s3, &err) == 0, err.c_str());
		const TensorView *tv3 = s3->find_tensor("blk.0.ffn_gate_exps.weight");
		CHECK(tv3 != nullptr && validate_weight_expert(tv3, 64u, 32u, 2u) == 0,
		      "native 3D AWQ GEMM expert valid");
		TensorView e1{};
		CHECK(slice_weight_expert_2d(*tv3, 1u, 0u, 0u, e1) == 0 &&
		              validate_weight_matrix(&e1, 64u, 32u) == 0,
		      "slice_weight_expert_2d on native 3D AWQ GEMM");
		std::vector<float> dq(64u, 0.0f);
		dequant_weight_row(e1.bundle, 7u, 64u, dq.data());
		for (uint32_t k = 0u; k < 64u; k++) {
			CHECK(dq[k] == pl3.ref_f32[(1u * 32u + 7u) * 64u + k],
			      "expert 1 sliced row bit-exact");
		}
	}

	std::printf("[PASS] moe_3d_and_stacked_experts (diff=%.2e)\n", max_diff);
}

void test_negative_cases()
{
	std::mt19937 rng(7777u);
	std::vector<SfTensor> min_bf16;
	add_float_tensor(min_bf16, "model.norm.weight", {64u}, std::vector<float>(64u, 1.0f),
	                 PlaneDtype::BF16);

	auto check_open_rc = [](const std::string &tag, const std::string &cfg_json,
	                        const std::vector<SfTensor> &ts, int expected_rc) {
		TempDir td("neg_" + tag);
		write_text(td.path / "config.json", cfg_json);
		write_safetensors_file(td.path / "model.safetensors", ts);
		std::unique_ptr<ModelStore> st;
		std::string err;
		const int rc = open_model_store(td.path.string(), st, &err);
		if (rc != expected_rc) {
			std::fprintf(stderr, "FAIL [%s]: expected rc=%d, got rc=%d (err=%s)\n",
			             tag.c_str(), expected_rc, rc, err.c_str());
			g_fails++;
		}
	};

	const std::string base_prefix =
		R"({"model_type":"qwen3","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"quantization_config":)";

	/* 1. Unsupported AWQ version "marlin" -> -ENOTSUP */
	check_open_rc(
		"awq_marlin",
		base_prefix +
			R"({"quant_method":"awq","bits":4,"group_size":32,"version":"marlin"}})",
		min_bf16, -ENOTSUP);

	/* 2. Unsupported GPTQ bits=3 -> -ENOTSUP */
	check_open_rc("gptq_bits3",
	              base_prefix + R"({"quant_method":"gptq","bits":3,"group_size":32}})",
	              min_bf16, -ENOTSUP);

	/* 3. Unsupported GPTQ checkpoint_format="marlin" and is_marlin_format=true -> -ENOTSUP */
	check_open_rc(
		"gptq_marlin_fmt",
		base_prefix +
			R"({"quant_method":"gptq","bits":4,"group_size":32,"checkpoint_format":"marlin"}})",
		min_bf16, -ENOTSUP);
	check_open_rc(
		"gptq_is_marlin",
		base_prefix +
			R"({"quant_method":"gptq","bits":4,"group_size":32,"is_marlin_format":true}})",
		min_bf16, -ENOTSUP);

	/* 4. OOB g_idx at load time -> -EINVAL */
	{
		std::vector<SfTensor> ts = min_bf16;
		PackedLayer pl = build_packed_layer("model.layers.0.self_attn.q_proj",
		                                    kAwqGptqKindGptq, 4u, 32u, true, true, true,
		                                    true, PlaneDtype::F16, 1u, 64u, 64u, rng);
		int32_t bad = 2; /* ng = 64/32 = 2, valid [0, 1] */
		std::memcpy(pl.g_idx.bytes.data(), &bad, 4u);
		push_packed_layer(ts, nullptr, "model.layers.0.self_attn.q_proj", pl, 1u, 64u, 64u);
		check_open_rc(
			"gptq_oob_gidx",
			base_prefix +
				R"({"quant_method":"gptq","bits":4,"group_size":32,"desc_act":true}})",
			ts, -EINVAL);
	}

	/* 5. Orphan .scales without .qweight -> -EINVAL */
	{
		std::vector<SfTensor> ts = min_bf16;
		add_float_tensor(ts, "model.layers.0.self_attn.q_proj.scales", {2u, 64u},
		                 std::vector<float>(128u, 0.01f), PlaneDtype::F16);
		check_open_rc(
			"orphan_scales",
			base_prefix +
				R"({"quant_method":"awq","bits":4,"group_size":32,"version":"gemm"}})",
			ts, -EINVAL);
	}

	/* 6. .g_idx present in AWQ checkpoint -> -EINVAL */
	{
		std::vector<SfTensor> ts = min_bf16;
		PackedLayer pl = build_packed_layer("model.layers.0.self_attn.q_proj",
		                                    kAwqGptqKindAwqGemm, 4u, 32u, true, false, true,
		                                    false, PlaneDtype::F16, 1u, 64u, 64u, rng);
		push_packed_layer(ts, nullptr, "model.layers.0.self_attn.q_proj", pl, 1u, 64u, 64u);
		check_open_rc(
			"awq_with_gidx",
			base_prefix +
				R"({"quant_method":"awq","bits":4,"group_size":32,"version":"gemm"}})",
			ts, -EINVAL);
	}

	/* 7. Missing required .qzeros for asymmetric checkpoint -> -EINVAL */
	{
		std::vector<SfTensor> ts = min_bf16;
		PackedLayer pl = build_packed_layer("model.layers.0.self_attn.q_proj",
		                                    kAwqGptqKindGptq, 4u, 32u, false, false, false,
		                                    false, PlaneDtype::F16, 1u, 64u, 64u, rng);
		push_packed_layer(ts, nullptr, "model.layers.0.self_attn.q_proj", pl, 1u, 64u, 64u);
		check_open_rc(
			"missing_qzeros_asym",
			base_prefix +
				R"({"quant_method":"gptq","bits":4,"group_size":32,"sym":false}})",
			ts, -EINVAL);
	}

	/* 8. Missing .g_idx when desc_act=true and ng > 1 -> -EINVAL */
	{
		std::vector<SfTensor> ts = min_bf16;
		PackedLayer pl = build_packed_layer("model.layers.0.self_attn.q_proj",
		                                    kAwqGptqKindGptq, 4u, 32u, true, true, false,
		                                    false, PlaneDtype::F16, 1u, 64u, 64u, rng);
		push_packed_layer(ts, nullptr, "model.layers.0.self_attn.q_proj", pl, 1u, 64u, 64u);
		check_open_rc(
			"missing_gidx_desc_act",
			base_prefix +
				R"({"quant_method":"gptq","bits":4,"group_size":32,"desc_act":true}})",
			ts, -EINVAL);
	}

	/* 9. Ambiguous .qweight + .weight on same stem -> -EINVAL */
	{
		std::vector<SfTensor> ts = min_bf16;
		PackedLayer pl = build_packed_layer(
			"model.layers.0.self_attn.q_proj", kAwqGptqKindAwqGemm, 4u, 32u, true,
			false, false, false, PlaneDtype::F16, 1u, 64u, 64u, rng);
		push_packed_layer(ts, nullptr, "model.layers.0.self_attn.q_proj", pl, 1u, 64u, 64u);
		add_float_tensor(ts, "model.layers.0.self_attn.q_proj.weight", {64u, 64u},
		                 std::vector<float>(64u * 64u, 0.0f), PlaneDtype::F16);
		check_open_rc(
			"ambiguous_qweight_and_weight",
			base_prefix +
				R"({"quant_method":"awq","bits":4,"group_size":32,"version":"gemm"}})",
			ts, -EINVAL);
	}

	std::printf("[PASS] awq_gptq_negative_cases\n");
}

void test_reconciliation_and_edge_cases()
{
	/* 1. hf_reconcile_model_config: tied embeddings inferred when lm_head.weight absent,
	 *    has_qk_norm inferred from attn_q_norm.weight, parse_vision_config == -ENOTSUP when
	 *    no vision weights, for_each_tensor(nullptr) safe no-op, and eidx > INT32_MAX ignored. */
	{
		TempDir td("reconcile");
		write_text(
			td.path / "config.json",
			R"({"model_type":"llama","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"version":"gemm"}})");
		std::vector<SfTensor> ts;
		add_float_tensor(ts, "model.embed_tokens.weight", {32u, 64u},
		                 std::vector<float>(32u * 64u, 0.1f), PlaneDtype::BF16);
		add_float_tensor(ts, "model.norm.weight", {64u}, std::vector<float>(64u, 1.0f),
		                 PlaneDtype::BF16);
		add_float_tensor(ts, "model.layers.0.self_attn.q_norm.weight", {16u},
		                 std::vector<float>(16u, 1.0f), PlaneDtype::BF16);
		/* Expert index > INT32_MAX must not wrap negative and masquerade as blk.0.ffn_gate_up_exps.weight */
		add_float_tensor(ts, "model.layers.0.mlp.experts.2147483648.gate_up_proj.weight",
		                 {32u, 64u}, std::vector<float>(32u * 64u, 0.0f), PlaneDtype::BF16);
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> st;
		std::string err;
		CHECK(open_model_store(td.path.string(), st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.tied_embeddings, "hf_reconcile_model_config must infer tied_embeddings");
		CHECK(cfg.has_qk_norm, "hf_reconcile_model_config must infer has_qk_norm");
		CHECK(st->find_tensor("blk.0.ffn_gate_up_exps.weight") == nullptr,
		      "expert index > INT32_MAX must not register as 3D canonical tensor");
		st->for_each_tensor(nullptr);
		VisionConfig vcfg{};
		CHECK(st->parse_vision_config(vcfg, &err) == -ENOTSUP,
		      "parse_vision_config without vision weights must return -ENOTSUP");
	}

	/* 2. Case 2 transforms: accept [C, K, 1] and [C, K] ssm_conv1d, reject non-float I32 ssm_a / conv1d */
	{
		const std::string q35_cfg =
			R"({"model_type":"qwen3_5","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"linear_conv_kernel_dim":4,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":16,"linear_value_head_dim":16,"quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"version":"gemm"}})";
		for (const std::vector<uint64_t> &sh :
		     std::vector<std::vector<uint64_t>>{{96u, 4u, 1u}, {96u, 4u}, {96u, 1u, 4u}}) {
			TempDir td("conv1d_ok");
			write_text(td.path / "config.json", q35_cfg);
			std::vector<SfTensor> ts;
			add_float_tensor(ts, "model.layers.0.linear_attn.conv1d.weight", sh,
			                 std::vector<float>(96u * 4u, 0.25f), PlaneDtype::BF16);
			write_safetensors_file(td.path / "model.safetensors", ts);
			std::unique_ptr<ModelStore> st;
			std::string err;
			CHECK(open_model_store(td.path.string(), st, &err) == 0, err.c_str());
			const TensorView *tv = st->find_tensor("blk.0.ssm_conv1d.weight");
			CHECK(tv != nullptr && tv->ndims == 2u && tv->dims[0] == 4u &&
			              tv->dims[1] == 96u,
			      "ssm_conv1d accepts [C,K,1], [C,K], and [C,1,K]");
		}

		/* Non-float Case 2 dtype rejected with -EINVAL */
		{
			TempDir td("conv1d_bad_dtype");
			write_text(td.path / "config.json", q35_cfg);
			SfTensor bad{"model.layers.0.linear_attn.A_log",
			             "I32",
			             {2u},
			             encode_i32s({1, 2})};
			write_safetensors_file(td.path / "model.safetensors", {bad});
			std::unique_ptr<ModelStore> st;
			std::string err;
			CHECK(open_model_store(td.path.string(), st, &err) == -EINVAL,
			      "non-float ssm_a dtype must return -EINVAL");
		}
	}

	/* 3. Unquantized per-expert StackedExperts must carry a valid 1-plane WeightBundle */
	{
		TempDir td("unquant_stacked_exps");
		write_text(
			td.path / "config.json",
			R"({"model_type":"qwen3_moe","vocab_size":32,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":32,"moe_intermediate_size":32,"num_experts":2,"num_experts_per_tok":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"version":"gemm"}})");
		std::vector<SfTensor> ts;
		add_float_tensor(ts, "model.layers.0.mlp.experts.0.gate_proj.weight", {32u, 64u},
		                 std::vector<float>(32u * 64u, 0.5f), PlaneDtype::BF16);
		add_float_tensor(ts, "model.layers.0.mlp.experts.1.gate_proj.weight", {32u, 64u},
		                 std::vector<float>(32u * 64u, -0.5f), PlaneDtype::BF16);
		write_safetensors_file(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> st;
		std::string err;
		CHECK(open_model_store(td.path.string(), st, &err) == 0, err.c_str());
		const TensorView *tv = st->find_tensor("blk.0.ffn_gate_exps.weight");
		CHECK(tv != nullptr && tv->format == WeightFormat::GgmlBlock &&
		              tv->bundle.n_planes == 1u &&
		              validate_weight_expert(tv, 64u, 32u, 2u) == 0,
		      "unquantized StackedExperts must expose valid 1-plane bundle");
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(st->materialize_bundle(*tv, psc, wb, &err) == 0 && wb.materialized &&
		              wb.n_planes == 1u && wb.planes[0].nbytes == 2u * 32u * 64u * 2u,
		      "unquantized StackedExperts materialize_bundle must succeed");
	}

	std::printf("[PASS] awq_gptq_reconciliation_and_edge_cases\n");
}

} /* namespace */

int main()
{
	test_cpu_oracle_all_variants_and_slicing();
	test_dense_e2e_all_modes();
	test_moe_3d_and_stacked_experts();
	test_negative_cases();
	test_reconciliation_and_edge_cases();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_awq_gptq: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_awq_gptq: ALL TESTS PASSED\n");
	return 0;
}
