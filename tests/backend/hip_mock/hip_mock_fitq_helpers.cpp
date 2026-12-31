#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip_mock/hip_mock_wmma_helpers.h"
#include "backend/hip_mock/hip_mock_graph_helpers.h"
#include "base/artifact_paths.h"
#include "base/json.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include "backend/hip_mock/hip_mock_fitq_helpers.h"

namespace cinder::hip_mock_test
{

int fitq_mock_get_fn(void *ctx, const char *name, hipFunction_t &out)
{
	auto *l = static_cast<FitqMockLoader *>(ctx);
	if (l->fail_at >= 0 && static_cast<int>(l->names.size()) == l->fail_at)
		return -ENOENT;
	l->names.emplace_back(name);
	out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(l->names.size()));
	return 0;
}

int fitq_fake_alloc_upload(void *raw, const void *src, size_t nbytes, void *&out_dev)
{
	auto *c = static_cast<FitqFakeDevCtx *>(raw);
	if (c->fail_alloc || !src || nbytes == 0u)
		return -ENOMEM;
	c->allocs++;
	out_dev = reinterpret_cast<void *>(
		static_cast<uintptr_t>(0xD00000u + static_cast<uintptr_t>(c->allocs) * 0x1000u));
	return 0;
}

int fitq_fake_alloc_dev(void *raw, size_t nbytes, void *&out_dev)
{
	auto *c = static_cast<FitqFakeDevCtx *>(raw);
	if (c->fail_alloc || nbytes == 0u)
		return -ENOMEM;
	c->allocs++;
	c->dev_allocs++;
	out_dev = reinterpret_cast<void *>(
		static_cast<uintptr_t>(0xE00000u + static_cast<uintptr_t>(c->allocs) * 0x1000u));
	return 0;
}

void fitq_fake_free_dev(void *raw, void *ptr)
{
	auto *c = static_cast<FitqFakeDevCtx *>(raw);
	if (ptr)
		c->frees++;
}

int fitq_capture_launch(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
                        unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared_bytes, void **params)
{
	auto &cap = *static_cast<FitqCapture *>(ctx);
	const uintptr_t h = reinterpret_cast<uintptr_t>(fn);
	const std::string name = (cap.loader && h >= 1u && h <= cap.loader->names.size())
	                                 ? cap.loader->names[h - 1u]
	                                 : std::string("<unknown>");
	if (!cap.fail_name.empty() && name == cap.fail_name)
		return -EIO;
	const char *sig = "";
	if (name == "fitq_rotate_in")
		sig = "pppuuuu";
	else if (name == "fitq_rotate_out")
		sig = "pppuuuuu";
	else if (name == "embed_lookup_fitq_int8row")
		sig = "ppppuuuuu";
	else if (name == "embed_lookup_fitq_packedrow")
		sig = "ppppuuuuuuu";
	else if (name == "matmul_fitq_gemv")
		sig = "pppppuuuuuuuuuu";
	else if (name == "matmul_fitq_wmma")
		sig = "pppppuuuuuuuuuu";
	else if (name == "fitq_rotate_in_moe")
		sig = "pppppqq"
		      "uuuuuuuuuu";
	else if (name == "moe_gate_up_gemv_fitq")
		sig = "pppppppqqqq"
		      "uuuuuuuuuuuuuuuuuu";
	else if (name == "moe_gate_up_swiglu_fitq")
		sig = "pppppppqqqq"
		      "uuuuuuuuu";
	else if (name == "moe_down_gemv_fitq")
		sig = "pppppqq"
		      "uuuuuuuuuuuu";
	else if (name == "moe_down_weighted_reduce_fitq")
		sig = "ppppppqq"
		      "uuuuuuu";
	else if (name == "fitq_rotate_in_grouped")
		sig = "ppppppqq"
		      "uuuu";
	else if (name == "moe_grouped_gate_up_fitq_wmma")
		sig = "pppppppppqqqq"
		      "uuuuuuuuuuuu";
	else if (name == "moe_grouped_gate_up_swiglu_epilogue_fitq")
		sig = "ppppppppqqqq"
		      "uuuu";
	else if (name == "moe_grouped_down_fitq_wmma")
		sig = "ppppppqq"
		      "uuuuuu";
	else if (name == "fitq_rotate_out_grouped")
		sig = "pppppqq"
		      "uu";
	else if (name == "moe_grouped_down_fitq_wmma_acc_i32")
		sig = "pppppppppp"
		      "qq"
		      "uuuuuuu";
	else if (name == "matmul_fitq_wmma_a8")
		sig = "pppppuuuuuuuuuu";
	else if (name == "moe_grouped_gate_up_fitq_wmma_a8")
		sig = "pppppppppqqqq"
		      "uuuuuuuuuuuu";
	else if (name == "moe_grouped_down_fitq_wmma_a8")
		sig = "ppppppqq"
		      "uuuuuu";

	FitqLaunchRec rec;
	rec.name = name;
	rec.gx = gx;
	rec.gy = gy;
	rec.gz = gz;
	rec.bx = bx;
	rec.by = by;
	rec.bz = bz;
	rec.shared = shared_bytes;
	for (size_t i = 0u; sig[i] != '\0'; i++) {
		if (sig[i] == 'p')
			rec.args.push_back(reinterpret_cast<uintptr_t>(
				*static_cast<void *const *>(params[i])));
		else if (sig[i] == 'u')
			rec.args.push_back(*static_cast<const uint32_t *>(params[i]));
		else
			rec.args.push_back(*static_cast<const uint64_t *>(params[i]));
	}
	cap.launches.push_back(std::move(rec));
	return 0;
}

void *fitq_fptr(uintptr_t v)
{
	return reinterpret_cast<void *>(v);
}
uint64_t fitq_uptr(uintptr_t v)
{
	return static_cast<uint64_t>(v);
}
uint32_t fitq_f32_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u;
}

HipWeight make_fitq_packed(uint32_t K, uint32_t R, FitqCode code, uint32_t ri_log2,
                           uint32_t ro_log2, bool has_si, bool has_so)
{
	constexpr auto fptr = fitq_fptr;
	constexpr auto f32_bits = fitq_f32_bits;
	const FitqCodeSpec *sp = fitq_code_spec(code);
	const uint32_t W = sp ? sp->W : 32u;
	HipWeight w{};
	w.format = WeightFormat::Fitq;
	w.type = GgmlType::Unknown;
	w.bits = sp ? sp->bits_half / 2u : 4u;
	w.format_flags =
		fitq_pack_flags(FitqKind::Packed, code, ri_log2, ro_log2, has_si, has_so, false);
	w.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), W);
	w.n_planes = fitq_expected_n_planes(w.format_flags);
	w.K = K;
	w.R = R;
	w.plane_layouts[0] = PlaneLayout::Tiled2D;
	w.plane_dtypes[0] = PlaneDtype::U32;
	w.tile_r[0] = 16u;
	w.tile_k[0] = 16u;
	w.row_bytes[0] = (K / 16u) * W * 4u;
	w.plane_bytes[0] = static_cast<size_t>(R / 16u) * w.row_bytes[0];
	w.bufs[0] = fptr(0x1000u);
	w.plane_layouts[1] = PlaneLayout::OutputVec;
	w.plane_dtypes[1] = PlaneDtype::F16;
	w.tile_r[1] = 1u;
	w.tile_k[1] = 1u;
	w.row_bytes[1] = 2u;
	w.plane_bytes[1] = static_cast<size_t>(R) * 2u;
	w.bufs[1] = fptr(0x2000u);
	const uint32_t si = fitq_sign_in_plane(w.format_flags);
	if (si < kMaxWeightPlanes) {
		w.plane_layouts[si] = PlaneLayout::InputVec;
		w.plane_dtypes[si] = PlaneDtype::U32;
		w.tile_r[si] = 1u;
		w.tile_k[si] = 1u;
		w.plane_bytes[si] = ((static_cast<size_t>(K) + 31u) / 32u) * 4u;
		w.bufs[si] = fptr(0x3000u);
	}
	const uint32_t so = fitq_out_signs_plane(w.format_flags);
	if (so < kMaxWeightPlanes) {
		w.plane_layouts[so] = PlaneLayout::Tiled2D;
		w.plane_dtypes[so] = PlaneDtype::U32;
		w.tile_r[so] = 32u;
		w.tile_k[so] = 1u;
		w.row_bytes[so] = 4u;
		w.plane_bytes[so] = ((static_cast<size_t>(R) + 31u) / 32u) * 4u;
		w.bufs[so] = fptr(0x4000u);
	}
	return w;
}

HipExpertWeight make_fitq_exp(uint32_t K, uint32_t R, FitqKind kind, FitqCode code,
                              uint32_t ri_log2, uint32_t ro_log2, bool has_si, bool has_so,
                              bool mixed, uint32_t E)
{
	constexpr auto fptr = fitq_fptr;
	constexpr auto f32_bits = fitq_f32_bits;
	HipExpertWeight ew{};
	ew.format = WeightFormat::Fitq;
	ew.K = K;
	ew.R = R;
	ew.n_local = E;
	ew.format_flags = fitq_pack_flags(kind, code, ri_log2, ro_log2, has_si, has_so, mixed);
	ew.n_planes = fitq_expected_n_planes(ew.format_flags);
	if (mixed) {
		ew.plane_layouts[0] = PlaneLayout::OpaqueBlob;
		ew.plane_dtypes[0] = PlaneDtype::U8;
		ew.tile_r[0] = 1u;
		ew.tile_k[0] = 1u;
		ew.expert_stride[0] = 64u + ((R / 16u) * (K / 16u) * 48u * 4u);
		ew.plane_bytes[0] = static_cast<size_t>(ew.expert_stride[0]) * E;
		ew.bufs[0] = fptr(0x5000u);
	} else if (kind == FitqKind::Packed) {
		const FitqCodeSpec *sp = fitq_code_spec(code);
		const uint32_t W = sp ? sp->W : 32u;
		ew.bits = sp ? sp->bits_half / 2u : 4u;
		ew.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), W);
		ew.plane_layouts[0] = PlaneLayout::Tiled2D;
		ew.plane_dtypes[0] = PlaneDtype::U32;
		ew.tile_r[0] = 16u;
		ew.tile_k[0] = 16u;
		ew.row_bytes[0] = (K / 16u) * W * 4u;
		ew.expert_stride[0] = static_cast<uint64_t>(R / 16u) * ew.row_bytes[0];
		ew.plane_bytes[0] = static_cast<size_t>(ew.expert_stride[0]) * E;
		ew.bufs[0] = fptr(0x5000u);
	} else {
		ew.bits = 8u;
		ew.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
		ew.plane_layouts[0] = PlaneLayout::RowMajor;
		ew.plane_dtypes[0] = PlaneDtype::U8;
		ew.tile_r[0] = 1u;
		ew.tile_k[0] = 1u;
		ew.row_bytes[0] = K;
		ew.expert_stride[0] = static_cast<uint64_t>(R) * K;
		ew.plane_bytes[0] = static_cast<size_t>(ew.expert_stride[0]) * E;
		ew.bufs[0] = fptr(0x5000u);
	}
	ew.plane_layouts[1] = PlaneLayout::OutputVec;
	ew.plane_dtypes[1] = PlaneDtype::F16;
	ew.tile_r[1] = 1u;
	ew.tile_k[1] = 1u;
	ew.row_bytes[1] = 2u;
	ew.expert_stride[1] = static_cast<uint64_t>(R) * 2u;
	ew.plane_bytes[1] = static_cast<size_t>(ew.expert_stride[1]) * E;
	ew.bufs[1] = fptr(0x6000u);
	const uint32_t si = fitq_sign_in_plane(ew.format_flags);
	if (si < kMaxWeightPlanes) {
		ew.plane_layouts[si] = PlaneLayout::InputVec;
		ew.plane_dtypes[si] = PlaneDtype::U32;
		ew.tile_r[si] = 1u;
		ew.tile_k[si] = 1u;
		ew.expert_stride[si] = ((static_cast<uint64_t>(K) + 31u) / 32u) * 4u;
		ew.plane_bytes[si] = static_cast<size_t>(ew.expert_stride[si]) * E;
		ew.bufs[si] = fptr(0x7000u);
	}
	const uint32_t so = fitq_out_signs_plane(ew.format_flags);
	if (so < kMaxWeightPlanes) {
		ew.plane_layouts[so] = PlaneLayout::Tiled2D;
		ew.plane_dtypes[so] = PlaneDtype::U32;
		ew.tile_r[so] = 32u;
		ew.tile_k[so] = 1u;
		ew.row_bytes[so] = 4u;
		ew.expert_stride[so] = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
		ew.plane_bytes[so] = static_cast<size_t>(ew.expert_stride[so]) * E;
		ew.bufs[so] = fptr(0x8000u);
	}
	return ew;
}

} /* namespace cinder::hip_mock_test */
