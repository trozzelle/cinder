/*
 * Cinder Unit Tests: tests/test_safetensors_hf.cpp
 *
 * Offline zero-GPU tests for shared safetensors_hf recipe and transform helpers:
 *  - sf_apply_f32_transform (NormAddOneF32, NegExpF32, CastF32 on F32/BF16/F16)
 *  - sf_materialize_direct (exact byte copy and mismatch/null validation)
 *  - sf_classify_common_unquantized_tensor (.ssm_a, conv1d squeeze, zero-centered
 *    norms, 1D SSM biases, vision patch/pos embeds, 0-D scalar, standard tensors)
 *  - sf_concat_stacked_experts_bytes (concatenation, aliasing, empty error)
 *  - SfExpertKey strict weak ordering
 *  - End-to-end SafetensorsHfArchive mmap-backed transform and direct materialization
 */

#include "quant/ggml_dequant.h"
#include "core/model_config.h"
#include "formats/safetensors_hf.h"
#include "text/tokenizer.h"

#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

using namespace cinder;

float read_f32_le(const uint8_t *p)
{
	float v = 0.0f;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

std::vector<uint8_t> encode_f32(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(float));
	for (size_t i = 0u; i < vals.size(); ++i)
		std::memcpy(out.data() + i * sizeof(float), &vals[i], sizeof(float));
	return out;
}

std::vector<uint8_t> encode_f16(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); ++i)
		write_u16_le(out.data() + i * 2u, f32_to_f16(vals[i]));
	return out;
}

std::vector<uint8_t> encode_bf16(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); ++i)
		write_u16_le(out.data() + i * 2u, f32_to_bf16(vals[i]));
	return out;
}

struct TempDir {
	std::string path;
	TempDir()
	{
		char tmpl[] = "/tmp/cinder_sf_hf_test_XXXXXX";
		if (const char *p = ::mkdtemp(tmpl))
			path = p;
	}
	~TempDir()
	{
		std::error_code ec;
		if (!path.empty())
			std::filesystem::remove_all(path, ec);
	}
};

void write_bytes(const std::string &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
	assert(f.good());
}

void test_apply_f32_transform()
{
	SafetensorsHfArchive archive;
	const std::vector<float> src = {-1.0f, 0.0f, 0.5f, 2.0f};
	const std::vector<uint8_t> raw_f32 = encode_f32(src);
	const std::vector<uint8_t> raw_f16 = encode_f16(src);
	const std::vector<uint8_t> raw_bf16 = encode_bf16(src);

	struct Case {
		PlaneDtype dtype;
		const std::vector<uint8_t> *buf;
	};
	const Case cases[] = {
		{PlaneDtype::F32, &raw_f32},
		{PlaneDtype::F16, &raw_f16},
		{PlaneDtype::BF16, &raw_bf16},
	};

	for (const Case &c : cases) {
		SafetensorsTensorEntry entry;
		entry.raw_name = "t";
		entry.dtype = c.dtype;
		entry.shape = {src.size()};
		entry.data = c.buf->data();
		entry.nbytes = c.buf->size();

		std::vector<uint8_t> out;
		std::string err;

		/* NormAddOneF32 */
		assert(sf_apply_f32_transform(archive, entry, SfCommonTransform::NormAddOneF32, out,
		                              &err) == 0);
		assert(out.size() == src.size() * sizeof(float));
		for (size_t i = 0u; i < src.size(); ++i)
			assert(std::fabs(read_f32_le(out.data() + i * 4u) - (src[i] + 1.0f)) <
			       1e-3f);

		/* NegExpF32 */
		assert(sf_apply_f32_transform(archive, entry, SfCommonTransform::NegExpF32, out,
		                              &err) == 0);
		assert(out.size() == src.size() * sizeof(float));
		for (size_t i = 0u; i < src.size(); ++i) {
			const float exp_v = -std::exp(src[i]);
			assert(std::fabs(read_f32_le(out.data() + i * 4u) - exp_v) < 1e-2f);
		}

		/* CastF32 */
		assert(sf_apply_f32_transform(archive, entry, SfCommonTransform::CastF32, out,
		                              &err) == 0);
		assert(out.size() == src.size() * sizeof(float));
		for (size_t i = 0u; i < src.size(); ++i)
			assert(std::fabs(read_f32_le(out.data() + i * 4u) - src[i]) < 1e-3f);
	}

	/* Error cases */
	{
		SafetensorsTensorEntry bad;
		bad.raw_name = "bad";
		bad.dtype = PlaneDtype::F32;
		bad.data = raw_f32.data();
		bad.nbytes = raw_f32.size();
		std::vector<uint8_t> out;
		std::string err;

		assert(sf_apply_f32_transform(archive, bad, SfCommonTransform::Direct, out, &err) ==
		       -EINVAL);
		assert(sf_apply_f32_transform(archive, bad, SfCommonTransform::StackedExperts, out,
		                              &err) == -EINVAL);

		bad.dtype = PlaneDtype::U8;
		assert(sf_apply_f32_transform(archive, bad, SfCommonTransform::CastF32, out,
		                              &err) == -EINVAL);

		bad.dtype = PlaneDtype::F32;
		bad.nbytes = 3u;
		assert(sf_apply_f32_transform(archive, bad, SfCommonTransform::CastF32, out,
		                              &err) == -EINVAL);

		bad.nbytes = 4u;
		bad.data = nullptr;
		assert(sf_apply_f32_transform(archive, bad, SfCommonTransform::CastF32, out,
		                              &err) == -EINVAL);

		bad.nbytes = 0u;
		assert(sf_apply_f32_transform(archive, bad, SfCommonTransform::CastF32, out,
		                              &err) == 0);
		assert(out.empty());
	}

	std::printf("  [PASS] sf_apply_f32_transform (F32/F16/BF16 + error checks)\n");
}

void test_materialize_direct()
{
	SafetensorsHfArchive archive;
	const std::vector<float> vals = {1.25f, -2.5f, 3.75f};
	const std::vector<uint8_t> raw = encode_bf16(vals);

	SafetensorsTensorEntry entry;
	entry.raw_name = "blk.0.attn_norm.weight";
	entry.dtype = PlaneDtype::BF16;
	entry.shape = {3u};
	entry.data = raw.data();
	entry.nbytes = raw.size();

	TensorView tv{};
	tv.name = entry.raw_name;
	tv.type = GgmlType::BF16;
	tv.ndims = 1u;
	tv.dims[0] = 3u;
	tv.data = entry.data;
	tv.nbytes = entry.nbytes;

	std::vector<uint8_t> out;
	std::string err;
	assert(sf_materialize_direct(archive, entry, tv, out, &err) == 0);
	assert(out == raw);

	/* Size mismatch */
	TensorView bad_sz = tv;
	bad_sz.nbytes = 4u;
	assert(sf_materialize_direct(archive, entry, bad_sz, out, &err) == -EINVAL);

	/* Dtype mismatch */
	TensorView bad_dt = tv;
	bad_dt.type = GgmlType::F16;
	assert(sf_materialize_direct(archive, entry, bad_dt, out, &err) == -EINVAL);

	/* Null data with non-zero bytes */
	SafetensorsTensorEntry null_entry = entry;
	null_entry.data = nullptr;
	assert(sf_materialize_direct(archive, null_entry, tv, out, &err) == -EINVAL);

	std::printf("  [PASS] sf_materialize_direct\n");
}

void test_classify_common_unquantized()
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Qwen35;

	const std::vector<uint8_t> dummy(128u, 0x3Cu);
	auto make_entry = [&](const char *name, PlaneDtype dt,
	                      std::vector<uint64_t> shape) -> SafetensorsTensorEntry {
		SafetensorsTensorEntry e;
		e.raw_name = name;
		e.dtype = dt;
		e.shape = std::move(shape);
		uint64_t elems = 1u;
		for (uint64_t d : e.shape)
			elems *= d;
		const size_t eb = plane_dtype_bytes(dt);
		e.nbytes = static_cast<size_t>(elems * eb);
		e.data = dummy.data();
		return e;
	};

	SfCommonTransform kind = SfCommonTransform::Direct;
	TensorView tv{};
	std::string err;

	/* 1. .ssm_a -> NegExpF32 */
	{
		const auto e =
			make_entry("model.layers.0.linear_attn.A_log", PlaneDtype::F32, {8u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.ssm_a", e, kind, tv,
		                                             &err) == 0);
		assert(kind == SfCommonTransform::NegExpF32);
		assert(tv.type == GgmlType::F32 && tv.ndims == 1u && tv.dims[0] == 8u);
		assert(tv.nbytes == 32u && tv.bundle.n_planes == 0u);
	}

	/* 2. .ssm_conv1d.weight & .shortconv.conv.weight -> CastF32 2D squeeze */
	{
		const auto e1 = make_entry("conv", PlaneDtype::BF16, {4u, 1u, 3u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.ssm_conv1d.weight", e1,
		                                             kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::CastF32);
		assert(tv.type == GgmlType::F32 && tv.ndims == 2u);
		assert(tv.dims[0] == 3u && tv.dims[1] == 4u && tv.nbytes == 48u);

		const auto e2 = make_entry("shortconv", PlaneDtype::F16, {4u, 3u, 1u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.shortconv.conv.weight", e2,
		                                             kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::CastF32);
		assert(tv.dims[0] == 3u && tv.dims[1] == 4u && tv.nbytes == 48u);

		const auto e2d = make_entry("conv2d", PlaneDtype::F32, {4u, 3u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.ssm_conv1d.weight", e2d,
		                                             kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::CastF32);
		assert(tv.dims[0] == 3u && tv.dims[1] == 4u && tv.nbytes == 48u);

		const auto bad3d = make_entry("bad_conv", PlaneDtype::F32, {4u, 2u, 3u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.ssm_conv1d.weight", bad3d,
		                                             kind, tv, &err) == -EINVAL);
	}

	/* 3. Zero-centered norms vs standard norms */
	{
		const auto e = make_entry("norm", PlaneDtype::BF16, {16u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.attn_norm.weight", e, kind,
		                                             tv, &err) == 0);
		assert(kind == SfCommonTransform::NormAddOneF32);
		assert(tv.type == GgmlType::F32 && tv.ndims == 1u && tv.dims[0] == 16u &&
		       tv.nbytes == 64u);

		ModelConfig llama_cfg{};
		llama_cfg.arch = ArchKind::Llama;
		assert(sf_classify_common_unquantized_tensor(llama_cfg, "blk.0.attn_norm.weight", e,
		                                             kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::Direct);
		assert(tv.type == GgmlType::BF16 && tv.nbytes == 32u && tv.bundle.n_planes == 1u);
	}

	/* 4. 1D SSM biases / tensors -> CastF32 */
	for (const char *cname : {"blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight", "blk.0.ssm_d",
	                          "blk.0.ssm_conv1d.bias", "blk.0.shortconv.conv.bias"}) {
		const auto e = make_entry(cname, PlaneDtype::BF16, {8u});
		assert(sf_classify_common_unquantized_tensor(cfg, cname, e, kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::CastF32);
		assert(tv.type == GgmlType::F32 && tv.ndims == 1u && tv.dims[0] == 8u &&
		       tv.nbytes == 32u);
	}

	/* 5. vision.patch_embed.weight (>2D -> 2D [in_flat, out]) and vision.pos_embed.weight */
	{
		const auto pe =
			make_entry("v.patch_embed.weight", PlaneDtype::F16, {4u, 3u, 2u, 2u});
		assert(sf_classify_common_unquantized_tensor(cfg, "vision.patch_embed.weight", pe,
		                                             kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::Direct);
		assert(tv.type == GgmlType::F16 && tv.ndims == 2u);
		assert(tv.dims[0] == 12u && tv.dims[1] == 4u);
		assert(tv.bundle.n_planes == 1u);

		const auto pos = make_entry("v.pos_embed.weight", PlaneDtype::BF16, {2u, 4u, 8u});
		assert(sf_classify_common_unquantized_tensor(cfg, "vision.pos_embed.weight", pos,
		                                             kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::Direct);
		assert(tv.type == GgmlType::BF16 && tv.ndims == 2u);
		assert(tv.dims[0] == 8u && tv.dims[1] == 8u);
	}

	/* 6. 0-D scalar & standard 2D matrix with reversed GGUF dims */
	{
		SafetensorsTensorEntry scalar;
		scalar.raw_name = "layer_scalar";
		scalar.dtype = PlaneDtype::F32;
		scalar.shape = {};
		scalar.data = dummy.data();
		scalar.nbytes = 4u;
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.layer_scalar", scalar,
		                                             kind, tv, &err) == 0);
		assert(kind == SfCommonTransform::Direct);
		assert(tv.ndims == 1u && tv.dims[0] == 1u && tv.nbytes == 4u);

		const auto mat = make_entry("w", PlaneDtype::F16, {6u, 10u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.attn_q.weight", mat, kind,
		                                             tv, &err) == 0);
		assert(kind == SfCommonTransform::Direct);
		assert(tv.type == GgmlType::F16 && tv.ndims == 2u);
		assert(tv.dims[0] == 10u && tv.dims[1] == 6u);
		assert(tv.bundle.n_planes == 1u && tv.bundle.planes[0].nbytes == mat.nbytes);
	}

	/* 7. Distinct -EINVAL vs -ENOTSUP error contracts */
	{
		const auto bad_ssm = make_entry("bad_ssm_a", PlaneDtype::U8, {8u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.ssm_a", bad_ssm, kind, tv,
		                                             &err) == -EINVAL);

		const auto bad_rank = make_entry("bad_norm_rank", PlaneDtype::F32, {4u, 4u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.attn_norm.weight",
		                                             bad_rank, kind, tv, &err) == -EINVAL);

		const auto u8 = make_entry("qweight", PlaneDtype::U8, {4u, 4u});
		assert(sf_classify_common_unquantized_tensor(cfg, "blk.0.attn_q.weight", u8, kind,
		                                             tv, &err) == -ENOTSUP);
	}

	std::printf("  [PASS] sf_classify_common_unquantized_tensor\n");
}

void test_concat_stacked_experts_and_key()
{
	SfExpertKey k0{0u, "gate"};
	SfExpertKey k1{0u, "up"};
	SfExpertKey k2{1u, "down"};
	assert(k0 < k1);
	assert(k1 < k2);
	assert(!(k1 < k0));
	assert(!(k0 < k0));

	std::vector<std::vector<uint8_t>> slices = {
		{1u, 2u, 3u},
		{},
		{4u, 5u},
		{6u, 7u, 8u, 9u},
	};
	std::vector<uint8_t> out;
	std::string err;
	assert(sf_concat_stacked_experts_bytes(slices, out, &err) == 0);
	const std::vector<uint8_t> expected = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u};
	assert(out == expected);

	/* Empty slice list fails cleanly */
	std::vector<std::vector<uint8_t>> empty_slices;
	assert(sf_concat_stacked_experts_bytes(empty_slices, out, &err) == -EINVAL);
	assert(out.empty());

	std::printf("  [PASS] sf_concat_stacked_experts_bytes and SfExpertKey\n");
}

void test_materialize_stacked_experts_direct()
{
	/* 1. Multi-plane contiguous assembly (3 experts x 2 planes) with single allocation. */
	{
		const uint32_t n_experts = 3u;
		const uint32_t n_planes = 2u;
		const size_t plane_bytes[2] = {4u, 2u};
		const uint8_t *p0_base = nullptr;
		const uint8_t *p1_base = nullptr;
		uint32_t call_count = 0u;

		std::vector<std::vector<uint8_t>> out_planes;
		std::string err;
		int rc = sf_materialize_stacked_experts_direct(
			n_experts, n_planes, plane_bytes,
			[&](uint32_t e, uint32_t p, uint8_t *dst, size_t expected_bytes,
		            std::string *) -> int {
				++call_count;
				assert(expected_bytes == plane_bytes[p]);
				assert(dst != nullptr);
				if (p == 0u) {
					const uint8_t *base = out_planes[0].data();
					if (e == 0u)
						p0_base = base;
					else
						assert(base == p0_base);
					assert(dst == base + static_cast<size_t>(e) * 4u);
					for (size_t i = 0u; i < 4u; ++i)
						dst[i] = static_cast<uint8_t>(e * 10u + i + 1u);
				} else {
					const uint8_t *base = out_planes[1].data();
					if (e == 0u)
						p1_base = base;
					else
						assert(base == p1_base);
					assert(dst == base + static_cast<size_t>(e) * 2u);
					dst[0] = static_cast<uint8_t>(0xA0u + e);
					dst[1] = static_cast<uint8_t>(0xB0u + e);
				}
				return 0;
			},
			out_planes, &err);
		assert(rc == 0);
		assert(call_count == n_experts * n_planes);
		assert(out_planes.size() == 2u);
		const std::vector<uint8_t> expected_p0 = {1u,  2u,  3u,  4u,  11u, 12u,
		                                          13u, 14u, 21u, 22u, 23u, 24u};
		const std::vector<uint8_t> expected_p1 = {0xA0u, 0xB0u, 0xA1u, 0xB1u, 0xA2u, 0xB2u};
		assert(out_planes[0] == expected_p0);
		assert(out_planes[1] == expected_p1);
	}

	/* 2. Zero-byte optional plane works cleanly without dereferencing nullptr. */
	{
		const size_t plane_bytes[2] = {2u, 0u};
		std::vector<std::vector<uint8_t>> out_planes;
		std::string err;
		int rc = sf_materialize_stacked_experts_direct(
			2u, 2u, plane_bytes,
			[](uint32_t e, uint32_t p, uint8_t *dst, size_t expected_bytes,
		           std::string *) -> int {
				if (p == 0u) {
					assert(expected_bytes == 2u && dst != nullptr);
					dst[0] = static_cast<uint8_t>(e + 1u);
					dst[1] = static_cast<uint8_t>(e + 2u);
				} else {
					assert(expected_bytes == 0u && dst == nullptr);
				}
				return 0;
			},
			out_planes, &err);
		assert(rc == 0);
		assert(out_planes.size() == 2u);
		assert(out_planes[0] == (std::vector<uint8_t>{1u, 2u, 2u, 3u}));
		assert(out_planes[1].empty());
	}

	/* 3. Overflow in n_experts * expert_plane_bytes[p] or vector::max_size() returns -EOVERFLOW without partial allocation. */
	{
		const size_t plane_bytes[2] = {8u, (std::numeric_limits<size_t>::max() / 4u) + 1u};
		std::vector<std::vector<uint8_t>> out_planes = {{0x42u}};
		bool writer_called = false;
		std::string err;
		int rc = sf_materialize_stacked_experts_direct(
			4u, 2u, plane_bytes,
			[&](uint32_t, uint32_t, uint8_t *, size_t, std::string *) -> int {
				writer_called = true;
				return 0;
			},
			out_planes, &err);
		assert(rc == -EOVERFLOW);
		assert(!writer_called);
		assert(out_planes.empty());
	}
	{
		const size_t plane_bytes[2] = {8u, SIZE_MAX};
		std::vector<std::vector<uint8_t>> out_planes = {{0x42u}};
		bool writer_called = false;
		std::string err;
		int rc = sf_materialize_stacked_experts_direct(
			1u, 2u, plane_bytes,
			[&](uint32_t, uint32_t, uint8_t *, size_t, std::string *) -> int {
				writer_called = true;
				return 0;
			},
			out_planes, &err);
		assert(rc == -EOVERFLOW);
		assert(!writer_called);
		assert(out_planes.empty());
	}

	/* 4. Partial error aborts immediately and clears out_planes. */
	{
		const size_t plane_bytes[2] = {4u, 4u};
		std::vector<std::vector<uint8_t>> out_planes = {{0x11u}};
		uint32_t max_expert_seen = 0u;
		std::string err;
		int rc = sf_materialize_stacked_experts_direct(
			3u, 2u, plane_bytes,
			[&](uint32_t e, uint32_t p, uint8_t *dst, size_t expected_bytes,
		            std::string *werr) -> int {
				max_expert_seen = e;
				if (e == 1u && p == 1u) {
					if (werr)
						*werr = "injected expert 1 failure";
					return -EIO;
				}
				std::memset(dst, static_cast<int>(e + 1u), expected_bytes);
				return 0;
			},
			out_planes, &err);
		assert(rc == -EIO);
		assert(max_expert_seen == 1u);
		assert(out_planes.empty());
		assert(err == "injected expert 1 failure");
	}

	/* 5. Allocation failure (std::bad_alloc) clears partial planes and reports -ENOMEM. */
	{
		const size_t plane_bytes[2] = {8u, 16u};
		std::vector<std::vector<uint8_t>> out_planes = {{0x55u}};
		bool writer_called = false;
		uint32_t alloc_calls = 0u;
		std::string err = "stale error";
		SfExpertPlaneWriter guard_writer = [&](uint32_t, uint32_t, uint8_t *, size_t,
		                                       std::string *) -> int {
			writer_called = true;
			return 0;
		};
		SfExpertPlaneAllocator oom_on_second_plane = [&](std::vector<uint8_t> &plane,
		                                                 size_t nbytes) {
			++alloc_calls;
			if (alloc_calls == 2u)
				throw std::bad_alloc();
			plane.resize(nbytes);
		};
		assert(sf_materialize_stacked_experts_direct(2u, 2u, plane_bytes, guard_writer,
		                                             out_planes, &err,
		                                             oom_on_second_plane) == -ENOMEM);
		assert(alloc_calls == 2u);
		assert(!writer_called);
		assert(out_planes.empty());
		assert(err == "out of memory");

		/* Same path with err == nullptr must succeed cleanly without touching err. */
		alloc_calls = 0u;
		out_planes = {{0x77u}};
		assert(sf_materialize_stacked_experts_direct(2u, 2u, plane_bytes, guard_writer,
		                                             out_planes, nullptr,
		                                             oom_on_second_plane) == -ENOMEM);
		assert(alloc_calls == 2u);
		assert(!writer_called);
		assert(out_planes.empty());
	}

	/* 6. Invalid arguments return -EINVAL and clear out_planes. */
	{
		const size_t plane_bytes[2] = {4u, 4u};
		std::vector<std::vector<uint8_t>> out_planes = {{0x99u}};
		SfExpertPlaneWriter ok_writer = [](uint32_t, uint32_t, uint8_t *, size_t,
		                                   std::string *) { return 0; };
		std::string err;
		assert(sf_materialize_stacked_experts_direct(0u, 2u, plane_bytes, ok_writer,
		                                             out_planes, &err) == -EINVAL);
		assert(out_planes.empty());
		assert(sf_materialize_stacked_experts_direct(2u, 0u, plane_bytes, ok_writer,
		                                             out_planes, &err) == -EINVAL);
		assert(sf_materialize_stacked_experts_direct(2u, kMaxWeightPlanes + 1u, plane_bytes,
		                                             ok_writer, out_planes,
		                                             &err) == -EINVAL);
		assert(sf_materialize_stacked_experts_direct(2u, 2u, nullptr, ok_writer, out_planes,
		                                             &err) == -EINVAL);
		assert(sf_materialize_stacked_experts_direct(2u, 2u, plane_bytes,
		                                             SfExpertPlaneWriter{}, out_planes,
		                                             &err) == -EINVAL);
	}

	std::printf("  [PASS] sf_materialize_stacked_experts_direct\n");
}

void test_materialize_stacked_expert_bundle()
{
	const uint8_t p0_e0[4] = {1u, 2u, 3u, 4u};
	const uint8_t p0_e1[4] = {5u, 6u, 7u, 8u};
	const uint8_t p1_e0[2] = {0x10u, 0x20u};
	const uint8_t p1_e1[2] = {0x30u, 0x40u};

	WeightBundle stacked{};
	stacked.n_planes = 2u;
	stacked.materialized = false;
	stacked.planes[0].expert_stride = 4u;
	stacked.planes[0].nbytes = 8u;
	stacked.planes[1].expert_stride = 2u;
	stacked.planes[1].nbytes = 4u;

	uint32_t materializer_calls = 0u;
	std::vector<std::vector<uint8_t>> plane_scratch;
	WeightBundle out{};
	std::string err;

	int rc = sf_materialize_stacked_expert_bundle(
		stacked, 2u,
		[&](uint32_t expert_idx, std::vector<std::vector<uint8_t>> &scratch,
	            WeightBundle &eb, std::string *) -> int {
			++materializer_calls;
			scratch.clear();
			eb = WeightBundle{};
			eb.n_planes = 2u;
			eb.planes[0].data = (expert_idx == 0u) ? p0_e0 : p0_e1;
			eb.planes[0].nbytes = 4u;
			eb.planes[1].data = (expert_idx == 0u) ? p1_e0 : p1_e1;
			eb.planes[1].nbytes = 2u;
			return 0;
		},
		plane_scratch, out, &err);
	assert(rc == 0);
	/* Expert bundle callback is invoked once per expert, not once per (expert, plane). */
	assert(materializer_calls == 2u);
	assert(out.materialized);
	assert(out.n_planes == 2u);
	assert(plane_scratch.size() == 2u);
	assert(out.planes[0].data == plane_scratch[0].data());
	assert(out.planes[0].nbytes == 8u);
	assert(out.planes[1].data == plane_scratch[1].data());
	assert(out.planes[1].nbytes == 4u);
	assert(plane_scratch[0] == (std::vector<uint8_t>{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}));
	assert(plane_scratch[1] == (std::vector<uint8_t>{0x10u, 0x20u, 0x30u, 0x40u}));

	/* Mismatched expert plane byte size clears plane_scratch and invalidates stale out bundle. */
	rc = sf_materialize_stacked_expert_bundle(
		stacked, 2u,
		[&](uint32_t expert_idx, std::vector<std::vector<uint8_t>> &scratch,
	            WeightBundle &eb, std::string *) -> int {
			scratch.clear();
			eb = WeightBundle{};
			eb.n_planes = 2u;
			eb.planes[0].data = p0_e0;
			eb.planes[0].nbytes = (expert_idx == 0u) ? 4u : 3u;
			eb.planes[1].data = p1_e0;
			eb.planes[1].nbytes = 2u;
			return 0;
		},
		plane_scratch, out, &err);
	assert(rc == -EINVAL);
	assert(plane_scratch.empty());
	assert(!out.materialized);
	assert(out.n_planes == 0u);
	for (uint32_t p = 0u; p < kMaxWeightPlanes; ++p) {
		assert(out.planes[p].data == nullptr);
		assert(out.planes[p].nbytes == 0u);
	}

	std::printf("  [PASS] sf_materialize_stacked_expert_bundle\n");
}

void test_mmap_archive_roundtrip()
{
	TempDir dir;
	assert(!dir.path.empty());

	write_bytes(dir.path + "/config.json", "{\"architectures\":[\"Qwen3_5ForCausalLM\"],"
	                                       "\"model_type\":\"qwen3_5\","
	                                       "\"hidden_size\":4,"
	                                       "\"intermediate_size\":8,"
	                                       "\"num_hidden_layers\":1,"
	                                       "\"num_attention_heads\":1,"
	                                       "\"num_key_value_heads\":1,"
	                                       "\"head_dim\":4,"
	                                       "\"vocab_size\":8}");

	const std::vector<uint8_t> norm_bf16 = encode_bf16({0.0f, 0.5f, -0.25f, 1.0f});
	const std::vector<uint8_t> tok_f16 = encode_f16({1.0f, 2.0f, 3.0f, 4.0f});
	const std::string hdr =
		"{\"model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
		"\"model.embed_tokens.weight\":{\"dtype\":\"F16\",\"shape\":[1,4],\"data_offsets\":"
		"[8,16]}}";
	const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
	std::string blob;
	blob.resize(8u);
	std::memcpy(blob.data(), &hdr_len, sizeof(hdr_len));
	blob += hdr;
	blob.append(reinterpret_cast<const char *>(norm_bf16.data()), norm_bf16.size());
	blob.append(reinterpret_cast<const char *>(tok_f16.data()), tok_f16.size());
	write_bytes(dir.path + "/model.safetensors", blob);

	SafetensorsHfArchive archive;
	std::string err;
	assert(archive.open(dir.path, &err) == 0);
	const auto &raw = archive.raw_tensors();
	const auto it_norm = raw.find("model.norm.weight");
	const auto it_emb = raw.find("model.embed_tokens.weight");
	assert(it_norm != raw.end() && it_emb != raw.end());

	SfCommonTransform kind{};
	TensorView tv{};
	assert(sf_classify_common_unquantized_tensor(archive.config(), "output_norm.weight",
	                                             it_norm->second, kind, tv, &err) == 0);
	assert(kind == SfCommonTransform::NormAddOneF32);
	std::vector<uint8_t> norm_out;
	assert(sf_apply_f32_transform(archive, it_norm->second, kind, norm_out, &err) == 0);
	assert(norm_out.size() == 16u);
	assert(std::fabs(read_f32_le(norm_out.data() + 0u) - 1.0f) < 1e-3f);
	assert(std::fabs(read_f32_le(norm_out.data() + 4u) - 1.5f) < 1e-3f);
	assert(std::fabs(read_f32_le(norm_out.data() + 8u) - 0.75f) < 1e-3f);
	assert(std::fabs(read_f32_le(norm_out.data() + 12u) - 2.0f) < 1e-3f);

	TensorView emb_tv{};
	assert(sf_classify_common_unquantized_tensor(archive.config(), "token_embd.weight",
	                                             it_emb->second, kind, emb_tv, &err) == 0);
	assert(kind == SfCommonTransform::Direct);
	std::vector<uint8_t> emb_out;
	assert(sf_materialize_direct(archive, it_emb->second, emb_tv, emb_out, &err) == 0);
	assert(emb_out == tok_f16);

	std::printf("  [PASS] End-to-end SafetensorsHfArchive mmap roundtrip\n");
}

class MockRecipeStore final : public SafetensorsRecipeStore
{
public:
	bool closed_hook_called = false;

protected:
	const char *store_name() const override
	{
		return "MockRecipeStore";
	}

	void on_close() override
	{
		closed_hook_called = true;
	}

	void on_vision_config_parsed(VisionConfig &out) const override
	{
		if (channels_last_)
			out.patch_embed_channels_last = true;
	}

	int build_canonical_recipes(std::string *err) override
	{
		closed_hook_called = false;
		channels_last_ = false;
		const ModelConfig &cfg = archive_.config();
		const auto &raw = archive_.raw_tensors();

		std::map<SfExpertKey, std::map<uint32_t, Recipe>> per_expert_map;
		for (const auto &kv : raw) {
			const SafetensorsRawTensor &rt = kv.second;
			if (rt.raw_name == "mock.custom_multiplane") {
				Recipe rec;
				rec.is_custom = true;
				rec.view.name = "blk.0.attn_q.weight";
				rec.view.format = WeightFormat::Fp8Block2D;
				rec.view.type = GgmlType::Unknown;
				rec.view.ndims = 2u;
				rec.view.dims[0] = 4u;
				rec.view.dims[1] = 2u;
				rec.view.data = rt.data;
				rec.view.nbytes = rt.nbytes / 2u;
				rec.view.bundle.format = WeightFormat::Fp8Block2D;
				rec.view.bundle.n_planes = 2u;
				rec.view.bundle.planes[0] = WeightPlane{rt.data,
				                                        rt.nbytes / 2u,
				                                        4u,
				                                        0u,
				                                        PlaneDtype::F8E4M3,
				                                        PlaneLayout::RowMajor,
				                                        1u,
				                                        1u,
				                                        0u};
				rec.view.bundle.planes[1] = WeightPlane{rt.data + rt.nbytes / 2u,
				                                        rt.nbytes / 2u,
				                                        4u,
				                                        0u,
				                                        PlaneDtype::F32,
				                                        PlaneLayout::InputVec,
				                                        1u,
				                                        1u,
				                                        0u};
				int rc = add_recipe(std::move(rec), err);
				if (rc != 0)
					return rc;
				continue;
			}
			std::string canon;
			int32_t exp_idx = -1;
			std::string exp_kind;
			uint32_t exp_layer = 0u;
			if (hf_is_vision_key(rt.raw_name)) {
				if (!hf_map_vision_tensor_name(rt.raw_name, canon))
					continue;
				if (canon == "vision.patch_embed.weight") {
					has_vision_ = true;
					channels_last_ = true;
				}
			} else if (!hf_map_to_canonical(hf_strip_prefix(rt.raw_name), cfg, canon,
			                                &exp_idx, &exp_kind, &exp_layer)) {
				continue;
			}
			Recipe rec;
			rec.primary = rt;
			SfCommonTransform kind = SfCommonTransform::Direct;
			TensorView tv{};
			int rc = sf_classify_common_unquantized_tensor(cfg, canon, rt, kind, tv,
			                                               err);
			if (rc != 0)
				return rc;
			rec.common = kind;
			rec.view = std::move(tv);
			if (exp_idx >= 0) {
				per_expert_map[SfExpertKey{exp_layer, exp_kind}]
					      [static_cast<uint32_t>(exp_idx)] = std::move(rec);
			} else {
				rc = add_recipe(std::move(rec), err);
				if (rc != 0)
					return rc;
			}
		}
		return assemble_common_stacked_experts(per_expert_map, err);
	}

private:
	bool channels_last_ = false;
};

void test_safetensors_recipe_store()
{
	TempDir dir;
	assert(!dir.path.empty());

	write_bytes(dir.path + "/config.json",
	            "{\"architectures\":[\"Qwen3_5ForCausalLM\"],"
	            "\"model_type\":\"qwen3_5\","
	            "\"hidden_size\":4,"
	            "\"intermediate_size\":8,"
	            "\"num_hidden_layers\":1,"
	            "\"num_attention_heads\":1,"
	            "\"num_key_value_heads\":1,"
	            "\"head_dim\":4,"
	            "\"vocab_size\":8,"
	            "\"vision_config\":{\"hidden_size\":4,\"intermediate_size\":8,"
	            "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"patch_size\":2,"
	            "\"in_channels\":3,\"image_size\":4}}");

	const std::vector<uint8_t> norm_bf16 = encode_bf16({0.0f, 0.5f, -0.25f, 1.0f});
	const std::vector<uint8_t> tok_f16 = encode_f16({1.0f, 2.0f, 3.0f, 4.0f});
	const std::vector<uint8_t> exp0_f16 = encode_f16({1.0f, 2.0f, 3.0f, 4.0f});
	const std::vector<uint8_t> exp1_f16 = encode_f16({5.0f, 6.0f, 7.0f, 8.0f});
	const std::vector<uint8_t> patch_f16 = encode_f16({0.5f, 1.5f, 2.5f, 3.5f});
	const std::vector<uint8_t> custom_bytes(16u, 0x3Cu);
	const std::vector<uint8_t> extra_f64(8u, 0x55u);

	struct EntrySpec {
		const char *name;
		const char *dtype;
		const char *shape;
		const std::vector<uint8_t> *bytes;
	};
	const EntrySpec specs[] = {
		{"model.norm.weight", "BF16", "[4]", &norm_bf16},
		{"model.embed_tokens.weight", "F16", "[1,4]", &tok_f16},
		{"model.layers.0.mlp.experts.0.gate_proj.weight", "F16", "[2,2]", &exp0_f16},
		{"model.layers.0.mlp.experts.1.gate_proj.weight", "F16", "[2,2]", &exp1_f16},
		{"visual.patch_embed.proj.weight", "F16", "[1,4]", &patch_f16},
		{"mock.custom_multiplane", "U8", "[16]", &custom_bytes},
		{"mock.extra_f64", "F64", "[1]", &extra_f64},
	};
	std::string hdr = "{";
	std::string payload;
	size_t offset = 0u;
	for (size_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i) {
		if (i > 0u)
			hdr += ",";
		const size_t end = offset + specs[i].bytes->size();
		hdr += "\"" + std::string(specs[i].name) + "\":{\"dtype\":\"" + specs[i].dtype +
		       "\",\"shape\":" + specs[i].shape + ",\"data_offsets\":[" +
		       std::to_string(offset) + "," + std::to_string(end) + "]}";
		payload.append(reinterpret_cast<const char *>(specs[i].bytes->data()),
		               specs[i].bytes->size());
		offset = end;
	}
	hdr += "}";

	const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
	std::string blob;
	blob.resize(8u);
	std::memcpy(blob.data(), &hdr_len, sizeof(hdr_len));
	blob += hdr;
	blob += payload;
	write_bytes(dir.path + "/model.safetensors", blob);

	MockRecipeStore store;
	std::string err;

	/* Closed store rejections */
	{
		ModelConfig cfg{};
		VisionConfig vcfg{};
		Tokenizer tok;
		assert(!store.is_open());
		assert(store.parse_model_config(cfg, &err) == -EINVAL);
		assert(store.parse_vision_config(vcfg, &err) == -EINVAL);
		assert(tok.load_from_store(store, &err) == -EINVAL);
	}

	assert(store.open(dir.path, &err) == 0);
	assert(store.is_open());
	assert(store.shard_count() == 1u);
	assert(store.file_size() == blob.size());
	assert(store.has_vision_weights());

	/* Lookup & for_each_tensor */
	size_t tensor_count = 0u;
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		assert(name == tv.name);
		assert(store.find_tensor(name) == &tv);
		++tensor_count;
	});
	store.for_each_tensor(nullptr);
	assert(tensor_count == 5u);
	assert(store.find_tensor("does.not.exist") == nullptr);

	/* SfCommonTransform::NormAddOneF32 */
	{
		const TensorView *tv = store.find_tensor("output_norm.weight");
		assert(tv != nullptr);
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		assert(store.materialize_tensor(*tv, sc, &ptr, &nb, &err) == 0);
		assert(nb == 16u && ptr == sc.data());
		assert(std::fabs(read_f32_le(ptr + 0u) - 1.0f) < 1e-3f);
		assert(std::fabs(read_f32_le(ptr + 4u) - 1.5f) < 1e-3f);
	}

	/* SfCommonTransform::Direct */
	{
		const TensorView *tv = store.find_tensor("token_embd.weight");
		assert(tv != nullptr);
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		assert(store.materialize_tensor(*tv, sc, &ptr, &nb, &err) == 0);
		assert(sc.empty());
		assert(nb == tok_f16.size());
		assert(std::memcmp(ptr, tok_f16.data(), tok_f16.size()) == 0);
	}

	/* SfCommonTransform::StackedExperts bundle & slice */
	{
		const TensorView *tv = store.find_tensor("blk.0.ffn_gate_exps.weight");
		assert(tv != nullptr && tv->ndims == 3u && tv->dims[2] == 2u);
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		assert(store.materialize_bundle(*tv, psc, wb, &err) == 0);
		assert(wb.materialized && wb.n_planes == 1u);
		assert(wb.planes[0].nbytes == exp0_f16.size() + exp1_f16.size());
		assert(std::memcmp(wb.planes[0].data, exp0_f16.data(), exp0_f16.size()) == 0);
		assert(std::memcmp(wb.planes[0].data + exp0_f16.size(), exp1_f16.data(),
		                   exp1_f16.size()) == 0);

		WeightBundle slice{};
		assert(store.materialize_expert_slice(*tv, 1u, psc, slice, &err) == 0);
		assert(slice.materialized && slice.n_planes == 1u);
		assert(slice.planes[0].nbytes == exp1_f16.size());
		assert(std::memcmp(slice.planes[0].data, exp1_f16.data(), exp1_f16.size()) == 0);
		assert(store.materialize_expert_slice(*tv, 2u, psc, slice, &err) == -EINVAL);
	}

	/* Early -ENOTSUP on multi-plane 1D materialize_tensor without touching scratch */
	{
		const TensorView *tv = store.find_tensor("blk.0.attn_q.weight");
		assert(tv != nullptr);
		assert(tv->nbytes == 8u);
		assert(tv->total_nbytes() == 16u);

		std::vector<uint8_t> sc = {0xAAu, 0xBBu, 0xCCu};
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		assert(store.materialize_tensor(*tv, sc, &ptr, &nb, &err) == -ENOTSUP);
		assert(sc == (std::vector<uint8_t>{0xAAu, 0xBBu, 0xCCu}));

		std::vector<uint8_t> sc_empty;
		assert(store.materialize_tensor(*tv, sc_empty, &ptr, &nb, &err) == -ENOTSUP);
		assert(sc_empty.empty());
		assert(sc_empty.capacity() == 0u);

		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		assert(store.materialize_bundle(*tv, psc, wb, &err) == 0);
		assert(wb.n_planes == 2u && wb.planes[0].nbytes == 8u && wb.planes[1].nbytes == 8u);
	}

	/* ModelConfig, VisionConfig, Tokenizer, Fingerprint delegation */
	{
		ModelConfig cfg{};
		assert(store.parse_model_config(cfg, &err) == 0);
		assert(cfg.d_model == 4u);

		VisionConfig vcfg{};
		assert(store.parse_vision_config(vcfg, &err) == 0);
		assert(vcfg.patch_embed_channels_last);

		Tokenizer tok;
		assert(tok.load_from_store(store, &err) != 0); /* no tokenizer.json in TempDir */

		size_t fp_count = 0u;
		bool saw_f64 = false;
		store.for_each_fingerprint_source(
			[&](const std::string &name, const uint8_t *, size_t nbytes) {
				++fp_count;
				if (name == "mock.extra_f64" && nbytes == 8u)
					saw_f64 = true;
			});
		assert(fp_count == 7u && saw_f64);
	}

	store.close();
	assert(store.closed_hook_called);
	assert(!store.is_open());

	/* Verbatim raw_dtype check via SafetensorsHfArchive */
	{
		SafetensorsHfArchive raw_arch;
		assert(raw_arch.open_raw(dir.path, &err) == 0);
		const auto it_f64 = raw_arch.raw_tensors().find("mock.extra_f64");
		assert(it_f64 != raw_arch.raw_tensors().end());
		assert(it_f64->second.dtype == PlaneDtype::Unknown);
		assert(it_f64->second.raw_dtype == "F64");
	}

	std::printf("  [PASS] SafetensorsRecipeStore base & verbatim raw_dtype\n");
}

void write_mini_safetensors(
	const std::string &path,
	const std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>,
                                     std::vector<uint8_t>>> &tensors)
{
	std::string hdr = "{";
	uint64_t off = 0u;
	for (size_t i = 0u; i < tensors.size(); ++i) {
		const auto &[name, dtype, shape, bytes] = tensors[i];
		if (i > 0u)
			hdr += ",";
		hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
		for (size_t d = 0u; d < shape.size(); ++d) {
			if (d > 0u)
				hdr += ",";
			hdr += std::to_string(shape[d]);
		}
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
		       std::to_string(off + bytes.size()) + "]}";
		off += bytes.size();
	}
	hdr += "}";

	std::string blob;
	blob.resize(8u + hdr.size() + static_cast<size_t>(off));
	uint64_t hlen = hdr.size();
	std::memcpy(blob.data(), &hlen, 8u);
	std::memcpy(blob.data() + 8u, hdr.data(), hdr.size());
	size_t cur = 8u + hdr.size();
	for (const auto &t : tensors) {
		const auto &bytes = std::get<3>(t);
		if (!bytes.empty()) {
			std::memcpy(blob.data() + cur, bytes.data(), bytes.size());
			cur += bytes.size();
		}
	}
	write_bytes(path, blob);
}

template <typename T> std::vector<uint8_t> encode_int_vec(const std::vector<T> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(T));
	for (size_t i = 0u; i < vals.size(); ++i)
		std::memcpy(out.data() + i * sizeof(T), &vals[i], sizeof(T));
	return out;
}

void test_ple_metadata_extraction()
{
	assert(sf_is_ple_metadata_canonical("blk.1.ple_layer_multipliers"));
	assert(sf_is_ple_metadata_canonical("blk.1.ple_head_offsets"));
	assert(sf_is_ple_metadata_canonical("blk.1.ple_head_vocab_sizes"));
	assert(!sf_is_ple_metadata_canonical("blk.1.ple_key.weight"));

	const std::string qwen4_cfg = R"({
		"model_type": "qwen4_moe",
		"text_config": {
			"model_type": "qwen4_moe_text",
			"hidden_size": 128,
			"num_hidden_layers": 2,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 32,
			"vocab_size": 256,
			"num_experts": 4,
			"num_experts_per_tok": 2,
			"moe_intermediate_size": 64,
			"ple_layer_ids": [2],
			"ple_embed_dim": 128,
			"heads_per_ngram": 2,
			"ngram_size": 3
		}
	})";

	/* 1. Valid I64 / U64 / I32 extraction populates cfg.ple_* and preserves raw_tensors(). */
	{
		TempDir dir;
		write_bytes(dir.path + "/config.json", qwen4_cfg);
		write_mini_safetensors(dir.path + "/model.safetensors",
		                       {
					       {"model.language_model.layers.1.ple.ple_embedding."
		                                "layer_multipliers",
		                                "I64",
		                                {3u},
		                                encode_int_vec<int64_t>({11, 29, 47})},
					       {"model.language_model.layers.1.ple.ple_embedding."
		                                "ngram_heads_offsets",
		                                "U64",
		                                {4u},
		                                encode_int_vec<uint64_t>({0u, 100u, 250u, 500u})},
					       {"model.language_model.layers.1.ple.ple_embedding."
		                                "ngram_heads_vocab_sizes",
		                                "I32",
		                                {4u},
		                                encode_int_vec<int32_t>({100, 150, 250, 300})},
				       });

		SafetensorsHfArchive arch;
		std::string err;
		assert(arch.open(dir.path, &err) == 0);
		assert(arch.config().ple_layers == (std::vector<uint32_t>{1u}));
		assert(arch.config().ple_layer_multipliers ==
		       (std::vector<uint64_t>{11u, 29u, 47u}));
		assert(arch.config().ple_head_offsets ==
		       (std::vector<uint32_t>{0u, 100u, 250u, 500u}));
		assert(arch.config().ple_head_vocab_sizes ==
		       (std::vector<uint32_t>{100u, 150u, 250u, 300u}));
		/* Raw entries stay visible for safetensors copy/quantize tools. */
		assert(arch.raw_tensors().count("model.language_model.layers.1.ple.ple_embedding."
		                                "layer_multipliers") == 1u);
	}

	/* 2. Negative multiplier fails cleanly with -EINVAL. */
	{
		TempDir dir;
		write_bytes(dir.path + "/config.json", qwen4_cfg);
		write_mini_safetensors(dir.path + "/model.safetensors",
		                       {
					       {"model.language_model.layers.1.ple.ple_embedding."
		                                "layer_multipliers",
		                                "I64",
		                                {3u},
		                                encode_int_vec<int64_t>({11, -1, 47})},
				       });
		SafetensorsHfArchive arch;
		std::string err;
		assert(arch.open(dir.path, &err) == -EINVAL);
	}

	/* 3. Zero head vocab size fails cleanly with -EINVAL. */
	{
		TempDir dir;
		write_bytes(dir.path + "/config.json", qwen4_cfg);
		write_mini_safetensors(dir.path + "/model.safetensors",
		                       {
					       {"model.language_model.layers.1.ple.ple_embedding."
		                                "ngram_heads_vocab_sizes",
		                                "I64",
		                                {2u},
		                                encode_int_vec<int64_t>({100, 0})},
				       });
		SafetensorsHfArchive arch;
		std::string err;
		assert(arch.open(dir.path, &err) == -EINVAL);
	}

	/* 4. Wrong PLE layer mismatch fails cleanly with -EINVAL. */
	{
		TempDir dir;
		write_bytes(dir.path + "/config.json", qwen4_cfg);
		write_mini_safetensors(dir.path + "/model.safetensors",
		                       {
					       {"model.language_model.layers.0.ple.ple_embedding."
		                                "layer_multipliers",
		                                "I64",
		                                {3u},
		                                encode_int_vec<int64_t>({11, 29, 47})},
				       });
		SafetensorsHfArchive arch;
		std::string err;
		assert(arch.open(dir.path, &err) == -EINVAL);
	}

	/* 5. Empty cfg.ple_layers enforces cross-map layer-set consistency across PLE maps. */
	{
		const std::string qwen4_no_ple_ids = R"({
			"model_type": "qwen4_moe",
			"text_config": {
				"model_type": "qwen4_moe_text",
				"hidden_size": 128,
				"num_hidden_layers": 2,
				"num_attention_heads": 4,
				"num_key_value_heads": 2,
				"head_dim": 32,
				"vocab_size": 256,
				"num_experts": 4,
				"num_experts_per_tok": 2,
				"moe_intermediate_size": 64,
				"ple_embed_dim": 128,
				"heads_per_ngram": 2,
				"ngram_size": 3
			}
		})";
		TempDir dir;
		write_bytes(dir.path + "/config.json", qwen4_no_ple_ids);
		write_mini_safetensors(dir.path + "/model.safetensors",
		                       {
					       {"model.language_model.layers.0.ple.ple_embedding."
		                                "ngram_heads_offsets",
		                                "I64",
		                                {2u},
		                                encode_int_vec<int64_t>({0, 100})},
					       {"model.language_model.layers.1.ple.ple_embedding."
		                                "ngram_heads_offsets",
		                                "I64",
		                                {2u},
		                                encode_int_vec<int64_t>({0, 100})},
					       {"model.language_model.layers.0.ple.ple_embedding."
		                                "ngram_heads_vocab_sizes",
		                                "I64",
		                                {2u},
		                                encode_int_vec<int64_t>({100, 150})},
				       });
		SafetensorsHfArchive arch;
		std::string err;
		assert(arch.open(dir.path, &err) == -EINVAL);
	}

	std::printf("  [PASS] sf_extract_ple_metadata\n");
}

} /* namespace */

int main()
{
	test_apply_f32_transform();
	test_materialize_direct();
	test_classify_common_unquantized();
	test_concat_stacked_experts_and_key();
	test_materialize_stacked_experts_direct();
	test_materialize_stacked_expert_bundle();
	test_mmap_archive_roundtrip();
	test_safetensors_recipe_store();
	test_ple_metadata_extraction();
	std::printf("[PASS] test_safetensors_hf: all shared safetensors_hf helper checks passed\n");
	return 0;
}
