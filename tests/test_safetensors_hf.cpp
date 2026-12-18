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

#include "ggml_dequant.h"
#include "model_config.h"
#include "safetensors_hf.h"

#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

} /* namespace */

int main()
{
	test_apply_f32_transform();
	test_materialize_direct();
	test_classify_common_unquantized();
	test_concat_stacked_experts_and_key();
	test_mmap_archive_roundtrip();
	std::printf("[PASS] test_safetensors_hf: all shared safetensors_hf helper checks passed\n");
	return 0;
}
