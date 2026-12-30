#include "backend/hip_mock/hip_mock_harness.h"

#include "base/json.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <unistd.h>

namespace cinder::hip_mock_test
{

int g_failures = 0;

TempFile::TempFile()
{
	char tmpl[] = "/tmp/cinder_hip_mock_XXXXXX";
	int fd = ::mkstemp(tmpl);
	if (fd >= 0) {
		::close(fd);
		path = tmpl;
	}
}

TempFile::~TempFile()
{
	if (!path.empty())
		::unlink(path.c_str());
}

bool TempFile::write_bytes(const void *data, size_t n) const
{
	int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
	if (fd < 0)
		return false;
	size_t off = 0;
	while (off < n) {
		ssize_t w = ::write(fd, static_cast<const uint8_t *>(data) + off, n - off);
		if (w <= 0) {
			::close(fd);
			return false;
		}
		off += static_cast<size_t>(w);
	}
	::close(fd);
	return true;
}

TempDir::TempDir(const char *tag)
{
	std::string tmpl = std::string("/tmp/cinder_hip_mlx_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *d = ::mkdtemp(buf.data());
	if (d)
		path = d;
}

TempDir::~TempDir()
{
	if (!path.empty()) {
		std::error_code ec;
		fs::remove_all(path, ec);
	}
}

uint16_t hip_test_f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t hip_test_f32_to_f16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	uint32_t sign = (u >> 16) & 0x8000u;
	int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = (u >> 13) & 0x03FFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

void write_mlx_safetensors(const fs::path &path, const std::vector<MlxSfTensor> &tensors)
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
	for (const auto &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
}

void write_mlx_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void add_mlx_float_tensor(std::vector<MlxSfTensor> &list, const std::string &name,
                          const std::vector<uint64_t> &shape, const std::vector<float> &vals,
                          const std::string &dtype)
{
	MlxSfTensor t;
	t.name = name;
	t.dtype = dtype;
	t.shape = shape;
	if (dtype == "F32") {
		t.bytes.resize(vals.size() * 4u);
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	} else if (dtype == "F16") {
		t.bytes.resize(vals.size() * 2u);
		for (size_t i = 0; i < vals.size(); i++) {
			uint16_t h = hip_test_f32_to_f16(vals[i]);
			std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
		}
	} else {
		t.bytes.resize(vals.size() * 2u);
		for (size_t i = 0; i < vals.size(); i++) {
			uint16_t h = hip_test_f32_to_bf16(vals[i]);
			std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
		}
	}
	list.push_back(std::move(t));
}

void add_mlx_affine_tensor(std::vector<MlxSfTensor> &list, const std::string &stem,
                           const std::vector<uint64_t> &logical_shape, uint32_t bits,
                           uint32_t group_size, const std::string &scale_dtype,
                           const std::string &bias_dtype, std::mt19937 &rng)
{
	const uint64_t in_dim = logical_shape.back();
	uint64_t rows = 1u;
	for (size_t i = 0; i + 1u < logical_shape.size(); i++)
		rows *= logical_shape[i];
	const uint64_t w_cols = (in_dim >> 5) * bits;
	const uint64_t n_groups = in_dim / group_size;
	const uint64_t w_per_g = (group_size >> 5) * bits;

	std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
	std::vector<uint32_t> w_u32(static_cast<size_t>(rows * w_cols), 0u);
	std::vector<float> scales_f(static_cast<size_t>(rows * n_groups), 0.0f);
	std::vector<float> biases_f(static_cast<size_t>(rows * n_groups), 0.0f);
	const uint32_t qmax = (1u << bits) - 1u;

	for (uint64_t r = 0; r < rows; r++) {
		for (uint64_t g = 0; g < n_groups; g++) {
			float lo = 1e9f, hi = -1e9f;
			std::vector<float> vals(group_size);
			for (uint32_t i = 0; i < group_size; i++) {
				vals[i] = dist(rng);
				lo = std::min(lo, vals[i]);
				hi = std::max(hi, vals[i]);
			}
			const float sc = (hi > lo) ? ((hi - lo) / static_cast<float>(qmax)) : 1e-4f;
			const float bi = lo;
			scales_f[static_cast<size_t>(r * n_groups + g)] = sc;
			biases_f[static_cast<size_t>(r * n_groups + g)] = bi;
			for (uint32_t i = 0; i < group_size; i++) {
				int q = static_cast<int>(std::lround((vals[i] - bi) / sc));
				q = std::max(0, std::min(static_cast<int>(qmax), q));
				const uint64_t bit_off = static_cast<uint64_t>(i) * bits;
				const uint64_t w_off = r * w_cols + g * w_per_g + (bit_off >> 5);
				const uint32_t shift = static_cast<uint32_t>(bit_off & 31u);
				w_u32[static_cast<size_t>(w_off)] |=
					(static_cast<uint32_t>(q) << shift);
				if (shift + bits > 32u)
					w_u32[static_cast<size_t>(w_off + 1u)] |=
						(static_cast<uint32_t>(q) >> (32u - shift));
			}
		}
	}
	auto w_shape = logical_shape;
	w_shape.back() = w_cols;
	auto s_shape = logical_shape;
	s_shape.back() = n_groups;

	MlxSfTensor wt;
	wt.name = stem + ".weight";
	wt.dtype = "U32";
	wt.shape = w_shape;
	wt.bytes.resize(w_u32.size() * 4u);
	std::memcpy(wt.bytes.data(), w_u32.data(), wt.bytes.size());
	list.push_back(std::move(wt));

	add_mlx_float_tensor(list, stem + ".scales", s_shape, scales_f, scale_dtype);
	add_mlx_float_tensor(list, stem + ".biases", s_shape, biases_f, bias_dtype);
}

void write_mlx_tiny_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue model = JsonValue::make_object();
	model["type"] = "BPE";
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue root = JsonValue::make_object();
	root["model"] = std::move(model);
	write_mlx_text(dir / "tokenizer.json", json_stringify(root));
}

/* -------------------------------------------------------------------------- */
/* Stage 1A shared helpers: mock launch log + token-grouped MoE sequence check  */
/* -------------------------------------------------------------------------- */

/* Route table (MoeRouteHeader + int32 expert ids + float weights, token-major) at cpu_base + route_off. */
void write_moe_route(void *cpu_base, size_t route_off, uint32_t n_tokens, uint32_t top_k,
                     uint32_t n_exp)
{
	uint8_t *p = static_cast<uint8_t *>(cpu_base) + route_off;
	MoeRouteHeader hdr{};
	hdr.n_tokens = n_tokens;
	hdr.top_k = top_k;
	hdr.n_active_remote = n_tokens * top_k;
	std::memcpy(p, &hdr, sizeof(hdr));
	p += sizeof(hdr);
	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	std::vector<float> weights(ids.size(), 1.0f / static_cast<float>(top_k));
	for (uint32_t t = 0u; t < n_tokens; t++) {
		for (uint32_t k = 0u; k < top_k; k++)
			ids[static_cast<size_t>(t) * top_k + k] =
				static_cast<int32_t>((t + 3u * k) % n_exp);
	}
	std::memcpy(p, ids.data(), ids.size() * sizeof(int32_t));
	p += ids.size() * sizeof(int32_t);
	std::memcpy(p, weights.data(), weights.size() * sizeof(float));
}

/* True for the MoE expert-path kernels (router and shared-expert kernels excluded). */
bool wmma_is_moe_expert_kernel(const char *name)
{
	static const char *const kPrefixes[] = {"moe_group", "moe_gather", "moe_ungroup",
	                                        "moe_gate_up", "moe_down"};
	for (const char *p : kPrefixes) {
		if (std::strncmp(name, p, std::strlen(p)) == 0)
			return true;
	}
	return false;
}

std::vector<mock_hip_launch_record> wmma_moe_launches(const mock_hip_state *st)
{
	std::vector<mock_hip_launch_record> out;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (wmma_is_moe_expert_kernel(st->launch_log[i].name))
			out.push_back(st->launch_log[i]);
	}
	return out;
}

std::string wmma_launch_names(const std::vector<mock_hip_launch_record> &v)
{
	std::string s;
	for (const auto &r : v) {
		if (!s.empty())
			s += ",";
		s += r.name;
	}
	return s;
}

/*
 * The mock log must hold exactly the token-grouped MoE pipeline, in stream order and with the bounded
 * grids: moe_group_tokens (1 workgroup) -> moe_gather_sorted_x (one block per routed slot) ->
 * grouped gate/up (gy = max_tiles) -> grouped down (gy = max_tiles) -> moe_ungroup_weighted_reduce.
 */
bool wmma_grouped_sequence_ok(const mock_hip_state *st, const std::string &gu_name,
                              const std::string &dn_name, uint32_t gu_gx, uint32_t dn_gx,
                              uint32_t max_tiles, uint32_t n_tokens, uint32_t top_k,
                              uint32_t d_model)
{
	struct Want {
		std::string name;
		unsigned int gx, gy, bx;
	};
	const Want want[5] = {
		{"moe_group_tokens", 1u, 1u, 256u},
		{"moe_gather_sorted_x", n_tokens * top_k, 1u, 256u},
		{gu_name, gu_gx, max_tiles, 128u},
		{dn_name, dn_gx, max_tiles, 128u},
		{"moe_ungroup_weighted_reduce", (d_model + 255u) / 256u, n_tokens, 256u},
	};
	const auto v = wmma_moe_launches(st);
	if (v.size() != 5u) {
		std::fprintf(stderr, "  expected 5 MoE expert launches, saw %zu: %s\n", v.size(),
		             wmma_launch_names(v).c_str());
		return false;
	}
	for (size_t i = 0u; i < 5u; i++) {
		const mock_hip_launch_record &r = v[i];
		if (want[i].name != r.name || want[i].gx != r.gx || want[i].gy != r.gy ||
		    r.gz != 1u || want[i].bx != r.bx || r.by != 1u || r.bz != 1u) {
			std::fprintf(stderr,
			             "  MoE launch %zu: expected %s grid (%u,%u,1) block (%u,1,1); "
			             "saw %s grid (%u,%u,%u) block (%u,%u,%u)\n",
			             i, want[i].name.c_str(), want[i].gx, want[i].gy, want[i].bx,
			             r.name, r.gx, r.gy, r.gz, r.bx, r.by, r.bz);
			return false;
		}
	}
	return true;
}

/* Per-token MoE path: exactly the gate/up and down kernels, never a grouped / sort / gather kernel. */
bool wmma_per_token_sequence_ok(const mock_hip_state *st, const std::string &gu_name,
                                const std::string &dn_name)
{
	const std::string got = wmma_launch_names(wmma_moe_launches(st));
	if (got == gu_name + "," + dn_name)
		return true;
	std::fprintf(stderr, "  expected per-token MoE launches %s,%s; saw %s\n", gu_name.c_str(),
	             dn_name.c_str(), got.c_str());
	return false;
}

void add_fp8_tensor_2d(std::vector<MlxSfTensor> &list, const std::string &stem, uint32_t R,
                       uint32_t K, Fp8TestScaleMode mode, uint32_t tile_r, uint32_t tile_k,
                       const std::string &scale_dtype, std::mt19937 &rng)
{
	std::uniform_int_distribution<int> byte_dist(0, 126); /* finite positive FP8 E4M3FN */
	MlxSfTensor wt;
	wt.name = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {R, K};
	wt.bytes.resize(static_cast<size_t>(R) * static_cast<size_t>(K));
	for (auto &b : wt.bytes)
		b = static_cast<uint8_t>(byte_dist(rng));
	list.push_back(std::move(wt));

	if (mode == Fp8TestScaleMode::Tiled2D) {
		const uint32_t sr = (R + tile_r - 1u) / tile_r;
		const uint32_t sk = (K + tile_k - 1u) / tile_k;
		std::vector<float> sc(static_cast<size_t>(sr) * static_cast<size_t>(sk), 0.125f);
		add_mlx_float_tensor(list, stem + ".weight_scale_inv", {sr, sk}, sc, scale_dtype);
	} else if (mode == Fp8TestScaleMode::OutputVec) {
		std::vector<float> sc(R, 0.25f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {R}, sc, scale_dtype);
	} else {
		std::vector<float> sc(1u, 0.5f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {1u}, sc, scale_dtype);
	}
}

void add_fp8_tensor_3d(std::vector<MlxSfTensor> &list, const std::string &stem, uint32_t E,
                       uint32_t R, uint32_t K, Fp8TestScaleMode mode, uint32_t tile_r,
                       uint32_t tile_k, const std::string &scale_dtype, std::mt19937 &rng)
{
	std::uniform_int_distribution<int> byte_dist(0, 126);
	MlxSfTensor wt;
	wt.name = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {E, R, K};
	wt.bytes.resize(static_cast<size_t>(E) * static_cast<size_t>(R) * static_cast<size_t>(K));
	for (auto &b : wt.bytes)
		b = static_cast<uint8_t>(byte_dist(rng));
	list.push_back(std::move(wt));

	if (mode == Fp8TestScaleMode::Tiled2D) {
		const uint32_t sr = (R + tile_r - 1u) / tile_r;
		const uint32_t sk = (K + tile_k - 1u) / tile_k;
		std::vector<float> sc(static_cast<size_t>(E) * sr * sk, 0.125f);
		add_mlx_float_tensor(list, stem + ".weight_scale_inv", {E, sr, sk}, sc,
		                     scale_dtype);
	} else if (mode == Fp8TestScaleMode::OutputVec) {
		std::vector<float> sc(static_cast<size_t>(E) * R, 0.25f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {E, R}, sc, scale_dtype);
	} else if (mode == Fp8TestScaleMode::InputVecPerExpert) {
		std::vector<float> sc(E, 0.5f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {E}, sc, scale_dtype);
	} else {
		std::vector<float> sc(1u, 0.5f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {1u}, sc, scale_dtype);
	}
}

void add_hip_test_nvfp4_2d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t R,
                           uint64_t K, bool with_global, bool with_input, std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(0x08u, 0x3Fu);
	std::vector<uint8_t> w(static_cast<size_t>(R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(R * (K / 16u)));
	for (uint8_t &v : w)
		v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s)
		v = static_cast<uint8_t>(sdist(rng));
	list.push_back(MlxSfTensor{stem + ".weight", "U8", {R, K / 2u}, std::move(w)});
	list.push_back(MlxSfTensor{stem + ".weight_scale", "F8_E4M3", {R, K / 16u}, std::move(s)});
	if (with_global)
		add_mlx_float_tensor(list, stem + ".weight_scale_2", {1u}, {0.5f}, "F32");
	if (with_input)
		add_mlx_float_tensor(list, stem + ".input_scale", {1u}, {0.25f}, "F32");
}

void add_hip_test_nvfp4_3d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t E,
                           uint64_t R, uint64_t K, bool per_exp_global, bool with_input,
                           std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(0x08u, 0x3Fu);
	std::vector<uint8_t> w(static_cast<size_t>(E * R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(E * R * (K / 16u)));
	for (uint8_t &v : w)
		v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s)
		v = static_cast<uint8_t>(sdist(rng));
	list.push_back(MlxSfTensor{stem + ".weight", "U8", {E, R, K / 2u}, std::move(w)});
	list.push_back(
		MlxSfTensor{stem + ".weight_scale", "F8_E4M3", {E, R, K / 16u}, std::move(s)});
	if (per_exp_global)
		add_mlx_float_tensor(list, stem + ".weight_scale_2", {E},
		                     std::vector<float>(static_cast<size_t>(E), 0.5f), "F32");
	else
		add_mlx_float_tensor(list, stem + ".weight_scale_2", {1u}, {0.5f}, "F32");
	if (with_input) {
		if (per_exp_global)
			add_mlx_float_tensor(list, stem + ".input_scale", {E},
			                     std::vector<float>(static_cast<size_t>(E), 0.25f),
			                     "F32");
		else
			add_mlx_float_tensor(list, stem + ".input_scale", {1u}, {0.25f}, "F32");
	}
}

void add_hip_test_mxfp4_2d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t R,
                           uint64_t K, bool use_blocks_3d, std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(120u, 126u);
	std::vector<uint8_t> w(static_cast<size_t>(R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(R * (K / 32u)));
	for (uint8_t &v : w)
		v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s)
		v = static_cast<uint8_t>(sdist(rng));
	if (use_blocks_3d) {
		list.push_back(
			MlxSfTensor{stem + ".blocks", "U8", {R, K / 32u, 16u}, std::move(w)});
		list.push_back(MlxSfTensor{stem + ".scales", "U8", {R, K / 32u}, std::move(s)});
	} else {
		list.push_back(MlxSfTensor{stem + ".weight", "U8", {R, K / 2u}, std::move(w)});
		list.push_back(
			MlxSfTensor{stem + ".weight_scale", "U8", {R, K / 32u}, std::move(s)});
	}
}

void add_hip_test_mxfp4_3d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t E,
                           uint64_t R, uint64_t K, bool use_blocks_4d, std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(120u, 126u);
	std::vector<uint8_t> w(static_cast<size_t>(E * R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(E * R * (K / 32u)));
	for (uint8_t &v : w)
		v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s)
		v = static_cast<uint8_t>(sdist(rng));
	if (use_blocks_4d) {
		list.push_back(
			MlxSfTensor{stem + ".blocks", "U8", {E, R, K / 32u, 16u}, std::move(w)});
		list.push_back(MlxSfTensor{stem + ".scales", "U8", {E, R, K / 32u}, std::move(s)});
	} else {
		list.push_back(MlxSfTensor{stem + ".weight", "U8", {E, R, K / 2u}, std::move(w)});
		list.push_back(
			MlxSfTensor{stem + ".weight_scale", "U8", {E, R, K / 32u}, std::move(s)});
	}
}

bool mock_log_has_kernel(const mock_hip_state *st, const char *name)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			return true;
	}
	return false;
}

/* Launch or graph-node records as plain values (the logs are overwritten by the next test). */
std::vector<NodeView> view_records(const mock_hip_launch_record *recs, int n)
{
	std::vector<NodeView> out;
	for (int i = 0; i < n; i++) {
		NodeView v;
		v.name = recs[i].name;
		v.g[0] = recs[i].gx;
		v.g[1] = recs[i].gy;
		v.g[2] = recs[i].gz;
		v.b[0] = recs[i].bx;
		v.b[1] = recs[i].by;
		v.b[2] = recs[i].bz;
		v.n_args = recs[i].n_args;
		for (int k = 0; k < recs[i].n_args; k++)
			v.a[k] = recs[i].args[k];
		out.push_back(std::move(v));
	}
	return out;
}

std::vector<NodeView> host_launches(const mock_hip_state *s)
{
	return view_records(s->launch_log, s->launch_log_count);
}

std::vector<NodeView> graph_nodes(const mock_hip_state *s)
{
	return view_records(s->graph_node_log, s->graph_node_log_count);
}

/* The eager kernel an indirect decode kernel stands in for. */
std::string legacy_kernel_name(const std::string &name)
{
	const std::string suffix = "_ind";
	if (name.size() > suffix.size() &&
	    name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
		return name.substr(0, name.size() - suffix.size());
	return name;
}

int count_kernel(const std::vector<NodeView> &v, const char *name)
{
	int n = 0;
	for (const NodeView &k : v) {
		if (k.name == name)
			n++;
	}
	return n;
}

/* The device-side DecodeStepArgs of the last upload (the mock's "device" pointers are host pointers). */
const DecodeStepArgs *uploaded_step_args(const mock_hip_state *s)
{
	for (int i = s->copy_log_count - 1; i >= 0; i--) {
		const mock_hip_copy_record &c = s->copy_log[i];
		if (c.kind == MOCK_HIP_COPY_H2D && c.bytes == sizeof(DecodeStepArgs))
			return static_cast<const DecodeStepArgs *>(c.dst);
	}
	return nullptr;
}

} /* namespace cinder::hip_mock_test */
