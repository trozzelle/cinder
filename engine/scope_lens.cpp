/*
 * Cinder Scope: engine/scope_lens.cpp
 *
 * Logit lens, Jacobian lens (J-lens) loader & transform, lens layer schedules,
 * and lightweight single-file safetensors F32/F16/BF16 I/O.
 */
#include "scope_lens.h"

#include "backend/common/backend.h"
#include "base/json.h"
#include "text/tokenizer.h"
#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace cinder::scope {

namespace {

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline float fp16_to_f32(uint16_t h)
{
	const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
	const uint32_t exp  = (h >> 10) & 0x1Fu;
	const uint32_t mant = h & 0x03FFu;
	uint32_t bits = 0u;
	if (exp == 0u) {
		if (mant == 0u) {
			bits = sign;
		} else {
			uint32_t m = mant;
			int32_t e = -14;
			while ((m & 0x0400u) == 0u) {
				m <<= 1;
				e--;
			}
			m &= 0x03FFu;
			bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
		}
	} else if (exp == 31u) {
		bits = sign | 0x7F800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}
	float f = 0.0f;
	std::memcpy(&f, &bits, sizeof(f));
	return f;
}

inline float bf16_to_f32(uint16_t b)
{
	const uint32_t bits = static_cast<uint32_t>(b) << 16;
	float f = 0.0f;
	std::memcpy(&f, &bits, sizeof(f));
	return f;
}

bool parse_layer_key(const std::string &key, uint32_t &layer_out, bool &is_bias_out)
{
	/*
	 * Accept common J-lens tensor naming conventions:
	 *   layer.<L>.weight / layer.<L>.bias
	 *   layers.<L>.weight / layers.<L>.bias
	 *   J.<L> / b.<L>
	 *   jacobian.<L> / bias.<L>
	 *   L<L>.weight / L<L>.bias
	 *   w_<L> / b_<L>
	 */
	auto parse_u32 = [](const std::string &s, uint32_t &val) -> bool {
		if (s.empty())
			return false;
		uint64_t acc = 0u;
		for (char c : s) {
			if (c < '0' || c > '9')
				return false;
			acc = acc * 10u + static_cast<uint64_t>(c - '0');
			if (acc > 100000u)
				return false;
		}
		val = static_cast<uint32_t>(acc);
		return true;
	};

	auto check_prefix_suffix = [&](const std::string &pref, const std::string &suf, bool is_bias) -> bool {
		if (key.size() <= pref.size() + suf.size())
			return false;
		if (key.compare(0u, pref.size(), pref) != 0)
			return false;
		if (!suf.empty() && key.compare(key.size() - suf.size(), suf.size(), suf) != 0)
			return false;
		const std::string mid = key.substr(pref.size(), key.size() - pref.size() - suf.size());
		if (!parse_u32(mid, layer_out))
			return false;
		is_bias_out = is_bias;
		return true;
	};

	if (check_prefix_suffix("layer.", ".weight", false)) return true;
	if (check_prefix_suffix("layer.", ".bias", true)) return true;
	if (check_prefix_suffix("layers.", ".weight", false)) return true;
	if (check_prefix_suffix("layers.", ".bias", true)) return true;
	if (check_prefix_suffix("J.", "", false)) return true;
	if (check_prefix_suffix("J_", "", false)) return true;
	if (check_prefix_suffix("b.", "", true)) return true;
	if (check_prefix_suffix("jacobian.", "", false)) return true;
	if (check_prefix_suffix("jacobian_", "", false)) return true;
	if (check_prefix_suffix("bias.", "", true)) return true;
	if (check_prefix_suffix("bias_", "", true)) return true;
	if (check_prefix_suffix("L", ".weight", false)) return true;
	if (check_prefix_suffix("L", ".bias", true)) return true;
	if (check_prefix_suffix("w_", "", false)) return true;
	if (check_prefix_suffix("b_", "", true)) return true;
	return false;
}

} /* namespace */

int read_scope_safetensors(const std::string &path,
			   std::map<std::string, ScopeTensor> &out_tensors,
			   std::string *err)
{
	out_tensors.clear();
	std::ifstream ifs(path, std::ios::binary | std::ios::ate);
	if (!ifs) {
		set_err(err, "failed to open safetensors file: " + path);
		return -ENOENT;
	}
	const std::streamoff file_sz_off = ifs.tellg();
	if (file_sz_off < 8) {
		set_err(err, "safetensors file too small: " + path);
		return -EINVAL;
	}
	const uint64_t file_sz = static_cast<uint64_t>(file_sz_off);
	ifs.seekg(0, std::ios::beg);

	uint64_t hdr_len = 0u;
	if (!ifs.read(reinterpret_cast<char *>(&hdr_len), sizeof(hdr_len))) {
		set_err(err, "failed to read safetensors header length");
		return -EIO;
	}
	/* Reject absurdly large headers (> 64 MiB) or headers past EOF. */
	if (hdr_len == 0u || hdr_len > (64ull << 20) || hdr_len > file_sz - 8u) {
		set_err(err, "invalid safetensors header length");
		return -EINVAL;
	}

	std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
	if (!ifs.read(hdr_json.data(), static_cast<std::streamsize>(hdr_len))) {
		set_err(err, "failed to read safetensors header JSON");
		return -EIO;
	}

	JsonValue root;
	std::string jerr;
	if (json_parse(hdr_json, root, &jerr) != 0 || !root.is_object()) {
		set_err(err, "malformed safetensors header JSON: " + jerr);
		return -EINVAL;
	}

	const uint64_t data_base = 8u + hdr_len;
	const uint64_t data_len  = file_sz - data_base;

	for (const auto &kv : root.as_object()) {
		if (kv.first == "__metadata__")
			continue;
		if (!kv.second.is_object()) {
			set_err(err, "malformed tensor entry in safetensors: " + kv.first);
			return -EINVAL;
		}
		const JsonValue *dt_v  = kv.second.find("dtype");
		const JsonValue *sh_v  = kv.second.find("shape");
		const JsonValue *off_v = kv.second.find("data_offsets");
		if (!dt_v || !dt_v->is_string() ||
		    !sh_v || !sh_v->is_array() ||
		    !off_v || !off_v->is_array() || off_v->as_array().size() != 2u) {
			set_err(err, "incomplete tensor entry in safetensors: " + kv.first);
			return -EINVAL;
		}

		const std::string &dtype = dt_v->as_string();
		size_t elem_bytes = 0u;
		if (dtype == "F32")
			elem_bytes = 4u;
		else if (dtype == "F16" || dtype == "BF16")
			elem_bytes = 2u;
		else {
			set_err(err, "unsupported safetensors dtype '" + dtype + "' for " + kv.first);
			return -ENOTSUP;
		}

		ScopeTensor tensor;
		uint64_t n_elems = 1u;
		for (const auto &dim_v : sh_v->as_array()) {
			if (!dim_v.is_number() || dim_v.as_int() < 0) {
				set_err(err, "invalid shape dimension for " + kv.first);
				return -EINVAL;
			}
			const uint64_t d = static_cast<uint64_t>(dim_v.as_int());
			if (d > 0u && n_elems > std::numeric_limits<uint64_t>::max() / d) {
				set_err(err, "shape overflow for " + kv.first);
				return -EOVERFLOW;
			}
			n_elems *= d;
			tensor.shape.push_back(d);
		}
		if (n_elems > (1ull << 30)) {
			set_err(err, "tensor exceeds 1B element safety limit: " + kv.first);
			return -EOVERFLOW;
		}

		const int64_t off0_s = off_v->as_array()[0].as_int(-1);
		const int64_t off1_s = off_v->as_array()[1].as_int(-1);
		if (off0_s < 0 || off1_s < off0_s) {
			set_err(err, "invalid data_offsets for " + kv.first);
			return -EINVAL;
		}
		const uint64_t off0 = static_cast<uint64_t>(off0_s);
		const uint64_t off1 = static_cast<uint64_t>(off1_s);
		if (off1 > data_len) {
			set_err(err, "data_offsets out of bounds for " + kv.first);
			return -EINVAL;
		}
		const uint64_t expected_bytes = n_elems * static_cast<uint64_t>(elem_bytes);
		if (off1 - off0 != expected_bytes) {
			set_err(err, "data_offsets byte count mismatch for " + kv.first);
			return -EINVAL;
		}

		tensor.data.resize(static_cast<size_t>(n_elems));
		if (expected_bytes > 0u) {
			ifs.seekg(static_cast<std::streamoff>(data_base + off0), std::ios::beg);
			if (dtype == "F32") {
				if (!ifs.read(reinterpret_cast<char *>(tensor.data.data()),
					      static_cast<std::streamsize>(expected_bytes))) {
					set_err(err, "failed to read F32 tensor data: " + kv.first);
					return -EIO;
				}
			} else {
				std::vector<uint16_t> raw(static_cast<size_t>(n_elems));
				if (!ifs.read(reinterpret_cast<char *>(raw.data()),
					      static_cast<std::streamsize>(expected_bytes))) {
					set_err(err, "failed to read 16-bit tensor data: " + kv.first);
					return -EIO;
				}
				if (dtype == "F16") {
					for (size_t i = 0u; i < raw.size(); i++)
						tensor.data[i] = fp16_to_f32(raw[i]);
				} else {
					for (size_t i = 0u; i < raw.size(); i++)
						tensor.data[i] = bf16_to_f32(raw[i]);
				}
			}
		}

		out_tensors.emplace(kv.first, std::move(tensor));
	}

	return 0;
}

int write_scope_safetensors(const std::string &path,
			    const std::map<std::string, ScopeTensor> &tensors,
			    std::string *err)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t cursor = 0u;
	for (const auto &kv : tensors) {
		uint64_t n_elems = 1u;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : kv.second.shape) {
			sh.push_back(JsonValue(static_cast<int64_t>(d)));
			n_elems *= d;
		}
		if (n_elems != kv.second.data.size()) {
			set_err(err, "tensor data size does not match shape for " + kv.first);
			return -EINVAL;
		}
		const uint64_t n_bytes = n_elems * sizeof(float);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(cursor)));
		offs.push_back(JsonValue(static_cast<int64_t>(cursor + n_bytes)));
		cursor += n_bytes;

		JsonValue entry = JsonValue::make_object();
		entry["dtype"]        = JsonValue("F32");
		entry["shape"]        = std::move(sh);
		entry["data_offsets"] = std::move(offs);
		hdr[kv.first]         = std::move(entry);
	}

	const std::string hdr_str = json_stringify(hdr);
	const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
	const std::string tmp_path = path + ".tmp";
	std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
	if (!ofs) {
		set_err(err, "failed to open safetensors output: " + tmp_path);
		return -errno;
	}
	ofs.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
	ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const auto &kv : tensors) {
		if (!kv.second.data.empty()) {
			ofs.write(reinterpret_cast<const char *>(kv.second.data.data()),
				  static_cast<std::streamsize>(kv.second.data.size() * sizeof(float)));
		}
	}
	ofs.flush();
	if (!ofs.good()) {
		ofs.close();
		std::remove(tmp_path.c_str());
		set_err(err, "failed to write safetensors payload: " + tmp_path);
		return -EIO;
	}
	ofs.close();
	if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
		const int rc = -errno;
		std::remove(tmp_path.c_str());
		set_err(err, "failed to rename safetensors output into place");
		return rc;
	}
	return 0;
}

std::vector<LensStepSpec> build_lens_steps(uint32_t n_layers)
{
	std::vector<LensStepSpec> steps;
	if (n_layers == 0u)
		return steps;

	auto sample_layers = [&](uint32_t target) -> std::vector<uint32_t> {
		const uint32_t count = std::min(std::max<uint32_t>(1u, target), n_layers);
		std::vector<uint32_t> out;
		out.reserve(count);
		if (count == 1u) {
			out.push_back(n_layers - 1u);
			return out;
		}
		if (count == n_layers) {
			for (uint32_t l = 0u; l < n_layers; l++)
				out.push_back(l);
			return out;
		}
		for (uint32_t i = 0u; i < count; i++) {
			const double frac = static_cast<double>(i) / static_cast<double>(count - 1u);
			const uint32_t l = static_cast<uint32_t>(
				std::llround(frac * static_cast<double>(n_layers - 1u)));
			if (out.empty() || out.back() != l)
				out.push_back(l);
		}
		if (out.back() != n_layers - 1u)
			out.push_back(n_layers - 1u);
		return out;
	};

	const struct {
		const char *name;
		uint32_t    target;
	} kSpecs[3] = {
		{"small", 8u},
		{"medium", 16u},
		{"large", n_layers},
	};

	for (const auto &sp : kSpecs) {
		LensStepSpec step;
		step.name   = sp.name;
		step.layers = sample_layers(sp.target);
		step.n      = static_cast<uint32_t>(step.layers.size());
		steps.push_back(std::move(step));
	}
	return steps;
}

uint32_t LoadedJlens::fitted_layer_count() const
{
	uint32_t cnt = 0u;
	for (uint8_t h : has_layer) {
		if (h != 0u)
			cnt++;
	}
	return cnt;
}

int LoadedJlens::load_from_dir(const std::string &dir,
			       uint32_t expected_n_layers,
			       uint32_t expected_d_model,
			       std::string *err)
{
	namespace fs = std::filesystem;
	*this = LoadedJlens{};
	if (dir.empty() || expected_n_layers == 0u || expected_d_model == 0u) {
		set_err(err, "invalid J-lens load arguments");
		return -EINVAL;
	}

	const fs::path base(dir);
	fs::path st_path = base / "jlens.safetensors";
	if (!fs::exists(st_path)) {
		fs::path alt = base / "lens.safetensors";
		if (fs::exists(alt))
			st_path = alt;
	}
	if (!fs::exists(st_path)) {
		set_err(err, "no jlens.safetensors found in " + dir);
		return -ENOENT;
	}

	std::map<std::string, ScopeTensor> tensors;
	int rc = read_scope_safetensors(st_path.string(), tensors, err);
	if (rc != 0)
		return rc;

	LoadedJlens tmp;
	tmp.name     = base.filename().string();
	tmp.path     = dir;
	tmp.n_layers = expected_n_layers;
	tmp.d_model  = expected_d_model;
	tmp.weights.assign(expected_n_layers, {});
	tmp.biases.assign(expected_n_layers, {});
	tmp.has_layer.assign(expected_n_layers, 0u);

	/* Optional meta.json */
	const fs::path meta_path = base / "meta.json";
	if (fs::exists(meta_path)) {
		std::ifstream mfs(meta_path);
		if (mfs) {
			std::ostringstream ss;
			ss << mfs.rdbuf();
			JsonValue mj;
			if (json_parse(ss.str(), mj) == 0 && mj.is_object()) {
				if (const auto *v = mj.find("n_layers");
				    v && v->is_number() && v->as_int(-1) != static_cast<int64_t>(expected_n_layers)) {
					set_err(err, "J-lens meta.json n_layers mismatch");
					return -EINVAL;
				}
				if (const auto *v = mj.find("d_model");
				    v && v->is_number() && v->as_int(-1) != static_cast<int64_t>(expected_d_model)) {
					set_err(err, "J-lens meta.json d_model mismatch");
					return -EINVAL;
				}
				if (const auto *v = mj.find("name"); v && v->is_string() && !v->as_string().empty())
					tmp.name = v->as_string();
				if (const auto *v = mj.find("source"); v && v->is_string())
					tmp.source = v->as_string();
				if (const auto *v = mj.find("hf_model"); v && v->is_string())
					tmp.hf_model = v->as_string();
				if (const auto *v = mj.find("n_prompts"); v && v->is_number() && v->as_int() >= 0)
					tmp.n_prompts = static_cast<uint32_t>(v->as_int());
				if (const auto *v = mj.find("hit10"); v && v->is_number())
					tmp.hit10 = static_cast<float>(v->as_double());
				if (const auto *v = mj.find("edit_band"); v && v->is_array() && v->as_array().size() == 2u) {
					const int64_t lo = v->as_array()[0].as_int(-1);
					const int64_t hi = v->as_array()[1].as_int(-1);
					if (lo >= 0 && hi >= lo && hi < static_cast<int64_t>(expected_n_layers)) {
						tmp.has_edit_band = true;
						tmp.edit_band_lo  = static_cast<uint32_t>(lo);
						tmp.edit_band_hi  = static_cast<uint32_t>(hi);
					}
				}
			}
		}
	}

	const uint64_t d = expected_d_model;
	uint32_t loaded_layers = 0u;

	/* Support stacked 3D weights [L, d, d] (+ optional biases [L, d]).
	 * Returns: 1 = loaded, 0 = key absent, <0 = present with invalid shape. */
	auto load_stacked = [&](const std::string &w_key, const std::string &b_key) -> int {
		auto wit = tensors.find(w_key);
		if (wit == tensors.end())
			return 0;
		const auto &wt = wit->second;
		if (wt.shape.size() != 3u || wt.shape[0] == 0u ||
		    wt.shape[0] > expected_n_layers || wt.shape[1] != d || wt.shape[2] != d) {
			set_err(err, "J-lens stacked tensor shape mismatch for " + w_key);
			return -EINVAL;
		}
		const uint32_t L = static_cast<uint32_t>(wt.shape[0]);
		const size_t stride = static_cast<size_t>(d) * static_cast<size_t>(d);
		for (uint32_t l = 0u; l < L; l++) {
			tmp.weights[l].assign(wt.data.begin() + static_cast<ptrdiff_t>(l * stride),
					      wt.data.begin() + static_cast<ptrdiff_t>((l + 1u) * stride));
			tmp.has_layer[l] = 1u;
			loaded_layers++;
		}
		auto bit = tensors.find(b_key);
		if (bit != tensors.end()) {
			if (bit->second.shape.size() != 2u || bit->second.shape[0] != L || bit->second.shape[1] != d) {
				set_err(err, "J-lens stacked bias shape mismatch for " + b_key);
				return -EINVAL;
			}
			for (uint32_t l = 0u; l < L; l++) {
				tmp.biases[l].assign(
					bit->second.data.begin() + static_cast<ptrdiff_t>(l * d),
					bit->second.data.begin() + static_cast<ptrdiff_t>((l + 1u) * d));
			}
		}
		return 1;
	};

	int stacked_rc = load_stacked("weights", "biases");
	if (stacked_rc < 0)
		return stacked_rc;
	if (stacked_rc == 0) {
		stacked_rc = load_stacked("jacobians", "biases");
		if (stacked_rc < 0)
			return stacked_rc;
	}
	if (stacked_rc == 0) {
		for (const auto &kv : tensors) {
			uint32_t l = 0u;
			bool is_bias = false;
			if (!parse_layer_key(kv.first, l, is_bias))
				continue;
			if (l >= expected_n_layers) {
				set_err(err, "J-lens layer index " + std::to_string(l) +
						     " exceeds expected n_layers=" + std::to_string(expected_n_layers));
				return -EINVAL;
			}
			const auto &t = kv.second;
			if (!is_bias) {
				if (t.shape.size() != 2u || t.shape[0] != d || t.shape[1] != d) {
					set_err(err, "J-lens weight shape mismatch at layer " + std::to_string(l));
					return -EINVAL;
				}
				tmp.weights[l] = t.data;
				if (!tmp.has_layer[l]) {
					tmp.has_layer[l] = 1u;
					loaded_layers++;
				}
			} else {
				if (t.shape.size() != 1u || t.shape[0] != d) {
					set_err(err, "J-lens bias shape mismatch at layer " + std::to_string(l));
					return -EINVAL;
				}
				tmp.biases[l] = t.data;
			}
		}
	}

	if (loaded_layers == 0u) {
		set_err(err, "no compatible J-lens layer matrices found in " + st_path.string());
		return -EINVAL;
	}

	/* Default edit band (middle third of fitted layers) if meta.json omitted it. */
	if (!tmp.has_edit_band && expected_n_layers >= 3u) {
		tmp.has_edit_band = true;
		tmp.edit_band_lo  = expected_n_layers / 3u;
		tmp.edit_band_hi  = std::min(expected_n_layers - 1u, (2u * expected_n_layers) / 3u);
	}
	*this = std::move(tmp);
	return 0;
}

uint8_t quantize_prob_byte(float p)
{
	if (!std::isfinite(p) || p <= 0.0f)
		return 255u;
	if (p >= 1.0f)
		return 0u;
	const double raw = -std::log(static_cast<double>(p)) * 20.0;
	if (!std::isfinite(raw) || raw >= 254.0)
		return 254u;
	if (raw <= 0.0)
		return 0u;
	return static_cast<uint8_t>(std::lround(raw));
}

void extract_top10_lens_row(uint32_t layer,
			    const float *logits,
			    uint32_t vocab_size,
			    TokenLensRow &out)
{
	out = TokenLensRow{};
	out.layer = layer;
	for (uint32_t i = 0u; i < 10u; i++) {
		out.ids[i]        = -1;
		out.prob_bytes[i] = 255u;
	}
	if (!logits || vocab_size == 0u)
		return;

	float max_v = -std::numeric_limits<float>::infinity();
	for (uint32_t i = 0u; i < vocab_size; i++) {
		const float v = logits[i];
		if (std::isfinite(v) && v > max_v)
			max_v = v;
	}
	if (!std::isfinite(max_v))
		return;

	struct Candidate {
		int32_t id;
		float   logit;
	};
	const uint32_t k = std::min<uint32_t>(10u, vocab_size);
	Candidate top[10];
	uint32_t n_top = 0u;

	double sum_exp = 0.0;
	for (uint32_t i = 0u; i < vocab_size; i++) {
		const float v = logits[i];
		if (!std::isfinite(v))
			continue;
		sum_exp += std::exp(static_cast<double>(v - max_v));

		if (n_top < k) {
			uint32_t pos = n_top++;
			while (pos > 0u && top[pos - 1u].logit < v) {
				top[pos] = top[pos - 1u];
				pos--;
			}
			top[pos] = Candidate{static_cast<int32_t>(i), v};
		} else if (v > top[k - 1u].logit) {
			uint32_t pos = k - 1u;
			while (pos > 0u && top[pos - 1u].logit < v) {
				top[pos] = top[pos - 1u];
				pos--;
			}
			top[pos] = Candidate{static_cast<int32_t>(i), v};
		}
	}

	if (!(sum_exp > 0.0) || !std::isfinite(sum_exp))
		return;

	out.top_k = n_top;
	for (uint32_t r = 0u; r < n_top; r++) {
		const double p = std::exp(static_cast<double>(top[r].logit - max_v)) / sum_exp;
		out.ids[r]        = top[r].id;
		out.prob_bytes[r] = quantize_prob_byte(static_cast<float>(p));
	}
}

void apply_jlens_row(const LoadedJlens &jlens,
		     uint32_t layer,
		     const float *in_d,
		     float *out_d)
{
	if (!in_d || !out_d || jlens.d_model == 0u)
		return;
	const uint32_t d = jlens.d_model;
	const size_t expected_w = static_cast<size_t>(d) * static_cast<size_t>(d);
	if (layer >= jlens.n_layers || layer >= jlens.has_layer.size() || !jlens.has_layer[layer] ||
	    layer >= jlens.weights.size() || jlens.weights[layer].size() != expected_w) {
		if (out_d != in_d)
			std::memcpy(out_d, in_d, static_cast<size_t>(d) * sizeof(float));
		return;
	}
	std::vector<float> aliased_in;
	const float *src = in_d;
	if (in_d == out_d) {
		aliased_in.assign(in_d, in_d + d);
		src = aliased_in.data();
	}
	const float *W = jlens.weights[layer].data();
#ifdef __APPLE__
	cblas_sgemv(CblasRowMajor, CblasNoTrans,
		    static_cast<int>(d), static_cast<int>(d),
		    1.0f, W, static_cast<int>(d),
		    src, 1, 0.0f, out_d, 1);
#else
	for (uint32_t r = 0u; r < d; r++) {
		const float *wr = W + static_cast<size_t>(r) * d;
		float acc = 0.0f;
		for (uint32_t c = 0u; c < d; c++)
			acc += wr[c] * src[c];
		out_d[r] = acc;
	}
#endif
	if (layer < jlens.biases.size() && jlens.biases[layer].size() == d) {
		const float *b = jlens.biases[layer].data();
		for (uint32_t r = 0u; r < d; r++)
			out_d[r] += b[r];
	}
}

int compute_step_lens_rows(ComputeBackend &head_backend,
			   uint32_t d_model,
			   uint32_t residual_dim,
			   uint32_t vocab_size,
			   const ScopePlan &plan,
			   const ScopeStepCapture &capture,
			   const LoadedJlens *jlens,
			   std::vector<TokenLensRow> &lens_active,
			   std::vector<TokenLensRow> &lens_logit,
			   bool &lens_is_jlens)
{
	lens_active.clear();
	lens_logit.clear();
	lens_is_jlens = false;

	if ((plan.flags & kScopeCaptureLens) == 0u || plan.lens_layers.empty())
		return 0;
	if (d_model == 0u || residual_dim == 0u || vocab_size == 0u)
		return -EINVAL;
	if (capture.lens_captured.size() < plan.lens_layers.size() ||
	    capture.lens_hidden.size() < plan.lens_layers.size() * static_cast<size_t>(residual_dim))
		return 0;

	std::vector<uint32_t> captured_layers;
	std::vector<float> packed_res;
	captured_layers.reserve(plan.lens_layers.size());
	for (size_t i = 0u; i < plan.lens_layers.size(); i++) {
		if (!capture.lens_captured[i])
			continue;
		captured_layers.push_back(plan.lens_layers[i]);
		const float *src = capture.lens_hidden.data() + i * static_cast<size_t>(residual_dim);
		packed_res.insert(packed_res.end(), src, src + residual_dim);
	}
	const uint32_t n_cap = static_cast<uint32_t>(captured_layers.size());
	if (n_cap == 0u)
		return 0;

	ScopeCapability *scope = head_backend.scope_capability();
	if (!scope)
		return -ENOTSUP;

	std::vector<float> collapsed(static_cast<size_t>(n_cap) * d_model);
	int rc = scope->collapse_hc_hidden(packed_res.data(), n_cap, collapsed.data());
	if (rc != 0)
		return rc;

	bool use_jlens = (jlens != nullptr && jlens->loaded() && jlens->d_model == d_model);
	if (use_jlens) {
		for (uint32_t layer : captured_layers) {
			if (layer >= jlens->n_layers) {
				use_jlens = false;
				break;
			}
		}
	}
	const uint32_t proj_rows = use_jlens ? (2u * n_cap) : n_cap;
	std::vector<float> proj_in;
	if (use_jlens) {
		proj_in.resize(static_cast<size_t>(proj_rows) * d_model);
		std::memcpy(proj_in.data(), collapsed.data(), collapsed.size() * sizeof(float));
		for (uint32_t i = 0u; i < n_cap; i++) {
			apply_jlens_row(*jlens, captured_layers[i],
					collapsed.data() + static_cast<size_t>(i) * d_model,
					proj_in.data() + static_cast<size_t>(n_cap + i) * d_model);
		}
	} else {
		proj_in = std::move(collapsed);
	}

	std::vector<float> logits(static_cast<size_t>(proj_rows) * vocab_size);
	rc = scope->project_hidden_to_logits(proj_in.data(), proj_rows, logits.data());
	if (rc != 0)
		return rc;

	if (use_jlens) {
		lens_is_jlens = true;
		lens_logit.resize(n_cap);
		lens_active.resize(n_cap);
		for (uint32_t i = 0u; i < n_cap; i++) {
			extract_top10_lens_row(captured_layers[i],
					       logits.data() + static_cast<size_t>(i) * vocab_size,
					       vocab_size, lens_logit[i]);
			extract_top10_lens_row(captured_layers[i],
					       logits.data() + static_cast<size_t>(n_cap + i) * vocab_size,
					       vocab_size, lens_active[i]);
		}
	} else {
		lens_is_jlens = false;
		lens_active.resize(n_cap);
		for (uint32_t i = 0u; i < n_cap; i++) {
			extract_top10_lens_row(captured_layers[i],
					       logits.data() + static_cast<size_t>(i) * vocab_size,
					       vocab_size, lens_active[i]);
		}
	}
	return 0;
}

bool pack_lens10(const std::vector<TokenLensRow> &rows,
		 const Tokenizer &tok,
		 JsonValue &out)
{
	uint32_t max_k = 0u;
	for (const auto &r : rows)
		max_k = std::max(max_k, std::min<uint32_t>(r.top_k, 10u));
	if (rows.empty() || max_k == 0u)
		return false;

	JsonValue l_arr = JsonValue::make_array();
	JsonValue i_arr = JsonValue::make_array();
	JsonValue w_arr = JsonValue::make_array();
	JsonValue c_arr = JsonValue::make_array();
	JsonValue p_arr = JsonValue::make_array();

	std::unordered_map<int32_t, uint32_t> id_to_idx;
	auto intern_id = [&](int32_t tid) -> uint32_t {
		auto it = id_to_idx.find(tid);
		if (it != id_to_idx.end())
			return it->second;
		const uint32_t idx = static_cast<uint32_t>(i_arr.as_array().size());
		id_to_idx.emplace(tid, idx);
		i_arr.push_back(JsonValue(static_cast<int64_t>(tid)));
		w_arr.push_back(JsonValue(tok.decode_token(tid)));
		return idx;
	};

	/* First pass: intern all present tokens so index 0 is always valid for padding. */
	for (const auto &r : rows) {
		const uint32_t rk = std::min<uint32_t>(r.top_k, max_k);
		for (uint32_t j = 0u; j < rk; j++)
			(void)intern_id(r.ids[j]);
	}
	if (i_arr.as_array().empty())
		return false;

	for (const auto &r : rows) {
		l_arr.push_back(JsonValue(static_cast<int64_t>(r.layer)));
		const uint32_t rk = std::min<uint32_t>(r.top_k, max_k);
		for (uint32_t j = 0u; j < max_k; j++) {
			if (j < rk) {
				c_arr.push_back(JsonValue(static_cast<int64_t>(intern_id(r.ids[j]))));
				p_arr.push_back(JsonValue(static_cast<int64_t>(r.prob_bytes[j])));
			} else {
				c_arr.push_back(JsonValue(static_cast<int64_t>(0)));
				p_arr.push_back(JsonValue(static_cast<int64_t>(255)));
			}
		}
	}

	out      = JsonValue::make_object();
	out["l"] = std::move(l_arr);
	out["k"] = JsonValue(static_cast<int64_t>(max_k));
	out["i"] = std::move(i_arr);
	out["w"] = std::move(w_arr);
	out["c"] = std::move(c_arr);
	out["p"] = std::move(p_arr);
	return true;
}

bool pack_lens_top1(const std::vector<TokenLensRow> &rows,
		    const Tokenizer &tok,
		    JsonValue &out)
{
	out = JsonValue::make_array();
	for (const auto &r : rows) {
		if (r.top_k == 0u)
			continue;
		JsonValue entry = JsonValue::make_array();
		entry.push_back(JsonValue(static_cast<int64_t>(r.layer)));
		entry.push_back(JsonValue(static_cast<int64_t>(r.ids[0])));
		entry.push_back(JsonValue(tok.decode_token(r.ids[0])));
		out.push_back(std::move(entry));
	}
	return !out.as_array().empty();
}

} /* namespace cinder::scope */
