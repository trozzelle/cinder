/*
 * Cinder Scope: engine/scope_steer.cpp
 *
 * Activation steering & word-edit header parser, orthonormal removal projection,
 * deterministic random controls, J-lens word-vector synthesis via Accelerate,
 * and ScopePlan steering compiler.
 */
#include "scope/store/scope_steer.h"
#include "scope/store/scope_store.h"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>

namespace cinder::scope {

namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string_view trim_ws(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1u);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1u);
	return s;
}

bool parse_u32_exact(std::string_view s, uint32_t &out)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		if (c < '0' || c > '9')
			return false;
		v = v * 10u + static_cast<uint64_t>(c - '0');
		if (v > std::numeric_limits<uint32_t>::max())
			return false;
	}
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_f32_exact(std::string_view s, float &out)
{
	if (s.empty())
		return false;
	if (std::isspace(static_cast<unsigned char>(s.front())) ||
	    std::isspace(static_cast<unsigned char>(s.back())))
		return false;
	std::string tmp(s);
	char       *end = nullptr;
	errno           = 0;
	const double v  = std::strtod(tmp.c_str(), &end);
	if (errno != 0 || end != tmp.c_str() + tmp.size() || !std::isfinite(v))
		return false;
	if (std::abs(v) > 1e6)
		return false;
	out = static_cast<float>(v);
	return true;
}

std::string format_dose(float dose)
{
	char buf[32];
	const double rounded = std::round(static_cast<double>(dose) * 1000.0) / 1000.0;
	const double clean   = (std::abs(rounded) < 1e-9) ? 0.0 : rounded;
	std::snprintf(buf, sizeof(buf), "%.3f", clean);
	std::string s(buf);
	while (s.find('.') != std::string::npos && !s.empty() && s.back() == '0')
		s.pop_back();
	if (!s.empty() && s.back() == '.')
		s.pop_back();
	return s;
}

uint64_t fnv1a_bytes(uint64_t h, const void *data, size_t n)
{
	const auto *p = static_cast<const uint8_t *>(data);
	for (size_t i = 0u; i < n; i++) {
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ULL;
	}
	return h;
}

uint64_t fnv1a_u32(uint64_t h, uint32_t v)
{
	return fnv1a_bytes(h, &v, sizeof(v));
}

uint64_t fnv1a_i64(uint64_t h, int64_t v)
{
	return fnv1a_bytes(h, &v, sizeof(v));
}

uint64_t fnv1a_f32_vec(uint64_t h, const std::vector<float> &v)
{
	const uint32_t n = static_cast<uint32_t>(v.size());
	h = fnv1a_u32(h, n);
	for (float x : v) {
		const float canon = (x == 0.0f) ? 0.0f : x;
		uint32_t    bits  = 0u;
		std::memcpy(&bits, &canon, sizeof(bits));
		h = fnv1a_u32(h, bits);
	}
	return h;
}

uint64_t splitmix64_next(uint64_t &state)
{
	uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

double uniform01(uint64_t &state)
{
	const uint64_t r = splitmix64_next(state) >> 11;
	return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
}

/* Find the next '+' clause delimiter, skipping '+' inside signed/scientific doses (e.g. @+0.5 or @1e+2). */
size_t find_next_clause_plus(std::string_view spec, size_t start)
{
	bool after_at = false;
	for (size_t i = start; i < spec.size(); i++) {
		const char c = spec[i];
		if (c == '@') {
			after_at = true;
		} else if (c == '/' || std::isspace(static_cast<unsigned char>(c))) {
			after_at = false;
		} else if (c == '+') {
			if (after_at && i > start) {
				const char prev = spec[i - 1u];
				if (prev == '@' || prev == 'e' || prev == 'E')
					continue;
			}
			return i;
		}
	}
	return std::string_view::npos;
}

} /* anonymous namespace */

int parse_steer_header(std::string_view spec,
		       ParsedSteerSpec &out,
		       std::string *err)
{
	out  = ParsedSteerSpec{};
	spec = trim_ws(spec);
	if (spec.empty())
		return 0;

	size_t pos = 0u;
	while (pos <= spec.size()) {
		const size_t next = find_next_clause_plus(spec, pos);
		std::string_view raw = (next == std::string_view::npos)
					       ? spec.substr(pos)
					       : spec.substr(pos, next - pos);
		raw = trim_ws(raw);
		if (raw.empty()) {
			set_err(err, "empty clause in X-Scope-Steer header");
			return -EINVAL;
		}
		if (out.clauses.size() >= kMaxSteerClauses) {
			set_err(err, "too many clauses in X-Scope-Steer (max 8)");
			return -EINVAL;
		}

		SteerClause cl;
		if (raw.rfind("remove~", 0u) == 0u) {
			cl.kind = SteerClause::Kind::Remove;
			const std::string_view body  = raw.substr(7u);
			const size_t           slash = body.find('/');
			if (slash == std::string_view::npos) {
				set_err(err, "remove clause requires layer band: remove~<name>/<lo>-<hi>");
				return -EINVAL;
			}
			const std::string_view name = body.substr(0u, slash);
			const std::string_view band = body.substr(slash + 1u);
			if (!is_valid_steer_name(name)) {
				set_err(err, "invalid concept/word name in remove clause");
				return -EINVAL;
			}
			cl.name = std::string(name);
			const size_t dash = band.find('-');
			if (dash == std::string_view::npos) {
				if (!parse_u32_exact(band, cl.band_lo)) {
					set_err(err, "invalid layer in remove clause");
					return -EINVAL;
				}
				cl.band_hi = cl.band_lo;
			} else {
				if (!parse_u32_exact(band.substr(0u, dash), cl.band_lo) ||
				    !parse_u32_exact(band.substr(dash + 1u), cl.band_hi) ||
				    cl.band_lo > cl.band_hi) {
					set_err(err, "invalid layer band in remove clause");
					return -EINVAL;
				}
			}
			cl.layer = cl.band_lo;
		} else {
			std::string_view body = raw;
			if (body.rfind("random~", 0u) == 0u) {
				cl.kind = SteerClause::Kind::Random;
				body.remove_prefix(7u);
			} else {
				cl.kind = SteerClause::Kind::Add;
			}

			const size_t at = body.find('@');
			if (at == std::string_view::npos) {
				set_err(err, "steer clause requires '<name>@<dose>/<layer>'");
				return -EINVAL;
			}
			const std::string_view name = body.substr(0u, at);
			if (!is_valid_steer_name(name)) {
				set_err(err, "invalid concept name in steer clause");
				return -EINVAL;
			}
			cl.name = std::string(name);

			const std::string_view rest  = body.substr(at + 1u);
			const size_t           slash = rest.find('/');
			std::string_view       dose_sv;
			std::string_view       layer_sv;
			if (slash != std::string_view::npos) {
				dose_sv  = rest.substr(0u, slash);
				layer_sv = rest.substr(slash + 1u);
			} else {
				/* CLI shorthand: <name>@<dose> L<layer> */
				size_t sp = 0u;
				while (sp < rest.size() && !std::isspace(static_cast<unsigned char>(rest[sp])))
					sp++;
				if (sp >= rest.size()) {
					set_err(err, "steer clause missing '/<layer>' or ' L<layer>'");
					return -EINVAL;
				}
				dose_sv  = rest.substr(0u, sp);
				layer_sv = trim_ws(rest.substr(sp));
				if (layer_sv.size() < 2u || (layer_sv[0] != 'L' && layer_sv[0] != 'l')) {
					set_err(err, "steer clause layer must be '/<layer>' or 'L<layer>'");
					return -EINVAL;
				}
				layer_sv.remove_prefix(1u);
			}

			if (!parse_f32_exact(dose_sv, cl.dose)) {
				set_err(err, "invalid dose in steer clause");
				return -EINVAL;
			}
			if (!parse_u32_exact(layer_sv, cl.layer)) {
				set_err(err, "invalid layer in steer clause");
				return -EINVAL;
			}
		}

		out.clauses.push_back(std::move(cl));
		if (next == std::string_view::npos)
			break;
		pos = next + 1u;
	}

	for (size_t i = 0u; i < out.clauses.size(); i++) {
		if (i > 0u)
			out.canonical_label.push_back('+');
		const auto &cl = out.clauses[i];
		if (cl.kind == SteerClause::Kind::Remove) {
			out.canonical_label += "remove~" + cl.name + "/" +
					       std::to_string(cl.band_lo) + "-" +
					       std::to_string(cl.band_hi);
		} else {
			if (cl.kind == SteerClause::Kind::Random)
				out.canonical_label += "random~";
			out.canonical_label += cl.name + "@" + format_dose(cl.dose) + "/" +
					       std::to_string(cl.layer);
		}
	}
	return 0;
}

int parse_edit_header(std::string_view spec,
		      ParsedEditHeader &out,
		      std::string *err)
{
	out  = ParsedEditHeader{};
	spec = trim_ws(spec);
	if (spec.empty()) {
		set_err(err, "empty X-Scope-Edit header");
		return -EINVAL;
	}

	size_t sp = 0u;
	while (sp < spec.size() && !std::isspace(static_cast<unsigned char>(spec[sp])))
		sp++;
	if (sp >= spec.size()) {
		set_err(err, "X-Scope-Edit requires '<rid>@<at> <steer>'");
		return -EINVAL;
	}

	const std::string_view head      = spec.substr(0u, sp);
	const std::string_view steer_str = trim_ws(spec.substr(sp));
	if (steer_str.empty()) {
		set_err(err, "X-Scope-Edit missing steer specification");
		return -EINVAL;
	}

	const size_t at = head.rfind('@');
	if (at == std::string_view::npos || at == 0u || at + 1u >= head.size()) {
		set_err(err, "X-Scope-Edit requires '<rid>@<at> <steer>'");
		return -EINVAL;
	}
	out.rid = std::string(head.substr(0u, at));
	if (!parse_u32_exact(head.substr(at + 1u), out.at)) {
		set_err(err, "invalid token index in X-Scope-Edit");
		return -EINVAL;
	}

	int rc = parse_steer_header(steer_str, out.steer, err);
	if (rc != 0)
		return rc;
	if (out.steer.clauses.empty()) {
		set_err(err, "X-Scope-Edit requires at least one steer clause");
		return -EINVAL;
	}
	return 0;
}

void orthonormalize_remove_basis(std::vector<std::vector<float>> &basis,
				 uint32_t d_model)
{
	if (d_model == 0u) {
		basis.clear();
		return;
	}

	std::vector<std::vector<double>> ortho;
	ortho.reserve(basis.size());

	for (const auto &in : basis) {
		if (in.size() != d_model)
			continue;
		bool finite = true;
		std::vector<double> v(d_model, 0.0);
		for (uint32_t i = 0u; i < d_model; i++) {
			if (!std::isfinite(in[i])) {
				finite = false;
				break;
			}
			v[i] = static_cast<double>(in[i]);
		}
		if (!finite)
			continue;

		for (int pass = 0; pass < 2; pass++) {
			for (const auto &u : ortho) {
				double dot = 0.0;
				for (uint32_t i = 0u; i < d_model; i++)
					dot += v[i] * u[i];
				for (uint32_t i = 0u; i < d_model; i++)
					v[i] -= dot * u[i];
			}
		}

		double norm_sq = 0.0;
		for (uint32_t i = 0u; i < d_model; i++)
			norm_sq += v[i] * v[i];
		const double norm = std::sqrt(norm_sq);
		if (!std::isfinite(norm) || norm < 1e-6)
			continue;

		const double inv = 1.0 / norm;
		for (uint32_t i = 0u; i < d_model; i++)
			v[i] *= inv;
		ortho.push_back(std::move(v));
	}

	basis.clear();
	basis.reserve(ortho.size());
	for (const auto &u : ortho) {
		std::vector<float> uf(d_model);
		for (uint32_t i = 0u; i < d_model; i++)
			uf[i] = static_cast<float>(u[i]);
		basis.push_back(std::move(uf));
	}
}

uint64_t compute_steer_signature(const std::vector<SteerOp> &ops,
				 bool disable_lookup)
{
	if (ops.empty() && !disable_lookup)
		return 0u;

	uint64_t h = 14695981039346656037ULL;
	const uint8_t dl = disable_lookup ? 1u : 0u;
	h = fnv1a_bytes(h, &dl, sizeof(dl));
	h = fnv1a_u32(h, static_cast<uint32_t>(ops.size()));
	for (const auto &op : ops) {
		h = fnv1a_u32(h, op.layer);
		h = fnv1a_i64(h, op.only_at_pos);
		h = fnv1a_f32_vec(h, op.add_vec);
		h = fnv1a_u32(h, static_cast<uint32_t>(op.remove_basis.size()));
		for (const auto &u : op.remove_basis)
			h = fnv1a_f32_vec(h, u);
	}
	return (h == 0u) ? 1u : h;
}

void make_random_control_vec(const std::string &name,
			     uint32_t layer,
			     uint32_t d_model,
			     std::vector<float> &unit_out)
{
	unit_out.assign(d_model, 0.0f);
	if (d_model == 0u)
		return;

	uint64_t seed = 14695981039346656037ULL;
	seed = fnv1a_bytes(seed, name.data(), name.size());
	seed ^= static_cast<uint64_t>(layer) * 0x9e3779b97f4a7c15ULL;
	seed ^= static_cast<uint64_t>(d_model) * 0xbf58476d1ce4e5b9ULL;

	std::vector<double> tmp(d_model, 0.0);
	constexpr double    kTwoPi = 6.28318530717958647692;
	for (uint32_t i = 0u; i < d_model; i += 2u) {
		const double u1 = uniform01(seed);
		const double u2 = uniform01(seed);
		const double r  = std::sqrt(-2.0 * std::log(u1));
		tmp[i]          = r * std::cos(kTwoPi * u2);
		if (i + 1u < d_model)
			tmp[i + 1u] = r * std::sin(kTwoPi * u2);
	}

	double norm_sq = 0.0;
	for (double x : tmp)
		norm_sq += x * x;
	const double norm = std::sqrt(norm_sq);
	if (norm > 1e-12) {
		const double inv = 1.0 / norm;
		for (uint32_t i = 0u; i < d_model; i++)
			unit_out[i] = static_cast<float>(tmp[i] * inv);
	} else {
		unit_out[0] = 1.0f;
	}
}

int synthesize_word_vectors(const LoadedJlens &jlens,
			    const float *lm_head_row,
			    const float *output_norm_w,
			    uint32_t d_model,
			    std::map<std::string, ScopeTensor> &out_tensors,
			    std::pair<uint32_t, uint32_t> &out_band,
			    std::string *err)
{
	out_tensors.clear();
	out_band = {0u, 0u};
	if (!jlens.loaded() || !jlens.has_edit_band) {
		set_err(err, "active J-lens with an edit band is required for word vectors");
		return -EINVAL;
	}
	if (!lm_head_row || d_model == 0u || d_model != jlens.d_model) {
		set_err(err, "invalid lm_head_row or d_model mismatch for word vector synthesis");
		return -EINVAL;
	}
	if (jlens.edit_band_lo > jlens.edit_band_hi || jlens.edit_band_hi >= jlens.n_layers) {
		set_err(err, "invalid J-lens edit band bounds");
		return -EINVAL;
	}

	std::vector<float> grad(d_model, 0.0f);
	for (uint32_t i = 0u; i < d_model; i++) {
		const float w = output_norm_w ? output_norm_w[i] : 1.0f;
		grad[i]       = lm_head_row[i] * w;
		if (!std::isfinite(grad[i])) {
			set_err(err, "non-finite lm_head or output_norm weight");
			return -EINVAL;
		}
	}

	const int d_i = static_cast<int>(d_model);
	for (uint32_t l = jlens.edit_band_lo; l <= jlens.edit_band_hi; l++) {
		std::vector<float> v(d_model, 0.0f);
		if (l < jlens.has_layer.size() && jlens.has_layer[l] != 0u &&
		    l < jlens.weights.size() &&
		    jlens.weights[l].size() == static_cast<size_t>(d_model) * d_model) {
			cblas_sgemv(CblasRowMajor, CblasTrans, d_i, d_i,
				    1.0f, jlens.weights[l].data(), d_i,
				    grad.data(), 1,
				    0.0f, v.data(), 1);
		} else {
			v = grad;
		}

		double norm_sq = 0.0;
		for (uint32_t i = 0u; i < d_model; i++)
			norm_sq += static_cast<double>(v[i]) * static_cast<double>(v[i]);
		const double norm = std::sqrt(norm_sq);
		if (!std::isfinite(norm) || norm < 1e-12) {
			set_err(err, "synthesized word vector collapsed to zero at layer " + std::to_string(l));
			return -EINVAL;
		}
		const double inv = 1.0 / norm;
		for (uint32_t i = 0u; i < d_model; i++)
			v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);

		ScopeTensor st;
		st.shape = {static_cast<uint64_t>(d_model)};
		st.data  = std::move(v);
		out_tensors["layer_" + std::to_string(l)] = std::move(st);
	}

	out_band = {jlens.edit_band_lo, jlens.edit_band_hi};
	return 0;
}

int compile_steer_spec(const ScopeStore &store,
		       const std::string &model_or_ckpt,
		       uint32_t n_layers,
		       uint32_t d_model,
		       const ParsedSteerSpec &spec,
		       int64_t only_at_pos,
		       std::vector<SteerOp> &out_ops,
		       std::string *err)
{
	out_ops.clear();
	if (spec.clauses.empty())
		return 0;
	if (n_layers == 0u || d_model == 0u) {
		set_err(err, "invalid model geometry for steering");
		return -EINVAL;
	}

	struct CachedVecSet {
		std::map<std::string, ScopeTensor> tensors;
		bool                               is_word = false;
	};
	std::map<std::string, CachedVecSet> cache;

	auto load_vec_set = [&](const std::string &name,
				const CachedVecSet *&out_set,
				std::string *load_err) -> int {
		auto it = cache.find(name);
		if (it != cache.end()) {
			out_set = &it->second;
			return 0;
		}
		CachedVecSet loaded;
		int rc = store.load_steer_vectors(model_or_ckpt, name, loaded.tensors, loaded.is_word, load_err);
		if (rc != 0)
			return rc;
		auto [ins_it, _] = cache.emplace(name, std::move(loaded));
		out_set          = &ins_it->second;
		return 0;
	};

	auto layer_norm_at = [&](const std::map<std::string, ScopeTensor> &tensors,
				 uint32_t layer,
				 bool &has_norm_out) -> float {
		has_norm_out = false;
		auto it = tensors.find("layer_norms");
		if (it == tensors.end())
			return 1.0f;
		if (layer < it->second.data.size()) {
			const float n = it->second.data[layer];
			if (std::isfinite(n) && n > 0.0f) {
				has_norm_out = true;
				return n;
			}
		}
		return 1.0f;
	};

	std::map<uint32_t, SteerOp> by_layer;

	for (const auto &cl : spec.clauses) {
		if (cl.kind == SteerClause::Kind::Remove) {
			if (cl.band_lo > cl.band_hi || cl.band_hi >= n_layers) {
				set_err(err, "remove band out of range for model n_layers=" + std::to_string(n_layers));
				return -EINVAL;
			}
			const CachedVecSet *vs = nullptr;
			int rc = load_vec_set(cl.name, vs, err);
			if (rc != 0)
				return rc;

			for (uint32_t l = cl.band_lo; l <= cl.band_hi; l++) {
				const std::string key = "layer_" + std::to_string(l);
				auto              vit = vs->tensors.find(key);
				if (vit == vs->tensors.end()) {
					set_err(err, "missing vector '" + key + "' for '" + cl.name + "'");
					return -ENOENT;
				}
				if (vit->second.data.size() != d_model) {
					set_err(err, "vector '" + key + "' width mismatch for '" + cl.name + "'");
					return -EINVAL;
				}
				SteerOp &op     = by_layer[l];
				op.layer        = l;
				op.only_at_pos  = only_at_pos;
				op.remove_basis.push_back(vit->second.data);
			}
		} else {
			if (cl.layer >= n_layers) {
				set_err(err, "steer layer " + std::to_string(cl.layer) +
						     " out of range (n_layers=" + std::to_string(n_layers) + ")");
				return -EINVAL;
			}

			std::vector<float> dir(d_model, 0.0f);
			float              scale = cl.dose;

			if (cl.kind == SteerClause::Kind::Random) {
				make_random_control_vec(cl.name, cl.layer, d_model, dir);
				const CachedVecSet *vs = nullptr;
				std::string         ignored_err;
				if (load_vec_set(cl.name, vs, &ignored_err) == 0 && vs) {
					bool        has_n = false;
					const float ln    = layer_norm_at(vs->tensors, cl.layer, has_n);
					if (has_n)
						scale *= ln;
				}
			} else {
				const CachedVecSet *vs = nullptr;
				int rc = load_vec_set(cl.name, vs, err);
				if (rc != 0)
					return rc;
				const std::string key = "layer_" + std::to_string(cl.layer);
				auto              vit = vs->tensors.find(key);
				if (vit == vs->tensors.end()) {
					set_err(err, "missing vector '" + key + "' for '" + cl.name + "'");
					return -ENOENT;
				}
				if (vit->second.data.size() != d_model) {
					set_err(err, "vector '" + key + "' width mismatch for '" + cl.name + "'");
					return -EINVAL;
				}
				dir = vit->second.data;

				bool        has_n = false;
				const float ln    = layer_norm_at(vs->tensors, cl.layer, has_n);
				if (has_n) {
					double nsq = 0.0;
					for (float x : dir)
						nsq += static_cast<double>(x) * static_cast<double>(x);
					const double n = std::sqrt(nsq);
					if (!std::isfinite(n) || n < 1e-12) {
						set_err(err, "zero-norm concept vector '" + cl.name + "' at layer " +
								     std::to_string(cl.layer));
						return -EINVAL;
					}
					const double inv = 1.0 / n;
					for (float &x : dir)
						x = static_cast<float>(static_cast<double>(x) * inv);
					scale *= ln;
				}
			}

			SteerOp &op    = by_layer[cl.layer];
			op.layer       = cl.layer;
			op.only_at_pos = only_at_pos;
			if (op.add_vec.empty())
				op.add_vec.assign(d_model, 0.0f);
			for (uint32_t i = 0u; i < d_model; i++)
				op.add_vec[i] += dir[i] * scale;
		}
	}

	out_ops.reserve(by_layer.size());
	for (auto &[layer, op] : by_layer) {
		(void)layer;
		if (!op.remove_basis.empty())
			orthonormalize_remove_basis(op.remove_basis, d_model);
		if (!op.add_vec.empty() || !op.remove_basis.empty())
			out_ops.push_back(std::move(op));
	}
	return 0;
}

} /* namespace cinder::scope */
