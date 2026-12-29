/*
 * Cinder Stage 2b.3a+: engine/mlx_safetensors.cpp
 *
 * MLX Affine & dense HF safetensors ModelStore built atop SafetensorsHfArchive.
 * Emits zero-copy native 3-plane WeightBundles (U32 weights, F16/BF16/F32
 * scales, F16/BF16/F32 biases) via materialize_bundle().
 */

#include "formats/mlx_safetensors.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <map>

namespace cinder {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() &&
	       s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

} /* namespace */

void MlxSafetensorsStore::on_vision_config_parsed(VisionConfig &out) const
{
	if (patch_embed_channels_last_)
		out.patch_embed_channels_last = true;
}

int MlxSafetensorsStore::build_canonical_recipes(std::string *err)
{
	const JsonValue &config_json = archive_.config_json();
	ModelConfig &cfg             = archive_.mutable_config();
	const auto &raw_tensors      = archive_.raw_tensors();

	if (cfg.arch == ArchKind::Whisper) {
		int wrc = hf_parse_whisper_sidecars(archive_.dir_path(), cfg.whisper, err);
		if (wrc != 0)
			return wrc;
	} else if (cfg.arch == ArchKind::Qwen3Tts) {
		int trc = hf_parse_qwen3_tts_sidecars(archive_.dir_path(), cfg.tts, err);
		if (trc != 0)
			return trc;
	} else if (cfg.arch == ArchKind::Kokoro) {
		cfg.kokoro.model_dir = archive_.dir_path();
	}

	enum class MlxQuantMode : uint8_t {
		Unset = 0,
		Affine = 1,
		Mxfp4 = 2,
		Mxfp8 = 3,
		Nvfp4 = 4,
	};

	auto mode_is_non_affine = [](MlxQuantMode m) -> bool {
		return m == MlxQuantMode::Mxfp4 || m == MlxQuantMode::Mxfp8 ||
		       m == MlxQuantMode::Nvfp4;
	};
	auto non_affine_fixed_params = [](MlxQuantMode m, uint32_t &bits, uint32_t &gs) {
		if (m == MlxQuantMode::Mxfp4) {
			bits = 4u;
			gs = 32u;
		} else if (m == MlxQuantMode::Nvfp4) {
			bits = 4u;
			gs = 16u;
		} else {
			bits = 8u;
			gs = 32u;
		}
	};

	MlxQuantMode def_mode = MlxQuantMode::Unset;
	uint32_t def_bits = 4u;
	uint32_t def_group = 64u;
	bool has_def_bits = false;
	bool has_def_group = false;
	bool invalid_def_bits = false;
	bool invalid_def_group = false;
	uint32_t raw_def_bits = 0u;
	uint32_t raw_def_group = 0u;
	bool has_raw_def_bits = false;
	bool has_raw_def_group = false;
	bool bad_raw_def_bits = false;
	bool bad_raw_def_group = false;

	std::vector<const JsonValue *> qcfgs;
	auto collect_qcfgs = [&](const JsonValue *obj) {
		if (!obj || !obj->is_object())
			return;
		for (const char *key : {"quantization", "quantization_config"}) {
			const JsonValue *q = obj->find(key);
			if (!q || !q->is_object() || q->as_object().empty())
				continue;
			const JsonValue *qm = q->find("quant_method");
			if (qm && qm->is_string() && !qm->as_string().empty() &&
			    qm->as_string() != "affine" && qm->as_string() != "mlx")
				continue;
			qcfgs.push_back(q);
		}
	};
	collect_qcfgs(&config_json);
	if (const JsonValue *tc = config_json.find("text_config"); tc && tc->is_object())
		collect_qcfgs(tc);

	auto parse_mode_field = [&](const JsonValue *obj, const std::string &ctx,
	                            MlxQuantMode &out_mode) -> int {
		out_mode = MlxQuantMode::Unset;
		if (!obj || !obj->is_object())
			return 0;
		const JsonValue *mv = obj->find("mode");
		if (!mv || mv->is_null())
			return 0;
		if (!mv->is_string()) {
			set_err(err, "invalid non-string MLX quantization mode" + ctx);
			return -EINVAL;
		}
		const std::string &ms = mv->as_string();
		if (ms.empty())
			return 0;
		if (ms == "affine") {
			out_mode = MlxQuantMode::Affine;
			return 0;
		}
		if (ms == "mxfp4") {
			out_mode = MlxQuantMode::Mxfp4;
			return 0;
		}
		if (ms == "mxfp8") {
			out_mode = MlxQuantMode::Mxfp8;
			return 0;
		}
		if (ms == "nvfp4") {
			out_mode = MlxQuantMode::Nvfp4;
			return 0;
		}
		set_err(err, "unsupported MLX quantization mode '" + ms + "'" + ctx);
		return -ENOTSUP;
	};

	for (const JsonValue *qcfg : qcfgs) {
		MlxQuantMode qm = MlxQuantMode::Unset;
		if (int mrc = parse_mode_field(qcfg, "", qm); mrc != 0)
			return mrc;
		if (def_mode == MlxQuantMode::Unset && qm != MlxQuantMode::Unset)
			def_mode = qm;

		const JsonValue *bv = qcfg->find("bits");
		const JsonValue *gv = qcfg->find("group_size");
		if (bv && !bv->is_null()) {
			if (!has_raw_def_bits && !bad_raw_def_bits) {
				if (bv->is_int()) {
					const int64_t b_raw = bv->as_int(-1);
					if (b_raw > 0 &&
					    b_raw <= static_cast<int64_t>(UINT32_MAX)) {
						raw_def_bits = static_cast<uint32_t>(b_raw);
						has_raw_def_bits = true;
					} else {
						bad_raw_def_bits = true;
					}
				} else {
					bad_raw_def_bits = true;
				}
			}
		}
		if (gv && !gv->is_null()) {
			if (!has_raw_def_group && !bad_raw_def_group) {
				if (gv->is_int()) {
					const int64_t g_raw = gv->as_int(-1);
					if (g_raw > 0 &&
					    g_raw <= static_cast<int64_t>(UINT32_MAX)) {
						raw_def_group = static_cast<uint32_t>(g_raw);
						has_raw_def_group = true;
					} else {
						bad_raw_def_group = true;
					}
				} else {
					bad_raw_def_group = true;
				}
			}
		}
	}

	if (!mode_is_non_affine(def_mode)) {
		if (bad_raw_def_bits) {
			invalid_def_bits = true;
		} else if (has_raw_def_bits) {
			if (mlx_affine_bits_supported(raw_def_bits)) {
				def_bits = raw_def_bits;
				has_def_bits = true;
			} else {
				invalid_def_bits = true;
			}
		}
		if (bad_raw_def_group) {
			invalid_def_group = true;
		} else if (has_raw_def_group) {
			if (mlx_affine_group_size_supported(raw_def_group)) {
				def_group = raw_def_group;
				has_def_group = true;
			} else {
				invalid_def_group = true;
			}
		}
	}

	const bool qcfg_is_mlx_affine =
		(!mode_is_non_affine(def_mode) && has_def_bits && has_def_group);
	const bool qcfg_is_mlx_non_affine = mode_is_non_affine(def_mode);

	bool has_mlx_affine_tensors = false;
	bool has_mlx_non_affine_tensors = false;
	for (const auto &kv : raw_tensors) {
		if (!has_mlx_affine_tensors && ends_with(kv.first, ".biases")) {
			std::string stem = kv.first.substr(0u, kv.first.size() - 7u);
			auto it_w = raw_tensors.find(stem + ".weight");
			auto it_s = raw_tensors.find(stem + ".scales");
			if (it_w != raw_tensors.end() && it_w->second.dtype == PlaneDtype::U32 &&
			    it_s != raw_tensors.end()) {
				has_mlx_affine_tensors = true;
			}
		} else if (!has_mlx_non_affine_tensors && ends_with(kv.first, ".scales") &&
		           kv.second.dtype == PlaneDtype::U8) {
			std::string stem = kv.first.substr(0u, kv.first.size() - 7u);
			auto it_w = raw_tensors.find(stem + ".weight");
			auto it_b = raw_tensors.find(stem + ".biases");
			if (it_w != raw_tensors.end() && it_w->second.dtype == PlaneDtype::U32 &&
			    it_b == raw_tensors.end()) {
				has_mlx_non_affine_tensors = true;
			}
		}
		if (has_mlx_affine_tensors && has_mlx_non_affine_tensors)
			break;
	}
	const bool has_mlx_quant = qcfg_is_mlx_affine || qcfg_is_mlx_non_affine ||
	                           has_mlx_affine_tensors || has_mlx_non_affine_tensors;

	auto find_module_override = [&](const std::string &raw_stem) -> const JsonValue * {
		const std::string stripped = hf_strip_prefix(raw_stem);
		const std::string candidates[6] = {
			raw_stem,
			"model." + stripped,
			stripped,
			"language_model.model." + stripped,
			"model.language_model." + stripped,
			"language_model." + stripped,
		};
		for (const JsonValue *qcfg : qcfgs) {
			for (const std::string &cand : candidates) {
				if (const JsonValue *ov = qcfg->find(cand); ov && !ov->is_null())
					return ov;
			}
		}
		return nullptr;
	};

	auto infer_quant = [&](const std::string &raw_name, const std::string &raw_stem,
	                       const std::string &canon, const SafetensorsRawTensor &w,
	                       const SafetensorsRawTensor &sc, const JsonValue *ov,
	                       bool inherit_affine_defaults, uint32_t &out_bits,
	                       uint32_t &out_group) -> int {
		if (w.shape.size() < 2u || sc.shape.size() != w.shape.size()) {
			set_err(err, "unsupported MLX affine quant shape on '" + raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0; i + 1u < w.shape.size(); i++) {
			if (sc.shape[i] != w.shape[i]) {
				set_err(err, "mismatched .weight/.scales shape on '" + raw_name + "'");
				return -EINVAL;
			}
		}
		const uint64_t w_cols = w.shape.back();
		const uint64_t s_cols = sc.shape.back();
		if (w_cols == 0u || s_cols == 0u) {
			set_err(err, "zero-width MLX affine tensor '" + raw_name + "'");
			return -EINVAL;
		}

		const uint64_t exp_in = hf_expected_in_dim_for_canonical(canon, cfg);
		const bool use_def_bits = inherit_affine_defaults && has_def_bits;
		const bool use_def_group = inherit_affine_defaults && has_def_group;
		const bool bad_def_bits = inherit_affine_defaults && invalid_def_bits;
		const bool bad_def_group = inherit_affine_defaults && invalid_def_group;

		/* Priority 1: explicit per-module override in quantization / quantization_config */
		if (ov && ov->is_object()) {
			MlxQuantMode dummy_mode = MlxQuantMode::Unset;
			if (int mrc = parse_mode_field(ov, " on '" + raw_name + "'", dummy_mode);
			    mrc != 0)
				return mrc;
			bool has_ob = false, has_og = false;
			uint32_t ob = def_bits, og = def_group;
			if (const JsonValue *b = ov->find("bits"); b && !b->is_null()) {
				if (!b->is_int()) {
					set_err(err, "invalid non-integer MLX bits override on '" + raw_name + "'");
					return -EINVAL;
				}
				const int64_t b_raw = b->as_int(-1);
				if (b_raw <= 0 || b_raw > static_cast<int64_t>(UINT32_MAX) ||
				    !mlx_affine_bits_supported(static_cast<uint32_t>(b_raw))) {
					set_err(err, "unsupported MLX bits override on '" + raw_name + "'");
					return -ENOTSUP;
				}
				ob = static_cast<uint32_t>(b_raw);
				has_ob = true;
			}
			if (const JsonValue *g = ov->find("group_size"); g && !g->is_null()) {
				if (!g->is_int()) {
					set_err(err, "invalid non-integer MLX group_size override on '" + raw_name + "'");
					return -EINVAL;
				}
				const int64_t g_raw = g->as_int(-1);
				if (g_raw <= 0 || g_raw > static_cast<int64_t>(UINT32_MAX) ||
				    !mlx_affine_group_size_supported(static_cast<uint32_t>(g_raw))) {
					set_err(err, "unsupported MLX group_size override on '" + raw_name + "'");
					return -ENOTSUP;
				}
				og = static_cast<uint32_t>(g_raw);
				has_og = true;
			}
			auto exp_in_ok = [&](uint32_t g_val) -> bool {
				uint64_t in_s = 0u;
				return exp_in == 0u ||
				       (checked_mul_u64(s_cols, static_cast<uint64_t>(g_val), in_s) &&
					in_s == exp_in);
			};
			if (has_ob && has_og) {
				if (!mlx_affine_dims_match(w_cols, s_cols, ob, og) || !exp_in_ok(og)) {
					set_err(err, "MLX override (bits, group_size) conflicts with shape on '" +
						     raw_name + "'");
					return -EINVAL;
				}
				out_bits = ob;
				out_group = og;
				return 0;
			}
			if (has_ob) {
				if (bad_def_group) {
					set_err(err, "unsupported MLX default group_size inherited by '" +
						     raw_name + "'");
					return -ENOTSUP;
				}
				if (use_def_group &&
				    mlx_affine_dims_match(w_cols, s_cols, ob, def_group) &&
				    exp_in_ok(def_group)) {
					out_bits = ob;
					out_group = def_group;
					return 0;
				}
				uint64_t in_dim = 0u;
				if (!mlx_affine_in_dim(w_cols, ob, in_dim) || (in_dim % s_cols) != 0u ||
				    (exp_in > 0u && in_dim != exp_in)) {
					set_err(err, "MLX bits override conflicts with shape on '" + raw_name + "'");
					return -EINVAL;
				}
				const uint64_t solved_g = in_dim / s_cols;
				if (solved_g > UINT32_MAX ||
				    !mlx_affine_group_size_supported(static_cast<uint32_t>(solved_g))) {
					set_err(err, "unsupported MLX group_size on '" + raw_name + "'");
					return -ENOTSUP;
				}
				out_bits = ob;
				out_group = static_cast<uint32_t>(solved_g);
				return 0;
			}
			if (has_og) {
				if (bad_def_bits) {
					set_err(err, "unsupported MLX default bits inherited by '" +
						     raw_name + "'");
					return -ENOTSUP;
				}
				if (use_def_bits &&
				    mlx_affine_dims_match(w_cols, s_cols, def_bits, og) &&
				    exp_in_ok(og)) {
					out_bits = def_bits;
					out_group = og;
					return 0;
				}
				uint64_t in_dim = 0u, w_bits = 0u;
				if (!checked_mul_u64(s_cols, static_cast<uint64_t>(og), in_dim) ||
				    !checked_mul_u64(w_cols, 32ull, w_bits) ||
				    in_dim == 0u || (w_bits % in_dim) != 0u ||
				    (exp_in > 0u && in_dim != exp_in)) {
					set_err(err, "MLX group_size override conflicts with shape on '" +
						     raw_name + "'");
					return -EINVAL;
				}
				const uint64_t solved_b = w_bits / in_dim;
				if (solved_b > UINT32_MAX ||
				    !mlx_affine_bits_supported(static_cast<uint32_t>(solved_b))) {
					set_err(err, "unsupported MLX bits on '" + raw_name + "'");
					return -ENOTSUP;
				}
				out_bits = static_cast<uint32_t>(solved_b);
				out_group = og;
				return 0;
			}
		}

		/* Reject unsupported top-level default before inferring from tensor shape */
		if (bad_def_bits || bad_def_group) {
			set_err(err, "unsupported MLX default (bits, group_size) on '" + raw_name + "'");
			return -ENOTSUP;
		}

		/* Priority 2: canonical expected input dimension uniquely determines (bits, group_size) */
		if (exp_in > 0u) {
			uint64_t w_bits = 0u;
			if (checked_mul_u64(w_cols, 32ull, w_bits) &&
			    (w_bits % exp_in) == 0u && (exp_in % s_cols) == 0u) {
				const uint64_t b = w_bits / exp_in;
				const uint64_t g = exp_in / s_cols;
				if (b <= UINT32_MAX && g <= UINT32_MAX &&
				    mlx_affine_bits_supported(static_cast<uint32_t>(b)) &&
				    mlx_affine_group_size_supported(static_cast<uint32_t>(g))) {
					out_bits = static_cast<uint32_t>(b);
					out_group = static_cast<uint32_t>(g);
					return 0;
				}
				set_err(err, "unsupported MLX (bits, group_size) on '" + raw_name + "'");
				return -ENOTSUP;
			}
		}

		/* Priority 3: valid top-level default (def_bits, def_group) */
		if (use_def_bits && use_def_group &&
		    mlx_affine_dims_match(w_cols, s_cols, def_bits, def_group)) {
			out_bits = def_bits;
			out_group = def_group;
			return 0;
		}

		/* Priority 4: partial default match before full scan */
		const uint32_t kBits[] = {4u, 8u, 6u, 3u, 5u, 2u};
		const uint32_t kGroups[] = {64u, 32u, 128u};
		if (use_def_group) {
			for (uint32_t b : kBits) {
				if (mlx_affine_dims_match(w_cols, s_cols, b, def_group)) {
					out_bits = b;
					out_group = def_group;
					return 0;
				}
			}
		}
		if (use_def_bits) {
			for (uint32_t g : kGroups) {
				if (mlx_affine_dims_match(w_cols, s_cols, def_bits, g)) {
					out_bits = def_bits;
					out_group = g;
					return 0;
				}
			}
		}

		/* Priority 5: fallback scan when neither config nor expected input dim applies */
		for (uint32_t b : kBits) {
			for (uint32_t g : kGroups) {
				if (mlx_affine_dims_match(w_cols, s_cols, b, g)) {
					out_bits = b;
					out_group = g;
					return 0;
				}
			}
		}
		(void)raw_stem;
		set_err(err, "unsupported MLX affine quant shape on '" + raw_name + "'");
		return -EINVAL;
	};
	std::map<SfExpertKey, std::map<uint32_t, Recipe>> per_expert_map;

	auto build_single_recipe = [&](const std::string &raw_name, const std::string &canon,
	                               const SafetensorsRawTensor &rt, Recipe &rec) -> int {
		rec = Recipe{};
		rec.view.name = canon;
		rec.primary   = rt;

		std::string raw_stem, raw_suf;
		bool has_suf = hf_split_quant_suffix(raw_name, raw_stem, raw_suf);

		const JsonValue *mod_ov = has_suf ? find_module_override(raw_stem) : nullptr;
		if (mod_ov && mod_ov->is_bool() && !mod_ov->as_bool() && rt.dtype == PlaneDtype::U32) {
			set_err(err, "MLX module '" + raw_name + "' is marked unquantized (false) but has U32 weight");
			return -EINVAL;
		}

		/* Case 1: Native MLX quantized weight (3-plane affine or 2-plane mxfp4/nvfp4/mxfp8) */
		if (has_suf && raw_suf == "weight" && rt.dtype == PlaneDtype::U32) {
			MlxQuantMode ov_mode = MlxQuantMode::Unset;
			if (mod_ov && mod_ov->is_object()) {
				if (int mrc = parse_mode_field(mod_ov, " on '" + raw_name + "'",
				                               ov_mode);
				    mrc != 0)
					return mrc;
			}

			auto it_s = raw_tensors.find(raw_stem + ".scales");
			auto it_b = raw_tensors.find(raw_stem + ".biases");
			MlxQuantMode eff_mode =
				(ov_mode != MlxQuantMode::Unset) ? ov_mode : def_mode;

			if (eff_mode == MlxQuantMode::Unset) {
				if (it_s == raw_tensors.end()) {
					set_err(err, "quantized weight '" + raw_name +
					                     "' missing .scales");
					return -EINVAL;
				}
				if (it_b != raw_tensors.end()) {
					eff_mode = MlxQuantMode::Affine;
				} else if (it_s->second.dtype == PlaneDtype::U8) {
					const SafetensorsRawTensor &sc = it_s->second;
					if (rt.shape.size() < 2u ||
					    sc.shape.size() != rt.shape.size()) {
						set_err(err, "unsupported MLX non-affine quant "
						             "shape on '" +
						                     raw_name + "'");
						return -EINVAL;
					}
					const uint64_t wc = rt.shape.back();
					const uint64_t sc_cols = sc.shape.back();
					if (wc == 0u || sc_cols == 0u) {
						set_err(err, "zero-width MLX non-affine tensor '" +
						                     raw_name + "'");
						return -EINVAL;
					}
					uint64_t x2 = 0u, x4 = 0u, x8 = 0u;
					if (checked_mul_u64(sc_cols, 4ull, x4) && wc == x4)
						eff_mode = MlxQuantMode::Mxfp4;
					else if (checked_mul_u64(sc_cols, 2ull, x2) && wc == x2)
						eff_mode = MlxQuantMode::Nvfp4;
					else if (checked_mul_u64(sc_cols, 8ull, x8) && wc == x8)
						eff_mode = MlxQuantMode::Mxfp8;
					else {
						set_err(err, "unsupported MLX non-affine quant "
						             "shape on '" +
						                     raw_name + "'");
						return -EINVAL;
					}
				} else {
					set_err(err, "quantized weight '" + raw_name +
					                     "' missing .biases");
					return -EINVAL;
				}
			}

			if (mode_is_non_affine(eff_mode)) {
				uint32_t mode_bits = 0u, mode_gs = 0u;
				non_affine_fixed_params(eff_mode, mode_bits, mode_gs);

				bool ov_has_bits = false, ov_has_gs = false;
				if (mod_ov && mod_ov->is_object()) {
					if (const JsonValue *bv = mod_ov->find("bits");
					    bv && !bv->is_null()) {
						if (!bv->is_int()) {
							set_err(err, "invalid non-integer MLX bits "
							             "override on '" +
							                     raw_name + "'");
							return -EINVAL;
						}
						if (bv->as_int(-1) !=
						    static_cast<int64_t>(mode_bits)) {
							set_err(err, "unsupported MLX non-affine "
							             "bits override on '" +
							                     raw_name + "'");
							return -ENOTSUP;
						}
						ov_has_bits = true;
					}
					if (const JsonValue *gv = mod_ov->find("group_size");
					    gv && !gv->is_null()) {
						if (!gv->is_int()) {
							set_err(err, "invalid non-integer MLX "
							             "group_size override on '" +
							                     raw_name + "'");
							return -EINVAL;
						}
						if (gv->as_int(-1) !=
						    static_cast<int64_t>(mode_gs)) {
							set_err(err, "unsupported MLX non-affine "
							             "group_size override on '" +
							                     raw_name + "'");
							return -ENOTSUP;
						}
						ov_has_gs = true;
					}
				}
				if (ov_mode == MlxQuantMode::Unset) {
					if (!ov_has_bits &&
					    (bad_raw_def_bits ||
					     (has_raw_def_bits && raw_def_bits != mode_bits))) {
						set_err(err, "unsupported MLX non-affine default "
						             "bits on '" +
						                     raw_name + "'");
						return -ENOTSUP;
					}
					if (!ov_has_gs &&
					    (bad_raw_def_group ||
					     (has_raw_def_group && raw_def_group != mode_gs))) {
						set_err(err, "unsupported MLX non-affine default "
						             "group_size on '" +
						                     raw_name + "'");
						return -ENOTSUP;
					}
				}

				if (it_b != raw_tensors.end()) {
					set_err(err, "non-affine MLX quantized weight '" +
					                     raw_name + "' must not have .biases");
					return -EINVAL;
				}
				if (it_s == raw_tensors.end()) {
					set_err(err, "non-affine MLX quantized weight '" +
					                     raw_name + "' missing .scales");
					return -EINVAL;
				}
				const SafetensorsRawTensor &sc = it_s->second;
				if (sc.dtype != PlaneDtype::U8) {
					set_err(err, "non-affine MLX .scales must be U8 on '" +
					                     raw_name + "'");
					return -EINVAL;
				}
				if ((rt.shape.size() != 2u && rt.shape.size() != 3u) ||
				    sc.shape.size() != rt.shape.size()) {
					set_err(err, "unsupported MLX non-affine tensor rank on '" +
					                     raw_name + "'");
					return -EINVAL;
				}
				for (size_t i = 0u; i + 1u < rt.shape.size(); i++) {
					if (sc.shape[i] != rt.shape[i]) {
						set_err(err,
						        "mismatched .weight/.scales shape on '" +
						                raw_name + "'");
						return -EINVAL;
					}
				}
				const uint64_t w_cols = rt.shape.back();
				const uint64_t s_cols = sc.shape.back();
				const uint64_t elems_per_u32 =
					32ull / static_cast<uint64_t>(mode_bits);
				uint64_t in_dim = 0u;
				if (w_cols == 0u || s_cols == 0u ||
				    !checked_mul_u64(w_cols, elems_per_u32, in_dim) ||
				    (in_dim % static_cast<uint64_t>(mode_gs)) != 0u ||
				    s_cols != (in_dim / static_cast<uint64_t>(mode_gs))) {
					set_err(err, "mismatched MLX non-affine .weight/.scales "
					             "width on '" +
					                     raw_name + "'");
					return -EINVAL;
				}
				const uint64_t exp_in =
					hf_expected_in_dim_for_canonical(canon, cfg);
				if (exp_in > 0u && in_dim != exp_in) {
					set_err(err, "MLX non-affine input dim conflicts with "
					             "model config on '" +
					                     raw_name + "'");
					return -EINVAL;
				}

				uint64_t w_rb = 0u;
				if (!checked_mul_u64(w_cols, 4ull, w_rb) || w_rb == 0u ||
				    s_cols == 0u ||
				    w_rb > static_cast<uint64_t>(
						   std::numeric_limits<uint32_t>::max()) ||
				    s_cols > static_cast<uint64_t>(
						     std::numeric_limits<uint32_t>::max())) {
					set_err(err,
					        "MLX non-affine plane row_bytes overflow on '" +
					                raw_name + "'");
					return -EINVAL;
				}

				const uint64_t out_rows =
					(rt.shape.size() == 2u) ? rt.shape[0] : rt.shape[1];
				const uint64_t n_exp = (rt.shape.size() == 2u) ? 1u : rt.shape[0];
				uint64_t w_exp = 0u, s_exp = 0u;
				if (out_rows == 0u || n_exp == 0u ||
				    !checked_mul_u64(out_rows, w_rb, w_exp) ||
				    !checked_mul_u64(out_rows, s_cols, s_exp)) {
					set_err(err, "MLX non-affine plane stride overflow on '" +
					                     raw_name + "'");
					return -EINVAL;
				}

				rec.is_custom = true;
				rec.view.type = GgmlType::Unknown;
				rec.view.ndims = static_cast<uint32_t>(rt.shape.size());
				rec.view.dims[0] = in_dim;
				rec.view.dims[1] = out_rows;
				rec.view.dims[2] = n_exp;
				rec.view.dims[3] = 1u;

				WeightBundle &wb = rec.view.bundle;
				wb.ggml_type = GgmlType::Unknown;
				wb.n_planes = 2u;
				wb.bits = mode_bits;
				wb.group_size = mode_gs;
				wb.materialized = true;

				if (eff_mode == MlxQuantMode::Mxfp8) {
					rec.view.format = WeightFormat::Fp8Block2D;
					wb.format = WeightFormat::Fp8Block2D;
					wb.format_flags = 0u;
					wb.planes[0] = WeightPlane{rt.data,
					                           rt.nbytes,
					                           static_cast<uint32_t>(w_rb),
					                           w_exp,
					                           PlaneDtype::F8E4M3,
					                           PlaneLayout::RowMajor,
					                           1u,
					                           1u,
					                           0u};
					wb.planes[1] = WeightPlane{sc.data,
					                           sc.nbytes,
					                           static_cast<uint32_t>(s_cols),
					                           s_exp,
					                           PlaneDtype::E8M0,
					                           PlaneLayout::Tiled2D,
					                           1u,
					                           32u,
					                           0u};
				} else {
					const bool is_mx = (eff_mode == MlxQuantMode::Mxfp4);
					rec.view.format = WeightFormat::Fp4;
					wb.format = WeightFormat::Fp4;
					wb.format_flags = is_mx ? kFp4FlagMxfp4 : 0u;
					wb.planes[0] = WeightPlane{rt.data,
					                           rt.nbytes,
					                           static_cast<uint32_t>(w_rb),
					                           w_exp,
					                           PlaneDtype::U8,
					                           PlaneLayout::RowMajor,
					                           1u,
					                           1u,
					                           0u};
					wb.planes[1] = WeightPlane{sc.data,
					                           sc.nbytes,
					                           static_cast<uint32_t>(s_cols),
					                           s_exp,
					                           is_mx ? PlaneDtype::U8
					                                 : PlaneDtype::F8E4M3,
					                           PlaneLayout::Tiled2D,
					                           1u,
					                           static_cast<uint16_t>(mode_gs),
					                           0u};
				}
				rec.view.data = rt.data;
				rec.view.nbytes = rt.nbytes;

				const int vrc = (rt.shape.size() == 2u)
				                        ? validate_weight_matrix(&rec.view, in_dim,
				                                                 out_rows)
				                        : validate_weight_expert(&rec.view, in_dim,
				                                                 out_rows, n_exp);
				if (vrc != 0) {
					set_err(err,
					        "invalid MLX non-affine weight or NaN scale on '" +
					                raw_name + "'");
					return vrc;
				}
				return 0;
			}

			if (it_s == raw_tensors.end() || it_b == raw_tensors.end()) {
				set_err(err, "quantized weight '" + raw_name + "' missing .scales or .biases");
				return -EINVAL;
			}
			if (!plane_dtype_is_float(it_s->second.dtype) ||
			    !plane_dtype_is_float(it_b->second.dtype)) {
				set_err(err, "unsupported .scales/.biases dtype on '" + raw_name + "'");
				return -EINVAL;
			}
			if (it_b->second.shape != it_s->second.shape) {
				set_err(err, "mismatched .scales and .biases shape on '" + raw_name + "'");
				return -EINVAL;
			}
			const bool inherit_affine_defaults = !mode_is_non_affine(def_mode);
			uint32_t bits = 0, gs = 0;
			int qrc = infer_quant(raw_name, raw_stem, canon, rt, it_s->second, mod_ov,
			                      inherit_affine_defaults, bits, gs);
			if (qrc != 0)
				return qrc;
			rec.is_custom = true;
			const SafetensorsRawTensor &sc_t = it_s->second;
			const SafetensorsRawTensor &bi_t = it_b->second;

			uint64_t in_dim = 0u;
			if (!mlx_affine_in_dim(rt.shape.back(), bits, in_dim)) {
				set_err(err, "quantized input dim overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			const uint64_t w_rb = rt.shape.back() * 4u;
			const uint64_t s_rb = sc_t.shape.back() * plane_dtype_bytes(sc_t.dtype);
			const uint64_t b_rb = bi_t.shape.back() * plane_dtype_bytes(bi_t.dtype);
			if (w_rb == 0u || s_rb == 0u || b_rb == 0u ||
			    w_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
			    s_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
			    b_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
				set_err(err, "quantized plane row_bytes overflow on '" + raw_name + "'");
				return -EINVAL;
			}

			rec.view.format = WeightFormat::MlxAffine;
			rec.view.type   = GgmlType::Unknown;
			rec.view.ndims  = static_cast<uint32_t>(rt.shape.size());

			uint64_t out_rows = 0u;
			if (rt.shape.size() == 2u) {
				out_rows = rt.shape[0];
				rec.view.dims[0] = in_dim;
				rec.view.dims[1] = out_rows;
				rec.view.dims[2] = 1u;
				rec.view.dims[3] = 1u;
			} else if (rt.shape.size() == 3u) {
				out_rows = rt.shape[1];
				rec.view.dims[0] = in_dim;
				rec.view.dims[1] = out_rows;
				rec.view.dims[2] = rt.shape[0];
				rec.view.dims[3] = 1u;
			} else {
				set_err(err, "unexpected quantized tensor rank on '" + raw_name + "'");
				return -EINVAL;
			}

			uint64_t w_exp = 0u, s_exp = 0u, b_exp = 0u;
			if (!checked_mul_u64(out_rows, w_rb, w_exp) ||
			    !checked_mul_u64(out_rows, s_rb, s_exp) ||
			    !checked_mul_u64(out_rows, b_rb, b_exp)) {
				set_err(err, "quantized plane stride overflow on '" + raw_name + "'");
				return -EINVAL;
			}

			WeightBundle &wb = rec.view.bundle;
			wb.format       = WeightFormat::MlxAffine;
			wb.ggml_type    = GgmlType::Unknown;
			wb.n_planes     = 3u;
			wb.bits         = bits;
			wb.group_size   = gs;
			wb.materialized = true;

			wb.planes[0] = WeightPlane{rt.data, rt.nbytes, static_cast<uint32_t>(w_rb), w_exp, PlaneDtype::U32};
			wb.planes[1] = WeightPlane{sc_t.data, sc_t.nbytes,
			                           static_cast<uint32_t>(s_rb), s_exp, sc_t.dtype};
			wb.planes[2] = WeightPlane{bi_t.data, bi_t.nbytes,
			                           static_cast<uint32_t>(b_rb), b_exp, bi_t.dtype};

			rec.view.data   = rt.data;
			rec.view.nbytes = rt.nbytes;
			return 0;
		}

		/* Case 2 & 3: Common transforms (Qwen3.5+ / Mamba-2 / ShortConv) and Direct unquantized tensors */
		SfCommonTransform common_kind = SfCommonTransform::Direct;
		TensorView tv{};
		const int crc =
			sf_classify_common_unquantized_tensor(cfg, canon, rt, common_kind, tv, err);
		if (crc != 0)
			return crc;
		if (common_kind == SfCommonTransform::NormAddOneF32 && has_mlx_quant &&
		    (cfg.arch != ArchKind::Gemma) && (cfg.arch != ArchKind::Gemma3)) {
			/* mlx-lm prebakes +1.0 into quantized checkpoints for non-Gemma zero-centered norms. */
			common_kind = SfCommonTransform::CastF32;
		}
		if (canon == "vision.patch_embed.weight" && rt.shape.size() >= 4u) {
			/* MLX VLM exports store conv patch kernels channels-last: [out, (t,) kh, kw, in]. */
			uint64_t in_ch = 3u;
			if (const JsonValue *vc = config_json.find("vision_config");
			    vc && vc->is_object()) {
				for (const char *k : {"in_channels", "in_chans", "num_channels"}) {
					if (const JsonValue *v = vc->find(k);
					    v && v->is_number() && v->as_int(0) > 0) {
						in_ch = static_cast<uint64_t>(v->as_int(0));
						break;
					}
				}
			}
			if (rt.shape.back() == in_ch && rt.shape[1] != in_ch)
				patch_embed_channels_last_ = true;
		}
		rec.is_custom = false;
		rec.common = common_kind;
		rec.view = std::move(tv);
		return 0;
	};

	for (const auto &kv : raw_tensors) {
		const std::string &raw_name = kv.first;
		if (ends_with(raw_name, ".scales") || ends_with(raw_name, ".biases"))
			continue;

		std::string stripped = hf_strip_prefix(raw_name);
		std::string canon;
		int32_t exp_idx = -1;
		std::string exp_kind;
		uint32_t exp_layer = 0;
		if (cfg.arch == ArchKind::Whisper) {
			if (!hf_map_whisper_tensor_name(raw_name, canon))
				continue;
		} else if (cfg.arch == ArchKind::Parakeet) {
			if (!hf_map_parakeet_tensor_name(raw_name, canon))
				continue;
		} else if (cfg.arch == ArchKind::Qwen3Tts) {
			if (!hf_map_qwen3_tts_tensor_name(raw_name, canon))
				continue;
		} else if (cfg.arch == ArchKind::Kokoro) {
			if (!hf_map_kokoro_tensor_name(raw_name, canon))
				continue;
		} else if (hf_is_audio_vlm_key(raw_name)) {
			if (!cfg.has_audio_vlm() || !hf_map_audio_vlm_tensor_name(raw_name, canon))
				continue;
		} else if (hf_is_vision_key(raw_name)) {
			if (!hf_map_vision_tensor_name(raw_name, canon))
				continue;
			if (canon == "vision.patch_embed.weight")
				has_vision_ = true;
		} else if (!hf_map_to_canonical(stripped, cfg, canon, &exp_idx, &exp_kind,
		                                &exp_layer)) {
			continue;
		}
		if (sf_is_ple_metadata_canonical(canon))
			continue;
		if (cfg.arch == ArchKind::Llama4 && cfg.n_experts > 0u &&
		    kv.second.shape.size() == 3u && kv.second.shape[0] == cfg.n_experts) {
			const uint64_t r1 = kv.second.shape[1];
			const uint64_t r2 = kv.second.shape[2];
			if ((ends_with(canon, ".ffn_gate_up_exps.weight") &&
			     cfg.d_model != 2u * static_cast<uint64_t>(cfg.d_ff_expert) &&
			     r1 == cfg.d_model &&
			     r2 == 2u * static_cast<uint64_t>(cfg.d_ff_expert)) ||
			    (ends_with(canon, ".ffn_down_exps.weight") &&
			     cfg.d_ff_expert != cfg.d_model && r1 == cfg.d_ff_expert &&
			     r2 == cfg.d_model)) {
				set_err(err, "Llama 4 transposed [E, in, out] HF BF16 expert "
				             "layout on '" +
				                     raw_name +
				                     "' is not supported; use GGUF or "
				                     "MLX/standard [E, out, in] checkpoints");
				return -ENOTSUP;
			}
		}

		Recipe rec;
		int rc = build_single_recipe(raw_name, canon, kv.second, rec);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			per_expert_map[SfExpertKey{exp_layer, exp_kind}]
				      [static_cast<uint32_t>(exp_idx)] = std::move(rec);
		} else {
			rc = add_recipe(std::move(rec), err);
			if (rc != 0)
				return rc;
		}
	}

	const int stack_rc = assemble_common_stacked_experts(per_expert_map, err);
	if (stack_rc != 0)
		return stack_rc;

	hf_reconcile_model_config([&](const std::string &name) { return find_tensor(name); }, cfg);

	return 0;
}

} /* namespace cinder */
