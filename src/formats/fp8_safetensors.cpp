/*
 * Cinder: engine/fp8_safetensors.cpp
 *
 * Hugging Face FP8 E4M3FN safetensors ModelStore built atop SafetensorsHfArchive.
 * Emits zero-copy native 2-plane WeightBundles (F8E4M3 weights + Tiled2D /
 * OutputVec / InputVec float scales) via materialize_bundle().
 */

#include "formats/fp8_safetensors.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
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

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

uint64_t ceil_div_u64(uint64_t n, uint64_t d)
{
	return (n / d) + ((n % d) != 0u ? 1u : 0u);
}

bool fp8_split_suffix(const std::string &name, std::string &stem, std::string &suffix)
{
	static constexpr const char *kSuffixes[] = {
		".weight_scale_inv",
		".weight_scale",
		".input_scale",
		".activation_scale",
		".weight",
		".bias",
	};
	for (const char *suf : kSuffixes) {
		const size_t slen = std::strlen(suf);
		if (name.size() >= slen &&
		    name.compare(name.size() - slen, slen, suf) == 0) {
			stem   = name.substr(0u, name.size() - slen);
			suffix = suf + 1u;
			return true;
		}
	}
	return false;
}

bool is_fp8_aux_suffix(const std::string &suffix)
{
	return suffix == "weight_scale_inv" ||
	       suffix == "weight_scale" ||
	       suffix == "input_scale" ||
	       suffix == "activation_scale";
}

bool is_scalar_shape_2d(const std::vector<uint64_t> &sh)
{
	return sh.empty() ||
	       (sh.size() == 1u && sh[0] == 1u) ||
	       (sh.size() == 2u && sh[0] == 1u && sh[1] == 1u);
}

bool is_scalar_shape_3d(const std::vector<uint64_t> &sh)
{
	return is_scalar_shape_2d(sh) ||
	       (sh.size() == 3u && sh[0] == 1u && sh[1] == 1u && sh[2] == 1u);
}

bool is_per_expert_scalar_shape(const std::vector<uint64_t> &sh, uint64_t E)
{
	return (sh.size() == 1u && sh[0] == E) ||
	       (sh.size() == 2u && sh[0] == E && sh[1] == 1u) ||
	       (sh.size() == 3u && sh[0] == E && sh[1] == 1u && sh[2] == 1u);
}

bool is_output_vec_shape_2d(const std::vector<uint64_t> &sh, uint64_t R)
{
	return (sh.size() == 1u && sh[0] == R) ||
	       (sh.size() == 2u && sh[0] == R && sh[1] == 1u);
}

bool is_output_vec_shape_3d(const std::vector<uint64_t> &sh, uint64_t E, uint64_t R)
{
	return (sh.size() == 2u && sh[0] == E && sh[1] == R) ||
	       (sh.size() == 3u && sh[0] == E && sh[1] == R && sh[2] == 1u);
}

bool resolve_tiled2d_block_size(uint64_t R,
				uint64_t K,
				uint64_t Sr,
				uint64_t Sk,
				bool has_block_size,
				uint16_t cfg_br,
				uint16_t cfg_bk,
				uint16_t &out_tr,
				uint16_t &out_tk)
{
	if (Sr == 0u || Sk == 0u)
		return false;
	if (has_block_size) {
		if (Sr != ceil_div_u64(R, static_cast<uint64_t>(cfg_br)) ||
		    Sk != ceil_div_u64(K, static_cast<uint64_t>(cfg_bk)))
			return false;
		out_tr = cfg_br;
		out_tk = cfg_bk;
		return true;
	}
	if ((R % Sr) != 0u || (K % Sk) != 0u)
		return false;
	const uint64_t br = R / Sr;
	const uint64_t bk = K / Sk;
	if (br == 0u || br > 65535u || bk == 0u || bk > 65535u)
		return false;
	out_tr = static_cast<uint16_t>(br);
	out_tk = static_cast<uint16_t>(bk);
	return true;
}

} /* namespace */

int Fp8SafetensorsStore::build_canonical_recipes(std::string *err)
{
	const JsonValue &config_json = archive_.config_json();
	ModelConfig &cfg             = archive_.mutable_config();
	const auto &raw_tensors      = archive_.raw_tensors();

	auto find_qcfg_with_method = [](const JsonValue *obj) -> const JsonValue * {
		if (!obj || !obj->is_object())
			return nullptr;
		for (const char *key : {"quantization", "quantization_config"}) {
			if (const JsonValue *q = obj->find(key); q && q->is_object()) {
				if (const JsonValue *qm = q->find("quant_method");
				    qm && qm->is_string() && !qm->as_string().empty())
					return q;
			}
		}
		return nullptr;
	};
	auto find_qcfg_nonempty = [](const JsonValue *obj) -> const JsonValue * {
		if (!obj || !obj->is_object())
			return nullptr;
		for (const char *key : {"quantization", "quantization_config"}) {
			if (const JsonValue *q = obj->find(key);
			    q && q->is_object() && !q->as_object().empty())
				return q;
		}
		return nullptr;
	};
	const JsonValue *tc = config_json.find("text_config");
	if (tc && !tc->is_object())
		tc = nullptr;

	const JsonValue *qcfg = find_qcfg_with_method(&config_json);
	if (!qcfg)
		qcfg = find_qcfg_with_method(tc);
	if (!qcfg)
		qcfg = find_qcfg_nonempty(&config_json);
	if (!qcfg)
		qcfg = find_qcfg_nonempty(tc);

	bool     has_block_size = false;
	uint16_t cfg_br         = 0u;
	uint16_t cfg_bk         = 0u;

	if (qcfg && qcfg->is_object()) {
		if (const JsonValue *fv = qcfg->find("fmt"); fv && !fv->is_null()) {
			if (!fv->is_string() || fv->as_string() != "e4m3") {
				const std::string got = fv->is_string() ? fv->as_string() : "<non-string>";
				set_err(err, "unsupported FP8 fmt '" + got + "' (only 'e4m3' is supported)");
				return -ENOTSUP;
			}
		}
		if (const JsonValue *av = qcfg->find("activation_scheme"); av && !av->is_null()) {
			if (!av->is_string() ||
			    (av->as_string() != "dynamic" && av->as_string() != "static")) {
				const std::string got = av->is_string() ? av->as_string() : "<non-string>";
				set_err(err, "unsupported FP8 activation_scheme '" + got +
					     "' (expected 'dynamic' or 'static')");
				return -ENOTSUP;
			}
		}
		if (const JsonValue *bv = qcfg->find("weight_block_size"); bv && !bv->is_null()) {
			if (!bv->is_array() || bv->as_array().size() != 2u ||
			    !bv->as_array()[0].is_int() || !bv->as_array()[1].is_int()) {
				set_err(err, "invalid FP8 weight_block_size (expected 2-element integer array [br, bk])");
				return -EINVAL;
			}
			const int64_t br_raw = bv->as_array()[0].as_int(-1);
			const int64_t bk_raw = bv->as_array()[1].as_int(-1);
			if (br_raw < 1 || br_raw > 65535 || bk_raw < 1 || bk_raw > 65535) {
				set_err(err, "invalid FP8 weight_block_size values (expected 1 <= br, bk <= 65535)");
				return -EINVAL;
			}
			has_block_size = true;
			cfg_br = static_cast<uint16_t>(br_raw);
			cfg_bk = static_cast<uint16_t>(bk_raw);
		}
		if (const JsonValue *ub = qcfg->find("activation_scale_ub"); ub && !ub->is_null()) {
			const double ub_val = ub->as_double(-1.0);
			if (!ub->is_number() || !std::isfinite(ub_val) || ub_val <= 0.0) {
				set_err(err, "invalid fbgemm_fp8 activation_scale_ub (expected "
				             "positive finite number)");
				return -EINVAL;
			}
		}
	}

	std::map<SfExpertKey, std::map<uint32_t, Recipe>> per_expert_map;

	auto build_single_recipe = [&](const std::string &raw_name, const std::string &canon,
	                               const SafetensorsRawTensor &rt, Recipe &rec) -> int {
		rec = Recipe{};
		rec.view.name = canon;
		rec.primary   = rt;

		std::string raw_stem, raw_suf;
		const bool has_suf = fp8_split_suffix(raw_name, raw_stem, raw_suf);

		/* Case 1: Native 2-plane FP8 E4M3FN quantized weight */
		if (rt.dtype == PlaneDtype::F8E4M3) {
			if (!has_suf || raw_suf != "weight") {
				set_err(err, "FP8 E4M3 tensor '" + raw_name + "' must have .weight suffix");
				return -EINVAL;
			}
			auto it_inv = raw_tensors.find(raw_stem + ".weight_scale_inv");
			auto it_sc  = raw_tensors.find(raw_stem + ".weight_scale");
			if (it_inv != raw_tensors.end() && it_sc != raw_tensors.end()) {
				set_err(err, "ambiguous FP8 scale tensors (both .weight_scale_inv and "
					     ".weight_scale present) on '" + raw_name + "'");
				return -EINVAL;
			}
			if (it_inv == raw_tensors.end() && it_sc == raw_tensors.end()) {
				set_err(err, "missing FP8 scale tensor (.weight_scale_inv or .weight_scale) on '" +
					     raw_name + "'");
				return -EINVAL;
			}
			const SafetensorsRawTensor &sc =
				(it_inv != raw_tensors.end()) ? it_inv->second : it_sc->second;
			if (!plane_dtype_is_float(sc.dtype)) {
				set_err(err, "unsupported non-float FP8 scale dtype on '" + sc.raw_name + "'");
				return -EINVAL;
			}
			const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(sc.dtype));
			if (elem == 0u) {
				set_err(err, "invalid FP8 scale dtype byte width on '" + sc.raw_name + "'");
				return -EINVAL;
			}

			if (rt.shape.size() != 2u && rt.shape.size() != 3u) {
				set_err(err, "unexpected FP8 weight rank on '" + raw_name + "'");
				return -EINVAL;
			}

			const bool     is_3d = (rt.shape.size() == 3u);
			const uint64_t E     = is_3d ? rt.shape[0] : 1u;
			const uint64_t R     = is_3d ? rt.shape[1] : rt.shape[0];
			const uint64_t K     = is_3d ? rt.shape[2] : rt.shape[1];
			if (E == 0u || R == 0u || K == 0u ||
			    K > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
			    E > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
				set_err(err, "invalid FP8 weight dimensions on '" + raw_name + "'");
				return -EINVAL;
			}

			uint64_t w_exp_stride = 0u;
			if (!checked_mul_u64(R, K, w_exp_stride)) {
				set_err(err, "FP8 weight stride overflow on '" + raw_name + "'");
				return -EINVAL;
			}

			PlaneLayout s_layout     = PlaneLayout::Tiled2D;
			uint16_t    s_tile_r     = 1u;
			uint16_t    s_tile_k     = 1u;
			uint64_t    s_row_bytes  = 0u;
			uint64_t    s_exp_stride = 0u;
			uint64_t    s_expected   = 0u;

			const bool allow_output_vec =
				(!has_block_size ||
				 (cfg_br == 1u && static_cast<uint64_t>(cfg_bk) >= K));

			if (!is_3d) {
				if (is_scalar_shape_2d(sc.shape)) {
					s_layout     = PlaneLayout::InputVec;
					s_tile_r     = 1u;
					s_tile_k     = 1u;
					s_row_bytes  = elem;
					s_exp_stride = 0u;
					s_expected   = elem;
				} else if (is_output_vec_shape_2d(sc.shape, R) && allow_output_vec) {
					s_layout     = PlaneLayout::OutputVec;
					s_tile_r     = 1u;
					s_tile_k     = 1u;
					s_row_bytes  = elem;
					if (!checked_mul_u64(R, elem, s_exp_stride)) {
						set_err(err, "FP8 scale byte size overflow on '" + sc.raw_name + "'");
						return -EINVAL;
					}
					s_expected = s_exp_stride;
				} else if (sc.shape.size() == 2u) {
					const uint64_t Sr = sc.shape[0];
					const uint64_t Sk = sc.shape[1];
					if (!resolve_tiled2d_block_size(R, K, Sr, Sk,
									has_block_size, cfg_br, cfg_bk,
									s_tile_r, s_tile_k)) {
						set_err(err, "incompatible 2D FP8 scale shape on '" + sc.raw_name + "'");
						return -EINVAL;
					}
					s_layout = PlaneLayout::Tiled2D;
					if (!checked_mul_u64(Sk, elem, s_row_bytes) ||
					    s_row_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
					    !checked_mul_u64(Sr, s_row_bytes, s_exp_stride)) {
						set_err(err, "FP8 Tiled2D scale stride overflow on '" + sc.raw_name + "'");
						return -EINVAL;
					}
					s_expected = s_exp_stride;
				} else {
					set_err(err, "incompatible 2D FP8 scale shape on '" + sc.raw_name + "'");
					return -EINVAL;
				}
			} else {
				if (is_scalar_shape_3d(sc.shape)) {
					s_layout     = PlaneLayout::InputVec;
					s_tile_r     = 1u;
					s_tile_k     = 1u;
					s_row_bytes  = elem;
					s_exp_stride = 0u;
					s_expected   = elem;
				} else if (is_per_expert_scalar_shape(sc.shape, E)) {
					s_layout     = PlaneLayout::InputVec;
					s_tile_r     = 1u;
					s_tile_k     = 1u;
					s_row_bytes  = elem;
					s_exp_stride = elem;
					if (!checked_mul_u64(E, elem, s_expected)) {
						set_err(err, "FP8 3D scale size overflow on '" + sc.raw_name + "'");
						return -EINVAL;
					}
				} else if (is_output_vec_shape_3d(sc.shape, E, R) && allow_output_vec) {
					s_layout     = PlaneLayout::OutputVec;
					s_tile_r     = 1u;
					s_tile_k     = 1u;
					s_row_bytes  = elem;
					if (!checked_mul_u64(R, elem, s_exp_stride) ||
					    !checked_mul_u64(E, s_exp_stride, s_expected)) {
						set_err(err, "FP8 3D OutputVec scale overflow on '" + sc.raw_name + "'");
						return -EINVAL;
					}
				} else if (sc.shape.size() == 3u && sc.shape[0] == E) {
					const uint64_t Sr = sc.shape[1];
					const uint64_t Sk = sc.shape[2];
					if (!resolve_tiled2d_block_size(R, K, Sr, Sk,
									has_block_size, cfg_br, cfg_bk,
									s_tile_r, s_tile_k)) {
						set_err(err, "incompatible 3D FP8 scale shape on '" + sc.raw_name + "'");
						return -EINVAL;
					}
					s_layout = PlaneLayout::Tiled2D;
					if (!checked_mul_u64(Sk, elem, s_row_bytes) ||
					    s_row_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
					    !checked_mul_u64(Sr, s_row_bytes, s_exp_stride) ||
					    !checked_mul_u64(E, s_exp_stride, s_expected)) {
						set_err(err, "FP8 3D Tiled2D scale overflow on '" + sc.raw_name + "'");
						return -EINVAL;
					}
				} else {
					set_err(err, "incompatible 3D FP8 scale shape on '" + sc.raw_name + "'");
					return -EINVAL;
				}
			}

			if (s_expected != static_cast<uint64_t>(sc.nbytes)) {
				set_err(err, "FP8 scale byte count mismatch on '" + sc.raw_name + "'");
				return -EINVAL;
			}

			rec.is_custom = true;

			rec.view.format  = WeightFormat::Fp8Block2D;
			rec.view.type    = GgmlType::Unknown;
			rec.view.ndims   = is_3d ? 3u : 2u;
			rec.view.dims[0] = K;
			rec.view.dims[1] = R;
			rec.view.dims[2] = is_3d ? E : 1u;
			rec.view.dims[3] = 1u;
			rec.view.data    = rt.data;
			rec.view.nbytes  = rt.nbytes;

			WeightBundle &wb = rec.view.bundle;
			wb.format       = WeightFormat::Fp8Block2D;
			wb.ggml_type    = GgmlType::Unknown;
			wb.n_planes     = 2u;
			wb.bits         = 8u;
			wb.group_size   = (s_layout == PlaneLayout::Tiled2D) ? static_cast<uint32_t>(s_tile_k) : 0u;
			wb.materialized = true;

			wb.planes[0] = WeightPlane{
				rt.data,
				rt.nbytes,
				static_cast<uint32_t>(K),
				w_exp_stride,
				PlaneDtype::F8E4M3,
				PlaneLayout::RowMajor,
				1u,
				1u,
				0u,
			};
			wb.planes[1] = WeightPlane{
				sc.data,
				sc.nbytes,
				static_cast<uint32_t>(s_row_bytes),
				s_exp_stride,
				sc.dtype,
				s_layout,
				s_tile_r,
				s_tile_k,
				0u,
			};
			return 0;
		}

		/* Case 2 & 3: Common transforms (Qwen3.5+ / Mamba-2 / ShortConv) and Direct unquantized tensors */
		SfCommonTransform common_kind = SfCommonTransform::Direct;
		TensorView tv{};
		const int crc =
			sf_classify_common_unquantized_tensor(cfg, canon, rt, common_kind, tv, err);
		if (crc != 0)
			return crc;
		rec.is_custom = false;
		rec.common = common_kind;
		rec.view = std::move(tv);
		return 0;
	};

	for (const auto &kv : raw_tensors) {
		const std::string &raw_name = kv.first;
		std::string raw_stem, raw_suf;
		if (fp8_split_suffix(raw_name, raw_stem, raw_suf) && is_fp8_aux_suffix(raw_suf))
			continue;

		std::string stripped = hf_strip_prefix(raw_name);
		std::string canon;
		int32_t     exp_idx   = -1;
		std::string exp_kind;
		uint32_t    exp_layer = 0u;
		if (hf_is_vision_key(raw_name)) {
			if (!hf_map_vision_tensor_name(raw_name, canon))
				continue;
			if (canon == "vision.patch_embed.weight")
				has_vision_ = true;

		} else if (!hf_map_to_canonical(stripped, cfg, canon, &exp_idx, &exp_kind, &exp_layer)) {
			continue;
		}
		if (sf_is_ple_metadata_canonical(canon))
			continue;

		Recipe rec;
		int rc = build_single_recipe(raw_name, canon, kv.second, rec);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			auto &emap = per_expert_map[SfExpertKey{exp_layer, exp_kind}];
			const uint32_t eidx = static_cast<uint32_t>(exp_idx);
			if (emap.count(eidx) != 0u) {
				set_err(err, "duplicate expert index " + std::to_string(eidx) +
					     " for layer " + std::to_string(exp_layer) + " " +
					     exp_kind + " (raw '" + raw_name + "')");
				return -EINVAL;
			}
			emap.emplace(eidx, std::move(rec));
		} else {
			rc = add_recipe(std::move(rec), err);
			if (rc != 0)
				return rc;
		}
	}

	const int stack_rc = assemble_common_stacked_experts(per_expert_map, err);
	if (stack_rc != 0)
		return stack_rc;

	hf_reconcile_model_config([this](const std::string &name) { return find_tensor(name); },
	                          cfg);

	return 0;
}

} /* namespace cinder */
