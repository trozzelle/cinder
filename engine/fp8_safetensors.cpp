/*
 * Cinder: engine/fp8_safetensors.cpp
 *
 * Hugging Face FP8 E4M3FN safetensors ModelStore built atop SafetensorsHfArchive.
 * Emits zero-copy native 2-plane WeightBundles (F8E4M3 weights + Tiled2D /
 * OutputVec / InputVec float scales) via materialize_bundle().
 */

#include "fp8_safetensors.h"
#include "ggml_dequant.h"
#include "quant_format.h"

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

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() &&
	       s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

uint64_t ceil_div_u64(uint64_t n, uint64_t d)
{
	return (n / d) + ((n % d) != 0u ? 1u : 0u);
}

float read_scalar_f32(const uint8_t *p, PlaneDtype dt, size_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, p + idx * 4u, 4u);
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(p + idx * 2u));
	if (dt == PlaneDtype::BF16)
		return bf16_to_f32(read_u16_le(p + idx * 2u));
	return 0.0f;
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

Fp8SafetensorsStore::~Fp8SafetensorsStore()
{
	close();
}

void Fp8SafetensorsStore::close()
{
	archive_.close();
	recipes_.clear();
	has_vision_ = false;
	recipe_index_.clear();
}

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

	struct ExpertKey {
		uint32_t    layer;
		std::string kind;
		bool operator<(const ExpertKey &o) const
		{
			return layer != o.layer ? layer < o.layer : kind < o.kind;
		}
	};
	std::map<ExpertKey, std::map<uint32_t, TensorRecipe>> per_expert_map;

	auto build_single_recipe = [&](const std::string &raw_name,
				       const std::string &canon,
				       const SafetensorsRawTensor &rt,
				       TensorRecipe &rec) -> int {
		rec = TensorRecipe{};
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

			rec.transform = TransformKind::Fp8Block2D;
			rec.scales    = sc;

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

		/* Case 2: Special numerical transforms for Qwen3.5+ */
		if (ends_with(canon, ".ssm_a") || ends_with(canon, ".ssm_conv1d.weight") ||
		    hf_is_zero_centered_norm(cfg.arch, canon) ||
		    ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			if (!plane_dtype_is_float(rt.dtype)) {
				set_err(err, "unsupported non-float dtype on transformed tensor '" + raw_name + "'");
				return -EINVAL;
			}
		}

		if (ends_with(canon, ".ssm_a")) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected ssm_a rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "ssm_a byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::NegExpF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_conv1d.weight")) {
			if (rt.shape.size() < 2u || rt.shape.size() > 3u) {
				set_err(err, "unexpected conv1d shape on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t C = rt.shape[0];
			uint64_t K = 0u;
			if (rt.shape.size() == 3u) {
				if (rt.shape[1] == 1u)
					K = rt.shape[2];
				else if (rt.shape[2] == 1u)
					K = rt.shape[1];
				else {
					set_err(err, "3D conv1d weight must have a singleton dim on '" + raw_name + "'");
					return -EINVAL;
				}
			} else {
				K = rt.shape[1];
			}
			uint64_t kc = 0u, nb = 0u;
			if (!checked_mul_u64(K, C, kc) || !checked_mul_u64(kc, 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "conv1d byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::CastF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 2u;
			rec.view.dims[0] = K;
			rec.view.dims[1] = C;
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (hf_is_zero_centered_norm(cfg.arch, canon)) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected RMSNorm rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "RMSNorm byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::NormAddOneF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected 1D SSM tensor rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "1D SSM tensor byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::CastF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}

		/* Case 3: Direct unquantized tensor (F32 / F16 / BF16) */
		GgmlType gt = GgmlType::Unknown;
		if (rt.dtype == PlaneDtype::F32)       gt = GgmlType::F32;
		else if (rt.dtype == PlaneDtype::F16)  gt = GgmlType::F16;
		else if (rt.dtype == PlaneDtype::BF16) gt = GgmlType::BF16;
		else {
			set_err(err, "unsupported unquantized dtype on '" + raw_name + "'");
			return -ENOTSUP;
		}

		rec.transform   = TransformKind::Direct;
		rec.view.format = WeightFormat::GgmlBlock;
		rec.view.type   = gt;
		if (canon == "vision.patch_embed.weight" && rt.shape.size() > 2u) {
			/* Conv patch kernel [out, in, (t,) kh, kw] -> 2D [in_flat, out]. */
			uint64_t in_flat = 1u;
			for (size_t i = 1u; i < rt.shape.size(); i++)
				in_flat *= rt.shape[i];
			rec.view.ndims   = 2u;
			rec.view.dims[0] = in_flat;
			rec.view.dims[1] = rt.shape[0];
		} else if (canon == "vision.pos_embed.weight" && rt.shape.size() == 3u) {
			rec.view.ndims = 2u;
			rec.view.dims[0] = rt.shape[2];
			rec.view.dims[1] = rt.shape[0] * rt.shape[1];
		} else if (rt.shape.empty() && rt.nbytes > 0u) {
			rec.view.ndims = 1u;
			rec.view.dims[0] = 1u;
		} else {
			rec.view.ndims = static_cast<uint32_t>(std::min<size_t>(rt.shape.size(), 4u));
			for (uint32_t i = 0u; i < rec.view.ndims; i++)
				rec.view.dims[i] = rt.shape[rec.view.ndims - 1u - i];
		}
		rec.view.data   = rt.data;
		rec.view.nbytes = rt.nbytes;
		rec.view.bundle = weight_bundle_from_tensor_view(rec.view);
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

		TensorRecipe rec;
		int rc = build_single_recipe(raw_name, canon, kv.second, rec);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			auto &emap = per_expert_map[ExpertKey{exp_layer, exp_kind}];
			const uint32_t eidx = static_cast<uint32_t>(exp_idx);
			if (emap.count(eidx) != 0u) {
				set_err(err, "duplicate expert index " + std::to_string(eidx) +
					     " for layer " + std::to_string(exp_layer) + " " +
					     exp_kind + " (raw '" + raw_name + "')");
				return -EINVAL;
			}
			emap.emplace(eidx, std::move(rec));
		} else {
			if (recipe_index_.count(canon) != 0u) {
				set_err(err, "duplicate canonical tensor '" + canon +
					     "' (raw '" + raw_name + "')");
				return -EINVAL;
			}
			recipe_index_[canon] = recipes_.size();
			recipes_.push_back(std::move(rec));
		}
	}

	/* Assemble stacked 3D MoE tensors for checkpoints storing experts.{e}.* separately */
	for (auto &ekv : per_expert_map) {
		const ExpertKey &ek = ekv.first;
		const auto &emap    = ekv.second;
		if (emap.empty())
			continue;
		const uint32_t E = static_cast<uint32_t>(emap.size());
		const TensorRecipe &first = emap.begin()->second;
		const std::string canon =
			"blk." + std::to_string(ek.layer) + ".ffn_" + ek.kind + "_exps.weight";

		if (first.view.ndims != 2u || first.view.dims[0] == 0u || first.view.dims[1] == 0u) {
			set_err(err, "invalid 2D expert shape for " + canon);
			return -EINVAL;
		}

		size_t stacked_bytes = 0u;
		if (!checked_mul_size(first.view.nbytes, static_cast<size_t>(E), stacked_bytes)) {
			set_err(err, "stacked expert byte size overflow for " + canon);
			return -EINVAL;
		}

		TensorRecipe stacked;
		stacked.transform                = TransformKind::StackedExperts;
		stacked.view.name                = canon;
		stacked.view.format              = first.view.format;
		stacked.view.type                = first.view.type;
		stacked.view.ndims               = 3u;
		stacked.view.dims[0]             = first.view.dims[0];
		stacked.view.dims[1]             = first.view.dims[1];
		stacked.view.dims[2]             = E;
		stacked.view.dims[3]             = 1u;
		stacked.view.nbytes              = stacked_bytes;
		stacked.view.data                = nullptr; /* unmaterialized until materialize_bundle() */
		stacked.view.bundle              = first.view.bundle;
		stacked.view.bundle.materialized = false;
		for (uint32_t p = 0u; p < stacked.view.bundle.n_planes; p++) {
			size_t plane_total = 0u;
			if (!checked_mul_size(first.view.bundle.planes[p].nbytes,
					      static_cast<size_t>(E), plane_total)) {
				set_err(err, "stacked expert plane byte overflow for " + canon);
				return -EINVAL;
			}
			stacked.view.bundle.planes[p].data   = nullptr;
			stacked.view.bundle.planes[p].nbytes = plane_total;
			stacked.view.bundle.planes[p].expert_stride =
				static_cast<uint64_t>(first.view.bundle.planes[p].nbytes);
		}

		stacked.expert_recipes.reserve(E);
		for (uint32_t e = 0u; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err, "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			const TensorView &ev = it->second.view;
			if (ev.ndims != 2u ||
			    ev.dims[0] != first.view.dims[0] ||
			    ev.dims[1] != first.view.dims[1] ||
			    ev.format != first.view.format ||
			    ev.type != first.view.type ||
			    ev.nbytes != first.view.nbytes ||
			    ev.bundle.n_planes != first.view.bundle.n_planes ||
			    ev.bundle.bits != first.view.bundle.bits ||
			    ev.bundle.group_size != first.view.bundle.group_size) {
				set_err(err, "heterogeneous expert quant/shape inside " + canon);
				return -EINVAL;
			}
			for (uint32_t p = 0u; p < ev.bundle.n_planes; p++) {
				if (ev.bundle.planes[p].dtype != first.view.bundle.planes[p].dtype ||
				    ev.bundle.planes[p].layout != first.view.bundle.planes[p].layout ||
				    ev.bundle.planes[p].tile_r != first.view.bundle.planes[p].tile_r ||
				    ev.bundle.planes[p].tile_k != first.view.bundle.planes[p].tile_k ||
				    ev.bundle.planes[p].tile_row_phase != first.view.bundle.planes[p].tile_row_phase ||
				    ev.bundle.planes[p].row_bytes != first.view.bundle.planes[p].row_bytes ||
				    ev.bundle.planes[p].nbytes != first.view.bundle.planes[p].nbytes) {
					set_err(err, "heterogeneous expert plane layout/dtype/size inside " + canon);
					return -EINVAL;
				}
			}
			stacked.expert_recipes.push_back(it->second);
		}
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon +
				     "' (conflicting native 3D and per-expert 2D experts)");
			return -EINVAL;
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}

	if (find_tensor("output.weight") == nullptr)
		cfg.tied_embeddings = true;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") !=
			    nullptr) {
				cfg.has_qk_norm = true;
				if (cfg.arch == ArchKind::Cohere)
					cfg.qk_norm_per_head_layernorm = true;
			}
			if (const TensorView *qv = find_tensor("blk." + std::to_string(l) + ".attn_q.weight")) {
				const uint64_t q_out  = qv->dims[1];
				const uint64_t base_q = static_cast<uint64_t>(cfg.n_heads) *
				                        cfg.head_dim_for_layer(l);
				if (q_out == base_q * 2u)
					cfg.has_attn_output_gate = true;
				else if (q_out == base_q)
					cfg.has_attn_output_gate = false;
			}
			break;
		}
	}
	if (cfg.n_mtp_layers > 0u) {
		const std::string mtp_pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (find_tensor(mtp_pfx + "nextn.eh_proj.weight") == nullptr)
			cfg.n_mtp_layers = 0u;
	}
	hf_reconcile_gptoss_moe_layout(
		[this](const std::string &name) { return find_tensor(name); }, cfg);

	return 0;
}

int Fp8SafetensorsStore::open(const std::string &path, std::string *err)

{
	close();
	int rc = archive_.open(path, err);
	if (rc != 0)
		return rc;
	rc = build_canonical_recipes(err);
	if (rc != 0) {
		close();
		return rc;
	}
	return 0;
}

const TensorView *Fp8SafetensorsStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void Fp8SafetensorsStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int Fp8SafetensorsStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "Fp8SafetensorsStore is not open");
		return -EINVAL;
	}
	out = archive_.config();
	return 0;
}

int Fp8SafetensorsStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "Fp8SafetensorsStore is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "model store does not contain a vision encoder");
		return -ENOTSUP;
	}
	return hf_parse_vision_config(archive_.dir_path(), archive_.config_json(), out, err);
}

int Fp8SafetensorsStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	return archive_.load_tokenizer(tok, err);
}

int Fp8SafetensorsStore::materialize_recipe(const TensorRecipe &rec,
					    std::vector<uint8_t> &scratch,
					    const uint8_t **out_ptr,
					    size_t *out_nbytes,
					    std::string *err) const
{
	switch (rec.transform) {
	case TransformKind::Direct:
		*out_ptr    = rec.primary.data;
		*out_nbytes = rec.primary.nbytes;
		return 0;

	case TransformKind::Fp8Block2D:
		set_err(err, "Fp8Block2D tensor '" + rec.view.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		if (!plane_dtype_is_float(rec.primary.dtype)) {
			set_err(err, "unsupported non-float dtype for transform on " + rec.view.name);
			return -EINVAL;
		}
		const size_t eb = plane_dtype_bytes(rec.primary.dtype);
		if (eb == 0u || (rec.primary.nbytes % eb) != 0u)
			return -EINVAL;
		const size_t n = rec.primary.nbytes / eb;
		size_t out_bytes = 0u;
		if (!checked_mul_size(n, sizeof(float), out_bytes))
			return -EINVAL;
		scratch.resize(out_bytes);
		auto *dst = reinterpret_cast<float *>(scratch.data());
		for (size_t i = 0u; i < n; i++) {
			float v = read_scalar_f32(rec.primary.data, rec.primary.dtype, i);
			if (rec.transform == TransformKind::NormAddOneF32)
				v += 1.0f;
			else if (rec.transform == TransformKind::NegExpF32)
				v = -std::exp(v);
			dst[i] = v;
		}
		*out_ptr    = scratch.data();
		*out_nbytes = out_bytes;
		return 0;
	}

	case TransformKind::StackedExperts: {
		if (rec.view.format == WeightFormat::Fp8Block2D || rec.view.bundle.n_planes > 1u) {
			set_err(err, "Fp8Block2D tensor '" + rec.view.name +
				     "' requires materialize_bundle() (no 1D repacking)");
			return -ENOTSUP;
		}
		scratch.clear();
		scratch.reserve(rec.view.nbytes);
		std::vector<uint8_t> one_scratch;
		for (const TensorRecipe &er : rec.expert_recipes) {
			const uint8_t *ep = nullptr;
			size_t en = 0u;
			int rc = materialize_recipe(er, one_scratch, &ep, &en, err);
			if (rc != 0)
				return rc;
			scratch.insert(scratch.end(), ep, ep + en);
		}
		*out_ptr    = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}
	}
	return -EINVAL;
}

int Fp8SafetensorsStore::materialize_recipe_bundle(const TensorRecipe &rec,
						   std::vector<std::vector<uint8_t>> &plane_scratch,
						   WeightBundle &out,
						   std::string *err) const
{
	plane_scratch.clear();
	switch (rec.transform) {
	case TransformKind::Direct:
		out = rec.view.bundle;
		if (out.n_planes == 0u)
			out = weight_bundle_from_tensor_view(rec.view);
		return 0;

	case TransformKind::Fp8Block2D:
		/* Zero-copy: both planes point directly into mmap'd safetensors shards. */
		out = rec.view.bundle;
		return (out.n_planes == 2u) ? 0 : -EINVAL;

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nbytes = 0u;
		int rc = materialize_recipe(rec, sc, &ptr, &nbytes, err);
		if (rc != 0)
			return rc;
		plane_scratch.push_back(std::move(sc));
		TensorView mv = rec.view;
		mv.data   = plane_scratch[0].data();
		mv.nbytes = nbytes;
		mv.bundle = WeightBundle{};
		out = weight_bundle_from_tensor_view(mv);
		if (out.n_planes == 0u) {
			out.format           = WeightFormat::GgmlBlock;
			out.ggml_type        = mv.type;
			out.materialized     = (mv.data != nullptr);
			out.n_planes         = 1u;
			out.planes[0].data   = mv.data;
			out.planes[0].nbytes = mv.nbytes;
			out.planes[0].dtype  = PlaneDtype::RawBlock;
		}
		return 0;
	}

	case TransformKind::StackedExperts: {
		if (rec.expert_recipes.empty())
			return -EINVAL;
		const uint32_t np = rec.view.bundle.n_planes;
		if (np == 0u || np > kMaxWeightPlanes)
			return -EINVAL;
		plane_scratch.resize(np);
		for (uint32_t p = 0u; p < np; p++)
			plane_scratch[p].reserve(rec.view.bundle.planes[p].nbytes);

		std::vector<std::vector<uint8_t>> one_scratch;
		for (const TensorRecipe &er : rec.expert_recipes) {
			WeightBundle eb{};
			int rc = materialize_recipe_bundle(er, one_scratch, eb, err);
			if (rc != 0)
				return rc;
			if (eb.n_planes != np)
				return -EINVAL;
			for (uint32_t p = 0u; p < np; p++) {
				if (!eb.planes[p].data && eb.planes[p].nbytes > 0u)
					return -EINVAL;
				if (eb.planes[p].nbytes > 0u) {
					plane_scratch[p].insert(plane_scratch[p].end(),
								eb.planes[p].data,
								eb.planes[p].data + eb.planes[p].nbytes);
				}
			}
		}

		out = rec.view.bundle;
		out.materialized = true;
		for (uint32_t p = 0u; p < np; p++) {
			out.planes[p].data   = plane_scratch[p].data();
			out.planes[p].nbytes = plane_scratch[p].size();
		}
		return 0;
	}
	}
	return -EINVAL;
}

int Fp8SafetensorsStore::materialize_tensor(const TensorView &tv,
					    std::vector<uint8_t> &scratch,
					    const uint8_t **out_ptr,
					    size_t *out_nbytes,
					    std::string *err) const
{
	/* Fail fast before touching/reserving scratch for any multi-plane or FP8 tensor. */
	if (tv.format == WeightFormat::Fp8Block2D || tv.bundle.n_planes > 1u) {
		set_err(err, "Fp8Block2D tensor '" + tv.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Fp8SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.view.format == WeightFormat::Fp8Block2D || rec.view.bundle.n_planes > 1u) {
		set_err(err, "Fp8Block2D tensor '" + rec.view.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	return materialize_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int Fp8SafetensorsStore::materialize_bundle(const TensorView &tv,
					    std::vector<std::vector<uint8_t>> &plane_scratch,
					    WeightBundle &out,
					    std::string *err) const
{
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Fp8SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::Fp8Block2D ||
	    rec.transform == TransformKind::StackedExperts) {
		return materialize_recipe_bundle(rec, plane_scratch, out, err);
	}
	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int Fp8SafetensorsStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                                  std::vector<std::vector<uint8_t>> &plane_scratch,
                                                  WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Fp8SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::StackedExperts) {
		if (expert_id >= rec.expert_recipes.size()) {
			set_err(err, "expert_id out of range in Fp8SafetensorsStore: " + tv.name);
			return -EINVAL;
		}
		int rc = materialize_recipe_bundle(rec.expert_recipes[expert_id], plane_scratch,
		                                   out, err);
		if (rc != 0)
			return rc;
		const uint32_t np = rec.view.bundle.n_planes;
		if (out.n_planes != np)
			return -EINVAL;
		for (uint32_t p = 0u; p < np; p++)
			out.planes[p].expert_stride = rec.view.bundle.planes[p].expert_stride;
		out.materialized = true;
		return 0;
	}
	return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out, err);
}

} /* namespace cinder */
