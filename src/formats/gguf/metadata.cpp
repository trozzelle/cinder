/*
 * Cinder: formats/gguf/metadata.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"
#include <cerrno>
#include <cmath>

namespace cinder
{
using namespace cinder::gguf_detail;

namespace
{

bool is_inkling2_owned_expert_weight(const std::string &name)
{
	return name.rfind("blk.", 0) == 0 && (ends_with(name, ".ffn_gate_up_exps.weight") ||
	                                      ends_with(name, ".ffn_down_exps.weight"));
}

bool is_gemma4_owned_router_weight(const std::string &name)
{
	return name.rfind("blk.", 0) == 0 && (ends_with(name, ".ffn_gate_inp.weight") ||
	                                      ends_with(name, ".ffn_down_exps.weight"));
}

int decode_gguf_scale_values(const TensorView &stv, uint64_t expected_experts, bool is_3d,
                             bool require_positive, std::vector<float> &out_vals, std::string *err)
{
	if (stv.type != GgmlType::F32 && stv.type != GgmlType::F16 && stv.type != GgmlType::BF16) {
		set_err(err, "unsupported dtype for companion scale tensor '" + stv.name + "'");
		return -ENOTSUP;
	}
	const uint64_t ne = stv.nelements();
	const bool shape_ok = is_3d ? (ne == 1u || ne == expected_experts) : (ne == 1u);
	if (!shape_ok || ne == 0u || !stv.data) {
		set_err(err, "invalid shape for companion scale tensor '" + stv.name + "'");
		return -EINVAL;
	}
	out_vals.resize(static_cast<size_t>(ne));
	dequantize_row(stv.type, stv.data, ne, out_vals.data());
	for (float v : out_vals) {
		if (!std::isfinite(v) || (require_positive && !(v > 0.0f))) {
			set_err(err, "invalid value in companion scale tensor '" + stv.name + "'");
			return -EINVAL;
		}
	}
	return 0;
}

} /* namespace */

int GgufFile::link_scale_companions(std::string *err)
{
	scale_companion_index_.clear();
	std::string arch;
	get_string("general.architecture", arch);
	const bool is_inkling2 = (arch == "inkling2_loop");
	const bool is_gemma4 = (arch == "gemma4");

	std::vector<float> vals;
	for (TensorView &tv : tensors_) {
		if (tv.ndims != 2u && tv.ndims != 3u)
			continue;
		if (!ends_with(tv.name, ".weight") || is_ple_embd_weight_name(tv.name))
			continue;
		const std::string stem = tv.name.substr(0, tv.name.size() - 7u);
		const bool is_3d = (tv.ndims == 3u);
		const uint64_t exp_count = is_3d ? tv.dims[2] : 1u;

		/* Validate optional <stem>.input_scale (calibration scalar, unused by FP32/FP16 activations). */
		auto it_in = tensor_index_.find(stem + ".input_scale");
		if (it_in != tensor_index_.end()) {
			int rc = decode_gguf_scale_values(tensors_[it_in->second], exp_count, is_3d,
			                                  /*require_positive=*/true, vals, err);
			if (rc != 0)
				return rc;
		}

		auto it_sc = tensor_index_.find(stem + ".scale");
		if (it_sc == tensor_index_.end())
			continue;

		/* Gemma 4 owns ffn_gate_inp.scale (router.scale [d_model]) and
		 * ffn_down_exps.scale (router.per_expert_scale [n_experts]) as model tensors. */
		if (is_gemma4 && is_gemma4_owned_router_weight(tv.name))
			continue;

		const TensorView &stv = tensors_[it_sc->second];
		int rc = decode_gguf_scale_values(stv, exp_count, is_3d,
		                                  /*require_positive=*/false, vals, err);
		if (rc != 0)
			return rc;

		/* Inkling 2 owns ffn_gate_up_exps.scale and ffn_down_exps.scale separately. */
		if (is_inkling2 && is_inkling2_owned_expert_weight(tv.name)) {
			if (stv.nelements() != exp_count) {
				set_err(err, "invalid shape for Inkling 2 expert scale tensor '" +
				                     stv.name + "'");
				return -EINVAL;
			}
			continue;
		}

		WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (wb.n_planes != 1u) {
			set_err(err, "cannot attach companion scale to '" + tv.name + "'");
			return -EINVAL;
		}
		wb.n_planes = 2u;
		wb.format_flags = kGgmlFlagHasGlobalScale;
		wb.planes[1] = WeightPlane{};
		wb.planes[1].dtype = PlaneDtype::F32;
		wb.planes[1].layout = PlaneLayout::InputVec;
		wb.planes[1].row_bytes = 0u;
		wb.planes[1].nbytes = static_cast<size_t>(stv.nelements() * 4u);
		wb.planes[1].expert_stride = (is_3d && stv.nelements() == exp_count) ? 4u : 0u;
		wb.planes[1].tile_r = 1u;
		wb.planes[1].tile_k = 1u;
		wb.planes[1].tile_row_phase = 0u;
		if (stv.type == GgmlType::F32) {
			wb.planes[1].data = stv.data;
			wb.materialized = true;
		} else {
			wb.planes[1].data = nullptr;
			wb.materialized = false;
			scale_companion_index_[tv.name] = it_sc->second;
		}
		tv.bundle = wb;
	}
	return 0;
}

const GgufMetaEntry *GgufFile::find_meta(const std::string &key) const
{
	auto it = meta_.find(key);
	return it != meta_.end() ? &it->second : nullptr;
}

void GgufFile::for_each_meta(
	const std::function<void(const std::string &, const GgufMetaEntry &)> &fn) const
{
	if (!fn)
		return;
	for (const std::string &key : meta_order_) {
		auto it = meta_.find(key);
		if (it != meta_.end())
			fn(it->first, it->second);
	}
}

bool GgufFile::get_string(const std::string &key, std::string &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::String)
		return false;
	out = e->str;
	return true;
}

bool GgufFile::get_u32(const std::string &key, uint32_t &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e)
		return false;
	switch (e->type) {
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
		if (e->u64 > std::numeric_limits<uint32_t>::max())
			return false;
		out = static_cast<uint32_t>(e->u64);
		return true;
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		if (e->i64 < 0 ||
		    static_cast<uint64_t>(e->i64) > std::numeric_limits<uint32_t>::max())
			return false;
		out = static_cast<uint32_t>(e->i64);
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_i32(const std::string &key, int32_t &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e)
		return false;
	switch (e->type) {
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		if (e->i64 < std::numeric_limits<int32_t>::min() ||
		    e->i64 > std::numeric_limits<int32_t>::max())
			return false;
		out = static_cast<int32_t>(e->i64);
		return true;
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
		if (e->u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
			return false;
		out = static_cast<int32_t>(e->u64);
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_f32(const std::string &key, float &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e)
		return false;
	if (e->type == GgufValType::Float32 || e->type == GgufValType::Float64) {
		out = static_cast<float>(e->f64);
		return true;
	}
	return false;
}

bool GgufFile::get_bool(const std::string &key, bool &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Bool)
		return false;
	out = e->b;
	return true;
}

bool GgufFile::get_string_array(const std::string &key, std::vector<std::string> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array || e->elem_type != GgufValType::String)
		return false;
	out = e->str_arr;
	return true;
}

bool GgufFile::get_f32_array(const std::string &key, std::vector<float> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;
	if (e->elem_type != GgufValType::Float32 && e->elem_type != GgufValType::Float64)
		return false;
	out.resize(e->f64_arr.size());
	for (size_t i = 0; i < e->f64_arr.size(); i++)
		out[i] = static_cast<float>(e->f64_arr[i]);
	return true;
}

bool GgufFile::get_i32_array(const std::string &key, std::vector<int32_t> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;

	switch (e->elem_type) {
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		out.resize(e->i64_arr.size());
		for (size_t i = 0; i < e->i64_arr.size(); i++) {
			if (e->i64_arr[i] < std::numeric_limits<int32_t>::min() ||
			    e->i64_arr[i] > std::numeric_limits<int32_t>::max()) {
				out.clear();
				return false;
			}
			out[i] = static_cast<int32_t>(e->i64_arr[i]);
		}
		return true;
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
	case GgufValType::Bool:
		out.resize(e->u64_arr.size());
		for (size_t i = 0; i < e->u64_arr.size(); i++) {
			if (e->u64_arr[i] >
			    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
				out.clear();
				return false;
			}
			out[i] = static_cast<int32_t>(e->u64_arr[i]);
		}
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_u32_array(const std::string &key, std::vector<uint32_t> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;

	switch (e->elem_type) {
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
	case GgufValType::Bool:
		out.resize(e->u64_arr.size());
		for (size_t i = 0; i < e->u64_arr.size(); i++) {
			if (e->u64_arr[i] > std::numeric_limits<uint32_t>::max()) {
				out.clear();
				return false;
			}
			out[i] = static_cast<uint32_t>(e->u64_arr[i]);
		}
		return true;
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		out.resize(e->i64_arr.size());
		for (size_t i = 0; i < e->i64_arr.size(); i++) {
			if (e->i64_arr[i] < 0 || static_cast<uint64_t>(e->i64_arr[i]) >
			                                 std::numeric_limits<uint32_t>::max()) {
				out.clear();
				return false;
			}
			out[i] = static_cast<uint32_t>(e->i64_arr[i]);
		}
		return true;
	default:
		return false;
	}
}

bool GgufFile::get_u64_array(const std::string &key, std::vector<uint64_t> &out) const
{
	const GgufMetaEntry *e = find_meta(key);
	if (!e || e->type != GgufValType::Array)
		return false;

	switch (e->elem_type) {
	case GgufValType::Uint8:
	case GgufValType::Uint16:
	case GgufValType::Uint32:
	case GgufValType::Uint64:
	case GgufValType::Bool:
		out = e->u64_arr;
		return true;
	case GgufValType::Int8:
	case GgufValType::Int16:
	case GgufValType::Int32:
	case GgufValType::Int64:
		out.resize(e->i64_arr.size());
		for (size_t i = 0; i < e->i64_arr.size(); i++) {
			if (e->i64_arr[i] < 0) {
				out.clear();
				return false;
			}
			out[i] = static_cast<uint64_t>(e->i64_arr[i]);
		}
		return true;
	default:
		return false;
	}
}

const TensorView *GgufFile::find_tensor(const std::string &name) const
{
	auto it = tensor_index_.find(name);
	if (it == tensor_index_.end())
		return nullptr;
	return &tensors_[it->second];
}

void GgufFile::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorView &tv : tensors_)
		fn(tv.name, tv);
}

const GgufRawTensorDesc *GgufFile::raw_tensor_desc(size_t idx) const
{
	return (idx < raw_tensors_.size()) ? &raw_tensors_[idx] : nullptr;
}

} /* namespace cinder */
