/*
 * Cinder: formats/fitq/fitq_materialize.cpp
 *
 * FITQ tensor lookup, config/vision/tokenizer accessors, materialization
 * (exact transforms, dense zero-copy, stacked/per-expert slices), and
 * prefix-cache fingerprinting.
 */

#include "core/model_config.h"
#include "formats/fitq/internal/fitq_store_internal.h"
#include "formats/fitq_store.h"
#include "formats/hf_config.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_fitq.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder
{
namespace
{

using fitq_detail::kMaxFitqHeaderBytes;
using fitq_detail::read_fitq_sidecar_file;
using fitq_detail::set_err;

float read_float_elem(const uint8_t *p, PlaneDtype dt, size_t idx)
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

} /* namespace */

const TensorView *FitqStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void FitqStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int FitqStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "FitqStore is not open");
		return -EINVAL;
	}
	out = cfg_;
	return 0;
}

int FitqStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "FitqStore is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "model store does not contain a vision encoder");
		return -ENOTSUP;
	}
	return hf_parse_vision_config(dir_path_, config_json_, out, err);
}

int FitqStore::resolve_tokenizer_source(TokenizerSource &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "FitqStore is not open");
		return -EINVAL;
	}
	/* Verify tokenizer/template/config sidecars against meta.source_files before reading (§2, §11.1) */
	for (const char *fname : {"config.json", "tokenizer.json", "tokenizer_config.json",
	                          "special_tokens_map.json", "chat_template.jinja"}) {
		const auto it = source_files_.find(fname);
		const bool listed = (it != source_files_.end());
		if (!listed && !has_source_files_)
			continue;
		const uint64_t cap =
			listed ? std::min<uint64_t>(it->second.bytes, kMaxFitqHeaderBytes)
			       : kMaxFitqHeaderBytes;
		bool exists = false;
		std::string raw;
		const int rrc = read_fitq_sidecar_file(hf_join_path(dir_path_, fname), cap, exists,
		                                       raw, err);
		if (rrc != 0)
			return rrc;
		if (listed) {
			if (!exists) {
				set_err(err,
				        std::string("missing listed FITQ source file: ") + fname);
				return -ENOENT;
			}
			const int rc = verify_source_file_if_listed(fname, raw, err);
			if (rc != 0)
				return rc;
		} else if (exists) {
			set_err(err, std::string("unlisted FITQ sidecar file present on disk: ") +
			                     fname);
			return -EINVAL;
		}
	}
	out = TokenizerSource{TokenizerSource::Kind::HfDir, nullptr, dir_path_};
	return 0;
}

int FitqStore::materialize_exact_recipe(const TensorRecipe &rec, std::vector<uint8_t> &scratch,
                                        const uint8_t **out_ptr, size_t *out_nbytes,
                                        std::string *err) const
{
	if (rec.transform == TransformKind::Direct) {
		*out_ptr = rec.view.data;
		*out_nbytes = rec.view.nbytes;
		return 0;
	}
	const size_t n_elems = rec.view.nbytes / 4u;
	scratch.resize(rec.view.nbytes);
	float *dst = reinterpret_cast<float *>(scratch.data());
	if (rec.transform == TransformKind::NormAddOneF32) {
		for (size_t i = 0u; i < n_elems; i++)
			dst[i] = read_float_elem(rec.exact_src.data, rec.exact_src.dtype, i) + 1.0f;
	} else if (rec.transform == TransformKind::NegExpF32) {
		for (size_t i = 0u; i < n_elems; i++)
			dst[i] = -std::exp(
				read_float_elem(rec.exact_src.data, rec.exact_src.dtype, i));
	} else if (rec.transform == TransformKind::CastF32) {
		for (size_t i = 0u; i < n_elems; i++)
			dst[i] = read_float_elem(rec.exact_src.data, rec.exact_src.dtype, i);
	} else {
		set_err(err, "unsupported FITQ exact transform");
		return -EINVAL;
	}
	*out_ptr = scratch.data();
	*out_nbytes = scratch.size();
	return 0;
}

int FitqStore::materialize_fitq_experts(const TensorRecipe &rec,
                                        std::vector<std::vector<uint8_t>> &plane_scratch,
                                        WeightBundle &out, std::string *err) const
{
	const WeightBundle &meta = rec.view.bundle;
	const uint32_t E = static_cast<uint32_t>(rec.fitq_experts.size());
	if (E == 0u || meta.n_planes < 2u || meta.n_planes > kMaxWeightPlanes) {
		set_err(err, "invalid FITQ expert recipe");
		return -EINVAL;
	}

	out = meta;
	plane_scratch.clear();
	plane_scratch.resize(meta.n_planes);

	/* Plane 0: weights */
	plane_scratch[0].assign(meta.planes[0].nbytes, 0u);
	for (uint32_t e = 0u; e < E; e++) {
		const FitqMatrixSrc &src = rec.fitq_experts[e];
		uint8_t *dst = plane_scratch[0].data() +
		               static_cast<size_t>(e) * meta.planes[0].expert_stride;
		if (!rec.mixed_experts) {
			std::memcpy(dst, src.w_data, src.w_nbytes);
		} else {
			FitqExpertMeta em{};
			em.flags = fitq_pack_flags(src.kind, src.code, src.rot_in_log2,
			                           src.rot_out_log2, src.rot_in_log2 > 0u,
			                           src.rot_out_log2 > 0u, false);
			em.unit_f32_bits = src.unit_f32_bits;
			em.payload_bytes = static_cast<uint32_t>(src.w_nbytes);
			em.w_words = src.words_param;
			std::memcpy(dst, &em, sizeof(em));
			std::memcpy(dst + sizeof(em), src.w_data, src.w_nbytes);
		}
	}
	out.planes[0].data = plane_scratch[0].data();

	/* Plane 1: s_row */
	plane_scratch[1].resize(meta.planes[1].nbytes);
	for (uint32_t e = 0u; e < E; e++) {
		const FitqMatrixSrc &src = rec.fitq_experts[e];
		std::memcpy(plane_scratch[1].data() +
		                    static_cast<size_t>(e) * meta.planes[1].expert_stride,
		            src.s_row_data, src.s_row_nbytes);
	}
	out.planes[1].data = plane_scratch[1].data();

	/* Optional sign_in */
	const uint32_t si_idx = fitq_sign_in_plane(meta.format_flags);
	if (si_idx < kMaxWeightPlanes) {
		if (rec.shared_sign_in) {
			out.planes[si_idx].data = rec.fitq_experts[0].sign_in_data;
		} else {
			plane_scratch[si_idx].assign(meta.planes[si_idx].nbytes, 0u);
			for (uint32_t e = 0u; e < E; e++) {
				const FitqMatrixSrc &src = rec.fitq_experts[e];
				if (src.sign_in_data && src.sign_in_nbytes > 0u) {
					std::memcpy(
						plane_scratch[si_idx].data() +
							static_cast<size_t>(e) *
								meta.planes[si_idx].expert_stride,
						src.sign_in_data, src.sign_in_nbytes);
				}
			}
			out.planes[si_idx].data = plane_scratch[si_idx].data();
		}
	}

	/* Optional out_signs */
	const uint32_t so_idx = fitq_out_signs_plane(meta.format_flags);
	if (so_idx < kMaxWeightPlanes) {
		plane_scratch[so_idx].assign(meta.planes[so_idx].nbytes, 0u);
		for (uint32_t e = 0u; e < E; e++) {
			const FitqMatrixSrc &src = rec.fitq_experts[e];
			if (src.out_signs_data && src.out_signs_nbytes > 0u) {
				std::memcpy(plane_scratch[so_idx].data() +
				                    static_cast<size_t>(e) *
				                            meta.planes[so_idx].expert_stride,
				            src.out_signs_data, src.out_signs_nbytes);
			}
		}
		out.planes[so_idx].data = plane_scratch[so_idx].data();
	}

	out.materialized = true;
	return 0;
}

int FitqStore::materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
                                  const uint8_t **out_ptr, size_t *out_nbytes,
                                  std::string *err) const
{
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	if (!payload_verified_) {
		set_err(err,
		        "FitqStore opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	/* ADR 0002 Invariant 3: fail fast BEFORE reserving scratch on multi-plane FITQ tensors */
	if (tv.format == WeightFormat::Fitq) {
		set_err(err,
		        "FITQ tensor '" + tv.name + "' is multi-plane; use materialize_bundle()");
		return -ENOTSUP;
	}
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		if (tv.data && tv.nbytes > 0u) {
			*out_ptr = tv.data;
			*out_nbytes = tv.nbytes;
			return 0;
		}
		set_err(err, "unknown tensor in FitqStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::FitqDense ||
	    rec.transform == TransformKind::FitqExperts) {
		set_err(err,
		        "FITQ tensor '" + tv.name + "' is multi-plane; use materialize_bundle()");
		return -ENOTSUP;
	}
	return materialize_exact_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int FitqStore::materialize_bundle(const TensorView &tv,
                                  std::vector<std::vector<uint8_t>> &plane_scratch,
                                  WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	if (!payload_verified_) {
		set_err(err,
		        "FitqStore opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end())
		return ModelStore::materialize_bundle(tv, plane_scratch, out, err);

	const TensorRecipe &rec = recipes_[it->second];
	if (!tensor_view_shape_matches(tv, rec.view)) {
		set_err(err, "pre-sliced view shape mismatch in FitqStore: " + tv.name);
		return -EINVAL;
	}
	if (rec.transform == TransformKind::FitqDense) {
		/* Zero-copy mmap view */
		out = rec.view.bundle;
		return 0;
	}
	if (rec.transform == TransformKind::FitqExperts)
		return materialize_fitq_experts(rec, plane_scratch, out, err);

	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int FitqStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                        std::vector<std::vector<uint8_t>> &plane_scratch,
                                        WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	if (!payload_verified_) {
		set_err(err,
		        "FitqStore opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end())
		return ModelStore::materialize_expert_slice(tv, expert_id, plane_scratch, out, err);

	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform != TransformKind::FitqExperts)
		return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out,
		                                            err);

	const WeightBundle &meta = rec.view.bundle;
	if (expert_id >= rec.fitq_experts.size() || meta.n_planes < 2u ||
	    meta.n_planes > kMaxWeightPlanes) {
		set_err(err, "invalid FITQ expert_id or bundle for '" + tv.name + "'");
		return -EINVAL;
	}

	const FitqMatrixSrc &src = rec.fitq_experts[expert_id];
	out = meta;
	auto ensure_scratch = [&]() {
		if (plane_scratch.size() < meta.n_planes)
			plane_scratch.resize(meta.n_planes);
	};

	/* Plane 0: weights */
	const size_t stride0 = meta.planes[0].expert_stride;
	if (!rec.mixed_experts) {
		if (src.w_nbytes > stride0) {
			set_err(err, "FITQ expert weight exceeds stride for '" + tv.name + "'");
			return -EINVAL;
		}
		if (src.w_nbytes == stride0) {
			out.planes[0].data = src.w_data;
			out.planes[0].nbytes = stride0;
		} else {
			ensure_scratch();
			plane_scratch[0].assign(stride0, 0u);
			if (src.w_data && src.w_nbytes > 0u)
				std::memcpy(plane_scratch[0].data(), src.w_data, src.w_nbytes);
			out.planes[0].data = plane_scratch[0].data();
			out.planes[0].nbytes = stride0;
		}
	} else {
		if (sizeof(FitqExpertMeta) > stride0 ||
		    src.w_nbytes > stride0 - sizeof(FitqExpertMeta)) {
			set_err(err,
			        "FITQ mixed expert weight exceeds stride for '" + tv.name + "'");
			return -EINVAL;
		}
		ensure_scratch();
		plane_scratch[0].assign(stride0, 0u);
		FitqExpertMeta em{};
		em.flags = fitq_pack_flags(src.kind, src.code, src.rot_in_log2, src.rot_out_log2,
		                           src.rot_in_log2 > 0u, src.rot_out_log2 > 0u, false);
		em.unit_f32_bits = src.unit_f32_bits;
		em.payload_bytes = static_cast<uint32_t>(src.w_nbytes);
		em.w_words = src.words_param;
		std::memcpy(plane_scratch[0].data(), &em, sizeof(em));
		if (src.w_data && src.w_nbytes > 0u)
			std::memcpy(plane_scratch[0].data() + sizeof(em), src.w_data, src.w_nbytes);
		out.planes[0].data = plane_scratch[0].data();
		out.planes[0].nbytes = stride0;
	}

	/* Plane 1: s_row */
	const size_t stride1 = meta.planes[1].expert_stride;
	if (src.s_row_nbytes > stride1) {
		set_err(err, "FITQ expert s_row exceeds stride for '" + tv.name + "'");
		return -EINVAL;
	}
	if (src.s_row_nbytes == stride1) {
		out.planes[1].data = src.s_row_data;
		out.planes[1].nbytes = stride1;
	} else {
		ensure_scratch();
		plane_scratch[1].assign(stride1, 0u);
		if (src.s_row_data && src.s_row_nbytes > 0u)
			std::memcpy(plane_scratch[1].data(), src.s_row_data, src.s_row_nbytes);
		out.planes[1].data = plane_scratch[1].data();
		out.planes[1].nbytes = stride1;
	}

	/* Optional sign_in */
	const uint32_t si_idx = fitq_sign_in_plane(meta.format_flags);
	if (si_idx < kMaxWeightPlanes) {
		if (rec.shared_sign_in) {
			out.planes[si_idx].data = rec.fitq_experts[0].sign_in_data;
		} else {
			const size_t stride_si = meta.planes[si_idx].expert_stride;
			if (src.sign_in_nbytes > stride_si) {
				set_err(err,
				        "FITQ expert sign_in exceeds stride for '" + tv.name + "'");
				return -EINVAL;
			}
			if (src.sign_in_data && src.sign_in_nbytes == stride_si) {
				out.planes[si_idx].data = src.sign_in_data;
				out.planes[si_idx].nbytes = stride_si;
			} else {
				ensure_scratch();
				plane_scratch[si_idx].assign(stride_si, 0u);
				if (src.sign_in_data && src.sign_in_nbytes > 0u)
					std::memcpy(plane_scratch[si_idx].data(), src.sign_in_data,
					            src.sign_in_nbytes);
				out.planes[si_idx].data = plane_scratch[si_idx].data();
				out.planes[si_idx].nbytes = stride_si;
			}
		}
	}

	/* Optional out_signs */
	const uint32_t so_idx = fitq_out_signs_plane(meta.format_flags);
	if (so_idx < kMaxWeightPlanes) {
		const size_t stride_so = meta.planes[so_idx].expert_stride;
		if (src.out_signs_nbytes > stride_so) {
			set_err(err, "FITQ expert out_signs exceeds stride for '" + tv.name + "'");
			return -EINVAL;
		}
		if (src.out_signs_data && src.out_signs_nbytes == stride_so) {
			out.planes[so_idx].data = src.out_signs_data;
			out.planes[so_idx].nbytes = stride_so;
		} else {
			ensure_scratch();
			plane_scratch[so_idx].assign(stride_so, 0u);
			if (src.out_signs_data && src.out_signs_nbytes > 0u)
				std::memcpy(plane_scratch[so_idx].data(), src.out_signs_data,
				            src.out_signs_nbytes);
			out.planes[so_idx].data = plane_scratch[so_idx].data();
			out.planes[so_idx].nbytes = stride_so;
		}
	}

	out.materialized = true;
	return 0;
}

void FitqStore::for_each_fingerprint_source(
	const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const
{
	if (!payload_verified_)
		return;
	auto emit = [&](const std::string &name, const uint8_t *data, size_t nbytes) {
		if (data && nbytes > 0u)
			fn(name, data, nbytes);
	};
	/* Verified 64-byte header SHA-256 commits to header-only metadata (unit, code, exact dtype, rotations). */
	emit("__fitq_header_signature", header_sig_data_, header_sig_nbytes_);
	auto emit_matrix = [&](const std::string &name, const FitqMatrixSrc &src) {
		emit(name + ".w", src.w_data, src.w_nbytes);
		emit(name + ".s_row", src.s_row_data, src.s_row_nbytes);
		emit(name + ".sign_in", src.sign_in_data, src.sign_in_nbytes);
		emit(name + ".out_signs", src.out_signs_data, src.out_signs_nbytes);
	};
	for (const TensorRecipe &rec : recipes_) {
		switch (rec.transform) {
		case TransformKind::FitqDense:
			emit_matrix(rec.view.name, rec.fitq_dense);
			break;
		case TransformKind::FitqExperts:
			for (size_t e = 0u; e < rec.fitq_experts.size(); e++)
				emit_matrix(rec.view.name + ".e" + std::to_string(e),
				            rec.fitq_experts[e]);
			break;
		case TransformKind::Direct:
		case TransformKind::NormAddOneF32:
		case TransformKind::NegExpF32:
		case TransformKind::CastF32:
			emit(rec.view.name, rec.exact_src.data, rec.exact_src.nbytes);
			break;
		}
	}
}

} /* namespace cinder */
