/*
 * Cinder: engine/quant_isq.cpp
 *
 * Load-time in-situ quantization (ISQ) row quantizers, multi-threaded streaming
 * IsqModelStore decorator, and zero-GPU auto-fit scheme resolver.
 */

#include "quant_isq.h"
#include "ggml_dequant.h"
#include "model_fit.h"
#include "quant_encode.h"
#include "quant_format.h"
#include "quant_fp4.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

namespace cinder
{
namespace
{

constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
constexpr uint32_t kMlxIsqGroupSize = 64u;
constexpr uint64_t kMinElemsForMt = 262144ull; /* 256K elements */

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

std::string to_lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

bool is_unquantized_float_type(GgmlType t)
{
	return t == GgmlType::F32 || t == GgmlType::F16 || t == GgmlType::BF16;
}

void decode_unquantized_row_f32(const uint8_t *row_ptr, GgmlType src_type, uint32_t K, float *dst)
{
	const PlaneDtype dt =
		(src_type == GgmlType::F32)
			? PlaneDtype::F32
			: ((src_type == GgmlType::F16) ? PlaneDtype::F16 : PlaneDtype::BF16);
	quant_decode_float_row(row_ptr, dt, K, dst);
}

/*
 * Non-owning ModelStore adapter used by resolve_auto_isq_scheme() to compute exact
 * post-ISQ footprints without taking ownership of `raw_store` or reading weights.
 */
class IsqMetadataAdapter final : public ModelStore
{
public:
	IsqMetadataAdapter(const ModelStore &raw, const IsqOptions &opts) : raw_(raw), opts_(opts)
	{
		raw_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
			TensorView out_tv;
			bool q = false;
			if (isq_transform_tensor_view(name, tv, opts_, out_tv, q) == 0) {
				index_[name] = views_.size();
				views_.push_back(std::move(out_tv));
				if (q)
					quantized_count_++;
			} else {
				index_[name] = views_.size();
				views_.push_back(tv);
			}
		});
	}

	size_t quantized_count() const
	{
		return quantized_count_;
	}

	bool is_open() const override
	{
		return raw_.is_open();
	}
	size_t file_size() const override
	{
		return raw_.file_size();
	}
	size_t shard_count() const override
	{
		return raw_.shard_count();
	}

	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = index_.find(name);
		if (it != index_.end())
			return &views_[it->second];
		const TensorView *aliased = raw_.find_tensor(name);
		if (!aliased)
			return nullptr;
		auto it2 = index_.find(aliased->name);
		return it2 != index_.end() ? &views_[it2->second] : aliased;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		if (!fn)
			return;
		for (const TensorView &tv : views_)
			fn(tv.name, tv);
	}
	int parse_model_config(ModelConfig &out, std::string *err) const override
	{
		return raw_.parse_model_config(out, err);
	}
	bool has_vision_weights() const override
	{
		return raw_.has_vision_weights();
	}
	int parse_vision_config(VisionConfig &out, std::string *err) const override
	{
		return raw_.parse_vision_config(out, err);
	}
	int load_tokenizer(Tokenizer &tok, std::string *err) const override
	{
		return raw_.load_tokenizer(tok, err);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &, const uint8_t **,
	                       size_t *, std::string *err) const override
	{
		set_err(err, "IsqMetadataAdapter refuses weight materialization: " + tv.name);
		return -EPERM;
	}
	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &,
	                       std::string *err) const override
	{
		plane_scratch.clear();
		set_err(err, "IsqMetadataAdapter refuses weight materialization: " + tv.name);
		return -EPERM;
	}

private:
	const ModelStore &raw_;
	IsqOptions opts_;
	std::vector<TensorView> views_;
	std::unordered_map<std::string, size_t> index_;
	size_t quantized_count_ = 0u;
};

} /* namespace */

bool parse_isq_option(std::string_view s, IsqOptions &out)
{
	const std::string lc = to_lower_ascii(s);
	out.is_auto = false;
	out.scheme = IsqScheme::None;

	if (lc == "none" || lc == "off" || lc == "native") {
		out.scheme = IsqScheme::None;
		return true;
	}
	if (lc == "auto") {
		out.is_auto = true;
		out.scheme = IsqScheme::None;
		return true;
	}
	if (lc == "q8_0" || lc == "q8") {
		out.scheme = IsqScheme::Q8_0;
		return true;
	}
	if (lc == "fp8" || lc == "f8_e4m3") {
		out.scheme = IsqScheme::Fp8;
		return true;
	}
	if (lc == "q4_0") {
		out.scheme = IsqScheme::Q4_0;
		return true;
	}
	if (lc == "mlx8" || lc == "mlx_8bit" || lc == "mlx-8bit") {
		out.scheme = IsqScheme::Mlx8;
		return true;
	}
	if (lc == "mlx4" || lc == "mlx_4bit" || lc == "mlx-4bit") {
		out.scheme = IsqScheme::Mlx4;
		return true;
	}
	if (lc == "mxfp4") {
		out.scheme = IsqScheme::Mxfp4;
		return true;
	}
	return false;
}

const char *isq_scheme_name(IsqScheme scheme)
{
	switch (scheme) {
	case IsqScheme::None:
		return "none";
	case IsqScheme::Q8_0:
		return "q8_0";
	case IsqScheme::Fp8:
		return "fp8";
	case IsqScheme::Q4_0:
		return "q4_0";
	case IsqScheme::Mlx8:
		return "mlx8";
	case IsqScheme::Mlx4:
		return "mlx4";
	case IsqScheme::Mxfp4:
		return "mxfp4";
	}
	return "none";
}

std::string isq_options_label(const IsqOptions &opts)
{
	if (opts.is_auto)
		return "auto";
	return isq_scheme_name(opts.scheme);
}

uint32_t isq_scheme_block_size(IsqScheme scheme)
{
	switch (scheme) {
	case IsqScheme::None:
		return 1u;
	case IsqScheme::Q8_0:
		return 32u;
	case IsqScheme::Fp8:
		return 1u;
	case IsqScheme::Q4_0:
		return 32u;
	case IsqScheme::Mlx8:
		return kMlxIsqGroupSize;
	case IsqScheme::Mlx4:
		return kMlxIsqGroupSize;
	case IsqScheme::Mxfp4:
		return kFp4Mxfp4GroupSize;
	}
	return 1u;
}

bool isq_tensor_eligible(const std::string &canon_name, const TensorView &tv,
                         const IsqOptions &opts)
{
	if (opts.scheme == IsqScheme::None)
		return false;
	if (tv.format != WeightFormat::GgmlBlock || !is_unquantized_float_type(tv.type))
		return false;
	/* Exclude companion-scaled multi-plane GgmlBlock float tensors (e.g. kGgmlFlagHasGlobalScale). */
	if (tv.bundle.n_planes > 1u || tv.bundle.format_flags != 0u)
		return false;
	if (tv.ndims != 2u && tv.ndims != 3u)
		return false;

	const uint64_t K = tv.dims[0];
	const uint64_t R = tv.dims[1];
	const uint64_t E = (tv.ndims == 3u) ? tv.dims[2] : 1u;
	if (K == 0u || R == 0u || E == 0u || K > kU32Max || R > kU32Max || E > kU32Max)
		return false;

	const uint32_t bs = isq_scheme_block_size(opts.scheme);
	if (bs == 0u || (K % bs) != 0u)
		return false;

	if (canon_name == "token_embd.weight") {
		/* Fp8 has no GPU embed_lookup_fp8 kernel; keep embeddings unquantized for Fp8. */
		return opts.quantize_embed && opts.scheme != IsqScheme::Fp8 && tv.ndims == 2u;
	}
	if (canon_name == "output.weight")
		return opts.quantize_output && tv.ndims == 2u;

	return is_quantizable_canonical_projection(canon_name);
}

int isq_transform_tensor_view(const std::string &canon_name, const TensorView &src,
                              const IsqOptions &opts, TensorView &out, bool &out_quantized)
{
	out = src;
	out_quantized = false;
	if (!isq_tensor_eligible(canon_name, src, opts))
		return 0;

	const uint64_t K = src.dims[0];
	const uint64_t R = src.dims[1];
	const bool is_3d = (src.ndims == 3u);
	const uint64_t E = is_3d ? src.dims[2] : 1u;

	TensorView dst{};
	dst.name = src.name;
	dst.ndims = src.ndims;
	dst.dims[0] = K;
	dst.dims[1] = R;
	dst.dims[2] = is_3d ? E : 1u;
	dst.dims[3] = 1u;
	dst.data = nullptr;

	switch (opts.scheme) {
	case IsqScheme::Q8_0:
	case IsqScheme::Q4_0: {
		const GgmlType gt =
			(opts.scheme == IsqScheme::Q8_0) ? GgmlType::Q8_0 : GgmlType::Q4_0;
		const size_t rb = ggml_row_nbytes(gt, K);
		uint64_t exp_b = 0u, tot_b = 0u;
		if (rb == 0u || rb > kU32Max || !checked_mul_u64(R, rb, exp_b) ||
		    !checked_mul_u64(E, exp_b, tot_b) ||
		    tot_b > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		dst.format = WeightFormat::GgmlBlock;
		dst.type = gt;
		dst.nbytes = static_cast<size_t>(tot_b);

		WeightBundle &wb = dst.bundle;
		wb.format = WeightFormat::GgmlBlock;
		wb.ggml_type = gt;
		wb.n_planes = 1u;
		wb.bits = (gt == GgmlType::Q8_0) ? 8u : 4u;
		wb.group_size = 32u;
		wb.materialized = false;
		wb.planes[0] = WeightPlane{
			nullptr,
			static_cast<size_t>(tot_b),
			static_cast<uint32_t>(rb),
			exp_b,
			PlaneDtype::RawBlock,
			PlaneLayout::RowMajor,
			1u,
			1u,
			0u,
		};
		break;
	}

	case IsqScheme::Fp8: {
		uint64_t w_exp = 0u, w_tot = 0u, s_exp = 0u, s_tot = 0u;
		if (!checked_mul_u64(R, K, w_exp) || !checked_mul_u64(E, w_exp, w_tot) ||
		    !checked_mul_u64(R, 4u, s_exp) || !checked_mul_u64(E, s_exp, s_tot) ||
		    w_tot > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    s_tot > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		dst.format = WeightFormat::Fp8Block2D;
		dst.type = GgmlType::Unknown;
		dst.nbytes = static_cast<size_t>(w_tot);

		WeightBundle &wb = dst.bundle;
		wb.format = WeightFormat::Fp8Block2D;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.bits = 8u;
		wb.group_size = 0u;
		wb.materialized = false;
		wb.planes[0] = WeightPlane{
			nullptr,
			static_cast<size_t>(w_tot),
			static_cast<uint32_t>(K),
			w_exp,
			PlaneDtype::F8E4M3,
			PlaneLayout::RowMajor,
			1u,
			1u,
			0u,
		};
		wb.planes[1] = WeightPlane{
			nullptr,
			static_cast<size_t>(s_tot),
			4u,
			s_exp,
			PlaneDtype::F32,
			PlaneLayout::OutputVec,
			1u,
			1u,
			0u,
		};
		break;
	}

	case IsqScheme::Mlx8:
	case IsqScheme::Mlx4: {
		const uint32_t bits = (opts.scheme == IsqScheme::Mlx8) ? 8u : 4u;
		const uint32_t gs = kMlxIsqGroupSize;
		const uint64_t w_rb =
			(K * bits) / 8u;             /* K % 64 == 0 -> exact multiple of 4 bytes */
		const uint64_t s_rb = (K / gs) * 2u; /* F16 scales/biases */
		uint64_t w_exp = 0u, w_tot = 0u, s_exp = 0u, s_tot = 0u;
		if (w_rb == 0u || s_rb == 0u || w_rb > kU32Max || s_rb > kU32Max ||
		    !checked_mul_u64(R, w_rb, w_exp) || !checked_mul_u64(E, w_exp, w_tot) ||
		    !checked_mul_u64(R, s_rb, s_exp) || !checked_mul_u64(E, s_exp, s_tot) ||
		    w_tot > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    s_tot > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		dst.format = WeightFormat::MlxAffine;
		dst.type = GgmlType::Unknown;
		dst.nbytes = static_cast<size_t>(w_tot);

		WeightBundle &wb = dst.bundle;
		wb.format = WeightFormat::MlxAffine;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 3u;
		wb.bits = bits;
		wb.group_size = gs;
		wb.materialized = false;
		wb.planes[0] = WeightPlane{
			nullptr,
			static_cast<size_t>(w_tot),
			static_cast<uint32_t>(w_rb),
			w_exp,
			PlaneDtype::U32,
			PlaneLayout::RowMajor,
			1u,
			1u,
			0u,
		};
		wb.planes[1] = WeightPlane{
			nullptr,
			static_cast<size_t>(s_tot),
			static_cast<uint32_t>(s_rb),
			s_exp,
			PlaneDtype::F16,
			PlaneLayout::RowMajor,
			1u,
			1u,
			0u,
		};
		wb.planes[2] = WeightPlane{
			nullptr,
			static_cast<size_t>(s_tot),
			static_cast<uint32_t>(s_rb),
			s_exp,
			PlaneDtype::F16,
			PlaneLayout::RowMajor,
			1u,
			1u,
			0u,
		};
		break;
	}

	case IsqScheme::Mxfp4: {
		const uint32_t gs = kFp4Mxfp4GroupSize;
		const uint64_t w_rb = K / 2u;
		const uint64_t s_rb = K / gs;
		uint64_t w_exp = 0u, w_tot = 0u, s_exp = 0u, s_tot = 0u;
		if (w_rb == 0u || s_rb == 0u || w_rb > kU32Max || s_rb > kU32Max ||
		    !checked_mul_u64(R, w_rb, w_exp) || !checked_mul_u64(E, w_exp, w_tot) ||
		    !checked_mul_u64(R, s_rb, s_exp) || !checked_mul_u64(E, s_exp, s_tot) ||
		    w_tot > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    s_tot > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		dst.format = WeightFormat::Fp4;
		dst.type = GgmlType::Unknown;
		dst.nbytes = static_cast<size_t>(w_tot);

		WeightBundle &wb = dst.bundle;
		wb.format = WeightFormat::Fp4;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.bits = 4u;
		wb.group_size = gs;
		wb.format_flags = kFp4FlagMxfp4;
		wb.materialized = false;
		wb.planes[0] = WeightPlane{
			nullptr,
			static_cast<size_t>(w_tot),
			static_cast<uint32_t>(w_rb),
			w_exp,
			PlaneDtype::U8,
			PlaneLayout::RowMajor,
			1u,
			1u,
			0u,
		};
		wb.planes[1] = WeightPlane{
			nullptr,
			static_cast<size_t>(s_tot),
			static_cast<uint32_t>(s_rb),
			s_exp,
			PlaneDtype::U8,
			PlaneLayout::Tiled2D,
			1u,
			static_cast<uint16_t>(gs),
			0u,
		};
		break;
	}

	case IsqScheme::None:
		return 0;
	}

	out = std::move(dst);
	out_quantized = true;
	return 0;
}

void isq_quantize_row_q8_0(const float *src, uint32_t K, uint8_t *dst_blk)
{
	(void)quant_encode_row_ggml(GgmlType::Q8_0, src, K, dst_blk);
}

void isq_quantize_row_q4_0(const float *src, uint32_t K, uint8_t *dst_blk)
{
	(void)quant_encode_row_ggml(GgmlType::Q4_0, src, K, dst_blk);
}

void isq_quantize_row_fp8(const float *src, uint32_t K, uint8_t *dst_fp8, float *dst_scale)
{
	quant_encode_row_fp8(src, K, dst_fp8, dst_scale);
}

void isq_quantize_row_mlx8(const float *src, uint32_t K, uint8_t *dst_words,
                           uint8_t *dst_scales_f16, uint8_t *dst_biases_f16)
{
	quant_encode_row_mlx_affine(src, K, 8u, kMlxIsqGroupSize, dst_words, dst_scales_f16,
	                            dst_biases_f16);
}

void isq_quantize_row_mlx4(const float *src, uint32_t K, uint8_t *dst_words,
                           uint8_t *dst_scales_f16, uint8_t *dst_biases_f16)
{
	quant_encode_row_mlx_affine(src, K, 4u, kMlxIsqGroupSize, dst_words, dst_scales_f16,
	                            dst_biases_f16);
}

void isq_quantize_row_mxfp4(const float *src, uint32_t K, uint8_t *dst_nibbles, uint8_t *dst_e8m0)
{
	quant_encode_row_mxfp4_packed(src, K, dst_nibbles, dst_e8m0);
}

IsqModelStore::IsqModelStore(std::unique_ptr<ModelStore> inner, const IsqOptions &opts)
    : inner_(std::move(inner)), opts_(opts)
{
	opts_.is_auto = false; /* IsqModelStore always executes a concrete IsqScheme */
	fp_tag_[0] = static_cast<uint8_t>(opts_.scheme);
	fp_tag_[1] = static_cast<uint8_t>(opts_.quantize_embed ? 1u : 0u);
	fp_tag_[2] = static_cast<uint8_t>(opts_.quantize_output ? 1u : 0u);
	fp_tag_[3] = 1u; /* ISQ format version */
	if (!inner_)
		return;
	inner_->for_each_tensor([&](const std::string &name, const TensorView &tv) {
		Entry e;
		e.src_view = tv;
		if (isq_transform_tensor_view(name, tv, opts_, e.view, e.quantized) != 0) {
			e.view = tv;
			e.quantized = false;
		}
		if (e.quantized) {
			quantized_count_++;
			orig_weight_bytes_ += tv.total_nbytes();
			quant_weight_bytes_ += e.view.total_nbytes();
		}
		index_[name] = entries_.size();
		entries_.push_back(std::move(e));
	});
}

const TensorView *IsqModelStore::find_tensor(const std::string &name) const
{
	auto it = index_.find(name);
	if (it != index_.end())
		return &entries_[it->second].view;
	if (!inner_)
		return nullptr;
	const TensorView *aliased = inner_->find_tensor(name);
	if (!aliased)
		return nullptr;
	auto it2 = index_.find(aliased->name);
	return it2 != index_.end() ? &entries_[it2->second].view : aliased;
}

void IsqModelStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const Entry &e : entries_)
		fn(e.view.name, e.view);
}

void IsqModelStore::for_each_fingerprint_source(
	const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const
{
	if (!inner_ || !fn)
		return;
	bool saw_inner = false;
	inner_->for_each_fingerprint_source(
		[&](const std::string &name, const uint8_t *data, size_t nbytes) {
			if (nbytes > 0u)
				saw_inner = true;
			fn(name, data, nbytes);
		});
	if (saw_inner && quantized_count_ > 0u && opts_.scheme != IsqScheme::None) {
		/* Domain-separate ISQ runs in .cpx prefix-cache namespaces using member-backed
		 * pointer-stable storage; stay silent when wrapping a Metadata-mode store. */
		fn("__cinder_isq__", fp_tag_, sizeof(fp_tag_));
	}
}

int IsqModelStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!inner_) {
		set_err(err, "IsqModelStore has no inner store");
		return -EINVAL;
	}
	return inner_->parse_model_config(out, err);
}

int IsqModelStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!inner_) {
		set_err(err, "IsqModelStore has no inner store");
		return -EINVAL;
	}
	return inner_->parse_vision_config(out, err);
}

int IsqModelStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	if (!inner_) {
		set_err(err, "IsqModelStore has no inner store");
		return -EINVAL;
	}
	return inner_->load_tokenizer(tok, err);
}

int IsqModelStore::quantize_entry(const Entry &e, std::vector<std::vector<uint8_t>> &plane_scratch,
                                  WeightBundle &out, std::string *err, uint32_t single_expert) const
{
	plane_scratch.clear();
	const bool is_single = (single_expert != UINT32_MAX);
	const uint32_t K = static_cast<uint32_t>(e.view.dims[0]);
	const uint64_t R = e.view.dims[1];
	const uint64_t full_E = (e.view.ndims == 3u) ? e.view.dims[2] : 1u;
	if (is_single && (e.view.ndims < 3u || single_expert >= full_E)) {
		set_err(err, "ISQ single_expert out of range on: " + e.view.name);
		return -EINVAL;
	}

	std::vector<uint8_t> src_scratch;
	std::vector<std::vector<uint8_t>> src_psc;
	const uint8_t *src_ptr = nullptr;
	size_t src_nbytes = 0u;
	int rc = 0;
	if (is_single) {
		WeightBundle src_wb{};
		rc = inner_->materialize_expert_slice(e.src_view, single_expert, src_psc, src_wb,
		                                      err);
		if (rc == 0 && (src_wb.n_planes == 0u || !src_wb.planes[0].data))
			rc = -EINVAL;
		if (rc == 0) {
			src_ptr = src_wb.planes[0].data;
			src_nbytes = src_wb.planes[0].nbytes;
		}
	} else {
		rc = inner_->materialize_tensor(e.src_view, src_scratch, &src_ptr, &src_nbytes,
		                                err);
	}
	if (rc != 0)
		return rc;
	if (!src_ptr && src_nbytes > 0u) {
		set_err(err,
		        "inner store returned null data for ISQ source tensor: " + e.view.name);
		return -EINVAL;
	}

	const uint64_t E = is_single ? 1u : full_E;
	uint64_t total_rows = 0u;
	if (!checked_mul_u64(E, R, total_rows) || total_rows == 0u) {
		set_err(err, "ISQ row count overflow on: " + e.view.name);
		return -EINVAL;
	}
	const GgmlType src_type = e.src_view.type;
	const size_t src_row_b = ggml_row_nbytes(src_type, K);
	uint64_t src_needed = 0u;
	if (src_row_b == 0u || !checked_mul_u64(total_rows, src_row_b, src_needed) ||
	    src_needed > static_cast<uint64_t>(src_nbytes)) {
		set_err(err, "ISQ source tensor byte size mismatch on: " + e.view.name);
		return -EINVAL;
	}

	const WeightBundle &tpl = e.view.bundle;
	if (tpl.n_planes == 0u || tpl.n_planes > kMaxWeightPlanes)
		return -EINVAL;

	plane_scratch.resize(tpl.n_planes);
	for (uint32_t p = 0u; p < tpl.n_planes; p++) {
		size_t pbytes = tpl.planes[p].nbytes;
		if (is_single) {
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, slice_b = 0u;
			if (weight_plane_expert_slice_span(tpl.planes[p], R, 0u, 1u, exp_stride,
			                                   byte_off, slice_b) != 0 ||
			    slice_b == 0u)
				return -EINVAL;
			pbytes = slice_b;
		}
		plane_scratch[p].resize(pbytes);
	}

	auto quantize_row_range = [&](uint64_t r_beg, uint64_t r_end) {
		std::vector<float> f32_row(K);
		for (uint64_t r = r_beg; r < r_end; r++) {
			const uint8_t *sp = src_ptr + static_cast<size_t>(r * src_row_b);
			const float *fp = nullptr;
			if (src_type == GgmlType::F32) {
				std::memcpy(f32_row.data(), sp,
				            static_cast<size_t>(K) * sizeof(float));
				fp = f32_row.data();
			} else {
				decode_unquantized_row_f32(sp, src_type, K, f32_row.data());
				fp = f32_row.data();
			}

			switch (opts_.scheme) {
			case IsqScheme::Q8_0:
				isq_quantize_row_q8_0(
					fp, K,
					plane_scratch[0].data() +
						static_cast<size_t>(r * tpl.planes[0].row_bytes));
				break;
			case IsqScheme::Q4_0:
				isq_quantize_row_q4_0(
					fp, K,
					plane_scratch[0].data() +
						static_cast<size_t>(r * tpl.planes[0].row_bytes));
				break;
			case IsqScheme::Fp8: {
				float sc = 1.0f;
				isq_quantize_row_fp8(
					fp, K,
					plane_scratch[0].data() +
						static_cast<size_t>(r * tpl.planes[0].row_bytes),
					&sc);
				std::memcpy(plane_scratch[1].data() + static_cast<size_t>(r * 4u),
				            &sc, sizeof(sc));
				break;
			}
			case IsqScheme::Mlx8:
				isq_quantize_row_mlx8(
					fp, K,
					plane_scratch[0].data() +
						static_cast<size_t>(r * tpl.planes[0].row_bytes),
					plane_scratch[1].data() +
						static_cast<size_t>(r * tpl.planes[1].row_bytes),
					plane_scratch[2].data() +
						static_cast<size_t>(r * tpl.planes[2].row_bytes));
				break;
			case IsqScheme::Mlx4:
				isq_quantize_row_mlx4(
					fp, K,
					plane_scratch[0].data() +
						static_cast<size_t>(r * tpl.planes[0].row_bytes),
					plane_scratch[1].data() +
						static_cast<size_t>(r * tpl.planes[1].row_bytes),
					plane_scratch[2].data() +
						static_cast<size_t>(r * tpl.planes[2].row_bytes));
				break;
			case IsqScheme::Mxfp4:
				isq_quantize_row_mxfp4(
					fp, K,
					plane_scratch[0].data() +
						static_cast<size_t>(r * tpl.planes[0].row_bytes),
					plane_scratch[1].data() +
						static_cast<size_t>(r * tpl.planes[1].row_bytes));
				break;
			case IsqScheme::None:
				break;
			}
		}
	};

	uint64_t total_elems = 0u;
	const bool use_mt = checked_mul_u64(total_rows, K, total_elems) &&
	                    total_elems >= kMinElemsForMt && total_rows >= 8u;
	uint32_t n_threads = 1u;
	if (use_mt) {
		const unsigned hw = std::thread::hardware_concurrency();
		n_threads = std::min<uint32_t>(std::max<uint32_t>(hw, 1u), 8u);
		n_threads = static_cast<uint32_t>(std::min<uint64_t>(n_threads, total_rows / 4u));
	}

	if (n_threads <= 1u) {
		quantize_row_range(0u, total_rows);
	} else {
		std::vector<std::thread> workers;
		workers.reserve(n_threads - 1u);
		const uint64_t chunk = (total_rows + n_threads - 1u) / n_threads;
		for (uint32_t t = 1u; t < n_threads; t++) {
			const uint64_t r0 = std::min<uint64_t>(total_rows, t * chunk);
			const uint64_t r1 = std::min<uint64_t>(total_rows, (t + 1u) * chunk);
			workers.emplace_back([&, r0, r1]() { quantize_row_range(r0, r1); });
		}
		quantize_row_range(0u, std::min<uint64_t>(total_rows, chunk));
		for (std::thread &th : workers)
			th.join();
	}

	out = tpl;
	out.materialized = true;
	for (uint32_t p = 0u; p < tpl.n_planes; p++) {
		out.planes[p].data = plane_scratch[p].data();
		out.planes[p].nbytes = plane_scratch[p].size();
	}
	return 0;
}

int IsqModelStore::materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
                                      const uint8_t **out_ptr, size_t *out_nbytes,
                                      std::string *err) const
{
	/* Fail fast before touching/reserving scratch for multi-plane formats (ADR 0002 Invariant 3). */
	if (tv.bundle.n_planes > 1u || tv.format != WeightFormat::GgmlBlock) {
		set_err(err, "ISQ multi-plane tensor '" + tv.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	if (!inner_ || !out_ptr || !out_nbytes)
		return -EINVAL;

	auto it = index_.find(tv.name);
	if (it == index_.end()) {
		if (const TensorView *aliased = inner_->find_tensor(tv.name)) {
			auto it2 = index_.find(aliased->name);
			if (it2 == index_.end())
				return inner_->materialize_tensor(*aliased, scratch, out_ptr,
				                                  out_nbytes, err);
			it = it2;
		} else {
			set_err(err, "tensor not found in IsqModelStore: " + tv.name);
			return -ENOENT;
		}
	}
	const Entry &e = entries_[it->second];
	if (!e.quantized)
		return inner_->materialize_tensor(e.src_view, scratch, out_ptr, out_nbytes, err);
	if (e.view.bundle.n_planes > 1u || e.view.format != WeightFormat::GgmlBlock) {
		set_err(err, "ISQ multi-plane tensor '" + e.view.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}

	std::vector<std::vector<uint8_t>> psc;
	WeightBundle wb{};
	int rc = quantize_entry(e, psc, wb, err);
	if (rc != 0)
		return rc;
	if (psc.empty())
		return -EINVAL;
	scratch = std::move(psc[0]);
	*out_ptr = scratch.data();
	*out_nbytes = scratch.size();
	return 0;
}

int IsqModelStore::materialize_bundle(const TensorView &tv,
                                      std::vector<std::vector<uint8_t>> &plane_scratch,
                                      WeightBundle &out, std::string *err) const
{
	if (!inner_)
		return -EINVAL;
	auto it = index_.find(tv.name);
	if (it == index_.end()) {
		if (const TensorView *aliased = inner_->find_tensor(tv.name)) {
			auto it2 = index_.find(aliased->name);
			if (it2 == index_.end())
				return inner_->materialize_bundle(*aliased, plane_scratch, out,
				                                  err);
			it = it2;
		} else {
			set_err(err, "tensor not found in IsqModelStore: " + tv.name);
			return -ENOENT;
		}
	}
	const Entry &e = entries_[it->second];
	if (!e.quantized)
		return inner_->materialize_bundle(e.src_view, plane_scratch, out, err);
	return quantize_entry(e, plane_scratch, out, err);
}

int IsqModelStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                            std::vector<std::vector<uint8_t>> &plane_scratch,
                                            WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	if (!inner_)
		return -EINVAL;
	auto it = index_.find(tv.name);
	if (it == index_.end()) {
		if (const TensorView *aliased = inner_->find_tensor(tv.name)) {
			auto it2 = index_.find(aliased->name);
			if (it2 == index_.end()) {
				return inner_->materialize_expert_slice(*aliased, expert_id,
				                                        plane_scratch, out, err);
			}
			it = it2;
		} else {
			set_err(err, "tensor not found in IsqModelStore: " + tv.name);
			return -ENOENT;
		}
	}
	const Entry &e = entries_[it->second];
	if (!e.quantized) {
		return inner_->materialize_expert_slice(e.src_view, expert_id, plane_scratch, out,
		                                        err);
	}
	return quantize_entry(e, plane_scratch, out, err, expert_id);
}

std::unique_ptr<ModelStore> wrap_model_store_isq(std::unique_ptr<ModelStore> inner,
                                                 const IsqOptions &opts)
{
	if (!inner || opts.scheme == IsqScheme::None)
		return inner;
	return std::make_unique<IsqModelStore>(std::move(inner), opts);
}

namespace
{

void apply_auto_isq_extras(ModelFootprint &fp, uint64_t ext_vision,
                           const ModelFootprint *lora_delta)
{
	apply_mmproj_footprint(fp, ext_vision);
	if (!lora_delta)
		return;
	fp.total_weight_bytes += lora_delta->total_weight_bytes;
	fp.shared_trunk_bytes += lora_delta->shared_trunk_bytes;
	const size_t n_layers =
		std::min(fp.per_layer_bytes.size(), lora_delta->per_layer_bytes.size());
	for (size_t i = 0u; i < n_layers; ++i)
		fp.per_layer_bytes[i] += lora_delta->per_layer_bytes[i];
}

} /* namespace */

int resolve_auto_isq_scheme(const ModelStore &raw_store, const ModelConfig &cfg,
                            const HardwareProfile &hw, const FitRequest &base_req,
                            const IsqOptions &base_opts, IsqScheme &out_scheme, FitPlan *out_plan,
                            RecurrentStateFormat live_state_format, uint64_t extra_vision_bytes,
                            const AutoIsqExtraFootprint *extras, ModelFootprint *out_fp)
{
	out_scheme = IsqScheme::None;
	const uint64_t ext_vision = (extras && extras->external_mmproj_bytes > 0u)
	                                    ? extras->external_mmproj_bytes
	                                    : extra_vision_bytes;
	const ModelFootprint *lora_delta = extras ? extras->lora_delta : nullptr;
	const bool has_extras = (ext_vision > 0u) || (lora_delta != nullptr);
	const bool preserve_base_fp = (out_fp != nullptr) && has_extras;
	auto make_req = [&](const ModelFootprint &fp) -> FitRequest {
		return (extras && extras->build_request) ? extras->build_request(fp) : base_req;
	};
	auto eval_footprint = [&](ModelFootprint &base_fp) -> FitPlan {
		if (!has_extras)
			return plan_model_fit(base_fp, hw, make_req(base_fp));
		if (preserve_base_fp) {
			ModelFootprint test_fp = base_fp;
			apply_auto_isq_extras(test_fp, ext_vision, lora_delta);
			return plan_model_fit(test_fp, hw, make_req(test_fp));
		}
		apply_auto_isq_extras(base_fp, ext_vision, lora_delta);
		return plan_model_fit(base_fp, hw, make_req(base_fp));
	};

	/* Evaluate native precision first: if it already fits, zero quantization needed. */
	ModelFootprint fp_none;
	int rc = inspect_model_footprint_store(raw_store, cfg, base_req.kv_type_k,
	                                       base_req.kv_type_v, fp_none, live_state_format);
	if (rc != 0)
		return rc;
	FitPlan plan_none = eval_footprint(fp_none);
	if (plan_none.fits) {
		if (out_plan)
			*out_plan = std::move(plan_none);
		if (out_fp)
			*out_fp = std::move(fp_none);
		return 0;
	}

	/* Try descending-precision ladder: Q8_0 -> Mlx4 -> Q4_0. */
	static constexpr IsqScheme kLadder[] = {
		IsqScheme::Q8_0,
		IsqScheme::Mlx4,
		IsqScheme::Q4_0,
	};
	FitPlan last_plan = std::move(plan_none);
	IsqScheme last_scheme = IsqScheme::None;
	ModelFootprint last_fp;
	bool any_eligible = false;

	for (IsqScheme cand : kLadder) {
		IsqOptions cand_opts = base_opts;
		cand_opts.is_auto = false;
		cand_opts.scheme = cand;

		IsqMetadataAdapter adapter(raw_store, cand_opts);
		if (adapter.quantized_count() == 0u)
			continue;
		any_eligible = true;

		ModelFootprint fp;
		rc = inspect_model_footprint_store(adapter, cfg, base_req.kv_type_k,
		                                   base_req.kv_type_v, fp, live_state_format);
		if (rc != 0)
			return rc;
		FitPlan plan = eval_footprint(fp);
		last_scheme = cand;
		if (plan.fits) {
			out_scheme = cand;
			if (out_plan)
				*out_plan = std::move(plan);
			if (out_fp)
				*out_fp = std::move(fp);
			return 0;
		}
		last_plan = std::move(plan);
		if (out_fp)
			last_fp = std::move(fp);
	}

	/* Nothing fit; return the lowest-footprint eligible scheme (or None if already quantized). */
	out_scheme = any_eligible ? last_scheme : IsqScheme::None;
	if (out_plan)
		*out_plan = std::move(last_plan);
	if (out_fp)
		*out_fp = any_eligible ? std::move(last_fp) : std::move(fp_none);
	return 0;
}

} /* namespace cinder */
