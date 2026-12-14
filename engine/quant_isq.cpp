/*
 * Cinder: engine/quant_isq.cpp
 *
 * Load-time in-situ quantization (ISQ) row quantizers, multi-threaded streaming
 * IsqModelStore decorator, and zero-GPU auto-fit scheme resolver.
 */

#include "quant_isq.h"
#include "ggml_dequant.h"
#include "model_fit.h"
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

bool starts_with(const std::string &s, const char *pre)
{
	const size_t plen = std::strlen(pre);
	return s.size() >= plen && s.compare(0u, plen, pre) == 0;
}

std::string to_lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

/* Explicit allowlist of quantizable canonical projection suffixes under blk.<L>. */
bool is_quantizable_blk_projection(const std::string &sub)
{
	static constexpr const char *kAllowed[] = {
		"attn_q.weight",         "attn_k.weight",
		"attn_v.weight",         "attn_qkv.weight",
		"attn_gate.weight",      "attn_output.weight",
		"attn_q_a.weight",       "attn_q_b.weight",
		"attn_kv_a_mqa.weight",  "attn_kv_b.weight",
		"attn_qkvz.weight",      "ssm_out.weight",
		"ssm_alpha.weight",      "ssm_beta.weight",
		"ssm_ba.weight",         "kda_f_a.weight",
		"kda_f_b.weight",        "kda_g_a.weight",
		"kda_g_b.weight",        "kda_b.weight",
		"ffn_gate.weight",       "ffn_up.weight",
		"ffn_down.weight",       "ffn_gate_up.weight",
		"ffn_gate_shexp.weight", "ffn_up_shexp.weight",
		"ffn_down_shexp.weight", "ffn_gate_up_shexp.weight",
		"ffn_gate_exps.weight",  "ffn_up_exps.weight",
		"ffn_down_exps.weight",  "ffn_gate_up_exps.weight",
		"nextn.eh_proj.weight",
	};
	for (const char *a : kAllowed) {
		if (sub == a)
			return true;
	}
	if (starts_with(sub, "nextn.")) {
		const std::string tail = sub.substr(6u);
		for (const char *a : kAllowed) {
			if (tail == a)
				return true;
		}
	}
	return false;
}

bool is_unquantized_float_type(GgmlType t)
{
	return t == GgmlType::F32 || t == GgmlType::F16 || t == GgmlType::BF16;
}

/* Convert one unquantized row of K elements (F32 / F16 / BF16) to FP32. */
void decode_unquantized_row_f32(const uint8_t *row_ptr, GgmlType src_type, uint32_t K, float *dst)
{
	if (src_type == GgmlType::F32) {
		std::memcpy(dst, row_ptr, static_cast<size_t>(K) * sizeof(float));
		return;
	}
	if (src_type == GgmlType::F16) {
		for (uint32_t k = 0u; k < K; k++)
			dst[k] = f16_to_f32(read_u16_le(row_ptr + static_cast<size_t>(k) * 2u));
		return;
	}
	/* BF16 */
	for (uint32_t k = 0u; k < K; k++)
		dst[k] = bf16_to_f32(read_u16_le(row_ptr + static_cast<size_t>(k) * 2u));
}

/* Nearest OCP FP4 E2M1 nibble for scaled value v (exact midpoints of {0,0.5,1,1.5,2,3,4,6}). */
inline uint8_t f32_to_fp4_e2m1_nibble(float v)
{
	const uint8_t sign = (v < 0.0f) ? 0x08u : 0x00u;
	const float a = std::fabs(v);
	uint8_t mag = 0u;
	if (a < 0.25f)
		mag = 0u;
	else if (a < 0.75f)
		mag = 1u;
	else if (a < 1.25f)
		mag = 2u;
	else if (a < 1.75f)
		mag = 3u;
	else if (a < 2.5f)
		mag = 4u;
	else if (a < 3.5f)
		mag = 5u;
	else if (a < 5.0f)
		mag = 6u;
	else
		mag = 7u;
	return static_cast<uint8_t>(sign | mag);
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

	if (!starts_with(canon_name, "blk."))
		return false;
	const size_t dot = canon_name.find('.', 4u);
	if (dot == std::string::npos || dot <= 4u)
		return false;
	for (size_t i = 4u; i < dot; i++) {
		if (canon_name[i] < '0' || canon_name[i] > '9')
			return false;
	}
	return is_quantizable_blk_projection(canon_name.substr(dot + 1u));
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

static constexpr float kFp16MaxFinite = 65504.0f;

void isq_quantize_row_q8_0(const float *src, uint32_t K, uint8_t *dst_blk)
{
	const uint32_t nb = K / 32u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * 32u;
		uint8_t *blk = dst_blk + static_cast<size_t>(b) * 34u;
		float amax = 0.0f;
		for (uint32_t i = 0u; i < 32u; i++) {
			if (!std::isfinite(x[i]))
				continue;
			const float a = std::fabs(x[i]);
			if (a > amax)
				amax = a;
		}
		const float d_clamped = std::clamp(amax / 127.0f, 0.0f, kFp16MaxFinite);
		const uint16_t d16 = f32_to_f16(d_clamped);
		const float d_eff = f16_to_f32(d16);
		const float inv = (d_eff > 0.0f && std::isfinite(d_eff)) ? (1.0f / d_eff) : 0.0f;
		write_u16_le(blk, d16);
		auto *qs = reinterpret_cast<int8_t *>(blk + 2u);
		for (uint32_t i = 0u; i < 32u; i++) {
			const float s = std::isfinite(x[i])
			                        ? std::clamp(x[i] * inv, -127.0f, 127.0f)
			                        : 0.0f;
			qs[i] = static_cast<int8_t>(std::lrintf(s));
		}
	}
}

void isq_quantize_row_q4_0(const float *src, uint32_t K, uint8_t *dst_blk)
{
	const uint32_t nb = K / 32u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * 32u;
		uint8_t *blk = dst_blk + static_cast<size_t>(b) * 18u;
		float amax = 0.0f;
		float maxv = 0.0f;
		for (uint32_t i = 0u; i < 32u; i++) {
			if (!std::isfinite(x[i]))
				continue;
			const float a = std::fabs(x[i]);
			if (a > amax) {
				amax = a;
				maxv = x[i];
			}
		}
		const float d_clamped = std::clamp(maxv / -8.0f, -kFp16MaxFinite, kFp16MaxFinite);
		const uint16_t d16 = f32_to_f16(d_clamped);
		const float d_eff = f16_to_f32(d16);
		const float inv = (d_eff != 0.0f && std::isfinite(d_eff)) ? (1.0f / d_eff) : 0.0f;
		write_u16_le(blk, d16);
		uint8_t *qs = blk + 2u;
		for (uint32_t l = 0u; l < 16u; l++) {
			const float s0 = std::isfinite(x[l])
			                         ? std::clamp(x[l] * inv + 8.5f, 0.0f, 15.0f)
			                         : 8.0f;
			const float s1 = std::isfinite(x[l + 16u])
			                         ? std::clamp(x[l + 16u] * inv + 8.5f, 0.0f, 15.0f)
			                         : 8.0f;
			const int q0 = static_cast<int>(std::floor(s0));
			const int q1 = static_cast<int>(std::floor(s1));
			qs[l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
		}
	}
}

void isq_quantize_row_fp8(const float *src, uint32_t K, uint8_t *dst_fp8, float *dst_scale)
{
	float amax = 0.0f;
	for (uint32_t k = 0u; k < K; k++) {
		const float a = std::fabs(src[k]);
		if (std::isfinite(a) && a > amax)
			amax = a;
	}
	/* FP8 E4M3FN finite max is 448.0f; keep scale positive finite and avoid 1/scale overflow. */
	const float scale = (amax > 1e-28f) ? (amax / 448.0f) : 1.0f;
	const float inv = (amax > 1e-28f) ? (1.0f / scale) : 0.0f;
	*dst_scale = scale;
	for (uint32_t k = 0u; k < K; k++) {
		const float v =
			std::isfinite(src[k]) ? std::clamp(src[k] * inv, -448.0f, 448.0f) : 0.0f;
		dst_fp8[k] = f32_to_fp8_e4m3fn(v);
	}
}

void isq_quantize_row_mlx8(const float *src, uint32_t K, uint8_t *dst_words,
                           uint8_t *dst_scales_f16, uint8_t *dst_biases_f16)
{
	const uint32_t ng = K / kMlxIsqGroupSize;
	for (uint32_t g = 0u; g < ng; g++) {
		const float *x = src + static_cast<size_t>(g) * kMlxIsqGroupSize;
		float lo = 0.0f;
		float hi = 0.0f;
		bool has_finite = false;
		for (uint32_t j = 0u; j < kMlxIsqGroupSize; j++) {
			if (!std::isfinite(x[j]))
				continue;
			if (!has_finite) {
				lo = hi = x[j];
				has_finite = true;
			} else {
				if (x[j] < lo)
					lo = x[j];
				if (x[j] > hi)
					hi = x[j];
			}
		}
		const uint16_t b16 = f32_to_f16(std::clamp(lo, -kFp16MaxFinite, kFp16MaxFinite));
		const float b_eff = f16_to_f32(b16);
		const double span =
			std::max(static_cast<double>(hi) - static_cast<double>(b_eff), 0.0);
		const float s_clamped = static_cast<float>(
			std::clamp(span / 255.0, 0.0, static_cast<double>(kFp16MaxFinite)));
		const uint16_t s16 = f32_to_f16(s_clamped);
		const float s_eff = f16_to_f32(s16);
		const double inv = (s_eff > 0.0f && std::isfinite(s_eff))
		                           ? (1.0 / static_cast<double>(s_eff))
		                           : 0.0;

		write_u16_le(dst_scales_f16 + static_cast<size_t>(g) * 2u, s16);
		write_u16_le(dst_biases_f16 + static_cast<size_t>(g) * 2u, b16);

		uint8_t *wg = dst_words + static_cast<size_t>(g) * kMlxIsqGroupSize;
		for (uint32_t j = 0u; j < kMlxIsqGroupSize; j++) {
			const double v = std::isfinite(x[j]) ? static_cast<double>(x[j]) : 0.0;
			const double s =
				(inv > 0.0) ? std::clamp((v - static_cast<double>(b_eff)) * inv,
			                                 0.0, 255.0)
					    : 0.0;
			wg[j] = static_cast<uint8_t>(std::lrint(s));
		}
	}
}

void isq_quantize_row_mlx4(const float *src, uint32_t K, uint8_t *dst_words,
                           uint8_t *dst_scales_f16, uint8_t *dst_biases_f16)
{
	const uint32_t ng = K / kMlxIsqGroupSize;
	for (uint32_t g = 0u; g < ng; g++) {
		const float *x = src + static_cast<size_t>(g) * kMlxIsqGroupSize;
		float lo = 0.0f;
		float hi = 0.0f;
		bool has_finite = false;
		for (uint32_t j = 0u; j < kMlxIsqGroupSize; j++) {
			if (!std::isfinite(x[j]))
				continue;
			if (!has_finite) {
				lo = hi = x[j];
				has_finite = true;
			} else {
				if (x[j] < lo)
					lo = x[j];
				if (x[j] > hi)
					hi = x[j];
			}
		}
		const uint16_t b16 = f32_to_f16(std::clamp(lo, -kFp16MaxFinite, kFp16MaxFinite));
		const float b_eff = f16_to_f32(b16);
		const double span =
			std::max(static_cast<double>(hi) - static_cast<double>(b_eff), 0.0);
		const float s_clamped = static_cast<float>(
			std::clamp(span / 15.0, 0.0, static_cast<double>(kFp16MaxFinite)));
		const uint16_t s16 = f32_to_f16(s_clamped);
		const float s_eff = f16_to_f32(s16);
		const double inv = (s_eff > 0.0f && std::isfinite(s_eff))
		                           ? (1.0 / static_cast<double>(s_eff))
		                           : 0.0;

		write_u16_le(dst_scales_f16 + static_cast<size_t>(g) * 2u, s16);
		write_u16_le(dst_biases_f16 + static_cast<size_t>(g) * 2u, b16);

		/* 64 x 4-bit = 32 bytes = 8 little-endian uint32_t words (2 nibbles/byte). */
		uint8_t *wg = dst_words + static_cast<size_t>(g) * (kMlxIsqGroupSize / 2u);
		for (uint32_t j = 0u; j < kMlxIsqGroupSize; j += 2u) {
			const double v0 = std::isfinite(x[j]) ? static_cast<double>(x[j]) : 0.0;
			const double v1 =
				std::isfinite(x[j + 1u]) ? static_cast<double>(x[j + 1u]) : 0.0;
			const double s0 =
				(inv > 0.0) ? std::clamp((v0 - static_cast<double>(b_eff)) * inv,
			                                 0.0, 15.0)
					    : 0.0;
			const double s1 =
				(inv > 0.0) ? std::clamp((v1 - static_cast<double>(b_eff)) * inv,
			                                 0.0, 15.0)
					    : 0.0;
			const int q0 = static_cast<int>(std::lrint(s0));
			const int q1 = static_cast<int>(std::lrint(s1));
			wg[j >> 1] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
		}
	}
}

void isq_quantize_row_mxfp4(const float *src, uint32_t K, uint8_t *dst_nibbles, uint8_t *dst_e8m0)
{
	const uint32_t nb = K / kFp4Mxfp4GroupSize;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * kFp4Mxfp4GroupSize;
		float amax = 0.0f;
		for (uint32_t j = 0u; j < kFp4Mxfp4GroupSize; j++) {
			const float a = std::fabs(x[j]);
			if (std::isfinite(a) && a > amax)
				amax = a;
		}
		uint8_t e8m0 = 127u; /* 2^0 = 1.0f for all-zero blocks */
		if (amax > 0.0f) {
			/* Choose smallest power-of-two scale >= amax / 6.0 (in double to prevent subnormal underflow),
			 * clamped to [0, 254] (never 0xFF NaN). */
			const int exp_unbiased = static_cast<int>(
				std::ceil(std::log2(static_cast<double>(amax) / 6.0)));
			e8m0 = static_cast<uint8_t>(std::clamp(exp_unbiased + 127, 0, 254));
		}
		dst_e8m0[b] = e8m0;
		const float scale = e8m0_to_f32(e8m0);
		const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

		uint8_t *wb = dst_nibbles + static_cast<size_t>(b) * (kFp4Mxfp4GroupSize / 2u);
		for (uint32_t j = 0u; j < kFp4Mxfp4GroupSize; j += 2u) {
			const float v0 = std::isfinite(x[j]) ? (x[j] * inv) : 0.0f;
			const float v1 = std::isfinite(x[j + 1u]) ? (x[j + 1u] * inv) : 0.0f;
			const uint8_t n0 = f32_to_fp4_e2m1_nibble(v0);
			const uint8_t n1 = f32_to_fp4_e2m1_nibble(v1);
			wb[j >> 1] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
		}
	}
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
                                  WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	std::vector<uint8_t> src_scratch;
	const uint8_t *src_ptr = nullptr;
	size_t src_nbytes = 0u;
	int rc = inner_->materialize_tensor(e.src_view, src_scratch, &src_ptr, &src_nbytes, err);
	if (rc != 0)
		return rc;
	if (!src_ptr && src_nbytes > 0u) {
		set_err(err,
		        "inner store returned null data for ISQ source tensor: " + e.view.name);
		return -EINVAL;
	}

	const uint32_t K = static_cast<uint32_t>(e.view.dims[0]);
	const uint64_t R = e.view.dims[1];
	const uint64_t E = (e.view.ndims == 3u) ? e.view.dims[2] : 1u;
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
	for (uint32_t p = 0u; p < tpl.n_planes; p++)
		plane_scratch[p].resize(tpl.planes[p].nbytes);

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

std::unique_ptr<ModelStore> wrap_model_store_isq(std::unique_ptr<ModelStore> inner,
                                                 const IsqOptions &opts)
{
	if (!inner || opts.scheme == IsqScheme::None)
		return inner;
	return std::make_unique<IsqModelStore>(std::move(inner), opts);
}

int resolve_auto_isq_scheme(const ModelStore &raw_store, const ModelConfig &cfg,
                            const HardwareProfile &hw, const FitRequest &req,
                            const IsqOptions &base_opts, IsqScheme &out_scheme, FitPlan *out_plan,
                            RecurrentStateFormat live_state_format, uint64_t extra_vision_bytes)
{
	out_scheme = IsqScheme::None;

	/* Evaluate native precision first: if it already fits, zero quantization needed. */
	ModelFootprint fp_none;
	int rc = inspect_model_footprint_store(raw_store, cfg, req.kv_type_k, req.kv_type_v,
	                                       fp_none, live_state_format);
	if (rc != 0)
		return rc;
	if (extra_vision_bytes > 0u) {
		fp_none.vision_bytes += extra_vision_bytes;
		fp_none.has_vision = true;
	}
	FitPlan plan_none = plan_model_fit(fp_none, hw, req);
	if (plan_none.fits) {
		if (out_plan)
			*out_plan = std::move(plan_none);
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
		rc = inspect_model_footprint_store(adapter, cfg, req.kv_type_k, req.kv_type_v, fp,
		                                   live_state_format);
		if (rc != 0)
			return rc;
		if (extra_vision_bytes > 0u) {
			fp.vision_bytes += extra_vision_bytes;
			fp.has_vision = true;
		}
		FitPlan plan = plan_model_fit(fp, hw, req);
		last_plan = plan;
		last_scheme = cand;
		if (plan.fits) {
			out_scheme = cand;
			if (out_plan)
				*out_plan = std::move(plan);
			return 0;
		}
	}

	/* Nothing fit; return the lowest-footprint eligible scheme (or None if already quantized). */
	out_scheme = any_eligible ? last_scheme : IsqScheme::None;
	if (out_plan)
		*out_plan = std::move(last_plan);
	return 0;
}

} /* namespace cinder */
