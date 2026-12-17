/*
 * Cinder: engine/exl3_safetensors.cpp
 *
 * Native ExLlamaV3 (EXL3) safetensors ModelStore built atop SafetensorsHfArchive.
 * Groups <stem>.trellis / .suh|.su / .svh|.sv (+ .mcg|.mul1 codebook markers)
 * into 3-plane WeightFormat::Exl3 bundles. Modern dense / pre-stacked tensors
 * are zero-copy mmap views; legacy bit-packed su/sv signs are unpacked to F16
 * and per-expert 2D stems are stacked contiguously inside plane scratch.
 */

#include "exl3_safetensors.h"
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

bool exl3_split_suffix(const std::string &name, std::string &stem, std::string &suffix)
{
	static constexpr const char *kSuffixes[] = {
		".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1", ".weight", ".bias",
	};
	for (const char *suf : kSuffixes) {
		const size_t slen = std::strlen(suf);
		if (name.size() > slen &&
		    name.compare(name.size() - slen, slen, suf) == 0) {
			stem   = name.substr(0u, name.size() - slen);
			suffix = suf + 1u;
			return true;
		}
	}
	return false;
}

bool is_exl3_sidecar_suffix(const std::string &suffix)
{
	return suffix == "trellis" || suffix == "suh" || suffix == "svh" ||
	       suffix == "su" || suffix == "sv" || suffix == "mcg" || suffix == "mul1";
}

struct StemGroup {
	const SafetensorsRawTensor *trellis = nullptr;
	const SafetensorsRawTensor *suh     = nullptr;
	const SafetensorsRawTensor *svh     = nullptr;
	const SafetensorsRawTensor *su      = nullptr;
	const SafetensorsRawTensor *sv      = nullptr;
	const SafetensorsRawTensor *mcg     = nullptr;
	const SafetensorsRawTensor *mul1    = nullptr;
};

/*
 * Validate one sign/scale vector tensor (modern float suh/svh or legacy
 * bit-packed I16 su/sv) of logical length `len` per expert.
 * `shared` is set when a rank-1 [len] vector is reused by E > 1 experts.
 */
int validate_vec(const SafetensorsRawTensor &rt,
		 bool legacy,
		 uint64_t len,
		 uint64_t E,
		 bool allow_shared,
		 bool &shared,
		 std::string *err)
{
	shared = false;
	if (legacy) {
		if (rt.dtype != PlaneDtype::I16) {
			set_err(err, "legacy EXL3 sign vector '" + rt.raw_name + "' must be I16");
			return -EINVAL;
		}
	} else if (!plane_dtype_is_float(rt.dtype)) {
		set_err(err, "EXL3 vector '" + rt.raw_name + "' must be a float dtype");
		return -EINVAL;
	}
	const uint64_t n = legacy ? (len / 16u) : len;
	if (rt.shape.size() == 1u && rt.shape[0] == n) {
		if (E > 1u) {
			if (!allow_shared) {
				set_err(err, "EXL3 vector '" + rt.raw_name + "' must be [E, len] for stacked experts");
				return -EINVAL;
			}
			shared = true;
		}
		return 0;
	}
	if (rt.shape.size() == 2u && rt.shape[0] == E && rt.shape[1] == n)
		return 0;
	set_err(err, "unexpected EXL3 vector shape on '" + rt.raw_name + "'");
	return -EINVAL;
}

/* Bit 1 -> -1.0 (F16 0xBC00), bit 0 -> +1.0 (F16 0x3C00); LSB-first within each I16 word. */
void unpack_signs_f16(const uint8_t *src, uint64_t n, uint8_t *dst)
{
	for (uint64_t i = 0u; i < n; i++) {
		const uint16_t word = read_u16_le(src + (i >> 4) * 2u);
		const uint16_t h    = ((word >> (i & 15u)) & 1u) ? 0xBC00u : 0x3C00u;
		dst[i * 2u]         = static_cast<uint8_t>(h & 0xFFu);
		dst[i * 2u + 1u]    = static_cast<uint8_t>(h >> 8);
	}
}

void append_vec(std::vector<uint8_t> &dst,
		const SafetensorsRawTensor &rt,
		bool legacy,
		uint64_t n_elems)
{
	if (legacy) {
		const size_t old = dst.size();
		dst.resize(old + static_cast<size_t>(n_elems) * 2u);
		unpack_signs_f16(rt.data, n_elems, dst.data() + old);
	} else {
		dst.insert(dst.end(), rt.data, rt.data + rt.nbytes);
	}
}

} /* namespace */

Exl3SafetensorsStore::~Exl3SafetensorsStore()
{
	close();
}

void Exl3SafetensorsStore::close()
{
	archive_.close();
	recipes_.clear();
	has_vision_ = false;
	recipe_index_.clear();
}

int Exl3SafetensorsStore::build_canonical_recipes(std::string *err)
{
	ModelConfig &cfg        = archive_.mutable_config();
	const auto &raw_tensors = archive_.raw_tensors();

	/* ---- Bucket raw tensors into EXL3 stem groups and plain passthrough tensors ---- */
	std::map<std::string, StemGroup>          groups;
	std::vector<const SafetensorsRawTensor *> plain;
	for (const auto &kv : raw_tensors) {
		const std::string &raw_name = kv.first;
		std::string stem, suf;
		if (exl3_split_suffix(raw_name, stem, suf) && is_exl3_sidecar_suffix(suf)) {
			StemGroup &g = groups[stem];
			const SafetensorsRawTensor *p = &kv.second;
			if (suf == "trellis")   g.trellis = p;
			else if (suf == "suh")  g.suh = p;
			else if (suf == "svh")  g.svh = p;
			else if (suf == "su")   g.su = p;
			else if (suf == "sv")   g.sv = p;
			else if (suf == "mcg")  g.mcg = p;
			else                    g.mul1 = p;
		} else {
			plain.push_back(&kv.second);
		}
	}
	std::sort(plain.begin(), plain.end(),
		  [](const SafetensorsRawTensor *a, const SafetensorsRawTensor *b) {
			  return a->raw_name < b->raw_name;
		  });

	/* ---- Native 3-plane bundle construction (data pointers filled by callers) ---- */
	auto make_bundle = [&](const Exl3Info &in,
			       uint64_t        E_total,
			       bool            suh_shared,
			       const std::string &canon,
			       WeightBundle   &wb) -> int {
		const uint64_t suh_elem = static_cast<uint64_t>(plane_dtype_bytes(in.suh_dtype));
		const uint64_t svh_elem = static_cast<uint64_t>(plane_dtype_bytes(in.svh_dtype));
		const uint64_t tb       = exl3_trellis_nbytes(in.K, in.N_pad, in.halves);
		uint64_t suh_vec = 0u, svh_vec = 0u, p0 = 0u, p1 = 0u, p2 = 0u;
		if (suh_elem == 0u || svh_elem == 0u ||
		    !checked_mul_u64(in.K, suh_elem, suh_vec) ||
		    !checked_mul_u64(in.N_pad, svh_elem, svh_vec) ||
		    !checked_mul_u64(E_total, tb, p0) ||
		    !checked_mul_u64(suh_shared ? 1u : E_total, suh_vec, p1) ||
		    !checked_mul_u64(E_total, svh_vec, p2) ||
		    p0 > std::numeric_limits<size_t>::max() ||
		    p1 > std::numeric_limits<size_t>::max() ||
		    p2 > std::numeric_limits<size_t>::max() ||
		    svh_elem * 128u > std::numeric_limits<uint32_t>::max()) {
			set_err(err, "EXL3 plane byte size overflow for " + canon);
			return -EINVAL;
		}
		const bool tiled = (in.R != in.N_pad);

		wb              = WeightBundle{};
		wb.format       = WeightFormat::Exl3;
		wb.ggml_type    = GgmlType::Unknown;
		wb.n_planes     = 3u;
		wb.bits         = in.halves / 2u;
		wb.group_size   = kExl3HadamardDim;
		wb.format_flags = static_cast<uint32_t>(in.codebook) |
				  ((in.halves & 1u) ? kExl3FlagHalfBit : 0u);
		wb.format_meta[0] = in.halves;
		wb.format_meta[1] = in.N_pad;
		wb.materialized   = true;

		wb.planes[0] = WeightPlane{
			nullptr,
			static_cast<size_t>(p0),
			0u,
			tb,
			PlaneDtype::I16,
			PlaneLayout::OpaqueBlob,
			static_cast<uint16_t>(kExl3TileDim),
			static_cast<uint16_t>(kExl3TileDim),
			0u,
		};
		wb.planes[1] = WeightPlane{
			nullptr,
			static_cast<size_t>(p1),
			0u,
			suh_shared ? 0u : suh_vec,
			in.suh_dtype,
			PlaneLayout::InputVec,
			1u,
			1u,
			0u,
		};
		wb.planes[2] = WeightPlane{
			nullptr,
			static_cast<size_t>(p2),
			static_cast<uint32_t>(tiled ? svh_elem * kExl3HadamardDim : svh_elem),
			svh_vec,
			in.svh_dtype,
			tiled ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec,
			static_cast<uint16_t>(tiled ? kExl3HadamardDim : 1u),
			1u,
			0u,
		};
		return 0;
	};

	/* ---- Validate one stem's tensors into an Exl3Source ---- */
	auto build_source = [&](const StemGroup   &g,
				const std::string &canon,
				Exl3Codebook       cb,
				Exl3Source        &src) -> int {
		const SafetensorsRawTensor &tr = *g.trellis;
		if (tr.dtype != PlaneDtype::I16) {
			set_err(err, "EXL3 trellis '" + tr.raw_name + "' must be I16");
			return -EINVAL;
		}
		if (tr.shape.size() != 3u && tr.shape.size() != 4u) {
			set_err(err, "EXL3 trellis '" + tr.raw_name +
				     "' must be [K/16, N_pad/16, 8*halves] or [E, K/16, N_pad/16, 8*halves]");
			return -EINVAL;
		}
		const bool     stacked = (tr.shape.size() == 4u);
		const size_t   off     = stacked ? 1u : 0u;
		const uint64_t E       = stacked ? tr.shape[0] : 1u;
		const uint64_t Kt      = tr.shape[off];
		const uint64_t Nt      = tr.shape[off + 1u];
		const uint64_t W16     = tr.shape[off + 2u];
		if (E == 0u || Kt == 0u || Nt == 0u || W16 == 0u ||
		    E > std::numeric_limits<uint32_t>::max() ||
		    Kt > std::numeric_limits<uint32_t>::max() / 16u ||
		    Nt > std::numeric_limits<uint32_t>::max() / 16u ||
		    W16 > std::numeric_limits<uint32_t>::max()) {
			set_err(err, "invalid EXL3 trellis dimensions on '" + tr.raw_name + "'");
			return -EINVAL;
		}
		if ((W16 % 8u) != 0u) {
			set_err(err, "EXL3 trellis last dim must be a multiple of 8 on '" + tr.raw_name + "'");
			return -EINVAL;
		}
		const uint32_t halves = static_cast<uint32_t>(W16 / 8u);
		if (!exl3_halves_valid(halves, cb)) {
			set_err(err, "EXL3 trellis '" + tr.raw_name + "' has halves=" +
				     std::to_string(halves) + " invalid for the selected codebook");
			return -EINVAL;
		}
		const uint64_t K     = Kt * 16u;
		const uint64_t N_pad = Nt * 16u;
		if ((K % kExl3HadamardDim) != 0u || (N_pad % kExl3HadamardDim) != 0u) {
			set_err(err, "EXL3 trellis '" + tr.raw_name +
				     "' K and N_pad must be multiples of 128");
			return -EINVAL;
		}
		const uint64_t tb = exl3_trellis_nbytes(K, N_pad, halves);
		uint64_t       tb_total = 0u;
		if (tb == 0u || !checked_mul_u64(tb, E, tb_total) ||
		    tb_total != static_cast<uint64_t>(tr.nbytes)) {
			set_err(err, "EXL3 trellis byte size mismatch on '" + tr.raw_name + "'");
			return -EINVAL;
		}

		Exl3Info in;
		in.K        = static_cast<uint32_t>(K);
		in.N_pad    = static_cast<uint32_t>(N_pad);
		in.halves   = halves;
		in.E        = static_cast<uint32_t>(E);
		in.stacked  = stacked;
		in.codebook = cb;
		in.R        = in.N_pad;
		if (canon == "output.weight" && cfg.vocab_size > 0u &&
		    cfg.vocab_size < in.N_pad && (in.N_pad - cfg.vocab_size) < kExl3HadamardDim)
			in.R = cfg.vocab_size;

		in.suh_legacy = (g.suh == nullptr);
		in.svh_legacy = (g.svh == nullptr);
		const SafetensorsRawTensor &suh = in.suh_legacy ? *g.su : *g.suh;
		const SafetensorsRawTensor &svh = in.svh_legacy ? *g.sv : *g.svh;

		bool shared = false, unused = false;
		int  rc = validate_vec(suh, in.suh_legacy, K, E, true, shared, err);
		if (rc != 0)
			return rc;
		in.suh_shared = shared;
		rc = validate_vec(svh, in.svh_legacy, N_pad, E, false, unused, err);
		if (rc != 0)
			return rc;
		in.suh_dtype = in.suh_legacy ? PlaneDtype::F16 : suh.dtype;
		in.svh_dtype = in.svh_legacy ? PlaneDtype::F16 : svh.dtype;

		src.info   = in;
		src.trellis = tr;
		src.suh     = suh;
		src.svh     = svh;
		return 0;
	};

	struct ExpertKey {
		uint32_t    layer;
		std::string kind;
		bool operator<(const ExpertKey &o) const
		{
			return layer != o.layer ? layer < o.layer : kind < o.kind;
		}
	};
	std::map<ExpertKey, std::map<uint32_t, Exl3Source>> per_expert_map;

	/* ---- EXL3 stems ---- */
	for (const auto &gk : groups) {
		const std::string &stem = gk.first;
		const StemGroup   &g    = gk.second;

		std::string canon;
		int32_t     exp_idx   = -1;
		std::string exp_kind;
		uint32_t    exp_layer = 0u;
		if (!hf_map_to_canonical(hf_strip_prefix(stem + ".weight"), cfg, canon,
					 &exp_idx, &exp_kind, &exp_layer))
			continue;

		if (!g.trellis) {
			set_err(err, "EXL3 sidecar tensors without '" + stem + ".trellis'");
			return -EINVAL;
		}
		if (raw_tensors.count(stem + ".weight") != 0u) {
			set_err(err, "ambiguous EXL3 stem '" + stem +
				     "' (both .trellis and .weight present)");
			return -EINVAL;
		}
		if (g.mcg && g.mul1) {
			set_err(err, "conflicting EXL3 codebook markers (.mcg and .mul1) on '" + stem + "'");
			return -EINVAL;
		}
		if (g.suh && g.su) {
			set_err(err, "conflicting EXL3 input vectors (.suh and .su) on '" + stem + "'");
			return -EINVAL;
		}
		if (g.svh && g.sv) {
			set_err(err, "conflicting EXL3 output vectors (.svh and .sv) on '" + stem + "'");
			return -EINVAL;
		}
		if (!g.suh && !g.su) {
			set_err(err, "missing EXL3 input vector (.suh or .su) on '" + stem + "'");
			return -EINVAL;
		}
		if (!g.svh && !g.sv) {
			set_err(err, "missing EXL3 output vector (.svh or .sv) on '" + stem + "'");
			return -EINVAL;
		}
		const Exl3Codebook cb = g.mul1 ? Exl3Codebook::Mul1
				      : g.mcg  ? Exl3Codebook::Mcg
					       : Exl3Codebook::Inst3;

		Exl3Source src;
		int rc = build_source(g, canon, cb, src);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			if (src.info.stacked) {
				set_err(err, "per-expert EXL3 stem '" + stem +
					     "' must not carry a pre-stacked 4D trellis");
				return -EINVAL;
			}
			auto &emap = per_expert_map[ExpertKey{exp_layer, exp_kind}];
			const uint32_t eidx = static_cast<uint32_t>(exp_idx);
			if (emap.count(eidx) != 0u) {
				set_err(err, "duplicate expert index " + std::to_string(eidx) +
					     " for layer " + std::to_string(exp_layer) + " " +
					     exp_kind + " (stem '" + stem + "')");
				return -EINVAL;
			}
			emap.emplace(eidx, std::move(src));
			continue;
		}

		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon + "' (stem '" + stem + "')");
			return -EINVAL;
		}
		TensorRecipe rec;
		rec.transform   = TransformKind::Exl3Matrix;
		rec.exl3        = std::move(src);
		const Exl3Info &in = rec.exl3.info;
		rec.view.name   = canon;
		rec.view.format = WeightFormat::Exl3;
		rec.view.type   = GgmlType::Unknown;
		rec.view.ndims  = in.stacked ? 3u : 2u;
		rec.view.dims[0] = in.K;
		rec.view.dims[1] = in.R;
		rec.view.dims[2] = in.stacked ? in.E : 1u;
		rec.view.dims[3] = 1u;
		rec.view.data    = rec.exl3.trellis.data;
		rec.view.nbytes  = rec.exl3.trellis.nbytes;
		rc = make_bundle(in, in.E, in.suh_shared, canon, rec.view.bundle);
		if (rc != 0)
			return rc;
		WeightBundle &wb = rec.view.bundle;
		wb.planes[0].data = rec.exl3.trellis.data;
		wb.planes[1].data = in.suh_legacy ? nullptr : rec.exl3.suh.data;
		wb.planes[2].data = in.svh_legacy ? nullptr : rec.exl3.svh.data;
		wb.materialized   = !(in.suh_legacy || in.svh_legacy);

		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(rec));
	}

	/* ---- Stack per-expert 2D EXL3 stems into 3D [K, R, E] ---- */
	for (auto &ekv : per_expert_map) {
		const ExpertKey &ek   = ekv.first;
		auto            &emap = ekv.second;
		if (emap.empty())
			continue;
		const std::string canon =
			"blk." + std::to_string(ek.layer) + ".ffn_" + ek.kind + "_exps.weight";
		const uint32_t E = (cfg.n_experts > 0u) ? cfg.n_experts
							: static_cast<uint32_t>(emap.size());
		if (emap.size() != E) {
			set_err(err, "incomplete experts for " + canon + ": found " +
				     std::to_string(emap.size()) + " of " + std::to_string(E));
			return -EINVAL;
		}

		TensorRecipe stacked;
		stacked.transform = TransformKind::Exl3Experts;
		stacked.experts.reserve(E);
		for (uint32_t e = 0u; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err, "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			if (!stacked.experts.empty()) {
				const Exl3Info &a = stacked.experts.front().info;
				const Exl3Info &b = it->second.info;
				const char *bad = nullptr;
				if (a.K != b.K)                      bad = "K";
				else if (a.R != b.R)                 bad = "R";
				else if (a.N_pad != b.N_pad)         bad = "N_pad";
				else if (a.halves != b.halves)       bad = "bit width (halves)";
				else if (a.codebook != b.codebook)   bad = "codebook";
				else if (a.suh_dtype != b.suh_dtype) bad = "suh dtype";
				else if (a.svh_dtype != b.svh_dtype) bad = "svh dtype";
				if (bad) {
					set_err(err, std::string("unsupported mixed EXL3 experts inside ") + canon +
						     ": expert " + std::to_string(e) +
						     " differs from expert 0 in " + bad +
						     " (per-expert mixed widths/codebooks cannot be stacked)");
					return -ENOTSUP;
				}
			}
			stacked.experts.push_back(std::move(it->second));
		}

		const Exl3Info &in = stacked.experts.front().info;
		stacked.view.name    = canon;
		stacked.view.format  = WeightFormat::Exl3;
		stacked.view.type    = GgmlType::Unknown;
		stacked.view.ndims   = 3u;
		stacked.view.dims[0] = in.K;
		stacked.view.dims[1] = in.R;
		stacked.view.dims[2] = E;
		stacked.view.dims[3] = 1u;
		stacked.view.data    = nullptr; /* unmaterialized until materialize_bundle() */
		int rc = make_bundle(in, E, false, canon, stacked.view.bundle);
		if (rc != 0)
			return rc;
		stacked.view.bundle.materialized = false;
		stacked.view.nbytes = stacked.view.bundle.planes[0].nbytes;

		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon +
				     "' (conflicting native 3D and per-expert 2D experts)");
			return -EINVAL;
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}

	/* ---- Unquantized passthrough tensors ---- */
	for (const SafetensorsRawTensor *prt : plain) {
		const SafetensorsRawTensor &rt = *prt;
		const std::string &raw_name    = rt.raw_name;

		std::string canon;
		int32_t     exp_idx   = -1;
		std::string exp_kind;
		uint32_t    exp_layer = 0u;
		if (hf_is_vision_key(raw_name)) {
			if (!hf_map_vision_tensor_name(raw_name, canon))
				continue;
			if (canon == "vision.patch_embed.weight")
				has_vision_ = true;

		} else if (!hf_map_to_canonical(hf_strip_prefix(raw_name), cfg, canon,
						 &exp_idx, &exp_kind, &exp_layer)) {
			continue;
		}
		if (exp_idx >= 0) {
			set_err(err, "unquantized per-expert tensor '" + raw_name +
				     "' is not supported in an EXL3 checkpoint");
			return -ENOTSUP;
		}

		TensorRecipe rec;
		rec.view.name = canon;
		rec.primary   = rt;

		const bool transformed =
			ends_with(canon, ".ssm_a") || ends_with(canon, ".ssm_conv1d.weight") ||
			hf_is_zero_centered_norm(cfg.arch, canon) ||
			ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight");
		if (transformed && !plane_dtype_is_float(rt.dtype)) {
			set_err(err, "unsupported non-float dtype on transformed tensor '" + raw_name + "'");
			return -EINVAL;
		}

		auto set_f32_1d = [&](TransformKind kind, const char *what) -> int {
			if (rt.shape.size() != 1u) {
				set_err(err, std::string("unexpected ") + what + " rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, std::string(what) + " byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = kind;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		};

		int rc = 0;
		if (ends_with(canon, ".ssm_a")) {
			rc = set_f32_1d(TransformKind::NegExpF32, "ssm_a");
		} else if (ends_with(canon, ".ssm_conv1d.weight")) {
			if (rt.shape.size() < 2u || rt.shape.size() > 3u) {
				set_err(err, "unexpected conv1d shape on '" + raw_name + "'");
				return -EINVAL;
			}
			const uint64_t C = rt.shape[0];
			uint64_t       K = 0u;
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
		} else if (hf_is_zero_centered_norm(cfg.arch, canon)) {
			rc = set_f32_1d(TransformKind::NormAddOneF32, "RMSNorm");
		} else if (ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			rc = set_f32_1d(TransformKind::CastF32, "1D SSM tensor");
		} else {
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
		}
		if (rc != 0)
			return rc;

		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon + "' (raw '" + raw_name + "')");
			return -EINVAL;
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(rec));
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

int Exl3SafetensorsStore::open(const std::string &path, std::string *err)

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

const TensorView *Exl3SafetensorsStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void Exl3SafetensorsStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int Exl3SafetensorsStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "Exl3SafetensorsStore is not open");
		return -EINVAL;
	}
	out = archive_.config();
	return 0;
}

int Exl3SafetensorsStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "Exl3SafetensorsStore is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "model store does not contain a vision encoder");
		return -ENOTSUP;
	}
	return hf_parse_vision_config(archive_.dir_path(), archive_.config_json(), out, err);
}

int Exl3SafetensorsStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	return archive_.load_tokenizer(tok, err);
}

int Exl3SafetensorsStore::materialize_recipe(const TensorRecipe &rec,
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

	case TransformKind::Exl3Matrix:
	case TransformKind::Exl3Experts:
		set_err(err, "Exl3 tensor '" + rec.view.name +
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
	}
	return -EINVAL;
}

int Exl3SafetensorsStore::materialize_exl3_bundle(const TensorRecipe &rec,
						  std::vector<std::vector<uint8_t>> &plane_scratch,
						  WeightBundle &out,
						  std::string *err) const
{
	plane_scratch.clear();
	out = rec.view.bundle;
	if (out.n_planes != 3u || out.format != WeightFormat::Exl3) {
		set_err(err, "invalid Exl3 bundle for '" + rec.view.name + "'");
		return -EINVAL;
	}

	if (rec.transform == TransformKind::Exl3Matrix) {
		const Exl3Info &in = rec.exl3.info;
		out.materialized = true;
		if (!in.suh_legacy && !in.svh_legacy)
			return 0; /* fully zero-copy */

		/* Trellis stays zero-copy; only legacy bit-packed sign planes are repacked. */
		plane_scratch.resize(3u);
		if (in.suh_legacy) {
			const uint64_t n = out.planes[1].nbytes / 2u;
			plane_scratch[1].resize(out.planes[1].nbytes);
			unpack_signs_f16(rec.exl3.suh.data, n, plane_scratch[1].data());
			out.planes[1].data = plane_scratch[1].data();
		}
		if (in.svh_legacy) {
			const uint64_t n = out.planes[2].nbytes / 2u;
			plane_scratch[2].resize(out.planes[2].nbytes);
			unpack_signs_f16(rec.exl3.svh.data, n, plane_scratch[2].data());
			out.planes[2].data = plane_scratch[2].data();
		}
		return 0;
	}

	if (rec.transform != TransformKind::Exl3Experts || rec.experts.empty())
		return -EINVAL;

	const Exl3Info &first = rec.experts.front().info;
	plane_scratch.resize(3u);
	for (uint32_t p = 0u; p < 3u; p++)
		plane_scratch[p].reserve(out.planes[p].nbytes);
	for (const Exl3Source &ex : rec.experts) {
		plane_scratch[0].insert(plane_scratch[0].end(), ex.trellis.data,
					ex.trellis.data + ex.trellis.nbytes);
		append_vec(plane_scratch[1], ex.suh, ex.info.suh_legacy, first.K);
		append_vec(plane_scratch[2], ex.svh, ex.info.svh_legacy, first.N_pad);
	}
	for (uint32_t p = 0u; p < 3u; p++) {
		if (plane_scratch[p].size() != out.planes[p].nbytes) {
			set_err(err, "stacked EXL3 plane size mismatch for '" + rec.view.name + "'");
			plane_scratch.clear();
			return -EINVAL;
		}
		out.planes[p].data = plane_scratch[p].data();
	}
	out.materialized = true;
	return 0;
}

int Exl3SafetensorsStore::materialize_tensor(const TensorView &tv,
					     std::vector<uint8_t> &scratch,
					     const uint8_t **out_ptr,
					     size_t *out_nbytes,
					     std::string *err) const
{
	/* Fail fast before touching/reserving scratch for any multi-plane or EXL3 tensor. */
	if (tv.format == WeightFormat::Exl3 || tv.bundle.n_planes > 1u) {
		set_err(err, "Exl3 tensor '" + tv.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Exl3SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.view.format == WeightFormat::Exl3 || rec.view.bundle.n_planes > 1u) {
		set_err(err, "Exl3 tensor '" + rec.view.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	return materialize_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int Exl3SafetensorsStore::materialize_bundle(const TensorView &tv,
					     std::vector<std::vector<uint8_t>> &plane_scratch,
					     WeightBundle &out,
					     std::string *err) const
{
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Exl3SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::Exl3Matrix ||
	    rec.transform == TransformKind::Exl3Experts) {
		return materialize_exl3_bundle(rec, plane_scratch, out, err);
	}
	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int Exl3SafetensorsStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                                   std::vector<std::vector<uint8_t>> &plane_scratch,
                                                   WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Exl3SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::Exl3Experts) {
		if (expert_id >= rec.experts.size()) {
			set_err(err, "expert_id out of range in Exl3SafetensorsStore: " + tv.name);
			return -EINVAL;
		}
		out = rec.view.bundle;
		if (out.n_planes != 3u || out.format != WeightFormat::Exl3) {
			set_err(err, "invalid Exl3 bundle for '" + rec.view.name + "'");
			return -EINVAL;
		}
		const Exl3Info &first = rec.experts.front().info;
		const Exl3Source &ex = rec.experts[expert_id];

		/* Plane 0 (trellis): zero-copy direct mmap view for this expert. */
		out.planes[0].data = ex.trellis.data;
		out.planes[0].nbytes = ex.trellis.nbytes;

		/* Planes 1 (suh) & 2 (svh): zero-copy if modern float dtype (F16/BF16/F32), else unpack only this expert. */
		const size_t suh_elem = plane_dtype_bytes(first.suh_dtype);
		const size_t svh_elem = plane_dtype_bytes(first.svh_dtype);
		if (suh_elem == 0u || svh_elem == 0u) {
			set_err(err, "invalid EXL3 sign vector dtype for '" + rec.view.name + "'");
			return -EINVAL;
		}
		const size_t suh_bytes = static_cast<size_t>(first.K) * suh_elem;
		const size_t svh_bytes = static_cast<size_t>(first.N_pad) * svh_elem;
		if (ex.info.suh_legacy || ex.info.svh_legacy)
			plane_scratch.resize(3u);

		if (ex.info.suh_legacy) {
			plane_scratch[1].resize(suh_bytes);
			unpack_signs_f16(ex.suh.data, first.K, plane_scratch[1].data());
			out.planes[1].data = plane_scratch[1].data();
			out.planes[1].nbytes = suh_bytes;
		} else {
			if (ex.suh.nbytes != suh_bytes) {
				set_err(err, "EXL3 suh plane size mismatch for '" + rec.view.name +
				                     "' expert " + std::to_string(expert_id));
				return -EINVAL;
			}
			out.planes[1].data = ex.suh.data;
			out.planes[1].nbytes = suh_bytes;
		}

		if (ex.info.svh_legacy) {
			plane_scratch[2].resize(svh_bytes);
			unpack_signs_f16(ex.svh.data, first.N_pad, plane_scratch[2].data());
			out.planes[2].data = plane_scratch[2].data();
			out.planes[2].nbytes = svh_bytes;
		} else {
			if (ex.svh.nbytes != svh_bytes) {
				set_err(err, "EXL3 svh plane size mismatch for '" + rec.view.name +
				                     "' expert " + std::to_string(expert_id));
				return -EINVAL;
			}
			out.planes[2].data = ex.svh.data;
			out.planes[2].nbytes = svh_bytes;
		}
		out.materialized = true;
		return 0;
	}
	return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out, err);
}

} /* namespace cinder */
