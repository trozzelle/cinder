/*
 * Cinder: formats/manifest/model_weight_manifest.cpp
 *
 * Public ModelWeightManifest entry points: model-level weight resolution,
 * row slicing, store-backed tensor / conv1d loading, and sharded PLE loading.
 */

#include "formats/manifest/internal/manifest_internal.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder
{
using namespace cinder::manifest_detail;

TensorView slice_matrix_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows)
{
	TensorView sub{};
	if (slice_weight_rows(mat, row_off, n_rows, sub) == 0)
		return sub;
	return TensorView{};
}

int load_tensor_f32_from_store(const ModelStore *store, const TensorView *tv,
                               std::vector<uint8_t> &scratch, std::vector<float> &out)
{
	if (!tv)
		return -EINVAL;
	if (store) {
		std::vector<std::vector<uint8_t>> plane_scratch;
		WeightBundle wb{};
		int rc = store->materialize_bundle(*tv, plane_scratch, wb, nullptr);
		if (rc != 0)
			return rc;
		TensorView mv = *tv;
		mv.bundle = wb;
		if (wb.n_planes > 0u) {
			mv.data = wb.planes[0].data;
			mv.nbytes = wb.planes[0].nbytes;
		}
		(void)scratch;
		return load_weight_f32(&mv, out);
	}
	return load_weight_f32(tv, out);
}

int load_conv1d_f32_from_store(const ModelStore *store, const TensorView *conv, uint32_t conv_k,
                               uint32_t channels, std::vector<uint8_t> &scratch,
                               std::vector<float> &out)
{
	if (!conv || conv_k == 0u || channels == 0u)
		return -EINVAL;
	std::vector<float> conv_raw;
	int rc = load_tensor_f32_from_store(store, conv, scratch, conv_raw);
	if (rc != 0 || conv_raw.size() != static_cast<size_t>(conv_k) * channels)
		return -EINVAL;
	/* Collapse singleton axes: [C, 1, K] and [C, K, 1] checkpoint layouts reduce to [K, C] (innermost first). */
	uint64_t inner = conv->dims[0], outer = conv->dims[1];
	if (conv->ndims == 3u) {
		uint64_t d[3];
		uint32_t n = 0u;
		for (uint32_t i = 0u; i < 3u; i++) {
			if (conv->dims[i] != 1u)
				d[n++] = conv->dims[i];
		}
		if (n == 2u) {
			inner = d[0];
			outer = d[1];
		}
	}
	if (inner == conv_k) {
		out = std::move(conv_raw);
		return 0;
	}
	if (inner == channels && outer == conv_k) {
		out.resize(conv_raw.size());
		for (uint32_t c = 0u; c < channels; c++) {
			for (uint32_t m = 0u; m < conv_k; m++) {
				out[static_cast<size_t>(c) * conv_k + m] =
					conv_raw[static_cast<size_t>(m) * channels + c];
			}
		}
		return 0;
	}
	return -EINVAL;
}

int resolve_model_weights(const ModelStore &store, const ModelConfig &cfg,
                          const WeightLoadPlan &plan, ModelWeightManifest &out)
{
	out = ModelWeightManifest{};

	if (plan.layer_start > plan.layer_end || plan.layer_end > cfg.n_layers)
		return -EINVAL;
	if (cfg.d_model == 0u || cfg.vocab_size == 0u)
		return -EINVAL;
	if (cfg.qk_norm_full_dim && cfg.qk_norm_per_head_layernorm)
		return -EINVAL;
	if (!std::isfinite(cfg.logit_scale) || cfg.logit_scale < 0.0f)
		return -EINVAL;
	if (!std::isfinite(cfg.residual_scale) || cfg.residual_scale <= 0.0f)
		return -EINVAL;
	if (!std::isfinite(cfg.ssm_dt_min) || cfg.ssm_dt_min < 0.0f ||
	    (!std::isfinite(cfg.ssm_dt_max) && !std::isinf(cfg.ssm_dt_max)) ||
	    (cfg.ssm_dt_max > 0.0f && cfg.ssm_dt_max < cfg.ssm_dt_min))
		return -EINVAL;
	if (plan.slice.experts_only && !cfg.is_moe())
		return -EINVAL;
	if (cfg.has_altup()) {
		if (cfg.has_mhc() || cfg.altup_num_inputs < 2u ||
		    cfg.altup_num_inputs > ModelConfig::kMaxAltUpInputs ||
		    cfg.altup_active_idx >= cfg.altup_num_inputs)
			return -EINVAL;
		uint32_t res_dim_check = 0u;
		if (__builtin_mul_overflow(cfg.d_model, cfg.altup_num_inputs, &res_dim_check))
			return -EINVAL;
	}

	if (plan.slice.exp_end != std::numeric_limits<uint32_t>::max() &&
	    plan.slice.exp_start > plan.slice.exp_end)
		return -EINVAL;
	out.experts_only = plan.slice.experts_only;
	out.exp_start = cfg.is_moe() ? std::min(plan.slice.exp_start, cfg.n_experts) : 0u;
	out.exp_end = cfg.is_moe() ? std::min(plan.slice.exp_end, cfg.n_experts) : 0u;
	if (out.exp_start > out.exp_end)
		return -EINVAL;

	out.has_embed = (!out.experts_only && (plan.load_embed || plan.slice.load_mtp));
	out.has_head = (!out.experts_only && (plan.load_head || plan.slice.load_mtp));
	out.max_hc_low_rank = cfg.hc_low_rank;

	/* Host mmap-backed lazy PLE embedding table */
	if (!out.experts_only && cfg.has_ple()) {
		bool owns_ple = false;
		for (uint32_t l = plan.layer_start; l < plan.layer_end; l++) {
			if (cfg.is_ple_layer(l)) {
				owns_ple = true;
				break;
			}
		}
		if (owns_ple) {
			const TensorView *ple_t =
				find_tensor_any(store, "",
			                        {
							"per_layer_token_embd.weight",
							"per_layer_tok_embd.weight",
						});
			static constexpr std::string_view kShardPfx = "per_layer_token_embd.shard.";
			static constexpr std::string_view kShardSuf = ".weight";
			uint32_t found_shards = 0u;
			uint32_t max_shard_id = 0u;
			bool bad_shard_name = false;
			store.for_each_tensor([&](const std::string &name, const TensorView &) {
				if (is_vision_canonical_name(name))
					return;
				if (name.size() <= kShardPfx.size() + kShardSuf.size() ||
				    name.compare(0u, kShardPfx.size(), kShardPfx) != 0 ||
				    name.compare(name.size() - kShardSuf.size(), kShardSuf.size(),
				                 kShardSuf) != 0)
					return;
				const size_t nlen =
					name.size() - kShardPfx.size() - kShardSuf.size();
				if (nlen > 1u && name[kShardPfx.size()] == '0') {
					bad_shard_name = true;
					return;
				}
				uint64_t idx = 0u;
				for (size_t i = 0u; i < nlen; i++) {
					const char c = name[kShardPfx.size() + i];
					if (c < '0' || c > '9') {
						bad_shard_name = true;
						return;
					}
					idx = idx * 10u + static_cast<uint64_t>(c - '0');
					if (idx >= 65536u) {
						bad_shard_name = true;
						return;
					}
				}
				found_shards++;
				if (static_cast<uint32_t>(idx) > max_shard_id)
					max_shard_id = static_cast<uint32_t>(idx);
			});
			if (bad_shard_name)
				return -EINVAL;
			if (ple_t && found_shards > 0u)
				return -EINVAL; /* ambiguous single + sharded PLE table */

			std::vector<const TensorView *> ple_shards;
			if (ple_t) {
				ple_shards.push_back(ple_t);
			} else if (found_shards > 0u) {
				if (max_shard_id + 1u != found_shards)
					return -EINVAL; /* non-contiguous PLE shard numbering */
				ple_shards.reserve(found_shards);
				for (uint32_t s = 0u; s < found_shards; s++) {
					const TensorView *st =
						store.find_tensor("per_layer_token_embd.shard." +
					                          std::to_string(s) + ".weight");
					if (!st)
						return -EINVAL;
					ple_shards.push_back(st);
				}
			}
			if (ple_shards.empty())
				return -ENOENT;
			uint64_t total_ple_rows = 0u;
			for (const TensorView *st : ple_shards) {
				if (st->ndims < 2u || st->dims[0] != cfg.ple_head_dim ||
				    st->dims[1] == 0u)
					return -EINVAL;
				if (st->dims[1] >
				    std::numeric_limits<uint64_t>::max() - total_ple_rows)
					return -EINVAL;
				total_ple_rows += st->dims[1];
				const int ple_rc =
					validate_weight_matrix(st, cfg.ple_head_dim, st->dims[1]);
				if (ple_rc != 0)
					return ple_rc;
			}
			if (!cfg.ple_head_offsets.empty() || !cfg.ple_head_vocab_sizes.empty()) {
				const size_t n_pl =
					cfg.ple_layers.empty() ? 1u : cfg.ple_layers.size();
				const size_t n_h = cfg.ple_n_heads;
				for (size_t pl_i = 0u; pl_i < n_pl; pl_i++) {
					for (size_t h_i = 0u; h_i < n_h; h_i++) {
						uint64_t ho = 0u;
						if (cfg.ple_head_offsets.size() == n_pl * n_h)
							ho = cfg.ple_head_offsets[pl_i * n_h + h_i];
						else if (h_i < cfg.ple_head_offsets.size())
							ho = cfg.ple_head_offsets[h_i];
						uint64_t hv = 1u;
						if (cfg.ple_head_vocab_sizes.size() == n_pl * n_h)
							hv = cfg.ple_head_vocab_sizes[pl_i * n_h +
							                              h_i];
						else if (h_i < cfg.ple_head_vocab_sizes.size())
							hv = cfg.ple_head_vocab_sizes[h_i];
						if (hv == 0u)
							hv = 1u;
						if (ho > total_ple_rows || hv > total_ple_rows - ho)
							return -EINVAL;
					}
				}
			}
			out.has_ple_table = true;
			out.ple_table = ple_shards[0];
			out.ple_table_shards = std::move(ple_shards);
			out.ple_table_scale = 1.0f;

			if (const TensorView *ps =
			            find_tensor_any(store, "",
			                            {
							    "per_layer_token_embd.scale",
							    "per_layer_tok_embd.scale",
						    })) {
				std::vector<uint8_t> scratch;
				std::vector<float> sv;
				if (load_tensor_f32_from_store(&store, ps, scratch, sv) != 0 ||
				    sv.empty())
					return -EINVAL;
				out.ple_table_scale = sv[0];
			}
		}
	}

	if (!out.experts_only && cfg.has_gemma4_ple()) {
		const TensorView *pt = store.find_tensor("per_layer_token_embd.weight");
		const TensorView *mp = store.find_tensor("per_layer_model_proj.weight");
		const TensorView *pn = store.find_tensor("per_layer_proj_norm.weight");
		const TensorView *he = store.find_tensor("token_embd.weight");
		if (!pt || !mp || !pn || !he)
			return -ENOENT;
		const uint64_t ple_cols = static_cast<uint64_t>(cfg.n_layers) * cfg.gemma4_ple_dim;
		const uint64_t ple_vocab = (cfg.gemma4_ple_vocab_size > 0u)
		                                   ? cfg.gemma4_ple_vocab_size
		                                   : cfg.vocab_size;
		if (pt->ndims == 2u) {
			if (validate_weight_matrix(pt, ple_cols, ple_vocab) != 0)
				return -EINVAL;
		} else if (pt->ndims == 3u) {
			if (validate_weight_expert(pt, cfg.gemma4_ple_dim, cfg.n_layers,
			                           ple_vocab) != 0)
				return -EINVAL;
		} else {
			return -EINVAL;
		}
		if (mp->ndims == 2u) {
			if (validate_weight_matrix(mp, cfg.d_model, ple_cols) != 0)
				return -EINVAL;
		} else if (mp->ndims == 3u) {
			if (validate_weight_expert(mp, cfg.d_model, cfg.gemma4_ple_dim,
			                           cfg.n_layers) != 0)
				return -EINVAL;
		} else {
			return -EINVAL;
		}
		if (validate_f32_vector_tensor(pn, cfg.gemma4_ple_dim) != 0 ||
		    validate_weight_matrix(he, cfg.d_model, cfg.vocab_size) != 0)
			return -EINVAL;
		out.gemma4_ple.present = true;
		out.gemma4_ple.token_embd = pt;
		out.gemma4_ple.model_proj = mp;
		out.gemma4_ple.proj_norm = pn;
		out.gemma4_ple.host_embed = he;
	}

	if (!out.experts_only && cfg.has_altup()) {
		const uint32_t n_extra = cfg.altup_num_inputs - 1u;
		if (out.has_embed) {
			if (const TensorView *p3 = store.find_tensor("altup_proj.weight")) {
				if (validate_weight_expert(p3, cfg.d_model, cfg.d_model, n_extra) !=
				    0)
					return -EINVAL;
				out.altup.proj_3d = p3;
			} else {
				out.altup.proj_list.resize(n_extra, nullptr);
				for (uint32_t k = 0u; k < n_extra; k++) {
					const TensorView *pk = store.find_tensor(
						"altup_proj." + std::to_string(k) + ".weight");
					if (!pk)
						return -ENOENT;
					if (validate_weight_matrix(pk, cfg.d_model, cfg.d_model) !=
					    0)
						return -EINVAL;
					out.altup.proj_list[k] = pk;
				}
			}
			out.altup.present = true;
		}
		if (out.has_head) {
			if (const TensorView *u3 = store.find_tensor("altup_unembd_proj.weight")) {
				if (validate_weight_expert(u3, cfg.d_model, cfg.d_model, n_extra) !=
				    0)
					return -EINVAL;
				out.altup.unembd_proj_3d = u3;
			} else {
				out.altup.unembd_proj_list.resize(n_extra, nullptr);
				for (uint32_t k = 0u; k < n_extra; k++) {
					const TensorView *uk =
						store.find_tensor("altup_unembd_proj." +
					                          std::to_string(k) + ".weight");
					if (!uk)
						return -ENOENT;
					if (validate_weight_matrix(uk, cfg.d_model, cfg.d_model) !=
					    0)
						return -EINVAL;
					out.altup.unembd_proj_list[k] = uk;
				}
			}
			out.altup.present = true;
		}
	}

	if (out.has_embed) {
		const TensorView *emb = store.find_tensor("token_embd.weight");
		if (!emb)
			return -ENOENT;
		int rc = validate_weight_matrix(emb, cfg.d_model, cfg.vocab_size);
		if (rc != 0)
			return rc;
		out.token_embd = emb;

		if (const TensorView *pe = store.find_tensor("position_embd.weight")) {
			if (pe->ndims < 2u || pe->dims[0] != cfg.d_model || pe->dims[1] == 0u)
				return -EINVAL;
			out.position_embd = pe;
		} else if (cfg.encoder.has_pos_embd) {
			return -ENOENT;
		}
		if (const TensorView *te = find_tensor_any(store, "",
		                                           {
								   "token_type_embd.weight",
								   "token_types.weight",
							   })) {
			if (te->ndims < 2u || te->dims[0] != cfg.d_model || te->dims[1] == 0u)
				return -EINVAL;
			out.token_type_embd = te;
		}
		/* LFM2 GGUF names its final output RMSNorm `token_embd_norm.weight`, not an input norm. */
		if (!cfg.is_lfm2()) {
			if (const TensorView *en = store.find_tensor("token_embd_norm.weight")) {
				if (validate_f32_vector_tensor(en, cfg.d_model) != 0)
					return -EINVAL;
				out.token_embd_norm = en;
			}
			if (const TensorView *enb = store.find_tensor("token_embd_norm.bias")) {
				if (validate_f32_vector_tensor(enb, cfg.d_model) != 0)
					return -EINVAL;
				out.token_embd_norm_bias = enb;
			}
		}
	}

	if (out.has_head) {
		bool loaded_head_norm = false;
		if (cfg.has_mhc() && cfg.mhc_variant == MhcVariant::Qwen4Exp) {
			int rc =
				resolve_mhc_block(store, cfg, "", "output_hc_", false, out.hc_head);
			if (rc == -ENOENT)
				rc = resolve_mhc_block(store, cfg, "", "hc_head_", false,
				                       out.hc_head);
			if (rc == 0 && out.hc_head.valid) {
				loaded_head_norm = true;
				if (out.hc_head.low_rank > out.max_hc_low_rank)
					out.max_hc_low_rank = out.hc_head.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
		}
		if (!loaded_head_norm) {
			const TensorView *onorm = store.find_tensor("output_norm.weight");
			if (!onorm && cfg.is_lfm2())
				onorm = store.find_tensor("token_embd_norm.weight");
			const bool optional_output_norm = plan.slice.load_mtp || cfg.is_bert();
			if (!onorm && !optional_output_norm)
				return -ENOENT;
			if (onorm) {
				if (validate_f32_vector_tensor(onorm, cfg.d_model) != 0)
					return -EINVAL;
				out.output_norm = onorm;
			}
			if (const TensorView *onb = store.find_tensor("output_norm.bias")) {
				if (validate_f32_vector_tensor(onb, cfg.d_model) != 0)
					return -EINVAL;
				out.output_norm_bias = onb;
			}
		}

		const TensorView *head = store.find_tensor("output.weight");
		bool tied = false;
		if (!head && cfg.tied_embeddings && !cfg.is_encoder_only()) {
			head = store.find_tensor("token_embd.weight");
			tied = (head != nullptr && out.has_embed && out.token_embd != nullptr);
		}
		if (!head) {
			if (!cfg.is_encoder_only())
				return -ENOENT;
			out.lm_head = nullptr;
			out.has_lm_head = false;
			out.tied_lm_head = false;
		} else {
			int rc = validate_weight_matrix(head, cfg.d_model, cfg.vocab_size);
			if (rc != 0)
				return rc;
			out.lm_head = head;
			out.has_lm_head = true;
			out.tied_lm_head = tied;
		}

		/* Optional cross-encoder classification & SentenceTransformers Dense heads */
		out.cls_pooler = store.find_tensor("cls.pooler.weight");
		out.cls_pooler_bias = store.find_tensor("cls.pooler.bias");
		out.cls_norm = store.find_tensor("cls.norm.weight");
		out.cls_norm_bias = store.find_tensor("cls.norm.bias");
		const TensorView *cls_out_exp = store.find_tensor("cls.output.weight");
		const TensorView *cls_out_exp_b = store.find_tensor("cls.output.bias");
		if (cls_out_exp && !out.cls_pooler) {
			out.cls_pooler = store.find_tensor("cls.weight");
			out.cls_pooler_bias = store.find_tensor("cls.bias");
		}
		out.cls_output = cls_out_exp ? cls_out_exp : store.find_tensor("cls.weight");
		out.cls_output_bias = cls_out_exp ? cls_out_exp_b : store.find_tensor("cls.bias");
		for (size_t di = 0u; di < cfg.encoder.st_dense_layers.size(); di++) {
			const std::string p = "st_dense." + std::to_string(di) + ".";
			const std::string gp = "dense_" + std::to_string(di + 2u) + ".";
			const TensorView *w = store.find_tensor(p + "weight");
			const TensorView *b = store.find_tensor(p + "bias");
			if (!w) {
				w = store.find_tensor(gp + "weight");
				b = store.find_tensor(gp + "bias");
			}
			out.st_dense_weights.push_back(w);
			out.st_dense_biases.push_back(b);
		}
	}

	const uint32_t n_layers = plan.layer_end - plan.layer_start;
	out.layers.resize(n_layers);
	for (uint32_t i = 0u; i < n_layers; i++) {
		const uint32_t l = plan.layer_start + i;
		int rc = resolve_layer_weights(store, cfg, l, "blk." + std::to_string(l) + ".",
		                               /*is_mtp_layer=*/false, out.experts_only,
		                               out.exp_start, out.exp_end, out.layers[i], out);
		if (rc != 0)
			return rc;
	}

	if (plan.slice.load_mtp && !out.experts_only) {
		int rc = resolve_mtp_block(store, cfg, out.mtp, out);
		if (rc != 0)
			return rc;
	}

	return 0;
}

int load_ple_sharded_table_from_store(const ModelStore &store, const ModelWeightManifest &manifest,
                                      uint64_t expected_head_dim, PleShardedTable &out_table,
                                      std::vector<std::vector<std::vector<uint8_t>>> &out_scratch)
{
	out_table.clear();
	out_scratch.clear();
	if (!manifest.has_ple_table)
		return 0;
	if (manifest.ple_table_shards.empty())
		return -EINVAL;

	const size_t n_shards = manifest.ple_table_shards.size();
	std::vector<WeightBundle> shard_bundles(n_shards);
	std::vector<uint64_t> shard_rows(n_shards, 0u);
	out_scratch.resize(n_shards);
	for (size_t s = 0u; s < n_shards; s++) {
		const TensorView *st = manifest.ple_table_shards[s];
		if (!st || st->ndims < 2u || st->dims[1] == 0u) {
			out_scratch.clear();
			return -EINVAL;
		}
		int rc = store.materialize_bundle(*st, out_scratch[s], shard_bundles[s]);
		if (rc != 0) {
			out_scratch.clear();
			return rc;
		}
		shard_rows[s] = st->dims[1];
	}
	int rc = out_table.init(std::move(shard_bundles), shard_rows.data(), expected_head_dim);
	if (rc != 0) {
		out_scratch.clear();
		return rc;
	}
	return 0;
}

} /* namespace cinder */
